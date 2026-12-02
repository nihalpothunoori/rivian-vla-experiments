"""Build the Phase-2 INT8/INT16 hybrid.

Uses ``int_sim.graph_builder`` unmodified: ``default_precision="w16a16"`` plus a
``precision_map`` naming the INT8 modules, so INT16 ops run int_sim's int16 kernels and
INT8 ops run its w8a8 path — exactly one width per module. Strict integer glue is on
(integer RoPE, int16 residual stream, integer flow Euler, integer boundary ops), which is
the configuration every W16A16 number on disk was measured under.

**Which Phase-1 techniques carry over, and which do not.**

* **MSE-optimal weight clipping — YES, applied to the INT8 modules.** It is expressible as
  an in-place clamp of the FP weight before the swap, because ``int_sim`` also derives its
  symmetric per-tensor weight scale from ``w.abs().amax()``. Applied only to modules the
  precision map marks ``w8a8``: at 16 bits the grid has 256x the resolution and clipping a
  tail to buy resolution is never worth it (measured on synthetic weights, the int8 optimum
  is already within a few percent of abs-max).
* **SmoothQuant — NO, deliberately.** Its target in Phase 1 was the action expert's linear
  inputs, and in this assignment the ENTIRE action expert is INT16. Smoothing trades
  activation resolution for weight resolution; with a 16-bit activation grid there is no
  resolution to buy, and at per-tensor weight granularity the trade is actively negative.
* **GPTQ — NO, not wired for this graph.** GPTQ's output is a set of integer codes, not a
  scale, so it must be written into the quantized module's weight buffer. ``int_sim``'s
  ``BridgedIntLinear`` stores its weights differently from ``int8``'s ``Int8Linear``
  and would need a second installer. Given the eval budget this was cut in favour of
  finishing both 180-episode evals; recorded as unfinished rather than quietly skipped.
* **Per-tensor granularity — YES, everywhere** (``GraphOptions.per_channel_weights=False``).
"""

from __future__ import annotations

import dataclasses
import json
import logging
import time
from typing import Any

import torch

from openpi import repo_paths as _repo_paths
from openpi.full_graph_quant.hybrid_v2 import assignment
from openpi.full_graph_quant.int_sim import calib as _calib

logger = logging.getLogger("full_graph_quant.hybrid_v2.build")

NUM_STEPS = 8


@dataclasses.dataclass(frozen=True)
class HybridOptions:
    """Build knobs for hybrid_v2. n_calib is the number of calibration forwards;
    mse_weight_clip enables MSE-optimal per-tensor weight clipping.
    """
    n_calib: int = 64
    num_steps: int = NUM_STEPS
    mse_weight_clip: bool = True
    n_grid: int = 20
    tag: str = "hybrid_v2"
    #: Linear biases on the int32 accumulator grid instead of float (GraphOptions.quantize_bias).
    #: False reproduces the float-bias build behind the published 20.0%.
    quantize_bias: bool = True


# MSE-optimal per-tensor weight clipping. Moved here from int8/mse_clip.py (deleted with
# the int8 line, 2026-09-08); hybrid_v2 was its only remaining caller. CLIP_MIN_RATIO is
# 0.1, not omniquant's 0.5: measured on this model, a [0.5, 1.0] grid truncated the
# search for most tensors.
QMAX = 127.0
N_GRID = 20
CLIP_MIN_RATIO = 0.1


def clip_grid(n_grid: int = N_GRID, lo: float = CLIP_MIN_RATIO) -> list[float]:
    """``n_grid`` ratios from ``lo`` to 1.0 inclusive. ``lo=0.5`` is the omniquant grid."""
    return [lo + (1.0 - lo) * i / max(n_grid - 1, 1) for i in range(n_grid)]

def weight_clip_ratio(weight: torch.Tensor, n_grid: int = N_GRID) -> tuple[float, float]:
    """Per-tensor MSE-optimal clip ratio for symmetric int8. Returns ``(ratio, mse)``.

    Chunked over rows so a 16384x2048 weight does not need a second full fp32 copy
    per grid point.
    """
    w = weight.detach().to(torch.float32)
    amax = w.abs().max().clamp_min(1e-8)
    best_r, best_err = 1.0, float("inf")
    rows = max(1, int(2**22 // max(w.shape[-1], 1)))
    for r in clip_grid(n_grid):
        clip = amax * r
        scale = clip / QMAX
        err = 0.0
        n = 0
        for i in range(0, w.shape[0], rows):
            blk = w[i : i + rows]
            wq = torch.round(blk.clamp(-clip, clip) / scale).clamp(-127, 127)
            err += float(((wq * scale - blk) ** 2).sum())
            n += blk.numel()
        err /= max(n, 1)
        if err < best_err:
            best_r, best_err = r, err
    return best_r, best_err


def graph_options(precision_map: dict[str, str], *, quantize_bias: bool = True):
    """The fixed hybrid_v2 graph config: W16A16 default plus a per-module W8A8 map,
    strict glue on. Only the map varies between builds.
    """
    from openpi.full_graph_quant.int_sim.graph_builder import GraphOptions  # noqa: PLC0415

    return GraphOptions(
        default_precision="w16a16",
        precision_map=precision_map,
        residual_stream_dtype="int16",
        swap_linears=True,
        swap_conv_emb=True,
        swap_norms=True,
        swap_attn=True,
        swap_mlp_act=True,
        integer_flow_euler=True,
        integer_rope=True,
        per_channel_weights=False,
        quantize_bias=quantize_bias,
    )


@torch.no_grad()
def clamp_int8_weights_mse_(model, precision_map: dict[str, str], *, n_grid: int = 20) -> dict:
    """MSE-clip ONLY the weights of modules the map marks ``w8a8``."""

    rep: dict[str, dict] = {}
    for name, mod in model.named_modules():
        if precision_map.get(name) != "w8a8":
            continue
        if not isinstance(mod, (torch.nn.Linear, torch.nn.Conv2d, torch.nn.Embedding)):
            continue
        w = mod.weight
        before = float(w.detach().abs().max())
        r, err = weight_clip_ratio(w, n_grid)
        if r < 1.0:
            w.data.clamp_(-before * r, before * r)
        rep[name] = {"ratio": r, "mse": err, "amax_before": before}
    n_clipped = sum(1 for v in rep.values() if v["ratio"] < 1.0)
    logger.info("hybrid MSE weight clip: %d/%d int8 tensors clipped below abs-max",
                n_clipped, len(rep))
    return rep


@torch.no_grad()
def write_module_manifest(model, precision_map: dict[str, str], path=None):
    """Write the COMPLETE per-module bit-width manifest: one row per quantizable module.

    HYBRID_ASSIGNMENT.md carries one row per *group* with the justification and source, because
    900 rows of identical prose is unreadable. This file is the exhaustive companion — every
    quantizable module by exact ``named_modules()`` name, its deployed width, and the group row
    that decided it — so "one row per module" is literally satisfied and auditable.
    """
    import pathlib as _pl  # noqa: PLC0415

    path = _pl.Path(path) if path is not None else (
        _repo_paths.OUTPUTS / "rebuild_mission/hybrid_v2_module_widths.tsv"
    )
    kinds = (torch.nn.Linear, torch.nn.Conv2d, torch.nn.Embedding, torch.nn.LayerNorm)
    prefixes = assignment.int8_prefixes()
    rows = ["module\tbits\tkind\tdecided_by"]
    n8 = n16 = 0
    for name, mod in model.named_modules():
        if not name:
            continue
        is_norm = type(mod).__name__ == "GemmaRMSNorm" or isinstance(mod, torch.nn.LayerNorm)
        if not (isinstance(mod, kinds) or is_norm):
            continue
        if precision_map.get(name) == "w8a8":
            bits, why = 8, next(
                (p for p in prefixes if name == p or name.startswith(p + ".")), "int8 span"
            )
            n8 += 1
        else:
            bits = 16
            if is_norm:
                why = "INT16 row: all norms (int8 norms starve the integer i-sqrt)"
            elif "gemma_expert" in name:
                why = "INT16 row: ENTIRE action expert"
            else:
                why = "INT16 by default_precision (not in any INT8 span)"
            n16 += 1
        rows.append(f"{name}\t{bits}\t{type(mod).__name__}\t{why}")
    rows.insert(1, f"# totals: {n8} modules at INT8, {n16} at INT16")
    path.write_text("\n".join(rows) + "\n")
    logger.info("module manifest -> %s (%d INT8, %d INT16)", path, n8, n16)
    return path


def build_hybrid_v2(
    opts: HybridOptions = HybridOptions(), *, device: str = "cuda", model=None, calib=None
) -> tuple[Any, dict]:
    """Build the hybrid model in place: assign widths, swap the graph, calibrate, freeze.
    
    Returns (model, report). Widths come from the module table on disk, not from a
    search -- see assignment.py for what decided each one.
    """
    from openpi.full_graph_quant.fp_model import load_fp_model, release_host_memory, run_forwards  # noqa: PLC0415
    from openpi.full_graph_quant.int_sim.graph_builder import (  # noqa: PLC0415
        apply_int_sim_graph,
        enable_calibration,
        freeze_scales,
    )

    t0 = time.time()
    report: dict[str, Any] = {"options": dataclasses.asdict(opts)}
    if calib is None:
        calib = _calib.load_calib(opts.n_calib)
        prov = {"calib_file": str(_calib.CALIB_PATH), "calib_pool": _calib.CALIB_POOL}
    else:
        prov = {"calib_file": "<provided by caller>"}
    report["calibration"] = prov
    logger.info("CALIBRATION SOURCE: %s", json.dumps(prov))

    if model is None:
        model = load_fp_model(device)
    release_host_memory()
    ns = int(opts.num_steps)
    if ns & (ns - 1):
        raise ValueError(f"num_steps must be a power of two, got {ns}")

    pm = assignment.build_precision_map(model)
    report["n_int8_modules"] = len(pm)
    report["module_manifest"] = str(write_module_manifest(model, pm))
    report["int8_prefixes"] = assignment.int8_prefixes()
    logger.info("hybrid assignment: %d modules at INT8, all others INT16", len(pm))

    if opts.mse_weight_clip:
        wrep = clamp_int8_weights_mse_(model, pm, n_grid=opts.n_grid)
        ratios = [v["ratio"] for v in wrep.values()]
        report["mse_weight_clip"] = {
            "n_tensors": len(wrep),
            "n_below_absmax": sum(1 for r in ratios if r < 1.0),
            "ratio_mean": sum(ratios) / max(len(ratios), 1),
        }

    graph_report = apply_int_sim_graph(model, graph_options(pm, quantize_bias=opts.quantize_bias))
    report["graph_report"] = graph_report
    logger.info("graph report: %s", {k: v for k, v in graph_report.items() if not isinstance(v, dict)})

    enable_calibration(model)
    run_forwards(model, calib, device, ns, label="hybrid-calib")
    freeze_scales(model)
    report["build_seconds"] = time.time() - t0
    torch.cuda.empty_cache()
    logger.info("hybrid_v2 build complete in %.1fs", report["build_seconds"])
    return model, report
