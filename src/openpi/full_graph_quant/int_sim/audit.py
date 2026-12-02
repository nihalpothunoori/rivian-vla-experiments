"""Integer-graph audit: verify every op runs on int8/int16 grids (strict milestone).

Two layers of evidence, written to one JSON report:

1. **Static graph audit** — walk the module tree; every compute module must be
   a known int-sim class (BridgedInt*, Int*). Raw ``nn.Linear`` / ``nn.Conv2d``
   / ``nn.Embedding`` / norms / attention / MLP classes are violations. Also
   asserts the function-level patches are installed (dual-stream attention,
   integer RoPE, integer residual stream, integer Euler binding).

2. **Runtime grid audit** — integer kernels call :func:`record` when auditing
   is enabled. For integer tensors we record the dtype and check ``|v| ≤ qmax``;
   for float carriers entering a declared grid we record the **grid residual**
   ``max |x/s − round(x/s)|`` (in grid units). On-grid tensors have residual
   ≈ 0 in float32 carriers; residual ≫ 0 means float glue produced the tensor.
   Run the audited model in float32 (``precision="float32"``) — bf16 carriers
   cannot round-trip int16 grids and would produce false residuals.

Attention gets stage-level records: q/k/v int grids, int16 logits, integer
softmax output on the 1/255 uint8 grid, PV inputs.

Known host/graph-boundary float ops (documented, not violations): input image
preprocessing, cos/sin + sinusoidal-timestep generation (constant LUTs on
device), final Q16.16 → float action conversion.
"""

from __future__ import annotations

import logging
from collections import defaultdict

import torch
from torch import nn

LOGGER = logging.getLogger("full_graph_quant.int_sim.audit")

ENABLED = False
_RECORDS: dict[tuple[str, str], dict] = {}

_INT_DTYPES = {torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8}

# Module classes that are compute-free or represent constant generators
# (realized as LUTs / precomputed tables on device).
_NEUTRAL_TYPES = {
    "Dropout", "Identity", "ModuleList", "ModuleDict", "Sequential",
    "GemmaRotaryEmbedding",  # cos/sin table generator → device LUT
}

# Raw float compute classes that must NOT remain in a strict graph.
_VIOLATION_TYPES = {
    "Linear", "Conv2d", "Embedding", "LayerNorm", "GemmaRMSNorm",
    "SiglipAttention", "GemmaMLP", "SiglipMLP",
}

# Containers whose compute is replaced by function-level patches, NOT module
# swaps. They count as integer ONLY while the named patch is installed —
# unpatched, their forward runs float attention / float adds.
_PATCH_GATED_TYPES = {
    "GemmaAttention": ("dual_stream_attention", "integer_rope"),
    "SiglipVisionEmbeddings": ("integer_residual_stream",),
}


def enable() -> None:
    global ENABLED
    ENABLED = True
    _RECORDS.clear()


def disable() -> None:
    global ENABLED
    ENABLED = False


def record_int(site: str, stage: str, t: torch.Tensor, *, qmax: int) -> None:
    """Record evidence for a tensor that is (claimed) integer."""
    if not ENABLED:
        return
    r = _RECORDS.setdefault((site, stage), defaultdict(float))
    r["calls"] += 1
    r["kind"] = "int"
    dt = str(t.dtype).replace("torch.", "")
    r.setdefault("dtypes", set()).add(dt)  # type: ignore[union-attr]
    if t.dtype not in _INT_DTYPES:
        r["non_integer_dtype"] = True
    amax = float(t.detach().abs().max()) if t.numel() else 0.0
    r["amax"] = max(r["amax"], amax)
    if amax > qmax:
        r["overflow"] = True
    r["qmax"] = qmax


def record_grid(site: str, stage: str, x: torch.Tensor, scale, *, qmax: int) -> None:
    """Record grid residual of a float carrier vs its declared integer grid."""
    if not ENABLED:
        return
    r = _RECORDS.setdefault((site, stage), defaultdict(float))
    r["calls"] += 1
    r["kind"] = "grid"
    r["qmax"] = qmax
    xs = x.detach().float()
    s = scale if torch.is_tensor(scale) else torch.tensor(float(scale))
    s = s.to(xs.device).clamp_min(1e-12)
    g = xs / s
    resid = float((g - torch.round(g)).abs().max()) if xs.numel() else 0.0
    r["grid_residual"] = max(r["grid_residual"], resid)
    sat = float((torch.round(g).abs() > qmax).float().mean()) if xs.numel() else 0.0
    r["saturation_frac"] = max(r["saturation_frac"], sat)


def _classify_module(name: str, mod: nn.Module, patches: dict[str, bool]) -> str: #checks if names start with Int or Bridget Int
#returns violations
    tname = type(mod).__name__
    if tname.startswith(("BridgedInt", "Int")):
        return "integer"
    if tname in _PATCH_GATED_TYPES:
        required = _PATCH_GATED_TYPES[tname]
        return "integer" if all(patches.get(p, False) for p in required) else "violation"
    if tname in _VIOLATION_TYPES:
        return "violation"
    if tname in _NEUTRAL_TYPES:
        return "neutral"
    if next(mod.parameters(recurse=False), None) is None and next(mod.buffers(recurse=False), None) is None:
        return "container"
    return "review"


def static_graph_audit(model: nn.Module) -> dict:
    """Classify every module; verify patch-level integer paths are installed."""
    from openpi.full_graph_quant.int_sim import int_attention, int_boundary, int_residual, int_rope

    patches = {
        "dual_stream_attention": bool(getattr(int_attention, "_USE_INTEGER_ATTN", False)),
        "integer_rope": bool(getattr(int_rope, "_USE_INTEGER_ROPE", False)),
        "integer_residual_stream": bool(getattr(int_residual, "_USE_INTEGER_RES", False)),
        "integer_flow_euler": hasattr(model, "int_flow_euler"),
        "integer_embed_scale_fold": bool(getattr(int_boundary, "_ORIG_EMBED_PREFIX", None) is not None),
        "integer_adarms_table": bool(getattr(int_boundary, "_ENABLED", False)),
        "sample_actions_rebound": type(getattr(model, "sample_actions", None)).__name__ == "method"
        and getattr(getattr(model, "sample_actions", None), "__func__", None) is not None,
    }
    if getattr(int_boundary, "PREFIX_CONCAT_SINGLE_GRID", False):
        site = int_residual._SITES.get("prefix:0")  # noqa: SLF001
        patches["integer_prefix_concat"] = bool(site is not None and site.frozen)
    if getattr(int_attention, "OUT_SINGLE_GRID", False):
        patches["integer_attn_out_merge"] = bool(int_attention._OUT_PROJ)  # noqa: SLF001

    buckets: dict[str, list[str]] = defaultdict(list)
    for name, mod in model.named_modules():
        if not name:
            continue
        buckets[_classify_module(name, mod, patches)].append(f"{name} ({type(mod).__name__})")
    return {
        "n_integer_modules": len(buckets["integer"]),
        "n_containers": len(buckets["container"]) + len(buckets["neutral"]),
        "violations": buckets["violation"],
        "review": buckets["review"],
        "patches": patches,
        "residual_sites": int_residual.sites_summary(),
    }


def runtime_report(*, grid_tol: float = 1e-2) -> dict:
    """Summarize runtime records; gate on residuals/overflows/dtypes."""
    sites = {}
    worst_resid = 0.0
    bad = []
    for (site, stage), r in sorted(_RECORDS.items()):
        entry = {
            "kind": r.get("kind"),
            "calls": int(r["calls"]),
            "qmax": int(r.get("qmax", 0)),
        }
        if r.get("kind") == "int":
            entry["dtypes"] = sorted(r.get("dtypes", set()))
            entry["amax"] = r.get("amax", 0.0)
            if r.get("non_integer_dtype"):
                entry["non_integer_dtype"] = True
                bad.append(f"{site}/{stage}: non-integer dtype")
            if r.get("overflow"):
                entry["overflow"] = True
                bad.append(f"{site}/{stage}: overflow past qmax")
        else:
            entry["grid_residual"] = r.get("grid_residual", 0.0)
            entry["saturation_frac"] = r.get("saturation_frac", 0.0)
            worst_resid = max(worst_resid, entry["grid_residual"])
            if entry["grid_residual"] > grid_tol:
                bad.append(f"{site}/{stage}: grid residual {entry['grid_residual']:.2e}")
        sites[f"{site}/{stage}"] = entry
    return {
        "n_recorded_sites": len(sites),
        "worst_grid_residual": worst_resid,
        "grid_tol": grid_tol,
        "failures": bad,
        "gate_pass": not bad,
        "sites": sites,
    }


def full_report(model: nn.Module, *, grid_tol: float = 1e-2) -> dict:
    static = static_graph_audit(model)
    runtime = runtime_report(grid_tol=grid_tol)
    gate = (
        not static["violations"]
        and all(static["patches"].values())
        and runtime["gate_pass"]
        and runtime["n_recorded_sites"] > 0
    )
    return {
        "gate_pass": bool(gate),
        "static": static,
        "runtime": runtime,
        "boundary_float_ops_documented": [
            "host image preprocessing (graph input quantization boundary)",
            "rotary cos/sin generation (int16 LUT on device; quantized at use in sim)",
            "final Q16.16 -> float action conversion (graph output boundary)",
            "attention-mask detection (semantics = integer select to logit floor)",
        ],
        "boundary_ops_now_integer": [
            "adaRMS timestep conditioning: int16 table indexed by t (int_boundary)",
            "lang embedding * sqrt(dim): folded into BridgedIntEmbedding.embed_scale, "
            "external float multiply removed by patched embed_prefix",
        ]
        + (
            [
                "prefix embedding concat: image + language segments requantized onto the "
                "prefix:0 residual scale, recorded as prefix_concat/embs_int16 (int_boundary)"
            ]
            if static["patches"].get("integer_prefix_concat")
            else []
        )
        + (
            [
                "attention head merge: each head's PV output requantised onto its o_proj input "
                "scale before the heads are laid side by side; recorded as */out_merged_int16"
            ]
            if static["patches"].get("integer_attn_out_merge")
            else []
        ),
    }
