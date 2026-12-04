"""Export / load a quantized int_sim graph as a standalone, int-native checkpoint.

What this fixes
---------------
Until now the quantized graphs were **write-only**: ``m*_sanity`` dumped
``torch.save({"state_dict": student.state_dict(), ...})`` and nothing in the repo ever read
one back. Every serve path rebuilt the graph in-process from ``teacher_pytorch`` plus a
calibration set, so "hand someone the int16 model" was not a thing you could do.

A payload written here is self-contained: the loader needs the payload and the ``pi05_libero``
config, **not** the FP teacher and not a calibration set.

On storage width -- read this before expecting a smaller file
-------------------------------------------------------------
The weights were already integers before this module existed. A built strict-int16 graph
measures 461 ``int16`` tensors totalling 8.286 GB out of an 8.293 GB state dict; ``float32``
accounts for 1.9 MB (scales and biases) and there are no bf16 shadow copies of the weights.

So there is **no size win available for the int16 model**: int16 and bf16 are both 2 bytes, and
the quantized graph carries ~11% more weight elements than the FP model (4.14 G vs 3.73 G),
which is why 8.3 GB > the teacher's 7.47 GB. Halving only comes from narrowing the codes --
``quantize_symmetric_weight(w, 8)`` already returns ``torch.int8``, so an int8 or hybrid graph
stores 1 byte per weight and lands near 4.2 GB. ``export_int_graph`` reports the realized
per-dtype breakdown so this is visible rather than assumed.

What is dropped
---------------
Calibration-only buffers (``*_amax``) are excluded: they exist to accumulate ranges during a
calibration pass and are dead once the scales are frozen. They are only ~2 MB, so this is
about not shipping confusing state rather than about size. ``strict=False`` on load covers
their absence.
"""

from __future__ import annotations

import collections
import dataclasses
import logging
import pathlib
from typing import Any

import torch

LOGGER = logging.getLogger("full_graph_quant.int_sim.export")

#: Bumped when the payload layout changes in a way a loader must notice.
PAYLOAD_VERSION = 1

#: Buffer suffixes that exist only to accumulate calibration ranges.
_CALIB_ONLY_SUFFIXES = ("_amax",)

#: Calibrated state that lives in MODULE GLOBALS rather than in registered buffers, and is
#: therefore invisible to ``state_dict()``. This is why quantized graphs were unloadable: a
#: reload got the weights but none of the frozen scales, and the first dual-stream attention
#: call died on ``assert _Q_SCALE is not None``. Every ``m*_payload.pt`` written by the
#: ``m*_sanity`` runners has this hole across all four modules.
#:
#: ``{module_name: (global names to capture)}``. Restored AFTER ``apply_int_sim_graph``,
#: which re-patches the hooks and would otherwise clobber an earlier restore.
_GLOBAL_STATE_SPEC: dict[str, tuple[str, ...]] = {
    # dual-stream attention (VLM + action expert): per-head q/k/v/logit scales
    "int_attention": ("_Q_SCALE", "_K_SCALE", "_V_SCALE", "_LOGIT_SCALE", "_ATTN_BITS", "_PROB_BITS", "_IO_BITS"),
    # int16 residual stream: 127 per-site _ResSite objects keyed "{kind}:{idx}", each holding
    # frozen s_common/s_y/s_g/s_out and the dyadic (mult, shift) pairs
    "int_residual": ("_SITES", "_QMAX", "TIME_KEYED_SUFFIX", "PER_CHANNEL"),
    # integer RoPE: frozen per-grid scales and dyadic multipliers for q_in/k_in/q_out/k_out
    "int_rope": ("_SCALE", "_DYADIC", "_QMAX", "_TRIG_SCALE"),
    # adaRMS timestep conditioning: the int16 table keyed by flow time, plus its scale
    "int_boundary": ("_TABLE", "_SCALE", "_ENABLED", "_QMAX"),
}

#: Same problem, same fix, for the per-channel variants: their attention scales are per-(H,D)
#: and also live in module globals (the dual-stream attention is a function patch with no
#: module to hang buffers on). Captured only when the perchannel package is importable.
_PERCHANNEL_STATE_SPEC: dict[str, tuple[str, ...]] = {
    "perchannel.attn_patch": ("_SCALES", "_ENABLED", "_BITS", "_PROB_CLIP", "_TILE", "_QK_MODE", "_PROB_QMAX"),
}

#: Deliberately NOT captured, and why. Restoring these would be wrong, not merely redundant.
#:
#: * ``int_residual._COUNTERS`` / ``._KIND`` -- per-call site cursors, reset at the top of
#:   every forward. A stale value would misalign every site key for one pass.
#: * ``int_rope._AMAX``, ``int_boundary._CAPTURE`` -- calibration accumulators, dead once
#:   frozen (the same reason ``*_amax`` buffers are dropped from the state dict).
#: * ``*._CALIBRATING`` / ``._CAPTURING`` -- transient mode flags; inference wants them off,
#:   which is what :func:`_restore_global_state` forces.
_EXCLUDED_GLOBALS = ("_COUNTERS", "_KIND", "_AMAX", "_CAPTURE", "_CALIBRATING", "_CAPTURING")

#: Globals whose absence means the payload cannot drive the graph at all.
_REQUIRED_GLOBALS = {
    "int_attention": ("_Q_SCALE", "_K_SCALE", "_V_SCALE", "_LOGIT_SCALE"),
    "int_residual": ("_SITES",),
}


def _import_int_sim(name: str):
    """Resolve a capture-spec key. ``perchannel.x`` escapes the int_sim package."""
    import importlib

    if name.startswith("perchannel."):
        return importlib.import_module(f"openpi.full_graph_quant.{name}")
    return importlib.import_module(f"openpi.full_graph_quant.int_sim.{name}")


def _to_cpu(v):
    """Deep-copy tensors to CPU so the payload does not pin a device or alias live state."""
    if torch.is_tensor(v):
        return v.detach().cpu().clone()
    if isinstance(v, dict):
        return {k: _to_cpu(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        out = [_to_cpu(x) for x in v]
        return type(v)(out) if not isinstance(v, tuple) else tuple(out)
    return v


def _capture_global_state() -> dict:
    """Snapshot the calibrated module globals from all four glue modules."""
    state: dict[str, dict] = {}
    for mod_name, names in {**_GLOBAL_STATE_SPEC, **_PERCHANNEL_STATE_SPEC}.items():
        mod = _import_int_sim(mod_name)
        state[mod_name] = {n: _to_cpu(getattr(mod, n, None)) for n in names}
    return state


def _restore_global_state(state: dict) -> None:
    """Restore the calibrated globals and force every module out of calibration mode."""
    if not state:
        raise ValueError(
            "payload carries no module-global state. It was written by a path that did not "
            "capture it (e.g. a legacy m*_sanity payload), so the attention, residual, RoPE "
            "and boundary scales cannot be restored."
        )
    for mod_name, names in _REQUIRED_GLOBALS.items():
        got = state.get(mod_name) or {}
        missing = [n for n in names if got.get(n) is None]
        if missing:
            raise ValueError(f"payload is missing required {mod_name} globals: {missing}")
    for mod_name, saved in state.items():
        mod = _import_int_sim(mod_name)
        for n, v in saved.items():
            if v is not None:
                setattr(mod, n, v)
        # inference must never be left in a calibration mode
        for flag in ("_CALIBRATING", "_CAPTURING", "_ATTN_CALIBRATING"):
            if hasattr(mod, flag):
                setattr(mod, flag, False)


def _is_calib_only(key: str) -> bool:
    return any(key.endswith(s) for s in _CALIB_ONLY_SUFFIXES)


def _options_from_meta(opts: dict):
    """``GraphOptions`` from a payload's stored options dict.

    Payloads exported before ``quantize_bias`` existed carry float biases and no ``bias_acc``
    tensors, so that key defaults to False. Keys the dataclass no longer has (the
    ``softmax_impl`` / ``norm_impl`` backend selectors, dropped when exp, divide and sqrt
    became hardware primitives) are ignored with a log line rather than refused.
    """
    from openpi.full_graph_quant.int_sim.graph_builder import GraphOptions

    known = {f.name for f in dataclasses.fields(GraphOptions)}
    merged = {"quantize_bias": False, **opts}
    stale = sorted(k for k in merged if k not in known)
    if stale:
        LOGGER.info("payload options carry keys this build no longer has, ignored: %s", stale)
    return GraphOptions(**{k: v for k, v in merged.items() if k in known})


def dtype_breakdown(sd: dict[str, Any]) -> dict[str, tuple[int, int]]:
    """``{dtype_name: (n_tensors, n_bytes)}`` for a state dict."""
    by: dict[str, list[int]] = collections.defaultdict(lambda: [0, 0])
    for v in sd.values():
        if not torch.is_tensor(v):
            continue
        e = by[str(v.dtype)]
        e[0] += 1
        e[1] += v.numel() * v.element_size()
    return {k: (n, b) for k, (n, b) in by.items()}


def format_breakdown(sd: dict[str, Any]) -> str:
    rows = sorted(dtype_breakdown(sd).items(), key=lambda kv: -kv[1][1])
    total = sum(b for _, b in (v for _, v in rows))
    out = [f"{'dtype':>16} {'tensors':>9} {'bytes':>15} {'GB':>7}"]
    for d, (n, b) in rows:
        out.append(f"{d:>16} {n:>9} {b:>15,} {b / 1e9:>7.3f}")
    out.append(f"{'TOTAL':>16} {sum(n for _, (n, _) in rows):>9} {total:>15,} {total / 1e9:>7.3f}")
    return "\n".join(out)


def export_int_graph(
    model: torch.nn.Module,
    path: str | pathlib.Path,
    *,
    options: Any,
    config_name: str = "pi05_libero",
    graph_report: dict | None = None,
    extra_meta: dict | None = None,
    drop_calib_buffers: bool = True,
) -> dict:
    """Write a standalone int-native payload for an already-swapped model.

    Args:
        model: the model AFTER ``apply_int_sim_graph`` and after scales are frozen.
        options: the ``GraphOptions`` used to build it. Stored so the loader can recreate the
            identical module structure -- this is what makes the payload self-contained.
        graph_report: the dict ``apply_int_sim_graph`` returned, for provenance.

    Returns:
        The metadata dict that was written.
    """
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    sd = model.state_dict()
    kept = {k: v for k, v in sd.items() if not (drop_calib_buffers and _is_calib_only(k))}
    dropped = len(sd) - len(kept)

    opts_dict = dataclasses.asdict(options) if dataclasses.is_dataclass(options) else dict(options)
    meta = {
        "payload_version": PAYLOAD_VERSION,
        "config_name": config_name,
        "options": opts_dict,
        "graph_report": graph_report or {},
        "n_tensors": len(kept),
        "dropped_calib_buffers": dropped,
        "dtype_breakdown": {k: list(v) for k, v in dtype_breakdown(kept).items()},
        "quant_scheme": getattr(model, "quant_scheme", None),
        "global_state": _capture_global_state(),
        **(extra_meta or {}),
    }
    torch.save({"meta": meta, "state_dict": kept}, path)
    LOGGER.info("wrote %s (%d tensors, dropped %d calib buffers)", path, len(kept), dropped)
    LOGGER.info("payload composition:\n%s", format_breakdown(kept))
    return meta


def load_int_graph(
    path: str | pathlib.Path,
    *,
    device: str = "cuda",
    strict: bool = False,
):
    """Rebuild a runnable quantized model from a payload. No FP teacher, no calibration.

    The module structure is recreated by running ``apply_int_sim_graph`` with the stored
    ``GraphOptions`` over a freshly-constructed (uninitialized) ``PI0Pytorch``. Whatever
    scales that pass computes are then overwritten wholesale by the payload, so the absence of
    real FP weights at that point does not matter -- only the resulting module *shapes* do.

    Returns:
        ``(model, meta)``.
    """
    import openpi.training.config as _config
    from openpi.models_pytorch.pi0_pytorch import build_for_loading

    from openpi.full_graph_quant.int_sim.graph_builder import apply_int_sim_graph

    path = pathlib.Path(path)
    # mmap: the payload stays on disk instead of sitting in RAM next to the model it is copied into
    blob = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
    meta, sd = blob["meta"], blob["state_dict"]
    if meta.get("payload_version") != PAYLOAD_VERSION:
        raise ValueError(
            f"payload_version {meta.get('payload_version')} != {PAYLOAD_VERSION}; "
            f"this loader cannot read it"
        )

    cfg = dataclasses.replace(_config.get_config(meta["config_name"]).model, pytorch_compile_mode=None)
    model = build_for_loading(cfg)
    model.paligemma_with_expert.to_bfloat16_for_selected_params("bfloat16")
    model.eval().requires_grad_(False).to(device)

    opts = _options_from_meta(meta["options"])
    apply_int_sim_graph(model, opts)
    # Must come AFTER the swap: apply_int_sim_graph re-patches the hooks and resets the
    # calibration globals in all four glue modules, clobbering any earlier restore.
    _restore_global_state(meta.get("global_state") or {})

    missing, unexpected = model.load_state_dict(sd, strict=strict)
    real_missing = [k for k in missing if not _is_calib_only(k)]
    if real_missing:
        raise ValueError(f"payload is missing {len(real_missing)} non-calibration tensors, e.g. {real_missing[:5]}")
    if unexpected:
        raise ValueError(f"payload has {len(unexpected)} unexpected tensors, e.g. {unexpected[:5]}")
    LOGGER.info(
        "loaded %s: %d tensors, %d calibration buffers left at their init values",
        path, len(sd), len(missing),
    )
    return model, meta


def policy_from_int_graph(path, *, device: str = "cuda", num_steps: int = 8):
    """Load a payload and wrap it in a servable ``Policy``.

    The counterpart to ``--export``. Without this, an exported payload is write-only: the
    serve scripts could only build a graph from the FP teacher, never load one, which is the
    same flaw that made every old ``m*_payload.pt`` useless.

    Needs the payload plus ``outputs/teacher_pytorch/assets/`` for the normalization stats --
    a few KB, not the 7 GB of weights. Note this is **not** a speedup: measured 159 s to load
    strict int16 versus ~110 s to build it, because ``load_int_graph`` still constructs the
    model and applies the full swap before reading 8.3 GB from disk. What it buys is serving
    without the FP teacher or the calibration set. ``Policy.__init__`` binds ``model.sample_actions``,
    which ``load_int_graph`` has already rebound to the integer Euler, so no manual rebind is
    needed here.
    """
    import openpi.models.model as _model_mod
    import openpi.policies.policy as _policy
    import openpi.training.checkpoints as _checkpoints
    import openpi.training.config as _config
    import openpi.transforms as transforms
    from openpi.repo_paths import REPO

    model, meta = load_int_graph(path, device=device)
    cfg = _config.get_config(meta["config_name"])
    data_config = cfg.data.create(cfg.assets_dirs, cfg.model)
    if data_config.asset_id is None:
        raise ValueError("asset id is required to load norm stats")
    try:
        norm_stats = _checkpoints.load_norm_stats(REPO / "outputs/teacher_pytorch/assets", data_config.asset_id)
    except FileNotFoundError:
        norm_stats = data_config.norm_stats

    policy = _policy.Policy(
        model,
        transforms=[
            transforms.InjectDefaultPrompt(None),
            *data_config.data_transforms.inputs,
            transforms.Normalize(norm_stats, use_quantiles=data_config.use_quantile_norm),
            *data_config.model_transforms.inputs,
        ],
        output_transforms=[
            *data_config.model_transforms.outputs,
            transforms.Unnormalize(norm_stats, use_quantiles=data_config.use_quantile_norm),
            *data_config.data_transforms.outputs,
        ],
        sample_kwargs={"num_steps": num_steps},
        metadata=cfg.policy_metadata,
        is_pytorch=True,
        pytorch_device=device,
    )
    LOGGER.info("serving from payload %s (scheme=%s)", path, meta.get("quant_scheme"))
    return policy, meta
