"""The one surviving piece of the M7 mixed-precision descent: its precision map.

The descent itself -- rotated-teacher snapshot, per-trial rebuild/recalibrate/eval over
the span table -- was deleted 2026-09-08. It had no callers; M7 is finished and superseded
by ``hybrid_v2``, and its result is on disk at ``outputs/pi05_libero_w16_mixed/sanity.json``,
which is what the two live callers actually read.

``build_w8a8_precision_map`` expands the accepted W8A8 span prefixes from that JSON into a
per-module map. Imported by ``serve_int_sim_policy.py`` (``--variant m7``/``hybrid``) and
``hybrid_v2/assignment.py``.

Norm modules stay W16A16 even inside a descended span: int8-starved norm statistics were the
M3 root-cause hypothesis, and norms are bandwidth-cheap. That exclusion is the reason this
function exists rather than callers doing a prefix match themselves.
"""

from __future__ import annotations

import logging

from torch import nn

LOGGER = logging.getLogger("full_graph_quant.descent.harness")


def _is_norm_module(mod: nn.Module) -> bool:
    """Norms are excluded from W8A8 spans: int8-starved norm statistics were the M3 failure."""
    return type(mod).__name__ == "GemmaRMSNorm" or isinstance(mod, nn.LayerNorm)


def build_w8a8_precision_map(model: nn.Module, prefixes: list[str]) -> dict[str, str]:
    """Expand accepted span prefixes into ``{module_name: "w8a8"}``, norms excluded."""
    pm: dict[str, str] = {}
    for name, mod in model.named_modules():
        if not name:  # the root module; never matches a span prefix
            continue
        if not any(name == p or name.startswith(p + ".") for p in prefixes):
            continue
        if _is_norm_module(mod):
            continue
        pm[name] = "w8a8"
    return pm
