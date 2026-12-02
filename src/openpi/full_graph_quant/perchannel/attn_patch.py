"""Route ``int_sim``'s attention through the per-channel flash kernel.

``int_sim.int_attention.integer_attention`` is handed static **per-head** scales (shape
``(H,)``). The per-channel variants need **per-(head, head_dim)** scales, shape ``(H, D)``,
which is a different calibration product -- so this module runs its own calibration pass and
then swaps the whole attention core for ``perchannel.flash_attention.int_flash_attention``.

Wired the same way ``int_flash`` is: ``integer_attention`` delegates here behind a flag, so the
existing ``eager_attention_forward`` patch and all of ``graph_builder``'s plumbing keep working.
That covers the **ViT**, the **VLM** and the **action expert**, because every int_sim attention
site funnels through ``integer_attention``.

Scales are keyed by attention geometry
--------------------------------------
The three transformers do not share a head geometry -- measured on the real model, the SigLIP
ViT and the Gemma VLM/expert differ (head_dim 72 vs 256). A single global ``(H, D)`` buffer
cannot hold both, and an earlier version that tried raised on the first ViT call. So scales are
kept per ``(H, head_dim)``.

Sharing one scale set across every layer of the same geometry matches the granularity
``int_attention`` already uses: it keeps exactly one ``_Q_SCALE`` of shape ``(H,)`` for the
whole dual-stream stack.

No dynamic quantization
-----------------------
Scales are calibrated once and frozen, like the rest of the graph. During calibration the
kernel is bypassed (float attention runs, ranges are observed); afterwards the frozen
:class:`PerChannelScales` are used for every call and nothing is derived from the input.
``int_flash_attention`` itself raises if handed no scales.

State lives in module globals because the dual-stream attention is a *function* patch with no
module to hang buffers on -- the same reason ``int_attention`` does it. That is only safe
because ``int_sim/export.py`` captures these globals; the names here are registered in its
``_PERCHANNEL_STATE_SPEC``, so a payload round-trips.
"""

from __future__ import annotations

import logging

import torch

from openpi.full_graph_quant.perchannel.flash_attention import PROB_QMAX
from openpi.full_graph_quant.perchannel.flash_attention import PerChannelCalibrator
from openpi.full_graph_quant.perchannel.flash_attention import PerChannelScales
from openpi.full_graph_quant.perchannel.flash_attention import int_flash_attention

LOGGER = logging.getLogger("full_graph_quant.perchannel.attn_patch")

_ENABLED = False
_CALIBRATING = False
#: Frozen scales, keyed by ``(H, head_dim)``. Captured by ``int_sim/export.py``.
_SCALES: dict[tuple[int, int], PerChannelScales] = {}
_CALIBRATORS: dict[tuple[int, int], PerChannelCalibrator] = {}
_BITS = 16
_PROB_CLIP = "absmax"
_TILE = 128
_QK_MODE = "exact"
_PROB_QMAX = PROB_QMAX


def enable_perchannel_attn(
    *,
    bits: int = 16,
    prob_clip: str = "absmax",
    tile: int = 128,
    qk_mode: str = "exact",
    prob_qmax: int = PROB_QMAX,
) -> None:
    """Route ``integer_attention`` through the per-channel flash kernel."""
    global _ENABLED, _BITS, _PROB_CLIP, _TILE, _QK_MODE, _PROB_QMAX  # noqa: PLW0603
    if bits not in (8, 16):
        raise ValueError(f"bits must be 8 or 16, got {bits}")
    _ENABLED = True
    _BITS, _PROB_CLIP, _TILE = int(bits), str(prob_clip), int(tile)
    _QK_MODE, _PROB_QMAX = str(qk_mode), int(prob_qmax)
    LOGGER.info(
        "per-channel attention ENABLED (bits=%d, prob_clip=%s, tile=%d, qk_mode=%s)",
        _BITS,
        _PROB_CLIP,
        _TILE,
        _QK_MODE,
    )


def disable_perchannel_attn() -> None:
    """Restore int_sim's per-tensor attention core."""
    global _ENABLED  # noqa: PLW0603
    _ENABLED = False


def is_enabled() -> bool:
    """Whether the per-channel attention core is currently installed."""
    return _ENABLED


def reset() -> None:
    """Drop all calibration and frozen state. Mainly for tests."""
    global _CALIBRATING  # noqa: PLW0603
    _CALIBRATING = False
    _SCALES.clear()
    _CALIBRATORS.clear()


def enable_calibration() -> None:
    """Start observing per-channel ranges. Float attention runs while this is on."""
    global _CALIBRATING  # noqa: PLW0603
    _CALIBRATING = True
    _CALIBRATORS.clear()
    LOGGER.info("per-channel attention calibration started")


def freeze_scales() -> None:
    """Freeze every observed geometry into static :class:`PerChannelScales`."""
    global _CALIBRATING  # noqa: PLW0603
    if not _CALIBRATORS:
        raise ValueError("freeze_scales() before enable_calibration(); nothing was observed")
    _SCALES.clear()
    for key, cal in _CALIBRATORS.items():
        _SCALES[key] = cal.freeze(bits=_BITS, prob_qmax=_PROB_QMAX, prob_clip=_PROB_CLIP)
    _CALIBRATING = False
    LOGGER.info("per-channel attention scales frozen for %d geometries: %s", len(_SCALES), sorted(_SCALES))


def _key(q: torch.Tensor) -> tuple[int, int]:
    """``(H, head_dim)`` -- what distinguishes the ViT from the VLM/expert."""
    return (int(q.shape[1]), int(q.shape[-1]))


def scales(key: tuple[int, int] | None = None):
    """All frozen scales, or the set for one geometry."""
    return _SCALES if key is None else _SCALES.get(key)


def observe_if_calibrating(query, key, value, probs=None) -> None:
    """Observe per-channel ranges from int_sim's OWN attention calibration branches.

    Necessary because those branches short-circuit: while ``_ATTN_CALIBRATING`` is set,
    ``integer_eager_attention_forward`` runs float attention and returns without ever reaching
    ``integer_attention``, so the delegation there never fires during calibration. Both
    branches -- dual-stream (VLM + action expert) and the SigLIP ViT wrapper -- call this, so
    all three transformers contribute.
    """
    if not (_ENABLED and _CALIBRATING):
        return
    cal = _CALIBRATORS.setdefault(_key(query), PerChannelCalibrator())
    cal.observe(query, key, value)
    if probs is not None and _PROB_CLIP in ("asym", "mse"):
        m = probs.detach().amax(dim=-1, keepdim=True).clamp_min(1e-30)
        cal.observe_probs(probs.detach() / m)


def _float_attention(q, k, v, mask, scaling):
    """Reference path, used only while calibrating."""
    s = torch.matmul(q.float(), k.float().transpose(-1, -2)) * float(scaling)
    if mask is not None:
        s = s + mask[:, :, :, : k.shape[-2]].float()
    p = torch.softmax(s, dim=-1)
    return torch.matmul(p, v.float()), p


def attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: torch.Tensor | None,
    scaling: float,
    *,
    audit_site: str = "attn",
):
    """Per-channel attention with the same ``(out, probs)`` contract as ``integer_attention``.

    ``out`` comes back transposed to ``(B, S, H, D)``, matching what ``integer_attention``
    hands to its callers.
    """
    if _CALIBRATING:
        out, probs = _float_attention(query, key, value, attention_mask, scaling)
        observe_if_calibrating(query, key, value, probs)
        return out.transpose(1, 2).contiguous().to(query.dtype), probs.to(query.dtype)

    sc = _SCALES.get(_key(query))
    if sc is None:
        raise ValueError(
            f"per-channel attention has no frozen scales for geometry {_key(query)} "
            f"(have {sorted(_SCALES)}). Run enable_calibration(), a calibration pass covering "
            f"every attention site, then freeze_scales(). This graph has no dynamic "
            f"quantization, so scales cannot be inferred at runtime."
        )
    out = int_flash_attention(
        query,
        key,
        value,
        bits=_BITS,
        attn_scale=float(scaling),
        mask=attention_mask[:, :, :, : key.shape[-2]] if attention_mask is not None else None,
        tile=_TILE,
        prob_qmax=_PROB_QMAX,
        qk_mode=_QK_MODE,
        prob_clip=_PROB_CLIP,
        scales=sc,
    )
    # The full S x S probability matrix is never materialized -- that is the point. Callers
    # needing it must use the eager path; the empty tensor keeps the 2-tuple contract explicit.
    return out.transpose(1, 2).contiguous().to(query.dtype), torch.empty(0, device=query.device)
