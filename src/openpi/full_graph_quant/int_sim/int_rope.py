"""Integer RoPE for the strict-glue milestone (device-parity gap closure).

On RAP1 there is no float datapath: sin/cos become position-indexed int16
LUTs and the rotation ``q' = q·cos + rotate_half(q)·sin`` is integer
multiply → int32 accumulate → dyadic requant back to an int16 grid. This
module models exactly that. Quantizing cos/sin at use time with a fixed
grid is semantically identical to a precomputed LUT (the values are a
deterministic function of position).

Patched at ``modeling_gemma.apply_rotary_pos_emb`` — a single module-level
function that both the HF prefix path (GemmaAttention.forward) and the
openpi dual-stream loop resolve at call time, so one patch covers all
Gemma RoPE sites. SigLIP has no RoPE (learned position embeddings; see
int_residual.py for that add).

Scales: per-head amax for q/k inputs and outputs (heads differ ~1.5× in
range), shared globally across layers — same design as the M4 attention
scales. cos/sin use a fixed exact grid (range ⊆ [-1, 1] ⇒ scale 1/32767).
"""

from __future__ import annotations

import logging
from typing import Optional

import torch

from openpi.full_graph_quant.int_sim.requant import (
    RoundingMode,
    _round_div_pow2,
    decompose_scale_ratio,
)

LOGGER = logging.getLogger("full_graph_quant.int_sim.int_rope")

_QMAX = 32767
_TRIG_SCALE = 1.0 / _QMAX  # cos/sin ∈ [-1, 1] (attention_scaling = 1 for Gemma)

_USE_INTEGER_ROPE = False
_CALIBRATING = False
_ROUNDING: RoundingMode = "rne"
# Per-head amax, sized on first observation (q heads may differ from kv heads).
_AMAX: dict[str, Optional[torch.Tensor]] = {"q_in": None, "k_in": None, "q_out": None, "k_out": None}
_SCALE: dict[str, Optional[torch.Tensor]] = {"q_in": None, "k_in": None, "q_out": None, "k_out": None}
# Dyadic requant params per head: ratio = (s_in · s_trig) / s_out → (m, n).
_DYADIC: dict[str, Optional[list[tuple[int, int]]]] = {"q": None, "k": None}
_ORIG_APPLY = None


def _per_head_amax(x: torch.Tensor) -> torch.Tensor:
    """x: (B, H, S, D) → (H,) amax."""
    return x.detach().float().abs().amax(dim=(0, 2, 3)).clamp_min(1e-8)


def _update(slot: str, x: torch.Tensor) -> None:
    a = _per_head_amax(x).cpu()
    cur = _AMAX[slot]
    _AMAX[slot] = a if cur is None else torch.maximum(cur, a)


def enable_rope_calibration() -> None:
    """Start recording per-head amax for the q/k inputs and outputs."""
    global _CALIBRATING
    _CALIBRATING = True
    for k in _AMAX:
        _AMAX[k] = None


def freeze_rope_scales() -> None:
    """Freeze the four per-head grids and precompute their dyadic multipliers."""
    global _CALIBRATING
    _CALIBRATING = False
    if _AMAX["q_in"] is None:
        LOGGER.warning("freeze_rope_scales: no amax collected; integer RoPE will use unit scales")
        return
    for k in _AMAX:
        _SCALE[k] = (_AMAX[k] / _QMAX).float()
    for which in ("q", "k"):
        s_in = _SCALE[f"{which}_in"]
        s_out = _SCALE[f"{which}_out"]
        _DYADIC[which] = [
            decompose_scale_ratio(float(s_in[h]) * _TRIG_SCALE / float(s_out[h]))
            for h in range(s_in.numel())
        ]
    LOGGER.info(
        "rope scales frozen: q heads=%d amax=%s",
        int(_AMAX["q_in"].numel()),
        [round(float(v), 3) for v in _AMAX["q_in"].tolist()[:4]],
    )


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def _quantize_per_head(x: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    s = scale.to(device=x.device, dtype=torch.float32).view(1, -1, 1, 1).clamp_min(1e-12)
    return torch.round(x.float() / s).clamp(-_QMAX, _QMAX).to(torch.int64) #shared pre-rope scale


def _int_rope_one(x: torch.Tensor, cos_q: torch.Tensor, sin_q: torch.Tensor, which: str) -> torch.Tensor:
    """Integer rotation of one stream (q or k). x float (B,H,S,D) → float on out grid."""
    from openpi.full_graph_quant.int_sim import audit

    # takes the concat'd q and k across experts and pushes to same scale
    #remember query has 8 diff scales, one per head

    # say we have a key matrix from gemma expert and action expert
    # from gemma: acc value is 12000, scale= s_x1*s_w1= 2.6e-4. so float value is 3.12
    #from action expert: acc value is 2500, scale= s_x2*s_w2= 1.25e-3. so float value is 3.5
    # concat both floats, then multiply by some large scale to convert them to ints
    # during calibration, we found k_in to be 1.0e-4, so thats whats being multiplied by the entire matrix
    # during quantize_per_head
    # for dyadic quantization this is just stored as acc, with scale (s_x1·s_w1 / k_in)

    s_in = _SCALE[f"{which}_in"] 
    s_out = _SCALE[f"{which}_out"] #reads from input/output stored
    x_q = _quantize_per_head(x, s_in) #just one head for k
    acc = x_q * cos_q + _rotate_half(x_q) * sin_q #rope
    out = torch.empty_like(acc)
    for h, (m, n) in enumerate(_DYADIC[which]):
        out[:, h] = _round_div_pow2(acc[:, h] * m, n, _ROUNDING)
    out = out.clamp(-_QMAX, _QMAX)

    #requantized, w/ dyadic scales
    if audit.ENABLED:
        audit.record_int("gemma_rope", f"{which}_in_int16", x_q, qmax=_QMAX)
        audit.record_int("gemma_rope", "trig_lut_int16", cos_q, qmax=_QMAX)
        audit.record_int("gemma_rope", f"{which}_out_int16", out, qmax=_QMAX)
    return out.float() * s_out.to(out.device).view(1, -1, 1, 1) #returns dequantized wrt to s_out

    #input to int_attention.py:155


def integer_apply_rotary_pos_emb(q, k, cos, sin, position_ids=None, unsqueeze_dim=1):
    #q and k vectors come in with s_x*s_w scales as int.floats()
    
    cos_u = cos.unsqueeze(unsqueeze_dim)
    sin_u = sin.unsqueeze(unsqueeze_dim)

    if not _USE_INTEGER_ROPE or _CALIBRATING or _DYADIC["q"] is None:
        q_embed = (q * cos_u) + (_rotate_half(q) * sin_u)
        k_embed = (k * cos_u) + (_rotate_half(k) * sin_u)
        if _CALIBRATING:
            _update("q_in", q)
            _update("k_in", k)
            _update("q_out", q_embed)
            _update("k_out", k_embed)
        return q_embed, k_embed

    # turn cos and sin into int16 lut
    #cos of 1->32767.0. basically rescale to units of 1/32767
    cos_q = torch.round(cos_u.float() / _TRIG_SCALE).clamp(-_QMAX, _QMAX).to(torch.int64)
    sin_q = torch.round(sin_u.float() / _TRIG_SCALE).clamp(-_QMAX, _QMAX).to(torch.int64)

    #rope-ing the q/k
    q_embed = _int_rope_one(q, cos_q, sin_q, "q").to(q.dtype)
    k_embed = _int_rope_one(k, cos_q, sin_q, "k").to(k.dtype)
    return q_embed, k_embed


def patch_integer_rope(*, rounding: RoundingMode = "rne", bits: int = 16) -> None:
    """Monkeypatch Gemma ``apply_rotary_pos_emb`` (covers prefix + dual-stream).

    ``bits`` sets the q/k I/O grids and the sin/cos LUT width (16 = strict, 8 = all-int8).
    """
    global _USE_INTEGER_ROPE, _ROUNDING, _ORIG_APPLY, _QMAX, _TRIG_SCALE
    import transformers.models.gemma.modeling_gemma as hf_gemma

    _ROUNDING = rounding
    _QMAX = (1 << (int(bits) - 1)) - 1
    _TRIG_SCALE = 1.0 / _QMAX
    if _ORIG_APPLY is None:
        _ORIG_APPLY = hf_gemma.apply_rotary_pos_emb
    hf_gemma.apply_rotary_pos_emb = integer_apply_rotary_pos_emb
    _USE_INTEGER_ROPE = True
    LOGGER.info("patched apply_rotary_pos_emb with integer RoPE (rounding=%s)", rounding)


def unpatch_integer_rope() -> None:
    global _USE_INTEGER_ROPE
    _USE_INTEGER_ROPE = False
    if _ORIG_APPLY is not None:
        import transformers.models.gemma.modeling_gemma as hf_gemma

        hf_gemma.apply_rotary_pos_emb = _ORIG_APPLY
