"""Integer RMSNorm / LayerNorm cores on the target NNE.

Hardware primitives assumed, and nothing else:

* integer multiply and accumulate (the sums of ``x`` and ``x**2``)
* the expectation ``sum(x) / C`` (LayerNorm's mean) -- an integer divide by a constant
* the square root of an integer: RMSNorm's denominator ``sqrt(sum x_i**2)``, LayerNorm's
  ``sqrt(variance)``
* the per-element integer divide ``x / denom``

    RMSNorm     y = (x << 30) / sqrt(sum(x**2) + eps_int)
    LayerNorm   xc = x - round(sum(x) / C);   y = (xc << 30) / sqrt(sum(xc**2) + eps_int)

``y`` is an int64 on a fixed Q30 grid whose real value is ``y * sqrt(C) / 2**30``
(:func:`norm_dequant_scale`), since ``x / rms(x) = x * sqrt(C) / sqrt(sum x**2)``. The
gamma / adaRMS affine and the int16 output requant are the bridges' job (graph_builder
``BridgedIntRMSNorm`` / ``BridgedIntLayerNorm``), which fold ``sqrt(C) / 2**30`` into their
dyadic multipliers.

Widths. int16 codes squared and summed over ``C <= 16384`` stay below ``2**45``; ``x << 30``
is below ``2**45``; the quotient is at most ``2**30`` because ``|x| <= sqrt(sum x**2)``.
"""

from __future__ import annotations

import math

import torch

#: Fraction bits of the core's output grid.
NORM_FRAC_BITS = 30


def _isqrt_round(v: torch.Tensor) -> torch.Tensor:
    """Hardware sqrt port model: the correctly rounded square root of a non-negative int64.

    Exact for ``v < 2**53``; the sums here are below ``2**45``.
    """
    return torch.round(torch.sqrt(v.to(torch.float64))).to(torch.int64)


def _div_round(num: torch.Tensor, den: torch.Tensor) -> torch.Tensor:
    """Hardware integer divide, round half away from zero. ``num`` signed, ``den > 0``."""
    sign = torch.where(num >= 0, 1, -1).to(torch.int64)
    return sign * torch.div(num.abs() + den // 2, den, rounding_mode="floor")


def eps_to_int_sum(eps: float, act_scale: float, hidden_size: int) -> int:
    """``eps`` in the sum-of-squares domain: ``sum(x**2) + eps_int`` matches ``C * (ms + eps)``."""
    s = max(float(act_scale), 1e-12)
    return max(1, int(round(float(eps) / (s * s) * float(hidden_size))))


def norm_dequant_scale(hidden_size: int) -> float:
    """Real value of one code on the core's Q30 output grid."""
    return math.sqrt(float(hidden_size)) / float(1 << NORM_FRAC_BITS)


def dequant_int_norm(y64: torch.Tensor, hidden_size: int) -> torch.Tensor:
    return y64.to(torch.float32) * norm_dequant_scale(hidden_size)


def _normalize(x64: torch.Tensor, sum_sq: torch.Tensor, eps_int: int) -> torch.Tensor:
    """``(x << 30) / sqrt(sum_sq + eps_int)``: one sqrt per row, one divide per element."""
    denom = _isqrt_round((sum_sq + int(eps_int)).clamp(min=1)).clamp(min=1)
    return _div_round(x64 << NORM_FRAC_BITS, denom)


def int_rmsnorm_core64(
    x: torch.Tensor,
    *,
    eps: float = 1e-6,
    act_scale: float = 1.0,
    hidden_size: int | None = None,
) -> torch.Tensor:
    """RMSNorm core (no affine): int16/int8 codes in, int64 codes on the Q30 grid out.

    int64 input is the per-channel path: int8 per-channel codes already widened onto one common
    grid inside the box (see graph_builder._norm_input_q).
    """
    if x.dtype not in (torch.int8, torch.int16, torch.int64):
        raise TypeError(f"int_rmsnorm_core64 expects int8/int16 (or widened int64), got {x.dtype}")
    c = hidden_size if hidden_size is not None else x.shape[-1]
    x64 = x.to(torch.int64)
    sum_sq = (x64 * x64).sum(dim=-1, keepdim=True)
    return _normalize(x64, sum_sq, eps_to_int_sum(eps, act_scale, c))


def int_layernorm_core64(
    x: torch.Tensor,
    *,
    eps: float = 1e-5,
    act_scale: float = 1.0,
    hidden_size: int | None = None,
) -> torch.Tensor:
    """LayerNorm core (no affine): int16/int8 codes in, int64 codes on the Q30 grid out."""
    if x.dtype not in (torch.int8, torch.int16, torch.int64):
        raise TypeError(f"int_layernorm_core64 expects int8/int16 (or widened int64), got {x.dtype}")
    c = hidden_size if hidden_size is not None else x.shape[-1]
    x64 = x.to(torch.int64)
    mean = _div_round(x64.sum(dim=-1, keepdim=True), torch.tensor(c, dtype=torch.int64, device=x.device))
    xc = x64 - mean
    sum_sq = (xc * xc).sum(dim=-1, keepdim=True)
    return _normalize(xc, sum_sq, eps_to_int_sum(eps, act_scale, c))
