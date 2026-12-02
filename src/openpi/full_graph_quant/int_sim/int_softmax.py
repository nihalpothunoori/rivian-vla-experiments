"""Integer softmax on the target NNE: integer max-subtract, the hardware exp, an integer row
sum and the hardware integer divide.

    x = logit - rowmax                        int32 difference, every x <= 0
    w = exp(x * S)                            exp unit -> integer weights on the 2**-16 grid
    p = (w * qmax + sum(w) // 2) // sum(w)    integer divide, round half up, qmax = 2**prob_bits - 1

``S`` is the per-head logit scale (a calibration constant). The exponential and the divider
are the two primitives the hardware provides for this op, so they are the only two things
modelled beyond integer add / compare / accumulate:

* :func:`exp_q16` is the exp unit's port model: signed codes with their scale in, the
  correctly rounded ``exp`` on a fixed 16-bit fraction grid out. The unit's internal
  arithmetic is not simulated.
* :func:`int_normalize` is the divider: ``round(w * qmax / denom)``. The numerator is at most
  ``65535 * 65535 < 2**32``; the denominator at most ``S_k * 65535``.

Blocked keys get exactly zero weight before the row sum, and a fully blocked row returns all
zeros. Each code is rounded on its own, so a row sums to ``qmax`` give or take at most
``S_k / 2`` codes; nothing re-touches the row afterwards.
"""

from __future__ import annotations

import torch

#: Fraction bits of the exp unit's output grid: exp(0) = 1.0 -> 2**16, clipped to 2**16 - 1.
_W_BITS = 16
_W_MAX = (1 << _W_BITS) - 1


def _scale_like(logit_scale, x: torch.Tensor) -> torch.Tensor:
    """``logit_scale`` as a float64 tensor broadcastable against ``x`` (scalar or per head)."""
    if not isinstance(logit_scale, torch.Tensor):
        logit_scale = torch.tensor(float(logit_scale), dtype=torch.float64)
    s = logit_scale.to(device=x.device, dtype=torch.float64)
    while s.ndim < x.ndim:
        s = s.unsqueeze(-1)
    return s


def exp_q16(x_q: torch.Tensor, *, logit_scale) -> torch.Tensor:
    """Hardware exp: ``exp(x_q * logit_scale)`` as int64 weights on the ``2**-16`` grid.

    ``x_q`` are max-subtracted logit codes (int32, <= 0); ``logit_scale`` is a float or a tensor
    broadcastable to ``x_q``. Output is in ``[0, 65535]``: a key far enough below the row max
    rounds to exactly 0 rather than being floored at 1 code.
    """
    s = _scale_like(logit_scale, x_q)
    w = torch.exp(x_q.to(torch.float64).clamp(max=0) * s) * float(1 << _W_BITS)
    return torch.round(w).clamp(0, _W_MAX).to(torch.int64)


def _div_round(num: torch.Tensor, den: torch.Tensor) -> torch.Tensor:
    """Hardware integer divide, round half up, for ``num, den >= 0``. ``den == 0`` gives 0."""
    safe = den.clamp(min=1)
    q = torch.div(num + safe // 2, safe, rounding_mode="floor")
    return torch.where(den > 0, q, torch.zeros_like(q))


def int_normalize(w: torch.Tensor, denom: torch.Tensor, *, prob_bits: int) -> torch.Tensor:
    """Integer weights + row sums -> int32 probability codes on the ``2**prob_bits - 1`` grid.

    One hardware divide per element. Shared by the eager path and flash attention's two-pass
    branch so both land on the identical grid.
    """
    qmax = (1 << prob_bits) - 1
    return _div_round(w.to(torch.int64) * qmax, denom.to(torch.int64)).clamp(0, qmax).to(torch.int32)


def int_softmax(
    logits_i16: torch.Tensor,
    *,
    logit_scale: torch.Tensor | float,
    prob_bits: int = 16,
    blocked: torch.Tensor | None = None,
) -> torch.Tensor:
    """Integer softmax over the last dim. Returns int32 codes on the ``1 / (2**prob_bits - 1)`` grid.

    Args:
        logits_i16: int16/int32 logit codes, any leading shape.
        logit_scale: per-tensor float or tensor broadcastable to the logits, code -> real.
        prob_bits: output grid width. 16 in production: the action expert attends over 978
            keys, so a near-uniform row needs 1/978 = 0.00102 while a 1/255 grid rounds every
            entry toward zero (worth 0.134 corr at S=978).
        blocked: bool mask of keys that must get exactly zero weight.
    """
    # 1. max-subtract in the integer domain. The difference is kept as int32: two int16 codes
    #    differ by at most 65534, so nothing saturates and a key a full range below the row
    #    max really does get ~0 weight.
    m = logits_i16.amax(dim=-1, keepdim=True)
    shifted = logits_i16.to(torch.int32) - m.to(torch.int32)

    # 2. exp unit -> integer weights
    w = exp_q16(shifted, logit_scale=logit_scale)
    if blocked is not None:
        w = torch.where(blocked, torch.zeros_like(w), w)

    # 3. integer row sum, then the divider
    denom = w.sum(dim=-1, keepdim=True)
    return int_normalize(w, denom, prob_bits=prob_bits)


def dequant_probs(probs_u: torch.Tensor, *, prob_bits: int = 16) -> torch.Tensor:
    qmax = float((1 << prob_bits) - 1)
    return probs_u.float() / qmax
