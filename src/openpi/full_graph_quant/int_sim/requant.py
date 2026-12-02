"""Dyadic requant primitives for RAP1 bit-exact integer simulation.

Open platform questions (Section 0) still pending; defaults here are explicit and
overridable so answers from Vamsi's team can land without rewriting callers:

- rounding_mode: default ``rne`` (IEEE round-to-nearest-even)
- saturation: clamp to dtype min/max after rounding
- per-channel / bucketed multipliers: supported in this sim regardless of HW
"""

from __future__ import annotations

from enum import Enum
from typing import Literal

import torch

RoundingMode = Literal["rne", "half_up"]
OutDType = Literal["int8", "int16"]


class Rounding(str, Enum):
    RNE = "rne"
    HALF_UP = "half_up"


def qmax_for_dtype(dtype: OutDType | torch.dtype) -> int:
    if dtype in ("int8", torch.int8):
        return 127
    if dtype in ("int16", torch.int16):
        return 32767
    raise ValueError(f"unsupported dtype {dtype}")


def storage_dtype(dtype: OutDType | torch.dtype) -> torch.dtype:
    if dtype in ("int8", torch.int8):
        return torch.int8
    if dtype in ("int16", torch.int16):
        return torch.int16
    raise ValueError(f"unsupported dtype {dtype}")

#integer equivalent to round(x*M0/(2^e)). Since this a float op this is the integer workarond:
def _round_div_pow2(x: torch.Tensor, shift: int, mode: RoundingMode) -> torch.Tensor:
    """Integer divide by 2**shift with configurable rounding. ``x`` is int64."""
    if shift < 0:
        raise ValueError(f"shift must be >= 0, got {shift}")
    if shift == 0:
        return x
    # Work in int64; keep sign.
    x = x.to(torch.int64)
    half = torch.tensor(1 << (shift - 1), dtype=torch.int64, device=x.device)
    if mode == "half_up":
        # Toward +inf on ties for positive; toward -inf on ties for negative
        # (classic round-half-away-from-zero via abs then restore sign).
        sign = torch.where(x >= 0, torch.ones_like(x), -torch.ones_like(x))
        ax = x.abs()
        return sign * ((ax + half) >> shift)

    #right shift, divide by 2^shift
    sign = torch.where(x >= 0, torch.ones_like(x), -torch.ones_like(x))
    ax = x.abs()
    q = ax >> shift
    #extracts remainder
    rem = ax & ((1 << shift) - 1)
    # Round up when rem > half, or rem == half and q is odd.
    bump = (rem > half.item()) | ((rem == half.item()) & ((q & 1) == 1))
    q = q + bump.to(torch.int64) #rounds
    return sign * q


def _round_div_pow2_tensor(x: torch.Tensor, shift: torch.Tensor, mode: RoundingMode) -> torch.Tensor:
    """Vectorized ``_round_div_pow2`` with a per-element int64 shift tensor.

    Elementwise identical to the scalar path; shift == 0 entries pass through.
    """
    x = x.to(torch.int64)
    shift = shift.to(device=x.device, dtype=torch.int64)
    sh = shift.clamp_min(1)  # avoid UB for shift==0; masked back below
    half = torch.bitwise_left_shift(torch.ones_like(sh), sh - 1)
    sign = torch.where(x >= 0, torch.ones_like(x), -torch.ones_like(x))
    ax = x.abs()
    if mode == "half_up":
        q = torch.bitwise_right_shift(ax + half, sh)
    else:
        q = torch.bitwise_right_shift(ax, sh)
        rem = torch.bitwise_and(ax, torch.bitwise_left_shift(torch.ones_like(sh), sh) - 1)
        bump = (rem > half) | ((rem == half) & ((q & 1) == 1))
        q = q + bump.to(torch.int64)
    out = sign * q
    return torch.where(shift == 0, x, out)


def requantize(
    acc: torch.Tensor,
    multiplier: int | torch.Tensor,
    shift: int | torch.Tensor,
    *,
    out_dtype: OutDType = "int8",
    rounding: RoundingMode = "rne",
    saturate: bool = True,
) -> torch.Tensor:
    """Dyadic requant: ``out = round(acc * multiplier / 2**shift)``.

    ``acc`` is int32 (or wider). ``multiplier`` / ``shift`` may be scalars or
    broadcastable tensors (per-channel: last-dim aligned).
    """
    if acc.dtype not in (torch.int32, torch.int64):
        raise TypeError(f"acc must be int32/int64, got {acc.dtype}")
    x = acc.to(torch.int64)
    m = torch.as_tensor(multiplier, device=x.device, dtype=torch.int64)
    # Product in int64 (caller must ensure no overflow for chosen m,|acc|).
    prod = x * m

    if torch.is_tensor(shift) and shift.ndim > 0:
        # Per-element / per-channel shifts, fully vectorized (bit-exact with
        # the scalar _round_div_pow2 path — same integer ops elementwise).
        shift_t = shift.to(device=x.device, dtype=torch.int64)
        while shift_t.ndim < prod.ndim:
            shift_t = shift_t.unsqueeze(0)
        shift_b = torch.broadcast_to(shift_t, prod.shape)
        out = _round_div_pow2_tensor(prod, shift_b, rounding)
    else:
        s = int(shift) if not torch.is_tensor(shift) else int(shift.reshape(-1)[0].item())
        out = _round_div_pow2(prod, s, rounding)

    qmax = qmax_for_dtype(out_dtype)
    qmin = -qmax  # symmetric; int8 uses [-127,127] in this stack (no -128 usage)
    if saturate:
        out = out.clamp(qmin, qmax)
    return out.to(storage_dtype(out_dtype))


def requantize_per_channel(
    acc: torch.Tensor,
    multipliers: torch.Tensor,
    shifts: torch.Tensor | int,
    *,
    out_dtype: OutDType = "int8",
    rounding: RoundingMode = "rne",
    saturate: bool = True,
    channel_dim: int = -1,
) -> torch.Tensor:
    """Per-channel dyadic requant along ``channel_dim`` (default last)."""
    m = multipliers.to(device=acc.device, dtype=torch.int64)
    if m.ndim != 1:
        raise ValueError(f"multipliers must be 1D (C,), got {tuple(m.shape)}")
    # Move channel to last for broadcasting, then restore.
    x = acc.to(torch.int64)
    if channel_dim < 0:
        channel_dim = x.ndim + channel_dim
    if channel_dim != x.ndim - 1:
        x = x.movedim(channel_dim, -1)
        restored = True
    else:
        restored = False
    if x.shape[-1] != m.numel():
        raise ValueError(f"channel size {x.shape[-1]} != multipliers {m.numel()}")

    if isinstance(shifts, int):
        s = shifts
        out = requantize(x, m, s, out_dtype=out_dtype, rounding=rounding, saturate=saturate)
    else:
        s = shifts.to(device=acc.device, dtype=torch.int64)
        if s.ndim != 1 or s.numel() != m.numel():
            raise ValueError("shifts must be int or 1D matching multipliers")
        out = requantize(x, m, s, out_dtype=out_dtype, rounding=rounding, saturate=saturate)

    if restored:
        out = out.movedim(-1, channel_dim)
    return out


def requantize_bucketed(
    acc: torch.Tensor,
    multiplier_table: torch.Tensor,
    shift_table: torch.Tensor,
    bucket_id: int,
    *,
    out_dtype: OutDType = "int8",
    rounding: RoundingMode = "rne",
    saturate: bool = True,
) -> torch.Tensor:
    """Select ``(multiplier, shift)`` from timestep-bucket tables and requantize.

    ``multiplier_table`` / ``shift_table`` shapes: ``(num_buckets,)`` for
    per-tensor, or ``(num_buckets, C)`` for per-channel.
    """
    if bucket_id < 0 or bucket_id >= multiplier_table.shape[0]:
        raise IndexError(f"bucket_id {bucket_id} out of range for table {tuple(multiplier_table.shape)}")
    m_row = multiplier_table[bucket_id]
    s_row = shift_table[bucket_id]
    if m_row.ndim == 0:
        return requantize(
            acc, int(m_row.item()), int(s_row.item()), out_dtype=out_dtype, rounding=rounding, saturate=saturate
        )
    return requantize_per_channel(
        acc, m_row, s_row, out_dtype=out_dtype, rounding=rounding, saturate=saturate
    )

#stores a float ratio into M0 and e as ints
#runs once when sclares r frozen
def decompose_scale_ratio(scale_ratio: float, *, max_bits: int = 31) -> tuple[int, int]:
    """Approximate positive ``scale_ratio`` as ``m / 2**n`` with ``m`` int32.

    Used when converting float scale ratios into dyadic requant params.
    Not used by known-answer bit-exact paths (those pass m,n directly).
    """
    if scale_ratio <= 0:
        raise ValueError("scale_ratio must be > 0")
    # Choose n so m ≈ ratio * 2^n fits in signed 31-bit.

    n = 0
    m = scale_ratio
    while n < max_bits and m < (1 << 30): #m/2^n; m<2^30
    #since we set m to the scale ratio, and keep doubling it
    #until we get close to 2^30
    #and then we round m to m0, and divide by 2^n.
    #it works somehow.
    # we store these two integer components
    # for the rap1 we could try something more native 
        m *= 2.0
        n += 1
    # Back off one if we overshot
    while m >= (1 << 31) and n > 0:
        m *= 0.5
        n -= 1
    mi = int(round(m))
    mi = max(1, min(mi, (1 << 31) - 1))
    return mi, n
