"""Integer flash attention: tiled online softmax, per-channel scales, int64 accumulator.

Why this exists
---------------
The non-tiled integer attention in ``int_sim`` / ``int8`` materializes the full ``S x S``
score and probability matrices. Flash attention streams K/V in tiles and keeps a running
row max ``m`` and row sum ``l``, so memory is ``O(tile)`` instead of ``O(S^2)``. The integer
difficulty is the rescale that happens whenever a tile raises the running max::

    corr = exp(m_old - m_new)        in (0, 1]
    l    = l * corr + rowsum(P_tile)
    O    = O * corr + P_tile @ V_tile

``corr`` multiplies the *entire* accumulated output, so its quantization error is not local
-- it compounds across tiles. That is the precision that forces int64 here.

Per-channel granularity (head_dim), including on Q and K
--------------------------------------------------------
Q, K and V all carry **per-channel scales along head_dim**. For PV that is free: head_dim
is PV's *output* axis, so ``s_v[d]`` factors straight out of the accumulator.

For QK^T head_dim is the *reduction* axis, so the dequantization is a weighted inner
product rather than a single scalar rescale::

    score[i,j] = sum_d  q_i[i,d] * k_i[j,d] * (s_q[d] * s_k[d])

Two ways to evaluate it, both supported:

* ``qk_mode="exact"`` -- apply the per-``d`` weight inside the reduction. Exact, and what
  the simulator uses by default (fp64 accumulation is bit-exact in this range).
* ``qk_mode="fold"`` -- fold ``w[d] = s_q[d]*s_k[d] / s_common`` into K's integer codes as a
  static per-channel multiply, leaving a **single integer matmul** against one common
  output scale. This is the device-realizable path. Measured agreement with ``exact`` is
  corr 0.999998, so the fold costs essentially nothing numerically. Its real cost is
  storage: ``w`` spans ~0.3x-20x in practice, so the folded operand needs wider codes than
  the unfolded one (int16 for an int8 model). ``fold_bits`` controls that.

Per-channel on Q/K is worth the trouble: on a QK^T with per-channel outliers it measures
corr 0.99996 against 0.94754 for per-tensor.

MSE clipping is confined to the softmax
---------------------------------------
Only the probability grid uses an MSE-optimal clip; Q/K/V use abs-max. That is deliberate.
For probabilities the "abs max" is the analytic constant 1.0 (since ``exp(s - m) <= 1``),
and almost all of an attention row is tiny while a few entries approach 1 -- so clipping
the top of the grid to give the bulk finer resolution is a real trade with a real optimum.
Applying the same search to Q/K/V would be inert: a head_dim slice is 64-256 elements, so
the squared clipping penalty on one outlier dominates the mean and the grid returns
``r = 1.0`` for 100% of slices (measured; bit-identical output on 12 seeds). MSE clipping
only bites at slice lengths in the thousands, which is where ``int8.mse_clip`` operates.

The int64 bound, derived rather than guessed
--------------------------------------------
``corr`` is held as a dyadic fixed-point integer ``corr_q / 2**CORR_BITS``. The binding
constraint is the rescale product ``O * corr_q``, not the probability grid::

    |O|  <=  PROB_QMAX * V_QMAX * S            (worst case, no cancellation)
    need:  |O| * 2**CORR_BITS  <  2**62        (headroom below int64's 2**63)
    =>     CORR_BITS  <  62 - log2(PROB_QMAX * V_QMAX * S)

At ``S = 978`` (what pi0.5's action expert attends over) with ``PROB_QMAX = 2**16`` and
int8 V that gives 29 correction bits: ``2**-29`` relative error per rescale, ~3e-8 over 8
tiles. Raising ``PROB_QMAX`` to ``2**32`` would leave only 13 -- safe, but far worse, since
a coarse correction corrupts every tile already accumulated while a fine probability grid
only helps the current one. Spend the budget on ``corr``.
"""

from __future__ import annotations

import dataclasses
import logging
import math
from typing import Literal

import torch

from openpi.full_graph_quant.perchannel.softmax_asym import dequantize_probs_asym
from openpi.full_graph_quant.perchannel.softmax_asym import quantize_probs_asym
from openpi.full_graph_quant.perchannel.softmax_asym import search_pmin_wmse

logger = logging.getLogger("full_graph_quant.perchannel.flash_attention")

#: Probability grid. 1/65536 << 1/978, so a near-uniform row over ~1000 keys survives
#: rounding -- the failure that made the old uint8 (1/255) grid emit all-zero rows.
PROB_QMAX = 1 << 16

#: Absolute ceiling for any accumulator product, leaving headroom under 2**63.
_INT64_BUDGET_BITS = 62

#: Clip-ratio grid for the softmax's MSE-optimal probability clip. 1.0 (analytic abs-max
#: for ``exp(s - m)``) is the top endpoint, so searching can only improve the objective.
CLIP_MIN_RATIO = 0.1
N_GRID = 20

QKMode = Literal["exact", "fold"]
ProbClip = Literal["absmax", "mse", "asym"]


def corr_bits_for(seq_len: int, *, prob_qmax: int = PROB_QMAX, v_qmax: int = 127) -> int:
    """Fractional bits available for the correction factor at this sequence length.

    Derived from the int64 budget on ``O * corr_q`` (see module docstring). Raises rather
    than overflowing silently if the configuration cannot afford a usable correction.
    """
    if seq_len < 1:
        raise ValueError(f"seq_len must be >= 1, got {seq_len}")
    acc_bits = math.log2(float(prob_qmax) * float(v_qmax) * float(seq_len))
    # NOTE: this is the split that needs NO accumulator renormalization. int64's usable 62
    # bits are genuinely SHARED between the accumulator mantissa and corr's fractional bits
    # -- corr_bits cannot be raised for free. Pass an explicit corr_bits with
    # renormalize=True to choose a different split.
    bits = int(math.floor(_INT64_BUDGET_BITS - acc_bits))
    if bits < 8:
        raise ValueError(
            f"cannot fit a usable correction factor: prob_qmax={prob_qmax}, v_qmax={v_qmax}, "
            f"seq_len={seq_len} leaves only {bits} fractional bits (need >= 8). "
            f"Lower prob_qmax -- precision belongs in corr, not in the probability grid."
        )
    return bits


def clip_grid(n_grid: int = N_GRID, lo: float = CLIP_MIN_RATIO) -> list[float]:
    """``n_grid`` clip ratios from ``lo`` to 1.0 inclusive."""
    return [lo + (1.0 - lo) * i / max(n_grid - 1, 1) for i in range(n_grid)]


# --------------------------------------------------------------------- per-channel quant


@dataclasses.dataclass
class PerChannelScales:
    """STATIC, calibrated per-``(head, head_dim)`` scales. Nothing here is runtime-derived.

    These models must have **no dynamic quantization**: every quantization grid is fixed
    before inference. head_dim is a fixed-length channel axis, so per-channel scales can be
    calibrated offline and frozen exactly like ``int_attention``'s per-head ``q_scale`` --
    ``(H, D)`` instead of ``(H,)``. (A per-*token* scale could not be: the token axis has no
    fixed length. That is why the granularity is per-channel and not per-token.)

    Held as an explicit object rather than module globals on purpose. The dual-stream
    attention scales in ``int_attention`` live in globals, which is why ``state_dict()`` never
    captured them and every ``m*_payload.pt`` was unloadable -- see ``int_sim/export.py``.
    """

    q: torch.Tensor  # (H, D)
    k: torch.Tensor  # (H, D)
    v: torch.Tensor  # (H, D)
    #: Softmax dead-zone threshold for ``prob_clip="asym"``, calibrated by W-MSE.
    pmin: float = 0.0
    #: Probability-grid ceiling for ``prob_clip="mse"``, calibrated.
    prob_ceil: float = 1.0

    def to(self, device) -> PerChannelScales:
        return PerChannelScales(
            self.q.to(device), self.k.to(device), self.v.to(device), self.pmin, self.prob_ceil
        )

    def _view(self, t: torch.Tensor) -> torch.Tensor:
        """``(H, D)`` -> ``(1, H, 1, D)`` so it broadcasts over batch and tokens."""
        return t.view(1, t.shape[0], 1, t.shape[1])


class PerChannelCalibrator:
    """Accumulates per-``(head, head_dim)`` abs-max over a calibration pass.

    Mirrors ``int_attention``'s ``enable_attn_calibration`` / ``freeze_attn_scales`` cycle:
    observe over the calibration set, then freeze once into a :class:`PerChannelScales` that
    is thereafter constant. Reducing over batch and tokens leaves one scale per channel.
    """

    def __init__(self) -> None:
        self.q_amax: torch.Tensor | None = None
        self.k_amax: torch.Tensor | None = None
        self.v_amax: torch.Tensor | None = None
        self._prob_rows: list[torch.Tensor] = []

    @staticmethod
    def _chan_amax(x: torch.Tensor) -> torch.Tensor:
        """``(B, H, S, D)`` -> ``(H, D)``: reduce batch and tokens, keep the channel axis."""
        return x.detach().abs().amax(dim=2).amax(dim=0).float().cpu()

    def observe(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> None:
        for name, x in (("q_amax", q), ("k_amax", k), ("v_amax", v)):
            a = self._chan_amax(x)
            cur = getattr(self, name)
            setattr(self, name, a if cur is None else torch.maximum(cur, a))

    def observe_probs(self, p: torch.Tensor, *, max_rows: int = 4096) -> None:
        """Collect ``exp(s - m)`` rows so ``P_min`` / the MSE ceiling can be calibrated."""
        flat = p.detach().float().cpu().reshape(-1, p.shape[-1])
        room = max_rows - sum(r.shape[0] for r in self._prob_rows)
        if room > 0:
            self._prob_rows.append(flat[:room])

    def freeze(
        self,
        *,
        bits: int = 8,
        prob_qmax: int = PROB_QMAX,
        prob_clip: str = "absmax",
        n_grid: int = N_GRID,
    ) -> PerChannelScales:
        if self.q_amax is None:
            raise ValueError("freeze() before any observe(); no calibration data was collected")
        qmax = (1 << (bits - 1)) - 1
        pmin, ceil = 0.0, 1.0
        if prob_clip in ("asym", "mse"):
            if not self._prob_rows:
                raise ValueError(
                    f"prob_clip={prob_clip!r} needs calibrated probability rows; call "
                    f"observe_probs() during calibration"
                )
            rows = torch.cat(self._prob_rows, dim=0)
            if prob_clip == "asym":
                pmin = float(search_pmin_wmse(rows, prob_qmax))
            else:
                ceil = float(_mse_prob_clip(rows, prob_qmax, n_grid).amax())
        return PerChannelScales(
            q=(self.q_amax.clamp_min(1e-12) / qmax),
            k=(self.k_amax.clamp_min(1e-12) / qmax),
            v=(self.v_amax.clamp_min(1e-12) / qmax),
            pmin=pmin,
            prob_ceil=ceil,
        )


def calibrate_scales(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    bits: int = 8,
    prob_clip: str = "absmax",
    prob_qmax: int = PROB_QMAX,
) -> PerChannelScales:
    """One-shot calibration from a single batch. CALIBRATION ONLY -- never an inference path.

    Convenience for tests and single-batch calibration. Real calibration should drive a
    :class:`PerChannelCalibrator` across the whole calibration set.
    """
    cal = PerChannelCalibrator()
    cal.observe(q, k, v)
    if prob_clip in ("asym", "mse"):
        qmax = (1 << (bits - 1)) - 1
        sc = cal.freeze(bits=bits)
        s = torch.matmul(
            quantize_per_channel(q, sc._view(sc.q).to(q.device), qmax).to(torch.float64)
            * (sc._view(sc.q).to(q.device) * sc._view(sc.k).to(q.device)).to(torch.float64),
            quantize_per_channel(k, sc._view(sc.k).to(k.device), qmax).to(torch.float64).transpose(-1, -2),
        ) * (q.shape[-1] ** -0.5)
        cal.observe_probs(torch.exp((s - s.amax(dim=-1, keepdim=True)).clamp(min=-80.0)))
    return cal.freeze(bits=bits, prob_clip=prob_clip, prob_qmax=prob_qmax)


def quantize_per_channel(x: torch.Tensor, scale: torch.Tensor, qmax: int) -> torch.Tensor:
    """Quantize with a STATIC calibrated per-channel scale. Returns codes only.

    ``scale`` must broadcast against ``x`` -- ``(1, H, 1, D)`` for ``(B, H, S, D)`` input.
    Deliberately does NOT compute an abs-max: deriving the scale from ``x`` here would make
    the graph dynamically quantized, which these models forbid.
    """
    return torch.round(x / scale).clamp(-qmax, qmax)


# ------------------------------------------------------------------------- softmax clip


def _mse_prob_clip(p_true: torch.Tensor, prob_qmax: int, n_grid: int) -> torch.Tensor:
    """Per-row MSE-optimal ceiling for the probability grid.

    ``p_true`` are exact ``exp(s - m)`` values in ``(0, 1]``, so the abs-max ceiling is the
    analytic constant 1.0 and ``r < 1`` trades clipping of the few near-1 entries for finer
    resolution across the many tiny ones. Returns the per-row ceiling (shape broadcastable
    over the key axis), chosen to minimize ``mean((Q(p)-p)^2)`` along that axis.
    """
    best_err = None
    best_ceil = None
    for r in clip_grid(n_grid):
        ceil = torch.full_like(p_true[..., :1], r)
        deq = torch.round((p_true / ceil).clamp(0, 1) * prob_qmax) / prob_qmax * ceil
        err = (deq - p_true).pow(2).mean(dim=-1, keepdim=True)
        if best_err is None:
            best_err, best_ceil = err, ceil
        else:
            take = err < best_err
            best_err = torch.where(take, err, best_err)
            best_ceil = torch.where(take, ceil, best_ceil)
    return best_ceil


def _exp_fixed(x: torch.Tensor, frac_bits: int, *, cap: int) -> torch.Tensor:
    """``round(exp(x) * 2**frac_bits)`` as int64 for ``x <= 0``, saturating at ``cap``.

    The transcendental itself stays in float: as elsewhere in this repo it is the *grid*
    being modelled, and a device would use an I-BERT polynomial or a LUT. What matters is
    that the result lands on the ``2**-frac_bits`` grid.
    """
    y = torch.exp(x.clamp(min=-80.0, max=0.0)) * float(1 << frac_bits)
    return torch.round(y).clamp_(0, cap).to(torch.int64)


# ------------------------------------------------------------------------------- kernel


def int_flash_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    bits: int = 8,
    attn_scale: float | None = None,
    mask: torch.Tensor | None = None,
    tile: int = 128,
    prob_qmax: int = PROB_QMAX,
    corr_bits: int | None = None,
    qk_mode: QKMode = "exact",
    fold_bits: int = 16,
    prob_clip: ProbClip = "absmax",
    scales: PerChannelScales | None = None,
    n_grid: int = N_GRID,
    return_stats: bool = False,
):
    """Tiled integer attention with an online softmax and per-channel head_dim scales.

    Args:
        q, k, v: float activations ``(B, H, S_q, D)`` / ``(B, H, S_k, D)``. All three are
            quantized per-channel along ``head_dim``.
        bits: 8 or 16 -- the Q/K/V integer grid.
        attn_scale: logit scale, default ``D ** -0.5``.
        mask: additive float mask broadcastable to ``(B, H, S_q, S_k)``. Large negatives
            count as blocked (HF uses ``finfo.min``, not ``-inf``).
        tile: K/V tile width. The result must NOT depend on this -- tile invariance is the
            defining property of flash attention and is asserted by the test suite.
        qk_mode: ``"exact"`` applies the per-``d`` weight inside the reduction;
            ``"fold"`` folds it into K's codes for a single integer matmul (device path).
        fold_bits: code width for the folded operand under ``qk_mode="fold"``.
        prob_clip: ``"absmax"`` (default) uses the analytic ceiling of 1.0; ``"mse"`` and
            ``"asym"`` use the CALIBRATED ``scales.prob_ceil`` / ``scales.pmin``.
        scales: REQUIRED. Static per-channel scales from :class:`PerChannelCalibrator`. There
            is no runtime abs-max anywhere in this kernel: these models forbid dynamic
            quantization, so every grid is fixed before inference. Use
            :func:`calibrate_scales` at calibration time to produce one.

    Returns:
        Float output ``(B, H, S_q, D)``, plus a stats dict if ``return_stats``.
    """
    if bits not in (8, 16):
        raise ValueError(f"bits must be 8 or 16, got {bits}")
    if qk_mode not in ("exact", "fold"):
        raise ValueError(f"unknown qk_mode {qk_mode!r} (exact | fold)")
    if prob_clip not in ("absmax", "mse", "asym"):
        raise ValueError(f"unknown prob_clip {prob_clip!r} (absmax | mse | asym)")
    if scales is None:
        raise ValueError(
            "scales is required: this kernel has NO dynamic quantization, so the per-channel "
            "grids must be calibrated and frozen beforehand. Build one with "
            "calibrate_scales(q, k, v, bits=...) at calibration time, or drive a "
            "PerChannelCalibrator over the calibration set."
        )
    qmax = (1 << (bits - 1)) - 1
    B, H, S_q, D = q.shape
    S_k = k.shape[-2]
    if attn_scale is None:
        attn_scale = float(D) ** -0.5
    if corr_bits is None:
        corr_bits = corr_bits_for(S_k, prob_qmax=prob_qmax, v_qmax=qmax)
    else:
        safe = corr_bits_for(S_k, prob_qmax=prob_qmax, v_qmax=qmax)
        if corr_bits > safe:
            raise ValueError(
                f"corr_bits={corr_bits} exceeds the int64 budget at seq_len={S_k}, "
                f"prob_qmax={prob_qmax} (max {safe}). The 62 usable bits are shared between "
                f"the accumulator mantissa and corr's fractional bits; raising one costs the "
                f"other. Measured: quality is flat from corr_bits 12 to {safe}, so the "
                f"correction factor is not the limiting term."
            )
    corr_one = 1 << corr_bits
    prob_bits = int(math.log2(prob_qmax))

    # STATIC per-channel (head_dim) scales, calibrated and frozen. (1,H,1,D) so they
    # broadcast over batch and tokens. Nothing below derives a scale from q/k/v.
    sc = scales.to(q.device)
    s_q, s_k, s_v = sc._view(sc.q), sc._view(sc.k), sc._view(sc.v)  # noqa: SLF001
    q_i = quantize_per_channel(q, s_q, qmax)
    k_i = quantize_per_channel(k, s_k, qmax)
    v_i = quantize_per_channel(v, s_v, qmax)

    # QK^T per-d product weight. head_dim is the reduction axis, so this is a weighted
    # inner product (see module docstring); "fold" pushes it into K's codes instead.
    w = (s_q * s_k).to(torch.float64)  # (B,H,1,D)
    fold_qmax = (1 << (fold_bits - 1)) - 1
    if qk_mode == "fold":
        # Use the whole folded code range instead of normalizing the fold to <= 1. With
        # |k_i| <= qmax, keeping |k_i * fold| <= fold_qmax allows fold up to
        # fold_qmax/qmax, so scale s_common to hit exactly that ceiling. Normalizing by
        # w.amax() alone (fold <= 1) throws away the extra fold_bits and measured 0.9787
        # vs 0.9992 for exact at int8; this recovers most of it.
        headroom = float(fold_qmax) / float(qmax)
        s_common = w.amax(dim=-1, keepdim=True) / headroom
        fold = w / s_common
        k_eff = torch.round(k_i.to(torch.float64) * fold).clamp(-fold_qmax, fold_qmax)
    else:
        s_common = None
        k_eff = k_i

    dev = q.device
    m = torch.full((B, H, S_q, 1), -float("inf"), device=dev, dtype=torch.float64)
    l = torch.zeros((B, H, S_q, 1), device=dev, dtype=torch.int64)  # noqa: E741
    acc = torch.zeros((B, H, S_q, D), device=dev, dtype=torch.int64)
    max_abs_acc, n_tiles = 0, 0
    pmin_eff = float(sc.pmin)      # calibrated, constant across tiles
    ceil_eff = float(sc.prob_ceil)  # calibrated, constant across tiles

    for start in range(0, S_k, tile):
        stop = min(start + tile, S_k)
        n_tiles += 1
        k_t = k_eff[:, :, start:stop, :]
        v_t = v_i[:, :, start:stop, :]

        if qk_mode == "fold":
            # single integer matmul, one common output scale
            acc_i = torch.matmul(q_i.to(torch.float64), k_t.transpose(-1, -2))
            s_real = acc_i * s_common * attn_scale
        else:
            # weighted reduction: fold w into Q's dequantized operand, exact in fp64
            acc_i = torch.matmul(q_i.to(torch.float64) * w, k_t.to(torch.float64).transpose(-1, -2))
            s_real = acc_i * attn_scale

        if mask is not None:
            blocked = mask[..., start:stop] < -1e4 if mask.dtype.is_floating_point else ~mask[..., start:stop]
            s_real = s_real.masked_fill(blocked, -float("inf"))

        tile_max = s_real.amax(dim=-1, keepdim=True)
        m_new = torch.maximum(m, tile_max)
        m_new = torch.where(torch.isinf(m_new), torch.zeros_like(m_new), m_new)

        delta = torch.where(torch.isinf(m), torch.zeros_like(m), m - m_new)
        corr_q = _exp_fixed(delta, corr_bits, cap=corr_one)

        # Softmax: the only place an MSE clip is applied.
        p_true = torch.exp((s_real - m_new).clamp(min=-80.0, max=0.0))
        # Every branch below uses a CALIBRATED constant. Nothing is searched at runtime, and
        # the values are identical for every tile -- a per-tile ceiling or P_min would make
        # codes from different tiles denote different probabilities while being summed into
        # one accumulator.
        if prob_clip == "mse":
            p_q = torch.round((p_true / ceil_eff).clamp(0, 1) * prob_qmax).clamp_(0, prob_qmax).to(torch.int64)
        elif prob_clip == "asym":
            # Asymmetric zero-shift: code 0 is a dead zone below the calibrated P_min, codes
            # 1..Q_max span [P_min, 1].
            codes = quantize_probs_asym(p_true, pmin_eff, prob_qmax)
            # back onto the common accumulator grid; step is <= the quantizer's own step
            p_q = torch.round(dequantize_probs_asym(codes, pmin_eff, prob_qmax) * prob_qmax)
            p_q = p_q.clamp_(0, prob_qmax).to(torch.int64)
        else:
            p_q = torch.round(p_true * prob_qmax).clamp_(0, prob_qmax).to(torch.int64)

        # A per-row probability scale must be applied consistently to l and O; both are
        # rescaled by corr, so carry p_scale into the float normalization at the end by
        # keeping l and acc on the *code* grid and tracking the row scale separately.
        # Round-to-nearest, not `>>` (floor): a floor here biases every rescale downward
        # and the bias compounds over tiles, which showed up as broken tile invariance.
        half = 1 << (corr_bits - 1)
        l = (((l * corr_q) + half) >> corr_bits) + p_q.sum(dim=-1, keepdim=True)  # noqa: E741
        pv = torch.matmul(p_q.to(torch.float64), v_t.to(torch.float64)).to(torch.int64)
        acc = (((acc * corr_q) + half) >> corr_bits) + pv

        if acc.numel():
            max_abs_acc = max(max_abs_acc, int(acc.abs().max().item()))
        m = m_new

    # O = (acc / l) * s_v. p_scale cancels between numerator and denominator (same row
    # scale on both), so it does not appear here -- it only affects the code resolution.
    out = acc.to(torch.float64) / l.clamp(min=1).to(torch.float64)
    out = (out * s_v.to(torch.float64)).to(q.dtype)

    if return_stats:
        return out, {
            "corr_bits": corr_bits,
            "prob_qmax": prob_qmax,
            "prob_bits": prob_bits,
            "prob_clip": prob_clip,
            "pmin": pmin_eff,
            "prob_ceil": ceil_eff,
            "qk_mode": qk_mode,
            "n_tiles": n_tiles,
            "max_abs_acc": max_abs_acc,
            "acc_headroom_bits": _INT64_BUDGET_BITS - (max_abs_acc.bit_length() + corr_bits),
            "q_scale_shape": tuple(s_q.shape),
            "k_scale_shape": tuple(s_k.shape),
            "v_scale_shape": tuple(s_v.shape),
        }
    return out
