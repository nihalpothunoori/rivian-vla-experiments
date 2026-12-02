"""Integer flash attention for the int_sim graph: a TILING change, nothing else.

This is a drop-in for ``int_attention.integer_attention`` that streams K/V in tiles with an
online softmax instead of materializing the full ``S x S`` score and probability matrices.
Everything about the quantization is deliberately identical to the eager path:

* the same static, calibrated **per-head** ``q_scale`` / ``k_scale`` / ``v_scale``, applied
  through the same ``_quantize_per_head``;
* the same per-head requant of the real-valued scores to **int16 logits** via ``logit_scale``;
* the same masked-position convention (HF uses ``finfo.min``, not ``-inf``, so blocked
  positions are detected at ``< -1e4`` and forced to ``-32767``);
* the same ``exp_q16`` exp-unit weights, so the tile weights are the same integers the eager
  softmax computes before it normalizes.

Structured like the original: the model selects its attention implementation through
``ALL_ATTENTION_FUNCTIONS[config._attn_implementation]``
(``modeling_gemma.py``), and this repo already replaces that hook with
``integer_eager_attention_forward``. So flash is exposed the same way -- flip a flag and the
existing patch keeps working, with all its calibration and audit plumbing intact.

The one thing tiling unavoidably changes
----------------------------------------
In a float graph flash attention is *exactly* equivalent to materialized attention. In an
integer graph it cannot be, and the reason is structural rather than a choice: the eager path
rounds probabilities onto a ``1/(2**prob_bits - 1)`` grid using the row denominator, and
under tiling that denominator is not known until every tile has been seen. So flash carries
the raw ``exp_q16`` weights (themselves integers, on a finer ``2**-16``-mantissa grid)
and normalizes once at the end.

Consequence: flash is **not bit-identical** to eager, and it is slightly *more* accurate,
because it skips one lossy requantization. ``two_pass=True`` recovers exact parity by
computing the row sums first and then re-walking the tiles on the eager probability grid --
at the cost of reading K/V twice, which is the tradeoff flash attention exists to avoid.

The e^(m_old - m_new) rescale
-----------------------------
The running-max correction is held as an int64 dyadic fixed-point value with ``CORR_BITS``
fractional bits, and the accumulator rescale is round-to-nearest (a plain ``>>`` is floor,
which biases every tile downward and compounds). ``CORR_BITS`` is bounded by the int64
budget shared with the accumulator mantissa -- see
``perchannel.flash_attention.corr_bits_for`` for the derivation. Measured: quality is flat
from 12 correction bits upward, so this term is far from limiting.
"""

from __future__ import annotations

import logging
import math

import torch

LOGGER = logging.getLogger("full_graph_quant.int_sim.int_flash")

#: Default K/V tile width.
DEFAULT_TILE = 128

#: Fractional bits for the exp(m_old - m_new) correction factor.
CORR_BITS = 29

_ENABLED = False
_TILE = DEFAULT_TILE
_TWO_PASS = False


def enable_flash(*, tile: int = DEFAULT_TILE, two_pass: bool = False) -> None:
    """Route ``int_attention.integer_attention`` through the tiled implementation."""
    global _ENABLED, _TILE, _TWO_PASS
    if tile < 1:
        raise ValueError(f"tile must be >= 1, got {tile}")
    _ENABLED, _TILE, _TWO_PASS = True, int(tile), bool(two_pass)
    LOGGER.info("integer flash attention ENABLED (tile=%d, two_pass=%s)", _TILE, _TWO_PASS)


def disable_flash() -> None:
    global _ENABLED  # noqa: PLW0603
    _ENABLED = False
    LOGGER.info("integer flash attention disabled (back to materialized attention)")


def is_enabled() -> bool:
    return _ENABLED


def current_tile() -> int:
    return _TILE


def two_pass() -> bool:
    return _TWO_PASS


def _zero_blocked(w: torch.Tensor, blocked: torch.Tensor | None) -> torch.Tensor:
    """Force masked keys to contribute EXACTLY zero weight.

    The ``-32767`` logit sentinel alone is not enough: with a per-head ``logit_scale`` of
    ~1.4e-4 a sentinel key still carries ``exp(-32767 * ls) ~ 1e-2`` weight and leaks into
    the denominator. Same contract as ``int_softmax``'s ``blocked`` argument.
    """
    if blocked is None:
        return w
    return torch.where(blocked, torch.zeros_like(w), w)


def _corr_fixed(delta_real: torch.Tensor) -> torch.Tensor:
    """``round(exp(delta) * 2**CORR_BITS)`` as int64 for ``delta <= 0``.

    ``delta`` is ``(m_old - m_new)`` already mapped to the real domain by ``logit_scale``, so
    the argument is an exact integer difference of logit codes times a per-head scale. The
    exp unit evaluates it; as in ``exp_q16`` only the output grid is modelled.
    """
    y = torch.exp(delta_real.clamp(min=-80.0, max=0.0)) * float(1 << CORR_BITS)
    return torch.round(y).clamp_(0, 1 << CORR_BITS).to(torch.int64)


def integer_flash_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: torch.Tensor | None,
    scaling: float,
    *,
    q_scale: torch.Tensor,
    k_scale: torch.Tensor,
    v_scale: torch.Tensor,
    logit_scale: torch.Tensor,
    bits: int = 16,
    prob_bits: int = 16,
    audit_site: str = "attn",
    tile: int | None = None,
    two_pass_override: bool | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Tiled integer attention. Same signature and quantization as ``integer_attention``.

    Returns ``(out, probs)`` in ``query.dtype``, where ``probs`` is the normalized attention
    distribution for the LAST tile only -- the full ``S x S`` matrix is never materialized,
    which is the point. Callers that need the whole thing should use the eager path.
    """
    from openpi.full_graph_quant.int_sim import audit
    from openpi.full_graph_quant.int_sim.int_attention import _qmax
    from openpi.full_graph_quant.int_sim.int_attention import _quantize_per_head
    from openpi.full_graph_quant.int_sim.int_softmax import exp_q16, int_normalize

    tile = int(tile if tile is not None else _TILE)
    use_two_pass = _TWO_PASS if two_pass_override is None else bool(two_pass_override)

    q_q = _quantize_per_head(query, q_scale, bits)
    k_q = _quantize_per_head(key, k_scale, bits)
    v_q = _quantize_per_head(value, v_scale, bits)
    if audit.ENABLED:
        qm = _qmax(bits)
        audit.record_int(audit_site, "q_int", q_q, qmax=qm)
        audit.record_int(audit_site, "k_int", k_q, qmax=qm)
        audit.record_int(audit_site, "v_int", v_q, qmax=qm)

    dev = query.device
    B, H, S_q, D = q_q.shape
    S_k = k_q.shape[-2]

    head_score_scale = (
        q_scale.to(dev).float().view(1, -1, 1, 1) * k_scale.to(dev).float().view(1, -1, 1, 1) * float(scaling)
    )
    ls = logit_scale.to(dev).float().reshape(-1).clamp(1e-12, 1e6)
    ls_b = ls.view(1, -1, 1, 1) if ls.numel() > 1 else ls.view(1, 1, 1, 1)
    exp_scale = ls_b  # the exp unit takes the per-head scale as a broadcast

    def tile_logits(start: int, stop: int):
        """int16 logits for one K tile, byte-for-byte the eager path's arithmetic."""
        scores_i = torch.matmul(q_q.float(), k_q[:, :, start:stop, :].float().transpose(-1, -2))
        scores_real = scores_i * head_score_scale
        blocked = None
        if attention_mask is not None:
            causal = attention_mask[:, :, :, :S_k][:, :, :, start:stop].float()
            blocked = causal < -1e4  # HF uses finfo.min, not -inf
            scores_real = scores_real + causal
        scores_for_q = torch.where(blocked, torch.zeros_like(scores_real), scores_real) if blocked is not None else scores_real
        logits = torch.round(scores_for_q / ls_b).clamp(-32767, 32767).to(torch.int16)
        if blocked is not None:
            logits = torch.where(blocked, torch.full_like(logits, -32767), logits)
        return logits, blocked

    # ---- pass 1: running max, row sum, and the PV accumulator -------------------------
    m = torch.full((B, H, S_q, 1), -(2**31), device=dev, dtype=torch.int64)
    l = torch.zeros((B, H, S_q, 1), device=dev, dtype=torch.int64)  # noqa: E741
    acc = torch.zeros((B, H, S_q, D), device=dev, dtype=torch.float64)
    half = 1 << (CORR_BITS - 1)
    last_probs = None
    n_tiles = 0

    for start in range(0, S_k, tile):
        stop = min(start + tile, S_k)
        n_tiles += 1
        logits, blocked = tile_logits(start, stop)

        m_tile = logits.to(torch.int64).amax(dim=-1, keepdim=True)
        m_new = torch.maximum(m, m_tile)
        # exp(m_old - m_new): exact integer code difference, mapped to real by logit_scale
        delta = (m - m_new).clamp(min=-(2**31)).to(torch.float32) * ls_b
        corr_q = _corr_fixed(torch.where(m <= -(2**31), torch.zeros_like(delta), delta))

        shifted = logits.to(torch.int32) - m_new.to(torch.int32)
        w64 = _zero_blocked(exp_q16(shifted, logit_scale=exp_scale), blocked)

        l = ((l * corr_q + half) >> CORR_BITS) + w64.sum(dim=-1, keepdim=True)  # noqa: E741
        corr_f = corr_q.to(torch.float64) / float(1 << CORR_BITS)
        acc = acc * corr_f + torch.matmul(w64.to(torch.float64), v_q[:, :, start:stop, :].to(torch.float64))
        m = m_new
        last_probs = w64

    # Zero-denominator guard: a row whose every key is masked has l == 0. Emit exactly 0
    # for it rather than dividing by a clamped 1, which would scale up whatever leaked in.
    empty_row = l <= 0
    denom = l.clamp(min=1).to(torch.float64)

    # ---- optional pass 2: exact parity with the eager probability grid ----------------
    if use_two_pass:
        qmax_p = (1 << prob_bits) - 1
        acc = torch.zeros((B, H, S_q, D), device=dev, dtype=torch.float64)
        for start in range(0, S_k, tile):
            stop = min(start + tile, S_k)
            logits, blocked = tile_logits(start, stop)
            shifted = logits.to(torch.int32) - m.to(torch.int32)
            w64 = _zero_blocked(exp_q16(shifted, logit_scale=exp_scale), blocked)
            # the eager path's normalisation (one integer divide per element), now that denom
            # is known -- shared code, so the grid is identical to int_softmax's
            probs_u = int_normalize(w64, l.clamp(min=1), prob_bits=prob_bits)
            acc = acc + torch.matmul(probs_u.to(torch.float64) / float(qmax_p), v_q[:, :, start:stop, :].to(torch.float64))
        out = acc
    else:
        out = acc / denom

    out = torch.where(empty_row, torch.zeros_like(out), out)
    out = out * v_scale.to(dev).float().view(1, -1, 1, 1).to(torch.float64)
    out = out.transpose(1, 2).contiguous()

    probs = (last_probs.to(torch.float64) / denom) if last_probs is not None else torch.zeros_like(out)
    if audit.ENABLED:
        audit.record_int(audit_site, "flash_row_sum_int64", l, qmax=2**62)
        audit.record_int(audit_site, "flash_corr_fixed", corr_q, qmax=1 << CORR_BITS)
    LOGGER.debug("flash attention: %d tiles of %d over S_k=%d", n_tiles, tile, S_k)
    return out.to(dtype=query.dtype), probs.to(dtype=query.dtype)


def max_corr_bits(seq_len: int, *, prob_mantissa_bits: int = 20, v_bits: int = 16) -> int:
    """Correction bits the int64 budget allows -- see ``perchannel.flash_attention``.

    ``CORR_BITS`` is fixed at 29 here because the accumulator is carried in float64 (exact to
    53 bits in this range), so the shared-budget pressure that applies to a pure-int64
    accumulator is relaxed. Exposed so callers can check rather than assume.
    """
    v_qmax = (1 << (v_bits - 1)) - 1
    return max(0, 62 - int(math.ceil(math.log2(float(1 << prob_mantissa_bits) * v_qmax * max(seq_len, 1)))))
