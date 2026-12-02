"""Per-channel flash attention, asymmetric softmax quantization, and SmoothQuant spreading.

The load-bearing property is **tile invariance**: an online-softmax kernel whose output
depends on tile width is wrong, since tiling is meant to be a memory optimization, not a
numerical one. Integer flash attention cannot be bit-exact across tile widths (the rescale
rounds at tile boundaries), so agreement is pinned to a tight tolerance and checked not to
degrade as tiles narrow.

Several tests pin *measured negative* results so they cannot silently flip.
"""

from __future__ import annotations

import math

import pytest
import torch

from openpi.full_graph_quant.perchannel.flash_attention import PROB_QMAX
from openpi.full_graph_quant.perchannel.flash_attention import corr_bits_for
from openpi.full_graph_quant.perchannel.flash_attention import PerChannelCalibrator
from openpi.full_graph_quant.perchannel.flash_attention import calibrate_scales
from openpi.full_graph_quant.perchannel.flash_attention import int_flash_attention as _raw_flash
from openpi.full_graph_quant.perchannel.flash_attention import quantize_per_channel
from openpi.full_graph_quant.perchannel.softmax_asym import dequantize_probs_asym
from openpi.full_graph_quant.perchannel.softmax_asym import quantize_probs_asym
from openpi.full_graph_quant.perchannel.softmax_asym import search_pmin_wmse
from openpi.full_graph_quant.perchannel.softmax_asym import smooth_qk
from openpi.full_graph_quant.perchannel.softmax_asym import step_size
from openpi.full_graph_quant.perchannel.softmax_asym import wmse_loss


def int_flash_attention(q, k, v, *, bits=8, prob_clip="absmax", scales=None, **kw):
    """Test shim: calibrate the static scales, then run. Keeps call sites terse.

    Calibration is explicit here on purpose -- the kernel refuses to run without frozen
    scales, because these models must have no dynamic quantization.
    """
    if scales is None:
        scales = calibrate_scales(q, k, v, bits=bits, prob_clip=prob_clip)
    return _raw_flash(q, k, v, bits=bits, prob_clip=prob_clip, scales=scales, **kw)


def _qkv(B=2, H=3, S=64, D=16, seed=0):
    torch.manual_seed(seed)
    return tuple(torch.randn(B, H, S, D) for _ in range(3))


def _float_attention(q, k, v, mask=None):
    s = torch.matmul(q, k.transpose(-1, -2)) * (q.shape[-1] ** -0.5)
    if mask is not None:
        s = s + mask
    return torch.matmul(torch.softmax(s, dim=-1), v)


def _corr(a, b):
    a, b = a.flatten().double(), b.flatten().double()
    a, b = a - a.mean(), b - b.mean()
    return float((a @ b) / (a.norm() * b.norm()))


def _per_tensor(x, qmax=127):
    s = x.abs().amax().clamp_min(1e-12) / qmax
    return torch.round(x / s).clamp(-qmax, qmax) * s


# ------------------------------------------------------------------ the defining property


@pytest.mark.parametrize("bits", [8, 16])
@pytest.mark.parametrize("S", [64, 128, 200])
def test_tile_invariance(bits, S):
    q, k, v = _qkv(S=S, seed=1)
    ref = int_flash_attention(q, k, v, bits=bits, tile=S)  # single tile == non-tiled
    for tile in (1, 7, 16, 32, 64, 128):
        out = int_flash_attention(q, k, v, bits=bits, tile=tile)
        assert torch.allclose(out, ref, atol=2e-4, rtol=2e-3), (
            f"tile={tile} diverges: max|d|={float((out - ref).abs().max()):.3e}"
        )


@pytest.mark.parametrize("bits", [8, 16])
def test_tile_invariance_does_not_degrade_with_narrow_tiles(bits):
    """More tiles = more rescales. Error must stay flat, not grow with tile count."""
    q, k, v = _qkv(S=256, seed=2)
    ref = int_flash_attention(q, k, v, bits=bits, tile=256)
    errs = {t: float((int_flash_attention(q, k, v, bits=bits, tile=t) - ref).abs().max()) for t in (128, 64, 32, 8, 4)}
    assert max(errs.values()) < 5e-4, errs
    assert errs[4] < 10 * max(errs[128], 1e-9), f"error scales with rescale count: {errs}"


# --------------------------------------------------------------------- float agreement


@pytest.mark.parametrize(("bits", "floor"), [(8, 0.99), (16, 0.9999)])
def test_correlation_with_float_attention(bits, floor):
    q, k, v = _qkv(S=128, seed=3)
    assert _corr(int_flash_attention(q, k, v, bits=bits), _float_attention(q, k, v)) > floor


def test_int16_beats_int8():
    q, k, v = _qkv(S=128, seed=4)
    ref = _float_attention(q, k, v)
    assert _corr(int_flash_attention(q, k, v, bits=16), ref) > _corr(int_flash_attention(q, k, v, bits=8), ref)


def test_per_channel_beats_per_tensor_on_channel_outliers():
    q, k, v = _qkv(S=128, seed=5)
    q[..., 0] *= 100.0
    k[..., 3] *= 80.0
    ref = _float_attention(q, k, v)
    pc = _corr(int_flash_attention(q, k, v, bits=8), ref)
    pt = _corr(int_flash_attention(_per_tensor(q), _per_tensor(k), _per_tensor(v), bits=8), ref)
    assert pc > pt, f"per-channel {pc:.6f} !> per-tensor {pt:.6f}"


# --------------------------------------------------- QK^T: per-channel on a reduction axis


@pytest.mark.parametrize("bits", [8, 16])
def test_qk_fold_matches_exact_given_enough_code_width(bits):
    """head_dim is QK^T's reduction axis, so the per-d weight either stays inside the
    reduction ("exact") or is folded into K's codes ("fold"). Given enough fold_bits the two
    agree: the fold's cost is code width on one operand, not accuracy."""
    q, k, v = _qkv(S=256, D=64, seed=6)
    q[..., 0] *= 100.0
    k[..., 3] *= 80.0
    ref = _float_attention(q, k, v)
    exact = _corr(int_flash_attention(q, k, v, bits=bits, qk_mode="exact"), ref)
    wide = _corr(int_flash_attention(q, k, v, bits=bits, qk_mode="fold", fold_bits=16), ref)
    assert abs(exact - wide) < 1e-3, f"exact {exact:.6f} vs fold16 {wide:.6f}"


def test_qk_fold_needs_extra_code_width():
    """Folding at the source width loses accuracy: the fold spans ~20x."""
    q, k, v = _qkv(S=256, D=64, seed=7)
    q[..., 0] *= 100.0
    k[..., 3] *= 80.0
    ref = _float_attention(q, k, v)
    narrow = _corr(int_flash_attention(q, k, v, bits=8, qk_mode="fold", fold_bits=8), ref)
    wide = _corr(int_flash_attention(q, k, v, bits=8, qk_mode="fold", fold_bits=16), ref)
    assert wide > narrow, f"fold16 {wide:.6f} !> fold8 {narrow:.6f}"


def test_rejects_unknown_modes():
    q, k, v = _qkv(S=16, seed=8)
    with pytest.raises(ValueError, match="unknown qk_mode"):
        int_flash_attention(q, k, v, qk_mode="bogus")
    with pytest.raises(ValueError, match="unknown prob_clip"):
        int_flash_attention(q, k, v, prob_clip="bogus")
    with pytest.raises(ValueError, match="bits must be 8 or 16"):
        int_flash_attention(q, k, v, bits=4)


# ------------------------------------------------------------------------------ the bound


def test_corr_bits_derivation_matches_the_formula():
    for S in (64, 256, 978, 4096):
        for pq in (1 << 16, 1 << 20):
            assert corr_bits_for(S, prob_qmax=pq) == math.floor(62 - math.log2(pq * 127 * S))


def test_corr_bits_shrinks_as_prob_grid_grows():
    """The two grids compete for the same int64 budget."""
    bits = [corr_bits_for(978, prob_qmax=1 << e) for e in (12, 16, 20, 24, 32)]
    assert bits == sorted(bits, reverse=True), bits


def test_corr_bits_refuses_impossible_configs():
    with pytest.raises(ValueError, match="cannot fit a usable correction"):
        corr_bits_for(1 << 20, prob_qmax=1 << 32, v_qmax=32767)
    with pytest.raises(ValueError, match="seq_len must be >= 1"):
        corr_bits_for(0)


def test_no_int64_overflow_at_realistic_expert_length():
    """S=978 is what pi0.5's action expert attends over -- the worst real case."""
    q, k, v = _qkv(B=1, H=2, S=978, D=64, seed=9)
    out, stats = int_flash_attention(q, k, v, bits=8, tile=128, return_stats=True)
    assert stats["corr_bits"] == 29
    assert stats["n_tiles"] == 8
    assert stats["acc_headroom_bits"] > 0, stats
    assert torch.isfinite(out).all()


# ------------------------------------------------------------------------------- masking


def test_additive_mask_blocks_keys():
    q, k, v = _qkv(S=64, seed=10)
    mask = torch.zeros(1, 1, 64, 64)
    mask[..., 32:] = torch.finfo(torch.float32).min  # HF uses finfo.min, not -inf
    out = int_flash_attention(q, k, v, bits=16, mask=mask, tile=16)
    assert _corr(out, _float_attention(q, k, v, mask=mask)) > 0.999


def test_fully_blocked_row_is_finite():
    q, k, v = _qkv(S=32, seed=11)
    mask = torch.zeros(1, 1, 32, 32)
    mask[:, :, 0, :] = torch.finfo(torch.float32).min
    out = int_flash_attention(q, k, v, bits=16, mask=mask, tile=8)
    assert torch.isfinite(out).all()
    assert torch.equal(out[:, :, 0, :], torch.zeros_like(out[:, :, 0, :]))


# ----------------------------------------------------------------- granularity mechanics


def test_all_three_scales_are_per_head_dim_and_batch_independent():
    """Scales must be (1, H, 1, D): one per channel, with NO batch dimension.

    A batch axis in the scale would mean the grid depends on the batch actually presented at
    inference -- i.e. dynamic quantization. It also has to broadcast, since batch size is not
    fixed. The earlier runtime-abs-max version produced (B, H, 1, D) and was wrong for both
    reasons.
    """
    q, k, v = _qkv(B=2, H=3, S=64, D=16, seed=12)
    _, stats = int_flash_attention(q, k, v, bits=8, return_stats=True)
    for name in ("q_scale_shape", "k_scale_shape", "v_scale_shape"):
        assert stats[name] == (1, 3, 1, 16), f"{name} must be (1,H,1,D), got {stats[name]}"


def test_scales_calibrated_on_one_batch_size_work_on_another():
    """Direct consequence of batch-independence: calibrate at B=1, infer at B=4."""
    q1, k1, v1 = _qkv(B=1, H=3, S=32, D=16, seed=13)
    sc = calibrate_scales(q1, k1, v1, bits=8)
    q4, k4, v4 = _qkv(B=4, H=3, S=32, D=16, seed=14)
    out = _raw_flash(q4, k4, v4, bits=8, scales=sc)
    assert out.shape == (4, 3, 32, 16)
    assert torch.isfinite(out).all()


def test_per_channel_quantizer_uses_a_static_scale():
    """The quantizer must NOT derive a scale from x -- that would be dynamic quantization."""
    x = torch.randn(2, 3, 8, 16) * 5
    sc = calibrate_scales(x, x, x, bits=8)
    assert sc.q.shape == (3, 16), "one scale per (head, head_dim)"
    s = sc._view(sc.q)  # noqa: SLF001
    q = quantize_per_channel(x, s, 127)
    assert q.abs().max() <= 127
    assert _corr(q * s, x) > 0.999
    # a channel's scale is fixed, so re-quantizing DIFFERENT data with it must reuse it
    y = x * 0.01
    q2 = quantize_per_channel(y, s, 127)
    assert q2.abs().max() < 127, "a static scale must not re-adapt to smaller data"


def test_kernel_refuses_to_run_without_calibrated_scales():
    """No dynamic quantization: the kernel must not silently invent scales."""
    q, k, v = _qkv(S=32, seed=20)
    with pytest.raises(ValueError, match="scales is required"):
        _raw_flash(q, k, v, bits=8)


def test_scales_are_reused_not_recomputed_per_call():
    """Same frozen scales + same input => bit-identical output on repeat calls."""
    q, k, v = _qkv(S=64, seed=21)
    sc = calibrate_scales(q, k, v, bits=8)
    a = _raw_flash(q, k, v, bits=8, scales=sc)
    b = _raw_flash(q, k, v, bits=8, scales=sc)
    assert torch.equal(a, b)
    # and scales calibrated on OTHER data must still be honoured (not re-derived from q/k/v)
    other = calibrate_scales(q * 4, k * 4, v * 4, bits=8)
    c = _raw_flash(q, k, v, bits=8, scales=other)
    assert not torch.equal(a, c), "kernel ignored the supplied scales"


def test_calibrator_accumulates_across_batches():
    cal = PerChannelCalibrator()
    torch.manual_seed(22)
    a = torch.randn(1, 3, 16, 8)
    b = torch.randn(1, 3, 16, 8) * 7  # wider ranges
    cal.observe(a, a, a)
    first = cal.freeze(bits=8).q.clone()
    cal.observe(b, b, b)
    second = cal.freeze(bits=8).q
    assert (second >= first).all(), "abs-max accumulation must be monotone"
    assert (second > first).any()


def test_calibrator_rejects_freeze_before_observe():
    with pytest.raises(ValueError, match="freeze\\(\\) before any observe"):
        PerChannelCalibrator().freeze(bits=8)


def test_asym_and_mse_need_calibrated_probability_rows():
    cal = PerChannelCalibrator()
    q, k, v = _qkv(S=32, seed=23)
    cal.observe(q, k, v)
    for mode in ("asym", "mse"):
        with pytest.raises(ValueError, match="needs calibrated probability rows"):
            cal.freeze(bits=8, prob_clip=mode)


def test_prob_grid_represents_near_uniform_long_rows():
    """The uint8 regression: 1/255 > 1/978 made near-uniform rows round to all-zero."""
    assert 1.0 / PROB_QMAX < 1.0 / 978
    q = torch.zeros(1, 1, 4, 8)
    k = torch.zeros(1, 1, 978, 8)
    v = torch.randn(1, 1, 978, 8)
    out = int_flash_attention(q, k, v, bits=8, tile=128)
    assert torch.isfinite(out).all()
    assert out.abs().max() > 0, "uniform attention collapsed to zero output"


# ------------------------------------------------- softmax quantization: absmax/asym/mse


def test_asym_matches_absmax_because_pmin_calibrates_to_zero():
    """Pins the measured result: at a 2**16 probability grid the W-MSE search returns
    P_min = 0, so the asymmetric zero-shift reduces to the symmetric grid. That is the
    objective behaving correctly -- the probability grid is not the bottleneck (8 bits costs
    only 1.2e-5 corr), so a dead zone has nothing to reclaim."""
    q, k, v = _qkv(B=1, H=2, S=256, D=32, seed=13)
    ref = _float_attention(q, k, v)
    a = _corr(int_flash_attention(q, k, v, bits=8, prob_clip="absmax"), ref)
    y, stats = int_flash_attention(q, k, v, bits=8, prob_clip="asym", return_stats=True)
    assert stats["pmin"] == 0.0, f"P_min calibrated to {stats['pmin']}; recheck the finding"
    assert abs(_corr(y, ref) - a) < 1e-6


def test_static_mse_prob_clip_is_inert_not_harmful():
    """RETRACTION pinned as a test.

    An earlier measurement reported MSE on the probability grid costing -0.0253 corr (0/10
    seeds). That was an artefact of a bug, not a property of MSE: the ceiling was recomputed
    per tile, so codes from different tiles denoted different probabilities while being
    summed into one accumulator. With the ceiling frozen across tiles (as a static
    calibrated value must be), MSE is bit-identical to abs-max -- inert, the same conclusion
    that holds for Q/K/V, and for the same reason.
    """
    q, k, v = _qkv(B=1, H=2, S=256, D=32, seed=14)
    absmax = int_flash_attention(q, k, v, bits=8, prob_clip="absmax")
    mse = int_flash_attention(q, k, v, bits=8, prob_clip="mse")
    assert torch.equal(absmax, mse), "static MSE clip diverged from abs-max; recheck the retraction"
    # and abs-max is the default
    assert torch.equal(int_flash_attention(q, k, v, bits=8), absmax)


def test_asym_quantizer_dead_zone_and_roundtrip():
    p = torch.tensor([[0.0, 1e-6, 1e-3, 0.01, 0.5, 1.0]])
    qmax, pmin = 255, 1e-3
    codes = quantize_probs_asym(p, pmin, qmax)
    assert codes[0, 0] == 0 and codes[0, 1] == 0, "below P_min must map to code 0"
    assert codes[0, 2] >= 1, "at P_min must map to code >= 1"
    assert codes.max() <= qmax
    deq = dequantize_probs_asym(codes, pmin, qmax)
    assert deq[0, 0] == 0.0 and deq[0, 1] == 0.0, "code 0 must dequantize to exactly 0"
    assert abs(float(deq[0, -1]) - 1.0) < step_size(pmin, qmax)


def test_wmse_ranks_head_error_above_tail_error_where_plain_mse_does_not():
    """The P_i weight is the whole point: it makes the loss track error in O = P @ V.

    Built as a direct comparison of two error patterns of equal raw magnitude -- one placed
    on the single large probability, one spread over the tail. Plain MSE cannot tell them
    apart; the P-weighted loss ranks the head error as far worse, which is what matches the
    downstream matmul.
    """
    n = 1000
    p = torch.zeros(1, n, dtype=torch.float64)
    p[0, 0] = 1.0
    p[0, 1:] = 1e-3
    eps = 1e-4

    head_bad = p.clone()
    head_bad[0, 0] -= eps * math.sqrt(n - 1)      # all the error on the head
    tail_bad = p.clone()
    tail_bad[0, 1:] -= eps                        # same total squared error, on the tail

    plain_head = float((p - head_bad).pow(2).sum())
    plain_tail = float((p - tail_bad).pow(2).sum())
    assert abs(plain_head - plain_tail) < 1e-12, "construction: raw MSE must be equal"

    w_head = float((p * (p - head_bad).pow(2)).sum())
    w_tail = float((p * (p - tail_bad).pow(2)).sum())
    assert w_head > 100 * w_tail, f"W-MSE not head-dominated: head={w_head:.3e} tail={w_tail:.3e}"


def test_wmse_loss_is_zero_for_an_exact_grid():
    """Sanity: a grid fine enough to represent p exactly must give ~zero loss."""
    p = torch.tensor([[1.0, 0.5, 0.25]], dtype=torch.float64)
    assert float(wmse_loss(p, 0.0, 1 << 20)) < 1e-12


def test_search_pmin_is_within_range_and_deterministic():
    torch.manual_seed(0)
    p = torch.softmax(torch.randn(1, 1, 32, 500) * 3, dim=-1)
    p = p / p.amax(dim=-1, keepdim=True)
    a = search_pmin_wmse(p, 255)
    assert a == search_pmin_wmse(p, 255), "search must be deterministic"
    assert 0.0 <= a <= 0.05, a


def test_pmin_becomes_nonzero_only_on_a_coarse_grid():
    """The dead zone earns its keep only where the probability grid is genuinely coarse."""
    torch.manual_seed(0)
    p = torch.softmax(torch.randn(1, 1, 64, 978) * 3, dim=-1)
    p = p / p.amax(dim=-1, keepdim=True)
    assert search_pmin_wmse(p, 15) > 0.0, "int4 probs should want a dead zone"
    assert search_pmin_wmse(p, 1 << 16) == 0.0, "16-bit probs should not"


# --------------------------------------------------------------- SmoothQuant-style spread


def test_smooth_qk_is_score_preserving():
    """q/t and k*t leave sum_d q*k unchanged -- only the range split moves."""
    torch.manual_seed(0)
    q, k = torch.randn(1, 2, 64, 32, dtype=torch.float64), torch.randn(1, 2, 64, 32, dtype=torch.float64)
    q[..., 0] *= 100.0
    qs, ks, _ = smooth_qk(q, k, alpha=0.5)
    assert torch.allclose(q @ k.transpose(-1, -2), qs @ ks.transpose(-1, -2))


def test_smooth_qk_equalizes_per_channel_ranges_at_alpha_half():
    torch.manual_seed(0)
    q, k = torch.randn(1, 2, 64, 32), torch.randn(1, 2, 64, 32)
    q[..., 0] *= 100.0
    qs, ks, _ = smooth_qk(q, k, alpha=0.5)
    aq = qs.abs().amax(dim=-2)
    ak = ks.abs().amax(dim=-2)
    assert torch.allclose(aq, ak, rtol=1e-4), "alpha=0.5 should equalize the two ranges"


def test_smoothing_rescues_per_tensor_but_is_inert_on_per_channel():
    """Measured: +0.192 corr on per-tensor QK^T (8/8 seeds), exactly +0.000000 on
    per-channel. The product s_q[d]*s_k[d] is invariant to the migration -- t cancels -- so
    there is nothing left to move once every channel already has its own scale. Smoothing's
    value is that it makes the COARSER (deployable, one-scale-per-tensor) granularity work."""
    torch.manual_seed(0)
    q, k = torch.randn(1, 4, 256, 64), torch.randn(1, 4, 256, 64)
    q[..., 0] *= 100.0
    k[..., 3] *= 80.0
    ref = q @ k.transpose(-1, -2)
    qs, ks, _ = smooth_qk(q, k, alpha=0.5)

    pt = _corr(_per_tensor(q) @ _per_tensor(k).transpose(-1, -2), ref)
    pt_sm = _corr(_per_tensor(qs) @ _per_tensor(ks).transpose(-1, -2), ref)
    assert pt_sm > pt + 0.05, f"smoothing failed to rescue per-tensor: {pt:.4f} -> {pt_sm:.4f}"

    # the per-channel product weight is unchanged by the migration
    w_before = q.abs().amax(-2) * k.abs().amax(-2)
    w_after = qs.abs().amax(-2) * ks.abs().amax(-2)
    assert torch.allclose(w_before, w_after, rtol=1e-3), "s_q*s_k should be smoothing-invariant"


def test_smooth_qk_rejects_bad_alpha():
    q, k = torch.randn(1, 1, 8, 4), torch.randn(1, 1, 8, 4)
    with pytest.raises(ValueError, match="alpha must be in"):
        smooth_qk(q, k, alpha=1.5)
