"""The per-channel attention patch and the three variant configs.

The patch replaces ``int_sim.integer_attention``'s whole core, so these tests check the two
things that could silently go wrong: that the delegation actually fires (and is reversible),
and that nothing is dynamically quantized -- scales must be calibrated once, frozen, and then
reused regardless of what data arrives.
"""

from __future__ import annotations

import pytest
import torch

from openpi.full_graph_quant.int_sim import int_flash
from openpi.full_graph_quant.int_sim.int_attention import integer_attention
from openpi.full_graph_quant.perchannel import attn_patch
from openpi.full_graph_quant.perchannel.build import VARIANTS, PerChannelOptions, graph_options


@pytest.fixture(autouse=True)
def _clean_flags():
    attn_patch.disable_perchannel_attn()
    attn_patch.reset()
    int_flash.disable_flash()
    yield
    attn_patch.disable_perchannel_attn()
    attn_patch.reset()
    int_flash.disable_flash()


def _qkv(B=1, H=4, S=64, D=16, seed=0):
    torch.manual_seed(seed)
    return tuple(torch.randn(B, H, S, D) for _ in range(3))


def _kw(q, k, v, bits=16):
    qmax = 32767 if bits == 16 else 127
    return {
        "q_scale": q.abs().amax(dim=(0, 2, 3)) / qmax,
        "k_scale": k.abs().amax(dim=(0, 2, 3)) / qmax,
        "v_scale": v.abs().amax(dim=(0, 2, 3)) / qmax,
        "logit_scale": ((q @ k.transpose(-1, -2)) * (q.shape[-1] ** -0.5)).abs().amax(dim=(0, 2, 3)) / 32767,
        "bits": bits,
        "prob_bits": 8,
    }


def _corr(a, b):
    a, b = a.flatten().double(), b.flatten().double()
    a, b = a - a.mean(), b - b.mean()
    return float((a @ b) / (a.norm() * b.norm()))


def _float_attention(q, k, v):
    s = torch.matmul(q, k.transpose(-1, -2)) * (q.shape[-1] ** -0.5)
    return torch.matmul(torch.softmax(s, dim=-1), v).transpose(1, 2)


def _calibrate(q, k, v, scaling, kw, *, bits=16, prob_clip="absmax", tile=32):
    attn_patch.enable_perchannel_attn(bits=bits, prob_clip=prob_clip, tile=tile)
    attn_patch.enable_calibration()
    integer_attention(q, k, v, None, scaling, **kw)
    attn_patch.freeze_scales()


# ---------------------------------------------------------------------------- delegation


def test_patch_intercepts_integer_attention_and_is_reversible():
    q, k, v = _qkv(seed=1)
    kw = _kw(q, k, v)
    scaling = q.shape[-1] ** -0.5
    eager, _ = integer_attention(q, k, v, None, scaling, **kw)

    _calibrate(q, k, v, scaling, kw)
    patched, _ = integer_attention(q, k, v, None, scaling, **kw)
    assert not torch.equal(patched, eager), "patch did not take effect"

    attn_patch.disable_perchannel_attn()
    restored, _ = integer_attention(q, k, v, None, scaling, **kw)
    assert torch.equal(restored, eager), "disabling must restore the eager result exactly"


def test_patch_takes_precedence_over_the_tiling_flag():
    """The per-channel kernel is itself tiled, so it subsumes int_flash."""
    q, k, v = _qkv(seed=2)
    kw = _kw(q, k, v)
    scaling = q.shape[-1] ** -0.5
    _calibrate(q, k, v, scaling, kw)
    a, _ = integer_attention(q, k, v, None, scaling, **kw)
    int_flash.enable_flash(tile=16)  # should be ignored while perchannel is on
    b, _ = integer_attention(q, k, v, None, scaling, **kw)
    assert torch.equal(a, b)


def test_output_shape_matches_the_eager_contract():
    q, k, v = _qkv(B=2, H=4, S=32, D=16, seed=3)
    kw = _kw(q, k, v)
    scaling = q.shape[-1] ** -0.5
    eager, _ = integer_attention(q, k, v, None, scaling, **kw)
    _calibrate(q, k, v, scaling, kw)
    out, _ = integer_attention(q, k, v, None, scaling, **kw)
    assert out.shape == eager.shape and out.dtype == eager.dtype


@pytest.mark.parametrize("bits", [8, 16])
def test_tracks_the_float_reference(bits):
    q, k, v = _qkv(S=128, seed=4)
    kw = _kw(q, k, v, bits=bits)
    scaling = q.shape[-1] ** -0.5
    _calibrate(q, k, v, scaling, kw, bits=bits)
    out, _ = integer_attention(q, k, v, None, scaling, **kw)
    assert _corr(out, _float_attention(q, k, v)) > 0.99


def test_tile_width_does_not_change_the_result():
    q, k, v = _qkv(S=128, seed=5)
    kw = _kw(q, k, v)
    scaling = q.shape[-1] ** -0.5
    outs = []
    for tile in (128, 64, 32, 16):
        _calibrate(q, k, v, scaling, kw, tile=tile)
        o, _ = integer_attention(q, k, v, None, scaling, **kw)
        outs.append(o)
    for o in outs[1:]:
        assert _corr(o, outs[0]) > 0.9995


# -------------------------------------------------------------- no dynamic quantization


def test_refuses_to_run_before_scales_are_frozen():
    q, k, v = _qkv(seed=6)
    kw = _kw(q, k, v)
    attn_patch.enable_perchannel_attn(bits=16)
    with pytest.raises(ValueError, match="no frozen scales for geometry"):
        integer_attention(q, k, v, None, q.shape[-1] ** -0.5, **kw)


def test_freeze_before_calibrate_is_rejected():
    attn_patch.enable_perchannel_attn(bits=16)
    with pytest.raises(ValueError, match="before enable_calibration"):
        attn_patch.freeze_scales()


def test_frozen_scales_are_per_head_dim_and_batch_independent():
    q, k, v = _qkv(B=2, H=4, S=32, D=16, seed=7)
    kw = _kw(q, k, v)
    _calibrate(q, k, v, q.shape[-1] ** -0.5, kw)
    sc = attn_patch.scales((4, 16))
    assert sc is not None, f"no scales for geometry (4, 16); have {sorted(attn_patch.scales())}"
    assert sc.q.shape == (4, 16), f"expected (H, D), got {tuple(sc.q.shape)}"
    assert sc.k.shape == (4, 16)
    assert sc.v.shape == (4, 16)


def test_scales_do_not_re_adapt_to_new_data():
    """The defining property of static quantization: calibrate once, reuse forever."""
    q, k, v = _qkv(S=64, seed=8)
    kw = _kw(q, k, v)
    scaling = q.shape[-1] ** -0.5
    _calibrate(q, k, v, scaling, kw)
    key = (q.shape[1], q.shape[-1])
    frozen = attn_patch.scales(key).q.clone()
    # push much larger activations through; the scales must not move
    integer_attention(q * 50, k * 50, v * 50, None, scaling, **kw)
    assert torch.equal(attn_patch.scales(key).q, frozen), "scales adapted at inference"


def test_calibration_is_monotone_across_batches():
    q, k, v = _qkv(S=32, seed=9)
    kw = _kw(q, k, v)
    scaling = q.shape[-1] ** -0.5
    attn_patch.enable_perchannel_attn(bits=16)
    attn_patch.enable_calibration()
    integer_attention(q, k, v, None, scaling, **kw)
    attn_patch.freeze_scales()
    key = (q.shape[1], q.shape[-1])
    first = attn_patch.scales(key).q.clone()
    attn_patch.enable_calibration()
    integer_attention(q, k, v, None, scaling, **kw)
    integer_attention(q * 6, k * 6, v * 6, None, scaling, **kw)
    attn_patch.freeze_scales()
    assert (attn_patch.scales(key).q >= first).all()
    assert (attn_patch.scales(key).q > first).any()


@pytest.mark.parametrize("prob_clip", ["asym", "mse"])
def test_calibrated_prob_clip_modes_produce_a_constant(prob_clip):
    """asym/mse need calibrated probability rows; the result must be a frozen scalar."""
    q, k, v = _qkv(S=64, seed=10)
    kw = _kw(q, k, v)
    scaling = q.shape[-1] ** -0.5
    _calibrate(q, k, v, scaling, kw, prob_clip=prob_clip)
    sc = attn_patch.scales((q.shape[1], q.shape[-1]))
    assert isinstance(sc.pmin, float) and isinstance(sc.prob_ceil, float)
    out, _ = integer_attention(q, k, v, None, scaling, **kw)
    assert torch.isfinite(out).all()


# ------------------------------------------------------------------------ variant configs


def test_all_three_variants_request_per_channel_weights():
    for v in VARIANTS:
        assert graph_options(PerChannelOptions(variant=v)).per_channel_weights is True


def test_variant_precision_and_attention_width():
    expect = {
        "int16_perchannel": ("w16a16", 16),
        "int8_perchannel": ("w8a8", 8),
        # hybrid_v2 puts the whole action expert -- attention included -- at INT16
        "hybrid_perchannel": ("w16a16", 16),
    }
    for v, (prec, bits) in expect.items():
        o = PerChannelOptions(variant=v)
        assert o.default_precision == prec
        assert o.attn_bits == bits


def test_variants_keep_the_strict_glue():
    """These are the strict models with granularity widened, not a different graph."""
    for v in VARIANTS:
        g = graph_options(PerChannelOptions(variant=v))
        assert g.residual_stream_dtype == "int16"
        assert g.integer_rope and g.integer_flow_euler
        assert g.swap_attn and g.swap_norms and g.swap_mlp_act


def test_unknown_variant_is_rejected():
    with pytest.raises(ValueError, match="unknown variant"):
        PerChannelOptions(variant="int4_perchannel")


def test_perchannel_globals_are_registered_with_the_exporter():
    """Otherwise a per-channel payload would reload with no attention scales -- the exact bug
    that made every m*_payload.pt unloadable."""
    from openpi.full_graph_quant.int_sim.export import _PERCHANNEL_STATE_SPEC, _capture_global_state

    assert "perchannel.attn_patch" in _PERCHANNEL_STATE_SPEC
    assert "_SCALES" in _PERCHANNEL_STATE_SPEC["perchannel.attn_patch"]
    assert "perchannel.attn_patch" in _capture_global_state()


def test_scales_are_keyed_by_attention_geometry():
    """The ViT and the VLM/expert have different head geometries (measured: head_dim 72 vs
    256), so one shared (H, D) buffer cannot hold both. An earlier global version raised on
    the first ViT call."""
    small = _qkv(H=4, S=32, D=16, seed=11)
    large = _qkv(H=2, S=32, D=64, seed=12)
    attn_patch.enable_perchannel_attn(bits=16, tile=16)
    attn_patch.enable_calibration()
    for q, k, v in (small, large):
        integer_attention(q, k, v, None, q.shape[-1] ** -0.5, **_kw(q, k, v))
    attn_patch.freeze_scales()
    assert sorted(attn_patch.scales()) == [(2, 64), (4, 16)]
    for q, k, v in (small, large):
        out, _ = integer_attention(q, k, v, None, q.shape[-1] ** -0.5, **_kw(q, k, v))
        assert torch.isfinite(out).all()


def test_unseen_geometry_is_rejected_rather_than_guessed():
    seen = _qkv(H=4, S=32, D=16, seed=13)
    attn_patch.enable_perchannel_attn(bits=16, tile=16)
    attn_patch.enable_calibration()
    integer_attention(*seen, None, seen[0].shape[-1] ** -0.5, **_kw(*seen))
    attn_patch.freeze_scales()
    unseen = _qkv(H=2, S=32, D=64, seed=14)
    with pytest.raises(ValueError, match=r"no frozen scales for geometry \(2, 64\)"):
        integer_attention(*unseen, None, unseen[0].shape[-1] ** -0.5, **_kw(*unseen))
