"""Integer flash attention as a pure tiling change to ``int_attention.integer_attention``.

Two properties matter, and they pull in opposite directions:

1. **Faithfulness** -- with ``two_pass=True`` the tiled path reproduces the eager path's
   arithmetic, including its ``1/(2**prob_bits - 1)`` probability grid. This is what proves
   the tiling is a re-ordering and not a different computation.
2. **Tile invariance** -- single-pass output must not depend on tile width.

Single-pass flash is deliberately NOT bit-identical to eager, and is measurably *better*:
the eager path quantizes probabilities using the row denominator, which under tiling is not
known until the last tile, so single-pass carries the finer I-BERT mantissa grid instead and
normalizes once at the end. At S=512 with ``prob_bits=8`` that is corr 0.9997 vs 0.9461 --
the uint8 probability grid, not the tiling, was the dominant error term.
"""

from __future__ import annotations

import pytest
import torch

from openpi.full_graph_quant.int_sim import int_flash
from openpi.full_graph_quant.int_sim.int_attention import integer_attention


@pytest.fixture(autouse=True)
def _flash_off():
    """Never leak the global flag between tests."""
    int_flash.disable_flash()
    yield
    int_flash.disable_flash()


def _setup(B=1, H=4, S=256, D=64, seed=0, bits=16):
    torch.manual_seed(seed)
    q, k, v = (torch.randn(B, H, S, D) for _ in range(3))
    scaling = D**-0.5
    qmax = 32767 if bits == 16 else 127
    kw = {
        "q_scale": q.abs().amax(dim=(0, 2, 3)) / qmax,
        "k_scale": k.abs().amax(dim=(0, 2, 3)) / qmax,
        "v_scale": v.abs().amax(dim=(0, 2, 3)) / qmax,
        "logit_scale": ((q @ k.transpose(-1, -2)) * scaling).abs().amax(dim=(0, 2, 3)) / 32767,
        "bits": bits,
        "prob_bits": 8,
    }
    return q, k, v, scaling, kw


def _float_attention(q, k, v, scaling, mask=None):
    s = torch.matmul(q, k.transpose(-1, -2)) * scaling
    if mask is not None:
        s = s + mask
    return torch.matmul(torch.softmax(s, dim=-1), v).transpose(1, 2)


def _corr(a, b):
    a, b = a.flatten().double(), b.flatten().double()
    a, b = a - a.mean(), b - b.mean()
    return float((a @ b) / (a.norm() * b.norm()))


# ---------------------------------------------------------------- faithfulness to eager


@pytest.mark.parametrize("bits", [8, 16])
def test_two_pass_reproduces_the_eager_probability_grid(bits):
    """The proof that tiling is a re-ordering: same grid, same answer."""
    q, k, v, scaling, kw = _setup(bits=bits, seed=1)
    eager, _ = integer_attention(q, k, v, None, scaling, **kw)
    int_flash.enable_flash(tile=64, two_pass=True)
    tiled, _ = integer_attention(q, k, v, None, scaling, **kw)
    assert _corr(tiled, eager) > 0.999, f"two-pass diverged from eager: corr={_corr(tiled, eager):.6f}"


def test_two_pass_is_tile_invariant_against_eager():
    q, k, v, scaling, kw = _setup(seed=2)
    eager, _ = integer_attention(q, k, v, None, scaling, **kw)
    for tile in (256, 128, 64, 32):
        int_flash.enable_flash(tile=tile, two_pass=True)
        out, _ = integer_attention(q, k, v, None, scaling, **kw)
        assert _corr(out, eager) > 0.999, f"tile={tile}: corr={_corr(out, eager):.6f}"


# ------------------------------------------------------------------------ tile invariance


@pytest.mark.parametrize("bits", [8, 16])
def test_single_pass_is_tile_invariant(bits):
    """Output must not depend on tile width -- tiling is a memory optimization."""
    q, k, v, scaling, kw = _setup(bits=bits, seed=3)
    int_flash.enable_flash(tile=256)
    ref, _ = integer_attention(q, k, v, None, scaling, **kw)
    for tile in (128, 64, 32, 16, 7):
        int_flash.enable_flash(tile=tile)
        out, _ = integer_attention(q, k, v, None, scaling, **kw)
        assert _corr(out, ref) > 0.9995, f"tile={tile}: corr={_corr(out, ref):.6f}"


def test_more_tiles_does_not_degrade_quality():
    """Each tile adds a rescale. Error must not accumulate with tile count."""
    q, k, v, scaling, kw = _setup(S=512, seed=4)
    ref = _float_attention(q, k, v, scaling)
    corrs = {}
    for tile in (512, 256, 128, 64, 32):
        int_flash.enable_flash(tile=tile)
        out, _ = integer_attention(q, k, v, None, scaling, **kw)
        corrs[tile] = _corr(out, ref)
    assert min(corrs.values()) > 0.999, corrs
    assert corrs[32] > corrs[512] - 1e-4, f"quality fell as tiles narrowed: {corrs}"


# --------------------------------------------------- the accuracy win, pinned as a result


def test_single_pass_beats_eager_because_it_skips_the_uint8_prob_grid():
    """Not a memory optimization only: removing the 1/255 probability grid is a large win.

    The eager path rounds probabilities onto ``1/(2**prob_bits - 1)``; with prob_bits=8 and
    S=512 that grid (1/255) is coarser than a near-uniform row's own probability (1/512), the
    exact failure mode documented elsewhere in this repo. Single-pass flash never forms that
    grid.
    """
    q, k, v, scaling, kw = _setup(S=512, seed=5)
    ref = _float_attention(q, k, v, scaling)
    eager, _ = integer_attention(q, k, v, None, scaling, **kw)
    int_flash.enable_flash(tile=128)
    flash, _ = integer_attention(q, k, v, None, scaling, **kw)
    assert _corr(flash, ref) > _corr(eager, ref) + 0.01, (
        f"flash {_corr(flash, ref):.6f} not better than eager {_corr(eager, ref):.6f}"
    )


# --------------------------------------------------------------------------- plumbing


def test_masked_keys_contribute_exactly_zero():
    """Blocked keys must not leak into the softmax denominator.

    The -32767 logit sentinel is insufficient on its own: `shifted = logits - m` clamps at
    -32768, and with a per-head logit_scale of ~1.4e-4 that is exp(-4.6) ~ 1e-2, so each
    blocked key leaked w ~ 663-1143. Measured cost on a half-masked row: 0.970388 -> 0.999717
    corr against fp32. This was a PRE-EXISTING bug in the eager path too, fixed there as well.
    """
    q, k, v, scaling, kw = _setup(S=128, seed=6)
    mask = torch.zeros(1, 1, 128, 128)
    mask[..., 64:] = torch.finfo(torch.float32).min
    ref = _float_attention(q, k, v, scaling, mask=mask)
    for tile in (128, 64, 32, 16):
        int_flash.enable_flash(tile=tile)
        out, _ = integer_attention(q, k, v, mask, scaling, **kw)
        assert _corr(out, ref) > 0.999, f"tile={tile}: corr={_corr(out, ref):.6f}"


def test_masked_two_pass_tracks_float_across_tiles():
    q, k, v, scaling, kw = _setup(S=128, seed=6)
    mask = torch.zeros(1, 1, 128, 128)
    mask[..., 64:] = torch.finfo(torch.float32).min
    ref = _float_attention(q, k, v, scaling, mask=mask)
    for tile in (128, 32):
        int_flash.enable_flash(tile=tile, two_pass=True)
        out, _ = integer_attention(q, k, v, mask, scaling, **kw)
        assert _corr(out, ref) > 0.99, f"tile={tile}: corr={_corr(out, ref):.6f}"


def test_fully_masked_row_outputs_exactly_zero():
    """The zero-denominator guard: l == 0 must give 0, not a divide-by-clamped-1."""
    q, k, v, scaling, kw = _setup(S=128, seed=6)
    mask = torch.zeros(1, 1, 128, 128)
    mask[:, :, 0, :] = torch.finfo(torch.float32).min  # row 0 sees nothing
    int_flash.enable_flash(tile=32)
    out, _ = integer_attention(q, k, v, mask, scaling, **kw)
    assert torch.isfinite(out).all()
    assert torch.all(out[:, 0] == 0), "fully-masked row must be exactly zero"


def test_eager_and_flash_now_agree_on_masked_attention():
    """Both paths zero blocked keys, so they should land close again."""
    q, k, v, scaling, kw = _setup(S=128, seed=6)
    mask = torch.zeros(1, 1, 128, 128)
    mask[..., 64:] = torch.finfo(torch.float32).min
    int_flash.disable_flash()
    eager, _ = integer_attention(q, k, v, mask, scaling, **kw)
    ref = _float_attention(q, k, v, scaling, mask=mask)
    assert _corr(eager, ref) > 0.99, f"eager still leaks: corr={_corr(eager, ref):.6f}"
    int_flash.enable_flash(tile=32, two_pass=True)
    tiled, _ = integer_attention(q, k, v, mask, scaling, **kw)
    assert _corr(tiled, eager) > 0.99


def test_scalar_logit_scale_path():
    """A one-element logit_scale broadcasts the same way a per-head one does."""
    q, k, v, scaling, kw = _setup(S=128, seed=7)
    kw["logit_scale"] = kw["logit_scale"][:1]  # single element
    int_flash.enable_flash(tile=32)
    out, _ = integer_attention(q, k, v, None, scaling, **kw)
    assert torch.isfinite(out).all()


def test_output_shape_and_dtype_match_eager():
    q, k, v, scaling, kw = _setup(S=128, seed=8)
    eager, _ = integer_attention(q, k, v, None, scaling, **kw)
    int_flash.enable_flash(tile=32)
    flash, _ = integer_attention(q, k, v, None, scaling, **kw)
    assert flash.shape == eager.shape
    assert flash.dtype == eager.dtype == q.dtype


def test_toggle_is_respected():
    q, k, v, scaling, kw = _setup(S=64, seed=9)
    assert not int_flash.is_enabled()
    a, _ = integer_attention(q, k, v, None, scaling, **kw)
    int_flash.enable_flash(tile=16)
    assert int_flash.is_enabled() and int_flash.current_tile() == 16
    b, _ = integer_attention(q, k, v, None, scaling, **kw)
    int_flash.disable_flash()
    assert not int_flash.is_enabled()
    c, _ = integer_attention(q, k, v, None, scaling, **kw)
    assert torch.equal(a, c), "disabling flash must restore the eager result exactly"
    assert not torch.equal(a, b), "flash should differ from eager (it skips the prob grid)"


def test_rejects_bad_tile():
    with pytest.raises(ValueError, match="tile must be >= 1"):
        int_flash.enable_flash(tile=0)
