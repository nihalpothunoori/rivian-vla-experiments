"""Bit-exact parity: reimplemented ``respinquant`` vs the original 3.11 bytecode.

The original ``respinquant.py`` source was lost; only ``respinquant.cpython-311.pyc``
survived, and the int16 model ran through a shim that ``exec()``d it. This test pins the
reimplementation to that bytecode as an oracle: it loads the ``.pyc`` into a throwaway
module and asserts every public function produces bit-identical results.

Skips if the ``.pyc`` backup is gone (it is the oracle, not a dependency of the
reimplementation) or if the running interpreter is not 3.11 (the magic number differs).
"""

from __future__ import annotations

import marshal
import pathlib
import sys
import types

import pytest
import torch
from torch import nn

from openpi.omni_respin_w8a8 import respinquant as new

PYC = pathlib.Path(__file__).resolve().parents[4] / "outputs/pyc_backup_quant/omni_respin_w8a8/respinquant.cpython-311.pyc"

pytestmark = pytest.mark.skipif(
    not PYC.is_file() or sys.version_info[:2] != (3, 11),
    reason="original .pyc oracle unavailable or interpreter is not 3.11",
)


@pytest.fixture(scope="module")
def ref():
    """The original bytecode, loaded as a standalone module (no shim, no sys.modules entry)."""
    mod = types.ModuleType("_respinquant_oracle")
    mod.__dict__["__name__"] = "_respinquant_oracle"
    exec(marshal.loads(PYC.read_bytes()[16:]), mod.__dict__)  # noqa: S102
    return mod


class _RMSNorm(nn.Module):
    """Gemma-style RMSNorm: scales by (1 + weight). No ``dense`` attr => absorbable."""

    def __init__(self, dim: int):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(dim) * 0.1)


class _Attn(nn.Module):
    def __init__(self, dim: int, bias: bool = False):
        super().__init__()
        self.q_proj = nn.Linear(dim, dim, bias=bias)
        self.k_proj = nn.Linear(dim, dim, bias=bias)
        self.v_proj = nn.Linear(dim, dim, bias=bias)
        self.o_proj = nn.Linear(dim, dim, bias=bias)


class _MLP(nn.Module):
    def __init__(self, dim: int, hidden: int):
        super().__init__()
        self.gate_proj = nn.Linear(dim, hidden, bias=False)
        self.up_proj = nn.Linear(dim, hidden, bias=False)
        self.down_proj = nn.Linear(hidden, dim, bias=False)


class _Layer(nn.Module):
    def __init__(self, dim: int, hidden: int, bias: bool = False):
        super().__init__()
        self.self_attn = _Attn(dim, bias=bias)
        self.mlp = _MLP(dim, hidden)
        self.input_layernorm = _RMSNorm(dim)
        self.post_attention_layernorm = _RMSNorm(dim)

    def forward(self, h):  # so forward hooks fire in collect_stack_activations
        return h


class _Stack(nn.Module):
    def __init__(self, n: int, dim: int, hidden: int, bias: bool = False):
        super().__init__()
        self.layers = nn.ModuleList([_Layer(dim, hidden, bias=bias) for _ in range(n)])

    def forward(self, h):
        for lyr in self.layers:
            h = lyr(h)
        return h


def _stack(n=2, dim=12, hidden=20, bias=False, seed=0):
    torch.manual_seed(seed)
    return _Stack(n, dim, hidden, bias=bias)


def _same(a: nn.Module, b: nn.Module) -> None:
    sa, sb = a.state_dict(), b.state_dict()
    assert sa.keys() == sb.keys()
    for k in sa:
        assert torch.equal(sa[k], sb[k]), f"mismatch at {k}"


# --------------------------------------------------------------------------- pure fns


@pytest.mark.parametrize("n", [1, 2, 4, 8, 16, 64])
def test_hadamard(ref, n):
    assert torch.equal(new._hadamard(n, "cpu", torch.float32), ref._hadamard(n, "cpu", torch.float32))


@pytest.mark.parametrize("dim", [1, 2, 8, 16, 64, 12, 20, 100])  # power-of-2 and not
@pytest.mark.parametrize("seed", [0, 7])
def test_orthogonal_rotation(ref, dim, seed):
    a = new.orthogonal_rotation(dim, seed=seed)
    b = ref.orthogonal_rotation(dim, seed=seed)
    assert torch.equal(a, b)
    # Orthogonal, but NOT necessarily a proper rotation: the det<0 correction guards only
    # the QR branch, so the Hadamard branch can return a reflection (dim=2 has det=-1).
    # Either is fine for the fusion -- R.T @ R == I is the only property relied on.
    assert torch.allclose(a.T @ a, torch.eye(dim), atol=1e-5)
    assert abs(abs(float(torch.det(a))) - 1.0) < 1e-4


# ``torch.pca_lowrank`` draws its random projection from the GLOBAL torch RNG, which the
# ``seed`` argument does not touch (that only seeds the orthogonal-complement draw). So the
# two implementations agree only when the global RNG is at the same state for both calls.
# This is a property of the original code, reproduced deliberately -- see
# test_residual_subspace_rotation_is_not_reproducible_across_calls.
@pytest.mark.parametrize("shape", [(64, 12), (9, 12), (200, 20), (3, 8)])
@pytest.mark.parametrize("seed", [0, 3])
def test_residual_subspace_rotation(ref, shape, seed):
    torch.manual_seed(1)
    acts = torch.randn(*shape)
    torch.manual_seed(42)
    a = new.residual_subspace_rotation(acts, seed=seed)
    torch.manual_seed(42)
    b = ref.residual_subspace_rotation(acts, seed=seed)
    assert torch.equal(a, b)


def test_residual_subspace_rotation_is_not_reproducible_across_calls():
    """Pins the footgun: the `seed` argument does NOT determinize this function.

    `torch.pca_lowrank` samples its projection from the global RNG, so two calls with an
    identical `seed` return different rotations. Any caller that needs a reproducible R
    must pin the global torch seed itself. Recorded as a test so the behaviour cannot
    change silently -- if a future fix makes `seed` sufficient, this test fails loudly.
    """
    torch.manual_seed(1)
    acts = torch.randn(64, 12)
    a = new.residual_subspace_rotation(acts, seed=0)
    b = new.residual_subspace_rotation(acts, seed=0)
    assert not torch.equal(a, b), "seed= now determinizes this; update the docstring + callers"
    torch.manual_seed(7)
    c = new.residual_subspace_rotation(acts, seed=0)
    torch.manual_seed(7)
    d = new.residual_subspace_rotation(acts, seed=0)
    assert torch.equal(c, d), "pinning the global RNG must make it reproducible"


def test_residual_subspace_rotation_falls_back_on_error(ref):
    """Degenerate input must take the except branch in BOTH implementations."""
    acts = torch.zeros(1, 12)  # n=1 -> q clamps to 8 > n, pca_lowrank raises
    torch.manual_seed(42)
    a = new.residual_subspace_rotation(acts, seed=0)
    torch.manual_seed(42)
    b = ref.residual_subspace_rotation(acts, seed=0)
    assert torch.equal(a, b)
    # the except branch is deterministic: orthogonal_rotation(12, seed=0)
    assert torch.equal(a, new.orthogonal_rotation(12, seed=0))


# ------------------------------------------------------------------------ in-place fns


@pytest.mark.parametrize("bias", [False, True])
def test_fuse_input_rotation(ref, bias):
    torch.manual_seed(2)
    lin_a = nn.Linear(12, 16, bias=bias)
    lin_b = nn.Linear(12, 16, bias=bias)
    lin_b.load_state_dict(lin_a.state_dict())
    R = new.orthogonal_rotation(12, seed=0)
    new.fuse_input_rotation(lin_a, R)
    ref.fuse_input_rotation(lin_b, R)
    _same(lin_a, lin_b)


@pytest.mark.parametrize("bias", [False, True])
def test_fuse_output_rotation(ref, bias):
    """bias=True exercises the b' = R.T @ b branch."""
    torch.manual_seed(3)
    lin_a = nn.Linear(16, 12, bias=bias)
    lin_b = nn.Linear(16, 12, bias=bias)
    lin_b.load_state_dict(lin_a.state_dict())
    R = new.orthogonal_rotation(12, seed=0)
    new.fuse_output_rotation(lin_a, R)
    ref.fuse_output_rotation(lin_b, R)
    _same(lin_a, lin_b)


def test_rotate_embedding(ref):
    torch.manual_seed(4)
    ea = nn.Embedding(30, 12)
    eb = nn.Embedding(30, 12)
    eb.load_state_dict(ea.state_dict())
    R = new.orthogonal_rotation(12, seed=0)
    new.rotate_embedding(ea, R)
    ref.rotate_embedding(eb, R)
    _same(ea, eb)


def test_absorb_rmsnorm_into_linears(ref):
    sa, sb = _stack(seed=5), _stack(seed=5)
    _same(sa, sb)  # precondition
    la, lb = sa.layers[0], sb.layers[0]
    new.absorb_rmsnorm_into_linears(la.input_layernorm, [la.self_attn.q_proj, la.self_attn.k_proj])
    ref.absorb_rmsnorm_into_linears(lb.input_layernorm, [lb.self_attn.q_proj, lb.self_attn.k_proj])
    _same(sa, sb)
    assert torch.equal(la.input_layernorm.weight.data, torch.zeros(12))  # zeroed after fold


def test_absorb_rmsnorm_rejects_adarms(ref):
    """adaRMS has a timestep-dependent scale; both impls must refuse it."""
    norm = _RMSNorm(12)
    norm.dense = nn.Linear(12, 12)
    lin = nn.Linear(12, 12)
    with pytest.raises(ValueError, match="adaRMS"):
        new.absorb_rmsnorm_into_linears(norm, [lin])
    with pytest.raises(ValueError, match="adaRMS"):
        ref.absorb_rmsnorm_into_linears(norm, [lin])


def test_absorb_rmsnorm_no_weight_is_noop(ref):
    class _Bare(nn.Module):
        pass

    lin_a, lin_b = nn.Linear(12, 12), nn.Linear(12, 12)
    lin_b.load_state_dict(lin_a.state_dict())
    new.absorb_rmsnorm_into_linears(_Bare(), [lin_a])
    ref.absorb_rmsnorm_into_linears(_Bare(), [lin_b])
    _same(lin_a, lin_b)


def test_absorb_vlm_rmsnorms(ref):
    sa, sb = _stack(n=3, seed=6), _stack(n=3, seed=6)
    new.absorb_vlm_rmsnorms(sa.layers)
    ref.absorb_vlm_rmsnorms(sb.layers)
    _same(sa, sb)


# ------------------------------------------------------------------- the whole pipeline


@pytest.mark.parametrize("absorb_norms", [True, False])
@pytest.mark.parametrize("with_acts", [True, False])
@pytest.mark.parametrize("bias", [False, True])
def test_apply_global_respin_stack(ref, absorb_norms, with_acts, bias):
    sa, sb = _stack(n=3, seed=7, bias=bias), _stack(n=3, seed=7, bias=bias)
    torch.manual_seed(8)
    acts = torch.randn(80, 12) if with_acts else None
    # global RNG pinned per call: the acts path goes through pca_lowrank (see note above)
    torch.manual_seed(42)
    Ra = new.apply_global_respin_stack(sa.layers, acts, seed=1, absorb_norms=absorb_norms)
    torch.manual_seed(42)
    Rb = ref.apply_global_respin_stack(sb.layers, acts, seed=1, absorb_norms=absorb_norms)
    assert torch.equal(Ra, Rb)
    _same(sa, sb)


def test_apply_global_respin_stack_empty_acts_uses_orthogonal(ref):
    """acts.numel() == 0 must take the orthogonal_rotation branch, not PCA."""
    sa, sb = _stack(seed=9), _stack(seed=9)
    empty = torch.zeros(0, 12)
    Ra = new.apply_global_respin_stack(sa.layers, empty, seed=2)
    Rb = ref.apply_global_respin_stack(sb.layers, empty, seed=2)
    assert torch.equal(Ra, Rb)
    assert torch.equal(Ra, new.orthogonal_rotation(12, seed=2))
    _same(sa, sb)


# ---------------------------------------------------------------------------- the hook


def test_collect_stack_activations(ref):
    sa, sb = _stack(n=2, seed=10), _stack(n=2, seed=10)
    torch.manual_seed(11)
    x = torch.randn(4, 7, 12)
    a = new.collect_stack_activations(sa, "layers.0", lambda: sa(x))
    b = ref.collect_stack_activations(sb, "layers.0", lambda: sb(x))
    assert torch.equal(a, b)
    assert a.shape == (28, 12)


def test_collect_stack_activations_respects_max_tokens(ref):
    sa, sb = _stack(n=2, seed=12), _stack(n=2, seed=12)
    torch.manual_seed(13)
    x = torch.randn(8, 40, 12)  # 320 tokens per call, cap well below

    def run(s):
        for _ in range(4):
            s(x)

    a = new.collect_stack_activations(sa, "layers.0", lambda: run(sa), max_tokens=100)
    b = ref.collect_stack_activations(sb, "layers.0", lambda: run(sb), max_tokens=100)
    assert torch.equal(a, b)
    assert a.shape[0] <= 100


def test_collect_stack_activations_no_calls_returns_empty(ref):
    sa, sb = _stack(seed=14), _stack(seed=14)
    a = new.collect_stack_activations(sa, "layers.0", lambda: None)
    b = ref.collect_stack_activations(sb, "layers.0", lambda: None)
    assert torch.equal(a, b)
    assert a.shape == (0, 12)
