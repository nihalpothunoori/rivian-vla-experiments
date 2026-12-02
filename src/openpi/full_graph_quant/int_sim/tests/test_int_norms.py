"""Integer norms: sum of squares, hardware sqrt, per-element divide; and the bridges around them."""

from __future__ import annotations

import dataclasses

import pytest
import torch
from torch import nn
import torch.nn.functional as F

from openpi.full_graph_quant.int_sim import int_norms as inorm
from openpi.full_graph_quant.int_sim.graph_builder import BridgedIntLayerNorm
from openpi.full_graph_quant.int_sim.graph_builder import BridgedIntRMSNorm
from openpi.full_graph_quant.int_sim.graph_builder import GraphOptions
from openpi.full_graph_quant.int_sim.graph_builder import apply_int_sim_graph
from openpi.full_graph_quant.int_sim.graph_builder import enable_calibration
from openpi.full_graph_quant.int_sim.graph_builder import freeze_scales


def _inputs(c, seed, scale=3.0, bits=16):
    torch.manual_seed(seed)
    qmax = 32767 if bits == 16 else 127
    x_f = torch.randn(4, c) * scale
    act_scale = float(x_f.abs().max().clamp_min(1e-6).item()) / qmax
    x_q = torch.round(x_f / act_scale).clamp(-qmax, qmax).to(torch.int16 if bits == 16 else torch.int8)
    return x_q, act_scale


def _ref(x_q, act_scale, kind, eps):
    x = x_q.double() * act_scale
    if kind == "rms":
        return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + eps)
    return F.layer_norm(x, (x.shape[-1],), None, None, eps)


def _corr(a, b):
    return torch.corrcoef(torch.stack([a.float().reshape(-1), b.float().reshape(-1)]))[0, 1].item()


# --------------------------------------------------------------------------- the cores


@pytest.mark.parametrize("c", [64, 2048])
def test_rmsnorm_core_is_sqrt_then_divide(c):
    x_q, s = _inputs(c, 1)
    y64 = inorm.int_rmsnorm_core64(x_q, eps=1e-6, act_scale=s, hidden_size=c)
    # the core is round((x << 30) / round(sqrt(sum x**2 + eps_int))): rebuild it in float64
    x64 = x_q.to(torch.int64)
    denom = torch.round(torch.sqrt((x64 * x64).sum(-1, keepdim=True).double() + inorm.eps_to_int_sum(1e-6, s, c)))
    exact = x64.double() * 2**30 / denom
    assert y64.dtype == torch.int64
    assert float((y64.double() - exact).abs().max()) <= 0.5 + 1e-6
    # only the sqrt and divide roundings separate it from the float norm of the same codes
    ref = _ref(x_q, s, "rms", 1e-6)
    assert float((inorm.dequant_int_norm(y64, c).double() - ref).abs().max()) <= 1e-4 * float(ref.abs().max())


@pytest.mark.parametrize("c", [64, 2048])
def test_layernorm_core_is_mean_sqrt_then_divide(c):
    x_q, s = _inputs(c, 2)
    y64 = inorm.int_layernorm_core64(x_q, eps=1e-5, act_scale=s, hidden_size=c)
    x64 = x_q.to(torch.int64)
    mean = torch.round(x64.sum(-1, keepdim=True).double() / c)  # the expectation, one divide per row
    xc = x64.double() - mean
    denom = torch.round(torch.sqrt((xc * xc).sum(-1, keepdim=True) + inorm.eps_to_int_sum(1e-5, s, c)))
    exact = xc * 2**30 / denom
    assert float((y64.double() - exact).abs().max()) <= 0.5 + 1e-6
    ref = _ref(x_q, s, "layer", 1e-5)
    assert float((inorm.dequant_int_norm(y64, c).double() - ref).abs().max()) <= 1e-4 * float(ref.abs().max())


def test_cores_take_int8_codes_and_reject_float():
    x8, s = _inputs(32, 3, bits=8)
    assert inorm.int_rmsnorm_core64(x8, act_scale=s).dtype == torch.int64
    assert inorm.int_layernorm_core64(x8, act_scale=s).dtype == torch.int64
    with pytest.raises(TypeError):
        inorm.int_rmsnorm_core64(x8.float(), act_scale=s)
    with pytest.raises(TypeError):
        inorm.int_layernorm_core64(x8.float(), act_scale=s)


def test_divide_rounds_half_away_from_zero():
    num = torch.tensor([7, -7, 5, -5, 0], dtype=torch.int64)
    den = torch.tensor([2, 2, 10, 10, 3], dtype=torch.int64)
    assert torch.equal(inorm._div_round(num, den), torch.tensor([4, -4, 1, -1, 0]))  # noqa: SLF001
    assert torch.equal(inorm._isqrt_round(torch.tensor([0, 1, 2, 3, 4, 6, 7, 10**12])), torch.tensor([0, 1, 1, 2, 2, 2, 3, 10**6]))  # noqa: SLF001


# ------------------------------------------------------------------------- the bridges


class _StubGemmaRMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6, dtype=torch.float32):
        super().__init__()
        self.eps, self.dim, self.cond_dim, self.dense = eps, dim, None, None
        self.weight = nn.Parameter((torch.randn(dim) * 0.1).to(dtype))

    def forward(self, x, cond=None):
        var = torch.mean(torch.square(x.float()), dim=-1, keepdim=True)
        return (x.float() * torch.rsqrt(var + self.eps) * (1.0 + self.weight.float())).to(x.dtype), None


class _StubAdaRMSNorm(nn.Module):
    def __init__(self, dim: int, cond_dim: int = 8, eps: float = 1e-6):
        super().__init__()
        self.eps, self.dim, self.cond_dim = eps, dim, cond_dim
        self.dense = nn.Linear(cond_dim, 3 * dim)

    def forward(self, x, cond):
        var = torch.mean(torch.square(x.float()), dim=-1, keepdim=True)
        normed = x.float() * torch.rsqrt(var + self.eps)
        mod = self.dense(cond)
        if x.ndim == 3:
            mod = mod.unsqueeze(1)
        scale, shift, gate = torch.chunk(mod, 3, dim=-1)
        return (normed * (1 + scale.float()) + shift.float()).to(x.dtype), gate.to(x.dtype)


def _run_bridged(bridged, *args):
    enable_calibration(bridged)
    with torch.no_grad():
        _ = bridged(*args)
    freeze_scales(bridged)
    with torch.no_grad():
        return bridged(*args)


def test_bridged_rmsnorm_bf16_tuple_api():
    torch.manual_seed(0)
    ref = _StubGemmaRMSNorm(32, dtype=torch.bfloat16)
    x = torch.randn(2, 8, 32, dtype=torch.bfloat16)
    with torch.no_grad():
        y_ref, g_ref = ref(x)
    y_q, g_q = _run_bridged(BridgedIntRMSNorm(ref, precision="w16a16"), x)
    assert g_ref is None and g_q is None
    assert y_q.dtype == torch.bfloat16
    assert _corr(y_ref, y_q) >= 0.999


def test_bridged_adarms_tracks_float_and_passes_gate():
    torch.manual_seed(5)
    ada = _StubAdaRMSNorm(32)
    x3, cond = torch.randn(2, 5, 32), torch.randn(2, 8)
    with torch.no_grad():
        y_ref, g_ref = ada(x3, cond)
    y_q, g_q = _run_bridged(BridgedIntRMSNorm(ada, precision="w16a16"), x3, cond)
    assert _corr(y_ref, y_q) >= 0.999
    assert torch.equal(g_q, g_ref)


def test_bridged_layernorm_bf16_and_graph():
    torch.manual_seed(3)
    ln = nn.LayerNorm(16, eps=1e-5).to(torch.bfloat16)
    x = torch.randn(3, 16, dtype=torch.bfloat16)
    with torch.no_grad():
        y_ref = ln(x)
    y_q = _run_bridged(BridgedIntLayerNorm(ln, precision="w16a16"), x)
    assert y_q.dtype == torch.bfloat16
    assert _corr(y_ref, y_q) >= 0.999

    model = nn.Sequential(nn.LayerNorm(8), nn.Linear(8, 4))
    report = apply_int_sim_graph(model, GraphOptions(default_precision="w16a16", swap_norms=True))
    assert report["layer_norms"] == 1 and report["linears"] == 1
    assert "norm_impl" not in report and "softmax_impl" not in report


def test_bridged_layernorm_affine_fp32():
    torch.manual_seed(4)
    ln = nn.LayerNorm(64)
    x = torch.randn(3, 64)
    with torch.no_grad():
        ln.weight.copy_(1 + torch.randn(64) * 0.1)
        ln.bias.copy_(torch.randn(64) * 0.1)
        y_ref = ln(x)
    bridged = BridgedIntLayerNorm(ln, precision="w16a16")
    y_q = _run_bridged(bridged, x)
    assert _corr(y_ref, y_q) >= 0.999
    assert float((y_q - y_ref).abs().max()) <= 4 * float(bridged.out_scale)


def test_graph_options_have_no_backend_selectors():
    d = dataclasses.asdict(GraphOptions())
    assert "norm_impl" not in d and "softmax_impl" not in d
    assert GraphOptions(**d) == GraphOptions()
