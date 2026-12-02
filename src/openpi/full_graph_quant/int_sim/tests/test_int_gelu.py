"""Unit tests for M5 integer GELU / GeGLU."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from openpi.full_graph_quant.int_sim.int_gelu import BridgedIntGemmaMLP, int_gelu


def _corr(a: torch.Tensor, b: torch.Tensor) -> float:
    aa = a.float().reshape(-1)
    bb = b.float().reshape(-1)
    return float(torch.corrcoef(torch.stack([aa, bb]))[0, 1])


def test_int_gelu_float_ref_corr():
    torch.manual_seed(0)
    s = 0.01
    x = torch.randn(8, 64)
    x_q = torch.round(x / s).clamp(-32767, 32767).to(torch.int16)
    y_q = int_gelu(x_q, act_scale=s, impl="float_ref")
    ref = F.gelu(x_q.float() * s, approximate="tanh") / s
    assert _corr(y_q.float(), ref) > 0.999


def test_int_gelu_lut16_corr():
    torch.manual_seed(1)
    s = 0.02
    x = torch.randn(4, 128) * 2
    x_q = torch.round(x / s).clamp(-32767, 32767).to(torch.int16)
    y_q = int_gelu(x_q, act_scale=s, impl="lut16")
    ref = F.gelu(x_q.float() * s, approximate="tanh") / s
    assert _corr(y_q.float(), ref) > 0.999


def test_bridged_gemma_mlp_local_corr():
    torch.manual_seed(0)

    class FakeMLP(nn.Module):
        def __init__(self):
            super().__init__()
            self.hidden_size = 64
            self.intermediate_size = 128
            self.gate_proj = nn.Linear(64, 128, bias=False)
            self.up_proj = nn.Linear(64, 128, bias=False)
            self.down_proj = nn.Linear(128, 64, bias=False)
            self.act_fn = lambda t: F.gelu(t, approximate="tanh")

        def forward(self, x):
            return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))

    fp = FakeMLP()
    bridged = BridgedIntGemmaMLP(fp, bits=16, gelu_impl="lut16")
    # Calibrate scales
    bridged.enable_calibration()
    x_cal = torch.randn(16, 64)
    _ = bridged(x_cal)
    bridged.freeze_scales()

    x = torch.randn(8, 64)
    with torch.no_grad():
        y_i = bridged(x)
        y_f = fp(x)
    assert _corr(y_i, y_f) >= 0.99
