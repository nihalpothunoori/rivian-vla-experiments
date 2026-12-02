"""BridgedIntLinear with quantize_bias: the bias lives on the int32 accumulator grid."""

from __future__ import annotations

import torch
from torch import nn

from openpi.full_graph_quant.int_sim.graph_builder import BridgedIntLinear, GraphOptions


def _calibrated(linear: nn.Linear, x: torch.Tensor, *, quantize_bias: bool) -> BridgedIntLinear:
    m = BridgedIntLinear(linear, precision="w16a16", per_channel=False, quantize_bias=quantize_bias)
    m.enable_calibration()
    m(x)
    m.freeze_scales()
    return m


def test_bias_acc_is_int32_on_accumulator_grid():
    torch.manual_seed(0)
    lin = nn.Linear(64, 32, bias=True)
    x = torch.randn(8, 64)
    m = _calibrated(lin, x, quantize_bias=True)
    assert m.bias_acc.dtype == torch.int32
    acc_scale = (m.act_scale * m.weight_scale).double()
    expected = torch.round(lin.bias.detach().double() / acc_scale).to(torch.int32)
    assert torch.equal(m.bias_acc, expected)


def test_quantized_bias_within_half_accumulator_step_of_float_bias():
    torch.manual_seed(1)
    lin = nn.Linear(64, 32, bias=True)
    x = torch.randn(8, 64)
    q = _calibrated(lin, x, quantize_bias=True)
    f = _calibrated(lin, x, quantize_bias=False)
    step = float(q.act_scale * q.weight_scale)
    diff = (q(x).double() - f(x).double()).abs().max().item()
    # rounding the bias moves each output by at most half a step (+ fp32 slack)
    assert diff <= 0.5 * step * 1.01 + 1e-6, (diff, step)
    assert diff > 0.0  # it really is a different (quantized) bias


def test_no_bias_layer_is_unaffected():
    lin = nn.Linear(16, 8, bias=False)
    m = BridgedIntLinear(lin, quantize_bias=True, per_channel=False)
    assert not m.quantize_bias
    assert "bias_acc" not in dict(m.named_buffers())


def test_quantize_bias_is_on_by_default():
    assert GraphOptions().quantize_bias is True
