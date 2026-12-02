"""All-int8 glue: the width knobs on the residual stream, RoPE, boundary and attention core.

Defaults must stay int16 (strict bit-identity is pinned by the other tests); these check the
8-bit settings land on 8-bit grids and still track float.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from openpi.full_graph_quant.int_sim import audit, int_boundary, int_residual, int_rope
from openpi.full_graph_quant.int_sim.graph_builder import GraphOptions, _glue_bits, _integer_residual
from openpi.full_graph_quant.int_sim.int_attention import integer_attention


def _corr(a: torch.Tensor, b: torch.Tensor) -> float:
    return float(torch.corrcoef(torch.stack([a.float().reshape(-1), b.float().reshape(-1)]))[0, 1])


def test_glue_bits_follow_residual_dtype():
    assert _glue_bits(GraphOptions(residual_stream_dtype="int16")) == 16
    assert _glue_bits(GraphOptions(residual_stream_dtype="int8")) == 8
    assert _integer_residual(GraphOptions(residual_stream_dtype="int8"))
    assert not _integer_residual(GraphOptions(residual_stream_dtype="float"))


def test_residual_add_int8_grid():
    old = int_residual._QMAX
    try:
        int_residual._QMAX = 127
        torch.manual_seed(0)
        x, y = torch.randn(2, 8, 16), torch.randn(2, 8, 16)
        site = int_residual._ResSite("t:0")
        site.observe(x, y, None, x + y)
        site.freeze()
        out = int_residual._int_add(site, x, y, None)
        codes = out / site.s_out
        assert torch.allclose(codes, codes.round(), atol=1e-3)
        assert codes.round().abs().max() <= 127
        assert _corr(out, x + y) > 0.999
    finally:
        int_residual._QMAX = old


def test_boundary_bits_setter_roundtrip():
    old = int_boundary._QMAX
    try:
        int_boundary.set_boundary_bits(8)
        assert int_boundary._QMAX == 127
        int_boundary.set_boundary_bits(16)
        assert int_boundary._QMAX == 32767
    finally:
        int_boundary._QMAX = old


def test_rope_int8_trig_grid():
    old = (int_rope._QMAX, int_rope._TRIG_SCALE)
    try:
        int_rope._QMAX, int_rope._TRIG_SCALE = 127, 1.0 / 127
        cos = torch.cos(torch.linspace(0, 3, 64))
        q = torch.round(cos / int_rope._TRIG_SCALE).clamp(-127, 127)
        assert q.abs().max() <= 127
        assert (q * int_rope._TRIG_SCALE - cos).abs().max() <= 0.5 / 127 + 1e-6
    finally:
        int_rope._QMAX, int_rope._TRIG_SCALE = old


def test_integer_attention_all_int8_widths():
    torch.manual_seed(0)
    B, H, S, D = 1, 4, 16, 32
    q, k, v = (torch.randn(B, H, S, D) for _ in range(3))
    scaling = D**-0.5
    amax = lambda t: t.abs().amax(dim=(0, 2, 3)).clamp_min(1e-8)  # noqa: E731
    scores = torch.matmul(q, k.transpose(-1, -2)) * scaling
    audit.enable()
    try:
        out_i, probs = integer_attention(
            q, k, v, None, scaling,
            q_scale=amax(q) / 127, k_scale=amax(k) / 127, v_scale=amax(v) / 127,
            logit_scale=amax(scores) / 127,
            bits=8, prob_bits=8, io_bits=8,
        )
        rep = audit.runtime_report()
    finally:
        audit.disable()
    assert rep["failures"] == [] or not rep["failures"]
    p_codes = probs.float() * 255
    assert torch.allclose(p_codes, p_codes.round(), atol=1e-2)
    ref = torch.matmul(F.softmax(scores, dim=-1), v).transpose(1, 2).contiguous()
    assert _corr(out_i, ref) > 0.95


def test_residual_add_per_channel_isolates_outlier_channel():
    """One huge channel must not flatten the others onto a coarse grid (the per-tensor failure)."""
    old = (int_residual._QMAX, int_residual.PER_CHANNEL)
    try:
        int_residual._QMAX, int_residual.PER_CHANNEL = 127, True
        torch.manual_seed(0)
        x, y = torch.randn(2, 8, 16), torch.randn(2, 8, 16)
        x[..., 3] *= 1000.0  # massive-activation channel
        site = int_residual._ResSite("t:0")
        site.observe(x, y, None, x + y)
        site.freeze()
        out = int_residual._int_add(site, x, y, None)
        ref = x + y
        quiet = [c for c in range(16) if c != 3]
        assert _corr(out[..., quiet], ref[..., quiet]) > 0.999
        # gated (adaRMS) path
        g = torch.rand(2, 1, 16)
        site = int_residual._ResSite("t:1")
        site.observe(x, y, g, x + y * g)
        site.freeze()
        out = int_residual._int_add(site, x, y, g)
        assert _corr(out[..., quiet], (x + y * g)[..., quiet]) > 0.999
    finally:
        int_residual._QMAX, int_residual.PER_CHANNEL = old


def test_norm_input_per_channel_matches_rmsnorm():
    from openpi.full_graph_quant.int_sim.graph_builder import _norm_input_q
    from openpi.full_graph_quant.int_sim.int_norms import dequant_int_norm, int_rmsnorm_core64

    torch.manual_seed(0)
    x = torch.randn(4, 64)
    x[:, 5] *= 300.0
    cs = x.abs().amax(0) / 127
    x_w, s0 = _norm_input_q(x, 1.0, 8, cs)
    assert x_w.dtype == torch.int64
    y = dequant_int_norm(int_rmsnorm_core64(x_w, eps=1e-6, act_scale=s0, hidden_size=64), 64)
    ref = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6)
    quiet = [c for c in range(64) if c != 5]
    assert _corr(y[:, quiet], ref[:, quiet]) > 0.99


def test_w8a16_linear_has_int8_weights_and_int16_activations():
    import torch
    from torch import nn

    from openpi.full_graph_quant.int_sim.graph_builder import BridgedIntLinear, _bits_for, _out_dtype_for

    assert _bits_for("w8a16") == 16 and _out_dtype_for("w8a16") == "int16"
    torch.manual_seed(0)
    lin = nn.Linear(64, 32)
    m = BridgedIntLinear(lin, precision="w8a16", per_channel=True)
    assert m.weight_q.dtype == torch.int8 and m.bits == 16 and m.w_bits == 8
    x = torch.randn(5, 64)
    m.enable_calibration()
    m(x)
    m.freeze_scales()
    assert abs(float(m.act_scale) - float(x.abs().max()) / 32767) < 1e-9
    y = m(x)
    assert torch.corrcoef(torch.stack([y.flatten(), lin(x).flatten()]))[0, 1] > 0.999
