"""Unit tests for strict-glue kernels: integer RoPE and int16 residual stream."""

from __future__ import annotations

import pytest
import torch

from openpi.full_graph_quant.int_sim import int_residual, int_rope


def _corr(a: torch.Tensor, b: torch.Tensor) -> float:
    aa = a.float().reshape(-1)
    bb = b.float().reshape(-1)
    return float(torch.corrcoef(torch.stack([aa, bb]))[0, 1])


def _fake_rope_inputs(B=2, H=4, S=6, D=8):
    torch.manual_seed(0)
    q = torch.randn(B, H, S, D) * 20.0
    k = torch.randn(B, H, S, D) * 15.0
    pos = torch.arange(S).float()
    inv = 1.0 / (10000 ** (torch.arange(0, D // 2).float() / (D // 2)))
    freqs = torch.outer(pos, inv)
    emb = torch.cat((freqs, freqs), dim=-1)
    cos = emb.cos().unsqueeze(0).expand(B, S, D).contiguous()
    sin = emb.sin().unsqueeze(0).expand(B, S, D).contiguous()
    return q, k, cos, sin


def test_integer_rope_matches_float():
    q, k, cos, sin = _fake_rope_inputs()
    int_rope._USE_INTEGER_ROPE = False
    int_rope.enable_rope_calibration()
    q_ref, k_ref = int_rope.integer_apply_rotary_pos_emb(q, k, cos, sin)
    int_rope.freeze_rope_scales()

    int_rope._USE_INTEGER_ROPE = True
    try:
        q_i, k_i = int_rope.integer_apply_rotary_pos_emb(q, k, cos, sin)
    finally:
        int_rope._USE_INTEGER_ROPE = False

    assert _corr(q_i, q_ref) > 0.9999
    assert _corr(k_i, k_ref) > 0.9999
    # Rotation is norm-preserving; integer path must stay close.
    assert torch.allclose(q_i.norm(), q_ref.norm(), rtol=1e-3)


def test_integer_rope_output_on_grid():
    q, k, cos, sin = _fake_rope_inputs()
    int_rope._USE_INTEGER_ROPE = False
    int_rope.enable_rope_calibration()
    int_rope.integer_apply_rotary_pos_emb(q, k, cos, sin)
    int_rope.freeze_rope_scales()
    int_rope._USE_INTEGER_ROPE = True
    try:
        q_i, _ = int_rope.integer_apply_rotary_pos_emb(q, k, cos, sin)
    finally:
        int_rope._USE_INTEGER_ROPE = False
    s_out = int_rope._SCALE["q_out"].view(1, -1, 1, 1)
    g = q_i.float() / s_out
    assert float((g - torch.round(g)).abs().max()) < 1e-2  # fp32 roundtrip bound ~qmax*2^-23
    assert float(torch.round(g).abs().max()) <= 32767


def _reset_residual():
    int_residual._SITES.clear()
    int_residual._COUNTERS.clear()
    int_residual._USE_INTEGER_RES = False
    int_residual._CALIBRATING = False


def test_residual_add_plain_and_gated():
    _reset_residual()
    torch.manual_seed(1)
    x = torch.randn(2, 5, 16) * 8
    y = torch.randn(2, 5, 16) * 3
    gate = torch.rand(2, 5, 16)

    int_residual.enable_residual_calibration()
    int_residual._COUNTERS.clear()
    ref_plain = int_residual._residual_add("test", x, y, None)
    ref_gated = int_residual._residual_add("test", x, y, gate)
    int_residual.freeze_residual_scales()

    int_residual._USE_INTEGER_RES = True
    int_residual._COUNTERS.clear()
    out_plain = int_residual._residual_add("test", x, y, None)
    out_gated = int_residual._residual_add("test", x, y, gate)
    int_residual._USE_INTEGER_RES = False

    assert torch.equal(ref_plain, x + y)
    assert _corr(out_plain, ref_plain) > 0.9999
    assert _corr(out_gated, ref_gated) > 0.999
    # Output on the site's int16 grid.
    site = int_residual._SITES["test:0"]
    g = out_plain.float() / site.s_out
    assert float((g - torch.round(g)).abs().max()) < 1e-2


def test_residual_site_keys_deterministic():
    _reset_residual()
    int_residual.enable_residual_calibration()
    x = torch.randn(1, 3, 4)
    for _ in range(2):  # two "forwards"
        int_residual._COUNTERS.clear()
        int_residual._residual_add("prefix", x, x, None)
        int_residual._residual_add("prefix", x, x, None)
    int_residual.freeze_residual_scales()
    assert set(int_residual._SITES) == {"prefix:0", "prefix:1"}
    assert all(s.frozen for s in int_residual._SITES.values())


def test_unseen_site_raises_instead_of_float_fallback():
    # An uncalibrated site at inference must fail loudly, never silently run the bf16 add
    # (that would rescale one residual site without anyone noticing).
    _reset_residual()
    int_residual._USE_INTEGER_RES = True
    x = torch.randn(1, 3, 4)
    try:
        with pytest.raises(RuntimeError, match="no calibrated site for key 'never_calibrated:0'"):
            int_residual._residual_add("never_calibrated", x, x, None)
    finally:
        int_residual._USE_INTEGER_RES = False
