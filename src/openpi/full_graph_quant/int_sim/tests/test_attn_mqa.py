"""Gemma attention is multi-query (8 query heads, 1 KV head): K/V get one scale, Q eight.

The dual-stream patch measures K/V before repeat_kv, so their scales have shape (num_kv_heads,)
and broadcast over the repeated query heads. This must be numerically identical to the old
form (eight identical copies measured after the repeat).
"""

from __future__ import annotations

import types

import pytest
import torch

from openpi.full_graph_quant.int_sim import int_attention as ia

B, H, S, D = 1, 8, 24, 16
_GLOBALS = ("_USE_INTEGER_ATTN", "_ATTN_CALIBRATING", "_Q_AMAX", "_K_AMAX", "_V_AMAX", "_LOGIT_AMAX",
            "_Q_SCALE", "_K_SCALE", "_V_SCALE", "_LOGIT_SCALE")


@pytest.fixture(autouse=True)
def _restore():
    saved = {g: getattr(ia, g) for g in _GLOBALS}
    yield
    for g, v in saved.items():
        setattr(ia, g, v)


def _repeat_kv(x, n_rep):
    b, kv, s, d = x.shape
    return x[:, :, None].expand(b, kv, n_rep, s, d).reshape(b, kv * n_rep, s, d)


def test_mqa_scales_are_per_kv_head_and_match_duplicated_form():
    torch.manual_seed(0)
    q = torch.randn(B, H, S, D)
    k = torch.randn(B, 1, S, D) * 2  # one KV head
    v = torch.randn(B, 1, S, D) * 3
    module = types.SimpleNamespace(num_key_value_groups=H, training=False)
    scaling = D**-0.5

    ia._USE_INTEGER_ATTN = True
    ia.enable_attn_calibration()
    ia.integer_eager_attention_forward(module, q, k, v, None, scaling)
    ia.freeze_attn_scales(bits=16)

    assert ia._Q_SCALE.shape == (H,) and ia._LOGIT_SCALE.shape == (H,)
    assert ia._K_SCALE.shape == (1,) and ia._V_SCALE.shape == (1,)
    assert float(ia._K_SCALE) == pytest.approx(float(k.abs().max()) / 32767)

    out, _ = ia.integer_eager_attention_forward(module, q, k, v, None, scaling)

    # the same thing spelled the old way: eight identical K/V scales after the repeat
    ref, _ = ia.integer_attention(
        q, _repeat_kv(k, H), _repeat_kv(v, H), None, scaling,
        q_scale=ia._Q_SCALE, k_scale=ia._K_SCALE.expand(H), v_scale=ia._V_SCALE.expand(H),
        logit_scale=ia._LOGIT_SCALE, bits=16,
    )
    assert torch.equal(out, ref)


def test_per_query_head_helper():
    assert ia._per_query_head(torch.tensor([1.0]), 8).shape == (1,)
    assert ia._per_query_head(torch.arange(8.0), 8).shape == (8,)
    assert ia._per_query_head(torch.tensor([1.0, 2.0]), 8).tolist() == [1.0] * 4 + [2.0] * 4  # GQA layout
    with pytest.raises(ValueError):
        ia._per_query_head(torch.tensor([1.0, 2.0, 3.0]), 8)
