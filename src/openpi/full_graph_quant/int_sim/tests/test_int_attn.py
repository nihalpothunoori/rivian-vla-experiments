"""Unit tests for M4 integer softmax + attention."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from openpi.full_graph_quant.int_sim.int_attention import integer_attention
from openpi.full_graph_quant.int_sim.int_softmax import int_softmax


def _corr(a: torch.Tensor, b: torch.Tensor) -> float:
    aa = a.float().reshape(-1)
    bb = b.float().reshape(-1)
    return float(torch.corrcoef(torch.stack([aa, bb]))[0, 1])


def test_int_softmax_sums_near_qmax():
    logits = torch.randint(-1000, 1000, (2, 4, 16), dtype=torch.int16)
    probs = int_softmax(logits, logit_scale=0.01, prob_bits=8)
    s = probs.sum(dim=-1).float()
    assert torch.all((s - 255).abs() <= 16 // 2 + 1)  # per-element rounding over 16 keys


def test_int_softmax_matches_torch():
    logits = torch.randn(2, 8, 32)
    scale = 0.05
    q = torch.round(logits / scale).clamp(-32767, 32767).to(torch.int16)
    probs_u = int_softmax(q, logit_scale=scale, prob_bits=16)
    ref = F.softmax(q.float() * scale, dim=-1)
    assert _corr(probs_u.float() / 65535.0, ref) > 0.9999


def test_integer_attention_corr_vs_float():
    torch.manual_seed(0)
    B, H, S, D = 1, 4, 16, 32
    q = torch.randn(B, H, S, D)
    k = torch.randn(B, H, S, D)
    v = torch.randn(B, H, S, D)
    scaling = D**-0.5
    q_scale = q.abs().amax(dim=(0, 2, 3)).clamp_min(1e-8) / 32767
    k_scale = k.abs().amax(dim=(0, 2, 3)).clamp_min(1e-8) / 32767
    v_scale = v.abs().amax(dim=(0, 2, 3)).clamp_min(1e-8) / 32767
    scores = torch.matmul(q, k.transpose(-1, -2)) * scaling
    logit_scale = scores.abs().amax(dim=(0, 2, 3)).clamp_min(1e-8) / 32767

    out_i, _ = integer_attention(
        q,
        k,
        v,
        None,
        scaling,
        q_scale=q_scale,
        k_scale=k_scale,
        v_scale=v_scale,
        logit_scale=logit_scale,
        bits=16,
    )
    ref_w = F.softmax(scores, dim=-1)
    ref = torch.matmul(ref_w, v).transpose(1, 2).contiguous()
    assert _corr(out_i, ref) >= 0.99


def test_integer_attention_small_heads_reasonable():
    torch.manual_seed(1)
    B, H, S, D = 1, 4, 12, 16
    q = torch.randn(B, H, S, D)
    k = torch.randn(B, H, S, D)
    v = torch.randn(B, H, S, D)
    scaling = D**-0.5
    q_scale = q.abs().amax(dim=(0, 2, 3)).clamp_min(1e-8) / 32767
    k_scale = k.abs().amax(dim=(0, 2, 3)).clamp_min(1e-8) / 32767
    v_scale = v.abs().amax(dim=(0, 2, 3)).clamp_min(1e-8) / 32767
    scores = torch.matmul(q, k.transpose(-1, -2)) * scaling
    logit_scale = scores.abs().amax(dim=(0, 2, 3)).clamp_min(1e-8) / 32767
    out_i, _ = integer_attention(
        q, k, v, None, scaling,
        q_scale=q_scale, k_scale=k_scale, v_scale=v_scale, logit_scale=logit_scale,
        bits=16,
    )
    ref = torch.matmul(F.softmax(scores, dim=-1), v).transpose(1, 2).contiguous()
    assert _corr(out_i, ref) >= 0.97
