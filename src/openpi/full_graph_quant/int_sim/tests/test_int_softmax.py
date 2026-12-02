"""Integer softmax: hardware exp + integer divide, checked against float."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from openpi.full_graph_quant.int_sim import int_softmax as ism


def _logits(scale, seed=0, shape=(3, 4, 978)):
    torch.manual_seed(seed)
    return torch.round(torch.randn(*shape) * 3 / scale).clamp(-32767, 32767).to(torch.int16)


@pytest.mark.parametrize("scale", [2e-3, 1.4e-4, 0.05])
def test_exp_unit_is_correctly_rounded(scale):
    x_q = -torch.arange(0, 65535, 7, dtype=torch.int32)  # the full int32 max-subtract range
    w = ism.exp_q16(x_q, logit_scale=scale)
    ref = (torch.exp(x_q.double() * scale) * 65536).clamp(max=65535)
    assert w.dtype == torch.int64 and int(w.min()) >= 0 and int(w.max()) <= 65535
    assert float((w.double() - ref).abs().max()) <= 0.5
    assert int(ism.exp_q16(torch.zeros(1, dtype=torch.int32), logit_scale=scale)) == 65535


def test_exp_unit_broadcasts_per_head_scale():
    torch.manual_seed(0)
    x = -torch.randint(0, 40000, (2, 3, 5, 7), dtype=torch.int32)
    ls = torch.tensor([1e-3, 2e-3, 5e-4]).view(1, 3, 1, 1)
    w = ism.exp_q16(x, logit_scale=ls)
    for h in range(3):
        assert torch.equal(w[:, h], ism.exp_q16(x[:, h], logit_scale=float(ls[0, h, 0, 0])))


def test_normalize_is_one_rounded_integer_divide_per_element():
    w = torch.tensor([[65535, 30000, 1, 0, 12345], [7, 7, 7, 7, 7]], dtype=torch.int64)
    denom = w.sum(-1, keepdim=True)
    exact = w.double() * 65535 / denom.double()
    codes = ism._div_round(w * 65535, denom)  # noqa: SLF001
    assert torch.equal(codes, torch.floor(exact + 0.5).to(torch.int64))  # round half up
    probs = ism.int_normalize(w, denom, prob_bits=16)
    assert probs.dtype == torch.int32 and torch.equal(probs.to(torch.int64), codes)  # nothing else touches the row
    # a zero denominator (fully blocked row) divides to exactly zero, no NaN, no clamp-to-1
    assert torch.all(ism._div_round(torch.tensor([5, 0]), torch.tensor([0, 0])) == 0)  # noqa: SLF001


@pytest.mark.parametrize("scale,prob_bits", [(2e-3, 16), (1.4e-4, 16), (0.01, 8)])
def test_int_softmax_matches_float_softmax(scale, prob_bits):
    logits = _logits(scale)
    probs = ism.int_softmax(logits, logit_scale=scale, prob_bits=prob_bits)
    qmax = (1 << prob_bits) - 1
    assert probs.dtype == torch.int32 and int(probs.min()) >= 0 and int(probs.max()) <= qmax
    # each code is rounded on its own: a row sums to qmax within S_k / 2 codes either way
    n_keys = logits.shape[-1]
    assert torch.all((probs.sum(dim=-1) - qmax).abs() <= n_keys // 2 + 1)
    # exactly the exp unit's weights divided on the grid (the only rounding is the divide)
    w = ism.exp_q16(logits.to(torch.int32) - logits.amax(-1, keepdim=True).to(torch.int32), logit_scale=scale)
    unit = w.double() / w.sum(-1, keepdim=True).double()
    assert float((probs.double() / qmax - unit).abs().max()) <= 0.5 / qmax + 1e-12
    # and that tracks float softmax to one grid code plus the 2**-16 weight grid
    ref = F.softmax(logits.double() * scale, dim=-1)
    assert float((probs.double() / qmax - ref).abs().max()) < 1.0 / qmax + 1e-3 * float(ref.max())
    corr = float(torch.corrcoef(torch.stack([probs.double().flatten(), ref.flatten()]))[0, 1])
    assert corr > (0.9999 if prob_bits == 16 else 0.999)


def test_keys_far_below_the_row_max_do_not_saturate():
    """At scale 1.4e-4 the int16 logit codes span only +-4.6 real units. The max-subtracted
    difference is kept as int32, so a key a full range below the max gets exp(-9.2) ~ 7 codes.
    Clamping the difference to int16 would have given it exp(-4.6) ~ 660 codes."""
    logits = torch.tensor([[[32767, -32767, -32767]]], dtype=torch.int16)
    probs = ism.int_softmax(logits, logit_scale=1.4e-4, prob_bits=16)
    assert int(probs[..., 1:].max()) <= 8 and int(probs[..., 0]) >= 65535 - 16


def test_blocked_keys_get_exactly_zero():
    logits = torch.zeros(1, 1, 8, dtype=torch.int16)
    blocked = torch.zeros(1, 1, 8, dtype=torch.bool)
    blocked[..., :3] = True
    probs = ism.int_softmax(logits, logit_scale=1e-3, blocked=blocked, prob_bits=16)
    assert torch.all(probs[..., :3] == 0)
    assert torch.all(probs[..., 3:] == 13107)  # 5 equal keys: round(65535 / 5)


def test_fully_blocked_row_is_all_zero():
    logits = torch.full((1, 1, 8), -32767, dtype=torch.int16)
    probs = ism.int_softmax(logits, logit_scale=1e-3, blocked=torch.ones(1, 1, 8, dtype=torch.bool))
    assert torch.all(probs == 0)


def test_per_head_scales_match_per_head_calls():
    torch.manual_seed(1)
    logits = torch.randint(-20000, 0, (1, 2, 64), dtype=torch.int16)
    ls = torch.tensor([1e-3, 2e-3], dtype=torch.float64).view(1, 2, 1)
    p = ism.int_softmax(logits, logit_scale=ls)
    for h in range(2):
        assert torch.equal(p[:, h], ism.int_softmax(logits[:, h], logit_scale=float(ls[0, h, 0])))
