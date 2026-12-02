"""Known-answer + determinism tests for int_sim requant / int_linear (M0 gate)."""

from __future__ import annotations

import torch

from openpi.full_graph_quant.int_sim.int_linear import IntLinear, int_linear, int_matmul
from openpi.full_graph_quant.int_sim.requant import (
    requantize,
    requantize_bucketed,
    requantize_per_channel,
)


def test_requantize_per_tensor_hand_computed_rne():
    # acc=5, m=3, shift=2 → 15/4 = 3.75 → RNE → 4 (tie? 3.75 not a tie)
    # 15 >> 2 = 3 rem 3; half=2; rem>half → bump → 4
    out = requantize(torch.tensor([5], dtype=torch.int32), 3, 2, out_dtype="int8", rounding="rne")
    assert out.dtype == torch.int8
    assert out.tolist() == [4]

    # Exact half toward even: ax=6, shift=2 → 6/4=1.5, q=1 (odd) → bump → 2
    # prod = 6 * 1 = 6, shift=2
    out = requantize(torch.tensor([6], dtype=torch.int32), 1, 2, out_dtype="int8", rounding="rne")
    assert out.tolist() == [2]

    # Exact half toward even: ax=4, shift=2 → 4/4=1.0 exact? rem=0 after? 
    # 4>>2=1 rem=0 → no bump → 1. For half: need rem==half.
    # ax=2, shift=2 → 2/4=0.5, q=0 (even) → no bump → 0
    out = requantize(torch.tensor([2], dtype=torch.int32), 1, 2, out_dtype="int8", rounding="rne")
    assert out.tolist() == [0]

    # ax=6, shift=2 → 1.5, q=1 odd → 2 (already above)
    # Negative: -6 / 4 = -1.5 → RNE to -2 (odd magnitude path via abs)
    out = requantize(torch.tensor([-6], dtype=torch.int32), 1, 2, out_dtype="int8", rounding="rne")
    assert out.tolist() == [-2]


def test_requantize_half_up():
    # 2/4=0.5 → half_up away from 0 → 1
    out = requantize(torch.tensor([2], dtype=torch.int32), 1, 2, out_dtype="int8", rounding="half_up")
    assert out.tolist() == [1]
    out = requantize(torch.tensor([-2], dtype=torch.int32), 1, 2, out_dtype="int8", rounding="half_up")
    assert out.tolist() == [-1]


def test_requantize_saturation():
    # Large product saturates to 127
    out = requantize(torch.tensor([1000], dtype=torch.int32), 100, 0, out_dtype="int8", saturate=True)
    assert out.tolist() == [127]
    out = requantize(torch.tensor([-1000], dtype=torch.int32), 100, 0, out_dtype="int8", saturate=True)
    assert out.tolist() == [-127]


def test_requantize_per_channel_hand_computed():
    # acc shape (2, 3); per-channel m=[1,2,3], shift=1
    # row0: [4,4,4] → prod [4,8,12] → /2 → [2,4,6]
    # row1: [1,1,1] → prod [1,2,3] → /2 → RNE: 0.5→0 (even), 1, 1.5→2 (q=1 odd)
    #   1/2=0.5 → q=0 rem=1 half=1 → rem==half, q even → 0
    #   2/2=1 exact → 1
    #   3/2=1.5 → q=1 rem=1 half=1 → odd bump → 2
    acc = torch.tensor([[4, 4, 4], [1, 1, 1]], dtype=torch.int32)
    m = torch.tensor([1, 2, 3], dtype=torch.int32)
    out = requantize_per_channel(acc, m, shifts=1, out_dtype="int8", rounding="rne")
    assert out.tolist() == [[2, 4, 6], [0, 1, 2]]


def test_requantize_bucketed():
    acc = torch.tensor([[10, 10]], dtype=torch.int32)
    # bucket 0: m=1,s=1 → 10/2=5; bucket 1: m=2,s=2 → 20/4=5
    mtab = torch.tensor([[1, 1], [2, 2]], dtype=torch.int32)
    stab = torch.tensor([[1, 1], [2, 2]], dtype=torch.int32)
    assert requantize_bucketed(acc, mtab, stab, 0).tolist() == [[5, 5]]
    assert requantize_bucketed(acc, mtab, stab, 1).tolist() == [[5, 5]]


def test_int_matmul_hand_computed():
    # A = [[1,2],[3,4]]  W^T path: B = [[1,0],[0,1]] → A@B = A
    a = torch.tensor([[1, 2], [3, 4]], dtype=torch.int8)
    b = torch.tensor([[1, 0], [0, 1]], dtype=torch.int8)
    out = int_matmul(a, b)
    assert out.dtype == torch.int32
    assert out.tolist() == [[1, 2], [3, 4]]

    # Hand: [[1,2],[3,4]] @ [[5,6],[7,8]] =
    # [1*5+2*7, 1*6+2*8] = [19, 22]
    # [3*5+4*7, 3*6+4*8] = [43, 50]
    b2 = torch.tensor([[5, 6], [7, 8]], dtype=torch.int8)
    out = int_matmul(a, b2)
    assert out.tolist() == [[19, 22], [43, 50]]


def test_int_linear_bit_exact_reference():
    """Single linear: hand-computed end-to-end int8 GEMM + requant."""
    # x: (1,2) = [2, -1]
    # W: (2,2) rows are out channels: [[3, 1], [0, -2]]
    # x @ W^T = [2*3 + (-1)*1, 2*0 + (-1)*(-2)] = [5, 2]
    # bias_acc = [1, -1] → acc = [6, 1]
    # m=1, shift=1 → [3, 0]  (1/2=0.5 → RNE even → 0)
    x = torch.tensor([[2, -1]], dtype=torch.int8)
    w = torch.tensor([[3, 1], [0, -2]], dtype=torch.int8)
    bias = torch.tensor([1, -1], dtype=torch.int32)
    y = int_linear(x, w, bias_acc=bias, multiplier=1, shift=1, out_dtype="int8", rounding="rne")
    assert y.dtype == torch.int8
    assert y.tolist() == [[3, 0]]


def test_int_linear_per_channel_and_module():
    x = torch.tensor([[2, 2]], dtype=torch.int8)
    w = torch.tensor([[1, 0], [0, 1]], dtype=torch.int8)  # identity → acc=[2,2]
    # m=[1,3], shift=1 → [1, 3]  (2/2=1; 6/2=3)
    y = int_linear(
        x,
        w,
        multiplier=torch.tensor([1, 3]),
        shift=1,
        per_channel=True,
        out_dtype="int8",
    )
    assert y.tolist() == [[1, 3]]

    mod = IntLinear(
        w,
        multiplier=torch.tensor([1, 3]),
        shift=1,
        per_channel=True,
        out_dtype="int8",
    )
    assert mod(x).tolist() == [[1, 3]]


def test_int_linear_bucketed():
    x = torch.tensor([[4]], dtype=torch.int8)
    w = torch.tensor([[1]], dtype=torch.int8)  # acc=4
    mtab = torch.tensor([[1], [2]], dtype=torch.int32)  # buckets
    stab = torch.tensor([[1], [2]], dtype=torch.int32)
    mod = IntLinear(w, multiplier_table=mtab, shift_table=stab, out_dtype="int8")
    mod.set_bucket(0)  # 4*1/2 = 2
    assert mod(x).tolist() == [[2]]
    mod.set_bucket(1)  # 4*2/4 = 2
    assert mod(x).tolist() == [[2]]


def test_int16_path_and_determinism():
    x = torch.tensor([[10, -3, 2]], dtype=torch.int16)
    w = torch.tensor([[1, 2, 3], [-1, 0, 4]], dtype=torch.int16)
    # acc0 = 10+(-6)+6 = 10; acc1 = -10 + 0 + 8 = -2
    # m=1,s=0 → [10, -2]
    y1 = int_linear(x, w, multiplier=1, shift=0, out_dtype="int16", accum_dtype=torch.int64)
    y2 = int_linear(x, w, multiplier=1, shift=0, out_dtype="int16", accum_dtype=torch.int64)
    assert y1.dtype == torch.int16
    assert y1.tolist() == [[10, -2]]
    assert torch.equal(y1, y2)


def test_determinism_repeated_runs():
    torch.manual_seed(0)
    x = torch.randint(-20, 20, (8, 16), dtype=torch.int8)
    w = torch.randint(-10, 10, (7, 16), dtype=torch.int8)
    outs = [int_linear(x, w, multiplier=5, shift=3, out_dtype="int8") for _ in range(5)]
    for o in outs[1:]:
        assert torch.equal(outs[0], o)
