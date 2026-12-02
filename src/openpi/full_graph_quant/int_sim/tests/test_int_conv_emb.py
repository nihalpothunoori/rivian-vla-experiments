"""Known-answer tests for IntConv2d / IntEmbedding (M2)."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from openpi.full_graph_quant.int_sim.int_conv import int_conv2d
from openpi.full_graph_quant.int_sim.int_embedding import int_embedding
from openpi.full_graph_quant.int_sim.graph_builder import (
    GraphOptions,
    apply_int_sim_graph,
    enable_calibration,
    freeze_scales,
)
from torch import nn


def test_int_conv2d_hand_computed():
    # 1x1 conv, 1x1 spatial: y = x * w  (single multiply)
    # x=[[2]], w=[[3]] → acc=6; m=1,s=1 → 3
    x = torch.tensor([[[[2]]]], dtype=torch.int16)  # NCHW
    w = torch.tensor([[[[3]]]], dtype=torch.int16)  # OIHW
    y = int_conv2d(x, w, multiplier=1, shift=1, out_dtype="int16")
    assert y.dtype == torch.int16
    assert y.tolist() == [[[[3]]]]

    # 2x2 kernel, one output: sum of elementwise products
    # x = [[1,2],[3,4]], w = [[1,0],[0,1]] → 1*1+2*0+3*0+4*1 = 5
    x = torch.tensor([[[[1, 2], [3, 4]]]], dtype=torch.int16)
    w = torch.tensor([[[[1, 0], [0, 1]]]], dtype=torch.int16)
    y = int_conv2d(x, w, multiplier=1, shift=0, out_dtype="int16")
    assert y.shape == (1, 1, 1, 1)
    assert y.item() == 5


def test_int_conv2d_matches_float_im2col_on_integers():
    torch.manual_seed(0)
    x = torch.randint(-5, 6, (2, 3, 8, 8), dtype=torch.int16)
    w = torch.randint(-3, 4, (4, 3, 3, 3), dtype=torch.int16)
    y_int = int_conv2d(x, w, stride=1, padding=1, multiplier=1, shift=0, out_dtype="int16")
    y_ref = F.conv2d(x.float(), w.float(), stride=1, padding=1).round().to(torch.int64)
    assert torch.equal(y_int.to(torch.int64), y_ref)


def test_int_embedding_exact_gather():
    table = torch.tensor([[1, 2], [3, 4], [5, 6]], dtype=torch.int16)
    ids = torch.tensor([[0, 2], [1, 0]])
    y = int_embedding(ids, table, multiplier=1, shift=0, out_dtype="int16")
    assert y.tolist() == [[[1, 2], [5, 6]], [[3, 4], [1, 2]]]


def test_int_embedding_requant():
    table = torch.tensor([[4, 8]], dtype=torch.int16)
    ids = torch.tensor([0])
    # m=1,s=2 → 4/4=1, 8/4=2
    y = int_embedding(ids, table, multiplier=1, shift=2, out_dtype="int16")
    assert y.tolist() == [[1, 2]]


def test_bridged_int_linear_and_graph_builder():
    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(4, 3, bias=True), nn.ReLU(), nn.Linear(3, 2, bias=False))
    # copy float ref
    x = torch.randn(2, 4)
    with torch.no_grad():
        y_fp = model(x).clone()

    report = apply_int_sim_graph(model, GraphOptions(default_precision="w16a16"))
    assert report["linears"] == 2
    enable_calibration(model)
    with torch.no_grad():
        _ = model(x)
    freeze_scales(model)
    with torch.no_grad():
        y_q = model(x)
    # W16 should be very close
    corr = torch.corrcoef(torch.stack([y_fp.reshape(-1), y_q.reshape(-1)]))[0, 1].item()
    assert corr > 0.999, corr


def test_determinism_int_conv():
    x = torch.randint(-10, 10, (1, 2, 5, 5), dtype=torch.int16)
    w = torch.randint(-5, 5, (3, 2, 2, 2), dtype=torch.int16)
    ys = [int_conv2d(x, w, padding=0, multiplier=1, shift=0) for _ in range(3)]
    for y in ys[1:]:
        assert torch.equal(ys[0], y)
