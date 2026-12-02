"""Unit tests for strict boundary integerization: embed sqrt(dim) fold + adaRMS table."""

from __future__ import annotations

import math

import torch
import torch.nn as nn

from openpi.full_graph_quant.int_sim import int_boundary
from openpi.full_graph_quant.int_sim.graph_builder import BridgedIntEmbedding


def _corr(a, b):
    aa, bb = a.float().reshape(-1), b.float().reshape(-1)
    return float(torch.corrcoef(torch.stack([aa, bb]))[0, 1])


def test_embed_scale_folds_sqrt_dim():
    torch.manual_seed(0)
    dim = 64
    emb = nn.Embedding(100, dim)
    ids = torch.randint(0, 100, (2, 7))

    plain = BridgedIntEmbedding(emb, precision="w16a16", name="e")
    folded = BridgedIntEmbedding(emb, precision="w16a16", name="e", embed_scale=math.sqrt(dim))

    ref = plain(ids) * math.sqrt(dim)  # old path: embed then external * sqrt(dim)
    got = folded(ids)  # new path: sqrt(dim) folded into dequant
    assert torch.allclose(ref, got, rtol=1e-5, atol=1e-6)
    # Output lands exactly on the folded grid (single integer dequant).
    s_eff = float(folded._eff_scale)
    g = got.float() / s_eff
    assert float((g - torch.round(g)).abs().max()) < 1e-2


def _reset_timecond():
    int_boundary._CAPTURING = False
    int_boundary._ENABLED = False
    int_boundary._CAPTURE.clear()
    int_boundary._TABLE.clear()


def test_adarms_table_capture_freeze_lookup():
    _reset_timecond()
    torch.manual_seed(1)
    # Simulate 8 distinct per-step conditioning vectors.
    conds = {round(1.0 - i / 8, 4): torch.randn(16) * 3 for i in range(8)}

    int_boundary.enable_timecond_capture()
    for k, v in conds.items():
        int_boundary._CAPTURE[k] = v  # emulate embed_suffix capture
    int_boundary.freeze_timecond()

    assert int_boundary._ENABLED
    assert int_boundary.table_summary()["n_steps"] == 8
    # Table lookup dequant matches the captured float within int16 resolution.
    for k, v in conds.items():
        vec_i16 = int_boundary._TABLE[k]
        deq = vec_i16.float() * int_boundary._SCALE
        assert _corr(deq, v) > 0.9999
        assert vec_i16.dtype == torch.int16
        assert int(vec_i16.abs().max()) <= 32767


def test_adarms_table_disabled_without_capture():
    _reset_timecond()
    int_boundary.freeze_timecond()  # nothing captured
    assert not int_boundary._ENABLED
