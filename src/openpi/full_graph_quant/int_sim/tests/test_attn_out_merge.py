"""Attention head merge on one int16 grid (GraphOptions.attn_out_single_grid)."""

from __future__ import annotations

import pytest
import torch
from torch import nn

from openpi.full_graph_quant.int_sim import audit, int_attention as ia, int_residual
from openpi.full_graph_quant.int_sim.graph_builder import GraphOptions, quantize_activation

B, H, S, D = 1, 4, 24, 16
QMAX = 32767


@pytest.fixture(autouse=True)
def _clean():
    saved = (ia.OUT_SINGLE_GRID, dict(ia._OUT_PROJ), int_residual._SEQ_LENS)
    ia.OUT_SINGLE_GRID = False
    ia._OUT_PROJ.clear()
    audit.disable()
    yield
    ia.OUT_SINGLE_GRID, proj, int_residual._SEQ_LENS = saved
    ia._OUT_PROJ.clear()
    ia._OUT_PROJ.update(proj)
    audit.disable()


def _setup(seed=0):
    torch.manual_seed(seed)
    q, k, v = (torch.randn(B, H, S, D) for _ in range(3))
    v = v * torch.tensor([1.0, 1.5, 0.7, 2.0]).view(1, H, 1, 1)  # heads on visibly different grids
    amax = lambda t: t.abs().amax(dim=(0, 2, 3)).clamp_min(1e-8)  # noqa: E731
    kw = dict(q_scale=amax(q) / QMAX, k_scale=amax(k) / QMAX, v_scale=amax(v) / QMAX, bits=16)
    kw["logit_scale"] = (amax(q) * amax(k) * D**-0.5) / QMAX
    return q, k, v, D**-0.5, kw


def test_default_off():
    assert GraphOptions().attn_out_single_grid is False
    assert ia.OUT_SINGLE_GRID is False


def test_merged_output_is_one_int16_tensor_on_out_scale():
    q, k, v, scaling, kw = _setup()
    ref, _ = ia.integer_attention(q, k, v, None, scaling, **kw)  # per-head grids, float carrier
    s_out = float(ref.abs().max()) / QMAX  # what o_proj's calibration would have frozen

    audit.enable()
    out, _ = ia.integer_attention(q, k, v, None, scaling, **kw, out_scale=s_out)
    audit.disable()

    assert out.shape == ref.shape == (B, S, H, D)
    g = out / s_out
    assert float((g - torch.round(g)).abs().max()) < 1e-2  # every head on the one grid
    assert float((out - ref).abs().max()) <= 0.5 * s_out + 1e-6  # a requant of the same values
    # the consumer's input quantisation is now the identity on the merged tensor
    merged = out.reshape(B, S, H * D)
    assert torch.equal(quantize_activation(merged, s_out, 16).float() * s_out, merged)
    rec = audit.runtime_report()["sites"]["attn/out_merged_int16"]
    assert rec["kind"] == "int" and rec["dtypes"] == ["int16"] and "overflow" not in rec


def test_per_row_out_scale_for_two_streams():
    q, k, v, scaling, kw = _setup(seed=1)
    ref, _ = ia.integer_attention(q, k, v, None, scaling, **kw)
    n_vlm = 16
    s_vlm = float(ref[:, :n_vlm].abs().max()) / QMAX
    s_exp = float(ref[:, n_vlm:].abs().max()) / QMAX * 0.5  # expert o_proj calibrated tighter
    rows = torch.tensor([s_vlm] * n_vlm + [s_exp] * (S - n_vlm))
    out, _ = ia.integer_attention(q, k, v, None, scaling, **kw, out_scale=rows)
    for sl, s in ((slice(0, n_vlm), s_vlm), (slice(n_vlm, S), s_exp)):
        g = out[:, sl] / s
        assert float((g - torch.round(g)).abs().max()) < 1e-2
    assert float((out[:, :n_vlm] - ref[:, :n_vlm]).abs().max()) <= 0.5 * s_vlm + 1e-6


class _Attn(nn.Module):
    def __init__(self, s):
        super().__init__()
        self.o_proj = nn.Module()
        self.o_proj.act_scale = torch.tensor(s)


class _FakeModel(nn.Module):
    """Two 1-layer Gemma stacks with the attribute paths register_out_projections walks."""

    def __init__(self, vlm, exp):
        super().__init__()
        self.paligemma_with_expert = nn.Module()
        pg = nn.Module(); pg.language_model = nn.Module(); pg.language_model.layers = nn.ModuleList([nn.Module()])
        pg.language_model.layers[0].self_attn = vlm
        ge = nn.Module(); ge.model = nn.Module(); ge.model.layers = nn.ModuleList([nn.Module()])
        ge.model.layers[0].self_attn = exp
        self.paligemma_with_expert.paligemma = pg
        self.paligemma_with_expert.gemma_expert = ge


def test_dual_stream_scale_lookup_covers_all_three_entry_paths():
    vlm, exp = _Attn(0.01), _Attn(0.002)
    ia.register_out_projections(_FakeModel(vlm, exp))
    # prefix prefill: HF GemmaAttention.forward with the VLM module, VLM rows only
    int_residual._SEQ_LENS = (5, 0)
    assert ia._dual_stream_out_scale(vlm, 5, "cpu").tolist() == pytest.approx([0.01] * 5)
    # denoise step: HF GemmaAttention.forward with the EXPERT module, expert rows only
    int_residual._SEQ_LENS = (0, 3)
    assert ia._dual_stream_out_scale(exp, 3, "cpu").tolist() == pytest.approx([0.002] * 3)
    # training-style dual-stream loop: VLM module, both row blocks
    int_residual._SEQ_LENS = (5, 3)
    assert ia._dual_stream_out_scale(vlm, 8, "cpu").tolist() == pytest.approx([0.01] * 5 + [0.002] * 3)
    with pytest.raises(RuntimeError, match="query rows"):
        ia._dual_stream_out_scale(vlm, 4, "cpu")
    with pytest.raises(RuntimeError, match="not registered"):
        ia._dual_stream_out_scale(_Attn(1.0), 3, "cpu")


def test_register_requires_swapped_o_proj():
    class _Raw(nn.Module):
        def __init__(self):
            super().__init__()
            self.o_proj = nn.Linear(4, 4)  # not a BridgedIntLinear: no act_scale

    with pytest.raises(ValueError, match="BridgedIntLinear"):
        ia.register_out_projections(_FakeModel(_Attn(0.01), _Raw()))
