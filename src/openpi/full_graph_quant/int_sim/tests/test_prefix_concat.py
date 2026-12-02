"""Prefix-embedding concat on one int16 grid (GraphOptions.prefix_embed_single_grid)."""

from __future__ import annotations

import pytest
import torch

from openpi.full_graph_quant.int_sim import audit, int_boundary, int_residual
from openpi.full_graph_quant.int_sim.graph_builder import GraphOptions

QMAX = 32767


@pytest.fixture(autouse=True)
def _clean():
    saved = dict(int_residual._SITES)
    int_residual._SITES.clear()
    int_residual._CALIBRATING = False
    int_boundary.PREFIX_CONCAT_SINGLE_GRID = False
    audit.disable()
    yield
    int_residual._SITES.clear()
    int_residual._SITES.update(saved)
    int_residual._CALIBRATING = False
    int_boundary.PREFIX_CONCAT_SINGLE_GRID = False
    audit.disable()


def _segments():
    torch.manual_seed(0)
    # two segments on two different grids (image coarse, language fine), as in the real model
    img = [torch.round(torch.randn(2, 5, 8) * 60) * 0.05 for _ in range(3)]
    lang = torch.round(torch.randn(2, 7, 8) * 900) * 0.01
    return img, lang


def _freeze_prefix0(img, lang):
    site = int_residual._ResSite("prefix:0")
    site.amax_x = max(float(torch.cat(img, 1).abs().max()), float(lang.abs().max()))
    site.amax_t = 2.0 * site.amax_x  # layer-0 attention output larger than the embeddings
    site.freeze()
    int_residual._SITES["prefix:0"] = site
    return site


def test_default_off():
    assert GraphOptions().prefix_embed_single_grid is False


def test_calibrating_is_plain_float_concat():
    img, lang = _segments()
    int_residual._CALIBRATING = True
    out = int_boundary._prefix_concat(img, lang)
    assert torch.equal(out, torch.cat([*img, lang], dim=1))


def test_unfrozen_site_raises():
    img, lang = _segments()
    with pytest.raises(RuntimeError, match="prefix:0"):
        int_boundary._prefix_concat(img, lang)


def test_concat_is_one_int16_tensor_on_prefix0_scale():
    img, lang = _segments()
    site = _freeze_prefix0(img, lang)
    s = site.s_common

    audit.enable()
    out = int_boundary._prefix_concat(img, lang)
    audit.disable()

    assert out.shape == (2, 3 * 5 + 7, 8)
    g = out / s
    assert float((g - torch.round(g)).abs().max()) < 1e-2  # every element is code * s
    assert float(torch.round(g).abs().max()) <= QMAX
    # a requant, not a different function: within half a step of the float concat
    assert float((out - torch.cat([*img, lang], dim=1)).abs().max()) <= 0.5 * s + 1e-6  # half a step, plus fp32 slack
    # the residual add's requant of its x operand is now the identity
    assert torch.equal(int_residual._q16(out, s).float() * s, out)

    rec = audit.runtime_report()["sites"]["prefix_concat/embs_int16"]
    assert rec["kind"] == "int" and rec["dtypes"] == ["int16"] and "overflow" not in rec
