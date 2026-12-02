"""The Phase-2 assignment must say exactly what HYBRID_ASSIGNMENT.md claims it says."""

from __future__ import annotations

import torch
from torch import nn

from openpi.full_graph_quant.hybrid_v2 import assignment


class _GemmaRMSNorm(nn.Module):
    """Name-matched stub: ``harness._is_norm_module`` dispatches on the type NAME."""

    def __init__(self, dim: int = 8):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))


def _layer() -> nn.Module:
    m = nn.Module()
    m.self_attn = nn.Module()
    for n in ("q_proj", "k_proj", "v_proj", "o_proj"):
        setattr(m.self_attn, n, nn.Linear(8, 8))
    m.mlp = nn.Module()
    for n in ("gate_proj", "up_proj", "down_proj"):
        setattr(m.mlp, n, nn.Linear(8, 8))
    m.input_layernorm = _GemmaRMSNorm()
    m.post_attention_layernorm = _GemmaRMSNorm()
    return m


def _fake_model() -> nn.Module:
    """A module tree with the real ``named_modules()`` names, cheap enough for a unit test."""
    root = nn.Module()
    pwe = nn.Module()
    root.paligemma_with_expert = pwe

    pwe.paligemma = nn.Module()
    pwe.paligemma.model = nn.Module()
    pwe.paligemma.model.vision_tower = nn.Module()
    pwe.paligemma.model.vision_tower.enc = nn.Module()
    pwe.paligemma.model.vision_tower.enc.layers = nn.ModuleList([_layer() for _ in range(2)])
    pwe.paligemma.model.vision_tower.enc.ln = nn.LayerNorm(8)
    pwe.paligemma.model.multi_modal_projector = nn.Module()
    pwe.paligemma.model.multi_modal_projector.linear = nn.Linear(8, 8)
    lm = nn.Module()
    lm.embed_tokens = nn.Embedding(16, 8)
    lm.layers = nn.ModuleList([_layer() for _ in range(18)])
    lm.norm = _GemmaRMSNorm()
    pwe.paligemma.model.language_model = lm

    exp = nn.Module()
    exp.model = nn.Module()
    exp.model.layers = nn.ModuleList([_layer() for _ in range(18)])
    exp.model.norm = _GemmaRMSNorm()
    pwe.gemma_expert = exp
    return root


def test_entire_action_expert_is_int16():
    """The mission's most emphatic instruction: no expert module may be INT8."""
    pm = assignment.build_precision_map(_fake_model())
    assert not [n for n in pm if "gemma_expert" in n], [n for n in pm if "gemma_expert" in n][:5]


def test_vlm_layers_0_1_2_are_int16_and_3_to_17_are_int8():
    pm = assignment.build_precision_map(_fake_model())
    lm = assignment.LM
    for i in (0, 1, 2):
        assert not [n for n in pm if n.startswith(f"{lm}.layers.{i}.")], i
    for i in range(3, 18):
        assert [n for n in pm if n.startswith(f"{lm}.layers.{i}.")], i


def test_no_norm_module_is_int8():
    model = _fake_model()
    pm = assignment.build_precision_map(model)
    for name in pm:
        mod = model.get_submodule(name)
        assert type(mod).__name__ != "GemmaRMSNorm", name
        assert not isinstance(mod, torch.nn.LayerNorm), name


def test_vision_tower_projector_and_embed_are_int8():
    pm = assignment.build_precision_map(_fake_model())
    p = assignment.P
    assert any(n.startswith(f"{p}.paligemma.model.vision_tower.") for n in pm)
    assert f"{p}.paligemma.model.multi_modal_projector.linear" in pm
    assert f"{assignment.LM}.embed_tokens" in pm


def test_every_row_has_a_source_and_a_justification():
    for r in assignment.ALL_ROWS:
        assert r.bits in (8, 16)
        assert len(r.justification) > 40, r.module
        # a source must point at a repo file (measurement) or name a paper (published)
        assert ("outputs/" in r.source or ".py" in r.source or "arXiv" in r.source
                or "et al." in r.source or "I-BERT" in r.source or "directive" in r.source), r.module


def test_markdown_table_renders_one_row_per_group():
    table = assignment.markdown_table()
    assert table.count("\n") == len(assignment.ALL_ROWS) + 1
    assert "| INT8 |" in table and "| INT16 |" in table


def test_precision_map_values_are_all_w8a8():
    """One width per module: the map only ever carries the INT8 marker."""
    pm = assignment.build_precision_map(_fake_model())
    assert set(pm.values()) == {"w8a8"}


def test_module_manifest_has_one_row_per_quantizable_module(tmp_path):
    """The exhaustive companion to HYBRID_ASSIGNMENT.md must cover every quantizable module."""
    from openpi.full_graph_quant.hybrid_v2.build import write_module_manifest

    model = _fake_model()
    pm = assignment.build_precision_map(model)
    path = write_module_manifest(model, pm, tmp_path / "widths.tsv")
    lines = path.read_text().strip().split("\n")
    assert lines[0] == "module\tbits\tkind\tdecided_by"
    assert lines[1].startswith("# totals:")
    rows = {ln.split("\t")[0]: ln.split("\t") for ln in lines[2:]}

    expected = {
        name
        for name, mod in model.named_modules()
        if name
        and (
            isinstance(mod, (torch.nn.Linear, torch.nn.Conv2d, torch.nn.Embedding, torch.nn.LayerNorm))
            or type(mod).__name__ == "GemmaRMSNorm"
        )
    }
    assert set(rows) == expected

    # every INT8 row must be in the precision map; the map additionally carries CONTAINER
    # modules (``layers.12``, ``layers.11.mlp``) that the manifest deliberately does not list,
    # so the identity holds on the intersection with the quantizable leaves.
    assert {n for n, r in rows.items() if r[1] == "8"} == set(pm) & expected
    # no expert module and no norm may be INT8
    for name, r in rows.items():
        if "gemma_expert" in name or "layernorm" in name or name.endswith(".norm"):
            assert r[1] == "16", (name, r)
        assert r[3], name  # decided_by is never blank
