"""Export/load of a quantized int_sim graph: the module-global capture is the load-bearing part.

Quantized graphs used to be write-only. ``m*_sanity`` dumped ``state_dict()`` and nothing ever
read one back -- and it *could not*, because four glue modules keep their calibrated scales in
module-level globals that ``state_dict()`` cannot see:

    int_attention  per-head q/k/v/logit scales for the dual-stream VLM + action expert
    int_residual   127 per-site _ResSite objects keyed "{kind}:{idx}"
    int_rope       frozen per-grid scales and dyadic multipliers
    int_boundary   the int16 adaRMS timestep table

A reload got the weights and none of the scales, then died on ``assert _Q_SCALE is not None``.
Capturing all four takes the full-model round trip from corr 0.9999926 (attention only) to
bit-identical.

These tests cover the capture/restore machinery without loading the 7 GB teacher. The
end-to-end round trip is verified separately on GPU: rebuilt-from-payload vs originally-built
is bit-identical, max abs diff 0.0.
"""

from __future__ import annotations

import pathlib

import pytest
import torch

from openpi.full_graph_quant.int_sim import export as ex


@pytest.fixture(autouse=True)
def _restore_globals():
    """Snapshot and put back the real module globals so tests cannot corrupt each other."""
    saved = ex._capture_global_state()  # noqa: SLF001
    yield
    for mod_name, vals in saved.items():
        mod = ex._import_int_sim(mod_name)  # noqa: SLF001
        for name, v in vals.items():
            setattr(mod, name, v)


# ----------------------------------------------------------------- what gets captured


def test_spec_covers_all_four_glue_modules():
    assert set(ex._GLOBAL_STATE_SPEC) == {  # noqa: SLF001
        "int_attention",
        "int_residual",
        "int_rope",
        "int_boundary",
    }


def test_runtime_and_calibration_state_is_excluded():
    """Restoring these would be wrong, not just redundant.

    ``_COUNTERS``/``_KIND`` are per-call site cursors reset at every forward; a stale value
    misaligns every site key. ``_AMAX``/``_CAPTURE`` are calibration accumulators, dead once
    frozen.
    """
    captured = {n for names in ex._GLOBAL_STATE_SPEC.values() for n in names}  # noqa: SLF001
    for name in ex._EXCLUDED_GLOBALS:  # noqa: SLF001
        assert name not in captured, f"{name} must not be captured"


def test_capture_returns_every_specified_global():
    state = ex._capture_global_state()  # noqa: SLF001
    for mod_name, names in ex._GLOBAL_STATE_SPEC.items():  # noqa: SLF001
        assert set(state[mod_name]) == set(names)


def test_capture_deep_copies_so_the_payload_cannot_alias_live_state():
    ia = ex._import_int_sim("int_attention")  # noqa: SLF001
    ia._Q_SCALE = torch.ones(4)  # noqa: SLF001
    state = ex._capture_global_state()  # noqa: SLF001
    ia._Q_SCALE.fill_(99.0)  # mutate the live tensor after capture  # noqa: SLF001
    assert torch.equal(state["int_attention"]["_Q_SCALE"], torch.ones(4)), "capture aliased live state"


def test_capture_moves_tensors_to_cpu():
    ia = ex._import_int_sim("int_attention")  # noqa: SLF001
    ia._Q_SCALE = torch.ones(4)  # noqa: SLF001
    state = ex._capture_global_state()  # noqa: SLF001
    assert state["int_attention"]["_Q_SCALE"].device.type == "cpu"


def test_capture_handles_nested_dicts_of_tensors():
    """int_rope._SCALE and int_boundary._TABLE are dicts of tensors, not bare tensors."""
    rope = ex._import_int_sim("int_rope")  # noqa: SLF001
    rope._SCALE = {"q_in": torch.ones(3), "k_in": None}  # noqa: SLF001
    state = ex._capture_global_state()  # noqa: SLF001
    got = state["int_rope"]["_SCALE"]
    assert isinstance(got, dict)
    assert torch.equal(got["q_in"], torch.ones(3))
    assert got["k_in"] is None


# ----------------------------------------------------------------------- restore rules


def test_restore_puts_the_values_back():
    ia = ex._import_int_sim("int_attention")  # noqa: SLF001
    res = ex._import_int_sim("int_residual")  # noqa: SLF001
    state = {
        "int_attention": {
            "_Q_SCALE": torch.full((4,), 0.5),
            "_K_SCALE": torch.ones(4),
            "_V_SCALE": torch.ones(4),
            "_LOGIT_SCALE": torch.ones(4),
        },
        "int_residual": {"_SITES": {"vlm:0": "sentinel"}},
    }
    ex._restore_global_state(state)  # noqa: SLF001
    assert torch.equal(ia._Q_SCALE, torch.full((4,), 0.5))  # noqa: SLF001
    assert res._SITES == {"vlm:0": "sentinel"}  # noqa: SLF001


def test_restore_forces_calibration_modes_off():
    """Inference must never run with a module left in calibration mode."""
    res = ex._import_int_sim("int_residual")  # noqa: SLF001
    res._CALIBRATING = True  # noqa: SLF001
    ex._restore_global_state(  # noqa: SLF001
        {
            "int_attention": {n: torch.ones(4) for n in ("_Q_SCALE", "_K_SCALE", "_V_SCALE", "_LOGIT_SCALE")},
            "int_residual": {"_SITES": {}},
        }
    )
    assert res._CALIBRATING is False  # noqa: SLF001


def test_restore_rejects_an_empty_payload():
    """A legacy m*_sanity payload has no global state at all -- fail loudly, not at inference."""
    with pytest.raises(ValueError, match="no module-global state"):
        ex._restore_global_state({})  # noqa: SLF001


def test_restore_rejects_missing_required_globals():
    with pytest.raises(ValueError, match="missing required int_attention globals"):
        ex._restore_global_state(  # noqa: SLF001
            {"int_attention": {"_Q_SCALE": None}, "int_residual": {"_SITES": {}}}
        )
    with pytest.raises(ValueError, match="missing required int_residual globals"):
        ex._restore_global_state(  # noqa: SLF001
            {
                "int_attention": {n: torch.ones(4) for n in ("_Q_SCALE", "_K_SCALE", "_V_SCALE", "_LOGIT_SCALE")},
                "int_residual": {"_SITES": None},
            }
        )


def test_capture_restore_is_a_faithful_round_trip():
    ia = ex._import_int_sim("int_attention")  # noqa: SLF001
    res = ex._import_int_sim("int_residual")  # noqa: SLF001
    # a fresh process has these at None, so populate everything the required check needs
    ia._Q_SCALE = torch.linspace(0.1, 0.8, 8)  # noqa: SLF001
    ia._K_SCALE = torch.ones(8)  # noqa: SLF001
    ia._V_SCALE = torch.ones(8)  # noqa: SLF001
    ia._LOGIT_SCALE = torch.ones(8)  # noqa: SLF001
    res._SITES = {"vlm:0": "sentinel"}  # noqa: SLF001
    before = ex._capture_global_state()  # noqa: SLF001
    ia._Q_SCALE = torch.zeros(8)  # clobber  # noqa: SLF001
    ex._restore_global_state(before)  # noqa: SLF001
    after = ex._capture_global_state()  # noqa: SLF001
    assert torch.equal(after["int_attention"]["_Q_SCALE"], torch.linspace(0.1, 0.8, 8))


# ------------------------------------------------------------------ payload accounting


def test_calib_only_buffers_are_identified():
    assert ex._is_calib_only("layer.0.act_amax")  # noqa: SLF001
    assert ex._is_calib_only("q_amax")  # noqa: SLF001
    assert not ex._is_calib_only("layer.0.weight_q")  # noqa: SLF001
    assert not ex._is_calib_only("layer.0.weight_scale")  # noqa: SLF001


def test_dtype_breakdown_counts_bytes_by_dtype():
    sd = {
        "a": torch.zeros(10, dtype=torch.int16),
        "b": torch.zeros(10, dtype=torch.int16),
        "c": torch.zeros(4, dtype=torch.float32),
        "d": "not a tensor",
    }
    got = ex.dtype_breakdown(sd)
    assert got["torch.int16"] == (2, 40)
    assert got["torch.float32"] == (1, 16)
    assert "str" not in got


def test_format_breakdown_reports_a_total():
    sd = {"a": torch.zeros(1000, dtype=torch.int16)}
    text = ex.format_breakdown(sd)
    assert "torch.int16" in text
    assert "TOTAL" in text


def test_load_rejects_a_future_payload_version(tmp_path: pathlib.Path):
    path = tmp_path / "p.pt"
    torch.save({"meta": {"payload_version": ex.PAYLOAD_VERSION + 1}, "state_dict": {}}, path)
    with pytest.raises(ValueError, match="payload_version"):
        ex.load_int_graph(path, device="cpu")


def test_options_from_meta_drops_stale_backend_keys():
    opts = ex._options_from_meta({"softmax_impl": "ibert_poly", "norm_impl": "integer", "swap_attn": True})  # noqa: SLF001
    assert opts.swap_attn and opts.quantize_bias is False
    assert not hasattr(opts, "softmax_impl") and not hasattr(opts, "norm_impl")
    assert ex._options_from_meta({"quantize_bias": True}).quantize_bias is True  # noqa: SLF001
