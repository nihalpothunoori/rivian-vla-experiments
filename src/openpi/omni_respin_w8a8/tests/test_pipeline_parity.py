"""Parity: reimplemented ``_run_prefix_and_denoise`` vs the original 3.11 bytecode.

The oracle here is NOT the whole ``pipeline.pyc`` module -- executing that would import six
retired shim modules. Instead the single ``_run_prefix_and_denoise`` code object is lifted
out of the bytecode's constant pool and bound to a controlled globals dict, so the oracle
runs standalone. Both implementations are driven against an identical mock model that
records every call, so the comparison covers the returned tensor AND the exact call
sequence (step count, dt, time schedule, argument order).

Skips if the ``.pyc`` backup is gone or the interpreter is not 3.11.
"""

from __future__ import annotations

import marshal
import pathlib
import sys
import types

import pytest
import torch

from openpi.omni_respin_w8a8 import pipeline as new

PYC = pathlib.Path(__file__).resolve().parents[4] / "outputs/pyc_backup_quant/omni_respin_w8a8/pipeline.cpython-311.pyc"

pytestmark = pytest.mark.skipif(
    not PYC.is_file() or sys.version_info[:2] != (3, 11),
    reason="original .pyc oracle unavailable or interpreter is not 3.11",
)


def _find_code(root: types.CodeType, name: str) -> types.CodeType:
    """Depth-first search the constant pool for a code object named ``name``."""
    for const in root.co_consts:
        if isinstance(const, types.CodeType):
            if const.co_name == name:
                return const
            found = _find_code(const, name)
            if found is not None:
                return found
    return None


@pytest.fixture(scope="module")
def ref_fn():
    """The original ``_run_prefix_and_denoise``, bound to a minimal globals dict.

    Only the globals the disassembly actually loads are supplied: ``torch``,
    ``set_timestep_bucket``, ``NUM_BUCKETS``, plus ``__builtins__`` for ``float`` and the
    ``make_att_2d_masks`` import.
    """
    module_code = marshal.loads(PYC.read_bytes()[16:])
    code = _find_code(module_code, "_run_prefix_and_denoise")
    assert code is not None, "could not locate _run_prefix_and_denoise in the bytecode"
    g = {
        "__builtins__": __builtins__,
        "__name__": "_pipeline_oracle",
        "torch": torch,
        "set_timestep_bucket": new.set_timestep_bucket,
        "NUM_BUCKETS": new.NUM_BUCKETS,
    }
    return types.FunctionType(code, g, "_run_prefix_and_denoise")


# --------------------------------------------------------------------------- mock model

DIM, HORIZON, ACT_DIM, SEQ = 8, 4, 3, 5


class _Cfg:
    action_horizon = HORIZON
    action_dim = ACT_DIM


class _LMCfg:
    _attn_implementation = "sdpa"


class _LM:
    config = _LMCfg()


class _Pali:
    language_model = _LM()


class _PWE:
    """Stands in for paligemma_with_expert; records the prefix forward's kwargs."""

    paligemma = _Pali()

    def __init__(self, log):
        self.log = log

    def forward(self, **kw):
        self.log.append(("pwe.forward", sorted(kw), kw["use_cache"], type(kw["inputs_embeds"]).__name__, len(kw["inputs_embeds"])))
        return None, "KV"


class _Obs:
    def __init__(self, bsize):
        self.state = torch.zeros(bsize, ACT_DIM)


class _MockModel:
    """Deterministic stand-in exercising every attribute _run_prefix_and_denoise touches."""

    def __init__(self, bsize=2):
        self.log: list = []
        self.config = _Cfg()
        self.paligemma_with_expert = _PWE(self.log)
        self.bsize = bsize

    def _preprocess_observation(self, obs, *, train):
        self.log.append(("preprocess", train))
        b = obs.state.shape[0]
        return (
            torch.ones(b, 1),                        # images
            torch.ones(b, 1, dtype=torch.bool),      # img_masks
            torch.ones(b, SEQ, dtype=torch.long),    # lang_tokens
            torch.ones(b, SEQ, dtype=torch.bool),    # lang_masks
            torch.full((b, ACT_DIM), 0.25),          # state
        )

    def embed_prefix(self, images, img_masks, lang_tokens, lang_masks):
        self.log.append(("embed_prefix", tuple(images.shape), tuple(lang_tokens.shape)))
        b = images.shape[0]
        return (
            torch.arange(b * SEQ * DIM, dtype=torch.float32).reshape(b, SEQ, DIM),
            torch.ones(b, SEQ, dtype=torch.bool),    # pad
            torch.zeros(b, SEQ, dtype=torch.bool),   # att
        )

    def _prepare_attention_masks_4d(self, m):
        self.log.append(("prep_4d", tuple(m.shape)))
        return m[:, None]

    def sample_noise(self, shape, device):
        self.log.append(("sample_noise", tuple(shape), str(device)))
        return torch.full(shape, 0.5)

    def denoise_step(self, state, prefix_pad_masks, past_key_values, x_t, expanded_time):
        # time-dependent so a wrong schedule changes the output
        self.log.append(("denoise", past_key_values, tuple(expanded_time.shape), round(float(expanded_time[0]), 6)))
        return torch.full_like(x_t, 1.0) * expanded_time[0]


def _run(fn, num_steps, bsize=2):
    m = _MockModel(bsize)
    out = fn(m, _Obs(bsize), "cpu", num_steps)
    return out, m.log


@pytest.mark.parametrize("num_steps", [1, 2, 4, 8, 10, 16])
def test_output_and_call_trace_match(ref_fn, num_steps):
    a, log_a = _run(new._run_prefix_and_denoise, num_steps)
    b, log_b = _run(ref_fn, num_steps)
    assert torch.equal(a, b), f"x_t differs at num_steps={num_steps}"
    assert log_a == log_b, "call sequence differs"


@pytest.mark.parametrize("bsize", [1, 2, 5])
def test_batch_sizes_match(ref_fn, bsize):
    a, log_a = _run(new._run_prefix_and_denoise, 8, bsize=bsize)
    b, log_b = _run(ref_fn, 8, bsize=bsize)
    assert torch.equal(a, b)
    assert log_a == log_b
    assert a.shape == (bsize, HORIZON, ACT_DIM)


@pytest.mark.parametrize("num_steps", [1, 4, 10])
def test_exact_step_count(ref_fn, num_steps):
    """The loop must run exactly num_steps times -- the `time >= -dt/2` guard is fragile."""
    _, log = _run(new._run_prefix_and_denoise, num_steps)
    assert sum(1 for e in log if e[0] == "denoise") == num_steps
    _, log_ref = _run(ref_fn, num_steps)
    assert sum(1 for e in log_ref if e[0] == "denoise") == num_steps


def test_attn_implementation_forced_to_eager(ref_fn):
    """Both must flip the language model to eager attention before the prefix forward."""
    for fn in (new._run_prefix_and_denoise, ref_fn):
        _LMCfg._attn_implementation = "sdpa"
        m = _MockModel(2)
        fn(m, _Obs(2), "cpu", 4)
        assert m.paligemma_with_expert.paligemma.language_model.config._attn_implementation == "eager"


def test_time_schedule_descends_from_one_to_zero(ref_fn):
    """t must start at 1.0 and step by -1/num_steps, matching the integer Euler convention."""
    _, log = _run(new._run_prefix_and_denoise, 4)
    times = [e[3] for e in log if e[0] == "denoise"]
    assert times == [1.0, 0.75, 0.5, 0.25]
    _, log_ref = _run(ref_fn, 4)
    assert [e[3] for e in log_ref if e[0] == "denoise"] == times


def test_bucket_is_set_each_step(ref_fn):
    """set_timestep_bucket uses the (1 - t) convention, distinct from int_euler's int(t*n)."""
    _run(new._run_prefix_and_denoise, 10)
    assert new.get_timestep_bucket() == 9  # last step t=0.1 -> int(0.9*10)=9
    assert new.set_timestep_bucket(1.0, 10) == 0
    assert new.set_timestep_bucket(0.0, 10) == 9  # clamped to num_buckets-1
    assert new.set_timestep_bucket(torch.tensor([0.5]), 10) == 5
