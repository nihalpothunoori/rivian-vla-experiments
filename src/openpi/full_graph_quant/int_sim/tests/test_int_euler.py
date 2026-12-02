"""Unit tests for M6 integer flow Euler (Q16.16 state, shift dt, bucketed requant)."""

from __future__ import annotations

import pytest
import torch

from openpi.full_graph_quant.int_sim.int_euler import (
    FIXED_ONE,
    IntFlowEuler,
    bucket_for_time,
    fp_euler_reference,
    log2_exact,
)


def _calibrated_integrator(velocities: list[torch.Tensor], num_steps: int) -> IntFlowEuler:
    integ = IntFlowEuler()
    integ.enable_calibration()
    for i, v in enumerate(velocities):
        integ.observe(v, 1.0 - i / num_steps)
    integ.freeze_scales()
    return integ


def test_bucket_for_time_bounds():
    assert bucket_for_time(0.0) == 0
    assert bucket_for_time(1.0) == 9  # t=1.0 clamps into the last bucket
    assert bucket_for_time(0.55) == 5
    assert bucket_for_time(-0.1) == 0
    assert bucket_for_time(1.5) == 9


def test_power_of_two_required():
    assert log2_exact(8) == 3
    assert log2_exact(16) == 4
    for bad in (0, -4, 3, 10, 12):
        with pytest.raises(ValueError):
            log2_exact(bad)


def test_init_state_roundtrip():
    torch.manual_seed(0)
    noise = torch.randn(2, 5, 4)
    state = IntFlowEuler.init_state(noise, 8)
    x = IntFlowEuler.state_to_float(state, 8)
    assert (x - noise).abs().max().item() <= 0.5 / FIXED_ONE + 1e-9


def test_integer_euler_bit_exact_vs_fp():
    """Integer Euler vs FP Euler on the identical quantized velocity stream:
    bit-level agreement within 1 LSB of the final Q16.16 action format."""
    torch.manual_seed(0)
    num_steps = 8
    noise = torch.randn(2, 5, 4)
    velocities = [torch.randn(2, 5, 4) * 2.0 for _ in range(num_steps)]
    integ = _calibrated_integrator(velocities, num_steps)

    # Integer path; capture the fixed-point velocity stream it consumed.
    v_fx_steps = []
    state = integ.init_state(noise, num_steps)
    for i in range(num_steps):
        t = 1.0 - i / num_steps
        b = bucket_for_time(t)
        v_q = integ.quantize_velocity(velocities[i], b)
        v_fx = integ.velocity_to_fixed(v_q, b)
        v_fx_steps.append(v_fx)
        state = state - v_fx
    fx_int = integ.finalize_fixed(state, num_steps)

    fx_ref = fp_euler_reference(noise, v_fx_steps, num_steps)
    diff = (fx_int - fx_ref).abs().max().item()
    assert diff <= 1, f"integer vs FP Euler differ by {diff} LSB (> 1)"


def test_integrate_matches_manual_loop():
    torch.manual_seed(1)
    num_steps = 16
    noise = torch.randn(1, 3, 4)
    velocities = [torch.randn(1, 3, 4) for _ in range(num_steps)]
    integ = _calibrated_integrator(velocities, num_steps)

    calls = []

    def velocity_fn(x_t, t):
        calls.append(t)
        return velocities[len(calls) - 1]

    out = integ.integrate(noise, velocity_fn, num_steps)
    assert len(calls) == num_steps
    assert calls[0] == 1.0 and abs(calls[-1] - 1.0 / num_steps) < 1e-9

    state = integ.init_state(noise, num_steps)
    for i in range(num_steps):
        b = bucket_for_time(1.0 - i / num_steps)
        state = state - integ.velocity_to_fixed(integ.quantize_velocity(velocities[i], b), b)
    expected = integ.finalize(state, num_steps)
    assert torch.equal(out, expected)


def test_integrate_rejects_non_pow2():
    integ = _calibrated_integrator([torch.randn(1, 2, 2)], 8)
    with pytest.raises(ValueError):
        integ.integrate(torch.randn(1, 2, 2), lambda x, t: x, 10)


def test_determinism():
    torch.manual_seed(2)
    num_steps = 8
    noise = torch.randn(2, 4, 3)
    velocities = [torch.randn(2, 4, 3) for _ in range(num_steps)]
    integ = _calibrated_integrator(velocities, num_steps)

    def run():
        it = iter(velocities)
        return integ.integrate(noise.clone(), lambda x, t: next(it), num_steps)

    assert torch.equal(run(), run())


def test_unseen_bucket_falls_back_to_global_scale():
    integ = IntFlowEuler()
    integ.enable_calibration()
    integ.observe(torch.full((2, 2), 4.0), 0.95)  # only bucket 9 seen
    integ.freeze_scales()
    assert not integ.calibrating
    s9 = float(integ.vel_scale[9])
    for b in range(9):
        assert float(integ.vel_scale[b]) == pytest.approx(s9)
