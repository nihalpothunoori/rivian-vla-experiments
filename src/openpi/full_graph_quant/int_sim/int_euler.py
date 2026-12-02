"""M6 integer flow-matching Euler integrator (blueprint §6).

State is Q16.16 fixed point simulated in int64. The accumulator carries
``k = log2(num_steps)`` guard bits below the Q16.16 LSB, so the Euler update
``x += dt * v`` (with ``dt = -1/2**k``) is the exact integer subtraction of
the Q16.16 velocity — the power-of-two dt shift folds into the accumulator
and the integrator itself is error-free. The only noise source is per-step
velocity quantization: the float expert velocity (bridged output through M5)
is quantized to int16 with a per-flow-time-bucket scale, then requantized
into the Q16.16 frame with a bucketed dyadic multiplier. Conversion to the
final action format (Q16.16, LSB = 2**-16) happens only at the end.
"""

from __future__ import annotations

from typing import Callable

import torch
from torch import nn

from openpi.full_graph_quant.int_sim.requant import (
    RoundingMode,
    _round_div_pow2,
    decompose_scale_ratio,
)

FRAC_BITS = 16  # Q16.16 final action format
FIXED_ONE = 1 << FRAC_BITS
NUM_BUCKETS = 10  # flow-time buckets, matches expert-layer bucketing


def bucket_for_time(t: float, num_buckets: int = NUM_BUCKETS) -> int:
    """Flow time ``t`` in [0, 1] → bucket id (t=1.0 clamps into the last bucket)."""
    return min(max(int(float(t) * num_buckets), 0), num_buckets - 1)


def log2_exact(num_steps: int) -> int:
    """Exact log2 of a power of two; raises otherwise. num_steps must be a power of two
    so dt = -1/2^k is an exact integer shift.
    """
    k = max(int(num_steps).bit_length() - 1, 0)
    if num_steps <= 0 or (1 << k) != num_steps:
        raise ValueError(f"integer flow Euler requires power-of-two num_steps, got {num_steps}")
    return k


class IntFlowEuler(nn.Module):
    """Q16.16 integer Euler integrator with bucketed velocity requant."""

    def __init__(
        self,
        *,
        num_buckets: int = NUM_BUCKETS,
        bits: int = 16,
        rounding: RoundingMode = "rne",
        name: str = "int_flow_euler",
    ):
        super().__init__()
        self.num_buckets = num_buckets
        self.bits = bits
        self.qmax = 32767 if bits == 16 else 127
        self.rounding = rounding
        self.name = name
        self.register_buffer("vel_amax", torch.zeros(num_buckets, dtype=torch.float32))
        self.register_buffer("vel_scale", torch.ones(num_buckets, dtype=torch.float32))
        self.register_buffer("mult_table", torch.ones(num_buckets, dtype=torch.int64))
        self.register_buffer("shift_table", torch.zeros(num_buckets, dtype=torch.int64))
        self.calibrating = False

    def enable_calibration(self) -> None:
        """Start recording per-bucket velocity amax."""
        self.calibrating = True
        self.vel_amax.zero_()

    def observe(self, v: torch.Tensor, t: float) -> None:
        """Record one step's velocity amax into its flow-time bucket."""
        b = bucket_for_time(t, self.num_buckets)
        amax = v.detach().float().abs().max().to(self.vel_amax.device)
        self.vel_amax[b] = torch.maximum(self.vel_amax[b], amax)

    def freeze_scales(self) -> None:
        """Freeze per-bucket velocity scales and their dyadic requant params."""
        self.calibrating = False
        global_amax = float(self.vel_amax.max().item())
        if global_amax <= 0:
            global_amax = 1.0
        for b in range(self.num_buckets):
            amax = float(self.vel_amax[b].item())
            if amax <= 0:  # bucket unseen in calibration → conservative global scale
                amax = global_amax
            scale = amax / float(self.qmax)
            self.vel_scale[b] = scale
            m, n = decompose_scale_ratio(scale * FIXED_ONE)
            self.mult_table[b] = m
            self.shift_table[b] = n

    def quantize_velocity(self, v: torch.Tensor, bucket: int) -> torch.Tensor:
        """Velocity -> int16 on this bucket's grid -> Q16.16 via a bucketed dyadic requant."""
        s = float(self.vel_scale[bucket].item())
        return torch.round(v.float() / s).clamp(-self.qmax, self.qmax).to(torch.int16)

    def velocity_to_fixed(self, v_q: torch.Tensor, bucket: int) -> torch.Tensor:
        """Bucketed dyadic requant: int16 velocity → Q16.16 int64."""
        m = int(self.mult_table[bucket].item())
        n = int(self.shift_table[bucket].item())
        return _round_div_pow2(v_q.to(torch.int64) * m, n, self.rounding)

    @staticmethod
    def init_state(noise: torch.Tensor, num_steps: int) -> torch.Tensor:
        """Noise → Q16.(16+k) int64 accumulator (k guard bits fold the dt shift)."""
        k = log2_exact(num_steps)
        fx = torch.round(noise.double() * FIXED_ONE).to(torch.int64)
        return fx << k

    @staticmethod
    def state_to_float(state: torch.Tensor, num_steps: int) -> torch.Tensor:
        """Convert the Q16.16 accumulator back to float; the single rounding in the integrator."""
        k = log2_exact(num_steps)
        return (state.double() / float(1 << (FRAC_BITS + k))).float()

    def finalize_fixed(self, state: torch.Tensor, num_steps: int) -> torch.Tensor:
        """Accumulator → final Q16.16 int64 action (single rounding at the end)."""
        k = log2_exact(num_steps)
        return _round_div_pow2(state, k, self.rounding)

    def finalize(self, state: torch.Tensor, num_steps: int) -> torch.Tensor:
        """Return the integrated action, converting out of Q16.16 once."""
        fx = self.finalize_fixed(state, num_steps)
        return (fx.double() / FIXED_ONE).float()

    def integrate(
        self,
        noise: torch.Tensor,
        velocity_fn: Callable[[torch.Tensor, float], torch.Tensor],
        num_steps: int,
    ) -> torch.Tensor:
        """Full integer Euler loop: x_{i+1} = x_i + dt·v(x_i, t_i), dt = -1/num_steps."""
        log2_exact(num_steps)
        state = self.init_state(noise, num_steps)
        for i in range(num_steps):
            t = 1.0 - i / num_steps
            x_t = self.state_to_float(state, num_steps).to(noise.dtype)
            v = velocity_fn(x_t, t)
            b = bucket_for_time(t, self.num_buckets)
            v_q = self.quantize_velocity(v, b)
            v_fx = self.velocity_to_fixed(v_q, b)
            # dt·v = -v_fx·2^-(16+k); accumulator unit is 2^-(16+k) → exact subtract.
            state = state - v_fx
            from openpi.full_graph_quant.int_sim import audit

            if audit.ENABLED:
                audit.record_int("flow_euler", "velocity_int16", v_q, qmax=self.qmax)
                audit.record_int("flow_euler", "state_q16_16_acc", state, qmax=(1 << 31) - 1)
        return self.finalize(state, num_steps).to(noise.dtype)


def fp_euler_reference(
    noise: torch.Tensor, v_fx_steps: list[torch.Tensor], num_steps: int
) -> torch.Tensor:
    """Float64 Euler on the identical Q16.16-quantized velocity stream.

    All quantities are dyadic rationals with ≤ 16+k fractional bits and small
    magnitude, hence exact in float64. Returns the final action rounded to
    Q16.16 (int64) for bit-level comparison against the integer path.
    """
    log2_exact(num_steps)
    x = torch.round(noise.double() * FIXED_ONE) / FIXED_ONE
    dt = -1.0 / num_steps
    for v_fx in v_fx_steps:
        x = x + dt * (v_fx.double() / FIXED_ONE)
    return torch.round(x * FIXED_ONE).to(torch.int64)


@torch.no_grad()
def int_sample_actions(self, device, observation, noise=None, num_steps=8):
    """Integer-Euler replacement for ``PI0Pytorch.sample_actions`` (M6).

    Prefix / KV-cache handling mirrors the float implementation; only the
    Euler loop changes. During calibration the float loop runs while the
    integrator records per-bucket velocity amax.
    """
    from openpi.models_pytorch.pi0_pytorch import make_att_2d_masks

    integ = self.int_flow_euler
    bsize = observation.state.shape[0]
    if noise is None:
        noise = self.sample_noise((bsize, self.config.action_horizon, self.config.action_dim), device)

    images, img_masks, lang_tokens, lang_masks, state = self._preprocess_observation(observation, train=False)

    prefix_embs, prefix_pad_masks, prefix_att_masks = self.embed_prefix(images, img_masks, lang_tokens, lang_masks)
    prefix_att_2d_masks = make_att_2d_masks(prefix_pad_masks, prefix_att_masks)
    prefix_position_ids = torch.cumsum(prefix_pad_masks, dim=1) - 1

    prefix_att_2d_masks_4d = self._prepare_attention_masks_4d(prefix_att_2d_masks)
    self.paligemma_with_expert.paligemma.language_model.config._attn_implementation = "eager"  # noqa: SLF001

    _, past_key_values = self.paligemma_with_expert.forward(
        attention_mask=prefix_att_2d_masks_4d,
        position_ids=prefix_position_ids,
        past_key_values=None,
        inputs_embeds=[prefix_embs, None],
        use_cache=True,
    )

    def velocity(x_t: torch.Tensor, t: float) -> torch.Tensor:
        expanded_time = torch.tensor(t, dtype=torch.float32, device=device).expand(bsize)
        return self.denoise_step(state, prefix_pad_masks, past_key_values, x_t, expanded_time)

    if integ.calibrating:
        dt = -1.0 / num_steps
        x_t = noise
        t = 1.0
        while t >= -dt / 2:
            v_t = velocity(x_t, t)
            integ.observe(v_t, t)
            x_t = x_t + dt * v_t
            t += dt
        return x_t

    return integ.integrate(noise, velocity, num_steps)
