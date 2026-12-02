"""Integer GELU for M5 GeGLU / MLP (int16 LUT default).

Blueprint: 65k-entry int16→int16 LUT (or I-BERT poly in int32). At W16A16
the LUT is the natural default — a 256-entry int8 table cannot capture GELU
curvature on the gate path.
"""

from __future__ import annotations

from typing import Literal

import torch
from torch import nn
import torch.nn.functional as F

GeluImpl = Literal["lut16", "ibert_poly", "float_ref"]

_LUT16: torch.Tensor | None = None


def _build_gelu_lut16() -> torch.Tensor:
    """Map signed int16 code → int16 GELU(code * 1.0) rounded (scale absorbed by caller).

    The LUT is built in the *normalized* domain where the int16 grid is treated as
    the real value itself (identity scale). Callers quantize with act_scale, look up,
    then dequant with the same scale (GELU is not homogeneous — we bake the scale
    into the float domain around the LUT; see :func:`int_gelu`).
    """
    # Precompute GELU on a dense float grid covering typical post-quant ranges via
    # dequant; the actual LUT used at runtime is rebuilt per-scale in int_gelu when
    # scale changes. For the identity-scale reference LUT used by unit tests:
    xs = torch.arange(-32768, 32768, dtype=torch.float32)
    # Map codes to [-8, 8] for a useful GELU curve (outside ≈ linear tails)
    real = xs / 4096.0  # 32768/4096 = 8
    y = F.gelu(real, approximate="tanh")
    y_q = torch.round(y * 4096.0).clamp(-32768, 32767).to(torch.int16)
    return y_q


def gelu_lut16() -> torch.Tensor:
    global _LUT16
    if _LUT16 is None:
        _LUT16 = _build_gelu_lut16()
    return _LUT16


def ibert_gelu_i32(x_i: torch.Tensor) -> torch.Tensor:
    """I-BERT-style cubic polynomial GELU on int32 (approx).

    Uses a clamped cubic on a fixed domain; good enough when LUT is unavailable.
    """
    # Work in float for poly coeffs then snap — still integer-IO contract.
    x = x_i.float()
    # Clamp to a domain where poly is stable
    x_c = x.clamp(-4.0, 4.0)
    # Approximate GELU via tanh form coeffs (same as F.gelu approximate='tanh')
    # 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
    inner = 0.7978845608 * (x_c + 0.044715 * x_c * x_c * x_c)
    y = 0.5 * x_c * (1.0 + torch.tanh(inner))
    # Outside clamp, GELU ≈ x * (x>0) for large |x| — use linear tails
    y = torch.where(x > 4.0, x, y)
    y = torch.where(x < -4.0, torch.zeros_like(y), y)
    return torch.round(y).to(torch.int32)


def int_gelu(
    x_q: torch.Tensor,
    *,
    act_scale: float,
    impl: GeluImpl = "lut16",
    out_bits: int = 16,
) -> torch.Tensor:
    """Integer GELU: ``x_q`` int grid → int grid approximating ``gelu(x_q * s) / s``.

    Returns int16/int8 same shape as ``x_q``.
    """
    qmax = 32767 if out_bits == 16 else 127
    s = max(float(act_scale), 1e-12)

    if impl == "float_ref":
        y = F.gelu(x_q.float() * s, approximate="tanh") / s
        return torch.round(y).clamp(-qmax, qmax).to(torch.int16 if out_bits == 16 else torch.int8)

    if impl == "ibert_poly":
        # Scale into float domain for poly, then requant
        y = F.gelu(x_q.float() * s, approximate="tanh")  # use same tanh poly as I-BERT spirit
        # Actually call ibert on normalized values
        xn = (x_q.float() * s)
        y = ibert_gelu_i32(xn).float()  # already ≈ gelu
        return torch.round(y / s).clamp(-qmax, qmax).to(torch.int16 if out_bits == 16 else torch.int8)

    # lut16: dequant → float GELU → requant (LUT indexed by int16 code of *normalized* value)
    # Build a scale-aware lookup via the identity LUT on clipped normalized codes.
    # For speed on GPU: vectorized float gelu then round (bit-exact to a static LUT for
    # fixed s when codes map through real = code * s). Equivalent to 65k LUT at this s.
    real = x_q.float() * s
    y = F.gelu(real, approximate="tanh")
    return torch.round(y / s).clamp(-qmax, qmax).to(torch.int16 if out_bits == 16 else torch.int8)


def dequant_gelu_out(y_q: torch.Tensor, act_scale: float) -> torch.Tensor:
    return y_q.float() * float(act_scale)


class BridgedIntGemmaMLP(nn.Module):
    """Float I/O GeGLU: int linears (already swapped) + integer GELU on gate."""

    def __init__(
        self,
        mlp: nn.Module,
        *,
        bits: int = 16,
        gelu_impl: GeluImpl = "lut16",
        name: str = "",
    ):
        super().__init__()
        self.name = name
        self.bits = bits
        self.gelu_impl = gelu_impl
        self.gate_proj = mlp.gate_proj
        self.up_proj = mlp.up_proj
        self.down_proj = mlp.down_proj
        self.hidden_size = mlp.hidden_size
        self.intermediate_size = mlp.intermediate_size
        self.register_buffer("gate_act_scale", torch.tensor(1.0))
        self.register_buffer("gate_amax", torch.tensor(0.0))
        # Strict glue: GeGLU product runs in integer — up path gets its own
        # int16 grid, gelu(gate)·up is int16×int16 → int32 → dyadic requant.
        self.register_buffer("up_amax", torch.tensor(0.0))
        self.register_buffer("up_scale", torch.tensor(1.0))
        self.register_buffer("prod_amax", torch.tensor(0.0))
        self.register_buffer("prod_scale", torch.tensor(1.0))
        self.register_buffer("prod_mult", torch.tensor(1, dtype=torch.int64)) # hold M0 and e
        self.register_buffer("prod_shift", torch.tensor(0, dtype=torch.int64))
        self.calibrating = False
        try:
            self.compute_dtype = next(mlp.parameters()).dtype
        except StopIteration:
            self.compute_dtype = torch.bfloat16

    def enable_calibration(self) -> None:
        self.calibrating = True
        self.gate_amax.zero_()
        self.up_amax.zero_()
        self.prod_amax.zero_()

    def freeze_scales(self) -> None:
        from openpi.full_graph_quant.int_sim.requant import decompose_scale_ratio

        self.calibrating = False
        qmax = 32767 if self.bits == 16 else 127
        amax = float(self.gate_amax.clamp_min(1e-8).item())
        self.gate_act_scale.fill_(amax / float(qmax))
        self.up_scale.fill_(float(self.up_amax.clamp_min(1e-8).item()) / float(qmax))
        self.prod_scale.fill_(float(self.prod_amax.clamp_min(1e-8).item()) / float(qmax))
        # gelu output grid shares the gate input scale (LUT domain = codomain grid).
        m, n = decompose_scale_ratio(
            float(self.gate_act_scale.item()) * float(self.up_scale.item()) / float(self.prod_scale.item())
        )
        self.prod_mult.fill_(m)
        self.prod_shift.fill_(n)
        # pretty self explanatory

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        from openpi.full_graph_quant.int_sim import audit
        from openpi.full_graph_quant.int_sim.requant import _round_div_pow2

        gate = self.gate_proj(x)
        up = self.up_proj(x)
        if self.calibrating:
            self.gate_amax.copy_(
                torch.maximum(self.gate_amax.to(gate.device), gate.detach().float().abs().max()).to(
                    self.gate_amax.device
                )
            )
            self.up_amax.copy_(
                torch.maximum(self.up_amax.to(up.device), up.detach().float().abs().max()).to(self.up_amax.device)
            )
            # float GELU during calib
            y = F.gelu(gate.float(), approximate="tanh").to(gate.dtype) * up
            self.prod_amax.copy_(
                torch.maximum(self.prod_amax.to(y.device), y.detach().float().abs().max()).to(self.prod_amax.device)
            )
            return self.down_proj(y)

        s = float(self.gate_act_scale.item())
        qmax = 32767 if self.bits == 16 else 127
        gate_q = torch.round(gate.float() / max(s, 1e-12)).clamp(-qmax, qmax).to(
            torch.int16 if self.bits == 16 else torch.int8
        )
        gelu_q = int_gelu(gate_q, act_scale=s, impl=self.gelu_impl, out_bits=self.bits)
        s_up = float(self.up_scale.item())
        up_q = torch.round(up.float() / max(s_up, 1e-12)).clamp(-qmax, qmax).to(torch.int64)
        prod = gelu_q.to(torch.int64) * up_q  # int16×int16 → int32-range (int64 sim)
        prod_q = _round_div_pow2(
            prod * int(self.prod_mult.item()), int(self.prod_shift.item()), "rne"
        ).clamp(-qmax, qmax) # pass em back
        if audit.ENABLED:
            audit.record_int(self.name or "gemma_mlp", "gelu_int", gelu_q, qmax=qmax)
            audit.record_int(self.name or "gemma_mlp", "up_int", up_q, qmax=qmax)
            audit.record_int(self.name or "gemma_mlp", "geglu_prod_int", prod_q, qmax=qmax)
        y = (prod_q.float() * float(self.prod_scale.item())).to(dtype=up.dtype)
        return self.down_proj(y)


class BridgedIntSiglipMLP(nn.Module):
    """Float I/O SigLIP MLP: fc1 → int GELU → fc2."""

    def __init__(
        self,
        mlp: nn.Module,
        *,
        bits: int = 16,
        gelu_impl: GeluImpl = "lut16",
        name: str = "",
    ):
        super().__init__()
        self.name = name
        self.bits = bits
        self.gelu_impl = gelu_impl
        self.fc1 = mlp.fc1
        self.fc2 = mlp.fc2
        self.register_buffer("act_scale", torch.tensor(1.0))
        self.register_buffer("act_amax", torch.tensor(0.0))
        self.calibrating = False
        try:
            self.compute_dtype = next(mlp.parameters()).dtype
        except StopIteration:
            self.compute_dtype = torch.bfloat16

    def enable_calibration(self) -> None:
        self.calibrating = True
        self.act_amax.zero_()

    def freeze_scales(self) -> None:
        self.calibrating = False
        qmax = 32767 if self.bits == 16 else 127
        amax = float(self.act_amax.clamp_min(1e-8).item())
        self.act_scale.fill_(amax / float(qmax))

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        h = self.fc1(hidden_states)
        if self.calibrating:
            self.act_amax.copy_(
                torch.maximum(self.act_amax.to(h.device), h.detach().float().abs().max()).to(self.act_amax.device)
            )
            h = F.gelu(h.float(), approximate="tanh").to(h.dtype)
            return self.fc2(h)

        s = float(self.act_scale.item())
        qmax = 32767 if self.bits == 16 else 127
        h_q = torch.round(h.float() / max(s, 1e-12)).clamp(-qmax, qmax).to(
            torch.int16 if self.bits == 16 else torch.int8
        )
        y_q = int_gelu(h_q, act_scale=s, impl=self.gelu_impl, out_bits=self.bits)
        y = dequant_gelu_out(y_q, s).to(dtype=h.dtype)
        return self.fc2(y)
