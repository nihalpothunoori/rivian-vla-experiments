"""Precision-map graph assembly for RAP1 int-sim (M2+).

M2 scope: replace ``nn.Linear`` / ``nn.Conv2d`` / ``nn.Embedding`` with W16A16
integer kernels. M3 adds integer RMSNorm / LayerNorm via float bridges.
Attention softmax stays float until M4 (``swap_attn``).
"""

from __future__ import annotations

import logging
import math
import types
from dataclasses import dataclass, field
from typing import Literal

import torch
from torch import nn
import torch.nn.functional as F

from openpi.full_graph_quant.int_sim.int_attention import (
    BridgedIntSiglipAttention,
    enable_attn_calibration,
    freeze_attn_scales,
    patch_dual_stream_integer_attention,
)
from openpi.full_graph_quant.int_sim.int_conv import IntConv2d
from openpi.full_graph_quant.int_sim import int_attention, int_boundary
from openpi.full_graph_quant.int_sim.int_embedding import IntEmbedding
from openpi.full_graph_quant.int_sim.int_euler import IntFlowEuler, int_sample_actions
from openpi.full_graph_quant.int_sim.int_residual import (
    enable_residual_calibration,
    freeze_residual_scales,
    patch_integer_residuals,
)
from openpi.full_graph_quant.int_sim.int_rope import (
    enable_rope_calibration,
    freeze_rope_scales,
    patch_integer_rope,
)
from openpi.full_graph_quant.int_sim.int_gelu import BridgedIntGemmaMLP, BridgedIntSiglipMLP
from openpi.full_graph_quant.int_sim.int_norms import (
    int_layernorm_core64,
    int_rmsnorm_core64,
    norm_dequant_scale,
)
from openpi.full_graph_quant.int_sim.requant import (
    RoundingMode,
    _round_div_pow2,
    decompose_scale_ratio,
    requantize_per_channel,
)

LOGGER = logging.getLogger("full_graph_quant.int_sim.graph_builder")

# w8a16 = int8 weights on an int16 activation path (weight-only int8).
Precision = Literal["w16a16", "w8a8", "w8a16"]


@dataclass
class GraphOptions:
    """Which parts of the graph to swap, and at what width.
    
    precision_map overrides default_precision per module name; residual_stream_dtype and
    integer_rope are the STRICT glue (both on for every shipped model). The swap_* flags
    exist because the graph was built up one milestone at a time and are all True in
    production.
    """
    precision_map: dict[str, Precision] = field(default_factory=dict)
    default_precision: Precision = "w16a16"
    residual_stream_dtype: Literal["int16", "int8", "float"] = "float"
    rounding_mode: RoundingMode = "rne"
    integer_flow_euler: bool = False
    # Strict-glue milestone: integer RoPE (int16 sin/cos LUT semantics) and
    # int16 residual stream (set residual_stream_dtype="int16").
    integer_rope: bool = False
    # M2: only swap linears/conv/emb; leave norms/attn/act float.
    swap_linears: bool = True
    swap_conv_emb: bool = True
    swap_norms: bool = False
    swap_attn: bool = False
    swap_mlp_act: bool = False
    gelu_impl: Literal["lut16", "ibert_poly", "float_ref"] = "lut16"
    # 2026-08-03: per-output-channel symmetric weight scales for BridgedIntLinear
    # (weight_scale shape (out_features,), dequant broadcasts over N).
    # REVERTED TO PER-TENSOR (default False) later the same day on user/hardware
    # directive: the RAP1 NNE exposes one scale per weight tensor, so per-channel
    # is not deployable. This also restores the granularity under which every
    # int16 result on disk was actually measured (strict corr 0.999154 / LIBERO-90
    # 27.2%, hybrid corr 0.97405 / 13.9%). The brief per-channel experiment
    # measured hybrid 0.97405 -> 0.97585 and strict 0.999154 -> 0.99909; set True
    # to reproduce it.
    per_channel_weights: bool = False
    # Quantize Linear biases the way integer hardware does: fold each bias onto the
    # accumulator grid once at freeze time (bias_acc = round(bias / (s_x * s_w)), int32)
    # and add it BEFORE the output rescale, instead of adding the float bias afterwards.
    # On by default since 2026-09-25. Every number published BEFORE that (27.2% / 20.0%,
    # the goldens) used a float bias added after the rescale; set False to reproduce them.
    quantize_bias: bool = True
    # Concatenate the image and language prefix embeddings as ONE int16 tensor: both are
    # requantized onto the prefix:0 residual site's scale before the cat (int_boundary).
    # Default False keeps the float concat, so every on-disk result is unchanged.
    prefix_embed_single_grid: bool = False
    # Same idea for the attention output: each head's PV result is requantised onto its
    # o_proj's input scale before the heads are merged, so [B, S, H*D] is one int16 tensor
    # (int_attention._merge_heads_on_grid). Default False: o_proj requantises the merge.
    attn_out_single_grid: bool = False
    # Output grid of the softmax black box (2**bits - 1 codes). 16 everywhere shipped; 8 makes
    # the probabilities an int8-width carrier for the all-int8 graph.
    attn_prob_bits: int = 16
    # Static per-channel activation scales (all-int8 study; the device supports per-channel,
    # not per-token): every Linear input (folded into the weight columns, weights re-quantized
    # per output row), every norm-box input (int8 per-channel codes widened onto one grid inside
    # the box) and every residual site (per-channel dyadic requants). Off everywhere shipped.
    per_channel_act: bool = False
    # Linear-input migration strength: channel scale = amax^a / wmax^(1-a) (SmoothQuant form);
    # 1.0 = the full per-channel activation scale, all range moved into the weights.
    per_channel_act_alpha: float = 1.0
    # Dual-stream (VLM + expert) attention core Q/K/V width. None = follow default_precision.
    # The mixed-precision int8 study sets 16 with default w8a8 to keep only the core wide.
    dual_attn_bits: int | None = None


def _bits_for(precision: Precision) -> int:
    """Activation width (every non-weight carrier: inputs, norm/attn/MLP-box I/O)."""
    return 8 if precision == "w8a8" else 16


def _wbits_for(precision: Precision) -> int:
    """Weight width."""
    return 16 if precision == "w16a16" else 8


def _integer_residual(options) -> bool:
    """True when the residual stream is an integer carrier (int16 strict, or int8)."""
    return getattr(options, "residual_stream_dtype", "float") in ("int16", "int8")


def _glue_bits(options) -> int:
    """Width of the strict glue: residual stream, RoPE I/O, boundary tables, Euler velocity
    and the attention logits / head merge all follow the residual carrier."""
    return 8 if getattr(options, "residual_stream_dtype", "float") == "int8" else 16


def _out_dtype_for(precision: Precision) -> str:
    return "int8" if precision == "w8a8" else "int16"


def quantize_symmetric_weight(weight: torch.Tensor, bits: int) -> tuple[torch.Tensor, float]:
    """Per-tensor symmetric weight quantization. Returns (codes, scale) with
    weight ~= codes * scale; scale = amax / qmax, so zero maps to zero exactly.
    """
    #takes in layers weight matrix, and required bit width
    qmax = 32767 if bits == 16 else 127
    w = weight.detach().float().cpu() #moves copy of weights to cpu
    amax = float(w.abs().max().clamp_min(1e-8).item())#find non-zero max
    scale = amax / float(qmax)#calculate scale
    w_q = torch.round(w / scale).clamp(-qmax, qmax).to(torch.int16 if bits == 16 else torch.int8) #calculate new rounded weights
    return w_q, scale #return weights and scale


def quantize_symmetric_weight_per_channel(weight: torch.Tensor, bits: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-output-channel symmetric weight quant: scale shape (out_features,)."""
    qmax = 32767 if bits == 16 else 127
    w = weight.detach().float().cpu()
    amax = w.abs().amax(dim=1).clamp_min(1e-8)
    scale = amax / float(qmax)  # (out,)
    w_q = torch.round(w / scale[:, None]).clamp(-qmax, qmax).to(torch.int16 if bits == 16 else torch.int8)
    return w_q, scale




def _norm_input_q(x: torch.Tensor, static_scale: float, bits: int, chan_scale: torch.Tensor | None = None):
    """Norm input codes and their scale: static per-tensor, or static per-channel."""
    if chan_scale is not None:
        # int8 per-channel codes at the box boundary; inside the box each channel is multiplied
        # onto one common grid s0 (int64), so the sum of squares sees consistent units.
        # s0 = max scale / 2**15 keeps codes <= 127 * 2**15 and the row sum well inside int64.
        qmax = 32767 if bits == 16 else 127
        cs = chan_scale.to(device=x.device, dtype=torch.float32)
        x_q = torch.round(x.float() / cs).clamp(-qmax, qmax)
        s0 = float(cs.max()) / float(1 << 15)
        x_w = torch.round(x_q * (cs / s0)).to(torch.int64)
        return x_w, s0
    return quantize_activation(x, static_scale, bits), static_scale


def quantize_activation(x: torch.Tensor, scale: float, bits: int) -> torch.Tensor:
    """Quantize an activation onto a frozen grid. scale comes from calibration and is never
    derived from x -- that would be dynamic quantization, which no model here uses.
    """
    qmax = 32767 if bits == 16 else 127
    s = max(float(scale), 1e-12)
    return torch.round(x.float() / s).clamp(-qmax, qmax).to(torch.int16 if bits == 16 else torch.int8)


def _norm_conv2d_geom(conv: nn.Conv2d) -> tuple[tuple[int, int], tuple[int, int], tuple[int, int]]:
    """Normalize stride/padding/dilation to int pairs (HF may use padding='valid')."""

    def as_pair(v, default: int = 0) -> tuple[int, int]:
        if isinstance(v, int):
            return (v, v)
        if isinstance(v, (tuple, list)) and len(v) == 2 and all(isinstance(x, int) for x in v):
            return (int(v[0]), int(v[1]))
        return (default, default)

    stride = as_pair(conv.stride, 1)
    dilation = as_pair(conv.dilation, 1)
    pad = conv.padding
    if isinstance(pad, str):
        pl = pad.lower()
        if pl in ("valid", "none"):
            padding = (0, 0)
        elif pl == "same":
            kh, kw = (
                conv.kernel_size
                if isinstance(conv.kernel_size, tuple)
                else (conv.kernel_size, conv.kernel_size)
            )
            padding = (int(kh) // 2, int(kw) // 2)
        else:
            raise ValueError(f"unsupported padding string {pad!r}")
    else:
        padding = as_pair(pad, 0)
    return stride, padding, dilation


class BridgedIntLinear(nn.Module): # for each target build a new object of int class
#replaces in 750

    def __init__(
        self,
        linear: nn.Linear,# constructor takes in linear layer
        *,
        precision: Precision = "w16a16",
        act_scale: float = 1.0,
        rounding: RoundingMode = "rne",
        name: str = "",
        per_channel: bool = True,
        quantize_bias: bool = False,
        per_channel_act: bool = False,
        act_alpha: float = 1.0,
    ):
        super().__init__()
        bits = _bits_for(precision)
        self.bits = bits
        self.w_bits = _wbits_for(precision)
        self.name = name
        self.precision = precision
        self.rounding = rounding
        # A per-channel input scale is folded into the weight columns, so the re-quantized
        # weight needs per-row scales.
        self.per_channel = bool(per_channel) or bool(per_channel_act)
        self.per_channel_act = bool(per_channel_act)
        self.act_alpha = float(act_alpha)
        self.compute_dtype = linear.weight.dtype if linear.weight.is_floating_point else torch.bfloat16
        self.in_features = linear.in_features #features of linear layer
        self.out_features = linear.out_features
        if self.per_channel:
            # weight_scale shape (out_features,); dequant broadcasts over N.
            w_q, w_scale_t = quantize_symmetric_weight_per_channel(linear.weight, self.w_bits)
            self.register_buffer("weight_q", w_q)
            self.register_buffer("weight_scale", w_scale_t.to(torch.float32))
        else: # per tensor scales
            w_q, w_scale = quantize_symmetric_weight(linear.weight, self.w_bits) #passes it thru to quantize
            self.register_buffer("weight_q", w_q)
            self.register_buffer("weight_scale", torch.tensor(float(w_scale), dtype=torch.float32))
        self.register_buffer("act_scale", torch.tensor(float(act_scale), dtype=torch.float32))
        self.register_buffer("act_amax", torch.tensor(0.0, dtype=torch.float32))
        if self.per_channel_act:
            # act_chan: the per-input-channel divisor applied before the per-tensor act_scale.
            self.register_buffer("act_chan", torch.ones(self.in_features, dtype=torch.float32))
            self.register_buffer("act_amax_c", torch.zeros(self.in_features, dtype=torch.float32))
            # FP weight kept (host, not state) until freeze re-quantizes W * diag(act_chan).
            self._w_fp = linear.weight.detach().to("cpu", torch.bfloat16).clone()
        self.calibrating = False
        if linear.bias is not None:
            self.register_buffer("bias", linear.bias.detach().float().cpu())
            self.has_bias = True
        else:
            self.has_bias = False
            self.register_buffer("bias", torch.zeros(0))
        self.quantize_bias = bool(quantize_bias) and self.has_bias
        if self.quantize_bias:
            self.register_buffer("bias_acc", torch.zeros(self.out_features, dtype=torch.int32)) #holds place
        self._scale_out = None
    def _w_scale_col(self) -> torch.Tensor:
        """weight_scale broadcastable against weight_q (out, in)."""
        ws = self.weight_scale.to(self.weight_q.device)
        return ws.view(-1, 1) if ws.ndim == 1 else ws

    @property
    def weight(self) -> torch.Tensor:
        """Dequantized weight; dtype matches original so HF dtype casts stay consistent."""
        return (self.weight_q.float() * self._w_scale_col()).to(self.compute_dtype)

    def enable_calibration(self) -> None: #records for activation scales
        """Start recording act_amax. Zeroes it so a second pass cannot inherit a stale max."""
        self.calibrating = True
        self.act_amax.zero_()

    def freeze_scales(self) -> None:
        """Turn the observed act_amax into the frozen act_scale. Irreversible without recalibrating."""
        #freezes abs max scales
        self.calibrating = False
        qmax = 32767 if self.bits == 16 else 127
        amax = float(self.act_amax.clamp_min(1e-8).item())
        self.act_scale.fill_(amax / float(qmax))
        if self.per_channel_act:
            self._freeze_per_channel_act(qmax)
        if self.quantize_bias: #bias scales
            # because the scale of the matmul pre-bias is s_x*s_w, we want bias to have that same scale
            # so we initialize it the same time we find the activation scale
            acc_scale = (self.act_scale * self.weight_scale).to(torch.float64).cpu()
            codes = torch.round(self.bias.to(torch.float64).cpu() / acc_scale) #scaled bias calculated
            lim = float(2**31 - 1)
            n_sat = int((codes.abs() > lim).sum()) #clamps it
            if n_sat:
                LOGGER.warning("%s: %d bias entries saturate int32 on the accumulator grid", self.name, n_sat)
            self.bias_acc.copy_(codes.clamp(-lim, lim).to(torch.int32)) #store as int32 and write to register

    @torch.no_grad()
    def _freeze_per_channel_act(self, qmax: int) -> None:
        """x = x_q * act_chan * act_scale, so y = x_q @ (W * act_chan)^T * act_scale: fold the
        channel scale into the weight columns and re-quantize per output row."""
        w = self._w_fp.to(self.weight_q.device, torch.float32)
        a = self.act_amax_c.to(w.device).clamp_min(1e-5)
        if self.act_alpha >= 1.0:
            m = a
        else:
            wmax = w.abs().amax(0).clamp_min(1e-5)
            m = (a**self.act_alpha / wmax ** (1.0 - self.act_alpha)).clamp_min(1e-5)
        self.act_chan.copy_(m)
        self.act_scale.fill_(float((a / m).max()) / float(qmax))
        w_q, w_s = quantize_symmetric_weight_per_channel(w * m.view(1, -1), self.w_bits)
        self.weight_q.copy_(w_q.to(self.weight_q.device))
        self.weight_scale.copy_(w_s.to(self.weight_scale.device, torch.float32))
        del self._w_fp

    def forward(self, x: torch.Tensor) -> torch.Tensor: #runs every time the layer is called; calibrating branch only during calibration
        """Float in, float out. While calibrating, runs a dequantized-weight GEMM and records the
        input amax; once frozen, quantizes x and does the integer GEMM.
        """
        shape = x.shape
        x2 = x.float().reshape(-1, self.in_features)
        if self.calibrating:
            self.act_amax.copy_(torch.maximum(self.act_amax.to(x2.device), x2.detach().abs().max()).to(self.act_amax.device))
            if self.per_channel_act:
                self.act_amax_c.copy_(torch.maximum(self.act_amax_c.to(x2.device), x2.detach().abs().amax(0)).to(self.act_amax_c.device))
            ws = self.weight_scale.to(x2.device)
            w = self.weight_q.to(x2.device).float() * (ws.view(-1, 1) if ws.ndim == 1 else ws)
            y = F.linear(x2, w, self.bias.to(x2.device) if self.has_bias else None)
            return y.reshape(*shape[:-1], self.out_features).to(dtype=self.compute_dtype)

        s_x = float(self.act_scale.item())
        if self.per_channel_act:
            x2 = x2 / self.act_chan.to(x2.device)  # per-channel grid: x_q = round(x / (chan * s_x))
        x_q = quantize_activation(x2, s_x, self.bits) # convert input to int16
        #s_x: x_q = round(x / s_x).clamp(±32767)
        from openpi.full_graph_quant.int_sim import audit

        if audit.ENABLED:
            qm = 32767 if self.bits == 16 else 127
            audit.record_int(self.name or "linear", "x_int", x_q, qmax=qm)
            audit.record_int(self.name or "linear", "weight_int", self.weight_q, qmax=32767 if self.w_bits == 16 else 127)
        w_q = self.weight_q.to(x_q.device).float() # converts int 16 weights to float for multiplication
        
        #integer inputs turned into float * float weights
        #then multiplies by s_x × s_w
        acc = torch.matmul(x_q.float(), w_q.transpose(0, 1)) # accumulator
        if self.quantize_bias:
            # integer bias added in the accumulator, before the rescale (hardware order)
            if audit.ENABLED:
                audit.record_int(self.name or "linear", "bias_acc", self.bias_acc, qmax=2**31 - 1)
            acc = acc + self.bias_acc.to(device=acc.device, dtype=acc.dtype) #add bias to this
        y = acc * (s_x * self.weight_scale.to(x_q.device)) #rescales to float
        if self.has_bias and not self.quantize_bias:
            y = y + self.bias.to(device=y.device)
        return y.reshape(*shape[:-1], self.out_features).to(dtype=self.compute_dtype)



class BridgedIntConv2d(nn.Module):
    """Float in/out wrapper around :class:`IntConv2d`."""

    def __init__(
        self,
        conv: nn.Conv2d,
        *,
        precision: Precision = "w16a16",
        act_scale: float = 1.0,
        rounding: RoundingMode = "rne",
        name: str = "",
    ):
        super().__init__()
        if conv.groups != 1:
            raise NotImplementedError("M2 BridgedIntConv2d requires groups=1")
        bits = _bits_for(precision)
        self.bits = bits
        self.name = name
        self.precision = precision
        self.compute_dtype = conv.weight.dtype if conv.weight.is_floating_point else torch.bfloat16
        w_q, w_scale = quantize_symmetric_weight(conv.weight, _wbits_for(precision))
        stride, padding, dilation = _norm_conv2d_geom(conv)
        self.core = IntConv2d(
            w_q,
            bias_acc=None,
            stride=stride,
            padding=padding,
            dilation=dilation,
            groups=1,
            multiplier=1,
            shift=0,
            out_dtype=_out_dtype_for(precision),
            rounding=rounding,
            accum_dtype=torch.int64,
            name=name,
        )
        # We dequant in float bridge; core requant is identity (m=1,s=0) then scale outside.
        self.register_buffer("weight_scale", torch.tensor(float(w_scale), dtype=torch.float32))
        self.register_buffer("act_scale", torch.tensor(float(act_scale), dtype=torch.float32))
        self.register_buffer("act_amax", torch.tensor(0.0, dtype=torch.float32))
        self.calibrating = False
        if conv.bias is not None:
            self.register_buffer("bias", conv.bias.detach().float().cpu())
            self.has_bias = True
        else:
            self.has_bias = False
            self.register_buffer("bias", torch.zeros(0))

    @property
    def weight(self) -> torch.Tensor:
        # HF SigLIP reads ``patch_embedding.weight.dtype`` for input cast — keep original dtype.
        """Dequantized float weight (weight_q * weight_scale) -- what a stock Conv2d would hold."""
        return (self.core.weight_q.float() * self.weight_scale.to(self.core.weight_q.device)).to(
            self.compute_dtype
        )

    @property
    def stride(self):
        return self.core.stride

    @property
    def padding(self):
        return self.core.padding

    @property
    def dilation(self):
        return self.core.dilation

    @property
    def groups(self):
        return 1

    def enable_calibration(self) -> None:
        """Start recording act_amax."""
        self.calibrating = True
        self.act_amax.zero_()

    def freeze_scales(self) -> None:
        """Freeze act_scale from the observed amax."""
        self.calibrating = False
        qmax = 32767 if self.bits == 16 else 127
        amax = float(self.act_amax.clamp_min(1e-8).item())
        self.act_scale.fill_(amax / float(qmax))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Float in, float out; integer conv once scales are frozen. Runs as a float conv over
        quantized values on GPU because CUDA has no int64 im2col GEMM.
        """
        if self.calibrating:
            self.act_amax.copy_(
                torch.maximum(self.act_amax.to(x.device), x.detach().float().abs().max()).to(self.act_amax.device)
            )
            w = self.core.weight_q.to(x.device).float() * self.weight_scale.to(x.device)
            bias = self.bias.to(x.device) if self.has_bias else None
            y = F.conv2d(
                x.float(),
                w,
                bias,
                self.core.stride,
                self.core.padding,
                self.core.dilation,
                1,
            )
            return y.to(dtype=self.compute_dtype)

        s_x = float(self.act_scale.item())
        x_q = quantize_activation(x, s_x, self.bits)
        # Fast M2 bridge: quantized float conv on GPU (avoid CPU int64 im2col GEMM).
        w = self.core.weight_q.to(device=x.device, dtype=torch.float32)
        y = F.conv2d(
            x_q.float(),
            w,
            None,
            self.core.stride,
            self.core.padding,
            self.core.dilation,
            1,
        ) * (s_x * float(self.weight_scale.item()))
        if self.has_bias:
            y = y + self.bias.to(device=y.device).reshape(1, -1, 1, 1)
        return y.to(dtype=self.compute_dtype)


class BridgedIntEmbedding(nn.Module):
    """Float out embedding: integer table gather → dequant."""

    def __init__(
        self,
        emb: nn.Embedding,
        *,
        precision: Precision = "w16a16",
        rounding: RoundingMode = "rne",
        name: str = "",
        embed_scale: float = 1.0,
    ):
        super().__init__()
        bits = _bits_for(precision)
        self.compute_dtype = emb.weight.dtype if emb.weight.is_floating_point else torch.bfloat16
        w_q, w_scale = quantize_symmetric_weight(emb.weight, _wbits_for(precision))
        self.core = IntEmbedding(w_q, multiplier=1, shift=0, out_dtype=_out_dtype_for(precision), name=name)
        # Fold a static output multiplier (e.g. Gemma's sqrt(dim) embedding scale)
        # into the dequant constant: out = code * (weight_scale * embed_scale) is a
        # single integer dequant, matching the device's folded requant. Paired with
        # the strict embed_prefix patch that drops the external float multiply.
        self.register_buffer("weight_scale", torch.tensor(float(w_scale), dtype=torch.float32))
        self.register_buffer("embed_scale", torch.tensor(float(embed_scale), dtype=torch.float32))
        self.name = name
        self.num_embeddings = emb.num_embeddings
        self.embedding_dim = emb.embedding_dim
    @property
    def _eff_scale(self) -> torch.Tensor:
        """weight_scale folded with embed_scale: a gathered row dequantizes in one multiply."""
        return self.weight_scale * self.embed_scale

    @property
    def weight(self) -> torch.Tensor:
        """Dequantized float table (weight_q * weight_scale), without the embed_scale folding."""
        return (self.core.weight_q.float() * self.weight_scale.to(self.core.weight_q.device)).to(
            self.compute_dtype
        )

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Gather integer rows, then dequantize through the folded scale."""
        from openpi.full_graph_quant.int_sim import audit

        rows = self.core(input_ids)
        s_eff = self._eff_scale.to(rows.device)
        out = rows.float() * s_eff
        if audit.ENABLED:
            # Codes on the (weight_scale*embed_scale) grid. Residual is 0 in exact arithmetic;
            # measured it is ~2**-9 because the fp32 divide cannot round-trip a 2**15 code
            # (32767 * 2**-24). That is the check's own ulp, not float leakage.
            audit.record_grid(self.name or "embedding", "dequant_grid", out, s_eff, qmax=self.core.weight_q.abs().max().item() or 1)
        return out.to(self.compute_dtype)


def _is_gemma_rmsnorm(mod: nn.Module) -> bool:
    return type(mod).__name__ == "GemmaRMSNorm"


def _chan_init(mod: nn.Module, dim: int, enabled: bool) -> None:
    """Per-channel input-scale buffers for a norm box (GraphOptions.per_channel_act)."""
    mod.per_channel_act = bool(enabled)
    if enabled:
        mod.register_buffer("act_amax_c", torch.zeros(dim, dtype=torch.float32))
        mod.register_buffer("act_scale_c", torch.ones(dim, dtype=torch.float32))


def _chan_observe(mod: nn.Module, x: torch.Tensor) -> None:
    if mod.per_channel_act:
        a = x.detach().float().abs().reshape(-1, x.shape[-1]).amax(0)
        mod.act_amax_c.copy_(torch.maximum(mod.act_amax_c.to(a.device), a).to(mod.act_amax_c.device))


def _chan_freeze(mod: nn.Module, qmax: float) -> None:
    if mod.per_channel_act:
        mod.act_scale_c.copy_(mod.act_amax_c.clamp_min(1e-8) / qmax)


class BridgedIntRMSNorm(nn.Module):
    """Integer RMS core + integer affine; preserves Gemma ``(x, gate)`` API.

    Strict-glue semantics: the core's int64 output (fixed dyadic grid) is
    either (a) static path — per-channel dyadic requant that FOLDS ``1+w``
    into the multiplier (blueprint §3.2 "fold gamma into requant"), or
    (b) adaRMS path — requant to an int16 ``normed`` grid, integer multiply
    with the int16-quantized dynamic ``1+scale``, dyadic requant, integer add
    of the int16-quantized ``shift`` on the output grid.
    """

    def __init__(
        self,
        rms: nn.Module,
        *,
        precision: Precision = "w16a16",
        act_scale: float = 1.0,
        rounding: RoundingMode = "rne",
        name: str = "",
        per_channel_act: bool = False,
    ):
        super().__init__()
        bits = _bits_for(precision)
        self.bits = bits
        self.name = name
        self.precision = precision
        self.rounding = rounding
        self.eps = float(rms.eps)
        self.dim = int(rms.dim)
        _chan_init(self, self.dim, per_channel_act)
        self.cond_dim = rms.cond_dim
        self.compute_dtype = torch.bfloat16
        if getattr(rms, "dense", None) is not None:
            self.dense = rms.dense
        else:
            self.dense = None
            self.weight = rms.weight
        self.register_buffer("act_scale", torch.tensor(float(act_scale), dtype=torch.float32))
        self.register_buffer("act_amax", torch.tensor(0.0, dtype=torch.float32))
        for slot in ("out", "normed", "ms", "shift"):
            self.register_buffer(f"{slot}_amax", torch.tensor(0.0, dtype=torch.float32))
            self.register_buffer(f"{slot}_scale", torch.tensor(1.0, dtype=torch.float32))
        # Static path: per-channel dyadic fold of (1+w); dynamic path: scalar dyadics.
        self.register_buffer("fold_mult", torch.ones(self.dim, dtype=torch.int64))
        self.register_buffer("fold_shift", torch.zeros(self.dim, dtype=torch.int64))
        self.register_buffer("fold_sign", torch.ones(self.dim, dtype=torch.int64))
        self.register_buffer("normed_mult", torch.tensor(1, dtype=torch.int64))
        self.register_buffer("normed_shift", torch.tensor(0, dtype=torch.int64))
        self.register_buffer("mod_mult", torch.tensor(1, dtype=torch.int64))
        self.register_buffer("mod_shift", torch.tensor(0, dtype=torch.int64))
        self.calibrating = False

    def enable_calibration(self) -> None:
        """Start recording all five amax slots (in, out, normed, ms, shift). All are needed:
        freezing without a calibration pass leaves degenerate scales.
        """
        self.calibrating = True
        self.act_amax.zero_()
        if self.per_channel_act:
            self.act_amax_c.zero_()
        for slot in ("out", "normed", "ms", "shift"):
            getattr(self, f"{slot}_amax").zero_()

    def _upd(self, slot: str, t: torch.Tensor) -> None:
        buf = getattr(self, f"{slot}_amax")
        buf.copy_(torch.maximum(buf.to(t.device), t.detach().float().abs().max()).to(buf.device))

    def freeze_scales(self) -> None:
        """Freeze every slot's scale and precompute the dyadic folds -- gamma into a per-channel
        (multiplier, shift) pair, beta onto the output grid.
        """
        self.calibrating = False
        qmax = float(32767 if self.bits == 16 else 127)
        self.act_scale.fill_(float(self.act_amax.clamp_min(1e-8).item()) / qmax)
        _chan_freeze(self, qmax)
        for slot in ("out", "normed", "ms", "shift"):
            getattr(self, f"{slot}_scale").fill_(
                float(getattr(self, f"{slot}_amax").clamp_min(1e-8).item()) / qmax
            )
        s_core = norm_dequant_scale(self.dim)
        s_out = float(self.out_scale.item())
        if self.dense is None:
            a = (1.0 + self.weight.detach().float().cpu())
            self.fold_sign.copy_(torch.where(a >= 0, 1, -1).to(torch.int64))
            for c in range(self.dim):
                m, n = decompose_scale_ratio(max(s_core * abs(float(a[c])) / s_out, 1e-30))
                self.fold_mult[c] = m
                self.fold_shift[c] = n
        else:
            m, n = decompose_scale_ratio(s_core / float(self.normed_scale.item()))
            self.normed_mult.fill_(m)
            self.normed_shift.fill_(n)
            m, n = decompose_scale_ratio(
                float(self.normed_scale.item()) * float(self.ms_scale.item()) / s_out
            )
            self.mod_mult.fill_(m)
            self.mod_shift.fill_(n)

    def _x_q(self, x: torch.Tensor):
        from openpi.full_graph_quant.int_sim import audit

        x_q, s = _norm_input_q(
            x, float(self.act_scale.item()), self.bits, self.act_scale_c if self.per_channel_act else None
        )
        if audit.ENABLED:
            audit.record_int(self.name or "rmsnorm", "x_int", x_q, qmax=32767 if self.bits == 16 else 127)
        return x_q, s

    def _core64(self, x: torch.Tensor) -> torch.Tensor:
        """The integer core (sum of squares, sqrt, divide): int64 on the Q30 grid, before any affine fold."""
        x_q, s = self._x_q(x)
        return int_rmsnorm_core64(x_q, eps=self.eps, act_scale=s, hidden_size=self.dim)

    def forward(self, x: torch.Tensor, cond=None):
        """cond is the adaRMS timestep conditioning; when present the modulation is quantized to
        int16 rather than applied in float.
        """
        from openpi.full_graph_quant.int_sim import audit

        dtype = x.dtype
        qmax = 32767 if self.bits == 16 else 127
        if self.calibrating:
            self.act_amax.copy_(
                torch.maximum(self.act_amax.to(x.device), x.detach().float().abs().max()).to(self.act_amax.device)
            )
            _chan_observe(self, x)
            var = torch.mean(torch.square(x.float()), dim=-1, keepdim=True)
            normed = (x.float() * torch.rsqrt(var + self.eps))
            self._upd("normed", normed)

        if cond is None or self.dense is None: #adarms here
            if self.calibrating:
                out = normed * (1.0 + self.weight.float())
                self._upd("out", out)
                return out.to(dtype), None
            # (1+w) folded into the per-channel dyadic requant of the Q30 core output
            y64 = self._core64(x.float())
            y64 = y64 * self.fold_sign.to(y64.device)
            out_q = requantize_per_channel(
                y64,
                self.fold_mult.to(y64.device),
                self.fold_shift.to(y64.device),
                out_dtype=_out_dtype_for(self.precision),
                rounding=self.rounding,
            )
            if audit.ENABLED:
                audit.record_int(self.name or "rmsnorm", "out_int", out_q, qmax=qmax)
            return (out_q.float() * float(self.out_scale.item())).to(dtype), None

        if cond.shape[-1] != self.cond_dim:
            raise ValueError(f"Expected cond dimension {self.cond_dim}, got {cond.shape[-1]}")
        modulation = self.dense(cond)
        if len(x.shape) == 3:
            modulation = modulation.unsqueeze(1)
        scale, shift, gate = torch.chunk(modulation, 3, dim=-1)
        if self.calibrating:
            self._upd("ms", 1 + scale.float())
            self._upd("shift", shift.float())
            out = normed * (1 + scale.to(torch.float32)) + shift.to(torch.float32)
            self._upd("out", out)
            return out.to(dtype), gate.to(dtype)
        #y, bias, c
        #(x/root(x))*y+c

        # x / rms(x) from the integer core, requantised onto the int16 ``normed`` grid
        y64 = self._core64(x.float())
        normed_q = _round_div_pow2(y64 * int(self.normed_mult.item()), int(self.normed_shift.item()), self.rounding)
        normed_q = normed_q.clamp(-qmax, qmax)
        s_ms = float(self.ms_scale.item())
        ms_q = torch.round((1 + scale.float()) / s_ms).clamp(-qmax, qmax).to(torch.int64)
        prod = normed_q * ms_q  # int16×int16 → int32-range (int64 sim)
        prod_q = _round_div_pow2(prod * int(self.mod_mult.item()), int(self.mod_shift.item()), self.rounding)
        s_out = float(self.out_scale.item())
        shift_q = torch.round(shift.float() / s_out).clamp(-qmax, qmax).to(torch.int64)
        out_q = (prod_q + shift_q).clamp(-qmax, qmax)
        #normed*gamma
        if audit.ENABLED:
            audit.record_int(self.name or "rmsnorm", "adarms_mod_int", ms_q, qmax=qmax)
            audit.record_int(self.name or "rmsnorm", "out_int", out_q, qmax=qmax)
        return (out_q.float() * s_out).to(dtype), gate.to(dtype)


class BridgedIntLayerNorm(nn.Module):
    """Float bridge around the integer LayerNorm core; gamma folded into the requant, beta added on the out grid."""

    def __init__(
        self,
        ln: nn.LayerNorm,
        *,
        precision: Precision = "w16a16",
        act_scale: float = 1.0,
        rounding: RoundingMode = "rne",
        name: str = "",
        per_channel_act: bool = False,
    ):
        super().__init__()
        bits = _bits_for(precision)
        self.bits = bits
        self.name = name
        self.precision = precision
        self.rounding = rounding
        self.eps = float(ln.eps)
        self.normalized_shape = ln.normalized_shape
        if isinstance(self.normalized_shape, int):
            hidden = self.normalized_shape
        else:
            hidden = int(self.normalized_shape[-1])
        self.hidden_size = hidden
        self.elementwise_affine = ln.elementwise_affine
        self.compute_dtype = ln.weight.dtype if ln.elementwise_affine else torch.bfloat16
        if ln.elementwise_affine:
            self.weight = ln.weight
            self.bias = ln.bias
        self.register_buffer("act_scale", torch.tensor(float(act_scale), dtype=torch.float32))
        self.register_buffer("act_amax", torch.tensor(0.0, dtype=torch.float32))
        self.register_buffer("out_amax", torch.tensor(0.0, dtype=torch.float32))
        self.register_buffer("out_scale", torch.tensor(1.0, dtype=torch.float32))
        self.register_buffer("fold_mult", torch.ones(self.hidden_size, dtype=torch.int64))
        self.register_buffer("fold_shift", torch.zeros(self.hidden_size, dtype=torch.int64))
        self.register_buffer("fold_sign", torch.ones(self.hidden_size, dtype=torch.int64))
        self.register_buffer("beta_q", torch.zeros(self.hidden_size, dtype=torch.int64))
        _chan_init(self, self.hidden_size, per_channel_act)
        self.calibrating = False

    def enable_calibration(self) -> None:
        """Start recording the input and output amax."""
        self.calibrating = True
        self.act_amax.zero_()
        self.out_amax.zero_()
        if self.per_channel_act:
            self.act_amax_c.zero_()

    def freeze_scales(self) -> None:
        """Freeze both scales; fold gamma into a per-channel dyadic multiplier and beta into beta_q."""
        self.calibrating = False
        qmax = float(32767 if self.bits == 16 else 127)
        self.act_scale.fill_(float(self.act_amax.clamp_min(1e-8).item()) / qmax)
        _chan_freeze(self, qmax)
        self.out_scale.fill_(float(self.out_amax.clamp_min(1e-8).item()) / qmax)
        s_core = norm_dequant_scale(self.hidden_size)
        s_out = float(self.out_scale.item())
        gamma = (
            self.weight.detach().float().cpu()
            if self.elementwise_affine
            else torch.ones(self.hidden_size)
        )
        self.fold_sign.copy_(torch.where(gamma >= 0, 1, -1).to(torch.int64))
        for c in range(self.hidden_size):
            m, n = decompose_scale_ratio(max(s_core * abs(float(gamma[c])) / s_out, 1e-30))
            self.fold_mult[c] = m
            self.fold_shift[c] = n
        if self.elementwise_affine:
            self.beta_q.copy_(
                torch.round(self.bias.detach().float().cpu() / s_out).clamp(-qmax, qmax).to(torch.int64)
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Float in, float out, integer LayerNorm core once frozen."""
        from openpi.full_graph_quant.int_sim import audit

        if self.calibrating:
            self.act_amax.copy_(
                torch.maximum(self.act_amax.to(x.device), x.detach().float().abs().max()).to(self.act_amax.device)
            )
            _chan_observe(self, x)
            y = F.layer_norm(x.float(), self.normalized_shape, None, None, self.eps)
            if self.elementwise_affine:
                y = y * self.weight.float() + self.bias.float()
            self.out_amax.copy_(
                torch.maximum(self.out_amax.to(y.device), y.detach().abs().max()).to(self.out_amax.device)
            )
            return y.to(dtype=self.compute_dtype if self.elementwise_affine else x.dtype)

        qmax = 32767 if self.bits == 16 else 127
        s_x = float(self.act_scale.item())
        x_q, s_x = _norm_input_q(x.float(), s_x, self.bits, self.act_scale_c if self.per_channel_act else None)
        if audit.ENABLED:
            audit.record_int(self.name or "layernorm", "x_int", x_q, qmax=qmax)
        y64 = int_layernorm_core64(x_q, eps=self.eps, act_scale=s_x, hidden_size=self.hidden_size)
        # gamma folded into the per-channel dyadic requant; beta added on the out grid.
        y64 = y64 * self.fold_sign.to(y64.device)
        out_q = requantize_per_channel(
            y64,
            self.fold_mult.to(y64.device),
            self.fold_shift.to(y64.device),
            out_dtype="int16" if self.bits == 16 else "int8",
            rounding=self.rounding,
        ).to(torch.int64)
        if self.elementwise_affine:
            out_q = (out_q + self.beta_q.to(out_q.device)).clamp(-qmax, qmax)
        if audit.ENABLED:
            audit.record_int(self.name or "layernorm", "out_int", out_q, qmax=qmax)
        y = out_q.float() * float(self.out_scale.item())
        return y.to(dtype=self.compute_dtype if self.elementwise_affine else x.dtype)


def _replace_module(root: nn.Module, name: str, new_mod: nn.Module) -> None: # step3
#go to 889 for the patch swaps
    parts = name.split(".")
    parent = root
    for p in parts[:-1]:
        parent = getattr(parent, p)
    setattr(parent, parts[-1], new_mod) #replaces attribute
    #container classes like bridgetinsiglip attention and bridgedintgemma mlp are buitl after the linears swapped


def _is_siglip_attention(mod: nn.Module) -> bool:
    return type(mod).__name__ == "SiglipAttention"


def _is_gemma_mlp(mod: nn.Module) -> bool:
    return type(mod).__name__ == "GemmaMLP" and hasattr(mod, "gate_proj") and hasattr(mod, "up_proj")


def _is_siglip_mlp(mod: nn.Module) -> bool:
    return type(mod).__name__ == "SiglipMLP" and hasattr(mod, "fc1") and hasattr(mod, "fc2")


def _module_device(mod: nn.Module, fallback: torch.device) -> torch.device:
    try:
        return next(mod.parameters()).device
    except StopIteration:
        try:
            return next(mod.buffers()).device
        except StopIteration:
            return fallback


def apply_int_sim_graph(
    model: nn.Module,
    options: GraphOptions | None = None,
) -> dict:
    """Swap Linear/Conv2d/Embedding (+ optional norms/attn/mlp) for bridged int-sim modules."""
    options = options or GraphOptions()
    report = {
        "linears": 0,
        "convs": 0,
        "embeddings": 0,
        "rms_norms": 0,
        "layer_norms": 0,
        "siglip_attns": 0,
        "gemma_mlps": 0,
        "siglip_mlps": 0,
        "dual_stream_attn_patched": False,
        "integer_flow_euler": False,
        "precision": options.default_precision,
        "gelu_impl": options.gelu_impl if options.swap_mlp_act else None,
    }

    linear_targets: list[tuple[str, nn.Module, str]] = []
    norm_targets: list[tuple[str, nn.Module, str]] = []
    attn_targets: list[tuple[str, nn.Module, str]] = []
    mlp_targets: list[tuple[str, nn.Module, str]] = []
    for name, mod in model.named_modules(): #goes thru modules
    # step 1
    #two mechanisms
    # module swap- object in tree is replaced
    # attribute patch- object stays and call is replaced
    #.  only implemented in 4 small modules
        if not name:
            continue
        prec = options.precision_map.get(name, options.default_precision)
        if options.swap_linears and isinstance(mod, nn.Linear):
            linear_targets.append((name, mod, prec)) #adds linears to targets to swap
            #172 does real sawp
        elif options.swap_conv_emb and isinstance(mod, nn.Conv2d):
            linear_targets.append((name, mod, prec))
        elif options.swap_conv_emb and isinstance(mod, nn.Embedding):
            linear_targets.append((name, mod, prec))
        elif options.swap_norms and _is_gemma_rmsnorm(mod):
            norm_targets.append((name, mod, prec))
        elif options.swap_norms and isinstance(mod, nn.LayerNorm):
            norm_targets.append((name, mod, prec))
        elif options.swap_attn and _is_siglip_attention(mod):
            attn_targets.append((name, mod, prec))
        elif options.swap_mlp_act and _is_gemma_mlp(mod):
            mlp_targets.append((name, mod, prec))
        elif options.swap_mlp_act and _is_siglip_mlp(mod):
            mlp_targets.append((name, mod, prec))

    fallback_dev = next(model.parameters()).device
    # Strict glue: fold Gemma's sqrt(dim) embedding scale into the language
    # embedding dequant (paired with int_boundary's patched embed_prefix).
    strict = options.integer_rope and _integer_residual(options)
    glue_bits = _glue_bits(options)

    for name, mod, prec in linear_targets:#goes thru targets
        dev = next(mod.parameters()).device
        if isinstance(mod, nn.Linear):
            new = BridgedIntLinear(
                mod, precision=prec, rounding=options.rounding_mode, name=name,
                per_channel=options.per_channel_weights, quantize_bias=options.quantize_bias,
                per_channel_act=options.per_channel_act, act_alpha=options.per_channel_act_alpha,
            ).to(dev)
            _replace_module(model, name, new) #replaces
            report["linears"] += 1
        elif isinstance(mod, nn.Conv2d):
            try:
                new = BridgedIntConv2d(mod, precision=prec, rounding=options.rounding_mode, name=name).to(dev)
                _replace_module(model, name, new)
                report["convs"] += 1
            except NotImplementedError:
                LOGGER.warning("skip conv %s (unsupported)", name)
        elif isinstance(mod, nn.Embedding):
            # Only the language token embedding carries Gemma's sqrt(dim) scale.
            es = math.sqrt(float(mod.embedding_dim)) if (strict and name.endswith("language_model.embed_tokens")) else 1.0
            new = BridgedIntEmbedding(
                mod, precision=prec, rounding=options.rounding_mode, name=name, embed_scale=es
            ).to(dev)
            _replace_module(model, name, new)
            report["embeddings"] += 1

    for name, mod, prec in norm_targets:
        ref = model
        for p in name.split("."):
            ref = getattr(ref, p)
        mod = ref
        if _is_gemma_rmsnorm(mod):
            dev = _module_device(mod, fallback_dev)
            new = BridgedIntRMSNorm(
                mod, precision=prec, rounding=options.rounding_mode, name=name,
                per_channel_act=options.per_channel_act,
            ).to(dev)
            _replace_module(model, name, new)
            report["rms_norms"] += 1
        elif isinstance(mod, nn.LayerNorm):
            dev = _module_device(mod, fallback_dev)
            new = BridgedIntLayerNorm(
                mod, precision=prec, rounding=options.rounding_mode, name=name,
                per_channel_act=options.per_channel_act,
            ).to(dev)
            _replace_module(model, name, new)
            report["layer_norms"] += 1

    for name, mod, prec in attn_targets:
        ref = model
        for p in name.split("."):
            ref = getattr(ref, p)
        bits = _bits_for(prec)
        dev = _module_device(ref, fallback_dev)
        new = BridgedIntSiglipAttention(#replace siglip attention
            ref, bits=bits, prob_bits=options.attn_prob_bits, io_bits=glue_bits, name=name
        ).to(dev)#step4

        _replace_module(model, name, new)
        report["siglip_attns"] += 1

    if options.swap_attn:
        # Dual-stream attention core follows default_precision (int16 unless an
        # all-int8 study explicitly sets w8a8); it is a global patch, not a swap.
        dual_bits = options.dual_attn_bits or _bits_for(options.default_precision)
        patch_dual_stream_integer_attention(bits=dual_bits, prob_bits=options.attn_prob_bits, io_bits=glue_bits)
        report["dual_stream_attn_patched"] = True
        report["dual_stream_attn_bits"] = dual_bits
    if options.attn_out_single_grid and not (options.swap_attn and options.swap_linears and _integer_residual(options)):
        raise ValueError(
            "attn_out_single_grid needs swap_attn, swap_linears (o_proj input scale) and "
            "residual_stream_dtype='int16' (its forward wrapper records the VLM/expert row split)"
        )
    int_attention.OUT_SINGLE_GRID = bool(options.attn_out_single_grid)
    if options.attn_out_single_grid and hasattr(model, "paligemma_with_expert"):
        int_attention.register_out_projections(model)
        report["attn_out_single_grid"] = True

    for name, mod, prec in mlp_targets:
        ref = model
        for p in name.split("."):
            ref = getattr(ref, p)
        bits = _bits_for(prec)
        dev = _module_device(ref, fallback_dev)
        if _is_gemma_mlp(ref):
            new = BridgedIntGemmaMLP(ref, bits=bits, gelu_impl=options.gelu_impl, name=name).to(dev)
            _replace_module(model, name, new)
            report["gemma_mlps"] += 1
        elif _is_siglip_mlp(ref):
            new = BridgedIntSiglipMLP(ref, bits=bits, gelu_impl=options.gelu_impl, name=name).to(dev)
            _replace_module(model, name, new)
            report["siglip_mlps"] += 1

    if options.integer_flow_euler:
        model.int_flow_euler = IntFlowEuler(bits=glue_bits, rounding=options.rounding_mode)
        model.sample_actions = types.MethodType(int_sample_actions, model)
        report["integer_flow_euler"] = True

    if options.integer_rope:
        patch_integer_rope(rounding=options.rounding_mode, bits=glue_bits)
        report["integer_rope"] = True
    if _integer_residual(options):
        patch_integer_residuals(rounding=options.rounding_mode, bits=glue_bits, per_channel=options.per_channel_act)
        report["integer_residual_stream"] = True
    if strict:
        # Boundary constants → integer: sqrt(dim) folded into embedding dequant
        # (embed_prefix patch drops the external multiply) + adaRMS timestep int16 table.
        int_boundary.set_boundary_bits(glue_bits)
        int_boundary.patch_embed_prefix()
        int_boundary.patch_embed_suffix()
        report["integer_boundary_ops"] = True
    if options.prefix_embed_single_grid and not strict:
        raise ValueError("prefix_embed_single_grid needs the strict glue (integer_rope + int16 residual stream)")
    int_boundary.PREFIX_CONCAT_SINGLE_GRID = bool(options.prefix_embed_single_grid)

    model.graph_options = options  # type: ignore[attr-defined]
    parts = ["linear_conv_emb"]
    if options.swap_norms:
        parts.append("norms")
    if options.swap_attn:
        parts.append("attn")
    if options.swap_mlp_act:
        parts.append("mlp")
    if options.integer_flow_euler:
        parts.append("euler")
    if options.integer_rope:
        parts.append("rope")
    if _integer_residual(options):
        parts.append(f"res{glue_bits}")
    if options.integer_rope and _integer_residual(options) and options.integer_flow_euler:
        milestone = "strict"
    elif options.integer_flow_euler and options.swap_mlp_act:
        milestone = "m6"
    elif options.swap_mlp_act:
        milestone = "m5"
    elif options.swap_attn:
        milestone = "m4"
    elif options.swap_norms:
        milestone = "m3"
    else:
        milestone = "m2"
    model.quant_scheme = f"int_sim_{options.default_precision}_{milestone}_{'_'.join(parts)}"  # type: ignore[attr-defined]
    LOGGER.info("apply_int_sim_graph %s: %s", milestone.upper(), report)
    return report


def enable_calibration(model: nn.Module) -> None:
    """Put every swapped module AND the four glue modules into calibration mode.
    
    The glue (attention, RoPE, residual, adaRMS boundary) keeps its state in module globals
    rather than on instances, so it cannot be reached by walking model.modules() -- hence the
    explicit calls keyed off graph_options.
    """
    for m in model.modules():
        if hasattr(m, "enable_calibration"):
            m.enable_calibration()
    opts = getattr(model, "graph_options", None)
    if opts is not None and getattr(opts, "swap_attn", False):
        enable_attn_calibration()
    if opts is not None and getattr(opts, "integer_rope", False):
        enable_rope_calibration()
    if opts is not None and _integer_residual(opts):
        enable_residual_calibration()
    if opts is not None and getattr(opts, "integer_rope", False) and _integer_residual(opts):
        int_boundary.enable_timecond_capture()


def freeze_scales(model: nn.Module) -> None:
    """Freeze every calibrated scale, instance and global. Must mirror enable_calibration
    exactly: a slot that was recorded but not frozen keeps its init value and silently
    rescales that site.
    """
    for m in model.modules():
        if hasattr(m, "freeze_scales"):
            m.freeze_scales()
    opts = getattr(model, "graph_options", None)
    if opts is not None and getattr(opts, "swap_attn", False):
        bits = getattr(opts, "dual_attn_bits", None) or _bits_for(opts.default_precision)
        freeze_attn_scales(bits=bits, io_bits=_glue_bits(opts))
    if opts is not None and getattr(opts, "integer_rope", False):
        freeze_rope_scales()
    if opts is not None and _integer_residual(opts):
        freeze_residual_scales()
    if opts is not None and getattr(opts, "integer_rope", False) and _integer_residual(opts):
        int_boundary.freeze_timecond()
