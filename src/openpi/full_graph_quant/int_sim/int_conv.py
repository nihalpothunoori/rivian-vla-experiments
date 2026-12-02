"""Bit-exact integer Conv2d (im2col → int GEMM → dyadic requant)."""

from __future__ import annotations

from typing import Optional

import torch
from torch import nn
import torch.nn.functional as F

from openpi.full_graph_quant.int_sim.int_linear import int_matmul
from openpi.full_graph_quant.int_sim.requant import (
    OutDType,
    RoundingMode,
    requantize,
    requantize_per_channel,
)


class IntConv2d(nn.Module):
    """Static integer conv2d via im2col + integer matmul.

    Weight layout matches ``nn.Conv2d``: ``(out_channels, in_channels/groups, kH, kW)``.
    Bias, if present, is already in the accumulator domain.
    """

    def __init__(
        self,
        weight_q: torch.Tensor,
        *,
        bias_acc: Optional[torch.Tensor] = None,
        stride: int | tuple[int, int] = 1,
        padding: int | tuple[int, int] = 0,
        dilation: int | tuple[int, int] = 1,
        groups: int = 1,
        multiplier: int | torch.Tensor = 1,
        shift: int | torch.Tensor = 0,
        out_dtype: OutDType = "int16",
        rounding: RoundingMode = "rne",
        per_channel: bool = False,
        accum_dtype: torch.dtype = torch.int64,
        name: str = "",
    ):
        super().__init__()
        if weight_q.dtype not in (torch.int8, torch.int16):
            raise TypeError(weight_q.dtype)
        if weight_q.ndim != 4:
            raise ValueError("weight_q must be (O, I/groups, kH, kW)")
        if groups != 1:
            raise NotImplementedError("grouped int conv not implemented in M2")
        self.name = name
        def _pair(v, default=0):
            if isinstance(v, int):
                return (v, v)
            if isinstance(v, str):
                if v.lower() in ("valid", "none"):
                    return (0, 0)
                raise ValueError(f"unsupported conv geom string {v!r}")
            if isinstance(v, (tuple, list)) and len(v) == 2 and all(isinstance(x, int) for x in v):
                return (int(v[0]), int(v[1]))
            return (default, default)

        self.stride = _pair(stride, 1)
        self.padding = _pair(padding, 0)
        self.dilation = _pair(dilation, 1)
        self.groups = groups
        self.out_dtype = out_dtype
        self.rounding = rounding
        self.per_channel = per_channel
        self.accum_dtype = accum_dtype
        self.register_buffer("weight_q", weight_q.contiguous())
        if bias_acc is not None:
            self.register_buffer("bias_acc", bias_acc.to(torch.int64))
        else:
            self.bias_acc = None  # type: ignore[assignment]
        self.register_buffer(
            "multiplier",
            torch.as_tensor(multiplier, dtype=torch.int32).reshape(-1)
            if not isinstance(multiplier, int)
            else torch.tensor([int(multiplier)], dtype=torch.int32),
        )
        if isinstance(shift, int):
            self.register_buffer("shift", torch.tensor([shift], dtype=torch.int32))
        else:
            self.register_buffer("shift", torch.as_tensor(shift, dtype=torch.int32).reshape(-1))

    @property
    def out_channels(self) -> int:
        return int(self.weight_q.shape[0])

    @property
    def in_channels(self) -> int:
        return int(self.weight_q.shape[1]) * self.groups

    @property
    def kernel_size(self) -> tuple[int, int]:
        return (int(self.weight_q.shape[2]), int(self.weight_q.shape[3]))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dtype not in (torch.int8, torch.int16):
            raise TypeError(f"IntConv2d expects integer activations, got {x.dtype}")
        if x.ndim != 4:
            raise ValueError(f"expected NCHW, got {tuple(x.shape)}")
        n, c, h, w = x.shape
        if c != self.in_channels:
            raise ValueError(f"in_channels {c} != {self.in_channels}")

        # im2col: (N, C*kH*kW, L)
        cols = F.unfold(
            x.float(),  # unfold needs float/half on some builds; values stay integers
            kernel_size=self.kernel_size,
            dilation=self.dilation,
            padding=self.padding,
            stride=self.stride,
        )
        # Restore integer grid exactly (unfold is identity on ints representable in float32 for |x|<2^24)
        cols_i = cols.round().to(torch.int64)
        o, ic, kh, kw = self.weight_q.shape
        w_flat = self.weight_q.reshape(o, ic * kh * kw).to(torch.int64)  # (O, K)
        # (N, K, L) -> batched (N*L, K) @ (K, O)
        n_col = cols_i.shape[-1]
        a = cols_i.permute(0, 2, 1).reshape(n * n_col, ic * kh * kw).to(x.dtype)
        b = w_flat.transpose(0, 1).contiguous().to(x.dtype)  # (K, O)
        acc = int_matmul(a, b, accum_dtype=self.accum_dtype)  # (N*L, O)
        if self.bias_acc is not None:
            acc = acc + self.bias_acc.to(acc.dtype).reshape(1, -1)
        y = self._requant(acc)  # (N*L, O)
        # infer spatial
        h_out = (h + 2 * self.padding[0] - self.dilation[0] * (kh - 1) - 1) // self.stride[0] + 1
        w_out = (w + 2 * self.padding[1] - self.dilation[1] * (kw - 1) - 1) // self.stride[1] + 1
        y = y.reshape(n, n_col, o).permute(0, 2, 1).reshape(n, o, h_out, w_out)
        return y

    def _requant(self, acc: torch.Tensor) -> torch.Tensor:
        if self.per_channel or self.multiplier.numel() > 1:
            s = self.shift if self.shift.numel() > 1 else int(self.shift.item())
            return requantize_per_channel(
                acc, self.multiplier, s, out_dtype=self.out_dtype, rounding=self.rounding, channel_dim=-1
            )
        return requantize(
            acc,
            int(self.multiplier.item()),
            int(self.shift.item()),
            out_dtype=self.out_dtype,
            rounding=self.rounding,
        )


def int_conv2d(
    x: torch.Tensor,
    weight_q: torch.Tensor,
    *,
    bias_acc: Optional[torch.Tensor] = None,
    stride: int | tuple[int, int] = 1,
    padding: int | tuple[int, int] = 0,
    multiplier: int | torch.Tensor = 1,
    shift: int | torch.Tensor = 0,
    out_dtype: OutDType = "int16",
    rounding: RoundingMode = "rne",
    per_channel: bool = False,
    accum_dtype: torch.dtype = torch.int64,
) -> torch.Tensor:
    mod = IntConv2d(
        weight_q,
        bias_acc=bias_acc,
        stride=stride,
        padding=padding,
        multiplier=multiplier,
        shift=shift,
        out_dtype=out_dtype,
        rounding=rounding,
        per_channel=per_channel,
        accum_dtype=accum_dtype,
    )
    return mod(x)
