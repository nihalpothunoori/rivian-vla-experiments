"""Bit-exact integer linear (GEMM → int32/int64 accum → dyadic requant)."""

from __future__ import annotations

from typing import Optional

import torch
from torch import nn

from openpi.full_graph_quant.int_sim.requant import (
    OutDType,
    RoundingMode,
    requantize,
    requantize_bucketed,
    requantize_per_channel,
)


def int_matmul(
    a: torch.Tensor,
    b: torch.Tensor,
    *,
    accum_dtype: torch.dtype = torch.int32,
) -> torch.Tensor:
    """Integer GEMM ``a @ b`` with exact accumulation.

    ``a``: (M, K), ``b``: (K, N). Inputs int8/int16; product accumulated in
    ``accum_dtype`` (int32 default; use int64 for W16A16 large-K envelopes).
    """
    if a.dtype not in (torch.int8, torch.int16) or b.dtype not in (torch.int8, torch.int16):
        raise TypeError(f"int_matmul expects int8/int16, got {a.dtype}, {b.dtype}")
    if a.ndim != 2 or b.ndim != 2 or a.shape[1] != b.shape[0]:
        raise ValueError(f"bad shapes {tuple(a.shape)} @ {tuple(b.shape)}")

    # Exact path: promote to int64 matmul then cast — bit-identical for values
    # that fit the accumulator. Avoids float drift.
    # CUDA has no int64/Long GEMM (addmm_cuda); keep bit-exact via CPU matmul.
    device = a.device
    if device.type == "cuda":
        a64 = a.detach().to(device="cpu", dtype=torch.int64)
        b64 = b.detach().to(device="cpu", dtype=torch.int64)
        prod = torch.matmul(a64, b64)
    else:
        prod = torch.matmul(a.to(torch.int64), b.to(torch.int64))
    if accum_dtype == torch.int64:
        return prod.to(device=device)
    if accum_dtype == torch.int32:
        # Saturating cast is NOT used — overflow must be visible to callers.
        if int(prod.min()) < -(2**31) or int(prod.max()) > (2**31 - 1):
            raise OverflowError(
                f"int32 accum overflow: range [{int(prod.min())}, {int(prod.max())}]"
            )
        return prod.to(torch.int32).to(device=device)
    raise ValueError(f"unsupported accum_dtype {accum_dtype}")


class IntLinear(nn.Module):
    """Static integer linear: ``y = requant(x @ W^T + b_term)``.

    Weights stored as int8/int16. Bias, if present, is an int32 term already in
    the accumulator domain (caller folds ``bias / (s_x * s_w)`` offline).
    """

    def __init__(
        self,
        weight_q: torch.Tensor,
        *,
        bias_acc: Optional[torch.Tensor] = None,
        multiplier: int | torch.Tensor = 1,
        shift: int | torch.Tensor = 0,
        out_dtype: OutDType = "int8",
        rounding: RoundingMode = "rne",
        per_channel: bool = False,
        multiplier_table: Optional[torch.Tensor] = None,
        shift_table: Optional[torch.Tensor] = None,
        accum_dtype: torch.dtype = torch.int32,
        name: str = "",
    ):
        super().__init__()
        if weight_q.dtype not in (torch.int8, torch.int16):
            raise TypeError(weight_q.dtype)
        if weight_q.ndim != 2:
            raise ValueError("weight_q must be (out_features, in_features)")
        self.name = name
        self.out_dtype = out_dtype
        self.rounding = rounding
        self.per_channel = per_channel
        self.accum_dtype = accum_dtype
        self.register_buffer("weight_q", weight_q.contiguous())
        if bias_acc is not None:
            self.register_buffer("bias_acc", bias_acc.to(torch.int32 if accum_dtype == torch.int32 else torch.int64))
        else:
            self.bias_acc = None  # type: ignore[assignment]
        # Per-tensor or per-channel (length = out_features)
        self.register_buffer(
            "multiplier",
            torch.as_tensor(multiplier, dtype=torch.int32).reshape(-1)
            if not isinstance(multiplier, int)
            else torch.tensor([multiplier], dtype=torch.int32),
        )
        if isinstance(shift, int):
            self.register_buffer("shift", torch.tensor([shift], dtype=torch.int32))
        else:
            self.register_buffer("shift", torch.as_tensor(shift, dtype=torch.int32).reshape(-1))
        if multiplier_table is not None:
            self.register_buffer("multiplier_table", multiplier_table.to(torch.int32))
            self.register_buffer("shift_table", shift_table.to(torch.int32))  # type: ignore[union-attr]
        else:
            self.multiplier_table = None  # type: ignore[assignment]
            self.shift_table = None  # type: ignore[assignment]
        self._bucket_id = 0

    @property
    def in_features(self) -> int:
        return int(self.weight_q.shape[1])

    @property
    def out_features(self) -> int:
        return int(self.weight_q.shape[0])

    def set_bucket(self, bucket_id: int) -> None:
        self._bucket_id = int(bucket_id)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dtype not in (torch.int8, torch.int16):
            raise TypeError(f"IntLinear expects integer activations, got {x.dtype}")
        shape = x.shape
        x2 = x.reshape(-1, self.in_features)
        # (M,K) @ (K,N) with W stored as (N,K)
        acc = int_matmul(x2, self.weight_q.transpose(0, 1).contiguous(), accum_dtype=self.accum_dtype)
        if self.bias_acc is not None:
            acc = acc + self.bias_acc.to(acc.dtype).reshape(1, -1)
        y = self._requant(acc)
        return y.reshape(*shape[:-1], self.out_features)

    def _requant(self, acc: torch.Tensor) -> torch.Tensor:
        if self.multiplier_table is not None:
            return requantize_bucketed(
                acc,
                self.multiplier_table,
                self.shift_table,
                self._bucket_id,
                out_dtype=self.out_dtype,
                rounding=self.rounding,
            )
        if self.per_channel or self.multiplier.numel() > 1:
            m = self.multiplier
            s = self.shift if self.shift.numel() > 1 else int(self.shift.item())
            return requantize_per_channel(
                acc, m, s, out_dtype=self.out_dtype, rounding=self.rounding, channel_dim=-1
            )
        return requantize(
            acc,
            int(self.multiplier.item()),
            int(self.shift.item()),
            out_dtype=self.out_dtype,
            rounding=self.rounding,
        )


def int_linear(
    x: torch.Tensor,
    weight_q: torch.Tensor,
    *,
    bias_acc: Optional[torch.Tensor] = None,
    multiplier: int | torch.Tensor = 1,
    shift: int | torch.Tensor = 0,
    out_dtype: OutDType = "int8",
    rounding: RoundingMode = "rne",
    per_channel: bool = False,
    accum_dtype: torch.dtype = torch.int32,
) -> torch.Tensor:
    """Functional integer linear (stateless wrapper around :class:`IntLinear`)."""
    mod = IntLinear(
        weight_q,
        bias_acc=bias_acc,
        multiplier=multiplier,
        shift=shift,
        out_dtype=out_dtype,
        rounding=rounding,
        per_channel=per_channel,
        accum_dtype=accum_dtype,
    )
    return mod(x)
