"""Bit-exact integer embedding lookup + dyadic requant."""

from __future__ import annotations


import torch
from torch import nn

from openpi.full_graph_quant.int_sim.requant import (
    OutDType,
    RoundingMode,
    requantize,
    requantize_per_channel,
)


class IntEmbedding(nn.Module):
    """Integer embedding table: gather int weight rows → optional requant to stream dtype.

    When ``multiplier=1, shift=0`` and ``out_dtype`` matches ``weight_q``, output is
    an exact gather (bit-identical to indexing ``weight_q``).
    """

    def __init__(
        self,
        weight_q: torch.Tensor,
        *,
        multiplier: int | torch.Tensor = 1,
        shift: int | torch.Tensor = 0,
        out_dtype: OutDType = "int16",
        rounding: RoundingMode = "rne",
        per_channel: bool = False,
        name: str = "",
    ):
        super().__init__()
        if weight_q.dtype not in (torch.int8, torch.int16):
            raise TypeError(weight_q.dtype)
        if weight_q.ndim != 2:
            raise ValueError("weight_q must be (num_embeddings, embedding_dim)")
        self.name = name
        self.out_dtype = out_dtype
        self.rounding = rounding
        self.per_channel = per_channel
        self.num_embeddings = int(weight_q.shape[0])
        self.embedding_dim = int(weight_q.shape[1])
        self.register_buffer("weight_q", weight_q.contiguous())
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

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        if input_ids.dtype not in (torch.int32, torch.int64, torch.long):
            raise TypeError(f"embedding indices must be integer, got {input_ids.dtype}")
        # Gather in int32/int64 accumulator domain for requant path.
        rows = self.weight_q[input_ids.long()]  # (..., D) same dtype as weight_q
        if (
            int(self.multiplier.item()) == 1
            and int(self.shift.item()) == 0
            and not self.per_channel
            and self.multiplier.numel() == 1
        ):
            # Exact gather; cast only if requested out dtype differs.
            if rows.dtype == torch.int8 and self.out_dtype == "int8":
                return rows
            if rows.dtype == torch.int16 and self.out_dtype == "int16":
                return rows
            return rows.to(torch.int8 if self.out_dtype == "int8" else torch.int16)

        acc = rows.to(torch.int32)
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


def int_embedding(
    input_ids: torch.Tensor,
    weight_q: torch.Tensor,
    *,
    multiplier: int | torch.Tensor = 1,
    shift: int | torch.Tensor = 0,
    out_dtype: OutDType = "int16",
    rounding: RoundingMode = "rne",
) -> torch.Tensor:
    return IntEmbedding(
        weight_q, multiplier=multiplier, shift=shift, out_dtype=out_dtype, rounding=rounding
    )(input_ids)
