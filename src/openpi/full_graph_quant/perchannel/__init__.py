"""Per-channel variants: ``int8_perchannel`` / ``int16_perchannel`` / ``hybrid_perchannel``.

RESEARCH CONFIGS, NOT RAP1 TARGETS. RAP1's NNE exposes one scale per weight tensor, so
per-channel is not deployable there -- a per-channel experiment on 2026-08-03 was reverted
the same day on that directive. These are separate variants so the deployable per-tensor
models (``int_sim`` strict int16, ``int8``, ``hybrid_v2``) stay untouched. That experiment
measured hybrid 0.97405 -> 0.97585 and strict 0.999154 -> 0.99909: the baseline to beat.

**NO DYNAMIC QUANTIZATION.** Every grid is calibrated offline and frozen: Q/K/V scales come
from a :class:`PerChannelCalibrator` as ``(H, D)`` tensors with no batch axis, the softmax
``P_min`` / probability ceiling are calibrated constants, and the correction-factor grid is a
compile-time constant. ``int_flash_attention`` raises if ``scales`` is absent rather than
deriving anything from the input. head_dim is a fixed-length channel axis so this is possible;
a per-*token* scale would not be, which is why the granularity is per-channel and not
per-token. The online softmax's running max is data-dependent *arithmetic* on a fixed grid --
the eager softmax computes the same row max -- not a runtime-derived scale.

Granularity: **per-channel along head_dim on Q, K and V**, per-output-channel on GEMM
weights. For PV and for the GEMMs the channel axis is an output axis, so the scale factors
straight out of the accumulator. For QK^T head_dim is the *reduction* axis, which makes the
dequantization a weighted inner product rather than one scalar rescale::

    score[i,j] = sum_d q_i[i,d] * k_i[j,d] * (s_q[d] * s_k[d])

Both evaluations are supported -- ``qk_mode="exact"`` applies the per-``d`` weight inside
the reduction, ``qk_mode="fold"`` pushes it into K's codes for a single integer matmul (the
device path, needing wider codes for the folded operand). They agree to corr 0.999998, and
per-channel QK^T measures 0.99996 against 0.94754 for per-tensor.

MSE clipping is applied **only to the softmax probability grid**. For probabilities the
abs-max ceiling is the analytic constant 1.0 and the trade (clip a few near-1 entries, gain
resolution on the many tiny ones) has a real optimum. On Q/K/V the same search is inert --
a head_dim slice is 64-256 elements, so the squared penalty on one outlier dominates the
mean and the grid returns r=1.0 for 100% of slices (measured, bit-identical on 12 seeds).
"""

from openpi.full_graph_quant.perchannel.flash_attention import PROB_QMAX
from openpi.full_graph_quant.perchannel.flash_attention import ProbClip
from openpi.full_graph_quant.perchannel.flash_attention import QKMode
from openpi.full_graph_quant.perchannel.flash_attention import clip_grid
from openpi.full_graph_quant.perchannel.flash_attention import corr_bits_for
from openpi.full_graph_quant.perchannel.flash_attention import int_flash_attention
from openpi.full_graph_quant.perchannel.flash_attention import quantize_per_channel

__all__ = [
    "PROB_QMAX",
    "ProbClip",
    "QKMode",
    "clip_grid",
    "corr_bits_for",
    "int_flash_attention",
    "quantize_per_channel",
]
