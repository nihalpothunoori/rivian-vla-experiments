"""Asymmetric zero-shift probability quantization with a W-MSE-calibrated ``P_min``.

The problem this solves
-----------------------
A symmetric grid rooted at 0 spends its codes uniformly over ``[0, 1]``, but an attention
row is nothing like uniform: measured on a real logit row, the median probability is ~2e-6
while the top 10 entries carry **93.5%** of the mass. So almost every code is spent
resolving noise that contributes nothing to ``O = P @ V``.

Plain MSE clipping does not fix this and in fact makes it worse -- measured -0.0253 corr
over 10 seeds (0/10 wins, 7x its 2*SE). ``L_standard = sum_i (P_i - P_hat_i)^2`` weights all
``N`` entries equally, so the tail dominates the loss and the search sacrifices the large
probabilities that actually matter.

The scheme
----------
Reserve code 0 for "negligible" and give codes ``1..Q_max`` to ``[P_min, P_max]``::

    S = (P_max - P_min) / (Q_max - 1)

    q_i = 0                                              if P_i <  P_min
    q_i = clamp(round((P_i - P_min)/S) + 1, 1, Q_max)     if P_i >= P_min

    P_hat_i = 0                        if q_i == 0
    P_hat_i = (q_i - 1)*S + P_min      if q_i >  0

Everything below ``P_min`` is truncated to exactly zero; the full code range then covers the
band where the mass lives. ``P_max = 1.0`` is analytic here, since probabilities are
``exp(s - m)`` after the row max subtraction.

Calibrating ``P_min`` with a P-weighted MSE
------------------------------------------
``P_min`` is chosen to minimize a loss that weights each error by the probability itself::

    L_weighted(P_min) = sum_i  P_i * (P_i - P_hat_i(P_min))^2

The ``P_i`` factor is what makes this the right objective: it penalizes error on large
probabilities and effectively ignores the tail, which is the same asymmetry that makes
``O = P @ V`` insensitive to tail noise. Searched over ``P_min in [0, 0.05 * P_max]``.

``P_min`` is a **calibration-time constant**, not a per-tile quantity. That matters
structurally: with a static ``P_min`` the dequantization is affine in the codes, so the
flash-attention accumulator can carry ``sum q*V`` and ``sum mask*V`` and apply
``S`` / ``P_min`` once at the end. A per-tile ``P_min`` would invalidate every partial sum
already accumulated under a different offset.

Device form
-----------
``P_hat = (q - 1)*S + P_min`` for ``q > 0`` expands to two integer matmuls plus two
scalars::

    O = S * (q @ V) + (P_min - S) * (mask @ V)      where mask = (q > 0)
    l = S * sum(q)  + (P_min - S) * sum(mask)

Both terms are integer accumulations; ``S`` and ``P_min`` are static per-head constants.
"""

from __future__ import annotations

import logging

import torch

logger = logging.getLogger("full_graph_quant.perchannel.softmax_asym")

#: Upper end of the ``P_min`` search, as a fraction of ``P_max``. Beyond a few percent the
#: dead zone starts swallowing entries that carry real mass.
PMIN_SEARCH_FRAC = 0.05

#: Grid points for the 1-D ``P_min`` search.
PMIN_GRID = 64


def step_size(pmin: float | torch.Tensor, qmax: int, pmax: float = 1.0):
    """``S = (P_max - P_min) / (Q_max - 1)`` -- the width of one code."""
    return (pmax - pmin) / float(qmax - 1)


def quantize_probs_asym(p: torch.Tensor, pmin: float | torch.Tensor, qmax: int, pmax: float = 1.0) -> torch.Tensor:
    """Asymmetric zero-shift quantization. Returns int64 codes in ``[0, qmax]``.

    Code 0 means "below ``P_min``, treated as exactly zero"; codes ``1..qmax`` span
    ``[P_min, P_max]``.
    """
    s = step_size(pmin, qmax, pmax)
    codes = torch.round((p - pmin) / s) + 1
    codes = codes.clamp(1, qmax)
    return torch.where(p < pmin, torch.zeros_like(codes), codes).to(torch.int64)


def dequantize_probs_asym(codes: torch.Tensor, pmin: float | torch.Tensor, qmax: int, pmax: float = 1.0):
    """Inverse of :func:`quantize_probs_asym`. Code 0 dequantizes to exactly 0.0."""
    s = step_size(pmin, qmax, pmax)
    deq = (codes - 1).to(torch.float64) * s + pmin
    return torch.where(codes == 0, torch.zeros_like(deq), deq)


def wmse_loss(p: torch.Tensor, pmin: float | torch.Tensor, qmax: int, pmax: float = 1.0) -> torch.Tensor:
    """``sum_i P_i * (P_i - P_hat_i)^2``, reduced over the last axis.

    The ``P_i`` weight is the whole point: it makes the loss track error in ``O = P @ V``
    rather than error in the probability vector, which is what standard MSE gets wrong.
    """
    p64 = p.to(torch.float64)
    deq = dequantize_probs_asym(quantize_probs_asym(p, pmin, qmax, pmax), pmin, qmax, pmax)
    return (p64 * (p64 - deq).pow(2)).sum(dim=-1)


def search_pmin_wmse(
    p: torch.Tensor,
    qmax: int,
    *,
    pmax: float = 1.0,
    n_grid: int = PMIN_GRID,
    frac: float = PMIN_SEARCH_FRAC,
    per_row: bool = False,
) -> torch.Tensor | float:
    """1-D grid search for the ``P_min`` minimizing the P-weighted MSE.

    Args:
        p: exact probabilities ``exp(s - m)``, any leading shape, last axis is the key axis.
        qmax: number of usable codes (code 0 is the dead zone).
        per_row: if True return one ``P_min`` per row; otherwise a single scalar, which is
            what a calibrated deployment wants (``P_min`` must be static -- see the module
            docstring on why a per-tile value would break the accumulator).

    Returns:
        A float (``per_row=False``) or a tensor broadcastable over the key axis.
    """
    grid = [frac * pmax * i / (n_grid - 1) for i in range(n_grid)]
    best_loss = None
    best_pmin = None
    for pmin in grid:
        loss = wmse_loss(p, pmin, qmax, pmax)
        if not per_row:
            loss = loss.sum()
        if best_loss is None:
            best_loss = loss
            best_pmin = torch.full_like(loss, pmin)
        else:
            take = loss < best_loss
            best_loss = torch.where(take, loss, best_loss)
            best_pmin = torch.where(take, torch.full_like(best_pmin, pmin), best_pmin)
    if not per_row:
        return float(best_pmin.item())
    return best_pmin.unsqueeze(-1)


def smooth_qk(q: torch.Tensor, k: torch.Tensor, alpha: float = 0.5):
    """SmoothQuant-style per-channel migration between Q and K. Score-preserving.

    Picks ``t[d] = max|q_d|^alpha / max|k_d|^(1-alpha)`` and returns ``q/t``, ``k*t``. Since
    the same ``t`` divides one operand and multiplies the other, ``sum_d q'k' == sum_d qk``
    exactly -- the score is untouched, only how the dynamic range is split.

    At ``alpha=0.5`` both operands end up with per-channel range
    ``sqrt(max|q_d| * max|k_d|)``, the geometric mean.

    **Important caveat, measured:** this does NOT reduce the per-channel *product*
    ``w[d] = s_q[d] * s_k[d]``, because ``t`` cancels in the product. So it does not shrink
    the fold spread and it does not help a graph that is *already* per-channel -- each
    channel there has its own scale, so there is nothing left to migrate. Where smoothing
    pays is when it lets a COARSER granularity work: after smoothing, per-tensor Q/K scales
    no longer have to straddle a 100x channel outlier, which removes the need for the fold
    (and its wider codes) altogether. That is the configuration this is intended for.
    """
    if not 0.0 <= alpha <= 1.0:
        raise ValueError(f"alpha must be in [0, 1], got {alpha}")
    aq = q.abs().amax(dim=-2, keepdim=True).clamp_min(1e-12)
    ak = k.abs().amax(dim=-2, keepdim=True).clamp_min(1e-12)
    t = aq.pow(alpha) / ak.pow(1.0 - alpha)
    t = t.clamp_min(1e-12)
    return q / t, k * t, t
