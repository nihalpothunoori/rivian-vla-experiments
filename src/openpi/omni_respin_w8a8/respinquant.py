"""ReSpinQuant: offline fused residual-stream rotations (residual-safe).

Uses a single orthogonal R per decoder stack so the entire residual stream
lives in one rotated basis:
  - Input projs (q/k/v/gate/up): W' = W @ R
  - Output projs (o/down):       W' = R.T @ W
  - Embeddings:                  E' = E @ R
No online rotation multiply is needed at inference.

Reimplemented in source 2026-08-05. The original ``respinquant.py`` was lost and only
its Python 3.11 bytecode survived (``outputs/pyc_backup_quant/``), loaded through a shim
that ``exec()``d the ``.pyc``. Decompilers cannot handle 3.11 (pycdc mangles annotation
dicts into default arguments), so this was rebuilt from the bytecode disassembly and
verified bit-exact against the shim on a synthetic decoder stack -- see
``tests/test_respinquant_parity.py``.
"""

from __future__ import annotations

import logging
import math
from typing import Optional

import torch
from torch import nn

LOGGER = logging.getLogger("omni_respin.respin")


def _hadamard(n: int, device, dtype) -> torch.Tensor:
    if n == 1:
        return torch.ones(1, 1, device=device, dtype=dtype)
    h = _hadamard(n // 2, device, dtype)
    return torch.cat([torch.cat([h, h], 1), torch.cat([h, -h], 1)], 0) / math.sqrt(2)


def orthogonal_rotation(dim: int, device="cpu", dtype=torch.float32, seed: int = 0) -> torch.Tensor:
    """A random orthogonal matrix (Hadamard for powers of two, else QR).
    
    Note the det<0 correction guards only the QR branch, so a power-of-two dim can
    return a reflection. Harmless -- the fusion only needs R^T R = I -- but the name
    oversells it. Pinned by a test; do not 'fix' without re-measuring.
    """
    if dim > 0 and dim & (dim - 1) == 0:
        return _hadamard(dim, device, dtype)
    g = torch.Generator(device="cpu")
    g.manual_seed(seed)
    a = torch.randn(dim, dim, generator=g, dtype=torch.float32)
    q, _ = torch.linalg.qr(a)
    if torch.det(q) < 0:
        q[:, 0] *= -1
    return q.to(device=device, dtype=dtype)


def residual_subspace_rotation(act_matrix: torch.Tensor, *, seed: int = 0) -> torch.Tensor:
    """PCA subspace on residual tokens, completed to a full orthogonal matrix.

    WARNING: ``seed`` does NOT make this reproducible. ``torch.pca_lowrank`` samples its
    random projection from the **global** torch RNG; ``seed`` only seeds the
    orthogonal-complement draw (``rest``). Two calls with an identical ``seed`` therefore
    return different rotations, so any caller needing a reproducible R must pin the global
    torch seed itself. This was found while reimplementing the module and is preserved
    deliberately for bit-exact parity with the original bytecode, NOT endorsed -- it means
    a ReSpin build is not reproducible run-to-run unless the caller pins the global seed.
    Pinned by ``test_residual_subspace_rotation_is_not_reproducible_across_calls``.
    """
    x = act_matrix.detach().float().cpu()
    x = x - x.mean(0, keepdim=True)
    n, d = x.shape
    q = min(d, 64, max(8, n - 1))
    try:
        _, _, v = torch.pca_lowrank(x, q=q, center=False, niter=2)
        g = torch.Generator().manual_seed(seed)
        rest = torch.randn(d, d - v.shape[1], generator=g)
        q_full, _ = torch.linalg.qr(torch.cat([v, rest], dim=1))
        if torch.det(q_full) < 0:
            q_full[:, 0] *= -1
        return q_full
    except Exception:
        return orthogonal_rotation(d, seed=seed)


@torch.no_grad()
def fuse_input_rotation(linear: nn.Linear, R: torch.Tensor) -> None:
    """Input rotation for residual h' = h @ R: W' = W @ R."""
    R = R.to(device=linear.weight.device, dtype=torch.float32)
    linear.weight.data.copy_((linear.weight.data.float() @ R).to(linear.weight.dtype))


@torch.no_grad()
def fuse_output_rotation(linear: nn.Linear, R: torch.Tensor) -> None:
    """Output rotation for residual h' = h @ R: W' = R.T @ W, b' = R.T @ b."""
    R = R.to(device=linear.weight.device, dtype=torch.float32)
    linear.weight.data.copy_((R.T @ linear.weight.data.float()).to(linear.weight.dtype))
    if linear.bias is not None:
        linear.bias.data.copy_((R.T @ linear.bias.data.float()).to(linear.bias.dtype))


@torch.no_grad()
def absorb_rmsnorm_into_linears(norm: nn.Module, linears: list[nn.Linear]) -> None:
    """Fold a (1 + gamma) RMSNorm scale into its consumer Linears' input columns.

    Gemma's RMSNorm multiplies by ``1 + weight``, so the absorbed factor is
    ``(1 + weight).clamp_min(1e-8)`` and the norm's weight is zeroed afterwards (leaving
    the identity ``1 + 0``). Refuses adaptive RMSNorm: adaRMS's scale depends on the
    flow-matching timestep, so there is no static factor to fold.
    """
    if getattr(norm, "dense", None) is not None:
        raise ValueError("cannot absorb adaptive RMSNorm (adaRMS); skip ReSpin on that stack")
    if not hasattr(norm, "weight"):
        return
    gamma = (1.0 + norm.weight.detach().float()).clamp_min(1e-08)
    for lin in linears:
        w = lin.weight.data.float()
        lin.weight.data.copy_((w * gamma.to(device=w.device).unsqueeze(0)).to(lin.weight.dtype))
    norm.weight.data.zero_()


@torch.no_grad()
def absorb_vlm_rmsnorms(layers: nn.ModuleList, final_norm: Optional[nn.Module] = None) -> None:
    """Fold each RMSNorm's scale into the linears that consume it, so the rotation can
    be applied to a clean linear stack.
    """
    for layer in layers:
        absorb_rmsnorm_into_linears(
            layer.input_layernorm,
            [layer.self_attn.q_proj, layer.self_attn.k_proj, layer.self_attn.v_proj],
        )
        absorb_rmsnorm_into_linears(
            layer.post_attention_layernorm,
            [layer.mlp.gate_proj, layer.mlp.up_proj],
        )
    if final_norm is not None and getattr(final_norm, "dense", None) is None and hasattr(final_norm, "weight"):
        LOGGER.info("leaving final RMSNorm unafused (no Linear consumer on prefix path)")


@torch.no_grad()
def apply_global_respin_stack(
    layers: nn.ModuleList,
    acts: Optional[torch.Tensor],
    *,
    seed: int = 0,
    absorb_norms: bool = True,
) -> torch.Tensor:
    """Apply one residual-safe R to an entire Gemma decoder stack.

    For global residual rotation h' = h @ R:
      - (optional) Absorb RMSNorm scales into subsequent Linear weights
      - Input projs (q/k/v/gate/up): W' = W @ R
      - Output projs (o/down):       W' = R.T @ W
    Embeddings must be rotated separately (E' = E @ R).
    """
    dim = layers[0].self_attn.q_proj.in_features
    if absorb_norms:
        absorb_vlm_rmsnorms(layers, final_norm=None)
    if acts is not None and acts.numel() > 0:
        R = residual_subspace_rotation(acts, seed=seed)
    else:
        R = orthogonal_rotation(dim, seed=seed)
    for layer in layers:
        for name in ("q_proj", "k_proj", "v_proj"):
            fuse_input_rotation(getattr(layer.self_attn, name), R)
        for name in ("gate_proj", "up_proj"):
            fuse_input_rotation(getattr(layer.mlp, name), R)
        fuse_output_rotation(layer.self_attn.o_proj, R)
        fuse_output_rotation(layer.mlp.down_proj, R)
    LOGGER.info(
        "ReSpinQuant global R fused into %d layers (dim=%d, residual-safe, absorb_norms=%s)",
        len(layers),
        dim,
        absorb_norms,
    )
    return R


@torch.no_grad()
def rotate_embedding(emb: nn.Embedding, R: torch.Tensor) -> None:
    """E' = E @ R so gathered tokens are in the rotated residual basis."""
    R = R.to(device=emb.weight.device, dtype=torch.float32)
    w = emb.weight.data.float()
    emb.weight.data.copy_((w @ R).to(emb.weight.dtype))


@torch.no_grad()
def collect_stack_activations(
    model: nn.Module,
    first_layer_path: str,
    run_fn,
    max_tokens: int = 4096,
) -> torch.Tensor:
    """Capture residual-stream inputs to the first decoder layer over ``run_fn()``.

    Hooks the module at ``first_layer_path``, keeps at most ``max_tokens // 4`` tokens per
    call and ``max_tokens`` overall, and returns an ``(N, d)`` float32 CPU matrix for
    ``residual_subspace_rotation``.
    """
    chunks: list[torch.Tensor] = []
    mod = model
    for p in first_layer_path.split("."):
        mod = getattr(mod, p)

    def hook(module, inputs, output):
        h = inputs[0].detach().float().reshape(-1, inputs[0].shape[-1]).cpu()
        if sum(c.shape[0] for c in chunks) < max_tokens:
            chunks.append(h[: max(1, max_tokens // 4)])

    handle = mod.register_forward_hook(hook)
    run_fn()
    handle.remove()
    if not chunks:
        return torch.zeros(0, mod.self_attn.q_proj.in_features)
    return torch.cat(chunks, 0)[:max_tokens]
