"""All-int8 PTQ build: int8 everywhere outside the integer black boxes.

Same recipe as the strict int16 model (``scripts/serve_int_sim_policy.py``) -- ReSpin on the
FP teacher, ``apply_int_sim_graph``, abs-max calibration through ``model.sample_actions``,
``freeze_scales`` -- with every inter-op carrier at 8 bits:

- ``default_precision="w8a8"``: linears, conv, embeddings, norm I/O (incl. adaRMS), SigLIP and
  Gemma Q/K/V, GELU and the GeGLU product.
- ``residual_stream_dtype="int8"``: the residual carrier, and through ``_glue_bits`` the RoPE
  I/O + sin/cos LUT, the boundary tables, the Euler velocity, the attention logits and head
  merge.
- ``attn_prob_bits`` (default 8): the softmax box's output grid.

The norm / adaRMS / softmax cores keep their int32/int64 accumulators -- those are the
black boxes' internals, not carriers.

Optional PTQ arms, all off by default so the control is the plain recipe:

- ``smoothquant_alpha``: SmoothQuant (Xiao et al. 2022) migration, folded exactly into the
  norm affine (Gemma ``1 + w``, SigLIP LayerNorm ``w, b``, the expert's adaRMS ``dense``
  rows) and into ``up_proj`` rows for ``down_proj``.
- ``time_keyed_residual``: the action expert's residual sites get one scale set per flow
  step (TFMQ-DM / PTQ4DiT-style timestep-aware scales).
- ``per_channel``: static per-channel scales on every carrier the hardware allows --
  per-output-channel weights, per-input-channel Linear activations (folded into the weight
  columns), per-channel norm-box inputs and per-channel residual sites
  (``GraphOptions.per_channel_act``). Massive-activation outliers concentrate in a few fixed
  hidden channels, which per-tensor scales cannot isolate. (Per-token scales would also
  help, but the device does not support them.)
"""

from __future__ import annotations

import dataclasses
import logging

import torch
from torch import nn

LOGGER = logging.getLogger("full_graph_quant.int8_ptq")


@dataclasses.dataclass
class Int8Options:
    num_steps: int = 8
    # Calibration forwards. The pool has 64 samples; 40 leaves 40..63 held out for corr.
    n_calib: int = 40
    # Samples whose activations derive the ReSpin rotation (same 24 as the int16 build).
    n_respin: int = 24
    respin: bool = True
    mse_weight_clip: bool = True
    attn_prob_bits: int = 8
    smoothquant_alpha: float | None = None
    time_keyed_residual: bool = False
    per_channel: bool = False
    # Linear-input migration strength under per_channel (1.0 = full per-channel act scale).
    per_channel_alpha: float = 1.0
    # Per-output-channel weight scales only; every activation stays per-tensor. Implied by
    # per_channel. (Hardware: per-channel activation scales are not available.)
    per_channel_weights: bool = False
    # Diagnostic: module-name prefixes kept at W16A16 (localizes the int8 error; a model
    # built with any is not all-int8).
    w16_prefixes: tuple[str, ...] = ()
    # Mixed-precision study: module names matching this regex (re.search) are W16A16; the rest
    # stay W8A8. Combined with w16_prefixes.
    w16_regex: str | None = None
    # Keep the dual-stream attention core (Q/K/V into QK^T, PV) at int16 under default w8a8.
    attn_core16: bool = False
    # Base precision for every module (None = w8a8). "w8a16" = int8 weights, int16 activations.
    default_precision: str | None = None
    # Modules matching this regex are W8A16 (int8 weights, int16 activations). Applied after
    # w16_regex, so it wins on overlap.
    w8a16_regex: str | None = None
    # Diagnostic only: "int16" keeps the residual carrier (and with it the glue) at 16 bits to
    # measure how much of the int8 loss the carrier accounts for. Not an all-int8 model.
    residual_dtype: str = "int8"
    quantize_bias: bool = True
    # Build the strict int16 graph through this same path instead (refactor regression check;
    # the serve script's own recipe, minus MSE clipping and with int16 probabilities).
    int16_reference: bool = False


def graph_options(opts: Int8Options):
    from openpi.full_graph_quant.int_sim.graph_builder import GraphOptions  # noqa: PLC0415

    w16 = opts.int16_reference
    return GraphOptions(
        default_precision="w16a16" if w16 else (opts.default_precision or "w8a8"),
        residual_stream_dtype="int16" if w16 else opts.residual_dtype,
        swap_linears=True,
        swap_conv_emb=True,
        swap_norms=True,
        swap_attn=True,
        swap_mlp_act=True,
        integer_flow_euler=True,
        integer_rope=True,
        quantize_bias=opts.quantize_bias,
        attn_prob_bits=16 if w16 else opts.attn_prob_bits,
        per_channel_weights=(opts.per_channel or opts.per_channel_weights) and not w16,
        per_channel_act=opts.per_channel and not w16,
        per_channel_act_alpha=opts.per_channel_alpha,
        dual_attn_bits=16 if (opts.attn_core16 and not w16) else None,
    )


def _respin(model, calib, device: str, n: int) -> None:
    """ReSpin on the FP model -- verbatim the int16 build's recipe (seed pinned)."""
    from openpi.full_graph_quant.int_sim.calib import obs_to  # noqa: PLC0415
    from openpi.omni_respin_w8a8.pipeline import _run_prefix_and_denoise  # noqa: PLC0415
    from openpi.omni_respin_w8a8.respinquant import (  # noqa: PLC0415
        apply_global_respin_stack,
        collect_stack_activations,
        fuse_output_rotation,
        rotate_embedding,
    )

    vlm_layers = model.paligemma_with_expert.paligemma.language_model.layers

    def run_short():
        for obs in calib[:n]:
            _run_prefix_and_denoise(model, obs_to(obs, device), device, num_steps=5)

    torch.manual_seed(0)
    torch.cuda.manual_seed_all(0)
    acts = collect_stack_activations(model, "paligemma_with_expert.paligemma.language_model.layers.0", run_short)
    R = apply_global_respin_stack(vlm_layers, acts, seed=0, absorb_norms=True)
    rotate_embedding(model.paligemma_with_expert.paligemma.language_model.embed_tokens, R)
    proj = model.paligemma_with_expert.paligemma.multi_modal_projector
    if hasattr(proj, "linear"):
        fuse_output_rotation(proj.linear, R)


# --- SmoothQuant -------------------------------------------------------------------------


def _smooth_groups(model) -> list[tuple[str, nn.Module, list[nn.Linear], str]]:
    """(name, producer, consumers, producer kind): every exactly-foldable migration point."""
    pwe = model.paligemma_with_expert
    groups = []
    for tag, layers in (
        ("vlm", pwe.paligemma.language_model.layers),
        ("expert", pwe.gemma_expert.model.layers),
    ):
        for i, L in enumerate(layers):
            a, m = L.self_attn, L.mlp
            groups.append((f"{tag}.{i}.attn", L.input_layernorm, [a.q_proj, a.k_proj, a.v_proj], "rms"))
            groups.append((f"{tag}.{i}.mlp", L.post_attention_layernorm, [m.gate_proj, m.up_proj], "rms"))
            groups.append((f"{tag}.{i}.down", m.up_proj, [m.down_proj], "linear_rows"))
    for i, L in enumerate(pwe.paligemma.vision_tower.vision_model.encoder.layers):
        groups.append((f"vis.{i}.attn", L.layer_norm1, [L.self_attn.q_proj, L.self_attn.k_proj, L.self_attn.v_proj], "ln"))
        groups.append((f"vis.{i}.mlp", L.layer_norm2, [L.mlp.fc1], "ln"))
    return groups


@torch.no_grad()
def _collect_input_amax(model, consumers: list[nn.Linear], run) -> dict[int, torch.Tensor]:
    """Per-input-channel abs-max seen by each consumer linear over ``run()``."""
    amax: dict[int, torch.Tensor] = {}
    hooks = []

    def make(key):
        def hook(_mod, args):
            x = args[0].detach().float().reshape(-1, args[0].shape[-1]).abs().amax(0)
            amax[key] = x if key not in amax else torch.maximum(amax[key], x)

        return hook

    for lin in consumers:
        hooks.append(lin.register_forward_pre_hook(make(id(lin))))
    try:
        run()
    finally:
        for h in hooks:
            h.remove()
    return amax


@torch.no_grad()
def _fold_producer(prod: nn.Module, kind: str, s: torch.Tensor) -> None:
    """Divide the producer's output channel j by s_j, exactly."""
    if kind == "rms":
        if getattr(prod, "dense", None) is not None:
            # adaRMS: out = n*(1+scale) + shift, (scale, shift, gate) = dense(cond) chunks.
            # (1+scale)/s and shift/s are still affine in cond -> fold into the dense rows.
            d = prod.dense
            D = s.numel()
            W = d.weight.data.float()
            b = d.bias.data.float()
            W[:D] /= s[:, None]
            b[:D] = (1.0 + b[:D]) / s - 1.0
            W[D : 2 * D] /= s[:, None]
            b[D : 2 * D] /= s
            d.weight.data.copy_(W.to(d.weight.dtype))
            d.bias.data.copy_(b.to(d.bias.dtype))
        else:
            w = prod.weight.data.float()
            prod.weight.data.copy_(((1.0 + w) / s - 1.0).to(prod.weight.dtype))
    elif kind == "ln":
        prod.weight.data.copy_((prod.weight.data.float() / s).to(prod.weight.dtype))
        if prod.bias is not None:
            prod.bias.data.copy_((prod.bias.data.float() / s).to(prod.bias.dtype))
    elif kind == "linear_rows":
        prod.weight.data.copy_((prod.weight.data.float() / s[:, None]).to(prod.weight.dtype))
        if prod.bias is not None:
            prod.bias.data.copy_((prod.bias.data.float() / s).to(prod.bias.dtype))
    else:
        raise ValueError(kind)


@torch.no_grad()
def apply_smoothquant_(model, run_calib, alpha: float) -> dict:
    """SmoothQuant migration over every foldable group. ``run_calib`` drives FP forwards."""
    groups = _smooth_groups(model)
    amax = _collect_input_amax(model, [g[2][0] for g in groups], run_calib)
    n = 0
    for name, prod, cons, kind in groups:
        a = amax.get(id(cons[0]))
        if a is None:
            LOGGER.warning("smoothquant: %s saw no activations; skipped", name)
            continue
        w = torch.stack([c.weight.detach().float().abs().amax(0) for c in cons]).amax(0).to(a.device)
        s = (a.clamp_min(1e-5) ** alpha / w.clamp_min(1e-5) ** (1.0 - alpha)).clamp(1e-2, 1e2)
        _fold_producer(prod, kind, s.to(prod.weight.device if hasattr(prod, "weight") and prod.weight is not None else s.device))
        for c in cons:
            c.weight.data.copy_((c.weight.data.float() * s.to(c.weight.device)[None, :]).to(c.weight.dtype))
        n += 1
    LOGGER.info("smoothquant alpha=%.2f: folded %d/%d groups", alpha, n, len(groups))
    return {"alpha": alpha, "groups": n}


# --- build -------------------------------------------------------------------------------


def _w16_names(model, opts: Int8Options) -> set[str]:
    import re  # noqa: PLC0415

    rx = re.compile(opts.w16_regex) if opts.w16_regex else None
    out = set()
    for n, _ in model.named_modules():
        if not n:
            continue
        if any(n == p or n.startswith(p + ".") for p in opts.w16_prefixes) or (rx is not None and rx.search(n)):
            out.add(n)
    return out


def _precision_map(model, opts: Int8Options) -> dict[str, str]:
    import re  # noqa: PLC0415

    pmap = {n: "w16a16" for n in _w16_names(model, opts)}
    if opts.w8a16_regex:
        rx = re.compile(opts.w8a16_regex)
        pmap.update({n: "w8a16" for n, _ in model.named_modules() if n and rx.search(n)})
    return pmap


def _int8_param_frac(model, w16_names: set[str]) -> float:
    """Fraction of Linear weight parameters left int8 (the int8 share of the GEMM work)."""
    tot = w8 = 0
    for n, m in model.named_modules():
        if isinstance(m, nn.Linear):
            k = m.weight.numel()
            tot += k
            w8 += 0 if n in w16_names else k
    return w8 / max(tot, 1)


def build_int8(model, calib, device: str, opts: Int8Options) -> dict:
    """In place: FP teacher -> calibrated all-int8 int_sim graph. Returns the build report."""
    from openpi.full_graph_quant.int_sim import int_residual  # noqa: PLC0415
    from openpi.full_graph_quant.int_sim.calib import obs_to  # noqa: PLC0415
    from openpi.full_graph_quant.int_sim.graph_builder import (  # noqa: PLC0415
        apply_int_sim_graph,
        enable_calibration,
        freeze_scales,
    )

    report: dict = {"options": dataclasses.asdict(opts)}
    if opts.respin:
        _respin(model, calib, device, opts.n_respin)

    def run_fp_calib():
        # Eager path, as ReSpin's statistics use: the FP sample_actions is torch.compile'd and a
        # compiled graph never fires the forward pre-hooks the SmoothQuant stats come from.
        from openpi.omni_respin_w8a8.pipeline import _run_prefix_and_denoise  # noqa: PLC0415

        torch.manual_seed(0)
        for obs in calib[: opts.n_calib]:
            _run_prefix_and_denoise(model, obs_to(obs, device), device, num_steps=opts.num_steps)

    if opts.smoothquant_alpha is not None:
        report["smoothquant"] = apply_smoothquant_(model, run_fp_calib, opts.smoothquant_alpha)

    gopts = graph_options(opts)
    pmap = _precision_map(model, opts)
    report["n_precision_overrides"] = {p: sum(1 for v in pmap.values() if v == p) for p in set(pmap.values())}

    def prec(n):
        return pmap.get(n, gopts.default_precision)

    if opts.mse_weight_clip and not opts.int16_reference:
        from openpi.full_graph_quant.hybrid_v2.build import clamp_int8_weights_mse_  # noqa: PLC0415

        # int8-grid clipping for every linear whose WEIGHTS end up int8 (w8a8 and w8a16)
        eff = {n: "w8a8" for n, m in model.named_modules() if isinstance(m, nn.Linear) and prec(n) != "w16a16"}
        rep = clamp_int8_weights_mse_(model, eff)
        report["mse_weight_clip"] = {"n_clipped": sum(1 for v in rep.values() if v["ratio"] < 1.0), "n": len(rep)}

    int_residual.TIME_KEYED_SUFFIX = bool(opts.time_keyed_residual)
    gopts.precision_map = pmap
    # share of Linear weight parameters stored int8 (w8a8 or w8a16)
    report["int8_linear_param_frac"] = _int8_param_frac(
        model, {n for n, m in model.named_modules() if isinstance(m, nn.Linear) and prec(n) == "w16a16"}
    )
    report["graph"] = apply_int_sim_graph(model, gopts)
    torch.cuda.empty_cache()

    enable_calibration(model)
    torch.manual_seed(0)
    with torch.no_grad():
        for i, obs in enumerate(calib[: opts.n_calib]):
            noise = torch.randn(1, model.config.action_horizon, model.config.action_dim, device=device, dtype=torch.float32)
            model.sample_actions(device, obs_to(obs, device), noise=noise.clone(), num_steps=opts.num_steps)
            if (i + 1) % 8 == 0:
                LOGGER.info("calib forward %d/%d", i + 1, opts.n_calib)
    freeze_scales(model)
    report["scheme"] = getattr(model, "quant_scheme", None)
    report["residual_sites"] = int_residual.sites_summary()
    LOGGER.info("int8 build done: %s", {k: v for k, v in report.items() if k != "graph"})
    return report
