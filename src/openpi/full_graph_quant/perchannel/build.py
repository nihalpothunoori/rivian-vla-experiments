"""Build the three per-channel variants: ``int16_perchannel`` / ``int8_perchannel`` / ``hybrid_perchannel``.

Each is an existing model with the granularity widened from per-tensor to per-channel, on both
sides of the graph:

* **GEMM weights** -> per output channel, via ``GraphOptions.per_channel_weights=True``
  (the reduction is over inputs, so an output-channel scale factors out of the accumulator).
* **Attention** -> per-``(head, head_dim)`` on Q, K and V, via
  :mod:`openpi.full_graph_quant.perchannel.attn_patch`, which replaces the whole attention core
  with the tiled per-channel kernel. This covers the ViT, the VLM and the action expert in one
  place, because every int_sim attention site funnels through ``integer_attention``.

RESEARCH CONFIGS, NOT RAP1 TARGETS -- RAP1's NNE exposes one scale per weight tensor. The
deployable per-tensor models are untouched. Baseline to beat, from the 2026-08-03 per-channel
experiment: strict 0.999154 -> 0.99909, hybrid 0.97405 -> 0.97585.

Build sequence (mirrors ``serve_int_sim_policy.py`` and ``hybrid_v2.build``)::

    load teacher -> ReSpin rotate -> precision map -> [MSE weight clip on int8 modules]
      -> apply_int_sim_graph(per_channel_weights=True) -> enable BOTH calibrations
      -> run calibration forwards -> freeze BOTH -> done

Two calibrations run in the same pass and must both be frozen: ``graph_builder``'s for the
GEMM/norm/MLP scales, and ``attn_patch``'s for the per-channel attention scales. Neither is
dynamic -- see ``perchannel/__init__.py``.
"""

from __future__ import annotations

import dataclasses
import logging
from typing import Literal

import torch

from openpi.full_graph_quant.perchannel import attn_patch
from openpi.full_graph_quant.perchannel.flash_attention import PROB_QMAX

LOGGER = logging.getLogger("full_graph_quant.perchannel.build")

Variant = Literal["int16_perchannel", "int8_perchannel", "hybrid_perchannel"]
VARIANTS: tuple[Variant, ...] = ("int16_perchannel", "int8_perchannel", "hybrid_perchannel")


@dataclasses.dataclass
class PerChannelOptions:
    """Build knobs for the per-channel variants. variant selects the width layout;
    tile is the K/V tile width (output must not depend on it); prob_clip and qk_mode
    select the softmax ceiling and whether the head_dim scale folds into K.
    """
    variant: Variant = "int16_perchannel"
    #: K/V tile width for the attention kernel. Output must not depend on it.
    tile: int = 128
    #: ``absmax`` | ``mse`` | ``asym``. ``asym`` is the calibrated ``P_min`` dead zone.
    prob_clip: str = "absmax"
    #: ``exact`` keeps the per-``d`` weight inside the reduction; ``fold`` is the device path.
    qk_mode: str = "exact"
    prob_qmax: int = PROB_QMAX
    n_calib: int = 16
    num_steps: int = 8
    respin: bool = True
    #: MSE clip on int8 weight tensors. Only meaningful where a slice is large -- measured
    #: inert below ~4096 elements, so it does nothing for 2048-wide q/k/v/o_proj and bites on
    #: 16384-wide down_proj. Harmless where inert (abs-max is the r=1.0 grid endpoint).
    mse_weight_clip: bool = True
    n_grid: int = 20

    def __post_init__(self):
        if self.variant not in VARIANTS:
            raise ValueError(f"unknown variant {self.variant!r}; expected one of {VARIANTS}")

    @property
    def attn_bits(self) -> int:
        """int8 everywhere for the all-int8 variant; int16 attention otherwise.

        ``hybrid_perchannel`` keeps int16 attention because hybrid_v2's assignment puts the
        entire action expert -- attention internals included -- at INT16.
        """
        return 8 if self.variant == "int8_perchannel" else 16

    @property
    def default_precision(self) -> str:
        """w8a8 for the int8 variant, w16a16 otherwise."""
        return "w8a8" if self.variant == "int8_perchannel" else "w16a16"


def graph_options(opts: PerChannelOptions, precision_map: dict[str, str] | None = None):
    """int_sim's graph config with per_channel_weights on -- the only difference that
    makes these variants per-channel.
    """
    from openpi.full_graph_quant.int_sim.graph_builder import GraphOptions  # noqa: PLC0415

    return GraphOptions(
        precision_map=precision_map or {},
        default_precision=opts.default_precision,
        residual_stream_dtype="int16",
        swap_linears=True,
        swap_conv_emb=True,
        swap_norms=True,
        swap_attn=True,
        swap_mlp_act=True,
        integer_flow_euler=True,
        integer_rope=True,
        # the whole point of these variants
        per_channel_weights=True,
    )


def _precision_map(opts: PerChannelOptions, model) -> dict[str, str]:
    """``hybrid_perchannel`` reuses hybrid_v2's per-module width table; the others are uniform."""
    if opts.variant != "hybrid_perchannel":
        return {}
    from openpi.full_graph_quant.hybrid_v2 import assignment  # noqa: PLC0415

    return assignment.build_precision_map(model)


def _respin(model, calib, device: str, *, num_steps: int = 5, n_acts: int = 24) -> None:
    """Fused residual-stream rotation, matching ``serve_int_sim_policy.py`` exactly.

    Two things here are load-bearing and were both wrong in an earlier version of this
    function, which took the model to corr 0.0099 (uncorrelated):

    1. ``collect_stack_activations`` must actually RUN the model. Passing a no-op ``run_fn``
       collects nothing, so ``apply_global_respin_stack`` falls back to a random orthogonal
       rotation instead of the PCA-derived one.
    2. The **multimodal projector must be rotated too**. It feeds the rotated residual stream,
       so leaving it un-rotated puts the vision features in the wrong basis. Omitting this one
       call is sufficient on its own to destroy the model.
    """
    from openpi.full_graph_quant.int_sim.calib import obs_to  # noqa: PLC0415
    from openpi.omni_respin_w8a8.pipeline import _run_prefix_and_denoise  # noqa: PLC0415
    from openpi.omni_respin_w8a8.respinquant import (  # noqa: PLC0415
        apply_global_respin_stack,
        collect_stack_activations,
        fuse_output_rotation,
        rotate_embedding,
    )

    lm = model.paligemma_with_expert.paligemma.language_model

    def run_short():
        for obs in calib[:n_acts]:
            _run_prefix_and_denoise(model, obs_to(obs, device), device, num_steps=num_steps)

    # residual_subspace_rotation takes its PCA projection from the GLOBAL torch RNG --
    # apply_global_respin_stack's seed= only covers the orthogonal-complement draw -- and the
    # activation forwards below draw noise on the device. Unpinned, two builds of the same
    # config differ by ~0.02 max abs action (measured 2026-09-08), so the served model was not
    # reproducible. Pinned to match the seed=0 passed just below.
    torch.manual_seed(0)
    torch.cuda.manual_seed_all(0)
    acts = collect_stack_activations(
        model, "paligemma_with_expert.paligemma.language_model.layers.0", run_short
    )
    if acts.numel() == 0:
        raise ValueError("ReSpin collected no activations; the rotation would be random, not PCA")
    R = apply_global_respin_stack(lm.layers, acts, seed=0, absorb_norms=True)
    rotate_embedding(lm.embed_tokens, R)
    proj = model.paligemma_with_expert.paligemma.multi_modal_projector
    if hasattr(proj, "linear"):
        fuse_output_rotation(proj.linear, R)
    LOGGER.info("ReSpin applied: R %s over %d layers (+embedding, +projector)", tuple(R.shape), len(lm.layers))


def build_perchannel(
    opts: PerChannelOptions,
    *,
    device: str = "cuda",
    model=None,
    calib=None,
):
    """Build one per-channel variant. Returns ``(model, report)``."""
    from openpi.full_graph_quant.fp_model import load_fp_model  # noqa: PLC0415
    from openpi.full_graph_quant.int_sim.graph_builder import (  # noqa: PLC0415
        apply_int_sim_graph,
        enable_calibration,
        freeze_scales,
    )
    from openpi.full_graph_quant.int_sim.calib import load_calib, obs_to  # noqa: PLC0415

    report: dict = {"variant": opts.variant, "options": dataclasses.asdict(opts)}
    if model is None:
        model = load_fp_model(device)
    if calib is None:
        calib = load_calib(opts.n_calib)

    if opts.respin:
        _respin(model, calib, device, num_steps=opts.num_steps)
        report["respin"] = True

    pm = _precision_map(opts, model)
    report["n_int8_modules"] = sum(1 for v in pm.values() if v == "w8a8")

    if opts.mse_weight_clip and (pm or opts.default_precision == "w8a8"):
        from openpi.full_graph_quant.hybrid_v2.build import clamp_int8_weights_mse_  # noqa: PLC0415

        eff = pm or {n: "w8a8" for n, m in model.named_modules() if isinstance(m, torch.nn.Linear)}
        report["mse_weight_clip"] = {"n_clipped": len(clamp_int8_weights_mse_(model, eff, n_grid=opts.n_grid))}

    graph_report = apply_int_sim_graph(model, graph_options(opts, pm))
    report["graph"] = graph_report

    # Two calibrations, one pass. Both must be frozen before inference.
    attn_patch.enable_perchannel_attn(
        bits=opts.attn_bits,
        prob_clip=opts.prob_clip,
        tile=opts.tile,
        qk_mode=opts.qk_mode,
        prob_qmax=opts.prob_qmax,
    )
    enable_calibration(model)
    attn_patch.enable_calibration()
    # Calibrate through sample_actions, NOT _run_prefix_and_denoise. After
    # apply_int_sim_graph(integer_flow_euler=True), sample_actions IS the integer-Euler
    # replacement, so it exercises int_euler and -- critically -- populates int_boundary's
    # adaRMS timestep table. _run_prefix_and_denoise runs the FLOAT Euler and never reaches
    # int_sample_actions, so that table stays empty and the model degrades badly (measured:
    # corr 0.298 instead of 0.999). This is the recipe serve_int_sim_policy.py uses.
    with torch.no_grad():
        for i in range(min(opts.n_calib, len(calib))):
            noise = torch.randn(
                1, model.config.action_horizon, model.config.action_dim, device=device, dtype=torch.float32
            )
            model.sample_actions(device, obs_to(calib[i], device), noise=noise.clone(), num_steps=opts.num_steps)
    freeze_scales(model)
    attn_patch.freeze_scales()

    # One scale set per attention geometry (H, head_dim): the ViT and the VLM/expert differ.
    report["attn_scales"] = {
        f"H{h}xD{d}": {
            "q": tuple(sc.q.shape),
            "k": tuple(sc.k.shape),
            "v": tuple(sc.v.shape),
            "pmin": sc.pmin,
            "prob_ceil": sc.prob_ceil,
        }
        for (h, d), sc in sorted(attn_patch.scales().items())
    }
    if not report["attn_scales"]:
        raise ValueError("no attention geometries were calibrated; the calibration pass observed nothing")
    model.quant_scheme = f"int_sim_{opts.variant}_perchannel_flash"
    LOGGER.info("built %s: %s", opts.variant, report["attn_scales"])
    return model, report
