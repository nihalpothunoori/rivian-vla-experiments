"""Serve the strict-int16, hybrid or all-int8 quantized pi0.5 for closed-loop LIBERO eval.

Builds the student in-process at startup:
rotated FP teacher (ReSpin) → apply_int_sim_graph (+ M7 precision_map) →
recalibrate scales on rollout_calib → serve.

Run on the host venv; the LIBERO client runs in docker (network_mode host):
  .venv/bin/python scripts/serve_int_sim_policy.py --variant strict
  .venv/bin/python scripts/serve_int_sim_policy.py --variant int8 --export outputs/int8_ptq/model.pt
  CLIENT_ARGS="--args.task-suite-name libero_10 --args.num-trials-per-task 1" \
    docker compose -f examples/libero/compose.yml run --no-deps runtime
"""

import dataclasses
import json
import logging
import pathlib

import torch
import tyro

from openpi.policies import policy_config as _policy_config
from openpi.serving import websocket_policy_server
from openpi.training import config as _config

LOGGER = logging.getLogger("serve_int_sim_policy")
from openpi.repo_paths import REPO  # repo root; override with $OPENPI_ROOT
M7_SANITY = REPO / "outputs/pi05_libero_w16_mixed/sanity.json"


@dataclasses.dataclass
class Args:
    # "strict" = full W16A16; "hybrid" = the M7 W8A8 precision map on top. Both
    # carry the strict glue. "int8" = everything int8 outside the integer black boxes
    # (full_graph_quant/int8_ptq.py).
    variant: str = "strict"
    port: int = 8000
    device: str = "cuda"
    # int8 variant only (int8_ptq.Int8Options): calibration forwards, softmax output grid,
    # and the PTQ arms. n_calib above is the int16/hybrid count.
    int8_n_calib: int = 40
    int8_attn_prob_bits: int = 8
    int8_mse_weight_clip: bool = True
    int8_smoothquant_alpha: float | None = None
    int8_time_keyed_residual: bool = False
    int8_per_channel: bool = False
    int8_per_channel_alpha: float = 1.0
    int8_per_channel_weights: bool = False
    int8_residual_dtype: str = "int8"
    int8_w16_regex: str | None = None
    int8_attn_core16: bool = False
    int8_default_precision: str | None = None
    int8_w8a16_regex: str | None = None
    # Integer flow Euler requires a power-of-two step count.
    num_steps: int = 8
    n_calib: int = 8
    # Quantize Linear biases onto the int32 accumulator grid (hardware order) instead of
    # adding them in float. --no-quantize-bias = the float-bias configuration every number
    # published before 2026-09-25 used.
    quantize_bias: bool = True
    # Build + calibrate + run one fake inference, then exit (no server).
    smoke: bool = False
    # Write a self-contained payload and exit. Reload with --load.
    export: pathlib.Path | None = None
    # Serve a previously exported payload. NOT a speedup -- measured 159 s to load vs
    # ~110 s to build, because the loader still constructs the model and runs the full swap
    # before reading 8.3 GB off disk. The point is that it needs neither the FP teacher nor
    # the calibration set, only outputs/teacher_pytorch/assets/ for the norm stats.
    load: pathlib.Path | None = None


def build_policy(args: Args):
    from openpi.full_graph_quant.descent.harness import build_w8a8_precision_map
    from openpi.full_graph_quant.int_sim.graph_builder import (
        GraphOptions,
        apply_int_sim_graph,
        enable_calibration,
        freeze_scales,
    )
    from openpi.full_graph_quant.int_sim.calib import load_calib, obs_to
    from openpi.omni_respin_w8a8.pipeline import _run_prefix_and_denoise
    from openpi.omni_respin_w8a8.respinquant import (
        apply_global_respin_stack,
        collect_stack_activations,
        fuse_output_rotation,
        rotate_embedding,
    )

    device = args.device
    policy = _policy_config.create_trained_policy(
        _config.get_config("pi05_libero"),
        str(REPO / "outputs/teacher_pytorch"),
        sample_kwargs={"num_steps": args.num_steps},
        pytorch_device=device,
    )
    model = policy._model  # noqa: SLF001
    if args.variant == "int8":
        from openpi.full_graph_quant import int8_ptq

        opts = int8_ptq.Int8Options(
            num_steps=args.num_steps,
            n_calib=args.int8_n_calib,
            attn_prob_bits=args.int8_attn_prob_bits,
            mse_weight_clip=args.int8_mse_weight_clip,
            smoothquant_alpha=args.int8_smoothquant_alpha,
            time_keyed_residual=args.int8_time_keyed_residual,
            per_channel=args.int8_per_channel,
            per_channel_alpha=args.int8_per_channel_alpha,
            per_channel_weights=args.int8_per_channel_weights,
            residual_dtype=args.int8_residual_dtype,
            w16_regex=args.int8_w16_regex,
            attn_core16=args.int8_attn_core16,
            default_precision=args.int8_default_precision,
            w8a16_regex=args.int8_w8a16_regex,
            quantize_bias=args.quantize_bias,
        )
        report = int8_ptq.build_int8(model, load_calib(64), device, opts)
        policy._sample_actions = model.sample_actions  # noqa: SLF001
        return policy, report["graph"]
    calib = load_calib(24)

    LOGGER.info("ReSpin on FP teacher (absorb_norms) — same recipe as M2–M7 sanities")
    vlm_layers = model.paligemma_with_expert.paligemma.language_model.layers

    def run_short():
        for obs in calib[:24]:
            _run_prefix_and_denoise(model, obs_to(obs, device), device, num_steps=5)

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
    R = apply_global_respin_stack(vlm_layers, acts, seed=0, absorb_norms=True)
    rotate_embedding(model.paligemma_with_expert.paligemma.language_model.embed_tokens, R)
    proj = model.paligemma_with_expert.paligemma.multi_modal_projector
    if hasattr(proj, "linear"):
        fuse_output_rotation(proj.linear, R)

    # Both variants carry the strict glue (int RoPE + int16 residual stream + boundary
    # tables); they differ only in the precision map.
    #   strict = full W16A16                     ("int16 model")
    #   hybrid = M7 W8A8 precision map on top    ("hybrid model")
    if args.variant not in ("strict", "hybrid"):
        raise ValueError(f"unknown variant {args.variant!r} (expected strict | hybrid)")

    pm: dict[str, str] = {}
    if args.variant == "hybrid":
        prefixes = json.loads(M7_SANITY.read_text())["precision_map_w8a8_prefixes"]
        pm = build_w8a8_precision_map(model, prefixes)
        LOGGER.info("hybrid mixed config: %d modules W8A8", len(pm))

    opts = GraphOptions(
        default_precision="w16a16",
        precision_map=pm,  # type: ignore[arg-type]
        residual_stream_dtype="int16",
        swap_linears=True,
        swap_conv_emb=True,
        swap_norms=True,
        swap_attn=True,
        swap_mlp_act=True,
        integer_flow_euler=True,
        integer_rope=True,
        quantize_bias=args.quantize_bias,
    )
    report = apply_int_sim_graph(model, opts)
    LOGGER.info("int-sim graph (%s): %s", args.variant, report)
    torch.cuda.empty_cache()

    enable_calibration(model)
    torch.manual_seed(0)
    for i, obs in enumerate(calib[: args.n_calib]):
        o = obs_to(obs, device)
        noise = torch.randn(
            1, model.config.action_horizon, model.config.action_dim, device=device, dtype=torch.float32
        )
        with torch.no_grad():
            model.sample_actions(device, o, noise=noise.clone(), num_steps=args.num_steps)
        LOGGER.info("calib forward %d/%d", i + 1, args.n_calib)
    freeze_scales(model)
    LOGGER.info("scales frozen; scheme=%s", getattr(model, "quant_scheme", None))

    # Policy cached the pre-swap bound method at construction — rebind to the
    # integer-Euler replacement installed by apply_int_sim_graph.
    policy._sample_actions = model.sample_actions  # noqa: SLF001
    return policy, report


def _smoke_infer(policy) -> None:
    import time

    import numpy as np

    element = {
        "observation/image": np.zeros((224, 224, 3), dtype=np.uint8),
        "observation/wrist_image": np.zeros((224, 224, 3), dtype=np.uint8),
        "observation/state": np.zeros(8, dtype=np.float32),
        "prompt": "pick up the object",
    }
    t0 = time.time()
    out = policy.infer(element)
    LOGGER.info("smoke infer OK: actions %s in %.2fs", out["actions"].shape, time.time() - t0)


def main(args: Args) -> None:
    if args.load is not None:
        from openpi.full_graph_quant.int_sim.export import policy_from_int_graph

        policy, meta = policy_from_int_graph(args.load, device=args.device, num_steps=args.num_steps)
        LOGGER.info("loaded %s (variant=%s)", args.load, meta.get("variant"))
        if args.smoke:
            _smoke_infer(policy)
            return
        websocket_policy_server.WebsocketPolicyServer(
            policy=policy, host="0.0.0.0", port=args.port, metadata=policy.metadata
        ).serve_forever()
        return

    policy, report = build_policy(args)
    if args.export is not None:
        from openpi.full_graph_quant.int_sim.export import export_int_graph

        model = policy._model  # noqa: SLF001
        meta = export_int_graph(
            model,
            args.export,
            options=model.graph_options,
            graph_report=report,
            extra_meta={"variant": args.variant},
        )
        LOGGER.info("exported %s (%d tensors); not serving", args.export, meta["n_tensors"])
        return
    if args.smoke:
        _smoke_infer(policy)
        return
    server = websocket_policy_server.WebsocketPolicyServer(
        policy=policy,
        host="0.0.0.0",
        port=args.port,
        metadata=policy.metadata,
    )
    LOGGER.info("serving int-sim %s on port %d", args.variant, args.port)
    server.serve_forever()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s", force=True)
    main(tyro.cli(Args))
