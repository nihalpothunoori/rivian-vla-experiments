"""Serve one of the three per-channel variants: int16 / int8 / hybrid _perchannel.

    .venv/bin/python scripts/serve_perchannel_policy.py --variant int16_perchannel

Granularity is per-channel on BOTH sides: per-output-channel GEMM weights and
per-(head, head_dim) Q/K/V, the latter through the tiled per-channel attention kernel. That
covers the ViT, the VLM and the action expert, since every int_sim attention site funnels
through ``integer_attention``.

RESEARCH CONFIGS, NOT RAP1 TARGETS: RAP1's NNE exposes one scale per weight tensor, so
per-channel is not deployable there. The per-tensor models (``serve_int_sim_policy.py``,
``serve_hybrid_v2_policy.py``) are untouched.

Nothing here is dynamically quantized: every scale is calibrated in one pass and frozen.
``--export`` writes a self-contained payload that ``int_sim.export.load_int_graph`` can reload
without the FP teacher or a calibration set.
"""

from __future__ import annotations

import argparse
import logging
import pathlib

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
LOGGER = logging.getLogger("serve_perchannel")

from openpi.repo_paths import REPO  # noqa: E402  (repo root; override with $OPENPI_ROOT)


def main() -> None:
    from openpi.full_graph_quant.perchannel.build import VARIANTS, PerChannelOptions, build_perchannel
    import openpi.policies.policy_config as _policy_config
    import openpi.serving.websocket_policy_server as _websocket_policy_server
    import openpi.training.config as _config

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--variant", default="int16_perchannel", choices=list(VARIANTS))
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--tile", type=int, default=128, help="K/V tile width; output must not depend on it")
    ap.add_argument("--prob-clip", default="absmax", choices=["absmax", "mse", "asym"])
    ap.add_argument("--qk-mode", default="exact", choices=["exact", "fold"])
    ap.add_argument("--n-calib", type=int, default=16)
    ap.add_argument("--num-steps", type=int, default=8, help="power of two: the integer Euler needs it")
    ap.add_argument("--no-respin", action="store_true")
    ap.add_argument("--no-mse-weight-clip", action="store_true")
    ap.add_argument("--export", type=pathlib.Path, default=None, help="write a loadable payload and exit")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    if args.num_steps & (args.num_steps - 1):
        raise SystemExit(f"--num-steps must be a power of two (integer Euler), got {args.num_steps}")

    opts = PerChannelOptions(
        variant=args.variant,
        tile=args.tile,
        prob_clip=args.prob_clip,
        qk_mode=args.qk_mode,
        n_calib=args.n_calib,
        num_steps=args.num_steps,
        respin=not args.no_respin,
        mse_weight_clip=not args.no_mse_weight_clip,
    )
    model, report = build_perchannel(opts, device=args.device)
    LOGGER.info("built %s: %s", args.variant, report.get("attn_scales"))

    if args.export is not None:
        from openpi.full_graph_quant.int_sim.export import export_int_graph
        from openpi.full_graph_quant.perchannel.build import graph_options

        export_int_graph(
            model,
            args.export,
            options=graph_options(opts, report.get("graph", {}).get("precision_map") or {}),
            graph_report=report.get("graph") if isinstance(report.get("graph"), dict) else None,
            extra_meta={"perchannel_variant": args.variant, "perchannel_report": report},
        )
        LOGGER.info("exported %s; not serving", args.export)
        return

    cfg = _config.get_config("pi05_libero")
    policy = _policy_config.create_trained_policy(
        cfg, str(REPO / "outputs/teacher_pytorch"), pytorch_device=args.device
    )
    policy._model = model  # noqa: SLF001
    LOGGER.info("serving %s on port %d", args.variant, args.port)
    _websocket_policy_server.WebsocketPolicyServer(
        policy=policy, host="0.0.0.0", port=args.port, metadata=policy.metadata
    ).serve_forever()


if __name__ == "__main__":
    main()
