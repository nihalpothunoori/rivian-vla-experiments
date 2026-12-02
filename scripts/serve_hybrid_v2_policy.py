"""Serve the Phase-2 INT8/INT16 hybrid (``hybrid_v2``) for LIBERO eval.

Exactly one bit-width per module, static symmetric per-tensor on both sides. INT16 ops use
``int_sim``'s int16 kernels, INT8 ops its w8a8 path; the assignment (and every
justification) lives in ``openpi.full_graph_quant.hybrid_v2.assignment`` and is rendered to
``outputs/rebuild_mission/HYBRID_ASSIGNMENT.md``.

**num_steps = 8** (integer Q16.16 Euler needs a power of two), pinned here because the
LIBERO client never passes it. ``apply_int_sim_graph`` rebinds ``sample_actions`` to the
integer Euler, so the policy's cached bound method must be re-bound afterwards.

Readiness line grepped by the eval orchestrator: ``serving hybrid-v2 on port``.
"""

import argparse
import dataclasses
import functools
import json
import logging
import pathlib
import time

import numpy as np
import torch

from openpi.policies import policy_config as _policy_config
from openpi.serving import websocket_policy_server
from openpi.training import config as _config

LOGGER = logging.getLogger("serve_hybrid_v2_policy")
from openpi.repo_paths import REPO  # repo root; override with $OPENPI_ROOT


def _fake_element() -> dict:
    return {
        "observation/image": np.zeros((224, 224, 3), dtype=np.uint8),
        "observation/wrist_image": np.zeros((224, 224, 3), dtype=np.uint8),
        "observation/state": np.zeros(8, dtype=np.float32),
        "prompt": "pick up the object",
    }


def _pin_num_steps(fn, num_steps: int):
    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        kwargs["num_steps"] = num_steps
        return fn(*args, **kwargs)

    return wrapper


def build_policy(args):
    from openpi.full_graph_quant.hybrid_v2.build import NUM_STEPS, HybridOptions, build_hybrid_v2
    from openpi.full_graph_quant.fp_model import status_log
    from openpi.full_graph_quant.int_sim import calib as _calib

    device = "cuda"
    cfg = _config.get_config("pi05_libero")
    cfg = dataclasses.replace(cfg, model=dataclasses.replace(cfg.model, pytorch_compile_mode=None))
    policy = _policy_config.create_trained_policy(
        cfg, str(REPO / "outputs/teacher_pytorch"), pytorch_device=device
    )
    model = policy._model  # noqa: SLF001

    calib = _calib.load_calib(args.n_calib)
    prov = {"calib_file": str(_calib.CALIB_PATH), "calib_pool": _calib.CALIB_POOL}
    LOGGER.info("CALIBRATION SOURCE: %s", json.dumps(prov))
    opts = HybridOptions(n_calib=args.n_calib, mse_weight_clip=not args.no_mse, tag=args.tag,
                         quantize_bias=not getattr(args, "float_bias", False))
    model, report = build_hybrid_v2(opts, device=device, model=model, calib=calib)
    LOGGER.info("graph report: %s", json.dumps(report.get("graph_report", {}), default=str)[:2000])
    status_log("P2", f"serve build {args.tag}",
               f"n_int8_modules={report['n_int8_modules']} calib={prov['calib_file']} "
               f"build={report['build_seconds']:.0f}s")
    torch.cuda.empty_cache()

    # apply_int_sim_graph rebinds sample_actions (integer Euler); the policy cached the old
    # bound method at construction time, so rebind and pin num_steps.
    policy._sample_actions = _pin_num_steps(model.sample_actions, NUM_STEPS)  # noqa: SLF001

    element = _fake_element()
    lat = []
    for i in range(3):
        t0 = time.time()
        with torch.no_grad():
            out = policy.infer(element)
        lat.append(time.time() - t0)
        LOGGER.info("warmup %d/3: %s in %.3fs", i + 1, out["actions"].shape, lat[-1])
    LOGGER.info("warmup latencies %s steady=%.3fs", [f"{x:.3f}" for x in lat], lat[-1])
    status_log("P2", f"serve ready {args.tag}", f"steady={lat[-1]:.3f}s (eager int_sim graph)")
    return policy, report


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--n-calib", type=int, default=64)
    ap.add_argument("--tag", default="eval_p2")
    ap.add_argument("--no-mse", action="store_true")
    ap.add_argument("--float-bias", action="store_true",
                    help="add Linear biases in float after the rescale (the build behind the published 20.0%%) "
                         "instead of on the int32 accumulator grid")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--export", type=pathlib.Path, default=None,
                    help="write a self-contained payload and exit (--load reloads it)")
    ap.add_argument("--load", type=pathlib.Path, default=None,
                    help="serve a previously exported payload; needs no teacher and no calib set "
                         "(not faster than building -- see serve_int_sim_policy.py)")
    args = ap.parse_args()

    if args.load is not None:
        from openpi.full_graph_quant.int_sim.export import policy_from_int_graph
        from openpi.full_graph_quant.hybrid_v2.build import NUM_STEPS as _NS

        policy, meta = policy_from_int_graph(args.load, num_steps=_NS)
        LOGGER.info("loaded %s", args.load)
        if args.smoke:
            LOGGER.info("smoke OK; exiting")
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
            graph_report=report.get("graph_report"),
            extra_meta={"hybrid_v2_report": {k: v for k, v in report.items() if k != "graph_report"}},
        )
        LOGGER.info("exported %s (%d tensors); not serving", args.export, meta["n_tensors"])
        return
    if args.smoke:
        LOGGER.info("smoke OK; exiting")
        return
    server = websocket_policy_server.WebsocketPolicyServer(
        policy=policy, host="0.0.0.0", port=args.port, metadata=policy.metadata
    )
    LOGGER.info("serving hybrid-v2 on port %d (num_steps pinned to 8)", args.port)
    server.serve_forever()


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s", force=True
    )
    main()
