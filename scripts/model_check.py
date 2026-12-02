"""Latency and bit-exactness checks for every kept model line.

Two jobs, sharing one model-building switch so the build logic is not duplicated -- each
line is built through the same ``build_policy`` its serve script uses.

    # wall-clock after warmup
    .venv/bin/python scripts/model_check.py --model hybrid_v2 --mode latency

    # bit-exact golden: fixed synthetic observation, zero noise, exact compare on reload
    .venv/bin/python scripts/model_check.py --model hybrid_v2 --mode capture --golden g.json
    .venv/bin/python scripts/model_check.py --model hybrid_v2 --mode verify  --golden g.json

``latency`` times ``policy.infer`` -- the representative end-to-end workload, matching the
``steady=`` number the serve scripts print. Nothing is ``torch.compile``-d since the int8
line was deleted, so there is no compile mode or cudagraph state left to report. ``capture``/``verify`` call
``model.sample_actions`` with explicit zero noise instead, because ``policy.infer`` draws
noise from the global RNG and would not be reproducible.

Goldens document CURRENT behavior, not intended behavior: if the current output is wrong,
capture the wrong output and say so. Comparison is exact; there is no tolerance to tune.
"""

from __future__ import annotations

import argparse
import json
import logging
import pathlib
import statistics
import time

import numpy as np
import torch

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s", force=True)
LOG = logging.getLogger("model_check")

MODELS = ("teacher", "strict", "hybrid", "hybrid_v2",
          "int16_perchannel", "int8_perchannel", "hybrid_perchannel")
NUM_STEPS = 8


def fake_element() -> dict:
    return {
        "observation/image": np.zeros((224, 224, 3), dtype=np.uint8),
        "observation/wrist_image": np.zeros((224, 224, 3), dtype=np.uint8),
        "observation/state": np.zeros(8, dtype=np.float32),
        "prompt": "pick up the object",
    }


def golden_obs():
    """Fixed synthetic Observation. Same tensors on every call, on any machine."""
    from openpi.models import model as _model

    torch.manual_seed(11)
    img = lambda: torch.rand(1, 3, 224, 224)  # noqa: E731
    keys = ("base_0_rgb", "left_wrist_0_rgb", "right_wrist_0_rgb")
    return _model.Observation(
        images={k: img() for k in keys},
        image_masks={k: torch.ones(1, dtype=torch.bool) for k in keys},
        state=torch.zeros(1, 32, dtype=torch.float32),
        tokenized_prompt=torch.full((1, 200), 1, dtype=torch.long),
        tokenized_prompt_mask=torch.ones(1, 200, dtype=torch.bool),
    )


def build(name: str, device: str):
    """Returns (policy_or_None, model, extra) -- policy is None where only a model exists."""
    if name == "teacher":
        import openpi.policies.policy_config as _policy_config
        from openpi.repo_paths import REPO
        import openpi.training.config as _config

        policy = _policy_config.create_trained_policy(
            _config.get_config("pi05_libero"), str(REPO / "outputs/teacher_pytorch"),
            sample_kwargs={"num_steps": NUM_STEPS}, pytorch_device=device)
        return policy, policy._model, {}  # noqa: SLF001

    if name in ("strict", "hybrid"):
        import scripts.serve_int_sim_policy as srv

        policy, _report = srv.build_policy(srv.Args(variant=name, num_steps=NUM_STEPS))
        model = policy._model  # noqa: SLF001
        # The scheme string is set on the model by apply_int_sim_graph, not returned in the
        # graph report.
        return policy, model, {"quant_scheme": getattr(model, "quant_scheme", None)}

    if name == "hybrid_v2":
        import scripts.serve_hybrid_v2_policy as srv

        a = argparse.Namespace(n_calib=64, tag="model_check", no_mse=False)
        policy, report = srv.build_policy(a)
        return policy, policy._model, {"n_int8_modules": report.get("n_int8_modules")}  # noqa: SLF001

    # the three per-channel research variants
    from openpi.full_graph_quant.perchannel.build import PerChannelOptions
    from openpi.full_graph_quant.perchannel.build import build_perchannel

    model, report = build_perchannel(
        PerChannelOptions(variant=name, n_calib=16, num_steps=NUM_STEPS), device=device)
    return None, model, {"attn_scales": str(report.get("attn_scales"))[:120]}


def run_latency(name: str, policy, extra: dict, repeats: int) -> dict:
    if policy is None:
        raise SystemExit(f"--mode latency needs a policy; {name} builds a bare model")
    element = fake_element()
    torch.manual_seed(0)
    for i in range(3):  # warm up; a cold number is meaningless
        with torch.no_grad():
            policy.infer(element)
        LOG.info("warmup %d/3", i + 1)
    times = []
    for _ in range(repeats):
        t0 = time.time()
        with torch.no_grad():
            policy.infer(element)
        times.append(time.time() - t0)
    return {"model": name, "repeats": repeats,
            "median_s": round(statistics.median(times), 4),
            "min_s": round(min(times), 4), "max_s": round(max(times), 4), **extra}


def actions(model, device: str) -> torch.Tensor:
    from openpi.full_graph_quant.int_sim.calib import obs_to

    obs = golden_obs()
    noise = torch.zeros(1, model.config.action_horizon, model.config.action_dim, device=device)
    with torch.no_grad():
        return model.sample_actions(device, obs_to(obs, device), noise=noise,
                                    num_steps=NUM_STEPS).detach().float().cpu()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, choices=MODELS)
    ap.add_argument("--mode", required=True, choices=["latency", "capture", "verify"])
    ap.add_argument("--golden", type=pathlib.Path)
    ap.add_argument("--repeats", type=int, default=10)
    ap.add_argument("--out", type=pathlib.Path)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    if a.mode in ("capture", "verify") and a.golden is None:
        raise SystemExit("--golden is required for capture/verify")

    t0 = time.time()
    policy, model, extra = build(a.model, a.device)
    LOG.info("built %s in %.0fs %s", a.model, time.time() - t0, extra)

    if a.mode == "latency":
        rep = run_latency(a.model, policy, extra, a.repeats)
    else:
        act = actions(model, a.device)
        payload = {"model": a.model, "num_steps": NUM_STEPS,
                   "actions": act.flatten().tolist(), "shape": list(act.shape), **extra}
        if a.mode == "capture":
            a.golden.parent.mkdir(parents=True, exist_ok=True)
            a.golden.write_text(json.dumps(payload, indent=2))
            rep = {"captured": str(a.golden), "n_values": len(payload["actions"])}
        else:
            want = json.loads(a.golden.read_text())
            got, exp = payload["actions"], want["actions"]
            if len(got) != len(exp):
                raise SystemExit(f"golden has {len(exp)} values, model produced {len(got)}")
            diffs = [abs(x - y) for x, y in zip(got, exp, strict=True)]
            rep = {"model": a.model, "golden": str(a.golden), "n_values": len(got),
                   "max_abs_diff": max(diffs), "bit_identical": max(diffs) == 0.0}
            if not rep["bit_identical"]:
                LOG.error("GOLDEN MISMATCH: %s", json.dumps(rep, indent=2))
                raise SystemExit(1)

    print(json.dumps(rep, indent=2))
    if a.out:
        a.out.write_text(json.dumps(rep, indent=2))


if __name__ == "__main__":
    assert torch.cuda.is_available(), "all model lines need CUDA"
    main()
