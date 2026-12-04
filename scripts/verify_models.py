"""End-to-end check of every shipped model: load it, run it, score it, compare with the reference.

    .venv/bin/python scripts/verify_models.py                       # all three models, 4 samples
    .venv/bin/python scripts/verify_models.py --models w8a16 --n 2  # one model, fewer samples
    .venv/bin/python scripts/verify_models.py --capture             # rewrite reference/ (maintainers only)

For each model in ``--models``:

1. **Load** it the way the LIBERO server does: the FP teacher from ``outputs/teacher_pytorch/``,
   the quantized models from their exported payloads ``outputs/models/<name>/model.pt`` (no
   rebuild, no calibration).
2. **Policy path**: one ``policy.infer`` on a raw LIBERO-style observation (images, state,
   prompt), through the same input/output transforms the server uses. Checks shape and finiteness.
3. **Model path**: ``sample_actions`` on the last ``--n`` samples of
   ``outputs/calibration_64_v2.pt`` (real LIBERO-40 observations; the int8-family builds only
   calibrate on the first 40) with fixed, seeded noise.
4. **Score**: Pearson correlation and MSE of the action chunk against the FP teacher.
5. **Reference**: compare the actions with ``reference/verify_actions.json``, which was captured
   on the machine that built the models. Same device type: expect identical or near-identical
   numbers (``max_abs_diff`` ~0). Different CPU/GPU: bf16 kernels round differently, so expect
   ``max_abs_diff`` up to ~1e-2 while the correlation with the teacher stays the same.

Exit code 0 when every model loads, runs, gives finite actions, and meets its correlation floor
(``CORR_FLOOR``). Writes ``outputs/verify/verify_<device>.json``.
"""

from __future__ import annotations

import argparse
import dataclasses
import gc
import json
import logging
import pathlib
import sys
import time

import numpy as np
import torch

from openpi.repo_paths import REPO

LOG = logging.getLogger("verify_models")

# name -> (kind, path). "teacher" is a float checkpoint directory, the others are int payloads.
MODELS = {
    "teacher": ("checkpoint", REPO / "outputs/teacher_pytorch"),
    "strict_int16": ("payload", REPO / "outputs/models/strict_int16/model.pt"),
    "w8a16": ("payload", REPO / "outputs/models/w8a16/model.pt"),
}
# Minimum mean action-chunk correlation with the FP teacher. Measured on 24 held-out samples:
# strict int16 0.9999, w8a16 0.98 (median 0.996; single samples can sit lower).
CORR_FLOOR = {"strict_int16": 0.99, "w8a16": 0.90}
REFERENCE = REPO / "reference/verify_actions.json"
NUM_STEPS = 8
AUTO_CUDA_FREE_GIB = 18  # --device auto uses a GPU only when it has this much free


def raw_element() -> dict:
    """A LIBERO-shaped request, as the docker client sends it."""
    rng = np.random.default_rng(0)
    return {
        "observation/image": rng.integers(0, 256, (224, 224, 3), dtype=np.uint8),
        "observation/wrist_image": rng.integers(0, 256, (224, 224, 3), dtype=np.uint8),
        "observation/state": rng.standard_normal(8).astype(np.float32),
        "prompt": "put the black bowl on the plate",
    }


def load(name: str, device: str):
    """Return (policy, model) for one shipped model."""
    kind, path = MODELS[name]
    if not path.exists():
        raise FileNotFoundError(f"{name}: {path} is missing -- run ./setup.sh (it downloads the weights)")
    if kind == "checkpoint":
        from openpi.policies import policy_config as _policy_config
        from openpi.training import config as _config

        # Eager, like the payloads (torch.compile max-autotune adds minutes, more on CPU, and changes nothing checked here).
        cfg = _config.get_config("pi05_libero")
        cfg = dataclasses.replace(cfg, model=dataclasses.replace(cfg.model, pytorch_compile_mode=None))
        policy = _policy_config.create_trained_policy(
            cfg, str(path),
            sample_kwargs={"num_steps": NUM_STEPS}, pytorch_device=device,
        )
        return policy, policy._model  # noqa: SLF001
    from openpi.full_graph_quant.int_sim.export import policy_from_int_graph

    policy, _meta = policy_from_int_graph(path, device=device, num_steps=NUM_STEPS)
    return policy, policy._model  # noqa: SLF001


def held_out(n: int):
    from openpi.full_graph_quant.int_sim.calib import load_calib

    obs = load_calib(64)[64 - n:]
    g = torch.Generator().manual_seed(1)
    noises = [torch.randn(1, 10, 32, generator=g, dtype=torch.float32) for _ in obs]
    return obs, noises


def run_model(model, obs, noises, device: str) -> list[np.ndarray]:
    from openpi.full_graph_quant.int_sim.calib import obs_to

    out = []
    with torch.no_grad():
        for o, n in zip(obs, noises, strict=True):
            a = model.sample_actions(device, obs_to(o, device), noise=n.to(device), num_steps=NUM_STEPS)
            out.append(a.float().cpu().numpy()[0])
    return out


def corr_mse(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    a, b = a.ravel().astype(np.float64), b.ravel().astype(np.float64)
    return float(np.corrcoef(a, b)[0, 1]), float(np.mean((a - b) ** 2))


def measure(name: str, device: str, obs, noises):
    """Load one model, run the policy path and the model path, and time each."""
    t0 = time.time()
    policy, model = load(name, device)
    t_load = time.time() - t0
    t0 = time.time()
    out = policy.infer(raw_element())["actions"]
    t_infer = time.time() - t0
    t0 = time.time()
    acts = run_model(model, obs, noises, device)
    return out, acts, t_load, t_infer, (time.time() - t0) / len(obs)


def gpu_free_bytes(index: int) -> int:
    try:  # NVML reads the counter without creating a CUDA context on that GPU
        import pynvml

        return int(pynvml.nvmlDeviceGetMemoryInfo(torch.cuda._get_pynvml_handler(index)).free)  # noqa: SLF001
    except Exception:  # noqa: BLE001
        return torch.cuda.mem_get_info(index)[0]


def pick_device() -> str:
    """--device auto: the GPU with the most free memory, or the CPU when no GPU has enough."""
    if not torch.cuda.is_available():
        return "cpu"
    free = [gpu_free_bytes(i) for i in range(torch.cuda.device_count())]
    best = max(range(len(free)), key=free.__getitem__)
    if free[best] < AUTO_CUDA_FREE_GIB * 2**30:
        LOG.info("no GPU has %d GiB free (other jobs are using them): running on cpu", AUTO_CUDA_FREE_GIB)
        return "cpu"
    torch.cuda.set_device(best)
    LOG.info("using GPU %d (%.1f GiB free)", best, free[best] / 2**30)
    return "cuda"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", default=",".join(MODELS), help=f"comma list from {list(MODELS)}")
    ap.add_argument("--n", type=int, default=4, help="held-out samples (max 24)")
    ap.add_argument("--device", default="auto", help="auto | cuda | cpu")
    ap.add_argument("--capture", action="store_true", help="write reference/verify_actions.json")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s", force=True)

    device = pick_device() if a.device == "auto" else a.device
    names = [m.strip() for m in a.models.split(",") if m.strip()]
    unknown = set(names) - set(MODELS)
    if unknown:
        ap.error(f"unknown models {sorted(unknown)}; choose from {list(MODELS)}")
    if "teacher" not in names:
        names = ["teacher", *names]  # every score is relative to the teacher
    obs, noises = held_out(a.n)
    ref = json.loads(REFERENCE.read_text()) if REFERENCE.exists() and not a.capture else None

    results, actions, ok = {}, {}, True
    for name in names:
        for attempt in (0, 1):
            LOG.info("==== %s on %s", name, device)
            try:
                out, acts, t_load, t_infer, t_run = measure(name, device, obs, noises)
                break
            except torch.OutOfMemoryError:
                if attempt or a.device != "auto" or device != "cuda":
                    raise
                LOG.info("the GPU ran out of memory (another job took it): %s and the rest run on cpu", name)
                device = "cpu"
            gc.collect()
            torch.cuda.empty_cache()
        policy_ok = out.shape == (10, 7) and bool(np.isfinite(out).all())
        actions[name] = acts
        r = {
            "load_s": round(t_load, 1), "policy_infer_s": round(t_infer, 1), "sample_actions_s": round(t_run, 1),
            "policy_actions_shape": list(out.shape), "policy_ok": policy_ok,
            "finite": bool(all(np.isfinite(x).all() for x in acts)),
        }
        if name != "teacher":
            cm = [corr_mse(x, t) for x, t in zip(acts, actions["teacher"], strict=True)]
            r["corr_vs_teacher"] = [round(c, 6) for c, _ in cm]
            r["corr_mean"] = float(np.mean([c for c, _ in cm]))
            r["mse_mean"] = float(np.mean([m for _, m in cm]))
            r["corr_floor"] = CORR_FLOOR[name]
            r["corr_ok"] = r["corr_mean"] >= CORR_FLOOR[name]
        if ref and len(ref["actions"].get(name, [])) == len(acts):  # other --n values use other samples
            diffs = [float(np.abs(np.asarray(x) - y).max()) for x, y in zip(ref["actions"][name], acts, strict=True)]
            r["reference_device"] = ref["device"]
            r["max_abs_diff_vs_reference"] = max(diffs)
        passed = r["policy_ok"] and r["finite"] and r.get("corr_ok", True)
        r["pass"] = passed
        ok &= passed
        results[name] = r
        LOG.info("%s: %s", name, json.dumps(r))
        gc.collect()
        if device == "cuda":
            torch.cuda.empty_cache()

    out_dir = REPO / "outputs/verify"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"verify_{device}.json").write_text(json.dumps({"device": device, "n": a.n, "results": results}, indent=2))
    if a.capture:
        REFERENCE.parent.mkdir(parents=True, exist_ok=True)
        REFERENCE.write_text(json.dumps({
            "device": device, "torch": torch.__version__, "n": a.n, "num_steps": NUM_STEPS,
            "samples": "load_calib(64)[64-n:], noise torch.Generator().manual_seed(1)",
            "actions": {k: [x.tolist() for x in v] for k, v in actions.items()},
        }))
        LOG.info("wrote %s", REFERENCE)

    print("\nmodel          pass  corr_vs_teacher  max_abs_diff_vs_ref  load_s  s/sample")
    for name, r in results.items():
        corr = f"{r['corr_mean']:.4f}" if "corr_mean" in r else "   (ref)"
        diff = f"{r['max_abs_diff_vs_reference']:.2e}" if "max_abs_diff_vs_reference" in r else "-"
        print(f"{name:<14} {'OK' if r['pass'] else 'FAIL':<5} {corr:>15}  {diff:>19}  {r['load_s']:>6}  {r['sample_actions_s']:>8}")
    print("ALL PASS" if ok else "SOME CHECKS FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
