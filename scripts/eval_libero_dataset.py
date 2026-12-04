"""Open-loop eval of the shipped models on recorded LIBERO demonstrations (no simulator, no docker).

    python scripts/eval_libero_dataset.py                          # LIBERO-40 and LIBERO-90, 1 episode per task
    python scripts/eval_libero_dataset.py --suites libero_90 --episodes-per-task 5 --frames-per-episode 8
    python scripts/eval_libero_dataset.py --models w8a16 --tasks 10  # quick look: 10 tasks, one model + teacher

The demonstrations are the public LeRobot datasets ``physical-intelligence/libero`` (LIBERO-40, the
suites the models were trained and calibrated on) and ``jesbu1/libero_90_lerobot`` (LIBERO-90, never
seen). Only the episodes a run needs are downloaded (about 18 MB each) into ``--data-dir``; the full
datasets are 33 GB and 65 GB. Files already there are reused.

For every sampled frame each model gets the two camera images, the robot state and the task prompt,
exactly as the LIBERO client sends them, and returns a 10-step action chunk. Reported per suite:

* ``mae_vs_demo``: mean absolute difference from the next 10 actions the demonstrator took.
* ``corr_vs_teacher`` / ``mse_vs_teacher``: agreement with the FP teacher on the same frame and noise.

This measures how closely the models track the demonstrations and each other. It is not a success
rate: that needs the simulator (README, "LIBERO eval"). Writes ``outputs/eval_libero/<suite>.json``.
"""

from __future__ import annotations

import argparse
import gc
import io
import json
import logging
import os
import pathlib
import time

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

import jax
import numpy as np
import torch
from verify_models import MODELS, corr_mse, load, pick_device

from openpi.models import model as _model
from openpi.repo_paths import REPO

LOG = logging.getLogger("eval_libero")

SUITES = {
    "libero_40": ("physical-intelligence/libero", "9dfa69510ea9e1613fc54112bc706444b686a231"),
    "libero_90": ("jesbu1/libero_90_lerobot", "fa5ab6b7cdcab51fdfd88c8f216c00426508ecde"),
}
HORIZON = 10


def fetch(repo: str, revision: str, filename: str, root: pathlib.Path) -> pathlib.Path:
    path = root / repo / filename
    if path.is_file():
        return path
    from huggingface_hub import hf_hub_download
    from huggingface_hub.errors import HfHubHTTPError

    wait = 30
    while True:
        try:
            hf_hub_download(repo, filename, repo_type="dataset", revision=revision, local_dir=root / repo)
            return path
        except HfHubHTTPError as e:
            if getattr(e.response, "status_code", None) != 429:
                raise
            LOG.info("Hugging Face rate limit; retrying in %d s", wait)
            time.sleep(wait)
            wait = min(wait * 2, 600)


def pick_episodes(repo: str, revision: str, root: pathlib.Path, per_task: int, max_tasks: int | None) -> list[dict]:
    """The first ``per_task`` episodes of each task, in dataset order."""
    lines = fetch(repo, revision, "meta/episodes.jsonl", root).read_text().splitlines()
    by_task: dict[str, list[dict]] = {}
    for ep in map(json.loads, lines):
        by_task.setdefault(ep["tasks"][0], []).append(ep)
    tasks = list(by_task)[:max_tasks]
    return [ep for t in tasks for ep in by_task[t][:per_task]]


def load_frames(repo: str, revision: str, root: pathlib.Path, episodes: list[dict], per_episode: int) -> list[dict]:
    import pyarrow.parquet as pq
    from PIL import Image

    info = json.loads(fetch(repo, revision, "meta/info.json", root).read_text())
    frames = []
    for k, ep in enumerate(episodes):
        i = ep["episode_index"]
        name = info["data_path"].format(episode_chunk=i // info["chunks_size"], episode_index=i)
        rows = pq.read_table(fetch(repo, revision, name, root), columns=["image", "wrist_image", "state", "actions"])
        actions = np.asarray(rows["actions"].to_pylist(), dtype=np.float32)
        for t in sorted(set(np.linspace(0, max(len(actions) - HORIZON, 0), per_episode).astype(int).tolist())):
            row = rows.slice(t, 1).to_pylist()[0]
            frames.append({
                "task": ep["tasks"][0], "episode": i, "t": t, "demo": actions[t:t + HORIZON],
                "obs": {
                    "observation/image": np.asarray(Image.open(io.BytesIO(row["image"]["bytes"]))),
                    "observation/wrist_image": np.asarray(Image.open(io.BytesIO(row["wrist_image"]["bytes"]))),
                    "observation/state": np.asarray(row["state"], dtype=np.float32),
                    "prompt": ep["tasks"][0],
                },
            })
        if (k + 1) % 20 == 0:
            LOG.info("%s: read %d/%d episodes", repo, k + 1, len(episodes))
    return frames


def infer_batch(policy, obs: list[dict], noise: torch.Tensor) -> list[np.ndarray]:
    """``Policy.infer`` for several frames in one forward."""
    device = policy._pytorch_device  # noqa: SLF001
    inputs = [policy._input_transform(dict(o)) for o in obs]  # noqa: SLF001
    batch = jax.tree.map(lambda *xs: torch.from_numpy(np.stack([np.asarray(x) for x in xs])).to(device), *inputs)
    with torch.no_grad():
        actions = policy._sample_actions(  # noqa: SLF001
            device, _model.Observation.from_dict(batch), **{**policy._sample_kwargs, "noise": noise.to(device)}  # noqa: SLF001
        )
    actions = actions.float().cpu().numpy()
    return [
        policy._output_transform({"state": np.asarray(i["state"]), "actions": a})["actions"]  # noqa: SLF001
        for i, a in zip(inputs, actions, strict=True)
    ]


def run(policy, frames: list[dict], noise: torch.Tensor, batch: int, label: str) -> tuple[list[np.ndarray], float]:
    out, t0 = [], time.time()
    for s in range(0, len(frames), batch):
        out += infer_batch(policy, [f["obs"] for f in frames[s:s + batch]], noise[s:s + batch])
        if (s // batch + 1) % 10 == 0:
            LOG.info("%s: %d/%d frames", label, len(out), len(frames))
    return out, (time.time() - t0) / len(frames)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--suites", default=",".join(SUITES), help=f"comma list from {list(SUITES)}")
    ap.add_argument("--models", default=",".join(MODELS), help=f"comma list from {list(MODELS)}")
    ap.add_argument("--episodes-per-task", type=int, default=1, help="demonstrations per task")
    ap.add_argument("--frames-per-episode", type=int, default=2, help="frames per demonstration, evenly spaced")
    ap.add_argument("--tasks", type=int, default=None, help="only the first N tasks of each suite")
    ap.add_argument("--batch", type=int, default=8, help="frames per forward")
    ap.add_argument("--device", default="auto", help="auto | cuda | cpu")
    ap.add_argument("--data-dir", type=pathlib.Path, default=REPO / "data/lerobot", help="where episodes are kept")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s", force=True)
    logging.getLogger("huggingface_hub").setLevel(logging.ERROR)

    suites = [s.strip() for s in a.suites.split(",") if s.strip()]
    names = [m.strip() for m in a.models.split(",") if m.strip()]
    if set(suites) - set(SUITES) or set(names) - set(MODELS):
        ap.error(f"choose suites from {list(SUITES)} and models from {list(MODELS)}")
    if "teacher" not in names:
        names = ["teacher", *names]

    data = {}
    for suite in suites:
        repo, rev = SUITES[suite]
        episodes = pick_episodes(repo, rev, a.data_dir, a.episodes_per_task, a.tasks)
        LOG.info("%s: %d episodes from hf.co/datasets/%s -> %s", suite, len(episodes), repo, a.data_dir / repo)
        frames = load_frames(repo, rev, a.data_dir, episodes, a.frames_per_episode)
        noise = torch.randn(len(frames), HORIZON, 32, generator=torch.Generator().manual_seed(1))
        data[suite] = (frames, noise)
        LOG.info("%s: %d frames, %d tasks", suite, len(frames), len({f["task"] for f in frames}))

    device = pick_device() if a.device == "auto" else a.device
    actions: dict[str, dict[str, list[np.ndarray]]] = {}
    results: dict[str, dict[str, dict]] = {s: {} for s in suites}
    for name in names:
        LOG.info("==== %s on %s", name, device)
        policy = load(name, device)[0]
        actions[name] = {}
        for suite in suites:
            frames, noise = data[suite]
            acts, per_frame = run(policy, frames, noise, a.batch, f"{name} {suite}")
            actions[name][suite] = acts
            r = {
                "frames": len(frames), "s_per_frame": round(per_frame, 2),
                "finite": bool(all(np.isfinite(x).all() for x in acts)),
                "mae_vs_demo": float(np.mean([np.abs(x[:len(f["demo"])] - f["demo"]).mean() for x, f in zip(acts, frames, strict=True)])),
            }
            if name != "teacher":
                cm = [corr_mse(x, t) for x, t in zip(acts, actions["teacher"][suite], strict=True)]
                r["corr_vs_teacher"] = float(np.mean([c for c, _ in cm]))
                r["corr_vs_teacher_min"] = float(np.min([c for c, _ in cm]))
                r["mse_vs_teacher"] = float(np.mean([m for _, m in cm]))
            results[suite][name] = r
            LOG.info("%s %s: %s", name, suite, json.dumps(r))
        del policy
        gc.collect()
        if device == "cuda":
            torch.cuda.empty_cache()

    out_dir = REPO / "outputs/eval_libero"
    out_dir.mkdir(parents=True, exist_ok=True)
    for suite in suites:
        frames = data[suite][0]
        per_frame = [
            {"task": f["task"], "episode": f["episode"], "t": f["t"],
             **{n: {"mae_vs_demo": float(np.abs(actions[n][suite][k][:len(f["demo"])] - f["demo"]).mean())} for n in names}}
            for k, f in enumerate(frames)
        ]
        (out_dir / f"{suite}.json").write_text(json.dumps({
            "dataset": SUITES[suite][0], "revision": SUITES[suite][1], "device": device,
            "episodes_per_task": a.episodes_per_task, "frames_per_episode": a.frames_per_episode,
            "results": results[suite], "frames": per_frame,
        }, indent=2))

    print("\nsuite      model         frames  mae_vs_demo  corr_vs_teacher  mse_vs_teacher  s/frame")
    for suite in suites:
        for name, r in results[suite].items():
            corr = f"{r['corr_vs_teacher']:.4f}" if "corr_vs_teacher" in r else "(ref)"
            mse = f"{r['mse_vs_teacher']:.2e}" if "mse_vs_teacher" in r else "-"
            print(f"{suite:<10} {name:<13} {r['frames']:>6}  {r['mae_vs_demo']:>11.4f}  {corr:>15}  {mse:>14}  {r['s_per_frame']:>7}")
    ok = all(r["finite"] for s in results.values() for r in s.values())
    print(f"details: {out_dir}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
