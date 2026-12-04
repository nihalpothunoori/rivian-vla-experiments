"""Loading and driving the FP bf16 teacher -- the shared prelude to every quantized build.

Moved verbatim from ``int8/{graph,build}.py`` when the int8 line was deleted (2026-09-08).
``hybrid_v2`` and ``perchannel`` both need to load the teacher and run calibration forwards
over it; neither needed anything else that package held.

The broad ``except Exception`` in ``release_host_memory`` is inherited from the original,
not endorsed -- this was a move, so the bodies are unchanged. ``run_forwards`` has one
edit: its ``obs_to`` now comes from ``int_sim.calib`` instead of the deleted ``int8.calib``.
"""

from __future__ import annotations

import dataclasses
import logging

import torch

from openpi.full_graph_quant.int_sim.calib import obs_to

logger = logging.getLogger("full_graph_quant.fp_model")

from openpi.repo_paths import REPO  # repo root; override with $OPENPI_ROOT

CHECKPOINT = REPO / "outputs/teacher_pytorch"
OUT_DIR = REPO / "outputs/rebuild_mission"


def load_fp_model(device: str = "cuda"):
    """Load the FP (bf16) pi0.5 PyTorch teacher, uncompiled (eager)."""
    import safetensors.torch

    import openpi.training.config as _config
    from openpi.models_pytorch.pi0_pytorch import build_for_loading

    cfg = dataclasses.replace(_config.get_config("pi05_libero").model, pytorch_compile_mode=None)
    model = build_for_loading(cfg)
    safetensors.torch.load_model(model, str(CHECKPOINT / "model.safetensors"))
    model.paligemma_with_expert.to_bfloat16_for_selected_params("bfloat16")
    model.eval().requires_grad_(False).to(device)
    return model

def release_host_memory() -> int:
    """``gc.collect()`` + ``malloc_trim(0)``; returns the resulting RSS in kB.

    Needed, not cosmetic. ``load_fp_model`` constructs ``PI0Pytorch`` on the CPU, loads a
    second copy from safetensors, then moves to CUDA — a host-RSS peak of ~12.7 GiB on a
    30 GiB box. glibc does not return that arena to the OS on free, so RSS stays at the
    peak and the *next* sizeable host allocation gets the process OOM-killed. That is
    exactly what killed the first ``+SmoothQuant +MSE-clip`` build (``Killed``, no
    traceback, host OOM — not CUDA OOM).
    """
    import ctypes  # noqa: PLC0415
    import gc  # noqa: PLC0415

    gc.collect()
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except Exception:  # pragma: no cover - non-glibc
        logger.warning("malloc_trim unavailable")
    rss = 0
    try:
        with open("/proc/self/status") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    rss = int(line.split()[1])
    except OSError:  # pragma: no cover
        pass
    logger.info("host memory released; RSS now %.2f GiB", rss / 1048576)
    return rss

def run_forwards(model, calib, device: str, num_steps: int, *, seed: int = 0, label: str = "") -> None:
    """``sample_actions`` once per calibration sample, fixed noise seed."""
    torch.manual_seed(seed)
    for i, obs in enumerate(calib):
        o = obs_to(obs, device)
        noise = torch.randn(
            1, model.config.action_horizon, model.config.action_dim, device=device, dtype=torch.float32
        )
        model.sample_actions(device, o, noise=noise, num_steps=num_steps)
        if (i + 1) % 8 == 0:
            logger.info("%s forward %d/%d", label, i + 1, len(calib))

def status_log(phase: str, action: str, result: str, errors: str = "none") -> None:
    """Append one line to the mission STATUS.log."""
    import datetime  # noqa: PLC0415

    stamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with (OUT_DIR / "STATUS.log").open("a") as f:
        f.write(f"{stamp} | {phase} | {action} | {result} | {errors}\n")
