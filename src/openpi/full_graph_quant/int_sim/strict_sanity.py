"""Strict-glue acceptance: M6 graph + integer RoPE + int16 residual stream + audit.

Gates:
  - e2e action corr ≥ 0.98 and no material regression vs M6 (≥ m6_corr − 0.005)
  - integer-graph audit passes: zero raw float compute modules, all patches
    installed, every recorded runtime tensor integer/on-grid (grid residuals
    within the fp32 round-trip bound)

Runs the model in float32: bf16 carriers cannot round-trip int16 grids, so
grid verification is only meaningful with fp32 carriers. (bf16 vs fp32 does
not change any integer kernel output — grids and dyadic requants are
computed in fp32 either way.)

Outputs: outputs/pi05_libero_w16a16_strict/{sanity.json, audit.json}
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import logging

import torch

from openpi.full_graph_quant.int_sim.calib import load_calib, obs_to

LOGGER = logging.getLogger("full_graph_quant.int_sim.strict_sanity")
from openpi.repo_paths import REPO  # repo root; override with $OPENPI_ROOT
OUT_DIR = REPO / "outputs/pi05_libero_w16a16_strict"
M6_JSON = REPO / "outputs/pi05_libero_w16a16_m6/sanity.json"
GATE_E2E = 0.98
M6_REGRESSION_TOL = 0.005


def _corr_mse(a: torch.Tensor, b: torch.Tensor) -> tuple[float, float]:
    """Correlation and MSE between two action tensors; nan corr on a degenerate input.

    Lived in m6_sanity until that milestone runner was deleted 2026-09-08.
    """
    aa = a.detach().float().reshape(-1).cpu()
    bb = b.detach().float().reshape(-1).cpu()
    mse = float(((aa - bb) ** 2).mean())
    if aa.std() < 1e-12 or bb.std() < 1e-12:
        return float("nan"), mse
    corr = float(torch.corrcoef(torch.stack([aa, bb]))[0, 1])
    return corr, mse


def _load_teacher_fp32(device: str):
    """Load the teacher in fp32. The audit needs it: bf16 cannot round-trip int16 grids."""
    import safetensors.torch
    import openpi.training.config as _config
    from openpi.models_pytorch.pi0_pytorch import PI0Pytorch

    cfg = dataclasses.replace(_config.get_config("pi05_libero").model, pytorch_compile_mode=None)
    model = PI0Pytorch(cfg)
    safetensors.torch.load_model(model, str(REPO / "outputs/teacher_pytorch/model.safetensors"))
    model.paligemma_with_expert.to_bfloat16_for_selected_params("float32")
    model.eval().requires_grad_(False).to(device)
    return model


def run_strict_sanity(n_samples: int = 8, num_steps: int = 8, device: str = "cuda") -> dict:
    """Build the strict graph, measure corr vs the FP teacher, and run the integer audit.
    
    Writes sanity.json + audit.json. This is the acceptance gate for the int16 model.
    """
    from openpi.full_graph_quant.int_sim import audit
    from openpi.full_graph_quant.int_sim.graph_builder import (
        GraphOptions,
        apply_int_sim_graph,
        enable_calibration,
        freeze_scales,
    )
    from openpi.omni_respin_w8a8.pipeline import _run_prefix_and_denoise
    from openpi.omni_respin_w8a8.respinquant import (
        apply_global_respin_stack,
        collect_stack_activations,
        fuse_output_rotation,
        rotate_embedding,
    )

    m6_corr = float(json.loads(M6_JSON.read_text())["corr_mean"]) if M6_JSON.is_file() else GATE_E2E
    calib = load_calib(max(n_samples, 24))
    LOGGER.info("loaded %d calib; m6_corr=%.6f", len(calib), m6_corr)

    teacher = _load_teacher_fp32(device)
    vlm_layers = teacher.paligemma_with_expert.paligemma.language_model.layers

    def run_short():
        for obs in calib[:24]:
            _run_prefix_and_denoise(teacher, obs_to(obs, device), device, num_steps=5)

    LOGGER.info("ReSpin on FP32 teacher (absorb_norms)")
    # residual_subspace_rotation takes its PCA projection from the GLOBAL torch RNG --
    # apply_global_respin_stack's seed= only covers the orthogonal-complement draw -- and the
    # activation forwards below draw noise on the device. Unpinned, two builds of the same
    # config differ by ~0.02 max abs action (measured 2026-09-08), so the served model was not
    # reproducible. Pinned to match the seed=0 passed just below.
    torch.manual_seed(0)
    torch.cuda.manual_seed_all(0)
    acts = collect_stack_activations(
        teacher, "paligemma_with_expert.paligemma.language_model.layers.0", run_short
    )
    R = apply_global_respin_stack(vlm_layers, acts, seed=0, absorb_norms=True)
    rotate_embedding(teacher.paligemma_with_expert.paligemma.language_model.embed_tokens, R)
    proj = teacher.paligemma_with_expert.paligemma.multi_modal_projector
    if hasattr(proj, "linear"):
        fuse_output_rotation(proj.linear, R)

    torch.manual_seed(1)
    noises = [
        torch.randn(
            1, teacher.config.action_horizon, teacher.config.action_dim, device=device, dtype=torch.float32
        )
        for _ in range(n_samples)
    ]
    teacher_actions = []
    for i, (obs, noise) in enumerate(zip(calib[:n_samples], noises)):
        with torch.no_grad():
            a_t = teacher.sample_actions(device, obs_to(obs, device), noise=noise.clone(), num_steps=num_steps)
        teacher_actions.append(a_t.detach().float().cpu())
        LOGGER.info("teacher action %d/%d", i + 1, n_samples)

    opts = GraphOptions(
        default_precision="w16a16",
        residual_stream_dtype="int16",
        swap_linears=True,
        swap_conv_emb=True,
        swap_norms=True,
        swap_attn=True,
        swap_mlp_act=True,
        integer_flow_euler=True,
        integer_rope=True,
    )
    report = apply_int_sim_graph(teacher, opts)
    student = teacher
    LOGGER.info("strict graph: %s", report)
    torch.cuda.empty_cache()

    enable_calibration(student)
    torch.manual_seed(0)
    for i, obs in enumerate(calib[:n_samples]):
        noise = torch.randn(
            1, student.config.action_horizon, student.config.action_dim, device=device, dtype=torch.float32
        )
        with torch.no_grad():
            student.sample_actions(device, obs_to(obs, device), noise=noise.clone(), num_steps=num_steps)
        if (i + 1) % 4 == 0:
            LOGGER.info("calib forward %d/%d", i + 1, n_samples)
    freeze_scales(student)
    LOGGER.info("scales frozen")

    corrs, mses = [], []
    for i, (obs, noise, a_t) in enumerate(zip(calib[:n_samples], noises, teacher_actions)):
        with torch.no_grad():
            a_s = student.sample_actions(device, obs_to(obs, device), noise=noise.clone(), num_steps=num_steps)
        c, m = _corr_mse(a_t, a_s)
        corrs.append(c)
        mses.append(m)
        LOGGER.info("sample %d corr=%.4f mse=%.6f", i, c, m)

    LOGGER.info("running integer-graph audit (2 samples)")
    audit.enable()
    for obs, noise in list(zip(calib[:n_samples], noises))[:2]:
        with torch.no_grad():
            student.sample_actions(device, obs_to(obs, device), noise=noise.clone(), num_steps=num_steps)
    audit.disable()
    audit_report = audit.full_report(student)

    import statistics as stats

    corr_mean = float(stats.fmean(corrs))
    delta = corr_mean - m6_corr
    gate_e2e = corr_mean >= GATE_E2E and corr_mean >= (m6_corr - M6_REGRESSION_TOL)
    summary = {
        "corr_mean": corr_mean,
        "mse_mean": float(stats.fmean(mses)),
        "corr_per_sample": corrs,
        "n_samples": n_samples,
        "num_steps": num_steps,
        "graph": report,
        "m6_corr_mean": m6_corr,
        "delta_vs_m6": delta,
        "audit_gate_pass": audit_report["gate_pass"],
        "audit_violations": audit_report["static"]["violations"],
        "audit_worst_grid_residual": audit_report["runtime"]["worst_grid_residual"],
        "audit_failures": audit_report["runtime"]["failures"],
        "gate_e2e": gate_e2e,
        "gate_pass": bool(gate_e2e and audit_report["gate_pass"]),
        "scheme": getattr(student, "quant_scheme", None),
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "sanity.json").write_text(json.dumps(summary, indent=2))
    (OUT_DIR / "audit.json").write_text(json.dumps(audit_report, indent=2, default=str))
    LOGGER.info(
        "wrote %s gate_pass=%s corr=%.6f delta_m6=%.6f audit=%s",
        OUT_DIR / "sanity.json",
        summary["gate_pass"],
        corr_mean,
        delta,
        audit_report["gate_pass"],
    )
    return summary


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--n-samples", type=int, default=8)
    p.add_argument("--num-steps", type=int, default=8)
    args = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s", force=True)
    assert torch.cuda.is_available()
    s = run_strict_sanity(n_samples=args.n_samples, num_steps=args.num_steps)
    print("\n===== STRICT W16A16 (ROPE + RES16 + AUDIT) SANITY =====")
    print(
        f"corr_mean={s['corr_mean']:.6f}  delta_m6={s['delta_vs_m6']:.6f}  "
        f"audit={s['audit_gate_pass']}  gate_pass={s['gate_pass']}"
    )
    if s["audit_failures"]:
        print("audit failures:")
        for f in s["audit_failures"][:20]:
            print("  -", f)
    print(f"Saved → {OUT_DIR}")


if __name__ == "__main__":
    main()
