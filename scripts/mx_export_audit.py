"""Integer audit + export/reload check for a mixed int16/int8 build (default: mx_B_DL).

  --mode audit   fp32 teacher -> build -> corr vs teacher + integer-graph audit (fp32 carriers,
                 so int8/int16 grid residuals are exact). Writes <out>/audit.json.
  --mode export  serve-path build (bf16, as the LIBERO servers run it) -> reference actions on
                 held-out samples -> export payload. Writes <out>/model.pt + ref_actions.pt.
  --mode load    FRESH process: load the payload (no teacher, no calibration) -> same samples,
                 same noise -> compare to ref_actions.pt. Writes <out>/roundtrip.json.
"""

import collections
import dataclasses
import json
import logging
import pathlib

import torch
import tyro

from openpi.repo_paths import REPO

LOGGER = logging.getLogger("mx_export_audit")

NORMS = r"(input_layernorm|post_attention_layernorm|layer_norm[12]|post_layernorm|(^|\.)norm)$"
VLM_MLP = r"language_model\..*(\.mlp|mlp\.down_proj)$"


@dataclasses.dataclass
class Args:
    mode: str = "audit"
    out: pathlib.Path = REPO / "outputs/int8_ptq/mx_B_DL"
    w16_regex: str = f"{NORMS}|{VLM_MLP}"
    attn_prob_bits: int = 16
    n_eval: int = 8
    num_steps: int = 8


def _opts(args: Args):
    from openpi.full_graph_quant import int8_ptq

    return int8_ptq.Int8Options(
        num_steps=args.num_steps,
        per_channel_weights=True,
        residual_dtype="int16",
        attn_core16=True,
        attn_prob_bits=args.attn_prob_bits,
        w16_regex=args.w16_regex,
    )


def _held_and_noise(model, args: Args, device: str):
    from openpi.full_graph_quant.int_sim.calib import load_calib

    held = load_calib(64)[64 - args.n_eval :]
    torch.manual_seed(1)
    noises = [
        torch.randn(1, model.config.action_horizon, model.config.action_dim, device=device, dtype=torch.float32)
        for _ in held
    ]
    return held, noises


def _run(model, held, noises, args, device):
    from openpi.full_graph_quant.int_sim.calib import obs_to

    with torch.no_grad():
        return [
            model.sample_actions(device, obs_to(o, device), noise=n.clone(), num_steps=args.num_steps).float().cpu()
            for o, n in zip(held, noises, strict=True)
        ]


def audit(args: Args, device: str) -> None:
    from openpi.full_graph_quant import int8_ptq
    from openpi.full_graph_quant.int_sim import audit as au
    from openpi.full_graph_quant.int_sim.calib import load_calib
    from openpi.full_graph_quant.int_sim.strict_sanity import _corr_mse, _load_teacher_fp32

    model = _load_teacher_fp32(device)
    held, noises = _held_and_noise(model, args, device)
    teacher = _run(model, held, noises, args, device)
    report = int8_ptq.build_int8(model, load_calib(64), device, _opts(args))
    student = _run(model, held, noises, args, device)
    corrs = [_corr_mse(a, b)[0] for a, b in zip(teacher, student, strict=True)]

    au.enable()
    _run(model, held[:2], noises[:2], args, device)
    au.disable()
    rep = au.full_report(model)

    by_q = collections.Counter(v["qmax"] for v in rep["runtime"]["sites"].values())
    out = {
        "gate_pass": rep["gate_pass"],
        "static_violations": rep["static"]["violations"],
        "static_review": rep["static"]["review"],
        "patches": rep["static"]["patches"],
        "runtime_failures": rep["runtime"]["failures"],
        "worst_grid_residual": rep["runtime"]["worst_grid_residual"],
        "n_runtime_sites": rep["runtime"]["n_recorded_sites"],
        "sites_by_qmax": {str(k): v for k, v in sorted(by_q.items())},
        "corr_fp32_mean": sum(corrs) / len(corrs),
        "corr_fp32_per_sample": corrs,
        "int8_linear_param_frac": report.get("int8_linear_param_frac"),
        "w16_modules": report.get("w16_modules"),
        "full": rep,
    }
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "audit.json").write_text(json.dumps(out, indent=2, default=str))
    LOGGER.info(
        "audit gate=%s violations=%d failures=%d worst_resid=%.2e sites=%d by_qmax=%s corr=%.4f",
        out["gate_pass"], len(out["static_violations"]), len(out["runtime_failures"]),
        out["worst_grid_residual"], out["n_runtime_sites"], out["sites_by_qmax"], out["corr_fp32_mean"],
    )


def export(args: Args, device: str) -> None:
    from openpi.full_graph_quant import int8_ptq
    from openpi.full_graph_quant.int_sim.calib import load_calib
    from openpi.full_graph_quant.int_sim.export import export_int_graph
    from openpi.policies import policy_config as _policy_config
    from openpi.training import config as _config

    policy = _policy_config.create_trained_policy(
        _config.get_config("pi05_libero"),
        str(REPO / "outputs/teacher_pytorch"),
        sample_kwargs={"num_steps": args.num_steps},
        pytorch_device=device,
    )
    model = policy._model  # noqa: SLF001
    report = int8_ptq.build_int8(model, load_calib(64), device, _opts(args))
    held, noises = _held_and_noise(model, args, device)
    ref = _run(model, held, noises, args, device)
    args.out.mkdir(parents=True, exist_ok=True)
    torch.save({"actions": ref, "noises": [n.cpu() for n in noises]}, args.out / "ref_actions.pt")
    meta = export_int_graph(
        model,
        args.out / "model.pt",
        options=model.graph_options,
        graph_report=report["graph"],
        extra_meta={"variant": "int8", "int8_options": dataclasses.asdict(_opts(args))},
    )
    LOGGER.info("exported %s (%d tensors)", args.out / "model.pt", meta["n_tensors"])


def load(args: Args, device: str) -> None:
    from openpi.full_graph_quant.int_sim.export import load_int_graph

    model, _ = load_int_graph(args.out / "model.pt", device=device)
    ref = torch.load(args.out / "ref_actions.pt")
    held, _ = _held_and_noise(model, args, device)
    noises = [n.to(device) for n in ref["noises"]]
    got = _run(model, held, noises, args, device)
    diffs = [float((a - b).abs().max()) for a, b in zip(ref["actions"], got, strict=True)]
    out = {"max_abs_diff_per_sample": diffs, "bit_identical": all(d == 0.0 for d in diffs)}
    (args.out / "roundtrip.json").write_text(json.dumps(out, indent=2))
    LOGGER.info("reload: bit_identical=%s max_abs_diff=%s", out["bit_identical"], max(diffs))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s", force=True)
    a = tyro.cli(Args)
    {"audit": audit, "export": export, "load": load}[a.mode](a, "cuda")
