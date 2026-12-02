"""Open-loop ablation for the all-int8 PTQ arms: action corr / MSE vs the FP teacher.

One arm per process (run four in parallel, one per GPU). The reference is the UNMODIFIED FP
teacher (before ReSpin or any fold), on held-out calibration-pool samples that no arm
calibrates on: calibration uses samples [0, n_calib), the eval uses [64 - n_eval, 64).
Same noise per sample for teacher and student.

  CUDA_VISIBLE_DEVICES=0 .venv/bin/python scripts/int8_ablation.py --arm control
  CUDA_VISIBLE_DEVICES=1 .venv/bin/python scripts/int8_ablation.py --arm sq --smoothquant-alpha 0.5

Writes outputs/int8_ptq/ablation_<arm>.json.
"""

import dataclasses
import json
import logging
import statistics
import time

import torch
import tyro

from openpi.repo_paths import REPO

LOGGER = logging.getLogger("int8_ablation")
OUT = REPO / "outputs/int8_ptq"


@dataclasses.dataclass
class Args:
    arm: str = "control"
    # "int8" = all-int8 PTQ (int8_ptq.build_int8); "strict" = the int16 reference build.
    model: str = "int8"
    n_eval: int = 24
    n_calib: int = 40
    num_steps: int = 8
    attn_prob_bits: int = 8
    mse_weight_clip: bool = True
    smoothquant_alpha: float | None = None
    time_keyed_residual: bool = False
    per_channel: bool = False
    per_channel_alpha: float = 1.0
    per_channel_weights: bool = False
    w16_prefixes: tuple[str, ...] = ()
    w16_regex: str | None = None
    attn_core16: bool = False
    default_precision: str | None = None
    w8a16_regex: str | None = None
    residual_dtype: str = "int8"
    respin: bool = True


def _corr_mse(a: torch.Tensor, b: torch.Tensor) -> tuple[float, float]:
    from openpi.full_graph_quant.int_sim.strict_sanity import _corr_mse as cm  # noqa: PLC0415

    return cm(a, b)


def main(args: Args) -> None:
    from openpi.full_graph_quant import int8_ptq
    from openpi.full_graph_quant.int_sim.calib import load_calib, obs_to
    from openpi.policies import policy_config as _policy_config
    from openpi.training import config as _config

    device = "cuda"
    t0 = time.time()
    policy = _policy_config.create_trained_policy(
        _config.get_config("pi05_libero"),
        str(REPO / "outputs/teacher_pytorch"),
        sample_kwargs={"num_steps": args.num_steps},
        pytorch_device=device,
    )
    model = policy._model  # noqa: SLF001
    calib = load_calib(64)
    held = calib[64 - args.n_eval :]
    if args.n_calib > 64 - args.n_eval:
        raise ValueError(f"n_calib={args.n_calib} overlaps the {args.n_eval} held-out samples")

    torch.manual_seed(1)
    noises = [
        torch.randn(1, model.config.action_horizon, model.config.action_dim, device=device, dtype=torch.float32)
        for _ in held
    ]
    teacher = []
    with torch.no_grad():
        for obs, nz in zip(held, noises, strict=True):
            teacher.append(model.sample_actions(device, obs_to(obs, device), noise=nz.clone(), num_steps=args.num_steps).float().cpu())
    LOGGER.info("teacher actions on %d held-out samples", len(teacher))

    opts = int8_ptq.Int8Options(
        num_steps=args.num_steps,
        n_calib=args.n_calib,
        respin=args.respin,
        mse_weight_clip=args.mse_weight_clip,
        attn_prob_bits=args.attn_prob_bits,
        smoothquant_alpha=args.smoothquant_alpha,
        time_keyed_residual=args.time_keyed_residual,
        per_channel=args.per_channel,
        per_channel_alpha=args.per_channel_alpha,
        per_channel_weights=args.per_channel_weights,
        w16_prefixes=args.w16_prefixes,
        w16_regex=args.w16_regex,
        attn_core16=args.attn_core16,
        default_precision=args.default_precision,
        w8a16_regex=args.w8a16_regex,
        residual_dtype=args.residual_dtype,
        int16_reference=(args.model == "strict"),
    )
    report = int8_ptq.build_int8(model, calib, device, opts)

    corrs, mses = [], []
    with torch.no_grad():
        for obs, nz, a_t in zip(held, noises, teacher, strict=True):
            a_s = model.sample_actions(device, obs_to(obs, device), noise=nz.clone(), num_steps=args.num_steps)
            c, m = _corr_mse(a_t, a_s)
            corrs.append(c)
            mses.append(m)
    finite = [c for c in corrs if c == c]
    out = {
        "arm": args.arm,
        "args": dataclasses.asdict(args),
        "corr_mean": statistics.fmean(finite) if finite else float("nan"),
        "corr_median": statistics.median(finite) if finite else float("nan"),
        "corr_std": statistics.pstdev(finite) if len(finite) > 1 else 0.0,
        "mse_mean": statistics.fmean(mses),
        "corr_per_sample": corrs,
        "n_nan": len(corrs) - len(finite),
        "build_report": {k: v for k, v in report.items() if k != "graph"},
        "minutes": (time.time() - t0) / 60,
    }
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"ablation_{args.arm}.json"
    path.write_text(json.dumps(out, indent=2, default=str))
    LOGGER.info("arm=%s corr=%.4f±%.4f mse=%.5f -> %s", args.arm, out["corr_mean"], out["corr_std"], out["mse_mean"], path)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s", force=True)
    main(tyro.cli(Args))
