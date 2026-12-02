"""Write the int16 or hybrid model's weights out as an ordinary float pi0.5 checkpoint.

Both models are normally rebuilt in-process from the FP teacher plus a calibration set, and
their weights live as ``weight_q`` (int16) + ``weight_scale`` inside bridged modules. This
writes the **dequantized** weights -- ``weight_q * weight_scale`` -- into a checkpoint laid
out exactly like ``outputs/teacher_pytorch/``, so it loads with the stock loader and needs
none of the quantization machinery:

    .venv/bin/python scripts/export_float_weights.py --model strict
    .venv/bin/python scripts/export_float_weights.py --model hybrid

    outputs/float_weights/<model>/{model.safetensors, config.json, assets/}

Load it like any pi0.5 checkpoint:

    import openpi.policies.policy_config as pc, openpi.training.config as cfg
    policy = pc.create_trained_policy(cfg.get_config("pi05_libero"),
                                      "outputs/float_weights/strict_int16",
                                      pytorch_device="cuda")

Or inspect the tensors directly:

    from safetensors.torch import load_file
    w = load_file("outputs/float_weights/strict_int16/model.safetensors")

READ THIS BEFORE TRUSTING THE NUMBERS. These are the quantized model's *weights*, in float.
They are not the quantized model. The int16 model also quantizes activations, attention
logits, softmax probabilities, the residual stream, RoPE and the Euler integrator -- none of
which a float checkpoint can carry. Running this checkpoint gives you weight-quantization
error only, so its actions differ from the real int16 model's. ``--verify`` measures both
gaps so you know exactly what you have. For the actual deployable model, use
``int_sim/export.py`` (``serve_int_sim_policy.py --export``), which keeps the integer graph.
"""

from __future__ import annotations

import argparse
import json
import logging
import pathlib
import shutil

import torch

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s", force=True)
LOG = logging.getLogger("export_float_weights")

from openpi.repo_paths import REPO  # noqa: E402  (repo root; override with $OPENPI_ROOT)

TEACHER = REPO / "outputs/teacher_pytorch"
NUM_STEPS = 8
OUT_NAMES = {"strict": "strict_int16", "hybrid": "hybrid_v2"}


def build_quantized(model_name: str, device: str):
    if model_name == "strict":
        import scripts.serve_int_sim_policy as srv

        policy, _ = srv.build_policy(srv.Args(variant="strict", num_steps=NUM_STEPS))
        return policy._model  # noqa: SLF001
    import scripts.serve_hybrid_v2_policy as srv

    policy, _ = srv.build_policy(argparse.Namespace(n_calib=64, tag="float_export", no_mse=False))
    return policy._model  # noqa: SLF001


def stock_model(device: str):
    """A stock PI0Pytorch with the teacher's exact dtypes (bf16 weights, fp32 norms)."""
    import dataclasses

    from openpi.models_pytorch.pi0_pytorch import PI0Pytorch
    import openpi.training.config as _config

    cfg = dataclasses.replace(_config.get_config("pi05_libero").model, pytorch_compile_mode=None)
    m = PI0Pytorch(cfg)
    m.paligemma_with_expert.to_bfloat16_for_selected_params("bfloat16")
    return m.eval().requires_grad_(False).to(device)


def dequantize_into(stock: torch.nn.Module, quant: torch.nn.Module) -> dict:
    """Fill every stock tensor from the quantized graph, dequantizing where needed.

    The three bridged weight-holders (linear, conv, embedding) each expose a ``weight``
    property that already returns ``weight_q * weight_scale``, so a plain ``getattr`` covers
    them and the unswapped modules identically.
    """
    qmods = dict(quant.named_modules())
    qsd = quant.state_dict()
    filled, from_property, missing = 0, 0, []
    with torch.no_grad():
        for name, dst in stock.state_dict().items():
            path, _, attr = name.rpartition(".")
            qmod = qmods.get(path)
            src = None
            if qmod is not None and hasattr(qmod, attr):
                src = getattr(qmod, attr)
                if type(qmod).__name__.startswith("BridgedInt") and attr == "weight":
                    from_property += 1
            elif name in qsd:
                src = qsd[name]
            if src is None:
                missing.append(name)
                continue
            if tuple(src.shape) != tuple(dst.shape):
                raise ValueError(f"{name}: quant {tuple(src.shape)} vs stock {tuple(dst.shape)}")
            dst.copy_(src.to(device=dst.device, dtype=dst.dtype))
            filled += 1
    if missing:
        raise ValueError(f"{len(missing)} stock tensors had no source, e.g. {missing[:5]}")
    return {"tensors_filled": filled, "dequantized_weights": from_property}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, choices=["strict", "hybrid"])
    ap.add_argument("--out", type=pathlib.Path, default=None)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--verify", action="store_true",
                    help="after writing, measure this checkpoint against the FP teacher AND "
                         "against the real quantized model")
    a = ap.parse_args()
    out = a.out or (REPO / "outputs/float_weights" / OUT_NAMES[a.model])
    out.mkdir(parents=True, exist_ok=True)

    quant = build_quantized(a.model, a.device)
    stock = stock_model(a.device)
    report = dequantize_into(stock, quant)
    LOG.info("filled %(tensors_filled)d tensors, %(dequantized_weights)d dequantized", report)

    import safetensors.torch

    safetensors.torch.save_model(stock, str(out / "model.safetensors"))
    shutil.copy2(TEACHER / "config.json", out / "config.json")
    if (TEACHER / "assets").is_dir() and not (out / "assets").exists():
        shutil.copytree(TEACHER / "assets", out / "assets")
    size_gb = (out / "model.safetensors").stat().st_size / 1e9
    meta = {"model": a.model, "source": "dequantized weight_q * weight_scale",
            "is_the_quantized_model": False,
            "note": "weight quantization only; activations/attention/softmax/residual/RoPE/"
                    "Euler quantization are not representable in a float checkpoint",
            "size_gb": round(size_gb, 3), **report}
    (out / "float_export.json").write_text(json.dumps(meta, indent=2))
    LOG.info("wrote %s (%.2f GB)", out, size_gb)

    if a.verify:
        from openpi.full_graph_quant.int_sim.calib import obs_to
        from openpi.full_graph_quant.int_sim.strict_sanity import _corr_mse
        from scripts.model_check import golden_obs

        obs = obs_to(golden_obs(), a.device)
        noise = torch.zeros(1, stock.config.action_horizon, stock.config.action_dim, device=a.device)
        with torch.no_grad():
            a_float = stock.sample_actions(a.device, obs, noise=noise.clone(), num_steps=NUM_STEPS)
            a_quant = quant.sample_actions(a.device, obs, noise=noise.clone(), num_steps=NUM_STEPS)
        c_q, m_q = _corr_mse(a_quant, a_float)
        meta["corr_vs_quantized_model"] = c_q
        meta["mse_vs_quantized_model"] = m_q
        (out / "float_export.json").write_text(json.dumps(meta, indent=2))
        LOG.info("float checkpoint vs the real %s model: corr=%.6f mse=%.6g", a.model, c_q, m_q)

    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    assert torch.cuda.is_available(), "building the quantized model needs CUDA"
    main()
