"""Block-Importance probe for any pi0.5 PyTorch checkpoint.

BI_i = 1 - E_tokens[ cos( h_in_i, h_out_i ) ]  over the Gemma-2B VLM prefix, on the FIXED
LIBERO calibration set. Inputs are held constant across checkpoints on purpose: feeding the
identical images+prompts through different weights isolates the fine-tune's effect on which
blocks are redundant (a cross-model comparison, not a per-model deployment measurement).

Reuses the exact forward + BI math from gen_candidates so numbers are directly comparable to
the round-1 pi05_libero table.

Usage:
  python -m openpi.pruning.bi_probe --ckpt outputs/droid_pytorch --label pi05_droid
"""

import argparse
import json
import pathlib

import torch
import torch.nn.functional as F

from openpi.pruning import common


def bi_for_checkpoint(ckpt: pathlib.Path, device: str = "cuda", calib_path: str | None = None):
    import openpi.training.config as _config
    from openpi.models_pytorch.pi0_pytorch import PI0Pytorch

    # VLM state_dict is shape-identical across pi05 variants, so the libero config loads any
    # pi05 checkpoint's Gemma-2B + SigLIP correctly (action-head shapes are horizon-invariant).
    model = PI0Pytorch(_config.get_config("pi05_libero").model)
    import safetensors.torch
    safetensors.torch.load_model(model, str(ckpt / "model.safetensors"))
    model.paligemma_with_expert.to_bfloat16_for_selected_params("bfloat16")
    model.eval().requires_grad_(False).to(device)
    model.paligemma_with_expert.paligemma.language_model.config._attn_implementation = "eager"  # noqa: SLF001

    raw = torch.load(calib_path, weights_only=False) if calib_path else common.build_calibration_set()
    calib = [common.obs_to(b, device) for b in raw]
    prefixes = [common.prepare_prefix(model, b) for b in calib]
    lm = common.teacher_lm(model)

    bi_num, bi_cnt = torch.zeros(common.NUM_LAYERS), 0
    with torch.no_grad():
        for p in prefixes:
            out = common.lm_forward(lm, p, output_hidden_states=True)
            hs, valid = out.hidden_states, p["pad_masks"]
            for i in range(common.NUM_LAYERS):
                h_in, h_out = hs[i][valid].float(), hs[i + 1][valid].float()
                bi_num[i] += (1.0 - F.cosine_similarity(h_in, h_out, dim=-1)).sum().item()
            bi_cnt += int(valid.sum())
    return (bi_num / bi_cnt).tolist()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--calib", default=None, help="calibration .pt (default: LIBERO set)")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    bi = bi_for_checkpoint(pathlib.Path(args.ckpt), args.device, args.calib)
    out = common.OUTPUTS / f"bi_{args.label}.json"
    out.write_text(json.dumps({"label": args.label, "ckpt": args.ckpt, "bi": bi}, indent=2))

    print(f"\nBI_{args.label} (block: value):")
    for i, v in enumerate(bi):
        print(f"  block {i:2d}: {v:.4f}")
    core = bi[1:17]
    import statistics as st
    print(f"\nmedian(1-16)={st.median(core):.4f} mean={st.fmean(core):.4f} "
          f"min={min(core):.4f}@{core.index(min(core)) + 1} max={max(core):.4f}@{core.index(max(core)) + 1}")
    print(f"BI_PROBE_DONE -> {out}")


if __name__ == "__main__":
    main()
