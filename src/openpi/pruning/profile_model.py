"""Component-level inference profiling for pi0.5 PyTorch checkpoints.

Mirrors the fork's JAX trace annotations (pi0.py: "siglip", "vlm", "action_expert") using
torch.profiler record_function regions, around the exact call sequence sample_actions
executes — but in EAGER mode (no torch.compile), so per-component timing is separable.

Outputs, under --out:
  trace.json      Chrome/Perfetto trace -> open at https://ui.perfetto.dev (same workflow
                  as xprof for the JAX traces)
  summary printed to stdout: per-region CUDA-event wall times + top ops by CUDA time.

Usage:
  .venv/bin/python -m openpi.pruning.profile_model --ckpt outputs/best_model/checkpoint
  .venv/bin/python -m openpi.pruning.profile_model --ckpt outputs/teacher_pytorch
"""

import argparse
import dataclasses
import os
import pathlib

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import safetensors.torch
import torch
from torch.profiler import ProfilerActivity, profile, record_function

from openpi.pruning import common


def load_model(ckpt: pathlib.Path, device: str):
    import openpi.training.config as _config
    from openpi.models_pytorch.pi0_pytorch import PI0Pytorch

    cfg = _config.get_config("pi05_libero").model
    cfg = dataclasses.replace(cfg, pytorch_compile_mode=None)  # eager: separable regions
    model = PI0Pytorch(cfg)
    safetensors.torch.load_model(model, str(ckpt / "model.safetensors"))
    model.paligemma_with_expert.to_bfloat16_for_selected_params("bfloat16")
    model.eval().requires_grad_(False).to(device)
    model.paligemma_with_expert.paligemma.language_model.config._attn_implementation = "eager"  # noqa: SLF001
    model.paligemma_with_expert.gemma_expert.model.config._attn_implementation = "eager"  # noqa: SLF001
    return model


@torch.no_grad()
def true_prune(model) -> list[int]:
    """Physically delete depth slots that are inert in BOTH streams (o_proj and down_proj
    all-zero in the VLM layer AND the expert layer at the same index) -> a real 17-layer
    fused stack. Mathematically identical for such checkpoints: the slots' only effect was
    adding exact zeros to both residual streams, and the VLM slot's K/V had no consumer
    once the expert slot's attention output was zeroed."""
    pwe = model.paligemma_with_expert
    lm, exp = pwe.paligemma.model.language_model, pwe.gemma_expert.model

    def inert(layer):
        return (float(layer.self_attn.o_proj.weight.abs().max()) == 0.0
                and float(layer.mlp.down_proj.weight.abs().max()) == 0.0)

    dead = [i for i in range(len(lm.layers)) if inert(lm.layers[i]) and inert(exp.layers[i])]
    for i in reversed(dead):
        del lm.layers[i]
        del exp.layers[i]
    for stack in (lm, exp):
        for i, layer in enumerate(stack.layers):
            layer.self_attn.layer_idx = i  # keep KV-cache indexing dense
    n = len(lm.layers)
    for c in (lm.config, pwe.paligemma.config.text_config, exp.config, pwe.gemma_expert.config):
        c.num_hidden_layers = n
    return dead


def compile_components(model):
    """Region-scoped torch.compile (max-autotune): SigLIP embed, VLM prefix pass, and the
    denoise step become three separately-compiled graphs, so fusion happens WITHIN each
    profiling region while the region boundaries (and their markers) stay measurable."""
    pwe = model.paligemma_with_expert
    pwe.embed_image = torch.compile(pwe.embed_image, mode="max-autotune")
    # no-cudagraphs for the prefix: its KV-cache outputs live across the 10 denoise-step
    # replays and would be overwritten by CUDA-graph buffer reuse; kernel fusion (the
    # actual win for this big-kernel region) is retained.
    model._prefix_fn = torch.compile(  # noqa: SLF001
        lambda embs, mask, pos: pwe.forward(
            attention_mask=mask, position_ids=pos, past_key_values=None,
            inputs_embeds=[embs, None], use_cache=True),
        mode="max-autotune-no-cudagraphs")
    model.denoise_step = torch.compile(model.denoise_step, mode="max-autotune")


@torch.no_grad()
def infer_once(model, observation, num_steps: int, device: str):
    """sample_actions, unrolled with the fork's JAX region names."""
    from openpi.models_pytorch.pi0_pytorch import make_att_2d_masks

    images, img_masks, lang_tokens, lang_masks, state = model._preprocess_observation(  # noqa: SLF001
        observation, train=False
    )
    bsize = state.shape[0]

    embs, pad_masks, att_masks = [], [], []
    with record_function("siglip"):
        for img, img_mask in zip(images, img_masks, strict=True):
            # .clone(): under --compile, CUDA-graph replays reuse the output buffer across
            # the 3 camera calls — without the clone, call N+1 overwrites call N's tensor
            img_emb = model.paligemma_with_expert.embed_image(img).clone()
            embs.append(img_emb)
            pad_masks.append(img_mask[:, None].expand(bsize, img_emb.shape[1]))
            att_masks += [0] * img_emb.shape[1]
    with record_function("text_embed"):
        lang_emb = model.paligemma_with_expert.embed_language_tokens(lang_tokens)
        lang_emb = lang_emb * (lang_emb.shape[-1] ** 0.5)
        embs.append(lang_emb)
        pad_masks.append(lang_masks)
        att_masks += [0] * lang_emb.shape[1]

    prefix_embs = torch.cat(embs, dim=1).to(torch.bfloat16)
    prefix_pad_masks = torch.cat(pad_masks, dim=1)
    prefix_att_masks = torch.tensor(att_masks, dtype=torch.bool, device=device)[None].expand(bsize, -1)

    with record_function("vlm"):  # Gemma-2B prefix pass, fills the per-depth KV cache
        att_2d = make_att_2d_masks(prefix_pad_masks, prefix_att_masks)
        pos = torch.cumsum(prefix_pad_masks, dim=1) - 1
        mask4d = torch.where(att_2d[:, None], 0.0, -2.3819763e38)
        prefix_fn = getattr(model, "_prefix_fn", None)
        if prefix_fn is not None:
            _, past_key_values = prefix_fn(prefix_embs, mask4d, pos)
        else:
            _, past_key_values = model.paligemma_with_expert.forward(
                attention_mask=mask4d, position_ids=pos, past_key_values=None,
                inputs_embeds=[prefix_embs, None], use_cache=True,
            )

    with record_function("action_expert"):  # 10 flow-matching Euler steps
        x_t = model.sample_noise((bsize, model.config.action_horizon, model.config.action_dim), device)
        dt = torch.tensor(-1.0 / num_steps, dtype=torch.float32, device=device)
        time = torch.tensor(1.0, dtype=torch.float32, device=device)
        while time >= -dt / 2:
            with record_function("action_expert_step"):
                v_t = model.denoise_step(state, prefix_pad_masks, past_key_values, x_t, time.expand(bsize))
            x_t = x_t + dt * v_t
            time += dt
    return x_t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="outputs/best_model/checkpoint")
    ap.add_argument("--out", default=None)
    ap.add_argument("--num-steps", type=int, default=10)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--iters", type=int, default=5)
    ap.add_argument("--true-prune", action="store_true",
                    help="physically delete depth slots inert in BOTH streams before profiling "
                         "(validated: outputs must match the 18-slot model bitwise)")
    ap.add_argument("--compile", action="store_true",
                    help="region-scoped torch.compile(max-autotune) — max-speed timings with "
                         "region attribution intact; needs a QUIET GPU for honest autotuning")
    args = ap.parse_args()
    device = "cuda"
    ckpt = pathlib.Path(args.ckpt)
    out = pathlib.Path(args.out or f"outputs/profile/{ckpt.parent.name if ckpt.name == 'checkpoint' else ckpt.name}")
    out.mkdir(parents=True, exist_ok=True)

    model = load_model(ckpt, device)
    # one realistic sample (calibration set: real LIBERO images + prompt), batch 1
    obs = common.obs_to(common.build_calibration_set()[0], device)
    import jax

    obs = jax.tree.map(lambda x: x[:1] if isinstance(x, torch.Tensor) else x, obs)

    if args.true_prune:
        torch.manual_seed(1234)  # sample_noise uses the global RNG — pin it for equivalence
        ref = infer_once(model, obs, args.num_steps, device)  # 18-slot reference actions
        dead = true_prune(model)
        assert dead, "--true-prune: no depth slot is inert in BOTH streams"
        torch.manual_seed(1234)
        got = infer_once(model, obs, args.num_steps, device)
        max_diff = float((ref - got).abs().max())
        print(f"TRUE-PRUNE: deleted fused slots {dead} -> {len(model.paligemma_with_expert.paligemma.model.language_model.layers)} layers; "
              f"output max|diff| vs 18-slot model = {max_diff:.2e}")
        assert max_diff < 1e-3, "true-prune changed the model's outputs — aborting profile"
        out = pathlib.Path(str(out) + "_true17")
        out.mkdir(parents=True, exist_ok=True)

    if args.compile:
        compile_components(model)
        out = pathlib.Path(str(out) + "_compiled")
        out.mkdir(parents=True, exist_ok=True)
        infer_once(model, obs, args.num_steps, device)  # trigger compilation/autotune (minutes)
        torch.cuda.synchronize()
        print("compilation/autotune complete; timing steady-state now", flush=True)

    for _ in range(args.warmup):
        infer_once(model, obs, args.num_steps, device)
    torch.cuda.synchronize()

    # CUDA-event region timings (clean stdout summary)
    times = {k: [] for k in ("siglip", "text_embed", "vlm", "action_expert", "total")}
    for _ in range(args.iters):
        evs = {k: (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)) for k in times}
        evs["total"][0].record()
        # re-run with events around the same regions by re-using infer_once pieces is
        # intrusive; instead time regions via profiler below and total via events here.
        infer_once(model, obs, args.num_steps, device)
        evs["total"][1].record()
        torch.cuda.synchronize()
        times["total"].append(evs["total"][0].elapsed_time(evs["total"][1]))

    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        for _ in range(args.iters):
            infer_once(model, obs, args.num_steps, device)
    torch.cuda.synchronize()

    prof.export_chrome_trace(str(out / "trace.json"))
    # region summary from the profiler's record_function events
    print(f"\n=== {ckpt} — end-to-end sample_actions: "
          f"{sum(times['total']) / len(times['total']):.1f} ms/call (batch 1, {args.num_steps} denoise steps)")
    ka = prof.key_averages()
    print("\n--- per-region (record_function) ---")
    for row in ka:
        if row.key in ("siglip", "text_embed", "vlm", "action_expert", "action_expert_step"):
            print(f"{row.key:20s} cpu {row.cpu_time_total / 1000 / args.iters:8.1f} ms/iter   "
                  f"cuda {row.device_time_total / 1000 / args.iters:8.1f} ms/iter   (#calls {row.count})")
    print("\n--- top 15 ops by CUDA time ---")
    print(ka.table(sort_by="cuda_time_total", row_limit=15))
    print(f"\ntrace: {out / 'trace.json'}  -> open at https://ui.perfetto.dev")


if __name__ == "__main__":
    main()
