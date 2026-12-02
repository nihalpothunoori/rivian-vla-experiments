"""Memory-lean JAX(orbax) -> PyTorch(safetensors) conversion of the pi05_libero checkpoint.

Why this exists: the stock `examples/convert_jax_model_to_pytorch.py` holds the fp32 numpy
param tree (~12.7 GB), a fp32 torch model (~13 GB) and remapped tensor copies resident at
the same time — >29 GB host RSS — and was OOM-killed (exit 137) on this 30 GB box.

This converter keeps host peak ~= 14 GB:
  1. build PI0Pytorch (bf16 weights + fp32 norms, exactly the serving numerics) and move it
     to the GPU (idle during setup; ~6.7 GB VRAM),
  2. orbax-restore the fp32 numpy params (~12.7 GB host),
  3. remap tensor-by-tensor into the CUDA model via `param.data.copy_()` (casts + uploads),
     freeing each numpy group as soon as it is consumed,
  4. move the model to CPU, `safetensors.torch.save_model`, copy norm-stat assets.

The key mapping is ported 1:1 from the stock script's `slice_paligemma_state_dict` /
`slice_gemma_state_dict` / projection handling (pi05 branch). Every model parameter must be
written exactly once — anything missing or left over is a hard error (no strict=False holes).

Numerics note: weights are saved bf16 (norms / vision patch+pos embeddings / projections
fp32) which is bit-identical to what the stock fp32 file becomes after the serving path's
`to_bfloat16_for_selected_params("bfloat16")` cast. File is ~6.7 GB instead of 13 GB.
"""

import gc
import json
import pathlib
import shutil

import numpy as np
import torch

TEACHER_JAX = pathlib.Path("~/.cache/openpi/openpi-assets/checkpoints/pi05_libero").expanduser()
from openpi.repo_paths import REPO  # repo root; override with $OPENPI_ROOT
OUT = REPO / "outputs/teacher_pytorch"

VLM = "paligemma_with_expert.paligemma.model"
VIS = f"{VLM}.vision_tower.vision_model"
LLM = f"{VLM}.language_model"
EXP = "paligemma_with_expert.gemma_expert.model"


def main():
    import argparse

    import openpi.models.model as _model
    import openpi.training.config as _config
    from openpi.models_pytorch.pi0_pytorch import PI0Pytorch

    global TEACHER_JAX, OUT
    ap = argparse.ArgumentParser(description="lean JAX->PT converter for any pi0.5 checkpoint")
    ap.add_argument("--src", default=str(TEACHER_JAX), help="orbax checkpoint dir (has params/ + assets/)")
    ap.add_argument("--out", default=str(OUT), help="output dir for model.safetensors + assets/")
    ap.add_argument("--config", default="pi05_libero",
                    help="config for the target model_config; any pi05 config works — the VLM "
                         "state_dict is shape-identical across pi05 variants")
    args = ap.parse_args()
    TEACHER_JAX = pathlib.Path(args.src).expanduser()
    OUT = pathlib.Path(args.out).expanduser()

    assert torch.cuda.is_available(), "lean converter stages weights on the GPU; none found"
    device = "cuda"

    model_config = _config.get_config(args.config).model
    assert model_config.pi05

    print("[1/5] building PI0Pytorch (bf16 + fp32 norms) on GPU ...", flush=True)
    model = PI0Pytorch(model_config)  # transient fp32 host peak ~13 GB, then bf16
    model.eval().requires_grad_(False)
    model.to(device)
    gc.collect()
    torch.cuda.empty_cache()

    params = dict(model.named_parameters())
    written: set[str] = set()

    def put(pt_key: str, arr: np.ndarray):
        p = params[pt_key]
        t = torch.from_numpy(np.ascontiguousarray(arr))
        assert tuple(t.shape) == tuple(p.shape), f"{pt_key}: {tuple(t.shape)} vs {tuple(p.shape)}"
        with torch.no_grad():
            p.data.copy_(t)  # casts fp32 -> param dtype and uploads to cuda
        written.add(pt_key)

    print("[2/5] orbax-restoring fp32 numpy params ...", flush=True)
    jax_params = _model.restore_params(TEACHER_JAX / "params", restore_type=np.ndarray, dtype="float32")
    pg = jax_params["PaliGemma"]

    # ---------------- SigLIP vision tower (mapping = stock slice_paligemma_state_dict) ----
    print("[3/5] remapping tensors ...", flush=True)
    img = pg["img"]
    put(f"{VIS}.embeddings.patch_embedding.weight", img["embedding"]["kernel"].transpose(3, 2, 0, 1))
    put(f"{VIS}.embeddings.patch_embedding.bias", img["embedding"]["bias"])
    put(f"{VIS}.embeddings.position_embedding.weight", img["pos_embedding"].reshape(-1, 1152))

    enc = img["Transformer"]["encoderblock"]
    n_vis = enc["LayerNorm_0"]["scale"].shape[0]  # 27
    groups = {
        "ln1w": enc["LayerNorm_0"]["scale"],
        "ln1b": enc["LayerNorm_0"]["bias"],
        "ln2w": enc["LayerNorm_1"]["scale"],
        "ln2b": enc["LayerNorm_1"]["bias"],
        "fc1w": enc["MlpBlock_0"]["Dense_0"]["kernel"],
        "fc1b": enc["MlpBlock_0"]["Dense_0"]["bias"],
        "fc2w": enc["MlpBlock_0"]["Dense_1"]["kernel"],
        "fc2b": enc["MlpBlock_0"]["Dense_1"]["bias"],
        "kw": enc["MultiHeadDotProductAttention_0"]["key"]["kernel"],
        "kb": enc["MultiHeadDotProductAttention_0"]["key"]["bias"],
        "vw": enc["MultiHeadDotProductAttention_0"]["value"]["kernel"],
        "vb": enc["MultiHeadDotProductAttention_0"]["value"]["bias"],
        "qw": enc["MultiHeadDotProductAttention_0"]["query"]["kernel"],
        "qb": enc["MultiHeadDotProductAttention_0"]["query"]["bias"],
        "ow": enc["MultiHeadDotProductAttention_0"]["out"]["kernel"],
        "ob": enc["MultiHeadDotProductAttention_0"]["out"]["bias"],
    }
    for i in range(n_vis):
        L = f"{VIS}.encoder.layers.{i}"
        put(f"{L}.layer_norm1.weight", groups["ln1w"][i].transpose())
        put(f"{L}.layer_norm1.bias", groups["ln1b"][i])
        put(f"{L}.layer_norm2.weight", groups["ln2w"][i].transpose())
        put(f"{L}.layer_norm2.bias", groups["ln2b"][i])
        put(f"{L}.mlp.fc1.weight", groups["fc1w"][i].transpose())
        put(f"{L}.mlp.fc1.bias", groups["fc1b"][i])
        put(f"{L}.mlp.fc2.weight", groups["fc2w"][i].transpose())
        put(f"{L}.mlp.fc2.bias", groups["fc2b"][i])
        put(f"{L}.self_attn.k_proj.weight", groups["kw"][i].reshape(-1, 1152).transpose())
        put(f"{L}.self_attn.k_proj.bias", groups["kb"][i].reshape(-1))
        put(f"{L}.self_attn.v_proj.weight", groups["vw"][i].reshape(-1, 1152).transpose())
        put(f"{L}.self_attn.v_proj.bias", groups["vb"][i].reshape(-1))
        put(f"{L}.self_attn.q_proj.weight", groups["qw"][i].reshape(-1, 1152).transpose())
        put(f"{L}.self_attn.q_proj.bias", groups["qb"][i].reshape(-1))
        put(f"{L}.self_attn.out_proj.weight", groups["ow"][i].reshape(-1, 1152).transpose())
        put(f"{L}.self_attn.out_proj.bias", groups["ob"][i].reshape(-1))
    del groups, enc
    put(f"{VIS}.post_layernorm.weight", img["Transformer"]["encoder_norm"]["scale"].transpose())
    put(f"{VIS}.post_layernorm.bias", img["Transformer"]["encoder_norm"]["bias"])
    put(f"{VLM}.multi_modal_projector.linear.weight", img["head"]["kernel"].transpose())
    put(f"{VLM}.multi_modal_projector.linear.bias", img["head"]["bias"])
    del img
    pg.pop("img", None)
    gc.collect()

    # ---------------- Gemma-2B VLM (expert 0) -------------------------------------------
    llm = pg["llm"]
    put(f"{LLM}.embed_tokens.weight", llm["embedder"]["input_embedding"])
    # lm_head is tied to embed_tokens in HF PaliGemma (tied params are deduped out of
    # named_parameters, so reach it via the module); verify the tie or copy explicitly.
    lm_head_w = model.paligemma_with_expert.paligemma.lm_head.weight
    if lm_head_w.data_ptr() != params[f"{LLM}.embed_tokens.weight"].data_ptr():
        with torch.no_grad():
            lm_head_w.data.copy_(params[f"{LLM}.embed_tokens.weight"].data)
    llm["embedder"].pop("input_embedding")
    gc.collect()

    lay = llm["layers"]
    attn = lay["attn"]  # holds BOTH experts' attention weights (expert 1 suffixed `_1`)
    n = 18
    q_e = attn.pop("q_einsum")["w"]             # (18, 8, 2048, 256)
    kv_e = attn.pop("kv_einsum")["w"]           # (18, 2, 1, 2048, 256)
    o_e = attn.pop("attn_vec_einsum")["w"]      # (18, 8, 256, 2048)
    mlp0 = lay.pop("mlp")
    gate_e = mlp0["gating_einsum"]              # (18, 2, 2048, 16384)
    down_e = mlp0["linear"]                     # (18, 16384, 2048)
    ln_in = lay.pop("pre_attention_norm")["scale"]   # (18, 2048)
    ln_post = lay.pop("pre_ffw_norm")["scale"]       # (18, 2048)
    for i in range(n):
        L = f"{LLM}.layers.{i}"
        put(f"{L}.self_attn.q_proj.weight", q_e[i].transpose(0, 2, 1).reshape(8 * 256, 2048))
        put(f"{L}.self_attn.k_proj.weight", kv_e[i, 0, 0].transpose())
        put(f"{L}.self_attn.v_proj.weight", kv_e[i, 1, 0].transpose())
        put(f"{L}.self_attn.o_proj.weight", o_e[i].transpose(2, 0, 1).reshape(2048, 8 * 256))
        put(f"{L}.mlp.gate_proj.weight", gate_e[i, 0].transpose())
        put(f"{L}.mlp.up_proj.weight", gate_e[i, 1].transpose())
        put(f"{L}.mlp.down_proj.weight", down_e[i].transpose())
        put(f"{L}.input_layernorm.weight", ln_in[i])
        put(f"{L}.post_attention_layernorm.weight", ln_post[i])
    put(f"{LLM}.norm.weight", llm["final_norm"]["scale"])
    del q_e, kv_e, o_e, gate_e, down_e, mlp0, ln_in, ln_post
    gc.collect()

    # ---------------- 300M action expert (expert 1, pi05 adaRMS) -------------------------
    q_e = attn.pop("q_einsum_1")["w"]           # (18, 8, 1024, 256)
    kv_e = attn.pop("kv_einsum_1")["w"]         # (18, 2, 1, 1024, 256)
    o_e = attn.pop("attn_vec_einsum_1")["w"]    # (18, 8, 256, 1024)
    mlp1 = lay.pop("mlp_1")
    gate_e = mlp1["gating_einsum"]              # (18, 2, 1024, 4096)
    down_e = mlp1["linear"]                     # (18, 4096, 1024)
    ain = lay.pop("pre_attention_norm_1")["Dense_0"]
    apost = lay.pop("pre_ffw_norm_1")["Dense_0"]
    ain_k, ain_b = ain["kernel"], ain["bias"]
    apost_k, apost_b = apost["kernel"], apost["bias"]
    for i in range(n):
        L = f"{EXP}.layers.{i}"
        put(f"{L}.self_attn.q_proj.weight", q_e[i].transpose(0, 2, 1).reshape(8 * 256, 1024))
        put(f"{L}.self_attn.k_proj.weight", kv_e[i, 0, 0].transpose())
        put(f"{L}.self_attn.v_proj.weight", kv_e[i, 1, 0].transpose())
        put(f"{L}.self_attn.o_proj.weight", o_e[i].reshape(8 * 256, 1024).transpose(1, 0))
        put(f"{L}.mlp.gate_proj.weight", gate_e[i, 0].transpose())
        put(f"{L}.mlp.up_proj.weight", gate_e[i, 1].transpose())
        put(f"{L}.mlp.down_proj.weight", down_e[i].transpose())
        put(f"{L}.input_layernorm.dense.weight", ain_k[i].transpose())
        put(f"{L}.input_layernorm.dense.bias", ain_b[i])
        put(f"{L}.post_attention_layernorm.dense.weight", apost_k[i].transpose())
        put(f"{L}.post_attention_layernorm.dense.bias", apost_b[i])
    put(f"{EXP}.norm.dense.weight", llm["final_norm_1"]["Dense_0"]["kernel"].transpose())
    put(f"{EXP}.norm.dense.bias", llm["final_norm_1"]["Dense_0"]["bias"])
    del q_e, kv_e, o_e, gate_e, down_e, mlp1, ain, apost, ain_k, ain_b, apost_k, apost_b, lay, attn, llm, pg
    gc.collect()

    # expert lm_head exists in the module tree but is unused (embed_tokens=None); zero it
    # so the saved file carries no random garbage.
    exp_head = "paligemma_with_expert.gemma_expert.lm_head.weight"
    if exp_head in params:
        with torch.no_grad():
            params[exp_head].data.zero_()
        written.add(exp_head)

    # ---------------- projection heads (pi05 set) ----------------------------------------
    for key in ["action_in_proj", "action_out_proj", "time_mlp_in", "time_mlp_out"]:
        put(f"{key}.weight", np.asarray(jax_params[key]["kernel"]).T)
        put(f"{key}.bias", np.asarray(jax_params[key]["bias"]))
    del jax_params
    gc.collect()

    # ---------------- completeness check --------------------------------------------------
    missing = sorted(set(params) - written)
    assert not missing, f"unwritten params: {missing[:20]} (+{max(0, len(missing) - 20)} more)"

    print("[4/5] moving to CPU and saving safetensors ...", flush=True)
    import safetensors.torch

    model.to("cpu")
    torch.cuda.empty_cache()
    OUT.mkdir(parents=True, exist_ok=True)
    safetensors.torch.save_model(model, str(OUT / "model.safetensors"))

    # assets (norm stats) — stock converter's `checkpoint_dir.parent/assets` misses our layout
    assets_src = TEACHER_JAX / "assets"
    assets_dst = OUT / "assets"
    if assets_dst.exists():
        shutil.rmtree(assets_dst)
    shutil.copytree(assets_src, assets_dst)

    with open(OUT / "config.json", "w") as f:
        json.dump(
            {
                "action_dim": model_config.action_dim,
                "action_horizon": model_config.action_horizon,
                "paligemma_variant": model_config.paligemma_variant,
                "action_expert_variant": model_config.action_expert_variant,
                "precision": "bfloat16(norms/projections fp32)",
                "source": str(TEACHER_JAX),
            },
            f,
            indent=2,
        )
    print(f"[5/5] DONE — teacher saved to {OUT}", flush=True)


if __name__ == "__main__":
    main()
