"""Shared infrastructure for the LaCo prune + distill pipeline (PyTorch pi0.5).

Memory design for the 24 GB A10G (teacher + student resident during healing):
  teacher (bf16, fp32 norms)                     ~6.7 GB
  student = teacher clone SHARING the frozen trunk (SigLIP, embedder/lm_head, action
  expert, projections, final norm); only the 18 Gemma VLM decoder layers are deep-copied
  (14 bf16 + up to 4 trainable blocks held fp32, D27)              ~4.9 GB
  fp32 grads + AdamW moments for the <=4 trainable blocks (~0.44B params x 12 B)  ~5.3 GB
  activations: prefix-only forwards (~968 tokens) under bf16 autocast, per-layer
  gradient checkpointing, boundary hiddens kept for the hints      ~2-3 GB
  ------------------------------------------------------------------  ~20 GB peak
The binding allocations are the fp32 optimizer state (why the trainable set is capped at
4 blocks — bf16 AdamW at lr<=2e-5 rounds ~80-90% of updates to zero, so fp32 masters are
non-negotiable) and the two Gemma-layer stacks; the trunk sharing is what makes two
"models" fit at all.

The action expert NEVER runs during healing: the loss (text-logit KD + prefix hidden-state
hints) is prefix-only, and the expert is frozen + shared, which guarantees the
untouchability constraint bit-for-bit.
"""

import copy
import dataclasses
import logging
import pathlib

import safetensors.torch
import torch
import torch.nn.functional as F

from openpi.repo_paths import REPO  # repo root; override with $OPENPI_ROOT
OUTPUTS = REPO / "outputs"
TEACHER_PT = OUTPUTS / "teacher_pytorch"
TEACHER_JAX = pathlib.Path("~/.cache/openpi/openpi-assets/checkpoints/pi05_libero").expanduser()
CALIB_PATH = OUTPUTS / "calibration_64_v2.pt"  # v2: seeded shuffle across episodes (D32);
# v1 (first-64-frames) was a single episode = ONE unique prompt — image-diverse but
# text-degenerate for the gate/BI/PPL diagnostics.

NUM_LAYERS = 18
NUM_IMG_TOKENS = 3 * 256  # 3 cameras x (224/14)^2 tokens; text tokens are the trailing 200
LOGGER = logging.getLogger("pruning")


# --------------------------------------------------------------------------- config/data
def make_train_config(batch_size: int, *, num_workers: int = 2, seed: int = 0):
    """pi05_libero TrainConfig, retargeted at the cached checkpoint's norm stats."""
    import openpi.training.config as _config

    cfg = _config.get_config("pi05_libero")
    data = dataclasses.replace(
        cfg.data,
        assets=_config.AssetsConfig(
            assets_dir=str(TEACHER_JAX / "assets"),
            asset_id="physical-intelligence/libero",
        ),
    )
    return dataclasses.replace(cfg, data=data, batch_size=batch_size, num_workers=num_workers, seed=seed)


def make_data_loader(batch_size: int, *, shuffle: bool, num_batches=None, seed: int = 0):
    """LIBERO loader for the distillation run."""
    import openpi.training.data_loader as _data_loader

    cfg = make_train_config(batch_size, seed=seed)
    return _data_loader.create_data_loader(
        cfg, framework="pytorch", shuffle=shuffle, num_batches=num_batches
    )


def build_calibration_set(n_samples: int = 64, batch_size: int = 8):
    """Fixed calibration set (D18): first `n_samples` samples, deterministic (shuffle=False).

    Saved to disk so the gate / BI / PPL always see the identical inputs across runs.
    """
    if CALIB_PATH.exists():
        return torch.load(CALIB_PATH, weights_only=False)
    # seeded shuffle over all ~273k frames -> ~60+ distinct episodes / dozens of task
    # sentences; deterministic across runs (fixed seed + fixed dataset ordering)
    loader = make_data_loader(batch_size, shuffle=True, seed=0, num_batches=n_samples // batch_size)
    batches = []
    for observation, _ in loader:
        batches.append(observation)
        if len(batches) >= n_samples // batch_size:
            break
    torch.save(batches, CALIB_PATH)
    LOGGER.info(f"calibration set built: {len(batches)} batches of {batch_size} -> {CALIB_PATH}")
    return batches


def obs_to(observation, device):
    """Move every tensor in an Observation to device."""
    import jax

    return jax.tree.map(lambda x: x.to(device) if isinstance(x, torch.Tensor) else x, observation)


# --------------------------------------------------------------------------- models
def load_teacher(device: str = "cuda"):
    """Teacher pi0.5 in serving numerics (bf16 weights, fp32 norms), frozen, eval."""
    import openpi.training.config as _config
    from openpi.models_pytorch.pi0_pytorch import PI0Pytorch

    model_config = _config.get_config("pi05_libero").model
    model = PI0Pytorch(model_config)
    safetensors.torch.load_model(model, str(TEACHER_PT / "model.safetensors"))
    model.paligemma_with_expert.to_bfloat16_for_selected_params("bfloat16")
    model.eval()
    model.requires_grad_(False)
    model.to(device)
    # our prefix-only forwards use eager attention with a 4-D float mask, like sample_actions
    model.paligemma_with_expert.paligemma.language_model.config._attn_implementation = "eager"  # noqa: SLF001
    return model


def _shallow_clone(module):
    """Copy a module but give it its OWN child/param/buffer dicts (children still shared)."""
    clone = copy.copy(module)
    clone._modules = dict(module._modules)  # noqa: SLF001
    clone._parameters = dict(module._parameters)  # noqa: SLF001
    clone._buffers = dict(module._buffers)  # noqa: SLF001
    return clone


def make_student(teacher, *, clone_expert: bool = False):
    """Student = teacher with the 18 Gemma VLM decoder layers deep-copied (~4 GB bf16),
    and — in fused-pair mode (clone_expert=True, D36) — the 18 action-expert decoder
    layers deep-copied too (~0.6 GB bf16).

    Everything else (SigLIP, embedder/lm_head, projections, final norms, rotary, and the
    expert's non-layer parts) is the SAME tensor objects as the teacher — frozen by
    construction, which IS the never-touch guarantee for the protected components.
    """
    student = _shallow_clone(teacher)
    student.paligemma_with_expert = _shallow_clone(teacher.paligemma_with_expert)
    pwe = student.paligemma_with_expert
    pwe.paligemma = _shallow_clone(pwe.paligemma)
    pwe.paligemma.model = _shallow_clone(pwe.paligemma.model)
    lm = _shallow_clone(pwe.paligemma.model.language_model)
    pwe.paligemma.model.language_model = lm
    lm.layers = copy.deepcopy(teacher.paligemma_with_expert.paligemma.model.language_model.layers)
    lm.layers.requires_grad_(False)  # enabled selectively by the healer
    if clone_expert:
        pwe.gemma_expert = _shallow_clone(pwe.gemma_expert)
        pwe.gemma_expert.model = _shallow_clone(pwe.gemma_expert.model)
        pwe.gemma_expert.model.layers = copy.deepcopy(
            teacher.paligemma_with_expert.gemma_expert.model.layers)
        pwe.gemma_expert.model.layers.requires_grad_(False)
    # NOTE: student.sample_actions is still the teacher-bound compiled method from
    # PI0Pytorch.__init__ — never call it on the student; serving reloads from disk anyway.
    return student


def expert_lm(model):
    return model.paligemma_with_expert.gemma_expert.model


def student_lm(student):
    """The student's VLM stack -- the only deep-copied part of the model."""
    return student.paligemma_with_expert.paligemma.model.language_model


def teacher_lm(teacher):
    """The frozen teacher's VLM stack."""
    return teacher.paligemma_with_expert.paligemma.model.language_model


# --------------------------------------------------------------------------- forwards
def prepare_prefix(pi0, observation):
    """Embed images+text once (frozen trunk, no_grad) -> reusable by teacher AND student."""
    with torch.no_grad():
        images, img_masks, lang_tokens, lang_masks, state = pi0._preprocess_observation(  # noqa: SLF001
            observation, train=False
        )
        prefix_embs, prefix_pad_masks, prefix_att_masks = pi0.embed_prefix(
            images, img_masks, lang_tokens, lang_masks
        )
        from openpi.models_pytorch.pi0_pytorch import make_att_2d_masks

        att_2d = make_att_2d_masks(prefix_pad_masks, prefix_att_masks)
        position_ids = torch.cumsum(prefix_pad_masks, dim=1) - 1
        mask_4d = torch.where(att_2d[:, None, :, :], 0.0, -2.3819763e38)
        prefix_embs = prefix_embs.to(torch.bfloat16)
    return {
        "embs": prefix_embs,
        "mask_4d": mask_4d,
        "position_ids": position_ids,
        "pad_masks": prefix_pad_masks,   # [B, S] bool — image+text validity
        "att_masks": prefix_att_masks,   # [B, S] raw block-attention pattern (for fused pass)
        "lang_masks": lang_masks,        # [B, 200] bool — text validity
        "lang_tokens": lang_tokens,      # [B, 200] int
        "state": state,                  # [B, 32] (for the suffix/action pass)
    }


def prepare_fused(pi0, prefix, x_t, time):
    """Suffix embedding + combined masks/positions for a FULL fused (prefix+suffix) pass.
    All parts here are frozen+shared (action_in_proj, time MLPs), so teacher and student
    consume the identical suffix embeddings; replicates PI0Pytorch.forward's mask logic."""
    from openpi.models_pytorch.pi0_pytorch import make_att_2d_masks

    with torch.no_grad():
        suffix_embs, suffix_pad, suffix_att, adarms_cond = pi0.embed_suffix(prefix["state"], x_t, time)
        suffix_embs = suffix_embs.to(torch.bfloat16)
        pad = torch.cat([prefix["pad_masks"], suffix_pad], dim=1)
        att = torch.cat([prefix["att_masks"], suffix_att], dim=1)
        att_2d = make_att_2d_masks(pad, att)
        mask_4d = torch.where(att_2d[:, None, :, :], 0.0, -2.3819763e38)
        position_ids = torch.cumsum(pad, dim=1) - 1
    return {"suffix_embs": suffix_embs, "mask_4d": mask_4d, "position_ids": position_ids,
            "adarms_cond": adarms_cond}


def fused_forward(pi0, prefix, fused):
    """Joint prefix+suffix pass through a PI0Pytorch's PaliGemmaWithExpertModel.
    Returns (prefix_final_hidden, v_t). Gradients flow if called without no_grad."""
    (prefix_out, suffix_out), _ = pi0.paligemma_with_expert.forward(
        attention_mask=fused["mask_4d"],
        position_ids=fused["position_ids"],
        past_key_values=None,
        inputs_embeds=[prefix["embs"], fused["suffix_embs"]],
        use_cache=False,
        adarms_cond=[None, fused["adarms_cond"]],
    )
    with torch.autocast("cuda", enabled=False):  # keep the action head fp32 even if the
        suffix_out = suffix_out[:, -pi0.config.action_horizon:].to(torch.float32)  # caller autocasts
        v_t = pi0.action_out_proj(suffix_out)
    return prefix_out, v_t


def lm_forward(lm, prefix, *, output_hidden_states: bool = False):
    """Prefix-only forward through a (patched HF) GemmaModel.

    hidden_states convention (HF): hs[0] = input embeddings, hs[i] = OUTPUT of layer i-1
    for i in 1..18 — except hs[18] which is the post-final-norm hidden state.
    last_hidden_state == hs[18].
    """
    out = lm(
        inputs_embeds=prefix["embs"],
        attention_mask=prefix["mask_4d"],
        position_ids=prefix["position_ids"],
        past_key_values=None,
        use_cache=False,
        output_hidden_states=output_hidden_states,
        adarms_cond=None,
    )
    return out


def text_rows(hidden, prefix):
    """Select hidden-state rows at VALID text positions. hidden: [B, S, D] -> [N, D]."""
    text_h = hidden[:, NUM_IMG_TOKENS:, :]
    return text_h[prefix["lang_masks"]]


def logits_for(pi0, rows):
    """Tied lm_head logits for selected hidden rows, in fp32. rows: [N, D] -> [N, V]."""
    head = pi0.paligemma_with_expert.paligemma.lm_head
    return head(rows.to(head.weight.dtype)).float()


def forward_kl(teacher_logits, student_logits, tau: float = 1.0):
    """Forward KL( teacher || student ), mean over rows. tau=1.0 per Minitron (D15)."""
    t = F.log_softmax(teacher_logits / tau, dim=-1)
    s = F.log_softmax(student_logits / tau, dim=-1)
    return (tau**2) * (t.exp() * (t - s)).sum(-1).mean()


def text_ppl(pi0, lm, prefix):
    """Next-token perplexity of the VLM over the text prefix (diagnostic, D17)."""
    with torch.no_grad():
        out = lm_forward(lm, prefix)
        h = out.last_hidden_state[:, NUM_IMG_TOKENS:, :]          # [B, 200, D]
        tokens = prefix["lang_tokens"]                            # [B, 200]
        mask = prefix["lang_masks"]
        # position i predicts token i+1; valid where both are real text
        pred_mask = mask[:, :-1] & mask[:, 1:]
        rows = h[:, :-1, :][pred_mask]
        targets = tokens[:, 1:][pred_mask]
        logits = logits_for(pi0, rows)
        nll = F.cross_entropy(logits, targets, reduction="mean")
    return float(torch.exp(nll))


def gate_similarity(final_a, final_b, pad_masks):
    """LaCo gate: per-sample cosine of flattened final hidden states over VALID positions,
    averaged over samples (LaCo notebook flattens (seq, hidden) per sentence)."""
    sims = []
    for i in range(final_a.shape[0]):
        m = pad_masks[i]
        a = final_a[i][m].flatten().float()
        b = final_b[i][m].flatten().float()
        sims.append(F.cosine_similarity(a.unsqueeze(0), b.unsqueeze(0)).item())
    return sum(sims) / len(sims)
