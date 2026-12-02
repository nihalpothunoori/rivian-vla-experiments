"""Prefix-then-denoise driver shared by the quantized pi0.5 graphs.

Reimplemented in source 2026-08-05. The original ``pipeline.py`` was lost and only its
Python 3.11 bytecode survived; a shim ``exec()``d the ``.pyc``, which transitively pulled in
six further shim modules (``atm_ohb``, ``full_integer``, ``load``, ``omniquant``,
``quant_linear``, ``w8a8_linear``) for the sake of one function. Only
``_run_prefix_and_denoise`` is actually used by anything that survives:
``serve_int_sim_policy.py``, ``int_sim.strict_sanity`` and
``descent.harness``. That function is reproduced here from the bytecode disassembly and
verified against the original on a mock model -- see
``tests/test_pipeline_parity.py``. The original module's build/serve entry points
(``main``, ``apply_omni_respin_w8a8`` and friends) belonged to the retired W8A8 pipeline and
are not reproduced; the bytecode remains in ``outputs/pyc_backup_quant/`` if ever needed.
"""

from __future__ import annotations

import logging

import torch

LOGGER = logging.getLogger("omni_respin.pipeline")

NUM_BUCKETS = 10  # flow-time buckets for the retired W8A8 expert-layer scales

_CURRENT_BUCKET = 0
_NUM_BUCKETS = NUM_BUCKETS


def set_timestep_bucket(t: float | torch.Tensor, num_buckets: int = NUM_BUCKETS) -> int:
    """Record the flow-time bucket for the current denoise step.

    Inert for all three surviving models. It was read by the retired ``w8a8_linear``
    quantized Linear, which selected a per-flow-time activation scale from this global.
    Nothing in ``int_sim``, ``int8`` or ``hybrid_v2`` reads it: ``int_sim.int_euler`` and
    ``int8.int8_euler`` each derive their own bucket locally from the time value via
    ``bucket_for_time(t) = int(t * n)``. Note that is a DIFFERENT convention from this
    function's ``int((1 - t) * n)`` -- the two bucket spaces were never shared. Retained so
    the denoise loop stays byte-for-byte faithful to the original.
    """
    global _NUM_BUCKETS, _CURRENT_BUCKET  # noqa: PLW0603
    _NUM_BUCKETS = num_buckets
    if torch.is_tensor(t):
        tv = float(t.detach().float().reshape(-1)[0].item())
    else:
        tv = float(t)
    tv = min(1.0, max(0.0, tv))
    bid = int((1.0 - tv) * num_buckets)
    bid = min(num_buckets - 1, max(0, bid))
    _CURRENT_BUCKET = bid
    return bid


def get_timestep_bucket() -> int:
    return _CURRENT_BUCKET


@torch.no_grad()
def _run_prefix_and_denoise(model, obs, device, num_steps: int = 10):
    """Run the VLM prefix once, then integrate the flow-matching ODE for ``num_steps``.

    Mirrors ``PI0Pytorch.sample_actions`` but keeps the prefix KV cache and the denoise loop
    separate so a quantized graph can be driven step by step. Returns the final ``x_t``
    (the sampled action chunk); does NOT un-normalize.
    """
    images, img_masks, lang_tokens, lang_masks, state = model._preprocess_observation(obs, train=False)  # noqa: SLF001
    prefix_embs, prefix_pad_masks, prefix_att_masks = model.embed_prefix(images, img_masks, lang_tokens, lang_masks)

    from openpi.models_pytorch.pi0_pytorch import make_att_2d_masks  # noqa: PLC0415

    prefix_att_2d_masks = make_att_2d_masks(prefix_pad_masks, prefix_att_masks)
    prefix_position_ids = torch.cumsum(prefix_pad_masks, dim=1) - 1
    prefix_att_2d_masks_4d = model._prepare_attention_masks_4d(prefix_att_2d_masks)  # noqa: SLF001
    model.paligemma_with_expert.paligemma.language_model.config._attn_implementation = "eager"  # noqa: SLF001
    _, past_key_values = model.paligemma_with_expert.forward(
        attention_mask=prefix_att_2d_masks_4d,
        position_ids=prefix_position_ids,
        past_key_values=None,
        inputs_embeds=[prefix_embs, None],
        use_cache=True,
    )

    bsize = obs.state.shape[0]
    noise = model.sample_noise((bsize, model.config.action_horizon, model.config.action_dim), device)
    dt = torch.tensor(-1.0 / num_steps, dtype=torch.float32, device=device)
    x_t = noise
    time = torch.tensor(1.0, dtype=torch.float32, device=device)
    while time >= -dt / 2:
        set_timestep_bucket(float(time.item()), NUM_BUCKETS)
        expanded_time = time.expand(bsize)
        v_t = model.denoise_step(state, prefix_pad_masks, past_key_values, x_t, expanded_time)
        x_t = x_t + dt * v_t
        time = time + dt
    return x_t
