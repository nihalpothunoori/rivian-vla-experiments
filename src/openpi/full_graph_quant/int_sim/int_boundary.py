"""Strict-glue boundary integerization (make two documented-constant ops literal).

Both ops are pure functions of static/graph-constant inputs — on RAP1 they are
compile-time tables, not runtime float arithmetic. This module makes the sim
realize them as integer tables/folds rather than resting on the "the consumer
re-quantizes it anyway" argument, so the audit records them as integer.

(1) Gemma embedding sqrt(dim) scale — folded into the embedding's integer dequant
    (``BridgedIntEmbedding.embed_scale``); the external float multiply in
    ``PI0Pytorch.embed_prefix`` is removed by a faithful patched copy.

(2) adaRMS timestep conditioning — sinusoid + time-MLP + SiLU is a pure function
    of ``t``, which takes exactly ``num_steps`` (power-of-two) discrete values.
    Captured once per step during calibration, quantized to an int16 table, and
    indexed by ``t`` at inference; the float generator no longer feeds the graph.

(3) prefix-embedding concat on one int16 grid (``GraphOptions.prefix_embed_single_grid``,
    default off) — image and language embeddings are requantized onto the prefix:0
    residual scale before the concat, so the result is one integer tensor.
"""

from __future__ import annotations

import logging
import math

import torch

LOGGER = logging.getLogger("full_graph_quant.int_sim.int_boundary")

_QMAX = 32767


def set_boundary_bits(bits: int) -> None:
    """Width of the timecond table and the prefix-concat grid (16 = strict, 8 = all-int8).
    Must be set before calibration; the frozen table keeps int16 storage either way."""
    global _QMAX
    _QMAX = (1 << (int(bits) - 1)) - 1

# --- (1) embed_prefix sqrt(dim) fold ----------------------------------------

_ORIG_EMBED_PREFIX = None


def _patched_embed_prefix(self, images, img_masks, lang_tokens, lang_masks):
    """Faithful copy of ``PI0Pytorch.embed_prefix`` with the language sqrt(dim)
    scale folded into the embedding dequant (BridgedIntEmbedding.embed_scale)
    instead of an external float multiply."""
    img_embs = []  # one [B, 256, 2048] tensor per camera
    pad_masks = []
    att_masks = []

    for img, img_mask in zip(images, img_masks, strict=True):

        def image_embed_func(img):
            return self.paligemma_with_expert.embed_image(img) #run siglip on image, get image embedding

        img_emb = self._apply_checkpoint(image_embed_func, img)  #runs image emb func
        #gemmas hidden dim 2048
        bsize, num_img_embs = img_emb.shape[:2]
        img_embs.append(img_emb) #append to list, as floats, append here cause multiple
        pad_masks.append(img_mask[:, None].expand(bsize, num_img_embs))
        att_masks += [0] * num_img_embs

    def lang_embed_func(lang_tokens):
        return self.paligemma_with_expert.embed_language_tokens(lang_tokens)

    lang_emb = self._apply_checkpoint(lang_embed_func, lang_tokens)  # pulls embedding lut
    pad_masks.append(lang_masks)
    num_lang_embs = lang_emb.shape[1]
    att_masks += [0] * num_lang_embs

    if PREFIX_CONCAT_SINGLE_GRID:
        embs = _prefix_concat(img_embs, lang_emb) #106
    else:
        embs = torch.cat([*img_embs, lang_emb], dim=1)
    pad_masks = torch.cat(pad_masks, dim=1)
    att_masks = torch.tensor(att_masks, dtype=torch.bool, device=pad_masks.device)
    bsize = pad_masks.shape[0]
    att_masks = att_masks[None, :].expand(bsize, len(att_masks))
    return embs, pad_masks, att_masks


def patch_embed_prefix() -> None:
    global _ORIG_EMBED_PREFIX
    from openpi.models_pytorch.pi0_pytorch import PI0Pytorch

    if _ORIG_EMBED_PREFIX is None:
        _ORIG_EMBED_PREFIX = PI0Pytorch.embed_prefix
    PI0Pytorch.embed_prefix = _patched_embed_prefix
    LOGGER.info("patched embed_prefix (sqrt(dim) folded into embedding dequant)")


def unpatch_embed_prefix() -> None:
    if _ORIG_EMBED_PREFIX is not None:
        from openpi.models_pytorch.pi0_pytorch import PI0Pytorch

        PI0Pytorch.embed_prefix = _ORIG_EMBED_PREFIX


def language_embed_scale(model) -> float:
    """sqrt(embedding_dim) — the Gemma embedding scale folded on the language path."""
    emb = model.paligemma_with_expert.paligemma.language_model.embed_tokens
    return math.sqrt(float(emb.embedding_dim))


# --- (3) prefix-embedding concat on one int16 grid --------------------------

# Set by graph_builder.apply_int_sim_graph from GraphOptions.prefix_embed_single_grid.
PREFIX_CONCAT_SINGLE_GRID = False


def _prefix_concat(img_embs: list[torch.Tensor], lang_emb: torch.Tensor) -> torch.Tensor:
    
    from openpi.full_graph_quant.int_sim import audit, int_residual

    site = int_residual._SITES.get("prefix:0") #site info
    if site is None or not site.frozen:
        if int_residual._CALIBRATING: 
            return torch.cat([*img_embs, lang_emb], dim=1)
        raise RuntimeError("prefix concat: residual site prefix:0 is not calibrated/frozen")

    s = site.s_common #get scale from site
    img_q = torch.round(torch.cat(img_embs, dim=1).float() / s).clamp(-_QMAX, _QMAX) #quantize
    lang_q = torch.round(lang_emb.float() / s).clamp(-_QMAX, _QMAX) #quantize
    embs_q = torch.cat([img_q, lang_q], dim=1)  # one int16 tensor, one scale s
    if audit.ENABLED:
        audit.record_int("prefix_concat", "embs_int16", embs_q.to(torch.int16), qmax=_QMAX)
    return (embs_q * s).to(lang_emb.dtype) #return as float


# --- (2) adaRMS timestep-conditioning int16 table ---------------------------

_ORIG_EMBED_SUFFIX = None
_CAPTURING = False
_ENABLED = False
_CAPTURE: dict[float, torch.Tensor] = {}
_TABLE: dict[float, torch.Tensor] = {}  # key -> int16 vector (cond_dim,)
_SCALE = 1.0


def _tkey(timestep: torch.Tensor) -> float:
    return round(float(timestep.reshape(-1)[0].item()), 4)


def _patched_embed_suffix(self, state, noisy_actions, timestep):
    embs, pad, att, adarms = _ORIG_EMBED_SUFFIX(self, state, noisy_actions, timestep)
    if adarms is None:
        return embs, pad, att, adarms
    key = _tkey(timestep)
    from openpi.full_graph_quant.int_sim import int_residual

    int_residual._TKEY = key  # noqa: SLF001
    if _CAPTURING:
        _CAPTURE[key] = adarms.detach().float().reshape(-1, adarms.shape[-1])[0].cpu()
        return embs, pad, att, adarms
    if _ENABLED and key in _TABLE:
        from openpi.full_graph_quant.int_sim import audit

        vec_i16 = _TABLE[key].to(adarms.device)
        if audit.ENABLED:
            audit.record_int("adarms_timecond", "cond_int16_table", vec_i16, qmax=_QMAX)
        cond = (vec_i16.float() * _SCALE).to(adarms.dtype)
        cond = cond.view(*([1] * (adarms.ndim - 1)), -1).expand_as(adarms)
        return embs, pad, att, cond
    return embs, pad, att, adarms


def patch_embed_suffix() -> None:
    global _ORIG_EMBED_SUFFIX
    from openpi.models_pytorch.pi0_pytorch import PI0Pytorch

    if _ORIG_EMBED_SUFFIX is None:
        _ORIG_EMBED_SUFFIX = PI0Pytorch.embed_suffix
    PI0Pytorch.embed_suffix = _patched_embed_suffix
    LOGGER.info("patched embed_suffix (adaRMS timestep int16 table)")


def unpatch_embed_suffix() -> None:
    if _ORIG_EMBED_SUFFIX is not None:
        from openpi.models_pytorch.pi0_pytorch import PI0Pytorch

        PI0Pytorch.embed_suffix = _ORIG_EMBED_SUFFIX


def enable_timecond_capture() -> None:
    """Start recording the adaRMS timestep-conditioning vectors."""
    global _CAPTURING, _ENABLED
    _CAPTURING = True
    _ENABLED = False
    _CAPTURE.clear()


def freeze_timecond() -> None:
    """Quantize captured per-step adaRMS conditioning into an int16 table."""
    global _CAPTURING, _ENABLED, _SCALE
    _CAPTURING = False
    if not _CAPTURE:
        LOGGER.warning("freeze_timecond: no adaRMS conditioning captured; table disabled")
        _ENABLED = False
        return
    amax = max(float(v.abs().max()) for v in _CAPTURE.values())
    _SCALE = max(amax, 1e-8) / _QMAX
    _TABLE.clear()
    for k, v in _CAPTURE.items():
        _TABLE[k] = torch.round(v / _SCALE).clamp(-_QMAX, _QMAX).to(torch.int16)
    _ENABLED = True
    LOGGER.info("adaRMS timecond table frozen: %d steps, scale=%.3e", len(_TABLE), _SCALE)


def table_summary() -> dict:
    return {"n_steps": len(_TABLE), "scale": _SCALE, "enabled": _ENABLED}
