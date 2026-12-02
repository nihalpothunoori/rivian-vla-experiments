"""Integer attention core for M4 (int16 Q/K/V, int16 logits, int softmax).

Float I/O bridge-friendly: callers pass float Q/K/V; we quantize, run int path,
dequant output. Dual-stream Gemma uses :func:`patch_dual_stream_integer_attention`.
"""

from __future__ import annotations

import logging

import torch
from torch import nn
import torch.nn.functional as F

from openpi.full_graph_quant.int_sim.int_softmax import dequant_probs
from openpi.full_graph_quant.int_sim.int_softmax import int_softmax

LOGGER = logging.getLogger("full_graph_quant.int_sim.int_attention")

# Module-level dual-stream state (mirrors legacy full_integer.py pattern).
_USE_INTEGER_ATTN = False
_ATTN_CALIBRATING = False
# Bit width of the dual-stream attention core (Q/K/V tensors + PV). The blueprint
# keeps this at int16 ("late/never" descend); set to 8 only for all-int8 studies.
_ATTN_BITS: int = 16
# Output grid of the softmax black box (uint, 2**prob_bits - 1 codes). Separate from
# _ATTN_BITS: 16 keeps the shipped behaviour; 8 is the all-int8 probability carrier.
_PROB_BITS: int = 16
# Width of the logits fed to the softmax box and of the merged head output. Also separate
# from _ATTN_BITS so W8 Q/K/V (hybrid SigLIP) keeps its int16 logits; 8 only for all-int8.
_IO_BITS: int = 16
# Gemma dual-stream amax / scales, shared across all 18 layers and both experts. Q and the
# logits are per query head, shape (num_heads,) = (8,). K and V are per KV head, shape
# (num_kv_heads,) = (1,) for Gemma's multi-query attention, and broadcast over the query
# heads they serve. (SigLIP is ordinary multi-head attention and does NOT use these: its
# BridgedIntSiglipAttention holds its own per-head K/V scales as module buffers.)
_Q_AMAX: torch.Tensor | None = None
_K_AMAX: torch.Tensor | None = None
_V_AMAX: torch.Tensor | None = None
_LOGIT_AMAX: torch.Tensor | None = None
_Q_SCALE: torch.Tensor | None = None
_K_SCALE: torch.Tensor | None = None
_V_SCALE: torch.Tensor | None = None
_LOGIT_SCALE: torch.Tensor | None = None
_ORIG_EAGER = None
_ORIG_EAGER_HF = None

# --- head merge onto the consumer's grid ----------------------------------------------
# Each head's PV output sits on its own grid (v_scale[h] / qmax_p). Laying the heads side by
# side along the feature axis therefore makes an H-grid tensor, which o_proj then has to
# requantise. With OUT_SINGLE_GRID every head is requantised onto o_proj's input scale
# BEFORE the merge, so [B, S, H*D] is one int16 tensor and o_proj's input quantisation is
# the identity. Set by graph_builder from GraphOptions.attn_out_single_grid (default off).
OUT_SINGLE_GRID = False
# id(self_attn module) -> (VLM o_proj, expert o_proj) for that layer: the two consumers of the
# attention output, by row range. Keyed by BOTH the VLM's and the expert's self_attn, because
# the attention function is entered three ways: the prefix prefill (HF GemmaAttention.forward
# with the VLM module, VLM rows only), each denoise step (HF GemmaAttention.forward with the
# EXPERT module, expert rows only, prefix K/V from the cache), and the training-style
# dual-stream loop (VLM module, both row blocks). Filled by register_out_projections(model).
_OUT_PROJ: dict[int, tuple[nn.Module, nn.Module]] = {}


def register_out_projections(model) -> None:
    """Remember, per Gemma layer, which o_proj consumes the VLM rows and which the expert rows."""
    pwe = model.paligemma_with_expert
    vlm_layers = pwe.paligemma.language_model.layers
    exp_layers = pwe.gemma_expert.model.layers
    _OUT_PROJ.clear()
    for vl, el in zip(vlm_layers, exp_layers, strict=True):
        pair = (vl.self_attn.o_proj, el.self_attn.o_proj)
        for o in pair:
            if not hasattr(o, "act_scale"):
                raise ValueError("attn_out_single_grid: o_proj must be a BridgedIntLinear (swap_linears) to supply its input scale")
        _OUT_PROJ[id(vl.self_attn)] = pair
        _OUT_PROJ[id(el.self_attn)] = pair


def _dual_stream_out_scale(module: nn.Module, n_rows: int, device) -> torch.Tensor:
    """Per-query-row output scale for the dual-stream attention.

    VLM rows take the VLM o_proj's frozen input scale, expert rows the expert o_proj's; which
    rows are which is the stream bookkeeping int_residual keeps per forward (prefix / suffix /
    dual, with the two lengths).
    """
    from openpi.full_graph_quant.int_sim import int_residual

    pair = _OUT_PROJ.get(id(module))
    if pair is None:
        raise RuntimeError("attn_out_single_grid: attention module not registered (register_out_projections)")
    vlm_o, exp_o = pair
    n_vlm, n_exp = int_residual._SEQ_LENS  # noqa: SLF001
    if n_vlm + n_exp != n_rows:
        raise RuntimeError(
            f"attn_out_single_grid: {n_rows} query rows but streams are {n_vlm}+{n_exp} "
            "(int_residual's forward wrapper records the split; it needs residual_stream_dtype='int16')"
        )
    s = torch.empty(n_rows, dtype=torch.float32, device=device)
    s[:n_vlm] = float(vlm_o.act_scale)
    s[n_vlm:] = float(exp_o.act_scale)
    return s


def _merge_heads_on_grid(probs_u, v_q, v_scale, out_scale, *, prob_bits: int, audit_site: str, io_bits: int = 16) -> torch.Tensor:

    from openpi.full_graph_quant.int_sim import audit
    from openpi.full_graph_quant.int_sim.requant import requantize
    qmax_p = (1 << prob_bits) - 1


    #int16 probabilities, int16 values


    acc = torch.round(torch.matmul(probs_u.double(), v_q.double())).to(torch.int64)
    #calculated as int, so real value is acc* prob scale * v scal
    s_out = torch.as_tensor(out_scale, dtype=torch.float64, device=acc.device).reshape(-1).view(1, 1, -1, 1)

    ratio = v_scale.to(acc.device).double().view(1, -1, 1, 1) / (qmax_p * s_out)  # [1, H, S or 1, 1]

    n = (30 - torch.floor(torch.log2(ratio))).clamp(0, 62).to(torch.int64)  # ratio * 2**n in [2**30, 2**31)

    m = torch.round(ratio * torch.pow(2.0, n.double())).clamp(max=2**31 - 1).to(torch.int64)

    out_q = requantize(acc, m, n, out_dtype="int16" if io_bits == 16 else "int8", rounding="rne")  # [B, H, S, D], one grid

    out_q = out_q.transpose(1, 2).contiguous()  # [B, S, H, D]: the merge

    if audit.ENABLED:
        audit.record_int(audit_site, "out_merged_int16", out_q, qmax=_qmax(io_bits))
    return out_q.float() * s_out.view(1, -1, 1, 1).float()


def _qmax(bits: int) -> int:
    return 32767 if bits == 16 else 127


def _per_query_head(scale: torch.Tensor, n_heads: int) -> torch.Tensor:
    """A per-KV-head scale vector, aligned with the n_heads query heads repeat_kv produced.

    (1,) and (n_heads,) pass through (they broadcast); a GQA (n_kv,) vector is repeated
    consecutively, matching repeat_kv's layout.
    """
    n = int(scale.numel())
    if n in (1, n_heads):
        return scale
    if n_heads % n:
        raise ValueError(f"{n} KV-head scales cannot serve {n_heads} query heads")
    return scale.repeat_interleave(n_heads // n)


def _per_head_amax(x: torch.Tensor) -> torch.Tensor:
    """x: (B, H, S, D) → (H,) amax."""
    return x.detach().float().abs().amax(dim=(0, 2, 3)).clamp_min(1e-8)


def _quantize_per_head(x: torch.Tensor, scale: torch.Tensor, bits: int) -> torch.Tensor:
    """x (B,H,S,D), scale (H,) → int grid."""
    qmax = _qmax(bits)
    s = scale.to(device=x.device, dtype=torch.float32).view(1, -1, 1, 1).clamp_min(1e-12)
    return torch.round(x.float() / s).clamp(-qmax, qmax).to(torch.int16 if bits == 16 else torch.int8)


def integer_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: torch.Tensor | None,
    scaling: float,
    *,
    q_scale: torch.Tensor,
    k_scale: torch.Tensor,
    v_scale: torch.Tensor,
    logit_scale: torch.Tensor,
    bits: int = 16,
    prob_bits: int = 16,
    io_bits: int = 16,
    audit_site: str = "attn",
    out_scale: torch.Tensor | float | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:

    from openpi.full_graph_quant.int_sim import audit
    from openpi.full_graph_quant.int_sim import int_flash

    from openpi.full_graph_quant.perchannel import attn_patch as _pc

    if _pc.is_enabled():
        return _pc.attention(query, key, value, attention_mask, scaling, audit_site=audit_site)
    if int_flash.is_enabled():
        return int_flash.integer_flash_attention(
            query, key, value, attention_mask, scaling,
            q_scale=q_scale, k_scale=k_scale, v_scale=v_scale, logit_scale=logit_scale,
            bits=bits, prob_bits=prob_bits, audit_site=audit_site,
        )

    #query and key matrices already quantized during rope
    #but in between, they were outputted as their actual float values
    #so this is just quantizing them back
    #v_q hasnt been
    q_q = _quantize_per_head(query, q_scale, bits) #using the activation scales we stored quantize the inputs
    k_q = _quantize_per_head(key, k_scale, bits) #line 50
    v_q = _quantize_per_head(value, v_scale, bits)
    if audit.ENABLED:
        qmax = _qmax(bits)
        audit.record_int(audit_site, "q_int", q_q, qmax=qmax) #for the audit we just record the values
        audit.record_int(audit_site, "k_int", k_q, qmax=qmax)
        audit.record_int(audit_site, "v_int", v_q, qmax=qmax)

    
    # score_real ≈ (q_q * q_s) @ (k_q * k_s)^T * scaling = (q_q @ k_q^T) * (q_s*k_s*scaling)
    #multiply for scores after converting to float
    scores_i = torch.matmul(q_q.float(), k_q.float().transpose(-1, -2))
    head_score_scale = ( #calculate the scale
        q_scale.to(scores_i.device).float().view(1, -1, 1, 1)
        * k_scale.to(scores_i.device).float().view(1, -1, 1, 1)
        * float(scaling) #standard attention scaling factor, 1 / √(head_dim)
    )
    scores_real = scores_i * head_score_scale #calculate score
    blocked = None
    if attention_mask is not None:
        causal_mask = attention_mask[:, :, :, : key.shape[-2]].float()
        #block if neg
        blocked = causal_mask < -1e4
        scores_real = scores_real + causal_mask

    # logits scale applied to logits
    ls = logit_scale.to(scores_real.device).float().reshape(-1).clamp(1e-12, 1e6)
    if blocked is not None:
        scores_for_q = torch.where(blocked, torch.zeros_like(scores_real), scores_real)
    else:
        scores_for_q = scores_real
    lq = _qmax(io_bits)
    logits_i16 = torch.round(scores_for_q / ls.view(1, -1, 1, 1)).clamp(-lq, lq).to(torch.int16)
    if blocked is not None:
        logits_i16 = torch.where(blocked, torch.full_like(logits_i16, -lq), logits_i16)
    if audit.ENABLED:
        audit.record_int(audit_site, "logits_int16", logits_i16, qmax=lq)

    # one softmax over every head: the exp unit takes the per-head logit scale as a broadcast
    probs_u = int_softmax(logits_i16, logit_scale=ls.view(1, -1, 1, 1), prob_bits=prob_bits, blocked=blocked)

    if audit.ENABLED:
        audit.record_int(audit_site, "softmax_probs_uint", probs_u, qmax=(1 << prob_bits) - 1)
    probs = dequant_probs(probs_u, prob_bits=prob_bits)
    if audit.ENABLED:
        audit.record_grid(audit_site, "probs_grid", probs, 1.0 / ((1 << prob_bits) - 1), qmax=(1 << prob_bits) - 1)
        

    #concat of all gq outputs before throughing output projection matrix
    if out_scale is not None:
        out = _merge_heads_on_grid(probs_u, v_q, v_scale, out_scale, prob_bits=prob_bits, audit_site=audit_site, io_bits=io_bits)
        return out.to(dtype=query.dtype), probs.to(dtype=query.dtype)

    # PV: probs @ v_q * v_scale -- float carrier on grid v_scale[h]/qmax_p (int32-range codes;
    # shared by all heads for MQA, per head for SigLIP); the consumer requantises it

    #not used, old version which let the projection matrix sort out the quantization
    out_q = torch.matmul(probs, v_q.float())
    out = out_q * v_scale.to(out_q.device).float().view(1, -1, 1, 1)
    out = out.transpose(1, 2).contiguous()
    return out.to(dtype=query.dtype), probs.to(dtype=query.dtype)


def enable_attn_calibration() -> None:
    """Start recording per-head q/k/v/logit amax into the module globals."""
    global _ATTN_CALIBRATING, _Q_AMAX, _K_AMAX, _V_AMAX, _LOGIT_AMAX
    _ATTN_CALIBRATING = True
    _Q_AMAX = _K_AMAX = _V_AMAX = _LOGIT_AMAX = None


def freeze_attn_scales(bits: int = 16, io_bits: int = 16) -> None:
    """Turn the recorded amax into frozen scales at the given width: (num_heads,) for Q and the
    logits, (num_kv_heads,) for K and V. Gemma-only (see the module-level notes)."""
    global _ATTN_CALIBRATING, _Q_SCALE, _K_SCALE, _V_SCALE, _LOGIT_SCALE
    _ATTN_CALIBRATING = False
    qmax = float(_qmax(bits))
    if _Q_AMAX is None:
        LOGGER.warning("freeze_attn_scales: no amax collected; using 1.0")
        ones = torch.ones(8)
        _Q_SCALE = _K_SCALE = _V_SCALE = ones.clone()
        _LOGIT_SCALE = ones.clone()
        return
    _Q_SCALE = (_Q_AMAX / qmax).cpu()
    _K_SCALE = (_K_AMAX / qmax).cpu()
    _V_SCALE = (_V_AMAX / qmax).cpu()
    # Logit scale: cover score range after QK*scaling
    _LOGIT_SCALE = (_LOGIT_AMAX / float(_qmax(io_bits))).cpu() if _LOGIT_AMAX is not None else (_Q_SCALE * _K_SCALE)
    LOGGER.info(
        "attn scales frozen heads=%d q_amax=%s",
        int(_Q_AMAX.numel()),
        [round(float(x), 4) for x in _Q_AMAX.tolist()[:4]],
    )


def _update_amax(slot: str, x: torch.Tensor) -> None:
    """Accumulate a running per-head amax for one slot, sizing the buffer on first sight."""
    global _Q_AMAX, _K_AMAX, _V_AMAX, _LOGIT_AMAX
    a = _per_head_amax(x)
    cur = {"q": _Q_AMAX, "k": _K_AMAX, "v": _V_AMAX, "logit": _LOGIT_AMAX}[slot]
    if cur is None:
        cur = a.cpu()
    else:
        cur = torch.maximum(cur.to(a.device), a).cpu()
    if slot == "q":
        _Q_AMAX = cur
    elif slot == "k":
        _K_AMAX = cur
    elif slot == "v":
        _V_AMAX = cur
    else:
        _LOGIT_AMAX = cur


def integer_eager_attention_forward(
    module: nn.Module,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: torch.Tensor | None,
    scaling: float,
    dropout: float = 0.0,
    **kwargs,
):
    """Drop-in replacement for ``modeling_gemma.eager_attention_forward``."""
    # Prefer the same repeat_kv the live module graph uses.
    try:
        from transformers.models.gemma.modeling_gemma import repeat_kv
    except Exception:
        def repeat_kv(hidden_states: torch.Tensor, n_rep: int) -> torch.Tensor:
            batch, num_key_value_heads, slen, head_dim = hidden_states.shape
            if n_rep == 1:
                return hidden_states
            hidden_states = hidden_states[:, :, None, :, :].expand(batch, num_key_value_heads, n_rep, slen, head_dim)
            return hidden_states.reshape(batch, num_key_value_heads * n_rep, slen, head_dim)

    key_states = repeat_kv(key, module.num_key_value_groups)
    value_states = repeat_kv(value, module.num_key_value_groups)

    if not _USE_INTEGER_ATTN or _ATTN_CALIBRATING:
        if _ATTN_CALIBRATING:
            _update_amax("q", query)
            _update_amax("k", key)    # before repeat_kv: one amax per KV head, not per copy
            _update_amax("v", value)
            # the per-channel variants calibrate their own (H, D) ranges from here, because
            # this branch returns without reaching integer_attention
            from openpi.full_graph_quant.perchannel import attn_patch as _pc  # noqa: PLC0415

            _pc.observe_if_calibrating(query, key_states, value_states)
            scores = torch.matmul(query.float(), key_states.float().transpose(-1, -2)) * float(scaling)
            if attention_mask is not None:
                am = attention_mask[:, :, :, : key_states.shape[-2]].float()
                scores = scores + am
                blocked = am < -1e4
                scores_abs = torch.where(blocked, torch.zeros_like(scores), scores.detach().float().abs())
            else:
                scores_abs = scores.detach().float().abs()
            global _LOGIT_AMAX
            la = scores_abs.amax(dim=(0, 2, 3)).clamp_min(1e-8)
            if _LOGIT_AMAX is None:
                _LOGIT_AMAX = la.cpu()
            else:
                _LOGIT_AMAX = torch.maximum(_LOGIT_AMAX.to(la.device), la).cpu()
        attn_weights = torch.matmul(query, key_states.transpose(2, 3)) * scaling
        if attention_mask is not None:
            causal_mask = attention_mask[:, :, :, : key_states.shape[-2]]
            attn_weights = attn_weights + causal_mask
        attn_weights = F.softmax(attn_weights, dim=-1, dtype=torch.float32).to(query.dtype)
        if dropout > 0.0:
            attn_weights = F.dropout(attn_weights, p=dropout, training=module.training)
        attn_output = torch.matmul(attn_weights, value_states)
        attn_output = attn_output.transpose(1, 2).contiguous()
        return attn_output, attn_weights

    assert _Q_SCALE is not None and _K_SCALE is not None and _V_SCALE is not None
    n_heads = query.shape[1]
    q_s = _Q_SCALE.to(query.device)
    k_s = _K_SCALE.to(query.device)
    v_s = _V_SCALE.to(query.device)
    from openpi.full_graph_quant.int_sim import int_rope  # noqa: PLC0415

    if int_rope._USE_INTEGER_ROPE and int_rope._SCALE["q_out"] is not None:  # noqa: SLF001
        # Q and K arrive from integer RoPE already as codes on its q_out / k_out grids.
        # Quantise onto those same grids so this step is the identity, not a second requant
        # onto a separately calibrated (numerically near-identical) scale.
        q_s = int_rope._SCALE["q_out"].to(query.device)  # noqa: SLF001
        k_s = int_rope._SCALE["k_out"].to(query.device)  # noqa: SLF001
    l_s = _LOGIT_SCALE.to(query.device) if _LOGIT_SCALE is not None else (q_s * k_s * float(scaling))
    # K/V scales are per KV head. A single KV head (MQA, Gemma) simply broadcasts over the
    # repeated query heads; several KV heads (GQA) are repeated the way repeat_kv repeats them.
    k_s = _per_query_head(k_s, n_heads)
    v_s = _per_query_head(v_s, n_heads)

    out_scale = _dual_stream_out_scale(module, query.shape[2], query.device) if OUT_SINGLE_GRID else None
    attn_output, attn_weights = integer_attention(
        query,
        key_states,
        value_states,
        attention_mask,
        scaling,
        q_scale=q_s,
        k_scale=k_s,
        v_scale=v_s,
        logit_scale=l_s,
        bits=_ATTN_BITS,
        prob_bits=_PROB_BITS,
        io_bits=_IO_BITS,
        audit_site="gemma_dual_stream_attn",
        out_scale=out_scale,
    )
    return attn_output, attn_weights


def patch_dual_stream_integer_attention(*, bits: int = 16, prob_bits: int = 16, io_bits: int = 16) -> None:
    """Monkeypatch Gemma ``eager_attention_forward`` used by dual-stream denoise."""
    global _USE_INTEGER_ATTN, _ORIG_EAGER, _ORIG_EAGER_HF, _ATTN_BITS, _PROB_BITS, _IO_BITS
    _ATTN_BITS = int(bits)
    _PROB_BITS = int(prob_bits)
    _IO_BITS = int(io_bits)
    # OpenPI copies transformers_replace into site-packages/transformers; dual-stream
    # imports ``transformers.models.gemma.modeling_gemma`` (see gemma_pytorch.py).
    import transformers.models.gemma.modeling_gemma as hf_gemma

    if _ORIG_EAGER_HF is None:
        _ORIG_EAGER_HF = hf_gemma.eager_attention_forward
    hf_gemma.eager_attention_forward = integer_eager_attention_forward
    # Also patch any already-imported alias modules sharing the same function object.
    try:
        import openpi.models_pytorch.gemma_pytorch as gp

        if hasattr(gp, "modeling_gemma"):
            if _ORIG_EAGER is None:
                _ORIG_EAGER = gp.modeling_gemma.eager_attention_forward
            gp.modeling_gemma.eager_attention_forward = integer_eager_attention_forward
    except Exception:
        pass
    _USE_INTEGER_ATTN = True
    LOGGER.info("patched dual-stream eager_attention_forward (core bits=%d, prob bits=%d, io bits=%d)", _ATTN_BITS, _PROB_BITS, _IO_BITS)


def unpatch_dual_stream_integer_attention() -> None:
    """Restore the original eager_attention_forward in both namespaces."""
    global _USE_INTEGER_ATTN, _ORIG_EAGER, _ORIG_EAGER_HF
    _USE_INTEGER_ATTN = False
    if _ORIG_EAGER_HF is not None:
        import transformers.models.gemma.modeling_gemma as hf_gemma

        hf_gemma.eager_attention_forward = _ORIG_EAGER_HF
    if _ORIG_EAGER is not None:
        try:
            import openpi.models_pytorch.gemma_pytorch as gp

            gp.modeling_gemma.eager_attention_forward = _ORIG_EAGER
        except Exception:
            pass


class BridgedIntSiglipAttention(nn.Module):
    """Float I/O wrapper replacing SiglipAttention with integer attention core."""

    def __init__(self, attn: nn.Module, *, bits: int = 16, prob_bits: int = 16, io_bits: int = 16, name: str = ""):
        super().__init__()
        self.name = name
        self.bits = bits
        self.prob_bits = prob_bits
        self.io_bits = io_bits
        self.embed_dim = attn.embed_dim
        self.num_heads = attn.num_heads
        self.head_dim = attn.head_dim
        self.scale = attn.scale
        self.q_proj = attn.q_proj #these are all BridgedIntLinear objects, 811 graph buidler
        self.k_proj = attn.k_proj
        self.v_proj = attn.v_proj
        self.out_proj = attn.out_proj
        n = self.num_heads #16, per head sclaes
        #activation placeholders
        #siglip instatiated as an object, each obj has its own scales
        self.register_buffer("q_scale", torch.ones(n)) 
        self.register_buffer("k_scale", torch.ones(n))
        self.register_buffer("v_scale", torch.ones(n))
        self.register_buffer("logit_scale", torch.ones(n))
        self.register_buffer("q_amax", torch.zeros(n))
        self.register_buffer("k_amax", torch.zeros(n))
        self.register_buffer("v_amax", torch.zeros(n))
        self.register_buffer("logit_amax", torch.zeros(n))
        self.calibrating = False
        try:
            self.compute_dtype = next(attn.parameters()).dtype 
            #just tries to figure out what to convert the output of attn to (fp16 here)
        except StopIteration:
    
            # After BridgedIntLinear swaps, projections may be buffer-only.
            try:
                self.compute_dtype = next(attn.buffers()).dtype
            except StopIteration:
                self.compute_dtype = torch.bfloat16
            if not self.compute_dtype.is_floating_point:
                self.compute_dtype = torch.bfloat16

    def enable_calibration(self) -> None: #set activation maxes to 0
        self.calibrating = True
        self.q_amax.zero_()
        self.k_amax.zero_()
        self.v_amax.zero_()
        self.logit_amax.zero_()

    def freeze_scales(self) -> None: #etc etc
        self.calibrating = False
        qmax = float(_qmax(self.bits))
        self.q_scale.copy_((self.q_amax.clamp_min(1e-8) / qmax).cpu())
        self.k_scale.copy_((self.k_amax.clamp_min(1e-8) / qmax).cpu())
        self.v_scale.copy_((self.v_amax.clamp_min(1e-8) / qmax).cpu())
        self.logit_scale.copy_((self.logit_amax.clamp_min(1e-8) / float(_qmax(self.io_bits))).cpu())

    def forward(self, hidden_states, attention_mask=None, output_attentions=False): #called from res
        B, S, _ = hidden_states.shape
        q = self.q_proj(hidden_states) #bridgedintlinear calls, explored in bridgeintlinear
        k = self.k_proj(hidden_states)
        v = self.v_proj(hidden_states)
        q = q.view(B, S, self.num_heads, self.head_dim).transpose(1, 2) #split into heads
        k = k.view(B, S, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, S, self.num_heads, self.head_dim).transpose(1, 2)

        if self.calibrating: #store all activation scales for logits, etc, etc
            # per-channel variants calibrate their (H, D) ranges from here too, so the ViT
            # contributes alongside the VLM and the action expert
            from openpi.full_graph_quant.perchannel import attn_patch as _pc  # noqa: PLC0415

            _pc.observe_if_calibrating(q, k, v)
            self.q_amax.copy_(torch.maximum(self.q_amax.to(q.device), _per_head_amax(q)).to(self.q_amax.device))
            self.k_amax.copy_(torch.maximum(self.k_amax.to(k.device), _per_head_amax(k)).to(self.k_amax.device))
            self.v_amax.copy_(torch.maximum(self.v_amax.to(v.device), _per_head_amax(v)).to(self.v_amax.device))
            scores = torch.matmul(q.float(), k.float().transpose(-1, -2)) * float(self.scale)
            finite = torch.isfinite(scores)
            scores_abs = torch.where(finite, scores.abs(), torch.zeros_like(scores))
            la = scores_abs.amax(dim=(0, 2, 3)).clamp_min(1e-8)
            self.logit_amax.copy_(torch.maximum(self.logit_amax.to(la.device), la).to(self.logit_amax.device))
            weights = F.softmax(scores, dim=-1, dtype=torch.float32).to(q.dtype)
            out = torch.matmul(weights, v).transpose(1, 2).contiguous().reshape(B, S, self.embed_dim)
            out = self.out_proj(out)
            return (out, weights) if output_attentions else (out, None)

        out, weights = integer_attention(# int att function
            q,
            k,
            v,
            attention_mask,
            float(self.scale),
            q_scale=self.q_scale,
            k_scale=self.k_scale,
            v_scale=self.v_scale,
            logit_scale=self.logit_scale,
            bits=self.bits,
            prob_bits=self.prob_bits,
            io_bits=self.io_bits,
            audit_site=self.name or "siglip_attn",
            out_scale=float(self.out_proj.act_scale) if OUT_SINGLE_GRID else None,
        )
        out = out.reshape(B, S, self.embed_dim).to(self.compute_dtype)
        out = self.out_proj(out)
        return (out, weights) if output_attentions else (out, None)
