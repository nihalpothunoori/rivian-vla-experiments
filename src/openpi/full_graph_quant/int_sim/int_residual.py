"""Int16 residual stream for the strict-glue milestone (blueprint §1.2 int_residual_add).

Device semantics per site: operands enter the add on a common int16 grid →
int32 add → dyadic requant to the site's output stream grid. Gated residuals
(expert adaRMS: ``x + y·gate``) additionally quantize the gate to its own
int16 grid and requant the int32 product onto the common grid before adding.

Site identity: every residual add in the eval graph occurs in a deterministic
order within one top-level forward, so sites are keyed ``{kind}:{index}``
where ``kind`` ∈ {prefix, suffix, dual, vis} and the index is a call counter
reset at the start of each forward:

- Gemma adds (both HF decoder-layer path and the openpi dual-stream loop)
  funnel through the module-level ``modeling_gemma._gated_residual`` — one
  patch covers all of them. The counter resets in a thin wrapper around
  ``PaliGemmaWithExpertModel.forward`` (which also classifies the kind).
- SigLIP adds are inline in ``SiglipEncoderLayer.forward`` and the
  position-embedding add in ``SiglipVisionEmbeddings.forward`` — both class
  forwards are replaced; the counter resets at the embeddings call.

Each site gets statically calibrated scales (amax), matching the per-site
static requant a device graph would compile.
"""

from __future__ import annotations

import logging
from typing import Optional

import torch

from openpi.full_graph_quant.int_sim.requant import (
    RoundingMode,
    _round_div_pow2,
    decompose_scale_ratio,
)

LOGGER = logging.getLogger("full_graph_quant.int_sim.int_residual")

# Carrier width: 32767 for the int16 strict stream, 127 after patch_integer_residuals(bits=8).
# Read at freeze and at every add, so it must be set before calibration.
_QMAX = 32767

# These are MODULE-level on purpose, and it is load-bearing. The residual stream is entered
# through patched functions (`_gated_residual`, the SigLIP forwards), not through a module
# instance, so there is no `self` to hang per-site state on. Consequences to respect:
#   * `state_dict()` cannot see any of this. `int_sim/export.py` captures `_SITES` explicitly
#     -- that is why a payload written by the old `m*_sanity` runners is not loadable.
#   * `_SITES` is keyed `{kind}:{idx}` and holds the frozen scales for 127 distinct sites.
#     Converting it to instance state, or reordering the forward so the keys land
#     differently, silently rescales the residual stream.
#   * `_COUNTERS`/`_KIND` are per-call cursors, reset every forward, and are deliberately
#     NOT exported -- restoring a stale cursor misaligns every site key.
_USE_INTEGER_RES = False
_CALIBRATING = False
_ROUNDING: RoundingMode = "rne"
_SITES: dict[str, "_ResSite"] = {}
_COUNTERS: dict[str, int] = {}
_KIND: str = "unset"
# (prefix rows, suffix rows) of the current forward -- which query rows belong to which
# stream. Per-call like _KIND (not exported); read by int_attention for the head-merge grid.
_SEQ_LENS: tuple[int, int] = (0, 0)
# Timestep-aware expert residual (all-int8 PTQ arm): when set, suffix sites are keyed by the
# flow time of the current denoise step, ``suffix@{t}:{idx}``, so each of the num_steps steps
# gets its own scales. _TKEY is written by int_boundary's embed_suffix patch every step.
TIME_KEYED_SUFFIX = False
# Static per-channel residual carrier (all-int8 study; the device does per-channel scales):
# every site's operand / gate / output grids are per hidden channel, and each rescale is a
# per-channel dyadic (multiplier, shift). Set by patch_integer_residuals(per_channel=True)
# BEFORE calibration -- the sites record per-channel amax only then.
PER_CHANNEL = False
_TKEY: float | None = None
_ORIG_GATED = None
_ORIG_PGWE_FWD = None
_ORIG_SIGLIP_LAYER_FWD = None
_ORIG_SIGLIP_EMB_FWD = None


class _ResSite:
    """Calibrated state for one residual-add site."""

    def __init__(self, key: str):
        self.key = key
        self.amax_x = 0.0  # add operand 1 (residual)
        self.amax_t = 0.0  # add operand 2 (y or y·gate)
        self.amax_y = 0.0  # raw y (pre-gate)
        self.amax_g = 0.0  # gate
        self.amax_out = 0.0
        self.frozen = False
        self.s_common = 1.0
        self.s_y = 1.0
        self.s_g = 1.0
        self.s_out = 1.0
        self.dy_gate: tuple[int, int] = (1, 0)  # (s_y·s_g)/s_common
        self.dy_out: tuple[int, int] = (1, 0)  # s_common/s_out

    def _observe_per_channel(self, x, y, gate, out) -> None:
        def cmax(v):
            return v.detach().float().abs().reshape(-1, v.shape[-1]).amax(0).cpu()

        def upd(name, v):
            cur = getattr(self, name)
            setattr(self, name, v if not torch.is_tensor(cur) else torch.maximum(cur, v))

        t = y if gate is None else y * gate
        upd("amax_x", cmax(x))
        upd("amax_t", cmax(t))
        upd("amax_y", cmax(y))
        if gate is not None:
            upd("amax_g", cmax(gate))
        upd("amax_out", cmax(out))

    def observe(self, x: torch.Tensor, y: torch.Tensor, gate: Optional[torch.Tensor], out: torch.Tensor):
        if PER_CHANNEL:
            self.per_channel = True
            return self._observe_per_channel(x, y, gate, out)
        t = y if gate is None else y * gate
        self.amax_x = max(self.amax_x, float(x.detach().float().abs().max()))
        self.amax_t = max(self.amax_t, float(t.detach().float().abs().max()))
        self.amax_y = max(self.amax_y, float(y.detach().float().abs().max()))
        if gate is not None:
            self.amax_g = max(self.amax_g, float(gate.detach().float().abs().max()))
        self.amax_out = max(self.amax_out, float(out.detach().float().abs().max()))

    def _freeze_per_channel(self):
        def vec(a):
            return (a if torch.is_tensor(a) else torch.full_like(self.amax_x, float(a))).clamp_min(1e-8)

        def dyadic(r):
            # vectorized decompose_scale_ratio: r * 2**n in [2**30, 2**31)
            r = r.double().clamp_min(1e-30)
            n = (30 - torch.floor(torch.log2(r))).clamp(0, 62).to(torch.int64)
            m = torch.round(r * torch.pow(2.0, n.double())).clamp(max=2**31 - 1).to(torch.int64)
            return m, n

        self.s_common = torch.maximum(vec(self.amax_x), vec(self.amax_t)) / _QMAX
        self.s_y = vec(self.amax_y) / _QMAX
        self.s_g = vec(self.amax_g) / _QMAX
        self.s_out = vec(self.amax_out) / _QMAX
        self.dy_gate = dyadic(self.s_y * self.s_g / self.s_common)
        self.dy_out = dyadic(self.s_common / self.s_out)
        self.frozen = True

    def freeze(self):
        if getattr(self, "per_channel", False):
            return self._freeze_per_channel()
        self.s_common = max(self.amax_x, self.amax_t, 1e-8) / _QMAX
        self.s_y = max(self.amax_y, 1e-8) / _QMAX
        self.s_g = max(self.amax_g, 1e-8) / _QMAX
        self.s_out = max(self.amax_out, 1e-8) / _QMAX
        self.dy_gate = decompose_scale_ratio(self.s_y * self.s_g / self.s_common)
        self.dy_out = decompose_scale_ratio(self.s_common / self.s_out)
        self.frozen = True


def _q16(x: torch.Tensor, s: float) -> torch.Tensor:
    return torch.round(x.float() / s).clamp(-_QMAX, _QMAX).to(torch.int64) # self explan


def _int_add_per_channel(site: _ResSite, x: torch.Tensor, y: torch.Tensor, gate: Optional[torch.Tensor]) -> torch.Tensor:
    """Same device op as _int_add with every grid per hidden channel (static, calibrated)."""
    from openpi.full_graph_quant.int_sim import audit
    from openpi.full_graph_quant.int_sim.requant import _round_div_pow2_tensor

    dev = x.device

    def q(v, s):
        return torch.round(v.float() / s.to(dev)).clamp(-_QMAX, _QMAX).to(torch.int64)

    x_q = q(x, site.s_common)
    if gate is None:
        t_q = q(y, site.s_common)
    else:
        m, n = site.dy_gate
        prod = q(y, site.s_y) * q(gate, site.s_g)
        t_q = _round_div_pow2_tensor(prod * m.to(dev), n.to(dev), _ROUNDING).clamp(-_QMAX, _QMAX)
    acc = x_q + t_q
    m, n = site.dy_out
    out_q = _round_div_pow2_tensor(acc * m.to(dev), n.to(dev), _ROUNDING).clamp(-_QMAX, _QMAX)
    if audit.ENABLED:
        kind = site.key.split(":")[0]
        audit.record_int(f"residual_{kind}", "operands_int16", x_q, qmax=_QMAX)
        audit.record_int(f"residual_{kind}", "add_acc_int32", acc, qmax=(1 << 31) - 1)
        audit.record_int(f"residual_{kind}", "out_int16", out_q, qmax=_QMAX)
    return (out_q.float() * site.s_out.to(dev)).to(x.dtype)


def _int_add(site: _ResSite, x: torch.Tensor, y: torch.Tensor, gate: Optional[torch.Tensor]) -> torch.Tensor:
    from openpi.full_graph_quant.int_sim import audit

    if getattr(site, "per_channel", False):
        return _int_add_per_channel(site, x, y, gate)

    x_q = _q16(x, site.s_common)# quantized wrt to site

    if gate is None:
        t_q = _q16(y, site.s_common) #gate from adaptive rms
        #if none the output is just quantized for y
    else:
        prod = _q16(y, site.s_y) * _q16(gate, site.s_g)  # otherwise use the output and gate specific scales
        m, n = site.dy_gate #dyadic scale info
        t_q = _round_div_pow2(prod * m, n, _ROUNDING).clamp(-_QMAX, _QMAX) #quantize

    acc = x_q + t_q  # int32 accumulate add
    m, n = site.dy_out #scales
    out_q = _round_div_pow2(acc * m, n, _ROUNDING).clamp(-_QMAX, _QMAX) #dyadic requant

    if audit.ENABLED:
        kind = site.key.split(":")[0]
        audit.record_int(f"residual_{kind}", "operands_int16", x_q, qmax=_QMAX)
        audit.record_int(f"residual_{kind}", "add_acc_int32", acc, qmax=(1 << 31) - 1)
        audit.record_int(f"residual_{kind}", "out_int16", out_q, qmax=_QMAX)

    return (out_q.float() * site.s_out).to(x.dtype) #for next module dequantize


def _site(kind_key: str) -> _ResSite:
    """Fetch or create the _ResSite holding one site's frozen scales."""
    s = _SITES.get(kind_key)
    if s is None:
        s = _ResSite(kind_key)
        _SITES[kind_key] = s
    return s


def _next_key(kind: str) -> str:
    """Advance this kind's call counter and return the '{kind}:{idx}' site key.
    
    Order-dependent by construction: reordering the forward changes which scales a site gets.
    """
    idx = _COUNTERS.get(kind, 0)
    _COUNTERS[kind] = idx + 1
    return f"{kind}:{idx}"


def _residual_add(kind: str, x: torch.Tensor, y: torch.Tensor, gate: Optional[torch.Tensor]) -> torch.Tensor:
    #selects scale per layer

    key = _next_key(kind) #advances counter from prev
    ref = x + y if gate is None else x + y * gate #is the reference in bf16 for calibration
    #actual quantization done in int_add
    if _CALIBRATING:
        _site(key).observe(x, y, gate, ref)# pass everything through
        return ref
    site = _SITES.get(key)
    if not _USE_INTEGER_RES or site is None or not site.frozen:
        #prev version passed ref if conds not met
        #tested, made sure fail conds raise error
        if not _USE_INTEGER_RES:
            why = "integer residual patch is disabled (_USE_INTEGER_RES is False)"
        elif site is None:
            why = (f"no calibrated site for key {key!r} ({len(_SITES)} sites known); the forward "
                   "order differs from calibration or calibration never ran")
        else:
            why = f"site {key!r} was observed but freeze_residual_scales() was never called"
        raise RuntimeError(f"int_residual: float residual add requested at inference: {why}")

    return _int_add(site, x, y, gate) #passes layer #, x and y to be added and gate


def _patched_gated_residual(x, y, gate):
    if x is None and y is None:
        return None
    if x is None or y is None:
        return x if x is not None else y
    return _residual_add(_KIND, x, y, gate)


def _make_pgwe_forward(orig): 
    def forward(self, attention_mask=None, position_ids=None, past_key_values=None,
                inputs_embeds=None, use_cache=None, adarms_cond=None):
        global _KIND, _SEQ_LENS
        #cateogrizes based on the call, used by gemma_pytorch 113
        #go to modeling_gemma 344
        if inputs_embeds[1] is None: #prefix
            _KIND = "prefix"
        elif inputs_embeds[0] is None: #suffix
            _KIND = "suffix"
        else:
            _KIND = "dual"
        if _KIND == "suffix" and TIME_KEYED_SUFFIX:
            if _TKEY is None:
                raise RuntimeError("int_residual: TIME_KEYED_SUFFIX needs int_boundary's embed_suffix patch (strict glue)")
            _KIND = f"suffix@{_TKEY}"
        _COUNTERS[_KIND] = 0
        _SEQ_LENS = tuple(0 if e is None else int(e.shape[1]) for e in inputs_embeds[:2])
        return orig(self, attention_mask=attention_mask, position_ids=position_ids,
                    past_key_values=past_key_values, inputs_embeds=inputs_embeds,
                    use_cache=use_cache, adarms_cond=adarms_cond)

    return forward


def _make_siglip_layer_forward(): # 
    def forward(self, hidden_states, attention_mask, output_attentions=False):
        residual = hidden_states
        hidden_states = self.layer_norm1(hidden_states)
        hidden_states, attn_weights = self.self_attn(
            hidden_states=hidden_states,
            attention_mask=attention_mask,
            output_attentions=output_attentions,
        )
        hidden_states = _residual_add("vis", residual, hidden_states, None)

        residual = hidden_states
        hidden_states = self.layer_norm2(hidden_states)
        hidden_states = self.mlp(hidden_states)
        hidden_states = _residual_add("vis", residual, hidden_states, None)

        outputs = (hidden_states,)
        if output_attentions:
            outputs += (attn_weights,)
        return outputs

    return forward


def _make_siglip_emb_forward():
    def forward(self, pixel_values, interpolate_pos_encoding=False):
        _COUNTERS["vis"] = 0
        target_dtype = self.patch_embedding.weight.dtype
        patch_embeds = self.patch_embedding(pixel_values.to(dtype=target_dtype))
        embeddings = patch_embeds.flatten(2).transpose(1, 2)
        if interpolate_pos_encoding:
            raise NotImplementedError("interpolate_pos_encoding unsupported in int-sim")
        pos = self.position_embedding(self.position_ids)
        return _residual_add("vis", embeddings, pos.expand_as(embeddings), None)

    return forward





def enable_residual_calibration() -> None:
    global _CALIBRATING
    _CALIBRATING = True
    _SITES.clear()


def freeze_residual_scales() -> None:
    global _CALIBRATING
    _CALIBRATING = False
    for s in _SITES.values():
        s.freeze()
    LOGGER.info("residual scales frozen: %d sites", len(_SITES))


def patch_integer_residuals(*, rounding: RoundingMode = "rne", bits: int = 16, per_channel: bool = False) -> None: #CALLED by graph builder inside apply int sim graph
#called at build time

    #calls type of residual patched func
    #which then calls res add which calls int add

    global _USE_INTEGER_RES, _ROUNDING, _ORIG_GATED, _ORIG_PGWE_FWD
    global _ORIG_SIGLIP_LAYER_FWD, _ORIG_SIGLIP_EMB_FWD
    import transformers.models.gemma.modeling_gemma as hf_gemma
    import transformers.models.siglip.modeling_siglip as hf_siglip
    import openpi.models_pytorch.gemma_pytorch as gp

    global _QMAX, PER_CHANNEL
    _ROUNDING = rounding
    _QMAX = (1 << (int(bits) - 1)) - 1
    PER_CHANNEL = bool(per_channel)
    if _ORIG_GATED is None:
        _ORIG_GATED = hf_gemma._gated_residual  #the gemma.gated_residual replaced with this function
        #called from GemmaDecoderLayer.forward
    hf_gemma._gated_residual = _patched_gated_residual  

    if _ORIG_PGWE_FWD is None:
        _ORIG_PGWE_FWD = gp.PaliGemmaWithExpertModel.forward #etc etc
    gp.PaliGemmaWithExpertModel.forward = _make_pgwe_forward(_ORIG_PGWE_FWD)

    if _ORIG_SIGLIP_LAYER_FWD is None: #replaces encoder layer
        _ORIG_SIGLIP_LAYER_FWD = hf_siglip.SiglipEncoderLayer.forward
    hf_siglip.SiglipEncoderLayer.forward = _make_siglip_layer_forward()

    if _ORIG_SIGLIP_EMB_FWD is None:
        _ORIG_SIGLIP_EMB_FWD = hf_siglip.SiglipVisionEmbeddings.forward
    hf_siglip.SiglipVisionEmbeddings.forward = _make_siglip_emb_forward() #embedding of the image and pos emb to the tokens

    _USE_INTEGER_RES = True
    LOGGER.info("patched integer residual stream (gemma gated + siglip layers/embeddings, qmax=%d)", _QMAX)


def unpatch_integer_residuals() -> None:
    global _USE_INTEGER_RES
    _USE_INTEGER_RES = False
    import transformers.models.gemma.modeling_gemma as hf_gemma
    import transformers.models.siglip.modeling_siglip as hf_siglip
    import openpi.models_pytorch.gemma_pytorch as gp

    if _ORIG_GATED is not None:
        hf_gemma._gated_residual = _ORIG_GATED  # noqa: SLF001
    if _ORIG_PGWE_FWD is not None:
        gp.PaliGemmaWithExpertModel.forward = _ORIG_PGWE_FWD
    if _ORIG_SIGLIP_LAYER_FWD is not None:
        hf_siglip.SiglipEncoderLayer.forward = _ORIG_SIGLIP_LAYER_FWD
    if _ORIG_SIGLIP_EMB_FWD is not None:
        hf_siglip.SiglipVisionEmbeddings.forward = _ORIG_SIGLIP_EMB_FWD


def sites_summary() -> dict:
    return {
        "n_sites": len(_SITES),
        "kinds": sorted({k.split(":")[0] for k in _SITES}),
        "frozen": all(s.frozen for s in _SITES.values()) if _SITES else False,
    }
