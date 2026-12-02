"""Step-by-step audit of the integer attention core in the strict-int16 and hybrid models.

``int_sim/audit.py`` records Q/K/V, the int16 logits and the final probabilities, but none of
the arithmetic between them. This script hooks ``int_attention.integer_attention`` (the one
function every shipped attention site funnels through: SigLIP, the VLM prefix and the action
expert), captures every intermediate of each call, and checks each step against an exact
float64 reference:

    quantize q/k/v   dtype, |v| <= qmax, fraction of values the clamp actually cut off
    QK^T             inputs integer-valued; fp32 result vs exact float64 (TF32 / 2^24 exactness)
    rescale + mask   int16 logits vs round(exact_scores * q_s*k_s*scaling / logit_scale)
    mask             blocked logits == -32767 and blocked probabilities == exactly 0
    I-BERT exp       dtype/range of the int32 mantissa; error vs true exp
    normalize        probs dtype, row sums within qmax +- S_k/2, error vs float64 softmax of the same logits
    P.V              inputs on-grid; fp32 result vs exact integer product; int32 accumulator fit
    x v_scale        returned output vs exact reference

Nothing in the model is modified: the wrappers pass every call straight through and only
observe. Per-channel and flash attention bypass this core, so calls routed there are logged as
skipped rather than audited.

Outputs (default ``outputs/attention_audit/<model>/``):
    calls.jsonl    one JSON object per attention call, every stat
    summary.json   per-check worst value and number of calls affected
    summary.txt    the same, human-readable (also printed)
    tensors.pt     the actual tensors (one head) of the first --dump calls per group
    tensors.txt    those tensors printed: one query row, every stage next to its exact reference

    python scripts/attention_audit.py --model strict      # int16 model
    python scripts/attention_audit.py --model hybrid_v2   # shipped int8/int16 hybrid
    python scripts/attention_audit.py --load model.pt     # an --export payload: the exact shipped scales
    python scripts/attention_audit.py --selftest          # synthetic tensors, no model needed

``--model`` rebuilds from ``outputs/teacher_pytorch`` + ``outputs/calibration_64_v2.pt``, so it audits
whatever those two files produce. ``--load`` audits the integers and frozen scales stored in an
exported payload, with no rebuild in between -- prefer it when a payload exists.
"""

from __future__ import annotations

import argparse
import collections
import dataclasses
import json
import logging
import pathlib
import sys
import time

import torch

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "src"))

from openpi.full_graph_quant.int_sim import int_attention as ia  # noqa: E402
from openpi.full_graph_quant.int_sim import int_softmax as ism  # noqa: E402

LOG = logging.getLogger("attention_audit")

MODELS = ("strict", "hybrid", "hybrid_v2")
BLOCK_THRESHOLD = -1e4  # int_attention.py treats mask < -1e4 as blocked
FP32_EXACT = 2**24
INT32_MAX = 2**31 - 1


# ------------------------------------------------------------------------------ capture


@dataclasses.dataclass
class _Capture:
    quant: list = dataclasses.field(default_factory=list)  # q_q, k_q, v_q
    clipped: list = dataclasses.field(default_factory=list)  # pre-clamp fraction rounded past qmax
    matmul: list = dataclasses.field(default_factory=list)  # (a, b, out): QK^T then P.V
    softmax: list = dataclasses.field(default_factory=list)  # (logits_in, blocked, scale, probs_out)
    exp: list = dataclasses.field(default_factory=list)  # (shifted_in, scale, w_out)


def _wrap_quantize(orig, cap: _Capture):
    def f(x, scale, bits):
        out = orig(x, scale, bits)
        qmax = 32767 if bits == 16 else 127
        s = scale.to(device=x.device, dtype=torch.float32).view(1, -1, 1, 1).clamp_min(1e-12)
        cap.quant.append(out)
        cap.clipped.append(float((torch.round(x.float() / s).abs() > qmax).float().mean()))
        return out

    return f


def _wrap_matmul(orig, cap: _Capture):
    def f(a, b, *args, **kwargs):
        out = orig(a, b, *args, **kwargs)
        cap.matmul.append((a, b, out))
        return out

    return f


def _wrap_softmax(orig, cap: _Capture):
    def f(logits_i16, *, logit_scale, prob_bits=16, blocked=None):
        out = orig(logits_i16, logit_scale=logit_scale, prob_bits=prob_bits, blocked=blocked)
        cap.softmax.append((logits_i16, blocked, logit_scale, out))
        return out

    return f


def _wrap_exp(orig, cap: _Capture):
    def f(x_q, *, logit_scale):
        out = orig(x_q, logit_scale=logit_scale)
        cap.exp.append((x_q, logit_scale, out))  # scale may be a per-head broadcast tensor
        return out

    return f


# ------------------------------------------------------------------------------ checks


def _is_int_dtype(t: torch.Tensor) -> bool:
    return not t.is_floating_point() and not t.is_complex() and t.dtype != torch.bool


def _int_check(t: torch.Tensor, qmax: int) -> dict:
    """What audit.record_int checks, plus how often the clamp actually bit."""
    a = t.detach()
    amax = float(a.abs().max()) if a.numel() else 0.0
    return {
        "dtype": str(a.dtype).replace("torch.", ""),
        "is_int_dtype": _is_int_dtype(a),
        "qmax": qmax,
        "amax": amax,
        "overflow": amax > qmax,
        "at_qmax_frac": float((a.abs() >= qmax).float().mean()) if a.numel() else 0.0,
    }


def _integer_valued(t: torch.Tensor) -> bool:
    return bool((t == torch.round(t)).all())


def _rel(err: torch.Tensor, ref: torch.Tensor) -> float:
    return float(err.abs().max() / ref.abs().max().clamp_min(1e-30))


@torch.no_grad()
def _analyse(cap: _Capture, *, query, key, attention_mask, scaling, q_scale, k_scale, v_scale,
             logit_scale, bits, prob_bits, out) -> dict:
    qmax = 32767 if bits == 16 else 127
    pmax = (1 << prob_bits) - 1
    rec: dict = {}
    if len(cap.quant) != 3 or len(cap.matmul) != 2 or not cap.softmax:
        return {"capture_error": f"quant={len(cap.quant)} matmul={len(cap.matmul)} softmax={len(cap.softmax)}"}

    q_q, k_q, v_q = cap.quant
    rec["q_int"], rec["k_int"], rec["v_int"] = (_int_check(t, qmax) for t in (q_q, k_q, v_q))
    for name, frac in zip(("q_int", "k_int", "v_int"), cap.clipped):
        rec[name]["clipped_frac"] = frac  # values the clamp actually cut off

    # QK^T -------------------------------------------------------------------------------
    a, b, scores_i = cap.matmul[0]
    exact = torch.matmul(q_q.double(), k_q.double().transpose(-1, -2))
    diff = (scores_i.double() - exact).abs()
    rec["qk"] = {
        "input_dtype": str(a.dtype).replace("torch.", ""),
        "inputs_integer_valued": _integer_valued(a) and _integer_valued(b),
        "output_integer_valued": _integer_valued(scores_i),
        "max_abs_exact": float(exact.abs().max()),
        "exceeds_fp32_exact_range": float(exact.abs().max()) > FP32_EXACT,
        "exceeds_int32": float(exact.abs().max()) > INT32_MAX,
        "n_inexact": int((diff > 0).sum()),
        "frac_inexact": float((diff > 0).float().mean()),
        "max_abs_err": float(diff.max()),
        "max_rel_err": _rel(diff, exact),
    }

    # rescale + mask -> int16 logits -----------------------------------------------------
    logits = torch.cat([s[0] for s in cap.softmax], dim=1)
    probs_u = torch.cat([s[3] for s in cap.softmax], dim=1)
    H = logits.shape[1]
    head = (q_scale.double().to(exact.device) * k_scale.double().to(exact.device)).view(1, -1, 1, 1)
    real = exact * head * float(scaling)
    blocked = None
    if attention_mask is not None:
        cm = attention_mask[:, :, :, : key.shape[-2]].double().to(real.device)
        blocked = cm < BLOCK_THRESHOLD
        real = real + cm
    ls = logit_scale.double().to(real.device).reshape(-1).clamp(1e-12, 1e6)
    ls = ls.view(1, -1, 1, 1) if ls.numel() > 1 else ls.view(1, 1, 1, 1)
    for_q = real if blocked is None else torch.where(blocked, torch.zeros_like(real), real)
    ref_logits = torch.round(for_q / ls).clamp(-32767, 32767)
    if blocked is not None:
        ref_logits = torch.where(blocked, torch.full_like(ref_logits, -32767), ref_logits)
    ld = (logits.long() - ref_logits.long()).abs()
    unblocked = torch.ones_like(logits, dtype=torch.bool) if blocked is None else ~blocked.expand_as(logits)
    rec["logits"] = {
        **_int_check(logits, 32767),
        "clipped_frac": float((torch.round(for_q / ls).abs() > 32767)[unblocked].float().mean())
        if unblocked.any() else 0.0,
        "n_mismatch_vs_exact": int((ld > 0).sum()),
        "n_mismatch_gt_1lsb": int((ld > 1).sum()),
        "max_lsb_diff": int(ld.max()),
    }

    # mask -------------------------------------------------------------------------------
    if blocked is not None:
        bl = blocked.expand_as(logits)
        rec["mask"] = {
            "n_blocked": int(bl.sum()),
            "blocked_logits_all_floor": bool((logits[bl] == -32767).all()) if bl.any() else True,
            "blocked_probs_all_zero": bool((probs_u[bl] == 0).all()) if bl.any() else True,
            "max_blocked_prob": int(probs_u[bl].max()) if bl.any() else 0,
        }
    else:
        rec["mask"] = {"n_blocked": 0}

    # exp unit ----------------------------------------------------------------------------
    if cap.exp:
        worst_rel, n_bad_dtype, amax_out, min_out = 0.0, 0, 0, None
        for x_q, s, w in cap.exp:
            n_bad_dtype += int(not _is_int_dtype(w)) + int(not _is_int_dtype(x_q))
            s = torch.as_tensor(s, dtype=torch.float64, device=x_q.device)
            true = torch.exp(x_q.double().clamp(max=0) * s) * (1 << 16)
            sig = true >= 256  # ignore entries the shift has already flushed toward 1
            if sig.any():
                worst_rel = max(worst_rel, float(((w.double() - true).abs() / true)[sig].max()))
            amax_out = max(amax_out, int(w.max()))
            min_out = int(w.min()) if min_out is None else min(min_out, int(w.min()))
        rec["exp"] = {
            "n_calls": len(cap.exp),
            "non_int_dtypes": n_bad_dtype,
            "out_max": amax_out,
            "out_min": min_out,
            "out_within_2^16": amax_out <= 65535,
            "max_rel_err_vs_true_exp": worst_rel,
            "port_model_in_float": True,  # int_softmax.exp_q16 is a port model: exact exp rounded to the 2**-16 grid
        }

    # normalize -> probabilities ---------------------------------------------------------
    row = probs_u.long().sum(dim=-1)
    lr = logits.double() * ls
    if blocked is not None:
        lr = lr.masked_fill(blocked.expand_as(lr), float("-inf"))
    sm = torch.softmax(lr, dim=-1).nan_to_num(0.0)
    perr = (probs_u.double() / pmax - sm).abs()
    rec["probs"] = {
        **_int_check(probs_u, pmax),
        "row_sum_max": int(row.max()),
        "row_sum_min": int(row.min()),
        # each code is an independent rounded divide, so |row sum - qmax| <= S_k / 2 by construction
        "row_sum_max_abs_excess": int((row - pmax).abs().max()),
        "row_sum_beyond_rounding_bound": bool(((row - pmax).abs() > probs_u.shape[-1] // 2 + 1).any()),
        "max_abs_err_vs_float_softmax": float(perr.max()),
        "max_abs_err_in_lsb": float(perr.max() * pmax),
    }

    # P.V --------------------------------------------------------------------------------
    p_in, v_in, pv = cap.matmul[1]
    g = p_in.double() * pmax
    exact_int = torch.matmul(probs_u.double(), v_q.double())
    exact_pv = exact_int / pmax
    pdiff = (pv.double() - exact_pv).abs()
    rec["pv"] = {
        "prob_input_dtype": str(p_in.dtype).replace("torch.", ""),
        "prob_input_integer_valued": _integer_valued(p_in),  # False by design: probs are dequantized
        "prob_input_grid_residual": float((g - torch.round(g)).abs().max()),
        "v_input_integer_valued": _integer_valued(v_in),
        "max_abs_int_acc": float(exact_int.abs().max()),
        "int_acc_exceeds_int32": float(exact_int.abs().max()) > INT32_MAX,
        "max_abs_err": float(pdiff.max()),
        "max_rel_err": _rel(pdiff, exact_pv),
    }

    # x v_scale -> returned output -------------------------------------------------------
    vs = v_scale.double().to(exact_pv.device).view(1, -1, 1, 1)
    ref_out = (exact_pv * vs).transpose(1, 2)
    odiff = (out.double() - ref_out).abs()
    rec["output"] = {
        "dtype": str(out.dtype).replace("torch.", ""),
        "is_float_boundary": out.is_floating_point(),
        "max_abs_err": float(odiff.max()),
        "max_rel_err": _rel(odiff, ref_out),
    }
    rec["shape"] = {"B": int(query.shape[0]), "H": H, "Sq": int(query.shape[2]),
                    "Sk": int(key.shape[2]), "D": int(query.shape[3])}
    return rec


# ------------------------------------------------------------------------------ tensor dump


@torch.no_grad()
def _dump_tensors(cap: _Capture, *, attention_mask, key, scaling, q_scale, k_scale, logit_scale,
                  v_scale, prob_bits, pre_cast, head: int = 0) -> dict:
    """The actual tensors of one call (batch 0, one head), each next to its exact reference."""
    pmax = (1 << prob_bits) - 1
    q_q, k_q, v_q = (t[0, head].cpu() for t in cap.quant)
    qk = cap.matmul[0][2][0, head].double().cpu()
    qk_exact = q_q.double() @ k_q.double().T
    logits = torch.cat([s[0] for s in cap.softmax], dim=1)[0, head].cpu()
    probs = torch.cat([s[3] for s in cap.softmax], dim=1)[0, head].cpu()
    ls = logit_scale.double().reshape(-1).cpu()
    ls_h = float(ls[head] if ls.numel() > 1 else ls[0])
    real = qk_exact * float(q_scale.double().cpu()[head] * k_scale.double().cpu()[head]) * float(scaling)
    blocked = torch.zeros_like(real, dtype=torch.bool)
    if attention_mask is not None:
        cm = attention_mask[0, 0, :, : key.shape[-2]].double().cpu()
        blocked = cm < BLOCK_THRESHOLD
    logits_exact = torch.round(torch.where(blocked, torch.zeros_like(real), real) / ls_h).clamp(-32767, 32767)
    logits_exact = torch.where(blocked, torch.full_like(logits_exact, -32767), logits_exact).long()
    sm = torch.softmax((logits.double() * ls_h).masked_fill(blocked, float("-inf")), dim=-1).nan_to_num(0.0)
    exp_w = cap.exp[head][2][0, 0].cpu() if len(cap.exp) == logits.shape[0] or len(cap.exp) > head else None
    pv = cap.matmul[1][2][0, head].double().cpu()
    pv_exact = (probs.double() @ v_q.double()) / pmax
    vs = float(v_scale.double().cpu()[head])
    return {
        "head": head, "q_int": q_q, "k_int": k_q, "v_int": v_q,
        "qk_fp32": qk, "qk_exact": qk_exact, "logits_int16": logits, "logits_exact": logits_exact,
        "blocked": blocked, "exp_int": exp_w, "probs_int": probs, "probs_float_softmax": sm * pmax,
        "pv_fp32": pv, "pv_exact": pv_exact, "out_fp32": pre_cast[0, :, head].double().cpu(),
        "out_exact": pv_exact * vs,
        "scales": {"q": float(q_scale.cpu()[head]), "k": float(k_scale.cpu()[head]), "v": vs,
                   "logit": ls_h, "scaling": float(scaling)},
    }


def _format_dump(name: str, d: dict) -> str:
    """One label line, then each stage's tensor (query row 0, first 8 entries) with its dtype."""
    def row(t, dtype):
        vals = t[0, :8].tolist()
        fmt = (lambda v: f"{int(v)}") if dtype.startswith(("int", "uint")) else (
            lambda v: f"{v:.0f}" if abs(v) >= 1000 else f"{v:.4f}")
        return "[" + ", ".join(fmt(v) for v in vals) + "]"
    e = d["exp_int"]
    lines = [f"== {name} ==",
             f"q        {'int8' if d['q_int'].dtype == torch.int8 else 'int16':<8}{row(d['q_int'], 'int')}",
             f"k        {'int8' if d['k_int'].dtype == torch.int8 else 'int16':<8}{row(d['k_int'], 'int')}",
             f"v        {'int8' if d['v_int'].dtype == torch.int8 else 'int16':<8}{row(d['v_int'], 'int')}",
             f"QK^T     float32 {row(d['qk_fp32'], 'float')}",
             f"logits   int16   {row(d['logits_int16'], 'int')}",
             f"exp      int64   {row(e, 'int') if e is not None else 'n/a'}   (2^-16 grid)",
             f"probs    int32   {row(d['probs_int'], 'int')}   (out of 65535)",
             f"P.V      float32 {row(d['pv_fp32'], 'float')}",
             f"output   float32 {row(d['out_fp32'], 'float')}"]
    return "\n".join(lines) + "\n"


# ------------------------------------------------------------------------------ hook


class AttentionHook:
    """Wraps ``int_attention.integer_attention``; observes, never alters, each call."""

    def __init__(self, dump_per_group: int = 0):
        self.dump_per_group = dump_per_group
        self.dumps: dict[str, dict] = {}
        self.records: list[dict] = []
        self.n_skipped = 0
        self._orig = None
        self._counts: collections.Counter = collections.Counter()

    def install(self) -> None:
        self._orig = ia.integer_attention
        ia.integer_attention = self._wrapped

    def uninstall(self) -> None:
        if self._orig is not None:
            ia.integer_attention = self._orig
            self._orig = None

    def _wrapped(self, query, key, value, attention_mask, scaling, *, q_scale, k_scale, v_scale,
                 logit_scale, bits=16, prob_bits=16, audit_site="attn", out_scale=None):
        from openpi.full_graph_quant.int_sim import int_flash
        from openpi.full_graph_quant.perchannel import attn_patch as pc

        call = dict(q_scale=q_scale, k_scale=k_scale, v_scale=v_scale, logit_scale=logit_scale,
                    bits=bits, prob_bits=prob_bits, audit_site=audit_site, out_scale=out_scale)
        if pc.is_enabled() or int_flash.is_enabled():
            self.n_skipped += 1
            return self._orig(query, key, value, attention_mask, scaling, **call)

        cap = _Capture()
        saved = (ia._quantize_per_head, torch.matmul, ia.int_softmax, ism.exp_q16)
        ia._quantize_per_head = _wrap_quantize(saved[0], cap)
        torch.matmul = _wrap_matmul(saved[1], cap)
        ia.int_softmax = _wrap_softmax(saved[2], cap)
        ism.exp_q16 = _wrap_exp(saved[3], cap)
        try:
            out, probs = self._orig(query, key, value, attention_mask, scaling, **call)
        finally:
            ia._quantize_per_head, torch.matmul, ia.int_softmax, ism.exp_q16 = saved

        # the returned output is cast to query.dtype; audit the pre-cast value
        pv = cap.matmul[1][2] if len(cap.matmul) == 2 else None
        pre_cast = (pv * v_scale.to(pv.device).float().view(1, -1, 1, 1)).transpose(1, 2) if pv is not None else out
        rec = _analyse(cap, query=query, key=key, attention_mask=attention_mask, scaling=scaling,
                       q_scale=q_scale, k_scale=k_scale, v_scale=v_scale, logit_scale=logit_scale,
                       bits=bits, prob_bits=prob_bits, out=pre_cast)
        group = _group(audit_site, query, key)
        if self._counts[group] < self.dump_per_group and "capture_error" not in rec:
            self.dumps[_label(group, self._counts[group])] = _dump_tensors(
                cap, attention_mask=attention_mask, key=key, scaling=scaling, q_scale=q_scale,
                k_scale=k_scale, logit_scale=logit_scale, v_scale=v_scale, prob_bits=prob_bits,
                pre_cast=pre_cast)
        self._counts[group] += 1
        rec = {"call": len(self.records), "label": _label(group, self._counts[group] - 1),
               "site": audit_site, "group": group,
               "group_call": self._counts[group] - 1, "bits": bits, "prob_bits": prob_bits,
               "query_dtype": str(query.dtype).replace("torch.", ""),
               "returned_dtype": str(out.dtype).replace("torch.", ""), **rec}
        self.records.append(rec)
        return out, probs


CAMERAS = ("base_0_rgb", "left_wrist_0_rgb", "right_wrist_0_rgb")  # models/model.py IMAGE_KEYS order
N_SIGLIP_LAYERS, N_GEMMA_LAYERS = 27, 18


def _label(group: str, group_call: int) -> str:
    """Human-readable position of a call. Order verified from calls.jsonl: SigLIP runs each camera
    through all 27 layers in IMAGE_KEYS order, then the 18 VLM-prefix layers, then the expert
    runs all 18 layers once per denoising step."""
    if group == "siglip":
        cam = CAMERAS[group_call // N_SIGLIP_LAYERS] if group_call // N_SIGLIP_LAYERS < 3 else "?"
        return f"SigLIP vision encoder | camera {cam} | layer {group_call % N_SIGLIP_LAYERS}"
    if group == "gemma:vlm_prefix":
        return f"Gemma VLM (images + prompt prefix) | layer {group_call}"
    if group == "gemma:expert_suffix":
        return (f"Action expert (denoising) | step {group_call // N_GEMMA_LAYERS} "
                f"| layer {group_call % N_GEMMA_LAYERS}")
    return group


def _group(site: str, query, key) -> str:
    if site == "gemma_dual_stream_attn":
        return "gemma:vlm_prefix" if query.shape[2] == key.shape[2] else "gemma:expert_suffix"
    return "siglip" if "vision" in site or "siglip" in site else site


# ------------------------------------------------------------------------------ report

# (label, getter, severity, bad-if, how to read the worst value)
_CHECKS = [
    ("q/k/v non-integer dtype", lambda r: [not r[k]["is_int_dtype"] for k in ("q_int", "k_int", "v_int")], "FAIL", any, None),
    ("q/k/v overflow past qmax", lambda r: [r[k]["overflow"] for k in ("q_int", "k_int", "v_int")], "FAIL", any, None),
    ("q/k/v values clipped by clamp", lambda r: max(r[k]["clipped_frac"] for k in ("q_int", "k_int", "v_int")), "WARN", lambda v: v > 0, "max frac"),
    ("QK^T inputs not integer-valued", lambda r: not r["qk"]["inputs_integer_valued"], "FAIL", bool, None),
    ("QK^T fp32 result != exact", lambda r: r["qk"]["n_inexact"], "FAIL", lambda v: v > 0, "max count"),
    ("QK^T max rel err", lambda r: r["qk"]["max_rel_err"], "INFO", lambda v: v > 0, "max"),
    ("QK^T exact sum > 2^24", lambda r: r["qk"]["exceeds_fp32_exact_range"], "WARN", bool, None),
    ("QK^T exact sum > int32 (needs wide acc)", lambda r: r["qk"]["exceeds_int32"], "WARN", bool, None),
    ("logits non-integer dtype", lambda r: not r["logits"]["is_int_dtype"], "FAIL", bool, None),
    ("logits != exact rescale (>1 LSB)", lambda r: r["logits"]["n_mismatch_gt_1lsb"], "FAIL", lambda v: v > 0, "max count"),
    ("logits != exact rescale (1 LSB)", lambda r: r["logits"]["n_mismatch_vs_exact"], "WARN", lambda v: v > 0, "max count"),
    ("logits clipped by clamp", lambda r: r["logits"]["clipped_frac"], "WARN", lambda v: v > 0, "max frac"),
    ("blocked logit not floor", lambda r: not r["mask"].get("blocked_logits_all_floor", True), "FAIL", bool, None),
    ("blocked prob not exactly 0", lambda r: not r["mask"].get("blocked_probs_all_zero", True), "FAIL", bool, None),
    ("exp unit non-integer dtype", lambda r: r.get("exp", {}).get("non_int_dtypes", 0), "FAIL", lambda v: v > 0, "max count"),
    ("exp unit output above 2^16-1", lambda r: not r.get("exp", {}).get("out_within_2^16", True), "FAIL", bool, None),
    ("exp unit is a float port model", lambda r: r.get("exp", {}).get("port_model_in_float", False), "INFO", bool, None),
    ("exp unit max rel err vs exact exp", lambda r: r.get("exp", {}).get("max_rel_err_vs_true_exp", 0.0), "INFO", lambda v: v > 0, "max"),
    ("probs non-integer dtype", lambda r: not r["probs"]["is_int_dtype"], "FAIL", bool, None),
    ("probs row sum beyond qmax +- S_k/2", lambda r: r["probs"]["row_sum_beyond_rounding_bound"], "FAIL", bool, None),
    ("probs row sum max |excess| over qmax (codes)", lambda r: r["probs"]["row_sum_max_abs_excess"], "INFO", lambda v: v > 0, "max"),
    ("probs max err vs float softmax (LSB)", lambda r: r["probs"]["max_abs_err_in_lsb"], "INFO", lambda v: v > 0, "max"),
    ("P.V runs on float probabilities", lambda r: not r["pv"]["prob_input_integer_valued"], "WARN", bool, None),
    ("P.V fp32 result max rel err", lambda r: r["pv"]["max_rel_err"], "INFO", lambda v: v > 0, "max"),
    ("P.V int accumulator > int32", lambda r: r["pv"]["int_acc_exceeds_int32"], "WARN", bool, None),
    ("output is float", lambda r: r["output"]["is_float_boundary"], "WARN", bool, None),
    ("output max rel err vs exact", lambda r: r["output"]["max_rel_err"], "INFO", lambda v: v > 0, "max"),
]


def summarize(records: list[dict], n_skipped: int, env: dict) -> tuple[dict, str]:
    ok = [r for r in records if "capture_error" not in r]
    checks = []
    for label, get, sev, bad_if, how in _CHECKS:
        vals, n_bad, per_group = [], 0, collections.Counter()
        for r in ok:
            v = get(r)
            b = bad_if(v)
            if isinstance(v, list):
                v = any(v)
            vals.append(v)
            if b:
                n_bad += 1
                per_group[r["group"]] += 1
        worst = max(vals) if vals and how else None
        checks.append({"check": label, "severity": sev if n_bad else "OK", "calls_affected": n_bad,
                       "of": len(ok), "worst": worst, "by_group": dict(per_group)})
    groups = collections.Counter(r["group"] for r in ok)
    summary = {"env": env, "n_calls": len(records), "n_capture_errors": len(records) - len(ok),
               "n_skipped_other_kernel": n_skipped, "calls_by_group": dict(groups), "checks": checks}

    lines = ["attention audit", "=" * 72]
    lines += [f"{k}: {v}" for k, v in env.items()]
    lines.append(f"calls audited: {len(ok)}  capture errors: {len(records) - len(ok)}  "
                 f"skipped (flash/per-channel kernel): {n_skipped}")
    lines.append("calls by group: " + ", ".join(f"{g}={n}" for g, n in sorted(groups.items())))
    lines.append("-" * 72)
    for c in checks:
        worst = "" if c["worst"] is None else f"  worst={c['worst']:.4g}"
        lines.append(f"[{c['severity']:4}] {c['check']:<40} {c['calls_affected']:>5}/{c['of']}{worst}")
        if c["by_group"]:
            lines.append("         " + ", ".join(f"{g}: {n}" for g, n in sorted(c["by_group"].items())))
    return summary, "\n".join(lines)


def _env() -> dict:
    env = {"torch": torch.__version__,
           "float32_matmul_precision": torch.get_float32_matmul_precision()}
    if torch.cuda.is_available():
        env["gpu"] = torch.cuda.get_device_name(0)
        env["cuda_matmul_allow_tf32"] = torch.backends.cuda.matmul.allow_tf32
    return env


def write_outputs(hook: AttentionHook, out_dir: pathlib.Path, env: dict) -> str:
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "calls.jsonl").open("w") as f:
        for r in hook.records:
            f.write(json.dumps(r) + "\n")
    summary, text = summarize(hook.records, hook.n_skipped, env)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    (out_dir / "summary.txt").write_text(text + "\n")
    if hook.dumps:
        torch.save(hook.dumps, out_dir / "tensors.pt")
        head = "\n".join(f"{k}: {v}" for k, v in env.items())
        body = "\n".join(_format_dump(k, d) for k, d in hook.dumps.items())
        (out_dir / "tensors.txt").write_text(body)
    return text


# ------------------------------------------------------------------------------ drivers


def _selftest_calls(device: str) -> None:
    """Synthetic attention calls shaped like the real sites; exercises every check."""
    torch.manual_seed(0)
    cases = [("siglip_attn_synthetic", 1, 16, 256, 72, False),
             ("gemma_dual_stream_attn", 1, 8, 256, 256, True)]
    for site, B, H, S, D, masked in cases:
        q, k, v = (torch.randn(B, H, S, D, device=device) for _ in range(3))
        scaling = D ** -0.5
        amax = lambda t: t.abs().amax(dim=(0, 2, 3)).clamp_min(1e-8)  # noqa: E731
        scores = torch.matmul(q, k.transpose(-1, -2)) * scaling
        mask = None
        if masked:
            causal = torch.ones(S, S, device=device, dtype=torch.bool).tril()
            mask = torch.where(causal, 0.0, torch.finfo(torch.float32).min).view(1, 1, S, S)
            scores = scores.masked_fill(~causal, 0.0)
        ia.integer_attention(q, k, v, mask, scaling,
                             q_scale=amax(q) / 32767, k_scale=amax(k) / 32767, v_scale=amax(v) / 32767,
                             logit_scale=amax(scores) / 32767, bits=16,
                             audit_site=site)


def _model_obs(args, device: str):
    import model_check  # scripts/model_check.py: same builders as the serve scripts

    if args.obs == "golden":
        return model_check.golden_obs()
    from openpi.full_graph_quant.int_sim.calib import load_calib

    return load_calib(args.calib_index + 1)[args.calib_index]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", choices=MODELS, help="strict = int16 model; hybrid_v2 = shipped hybrid; "
                    "hybrid = the older M7 hybrid")
    ap.add_argument("--load", type=pathlib.Path, help="audit an exported payload (serve script --export) "
                    "instead of rebuilding")
    ap.add_argument("--selftest", action="store_true", help="run synthetic calls instead of a model")
    ap.add_argument("--obs", choices=["golden", "calib"], default="golden",
                    help="golden = model_check's fixed synthetic observation; calib = a calibration sample "
                         "(note: activation scales were fitted on these, so saturation reads optimistic)")
    ap.add_argument("--calib-index", type=int, default=0)
    ap.add_argument("--num-steps", type=int, default=8)
    ap.add_argument("--out-dir", type=pathlib.Path)
    ap.add_argument("--dump", type=int, default=1, metavar="N",
                    help="save the actual tensors of the first N calls per group to tensors.pt and print "
                         "them to tensors.txt (0 = off)")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    if sum(bool(x) for x in (args.model, args.load, args.selftest)) != 1:
        ap.error("pass exactly one of --model, --load, --selftest")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    name = "selftest" if args.selftest else args.model or f"payload_{args.load.stem}"
    out_dir = args.out_dir or REPO_ROOT / "outputs" / "attention_audit" / name
    hook = AttentionHook(dump_per_group=args.dump)

    if args.selftest:
        hook.install()
        try:
            with torch.no_grad():
                _selftest_calls(args.device)
        finally:
            hook.uninstall()
    else:
        sys.path.insert(0, str(REPO_ROOT / "scripts"))
        import model_check
        from openpi.full_graph_quant.int_sim.calib import obs_to

        t0 = time.time()
        if args.load:
            from openpi.full_graph_quant.int_sim.export import load_int_graph

            model, meta = load_int_graph(args.load, device=args.device)  # frozen scales from the file
            LOG.info("loaded %s in %.0fs (variant=%s)", args.load, time.time() - t0, meta.get("variant"))
        else:
            _policy, model, extra = model_check.build(args.model, args.device)  # scales frozen here
            LOG.info("built %s in %.0fs %s", args.model, time.time() - t0, extra)
        obs = obs_to(_model_obs(args, args.device), args.device)
        noise = torch.zeros(1, model.config.action_horizon, model.config.action_dim, device=args.device)
        hook.install()  # after the build, so only frozen-scale inference is recorded
        try:
            with torch.no_grad():
                model.sample_actions(args.device, obs, noise=noise, num_steps=args.num_steps)
        finally:
            hook.uninstall()

    env = {"model": name, "source": "synthetic" if args.selftest else str(args.load or "rebuilt from teacher+calib"),
           "obs": "synthetic" if args.selftest else args.obs, **_env()}
    text = write_outputs(hook, out_dir, env)
    print(text)
    extra = ", tensors.pt, tensors.txt" if hook.dumps else ""
    print(f"\nwrote {out_dir}/calls.jsonl, summary.json, summary.txt{extra}")


if __name__ == "__main__":
    main()
