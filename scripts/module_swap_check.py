"""Check that the int_sim graph really has every float compute module swapped out.

Builds the strict-int16 or hybrid model (or loads an exported payload), then inspects the
live model three ways:

1. MODULE TREE -- every module in ``model.named_modules()``, classified by
   ``int_sim.audit.static_graph_audit`` (integer / violation / container / review). A raw
   ``nn.Linear``, ``Conv2d``, ``Embedding``, ``LayerNorm``, ``GemmaRMSNorm``, ``SiglipAttention``,
   ``GemmaMLP`` or ``SiglipMLP`` left anywhere is a violation.
2. CONTENTS, not just names -- ``audit.py`` accepts any class whose name starts with
   ``BridgedInt``/``Int``. This also opens each swapped module and checks what it stores:
   integer weight dtype, and that its bit width matches the one the build assigned
   (hybrid: INT8 map from hybrid_v2.assignment; strict: all 16).
3. FUNCTION PATCHES -- Gemma attention, RoPE, the residual adds, the embed boundaries and the
   Euler loop are replaced by patching functions, not modules, so they never appear in the
   tree. ``audit.py`` checks a flag for each; this checks the actual function object now
   installed, and that Gemma's config is on the "eager" path the attention patch needs
   (read after one inference, because sample_actions sets it at run time).

Outputs (default ``outputs/module_swap_check/<name>/``):
    report.txt    PASS/FAIL per check, counts per module type, every problem found
    modules.tsv   one row per module: path, type, verdict, bits, expected bits, weight dtype

    python scripts/module_swap_check.py --model strict
    python scripts/module_swap_check.py --model hybrid_v2
    python scripts/module_swap_check.py --load model.pt
"""

from __future__ import annotations

import argparse
import collections
import pathlib
import sys
import time

import torch

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

INT_DTYPES = {torch.int8, torch.int16, torch.int32, torch.int64}


def _expected_bits(model, name_by_model: str) -> dict[str, int]:
    """Bit width the build assigned to each module name (default 16)."""
    if name_by_model != "hybrid_v2":
        return {}
    from openpi.full_graph_quant.hybrid_v2 import assignment

    # build_precision_map skips norms by type name (GemmaRMSNorm / nn.LayerNorm). This runs on
    # the SWAPPED model, where they are BridgedIntRMSNorm / BridgedIntLayerNorm, so apply the
    # same "norms stay INT16" rule to the swapped types or every norm is wrongly expected at 8.
    norm_types = ("BridgedIntRMSNorm", "BridgedIntLayerNorm")
    types = {n: type(m).__name__ for n, m in model.named_modules()}
    return {n: 8 for n, p in assignment.build_precision_map(model).items()
            if p == "w8a8" and types.get(n) not in norm_types}


def check_modules(model, expected: dict[str, int]) -> tuple[list[dict], list[str]]:
    """Classify every module and open up the swapped ones."""
    from openpi.full_graph_quant.int_sim import audit

    static = audit.static_graph_audit(model)
    patches = static["patches"]
    rows, problems = [], []
    for name, mod in model.named_modules():
        if not name:
            continue
        tname = type(mod).__name__
        verdict = audit._classify_module(name, mod, patches)  # noqa: SLF001
        bits = getattr(mod, "bits", None)
        want = expected.get(name, 16) if tname.startswith(("BridgedInt", "Int")) else None
        wq = getattr(mod, "weight_q", None)
        if wq is None and hasattr(mod, "core"):
            wq = getattr(mod.core, "weight_q", None)
        wdtype = str(wq.dtype).replace("torch.", "") if torch.is_tensor(wq) else ""
        if verdict == "violation":
            problems.append(f"FLOAT MODULE LEFT: {name} ({tname})")
        if tname.startswith(("BridgedInt", "Int")):
            if torch.is_tensor(wq) and wq.dtype not in INT_DTYPES:
                problems.append(f"NON-INTEGER WEIGHTS: {name} ({tname}) weight_q is {wq.dtype}")
            if bits is not None and want is not None and bits != want:
                problems.append(f"WRONG WIDTH: {name} ({tname}) is {bits}-bit, build assigned {want}")
            if torch.is_tensor(wq) and want is not None:
                wbits = 8 if wq.dtype == torch.int8 else 16 if wq.dtype == torch.int16 else None
                if wbits is not None and wbits != want:
                    problems.append(f"WRONG WEIGHT WIDTH: {name} ({tname}) weights are int{wbits}, build assigned {want}")
        rows.append({"name": name, "type": tname, "verdict": verdict,
                     "bits": "" if bits is None else bits, "expected_bits": "" if want is None else want,
                     "weight_dtype": wdtype})
    for r in static["review"]:
        problems.append(f"UNRECOGNISED MODULE WITH PARAMS/BUFFERS (review): {r}")
    return rows, problems


def check_patches(model) -> list[tuple[str, bool, str]]:
    """What is actually installed in each patched slot, by function identity."""
    import transformers.models.gemma.modeling_gemma as hf_gemma
    import transformers.models.siglip.modeling_siglip as hf_siglip

    import openpi.models_pytorch.gemma_pytorch as gp
    from openpi.models_pytorch.pi0_pytorch import PI0Pytorch
    from openpi.full_graph_quant.int_sim import int_attention, int_boundary, int_euler, int_residual, int_rope

    def from_int_residual(fn) -> bool:
        return getattr(fn, "__module__", "") == int_residual.__name__

    pwe = model.paligemma_with_expert
    vlm_impl = pwe.paligemma.language_model.config._attn_implementation  # noqa: SLF001
    exp_impl = pwe.gemma_expert.model.config._attn_implementation  # noqa: SLF001
    sa = getattr(model.sample_actions, "__func__", None)
    return [
        ("Gemma attention -> integer_eager_attention_forward",
         hf_gemma.eager_attention_forward is int_attention.integer_eager_attention_forward,
         f"installed: {getattr(hf_gemma.eager_attention_forward, '__qualname__', '?')}"),
        ("gemma_pytorch sees the same patched attention",
         gp.modeling_gemma.eager_attention_forward is int_attention.integer_eager_attention_forward, ""),
        ("VLM config uses eager attention (else the patch is bypassed)", vlm_impl == "eager", f"{vlm_impl!r}"),
        ("expert config uses eager attention", exp_impl == "eager", f"{exp_impl!r}"),
        ("RoPE -> integer_apply_rotary_pos_emb",
         hf_gemma.apply_rotary_pos_emb is int_rope.integer_apply_rotary_pos_emb,
         f"installed: {getattr(hf_gemma.apply_rotary_pos_emb, '__qualname__', '?')}"),
        ("Gemma gated residual -> integer", hf_gemma._gated_residual is int_residual._patched_gated_residual, ""),  # noqa: SLF001
        ("PaliGemmaWithExpert.forward wrapped (residual site keys)", from_int_residual(gp.PaliGemmaWithExpertModel.forward), ""),
        ("SigLIP encoder layer residual -> integer", from_int_residual(hf_siglip.SiglipEncoderLayer.forward), ""),
        ("SigLIP embeddings residual -> integer", from_int_residual(hf_siglip.SiglipVisionEmbeddings.forward), ""),
        ("embed_prefix -> sqrt(dim) folded", PI0Pytorch.embed_prefix is int_boundary._patched_embed_prefix, ""),  # noqa: SLF001
        ("embed_suffix -> adaRMS int16 table", PI0Pytorch.embed_suffix is int_boundary._patched_embed_suffix, ""),  # noqa: SLF001
        ("sample_actions -> integer Euler", sa is int_euler.int_sample_actions,
         f"installed: {getattr(sa, '__qualname__', type(model.sample_actions).__name__)}"),
    ]


def remaining_float_params(model) -> collections.Counter:
    """nn.Parameters still in the model, grouped by the type of module that owns them."""
    owners = collections.Counter()
    for mname, mod in model.named_modules():
        for pname, p in mod.named_parameters(recurse=False):
            owners[(type(mod).__name__, pname, str(p.dtype).replace("torch.", ""))] += 1
    return owners


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", choices=("strict", "hybrid", "hybrid_v2"))
    ap.add_argument("--load", type=pathlib.Path, help="check an exported payload instead of rebuilding")
    ap.add_argument("--out-dir", type=pathlib.Path)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    if bool(a.model) == bool(a.load):
        ap.error("pass exactly one of --model / --load")

    import model_check
    from openpi.full_graph_quant.int_sim.calib import obs_to

    name = a.model or f"payload_{a.load.stem}"
    out_dir = a.out_dir or REPO_ROOT / "outputs" / "module_swap_check" / name
    t0 = time.time()
    if a.load:
        from openpi.full_graph_quant.int_sim.export import load_int_graph

        model, _ = load_int_graph(a.load, device=a.device)
    else:
        _, model, _ = model_check.build(a.model, a.device)
    build_s = time.time() - t0

    # one inference so run-time settings (eager attention) are in their serving state
    noise = torch.zeros(1, model.config.action_horizon, model.config.action_dim, device=a.device)
    with torch.no_grad():
        model.sample_actions(a.device, obs_to(model_check.golden_obs(), a.device), noise=noise, num_steps=8)

    expected = _expected_bits(model, a.model or "")
    rows, problems = check_modules(model, expected)
    patches = check_patches(model)
    problems += [f"PATCH NOT INSTALLED: {label} {detail}".rstrip() for label, ok, detail in patches if not ok]
    params = remaining_float_params(model)

    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "modules.tsv").open("w") as f:
        f.write("module\ttype\tverdict\tbits\texpected_bits\tweight_dtype\n")
        for r in rows:
            f.write("\t".join(str(r[k]) for k in ("name", "type", "verdict", "bits", "expected_bits", "weight_dtype")) + "\n")

    by_type = collections.Counter((r["type"], r["verdict"]) for r in rows)
    swapped = collections.Counter((r["type"], r["bits"], r["weight_dtype"]) for r in rows
                                  if r["type"].startswith(("BridgedInt", "Int")))
    L = [f"module swap check: {name}   (built in {build_s:.0f}s)", "=" * 78,
         f"RESULT: {'PASS' if not problems else f'FAIL ({len(problems)} problems)'}", "",
         "1. module tree -- every module, by type and verdict",
         *[f"   {n:5d}  {t:<34} {v}" for (t, v), n in sorted(by_type.items(), key=lambda kv: (kv[0][1], -kv[1]))],
         "", "2. swapped modules -- what they actually store",
         f"   {'count':>5}  {'type':<30} {'bits':>4}  weight_q dtype",
         *[f"   {n:5d}  {t:<30} {str(b):>4}  {w or '-'}" for (t, b, w), n in sorted(swapped.items())],
         "", "3. function patches -- what is installed right now",
         *[f"   [{'OK  ' if ok else 'FAIL'}] {label}  {detail}" for label, ok, detail in patches],
         "", "4. float nn.Parameters still in the model (owner type, name, dtype)",
         "   (not a failure by itself: these are kept for calibration / folding; check they are",
         "    unused at inference in the owner's frozen forward)",
         *[f"   {n:5d}  {t:<24} .{p:<8} {d}" for (t, p, d), n in sorted(params.items())],
         "", "problems:", *([f"   {p}" for p in problems] or ["   none"])]
    text = "\n".join(L)
    (out_dir / "report.txt").write_text(text + "\n")
    print(text)
    print(f"\nwrote {out_dir}/report.txt, modules.tsv")
    if problems:
        sys.exit(1)


if __name__ == "__main__":
    main()
