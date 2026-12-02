"""The Phase-2 INT8/INT16 bit-width assignment, as data.

One row per module group. ``bits`` is the deployed width for EVERY op in the group (one
width per module — no channel-level mixing). ``source`` is either a measured file in this
repo or a published finding; ``justification`` says which.

The assignment is expressed to ``int_sim.graph_builder`` as a ``precision_map``
(``dict[exact named_modules() name -> "w8a8" | "w16a16"]``) with
``default_precision="w16a16"``, so anything not listed as INT8 is INT16 by construction —
including every op ``graph_builder`` can only patch globally (RoPE, the integer residual
stream, the dual-stream Gemma attention core, integer softmax). That is a happy accident of
the mission's rule: all of those are on the INT16 list anyway.

Reading of the mission's two lists, which overlap. "INT16: all projections (q/k/v/o, MLP
gate/up/down), attention internals, LayerNorm + RMSNorm/adaRMS, and the ENTIRE action
expert" and "INT8: most of the ViT (SigLIP), the majority of the VLM" cannot both be taken
literally and globally — if every projection everywhere were INT16 then nothing in the ViT
or VLM could be INT8. They are therefore applied hierarchically, which is also what the
measured evidence supports:

* the **action expert** is INT16 in its entirety (the mission's explicit, most emphatic
  instruction, and deliberately more conservative than the old M7 hybrid which had all
  expert linears at W8A8 and scored 13.9%);
* **norms** (RMSNorm/adaRMS/LayerNorm) are INT16 everywhere;
* **attention internals** (Q/K/V/logits/probs of the dual-stream Gemma core, RoPE, the
  residual stream) are INT16 everywhere;
* within the **ViT and the VLM language tower**, the projections are INT8 — except the VLM
  language layers this repo measured as the single hard blocker at INT8.
"""

from __future__ import annotations

import dataclasses

P = "paligemma_with_expert"
LM = f"{P}.paligemma.model.language_model"
EXPERT = f"{P}.gemma_expert"


@dataclasses.dataclass(frozen=True)
class Row:
    """One width decision: which modules, what bit width, and the evidence for it."""
    module: str  # display name: a named_modules() path or a description of the group
    bits: int  # 8 or 16 — one width for every op in the group
    justification: str
    source: str
    prefixes: tuple[str, ...] = ()  # exact name prefixes, for INT8 rows only


# INT8 spans, and why each is affordable. ---------------------------------------------- #
INT8_ROWS: tuple[Row, ...] = (
    Row(
        module=f"{P}.paligemma.model.vision_tower",
        bits=8,
        justification=(
            "REPO MEASUREMENT: solo-span W8A8 on the whole SigLIP tower (277 modules) costs "
            "only corr 0.9992 -> 0.99603 (delta -0.00321), the 4th most robust of 8 spans. "
            "Cumulatively it still held at 0.99152. The ViT sees a fixed 224x224 image "
            "distribution and its activations have no timestep-dependent modulation, so a "
            "static per-tensor grid fits it well."
        ),
        source="outputs/pi05_libero_w16_mixed/sensitivity.json (vision_tower), descent_log.json step 5",
    ),
    Row(
        module=f"{P}.paligemma.model.multi_modal_projector",
        bits=8,
        justification=(
            "REPO MEASUREMENT: the most robust span of all — solo W8A8 corr 0.99925, i.e. "
            "+5.5e-06 vs the W16A16 baseline (inside noise). Accepted first by the greedy "
            "descent with no measurable loss."
        ),
        source="outputs/pi05_libero_w16_mixed/sensitivity.json (projector), descent_log.json step 1",
    ),
    Row(
        module=f"{LM}.embed_tokens",
        bits=8,
        justification=(
            "REPO MEASUREMENT: solo W8A8 corr 0.99473 (delta -0.00452). A lookup table has no "
            "accumulation, so its only error is the table's own rounding; it was accepted by "
            "the descent at cumulative corr 0.98536. NOTE the sqrt(embedding_dim) Gemma scale "
            "must be folded into the table scale exactly once — applying it twice is a bug "
            "already fixed in int8 (int8/swap.py::_int8_embed_prefix)."
        ),
        source="outputs/pi05_libero_w16_mixed/sensitivity.json (vlm_embed), descent_log.json step 6",
    ),
    Row(
            module=f"{LM}.layers.3 … .17  (15 of the 18 VLM language layers)",
            prefixes=tuple(f"{LM}.layers.{i}" for i in range(3, 18)),
            bits=8,
            justification=(
                "REPO MEASUREMENT: VLM language layers 3-17 are affordable at INT8. Solo-span "
                "W8A8: layers 12-17 corr 0.99854 (delta -0.00070), layers 6-11 corr 0.95342. "
                "Cumulatively the greedy descent ACCEPTED 12-17 (0.99844), 6-11 (0.97674) and "
                "the 3,4,5 half-span (0.97405), all above its 0.97 gate. Published support for "
                "int8 being viable in the *middle* of a language tower while the first blocks "
                "are not: LLM.int8() shows outlier features concentrate in specific layers/"
                "projections rather than uniformly."
            ),
            source=(
                "outputs/pi05_libero_w16_mixed/sensitivity.json + descent_log.json steps 2,7,10 "
                "(vlm_layers_00_05__b accepted at 0.97405); Dettmers et al., LLM.int8()"
            ),
    ),
)


# INT16 spans, and why each must stay INT16. ------------------------------------------- #
INT16_ROWS: tuple[Row, ...] = (
    Row(
        module=f"{EXPERT}  (ENTIRE action expert: all 18 layers, q/k/v/o, gate/up/down, adaRMS)",
        bits=16,
        justification=(
            "USER DIRECTIVE, and supported by this repo's audit: the expert is simultaneously "
            "the most sensitivity-critical component at inference time and the only one with "
            "ZERO outlier handling in every prior pipeline (no rotation, no smoothing, no "
            "clipping). It is also where int8 was measured to collapse outright: in int8 "
            "all 18 expert attention sites emitted identically-zero output at every Euler step. "
            "Deliberately MORE conservative than the old M7 hybrid, which had every expert "
            "linear at W8A8 and scored 13.9% on LIBERO-90. Honest caveat: the solo-span "
            "measurement says expert INT8 is CHEAP in isolation (corr 0.99798 / 0.99843). "
            "RECONCILIATION (the most subtle point in this table): that measurement was taken with "
            "the residual stream and the norms AROUND the expert still at INT16, and a 16-bit "
            "carrier has the headroom to absorb the expert's activation outliers; in a fully-int8 "
            "graph the carrier is itself 8-bit, the outliers have nowhere to go, and the same "
            "component becomes the binding constraint. A per-module sensitivity number is "
            "therefore only valid at the precision of everything around it, which is why this is "
            "an allocation problem and not a ranking problem. WITHDRAWN CORROBORATION, recorded "
            "so no reader cites it: an earlier version of this row claimed Phase 1 measured "
            "exactly that, because SmoothQuant on the expert was the only technique that moved an "
            "all-int8 graph (+0.143 corr at n=8). Re-measuring BOTH arms at n=24 gives a paired "
            "difference of -0.0022 (paired 2*SE = 0.121), i.e. no effect; the n=8 control was an "
            "unlucky nested subsample. Phase 1 therefore provides NO evidence for or against "
            "protecting the expert. This row is chosen on the directive + the int8 collapse "
            "evidence + the carrier-width argument, NOT on the solo-span number and NOT on any "
            "Phase-1 ablation result."
        ),
        source=(
            "user directive 2026-08-03; outputs/int8_tensorcore_mission/"
            "attention_quantization_proof.md (expert attention all-zero at int8); "
            "TECHNIQUE_AUDIT.md (no outlier handling on the expert anywhere); "
            "sensitivity.json expert_layers_* (the contrary evidence, stated)"
        ),
    ),
    Row(
        module=f"{LM}.layers.0, .1, .2",
        bits=16,
        justification=(
            "REPO MEASUREMENT — the one hard blocker on disk. Cumulative INT8 on VLM layers "
            "0-5 drops corr to 0.9106, and the 0,1,2 half-span alone to 0.9118; both were "
            "REJECTED by the 0.97 gate, while the 3,4,5 half-span passed at 0.97405. Solo, "
            "layers 0-5 are the single most sensitive span of the eight (0.95122). Published "
            "support: LLM.int8() attributes exactly this to emergent outlier features in early "
            "blocks."
        ),
        source=(
            "outputs/pi05_libero_w16_mixed/descent_log.json steps 8-10 "
            "(vlm_layers_00_05 and __a rejected, __b accepted); sensitivity.json; "
            "Dettmers et al., LLM.int8()"
        ),
    ),
    Row(
        module="all GemmaRMSNorm / adaRMS / nn.LayerNorm (74 RMS + 55 LayerNorm)",
        bits=16,
        justification=(
            "REPO MEASUREMENT + PUBLISHED. Measured: int8 norms starve the integer "
            "sum-of-squares that the integer sqrt consumes; the all-int8-including-norms "
            "int-sim configuration measured corr 0.2065 with 2/8 samples sign-flipped, and "
            "int8 (int8 norms everywhere) measured -0.021/-0.042. Every W16A16 result on "
            "disk keeps norms integer but at 16 bits, and the greedy descent EXCLUDES norms "
            "from its W8A8 map by construction. Published: I-BERT needed quantization-aware "
            "finetuning to bring integer norms/softmax to FP parity — PTQ-only int8 norms are "
            "the documented failure mode. Norms are also bandwidth-cheap, so 16 bits costs "
            "little."
        ),
        source=(
            "outputs/int8_tensorcore_mission/TECHNIQUE_AUDIT.md; "
            "attention_quantization_proof.md; descent/harness.py::build_w8a8_precision_map "
            "(skips norms); Kim et al., I-BERT"
        ),
    ),
    Row(
        module="dual-stream Gemma attention core (Q/K/V, logits, probs) — VLM prefix + expert",
        bits=16,
        justification=(
            "REPO MEASUREMENT. The expert attends over S=978 keys. On the uint8 probability "
            "grid the smallest representable probability is 1/255, so a near-uniform row over "
            ">255 keys rounds every entry to ZERO — measured: all 18 expert attention sites "
            "emitted identically-zero output. int8's fix was to move probs to int32 codes "
            "on a 1/65536 grid; int_sim's int16 path avoids the cliff entirely. Also PUBLISHED: "
            "Omega-QVLA (arXiv 2605.28803) keeps norms and softmax in high precision while "
            "pushing the GEMMs to W4A4. Mechanically this is also not addressable per module in "
            "int_sim: patch_dual_stream_integer_attention is a global patch that follows "
            "default_precision, so it is INT16 as soon as default_precision is w16a16."
        ),
        source=(
            "outputs/int8_tensorcore_mission/attention_quantization_proof.md; "
            "int8/int8_softmax.py (PROB_QMAX = 2**16 and why); "
            "int_sim/graph_builder.py:820-827 -> int_sim/int_attention.py:279 "
            "(patch_dual_stream_integer_attention is a GLOBAL patch taking "
            "bits=_bits_for(default_precision), so it is INT16 whenever default_precision is "
            "w16a16 - verified in source); Omega-QVLA arXiv 2605.28803"
        ),
    ),
    Row(
        module="integer RoPE (all sites)",
        bits=16,
        justification=(
            "REPO MEASUREMENT. cos/sin live in (-1, 1); on an int8 1/127 grid a probe-dtype bug "
            "truncated 100% of the expert's trig values and 99.88%+ of the VLM prefix's to zero, "
            "destroying positional encoding. int_sim's integer RoPE uses int16 LUT semantics, "
            "which has ~256x the trig resolution and no such cliff. (int8 fixed the dtype "
            "bug separately with Fp32RotaryProbe; the resolution argument stands independently.) "
            "Not per-module addressable in int_sim: patch_integer_rope is global."
        ),
        source=(
            "outputs/int8_tensorcore_mission/attention_quantization_proof.md (trig-zero "
            "measurement); int8/int8_rope.py::Fp32RotaryProbe; "
            "int_sim/int_rope.py:145 patch_integer_rope (global patch - verified in source)"
        ),
    ),
    Row(
        module="residual stream (all gated residual adds) + integer flow Euler",
        bits=16,
        justification=(
            "REPO MEASUREMENT. The all-int8 int-sim study needed an INT16 residual stream (plus "
            "rotation) even to reach corr 0.2065; the residual is the accumulation path of the "
            "whole network, so its quantization error compounds over 18 layers x 8 Euler steps. "
            "Every W16A16 result on disk uses residual_stream_dtype='int16'. The Q16.16 Euler "
            "is 16-bit by construction and needs a power-of-two num_steps (8)."
        ),
        source=(
            "MISSION.md measured baselines (int-sim all-int8 + int16 residual + rotation = "
            "0.2065); int_sim/int_residual.py; int_sim/int_euler.py"
        ),
    ),
)

ALL_ROWS: tuple[Row, ...] = (*INT8_ROWS, *INT16_ROWS)


def int8_prefixes() -> list[str]:
    """Module-name prefixes to mark ``w8a8``; everything else stays ``w16a16``."""
    out: list[str] = []
    for r in INT8_ROWS:
        out.extend(r.prefixes or (r.module,))
    return out


def build_precision_map(model) -> dict[str, str]:
    """Expand the INT8 prefixes to exact ``named_modules()`` names.

    Reuses ``descent.harness.build_w8a8_precision_map`` so the expansion (including its
    "norms are never put in the map" rule, which is exactly this assignment's norm row) is
    the same code path that produced the measured M7 numbers.
    """
    from openpi.full_graph_quant.descent.harness import build_w8a8_precision_map  # noqa: PLC0415

    return build_w8a8_precision_map(model, int8_prefixes())


def markdown_table() -> str:
    """Render the assignment as the human-readable table shipped alongside the model."""
    lines = [
        "| module path | bit-width | justification | source |",
        "| --- | --- | --- | --- |",
    ]
    for r in ALL_ROWS:
        j = r.justification.replace("\n", " ")
        s = r.source.replace("\n", " ")
        lines.append(f"| `{r.module}` | INT{r.bits} | {j} | {s} |")
    return "\n".join(lines)
