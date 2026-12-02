Blueprint: Strict Integer-Only pi0.5 (LIBERO) for Rivian RAP1 NNE

0. Context & Hard Constraints

Model: OpenPI pi0.5 (PaliGemma VLM trunk + SigLIP vision + action expert with flow-matching Euler integration), LIBERO tasks.

Existing codebase: src/openpi/omni_respin_w8a8/ (+ full_graph_quant/ helpers). Current best: linear-only W8 fake-quant, action corr ≈ 0.98 vs FP teacher. Current "full-int v2": corr ≈ 0.84, and NOT strict integer (float glue: bf16 between layers, 129 FP norms, FP softmax internals, FP Euler).

Hardware constraints (RAP1 NNE, confirmed with platform team):

Only W8A8 or W16A16 compute modes. No sub-8-bit compute (int4/int2 weights get computed at higher width — no benefit).
Mixed precision IS supported at layer granularity: some layers W8A8, others W16A16.
Every tensor between ops must be an integer tensor (int8 or int16). Accumulation in int32 is allowed. No FP fallback anywhere in the deployed graph.
Precision transitions (8↔16) cost a requant op at each boundary → prefer contiguous same-precision spans (whole transformer blocks).
OPEN QUESTIONS for platform team (block Phase 1 config, not Phase 0 code): rounding mode of requant (round-half-up vs round-to-nearest-even), saturation semantics, per-channel requant multiplier support per op type, LUT hardware (table sizes, input widths), int64 accumulator availability, structured-sparsity support.
Strategy (inversion of previous approach): Build a W16A16 everything-integer baseline first (should be near-lossless), then greedily descend insensitive layers to W8A8 until latency/bandwidth targets are met. Every intermediate config is a working model. Do NOT start from int8-everywhere and repair upward.

Primary metric: closed-loop LIBERO success rate. Fast proxy: action correlation vs FP teacher on held-out rollout states. Corr threshold for descent decisions: ≥ 0.97.

1. Phase 0 — Bit-Exact Integer Simulator (full_graph_quant/int_sim/)

The foundation everything else depends on. A PyTorch simulation mode where the graph is bit-exact with device semantics: every inter-op tensor is a real int8/int16 tensor, every rescale is integer multiply-and-shift, zero hidden float ops.

1.1 Core requant primitive

requantize(acc_int32, multiplier_int32, shift) -> int8 | int16
Dyadic rescale: M = (s_in · s_w) / s_out decomposed as M = m · 2^(-n), m in int32.
Configurable rounding mode (match RAP1 once known; default round-to-nearest-even).
Configurable saturation.
Per-channel variant: vector of multipliers/shifts (folds per-channel weight scales — generalizes existing output_dequant_scale).
Bucket-indexed variant: table of multipliers indexed by timestep bucket (10 buckets over flow time, action-expert layers only). Carries over existing timestep-bucket machinery into integer form.
1.2 Integer op set (all torch int32/int64 ops; speed irrelevant, exactness mandatory)

int_linear: int8/int16 GEMM → int32 accum → requant. (Simulate int16×int16→int32 accum carefully; check overflow envelope, may need int64 sim for W16A16 with large K.)
int_conv2d: SigLIP patch conv, same pattern.
int_embedding: int8/int16 table lookup + requant to stream scale.
int_residual_add: requantize both operands to common scale → int32 add → requant to stream precision.
int_rmsnorm / int_layernorm (see Phase 3).
int_softmax (see Phase 4).
int_gelu / GeGLU path (see Phase 5).
int_flow_euler (see Phase 6).
1.3 Graph config

Extend graph_options with per-layer precision assignment:

graph_options = {
    "precision_map": {layer_name: "w16a16" | "w8a8"},   # default w16a16
    "residual_stream_dtype": "int16",                    # int16 baseline
    "rounding_mode": "rne",
    "softmax_impl": "ibert_poly" | "shiftmax" | "lis" | "lut",
    "gelu_impl": "int16_lut" | "ibert_poly" | "pwl",
    "integer_flow_euler": True,
    ...
}
Loader (load.py) rebuilds from this config. Keep the existing int8 fake-quant path intact as regression baseline — new path lives alongside, selected by flag.

1.4 Acceptance criteria

Round-trip test: simulator output for a single linear matches a hand-computed integer reference exactly (not approximately).
Determinism test: identical outputs across runs/devices.
Unit tests per op with known-answer vectors.
2. Phase 1 — Fix the Diagnostic: Rotated-Basis Module Compare

Current module_io_compare_v2.json is confounded: it feeds unrotated teacher activations into ReSpin-rotated VLM/MLP/projector weights, inflating error there (gemma_mlp corr −0.02 / MSE 580 is basis mismatch, not quant noise) while unrotated vision/expert look artificially perfect.

Changes

Build the FP reference as the rotated FP model: ReSpin applied, quantization off. Capture activations at identical graph points.
Re-run the module I/O compare against this reference → write module_io_compare_v3.json.
Keep the existing SigLIP empty-args hook guard (already fixed).
Output per-module: corr, MSE, relative error, activation range stats (needed for Phase 7 ranking).
Acceptance

gemma_mlp / linear_vlm / projector errors drop to plausible quant-noise levels under the old int8 graph (sanity check that the confound is gone).
Compare runs cleanly on both old int8 graph and new int-sim graph.
3. Phase 2 — Integer Norms (129 modules: 74 GemmaRMSNorm + 55 SigLIP LayerNorm)

Previous attempt collapsed quality. Root cause hypothesis: int8 residual stream after ReSpin absorb starved normalization statistics of resolution — not the integer arithmetic itself. At int16 stream this problem should vanish.

3.1 Kernel (I-BERT / I-ViT recipe)

Sum of squares: int64 accumulator (or int32 with pre-shift if RAP1 lacks int64 — check open question).
Integer sqrt: Newton's method, 4 iterations (I-BERT i-sqrt).
Division → single dyadic multiply.
3.2 Affine handling

GemmaRMSNorm post-ReSpin: affine already absorbed into adjacent linears → kernel is pure normalization (simpler).
SigLIP LayerNorms: either extend the ReSpin absorb to them, OR fold gamma into the requant multiplier and beta into the next layer's bias (standard folding). Pick one; do not leave FP affine.
3.3 Residual stream

Baseline: int16 residual stream (confirmed viable by mixed-precision support; verify int16 inter-op tensors with platform team).
If a layer span is descended to W8A8 in Phase 7, its norm-input scale must be re-calibrated; keep per-bucket norm-input scales on the expert side.
Acceptance

W16A16 graph with integer norms: per-module corr vs rotated FP ≥ 0.999 on norm outputs.
No end-to-end corr regression vs FP-norm variant at int16.
4. Phase 3 — Integer Attention (SigLIP FullQuantAttention + dual-stream Gemma attn)

Current dual-stream integer attn: 0.83 local corr with matched QKV — the biggest trusted quality gap. Three fixes:

4.1 Logit precision

QK^T accumulates int32 → requant logits to int16 minimum (never int8) into softmax.
Per-head logit scales, calibrated from rollouts; bucketed on expert-side attention.
4.2 Integer softmax (select via softmax_impl, benchmark all on RAP1 toolchain)

I-BERT polynomial exp: x = q·ln2 + r, 2nd-order poly on r, reconstruct by shift.
I-ViT Shiftmax: pure bitshifts (most NPU-friendly).
FQ-ViT Log-Int-Softmax (LIS): probs as log2-domain 4–8 bit codes → PV becomes shifts; geometric code allocation matches softmax tails better than uniform uint8. Preferred if heads are peaked.
HW LUT: 256-entry exp LUT int16-in/int32-out if RAP1 has LUT hardware.
Prob output: uint8, scale 1/255, zero-point 0 (unless LIS).
4.3 Calibration-order audit

Verify Q/K/V scales for the dual-stream patch were calibrated on the ROTATED graph. A pre-/post-ReSpin ordering bug produces exactly the observed "pieces fine, block at 0.83" signature. Config fix if found — check before writing any new kernel code.
Acceptance

Dual-stream attn local corr ≥ 0.99 at W16A16, ≥ 0.97 at W8A8 (per-head scales, int16 logits).
SigLIP attn maintains ≥ 0.98.
5. Phase 4 — Integer MLP / GeGLU (Gemma gate path = outlier hotspot)

In order of preference:

int16 LUT input for GELU: 65k-entry LUT or piecewise-linear int16 approximation (I-BERT poly in int32). A 256-entry int8-indexed LUT cannot represent GELU curvature + gate dynamic range simultaneously. At W16A16 baseline this is the natural default.
If a descended W8A8 MLP block forces int8 LUT input: give the gate path its own per-channel input requant so outlier channels don't set the shared scale.
Re-enable OmniQuant learnable weight clipping for MLP linears, jointly optimized against the integer forward (v2 ran clip-off frozen smoothing — that discards OmniQuant's actual contribution). Applies mainly to W8A8-descended MLP blocks.
Acceptance

gemma_mlp local corr (rotated basis) ≥ 0.99 at W16A16, ≥ 0.97 at W8A8.
6. Phase 5 — Integer Flow Euler

Re-enable integer_flow_euler with correct state precision:

Action/integration state: int32 fixed-point (Q16.16) — it's an accumulator across steps; int8/int16 state is pointless and harmful. A few dozen elements; no hardware cost argument.
Step count = power of two → dt·v is a shift.
Requant expert velocity output into the fixed-point frame with bucketed multiplier (per timestep bucket).
Convert to final action format only at the end.
Integrator itself becomes error-free; only noise source is per-step velocity quantization (already targeted by bucketed calibration).
Acceptance

Integer Euler vs FP Euler on identical quantized velocity streams: bit-level agreement within 1 LSB of final action format.
Closed-loop LIBERO success unchanged vs FP-Euler variant.
7. Phase 6 — Calibration Upgrades

Activation scales: switch from amax → MSE-optimal or percentile (99.9–99.99%) clipping. Matters most for any int8-descended stream.
Keep: rollout-based calibration (rollout_calib.pt), timestep buckets (10) on expert layers — now as bucket-indexed requant multiplier tables.
ReSpin: keep for VLM stack (helps W8A8-descended spans; at int16 it's belt-and-suspenders). Expert adaRMS still skipped.
All scales calibrated through the bit-exact simulator, post-rotation.
8. Phase 7 — Mixed-Precision Descent (W16A16 → selective W8A8)

8.1 Establish baseline

Full W16A16 integer graph (Phases 0–6). Target: action corr ≥ 0.98, LIBERO success ≈ FP teacher.
If this baseline misses parity, it's an integer-kernel bug, not a precision problem — debug before descending.
8.2 Sensitivity ranking

Per-layer/per-block: flip one span to W8A8, measure end-to-end corr delta + rotated-basis local corr.
Prior from existing data (to be re-verified post-rotation-fix):
Safe early descents: vision linears, expert linears (~0.999), SigLIP attn/MLP (≥0.98), embeddings.
Late/never: gemma_dual_attn, Gemma MLPs, projector.
Caveat: expert feeds the integrator where error compounds — validate expert-at-W8A8 with closed-loop rollouts, not just open-loop corr.
Bandwidth-priority note: W16A16 doubles weight AND activation bandwidth, so big VLM trunk GEMMs are the highest-value descents — and they're mid-pack in sensitivity.
8.3 Greedy descent loop

config = all_w16a16
for span in ranked_spans:            # contiguous blocks, not layer soup
    trial = config.with_w8a8(span)
    recalibrate_scales(trial)        # scales change with precision
    if action_corr(trial) >= 0.97:
        config = trial
    checkpoint: LIBERO closed-loop eval every N accepted descents
    stop when latency/bandwidth target met
Prefer whole transformer blocks per span (minimize 8↔16 requant boundaries).
Log every accepted/rejected descent → outputs/omni_respin_w16_mixed/descent_log.json.
8.4 Deliverable

Final precision_map + full integer checkpoint + descent log + eval report.
9. Phase 8 (Contingency) — Short QAT Distillation

Only if PTQ plateaus below target (no publiors, through the bit-exact simulator.
Distill against FP teacher on rollout states: match teacher velocities/actions, not task loss. Reuse existing teacher-rollout infra.
1–2k steps typically recovers what static calibration can't (norm-input scales, logit scales especially).
10. Project Structure

src/openpi/omni_respin_w8a8/          # existing — keep as regression baseline
full_graph_quant/
  int_sim/
    requant.py          # dyadic requant (per-tensor / per-channel / bucketed)
    int_linear.py
    int_conv.py
    int_norms.py        # i-sqrt RMSNorm/LayerNorm
    int_softmax.py      # ibert_poly | shiftmax | lis | lut
    int_gelu.py         # int16 LUT / PWL / poly
    int_euler.py        # Q16.16 integrator
    graph_builder.py    # precision_map-driven graph assembly
    tests/              # known-answer + bit-exactness tests
  calib/
    scale_search.py     # MSE / percentile
    bucketed.py
  compare/
    rotated_basis.py    # Phase 1 fixed compare → module_io_compare_v3.json
  descent/
    sensitivity.py
    greedy_descent.py
outputs/
  pi05_libero_omni_respin_w8a8/       # existing linear-W8 baseline (keep)
  pi05_libero_w16a16_fullint/         # Phase 0–6 baseline
  pi05_libero_w16_mixed/              # Phase 7 final
11. Milestones & Order of Execution

#	Milestone	Gate
M0	Bit-exact simulator + unit tests	known-answer tests pass, deterministic
M1	Rotated-basis compare v3	old-graph confounds resolved
M2	W16A16 linears+conv+emb only (integer glue, FP norms/attn/act)	corr ≥ 0.98
M3	+ integer norms	no regression vs M2
M4	+ integer attention (per-head int16 logits)	dual attn local corr ≥ 0.99
M5	+ integer GeGLU/MLP	gemma_mlp local corr ≥ 0.99
M6	+ integer Euler → full W16A16 integer baseline	corr ≥ 0.98, LIBERO ≈ FP
M7	Mixed-precision descent	corr ≥ 0.97 at latency target
M8	(if needed) QAT distillation	close remaining gap
Immediate first actions:

Send platform team the open-questions list (Section 0) — answers configure, don't block, M0.
Audit dual-stream Q/K/V calibration order vs ReSpin (Section 4.3) — potential free win, 1 hour.
Start M0 simulator + M1 compare in parallel.
