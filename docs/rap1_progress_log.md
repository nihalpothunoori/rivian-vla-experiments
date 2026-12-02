# RAP1 Integer Quant — Progress Log & Handoff

**Source of truth (plan):** [`rap1_blueprint.md`](rap1_blueprint.md)  
**This file:** living progress + copy-paste prompt for the next session/model.  
**Last updated:** 2026-07-24 (after M7 gate pass — mixed-precision W16/W8 config)

---

## Where we are

| # | Milestone | Gate | Status | Evidence |
|---|-----------|------|--------|----------|
| — | §0 Platform open questions | sent to Vamsi/platform | **Done (doc only)** | `outputs/omni_respin_w8a8/PLATFORM_OPEN_QUESTIONS.md` — answers still pending; defaults used in code |
| — | §4.3 Attn calib order audit | read-only | **Done** | `outputs/omni_respin_w8a8/ATTN_CALIB_ORDER_AUDIT.md` — scales **after** ReSpin; not a free win for the old 0.83 gap |
| M0 | Bit-exact int sim | known-answer tests | **Passed** | `int_sim/requant.py`, `int_linear.py`, `tests/test_requant_int_linear.py` |
| M1 | Rotated-basis compare | confound fixed | **Passed** | `full_graph_quant/compare/rotated_basis.py` → `outputs/omni_respin_w8a8/module_io_compare_v3.json` |
| M2 | W16A16 lin+conv+emb | e2e corr ≥ 0.98 | **Passed** | corr **0.999989** — `outputs/pi05_libero_w16a16_m2/sanity.json` |
| M3 | + integer norms | no regression vs M2 | **Passed** | corr **0.999985**, ΔM2 −4.6e-6 — `outputs/pi05_libero_w16a16_m3/sanity.json` |
| M4 | + integer attention | dual attn local ≥ 0.99 | **Passed** | e2e **0.99943**, dual local **0.99995** — `outputs/pi05_libero_w16a16_m4/sanity.json` |
| M5 | + integer GeGLU/MLP | gemma_mlp local ≥ 0.99 | **Passed** | e2e **0.99940**, mlp local **1.000** — `outputs/pi05_libero_w16a16_m5/sanity.json` |
| M6 | + integer Euler → full W16A16 | corr ≥ 0.98, LIBERO ≈ FP | **Passed** (open-loop) | e2e **0.99923** (8 steps), ΔM5 −1.7e-4, euler bit-exact **0 LSB** (16/16 trials) — `outputs/pi05_libero_w16a16_m6/sanity.json`. Closed-loop LIBERO eval still outstanding (no sim in this env) |
| M7 | Mixed-precision descent | corr ≥ 0.97 @ latency | **Passed** (open-loop) | final corr **0.97405**, 679 modules W8A8 (all but VLM layers 0–2) — `outputs/pi05_libero_w16_mixed/{sanity,descent_log,sensitivity}.json`. Closed-loop LIBERO eval outstanding |
| M6-CL | Closed-loop LIBERO-10 (M6 W16A16) | success ≈ FP | **Passed** | **10/10** (1 trial/task, num_steps=8) via `scripts/serve_int_sim_policy.py --variant m6` + compose runtime client |
| STRICT | Device-parity glue: int RoPE + int16 residual stream + norm-affine/adaRMS + GeGLU product all integer, + integer-graph audit | corr ≥ 0.98, no regression vs M6, audit clean | **Passed** | corr **0.999153** (ΔM6 −8.1e-5), audit: **0 violations, 1499 runtime sites, worst grid residual 0.0** — `outputs/pi05_libero_w16a16_strict/{sanity,audit}.json` |
| M8 | QAT distill (if needed) | close gap | Pending — likely target: recover VLM layers 0–5 headroom | |

**Strategy still in force:** W16A16 everything-integer baseline first, then greedy W8A8 descent. Hard constraints: W8A8 or W16A16 only; int8/int16 inter-op on device; int32 accum OK; no FP in deployed graph long-term.

---

## Code map (`src/openpi/full_graph_quant/int_sim/`)

| File | Role |
|------|------|
| `requant.py` | Dyadic requant (per-tensor / per-channel / bucketed); default rounding `rne` |
| `int_linear.py` | Bit-exact int GEMM + requant; CUDA int64 → CPU fallback |
| `int_conv.py` / `int_embedding.py` | Int conv / embedding kernels |
| `int_norms.py` | I-BERT i-sqrt RMSNorm / LayerNorm |
| `int_softmax.py` / `int_attention.py` | I-BERT poly softmax; per-head int16 logits; dual-stream patch + SigLIP bridge |
| `int_gelu.py` | Int16 GELU (lut16) + BridgedIntGemmaMLP / SiglipMLP |
| `int_euler.py` | M6 Q16.16 integer flow Euler (`IntFlowEuler` + `int_sample_actions` patch) |
| `int_rope.py` | STRICT integer RoPE: int16 sin/cos LUT semantics, per-head grids, patches `apply_rotary_pos_emb` |
| `int_residual.py` | STRICT int16 residual stream: 127 sites keyed `{kind}:{idx}`, patches `_gated_residual` + SigLIP forwards |
| `audit.py` | Integer-graph verification: static module walk + runtime grid/dtype tracer (attention per-stage) |
| `strict_sanity.py` | STRICT acceptance runner (fp32 carriers for provable grid checks) |
| `graph_builder.py` | `GraphOptions` + `apply_int_sim_graph` (flags: `swap_linears/conv_emb/norms/attn/mlp_act`, `integer_flow_euler`) |
| `m6_sanity.py` | Acceptance runner; `_load_calib` / `_obs_to` are imported by the serve script |
| `tests/` | Unit tests — run before claiming a milestone done |

**Descent (`full_graph_quant/descent/`):** `harness.py` only — rotated-teacher snapshot,
per-trial rebuild/recalibrate/eval, span defs, `build_w8a8_precision_map`. Imported by
`serve_int_sim_policy.py` and `hybrid_v2/assignment.py`.

**Calib / teacher:** `outputs/omni_respin_w8a8/rollout_calib.pt`, `outputs/teacher_pytorch/`

---

## 2026-08-05 cleanup — what was removed and what the repo is now

The repo was reduced to three quantized models plus the FP prune+distill line. `outputs/`
went 194G → 15G; 185G of superseded payloads, profiling traces, eval logs and reports were
deleted. **The reports are gone, so the numbers below are now the only record.**

### The three surviving models

| model | entry point | corr vs FP teacher | LIBERO-90 |
|---|---|---|---|
| **strict int16** — full W16A16 + strict glue | `serve_int_sim_policy.py --variant strict` | **0.999153** | **27.2%** (49/180, 2 ep/task) |
| **hybrid_v2** — INT8 vision/proj/VLM 3-17, INT16 expert+glue | `serve_hybrid_v2_policy.py` | not measured | **20.0%** (36/180, 2 ep/task) |
| **int8** — everything-int8, per-tensor | `serve_int8_policy.py` | **+0.0439** (n=24) | **0.0%** (0/90, 1 ep/task) |

Reference points measured earlier and now deleted, kept here because they bound the design
space: `int8_tc` (int8 GEMMs only, bf16 elsewhere) 0.9878 corr / **27.8%** at 450 episodes —
the best rate ever measured here, cut on 2026-08-05 as out of scope for an all-integer
target; old M7 hybrid 0.9740 / 13.9%; int-sim all-int8 + int16 residual + PCA rotation
0.2065.

**hybrid_v2's 20.0% is bimodal, not uniform weakness:** 13 tasks solved 2/2, 10 solved 1/2,
**67 of 90 never solved once**. Read any "20% capability" claim as competent-on-23 /
dead-on-67. Also note 0.974 → 13.9% versus 0.988 → 27.8%: a 0.014 corr gap spanned 14 pp of
success, so **corr cannot rank configurations in this regime**, let alone predict a rate.

### The two findings worth carrying forward

1. **A per-module sensitivity number is only valid at the precision of everything around
   it.** The solo-span descent measured expert INT8 as nearly free (0.998) — but with the
   residual stream and norms around it still INT16, where a 16-bit carrier absorbs the
   expert's activation outliers. In a fully-int8 graph the carrier is itself 8-bit and the
   same component becomes the binding constraint. So mixed-precision assignment is an
   **allocation** problem, not a **ranking** problem: any greedy descent that accepts spans
   one at a time against a fixed high-precision background is measuring a quantity that
   stops being true the moment it accepts the next span. This is the best explanation for
   M7 landing at 13.9% despite 0.974 corr and a per-span-justified map.
2. **PTQ cannot repair an int8 residual carrier or int8 norm statistics.** SmoothQuant,
   MSE-optimal clipping over essentially every scale in the network, and GPTQ on 456 layers
   together moved corr by an amount indistinguishable from zero (per-tensor-only +0.0439 vs
   +SmoothQuant +0.0417 at matched n=24). GPTQ *provably worked* at the layer level — 456/456
   layers beat round-to-nearest on the exact objective `(W-Ŵ)ᵀH(W-Ŵ)`, an ~80× error
   reduction — and was invisible at the model output. Weight-rounding error is not the
   dominant term; the int8 carrier and int8 norm statistics are. Precision allocation or QAT
   are the remedies, not more PTQ.

   Methodological note that cost one 6-minute run: the n=8 ladder showed SmoothQuant at
   **+0.1432**, the largest effect in the mission and predicted in advance. Re-measuring
   **both arms** at n=24 dissolved it to **-0.0022**. The control was the unlucky draw (6 of
   its first 8 samples negative), and a cumulative ladder propagates one bad control into
   every delta above it. **Re-measure the control at the larger n, not just the winner.**

### int8_full + int8_v2 merged into one package

`int8_full` (runtime kernels) and `int8_v2` (build-time parameter choice) were split only so
that v2 could leave v1 frozen during its ablation. The ablation finished, so the split was
removed: both are now `full_graph_quant/int8/`. Name mapping is in that package's
`__init__.py` docstring. 187 tests pass across `int8/`, `int_sim/` and `hybrid_v2/`.

### Removed, with reasons

- `int8_tc/` — best rate (27.8%) but GEMM-only int8 with a bf16 carrier, so it does not meet
  the all-integer deployment target. Reconstructible; no weights of its own.
- `compare/rotated_basis.py`, `descent/{sensitivity,greedy_descent}.py`,
  `int_sim/m2..m5_sanity.py`, `int_sim/int8_sanity.py` — superseded milestone/analysis code.
- `full_graph_quant/{apply,load,monitor,pipeline,verify}.py` — dead pyc shims, no importers.
  Their bytecode survives in `outputs/pyc_backup_quant/`.
- **Everything combining pruning with quantization** (`pruning/quant_*`, `pruning/quantize_*`,
  `models_pytorch/bitblas_w8a8_layers*`) — pruning was done on FP models *before*
  quantization, so the combination was never meaningful. `profile_model.load_model` lost its
  `apply_quant` parameter as part of this.
- All `*payload.pt` (87G) — **no serve path loads one.** All three models rebuild the
  quantized graph in-process from `teacher_pytorch` + calib at startup. The payloads were
  also *larger* than the FP checkpoint they came from (8.29 GB vs 7.47 GB, since bridged
  modules keep the bf16 `.weight` beside the int buffers), and `m*_payload.pt` had no reader
  anywhere in the repo.

### Surviving artifacts — all of them, and why

| path | size | why it cannot go |
|---|---|---|
| `outputs/teacher_pytorch/` | 7.0G | the **only** checkpoint any of the three models loads |
| `outputs/candidates/FR5-7-12-it/` | 7.0G | prune+distill champion (93.6% vs teacher 92.4% @500 eps; L90 28.4% vs 28.2%; 123.5 ms/call, −29%) |
| `outputs/omni_respin_w8a8/rollout_calib.pt` | 222M | `int_sim.m6_sanity._load_calib` prefers it |
| `outputs/calibration_64_v2.pt` | 111M | `int8.calib.load_calib_64`; behind every corr number above |
| `outputs/pyc_backup_quant/` | 384K | only copy of 11 load-bearing modules — see the section below |
| `outputs/rebuild_mission/hybrid_v2_module_widths.tsv` | 4K | read at runtime by `hybrid_v2/build.py` |
| `outputs/pi05_libero_w16_mixed/sanity.json` | 8K | `M7_SANITY` for `serve_int_sim_policy --variant hybrid` |

**Calibration split, measured 2026-09-08 — summarized in `README.md`.**
This paragraph previously claimed the int16 serve path and the int16 corr number used
different files. That was wrong: `strict_sanity.py` calibrates through the same
`m6_sanity._load_calib` as `serve_int_sim_policy.py`, so they agree. The real split is
between model families — `int8`/`hybrid_v2` use `calibration_64_v2.pt` (LIBERO-40),
everything `int_sim`-based uses `rollout_calib.pt` (LIBERO-10). Neither is eval
contamination: one instruction string is shared with `libero_90`, in a different scene
(`STUDY_SCENE1` vs `STUDY_SCENE2`), so no task instance overlaps.

`_load_calib` no longer sniffs for its file — the path is explicit, missing is an error, and
the pool is logged. The old `is_file()` fallback also returned the wrong *shape* for
`calibration_64_v2.pt` (8 batch-8 observations rather than 64 single samples), so it would
not have worked even if taken.

### The bytecode dependency is GONE (2026-08-05, second pass)

`omni_respin_w8a8` is now **pure Python source**. It had been 12 shim modules that
`marshal.loads` + `exec()`d bytecode out of `outputs/pyc_backup_quant/`; nothing in the repo
loads bytecode at runtime any more (`grep -rl marshal.loads src --include=*.py` returns only
the parity tests).

What made this tractable: the entire surface the surviving models used was **5 public
symbols** — `_run_prefix_and_denoise` from `pipeline`, and `apply_global_respin_stack` /
`collect_stack_activations` / `fuse_output_rotation` / `rotate_embedding` from `respinquant`.
`apply_global_respin_stack` pulled in four more `respinquant` helpers, so `respinquant` was
rebuilt whole (10 functions). Everything else in those 12 modules belonged to the retired
W8A8 pipeline and was dead.

Rebuilt from `dis` output on the live code objects (pycdc's decompilation was unusable), then
pinned to the original bytecode as an oracle:

| test file | tests | what it pins |
|---|---|---|
| `omni_respin_w8a8/tests/test_respinquant_parity.py` | 53 | every `respinquant` function, bit-exact via `torch.equal`, incl. bias / adaRMS-rejection / empty-acts / `max_tokens` edge cases |
| `omni_respin_w8a8/tests/test_pipeline_parity.py` | 15 | `_run_prefix_and_denoise` output **and** call trace against a mock model, across step counts and batch sizes |

Both load the `.pyc` as a reference oracle rather than depending on it, and skip if it is
absent or the interpreter is not 3.11. `test_pipeline_parity` lifts the single
`_run_prefix_and_denoise` code object out of the constant pool and binds it to a controlled
globals dict, so the oracle runs without importing any of the retired shims.
**`outputs/pyc_backup_quant/` is now a test fixture, not a runtime dependency** — deleting it
only skips those 68 tests.

Deleted as a consequence: `omni_respin_w8a8/{atm_ohb,full_integer,load,omniquant,quant_linear,w8a8_linear}.py`
and `full_graph_quant/{layers,modules}.py` — 8 shims whose only importers were the other shims.

**Two real defects surfaced while doing this. Both are preserved for bit-exact parity, not
endorsed:**

1. **`residual_subspace_rotation(acts, seed=...)` is not reproducible.**
   `torch.pca_lowrank` draws its random projection from the **global** torch RNG; `seed` only
   seeds the orthogonal-complement draw. Two calls with the same `seed` return different
   rotations, so a ReSpin build is not reproducible run-to-run unless the caller pins the
   global torch seed. Pinned by
   `test_residual_subspace_rotation_is_not_reproducible_across_calls`, which fails loudly if
   anyone "fixes" it — the fix must come with a decision about the existing measurements.
2. **`orthogonal_rotation` can return a reflection, not a rotation.** The `det < 0`
   correction guards only the QR branch, so power-of-two dims take the Hadamard branch
   unchecked (`dim=2` has `det = -1`). Harmless — the fusion only relies on `RᵀR = I` — but
   the function name oversells it.

Also note `set_timestep_bucket` (called every denoise step) is **inert for all three
models**: it was read by the retired `w8a8_linear`, and `int_sim.int_euler` / `int8.int8_euler`
each derive their own bucket locally — with the *opposite* convention (`int(t·n)` vs
`int((1-t)·n)`). The two bucket spaces were never shared.

### The repo is relocatable (2026-08-05, second pass)

Twelve modules each carried `REPO = pathlib.Path("/home/ubuntu/openpi")`. All twelve now
import `openpi.repo_paths.REPO`, which resolves `$OPENPI_ROOT` if set, else derives the
checkout root from `__file__`. Verified: `REPO` resolves correctly from a foreign cwd, and
`OPENPI_ROOT=/tmp` overrides it. This was only possible *after* the bytecode work — some of
those constants lived inside `pipeline.pyc` and were literally uneditable.

Use `$OPENPI_ROOT` when the checkout and the 15G of artifacts live apart (read-only clone,
mounted data volume).

### Quantized graphs are loadable now (2026-08-05, third pass)

`int_sim/export.py` gives the graphs a **loader**. They were write-only before: `m*_sanity`
dumped `state_dict()` and nothing ever read one back. The reason it *could not* is that four
glue modules keep their calibrated scales in module-level globals, invisible to `state_dict()`:

| module | state in globals |
|---|---|
| `int_attention` | per-head q/k/v/logit scales for the dual-stream VLM + action expert |
| `int_residual` | **127** per-site `_ResSite` objects keyed `{kind}:{idx}` |
| `int_rope` | frozen per-grid scales + dyadic multipliers (`q_in`/`k_in`/`q_out`/`k_out`) |
| `int_boundary` | the 8-entry int16 adaRMS timestep table + its scale |

A reload got the weights and none of the scales, then died on `assert _Q_SCALE is not None`.
**Every `m*_payload.pt` ever written has this hole** — those files are not loadable and never
were, which is why the 87G of them were deleted at no cost.

Capturing attention alone got the round trip to corr 0.9999926; all four makes it
**bit-identical (max abs diff 0.0, corr 1.0000000000)** — rebuilt-from-payload vs
originally-built, verified across two processes so the loader provably needs neither the FP
teacher nor a calibration set.

Deliberately NOT captured, because restoring them would be wrong rather than redundant:
`int_residual._COUNTERS`/`_KIND` (per-call site cursors, reset every forward — a stale value
misaligns every site key), `int_rope._AMAX` / `int_boundary._CAPTURE` (calibration
accumulators, dead once frozen), and the `_CALIBRATING`/`_CAPTURING` mode flags, which the
loader forces off.

**Storage width, correcting an earlier claim in this document's history:** the weights were
already integers. A built strict-int16 graph is 461 `int16` tensors / 8.286 GB of an 8.293 GB
state dict; `float32` is 1.9 MB of scales and biases; there are no bf16 shadow copies. int16
and bf16 are both 2 bytes, so **there is no size win for the int16 model** — 8.3 GB > the
teacher's 7.47 GB because the quantized graph carries ~11% more weight elements (4.14 G vs
3.73 G). Only int8 halves it, and `quantize_symmetric_weight(w, 8)` already emits `torch.int8`.

### Still outstanding

- `third_party/libero/libero/datasets/` is **94G** of training-demo HDF5s. The closed-loop
  eval never reads them (it uses `bddl_files` + `init_files` + `assets`, 419M, all kept).
  Deletable if nobody fine-tunes on LIBERO locally; left alone as third-party submodule data.
- ~~No model has exportable standalone weights.~~ **Done** — `int_sim/export.py` +
  `load_int_graph`, bit-identical round trip, needs neither the FP teacher nor a calibration
  set. See "Quantized graphs are loadable now" below.
**STALE SECTION — kept for history, do not act on it.** Everything below about `.pyc`
shims, `marshal.loads`, un-relocatable absolute paths and pycdc was resolved in commit
2689188: `omni_respin_w8a8` is pure Python source, and `outputs/pyc_backup_quant/` is now
only a test oracle. `omni_respin_w8a8/*` is still load-bearing — that part holds.

**LOAD-BEARING, NOT LEGACY — `omni_respin_w8a8/*` (corrected 2026-08-05).** An earlier
version of this line called these "Legacy" and nearly got them deleted. They are
required by the int16 model at runtime. `serve_int_sim_policy.py` imports
`omni_respin_w8a8.pipeline._run_prefix_and_denoise` and `omni_respin_w8a8.respinquant`,
and importing `pipeline` transitively pulls in **9 modules** (verified by live import):
`pipeline → atm_ohb, full_integer, load, omniquant, quant_linear, respinquant,
w8a8_linear` plus `full_graph_quant.{layers,modules}`.

**All of these except `module_io_compare.py` are 340-byte shims with NO Python source.**
They `marshal.loads` + `exec()` bytecode from `outputs/pyc_backup_quant/`, which is
therefore the only copy of that code and must never be deleted. Decompilation was
attempted 2026-08-05 with pycdc (Decompyle++, built from source): it fails on 3.11
bytecode — 16 of 21 files hit unsupported opcodes and even the files that parse are
corrupted (annotation tuples emitted as default arguments). The output is a reading aid,
not a replacement.

Two consequences to know about:
- `pipeline.pyc` has `REPO = /home/ubuntu/openpi` and `TEACHER`/`CALIB_STATIC`/
  `ROLLOUT_CALIB`/`OUTPUTS` baked in as absolute paths. **The repo cannot be relocated**
  while this shim is load-bearing.
- The bytecode is Python 3.11-specific; a interpreter upgrade breaks the int16 model.

The way out is bounded: reimplement `_run_prefix_and_denoise` (the one function the int16
model needs from `pipeline`) plus whatever `respinquant` supplies, in real source. That
would let all 12 shims and `pyc_backup_quant/` be deleted outright.

Prefer `int_sim/` for new work.

---

## M2–M6 graph inventory (M6 final = full W16A16 integer baseline)

458 Linear + 1 Conv + 2 Emb + 74 RMSNorm + 55 LayerNorm + 27 SigLIP attn + dual-stream attn patch + 36 Gemma MLP + 27 SigLIP MLP + integer flow Euler. Scheme: `int_sim_w16a16_m6_linear_conv_emb_norms_attn_mlp_euler`. Softmax `ibert_poly`, GELU `lut16`, Euler Q16.16 with 10 flow-time buckets, num_steps must be power of two (sanity uses 8).

---

## Important implementation notes (do not regress)

1. **Bridged float I/O** through M5: norms/attn/MLP still dequant to bf16 for residual/attn glue; bit-exact kernels covered by unit tests. Bridged linears use **GPU float GEMM of quantized tensors** (CUDA has no int64 `addmm`).
2. **Dtype:** bridged `.weight` / outputs must keep original `compute_dtype` (bf16) — SigLIP casts from `.weight.dtype`.
3. **Attn masks:** HF uses large finite negatives (`finfo.min`), not ±inf — ignore `mask < -1e4` when collecting logit amax.
4. **Dual-stream attn:** cannot module-swap; patch `transformers.models.gemma.modeling_gemma.eager_attention_forward` (and `gemma_pytorch.modeling_gemma` alias).
5. **After Linear→BridgedIntLinear**, parent modules may have **no Parameters** — use buffers / fallback device.
6. **ReSpin** in sanity scripts: absorb_norms=True, same recipe as production; teacher actions collected **before** in-place int swap.
7. **Git push** to GitLab was blocked (no credentials) earlier; commit when asked — don’t push unless credentials exist.
8. **One gate per session;** agent runs acceptance; do not start M(n+1) until M(n) `sanity.json` shows `gate_pass: true`.
9. **Integer Euler (M6):** `IntFlowEuler` accumulator is Q16.16 with `k = log2(num_steps)` guard bits, so `x += dt·v` (dt = −1/2^k) is an exact integer subtract of the Q16.16 velocity — integrator error-free, single rounding at final Q16.16 convert. Velocity: float (bridged) → int16 per-bucket scale → Q16.16 bucketed dyadic requant. `num_steps` **must be power of two** (M6 sanity: teacher AND student at 8 steps; m5_corr reference was at 10). `apply_int_sim_graph` rebinds `model.sample_actions` via `types.MethodType` when `integer_flow_euler=True` — calibration path inside it runs float Euler while recording bucket amax.
10. **`uv run` is FIXED as of 2026-08-05.** It had been failing because `README.md` was
    deleted from the working tree while `pyproject.toml:5` still declares
    `readme = "README.md"`, so the hatchling build aborted. Restored via
    `git checkout README.md CONTRIBUTING.md`; `uv run python -c "import openpi"` now builds
    and imports cleanly. `.venv/bin/python` still works and is fine to keep using.
11. **M7 descent design:** norms stay W16A16 inside descended spans (int8-starved norm stats = old M3 failure mode; norms are bandwidth-cheap). Dual-stream Gemma attn stays int16 (global patch, bits=16 hardcoded — blueprint late/never). Each trial rebuilds a fresh student from a CPU snapshot of the rotated FP state_dict and recalibrates all scales (~105 s/trial on 23 GB GPU). Sensitivity: sensitive = early/mid VLM layers (0–5 solo 0.951, 6–11 solo 0.953); everything else ≤ 0.005 delta solo. Final config: W8A8 everywhere except VLM layers 0–2 (kept W16A16).
12. **Int-sim ≠ strict integer execution (pre-STRICT note, now mostly closed):** big GEMMs still run as float GEMMs over quantized grids (no CUDA int64 addmm; device int32/int64 accum is *exact*, so sim is conservative here). After STRICT, all other arithmetic is integer: RoPE, residual adds, norm affine (γ folded into per-channel dyadic requant; adaRMS modulation quantized int16), GeGLU product, attention (int16 q/k/v/logits, uint8 probs), Euler. Verified by `audit.py` (run in fp32 carriers — bf16 cannot round-trip int16 grids).
13. **Documented device-boundary/constant float ops (not violations):** host image preprocess; cos/sin generation (int16 LUT; its quantization IS modeled at use); timestep sinusoid + time-MLP/SiLU (t takes 8 discrete values → 8 precomputed adarms_cond vectors on device); lang-embed ×√dim (folds into embedding scale); final Q16.16→float action output.
14. **Vectorized per-channel requant:** `requantize` with tensor shifts had a per-element Python loop (M0 leftover) — now vectorized `_round_div_pow2_tensor`, verified bit-exact vs scalar path. Do not reintroduce the loop.
15. **Norm bridges now require calibration before freeze** (out/normed/ms/shift amax buffers); freezing without a calibration pass leaves degenerate scales.

---

## Next session prompt (copy-paste)

```text
Read @docs/rap1_blueprint.md and @docs/rap1_progress_log.md (progress log).

We are DONE through M7 (mixed-precision descent). Evidence:
- M2–M6 sanity JSONs under outputs/pi05_libero_w16a16_m{2..6}/sanity.json; M7 under outputs/pi05_libero_w16_mixed/{sanity,descent_log,sensitivity}.json (all gate_pass true)
- M7 final: corr 0.97405, 679 modules W8A8, only VLM layers 0–2 kept W16A16 (spans: VLM 0–5 solo corr 0.951 — most sensitive)
- Code: full_graph_quant/int_sim/ (kernels + m2..m6 sanity), full_graph_quant/descent/ (harness/sensitivity/greedy_descent)

Remaining work, in priority order:
1. Closed-loop LIBERO eval (blueprint primary metric; M6/M7 gates were open-loop corr only). Policy-server route: examples/libero compose; LIBERO not pip-installed in the venv (third_party/libero checkout exists). Compare FP teacher vs M6 W16A16 vs M7 mixed on LIBERO-10, ≥10 trials each.
2. If M7 mixed config drops LIBERO success materially → M8 short QAT distillation (blueprint §9) through the int-sim graph, targeting the sensitive early-VLM spans; or tighten descent (restore vlm_layers_06_11 / vlm_embed to W16A16 — they cost the most corr).
3. Calibration upgrades (blueprint §7, was skipped as separate milestone): MSE/percentile activation clipping for W8A8 spans — likely recovers part of the 0.999→0.974 gap without QAT.

Run pytest src/openpi/full_graph_quant/ (187 tests, ~13 s). Update docs/rap1_progress_log.md when a step completes.
```

### Earlier milestone prompts (historical)

- **M0:** Section 1 — `requant.py` + `int_linear.py` + known-answer tests.  
- **M1:** Section 2 — rotated FP reference, `compare/rotated_basis.py` → `module_io_compare_v3.json`.  
- **M2:** graph_builder + swap lin/conv/emb, corr ≥ 0.98.  
- **M3:** + integer norms, no regression vs M2.  
- **M4:** + integer attention (per-head int16 logits), dual attn local ≥ 0.99.  
- **M5:** + integer GeGLU/MLP, gemma_mlp local ≥ 0.99.
- **M6:** + integer flow Euler (Q16.16, shift dt, bucketed velocity requant), corr ≥ 0.98, euler ≤ 1 LSB.

### Parallel investigation (already done)

- §4.3 calib-order audit → `ATTN_CALIB_ORDER_AUDIT.md`  
- §0 open questions → `PLATFORM_OPEN_QUESTIONS.md` (send/follow up with platform for config defaults)

---

## Practical tips (unchanged)

- One gate per session; **you** verify `sanity.json` / tests, not the model’s claim.  
- @ blueprint + this progress file + the int_sim files for that milestone.  
- Same prompt: implement, run `pytest int_sim/tests/`, run `mN_sanity`, fix until gate passes.  
- Prefer extending `int_sim/` over resurrecting fragile pyc shims unless needed.

---

## 2026-11-03 — All-int8 PTQ (`full_graph_quant/int8_ptq.py`)

Scope: int8 everywhere outside the integer norm/adaRMS/softmax black boxes (int32/int64 inside);
PTQ only. Recipe kept from the old int8 line: ReSpin, abs-max calib (n_calib=40), MSE weight clip,
dyadic requant. Widths are driven by `GraphOptions.residual_stream_dtype="int8"` (`_glue_bits`) and
`attn_prob_bits`; int16 defaults unchanged (strict16 rebuild corr 0.9999, 186 tests pass).

Open-loop ablation, `scripts/int8_ablation.py`, corr vs FP teacher, n=24 held-out (calib 0–39, eval 40–63):

| arm | corr mean | median | MSE |
|---|---|---|---|
| per-tensor control | 0.075 | 0.198 | 0.0788 |
| + 16-bit probs | 0.059 | 0.103 | 0.0805 |
| + time-keyed expert residual | 0.038 | 0.015 | 0.0800 |
| int16 residual (diagnostic) | 0.085 | 0.089 | 0.0600 |
| **static per-channel** (weights, linear inputs folded into W, norm inputs, residual) | 0.848 | 0.923 | 0.0160 |
| per-channel, α=0.5 | **0.885** | 0.919 | **0.0129** |
| per-channel, no MSE clip | 0.862 | 0.909 | 0.0156 |
| per-channel, α=0.5, no MSE clip | 0.864 | 0.908 | 0.0155 |
| per-channel, 16-bit probs | 0.844 | 0.914 | 0.0174 |
| per-channel, time-keyed residual | 0.852 | 0.923 | 0.0156 |

Per-token scaling was ruled out (hardware); static per-channel is the change that matters.

Closed loop, LIBERO-90 ×2 (180 eps), 8 sharded servers on 4×A10G (`scripts/run_parallel_libero_eval.sh`, ~3.4 h):

| model | LIBERO-90 | 2/2 · 1/2 · 0/2 tasks |
|---|---|---|
| all-int8 per-channel α=0.5 | **10.0%** (18/180) | 6 · 6 · 78 |
| + time-keyed expert residual | 9.4% (17/180) | 6 · 5 · 79 |

References: FP 28.2%, strict int16 27.2%, hybrid 20.0% (corr 0.974), old all-int8 0% (corr 0.04).
Results: `outputs/libero_evals/int8_pc_a50/summary.json`, ablations `outputs/int8_ptq/ablation_*.json`.

## 2026-11-09 — Mixed int16/int8 under hardware rules (per-channel weights, per-tensor activations)

Per-channel *activation* scales turned out not to be available on device, so the 10% all-int8 model
is not deployable. Per-channel weights + per-tensor activations, all-int8: corr ≈ 0.01–0.06 (SmoothQuant
0.5/0.8 and time-keyed residual don't help). New options: `Int8Options.w16_regex` (W16A16 by module
name), `attn_core16` (`GraphOptions.dual_attn_bits`), `per_channel_weights`; MSE clip skips int16 linears.

Open-loop corr, n=24 held-out. Base = int16 residual stream + glue, all norms, attention core:

| build | int16 on top | corr | int8 linear weights |
|---|---|---|---|
| residual only | — | 0.065 | 100% |
| residual + norms | — | −0.041 | 100% |
| **base** (residual + norms + attn core) | — | 0.883 | 100% |
| kitchen sink K | down_proj+GeGLU all, VLM L0–2, action expert | 0.973 | 54% |
| K − norms / − attn core / − residual | | 0.424 / 0.003 / 0.029 | 54% |
| K − down / − VLM L0–2 / − expert | | 0.927 / 0.939 / 0.972 | 72% / 60% / 71% |
| base + GeGLU box only | | 0.877 | 100% |
| base + VLM L0–2 | | 0.925 | 91% |
| base + down_proj all | | 0.938 | 78% |
| **base + VLM down_proj+GeGLU (mx_B_DL)** | | 0.961 | **83%** |
| base + down_proj all + VLM L0–2, 8-bit probs (mx_B_DV_p8) | | 0.975 | 71% |

LIBERO-90 ×2 (180 eps):

| model | LIBERO-90 | 2/2 · 1/2 · 0/2 |
|---|---|---|
| **mx_B_DL** | **27.2%** (49/180) | 18 · 13 · 59 |
| mx_B_DV_p8 | 27.8% (50/180) | 18 · 14 · 58 |

Norm regex: `(input_layernorm|post_attention_layernorm|layer_norm[12]|post_layernorm|(^|\.)norm)$`;
VLM MLP regex: `language_model\..*(\.mlp|mlp\.down_proj)$`. Full commands: `outputs/int8_ptq/mx_evals.sh`.

**mx_B_DL audit + export (2026-11-09, `scripts/mx_export_audit.py`):** integer audit gate PASS — 0 static
violations, all 7 integer patches installed, 1706 runtime sites, worst grid residual 0.0, no overflows.
Sites by width: 1013 int8, 429 int16 (exactly the intended set: residual/RoPE/Euler/adaRMS table,
all norm I/O, dual-stream Q/K/V/logits, SigLIP logits, VLM GeGLU + down_proj), 56 uint16 softmax
probs, 208 int32 accumulators. Payload `outputs/int8_ptq/mx_B_DL/model.pt` (4.8 GB) reloads in a
fresh process bit-identical (max abs diff 0.0 on 8 held-out samples). Serve with
`scripts/serve_int_sim_policy.py --load outputs/int8_ptq/mx_B_DL/model.pt`.

## 2026-11-16 — W16 / W8A16 variants (int16 activations everywhere)

New: `Precision="w8a16"` (int8 per-channel weights, int16 activations), `Int8Options.default_precision`
and `w8a16_regex` (w8a16 wins over `w16_regex`). Both arms: per-channel weights, int16 residual,
16-bit attention probs, ReSpin, MSE clip on int8-weight linears, no SmoothQuant.

| variant | VLM + ViT | action expert | corr (n=24) | int8 linear weights | LIBERO-90 ×2 | 2/2 · 1/2 · 0/2 |
|---|---|---|---|---|---|---|
| **Var1** | W16A16 | W8A16 | 0.9991 | 19% | **27.8%** (50/180) | 21 · 8 · 61 |
| **Var2** | W8A16 | W8A16 | 0.9806 | 100% | **30.6%** (55/180) | 23 · 9 · 58 |

Both within noise of FP (28.2%) at 180 eps; Var2 is the first 100%-int8-weight build at FP parity.
Commands: `outputs/int8_ptq/var_evals.sh`.
