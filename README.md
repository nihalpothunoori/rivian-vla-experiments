# pi0.5 quantization experiments (RAP1)

Post-training quantization of **pi0.5 fine-tuned on LIBERO** (openpi's `pi05_libero`) for the RAP1 accelerator.
Every op is reimplemented in integer arithmetic (int16 / int8 with dyadic requantization). There is no retraining
and no QAT. Also here: a LaCo prune + distill experiment.

This repo is a fork of [openpi](https://github.com/Physical-Intelligence/openpi) narrowed to this one model, so
the openpi code it needs is already in `src/openpi/`. The ONNX graph build lives in a separate repo,
[rivian-pi0.5-onnx](https://github.com/nihalpothunoori/rivian-pi0.5-onnx).

## Quick start

```bash
git clone git@github.com:nihalpothunoori/rivian-vla-experiments.git
cd rivian-vla-experiments
./reproduce.sh        # setup + weights + verify every shipped model; exit code 0 = everything passed
```

That one command is the whole procedure. `reproduce.sh` runs `setup.sh` (the environment, then the weights and
data, about 22 GB) and then `scripts/verify_models.py`, which loads and runs every shipped model on 4 held-out
samples. It ends with `ALL PASS`. Re-running skips every finished setup step.

To work in the repo afterwards, source the environment in each new shell:

```bash
source env.sh                    # puts .venv/bin first on PATH
python scripts/verify_models.py  # the same check by hand
```

`setup.sh` needs a Linux x86_64 machine (glibc 2.28 or newer: Ubuntu 20.04+, Debian 10+, RHEL 8+) with `bash`,
`curl` and `tar`, about 45 GB of free disk and 32 GB of RAM. Nothing else has to be installed first, and
nothing is written outside this folder.

**Hugging Face token.** The weights and data are in two private Hugging Face repos. Once the environment is
built, `setup.sh` checks whether it can already read them, with `HF_TOKEN` if set (`HF_TOKEN=hf_xxx ./setup.sh`)
or a saved `huggingface-cli login`. If neither works, it stops, asks you to paste an access token, and continues
only when a token works. It does not save the token.

**Python environment.** `.venv` is built from conda-forge, not from pypi.org: the exact builds in
`conda-linux-64.txt`, installed with `micromamba`. Four packages that conda-forge does not carry at the pinned
version (`lerobot`, `jaxtyping`, `orbax-checkpoint`, `augmax`) are installed from their GitHub source archives,
listed with checksums in `source-packages.txt`. The versions that matter for the numbers are the ones in
`uv.lock` (torch 2.7.1, transformers 4.53.2, numpy 1.26.4, jax 0.5.3, flax 0.10.2, safetensors 0.5.3); some
others differ, for example torchao 0.12 instead of 0.17 and tensorstore 0.1.65 instead of 0.1.74.
`PACKAGES=pypi ./setup.sh` builds the original environment from `uv.lock` instead; it needs pypi.org.

`setup.sh` is safe to re-run: finished steps are skipped. Options are environment variables:

| variable | effect |
|---|---|
| `MODELS="strict_int16"` | download only these quantized payloads (default `strict_int16 w8a16`; `""` = none). The teacher is always downloaded. |
| `SKIP_WEIGHTS=1` | build the environment only, no downloads |
| `LIBERO=1` | also fetch the LIBERO simulator source (`third_party/libero`, a submodule). Only needed for closed-loop evals. |
| `LIBERO_DOCKER=1` | also build the LIBERO client docker image (needs docker + the NVIDIA container toolkit) |
| `HF_TOKEN=hf_xxx` | the Hugging Face token to download with |
| `HF_MODEL_REPO`, `HF_DATA_REPO` | use other Hugging Face repos |
| `OUTPUTS_FROM=/path/to/outputs` | copy the weights and data from a folder that already has them instead of downloading |
| `PACKAGES=pypi` | build `.venv` from pypi.org with uv and `uv.lock` instead of conda-forge |

## The models

Scores are LIBERO-90 success rates with 2 episodes per task (180 episodes). The models are calibrated on LIBERO-40
only, so LIBERO-90 is never seen before the eval. "corr" is the action-chunk correlation with the FP teacher on 24
held-out samples.

| model | what it is | LIBERO-90 | corr | shipped as |
|---|---|---|---|---|
| **FP teacher** | openpi `pi05_libero`, PyTorch bf16 | 28.2% | 1 | `outputs/teacher_pytorch/` |
| **strict int16** | everything int16: weights, activations, residual, norms, softmax, RoPE, Euler step | **27.2%** | 0.9999 | `outputs/models/strict_int16/model.pt` (8.3 GB) |
| **W8A16** ("var2") | int8 weights (per-channel) on every linear / conv / embedding; int16 activations (per-tensor), int16 residual, 16-bit attention probs. VLM, ViT and action expert alike. | **30.6%** | 0.98 | `outputs/models/w8a16/model.pt` (4.2 GB) |
| hybrid v2 | int8 vision tower + VLM layers 3–17; int16 elsewhere | 20.0% | – | not shipped; rebuilt from the teacher by `scripts/serve_hybrid_v2_policy.py` |
| var1 | VLM + ViT W16A16, action expert W8A16 | 27.8% | – | not shipped; rebuild with the flags in the table below |
| int8 mixed (mx_B_DL) | int8 except residual, norms, attention core, VLM GeGLU | 27.2% | – | not shipped; rebuild with the flags below |
| all-int8 | int8 everywhere outside the integer norm / softmax boxes | 10.0% | – | not shipped |

The W8A16 model scoring above the teacher is within the noise of a 180-episode eval (±3.4 pp, one standard error).
Treat it as matching the teacher.

The two shipped payloads were exported on CPU from the same teacher, calibration set and flags as the GPU builds
that were LIBERO-evaluated. A CPU build is not guaranteed to be bit-identical to a GPU build: bf16 kernels round
differently. `verify_models.py` checks the correlation with the teacher.

Rebuilding any variant from the teacher (needs `outputs/teacher_pytorch/` and `outputs/calibration_64_v2.pt`;
about 2–4 min on a GPU, an hour or more on CPU):

| model | command |
|---|---|
| strict int16 | `python scripts/serve_int_sim_policy.py --variant strict --export outputs/models/strict_int16/model.pt` |
| W8A16 | `python scripts/serve_int_sim_policy.py --variant int8 --int8-per-channel-weights --int8-residual-dtype int16 --int8-attn-prob-bits 16 --int8-default-precision w8a16 --export outputs/models/w8a16/model.pt` |
| var1 | as W8A16, but `--int8-default-precision w16a16 --int8-w8a16-regex '(gemma_expert\.\|^action_in_proj$\|^action_out_proj$\|^time_mlp_(in\|out)$)'` |
| int8 mixed | `--variant int8 --int8-per-channel-weights --int8-residual-dtype int16 --int8-attn-core16 --int8-attn-prob-bits 16 --int8-w16-regex '<norms>\|language_model\..*(\.mlp\|mlp\.down_proj)$'` (exact regex in `docs/rap1_progress_log.md`) |
| all-int8 | `--variant int8 --int8-per-channel --int8-per-channel-alpha 0.5` |
| hybrid v2 | `python scripts/serve_hybrid_v2_policy.py` (also reads `outputs/rebuild_mission/hybrid_v2_module_widths.tsv`) |

Add `--device cpu` when there is no GPU. Without `--export` the script builds the model and then serves it.

## Where every file comes from and goes

Two private Hugging Face repos. `setup.sh` downloads them into `outputs/`, keeping the same relative paths, and
checks every file against `checksums/SHA256SUMS`.

**Model repo [`riviannp/rivian-pi05-quant`](https://huggingface.co/riviannp/rivian-pi05-quant)**

| file in the HF repo | local path | used by |
|---|---|---|
| `teacher_pytorch/model.safetensors`, `config.json` | `outputs/teacher_pytorch/` | every build, `serve_policy.py`, `verify_models.py` |
| `teacher_pytorch/assets/physical-intelligence/libero/norm_stats.json` | same | input/output normalization for every model, payloads included |
| `models/strict_int16/model.pt` | `outputs/models/strict_int16/model.pt` | `serve_int_sim_policy.py --load`, `verify_models.py` |
| `models/w8a16/model.pt` | `outputs/models/w8a16/model.pt` | same |
| `tokenizer/paligemma_tokenizer.model` | `outputs/tokenizer/` and `.cache/openpi/big_vision/` | the prompt tokenizer (openpi looks under `$OPENPI_DATA_HOME/big_vision/`) |

The teacher is openpi's public `gs://openpi-assets/checkpoints/pi05_libero` converted to PyTorch bf16 (fp32
norms). It is mirrored here so the builds use these exact bytes.

**Dataset repo [`riviannp/rivian-pi05-quant-data`](https://huggingface.co/datasets/riviannp/rivian-pi05-quant-data)**

| file | local path | what it is |
|---|---|---|
| `calibration_64_v2.pt` | `outputs/calibration_64_v2.pt` | the calibration set: 64 LIBERO-40 observations from 30 tasks, as 8 batched openpi `Observation`s. Every activation scale and the ReSpin rotation come from it, so it is part of the model. |
| `rebuild_mission/hybrid_v2_module_widths.tsv` | `outputs/rebuild_mission/` | per-module int8/int16 widths for hybrid v2 |
| `reference_evals/w8a16_libero90/` | `outputs/reference_evals/` | the W8A16 LIBERO-90 run: per-shard client logs and `summary.json`. Compare against it after a re-eval. |

**In git:** `reference/verify_actions.json` holds the actions every model produced on the build machine.
`verify_models.py` compares against it.

The LIBERO training datasets are not shipped. Calibration uses only `calibration_64_v2.pt`. The prune + distill
pipeline (below) needs the LIBERO-40 LeRobot dataset (`physical-intelligence/libero` on HF, fetched by openpi's
data loader).

## Verifying

```bash
python scripts/verify_models.py                          # teacher + both payloads, 4 samples, GPU if present and free
python scripts/verify_models.py --models w8a16 --n 8 --device cpu
```

For each model it checks four things:

1. It loads the way the server loads it.
2. One `policy.infer` on a LIBERO-shaped request returns finite `(10, 7)` actions.
3. It runs `sample_actions` on held-out calibration samples with seeded noise and scores the correlation with the
   teacher.
4. It compares the actions with `reference/verify_actions.json`.

The correlation floors are 0.99 for strict int16 and 0.90 for W8A16. The results are written to
`outputs/verify/verify_<device>.json`.

On the same device type the actions match the reference to ~0. On a different CPU or GPU, expect differences up to
~1e-2 while the correlation stays the same.

Unit tests (~10 s):

```bash
python -m pytest src/openpi/full_graph_quant src/openpi/omni_respin_w8a8 -q
```

## Evaluating on recorded demonstrations

Runs after `./reproduce.sh`; no simulator or docker.

```bash
python scripts/eval_libero_dataset.py                                    # LIBERO-40 + LIBERO-90, 1 episode per task
python scripts/eval_libero_dataset.py --suites libero_90 --episodes-per-task 5 --frames-per-episode 8
python scripts/eval_libero_dataset.py --models w8a16 --tasks 10          # 10 tasks, teacher + one model
```

It pulls demonstrations from the public LeRobot datasets `physical-intelligence/libero` (LIBERO-40) and
`jesbu1/libero_90_lerobot` (LIBERO-90) into `data/lerobot/`. Only the episodes a run needs are downloaded, about
18 MB each; the full datasets are 33 GB and 65 GB. Each model gets the frame's two images, state and task prompt
and returns a 10-step action chunk. The table reports the mean absolute difference from the demonstrator's next
10 actions (`mae_vs_demo`) and the correlation with the FP teacher on the same frame and noise. This is an
open-loop check, not a success rate. Results go to `outputs/eval_libero/`.

The default run downloads 2 GB (113 episodes, 226 frames) and takes about 13 minutes on one A10G:

| suite | model | mae_vs_demo | corr vs teacher |
|---|---|---|---|
| LIBERO-40 | FP teacher | 0.0187 | 1 |
| LIBERO-40 | strict int16 | 0.0189 | 0.9999 |
| LIBERO-40 | W8A16 | 0.0319 | 0.9859 |
| LIBERO-90 | FP teacher | 0.1182 | 1 |
| LIBERO-90 | strict int16 | 0.1184 | 0.9932 |
| LIBERO-90 | W8A16 | 0.1228 | 0.9674 |

## Running and evaluating

Serve a model (blocks; port 8000):

```bash
python scripts/serve_int_sim_policy.py --load outputs/models/w8a16/model.pt        # a shipped payload
python scripts/serve_int_sim_policy.py --variant strict                            # rebuild + serve
python scripts/serve_policy.py --env LIBERO                                        # the FP teacher
```

Then run the LIBERO client in a second terminal (needs `LIBERO_DOCKER=1 ./setup.sh` once):

```bash
CLIENT_ARGS="--args.task-suite-name libero_90 --args.num-trials-per-task 2" \
    docker compose -f examples/libero/compose.yml up --no-deps runtime
```

The client prints `Total success rate:` at the end.

For a parallel LIBERO-90 eval over several GPUs (one server and one client shard per GPU, then aggregated), run
`scripts/run_parallel_libero_eval.sh`. Its header lists the arguments. `scripts/aggregate_libero_logs.py` sums
the shard logs.

### Using a payload from Python

```python
from openpi.full_graph_quant.int_sim.export import load_int_graph, policy_from_int_graph
model, meta = load_int_graph("outputs/models/w8a16/model.pt", device="cuda")      # the bare model
policy, meta = policy_from_int_graph("outputs/models/w8a16/model.pt", device="cuda")  # + LIBERO transforms
```

To get the weights as an ordinary float checkpoint (dequantized `weight_q * weight_scale`, the
`outputs/teacher_pytorch/` layout), run `python scripts/export_float_weights.py --model strict --verify`.

## Known traps

* **Source `env.sh` first.** It sets `OPENPI_ROOT`, which tells the code where `outputs/` is. It also keeps the
  tools and caches inside the checkout. `OPENPI_DATA_HOME=.cache/openpi` is where the tokenizer must be.
* **The transformers patch.** openpi replaces Gemma / SigLIP / PaliGemma modules inside the installed
  `transformers`. `setup.sh` copies them and asserts it. Reinstalling `transformers` by hand undoes it: re-run `./setup.sh`.
* **`--no-deps` on the LIBERO client.** Without it, compose starts its own unquantized server, and you evaluate the
  wrong model.
* **Payloads need openpi to unpickle.** `model.pt` holds the integer tensors plus the module structure. Load it with
  `load_int_graph` from this repo, not a bare `torch.load` in another environment. `calibration_64_v2.pt` is the
  same: it pickles openpi `Observation`s.
* **Payloads still read the teacher's norm stats.** `policy_from_int_graph` takes them from
  `outputs/teacher_pytorch/assets/`, so keep the teacher even if you only serve a payload.
* **LIBERO-90 is noisy.** 180 episodes give about ±3.4 pp. Differences under ~5 pp are not significant, and the
  per-task results are bimodal: most tasks are solved 2/2 or 0/2.
* **CPU builds are slow.** The ReSpin and calibration passes take about an hour on 20 cores for strict int16 and
  longer for W8A16. Prefer a GPU, or download the payloads.
* **`serve_int_sim_policy.py --variant hybrid` is legacy and broken.** It reads a precision map from a deleted
  output (`outputs/pi05_libero_w16_mixed/sanity.json`). Use `scripts/serve_hybrid_v2_policy.py` for the hybrid.
* **PyPI blocked?** The default setup does not use pypi.org. Only `PACKAGES=pypi` does; behind a mirror, set
  `UV_DEFAULT_INDEX=...` for it.

---

## Pruned + distilled champion details

I experimented with our base model (fine-tuned pi0.5) by pruning less relevant transformer layers from SigLIP, Gemma, and the action expert, and healed it with distillation. Our calibration set was LIBERO-40.
Utilized a metric to identify block importance of each of the transformer blocks, then merged less relevant blocks with their previous layers. We used a demotion process to iterate through the model multiple times to "layer-collapse" the least important block. Then, we healed with distillation using guidance over the block's outputs and KV cache.

More information in the [Pruned+Distilled model Methodology](#pruneddistilled-model-methodology) section below.

The champion's weights are **not shipped** (the release covers the quantized models). The commands below rebuild it; healing needs a GPU and the LIBERO-40 dataset. It was saved as `outputs/candidates/FR5-7-12-it/`.

| | champion | FP teacher |
|---|---|---|
| LIBERO-10, 500 episodes | **93.6%** | 92.4% |
| LIBERO-90 | **28.4%** | 28.2% |
| latency per call | **123.5 ms** | **−29%** vs teacher |

Beats the teacher while running 29% faster, at full float precision. Three of the 18
Gemma VLM decoder layers are gone (5, 7, 12).

### Replication (scripts to walk through the demotion process):

```bash
# 1. which blocks are redundant
.venv/bin/python -m openpi.pruning.bi_probe --ckpt outputs/teacher_pytorch --label pi05_libero

# 2. search candidates, gated on action-output cosine
.venv/bin/python -m openpi.pruning.gen_candidates --t-grid 0.92,0.90 --gate action --out cands.json

# 3. heal one candidate. --merges is "base:removed"; the champion was reached iteratively,
#    each round distilling on top of the previous round's checkpoint.
.venv/bin/python -m openpi.pruning.distill_candidate --merges "4:5" --steps 3000 \
    --batch-size 6 --lr 2e-5 --warmup 100 --tau 1.0 \
    --base-checkpoint outputs/candidates/FR7-12/checkpoint \
    --out-dir outputs/candidates/FR5-7-12-it

# 4. component latency
.venv/bin/python -m openpi.pruning.profile_model --ckpt outputs/candidates/FR5-7-12-it/checkpoint
```

The exact recipe that produced the champion is in
`outputs/candidates/FR5-7-12-it/candidate.json` 

Serve it like any pi0.5 checkpoint:

```bash
.venv/bin/python scripts/serve_policy.py --env LIBERO \
    policy:checkpoint --policy.config pi05_libero \
    --policy.dir outputs/candidates/FR5-7-12-it/checkpoint
```

---

## JAX profiling the original model

The JAX implementation in `src/openpi/models/pi0.py` is annotated so an xprof trace can split by the main components of pi0.5- SigLIP, Gemma, and the action expert.

To profile, add the trace back around the serve call in `scripts/serve_policy.py`:

```python
jax.profiler.start_trace("/tmp/profile-data")
try:
    server.serve_forever()
finally:
    jax.profiler.stop_trace()      # only flushes on SIGINT, not SIGTERM
```

Then run the server and a client against it:

```bash
.venv/bin/python scripts/serve_policy.py --env LIBERO
.venv/bin/python examples/simple_client/main.py --env LIBERO
```

`simple_client` feeds randomized tensors with the prompt "do something", so no robot or
dataset is needed to get a trace.

The trace is written only when `stop_trace()` runs, so **send SIGINT directly to the Python
process** — `docker compose down` removes the container with the trace, and Ctrl+C on
`docker compose up` sends SIGTERM, which does not trigger the `finally`:

```bash
SERVER=libero-openpi_server-1
docker exec $SERVER kill -2 $(docker exec $SERVER pgrep -f serve_policy.py)
docker cp $SERVER:/tmp/profile-data ./profile-data
xprof --port 8791 ./profile-data      # 'Trace View' in the left menu
```

For PyTorch component timings instead, `pruning/profile_model.py` mirrors the same three
regions with `torch.profiler` and writes a Perfetto trace.

---

## Quantized model details

Both models quantized per tensor. 

Caveat: model was simulated in floating point because of hardware restrictions (no int tensor cores), so model weights are integers, but during GEMMS, are casted to floats. Everything else is executed as real integer arithmetic. Obviously in the RAP1, all of these processes can be executed on the integer tensor cores without reservation.

Also, certain operations had to be accumulated to int32/int64 accumulation.
For more information/certainty, `int_sim/audit.py` verifies every recorded runtime tensor is integer and on-grid.

**What is not integer**
1. Preprocessing.
Images arrive as uint8 0–255, get converted to float [−1, 1] by one fixed affine (x/255*2−1 in model.py:118) because that's SigLIP was trained on normalized images. We keep this "preprocessing", and quantize the model back to int16 by the patch conv
2. Convert the final action vector to float for the robot to use.
3. GEMMS (covered above).

**Workarounds for Quantization**

1. Attention mask. Usually masked pre-softmax by setting values to −inf, but
   we can't do that in a quantized model. Setting them to −32768 and multiplying by the scale
   gives you 0.01, not 0, which adds up. So we set them to 0 manually.
2. Norms use the hardware sqrt and per-element divide (`int_norms.py`): sum of squares in
   int64, one sqrt per row for the denominator (LayerNorm also takes the mean first), one
   divide per element onto a Q30 grid. No Newton iteration.
3. Softmax uses the hardware exp and integer divide (`int_softmax.py`): `exp` of the
   max-subtracted int32 logits onto a 2^-16 grid, an integer row sum, then `w·qmax / Σw`
   through the divider. No polynomial, no reciprocal.
4. GELU → 65k-entry int16 LUT (`int_gelu.py`). Need in INT16 for accuracy.
5. RoPE cos/sin → int16 LUT (`int_rope.py`). Not a Newton-esque approximation: precision
   demand is high, and the values depend only on position, so it's a constant table.
6. Dyadic requantization (`requant.py`). Every rescale becomes
   `(x*m) >> n`, so it can be represented with an integer multiply and a shift.
7. Softmax grid 1/255 → 1/65535. Keep this at int32 for precision, which drastically affects performance.
8. Euler → Q16.16 with `log2(num_steps)` guard bits, so `x += dt·v` is an exact integer
   subtract. This is why `num_steps` must be a power of two.
9. Timestep conditioning → 8-entry int16 table (`int_boundary.py`). Flow time takes only 8
   values, so sinusoid→MLP→SiLU collapses to a lookup.
10. Stray float multiplies folded away. For example, `×√dim` into `embed_scale`; norm `γ` into the
    per-channel dyadic multiplier, `β` onto the output grid.
11. Outliers → ReSpin (`omni_respin_w8a8/respinquant.py`). A PCA rotation fused into the
    weights before quantizing. Applied/folder into the FP weights, so free at inference.
12. Per-head scales.
13. Norms stay int16 in both the int16 and hybrid models.
14. Tiled attention has no probability grid. The row denominator isn't known until the last
    tile, so it carries raw I-BERT mantissas and normalizes once at the end. Only the
    perchannel variants use it.

## Quantized attention details

### Attention precision path

Both models run the exact same attention. The only difference is the layers feeding into it.

- **q/k/v/o projections** — int16 model: `int16`. hybrid: `int8`. ← the only difference
- **Q, K, V** — `int16` (per-head scales)
- **QK^T** — float matmul over int values
- **logits** — `int16`
- **softmax exp** — 16-bit fraction grid (`2^-16`)
- **probabilities** — `1/65535` grid
- **P·V** — float matmul over int values

### One attention path, shared by both models

`strict int16` and `hybrid` are both `int_sim` graphs built with `swap_attn=True` and
`default_precision="w16a16"`, so they run identical attention code at identical width.
The hybrid's 8-bit map reaches the q/k/v/o projections, but never the attention core (any of
the operations in `(softmax(QK^T))V`). The core stays **int16** in both models because high precision is pretty critical to performance here. Turning all of attention to solely int8 gave us almost 0% accuracy on LIBERO-90.
The int32 and int64 that appear inside the softmax are accumulator widths, not a precision choice: int32 for the max-subtract, int64 for the exp weights, the row sum and the divide.

**Attention code**

**`src/openpi/full_graph_quant/int_sim/int_attention.py`** (463 lines)

| lines | |
|---|---|
| **57–165** | `integer_attention` — the core: QK^T → integer softmax → P·V |
| 168–199 | `enable_attn_calibration`, `freeze_attn_scales` — per-head scales, keyed `(H, head_dim)` because the ViT and the VLM/expert have different head geometries |
| 202–218 | `_update_amax` — running per-head absmax during calibration |
| **221–315** | `integer_eager_attention_forward` — the dual-stream VLM + action-expert path |
| 318–364 | `patch_dual_stream_integer_attention` / `unpatch` — patches **both** namespaces |
| **367–463** | `BridgedIntSiglipAttention` — the ViT's attention |
| 41–54 | `_qmax`, `_per_head_amax`, `_quantize_per_head` |

Supporting kernels: **`int_softmax.py`** — `exp_q16`, `int_normalize`, `int_softmax`,
`dequant_probs`. **`int_flash.py`** — `integer_flash_attention` 141–281,
`_zero_blocked` 110–126, `_corr_fixed` 129–138.

Install and lifecycle in **`graph_builder.py`**: SigLIP attention swapped at **792** and
**851**, dual-stream patched at **860**, calibration armed at **942**, scales frozen at
**962**.

### How we know everything is actually quantized

We have an audit file to confirm:
**`int_sim/audit.py`** uses a runtime tracer, which hooks onto every tensor.

With `audit.enable()`(64–67), kernels record evidence as they execute:

- `record_int` (75–90) asserts a tensor's dtype is integer and its absmax does not exceed
  the declared `qmax` — flagging `non_integer_dtype` and `overflow`.
- `record_grid` (93–108) takes a float carrier and its declared scale, computes
  `x/scale`, and measures `|g − round(g)|`. A value genuinely on an integer grid gives
  **exactly 0**; anything that drifted off-grid shows up as a residual.

Attention reports at four stages: `int_attention.py:106–108` (`q_int`, `k_int`, `v_int`),
`:136` (`logits_int16`, qmax 32767), `:157` (`softmax_probs_uint`), and `:160`, which
grid-checks the dequantized probabilities against `1/(2^prob_bits − 1)`.

`runtime_report` (157–191) fails on any non-integer dtype, any overflow, or any grid
residual above `grid_tol` (1e-2), and additionally fails if **zero** sites were recorded.

**The measured result.** `strict_sanity.py` runs the audit in fp32 (165–170). bf16 cannot
round-trip int16 grids, so the check is only meaningful there. Writes
`outputs/pi05_libero_w16a16_strict/audit.json`. Last run (2026-09-16):

- **0 static violations**, all 7 patches installed
- **1502 runtime sites** recorded, **0 failures**
- corr vs the FP teacher **0.999973**
- worst grid residual **0.00195**, five times under the 1e-2 tolerance

Every one of the 27 attention probability grids is 0.0. The only nonzero
residuals are the two embedding dequant checks, and they are an artifact of the check
itself: `0.001953125 = 2⁻⁹ = 32767 × 2⁻²⁴`, exactly one fp32 ulp at full int16 code
magnitude. The audit divides a float carrier by its scale and compares to the nearest
integer, and fp32 cannot round-trip a 2¹⁵ code exactly. Nothing is off-grid.

```bash
.venv/bin/python -m openpi.full_graph_quant.int_sim.strict_sanity
```

### Pruned+Distilled model Methodology

1. **Block-importance probe** (`pruning/bi_probe.py`): Our metric to evaluate how important a transformer layer is is Block importance, which uses cosine similarity: `BI_i = 1 − E[cos(h_in, h_out)]` per VLM block on a fixed LIBERO calibration set, to find redundant depth. Our goal is to layer collapse the least important block into its' previous layer.
2. **LaCo RDSC collapse** (`pruning/surgery.py`); Layer Collapse is a technique that merges layers into a base layer as per
   LaCo Eq. 1. (in the paper). Merged blocks are neutralized in place, not deleted: the VLM and the
   frozen 18-layer action expert are depth-locked by the fused attention, so the block stays
   and its residual contribution is zeroed while its k/v projections keep serving the expert.
3. **Candidate search** (`pruning/gen_candidates.py`). We then go through the model again to search for the next least-important layer. We repeat this process till the cosine similarity exceeds a threshold.
4. **Distillation healing** (`pruning/distill_candidate.py`). Pure distillation, no
   ground-truth term: forward KL on text logits at valid prefix positions plus FitNets
   hidden-state hints at slot boundaries, `alpha = (L_logits/L_is).detach()`. This is prefix-only, so
   the action expert never runs during healing, which is what restores the exact K/V stream
   it consumes at inference. **3000 steps, batch 6, lr 2e-5, ~112 min on one A10G.**

Only ≤4 blocks are trainable at once: fp32 optimizer state is the binding allocation, and
bf16 AdamW at lr ≤ 2e-5 rounds 80–90% of updates to zero, so fp32 masters are non-negotiable.


## Flags

Defaults are what the shipped models were built and measured with. Two carry real
constraints: `--num-steps` must be a power of two (the integer Euler's `dt = −1/2^k` is a
shift), and `--qk-mode fold` is the device path.

**`serve_int_sim_policy.py`** — strict int16 and hybrid

- `--variant` (default `strict`) — `strict` is full W16A16, `hybrid` adds the M7 W8A8 map on
  top. Both carry the strict glue.
- `--num-steps` (default `8`) — flow-matching steps. Must be a power of two.
- `--n-calib` (default `8`) — calibration forwards used to freeze activation scales.
- `--port` (default `8000`) — websocket port the LIBERO client connects to.
- `--smoke` — build, calibrate, run one inference, exit. No server.
- `--export PATH` — write a self-contained int payload and exit.

**`serve_hybrid_v2_policy.py`** — hybrid's own entry point

- `--n-calib` (default `64`) — calibration forwards.
- `--no-mse` — disable MSE-optimal weight clipping, fall back to abs-max.
- `--tag` (default `eval_p2`) — label written into the mission `STATUS.log`.
- `--port`, `--smoke`, `--export` — same as above.

**`serve_perchannel_policy.py`** — the three experimental per-channel variants

- `--variant` (default `int16_perchannel`) — also `int8_perchannel`, `hybrid_perchannel`.
- `--tile` (default `128`) — K/V tile width for the per-channel attention kernel. The output
  must not depend on it.
- `--prob-clip` (default `absmax`) — how the softmax grid ceiling is chosen. `absmax` is the
  analytic 1.0; `asym` is a calibrated zero-shift grid minimizing P-weighted MSE; `mse` is
  inert and kept only for comparison.
- `--qk-mode` (default `exact`) — `exact` applies the per-head_dim scale inside the QK^T
  reduction; `fold` folds it into K's codes so a single integer matmul works. `fold` is the
  device-realizable path and agrees with `exact` at corr 0.999998.
- `--n-calib` (default `16`), `--num-steps` (default `8`) — as above.
- `--no-respin` — skip the ReSpin rotation. The only way to build without it.
- `--no-mse-weight-clip` — abs-max weight scales instead of MSE-optimal.
- `--export`, `--port`, `--device` — as above.

**`serve_policy.py`** — the FP bf16 teacher, and any pi0.5 checkpoint

- `--env` (default `LIBERO`) — the only environment this fork keeps.
- `--policy.dir` — serve any checkpoint directory, e.g. the prune/distill champion.
- `--default-prompt` — used when the request has no `prompt` key.
- `--record` — wrap the policy in `PolicyRecorder`.

**`model_check.py`** — latency and bit-exact goldens

- `--model` — `teacher`, `strict`, `hybrid`, `hybrid_v2`, or one of the three `*_perchannel`.
- `--mode` — `latency` warms up and times `policy.infer`; `capture` and `verify` handle the
  goldens.
- `--golden PATH` — required for capture and verify.
- `--repeats` (default `10`) — timed iterations.

**`export_float_weights.py`** — dequantized weights as a stock checkpoint

- `--model` — `strict` or `hybrid`.
- `--out` (default `outputs/float_weights/<name>/`).
- `--verify` — measure the written checkpoint against the real quantized model.


## Layout

```
src/openpi/full_graph_quant/
  int_sim/         the integer kernel set: linear, conv, embedding, norms, softmax, gelu,
                   rope, residual, euler, plus graph_builder (the swap engine), calib,
                   export, audit. int_flash.py is a tiled alternative, off by default
  hybrid_v2/       width assignment only; runs on int_sim's kernels
  perchannel/      per-channel granularity variant, own attention core
  descent/         build_w8a8_precision_map — the surviving piece of the M7 width search
  fp_model.py      loads and drives the FP teacher; the prelude to every build
src/openpi/omni_respin_w8a8/   ReSpin: a float rotation fused into the weights BEFORE
                               quantization (the package name is vestigial — it contains no
                               quantization code)
src/openpi/pruning/            LaCo prune + distill pipeline
scripts/                       serve_*, model_check, export_float_weights, compute_norm_stats
examples/libero/               the eval client (Docker) + compose.yml
examples/simple_client/        random-input client, for profiling
reproduce.sh                   the one entry point: setup.sh, then scripts/verify_models.py
setup.sh, env.sh                one-shot setup; per-shell environment
conda-linux-64.txt, source-packages.txt   the exact packages setup.sh installs
outputs/teacher_pytorch/       the FP bf16 teacher — every build loads this
outputs/calibration_64_v2.pt   the calibration set (LIBERO-40, 64 samples, 30 tasks)
outputs/models/<name>/model.pt  the quantized payloads (strict_int16, w8a16)
reference/verify_actions.json   reference actions for verify_models.py
checksums/SHA256SUMS           sha256 of every downloaded file
```

Calibration sets every activation scale by **running absolute maximum**, and ReSpin derives
a PCA rotation from the same data that is fused into the weights — so the calibration file
is part of the model, not a build detail. Both loaders name it explicitly; there is no
fallback. The pool (LIBERO-40) is disjoint from the LIBERO-90 eval suite.

```bash
.venv/bin/python -m pytest src/openpi/full_graph_quant src/openpi/omni_respin_w8a8 -q   # 214 tests, ~10 s
```

`docs/rap1_blueprint.md` is the original quantization plan and `docs/rap1_progress_log.md`
the milestone-by-milestone record — every measurement, including the ones whose artifacts
were deleted. `docs/{docker,norm_stats,remote_inference}.md` are the upstream operational
notes that still apply.

---