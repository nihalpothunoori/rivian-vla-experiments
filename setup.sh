#!/usr/bin/env bash
# One-shot setup on a fresh Linux x86_64 machine:
#
#   git clone git@github.com:nihalpothunoori/rivian-vla-experiments.git && cd rivian-vla-experiments
#   HF_TOKEN=hf_xxx ./setup.sh            # or `huggingface-cli login` beforehand
#
# Steps (each is skipped when already done, so re-running is safe):
#   1. uv (pinned) into .tools/uv, CPython 3.11 into .tools/python
#   2. (LIBERO=1 only) LIBERO simulator source, for closed-loop evals; not needed to build/run/verify models
#   3. .venv from uv.lock (exact versions) + openpi's patched transformers modules
#   4. weights from the HF model repo  -> outputs/teacher_pytorch/, outputs/models/<name>/model.pt
#      data    from the HF dataset repo -> outputs/calibration_64_v2.pt, outputs/rebuild_mission/, outputs/reference_evals/
#      PaliGemma tokenizer             -> .cache/openpi/big_vision/paligemma_tokenizer.model
#   5. sha256 check of every downloaded file (checksums/SHA256SUMS)
#
# Options (environment variables):
#   MODELS="strict_int16 w8a16"   quantized payloads to download (teacher is always downloaded); "" for none
#   SKIP_WEIGHTS=1                 environment only, no downloads
#   LIBERO=1                       fetch the LIBERO simulator source (closed-loop evals only)
#   LIBERO_DOCKER=1                also build the LIBERO simulator client image (needs docker + nvidia toolkit)
#   HF_MODEL_REPO / HF_DATA_REPO   override the Hugging Face repos (defaults below)
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"
UV_VERSION=0.12.18
HF_MODEL_REPO="${HF_MODEL_REPO:-nihalpothunoori/rivian-pi05-quant}"
HF_DATA_REPO="${HF_DATA_REPO:-nihalpothunoori/rivian-pi05-quant-data}"
MODELS="${MODELS-strict_int16 w8a16}"
say() { printf '\n==== %s\n' "$*"; }

# ------------------------------------------------------------------ 1. uv + python
if [ ! -x .tools/uv/uv ]; then
    say "installing uv $UV_VERSION into .tools/uv"
    mkdir -p .tools/uv
    curl -LsSf "https://astral.sh/uv/$UV_VERSION/install.sh" | env UV_INSTALL_DIR="$ROOT/.tools/uv" UV_NO_MODIFY_PATH=1 sh
fi
# shellcheck source=env.sh
source "$ROOT/env.sh"
uv --version

# ------------------------------------------------------------------ 2. LIBERO simulator (opt-in, closed-loop evals only)
if [ "${LIBERO:-0}" = "1" ] || [ "${LIBERO_DOCKER:-0}" = "1" ]; then
    say "LIBERO simulator source (third_party/libero)"
    if [ -d .git ]; then
        git submodule update --init --recursive third_party/libero
    else
        [ -d third_party/libero/.git ] || git clone https://github.com/Lifelong-Robot-Learning/LIBERO.git third_party/libero
        git -C third_party/libero checkout -q f78abd68ee283de9f9be3c8f7e2a9ad60246e95c
    fi
fi

# ------------------------------------------------------------------ 3. python environment
say "python $(cat .python-version) + .venv from uv.lock"
uv python install --no-bin "$(cat .python-version)"   # --no-bin: write nothing outside the checkout
GIT_LFS_SKIP_SMUDGE=1 uv sync --frozen --python "$(cat .python-version)"
say "openpi's patched Gemma / SigLIP / PaliGemma modules -> transformers"
SITE="$(.venv/bin/python -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')"
cp -r src/openpi/models_pytorch/transformers_replace/* "$SITE/transformers/"
.venv/bin/python -c "from transformers.models.siglip import check; assert check.check_whether_transformers_replace_is_installed_correctly(); print('transformers patch OK')"

# ------------------------------------------------------------------ 4. weights + data
if [ "${SKIP_WEIGHTS:-0}" = "1" ]; then
    say "SKIP_WEIGHTS=1: no downloads"; exit 0
fi
if [ -z "${HF_TOKEN:-}" ] && [ -f "$HOME/.cache/huggingface/token" ]; then
    HF_TOKEN="$(cat "$HOME/.cache/huggingface/token")"; export HF_TOKEN
fi
[ -n "${HF_TOKEN:-}" ] || { echo "HF_TOKEN is not set and no saved login: the HF repos are private. Run 'huggingface-cli login' or export HF_TOKEN."; exit 1; }

say "weights from hf.co/$HF_MODEL_REPO and data from hf.co/datasets/$HF_DATA_REPO"
MODELS="$MODELS" HF_MODEL_REPO="$HF_MODEL_REPO" HF_DATA_REPO="$HF_DATA_REPO" .venv/bin/python - <<'PY'
import os
from huggingface_hub import snapshot_download

models = os.environ["MODELS"].split()
allow = ["teacher_pytorch/*", "tokenizer/*", "README.md"] + [f"models/{m}/*" for m in models]
snapshot_download(os.environ["HF_MODEL_REPO"], repo_type="model", local_dir="outputs", allow_patterns=allow)
snapshot_download(os.environ["HF_DATA_REPO"], repo_type="dataset", local_dir="outputs",
                  allow_patterns=["calibration_64_v2.pt", "rebuild_mission/*", "reference_evals/**"])
PY
mkdir -p "$OPENPI_DATA_HOME/big_vision"
cp outputs/tokenizer/paligemma_tokenizer.model "$OPENPI_DATA_HOME/big_vision/paligemma_tokenizer.model"

# ------------------------------------------------------------------ 5. checksums
say "sha256 of downloaded files"
pattern="teacher_pytorch/|tokenizer/|calibration_64_v2|rebuild_mission/"
for m in $MODELS; do pattern="$pattern|models/$m/"; done
( cd outputs && grep -E "$pattern" ../checksums/SHA256SUMS | sha256sum -c - )

# ------------------------------------------------------------------ 6. optional LIBERO client image
if [ "${LIBERO_DOCKER:-0}" = "1" ]; then
    say "building the LIBERO client docker image"
    docker compose -f examples/libero/compose.yml build runtime
fi

say "done. Next:  source env.sh && python scripts/verify_models.py"
