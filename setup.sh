#!/usr/bin/env bash
# Everything this repo needs, on a Linux x86_64 machine that has only bash, curl and tar.
# Safe to re-run: finished steps are skipped. Nothing is written outside this folder.
#
#   ./setup.sh                      (stops and asks for a Hugging Face token if none on this machine has access)
#   HF_TOKEN=hf_xxx ./setup.sh
#
#   1. micromamba (sha256-checked)   -> .tools/micromamba     from github.com
#   2. Python 3.11 + the packages     -> .venv                 from conda-forge (exact builds: conda-linux-64.txt)
#      four source-only packages      -> .venv                 from github.com (source-packages.txt)
#   3. openpi's patched Gemma / SigLIP / PaliGemma modules     -> .venv's transformers
#   4. weights from the HF model repo -> outputs/teacher_pytorch/, outputs/models/<name>/model.pt
#      data from the HF dataset repo  -> outputs/calibration_64_v2.pt, outputs/rebuild_mission/, outputs/reference_evals/
#      PaliGemma tokenizer            -> .cache/openpi/big_vision/paligemma_tokenizer.model
#   5. sha256 check of every downloaded file (checksums/SHA256SUMS)
#
# Options (environment variables):
#   HF_TOKEN=hf_xxx                a token that can read the two private Hugging Face repos
#   HF_MODEL_REPO / HF_DATA_REPO   the Hugging Face repos (defaults below)
#   MODELS="strict_int16 w8a16"    quantized payloads to download (the teacher is always downloaded); "" for none
#   OUTPUTS_FROM=/path/to/outputs  copy the files from a folder that already has them instead of downloading
#   SKIP_WEIGHTS=1                 environment only, no downloads
#   PACKAGES=pypi                  build .venv from pypi.org with uv and uv.lock instead of conda-forge
#   LIBERO=1                       fetch the LIBERO simulator source (closed-loop evals only; needs git)
#   LIBERO_DOCKER=1                also build the LIBERO client image (needs docker + the NVIDIA container toolkit)
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

PACKAGES="${PACKAGES:-conda}"
MAMBA_VERSION=2.10.0-0
MAMBA_SHA256=701f39c06f8e6a670a0e186c8479b9e5c0502a2f0cda6cef65d83bdd2875e8bd
UV_VERSION=0.12.18
HF_MODEL_REPO="${HF_MODEL_REPO:-riviannp/rivian-pi05-quant}"
HF_DATA_REPO="${HF_DATA_REPO:-riviannp/rivian-pi05-quant-data}"
MODELS="${MODELS-strict_int16 w8a16}"

say() { printf '\n==== %s\n' "$*"; }
die() { printf '\nERROR: %s\n' "$*" >&2; exit 1; }
retry() {
    local n
    for n in 1 2 3; do
        "$@" && return 0
        [ "$n" = 3 ] || { echo "  failed; trying again in $((n * 10))s" >&2; sleep $((n * 10)); }
    done
    return 1
}
need_tools() {
    local tool missing=""
    for tool in "$@"; do command -v "$tool" >/dev/null || missing="$missing $tool"; done
    [ -z "$missing" ] || die "missing tools:$missing
  Ubuntu / Debian:  sudo apt-get update && sudo apt-get install -y ca-certificates$missing
  Fedora / RHEL:    sudo dnf install -y$missing"
}

[ "$(uname -s) $(uname -m)" = "Linux x86_64" ] || die "this repo needs Linux x86_64 (this machine is $(uname -s) $(uname -m))"
need_tools curl tar gzip awk sha256sum
case "$PACKAGES" in conda | pypi) ;; *) die "PACKAGES must be conda or pypi (got '$PACKAGES')" ;; esac
unset PYTHONPATH PYTHONHOME VIRTUAL_ENV
# shellcheck source=env.sh
source "$ROOT/env.sh"
mkdir -p .cache

# 1-2. python + packages
PIP=(.venv/bin/python -m pip install --no-deps --no-build-isolation --no-index --no-cache-dir --disable-pip-version-check -q)
install_conda_env() {
    rm -rf .venv
    HOME="$MAMBA_ROOT_PREFIX/home" "$MAMBA" create -y -p "$ROOT/.venv" --file conda-linux-64.txt > .cache/conda-install.log 2>&1
}
install_source_package() {
    local name="$1" sha="$2" url="$3" sub="${4:-.}" dir="$ROOT/.cache/src/$1"
    rm -rf "$dir" && mkdir -p "$dir"
    curl -fsSL -o "$dir.tar.gz" "$url" || return 1
    echo "$sha  $dir.tar.gz" | sha256sum -c --quiet - || die "the $name download does not match its checksum"
    tar -xzf "$dir.tar.gz" -C "$dir" --strip-components=1
    "${PIP[@]}" "$dir/$sub" || die "could not install $name from source (pip's error is above)"
}
if [ "$PACKAGES" = conda ]; then
    glibc="$(getconf GNU_LIBC_VERSION 2>/dev/null | awk '{print $2}')"
    [ -n "$glibc" ] && [ "$(printf '%s\n' 2.28 "$glibc" | sort -V | head -1)" = 2.28 ] \
        || die "the conda-forge packages need glibc 2.28 or newer (Ubuntu 20.04+, Debian 10+, RHEL 8+); this system has ${glibc:-none}"
    export MAMBA_ROOT_PREFIX="$ROOT/.tools/mamba"
    MAMBA="$ROOT/.tools/micromamba"
    mkdir -p "$MAMBA_ROOT_PREFIX/home"
    if [ "$(sha256sum "$MAMBA" 2>/dev/null | cut -d' ' -f1)" != "$MAMBA_SHA256" ]; then
        say "micromamba $MAMBA_VERSION -> .tools/micromamba"
        retry curl -fsSL -o "$MAMBA" \
            "https://github.com/mamba-org/micromamba-releases/releases/download/$MAMBA_VERSION/micromamba-linux-64" \
            || die "could not download micromamba from github.com (curl's error is above)"
        echo "$MAMBA_SHA256  $MAMBA" | sha256sum -c --quiet - || die "the micromamba download does not match its checksum"
        chmod +x "$MAMBA"
    fi
    say "Python + $(grep -c '^https://' conda-linux-64.txt) conda-forge packages -> .venv (about 4 GB to download)"
    lock="$(cat conda-linux-64.txt source-packages.txt | sha256sum | cut -d' ' -f1)"
    if [ "$(cat .venv/.conda-lock 2>/dev/null)" = "$lock" ]; then
        echo "already installed"
    else
        retry install_conda_env || {
            tail -n 15 .cache/conda-install.log >&2
            die "could not install the packages from conda-forge (conda.anaconda.org); the end of the log is above.
  Full log: .cache/conda-install.log"
        }
        HOME="$MAMBA_ROOT_PREFIX/home" "$MAMBA" clean --all --yes > /dev/null 2>&1 || true
        say "source-only packages (source-packages.txt) + this repo"
        while read -r name sha url sub; do
            case "$name" in "" | \#*) continue ;; esac
            echo "$name"
            retry install_source_package "$name" "$sha" "$url" "$sub" || die "could not download $name from github.com"
        done < source-packages.txt
        rm -rf .cache/src
        "${PIP[@]}" -e packages/openpi-client -e . || die "could not install this repo into .venv (pip's error is above)"
        echo "$lock" > .venv/.conda-lock
    fi
else
    [ ! -d .venv/conda-meta ] || rm -rf .venv
    need_tools git
    if [ ! -x .tools/uv/uv ]; then
        say "uv $UV_VERSION -> .tools/uv"
        mkdir -p .tools/uv
        curl -LsSf "https://astral.sh/uv/$UV_VERSION/install.sh" | env UV_INSTALL_DIR="$ROOT/.tools/uv" UV_NO_MODIFY_PATH=1 sh
    fi
    say "python $(cat .python-version) + .venv from uv.lock (pypi.org)"
    uv python install --no-bin "$(cat .python-version)"
    GIT_LFS_SKIP_SMUDGE=1 uv sync --frozen --python "$(cat .python-version)" \
        || die "uv could not build .venv from pypi.org (its error is above). The default route does not use pypi.org:  ./setup.sh"
fi

# LIBERO simulator source (opt-in)
if [ "${LIBERO:-0}" = "1" ] || [ "${LIBERO_DOCKER:-0}" = "1" ]; then
    need_tools git
    say "LIBERO simulator source (third_party/libero)"
    if [ -d .git ]; then
        git submodule update --init --recursive third_party/libero
    else
        [ -d third_party/libero/.git ] || git clone https://github.com/Lifelong-Robot-Learning/LIBERO.git third_party/libero
        git -C third_party/libero checkout -q f78abd68ee283de9f9be3c8f7e2a9ad60246e95c
    fi
fi

# 3. transformers patch
say "openpi's patched Gemma / SigLIP / PaliGemma modules -> transformers"
SITE="$(.venv/bin/python -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')"
cp -r src/openpi/models_pytorch/transformers_replace/* "$SITE/transformers/"
.venv/bin/python -c "from transformers.models.siglip import check; assert check.check_whether_transformers_replace_is_installed_correctly(); print('transformers patch OK')"

# 4. weights + data
if [ "${SKIP_WEIGHTS:-0}" = "1" ]; then
    say "SKIP_WEIGHTS=1: no downloads"; exit 0
fi
pattern="teacher_pytorch/|tokenizer/|calibration_64_v2|rebuild_mission/"
for m in $MODELS; do pattern="$pattern|models/$m/"; done
files_ok() { ( cd outputs 2>/dev/null && grep -E "$pattern" ../checksums/SHA256SUMS | sha256sum -c --quiet - ) > /dev/null 2>&1; }
hf_access() {
    HF_TOKEN="$1" HF_HOME="$ROOT/.cache/huggingface" .venv/bin/python - "$HF_MODEL_REPO" "$HF_DATA_REPO" <<'PY'
import os, sys
from huggingface_hub import HfApi
from huggingface_hub.errors import HfHubHTTPError

api = HfApi(token=os.environ["HF_TOKEN"] or False)
try:
    api.model_info(sys.argv[1])
    api.dataset_info(sys.argv[2])
except HfHubHTTPError as e:
    print(f"  Hugging Face answered HTTP {getattr(e.response, 'status_code', '?')} for {e.response.url if e.response is not None else 'the repo'}")
    sys.exit(1)
except Exception as e:
    print(f"  could not reach huggingface.co: {type(e).__name__}: {e}")
    sys.exit(2)
PY
}
get_token() {
    local candidate f code
    for candidate in "${HF_TOKEN:-}" "$(for f in "${HF_HOME:-$HOME/.cache/huggingface}/token" "$HOME/.cache/huggingface/token"; do [ ! -s "$f" ] || { cat "$f"; break; }; done)" ""; do
        if hf_access "$candidate" > /dev/null 2>&1; then
            HF_TOKEN="$candidate"
            echo "access to $HF_MODEL_REPO and $HF_DATA_REPO: OK"
            return 0
        fi
    done
    echo "These two Hugging Face repos are private, and no token on this machine can read them:"
    echo "    $HF_MODEL_REPO"
    echo "    datasets/$HF_DATA_REPO"
    [ -t 0 ] || die "no Hugging Face token with access. Run again with one:  HF_TOKEN=hf_xxx ./setup.sh"
    echo "Create or copy an access token at https://huggingface.co/settings/tokens (it must be able to read the"
    echo "${HF_MODEL_REPO%%/*} organisation). Setup continues once a token works; Ctrl-C stops it."
    while true; do
        read -rsp "Paste the token (it is not shown), then Enter: " HF_TOKEN; echo
        [ -n "$HF_TOKEN" ] || continue
        code=0; hf_access "$HF_TOKEN" || code=$?
        [ "$code" != 0 ] || { echo "access OK"; return 0; }
        [ "$code" != 2 ] || die "huggingface.co is not reachable from this machine (see above)"
        echo "  That token cannot read the repos. Try another one."
    done
}

say "weights and data -> outputs/"
[ ! -d outputs ] || echo "checking the files already in outputs/ (sha256 of about 20 GB; a minute or two, no progress shown)"
if files_ok; then
    echo "already there, checksums OK"
else
    if [ -z "${OUTPUTS_FROM:-}" ]; then
        say "Hugging Face access"
        get_token
        say "download"
    fi
    if [ -n "${OUTPUTS_FROM:-}" ]; then
        echo "copying from $OUTPUTS_FROM"
        mkdir -p outputs
        for item in teacher_pytorch tokenizer calibration_64_v2.pt rebuild_mission reference_evals; do
            [ ! -e "$OUTPUTS_FROM/$item" ] || cp -a "$OUTPUTS_FROM/$item" outputs/
        done
        for m in $MODELS; do mkdir -p outputs/models && cp -a "$OUTPUTS_FROM/models/$m" outputs/models/; done
    else
        echo "downloading from hf.co/$HF_MODEL_REPO and hf.co/datasets/$HF_DATA_REPO (about 22 GB)"
        HF_TOKEN="$HF_TOKEN" HF_HOME="$ROOT/.cache/huggingface" MODELS="$MODELS" HF_MODEL_REPO="$HF_MODEL_REPO" HF_DATA_REPO="$HF_DATA_REPO" \
            .venv/bin/python - <<'PY' || exit 1
import os, sys
from huggingface_hub import snapshot_download
from huggingface_hub.errors import HfHubHTTPError

models = os.environ["MODELS"].split()
jobs = [
    (os.environ["HF_MODEL_REPO"], "model", ["teacher_pytorch/*", "tokenizer/*", "README.md"] + [f"models/{m}/*" for m in models]),
    (os.environ["HF_DATA_REPO"], "dataset", ["calibration_64_v2.pt", "rebuild_mission/*", "reference_evals/**"]),
]
for repo, kind, allow in jobs:
    try:
        snapshot_download(repo, repo_type=kind, local_dir="outputs", allow_patterns=allow)
    except HfHubHTTPError as e:
        code = getattr(e.response, "status_code", None)
        print(f"\nERROR: Hugging Face refused the {kind} repo {repo} (HTTP {code}).", file=sys.stderr)
        print("  Either the repo name is wrong, or this token cannot read it.", file=sys.stderr)
        print("  Use a token with read access to that repo's organisation:  HF_TOKEN=hf_xxx ./setup.sh", file=sys.stderr)
        print("  Another repo name:  HF_MODEL_REPO=... HF_DATA_REPO=... ./setup.sh", file=sys.stderr)
        sys.exit(1)
PY
    fi
    say "sha256 of the files"
    ( cd outputs && grep -E "$pattern" ../checksums/SHA256SUMS | sha256sum -c - ) || die "a file in outputs/ does not match checksums/SHA256SUMS"
fi
mkdir -p "$OPENPI_DATA_HOME/big_vision"
cp outputs/tokenizer/paligemma_tokenizer.model "$OPENPI_DATA_HOME/big_vision/paligemma_tokenizer.model"

if [ "${LIBERO_DOCKER:-0}" = "1" ]; then
    say "building the LIBERO client docker image"
    docker compose -f examples/libero/compose.yml build runtime
fi

say "done. Next:  source env.sh && python scripts/verify_models.py"
