# Source before running anything by hand:   source env.sh
# Keeps the tools, caches and downloads inside this checkout -- nothing machine-specific is hardcoded.
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export OPENPI_ROOT="$ROOT"                                # src/openpi/repo_paths.py resolves outputs/ from this

export PATH="$ROOT/.tools/uv:$PATH"                       # uv, only with PACKAGES=pypi ./setup.sh
export UV_CACHE_DIR="${UV_CACHE_DIR:-$ROOT/.cache/uv}"
export UV_PYTHON_INSTALL_DIR="$ROOT/.tools/python"
export UV_PYTHON_PREFERENCE=only-managed
export UV_PROJECT_ENVIRONMENT="$ROOT/.venv"

export OPENPI_DATA_HOME="$ROOT/.cache/openpi"             # PaliGemma tokenizer (setup.sh puts it here)
export TORCH_HOME="$ROOT/.cache/torch"
export TRITON_CACHE_DIR="$ROOT/.cache/triton"
export JAX_COMPILATION_CACHE_DIR="$ROOT/.cache/jax"
export WANDB_MODE=disabled

export PATH="$ROOT/.venv/bin:$PATH"                       # `python` = the project venv
