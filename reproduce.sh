#!/usr/bin/env bash
# From a fresh clone to verified models, in one command:
#
#   ./reproduce.sh                  (extra arguments go to scripts/verify_models.py, e.g. --device cpu)
#
# It runs setup.sh (environment, weights and data; it asks for a Hugging Face token if this machine has none
# with access), then loads and runs every shipped model and scores it against the FP teacher and the reference.
# Exit code 0 means every model passed. Safe to re-run: finished setup steps are skipped.
#
# Needs: Linux x86_64 (glibc 2.28+) with bash, curl and tar; network (github.com, conda-forge, huggingface.co);
# 45 GB of free disk; 32 GB of RAM. A GPU is used when one is free; without one the check takes about 15 minutes.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"
STEP="starting"
trap 'code=$?; [ "$code" = 0 ] || printf "\nFAILED during: %s  (exit code %s)\n" "$STEP" "$code" >&2' EXIT

need=2
[ -d .venv ] || need=$((need + 17))
[ -f outputs/teacher_pytorch/model.safetensors ] || need=$((need + 24))
free="$(df -Pk . | awk 'NR==2 {print int($4 / 1048576)}')"
if [ "$free" -lt "$need" ]; then
    echo "ERROR: this run needs about $need GB of free disk in $ROOT; $free GB is available" >&2
    exit 1
fi

STEP="setup"
bash "$ROOT/setup.sh"

STEP="verify_models.py"
printf '\n==== verify every shipped model (scripts/verify_models.py)\n'
# shellcheck source=env.sh
source "$ROOT/env.sh"
python scripts/verify_models.py "$@" 2>&1 | grep --line-buffered -E "verify_models: (====|GPU|[a-z0-9_]+: \{)|^model |^teacher |^strict_int16 |^w8a16 |ALL PASS|SOME CHECKS FAILED|Error|Traceback"
printf '\nPASS: every model loaded, ran and met its correlation floor. Details: outputs/verify/\n'
printf 'Next, all three models on recorded LIBERO-40 and LIBERO-90 demonstrations (downloads about 2 GB):\n'
printf '    source env.sh && python scripts/eval_libero_dataset.py\n'
