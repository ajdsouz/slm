
#!/usr/bin/env bash

set -euo pipefail

ROOT=/workspace
REPO="$ROOT/slm"
BASELINE="$ROOT/baseline-20261202"

CONFIG_NAME="${1:-heads-4}"
STOP_AFTER="${2:-1000}"

CONFIG="$REPO/configs/$CONFIG_NAME.json"
DATA="$BASELINE/data"
OUTPUT="$ROOT/runs/$CONFIG_NAME"

export PATH="$HOME/.local/bin:$PATH"
export HF_HOME="$ROOT/hf-cache"
export UV_PROJECT_ENVIRONMENT=/opt/slm-venv
export UV_CACHE_DIR=/opt/uv-cache
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1

cd "$REPO"

mkdir -p "$ROOT/logs"

ARGS=(
    --config "$CONFIG"
    --data-dir "$DATA"
    --output-dir "$OUTPUT"
    --stop-after "$STOP_AFTER"
    --threads 4
)

if [[ -f "$OUTPUT/latest.pt" ]]; then
    ARGS+=(--resume "$OUTPUT/latest.pt")
fi

uv run --no-sync python -m slm.train \
    "${ARGS[@]}" \
    2>&1 | tee -a "$ROOT/logs/$CONFIG_NAME.log"
