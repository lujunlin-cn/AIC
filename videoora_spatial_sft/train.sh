#!/usr/bin/env bash
set -euo pipefail
if [ "$#" -ne 3 ]; then
  echo "Usage: $0 MODEL_DIR PUBLIC_DATA_ROOT OUTPUT_ROOT" >&2
  exit 2
fi
CODE=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
MODEL_ENV=${VIDEOORA_MODEL_ENV:-"$CODE/../AIC-2026-85069695-模型文件与运行环境"}
export VIDEOORA_ADAPTER_ROOT=${VIDEOORA_ADAPTER_ROOT:-"$MODEL_ENV/adapters"}
PYTHON=${PYTHON:-python}
MODEL_DIR=$1
DATA_ROOT=$2
OUT=$3
mkdir -p "$OUT"

export VIDEOORA_REFERENCE_PORTRAIT="${VIDEOORA_REFERENCE_PORTRAIT:-$MODEL_ENV/training_reference/portrait}"
timeout --signal=TERM --kill-after=3m 11h50m "$PYTHON" "$CODE/train_full.py" \
  --arm a --model "$MODEL_DIR" --data-root "$DATA_ROOT" --out "$OUT/arm_a" \
  --batch 8 --steps 1400 --seed 20261023 --no-cpu-offload --no-grad-ckpt --verify-base
timeout --signal=TERM --kill-after=3m 11h50m "$PYTHON" "$CODE/train_full.py" \
  --arm b --model "$MODEL_DIR" --data-root "$DATA_ROOT" --out "$OUT/arm_b" \
  --batch 8 --steps 1400 --seed 20261023 --no-cpu-offload --no-grad-ckpt --verify-base
