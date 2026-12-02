#!/usr/bin/env bash
set -euo pipefail
if [ "$#" -lt 2 ] || [ "$#" -gt 3 ]; then
  echo "Usage: $0 LIVE_DATASET_ROOT OUTPUT_DATA_ROOT [WORKERS]" >&2
  exit 2
fi
CODE=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
PYTHON=${PYTHON:-python}
WORKERS=${3:-24}
"$PYTHON" "$CODE/build_live_data.py" --dataset-root "$1" \
  --legacy-train "${VIDEOORA_LEGACY_TRAIN:-$CODE/data/legacy_train_a.json}" --out "$2" --workers "$WORKERS"
"$PYTHON" "$CODE/make_schedule.py" --data-root "$2"
