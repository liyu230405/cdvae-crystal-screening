#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="${PROJECT_ROOT:-$(pwd)}"
TRAIN_BATCH="${TRAIN_BATCH:-32}"
GEN_BATCH="${GEN_BATCH:-16}"
NUM_BATCHES_TO_SAMPLE="${NUM_BATCHES_TO_SAMPLE:-8}"
NUM_WORKERS="${NUM_WORKERS:-8}"
PREPROCESS_WORKERS="${PREPROCESS_WORKERS:-16}"
TRAIN_LIMIT="${TRAIN_LIMIT:-5000}"
LEARNING_RATE="${LEARNING_RATE:-0.0001}"

cd "$PROJECT_ROOT"
mkdir -p logs reports generated_crystals

run_one() {
  local exp="$1"
  local steps="$2"

  local status_file="logs/${exp}.status.txt"
  local benchmark_summary="reports/benchmark_${exp}/summary.json"

  if [[ -f "$status_file" ]] && grep -q '^generation_finished_at=' "$status_file"; then
    echo "[cloud-mp20] Training/generation already complete for $exp"
  else
    echo "[cloud-mp20] Launching $exp ($steps steps)"
    bash scripts/windows_auto_train.sh \
      "$exp" mp_20 "$steps" \
      "$TRAIN_BATCH" "$GEN_BATCH" "$NUM_BATCHES_TO_SAMPLE" \
      "$NUM_WORKERS" "$PREPROCESS_WORKERS"
  fi

  if [[ -f "$benchmark_summary" ]]; then
    echo "[cloud-mp20] Benchmark already complete for $exp"
  else
    echo "[cloud-mp20] Benchmarking $exp"
    DATASET=mp_20 \
    TRAIN_CSV="$PROJECT_ROOT/data/mp_20/train.csv" \
    TRAIN_LIMIT="$TRAIN_LIMIT" \
    bash scripts/run_crystalgen_benchmarks.sh "$exp"
  fi
}

run_one cloud_mp20_steps500 500
run_one cloud_mp20_steps2000 2000
run_one cloud_mp20_steps5000 5000
run_one cloud_mp20_steps20000 20000

echo "[cloud-mp20] Done. Reports are in $PROJECT_ROOT/reports"
