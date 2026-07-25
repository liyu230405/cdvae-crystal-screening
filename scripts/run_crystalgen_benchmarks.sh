#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 1 ]]; then
  echo "Usage: $0 EXP_NAME [EXP_NAME ...]" >&2
  echo "Example: $0 rtx4070_perov5_steps500_v2 rtx4070_perov5_steps5000" >&2
  exit 2
fi

PROJECT_ROOT="${PROJECT_ROOT:-$(cd "$(dirname "$0")/.." && pwd)}"
DATASET="${DATASET:-perov}"
TRAIN_CSV="${TRAIN_CSV:-$PROJECT_ROOT/data/perov_5/train.csv}"
TRAIN_LIMIT="${TRAIN_LIMIT:-2000}"

cd "$PROJECT_ROOT"
mkdir -p reports

for exp in "$@"; do
  cif_dir="generated_crystals/${exp}_gen"
  quality_json="reports/${exp}_cif_quality.json"
  quality_csv="reports/${exp}_cif_quality.csv"
  out_dir="reports/benchmark_${exp}"

  if [[ ! -d "$cif_dir" ]]; then
    echo "[benchmark] missing cif dir: $cif_dir" >&2
    continue
  fi

  if [[ ! -f "$quality_json" || ! -f "$quality_csv" ]]; then
    echo "[benchmark] quality: $exp"
    python scripts/evaluate_cif_quality.py \
      --cif_dir "$cif_dir" \
      --out_json "$quality_json" \
      --out_csv "$quality_csv" >/dev/null
  fi

  echo "[benchmark] crystalgen: $exp"
  python scripts/crystalgen_benchmark.py \
    --exp_name "$exp" \
    --dataset "$DATASET" \
    --cif_dir "$cif_dir" \
    --quality_json "$quality_json" \
    --quality_csv "$quality_csv" \
    --train_csv "$TRAIN_CSV" \
    --out_dir "$out_dir" \
    --train_limit "$TRAIN_LIMIT" >/dev/null
done

python - "$@" <<'PY'
import json
import sys
from pathlib import Path

print("| Experiment | CIFs | Valid | Strict valid | Unique struct | Novel struct | VUN | Strict VUN | Formula entropy |")
print("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
for exp in sys.argv[1:]:
    path = Path("reports") / f"benchmark_{exp}" / "summary.json"
    if not path.exists():
        continue
    d = json.loads(path.read_text())
    print(
        f"| {exp} | {d['total']} | {d['valid_rate']:.2%} | "
        f"{d['strict_valid_min_distance_ge_1a_rate']:.2%} | "
        f"{d['unique_structure_rate_among_valid']:.2%} | "
        f"{d['novel_structure_rate_among_valid']:.2%} | "
        f"{d['vun_rate']:.2%} | {d['strict_vun_rate']:.2%} | "
        f"{d['formula_entropy']:.3f} |"
    )
PY
