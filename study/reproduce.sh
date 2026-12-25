#!/usr/bin/env bash
# Run from a patched checkout. Never reuse previously generated data.
set -euo pipefail
split="$1"
out="$2"
test -f "$split"
test ! -e "$out" || { echo "Supply a fresh output directory" >&2; exit 2; }
test -z "$(python -c 'import sys; print("optimized" if not __debug__ else "")')" || exit 3
export OPENBLAS_NUM_THREADS=1
mkdir -p "$out"/{work,results}
base="$out/work"
python study/index_reference.py "$split" "$base/index.json"
for seed in 20260528 20260529 20260530 20260531 20260601; do
  python scripts/make_random_sub_baseline.py --train-csv "$split" --train-limit 3000 --count 64 --seed "$seed" --out-dir "$base/$seed"
  python study/score.py "$split" "$base" "$seed"
done
python study/analyze.py "$split" "$base" "$out/results"
python study/alloy.py "$base" "$out/results"
python scripts/evaluate_cif_quality.py --cif_dir "$base/20260528" --out_json "$base/q.json" --out_csv "$base/q.csv"
for n in 3000 0; do
  python scripts/crystalgen_benchmark.py --exp_name random_sub_mp20_baseline --dataset mp_20 \
    --cif_dir "$base/20260528" --quality_json "$base/q.json" --quality_csv "$base/q.csv" \
    --train_csv "$split" --out_dir "$base/legacy$n" --train_limit "$n"
  cp "$base/legacy$n/summary.json" "$out/results/cli_$n.json"
done
STUDY_RESULTS="$out/results" python study/test_study.py
python study/plot.py "$out/results" "$out/diagnostics.svg"
