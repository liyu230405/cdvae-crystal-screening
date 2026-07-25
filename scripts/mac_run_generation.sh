#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 1 ]]; then
  echo "Usage: $0 /absolute/path/to/cdvae-generation-checkpoint-dir [label]" >&2
  echo "The checkpoint dir must contain hparams.yaml, lattice_scaler.pt, prop_scaler.pt, and a CDVAE *.ckpt." >&2
  exit 2
fi

MODEL_PATH="$1"
LABEL="${2:-mac_gen}"

python scripts/evaluate.py \
  --model_path "$MODEL_PATH" \
  --tasks gen \
  --num_batches_to_samples 1 \
  --batch_size 16 \
  --num_evals 1 \
  --n_step_each 10 \
  --disable_bar True \
  --label "$LABEL"

python scripts/export_eval_to_cif.py \
  --eval_pt "$MODEL_PATH/eval_gen_${LABEL}.pt" \
  --out_dir generated_crystals/"$LABEL"

