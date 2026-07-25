#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 3 ]]; then
  echo "Usage: $0 EXP_NAME DATASET MAX_STEPS [TRAIN_BATCH] [GEN_BATCH] [NUM_BATCHES_TO_SAMPLE] [NUM_WORKERS] [PREPROCESS_WORKERS]" >&2
  echo "Example: $0 rtx4070_perov5_steps5000 perov 5000 256 128 4 4 8" >&2
  exit 2
fi

EXP_NAME="$1"
DATASET="$2"
MAX_STEPS="$3"
TRAIN_BATCH="${4:-256}"
GEN_BATCH="${5:-128}"
NUM_BATCHES_TO_SAMPLE="${6:-4}"
NUM_WORKERS="${7:-4}"
PREPROCESS_WORKERS="${8:-8}"
LEARNING_RATE="${LEARNING_RATE:-0.001}"
# Perov-5 has about 89 optimizer steps per epoch at batch size 128. Keep
# max_epochs safely above max_steps so long runs stop by steps, not epochs.
MAX_EPOCHS="${MAX_EPOCHS:-$((MAX_STEPS / 80 + 100))}"

PROJECT_ROOT="${PROJECT_ROOT:-$(pwd)}"
HYDRA_JOBS="${HYDRA_JOBS:-$PROJECT_ROOT/outputs/hydra}"
WABDB_DIR="${WABDB_DIR:-$PROJECT_ROOT/outputs/wandb}"

export PROJECT_ROOT
export HYDRA_JOBS
export WABDB_DIR
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

mkdir -p "$HYDRA_JOBS" "$WABDB_DIR" "$PROJECT_ROOT/logs" "$PROJECT_ROOT/generated_crystals"

RUN_DATE="$(date +%F)"
RUN_DIR="$HYDRA_JOBS/singlerun/$RUN_DATE/$EXP_NAME"
LOG_FILE="$PROJECT_ROOT/logs/${EXP_NAME}.train.log"
STATUS_FILE="$PROJECT_ROOT/logs/${EXP_NAME}.status.txt"

{
  echo "exp_name=$EXP_NAME"
  echo "dataset=$DATASET"
  echo "max_steps=$MAX_STEPS"
  echo "max_epochs=$MAX_EPOCHS"
  echo "train_batch=$TRAIN_BATCH"
  echo "gen_batch=$GEN_BATCH"
  echo "num_batches_to_sample=$NUM_BATCHES_TO_SAMPLE"
  echo "num_workers=$NUM_WORKERS"
  echo "preprocess_workers=$PREPROCESS_WORKERS"
  echo "learning_rate=$LEARNING_RATE"
  echo "project_root=$PROJECT_ROOT"
  echo "hydra_jobs=$HYDRA_JOBS"
  echo "run_dir=$RUN_DIR"
  echo "log_file=$LOG_FILE"
  echo "started_at=$(date -Is)"
} > "$STATUS_FILE"

echo "[cdvae] Training starts. Log: $LOG_FILE"

python cdvae/run.py \
  data="$DATASET" \
  expname="$EXP_NAME" \
  train.pl_trainer.gpus=1 \
  +train.pl_trainer.max_steps="$MAX_STEPS" \
  train.pl_trainer.max_epochs="$MAX_EPOCHS" \
  train.model_checkpoints.save_last=True \
  optim.optimizer.lr="$LEARNING_RATE" \
  logging.wandb.mode=offline \
  logging.progress_bar_refresh_rate="${PROGRESS_BAR_REFRESH_RATE:-20}" \
  logging.wandb_watch.log_freq="${WANDB_WATCH_LOG_FREQ:-5000}" \
  data.preprocess_workers="$PREPROCESS_WORKERS" \
  data.datamodule.num_workers.train="$NUM_WORKERS" \
  data.datamodule.num_workers.val="$NUM_WORKERS" \
  data.datamodule.num_workers.test="$NUM_WORKERS" \
  data.datamodule.batch_size.train="$TRAIN_BATCH" \
  data.datamodule.batch_size.val="$GEN_BATCH" \
  data.datamodule.batch_size.test="$GEN_BATCH" \
  2>&1 | tee "$LOG_FILE"

echo "training_finished_at=$(date -Is)" >> "$STATUS_FILE"

if [[ ! -d "$RUN_DIR" ]]; then
  echo "[cdvae] Expected run directory not found: $RUN_DIR" >&2
  exit 1
fi

echo "[cdvae] Training finished. Run dir: $RUN_DIR"
echo "[cdvae] Generating samples..."

python scripts/evaluate.py \
  --model_path "$RUN_DIR" \
  --tasks gen \
  --num_batches_to_samples "$NUM_BATCHES_TO_SAMPLE" \
  --batch_size "$GEN_BATCH" \
  --num_evals 1 \
  --n_step_each 10 \
  --disable_bar True \
  --label "${EXP_NAME}_gen" \
  2>&1 | tee "$PROJECT_ROOT/logs/${EXP_NAME}.generation.log"

python scripts/export_eval_to_cif.py \
  --eval_pt "$RUN_DIR/eval_gen_${EXP_NAME}_gen.pt" \
  --out_dir "$PROJECT_ROOT/generated_crystals/${EXP_NAME}_gen" \
  2>&1 | tee "$PROJECT_ROOT/logs/${EXP_NAME}.export_cif.log"

{
  echo "generation_finished_at=$(date -Is)"
  echo "checkpoint_dir=$RUN_DIR"
  echo "eval_pt=$RUN_DIR/eval_gen_${EXP_NAME}_gen.pt"
  echo "cif_dir=$PROJECT_ROOT/generated_crystals/${EXP_NAME}_gen"
} >> "$STATUS_FILE"

echo "[cdvae] Done."
echo "[cdvae] Checkpoint dir: $RUN_DIR"
echo "[cdvae] CIF dir: $PROJECT_ROOT/generated_crystals/${EXP_NAME}_gen"
