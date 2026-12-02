#!/bin/bash -l
# Edit paths and resources, then submit with sbatch.
# Replace DIR_* in the SBATCH lines too; create the log directory before sbatch.
# Low2: set BIN=low2 and TRAINING_ITERS=500000.

#SBATCH -C gpu
#SBATCH -A desi_g
#SBATCH -q regular
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --time=08:00:00
#SBATCH --job-name=DLA_train_low
#SBATCH --output=DIR_OUTPUT/log/train_low_%j.out
#SBATCH --error=DIR_OUTPUT/log/train_low_%j.err

set -euo pipefail
module load python
conda activate DIR_CONDA_ENV
export PYTHONUNBUFFERED=1

REPO_DIR=DIR_REPO
TRAIN_ROOT=DIR_OUTPUT/retraining
BIN=low1
TRAINING_ITERS=200000

mkdir -p "$TRAIN_ROOT/models/$BIN" "$TRAIN_ROOT/log"
cd "$TRAIN_ROOT/models/$BIN"

srun --ntasks=1 --gpus-per-task=1 --cpu-bind=cores \
  python3 "$REPO_DIR/desidlas/training/training.py" \
  -r "$TRAIN_ROOT/shards/$BIN/*_*.npy" \
  -e "$TRAIN_ROOT/shards/$BIN/*_*.npy" \
  -c "$TRAIN_ROOT/models/$BIN/current" \
  -o "$TRAIN_ROOT/models/$BIN/batch_results.csv" \
  -t 600 -m 4 --split 0.2 \
  --training-iters "$TRAINING_ITERS" --learning-rate 1e-5 --pos-weight 1.0 \
  --use-focal --focal-gamma 2.0 --focal-alpha 0.5 \
  --lr-decay-steps "$TRAINING_ITERS" --lr-warmup-steps 20000 --lr-min-ratio 0.1 \
  --clip-norm 5.0 --coldensity-center 20.5 \
  --offset-loss-weight 0.1 --coldensity-loss-weight 5.0
