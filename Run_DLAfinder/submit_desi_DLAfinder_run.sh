#!/bin/bash -l
# Edit the paths, models, labels and TOTAL, then submit with sbatch.
# Replace DIR_* in the SBATCH lines too; create the log directory before sbatch.
# For data, set DATA_TYPE=data and fill SURVEY/PROGRAM/VERSION.

#SBATCH -C gpu
#SBATCH -A desi_g
#SBATCH -q regular
#SBATCH --nodes=1
#SBATCH --ntasks=4
#SBATCH --gpus-per-node=4
#SBATCH --cpus-per-task=4
#SBATCH --time=04:00:00
#SBATCH --job-name=DLAfinder
#SBATCH --output=DIR_OUTPUT/log/dlaf_%j.out
#SBATCH --error=DIR_OUTPUT/log/dlaf_%j.err

set -euo pipefail

module load python
conda activate DIR_CONDA_ENV

export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export TF_CPP_MIN_LOG_LEVEL=2
ulimit -n 65535

export RUNNER=DIR_REPO/Run_DLAfinder/desi_DLAfinder_run.py
export SCR_OUT=DIR_OUTPUT/colore_mock
export DATA_TYPE=mock
export SPECTRA_ROOT=DIR_MOCK_SPECTRA
export SIGHTLINE_ROOT="$SCR_OUT/sightlines"
export LIST_CACHE_ROOT="$SCR_OUT/data"
export DLACAT_ROOT="$SCR_OUT/dlacat"
export RELEASE=colore_mock
export SURVEY=
export PROGRAM=
export VERSION=

export DESIDLAS_CKPT_LOW1=DIR_MODELS/low1/current_199999
export DESIDLAS_CKPT_LOW2=DIR_MODELS/low2/current_200000
export DESIDLAS_CKPT_MID=DIR_MODELS/mid/current_460000
export DESIDLAS_LOW_SMOOTH=1

export BATCH_SIZE=512
export MAX_WINDOWS=16384
BASE_START=0
GPU_PER_NODE=4
TOTAL=0  # REQUIRED: number of files to process, from the printed file-list size.
if (( TOTAL <= 0 || BASE_START < 0 || GPU_PER_NODE <= 0 )); then
  echo "Set TOTAL to a positive file count; check BASE_START and GPU_PER_NODE." >&2
  exit 2
fi
CHUNK=$(( (TOTAL + GPU_PER_NODE - 1) / GPU_PER_NODE ))
export BASE_START TOTAL GPU_PER_NODE CHUNK
mkdir -p "$SCR_OUT/log" "$DLACAT_ROOT"

# Build one shared file list before launching the workers. Sightlines must exist.
input_args=(--spectra-root "$SPECTRA_ROOT")
if [[ "$DATA_TYPE" == data ]]; then
  input_args=(--list-from-sightlines)
fi
python3 "$RUNNER" \
  --data-type "$DATA_TYPE" "${input_args[@]}" \
  --sightline-root "$SIGHTLINE_ROOT" --list-cache-root "$LIST_CACHE_ROOT" \
  --release "$RELEASE" --survey "$SURVEY" --program "$PROGRAM" --version "$VERSION" \
  --scratch-out "$DLACAT_ROOT" --rebuild-list --sightlines-only

srun --ntasks="$GPU_PER_NODE" --gpus-per-task=1 --cpus-per-task=4 \
  --gpu-bind=single:1 --cpu-bind=cores \
  --output="$SCR_OUT/log/dlaf_unified_%j_task%t.out" \
  --error="$SCR_OUT/log/dlaf_unified_%j_task%t.err" bash -c '
set -euo pipefail
upper=$(( BASE_START + TOTAL ))
start=$(( BASE_START + SLURM_LOCALID * CHUNK ))
end=$(( start + CHUNK ))
if (( start >= upper )); then exit 0; fi
if (( end > upper )); then end=$upper; fi
len=$(( end - start ))
echo "[GPU $SLURM_LOCALID] range: [$start, $end), CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"

input_args=(--spectra-root "$SPECTRA_ROOT")
if [[ "$DATA_TYPE" == data ]]; then
  input_args=(--list-from-sightlines)
fi
python3 "$RUNNER" \
  --data-type "$DATA_TYPE" "${input_args[@]}" \
  --sightline-root "$SIGHTLINE_ROOT" --list-cache-root "$LIST_CACHE_ROOT" \
  --release "$RELEASE" --survey "$SURVEY" --program "$PROGRAM" --version "$VERSION" \
  --value "$start" --length "$len" \
  --batch-size "$BATCH_SIZE" --max-windows "$MAX_WINDOWS" \
  --scratch-out "$DLACAT_ROOT" --skip-existing-pred --fill-missing-dlacat
'
