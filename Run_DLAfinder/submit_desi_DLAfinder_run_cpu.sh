#!/bin/bash -l
# Manual multi-node CPU prediction example. See README.md for preparation.
# Edit all DIR_* paths and TOTAL; create the SBATCH log directory before sbatch.
# For data, set DATA_TYPE=data and fill SURVEY/PROGRAM/VERSION.

#SBATCH -C cpu
#SBATCH -A desi
#SBATCH -q regular
#SBATCH --nodes=12
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=256
#SBATCH --time=02:30:00
#SBATCH --job-name=DLAfinder_cpu
#SBATCH --output=DIR_OUTPUT/log/dlaf_cpu_%j.out
#SBATCH --error=DIR_OUTPUT/log/dlaf_cpu_%j.err

set -euo pipefail
module load python
conda activate DIR_CONDA_ENV

export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export TF_CPP_MIN_LOG_LEVEL=2
ulimit -n 65535

export RUNNER=DIR_REPO/Run_DLAfinder/desi_DLAfinder_run_cpu.py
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
export CPU_WORKERS=128

BASE_START=0
NODES=12  # Match the SBATCH node count above.
TOTAL=0  # REQUIRED: number of files to process.
if (( TOTAL <= 0 || BASE_START < 0 || NODES <= 0 )); then
  echo "Set TOTAL to a positive file count; check BASE_START and NODES." >&2
  exit 2
fi
CHUNK=$(( (TOTAL + NODES - 1) / NODES ))
export BASE_START TOTAL CHUNK
mkdir -p "$SCR_OUT/log" "$DLACAT_ROOT"

input_args=(--spectra-root "$SPECTRA_ROOT")
if [[ "$DATA_TYPE" == data ]]; then
  input_args=(--list-from-sightlines)
fi
python3 "$RUNNER" \
  --data-type "$DATA_TYPE" "${input_args[@]}" \
  --sightline-root "$SIGHTLINE_ROOT" --list-cache-root "$LIST_CACHE_ROOT" \
  --release "$RELEASE" --survey "$SURVEY" --program "$PROGRAM" --version "$VERSION" \
  --scratch-out "$DLACAT_ROOT" --rebuild-list --sightlines-only

srun --nodes="$NODES" --ntasks="$NODES" --ntasks-per-node=1 --cpus-per-task=256 \
  --cpu-bind=cores \
  --output="$SCR_OUT/log/dlaf_cpu_%j_task%t.out" \
  --error="$SCR_OUT/log/dlaf_cpu_%j_task%t.err" bash -c '
set -euo pipefail
upper=$(( BASE_START + TOTAL ))
start=$(( BASE_START + SLURM_PROCID * CHUNK ))
end=$(( start + CHUNK ))
if (( start >= upper )); then exit 0; fi
if (( end > upper )); then end=$upper; fi
len=$(( end - start ))
echo "[CPU $SLURM_PROCID] range: [$start, $end)"

input_args=(--spectra-root "$SPECTRA_ROOT")
if [[ "$DATA_TYPE" == data ]]; then
  input_args=(--list-from-sightlines)
fi
python3 "$RUNNER" \
  --data-type "$DATA_TYPE" "${input_args[@]}" \
  --sightline-root "$SIGHTLINE_ROOT" --list-cache-root "$LIST_CACHE_ROOT" \
  --release "$RELEASE" --survey "$SURVEY" --program "$PROGRAM" --version "$VERSION" \
  --value "$start" --length "$len" --cpu-workers "$CPU_WORKERS" \
  --scratch-out "$DLACAT_ROOT" --skip-existing-pred --fill-missing-dlacat
'
