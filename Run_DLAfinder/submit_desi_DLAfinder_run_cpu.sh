#!/bin/bash -l
# CPU submit script for unified runner (multi-node).
# Legacy manual template. For the current INI workflow, see README.md.
# For a manual CPU prediction command, see CLI_REFERENCE.md.
# Replace every DIR_* literal before sbatch, including log paths below.
# SBATCH directives do not expand shell variables; create the log directory first.

#SBATCH -C cpu
#SBATCH -A desi
#SBATCH -q regular
#SBATCH --nodes=12
#SBATCH --time=02:30:00
#SBATCH --job-name=DLAfinder_mock_Y3_cpu
#SBATCH --output=DIR_OUTPUT/log/dlaf_cpu_%j.out
#SBATCH --error=DIR_OUTPUT/log/dlaf_cpu_%j.err

module load python
conda activate DIR_CONDA_ENV

export OMP_NUM_THREADS=256
export MKL_NUM_THREADS=256
export TF_CPP_MIN_LOG_LEVEL=2
ulimit -n 65535

export RUNNER=DIR_REPO/Run_DLAfinder/desi_DLAfinder_run.py
export SCR_OUT=DIR_OUTPUT

DATA_TYPE=mock
SPECTRA_ROOT=DIR_LONDON_SPECTRA
SIGHTLINE_ROOT=$SCR_OUT/sightlines
LIST_CACHE_ROOT=$SCR_OUT/data
RELEASE=y3_saclay

# Optional: retrained checkpoints
# export DESIDLAS_CKPT_LOW1=DIR_MODELS/low1/current_199999
# export DESIDLAS_CKPT_LOW2=DIR_MODELS/low2/current_499999
# export DESIDLAS_CKPT_MID=DIR_MODELS/mid/current_460000

TOTAL=$(python -c "import glob,os,numpy as np; root=os.environ['LIST_CACHE_ROOT']; files=sorted(glob.glob(os.path.join(root,'filelist_*.npz')), key=os.path.getmtime); d=np.load(files[-1], allow_pickle=True); print(len(d['spectra']))")
NODES=12
CHUNK=$(( (TOTAL + NODES - 1) / NODES ))
BASE_START=0

for node in $(seq 0 $((NODES - 1))); do
  srun -N 1 -n 1 -c 256 bash -lc "
  start=\$(( $BASE_START + $node * $CHUNK ))
  end=\$(( start + $CHUNK ))
  if [ \$start -ge $TOTAL ]; then
      echo \"[CPU $node] start=\$start >= TOTAL=$TOTAL, skip\"
      exit 0
  fi
  if [ \$end -gt $TOTAL ]; then end=$TOTAL; fi
  len=\$(( end - start ))

  echo \"[CPU $node] range: [\$start, \$end) count=\$len\"

  python3 $RUNNER \
    --data-type $DATA_TYPE \
    --spectra-root $SPECTRA_ROOT \
    --sightline-root $SIGHTLINE_ROOT \
    --list-cache-root $LIST_CACHE_ROOT \
    --release $RELEASE \
    --value \$start --length \$len \
    --scratch-out $SCR_OUT \
    --cpu-only
  " &
done
wait
echo "All tasks completed!"
