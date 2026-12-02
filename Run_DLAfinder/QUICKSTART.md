# Run the DESI CNN DLA finder on Perlmutter

For the configuration-based submit script, start with the
[collaborator workflow](WORKFLOW.md). This page documents the individual commands.

Choose a task: [retrain the CNNs](#retrain-the-cnns), [run a mock](#run-a-mock), or
[run observational data](#run-observational-data). Prediction produces a raw CNN
catalog. Apply the separately trained NHI afterburner afterwards if needed.

These commands use `main-unified-lowsnr`, checked against code commit
[`10db3d8403d79f5949b929a525f28371f24f2f93`](https://github.com/cosmodesi/desi-dlas/commit/10db3d8403d79f5949b929a525f28371f24f2f93).
The model files are stored separately from Git. The prediction examples below
use the smoothed low-S/N models listed in the December 2026 run commands.
The NERSC checkout reported the same commit on 2 December 2026. Its supplied
local patch only changed the default mock input from London to IFAE-QL.
Every mock command below supplies `--spectra-root` explicitly, overriding that
default without editing the Python file.

## Set up once

Clone into your own working directory:

```bash
git clone --branch main-unified-lowsnr https://github.com/cosmodesi/desi-dlas.git
cd desi-dlas
git rev-parse HEAD
```

To reproduce the code baseline above, use `git switch --detach
10db3d8403d79f5949b929a525f28371f24f2f93` in this new checkout.

Use the existing project environment, or a copy provided by the maintainer.
`setup.py` does not install all runtime dependencies; installing the package
alone does not create a working environment. The paths below require read access
to the shared environment and models.

## Start each session

Run this from your `desi-dlas` checkout. Change `DLA_ENV` if you use your own
environment. `DLA_WORK` must be a writable directory belonging to you.

```bash
module load python
export DLA_ENV=/global/cfs/cdirs/desi/users/tingtan/conda_envs/CNN_GPU
conda activate "$DLA_ENV"
export DLA_REPO="$PWD"
export DLA_WORK="$SCRATCH/dla_finder"
export PYTHONPATH="$DLA_REPO${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1
export TF_CPP_MIN_LOG_LEVEL=2
mkdir -p "$DLA_WORK"
```

For **prediction**, also select all three checkpoints. Supply prefixes without
`.ckpt`; keep the corresponding `.ckpt.meta`, `.ckpt.index`, and
`.ckpt.data-*` files together.

```bash
export DLA_MODELS=/global/cfs/cdirs/desi/users/tingtan/DLA_finder/retraining/models
export DESIDLAS_CKPT_LOW1="$DLA_MODELS/low1/current_199999"
export DESIDLAS_CKPT_LOW2="$DLA_MODELS/low2/current_200000"
export DESIDLAS_CKPT_MID="$DLA_MODELS/mid/current_460000"
export DESIDLAS_LOW_SMOOTH=1
unset DESIDLAS_LOW1_SMOOTH DESIDLAS_LOW2_SMOOTH
unset DESIDLAS_LOW_INPUT_SIZE DESIDLAS_LOW_MATRIX_SIZE
unset DESIDLAS_LOW1_INPUT_SIZE DESIDLAS_LOW1_MATRIX_SIZE
unset DESIDLAS_LOW2_INPUT_SIZE DESIDLAS_LOW2_MATRIX_SIZE
```

This gives `600 × 4` inputs for low1/low2 and `400 × 1` for mid. The older
`current_499999` low2 example belongs to a different configuration. With the
checkpoint variables unset, the code falls back to older models.

Run preprocessing on an allocated CPU node and training/prediction on an
allocated GPU. For example, request one of these allocations, using your own
project account:

```bash
# CPU preprocessing
salloc -N 1 -C cpu -q interactive -t 01:00:00 -A desi

# GPU training or prediction, in a separate allocation
salloc -C gpu -G 1 -q shared_interactive -t 01:00:00 -A desi_g
```

Use `exit` to leave an allocation before requesting the other one. The examples
below use `srun` to launch work; GPU steps request one GPU explicitly. Adjust the
allocation duration or use a batch job for a full run. See
[NERSC interactive jobs](https://docs.nersc.gov/jobs/interactive/) for account and
queue options.

## Choose a mock

For training or mock prediction, choose one dataset before requesting an
allocation. `ifaeql_y3_v105` selects the input from the NERSC patch;
`london_y3_v595` selects the London dataset used for the paper's training.
For observational data, skip this block.

```bash
export MOCK_NAME=london_y3_v595   # or ifaeql_y3_v105, saclay_y3_v475
case "$MOCK_NAME" in
  london_y3_v595)
    export MOCK_SPECTRA=/global/cfs/projectdirs/desi/mocks/lya_forest/london/qq_desi_y3/v5.9.5/mock-0/jura-124/spectra-16 ;;
  ifaeql_y3_v105)
    export MOCK_SPECTRA=/global/cfs/projectdirs/desi/mocks/lya_forest/develop/ifae-ql/qq_desi_y3/v1.0.5/mock-0/jura-124/spectra-16 ;;
  saclay_y3_v475)
    export MOCK_SPECTRA=/global/cfs/cdirs/desicollab/mocks/lya_forest/develop/saclay/qq_desi_y3/v4.7.5/mock-0/juraLy8-124/spectra-16 ;;
  *) echo "Unknown MOCK_NAME: $MOCK_NAME"; unset MOCK_SPECTRA ;;
esac
: "${MOCK_SPECTRA:?Select one of the three mock names above}"
```

The recipes expect `spectra-16-*.fits` and `zbest-16-*.fits` in `group/pixel`
directories, plus `truth-16-*.fits` for labelled training. The IFAE-QL path comes
from the supplied NERSC configuration; its files have not been checked locally.
Keep each dataset's outputs separate: sightline generation skips existing output
files by filename, without checking which mock produced them.

## Retrain the CNNs

### 1. Prepare labelled sightlines and shards on CPU

Set these variables **before** requesting the CPU allocation so they remain
available after it ends. Use a new `TRAIN_RUN` for each training configuration.

```bash
export TRAIN_MOCK="$MOCK_SPECTRA"
export TRAIN_RUN="$DLA_WORK/retraining_${MOCK_NAME}_v1"
export RUN_DIR="$TRAIN_RUN"
mkdir -p "$TRAIN_RUN/logs"
```

Inside the CPU allocation:

```bash
srun -n 1 -c 64 python3 "$DLA_REPO/desidlas/training/make_sightlines_mock.py" \
  --spectra-root "$TRAIN_MOCK" --out-root "$TRAIN_RUN/sightlines" \
  --workers 64 > "$TRAIN_RUN/logs/sightlines.log" 2>&1
```

Check `sightlines.log`, then build the shards:

```bash
srun -n 1 -c 64 python3 "$DLA_REPO/desidlas/training/make_training_shards.py" \
  --sightline-root "$TRAIN_RUN/sightlines" --out-root "$TRAIN_RUN/shards" \
  --chunk-size 200 --workers 64 \
  --low-min-s2n 0 --low-mid-s2n 1.5 \
  --low-pos-frac 0.5 --mid-pos-frac 0.5 \
  --pos-sample-kernel-percent 0.3 --low-pos-sample-percent 0.2 --low-smooth \
  > "$TRAIN_RUN/logs/shards.log" 2>&1
```

Training requires `truth-16-*.fits` alongside the mock spectra and redshift files.
Use these labelled sightlines for shards; mock sightlines generated by the main
prediction runner do not carry the training truth labels. Shards go into
`shards/low1`, `shards/low2`, and `shards/mid`. Rebuilding shards writes into the
specified directory, so start with a fresh directory when changing the selection.

### 2. Train one S/N bin on one GPU

Leave the CPU allocation and request a GPU allocation. Choose `BUCKET` below,
then run the block once for each bin. The low-S/N settings follow the latest
saved retraining commands; the mid example uses the earlier 800,000-step setup.
These are runnable training configurations, not a reconstruction of every
restart that produced the shared checkpoints.

```bash
BUCKET=low1                      # low1, low2, or mid
case "$BUCKET" in
  low1) STEPS=200000; SIZE=600; CHANNELS=4; LR=1e-5; ALPHA=0.5
        EXTRA=(--coldensity-center 20.5 --offset-loss-weight 0.1 --coldensity-loss-weight 5.0) ;;
  low2) STEPS=500000; SIZE=600; CHANNELS=4; LR=1e-5; ALPHA=0.5
        EXTRA=(--coldensity-center 20.5 --offset-loss-weight 0.1 --coldensity-loss-weight 5.0) ;;
  mid)  STEPS=800000; SIZE=400; CHANNELS=1; LR=5e-5; ALPHA=0.25
        EXTRA=(--coldensity-center 0 --offset-loss-weight 1 --coldensity-loss-weight 1) ;;
esac
mkdir -p "$TRAIN_RUN/models/$BUCKET"
srun -n 1 -c 4 --gpus-per-task=1 --gpu-bind=single:1 \
  --chdir="$TRAIN_RUN/models/$BUCKET" \
  python3 "$DLA_REPO/desidlas/training/training.py" \
  -r "$TRAIN_RUN/shards/$BUCKET/*_*.npy" --split 0.2 --split-seed 42 \
  -c "$TRAIN_RUN/models/$BUCKET/current" -o "$TRAIN_RUN/models/$BUCKET/metrics.csv" \
  -t "$SIZE" -m "$CHANNELS" --training-iters "$STEPS" --learning-rate "$LR" \
  --pos-weight 1.0 --use-focal --focal-gamma 2.0 --focal-alpha "$ALPHA" \
  --lr-decay-steps "$STEPS" --lr-warmup-steps 20000 --lr-min-ratio 0.1 \
  --clip-norm 5.0 "${EXTRA[@]}" \
  > "$TRAIN_RUN/logs/${BUCKET}.log" 2>&1
```

`--split 0.2` holds out 20% of **shard files**. Keep the same shard set and split
seed when resuming. This split alone does not establish an independent scientific
test set. Do not use the same `-r` and `-e` glob without `--split`.

Checkpoints and hyperparameters are written under `models/$BUCKET`. To resume,
add `-l /path/to/saved_checkpoint_prefix`; `--training-iters` then specifies
**additional** steps. Keep the original architecture, loss and learning-rate
schedule settings. The command runs in the bin's model directory because the
trainer also writes a log with a fixed filename.

For inference with your new models, set the three `DESIDLAS_CKPT_*` prefixes to
your selected checkpoints and keep `DESIDLAS_LOW_SMOOTH=1` for this shard recipe.

## Run a mock

Use the input from [Choose a mock](#choose-a-mock), then set its output directory
before requesting a CPU allocation:

```bash
export MOCK_RUN="$DLA_WORK/${MOCK_NAME}_v1"
export RUN_DIR="$MOCK_RUN"
mkdir -p "$MOCK_RUN/logs"
```

Generate sightlines on CPU:

```bash
srun -n 1 -c 64 python3 "$DLA_REPO/Run_DLAfinder/desi_DLAfinder_make_sightlines_cpu.py" \
  --data-type mock --release "$MOCK_NAME" --spectra-root "$MOCK_SPECTRA" \
  --sightline-root "$MOCK_RUN/sightlines" --list-cache-root "$MOCK_RUN/cache" \
  --scratch-out "$MOCK_RUN/catalogs" --workers 64 \
  > "$MOCK_RUN/logs/sightlines.log" 2>&1
```

Leave the CPU allocation, request a GPU allocation, and run prediction:

```bash
srun -n 1 -c 4 --gpus-per-task=1 --gpu-bind=single:1 \
  python3 "$DLA_REPO/Run_DLAfinder/desi_DLAfinder_run.py" \
  --data-type mock --release "$MOCK_NAME" --spectra-root "$MOCK_SPECTRA" \
  --sightline-root "$MOCK_RUN/sightlines" --list-cache-root "$MOCK_RUN/cache" \
  --scratch-out "$MOCK_RUN/catalogs" --batch-size 512 --max-windows 16384 \
  --stack-dlacat --stack-output "$MOCK_RUN/dlacat.fits" \
  > "$MOCK_RUN/logs/prediction.log" 2>&1
```

The combined catalog is `$MOCK_RUN/dlacat.fits`. The CPU helper above accepts
`--workers`; the main runner's `--sightline-workers` only parallelizes the
catalog-driven real-data path.

## Run observational data

This example uses Matterhorn. For another release, change the release, spectra
root, matching QSO catalog and output directory together. The catalog supplies
the target IDs and QSO redshifts.

Set the paths before requesting a CPU allocation:

```bash
export DATA_RELEASE=matterhorn
export DATA_SPECTRA=/global/cfs/cdirs/desi/users/armengau/QSO_spectra/matterhorn/v0/healpix/main/dark
export DATA_QSO=/global/cfs/cdirs/desi/users/martini/balcatalogs/matterhorn/QSO_cat_matterhorn_main_dark_healpix_v0-altbal.fits
export DATA_RUN="$DLA_WORK/${DATA_RELEASE}_v1"
export RUN_DIR="$DATA_RUN"
mkdir -p "$DATA_RUN/logs"
```

Generate sightlines on CPU:

```bash
srun -n 1 -c 64 python3 "$DLA_REPO/Run_DLAfinder/desi_DLAfinder_run.py" \
  --data-type data --release "$DATA_RELEASE" --survey main --program dark --version v0 \
  --spectra-root "$DATA_SPECTRA" --qso-catalog "$DATA_QSO" \
  --sightline-root "$DATA_RUN/sightlines" --list-cache-root "$DATA_RUN/cache" \
  --scratch-out "$DATA_RUN/catalogs" --output-layout k/j \
  --z-min 2.1 --z-max 5.8 --generate-sightlines --sightlines-only \
  --cpu-only --sightline-workers 64 \
  > "$DATA_RUN/logs/sightlines.log" 2>&1
```

This selects `2.1 < Z < 5.8` and `ZWARN == 0`, without a BAL cut. Add `--use-bal`
only if you want the catalog's BAL selection applied. Use a matching catalog
with the relevant BAL columns and a new output directory for that selection.

Leave the CPU allocation, request a GPU allocation, and run prediction:

```bash
srun -n 1 -c 4 --gpus-per-task=1 --gpu-bind=single:1 \
  python3 "$DLA_REPO/Run_DLAfinder/desi_DLAfinder_run.py" \
  --data-type data --release "$DATA_RELEASE" --survey main --program dark --version v0 \
  --spectra-root "$DATA_SPECTRA" --qso-catalog "$DATA_QSO" \
  --sightline-root "$DATA_RUN/sightlines" --list-cache-root "$DATA_RUN/cache" \
  --scratch-out "$DATA_RUN/catalogs" --output-layout k/j \
  --z-min 2.1 --z-max 5.8 --batch-size 512 --max-windows 16384 \
  --stack-dlacat --stack-output "$DATA_RUN/dlacat.fits" \
  > "$DATA_RUN/logs/prediction.log" 2>&1
```

The combined catalog is `$DATA_RUN/dlacat.fits`. Keep the same paths and
selection between the CPU and GPU stages.

## Check and repeat a run

- Before a full prediction run, add `--length 2 --stack-scope range` to the GPU
  command for a small test. Remove both options for the full run. The default
  processes all files; one input file can contain many sightlines.
- Check the logs for the three model paths, input shapes, file counts and any
  `Failed`, `ERROR` or `Error preprocessing` messages. A written FITS file alone
  does not establish that all input files succeeded.
- Existing sightlines are reused. The prediction commands above recompute
  predictions and overwrite their catalogs. Use a new run directory when changing
  models, input data or selection; cached lists contain absolute output paths.
- `--skip-existing-pred` can resume prediction, but this code version returns
  before stacking when every prediction already exists. Also,
  `--fill-missing-dlacat` does not repair previously skipped catalogs in every
  mixed complete/incomplete case. The commands above omit these flags so a
  completed rerun also rebuilds the combined catalog.
- The raw CNN catalog and a final science selection are separate stages.
  `DESIDLAS_PEAK_THRESH` and `DESIDLAS_LEVEL` control candidate extraction, with
  code defaults 0.2 and 0.5. Record any overrides. A final `NHI` or confidence cut,
  and the NHI afterburner, are not applied by the commands above.

Keep the run command, logs, code revision and environment with each result:

```bash
# RUN_DIR was set in the task's path block.
git -C "$DLA_REPO" rev-parse HEAD > "$RUN_DIR/code_commit.txt"
git -C "$DLA_REPO" diff HEAD > "$RUN_DIR/code_changes.patch"
git -C "$DLA_REPO" status --short > "$RUN_DIR/code_status.txt"
conda list --explicit > "$RUN_DIR/conda-explicit.txt"
python3 -m pip freeze > "$RUN_DIR/pip-freeze.txt"
env | sort | sed -n '/^DESIDLAS_/p' > "$RUN_DIR/model_settings.txt"
```

## Synchronize code

Use a clean checkout for routine updates:

```bash
git switch main-unified-lowsnr
git pull --ff-only origin main-unified-lowsnr
git rev-parse HEAD
```

If your working tree has local changes, preserve and inspect them before an
update. An untracked file is not included in `git diff` and must be copied or
committed separately. In particular, `count_training_samples.py` is an optional
sample-counting tool, currently outside the published commit above; none of the
run commands in this guide require it.

For the supplied NERSC patch, keep the shared Python default and select IFAE-QL
through `--spectra-root`. This input choice needs no algorithm change. An empty
`git diff` only shows that there are no unstaged changes; use
`git diff HEAD -- desidlas/training/make_sightlines_mock.py` to include staged
changes when comparing the file with the published commit. The input used in a
past run must be established from its command or records, since an explicit
`--spectra-root` takes precedence over the source default.
