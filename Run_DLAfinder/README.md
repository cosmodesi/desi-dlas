# Run the DLA finder

Use the commands below on `main-unified-lowsnr`. Replace `DIR_*` with your own
absolute paths and adjust workers, file ranges and Slurm resources to your job.
For training, see [README-training.md](README-training.md).

## Environment and models

Run in a working scientific environment on an allocated compute node. The
examples use NERSC's `module load python`; adapt environment activation to your
installation. The environment and checkpoints are supplied separately.

```bash
module load python
conda activate DIR_CONDA_ENV
export RUNNER=DIR_REPO/Run_DLAfinder/desi_DLAfinder_run.py

export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export TF_CPP_MIN_LOG_LEVEL=2
ulimit -n 65535

export DESIDLAS_CKPT_LOW1=DIR_MODELS/low1/current_199999
export DESIDLAS_CKPT_LOW2=DIR_MODELS/low2/current_200000
export DESIDLAS_CKPT_MID=DIR_MODELS/mid/current_460000
export DESIDLAS_LOW_SMOOTH=1
```

These are the checkpoint names used in the latest saved prediction command;
replace them with the compatible models available to you. Prefixes omit `.ckpt`;
each needs its `.ckpt.meta`, `.ckpt.index` and `.ckpt.data-*` files.
This example uses 600 × 4 smoothed low1/low2 inputs and 400 × 1 raw mid inputs.

## CoLoRe mock

Use a DESI-formatted CoLoRe mock with this input layout:

```text
DIR_MOCK_SPECTRA/<group>/<pixel>/spectra-16-<pixel>.fits
DIR_MOCK_SPECTRA/<group>/<pixel>/zbest-16-<pixel>.fits
DIR_MOCK_SPECTRA/<group>/<pixel>/truth-16-<pixel>.fits
```

Set paths once in your shell:

```bash
export SPECTRA_ROOT=DIR_MOCK_SPECTRA
export SCR_OUT=DIR_OUTPUT/colore_mock
export SIGHTLINE_ROOT="$SCR_OUT/sightlines"
export LIST_CACHE_ROOT="$SCR_OUT/data"
export DLACAT_ROOT="$SCR_OUT/dlacat"
export RELEASE=colore_mock
mkdir -p "$SCR_OUT/log" "$DLACAT_ROOT"
```

Prepare sightlines on CPUs. Set `--workers` to the CPUs available to the job:

```bash
python3 DIR_REPO/Run_DLAfinder/desi_DLAfinder_make_sightlines_cpu.py \
  --data-type mock \
  --spectra-root "$SPECTRA_ROOT" \
  --sightline-root "$SIGHTLINE_ROOT" \
  --list-cache-root "$LIST_CACHE_ROOT" \
  --scratch-out "$DLACAT_ROOT" \
  --release "$RELEASE" --rebuild-list \
  --workers 64
```

The helper reads DLA truth labels and prints `File list size: N`. Check its log
for failed files before predicting. It skips existing sightlines; add
`--force-sightlines` only when you want to regenerate them.

On a GPU allocation, restore the environment and variables above and predict:

```bash
python3 "$RUNNER" \
  --data-type mock \
  --spectra-root "$SPECTRA_ROOT" \
  --sightline-root "$SIGHTLINE_ROOT" \
  --list-cache-root "$LIST_CACHE_ROOT" \
  --release "$RELEASE" \
  --value 0 --length 1 \
  --batch-size 512 --max-windows 16384 \
  --scratch-out "$DLACAT_ROOT"
```

Start with one file. Remove `--length 1` for the full list. Other DESI-formatted
mocks use the same commands with different input paths and output labels.

## Observational data

Use coadds in `<group>/<pixel>/coadd-<survey>-<program>-<pixel>.fits` and a
compatible QSO catalog. Set the labels to match your data:

```bash
export SPECTRA_ROOT=DIR_DATA_SPECTRA
export QSO_CATALOG=DIR_QSO_CATALOG/qso_catalog.fits
export SCR_OUT=DIR_OUTPUT/data_example
export SIGHTLINE_ROOT="$SCR_OUT/sightlines_main_dark"
export LIST_CACHE_ROOT="$SCR_OUT/data"
export DLACAT_ROOT="$SCR_OUT/dlacat"
export RELEASE=data_example
export SURVEY=main
export PROGRAM=dark
export VERSION=v0
mkdir -p "$SCR_OUT/log" "$DLACAT_ROOT"
```

Prepare on CPUs, using the catalog to match TARGETIDs to the coadds:

```bash
srun -n 1 -c 64 python3 "$RUNNER" \
  --data-type data \
  --spectra-root "$SPECTRA_ROOT" \
  --sightline-root "$SIGHTLINE_ROOT" \
  --list-cache-root "$LIST_CACHE_ROOT" \
  --release "$RELEASE" --survey "$SURVEY" --program "$PROGRAM" --version "$VERSION" \
  --qso-catalog "$QSO_CATALOG" \
  --z-min 2.1 --z-max 5.8 --output-layout k/j \
  --generate-sightlines --sightlines-only --rebuild-list \
  --cpu-only --sightline-workers 64
```

This keeps the default redshift/ZWARN selection. Add `--use-bal` if you want the
catalog's BAL selection as well. Add `--force-sightlines` to replace existing
sightlines. Check preparation failures and unmatched TARGETIDs in the log.

Build the prediction list from the prepared sightlines. This prints the file
count needed for multi-GPU jobs:

```bash
python3 "$RUNNER" \
  --data-type data \
  --sightline-root "$SIGHTLINE_ROOT" \
  --list-cache-root "$LIST_CACHE_ROOT" \
  --release "$RELEASE" --survey "$SURVEY" --program "$PROGRAM" --version "$VERSION" \
  --list-from-sightlines --rebuild-list \
  --scratch-out "$DLACAT_ROOT" --sightlines-only
```

On a GPU allocation, use the models from the first section and run:

```bash
python3 "$RUNNER" \
  --data-type data \
  --sightline-root "$SIGHTLINE_ROOT" \
  --list-cache-root "$LIST_CACHE_ROOT" \
  --release "$RELEASE" --survey "$SURVEY" --program "$PROGRAM" --version "$VERSION" \
  --list-from-sightlines \
  --value 0 --length 1 \
  --batch-size 512 --max-windows 16384 \
  --scratch-out "$DLACAT_ROOT"
```

Remove `--length 1` for the full list. `--list-from-sightlines` here uses the
data filename suffix `-pre-sightlines.npy`; use the mock command above for
the mock files named `sightlines-<pixel>.npy`.

## Submit a multi-GPU job

[submit_desi_DLAfinder_run.sh](submit_desi_DLAfinder_run.sh) is an editable
four-GPU `sbatch` example using the same Python commands. It divides the range
with `BASE_START`, `TOTAL`, `GPU_PER_NODE` and `SLURM_LOCALID`, as in the manual
`srun` commands.

Copy it outside the checkout, then edit the `#SBATCH` settings, environment,
paths, models and dataset labels. Set `TOTAL` to the number of files to process
(use the printed file-list size for a full run), not the number of QSOs. For data,
set `DATA_TYPE=data` and the same release/survey/program/version as preparation.
Keep the GPU request and `GPU_PER_NODE` consistent.

```bash
mkdir -p DIR_OUTPUT/log
cp DIR_REPO/Run_DLAfinder/submit_desi_DLAfinder_run.sh DIR_OUTPUT/run_dlafinder.sh
# Edit the copy, including the literal #SBATCH log paths.
sbatch DIR_OUTPUT/run_dlafinder.sh
```

The script rebuilds the file list once before launching GPU tasks. It does not
generate sightlines. Slurm log directories must exist before submission;
`#SBATCH` lines do not expand shell variables. You can also paste the script's
`srun` block into an existing allocation after setting the same variables.

For CPU prediction, use [submit_desi_DLAfinder_run_cpu.sh](submit_desi_DLAfinder_run_cpu.sh)
or replace the Python entry point with `desi_DLAfinder_run_cpu.py` and add
`--cpu-workers N`. Use the same checkpoint and smoothing settings.

## Outputs and repeat runs

`--value` is a zero-based index into the cached file list; `--length` is a file
count. It is not a HEALPix number. The cache stores absolute input and output
paths: after changing roots or dataset labels, rebuild the list before starting
parallel workers. Do not rebuild it while workers are using it.

| Output | Location in these examples |
| --- | --- |
| Prepared sightlines | `$SIGHTLINE_ROOT/<group>/<pixel>/` |
| Cached file lists | `$LIST_CACHE_ROOT/filelist_*.npz` |
| Mock predictions and catalogs | `$DLACAT_ROOT/<group>/<pixel>/sightlines-pred_gpu-<pixel>.npy`, `dlacat_gpu-<pixel>.fits` |
| Data predictions and catalogs | `$DLACAT_ROOT/<group>/<pixel>/*-pre-sightlines-pred.npy`, `*-dlacat.fits` |

The examples write per-file catalogs. For a fresh single-process run, add
`--stack-dlacat --stack-scope range --stack-output "$SCR_OUT/dlacat.fits"`
to combine the processed range. Do not add stacking to parallel workers.

To resume with the same data and models, add
`--skip-existing-pred --fill-missing-dlacat`. The current runner repairs missing
catalogs only when all predictions in the selected range already exist; after
a partial run, repeat once more to repair remaining catalogs. An all-skipped
run returns before stacking. Check logs and catalog completeness before use:
file existence and a successful job exit do not establish scientific validity.

Use separate output directories for different data, selections or models.
The FITS catalogs contain raw CNN estimates; the separately trained NHI
afterburner is a subsequent analysis step.

## Update an existing checkout

Save local changes, then run `git pull --ff-only origin main-unified-lowsnr`.
Supply private paths through the commands or your own batch scripts. The mock
training helpers now require explicit input/output paths. Record
`git rev-parse HEAD`, your command and checkpoint prefixes with each run.
