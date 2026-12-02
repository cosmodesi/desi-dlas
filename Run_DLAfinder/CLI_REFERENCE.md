# INI settings and individual commands

Start with the [run guide](README.md) for batch jobs. This reference covers
optional INI settings and direct Python calls inside an allocation.

## INI settings

The templates are [colore_mock.ini](examples/colore_mock.ini) and
[data.ini](examples/data.ini). Values have no surrounding quotes. Use separate
comment lines beginning with `#` or `;`; inline comments are part of the value.

| Section | Keys and defaults |
| --- | --- |
| `[data]` | Required `data_type = mock` or `data`; required `release` label. `survey = main`, `program = dark`, `version` empty, `z_min = 2.1`, `z_max = 5.8`, `use_bal = false` |
| `[paths]` | Required `spectra_root`, `run_root`, `conda_env`; `qso_catalog` required for data |
| `[models]` | `low1`, `low2`, `mid`: all three checkpoint prefixes required for prediction |
| `[slurm]` | `cpu_account = desi`, `gpu_account = desi_g`, `qos = regular`, `workers = 64`, `gpus = 4`, `cpus_per_gpu = 4` |
| `[slurm]` times | `cpu_time = 04:00:00`, `gpu_time = 04:00:00`, `train_time = 08:00:00` |
| `[prediction]` | `batch_size = 512`, `max_windows = 16384`, `peak_threshold = 0.2`, `confidence_level = 0.5` |
| `[training.low1]`, `[training.low2]`, `[training.mid]` | Optional `steps` and `lr`; defaults in the [training recipe](README-training.md#current-recipe) |

Use absolute paths after replacing `DIR_*` tokens. `${VARIABLE}` and `~` expand
when you submit. `[DEFAULT]`, duplicate options, unknown sections and unknown
keys are rejected. Boolean values accept `true`/`false`; integers and scientific
notation such as `1e-5` are parsed according to the setting's type.

`run_workflow.py CONFIG.ini STAGE` previews a Slurm script. Add `--submit` to
queue it, `--after JOB_ID` to require a successful predecessor, or
`--bucket low1|low2|mid` for `train`. A job receives a saved, expanded INI file,
so later edits to your source INI do not alter that job's configuration.

## Set up a manual session

Run from the repository root in an environment supplied by the maintainer.
Replace the directory placeholders before using these commands:

```bash
module load python
conda activate DIR_CONDA_ENV
export DLA_REPO="$PWD"
export DLA_RUN=DIR_OUTPUT/manual_run1
export PYTHONPATH="$DLA_REPO${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1
```

For prediction with the smoothed low-bin checkpoints, also set:

```bash
export DESIDLAS_CKPT_LOW1=DIR_MODELS/low1/current_199999
export DESIDLAS_CKPT_LOW2=DIR_MODELS/low2/current_200000
export DESIDLAS_CKPT_MID=DIR_MODELS/mid/current_460000
export DESIDLAS_LOW_SMOOTH=1
unset DESIDLAS_LOW1_SMOOTH DESIDLAS_LOW2_SMOOTH
unset DESIDLAS_LOW_INPUT_SIZE DESIDLAS_LOW_MATRIX_SIZE
unset DESIDLAS_LOW1_INPUT_SIZE DESIDLAS_LOW1_MATRIX_SIZE
unset DESIDLAS_LOW2_INPUT_SIZE DESIDLAS_LOW2_MATRIX_SIZE
unset DESIDLAS_FORCE_CPU DESIDLAS_USE_CONF_LEVEL
export DESIDLAS_PEAK_THRESH=0.2 DESIDLAS_LEVEL=0.5
```

Request the appropriate CPU or GPU allocation before running the steps below.
See [NERSC interactive jobs](https://docs.nersc.gov/jobs/interactive/) for current
allocation options. The commands below assume the allocation already exists.

## Prepare mock sightlines

Inside a CPU allocation with at least 64 allocated CPUs:

```bash
srun -n 1 -c 64 python3 desidlas/training/make_sightlines_mock.py \
  --spectra-root DIR_MOCK_SPECTRA \
  --out-root "$DLA_RUN/sightlines" --workers 64
```

Use truth files for labelled training sightlines. The configured workflow checks
for them before preparation; the direct helper can produce unlabelled sightlines
when truth files are absent.

## Predict a mock on one GPU

After preparation, inside a GPU allocation:

```bash
srun -n 1 -c 4 --gpus-per-task=1 python3 Run_DLAfinder/desi_DLAfinder_run.py \
  --data-type mock --release colore_mock \
  --spectra-root DIR_MOCK_SPECTRA \
  --sightline-root "$DLA_RUN/sightlines" \
  --list-cache-root "$DLA_RUN/cache" \
  --scratch-out "$DLA_RUN/catalogs" --output-layout k/j \
  --batch-size 512 --max-windows 16384 \
  --stack-dlacat --stack-output "$DLA_RUN/dlacat.fits" --stack-scope all
```

For routine multi-GPU prediction and repeat runs, use `run_workflow.py`.
It partitions the file list and repairs missing catalogs before combining them.
The underlying runner's `--skip-existing-pred` can return early when all
predictions exist, so that flag alone does not ensure catalog repair or stacking.

## Prepare observational data

Inside a CPU allocation, with your dataset labels and paths filled in:

```bash
srun -n 1 -c 64 python3 Run_DLAfinder/desi_DLAfinder_run.py \
  --data-type data --release data_example --survey main --program dark --version v0 \
  --spectra-root DIR_DATA_SPECTRA --qso-catalog DIR_QSO_CATALOG/qso_catalog.fits \
  --sightline-root "$DLA_RUN/sightlines" --list-cache-root "$DLA_RUN/cache" \
  --scratch-out "$DLA_RUN/catalogs" --output-layout k/j \
  --z-min 2.1 --z-max 5.8 \
  --generate-sightlines --sightlines-only --cpu-only --sightline-workers 64
```

For prediction, keep these dataset/path/selection arguments and remove
`--generate-sightlines --sightlines-only --cpu-only --sightline-workers 64`.
Run on a GPU with the checkpoint environment above and the stacking flags from
the mock command. Use the same `--use-bal` choice in both stages if enabled.

## Manual CPU prediction

The CPU wrapper sets `DESIDLAS_FORCE_CPU=1` and passes `--cpu-only` to the unified
runner. For a one-file check after mock preparation, inside a CPU allocation:

```bash
srun -n 1 -c 4 python3 Run_DLAfinder/desi_DLAfinder_run_cpu.py \
  --cpu-workers 4 --data-type mock --release colore_mock \
  --spectra-root DIR_MOCK_SPECTRA \
  --sightline-root "$DLA_RUN/sightlines" --list-cache-root "$DLA_RUN/cache" \
  --scratch-out "$DLA_RUN/cpu_catalogs" --output-layout k/j \
  --value 0 --length 1
```

Set compatible model prefixes and smoothing as above. The old multi-node CPU
submit template needs manual resource/path edits; it is separate from the INI
workflow, whose `predict` stage uses GPUs.

## Continue a training checkpoint

The batch workflow trains fresh models. Direct `training.py -l PREFIX` continues
a checkpoint, with `--training-iters` specifying additional steps. Match its
original input dimensions and training settings. For example, on one GPU, the
current low1 recipe can be continued with:

```bash
mkdir -p "$DLA_RUN/continued_low1"
srun -n 1 -c 4 --gpus-per-task=1 --chdir="$DLA_RUN/continued_low1" \
  python3 "$DLA_REPO/desidlas/training/training.py" \
  -r "DIR_SHARDS/low1/*_*.npy" --split 0.2 --split-seed 42 \
  -l DIR_MODELS/low1/current_199999 \
  -c "$DLA_RUN/continued_low1/current" -o "$DLA_RUN/continued_low1/metrics.csv" \
  -t 600 -m 4 --training-iters 20000 --learning-rate 1e-5 \
  --pos-weight 1 --use-focal --focal-gamma 2 --focal-alpha 0.5 \
  --lr-decay-steps 200000 --lr-warmup-steps 20000 --lr-min-ratio 0.1 \
  --clip-norm 5 --coldensity-center 20.5 \
  --offset-loss-weight 0.1 --coldensity-loss-weight 5
```

Use a new metrics/output directory. This example continues the listed recipe;
check your own checkpoint's saved hyperparameters before choosing these options.

## Source entry points

| Script | Purpose |
| --- | --- |
| `run_workflow.py` | INI validation, Slurm submission, file partitioning and catalog completion |
| `desi_DLAfinder_run.py` | Mock/data discovery, catalog-driven data preparation and inference |
| `desi_DLAfinder_run_cpu.py` | CPU wrapper around the unified runner |
| `desi_DLAfinder_make_sightlines_cpu.py` | Older preparation helper; use the workflow for catalog-driven data |
| `desidlas/training/make_sightlines_mock.py` | Mock sightlines with truth labels |
| `desidlas/training/make_training_shards.py` | S/N bins, window sampling and low-bin smoothing |
| `desidlas/training/training.py` | Training and checkpoint continuation |

Run each script with `--help` inside the scientific environment for its full
argument list. Source paths in the last three rows are relative to the repository
root; the other scripts live in `Run_DLAfinder`.
