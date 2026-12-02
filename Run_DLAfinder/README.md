# Run the DLA finder on Perlmutter

Use `run_workflow.py` with an INI file for routine jobs. Run commands from the
repository root on the `main-unified-lowsnr` branch. Submit from a login node;
the script requests compute resources and activates your configured environment.

| Task | Configuration | Stages, in order |
| --- | --- | --- |
| CoLoRe mock prediction | [colore_mock.ini](examples/colore_mock.ini) | `prepare` → `predict` |
| Observational-data prediction | [data.ini](examples/data.ini) | `prepare` → `predict` |
| Retraining on a mock | [colore_mock.ini](examples/colore_mock.ini) | `prepare` → `shards` → `train` for each S/N bin |

See [retraining](README-training.md) for training commands and
[CLI reference](CLI_REFERENCE.md) for individual scripts and manual CPU prediction.

## Fill in your paths

Copy a template to your own directory, outside the checkout. INI values are
unquoted; put comments on separate lines starting with `#` or `;`.
Replace each `DIR_*` token with your own absolute path:

| INI section and key | What to provide |
| --- | --- |
| `[paths] spectra_root` | `DIR_MOCK_SPECTRA` or `DIR_DATA_SPECTRA`: the root above group/pixel directories |
| `[paths] qso_catalog` | For data, `DIR_QSO_CATALOG/qso_catalog.fits`: replace directory and filename |
| `[paths] run_root` | `DIR_OUTPUT/run_name`: a new writable output directory |
| `[paths] conda_env` | `DIR_CONDA_ENV`: a working Conda environment directory |
| `[models] low1`, `low2`, `mid` | `DIR_MODELS/...`: all three compatible checkpoint prefixes, without `.ckpt` |
| `[slurm] cpu_account`, `gpu_account` | Your allocation accounts |

`${SCRATCH}` and other `${VARIABLE}` references expand from your environment.
Bare `DIR_*` tokens must be edited; they are not environment-variable references.
Unknown keys and unfilled placeholders stop the command before job submission.
Optional settings are listed in the [INI reference](CLI_REFERENCE.md#ini-settings).

Ask the maintainer for the scientific environment and checkpoint files you need.
They are not included in Git, and `pip install -e .` alone does not install all
runtime dependencies. Python 3.8+ with its standard library suffices to preview
or submit jobs from the login node.

The templates select smoothed low1/low2 models with 600 × 4 inputs and a raw mid
model with 400 × 1 inputs. Check checkpoint filenames against the files available
to you. Each prefix needs its `.ckpt.meta`, `.ckpt.index` and `.ckpt.data-*` files.

## Run a CoLoRe mock

```bash
module load python
cp Run_DLAfinder/examples/colore_mock.ini "$SCRATCH/colore_mock.ini"
# Edit this copy before running the commands below.
python3 Run_DLAfinder/run_workflow.py "$SCRATCH/colore_mock.ini" prepare
python3 Run_DLAfinder/run_workflow.py "$SCRATCH/colore_mock.ini" prepare --submit
```

The first command prints the CPU job script without creating files. The second
submits it and prints a job number. After it succeeds:

```bash
python3 Run_DLAfinder/run_workflow.py "$SCRATCH/colore_mock.ini" predict --submit
```

Prepare your CoLoRe mock in the DESI spectra layout expected by this runner:

```text
DIR_MOCK_SPECTRA/
  <group>/<pixel>/spectra-16-<pixel>.fits
  <group>/<pixel>/zbest-16-<pixel>.fits
  <group>/<pixel>/truth-16-<pixel>.fits
```

`prepare` reads these files and retains DLA truth labels. It does not generate
a mock realization. Other mocks with this layout use the same template: change
`spectra_root`, the `release` label and `run_root`. Keep separate output directories
for different datasets.

## Run observational data

```bash
cp Run_DLAfinder/examples/data.ini "$SCRATCH/dla_data.ini"
# Fill paths and set release/survey/program/version for your dataset.
python3 Run_DLAfinder/run_workflow.py "$SCRATCH/dla_data.ini" prepare --submit
# After preparation succeeds:
python3 Run_DLAfinder/run_workflow.py "$SCRATCH/dla_data.ini" predict --submit
```

Provide coadds under `<group>/<pixel>/coadd-<survey>-<program>-<pixel>.fits`
and a compatible QSO catalog. Preparation matches selected TARGETIDs to the
actual coadds. Defaults are `2.1 < z < 5.8`, `ZWARN == 0`, and `use_bal = false`.
Enable `use_bal` only with the BAL columns required by the catalog selection.
Use the same INI file for preparation and prediction.

## Jobs, outputs and repeat runs

Each `--submit` queues one job. To queue a stage before its prerequisite finishes,
append `--after JOB_ID`, replacing `JOB_ID` with that prerequisite's printed
job number. Slurm starts it only if the prerequisite succeeds.

Default resources are 64 CPU workers for `prepare`/`shards`, four GPUs for
`predict`, and one GPU for each `train` job. All stages use one node per job.
Adjust resources and wall times in `[slurm]` to fit your allocation and run.
Use `squeue -u "$USER"` to check active jobs and inspect their exit status and logs.

| Path below `run_root` | Contents |
| --- | --- |
| `sightlines/` | Prepared sightlines |
| `cache/` | Input file list shared by GPU tasks |
| `catalogs/` | Predictions and per-file catalogs |
| `dlacat.fits` | Combined raw CNN catalog |
| `shards/`, `models/` | Training inputs and checkpoints |
| `jobs/` | Submitted scripts, expanded INI files, Git commit/diff/status |
| `logs/` | Batch logs and one log per GPU task |
| `workflow_settings.ini` | Recorded run configuration |

Repeat `predict` with the same configuration to skip existing prediction files,
repair missing per-file catalogs and rebuild the combined catalog. If the run
records `prediction_failed.txt`, inspect the logs, fix the cause and use a new
`run_root`: outputs from that failed attempt may be incomplete. Check warnings
and catalog contents before scientific use, including targets absent from the
input coadds. Local workflow tests do not establish end-to-end scientific validity.

Changes to data, selection, models or training settings require a new `run_root`.
Resource and wall-time settings can change. Keep inputs, checkpoints and the
checkout fixed while jobs are queued or running. Avoid concurrent jobs for the
same stage/output directory; the three distinct training bins can run concurrently.

## Existing installations

With local changes saved, update this branch using
`git pull --ff-only origin main-unified-lowsnr`. Any old edits to hardcoded input
paths should move into your local INI file. The preparation scripts now require
explicit input/output arguments when invoked directly.

Older JSON configurations and run records remain readable for existing runs.
New templates, job snapshots and run records use INI. Old checkpoint hyperparameter
files keep their scientific file format and are not user workflow configurations.

The following filenames remain available:

| Entry | Purpose |
| --- | --- |
| `run_workflow.py CONFIG.ini STAGE` | Current batch workflow |
| `submit_desi_DLAfinder_run.sh CONFIG.ini` | Shell shortcut for `predict --submit` |
| `submit_train_low.sh CONFIG.ini low1` | Shell shortcut for `train --bucket low1 --submit`; also accepts low2/mid |
| `desi_DLAfinder_run.py` | Individual command-line runner |
| `desi_DLAfinder_run_cpu.py` | Manual CPU prediction wrapper |

Call the two shell shortcuts with `bash`; they call `sbatch` themselves.
The older multi-node `submit_desi_DLAfinder_run_cpu.sh` is a manual template,
not an INI entry point. Use the CLI reference for manual CPU work.
