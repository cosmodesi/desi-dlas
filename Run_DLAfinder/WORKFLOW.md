# Perlmutter workflow for collaborators

Use `run_workflow.py` from a login node to prepare sightlines, predict DLA
candidates, or retrain models. It submits the existing scientific scripts as
Slurm jobs. Python 3.8+ and its standard library suffice for submission; the
compute jobs use the scientific dependencies in your configured environment.

The [repository README](../README.md#start-here-matterhorn-data) gives a complete
Matterhorn example. This guide covers changing datasets, retraining and outputs.
For individual Python commands or checkpoint continuation, use the
[manual guide](QUICKSTART.md).

## Set up your configuration

Clone `main-unified-lowsnr`, load `python`, and copy one of these examples to
your own location, such as `$SCRATCH/matterhorn.json`:

| Example | Input |
| --- | --- |
| [matterhorn.json](examples/matterhorn.json) | Matterhorn v0 main/dark coadds and a compatible QSO catalog |
| [london.json](examples/london.json) | London Y3 v5.9.5, mock-0, jura-124 |
| [ifaeql.json](examples/ifaeql.json) | IFAE-QL Y3 v1.0.5, mock-0, jura-124 |
| [saclay.json](examples/saclay.json) | Saclay Y3 v4.7.5, mock-0, juraLy8-124 |

Check these fields before submitting:

| Field | What to set |
| --- | --- |
| `run_root` | A new, writable directory for this dataset and model configuration |
| `spectra_root` | The directory containing the group/pixel subdirectories |
| `qso_catalog` | Required for observational data; selected TARGETIDs are matched to the actual coadds |
| `conda_env` | Your working scientific environment, such as a `CNN_GPU` copy supplied by the maintainer |
| `models` | All three checkpoint prefixes, without `.ckpt`; prediction only |
| `cpu_account`, `gpu_account` | Your allocation accounts; examples use `desi` and `desi_g` |
| `cpu_time`, `gpu_time`, `train_time` | Wall times for your run; example limits are starting values |

### Fill in your paths

Matterhorn data are not publicly released. The examples omit actual site paths.
Replace every `DIR_*` placeholder in your local configuration with an absolute
path you are authorized to use:

| Placeholder | Your replacement |
| --- | --- |
| `DIR_MATTERHORN_SPECTRA` | Matterhorn coadd root, above the group/pixel directories |
| `DIR_LONDON_SPECTRA`, `DIR_IFAEQL_SPECTRA`, `DIR_SACLAY_SPECTRA` | The corresponding mock spectra root |
| `DIR_QSO_CATALOG` | Directory containing your QSO catalog; also replace `qso_catalog.fits` with its filename |
| `DIR_CONDA_ENV` | Conda environment directory |
| `DIR_MODELS` | Model directory; check each low1/low2/mid checkpoint prefix as well |
| `DIR_OUTPUT` | Writable parent directory for your run outputs |

For example, `DIR_MODELS/low1/current_199999` means the low1 checkpoint below
your model directory. Supply the actual prefix without `.ckpt`. Replace the
placeholder text in the JSON; exporting an environment variable with the same
name does not substitute a bare `DIR_*` token. `${VARIABLE}` and `~` expansion
remain available if you prefer them.

Keep the filled configuration in your own location, outside the checkout.
The submit command rejects unfilled placeholders before creating output files
or calling Slurm. Ask the maintainer for the environment and checkpoint files
you need; `pip install -e .` alone does not install all scientific dependencies.
No checkpoint files are included in Git.

Default resources are 64 CPU workers for preparation/shards, four GPUs for
prediction, and one GPU for each training job. Change `workers`, `gpus` (1–4),
or `cpus_per_gpu` as needed. The workflow uses one node per job.
See [NERSC job examples](https://docs.nersc.gov/jobs/examples/) for allocation
and queue settings.

## Predict a mock

For the IFAE-QL input used in the recent NERSC checkout:

```bash
cp Run_DLAfinder/examples/ifaeql.json "$SCRATCH/ifaeql.json"
# Check/edit this configuration before submitting.
python3 Run_DLAfinder/run_workflow.py "$SCRATCH/ifaeql.json" prepare --submit
# After preparation succeeds:
python3 Run_DLAfinder/run_workflow.py "$SCRATCH/ifaeql.json" predict --submit
```

London and Saclay use the same commands with their respective configurations.
Mock preparation requires spectra, zbest and truth FITS files, and retains the
truth labels so the sightlines can also be used for training. You no longer
need to edit the Python source. Direct calls to `make_sightlines_mock.py` and
`make_training_shards.py` now require explicit input and output path arguments.

For Matterhorn, use `matterhorn.json` with the same two stages. Its defaults
select catalog QSOs with `2.1 < z < 5.8` and the existing ZWARN selection.
`use_bal: false` disables BAL masking; set it to `true` only with the required
BAL columns present. Both preparation and prediction use the same catalog and
selection settings.

## Retrain on a mock

This example uses London. Choose a new `run_root` for a new training experiment.
Submit each next stage after the preceding job succeeds:

```bash
cp Run_DLAfinder/examples/london.json "$SCRATCH/london.json"
# Check/edit this configuration before submitting.
python3 Run_DLAfinder/run_workflow.py "$SCRATCH/london.json" prepare --submit
# After prepare succeeds:
python3 Run_DLAfinder/run_workflow.py "$SCRATCH/london.json" shards --submit
# After shards succeeds, submit these three jobs:
python3 Run_DLAfinder/run_workflow.py "$SCRATCH/london.json" train --bucket low1 --submit
python3 Run_DLAfinder/run_workflow.py "$SCRATCH/london.json" train --bucket low2 --submit
python3 Run_DLAfinder/run_workflow.py "$SCRATCH/london.json" train --bucket mid --submit
```

After `shards` succeeds, the three training jobs can run independently.
For queued dependencies, append `--after JOB_ID`: shards depends on preparation;
each training job depends on shards. Replace `JOB_ID` with the actual preceding
job number. Omitting `--submit` prints a job script without writing files or
requesting compute time.

| Model | Input | Steps | Learning rate | Focal α |
| --- | --- | --- | --- | --- |
| low1 | 600 × 4, raw + median smoothing | 200,000 | 1e-5 | 0.5 |
| low2 | 600 × 4, raw + median smoothing | 500,000 | 1e-5 | 0.5 |
| mid | 400 × 1 | 800,000 | 5e-5 | 0.25 |

Shard preparation uses S/N ≥ 0, splits low1/low2 at 1.5, and uses the existing
mid boundary at S/N = 3. It sets the positive fraction to 0.5 in all bins,
the positive label width fraction to 0.2 for low bins and 0.3 for mid, and
the chunk size to 200. Training uses focal γ = 2, positive weight 1,
cosine decay over the configured steps, 20,000 warm-up steps, minimum LR ratio
0.1 and gradient clipping at 5. Low-bin regression uses an NHI center of 20.5
and offset/NHI loss weights 0.1/5; mid uses 0 and 1/1.

Each job reserves 20% of shard files for validation with split seed 42. This
keeps the file lists separate; it does not establish an independent test sample
or prove that sightline IDs cannot overlap between shards. At least five shard
files are required per bin. These defaults provide a training recipe, not an
exact reconstruction of the training history of the shared checkpoints.

To change steps or learning rate, add, for example:

```json
"training": {"low1": {"steps": 200000, "lr": 0.00001}}
```

Add this field inside the JSON object, with a comma separating it from the
previous field. Models and training logs go under `<run_root>/models/<bucket>/`.
For continuation from an existing checkpoint, use the manual commands with
`-l`; this wrapper starts a fresh model and refuses nonempty model directories.
To predict with your new models, copy the configuration, select the saved
checkpoint prefixes, and use a new `run_root` for that prediction run.

## Outputs and repeat runs

| Path below `run_root` | Contents |
| --- | --- |
| `sightlines/` | Prepared sightlines |
| `cache/` | File list used by all GPU tasks |
| `catalogs/` | Predictions and per-file FITS catalogs |
| `dlacat.fits` | Combined raw CNN catalog after successful prediction |
| `shards/`, `models/` | Training inputs and checkpoints |
| `jobs/` | Submitted scripts, expanded configs, Git commit, diff and status |
| `logs/` | Batch and individual GPU task logs |

Use `squeue -u "$USER"` to check active jobs and inspect their logs. A completed
submission command means that Slurm accepted the job, not that processing
succeeded. Check the batch exit status, warnings and catalog contents before
scientific use. Selected catalog targets absent from the spectra appear as a
warning in the preparation log.

Repeat `predict` with the same configuration to skip existing prediction files,
rebuild missing per-file catalogs and stack the complete file list. If the
wrapper records an extraction/prediction error in `prediction_failed.txt`, fix
the cause and use a new `run_root`; existing files from that attempt may be
incomplete. It cannot certify the contents of arbitrary pre-existing files.
Do not run two jobs for the same stage and output directory concurrently.
Run the stages in order or use `--after`.
Keep the checkout unchanged while jobs are queued or running; saved Git metadata
records the submission state, and jobs execute scripts from that checkout.

The workflow rejects changes to datasets, selection or models within an
existing `run_root`. Resource and wall-time settings can change. Keep model
files and input data fixed under their recorded paths. Existing output trees
created with manual scripts remain usable through the manual commands; start
this wrapper in an empty directory.

Prediction explicitly sets all three models and low-S/N smoothing, and clears
inherited `DESIDLAS_*` overrides. Defaults for peak extraction are
`peak_threshold: 0.2` and `confidence_level: 0.5`; these are not a final catalog
confidence cut. The result precedes the separately trained NHI afterburner.

## Code version and older submit scripts

The supplied NERSC checkout was based on
[`10db3d8`](https://github.com/cosmodesi/desi-dlas/commit/10db3d8403d79f5949b929a525f28371f24f2f93).
Its mock-input patch changed London to IFAE-QL; both inputs now have configuration
templates with path placeholders. Pull the updated `main-unified-lowsnr` branch to obtain
this wrapper; the baseline commit alone does not contain it.

For an existing checkout, preserve local changes first, then use
`git pull --ff-only origin main-unified-lowsnr`. See the
[synchronization notes](QUICKSTART.md#synchronize-code). The optional
`count_training_samples.py` utility is not required for this workflow.

The older filenames `submit_desi_DLAfinder_run.sh` and `submit_train_low.sh`
now forward to this workflow and require a configuration file. Call them with
`bash`, not `sbatch`; they submit the job themselves:

```bash
bash Run_DLAfinder/submit_desi_DLAfinder_run.sh "$SCRATCH/matterhorn.json"
bash Run_DLAfinder/submit_train_low.sh "$SCRATCH/london.json" low1
```

Local verification covers configuration, command arguments, Slurm script syntax,
GPU partitioning and catalog completion logic. It does not replace a Perlmutter
run with the actual spectra, environment and checkpoints.
