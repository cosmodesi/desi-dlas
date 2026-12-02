# desi-dlas

Find damped Lyα absorbers in DESI spectra with CNNs. Run mock or observational
data on Perlmutter, or retrain the three S/N models.

**Use the `main-unified-lowsnr` branch for this workflow.**
[Full instructions](Run_DLAfinder/WORKFLOW.md) ·
[Manual commands](Run_DLAfinder/QUICKSTART.md) ·
[Model overview](TRAINING_OVERVIEW.md)

## Start here: Matterhorn data

You need a NERSC account, a DESI allocation, and read access to the spectra,
QSO catalog, Conda environment and checkpoints in the example configuration.
The model files and environment are stored at NERSC, outside this repository.

```bash
git clone --branch main-unified-lowsnr https://github.com/cosmodesi/desi-dlas.git
cd desi-dlas
module load python
cp Run_DLAfinder/examples/matterhorn.json "$SCRATCH/matterhorn.json"
```

Edit `$SCRATCH/matterhorn.json`: check the input paths, `conda_env`, three
`models` prefixes and allocation accounts. Set `run_root` to a new directory
under your scratch space. `${SCRATCH}` in the JSON expands automatically.

Preview the CPU job, then submit it from the login node:

```bash
python3 Run_DLAfinder/run_workflow.py "$SCRATCH/matterhorn.json" prepare
python3 Run_DLAfinder/run_workflow.py "$SCRATCH/matterhorn.json" prepare --submit
```

After preparation succeeds, submit prediction:

```bash
python3 Run_DLAfinder/run_workflow.py "$SCRATCH/matterhorn.json" predict --submit
```

The script counts input files, distributes them over four GPUs, and combines
the per-file catalogs into **`<run_root>/dlacat.fits`**. Check job status and logs
under `<run_root>/logs/`. To queue prediction while preparation runs, add
`--after JOB_ID`, replacing `JOB_ID` with the printed preparation job number.
Jobs activate the configured environment automatically.

This output is the raw CNN catalog; applying the NHI afterburner is a separate
step. The new submission layer has local tests; a Perlmutter end-to-end run
is still needed.

## Choose another task

| Task | Example configuration | Stages, in order |
| --- | --- | --- |
| Matterhorn main/dark data | [matterhorn.json](Run_DLAfinder/examples/matterhorn.json) | `prepare` → `predict` |
| London Y3 v5.9.5 mock | [london.json](Run_DLAfinder/examples/london.json) | `prepare` → `predict` |
| IFAE-QL Y3 v1.0.5 mock | [ifaeql.json](Run_DLAfinder/examples/ifaeql.json) | `prepare` → `predict` |
| Saclay Y3 v4.7.5 mock | [saclay.json](Run_DLAfinder/examples/saclay.json) | `prepare` → `predict` |
| Retrain on a mock | Any mock configuration above | `prepare` → `shards` → `train --bucket low1`, `low2`, `mid` |

Use the same command with the chosen configuration and stage. Each `--submit`
queues one job. See the [retraining example](Run_DLAfinder/WORKFLOW.md#retrain-on-a-mock)
for the complete sequence and training defaults.

## Authors

Contributors: Jiaqi Zou, Ben Wang, Z. Cai and J. Xavier Prochaska.
Currently maintained by Ting Tan.
