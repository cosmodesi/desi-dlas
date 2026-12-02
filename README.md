# desi-dlas

DLA finders for DESI spectra. Run mock or observational data on Perlmutter,
or retrain the three S/N models.

**Use the `main-unified-lowsnr` branch for this workflow.**
[Collaborator guide](Run_DLAfinder/WORKFLOW.md) ·
[Manual commands](Run_DLAfinder/QUICKSTART.md) ·
[Model overview](TRAINING_OVERVIEW.md)

## Start here: Matterhorn data

You need a NERSC account, a DESI allocation, and access to the input spectra,
QSO catalog, Conda environment and model checkpoints. Matterhorn data are not
publicly released. The examples use `DIR_*` placeholders for site paths;
fill them with locations you are authorized to access.

```bash
git clone --branch main-unified-lowsnr https://github.com/cosmodesi/desi-dlas.git
cd desi-dlas
module load python
cp Run_DLAfinder/examples/matterhorn.json "$SCRATCH/matterhorn.json"
```

Edit `$SCRATCH/matterhorn.json`: replace every `DIR_*` placeholder with your own
absolute path, check catalog/checkpoint filenames and allocation accounts, and
choose a new output directory. The [path guide](Run_DLAfinder/WORKFLOW.md#fill-in-your-paths)
explains each placeholder. Then run from a login node:

```bash
# Prepare sightlines on CPU.
python3 Run_DLAfinder/run_workflow.py "$SCRATCH/matterhorn.json" prepare --submit
# After preparation succeeds, predict on GPUs and combine the catalogs.
python3 Run_DLAfinder/run_workflow.py "$SCRATCH/matterhorn.json" predict --submit
```

Omit `--submit` to preview a job without running it. Jobs activate the configured
environment automatically; prediction counts the input files and distributes
them over four GPUs. Check job status and logs under `<run_root>/logs/`.

The output is **`<run_root>/dlacat.fits`**, a raw CNN catalog; applying the NHI
afterburner is a separate step. The new submission layer has local tests and
still needs an end-to-end Perlmutter run.

## Choose another task

| Task | Instructions |
| --- | --- |
| Matterhorn main/dark data | [Example above](#start-here-matterhorn-data) and [configuration](Run_DLAfinder/examples/matterhorn.json) |
| London, IFAE-QL or Saclay mock | [Configurations and commands](Run_DLAfinder/WORKFLOW.md#predict-a-mock) |
| Retrain low1, low2 and mid CNNs | [Training sequence and defaults](Run_DLAfinder/WORKFLOW.md#retrain-on-a-mock) |
| Individual commands or checkpoint continuation | [Manual guide](Run_DLAfinder/QUICKSTART.md) |

To queue a stage while the preceding job runs, add `--after JOB_ID`, replacing
`JOB_ID` with that job's printed number. Slurm starts it only after the preceding
job succeeds. See the [collaborator guide](Run_DLAfinder/WORKFLOW.md) for all stages.

## Authors

Contributors: Jiaqi Zou, Ben Wang, Z. Cai and J. Xavier Prochaska.
Currently maintained by Ting Tan.
