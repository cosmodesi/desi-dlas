# desi-dlas

Find damped Lyα absorbers in DESI spectra with CNNs. Use the
`main-unified-lowsnr` branch for mock prediction, observational data and retraining.

[Run guide](Run_DLAfinder/README.md) ·
[Retraining](Run_DLAfinder/README-training.md) ·
[Model details](TRAINING_OVERVIEW.md)

## Start here: CoLoRe mock

You need a NERSC allocation, a working scientific environment and compatible
checkpoints. The example expects DESI-formatted mock spectra, zbest and truth
FITS files in group/pixel directories. All site paths use `DIR_*` placeholders.

```bash
git clone --branch main-unified-lowsnr https://github.com/cosmodesi/desi-dlas.git
cd desi-dlas
module load python
cp Run_DLAfinder/examples/colore_mock.ini "$SCRATCH/colore_mock.ini"
```

Edit `$SCRATCH/colore_mock.ini`: fill your paths, check the checkpoint filenames
and allocation accounts, and choose a new output directory. Then submit from
the login node:

```bash
# Prepare labelled sightlines on CPU.
python3 Run_DLAfinder/run_workflow.py "$SCRATCH/colore_mock.ini" prepare --submit
# After preparation succeeds, predict on GPUs and combine the catalogs.
python3 Run_DLAfinder/run_workflow.py "$SCRATCH/colore_mock.ini" predict --submit
```

Omit `--submit` to preview a job. Jobs activate the configured environment,
count input files and distribute prediction across the configured GPUs.
The result is **`<run_root>/dlacat.fits`**, the raw CNN catalog; apply the
separately trained NHI afterburner afterwards if needed.

| Task | Where to start |
| --- | --- |
| Predict a CoLoRe mock | [Run guide](Run_DLAfinder/README.md#run-a-colore-mock) and [INI template](Run_DLAfinder/examples/colore_mock.ini) |
| Predict observational data | [Data instructions](Run_DLAfinder/README.md#run-observational-data) and [INI template](Run_DLAfinder/examples/data.ini) |
| Retrain low1, low2 and mid | [Training sequence and defaults](Run_DLAfinder/README-training.md) |
| Run individual Python commands | [CLI reference](Run_DLAfinder/CLI_REFERENCE.md) |

The submission workflow has local tests. An end-to-end Perlmutter run with
the configured data, environment and checkpoints is still required.

## Authors

Contributors: Jiaqi Zou, Ben Wang, Z. Cai and J. Xavier Prochaska.
Currently maintained by Ting Tan.
