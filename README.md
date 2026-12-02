# desi-dlas

Find damped Lyα absorbers in DESI spectra with CNNs. Use the
`main-unified-lowsnr` branch for mock prediction, observational data and retraining.

| Task | Commands |
| --- | --- |
| Run a CoLoRe mock | [Prepare sightlines and predict](Run_DLAfinder/README.md#colore-mock) |
| Run observational data | [Select QSOs, prepare sightlines and predict](Run_DLAfinder/README.md#observational-data) |
| Retrain low1, low2 and mid | [Training commands](Run_DLAfinder/README-training.md) |
| Submit a four-GPU job | [Editable sbatch script](Run_DLAfinder/submit_desi_DLAfinder_run.sh) |

## Get the code

```bash
git clone --branch main-unified-lowsnr https://github.com/cosmodesi/desi-dlas.git
cd desi-dlas
module load python
conda activate DIR_CONDA_ENV
```

Replace every `DIR_*` with your own absolute path. Use a working scientific
environment and compatible checkpoints supplied by your team; neither is included
in Git. `pip install -e .` alone does not install all runtime dependencies.
Run preparation on allocated CPUs and prediction/training on allocated GPUs.

## Example: predict prepared CoLoRe mock sightlines

After [preparing the sightlines](Run_DLAfinder/README.md#colore-mock), run:

```bash
export DESIDLAS_CKPT_LOW1=DIR_MODELS/low1/current_199999
export DESIDLAS_CKPT_LOW2=DIR_MODELS/low2/current_200000
export DESIDLAS_CKPT_MID=DIR_MODELS/mid/current_460000
export DESIDLAS_LOW_SMOOTH=1

python3 Run_DLAfinder/desi_DLAfinder_run.py \
  --data-type mock \
  --spectra-root DIR_MOCK_SPECTRA \
  --sightline-root DIR_OUTPUT/colore_mock/sightlines \
  --list-cache-root DIR_OUTPUT/colore_mock/data \
  --release colore_mock --rebuild-list \
  --value 0 --length 1 \
  --batch-size 512 --max-windows 16384 \
  --scratch-out DIR_OUTPUT/colore_mock/dlacat
```

This processes the first file. Remove `--length 1` to process the full list, or
set `--value` and `--length` for your own range. Edit paths, models and options
directly in the commands or the `sbatch` examples.

See the [run guide](Run_DLAfinder/README.md) for outputs, multi-GPU prediction
and repeat runs, and the [model reference](TRAINING_OVERVIEW.md) for input
dimensions and losses.

## Authors

Contributors: Jiaqi Zou, Ben Wang, Z. Cai and J. Xavier Prochaska.
Currently maintained by Ting Tan.
