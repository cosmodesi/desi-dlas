# Retrain low1, low2 and mid

These commands follow the saved training recipes on `main-unified-lowsnr`.
Replace `DIR_*` with absolute paths and edit the arguments for your experiment.
Use allocated CPUs for preparation and a GPU for each training command.

## Set paths

```bash
module load python
conda activate DIR_CONDA_ENV
export REPO_DIR=DIR_REPO
export SPECTRA_ROOT=DIR_MOCK_SPECTRA
export TRAIN_ROOT=DIR_OUTPUT/retraining
export PYTHONUNBUFFERED=1
mkdir -p "$TRAIN_ROOT/log" "$TRAIN_ROOT/models/low1" \
  "$TRAIN_ROOT/models/low2" "$TRAIN_ROOT/models/mid"
```

Use a DESI-formatted mock, such as CoLoRe, with spectra, zbest and DLA truth
files in `<group>/<pixel>/`. Truth files are needed for labelled training data.
Choose a separate output directory when changing the input mock or sampling.

## Prepare sightlines and shards

```bash
python3 "$REPO_DIR/desidlas/training/make_sightlines_mock.py" \
  --spectra-root "$SPECTRA_ROOT" \
  --out-root "$TRAIN_ROOT/sightlines" \
  --workers 128

python3 "$REPO_DIR/desidlas/training/make_training_shards.py" \
  --sightline-root "$TRAIN_ROOT/sightlines" \
  --out-root "$TRAIN_ROOT/shards" \
  --chunk-size 200 --workers 128 \
  --low-min-s2n 0 --low-mid-s2n 1.5 \
  --low-pos-frac 0.5 --mid-pos-frac 0.5 \
  --low-pos-sample-percent 0.2 --low-smooth
```

Wait for each command to finish successfully before starting the next. Adjust
`--workers` to your allocation. Sightline generation skips existing output files.
If you already have labelled sightlines, point `--sightline-root` at them and
start with shard preparation.

## Train low1

```bash
cd "$TRAIN_ROOT/models/low1"
python3 "$REPO_DIR/desidlas/training/training.py" \
  -r "$TRAIN_ROOT/shards/low1/*_*.npy" \
  -e "$TRAIN_ROOT/shards/low1/*_*.npy" \
  -c "$TRAIN_ROOT/models/low1/current" \
  -o "$TRAIN_ROOT/models/low1/batch_results.csv" \
  -t 600 -m 4 --split 0.2 \
  --training-iters 200000 --learning-rate 1e-5 --pos-weight 1.0 \
  --use-focal --focal-gamma 2.0 --focal-alpha 0.5 \
  --lr-decay-steps 200000 --lr-warmup-steps 20000 --lr-min-ratio 0.1 \
  --clip-norm 5.0 --coldensity-center 20.5 \
  --offset-loss-weight 0.1 --coldensity-loss-weight 5.0 \
  > "$TRAIN_ROOT/log/low1_train_lowsnr.out" 2>&1
```

## Train low2

```bash
cd "$TRAIN_ROOT/models/low2"
python3 "$REPO_DIR/desidlas/training/training.py" \
  -r "$TRAIN_ROOT/shards/low2/*_*.npy" \
  -e "$TRAIN_ROOT/shards/low2/*_*.npy" \
  -c "$TRAIN_ROOT/models/low2/current" \
  -o "$TRAIN_ROOT/models/low2/batch_results.csv" \
  -t 600 -m 4 --split 0.2 \
  --training-iters 500000 --learning-rate 1e-5 --pos-weight 1.0 \
  --use-focal --focal-gamma 2.0 --focal-alpha 0.5 \
  --lr-decay-steps 500000 --lr-warmup-steps 20000 --lr-min-ratio 0.1 \
  --clip-norm 5.0 --coldensity-center 20.5 \
  --offset-loss-weight 0.1 --coldensity-loss-weight 5.0 \
  > "$TRAIN_ROOT/log/low2_train_lowsnr.out" 2>&1
```

## Train mid

```bash
cd "$TRAIN_ROOT/models/mid"
python3 "$REPO_DIR/desidlas/training/training.py" \
  -r "$TRAIN_ROOT/shards/mid/*_*.npy" \
  -e "$TRAIN_ROOT/shards/mid/*_*.npy" \
  -c "$TRAIN_ROOT/models/mid/current" \
  -o "$TRAIN_ROOT/models/mid/batch_results.csv" \
  -t 400 -m 1 --split 0.2 \
  --training-iters 800000 --learning-rate 5e-5 \
  --use-focal --focal-gamma 2.0 --focal-alpha 0.25 \
  --lr-decay-steps 800000 --lr-warmup-steps 20000 --lr-min-ratio 0.1 \
  --clip-norm 5.0 \
  > "$TRAIN_ROOT/log/mid_train.out" 2>&1
```

The low1/low2 commands use the latest saved smoothed low-S/N recipe. The mid
command is the saved 800,000-step recipe; its later 300,000-step variant kept
`--lr-decay-steps 800000`. Choose the run length for your experiment. These
commands do not reconstruct the full training history of the example checkpoints.

The quoted globs are expanded by the training script. With `--split 0.2`, it
splits the files matched by `-r` into training and validation sets with default
seed 42, overriding `-e`. This is a split by shard file, not an independent mock
test. The separate working directories and `-o` paths keep training logs and
CSV output from different bins from overwriting one another.

For batch submission, edit [submit_train_low.sh](submit_train_low.sh) and call
`sbatch` on your copy. It contains the same low1 command. For low2, change
`BIN=low2` and `TRAINING_ITERS=500000`. To submit mid, use the mid command above
inside a GPU job. Adjust the account, resources, wall time and log paths.

## Continue training and use new checkpoints

To load an existing model, add `-l DIR_MODELS/low1/current_199999` to the matching
training command. Keep its input dimensions and loss settings, and choose a
new output prefix with `-c`. `--training-iters` is the number of loop iterations
for this invocation; saved step suffixes restart from zero.

For prediction, set `DESIDLAS_CKPT_LOW1`, `DESIDLAS_CKPT_LOW2` and
`DESIDLAS_CKPT_MID` to the selected checkpoint prefixes, without `.ckpt`.
Keep `DESIDLAS_LOW_SMOOTH=1` for the 600 × 4 low-bin models trained here.
The 500,000-step low2 training recipe and the `current_200000` low2 checkpoint
in the prediction example are separate choices; select checkpoints using your
validation results. See the [run commands](README.md) and
[model reference](../TRAINING_OVERVIEW.md) for details.
