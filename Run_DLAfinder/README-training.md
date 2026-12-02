# Retrain the low1, low2 and mid CNNs

Use the [CoLoRe mock INI template](examples/colore_mock.ini), filled as described
in the [run guide](README.md#fill-in-your-paths). The same sequence accepts other
DESI-formatted mocks with spectra, zbest and truth files. Choose a new `run_root`
for each training experiment.

## Submit the stages

Run from the repository root. Submit each next stage after its prerequisite
succeeds, or add `--after JOB_ID` with the actual prerequisite job number.

```bash
cp Run_DLAfinder/examples/colore_mock.ini "$SCRATCH/retrain.ini"
# Edit paths, allocation accounts and training settings first.
python3 Run_DLAfinder/run_workflow.py "$SCRATCH/retrain.ini" prepare --submit
# After prepare succeeds:
python3 Run_DLAfinder/run_workflow.py "$SCRATCH/retrain.ini" shards --submit
# After shards succeeds, these three jobs can run independently:
python3 Run_DLAfinder/run_workflow.py "$SCRATCH/retrain.ini" train --bucket low1 --submit
python3 Run_DLAfinder/run_workflow.py "$SCRATCH/retrain.ini" train --bucket low2 --submit
python3 Run_DLAfinder/run_workflow.py "$SCRATCH/retrain.ini" train --bucket mid --submit
```

`prepare` and `shards` use CPU workers. Each `train` job uses one GPU and writes
its checkpoints, metrics and training log under `<run_root>/models/<bucket>/`.
The three `[models]` paths are for prediction with existing checkpoints; fresh
training writes new checkpoints below `run_root`. For training only, you can
remove the entire `[models]` section instead of supplying existing checkpoints.

## Current recipe

| Setting | low1 | low2 | mid |
| --- | --- | --- | --- |
| S/N selection | 0 ≤ S/N < 1.5 | 1.5 ≤ S/N < 3 | S/N ≥ 3 |
| Input | 600 pixels × 4 channels | 600 pixels × 4 channels | 400 pixels × 1 channel |
| Channels | Raw + median widths 3, 7, 15 | Raw + median widths 3, 7, 15 | Raw |
| Training steps | 200,000 | 500,000 | 800,000 |
| Learning rate | 1e-5 | 1e-5 | 5e-5 |
| Focal α | 0.5 | 0.5 | 0.25 |
| Positive-label width fraction | 0.2 | 0.2 | 0.3 |
| NHI center | 20.5 | 20.5 | 0 |
| Offset / NHI loss weights | 0.1 / 5 | 0.1 / 5 | 1 / 1 |

Shard preparation uses chunk size 200 and a target positive fraction of 0.5
in each bin. Training uses focal γ = 2, positive weight 1, cosine decay over
the configured training steps, 20,000 warm-up steps, minimum LR ratio 0.1 and
gradient clipping at 5. The classifier loss weight is 1.

Each bin uses a 20% validation split by shard file with seed 42. The wrapper
requires at least five shard files per bin. This separates file lists; it does
not establish an independent test sample or prove that sightline IDs cannot
overlap across shards. These defaults are a training recipe, not an exact
reconstruction of an existing checkpoint's training history.

Edit steps and learning rate in the relevant INI section:

```ini
[training.low1]
steps = 200000
lr = 1e-5
```

The workflow fixes the other recipe settings above. To experiment with different
sampling or losses, use the [individual commands](CLI_REFERENCE.md) and record
the changed options. Model architecture and source references are in the
[model overview](../TRAINING_OVERVIEW.md).

## Continue training or use new models

The batch wrapper starts fresh models and refuses a nonempty model output
directory. To continue a checkpoint, use `training.py -l PREFIX` as described in
the [CLI reference](CLI_REFERENCE.md#continue-a-training-checkpoint). Supply the
same input dimensions and training settings; `--training-iters` counts additional
steps for that invocation.

For prediction with new checkpoints, copy your INI file, set all three `[models]`
prefixes to the saved models and choose a new `run_root`. The workflow configures
600 × 4 low-bin inputs and 400 × 1 mid inputs. Check that your models match these
dimensions. Checkpoints trained with other dimensions need the manual interface.
