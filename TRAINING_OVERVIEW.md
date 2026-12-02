# CNN model and preprocessing reference

For job submission and current recipe settings, use the
[run guide](Run_DLAfinder/README.md) and
[retraining guide](Run_DLAfinder/README-training.md).

## Inputs and S/N bins

| Bin | Training selection | Window | Channels |
| --- | --- | --- | --- |
| low1 | 0 ≤ S/N < 1.5 | 600 pixels | Raw + median widths 3, 7, 15 |
| low2 | 1.5 ≤ S/N < 3 | 600 pixels | Raw + median widths 3, 7, 15 |
| mid | S/N ≥ 3 | 400 pixels | Raw |

These are the settings in the command examples. The shard script also
supports raw low-S/N inputs; that mode requires matching model dimensions and
prediction settings. The examples enable `--low-smooth` for training shards
and `DESIDLAS_LOW_SMOOTH=1` for prediction.

Sources: [shard preparation](desidlas/training/make_training_shards.py),
[preprocessing](desidlas/datasets/preprocess.py),
[window constants](desidlas/dla_cnn/defs.py),
[GPU prediction](desidlas/prediction/multiprocess_partprediction_gpu.py).

## Network and losses

The model uses three convolution/pooling blocks, a shared fully connected layer,
and three heads: classification, pixel offset and log column density. Training
uses TensorFlow's TF1 graph/session interface through `tf.compat.v1`.

| Layer | Kernel / filters / stride, or neurons |
| --- | --- |
| Convolution 1 | 40 / 100 / 5 |
| Convolution 2 | 32 / 256 / 2 |
| Convolution 3 | 20 / 128 / 1 |
| Pooling 1, 2, 3 | Kernel/stride: 7/1, 4/5, 6/6 |
| Shared fully connected | 500 |
| Head hidden layers | 700 / 500 / 150 |
| Each head output | 1 |

Base parameters include training batch size 400, dropout keep probability 0.9
and L2 penalty 0.005. The training commands override learning rate, training steps
and loss settings with the recipe in the retraining guide; the base parameter
file alone does not describe the submitted training job.

Classification supports weighted cross-entropy or focal loss. Offset and
column-density losses use positive-sample masks. The model supports an NHI
center, per-head loss weights, Adam, warm-up/cosine learning-rate schedules and
gradient clipping. Its column-density output adds the configured center back
before reporting absolute log NHI.

Sources: [model](desidlas/training/model.py),
[base parameters](desidlas/training/parameterset.py),
[training CLI](desidlas/training/training.py),
[training commands](Run_DLAfinder/README-training.md).

## Shards and validation

Each shard contains entries keyed by sightline ID, with flux windows,
classifier labels, offsets and column densities. The loader handles raw windows
and channel stacks. Sampling balances positive/negative windows within a
sightline; it is not a global rebalance of the input survey.

`training.py --split 0.2` splits shard filenames into train/validation lists.
A separate validation study is needed to establish independence at sightline or mock level.
For checkpoint comparisons, record the input mock, sampling settings, split,
model parameters and code revision.

Sources: [dataset creation](desidlas/datasets/get_dataset.py),
[label/window generation](desidlas/datasets/datasetting.py),
[loader](desidlas/data_model/Dataset.py).

## Prediction outputs

Supply all three checkpoint prefixes through `DESIDLAS_CKPT_LOW1`,
`DESIDLAS_CKPT_LOW2` and `DESIDLAS_CKPT_MID`. The prediction examples set
`DESIDLAS_LOW_SMOOTH=1`. Per-bin `DESIDLAS_*` dimension and smoothing overrides
in your shell take precedence; keep them consistent with the chosen models.
Peak extraction defaults are `peak_threshold = 0.2` and
`confidence_level = 0.5`; these are not a final catalog confidence cut.
The combined FITS catalog contains the raw CNN results. Applying the separately
trained NHI afterburner is a subsequent analysis step.

Sources: [catalog extraction](desidlas/prediction/pred_sightline.py),
[prediction analysis](desidlas/prediction/analyze_prediction.py).
