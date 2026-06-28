<!-- source: README.md §1.2 Quantization, src/nnx/quantize/ -->

# Quantization

`nnx.quantize` provides two complementary entry points for reducing model footprint and inference cost, both backed by `torchao`:

- **PTQ INT8** (`quantize_int8`) — one call, no calibration data, no retraining. Converts every `nn.Linear`'s weight to int8 per-channel. The quantized model is a drop-in for inference and ONNX export.
- **QAT 8da4w** (`qat_train_step_factory` + `QATLifecycleCallback`) — inserts fake-quant ops during training, then converts to true int4/int8 quantized modules at `on_train_end`. Recovers accuracy lost to aggressive low-bit schemes at the cost of one training run.

## Install

```bash
pip install "thekaveh-nnx[quantize]"
```

Pulls in `torchao>=0.17`. Both PTQ and QAT route through `torchao` — the import is deferred to each function's call site, so `import nnx.quantize` works without `torchao` installed; the `ImportError` surfaces at call time.

## PTQ INT8 — `quantize_int8`

```python
quantize_int8(model: NNModel) -> NNModel
```

Deep-copies `model.net` and applies `torchao.quantization.quantize_(net, Int8WeightOnlyConfig())` to the copy. Every `nn.Linear`'s weight becomes an `AffineQuantizedTensor` (int8 per-output-channel, symmetric); activations stay FP32 — only the weights are stored in int8.

The original `model` is **untouched**. The returned `NNModel` shares every other attribute (`params`, `net_params`, `device`, `loss_fn`) with the original — only `net` is the quantized copy.

```python
from nnx import quantize_int8

model_q = quantize_int8(model)       # returns a new NNModel
# model.net is still FP32
# model_q.net has AffineQuantizedTensor weights

acc_fp32 = _val_accuracy(model,   val_loader)
acc_int8 = _val_accuracy(model_q, val_loader)
print(f"accuracy delta: {(acc_int8 - acc_fp32)*100:+.2f} pp")
```

Typical results at production scale (transformer / ResNet): ~4× smaller weights with sub-percent accuracy drop on classification tasks. For small networks (width < 64), the per-channel metadata overhead can exceed the weight savings.

The quantized model supports `predict`, `evaluate`, and `to_onnx` exactly like the original. Calling `train` on a quantized model is not supported — use QAT for training workflows.

## QAT 8da4w

QAT trains with fake-quant ops in the forward pass so the network learns to be robust to int4/int8 rounding, then converts to true quantized modules at training end. The two pieces are companions and must be used together:

```python
from nnx.quantize import QATLifecycleCallback, qat_train_step_factory

callback = QATLifecycleCallback(qat_config="8da4w", groupsize=32)
step_fn  = qat_train_step_factory(qat_config="8da4w")

model.train(
    params=train_params,
    callbacks=[callback],
    train_step_fn=step_fn,
)
# After training: model.net IS the converted quantized model.
```

### `qat_train_step_factory`

```python
qat_train_step_factory(
    base_step=None,        # None -> default_train_step (supervised)
    qat_config="8da4w",    # only supported config currently
) -> TrainStepFn
```

Returns a `TrainStepFn` for `NNModel.train(train_step_fn=...)`. Validates `qat_config` eagerly — a typo surfaces at construction time, not mid-training. The per-batch step is identical to `base_step` (or the supervised default); the fake-quant ops are inserted by `QATLifecycleCallback.on_train_begin`, not the step function.

Pass a custom `base_step` to combine QAT with knowledge distillation or mixup — the fake-quant ops live in the model graph, so any standard step picks them up transparently.

Currently only `"8da4w"` is supported (int8 dynamic per-token activations + int4 grouped per-channel weights, `Int8DynActInt4WeightQATQuantizer`).

### `QATLifecycleCallback`

```python
QATLifecycleCallback(
    qat_config="8da4w",
    *,
    groupsize=32,   # int4 weight group size; 128/256 for larger models
)
```

Manages the `prepare`/`convert` lifecycle around `NNModel.train`:

- **`on_train_begin`** — calls `quantizer.prepare(model.net)` in place: swaps every eligible `nn.Linear` for its fake-quantized counterpart.
- **`on_train_end`** — calls `quantizer.convert(model.net)` in place: replaces fake-quantized layers with truly-quantized int4/int8 modules. After this, `model.net` is the production quantized model.

Instance attributes: `qat_config`, `groupsize`, `quantizer` (resolved torchao quantizer), `is_prepared`, `is_converted`. Both lifecycle methods are idempotent — safe if called more than once.

`groupsize=32` is small enough for toy networks (hidden width 64 is divisible by 32). Larger groupsizes (128, 256) give better compression at a small accuracy cost on production models.

## Choosing PTQ vs. QAT

| | PTQ INT8 | QAT 8da4w |
|---|---|---|
| Retraining required | No | Yes (one additional run) |
| Calibration data | None | Training data |
| Bit depth | INT8 weights / FP32 activations | INT4 weights / INT8 dynamic activations |
| Accuracy recovery | Good for most classification | Best for aggressive low-bit |
| API | `quantize_int8(model)` | `qat_train_step_factory` + `QATLifecycleCallback` |

## Full QAT example

```python
import torch
from torch.utils.data import DataLoader, TensorDataset
from nnx import (
    Activations, Devices, Losses, Nets,
    NNModel, NNModelParams, NNOptimParams, NNParams,
    NNSchedulerParams, NNTrainParams, Optims, set_seed,
)
from nnx.quantize import QATLifecycleCallback, qat_train_step_factory

set_seed(0)

# Build a classifier (hidden_dim >= 32 required for 8da4w groupsize=32)
model = NNModel(
    net_params=NNParams(input_dim=32, output_dim=3, hidden_dims=[128, 64],
                        dropout_prob=0.0, activation=Activations.RELU),
    params=NNModelParams(net=Nets.FEED_FWD, device=Devices.CPU, loss=Losses.CROSS_ENTROPY),
)

X = torch.randn(512, 32);  proj = torch.randn(32, 3);  y = (X @ proj).argmax(dim=1)
loader = DataLoader(TensorDataset(X, y), batch_size=32, shuffle=True)

callback = QATLifecycleCallback(qat_config="8da4w", groupsize=32)
step_fn  = qat_train_step_factory(qat_config="8da4w")

model.train(
    params=NNTrainParams(
        n_epochs=5,
        train_loader=loader,
        optim=NNOptimParams(name=Optims.ADAM, max_lr=1e-2, weight_decay=0.0, momentum=(0.9, 0.999)),
        scheduler=NNSchedulerParams(min_lr=1e-7, factor=0.5, patience=2, cooldown=1, threshold=1e-3),
    ),
    callbacks=[callback],
    train_step_fn=step_fn,
)
# model.net is now the converted int4/int8 quantized model
print(f"prepared={callback.is_prepared}, converted={callback.is_converted}")
```

See [`examples/12_quantize_int8.py`](https://github.com/thekaveh/NNx/blob/main/examples/12_quantize_int8.py) for a full PTQ comparison (FP32 vs INT8 accuracy + state-dict size).

## Reference

| Symbol | Kind | Description |
|---|---|---|
| `quantize_int8` | Function | PTQ INT8 weight-only; deep-copies `model.net`; returns new `NNModel` with `AffineQuantizedTensor` weights; original untouched |
| `qat_train_step_factory` | Function | Returns a `TrainStepFn`; validates `qat_config` eagerly; per-batch step wraps `base_step` or `default_train_step` |
| `QATLifecycleCallback` | `Callback` subclass | Manages `prepare`/`convert`; `on_train_begin` inserts fake-quant in place; `on_train_end` converts to real quantized modules |

## See it in practice

Worked end-to-end in [ml-lab](https://github.com/thekaveh/ml-lab):

- [quantization-mnist-ffnn-pytorch](https://github.com/thekaveh/ml-lab/blob/main/quantization-mnist-ffnn-pytorch/notebook.ipynb) — runs PTQ with `quantize_int8` and QAT with `qat_train_step_factory` + `QATLifecycleCallback` on a MNIST `FeedFwdNN`.

## See also

- [[Pruning]] · [[Fine-Tuning]] · [[Training-Loop-and-Callbacks]] · [API reference](https://thekaveh.github.io/NNx/api/) · [source](https://github.com/thekaveh/NNx/blob/main/src/nnx/quantize/)
