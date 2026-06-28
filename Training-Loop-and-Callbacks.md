<!-- source: docs/concepts.md §5–6, README.md §1.2 Callbacks, src/nnx/nn/callbacks.py, src/nnx/nn/nn_model.py -->

# Training Loop and Callbacks

`NNModel` is the primary user-facing class in NNx. It owns the supervised training loop (batch dispatch, LR scheduling, checkpoint cadence, callback bus) and exposes `evaluate()` and `predict()` for inference. The `train_step_fn` hook lets you replace the default supervised step with any custom forward/backward logic without touching any other loop machinery.

---

## NNModel

`NNModel(net_params: NNParams, params: NNModelParams)` constructs and holds the network (`model.net`) and is the entry point for training, evaluation, prediction, and persistence.

**Key methods:**

| Method | Returns | Description |
|--------|---------|-------------|
| `model.train(params: NNTrainParams, train_step_fn=None, callbacks=None)` | `NNRun` | Runs the full training loop; returns a saved run. |
| `model.evaluate(loader, extra_metrics=None)` | `NNEvaluationDataPoint` | Non-destructive: snaps eval mode, restores training mode on exit. |
| `model.predict(X)` | `PredictResult` | Non-destructive: snaps eval mode, restores on exit. |
| `model.freeze(*patterns)` | `int` | Freezes parameters matching glob patterns; returns count of params frozen. |
| `model.unfreeze(*patterns)` | `int` | Unfreezes matching parameters; returns count of params unfrozen. |
| `model.to_onnx(path, example_input)` | — | Exports to ONNX (non-destructive). |
| `NNModel.from_checkpoint(checkpoint)` | `NNModel` | Reconstructs a model from an `NNCheckpoint`. |

All inference helpers (`evaluate`, `predict`, `to_onnx`) are non-destructive: they snapshot `model.net.training` mode, run their logic under `eval()`, and restore the original mode inside a `try/finally` — so a `train → evaluate → train-more` loop never strands the model in `.eval()` mode.

---

## PredictResult

`model.predict(X)` returns a `PredictResult` named-tuple with two fields:

```python
result = model.predict(X=X_val.numpy())
result.logits   # raw logits tensor (B, output_dim)
result.classes  # argmax class indices tensor (B,)
```

```python
from nnx import NNModel
import torch

# After training:
logits, classes = model.predict(X=torch.randn(16, 8).numpy())
```

---

## Default training step and the train_step_fn hook

### default_train_step

`default_train_step(ctx: TrainStepContext) → NNEvaluationDataPoint` is the built-in supervised step: `loss_fn(net(X), Y)` → backward → `optimizer.step()`, with inline NaN guard, gradient clipping, and gradient accumulation. It is the function the loop calls when no `train_step_fn` is supplied.

You can call it explicitly from inside a custom step to add logging on top of the standard logic:

```python
from nnx import default_train_step, TrainStepContext, NNEvaluationDataPoint

def my_step(ctx: TrainStepContext) -> NNEvaluationDataPoint:
    edp = default_train_step(ctx)          # run the standard step
    print(f"  custom log: loss={edp.loss:.4f}")
    return edp

model.train(params=train_params, train_step_fn=my_step)
```

### TrainStepFn

`TrainStepFn = Callable[[TrainStepContext], NNEvaluationDataPoint]` — the type alias for any custom step function. Pass it as `train_step_fn=` to `model.train()`.

### TrainStepContext

`TrainStepContext` is a frozen dataclass delivered to the step function each batch:

| Field | Type | Description |
|-------|------|-------------|
| `model` | `NNModel` | The model being trained |
| `batch` | any | Raw batch from the DataLoader |
| `optimizer` | `torch.optim.Optimizer` | Active optimizer |
| `grad_clip_norm` | `Optional[float]` | From `NNOptimParams.grad_clip_norm`; honor it in custom steps |
| `accumulate_grad_batches` | `int` | Gradient accumulation factor |
| `scaler` | `Optional[GradScaler]` | AMP scaler; `None` on CPU/MPS |
| `batch_idx` | `int` | Batch index within the current epoch |
| `epoch_idx` | `int` | Current epoch index |
| `extra_metrics` | `Optional[Mapping]` | User-supplied metric callables |

The hook owns the full per-batch update — `zero_grad`, forward, loss, backward, `optimizer.step`, NaN guard, AMP, and accumulation. `ctx` carries the relevant knobs; honoring them is on you.

**Custom step example (VAE):**

```python
import torch.nn.functional as F
from nnx import TrainStepContext, NNEvaluationDataPoint

def vae_step(ctx: TrainStepContext) -> NNEvaluationDataPoint:
    ctx.model.net.zero_grad()
    X, _ = ctx.model.net.unpack_batch(ctx.batch)
    X = tuple(x.to(ctx.model.device) for x in X)
    recon, mu, logvar = ctx.model.net(*X)
    recon_loss = F.mse_loss(recon, X[0])
    kl = -0.5 * torch.sum(1 + logvar - mu**2 - logvar.exp())
    loss = recon_loss + kl
    loss.backward()
    ctx.optimizer.step()
    return NNEvaluationDataPoint(
        f1=0, recall=0, accuracy=0, precision=0,
        loss=float(loss.detach()),
        extra={"recon": float(recon_loss), "kl": float(kl)},
    )

model.train(params=train_params, train_step_fn=vae_step)
```

---

## Callbacks

`Callback` is the base class for training lifecycle hooks. All four hook methods receive a `_CallbackContext` object and are no-ops by default:

```python
class Callback:
    def on_train_begin(self, ctx): ...
    def on_epoch_begin(self, ctx): ...
    def on_epoch_end(self, ctx): ...
    def on_train_end(self, ctx): ...
```

The context object carries: `ctx.model`, `ctx.run`, `ctx.optimizer`, `ctx.epoch`, `ctx.idp` (current `NNIterationDataPoint`), `ctx.idps` (running list), and `ctx.should_stop` (set to `True` to break training).

Pass a list of callback instances to `model.train(callbacks=[...])`.

### Legacy callable support

A plain `Callable[[List[NNIterationDataPoint]], None]` is still accepted — it is wrapped internally in `_LegacyCallback` which calls it on `on_epoch_end` with the running `idps` list, preceded by `IPython.display.clear_output(wait=True)`. Old notebook code keeps working.

---

## EarlyStopping

Stops training when a monitored metric stops improving.

```python
from nnx import EarlyStopping

cb = EarlyStopping(
    monitor="val_edp.error",   # or "val_edp.loss", "train_edp.error", etc.
    patience=10,
    min_delta=0.0,
    mode="min",                # "min" for loss/error; "max" for accuracy/f1
)
model.train(params=train_params, callbacks=[cb])
```

State (`_best`, `_wait`) resets at `on_train_begin` so the same instance can be reused across multiple `train()` calls.

---

## LRMonitor

Logs the current learning rate each epoch. Access history after training:

```python
from nnx import LRMonitor

lr_cb = LRMonitor()
model.train(params=train_params, callbacks=[lr_cb])
print(lr_cb.history)   # [0.01, 0.009, ...]
```

---

## ModelCheckpoint

Saves a custom-tagged checkpoint at user-specified epoch indices, outside the standard `FIRST/Q1/Q2/Q3/LAST/BEST` cadence. Written as `runs/<run.id>/checkpoints/<tag>_e<epoch>.pt`.

```python
from nnx import ModelCheckpoint

ckpt_cb = ModelCheckpoint(epochs=[9, 24, 49], tag="milestone")
model.train(params=train_params, callbacks=[ckpt_cb])
```

---

## TensorBoardCallback

Streams train/val metrics and LR to a TensorBoard `SummaryWriter` each epoch.

Requires the optional `tensorboard` extra: `pip install "thekaveh-nnx[tensorboard]"`.

```python
from nnx import TensorBoardCallback

model.train(
    params=train_params,
    callbacks=[TensorBoardCallback(log_dir="tb_logs", flush_each_epoch=True)],
)
# Then: tensorboard --logdir tb_logs
```

---

## WandbCallback

Streams train/val metrics and LR to Weights & Biases.

Requires the optional `wandb` extra: `pip install "thekaveh-nnx[wandb]"`.

```python
from nnx import WandbCallback

model.train(
    params=train_params,
    callbacks=[WandbCallback(project="my-project")],
)
```

Pass `wandb_run=existing_run` to attach to an externally-managed W&B run.

---

## Reference

| Symbol | Kind | Description |
|--------|------|-------------|
| `NNModel` | class | Primary supervised training + inference entry point |
| `PredictResult` | named-tuple | `logits` + `classes` from `model.predict()` |
| `default_train_step` | function | Built-in supervised per-batch step |
| `TrainStepFn` | type alias | `Callable[[TrainStepContext], NNEvaluationDataPoint]` |
| `TrainStepContext` | frozen dataclass | Per-batch state passed to a step function |
| `Callback` | base class | Four lifecycle hooks; override any subset |
| `EarlyStopping` | `Callback` | Patience-based early termination |
| `LRMonitor` | `Callback` | Per-epoch LR history |
| `ModelCheckpoint` | `Callback` | Custom-tagged checkpoint at specified epochs |
| `TensorBoardCallback` | `Callback` | TensorBoard streaming; `thekaveh-nnx[tensorboard]` |
| `WandbCallback` | `Callback` | Weights & Biases streaming; `thekaveh-nnx[wandb]` |

## See also

- [[Networks]] · [[Multi-Optimizer-Trainer]] · [[Persistence-Runs-and-Checkpoints]] · [[Params-Reference-Core]]
- [API reference](https://thekaveh.github.io/NNx/api/) · [source: nn/callbacks.py](https://github.com/thekaveh/NNx/blob/main/src/nnx/nn/callbacks.py) · [source: nn/nn_model.py](https://github.com/thekaveh/NNx/blob/main/src/nnx/nn/nn_model.py)
