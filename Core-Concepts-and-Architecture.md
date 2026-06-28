<!-- source: docs/concepts.md §1–§5, README.md §1.1 -->

# Core Concepts and Architecture

NNx is organized around a small number of foundational patterns that every feature builds on: a two-class public surface (`NNModel` / `Trainer`), frozen-dataclass configuration with a `state()` / `from_state()` round-trip, a single hook (`train_step_fn` / `trainer_step_fn`) through which all specialization plugs into the loop, a documented `Callback` lifecycle, and content-addressed persistence under `runs/<id>/`. Everything else — PEFT, paradigms, quantization, diffusion, generation — is a consumer of these primitives, not a replacement.

## Architecture overview

![NNx architecture](architecture.svg)

The diagram above (also available as an [interactive HTML version](https://github.com/thekaveh/NNx/blob/main/docs/architecture.html)) has eight layers, top-to-bottom:

```mermaid
flowchart TD
    A["1 · User code + PyTorch"]
    B["2 · NNModel / Trainer\n(two public entry points)"]
    C["3 · train_step_fn / trainer_step_fn\n(orange hook — the specialization bus)"]
    D["4 · Specialization subpackages\nfinetune · peft · prune · surgery · quantize\ndiffusion · paradigms · trainer\nembeddings · interop · generation · viz"]
    E["5 · Training-loop internals\nepoch × batch dispatch · _step_scheduler\n_save_checkpoints · NaN guard · grad-clip"]
    F["6 · Callback bus\non_train_begin · on_epoch_begin\non_epoch_end · on_train_end"]
    G["7 · Callback listeners\nEarlyStopping · LRMonitor · ModelCheckpoint\nTensorBoardCallback · WandbCallback"]
    H["8 · Persistence\nNNRun + NNCheckpoint → runs/<id>/"]

    A --> B
    B --> C
    C --> D
    B --> E
    E --> F
    F --> G
    E --> H
```

**Layer-by-layer summary:**

1. **User code + PyTorch** — your scripts, notebooks, and `nn.Module` subclasses. NNx sits on top of raw PyTorch without hiding it.
2. **`NNModel` / `Trainer`** — the two public entry points. `NNModel` covers the common case: one model, one optimizer, supervised or custom `train_step_fn`. `nnx.trainer.Trainer` covers the multi-optimizer case (GANs, actor-critic, energy-based models) where per-batch updates need disjoint optimizers.
3. **`train_step_fn` / `trainer_step_fn`** — the orange hook. Every specialization subpackage in Layer 4 plugs into the training loop through this single optional kwarg on `model.train()` / `trainer.train()`. The default supervised step (`loss_fn(net(X), Y) → backward → step`) runs when you don't pass one. See [Custom training step](#5-custom-training-step-train_step_fn) below.
4. **Specialization subpackages** — `nnx.finetune`, `nnx.peft`, `nnx.prune`, `nnx.surgery`, `nnx.quantize` (model-side); `nnx.diffusion`, `nnx.paradigms`, `nnx.trainer` (paradigm-side); `nnx.embeddings`, `nnx.interop`, `nnx.generation`, `nnx.viz` (interop + output). Each provides a `train_step_fn` factory or a mutation that composes with the existing loop.
5. **Training-loop internals** — epoch × batch dispatch, `_step_scheduler` (drives the `Schedulers` enum), `_save_checkpoints` (FIRST/Q1/Q2/Q3/LAST/BEST cadence). The `finalize_step` helper in `nnx._step_helpers` handles NaN guard + grad-clip for paradigm/diffusion step factories; the supervised loop has its own inline NaN+clip path.
6. **Callback bus** — fires `on_train_begin`, `on_epoch_begin`, `on_epoch_end`, `on_train_end` to every registered listener after each corresponding event.
7. **Callback listeners** — `EarlyStopping`, `LRMonitor`, `ModelCheckpoint`, `TensorBoardCallback`, `WandbCallback`, and any user-supplied `Callback` subclass.
8. **Persistence** — `NNRun` and `NNCheckpoint` write atomically to `runs/<id>/` after every epoch.

## Params as the source of truth

Every config knob in NNx is a frozen, kw-only, slotted dataclass:

| Class | Controls |
|---|---|
| `NNParams` | Network shape: input/output dims, hidden layers, dropout, activation, n_heads |
| `NNModelParams` | Device, loss function, net kind, mixed precision |
| `NNOptimParams` | Optimizer name, LR, momentum, weight decay, grad-clip, accumulation, param groups |
| `NNSchedulerParams` | Scheduler kind, LR bounds, patience, cooldown, threshold |
| `NNTrainParams` | Epochs, loaders, optim, scheduler, seed, extra_metrics, resume, callbacks |
| `NNTrainerParams` | Multi-optim version: dict of `NNOptimParams` + dict of `NNSchedulerParams` |

### The round-trip contract

Every params object satisfies `obj == ParamsClass.from_state(obj.state())`. The `state()` method returns a plain dict; `from_state()` reconstructs the object from one. This is the persistence contract: all config flows through `NNRun.save` → `run.yaml` → `NNRun.load` via these two methods.

### The omit-when-default invariant

New fields added to a params class must omit themselves from `state()` when at their default value. The run `id` is the md5 of the pre-id `{model, net, train[, trainer]}` partial dict — if a new field with a non-default-omitting value were added, every existing on-disk run id would shift and runs would become unfindable. Regression tests in `tests/test_params_round_trip.py` pin this invariant.

## What lands on disk: `runs/<id>/`

Every `model.train(params)` writes to a content-addressed directory:

```
runs/<id>/
├── run.yaml          # NNRun.state() — config only; md5 of this is <id>
├── metadata.yaml     # env snapshot (nnx/torch/python/git) — NOT included in hash
├── idps.csv          # per-iteration metrics, flushed every epoch
└── checkpoints/
    ├── first.pt           # weights at epoch 0
    ├── q1.pt  q2.pt  q3.pt    # at 1/4, 2/4, 3/4 of n_epochs
    ├── last.pt             # most recent epoch
    ├── last.pt.opt.pt      # optimizer state sidecar (warm-resume)
    ├── best.pt             # lowest-error checkpoint so far
    └── best.pt.opt.pt
```

`<id>` is the md5 of the pre-id `{model, net, train[, trainer]}` partial dict — identical config always writes to the same directory, incremental epochs append to the same `idps.csv`. Every write goes through a tmp-then-rename atomic helper so a `KeyboardInterrupt` mid-save leaves either the previous file or the new file, never a half-written one.

`NNRun` and `NNCheckpoint` are the two persistence objects:

- **`NNRun`** — returned by `model.train()`; holds `.idps` (list of `NNIterationDataPoint`), `.id` (the run directory name), and the params that generated the run. `NNRun.load(id="<md5>")` rehydrates from disk.
- **`NNCheckpoint`** — wraps one `.pt` file. `NNCheckpoint.load(run=run.id, type=Checkpoints.BEST)` loads it; `NNModel.from_checkpoint(checkpoint=ckpt)` reconstructs the model.

```python
from nnx import NNRun, NNCheckpoint, Checkpoints, NNModel

# Rehydrate a past run
run  = NNRun.load(id="<md5>")
ckpt = NNCheckpoint.load(run=run.id, type=Checkpoints.BEST)
model = NNModel.from_checkpoint(checkpoint=ckpt)
```

## Callbacks

`Callback` is the base class for all training-event listeners. It defines four hooks, each receiving a `_CallbackContext`:

```python
class Callback:
    def on_train_begin(self, ctx): ...
    def on_epoch_begin(self, ctx): ...
    def on_epoch_end(self, ctx): ...
    def on_train_end(self, ctx): ...
```

The context carries `ctx.model`, `ctx.run`, `ctx.optimizer`, `ctx.epoch`, `ctx.idp`, `ctx.idps`, and the writable `ctx.should_stop` flag (set `True` to break out of training early). In `Trainer` mode, `ctx.optimizers` (dict) and `ctx.trainer` are also available.

**Built-in callbacks:**

| Callback | What it does |
|---|---|
| `EarlyStopping(patience=N)` | Sets `ctx.should_stop = True` when validation error hasn't improved for N epochs |
| `LRMonitor` | Records the current LR after each epoch; history accessible via `lr_cb.history` |
| `ModelCheckpoint(epochs=[5, 10], tag="milestone")` | Saves a custom-tagged checkpoint at the specified epoch indices |
| `TensorBoardCallback(log_dir=...)` | Streams metrics to TensorBoard (requires `thekaveh-nnx[tensorboard]`) |
| `WandbCallback(...)` | Streams metrics to Weights & Biases (requires `thekaveh-nnx[wandb]`) |

Custom callbacks subclass `Callback` and override whichever hooks they need:

```python
from nnx import Callback

class PrintLoss(Callback):
    def on_epoch_end(self, ctx):
        if ctx.idp.val_edp is not None:  # val_edp is Optional; only set when a val_loader is configured
            print(f"epoch {ctx.epoch}: val_loss={ctx.idp.val_edp.loss:.4f}")

model.train(params=train_params, callbacks=[PrintLoss()])
```

## Custom training step (`train_step_fn`)

`NNModel.train()` runs a supervised loop by default. When your loss doesn't fit `loss_fn(net(X), Y)` — autoencoders, VAEs, diffusion noise prediction, contrastive learning — pass a `train_step_fn`:

```python
from nnx import TrainStepContext, NNEvaluationDataPoint
import torch.nn.functional as F

def vae_step(ctx: TrainStepContext) -> NNEvaluationDataPoint:
    ctx.model.net.zero_grad()
    X, _ = ctx.batch
    X = X.to(ctx.model.device)
    recon, mu, logvar = ctx.model.net(X)
    recon_loss = F.mse_loss(recon, X)
    kl = -0.5 * (1 + logvar - mu**2 - logvar.exp()).sum()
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

The hook owns `zero_grad` / forward / loss / backward / `optimizer.step` / NaN guard. The rest of the loop — scheduler, callbacks, checkpoints, val loop, incremental save — runs unchanged. `ctx` carries `grad_clip_norm`, `accumulate_grad_batches`, and `scaler` so the hook can honor them. See [[Training-Loop-and-Callbacks]] and [[Training-Paradigms]] for the built-in factory functions that implement common paradigms (knowledge distillation, SimCLR, Mixup, CutMix, diffusion, and more).

## See also

- [[Quickstart]] · [[Installation]] · [[Training-Loop-and-Callbacks]] · [[Persistence-Runs-and-Checkpoints]] · [[Fluent-Builders]] · [[Params-and-Back-Compat]] · [API reference](https://thekaveh.github.io/NNx/api/) · [source: concepts.md](https://github.com/thekaveh/NNx/blob/main/docs/concepts.md)
