<!-- source: README.md §1.2 Multi-optimizer, docs/concepts.md §8, src/nnx/trainer/ -->

# Multi-Optimizer Trainer

`nnx.trainer.Trainer` is the multi-optimizer counterpart to `NNModel.train()`. Use it for scenarios where a single forward → loss → optimizer step is the wrong abstraction: GAN generator/discriminator alternation, actor-critic policy + value, or any setup requiring disjoint optimizers on different parameter subsets within one model.

The key difference from `NNModel`: `Trainer` accepts a name-keyed dict of `NNOptimParams`, builds one `torch.optim.Optimizer` per entry (each scoped to its own parameter subset), and calls a user-supplied `trainer_step_fn` each batch instead of the default supervised step. There is no `default_trainer_step` — requiring an explicit function prevents accidentally running the wrong update.

---

## Trainer

`Trainer(model: NNModel)` wraps a single `NNModel`. The `model.net` should expose all sub-networks (e.g. generator `G` and discriminator `D`) as named submodules so `NNParamGroupSpec` patterns can scope each optimizer.

**`trainer.train(params, trainer_step_fn, callbacks=None) → NNRun`**

Runs the multi-optimizer loop and returns the same `NNRun` + `NNCheckpoint` artifacts that `NNModel.train()` produces — including `FIRST/Q1/Q2/Q3/LAST/BEST` checkpoint cadence. An extra `trainer` block in `run.yaml` captures the multi-optim config for reproducibility.

Callbacks work in trainer mode. `ctx.optimizer` is the primary (sorted-first) optimizer for back-compat with `LRMonitor` / `TensorBoardCallback`; `ctx.optimizers` and `ctx.trainer` are added attributes for trainer-aware callbacks.

Note: optimizer-state sidecars (`.opt.<name>.pt`) for per-optimizer warm-resume are a planned follow-up. Weights still load from trainer-mode checkpoints.

---

## TrainerStepContext

Frozen dataclass passed to `trainer_step_fn` each batch:

| Field | Type | Description |
|-------|------|-------------|
| `model` | `NNModel` | The wrapped model |
| `batch` | any | Raw batch from the DataLoader |
| `optimizers` | `Mapping[str, Optimizer]` | All named optimizers |
| `schedulers` | `Mapping[str, Any]` | All named schedulers (reach in for warmup logic) |
| `extra_metrics` | `Optional[Mapping]` | User-supplied metric callables |
| `batch_idx` | `int` | Batch index within the epoch |
| `epoch_idx` | `int` | Current epoch index |

The step function owns all optimizer interactions: `zero_grad`, forward passes, loss computations, `backward`, and `step()` calls — on whichever optimizers, in whatever order the paradigm requires.

---

## TrainerStepFn

`TrainerStepFn = Callable[[TrainerStepContext], NNEvaluationDataPoint]` — the type alias for the per-batch update function supplied to `Trainer.train()`.

---

## NNTrainerParams

`NNTrainerParams` is the config dataclass for `Trainer.train()`. Frozen, kw-only, slotted.

| Field | Default | Description |
|-------|---------|-------------|
| `n_epochs` | required | Number of training epochs |
| `train_loader` | required | DataLoader for training batches |
| `optims` | required | `dict[str, NNOptimParams]` — one entry per optimizer |
| `schedulers` | `{}` | `dict[str, NNSchedulerParams]` — keys must be a subset of `optims` keys |
| `val_loader` | `None` | Optional validation DataLoader |
| `seed` | `None` | If set, calls `set_seed(seed)` at `train()` entry |
| `save_phase_checkpoints` | `True` | Whether to save Q1/Q2/Q3 checkpoints |
| `extra_metrics` | `None` | Extra metric callables forwarded to each EDP |

---

## NNTrainerParamsBuilder

`NNTrainerParams.builder()` is the fluent composite builder. It wraps `NNOptimParams.builder()` and `NNSchedulerParams.builder()` and enforces that `schedulers.keys() ⊆ optims.keys()` at `.build()` time.

```python
from nnx import NNTrainerParams, NNOptimParams, NNSchedulerParams

g_optim = NNOptimParams.builder().adam(max_lr=2e-4, betas=(0.5, 0.999), weight_decay=0.0).build()
d_optim = NNOptimParams.builder().adam(max_lr=2e-4, betas=(0.5, 0.999), weight_decay=0.0).build()
plateau = NNSchedulerParams.builder().reduce_on_plateau(
    min_lr=1e-7, factor=0.5, patience=2, cooldown=1, threshold=1e-3,
).build()

trainer_params = (
    NNTrainerParams.builder()
    .n_epochs(50)
    .optimizer("g", g_optim)
    .optimizer("d", d_optim)
    .scheduler("g", plateau)
    .scheduler("d", plateau)
    .build()
)
```

---

## GAN example

```python
from nnx import (
    Trainer, NNTrainerParams, TrainerStepContext, NNEvaluationDataPoint,
    NNOptimParams, NNParamGroupSpec, Optims,
)

# model.net must be a combined G+D nn.Module with "G.*" and "D.*" sub-parameters.
trainer = Trainer(model=model)

def gan_step(ctx: TrainerStepContext) -> NNEvaluationDataPoint:
    opt_G = ctx.optimizers["G"]
    opt_D = ctx.optimizers["D"]

    # --- Discriminator step ---
    opt_D.zero_grad()
    # ... d_loss.backward()
    opt_D.step()

    # --- Generator step ---
    opt_G.zero_grad()
    # ... g_loss.backward()
    opt_G.step()

    return NNEvaluationDataPoint(loss=0.0, error=0.0, accuracy=0.0,
                                  f1=0.0, recall=0.0, precision=0.0)

run = trainer.train(
    params=NNTrainerParams(
        n_epochs=10,
        train_loader=loader,
        optims={
            "G": NNOptimParams(
                name=Optims.ADAM, max_lr=2e-4, momentum=(0.5, 0.999), weight_decay=0.0,
                param_groups=[NNParamGroupSpec(name_pattern="G.*", lr=2e-4)],
            ),
            "D": NNOptimParams(
                name=Optims.ADAM, max_lr=2e-4, momentum=(0.5, 0.999), weight_decay=0.0,
                param_groups=[NNParamGroupSpec(name_pattern="D.*", lr=2e-4)],
            ),
        },
    ),
    trainer_step_fn=gan_step,
)
```

### Strict param-group semantics

The Trainer enforces **strict** `param_groups`: each optimizer owns only parameters its specs explicitly match, not the unmatched default bucket. This prevents `opt_G` from silently picking up `D`'s parameters and the two optimizers fighting over the same gradients. Implemented via `build_param_groups(..., strict=True)` — a ValueError is raised for any optimizer whose specs match no parameters.

See `examples/09_gan_with_trainer.py` for a working 1D mixture-of-Gaussians GAN.

---

## Reference

| Symbol | Kind | Description |
|--------|------|-------------|
| `Trainer` | class | Multi-optimizer training orchestrator; wraps one `NNModel` |
| `TrainerStepContext` | frozen dataclass | Per-batch state for `trainer_step_fn` |
| `TrainerStepFn` | type alias | `Callable[[TrainerStepContext], NNEvaluationDataPoint]` |
| `NNTrainerParams` | frozen dataclass | Config: `n_epochs`, `optims` dict, `schedulers` dict, `val_loader`, `seed` |
| `NNTrainerParamsBuilder` | builder class | Returned by `NNTrainerParams.builder()`; `.optimizer()` + `.scheduler()` + `.build()` |

## See also

- [[Training-Loop-and-Callbacks]] · [[Fluent-Builders]] · [[Fine-Tuning]] · [[Params-Reference-Trainer]]
- [API reference](https://thekaveh.github.io/NNx/api/) · [source: trainer/trainer.py](https://github.com/thekaveh/NNx/blob/main/src/nnx/trainer/trainer.py)
