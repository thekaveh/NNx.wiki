<!-- source: src/nnx/trainer/params.py, src/nnx/finetune/param_groups.py -->

# Params Reference — Trainer

Field-complete reference for `NNTrainerParams` and `NNParamGroupSpec` — the configuration layer for the multi-optimizer `Trainer` and the per-layer learning-rate override mechanism used by both `NNTrainParams.optim.param_groups` and `NNTrainerParams.optims`.

---

## NNTrainerParams

`NNTrainerParams` is the configuration counterpart to `NNModel.train()` for the multi-optimizer `nnx.trainer.Trainer`. Use it when you need disjoint optimizers over different parts of the model — the canonical cases are GAN (generator + discriminator) and actor-critic (actor + critic).

The `optims` dict is name-keyed: each name maps to an `NNOptimParams` whose `param_groups` field (a list of `NNParamGroupSpec`) declares which model parameters that optimizer owns. Under `Trainer`'s strict-partition semantics, parameters that don't match any spec in an optimizer's `param_groups` are **dropped** from that optimizer rather than falling through to a default group — each optimizer owns only what its specs explicitly select.

`schedulers` follows the same naming: a missing key defaults to `ReduceLROnPlateau` with the same defaults used by `NNTrainParams.scheduler`. All other fields (`seed`, `save_phase_checkpoints`, `train_loader`, `val_loader`, `extra_metrics`) mirror `NNTrainParams` exactly.

```python
from nnx import NNOptimParams, NNParamGroupSpec
from nnx.trainer import Trainer, NNTrainerParams
from nnx import Optims

# GAN: one optimizer per sub-net, scoped by name pattern
params = NNTrainerParams(
    n_epochs=50,
    optims={
        "G": NNOptimParams(
            name=Optims.ADAM,
            max_lr=2e-4,
            weight_decay=0.0,
            momentum=(0.5, 0.999),
            param_groups=[NNParamGroupSpec(name_pattern="G.*")],
        ),
        "D": NNOptimParams(
            name=Optims.ADAM,
            max_lr=2e-4,
            weight_decay=0.0,
            momentum=(0.5, 0.999),
            param_groups=[NNParamGroupSpec(name_pattern="D.*")],
        ),
    },
    seed=0,
)
```

### Fields

| Field | Type | Default | Meaning |
|---|---|---|---|
| `n_epochs` | `int` | — | Total training epochs. Must be ≥ 1. |
| `optims` | `Mapping[str, NNOptimParams]` | — | Name-keyed map of optimizer configs. Must have at least one entry. Each entry produces a distinct `torch.optim.Optimizer`. |
| `schedulers` | `Mapping[str, NNSchedulerParams]` | `{}` | Name-keyed scheduler overrides. Keys must be a subset of `optims.keys()`; missing keys default to `ReduceLROnPlateau` with NNx defaults. Omitted from `state()` when empty. |
| `seed` | `Optional[int]` | `None` | When set, calls `nnx.set_seed(seed)` at `Trainer.train()` entry. Omitted from `state()` when `None`. |
| `save_phase_checkpoints` | `bool` | `True` | When `True`, saves FIRST / Q1 / Q2 / Q3 phase checkpoints in addition to LAST and BEST. Omitted from `state()` when `True`. |
| `train_loader` | `Optional[DataLoader]` | `None` | Training data loader. Runtime-only (not serialized). Use `params.with_train_loader(loader)`. |
| `val_loader` | `Optional[DataLoader]` | `None` | Validation data loader. Runtime-only. Use `params.with_val_loader(loader)`. |
| `extra_metrics` | `Optional[Mapping[str, Callable]]` | `None` | Extra `name → callable(y_true, y_pred) → float` metrics. Runtime-only. |

### Validation (`__post_init__`)

- `n_epochs >= 1`
- `optims` must be non-empty
- `schedulers.keys()` must be a subset of `optims.keys()` (a scheduler for a name that has no optimizer is rejected immediately)

---

## NNParamGroupSpec

`NNParamGroupSpec` is one row in `NNOptimParams.param_groups`. It matches parameters by fnmatch glob on their dotted name (from `module.named_parameters()`) and overrides the learning rate and/or weight decay for the matched group.

The first matching spec wins; unmatched parameters go to a default group (fine-tuning semantics, `NNOptimParams`) or are dropped entirely (strict/Trainer semantics). Specify at most one of `lr` and `lr_multiplier`; if both are `None`, matched parameters use the optimizer's default LR — useful for weight-decay-only overrides.

```python
from nnx import NNOptimParams, NNParamGroupSpec, Optims

# Backbone at 1/100th the head's LR; bias terms weight-decay-free
optim = NNOptimParams(
    name=Optims.ADAM,
    max_lr=1e-3,
    weight_decay=5e-4,
    momentum=(0.9, 0.999),
    param_groups=[
        NNParamGroupSpec(name_pattern="encoder.*", lr_multiplier=0.01),
        NNParamGroupSpec(name_pattern="*.bias", weight_decay=0.0),
    ],
)
```

### Fields

| Field | Type | Default | Meaning |
|---|---|---|---|
| `name_pattern` | `str` | — | fnmatch glob matched against each parameter's dotted name (from `module.named_parameters()`). First match wins. |
| `lr` | `Optional[float]` | `None` | Absolute learning rate for matched parameters. Mutually exclusive with `lr_multiplier`. |
| `lr_multiplier` | `Optional[float]` | `None` | Learning rate as a multiple of `NNOptimParams.max_lr`. Mutually exclusive with `lr`. |
| `weight_decay` | `Optional[float]` | `None` | Weight-decay override for matched parameters. `None` means use the optimizer default. |

### Validation (`__post_init__`)

- `lr` and `lr_multiplier` cannot both be set (raises `ValueError`)

---

## See also

- [[Multi-Optimizer-Trainer]] · [[Fine-Tuning]] · [[Params-Reference-Core]] · [[Fluent-Builders]] · [[Params-and-Back-Compat]]
- [API reference](https://thekaveh.github.io/NNx/api/) · [source: trainer/params.py](https://github.com/thekaveh/NNx/blob/main/src/nnx/trainer/params.py) · [source: finetune/param_groups.py](https://github.com/thekaveh/NNx/blob/main/src/nnx/finetune/param_groups.py)
