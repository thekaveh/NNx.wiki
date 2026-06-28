<!-- source: src/nnx/nn/params/nn_params.py, nn_model_params.py, nn_train_params.py, nn_optim_params.py, nn_scheduler_params.py, src/nnx/finetune/param_groups.py -->

# Params Reference — Core

Field-complete reference for the five core params dataclasses that drive every standard NNx training run. All are frozen, kw-only, slotted dataclasses; every field is documented with its real type and default value obtained by runtime introspection. Fields that omit themselves from `state()` at their default value are noted — this is the project-wide **omit-when-default** invariant that keeps `run.id` hashes stable as new fields are added.

---

## NNParams

`NNParams` is the base network-architecture config, shared by `FeedFwdNN`, `GraphConvNN`, `GraphSageNN`, `GraphAttNN`, and (via subclassing) `NNTransformerParams`. It exposes `dims` — the fully-resolved layer sequence `[input_dim, *hidden_dims, output_dim]` — as a property.

```python
from nnx import NNParams

params = NNParams(
    input_dim=32,
    output_dim=4,
    dropout_prob=0.1,
    hidden_dims=[64, 64],
)
print(params.dims)  # [32, 64, 64, 4]
```

### Fields

| Field | Type | Default | Meaning |
|---|---|---|---|
| `input_dim` | `int` | — | Dimension of the input feature vector. Must be > 0. |
| `output_dim` | `int` | — | Dimension of the network's final output layer. Must be > 0. |
| `dropout_prob` | `float` | — | Dropout probability applied after hidden layers. Must be in `[0.0, 1.0]`. |
| `n_heads` | `Optional[int]` | `None` | Number of attention heads. Required and must be > 0 for `GraphAttNN`; see `NNTransformerParams` for the LM path. Omitted from `state()` when `None`. |
| `activation` | `Optional[Activations]` | `Activations.LEAKY_RELU` | Hidden-layer activation function. `None` disables activation between hidden layers. |
| `hidden_dims` | `Optional[list[int]]` | `None` | Intermediate layer sizes. `None` means a single linear (input→output) with no hidden layer. All values must be > 0. |
| `_dims` | `Optional[list[int]]` | *(computed)* | Internal: resolved `[input_dim, *hidden_dims, output_dim]`, set by `__post_init__`. Not an init parameter; access via `params.dims`. |

### Validation (`__post_init__`)

- `0.0 <= dropout_prob <= 1.0`
- `input_dim > 0`
- `output_dim > 0`
- All elements of `hidden_dims > 0` (when not `None`)

---

## NNModelParams

`NNModelParams` pairs a network architecture enum with a device and a loss function. It is the second positional argument to `NNModel(net_params, model_params)`.

```python
from nnx import NNModelParams, Nets, Devices, Losses

params = NNModelParams(
    net=Nets.FEED_FWD,
    device=Devices.CPU,
    loss=Losses.CROSS_ENTROPY,
    mixed_precision=False,
)
```

### Fields

| Field | Type | Default | Meaning |
|---|---|---|---|
| `net` | `Nets` | — | Which network architecture to instantiate. The `Nets` enum's `__call__` builds the underlying `nn.Module`. |
| `device` | `Devices` | `Devices.CPU` | Target device (`cpu`, `cuda`, `mps`). Auto-detection: pass `Devices.AUTO` or use `nnx.detect_device()`. |
| `loss` | `Losses` | `Losses.CROSS_ENTROPY` | Loss function used by the default train step and `evaluate()`. |
| `mixed_precision` | `bool` | `False` | Opt-in fp16 autocast + `GradScaler` during `train()`. Effective on CUDA only; silently bypassed on CPU/MPS. Omitted from `state()` when `False`. |

### Validation

No `__post_init__` guards; use `params.is_valid()` to check that `net`, `device`, and `loss` are non-`None`.

---

## NNTrainParams

`NNTrainParams` holds all configuration for a single `NNModel.train()` call: epoch count, optimizer, scheduler, seeding, checkpoint cadence, data loaders, custom metrics, and warm-resume pointers.

```python
from nnx import NNTrainParams, NNOptimParams, NNSchedulerParams, Optims

params = NNTrainParams(
    n_epochs=30,
    optim=NNOptimParams(
        name=Optims.ADAM,
        max_lr=3e-4,
        weight_decay=1e-4,
        momentum=(0.9, 0.999),
    ),
    seed=42,
)
```

### Fields

| Field | Type | Default | Meaning |
|---|---|---|---|
| `n_epochs` | `int` | — | Total training epochs. Must be ≥ 1. |
| `optim` | `NNOptimParams` | Adam, lr=0.01, wd=5e-5, β=(0.9,0.999) | Optimizer configuration. |
| `scheduler` | `NNSchedulerParams` | ReduceLROnPlateau, patience=8, cooldown=2, factor=0.95, threshold=1e-3, min_lr=1e-7 | LR scheduler configuration. |
| `seed` | `Optional[int]` | `None` | When set, calls `nnx.set_seed(seed)` at `train()` entry to pin Python/NumPy/torch/cuDNN RNGs. Omitted from `state()` when `None`. |
| `save_phase_checkpoints` | `bool` | `True` | When `True`, saves FIRST / Q1 / Q2 / Q3 phase checkpoints in addition to LAST and BEST. Set `False` for tiny experiments or very large models. Omitted from `state()` when `True`. |
| `train_loader` | `Optional[DataLoader]` | `None` | Training data loader. Runtime-only (not serialized). Can be set later via `params.with_train_loader(loader)`. |
| `val_loader` | `Optional[DataLoader]` | `None` | Validation data loader. Runtime-only. Use `params.with_val_loader(loader)`. |
| `extra_metrics` | `Optional[Mapping[str, Callable]]` | `None` | Extra `name → callable(y_true, y_pred) → float` metrics run on every train batch and `evaluate()` aggregate. Runtime-only. |
| `resume_from_run_id` | `Optional[str]` | `None` | When set, `train()` loads that run's checkpoint and warm-restarts (weights + optimizer state). Runtime-only. |
| `resume_from_checkpoint` | `Optional[str]` | `'last'` | Checkpoint tag to resume from (`'last'`, `'best'`, etc.). Used only when `resume_from_run_id` is set. Runtime-only. |

### Validation (`__post_init__`)

- `n_epochs >= 1`

---

## NNOptimParams

`NNOptimParams` describes a single optimizer. The `momentum` field is overloaded by optimizer kind: a single `float` for SGD/SGD_NESTEROV; a `(beta1, beta2)` tuple for Adam/Adam_AMSGRAD.

```python
from nnx import NNOptimParams, Optims, NNParamGroupSpec

# Adam with gradient clipping and per-layer LR groups
optim = NNOptimParams(
    name=Optims.ADAM,
    max_lr=1e-3,
    weight_decay=5e-4,
    momentum=(0.9, 0.999),
    grad_clip_norm=1.0,
    param_groups=[
        NNParamGroupSpec(name_pattern="encoder.*", lr_multiplier=0.01),
        NNParamGroupSpec(name_pattern="*.bias", weight_decay=0.0),
    ],
)

# SGD with Nesterov momentum
sgd = NNOptimParams(
    name=Optims.SGD_NESTEROV,
    max_lr=0.1,
    weight_decay=1e-4,
    momentum=0.9,
)
```

### Fields

| Field | Type | Default | Meaning |
|---|---|---|---|
| `name` | `Optims` | — | Optimizer kind: `ADAM`, `ADAM_AMSGRAD`, `SGD`, `SGD_NESTEROV`. |
| `max_lr` | `float` | — | Peak (or constant) learning rate. |
| `weight_decay` | `float` | — | L2 regularization coefficient. |
| `momentum` | `Union[float, tuple[float, float]]` | — | SGD momentum scalar (for SGD/SGD_NESTEROV) or Adam `(beta1, beta2)` betas tuple (for ADAM/ADAM_AMSGRAD). |
| `grad_clip_norm` | `Optional[float]` | `None` | Clips gradients by global L2 norm before `optimizer.step()`. `None` = no clipping. Typical values: 1.0 for transformers, 5.0 for RNNs. Omitted from `state()` when `None`. |
| `accumulate_grad_batches` | `int` | `1` | Gradient accumulation steps. Effective batch = `batch_size × N`; the loss is scaled by `1/N` so the accumulated gradient is the mean across N batches. Omitted from `state()` when `1`. |
| `param_groups` | `Optional[list[NNParamGroupSpec]]` | `None` | Per-layer-group LR / weight-decay overrides. `None` = all parameters at `max_lr` / `weight_decay`. Omitted from `state()` when `None`. |

### Validation (`__post_init__`)

- `accumulate_grad_batches >= 1` (0 → ZeroDivisionError mid-train; < 0 → silent gradient ascent)
- `grad_clip_norm > 0` when not `None` (0.0 zeros all gradients while passing the clip-enable check)
- `param_groups` must be a `list`/`tuple` of `NNParamGroupSpec` instances

---

## NNSchedulerParams

`NNSchedulerParams` wraps all five PyTorch scheduler variants behind a single dataclass. The `kind` field selects the variant; `None` (default) gives `ReduceLROnPlateau`. The five required fields (`min_lr`, `factor`, `patience`, `cooldown`, `threshold`) are always used by `ReduceLROnPlateau`; variant-specific knobs are `None` for unused variants.

```python
from nnx import NNSchedulerParams, Schedulers

# Default: ReduceLROnPlateau
plateau = NNSchedulerParams(
    min_lr=1e-6, factor=0.5, patience=5, cooldown=2, threshold=1e-3
)

# Cosine annealing
cosine = NNSchedulerParams(
    min_lr=1e-6, factor=1.0, patience=0, cooldown=0, threshold=0.0,
    kind=Schedulers.COSINE_ANNEALING,
    T_max=50,
)

# One-cycle
one_cycle = NNSchedulerParams(
    min_lr=1e-6, factor=1.0, patience=0, cooldown=0, threshold=0.0,
    kind=Schedulers.ONE_CYCLE,
    max_lr=0.1,
    total_steps=1000,
)
```

### Fields

| Field | Type | Default | Meaning |
|---|---|---|---|
| `min_lr` | `float` | — | Minimum LR floor for ReduceLROnPlateau. Must be ≥ 0. |
| `factor` | `float` | — | LR reduction factor. Must be > 0. (ReduceLROnPlateau additionally requires < 1; it enforces that itself.) |
| `patience` | `int` | — | Epochs without improvement before reducing LR. Must be ≥ 0. |
| `cooldown` | `int` | — | Epochs to wait after an LR reduction before resuming normal operation. Must be ≥ 0. |
| `threshold` | `float` | — | Minimum improvement threshold for ReduceLROnPlateau. Must be ≥ 0. |
| `kind` | `Optional[Schedulers]` | `None` | Scheduler variant: `None` (ReduceLROnPlateau), `STEP`, `COSINE_ANNEALING`, `ONE_CYCLE`, `LINEAR_WARMUP_DECAY`. Omitted from `state()` when `None`. |
| `step_size` | `Optional[int]` | `None` | **STEP only.** Epochs between LR reductions. Must be > 0 when set. Omitted from `state()` when `None`. |
| `T_max` | `Optional[int]` | `None` | **COSINE_ANNEALING only.** Half-cycle length in epochs. Must be > 0 when set. Omitted from `state()` when `None`. |
| `max_lr` | `Optional[float]` | `None` | **ONE_CYCLE only.** Peak LR for the 1-cycle policy. Must be > 0 when set. Omitted from `state()` when `None`. |
| `total_steps` | `Optional[int]` | `None` | **ONE_CYCLE / LINEAR_WARMUP_DECAY.** Total training steps. Must be > 0 when set. Omitted from `state()` when `None`. |
| `warmup_steps` | `Optional[int]` | `None` | **LINEAR_WARMUP_DECAY only.** Number of warmup steps before linear decay begins. Must be > 0 when set. Omitted from `state()` when `None`. |

### Validation (`__post_init__`)

- `factor > 0`; `min_lr >= 0`; `threshold >= 0`; `patience >= 0`; `cooldown >= 0`
- `step_size`, `T_max`, `max_lr`, `total_steps`, `warmup_steps`: each must be `> 0` when not `None`

---

## See also

- [[Params-Reference-Trainer]] · [[Params-Reference-Transformer-and-Tokenizer]] · [[Fluent-Builders]] · [[Params-and-Back-Compat]]
- [API reference](https://thekaveh.github.io/NNx/api/) · [source: nn_params.py](https://github.com/thekaveh/NNx/blob/main/src/nnx/nn/params/nn_params.py) · [source: nn_optim_params.py](https://github.com/thekaveh/NNx/blob/main/src/nnx/nn/params/nn_optim_params.py) · [source: nn_scheduler_params.py](https://github.com/thekaveh/NNx/blob/main/src/nnx/nn/params/nn_scheduler_params.py)
