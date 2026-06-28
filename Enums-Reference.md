<!-- source: src/nnx/nn/enum/, docs/concepts.md §3 -->

# Enums Reference

NNx uses **enums-as-factories**: each enum value is callable and constructs the underlying object directly. The pattern is consistent across all eight enums — `Nets.FEED_FWD(params=...)`, `Losses.CROSS_ENTROPY()`, `Optims.ADAM(net, lr_start, ...)`, `Schedulers.COSINE_ANNEALING(opt, params, n_epochs)`. Adding a new option anywhere is a one-place change: extend the enum and its `match` block; no parallel dispatch table to keep in sync.

```python
import nnx

# Each enum is importable at the top level
from nnx import Nets, Losses, Optims, Schedulers, Activations, Devices, Checkpoints, NoiseSchedulers
```

## Nets

Selects the network architecture. Pass a `Nets` value in `NNModelParams(net=...)` and `Nets.__call__(params)` builds the right `nn.Module`.

| Value | String key | Constructs |
|-------|-----------|-----------|
| `Nets.FEED_FWD` | `"feed_fwd"` | `FeedFwdNN(params=params)` — fully-connected MLP |
| `Nets.GRAPH_ATT` | `"graph_att"` | `GraphAttNN(params=params)` — graph attention network (PyG) |
| `Nets.GRAPH_CONV` | `"graph_conv"` | `GraphConvNN(params=params)` — graph convolutional network (PyG) |
| `Nets.GRAPH_SAGE` | `"graph_sage"` | `GraphSageNN(params=params)` — GraphSAGE (PyG) |
| `Nets.TRANSFORMER` | `"transformer"` | `TransformerNN(params=params)` — decoder-only transformer; requires `NNTransformerParams` |

```python
from nnx import NNModelParams, NNParams, Nets, Losses, Devices

model_params = NNModelParams(
    net=Nets.FEED_FWD,
    loss=Losses.CROSS_ENTROPY,
    device=Devices.CPU,
)
# The Nets enum drives net construction inside NNModel.__init__.
```

Graph nets (`GraphConvNN`, `GraphSageNN`, `GraphAttNN`) ship in the base install — `torch_geometric` is a core dependency; no extra needed. `Nets.TRANSFORMER` requires `NNTransformerParams` as `net_params` and `pip install "thekaveh-nnx[lm]"` for the tokenizer and dataset utilities.

## Losses

Selects the loss function. `Losses.__call__()` returns the corresponding `nn.Module` instance (no arguments needed).

| Value | String key | Constructs |
|-------|-----------|-----------|
| `Losses.CROSS_ENTROPY` | `"cross_entropy"` | `nn.CrossEntropyLoss()` |
| `Losses.MEAN_SQUARED_ERROR` | `"mean_squared_error"` | `nn.MSELoss()` |
| `Losses.BINARY_CROSS_ENTROPY` | `"binary_cross_entropy"` | `nn.BCELoss()` |
| `Losses.NEGATIVE_LOG_LIKELIHOOD` | `"negative_log_likelihood"` | `nn.NLLLoss()` |

```python
from nnx import Losses

loss_fn = Losses.CROSS_ENTROPY()  # → nn.CrossEntropyLoss()
loss_fn = Losses.MEAN_SQUARED_ERROR()  # → nn.MSELoss()
```

Set in `NNModelParams(loss=Losses.CROSS_ENTROPY)`. The loss fn is stored on `NNModel` and invoked by `default_train_step` on every supervised batch.

## Optims

Selects the optimizer. `Optims.__call__(net, lr_start, weight_decay, momentum, param_groups=None)` returns a `torch.optim.Optimizer`.

| Value | String key | Constructs |
|-------|-----------|-----------|
| `Optims.SGD` | `"sgd"` | `torch.optim.SGD` (with `momentum` as float) |
| `Optims.ADAM` | `"adam"` | `torch.optim.Adam` (with `momentum` as `(beta1, beta2)` tuple) |
| `Optims.ADAM_AMSGRAD` | `"adam_amsgrad"` | `torch.optim.Adam(amsgrad=True)` |
| `Optims.SGD_NESTEROV` | `"sgd_nesterov"` | `torch.optim.SGD(nesterov=True)` |

You typically don't call the enum directly — instead set `NNOptimParams(name=Optims.ADAM, ...)` and `NNModel.train()` constructs the optimizer internally.

```python
from nnx import NNOptimParams, Optims

opt_params = NNOptimParams(
    name=Optims.ADAM,
    max_lr=1e-3,
    momentum=(0.9, 0.999),  # (beta1, beta2) for Adam variants
    weight_decay=1e-4,
)
# Or via the Builder (PyTorch-native `betas` spelling):
opt_params = NNOptimParams.builder().adam(max_lr=1e-3, betas=(0.9, 0.999)).build()
```

## Schedulers

Selects the learning-rate scheduler. `Schedulers.__call__(optimizer, params, n_epochs)` returns the scheduler object.

| Value | String key | Constructs |
|-------|-----------|-----------|
| `Schedulers.REDUCE_LR_ON_PLATEAU` | `"reduce_lr_on_plateau"` | `lr_scheduler.ReduceLROnPlateau` — the default |
| `Schedulers.STEP` | `"step"` | `lr_scheduler.StepLR` — decay by `factor` every `step_size` epochs |
| `Schedulers.COSINE_ANNEALING` | `"cosine_annealing"` | `lr_scheduler.CosineAnnealingLR` — anneal over `T_max` steps |
| `Schedulers.ONE_CYCLE` | `"one_cycle"` | `lr_scheduler.OneCycleLR` — Smith one-cycle with peak `max_lr` |
| `Schedulers.LINEAR_WARMUP_DECAY` | `"linear_warmup_decay"` | Custom linear warm-up then linear decay to 0 |

```python
from nnx import NNSchedulerParams, Schedulers

# Cosine annealing via Builder
sched = NNSchedulerParams.builder().cosine_annealing(
    T_max=100, min_lr=1e-7, factor=0.5, patience=5, cooldown=2, threshold=1e-3
).build()
```

The scheduler enum value is stored in `NNSchedulerParams.kind`. `REDUCE_LR_ON_PLATEAU` is the back-compat default (`kind=None` on disk maps to it).

## Activations

Selects the activation function used inside `FeedFwdNN` hidden layers. `Activations.__call__()` returns the corresponding `torch.nn.functional` callable.

| Value | String key | Constructs |
|-------|-----------|-----------|
| `Activations.ELU` | `"elu"` | `F.elu` |
| `Activations.SELU` | `"selu"` | `F.selu` |
| `Activations.TANH` | `"tanh"` | `F.tanh` |
| `Activations.RELU` | `"relu"` | `F.relu` |
| `Activations.SOFTMAX` | `"softmax"` | `partial(F.softmax, dim=-1)` |
| `Activations.SIGMOID` | `"sigmoid"` | `F.sigmoid` |
| `Activations.SOFTPLUS` | `"softplus"` | `F.softplus` |
| `Activations.LEAKY_RELU` | `"leaky_relu"` | `F.leaky_relu` (the default) |

```python
from nnx import NNParams, Activations

net_params = NNParams(
    input_dim=32,
    output_dim=10,
    hidden_dims=[64, 64],
    dropout_prob=0.1,
    activation=Activations.RELU,   # default is LEAKY_RELU
)
```

## Devices

Selects the compute device. `Devices.__call__()` returns a `torch.device`. `Devices.get()` auto-detects the best available device (MPS → CUDA → CPU).

| Value | String key | Constructs |
|-------|-----------|-----------|
| `Devices.CPU` | `"cpu"` | `torch.device("cpu")` |
| `Devices.MPS` | `"mps"` | `torch.device("mps")` — Apple Silicon GPU |
| `Devices.CUDA` | `"cuda"` | `torch.device("cuda")` — NVIDIA GPU |

```python
from nnx import Devices, NNModelParams, Losses, Nets

# Auto-detect the best available device
device = Devices.get()  # returns Devices.MPS / .CUDA / .CPU

params = NNModelParams(net=Nets.FEED_FWD, loss=Losses.CROSS_ENTROPY, device=device)
```

## Checkpoints

Names the six checkpoint slots that the training loop writes automatically. Values correspond to filenames under `runs/<id>/checkpoints/`.

| Value | String key | Written at |
|-------|-----------|-----------|
| `Checkpoints.FIRST` | `"first"` | End of epoch 0 |
| `Checkpoints.Q1` | `"q1"` | 25% of `n_epochs` |
| `Checkpoints.Q2` | `"q2"` | 50% of `n_epochs` |
| `Checkpoints.Q3` | `"q3"` | 75% of `n_epochs` |
| `Checkpoints.LAST` | `"last"` | End of every epoch (overwritten) |
| `Checkpoints.BEST` | `"best"` | Whenever validation error improves |

```python
from nnx import NNCheckpoint, Checkpoints

ckpt = NNCheckpoint.load(run_id="abc123", which=Checkpoints.BEST)
```

Use `NNTrainParams(save_phase_checkpoints=False)` to suppress FIRST / Q1 / Q2 / Q3 phase-marker writes. LAST and BEST are always written regardless of this flag. The `ModelCheckpoint` callback also uses `Checkpoints` values.

## NoiseSchedulers

Diffusion noise-schedule factory. Each value's `__call__` constructs a `NoiseSchedule` — a frozen dataclass of precomputed tensors for the DDPM forward and reverse processes.

| Value | String key | Constructs | Key arguments |
|-------|-----------|-----------|--------------|
| `NoiseSchedulers.LINEAR` | `"linear"` | `NoiseSchedule` with linear β schedule | `T`, `beta_min=1e-4`, `beta_max=2e-2` |
| `NoiseSchedulers.COSINE` | `"cosine"` | `NoiseSchedule` with cosine β schedule | `T`, `s=8e-3` |

```python
from nnx import NoiseSchedulers, diffusion_train_step_factory, sample, NNModel

schedule = NoiseSchedulers.LINEAR(T=200, beta_min=1e-4, beta_max=2e-2)
step_fn  = diffusion_train_step_factory(schedule)

model = NNModel(...)  # net must have forward(x_t, t) signature
model.train(params=..., train_step_fn=step_fn)

samples = sample(model, schedule, shape=(256, 2))
```

The `NoiseSchedule` dataclass holds precomputed tensors (`betas`, `alphas`, `alphas_cumprod`, `sqrt_alphas_cumprod`, `sqrt_one_minus_alphas_cumprod`, `posterior_variance`). There is no `state()` / `from_state()` round-trip for schedules — the tensors are recoverable from the call arguments, so on-disk runs re-derive the schedule rather than serializing tensors.

## Reference summary

```python
import nnx, enum
for name in ['Nets', 'Losses', 'Optims', 'Schedulers', 'Activations',
             'Devices', 'Checkpoints', 'NoiseSchedulers']:
    values = [v.name for v in getattr(nnx, name)]
    print(f"{name}: {values}")
```

## See also

- [[Core-Concepts-and-Architecture]] — enum-as-factory design rationale
- [[Networks]] — full `FeedFwdNN` / `TransformerNN` / graph-net walkthroughs
- [[Training-Loop-and-Callbacks]] — how `Losses`, `Optims`, `Schedulers`, `Checkpoints` wire into the loop
- [[Diffusion]] — `NoiseSchedulers` end-to-end
- [[Persistence-Runs-and-Checkpoints]] — `Checkpoints` slot cadence
- [API reference](https://thekaveh.github.io/NNx/api/) · [source: enums](https://github.com/thekaveh/NNx/blob/main/src/nnx/nn/enum/)
