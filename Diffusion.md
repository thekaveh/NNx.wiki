<!-- source: README.md §1.2 Diffusion, src/nnx/diffusion/ -->

# Diffusion

`nnx.diffusion` implements DDPM-style (Denoising Diffusion Probabilistic Models) generative training on top of NNx's `train_step_fn` hook. It provides LINEAR/COSINE variance schedules, a small conditional MLP denoiser for tabular/low-dimensional data, a diffusion training step factory, a reverse-diffusion sampler, and a sinusoidal timestep embedding. The same schedule, step factory, and sampler work against any user-supplied U-Net or custom denoising network — only `DiffusionMLP` is NNx-specific.

## Install

No extra required. `nnx.diffusion` ships with the base package:

```bash
pip install thekaveh-nnx
```

## Concepts

### Forward diffusion: adding noise

Given a clean sample `x_0`, the forward process gradually corrupts it over `T` steps:

```
x_t = sqrt(alpha_bar_t) * x_0 + sqrt(1 - alpha_bar_t) * eps,   eps ~ N(0, I)
```

where `alpha_bar_t` is the cumulative product of per-step alphas. The schedule (LINEAR or COSINE) controls how quickly `alpha_bar_t` decays to zero.

### Reverse diffusion: denoising

A denoising network `eps_theta(x_t, t)` is trained to predict the noise `eps` added at each step. At sampling time, the network iterates `T` reverse steps from `x_T ~ N(0, I)` back to `x_0`, reconstructing samples from the learned data distribution.

### The `train_step_fn` hook

Diffusion training does not fit the standard `loss_fn(net(X), Y)` shape. `diffusion_train_step_factory` wraps the DDPM noise-prediction loop in a `TrainStepFn` that plugs into `NNModel.train(train_step_fn=...)` — no changes to the training loop needed.

## Noise schedules

### `NoiseSchedulers`

Enum-as-factory for two DDPM variance schedules (same pattern as `nnx.Nets`, `nnx.Optims`). Each value's `__call__` builds and returns a `NoiseSchedule`:

```python
from nnx import NoiseSchedulers

# LINEAR — original DDPM schedule
sched_linear = NoiseSchedulers.LINEAR(T=1000, beta_min=1e-4, beta_max=2e-2)

# COSINE — smoother decay near t=T (Improved DDPM)
sched_cosine = NoiseSchedulers.COSINE(T=1000, s=0.008)

# Migrate tensors to GPU if training there
sched_gpu = NoiseSchedulers.LINEAR(T=1000).to("cuda")
```

`T` is the number of diffusion timesteps (DDPM default: 1000). `beta_min`/`beta_max` control the LINEAR schedule's variance endpoints. `s` is the cosine offset (Improved DDPM eq. 17).

### `NoiseSchedule`

Frozen dataclass holding the precomputed schedule tensors. All fields are 1D tensors of length `T`:

| Field | Description |
|---|---|
| `kind` | `NoiseSchedulers` variant that produced this schedule |
| `T` | Number of diffusion timesteps |
| `betas` | Per-step variance `beta_t` |
| `alphas` | `1 - betas` |
| `alphas_cumprod` | Cumulative product `alpha_bar_t` |
| `sqrt_alphas_cumprod` | `sqrt(alpha_bar_t)` — x_0 coefficient in q(x_t\|x_0) |
| `sqrt_one_minus_alphas_cumprod` | `sqrt(1 - alpha_bar_t)` — noise coefficient |
| `posterior_variance` | Variance of q(x_{t-1}\|x_t, x_0), used by the reverse sampler |

`.to(device)` returns a new `NoiseSchedule` with every tensor migrated. The schedule lives on CPU by default.

## Denoising network

### `DiffusionMLP`

A small conditional MLP for tabular / low-dimensional diffusion: `forward(x_t, t) -> eps_pred`. Architecture: sinusoidal time embed → Linear+GELU projection → concat with `x_t` → MLP → linear head. ReLU activations, no skip connections — intentionally minimal so the train/sample plumbing is visible end-to-end.

```python
from nnx import DiffusionMLP

net = DiffusionMLP(
    input_dim=2,              # flat feature dimension; must be positive
    hidden_dims=[64, 64],     # None defaults to [128, 128]
    time_embed_dim=16,        # must be even (positive; 0/negative degenerate); default 32
)
```

Inputs of any rank are flattened internally; output has the same shape as the input `x`. For image-space diffusion, supply your own U-Net — the same `diffusion_train_step_factory` and `sample` work against any `forward(x_t, t) -> eps` module.

### `sinusoidal_time_embed`

```python
sinusoidal_time_embed(t: torch.Tensor, dim: int) -> torch.Tensor
```

Standard transformer-style sinusoidal positional embedding for scalar timesteps. `t` is a `(B,)` tensor of per-sample integer or float timesteps; `dim` must be even (positive; 0/negative degenerate). Returns a `(B, dim)` tensor. Used internally by `DiffusionMLP`; exposed so callers building custom denoising networks can reuse the same embedding.

## Training

### `diffusion_train_step_factory`

```python
diffusion_train_step_factory(schedule: NoiseSchedule) -> TrainStepFn
```

Returns a `TrainStepFn` for `NNModel.train(train_step_fn=...)`. Each call to the returned step function:

1. Samples `t ~ Uniform[0, T)` per batch element.
2. Samples `eps ~ N(0, I)` matching `x_0`'s shape.
3. Computes `x_t = sqrt(alpha_bar_t) * x_0 + sqrt(1 - alpha_bar_t) * eps` (forward diffusion).
4. Calls `model.net(x_t, t)` to predict `eps_pred`.
5. Backprops MSE between `eps_pred` and `eps`, steps the optimizer.

Loss is reported as both `.loss` and `.error` so BEST checkpoint tracking and `ReduceLROnPlateau` have a metric. Classification metrics stay zero (not meaningful for generative training).

The schedule is built on CPU; the step function lazily migrates indexed tensors to `model.device` per call.

## Sampling

### `sample`

```python
sample(
    model: NNModel,
    schedule: NoiseSchedule,
    shape: tuple[int, ...],
    *,
    device=None,
    generator=None,
) -> torch.Tensor
```

Runs `T` reverse-diffusion steps starting from `x_T ~ N(0, I)` and returns samples of the given `shape`. Runs under `torch.no_grad()` + `eval()` with non-destructive training-mode restore (the same pattern as `NNModel.predict` and `evaluate`). Pass a `torch.Generator` for reproducible sampling.

## Usage

```python
import torch
from torch.utils.data import DataLoader, TensorDataset

from nnx import (
    Activations, Devices, DiffusionMLP, Losses, Nets,
    NNModel, NNModelParams, NNOptimParams, NNParams,
    NNSchedulerParams, NNTrainParams, NoiseSchedulers, Optims,
    diffusion_train_step_factory, sample, set_seed,
)

set_seed(0)

# 2D Gaussian mixture: four modes at (+-2, +-2)
centers = torch.tensor([[-2,-2],[-2,2],[2,-2],[2,2]], dtype=torch.float32)
idx = torch.randint(0, 4, (1024,))
X = centers[idx] + 0.3 * torch.randn(1024, 2)
loader = DataLoader(
    TensorDataset(X, torch.zeros(1024, dtype=torch.long)),
    batch_size=64, shuffle=True,
)

# Build NNModel and swap in the DiffusionMLP
model = NNModel(
    net_params=NNParams(input_dim=2, output_dim=2, hidden_dims=[16],
                        dropout_prob=0.0, activation=Activations.RELU),
    params=NNModelParams(net=Nets.FEED_FWD, device=Devices.CPU, loss=Losses.CROSS_ENTROPY),
)
model.net = DiffusionMLP(input_dim=2, hidden_dims=[64, 64], time_embed_dim=16).to(model.device)

# Build schedule and step factory
schedule = NoiseSchedulers.LINEAR(T=200)
step_fn = diffusion_train_step_factory(schedule)

# Train
run = model.train(
    params=NNTrainParams(
        n_epochs=20,
        train_loader=loader,
        optim=NNOptimParams(name=Optims.ADAM, max_lr=2e-3, momentum=(0.9, 0.999), weight_decay=0.0),
        scheduler=NNSchedulerParams(min_lr=1e-7, factor=0.5, patience=4, cooldown=1, threshold=1e-3),
    ),
    train_step_fn=step_fn,
)

first = run.idps[0].train_edp.loss
last  = run.idps[-1].train_edp.loss
print(f"Diffusion loss: {first:.4f} -> {last:.4f}")

# Sample
samples = sample(model, schedule, shape=(256, 2))
print(f"Generated {samples.shape[0]} samples; mean = {samples.mean(dim=0).tolist()}")
```

See [`examples/08_diffusion_2d_mixture.py`](https://github.com/thekaveh/NNx/blob/main/examples/08_diffusion_2d_mixture.py) for the full runnable example.

## Reference

| Symbol | Kind | Description |
|---|---|---|
| `NoiseSchedulers` | Enum-as-factory | `LINEAR` and `COSINE` DDPM variance schedules; call each variant to get a `NoiseSchedule` |
| `NoiseSchedule` | Frozen dataclass | Precomputed schedule tensors (`betas`, `alphas`, `alphas_cumprod`, `sqrt_alphas_cumprod`, `sqrt_one_minus_alphas_cumprod`, `posterior_variance`, `T`, `kind`); `.to(device)` migrates all tensors |
| `DiffusionMLP` | `nn.Module` | Conditional MLP denoiser; `forward(x_t, t) -> eps_pred`; args: `input_dim`, `hidden_dims` (default `[128,128]`), `time_embed_dim` (default `32`, must be even) |
| `diffusion_train_step_factory` | Function | Accepts a `NoiseSchedule`, returns a DDPM `TrainStepFn` for `NNModel.train(train_step_fn=...)` |
| `sample` | Function | Reverse-diffusion sampler; args: `model`, `schedule`, `shape`, optional `device`, `generator`; returns `Tensor` of shape `shape` |
| `sinusoidal_time_embed` | Function | Sinusoidal positional embedding for scalar timesteps; `t: (B,)`, `dim` must be even (positive; 0/negative degenerate); returns `(B, dim)` |

## See also

- [[Training-Paradigms]] · [[Training-Loop-and-Callbacks]] · [[Reproducibility-and-Diagnostics]] · [API reference](https://thekaveh.github.io/NNx/api/) · [source](https://github.com/thekaveh/NNx/blob/main/src/nnx/diffusion/)
