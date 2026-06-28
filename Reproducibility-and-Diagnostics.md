<!-- source: README.md §4.2, docs/concepts.md §13, src/nnx/seeding.py, src/nnx/lr_finder.py -->

# Reproducibility and Diagnostics

NNx provides three reproducibility primitives — `set_seed`, `dataloader_worker_init_fn`, and `NNTrainParams.seed` — and two diagnostic helpers: `lr_finder` for pre-flight LR sweeps, and `env_snapshot` for capturing the runtime environment into `metadata.yaml`.

---

## set_seed

`set_seed(seed: int, strict: bool = False) → None`

Pins every RNG that affects training to a single integer seed:

- Python `random`
- NumPy `numpy.random`
- PyTorch CPU seed (`torch.manual_seed`)
- PyTorch CUDA seed (all devices, via `torch.cuda.manual_seed_all`)
- cuDNN deterministic mode + benchmark=False (when cuDNN is available)
- `os.environ["PYTHONHASHSEED"]` for spawned subprocesses (DataLoader workers on macOS/Windows use the `spawn` start method)

```python
from nnx import set_seed

set_seed(42)              # standard — fast, reproducible on same hardware
set_seed(42, strict=True) # also calls torch.use_deterministic_algorithms(True)
                          # + sets CUBLAS_WORKSPACE_CONFIG=:4096:8
                          # slower; raises on ops with no deterministic CUDA kernel
```

**Strict mode** (`strict=True`) opts into `torch.use_deterministic_algorithms(True)` for bit-for-bit identical training across runs on the same hardware. It is slower and may raise on CUDA operations that lack a deterministic kernel. Use it only when exact reproducibility matters more than throughput.

**Current-process hash note:** `PYTHONHASHSEED` is set in the environment for spawned subprocesses, but cannot retroactively affect the current Python interpreter's hash state (that was fixed at startup). For full hash determinism in the main process, set `PYTHONHASHSEED=<N>` in the shell before invoking Python.

---

## dataloader_worker_init_fn

`dataloader_worker_init_fn(worker_id: int) → None`

Per-worker seed initializer for use as `DataLoader(worker_init_fn=...)`. Without it, DataLoader workers inherit a non-deterministic numpy/python RNG even when the parent process is seeded.

The worker seed is derived as `(torch.initial_seed() % 2**32 + worker_id) % 2**32`, where `torch.initial_seed()` returns the base seed propagated by PyTorch to that worker. This ensures each worker gets a distinct, deterministic seed derived from the parent's seed.

```python
from nnx import set_seed, dataloader_worker_init_fn
from torch.utils.data import DataLoader
import torch

set_seed(42)

loader = DataLoader(
    dataset,
    batch_size=32,
    shuffle=True,
    num_workers=4,
    generator=torch.Generator().manual_seed(42),
    worker_init_fn=dataloader_worker_init_fn,
)
```

`NNGraphDataset` automatically passes `worker_init_fn=dataloader_worker_init_fn` to every `NeighborLoader` it constructs because graph neighbor sampling with `num_workers > 0` requires both the `generator=` (for the shuffle sampler) and the `worker_init_fn` (for per-worker numpy/python seeding). See [[Datasets]].

---

## NNTrainParams.seed

`NNTrainParams(seed=42, ...)` calls `set_seed(seed)` at the entry of `model.train()`, before the first epoch. This is the most ergonomic place to pin reproducibility: the seed flows into `run.yaml` (and thus into the run id hash), so two runs with different seeds produce different ids and don't overwrite each other on disk.

```python
from nnx import NNTrainParams

train_params = NNTrainParams(
    n_epochs=20,
    train_loader=train_loader,
    val_loader=val_loader,
    seed=42,         # pins at train() entry; also part of the run id hash
    ...
)
```

The full reproducibility recipe layers all three levels:

```python
from nnx import set_seed, dataloader_worker_init_fn, NNTrainParams
import torch

# 1. Global seed before data setup
set_seed(42)

# 2. Per-worker seeding in the DataLoader
loader = DataLoader(..., worker_init_fn=dataloader_worker_init_fn)

# 3. Re-pin at train() entry (also persists in run.yaml)
train_params = NNTrainParams(seed=42, ...)
```

---

## lr_finder

`lr_finder(model, train_loader, *, loss_fn, ...) → LRFinderResult`

Runs a fastai-style exponential LR sweep from `start_lr` to `end_lr` over `num_iter` iterations, recording the loss at each step. The recommended `max_lr` is the LR at the steepest descent point of the EMA-smoothed loss curve — the Smith (2017) heuristic.

The sweep is **non-destructive**: model weights, training mode, and all seeded RNG streams (CPU, CUDA/MPS, and any `generator=` attached to the loader's sampler) are snapshotted before the sweep and restored inside a `try/finally` on exit — even when the sweep raises mid-iteration. You can call `lr_finder` as a pre-flight check inside the same script that trains for real without disturbing reproducibility.

```python
from nnx import lr_finder
import torch.nn.functional as F

result = lr_finder(
    model.net,
    train_loader,
    loss_fn=F.cross_entropy,   # (y_hat, Y) → scalar Tensor
    start_lr=1e-7,
    end_lr=10.0,
    num_iter=100,
)
print(f"Suggested max_lr: {result.suggested_lr:.2e}")
result.figure.show()

# Plug directly into your training config:
from nnx import NNOptimParams, Optims
optim = NNOptimParams(name=Optims.ADAM, max_lr=result.suggested_lr, ...)
```

**Arguments:**

| Arg | Default | Description |
|-----|---------|-------------|
| `model` | required | `nn.Module` to sweep against |
| `train_loader` | required | `DataLoader` yielding `(X, Y)` batches |
| `loss_fn` | required | `(y_hat, Y) → scalar Tensor` |
| `optimizer_cls` | `torch.optim.Adam` | Optimizer class for the sweep |
| `start_lr` | `1e-7` | Low end of the sweep; must be > 0 |
| `end_lr` | `10.0` | High end; must be > `start_lr` |
| `num_iter` | `100` | Number of iterations; must be >= 2 |
| `diverge_threshold` | `4.0` | Stop when EMA-smoothed loss > `threshold × smoothed_min` |
| `device` | `None` | Inferred from first model parameter |
| `ema_alpha` | `0.5` | EMA smoothing coefficient |

The sweep early-exits when the smoothed loss exceeds `diverge_threshold × smoothed_min`; the smoothed min is used (not raw min) to avoid an anomalously low first-batch loss pulling the threshold too tight.

---

## LRFinderResult

Frozen dataclass returned by `lr_finder`:

| Field | Type | Description |
|-------|------|-------------|
| `lrs` | `list[float]` | Learning rates exercised |
| `losses` | `list[float]` | Raw per-step loss values |
| `suggested_lr` | `float` | Smith-2017 heuristic: LR at steepest descent of EMA-smoothed curve |
| `figure` | `plotly.graph_objects.Figure` | Loss vs log(LR) with suggested LR marked |

```python
from nnx import LRFinderResult

result: LRFinderResult = lr_finder(model.net, train_loader, loss_fn=F.cross_entropy)
print(result.suggested_lr)   # e.g., 0.003
result.figure.show()          # interactive Plotly chart
```

---

## env_snapshot

`env_snapshot(force_refresh: bool = False) → dict`

Captures a JSON-serializable snapshot of the runtime environment:

```python
from nnx import env_snapshot

snap = env_snapshot()
# {
#   "nnx": "0.2.0",
#   "python": "3.11.5",
#   "torch": "2.3.0",
#   "numpy": "1.26.4",
#   "platform": "macOS-...",
#   "cuda_available": False,
#   "cuda_device_count": 0,
#   "git_commit": "7954205...",
#   "git_dirty": False,
# }
```

The result is memoized within the process (hardware and versions do not change between calls). Use `force_refresh=True` to re-capture — useful in tests that mutate the environment, or to re-stamp the git state after a mid-session commit.

NNx calls `env_snapshot()` automatically at the start of every `model.train()` and writes the result to `runs/<id>/metadata.yaml` alongside `run.yaml`. This file is NOT included in the run id hash — two identical experiments on different machines write to the same directory, which is intentional.

Fields degrade gracefully to `None` when unavailable (e.g., `git_commit` is `None` outside a git repo or when `git` is not on PATH).

---

## Reference

| Symbol | Kind | Description |
|--------|------|-------------|
| `set_seed` | function | Pins Python / NumPy / PyTorch / cuDNN RNGs; `strict=True` for deterministic CUDA |
| `dataloader_worker_init_fn` | function | Per-worker seed init; pass as `DataLoader(worker_init_fn=...)` |
| `lr_finder` | function | Non-destructive exponential LR sweep; returns `LRFinderResult` |
| `LRFinderResult` | frozen dataclass | `lrs`, `losses`, `suggested_lr`, `figure` |
| `env_snapshot` | function | Captures nnx/torch/python/git environment; auto-written to `metadata.yaml` |

## See it in practice

`set_seed` is called at the top of nearly every ml-lab notebook to pin all RNGs before data setup. Examples:

- [tabular_classification-iris-mlp-pytorch](https://github.com/thekaveh/ml-lab/blob/main/tabular_classification-iris-mlp-pytorch/notebook.ipynb) — calls `set_seed` before building the `NNTabularDataset` and `NNModel`.
- [quantization-mnist-ffnn-pytorch](https://github.com/thekaveh/ml-lab/blob/main/quantization-mnist-ffnn-pytorch/notebook.ipynb) — calls `set_seed` at notebook start before constructing the PTQ/QAT training pipeline.

## See also

- [[Datasets]] · [[Training-Loop-and-Callbacks]] · [[Persistence-Runs-and-Checkpoints]] · [[Params-Reference-Core]]
- [API reference](https://thekaveh.github.io/NNx/api/) · [source: seeding.py](https://github.com/thekaveh/NNx/blob/main/src/nnx/seeding.py) · [source: lr_finder.py](https://github.com/thekaveh/NNx/blob/main/src/nnx/lr_finder.py)
