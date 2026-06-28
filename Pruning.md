<!-- source: README.md §1.2 Pruning, src/nnx/prune/ -->

# Pruning

`nnx.prune` ships two complementary pruning strategies for `nn.Linear` submodules. Both use the same fnmatch pattern filter convention as `nnx.peft.apply_lora_to` and `nnx.finetune.freeze`:

- **`magnitude_prune`** — unstructured L1 pruning. Zeros the smallest-magnitude weight entries. Pure compression; no hardware speedup on dense matmul, but the resulting weights store more zeros and compress on disk dramatically better.
- **`semi_structured_24`** — 2:4 semi-structured sparsity via `torchao`. Swaps each matched `nn.Linear`'s weight with a `SparseSemiStructuredTensor`. On Ampere+ GPUs, NVIDIA Sparse Tensor Cores execute the 2:4-sparse matmul at roughly 2× the FLOP rate of the dense path; falls back to the dense path on CPU and pre-Ampere hardware.

Neither function changes the `state_dict` schema of the surviving weights: pruned checkpoints can be loaded into the same code with `strict=True` (when using `bake=True` for `magnitude_prune`).

Structured pruning that removes entire channels or attention heads is not yet shipped — it would break `state_dict` shape compatibility the same way changing `nn.Linear` `in_features` would, and requires a per-architecture surgery API. See [[Model-Surgery]] for structural edits that preserve shape compatibility.

## `magnitude_prune`

```python
magnitude_prune(
    net: nn.Module,
    sparsity: float,           # fraction to zero, in [0, 1)
    *,
    layer_pattern: str = "*",  # fnmatch glob against dotted submodule name
    bake: bool = True,         # bake mask into plain weight tensor?
) -> int                       # number of nn.Linear submodules pruned
```

Zeroes `round(sparsity * weight.numel())` entries in each matched `nn.Linear`'s weight — the ones with the smallest absolute value (L1 unstructured, via `torch.nn.utils.prune.l1_unstructured`). Mutates `net` in place.

`sparsity` must be in `[0, 1)`. A value of `0.0` is a valid no-op; `1.0` is rejected.

Returns the number of `nn.Linear` submodules that were pruned. Returns `0` if `layer_pattern` matched nothing.

### `bake=True` (default) — checkpoint-safe

Calls `torch.nn.utils.prune.remove` immediately after pruning each layer. The mask is baked into a plain `weight` tensor with zeros; the `state_dict` layout stays identical to the pre-prune network (`weight` + `bias` only). Pruned checkpoints load back under `strict=True`.

**Trade-off:** the mask is gone — any subsequent fine-tuning immediately regrows the zeroed entries and sparsity drifts toward dense. Use `bake=True` for one-shot "prune → deploy" workflows.

### `bake=False` — iterative schedules

The reparameterization stays in place: `state_dict` carries `<name>.weight_orig` + `<name>.weight_mask` instead of `<name>.weight`. Successive `magnitude_prune` calls with `bake=False` compose with the existing mask. Call `torch.nn.utils.prune.remove` once at the end to bake.

**Idempotency:** calling `magnitude_prune` twice at the same sparsity is a no-op on the second call — L1 unstructured picks the smallest-magnitude entries, which after the first prune are the already-zeroed positions.

```python
from nnx.prune import magnitude_prune

# One-shot 50% sparsity — checkpoint-safe
n_pruned = magnitude_prune(model.net, sparsity=0.5)
print(f"Pruned {n_pruned} Linear layers")

# Target only the first layer
magnitude_prune(model.net, sparsity=0.7, layer_pattern="layers.0")

# Iterative: accumulate masks across epochs, bake at the end
import torch.nn.utils.prune as torch_prune
for epoch in range(5):
    # ... train one epoch ...
    magnitude_prune(model.net, sparsity=0.20, bake=False)
for _, mod in model.net.named_modules():
    if isinstance(mod, torch.nn.Linear):
        torch_prune.remove(mod, "weight")  # bake once at the end
```

## `semi_structured_24`

```python
semi_structured_24(
    net: nn.Module,
    *,
    layer_pattern: str = "*",  # fnmatch glob against dotted submodule name
) -> int                       # number of nn.Linear submodules swapped
```

Applies 2:4 semi-structured sparsity to each matched `nn.Linear` via `torchao.sparsity.sparsify_`. Every 4 consecutive weight entries keep exactly 2 (the top-2 by absolute value) and zero the other 2. NVIDIA Sparse Tensor Cores (Ampere, sm_80+) execute the sparse matmul at roughly 2× the FLOP rate of the dense path.

Returns the number of `nn.Linear` submodules swapped. Returns `0` immediately (without invoking torchao at all) if `layer_pattern` matched nothing — avoids the CUDA-only kernel error on CPU dry-runs.

**Hardware requirement:** CUDA on Ampere (sm_80) or newer. CPU and pre-Ampere raise `RuntimeError` at the sparse-tensor construction site (inside torchao/torch.sparse). Use `magnitude_prune` for the pure-compression path on CPU.

**Caller responsibility:** `torchao.sparsity.sparsify_` does NOT enforce the 2:4 mask before the swap. You should either:

- Pre-mask to a valid 2:4 pattern via `magnitude_prune`, then call `semi_structured_24`, or
- Accept the top-2-per-4-group approximation that `to_sparse_semi_structured` picks automatically.

**Import:** `torchao` is imported inside `semi_structured_24`'s function body — users on the magnitude-only path pay no dep cost at import time. Raises `ImportError` if `torchao` isn't installed.

```python
from nnx.prune import magnitude_prune, semi_structured_24

# On an Ampere+ GPU: pre-mask to 50%, then convert to hardware sparse
model.net.cuda()
magnitude_prune(model.net, sparsity=0.5)
n = semi_structured_24(model.net)
print(f"Swapped {n} Linear layers to 2:4 SparseSemiStructuredTensor")
```

## Usage — prune → finetune → re-prune

```python
import torch
from torch.utils.data import DataLoader, TensorDataset
from nnx import (
    Activations, Devices, Losses, Nets,
    NNModel, NNModelParams, NNOptimParams, NNParams,
    NNSchedulerParams, NNTrainParams, Optims, set_seed,
)
from nnx.prune import magnitude_prune

set_seed(42)

# Build and train a small classifier
model = NNModel(
    net_params=NNParams(input_dim=16, output_dim=3, hidden_dims=[64, 32],
                        dropout_prob=0.1, activation=Activations.RELU),
    params=NNModelParams(net=Nets.FEED_FWD, device=Devices.CPU, loss=Losses.CROSS_ENTROPY),
)
X = torch.randn(512, 16);  proj = torch.randn(16, 3);  y = (X @ proj).argmax(dim=1)
loader = DataLoader(TensorDataset(X[:400], y[:400]), batch_size=64, shuffle=True)
val_loader = DataLoader(TensorDataset(X[400:], y[400:]), batch_size=64)

model.train(params=NNTrainParams(
    n_epochs=5, train_loader=loader, val_loader=val_loader,
    optim=NNOptimParams(name=Optims.ADAM, max_lr=1e-2, momentum=(0.9, 0.999), weight_decay=0.0),
    scheduler=NNSchedulerParams(min_lr=1e-6, factor=0.5, patience=2, cooldown=1, threshold=1e-3),
))

# Phase 2: prune 50% — bake=True keeps state_dict shape-compatible
n = magnitude_prune(model.net, sparsity=0.5)
print(f"Pruned {n} layers")

# Phase 3: brief fine-tune (bake=True means zeros can regrow)
model.train(params=NNTrainParams(
    n_epochs=3, train_loader=loader, val_loader=val_loader,
    optim=NNOptimParams(name=Optims.ADAM, max_lr=5e-3, momentum=(0.9, 0.999), weight_decay=0.0),
    scheduler=NNSchedulerParams(min_lr=1e-6, factor=0.5, patience=2, cooldown=1, threshold=1e-3),
))

# Phase 4: re-prune to target sparsity and deploy
magnitude_prune(model.net, sparsity=0.5)
```

See [`examples/19_prune_mnist.py`](https://github.com/thekaveh/NNx/blob/main/examples/19_prune_mnist.py) for the full runnable example.

## Reference

| Symbol | Kind | Description |
|---|---|---|
| `magnitude_prune` | Function | L1 unstructured pruning on matched `nn.Linear` layers; `sparsity in [0,1)`; `bake=True` (default) restores plain `weight` tensor; returns count pruned |
| `semi_structured_24` | Function | 2:4 semi-structured sparsity via torchao on matched `nn.Linear` layers; requires Ampere+ GPU; returns count swapped; 0 if no match |

## See it in practice

Worked end-to-end in [ml-lab](https://github.com/thekaveh/ml-lab):

- [pruning-mnist-ffnn-pytorch](https://github.com/thekaveh/ml-lab/blob/main/pruning-mnist-ffnn-pytorch/notebook.ipynb) — sweeps magnitude-based sparsity levels using `nnx.prune.magnitude_prune` on a trained MNIST `FeedFwdNN`.

## See also

- [[Quantization]] · [[Fine-Tuning]] · [[Model-Surgery]] · [[PEFT]] · [API reference](https://thekaveh.github.io/NNx/api/) · [source](https://github.com/thekaveh/NNx/blob/main/src/nnx/prune/)
