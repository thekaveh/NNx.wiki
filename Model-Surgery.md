<!-- source: docs/surgery.md, src/nnx/surgery/ -->

# Model Surgery

`nnx.surgery` ships five primitives that take a trained `nn.Module` and return a fresh module with a structural change applied. Four are **function-preserving** in some sense — `widen` and `deepen` unconditionally preserve the forward output (within FP32 rounding, `atol=1e-5`); `low_rank_factorize` is function-preserving at max rank and approximate below; `expand_embedding` preserves the forward output on original token IDs. Only `drop_layer` is purely chain-preserving — it changes the function the network computes and must be refined via `NNModel.train()` to recover quality. See the table below for the per-primitive breakdown.

The compositional payoff: every primitive returns a fresh `nn.Module` (deep-copied and edited), so the caller's reference to the original survives. That module is a drop-in target for `NNModel.train()` — surgery and training-loop refinement in one toolkit.

## The five primitives at a glance

| Primitive | Operation | Function-preserving? | Returns |
|---|---|---|---|
| `widen(model, *, layer_name, new_width)` | Net2WiderNet — grow `out_features`, halve downstream weights | Yes | fresh `nn.Module` |
| `deepen(model, *, after_layer_name)` | Net2DeeperNet — identity-init Linear after a ReLU | Yes (ReLU only) | fresh `nn.Module` |
| `drop_layer(model, *, layer_name, importance=None)` | Replace named layer with `nn.Identity` | No — chain-preserving only | fresh `nn.Module` |
| `low_rank_factorize(linear, *, rank, method='svd')` | SVD truncation: Linear → `Sequential(Linear, Linear)` | Yes at max rank, approximate below | fresh `nn.Sequential` |
| `expand_embedding(emb, *, new_num_embeddings, init=...)` | Resize Embedding; preserve original rows | Yes on original token IDs | `(nn.Embedding, frozen_mask)` |

## `widen`

```python
widen(model, *, layer_name: str, new_width: int, rng_seed: Optional[int] = 0) -> nn.Module
```

Net2WiderNet (Chen/Goodfellow/Shlens, ICLR 2016): grows a `nn.Linear`'s `out_features` from its current width to `new_width` by duplicating randomly chosen output units and dividing the next layer's corresponding incoming weights by each unit's replication count. The forward output is preserved exactly before any training step. `rng_seed=0` (default) makes unit selection deterministic; pass `None` for non-deterministic behaviour.

```python
from nnx import widen
import torch

new_net = widen(model.net, layer_name="layers.0", new_width=64)

x = torch.randn(8, model.net.params.input_dim)
with torch.no_grad():
    assert torch.allclose(model.net(x), new_net(x), atol=1e-5), "function-preservation broken"
```

Parameter growth for `nn.Linear(in=4, out=8)` → `nn.Linear(4, out=new_width)`:

| Layer | Before | After (`new_width=16`) |
|---|---|---|
| First Linear (weight + bias) | `8·4 + 8 = 40` | `16·4 + 16 = 80` |
| Second Linear (weight + bias) | `2·8 + 2 = 18` | `2·16 + 2 = 34` |
| **Total** | **58** | **114** (+56) |

## `deepen`

```python
deepen(model, *, after_layer_name: str) -> nn.Module
```

Net2DeeperNet: inserts an identity-initialized `nn.Linear` (weight = identity, bias = 0) after the named layer. The inserted layer has `dim × dim + dim` parameters.

**ReLU only.** The identity trick is function-preserving only through ReLU activations. For sigmoid, tanh, or GELU networks, `deepen` raises `TypeError` (bad insertion site — the layer is not a ReLU-in-Sequential or is not of a supported type) or `ValueError` (detected activation other than ReLU, or `after_layer_name` does not exist). A `KeyError` is raised when the name does not resolve to a submodule.

```python
from nnx import deepen

new_net = deepen(model.net, after_layer_name="layers.0")
```

Parameter growth for `Sequential(Linear(4,8), ReLU(), Linear(8,2))`:

| Layer | Before | After |
|---|---|---|
| Linear(4, 8) | 40 | 40 |
| Identity-init Linear(8, 8) | — | 72 |
| Linear(8, 2) | 18 | 18 |
| **Total** | **58** | **130** (+72) |

## `drop_layer`

```python
drop_layer(model, *, layer_name: Union[str, list[str]], importance=None) -> nn.Module
```

Replaces the named layer with `nn.Identity`. Chain-preserving (dotted-name lookup, downstream shapes, and the forward pass all still work), but the function the network computes changes — the dropped layer's transformation is removed. Parameter count drops by the entire dropped layer.

`layer_name` accepts either a single dotted submodule name or a list of candidate names. When a list is given, `importance` must also be supplied — the candidate with the **minimum** importance score is dropped (i.e. the one that contributes least to the output). `importance` is ignored when `layer_name` is a plain string (the replacement is unconditional).

```python
from nnx import drop_layer

pruned_net = drop_layer(model.net, layer_name="layers.1")
# Refine via NNModel.train() to recover quality
```

## `low_rank_factorize`

```python
low_rank_factorize(linear, *, rank: int, method: str = "svd") -> nn.Sequential
```

Replaces an `nn.Linear(in, out)` with a rank-k SVD truncation returned as `nn.Sequential(nn.Linear(in, rank), nn.Linear(rank, out))`. At `rank == min(out, in)` (full rank), the factored form is function-preserving (exact). Below max rank, the approximation is Eckart-Young-bounded (Frobenius error bounded by the L2 norm of the discarded singular values).

Breakeven rank below which factoring saves parameters: `rank* = out*in / (out + in)`. For a 64×32 Linear, `rank* ≈ 21`.

```python
from nnx import low_rank_factorize

# Compress a 64→32 Linear by ~61%
factored = low_rank_factorize(model.net.layers[0], rank=8)
# factored: Sequential(Linear(64,8), Linear(8,32)) — 800 params vs 2080
```

Parameter count for `nn.Linear(in=64, out=32)`:

| Form | Params | Delta |
|---|---|---|
| Original | 2080 | — |
| rank=8 | 800 | −1280 (−61%) |
| rank=16 | 1568 | −512 (−25%) |
| rank=32 (max, exact) | 3104 | +1024 |

## `expand_embedding`

```python
expand_embedding(
    emb: nn.Embedding,
    *,
    new_num_embeddings: int,
    init: str = "zeros",    # "zeros" or "copy_mean"
) -> tuple[nn.Embedding, torch.Tensor]
```

Resizes an `nn.Embedding` from its current `num_embeddings` to `new_num_embeddings`. Original rows are preserved exactly (function-preserving for token IDs `< old_num`). New rows are initialized per `init`:

- `"zeros"` — safe default; new tokens start at the zero vector.
- `"copy_mean"` — new rows warm-start near the existing embedding manifold's mean.

Returns `(new_emb, frozen_mask)` where `frozen_mask` is a bool tensor of shape `(new_num_embeddings,)` — `True` for rows from the original, `False` for new rows. The returned module must be reattached before use:

```python
from nnx import expand_embedding, NNParamGroupSpec, NNOptimParams, Optims

new_emb, frozen_mask = expand_embedding(model.net.embed, new_num_embeddings=20_000, init="copy_mean")
model.net.embed = new_emb   # reattach — expand_embedding returns a NEW module

# Register a gradient hook to zero frozen-row gradients during backward
keep = (~frozen_mask).unsqueeze(1)
new_emb.weight.register_hook(lambda g: g * keep.to(g.dtype))

# Give the embedding a decay-free param group so Adam weight-decay doesn't drift frozen rows
optim = NNOptimParams(
    name=Optims.ADAM, max_lr=1e-2, momentum=(0.9, 0.999), weight_decay=5e-5,
    param_groups=[NNParamGroupSpec(name_pattern="embed.*", weight_decay=0.0)],
)
```

Parameter growth: `(new_num_embeddings - old_num) * embedding_dim` new-row weights, regardless of `init`.

`nnx.finetune.freeze` covers the simpler case of freezing entire parameter tensors via fnmatch globs; `frozen_mask` covers the row-level case that `freeze` cannot reach.

## End-to-end: load → surgery → refine

The canonical surgery workflow: load a trained checkpoint, apply a function-preserving edit, hand the surged net to `NNModel.train()` for a brief refinement pass.

```python
import torch
from torch.utils.data import DataLoader, TensorDataset
from nnx import (
    NNCheckpoint, NNModel, NNModelParams, NNOptimParams, NNParams,
    NNRun, NNSchedulerParams, NNTrainParams,
    Activations, Checkpoints, Devices, Losses, Nets, Optims, widen,
)

# 1. Load a previously trained run
run  = NNRun.load(id="<run-id>")
ckpt = NNCheckpoint.load(run=run.id, type=Checkpoints.BEST)
model = NNModel.from_checkpoint(checkpoint=ckpt)

# 2. Apply surgery — widen the first hidden layer
new_net = widen(model.net, layer_name="layers.0", new_width=64)

x = torch.randn(8, model.net.params.input_dim)
with torch.no_grad():
    assert torch.allclose(model.net(x), new_net(x), atol=1e-5)

# 3. Rewire NNModel around the wider net
new_params = NNParams(
    input_dim=model.net.params.input_dim,
    output_dim=model.net.params.output_dim,
    hidden_dims=[64, *model.net.params.hidden_dims[1:]],
    dropout_prob=model.net.params.dropout_prob,
    activation=model.net.params.activation,
)
refined = NNModel(
    net_params=new_params,
    params=NNModelParams(net=Nets.FEED_FWD, device=Devices.CPU, loss=Losses.CROSS_ENTROPY),
)
refined.net.load_state_dict(new_net.state_dict())

# 4. Refine — function-preservation means the starting point is still good
train_loader = DataLoader(
    TensorDataset(torch.randn(256, 8), torch.randint(0, 3, (256,))),
    batch_size=32, shuffle=True,
)
refined.train(params=NNTrainParams(
    n_epochs=3,
    train_loader=train_loader,
    optim=NNOptimParams(name=Optims.ADAM, max_lr=1e-3, momentum=(0.9, 0.999), weight_decay=5e-5),
    scheduler=NNSchedulerParams(min_lr=1e-7, factor=0.5, patience=3, cooldown=1, threshold=1e-3),
))
```

The same template works for every function-preserving primitive — only the surgery line and the `NNParams` you rebuild around it change.

## Function-preservation contract

For `widen`, `deepen`, and `low_rank_factorize` at max rank, the test suite asserts:

```python
assert torch.allclose(orig(x), surged(x), atol=1e-5), (
    f"surgery broke function-preservation: max diff "
    f"{(orig(x) - surged(x)).abs().max().item():.2e}"
)
```

Do not relax this tolerance. If a change to these primitives produces `max diff > 1e-5`, the surgery is broken — the whole point is that the post-surgery model is immediately a good starting point for training; an accuracy cliff at step 0 defeats the construction.

**When function-preservation does not hold:**

- `deepen` rejects non-ReLU activations with `ValueError`.
- `drop_layer` is never function-preserving (except degenerate cases where the dropped layer was already the identity on its inputs).
- `low_rank_factorize` at `rank < min(out, in)` is an approximation. The Frobenius error is bounded by the L2 norm of the discarded singular values (Eckart-Young).
- `expand_embedding` preserves original rows exactly; new rows must be trained.

## Reference

| Symbol | Kind | Function-preserving | Description |
|---|---|---|---|
| `widen` | Function | Yes | Net2WiderNet; grows `out_features`, halves downstream weights; `(model, *, layer_name, new_width)` |
| `deepen` | Function | Yes (ReLU only) | Net2DeeperNet; inserts identity-init Linear; `(model, *, after_layer_name)` |
| `drop_layer` | Function | No | Replaces named layer with `nn.Identity`; chain-preserving; `(model, *, layer_name, importance=None)` |
| `low_rank_factorize` | Function | Yes at max rank | SVD truncation; returns `nn.Sequential(Linear, Linear)`; `(linear, *, rank, method='svd')` |
| `expand_embedding` | Function | Yes on original rows | Resizes Embedding; returns `(new_emb, frozen_mask)`; `(emb, *, new_num_embeddings, init='zeros')` |

## See it in practice

Worked end-to-end in [ml-lab](https://github.com/thekaveh/ml-lab):

- [model_surgery-mnist-ffnn-pytorch](https://github.com/thekaveh/ml-lab/blob/main/model_surgery-mnist-ffnn-pytorch/notebook.ipynb) — applies `nnx.surgery.widen` and `nnx.surgery.deepen` for function-preserving architectural edits on a trained MNIST `FeedFwdNN`.

## See also

- [[Fine-Tuning]] · [[PEFT]] · [[Pruning]] · [[Training-Loop-and-Callbacks]] · [API reference](https://thekaveh.github.io/NNx/api/) · [source](https://github.com/thekaveh/NNx/blob/main/src/nnx/surgery/)
