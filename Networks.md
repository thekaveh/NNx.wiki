<!-- source: README.md §1.2 Networks, src/nnx/nn/net/ -->

# Networks

NNx ships five built-in `nn.Module` implementations selectable via the `Nets` enum in `NNModelParams` (`FEED_FWD`, `GRAPH_CONV`, `GRAPH_SAGE`, `GRAPH_ATT`, `TRANSFORMER`). Each is constructed from a frozen-dataclass config (`NNParams` or `NNTransformerParams`) so model shape, dropout, and activation are always traceable on disk. Three additional architectures are constructed directly (not via `Nets` or `NNModelParams`): `ViTNN` (Vision Transformer encoder for I-JEPA, takes direct kwargs), `ViTBlock` (single pre-norm ViT block, reused by `JEPAPredictor`), and `MoELinear` (sparse mixture-of-experts drop-in for `nn.Linear`). `GraphNNBase` is the abstract shared base for the three GNN variants.

Switching architectures is a single field change:

```python
from nnx import NNModelParams, Nets, Losses, Devices

NNModelParams(net=Nets.FEED_FWD,  device=Devices.CPU, loss=Losses.CROSS_ENTROPY)
NNModelParams(net=Nets.GRAPH_CONV, device=Devices.CPU, loss=Losses.CROSS_ENTROPY)
NNModelParams(net=Nets.TRANSFORMER, device=Devices.CPU, loss=Losses.CROSS_ENTROPY)
```

---

## FeedFwdNN

Standard fully-connected MLP for tabular and flattened-image inputs.

**Constructor:** `FeedFwdNN(params: NNParams)`

`NNParams` fields that shape the network:

| Field | Meaning |
|-------|---------|
| `input_dim` | Number of input features |
| `hidden_dims` | List of hidden layer widths, e.g. `[128, 64]` |
| `output_dim` | Number of classes / output neurons |
| `dropout_prob` | Applied after each hidden activation |
| `activation` | `Activations` enum value (e.g. `Activations.RELU`) |

The forward pass flattens the input to `(B, input_dim)`, applies all-but-last layers with activation + dropout, then a bare final linear layer. Selected via `Nets.FEED_FWD`.

```python
from nnx import NNModel, NNParams, NNModelParams, Activations, Devices, Losses, Nets

net_params = NNParams(
    input_dim=16, output_dim=3,
    hidden_dims=[64, 32],
    dropout_prob=0.1,
    activation=Activations.RELU,
)
model = NNModel(
    net_params=net_params,
    params=NNModelParams(net=Nets.FEED_FWD, device=Devices.CPU, loss=Losses.CROSS_ENTROPY),
)
```

---

## GraphNNBase

Abstract shared base for the three GNN architectures. `GraphConvNN`, `GraphSageNN`, and `GraphAttNN` all subclass `GraphNNBase` and differ only in how `_build_layers()` constructs the PyG message-passing layers.

**Shared forward signature:** `forward(X: Tensor, E: Tensor) → Tensor`

- `X` — node feature matrix `(N, in_channels)`
- `E` — edge index `(2, num_edges)`

**Shared utilities:**

- `unpack_batch(batch)` — extracts `(x, edge_index), y` from a PyG `Data` subgraph.
- `seed_count(batch)` — returns the number of seed nodes at the head of a `NeighborLoader` subgraph (prevents val/test label leakage into training loss).

You will not instantiate `GraphNNBase` directly; use one of the three concrete subclasses below.

---

## GraphConvNN

GCN (Kipf & Welling, 2017) using `torch_geometric.nn.GCNConv`.

**Constructor:** `GraphConvNN(params: NNParams)`

Use for homogeneous node-classification tasks where spectral graph convolutions are a good inductive bias. Selected via `Nets.GRAPH_CONV`.

```python
from nnx import NNModelParams, NNParams, Nets, Devices, Losses

model_params = NNModelParams(net=Nets.GRAPH_CONV, device=Devices.CPU, loss=Losses.CROSS_ENTROPY)
net_params   = NNParams(input_dim=1433, output_dim=7, hidden_dims=[64])
# Then wrap in NNModel and feed NNGraphDataset loaders.
```

---

## GraphSageNN

GraphSAGE (Hamilton et al., 2017) using `torch_geometric.nn.SAGEConv`. Samples a fixed-size neighborhood instead of using the full adjacency — memory-efficient for large graphs. Selected via `Nets.GRAPH_SAGE`.

**Constructor:** `GraphSageNN(params: NNParams)`

---

## GraphAttNN

Graph Attention Network (Velickovic et al., 2018) using `torch_geometric.nn.GATConv`. Attention weights are computed per-edge, allowing the model to weight neighbors differently. Requires `n_heads` in `NNParams`. Selected via `Nets.GRAPH_ATT`.

**Constructor:** `GraphAttNN(params: NNParams)`

```python
from nnx import NNParams

# Pass n_heads for the attention mechanism:
net_params = NNParams(input_dim=1433, output_dim=7, hidden_dims=[64], n_heads=4)
```

---

## TransformerNN

Decoder-only LM Transformer with RMSNorm pre-norm, Rotary Positional Embeddings (RoPE), SwiGLU FFN, tied input/output embeddings, and a fused QKV projection. Designed for language modeling; also used as the backbone for DPO and GGUF export.

**Constructor:** accepts `NNTransformerParams` (a subclass of `NNParams`) with additional fields: `vocab_size`, `n_layers`, `d_model`, `max_seq_len`, `ffn_mult`, `rope_base`, `tie_embeddings`, `attn_dropout`, `resid_dropout`.

Requires the `lm` extra: `pip install "thekaveh-nnx[lm]"`. Selected via `Nets.TRANSFORMER`.

See [[Language-Modeling]] for the full walkthrough.

---

## ViTNN

Small Vision Transformer encoder built for I-JEPA self-supervised pretraining on 32×32 images on CPU. Uses bidirectional (non-causal) self-attention, learned positional embeddings, and patch embedding via `Conv2d(kernel=stride=patch_size)`.

**Constructor:** all keyword-only, no `NNParams` wrapper.

```python
from nnx import ViTNN

vit = ViTNN(
    image_size=32,
    patch_size=4,
    in_channels=3,
    d_model=64,
    n_layers=4,
    n_heads=4,
    ffn_mult=4,
    attn_dropout=0.0,
    resid_dropout=0.0,
)
```

**Forward:** `forward(x: (B, C, H, W), mask: Optional[BoolTensor[B, n_patches]]=None) → (B, T_kept + 1, d_model)`. The leading token is the learned CLS. When `mask` is provided (I-JEPA context mask, `True`=keep), masked patches are dropped before attention. `image_size` must be divisible by `patch_size`; all dimensions must be positive.

---

## ViTBlock

The composable attention + FFN block inside `ViTNN`. Pre-norm shape: `x = x + attn(RMSNorm(x)); x = x + ffn(RMSNorm(x))`, with bidirectional attention and a SwiGLU FFN.

**Constructor:** `ViTBlock(d_model, n_heads, ffn_mult=4, attn_dropout=0.0, resid_dropout=0.0)`

All three of `d_model`, `n_heads`, `ffn_mult` must be positive; both dropout rates must be in `[0, 1]`. Use `ViTBlock` when composing a custom ViT-style network without the full `ViTNN` wrapper.

---

## MoELinear

A drop-in replacement for `nn.Linear` that implements sparse top-k Mixture-of-Experts routing with a Switch-style load-balancing auxiliary loss. Use with `moe_train_step_factory` from `nnx.paradigms`.

```python
from nnx import MoELinear

layer = MoELinear(in_features=128, out_features=64, num_experts=8, top_k=2)
# Replace nn.Linear layers in an existing net, then train with moe_train_step_factory.
```

After each forward call, `layer.last_aux_loss` holds the load-balancing penalty; `moe_train_step_factory` sums this across all `MoELinear` layers and adds it to the main loss. See [[Training-Paradigms]] and `examples/14_moe_classifier.py`.

---

## Usage — full classification example

```python
import torch
from torch.utils.data import DataLoader, TensorDataset

from nnx import (
    NNModel, NNParams, NNModelParams, NNTrainParams,
    NNOptimParams, NNSchedulerParams,
    Activations, Devices, Losses, Nets, Optims,
)

X = torch.randn(256, 16)
y = torch.randint(0, 3, (256,))
loader = DataLoader(TensorDataset(X, y), batch_size=32, shuffle=True)

net_params   = NNParams(input_dim=16, output_dim=3, hidden_dims=[64, 32],
                        dropout_prob=0.1, activation=Activations.RELU)
model_params = NNModelParams(net=Nets.FEED_FWD, device=Devices.CPU, loss=Losses.CROSS_ENTROPY)
model = NNModel(net_params=net_params, params=model_params)

train_params = NNTrainParams(
    n_epochs=5,
    train_loader=loader,
    optim=NNOptimParams(name=Optims.ADAM, max_lr=1e-3,
                        momentum=(0.9, 0.999), weight_decay=1e-4),
    scheduler=NNSchedulerParams(min_lr=1e-7, factor=0.5, patience=3,
                                cooldown=1, threshold=1e-3),
)
run = model.train(params=train_params)
```

## Reference

| Symbol | Kind | Notes |
|--------|------|-------|
| `FeedFwdNN` | `nn.Module` | MLP; selected via `Nets.FEED_FWD` |
| `GraphNNBase` | abstract `nn.Module` | Shared GNN forward loop + `unpack_batch` + `seed_count` |
| `GraphConvNN` | `nn.Module` | GCN; `Nets.GRAPH_CONV` |
| `GraphSageNN` | `nn.Module` | GraphSAGE; `Nets.GRAPH_SAGE` |
| `GraphAttNN` | `nn.Module` | GAT; `Nets.GRAPH_ATT`; requires `n_heads` |
| `TransformerNN` | `nn.Module` | Decoder-only LM; `Nets.TRANSFORMER`; `lm` extra |
| `ViTNN` | `nn.Module` | Vision Transformer encoder; I-JEPA backbone |
| `ViTBlock` | `nn.Module` | Composable ViT attention+FFN block |
| `MoELinear` | `nn.Module` | Sparse MoE drop-in for `nn.Linear` |

## See it in practice

Worked end-to-end in [ml-lab](https://github.com/thekaveh/ml-lab):

- [moe-fmnist-mixture-of-experts-pytorch](https://github.com/thekaveh/ml-lab/blob/main/moe-fmnist-mixture-of-experts-pytorch/notebook.ipynb) — builds a `FeedFwdNN` subclass with `MoELinear` for Fashion-MNIST classification via `NNModel`.
- Several other ml-lab notebooks ([knowledge_distillation](https://github.com/thekaveh/ml-lab/blob/main/knowledge_distillation-mnist-ffnn-pytorch/notebook.ipynb), [quantization](https://github.com/thekaveh/ml-lab/blob/main/quantization-mnist-ffnn-pytorch/notebook.ipynb), [pruning](https://github.com/thekaveh/ml-lab/blob/main/pruning-mnist-ffnn-pytorch/notebook.ipynb), [model_surgery](https://github.com/thekaveh/ml-lab/blob/main/model_surgery-mnist-ffnn-pytorch/notebook.ipynb)) also build `FeedFwdNN` via `NNModel`.

## See also

- [[Core-Concepts-and-Architecture]] · [[Training-Loop-and-Callbacks]] · [[Training-Paradigms]] · [[I-JEPA]]
- [API reference](https://thekaveh.github.io/NNx/api/) · [source: nn/net/](https://github.com/thekaveh/NNx/blob/main/src/nnx/nn/net/)
