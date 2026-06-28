<!-- source: README.md §1.2 Datasets, src/nnx/nn/dataset/ -->

# Datasets

NNx provides four concrete dataset wrappers and one abstract base, all producing the same `train_loader / val_loader / test_loader` shape so they plug directly into `NNTrainParams`. Every dataset exposes a `seed=` parameter for deterministic splits via `torch.utils.data.random_split(generator=...)`, and the graph dataset additionally passes `worker_init_fn=dataloader_worker_init_fn` to seed each DataLoader worker process independently.

---

## NNDatasetBase

Abstract base class for all NNx datasets. Concrete subclasses must set the following attributes in `__post_init__`:

| Attribute | Type | Description |
|-----------|------|-------------|
| `name` | `str` | Human-readable dataset name |
| `input_dim` | `int` | Feature dimension (for `NNParams.input_dim`) |
| `output_dim` | `int` | Number of classes (for `NNParams.output_dim`) |
| `train_loader` | DataLoader | Training batches |
| `val_loader` | Optional[DataLoader] | Validation batches; `None` for empty splits |
| `test_loader` | Optional[DataLoader] | Test batches; `None` for empty splits |

`state()` returns a snapshot dict suitable for logging.

---

## NNDataset

`NNDataset` wraps any `torchvision.datasets.VisionDataset` subclass (MNIST, CIFAR-10, FashionMNIST, etc.). It carves a validation slice from the `train=True` split so the `test=True` set stays held-out for final evaluation.

```python
from torchvision import transforms
from torchvision.datasets import FashionMNIST

from nnx import NNDataset

ds = NNDataset(
    ds_class=FashionMNIST,
    root_dir="./data",
    download=True,
    transform=transforms.ToTensor(),
    batch_sizes=(64, 64, 64),
    val_proportion=0.1,
    seed=42,                   # deterministic train/val split
)

# Plug directly into NNTrainParams:
from nnx import NNTrainParams
train_params = NNTrainParams(
    n_epochs=10,
    train_loader=ds.train_loader,
    val_loader=ds.val_loader,
    seed=42,
    ...
)
```

**Key fields:**

| Field | Default | Description |
|-------|---------|-------------|
| `ds_class` | required | Any `VisionDataset` subclass |
| `root_dir` | `"./data"` | Download/cache directory |
| `download` | `True` | Auto-download if not cached |
| `transform` | `None` | torchvision transform pipeline (must produce tensors) |
| `batch_sizes` | `(None, None, None)` | Train/val/test batch sizes; `None` = full split as one batch |
| `val_proportion` | `0.1` | Fraction of `train=True` split reserved for validation |
| `seed` | `None` | Integer seed for reproducible `random_split`; `None` uses the global torch RNG |

The `seed=None` default falls back to `torch.default_generator` (not a freshly constructed `Generator()`, which would always carry the same fixed default seed). A missing `transform` that yields PIL Images raises a clear `ValueError` — pass `transform=transforms.ToTensor()`.

---

## NNGraphDataset

`NNGraphDataset` wraps a single-graph PyG `Dataset` using `NeighborLoader` for scalable node-classification training. All three loaders (train/val/test) use the graph's `train_mask` / `val_mask` / `test_mask` as seed-node sets.

```python
from torch_geometric.datasets import Planetoid

from nnx import NNGraphDataset

ds = NNGraphDataset(
    ds_class=Planetoid,
    root_dir="./data",
    n_neighbors=[15, 10],   # neighborhood sizes per hop
    batch_sizes=(256, 1024, 1024),
    n_workers=4,
    seed=42,
)
```

**Key fields:**

| Field | Default | Description |
|-------|---------|-------------|
| `ds_class` | required | PyG `Dataset` subclass exposing one graph with split masks |
| `n_neighbors` | required | Per-hop neighbor counts for `NeighborLoader` |
| `n_workers` | `4` | DataLoader worker count |
| `batch_sizes` | `(None, None, None)` | Train/val/test seed-node batch sizes; `None` = full split |
| `seed` | `None` | Seeds the `NeighborLoader` `generator=` AND per-worker seeds via `worker_init_fn` |

**Reproducibility contract:** because `n_workers > 0` spawns worker processes, `NNGraphDataset` passes both `generator=gen` (seeding the loader's shuffle sampler) and `worker_init_fn=dataloader_worker_init_fn` (seeding each worker's numpy/python RNG) to every `NeighborLoader`. A shuffled loader with workers but no `worker_init_fn` would draw non-deterministic neighbor samples even with a fixed `generator=`.

**Label leakage prevention:** the shared `GraphNNBase.seed_count(batch)` method returns the number of seed nodes at the head of each `NeighborLoader` subgraph. The training loss is computed only on those seed nodes — neighbor nodes (which may belong to val/test splits) are excluded.

---

## NNTabularDataset

`NNTabularDataset` adapts a pandas DataFrame into train/val/test `DataLoaders`. Target labels must be contiguous integers `0..K-1` (use `pd.factorize` if not).

```python
import pandas as pd
from nnx import NNTabularDataset

df = pd.read_csv("data.csv")
ds = NNTabularDataset(
    df=df,
    feature_cols=["age", "income", "score"],
    target_col="label",
    batch_sizes=(64, 64, 64),
    val_proportion=0.15,
    test_proportion=0.15,
    seed=42,
)

print(f"input_dim={ds.input_dim}, output_dim={ds.output_dim}")
```

**Key fields:**

| Field | Default | Description |
|-------|---------|-------------|
| `df` | required | Source pandas DataFrame |
| `feature_cols` | required | List of feature column names |
| `target_col` | required | Integer label column name (must not overlap with `feature_cols`) |
| `batch_sizes` | `(None, None, None)` | Per-split batch sizes |
| `val_proportion` | `0.15` | Fraction reserved for validation |
| `test_proportion` | `0.15` | Fraction reserved for test |
| `seed` | `None` | Seeded `random_split`; `None` uses global torch RNG |
| `feature_dtype` | `torch.float32` | Feature tensor dtype |

`__post_init__` validates: missing/overlapping columns, NaN values, and non-contiguous label integers — all raise clear errors before any tensor is created.

---

## NNPreferenceDataset

`NNPreferenceDataset` encodes parallel lists of `(prompt, chosen, rejected)` string triples through a tokenizer for DPO training. Each batch yields `(prompt_ids, chosen_ids, rejected_ids)` as `(B, T_*) LongTensor` — the exact shape `dpo_train_step_factory` expects.

```python
from nnx import NNPreferenceDataset

ds = NNPreferenceDataset(
    prompts=["What is 2+2?", "Who wrote Hamlet?"],
    chosen=["4", "Shakespeare"],
    rejected=["5", "Dickens"],
    tokenizer=tokenizer,       # NNTokenizerParams instance
    max_prompt_len=64,
    max_response_len=64,
    batch_sizes=(16, 16, 16),
    val_proportion=0.1,
    test_proportion=0.1,
    seed=42,
)
```

Requires the `lm` extra for the tokenizer: `pip install "thekaveh-nnx[lm]"`. See [[DPO]] for the full walkthrough.

---

## Reproducibility contract: seed=, generator=, worker_init_fn

All four concrete datasets follow the same reproducibility contract:

1. **`seed=N`** → `random_split(..., generator=torch.Generator().manual_seed(N))` — the same seed + same proportions always produce the same train/val/test split.
2. **`seed=None`** → `generator=torch.default_generator` — respects any prior `torch.manual_seed()` call, stays deaf to a freshly constructed `Generator()` with its fixed default seed.
3. **`NNGraphDataset` with `n_workers > 0`** → additionally passes `worker_init_fn=dataloader_worker_init_fn` to each `NeighborLoader` so spawned worker processes get deterministic numpy/python seeds derived from their `worker_id` + the parent torch seed.

The `worker_init_fn` and `generator` pattern is the standard PyTorch reproducibility recipe. NNDataset and NNTabularDataset use `num_workers=0` (default DataLoader), so the worker init fn is not needed there — the trainer's `set_seed(seed)` call (via `NNTrainParams.seed`) governs their shuffle order.

```python
from nnx import set_seed, dataloader_worker_init_fn
from torch.utils.data import DataLoader

set_seed(42)
loader = DataLoader(
    dataset,
    batch_size=32,
    shuffle=True,
    worker_init_fn=dataloader_worker_init_fn,
    num_workers=4,
    generator=torch.Generator().manual_seed(42),
)
```

---

## Reference

| Symbol | Kind | Description |
|--------|------|-------------|
| `NNDatasetBase` | abstract frozen dataclass | Base class; defines `train_loader`, `val_loader`, `test_loader`, `input_dim`, `output_dim`, `state()` |
| `NNDataset` | frozen dataclass | `VisionDataset` wrapper with train/val/test split |
| `NNGraphDataset` | frozen dataclass | PyG single-graph wrapper using `NeighborLoader` |
| `NNTabularDataset` | frozen dataclass | pandas DataFrame → classification loaders |
| `NNPreferenceDataset` | frozen dataclass | `(prompt, chosen, rejected)` triples for DPO |
| `generator` | kwarg convention | `torch.Generator` used in `random_split` and `NeighborLoader` for seeded splits |
| `worker_init_fn` | kwarg convention | `dataloader_worker_init_fn` passed to `NeighborLoader` for per-worker seeding |

## See it in practice

Worked end-to-end in [ml-lab](https://github.com/thekaveh/ml-lab):

- [quantization-mnist-ffnn-pytorch](https://github.com/thekaveh/ml-lab/blob/main/quantization-mnist-ffnn-pytorch/notebook.ipynb) — uses `NNDataset` wrapping MNIST for PTQ and QAT comparison.
- [moe-fmnist-mixture-of-experts-pytorch](https://github.com/thekaveh/ml-lab/blob/main/moe-fmnist-mixture-of-experts-pytorch/notebook.ipynb) — uses `NNDataset` wrapping Fashion-MNIST for sparse MoE classification.

## See also

- [[Reproducibility-and-Diagnostics]] · [[Training-Loop-and-Callbacks]] · [[DPO]]
- [API reference](https://thekaveh.github.io/NNx/api/) · [source: nn/dataset/](https://github.com/thekaveh/NNx/blob/main/src/nnx/nn/dataset/)
