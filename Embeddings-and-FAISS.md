<!-- source: docs/embeddings.md, src/nnx/embeddings/ -->

# Embeddings and FAISS

`nnx.embeddings` is NNx's RAG-adjacent surface: train a domain-specific text embedder via SimCLR / NT-Xent contrastive learning, then export the trained model to a FAISS index file for downstream retrieval. NNx's responsibility ends at the FAISS index on disk — chunking, reranking, prompt orchestration, and vector-DB clients are inference-time concerns that live in your retriever framework.

## Install

```bash
pip install "thekaveh-nnx[embeddings]"
```

Pulls in `faiss-cpu` and `sentence-transformers`. Both are optional at import time: `import nnx.embeddings` works without them; the `ImportError` is deferred to the call site that needs each one.

## When to use this

Use `nnx.embeddings` when:

- You have domain-specific text and off-the-shelf SBERT / OpenAI embeddings underperform on in-domain retrieval (legal contracts, medical notes, code search, narrow product catalogs).
- You can produce `(anchor, positive)` pairs — query/document mining, in-batch positives, paraphrase generation, click logs.
- You want a portable FAISS index file that any RAG framework can load.

If your off-the-shelf embedding is already good enough, skip this — it's not worth the training overhead. If you don't have pairs, this module is not the right tool.

## Quickstart

```python
from sentence_transformers import SentenceTransformer
from nnx.embeddings import ContrastiveTextDataset, train_contrastive, export_to_faiss

# 1. Domain pairs — (anchor, positive). In-batch negatives are free via NT-Xent.
pairs = [
    ("how do I reset my password", "I forgot my password — how to reset"),
    ("invoice past due notice", "your bill is overdue"),
    # ... thousands more, mined from your domain
]

# 2. Start from a pretrained SBERT backbone
backbone = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

# 3. Contrastive fine-tune
train_contrastive(backbone, pairs, n_epochs=3, batch_size=32, lr=2e-5, temperature=0.05)

# 4. Embed corpus and write FAISS index
corpus = ["doc 1 text", "doc 2 text", ...]
export_to_faiss(backbone, corpus, "domain.faiss")
```

`domain.faiss` is now a standard FAISS index file. Load it in any retrieval framework:

```python
# Raw FAISS
import faiss
idx = faiss.read_index("domain.faiss")

# LlamaIndex
from llama_index.vector_stores.faiss import FaissVectorStore
vs = FaissVectorStore.from_persist_path("domain.faiss")

# LangChain — expects a folder with index.faiss + index.pkl (docstore)
# use raw FAISS + InMemoryDocstore wrapper for a bare index file
```

NNx's job ends here. Pick the retrieval framework that fits your stack.

## `ContrastiveTextDataset`

```python
ContrastiveTextDataset(pairs: list[tuple[str, str]])
```

Wraps `(anchor, positive)` string pairs as a `torch.utils.data.Dataset`. Each `__getitem__` returns a 2-tuple of strings. Raises `ValueError` on empty input or non-string entries — NT-Xent needs at least one pair to form a batch.

Pair with `pair_collate` when building a custom `DataLoader` instead of going through `train_contrastive`.

## `pair_collate`

```python
pair_collate(batch) -> tuple[list[str], list[str]]
```

`DataLoader` `collate_fn` for `ContrastiveTextDataset`. Splits a batch of `(anchor, positive)` 2-tuples into two parallel lists: `(anchors: list[str], positives: list[str])`. Used as the default `collate_fn` by `train_contrastive`; pass it explicitly when you wire your own `DataLoader`:

```python
from nnx.embeddings import ContrastiveTextDataset, pair_collate
from torch.utils.data import DataLoader

loader = DataLoader(
    ContrastiveTextDataset(pairs),
    batch_size=16,
    shuffle=True,
    collate_fn=pair_collate,
)
```

## `train_contrastive`

```python
train_contrastive(
    backbone,                          # SentenceTransformer or nn.Module(list[str]) -> Tensor[B, D]
    dataset,                           # ContrastiveTextDataset or list of (anchor, positive)
    *,
    n_epochs=3,
    batch_size=16,
    lr=2e-5,
    temperature=0.05,
    device=None,                       # None infers from backbone
    shuffle=True,
    grad_clip_norm=1.0,                # global L2 grad-clip; None to disable
    weight_decay=0.0,
    optimizer_cls=torch.optim.AdamW,
    verbose=False,
) -> backbone                          # in-place mutated + returned for chaining
```

Runs `n_epochs` of NT-Xent contrastive updates over the dataset and returns the (in-place-mutated) backbone. Parameters with `requires_grad=False` are excluded from the optimizer, so `nnx.freeze(backbone, ...)` composes cleanly.

`temperature=0.05` is tighter than SimCLR's image default (0.5) — text encoders operate in high-dimensional cosine space. `lr=2e-5` is the SBERT-canonical fine-tune learning rate.

For the full callback / checkpoint / `runs/<id>/` machinery, use `text_contrastive_train_step_factory` with `NNModel.train` instead.

## `embed_texts`

```python
embed_texts(
    backbone,
    texts: list[str],
    *,
    batch_size=64,
    device=None,
    normalize=True,
) -> torch.Tensor   # shape (N, D)
```

Inference helper. Runs under `torch.no_grad()` + `eval()` with non-destructive training-mode restore. The same call `export_to_faiss` uses internally — useful for ad-hoc similarity probes or building a custom non-FAISS retrieval index.

## `text_contrastive_train_step_factory`

```python
text_contrastive_train_step_factory(*, temperature=0.5) -> TrainStepFn
```

Lower-level alternative to `train_contrastive`. Returns a `TrainStepFn` suitable for `NNModel.train(train_step_fn=...)`. The training loader must yield `(anchors: list[str], positives: list[str])` batches — pair `ContrastiveTextDataset` with `pair_collate` when building the `DataLoader`.

Use this when you want NNx's standard run-tracking, callbacks, `runs/<id>/` persistence, and checkpoint management (`NNRun`, `NNCheckpoint`) wrapped around the contrastive step.

```python
from nnx.embeddings import ContrastiveTextDataset, pair_collate, text_contrastive_train_step_factory
from torch.utils.data import DataLoader

loader = DataLoader(
    ContrastiveTextDataset(pairs),
    batch_size=32,
    shuffle=True,
    collate_fn=pair_collate,
)
step_fn = text_contrastive_train_step_factory(temperature=0.05)

model.train(
    params=train_params,
    train_step_fn=step_fn,
)
```

## `export_to_faiss`

```python
export_to_faiss(
    backbone,
    corpus: list[str],
    out_path,
    *,
    batch_size=64,
    index_type="IndexFlatIP",   # or "IndexFlatL2" / "IndexHNSWFlat"
    normalize=None,             # None -> auto: True for IP, False for L2/HNSW
    device=None,
) -> str                        # the path written
```

Embeds `corpus` and writes a FAISS index file to `out_path`. The corpus order becomes the index's id space — search results return positions into `corpus`.

Default `IndexFlatIP` + auto-normalize gives cosine similarity. FAISS does not have a native cosine index; the standard pattern is to normalize embeddings to unit norm and use inner product (which equals cosine on the unit sphere).

For approximate nearest-neighbor search at scale, use `index_type="IndexHNSWFlat"` (FAISS's standard `M=32` recall/memory tradeoff). For finer-grained control (custom `efConstruction`, `M`), build the index manually with `faiss.IndexHNSWFlat` and call `export_to_faiss` with a pre-built index object.

## `export_to_safetensors`

```python
export_to_safetensors(backbone, out_path) -> str
```

Persists the backbone's `state_dict()` to `out_path` in safetensors format when the `safetensors` package is importable (a transitive dep of `sentence-transformers>=3`); falls back to plain `torch.save` otherwise. Useful for HuggingFace Hub upload or sentence-transformers model reload.

## How it composes with the rest of NNx

`nnx.embeddings` builds entirely on the existing public surface:

- **NT-Xent loss** — uses `nnx.nt_xent_loss` (the SimCLR objective) for in-batch contrastive learning.
- **`finalize_step`** — `text_contrastive_train_step_factory` routes through `nnx._step_helpers.finalize_step` for NaN-guard, grad-clip, and the standard paradigm-factory contract.
- **Freezing / LoRA** — both compose cleanly. `nnx.freeze(backbone, "encoder.layer.0.*")` excludes those parameters from the optimizer; `nnx.apply_lora_to(backbone, "*.dense")` adds trainable LoRA residuals on the still-trainable subset. `train_contrastive` collects only `requires_grad=True` parameters, so both layered compositions work.

## Scope boundary

NNx ends at the FAISS index on disk. Everything downstream is your retriever framework's responsibility:

- **Not a chunker** — document chunking is a preprocessing concern; every major retrieval framework ships its own.
- **Not a reranker** — cross-encoder rerankers are a separate training problem (pointwise/pairwise loss).
- **Not a vector-database client** — for Pinecone, Weaviate, Milvus, or pgvector, embed via `embed_texts` and insert the vectors yourself.
- **Not a prompt orchestrator, query expander, or evaluation harness.**

That deliberate scope-cut is the point. NNx ships the training-time piece (a domain embedder you fully control) and stays out of the inference-orchestration arms race.

## Reference

| Symbol | Kind | Description |
|---|---|---|
| `ContrastiveTextDataset` | `Dataset` subclass | Wraps `(anchor, positive)` pairs; `__getitem__` returns 2-tuple of strings; raises `ValueError` on empty/non-string input |
| `pair_collate` | Function | `DataLoader` collate_fn; splits `(anchor, positive)` tuples into `(anchors, positives)` parallel lists |
| `train_contrastive` | Function | High-level NT-Xent training loop; mutates backbone in place; returns backbone; `n_epochs`, `batch_size`, `lr`, `temperature`, `grad_clip_norm`, `optimizer_cls` |
| `embed_texts` | Function | Inference helper; `no_grad` + `eval`; `normalize=True` by default; returns `(N, D)` tensor |
| `text_contrastive_train_step_factory` | Function | Returns `TrainStepFn` for `NNModel.train`; loader must yield `(anchors, positives)`; `temperature=0.5` |
| `export_to_faiss` | Function | Embeds corpus; writes FAISS index file; default `IndexFlatIP` + cosine-normalize; returns path written |
| `export_to_safetensors` | Function | Writes backbone `state_dict` in safetensors format; falls back to `torch.save`; returns path written |

## See also

- [[Training-Paradigms]] · [[Fine-Tuning]] · [[PEFT]] · [[Persistence-Runs-and-Checkpoints]] · [API reference](https://thekaveh.github.io/NNx/api/) · [source](https://github.com/thekaveh/NNx/blob/main/src/nnx/embeddings/)
