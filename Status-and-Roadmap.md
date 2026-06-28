<!-- source: README.md §6 -->

# Status and Roadmap

## Current status

**Alpha.** The API is stable for the existing `thekaveh/ml` notebook consumer. Pre-1.0 means NNx will fix obvious bugs without renaming public APIs unless they're broken in ways notebooks can't work around.

### Stability promise

- Public APIs (class names, method signatures, kwarg names) are not renamed or removed without a deprecation shim and a `__getattr__` alias for at least one minor version.
- The on-disk `runs/<id>/` format is not changed without a versioned reader.
- New fields on params dataclasses omit themselves from `.state()` when set to their defaults, so existing `run.id` hashes are preserved across version upgrades.
- Pre-1.0 versioning: `feat:` commits trigger minor bumps (`0.X.0`); `fix:` and most other types trigger patch bumps (`0.X.Y`).

## What is stable today

NNx's core surface is stable and tested across Python 3.10 / 3.11 / 3.12:

- **Supervised training loop** — `NNModel.train()` with `train_step_fn`, callbacks, params hashing, warm-resume.
- **Content-addressed persistence** — `NNRun`, `NNCheckpoint`, all six checkpoint tags (FIRST / Q1 / Q2 / Q3 / LAST / BEST).
- **PEFT** — LoRA, DoRA, IA3, Prefix-Tuning, Prompt-Tuning, Adapters.
- **Language modeling** — `TransformerNN`, `GenerativeNNModel.generate()` with KV-cache, `LogitsChain`.
- **Embeddings** — `train_contrastive`, `export_to_faiss`.
- **Diffusion** — `DiffusionMLP`, `diffusion_train_step_factory`, linear/cosine schedules.
- **GNN** — GCN / GraphSAGE / GAT via PyG with `NNModel` loop + `NNGraphDataset`.
- **Quantization** — PTQ (int8) and QAT (8da4w via torchao).
- **Model surgery** — Net2Net widen/deepen, `low_rank_factorize`, `drop_layer`, `expand_embedding`.
- **Pruning** — magnitude pruning with `bake=True`.
- **Multi-optimizer Trainer** — `nnx.trainer.Trainer` for GAN / actor-critic setups.
- **Interop** — GGUF export, Ollama publish, ONNX export, HuggingFace Hub publish/load.
- **Diagnostics** — `nnx.lr_finder`, `nnx.viz.gradient_flow`, `NNRun._repr_html_`.

## Known gaps and planned follow-ups

These are explicitly deferred; they are not in scope until announced:

| Gap | Notes |
|---|---|
| **Multi-optimizer warm-resume** | `nnx.trainer.Trainer` does not yet ship `.opt.<name>.pt` per-optimizer sidecars. Warm-resume restarts from scratch. Planned follow-up. |
| **Distributed training (DDP / FSDP / DeepSpeed)** | Not in scope for pre-1.0. Use Lightning or Accelerate if you need this today. |
| **`torch.compile` integration** | Deferred. Dynamo-dispatch is already guarded in the test suite (skip guard in `conftest.py`). |
| **QLoRA (4-bit base + LoRA)** | Not shipped. HF PEFT is the alternative. |
| **`merge_lora` (bake adapter into base weights)** | Planned. |
| **Beam search / constrained generation** | Not shipped. HF `generate` covers this. |
| **More GNN architectures (HGT / GraphTransformer / RGCN)** | Planned. |
| **SWA / EMA / SAM** | Planned. |
| **Lightning-CLI equivalent** | Not in scope for pre-1.0. |

## Changelog and releases

NNx uses [release-please](https://github.com/googleapis/release-please-action) for automated versioning. See [[Releases-and-Changelog]] for the full release flow and a link to the changelog.

## See also

- [[Capabilities-at-a-Glance]] — one-line summary of every subsystem
- [[Comparison]] — honest scope comparison vs Lightning / HF / fastai / Composer
- [[Releases-and-Changelog]] — version history and release-please flow
- [README.md §6](https://github.com/thekaveh/NNx/blob/main/README.md#6-project)
