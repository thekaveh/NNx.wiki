<!-- source: README.md §2, pyproject.toml [project.optional-dependencies] -->

# Installation

NNx is published to PyPI as `thekaveh-nnx`. The import path is always `import nnx` — the distribution name and the import name differ because `nnx` is already taken on PyPI by an unrelated package.

**Requirements:** Python 3.10, 3.11, or 3.12. Tested on all three.

## Runtime install

```bash
pip install thekaveh-nnx
```

This gives you the full core: `NNModel`, all params dataclasses (`NNParams`, `NNModelParams`, `NNTrainParams`, `NNOptimParams`, `NNSchedulerParams`), all built-in callbacks (`EarlyStopping`, `LRMonitor`, `ModelCheckpoint`), all enums (`Nets`, `Losses`, `Optims`, `Schedulers`, `Activations`, `Devices`, `Checkpoints`), `NNRun` + `NNCheckpoint` persistence, `VisUtils` for run-output visualization, and reproducibility helpers (`set_seed`, `dataloader_worker_init_fn`). The GNN backends (`GraphConvNN`, `GraphSageNN`, `GraphAttNN`) are also included — `torch_geometric` is a core dependency.

All examples in [examples/](https://github.com/thekaveh/NNx/blob/main/examples/) are designed to run on CPU with this install only.

## Optional extras

Each extra is a named group that installs additional dependencies for a specific subpackage or feature. Install only what you need.

```bash
pip install "thekaveh-nnx[tensorboard]"
```
Unlocks `TensorBoardCallback` — logs train/val loss and metrics to TensorBoard at every epoch. Pass it to `model.train(callbacks=[TensorBoardCallback(log_dir="tb_logs")])`.

```bash
pip install "thekaveh-nnx[wandb]"
```
Unlocks `WandbCallback` — streams the same metrics to a Weights & Biases run. Requires a `wandb login` before first use.

```bash
pip install "thekaveh-nnx[onnx]"
```
Unlocks `NNModel.to_onnx(path, example_input)` — exports the underlying network via the legacy TorchScript ONNX path. Use this when downstream tools (ONNX Runtime, Netron, Triton) need the `.onnx` artifact.

```bash
pip install "thekaveh-nnx[onnx-dynamo]"
```
Unlocks `NNModel.to_onnx(path, example_input, dynamo=True)` — exports via PyTorch's newer `torch.export`-based exporter. Supports models larger than 2 GB (external data), is generally faster, and is the default in torch >= 2.9. Also pulls in the `onnx` extra.

```bash
pip install "thekaveh-nnx[quantize]"
```
Unlocks `nnx.quantize.quantize_int8(model)` (one-call PTQ INT8 weight-only, no calibration data) and `nnx.quantize.qat_train_step_factory` + `QATLifecycleCallback` for QAT 8da4w (fake-quant during training, real-quant on convert). Both are built on `torchao`.

```bash
pip install "thekaveh-nnx[hub]"
```
Unlocks safetensors checkpoints (`NNCheckpoint.to_file(format="safetensors")`) and HuggingFace Hub integration on `NNModel`: `save_pretrained` / `push_to_hub` / `from_pretrained` via `PyTorchModelHubMixin`.

```bash
pip install "thekaveh-nnx[embeddings]"
```
Unlocks `nnx.embeddings`: `ContrastiveTextDataset`, `train_contrastive`, `embed_texts`, `text_contrastive_train_step_factory`, `export_to_faiss`, `export_to_safetensors`. Trains a domain-specific text embedder from `(anchor, positive)` pairs and exports to a FAISS index any RAG stack can consume.

```bash
pip install "thekaveh-nnx[lm]"
```
Unlocks the decoder-only LM path: `TransformerNN` + `NNTransformerParams` + `NNTokenizerParams` (HF Rust BPE wrapper) + `GenerativeNNModel.generate()` with KV-cache acceleration and greedy / top-k / top-p / repetition-penalty sampling. See [[Language-Modeling]] for the end-to-end walkthrough.

```bash
pip install "thekaveh-nnx[gguf-write]"
```
Unlocks `nnx.interop.write_gguf(model, tokenizer, path)` — writes a llama.cpp-compatible `.gguf` file (fused QKV split, SwiGLU remapping, RoPE/RMSNorm metadata) and `nnx.interop.export_ollama_modelfile` — bundles the GGUF with a Modelfile so `ollama create -f Modelfile` registers the model locally. See [[GGUF-and-Ollama]].

```bash
pip install "thekaveh-nnx[viz]"
```
Unlocks `nnx.viz`: six model-internals visualization primitives — `summary` (Keras-style parameter table via `torchinfo`), `weight_histogram` (per-layer Plotly histogram grid), `activation_map` (forward-hook activation heatmaps), `attribute` (Captum-backed input attribution across six methods), `gradient_flow` (per-layer L2 gradient-norm bar chart), and `netron_export` (write the network to `.onnx` for Netron). See [[Visualization]].

```bash
pip install "thekaveh-nnx[viz-interactive]"
```
Adds the Netron browser viewer so `nnx.viz.netron_export(model, path, x, launch=True)` opens an in-browser interactive graph viewer. The `viz` extra (above) must also be installed, or use `"thekaveh-nnx[viz,viz-interactive]"`.

```bash
pip install "thekaveh-nnx[docs]"
```
Installs the MkDocs toolchain (`mkdocs-material`, `mkdocstrings`) used to build the [API reference](https://thekaveh.github.io/NNx/). Only needed if you're building the documentation locally; not required for using NNx.

### Installing multiple extras

Combine extras with a comma-separated list:

```bash
pip install "thekaveh-nnx[tensorboard,wandb,viz]"
```

## Verifying your install

```python
import nnx
print(nnx.__version__)   # e.g. "0.2.0"
```

For a full smoke test — trains a tiny classifier on random data in under five seconds — see [[Quickstart]].

## Editable / contributor install

For editable installs from a git checkout (including the test and lint toolchain), see [CONTRIBUTING.md §1](https://github.com/thekaveh/NNx/blob/main/CONTRIBUTING.md#1-getting-set-up). The `-e .` pattern and the `[dev]` extra are for contributors only; they are never needed when using NNx as a library.

## See also

- [[Quickstart]] · [[Core-Concepts-and-Architecture]] · [API reference](https://thekaveh.github.io/NNx/api/) · [PyPI](https://pypi.org/project/thekaveh-nnx/) · [source](https://github.com/thekaveh/NNx/blob/main/pyproject.toml)
