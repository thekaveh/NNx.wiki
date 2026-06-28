<!-- source: README.md §1.2 -->

# Capabilities at a Glance

A scannable overview of every major NNx subsystem: what it does, the key symbols it exposes, which PyPI extra (if any) is required, and which wiki page to read next.

---

## Matrix

| Capability | Key symbols | Extra (`pip install "thekaveh-nnx[…]"`) | Wiki page |
|---|---|---|---|
| **Generic training loop** | `NNModel`, `NNTrainParams`, `Callback`, `EarlyStopping`, `LRMonitor`, `ModelCheckpoint` | — | [[Training-Loop-and-Callbacks]] |
| Content-addressed persistence | `NNRun`, `NNCheckpoint`, `NNRun.save`, `NNCheckpoint.to_file` | — | [[Persistence-Runs-and-Checkpoints]] |
| `train_step_fn` hook | `NNTrainParams` (pass `train_step_fn=`) | — | [[Training-Paradigms]] |
| Fine-tuning (transfer learning) | `nnx.finetune.freeze`, `unfreeze`, `load_pretrained`, `NNParamGroupSpec`, `build_param_groups` | — | [[Fine-Tuning]] |
| Multi-optimizer Trainer | `nnx.trainer.Trainer`, `NNTrainerParams` | — | [[Multi-Optimizer-Trainer]] |
| Training paradigms (KD / SimCLR / MoE / Born-Again) | `kd_train_step_factory`, `simclr_train_step_factory`, `moe_train_step_factory`, `born_again_train`, … | — | [[Training-Paradigms]] |
| I-JEPA self-supervised | `jepa_train_step_factory`, `JEPAPredictor`, `build_target_encoder`, `update_ema`, `ViTNN` | — | [[I-JEPA]] |
| DPO preference fine-tuning | `dpo_train_step_factory` | — | [[DPO]] |
| Diffusion (DDPM) | `DiffusionMLP`, `diffusion_train_step_factory`, `NoiseSchedulers`, `sample` | — | [[Diffusion]] |
| **PEFT** (LoRA · DoRA · IA3 · Prefix · Prompt · Adapters) | `LoRALinear`, `apply_lora_to`, `DoRALinear`, `apply_dora_to`, `IA3Linear`, `apply_ia3_to`, `PrefixTuner`, `PromptTuner`, `save_lora_weights`, `load_lora_weights` | — | [[PEFT]] |
| **Quantization** (PTQ INT8 + QAT 8da4w) | `nnx.quantize.quantize_int8`, `qat_train_step_factory`, `QATLifecycleCallback` | `quantize` | [[Quantization]] |
| Pruning (unstructured + 2:4 semi-structured) | `nnx.prune.magnitude_prune`, `nnx.prune.semi_structured_24` | — | [[Pruning]] |
| **Model surgery** (Net2Net · SVD · drop · embed) | `nnx.surgery.widen`, `deepen`, `drop_layer`, `low_rank_factorize`, `expand_embedding` | — | [[Model-Surgery]] |
| **Embeddings** + FAISS export | `ContrastiveTextDataset`, `train_contrastive`, `embed_texts`, `text_contrastive_train_step_factory`, `export_to_faiss`, `export_to_safetensors` | `embeddings` | [[Embeddings-and-FAISS]] |
| Networks (FeedFwd · Graph · Transformer · ViT) | `FeedFwdNN`, `GraphConvNN`, `GraphSageNN`, `GraphAttNN`, `TransformerNN`, `ViTNN` | — (PyG needed for graph nets) | [[Networks]] |
| **Language modeling** (decoder-only LM + KV-cache) | `TransformerNN`, `NNTransformerParams`, `NNTokenizerParams`, `train_bpe`, `GenerativeNNModel.generate`, `LogitsProcessor` | `lm` | [[Language-Modeling]] |
| Text generation (sampling strategies) | `GenerativeNNModel.generate`, `LogitsChain`, `TopKProcessor`, `TopPProcessor`, `RepetitionPenaltyProcessor` | `lm` | [[Text-Generation]] |
| GGUF + Ollama export | `nnx.interop.write_gguf`, `export_ollama_modelfile` | `gguf-write` | [[GGUF-and-Ollama]] |
| HuggingFace Hub | `NNModel.save_pretrained`, `push_to_hub`, `from_pretrained` | `hub` | [[HuggingFace-Hub]] |
| Datasets | `NNDataset`, `NNGraphDataset`, `NNTabularDataset` | — (PyG for graph) | [[Datasets]] |
| Reproducibility + LR finder | `nnx.set_seed`, `nnx.dataloader_worker_init_fn`, `nnx.lr_finder` | — | [[Reproducibility-and-Diagnostics]] |
| Visualization (run output) | `VisUtils`, `confusion_matrix`, `classification_report`, `multi_line_plot`, `scatter_plot` | — | [[Visualization]] |
| Model-internals viz | `nnx.viz.summary`, `weight_histogram`, `activation_map`, `attribute`, `gradient_flow`, `netron_export` | `viz` | [[Visualization]] |
| Fluent params builders | `NNOptimParams.builder()`, `NNSchedulerParams.builder()`, `NNTransformerParams.builder()`, `NNTrainerParams.builder()`, `LogitsChain.builder()` | — | [[Fluent-Builders]] |
| Enums-as-factories | `Nets`, `Losses`, `Optims`, `Schedulers`, `Activations`, `Devices`, `Checkpoints`, `NoiseSchedulers` | — | [[Core-Concepts-and-Architecture]] |
| Callbacks | `Callback`, `EarlyStopping`, `LRMonitor`, `ModelCheckpoint`, `TensorBoardCallback`, `WandbCallback` | `tensorboard` / `wandb` | [[Training-Loop-and-Callbacks]] |
| ONNX export | `NNModel.to_onnx(path, example_input)` | `onnx` / `onnx-dynamo` | [[Networks]] |
| Params (frozen dataclasses) | `NNParams`, `NNModelParams`, `NNTrainParams`, `NNOptimParams`, `NNSchedulerParams`, `NNTrainerParams`, `NNTransformerParams`, `NNTokenizerParams` | — | [[Params-Reference-Core]], [[Params-Reference-Trainer]], [[Params-Reference-Transformer-and-Tokenizer]] |

---

## Extras summary

| Extra | What it enables |
|---|---|
| `quantize` | `nnx.quantize.quantize_int8` (torchao PTQ INT8) + QAT 8da4w |
| `embeddings` | `nnx.embeddings.*` — FAISS export + sentence-transformers |
| `lm` | `NNTransformerParams`, `NNTokenizerParams`, `train_bpe`, `GenerativeNNModel.generate`, HF Rust tokenizers |
| `gguf-write` | `nnx.interop.write_gguf` + `export_ollama_modelfile` |
| `hub` | HuggingFace Hub mixin + safetensors checkpoint format |
| `viz` | `nnx.viz.*` — torchinfo + captum + Plotly |
| `viz-interactive` | Adds Netron browser viewer for `nnx.viz.netron_export(launch=True)` |
| `tensorboard` | `TensorBoardCallback` |
| `wandb` | `WandbCallback` |
| `onnx` | `NNModel.to_onnx` validation tooling |
| `onnx-dynamo` | `NNModel.to_onnx(dynamo=True)` — torch.export-based exporter |
| `docs` | `mkdocs build` (mkdocs-material + mkdocstrings) |

---

## Usage

```python
pip install thekaveh-nnx                          # core (no extras)
pip install "thekaveh-nnx[lm]"                   # + language modeling
pip install "thekaveh-nnx[embeddings,quantize]"  # multiple extras at once
```

---

## See also

- [[Core-Concepts-and-Architecture]] · [[Installation]] · [API reference](https://thekaveh.github.io/NNx/api/) · [README §1.2](https://github.com/thekaveh/NNx/blob/main/README.md)
