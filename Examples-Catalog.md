<!-- source: examples/README.md, examples/ directory -->

# Examples Catalog

Runnable scripts demonstrating common NNx patterns. Every script is self-contained — no external data dependencies. CPU is sufficient for all 24 examples (some optionally use GPU via `Devices.get()`).

## Running examples

Install the core package and run any example directly:

```bash
pip install thekaveh-nnx
python examples/01_synthetic_classification.py
```

A handful of examples require optional extras — install only what you need:

```bash
pip install "thekaveh-nnx[onnx]"             # 04, 12 (Phase-5 export)
pip install "thekaveh-nnx[quantize]"         # 12, 15
pip install "thekaveh-nnx[onnx-dynamo]"      # 15 (Phase-5 dynamo export)
pip install "thekaveh-nnx[embeddings]"       # 13
pip install "thekaveh-nnx[lm]"               # 11, 17, 18, 22
pip install "thekaveh-nnx[gguf-write]"       # 17, 18
pip install "thekaveh-nnx[viz]"              # 21
```

## Catalog

Ordered from foundational to most specialized.

### Core training loop (01–04)

| # | Script | Subsystem | What it demonstrates |
|---|---|---|---|
| 01 | [`01_synthetic_classification.py`](https://github.com/thekaveh/NNx/blob/main/examples/01_synthetic_classification.py) | Training loop | Train a feed-forward classifier on random data; `EarlyStopping`, `LRMonitor`; load BEST checkpoint and predict. |
| 02 | [`02_resume_training.py`](https://github.com/thekaveh/NNx/blob/main/examples/02_resume_training.py) | Training loop | Warm-resume training from a prior run's LAST checkpoint with optimizer state preserved. |
| 03 | [`03_custom_metrics.py`](https://github.com/thekaveh/NNx/blob/main/examples/03_custom_metrics.py) | Training loop | Plug a custom `metric_fn(Y, Y_hat)` into `NNTrainParams.extra_metrics`; inspect `idp.train_edp.extra` and `idp.val_edp.extra`. |
| 04 | [`04_onnx_export.py`](https://github.com/thekaveh/NNx/blob/main/examples/04_onnx_export.py) | ONNX export | Export a trained model to ONNX, validate via `onnx.checker`. Requires `thekaveh-nnx[onnx]`. |

### `train_step_fn` hook (05)

| # | Script | Subsystem | What it demonstrates |
|---|---|---|---|
| 05 | [`05_custom_train_step_autoencoder.py`](https://github.com/thekaveh/NNx/blob/main/examples/05_custom_train_step_autoencoder.py) | Train step hook | Use `train_step_fn` to replace the supervised step with a reconstruction-loss step (tiny linear autoencoder). |

### Fine-tuning (06–07)

| # | Script | Subsystem | What it demonstrates |
|---|---|---|---|
| 06 | [`06_finetune_with_layer_freezing.py`](https://github.com/thekaveh/NNx/blob/main/examples/06_finetune_with_layer_freezing.py) | Fine-tuning | Transfer learning: pretrain on distribution A, export weights, load into a fresh model, `freeze("layers.0.*", "layers.1.*")`, fine-tune the head on distribution B. |
| 07 | [`07_lora_finetuning.py`](https://github.com/thekaveh/NNx/blob/main/examples/07_lora_finetuning.py) | PEFT / LoRA | Parameter-efficient fine-tuning via LoRA: `apply_lora_to(net, "layers.*", r=4, alpha=8)`, fine-tune on a new distribution, verify every base parameter is bit-exactly unchanged, save a LoRA-only checkpoint. |

### Alternative training paradigms (08–10, 14)

| # | Script | Subsystem | What it demonstrates |
|---|---|---|---|
| 08 | [`08_diffusion_2d_mixture.py`](https://github.com/thekaveh/NNx/blob/main/examples/08_diffusion_2d_mixture.py) | Diffusion | DDPM-style diffusion on a 2D mixture of 4 Gaussians: `NoiseSchedulers.LINEAR` + `DiffusionMLP` + `diffusion_train_step_factory` + reverse-diffusion `sample()`. |
| 09 | [`09_gan_with_trainer.py`](https://github.com/thekaveh/NNx/blob/main/examples/09_gan_with_trainer.py) | Multi-optimizer Trainer | Multi-optimizer training via `nnx.trainer.Trainer` — a tiny GAN on a 1D mixture of Gaussians, with disjoint optimizers for G and D scoped via `NNParamGroupSpec`. |
| 10 | [`10_knowledge_distillation.py`](https://github.com/thekaveh/NNx/blob/main/examples/10_knowledge_distillation.py) | Distillation | Hinton-style KD: pretrain a wider teacher, then distill into a much smaller student (~4% of the teacher's parameters) via `kd_train_step_factory`. Verifies teacher weights are frozen. |
| 14 | [`14_moe_classifier.py`](https://github.com/thekaveh/NNx/blob/main/examples/14_moe_classifier.py) | MoE | Sparse top-k Mixture-of-Experts classifier with `MoELinear(num_experts=4, top_k=2)` trained via `moe_train_step_factory` (supervised + Switch-style load-balancing aux loss). |

### Language modeling (11)

| # | Script | Subsystem | What it demonstrates |
|---|---|---|---|
| 11 | [`11_tinystories_lm.py`](https://github.com/thekaveh/NNx/blob/main/examples/11_tinystories_lm.py) | Language modeling | Decoder-only LM end-to-end: train a tiny BPE tokenizer, build a `TransformerNN`, train next-token prediction via a custom `train_step_fn`, then sample with `GenerativeNNModel.generate()` (KV-cache enabled by default). Requires `thekaveh-nnx[lm]`. |

### Quantization (12, 15)

| # | Script | Subsystem | What it demonstrates |
|---|---|---|---|
| 12 | [`12_quantize_int8.py`](https://github.com/thekaveh/NNx/blob/main/examples/12_quantize_int8.py) | Quantization (PTQ) | Post-training quantization: train a classifier, call `nnx.quantize.quantize_int8(model)` once, verify val accuracy is preserved and the quantized model still ONNX-exports. Requires `thekaveh-nnx[quantize,onnx]`. |
| 15 | [`15_qat_classifier.py`](https://github.com/thekaveh/NNx/blob/main/examples/15_qat_classifier.py) | Quantization (QAT) | Quantization-aware training (QAT 8da4w via torchao): combine `qat_train_step_factory` and `QATLifecycleCallback` to fake-quant during training, then real-quant on convert. Requires `thekaveh-nnx[quantize,onnx-dynamo]`. |

### Embeddings and FAISS (13)

| # | Script | Subsystem | What it demonstrates |
|---|---|---|---|
| 13 | [`13_train_domain_embedder.py`](https://github.com/thekaveh/NNx/blob/main/examples/13_train_domain_embedder.py) | Embeddings | Train a tiny text embedder from scratch on synthetic `(sentence, paraphrase)` pairs via NT-Xent contrastive loss, embed a corpus, export to a FAISS index, query for self-similarity. Requires `thekaveh-nnx[embeddings]`. |

### Self-supervised pretraining (16)

| # | Script | Subsystem | What it demonstrates |
|---|---|---|---|
| 16 | [`16_ijepa_cifar10.py`](https://github.com/thekaveh/NNx/blob/main/examples/16_ijepa_cifar10.py) | I-JEPA | I-JEPA on CIFAR-10: a small `ViTNN` context encoder predicts the latent of masked patches against an EMA target encoder. Demonstrates `jepa_train_step_factory` + `JEPAPredictor` + `build_target_encoder` + `random_block_mask`. |

### GGUF and Ollama export (17–18)

| # | Script | Subsystem | What it demonstrates |
|---|---|---|---|
| 17 | [`17_export_transformer_to_gguf.py`](https://github.com/thekaveh/NNx/blob/main/examples/17_export_transformer_to_gguf.py) | GGUF export | Build a tiny `TransformerNN` + BPE tokenizer, write a `.gguf` via `nnx.interop.write_gguf`, round-trip via `gguf.GGUFReader`. Includes the shell-out recipe for sub-F16 quantization. Requires `thekaveh-nnx[gguf-write,lm]`. |
| 18 | [`18_publish_to_ollama.py`](https://github.com/thekaveh/NNx/blob/main/examples/18_publish_to_ollama.py) | Ollama integration | Bundle `model.gguf` + a generated `Modelfile` so `ollama create -f Modelfile` registers the model locally. Requires `thekaveh-nnx[gguf-write,lm]`. |

### Pruning and surgery (19–20)

| # | Script | Subsystem | What it demonstrates |
|---|---|---|---|
| 19 | [`19_prune_mnist.py`](https://github.com/thekaveh/NNx/blob/main/examples/19_prune_mnist.py) | Pruning | Magnitude prune a small classifier at 50% sparsity (`bake=True` keeps state_dict keys intact), evaluate the pruned accuracy, then briefly fine-tune to recover. Demonstrates `nnx.prune.magnitude_prune`. |
| 20 | [`20_surgery_resnet.py`](https://github.com/thekaveh/NNx/blob/main/examples/20_surgery_resnet.py) | Model surgery | Train a wide FFN, low-rank-factorize the widest Linear at rank=8 via `nnx.surgery.low_rank_factorize`, then refine to recover accuracy. |

### Explainability (21)

| # | Script | Subsystem | What it demonstrates |
|---|---|---|---|
| 21 | [`21_viz_attribute_xai.py`](https://github.com/thekaveh/NNx/blob/main/examples/21_viz_attribute_xai.py) | Visualization / XAI | Captum-backed input attribution via `nnx.viz.attribute(method=...)` — runs `integrated_gradients`, `saliency`, `input_x_gradient`, and `deep_lift` on a trained classifier. Requires `thekaveh-nnx[viz]`. |

### LM follow-ons (22)

| # | Script | Subsystem | What it demonstrates |
|---|---|---|---|
| 22 | [`22_dpo_tinystories.py`](https://github.com/thekaveh/NNx/blob/main/examples/22_dpo_tinystories.py) | DPO / preference fine-tuning | DPO preference fine-tuning of a tiny `TransformerNN` against synthetic `(prompt, chosen, rejected)` triples using `dpo_train_step_factory`; reference policy frozen via `copy.deepcopy`. Requires `thekaveh-nnx[lm]`. |

### Distillation variants (23–24)

| # | Script | Subsystem | What it demonstrates |
|---|---|---|---|
| 23 | [`23_born_again_distillation.py`](https://github.com/thekaveh/NNx/blob/main/examples/23_born_again_distillation.py) | Distillation | Iterated self-distillation across G=3 generations via `born_again_train`; each generation distills from the previous via Hinton-style KD (Furlanello et al. ICML 2018). |
| 24 | [`24_feature_kd.py`](https://github.com/thekaveh/NNx/blob/main/examples/24_feature_kd.py) | Distillation | FitNets-style feature distillation via `feature_kd_train_step_factory` with one paired teacher→student auxiliary layer (shape-matched: teacher `layers.1` output 32 → student `layers.0` output 32). |

## See also

- [[Training-Loop-and-Callbacks]] — supervised training loop details
- [[Train-Step-Factories]] — all factory functions used in these examples
- [[Fine-Tuning]] — LoRA, DoRA, and layer-freezing details
- [[Quantization]] — PTQ and QAT details
- [Source: examples/](https://github.com/thekaveh/NNx/tree/main/examples)
