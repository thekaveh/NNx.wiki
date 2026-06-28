<!-- source: src/nnx/__init__.py (nnx.__all__), docs/concepts.md -->

# Public API Surface

Curated index of every symbol exported by `import nnx` (i.e., every name in `nnx.__all__`), organized by subpackage. Each symbol links to the live API reference or its guide page. The distribution is `thekaveh-nnx`; all symbols are available via `import nnx` after installation.

```python
pip install "thekaveh-nnx"
import nnx
```

Optional extras unlock additional symbols at runtime: `lm`, `graph`, `quantize`, `viz`, `embeddings`, `interop`, `gguf-write`. See [[Installation]] for details.

---

## Core entry points

The two primary entry classes and the multi-optimizer trainer.

| Symbol | What it is | Guide |
|--------|-----------|-------|
| `NNModel` | Main training / inference / checkpoint class | [[Training-Loop-and-Callbacks]] |
| `GenerativeNNModel` | `NNModel` subclass with `.generate()` for decoder-only LM | [[Language-Modeling]] · [[Text-Generation]] |
| `Trainer` | Multi-optimizer orchestrator (GANs, actor-critic) | [[Multi-Optimizer-Trainer]] |
| `NNRun` | On-disk run record (`state()` / `from_state()` / `save` / `load`) | [[Persistence-Runs-and-Checkpoints]] |
| `NNCheckpoint` | Checkpoint loader / saver | [[Persistence-Runs-and-Checkpoints]] |

---

## Enums (factories)

Eight enums that double as factories — call the value to construct the underlying object. See [[Enums-Reference]] for every value.

| Symbol | Factory target | Guide |
|--------|---------------|-------|
| `Nets` | `nn.Module` (network architecture) | [[Enums-Reference]] · [[Networks]] |
| `Losses` | `nn.Module` (loss function) | [[Enums-Reference]] |
| `Optims` | `torch.optim.Optimizer` | [[Enums-Reference]] |
| `Schedulers` | `lr_scheduler.*` | [[Enums-Reference]] |
| `Activations` | `torch.nn.functional` callable | [[Enums-Reference]] |
| `Devices` | `torch.device` | [[Enums-Reference]] |
| `Checkpoints` | Checkpoint-slot name | [[Enums-Reference]] · [[Persistence-Runs-and-Checkpoints]] |
| `NoiseSchedulers` | `NoiseSchedule` (DDPM tensors) | [[Enums-Reference]] · [[Diffusion]] |

---

## Network architectures

`nn.Module` subclasses. All except `DiffusionMLP`, `ViTNN`, `ViTBlock`, `JEPAPredictor` are constructed via `Nets.__call__(params=...)`.

| Symbol | Architecture | Guide |
|--------|-------------|-------|
| `FeedFwdNN` | Fully-connected MLP | [[Networks]] |
| `TransformerNN` | Decoder-only transformer (RMSNorm, RoPE, SwiGLU, fused QKV) | [[Language-Modeling]] |
| `GraphAttNN` | Graph attention network (PyG) | [[Networks]] |
| `GraphConvNN` | Graph convolutional network (PyG) | [[Networks]] |
| `GraphSageNN` | GraphSAGE (PyG) | [[Networks]] |
| `GraphNNBase` | Base class for graph networks | [[Networks]] |
| `DiffusionMLP` | Conditional MLP for DDPM (forward(x_t, t) → ε) | [[Diffusion]] |
| `ViTNN` | Vision Transformer | [[Networks]] |
| `ViTBlock` | Single ViT encoder block | [[Networks]] |
| `JEPAPredictor` | Latent predictor for I-JEPA | [[I-JEPA]] |

---

## Params dataclasses

Frozen, `kw_only`, slotted dataclasses with `state()` / `from_state()` round-trips. See [[Params-and-Back-Compat]] for the invariants, and the Params-Reference pages for field-by-field details.

| Symbol | Purpose | Guide |
|--------|---------|-------|
| `NNParams` | Network shape: `input_dim`, `output_dim`, `hidden_dims`, `dropout_prob`, `activation`, `n_heads` | [[Params-Reference-Core]] |
| `NNModelParams` | Model config: `net`, `loss`, `device`, `mixed_precision` | [[Params-Reference-Core]] |
| `NNOptimParams` | Optimizer: `name`, `max_lr`, `momentum`, `weight_decay`, `grad_clip_norm`, `accumulate_grad_batches`, `param_groups` | [[Params-Reference-Core]] |
| `NNSchedulerParams` | Scheduler: `kind`, `min_lr`, `factor`, `patience`, `cooldown`, `threshold`, + variant-specific fields | [[Params-Reference-Core]] |
| `NNTrainParams` | Single-optim training: `n_epochs`, loaders, optim + scheduler params, `seed`, `resume_*`, `save_phase_checkpoints` | [[Params-Reference-Core]] |
| `NNTrainerParams` | Multi-optim training: `n_epochs`, `optims` (dict), `schedulers` (dict), loaders, `seed` | [[Params-Reference-Trainer]] |
| `NNTransformerParams` | LM-path network shape: `vocab_size`, `n_layers`, `n_heads`, `d_model`, `max_seq_len`, etc. | [[Params-Reference-Transformer-and-Tokenizer]] |
| `NNTokenizerParams` | Tokenizer config (HuggingFace tokenizer path / settings) | [[Params-Reference-Transformer-and-Tokenizer]] |
| `NNParamGroupSpec` | Per-layer optimizer group: `name_pattern`, `lr`, `lr_multiplier`, `weight_decay` | [[Fine-Tuning]] |

---

## Fluent builders

`.builder()` classmethods return these builder objects. See [[Fluent-Builders]] for the full method listing.

| Symbol | Builds | Reached via |
|--------|-------|------------|
| `NNOptimParamsBuilder` | `NNOptimParams` | `NNOptimParams.builder()` |
| `NNSchedulerParamsBuilder` | `NNSchedulerParams` | `NNSchedulerParams.builder()` |
| `NNTransformerParamsBuilder` | `NNTransformerParams` | `NNTransformerParams.builder()` |
| `NNTrainerParamsBuilder` | `NNTrainerParams` | `NNTrainerParams.builder()` |
| `LogitsChainBuilder` | `LogitsChain` | `LogitsChain.builder()` |

---

## Datasets

Subclasses of `NNDatasetBase` for common data shapes. All accept `seed=` for reproducible splits.

| Symbol | Shape | Guide |
|--------|-------|-------|
| `NNDatasetBase` | Abstract base for all NNx datasets | [[Datasets]] |
| `NNDataset` | Supervised `(X, y)` — tensors or arrays | [[Datasets]] |
| `NNTabularDataset` | CSV / pandas DataFrame → `(X, y)` tensors | [[Datasets]] |
| `NNGraphDataset` | PyG `Data` objects for node/edge/graph tasks | [[Datasets]] |
| `NNPreferenceDataset` | `(prompt, chosen, rejected)` triples for DPO | [[DPO]] · [[Datasets]] |

---

## Data types (result and context objects)

| Symbol | What it carries | Used by |
|--------|----------------|---------|
| `NNEvaluationDataPoint` | Per-batch metrics (`loss`, `error`, `accuracy`, `precision`, `recall`, `f1`, `extra`) | training loop, step fns |
| `NNIterationDataPoint` | Per-epoch aggregated metrics (all of EDP + epoch index) | callbacks, `NNRun` |
| `PredictResult` | `NNModel.predict()` output | [[Training-Loop-and-Callbacks]] |
| `LoadPretrainedResult` | `load_pretrained()` output (`loaded_keys`, `missing_keys`, `unexpected_keys`) | [[Fine-Tuning]] |
| `LRFinderResult` | `lr_finder()` output (`suggested_lr`, `figure`, per-iter loss/lr) | [[Reproducibility-and-Diagnostics]] |
| `NoiseSchedule` | Precomputed DDPM tensors (`betas`, `alphas`, `alphas_cumprod`, …) | [[Diffusion]] |

---

## Training-step hook

| Symbol | What it is | Guide |
|--------|-----------|-------|
| `TrainStepFn` | Type alias: `Callable[[TrainStepContext], NNEvaluationDataPoint]` | [[Training-Loop-and-Callbacks]] · [[Train-Step-Factories]] |
| `TrainStepContext` | Per-step context passed to `train_step_fn` (batch, optimizer, grad settings, scaler, …) | [[Training-Loop-and-Callbacks]] · [[Train-Step-Factories]] |
| `TrainerStepFn` | Type alias for multi-optimizer step fn | [[Multi-Optimizer-Trainer]] |
| `TrainerStepContext` | Per-step context for `Trainer` (adds `optimizers`, `trainer` attrs) | [[Multi-Optimizer-Trainer]] |
| `default_train_step` | Standard supervised step (zero_grad → forward → loss → backward → clip → step) | [[Train-Step-Factories]] |

---

## Train-step factories (11 paradigms)

Each returns a `TrainStepFn` for `NNModel.train(train_step_fn=...)`. See [[Train-Step-Factories]] for signatures and usage.

| Symbol | Paradigm | Guide |
|--------|---------|-------|
| `kd_train_step_factory` | Hinton-style knowledge distillation | [[Training-Paradigms]] |
| `feature_kd_train_step_factory` | FitNets feature distillation | [[Training-Paradigms]] |
| `simclr_train_step_factory` | SimCLR self-supervised contrastive | [[Training-Paradigms]] |
| `mixup_train_step_factory` | Mixup batch augmentation | [[Training-Paradigms]] |
| `cutmix_train_step_factory` | CutMix batch augmentation (4D images) | [[Training-Paradigms]] |
| `moe_train_step_factory` | MoE supervised + Switch aux loss | [[Training-Paradigms]] |
| `jepa_train_step_factory` | I-JEPA masked-patch self-supervised | [[I-JEPA]] |
| `dpo_train_step_factory` | Direct Preference Optimization | [[DPO]] |
| `diffusion_train_step_factory` | DDPM noise prediction | [[Diffusion]] |
| `qat_train_step_factory` | Quantization-aware training wrapper | [[Quantization]] |
| `text_contrastive_train_step_factory` | Text-pair contrastive (embeddings) | [[Embeddings-and-FAISS]] |

---

## Callbacks

| Symbol | Behavior | Guide |
|--------|---------|-------|
| `Callback` | Abstract base — override `on_train_begin / on_epoch_begin / on_epoch_end / on_train_end` | [[Training-Loop-and-Callbacks]] |
| `EarlyStopping` | Stop training when a metric stops improving | [[Training-Loop-and-Callbacks]] |
| `LRMonitor` | Log learning rate to stdout / TensorBoard each epoch | [[Training-Loop-and-Callbacks]] |
| `ModelCheckpoint` | Save checkpoints based on a metric threshold | [[Training-Loop-and-Callbacks]] |
| `TensorBoardCallback` | Write scalars to TensorBoard `SummaryWriter` | [[Training-Loop-and-Callbacks]] |
| `WandbCallback` | Log metrics to Weights & Biases | [[Training-Loop-and-Callbacks]] |
| `QATLifecycleCallback` | `prepare()` at train start; `convert()` at train end for QAT | [[Quantization]] |

---

## Fine-tuning (`nnx.finetune`)

| Symbol | What it does | Guide |
|--------|-------------|-------|
| `freeze` | Freeze parameters matching glob patterns | [[Fine-Tuning]] |
| `unfreeze` | Unfreeze parameters matching glob patterns | [[Fine-Tuning]] |
| `frozen` | List currently frozen parameter names | [[Fine-Tuning]] |
| `load_pretrained` | Load weights from path / `nn.Module` / state-dict (supports `key_map=`) | [[Fine-Tuning]] |
| `finetune` | Subpackage namespace (`nnx.finetune.*`) | [[Fine-Tuning]] |

---

## Model surgery (`nnx.surgery`)

| Symbol | What it does | Guide |
|--------|-------------|-------|
| `widen` | Function-preserving width expansion (Net2Net) | [[Model-Surgery]] |
| `deepen` | Function-preserving depth insertion (Net2Net) | [[Model-Surgery]] |
| `drop_layer` | Remove a layer from a sequential module | [[Model-Surgery]] |
| `low_rank_factorize` | SVD-based weight factorization | [[Model-Surgery]] |
| `expand_embedding` | Expand an embedding table (e.g., vocab growth) | [[Model-Surgery]] |
| `surgery` | Subpackage namespace (`nnx.surgery.*`) | [[Model-Surgery]] |

---

## Parameter-efficient fine-tuning (`nnx.peft`)

Requires: `pip install "thekaveh-nnx"` (no extra needed for LoRA / IA3 / Adapters; Prefix / Prompt tuners require LM network).

| Symbol | What it is | Guide |
|--------|-----------|-------|
| `LoRALinear` | Low-rank adapted `nn.Linear` wrapper | [[PEFT]] |
| `DoRALinear` | LoRA + per-row magnitude vector | [[PEFT]] |
| `IA3Linear` | Per-output scaling vector adapter | [[PEFT]] |
| `AdapterLayer` | Bottleneck residual adapter | [[PEFT]] |
| `PrefixTuner` | Learnable K/V prefix for `TransformerNN` | [[PEFT]] |
| `PromptTuner` | Learnable soft-prompt embedding prefix | [[PEFT]] |
| `apply_lora_to` | Wrap matching `nn.Linear` layers with `LoRALinear` | [[PEFT]] |
| `apply_dora_to` | Wrap matching `nn.Linear` layers with `DoRALinear` | [[PEFT]] |
| `apply_ia3_to` | Wrap matching `nn.Linear` layers with `IA3Linear` | [[PEFT]] |
| `save_lora_weights` | Save only LoRA (+ DoRA magnitude) parameters | [[PEFT]] |
| `load_lora_weights` | Load into an already-wrapped module | [[PEFT]] |
| `save_ia3_weights` | Save IA3 scaling tensors | [[PEFT]] |
| `load_ia3_weights` | Load IA3 scaling tensors | [[PEFT]] |
| `save_prefix_weights` | Save `PrefixTuner` learned prefix | [[PEFT]] |
| `load_prefix_weights` | Load into an already-wrapped tuner | [[PEFT]] |
| `save_prompt_weights` | Save `PromptTuner` soft-prompt embeddings | [[PEFT]] |
| `load_prompt_weights` | Load into an already-wrapped tuner | [[PEFT]] |
| `peft` | Subpackage namespace (`nnx.peft.*`) | [[PEFT]] |

---

## Training paradigms (`nnx.paradigms`)

Helper symbols that compose with or support the step-fn factories.

| Symbol | What it does | Guide |
|--------|-------------|-------|
| `nt_xent_loss` | NT-Xent (SimCLR) contrastive loss, standalone | [[Training-Paradigms]] |
| `born_again_train` | Iterated self-distillation across G generations | [[Training-Paradigms]] |
| `build_target_encoder` | Create EMA target-encoder copy for I-JEPA | [[I-JEPA]] |
| `update_ema` | Exponential moving average weight update | [[I-JEPA]] |
| `random_block_mask` | Block-structure random mask utility for I-JEPA | [[I-JEPA]] |
| `MoELinear` | Sparse top-k Mixture-of-Experts linear layer | [[Training-Paradigms]] |
| `paradigms` | Subpackage namespace (`nnx.paradigms.*`) | [[Training-Paradigms]] |

---

## Diffusion (`nnx.diffusion`)

Requires no extra — part of the core install. `DiffusionMLP` and `NoiseSchedulers` are listed in Networks and Enums above.

| Symbol | What it does | Guide |
|--------|-------------|-------|
| `NoiseSchedule` | Precomputed DDPM tensor bundle | [[Diffusion]] |
| `sample` | Reverse-diffusion sampler (`shape`, `generator=` for reproducibility) | [[Diffusion]] |
| `diffusion` | Subpackage namespace (`nnx.diffusion.*`) | [[Diffusion]] |

---

## Quantization (`nnx.quantize`)

Requires `pip install "thekaveh-nnx[quantize]"` (pulls `torchao`).

| Symbol | What it does | Guide |
|--------|-------------|-------|
| `quantize_int8` | PTQ INT8 weight-only quantization (one call, no calibration) | [[Quantization]] |
| `quantize` | Subpackage namespace (`nnx.quantize.*`) | [[Quantization]] |

---

## Embeddings (`nnx.embeddings`)

Requires `pip install "thekaveh-nnx[embeddings]"` for FAISS export.

| Symbol | What it does | Guide |
|--------|-------------|-------|
| `embeddings` | Subpackage namespace (`nnx.embeddings.*`) | [[Embeddings-and-FAISS]] |

---

## Generation (`nnx.generation`)

Logits-processing chain for decoder-only LM decoding. Requires `pip install "thekaveh-nnx[lm]"` for full LM functionality.

| Symbol | What it is | Guide |
|--------|-----------|-------|
| `LogitsChain` | Typed ordered sequence of `LogitsProcessor`s | [[Text-Generation]] · [[Fluent-Builders]] |
| `LogitsChainBuilder` | Fluent builder for `LogitsChain` | [[Fluent-Builders]] · [[Text-Generation]] |
| `LogitsProcessor` | Abstract base for a single logit-transformation step | [[Text-Generation]] |
| `RepetitionPenalty` | Penalizes repetition of tokens in history | [[Text-Generation]] |
| `TopKFilter` | Keep only top-k logits | [[Text-Generation]] |
| `TopPFilter` | Nucleus (top-p) sampling filter | [[Text-Generation]] |
| `TemperatureScaling` | Scale logits by 1/T before softmax | [[Text-Generation]] |
| `apply_chain` | Apply a list of `LogitsProcessor`s in order | [[Text-Generation]] |
| `sample_next_token` | Sample one token from processed logits | [[Text-Generation]] |
| `generation` | Subpackage namespace (`nnx.generation.*`) | [[Text-Generation]] |

---

## Interop (`nnx.interop`)

GGUF / Ollama / safetensors export. Requires `pip install "thekaveh-nnx[gguf-write]"` for GGUF writing.

| Symbol | What it does | Guide |
|--------|-------------|-------|
| `interop` | Subpackage namespace (`nnx.interop.*`) | [[GGUF-and-Ollama]] |

---

## Visualization (`nnx.viz`)

Requires `pip install "thekaveh-nnx[viz]"` for torchinfo + captum.

| Symbol | What it does | Guide |
|--------|-------------|-------|
| `VisUtils` | Static methods: `training_curves`, `confusion_matrix`, `tsne_checkpoint` | [[Visualization]] |
| `viz` | Subpackage namespace (`nnx.viz.*`: `summary`, `weight_histogram`, `activation_map`, `attribute`, `gradient_flow`, `netron_export`) | [[Visualization]] |

---

## Pruning (`nnx.prune`)

| Symbol | What it does | Guide |
|--------|-------------|-------|
| `prune` | Subpackage namespace (`nnx.prune.*`: `magnitude_prune`, `semi_structured_24`) | [[Pruning]] |

---

## Trainer subpackage

| Symbol | What it is |
|--------|-----------|
| `trainer` | Subpackage namespace (`nnx.trainer.*`) |

---

## Reproducibility and utilities

| Symbol | What it does | Guide |
|--------|-------------|-------|
| `set_seed` | Pin `torch` / `numpy` / `python` / `cudnn` RNG; `strict=True` → deterministic algorithms | [[Reproducibility-and-Diagnostics]] |
| `dataloader_worker_init_fn` | `worker_init_fn` that seeds each DataLoader worker from the global RNG state | [[Reproducibility-and-Diagnostics]] |
| `env_snapshot` | Capture `{nnx, torch, python, cuda, git}` version dict | [[Reproducibility-and-Diagnostics]] |
| `lr_finder` | Non-destructive LR sweep — restores model weights on exit | [[Reproducibility-and-Diagnostics]] |
| `train_bpe` | Train a BPE tokenizer from text files (LM path) | [[Language-Modeling]] |
| `Utils` | Miscellaneous static utilities | [API reference](https://thekaveh.github.io/NNx/api/) |

---

## Verify the full surface

```python
import nnx
symbols = sorted(s for s in nnx.__all__ if not s.startswith('__'))
print(f"{len(symbols)} symbols exported")
```

## See also

- [[Enums-Reference]] — every value of all 8 enums
- [[Fluent-Builders]] — all builder methods
- [[Train-Step-Factories]] — all 11 factories + `default_train_step`
- [[Params-and-Back-Compat]] — `state()` / `from_state()` contract
- [[Capabilities-at-a-Glance]] — feature matrix overview
- [API reference](https://thekaveh.github.io/NNx/api/) · [source: `__init__.py`](https://github.com/thekaveh/NNx/blob/main/src/nnx/__init__.py)
