<!-- source: src/nnx/nn/params/nn_*_builder.py, src/nnx/trainer/params_builder.py, src/nnx/generation/logits_chain.py, docs/concepts.md §2.3 -->

# Fluent Builders

NNx ships five **fluent (method-chaining) builders** for its params dataclasses. Builders are the opt-in alternative to passing all kwargs directly to the dataclass constructor — they are especially useful for params dataclasses with a **tagged-union shape** (a `kind` field whose value gates which other fields are meaningful), where it is easy to construct an invalid combination by accident.

The five builders are:

| Builder class | Accessed via | What it builds |
|--------------|-------------|----------------|
| `NNSchedulerParamsBuilder` | `NNSchedulerParams.builder()` | `NNSchedulerParams` |
| `NNOptimParamsBuilder` | `NNOptimParams.builder()` | `NNOptimParams` |
| `NNTransformerParamsBuilder` | `NNTransformerParams.builder()` | `NNTransformerParams` |
| `NNTrainerParamsBuilder` | `NNTrainerParams.builder()` | `NNTrainerParams` |
| `LogitsChainBuilder` | `LogitsChain.builder()` | `LogitsChain` |

All follow the same contract: call **one variant method** (for scheduler and optimizer) or **one or more setter methods** (for transformer and trainer), then chain any optional modifiers, then call `.build()` to produce the immutable dataclass. Method-call order is independent — the last call wins for any given field. **Exception:** `.context()` and `.dropout()` on `NNTransformerParamsBuilder` are **atomic pairs** — each call sets both its fields together; see the caveat in the [NNTransformerParamsBuilder section](#nntransformerparamsbuilder) below.

```python
from nnx import NNOptimParams, NNSchedulerParams

opt = NNOptimParams.builder().adam(max_lr=3e-4, betas=(0.9, 0.999)).build()
sched = NNSchedulerParams.builder().cosine_annealing(
    T_max=100, min_lr=1e-7, factor=0.5, patience=5, cooldown=2, threshold=1e-3
).build()
```

## NNSchedulerParamsBuilder

Reached via `NNSchedulerParams.builder()`. Exactly one variant method must be called before `.build()`. The five variants correspond to `Schedulers` enum values (see [[Enums-Reference]]).

**Variant methods** (pick exactly one):

| Method | Scheduler | Key arguments |
|--------|-----------|---------------|
| `.reduce_on_plateau(...)` | `ReduceLROnPlateau` — the default | `min_lr`, `factor`, `patience`, `cooldown`, `threshold` |
| `.step(...)` | `StepLR` | `step_size` + plateau-shape fields |
| `.cosine_annealing(...)` | `CosineAnnealingLR` | `T_max` + plateau-shape fields |
| `.one_cycle(...)` | `OneCycleLR` | `max_lr`, `total_steps` + plateau-shape fields |
| `.linear_warmup_decay(...)` | Linear warmup then decay | `warmup_steps`, `total_steps` + plateau-shape fields |

`.build()` raises `ValueError` if no variant was called.

```python
from nnx import NNSchedulerParams

# Plateau — the back-compat default
sched = NNSchedulerParams.builder().reduce_on_plateau(
    min_lr=1e-7, factor=0.5, patience=10, cooldown=2, threshold=1e-3
).build()

# One-cycle for transformer recipes
sched = NNSchedulerParams.builder().one_cycle(
    max_lr=1e-3, total_steps=10_000,
    min_lr=1e-7, factor=0.5, patience=10, cooldown=2, threshold=1e-3,
).build()

# Linear warm-up → linear decay
sched = NNSchedulerParams.builder().linear_warmup_decay(
    warmup_steps=500, total_steps=5_000,
    min_lr=1e-7, factor=0.5, patience=10, cooldown=2, threshold=1e-3,
).build()
```

## NNOptimParamsBuilder

Reached via `NNOptimParams.builder()`. Exactly one variant method must be called, then any optional modifiers, then `.build()`.

**Variant methods** (pick exactly one):

| Method | Optimizer | Key arguments |
|--------|-----------|---------------|
| `.adam(...)` | `torch.optim.Adam` | `max_lr`, `betas=(beta1,beta2)`, `weight_decay` |
| `.adam_amsgrad(...)` | `torch.optim.Adam(amsgrad=True)` | same as `.adam(...)` |
| `.sgd(...)` | `torch.optim.SGD` | `max_lr`, `momentum`, `weight_decay` |
| `.sgd_nesterov(...)` | `torch.optim.SGD(nesterov=True)` | same as `.sgd(...)` |

Note: Adam variants use the PyTorch-native `betas=(beta1, beta2)` parameter name; the Builder maps it onto the underlying `NNOptimParams.momentum` field for on-disk back-compat. SGD variants use `momentum` (float) directly.

**Optional modifier methods** (chain after variant, before `.build()`):

| Method | Effect |
|--------|--------|
| `.grad_clip(norm)` | Global L2 gradient-norm clipping |
| `.accumulate_grad(batches)` | Accumulate gradients over N mini-batches |
| `.param_groups(specs)` | Per-layer-group LR / weight_decay overrides (`list[NNParamGroupSpec]`) |

`.build()` raises `ValueError` if no variant was called.

```python
from nnx import NNOptimParams

# Adam — PyTorch-native betas spelling
opt = NNOptimParams.builder().adam(max_lr=1e-3, betas=(0.9, 0.999), weight_decay=0.0).build()

# SGD with gradient accumulation and clipping
opt = (
    NNOptimParams.builder()
    .sgd(max_lr=1e-2, momentum=0.9, weight_decay=5e-5)
    .grad_clip(1.0)
    .accumulate_grad(4)
    .build()
)
```

## NNTransformerParamsBuilder

Reached via `NNTransformerParams.builder()`. Three setter methods are **required** (`.vocab`, `.layers`, `.context`); three are optional (`.ffn`, `.dropout`, `.tied_embeddings`). Order is independent. `.build()` raises `ValueError` listing the missing required setters if any are absent.

**Required setters:**

| Method | Sets |
|--------|------|
| `.vocab(size)` | `vocab_size`, `input_dim`, `output_dim` (all three — LM convention) |
| `.layers(n=, heads=, d_model=)` | `n_layers`, `n_heads`, `d_model` — enforces `d_model % heads == 0` at call-time |
| `.context(max_seq_len=, rope_base=None)` | `max_seq_len`, `rope_base` (None → dataclass default 10000.0) |

**Optional setters:**

| Method | Sets | Default |
|--------|------|---------|
| `.ffn(mult=)` | `ffn_mult` | 4 |
| `.dropout(attn=0.0, resid=0.0)` | `attn_dropout`, `resid_dropout` | both 0.0 |
| `.tied_embeddings(value)` | `tie_embeddings` | `True` |

The `.layers()` method catches `d_model % heads != 0` immediately — earlier than the dataclass `__post_init__`, which would fire only after all kwargs are typed.

> **Atomic-pair caveat — `.context()` and `.dropout()`:** Each of these two methods sets **both** its fields in a single call. Omitting a parameter reverts that field to its default — it does NOT carry over from a prior call. For example, `.context(rope_base=500_000.0).context(max_seq_len=128)` yields `max_seq_len=128` but resets `rope_base` back to the default `10000.0`. Similarly, `.dropout(resid=0.3).dropout(attn=0.5)` yields `attn=0.5` but resets `resid_dropout` to `0.0`. **Always pass both arguments together in a single call** when you need non-default values for both. This is by design (the builder's docstring explicitly documents it); do not work around it by splitting the call.

```python
from nnx import NNTransformerParams

params = (
    NNTransformerParams.builder()
    .vocab(size=32_000)
    .layers(n=6, heads=8, d_model=512)     # 512 % 8 == 0 → ok
    .context(max_seq_len=1024, rope_base=500_000.0)
    .ffn(mult=4)
    .dropout(attn=0.1, resid=0.1)
    .tied_embeddings(True)
    .build()
)
```

## NNTrainerParamsBuilder

Reached via `NNTrainerParams.builder()`. Used for multi-optimizer scenarios (GANs, actor-critic). Required: `.n_epochs()` + at least one `.optimizer()`. Optional: any number of `.scheduler()`, `.seed()`, `.train_loader()`, `.val_loader()`, `.extra_metrics()`, `.save_phase_checkpoints()`.

`.build()` enforces two invariants:

1. `n_epochs` was set (no meaningful default).
2. Every `scheduler(name, ...)` has a matching `optimizer(name, ...)` — `schedulers.keys() ⊆ optims.keys()`.

| Method | Effect |
|--------|--------|
| `.n_epochs(n)` | Number of training epochs (required) |
| `.optimizer(name, params)` | Register one `NNOptimParams` under `name` |
| `.scheduler(name, params)` | Register one `NNSchedulerParams` — `name` must match a prior optimizer |
| `.seed(value)` | Reproducibility seed |
| `.train_loader(loader)` | Training `DataLoader` |
| `.val_loader(loader)` | Validation `DataLoader` |
| `.extra_metrics(mapping)` | Extra `{name: callable(y_pred, y_true)}` metrics |
| `.save_phase_checkpoints(bool)` | Write FIRST / Q1 / Q2 / Q3 phase markers in addition to LAST and BEST (default `True`; LAST and BEST are always written) |

```python
from nnx import NNTrainerParams, NNOptimParams, NNSchedulerParams

g_opt = NNOptimParams.builder().adam(max_lr=2e-4, betas=(0.5, 0.999)).build()
d_opt = NNOptimParams.builder().adam(max_lr=2e-4, betas=(0.5, 0.999)).build()
plateau = NNSchedulerParams.builder().reduce_on_plateau(
    min_lr=1e-7, factor=0.5, patience=2, cooldown=1, threshold=1e-3
).build()

trainer_params = (
    NNTrainerParams.builder()
    .n_epochs(50)
    .optimizer("G", g_opt)
    .optimizer("D", d_opt)
    .scheduler("G", plateau)  # name must match an optimizer name
    .build()
)
```

## LogitsChainBuilder

Reached via `LogitsChain.builder()`. Used for composing `LogitsProcessor` chains in `GenerativeNNModel.generate(logits_chain=...)`. Unlike the params builders, there is no required method — an empty chain is valid. `.build()` always produces a `LogitsChain`.

**Method-call order does not matter**; `.build()` sorts standard processors into NNx's canonical order regardless of when you called the methods:

`RepetitionPenalty → TopKFilter → TopPFilter → TemperatureScaling`

Temperature is deliberately last — `temperature=0` greedy uses ±inf argmax markers that must not be re-filtered downstream.

| Method | Processor added |
|--------|----------------|
| `.repetition_penalty(penalty)` | `RepetitionPenalty(penalty=...)` |
| `.top_k(k)` | `TopKFilter(top_k=k)` |
| `.top_p(p)` | `TopPFilter(top_p=p)` |
| `.temperature(t)` | `TemperatureScaling(temperature=t)` |
| `.custom(processor)` | Any `LogitsProcessor` — appended after the canonical group, in addition order |

```python
from nnx import LogitsChain

chain = (
    LogitsChain.builder()
    .top_k(50)
    .top_p(0.9)
    .temperature(0.8)
    .repetition_penalty(1.2)
    .build()
)

# Pass to GenerativeNNModel.generate:
tokens = model.generate("Once upon a time", max_new_tokens=200, logits_chain=chain)
```

## Variant-gating note

The builder pattern preserves the **omit-when-default `state()` invariant** (see [[Params-and-Back-Compat]]): only fields the user explicitly touched are passed to the dataclass constructor; everything else stays at the dataclass default and is absent from `state()`. This means the `run.id` hash is unaffected by builder fields you never set.

For optimizer and scheduler builders, calling a second variant method overwrites the first (last write wins). Modifier methods (`grad_clip`, `accumulate_grad`, `param_groups`) are preserved across variant switches.

## See also

- [[Params-and-Back-Compat]] — omit-when-default invariant, `state()` / `from_state()`
- [[Params-Reference-Core]] — `NNOptimParams`, `NNSchedulerParams` field details
- [[Params-Reference-Trainer]] — `NNTrainerParams` field details
- [[Params-Reference-Transformer-and-Tokenizer]] — `NNTransformerParams` field details
- [[Multi-Optimizer-Trainer]] — GAN recipe using `NNTrainerParamsBuilder`
- [[Text-Generation]] — `LogitsChainBuilder` in the generation loop
- [API reference](https://thekaveh.github.io/NNx/api/) · [source: builders](https://github.com/thekaveh/NNx/blob/main/src/nnx/nn/params/)
