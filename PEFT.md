<!-- source: README.md §1.2 PEFT, src/nnx/peft/__init__.py, src/nnx/peft/lora.py, src/nnx/peft/dora.py, src/nnx/peft/ia3.py, src/nnx/peft/adapters.py, src/nnx/peft/prefix.py, src/nnx/peft/prompt.py -->

# PEFT — Parameter-Efficient Fine-Tuning

PEFT methods adapt a pretrained network to a new task without retraining the full weight matrix. NNx ships six complementary techniques, all composable with the standard `NNModel.train(...)` loop:

| Method | Trainable params per layer | Best for |
|---|---|---|
| **LoRA** | `r × (in + out)` | General adapter; dominant modern choice |
| **DoRA** | `r × (in + out) + out` | Often beats LoRA at the same rank |
| **IA3** | `out_features` | Smallest possible; extremely data-scarce |
| **Adapter** | `dim × bottleneck × 2` | User-inserted residual blocks |
| **Prefix tuning** | `n_prefix × n_heads × head_dim × 2 × n_layers` | Frozen TransformerNN K/V injection |
| **Prompt tuning** | `n_prompt_tokens × d_model` | Single-task adaption with no per-layer state |

Install: `pip install "thekaveh-nnx"` (PEFT is part of the core package — no extra required).

---

## LoRA — Low-Rank Adaptation

LoRA (`Hu et al., 2021`) freezes the full-rank weight matrix `W` of an `nn.Linear` and adds two trainable low-rank projections `A` (r × in) and `B` (out × r):

```
y = W·x + (α/r) · B(A(x))
```

`B` is zero-initialized so the layer's output at step 0 equals the pretrained behavior exactly. Only `A` and `B` train; `W` is frozen.

```python
from nnx.peft import apply_lora_to, save_lora_weights, load_lora_weights

# Wrap every nn.Linear under model.net whose name matches "layers.*"
n = apply_lora_to(model.net, "layers.*", r=8, alpha=16.0, dropout=0.0)
print(f"Wrapped {n} layers with LoRA")

# Train only the LoRA params.
model.train(params=train_params)

# Save just the LoRA delta (tiny file — only lora_A / lora_B keys).
save_lora_weights(model.net, "lora_adapter.pt")

# Later: reload into a fresh copy of the base model.
apply_lora_to(fresh_model.net, "layers.*", r=8, alpha=16.0)
n_loaded = load_lora_weights(fresh_model.net, "lora_adapter.pt")
```

### `LoRALinear`

`apply_lora_to` replaces each matched `nn.Linear` in-place with a `LoRALinear`. The wrapped layer is at `self.base` (frozen); `self.lora_A` and `self.lora_B` are the trainable parameters. `in_features` / `out_features` properties delegate to the base layer so downstream code that reads shape is unchanged.

| Attribute | Type | Notes |
|---|---|---|
| `base` | `nn.Linear` | Original frozen weight. |
| `lora_A` | `nn.Parameter` | Shape `(r, in_features)`. Kaiming-uniform init. |
| `lora_B` | `nn.Parameter` | Shape `(out_features, r)`. Zero-initialized. |
| `r` | `int` | Rank. |
| `alpha` | `float` | Scaling numerator. |
| `scaling` | `float` | `alpha / r` — applied in `forward`. |

### `apply_lora_to(module, *name_patterns, r, alpha, dropout) -> int`

Walk `module`, find `nn.Linear` children matching any of `name_patterns` (fnmatch globs against the dotted submodule name), and replace them in-place with `LoRALinear`. Idempotent: existing `LoRALinear` wrappers are skipped. Returns the number of new wraps.

### `save_lora_weights(module, path) -> str`

Save only the `lora_A` / `lora_B` entries of `module.state_dict()` to `path`. The result is a tiny checkpoint — far smaller than the full model. Returns `path`.

### `load_lora_weights(module, source) -> int`

Load LoRA parameters into `module` from a path or dict produced by `save_lora_weights`. Apply `apply_lora_to` first; otherwise the keys won't find matching targets. Returns the count of tensors loaded.

---

## DoRA — Weight-Decomposed Low-Rank Adaptation

DoRA (`Liu et al., NVIDIA, ICML 2024 Oral`) refines LoRA by decomposing each weight into a trainable per-output-row **magnitude** vector and a direction matrix obtained by normalizing the LoRA-augmented weight row-wise:

```
V = W_0 + (α/r) · B · A
W = magnitude.unsqueeze(1) * V / ‖V‖_row
y = W · x + b
```

`DoRALinear` is a subclass of `LoRALinear`, inheriting `lora_A`, `lora_B`, and all LoRA machinery. It adds only one extra parameter: `self.magnitude` (shape `out_features`), initialized from `‖W_0‖_row` so the output at step 0 matches the pretrained layer exactly. Empirically DoRA often outperforms LoRA at the same rank while adding only `out_features` extra parameters per adapted layer.

```python
from nnx.peft import apply_dora_to

n = apply_dora_to(model.net, "layers.*", r=8, alpha=16.0)
print(f"Wrapped {n} layers with DoRA")
model.train(params=train_params)
```

### DoRA and `save_lora_weights` — by design

`save_lora_weights` / `load_lora_weights` filter state-dict keys to those containing `lora_A` or `lora_B`. Because `DoRALinear` is a subclass of `LoRALinear`, those helpers still pick up the LoRA matrices unchanged. The `magnitude` parameter is **intentionally NOT included** in the LoRA-only checkpoint — as documented in `dora.py`:

> "The `magnitude` parameter is not LoRA-shaped; callers wanting to persist a full DoRA adapter should use the standard `module.state_dict()` round-trip (the magnitude key is small — single vector of length `out_features` per wrapped layer)."

This is a deliberate design decision, not a bug. Use `module.state_dict()` directly if you need a checkpoint that includes both the LoRA matrices and the magnitude vectors.

### `DoRALinear`

Subclass of `LoRALinear`. Adds:

| Attribute | Type | Notes |
|---|---|---|
| `magnitude` | `nn.Parameter` | Shape `(out_features,)`. Init from `‖W_0‖_row`. |

### `apply_dora_to(module, *name_patterns, r, alpha, dropout) -> int`

Same interface as `apply_lora_to`; replaces matched `nn.Linear` layers with `DoRALinear`. Idempotent — existing LoRA/DoRA wrappers are skipped.

---

## IA3 — Infused Adapter by Inhibiting and Amplifying Inner Activations

IA3 (`Liu et al., NeurIPS 2022`) is the smallest adapter in the family: a single learned per-output-dim scaling vector applied multiplicatively to a frozen `nn.Linear`'s output.

```
y = base(x) * scaling
```

Trainable parameter count per layer: exactly `out_features`. Initialized to all-ones so output at step 0 equals the base layer exactly.

```python
from nnx.peft import apply_ia3_to, save_ia3_weights, load_ia3_weights

n = apply_ia3_to(model.net, "layers.*")
model.train(params=train_params)
save_ia3_weights(model.net, "ia3.pt")

# Reload:
apply_ia3_to(fresh_model.net, "layers.*")
load_ia3_weights(fresh_model.net, "ia3.pt")
```

### `IA3Linear`

Wraps an `nn.Linear`, freezes its base parameters, exposes one trainable `self.scaling` parameter of shape `(out_features,)` initialized to all-ones.

### `apply_ia3_to(module, *name_patterns) -> int`

Walk `module`, replace matched `nn.Linear` instances in-place with `IA3Linear`. Idempotent.

### `save_ia3_weights(module, path) -> str`

Save only the `scaling` parameters (any key containing `"scaling"`) to `path`. Returns `path`.

### `load_ia3_weights(module, source) -> int`

Load IA3 `scaling` parameters from a path or dict. Returns count of tensors loaded.

---

## AdapterLayer — Bottleneck Residual Block

An adapter layer is a tiny `down-project → nonlinearity → up-project` module inserted at explicit points in a pretrained network's forward pass:

```
y = x + up(act(down(x)))
```

Unlike LoRA/DoRA/IA3 (which are transparent wrappers), adapters are explicit architecture modifications. NNx doesn't ship a "wrap every block" helper because the insertion points depend on the architecture; compose `AdapterLayer` into a custom module where you need it.

The up-projection is zero-initialized so at step 0 the layer is an identity — fine-tuning starts from the pretrained behavior.

```python
from torch import nn
from nnx.peft import AdapterLayer

class MyTransformerBlock(nn.Module):
    def __init__(self, d_model, bottleneck=64):
        super().__init__()
        self.attn = ...
        self.ff = ...
        self.adapter = AdapterLayer(dim=d_model, bottleneck=bottleneck)

    def forward(self, x):
        x = x + self.attn(x)
        x = x + self.ff(x)
        x = self.adapter(x)     # adapter after the FFN
        return x
```

### `AdapterLayer(dim, bottleneck, activation)`

| Argument | Type | Default | Notes |
|---|---|---|---|
| `dim` | `int` | required | Input and output feature dimension (shape-preserving). |
| `bottleneck` | `int` | required | Hidden dimension. Typically `dim / 8` to `dim / 16`. |
| `activation` | `Callable[[], nn.Module]` | `nn.GELU` | Factory called with no args inside `__init__`. |

---

## PrefixTuner — Learnable K/V Prefixes

Prefix tuning (`Li & Liang, 2021`) freezes a `TransformerNN` entirely and learns a small set of per-layer virtual K/V vectors prepended to each attention layer's K and V tensors. Queries attend over both the prefix slots and real tokens; the prefix slots are RoPE-free (they are learned content, not positional offsets).

```python
from nnx.peft import PrefixTuner, save_prefix_weights, load_prefix_weights

tuner = PrefixTuner(model.net, n_prefix=10)   # model.net must be a TransformerNN

# Train only the prefix tensors.
optimizer = torch.optim.Adam(tuner.trainable_parameters(), lr=1e-3)
# ... custom loop, or plug tuner into an NNModel that wraps it ...

save_prefix_weights(tuner, "prefix.pt")

# Reload:
tuner2 = PrefixTuner(fresh_model.net, n_prefix=10)
load_prefix_weights(tuner2, "prefix.pt")
```

`PrefixTuner` monkey-patches each targeted `MultiHeadCausalAttention.forward` so the prefix injection is deepcopy-safe and compatible with the KV-cache path (the cache stores only real-token K/V — the prefix is re-prepended on each decode step from the tuner's parameters, not from the cache).

### `PrefixTuner(model, *, n_prefix, n_layers)`

| Argument | Type | Default | Notes |
|---|---|---|---|
| `model` | `TransformerNN` | required | Will be frozen in-place. |
| `n_prefix` | `int` | `10` | Number of virtual prefix tokens per layer. |
| `n_layers` | `int \| None` | `None` | How many leading blocks to target. `None` = all blocks. |

Raises `ValueError` if the model is already prefix-tuned (a second tuner would silently hijack the patched forwards).

### `save_prefix_weights(tuner, path) -> str`

Save only the `prefix_keys` / `prefix_values` tensors of `tuner` to `path`. Returns `path`.

### `load_prefix_weights(tuner, source) -> int`

Load prefix tensors into `tuner` from a path or dict. Returns count of tensors loaded.

---

## PromptTuner — Learnable Soft-Prompt Embeddings

Prompt tuning (`Lester et al., 2021`) is the leanest of the prefix family: freeze the model and learn a single `(n_prompt_tokens, d_model)` tensor of soft-prompt embeddings prepended to the input token embeddings. Every subsequent block sees the soft prompt as ordinary tokens; the logits for prompt positions are discarded before returning.

```python
from nnx.peft import PromptTuner, save_prompt_weights, load_prompt_weights

tuner = PromptTuner(model.net, n_prompt_tokens=20)  # model.net must be TransformerNN

optimizer = torch.optim.Adam(tuner.trainable_parameters(), lr=1e-3)
# ... training loop ...

save_prompt_weights(tuner, "prompt.pt")

tuner2 = PromptTuner(fresh_model.net, n_prompt_tokens=20)
load_prompt_weights(tuner2, "prompt.pt")
```

The soft prompt occupies `n_prompt_tokens` slots in the model's `max_seq_len` budget. `tuner.effective_max_seq_len` reports the remaining slots available for real tokens. `GenerativeNNModel.generate` reads this so the sliding window never overflows mid-generation.

### `PromptTuner(model, *, n_prompt_tokens)`

| Argument | Type | Default | Notes |
|---|---|---|---|
| `model` | `TransformerNN` | required | Will be frozen in-place. |
| `n_prompt_tokens` | `int` | `20` | Number of soft-prompt slots. |

### `save_prompt_weights(tuner, path) -> str`

Save the `soft_prompt` tensor to `path`. Returns `path`.

### `load_prompt_weights(tuner, source) -> int`

Load the soft-prompt tensor into `tuner` from a path or dict. Returns count of tensors loaded.

---

## Choosing Between Methods

| Scenario | Recommended |
|---|---|
| General fine-tuning, any architecture | **LoRA** |
| Want slightly better accuracy at same rank | **DoRA** |
| Very little training data / extremely small delta | **IA3** |
| Full architectural control, explicit residual sites | **AdapterLayer** |
| Frozen `TransformerNN`, need per-layer K/V control | **PrefixTuner** |
| Single-task soft-prompt, minimum storage | **PromptTuner** |

All methods compose naturally with `nnx.finetune.freeze` for layers you want completely fixed.

## Reference Summary

| Symbol | Module | What it is |
|---|---|---|
| `LoRALinear` | `nnx.peft` | `nn.Linear` wrapper: frozen base + trainable `lora_A`/`lora_B`. |
| `apply_lora_to` | `nnx.peft` | In-place glob-based LoRA wrapping. |
| `save_lora_weights` | `nnx.peft` | Persist LoRA-only parameters (`lora_A`/`lora_B`). |
| `load_lora_weights` | `nnx.peft` | Load LoRA parameters into a pre-adapted module. |
| `DoRALinear` | `nnx.peft` | `LoRALinear` subclass + trainable `magnitude` vector. |
| `apply_dora_to` | `nnx.peft` | In-place glob-based DoRA wrapping. |
| `AdapterLayer` | `nnx.peft` | Bottleneck residual block: `x + up(act(down(x)))`. |
| `IA3Linear` | `nnx.peft` | `nn.Linear` wrapper: frozen base + trainable `scaling` vector. |
| `apply_ia3_to` | `nnx.peft` | In-place glob-based IA3 wrapping. |
| `save_ia3_weights` | `nnx.peft` | Persist IA3 `scaling` parameters. |
| `load_ia3_weights` | `nnx.peft` | Load IA3 parameters into a pre-adapted module. |
| `PrefixTuner` | `nnx.peft` | Per-layer K/V prefix injection into a frozen `TransformerNN`. |
| `save_prefix_weights` | `nnx.peft` | Persist prefix K/V tensors. |
| `load_prefix_weights` | `nnx.peft` | Load prefix tensors into a `PrefixTuner`. |
| `PromptTuner` | `nnx.peft` | Soft-prompt embeddings prepended to input of a frozen `TransformerNN`. |
| `save_prompt_weights` | `nnx.peft` | Persist the soft-prompt tensor. |
| `load_prompt_weights` | `nnx.peft` | Load the soft-prompt tensor into a `PromptTuner`. |

## See also

- [[Fine-Tuning]] — layer freezing, external weight loading, per-group LRs
- [[Language-Modeling]] — `TransformerNN`, `GenerativeNNModel` (targets for PrefixTuner / PromptTuner)
- [[DPO]] — preference-pair fine-tuning (LoRA-DPO is the obvious next step)
- [API reference](https://thekaveh.github.io/NNx/api/) · [source](https://github.com/thekaveh/NNx/blob/main/src/nnx/peft/)
