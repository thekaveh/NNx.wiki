<!-- source: docs/lm.md -->

# Language Modeling

NNx ships a TinyStories-class decoder-only Transformer for autoregressive language modeling experiments. The architecture follows LLaMA/Mistral conventions — byte-pair encoded tokenization, RoPE positional encoding, SwiGLU FFN, RMSNorm, and tied input/output embeddings — and pairs with an autoregressive `generate()` that supports greedy decoding, top-k, nucleus (top-p), and repetition-penalty sampling. Training is CPU-friendly and sized for sub-30-minute laptop runs.

This is intentionally **not** a production LLM stack. There is no FlashAttention v3, tensor parallelism, or multi-GPU sharding. The goal is "train end-to-end on a laptop, end up with a model whose architecture matches what GGUF / HF Hub / Ollama expect."

## Install

The LM path is opt-in — install the `[lm]` extra to get the HF tokenizer and datasets libraries:

```bash
pip install "thekaveh-nnx[lm]"
```

This adds `tokenizers>=0.20` (the HF Rust BPE/WordPiece tokenizer) and `datasets>=2.20` (needed by the TinyStories example for downloading data; the rest of the LM path works without it).

## Quickstart

```python
import torch
from nnx import (
    Devices, Losses, Nets, NNModelParams, NNTransformerParams,
    NNTokenizerParams, GenerativeNNModel, set_seed, train_bpe,
)

# 1. Train a tiny BPE tokenizer.
corpus = ["the quick brown fox", "the lazy dog", "once upon a time"]
tk = train_bpe(files=None, texts=corpus, vocab_size=128,
               special_tokens=["<unk>", "<pad>", "<bos>", "<eos>"])
tokenizer = NNTokenizerParams.of(tokenizer=tk, path="artifacts/tok.json")

# 2. Build the model.
net_params = NNTransformerParams(
    input_dim=tokenizer.vocab_size,
    output_dim=tokenizer.vocab_size,
    dropout_prob=0.0,
    vocab_size=tokenizer.vocab_size,
    n_layers=4, n_heads=4, d_model=128,
    ffn_mult=4, max_seq_len=64,
)
model_params = NNModelParams(net=Nets.TRANSFORMER, device=Devices.CPU,
                             loss=Losses.CROSS_ENTROPY)
model = GenerativeNNModel(net_params=net_params, params=model_params,
                          tokenizer=tokenizer)

# 3. Train — pass a custom next-token loss step (see examples/11_tinystories_lm.py).
# ...

# 4. Generate text.
out = model.generate(
    prompt="once upon a time",
    max_new_tokens=32,
    temperature=0.8,
    top_k=20,
    seed=42,        # reproducible sampling
)
print(out)
```

**Builder alternative** — `NNTransformerParams.builder()` hides the dead parent-class kwargs (`hidden_dims`, `activation`, `dropout_prob`) and enforces `d_model % n_heads == 0` at `.layers()` call-time:

```python
net_params = (
    NNTransformerParams.builder()
    .vocab(tokenizer.vocab_size)
    .layers(n=4, heads=4, d_model=128)
    .context(max_seq_len=64)
    .build()
)
```

Both paths produce identical `NNTransformerParams` instances and round-trip through `state()` / `from_state()` interchangeably.

## Sampling modes

### Greedy (deterministic)

```python
model.generate(prompt="...", temperature=0.0)
```

`temperature=0` short-circuits to argmax. Two calls with the same prompt produce identical output — this is the regression-test contract.

### Top-k sampling

```python
model.generate(prompt="...", temperature=0.8, top_k=40)
```

`top_k=40` is the original GPT-2 default. Smaller values (≤ 10) give more focused, less creative output.

### Nucleus (top-p) sampling

```python
model.generate(prompt="...", temperature=1.0, top_p=0.9)
```

Top-p adaptively shrinks the candidate set per token. Combine `top_k` + `top_p` to layer both filters (top-k applied first, then top-p over what remains).

### Repetition penalty

```python
model.generate(prompt="...", repetition_penalty=1.2)
```

Divides positive logits of seen tokens by the penalty factor; multiplies negative logits so relative mass still drops. A penalty of 1.0 (the default) is a no-op.

### Reproducible sampling

```python
out1 = model.generate(prompt="x", temperature=1.0, top_k=20, seed=42)
out2 = model.generate(prompt="x", temperature=1.0, top_k=20, seed=42)
assert out1 == out2
```

The `seed` kwarg constructs a `torch.Generator` pinned to the model's device.

## Power-user decoding: `LogitsChain`

For custom logit processors (logit-bias for forbidden tokens, forced-decoder patterns, domain-specific transformations), build a `LogitsChain` and pass it via `generate(logits_chain=...)`. The chain bypasses the inline construction from `temperature` / `top_k` / `top_p` / `repetition_penalty` kwargs:

```python
from nnx import LogitsChain

chain = (
    LogitsChain.builder()
    .repetition_penalty(1.1)
    .top_k(50)
    .top_p(0.9)
    .temperature(0.8)
    .build()
)
text = model.generate(prompt="Once upon", max_new_tokens=64, logits_chain=chain)
```

The builder enforces NNx's canonical order (`RepetitionPenalty → TopKFilter → TopPFilter → TemperatureScaling`) regardless of call order. See [[Text-Generation]] for the full `LogitsChain` / `LogitsChainBuilder` API.

## KV-cache acceleration

`GenerativeNNModel.generate` defaults `use_cache=True`. It runs a single prefill pass through `forward_with_cache`, then decodes token-by-token incrementally — ≈1.9× speedup at 128 tokens on CPU. The gap widens on longer contexts and on GPU, up to `max_seq_len`. Once generation slides past the window, the cache is rebuilt each step for RoPE-position correctness and the cost converges to the full-recompute path.

## How it composes with the rest of NNx

- **Custom `train_step_fn`** — `GenerativeNNModel` does not ship a built-in LM training step. Write a next-token loss step and pass it via `NNModel.train(train_step_fn=...)`. See [`examples/11_tinystories_lm.py`](https://github.com/thekaveh/NNx/blob/main/examples/11_tinystories_lm.py).
- **`NNRun` persistence** — TRANSFORMER runs hash the same way as any other run. The omit-when-default invariant on `NNTransformerParams` keeps existing `run.id` values stable as knobs are added.
- **PEFT** — `nnx.apply_lora_to(model.net, ...)` works on the `TransformerNN`'s `nn.Linear` projections. See [[PEFT]].
- **Export** — Write a trained `TransformerNN` to GGUF and bundle it for Ollama. See [[GGUF-and-Ollama]].

## Reference

### `TransformerNN`

`nn.Module` — decoder-only stack: token embed + N transformer blocks + final RMSNorm + tied LM head. Dispatched via `Nets.TRANSFORMER` in `NNModelParams`.

### `NNTransformerParams`

Frozen dataclass (subclass of `NNParams`). Fields:

| Field | Type | Default | Notes |
|---|---|---|---|
| `vocab_size` | `int` | — | Vocabulary size; must equal `input_dim` / `output_dim` for tied embeddings. |
| `n_layers` | `int` | — | Number of transformer blocks. |
| `n_heads` | `int` | — | Attention heads. Must divide `d_model`. |
| `d_model` | `int` | — | Embedding / residual stream dimension. |
| `ffn_mult` | `int` | `4` | SwiGLU hidden-dim multiplier over `d_model`. |
| `max_seq_len` | `int` | `512` | Maximum sequence length for RoPE. |
| `rope_base` | `int` | `10000` | RoPE frequency base. |
| `tie_embeddings` | `bool` | `True` | Share input embedding and LM-head weights. |
| `attn_dropout` | `float` | `0.0` | Dropout on attention weights. |
| `resid_dropout` | `float` | `0.0` | Dropout on residual stream. |

All optional fields omit themselves from `state()` when at default (the omit-when-default invariant).

### `NNTokenizerParams`

Wraps `tokenizers.Tokenizer`. `state()` returns `{"path": "<tokenizer.json>"}`. Available when `thekaveh-nnx[lm]` is installed. Create via `NNTokenizerParams.of(tokenizer=tk, path="...")`.

### `train_bpe`

```python
train_bpe(files=None, texts=corpus, vocab_size=128, special_tokens=[...])
```

Quick BPE training helper (Whitespace pre-tokenizer + BPE + BpeTrainer). Pass either file paths via `files=` or raw strings via `texts=`. Returns a `tokenizers.Tokenizer`.

### `GenerativeNNModel`

`NNModel` subclass that adds:

```python
generate(
    prompt: str,
    max_new_tokens: int = 100,
    temperature: float = 1.0,
    top_k: int | None = None,
    top_p: float | None = None,
    repetition_penalty: float = 1.0,
    stop: list[str] | None = None,
    seed: int | None = None,
    use_cache: bool = True,
    logits_chain: LogitsChain | None = None,
) -> str
```

### `NNTransformerParamsBuilder`

Fluent variant-gated builder for `NNTransformerParams`. Reach via `NNTransformerParams.builder()`. Key methods: `.vocab(size)`, `.layers(n, heads, d_model)`, `.context(max_seq_len)`, `.build()`.

### `LogitsChain` / `LogitsChainBuilder`

See [[Text-Generation]].

## Scope

The LM path covers decoder-only architecture, HF tokenizer integration, autoregressive `generate()`, and KV-cache acceleration. Out of scope: multi-GPU training, FlashAttention v3, tensor parallelism, production-scale RLHF/PPO.

## See also

- [[Text-Generation]] · [[GGUF-and-Ollama]] · [[PEFT]] · [[DPO]]
- [`examples/11_tinystories_lm.py`](https://github.com/thekaveh/NNx/blob/main/examples/11_tinystories_lm.py)
- [API reference](https://thekaveh.github.io/NNx/api/) · [source: `src/nnx/lm/`](https://github.com/thekaveh/NNx/blob/main/src/nnx/)
