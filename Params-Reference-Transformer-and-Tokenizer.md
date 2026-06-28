<!-- source: src/nnx/nn/params/nn_transformer_params.py, src/nnx/nn/params/nn_tokenizer_params.py -->

# Params Reference — Transformer and Tokenizer

Field-complete reference for `NNTransformerParams` and `NNTokenizerParams` — the language-modeling configuration layer. Requires `pip install "thekaveh-nnx[lm]"`.

---

## NNTransformerParams

`NNTransformerParams` is a frozen dataclass that subclasses `NNParams` and adds the transformer-specific architectural knobs for `TransformerNN` (a decoder-only LM with RMSNorm + RoPE + SwiGLU + tied embeddings + KV-cache). The LM convention is `input_dim = output_dim = vocab_size`; the table below covers **all** fields including the inherited `NNParams` fields.

The fluent builder (`NNTransformerParams.builder()`) is the recommended construction path — it enforces `n_heads` is set and that `d_model % n_heads == 0` in a readable chain. Direct construction works too and fails fast on invalid configs.

```python
from nnx import NNTransformerParams

# Small LM: 6 layers, 256 d_model, 4 heads, 2 048-token context
params = NNTransformerParams(
    vocab_size=8192,
    n_layers=6,
    d_model=256,
    n_heads=4,
    max_seq_len=2048,
    input_dim=8192,
    output_dim=8192,
    dropout_prob=0.1,
)

# Via the fluent builder (recommended)
params = (
    NNTransformerParams.builder()
    .vocab(8192)
    .layers(n=6, heads=4, d_model=256)
    .context(max_seq_len=2048)
    .dropout(attn=0.1, resid=0.1)
    .build()
)
```

### Fields

Fields inherited from `NNParams` are listed first; transformer-specific fields follow.

#### Inherited from NNParams

| Field | Type | Default | Meaning |
|---|---|---|---|
| `input_dim` | `int` | — | For the LM path, set to `vocab_size`. Must be > 0. |
| `output_dim` | `int` | — | For the LM path, set to `vocab_size`. Must be > 0. |
| `dropout_prob` | `float` | — | General dropout probability. Applied in `TransformerNN` residual paths. Must be in `[0.0, 1.0]`. |
| `n_heads` | `Optional[int]` | `None` | **Required for `NNTransformerParams`** — must be > 0 and must divide `d_model` evenly. Omitted from `state()` is not valid here; it is always set. |
| `activation` | `Optional[Activations]` | `Activations.LEAKY_RELU` | Inherited from `NNParams`; not used by `TransformerNN` (which uses SwiGLU hardcoded). Included for `state()` round-trip compatibility. |
| `hidden_dims` | `Optional[list[int]]` | `None` | Inherited; not used by `TransformerNN`. Set to `None` for all LM configs. |
| `_dims` | `Optional[list[int]]` | *(computed)* | Internal: resolved `[input_dim, *hidden_dims, output_dim]`. Set by `NNParams.__post_init__`. Access via `params.dims`. |

#### Transformer-specific

| Field | Type | Default | Meaning |
|---|---|---|---|
| `vocab_size` | `int` | — | Vocabulary size. Must be > 0. Sets the embedding table and (when `tie_embeddings=True`) the output projection. |
| `n_layers` | `int` | — | Number of transformer decoder blocks. Must be > 0. `n_layers=0` is rejected by `__post_init__` (it would yield an embed→norm→head with no attention layers). |
| `d_model` | `int` | — | Model dimension (embedding size). Must be > 0 **and** divisible by `n_heads`. `d_model=0` would yield `head_dim=0` — rejected before the divisibility check. |
| `max_seq_len` | `int` | — | Maximum context length in tokens. Must be > 0. Sets the RoPE frequency table and the KV-cache buffer size. |
| `ffn_mult` | `int` | `4` | FFN hidden width = `d_model × ffn_mult`. Must be > 0. Omitted from `state()` when `4`. |
| `rope_base` | `float` | `10000.0` | RoPE frequency base. Larger values extend effective context (e.g., LLaMA-3 uses 500 000). Omitted from `state()` when `10000.0`. |
| `tie_embeddings` | `bool` | `True` | When `True`, the output projection shares weights with the input embedding table (standard for decoder-only LMs). Omitted from `state()` when `True`. |
| `attn_dropout` | `float` | `0.0` | Dropout probability applied inside `scaled_dot_product_attention`. Must be in `[0.0, 1.0]`. Omitted from `state()` when `0.0`. |
| `resid_dropout` | `float` | `0.0` | Dropout probability applied to the residual stream after each sub-layer. Must be in `[0.0, 1.0]`. Omitted from `state()` when `0.0`. |

### Validation (`__post_init__`)

Runs `NNParams.__post_init__` first, then:

- `n_heads` must be set and `> 0`
- `vocab_size`, `n_layers`, `d_model`, `max_seq_len`, `ffn_mult` must each be `> 0` (checked before divisibility so `d_model=0` can't self-mask)
- `0.0 <= attn_dropout <= 1.0`
- `0.0 <= resid_dropout <= 1.0`
- `d_model % n_heads == 0`

---

## NNTokenizerParams

`NNTokenizerParams` wraps a HuggingFace Rust BPE tokenizer (`tokenizers.Tokenizer`) alongside its on-disk path. It implements the standard NNx `state()` / `from_state()` contract: `state()` emits only `{"path": "..."}` so the run.yaml stays compact; `from_state()` reloads the tokenizer from disk.

The typical workflow is: train a BPE tokenizer with `nnx.train_bpe(...)`, then call `NNTokenizerParams.of(tk, path="runs/tok.json")` to wrap it and persist to disk atomically. Load via `NNTokenizerParams.from_state({"path": "runs/tok.json"})`.

```python
from nnx import train_bpe, NNTokenizerParams

# Train a BPE tokenizer on in-memory texts
tk = train_bpe(
    texts=["hello world", "foo bar baz"],
    vocab_size=512,
    special_tokens=["<unk>", "<pad>", "<bos>", "<eos>"],
)

# Wrap + persist atomically
tok_params = NNTokenizerParams.of(tk, path="runs/tok.json")

# Encode / decode
ids = tok_params.encode("hello world")
text = tok_params.decode(ids)
print(tok_params.vocab_size)  # actual vocab size after BPE merges
```

### Fields

| Field | Type | Default | Meaning |
|---|---|---|---|
| `path` | `str` | — | Path to the `tokenizer.json` file on disk. Written by `NNTokenizerParams.of()`; read by `from_state()`. |
| `tokenizer` | `object` | — | Live `tokenizers.Tokenizer` instance. Excluded from `repr` to keep str output compact. Not serialized — only `path` travels in `run.yaml`. |

### Validation

No `__post_init__` guards. Construction fails naturally if the `tokenizers` package is absent (raises `ImportError` with install hint).

### Key helpers

| Method / property | Returns | Description |
|---|---|---|
| `NNTokenizerParams.of(tokenizer, path)` | `NNTokenizerParams` | Write `tokenizer.json` atomically and wrap. |
| `NNTokenizerParams.from_state(state)` | `NNTokenizerParams` | Load from `{"path": "..."}` dict. |
| `tok_params.vocab_size` | `int` | Actual vocab size after BPE training. |
| `tok_params.encode(text)` | `list[int]` | Encode a string to token IDs. |
| `tok_params.decode(ids, skip_special_tokens=True)` | `str` | Decode token IDs back to text. |

---

## See also

- [[Language-Modeling]] · [[Text-Generation]] · [[Params-Reference-Core]] · [[Fluent-Builders]]
- [API reference](https://thekaveh.github.io/NNx/api/) · [source: nn_transformer_params.py](https://github.com/thekaveh/NNx/blob/main/src/nnx/nn/params/nn_transformer_params.py) · [source: nn_tokenizer_params.py](https://github.com/thekaveh/NNx/blob/main/src/nnx/nn/params/nn_tokenizer_params.py)
