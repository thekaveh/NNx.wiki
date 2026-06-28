<!-- source: src/nnx/generation/, docs/lm.md §5 -->

# Text Generation

`nnx.generation` is the autoregressive sampling subsystem used by `GenerativeNNModel.generate()`. It implements a **LogitsProcessor chain** — a composable pipeline that transforms raw model logits before each token is drawn — and the single-token sampler that closes the loop. The design mirrors HuggingFace Transformers' `LogitsProcessorList` so the caller composes processors in the order they want them applied, while the model only needs to plug the chain into its generation loop.

The module is installed as part of `thekaveh-nnx[lm]` (the language-modeling extra) and is also available in a plain `pip install thekaveh-nnx` for use with any PyTorch model.

## The LogitsProcessor protocol

`LogitsProcessor` is a `typing.Protocol`. Any callable with signature

```python
def __call__(self, logits: torch.Tensor, token_history: list[int]) -> torch.Tensor: ...
```

qualifies. Processors that do not need the history (temperature, top-k, top-p) simply ignore the second argument.

## Built-in processors

### `TemperatureScaling`

Divides logits by `temperature` before sampling. `temperature=0` is a special case: the chain reduces to greedy decoding by mapping the argmax position to `+inf` and everything else to `-inf`, ensuring deterministic output without branching downstream.

```python
from nnx.generation import TemperatureScaling
proc = TemperatureScaling(temperature=0.8)
```

### `TopKFilter`

Keeps the top-`k` logits per row and sets the rest to `-inf`. A value of `top_k=40` is the classic GPT-2 default.

```python
from nnx.generation import TopKFilter
proc = TopKFilter(top_k=40)
```

### `TopPFilter`

Nucleus sampling: keeps the smallest set of tokens whose cumulative softmax probability reaches `top_p`. The token that pushes the cumulative mass over the threshold is itself kept (shift-by-one). Edge case: if a single token already exceeds `top_p`, only that token is retained.

```python
from nnx.generation import TopPFilter
proc = TopPFilter(top_p=0.9)
```

### `RepetitionPenalty`

Penalizes previously-seen tokens (HuggingFace-style):
- Positive logits for seen tokens are **divided** by the penalty (decreases mass).
- Negative logits for seen tokens are **multiplied** by the penalty (increases magnitude → further decreases relative mass after softmax).

A penalty of `1.0` is a no-op.

```python
from nnx.generation import RepetitionPenalty
proc = RepetitionPenalty(penalty=1.2)
```

## `apply_chain`

Run a list of `LogitsProcessor` instances in order. No-op when `processors` is empty.

```python
from nnx.generation import apply_chain

logits_out = apply_chain(
    logits,
    token_history=token_ids_so_far,
    processors=[RepetitionPenalty(1.1), TopKFilter(50), TemperatureScaling(0.8)],
)
```

## `LogitsChain`

Frozen dataclass wrapper around `list[LogitsProcessor]`. Holds the ordered processor list and exposes a single `.apply(logits, token_history)` entry point. Pass a `LogitsChain` to `GenerativeNNModel.generate(logits_chain=...)` to override the inline kwarg construction.

```python
from nnx.generation import LogitsChain

chain = LogitsChain(processors=[RepetitionPenalty(1.1), TopKFilter(50), TemperatureScaling(0.8)])
logits_out = chain.apply(logits, token_history=[...])
```

## `LogitsChainBuilder`

Fluent builder for `LogitsChain`. The canonical way to compose a chain: call `.build()` regardless of method-call order — the builder always emits processors in NNx's canonical order:

```
RepetitionPenalty → TopKFilter → TopPFilter → TemperatureScaling
```

`TemperatureScaling` is deliberately last so the `temperature=0` greedy `±inf` argmax markers are not re-filtered. Custom processors added via `.custom(proc)` append after `TemperatureScaling` in the order they were added.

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
```

Reach via `LogitsChain.builder()` (classmethod). The builder methods:

| Method | Adds processor |
|---|---|
| `.repetition_penalty(penalty: float)` | `RepetitionPenalty` |
| `.top_k(k: int)` | `TopKFilter` |
| `.top_p(p: float)` | `TopPFilter` |
| `.temperature(t: float)` | `TemperatureScaling` |
| `.custom(processor: LogitsProcessor)` | User-supplied processor (appended post-canonical) |
| `.build()` | Returns `LogitsChain` |

## `sample_next_token`

Draw one token id from `softmax(logits)`. Accepts an optional `torch.Generator` for reproducible seeded sampling.

```python
from nnx.generation import sample_next_token
import torch

gen = torch.Generator().manual_seed(42)
token_id = sample_next_token(logits, generator=gen)
```

Signature:

```python
sample_next_token(
    logits: torch.Tensor,          # shape (1, vocab)
    *,
    generator: torch.Generator | None = None,
) -> int
```

Handles degenerate cases gracefully: greedy short-circuit when `+inf` appears (temperature=0 path), argmax fallback when all logits are `-inf` after top-k/top-p collapse, and NaN-in-probabilities fallback to argmax on the original logits.

## Putting it together

```python
from nnx import GenerativeNNModel, LogitsChain

# model is a trained GenerativeNNModel with a loaded tokenizer.

# Option A: inline kwargs (most common)
text = model.generate(
    prompt="once upon a time",
    max_new_tokens=64,
    temperature=0.8,
    top_k=40,
    repetition_penalty=1.1,
    seed=42,
)

# Option B: explicit LogitsChain (for custom processors or precise control)
chain = (
    LogitsChain.builder()
    .repetition_penalty(1.1)
    .top_k(40)
    .temperature(0.8)
    .build()
)
text = model.generate(prompt="once upon a time", max_new_tokens=64, logits_chain=chain)
```

When `logits_chain=None` (the default), `generate()` constructs the chain from the inline kwargs — the explicit chain path is purely opt-in.

## Reference

| Symbol | Kind | Notes |
|---|---|---|
| `LogitsProcessor` | Protocol | `(logits, token_history) -> logits`; any matching callable qualifies. |
| `TemperatureScaling` | Processor class | Divides by `temperature`; `T=0` → greedy via `±inf` markers. |
| `TopKFilter` | Processor class | Keeps top-`k` logits, masks the rest to `-inf`. |
| `TopPFilter` | Processor class | Nucleus sampling; keeps cumulative probability mass ≥ `top_p`. |
| `RepetitionPenalty` | Processor class | HF-style sign-aware penalty on seen tokens; `1.0` = no-op. |
| `apply_chain` | Function | Apply a list of processors in order. |
| `LogitsChain` | Frozen dataclass | Typed ordered processor list; `.apply(logits, token_history)`. |
| `LogitsChainBuilder` | Builder class | Fluent builder; reach via `LogitsChain.builder()`. |
| `sample_next_token` | Function | Draw one token from `softmax(logits)` with optional seeded generator. |

## See also

- [[Language-Modeling]] · [[HuggingFace-Hub]] · [[GGUF-and-Ollama]]
- [API reference](https://thekaveh.github.io/NNx/api/) · [source: `src/nnx/generation/`](https://github.com/thekaveh/NNx/blob/main/src/nnx/generation/)
