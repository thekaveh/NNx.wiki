<!-- source: docs/gguf.md -->

# GGUF and Ollama

NNx ships a writer for [GGUF](https://github.com/ggerganov/ggml/blob/master/docs/gguf.md) — the on-disk format consumed by llama.cpp, Ollama, LM Studio, and the broader llama.cpp-derived inference ecosystem. The handoff in one line:

> **Train in NNx, serve via llama.cpp / Ollama** — export the `TransformerNN` to a `.gguf`, optionally bundle it with a Modelfile, and `ollama create` registers the model locally.

This is a one-way handoff (NNx → GGUF). The reverse direction is not covered — every other Python tool also writes GGUF; nothing reads it back into a training framework.

## Install

The writer is opt-in — install the `gguf-write` extra to get the upstream `gguf` package:

```bash
pip install "thekaveh-nnx[gguf-write]"
```

This adds `gguf>=0.19.0`, the same Python writer every other GGUF producer uses, so the artifact is byte-compatible with every GGUF reader in the ecosystem.

## Public surface (`nnx.interop`)

| Symbol | Notes |
|---|---|
| `write_gguf` | Write a `.gguf` from a `TransformerNN` + tokenizer. F16 / F32 / BF16 directly; sub-F16 needs `llama-quantize`. |
| `export_ollama_modelfile` | Emit a directory containing `model.gguf` + `Modelfile` ready for `ollama create`. |

## Writing a GGUF file

```python
from nnx.interop import write_gguf

# `net` is a trained TransformerNN; `tokenizer` is the matching NNTokenizerParams.
write_gguf(net, tokenizer, "out/model.gguf")  # F16 by default
```

That is the whole API. `write_gguf` packs both the tensor weights and the tokenizer into a single `.gguf`. It emits tensor names (`token_embd.weight`, `blk.{i}.attn_q.weight`, ...) and GGUF metadata (`context_length`, `block_count`, `embedding_length`, `feed_forward_length`, `head_count`, `rope_freq_base`, ...) under llama.cpp's canonical key namespace.

The fused-QKV projection in `TransformerNN.attn.w_qkv` is split into three tensors (`attn_q`, `attn_k`, `attn_v`) on write so that llama.cpp's reader sees the layout it expects.

## Quantization

| Label | Path |
|---|---|
| `F32` / `F16` / `BF16` | Pure-Python via `gguf` directly. Pass `quantization="F16"` (default) to `write_gguf`. |
| `Q8_0` / `Q6_K` / `Q5_K_M` / `Q4_K_M` / `Q4_0` / `IQ4_XS` / … | Two-step: write F16 in NNx, then run the C++ `llama-quantize` binary. |

NNx deliberately does not shell out to `llama-quantize` automatically — the binary's path varies by install layout (Homebrew, `pip install llama-cpp-python`, source build) and silently swallowing a quantization failure is worse than asking the user to run one command.

### `llama-quantize` recipe

```bash
# Step 1: NNx writes F16
python - <<'EOF'
from nnx.interop import write_gguf
# net, tok loaded from your training run
write_gguf(net, tok, "out/model.gguf")
EOF

# Step 2: quantize with llama-quantize (shipped by llama-cpp-python)
pip install llama-cpp-python
llama-quantize out/model.gguf out/model.Q4_K_M.gguf Q4_K_M
```

If you pass `write_gguf(..., quantization="Q4_K_M")` directly it raises `ImportError` with the recipe in the message.

## Architecture tag

By default `write_gguf` stamps `general.architecture = "nnx_transformer"`. This is readable by patched / forked llama.cpp builds and by any inference stack that reflects on metadata rather than hard-coding the arch name.

For stock llama.cpp readers, the NNx tensor layout (RMSNorm + RoPE + SwiGLU + tied embeddings + per-head RoPE rotation) matches the LLaMA family closely enough that you can pass `architecture="llama"`:

```python
write_gguf(net, tok, "out/model.gguf", architecture="llama")
```

Verify against your target reader version before deploying — small divergences (e.g. RMS-norm epsilon) can show up as numerical drift even when tensor shapes match.

## Ollama bundles

`export_ollama_modelfile` produces a directory ready for `ollama create`:

```python
from nnx.interop import export_ollama_modelfile

export_ollama_modelfile(
    net,
    tokenizer,
    out_dir="out/ollama_bundle",
    system="You are a tiny storytelling model.",
    parameters={
        "temperature": 0.8,
        "top_k": 40,
        "top_p": 0.95,
        "stop": ["<eos>"],          # list -> repeated PARAMETER stop lines
    },
    template="{{ .Prompt }}",       # optional Go-template chat layout
)
```

Layout produced:

```
out/ollama_bundle/
  model.gguf
  Modelfile
  tokenizer.json     # (only if saved via NNTokenizerParams.of(path=...), as examples/18 does)
```

The generated `Modelfile`:

```
FROM ./model.gguf
PARAMETER temperature 0.8
PARAMETER top_k 40
PARAMETER top_p 0.95
PARAMETER stop <eos>
TEMPLATE """{{ .Prompt }}"""
SYSTEM """You are a tiny storytelling model."""
```

Then register and run locally:

```bash
cd out/ollama_bundle
ollama create my-nnx-model -f Modelfile
ollama run my-nnx-model
```

## End-to-end examples

| Example | Demonstrates |
|---|---|
| [`examples/17_export_transformer_to_gguf.py`](https://github.com/thekaveh/NNx/blob/main/examples/17_export_transformer_to_gguf.py) | Build TransformerNN → write F16 GGUF → round-trip via `gguf.GGUFReader`. |
| [`examples/18_publish_to_ollama.py`](https://github.com/thekaveh/NNx/blob/main/examples/18_publish_to_ollama.py) | Bundle GGUF + Modelfile + parameters for `ollama create`. |

## Scope

The writer covers `TransformerNN` (NNx's decoder-only LM). Other architectures (FeedFwd, GNNs, diffusion nets) are not applicable — GGUF is a llama.cpp-family format. Bigger models work as long as the tensor layout stays the same (multi-head causal attention, RMSNorm, SwiGLU, RoPE, tied embeddings).

## See also

- [[Language-Modeling]] · [[HuggingFace-Hub]] · [[Text-Generation]]
- [API reference](https://thekaveh.github.io/NNx/api/) · [source: `src/nnx/interop/`](https://github.com/thekaveh/NNx/blob/main/src/nnx/interop/)
