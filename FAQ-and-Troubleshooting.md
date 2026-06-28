<!-- source: new — synthesized from README.md, CONTRIBUTING.md, src/nnx/, and codebase behavior -->

# FAQ and Troubleshooting

Common questions and their accurate answers, organized by topic.

---

## Installation and extras

**Q: How do I install NNx?**

```bash
pip install thekaveh-nnx
```

The core install covers the training loop, checkpointing, PEFT, pruning, surgery, diffusion, GNN, and quantization. Optional subsystems are gated behind extras:

```bash
pip install "thekaveh-nnx[lm]"          # Language modeling: TransformerNN, tokenizer, generate()
pip install "thekaveh-nnx[onnx]"        # ONNX export
pip install "thekaveh-nnx[quantize]"    # PTQ / QAT (torchao)
pip install "thekaveh-nnx[onnx-dynamo]" # QAT dynamo export path
pip install "thekaveh-nnx[embeddings]"  # Contrastive embeddings + FAISS
pip install "thekaveh-nnx[gguf-write]"  # GGUF model export
pip install "thekaveh-nnx[viz]"         # Captum XAI attribution
pip install "thekaveh-nnx[docs]"        # Documentation build
pip install "thekaveh-nnx[dev]"         # Development: all of the above + pytest + ruff + etc.
```

**Q: I get `ImportError: No module named 'tiktoken'` (or `faiss`, `captum`, etc.). What do I install?**

Install the matching optional extra for the subsystem you're using. The error message from NNx will tell you exactly which extra to install — it will look like:

```
ImportError: ... pip install "thekaveh-nnx[lm]"
```

Always lead with the extras install. If you're working from a git checkout, see [CONTRIBUTING.md §1](https://github.com/thekaveh/NNx/blob/main/CONTRIBUTING.md#1-getting-set-up) for the editable dev install (`pip install -e ".[dev]"`), but never use the editable form from end-user code or documentation.

---

## Device selection

**Q: How does `Devices.get()` choose a device?**

`Devices.get()` probes hardware in priority order: **MPS (Apple Silicon) > CUDA > CPU**. It returns the first available:

```python
from nnx import Devices, NNModelParams, Nets, Losses

# Auto-detect: picks MPS on Apple M-series, CUDA if available, otherwise CPU
params = NNModelParams(net=Nets.FEED_FWD, device=Devices.get(), loss=Losses.CROSS_ENTROPY)
```

The source in `src/nnx/nn/enum/devices.py`:

```python
@staticmethod
def get() -> Devices:
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return Devices.MPS
    elif torch.cuda.is_available():
        return Devices.CUDA
    else:
        return Devices.CPU
```

**Q: Are there MPS- or CUDA-specific caveats?**

- **MPS (Apple Silicon):** MPS is fully supported for training and inference. `mixed_precision=True` is a silent no-op on MPS (it only activates on CUDA).
- **CUDA:** `mixed_precision=True` enables `torch.cuda.amp.autocast` for AMP training on CUDA.
- **CPU:** All examples in `examples/` are designed to run on CPU. KV-cache (`GenerativeNNModel.generate()`) gives a typical ≥1.2× speedup on CPU at 128 tokens, up to ≈1.9× on an unloaded CPU.

---

## Run IDs and reproducibility

**Q: Why did my `run.id` change after I updated NNx?**

`run.id` is the MD5 of `state()` — the serialized dict of all non-default params fields. It changes only when:

1. A params field you are using **changed its default** (so your previously-omitted value now appears in `state()`), or
2. A new mandatory field was added to a params dataclass without a default.

By design, NNx's **omit-when-default rule** ensures that adding a new *optional* field with a default value does NOT shift your `run.id`. New fields only appear in `state()` when set to a non-default value. This is enforced by regression tests for every new params field.

**Q: I loaded a run from disk and the `run.id` doesn't match what I expected. What happened?**

If you set a previously-defaulted field to a non-default value, it now appears in `state()`, so the hash shifts. This is expected behavior — your configuration genuinely changed. If you need to resume a previous run, either restore the original params (including not setting that field) or pass `resume_from_run_id=<old_id>` explicitly.

---

## ImportError for optional extras

**Q: I see `ImportError` inside an NNx module. How do I fix it?**

Install the matching extra:

```bash
pip install "thekaveh-nnx[<extra>]"
```

For example, if `nnx.lm` raises `ImportError` about a missing tokenizer dependency:

```bash
pip install "thekaveh-nnx[lm]"
```

Do not use `pip install -e '.[lm]'` — that is only for contributors working from a git checkout (see [CONTRIBUTING.md](https://github.com/thekaveh/NNx/blob/main/CONTRIBUTING.md)).

---

## Warm-resume scope

**Q: Can I warm-resume training after a crash or `KeyboardInterrupt`?**

Yes, for the supervised `NNModel.train()` path. NNx writes checkpoints incrementally after every epoch under `runs/<run.id>/`. To resume from the last checkpoint with optimizer state:

```python
run = model.train(
    params=NNTrainParams(
        n_epochs=5,
        train_loader=loader,
        resume_from_run_id=previous_run.id,
        resume_from_checkpoint="last",   # or "best"
    ),
)
```

Optimizer state is preserved via a `.opt.pt` sidecar file saved alongside each checkpoint.

**Q: Does warm-resume work with the multi-optimizer `Trainer`?**

Not yet. `nnx.trainer.Trainer` (used for GAN / actor-critic / multi-optimizer setups) does not currently ship per-optimizer `.opt.<name>.pt` sidecars. Warm-resume for `Trainer` is a planned follow-up. For now, `Trainer` training restarts from scratch on each run.

---

## Common errors

**Q: `ModuleNotFoundError: No module named 'nnx'` — but I just installed it.**

Check which Python environment is active. If you have multiple environments (conda, venv, pyenv), `pip install` may have installed into a different one than the Python your script is using. Verify with:

```bash
python -c "import nnx; print(nnx.__file__)"
```

**Q: My test imports `nnx` but picks up the wrong version.**

If you have a sibling editable install (e.g., `ml-lab`) that also installs `nnx`, it may shadow your current checkout. Always verify the install path as above and reinstall if needed (contributors / editable-checkout only):

```bash
pip install -e .
```

**Q: `ruff` fails on my new code.**

Run `ruff check --fix src/ tests/ examples/` followed by `ruff format src/ tests/ examples/`. The pre-commit hook handles both automatically if installed. See [[Contributing]] for the full setup.

---

## See also

- [[Installation]] — install command, Python version support, extras overview
- [[Persistence-Runs-and-Checkpoints]] — `run.id` hashing, checkpoint tags, warm-resume details
- [[Params-and-Back-Compat]] — omit-when-default rule and state() contract
- [[Contributing]] — developer setup and test policy
