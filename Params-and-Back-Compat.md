<!-- source: docs/concepts.md §2, §4, CONTRIBUTING.md §3 §8, tests/test_params_round_trip.py -->

# Params and Back-Compat

Every configuration object in NNx is a **frozen, kw-only, slotted dataclass** with a `state()` / `from_state()` pair. These two methods are the persistence contract that governs on-disk run directories, `run.id` hashes, and the library's strict back-compat promise for existing notebook consumers. This page explains the contract, the omit-when-default invariant that enforces it, and the md5-hashing scheme that ties params to disk.

## state() and from_state()

Every params class (and `NNRun`) supports a round-trip:

```python
obj == ParamsClass.from_state(obj.state())
```

`state()` returns a plain `dict` — no `torch.Tensor` values, no Python objects, only JSON-serialisable scalars and nested dicts/lists. `from_state(d)` re-creates the dataclass from that dict. The pair is used in:

- `NNRun.save()` → writes `runs/<id>/run.yaml` via `yaml.safe_dump(run.state(), sort_keys=True)`
- `NNRun.load(id)` → reads `run.yaml` and calls `NNRun.from_state(yaml.safe_load(...))`
- Any checkpoint's identity (`run.id`) is derived from `state()` — see [md5 hashing](#runid-and-md5-hashing) below

The contract is enforced by `tests/test_params_round_trip.py`: every params class in the library has a `test_<class>_round_trips` test that checks `from_state(state()) == original`.

### Params classes with state() / from_state()

| Class | Notes |
|-------|-------|
| `NNParams` | Network shape |
| `NNModelParams` | Model device + loss + net kind + mixed precision |
| `NNOptimParams` | Optimizer choice + LR + momentum + grad settings |
| `NNSchedulerParams` | Scheduler kind + hyperparams |
| `NNTrainParams` | Single-optim training config |
| `NNTrainerParams` | Multi-optim training config (GAN / actor-critic) |
| `NNTransformerParams` | LM-path network shape (extends `NNParams`) |
| `NNTokenizerParams` | Tokenizer settings |
| `NNRun` | Complete run record (wraps all of the above) |

```python
from nnx import NNOptimParams, Optims

params = NNOptimParams(name=Optims.ADAM, max_lr=1e-3, momentum=(0.9, 0.999), weight_decay=0.0)
s = params.state()
# → {"name": "adam", "max_lr": 0.001, "momentum": "(0.9, 0.999)", "weight_decay": 0.0}
# (grad_clip_norm and accumulate_grad_batches are omit — they're at default)

restored = NNOptimParams.from_state(s)
assert restored == params
```

## The omit-when-default invariant

**New fields added to an existing params dataclass must omit themselves from `state()` when set to their default.**

The reason is `run.id` stability. The run id is the md5 hash of `state()` (see below). If a new field appeared in `state()` even at its default value, every existing on-disk `runs/<id>/` directory would no longer match the id computed by the current code for the same configuration — making previously-saved runs un-findable.

The rule is: every optional field (anything with a default) is guarded by a check such as:

```python
def state(self) -> dict:
    d = {"name": self.name.value, "max_lr": self.max_lr, ...}
    if self.grad_clip_norm is not None:       # omit when at default (None)
        d["grad_clip_norm"] = self.grad_clip_norm
    if self.accumulate_grad_batches != 1:     # omit when at default (1)
        d["accumulate_grad_batches"] = self.accumulate_grad_batches
    if self.param_groups is not None:         # omit when at default (None)
        d["param_groups"] = [g.state() for g in self.param_groups]
    return d
```

The regression test pattern for this invariant uses an **explicit key-presence assertion**, not just a round-trip:

```python
params = NNOptimParams(name=Optims.ADAM, max_lr=1e-3, momentum=(0.9, 0.999), weight_decay=0.0)
s = params.state()
assert "grad_clip_norm" not in s       # must be absent, not just round-trippable
assert "accumulate_grad_batches" not in s
assert "param_groups" not in s
```

This distinction matters: a round-trip test (`from_state(state()) == obj`) can pass even when the invariant is broken (if `from_state` fills in the default for a missing key). Only the explicit key-presence check confirms the omission contract. The regression tests in `tests/test_params_round_trip.py` always use the explicit form.

### omit invariant applies to Builders too

The [[Fluent-Builders]] preserve this invariant by design: builders hold a `self._fields: dict` and forward only the fields the user explicitly set to the dataclass constructor at `.build()` time. Fields you never touch stay at the dataclass default and are absent from `self._fields`, so they're absent from `state()` too.

## run.id and md5 hashing

Every `NNModel.train(params)` call produces a **run directory** under `runs/<id>/`. The `id` is computed in `NNRun.__post_init__` by building a **partial state dict** (before the id field exists) and hashing it with Python's `str()` repr — not `json.dumps`:

```python
import hashlib

# Build partial dict from the three required params sub-objects
state = {
    "model": run.model.state(),
    "net":   run.net.state(),
    "train": run.train.state(),
}
# trainer is omitted when None (back-compat: NNModel runs keep their old ids)
if run.trainer is not None:
    state["trainer"] = run.trainer.state()

run_id = hashlib.md5(str(state).encode("utf-8")).hexdigest()
```

Two key details: the serialiser is `str(dict)` (Python repr), **not** `json.dumps`; and the input is the partial `{model, net, train[, trainer]}` dict, **not** the full `run.state()` (which also contains the `id` key itself, added after). Two runs with **identical configuration** write to the **same directory**: re-running the same config picks up the last checkpoint rather than overwriting previous results.

### What is NOT in the hash (and why)

`metadata.yaml` captures the environment (`nnx` version, `torch` version, Python version, git hash). It is written alongside `run.yaml` but is **not included in the hash**. This is intentional: the same experiment (same config) run on two different torch versions or different machines lands in the same `runs/<id>/` directory. To distinguish such runs, encode the environment difference in a param (e.g., `seed`) — that flows into `state()` and therefore into the hash.

### When does the hash shift?

The hash shifts (changing the run id) whenever `state()` changes:

| Change type | Hash shifts? |
|-------------|-------------|
| Change a required field (`max_lr`, `n_epochs`, `net`, …) | Yes |
| Add an optional field at non-default value (`grad_clip_norm=1.0`) | Yes |
| Add an optional field at default value (e.g., `seed=None`) | No — omit-when-default protects it |
| Add a NEW field to the dataclass at default value | No — as long as omit-when-default is implemented |
| Add a NEW field to the dataclass at non-default value | Yes |
| Change `metadata.yaml` (torch version, git sha, …) | No — not in hash |

### When hashes shift unexpectedly

If adding a new field without omit-when-default causes hashes to shift, all previous `runs/<id>/` directories become unreachable via the new code's ids. This is a breaking change for notebook consumers who rely on `NNRun.load(run_id=...)` to resume experiments. The library treats this as a hard back-compat violation.

## YAML serialization

`NNRun.save()` uses `yaml.safe_dump(state, sort_keys=True)` (explicit `sort_keys=True` to guard against a future PyYAML default flip). `NNRun.load()` uses `yaml.safe_load()` (never `yaml.FullLoader`, which permits arbitrary Python object instantiation). The same applies to any new YAML state file.

## Back-compat promises

Per the back-compat invariants in CONTRIBUTING.md:

- Public API renames require a deprecation shim and a `__getattr__` alias for at least one minor version before removal.
- Changing the on-disk `runs/<id>/` format is not allowed without a versioned reader.
- New params fields must follow omit-when-default (or they're rejected in review).

## Usage: loading a past run

```python
from nnx import NNRun

run = NNRun.load("abc123def456...")  # md5 id
print(run.id)              # the md5 string
print(run.state())         # the full config dict
print(run.model_params)    # NNModelParams, etc.

# Resume training from the LAST checkpoint of that run
NNModel(...).train(params=NNTrainParams(
    n_epochs=10,
    resume_from_run_id=run.id,
    resume_from_checkpoint="last",
    ...
))
```

## See also

- [[Fluent-Builders]] — builders preserve omit-when-default by forwarding only touched fields
- [[Params-Reference-Core]] — field-by-field tables including defaults
- [[Persistence-Runs-and-Checkpoints]] — `NNRun` save/load, checkpoint cadence, the `runs/best` symlink
- [[Enums-Reference]] — enum values stored in `state()` as string keys
- [API reference](https://thekaveh.github.io/NNx/api/) · [source: `nn/params/`](https://github.com/thekaveh/NNx/blob/main/src/nnx/nn/params/) · [CONTRIBUTING](https://github.com/thekaveh/NNx/blob/main/CONTRIBUTING.md)
