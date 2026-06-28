<!-- source: docs/concepts.md §4, README.md §1.2 §4.3 §4.9, src/nnx/nn/params/nn_run.py, src/nnx/nn/params/nn_checkpoint.py -->

# Persistence, Runs, and Checkpoints

Every `model.train(params)` call creates a content-addressed run directory under `runs/<id>/` where `id` is the md5 hash of the run's `state()` dict. All writes are atomic (tmp-then-rename) and happen after every epoch, so an interrupted run is always loadable from the last completed epoch.

---

## Directory layout

```
runs/<id>/
├── run.yaml          # NNRun.state() — config only, hashes to <id>
├── metadata.yaml     # env snapshot (nnx/torch/python/git) — NOT in hash
├── idps.csv          # per-iteration metrics, flushed every epoch
└── checkpoints/
    ├── first.pt      # NNCheckpoint at epoch 0
    ├── q1.pt         # at 1/4 of n_epochs
    ├── q2.pt         # at 2/4 of n_epochs
    ├── q3.pt         # at 3/4 of n_epochs
    ├── last.pt       # most recent completed epoch
    ├── last.pt.opt.pt   # optimizer state sidecar (warm-resume)
    ├── best.pt       # lowest-error checkpoint so far
    └── best.pt.opt.pt
```

A `runs/best` symlink (or `POINTER.txt` on Windows) points at the lowest-error run directory across all runs in the root.

---

## NNRun

`NNRun` captures the full config and iteration history of a training run.

**Key attributes:**

| Attribute | Description |
|-----------|-------------|
| `run.id` | md5 hex of `run.state()` — the directory name under `runs/` |
| `run.idps` | `list[NNIterationDataPoint]` — per-iteration metrics |
| `run.train` | `NNTrainParams` — the training configuration |
| `run.model` | `NNModelParams` — the model configuration |
| `run.net` | `NNParams` — the network shape |
| `run.trainer` | `NNTrainerParams` or `None` — set for multi-optim Trainer runs |

**Saving and loading:**

```python
from nnx import NNRun

# After training, run is already saved — run.id tells you where:
print(f"Run at: runs/{run.id}/")

# Reload from disk by id:
run = NNRun.load(id="<32-char-md5>")
print(f"Trained {len(run.idps)} iterations")

# Access the last epoch's metrics:
last_idp = run.idps[-1]
print(f"val loss={last_idp.val_edp.loss:.4f}")
```

`NNRun.load()` validates the `id` argument against path-traversal patterns (no slashes, `..`, or null bytes) before joining it into the filesystem path.

---

## NNCheckpoint

`NNCheckpoint` holds the network weights (`net_state`), net/model params, and the `NNIterationDataPoint` at the time of save.

**Loading a checkpoint:**

```python
from nnx import NNRun, NNCheckpoint, Checkpoints, NNModel

run  = NNRun.load(id="<md5>")
ckpt = NNCheckpoint.load(run=run.id, type=Checkpoints.BEST)
model = NNModel.from_checkpoint(checkpoint=ckpt)
```

**Optimizer state (warm-resume):**

The `LAST` and `BEST` checkpoints write an `.opt.pt` sidecar containing the optimizer state dict. Loading it resumes Adam momentum / SGD velocity from where training stopped:

```python
# First run
run = model.train(params=NNTrainParams(n_epochs=10, ...))

# Warm-resume from LAST — optimizer state preserved via .opt.pt:
NNModel(net_params=..., params=...).train(params=NNTrainParams(
    n_epochs=10,
    resume_from_run_id=run.id,
    resume_from_checkpoint="last",   # or "best" / "first" / "q1" / "q2" / "q3"
    ...
))
```

Checkpoints written before warm-resume support (no `.opt.pt` sidecar) still load weights — the optimizer just starts fresh.

Warm-resume is supported for `NNModel.train()` only. `Trainer` (multi-optimizer) does not yet write per-optimizer sidecars.

---

## Checkpoints

`Checkpoints` is an enum-as-factory with six tags governing when checkpoints are saved during training:

| Value | Saved at |
|-------|---------|
| `Checkpoints.FIRST` | Epoch 0 (before any training) |
| `Checkpoints.Q1` | 1/4 of `n_epochs` |
| `Checkpoints.Q2` | 2/4 of `n_epochs` |
| `Checkpoints.Q3` | 3/4 of `n_epochs` |
| `Checkpoints.LAST` | Every epoch (overwritten each time); plus `.opt.pt` sidecar |
| `Checkpoints.BEST` | Whenever a new lowest-error checkpoint is reached; plus `.opt.pt` sidecar |

`str(Checkpoints.BEST)` → `"best"`, the string tag used in filenames; path resolution is internal — use `NNCheckpoint.load(run=..., type=Checkpoints.BEST)` to load by tag. The `Q1`/`Q2`/`Q3` saves can be disabled by passing `save_phase_checkpoints=False` in `NNTrainParams`.

```python
from nnx import NNCheckpoint, Checkpoints

# Load the best checkpoint for a known run id:
ckpt = NNCheckpoint.load(run="<md5>", type=Checkpoints.BEST)
```

---

## NNIterationDataPoint

`NNIterationDataPoint` (abbreviated IDP) records **per-batch** metrics and is the element type of `NNRun.idps`. `train_edp` is computed from the current batch only. `val_edp` is populated only on the last IDP of each epoch (the batch at which the validation loop ran); all other IDPs in the same epoch have `val_edp=None`. When reading `run.idps`, group by `epoch_idx` and take the row where `val_edp` is set to get per-epoch validation metrics.

| Field | Type | Description |
|-------|------|-------------|
| `iter_idx` | `int` | Global iteration index |
| `epoch_idx` | `int` | Epoch index |
| `batch_idx` | `int` | Last batch index in the epoch |
| `lr` | `float` | Learning rate of the primary optimizer |
| `train_edp` | `NNEvaluationDataPoint` | Training metrics for this epoch |
| `val_edp` | `Optional[NNEvaluationDataPoint]` | Validation metrics (None if no val loader) |

```python
for idp in run.idps:
    print(f"epoch {idp.epoch_idx}: train_loss={idp.train_edp.loss:.4f}")
```

---

## NNEvaluationDataPoint

`NNEvaluationDataPoint` (EDP) records the metrics for a single evaluation pass.

| Field | Type | Description |
|-------|------|-------------|
| `loss` | `Optional[float]` | Mean loss over all batches (`None` when the step function does not set it) |
| `error` | `Optional[float]` | 1 − accuracy (None if not computed) |
| `accuracy` | `float` | Top-1 accuracy |
| `f1` | `float` | Macro-averaged F1 |
| `precision` | `float` | Macro-averaged precision |
| `recall` | `float` | Macro-averaged recall |
| `extra` | `dict` | User-supplied extra metrics from `NNTrainParams.extra_metrics` (empty `{}` by default) |

Custom step functions return an `NNEvaluationDataPoint` — set any metric to `0` or `None` for fields your step doesn't produce.

```python
from nnx import NNEvaluationDataPoint

return NNEvaluationDataPoint(
    loss=float(loss), error=0.0, accuracy=1.0,
    f1=0.0, recall=0.0, precision=0.0,
    extra={"recon": float(recon_loss)},
)
```

---

## Atomicity and incremental writes

Every write inside `runs/<id>/` goes through a tmp-then-rename atomic helper: the file is written to `<path>.tmp`, fsynced, and then renamed to the final path. A `KeyboardInterrupt` during a save leaves either the prior file or the new file — never a partial write. Combined with per-epoch flushing, an interrupted run remains fully loadable.

`run.yaml` is configuration (hashes to the run id); `metadata.yaml` is environment (nnx/torch/python/git versions). Two runs with identical config but different environments write to the same directory — by design, since they are the same experiment.

---

## Reference

| Symbol | Kind | Description |
|--------|------|-------------|
| `NNRun` | dataclass | Run config + idps; saved as `run.yaml` + `idps.csv` |
| `NNCheckpoint` | dataclass | Network weights + params + IDP snapshot |
| `Checkpoints` | enum | `FIRST`, `Q1`, `Q2`, `Q3`, `LAST`, `BEST` |
| `NNIterationDataPoint` | frozen dataclass | Per-batch metrics: `train_edp` (current batch), `val_edp` (set only on last IDP per epoch), `lr`, indices |
| `NNEvaluationDataPoint` | frozen dataclass | Per-pass metrics: `loss`, `error`, `accuracy`, `f1`, `precision`, `recall`, `extra` |

## See also

- [[Training-Loop-and-Callbacks]] · [[Reproducibility-and-Diagnostics]] · [[Params-Reference-Core]]
- [API reference](https://thekaveh.github.io/NNx/api/) · [source: nn/params/nn_run.py](https://github.com/thekaveh/NNx/blob/main/src/nnx/nn/params/nn_run.py) · [source: nn/params/nn_checkpoint.py](https://github.com/thekaveh/NNx/blob/main/src/nnx/nn/params/nn_checkpoint.py)
