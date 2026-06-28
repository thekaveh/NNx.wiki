<!-- source: README.md §1.2 Fine-tuning, src/nnx/finetune/__init__.py, src/nnx/finetune/freezing.py, src/nnx/finetune/loading.py, src/nnx/finetune/param_groups.py, src/nnx/nn/nn_model.py -->

# Fine-Tuning

Transfer learning and fine-tuning reduce training time and data requirements by starting from pretrained weights rather than random initialization. The `nnx.finetune` subpackage (and convenience methods on `NNModel`) covers the three concerns of a typical fine-tuning workflow: loading external weights, selectively freezing parameters, and applying per-layer learning-rate schedules.

The canonical recipe is:

```
load pretrained weights  →  freeze encoder layers  →  train only the head
                                      ↕
            (optionally) apply per-group LRs via NNOptimParams.param_groups
```

## Layer Freezing

`freeze` / `unfreeze` use `fnmatch` shell-glob patterns against each parameter's full dotted name (e.g. `encoder.layer.5.weight`). `*` matches any sequence of characters including dots, so `"encoder.*"` covers the entire encoder subtree however deep it runs.

```python
from nnx import NNModel
from nnx.finetune import freeze, unfreeze, frozen

model = NNModel(net_params=..., params=...)

# Freeze the whole encoder sub-tree (returns count of params frozen).
n = freeze(model.net, "encoder.*")
print(f"Froze {n} params")

# Selectively unfreeze one block for fine-tuning.
unfreeze(model.net, "encoder.layer.11.*")

# Inspect what's still frozen.
print(frozen(model.net))   # sorted list of frozen param names
```

`NNModel.freeze` / `NNModel.unfreeze` are convenience wrappers that call the same functions on `self.net`:

```python
model.freeze("encoder.*")
model.unfreeze("encoder.layer.11.*")
```

Both return the count of parameters newly frozen/unfrozen, which is useful for assertions in test code.

## Loading External Weights

`load_pretrained` handles weights that didn't come from an NNx checkpoint: torchvision checkpoints, HuggingFace `pytorch_model.bin`, or a colleague's raw `state_dict`.

```python
from nnx.finetune import load_pretrained

result = load_pretrained(
    model.net,
    "resnet18.pt",               # path, dict, or nn.Module
    key_map={"backbone.": ""},   # strip a "backbone." prefix from source keys
    prefix="model.",             # strip "model." BEFORE key_map is applied
    strict=False,                # default: partial loads are fine
)
print("loaded:", len(result.loaded_keys))
print("missing:", result.missing_keys)
print("unexpected:", result.unexpected_keys)
```

Key remapping is prefix-based: each entry is applied as a first-match prefix substitution. `{"backbone.": "net."}` rewrites `backbone.conv1.weight` to `net.conv1.weight` but leaves mid-string occurrences untouched. The source can be a file path (loaded with `weights_only=True` for safety), an in-memory dict, or another `nn.Module`.

`NNModel.export_state_dict(path)` is the companion save — it writes a plain `torch.save(net.state_dict())` readable by any torch consumer (and by `load_pretrained` on the next round-trip).

## Per-Layer Learning Rates

The standard trick is a small LR on the frozen-then-thawed backbone and a larger LR on the freshly-initialized head. Declare this as a list of `NNParamGroupSpec` on `NNOptimParams.param_groups`; the optimizer factory builds the per-group dicts automatically.

```python
from nnx import NNOptimParams, Optims
from nnx.finetune import NNParamGroupSpec

optim = NNOptimParams(
    name=Optims.ADAM,
    max_lr=1e-3,
    momentum=(0.9, 0.999),
    weight_decay=5e-4,
    param_groups=[
        # Backbone: 1/100th of the head's LR.
        NNParamGroupSpec(name_pattern="encoder.*", lr_multiplier=0.01),
        # Disable weight_decay on every bias term.
        NNParamGroupSpec(name_pattern="*.bias", weight_decay=0.0),
    ],
)
```

Parameters that match no spec fall into a default group at `max_lr`. `build_param_groups` is the lower-level helper that translates the spec list into the raw `[{"params": [...], "lr": ..., "weight_decay": ...}, ...]` list the optimizer expects; the optimizer factory calls it automatically when `param_groups` is set.

## Full Example

```python
import torch
from nnx import NNModel, NNModelParams, NNOptimParams, NNTrainParams, Optims, Nets, Losses, Devices, Activations, NNParams, NNSchedulerParams
from nnx.finetune import freeze, load_pretrained, NNParamGroupSpec, build_param_groups

# 1. Build model.
model = NNModel(
    net_params=NNParams(
        input_dim=512, output_dim=10, hidden_dims=[256, 128],
        dropout_prob=0.1, activation=Activations.RELU,
    ),
    params=NNModelParams(net=Nets.FEED_FWD, device=Devices.CPU, loss=Losses.CROSS_ENTROPY),
)

# 2. Load external weights (e.g. pretrained backbone weights).
# result = load_pretrained(model.net, "backbone.pt", key_map={"fc.": "head."})

# 3. Freeze all but the final "layers.2" sub-tree.
model.freeze("layers.0.*")
model.freeze("layers.1.*")

# 4. Train with a slow backbone LR + fast head LR.
model.train(
    params=NNTrainParams(
        n_epochs=10,
        train_loader=...,
        optim=NNOptimParams(
            name=Optims.ADAM,
            max_lr=1e-3,
            momentum=(0.9, 0.999),
            weight_decay=1e-4,
            param_groups=[
                NNParamGroupSpec(name_pattern="layers.2.*", lr_multiplier=1.0),
            ],
        ),
        scheduler=NNSchedulerParams(min_lr=1e-6, factor=0.5, patience=3),
    ),
)
```

## Reference

### `freeze(module, *patterns) -> int`

Set `requires_grad=False` on every parameter under `module` whose dotted name matches any of `patterns` (fnmatch globs). Raises `ValueError` if no patterns are given. Returns the count of parameters newly frozen.

| Argument | Type | Notes |
|---|---|---|
| `module` | `nn.Module` | Any module, not necessarily an `NNModel.net`. |
| `*patterns` | `str` | At least one. `"encoder.*"` freezes all params under `encoder`. |

### `unfreeze(module, *patterns) -> int`

Mirror of `freeze` — sets `requires_grad=True`. Returns count newly unfrozen.

### `frozen(module) -> list[str]`

Returns a sorted list of the dotted names of all currently frozen parameters under `module`. Useful for logging or assertions before training starts.

### `load_pretrained(module, source, *, key_map, prefix, strict) -> LoadPretrainedResult`

Load external weights into `module`. `source` may be a file path, a state-dict dict, or an `nn.Module`. `prefix` is stripped from source keys first; `key_map` then applies prefix-substitution remapping. When `strict=True`, any missing or unexpected key raises; default is `False` (partial loads are fine for fine-tuning). Returns a `LoadPretrainedResult` frozen dataclass.

### `LoadPretrainedResult`

Frozen dataclass returned by `load_pretrained`.

| Field | Type | Meaning |
|---|---|---|
| `loaded_keys` | `list[str]` | Keys present in both source and target after remapping. |
| `missing_keys` | `list[str]` | Keys in target's `state_dict` but absent from source. |
| `unexpected_keys` | `list[str]` | Keys in source with no match in target. |

### `NNParamGroupSpec`

One row in `NNOptimParams.param_groups`. Frozen dataclass.

| Field | Type | Default | Meaning |
|---|---|---|---|
| `name_pattern` | `str` | required | fnmatch glob against dotted parameter name. |
| `lr` | `float \| None` | `None` | Absolute LR override for this group. Mutually exclusive with `lr_multiplier`. |
| `lr_multiplier` | `float \| None` | `None` | LR as a multiple of `NNOptimParams.max_lr`. Mutually exclusive with `lr`. |
| `weight_decay` | `float \| None` | `None` | Weight-decay override. `None` = use optimizer default. |

### `build_param_groups(module, specs, *, default_lr, default_weight_decay, strict) -> list[dict]`

Lower-level helper that the optimizer factory calls internally. Walks `module.named_parameters()`, buckets each trainable param into the first matching spec (or the default group), and returns the list of per-group dicts. Frozen params (`requires_grad=False`) are excluded. When `strict=True`, unmatched params are dropped entirely (multi-optimizer use case).

### `NNModel.freeze(*patterns) -> int`

Convenience wrapper: calls `nnx.finetune.freeze(self.net, *patterns)`.

### `NNModel.unfreeze(*patterns) -> int`

Convenience wrapper: calls `nnx.finetune.unfreeze(self.net, *patterns)`.

### `NNModel.export_state_dict(path) -> str`

Save `self.net.state_dict()` to `path` via `torch.save`. No NNx wrapper — loadable by any torch consumer and by `load_pretrained` for the fine-tuning round-trip. Returns `path`.

## See also

- [[PEFT]] — LoRA / DoRA / IA3 / prefix / prompt for parameter-efficient fine-tuning
- [[Training-Paradigms]] — knowledge distillation and other alternative objectives
- [[Training-Loop-and-Callbacks]] — `NNModel.train()` API, `NNOptimParams`, `NNTrainParams`
- [API reference](https://thekaveh.github.io/NNx/api/) · [source](https://github.com/thekaveh/NNx/blob/main/src/nnx/finetune/)
