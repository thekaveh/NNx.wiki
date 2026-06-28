<!-- source: README.md §1.2 Viz, src/nnx/viz/, src/nnx/vis_utils.py -->

# Visualization

NNx ships two independent visualization subsystems that together cover both sides of a training run:

- **`nnx.viz`** — model-internals visualization: parameter tables, weight distributions, activation maps, input attributions, gradient norms, and Netron ONNX export. Use these during or after training to inspect the model itself.
- **`VisUtils`** (`nnx.vis_utils`) — run-output visualization: training curves, confusion matrices, classification reports, and 2D t-SNE projections of checkpoint logits. Use these to analyze what a run produced.

Both subsystems return Plotly `Figure` objects (or a `pandas.DataFrame` for tabular outputs) so results compose into notebook layouts or dashboards.

## Install

```bash
# Core visualization (torchinfo + captum + plotly + onnx):
pip install "thekaveh-nnx[viz]"

# Optional interactive Netron viewer (adds the netron package):
pip install "thekaveh-nnx[viz-interactive]"
```

`VisUtils` uses Plotly, sklearn, and numpy; these are already in the `[viz]` extra. The `[viz-interactive]` extra is only needed for `netron_export(launch=True)`.

---

## `nnx.viz` — model-internals visualization

### `summary`

Keras-style parameter / FLOP table for any `NNModel` or `torch.nn.Module`. Thin wrapper around `torchinfo.summary`.

```python
from nnx.viz import summary
from nnx import NNModel

# Accepts NNModel directly (unwraps to .net internally):
stats = summary(model, input_size=(1, 4))
print(stats)                    # formatted table
print(stats.total_params)       # programmatic access
print(stats.trainable_params)
print(stats.total_mult_adds)
```

```python
summary(
    model,                           # NNModel or nn.Module
    *,
    input_size=None,                 # tuple, e.g. (1, 3, 224, 224)
    input_data=None,                 # actual tensor / tuple / list
    depth=4,                         # max nesting depth to expand
    col_names=("output_size", "num_params", "mult_adds"),
) -> ModelStatistics
```

Pass `input_size=` for a synthetic dummy input, or `input_data=` for the actual tensor (useful for models with non-tensor inputs such as graphs). The two are mutually exclusive.

### `weight_histogram`

Grid of per-parameter weight histograms as a Plotly Figure. Useful for spotting dead layers, NaN/Inf weights, or saturation patterns.

```python
from nnx.viz import weight_histogram

fig = weight_histogram(model, bins=64, cols=3)
fig.show()
```

```python
weight_histogram(
    model,           # NNModel or nn.Module
    *,
    bins=64,         # histogram bins per parameter tensor
    cols=3,          # subplot grid columns
    fig_width=1000,  # pixels
    row_height=200,  # per-row height in pixels
) -> go.Figure
```

Raises `ValueError` if the model has no named parameters.

### `activation_map`

Capture the activation of a named layer for a given input and render it as a Plotly heatmap.

```python
from nnx.viz import activation_map
import torch

x = torch.randn(1, 4)
fig = activation_map(model, x, layer_name="layers.2")
fig.show()
```

```python
activation_map(
    model,               # NNModel or nn.Module
    x,                   # input tensor (moved to model's device)
    layer_name: str,     # dotted name from model.named_modules()
    *,
    max_channels=16,     # cap on conv-channel subplots (4D)
    cols=4,
    fig_width=900,
    cell_size=180,
) -> go.Figure
```

- **4D activations** `(N, C, H, W)` — rendered as a grid of per-channel heatmaps from the first sample.
- **2D activations** `(N, F)` — single `(N, F)` heatmap.
- Other ranks — flattened single-row heatmap (best-effort fallback).

Raises `ValueError` if `layer_name` is not found in `model.named_modules()`; raises `RuntimeError` if the hook never fires.

### `attribute`

Compute input attributions via [Captum](https://captum.ai) and render a Plotly heatmap.

```python
from nnx.viz import attribute
import torch

x = torch.randn(1, 4)
attr_tensor, fig = attribute(model, x, method="integrated_gradients", target=0)
fig.show()
```

```python
attribute(
    model,                                    # NNModel or nn.Module
    x: torch.Tensor,                          # input to attribute, shape (B, ...)
    *,
    method="integrated_gradients",            # see below
    target=None,                              # class index for classification
    **method_kwargs,                          # forwarded to Captum's .attribute()
) -> tuple[torch.Tensor, go.Figure]
```

Supported methods: `"integrated_gradients"`, `"gradient_shap"`, `"deep_lift"`, `"saliency"`, `"input_x_gradient"`, `"occlusion"`. The model is temporarily set to `.eval()` for the duration; its original mode is restored on return.

### `gradient_flow`

Per-layer gradient-norm bar chart for diagnosing vanishing / exploding gradients. Call after `loss.backward()` and before `optimizer.zero_grad()`.

```python
from nnx.viz import gradient_flow

loss.backward()
fig = gradient_flow(model.net)
fig.show()
optimizer.zero_grad()
```

```python
gradient_flow(model: nn.Module) -> go.Figure
```

Each bar is one trainable `nn.Parameter` labeled by its dotted name. Frozen parameters and parameters with `grad=None` are skipped. Raises `ValueError` if no parameter has a populated gradient (i.e., `loss.backward()` was not called).

### `netron_export`

Export a model to an ONNX file at `path` and optionally open it in Netron's browser viewer.

```python
from nnx.viz import netron_export
import torch

path = netron_export(model, "model.onnx", example_input=torch.randn(1, 4))
# To open in browser (requires thekaveh-nnx[viz-interactive]):
netron_export(model, "model.onnx", example_input=torch.randn(1, 4), launch=True)
```

```python
netron_export(
    model,                      # NNModel or nn.Module
    path: str,                  # output filename, e.g. "model.onnx"
    example_input,              # tensor / tuple / np.ndarray
    *,
    launch=False,               # True → calls netron.start(path)
    opset_version=17,           # ONNX opset
    dynamic_batch=True,         # mark dim 0 as dynamic
) -> str                        # returns path written
```

`launch=True` requires `thekaveh-nnx[viz-interactive]`; the ONNX export itself uses `torch.onnx` (core PyTorch, no extra needed).

---

## `VisUtils` — run-output visualization

`VisUtils` (in `nnx.vis_utils`) is a static-method facade for post-training analysis. Every method returns either a Plotly `Figure` or a `pandas.DataFrame`.

### `confusion_matrix`

Render a confusion matrix heatmap.

```python
from nnx.vis_utils import VisUtils

fig = VisUtils.confusion_matrix(
    Y_true, Y_pred,
    class_names=["cat", "dog", "fish"],
    normalize=False,
)
fig.show()
```

### `classification_report`

Per-class precision / recall / F1 / support as a `pandas.DataFrame`.

```python
df = VisUtils.classification_report(Y_true, Y_pred, class_names=["cat", "dog"])
print(df.to_string())
```

### `multi_line_plot`

Multi-group line chart. Each group in `yss` is drawn with a distinct color; each line within a group uses a distinct dash style. Returns the Plotly Figure.

```python
import numpy as np
from nnx.vis_utils import VisUtils

x = list(range(50))
fig = VisUtils.multi_line_plot(
    x=x,
    yss=[[np.random.rand(50), np.random.rand(50)]],
    title="Training curves",
    yss_legend=(["model-A"], ["train", "val"]),
    x_axis_label="epoch",
    y_axis_label="loss",
)
fig.show()
```

### `scatter_plot`

Colored scatter plot from a view-model dict (produced by `VisUtils.get_scatter_plot_vm`).

```python
fig = VisUtils.scatter_plot(vm=my_vm)
fig.show()
```

### `two_dim_tsne_checkpoint_logits`

Project the first `n_samples` test logits of an `NNCheckpoint` to 2D via t-SNE and render them colored by ground-truth class. Useful for eyeballing class separability of an intermediate checkpoint.

```python
from nnx.vis_utils import VisUtils

fig = VisUtils.two_dim_tsne_checkpoint_logits(
    checkpoint=best_ckpt,
    ds=my_dataset,
    n_samples=200,
)
fig.show()
```

### Module-level aliases

The most common methods are also available as module-level aliases for ergonomic import:

```python
from nnx.vis_utils import confusion_matrix, classification_report, multi_line_plot
```

---

## Styling defaults

`VisUtils` exposes class-level constants that every plotting method uses:

| Constant | Default | Notes |
|---|---|---|
| `TITLE_SIZE` | `14` | Plotly title font size. |
| `LABEL_SIZE` | `12` | Axis-label font size. |
| `FIG_SIZE` | `(1000, 600)` | Default figure width/height in pixels. |
| `MARGIN_SIZE` | `dict(l=15, r=15, t=30, b=15, pad=0)` | Passed to `Figure.update_layout`. |
| `RENDERER` | `None` | Plotly renderer override. `None` = auto-detect (notebook/browser). |

Override per-call via the matching kwargs. Note that `multi_line_plot`, `scatter_plot`, and `two_dim_tsne_checkpoint_logits` capture `TITLE_SIZE` and `RENDERER` as default-argument values at function-definition time, so changing the class attribute after import does **not** affect those methods — use the per-call kwargs instead. Only `confusion_matrix` reads `VisUtils.RENDERER` dynamically at call time, so the class-attribute override works for that method alone.

---

## Reference

### `nnx.viz`

| Symbol | Returns | Notes |
|---|---|---|
| `summary` | `ModelStatistics` | Keras-style table via torchinfo. Print or query `.total_params`. |
| `weight_histogram` | `go.Figure` | Per-parameter histogram grid. |
| `activation_map` | `go.Figure` | Hook-captured intermediate activation heatmap. |
| `attribute` | `tuple[Tensor, Figure]` | Captum-backed attribution via one of 6 methods. |
| `gradient_flow` | `go.Figure` | Per-layer gradient L2-norm bar chart. Call after `loss.backward()`. |
| `netron_export` | `str` (path) | ONNX export; optionally open in Netron browser viewer. |

### `nnx.vis_utils.VisUtils`

| Symbol | Returns | Notes |
|---|---|---|
| `confusion_matrix` | `go.Figure` | Heatmap of true vs predicted classes; optional normalization. |
| `classification_report` | `pd.DataFrame` | Per-class precision / recall / F1 / support. |
| `multi_line_plot` | `go.Figure` | Multi-group multi-line training curve chart. |
| `scatter_plot` | `go.Figure` | Colored scatter from a view-model dict. |
| `two_dim_tsne_checkpoint_logits` | `go.Figure` | t-SNE projection of checkpoint logits, colored by ground truth. |

## See also

- [[Reproducibility-and-Diagnostics]] · [[Training-Loop-and-Callbacks]] · [[Persistence-Runs-and-Checkpoints]]
- [API reference](https://thekaveh.github.io/NNx/api/) · [source: `src/nnx/viz/`](https://github.com/thekaveh/NNx/blob/main/src/nnx/viz/) · [source: `src/nnx/vis_utils.py`](https://github.com/thekaveh/NNx/blob/main/src/nnx/vis_utils.py)
