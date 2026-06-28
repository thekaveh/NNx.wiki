<!-- source: README.md §1.2 Training paradigms, src/nnx/paradigms/__init__.py, src/nnx/paradigms/distillation.py, src/nnx/paradigms/augmentation.py, src/nnx/paradigms/born_again.py, src/nnx/paradigms/contrastive.py, src/nnx/paradigms/moe.py, src/nnx/nn/moe.py -->

# Training Paradigms

The `nnx.paradigms` subpackage provides alternative per-batch objectives for the standard `NNModel.train(...)` loop. Every factory returns a `TrainStepFn` that slots into the `train_step_fn=` hook — the training loop, checkpoint cadence, callbacks, and persistence are unchanged; only the per-batch update logic is swapped.

```python
model.train(
    params=NNTrainParams(...),
    train_step_fn=kd_train_step_factory(teacher, alpha=0.5, temperature=4.0),
)
```

All factories share a common tail via `nnx._step_helpers.finalize_step`: NaN guard, gradient clipping, and `optimizer.step()`. Mixed precision and gradient accumulation (`accumulate_grad_batches != 1`) are explicitly rejected by `finalize_step` unless the step implements its own scaler.

For the I-JEPA self-supervised paradigm see [[I-JEPA]]; for DPO preference-pair fine-tuning see [[DPO]].

---

## Knowledge Distillation

Knowledge distillation (Hinton et al., 2015) trains a small student model to mimic a large frozen teacher's softened output distribution, transferring "dark knowledge" that hard one-hot labels don't carry.

### `kd_train_step_factory`

```
L = α · KL(softmax(teacher/T) ‖ softmax(student/T)) · T²  +  (1 − α) · L_hard
```

The teacher's parameters are frozen and its net is set to `eval()` on factory call.

```python
from nnx import kd_train_step_factory

step_fn = kd_train_step_factory(
    teacher,           # fully-trained NNModel
    alpha=0.5,         # weight on the soft (KL) loss; 1−α on hard-label loss
    temperature=4.0,   # Hinton's recommended default
)
model.train(params=train_params, train_step_fn=step_fn)
```

| Argument | Default | Notes |
|---|---|---|
| `teacher` | required | `NNModel`. Frozen in place on factory call. |
| `alpha` | `0.5` | Weight on the distillation term. Must be in `[0, 1]`. |
| `temperature` | `4.0` | Softmax temperature for both teacher and student logits. Must be > 0. |

### `feature_kd_train_step_factory`

FitNets-style feature distillation: extends logit-KD with an MSE term between named intermediate-layer activations of teacher and student.

```
L = α · KL_soft · T²  +  β · MSE(student_act, teacher_act)  +  (1 − α) · L_hard
```

Forward hooks register on the pairs in `auxiliary_layers`; the teacher's activations are detached (`torch.no_grad()`).

```python
from nnx import feature_kd_train_step_factory

step_fn = feature_kd_train_step_factory(
    teacher,
    auxiliary_layers={
        "blocks.3": "blocks.1",   # teacher_layer_name -> student_layer_name
        "blocks.5": "blocks.2",
    },
    alpha=0.5,
    beta=0.5,
    temperature=4.0,
)
```

Paired activations must share shape (the v1 factory requires shape-matched layers; a FeatureRegressor projector is deferred). A mismatch surfaces a clear `ValueError` on the first batch.

| Argument | Default | Notes |
|---|---|---|
| `teacher` | required | Frozen on factory call. |
| `auxiliary_layers` | required | Non-empty dict `teacher_layer → student_layer`. |
| `alpha` | `0.5` | Weight on soft logit-KL term. |
| `beta` | `0.5` | Weight on feature MSE term. |
| `temperature` | `4.0` | Softmax temperature for the KL term. |

---

## Born-Again Networks

Born-Again Networks (Furlanello et al., ICML 2018) are sequences of generations where each generation is trained to mimic the previous generation's outputs via KD. Despite the student and teacher sharing identical architecture and training data, the student often matches or slightly outperforms the teacher — the soft targets act as an implicit regularizer.

### `born_again_train`

```python
from nnx import born_again_train

runs = born_again_train(
    model,
    generations=3,
    train_params=NNTrainParams(...),
    alpha=0.5,         # kd_kwargs forwarded to kd_train_step_factory
    temperature=4.0,
)
# runs[0] = plain supervised; runs[1] = KD from gen-0; runs[2] = KD from gen-1
```

Generation 0 trains plain (no teacher). Each subsequent generation deep-copies and freezes the previous generation's model as the teacher. The same in-place `model` is reused; only the teacher snapshot is duplicated (memory: two copies of the network at any time). Returns a `list[NNRun]`, one per generation.

| Argument | Default | Notes |
|---|---|---|
| `model` | required | Mutated in place across generations. |
| `generations` | `3` | Must be ≥ 1. `generations=1` is a plain supervised run. |
| `train_params` | required | Same `NNTrainParams` passed to every generation's `model.train()`. |
| `**kd_kwargs` | | Forwarded to `kd_train_step_factory` for generations ≥ 1 (`alpha`, `temperature`). |

---

## SimCLR Contrastive Learning

SimCLR produces two augmented views of each input, encodes both through a shared backbone, and minimizes the NT-Xent loss — pulling positive pairs (same source) together and pushing negatives apart.

### `simclr_train_step_factory`

```python
from nnx import simclr_train_step_factory

step_fn = simclr_train_step_factory(temperature=0.5)
model.train(params=train_params, train_step_fn=step_fn)
```

The training loader must yield `(view1, view2)` tensor pairs (or `((view1, view2), y_unused)` when reusing a labelled dataset). The model's `net` is called once per view.

| Argument | Default | Notes |
|---|---|---|
| `temperature` | `0.5` | NT-Xent temperature. Must be > 0. |

### `nt_xent_loss`

The NT-Xent loss is exposed as a standalone function for custom training loops:

```python
from nnx import nt_xent_loss

loss = nt_xent_loss(z1, z2, temperature=0.5)
```

| Argument | Type | Notes |
|---|---|---|
| `z1` | `(B, D)` tensor | First-view embeddings. |
| `z2` | `(B, D)` tensor | Second-view embeddings. |
| `temperature` | `float` | Defaults to `0.5`. Must be > 0, batch must have ≥ 2 pairs. |

Returns a scalar loss tensor (mean across the 2B positions). Raises `ValueError` if shapes mismatch, temperature ≤ 0, or batch size < 2.

---

## Mixup Augmentation

Mixup (Zhang et al., 2018) linearly interpolates two training examples and their labels within each batch:

```
x' = λ x_a + (1−λ) x_b
L  = λ L(f(x'), y_a) + (1−λ) L(f(x'), y_b)
```

Works for any input shape (tabular, image, sequence).

### `mixup_train_step_factory`

```python
from nnx import mixup_train_step_factory

step_fn = mixup_train_step_factory(alpha=0.4)
model.train(params=train_params, train_step_fn=step_fn)
```

| Argument | Default | Notes |
|---|---|---|
| `alpha` | `0.4` | Beta-distribution shape parameter `λ ~ Beta(α, α)`. Must be > 0. |

`error` is reported as `1 − weighted_accuracy`; the loss is the Mixup-weighted cross-entropy.

---

## CutMix Augmentation

CutMix (Yun et al., 2019) copies a random rectangular region from one image into another, then re-weights the loss by the realized area ratio. Requires 4D `(B, C, H, W)` image tensors; raises at step time on lower-rank input.

### `cutmix_train_step_factory`

```python
from nnx import cutmix_train_step_factory

step_fn = cutmix_train_step_factory(alpha=1.0)
model.train(params=train_params, train_step_fn=step_fn)
```

| Argument | Default | Notes |
|---|---|---|
| `alpha` | `1.0` | Beta-distribution shape parameter controlling cut area. Must be > 0. |

The realized λ is re-derived from the actual pixel cut (edge-clipping shrinks the box), so the loss weight is always consistent with the data mixture.

---

## Mixture-of-Experts

MoE routes each input token through a subset of expert sub-networks. The router (a bias-less linear) emits per-expert logits; top-k experts are selected; their outputs are combined with softmax-weighted sums. FLOPs per token stay roughly constant even as the total parameter count grows.

### `MoELinear`

`MoELinear` is a drop-in for `nn.Linear`. After each `forward` it populates `self.last_aux_loss` with the Switch-style load-balancing penalty (`num_experts · Σᵢ fᵢ · Pᵢ`) to prevent expert collapse.

```python
from nnx import MoELinear
import torch.nn as nn

class MyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.hidden = MoELinear(in_features=128, out_features=128,
                                num_experts=4, top_k=2)
        self.head = nn.Linear(128, 10)

    def forward(self, x):
        x = self.hidden(x)
        return self.head(x)
```

| Argument | Default | Notes |
|---|---|---|
| `in_features` | required | Input feature dimension. |
| `out_features` | required | Output feature dimension. |
| `num_experts` | required | Number of expert sub-networks. Must be ≥ 2. |
| `top_k` | `2` | Experts active per token. Must be ≥ 1 and ≤ `num_experts`. |

**Attributes:** `router` (bias-less `nn.Linear`), `experts` (`nn.ModuleList` of `num_experts` linears), `top_k`, `num_experts`, `last_aux_loss` (scalar tensor or `None` before first forward).

### `moe_train_step_factory`

Wraps the standard supervised step and adds the load-balancing penalty across every `MoELinear` in the net:

```
L = L_supervised  +  aux_loss_weight · Σ_layer layer.last_aux_loss
```

```python
from nnx import moe_train_step_factory

step_fn = moe_train_step_factory(aux_loss_weight=0.01)
model.train(params=train_params, train_step_fn=step_fn)
```

| Argument | Default | Notes |
|---|---|---|
| `aux_loss_weight` | `0.01` | Weight on the aux loss (Switch paper tutorial value). Must be ≥ 0. `0.0` degenerates to a plain supervised step. |

Works on any net containing ≥ 0 `MoELinear` layers. If there are none, aux loss is 0 and the step is equivalent to a standard supervised step.

---

## I-JEPA and DPO

I-JEPA (self-supervised latent-space prediction via an EMA target encoder) is covered in [[I-JEPA]].

DPO (Rafailov et al. 2023 — preference-pair fine-tuning against a frozen reference policy) is covered in [[DPO]].

---

## Reference Summary

| Symbol | Factory args | Notes |
|---|---|---|
| `kd_train_step_factory` | `teacher, alpha=0.5, temperature=4.0` | Hinton-style logit-KD. |
| `feature_kd_train_step_factory` | `teacher, auxiliary_layers, alpha, beta, temperature` | FitNets-style feature + logit distillation. |
| `born_again_train` | `model, generations=3, train_params, **kd_kwargs` | Iterated self-distillation. Returns `list[NNRun]`. |
| `simclr_train_step_factory` | `temperature=0.5` | SimCLR NT-Xent contrastive. |
| `nt_xent_loss` | `z1, z2, temperature=0.5` | Standalone NT-Xent for custom loops. |
| `mixup_train_step_factory` | `alpha=0.4` | Batch-level linear interpolation. Any input shape. |
| `cutmix_train_step_factory` | `alpha=1.0` | Rectangular-region paste. 4D image input required. |
| `moe_train_step_factory` | `aux_loss_weight=0.01` | Supervised step + Switch load-balancing penalty. |
| `MoELinear` | `in_features, out_features, num_experts, top_k=2` | Drop-in for `nn.Linear`. Populates `last_aux_loss` after forward. |

## See it in practice

Worked end-to-end in [ml-lab](https://github.com/thekaveh/ml-lab):

- [knowledge_distillation-mnist-ffnn-pytorch](https://github.com/thekaveh/ml-lab/blob/main/knowledge_distillation-mnist-ffnn-pytorch/notebook.ipynb) — demonstrates iterated self-distillation on MNIST using `born_again_train`.

## See also

- [[I-JEPA]] — joint-embedding predictive architecture (self-supervised)
- [[DPO]] — direct preference optimization
- [[Fine-Tuning]] — layer freezing and weight loading
- [[PEFT]] — parameter-efficient adapters
- [[Training-Loop-and-Callbacks]] — `NNModel.train()`, `NNTrainParams`, callbacks
- [API reference](https://thekaveh.github.io/NNx/api/) · [source](https://github.com/thekaveh/NNx/blob/main/src/nnx/paradigms/)
