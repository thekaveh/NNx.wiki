<!-- source: src/nnx/paradigms/, src/nnx/diffusion/training.py, src/nnx/embeddings/contrastive_trainer.py, src/nnx/quantize/qat.py, src/nnx/nn/nn_model.py, docs/concepts.md §6 §10 -->

# Train-Step Factories

NNx's training-paradigm extension point is the `train_step_fn` hook on `NNModel.train()`. Instead of patching the training loop, you pass a factory-produced `TrainStepFn`:

```python
step_fn = kd_train_step_factory(teacher, alpha=0.5, temperature=4.0)
model.train(params=train_params, train_step_fn=step_fn)
```

The factories are the **clean API boundary**: each encodes one paradigm's per-batch logic, returns a `TrainStepFn(ctx: TrainStepContext) -> NNEvaluationDataPoint`, and plugs into the standard loop (scheduler, callbacks, checkpoint cadence) without any loop changes.

## default_train_step

`default_train_step(ctx: TrainStepContext) -> NNEvaluationDataPoint`

The standard supervised step the loop runs when no `train_step_fn` is passed. Performs: `zero_grad → forward → loss_fn(output, y) → backward → grad_clip → optimizer.step`. Honors `ctx.grad_clip_norm`, `ctx.accumulate_grad_batches`, and `ctx.scaler` (AMP).

You can call `default_train_step(ctx)` from inside a custom hook to layer additional logic (extra losses, metrics) on top of the standard supervised update.

## All 11 factories

| Factory | Paradigm | Source subpackage | Guide page |
|---------|----------|------------------|------------|
| `kd_train_step_factory` | Hinton-style knowledge distillation | `nnx.paradigms` | [[Training-Paradigms]] |
| `feature_kd_train_step_factory` | FitNets feature distillation (+ MSE hidden layer) | `nnx.paradigms` | [[Training-Paradigms]] |
| `simclr_train_step_factory` | SimCLR self-supervised contrastive | `nnx.paradigms` | [[Training-Paradigms]] |
| `mixup_train_step_factory` | Mixup batch augmentation | `nnx.paradigms` | [[Training-Paradigms]] |
| `cutmix_train_step_factory` | CutMix batch augmentation (4D images only) | `nnx.paradigms` | [[Training-Paradigms]] |
| `moe_train_step_factory` | Mixture-of-Experts supervised + Switch aux loss | `nnx.paradigms` | [[Training-Paradigms]] |
| `jepa_train_step_factory` | I-JEPA masked-patch self-supervised pretraining | `nnx.paradigms` | [[I-JEPA]] |
| `dpo_train_step_factory` | Direct Preference Optimization (LM) | `nnx.paradigms` | [[DPO]] |
| `diffusion_train_step_factory` | DDPM noise-prediction | `nnx.diffusion` | [[Diffusion]] |
| `qat_train_step_factory` | Quantization-aware training (fake-quant wrapper) | `nnx.quantize` | [[Quantization]] |
| `text_contrastive_train_step_factory` | Text-pair contrastive (SimCLR for embeddings) | `nnx.embeddings` | [[Embeddings-and-FAISS]] |

## Factory signatures and usage

### kd_train_step_factory

```python
from nnx import kd_train_step_factory, NNModel

teacher = NNModel.from_checkpoint(run_id="abc123", which="best")
student = NNModel(net_params=..., params=...)

step_fn = kd_train_step_factory(teacher, alpha=0.5, temperature=4.0)
student.train(params=train_params, train_step_fn=step_fn)
```

Loss: `α · T² · KL(softmax(teacher/T) || softmax(student/T)) + (1-α) · L_hard`. The factory freezes teacher parameters and sets it to eval mode at call-time. `alpha` controls the distillation/hard-label trade-off; `temperature` softens the distribution.

### feature_kd_train_step_factory

```python
from nnx import feature_kd_train_step_factory

step_fn = feature_kd_train_step_factory(
    teacher,
    layer_map={"layers.2": "layers.1"},  # student_layer → teacher_layer
    alpha=0.5, temperature=4.0, beta=0.5,
)
```

Extends `kd_train_step_factory` with a `β · MSE(student_hidden, teacher_hidden)` term matching named intermediate activations. `layer_map` maps student layer names (keys) to teacher layer names (values).

### simclr_train_step_factory

```python
from nnx import simclr_train_step_factory

step_fn = simclr_train_step_factory(temperature=0.5)
model.train(params=..., train_step_fn=step_fn)
```

The dataloader must yield `(view1, view2)` pairs — two augmented views per sample. `nt_xent_loss(z1, z2, temperature)` is exposed standalone for composing into other pipelines.

### mixup_train_step_factory

```python
from nnx import mixup_train_step_factory

step_fn = mixup_train_step_factory(alpha=0.4)  # any input shape
model.train(params=..., train_step_fn=step_fn)
```

Mixes batch pairs with coefficient `λ ~ Beta(α, α)`. Loss: `λ · L(f(x'), y_a) + (1-λ) · L(f(x'), y_b)`. Works for any input shape.

### cutmix_train_step_factory

```python
from nnx import cutmix_train_step_factory

step_fn = cutmix_train_step_factory(alpha=1.0)  # 4D (B, C, H, W) only
model.train(params=..., train_step_fn=step_fn)
```

Like Mixup but cuts and pastes rectangular regions between images. Raises `ValueError` on non-4D inputs — the spatial cut requires H and W dimensions.

### moe_train_step_factory

```python
from nnx import moe_train_step_factory, MoELinear

step_fn = moe_train_step_factory(aux_weight=0.01)
model.train(params=..., train_step_fn=step_fn)
```

Standard supervised forward plus Switch-style load-balancing auxiliary loss summed from each `MoELinear` layer's `last_aux_loss`. The model's `nn.Module` must contain at least one `MoELinear` layer.

### jepa_train_step_factory

```python
from nnx import jepa_train_step_factory, build_target_encoder

target_enc = build_target_encoder(model.net, momentum=0.996)
step_fn = jepa_train_step_factory(target_encoder=target_enc, mask_fn=my_mask_fn)
model.train(params=..., train_step_fn=step_fn)
```

I-JEPA self-supervised pretraining. `mask_fn(n_patches, device) -> (context_mask, target_mask)` returns two `BoolTensor[n_patches]`. The target encoder is an EMA copy updated via `update_ema`. See [[I-JEPA]] for the full walkthrough.

### dpo_train_step_factory

```python
from nnx import dpo_train_step_factory

ref_model = NNModel.from_checkpoint(run_id="abc123", which="best")
step_fn = dpo_train_step_factory(ref_model=ref_model, beta=0.1)
model.train(params=..., train_step_fn=step_fn)
```

Direct Preference Optimization. `ref_model` is a frozen reference policy (typically the SFT checkpoint). The dataloader must yield `(prompt, chosen, rejected)` triples. See [[DPO]] for the full walkthrough.

### diffusion_train_step_factory

```python
from nnx import NoiseSchedulers, diffusion_train_step_factory

schedule = NoiseSchedulers.LINEAR(T=200)
step_fn  = diffusion_train_step_factory(schedule)
model.train(params=..., train_step_fn=step_fn)
```

DDPM noise-prediction: samples `t ~ Uniform[0, T)`, adds noise `ε`, predicts noise via `net(x_t, t)`, backprops MSE. See [[Diffusion]] for the end-to-end recipe.

### qat_train_step_factory

```python
from nnx import qat_train_step_factory, QATLifecycleCallback

step_fn = qat_train_step_factory()                   # wraps default_train_step
# or pass a custom base step:
step_fn = qat_train_step_factory(base_step=my_step_fn)

model.train(
    params=...,
    train_step_fn=step_fn,
    callbacks=[QATLifecycleCallback()],
)
```

Wraps `base_step` (defaults to `default_train_step`) to run against a fake-quantized model. Pair with `QATLifecycleCallback` which calls `prepare()` at train start and `convert()` at train end. Requires `pip install "thekaveh-nnx[quantize]"`. See [[Quantization]] for the full recipe.

### text_contrastive_train_step_factory

```python
from nnx import text_contrastive_train_step_factory
from nnx import NNTokenizerParams

step_fn = text_contrastive_train_step_factory(
    tokenizer_params=NNTokenizerParams(...),
    temperature=0.07,
)
model.train(params=..., train_step_fn=step_fn)
```

Text-pair contrastive learning. The dataloader must yield `(anchors: list[str], positives: list[str])` pairs. Uses NT-Xent loss (`nt_xent_loss`), making it the text-aware sibling of `simclr_train_step_factory`. See [[Embeddings-and-FAISS]] for the domain-embedder recipe.

## Hook contract

Each factory-produced step function receives a `TrainStepContext` and is responsible for the full per-batch update: `zero_grad` / forward / loss / backward / `optimizer.step` / NaN guard / gradient clipping. The context provides `ctx.grad_clip_norm`, `ctx.accumulate_grad_batches`, and `ctx.scaler` (AMP). The paradigm factories use a shared `finalize_step` helper (`nnx._step_helpers`) which handles the NaN guard and honors `ctx.grad_clip_norm`; AMP (`ctx.scaler`) is not yet supported inside paradigm steps and will raise a clear `ValueError` if requested on CUDA.

The rest of the training loop — scheduler, callbacks, checkpoint cadence, val loop, incremental save — is unaffected by which step fn you pass.

## See it in practice

Worked end-to-end in [ml-lab](https://github.com/thekaveh/ml-lab):

- [knowledge_distillation-mnist-ffnn-pytorch](https://github.com/thekaveh/ml-lab/blob/main/knowledge_distillation-mnist-ffnn-pytorch/notebook.ipynb) — uses `born_again_train` (which calls `kd_train_step_factory` internally) for iterated self-distillation on MNIST.

## See also

- [[Training-Paradigms]] — KD, SimCLR, Mixup, CutMix, MoE in depth
- [[I-JEPA]] — masked-patch self-supervised pretraining
- [[DPO]] — preference fine-tuning
- [[Diffusion]] — DDPM end-to-end
- [[Quantization]] — QAT recipe
- [[Embeddings-and-FAISS]] — text-contrastive embedder
- [[Training-Loop-and-Callbacks]] — the hook's full contract (`TrainStepContext`, `TrainStepFn`)
- [API reference](https://thekaveh.github.io/NNx/api/) · [source: paradigms](https://github.com/thekaveh/NNx/blob/main/src/nnx/paradigms/)
