<!-- source: docs/jepa.md, src/nnx/paradigms/jepa.py, src/nnx/nn/vit.py -->

# I-JEPA — Joint Embedding Predictive Architecture

NNx ships I-JEPA (Assran et al., CVPR 2023) as a `TrainStepFn` factory alongside the other self-supervised paradigms. JEPA predicts in **latent space** (no decoder, no pixel-reconstruction loss) and avoids representation collapse via an EMA target encoder whose weights are never touched by the optimizer.

The shipped implementation is sized for "verify-the-plumbing on a laptop, run a ViT-S for a few epochs on 32×32 images" — not a SOTA reproduction.

## How a Step Runs

```
1. mask_fn(n_patches, device) → (ctx_mask_1d, tgt_mask_1d)
2. context_embeds = model.net(x, mask=ctx_mask)
3. with torch.no_grad():
       target_embeds = target_encoder(x)[:, target_positions, :]
4. predicted    = predictor(context_embeds, ctx_positions, tgt_positions)
5. loss         = MSE(predicted, target_embeds)
6. finalize_step(loss)              # NaN guard + grad-clip + optimizer.step()
7. update_ema(model.net, target_encoder, ema_momentum)
```

The EMA target encoder is never in the optimizer. Its weights drift toward the context encoder's weights at rate `ema_momentum` after each step.

## Public Surface

| Symbol | Notes |
|---|---|
| `nnx.ViTNN` | Small Vision Transformer encoder. Patch-embed conv + learned pos embeds + CLS + N pre-norm blocks (RMSNorm + bidirectional MHA + SwiGLU). `forward(x, mask=None)` accepts an optional `BoolTensor[B, n_patches]` mask — `True` = keep — so masked patches never enter attention. |
| `nnx.ViTBlock` | Single pre-norm ViT block. Reused by `JEPAPredictor`. |
| `nnx.JEPAPredictor` | Small predictor module mapping `(context_embeds, context_positions, target_positions) → predicted_target_embeds`. Uses its own (smaller) hidden width + position embeddings + a learned mask token. Constructor params: `embed_dim, n_patches, predictor_dim=None, n_layers, n_heads, ffn_mult` (default `4`). |
| `nnx.build_target_encoder(source)` | Deep-copy `source`, freeze every param (`requires_grad=False`), pin to `eval()`. The factory freezes again defensively. |
| `nnx.update_ema(source, target, momentum)` | In-place EMA update: `target ← momentum · target + (1 − momentum) · source`. Name-keyed against the target's params so a source with extra submodules (the predictor-under-model.net idiom) works correctly. |
| `nnx.random_block_mask(n_patches, grid_size, …)` | Sample one rectangular block as the prediction target. Returns `(context_mask, target_mask)` 1-D BoolTensors. |
| `nnx.jepa_train_step_factory(target_encoder, predictor, mask_fn, *, ema_momentum=0.996)` | Returns a `TrainStepFn` for `NNModel.train(..., train_step_fn=...)`. |

## Quickstart

```python
import torch
from torch.utils.data import DataLoader, TensorDataset

from nnx import (
    Activations, Devices, Losses, Nets,
    NNModel, NNModelParams, NNOptimParams, NNParams, NNSchedulerParams, NNTrainParams, Optims,
    ViTNN, JEPAPredictor,
    build_target_encoder, jepa_train_step_factory, random_block_mask, set_seed,
)

set_seed(0)

# Synthetic 32x32 batch — JEPA is self-supervised, labels are ignored.
loader = DataLoader(
    TensorDataset(torch.randn(64, 3, 32, 32), torch.zeros(64, dtype=torch.long)),
    batch_size=8,
)

# NNModel with a placeholder NNParams; the real net is the ViT below.
model = NNModel(
    net_params=NNParams(
        input_dim=3 * 32 * 32, output_dim=64, hidden_dims=[64],
        dropout_prob=0.0, activation=Activations.RELU,
    ),
    params=NNModelParams(net=Nets.FEED_FWD, device=Devices.CPU, loss=Losses.CROSS_ENTROPY),
)

# Swap in the trainable ViT context encoder.
model.net = ViTNN(image_size=32, patch_size=4, in_channels=3,
                  d_model=64, n_layers=4, n_heads=4).to(model.device)

# EMA target + predictor (registered under model.net so the optimizer
# trains both encoder and predictor jointly).
target_encoder = build_target_encoder(model.net)
predictor = JEPAPredictor(embed_dim=model.net.d_model,
                          n_patches=model.net.n_patches,
                          predictor_dim=32, n_layers=2, n_heads=2)
model.net.add_module("_jepa_predictor", predictor)

# One random block per step, shared across the batch.
GRID = 32 // 4
def mask_fn(n_p, device):
    return random_block_mask(n_patches=n_p, grid_size=GRID, device=device)

run = model.train(
    params=NNTrainParams(
        n_epochs=3, train_loader=loader,
        optim=NNOptimParams(name=Optims.ADAM, max_lr=5e-4,
                            momentum=(0.9, 0.999), weight_decay=1e-4),
        scheduler=NNSchedulerParams(min_lr=1e-7, factor=0.5,
                                    patience=2, cooldown=1, threshold=1e-3),
    ),
    train_step_fn=jepa_train_step_factory(
        target_encoder=target_encoder,
        predictor=predictor,
        mask_fn=mask_fn,
        ema_momentum=0.996,
    ),
)
```

The full example with an optional CIFAR-10 download lives in [`examples/16_ijepa_cifar10.py`](https://github.com/thekaveh/NNx/blob/main/examples/16_ijepa_cifar10.py).

## `ViTNN` — Small Vision Transformer

A dedicated ViT encoder for image patches. It uses **bidirectional self-attention** and **learned absolute position embeddings** — distinct from `TransformerNN` (the LM path), which uses causal masking + RoPE.

```python
from nnx import ViTNN

net = ViTNN(
    image_size=32,    # H == W (square images)
    patch_size=4,     # patch grid: (32/4)² = 64 patches
    in_channels=3,
    d_model=64,
    n_layers=4,
    n_heads=4,
)
# net.n_patches == 64
# net.d_model   == 64
```

`forward(x, mask=None)`: accepts an optional boolean mask of shape `(B, n_patches)` where `True` means "keep this patch". Masked patches are excluded from the attention computation so the context encoder never "leaks" target information.

## `ViTBlock`

Single pre-norm transformer block (RMSNorm + bidirectional MHA + SwiGLU FFN). Reused inside both `ViTNN` and `JEPAPredictor`.

## `JEPAPredictor`

A smaller transformer that maps context embeddings at known positions to predicted target embeddings at query positions. It uses its own position embeddings and a learned `mask_token` that stands in for target positions where no context embedding is available.

```python
predictor = JEPAPredictor(
    embed_dim=64,        # must match ViTNN.d_model
    n_patches=64,        # must match ViTNN.n_patches
    predictor_dim=32,    # predictor's own hidden width (smaller than embed_dim)
    n_layers=2,
    n_heads=2,
)
```

## `build_target_encoder(source)`

Deep-copy `source`, freeze every parameter (`requires_grad=False`), and pin the copy to `eval()`. The copy's weights track the trainable encoder only via `update_ema` — the optimizer never touches it.

## `update_ema(source, target, momentum)`

In-place EMA update keyed by parameter name:

```
target_param ← momentum · target_param + (1 − momentum) · source_param
```

Name-keying means a source with extra submodules (the predictor attached as `model.net._jepa_predictor`) correctly leaves the target's params alone. Mismatches where a target param is missing on the source raise — that's a real bug.

## `random_block_mask(n_patches, grid_size, …)`

Sample one rectangular block as the prediction target on a 2-D patch grid:

```python
ctx_mask, tgt_mask = random_block_mask(n_patches=64, grid_size=8, device="cpu")
# Returns two 1-D BoolTensors of length n_patches.
# ctx_mask: True = context (fed to encoder); tgt_mask: True = target.
```

Kept-counts per batch row must agree — all images in the batch share the same mask — so `ViTNN.forward` can stack the kept patches into a rectangular tensor.

## `jepa_train_step_factory(target_encoder, predictor, mask_fn, *, ema_momentum)`

| Argument | Default | Notes |
|---|---|---|
| `target_encoder` | required | Built via `build_target_encoder`. Not in the optimizer. |
| `predictor` | required | `JEPAPredictor`. Should be attached as a submodule of `model.net`. |
| `mask_fn` | required | `(n_patches, device) → (ctx_mask, tgt_mask)`. |
| `ema_momentum` | `0.996` | Target ← momentum · target + (1−momentum) · source. |

## Design Notes

### Why a separate `ViTNN` instead of reusing `TransformerNN`

`TransformerNN` (the LM path; see [[Language-Modeling]]) uses `MultiHeadCausalAttention` with a causal mask + RoPE on Q/K — both wrong for vision tokens (which need bidirectional attention and learned absolute positions). Rather than add a parameter that vision callers must remember to flip, `ViTNN` ships a sibling `_MultiHeadSelfAttention` and reuses the parts that generalize (`RMSNorm`, `SwiGLU`).

### Why a single block mask per step

The reference I-JEPA samples 4 target blocks per image. The shipped `random_block_mask` samples 1 — enough for the demo, and forced to share the mask across the batch so the encoder can form a rectangular tensor. Users who want the 4-block recipe can compose four calls inside a custom `mask_fn`; the only hard constraint is that **kept-counts per batch row must agree**.

### EMA update is name-keyed, not positional

`update_ema` walks `target.named_parameters()` and looks each name up on the source. Predictor params appear on source (via `model.net._jepa_predictor`) but not on the target, so the EMA correctly leaves them alone.

### Loss reporting

JEPA has no classification metric. The returned `NNEvaluationDataPoint` reports the L2 loss in both `.loss` and `.error` so `BEST` checkpoint tracking and `ReduceLROnPlateau` have a signal to lock onto.

### Sharp Edges

- **`NNModelParams.mixed_precision=True`** is rejected — AMP requires per-loss scaler bookkeeping that the custom JEPA step doesn't implement.
- **`NNOptimParams.accumulate_grad_batches != 1`** is also rejected. JEPA's reference recipe uses large batches rather than accumulation.
- **Resume-from-checkpoint** only restores `model.net`. The EMA target encoder is not on the standard checkpoint path. Use `torch.save(target_encoder.state_dict(), ...)` alongside the NNx checkpoint if you need exact-resume continuity.

## Reference

| Symbol | Where defined | Signature |
|---|---|---|
| `ViTNN` | `nnx` | `(image_size, patch_size, in_channels, d_model, n_layers, n_heads)` |
| `ViTBlock` | `nnx` | Single pre-norm block used inside `ViTNN` and `JEPAPredictor`. |
| `JEPAPredictor` | `nnx` | `(embed_dim, n_patches, predictor_dim, n_layers, n_heads)` |
| `build_target_encoder` | `nnx` | `(source: nn.Module) -> nn.Module` |
| `update_ema` | `nnx` | `(source, target, momentum: float) -> None` |
| `random_block_mask` | `nnx` | `(n_patches, grid_size, …) -> (BoolTensor, BoolTensor)` |
| `jepa_train_step_factory` | `nnx` | `(target_encoder, predictor, mask_fn, *, ema_momentum=0.996) -> TrainStepFn` |

## See also

- [[Training-Paradigms]] — other `TrainStepFn` factories (KD, SimCLR, Mixup, CutMix, MoE)
- [[Networks]] — `ViTNN` in the context of the full network catalog
- [[DPO]] — preference-pair fine-tuning (another paradigm step factory)
- [API reference](https://thekaveh.github.io/NNx/api/) · [source](https://github.com/thekaveh/NNx/blob/main/src/nnx/paradigms/jepa.py) · [example](https://github.com/thekaveh/NNx/blob/main/examples/16_ijepa_cifar10.py)
