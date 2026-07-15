# Semantic Pullbacks for Captum

Semantic Pullbacks (SP) are post-hoc explanations based on **softened adjoint
transport** instead of raw gradients. A deep network is viewed as an
input-conditioned affine operator `f(x) = W(x) x`; the *pullback* of an output
selector `u` is the adjoint `ν_u(x) = W(x)ᵀ u`. Unlike the gradient, the
pullback does **not** differentiate through the input-dependence of the gates,
routing, normalization statistics, or attention weights. SP softens this adjoint
in the **backward pass only** (the forward output of the model is left exactly
unchanged) to recover weak-but-coherent feature components, and optionally
strengthens locally preferred directions with a few steps of *Pullback Ascent*.

The method provides a unifying view over previously disparate ideas — gradient
smoothing (SmoothGrad/FusionGrad), B-cos-style alignment, feature accentuation,
robust optimization, and normalization effects — and yields strong improvements
both **qualitatively** (perceptual alignment, coherent counterfactuals) and
**quantitatively** over gradient-based methods, most notably on **Infidelity**
and **Max Sensitivity**, across CNNs (ResNet, VGG) and transformers (PVT).

> **Disclaimer.** This is an independent, third-party integration. The authors
> of this Captum port are **not** the authors of the underlying method or of its
> reference implementation. The method, its motivation, and all empirical claims
> belong to the original authors — please cite their work:
> M. Satkiewicz, R. Corizzo, M. Pietroń, *"Pulling Back the Curtain on Deep
> Networks"*, arXiv:2507.22832.

## Quick start

```python
import torch
from torchvision.models import resnet50
from captum.attr import SoftPullback, PullbackAscent

model = resnet50(weights="IMAGENET1K_V2").eval()

# Soft Pullback: one softened-adjoint backward pass (attribution / saliency).
sp = SoftPullback(model, temperatures={torch.nn.ReLU: 0.6, torch.nn.MaxPool2d: 0.3})
attr = sp.attribute(inputs, target=class_idx)          # shape == inputs.shape

# Pullback Ascent: a few ascent steps -> class-conditional counterfactual.
pa = PullbackAscent(model)
delta = pa.attribute(inputs, target=class_idx, n_steps=5, step_size=20.0)
# Gradient Ascent baseline:
delta_grad = pa.attribute(inputs, target=class_idx, soft=False)
```

`SoftPullback`/`PullbackAscent` install *forward-preserving* backward-only
surrogates into the model in place at construction time. The soft backward is
only active during an `attribute(...)` call; outside of it the model behaves
exactly as the original. Call
`captum.attr._core.semantic_pullbacks.remove_surrogates_(model)` to restore the
original module classes.

## Supported layers (soft adjoints)

| Layer | Soft adjoint (backward only) |
|---|---|
| `nn.ReLU` | gate softened with Normal CDF `Φ(z/τ)` |
| `nn.SiLU` / HF SiLU | gate `σ(z/τ)` |
| `nn.GELU` / HF GELU family | gate `Φ(z/τ)` |
| `nn.MaxPool2d` | soft (softmax) routing of the cotangent |
| `nn.LayerNorm`, `nn.RMSNorm` | block gradient through the normalization statistics |
| `nn.MultiheadAttention` | temperature-softened attention in backward |
| functional SDPA (`F.scaled_dot_product_attention`) | block backward through softmax and Q/K, flow through V (LLM/transformer attention) |
| `LayerNorm2d` (torchvision), `pvt_v2.Attention` (timm) | registered if the library is installed |

`torchvision`, `timm`, and `transformers` are **optional**: their surrogates are
registered only when the library is importable.

### Language models

Transformer/LLM blocks are covered by: RMSNorm, the HuggingFace GELU/SiLU
activation modules (SwiGLU MLPs use `nn.SiLU`, already covered), and the
functional SDPA adjoint (`patch_sdpa=True`, on by default). The SDPA patch
rebinds `torch.nn.functional.scaled_dot_product_attention` **only** for the
duration of the soft backward pass; it therefore covers any model that calls
attention by that qualified name (the HuggingFace SDPA attention path).

## Warnings and gradient fallback

If the model contains a nonlinear / normalization / attention layer for which no
soft adjoint is registered, a warning is emitted at construction time and that
layer's backward simply **falls back to the standard gradient**. This is safe
(you still get a valid attribution), but if you want adjoint transport through
that layer you should implement a custom surrogate (below). Pass
`warn_unsupported=False` to silence the check.

## Adding a custom backward for a new layer (client side)

Two mechanisms, depending on the layer.

### 1. A module class → register a `SurrogateModule`

Subclass `SurrogateModule` **and** the target layer, keep the forward exact, and
soften the backward using one of the standard patterns (Forward Gradient
Injection, the strike-through trick, or detach-based gradient blocking). Then
register it:

```python
from torch import nn, Tensor
from captum.attr._core.semantic_pullbacks import (
    SurrogateModule, register_surrogate,
)

class MyNorm(nn.Module):
    ...  # your existing layer

class SurrogateMyNorm(SurrogateModule, MyNorm):
    def forward(self, x: Tensor) -> Tensor:
        out = super().forward(x)             # exact forward (unchanged)
        if self.standard_backward:
            return out
        # example: block gradient through some internal statistic `s`
        # by recomputing `out` with `s.detach()`, then strike-through:
        soft = self._forward_with_detached_stats(x)
        return soft - soft.detach() + out.detach()

register_surrogate(MyNorm, SurrogateMyNorm, default_temperature=1.0)
```

For an **element-wise activation** `ϕ(z) = z·g(z)` it is even simpler — subclass
`SurrogateActivation` and only provide the softened gate; the exact forward is
inherited:

```python
from captum.attr._core.semantic_pullbacks._surrogates import (
    SurrogateActivation, normal_cdf,
)

class SurrogateMyGELU(SurrogateActivation, MyGELU):
    def backward_gradient(self, x):        # the soft gate ~g(z; τ)
        return normal_cdf(x, self.temperature)

register_surrogate(MyGELU, SurrogateMyGELU, default_temperature=1.0)
```

Building blocks available for custom backwards:

- **Forward Gradient Injection (FGI):** forward returns `ϕ(z)`, backward
  multiplies the cotangent by the soft gate `g̃(z; τ)`.
- **Strike-through trick:** `y = a - a.detach() + b.detach()` — forward value is
  `b`, backward flows through `a`.
- **Detach-based blocking:** `stat.detach()` to stop gradient through statistics
  / routing weights while keeping the forward exact.

### 2. A functional op (e.g. custom attention)

If attention (or another op) is computed functionally rather than as a module,
wrap or monkeypatch the function for the soft-backward window, following
[`_attention.py`](./_attention.py) (the SDPA adjoint) as a template.

## References

- Paper: arXiv:2507.22832 (Appendix A: layer-wise soft adjoints; Appendix B:
  PyTorch implementation details; Appendix E: evaluation metrics).
- Reference implementation: the `SemanticPullbacks` repository by the paper's
  authors.
