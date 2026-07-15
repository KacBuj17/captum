#!/usr/bin/env python3

# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

# pyre-strict

r"""Backward-only *soft adjoint* surrogates for Semantic Pullbacks.

Each surrogate keeps the **forward** computation of the wrapped layer identical
to the original module, while replacing its **backward** (vector-Jacobian
product) with a softened adjoint. Softening is controlled by a temperature
``tau`` per layer type. See Appendix A of the paper for the layer-wise
definitions.

The surrogates are installed in-place by swapping ``module.__class__`` with the
corresponding surrogate subclass (a subclass of the original layer type), so the
model's parameters and forward outputs are preserved. Set ``standard_backward``
to ``True`` to make a surrogate behave exactly like the original layer again.

Adding support for a new layer from client code
-----------------------------------------------
Subclass :class:`SurrogateModule` (or one of the activation helpers) so that it
also subclasses the target layer type, implement the softened backward, and
register it::

    class MySurrogate(SurrogateModule, MyLayer):
        def forward(self, x):
            out = super().forward(x)
            if self.standard_backward:
                return out
            ...  # strike-through / FGI / detach-based soft backward
            return soft_out

    register_surrogate(MyLayer, MySurrogate, default_temperature=1.0)

See also the ``forward``/``backward`` patterns used by the built-in surrogates
below (Forward Gradient Injection, the strike-through trick, and detach-based
gradient blocking; cf. Appendix B of the paper).
"""

import math
import warnings
from typing import Callable, Dict, Optional, Tuple, Type

import torch
import torch.nn.functional as F
from torch import nn, Tensor


def normal_cdf(x: Tensor, temp: float = 1.0) -> Tensor:
    return 0.5 * (1 + torch.erf(x / (math.sqrt(2) * temp)))


# -----------------------------------------------------------------------------
# Base surrogate machinery
# -----------------------------------------------------------------------------
class SurrogateModule(nn.Module):
    r"""Mixin turning a standard layer into a backward-only soft adjoint.

    Surrogates are never instantiated directly; instead an existing module is
    re-classed in place via :meth:`replace_class_with_surrogate`, preserving its
    parameters and buffers.
    """

    def __init__(
        self,
        *args: object,
        temperature: Optional[float] = 1.0,
        standard_backward: bool = False,
        **kwargs: object,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.temperature = temperature
        self.standard_backward = standard_backward

    def extra_repr(self) -> str:
        ret = super().extra_repr()
        if ret:
            ret += ", "
        return (
            f"{ret}standard_backward={self.standard_backward}, "
            f"temperature={self.temperature}"
        )

    @classmethod
    def replace_class_with_surrogate(
        cls,
        module: nn.Module,
        temperature: Optional[float] = 1.0,
        standard_backward: bool = False,
    ) -> None:
        # Record the exact original class so it can be restored unambiguously,
        # even for surrogate subclasses (e.g. channels-first LayerNorm2d).
        if not isinstance(module, SurrogateModule):
            module._sp_base_class = module.__class__
        module.__class__ = cls
        module.temperature = temperature
        module.standard_backward = standard_backward


class FGIModule(SurrogateModule):
    r"""Forward Gradient Injection for element-wise layers.

    The forward returns the true activation ``step``; the backward multiplies the
    incoming cotangent by :meth:`backward_gradient` (the softened gate) instead of
    the exact derivative.
    """

    def backward_gradient(self, x: Tensor) -> Tensor:
        raise NotImplementedError

    def forward(self, x: Tensor) -> Tensor:
        step = super().forward(x)

        if self.standard_backward:
            return step

        grad = self.backward_gradient(x)

        mul = x * grad.detach()
        # Strike-through: forward value is `step`, backward flows through `mul`.
        y = mul - mul.detach() + step.detach()

        return y


class SurrogateActivation(FGIModule):
    @classmethod
    def replace_class_with_surrogate(
        cls, module: nn.Module, *args: object, **kwargs: object
    ) -> None:
        super().replace_class_with_surrogate(module, *args, **kwargs)
        # In-place activations would corrupt the strike-through arithmetic.
        module.inplace = False


class SurrogateReLU(SurrogateActivation, nn.ReLU):
    def backward_gradient(self, x: Tensor) -> Tensor:
        # Softened gate: expected ReLU mask under local Gaussian preactivations.
        return normal_cdf(x, self.temperature)


class SurrogateSiLU(SurrogateActivation, nn.SiLU):
    def backward_gradient(self, x: Tensor) -> Tensor:
        # Adjoint of the dynamic-linear factor z -> sigma(z) z (temperature-scaled).
        return F.sigmoid(x / self.temperature)


class SurrogateGELU(SurrogateActivation, nn.GELU):
    def backward_gradient(self, x: Tensor) -> Tensor:
        return normal_cdf(x, self.temperature)


class SoftMaxPool2d(SurrogateModule, nn.MaxPool2d):
    def forward(self, x: Tensor) -> Tensor:
        B, C, H, W = x.shape
        kH = kW = self.kernel_size

        x_unf = F.unfold(
            x, kernel_size=self.kernel_size, stride=self.stride, padding=self.padding
        )
        x_unf = x_unf.view(B, C, kH * kW, -1)

        weights = F.softmax(x_unf / self.temperature, dim=2)

        if not self.standard_backward:
            # Detach routing weights: distribute the cotangent softly but do not
            # differentiate through the routing itself (generally works better).
            weights = weights.detach()

        pooled = (x_unf * weights).sum(dim=2)

        out_H = (H + 2 * self.padding - kH) // self.stride + 1
        out_W = (W + 2 * self.padding - kW) // self.stride + 1
        return pooled.view(B, C, out_H, out_W)


class SurrogateMaxPool2d(SoftMaxPool2d):
    def forward(self, x: Tensor) -> Tensor:
        hard = F.max_pool2d(
            x,
            self.kernel_size,
            self.stride,
            self.padding,
            self.dilation,
            ceil_mode=self.ceil_mode,
            return_indices=self.return_indices,
        )

        if self.standard_backward:
            return hard

        soft = super().forward(x)

        # Strike-through: exact hard-pool forward, soft-routing backward.
        return hard.detach() + (soft - soft.detach())


class SurrogateLayerNorm(SurrogateModule, nn.LayerNorm):
    def forward(self, x: Tensor) -> Tensor:
        D = len(self.normalized_shape)
        dims = tuple(range(x.dim() - D, x.dim()))

        mean = x.mean(dim=dims, keepdim=True)
        # Biased variance, matching nn.LayerNorm.
        var = x.var(dim=dims, keepdim=True, unbiased=False)

        if not self.standard_backward:
            # Block gradient flow through the normalization statistics.
            mean = mean.detach()
            var = var.detach()

        inv_std = torch.rsqrt(var + self.eps)
        x_hat = (x - mean) * inv_std

        if self.elementwise_affine:
            if self.weight is not None:
                x_hat = x_hat * self.weight
            if self.bias is not None:
                x_hat = x_hat + self.bias

        return x_hat


if hasattr(nn, "RMSNorm"):

    class SurrogateRMSNorm(SurrogateModule, nn.RMSNorm):  # type: ignore[misc]
        r"""RMSNorm (Llama/Mistral/Qwen/Gemma-style) soft adjoint.

        Like LayerNorm, RMSNorm is treated as a non-gating operation: in soft
        mode the gradient through the root-mean-square statistic is blocked and
        the signal is backpropagated using the cached statistic.
        """

        def forward(self, x: Tensor) -> Tensor:
            D = len(self.normalized_shape)
            dims = tuple(range(x.dim() - D, x.dim()))

            eps = self.eps if self.eps is not None else torch.finfo(x.dtype).eps
            ms = x.pow(2).mean(dim=dims, keepdim=True)

            if not self.standard_backward:
                # Block gradient flow through the normalization statistic.
                ms = ms.detach()

            x_hat = x * torch.rsqrt(ms + eps)

            if self.elementwise_affine and self.weight is not None:
                x_hat = x_hat * self.weight

            return x_hat


class SurrogateMultiheadAttention(SurrogateModule, nn.MultiheadAttention):
    def forward(
        self, query: Tensor, key: Tensor, value: Tensor, *args: object, **kwargs: object
    ) -> object:
        orig, attn_weights = super().forward(query, key, value, *args, **kwargs)

        if self.standard_backward:
            return orig, attn_weights

        squery = query / self.temperature
        skey = key / self.temperature
        # Do not pass gradients through the temperature scaling itself.
        squery = squery.detach() + (query - query.detach())
        skey = skey.detach() + (key - key.detach())

        softer, _ = super().forward(squery, skey, value, *args, **kwargs)

        # Strike-through: exact attention forward, temperature-softened backward.
        ret = softer - softer.detach() + orig.detach()
        return ret, attn_weights


# -----------------------------------------------------------------------------
# Optional third-party layer surrogates (torchvision / timm)
# -----------------------------------------------------------------------------
# Populated lazily so that Captum keeps torchvision/timm as *optional* deps.
SURROGATE_CLASS_MAP: Dict[
    Type[nn.Module], Tuple[Type[SurrogateModule], Optional[float]]
] = {
    nn.ReLU: (SurrogateReLU, 0.6),
    nn.SiLU: (SurrogateSiLU, 1.6),
    nn.GELU: (SurrogateGELU, 1.0),
    nn.MaxPool2d: (SurrogateMaxPool2d, 0.3),
    nn.LayerNorm: (SurrogateLayerNorm, None),
    nn.MultiheadAttention: (SurrogateMultiheadAttention, 1.0),
}

if hasattr(nn, "RMSNorm"):
    SURROGATE_CLASS_MAP[nn.RMSNorm] = (SurrogateRMSNorm, None)


def _register_optional_surrogates() -> None:
    try:
        from torchvision.models.convnext import LayerNorm2d

        class SurrogateLayerNorm2d(SurrogateLayerNorm):
            # Channels-first LayerNorm used e.g. in torchvision convnext.
            def forward(self, x: Tensor) -> Tensor:
                x = x.permute(0, 2, 3, 1)
                x = super().forward(x)
                x = x.permute(0, 3, 1, 2)
                return x

        SURROGATE_CLASS_MAP.setdefault(LayerNorm2d, (SurrogateLayerNorm2d, None))
    except Exception:  # pragma: no cover - torchvision is optional
        pass

    try:
        from timm.models.pvt_v2 import Attention as PVTAttention

        class SurrogatePVTAttention(SurrogateModule, PVTAttention):
            def forward(self, x: Tensor, feat_size: object) -> Tensor:
                B, N, C = x.shape
                H, W = feat_size
                q = self.q(x).reshape(B, N, self.num_heads, -1).permute(0, 2, 1, 3)

                if self.pool is not None:
                    x = x.permute(0, 2, 1).reshape(B, C, H, W)
                    x = self.sr(self.pool(x)).reshape(B, C, -1).permute(0, 2, 1)
                    x = self.norm(x)
                    x = self.act(x)
                    kv = (
                        self.kv(x)
                        .reshape(B, -1, 2, self.num_heads, self.head_dim)
                        .permute(2, 0, 3, 1, 4)
                    )
                elif self.sr is not None:
                    x = x.permute(0, 2, 1).reshape(B, C, H, W)
                    x = self.sr(x).reshape(B, C, -1).permute(0, 2, 1)
                    x = self.norm(x)
                    kv = (
                        self.kv(x)
                        .reshape(B, -1, 2, self.num_heads, self.head_dim)
                        .permute(2, 0, 3, 1, 4)
                    )
                else:
                    kv = (
                        self.kv(x)
                        .reshape(B, -1, 2, self.num_heads, self.head_dim)
                        .permute(2, 0, 3, 1, 4)
                    )
                k, v = kv.unbind(0)

                q = q * self.scale
                attn = q @ k.transpose(-2, -1)

                if self.standard_backward:
                    attn = attn.softmax(dim=-1)
                    attn = self.attn_drop(attn)
                    x = attn @ v
                else:
                    soft_attn = attn / self.temperature

                    attn = attn.softmax(dim=-1)
                    attn = self.attn_drop(attn)

                    soft_attn = soft_attn.softmax(dim=-1)
                    soft_attn = self.attn_drop(soft_attn)

                    # Block gradient flow through the routing (softmax) weights.
                    attn = attn.detach()
                    soft_attn = soft_attn.detach()

                    x = attn @ v
                    soft_x = soft_attn @ v

                    # Strike-through: exact forward, softened-routing backward.
                    x = soft_x - soft_x.detach() + x.detach()

                x = x.transpose(1, 2).reshape(B, N, C)
                x = self.proj(x)
                x = self.proj_drop(x)
                return x

        SURROGATE_CLASS_MAP.setdefault(PVTAttention, (SurrogatePVTAttention, 1.0))
    except Exception:  # pragma: no cover - timm is optional
        pass

    _register_hf_activations()


# HuggingFace transformers custom activation modules (element-wise). Each is a
# GELU- or SiLU-family gate; we keep the module's exact forward and only inject
# the softened gate in the backward pass (Forward Gradient Injection). Value is
# the default temperature.
_HF_GELU_ACTIVATIONS = (
    "GELUActivation",
    "NewGELUActivation",
    "FastGELUActivation",
    "QuickGELUActivation",
    "ClippedGELUActivation",
    "PytorchGELUTanh",
    "AccurateGELUActivation",
)
_HF_SILU_ACTIVATIONS = ("SiLUActivation",)


def _register_hf_activations() -> None:
    try:
        from transformers import activations as hf_acts
    except Exception:  # pragma: no cover - transformers is optional
        return

    def _make_surrogate(
        base_cls: Type[nn.Module],
        gate_fn: Callable[[nn.Module, Tensor], Tensor],
        temp: float,
    ) -> None:
        def backward_gradient(self: nn.Module, x: Tensor) -> Tensor:
            return gate_fn(self, x)

        surrogate = type(
            "Surrogate" + base_cls.__name__,
            (SurrogateActivation, base_cls),
            {"backward_gradient": backward_gradient},
        )
        SURROGATE_CLASS_MAP.setdefault(base_cls, (surrogate, temp))

    def _gelu_gate(module: nn.Module, x: Tensor) -> Tensor:
        return normal_cdf(x, module.temperature)

    def _silu_gate(module: nn.Module, x: Tensor) -> Tensor:
        return F.sigmoid(x / module.temperature)

    for name in _HF_GELU_ACTIVATIONS:
        base = getattr(hf_acts, name, None)
        if isinstance(base, type) and issubclass(base, nn.Module):
            _make_surrogate(base, _gelu_gate, 1.0)

    for name in _HF_SILU_ACTIVATIONS:
        base = getattr(hf_acts, name, None)
        if isinstance(base, type) and issubclass(base, nn.Module):
            _make_surrogate(base, _silu_gate, 1.6)


_register_optional_surrogates()


def register_surrogate(
    base_cls: Type[nn.Module],
    surrogate_cls: Type[SurrogateModule],
    default_temperature: Optional[float] = 1.0,
) -> None:
    r"""Register a client-provided surrogate for a custom layer type.

    Args:
        base_cls: the layer class to match in a model (e.g. ``MyActivation``).
        surrogate_cls: a :class:`SurrogateModule` subclass that *also* subclasses
            ``base_cls`` and implements the softened backward.
        default_temperature: temperature used when the caller does not override
            it; ``None`` means the layer has no temperature.
    """
    if not issubclass(surrogate_cls, SurrogateModule):
        raise TypeError("surrogate_cls must subclass SurrogateModule")
    if not issubclass(surrogate_cls, base_cls):
        raise TypeError("surrogate_cls must also subclass base_cls")
    SURROGATE_CLASS_MAP[base_cls] = (surrogate_cls, default_temperature)


# -----------------------------------------------------------------------------
# Installation / toggling helpers
# -----------------------------------------------------------------------------
def _extract_base_class(module: nn.Module) -> Optional[Type[nn.Module]]:
    # ``module`` may already be a surrogate subclass.
    for cls in SURROGATE_CLASS_MAP:
        if isinstance(module, cls):
            return cls
    return None


def install_surrogates_(
    module: nn.Module,
    temperatures: Optional[Dict[Type[nn.Module], Optional[float]]] = None,
    standard_backward: bool = True,
    fill_default_temperatures: bool = True,
) -> None:
    r"""Recursively install soft-adjoint surrogates into ``module`` in place.

    Only forward-preserving class swaps are performed. With
    ``standard_backward=True`` (default) the installed surrogates behave exactly
    like the original layers until soft mode is enabled via
    :func:`set_standard_backward_`.
    """
    if temperatures is None:
        temperatures = {}

    if fill_default_temperatures:
        defaults = {key: val[1] for key, val in SURROGATE_CLASS_MAP.items()}
        temperatures = {**defaults, **temperatures}

    _replace_modules_(module, temperatures, standard_backward)


def _replace_modules_(
    module: nn.Module,
    temperatures: Dict[Type[nn.Module], Optional[float]],
    standard_backward: bool,
) -> None:
    for _name, child in module.named_children():
        base_cls = _extract_base_class(child)

        if base_cls in temperatures:
            # Pass the temperature through unchanged (``None`` for non-gating
            # layers such as LayerNorm/RMSNorm, which ignore it), matching the
            # reference implementation.
            temp = temperatures[base_cls]
            if isinstance(child, SurrogateModule):
                child.temperature = temp
            else:
                surrogate_cls = SURROGATE_CLASS_MAP[base_cls][0]
                surrogate_cls.replace_class_with_surrogate(
                    child, temperature=temp, standard_backward=standard_backward
                )

        _replace_modules_(child, temperatures, standard_backward)


def set_standard_backward_(module: nn.Module, standard_backward: bool = True) -> None:
    r"""Toggle all installed surrogates between soft (``False``) and standard
    (``True``) backward, leaving the forward pass unchanged."""
    for _name, child in module.named_children():
        if isinstance(child, SurrogateModule):
            child.standard_backward = standard_backward
        set_standard_backward_(child, standard_backward)


def remove_surrogates_(module: nn.Module) -> None:
    r"""Restore the original class of every installed surrogate in place."""
    for _name, child in module.named_children():
        if isinstance(child, SurrogateModule):
            base_cls = getattr(child, "_sp_base_class", None)
            if base_cls is not None:
                child.__class__ = base_cls
                del child._sp_base_class
        remove_surrogates_(child)


# -----------------------------------------------------------------------------
# Warnings for layers whose backward should arguably be an adjoint (task 5)
# -----------------------------------------------------------------------------
# Nonlinear / gating / normalization / attention layer *names* that typically
# warrant a softened adjoint backward but are not covered by a registered
# surrogate. Matched by class name to avoid importing optional libraries.
_ADJOINT_CANDIDATE_NAMES = frozenset(
    {
        # activations
        "ELU",
        "CELU",
        "SELU",
        "GELU",
        "SiLU",
        "Mish",
        "Hardswish",
        "Hardsigmoid",
        "Softplus",
        "Softsign",
        "Sigmoid",
        "Tanh",
        "Hardtanh",
        "GLU",
        "Softmax",
        "Softmax2d",
        "LogSoftmax",
        "QuickGELU",
        "GEGLU",
        "SwiGLU",
        "NewGELUActivation",
        "GELUActivation",
        # normalization
        "LayerNorm",
        "RMSNorm",
        "GroupNorm",
        "LayerNorm2d",
        "T5LayerNorm",
        "LlamaRMSNorm",
        "GemmaRMSNorm",
        "Qwen2RMSNorm",
        "MistralRMSNorm",
        # pooling / attention
        "MaxPool1d",
        "MaxPool2d",
        "MaxPool3d",
        "AdaptiveMaxPool2d",
        "MultiheadAttention",
        "Attention",
        "SelfAttention",
        "SdpaAttention",
    }
)


def warn_unsupported_nonlinear_layers(module: nn.Module, stacklevel: int = 3) -> None:
    r"""Warn if ``module`` contains nonlinear/gating layers that look like they
    should use a softened adjoint but have no registered surrogate.

    For such layers Semantic Pullbacks falls back to the standard gradient. A
    user who wants the adjoint treatment can implement a custom surrogate and
    register it via :func:`register_surrogate`.
    """
    supported = tuple(SURROGATE_CLASS_MAP.keys())
    flagged: Dict[str, int] = {}
    for sub in module.modules():
        if isinstance(sub, supported):
            continue
        name = type(sub).__name__
        if name in _ADJOINT_CANDIDATE_NAMES:
            flagged[name] = flagged.get(name, 0) + 1

    if flagged:
        detail = ", ".join(
            f"{name} (x{count})" for name, count in sorted(flagged.items())
        )
        warnings.warn(
            "Semantic Pullbacks: the model contains nonlinear/normalization/"
            "attention layers without a registered soft-adjoint surrogate: "
            f"{detail}. Their backward will fall back to the standard gradient. "
            "If you want adjoint (soft-pullback) transport through them, "
            "implement a SurrogateModule subclass and register it with "
            "captum.attr._core.semantic_pullbacks.register_surrogate().",
            stacklevel=stacklevel,
        )
