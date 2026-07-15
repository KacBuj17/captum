#!/usr/bin/env python3

# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

# pyre-strict

r"""Semantic Pullbacks attribution methods for Captum.

Implements two attribution algorithms from Satkiewicz et al., "Pulling Back the
Curtain on Deep Networks" (arXiv:2507.22832):

* :class:`SoftPullback` -- a single backward pass through softened layer-wise
  adjoints (Soft Pullback, Eq. 5);
* :class:`PullbackAscent` -- a few steps of local ascent along the soft pullback
  vector field (Pullback Ascent, Eq. 6 / Algorithm 1), yielding class-conditional
  counterfactual perturbations.

Both operate on standard pretrained models: they install *backward-only*
surrogates (:mod:`._surrogates`) that leave the forward pass unchanged.

Disclaimer: this is an independent third-party port. The authors of this Captum
integration are not the authors of the paper or of the reference repository.
"""

from contextlib import contextmanager
from typing import Dict, Iterator, Optional, Type

import torch
from captum._utils.common import _format_output, _format_tensor_into_tuples, _is_tuple
from captum._utils.gradient import (
    apply_gradient_requirements,
    undo_gradient_requirements,
)
from captum._utils.typing import TargetType, TensorOrTupleOfTensorsGeneric
from captum.attr._core.semantic_pullbacks._attention import sdpa_soft_backward
from captum.attr._core.semantic_pullbacks._pullback_ascent import projected_ascent
from captum.attr._core.semantic_pullbacks._surrogates import (
    install_surrogates_,
    set_standard_backward_,
    warn_unsupported_nonlinear_layers,
)
from captum.attr._utils.attribution import GradientAttribution
from captum.log import log_usage
from torch import nn, Tensor


class _SurrogateAttribution(GradientAttribution):
    r"""Shared base: installs backward-only surrogates on a pretrained model and
    exposes a context manager to enable/disable soft-adjoint backward."""

    def __init__(
        self,
        model: nn.Module,
        temperatures: Optional[Dict[Type[nn.Module], Optional[float]]] = None,
        install: bool = True,
        warn_unsupported: bool = True,
        patch_sdpa: bool = True,
    ) -> None:
        r"""
        Args:
            model: the pretrained ``nn.Module`` to explain. The model itself is
                used as the forward function.
            temperatures: optional per-layer-type temperature overrides (keys are
                layer classes, e.g. ``{nn.ReLU: 0.6}``). Missing entries use the
                registered defaults.
            install: if ``True`` (default), install soft-adjoint surrogates in
                place now (forward-preserving; soft backward stays *off* until an
                attribution is computed).
            warn_unsupported: if ``True``, warn about nonlinear/normalization/
                attention layers that have no registered surrogate and will fall
                back to the standard gradient.
            patch_sdpa: if ``True`` (default), also soften functional
                scaled-dot-product attention during the soft-backward pass (used
                by transformer/LLM attention). See :mod:`._attention`.
        """
        GradientAttribution.__init__(self, model)
        self.model = model
        self.temperatures = temperatures
        self.patch_sdpa = patch_sdpa

        if not isinstance(model, nn.Module):
            raise TypeError(
                "Semantic Pullbacks require an nn.Module model so that "
                "backward-only surrogates can be installed."
            )

        if warn_unsupported:
            warn_unsupported_nonlinear_layers(model)

        if install:
            install_surrogates_(
                model,
                temperatures=temperatures,
                standard_backward=True,
                fill_default_temperatures=True,
            )

    @contextmanager
    def _soft_backward(self, enabled: bool = True) -> Iterator[None]:
        r"""Enable soft-adjoint backward within the block, restoring standard
        backward afterwards (even on error). Also softens functional SDPA when
        ``patch_sdpa`` is set."""
        set_standard_backward_(self.model, standard_backward=not enabled)
        try:
            with sdpa_soft_backward(enabled=enabled and self.patch_sdpa):
                yield
        finally:
            set_standard_backward_(self.model, standard_backward=True)


class SoftPullback(_SurrogateAttribution):
    r"""Soft Pullback attribution (single softened-adjoint backward pass).

    Computes ``\tilde{\nu}_u(x) = \tilde{W}(x; \tau)^T u`` (Eq. 5) by
    backpropagating the target score through the model with backward-only
    softened adjoints enabled. With no registered surrogates this reduces to the
    standard input gradient (Saliency).

    Example::

        >>> model = torchvision.models.resnet50(pretrained=True).eval()
        >>> sp = SoftPullback(model, temperatures={nn.ReLU: 0.6, nn.MaxPool2d: 0.3})
        >>> attr = sp.attribute(inputs, target=class_idx)
    """

    @log_usage(part_of_slo=True)
    def attribute(
        self,
        inputs: TensorOrTupleOfTensorsGeneric,
        target: TargetType = None,
        abs: bool = False,
        additional_forward_args: Optional[object] = None,
    ) -> TensorOrTupleOfTensorsGeneric:
        r"""
        Args:
            inputs: input tensor (or tuple of tensors) to attribute.
            target: output indices for which the pullback is computed (usually
                the target class).
            abs: return the absolute value of the pullback if ``True``. Defaults
                to ``False`` (the paper applies no post-processing).
            additional_forward_args: extra arguments passed to the model.

        Returns:
            Attribution tensor(s) matching the shape of ``inputs``.
        """
        is_inputs_tuple = _is_tuple(inputs)
        inputs_tuple = _format_tensor_into_tuples(inputs)
        gradient_mask = apply_gradient_requirements(inputs_tuple)

        with self._soft_backward(enabled=True):
            pullbacks = self.gradient_func(
                self.forward_func, inputs_tuple, target, additional_forward_args
            )

        if abs:
            attributions = tuple(torch.abs(p) for p in pullbacks)
        else:
            attributions = pullbacks

        undo_gradient_requirements(inputs_tuple, gradient_mask)
        return _format_output(is_inputs_tuple, attributions)


class PullbackAscent(_SurrogateAttribution):
    r"""Pullback Ascent attribution (Eq. 6 / Algorithm 1).

    Iteratively ascends the input along the soft pullback vector field and
    returns the accumulated perturbation ``x_K - x_0``. This produces coherent,
    class-conditional counterfactual perturbations in a few steps. Setting
    ``soft=False`` recovers the Gradient Ascent baseline (ascending the raw
    gradient field).

    Example::

        >>> pa = PullbackAscent(model)
        >>> attr = pa.attribute(inputs, target=class_idx, n_steps=5, step_size=20.0)
    """

    @log_usage(part_of_slo=True)
    def attribute(
        self,
        inputs: Tensor,
        target: TargetType = None,
        n_steps: int = 5,
        step_size: float = 20.0,
        normalize_step: bool = True,
        eps: Optional[float] = None,
        clip_min: float = -1.0,
        clip_max: float = 1.0,
        clip_margin: Optional[float] = 0.0,
        soft: bool = True,
        additional_forward_args: Optional[object] = None,
    ) -> Tensor:
        r"""
        Args:
            inputs: input image tensor of shape ``(B, C, H, W)``.
            target: target class selector to ascend.
            n_steps: number of ascent steps ``K`` (default 5).
            step_size: ascent step size ``alpha`` (default 20).
            normalize_step: L2-normalize each step direction (default ``True``).
            eps: optional radius of the perturbation ball around the input.
            clip_min, clip_max, clip_margin: valid input range and clipping
                margin (``clip_margin=None`` disables clipping).
            soft: if ``True`` (default), ascend the soft pullback field
                (Pullback Ascent); if ``False``, ascend the raw gradient field
                (Gradient Ascent baseline).
            additional_forward_args: extra arguments passed to the model.

        Returns:
            The perturbation ``x_K - x_0`` with the same shape as ``inputs``.
        """
        is_inputs_tuple = isinstance(inputs, tuple)
        if is_inputs_tuple:
            if len(inputs) != 1:
                raise NotImplementedError(
                    "PullbackAscent supports a single input tensor, not "
                    "multiple input tensors."
                )
            single_input = inputs[0]
        else:
            single_input = inputs

        with self._soft_backward(enabled=soft):
            perturbation = projected_ascent(
                self.forward_func,
                single_input,
                target,
                n_steps=n_steps,
                step_size=step_size,
                eps=eps,
                normalize_step=normalize_step,
                clip_min=clip_min,
                clip_max=clip_max,
                clip_margin=clip_margin,
                additional_forward_args=additional_forward_args,
            )

        return (perturbation,) if is_inputs_tuple else perturbation
