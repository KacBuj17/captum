#!/usr/bin/env python3

# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

# pyre-strict

r"""Standalone projected (pullback / gradient) ascent.

This replaces the reference implementation's dependency on ``torchattacks``
(``lib/pga.py``) with a small self-contained routine. Given a forward function
and a target selector, it iteratively ascends the input along the (soft)
pullback vector field -- which reduces to the gradient field when the model's
surrogates are in standard-backward mode -- and returns the accumulated
perturbation ``x_K - x_0`` (Algorithm 1 / Equation 6 in the paper).
"""

from typing import Callable, Optional

import torch
from captum._utils.common import _run_forward
from captum._utils.typing import TargetType
from torch import Tensor


def _target_score(
    forward_func: Callable[..., Tensor],
    inputs: Tensor,
    target: TargetType,
    additional_forward_args: Optional[object],
) -> Tensor:
    r"""Sum of the per-example selected scores s_u(x) (differentiable)."""
    outputs = _run_forward(forward_func, inputs, target, additional_forward_args)
    return outputs.sum()


def projected_ascent(
    forward_func: Callable[..., Tensor],
    inputs: Tensor,
    target: TargetType = None,
    *,
    n_steps: int = 5,
    step_size: float = 20.0,
    eps: Optional[float] = None,
    pnorm: float = 2.0,
    normalize_step: bool = True,
    relative_step: bool = False,
    clip_min: float = -1.0,
    clip_max: float = 1.0,
    clip_margin: Optional[float] = 0.0,
    clip_every_n_steps: int = 1,
    additional_forward_args: Optional[object] = None,
    eps_for_division: float = 1e-20,
) -> Tensor:
    r"""Iteratively ascend ``inputs`` to increase the target score.

    The gradient of the target score is taken w.r.t. the current iterate; if the
    ``forward_func``'s modules carry soft-adjoint surrogates in soft mode, this
    gradient is the *soft pullback* rather than the standard gradient.

    Args:
        forward_func: model or callable returning per-example scores.
        inputs: input tensor with shape ``(B, ...)``.
        target: Captum-style target selector for the score.
        n_steps: number of ascent steps ``K``.
        step_size: step size ``alpha``.
        eps: if not ``None``, project the perturbation into the ``eps``-ball
            (``pnorm``) around the original input after each step.
        pnorm: norm used for step normalization and projection.
        normalize_step: normalize each step direction to unit ``pnorm``.
        relative_step: scale the step by the current input norm.
        clip_min, clip_max, clip_margin: valid input range; clipping to
            ``[clip_min - margin, clip_max + margin]`` is applied every
            ``clip_every_n_steps`` steps. ``clip_margin=None`` disables clipping.
        clip_every_n_steps: clipping cadence.
        additional_forward_args: extra args forwarded to ``forward_func``.

    Returns:
        The perturbation ``adv_inputs - inputs`` (same shape as ``inputs``).
    """
    device = inputs.device
    orig = inputs.clone().detach().to(device)
    adv = orig.clone().detach()

    for i in range(n_steps):
        adv.requires_grad_(True)
        # Force grad tracking even if called under torch.no_grad() (e.g. from
        # captum's sensitivity_max), matching compute_gradients' behavior.
        with torch.autograd.set_grad_enabled(True):
            score = _target_score(forward_func, adv, target, additional_forward_args)
            grad = torch.autograd.grad(score, adv)[0]

        adv = adv.detach()

        if step_size is not None:
            if normalize_step:
                grad_norms = (
                    torch.norm(grad.flatten(1), p=pnorm, dim=1)
                    .clamp_min(eps_for_division)
                    .view(-1, *([1] * (adv.dim() - 1)))
                )
                grad = grad / grad_norms

            if relative_step:
                adv_norms = (
                    torch.norm(adv.flatten(1), p=pnorm, dim=1)
                    .clamp_min(eps_for_division)
                    .view(-1, *([1] * (adv.dim() - 1)))
                )
                grad = grad * adv_norms

            grad = grad * step_size

        adv = adv + grad

        if eps is not None:
            delta = adv - orig
            delta_norms = torch.norm(delta.flatten(1), p=pnorm, dim=1).clamp_min(
                eps_for_division
            )
            factor = (eps / delta_norms).clamp(max=1.0)
            delta = delta * factor.view(-1, *([1] * (adv.dim() - 1)))
            adv = orig + delta

        if clip_margin is not None and (i + 1) % clip_every_n_steps == 0:
            adv = torch.clamp(
                adv, min=clip_min - clip_margin, max=clip_max + clip_margin
            ).detach()

    return (adv - orig).detach()
