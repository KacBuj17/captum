#!/usr/bin/env python3

# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

# pyre-strict

r"""Soft adjoint for scaled-dot-product attention (Appendix A.5).

Modern language models (Llama, Mistral, Qwen, GPT-NeoX, ...) compute attention
functionally via ``torch.nn.functional.scaled_dot_product_attention`` (SDPA)
inside their attention modules, rather than through an ``nn.MultiheadAttention``
layer. We therefore soften attention at the *function* level: during the
soft-backward pass we temporarily replace SDPA with a version whose backward
flows **only through the Value branch**, blocking gradients through the softmax
and through the Query/Key projections, while keeping the forward output exact.

This mirrors the paper's attention adjoint (block backward through softmax and
through Q, K; propagate through V). The reference PVT experiments used no extra
softmax softening (``tau_Attn = 1.0``); blocking is applied regardless of
temperature.

The patch is process-global while active and is installed/removed by
:func:`sdpa_soft_backward`. It affects any code path that calls
``torch.nn.functional.scaled_dot_product_attention`` by that qualified name
(as HuggingFace's SDPA attention does).
"""

from contextlib import contextmanager
from typing import Iterator

import torch
import torch.nn.functional as F
from torch import Tensor

_ORIG_SDPA = F.scaled_dot_product_attention


def _soft_scaled_dot_product_attention(
    query: Tensor, key: Tensor, value: Tensor, *args: object, **kwargs: object
) -> Tensor:
    r"""Forward-exact SDPA whose backward propagates only through ``value``.

    Implemented with the strike-through trick: the returned tensor's *value* is
    the exact attention output, while its gradient equals that of an attention
    computed with detached ``query``/``key`` (so the attention weights act as
    constants and only the Value branch carries gradient).
    """
    out = _ORIG_SDPA(query, key, value, *args, **kwargs)

    # Soft branch: identical forward, but query/key are detached so the softmax
    # (and the Q, K projections upstream) receive no gradient; gradient flows
    # through ``value`` only.
    soft = _ORIG_SDPA(query.detach(), key.detach(), value, *args, **kwargs)

    return out.detach() + (soft - soft.detach())


@contextmanager
def sdpa_soft_backward(enabled: bool = True) -> Iterator[None]:
    r"""Temporarily install the soft-adjoint SDPA (restored on exit).

    Args:
        enabled: if ``False``, this is a no-op passthrough.
    """
    if not enabled:
        yield
        return

    # Re-read the current function so nested/outer patches compose correctly.
    original = F.scaled_dot_product_attention
    F.scaled_dot_product_attention = _soft_scaled_dot_product_attention
    # Some callers reach SDPA via torch.nn.functional module object; the above
    # rebinds that attribute. torch.* alias (if present) is kept in sync.
    _patched_torch_alias = hasattr(torch, "scaled_dot_product_attention")
    if _patched_torch_alias:
        _torch_original = torch.scaled_dot_product_attention
        torch.scaled_dot_product_attention = _soft_scaled_dot_product_attention
    try:
        yield
    finally:
        F.scaled_dot_product_attention = original
        if _patched_torch_alias:
            torch.scaled_dot_product_attention = _torch_original
