#!/usr/bin/env python3

# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Semantic Pullbacks: softened adjoint-transport attributions for Captum.

This subpackage adapts the reference implementation of *Semantic Pullbacks*
(Satkiewicz et al., "Pulling Back the Curtain on Deep Networks",
arXiv:2507.22832) to the Captum attribution interface.

Disclaimer
----------
This is an independent, third-party integration. The authors of this Captum
port are **not** the authors of the Semantic Pullbacks paper or of the original
``SemanticPullbacks`` reference repository. The method, its motivation, and the
empirical results belong to the original authors; please cite their work.
"""

from captum.attr._core.semantic_pullbacks._surrogates import (  # noqa: F401
    install_surrogates_,
    register_surrogate,
    remove_surrogates_,
    set_standard_backward_,
    SURROGATE_CLASS_MAP,
    SurrogateModule,
    warn_unsupported_nonlinear_layers,
)
from captum.attr._core.semantic_pullbacks.semantic_pullback import (  # noqa: F401
    PullbackAscent,
    SoftPullback,
)

__all__ = [
    "SoftPullback",
    "PullbackAscent",
    "install_surrogates_",
    "remove_surrogates_",
    "set_standard_backward_",
    "register_surrogate",
    "warn_unsupported_nonlinear_layers",
    "SurrogateModule",
    "SURROGATE_CLASS_MAP",
]
