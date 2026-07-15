#!/usr/bin/env python3

# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

# pyre-strict
import unittest
import warnings

import torch
import torch.nn.functional as F
from captum.attr._core.saliency import Saliency
from captum.attr._core.semantic_pullbacks import (
    install_surrogates_,
    PullbackAscent,
    register_surrogate,
    remove_surrogates_,
    SoftPullback,
    SurrogateModule,
)
from captum.testing.helpers.basic import assertTensorAlmostEqual, BaseTest
from torch import nn, Tensor


class SmallConvNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.conv = nn.Conv2d(3, 4, kernel_size=3, padding=1)
        self.relu = nn.ReLU()
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.fc = nn.Linear(4 * 4 * 4, 5)

    def forward(self, x: Tensor) -> Tensor:
        x = self.relu(self.conv(x))
        x = self.pool(x)
        x = torch.flatten(x, 1)
        return self.fc(x)


def _make_inputs() -> Tensor:
    torch.manual_seed(0)
    return torch.randn(2, 3, 8, 8)


class Test(BaseTest):
    def test_forward_unchanged_after_install(self) -> None:
        model = SmallConvNet().eval()
        x = _make_inputs()
        with torch.no_grad():
            before = model(x).clone()
        install_surrogates_(model, standard_backward=True)
        with torch.no_grad():
            after = model(x)
        assertTensorAlmostEqual(self, after, before, delta=1e-6)

    def test_softpullback_shape_and_restore(self) -> None:
        model = SmallConvNet().eval()
        x = _make_inputs()
        sp = SoftPullback(model)
        attr = sp.attribute(x, target=0)
        self.assertEqual(attr.shape, x.shape)
        # forward-only surrogates must be back in standard mode afterwards
        for m in model.modules():
            if isinstance(m, SurrogateModule):
                self.assertTrue(m.standard_backward)

    def test_softpullback_differs_from_gradient(self) -> None:
        model = SmallConvNet().eval()
        x = _make_inputs()
        grad = Saliency(model).attribute(x, target=0, abs=False)
        sp = SoftPullback(model, temperatures={nn.ReLU: 0.6, nn.MaxPool2d: 0.3})
        pull = sp.attribute(x, target=0)
        # Softened ReLU/MaxPool adjoints should change the backward signal.
        self.assertFalse(torch.allclose(grad, pull, atol=1e-5))

    def test_forward_unchanged_during_attribution(self) -> None:
        model = SmallConvNet().eval()
        x = _make_inputs()
        with torch.no_grad():
            before = model(x).clone()
        sp = SoftPullback(model)
        sp.attribute(x, target=1)
        with torch.no_grad():
            after = model(x)
        assertTensorAlmostEqual(self, after, before, delta=1e-6)

    def test_pullback_ascent_shape_nonzero(self) -> None:
        model = SmallConvNet().eval()
        x = _make_inputs()
        pa = PullbackAscent(model)
        pert = pa.attribute(x, target=0, n_steps=5, step_size=1.0)
        self.assertEqual(pert.shape, x.shape)
        self.assertGreater(pert.abs().sum().item(), 0.0)

    def test_gradient_ascent_baseline_differs(self) -> None:
        model = SmallConvNet().eval()
        x = _make_inputs()
        pa = PullbackAscent(model)
        soft = pa.attribute(x, target=0, n_steps=5, step_size=1.0, soft=True)
        hard = pa.attribute(x, target=0, n_steps=5, step_size=1.0, soft=False)
        self.assertFalse(torch.allclose(soft, hard, atol=1e-5))

    def test_remove_surrogates_restores_classes(self) -> None:
        model = SmallConvNet().eval()
        install_surrogates_(model, standard_backward=True)
        self.assertNotEqual(type(model.relu), nn.ReLU)
        remove_surrogates_(model)
        self.assertIs(type(model.relu), nn.ReLU)
        self.assertIs(type(model.pool), nn.MaxPool2d)

    def test_warns_on_unsupported_layer(self) -> None:
        class SigmoidNet(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.fc = nn.Linear(4, 2)
                self.act = nn.Sigmoid()

            def forward(self, x: Tensor) -> Tensor:
                return self.fc(self.act(x))

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            SoftPullback(SigmoidNet().eval())
        self.assertTrue(any("Semantic Pullbacks" in str(w.message) for w in caught))

    @unittest.skipUnless(hasattr(nn, "RMSNorm"), "nn.RMSNorm requires torch>=2.4")
    def test_rmsnorm_forward_unchanged_and_soft(self) -> None:
        class RMSNet(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.fc1 = nn.Linear(8, 8)
                self.norm = nn.RMSNorm(8)
                self.fc2 = nn.Linear(8, 3)

            def forward(self, x: Tensor) -> Tensor:
                return self.fc2(self.norm(self.fc1(x)))

        torch.manual_seed(0)
        x = torch.randn(4, 8)
        model = RMSNet().eval()
        with torch.no_grad():
            before = model(x).clone()

        grad = Saliency(model).attribute(x, target=0, abs=False)
        sp = SoftPullback(model)
        pull = sp.attribute(x, target=0)

        with torch.no_grad():
            after = model(x)
        assertTensorAlmostEqual(self, after, before, delta=1e-6)
        # blocking grad through the RMS statistic changes the pullback
        self.assertFalse(torch.allclose(grad, pull, atol=1e-6))

    def test_sdpa_soft_backward_changes_gradient(self) -> None:
        class SdpaNet(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.qkv = nn.Linear(8, 24)
                self.out = nn.Linear(8, 2)

            def forward(self, x: Tensor) -> Tensor:
                # x: (B, T, 8)
                q, k, v = self.qkv(x).chunk(3, dim=-1)
                q = q.unsqueeze(1)
                k = k.unsqueeze(1)
                v = v.unsqueeze(1)
                y = F.scaled_dot_product_attention(q, k, v)
                y = y.squeeze(1).mean(dim=1)  # pool tokens
                return self.out(y)

        torch.manual_seed(0)
        x = torch.randn(3, 5, 8)
        model = SdpaNet().eval()
        with torch.no_grad():
            before = model(x).clone()

        grad = Saliency(model).attribute(x, target=0, abs=False)
        sp = SoftPullback(model)  # patch_sdpa=True by default
        pull = sp.attribute(x, target=0)

        with torch.no_grad():
            after = model(x)
        # forward unchanged and F.sdpa restored after attribution
        assertTensorAlmostEqual(self, after, before, delta=1e-6)
        from captum.attr._core.semantic_pullbacks._attention import _ORIG_SDPA

        self.assertIs(F.scaled_dot_product_attention, _ORIG_SDPA)
        # blocking softmax/Q,K backward changes the pullback vs. plain gradient
        self.assertFalse(torch.allclose(grad, pull, atol=1e-6))

    def test_register_custom_surrogate(self) -> None:
        class MyAct(nn.Module):
            def forward(self, x: Tensor) -> Tensor:
                return torch.tanh(x)

        class MyActSurrogate(SurrogateModule, MyAct):
            def forward(self, x: Tensor) -> Tensor:
                out = super().forward(x)
                if self.standard_backward:
                    return out
                # linear backward surrogate
                return x - x.detach() + out.detach()

        register_surrogate(MyAct, MyActSurrogate, default_temperature=1.0)

        class Net(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.fc1 = nn.Linear(4, 4)
                self.act = MyAct()
                self.fc2 = nn.Linear(4, 2)

            def forward(self, x: Tensor) -> Tensor:
                return self.fc2(self.act(self.fc1(x)))

        model = Net().eval()
        install_surrogates_(model, standard_backward=True)
        self.assertIsInstance(model.act, MyActSurrogate)
