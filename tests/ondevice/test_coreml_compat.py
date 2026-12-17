"""The coremltools converter fix (``ondevice.coreml.coreml_compat``)."""

import numpy as np
import pytest
import torch

ct = pytest.importorskip("coremltools")


def test_install_is_idempotent_and_only_when_needed():
    from ondevice.coreml import coreml_compat

    coreml_compat.install()
    coreml_compat.install()
    assert coreml_compat._installed == coreml_compat.needed()


class SizeDependent(torch.nn.Module):
    """Uses tensor sizes, which trace to prim::NumToTensor and aten::Int: without the fix,
    coremltools 9.0 with NumPy 2.5 fails on this model."""

    def forward(self, x):
        return x.view(x.size(0), -1) + torch.arange(x.size(1) * x.size(2)).float()


def test_size_dependent_model_converts():
    from ondevice.coreml import coreml_compat

    coreml_compat.install()
    x = torch.randn(2, 3, 4)
    with torch.no_grad():
        traced = torch.jit.trace(SizeDependent(), x)
    model = ct.convert(
        traced,
        inputs=[ct.TensorType(name="x", shape=tuple(x.shape), dtype=np.float32)],
        convert_to="mlprogram",
        skip_model_load=True,
    )
    assert model is not None
