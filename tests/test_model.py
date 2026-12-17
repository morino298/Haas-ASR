import pytest
import torch

from haas_asr import model as model_module
from haas_asr.model import AUTO, resolve_device, resolve_dtype


def test_auto_is_bfloat16_on_gpu():
    assert resolve_dtype(AUTO, "cuda") is torch.bfloat16
    assert resolve_dtype(AUTO, "cuda:1") is torch.bfloat16
    assert resolve_dtype(AUTO, torch.device("cuda", 0)) is torch.bfloat16


def test_auto_is_float32_on_cpu():
    assert resolve_dtype(AUTO, "cpu") is torch.float32


def test_explicit_values_pass_through():
    assert resolve_dtype(torch.float16, "cuda") is torch.float16
    assert resolve_dtype(None, "cuda") is None


@pytest.mark.parametrize(
    ("cuda", "mps", "expected"),
    [(True, True, "cuda"), (True, False, "cuda"), (False, True, "mps"), (False, False, "cpu")],
)
def test_auto_device_prefers_cuda_then_mps_then_cpu(monkeypatch, cuda, mps, expected):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: cuda)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: mps)
    assert resolve_device(AUTO) == expected


def test_explicit_devices_pass_through():
    assert resolve_device("cpu") == "cpu"
    assert resolve_device(torch.device("cuda", 1)) == torch.device("cuda", 1)


@pytest.mark.parametrize(
    ("supported", "expected"), [(True, torch.bfloat16), (False, torch.float32)]
)
def test_auto_dtype_on_mps_follows_bfloat16_support(monkeypatch, supported, expected):
    monkeypatch.setattr(model_module, "mps_supports_bf16", lambda: supported)
    assert resolve_dtype(AUTO, "mps") is expected
