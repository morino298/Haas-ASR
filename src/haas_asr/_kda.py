"""Backend selection for Kimi Delta Attention (KDA) layers in ``haas_asr.prednet``.

Two interchangeable layer implementations share identical checkpoint parameter names and
state-cache layouts:

- ``"fla"``: ``flash-linear-attention`` Triton kernels (CUDA only, ``haas_asr._fla``).
- ``"torch"``: pure-PyTorch implementation (``haas_asr._kda_torch``), running on CPU,
  Apple Silicon MPS, or CUDA without Triton.
"""

from __future__ import annotations

import contextlib
import importlib.util
import os
from collections.abc import Iterator
from contextvars import ContextVar
from typing import Literal

import torch

from haas_asr import _fla
from haas_asr._kda_torch import TorchKDALayer

KDABackend = Literal["auto", "fla", "torch"]
KDA_BACKEND_ENV = "HAAS_KDA_BACKEND"
_BACKENDS: tuple[KDABackend, ...] = ("auto", "fla", "torch")

_active_backend: ContextVar[KDABackend | None] = ContextVar("haas_asr_kda_backend", default=None)


def _check_backend(value: str) -> KDABackend:
    if value not in _BACKENDS:
        raise ValueError(f"unsupported KDA backend {value!r}; expected one of {_BACKENDS}")
    return value  # type: ignore[return-value]


def fla_available() -> bool:
    """True when CUDA is available and ``triton`` can be located for ``fla`` kernels."""
    return bool(torch.cuda.is_available() and importlib.util.find_spec("triton") is not None)


def resolve_kda_backend(
    backend: KDABackend | None = None,
    device: str | torch.device | None = None,
) -> Literal["fla", "torch"]:
    """Resolve the active KDA backend to ``"fla"`` or ``"torch"``.

    Precedence: explicit `backend` argument, active ``use_kda_backend`` block,
    ``HAAS_KDA_BACKEND`` environment variable, then ``"auto"``. Under ``"auto"``,
    non-CUDA devices or hosts without Triton select ``"torch"``.
    """
    raw = backend or _active_backend.get() or os.environ.get(KDA_BACKEND_ENV) or "auto"
    choice = _check_backend(raw)
    if choice != "auto":
        return choice
    if device is not None and torch.device(device).type != "cuda":
        return "torch"
    return "fla" if fla_available() else "torch"


@contextlib.contextmanager
def use_kda_backend(backend: KDABackend) -> Iterator[None]:
    """Scope KDA layer construction (e.g. ``ASRModel.restore_from``) to `backend`."""
    token = _active_backend.set(_check_backend(backend))
    try:
        yield
    finally:
        _active_backend.reset(token)


def load_kda_class() -> type:
    """Return the KDA layer class selected by ``resolve_kda_backend()``."""
    if resolve_kda_backend() == "torch":
        return TorchKDALayer
    return _fla.load_kda_class()
