"""Small helpers shared by the parts of ``haas_asr.fast``."""

from __future__ import annotations

import os
import shlex
import shutil

import torch

# Reasons a ``check`` gives when the host simply has no CUDA/Triton setup. Callers compare
# against these constants (never against message text) to decide whether a fallback is
# worth a message.
NO_TRITON = "triton is not installed"
ENCODER_NOT_ON_CUDA = "encoder is not on CUDA"


def next_pow2(n: int) -> int:
    """The smallest power of two that is at least ``n`` (1 for ``n <= 1``)."""
    return 1 << (max(n, 1) - 1).bit_length()


def has_hooks(modules) -> bool:
    """Whether any of ``modules`` has a forward or forward-pre hook. The fused paths read a
    module's weights without calling it, so they would skip its hooks."""
    return any(m._forward_hooks or m._forward_pre_hooks for m in modules)


def prediction_rnn(model):
    """``model.decoder.prediction["dec_rnn"]`` (the prediction network), or None when the
    model has none."""
    pred = getattr(getattr(model, "decoder", None), "prediction", None)
    return pred["dec_rnn"] if pred is not None and "dec_rnn" in pred else None


def check_win_spec(win_spec: torch.Tensor, device: torch.device) -> None:
    """Refuse a streaming window that is not ``int32[4]`` (``[left, chunk, right, off]``)
    on ``device``: the kernels read it by address."""
    if win_spec.dtype != torch.int32 or win_spec.shape != (4,) or win_spec.device != device:
        raise ValueError(
            f"win_spec must be int32[4] on {device}, "
            f"got {win_spec.dtype}{tuple(win_spec.shape)} on {win_spec.device}"
        )


def cxx_compiler() -> str | None:
    """The path of a C++ compiler for Inductor: the program ``$CXX`` names when it is set
    (its first word, so ``"ccache g++"`` works), otherwise ``g++`` or ``c++`` from
    ``PATH``; None when there is none (or when ``$CXX`` cannot be parsed)."""
    try:
        words = shlex.split(os.environ.get("CXX", ""))
    except ValueError:  # unbalanced quotes
        return None
    if words:
        return shutil.which(words[0])
    return shutil.which("g++") or shutil.which("c++")
