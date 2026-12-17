"""Audio loading."""

from __future__ import annotations

from pathlib import Path
from typing import BinaryIO

import librosa
import numpy as np
import soundfile as sf
import torch

# The model's input rate.
SAMPLE_RATE = 16_000


def as_mono(samples) -> torch.Tensor:
    """Audio passed in memory (a numpy array, a list or a tensor) as a float32 CPU
    tensor ``[N]``. Refuses integer samples (scale them to [-1, 1] first) and more than
    one channel (mix them down first): both would otherwise pass as garbage audio."""
    if torch.is_tensor(samples):
        t = samples.detach().cpu()
    else:
        array = np.ascontiguousarray(samples)
        if not array.flags.writeable:  # e.g. np.frombuffer of a microphone's bytes
            array = array.copy()
        t = torch.from_numpy(array)
    if not t.is_floating_point():
        raise ValueError(f"audio must be float samples in [-1, 1], got {t.dtype}")
    if t.dim() > 1 and max(t.shape) != t.numel():
        raise ValueError(f"audio must be mono [samples], got shape {tuple(t.shape)}")
    return t.reshape(-1).to(torch.float32)


def load_audio(path: str | Path | BinaryIO, sample_rate: int = SAMPLE_RATE) -> np.ndarray:
    """Read an audio file (a path or an open binary file) as mono float32 at `sample_rate`."""
    audio, file_rate = sf.read(path, dtype="float32", always_2d=True)
    audio = audio.mean(axis=1)
    if file_rate != sample_rate:
        audio = librosa.resample(audio, orig_sr=file_rate, target_sr=sample_rate)
    return np.ascontiguousarray(audio, dtype=np.float32)
