"""The speaker network of a model with a speaker condition, as a Core ML model, for
enrolling a speaker on the device.

    audio       [1, N]    float32, mono 16 kHz, N from 0.5 s to 60 s of samples
    ->
    voiceprint  [1, dim]  float32, unit length: the ``speaker_embedding`` input of the encoder

The network (ReDimNet2, parameters ``speaker_embedder.*``) is haas_asr's own
``haas_asr.speaker.SpeakerEmbedder``, built from the model config's
``speaker_condition.embedder`` and loaded with the model's weights. Its front end (a DFT
written as convolutions, mel banks, log) is part of the network, so the Core ML model
takes raw audio. Unlike the encoder, its input length is flexible rather than a set of
fixed windows: padding an enrollment would change its voiceprint, and the network runs
once per enrollment, where speed matters little. It is float32, as float16 (the Neural
Engine) changes voiceprints noticeably; the Swift library runs it on the GPU (see
``Speaker.swift``), the Python runner on the CPU.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch import nn

from ondevice.coreml.coreml_compat import deployment_target
from ondevice.coreml.coreml_compat import load as load_coremltools


class VoiceprintExport(nn.Module):
    """The speaker network and the normalisation ``SpeakerEmbedder`` applies, traceable."""

    def __init__(self, network: nn.Module):
        super().__init__()
        self.network = network

    def forward(self, audio: torch.Tensor) -> torch.Tensor:
        e = self.network(audio)
        return e / torch.linalg.vector_norm(e, dim=-1, keepdim=True)


def convert_speaker(embedder, seconds: tuple[float, float], sample_rate: int, destination: Path):
    """Write the speaker network as a float32 Core ML package."""
    ct = load_coremltools()
    lower, upper = (round(s * sample_rate) for s in seconds)
    example = torch.zeros(1, 3 * sample_rate)
    with torch.no_grad():
        traced = torch.jit.trace(VoiceprintExport(embedder.net).eval(), example)
    length = ct.RangeDim(lower_bound=lower, upper_bound=upper, default=example.shape[1])
    model = ct.convert(
        traced,
        inputs=[ct.TensorType(name="audio", shape=ct.Shape((1, length)), dtype=np.float32)],
        outputs=[ct.TensorType(name="voiceprint", dtype=np.float32)],
        minimum_deployment_target=deployment_target(ct),
        compute_precision=ct.precision.FLOAT32,
    )
    model.save(str(destination))
