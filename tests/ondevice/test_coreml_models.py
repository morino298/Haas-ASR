"""A converted model directory against the reference, through Core ML (macOS only).

Set HAAS_COREML_DIR to a model directory converted from a ``.nemo`` file (``python -m
ondevice.coreml.convert``) and HAAS_NEMO to that file; off macOS or without the model
directory the tests are skipped, and without HAAS_NEMO those that compare with it.
"""

import os
import platform
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from conftest import unit_voiceprint

MODEL_DIR = os.environ.get("HAAS_COREML_DIR")
pytestmark = pytest.mark.skipif(
    platform.system() != "Darwin"
    or not MODEL_DIR
    or not (Path(MODEL_DIR) / "config.json").is_file(),
    reason="needs macOS and HAAS_COREML_DIR",
)


@pytest.fixture(autouse=True)
def no_grad():
    with torch.no_grad():
        yield


@pytest.fixture(scope="module")
def transcriber():
    from ondevice.coreml.run import Transcriber

    return Transcriber(MODEL_DIR, "cpuAndGPU")


def _tone(seconds: float = 2.7) -> np.ndarray:
    rng = np.random.default_rng(0)
    t = np.arange(int(seconds * 16000)) / 16000
    audio = 0.1 * np.sin(2 * np.pi * 220 * t) + 0.02 * rng.standard_normal(t.size)
    return audio.astype(np.float32)


@pytest.mark.parametrize("with_speaker", [False, True])
def test_encoder_matches_reference(nemo_ref, transcriber, with_speaker):
    speaker = None
    if with_speaker:
        dim = transcriber.config["speaker_embedding_dim"]
        if dim is None:
            pytest.skip("this model has no speaker conditioning")
        speaker = unit_voiceprint(2, dim).numpy()
    audio = _tone()
    mel = transcriber.frontend(audio)
    expected = nemo_ref.joint_enc(nemo_ref.encode(nemo_ref.features(audio), speaker)).numpy()
    got = transcriber.encode(mel, speaker)
    assert got.shape == expected.shape
    # The tolerance follows the precision. The 4-bit encoders' outputs are far from the
    # reference's (they are judged by their transcripts), so for them this only catches a
    # broken conversion.
    tolerance = {"fp32": 1e-4, "fp16": 5e-2, "int8": 1e-1}.get(transcriber.config["precision"], 1.0)
    assert np.linalg.norm(got - expected) / np.linalg.norm(expected) < tolerance


@pytest.mark.parametrize("mode_index", [0, 1, 2])
def test_decoder_matches_reference(nemo_ref, transcriber, mode_index):
    modes = transcriber.config["modes"]
    if mode_index >= max(len(modes), 1):
        pytest.skip(f"the model has {len(modes)} modes")
    mode = modes[mode_index] if modes else None
    encoded = nemo_ref.encode(nemo_ref.features(_tone()))
    projected = nemo_ref.joint_enc(encoded).numpy()
    assert transcriber.decode(projected, mode) == nemo_ref.decode(encoded, mode)


def test_non_unit_voiceprint_is_refused(transcriber):
    dim = transcriber.config["speaker_embedding_dim"]
    if dim is None:
        pytest.skip("this model has no speaker conditioning")
    v = unit_voiceprint(3, dim).numpy()
    with pytest.raises(ValueError, match="unit length"):
        transcriber.transcribe(_tone(), speaker_embedding=v * np.float32(1.01))
    assert isinstance(transcriber.transcribe(_tone(), speaker_embedding=v), str)


# Run in a subprocess that runs PyTorch first: Core ML's CPU path and PyTorch's
# multithreaded CPU kernels each bring an OpenMP runtime, and PyTorch can crash once Core
# ML has run in the same process. A subprocess keeps that out of the test session.
SPEAKER_CHECK = """
import sys

import numpy as np
import torch

from ondevice.coreml.run import Transcriber
from ondevice.common.export import speaker_network
from ondevice.reference import load

nemo, model_dir, audio_path = sys.argv[1:]
audio = np.load(audio_path)
embedder, _ = speaker_network(load(nemo))
with torch.no_grad():
    expected = embedder(torch.from_numpy(audio)[None])[0].numpy()
got = Transcriber(model_dir, "cpuAndGPU").voiceprint(audio)
np.testing.assert_allclose(got, expected, atol=1e-4, rtol=0)
"""


def _run_python(script: str, *args: str) -> None:
    """`script` in a new Python process, which must exit cleanly (a crash fails one test,
    not the session)."""
    result = subprocess.run(
        [sys.executable, "-c", script, *args],
        cwd=Path(__file__).resolve().parents[2],  # the repository, for `ondevice`
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr[-3000:]


def test_speaker_network_matches_haas_asr(transcriber, tmp_path, nemo_path):
    if transcriber.config.get("enrollment_seconds") is None:
        pytest.skip("this model directory has no speaker network")
    pytest.importorskip("haas_asr.speaker", reason="needs haas_asr with speaker conditioning")
    audio = tmp_path / "audio.npy"
    np.save(audio, _tone())
    _run_python(SPEAKER_CHECK, str(nemo_path), MODEL_DIR, str(audio))


# Loading a window on the Neural Engine makes Core ML release the previous window's last
# inputs on a background thread, so the runner must keep its input arrays alive (run.py).
# In a subprocess, so that a crash fails this test and not the session.
WINDOWS_CHECK = """
import sys

import numpy as np

from ondevice.coreml.run import Transcriber

transcriber = Transcriber(sys.argv[1], "cpuAndNeuralEngine")
for window in transcriber.config["windows"]:
    transcriber.encoder(window)
transcriber.transcribe(np.zeros(16000, np.float32))
"""


def test_every_window_loads_on_the_neural_engine():
    _run_python(WINDOWS_CHECK, MODEL_DIR)
