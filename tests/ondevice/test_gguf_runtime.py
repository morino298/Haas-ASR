"""The haas-gguf binary with a real model: input checks, and (with HAAS_NEMO and an F32
file) its mel, encoder output, joint logits and tokens against the PyTorch reference on a
synthetic signal, in the default mode without a voiceprint and, when the model has them,
in its last mode with one.

The synthetic signal is not speech, so it may yield few or no tokens; the logits of
every decoding step are compared all the same. test_gguf_tiny_model.py covers long label
sequences and the detokenizer without a model file, and the check clips cover real
speech.

Set HAAS_GGUF_BIN to the built binary and HAAS_GGUF to a converted file; see "Tests" in
ondevice/gguf/README.md.
"""

import os
from pathlib import Path

import numpy as np
import pytest
from conftest import unit_voiceprint
from ondevice_helpers import BIN, RATE, chirp, read_dumps, reference_run, run_gguf

sf = pytest.importorskip("soundfile")
gguf = pytest.importorskip("gguf")

MODEL = os.environ.get("HAAS_GGUF")
pytestmark = pytest.mark.skipif(
    not (BIN and MODEL and Path(BIN).is_file() and Path(MODEL).is_file()),
    reason="set HAAS_GGUF_BIN and HAAS_GGUF",
)


def run(*args):
    return run_gguf(MODEL, "--backend", "cpu", *args)


def test_reads_pcm16_and_float(tmp_path):
    for subtype in ("PCM_16", "FLOAT"):
        path = tmp_path / f"{subtype}.wav"
        sf.write(path, chirp(2.0), RATE, subtype=subtype)
        out = run("-f", path)
        assert out.returncode == 0, out.stderr
        assert "RTFx" in out.stderr


@pytest.mark.parametrize(
    ("data", "rate", "subtype", "message"),
    [
        (chirp(1.0), 44100, "PCM_16", "resample to 16000 Hz"),
        (np.stack([chirp(1.0)] * 2, 1), RATE, "PCM_16", "only mono"),
        (chirp(1.0), RATE, "PCM_24", "only 16-bit PCM or 32-bit float"),
    ],
)
def test_refuses_unsupported_audio(tmp_path, data, rate, subtype, message):
    path = tmp_path / "in.wav"
    sf.write(path, data, rate, subtype=subtype)
    out = run("-f", path)
    assert out.returncode != 0 and message in out.stderr


def test_longform_chunks_over_60s(tmp_path):
    path = tmp_path / "long.wav"
    sf.write(path, np.zeros(61 * RATE, np.float32), RATE, subtype="PCM_16")
    out = run("-f", path)
    assert out.returncode == 0, out.stderr


def test_refuses_unknown_mode(tmp_path):
    path = tmp_path / "in.wav"
    sf.write(path, chirp(1.0), RATE, subtype="PCM_16")
    out = run("-f", path, "--mode", "no-such-mode")
    assert out.returncode != 0 and "mode" in out.stderr


@pytest.fixture(scope="module")
def ref(nemo_ref):
    if gguf.GGUFReader(MODEL).fields["haas.weight_type"].contents() != "f32":
        pytest.skip("the comparison needs an F32 file")
    return nemo_ref


@pytest.mark.parametrize("conditioned", [False, True], ids=["plain", "mode+voiceprint"])
def test_matches_reference(ref, tmp_path, conditioned):
    mode, voiceprint, args = None, None, []
    if conditioned:
        if not ref.modes or ref.film_weight is None:
            pytest.skip("the model has no modes or no speaker conditioning")
        mode = ref.modes[-1]
        voiceprint = unit_voiceprint(3, ref.speaker_dim).numpy()
        (tmp_path / "voiceprint.f32").write_bytes(voiceprint.tobytes())
        args = ["--mode", mode, "--speaker", tmp_path / "voiceprint.f32"]
    wav = tmp_path / "chirp.wav"
    audio = chirp(3.0, seed=1)
    sf.write(wav, audio, RATE, subtype="FLOAT")
    out = run("-f", wav, "--dump", tmp_path, *args)
    assert out.returncode == 0, out.stderr

    mel, enc, ids, logits = reference_run(ref, audio, mode, voiceprint)
    dump = read_dumps(tmp_path, "chirp")
    np.testing.assert_allclose(dump["mel"], mel.T.numpy(), atol=1e-3)
    np.testing.assert_allclose(dump["encoded"], enc.numpy(), atol=1e-3)
    assert dump["tokens"].tolist() == ids
    np.testing.assert_allclose(dump["logits"], logits, atol=1e-2)
