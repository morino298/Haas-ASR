"""haas-gguf's live session (ondevice/gguf/src/live.cpp) splits and commits as
``ondevice.common.live`` (and so ``haas_asr.live``) does, compared through the
``test_gguf_live`` helper built next to haas-gguf. The ``--live-stdin`` mode itself is
tested on the tiny model in test_gguf_tiny_model.py."""

import subprocess
from pathlib import Path

import numpy as np
import pytest
from ondevice_helpers import (
    BIN,
    LIVE_CONFIGS,
    RATE,
    StandInStream,
    needs_bin,
    stand_in_read,
    talk,
)

from ondevice.common import live

pytestmark = needs_bin


def helper(*args: str, audio: np.ndarray) -> str:
    """The test_gguf_live helper's output for `audio` on its stdin."""
    binary = Path(BIN)
    path = binary.with_name("test_gguf_live" + binary.suffix)  # ".exe" on Windows
    if not path.exists():
        pytest.skip(f"{path} not built")
    out = subprocess.run(
        [str(path), *args],
        input=audio.astype("<f4").tobytes(),
        capture_output=True,
        check=False,
    )
    assert out.returncode == 0, out.stderr.decode()
    return out.stdout.decode()


def test_cpp_unit_tests():
    assert "ALL PASSED" in helper(audio=np.zeros(0, np.float32))


@pytest.mark.parametrize("config", LIVE_CONFIGS)
@pytest.mark.parametrize("seed", range(4))
def test_phrases_are_the_same(config, seed):
    audio = talk(seed)
    segmenter = live.PhraseSegmenter(live.PhraseConfig(**config).for_method("draft"))
    frame = int(live.FRAME_SECONDS * RATE)
    theirs = []
    for start in range(0, audio.size, frame):
        segmenter.push(audio[start : start + frame])
        if segmenter.ended():
            theirs.append(segmenter.take_phrase())
    while segmenter.readable():
        theirs.append(segmenter.take_phrase())
    lines = helper("phrases", *(f"{k}={v!r}" for k, v in config.items()), audio=audio)
    ours = [tuple(map(int, line.split())) for line in lines.splitlines()]
    assert len(ours) == len(theirs) > 0
    for (start, size, speech_end), phrase in zip(ours, theirs, strict=True):
        assert start / RATE == phrase.start_seconds
        assert speech_end / RATE == phrase.speech_end_seconds
        # A phrase is a contiguous piece of the input.
        np.testing.assert_array_equal(audio[start : start + size], phrase.audio)


@pytest.mark.parametrize("method", ["stream", "draft"])
def test_sessions_commit_the_same(method):
    audio = talk(7, 20.0)
    session = live.LiveSession(stand_in_read, method=method, open_stream=StandInStream)
    lines = []
    for start in range(0, audio.size, 3000):
        session.push(audio[start : start + 3000])
        while session.step():
            lines.append(f"{session.text}|{session.open_text}")
    lines.append(f"flush|{session.flush()}")
    ours = helper("session", method, audio=audio).splitlines()
    assert len(session.phrases) > 1 and any(line.split("|")[1] for line in lines)
    assert ours[: len(lines)] == lines
    # The helper prints times with 17 significant digits, which parse back exactly.
    phrases = [line.split("|")[1:] for line in ours[len(lines) :]]
    assert [(text, float(a), float(b)) for text, a, b in phrases] == [
        (p.text, p.start_seconds, p.end_seconds) for p in session.phrases
    ]
