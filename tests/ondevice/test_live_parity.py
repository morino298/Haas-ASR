"""The on-device live session (``ondevice.common.live``) splits and commits as
``haas_asr.live`` does."""

import dataclasses

import numpy as np
import pytest
from ondevice_helpers import LIVE_CONFIGS, StandInStream, stand_in_read, talk

from haas_asr import live as reference
from ondevice.common import live


def test_the_defaults_are_the_same():
    assert dataclasses.asdict(live.PhraseConfig()) == dataclasses.asdict(reference.PhraseConfig())
    for name in ("METHODS", "FRAME_SECONDS", "DEFAULT_MAX_SECONDS", "LOUD_DB", "QUIET_DB"):
        assert getattr(live, name) == pytest.approx(getattr(reference, name)), name


@pytest.mark.parametrize("config", LIVE_CONFIGS)
@pytest.mark.parametrize("seed", range(4))
def test_phrases_are_the_same(config, seed):
    audio = talk(seed)
    found = []
    for module in (reference, live):
        segmenter = module.PhraseSegmenter(module.PhraseConfig(**config).for_method("draft"))
        phrases = []
        frame = int(module.FRAME_SECONDS * live.SAMPLE_RATE)
        for start in range(0, audio.size, frame):
            segmenter.push(audio[start : start + frame])
            if segmenter.ended():
                phrases.append(segmenter.take_phrase())
        while segmenter.readable():
            phrases.append(segmenter.take_phrase())
        found.append(phrases)
    ours, theirs = found[1], found[0]
    assert len(ours) == len(theirs) > 0
    for a, b in zip(ours, theirs, strict=True):
        assert a.start_seconds == b.start_seconds
        assert a.speech_end_seconds == b.speech_end_seconds
        np.testing.assert_array_equal(a.audio, b.audio)


class Reference(reference.LiveSession):
    """haas_asr's session on the stand-in stream, with no model to check."""

    def _check(self):
        pass

    def _new_stream(self):
        return StandInStream()


@pytest.mark.parametrize("method", ["stream", "draft"])
def test_sessions_commit_the_same(method):
    audio = talk(7, 20.0)
    kwargs = {"method": method, "keep_audio": True}
    ours = live.LiveSession(stand_in_read, open_stream=StandInStream, **kwargs)
    theirs = Reference(None, transcriber=lambda audios, **_: [stand_in_read(audios[0])], **kwargs)
    shown = [], []
    for start in range(0, audio.size, 3000):
        for session, seen in zip((ours, theirs), shown, strict=True):
            session.push(audio[start : start + 3000])
            while session.step():
                seen.append((session.text, session.open_text))
    assert shown[0] == shown[1] and shown[0]
    assert ours.flush() == theirs.flush()
    assert [(p.text, p.start_seconds, p.end_seconds) for p in ours.phrases] == [
        (p.text, p.start_seconds, p.end_seconds) for p in theirs.phrases
    ]
