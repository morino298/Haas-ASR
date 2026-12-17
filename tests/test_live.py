import itertools

import numpy as np
import pytest
from conftest import TINY_VOCABULARY, tiny_v10_model

from haas_asr import transcribe
from haas_asr.live import LiveSession, PhraseConfig, PhraseSegmenter
from haas_asr.streaming import transcribe_streaming

SAMPLE_RATE = 16_000
FRAME = SAMPLE_RATE // 10  # 100 ms frames, as LiveSession pushes them


def speech(seconds: float, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.uniform(-0.3, 0.3, int(seconds * SAMPLE_RATE)).astype(np.float32)


def silence(seconds: float) -> np.ndarray:
    return np.zeros(int(seconds * SAMPLE_RATE), dtype=np.float32)


def feed(segmenter: PhraseSegmenter, audio: np.ndarray) -> None:
    for start in range(0, audio.size, FRAME):
        segmenter.push(audio[start : start + FRAME])


def test_leading_silence_is_dropped():
    segmenter = PhraseSegmenter()
    feed(segmenter, np.concatenate([silence(2.0), speech(1.0)]))
    assert segmenter.start_seconds == pytest.approx(2.0)
    assert segmenter.audio.size == SAMPLE_RATE


def test_short_fragment_is_not_readable():
    segmenter = PhraseSegmenter()
    feed(segmenter, speech(0.5))
    assert not segmenter.readable()
    feed(segmenter, speech(0.5, seed=1))
    assert segmenter.readable()


def test_pause_ends_a_phrase():
    segmenter = PhraseSegmenter()
    feed(segmenter, speech(2.0))
    assert not segmenter.ended_by_pause()
    feed(segmenter, silence(0.9))
    assert not segmenter.ended_by_pause()
    feed(segmenter, silence(0.1))  # a 1.0 s pause, the default
    assert segmenter.ended_by_pause()
    phrase = segmenter.take_phrase()
    assert phrase.start_seconds == 0.0
    assert phrase.speech_end_seconds == pytest.approx(2.0)
    assert phrase.audio.size == int(3.0 * SAMPLE_RATE)
    assert segmenter.audio.size == 0


def test_trailing_silence_after_length_cut_is_dropped():
    config = PhraseConfig(max_seconds=6.0, cut_search_seconds=2.0, pause_seconds=1.5)
    segmenter = PhraseSegmenter(config)
    feed(segmenter, np.concatenate([speech(5.0), silence(1.2)]))
    assert segmenter.too_long()
    phrase = segmenter.take_phrase()
    assert phrase.audio.size <= int(6.0 * SAMPLE_RATE)
    assert segmenter.audio.size == 0


def test_noise_followed_by_a_pause_is_dropped():
    segmenter = PhraseSegmenter()
    feed(segmenter, np.concatenate([speech(0.1), silence(1.0)]))
    assert segmenter.audio.size == 0
    assert not segmenter.ended_by_pause()


def test_long_phrase_is_cut_at_the_quietest_point_and_nothing_is_lost():
    config = PhraseConfig(max_seconds=14.0, cut_search_seconds=3.0)
    segmenter = PhraseSegmenter(config)
    # A 0.3 s dip (quiet, but too short to end the phrase) 2 s before the limit.
    dip = np.full(int(0.3 * SAMPLE_RATE), 0.001, dtype=np.float32)
    audio = np.concatenate([speech(11.7), dip, speech(2.0, seed=1)])
    feed(segmenter, audio)
    assert segmenter.too_long()
    phrase = segmenter.take_phrase()
    cut = phrase.audio.size
    assert 11.7 * SAMPLE_RATE <= cut <= 12.0 * SAMPLE_RATE
    assert segmenter.start_seconds == pytest.approx(cut / SAMPLE_RATE)
    np.testing.assert_array_equal(np.concatenate([phrase.audio, segmenter.audio]), audio)


def at_db(audio: np.ndarray, db: float) -> np.ndarray:
    """`audio` scaled to an RMS of `db` dBFS."""
    return (audio * (10 ** (db / 20) / np.sqrt(np.mean(np.square(audio))))).astype(np.float32)


def test_quiet_speech_counts_above_the_noise_floor():
    # A whisper at -50 dBFS over a -75 dBFS floor: below the loud level, above the floor.
    floor = at_db(speech(1.0, seed=3), -75)
    whisper = at_db(speech(1.5), -50)
    audio = np.concatenate([floor, whisper, at_db(speech(1.0, seed=4), -75)])
    segmenter = PhraseSegmenter()
    feed(segmenter, audio)
    assert segmenter.ended_by_pause()
    phrase = segmenter.take_phrase()
    assert phrase.start_seconds == pytest.approx(1.0)
    assert phrase.speech_end_seconds == pytest.approx(2.5)
    # A fixed level, as before, does not hear it.
    fixed = PhraseSegmenter(PhraseConfig(silence_rms=0.012))
    feed(fixed, audio)
    assert not fixed.readable() and fixed.audio.size == 0


def test_loud_audio_is_always_speech():
    # Anything louder than about -38 dBFS is speech, even a loud room's noise: there,
    # phrases end at max_seconds.
    room = at_db(speech(3.0, seed=5), -30)
    segmenter = PhraseSegmenter()
    feed(segmenter, room)
    assert not segmenter.ended_by_pause() and segmenter.audio.size == room.size


def test_the_floor_follows_the_room():
    # After digital silence, a -50 dBFS room first sounds like speech; once the silence is
    # older than floor_seconds, the room is the floor and its noise is a pause.
    room = at_db(speech(3.0, seed=7), -50)
    segmenter = PhraseSegmenter(PhraseConfig(floor_seconds=2.0))
    feed(segmenter, np.concatenate([silence(1.0), room]))
    assert segmenter.ended_by_pause()
    assert segmenter.take_phrase().start_seconds == pytest.approx(1.0)


def test_unset_limits_are_the_draft_methods_and_the_floor_keeps_the_last_frame():
    segmenter = PhraseSegmenter(PhraseConfig(max_seconds=2.0, floor_seconds=0.0))
    feed(segmenter, speech(2.5))
    assert segmenter.too_long()
    assert segmenter.take_phrase().audio.size <= 2 * SAMPLE_RATE  # cut in the search span


def test_a_length_cut_without_a_search_span_takes_all_the_audio():
    segmenter = PhraseSegmenter(PhraseConfig(max_seconds=2.0, cut_search_seconds=0.0))
    feed(segmenter, speech(2.0))
    phrase = segmenter.take_phrase()
    assert phrase.audio.size == 2 * SAMPLE_RATE and segmenter.audio.size == 0


# -- LiveSession ------------------------------------------------------------------


def talk(*pieces: float) -> tuple[np.ndarray, list[np.ndarray]]:
    """Speech (noise, positive lengths) and silence (negative lengths): the whole and its
    speech pieces."""
    said = [speech(s, seed=i) * 0.3 for i, s in enumerate(pieces) if s > 0]
    it = iter(said)
    audio = np.concatenate([next(it) if s > 0 else silence(-s) for s in pieces])
    return audio, said


def run(session: LiveSession, audio: np.ndarray, block: int) -> list[tuple[str, str]]:
    shown = [(session.text, session.draft)]
    for start in range(0, audio.size, block):
        session.push(audio[start : start + block])
        while session.step():
            shown.append((session.text, session.draft))
    session.flush()
    shown.append((session.text, session.draft))
    return shown


@pytest.mark.parametrize("words", [False, True])
def test_stream_commits_each_phrase_as_its_own_stream(model, words):
    audio, said = talk(1.2, -1.2, 1.5, -0.8)
    kwargs = {"mode": "intended", "vocabulary": TINY_VOCABULARY if words else None}
    session = LiveSession(model, keep_audio=True, **kwargs)
    shown = run(session, audio, 700)
    phrases = session.phrases
    assert [p.start_seconds for p in phrases] == pytest.approx([0.0, 2.4])
    assert [p.end_seconds for p in phrases] == pytest.approx([1.2, 3.9])
    assert [p.audio.size for p in phrases] == [int(2.2 * SAMPLE_RATE), int(2.3 * SAMPLE_RATE)]
    want = [transcribe_streaming(model, [p.audio], **kwargs)[0] for p in phrases]
    assert [p.text for p in phrases] == want and session.text == "".join(want)
    assert all(after[0].startswith(before[0]) for before, after in itertools.pairwise(shown))
    assert all(draft == "" for _, draft in shown)


def test_draft_commits_each_phrase_as_one_offline_read(model):
    audio, _ = talk(1.2, -1.0, 1.5, -0.8)
    session = LiveSession(model, method="draft", keep_audio=True)
    shown = run(session, audio, 1100)
    assert len(session.phrases) == 2
    for phrase in session.phrases:
        assert phrase.text == transcribe(model, [phrase.audio])[0]
    assert session.text == "".join(p.text for p in session.phrases) and session.draft == ""
    assert any(draft for _, draft in shown)  # drafts were shown
    assert all(after[0].startswith(before[0]) for before, after in itertools.pairwise(shown))


def test_the_split_does_not_depend_on_how_audio_is_pushed(model):
    audio, _ = talk(-0.5, 1.3, -1.2, 0.9, -0.2, 1.0, -1.0)
    results = []
    for block in (160, 1600, 7000, audio.size):
        session = LiveSession(model, method="draft", read_interval=None)
        run(session, audio, block)
        results.append([(p.text, p.start_seconds, p.end_seconds) for p in session.phrases])
    assert all(r == results[0] for r in results) and len(results[0]) == 2


def test_without_drafts_only_commits_are_read(model):
    calls = []

    def counting(audios, **kwargs):
        calls.append(len(audios))
        return transcribe(model, audios, **kwargs)

    audio, _ = talk(1.2, -1.0, 1.5, -0.8)
    session = LiveSession(model, method="draft", read_interval=None, transcriber=counting)
    shown = run(session, audio, 1600)
    assert len(calls) == len(session.phrases) == 2
    assert all(draft == "" for _, draft in shown)


def test_options_are_checked_and_a_session_ends(model):
    with pytest.raises(ValueError, match="method"):
        LiveSession(model, method="offline")
    with pytest.raises(ValueError, match="chunk"):
        LiveSession(model, method="draft", chunk=2)
    with pytest.raises(ValueError, match="read_interval"):
        LiveSession(model, method="draft", read_interval=0)
    with pytest.raises(ValueError):
        LiveSession(model, mode="no-such-mode")
    session = LiveSession(model)
    assert session.flush() == "" and session.phrases == [] and session.done
    with pytest.raises(RuntimeError):
        session.push(speech(0.1))


def test_a_model_without_streaming_drafts_but_cannot_stream(tokenizer_dir):
    v10 = tiny_v10_model(tokenizer_dir)
    with pytest.raises(ValueError):
        LiveSession(v10)
    audio, _ = talk(1.2, -1.0)
    session = LiveSession(v10, method="draft")
    run(session, audio, 1600)
    assert len(session.phrases) == 1


def test_a_reused_push_buffer_does_not_change_pushed_audio(model):
    audio, _ = talk(1.2, -1.0)
    session = LiveSession(model, method="draft", read_interval=None, keep_audio=True)
    buffer = np.empty(1600, dtype=np.float32)
    for start in range(0, audio.size, buffer.size):
        block = audio[start : start + buffer.size]
        buffer[: block.size] = block
        session.push(buffer[: block.size])
    buffer[:] = 0  # the caller reuses its buffer
    session.flush()
    (phrase,) = session.phrases
    np.testing.assert_array_equal(phrase.audio, audio[: phrase.audio.size])


def test_flush_reads_a_short_last_phrase(model):
    audio, said = talk(-0.5, 0.5)  # shorter than min_audio_seconds
    for method in ("stream", "draft"):
        session = LiveSession(model, method=method, keep_audio=True)
        session.push(audio)
        while session.step():
            pass
        assert session.phrases == []
        session.flush()
        assert [p.audio.size for p in session.phrases] in ([], [said[0].size])
        assert session.segmenter.audio.size == 0  # taken, whatever its text
    silent = LiveSession(model, method="draft")
    silent.push(silence(1.0))
    assert silent.flush() == "" and silent.phrases == []


def test_a_failed_read_keeps_the_phrase(model):
    failures = [RuntimeError("out of memory")]

    def flaky(audios, **kwargs):
        if failures:
            raise failures.pop()
        return transcribe(model, audios, **kwargs)

    audio, _ = talk(1.2, -1.0)
    session = LiveSession(
        model, method="draft", read_interval=None, transcriber=flaky, keep_audio=True
    )
    session.push(audio)
    with pytest.raises(RuntimeError, match="out of memory"):
        session.step()
    assert session.step() and len(session.phrases) == 1
    (phrase,) = session.phrases
    assert phrase.audio.size == int(2.2 * SAMPLE_RATE)  # the whole phrase, read again
    assert phrase.text == transcribe(model, [phrase.audio])[0]


def test_stream_cuts_only_at_the_limit_and_configs_are_checked(model):
    with pytest.raises(ValueError, match="cut_search_seconds must be 0"):
        LiveSession(model, phrases=PhraseConfig(cut_search_seconds=2.0))
    LiveSession(model, phrases=PhraseConfig(cut_search_seconds=0.0))
    for bad in (
        {"pause_seconds": 0},
        {"max_seconds": -1.0},
        {"cut_search_seconds": -0.5},
        {"min_audio_seconds": float("nan")},
        {"silence_rms": 0.0},
        {"max_seconds": 0.05},  # under one frame
        {"floor_margin_db": -1.0},
    ):
        with pytest.raises(ValueError, match="PhraseConfig"):
            PhraseConfig(**bad)


@pytest.mark.parametrize("method", ["stream", "draft"])
@pytest.mark.parametrize("samples", [1, 100, 300, 700])
def test_flush_reads_a_tail_of_any_length(model, method, samples):
    session = LiveSession(model, method=method)
    session.push(speech(samples / SAMPLE_RATE))
    session.flush()  # no error, however short the last phrase
    assert session.done


def test_a_failed_stream_flush_keeps_the_stream_and_feeds_nothing_twice(model, monkeypatch):
    from haas_asr.streaming import StreamSession

    flush, failures = StreamSession.flush, [RuntimeError("out of memory")]

    def flaky(self):
        if failures:
            raise failures.pop()
        return flush(self)

    monkeypatch.setattr(StreamSession, "flush", flaky)
    audio, said = talk(1.2, -1.2)
    session = LiveSession(model, keep_audio=True)
    session.push(audio)
    while True:
        try:
            if not session.step():
                break
        except RuntimeError:
            stream = session._stream
    assert session._stream is None and len(session.phrases) == 1
    (phrase,) = session.phrases
    assert stream.audio.numel() == phrase.audio.size  # the tail was pushed once
    assert phrase.text == transcribe_streaming(model, [phrase.audio])[0]
