"""Live transcription for the on-device Python runners: ``haas_asr.live`` in NumPy only,
without PyTorch (see its docstring).

``LiveSession`` here takes the runner's work as two callables: ``read(audio) -> text``
(one offline read) and, for ``"stream"``, ``open_stream()`` returning the runner's stream
session.
"""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, replace

import numpy as np

SAMPLE_RATE = 16_000

METHODS = ("stream", "draft")
FRAME_SECONDS = 0.1  # the segmenter's frame: speech or silence is decided per frame
LOUD_DB = 20 * math.log10(0.012)  # about -38 dBFS: always speech
QUIET_DB = -70.0  # never speech
# Longest phrase by default: a stream keeps its phrase's audio; offline reads take up to
# about 30 s.
DEFAULT_MAX_SECONDS = {"stream": 30.0, "draft": 14.0}


@dataclass(frozen=True)
class PhraseConfig:
    """How a live stream is split into phrases.

    A phrase that reaches ``max_seconds`` (None: 14 s for ``"draft"``, 30 s for
    ``"stream"``) is cut at the quietest point of its last ``cut_search_seconds`` (None:
    3 s for ``"draft"``; ``"stream"`` always cuts at the limit), and the rest starts the
    next phrase. A phrase is read once it holds ``min_audio_seconds`` of audio with
    ``min_speech_seconds`` of speech. The noise floor is the quietest frame of the last
    ``floor_seconds``; ``silence_rms``, if given, is a fixed RMS threshold instead."""

    pause_seconds: float = 1.0
    max_seconds: float | None = None
    cut_search_seconds: float | None = None
    min_audio_seconds: float = 0.8
    min_speech_seconds: float = 0.3
    floor_margin_db: float = 6.0
    floor_seconds: float = 10.0
    silence_rms: float | None = None

    def __post_init__(self) -> None:
        def finite(name, low, *, strict=False, optional=False):
            value = getattr(self, name)
            if value is None and optional:
                return
            ok = value is not None and math.isfinite(value)
            ok = ok and (value > low if strict else value >= low)
            if not ok:
                bound = ">" if strict else ">="
                raise ValueError(f"PhraseConfig.{name} {value!r}: must be {bound} {low}")

        finite("pause_seconds", 0, strict=True)
        finite("max_seconds", FRAME_SECONDS, optional=True)  # at least one frame
        finite("cut_search_seconds", 0, optional=True)
        finite("min_audio_seconds", 0)
        finite("min_speech_seconds", 0)
        finite("floor_margin_db", 0)
        finite("floor_seconds", 0)
        finite("silence_rms", 0, strict=True, optional=True)

    def for_method(self, method: str) -> PhraseConfig:
        """This config with the method's defaults filled in."""
        return replace(
            self,
            max_seconds=(
                DEFAULT_MAX_SECONDS[method] if self.max_seconds is None else self.max_seconds
            ),
            cut_search_seconds=(
                (3.0 if method == "draft" else 0.0)
                if self.cut_search_seconds is None
                else self.cut_search_seconds
            ),
        )


@dataclass(frozen=True)
class Phrase:
    """A phrase cut from the stream: its audio, start, and where its speech ends (seconds
    since the session started)."""

    audio: np.ndarray
    start_seconds: float
    speech_end_seconds: float  # before the trailing pause, if it ended at one


@dataclass(frozen=True)
class LivePhrase:
    """A committed phrase: its text, start and speech end (seconds since the session
    started), and its audio with ``keep_audio`` (else None)."""

    text: str
    start_seconds: float
    end_seconds: float
    audio: np.ndarray | None = None


class PhraseSegmenter:
    """Accumulates audio frames and splits them into phrases."""

    def __init__(self, config: PhraseConfig | None = None, sample_rate: int = SAMPLE_RATE):
        config = config or PhraseConfig()
        self.config = config.for_method("draft")  # unset limits: the draft method's
        self.sample_rate = sample_rate
        self._frames: list[np.ndarray] = []
        self._length = 0  # samples in the open phrase
        self._speech = 0  # speech samples in the open phrase
        self._silence = 0  # trailing silent samples
        self._received = 0  # samples received in the session
        self._start = 0  # session sample where the open phrase starts
        self._levels: deque[tuple[float, int]] = deque()  # recent (dBFS, samples) frames
        self._level_samples = 0

    def push(self, frame: np.ndarray) -> None:
        """Add one frame of mono float32 audio at ``sample_rate``."""
        silent = self._silent(frame)
        if silent and self._speech == 0:
            # Nothing said yet: drop the silence so the phrase starts at speech.
            self._received += frame.size
            return
        if self._length == 0:
            self._start = self._received
        self._frames.append(frame)
        self._length += frame.size
        self._received += frame.size
        if silent:
            self._silence += frame.size
            if self._silence >= self._samples(self.config.pause_seconds) and not self.readable():
                # A short noise followed by a pause is not a phrase: drop it.
                self._reset(self._received)
        else:
            self._silence = 0
            self._speech += frame.size

    @property
    def audio(self) -> np.ndarray:
        """The open phrase so far."""
        if len(self._frames) > 1:
            self._frames = [np.concatenate(self._frames)]
        return self._frames[0] if self._frames else np.zeros(0, dtype=np.float32)

    @property
    def start_seconds(self) -> float:
        """Where the open phrase starts (seconds since the session started)."""
        return self._start / self.sample_rate

    @property
    def received_seconds(self) -> float:
        """Audio received in the session."""
        return self._received / self.sample_rate

    def readable(self) -> bool:
        """Whether the open phrase is long enough to be worth reading."""
        return self._length >= self._samples(
            self.config.min_audio_seconds
        ) and self._speech >= self._samples(self.config.min_speech_seconds)

    def has_speech(self) -> bool:
        """Whether the open phrase holds any speech (``flush`` reads such a phrase even
        when it is too short to be ``readable``)."""
        return self._speech > 0

    def ended_by_pause(self) -> bool:
        return self.readable() and self._silence >= self._samples(self.config.pause_seconds)

    def too_long(self) -> bool:
        return self._length >= self._samples(self.config.max_seconds)

    def ended(self) -> bool:
        """Whether the open phrase is finished (a pause or the length limit)."""
        return self.too_long() or self.ended_by_pause()

    def take_phrase(self) -> Phrase:
        """Close the open phrase: at a pause, all of it; when too long, up to a cut."""
        audio, start = self.audio, self._start
        if not self.too_long():
            speech_end = start + audio.size - self._silence
            self._reset(self._received)
            return Phrase(audio, start / self.sample_rate, speech_end / self.sample_rate)
        cut = self._cut(audio)
        rest, silence = audio[cut:], self._silence
        if rest.size <= silence:
            # Only the pause after the cut is left: drop it so the next phrase starts at speech.
            self._reset(self._received)
        else:
            self._reset(start + cut)
            self._frames = [rest]
            self._length = rest.size
            self._silence = min(silence, rest.size)
            self._speech = rest.size - self._silence
        return Phrase(audio[:cut], start / self.sample_rate, (start + cut) / self.sample_rate)

    def _silent(self, frame: np.ndarray) -> bool:
        rms = float(np.sqrt(np.mean(np.square(frame, dtype=np.float64)))) if frame.size else 0.0
        if self.config.silence_rms is not None:
            return rms < self.config.silence_rms
        level = 20 * math.log10(max(rms, 1e-10))
        self._levels.append((level, frame.size))
        self._level_samples += frame.size
        span = self._samples(self.config.floor_seconds)
        while len(self._levels) > 1 and self._level_samples - self._levels[0][1] >= span:
            self._level_samples -= self._levels.popleft()[1]
        floor = min(old for old, _ in self._levels)
        threshold = min(max(floor + self.config.floor_margin_db, QUIET_DB), LOUD_DB)
        return level < threshold

    def _samples(self, seconds: float) -> int:
        return int(seconds * self.sample_rate)

    def _reset(self, start: int) -> None:
        self._frames, self._length, self._speech, self._silence = [], 0, 0, 0
        self._start = start

    def _cut(self, audio: np.ndarray) -> int:
        """Centre of the lowest-energy 100 ms window in ``cut_search_seconds`` before
        ``max_seconds``; with no search span, all of the audio."""
        search = self._samples(self.config.cut_search_seconds)
        if search <= 0:
            return audio.size
        window_size = self.sample_rate // 10
        limit = min(audio.size, self._samples(self.config.max_seconds))
        first = max(0, limit - search)
        span = audio[first:limit].astype(np.float64)
        if span.size <= window_size:
            return limit
        energy = np.cumsum(np.concatenate([[0.0], span**2]))
        offset = int(np.argmin(energy[window_size:] - energy[:-window_size]))
        return first + offset + window_size // 2


class LiveSession:
    """Transcribe an unbounded live stream phrase by phrase, as ``haas_asr.LiveSession``.

    Push audio as it arrives and call ``step`` until it returns False; ``text`` is the
    final transcript so far and ``draft`` the provisional text after it (``"draft"``
    only), and ``phrases`` lists the committed phrases. ``flush`` ends the stream.
    """

    def __init__(
        self,
        read: Callable[[np.ndarray], str],
        *,
        method: str = "stream",
        open_stream: Callable[[], object] | None = None,
        phrases: PhraseConfig | None = None,
        read_interval: float | None = 0.25,
        keep_audio: bool = False,
    ) -> None:
        if method not in METHODS:
            raise ValueError(f"method {method!r}: one of {METHODS}")
        if method == "stream" and open_stream is None:
            raise ValueError('method="stream" needs open_stream')
        if read_interval is not None and not (math.isfinite(read_interval) and read_interval > 0):
            raise ValueError(f"read_interval {read_interval!r}: positive seconds or None")
        self.method = method
        self.read = read
        self.open_stream = open_stream
        self.read_interval = read_interval
        self.keep_audio = keep_audio
        config = (phrases or PhraseConfig()).for_method(method)
        if method == "stream" and config.cut_search_seconds:
            # A stream has been fed the phrase up to the limit: it is only ever cut there.
            raise ValueError(
                'method="stream" cuts phrases at max_seconds: cut_search_seconds must be 0'
            )
        self.segmenter = PhraseSegmenter(config)
        self.frame = int(FRAME_SECONDS * SAMPLE_RATE)
        self.phrases: list[LivePhrase] = []
        self.draft = ""
        self.done = False
        self._input = np.zeros(0, dtype=np.float32)  # less than a frame, not yet segmented
        self._ended: deque[Phrase] = deque()  # cut, not yet committed
        self._committed = ""
        self._stream = None
        self._stream_start = -1.0  # start of the phrase the stream is decoding
        self._fed = 0  # samples of that phrase pushed to the stream
        self._read = 0  # samples of the open phrase at its last draft

    def push(self, samples: np.ndarray) -> None:
        """Append 16 kHz mono float32 samples and split them into phrases."""
        if self.done:
            raise RuntimeError("the session has ended")
        audio = np.array(samples, dtype=np.float32).reshape(-1)  # a copy: frames are kept
        audio = np.concatenate([self._input, audio]) if self._input.size else audio
        whole = audio.size - audio.size % self.frame
        for start in range(0, whole, self.frame):
            self._push_frame(audio[start : start + self.frame])
        self._input = audio[whole:].copy()

    def _push_frame(self, frame: np.ndarray) -> None:
        self.segmenter.push(frame)
        if self.segmenter.ended():
            self._ended.append(self.segmenter.take_phrase())
            self._read = 0

    def step(self) -> bool:
        """Do the next piece of work: commit a finished phrase, or stream or re-read the
        open one. Whether any work was done."""
        if self._ended:
            self._commit(self._ended[0])  # removed once committed: a failed read keeps it
            self._ended.popleft()
            return True
        seg = self.segmenter
        if not seg.readable():
            return False
        if self.method == "stream":
            return self._stream_open(seg.audio, seg.start_seconds)
        audio = seg.audio
        if self.read_interval is None or audio.size - self._read < int(
            self.read_interval * SAMPLE_RATE
        ):
            return False
        self._read = audio.size
        self.draft = self.read(audio)
        return True

    def flush(self) -> str:
        """Transcribe everything pushed so far, ending the session; the final text."""
        if not self.done:
            if self._input.size:
                self._push_frame(self._input)
                self._input = np.zeros(0, dtype=np.float32)
            while self.segmenter.has_speech():  # a short last phrase is read too
                self._ended.append(self.segmenter.take_phrase())
            while self._ended:
                self._commit(self._ended[0])
                self._ended.popleft()
            self.done = True
        return self.text

    def _open(self, start: float):
        if self._stream is None or self._stream_start != start:
            self._stream = self.open_stream()
            self._stream_start, self._fed = start, 0
        return self._stream

    def _stream_open(self, audio: np.ndarray, start: float) -> bool:
        stream = self._open(start)
        if audio.size > self._fed:
            stream.push(audio[self._fed :])
            self._fed = audio.size
        if not stream.ready():
            return False
        return bool(stream.step())

    def _commit(self, phrase: Phrase) -> None:
        if self.method == "stream":
            stream = self._open(phrase.start_seconds)
            if phrase.audio.size > self._fed:
                stream.push(phrase.audio[self._fed :])
                self._fed = phrase.audio.size
            text = stream.flush()
            self._stream = None
        else:
            text = self.read(phrase.audio)
            self.draft = ""
        if text:
            self._committed += text
            self.phrases.append(
                LivePhrase(
                    text,
                    phrase.start_seconds,
                    phrase.speech_end_seconds,
                    phrase.audio if self.keep_audio else None,
                )
            )

    @property
    def text(self) -> str:
        """The final transcript so far: the committed phrases, and with ``"stream"`` the
        text the open phrase's stream has emitted."""
        if self._stream is not None:
            return self._committed + self._stream.text
        return self._committed

    @property
    def open_text(self) -> str:
        """The text of the earliest phrase not yet committed (its stream's or draft)."""
        return self._stream.text if self._stream is not None else self.draft
