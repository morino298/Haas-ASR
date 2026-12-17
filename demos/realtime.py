"""Real-time demo: live transcription of the microphone or a played file.

The page sends 16 kHz mono audio in short frames, each prefixed with an 8-byte float64 LE
page timestamp (``performance.now()`` in ms). Each recording runs one
``haas_asr.LiveSession``, which splits speech into phrases at pauses and transcribes each
phrase either by:

- **Streaming** (``method="stream"``, when the model supports streaming and ``window`` is
  requested): each phrase runs a ``haas_asr.StreamSession``. Text only grows and every
  word is final once shown (including with custom vocabulary and Focus mode).
- **Draft and commit** (``method="draft"``; any model, or when ``window`` is null): the
  open phrase is re-read about every 0.25 s of new audio as a draft and read once more in
  full when it ends.

Optional speaker labels (``speakers: true`` with ``--diarizer-url``) run a live
``Nemotron-3-Diarization`` session in parallel and assign speaker lines to settled phrases.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import math
import time
from dataclasses import replace

import numpy as np
from fastapi import WebSocket, WebSocketDisconnect

from haas_asr.audio import SAMPLE_RATE
from haas_asr.live import LivePhrase, PhraseConfig

from . import speakers
from .audio import pcm16_to_float, read_stamped_frame
from .focus import requested_voiceprint
from .inference import Refused, Transcriber, error_payload, requested_mode, requested_window
from .vocabulary import MarkedSocket, Marks, Vocabulary, requested_words

MAX_SECONDS_RANGE = (2.0, 28.0)
LABELS_WAIT_SECONDS = 10.0  # how long to wait for final speaker labels on stop
LAG_INTERVAL = 0.5  # seconds between "labels" messages
LANE_BIN_SECONDS = 0.05  # speaker lane bin width (matches waveform bars)
# Steps per update: caps the work between updates so recovery after a network burst
# streams text smoothly.
STEPS_PER_UPDATE = 4


class Session:
    """One live recording: incoming frames, its ``LiveSession``, and optional speaker
    labels."""

    def __init__(
        self,
        websocket: WebSocket,
        transcriber: Transcriber,
        *,
        method: str,
        window: tuple[int, int] | None = None,
        phrases: PhraseConfig | None = None,
        vocabulary: Vocabulary | None = None,
        diarizer_url: str | None = None,
        mode: str | None = None,
        speaker=None,
    ):
        self.vocabulary = vocabulary or None
        self.mode = mode
        self.speaker = speaker
        self.read = {"vocabulary": self.vocabulary, "mode": mode, "speaker": speaker}
        self.websocket = MarkedSocket(websocket, Marks(vocabulary))
        self.transcriber = transcriber
        self.speakers = speakers.LiveSpeakers(diarizer_url) if diarizer_url else None
        chunk, right = window if window is not None else (None, None)
        self.live_options = {
            "method": method,
            "chunk": chunk,
            "right": right,
            "phrases": phrases,
            "keep_audio": self.speakers is not None,
            **self.read,
        }
        self.live = None  # made on the model thread when the session runs
        self.generation = transcriber.generation
        self.inbox: list[np.ndarray] = []  # frames not yet pushed to the live session
        self.unlabelled: list[int] = []
        self.speaker_task: asyncio.Task | None = None
        self.lag_sent = 0.0
        self.lane_frame = 0
        self.phrases: list[dict] = []
        self.sent = 0
        self.pending: dict | None = None
        self.stamp: float | None = None
        self.running = True

    def push(self, message: bytes) -> None:
        frame = read_stamped_frame(message)
        if frame is None:
            return
        self.stamp, payload = frame
        self.inbox.append(pcm16_to_float(payload))
        if self.speakers is not None:
            self.speakers.push(payload)

    async def send(self, latency: dict | None = None) -> None:
        first, self.sent = self.sent, len(self.phrases)
        await self.websocket.send_json(
            {
                "type": "update",
                "from": first,
                "phrases": self.phrases[first:],
                "pending": self.pending,
                "latency": latency,
            }
        )

    async def open(self) -> None:
        if self.live is None:
            self.live, _ = await self.transcriber.run(
                lambda: self.transcriber.live_session(**self.live_options)
            )

    def _take(self) -> list[LivePhrase]:
        """Committed phrases not yet in ``phrases`` (on the model thread)."""
        return self.live.phrases[len(self.phrases) :]

    def _record(self, new: list[LivePhrase]) -> None:
        for phrase in new:
            self.phrases.append(
                {"start": phrase.start_seconds, "end": phrase.end_seconds, "text": phrase.text}
            )
            if self.speakers is not None:
                self.unlabelled.append(len(self.phrases) - 1)

    async def advance(self) -> bool:
        """Push the frames received so far and take a few steps; whether anything was done."""
        frames, self.inbox = self.inbox, []
        stamp, live = self.stamp, self.live
        # The decoder was rebuilt (after GPU OOM): restart the open phrase's stream.
        rebuilt = self.transcriber.generation != self.generation
        self.generation = self.transcriber.generation
        drop_audio = live.keep_audio and self.speakers is None  # labels have stopped

        def work() -> tuple[int, list[LivePhrase], dict | None, int]:
            if rebuilt:
                live.reset_stream()
            if drop_audio:
                live.keep_audio = False
                live.phrases[:] = [replace(p, audio=None) for p in live.phrases]
            for frame in frames:
                live.push(frame)
            steps = 0
            while steps < STEPS_PER_UPDATE and live.step():
                steps += 1
            start, text = live.open_start_seconds, live.open_text
            pending = {"start": start, "text": text} if text and start is not None else None
            stream = live.stream
            behind = stream.audio.numel() - stream.decoded if stream is not None else 0
            return steps, self._take(), pending, behind

        (steps, new, pending, behind), seconds = await self.transcriber.run(work)
        self._record(new)
        if not steps and not new:
            return bool(frames)
        self.pending = pending
        latency = None
        if steps and stamp is not None:
            latency = {"stamp": stamp - behind / SAMPLE_RATE * 1000, "model_ms": seconds * 1000}
        await self.send(latency)
        return True

    def labels_ready(self) -> bool:
        timeline = self.speakers.timeline if self.speakers is not None else None
        if timeline is None or not self.unlabelled:
            return False
        return self._phrase_end(self.unlabelled[0]) <= timeline.covered_seconds

    def _phrase_end(self, index: int) -> float:
        phrase = self.live.phrases[index]
        return phrase.start_seconds + phrase.audio.size / SAMPLE_RATE

    async def label_phrases(self, final: bool = False) -> None:
        timeline = self.speakers.timeline if self.speakers is not None else None
        if timeline is None or not self.unlabelled:
            return
        ready = [
            index
            for index in self.unlabelled
            if final or self._phrase_end(index) <= timeline.covered_seconds
        ]
        if not ready:
            return
        done = set(ready)
        self.unlabelled = [index for index in self.unlabelled if index not in done]
        phrases = self.live.phrases
        spans = [
            (index, phrases[index].audio, phrases[index].start_seconds, self.phrases[index]["text"])
            for index in ready
        ]
        for index in ready:  # labelled: its audio is no longer needed
            phrases[index] = replace(phrases[index], audio=None)
        items = await speakers.segments_for(self.transcriber, timeline, spans, **self.read)
        await self.websocket.send_json({"type": "segments", "items": items})

    async def on_labels(self, labels: dict, final: bool) -> None:
        now = time.monotonic()
        if now - self.lag_sent < LAG_INTERVAL and not final:
            return
        self.lag_sent = now
        timeline = self.speakers.timeline
        start = self.lane_frame * timeline.frame_seconds
        active, self.lane_frame = timeline.bins(self.lane_frame, LANE_BIN_SECONDS)
        await self.websocket.send_json(
            {
                "type": "labels",
                "lag_ms": round(self.speakers.lag_seconds * 1000),
                "from": round(start, 3),
                "bin_ms": LANE_BIN_SECONDS * 1000,
                "active": active,
            }
        )

    async def run_speakers(self) -> None:
        try:
            await self.speakers.run(self.on_labels)
        except (asyncio.CancelledError, WebSocketDisconnect):
            raise
        except Exception as failure:
            print(f"realtime: speaker labels failed ({type(failure).__name__})", flush=True)
            self.speakers, self.unlabelled = None, []
            with contextlib.suppress(Exception):
                await self.websocket.send_json({"type": "notice", "code": "speakers_unavailable"})

    async def run(self) -> None:
        if self.speakers is not None:
            self.speaker_task = asyncio.create_task(self.run_speakers())
            self.speaker_task.add_done_callback(lambda t: t.cancelled() or t.exception())
        try:
            await self._loop()
        except asyncio.CancelledError:
            raise
        except Exception as failure:
            self.running = False
            with contextlib.suppress(Exception):
                await self.websocket.send_json(error_payload("stopped", str(failure)))

    async def _loop(self) -> None:
        await self.open()
        while self.running:
            if self.labels_ready():
                await self.label_phrases()
            elif not await self.advance():
                await asyncio.sleep(0.02)

    async def finish(self) -> None:
        await self.open()
        frames, self.inbox = self.inbox, []
        live = self.live
        rebuilt = self.transcriber.generation != self.generation
        self.generation = self.transcriber.generation

        def flush() -> list[LivePhrase]:
            if rebuilt:  # the decoder was rebuilt since the last step: restart the stream
                live.reset_stream()
            for frame in frames:
                live.push(frame)
            live.flush()
            return self._take()

        new, _ = await self.transcriber.run(flush)
        self._record(new)
        self.pending = None
        await self.send()
        task = self.speaker_task
        if self.speakers is not None and task is not None and not task.done():
            self.speakers.finish()
            with contextlib.suppress(Exception):
                await asyncio.wait_for(asyncio.shield(task), LABELS_WAIT_SECONDS)
        await self.label_phrases(final=True)
        await self.websocket.send_json({"type": "stopped"})

    def close(self) -> None:
        self.running = False
        if self.speaker_task is not None:
            self.speaker_task.cancel()


def requested_max_seconds(value) -> float | None:
    if isinstance(value, bool) or not isinstance(value, int | float) or not math.isfinite(value):
        return None
    low, high = MAX_SECONDS_RANGE
    return min(max(float(value), low), high)


def open_session(
    websocket: WebSocket,
    transcriber: Transcriber,
    request: dict,
    diarizer_url: str | None = None,
) -> Session:
    caps = transcriber.capabilities
    mode = requested_mode(request.get("mode"), caps)
    window = requested_window(request.get("window"), caps)
    words = requested_words(request.get("vocabulary"))
    speaker = requested_voiceprint(request.get("speaker"), caps)
    want_speakers = request.get("speakers") is True
    if speaker is not None and want_speakers:
        raise Refused("bad_request", "Focus mode and speaker labels cannot be used together.")
    options = {
        "vocabulary": words,
        "diarizer_url": diarizer_url if want_speakers else None,
        "mode": mode,
        "speaker": speaker,
    }
    if window is not None:
        return Session(websocket, transcriber, method="stream", window=window, **options)
    max_seconds = requested_max_seconds(request.get("max_seconds"))
    phrases = PhraseConfig(max_seconds=max_seconds) if max_seconds is not None else None
    return Session(websocket, transcriber, method="draft", phrases=phrases, **options)


async def serve(
    websocket: WebSocket,
    transcriber: Transcriber,
    diarizer_url: str | None = None,
) -> None:
    await websocket.accept()
    session: Session | None = None
    worker: asyncio.Task | None = None
    try:
        while True:
            message = await websocket.receive()
            if message["type"] == "websocket.disconnect":
                break
            if message.get("bytes") is not None:
                if session is not None and session.running:
                    session.push(message["bytes"])
                continue
            try:
                request = json.loads(message.get("text") or "{}")
            except json.JSONDecodeError:
                continue
            kind = request.get("type") if isinstance(request, dict) else None
            if kind == "start":
                try:
                    new = open_session(websocket, transcriber, request, diarizer_url)
                except Refused as refused:
                    await websocket.send_json(refused.payload)
                    continue
                if worker is not None and session is not None:
                    session.close()
                    worker.cancel()
                    worker = None
                session = new
                worker = asyncio.create_task(session.run())
            elif kind == "stop":
                if session is None or worker is None:
                    await websocket.send_json({"type": "stopped"})
                    continue
                session.running = False
                await worker
                worker = None
                try:
                    await session.finish()
                except Exception as failure:
                    with contextlib.suppress(Exception):
                        await websocket.send_json(error_payload("stopped", str(failure)))
                        await websocket.send_json({"type": "stopped"})
                finally:
                    session.close()
                    session = None
    except WebSocketDisconnect:
        pass
    finally:
        if session is not None:
            session.close()
        if worker is not None:
            worker.cancel()
