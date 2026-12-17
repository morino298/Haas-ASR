"""Speaker labels: Haas combined with NVIDIA's Nemotron-3-Diarization.

The diarization server (``demos/diarizer/server.py``, running in its own process because
Nemotron-3-Diarization requires a newer NeMo than ``haas-asr`` pins) labels every 10 ms
frame with each speaker's probability of talking. This module turns those frame labels
into speaker lines: a stretch of audio (a long-form chunk or settled real-time phrase)
with one speaker keeps its own transcript, attributed to that speaker; one with several
speakers is re-transcribed per speaker from a copy of the audio keeping only that
speaker's frames. Speakers are numbered by first appearance in a recording.
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable

import numpy as np

from haas_asr.audio import SAMPLE_RATE

from .audio import float_to_pcm16

ACTIVE = 0.5  # speaker probability threshold for active speech
MIN_SPEAKER_SECONDS = 0.3  # shorter blips do not get their own line
MASK_PAD_SECONDS = 0.05  # padding around a speaker's frames into silence
RUN_GAP_SECONDS = 1.0  # pauses shorter than this stay within one speaker line
RUN_MARGIN_SECONDS = 0.3  # silent margin around each masked stretch
READ_BATCH = 32  # speaker segments transcribed per call
LOOK_BACK_SECONDS = 10.0  # how far back ``likeliest`` looks when nobody is active
PIECE_SECONDS = 30.0  # audio chunk size per HTTP post during offline diarization


def bool_runs(on: np.ndarray, join_gap: float = 0) -> list[tuple[int, int]]:
    """Each run of True in ``on``: ``[(first, end)]``, joining gaps shorter than ``join_gap``."""
    edges = np.flatnonzero(np.diff(np.r_[0, np.asarray(on, np.int8), 0]))
    runs: list[tuple[int, int]] = []
    for a, b in zip(edges[::2], edges[1::2], strict=True):
        if runs and a - runs[-1][1] < join_gap:
            runs[-1] = (runs[-1][0], int(b))
        else:
            runs.append((int(a), int(b)))
    return runs


class SpeakerTimeline:
    """Per-frame speaker probabilities for one recording, and who spoke when."""

    def __init__(self, num_speakers: int, frame_seconds: float) -> None:
        self.probs = np.zeros((0, num_speakers), dtype=np.float32)
        self.frame_seconds = frame_seconds

    @property
    def covered_seconds(self) -> float:
        return len(self.probs) * self.frame_seconds

    def extend(self, probs) -> None:
        probs = np.asarray(probs, dtype=np.float32).reshape(-1, self.probs.shape[1])
        self.probs = np.concatenate([self.probs, probs])

    def window(self, start: float, samples: int) -> np.ndarray:
        first = int(round(start / self.frame_seconds))
        count = int(np.ceil(samples / SAMPLE_RATE / self.frame_seconds))
        return self.probs[first : first + count]

    def bins(self, first: int, seconds: float) -> tuple[list[int], int]:
        """Bitmask per ``seconds``-long bin from frame ``first`` (bit s = speaker s)."""
        per = max(1, int(round(seconds / self.frame_seconds)))
        count = (len(self.probs) - first) // per
        if count <= 0:
            return [], first
        active = self.probs[first : first + count * per] >= ACTIVE
        heard = active.reshape(count, per, -1).any(axis=1)
        masks = heard @ (1 << np.arange(heard.shape[1]))
        return [int(m) for m in masks], first + count * per

    def lanes(self) -> dict[int, list[list[float]]]:
        """Each speaker's speaking intervals in seconds: ``{speaker: [[start, end], ...]}``."""
        active = self.probs >= ACTIVE
        frame = self.frame_seconds
        return {
            s: [[a * frame, b * frame] for a, b in bool_runs(active[:, s], 0.3 / frame)]
            for s in range(active.shape[1])
            if active[:, s].any()
        }

    def likeliest(self, start: float, samples: int) -> int | None:
        """Speaker with the most probability over the span, or the last speaker heard before it."""
        span = self.window(start, samples)
        if len(span) and span.sum(axis=0).max() > 0.05 * len(span):
            return int(span.sum(axis=0).argmax())
        first = int(round(start / self.frame_seconds))
        back = self.probs[max(0, first - int(LOOK_BACK_SECONDS / self.frame_seconds)) : first]
        heard = np.nonzero((back >= ACTIVE).any(axis=1))[0]
        return int(back[heard[-1]].argmax()) if len(heard) else None

    def dominant(self) -> int | None:
        """Speaker with the most probability over the whole recording."""
        heard = np.nonzero((self.probs >= ACTIVE).any(axis=0))[0]
        if not len(heard):
            return None
        mass = self.probs.sum(axis=0)
        return int(max(heard, key=lambda s: mass[s]))


def add_labels(timeline: SpeakerTimeline | None, labels: dict) -> SpeakerTimeline:
    if timeline is None:
        timeline = SpeakerTimeline(int(labels["speakers"]), float(labels["frame_ms"]) / 1000)
    timeline.frame_seconds = float(labels["frame_ms"]) / 1000
    timeline.extend(labels["probs"])
    return timeline


async def diarize_recording(
    url: str, audio: np.ndarray, transport=None, progress=None
) -> SpeakerTimeline:
    """Diarize a whole recording via the diarizer server's offline endpoint."""
    import httpx

    piece = int(PIECE_SECONDS * SAMPLE_RATE)
    timeline = None
    async with httpx.AsyncClient(
        base_url=url.rstrip("/"), timeout=120, trust_env=False, transport=transport
    ) as http:
        response = await http.post("/v1/diarize_offline/sessions")
        response.raise_for_status()
        path = f"/v1/diarize_offline/sessions/{response.json()['id']}"
        try:
            for start in range(0, audio.size, piece):
                response = await http.post(
                    f"{path}/audio", content=float_to_pcm16(audio[start : start + piece])
                )
                response.raise_for_status()
                timeline = add_labels(timeline, response.json())
                if progress is not None:
                    await progress(min(audio.size, start + piece) / SAMPLE_RATE)
            response = await http.post(f"{path}/finish")
            response.raise_for_status()
            timeline = add_labels(timeline, response.json())
        finally:
            try:
                await http.delete(path)
            except httpx.HTTPError:
                pass
    return timeline


class LiveSpeakers:
    """One live recording's streaming diarization session on the diarizer server."""

    def __init__(self, url: str, transport=None) -> None:
        self.url = url.rstrip("/")
        self._transport = transport
        self._queue: asyncio.Queue[bytes | None] = asyncio.Queue()
        self.timeline: SpeakerTimeline | None = None
        self.received = 0

    def push(self, pcm16: bytes) -> None:
        self.received += len(pcm16) // 2
        self._queue.put_nowait(pcm16)

    def finish(self) -> None:
        self._queue.put_nowait(None)

    @property
    def lag_seconds(self) -> float:
        covered = self.timeline.covered_seconds if self.timeline is not None else 0.0
        return max(0.0, self.received / SAMPLE_RATE - covered)

    async def run(self, on_labels: Callable[[dict, bool], Awaitable[None]]) -> None:
        import httpx

        async with httpx.AsyncClient(
            base_url=self.url, timeout=30, trust_env=False, transport=self._transport
        ) as http:
            response = await http.post("/v1/diarize/sessions")
            response.raise_for_status()
            path = f"/v1/diarize/sessions/{response.json()['id']}"
            try:
                while True:
                    chunk = await self._queue.get()
                    parts, done = ([] if chunk is None else [chunk]), chunk is None
                    while not done and not self._queue.empty():
                        more = self._queue.get_nowait()
                        done = more is None
                        if more is not None:
                            parts.append(more)
                    if parts:
                        response = await http.post(f"{path}/audio", content=b"".join(parts))
                        response.raise_for_status()
                        self.timeline = add_labels(self.timeline, response.json())
                        await on_labels(response.json(), False)
                    if done:
                        response = await http.post(f"{path}/finish")
                        response.raise_for_status()
                        self.timeline = add_labels(self.timeline, response.json())
                        await on_labels(response.json(), True)
                        return
            finally:
                try:
                    await http.delete(path)
                except httpx.HTTPError:
                    pass


def speaker_masks(timeline: SpeakerTimeline, start: float, samples: int) -> list[tuple]:
    """Per-speaker 0/1 sample masks over ``samples`` from ``start`` (s), ordered by entry."""
    frame = timeline.frame_seconds
    probs = timeline.window(start, samples)
    if not len(probs):
        return []
    heard = probs >= ACTIVE
    owner = np.where(heard.any(axis=1), probs.argmax(axis=1), -1)
    active = owner[:, None] == np.arange(probs.shape[1])[None, :]
    nobody = ~active.any(axis=1)
    pad = int(round(MASK_PAD_SECONDS / frame))
    hop = int(round(frame * SAMPLE_RATE))
    found = []
    for speaker in range(active.shape[1]):
        frames = active[:, speaker]
        if frames.sum() * frame < MIN_SPEAKER_SECONDS:
            continue
        widened = np.convolve(frames.astype(float), np.ones(2 * pad + 1), mode="same") > 0
        widened &= frames | nobody
        mask = np.repeat(widened, hop)[:samples]
        mask = np.pad(mask, (0, samples - mask.size))
        found.append((int(np.argmax(frames)), speaker, mask))
    return [(speaker, mask) for _, speaker, mask in sorted(found, key=lambda f: f[0])]


async def speaker_lines(
    transcriber,
    timeline: SpeakerTimeline,
    spans: list[tuple[np.ndarray, float]],
    batch: int = READ_BATCH,
    **read,
) -> list[list[dict] | None]:
    """Re-transcribe multi-speaker spans per speaker; single-speaker spans return None."""
    margin = int(RUN_MARGIN_SECONDS * SAMPLE_RATE)
    gap = int(RUN_GAP_SECONDS * SAMPLE_RATE)
    shortest = int(MIN_SPEAKER_SECONDS * SAMPLE_RATE)
    pieces: list[tuple[int, int, int, int, np.ndarray]] = []
    for i, (audio, start) in enumerate(spans):
        masks = speaker_masks(timeline, start, audio.size)
        if len(masks) < 2:
            continue
        for speaker, mask in masks:
            copy = audio * mask
            for a, b in bool_runs(mask, gap):
                if b - a >= shortest:
                    lo, hi = max(0, a - margin), min(audio.size, b + margin)
                    pieces.append((i, speaker, a, b, copy[lo:hi]))
    texts: list[str] = []
    for first in range(0, len(pieces), max(1, batch)):
        group = [p[4] for p in pieces[first : first + max(1, batch)]]
        read_texts, _ = await transcriber.transcribe(group, batch_size=len(group), **read)
        texts += read_texts
    found: dict[int, list[dict]] = {}
    for (i, speaker, a, b, _), text in zip(pieces, texts, strict=True):
        start = spans[i][1]
        found.setdefault(i, []).append(
            {
                "speaker": speaker,
                "text": text,
                "start": start + a / SAMPLE_RATE,
                "end": start + b / SAMPLE_RATE,
            }
        )
    results: list[list[dict] | None] = [None] * len(spans)
    for i, lines in found.items():
        merged: list[dict] = []
        for line in sorted(lines, key=lambda line: line["start"]):
            if not line["text"]:
                continue
            if merged and merged[-1]["speaker"] == line["speaker"]:
                merged[-1]["text"] += line["text"]
                merged[-1]["end"] = max(merged[-1]["end"], line["end"])
            else:
                merged.append(line)
        results[i] = merged or None
    return results


def labelled(
    timeline: SpeakerTimeline, audio: np.ndarray, start: float, text: str, lines
) -> list[dict]:
    """Attach speaker lines if multi-speaker, else assign ``text`` to its likeliest speaker."""
    if lines:
        return lines
    if not text:
        return []
    speaker = timeline.likeliest(start, audio.size)
    if speaker is None:
        speaker = timeline.dominant()
    return [
        {"speaker": speaker, "text": text, "start": start, "end": start + audio.size / SAMPLE_RATE}
    ]


async def segments_for(
    transcriber,
    timeline: SpeakerTimeline,
    spans: list[tuple[int, np.ndarray, float, str]],
    batch: int = READ_BATCH,
    **read,
) -> list[dict]:
    """Build ``[{"index", "segments": [...]}]`` speaker segments for ``spans``."""
    found = await speaker_lines(
        transcriber, timeline, [(audio, start) for _, audio, start, _ in spans], batch, **read
    )
    return [
        {"index": index, "segments": labelled(timeline, audio, start, text, lines)}
        for (index, audio, start, text), lines in zip(spans, found, strict=True)
    ]
