"""Long-form demo: upload or record audio of any length and stream chunked results.

Protocol on ``/ws/longform``, one recording per message sequence::

    page -> server  {"type": "start", "bytes": N, "speakers": bool, "vocabulary": [...],
                     "mode": str | null, "speaker": voiceprint | null}, then binary frames
    server -> page  {"type": "progress", "received": n, "total": N}
                    {"type": "plan", "duration", "chunks", "peaks", "speakers"}
                    {"type": "chunks", "items": [{"index", "start", "end", "text"}], "done"}
                    {"type": "diarizing", "done", "total"}
                    {"type": "speakers", "lanes": {speaker: [[start, end], ...]}}
                    {"type": "segments", "items": [{"index", "segments": [...]}], "done"}
                    {"type": "notice", "code": "speakers_unavailable"}
                    {"type": "done", "duration", "chunks", "timings": {"asr", "diarization"?}}
                    {"type": "error", "code", "message", ...}
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import time

import numpy as np
from fastapi import WebSocket, WebSocketDisconnect

import haas_asr
from haas_asr.audio import SAMPLE_RATE

from . import speakers
from .audio import decode_audio
from .focus import requested_voiceprint
from .inference import Refused, Transcriber, error_payload, requested_mode
from .vocabulary import MarkedSocket, Marks, Vocabulary, requested_words

PEAK_BINS = 1600
SPEAKER_GROUP = 16  # chunks whose speaker lines are computed and sent together


def waveform_peaks(audio: np.ndarray, bins: int = PEAK_BINS) -> list[int]:
    """Max |amplitude| per bin, scaled to 0-255, for drawing the waveform."""
    if audio.size == 0:
        return []
    starts = np.linspace(0, audio.size, min(bins, audio.size) + 1, dtype=np.int64)[:-1]
    peaks = np.maximum(np.maximum.reduceat(audio, starts), -np.minimum.reduceat(audio, starts))
    top = float(np.percentile(peaks, 99.5)) or 1.0
    return np.clip(peaks / top * 255, 0, 255).astype(int).tolist()


async def receive_file(websocket: WebSocket, total: int) -> tuple[bytes | None, dict | None]:
    """Read ``total`` bytes of binary frames, reporting progress roughly every 200 ms.

    If a new JSON ``start`` message arrives before ``total`` bytes are received (e.g. the
    previous upload was abandoned), returns ``(None, next_request)`` so the server can
    resync cleanly.
    """
    data = bytearray()
    last_report = 0.0
    while len(data) < total:
        message = await websocket.receive()
        if message["type"] == "websocket.disconnect":
            raise WebSocketDisconnect()
        if message.get("text") is not None:
            try:
                control = json.loads(message["text"])
            except json.JSONDecodeError:
                continue
            if isinstance(control, dict) and control.get("type") == "start":
                return None, control
            continue
        if message.get("bytes"):
            data += message["bytes"]
            now = time.perf_counter()
            if now - last_report > 0.2 or len(data) >= total:
                last_report = now
                await websocket.send_json(
                    {"type": "progress", "received": len(data), "total": total}
                )
    del data[total:]
    return bytes(data), None


async def transcribe_recording(
    websocket: WebSocket,
    transcriber: Transcriber,
    audio: np.ndarray,
    batch_size: int,
    *,
    vocabulary: Vocabulary | None = None,
    diarizer_url: str | None = None,
    mode: str | None = None,
    speaker: np.ndarray | None = None,
) -> None:
    duration = audio.size / SAMPLE_RATE
    bounds, peaks = await asyncio.to_thread(
        lambda: (haas_asr.split_at_quiet_points(audio), waveform_peaks(audio))
    )
    vocabulary = vocabulary or None
    read = {"vocabulary": vocabulary, "mode": mode, "speaker": speaker}
    await websocket.send_json(
        {
            "type": "plan",
            "duration": duration,
            "chunks": [[start / SAMPLE_RATE, end / SAMPLE_RATE] for start, end in bounds],
            "peaks": peaks,
            "speakers": diarizer_url is not None,
        }
    )
    timings = {"asr": 0.0}
    diarizing = None
    if diarizer_url is not None:

        async def progress(done: float) -> None:
            await websocket.send_json({"type": "diarizing", "done": done, "total": duration})

        async def diarize() -> speakers.SpeakerTimeline:
            started = time.perf_counter()
            timeline = await speakers.diarize_recording(diarizer_url, audio, progress=progress)
            timings["diarization"] = time.perf_counter() - started
            return timeline

        diarizing = asyncio.create_task(diarize())
        diarizing.add_done_callback(lambda task: task.cancelled() or task.exception())

    texts: list[str] = []
    try:
        for first in range(0, len(bounds), batch_size):
            group = bounds[first : first + batch_size]
            group_texts, seconds = await transcriber.transcribe(
                [audio[start:end] for start, end in group], **read
            )
            timings["asr"] += seconds
            texts += group_texts
            items = [
                {"index": first + i, "start": s / SAMPLE_RATE, "end": e / SAMPLE_RATE, "text": t}
                for i, ((s, e), t) in enumerate(zip(group, group_texts, strict=True))
            ]
            await websocket.send_json(
                {"type": "chunks", "items": items, "done": first + len(group)}
            )

        if diarizing is not None:
            try:
                timeline = await diarizing
            except WebSocketDisconnect:
                raise
            except Exception as failure:
                print(f"longform: speaker labels failed ({type(failure).__name__})", flush=True)
                timings.pop("diarization", None)
                await websocket.send_json({"type": "notice", "code": "speakers_unavailable"})
            else:
                await websocket.send_json({"type": "speakers", "lanes": timeline.lanes()})
                await _send_speaker_lines(
                    websocket,
                    transcriber,
                    audio,
                    bounds,
                    texts,
                    timeline,
                    read,
                    timings,
                    batch_size,
                )
    finally:
        if diarizing is not None and not diarizing.done():
            diarizing.cancel()

    await websocket.send_json(
        {"type": "done", "duration": duration, "chunks": len(bounds), "timings": timings}
    )


async def _send_speaker_lines(
    websocket, transcriber, audio, bounds, texts, timeline, read, timings, batch_size
) -> None:
    for first in range(0, len(bounds), SPEAKER_GROUP):
        group = bounds[first : first + SPEAKER_GROUP]
        spans = [
            (first + i, audio[lo:hi], lo / SAMPLE_RATE, texts[first + i])
            for i, (lo, hi) in enumerate(group)
        ]
        started = time.perf_counter()
        items = await speakers.segments_for(
            transcriber,
            timeline,
            spans,
            min(speakers.READ_BATCH, batch_size),
            **read,
        )
        timings["asr"] += time.perf_counter() - started
        await websocket.send_json({"type": "segments", "items": items, "done": first + len(group)})


async def serve(
    websocket: WebSocket,
    transcriber: Transcriber,
    max_upload_bytes: int,
    longform_batch: int = 128,
    diarizer_url: str | None = None,
) -> None:
    await websocket.accept()
    queued_request: dict | None = None
    try:
        while True:
            if queued_request is not None:
                request, queued_request = queued_request, None
            else:
                message = await websocket.receive()
                if message["type"] == "websocket.disconnect":
                    break
                if message.get("text") is None:
                    continue  # leftover binary frames from a refused upload
                try:
                    request = json.loads(message["text"])
                except json.JSONDecodeError:
                    continue
            if not isinstance(request, dict) or request.get("type") != "start":
                continue

            total = request.get("bytes")
            if isinstance(total, bool) or not isinstance(total, int) or total <= 0:
                await websocket.send_json(error_payload("unreadable", "The file is empty."))
                continue
            if total > max_upload_bytes:
                limit_mb = max_upload_bytes // 1_000_000
                await websocket.send_json(
                    error_payload(
                        "too_large", f"Files up to {limit_mb} MB are accepted.", mb=limit_mb
                    )
                )
                continue

            try:
                mode = requested_mode(request.get("mode"), transcriber.capabilities)
                words = requested_words(request.get("vocabulary"))
                speaker = requested_voiceprint(request.get("speaker"), transcriber.capabilities)
                want_speakers = request.get("speakers") is True
                if speaker is not None and want_speakers:
                    raise Refused(
                        "bad_request", "Focus mode and speaker labels cannot be used together."
                    )
            except Refused as refused:
                await websocket.send_json(refused.payload)
                continue

            raw, queued_request = await receive_file(websocket, total)
            if raw is None:
                continue
            try:
                audio = await asyncio.to_thread(decode_audio, raw)
            except ValueError as err:
                await websocket.send_json(error_payload("unreadable", str(err)))
                continue

            socket = MarkedSocket(websocket, Marks(words))
            try:
                await transcribe_recording(
                    socket,
                    transcriber,
                    audio,
                    longform_batch,
                    vocabulary=words,
                    diarizer_url=diarizer_url if want_speakers else None,
                    mode=mode,
                    speaker=speaker,
                )
            except WebSocketDisconnect:
                raise
            except Exception as err:
                with contextlib.suppress(Exception):
                    await websocket.send_json(error_payload("failed", str(err)))
    except WebSocketDisconnect:
        pass
