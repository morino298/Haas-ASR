"""CPU tests for the refined local demos (using fakes: no model or GPU needed)."""

from __future__ import annotations

import asyncio
import io
import struct
import types

import numpy as np
import pytest
import soundfile as sf

httpx = pytest.importorskip("httpx", reason="needs demo group (uv sync --group demo)")
pytest.importorskip("fastapi", reason="needs demo group (uv sync --group demo)")
from fastapi.testclient import TestClient  # noqa: E402

from demos import audio as demo_audio  # noqa: E402
from demos import focus, inference, longform, realtime, speakers  # noqa: E402
from demos.app import create_app  # noqa: E402
from demos.diarizer import server as diarizer_server  # noqa: E402
from demos.vocabulary import (  # noqa: E402
    MAX_CHARS,
    MAX_READINGS,
    MAX_WORDS,
    MarkedSocket,
    Marks,
    annotate,
    requested_words,
)
from haas_asr import Vocabulary  # noqa: E402
from haas_asr.audio import SAMPLE_RATE  # noqa: E402
from haas_asr.live import LiveSession  # noqa: E402
from haas_asr.streaming import StreamingContext  # noqa: E402

FRAME_SAMPLES = 1280  # 80 ms encoder frame


def wav_bytes(audio: np.ndarray) -> bytes:
    buf = io.BytesIO()
    sf.write(buf, np.asarray(audio, np.float32), SAMPLE_RATE, format="WAV")
    return buf.getvalue()


def speech(seconds: float, level: float = 0.2, seed: int = 0) -> np.ndarray:
    return (
        np.random.default_rng(seed)
        .uniform(-level, level, int(seconds * SAMPLE_RATE))
        .astype(np.float32)
    )


def silence(seconds: float) -> np.ndarray:
    return np.zeros(int(seconds * SAMPLE_RATE), dtype=np.float32)


def stamped_frames(audio: np.ndarray, frame_ms: int = 100) -> list[bytes]:
    step = int(SAMPLE_RATE * frame_ms / 1000)
    out = []
    for i, start in enumerate(range(0, audio.size, step)):
        pcm = demo_audio.float_to_pcm16(audio[start : start + step])
        out.append(struct.pack("<d", float(i * frame_ms)) + pcm)
    return out


def fake_letters(audio: np.ndarray) -> str:
    return "a" * round(np.count_nonzero(np.abs(audio) > 0.01) / (SAMPLE_RATE / 2))


class FakeTranscriber:
    """Minimal v1.0-like transcriber (no modes, streaming, or Focus mode)."""

    capabilities = inference.NO_CAPABILITIES

    def __init__(self) -> None:
        self.calls: list[int] = []
        self.modes: list[str | None] = []
        self.speakers: list[np.ndarray | None] = []
        self.vocabularies: list[Vocabulary | None] = []
        self.streams: list[FakeStream] = []
        self.generation = 0

    def read(self, audios, vocabulary=None, mode=None, speaker=None, **_):
        self.calls.append(len(audios))
        self.modes.append(mode)
        self.speakers.append(speaker)
        self.vocabularies.append(vocabulary)
        if vocabulary:
            return ["ハースです" for _ in audios]
        return [fake_letters(a) for a in audios]

    async def transcribe(self, audios, batch_size=None, vocabulary=None, mode=None, speaker=None):
        return self.read(audios, vocabulary=vocabulary, mode=mode, speaker=speaker), 0.002

    def live_session(self, **options):
        return FakeLive(self, **options)

    async def run(self, fn):
        await asyncio.sleep(0)
        return fn(), 0.001


class FakeLive(LiveSession):
    """A real LiveSession (phrases, commits, drafts) on fake streams and reads."""

    def __init__(self, transcriber: FakeTranscriber, **options):
        self.fake = transcriber
        super().__init__(None, transcriber=transcriber.read, **options)

    def _check(self) -> None:
        pass

    def _new_stream(self):
        o = self.options
        window = (self.chunk or 2, self.right or 8)
        stream = FakeStream(*window, o["mode"], o["speaker"], o["vocabulary"])
        self.fake.streams.append(stream)
        return stream


class FakeStream:
    def __init__(self, chunk: int, right: int, mode, speaker=None, vocabulary=None) -> None:
        self.chunk = chunk * FRAME_SAMPLES
        self.right = right * FRAME_SAMPLES
        self.mode = mode
        self.speaker = speaker
        self.vocabulary = vocabulary
        self.samples = np.zeros(0, dtype=np.float32)
        self.decoded = 0
        self.text = ""
        self.flushed = False

    @property
    def audio(self):
        return types.SimpleNamespace(numel=lambda: self.samples.size)

    def push(self, samples: np.ndarray) -> None:
        assert not self.flushed
        self.samples = np.concatenate([self.samples, samples])

    def ready(self) -> bool:
        return not self.flushed and self.samples.size > self.decoded + self.chunk + self.right

    def step(self) -> bool:
        self.decoded += self.chunk
        self.text = self._read(self.samples[: self.decoded])
        return True

    def flush(self) -> str:
        self.flushed = True
        self.decoded = self.samples.size
        self.text = self._read(self.samples)
        return self.text

    def _read(self, samples: np.ndarray) -> str:
        text = fake_letters(samples)
        return "ハースです" if self.vocabulary and text else text


class StreamingTranscriber(FakeTranscriber):
    """v1.5-like transcriber with modes, streaming, and Focus mode."""

    capabilities = {
        "modes": ["verbatim", "intended"],
        "streaming": {"default": [2, 8], "windows": [[1, 6], [2, 8], [2, 12]], "frame_ms": 80},
        "focus": {"dim": 4, "min_seconds": 1.0, "max_seconds": 20.0},
    }

    def __init__(self) -> None:
        super().__init__()
        self.enrolled: np.ndarray | None = None

    async def voiceprint(self, audio: np.ndarray) -> np.ndarray:
        await asyncio.sleep(0)
        self.enrolled = audio
        level = float(np.sqrt(np.mean(audio**2)))
        vec = np.array([level, 1.0, 0.0, 0.0], dtype=np.float32)
        return vec / np.linalg.norm(vec)


# ------------------------------------------------------------------ capabilities & helpers


def test_capabilities_discovers_modes_streaming_and_focus():
    fake_v15 = types.SimpleNamespace(
        modes=("verbatim", "intended"),
        set_mode=lambda m: None,
        has_speaker_condition=True,
        speaker_embedder=types.SimpleNamespace(dim=192),
        streaming_window=StreamingContext(left=70, chunk=2, right=8),
        cfg={"unified": {"chunks": [1, 2, 7, 13], "rights": [0, 1, 3, 7, 13]}},
        preprocessor=types.SimpleNamespace(featurizer=types.SimpleNamespace(hop_length=160)),
        encoder=types.SimpleNamespace(subsampling_factor=8),
    )
    caps = inference.capabilities(fake_v15)
    assert caps["modes"] == ["verbatim", "intended"]
    assert caps["streaming"]["default"] == [2, 8]
    assert caps["streaming"]["frame_ms"] == 80
    assert [1, 6] in caps["streaming"]["windows"]
    assert [2, 8] in caps["streaming"]["windows"]
    assert [2, 12] in caps["streaming"]["windows"]
    assert caps["focus"] == {"dim": 192, "min_seconds": 1.0, "max_seconds": 20.0}
    assert inference.requested_mode("intended", caps) == "intended"
    assert inference.requested_window([2, 8], caps) == (2, 8)
    with pytest.raises(inference.Refused):
        inference.requested_mode("unknown", caps)
    with pytest.raises(inference.Refused):
        inference.requested_window([7, 7], caps)
    with pytest.raises(inference.Refused):
        inference.requested_window([True, 8], caps)


def test_model_display_name():
    assert inference.model_display_name("third-intelligence/Haas-ja-v1.5") == "Haas-ja-v1.5"
    assert inference.model_display_name("/models/Haas-ja-v1.5.nemo") == "Haas-ja-v1.5"


# ------------------------------------------------------------------ vocabulary & focus


def test_vocabulary_validation_and_marks_respect_kana_rules():
    vocab = requested_words(
        [
            {"text": " Haas ", "readings": ["ハース", " ハース", "Haas", "x" * (MAX_CHARS + 1)]},
            {"text": "有難う", "readings": "ありがとう"},
            {"text": "x" * (MAX_CHARS + 1)},
            "AIモデル",
            42,
        ]
    )
    assert vocab.words == {"Haas": ("ハース",), "有難う": ("ありがとう",), "AIモデル": ()}
    many = requested_words([{"text": f"w{i}", "readings": list("abcdefg")} for i in range(150)])
    assert len(many.words) == MAX_WORDS
    assert all(len(r) == MAX_READINGS for r in many.words.values())

    marks = Marks(vocab)
    # Katakana reading matches katakana; hiragana reading matches both hiragana and katakana.
    msg = {"items": [{"text": "ハース"}, {"segments": [{"text": "はーす、アリガトウ、有難う"}]}]}
    annotated = annotate(msg, marks)
    assert annotated["items"][0]["marks"] == [[0, 3, "Haas"]]
    assert annotated["items"][1]["segments"][0]["marks"] == [
        [4, 9, "有難う"],
        [10, 13, "有難う"],
    ]

    sent = []

    class DummySocket:
        async def send_json(self, payload):
            sent.append(payload)

    asyncio.run(MarkedSocket(DummySocket(), marks).send_json({"text": "Haas"}))
    assert sent == [{"text": "Haas", "marks": [[0, 4, "Haas"]]}]


def test_focus_validation():
    caps = StreamingTranscriber.capabilities
    vp = focus.requested_voiceprint([1.0, 0.0, 0.0, 0.0], caps)
    assert vp is not None and np.isclose(np.linalg.norm(vp), 1.0)
    with pytest.raises(inference.Refused):
        focus.requested_voiceprint([1.0, 0.0], caps)  # wrong dim
    with pytest.raises(inference.Refused):
        focus.requested_voiceprint([0.0, 0.0, 0.0, 0.0], caps)  # zero norm
    with pytest.raises(inference.Refused):
        focus.requested_voiceprint([1.0, 0.0, 0.0, 0.0], inference.NO_CAPABILITIES)
    with pytest.raises(inference.Refused):
        focus.enrollment_audio(silence(2.0))
    with pytest.raises(inference.Refused):
        focus.enrollment_audio(speech(0.3))


# ------------------------------------------------------------------ speakers & diarizer


def _timeline(*turns, seconds: float, count: int = 2) -> speakers.SpeakerTimeline:
    tl = speakers.SpeakerTimeline(count, 0.01)
    probs = np.zeros((int(seconds / 0.01), count), np.float32)
    for spk, a, b in turns:
        probs[int(a / 0.01) : int(b / 0.01), spk] = 0.9
    tl.extend(probs)
    return tl


def _fake_diarizer_transport(seconds_per_speaker: float = 1.0):
    state = {"received": 0, "sent": 0, "deleted": 0}

    def labels():
        total = state["received"] // SAMPLE_RATE * 100
        probs = [
            [0.9, 0.0] if (i // int(seconds_per_speaker * 100)) % 2 == 0 else [0.0, 0.9]
            for i in range(state["sent"], total)
        ]
        state["sent"] = total
        return {"probs": probs, "frame_ms": 10.0, "speakers": 2}

    def handle(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if request.method == "DELETE":
            state["deleted"] += 1
            return httpx.Response(200, json={"closed": True})
        if path.endswith("/sessions"):
            return httpx.Response(200, json={"id": "s1"})
        if path.endswith("/audio"):
            state["received"] += len(request.content) // 2
            return httpx.Response(200, json=labels())
        if path.endswith("/finish"):
            state["received"] = -(-state["received"] // SAMPLE_RATE) * SAMPLE_RATE
            return httpx.Response(200, json=labels())
        return httpx.Response(404)

    return httpx.MockTransport(handle), state


def test_speaker_masks_lines_and_client():
    tl = _timeline((0, 0, 2), (1, 2, 4), seconds=4)
    masks = speakers.speaker_masks(tl, 0.0, 4 * SAMPLE_RATE)
    assert [s for s, _ in masks] == [0, 1]
    assert not (masks[0][1] & masks[1][1]).any()
    reader = FakeTranscriber()
    items = asyncio.run(speakers.segments_for(reader, tl, [(0, speech(4), 0.0, "whole")]))
    assert [seg["speaker"] for seg in items[0]["segments"]] == [0, 1]

    # Single speaker keeps its original text without re-transcribing.
    tl_one = _timeline((1, 0, 4), seconds=4)
    reader_one = FakeTranscriber()
    one_items = asyncio.run(speakers.segments_for(reader_one, tl_one, [(0, speech(4), 0.0, "ok")]))
    assert reader_one.calls == []
    assert one_items[0]["segments"][0]["speaker"] == 1
    assert one_items[0]["segments"][0]["text"] == "ok"

    # Offline diarizer client
    transport, state = _fake_diarizer_transport()
    progress_calls = []

    async def on_progress(sec: float) -> None:
        progress_calls.append(sec)

    client_tl = asyncio.run(
        speakers.diarize_recording(
            "http://diarizer", speech(35), transport=transport, progress=on_progress
        )
    )
    assert client_tl.covered_seconds == 35.0
    assert progress_calls == [30.0, 35.0]
    assert state["deleted"] == 1


def test_diarizer_server_http_api():
    class FakeDiarizerState:
        def __init__(self) -> None:
            self.samples = 0

        def push(self, audio: np.ndarray) -> None:
            self.samples += audio.size

        def labels(self, final: bool) -> dict:
            n = 2 if final else 1
            return {"probs": [[0.9, 0.1]] * n, "frame_ms": 10.0, "speakers": 2}

    app = diarizer_server.create_app({"diarize": FakeDiarizerState})
    client = TestClient(app)
    assert client.get("/ready").json() == {"ready": True}
    assert client.post("/v1/unknown/sessions").status_code == 404
    sid = client.post("/v1/diarize/sessions").json()["id"]
    audio_resp = client.post(
        f"/v1/diarize/sessions/{sid}/audio", content=demo_audio.float_to_pcm16(speech(0.2))
    )
    assert audio_resp.status_code == 200 and len(audio_resp.json()["probs"]) == 1
    fin_resp = client.post(f"/v1/diarize/sessions/{sid}/finish")
    assert fin_resp.status_code == 200 and len(fin_resp.json()["probs"]) == 2
    assert client.post(f"/v1/diarize/sessions/{sid}/audio", content=b"\x00\x00").status_code == 404


# ------------------------------------------------------------------ HTTP & WebSocket app


def test_pages_info_and_voiceprint():
    t15 = StreamingTranscriber()
    client = TestClient(create_app(t15, "third-intelligence/Haas-ja-v1.5", diarizer_url="http://d"))
    assert client.get("/", follow_redirects=False).status_code == 307
    assert client.get("/longform").status_code == 200
    assert client.get("/realtime").status_code == 200

    info = client.get("/api/info").json()
    assert info["model"] == "Haas-ja-v1.5"
    assert info["modes"] == ["verbatim", "intended"]
    assert info["streaming"]["default"] == [2, 8]
    assert info["focus"]["dim"] == 4
    assert info["speakers"] is True

    pcm = demo_audio.float_to_pcm16(speech(2.0))
    resp = client.post("/api/voiceprint", content=pcm)
    assert resp.status_code == 200
    body = resp.json()
    assert len(body["voiceprint"]) == 4 and body["seconds"] == pytest.approx(2.0)

    # Silent or too-short enrollment is refused with structured error code.
    assert (
        client.post("/api/voiceprint", content=demo_audio.float_to_pcm16(silence(2.0))).json()[
            "code"
        ]
        == "enrollment_silent"
    )
    assert (
        client.post("/api/voiceprint", content=demo_audio.float_to_pcm16(speech(0.2))).json()[
            "code"
        ]
        == "enrollment_length"
    )

    # Model without Focus mode refuses /api/voiceprint.
    v10 = TestClient(create_app(FakeTranscriber(), "third-intelligence/Haas-ja-v1.0"))
    assert v10.post("/api/voiceprint", content=pcm).status_code == 400


def test_longform_modes_vocab_focus_and_speakers(monkeypatch):
    t15 = StreamingTranscriber()
    client = TestClient(create_app(t15, "third-intelligence/Haas-ja-v1.5", diarizer_url="http://d"))
    raw = wav_bytes(speech(2.0))

    # Mode + custom vocabulary + Focus voiceprint
    with client.websocket_connect("/ws/longform") as ws:
        ws.send_json(
            {
                "type": "start",
                "bytes": len(raw),
                "mode": "intended",
                "vocabulary": [{"text": "Haas", "readings": ["ハース"]}],
                "speaker": [1.0, 0.0, 0.0, 0.0],
                "speakers": False,
            }
        )
        ws.send_bytes(raw)
        msgs = []
        while True:
            msg = ws.receive_json()
            msgs.append(msg)
            if msg["type"] == "done":
                break
        chunks_msg = next(m for m in msgs if m["type"] == "chunks")
        assert chunks_msg["items"][0]["text"] == "ハースです"
        assert chunks_msg["items"][0]["marks"] == [[0, 3, "Haas"]]
        assert t15.modes[-1] == "intended"
        assert t15.speakers[-1] is not None

        # Focus + speaker labels together are refused.
        ws.send_json(
            {
                "type": "start",
                "bytes": len(raw),
                "speaker": [1.0, 0.0, 0.0, 0.0],
                "speakers": True,
            }
        )
        err = ws.receive_json()
        assert err["type"] == "error" and err["code"] == "bad_request"

        # Empty file gets unreadable (not too_large).
        ws.send_json({"type": "start", "bytes": 0})
        empty_err = ws.receive_json()
        assert empty_err["type"] == "error" and empty_err["code"] == "unreadable"

        # Oversized upload is refused.
        ws.send_json({"type": "start", "bytes": 999_000_000})
        too_big = ws.receive_json()
        assert too_big["type"] == "error" and too_big["code"] == "too_large"

        # Abandoned upload resyncs cleanly when a new start arrives mid-transfer.
        ws.send_json({"type": "start", "bytes": len(raw) + 100})
        ws.send_bytes(raw[:100])
        ws.send_json({"type": "start", "bytes": len(raw)})
        ws.send_bytes(raw)
        resync_msgs = []
        while True:
            m = ws.receive_json()
            resync_msgs.append(m)
            if m["type"] == "done":
                break
        assert any(m["type"] == "chunks" for m in resync_msgs)

    # Speaker labels end-to-end with mocked diarizer
    async def fake_diarize(url, audio, progress=None):
        if progress:
            await progress(audio.size / SAMPLE_RATE)
        return _timeline((0, 0, 1.0), (1, 1.0, 2.0), seconds=2.0)

    monkeypatch.setattr(speakers, "diarize_recording", fake_diarize)
    with client.websocket_connect("/ws/longform") as ws:
        ws.send_json({"type": "start", "bytes": len(raw), "speakers": True})
        ws.send_bytes(raw)
        msgs = []
        while True:
            msg = ws.receive_json()
            msgs.append(msg)
            if msg["type"] == "done":
                break
        types_seen = [m["type"] for m in msgs]
        assert "speakers" in types_seen and "segments" in types_seen
        seg_msg = next(m for m in msgs if m["type"] == "segments")
        assert [s["speaker"] for s in seg_msg["items"][0]["segments"]] == [0, 1]
        assert "diarization" in msgs[-1]["timings"]

    # Diarizer failure sends notice and still completes transcription.
    async def broken_diarize(url, audio, progress=None):
        raise RuntimeError("down")

    monkeypatch.setattr(speakers, "diarize_recording", broken_diarize)
    with client.websocket_connect("/ws/longform") as ws:
        ws.send_json({"type": "start", "bytes": len(raw), "speakers": True})
        ws.send_bytes(raw)
        msgs = []
        while True:
            msg = ws.receive_json()
            msgs.append(msg)
            if msg["type"] == "done":
                break
        assert any(m["type"] == "notice" and m["code"] == "speakers_unavailable" for m in msgs)


def test_realtime_streaming_draft_and_focus():
    t15 = StreamingTranscriber()
    client = TestClient(create_app(t15, "third-intelligence/Haas-ja-v1.5"))

    # Streaming with custom vocabulary, intended mode, and Focus voiceprint.
    clip = np.concatenate([speech(2.0), silence(0.9)])
    with client.websocket_connect("/ws/realtime") as ws:
        ws.send_json(
            {
                "type": "start",
                "mode": "intended",
                "window": [1, 6],
                "vocabulary": [{"text": "Haas", "readings": ["ハース"]}],
                "speaker": [1.0, 0.0, 0.0, 0.0],
            }
        )
        for frame in stamped_frames(clip):
            ws.send_bytes(frame)
        ws.send_json({"type": "stop"})
        msgs = []
        while True:
            msg = ws.receive_json()
            msgs.append(msg)
            if msg["type"] == "stopped":
                break
        settled = [p for m in msgs if m["type"] == "update" for p in m["phrases"]]
        assert settled and settled[0]["text"] == "ハースです"
        assert settled[0]["marks"] == [[0, 3, "Haas"]]
        assert t15.streams[-1].mode == "intended"
        assert t15.streams[-1].speaker is not None

        # Re-read mode (window: null)
        ws.send_json({"type": "start", "window": None, "mode": "verbatim"})
        for frame in stamped_frames(speech(1.2)):
            ws.send_bytes(frame)
        ws.send_json({"type": "stop"})
        msgs2 = []
        while True:
            msg = ws.receive_json()
            msgs2.append(msg)
            if msg["type"] == "stopped":
                break
        settled2 = [p for m in msgs2 if m["type"] == "update" for p in m["phrases"]]
        assert settled2 and settled2[0]["text"]
        assert t15.modes[-1] == "verbatim"

        # Focus + speaker labels refused.
        ws.send_json({"type": "start", "speaker": [1.0, 0.0, 0.0, 0.0], "speakers": True})
        err = ws.receive_json()
        assert err["type"] == "error" and err["code"] == "bad_request"


def test_realtime_generation_reopens_stream():
    t15 = StreamingTranscriber()
    sent = []

    class DummySocket:
        async def send_json(self, msg):
            sent.append(msg)

    session = realtime.Session(DummySocket(), t15, method="stream", window=(1, 6))
    asyncio.run(session.open())
    for frame in stamped_frames(speech(1.0)):
        session.push(frame)
    asyncio.run(session.advance())
    first_stream = session.live.stream
    assert first_stream is not None
    # Simulate decoder rebuild after GPU OOM: the next update opens a fresh stream.
    t15.generation += 1
    for frame in stamped_frames(speech(0.5)):
        session.push(frame)
    asyncio.run(session.advance())
    assert session.live.stream is not first_stream


def test_longform_waveform_peaks_empty_and_nonempty():
    assert longform.waveform_peaks(np.zeros(0, dtype=np.float32)) == []
    peaks = longform.waveform_peaks(speech(1.0), bins=20)
    assert len(peaks) == 20 and max(peaks) == 255
