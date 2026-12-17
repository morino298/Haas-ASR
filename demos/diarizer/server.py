"""Speaker diarization server for the demos: NVIDIA's Nemotron-3-Diarization.

Nemotron-3-Diarization requires a newer NeMo than ``haas-asr`` pins, so it runs in its own
environment (``demos/diarizer/pyproject.toml``) behind a small localhost HTTP API:

    uv run --project demos/diarizer python -m demos.diarizer.server --port 7861

Then pass ``--diarizer-url http://127.0.0.1:7861`` to ``python -m demos.app``.

Endpoints:
    POST   /v1/{kind}/sessions              -> {"id"}
    POST   /v1/{kind}/sessions/{id}/audio   body: 16 kHz mono PCM16 LE -> labels
    POST   /v1/{kind}/sessions/{id}/finish  label remaining audio and close -> labels
    DELETE /v1/{kind}/sessions/{id}
    GET    /ready                           -> {"ready": true}

``kind`` is ``diarize`` (low-latency live streaming) or ``diarize_offline`` (longer chunks
for whole recordings).
"""

from __future__ import annotations

import argparse
import asyncio
import concurrent.futures
import time
import uuid
from collections.abc import Callable

import numpy as np
import uvicorn
from fastapi import FastAPI, HTTPException, Request

MODEL = "nvidia/Nemotron-3-Diarization"
# This server's environment has no haas-asr (see the module docstring), so the sample rate
# and pcm16_to_float below are copies of those in haas_asr.audio and demos/audio.py.
SAMPLE_RATE = 16_000
FEATURE_HOP = 160  # samples per 10 ms mel frame
FEATURE_MARGIN = 8  # extra mel frames around each step's window
LOW_LATENCY = {
    "chunk_len": 9,
    "chunk_right_context": 4,
    "fifo_len": 264,
    "spkcache_update_period": 222,
    "spkcache_len": 264,
}
IDLE_SECONDS = 300.0


def load_diarizer(name: str, device: str, low_latency: bool):
    from nemo.collections.asr.models import SortformerEncLabelModel

    model = SortformerEncLabelModel.from_pretrained(name, map_location=device)
    modules = model.sortformer_modules
    if low_latency:
        for key, value in LOW_LATENCY.items():
            setattr(modules, key, value)
    else:
        model.streaming_mode = True
    modules._check_streaming_parameters()
    return model.eval()


def output_frame_seconds(model) -> float:
    """Measure one output frame's duration on a synthetic full chunk (10 ms for Nemotron-3)."""
    probe = StreamingDiarizer(model, frame_seconds=0.0)
    samples = (probe.chunk + probe.right + FEATURE_MARGIN + 4) * FEATURE_HOP
    probe.push(np.random.default_rng(0).normal(0, 0.01, samples).astype(np.float32))
    probe.step()
    return probe.chunk * FEATURE_HOP / SAMPLE_RATE / probe.total.shape[1]


class StreamingDiarizer:
    """One recording's streaming diarization state and speaker probabilities."""

    def __init__(self, model, frame_seconds: float) -> None:
        import torch

        self._torch = torch
        self.model = model
        modules = model.sortformer_modules
        self.sub = modules.subsampling_factor
        self.chunk = modules.chunk_len * self.sub
        self.left = modules.chunk_left_context * self.sub
        self.right = modules.chunk_right_context * self.sub
        self.audio = np.zeros(0, dtype=np.float32)
        self.dropped = 0
        self.next_feature = 0
        self.speakers = modules.n_spk
        self.labelled = 0
        self.frame_seconds = frame_seconds
        self.state = modules.init_streaming_state(
            batch_size=1, async_streaming=model.async_streaming, device=model.device
        )
        self.total = torch.zeros((1, 0, modules.n_spk), device=model.device)

    def push(self, audio: np.ndarray) -> None:
        self.audio = np.concatenate([self.audio, audio])

    @property
    def received(self) -> int:
        return self.dropped + self.audio.size

    def _complete_features(self) -> int:
        return max(0, self.received // FEATURE_HOP - 2)

    def ready(self) -> bool:
        return self._complete_features() >= self.next_feature + self.chunk + self.right

    def step(self, final: bool = False) -> bool:
        torch = self._torch
        available = self.received // FEATURE_HOP if final else self._complete_features()
        start = self.next_feature
        if start >= available:
            return False
        end = min(start + self.chunk, available)
        left = min(self.left, start)
        right = min(self.right, available - end)
        first = max(0, start - left - FEATURE_MARGIN)
        lo = first * FEATURE_HOP - self.dropped
        hi = min(self.audio.size, (end + right + FEATURE_MARGIN) * FEATURE_HOP - self.dropped)
        with torch.inference_mode():
            window = np.ascontiguousarray(self.audio[lo:hi])
            signal = torch.from_numpy(window).to(self.model.device).unsqueeze(0)
            length = torch.tensor([window.size], device=self.model.device)
            features, _ = self.model.preprocessor(input_signal=signal, length=length)
            chunk = features[:, :, start - left - first : end + right - first]
            self.state, self.total = self.model.forward_streaming_step(
                processed_signal=chunk.transpose(1, 2),
                processed_signal_length=torch.tensor([chunk.shape[2]], device=self.model.device),
                streaming_state=self.state,
                total_preds=self.total,
                left_offset=left,
                right_offset=right,
            )
        self.next_feature = end
        keep = max(0, end - self.left - FEATURE_MARGIN) * FEATURE_HOP - self.dropped
        if keep > 0:
            self.audio = self.audio[keep:]
            self.dropped += keep
        return True

    def labels(self, final: bool) -> dict:
        if final:
            while self.step(final=True):
                pass
        else:
            while self.ready():
                self.step()
        start, self.labelled = self.labelled, self.total.shape[1]
        probs = self.total[0, start:].float().cpu().numpy()
        return {
            "probs": np.round(probs, 3).tolist(),
            "frame_ms": self.frame_seconds * 1000,
            "speakers": self.speakers,
        }


def pcm16_to_float(data: bytes) -> np.ndarray:
    return np.frombuffer(data[: len(data) // 2 * 2], dtype="<i2").astype(np.float32) / 32768.0


def create_app(kinds: dict[str, Callable[[], StreamingDiarizer]]) -> FastAPI:
    app = FastAPI(title="Haas demo diarizer")
    executor = concurrent.futures.ThreadPoolExecutor(max_workers=1, thread_name_prefix="diarizer")
    sessions: dict[str, tuple[str, StreamingDiarizer, list[float]]] = {}

    def get_session(kind: str, session_id: str) -> StreamingDiarizer:
        if session_id not in sessions or sessions[session_id][0] != kind:
            raise HTTPException(404, "no such session")
        _, state, touched = sessions[session_id]
        touched[0] = time.monotonic()
        return state

    async def run(state: StreamingDiarizer, final: bool) -> dict:
        return await asyncio.get_running_loop().run_in_executor(executor, state.labels, final)

    @app.get("/ready")
    async def ready() -> dict:
        return {"ready": True}

    @app.post("/v1/{kind}/sessions")
    async def open_session(kind: str) -> dict:
        if kind not in kinds:
            raise HTTPException(404, "unknown session kind")
        now = time.monotonic()
        for stale in [k for k, (_, _, t) in sessions.items() if now - t[0] > IDLE_SECONDS]:
            del sessions[stale]
        state = await asyncio.get_running_loop().run_in_executor(executor, kinds[kind])
        session_id = uuid.uuid4().hex
        sessions[session_id] = (kind, state, [now])
        return {"id": session_id}

    @app.post("/v1/{kind}/sessions/{session_id}/audio")
    async def audio(kind: str, session_id: str, request: Request) -> dict:
        state = get_session(kind, session_id)
        body = await request.body()
        state.push(pcm16_to_float(body))
        return await run(state, False)

    @app.post("/v1/{kind}/sessions/{session_id}/finish")
    async def finish(kind: str, session_id: str) -> dict:
        state = get_session(kind, session_id)
        result = await run(state, True)
        sessions.pop(session_id, None)
        return result

    @app.delete("/v1/{kind}/sessions/{session_id}")
    async def close(kind: str, session_id: str) -> dict:
        sessions.pop(session_id, None)
        return {"closed": True}

    return app


def main() -> None:
    parser = argparse.ArgumentParser(description="Speaker diarization server for the Haas demos")
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--device", default="auto", help="auto (cuda -> cpu), cuda, or cpu")
    parser.add_argument("--port", type=int, default=7861)
    args = parser.parse_args()

    import torch

    device = (
        ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    )
    print(f"Loading {args.model} on {device}...", flush=True)
    live = load_diarizer(args.model, device, low_latency=True)
    offline = load_diarizer(args.model, device, low_latency=False)
    frame_seconds = output_frame_seconds(live)
    print(f"Diarizer ready on http://127.0.0.1:{args.port}", flush=True)
    app = create_app(
        {
            "diarize": lambda: StreamingDiarizer(live, frame_seconds),
            "diarize_offline": lambda: StreamingDiarizer(offline, frame_seconds),
        }
    )
    uvicorn.run(app, host="127.0.0.1", port=args.port, http="h11")


if __name__ == "__main__":
    main()
