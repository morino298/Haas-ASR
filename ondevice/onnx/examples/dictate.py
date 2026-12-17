"""Live dictation web UI example backed by ONNX Runtime (``ondevice.onnx``).

    uv run --group ondevice python -m ondevice.onnx.examples.dictate \\
        outputs/onnx/Haas-ja-v1.5-int8

Runs locally in any browser (macOS, Linux, Windows) using only Python's stdlib HTTP server
and ``ondevice.onnx`` (no PyTorch or NeMo needed).
"""

from __future__ import annotations

import argparse
import contextlib
import time
import uuid
from pathlib import Path
from typing import Any

import numpy as np

from ondevice._dictate_ui import add_server_arguments, result, serve_dictation_ui
from ondevice.common.live import SAMPLE_RATE, LiveSession
from ondevice.onnx.boosting import Vocabulary
from ondevice.onnx.run import OnnxTranscriber


class _Live:
    """One recording's live session, with the audio it has taken and its compute time."""

    def __init__(self, session: LiveSession):
        self.session = session
        self.samples = 0
        self.compute = 0.0

    def run(self, audio: np.ndarray, *, final: bool = False) -> None:
        t0 = time.perf_counter()
        if audio.size:
            self.session.push(audio)
            self.samples += audio.size
        try:
            if final:
                self.session.flush()
            else:
                # The audio is taken: an error here keeps the failed phrase for the next
                # step, and flush raises it if it persists.
                with contextlib.suppress(Exception):
                    while self.session.step():
                        pass
        finally:
            self.compute += time.perf_counter() - t0


class OnnxDictationBackend:
    def __init__(self, asr: OnnxTranscriber, *, chunk: int | None = None, right: int | None = None):
        self.asr = asr
        self.chunk = chunk
        self.right = right
        self.voiceprint: np.ndarray | None = None
        self._streams: dict[str, _Live] = {}

    def info(self) -> dict[str, Any]:
        cfg = self.asr.config
        return {
            "title": f"Haas ONNX ({cfg.get('precision', 'onnx')})",
            "modes": self.asr.modes,
            "supports_streaming": self.asr.supports_streaming,
            "supports_vocabulary": (self.asr.directory / "tokenizer.json").exists(),
            "can_enroll": cfg.get("enrollment_seconds") is not None
            and (self.asr.directory / "speaker.onnx").exists(),
            "has_speaker": self.voiceprint is not None,
            "sample_rate": int(cfg["sample_rate"]),
        }

    def _vocab(self, words: list[str]) -> Vocabulary | None:
        return Vocabulary.parse(words) if words else None

    def transcribe(
        self, audio: np.ndarray, *, mode: str | None, follow: bool, words: list[str]
    ) -> dict[str, Any]:
        sr = int(self.asr.config["sample_rate"])
        t0 = time.perf_counter()
        text = self.asr.transcribe(
            audio,
            mode=mode,
            speaker=self.voiceprint if follow else None,
            vocabulary=self._vocab(words),
        )
        return result(text, audio.size / sr, time.perf_counter() - t0)

    def enroll(self, audio: np.ndarray) -> dict[str, Any]:
        t0 = time.perf_counter()
        self.voiceprint = self.asr.voiceprint(audio)
        return {"ok": True, "dim": int(self.voiceprint.size), "elapsed": time.perf_counter() - t0}

    def stream_start(self, *, mode: str | None, follow: bool, words: list[str], method: str) -> str:
        # Drop any stale sessions (e.g. from a browser reload) so memory stays bounded.
        self._streams.clear()
        options = {
            "mode": mode,
            "speaker": self.voiceprint if follow else None,
            "vocabulary": self._vocab(words),
        }

        def open_stream():
            return self.asr.make_stream_session(chunk=self.chunk, right=self.right, **options)

        def read(audio):
            return self.asr.transcribe(audio, **options)

        # Check the options now (a bad window, mode or voiceprint), not at the first phrase.
        if method == "stream":
            open_stream()
        else:
            read(np.zeros(SAMPLE_RATE // 10, dtype=np.float32))
        session = LiveSession(
            read, method=method, open_stream=open_stream if method == "stream" else None
        )
        sid = uuid.uuid4().hex
        self._streams[sid] = _Live(session)
        return sid

    def stream_push(self, session_id: str, audio: np.ndarray) -> dict[str, Any]:
        live = self._streams[session_id]
        live.run(audio)
        return {"text": live.session.text, "draft": live.session.draft}

    def stream_finish(self, session_id: str, tail: np.ndarray) -> dict[str, Any]:
        live = self._streams.pop(session_id)
        live.run(tail, final=True)
        sr = int(self.asr.config["sample_rate"])
        return result(live.session.text, live.samples / sr, live.compute)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("model_dir", type=Path, help="converted ONNX model directory")
    parser.add_argument("--provider", default="auto", help="ORT Execution Provider")
    parser.add_argument("-t", "--threads", type=int, help="CPU threads")
    parser.add_argument("--chunk", type=int, help="streaming chunk in encoder frames")
    parser.add_argument("--right", type=int, help="streaming right context in encoder frames")
    add_server_arguments(parser)
    args = parser.parse_args()

    asr = OnnxTranscriber(args.model_dir, provider=args.provider, threads=args.threads)
    serve_dictation_ui(
        OnnxDictationBackend(asr, chunk=args.chunk, right=args.right),
        host=args.host,
        port=args.port,
        open_browser=not args.no_browser,
    )


if __name__ == "__main__":
    main()
