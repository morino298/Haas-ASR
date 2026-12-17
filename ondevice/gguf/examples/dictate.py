"""Live dictation web UI example backed by the ``haas-gguf`` C++ binary.

    uv run --group ondevice python -m ondevice.gguf.examples.dictate \\
        --bin build/haas-gguf --model outputs/haas-ja-v1.5-q8_0.gguf

Runs locally in any browser (macOS, Linux, Windows) using only Python's stdlib HTTP server
and the compiled ``haas-gguf`` binary.
"""

from __future__ import annotations

import argparse
import atexit
import struct
import subprocess
import sys
import tempfile
import time
import uuid
import wave
from pathlib import Path
from typing import Any

import numpy as np

from ondevice._dictate_ui import add_server_arguments, result, serve_dictation_ui


def _write_wav(path: Path, audio: np.ndarray, sample_rate: int = 16_000) -> None:
    pcm = np.clip(audio, -1.0, 1.0)
    pcm16 = (pcm * 32767.0).astype("<i2")
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm16.tobytes())


def _read_gguf_capabilities(model_path: Path) -> dict[str, Any]:
    """What the UI offers for this model file, read from its metadata."""
    info: dict[str, Any] = {
        "name": model_path.stem,
        "modes": [],
        "supports_streaming": False,
        "supports_vocabulary": False,
        "sample_rate": 16_000,
    }
    try:
        import gguf
    except ImportError:
        print(
            "warning: the gguf package is not installed, so the model's modes, streaming and "
            "custom vocabulary are not offered (install it with `uv sync --group ondevice`)",
            file=sys.stderr,
        )
        return info
    fields = gguf.GGUFReader(str(model_path)).fields
    if "haas.sample_rate" in fields:
        info["sample_rate"] = int(fields["haas.sample_rate"].contents())
    if "haas.modes.default" in fields:
        default_mode = str(fields["haas.modes.default"].contents())
        tags = (
            [str(t) for t in fields["haas.modes.tags"].contents()]
            if "haas.modes.tags" in fields
            else []
        )
        info["modes"] = [default_mode, *tags]
    info["supports_streaming"] = "haas.unified.chunk" in fields
    info["supports_vocabulary"] = "haas.tokenizer.model_type" in fields
    return info


# haas-gguf --live-stdin takes frames of at most this much audio.
MAX_FRAME_SECONDS = 60


class _Stream:
    """One ``haas-gguf --live-stdin`` process. Its stderr goes to a temporary file, which
    the process can always write to (a pipe nobody reads would fill up and block it)."""

    def __init__(self, cmd: list[str]):
        self.stderr = tempfile.TemporaryFile()
        self.proc = subprocess.Popen(
            cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.stderr
        )
        self.samples = 0
        self.compute = 0.0
        self.text = ""  # committed
        self.draft = ""

    def error_text(self) -> str:
        self.stderr.seek(0)
        return self.stderr.read().decode("utf-8", errors="replace").strip()

    def read_line(self) -> str:
        assert self.proc.stdout is not None
        raw = self.proc.stdout.readline()
        if not raw:
            raise RuntimeError(self.error_text() or "haas-gguf live process exited unexpectedly")
        return raw.decode("utf-8", errors="replace").rstrip("\r\n")

    def send(self, audio: np.ndarray, sample_rate: int) -> None:
        """Feed `audio` as frames (a uint32 sample count, then the float32 samples), each
        within the frame limit, reading the line that answers each frame: the committed
        text, a tab, and the draft."""
        assert self.proc.stdin is not None
        pcm = np.ascontiguousarray(audio, dtype="<f4")
        step = MAX_FRAME_SECONDS * sample_rate
        for start in range(0, pcm.size, step):
            frame = pcm[start : start + step]
            self.proc.stdin.write(struct.pack("<I", frame.size))
            self.proc.stdin.write(frame.tobytes())
            self.proc.stdin.flush()
            self.text, _, self.draft = self.read_line().partition("\t")
            self.samples += frame.size

    def close(self) -> None:
        proc = self.proc
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=2)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=2)
        for pipe in (proc.stdin, proc.stdout, self.stderr):
            if pipe is not None and not pipe.closed:
                try:
                    pipe.close()
                except OSError:  # unsent input for a process that has gone
                    pass


class GgufDictationBackend:
    def __init__(
        self,
        binary: Path,
        model: Path,
        *,
        backend: str = "auto",
        threads: int | None = None,
        speaker: Path | None = None,
        chunk: int | None = None,
        right: int | None = None,
    ):
        self.binary = binary
        self.model = model
        self.backend = backend
        self.threads = threads
        self.speaker = speaker
        self.chunk = chunk
        self.right = right
        self.meta = _read_gguf_capabilities(model)
        self._streams: dict[str, _Stream] = {}
        atexit.register(self._cleanup_streams)

    def _cleanup_streams(self) -> None:
        for stream in list(self._streams.values()):
            stream.close()
        self._streams.clear()

    def info(self) -> dict[str, Any]:
        return {
            "title": f"Haas GGUF ({self.meta['name']})",
            "modes": self.meta["modes"],
            "supports_streaming": self.meta["supports_streaming"],
            "supports_vocabulary": self.meta["supports_vocabulary"],
            "can_enroll": False,
            "has_speaker": self.speaker is not None,
            "sample_rate": self.meta["sample_rate"],
        }

    def _command(self, *, mode: str | None, follow: bool, words: list[str]) -> list[str]:
        """The haas-gguf command line for one request, without its input."""
        cmd = [str(self.binary), "-m", str(self.model), "--backend", self.backend]
        if self.threads:
            cmd += ["--threads", str(self.threads)]
        if mode:
            cmd += ["--mode", mode]
        if follow and self.speaker is not None:
            cmd += ["--speaker", str(self.speaker)]
        for w in words:
            cmd += ["--word", w]
        return cmd

    def transcribe(
        self, audio: np.ndarray, *, mode: str | None, follow: bool, words: list[str]
    ) -> dict[str, Any]:
        sr = self.meta["sample_rate"]
        if audio.size < 320:
            return result("", audio.size / sr, 0.0)
        with tempfile.TemporaryDirectory() as tmp:
            wav = Path(tmp) / "clip.wav"
            _write_wav(wav, audio, sr)
            cmd = [*self._command(mode=mode, follow=follow, words=words), "-f", str(wav)]
            t0 = time.perf_counter()
            proc = subprocess.run(
                cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", check=False
            )
            elapsed = time.perf_counter() - t0
        if proc.returncode != 0:
            raise RuntimeError(proc.stderr.strip() or f"haas-gguf exited with {proc.returncode}")
        return result(proc.stdout.strip(), audio.size / sr, elapsed)

    def enroll(self, audio: np.ndarray) -> dict[str, Any]:
        raise RuntimeError("haas-gguf takes a precomputed --speaker voiceprint.f32 file")

    def stream_start(self, *, mode: str | None, follow: bool, words: list[str], method: str) -> str:
        self._cleanup_streams()  # drop any orphaned process if the browser reloaded mid-stream
        cmd = [*self._command(mode=mode, follow=follow, words=words), "--live-stdin"]
        cmd += ["--method", method]
        if method == "stream" and self.chunk is not None:
            cmd += ["--chunk", str(self.chunk)]
        if method == "stream" and self.right is not None:
            cmd += ["--right", str(self.right)]
        stream = _Stream(cmd)
        assert stream.proc.stdout is not None
        ready = stream.proc.stdout.readline().decode("utf-8", errors="replace").strip()
        if ready != "READY":
            try:
                stream.proc.wait(timeout=10)  # it has printed its error and is exiting
            except subprocess.TimeoutExpired:
                pass
            error = stream.error_text()
            stream.close()
            raise RuntimeError(error or f"haas-gguf --live-stdin failed to start ({ready!r})")
        sid = uuid.uuid4().hex
        self._streams[sid] = stream
        return sid

    def stream_push(self, session_id: str, audio: np.ndarray) -> dict[str, Any]:
        stream = self._streams[session_id]
        if audio.size:
            t0 = time.perf_counter()
            try:
                stream.send(audio, self.meta["sample_rate"])
            except Exception:
                self._streams.pop(session_id, None)
                stream.close()
                raise
            stream.compute += time.perf_counter() - t0
        return {"text": stream.text, "draft": stream.draft}

    def stream_finish(self, session_id: str, tail: np.ndarray) -> dict[str, Any]:
        stream = self._streams.pop(session_id)
        proc = stream.proc
        assert proc.stdin is not None
        t0 = time.perf_counter()
        try:
            stream.send(tail, self.meta["sample_rate"])
            proc.stdin.write(struct.pack("<I", 0))  # an empty frame ends the stream
            proc.stdin.flush()
            proc.stdin.close()
            final_text = stream.read_line()
            stream.compute += time.perf_counter() - t0
            if proc.wait(timeout=10) != 0:
                raise RuntimeError(
                    stream.error_text() or f"haas-gguf exited with {proc.returncode}"
                )
        finally:
            stream.close()
        return result(final_text, stream.samples / self.meta["sample_rate"], stream.compute)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--bin", type=Path, required=True, help="path to built haas-gguf binary")
    parser.add_argument("--model", type=Path, required=True, help="path to .gguf model file")
    parser.add_argument("--backend", default="auto", help="auto, cpu, metal, vulkan, or cuda")
    parser.add_argument("-t", "--threads", type=int, help="CPU threads")
    parser.add_argument(
        "--speaker", type=Path, help="optional precomputed unit-length voiceprint.f32"
    )
    parser.add_argument("--chunk", type=int, help="streaming chunk in encoder frames")
    parser.add_argument("--right", type=int, help="streaming right context in encoder frames")
    add_server_arguments(parser, port=8766)
    args = parser.parse_args()

    serve_dictation_ui(
        GgufDictationBackend(
            args.bin,
            args.model,
            backend=args.backend,
            threads=args.threads,
            speaker=args.speaker,
            chunk=args.chunk,
            right=args.right,
        ),
        host=args.host,
        port=args.port,
        open_browser=not args.no_browser,
    )


if __name__ == "__main__":
    main()
