"""Model loading, fast-engine setup, and single-thread inference for the demos."""

from __future__ import annotations

import asyncio
import concurrent.futures
import gc
import os
import time
import traceback
from collections.abc import Callable
from pathlib import Path
from typing import Any, TypeVar

import numpy as np
import torch

import haas_asr
from haas_asr import boosting
from haas_asr.audio import SAMPLE_RATE
from haas_asr.model import resolve_device
from haas_asr.streaming import StreamSession, samples_per_frame, window

ENGINES = ("fast", "nemo")
T = TypeVar("T")

# Recommended streaming windows in encoder frames (80 ms each); the model's own default is
# always included and preselected in the UI.
WINDOW_CHOICES = ((1, 6), (1, 7), (2, 7), (2, 8), (2, 10), (2, 12))
NO_CAPABILITIES: dict[str, Any] = {"modes": [], "streaming": None, "focus": None}


def error_payload(code: str, message: str, **params) -> dict:
    """Structured error message for the pages (localized by ``code`` in the UI)."""
    return {"type": "error", "code": code, "message": message, **params}


class Refused(ValueError):
    """A client request that cannot be fulfilled (invalid option, bad audio, etc.)."""

    def __init__(self, code: str, message: str, **params):
        super().__init__(message)
        self.payload = error_payload(code, message, **params)


def model_display_name(model: str) -> str:
    """Short display label for a Hugging Face id or local ``.nemo`` path."""
    path = Path(model)
    return path.stem if path.suffix == ".nemo" else model.rsplit("/", 1)[-1]


def _cpu_count() -> int:
    if hasattr(os, "sched_getaffinity"):
        return len(os.sched_getaffinity(0)) or 1
    return os.cpu_count() or 1


def focus_capability(model) -> dict | None:
    """Focus mode metadata for a model with a speaker condition; None otherwise."""
    if not getattr(model, "has_speaker_condition", False):
        return None
    from .focus import MAX_SECONDS, MIN_SECONDS

    return {
        "dim": int(model.speaker_embedder.dim),
        "min_seconds": MIN_SECONDS,
        "max_seconds": MAX_SECONDS,
    }


def capabilities(model) -> dict:
    """Inspect ``model`` for writing modes, streaming windows, and Focus mode."""
    modes = list(model.modes) if hasattr(model, "set_mode") else []
    focus = focus_capability(model)
    default = getattr(model, "streaming_window", None)
    if default is None:
        return {**NO_CAPABILITIES, "modes": modes, "focus": focus}

    def supported(chunk: int, right: int) -> bool:
        try:
            window(model, chunk, right)
        except ValueError:
            return False
        return True

    windows = {(default.chunk, default.right)} | {w for w in WINDOW_CHOICES if supported(*w)}
    return {
        "modes": modes,
        "streaming": {
            "default": [default.chunk, default.right],
            "windows": [list(w) for w in sorted(windows, key=lambda w: (sum(w), w))],
            "frame_ms": 1000 * samples_per_frame(model) // SAMPLE_RATE,
        },
        "focus": focus,
    }


def requested_mode(value, caps: dict) -> str | None:
    """Validate a requested transcription mode against ``caps['modes']``."""
    if value is None:
        return None
    if value not in caps["modes"]:
        raise Refused("bad_request", "Unknown transcription mode.")
    return value


def requested_window(value, caps: dict) -> tuple[int, int] | None:
    """Validate a requested streaming window ``[chunk, right]``, or None for draft and commit."""
    if value is None:
        return None
    streaming = caps["streaming"]
    offered = [tuple(w) for w in streaming["windows"]] if streaming else []
    whole = isinstance(value, list) and all(type(v) is int for v in value)
    if not whole or tuple(value) not in offered:
        raise Refused("bad_request", "Unknown streaming window.")
    return tuple(value)


def _make_stream(model, chunk, right, mode, speaker, vocabulary=None, guard=True):
    options: dict[str, Any] = {"speaker": speaker} if speaker is not None else {}
    if vocabulary:
        options.update(vocabulary=vocabulary, guard=guard)
    return StreamSession(model, chunk=chunk, right=right, mode=mode, **options)


class Transcriber:
    """Loads one model on a single worker thread and runs every call there.

    Calling a model from a new thread each time adds overhead, and serializing calls on
    one thread keeps pages from competing for the GPU or leaking mode/speaker hooks across
    requests. With ``engine='fast'`` (default), installs ``haas_asr.fast.accelerate`` so
    both offline batches and buffered streaming use the fast inference engine.
    """

    def __init__(
        self,
        model: str,
        device: str = "auto",
        engine: str = "fast",
        batch_hint: int = 128,
    ):
        if engine not in ENGINES:
            raise ValueError(f"engine {engine!r}: one of {', '.join(ENGINES)}")
        device = resolve_device(device)
        if torch.device(device).type == "cuda":
            # A modest CPU thread count avoids oversubscription jitter while driving a GPU.
            torch.set_num_threads(max(1, min(4, _cpu_count() // 2)))
        self._executor = concurrent.futures.ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="haas-model"
        )
        self._frozen = False
        self.generation = 0  # bumped when the decoder is rebuilt after GPU OOM
        self.model = self._executor.submit(self._load, model, device).result()
        self.fast_transcriber = (
            self._executor.submit(self._accelerate, batch_hint).result()
            if engine == "fast"
            else None
        )
        self.capabilities = capabilities(self.model)

    @staticmethod
    def _load(model: str, device: str):
        loaded = haas_asr.load_model(model, device=device)
        boosting.enable(loaded)
        return loaded

    def _accelerate(self, batch_hint: int):
        from haas_asr import fast as fast_module

        try:
            fast = fast_module.accelerate(self.model, batch_hint=batch_hint)
        except ValueError as error:
            print(
                f"haas_asr.fast cannot run this model ({error}): using haas_asr.transcribe",
                flush=True,
            )
            return None
        print("haas_asr.fast: " + "; ".join(fast.installed), flush=True)
        return fast

    def _guarded(self, fn: Callable[..., T], *args) -> T:
        """Run ``fn(*args)`` on the model thread, recovering CUDA state on OOM."""
        try:
            return fn(*args)
        except torch.OutOfMemoryError as error:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            self.model.change_decoding_strategy(self.model.cfg.decoding, verbose=False)
            boosting.enable(self.model)
            self.generation += 1
            traceback.clear_frames(error.__traceback__)
            if self._frozen:
                gc.unfreeze()
            gc.collect()
            if self._frozen:
                gc.freeze()
            raise

    def warm_up(self) -> None:
        """Warm up the offline path, custom vocabulary, default streaming window, and
        Focus mode so the first request does not pay compilation overhead."""

        def _warm() -> None:
            rng = np.random.default_rng(0)
            clip = rng.normal(0, 0.05, 2 * SAMPLE_RATE).astype(np.float32)
            words = haas_asr.Vocabulary({"Haas": ["ハース"]})
            modes = self.capabilities["modes"]
            self._transcribe_sync([clip[:SAMPLE_RATE]], None, None, None, None)
            # Warm batch > 1 too so torch.compile(dynamic=True) does not compile on the
            # first multi-chunk upload (PyTorch specializes batch == 1 separately).
            self._transcribe_sync([clip] * 4, None, None, None, None)
            if len(modes) > 1:
                self._transcribe_sync([clip[:SAMPLE_RATE]], None, None, modes[1], None)
            self._transcribe_sync([clip[:SAMPLE_RATE]], None, words, None, None)
            default = getattr(self.model, "streaming_window", None)
            if default is not None:
                self._stream_through(clip, default.chunk, default.right)
                self._stream_through(clip, default.chunk, default.right, vocabulary=words)
            if getattr(self.model, "has_speaker_condition", False):
                vp = self._embed_sync(clip)
                self._transcribe_sync([clip[:SAMPLE_RATE]], None, None, None, vp)
                self._transcribe_sync([clip[:SAMPLE_RATE]] * 2, None, None, None, vp)
                if default is not None:
                    self._stream_through(clip, default.chunk, default.right, speaker=vp)
            if self.fast_transcriber is not None:
                gc.collect()
                gc.freeze()
                self._frozen = True

        self._executor.submit(self._guarded, _warm).result()

    def _stream_through(
        self, audio: np.ndarray, chunk: int, right: int, speaker=None, vocabulary=None
    ) -> str:
        session = _make_stream(self.model, chunk, right, None, speaker, vocabulary)
        session.push(audio)
        while session.ready():
            session.step()
        return session.flush()

    def _transcribe_sync(
        self,
        audios: list[np.ndarray],
        batch_size: int | None,
        vocabulary: haas_asr.Vocabulary | None,
        mode: str | None,
        speaker: np.ndarray | None,
    ) -> list[str]:
        kwargs: dict[str, Any] = {"vocabulary": vocabulary, "guard": True}
        if mode is not None:
            kwargs["mode"] = mode
        if speaker is not None:
            kwargs["speaker"] = speaker
        if self.fast_transcriber is not None:
            return self.fast_transcriber(audios, **kwargs)
        if batch_size is not None:
            kwargs["batch_size"] = batch_size
        return haas_asr.transcribe(self.model, audios, **kwargs)

    def _embed_sync(self, audio: np.ndarray) -> np.ndarray:
        voiceprint = haas_asr.embed_speaker(self.model, audio).float().cpu().numpy().reshape(-1)
        if not np.isfinite(voiceprint).all():
            raise ValueError("no voiceprint could be made from this audio")
        return voiceprint

    async def transcribe(
        self,
        audios: list[np.ndarray],
        batch_size: int | None = None,
        vocabulary: haas_asr.Vocabulary | None = None,
        mode: str | None = None,
        speaker: np.ndarray | None = None,
    ) -> tuple[list[str], float]:
        """Transcribe ``audios`` (16 kHz mono float32); returns ``(texts, seconds)``."""
        started = time.perf_counter()
        loop = asyncio.get_running_loop()
        texts = await loop.run_in_executor(
            self._executor,
            self._guarded,
            self._transcribe_sync,
            list(audios),
            batch_size,
            vocabulary,
            mode,
            speaker,
        )
        return texts, time.perf_counter() - started

    async def run(self, fn: Callable[[], T]) -> tuple[T, float]:
        """Run ``fn()`` on the model thread (e.g. a streaming step); returns (result, seconds)."""
        started = time.perf_counter()
        loop = asyncio.get_running_loop()
        result = await loop.run_in_executor(self._executor, self._guarded, fn)
        return result, time.perf_counter() - started

    def live_session(self, **options) -> haas_asr.LiveSession:
        """A ``haas_asr.LiveSession`` on the model (with the fast engine when it is
        installed). Call it on the model thread (``run``)."""
        return haas_asr.LiveSession(self.model, **options)

    async def voiceprint(self, audio: np.ndarray) -> np.ndarray:
        """Compute a Focus-mode voiceprint on the model thread."""
        loop = asyncio.get_running_loop()
        try:
            return await loop.run_in_executor(
                self._executor, self._guarded, self._embed_sync, audio
            )
        except ValueError:
            raise Refused(
                "enrollment_failed", "No voiceprint could be made from this audio."
            ) from None
