"""Audio framing and decoding for the demos.

Uploaded recordings go through ``ffmpeg`` when it is available (reading WAV, FLAC, MP3,
OGG/Opus, M4A/AAC, MP4/MOV video, WebM, WMA and more straight to 16 kHz mono float32);
without ffmpeg, ``haas_asr.load_audio`` (libsndfile) reads WAV, FLAC, MP3 and OGG.
"""

from __future__ import annotations

import ctypes
import ctypes.util
import io
import os
import shutil
import struct
import subprocess
import tempfile

import numpy as np
import soundfile as sf

import haas_asr
from haas_asr.audio import SAMPLE_RATE

FFMPEG = os.environ.get("FFMPEG") or shutil.which("ffmpeg")


def pcm16_to_float(data: bytes) -> np.ndarray:
    """16-bit little-endian PCM (a trailing odd byte is dropped) -> float32 in [-1, 1)."""
    return np.frombuffer(data[: len(data) // 2 * 2], dtype="<i2").astype(np.float32) / 32768.0


def float_to_pcm16(audio: np.ndarray) -> bytes:
    """float32 in [-1, 1] -> 16-bit little-endian PCM (clipped)."""
    return (np.clip(audio, -1.0, 1.0) * 32767.0).astype("<i2").tobytes()


def read_stamped_frame(message: bytes) -> tuple[float, bytes] | None:
    """A page's audio frame: an 8-byte page timestamp (float64 LE), then PCM16.

    Returns None for a frame without audio. The server echoes the newest stamp so the page
    can measure end-to-end delay on its own clock.
    """
    stamp, payload = message[:8], message[8:]
    payload = payload[: len(payload) // 2 * 2]
    if len(stamp) < 8 or not payload:
        return None
    return struct.unpack("<d", stamp)[0], payload


def _memory_file(name: str) -> int | None:
    """Create a seekable in-memory file (Linux memfd), or None where unavailable."""
    try:
        if hasattr(os, "memfd_create"):
            return os.memfd_create(name)
        libc_name = ctypes.util.find_library("c")
        if libc_name is None:
            return None
        libc = ctypes.CDLL(libc_name, use_errno=True)
        fd = libc.memfd_create(name.encode(), 0) if hasattr(libc, "memfd_create") else -1
    except OSError:
        return None
    return fd if fd >= 0 else None


def _decode_with_ffmpeg(raw: bytes) -> np.ndarray:
    if FFMPEG is None:
        raise ValueError(
            "This file could not be read as audio. Install ffmpeg for M4A/MP4/WebM; "
            "WAV, FLAC, MP3, and OGG are supported without it."
        )
    fd = _memory_file("haas-upload")
    tmp_path: str | None = None
    if fd is not None:
        name = f"/dev/fd/{fd}"
    else:
        # On platforms without memfd (macOS/Windows), a short-lived temp file lets ffmpeg
        # seek MP4/M4A/MOV containers whose index sits at the end of the file.
        with tempfile.NamedTemporaryFile(prefix="haas-upload-", delete=False) as tmp:
            tmp.write(raw)
            tmp_path = tmp.name
        name = tmp_path
    try:
        if fd is not None:
            view = memoryview(raw)
            while view:
                view = view[os.write(fd, view) :]
        result = subprocess.run(
            [
                FFMPEG,
                "-nostdin",
                "-v",
                "error",
                "-i",
                name,
                "-vn",
                "-ac",
                "1",
                "-ar",
                str(SAMPLE_RATE),
                "-f",
                "f32le",
                "pipe:1",
            ],
            capture_output=True,
            timeout=600.0,
            pass_fds=(fd,) if fd is not None else (),
        )
    except subprocess.TimeoutExpired as error:
        raise ValueError("Audio decoding timed out.") from error
    finally:
        if fd is not None:
            os.close(fd)
        if tmp_path is not None:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
    if result.returncode != 0 or len(result.stdout) < 4:
        raise ValueError("This file could not be read as audio. Try WAV, MP3, M4A, or FLAC.")
    return np.frombuffer(result.stdout, dtype=np.float32)


def decode_audio(raw: bytes) -> np.ndarray:
    """Decode uploaded audio bytes to 16 kHz mono float32; raises ValueError if unreadable."""
    readable_by_sf = False
    try:
        sf.info(io.BytesIO(raw))
        readable_by_sf = True
    except Exception:
        readable_by_sf = False
    if FFMPEG is not None or not readable_by_sf:
        return _decode_with_ffmpeg(raw)
    try:
        return haas_asr.load_audio(io.BytesIO(raw))
    except Exception as error:
        raise ValueError(
            "This file could not be read as audio. Try WAV, MP3, M4A, or FLAC."
        ) from error
