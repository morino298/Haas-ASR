"""Focus mode: transcribe one registered speaker in noisy or overlapping audio.

A page enrolls a speaker with a short clip of that voice alone (microphone or local file),
sends 16 kHz PCM16 to ``POST /api/voiceprint`` to compute the unit-length voiceprint via
``haas_asr.embed_speaker``, and attaches that voiceprint to subsequent long-form or
real-time recordings. Neither the enrollment audio nor the voiceprint is kept on the server.
"""

from __future__ import annotations

import numpy as np

from haas_asr.audio import SAMPLE_RATE

from .audio import pcm16_to_float
from .inference import Refused

MIN_SECONDS = 1.0
MAX_SECONDS = 20.0
MAX_BYTES = int(MAX_SECONDS * SAMPLE_RATE * 2)  # 16-bit mono PCM at 16 kHz


def length_refused() -> Refused:
    return Refused(
        "enrollment_length",
        f"Enrollments of {MIN_SECONDS:g} to {MAX_SECONDS:g} s are accepted.",
        min_seconds=MIN_SECONDS,
        max_seconds=MAX_SECONDS,
    )


def enrollment_audio(audio: np.ndarray) -> np.ndarray:
    """Validate 16 kHz mono float32 enrollment audio (duration and non-silence)."""
    if not MIN_SECONDS <= audio.size / SAMPLE_RATE <= MAX_SECONDS:
        raise length_refused()
    if not np.any(np.abs(audio) > 0.01):
        raise Refused("enrollment_silent", "The enrollment has no voice in it.")
    return audio


def enrollment_from_pcm(body: bytes) -> np.ndarray:
    """Validate 16-bit PCM16 at 16 kHz from ``POST /api/voiceprint``."""
    return enrollment_audio(pcm16_to_float(body))


def requested_voiceprint(value, capabilities: dict) -> np.ndarray | None:
    """Validate a start request's voiceprint: None, or a finite unit vector of ``dim``."""
    if value is None:
        return None
    focus = capabilities.get("focus")
    if not focus:
        raise Refused("bad_request", "This model has no focus mode.")
    if not isinstance(value, list) or len(value) != focus["dim"]:
        raise Refused("bad_request", "Bad voiceprint.")
    if not all(type(v) in (int, float) and -2.0 <= v <= 2.0 for v in value):
        raise Refused("bad_request", "Bad voiceprint.")
    voiceprint = np.asarray(value, dtype=np.float32)
    norm = float(np.linalg.norm(voiceprint))
    if not 0.5 < norm < 2.0:
        raise Refused("bad_request", "Bad voiceprint.")
    return voiceprint / np.float32(norm)
