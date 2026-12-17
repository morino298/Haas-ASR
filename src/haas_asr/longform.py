"""Long-form transcription: cut audio at quiet points, transcribe the chunks in batches.

Chunks default to 30 s because no training utterance was longer. A fixed cut
tends to land mid-word and damage the text on both sides, so each cut is
moved to the quietest short window near its target position.
"""

from __future__ import annotations

import numpy as np

from haas_asr.audio import SAMPLE_RATE
from haas_asr.speaker import one_voiceprint
from haas_asr.transcription import transcribe
from haas_asr.vocabulary import Vocabulary

CHUNK_SECONDS = 30.0
SEARCH_SECONDS = 2.0
WINDOW_SECONDS = 0.1


def split_at_quiet_points(
    audio: np.ndarray,
    *,
    sample_rate: int = SAMPLE_RATE,
    chunk_seconds: float = CHUNK_SECONDS,
    search_seconds: float = SEARCH_SECONDS,
    window_seconds: float = WINDOW_SECONDS,
) -> list[tuple[int, int]]:
    """Return ``(start, end)`` sample ranges that cover `audio` without gaps.

    Each cut is placed at the centre of the lowest-energy window within
    ``search_seconds`` of its target, and never earlier than half a chunk
    after the previous cut, so no chunk is longer than
    ``chunk_seconds + search_seconds``.
    """
    step = int(chunk_seconds * sample_rate)
    search = int(search_seconds * sample_rate)
    window = int(window_seconds * sample_rate)

    bounds = []
    start = 0
    while audio.size - start > step:
        target = start + step
        low = max(start + step // 2, target - search)
        high = min(audio.size - window, target + search)
        cut = target
        if high > low:
            cut = low + _quietest_window(audio[low : high + window], window) + window // 2
        bounds.append((start, cut))
        start = cut
    if start < audio.size:
        bounds.append((start, audio.size))
    return bounds


def _quietest_window(audio: np.ndarray, window: int) -> int:
    """Offset of the `window`-sample span with the least energy."""
    # A shortcut for 16 kHz audio: for windows that are a multiple of 160 samples (10 ms
    # at 16 kHz, 1 mel frame), sum the energy per 160-sample frame in float32 and search
    # over whole frames. Other windows are searched sample by sample.
    hop = 160
    if window >= hop and window % hop == 0 and audio.size >= window:
        n_frames = audio.size // hop
        w_frames = window // hop
        if n_frames > w_frames:
            frames = np.ascontiguousarray(audio[: n_frames * hop], dtype=np.float32).reshape(
                n_frames, hop
            )
            frame_e = np.einsum("ij,ij->i", frames, frames)
            energy = np.empty(n_frames + 1, dtype=np.float64)
            energy[0] = 0.0
            np.cumsum(frame_e, dtype=np.float64, out=energy[1:])
            return int(np.argmin(energy[w_frames:] - energy[:-w_frames])) * hop
    energy = np.cumsum(np.concatenate([[0.0], audio.astype(np.float64) ** 2]))
    return int(np.argmin(energy[window:] - energy[:-window]))


def transcribe_longform(
    model,
    audio: np.ndarray,
    *,
    batch_size: int | None = None,
    separator: str = "",
    vocabulary: Vocabulary | None = None,
    guard: bool = True,
    mode: str | None = None,
    speaker=None,
    **split_kwargs,
) -> str:
    """Transcribe audio of any length and join the chunk texts.

    `model` may be a loaded ASR model or a ``haas_asr.fast.FastTranscriber``; a model
    accelerated with ``haas_asr.fast.accelerate(model)`` automatically uses its fast
    engine here while that transcriber stays alive.

    `audio` is mono float32 at the model's sample rate (see
    ``haas_asr.audio.load_audio``); `split_kwargs` go to
    ``split_at_quiet_points``. Japanese text has no word spaces, hence the
    empty default `separator`. `batch_size` defaults to ``64`` for plain models and to
    the fast decoder's batch width (typically ``512``) for ``FastTranscriber``.
    `vocabulary`, `guard` and `mode` are as in ``haas_asr.transcribe``; `speaker` is a
    single voiceprint ``[dim]`` (or None) for the whole recording.

    Changing `batch_size` can flip a few near-tie tokens (different GPU
    kernels for different shapes), so fix it when comparing runs.
    """
    if hasattr(model, "transcribe_longform") and not hasattr(model, "encoder"):
        return model.transcribe_longform(
            audio,
            batch_size=batch_size,
            separator=separator,
            vocabulary=vocabulary,
            guard=guard,
            mode=mode,
            speaker=speaker,
            **split_kwargs,
        )
    from haas_asr.fast import transcriber_for

    fast = transcriber_for(model)
    if fast is not None:
        return fast.transcribe_longform(
            audio,
            batch_size=batch_size,
            separator=separator,
            vocabulary=vocabulary,
            guard=guard,
            mode=mode,
            speaker=speaker,
            **split_kwargs,
        )
    one_voiceprint(speaker)
    chunks = [audio[start:end] for start, end in split_at_quiet_points(audio, **split_kwargs)]
    texts = transcribe(
        model,
        chunks,
        batch_size=64 if batch_size is None else batch_size,
        vocabulary=vocabulary,
        guard=guard,
        mode=mode,
        speaker=speaker,
    )
    return separator.join(texts)
