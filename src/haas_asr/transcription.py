"""Transcribe short audio, optionally with a custom vocabulary, in a mode, or for a
registered speaker."""

from __future__ import annotations

import numpy as np

from haas_asr import boosting
from haas_asr.modes import use_mode
from haas_asr.speaker import SpeakerInput, prepare_speakers, speaker_batches, use_speaker
from haas_asr.vocabulary import Vocabulary


def transcribe(
    model,
    audios: list[np.ndarray],
    *,
    batch_size: int = 64,
    vocabulary: Vocabulary | None = None,
    guard: bool = True,
    mode: str | None = None,
    speaker: SpeakerInput = None,
) -> list[str]:
    """The texts of `audios`, each up to about 30 s of mono float32 at the model's sample
    rate (see ``haas_asr.audio.load_audio``).

    With `vocabulary`, its words are boosted while decoding and written in their written
    form. `guard` (the default) also decodes without the words and keeps a boosted change
    only where it includes a whole listed word (see ``haas_asr.boosting``).

    `mode`, for a model with modes, is the style to write in for this call (one of
    ``model.modes``, e.g. ``"verbatim"`` or ``"intended"``); None keeps the model's
    current mode (see ``haas_asr.modes``).

    `speaker`, for a model with a speaker condition, is a voiceprint ``[dim]`` applied to
    every clip (``haas_asr.embed_speaker(model, enrollment)``), a batch ``[B, dim]`` with
    one voiceprint per clip, or a sequence of length ``B`` mixing ``[dim]`` voiceprints
    and ``None`` for unconditioned clips (see ``haas_asr.speaker``).
    """
    audios = list(audios)
    speakers = prepare_speakers(model, speaker, len(audios))
    with use_mode(model, mode):
        if not audios:
            return []
        if vocabulary:
            return boosting.transcribe(
                model,
                audios,
                vocabulary,
                batch_size=batch_size,
                guard=guard,
                speaker=speakers,
            )
        if speakers.broadcast or speakers.emb is None:
            with use_speaker(model, speakers if speakers.emb is not None else None):
                hypotheses = model.transcribe(audios, batch_size=batch_size, verbose=False)
            return [h.text.strip() for h in hypotheses]
        texts: list[str] = []
        for rows, voiceprints in speaker_batches(speakers, len(audios), batch_size):
            batch = audios[rows]
            with use_speaker(model, voiceprints):
                hypotheses = model.transcribe(batch, batch_size=len(batch), verbose=False)
            texts.extend(h.text.strip() for h in hypotheses)
        return texts
