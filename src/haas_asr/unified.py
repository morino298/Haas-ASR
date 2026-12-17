"""One model for offline and streaming transcription, with modes and an optional speaker.

``UnifiedTransducerModel`` is a ``ModeTransducerModel`` (``haas_asr.modes``) whose
encoder was also trained to stream (``haas_asr.streaming``) and, with
``speaker_condition`` in its config, to follow a registered speaker
(``haas_asr.speaker``). Offline transcription without a voiceprint runs exactly the
model's plain encoder and decoder: streaming and the speaker condition add hooks to the
encoder only while they are in use.

Config keys, besides those of ``ModeTransducerModel``:

``unified``
    ``left``, ``chunk`` and ``right``: the default streaming window in encoder frames
    (80 ms); ``left`` is the left context. ``chunks`` and ``rights``, if present, list
    the supported chunk and right sizes: a window outside their range is refused.
``speaker_condition`` (optional)
    ``kind`` (``film``), ``layers`` (the encoder blocks whose input is modulated),
    ``embedding_dim``, and ``embedder``, the speaker network's hyperparameters. The
    network's weights are part of the model's state dict (``speaker_embedder.net.*``).

This module's import path, its class name and these config keys are named by released
``.nemo`` files: never rename or move them.
"""

from __future__ import annotations

from haas_asr.modes import ModeTransducerModel
from haas_asr.speaker import SpeakerConditionMixin
from haas_asr.streaming import StreamingContext


class UnifiedTransducerModel(SpeakerConditionMixin, ModeTransducerModel):
    """A TDT model with modes, streaming and an optional speaker condition (see the
    module docstring)."""

    def __init__(self, cfg, trainer=None):
        unified = cfg.get("unified")
        if unified is None or any(unified.get(k) is None for k in ("left", "chunk", "right")):
            raise ValueError("model.unified needs `left`, `chunk` and `right`")
        default = StreamingContext(int(unified.left), int(unified.chunk), int(unified.right))
        super().__init__(cfg=cfg, trainer=trainer)
        self.streaming_window = default
        self.speaker_embedder = None
        if cfg.get("speaker_condition") is not None:
            self._setup_speaker(cfg)
