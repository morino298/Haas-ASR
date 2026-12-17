"""Target-speaker conditioning: follow one registered voice in noisy audio, including
overlapping speech.

A model with a speaker condition (``speaker_condition`` in its config) takes an optional
voiceprint of the speaker to follow: a unit-length embedding from the speaker network
inside the model (ReDimNet2, ``haas_asr._redimnet2``), computed once from a recording of
that speaker's voice alone (an enrollment). The voiceprint modulates the input of the
first encoder block (FiLM),

    x <- x * (1 + gamma) + beta,   (gamma, beta) = W e + b,

computed in float32. The speaker network and the modulation keep float32 weights when
the model is cast to another dtype. Without a voiceprint, nothing is added to the
encoder.

A voiceprint helps the model keep to that speaker's speech under noise and other
talkers; it does not guarantee that other voices are left out.

This module's import path, its class names and the ``speaker_condition`` config keys are
named by released ``.nemo`` files: never rename or move them.
"""

from __future__ import annotations

import contextlib
from collections.abc import Iterator, Sequence
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from haas_asr.audio import SAMPLE_RATE, as_mono

SpeakerInput = torch.Tensor | np.ndarray | Sequence[torch.Tensor | np.ndarray | None] | None

# Shorter enrollments are refused.
MIN_ENROLLMENT_SECONDS = 0.5
# Longer ones are refused too: the speaker network's memory grows with the length.
MAX_ENROLLMENT_SECONDS = 60.0
# A voiceprint is unit length, as the model was trained with; an average of several
# must be normalized again.
_UNIT_TOLERANCE = 1e-3
# What a model without a speaker condition (Haas-ja-v1.0) says when asked to follow one.
NO_SPEAKER = (
    "this model cannot follow a speaker: it has no speaker condition (Haas-ja-v1.5 has one)"
)


class _Float32Weights(nn.Module):
    """A module whose floating-point weights stay float32 when the model around it is
    cast (``model.to(torch.bfloat16)``, ``.half()``); device moves apply as usual."""

    def _apply(self, fn, recurse=True):
        probe = fn(torch.zeros((), dtype=torch.float32, device=self._device()))
        if probe.dtype == torch.float32:
            return super()._apply(fn, recurse)
        return super()._apply(lambda t: t.to(device=probe.device), recurse)

    def _device(self) -> torch.device:
        for t in self.parameters():
            return t.device
        return torch.device("cpu")


class SpeakerEmbedder(_Float32Weights):
    """The speaker network in eval mode: ``forward(wav [B, N])`` gives unit-length
    float32 embeddings ``[B, dim]`` of 16 kHz audio.

    `config` holds the network's hyperparameters in its authors' format (the
    ``speaker_condition.embedder`` block of the model config). The weights come with the
    model's state dict.
    """

    def __init__(self, config: dict):
        super().__init__()
        from haas_asr._redimnet2 import redimnet2
        from haas_asr._redimnet2.layers import poolings

        config = dict(config)
        if config.get("feat_type") not in ("tf", "tf_mel", "tf_spec"):
            raise ValueError(f"unsupported speaker network front end {config.get('feat_type')!r}")
        # The network looks its pooling class up by name: allow only a pooling class.
        pool = getattr(poolings, str(config.get("pooling_func", "ASTP")), None)
        if not (isinstance(pool, type) and issubclass(pool, nn.Module)):
            raise ValueError(f"unknown speaker network pooling {config.get('pooling_func')!r}")
        self.net = redimnet2.ReDimNet2Wrap(**config)
        self.dim = int(config["embed_dim"])
        for p in self.net.parameters():
            p.requires_grad_(False)
        self.eval()

    def train(self, mode: bool = True):  # always eval: no dropout or batch statistics
        return super().train(False)

    @torch.no_grad()
    def forward(self, wav: torch.Tensor) -> torch.Tensor:
        """Equal-length clips ``[B, N]``. Padding would change a voiceprint: embed clips
        of different lengths one at a time."""
        if wav.dim() != 2:
            raise ValueError(f"expected [batch, samples] audio, got {tuple(wav.shape)}")
        seconds = wav.shape[1] / SAMPLE_RATE
        if seconds < MIN_ENROLLMENT_SECONDS:
            raise ValueError(
                f"an enrollment needs at least {MIN_ENROLLMENT_SECONDS} s of audio, "
                f"got {seconds:.2f} s"
            )
        if seconds > MAX_ENROLLMENT_SECONDS:
            raise ValueError(
                f"an enrollment of {seconds:.1f} s is longer than {MAX_ENROLLMENT_SECONDS:.0f} s: "
                "use a part of it, at most that long"
            )
        wav = wav.to(device=self._device(), dtype=torch.float32)
        with torch.autocast(device_type=wav.device.type, enabled=False):
            e = self.net(wav).float()
        return e / e.norm(dim=-1, keepdim=True).clamp_min(1e-9)


# The modulation is computed in float32 whatever the model's dtype: in bfloat16, 1 + gamma
# rounds to 1 for small gamma, and the voiceprint would have no effect.
class SpeakerModulation(_Float32Weights):
    """Per conditioned encoder block, a projection of the voiceprint to ``(gamma, beta)``
    over the block's channels."""

    def __init__(self, emb_dim: int, d_model: int, layers: list[int]):
        super().__init__()
        self.proj = nn.ModuleDict({str(i): nn.Linear(emb_dim, 2 * d_model) for i in layers})

    def forward(
        self,
        layer: int,
        x: torch.Tensor,
        emb: torch.Tensor,
        mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """``x [B, T, D]`` modulated by ``emb [B, dim]`` (or ``[1, dim]``), computed in
        float32. The result is float32 under autocast and x's dtype otherwise.

        When ``mask`` (``[B]`` bool) is given, rows where it is False are left untouched.
        """
        lin = self.proj[str(layer)]
        with torch.autocast(device_type=x.device.type, enabled=False):
            gamma, beta = lin(emb.to(device=x.device, dtype=torch.float32)).chunk(2, dim=-1)
            xf = x.float()
            y = xf + xf * gamma[:, None, :] + beta[:, None, :]
        out = y if torch.is_autocast_enabled(x.device.type) else y.to(x.dtype)
        if mask is not None:
            m = mask.to(device=x.device)[:, None, None]
            base = x.float() if out.dtype == torch.float32 and x.dtype != torch.float32 else x
            out = torch.where(m, out, base)
        return out


@dataclass(frozen=True, eq=False)
class SpeakerBatch:
    """Validated speaker conditioning for a call: broadcast (one voiceprint for every
    row) or per-clip (one voiceprint or None per row)."""

    emb: torch.Tensor | None  # [1, dim] (broadcast) or [B, dim] float32; None when unconditioned
    mask: torch.Tensor | None  # [B] bool when some rows are None, else None
    broadcast: bool
    rows: int

    def select(self, indices: slice | Sequence[int]) -> SpeakerBatch:
        """Conditioning for a batch slice or reordered index list."""
        if self.emb is None or self.broadcast:
            return self
        sub_emb = self.emb[indices]
        if self.mask is None:
            return SpeakerBatch(sub_emb, None, broadcast=False, rows=sub_emb.shape[0])
        sub_mask = self.mask[indices]
        if not bool(sub_mask.any()):
            return SpeakerBatch(None, None, broadcast=False, rows=sub_emb.shape[0])
        if bool(sub_mask.all()):
            return SpeakerBatch(sub_emb, None, broadcast=False, rows=sub_emb.shape[0])
        return SpeakerBatch(sub_emb, sub_mask, broadcast=False, rows=sub_emb.shape[0])


def _is_array(value) -> bool:
    """A tensor or a numeric numpy array (not an object array of mixed entries)."""
    if isinstance(value, np.ndarray):
        return value.dtype != object
    return isinstance(value, torch.Tensor)


def _is_sequence(value) -> bool:
    """A list or tuple of entries, not a string."""
    return isinstance(value, Sequence) and not isinstance(value, str | bytes)


def _is_scalar_sequence(seq: Sequence) -> bool:
    return bool(seq) and all(
        isinstance(x, int | float | np.number) and not isinstance(x, bool) for x in seq
    )


def _validate_unit_rows(emb: torch.Tensor, dim: int) -> torch.Tensor:
    emb = emb.detach().to(torch.float32)
    if emb.dim() != 2 or emb.shape[1] != dim:
        raise ValueError(f"a voiceprint has {dim} values, got {tuple(emb.shape)}")
    if emb.shape[0] > 0:
        norms = emb.norm(dim=-1)
        if not bool(((norms - 1).abs() <= _UNIT_TOLERANCE).all()):
            raise ValueError(
                f"a voiceprint is unit length, got norms {norms.tolist()}: normalize it "
                "(an average of voiceprints must be normalized again) and keep it in "
                "float32 (bfloat16 rounding can exceed the tolerance)"
            )
    return emb


def _has_any_voiceprint(voiceprint) -> bool:
    if voiceprint is None:
        return False
    if isinstance(voiceprint, SpeakerBatch):
        return voiceprint.emb is not None
    if _is_array(voiceprint):
        return voiceprint.ndim != 2 or voiceprint.shape[0] > 0
    if _is_sequence(voiceprint):
        return any(x is not None for x in voiceprint)
    return True  # anything else: _parse_voiceprint refuses it with a clear error


def _one_for_all(t: torch.Tensor, dim: int) -> SpeakerBatch:
    """One voiceprint ``[dim]`` as a batch applied to every row."""
    if t.shape[0] != dim:
        raise ValueError(f"a voiceprint has {dim} values, got {tuple(t.shape)}")
    return SpeakerBatch(
        emb=_validate_unit_rows(t.reshape(1, -1), dim), mask=None, broadcast=True, rows=1
    )


def _parse_voiceprint(voiceprint, dim: int) -> SpeakerBatch:
    """Validate and normalize ``[dim]``, ``[B, dim]``, or ``Sequence[Tensor | None]``."""
    if isinstance(voiceprint, SpeakerBatch):
        if voiceprint.emb is not None and voiceprint.emb.shape[-1] != dim:
            raise ValueError(f"a voiceprint has {dim} values, got {tuple(voiceprint.emb.shape)}")
        return voiceprint
    if _is_array(voiceprint):
        t = torch.as_tensor(voiceprint)
        if t.dim() == 1:
            return _one_for_all(t, dim)
        if t.dim() == 2:
            emb = _validate_unit_rows(t, dim)
            return SpeakerBatch(
                emb=emb if emb.shape[0] > 0 else None,
                mask=None,
                broadcast=False,
                rows=emb.shape[0],
            )
        raise ValueError(f"a voiceprint has {dim} values, got {tuple(t.shape)}")
    if _is_sequence(voiceprint):
        if len(voiceprint) == 0:
            return SpeakerBatch(emb=None, mask=None, broadcast=False, rows=0)
        if _is_scalar_sequence(voiceprint):
            return _one_for_all(torch.as_tensor(voiceprint), dim)
        active_indices: list[int] = []
        active_tensors: list[torch.Tensor] = []
        mask_list: list[bool] = []
        for item in voiceprint:
            if item is None:
                mask_list.append(False)
                continue
            if isinstance(item, str | bytes):
                raise ValueError(f"a voiceprint has {dim} values, got {type(item).__name__}")
            try:
                t = torch.as_tensor(item)
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"a voiceprint has {dim} values, got {type(item).__name__}"
                ) from exc
            if t.dim() != 1 or t.shape[0] != dim:
                raise ValueError(f"a voiceprint has {dim} values, got {tuple(t.shape)}")
            active_indices.append(len(mask_list))
            active_tensors.append(t.detach().to(torch.float32))
            mask_list.append(True)
        if not active_tensors:
            return SpeakerBatch(emb=None, mask=None, broadcast=False, rows=len(voiceprint))
        device = active_tensors[0].device
        stacked = torch.stack([t.to(device=device) for t in active_tensors])
        stacked = _validate_unit_rows(stacked, dim)
        if len(active_tensors) == len(voiceprint):
            return SpeakerBatch(emb=stacked, mask=None, broadcast=False, rows=len(voiceprint))
        emb = torch.zeros((len(voiceprint), dim), dtype=torch.float32, device=device)
        emb[torch.tensor(active_indices, dtype=torch.long, device=device)] = stacked
        mask = torch.tensor(mask_list, dtype=torch.bool)
        return SpeakerBatch(emb=emb, mask=mask, broadcast=False, rows=len(voiceprint))
    raise ValueError(
        "a voiceprint must be a tensor [dim], [B, dim], or a sequence of voiceprints/None, "
        f"got {type(voiceprint).__name__}"
    )


def prepare_speakers(model, speaker: SpeakerInput, count: int) -> SpeakerBatch:
    """Validate `speaker` for a batched call of `count` clips.

    Accepts None, a single voiceprint ``[dim]`` (applied to every clip), a batch
    ``[count, dim]``, or a sequence of length `count` mixing ``[dim]`` voiceprints and
    None (unconditioned clips).
    """
    if speaker is None:
        return SpeakerBatch(emb=None, mask=None, broadcast=True, rows=0)
    if getattr(model, "_speaker_active", False):
        raise RuntimeError("use_speaker blocks do not nest")
    if isinstance(speaker, SpeakerBatch):
        if not speaker.broadcast and speaker.rows != count:
            raise ValueError(f"{speaker.rows} voiceprints for {count} clips")
        if speaker.emb is not None and not (
            isinstance(model, SpeakerConditionMixin) and model.has_speaker_condition
        ):
            raise ValueError(f"a voiceprint was given, but {NO_SPEAKER}")
        return speaker
    if not _has_any_voiceprint(speaker):
        if _is_array(speaker) and speaker.ndim == 2:
            rows = int(speaker.shape[0])
            if (
                isinstance(model, SpeakerConditionMixin)
                and model.has_speaker_condition
                and speaker.shape[1] != model.speaker_embedder.dim
            ):
                raise ValueError(
                    f"a voiceprint has {model.speaker_embedder.dim} values, "
                    f"got {tuple(speaker.shape)}"
                )
        elif _is_sequence(speaker):
            rows = len(speaker)
        else:
            rows = 0
        if rows != count:
            raise ValueError(f"{rows} voiceprints for {count} clips")
        return SpeakerBatch(emb=None, mask=None, broadcast=False, rows=count)
    if not (isinstance(model, SpeakerConditionMixin) and model.has_speaker_condition):
        raise ValueError(f"a voiceprint was given, but {NO_SPEAKER}")
    batch = _parse_voiceprint(speaker, model.speaker_embedder.dim)
    if not batch.broadcast and batch.rows != count:
        raise ValueError(f"{batch.rows} voiceprints for {count} clips")
    return batch


class SpeakerConditionMixin:
    """The speaker condition of a model: the speaker network, the modulation, and the
    voiceprint for the encoder calls in a ``use_speaker`` block."""

    def _setup_speaker(self, cfg) -> None:
        spec = cfg.speaker_condition
        if missing := [k for k in ("layers", "embedding_dim", "embedder") if spec.get(k) is None]:
            raise ValueError(f"speaker_condition needs {missing}")
        if str(spec.get("kind", "film")) != "film":
            raise ValueError(f"unsupported speaker_condition.kind {spec.get('kind')!r}")
        layers = [int(i) for i in spec.layers]
        if not layers or min(layers) < 0 or max(layers) >= len(self.encoder.layers):
            raise ValueError(f"speaker_condition.layers {layers} out of range")
        dim = int(spec.embedding_dim)
        self.speaker_layers = layers
        self.speaker_embedder = SpeakerEmbedder(_plain(spec.embedder))
        if self.speaker_embedder.dim != dim:
            raise ValueError(
                f"the speaker network gives {self.speaker_embedder.dim}-d voiceprints, "
                f"speaker_condition.embedding_dim is {dim}"
            )
        self.speaker_modulation = SpeakerModulation(dim, int(cfg.encoder.d_model), layers)
        self._speaker_active = False
        self._speaker_rows = 0  # voiceprints in the active use_speaker block
        self._speaker_broadcast = False

    @property
    def has_speaker_condition(self) -> bool:
        return getattr(self, "speaker_embedder", None) is not None

    @torch.no_grad()
    def embed_speaker(self, audio) -> torch.Tensor:
        """The voiceprint ``[dim]`` of one enrollment: mono float32 audio at 16 kHz (a
        numpy array or a tensor) of the speaker alone, ``MIN_ENROLLMENT_SECONDS`` to
        ``MAX_ENROLLMENT_SECONDS`` long. Voiceprints of several enrollments of one speaker
        can be averaged, then normalized to unit length again."""
        if not self.has_speaker_condition:
            raise ValueError(NO_SPEAKER)
        return self.speaker_embedder(as_mono(audio).reshape(1, -1))[0]

    @contextlib.contextmanager
    def use_speaker(self, voiceprint):
        """Condition every encoder call in the block on `voiceprint`: ``[dim]`` broadcasts
        to every row of a batch, while ``[B, dim]`` or a length-``B`` sequence mixing
        ``[dim]`` voiceprints and ``None`` (unconditioned rows) applies one per row
        (matching batches of size ``B`` only). Each voiceprint is unit length, as
        ``embed_speaker`` gives. The condition is on the model itself (encoder hooks), so
        it applies to every call in the block, from any thread: do not transcribe
        concurrently on one model."""
        if not self.has_speaker_condition:
            raise ValueError(f"a voiceprint was given, but {NO_SPEAKER}")
        if self._speaker_active:
            raise RuntimeError("use_speaker blocks do not nest")
        batch = _parse_voiceprint(voiceprint, self.speaker_embedder.dim)
        if batch.emb is None:
            self._speaker_active = True
            self._speaker_rows = 0
            self._speaker_broadcast = True
            try:
                yield
            finally:
                self._speaker_active = False
                self._speaker_rows = 0
                self._speaker_broadcast = False
            return
        dev = self.speaker_modulation._device()
        emb_d = batch.emb.to(device=dev, dtype=torch.float32)
        mask_d = None if batch.mask is None else batch.mask.to(device=dev)
        fast_layer0 = self.speaker_layers == [0]
        handles = [
            self.encoder.layers[i].register_forward_pre_hook(
                _film_hook(
                    self.speaker_modulation,
                    i,
                    emb_d,
                    mask_d,
                    broadcast=batch.broadcast,
                    fast_layer0=fast_layer0,
                ),
                with_kwargs=True,
            )
            for i in self.speaker_layers
        ]
        if fast_layer0:
            self.encoder._haas_speaker = (
                self.speaker_modulation,
                emb_d,
                mask_d,
                batch.broadcast,
            )
        self._speaker_active = True
        self._speaker_rows = batch.rows
        self._speaker_broadcast = batch.broadcast
        try:
            yield
        finally:
            self._speaker_active = False
            self._speaker_rows = 0
            self._speaker_broadcast = False
            if fast_layer0:
                self.encoder._haas_speaker = None
            for h in handles:
                h.remove()


def _film_hook(
    modulation: SpeakerModulation,
    layer: int,
    emb: torch.Tensor,
    mask: torch.Tensor | None = None,
    *,
    broadcast: bool = True,
    fast_layer0: bool = False,
):
    def hook(module, args, kwargs):
        x = kwargs["x"]  # NeMo's encoder calls its blocks with keyword arguments
        if not broadcast and emb.shape[0] != x.shape[0]:
            raise ValueError(f"{emb.shape[0]} voiceprints for a batch of {x.shape[0]}")
        return args, {**kwargs, "x": modulation(layer, x, emb, mask)}

    if fast_layer0:
        hook._haas_speaker_hook = True
    return hook


def is_speaker_hook(hook) -> bool:
    """Whether `hook` is a layer-0 speaker hook handled directly by the fast encoder stack."""
    return bool(getattr(hook, "_haas_speaker_hook", False))


def speaker_of(encoder):
    """The layer-0 speaker condition active on `encoder` (inside ``use_speaker``), or None."""
    return getattr(encoder, "_haas_speaker", None)


def apply_speaker(condition, x: torch.Tensor) -> torch.Tensor:
    """Apply a layer-0 speaker condition returned by ``speaker_of`` to encoder input ``x``."""
    modulation, emb, mask, broadcast = condition
    if not broadcast and emb.shape[0] != x.shape[0]:
        raise ValueError(f"{emb.shape[0]} voiceprints for a batch of {x.shape[0]}")
    return modulation(0, x, emb, mask)


def _plain(node) -> dict:
    """A config block as plain Python values: the network takes lists and dicts."""
    from omegaconf import OmegaConf

    if OmegaConf.is_config(node):
        return OmegaConf.to_container(node, resolve=True)
    return dict(node)


def one_voiceprint(voiceprint) -> None:
    """Refuse anything but one voiceprint ``[dim]`` (or None) for a single-stream call."""
    if voiceprint is None:
        return
    if _is_array(voiceprint):
        if voiceprint.ndim == 1:
            return
    elif _is_sequence(voiceprint):
        if _is_scalar_sequence(voiceprint):
            return
    raise ValueError("`speaker` must be one voiceprint [dim] (or None)")


@contextlib.contextmanager
def use_speaker(model, voiceprint):
    """``model.use_speaker(voiceprint)``; None leaves any model as it is."""
    if voiceprint is None:
        yield
        return
    if not _has_any_voiceprint(voiceprint):
        if getattr(model, "_speaker_active", False):
            raise RuntimeError("use_speaker blocks do not nest")
        yield
        return
    if not isinstance(model, SpeakerConditionMixin):
        raise ValueError(f"a voiceprint was given, but {NO_SPEAKER}")
    with model.use_speaker(voiceprint):
        yield


def speaker_batches(
    speakers: SpeakerBatch | None, count: int, batch_size: int
) -> Iterator[tuple[slice, SpeakerBatch | None]]:
    """`count` clips in batches of `batch_size`: for each, its rows (a slice) and the
    voiceprints to put on the model for them with ``use_speaker`` (None: no voiceprint).
    `speakers` is what ``prepare_speakers`` returned for the clips."""
    conditioned = speakers is not None and speakers.emb is not None
    for first in range(0, count, batch_size):
        rows = slice(first, min(first + batch_size, count))
        yield rows, speakers.select(rows) if conditioned else None


def embed_speaker(model, audio) -> torch.Tensor:
    """``model.embed_speaker(audio)``, the voiceprint of one enrollment, for any model: one
    that cannot follow a speaker (Haas-ja-v1.0) is refused with a ValueError."""
    if not isinstance(model, SpeakerConditionMixin):
        raise ValueError(NO_SPEAKER)
    return model.embed_speaker(audio)
