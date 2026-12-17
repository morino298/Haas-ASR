"""The encoder as one traceable module: NeMo's ConformerEncoder, the optional speaker FiLM
and the joint's encoder projection.

Inputs and outputs (batch 1, T mel frames, a fixed window per converted model):

    mel                [1, 128, T]   normalised log-mel frames, zeros past ``length``
    length             [1]           int32, valid mel frames
    speaker_embedding  [1, 192]      (models with speaker conditioning) unit-length
    speaker_weight     [1]           (models with speaker conditioning) 1 to condition, 0 not
    ->
    encoded            [1, T/8, 1024]
    encoded_projected  [1, T/8, 640] the joint's encoder term, computed once per frame here
    encoded_length     [1]           int32, valid encoder frames

Frames past ``length`` are masked as NeMo masks a padded batch, so a clip padded into a
longer window gives the same valid frames as the clip alone.
"""

from __future__ import annotations

import copy

import torch
import torch.nn.functional as F
from torch import nn

# Every encoder LayerNorm sees its input divided by this power of two (and its eps
# multiplied by the square), the same function (see PrescaledLayerNorm), so that its sum
# of squares stays below float16's maximum, 65,504.
LAYER_NORM_PRESCALE = 1 / 16


class PrescaledLayerNorm(nn.Module):
    """LayerNorm of ``x * scale`` with ``eps * scale**2``: the same function, and for a
    power-of-two scale the same values in floating point too (barring underflow)."""

    def __init__(self, norm: nn.LayerNorm, scale: float):
        super().__init__()
        self.norm = norm
        self.scale = scale

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        n = self.norm
        return F.layer_norm(
            x * self.scale, n.normalized_shape, n.weight, n.bias, n.eps * self.scale**2
        )


def prescale_layer_norms(module: nn.Module, scale: float) -> int:
    """Wrap every LayerNorm in `module` in a PrescaledLayerNorm; returns how many."""
    if any(isinstance(m, PrescaledLayerNorm) for m in module.modules()):
        raise ValueError("this module's LayerNorms are already prescaled")
    targets = [(name, m) for name, m in module.named_modules() if isinstance(m, nn.LayerNorm)]
    for name, norm in targets:
        parent_name, _, child = name.rpartition(".")
        setattr(module.get_submodule(parent_name), child, PrescaledLayerNorm(norm, scale))
    return len(targets)


class EncoderExport(nn.Module):
    """Wraps a copy of a reference model's encoder (``ondevice.reference``) for tracing;
    the reference itself is left unchanged."""

    def __init__(self, ref, layer_norm_prescale: float | None = LAYER_NORM_PRESCALE):
        super().__init__()
        # The memo keeps the reference out of the copy (its FiLM hook is a bound method a
        # deep copy would follow); the copied hook does nothing outside ref.encode().
        self.encoder = copy.deepcopy(ref.encoder, memo={id(ref): ref})
        self.project = ref.joint_enc
        self.film_weight = ref.film_weight  # None without speaker conditioning
        self.film_bias = ref.film_bias
        if layer_norm_prescale is not None:
            prescale_layer_norms(self.encoder, layer_norm_prescale)
        self._film = None
        self.encoder.layers[0].register_forward_pre_hook(self._film_hook, with_kwargs=True)

    @property
    def has_speaker(self) -> bool:
        return self.film_weight is not None

    def _film_hook(self, module, args, kwargs):
        if self._film is None:
            return None
        gamma, beta = self._film
        x = kwargs["x"]
        kwargs["x"] = x + x * gamma[:, None, :] + beta[:, None, :]
        return args, kwargs

    def _condition(self, speaker_embedding=None, speaker_weight=None) -> None:
        """Set the speaker FiLM of the next ``_encode``."""
        if (speaker_embedding is None) != (speaker_weight is None):
            raise ValueError("give speaker_embedding and speaker_weight together")
        if speaker_embedding is not None:
            if not self.has_speaker:
                raise ValueError("this model has no speaker conditioning")
            # Scaled by the weight so that 0 leaves the input exactly as it is
            # (W 0 + b is not zero).
            film = (speaker_embedding @ self.film_weight.T + self.film_bias) * speaker_weight[
                :, None
            ]
            self._film = film.chunk(2, dim=-1)

    def _reset(self) -> None:
        self._film = None

    def _encode(self, mel, length):
        """encoded [1, T/8, D] and encoded_length [1]; what the hooks read is reset."""
        try:
            encoded, encoded_length = self.encoder.forward_internal(mel, length.long())
        finally:
            self._reset()
        return encoded.transpose(1, 2), encoded_length  # NeMo returns [B, D, T]

    def forward(self, mel, length, speaker_embedding=None, speaker_weight=None):
        self._condition(speaker_embedding, speaker_weight)
        encoded, encoded_length = self._encode(mel, length)
        return encoded, self.project(encoded), encoded_length.int()


class StreamingEncoderExport(EncoderExport):
    """The encoder for buffered streaming (``haas_asr.streaming``): each step's attention
    mask, and optionally its convolution mask, are inputs, so one fixed-shape function
    serves every step. After ``mel`` and ``length``:

        attn_blocked     [1, T/8, T/8]  1 where a frame may not attend to another
        conv_right_mask  [1, P, T/8]    (``include_conv_mask``) row o - 1 is 1 at the
                                        frames whose o-th frame ahead is past what the
                                        step may see: the depthwise convolutions leave
                                        that tap out. P is their right padding
        speaker_embedding, speaker_weight   (models with speaker conditioning)

    With ``include_conv_mask=False`` the convolution is left as it is and only
    ``encoded_projected`` and ``encoded_length`` are returned: a smaller graph, for steps
    whose right context covers the convolution's right padding (4 frames for a kernel of
    9), where the mask would change nothing.
    """

    def __init__(
        self,
        ref,
        layer_norm_prescale: float | None = LAYER_NORM_PRESCALE,
        include_conv_mask: bool = True,
    ):
        super().__init__(ref, layer_norm_prescale)
        self.include_conv_mask = include_conv_mask
        self.subsampling = int(self.encoder.subsampling_factor)
        self._attn_blocked = None
        self._conv_right_mask = None
        self.right_pad = int(self.encoder.layers[0].conv.depthwise_conv._right_padding)
        for layer in self.encoder.layers:
            layer.self_attn.register_forward_pre_hook(self._attn_hook, with_kwargs=True)
            if include_conv_mask and self.right_pad > 0:
                layer.conv.depthwise_conv.register_forward_hook(self._conv_hook, with_kwargs=True)

    def _attn_hook(self, module, args, kwargs):
        if self._attn_blocked is None:
            return None
        mask = kwargs["mask"]
        return args, {**kwargs, "mask": torch.logical_or(mask, self._attn_blocked)}

    def _conv_hook(self, conv, args, kwargs, output):
        if self._conv_right_mask is None:
            return output
        x = args[0] if args else kwargs["x"]
        weight = conv.weight[:, 0, :]  # [C, K]
        left = conv._left_padding
        correction = torch.zeros_like(output)
        for o in range(1, conv._right_padding + 1):
            shifted = F.pad(x, (0, o))[..., o:]
            mask_o = self._conv_right_mask[:, o - 1 : o, :]  # [1, 1, T]
            correction = correction + weight[None, :, left + o, None] * shifted * mask_o
        return output - correction

    def _reset(self) -> None:
        super()._reset()
        self._attn_blocked = None
        self._conv_right_mask = None

    def forward(self, mel, length, attn_blocked, *inputs):
        """`inputs`: ``conv_right_mask`` (with ``include_conv_mask``), then
        ``speaker_embedding`` and ``speaker_weight`` (to condition on a speaker)."""
        conv_right_mask, *speaker = inputs if self.include_conv_mask else (None, *inputs)
        self._condition(*speaker)
        self._attn_blocked = attn_blocked > 0.5
        self._conv_right_mask = conv_right_mask
        encoded, encoded_length = self._encode(mel, length)
        if not self.include_conv_mask:
            return self.project(encoded), encoded_length.int()
        return encoded, self.project(encoded), encoded_length.int()
