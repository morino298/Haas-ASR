"""Mask-free ONNX export wrappers for Haas FastConformer encoders.

Core ML pads to fixed windows and therefore carries NeMo's padding masks. ONNX Runtime
takes sequences of any length, and in an unpadded batch of one every frame is valid, so
the encoder is exported without masks (no ``Where`` or ``Expand`` ops and no transposes
around the convolutions), with three fusions:

1. ``linear_q``, ``linear_k``, ``linear_v`` into one ``linear_qkv`` projection (one
   matmul, and in INT8 one activation quantization, instead of three);
2. ``conv.batch_norm`` into ``conv.depthwise_conv``;
3. ``pointwise_conv1`` / ``pointwise_conv2`` as ``nn.Linear`` directly on ``[B, T, D]``,
   so that INT8 dynamic quantization covers them through ``MatMulInteger``.

The streaming encoder comes in two forms. The general one takes a mask for each
convolution tap to the right and corrects the convolutions for the frames a chunk must
not see yet. When the right context is at least the convolution's right padding
(``right >= conv_right_pad`` in config.json), no convolution reaches past the context,
the correction is zero, and the runner uses the form without it.
"""

from __future__ import annotations

import copy
import math

import torch
import torch.nn.functional as F
from torch import nn


def _fold_bn_into_dwconv(conv: nn.Conv1d, bn: nn.BatchNorm1d) -> nn.Conv1d:
    """Return a new ``Conv1d`` with eval-mode ``BatchNorm1d`` folded into its weights & bias."""
    left_pad = int(getattr(conv, "_left_padding", conv.padding[0]))
    right_pad = int(getattr(conv, "_right_padding", conv.padding[0]))
    if left_pad != right_pad:
        raise ValueError(f"asymmetric conv padding ({left_pad}, {right_pad}) is not supported")
    folded = nn.Conv1d(
        conv.in_channels,
        conv.out_channels,
        conv.kernel_size,
        stride=conv.stride,
        padding=left_pad,
        dilation=conv.dilation,
        groups=conv.groups,
        bias=True,
    )
    with torch.no_grad():
        scale = bn.weight.double() / torch.sqrt(bn.running_var.double() + bn.eps)
        w = conv.weight.double() * scale[:, None, None]
        b0 = conv.bias.double() if conv.bias is not None else torch.zeros_like(scale)
        b = (b0 - bn.running_mean.double()) * scale + bn.bias.double()
        folded.weight.copy_(w.float())
        folded.bias.copy_(b.float())
    return folded


class _FusedRelPosAttention(nn.Module):
    """NeMo's ``RelPositionMultiHeadAttention`` with fused QKV projection and optional
    additive streaming mask ``[1, 1, T, T]`` (0 allowed, -1e9 blocked)."""

    def __init__(self, attn: nn.Module):
        super().__init__()
        self.n_heads = int(attn.h)
        self.d_k = int(attn.d_k)
        d_model = self.n_heads * self.d_k
        has_bias = attn.linear_q.bias is not None
        self.linear_qkv = nn.Linear(d_model, 3 * d_model, bias=has_bias)
        with torch.no_grad():
            self.linear_qkv.weight.copy_(
                torch.cat([attn.linear_q.weight, attn.linear_k.weight, attn.linear_v.weight], dim=0)
            )
            if has_bias:
                self.linear_qkv.bias.copy_(
                    torch.cat([attn.linear_q.bias, attn.linear_k.bias, attn.linear_v.bias], dim=0)
                )
        self.linear_pos = copy.deepcopy(attn.linear_pos)
        self.linear_out = copy.deepcopy(attn.linear_out)
        self.pos_bias_u = nn.Parameter(attn.pos_bias_u.detach().clone())
        self.pos_bias_v = nn.Parameter(attn.pos_bias_v.detach().clone())
        self.scale = 1.0 / math.sqrt(self.d_k)

    def forward(
        self, x: torch.Tensor, pos_emb: torch.Tensor, attn_mask: torch.Tensor | None = None
    ) -> torch.Tensor:
        b, t, d = x.shape
        h, dk = self.n_heads, self.d_k
        qkv = self.linear_qkv(x).reshape(b, t, 3, h, dk)
        q = qkv[:, :, 0]  # [B, T, H, dk]
        k = qkv[:, :, 1].transpose(1, 2)  # [B, H, T, dk]
        v = qkv[:, :, 2].transpose(1, 2)  # [B, H, T, dk]

        p = self.linear_pos(pos_emb).reshape(pos_emb.shape[0], -1, h, dk).transpose(1, 2)
        q_u = (q + self.pos_bias_u).transpose(1, 2)  # [B, H, T, dk]
        q_v = (q + self.pos_bias_v).transpose(1, 2)  # [B, H, T, dk]

        ac = torch.matmul(q_u, k.transpose(-2, -1))  # [B, H, T, T]
        bd = torch.matmul(q_v, p.transpose(-2, -1))  # [B, H, T, 2T-1]
        # NeMo's rel_shift: pad 1 on left, reshape [B, H, 2T, T], drop row 0, slice [:T]
        bd = F.pad(bd, (1, 0)).reshape(b, h, -1, t)[:, :, 1:].reshape(b, h, t, -1)[..., :t]

        scores = (ac + bd) * self.scale
        if attn_mask is not None:
            scores = scores + attn_mask
        probs = torch.softmax(scores, dim=-1)
        out = torch.matmul(probs, v).transpose(1, 2).reshape(b, t, d)
        return self.linear_out(out)


class _FastConvModule(nn.Module):
    """Conformer convolution module with ``Linear`` pointwise projections on ``[B, T, D]``
    and BatchNorm folded into the depthwise conv (only 2 transposes total, no padding mask)."""

    def __init__(self, conv_mod: nn.Module, include_conv_mask: bool):
        super().__init__()
        pw1 = conv_mod.pointwise_conv1
        pw2 = conv_mod.pointwise_conv2
        self.pw1 = nn.Linear(pw1.in_channels, pw1.out_channels, bias=pw1.bias is not None)
        self.pw2 = nn.Linear(pw2.in_channels, pw2.out_channels, bias=pw2.bias is not None)
        with torch.no_grad():
            self.pw1.weight.copy_(pw1.weight.squeeze(-1))
            if pw1.bias is not None:
                self.pw1.bias.copy_(pw1.bias)
            self.pw2.weight.copy_(pw2.weight.squeeze(-1))
            if pw2.bias is not None:
                self.pw2.bias.copy_(pw2.bias)
        self.dw = _fold_bn_into_dwconv(conv_mod.depthwise_conv, conv_mod.batch_norm)
        self.left_pad = int(conv_mod.depthwise_conv._left_padding)
        self.right_pad = int(conv_mod.depthwise_conv._right_padding)
        self.include_conv_mask = include_conv_mask and self.right_pad > 0

    def forward(self, x: torch.Tensor, conv_right_mask: torch.Tensor | None = None) -> torch.Tensor:
        # x: [B, T, D]
        a, gate = self.pw1(x).chunk(2, dim=-1)
        h = (a * torch.sigmoid(gate)).transpose(1, 2)  # [B, D, T]
        out = self.dw(h)
        if self.include_conv_mask and conv_right_mask is not None:
            w = self.dw.weight[:, 0, :]  # [D, K]
            corr = torch.zeros_like(out)
            for o in range(1, self.right_pad + 1):
                # Pad before slicing so output length stays T even when T < o (e.g. T_enc <= 3).
                shifted = F.pad(h, (0, o))[..., o:]
                corr = (
                    corr
                    + w[None, :, self.left_pad + o, None]
                    * shifted
                    * conv_right_mask[:, o - 1 : o, :]
                )
            out = out - corr
        return self.pw2(F.silu(out).transpose(1, 2))


class _FastConformerLayer(nn.Module):
    def __init__(self, layer: nn.Module, include_conv_mask: bool):
        super().__init__()
        self.norm_ff1 = copy.deepcopy(layer.norm_feed_forward1)
        self.ff1 = copy.deepcopy(layer.feed_forward1)
        self.norm_att = copy.deepcopy(layer.norm_self_att)
        self.attn = _FusedRelPosAttention(layer.self_attn)
        self.norm_conv = copy.deepcopy(layer.norm_conv)
        self.conv = _FastConvModule(layer.conv, include_conv_mask=include_conv_mask)
        self.norm_ff2 = copy.deepcopy(layer.norm_feed_forward2)
        self.ff2 = copy.deepcopy(layer.feed_forward2)
        self.norm_out = copy.deepcopy(layer.norm_out)

    def forward(
        self,
        x: torch.Tensor,
        pos_emb: torch.Tensor,
        attn_mask: torch.Tensor | None = None,
        conv_right_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        x = x + 0.5 * self.ff1(self.norm_ff1(x))
        x = x + self.attn(self.norm_att(x), pos_emb, attn_mask)
        x = x + self.conv(self.norm_conv(x), conv_right_mask)
        x = x + 0.5 * self.ff2(self.norm_ff2(x))
        return self.norm_out(x)


class _FastSubsampling(nn.Module):
    """Mask-free unpadded ``dw_striding`` subsampling (exact for batch=1)."""

    def __init__(self, pre_encode: nn.Module):
        super().__init__()
        self.conv = nn.Sequential(*[copy.deepcopy(m) for m in pre_encode.conv])
        self.out = copy.deepcopy(pre_encode.out)

    def forward(self, mel: torch.Tensor) -> torch.Tensor:
        # mel: [B, F, T] -> [B, 1, T, F] (NeMo's ConvSubsampling expects [B, 1, T, F])
        x = mel.transpose(1, 2).unsqueeze(1)
        x = self.conv(x)  # [B, C, T_enc, F_enc]
        b, c, t, f = x.shape
        x = x.transpose(1, 2).reshape(b, t, c * f)
        return self.out(x)


class FastOnnxEncoderExport(nn.Module):
    """Optimized, mask-free FastConformer + FiLM + ``joint.enc`` export for ONNX Runtime."""

    def __init__(self, ref, *, streaming: bool = False, include_conv_mask: bool = False):
        super().__init__()
        self.streaming = streaming
        self.include_conv_mask = streaming and include_conv_mask
        enc = ref.encoder
        self.sub = _FastSubsampling(enc.pre_encode)
        self.xscaling = bool(getattr(enc.pos_enc, "xscale", None))
        self.xscale = float(enc.pos_enc.xscale) if self.xscaling else 1.0
        self.register_buffer("pe", enc.pos_enc.pe.detach().float().clone())
        self.pe_center = self.pe.shape[1] // 2
        self.layers = nn.ModuleList(
            [
                _FastConformerLayer(layer, include_conv_mask=self.include_conv_mask)
                for layer in enc.layers
            ]
        )
        self.project = copy.deepcopy(ref.joint_enc)
        self.has_speaker = ref.film_weight is not None
        if self.has_speaker:
            self.register_buffer("film_weight", ref.film_weight.detach().float().clone())
            self.register_buffer("film_bias", ref.film_bias.detach().float().clone())
        self.right_pad = int(enc.layers[0].conv.depthwise_conv._right_padding)

    def _run(
        self,
        mel: torch.Tensor,
        attn_mask: torch.Tensor | None = None,
        conv_right_mask: torch.Tensor | None = None,
        speaker_embedding: torch.Tensor | None = None,
        speaker_weight: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        x = self.sub(mel)
        if self.xscaling:
            x = x * self.xscale
        if self.has_speaker and speaker_embedding is not None and speaker_weight is not None:
            film = (speaker_embedding @ self.film_weight.T + self.film_bias) * speaker_weight[
                :, None
            ]
            gamma, beta = film.chunk(2, dim=-1)
            x = x + x * gamma[:, None, :] + beta[:, None, :]
        t = x.shape[1]
        pos_emb = self.pe[:, self.pe_center - t + 1 : self.pe_center + t]
        for layer in self.layers:
            x = layer(x, pos_emb, attn_mask, conv_right_mask)
        # Dynamic int32 length without baking a constant into the trace.
        enc_len = torch.ones((1,), dtype=torch.int32, device=x.device) * x.shape[1]
        return self.project(x), enc_len

    def forward(self, *args):
        idx = 0
        mel = args[idx]
        idx += 1
        attn_mask = None
        conv_right_mask = None
        if self.streaming:
            attn_mask = args[idx]
            idx += 1
            if self.include_conv_mask:
                conv_right_mask = args[idx]
                idx += 1
        speaker_embedding = speaker_weight = None
        if self.has_speaker:
            speaker_embedding = args[idx]
            speaker_weight = args[idx + 1]
        return self._run(mel, attn_mask, conv_right_mask, speaker_embedding, speaker_weight)
