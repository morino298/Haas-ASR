"""Fast CPU ``dw_striding`` subsampling for NeMo's ``ConvSubsampling``.

NeMo's ``MaskedConvSequential`` runs three stride-2 ``Conv2d`` stages in NCHW layout,
including two ``groups=C`` depthwise 3x3 convolutions. On CPU, NCHW depthwise Conv2d
is not vectorized and takes a large share of the Conformer encoder's runtime:

- On x86-64 CPUs with oneDNN (``torch.backends.mkldnn``), running the same convolutions
  in ``channels_last`` (NHWC) layout uses oneDNN's vectorized AMX/AVX-512 kernels.
- On ARM64 / Apple Silicon (no oneDNN), computing the 3x3 stride-2 convolutions in NHWC
  via 9-tap shifted multiply-add and ``F.linear`` for pointwise projections uses Apple
  Accelerate.

Both paths preserve NeMo's exact prefix-length masking between stages and refresh derived
weights automatically when parameters change (via ``Sources``). Any unsupported shape,
training/grad mode, non-CPU input, or forward hook transparently falls back to NeMo.
"""

from __future__ import annotations

import platform

import torch
import torch.nn.functional as F

from haas_asr.fast._util import has_hooks
from haas_asr.fast.weights import Sources


def _default_use_mkldnn() -> bool:
    """Use oneDNN channels_last on x86-64 when mkldnn is available and enabled;
    use NHWC 9-tap + Linear on ARM64 / Apple Silicon or when mkldnn is off."""
    return (
        platform.machine().lower() in ("x86_64", "amd64")
        and bool(torch.backends.mkldnn.is_available())
        and bool(torch.backends.mkldnn.enabled)
    )


def check(pre) -> str | None:
    """Why ``pre`` cannot use fast CPU subsampling, or None if it can."""
    from nemo.collections.asr.parts.submodules.subsampling import (
        ConvSubsampling,
        MaskedConvSequential,
    )

    if type(pre) is not ConvSubsampling:
        return f"{type(pre).__name__} is not ConvSubsampling"
    if getattr(pre, "_subsampling", None) != "dw_striding" or not getattr(
        pre, "conv2d_subsampling", False
    ):
        return f"subsampling {getattr(pre, '_subsampling', None)!r} is not dw_striding"
    if getattr(pre, "_sampling_num", None) != 3 or getattr(pre, "_ceil_mode", False):
        return "requires 3 stride-2 stages without ceil_mode"
    if getattr(pre, "subsampling_conv_chunking_factor", 1) > 1:
        return "custom subsampling_conv_chunking_factor is set"
    conv = getattr(pre, "conv", None)
    if not isinstance(conv, MaskedConvSequential) or len(conv) != 8:
        return "unexpected conv module sequence"
    c0, r1, c2, c3, r4, c5, c6, r7 = conv
    if not (
        isinstance(c0, torch.nn.Conv2d)
        and isinstance(r1, torch.nn.ReLU)
        and isinstance(c2, torch.nn.Conv2d)
        and isinstance(c3, torch.nn.Conv2d)
        and isinstance(r4, torch.nn.ReLU)
        and isinstance(c5, torch.nn.Conv2d)
        and isinstance(c6, torch.nn.Conv2d)
        and isinstance(r7, torch.nn.ReLU)
    ):
        return "conv sequence does not match [Conv, ReLU, DW, PW, ReLU, DW, PW, ReLU]"
    C = c0.out_channels
    for name, mod, ic, oc, k, s, p, g in (
        ("c0", c0, 1, C, (3, 3), (2, 2), (1, 1), 1),
        ("c2", c2, C, C, (3, 3), (2, 2), (1, 1), C),
        ("c3", c3, C, C, (1, 1), (1, 1), (0, 0), 1),
        ("c5", c5, C, C, (3, 3), (2, 2), (1, 1), C),
        ("c6", c6, C, C, (1, 1), (1, 1), (0, 0), 1),
    ):
        if (
            mod.in_channels != ic
            or mod.out_channels != oc
            or mod.kernel_size != k
            or mod.stride != s
            or mod.padding != p
            or mod.dilation != (1, 1)
            or mod.groups != g
        ):
            return f"{name} geometry unsupported"
    if not callable(getattr(pre, "out", None)):
        return "missing out projection"
    if has_hooks(pre.modules()):
        return "pre_encode has forward hooks"
    return None


def _dw3x3_s2_nhwc(inp: torch.Tensor, w: torch.Tensor, b: torch.Tensor | None) -> torch.Tensor:
    """Depthwise 3x3 stride-2 padding-1 convolution on NHWC ``(B, H, W, C)``."""
    _, H, W, _ = inp.shape
    ho, wo = (H + 1) // 2, (W + 1) // 2
    p = F.pad(inp, (0, 0, 1, 1, 1, 1))
    y = p[:, 0 : 2 * ho : 2, 0 : 2 * wo : 2, :] * w[0, 0]
    if b is not None:
        y = y + b
    for kh in range(3):
        for kw in range(3):
            if kh == 0 and kw == 0:
                continue
            y = y + p[:, kh : kh + 2 * ho : 2, kw : kw + 2 * wo : 2, :] * w[kh, kw]
    return y


class FastCPUSubsampling:
    """Drop-in fast CPU forward for NeMo's ``dw_striding`` ``ConvSubsampling``."""

    def __init__(self, pre, *, use_mkldnn: bool | None = None):
        why = check(pre)
        if why:
            raise ValueError(f"fast CPU subsampling: {why}")
        self.pre = pre
        self.use_mkldnn = _default_use_mkldnn() if use_mkldnn is None else bool(use_mkldnn)
        c0, _, c2, c3, _, c5, c6, _ = pre.conv
        self._convs = (c0, c2, c3, c5, c6)
        self.sources = Sources([(m, k) for m in self._convs for k in ("weight", "bias")])
        self._sig = None
        self._cl_weights: tuple | None = None
        self._nhwc_weights: tuple | None = None
        self.refresh()

    @torch.no_grad()
    def refresh(self) -> None:
        """Remake the weights in this path's layout from the module's now."""
        c0, c2, c3, c5, c6 = self._convs
        if self.use_mkldnn:
            self._cl_weights = tuple(
                (
                    m.weight.detach().to(memory_format=torch.channels_last),
                    m.bias.detach() if m.bias is not None else None,
                )
                for m in self._convs
            )
            self._nhwc_weights = None
        else:
            C = c0.out_channels
            self._nhwc_weights = (
                c0.weight.detach().reshape(C, 9).contiguous(),
                c0.bias.detach() if c0.bias is not None else None,
                c2.weight.detach()[:, 0].permute(1, 2, 0).contiguous(),
                c2.bias.detach() if c2.bias is not None else None,
                c3.weight.detach()[:, :, 0, 0].contiguous(),
                c3.bias.detach() if c3.bias is not None else None,
                c5.weight.detach()[:, 0].permute(1, 2, 0).contiguous(),
                c5.bias.detach() if c5.bias is not None else None,
                c6.weight.detach()[:, :, 0, 0].contiguous(),
                c6.bias.detach() if c6.bias is not None else None,
            )
            self._cl_weights = None
        self._sig = self.sources.signature()

    def _applies(self, x: torch.Tensor) -> bool:
        if (
            self.pre.training
            or torch.is_grad_enabled()
            or x.device.type != "cpu"
            or x.ndim != 3
            or x.shape[1] == 0
        ):
            return False
        if has_hooks(self.pre.modules()):
            return False
        return True

    def __call__(self, x: torch.Tensor, lengths: torch.Tensor):
        if not self._applies(x):
            return type(self.pre).forward(self.pre, x, lengths)
        if self.sources.signature() != self._sig:
            self.refresh()
        B, T, Freq = x.shape
        ln = lengths.to(device=x.device, dtype=torch.long)

        if self.use_mkldnn:
            (w0, b0), (w2, b2), (w3, b3), (w5, b5), (w6, b6) = self._cl_weights
            # Mask input frames past lengths before c0
            m0 = (torch.arange(T, device=x.device)[None, :] < ln[:, None])[:, None, :, None]
            h = (x.unsqueeze(1) * m0).to(memory_format=torch.channels_last)
            h = F.relu(F.conv2d(h, w0, b0, stride=2, padding=1))
            ln = (ln + 1) // 2
            m1 = (torch.arange(h.shape[2], device=x.device)[None, :] < ln[:, None])[
                :, None, :, None
            ]
            h = h * m1
            C = w2.shape[0]
            h = F.conv2d(h, w2, b2, stride=2, padding=1, groups=C)
            ln = (ln + 1) // 2
            m2 = (torch.arange(h.shape[2], device=x.device)[None, :] < ln[:, None])[
                :, None, :, None
            ]
            h = F.relu(F.conv2d(h * m2, w3, b3) * m2)
            h = F.conv2d(h, w5, b5, stride=2, padding=1, groups=C)
            ln = (ln + 1) // 2
            m3 = (torch.arange(h.shape[2], device=x.device)[None, :] < ln[:, None])[
                :, None, :, None
            ]
            h = F.relu(F.conv2d(h * m3, w6, b6) * m3)
            # NCHW view -> (B, T', C*F') matching NeMo's transpose(1, 2).reshape(B, T', -1)
            h = h.transpose(1, 2).reshape(B, h.shape[2], -1)
            return self.pre.out(h), ln

        w0, b0, w2, b2, w3, b3, w5, b5, w6, b6 = self._nhwc_weights
        m0 = (torch.arange(T, device=x.device)[None, :] < ln[:, None])[:, :, None]
        x_m = x * m0
        ho, wo = (T + 1) // 2, (Freq + 1) // 2
        p = F.pad(x_m, (1, 1, 1, 1))
        patches = torch.stack(
            [
                p[:, kh : kh + 2 * ho : 2, kw : kw + 2 * wo : 2]
                for kh in range(3)
                for kw in range(3)
            ],
            dim=-1,
        )
        h = F.relu(F.linear(patches, w0, b0))  # (B, ho, wo, C)
        ln = (ln + 1) // 2
        m1 = (torch.arange(h.shape[1], device=x.device)[None, :] < ln[:, None])[:, :, None, None]
        h = _dw3x3_s2_nhwc(h * m1, w2, b2)
        ln = (ln + 1) // 2
        m2 = (torch.arange(h.shape[1], device=x.device)[None, :] < ln[:, None])[:, :, None, None]
        h = F.relu(F.linear(h * m2, w3, b3) * m2)
        h = _dw3x3_s2_nhwc(h, w5, b5)
        ln = (ln + 1) // 2
        m3 = (torch.arange(h.shape[1], device=x.device)[None, :] < ln[:, None])[:, :, None, None]
        h = F.relu(F.linear(h * m3, w6, b6) * m3)
        # NHWC (B, T', F', C) -> (B, T', C, F') -> (B, T', C*F') matching NeMo's out layout
        h = h.permute(0, 1, 3, 2).reshape(B, h.shape[1], -1)
        return self.pre.out(h), ln


def install(pre, *, use_mkldnn: bool | None = None) -> FastCPUSubsampling:
    """Install ``FastCPUSubsampling`` on ``pre.forward``."""
    fused = FastCPUSubsampling(pre, use_mkldnn=use_mkldnn)
    pre.forward = fused
    pre._fused = fused
    return fused
