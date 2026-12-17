"""Fused Triton GPU frontend for NeMo's ``FilterbankFeatures`` (inference, ``center=True``).

Replaces the featurizer's chain of eager PyTorch ops with three Triton kernels + cuFFT +
cuBLAS:

1. ``_prepare_frames_kernel``: pre-emphasis, centered padding, Hann/window multiply, and
   tail-row zeroing into a bucketed ``[padded_rows, n_fft]`` buffer (reusing pre-warmed
   cuFFT plans).
2. ``torch.fft.rfft`` + ``_power_spec_kernel`` + ``torch.mm`` with the mel filterbank.
3. ``_log_norm_kernel``: fused ``log(x + guard)`` + per-feature mean/std normalisation
   (centered Welford) + tail masking in-place on ``(B, nf, F)``.

Returning ``mel.transpose(1, 2)`` matches NeMo's ``(B, F, nf)`` output shape and values
while letting ``ConformerEncoder``'s immediate ``transpose(1, 2)`` become a zero-copy
contiguous ``(B, nf, F)`` view for subsampling.
"""

from __future__ import annotations

import torch

from haas_asr.fast._util import next_pow2
from haas_asr.fast.stft import centered_window
from haas_asr.fast.weights import Sources

try:
    import triton
    import triton.language as tl
except ImportError:  # no CUDA build of PyTorch / Triton (e.g. macOS)
    triton = tl = None


if triton is not None:

    @triton.jit(do_not_specialize=("B", "L", "nf", "sxb"))
    def _prepare_frames_kernel(
        x_ptr,  # (B, L) float32
        len_ptr,  # (B,) int64
        win_ptr,  # (N_FFT,) float32 (centered)
        out_ptr,  # (padded_rows, N_FFT) float32
        B,
        L,
        nf,
        sxb,
        hop: tl.constexpr,
        preemph,
        HAS_PREEMPH: tl.constexpr,
        N_FFT: tl.constexpr,
    ):
        row = tl.program_id(0)
        k = tl.arange(0, N_FFT)
        out_row = out_ptr + row.to(tl.int64) * N_FFT + k
        total_rows = B * nf
        if row >= total_rows:
            tl.store(out_row, tl.zeros([N_FFT], dtype=tl.float32))
            return
        b = row // nf
        t = row - b * nf
        vlen = tl.load(len_ptr + b)
        vlen = tl.minimum(tl.maximum(vlen, 0), L)
        src = t.to(tl.int64) * hop - (N_FFT // 2) + k
        inb = (src >= 0) & (src < vlen)
        xb = x_ptr + b.to(tl.int64) * sxb
        cur = tl.load(xb + src, mask=inb, other=0.0)
        if HAS_PREEMPH:
            has_prev = inb & (src > 0)
            prev = tl.load(xb + src - 1, mask=has_prev, other=0.0)
            cur = cur - preemph * prev
        w = tl.load(win_ptr + k)
        val = tl.where(inb, cur * w, 0.0)
        tl.store(out_row, val)

    @triton.jit(do_not_specialize=("rows",))
    def _power_spec_kernel(
        spec_ptr,  # (rows, freq, 2) float32 (view_as_real of complex64)
        pow_ptr,  # (rows, freq) float32
        rows,
        FREQ: tl.constexpr,
        BF: tl.constexpr,
    ):
        row = tl.program_id(0)
        if row >= rows:
            return
        f = tl.arange(0, BF)
        fm = f < FREQ
        s_base = spec_ptr + row.to(tl.int64) * (2 * FREQ) + 2 * f
        re = tl.load(s_base, mask=fm, other=0.0)
        im = tl.load(s_base + 1, mask=fm, other=0.0)
        tl.store(pow_ptr + row.to(tl.int64) * FREQ + f, re * re + im * im, mask=fm)

    @triton.jit(do_not_specialize=("nf",))
    def _log_norm_kernel(
        mel_ptr,  # (B, nf, F) float32, updated in place
        seq_len_ptr,  # (B,) int64 valid frames
        nf,
        log_guard,
        eps,
        pad_value,
        F: tl.constexpr,
        BF: tl.constexpr,
        BT: tl.constexpr,
    ):
        b = tl.program_id(0)
        f = tl.arange(0, BF)
        fm = f < F
        vlen = tl.load(seq_len_ptr + b)
        vlen = tl.minimum(tl.maximum(vlen, 0), nf)
        base = mel_ptr + b.to(tl.int64) * (nf * F)

        if vlen < 2:
            # Match NeMo's normalize_batch + mask: valid frame 0 (when vlen == 1) gets 0.0,
            # padded frames [vlen..nf-1] get pad_value.
            z = tl.full([BT, BF], 0.0, dtype=tl.float32)
            pv = tl.full([BT, BF], pad_value, dtype=tl.float32)
            for t0 in range(0, nf, BT):
                ts = t0 + tl.arange(0, BT)
                m = (ts < nf)[:, None] & fm[None, :]
                val = tl.where((ts < vlen)[:, None], z, pv)
                tl.store(base + ts.to(tl.int64)[:, None] * F + f[None, :], val, mask=m)
            return

        # Centered two-pass over BT-frame tiles: computes log once, writes shifted log in place,
        # and accumulates sum & sum-of-squares centered at frame 0 for numerical stability.
        v0 = tl.log(tl.load(base + f, mask=fm, other=0.0) + log_guard)
        s1 = tl.zeros([BF], dtype=tl.float32)
        s2 = tl.zeros([BF], dtype=tl.float32)
        for t0 in range(0, vlen, BT):
            ts = t0 + tl.arange(0, BT)
            tm = ts < vlen
            m = tm[:, None] & fm[None, :]
            offs = base + ts.to(tl.int64)[:, None] * F + f[None, :]
            raw = tl.load(offs, mask=m, other=0.0)
            v = tl.where(m, tl.log(raw + log_guard) - v0[None, :], 0.0)
            tl.store(offs, v, mask=m)
            s1 += tl.sum(v, axis=0)
            s2 += tl.sum(v * v, axis=0)

        vf = vlen.to(tl.float32)
        mean = s1 / vf
        m2 = tl.maximum(s2 - s1 * mean, 0.0)
        inv_std = 1.0 / (tl.sqrt(m2 / (vf - 1.0)) + eps)

        for t0 in range(0, vlen, BT):
            ts = t0 + tl.arange(0, BT)
            tm = ts < vlen
            m = tm[:, None] & fm[None, :]
            offs = base + ts.to(tl.int64)[:, None] * F + f[None, :]
            v = tl.load(offs, mask=m, other=0.0)
            tl.store(offs, (v - mean[None, :]) * inv_std[None, :], mask=m)

        pv = tl.full([BT, BF], pad_value, dtype=tl.float32)
        for t0 in range(vlen, nf, BT):
            ts = t0 + tl.arange(0, BT)
            m = (ts < nf)[:, None] & fm[None, :]
            tl.store(base + ts.to(tl.int64)[:, None] * F + f[None, :], pv, mask=m)


def check(featurizer) -> str | None:
    """Why ``featurizer`` cannot use ``FusedFilterbank``, or None if it can."""
    if triton is None:
        return "triton is not installed"
    if featurizer is None or not hasattr(featurizer, "stft"):
        return "no NeMo featurizer"
    if getattr(featurizer, "exact_pad", True):
        return "exact_pad is enabled"
    if getattr(featurizer, "stft_pad_amount", None) is not None:
        return "non-default stft_pad_amount"
    n_fft = getattr(featurizer, "n_fft", 0)
    if n_fft < 2 or (n_fft & (n_fft - 1)):
        return f"n_fft={n_fft} must be a power of two"
    if getattr(featurizer, "mag_power", None) != 2.0:
        return f"mag_power={getattr(featurizer, 'mag_power', None)} != 2.0"
    if (
        not getattr(featurizer, "log", False)
        or getattr(featurizer, "log_zero_guard_type", None) != "add"
    ):
        return "only log with add zero-guard is supported"
    if getattr(featurizer, "normalize", None) != "per_feature":
        return f"normalize={getattr(featurizer, 'normalize', None)} != per_feature"
    if getattr(featurizer, "frame_splicing", 1) != 1:
        return "frame_splicing > 1"
    if getattr(featurizer, "window", None) is None or featurizer.window.device.type != "cuda":
        return "featurizer not on CUDA"
    if (
        getattr(featurizer, "fb", None) is None
        or featurizer.fb.ndim != 3
        or featurizer.fb.shape[0] != 1
    ):
        return "unexpected filterbank shape"
    return None


class FusedFilterbank:
    """Replaces NeMo ``FilterbankFeatures.forward`` for inference on CUDA."""

    def __init__(self, featurizer, quantum: int = 8192):
        why = check(featurizer)
        if why:
            raise ValueError(f"fused preprocessor: {why}")
        from nemo.collections.asr.parts.preprocessing import features

        self.f = featurizer
        self.q = quantum
        self.n_fft = int(featurizer.n_fft)
        self.hop = int(featurizer.hop_length)
        self.freq = self.n_fft // 2 + 1
        self.bf_freq = next_pow2(self.freq)
        self.n_mels = int(featurizer.fb.shape[1])
        self.bf_mels = next_pow2(self.n_mels)
        self.eps = float(features.CONSTANT)
        self.pad_value = float(getattr(featurizer, "pad_value", 0.0))
        self.log_guard = float(
            featurizer.log_zero_guard_value_fn(torch.empty(0, dtype=torch.float32))
        )
        self.sources = Sources([(featurizer, "window"), (featurizer, "fb")])
        self._device = None
        self.window = None
        self.fb_t = None
        self.signature = None
        self._prepare_device(featurizer.window.device)

    @torch.no_grad()
    def _prepare_device(self, device: torch.device) -> None:
        self.window = centered_window(self.f, device)
        self.fb_t = self.f.fb[0].to(device=device, dtype=torch.float32).t().contiguous()
        self._device = device
        self.signature = self.sources.signature()

    def refresh(self) -> None:
        """Remake the window and filterbank copies from the featurizer's now."""
        self._prepare_device(self._device or self.f.window.device)

    def warm(self, max_rows: int) -> int:
        """Make the FFT plans and GEMM shapes for every bucket up to ``max_rows``; returns
        how many."""
        if not self.q:
            return 0
        n = 0
        for r in range(self.q, max_rows + self.q, self.q):
            torch.fft.rfft(torch.zeros(r, self.n_fft, device=self._device), dim=-1)
            torch.mm(torch.zeros(r, self.freq, device=self._device), self.fb_t)
            n += 1
        return n

    def applies(self, x: torch.Tensor, linear_spec: bool) -> bool:
        return (
            not linear_spec
            and not self.f.training
            and x.is_cuda
            and x.dtype == torch.float32
            and not (torch.is_grad_enabled() and x.requires_grad)
            and self.f.pad_to == 0
        )

    def __call__(self, x: torch.Tensor, seq_len: torch.Tensor, linear_spec: bool = False):
        if not self.applies(x, linear_spec):
            return type(self.f).forward(self.f, x, seq_len, linear_spec=linear_spec)
        if self._device != x.device or self.sources.signature() != self.signature:
            self._prepare_device(x.device)
        x = x.contiguous()
        B, L = x.shape
        ln_time = seq_len.to(device=x.device, dtype=torch.int64).contiguous()
        out_len = torch.floor_divide(ln_time, self.hop)
        nf = 1 + L // self.hop
        rows = B * nf
        padded = -(-rows // self.q) * self.q if self.q else rows
        buf = torch.empty((padded, self.n_fft), dtype=torch.float32, device=x.device)
        preemph = float(self.f.preemph) if self.f.preemph is not None else 0.0
        _prepare_frames_kernel[(padded,)](
            x,
            ln_time,
            self.window,
            buf,
            B,
            L,
            nf,
            x.stride(0),
            hop=self.hop,
            preemph=preemph,
            HAS_PREEMPH=self.f.preemph is not None,
            N_FFT=self.n_fft,
            num_warps=4,
        )
        spec = torch.fft.rfft(buf, dim=-1)
        spec_r = torch.view_as_real(spec).contiguous()
        power = torch.empty((padded, self.freq), dtype=torch.float32, device=x.device)
        _power_spec_kernel[(padded,)](
            spec_r, power, padded, FREQ=self.freq, BF=self.bf_freq, num_warps=4
        )
        mel = torch.mm(power, self.fb_t)[:rows].view(B, nf, self.n_mels)
        _log_norm_kernel[(B,)](
            mel,
            out_len,
            nf,
            self.log_guard,
            self.eps,
            self.pad_value,
            F=self.n_mels,
            BF=self.bf_mels,
            BT=16,
            num_warps=4,
        )
        return mel.transpose(1, 2), out_len


def install(featurizer, quantum: int, max_rows: int) -> int:
    """Install ``FusedFilterbank`` on ``featurizer.forward`` and warm cuFFT plans."""
    fused = FusedFilterbank(featurizer, quantum)
    n = fused.warm(max_rows)
    featurizer.forward = fused
    featurizer._fused_filterbank = fused
    return n
