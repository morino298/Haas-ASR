"""NeMo's STFT with the FFT's row count rounded up to a few fixed sizes.

The windowed frames go into a buffer whose rows are rounded up to a multiple of
``quantum``, so cuFFT reuses a few plans made by ``warm`` instead of making one for
every new row count. The output is that of ``torch.stft`` with NeMo's settings
(``center=True``, constant padding).
"""

import torch
import torch.nn.functional as F


def centered_window(featurizer, device: torch.device) -> torch.Tensor:
    """Centre ``featurizer.window`` inside an ``n_fft``-wide float32 buffer, matching
    ``torch.stft(..., center=True)``."""
    n_fft = int(featurizer.n_fft)
    w = featurizer.window.to(device=device, dtype=torch.float32)
    left = (n_fft - w.numel()) // 2
    out = torch.zeros(n_fft, dtype=torch.float32, device=device)
    out[left : left + w.numel()] = w
    return out


class BucketStft:
    """Replaces a NeMo ``FilterbankFeatures``'s ``stft`` (``center=True`` only)."""

    def __init__(self, featurizer, quantum: int = 8192):
        if featurizer.exact_pad:
            raise ValueError("BucketStft does only center=True (exact_pad False)")
        self.f = featurizer
        self.n_fft, self.hop = featurizer.n_fft, featurizer.hop_length
        self.q = quantum
        self.window = centered_window(featurizer, featurizer.window.device)

    def warm(self, max_rows: int) -> int:
        """Make the FFT plans for every bucket up to ``max_rows``; returns how many."""
        n = 0
        for r in range(self.q, max_rows + self.q, self.q):
            torch.fft.rfft(torch.zeros(r, self.n_fft, device=self.window.device), dim=-1)
            n += 1
        return n

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        if torch.is_grad_enabled() and x.requires_grad:  # a use_grads featurizer: NeMo's own
            return type(self.f).stft(self.f, x)
        if self.window.device != x.device:  # the featurizer moved (NeMo moves its window per call)
            self.window = centered_window(self.f, x.device)
        B, L = x.shape
        pad = self.n_fft // 2
        xp = F.pad(x.view(1, B, L), (pad, pad), mode="constant").view(B, L + 2 * pad)
        nf = 1 + (L + 2 * pad - self.n_fft) // self.hop
        frames = xp.as_strided(
            (B, nf, self.n_fft), (xp.stride(0), self.hop * xp.stride(1), xp.stride(1))
        )
        rows = B * nf
        padded = -(-rows // self.q) * self.q
        buf = torch.empty(padded, self.n_fft, dtype=torch.float, device=x.device)
        torch.mul(frames, self.window, out=buf[:rows].view(B, nf, self.n_fft))
        buf[rows:].zero_()
        spec = torch.fft.rfft(buf, dim=-1)
        return spec[:rows].view(B, nf, self.n_fft // 2 + 1).transpose(1, 2)


def install(featurizer, quantum: int, max_rows: int) -> int:
    """``featurizer.stft`` -> ``BucketStft``, with plans made up to ``max_rows`` rows;
    returns how many plans were made."""
    bs = BucketStft(featurizer, quantum)
    n = bs.warm(max_rows)
    featurizer.stft = bs
    return n
