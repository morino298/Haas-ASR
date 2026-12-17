"""Inference forward for NeMo's ``ConformerConvolution`` (batch norm, GLU, SiLU, no cache;
full context or a streaming window).

Same math as NeMo:

    pw1 -> GLU -> zero padded frames -> depthwise conv (k) -> BatchNorm (running stats)
        -> SiLU -> pw2

kept in (batch, time, channel) layout, with the BatchNorm folded into the depthwise
weights and bias. Offline ``k=9`` symmetric convolutions on CUDA in bfloat16 with prefix
lengths (``valid_lens`` or unmasked) run a single sliding-window Triton kernel that reads
each ``pw1`` frame once, computes GLU once, applies the 9-tap depthwise conv in registers
with fp32 accumulation, and applies SiLU. Other shapes, dtypes, CPU calls, arbitrary masks,
or streaming windows (``reach``) run the shifted-sum PyTorch path that ``torch.compile``
fuses.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from haas_asr.fast._util import check_win_spec

try:
    import triton
    import triton.language as tl
    from torch.library import triton_op, wrap_triton
except ImportError:  # no CUDA build of PyTorch / Triton (e.g. macOS)
    triton = tl = triton_op = wrap_triton = None


if triton is not None:

    @triton.jit
    def _load_glu_vlen(pw1_b, t, vlen, C: tl.constexpr, sp_t, c, cm):
        valid = (t >= 0) & (t < vlen)
        m = valid & cm
        base = pw1_b + t.to(tl.int64) * sp_t + c
        a = tl.load(base, mask=m, other=0.0).to(tl.float32)
        b = tl.load(base + C, mask=m, other=0.0).to(tl.float32)
        h = (a * tl.sigmoid(b)).to(tl.bfloat16).to(tl.float32)
        return tl.where(valid, h, 0.0)

    @triton.jit
    def _glu_dwconv9_silu_kernel(
        pw1_ptr,
        wt_ptr,
        bf_ptr,
        vlen_ptr,
        win_ptr,
        out_ptr,
        T,
        sp_b,
        sp_t,
        so_b,
        so_t,
        C: tl.constexpr,
        BT: tl.constexpr,
        BC: tl.constexpr,
        HAS_VLEN: tl.constexpr,
        HAS_WINDOW: tl.constexpr,
    ):
        b = tl.program_id(0)
        tb = tl.program_id(1)
        cb = tl.program_id(2)
        t0 = tb * BT
        c = cb * BC + tl.arange(0, BC)
        cm = c < C

        vlen = tl.load(vlen_ptr + b) if HAS_VLEN else T
        if HAS_WINDOW:
            w_chunk = tl.load(win_ptr + 1)
            w_right = tl.load(win_ptr + 2)
            w_off = tl.load(win_ptr + 3)
        pw1_b = pw1_ptr + b.to(tl.int64) * sp_b
        out_b = out_ptr + b.to(tl.int64) * so_b

        w0 = tl.load(wt_ptr + 0 * C + c, mask=cm, other=0.0).to(tl.float32)
        w1 = tl.load(wt_ptr + 1 * C + c, mask=cm, other=0.0).to(tl.float32)
        w2 = tl.load(wt_ptr + 2 * C + c, mask=cm, other=0.0).to(tl.float32)
        w3 = tl.load(wt_ptr + 3 * C + c, mask=cm, other=0.0).to(tl.float32)
        w4 = tl.load(wt_ptr + 4 * C + c, mask=cm, other=0.0).to(tl.float32)
        w5 = tl.load(wt_ptr + 5 * C + c, mask=cm, other=0.0).to(tl.float32)
        w6 = tl.load(wt_ptr + 6 * C + c, mask=cm, other=0.0).to(tl.float32)
        w7 = tl.load(wt_ptr + 7 * C + c, mask=cm, other=0.0).to(tl.float32)
        w8 = tl.load(wt_ptr + 8 * C + c, mask=cm, other=0.0).to(tl.float32)
        bias = tl.load(bf_ptr + c, mask=cm, other=0.0).to(tl.float32)

        h0 = _load_glu_vlen(pw1_b, t0 - 4, vlen, C, sp_t, c, cm)
        h1 = _load_glu_vlen(pw1_b, t0 - 3, vlen, C, sp_t, c, cm)
        h2 = _load_glu_vlen(pw1_b, t0 - 2, vlen, C, sp_t, c, cm)
        h3 = _load_glu_vlen(pw1_b, t0 - 1, vlen, C, sp_t, c, cm)
        h4 = _load_glu_vlen(pw1_b, t0 + 0, vlen, C, sp_t, c, cm)
        h5 = _load_glu_vlen(pw1_b, t0 + 1, vlen, C, sp_t, c, cm)
        h6 = _load_glu_vlen(pw1_b, t0 + 2, vlen, C, sp_t, c, cm)
        h7 = _load_glu_vlen(pw1_b, t0 + 3, vlen, C, sp_t, c, cm)

        for dt in range(BT):
            t = t0 + dt
            if t < T:
                h8 = _load_glu_vlen(pw1_b, t + 4, vlen, C, sp_t, c, cm)
                y = bias
                y = tl.fma(h0, w0, y)
                y = tl.fma(h1, w1, y)
                y = tl.fma(h2, w2, y)
                y = tl.fma(h3, w3, y)
                y = tl.fma(h4, w4, y)
                if HAS_WINDOW:
                    c_start = ((t - w_off + w_chunk) // w_chunk - 1) * w_chunk + w_off
                    vis_end = c_start + w_chunk - 1 + w_right
                    if t + 1 <= vis_end:
                        y = tl.fma(h5, w5, y)
                    if t + 2 <= vis_end:
                        y = tl.fma(h6, w6, y)
                    if t + 3 <= vis_end:
                        y = tl.fma(h7, w7, y)
                    if t + 4 <= vis_end:
                        y = tl.fma(h8, w8, y)
                else:
                    y = tl.fma(h5, w5, y)
                    y = tl.fma(h6, w6, y)
                    y = tl.fma(h7, w7, y)
                    y = tl.fma(h8, w8, y)
                y = y * tl.sigmoid(y)
                tl.store(out_b + t.to(tl.int64) * so_t + c, y.to(tl.bfloat16), mask=cm)
                h0, h1, h2, h3, h4, h5, h6, h7 = h1, h2, h3, h4, h5, h6, h7, h8

    def _launch_glu_dwconv9_silu(
        pw1: torch.Tensor,
        wt: torch.Tensor,
        bf: torch.Tensor,
        valid_lens: torch.Tensor,
        has_vlen: bool,
        win_spec: torch.Tensor,
        has_window: bool,
    ) -> torch.Tensor:
        pw1 = pw1.contiguous()
        B, T, two_c = pw1.shape
        C = two_c // 2
        out = torch.empty((B, T, C), dtype=pw1.dtype, device=pw1.device)
        if has_vlen:
            valid_lens = valid_lens.contiguous()
        if has_window:
            check_win_spec(win_spec, pw1.device)
            win_spec = win_spec.contiguous()
        BT = 16
        BC = 512 if C >= 512 else 128
        nw = 4 if C >= 512 else 2
        grid = (B, triton.cdiv(T, BT), triton.cdiv(C, BC))
        wrap_triton(_glu_dwconv9_silu_kernel)[grid](
            pw1,
            wt,
            bf,
            valid_lens,
            win_spec,
            out,
            T,
            pw1.stride(0),
            pw1.stride(1),
            out.stride(0),
            out.stride(1),
            C=C,
            BT=BT,
            BC=BC,
            HAS_VLEN=has_vlen,
            HAS_WINDOW=has_window,
            num_warps=nw,
        )
        return out

    @triton_op("haas_asr_fast::glu_dwconv9_silu", mutates_args={})
    def _glu_dwconv9_silu(
        pw1: torch.Tensor,
        wt: torch.Tensor,
        bf: torch.Tensor,
        valid_lens: torch.Tensor,
        has_vlen: bool,
    ) -> torch.Tensor:
        return _launch_glu_dwconv9_silu(pw1, wt, bf, valid_lens, has_vlen, valid_lens, False)

    @triton_op("haas_asr_fast::glu_dwconv9_silu_win", mutates_args={})
    def _glu_dwconv9_silu_win(
        pw1: torch.Tensor,
        wt: torch.Tensor,
        bf: torch.Tensor,
        valid_lens: torch.Tensor,
        has_vlen: bool,
        win_spec: torch.Tensor,
    ) -> torch.Tensor:
        return _launch_glu_dwconv9_silu(pw1, wt, bf, valid_lens, has_vlen, win_spec, True)


def check(conv) -> str | None:
    """Why ``conv`` cannot take this forward, or None if it can."""
    if conv.norm_type != "batch_norm":
        return f"norm {conv.norm_type}"
    if conv.pointwise_activation != "glu_":
        return f"pointwise activation {conv.pointwise_activation}"
    if not (
        isinstance(conv.activation, torch.nn.SiLU) or type(conv.activation).__name__ == "Swish"
    ):
        return f"activation {type(conv.activation).__name__}"
    dw = conv.depthwise_conv
    if not hasattr(dw, "_left_padding") or dw.stride[0] != 1:
        return "depthwise conv is not NeMo's stride-1 CausalConv1D"
    return None


def fold(conv) -> None:
    """Make (or remake) the folded weights ``forward`` reads, kept on the module; call
    outside ``torch.compile``, under ``no_grad``."""
    bn = conv.batch_norm
    dw = conv.depthwise_conv
    w = dw.weight.float().squeeze(1)  # (C, k)
    b = dw.bias.float() if dw.bias is not None else torch.zeros(w.shape[0], device=w.device)
    s = bn.weight.float() / torch.sqrt(bn.running_var.float() + bn.eps)
    wt = (w * s[:, None]).to(dw.weight.dtype).t().contiguous()  # (k, C)
    bf = ((b - bn.running_mean.float()) * s + bn.bias.float()).to(dw.weight.dtype)
    w1 = conv.pointwise_conv1.weight.squeeze(-1).contiguous()  # (2C, C)
    w2 = conv.pointwise_conv2.weight.squeeze(-1).contiguous()  # (C, C)
    # NeMo's CausalConv1D pads itself (conv padding 0): left/right frames, k - 1 in all
    pad = (int(dw._left_padding), int(dw._right_padding))
    if sum(pad) != wt.shape[0] - 1:
        raise ValueError(f"depthwise padding {pad} for kernel {wt.shape[0]}")
    conv._fast_fold = (
        w1,
        conv.pointwise_conv1.bias,
        wt,
        bf,
        w2,
        conv.pointwise_conv2.bias,
        pad,
    )


def forward(
    conv,
    x: torch.Tensor,
    pad_mask: torch.Tensor | None,
    reach: torch.Tensor | None = None,
    valid_lens: torch.Tensor | None = None,
    win_spec: torch.Tensor | None = None,
) -> torch.Tensor:
    """``conv`` on ``x`` (B, T, D); ``pad_mask`` (B, T) True on padded frames; ``reach``
    (T,), for a streaming window: how many frames past itself each frame may read (None:
    full context); ``valid_lens`` (B,) int32 prefix lengths when ``pad_mask`` is a prefix
    padding mask (None otherwise); ``win_spec`` (4,) int32 ``[left, chunk, right, off]``
    for fused streaming Triton ``conv9``."""
    w1, b1, wt, bf, w2, b2, pad = conv._fast_fold
    pw1 = F.linear(x, w1, b1)
    if (
        triton is not None
        and reach is None
        and pw1.is_cuda
        and pw1.dtype == torch.bfloat16
        and wt.shape[0] == 9
        and pad == (4, 4)
        and (pad_mask is None or valid_lens is not None)
    ):
        has_vlen = valid_lens is not None
        vlen_t = valid_lens if has_vlen else pw1.new_empty((0,), dtype=torch.int32)
        if win_spec is not None:
            y = _glu_dwconv9_silu_win(pw1, wt, bf, vlen_t, has_vlen, win_spec)
        else:
            y = _glu_dwconv9_silu(pw1, wt, bf, vlen_t, has_vlen)
        return F.linear(y, w2, b2)
    if win_spec is not None:
        raise ValueError("win_spec requires the CUDA bfloat16 Triton conv9 path")
    h = F.glu(pw1, dim=-1)
    if pad_mask is not None:
        h = h.masked_fill(pad_mask.unsqueeze(-1), 0.0)
    T = h.shape[1]
    hp = F.pad(h, (0, 0, pad[0], pad[1]))
    y = hp[:, 0:T] * wt[0]
    for j in range(1, wt.shape[0]):
        term = hp[:, j : j + T] * wt[j]  # input t + j - pad[0] for output t
        if reach is not None and j > pad[0]:
            term = torch.where((reach >= j - pad[0])[None, :, None], term, 0.0)
        y = y + term
    return F.linear(F.silu(y + bf), w2, b2)
