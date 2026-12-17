"""Dynamic Blackwell MXFP8 (``BlockWise1x32`` E8M0 micro-scaling) for the Conformer stack.

On NVIDIA Blackwell (SM100+) GPUs with PyTorch's ``torch.nn.functional.scaled_mm``
``BlockWise1x32`` support, each 32-element block along the K dimension gets its own 8-bit
power-of-2 E8M0 scale stored directly in ``SWIZZLE_32_4_4`` (128x4) hardware tile layout.
Rowwise FP8 has one scale per row; MXFP8 scales every 32-element block of a row on its
own, so a row with a few large values keeps precision in its small ones. Like rowwise
FP8 it needs no calibration data, and it runs on Blackwell's micro-scaled Tensor Cores.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from haas_asr.fast import fp8
from haas_asr.fast._util import check_win_spec

_MXFP8_CACHE: dict[int, bool] = {}

try:
    import triton
    import triton.language as tl
    from torch.library import triton_op, wrap_triton
except ImportError:  # no CUDA build of PyTorch / Triton (e.g. macOS)
    triton = tl = triton_op = wrap_triton = None


def _swizzle_size(rows: int, k: int) -> int:
    return (-(-rows // 128) * 128) * (-(-(k // 32) // 4) * 4)


def _alloc_scales(rows: int, k: int, device: torch.device) -> torch.Tensor:
    return torch.empty(_swizzle_size(rows, k), dtype=torch.uint8, device=device)


if triton is not None:
    from haas_asr.fast.fp8 import _load_glu_bf16

    @triton.jit
    def _e8m0_quant_store_32(
        val_2d, row, out_ptr, sc_ptr, n_ct, D: tl.constexpr, NB: tl.constexpr, BNB: tl.constexpr
    ):
        """Quantize ``val_2d`` ``(BNB, 32)`` fp32 -> E4M3FN + ``SWIZZLE_32_4_4`` E8M0 scales."""
        b_idx = tl.arange(0, BNB)
        bm = b_idx < NB
        amax = tl.max(tl.abs(val_2d), axis=1)  # (BNB,)
        s_raw = tl.maximum(amax * (1.0 / 448.0), 1e-38).to(tl.float32)
        bits = s_raw.to(tl.int32, bitcast=True)
        exp_i32 = tl.minimum(tl.maximum((bits + 0x007FFFFF) >> 23, 1), 254)
        scale_f32 = (exp_i32 << 23).to(tl.float32, bitcast=True)
        q = tl.clamp(val_2d / scale_f32[:, None], -448.0, 448.0).to(tl.float32).to(tl.float8e4nv)

        e_idx = tl.arange(0, 32)[None, :]
        tl.store(out_ptr + row * D + b_idx[:, None] * 32 + e_idx, q, mask=bm[:, None])

        rt = row // 128
        r_in = row % 128
        r_sub = r_in % 32
        r_grp = r_in // 32
        ct = b_idx // 4
        c_in = b_idx % 4
        sc_off = (rt * n_ct + ct).to(tl.int64) * 512 + r_sub * 16 + r_grp * 4 + c_in
        exp_u8 = tl.where(bm, exp_i32.to(tl.uint8), 127)
        tl.store(sc_ptr + sc_off, exp_u8, mask=b_idx < (n_ct * 4))

    @triton.jit
    def _ln_mxfp8_kernel(
        x_ptr,
        w_ptr,
        b_ptr,
        y_ptr,
        sc_ptr,
        M,
        n_ct,
        eps: tl.constexpr,
        D: tl.constexpr,
        NB: tl.constexpr,
        BNB: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        if row >= M:
            return
        b_idx = tl.arange(0, BNB)[:, None]
        bm = b_idx < NB
        d = b_idx * 32 + tl.arange(0, 32)[None, :]
        x = tl.load(x_ptr + row * D + d, mask=bm, other=0.0).to(tl.float32)
        mean = tl.sum(x) / D
        diff = tl.where(bm, x - mean, 0.0)
        rstd = tl.rsqrt(tl.sum(diff * diff) / D + eps)
        w = tl.load(w_ptr + d, mask=bm, other=0.0).to(tl.float32)
        b = tl.load(b_ptr + d, mask=bm, other=0.0).to(tl.float32)
        y = tl.where(bm, (diff * rstd) * w + b, 0.0)
        _e8m0_quant_store_32(y, row, y_ptr, sc_ptr, n_ct, D=D, NB=NB, BNB=BNB)

    @triton.jit
    def _add_ln_mxfp8_kernel(
        x_ptr,
        res_ptr,
        w_ptr,
        b_ptr,
        r_out_ptr,
        y_ptr,
        sc_ptr,
        M,
        n_ct,
        scale: tl.constexpr,
        eps: tl.constexpr,
        D: tl.constexpr,
        NB: tl.constexpr,
        BNB: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        if row >= M:
            return
        b_idx = tl.arange(0, BNB)[:, None]
        bm = b_idx < NB
        d = b_idx * 32 + tl.arange(0, 32)[None, :]
        off = row * D + d
        x = tl.load(x_ptr + off, mask=bm, other=0.0).to(tl.float32)
        res = tl.load(res_ptr + off, mask=bm, other=0.0).to(tl.float32)
        r = (x + res * scale).to(tl.bfloat16)
        tl.store(r_out_ptr + off, r, mask=bm)
        rf = tl.where(bm, r.to(tl.float32), 0.0)
        mean = tl.sum(rf) / D
        diff = tl.where(bm, rf - mean, 0.0)
        rstd = tl.rsqrt(tl.sum(diff * diff) / D + eps)
        w = tl.load(w_ptr + d, mask=bm, other=0.0).to(tl.float32)
        b = tl.load(b_ptr + d, mask=bm, other=0.0).to(tl.float32)
        y = tl.where(bm, (diff * rstd) * w + b, 0.0)
        _e8m0_quant_store_32(y, row, y_ptr, sc_ptr, n_ct, D=D, NB=NB, BNB=BNB)

    @triton.jit
    def _add_dbl_ln_mxfp8_kernel(
        x_ptr,
        res_ptr,
        w1_ptr,
        b1_ptr,
        w2_ptr,
        b2_ptr,
        xn_ptr,
        y_ptr,
        sc_ptr,
        M,
        n_ct,
        scale: tl.constexpr,
        eps1: tl.constexpr,
        eps2: tl.constexpr,
        D: tl.constexpr,
        NB: tl.constexpr,
        BNB: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        if row >= M:
            return
        b_idx = tl.arange(0, BNB)[:, None]
        bm = b_idx < NB
        d = b_idx * 32 + tl.arange(0, 32)[None, :]
        off = row * D + d
        x = tl.load(x_ptr + off, mask=bm, other=0.0).to(tl.float32)
        res = tl.load(res_ptr + off, mask=bm, other=0.0).to(tl.float32)
        r = tl.where(bm, (x + res * scale).to(tl.bfloat16).to(tl.float32), 0.0)
        mean1 = tl.sum(r) / D
        diff1 = tl.where(bm, r - mean1, 0.0)
        rstd1 = tl.rsqrt(tl.sum(diff1 * diff1) / D + eps1)
        w1 = tl.load(w1_ptr + d, mask=bm, other=0.0).to(tl.float32)
        b1 = tl.load(b1_ptr + d, mask=bm, other=0.0).to(tl.float32)
        xn = ((diff1 * rstd1) * w1 + b1).to(tl.bfloat16)
        tl.store(xn_ptr + off, xn, mask=bm)
        xf = tl.where(bm, xn.to(tl.float32), 0.0)
        mean2 = tl.sum(xf) / D
        diff2 = tl.where(bm, xf - mean2, 0.0)
        rstd2 = tl.rsqrt(tl.sum(diff2 * diff2) / D + eps2)
        w2 = tl.load(w2_ptr + d, mask=bm, other=0.0).to(tl.float32)
        b2 = tl.load(b2_ptr + d, mask=bm, other=0.0).to(tl.float32)
        y = tl.where(bm, (diff2 * rstd2) * w2 + b2, 0.0)
        _e8m0_quant_store_32(y, row, y_ptr, sc_ptr, n_ct, D=D, NB=NB, BNB=BNB)

    @triton.jit
    def _silu_mxfp8_kernel(
        x_ptr, y_ptr, sc_ptr, M, n_ct, D: tl.constexpr, NB: tl.constexpr, BNB: tl.constexpr
    ):
        row = tl.program_id(0).to(tl.int64)
        if row >= M:
            return
        b_idx = tl.arange(0, BNB)[:, None]
        bm = b_idx < NB
        d = b_idx * 32 + tl.arange(0, 32)[None, :]
        x = tl.load(x_ptr + row * D + d, mask=bm, other=0.0).to(tl.float32)
        y = tl.where(bm, x * tl.sigmoid(x), 0.0)
        _e8m0_quant_store_32(y, row, y_ptr, sc_ptr, n_ct, D=D, NB=NB, BNB=BNB)

    @triton.jit
    def _quant_mxfp8_kernel(
        x_ptr, y_ptr, sc_ptr, M, n_ct, D: tl.constexpr, NB: tl.constexpr, BNB: tl.constexpr
    ):
        row = tl.program_id(0).to(tl.int64)
        if row >= M:
            return
        b_idx = tl.arange(0, BNB)[:, None]
        bm = b_idx < NB
        d = b_idx * 32 + tl.arange(0, 32)[None, :]
        x = tl.load(x_ptr + row * D + d, mask=bm, other=0.0).to(tl.float32)
        _e8m0_quant_store_32(x, row, y_ptr, sc_ptr, n_ct, D=D, NB=NB, BNB=BNB)

    @triton.jit
    def _glu_dwconv9_silu_mxfp8_kernel(
        pw1_ptr,
        wt_ptr,
        bf_ptr,
        vlen_ptr,
        win_ptr,
        out_ptr,
        sc_ptr,
        T,
        sp_b,
        sp_t,
        n_ct,
        C: tl.constexpr,
        NB: tl.constexpr,
        BNB: tl.constexpr,
        BT: tl.constexpr,
        HAS_VLEN: tl.constexpr,
        HAS_WINDOW: tl.constexpr,
    ):
        """Fused GLU + k=9 depthwise conv + folded BN + SiLU + MXFP8 E8M0 swizzled quant."""
        b = tl.program_id(0).to(tl.int64)
        tb = tl.program_id(1)
        t0 = tb * BT
        b_idx = tl.arange(0, BNB)[:, None]
        bm = b_idx < NB
        c = b_idx * 32 + tl.arange(0, 32)[None, :]

        vlen = tl.load(vlen_ptr + b) if HAS_VLEN else T
        if HAS_WINDOW:
            w_chunk = tl.load(win_ptr + 1)
            w_right = tl.load(win_ptr + 2)
            w_off = tl.load(win_ptr + 3)
        pw1_b = pw1_ptr + b * sp_b

        w0 = tl.load(wt_ptr + 0 * C + c, mask=bm, other=0.0)
        w1 = tl.load(wt_ptr + 1 * C + c, mask=bm, other=0.0)
        w2 = tl.load(wt_ptr + 2 * C + c, mask=bm, other=0.0)
        w3 = tl.load(wt_ptr + 3 * C + c, mask=bm, other=0.0)
        w4 = tl.load(wt_ptr + 4 * C + c, mask=bm, other=0.0)
        w5 = tl.load(wt_ptr + 5 * C + c, mask=bm, other=0.0)
        w6 = tl.load(wt_ptr + 6 * C + c, mask=bm, other=0.0)
        w7 = tl.load(wt_ptr + 7 * C + c, mask=bm, other=0.0)
        w8 = tl.load(wt_ptr + 8 * C + c, mask=bm, other=0.0)
        bias = tl.load(bf_ptr + c, mask=bm, other=0.0).to(tl.float32)

        h0 = _load_glu_bf16(pw1_b, t0 - 4, vlen, C, sp_t, c, bm)
        h1 = _load_glu_bf16(pw1_b, t0 - 3, vlen, C, sp_t, c, bm)
        h2 = _load_glu_bf16(pw1_b, t0 - 2, vlen, C, sp_t, c, bm)
        h3 = _load_glu_bf16(pw1_b, t0 - 1, vlen, C, sp_t, c, bm)
        h4 = _load_glu_bf16(pw1_b, t0 + 0, vlen, C, sp_t, c, bm)
        h5 = _load_glu_bf16(pw1_b, t0 + 1, vlen, C, sp_t, c, bm)
        h6 = _load_glu_bf16(pw1_b, t0 + 2, vlen, C, sp_t, c, bm)
        h7 = _load_glu_bf16(pw1_b, t0 + 3, vlen, C, sp_t, c, bm)

        for dt in range(BT):
            t = t0 + dt
            if t < T:
                h8 = _load_glu_bf16(pw1_b, t + 4, vlen, C, sp_t, c, bm)
                y = bias
                y = tl.fma(h0.to(tl.float32), w0.to(tl.float32), y)
                y = tl.fma(h1.to(tl.float32), w1.to(tl.float32), y)
                y = tl.fma(h2.to(tl.float32), w2.to(tl.float32), y)
                y = tl.fma(h3.to(tl.float32), w3.to(tl.float32), y)
                y = tl.fma(h4.to(tl.float32), w4.to(tl.float32), y)
                if HAS_WINDOW:
                    c_start = ((t - w_off + w_chunk) // w_chunk - 1) * w_chunk + w_off
                    vis_end = c_start + w_chunk - 1 + w_right
                    if t + 1 <= vis_end:
                        y = tl.fma(h5.to(tl.float32), w5.to(tl.float32), y)
                    if t + 2 <= vis_end:
                        y = tl.fma(h6.to(tl.float32), w6.to(tl.float32), y)
                    if t + 3 <= vis_end:
                        y = tl.fma(h7.to(tl.float32), w7.to(tl.float32), y)
                    if t + 4 <= vis_end:
                        y = tl.fma(h8.to(tl.float32), w8.to(tl.float32), y)
                else:
                    y = tl.fma(h5.to(tl.float32), w5.to(tl.float32), y)
                    y = tl.fma(h6.to(tl.float32), w6.to(tl.float32), y)
                    y = tl.fma(h7.to(tl.float32), w7.to(tl.float32), y)
                    y = tl.fma(h8.to(tl.float32), w8.to(tl.float32), y)
                y = tl.where(bm, y * tl.sigmoid(y), 0.0)
                row = b * T + t
                _e8m0_quant_store_32(y, row, out_ptr, sc_ptr, n_ct, D=C, NB=NB, BNB=BNB)
                h0, h1, h2, h3, h4, h5, h6, h7 = h1, h2, h3, h4, h5, h6, h7, h8

    @triton_op("haas_asr_fast::ln_mxfp8", mutates_args={})
    def _ln_mxfp8(
        x: torch.Tensor, w: torch.Tensor, b: torch.Tensor, eps: float
    ) -> tuple[torch.Tensor, torch.Tensor]:
        x = x.contiguous()
        D = x.shape[-1]
        M = x.numel() // D
        NB = D // 32
        n_ct = -(-NB // 4)
        y = torch.empty((M, D), dtype=torch.float8_e4m3fn, device=x.device)
        sc = _alloc_scales(M, D, x.device)
        wrap_triton(_ln_mxfp8_kernel)[(M,)](
            x, w, b, y, sc, M, n_ct, eps=eps, D=D, NB=NB, BNB=fp8.next_pow2(n_ct * 4), num_warps=4
        )
        return y, sc

    @triton_op("haas_asr_fast::add_ln_mxfp8", mutates_args={})
    def _add_ln_mxfp8(
        x: torch.Tensor,
        res: torch.Tensor,
        w: torch.Tensor,
        b: torch.Tensor,
        scale: float,
        eps: float,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x = x.contiguous()
        res = res.contiguous()
        D = x.shape[-1]
        M = x.numel() // D
        NB = D // 32
        n_ct = -(-NB // 4)
        r_out = torch.empty_like(x)
        y = torch.empty((M, D), dtype=torch.float8_e4m3fn, device=x.device)
        sc = _alloc_scales(M, D, x.device)
        wrap_triton(_add_ln_mxfp8_kernel)[(M,)](
            x,
            res,
            w,
            b,
            r_out,
            y,
            sc,
            M,
            n_ct,
            scale=scale,
            eps=eps,
            D=D,
            NB=NB,
            BNB=fp8.next_pow2(n_ct * 4),
            num_warps=4,
        )
        return r_out, y, sc

    @triton_op("haas_asr_fast::add_dbl_ln_mxfp8", mutates_args={})
    def _add_dbl_ln_mxfp8(
        x: torch.Tensor,
        res: torch.Tensor,
        w1: torch.Tensor,
        b1: torch.Tensor,
        w2: torch.Tensor,
        b2: torch.Tensor,
        scale: float,
        eps1: float,
        eps2: float,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x = x.contiguous()
        res = res.contiguous()
        D = x.shape[-1]
        M = x.numel() // D
        NB = D // 32
        n_ct = -(-NB // 4)
        xn = torch.empty_like(x)
        y = torch.empty((M, D), dtype=torch.float8_e4m3fn, device=x.device)
        sc = _alloc_scales(M, D, x.device)
        wrap_triton(_add_dbl_ln_mxfp8_kernel)[(M,)](
            x,
            res,
            w1,
            b1,
            w2,
            b2,
            xn,
            y,
            sc,
            M,
            n_ct,
            scale=scale,
            eps1=eps1,
            eps2=eps2,
            D=D,
            NB=NB,
            BNB=fp8.next_pow2(n_ct * 4),
            num_warps=4,
        )
        return xn, y, sc

    @triton_op("haas_asr_fast::silu_mxfp8", mutates_args={})
    def _silu_mxfp8(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = x.contiguous()
        D = x.shape[-1]
        M = x.numel() // D
        NB = D // 32
        n_ct = -(-NB // 4)
        y = torch.empty((M, D), dtype=torch.float8_e4m3fn, device=x.device)
        sc = _alloc_scales(M, D, x.device)
        wrap_triton(_silu_mxfp8_kernel)[(M,)](
            x, y, sc, M, n_ct, D=D, NB=NB, BNB=fp8.next_pow2(n_ct * 4), num_warps=4
        )
        return y, sc

    @triton_op("haas_asr_fast::quant_mxfp8", mutates_args={})
    def _quant_mxfp8(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = x.contiguous()
        D = x.shape[-1]
        M = x.numel() // D
        NB = D // 32
        n_ct = -(-NB // 4)
        y = torch.empty((M, D), dtype=torch.float8_e4m3fn, device=x.device)
        sc = _alloc_scales(M, D, x.device)
        wrap_triton(_quant_mxfp8_kernel)[(M,)](
            x, y, sc, M, n_ct, D=D, NB=NB, BNB=fp8.next_pow2(n_ct * 4), num_warps=4
        )
        return y, sc

    def _launch_glu_dwconv9_silu_mxfp8(
        pw1: torch.Tensor,
        wt: torch.Tensor,
        bf: torch.Tensor,
        valid_lens: torch.Tensor,
        has_vlen: bool,
        win_spec: torch.Tensor,
        has_window: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        pw1 = pw1.contiguous()
        B, T, two_c = pw1.shape
        C = two_c // 2
        NB = C // 32
        n_ct = -(-NB // 4)
        out = torch.empty((B * T, C), dtype=torch.float8_e4m3fn, device=pw1.device)
        sc = _alloc_scales(B * T, C, pw1.device)
        if has_vlen:
            valid_lens = valid_lens.contiguous()
        if has_window:
            check_win_spec(win_spec, pw1.device)
            win_spec = win_spec.contiguous()
        BT = 16
        grid = (B, triton.cdiv(T, BT))
        wrap_triton(_glu_dwconv9_silu_mxfp8_kernel)[grid](
            pw1,
            wt,
            bf,
            valid_lens,
            win_spec,
            out,
            sc,
            T,
            pw1.stride(0),
            pw1.stride(1),
            n_ct,
            C=C,
            NB=NB,
            BNB=fp8.next_pow2(n_ct * 4),
            BT=BT,
            HAS_VLEN=has_vlen,
            HAS_WINDOW=has_window,
            num_warps=4,
        )
        return out, sc

    @triton_op("haas_asr_fast::glu_dwconv9_silu_mxfp8", mutates_args={})
    def _glu_dwconv9_silu_mxfp8(
        pw1: torch.Tensor,
        wt: torch.Tensor,
        bf: torch.Tensor,
        valid_lens: torch.Tensor,
        has_vlen: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return _launch_glu_dwconv9_silu_mxfp8(pw1, wt, bf, valid_lens, has_vlen, valid_lens, False)

    @triton_op("haas_asr_fast::glu_dwconv9_silu_mxfp8_win", mutates_args={})
    def _glu_dwconv9_silu_mxfp8_win(
        pw1: torch.Tensor,
        wt: torch.Tensor,
        bf: torch.Tensor,
        valid_lens: torch.Tensor,
        has_vlen: bool,
        win_spec: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return _launch_glu_dwconv9_silu_mxfp8(pw1, wt, bf, valid_lens, has_vlen, win_spec, True)


def quantize_weight(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Static ``BlockWise1x32`` E8M0 MXFP8 weight quantization ->
    ``(w_fp8.t(), swizzled_scales)``."""
    N, K = w.shape
    if K % 32 != 0:
        raise ValueError(f"MXFP8 weight K={K} must be divisible by 32")
    num_kb = K // 32
    wf = w.float().reshape(N, num_kb, 32)
    amax = wf.abs().amax(dim=-1)
    s_raw = (amax * (1.0 / 448.0)).clamp(min=1e-38)
    bits = s_raw.view(torch.int32)
    exp = ((bits + 0x007FFFFF) >> 23).clamp(1, 254).to(torch.uint8)
    scale_f32 = (exp.to(torch.int32) << 23).view(torch.float32)
    q = (wf / scale_f32.unsqueeze(-1)).clamp(-448.0, 448.0).reshape(N, K).to(torch.float8_e4m3fn)

    n_rt = -(-N // 128)
    n_ct = -(-num_kb // 4)
    padded = torch.full((n_rt * 128, n_ct * 4), 127, dtype=torch.uint8, device=w.device)
    padded[:N, :num_kb] = exp
    swizzled = (
        padded.view(n_rt, 4, 32, n_ct, 4)
        .permute(0, 3, 2, 1, 4)
        .contiguous()
        .view(-1)
        .view(torch.float8_e8m0fnu)
    )
    return q.t(), swizzled


def probe_mxfp8(device: torch.device) -> bool:
    """Whether ``torch.nn.functional.scaled_mm`` supports ``BlockWise1x32`` MXFP8 on ``device``."""
    idx = device.index if device.index is not None else torch.cuda.current_device()
    if idx in _MXFP8_CACHE:
        return _MXFP8_CACHE[idx]
    ok = False
    if (
        hasattr(torch, "float8_e8m0fnu")
        and hasattr(F, "scaled_mm")
        and hasattr(F, "ScalingType")
        and hasattr(F, "SwizzleType")
        and torch.cuda.get_device_capability(device) >= (10, 0)
    ):
        try:
            a = torch.zeros((16, 128), dtype=torch.float8_e4m3fn, device=device)
            b = torch.zeros((128, 128), dtype=torch.float8_e4m3fn, device=device).t()
            sa = torch.full((_swizzle_size(16, 128),), 127, dtype=torch.uint8, device=device).view(
                torch.float8_e8m0fnu
            )
            sb = torch.full((_swizzle_size(128, 128),), 127, dtype=torch.uint8, device=device).view(
                torch.float8_e8m0fnu
            )
            bias = torch.zeros(128, dtype=torch.bfloat16, device=device)
            F.scaled_mm(
                a,
                b,
                scale_a=sa,
                scale_recipe_a=F.ScalingType.BlockWise1x32,
                scale_b=sb,
                scale_recipe_b=F.ScalingType.BlockWise1x32,
                swizzle_a=F.SwizzleType.SWIZZLE_32_4_4,
                swizzle_b=F.SwizzleType.SWIZZLE_32_4_4,
                bias=bias,
                output_dtype=torch.bfloat16,
            )
            ok = True
        except Exception:  # noqa: BLE001
            ok = False
    _MXFP8_CACHE[idx] = ok
    return ok


def check(encoder) -> str | None:
    """Why ``encoder`` cannot run its Conformer stack in Blackwell MXFP8, or None."""
    if not hasattr(torch, "float8_e8m0fnu") or not hasattr(F, "scaled_mm"):
        return "PyTorch lacks float8_e8m0fnu / torch.nn.functional.scaled_mm"
    why = fp8.check_quant_encoder(encoder, min_cap=(10, 0), width_align=32, label="MXFP8")
    if why:
        return why
    dev = next(encoder.layers[0].parameters()).device
    if not probe_mxfp8(dev):
        return "BlockWise1x32 MXFP8 scaled_mm is not supported on this GPU/PyTorch build"
    return None


def derive(layer) -> None:
    """Quantize ``layer``'s 8 linear weights statically to ``BlockWise1x32`` MXFP8."""
    layer._fast_mxfp8 = {
        k: (*quantize_weight(w), b) for k, (w, b) in fp8.layer_linear_specs(layer).items()
    }


def _mm(x_fp8: torch.Tensor, x_sc_u8: torch.Tensor, entry: tuple) -> torch.Tensor:
    w_t, w_sc, bias = entry
    return F.scaled_mm(
        x_fp8,
        w_t,
        scale_a=x_sc_u8.view(torch.float8_e8m0fnu),
        scale_recipe_a=F.ScalingType.BlockWise1x32,
        scale_b=w_sc,
        scale_recipe_b=F.ScalingType.BlockWise1x32,
        swizzle_a=F.SwizzleType.SWIZZLE_32_4_4,
        swizzle_b=F.SwizzleType.SWIZZLE_32_4_4,
        bias=bias,
        output_dtype=torch.bfloat16,
    )


def stack_forward(
    layers,
    x: torch.Tensor,
    pos_emb: torch.Tensor,
    valid_lens: torch.Tensor,
    has_vlen: bool,
    *,
    win_spec: torch.Tensor | None = None,
) -> torch.Tensor:
    """Run all ``layers`` in dynamic Blackwell MXFP8 via ``fp8.stack_forward``."""
    ops = (
        _ln_mxfp8,
        _add_ln_mxfp8,
        _add_dbl_ln_mxfp8,
        _silu_mxfp8,
        _quant_mxfp8,
        _glu_dwconv9_silu_mxfp8,
        _glu_dwconv9_silu_mxfp8_win,
        _mm,
        "_fast_mxfp8",
    )
    return fp8.stack_forward(layers, x, pos_emb, valid_lens, has_vlen, ops=ops, win_spec=win_spec)
