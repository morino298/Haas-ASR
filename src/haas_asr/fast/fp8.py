"""Dynamic rowwise FP8 execution for the Conformer encoder stack (SM89+ NVIDIA GPUs).

Quantizes each linear layer's weights statically per output channel (``E4M3FN`` with fp32
column scales, requiring zero calibration data) and quantizes activations dynamically per
token row inside fused Triton LayerNorm / residual-add+LayerNorm / SiLU / conv-epilogue
kernels before calling ``torch._scaled_mm(..., out_dtype=torch.bfloat16)``.

Every kernel is registered via ``@torch.library.triton_op`` so both
``torch.compile(dynamic=True)`` and ``torch.export`` / AOTInductor lower the entire
Conformer stack into a single dynamic-shape graph with zero graph breaks.
"""

from __future__ import annotations

import math

import torch

from haas_asr.fast import attention, conv
from haas_asr.fast._util import ENCODER_NOT_ON_CUDA, NO_TRITON, check_win_spec, next_pow2

FP8_MAX = 448.0  # torch.finfo(torch.float8_e4m3fn).max
_ROWWISE_FP8_CACHE: dict[int, tuple[bool, int]] = {}

try:
    import triton
    import triton.language as tl
    from torch.library import triton_op, wrap_triton
except ImportError:  # no CUDA build of PyTorch / Triton (e.g. macOS)
    triton = tl = triton_op = wrap_triton = None


if triton is not None:

    @triton.jit
    def _ln_fp8_kernel(
        x_ptr,
        w_ptr,
        b_ptr,
        y_fp8_ptr,
        sc_ptr,
        M,
        eps: tl.constexpr,
        D: tl.constexpr,
        BD: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        if row >= M:
            return
        d = tl.arange(0, BD)
        dm = d < D
        off = row * D + d
        x = tl.load(x_ptr + off, mask=dm, other=0.0).to(tl.float32)
        mean = tl.sum(x, axis=0) / D
        diff = tl.where(dm, x - mean, 0.0)
        rstd = tl.rsqrt(tl.sum(diff * diff, axis=0) / D + eps)
        w = tl.load(w_ptr + d, mask=dm, other=0.0).to(tl.float32)
        b = tl.load(b_ptr + d, mask=dm, other=0.0).to(tl.float32)
        y = ((diff * rstd) * w + b).to(tl.float32)
        amax = tl.max(tl.where(dm, tl.abs(y), 0.0), axis=0)
        sc = tl.maximum(amax * (1.0 / 448.0), 1e-12).to(tl.float32)
        q = tl.clamp(y / sc, -448.0, 448.0).to(tl.float32).to(tl.float8e4nv)
        tl.store(y_fp8_ptr + off, q, mask=dm)
        tl.store(sc_ptr + row, sc)

    @triton.jit
    def _add_ln_fp8_kernel(
        x_ptr,
        res_ptr,
        w_ptr,
        b_ptr,
        r_out_ptr,
        y_fp8_ptr,
        sc_ptr,
        M,
        scale: tl.constexpr,
        eps: tl.constexpr,
        D: tl.constexpr,
        BD: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        if row >= M:
            return
        d = tl.arange(0, BD)
        dm = d < D
        off = row * D + d
        x = tl.load(x_ptr + off, mask=dm, other=0.0).to(tl.float32)
        res = tl.load(res_ptr + off, mask=dm, other=0.0).to(tl.float32)
        r = (x + res * scale).to(tl.bfloat16)
        tl.store(r_out_ptr + off, r, mask=dm)
        rf = r.to(tl.float32)
        mean = tl.sum(rf, axis=0) / D
        diff = tl.where(dm, rf - mean, 0.0)
        rstd = tl.rsqrt(tl.sum(diff * diff, axis=0) / D + eps)
        w = tl.load(w_ptr + d, mask=dm, other=0.0).to(tl.float32)
        b = tl.load(b_ptr + d, mask=dm, other=0.0).to(tl.float32)
        y = ((diff * rstd) * w + b).to(tl.float32)
        amax = tl.max(tl.where(dm, tl.abs(y), 0.0), axis=0)
        sc = tl.maximum(amax * (1.0 / 448.0), 1e-12).to(tl.float32)
        q = tl.clamp(y / sc, -448.0, 448.0).to(tl.float32).to(tl.float8e4nv)
        tl.store(y_fp8_ptr + off, q, mask=dm)
        tl.store(sc_ptr + row, sc)

    @triton.jit
    def _add_dbl_ln_fp8_kernel(
        x_ptr,
        res_ptr,
        w1_ptr,
        b1_ptr,
        w2_ptr,
        b2_ptr,
        x_next_ptr,
        y_fp8_ptr,
        sc_ptr,
        M,
        scale: tl.constexpr,
        eps1: tl.constexpr,
        eps2: tl.constexpr,
        D: tl.constexpr,
        BD: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        if row >= M:
            return
        d = tl.arange(0, BD)
        dm = d < D
        off = row * D + d
        x = tl.load(x_ptr + off, mask=dm, other=0.0).to(tl.float32)
        res = tl.load(res_ptr + off, mask=dm, other=0.0).to(tl.float32)
        r = (x + res * scale).to(tl.bfloat16).to(tl.float32)
        mean1 = tl.sum(r, axis=0) / D
        diff1 = tl.where(dm, r - mean1, 0.0)
        rstd1 = tl.rsqrt(tl.sum(diff1 * diff1, axis=0) / D + eps1)
        w1 = tl.load(w1_ptr + d, mask=dm, other=0.0).to(tl.float32)
        b1 = tl.load(b1_ptr + d, mask=dm, other=0.0).to(tl.float32)
        xn = ((diff1 * rstd1) * w1 + b1).to(tl.bfloat16)
        tl.store(x_next_ptr + off, xn, mask=dm)
        xf = xn.to(tl.float32)
        mean2 = tl.sum(xf, axis=0) / D
        diff2 = tl.where(dm, xf - mean2, 0.0)
        rstd2 = tl.rsqrt(tl.sum(diff2 * diff2, axis=0) / D + eps2)
        w2 = tl.load(w2_ptr + d, mask=dm, other=0.0).to(tl.float32)
        b2 = tl.load(b2_ptr + d, mask=dm, other=0.0).to(tl.float32)
        y = ((diff2 * rstd2) * w2 + b2).to(tl.float32)
        amax = tl.max(tl.where(dm, tl.abs(y), 0.0), axis=0)
        sc = tl.maximum(amax * (1.0 / 448.0), 1e-12).to(tl.float32)
        q = tl.clamp(y / sc, -448.0, 448.0).to(tl.float32).to(tl.float8e4nv)
        tl.store(y_fp8_ptr + off, q, mask=dm)
        tl.store(sc_ptr + row, sc)

    @triton.jit
    def _silu_fp8_kernel(x_ptr, y_fp8_ptr, sc_ptr, M, D: tl.constexpr, BD: tl.constexpr):
        row = tl.program_id(0).to(tl.int64)
        if row >= M:
            return
        d = tl.arange(0, BD)
        dm = d < D
        off = row * D + d
        x = tl.load(x_ptr + off, mask=dm, other=0.0).to(tl.float32)
        y = (x * tl.sigmoid(x)).to(tl.float32)
        amax = tl.max(tl.where(dm, tl.abs(y), 0.0), axis=0)
        sc = tl.maximum(amax * (1.0 / 448.0), 1e-12).to(tl.float32)
        q = tl.clamp(y / sc, -448.0, 448.0).to(tl.float32).to(tl.float8e4nv)
        tl.store(y_fp8_ptr + off, q, mask=dm)
        tl.store(sc_ptr + row, sc)

    @triton.jit
    def _quant_fp8_kernel(x_ptr, y_fp8_ptr, sc_ptr, M, D: tl.constexpr, BD: tl.constexpr):
        row = tl.program_id(0).to(tl.int64)
        if row >= M:
            return
        d = tl.arange(0, BD)
        dm = d < D
        off = row * D + d
        x = tl.load(x_ptr + off, mask=dm, other=0.0).to(tl.float32)
        amax = tl.max(tl.where(dm, tl.abs(x), 0.0), axis=0)
        sc = tl.maximum(amax * (1.0 / 448.0), 1e-12).to(tl.float32)
        q = tl.clamp(x / sc, -448.0, 448.0).to(tl.float32).to(tl.float8e4nv)
        tl.store(y_fp8_ptr + off, q, mask=dm)
        tl.store(sc_ptr + row, sc)

    @triton.jit
    def _load_glu_bf16(pw1_b, t, vlen, C: tl.constexpr, sp_t, c, cm):
        valid = (t >= 0) & (t < vlen)
        m = valid & cm
        base = pw1_b + t.to(tl.int64) * sp_t + c
        a = tl.load(base, mask=m, other=0.0).to(tl.float32)
        b = tl.load(base + C, mask=m, other=0.0).to(tl.float32)
        h = tl.where(valid, a * tl.sigmoid(b), 0.0)
        return h.to(tl.bfloat16)

    @triton.jit
    def _glu_dwconv9_silu_fp8_kernel(
        pw1_ptr,
        wt_ptr,
        bf_ptr,
        vlen_ptr,
        win_ptr,
        out_fp8_ptr,
        sc_ptr,
        T,
        sp_b,
        sp_t,
        C: tl.constexpr,
        BC: tl.constexpr,
        BT: tl.constexpr,
        HAS_VLEN: tl.constexpr,
        HAS_WINDOW: tl.constexpr,
    ):
        """Fused GLU + k=9 depthwise conv + folded BN + SiLU + dynamic rowwise FP8 quant.
        Keeps taps and weights in bf16 registers (halving register pressure) while
        accumulating the 9-tap convolution in fp32."""
        b = tl.program_id(0).to(tl.int64)
        tb = tl.program_id(1)
        t0 = tb * BT
        c = tl.arange(0, BC)
        cm = c < C

        vlen = tl.load(vlen_ptr + b) if HAS_VLEN else T
        if HAS_WINDOW:
            w_chunk = tl.load(win_ptr + 1)
            w_right = tl.load(win_ptr + 2)
            w_off = tl.load(win_ptr + 3)
        pw1_b = pw1_ptr + b * sp_b
        out_b = out_fp8_ptr + b * (T * C)
        sc_b = sc_ptr + b * T

        w0 = tl.load(wt_ptr + 0 * C + c, mask=cm, other=0.0)
        w1 = tl.load(wt_ptr + 1 * C + c, mask=cm, other=0.0)
        w2 = tl.load(wt_ptr + 2 * C + c, mask=cm, other=0.0)
        w3 = tl.load(wt_ptr + 3 * C + c, mask=cm, other=0.0)
        w4 = tl.load(wt_ptr + 4 * C + c, mask=cm, other=0.0)
        w5 = tl.load(wt_ptr + 5 * C + c, mask=cm, other=0.0)
        w6 = tl.load(wt_ptr + 6 * C + c, mask=cm, other=0.0)
        w7 = tl.load(wt_ptr + 7 * C + c, mask=cm, other=0.0)
        w8 = tl.load(wt_ptr + 8 * C + c, mask=cm, other=0.0)
        bias = tl.load(bf_ptr + c, mask=cm, other=0.0).to(tl.float32)

        h0 = _load_glu_bf16(pw1_b, t0 - 4, vlen, C, sp_t, c, cm)
        h1 = _load_glu_bf16(pw1_b, t0 - 3, vlen, C, sp_t, c, cm)
        h2 = _load_glu_bf16(pw1_b, t0 - 2, vlen, C, sp_t, c, cm)
        h3 = _load_glu_bf16(pw1_b, t0 - 1, vlen, C, sp_t, c, cm)
        h4 = _load_glu_bf16(pw1_b, t0 + 0, vlen, C, sp_t, c, cm)
        h5 = _load_glu_bf16(pw1_b, t0 + 1, vlen, C, sp_t, c, cm)
        h6 = _load_glu_bf16(pw1_b, t0 + 2, vlen, C, sp_t, c, cm)
        h7 = _load_glu_bf16(pw1_b, t0 + 3, vlen, C, sp_t, c, cm)

        for dt in range(BT):
            t = t0 + dt
            if t < T:
                h8 = _load_glu_bf16(pw1_b, t + 4, vlen, C, sp_t, c, cm)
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
                y = (y * tl.sigmoid(y)).to(tl.float32)
                amax = tl.max(tl.where(cm, tl.abs(y), 0.0), axis=0)
                sc = tl.maximum(amax * (1.0 / 448.0), 1e-12).to(tl.float32)
                q = tl.clamp(y / sc, -448.0, 448.0).to(tl.float32).to(tl.float8e4nv)
                tl.store(out_b + t.to(tl.int64) * C + c, q, mask=cm)
                tl.store(sc_b + t, sc)
                h0, h1, h2, h3, h4, h5, h6, h7 = h1, h2, h3, h4, h5, h6, h7, h8

    @triton_op("haas_asr_fast::ln_fp8", mutates_args={})
    def _ln_fp8(
        x: torch.Tensor, w: torch.Tensor, b: torch.Tensor, eps: float
    ) -> tuple[torch.Tensor, torch.Tensor]:
        x = x.contiguous()
        D = x.shape[-1]
        M = x.numel() // D
        y = torch.empty((M, D), dtype=torch.float8_e4m3fn, device=x.device)
        sc = torch.empty((M, 1), dtype=torch.float32, device=x.device)
        wrap_triton(_ln_fp8_kernel)[(M,)](
            x, w, b, y, sc, M, eps=eps, D=D, BD=next_pow2(D), num_warps=4
        )
        return y, sc

    @triton_op("haas_asr_fast::add_ln_fp8", mutates_args={})
    def _add_ln_fp8(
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
        r_out = torch.empty_like(x)
        y = torch.empty((M, D), dtype=torch.float8_e4m3fn, device=x.device)
        sc = torch.empty((M, 1), dtype=torch.float32, device=x.device)
        wrap_triton(_add_ln_fp8_kernel)[(M,)](
            x, res, w, b, r_out, y, sc, M, scale=scale, eps=eps, D=D, BD=next_pow2(D), num_warps=4
        )
        return r_out, y, sc

    @triton_op("haas_asr_fast::add_dbl_ln_fp8", mutates_args={})
    def _add_dbl_ln_fp8(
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
        xn = torch.empty_like(x)
        y = torch.empty((M, D), dtype=torch.float8_e4m3fn, device=x.device)
        sc = torch.empty((M, 1), dtype=torch.float32, device=x.device)
        wrap_triton(_add_dbl_ln_fp8_kernel)[(M,)](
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
            scale=scale,
            eps1=eps1,
            eps2=eps2,
            D=D,
            BD=next_pow2(D),
            num_warps=4,
        )
        return xn, y, sc

    @triton_op("haas_asr_fast::silu_fp8", mutates_args={})
    def _silu_fp8(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = x.contiguous()
        D = x.shape[-1]
        M = x.numel() // D
        y = torch.empty((M, D), dtype=torch.float8_e4m3fn, device=x.device)
        sc = torch.empty((M, 1), dtype=torch.float32, device=x.device)
        wrap_triton(_silu_fp8_kernel)[(M,)](x, y, sc, M, D=D, BD=next_pow2(D), num_warps=4)
        return y, sc

    @triton_op("haas_asr_fast::quant_fp8", mutates_args={})
    def _quant_fp8(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = x.contiguous()
        D = x.shape[-1]
        M = x.numel() // D
        y = torch.empty((M, D), dtype=torch.float8_e4m3fn, device=x.device)
        sc = torch.empty((M, 1), dtype=torch.float32, device=x.device)
        wrap_triton(_quant_fp8_kernel)[(M,)](x, y, sc, M, D=D, BD=next_pow2(D), num_warps=4)
        return y, sc

    def _launch_glu_dwconv9_silu_fp8(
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
        out = torch.empty((B * T, C), dtype=torch.float8_e4m3fn, device=pw1.device)
        sc = torch.empty((B * T, 1), dtype=torch.float32, device=pw1.device)
        if has_vlen:
            valid_lens = valid_lens.contiguous()
        if has_window:
            check_win_spec(win_spec, pw1.device)
            win_spec = win_spec.contiguous()
        BT = 16
        grid = (B, triton.cdiv(T, BT))
        wrap_triton(_glu_dwconv9_silu_fp8_kernel)[grid](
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
            C=C,
            BC=next_pow2(C),
            BT=BT,
            HAS_VLEN=has_vlen,
            HAS_WINDOW=has_window,
            num_warps=4,
        )
        return out, sc

    @triton_op("haas_asr_fast::glu_dwconv9_silu_fp8", mutates_args={})
    def _glu_dwconv9_silu_fp8(
        pw1: torch.Tensor,
        wt: torch.Tensor,
        bf: torch.Tensor,
        valid_lens: torch.Tensor,
        has_vlen: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return _launch_glu_dwconv9_silu_fp8(pw1, wt, bf, valid_lens, has_vlen, valid_lens, False)

    @triton_op("haas_asr_fast::glu_dwconv9_silu_fp8_win", mutates_args={})
    def _glu_dwconv9_silu_fp8_win(
        pw1: torch.Tensor,
        wt: torch.Tensor,
        bf: torch.Tensor,
        valid_lens: torch.Tensor,
        has_vlen: bool,
        win_spec: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return _launch_glu_dwconv9_silu_fp8(pw1, wt, bf, valid_lens, has_vlen, win_spec, True)


def quantize_weight(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Static per-output-channel FP8 weight quantization: returns ``(w_fp8.t(), col_sc.t())``
    in the layout ``torch._scaled_mm`` expects (column-major ``[K, N]`` and ``[1, N]`` fp32)."""
    col_sc = (w.float().abs().amax(dim=1, keepdim=True) / FP8_MAX).clamp(min=1e-12)
    w_fp8 = (w.float() / col_sc).clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn)
    return w_fp8.t(), col_sc.t().contiguous()


def probe_rowwise_fp8(device: torch.device) -> tuple[bool, int]:
    """Probe whether rowwise ``torch._scaled_mm`` (``(M,1)`` x ``(1,N)`` -> bf16, with bias)
    works on ``device``; returns ``(supported, fast_accum_max_k)`` (cached per device index).

    On Hopper (SM90), ``use_fast_accum=True`` degrades CER on wide ``K > 2048`` projections
    (e.g. ``K = 4096`` FFN down-projections) due to lower-precision WGMMA accumulation, so
    SM90 uses ``use_fast_accum=True`` only for ``K <= 2048`` and full FP32 promotion
    (``False``) for ``K > 2048``."""
    idx = device.index if device.index is not None else torch.cuda.current_device()
    if idx in _ROWWISE_FP8_CACHE:
        return _ROWWISE_FP8_CACHE[idx]
    a = torch.zeros((16, 16), dtype=torch.float8_e4m3fn, device=device)
    b = torch.zeros((16, 16), dtype=torch.float8_e4m3fn, device=device).t()
    sa = torch.ones((16, 1), dtype=torch.float32, device=device)
    sb = torch.ones((1, 16), dtype=torch.float32, device=device)
    bias = torch.zeros(16, dtype=torch.bfloat16, device=device)
    ok_t = ok_f = False
    for flag in (True, False):
        try:
            torch._scaled_mm(
                a,
                b,
                scale_a=sa,
                scale_b=sb,
                bias=bias,
                out_dtype=torch.bfloat16,
                use_fast_accum=flag,
            )
            if flag:
                ok_t = True
            else:
                ok_f = True
        except RuntimeError:
            pass
    cap = torch.cuda.get_device_capability(device)
    if cap[0] == 9 and ok_t and ok_f:
        res = (True, 2048)
    elif ok_t:
        res = (True, 1 << 30)
    elif ok_f:
        res = (True, 0)
    else:
        res = (False, 0)
    _ROWWISE_FP8_CACHE[idx] = res
    return res


def check_triton_layers(layers) -> str | None:
    """Shared structural checks for our Triton FlashAttention + k=9 conv + SiLU stack."""
    for i, layer in enumerate(layers):
        if layer.self_attn.d_k not in (32, 64, 128):
            return f"layer {i} attention head dim {layer.self_attn.d_k} not in (32, 64, 128)"
        dw = layer.conv.depthwise_conv
        if dw.weight.shape[-1] != 9 or (int(dw._left_padding), int(dw._right_padding)) != (4, 4):
            return f"layer {i} conv is not symmetric k=9"
        for ff in (layer.feed_forward1, layer.feed_forward2):
            act = getattr(ff, "activation", None)
            if not (isinstance(act, torch.nn.SiLU) or type(act).__name__ == "Swish"):
                return f"layer {i} feed-forward activation is not SiLU/Swish"
    return None


def capability_reason(min_cap: tuple[int, int], label: str) -> str:
    """The reason ``check_quant_encoder`` gives on a GPU older than ``min_cap``."""
    return (
        f"GPU compute capability is below {min_cap[0]}.{min_cap[1]} "
        f"({label} requires SM{min_cap[0]}{min_cap[1]}+)"
    )


FP8_MIN_CAP, FP8_LABEL = (8, 9), "dynamic FP8"
# ``check`` reasons that only say what the host lacks (no Triton, no CUDA, a GPU older than
# SM89): with ``precision="auto"``, ``accelerate`` takes bf16 for them without a message.
QUIET_REASONS = frozenset(
    {NO_TRITON, ENCODER_NOT_ON_CUDA, capability_reason(FP8_MIN_CAP, FP8_LABEL)}
)


def check_quant_encoder(
    encoder, *, min_cap: tuple[int, int], width_align: int, label: str
) -> str | None:
    """Shared device, dtype, compute capability, LayerNorm, width, and Triton layer checks
    for quantized Conformer stacks (rowwise FP8 and Blackwell MXFP8)."""
    if triton is None:
        return NO_TRITON
    layers = list(getattr(encoder, "layers", ()))
    if not layers:
        return "no conformer layers"
    p = next(layers[0].parameters(), None)
    if p is None or p.device.type != "cuda":
        return ENCODER_NOT_ON_CUDA
    if p.dtype != torch.bfloat16:
        return f"weights are {p.dtype}, {label} expects bfloat16"
    cap = torch.cuda.get_device_capability(p.device)
    if cap < min_cap:
        return capability_reason(min_cap, label)
    why_layers = check_triton_layers(layers)
    if why_layers:
        return why_layers
    for i, layer in enumerate(layers):
        for norm in (
            layer.norm_feed_forward1,
            layer.norm_self_att,
            layer.norm_conv,
            layer.norm_feed_forward2,
            layer.norm_out,
        ):
            if not isinstance(norm, torch.nn.LayerNorm) or norm.weight is None or norm.bias is None:
                return f"layer {i} norm is not affine LayerNorm"
        ff1 = layer.feed_forward1
        d_model = ff1.linear1.in_features
        d_ff = ff1.linear1.out_features
        if d_model % width_align or d_ff % width_align:
            return (
                f"layer {i} widths ({d_model}, {d_ff}) must be multiples of "
                f"{width_align} for {label}"
            )
        if d_model > 4096 or d_ff > 16384:
            return f"layer {i} widths ({d_model}, {d_ff}) exceed {label} kernel tile limits"
    return None


def check(encoder) -> str | None:
    """Why ``encoder`` cannot run its Conformer stack in dynamic rowwise FP8, or None. A
    reason in ``QUIET_REASONS`` only says what the host lacks."""
    if not hasattr(torch, "_scaled_mm") or not hasattr(torch, "float8_e4m3fn"):
        return "PyTorch lacks float8_e4m3fn / torch._scaled_mm"
    why = check_quant_encoder(encoder, min_cap=FP8_MIN_CAP, width_align=16, label=FP8_LABEL)
    if why:
        return why
    dev = next(encoder.layers[0].parameters()).device
    if not probe_rowwise_fp8(dev)[0]:
        return "rowwise float8 torch._scaled_mm is not supported on this GPU/PyTorch build"
    return None


def layer_sources(layer) -> list[tuple]:
    """Additional linear (module, name) sources needed for FP8/MXFP8 weight quantization."""
    return [
        (m, k)
        for m in (
            layer.feed_forward1.linear1,
            layer.feed_forward1.linear2,
            layer.self_attn.linear_out,
            layer.feed_forward2.linear1,
            layer.feed_forward2.linear2,
        )
        for k in ("weight", "bias")
    ]


def layer_linear_specs(layer) -> dict[str, tuple[torch.Tensor, torch.Tensor | None]]:
    """The 8 linear (weight, bias) pairs of ``layer`` quantized by ``fp8`` and ``mxfp8``."""
    w1, b1, _wt, _bf, w2, b2, _pad = layer.conv._fast_fold
    return {
        "ff1_l1": (layer.feed_forward1.linear1.weight, layer.feed_forward1.linear1.bias),
        "ff1_l2": (layer.feed_forward1.linear2.weight, layer.feed_forward1.linear2.bias),
        "qkv": (layer.self_attn._fast_qkv_w, layer.self_attn._fast_qkv_b),
        "attn_out": (layer.self_attn.linear_out.weight, layer.self_attn.linear_out.bias),
        "conv_pw1": (w1, b1),
        "conv_pw2": (w2, b2),
        "ff2_l1": (layer.feed_forward2.linear1.weight, layer.feed_forward2.linear1.bias),
        "ff2_l2": (layer.feed_forward2.linear2.weight, layer.feed_forward2.linear2.bias),
    }


def derive(layer) -> None:
    """Quantize ``layer``'s 8 linear weights statically per output channel (call after
    ``attention.derive(layer.self_attn)`` and ``conv.fold(layer.conv)``)."""
    layer._fast_fp8 = {
        k: (*quantize_weight(w), b) for k, (w, b) in layer_linear_specs(layer).items()
    }


def _mm(
    x_fp8: torch.Tensor, x_sc: torch.Tensor, entry: tuple, fast_accum_max_k: int
) -> torch.Tensor:
    w_t, w_sc, bias = entry
    return torch._scaled_mm(
        x_fp8,
        w_t,
        scale_a=x_sc,
        scale_b=w_sc,
        bias=bias,
        out_dtype=torch.bfloat16,
        use_fast_accum=x_fp8.shape[-1] <= fast_accum_max_k,
    )


def stack_forward(
    layers,
    x: torch.Tensor,
    pos_emb: torch.Tensor,
    valid_lens: torch.Tensor,
    has_vlen: bool,
    fast_accum_max_k: int = 0,
    *,
    get_fp8=None,
    get_dw=None,
    ops=None,
    win_spec: torch.Tensor | None = None,
) -> torch.Tensor:
    """Run all ``layers`` in dynamic quantized FP8 (rowwise by default, or an ``ops``
    bundle such as Blackwell MXFP8) with fused Triton epilogues. Supports both offline
    (``win_spec=None``) and buffered streaming (``win_spec`` ``[left, chunk, right, off]``).
    ``get_fp8(i, key)`` and ``get_dw(i)`` default to reading ``layer._fast_fp8`` and
    ``layer.conv._fast_fold``."""
    if ops is None:
        ln_op, add_ln_op, add_dbl_ln_op = _ln_fp8, _add_ln_fp8, _add_dbl_ln_fp8
        silu_op, quant_op = _silu_fp8, _quant_fp8
        conv_q_op, conv_q_win_op = _glu_dwconv9_silu_fp8, _glu_dwconv9_silu_fp8_win
        mm_op = lambda xf, xs, e: _mm(xf, xs, e, fast_accum_max_k)  # noqa: E731
        attr = "_fast_fp8"
    else:
        (
            ln_op,
            add_ln_op,
            add_dbl_ln_op,
            silu_op,
            quant_op,
            conv_q_op,
            conv_q_win_op,
            mm_op,
            attr,
        ) = ops
    B, T, D = x.shape
    nf0 = layers[0].norm_feed_forward1
    xf, xsc = ln_op(x, nf0.weight, nf0.bias, float(nf0.eps))
    n_layers = len(layers)
    for i, layer in enumerate(layers):
        fc = float(layer.fc_factor)
        entry = (lambda k, _i=i: get_fp8(_i, k)) if get_fp8 else getattr(layer, attr).__getitem__

        h1 = mm_op(xf, xsc, entry("ff1_l1"))
        hf, hsc = silu_op(h1)
        ff1_out = mm_op(hf, hsc, entry("ff1_l2")).view(B, T, D)

        na = layer.norm_self_att
        r, af, asc = add_ln_op(x, ff1_out, na.weight, na.bias, fc, float(na.eps))
        qkv = mm_op(af, asc, entry("qkv")).view(B, T, 3 * D)

        attn = layer.self_attn
        H, d = attn.h, attn.d_k
        q = qkv.view(B, T, 3, H, d)[:, :, 0]
        bd, _ = attention.relpos_scores(attn, q, pos_emb)
        if win_spec is not None:
            ao = attention._relpos_flash_attn_win(
                qkv, attn.pos_bias_u, bd, valid_lens, has_vlen, win_spec, H, d, 1.0 / math.sqrt(d)
            )
        else:
            ao = attention._relpos_flash_attn(
                qkv, attn.pos_bias_u, bd, valid_lens, has_vlen, H, d, 1.0 / math.sqrt(d)
            )
        aof, aosc = quant_op(ao)
        attn_out = mm_op(aof, aosc, entry("attn_out")).view(B, T, D)

        nc = layer.norm_conv
        r, cf, csc = add_ln_op(r, attn_out, nc.weight, nc.bias, 1.0, float(nc.eps))
        pw1 = mm_op(cf, csc, entry("conv_pw1")).view(B, T, 2 * D)
        wt, bf = get_dw(i) if get_dw is not None else layer.conv._fast_fold[2:4]
        if D <= 1024:
            if win_spec is not None:
                cof, cosc = conv_q_win_op(pw1, wt, bf, valid_lens, has_vlen, win_spec)
            else:
                cof, cosc = conv_q_op(pw1, wt, bf, valid_lens, has_vlen)
        else:
            if win_spec is not None:
                co = conv._glu_dwconv9_silu_win(pw1, wt, bf, valid_lens, has_vlen, win_spec)
            else:
                co = conv._glu_dwconv9_silu(pw1, wt, bf, valid_lens, has_vlen)
            cof, cosc = quant_op(co)
        conv_out = mm_op(cof, cosc, entry("conv_pw2")).view(B, T, D)

        nf2 = layer.norm_feed_forward2
        r, f2, f2sc = add_ln_op(r, conv_out, nf2.weight, nf2.bias, 1.0, float(nf2.eps))
        h2 = mm_op(f2, f2sc, entry("ff2_l1"))
        h2f, h2sc = silu_op(h2)
        ff2_out = mm_op(h2f, h2sc, entry("ff2_l2")).view(B, T, D)

        no = layer.norm_out
        if i + 1 < n_layers:
            nf_next = layers[i + 1].norm_feed_forward1
            x, xf, xsc = add_dbl_ln_op(
                r,
                ff2_out,
                no.weight,
                no.bias,
                nf_next.weight,
                nf_next.bias,
                fc,
                float(no.eps),
                float(nf_next.eps),
            )
        else:
            x = no(r + ff2_out * fc)
    return x
