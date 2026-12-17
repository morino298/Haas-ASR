"""Inference forward for NeMo's ``RelPositionMultiHeadAttention`` (full context or a
streaming window, no cache).

Same math as NeMo's (Transformer-XL relative positions, untied biases):

    scores = (q_u . k^T + rel_shift(q_v . p^T)) / sqrt(d_k)
    out = softmax(scores, keys past the length or outside the window masked) . v

computed as one q/k/v GEMM and one batched GEMM for the positional term. On CUDA in
bfloat16 with the default ``efficient`` or ``auto`` backend, a fused Triton
FlashAttention kernel reads ``qkv`` and unshifted positional scores ``bd`` directly
(avoiding materializing the ``(B, H, T, T)`` bias tensor and all Q/K/V/Out transposes),
skips keys past ``valid_lens``, and (when given a streaming window ``win_spec``) skips
key tiles outside each chunk's ``[left | chunk | right]`` bounds. Other backends, dtypes,
CPU calls, or arbitrary boolean ``blocked`` masks use ``scaled_dot_product_attention``
with a view-based rel_shift.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from haas_asr.fast._util import check_win_spec

NEG = -10000.0  # NeMo's INF_VAL
ALIGN = 8  # positional GEMM width padded to a multiple of this (bf16 rows 16-byte aligned)
LOG2E = 1.4426950408889634

try:
    import triton
    import triton.language as tl
    from torch.library import triton_op, wrap_triton
except ImportError:  # no CUDA build of PyTorch / Triton (e.g. macOS)
    triton = tl = triton_op = wrap_triton = None


if triton is not None:

    @triton.jit
    def _relpos_flash_attn_kernel(
        qkv_ptr,  # (B, T, 3*H*D) contiguous bf16
        bias_u_ptr,  # (H, D) contiguous bf16
        bd_ptr,  # (H, B, T, Pp) contiguous bf16
        vlen_ptr,  # (B,) int32
        win_ptr,  # (4,) int32 [left, chunk, right, off] when HAS_WINDOW else unused
        out_ptr,  # (B, T, H*D) contiguous bf16
        B,
        T,
        Pp,
        scale_log2e: tl.constexpr,
        H: tl.constexpr,
        D: tl.constexpr,
        BM: tl.constexpr,
        BN: tl.constexpr,
        HAS_VLEN: tl.constexpr,
        HAS_WINDOW: tl.constexpr,
    ):
        m_blk = tl.program_id(0)
        bh = tl.program_id(1)
        b = bh // H
        h = bh % H

        offs_m = m_blk * BM + tl.arange(0, BM)
        offs_d = tl.arange(0, D)
        m_mask = offs_m < T
        vlen = tl.load(vlen_ptr + b) if HAS_VLEN else T

        if HAS_WINDOW:
            w_left = tl.load(win_ptr + 0)
            w_chunk = tl.load(win_ptr + 1)
            w_right = tl.load(win_ptr + 2)
            w_off = tl.load(win_ptr + 3)
            c_start = ((offs_m - w_off + w_chunk) // w_chunk - 1) * w_chunk + w_off
            q_lo = tl.maximum(c_start - w_left, 0)
            q_hi = tl.minimum(c_start + w_chunk + w_right, vlen)
            m0 = m_blk * BM
            m1 = tl.minimum(m0 + BM - 1, T - 1)
            c0 = ((m0 - w_off + w_chunk) // w_chunk - 1) * w_chunk + w_off
            c1 = ((m1 - w_off + w_chunk) // w_chunk - 1) * w_chunk + w_off
            tile_lo = tl.maximum(c0 - w_left, 0)
            tile_hi = tl.minimum(c1 + w_chunk + w_right, vlen)
        else:
            tile_lo = 0
            tile_hi = vlen

        C: tl.constexpr = H * D
        stride_qkv_t: tl.constexpr = 3 * C
        qkv_b = qkv_ptr + b.to(tl.int64) * T * stride_qkv_t

        bu = tl.load(bias_u_ptr + h * D + offs_d).to(tl.float32)
        q = (
            tl.load(
                qkv_b + offs_m.to(tl.int64)[:, None] * stride_qkv_t + h * D + offs_d[None, :],
                mask=m_mask[:, None],
                other=0.0,
            ).to(tl.float32)
            + bu[None, :]
        ).to(tl.bfloat16)

        k_base = qkv_b + C + h * D
        v_base = qkv_b + 2 * C + h * D
        bd_hb = bd_ptr + (h.to(tl.int64) * B + b) * T * Pp

        m_i = tl.full([BM], -float("inf"), dtype=tl.float32)
        l_i = tl.zeros([BM], dtype=tl.float32)
        acc = tl.zeros([BM, D], dtype=tl.float32)

        # Transformer-XL rel_shift: row i, key j reads bd[h, b, i, (T - 1) - i + j]
        bd_row_base = offs_m.to(tl.int64) * Pp + (T - 1 - offs_m)

        for n0 in range(tile_lo, tile_hi, BN):
            offs_n = n0 + tl.arange(0, BN)
            n_mask = offs_n < vlen
            k = tl.load(
                k_base + offs_n.to(tl.int64)[:, None] * stride_qkv_t + offs_d[None, :],
                mask=n_mask[:, None],
                other=0.0,
            )
            qk = tl.dot(q, tl.trans(k), out_dtype=tl.float32)
            bd_mask = m_mask[:, None] & n_mask[None, :]
            bd = tl.load(
                bd_hb + bd_row_base[:, None] + offs_n[None, :], mask=bd_mask, other=0.0
            ).to(tl.float32)
            s = (qk + bd) * scale_log2e
            if HAS_WINDOW:
                cell_mask = (offs_n[None, :] >= q_lo[:, None]) & (offs_n[None, :] < q_hi[:, None])
                s = tl.where(cell_mask, s, -float("inf")).to(tl.float32)
                m_ij = tl.max(s, axis=1)
                m_new = tl.maximum(m_i, m_ij)
                has_valid = m_new > -float("inf")
                m_safe = tl.where(has_valid, m_new, 0.0)
                alpha = tl.where(has_valid, tl.math.exp2(m_i - m_safe), 0.0)
                p = tl.where(has_valid[:, None], tl.math.exp2(s - m_safe[:, None]), 0.0)
            else:
                s = tl.where(n_mask[None, :], s, -float("inf")).to(tl.float32)
                m_ij = tl.max(s, axis=1)
                m_new = tl.maximum(m_i, m_ij)
                alpha = tl.math.exp2(m_i - m_new)
                p = tl.math.exp2(s - m_new[:, None])
            l_i = l_i * alpha + tl.sum(p, axis=1)
            acc = acc * alpha[:, None]

            v = tl.load(
                v_base + offs_n.to(tl.int64)[:, None] * stride_qkv_t + offs_d[None, :],
                mask=n_mask[:, None],
                other=0.0,
            )
            acc = tl.dot(p.to(tl.bfloat16), v, acc)
            m_i = m_new

        inv_l = tl.where(l_i > 0.0, 1.0 / tl.maximum(l_i, 1e-20), 0.0)
        out = (acc * inv_l[:, None]).to(tl.bfloat16)
        out_b = out_ptr + b.to(tl.int64) * T * C + h * D
        tl.store(
            out_b + offs_m.to(tl.int64)[:, None] * C + offs_d[None, :], out, mask=m_mask[:, None]
        )

    def _launch_relpos_flash(
        qkv: torch.Tensor,
        bias_u: torch.Tensor,
        bd: torch.Tensor,
        valid_lens: torch.Tensor,
        has_vlen: bool,
        win_spec: torch.Tensor,
        has_window: bool,
        H: int,
        D: int,
        scale: float,
    ) -> torch.Tensor:
        qkv = qkv.contiguous()
        bias_u = bias_u.contiguous()
        bd = bd.contiguous()
        if has_vlen:
            valid_lens = valid_lens.contiguous()
        if has_window:
            check_win_spec(win_spec, qkv.device)
            win_spec = win_spec.contiguous()
        B, T, _ = qkv.shape
        Pp = bd.shape[-1]
        out = torch.empty((B, T, H * D), dtype=qkv.dtype, device=qkv.device)
        BM = 64
        # Hopper (SM90) prefers BN=64/2-stage; Blackwell (SM100+) and earlier prefer BN=32/3-stage.
        cap = torch.cuda.get_device_capability(qkv.device)
        BN, ns = (64, 2) if cap[0] == 9 else (32, 3)
        grid = (triton.cdiv(T, BM), B * H)
        wrap_triton(_relpos_flash_attn_kernel)[grid](
            qkv,
            bias_u,
            bd,
            valid_lens,
            win_spec,
            out,
            B,
            T,
            Pp,
            scale * LOG2E,
            H=H,
            D=D,
            BM=BM,
            BN=BN,
            HAS_VLEN=has_vlen,
            HAS_WINDOW=has_window,
            num_warps=4,
            num_stages=ns,
        )
        return out

    @triton_op("haas_asr_fast::relpos_flash_attn", mutates_args={})
    def _relpos_flash_attn(
        qkv: torch.Tensor,
        bias_u: torch.Tensor,
        bd: torch.Tensor,
        valid_lens: torch.Tensor,
        has_vlen: bool,
        H: int,
        D: int,
        scale: float,
    ) -> torch.Tensor:
        return _launch_relpos_flash(
            qkv, bias_u, bd, valid_lens, has_vlen, valid_lens, False, H, D, scale
        )

    @triton_op("haas_asr_fast::relpos_flash_attn_win", mutates_args={})
    def _relpos_flash_attn_win(
        qkv: torch.Tensor,
        bias_u: torch.Tensor,
        bd: torch.Tensor,
        valid_lens: torch.Tensor,
        has_vlen: bool,
        win_spec: torch.Tensor,
        H: int,
        D: int,
        scale: float,
    ) -> torch.Tensor:
        return _launch_relpos_flash(
            qkv, bias_u, bd, valid_lens, has_vlen, win_spec, True, H, D, scale
        )


def derive(attn) -> None:
    """Make (or remake) the concatenated q/k/v weights ``forward`` reads; call outside
    ``torch.compile``, under ``no_grad``."""
    w = torch.cat(
        [attn.linear_q.weight, attn.linear_k.weight, attn.linear_v.weight], 0
    ).contiguous()
    b = None
    if attn.linear_q.bias is not None:
        b = torch.cat([attn.linear_q.bias, attn.linear_k.bias, attn.linear_v.bias], 0).contiguous()
    attn._fast_qkv_w, attn._fast_qkv_b = w, b


def _use_triton_flash(backend) -> bool:
    if backend is None:
        return True
    from torch.nn.attention import SDPBackend

    return backend == SDPBackend.EFFICIENT_ATTENTION


def relpos_scores(attn, q: torch.Tensor, pos_emb: torch.Tensor) -> tuple[torch.Tensor, int]:
    """Compute unshifted relative-position scores ``bd`` ``(H, B*T, Pp)`` and padded
    positional width ``Pp`` for ``q`` ``(B, T, H, d)`` and ``pos_emb`` ``(1, 2T-1, D)``."""
    B, T, H, d = q.shape
    P = pos_emb.shape[1]
    if pos_emb.shape[0] != 1 or P != 2 * T - 1:
        raise ValueError(
            f"positional embedding {tuple(pos_emb.shape)} for {T} frames: full context only"
        )
    p = attn.linear_pos(pos_emb)[0]  # (P, H*d)
    Pp = -(-P // ALIGN) * ALIGN
    p = F.pad(p, (0, 0, 0, Pp - P))  # (Pp, H*d): aligned GEMM
    p = p.view(Pp, H, d).permute(1, 2, 0)  # (H, d, Pp)
    qv = (q + attn.pos_bias_v).permute(2, 0, 1, 3).reshape(H, B * T, d)  # (H, B*T, d)
    return torch.bmm(qv, p), Pp


def forward(
    attn,
    x: torch.Tensor,
    mask: torch.Tensor | None,
    pos_emb: torch.Tensor,
    backend=None,
    blocked: torch.Tensor | None = None,
    valid_lens: torch.Tensor | None = None,
    win_spec: torch.Tensor | None = None,
) -> torch.Tensor:
    """Self-attention of ``x`` (B, T, D) through ``attn``'s weights; ``mask`` is NeMo's
    (B, T, T) padding mask (True where the query or the key is padded), ``pos_emb``
    (1, 2T-1, D), ``backend`` an ``SDPBackend`` to force (None: PyTorch's choice),
    ``blocked`` a streaming window's (T, T) mask (None: full context), ``valid_lens``
    (B,) int32 prefix lengths when ``mask`` is a prefix key-padding mask, ``win_spec``
    (4,) int32 ``[left, chunk, right, off]`` for fused streaming FlashAttention."""
    B, T, _ = x.shape
    H, d = attn.h, attn.d_k
    w, b = attn._fast_qkv_w, attn._fast_qkv_b
    qkv = F.linear(x, w, b)  # (B, T, 3*H*d)
    q, k, v = qkv.view(B, T, 3, H, d).unbind(2)  # each (B, T, H, d)
    bd, Pp = relpos_scores(attn, q, pos_emb)
    scale = 1.0 / math.sqrt(d)
    if (
        triton is not None
        and blocked is None
        and qkv.is_cuda
        and qkv.dtype == torch.bfloat16
        and d in (32, 64, 128)
        and (mask is None or valid_lens is not None)
        and _use_triton_flash(backend)
    ):
        has_vlen = valid_lens is not None
        vlen_t = valid_lens if has_vlen else qkv.new_empty((0,), dtype=torch.int32)
        if win_spec is not None:
            out = _relpos_flash_attn_win(
                qkv, attn.pos_bias_u, bd, vlen_t, has_vlen, win_spec, H, d, scale
            )
        else:
            out = _relpos_flash_attn(qkv, attn.pos_bias_u, bd, vlen_t, has_vlen, H, d, scale)
        return attn.linear_out(out)
    if win_spec is not None:
        raise ValueError("win_spec requires the CUDA bfloat16 Triton FlashAttention path")
    # rel_shift as a view: (i, j) of each (h, b) block is at flat offset (T-1) + i*(Pp-1) + j
    shifted = bd.view(H, B, T * Pp)[:, :, T - 1 : T - 1 + T * (Pp - 1)].view(H, B, T, Pp - 1)[
        ..., :T
    ]
    shifted = shifted.permute(1, 0, 2, 3)  # (B, H, T, T)
    bias = shifted * scale
    if mask is not None:
        # a key is padded iff its column is masked for the first (always real) query
        bias = bias.masked_fill(mask[:, 0, :][:, None, None, :], NEG)
    if blocked is not None:
        bias = bias.masked_fill(blocked, NEG)
    qu = (q + attn.pos_bias_u).transpose(1, 2)  # (B, H, T, d)
    args = (qu, k.transpose(1, 2), v.transpose(1, 2))
    if backend is None:
        out = F.scaled_dot_product_attention(*args, attn_mask=bias, scale=scale)
    else:
        with torch.nn.attention.sdpa_kernel(backend):
            out = F.scaled_dot_product_attention(*args, attn_mask=bias, scale=scale)
    return attn.linear_out(out.transpose(1, 2).reshape(B, T, H * d))
