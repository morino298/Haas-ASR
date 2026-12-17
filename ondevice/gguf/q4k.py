# make_qkx2_quants and quantize_row_q4_K_ref below are ported from ggml v1.2.0
# (https://github.com/ggml-org/ggml, ggml/src/ggml-quants.c), under ggml's licence:
#
# MIT License
#
# Copyright (c) 2023-2026 The ggml authors
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

"""Q4_K quantization in numpy: ggml's ``quantize_row_q4_K_ref`` (no importance matrix).

The ``gguf`` package can dequantize Q4_K but not quantize it, so this ports ggml's
reference quantizer (``ggml/src/ggml-quants.c``: ``make_qkx2_quants`` and
``quantize_row_q4_K_ref``), vectorised over blocks. Sums are taken in a different order
than the C loops, so a block may pick a neighbouring scale. The block layout is ggml's.

Block of 256 weights (144 bytes): fp16 d, fp16 dmin, 12 bytes of packed 6-bit
sub-block scales and mins, 128 bytes of 4-bit values; 8 sub-blocks of 32.
"""

from __future__ import annotations

import numpy as np

QK_K = 256
SUB = 32
F = np.float32


def _make_qkx2(x: np.ndarray, w: np.ndarray, nmax: int, rmin: float, rdelta: float, nstep: int):
    """``make_qkx2_quants`` for rows x [n, 32]: (scale [n], min [n] (as -min), L [n, 32])."""
    xmin = np.minimum(x.min(-1), F(0))
    xmax = x.max(-1)
    sum_w = w.sum(-1)
    sum_x = (w * x).sum(-1)
    span = xmax - xmin
    flat = span == 0
    span = np.where(flat, F(1), span)

    iscale = F(nmax) / span
    scale = F(1) / iscale
    levels = np.clip(np.rint(iscale[:, None] * (x - xmin[:, None])), 0, nmax).astype(F)
    best = (w * (scale[:, None] * levels + xmin[:, None] - x) ** 2).sum(-1)
    best_min = xmin.copy()
    for step in range(nstep + 1):
        # ggml moves the grid's origin to the best min found so far (C's `min = this_min`),
        # so later steps measure from it, not from the block minimum.
        span = np.where(flat, F(1), xmax - best_min)
        iscale = (F(rmin) + F(rdelta) * F(step) + F(nmax)) / span
        aux = np.clip(np.rint(iscale[:, None] * (x - best_min[:, None])), 0, nmax).astype(F)
        sum_l = (w * aux).sum(-1)
        sum_l2 = (w * aux * aux).sum(-1)
        sum_xl = (w * aux * x).sum(-1)
        det = sum_w * sum_l2 - sum_l * sum_l
        with np.errstate(divide="ignore", invalid="ignore"):
            this_scale = (sum_w * sum_xl - sum_x * sum_l) / det
            this_min = (sum_l2 * sum_x - sum_l * sum_xl) / det
            positive = this_min > 0
            this_min = np.where(positive, F(0), this_min)
            this_scale = np.where(positive, sum_xl / sum_l2, this_scale)
            err = (w * (this_scale[:, None] * aux + this_min[:, None] - x) ** 2).sum(-1)
        better = (det > 0) & (err < best) & ~flat
        levels = np.where(better[:, None], aux, levels)
        best = np.where(better, err, best)
        scale = np.where(better, this_scale, scale)
        best_min = np.where(better, this_min, best_min)
    scale = np.where(flat, F(0), scale)
    levels = np.where(flat[:, None], F(0), levels)
    return scale.astype(F), (-best_min).astype(F), levels


def quantize_q4_k(data: np.ndarray) -> np.ndarray:
    """Quantize float rows [..., n] (n a multiple of 256) to Q4_K bytes [..., n / 256 * 144]."""
    data = np.ascontiguousarray(data, dtype=F)
    if data.shape[-1] % QK_K:
        raise ValueError(f"row size {data.shape[-1]} is not a multiple of {QK_K}")
    x = data.reshape(-1, QK_K // SUB, SUB)  # [blocks, 8, 32]
    nb = x.shape[0]

    av_x = np.sqrt((x * x).sum(-1) / F(SUB))
    weights = av_x[..., None] + np.abs(x)
    scales, mins, levels = _make_qkx2(
        x.reshape(-1, SUB), weights.reshape(-1, SUB), 15, -1.0, 0.1, 20
    )
    scales, mins = scales.reshape(nb, 8), mins.reshape(nb, 8)
    levels = levels.reshape(nb, 8, SUB)

    max_scale = np.maximum(scales.max(-1), F(0))
    max_min = np.maximum(mins.max(-1), F(0))
    with np.errstate(divide="ignore"):
        inv_scale = np.where(max_scale > 0, F(63) / max_scale, F(0))
        inv_min = np.where(max_min > 0, F(63) / max_min, F(0))
    ls = np.minimum(np.rint(inv_scale[:, None] * scales), 63).astype(np.uint8)
    lm = np.minimum(np.rint(inv_min[:, None] * mins), 63).astype(np.uint8)

    packed = np.zeros((nb, 12), dtype=np.uint8)
    packed[:, 0:4] = ls[:, 0:4]
    packed[:, 4:8] = lm[:, 0:4]
    packed[:, 8:12] = (ls[:, 4:8] & 0xF) | ((lm[:, 4:8] & 0xF) << 4)
    packed[:, 0:4] |= (ls[:, 4:8] >> 4) << 6
    packed[:, 4:8] |= (lm[:, 4:8] >> 4) << 6

    d = (max_scale / F(63)).astype(np.float16)
    dmin = (max_min / F(63)).astype(np.float16)
    sub_d = d.astype(F)[:, None] * ls.astype(F)
    sub_m = dmin.astype(F)[:, None] * lm.astype(F)
    with np.errstate(divide="ignore", invalid="ignore"):
        requant = np.clip(np.rint((x + sub_m[..., None]) / sub_d[..., None]), 0, 15)
    levels = np.where((sub_d != 0)[..., None], requant, levels).astype(np.uint8)

    flat = levels.reshape(nb, 4, 2, SUB)  # 64-value groups: low nibble first 32, high next 32
    qs = (flat[:, :, 0, :] | (flat[:, :, 1, :] << 4)).reshape(nb, 128)

    out = np.concatenate(
        [d.view(np.uint8).reshape(nb, 2), dmin.view(np.uint8).reshape(nb, 2), packed, qs], axis=1
    )
    return out.reshape(*data.shape[:-1], data.shape[-1] // QK_K * 144)
