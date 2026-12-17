"""Fused 1-step Triton kernel for ``KDAPredictionNetwork`` (decoding only).

During greedy/beam transducer decoding, NeMo invokes ``dec_rnn(y, state)`` with ``U=1``
once per emitted label inside its CUDA-graph label-looping computer. Run as written, each
step launches many small kernels per KDA layer (the projections, the short convolutions,
the recurrence, the gated RMSNorm) and packs and unpacks the state around them, padding
the conv state to the recurrent state's width.

``FusedKDAPredNet`` folds the two-matrix low-rank gate projections (``f_proj``, ``g_proj``)
into a single 16-byte-aligned concatenated input GEMM per layer, runs short-conv1d + SiLU
+ L2-norm + KDA gate + ``[D, D]`` recurrent state update (split into two ``[D/2, D]``
halves for low register pressure) + gated RMSNorm in one Triton kernel reading and writing
the flat NeMo state tensors directly, and keeps the conv state at its own width
(``layout.conv_total``) when the fused path applies, so state copies do not carry the
padding.
"""

from __future__ import annotations

import math
import weakref

import torch
import torch.nn.functional as F

from haas_asr.fast._util import NO_TRITON, has_hooks, prediction_rnn
from haas_asr.fast.weights import Sources
from haas_asr.prednet import KDAPredictionNetwork

try:
    import triton
    import triton.language as tl
except ImportError:  # no CUDA build of PyTorch / Triton (e.g. macOS)
    triton = tl = None


if triton is not None:

    @triton.jit
    def _kda_step_kernel(
        proj_ptr,  # (B, pad_out) bf16: [q, k, v, f, g, beta, (pad)]
        rec_in_ptr,  # (B, rec_stride) bf16
        conv_in_ptr,  # (B, conv_stride) bf16
        rec_out_ptr,  # (B, rec_stride_out) bf16
        conv_out_ptr,  # (B, conv_stride_out) bf16
        o_out_ptr,  # (B, H*D) bf16
        wc_q_ptr,  # (H*D, 4) bf16
        wc_k_ptr,  # (H*D, 4) bf16
        wc_v_ptr,  # (H*D, 4) bf16
        a_log_ptr,  # (H,) fp32
        dt_bias_ptr,  # (H*D,) fp32
        onorm_w_ptr,  # (D,) bf16/fp32
        rec_in_sb,
        conv_in_sb,
        rec_out_sb,
        conv_out_sb,
        proj_sb,
        mask_ptr,  # (B,) int8 when HAS_MASK else unused
        eps: tl.constexpr,
        scale: tl.constexpr,
        H: tl.constexpr,
        D: tl.constexpr,
        HAS_MASK: tl.constexpr = False,
        INPLACE: tl.constexpr = False,
    ):
        """One KDA layer step for a single (b, h) head: short-conv1d(q,k,v) + SiLU +
        L2-norm + KDA decay gate + [D, D] recurrent update + gated RMSNorm. Set
        ``INPLACE=True`` when updating ``rec_in_ptr`` and ``conv_in_ptr`` in place."""
        pid = tl.program_id(0)
        b = (pid // H).to(tl.int64)
        if HAS_MASK:
            if tl.load(mask_ptr + b) == 0:
                return
        h = pid % H

        d = tl.arange(0, D)
        HD: tl.constexpr = H * D
        hd = h * D + d

        # 1. Load raw q, k, f, beta from concatenated projection [B, 5*HD + H (+ pad)]
        p_base = proj_ptr + b * proj_sb
        q_raw = tl.load(p_base + 0 * HD + hd).to(tl.float32)
        k_raw = tl.load(p_base + 1 * HD + hd).to(tl.float32)
        f_raw = tl.load(p_base + 3 * HD + hd).to(tl.float32)
        beta_raw = tl.load(p_base + 5 * HD + h).to(tl.float32)

        # 2. Short conv1d (kernel_size=4, bias=False, activation="silu") for q, k
        # Conv cache layout per batch item: [q(HD, 4), k(HD, 4), v(HD, 4)]
        c_in = conv_in_ptr + b * conv_in_sb
        c_out = c_in if INPLACE else conv_out_ptr + b * conv_out_sb
        q_off = hd.to(tl.int64) * 4
        k_off = (HD + hd).to(tl.int64) * 4
        w_off = hd.to(tl.int64) * 4

        # q conv
        qc1 = tl.load(c_in + q_off + 1).to(tl.float32)
        qc2 = tl.load(c_in + q_off + 2).to(tl.float32)
        qc3 = tl.load(c_in + q_off + 3).to(tl.float32)
        if INPLACE:
            tl.debug_barrier()
        tl.store(c_out + q_off + 0, qc1.to(tl.bfloat16))
        tl.store(c_out + q_off + 1, qc2.to(tl.bfloat16))
        tl.store(c_out + q_off + 2, qc3.to(tl.bfloat16))
        tl.store(c_out + q_off + 3, q_raw.to(tl.bfloat16))
        wq0 = tl.load(wc_q_ptr + w_off + 0).to(tl.float32)
        wq1 = tl.load(wc_q_ptr + w_off + 1).to(tl.float32)
        wq2 = tl.load(wc_q_ptr + w_off + 2).to(tl.float32)
        wq3 = tl.load(wc_q_ptr + w_off + 3).to(tl.float32)
        bq = qc1 * wq0 + qc2 * wq1 + qc3 * wq2 + q_raw * wq3
        bq = (bq * tl.sigmoid(bq)).to(tl.bfloat16).to(tl.float32)

        # k conv
        kc1 = tl.load(c_in + k_off + 1).to(tl.float32)
        kc2 = tl.load(c_in + k_off + 2).to(tl.float32)
        kc3 = tl.load(c_in + k_off + 3).to(tl.float32)
        if INPLACE:
            tl.debug_barrier()
        tl.store(c_out + k_off + 0, kc1.to(tl.bfloat16))
        tl.store(c_out + k_off + 1, kc2.to(tl.bfloat16))
        tl.store(c_out + k_off + 2, kc3.to(tl.bfloat16))
        tl.store(c_out + k_off + 3, k_raw.to(tl.bfloat16))
        wk0 = tl.load(wc_k_ptr + w_off + 0).to(tl.float32)
        wk1 = tl.load(wc_k_ptr + w_off + 1).to(tl.float32)
        wk2 = tl.load(wc_k_ptr + w_off + 2).to(tl.float32)
        wk3 = tl.load(wc_k_ptr + w_off + 3).to(tl.float32)
        bk = kc1 * wk0 + kc2 * wk1 + kc3 * wk2 + k_raw * wk3
        bk = (bk * tl.sigmoid(bk)).to(tl.bfloat16).to(tl.float32)

        # 3. Q/K L2 normalization + scale + KDA decay gate + beta sigmoid
        bq = (bq / tl.sqrt(tl.sum(bq * bq, axis=0) + 1e-6)) * scale
        bk = bk / tl.sqrt(tl.sum(bk * bk, axis=0) + 1e-6)

        a_log = tl.load(a_log_ptr + h).to(tl.float32)
        dt_b = tl.load(dt_bias_ptr + hd).to(tl.float32)
        fg = f_raw + dt_b
        sp = tl.where(fg > 20.0, fg, tl.log(1.0 + tl.exp(fg)))
        gk = -tl.exp(a_log) * sp
        decay = tl.exp(gk)
        beta = tl.sigmoid(beta_raw)

        # 4. Recurrent [D, D] state update in two [D/2, D] halves to keep register pressure low
        #    (STATE_V_FIRST=True: rows=V, cols=K).
        HV_HALF: tl.constexpr = D // 2
        dv0 = tl.arange(0, HV_HALF)
        dv1 = HV_HALF + tl.arange(0, HV_HALF)
        hd0 = h * D + dv0
        hd1 = h * D + dv1
        r_in_b = rec_in_ptr + b * rec_in_sb
        r_out_b = r_in_b if INPLACE else rec_out_ptr + b * rec_out_sb

        # Half 0: rows [0 .. D/2 - 1]
        v_raw0 = tl.load(p_base + 2 * HD + hd0).to(tl.float32)
        v_off0 = (2 * HD + hd0).to(tl.int64) * 4
        w_off0 = hd0.to(tl.int64) * 4
        vc1_0 = tl.load(c_in + v_off0 + 1).to(tl.float32)
        vc2_0 = tl.load(c_in + v_off0 + 2).to(tl.float32)
        vc3_0 = tl.load(c_in + v_off0 + 3).to(tl.float32)
        if INPLACE:
            tl.debug_barrier()
        tl.store(c_out + v_off0 + 0, vc1_0.to(tl.bfloat16))
        tl.store(c_out + v_off0 + 1, vc2_0.to(tl.bfloat16))
        tl.store(c_out + v_off0 + 2, vc3_0.to(tl.bfloat16))
        tl.store(c_out + v_off0 + 3, v_raw0.to(tl.bfloat16))
        bv0 = (
            vc1_0 * tl.load(wc_v_ptr + w_off0 + 0).to(tl.float32)
            + vc2_0 * tl.load(wc_v_ptr + w_off0 + 1).to(tl.float32)
            + vc3_0 * tl.load(wc_v_ptr + w_off0 + 2).to(tl.float32)
            + v_raw0 * tl.load(wc_v_ptr + w_off0 + 3).to(tl.float32)
        )
        bv0 = (bv0 * tl.sigmoid(bv0)).to(tl.bfloat16).to(tl.float32)
        offs0 = h.to(tl.int64) * (D * D) + dv0[:, None] * D + d[None, :]
        bh0 = tl.load(r_in_b + offs0).to(tl.float32)
        bh0 = bh0 * decay[None, :]
        bv0 = (bv0 - tl.sum(bh0 * bk[None, :], axis=1)) * beta
        bh0 = bh0 + bv0[:, None] * bk[None, :]
        bo0 = tl.sum(bh0 * bq[None, :], axis=1)
        if INPLACE:
            tl.debug_barrier()
        tl.store(r_out_b + offs0, bh0.to(tl.bfloat16))

        # Half 1: rows [D/2 .. D - 1]
        v_raw1 = tl.load(p_base + 2 * HD + hd1).to(tl.float32)
        v_off1 = (2 * HD + hd1).to(tl.int64) * 4
        w_off1 = hd1.to(tl.int64) * 4
        vc1_1 = tl.load(c_in + v_off1 + 1).to(tl.float32)
        vc2_1 = tl.load(c_in + v_off1 + 2).to(tl.float32)
        vc3_1 = tl.load(c_in + v_off1 + 3).to(tl.float32)
        if INPLACE:
            tl.debug_barrier()
        tl.store(c_out + v_off1 + 0, vc1_1.to(tl.bfloat16))
        tl.store(c_out + v_off1 + 1, vc2_1.to(tl.bfloat16))
        tl.store(c_out + v_off1 + 2, vc3_1.to(tl.bfloat16))
        tl.store(c_out + v_off1 + 3, v_raw1.to(tl.bfloat16))
        bv1 = (
            vc1_1 * tl.load(wc_v_ptr + w_off1 + 0).to(tl.float32)
            + vc2_1 * tl.load(wc_v_ptr + w_off1 + 1).to(tl.float32)
            + vc3_1 * tl.load(wc_v_ptr + w_off1 + 2).to(tl.float32)
            + v_raw1 * tl.load(wc_v_ptr + w_off1 + 3).to(tl.float32)
        )
        bv1 = (bv1 * tl.sigmoid(bv1)).to(tl.bfloat16).to(tl.float32)
        offs1 = h.to(tl.int64) * (D * D) + dv1[:, None] * D + d[None, :]
        bh1 = tl.load(r_in_b + offs1).to(tl.float32)
        bh1 = bh1 * decay[None, :]
        bv1 = (bv1 - tl.sum(bh1 * bk[None, :], axis=1)) * beta
        bh1 = bh1 + bv1[:, None] * bk[None, :]
        bo1 = tl.sum(bh1 * bq[None, :], axis=1)
        if INPLACE:
            tl.debug_barrier()
        tl.store(r_out_b + offs1, bh1.to(tl.bfloat16))

        # 5. Gated RMSNorm (norm_before_gate=True, activation="sigmoid")
        rstd = tl.rsqrt((tl.sum(bo0 * bo0, axis=0) + tl.sum(bo1 * bo1, axis=0)) / D + eps)
        g_raw0 = tl.load(p_base + 4 * HD + hd0).to(tl.float32)
        g_raw1 = tl.load(p_base + 4 * HD + hd1).to(tl.float32)
        ow0 = tl.load(onorm_w_ptr + dv0).to(tl.float32)
        ow1 = tl.load(onorm_w_ptr + dv1).to(tl.float32)
        tl.store(
            o_out_ptr + b * HD + hd0, ((bo0 * rstd * ow0) * tl.sigmoid(g_raw0)).to(tl.bfloat16)
        )
        tl.store(
            o_out_ptr + b * HD + hd1, ((bo1 * rstd * ow1) * tl.sigmoid(g_raw1)).to(tl.bfloat16)
        )


def _layer_has_hooks(layers) -> bool:
    return has_hooks(m for layer in layers for m in layer.modules())


def check_layers(dec_rnn, head_dims: tuple[int, ...] | None = None) -> str | None:
    """Why ``dec_rnn`` is not a KDA prediction network of the shape the fast steps
    implement (short conv of 4 without bias, square heads of one geometry, sigmoid-gated
    RMSNorm, no hooks), or None if it is. ``head_dims``: the head widths allowed (None:
    any)."""
    if not isinstance(dec_rnn, KDAPredictionNetwork):
        return f"prediction network is {type(dec_rnn).__name__}, not KDAPredictionNetwork"
    if not dec_rnn.layers:
        return "no KDA layers"
    h0 = (dec_rnn.layers[0].num_heads, dec_rnn.layers[0].head_k_dim)
    for i, layer in enumerate(dec_rnn.layers):
        if not getattr(layer, "use_short_conv", False):
            return f"layer {i} has no short conv"
        c_size = getattr(layer, "conv_size", None)
        c_bias = getattr(layer, "conv_bias", False)
        if c_size != 4 or c_bias:
            return f"layer {i} conv_size={c_size}, conv_bias={c_bias}"
        if layer.num_heads != layer.num_v_heads or layer.head_k_dim != layer.head_v_dim:
            return f"layer {i} non-square head geometry"
        if (layer.num_heads, layer.head_k_dim) != h0:
            return f"layer {i} head geometry differs from layer 0"
        if head_dims is not None and layer.head_k_dim not in head_dims:
            return f"layer {i} head_dim={layer.head_k_dim} not in {head_dims}"
        if (
            getattr(layer, "allow_neg_eigval", False)
            or getattr(layer, "lower_bound", None) is not None
        ):
            return f"layer {i} uses allow_neg_eigval or lower_bound"
        if (
            getattr(layer.o_norm, "activation", None) != "sigmoid"
            or getattr(layer.o_norm, "bias", None) is not None
        ):
            return f"layer {i} unsupported o_norm"
        if has_hooks(layer.modules()):
            return f"layer {i} has forward hooks"
    return None


def check(dec_rnn) -> str | None:
    """Why ``dec_rnn`` cannot use ``FusedKDAPredNet``, or None if it can."""
    if triton is None:
        return NO_TRITON
    return check_layers(dec_rnn, head_dims=(32, 64, 128))


def layer_sources(layer) -> list[tuple]:
    """(module, name) of every tensor of one KDA layer that the fast steps derive their
    weights from (see ``weights.Sources``)."""
    return [
        (layer.q_proj, "weight"),
        (layer.k_proj, "weight"),
        (layer.v_proj, "weight"),
        (layer.f_proj[0], "weight"),
        (layer.f_proj[1], "weight"),
        (layer.g_proj[0], "weight"),
        (layer.g_proj[1], "weight"),
        (layer.g_proj[1], "bias"),
        (layer.b_proj, "weight"),
        (layer.q_conv1d, "weight"),
        (layer.k_conv1d, "weight"),
        (layer.v_conv1d, "weight"),
        (layer, "A_log"),
        (layer, "dt_bias"),
        (layer.o_norm, "weight"),
        (layer.o_proj, "weight"),
    ]


def _copy_or_replace(old: torch.Tensor | None, new: torch.Tensor) -> tuple[torch.Tensor, bool]:
    """Update `old` in place when shape, dtype and device match (preserving addresses baked
    into captured CUDA graphs); otherwise return `new` and signal that graphs must reset."""
    if (
        old is not None
        and old.shape == new.shape
        and old.dtype == new.dtype
        and old.device == new.device
    ):
        old.copy_(new)
        return old, False
    return new, old is not None


class FusedKDAPredNet:
    """Fast 1-step inference path for ``KDAPredictionNetwork``."""

    def __init__(self, dec_rnn: KDAPredictionNetwork, model=None):
        why = check(dec_rnn)
        if why:
            raise ValueError(f"fused KDA predictor: {why}")
        self.rnn = dec_rnn
        self._model = weakref.ref(model) if model is not None else None
        self.num_layers = dec_rnn.num_layers
        l0 = dec_rnn.layers[0]
        self.H = int(l0.num_heads)
        self.D = int(l0.head_k_dim)
        self.HD = self.H * self.D
        self.rec_size = dec_rnn.layout.recurrent_size
        self.conv_size = dec_rnn.layout.conv_total
        self.scale = 1.0 / math.sqrt(self.D)
        self.sources = Sources(p for layer in dec_rnn.layers for p in layer_sources(layer))
        self.packed: list[tuple] = []
        self._derive()

    def _reset_decoder_graphs(self) -> None:
        if self._model is None:
            return
        m = self._model()
        if m is None:
            return
        from haas_asr.modes import decoding_computer

        comp = decoding_computer(getattr(m, "decoding", None))
        if comp is not None and hasattr(comp, "reset_cuda_graphs_state"):
            comp.reset_cuda_graphs_state()

    @torch.no_grad()
    def _derive(self) -> None:
        # Build outside inference_mode so later in-place .copy_() updates always succeed.
        with torch.inference_mode(False), torch.no_grad():
            reallocated = False
            new_packed = []
            for idx, layer in enumerate(self.rnn.layers):
                dtype = layer.q_proj.weight.dtype
                # Fold two-layer linear projections f_proj and g_proj (no activation between them).
                wf = (layer.f_proj[1].weight.float() @ layer.f_proj[0].weight.float()).to(dtype)
                wg = (layer.g_proj[1].weight.float() @ layer.g_proj[0].weight.float()).to(dtype)
                w_all = torch.cat(
                    [
                        layer.q_proj.weight,
                        layer.k_proj.weight,
                        layer.v_proj.weight,
                        wf,
                        wg,
                        layer.b_proj.weight,
                    ],
                    dim=0,
                ).contiguous()
                raw_out = w_all.shape[0]
                pad_out = -(-raw_out // 8) * 8  # 16-byte aligned rows keep SM90/SM100 cuBLAS fast
                if pad_out > raw_out:
                    w_pad = torch.zeros((pad_out, w_all.shape[1]), dtype=dtype, device=w_all.device)
                    w_pad[:raw_out] = w_all
                    w_all = w_pad
                b_all = torch.zeros(pad_out, dtype=dtype, device=w_all.device)
                if layer.g_proj[1].bias is not None:
                    b_all[4 * self.HD : 5 * self.HD] = layer.g_proj[1].bias
                wc_q = layer.q_conv1d.weight.squeeze(1).contiguous().clone()
                wc_k = layer.k_conv1d.weight.squeeze(1).contiguous().clone()
                wc_v = layer.v_conv1d.weight.squeeze(1).contiguous().clone()
                a_log = layer.A_log.float().contiguous().clone()
                dt_bias = layer.dt_bias.float().contiguous().clone()
                onorm_w = layer.o_norm.weight.contiguous().clone()
                wo = layer.o_proj.weight.contiguous().clone()
                eps = float(layer.o_norm.eps)

                prev = self.packed[idx] if idx < len(self.packed) else None
                tensors = (w_all, b_all, wc_q, wc_k, wc_v, a_log, dt_bias, onorm_w, wo)
                if prev is not None:
                    prev_t = (*prev[:8], prev[9])
                    kept = []
                    for old_t, cur_t in zip(prev_t, tensors, strict=True):
                        t, moved = _copy_or_replace(old_t, cur_t)
                        reallocated = reallocated or moved
                        kept.append(t)
                    new_packed.append((*kept[:8], eps, kept[8]))
                else:
                    new_packed.append((*tensors[:8], eps, tensors[8]))
            self.packed = new_packed
            self.signature = self.sources.signature()
            if reallocated:
                self._reset_decoder_graphs()

    def sync(self) -> None:
        """Check whether KDA weights changed since last derive and update in place (or reset
        captured decoder graphs if dtype/device changed). Safe to call before graph replay."""
        if (
            not torch.cuda.is_current_stream_capturing()
            and self.sources.signature() != self.signature
        ):
            self._derive()

    def refresh(self) -> None:
        """Remake the packed weights from the prediction network's now."""
        self._derive()

    def _ready_for_bf16_cuda(self, device, dtype) -> bool:
        self.sync()
        if self.rnn.training or torch.is_grad_enabled() or _layer_has_hooks(self.rnn.layers):
            return False
        w_dev, w_dtype = self.packed[0][0].device, self.packed[0][0].dtype
        if w_dev.type != "cuda" or w_dtype != torch.bfloat16:
            return False
        if device is not None:
            req = torch.device(device)
            if req.type != w_dev.type:
                return False
            req_idx = torch.cuda.current_device() if req.index is None else req.index
            if req_idx != w_dev.index:
                return False
        if dtype is not None and dtype != torch.bfloat16:
            return False
        return True

    def empty_state(self, batch_size: int, *, device=None, dtype=None):
        """Slim two-tensor state when the fused path applies (conv width ``conv_total``
        instead of ``layout.width``); falls back to standard width otherwise so NeMo's
        fallback forward never sees a shape mismatch."""
        if self._ready_for_bf16_cuda(device, dtype):
            return (
                torch.zeros(
                    (self.num_layers, batch_size, self.rec_size), device=device, dtype=dtype
                ),
                torch.zeros(
                    (self.num_layers, batch_size, self.conv_size), device=device, dtype=dtype
                ),
            )
        return type(self.rnn).empty_state(self.rnn, batch_size, device=device, dtype=dtype)

    def applies(self, y: torch.Tensor, state) -> bool:
        if (
            self.rnn.training
            or torch.is_grad_enabled()
            or not y.is_cuda
            or y.dtype != torch.bfloat16
            or y.shape[0] != 1
            or state is None
            or _layer_has_hooks(self.rnn.layers)
        ):
            return False
        self.sync()
        return self.packed[0][0].device == y.device and self.packed[0][0].dtype == torch.bfloat16

    def step_layers(
        self,
        x: torch.Tensor,
        rec_in: torch.Tensor,
        conv_in: torch.Tensor,
        rec_out: torch.Tensor,
        conv_out: torch.Tensor,
        o_buf: torch.Tensor,
        *,
        mask: torch.Tensor | None = None,
        inplace: bool = False,
    ) -> torch.Tensor:
        """Run all KDA layers for one decoding step ``x (B, H)`` -> ``(B, H)``. When
        ``mask`` is given (``(B,) int8``), rows with ``mask[b] == 0`` skip state updates."""
        B = x.shape[0]
        has_mask = mask is not None
        for i, (norm, pack) in enumerate(zip(self.rnn.norms, self.packed, strict=True)):
            w_all, b_all, wc_q, wc_k, wc_v, a_log, dt_bias, onorm_w, eps, wo = pack
            proj = F.linear(norm(x), w_all, b_all)
            ri, ci = rec_in[i], conv_in[i]
            ro, co = rec_out[i], conv_out[i]
            _kda_step_kernel[(B * self.H,)](
                proj,
                ri,
                ci,
                ro,
                co,
                o_buf,
                wc_q,
                wc_k,
                wc_v,
                a_log,
                dt_bias,
                onorm_w,
                ri.stride(0),
                ci.stride(0),
                ro.stride(0),
                co.stride(0),
                proj.stride(0),
                mask if has_mask else proj,
                eps=eps,
                scale=self.scale,
                H=self.H,
                D=self.D,
                HAS_MASK=has_mask,
                INPLACE=inplace,
                num_warps=4,
            )
            x = x + F.linear(o_buf, wo)
        if self.rnn.final_norm is not None:
            x = self.rnn.final_norm(x)
        return x

    def __call__(self, y: torch.Tensor, state=None):
        if not self.applies(y, state):
            if state is not None and state[1].shape[-1] < self.rnn.layout.width:
                # Incoming slim state falling back to original forward: preserve incoming width.
                orig_w = state[1].shape[-1]
                wide_conv = F.pad(state[1], (0, self.rnn.layout.width - orig_w))
                out, (rec_n, conv_n) = type(self.rnn).forward(self.rnn, y, (state[0], wide_conv))
                return out, (rec_n, conv_n[..., :orig_w].contiguous())
            return type(self.rnn).forward(self.rnn, y, state)
        x = y[0].contiguous()  # (B, hidden)
        B = x.shape[0]
        rec_in, conv_in = state
        conv_w = conv_in.shape[-1]
        rec_out = torch.empty((self.num_layers, B, self.rec_size), dtype=x.dtype, device=x.device)
        conv_out = torch.empty((self.num_layers, B, conv_w), dtype=x.dtype, device=x.device)
        if conv_w > self.conv_size:
            conv_out[..., self.conv_size :].zero_()
        o_buf = torch.empty((B, self.HD), dtype=x.dtype, device=x.device)
        x = self.step_layers(x, rec_in, conv_in, rec_out, conv_out, o_buf)
        return x.unsqueeze(0), (rec_out, conv_out)


def install(model) -> FusedKDAPredNet | None:
    """Install ``FusedKDAPredNet`` on ``model.decoder.prediction['dec_rnn']`` if applicable."""
    dec_rnn = prediction_rnn(model)
    if dec_rnn is None or check(dec_rnn) is not None:
        return None
    fused = FusedKDAPredNet(dec_rnn, model=model)
    dec_rnn.forward = fused
    dec_rnn.empty_state = fused.empty_state
    dec_rnn._fused_kda = fused
    fused._reset_decoder_graphs()
    return fused
