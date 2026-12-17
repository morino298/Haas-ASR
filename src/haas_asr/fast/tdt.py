"""Masked in-place CUDA-graph TDT greedy decoder for KDA transducers.

NeMo's ``GreedyBatchedTDTLabelLoopingComputer`` updates the full batch on every decoding
step: it copies the whole recurrent + conv state through ``batch_replace_states_mask``,
runs the KDA predictor on blank and finished clips too, does its bookkeeping in many small
kernels, and runs the joint output GEMM at the joint's own width, which cuBLAS handles
more slowly when it is not a multiple of 8.

``FastTDTDecoder`` replaces the plain greedy TDT loop (no fusion models, no per-stream
biasing, no alignments/confidence requested) with a short fixed step captured in an
``N``-step CUDA graph chunk:

1. ``_gather_add_relu_kernel``: gather ``enc_proj[b, t[b]]``, add ``dec_out[b]``, ReLU.
2. ``F.linear`` with the joint output weight padded to a multiple of 8 (16-byte aligned).
3. ``_tdt_step_kernel``: fused vocab/blank argmax, duration lookup, token write, frame
   advance, ``max_symbols`` guard, overflow detection, and ``active_any`` flag.
4. ``F.embedding`` (using the mode-folded embedding table) + masked in-place
   ``FusedKDAPredNet.step_layers(..., inplace=True)`` + ``project_prednet`` +
   ``_masked_copy_rows_kernel``.

Any unsupported configuration (vocabulary boosting, fusion models, alignments/confidence,
beam decoding, training/grad mode, hooks, ultra-long clips exceeding ``max_time_cap``, or
output-length overflow) transparently falls back to NeMo's ``rnnt_decoder_predictions_tensor``.
"""

from __future__ import annotations

import contextlib
import weakref

import torch
import torch.nn.functional as F

from haas_asr.fast._tdt_common import (
    Detokenizer,
    check_decoding,
    check_joint,
    decoder_sources,
    greedy_params,
)
from haas_asr.fast._util import NO_TRITON, next_pow2, prediction_rnn
from haas_asr.fast.weights import Sources
from haas_asr.modes import decoding_computer

try:
    import triton
    import triton.language as tl
except ImportError:  # no CUDA build of PyTorch / Triton (e.g. macOS)
    triton = tl = None


if triton is not None:

    @triton.jit
    def _gather_add_relu_kernel(
        enc_ptr,  # (B, T_max, J) bf16
        dec_ptr,  # (B, J) bf16
        t_ptr,  # (B,) int32
        len_ptr,  # (B,) int32
        out_ptr,  # (B, J) bf16
        T_max,
        J: tl.constexpr,
        BJ: tl.constexpr,
    ):
        b = tl.program_id(0).to(tl.int64)
        t = tl.load(t_ptr + b)
        ln = tl.load(len_ptr + b)
        if t >= ln:
            return
        j = tl.arange(0, BJ)
        jm = j < J
        e = tl.load(enc_ptr + (b * T_max + t) * J + j, mask=jm, other=0.0)
        d = tl.load(dec_ptr + b * J + j, mask=jm, other=0.0)
        s = (e.to(tl.float32) + d.to(tl.float32)).to(tl.bfloat16)
        y = tl.where(s > 0.0, s, 0.0)
        tl.store(out_ptr + b * J + j, y, mask=jm)

    @triton.jit
    def _tdt_step_kernel(
        logits_ptr,  # (B, stride_l) bf16: [0..V_WITH_BLANK-1] vocab+blank, then N_DUR durs
        dur_table_ptr,  # (N_DUR,) int32 duration values
        t_ptr,  # (B,) int32, updated in place
        len_ptr,  # (B,) int32
        sym_cnt_ptr,  # (B,) int32, updated in place
        out_len_ptr,  # (B,) int32, updated in place
        out_tok_ptr,  # (B, max_out) int32
        last_tok_ptr,  # (B,) int64 input token for predictor
        need_pred_ptr,  # (B,) int8 (1 if emitted non-blank, else 0)
        active_any_ptr,  # (1,) int32 (set to 1 if any clip still active after step)
        overflow_ptr,  # (1,) int32 (set to 1 if any clip exceeds max_out)
        stride_l,
        max_out,
        V_WITH_BLANK: tl.constexpr,
        BLANK_ID: tl.constexpr,
        N_DUR: tl.constexpr,
        MAX_SYM: tl.constexpr,  # 0 means unlimited
        BLOCK_V: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        b = tl.program_id(0).to(tl.int64)
        t = tl.load(t_ptr + b)
        ln = tl.load(len_ptr + b)
        if t >= ln:
            tl.store(need_pred_ptr + b, 0)
            return

        row = logits_ptr + b * stride_l
        v = tl.arange(0, BLOCK_V)
        vm = v < V_WITH_BLANK
        vals = tl.load(row + v, mask=vm, other=-1e9).to(tl.float32)
        best_v = tl.argmax(vals, axis=0)

        dv = tl.arange(0, BLOCK_D)
        dm = dv < N_DUR
        dvals = tl.load(row + V_WITH_BLANK + dv, mask=dm, other=-1e9).to(tl.float32)
        dur_idx = tl.argmax(dvals, axis=0)
        dur = tl.load(dur_table_ptr + dur_idx)

        if best_v == BLANK_ID:
            step = tl.where(dur == 0, 1, dur)
            t_new = t + step
            tl.store(t_ptr + b, t_new)
            tl.store(sym_cnt_ptr + b, 0)
            tl.store(need_pred_ptr + b, 0)
            if t_new < ln:
                tl.atomic_max(active_any_ptr, 1)
        else:
            ol = tl.load(out_len_ptr + b)
            if ol < max_out:
                tl.store(out_tok_ptr + b * max_out + ol, best_v.to(tl.int32))
                tl.store(out_len_ptr + b, ol + 1)
            else:
                tl.atomic_max(overflow_ptr, 1)
            tl.store(last_tok_ptr + b, best_v.to(tl.int64))
            tl.store(need_pred_ptr + b, 1)

            if dur > 0:
                t_new = t + dur
                tl.store(t_ptr + b, t_new)
                tl.store(sym_cnt_ptr + b, 0)
            else:
                sc = tl.load(sym_cnt_ptr + b) + 1
                if MAX_SYM > 0 and sc >= MAX_SYM:
                    t_new = t + 1
                    tl.store(t_ptr + b, t_new)
                    tl.store(sym_cnt_ptr + b, 0)
                else:
                    t_new = t
                    tl.store(sym_cnt_ptr + b, sc)
            if t_new < ln:
                tl.atomic_max(active_any_ptr, 1)

    @triton.jit
    def _masked_copy_rows_kernel(src_ptr, dst_ptr, mask_ptr, D: tl.constexpr, BD: tl.constexpr):
        b = tl.program_id(0).to(tl.int64)
        if tl.load(mask_ptr + b) == 0:
            return
        d = tl.arange(0, BD)
        dm = d < D
        v = tl.load(src_ptr + b * D + d, mask=dm, other=0.0)
        tl.store(dst_ptr + b * D + d, v, mask=dm)


def check(model) -> str | None:
    """Why ``model`` cannot use ``FastTDTDecoder``, or None if it can."""
    if triton is None:
        return NO_TRITON
    p = next(model.parameters(), None)
    if p is None or p.device.type != "cuda":
        return "model is not on CUDA"
    if p.dtype != torch.bfloat16:
        return f"weights are {p.dtype}, FastTDTDecoder expects bfloat16"
    why = check_decoding(model)
    if why:
        return why
    if getattr(prediction_rnn(model), "_fused_kda", None) is None:
        return "fused KDA prediction network is not installed"
    why = check_joint(model)
    if why:
        return why
    jlin = model.joint.joint_net[-1]
    if int(model.decoder.blank_idx) + 1 > 32768 or jlin.in_features > 4096:
        return "vocab or joint width exceeds Triton kernel limits"
    return None


def _graph_tensor_ptrs(model) -> tuple[int, ...]:
    """Addresses of every model tensor baked directly into the captured CUDA graph."""
    rnn = model.decoder.prediction["dec_rnn"]
    fk = rnn._fused_kda
    ptrs: list[int] = []
    for norm in rnn.norms:
        for t in (norm.weight, norm.bias):
            ptrs.append(t.data_ptr() if t is not None else 0)
    if rnn.final_norm is not None:
        for t in (rnn.final_norm.weight, rnn.final_norm.bias):
            ptrs.append(t.data_ptr() if t is not None else 0)
    for t in (model.joint.pred.weight, model.joint.pred.bias):
        ptrs.append(t.data_ptr() if t is not None else 0)
    for pack in fk.packed:
        for item in pack:
            if isinstance(item, torch.Tensor):
                ptrs.append(item.data_ptr())
    return tuple(ptrs)


class FastTDTDecoder:
    """Greedy TDT decoding of a KDA transducer as a masked in-place CUDA-graph loop.

    ``max_batch``: rows decoded at once (larger calls are decoded in chunks of it).
    ``max_time``: encoder frames the buffers start with; they grow, up to
    ``max_time_cap``, when a longer call arrives (longer ones go to NeMo's decoder).
    ``max_out``: tokens kept per clip (a clip that emits more goes to NeMo's decoder).
    ``chunk_steps``: decoding steps per CUDA-graph replay."""

    def __init__(
        self,
        model,
        *,
        max_batch: int = 512,
        max_time: int = 512,
        max_time_cap: int = 1024,
        max_out: int = 1024,
        chunk_steps: int = 8,
    ):
        why = check(model)
        if why:
            raise ValueError(f"FastTDTDecoder: {why}")
        self._model = weakref.ref(model)
        self.max_batch = max(int(max_batch), 1)
        self.max_time_cap = max(int(max_time_cap), int(max_time), 1)
        self.max_time = min(max(int(max_time), 1), self.max_time_cap)
        self.max_out = max(int(max_out), 1)
        self.chunk_steps = max(int(chunk_steps), 1)

        comp = decoding_computer(model.decoding)
        self.blank_id = int(model.decoder.blank_idx)
        self.v_with_blank = self.blank_id + 1
        self.block_v = next_pow2(self.v_with_blank)
        durs, self.max_sym = greedy_params(comp)
        self.n_dur = len(durs)
        self.block_d = next_pow2(max(self.n_dur, 2))

        jlin = model.joint.joint_net[-1]
        self.J = int(jlin.in_features)
        self.BJ = next_pow2(self.J)
        self.j_raw = int(jlin.out_features)
        self.j_pad = -(-self.j_raw // 8) * 8

        self.sources = Sources(decoder_sources(model))
        self.dev = next(model.parameters()).device
        self.dtype = next(model.parameters()).dtype
        self._durs = durs
        self._sig = None
        self._mode = None
        self._kda_sig = None
        self._graph_ptrs: tuple[int, ...] = ()
        self._detok = Detokenizer()
        self.graph: torch.cuda.CUDAGraph | None = None

        self._allocate_and_capture(model)

    def _allocate_and_capture(self, model) -> None:
        dev = next(model.parameters()).device
        dtype = next(model.parameters()).dtype
        self.dev = dev
        self.dtype = dtype
        fk = model.decoder.prediction["dec_rnn"]._fused_kda
        B = self.max_batch

        with torch.inference_mode(False), torch.no_grad():
            self.dur_table = torch.tensor(self._durs, dtype=torch.int32, device=dev)
            self.jw = torch.zeros((self.j_pad, self.J), dtype=dtype, device=dev)
            self.jb = torch.zeros(self.j_pad, dtype=dtype, device=dev)
            self.embed_table = model.decoder.prediction["embed"].weight.detach().clone()

            self.enc_buf = torch.zeros((B, self.max_time, self.J), dtype=dtype, device=dev)
            self.len_buf = torch.zeros(B, dtype=torch.int32, device=dev)
            self.t_buf = torch.zeros(B, dtype=torch.int32, device=dev)
            self.sym_buf = torch.zeros(B, dtype=torch.int32, device=dev)
            self.out_len_buf = torch.zeros(B, dtype=torch.int32, device=dev)
            self.out_tok_buf = torch.zeros((B, self.max_out), dtype=torch.int32, device=dev)
            self.last_tok_buf = torch.zeros(B, dtype=torch.int64, device=dev)
            self.need_pred_buf = torch.zeros(B, dtype=torch.int8, device=dev)
            self.active_any_buf = torch.zeros(1, dtype=torch.int32, device=dev)
            self.overflow_buf = torch.zeros(1, dtype=torch.int32, device=dev)
            self.active_host = torch.zeros(1, dtype=torch.int32, pin_memory=True)
            self.overflow_host = torch.zeros(1, dtype=torch.int32, pin_memory=True)

            self.joint_in_buf = torch.zeros((B, self.J), dtype=dtype, device=dev)
            self.dec_out_buf = torch.zeros((B, self.J), dtype=dtype, device=dev)
            self.o_buf = torch.zeros((B, fk.HD), dtype=dtype, device=dev)
            self.rec_state = torch.zeros((fk.num_layers, B, fk.rec_size), dtype=dtype, device=dev)
            self.conv_state = torch.zeros((fk.num_layers, B, fk.conv_size), dtype=dtype, device=dev)

            self.dec_out_init = torch.zeros((B, self.J), dtype=dtype, device=dev)
            self.rec_init = torch.zeros((fk.num_layers, B, fk.rec_size), dtype=dtype, device=dev)
            self.conv_init = torch.zeros((fk.num_layers, B, fk.conv_size), dtype=dtype, device=dev)

            self.host_len = torch.empty(B, dtype=torch.int32, pin_memory=True)
            self.host_tok = torch.empty((B, self.max_out), dtype=torch.int32, pin_memory=True)

        self._copy_weights_and_init(model)
        self._capture(model)

    def _copy_weights_and_init(self, model) -> None:
        fk = model.decoder.prediction["dec_rnn"]._fused_kda
        jlin = model.joint.joint_net[-1]
        embed = model.decoder.prediction["embed"]
        dev = self.dev
        dec_train, joint_train = model.decoder.training, model.joint.training
        try:
            model.decoder.eval()
            model.joint.eval()
            with torch.inference_mode(False), torch.no_grad():
                self.jw[: self.j_raw].copy_(jlin.weight.detach())
                self.jb.zero_()
                if jlin.bias is not None:
                    self.jb[: self.j_raw].copy_(jlin.bias.detach())

                mode_ctx = (
                    model._mode_decode(dev)
                    if hasattr(model, "_mode_decode")
                    else contextlib.nullcontext()
                )
                with mode_ctx:
                    if (
                        getattr(model, "_fold_active", False)
                        and getattr(model, "_fold_table", None) is not None
                    ):
                        self.embed_table.copy_(model._fold_table)
                    elif hasattr(model, "mode_tags"):
                        prednet_term = model.mode_tags.prednet_term
                        term = model._tags_on(dev).to(prednet_term.dtype) @ prednet_term
                        torch.add(embed.weight, term.to(embed.weight.dtype), out=self.embed_table)
                    else:
                        self.embed_table.copy_(embed.weight)

                    sos = torch.full((1, 1), self.blank_id, dtype=torch.long, device=dev)
                    dec_o0, st0, *_ = model.decoder.predict(
                        sos,
                        model.decoder.initialize_state(self.enc_buf[:1]),
                        add_sos=False,
                        batch_size=1,
                    )
                    dec_o0 = model.joint.project_prednet(dec_o0).squeeze(1)  # (1, J)
                    self.dec_out_init.copy_(dec_o0.expand(self.max_batch, -1))
                    self.rec_init.copy_(st0[0].expand(-1, self.max_batch, -1))
                    self.conv_init.copy_(
                        st0[1][:, :, : fk.conv_size].expand(-1, self.max_batch, -1)
                    )
        finally:
            model.decoder.train(dec_train)
            model.joint.train(joint_train)

        self._sig = self.sources.signature()
        self._mode = getattr(model, "mode", None)
        self._kda_sig = fk.signature

    def _sync_weights_and_mode(self, model, *, force: bool = False) -> None:
        fk = model.decoder.prediction["dec_rnn"]._fused_kda
        fk.sync()
        p0 = next(model.parameters())
        if p0.device != self.dev or p0.dtype != self.dtype:
            self._allocate_and_capture(model)
            return
        ptrs = _graph_tensor_ptrs(model)
        if self.graph is None or ptrs != self._graph_ptrs:
            # A tensor read inside the CUDA graph changed storage address: re-copy and re-capture.
            self._copy_weights_and_init(model)
            self._capture(model)
            return
        sig = self.sources.signature()
        mode = getattr(model, "mode", None)
        if not force and sig == self._sig and mode == self._mode and fk.signature == self._kda_sig:
            return
        self._copy_weights_and_init(model)

    def refresh(self) -> None:
        """Copy the model's weights and current mode into the decoder's buffers now."""
        m = self._model()
        if m is not None and check(m) is None:
            self._sync_weights_and_mode(m, force=True)

    def _one_step(self, model) -> None:
        B = self.max_batch
        fk = model.decoder.prediction["dec_rnn"]._fused_kda
        _gather_add_relu_kernel[(B,)](
            self.enc_buf,
            self.dec_out_buf,
            self.t_buf,
            self.len_buf,
            self.joint_in_buf,
            self.max_time,
            J=self.J,
            BJ=self.BJ,
            num_warps=4,
        )
        logits = F.linear(self.joint_in_buf, self.jw, self.jb)
        _tdt_step_kernel[(B,)](
            logits,
            self.dur_table,
            self.t_buf,
            self.len_buf,
            self.sym_buf,
            self.out_len_buf,
            self.out_tok_buf,
            self.last_tok_buf,
            self.need_pred_buf,
            self.active_any_buf,
            self.overflow_buf,
            self.j_pad,
            self.max_out,
            V_WITH_BLANK=self.v_with_blank,
            BLANK_ID=self.blank_id,
            N_DUR=self.n_dur,
            MAX_SYM=self.max_sym,
            BLOCK_V=self.block_v,
            BLOCK_D=self.block_d,
            num_warps=8,
        )
        x = F.embedding(self.last_tok_buf, self.embed_table)
        x = fk.step_layers(
            x,
            self.rec_state,
            self.conv_state,
            self.rec_state,
            self.conv_state,
            self.o_buf,
            mask=self.need_pred_buf,
            inplace=True,
        )
        dec_proj = model.joint.project_prednet(x)
        _masked_copy_rows_kernel[(B,)](
            dec_proj, self.dec_out_buf, self.need_pred_buf, D=self.J, BD=self.BJ, num_warps=4
        )

    def _capture(self, model) -> None:
        s = torch.cuda.Stream(device=self.dev)
        s.wait_stream(torch.cuda.current_stream(self.dev))
        with torch.inference_mode(), torch.cuda.stream(s):
            for _ in range(2):
                self.active_any_buf.zero_()
                for _ in range(self.chunk_steps):
                    self._one_step(model)
        torch.cuda.current_stream(self.dev).wait_stream(s)

        self.graph = torch.cuda.CUDAGraph()
        with torch.inference_mode(), torch.cuda.graph(self.graph, stream=s):
            for k in range(self.chunk_steps):
                if k == self.chunk_steps - 1:
                    self.active_any_buf.zero_()
                self._one_step(model)
            self.active_host.copy_(self.active_any_buf, non_blocking=True)
        self._graph_ptrs = _graph_tensor_ptrs(model)

    def _applies(self, model, E: torch.Tensor, partial_hypotheses) -> bool:
        if (
            partial_hypotheses is not None
            or model.training
            or torch.is_grad_enabled()
            or not E.is_cuda
            or E.dtype != torch.bfloat16
            or E.device != self.dev
            or E.shape[-1] > self.max_time_cap
        ):
            return False
        if check(model) is not None:
            return False
        return greedy_params(decoding_computer(model.decoding)) == (self._durs, self.max_sym)

    @torch.inference_mode()
    def _decode_chunk(
        self, model, E_chunk: torch.Tensor, L_chunk: torch.Tensor
    ) -> list[str] | None:
        B, _, T = E_chunk.shape
        if T == 0:
            return [""] * B
        if T > self.max_time:
            self.max_time = min(max(T, self.max_time * 2), self.max_time_cap)
            self._allocate_and_capture(model)

        E_proj = model.joint.project_encoder(E_chunk.transpose(1, 2))
        self.enc_buf[:B, :T].copy_(E_proj)
        self.len_buf[:B].copy_(L_chunk.to(torch.int32))
        if B < self.max_batch:
            self.len_buf[B:].zero_()
        self.t_buf.zero_()
        self.sym_buf.zero_()
        self.out_len_buf.zero_()
        self.overflow_buf.zero_()
        self.dec_out_buf.copy_(self.dec_out_init)
        self.rec_state.copy_(self.rec_init)
        self.conv_state.copy_(self.conv_init)

        stream = torch.cuda.current_stream(self.dev)
        while True:
            self.graph.replay()
            stream.synchronize()
            if self.active_host.item() == 0:
                break

        self.host_len[:B].copy_(self.out_len_buf[:B], non_blocking=True)
        self.overflow_host.copy_(self.overflow_buf, non_blocking=True)
        stream.synchronize()
        if self.overflow_host.item() != 0:
            return None  # caller falls back to NeMo (never truncate)
        lens = self.host_len[:B].tolist()
        m = max(lens, default=0)
        if m == 0:
            return [""] * B
        self.host_tok[:B, :m].copy_(self.out_tok_buf[:B, :m], non_blocking=True)
        stream.synchronize()
        toks = self.host_tok[:B, :m].tolist()
        seqs = [toks[i][: lens[i]] for i in range(B)]
        return self._detok(model.decoding, seqs)

    @torch.inference_mode()
    def try_decode(
        self, E: torch.Tensor, L: torch.Tensor, partial_hypotheses=None
    ) -> list[str] | None:
        """Decode ``(E, L)`` with the custom CUDA-graph TDT path, or return ``None`` if
        NeMo's decoder should handle this call."""
        model = self._model()
        if model is None or not self._applies(model, E, partial_hypotheses):
            return None
        self._sync_weights_and_mode(model)
        B = E.shape[0]
        if B <= self.max_batch:
            return self._decode_chunk(model, E, L)
        out: list[str] = []
        for s in range(0, B, self.max_batch):
            e = min(s + self.max_batch, B)
            res = self._decode_chunk(model, E[s:e], L[s:e])
            if res is None:
                return None
            out.extend(res)
        return out
