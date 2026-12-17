"""Fast active-row CPU TDT greedy decoder for KDA transducers (Haas-ja-v1.0 and v1.5).

NeMo's ``GreedyBatchedTDTLabelLoopingComputer`` on CPU still updates every row in the
batch on every step (running the KDA prediction network on blank and finished clips and
copying the padded state tensors through ``batch_replace_states_mask``).

``FastCPUTDTDecoder`` pre-folds each KDA layer's 8 projections into a single float32
GEMM, keeps slim ``[L, B, 3, HD, 4]`` conv state and ``[L, B, H, D, D]`` recurrent
state, caches the mode-folded embedding table and blank initial state, and runs both the
joint projection and the KDA prediction network **only on active / non-blank rows**.
Works on CPU and Apple Silicon MPS encoder outputs (moving only the small ``[B, D, T]``
encoder output to CPU float32). Any unsupported configuration (phrase boosting, fusion
models, beam decoding, alignments/confidence, foreign hooks) transparently falls back
to NeMo's ``rnnt_decoder_predictions_tensor``.
"""

from __future__ import annotations

import math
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
from haas_asr.fast._util import prediction_rnn
from haas_asr.fast.kda import check_layers, layer_sources
from haas_asr.fast.weights import Sources
from haas_asr.modes import decoding_computer


def check(model) -> str | None:
    """Why ``model`` cannot use ``FastCPUTDTDecoder``, or None if it can."""
    return check_decoding(model) or check_layers(prediction_rnn(model)) or check_joint(model)


def _sources(model) -> list[tuple]:
    rnn = model.decoder.prediction["dec_rnn"]
    return decoder_sources(model) + [p for layer in rnn.layers for p in layer_sources(layer)]


def _f32(t: torch.Tensor) -> torch.Tensor:
    """``t`` as a float32 tensor on the CPU, detached."""
    return t.detach().to(device="cpu", dtype=torch.float32)


class FastCPUTDTDecoder:
    """Active-row float32 CPU TDT greedy decoder with folded KDA weights."""

    def __init__(self, model):
        why = check(model)
        if why:
            raise ValueError(f"FastCPUTDTDecoder: {why}")
        self._model = weakref.ref(model)
        comp = decoding_computer(model.decoding)
        self.blank_id = int(model.decoder.blank_idx)
        self.v_with_blank = self.blank_id + 1
        self._durs, self.max_sym = greedy_params(comp)

        rnn = model.decoder.prediction["dec_rnn"]
        self.num_layers = len(rnn.layers)
        l0 = rnn.layers[0]
        self.H = int(l0.num_heads)
        self.D = int(l0.head_k_dim)
        self.HD = self.H * self.D
        self.scale = 1.0 / math.sqrt(self.D)

        self.sources = Sources(_sources(model))
        self._sig = None
        self._mode = None
        self._detok = Detokenizer()

        self.embed_w: torch.Tensor | None = None
        self.enc_w: torch.Tensor | None = None
        self.enc_b: torch.Tensor | None = None
        self.pred_w: torch.Tensor | None = None
        self.pred_b: torch.Tensor | None = None
        self.j_w: torch.Tensor | None = None
        self.j_b: torch.Tensor | None = None
        self.folded: list[tuple] = []
        self.fn_w: torch.Tensor | None = None
        self.fn_b: torch.Tensor | None = None
        self.fn_eps: float = 1e-5
        self.rec_init: torch.Tensor | None = None
        self.conv_init: torch.Tensor | None = None
        self.dec_init: torch.Tensor | None = None

        self._sync_weights_and_mode(model, force=True)

    @torch.no_grad()
    def _sync_weights_and_mode(self, model, *, force: bool = False) -> None:
        sig = self.sources.signature()
        mode = getattr(model, "mode", None)
        if not force and sig == self._sig and mode == self._mode:
            return

        embed = model.decoder.prediction["embed"]
        embed_w = _f32(embed.weight)
        if hasattr(model, "mode_tags"):
            prednet_term = _f32(model.mode_tags.prednet_term)
            tags = model._tags_on(torch.device("cpu")).to(dtype=torch.float32)
            embed_w = embed_w + (tags @ prednet_term)
        self.embed_w = embed_w.contiguous()

        joint = model.joint
        self.enc_w = _f32(joint.enc.weight).contiguous()
        self.enc_b = _f32(joint.enc.bias).contiguous() if joint.enc.bias is not None else None
        self.pred_w = _f32(joint.pred.weight).contiguous()
        self.pred_b = _f32(joint.pred.bias).contiguous() if joint.pred.bias is not None else None
        jlin = joint.joint_net[-1]
        self.j_w = _f32(jlin.weight).contiguous()
        self.j_b = _f32(jlin.bias).contiguous() if jlin.bias is not None else None

        rnn = model.decoder.prediction["dec_rnn"]
        H, D, HD = self.H, self.D, self.HD
        folded = []
        for li, layer in enumerate(rnn.layers):
            wf = _f32(layer.f_proj[1].weight) @ _f32(layer.f_proj[0].weight)
            wg = _f32(layer.g_proj[1].weight) @ _f32(layer.g_proj[0].weight)
            w_all = torch.cat(
                [
                    _f32(layer.q_proj.weight),
                    _f32(layer.k_proj.weight),
                    _f32(layer.v_proj.weight),
                    wf,
                    wg,
                    _f32(layer.b_proj.weight),
                ],
                dim=0,
            ).contiguous()
            b_all = torch.zeros(w_all.shape[0], dtype=torch.float32)
            if layer.g_proj[1].bias is not None:
                b_all[4 * HD : 5 * HD] = _f32(layer.g_proj[1].bias)
            wc_q = _f32(layer.q_conv1d.weight[:, 0, :]).contiguous()
            wc_k = _f32(layer.k_conv1d.weight[:, 0, :]).contiguous()
            wc_v = _f32(layer.v_conv1d.weight[:, 0, :]).contiguous()
            neg_exp_a = (-_f32(layer.A_log).exp()).view(1, H, 1).contiguous()
            dt_b = _f32(layer.dt_bias).view(1, H, D).contiguous()
            onorm_w = _f32(layer.o_norm.weight).contiguous()
            onorm_eps = float(layer.o_norm.eps)
            w_o = _f32(layer.o_proj.weight).contiguous()
            norm = rnn.norms[li]
            nw = _f32(norm.weight).contiguous()
            nb = _f32(norm.bias).contiguous() if norm.bias is not None else None
            neps = float(norm.eps)
            folded.append(
                (
                    w_all,
                    b_all,
                    wc_q,
                    wc_k,
                    wc_v,
                    neg_exp_a,
                    dt_b,
                    onorm_w,
                    onorm_eps,
                    w_o,
                    nw,
                    nb,
                    neps,
                )
            )
        self.folded = folded
        if rnn.final_norm is not None:
            self.fn_w = _f32(rnn.final_norm.weight).contiguous()
            self.fn_b = (
                _f32(rnn.final_norm.bias).contiguous() if rnn.final_norm.bias is not None else None
            )
            self.fn_eps = float(rnn.final_norm.eps)
        else:
            self.fn_w = self.fn_b = None

        # Precompute 1-row blank start state once per weight/mode revision.
        rec_1 = torch.zeros(self.num_layers, 1, H, D, D, dtype=torch.float32)
        conv_1 = torch.zeros(self.num_layers, 1, 3, HD, 4, dtype=torch.float32)
        self.dec_init = self._step_kda(
            self.embed_w[self.blank_id : self.blank_id + 1], rec_1, conv_1
        )
        self.rec_init = rec_1
        self.conv_init = conv_1
        self._sig = sig
        self._mode = mode

    def refresh(self) -> None:
        """Remake the folded float32 weights and the start state from the model's now."""
        m = self._model()
        if m is not None and check(m) is None:
            self._sync_weights_and_mode(m, force=True)

    def _step_kda(
        self, x: torch.Tensor, rec_st: torch.Tensor, conv_st: torch.Tensor
    ) -> torch.Tensor:
        M = x.shape[0]
        H, D, HD = self.H, self.D, self.HD
        scale = self.scale
        for li in range(self.num_layers):
            (
                w_all,
                b_all,
                wc_q,
                wc_k,
                wc_v,
                neg_exp_a,
                dt_b,
                onorm_w,
                onorm_eps,
                w_o,
                nw,
                nb,
                neps,
            ) = self.folded[li]
            xn = F.layer_norm(x, (x.shape[-1],), nw, nb, neps)
            proj = F.linear(xn, w_all, b_all)
            q_raw = proj[:, 0:HD]
            k_raw = proj[:, HD : 2 * HD]
            v_raw = proj[:, 2 * HD : 3 * HD]
            f_raw = proj[:, 3 * HD : 4 * HD].view(M, H, D)
            g_raw = proj[:, 4 * HD : 5 * HD].view(M, H, D)
            beta = torch.sigmoid(proj[:, 5 * HD : 5 * HD + H])

            c = conv_st[li]  # [M, 3, HD, 4]
            c_q, c_k, c_v = c[:, 0], c[:, 1], c[:, 2]
            q = F.silu(
                c_q[:, :, 1] * wc_q[:, 0]
                + c_q[:, :, 2] * wc_q[:, 1]
                + c_q[:, :, 3] * wc_q[:, 2]
                + q_raw * wc_q[:, 3]
            )
            k = F.silu(
                c_k[:, :, 1] * wc_k[:, 0]
                + c_k[:, :, 2] * wc_k[:, 1]
                + c_k[:, :, 3] * wc_k[:, 2]
                + k_raw * wc_k[:, 3]
            )
            v_c = F.silu(
                c_v[:, :, 1] * wc_v[:, 0]
                + c_v[:, :, 2] * wc_v[:, 1]
                + c_v[:, :, 3] * wc_v[:, 2]
                + v_raw * wc_v[:, 3]
            )
            c[:, :, :, :3] = c[:, :, :, 1:].clone()
            c[:, 0, :, 3] = q_raw
            c[:, 1, :, 3] = k_raw
            c[:, 2, :, 3] = v_raw

            qf = q.view(M, H, D)
            kf = k.view(M, H, D)
            vf = v_c.view(M, H, D)
            qf = qf * (torch.rsqrt((qf * qf).sum(-1, keepdim=True) + 1e-6) * scale)
            kf = kf * torch.rsqrt((kf * kf).sum(-1, keepdim=True) + 1e-6)
            decay = (neg_exp_a * F.softplus(f_raw + dt_b)).exp()

            st = rec_st[li]  # [M, H, D, D]
            st.mul_(decay.unsqueeze(-2))
            delta = (vf - torch.matmul(st, kf.unsqueeze(-1)).squeeze(-1)) * beta.unsqueeze(-1)
            st.add_(delta.unsqueeze(-1) * kf.unsqueeze(-2))
            o = torch.matmul(st, qf.unsqueeze(-1)).squeeze(-1)

            o = o * torch.rsqrt((o * o).mean(-1, keepdim=True) + onorm_eps)
            o = (o * onorm_w * torch.sigmoid(g_raw)).reshape(M, HD)
            x = x + F.linear(o, w_o)
        if self.fn_w is not None:
            x = F.layer_norm(x, (x.shape[-1],), self.fn_w, self.fn_b, self.fn_eps)
        return F.linear(x, self.pred_w, self.pred_b)

    def _applies(self, model, partial_hypotheses) -> bool:
        if partial_hypotheses is not None or model.training or torch.is_grad_enabled():
            return False
        if check(model) is not None:
            return False
        return greedy_params(decoding_computer(model.decoding)) == (self._durs, self.max_sym)

    @torch.inference_mode()
    def try_decode(
        self, E: torch.Tensor, L: torch.Tensor, partial_hypotheses=None
    ) -> list[str] | None:
        """Decode ``(E, L)`` with the active-row CPU TDT path, or return ``None`` if NeMo's
        decoder should handle this call."""
        model = self._model()
        if model is None or not self._applies(model, partial_hypotheses):
            return None
        self._sync_weights_and_mode(model)
        B, _, T_max = E.shape
        if B == 0:
            return []
        if T_max == 0:
            return [""] * B

        E_cpu = _f32(E)
        lens = L.detach().to(device="cpu", dtype=torch.long).clamp(0, T_max).tolist()
        E_proj = F.linear(E_cpu.transpose(1, 2), self.enc_w, self.enc_b)  # [B, T, J]

        rec_s = self.rec_init.expand(self.num_layers, B, self.H, self.D, self.D).contiguous()
        conv_s = self.conv_init.expand(self.num_layers, B, 3, self.HD, 4).contiguous()
        dec_proj = self.dec_init.expand(B, -1).contiguous()

        blank_id = self.blank_id
        v_with_blank = self.v_with_blank
        durs = self._durs
        max_sym = self.max_sym
        j_w, j_b = self.j_w, self.j_b
        embed_w = self.embed_w

        t = [0] * B
        sym = [0] * B
        out_toks: list[list[int]] = [[] for _ in range(B)]
        active = [b for b in range(B) if lens[b] > 0]

        while active:
            act_t = torch.tensor(active, dtype=torch.long)
            t_idx = torch.tensor([t[b] for b in active], dtype=torch.long)
            h = F.relu(E_proj[act_t, t_idx] + dec_proj[act_t])
            logits = F.linear(h, j_w, j_b)
            best_v = logits[:, :v_with_blank].argmax(dim=-1).tolist()
            best_d = logits[:, v_with_blank:].argmax(dim=-1).tolist()

            need_rows: list[int] = []
            need_toks: list[int] = []
            next_active: list[int] = []
            for idx_in_act, b in enumerate(active):
                v = best_v[idx_in_act]
                dur = durs[best_d[idx_in_act]]
                if v == blank_id:
                    t[b] += 1 if dur == 0 else dur
                    sym[b] = 0
                else:
                    out_toks[b].append(v)
                    need_rows.append(b)
                    need_toks.append(v)
                    if dur == 0:
                        sym[b] += 1
                        if max_sym > 0 and sym[b] >= max_sym:
                            t[b] += 1
                            sym[b] = 0
                    else:
                        t[b] += dur
                        sym[b] = 0
                if t[b] < lens[b]:
                    next_active.append(b)

            if need_rows:
                nr = torch.tensor(need_rows, dtype=torch.long)
                nt = torch.tensor(need_toks, dtype=torch.long)
                r_sub = rec_s[:, nr]
                c_sub = conv_s[:, nr]
                dec_proj[nr] = self._step_kda(embed_w[nt], r_sub, c_sub)
                rec_s[:, nr] = r_sub
                conv_s[:, nr] = c_sub

            active = next_active

        return self._detok(model.decoding, out_toks)
