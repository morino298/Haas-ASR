"""Pure-PyTorch Kimi Delta Attention (KDA) layer compatible with Haas ``.nemo`` checkpoints.

Implements the same per-step delta-rule recurrence as ``fla==0.5.2``:

    q, k, v = silu(causal_conv(W_q x)), silu(causal_conv(W_k x)), silu(causal_conv(W_v x))
    decay   = exp(-exp(A_log) * softplus(f_proj(x) + dt_bias))
    beta    = sigmoid(b_proj(x))
    q_hat   = q / sqrt(|q|^2 + 1e-6) * K^-0.5
    k_hat   = k / sqrt(|k|^2 + 1e-6)
    S       = S * decay                              # S has shape [B, HV, V, K] (v-first)
    S       = S + (beta * (v - S @ k_hat)) @ k_hat^T
    o       = S @ q_hat
    out     = o_proj(rmsnorm(o) * w * sigmoid(g_proj(x)))

Parameter names and state-cache shapes match ``fla==0.5.2`` so released checkpoints load
unchanged on CPU, Apple Silicon MPS, or CUDA without requiring Triton.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

QK_L2NORM_EPS = 1e-6
NORM_EPS = 1e-5


class CausalShortConv(nn.Conv1d):
    """Depthwise causal 1D convolution + SiLU with rolling ``[B, D, W]`` input cache.

    Subclasses ``nn.Conv1d`` so parameter names/shapes (``weight [D, 1, W]``), Kaiming
    initialization, and ``isinstance(..., nn.Conv1d)`` checks match ``fla``.
    """

    def __init__(self, channels: int, kernel_size: int, bias: bool = False):
        super().__init__(channels, channels, kernel_size, groups=channels, bias=bias)

    def forward(
        self, x: torch.Tensor, cache: torch.Tensor | None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B, T, D = x.shape
        W = self.kernel_size[0]
        if T == 1 and W == 4:
            # Fast single-step path used during transducer decoding.
            x0 = x[:, 0, :]
            w = self.weight[:, 0, :]
            if cache is None:
                next_cache = x.new_zeros(B, D, 4)
                next_cache[:, :, 3] = x0
                acc = x0 * w[:, 3]
            else:
                prev = cache.to(dtype=x0.dtype)
                next_cache = torch.empty_like(prev)
                next_cache[:, :, :3] = prev[:, :, 1:]
                next_cache[:, :, 3] = x0
                acc = (
                    prev[:, :, 1] * w[:, 0]
                    + prev[:, :, 2] * w[:, 1]
                    + prev[:, :, 3] * w[:, 2]
                    + x0 * w[:, 3]
                )
            if self.bias is not None:
                acc = acc + self.bias
            return F.silu(acc).unsqueeze(1), next_cache

        xt = x.transpose(1, 2)  # [B, D, T]
        prev = x.new_zeros(B, D, W) if cache is None else cache.to(dtype=xt.dtype)
        padded = torch.cat([prev[..., 1:], xt], dim=-1)
        out = F.conv1d(padded, self.weight, self.bias, groups=D)
        next_cache = torch.cat([prev, xt], dim=-1)[..., -W:].contiguous()
        return F.silu(out).transpose(1, 2), next_cache


class SigmoidRMSNorm(nn.Module):
    """RMSNorm followed by learnable scale and sigmoid gate (``fla``'s ``FusedRMSNormGated``)."""

    def __init__(self, dim: int, eps: float = NORM_EPS):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.bias = None
        self.activation = "sigmoid"
        self.eps = eps

    def forward(self, x: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
        out_dtype = x.dtype
        xf = x.float()
        normed = xf * torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + self.eps)
        scaled = normed * self.weight.float() * torch.sigmoid(gate.float())
        return scaled.to(dtype=out_dtype)


def _delta_rule_step(
    state: torch.Tensor,
    q_t: torch.Tensor,
    k_t: torch.Tensor,
    v_t: torch.Tensor,
    decay_t: torch.Tensor,
    beta_t: torch.Tensor,
    *,
    inplace: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Advance ``state [B, HV, V, K]`` by one time step in float32."""
    d = decay_t.unsqueeze(-2)  # [B, HV, 1, K]
    state = state.mul_(d) if inplace else state * d
    pred = torch.matmul(state, k_t.unsqueeze(-1)).squeeze(-1)  # [B, HV, V]
    delta = (v_t - pred) * beta_t.unsqueeze(-1)
    update = delta.unsqueeze(-1) * k_t.unsqueeze(-2)
    state = state.add_(update) if inplace else state + update
    out_t = torch.matmul(state, q_t.unsqueeze(-1)).squeeze(-1)  # [B, HV, V]
    return out_t, state


def kda_recurrence(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    raw_gate: torch.Tensor,
    raw_beta: torch.Tensor,
    a_log: torch.Tensor,
    dt_bias: torch.Tensor,
    initial_state: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run the gated delta-rule recurrence in float32 with v-first state ``[B, HV, V, K]``."""
    out_dtype = v.dtype
    B, T, H, K = q.shape
    HV, V = v.shape[2], v.shape[3]

    qf = q.float()
    kf = k.float()
    vf = v.float()
    gf = raw_gate.float()
    bf = torch.sigmoid(raw_beta.float())

    qf = qf * (torch.rsqrt(qf.square().sum(dim=-1, keepdim=True) + QK_L2NORM_EPS) / math.sqrt(K))
    kf = kf * torch.rsqrt(kf.square().sum(dim=-1, keepdim=True) + QK_L2NORM_EPS)
    if HV != H:
        repeat = HV // H
        qf = qf.repeat_interleave(repeat, dim=2)
        kf = kf.repeat_interleave(repeat, dim=2)

    gate_in = gf + dt_bias.float().view(HV, K)
    decay = torch.exp(-torch.exp(a_log.float()).view(HV, 1) * F.softplus(gate_in))

    state_shape = (B, HV, V, K)
    if initial_state is None:
        state = qf.new_zeros(state_shape)
    else:
        state = initial_state.reshape(state_shape).float().clone()

    inplace = not torch.is_grad_enabled()
    if T == 1:
        o0, state = _delta_rule_step(
            state, qf[:, 0], kf[:, 0], vf[:, 0], decay[:, 0], bf[:, 0], inplace=inplace
        )
        return o0.unsqueeze(1).to(dtype=out_dtype), state

    outputs = qf.new_empty(B, T, HV, V)
    for t in range(T):
        o_t, state = _delta_rule_step(
            state, qf[:, t], kf[:, t], vf[:, t], decay[:, t], bf[:, t], inplace=inplace
        )
        outputs[:, t] = o_t
    return outputs.to(dtype=out_dtype), state


class TorchKDALayer(nn.Module):
    """Pure-PyTorch drop-in for ``fla.layers.kda.KimiDeltaAttention`` (Haas config)."""

    def __init__(
        self,
        hidden_size: int = 2048,
        expand_v: float = 1.0,
        head_dim: int = 128,
        num_heads: int = 16,
        num_v_heads: int | None = None,
        mode: str = "chunk",
        use_short_conv: bool = True,
        allow_neg_eigval: bool = False,
        safe_gate: bool = False,
        lower_bound: float | None = None,
        conv_size: int = 4,
        conv_bias: bool = False,
        layer_idx: int | None = None,
        norm_eps: float = NORM_EPS,
        **unused_kwargs,
    ):
        super().__init__()
        if not use_short_conv or allow_neg_eigval or safe_gate or lower_bound is not None:
            raise NotImplementedError(
                "TorchKDALayer supports only the Haas KDA configuration "
                "(use_short_conv=True, allow_neg_eigval=False, safe_gate=False, lower_bound=None)"
            )
        self.hidden_size = hidden_size
        self.use_short_conv = use_short_conv
        self.allow_neg_eigval = allow_neg_eigval
        self.lower_bound = lower_bound
        self.conv_size = conv_size
        self.conv_bias = conv_bias
        self.num_heads = num_heads
        self.num_v_heads = num_heads if num_v_heads is None else num_v_heads
        self.head_k_dim = head_dim
        self.head_v_dim = int(head_dim * expand_v)
        self.key_dim = self.num_heads * self.head_k_dim
        self.value_dim = self.num_v_heads * self.head_v_dim
        self.gate_dim = self.num_v_heads * self.head_k_dim
        self.layer_idx = layer_idx

        self.q_proj = nn.Linear(hidden_size, self.key_dim, bias=False)
        self.k_proj = nn.Linear(hidden_size, self.key_dim, bias=False)
        self.v_proj = nn.Linear(hidden_size, self.value_dim, bias=False)
        self.q_conv1d = CausalShortConv(self.key_dim, conv_size, bias=conv_bias)
        self.k_conv1d = CausalShortConv(self.key_dim, conv_size, bias=conv_bias)
        self.v_conv1d = CausalShortConv(self.value_dim, conv_size, bias=conv_bias)

        self.f_proj = nn.Sequential(
            nn.Linear(hidden_size, self.head_v_dim, bias=False),
            nn.Linear(self.head_v_dim, self.gate_dim, bias=False),
        )
        self.b_proj = nn.Linear(hidden_size, self.num_v_heads, bias=False)
        self.A_log = nn.Parameter(torch.zeros(self.num_v_heads))
        self.dt_bias = nn.Parameter(torch.zeros(self.gate_dim))
        self.g_proj = nn.Sequential(
            nn.Linear(hidden_size, self.head_v_dim, bias=False),
            nn.Linear(self.head_v_dim, self.value_dim, bias=True),
        )
        self.o_norm = SigmoidRMSNorm(self.head_v_dim, eps=norm_eps)
        self.o_proj = nn.Linear(self.value_dim, hidden_size, bias=False)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        past_key_values=None,
        use_cache: bool = False,
        **unused_kwargs,
    ):
        if attention_mask is not None:
            raise NotImplementedError("TorchKDALayer does not support attention_mask")
        B, T, _ = hidden_states.shape

        prev_entry = None
        if past_key_values is not None and self.layer_idx is not None:
            if len(past_key_values) > self.layer_idx:
                prev_entry = past_key_values[self.layer_idx]
        cq = ck = cv = None
        if prev_entry is not None and prev_entry.get("conv_state") is not None:
            cq, ck, cv = prev_entry["conv_state"]

        q, cq = self.q_conv1d(self.q_proj(hidden_states), cq)
        k, ck = self.k_conv1d(self.k_proj(hidden_states), ck)
        v, cv = self.v_conv1d(self.v_proj(hidden_states), cv)

        raw_gate = self.f_proj(hidden_states).view(B, T, self.num_v_heads, self.head_k_dim)
        raw_beta = self.b_proj(hidden_states)
        q = q.view(B, T, self.num_heads, self.head_k_dim)
        k = k.view(B, T, self.num_heads, self.head_k_dim)
        v = v.view(B, T, self.num_v_heads, self.head_v_dim)

        prev_rec = prev_entry.get("recurrent_state") if prev_entry is not None else None
        out, next_rec = kda_recurrence(
            q, k, v, raw_gate, raw_beta, self.A_log, self.dt_bias, prev_rec
        )

        if past_key_values is not None and use_cache:
            past_key_values.update(
                layer_idx=self.layer_idx,
                recurrent_state=next_rec,
                conv_state=(cq, ck, cv),
                offset=T,
            )

        gate = self.g_proj(hidden_states).view(B, T, self.num_v_heads, self.head_v_dim)
        normed = self.o_norm(out, gate).reshape(B, T, self.value_dim)
        return self.o_proj(normed), None, past_key_values
