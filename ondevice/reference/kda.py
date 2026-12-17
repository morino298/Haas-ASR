"""The KDA prediction network as a plain-PyTorch recurrent step (one label at a time).

Greedy decoding feeds the prediction network one label per step, so this is all
inference needs. The math follows flash-linear-attention 0.5.2 (``fla.layers.kda``
with ``fla.ops.kda.fused_recurrent_kda``, ``fla.modules.ShortConvolution`` and
``FusedRMSNormGated``), which needs Triton and CUDA; here it is written out in fp32:

    q, k, v = silu(causal_conv(W_q x)), silu(causal_conv(W_k x)), silu(causal_conv(W_v x))
    g    = -exp(A_log) * softplus(f_proj(x) + dt_bias)       per head and key dim
    beta = sigmoid(b_proj(x))                                 per head
    q, k = q / sqrt(|q|^2 + 1e-6) * K^-0.5, k / sqrt(|k|^2 + 1e-6)
    S    = S * exp(g)                                         decay, S is [K, V] per head
    S    = S + k (beta * (v - k^T S))^T                       delta rule
    o    = q^T S
    out  = o_proj(rmsnorm(o) * w * sigmoid(g_proj(x)))         gated RMSNorm per head

The parameters keep fla's names, so the checkpoint's ``decoder.prediction`` entries
load as they are. The recurrent state is stored K-first: [H, K, V].
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

# fla's constants: the q/k L2-norm epsilon, and the gated RMSNorm's epsilon, which the
# prediction network's LayerNorms also use.
QK_L2NORM_EPS = 1e-6
NORM_EPS = 1e-5


@dataclass(frozen=True)
class KDAShape:
    hidden: int
    num_heads: int
    head_dim: int
    expand_v: float
    conv_size: int

    @property
    def head_v_dim(self) -> int:
        return int(self.head_dim * self.expand_v)

    @property
    def key_dim(self) -> int:
        return self.num_heads * self.head_dim

    @property
    def value_dim(self) -> int:
        return self.num_heads * self.head_v_dim


# One layer's state: the q, k and v short-convolution caches ([dim, conv_size], the
# last conv_size inputs, oldest first, as fla keeps them) and the recurrent memory S.
LayerState = tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]


class ShortConv(nn.Module):
    """fla's ShortConvolution (depthwise causal conv + SiLU), one step at a time."""

    def __init__(self, dim: int, kernel_size: int):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(dim, 1, kernel_size))

    def step(self, x: torch.Tensor, cache: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        cache = torch.cat([cache[:, 1:], x[:, None]], dim=1)
        y = (cache * self.weight[:, 0, :]).sum(-1)
        return F.silu(y), cache


class RecurrentKDA(nn.Module):
    """One ``KimiDeltaAttention`` layer (fla defaults: short conv, no GVA, no lower bound)."""

    def __init__(self, shape: KDAShape):
        super().__init__()
        self.shape = shape
        s = shape
        self.q_proj = nn.Linear(s.hidden, s.key_dim, bias=False)
        self.k_proj = nn.Linear(s.hidden, s.key_dim, bias=False)
        self.v_proj = nn.Linear(s.hidden, s.value_dim, bias=False)
        self.q_conv1d = ShortConv(s.key_dim, s.conv_size)
        self.k_conv1d = ShortConv(s.key_dim, s.conv_size)
        self.v_conv1d = ShortConv(s.value_dim, s.conv_size)
        self.f_proj = nn.Sequential(
            nn.Linear(s.hidden, s.head_v_dim, bias=False),
            nn.Linear(s.head_v_dim, s.key_dim, bias=False),
        )
        self.b_proj = nn.Linear(s.hidden, s.num_heads, bias=False)
        self.A_log = nn.Parameter(torch.zeros(s.num_heads))
        self.dt_bias = nn.Parameter(torch.zeros(s.key_dim))
        self.g_proj = nn.Sequential(
            nn.Linear(s.hidden, s.head_v_dim, bias=False),
            nn.Linear(s.head_v_dim, s.value_dim, bias=True),
        )
        self.o_norm = nn.Module()
        self.o_norm.weight = nn.Parameter(torch.ones(s.head_v_dim))
        self.o_proj = nn.Linear(s.value_dim, s.hidden, bias=False)

    def initial_state(self) -> LayerState:
        s = self.shape
        return (
            torch.zeros(s.key_dim, s.conv_size),
            torch.zeros(s.key_dim, s.conv_size),
            torch.zeros(s.value_dim, s.conv_size),
            torch.zeros(s.num_heads, s.head_dim, s.head_v_dim),
        )

    def step(self, x: torch.Tensor, state: LayerState) -> tuple[torch.Tensor, LayerState]:
        s = self.shape
        conv_q, conv_k, conv_v, memory = state
        q, conv_q = self.q_conv1d.step(self.q_proj(x), conv_q)
        k, conv_k = self.k_conv1d.step(self.k_proj(x), conv_k)
        v, conv_v = self.v_conv1d.step(self.v_proj(x), conv_v)
        q = q.view(s.num_heads, s.head_dim)
        k = k.view(s.num_heads, s.head_dim)
        v = v.view(s.num_heads, s.head_v_dim)

        g = self.f_proj(x).view(s.num_heads, s.head_dim) + self.dt_bias.view(s.num_heads, -1)
        g = -self.A_log.exp()[:, None] * F.softplus(g)  # softplus(x) = x above 20, as in fla
        beta = torch.sigmoid(self.b_proj(x))

        q = q / torch.sqrt((q * q).sum(-1, keepdim=True) + QK_L2NORM_EPS) * s.head_dim**-0.5
        k = k / torch.sqrt((k * k).sum(-1, keepdim=True) + QK_L2NORM_EPS)

        memory = memory * g.exp()[:, :, None]
        delta = (v - torch.einsum("hk,hkv->hv", k, memory)) * beta[:, None]
        memory = memory + k[:, :, None] * delta[:, None, :]
        o = torch.einsum("hk,hkv->hv", q, memory)

        gate = self.g_proj(x).view(s.num_heads, s.head_v_dim)
        o = o * torch.rsqrt(o.pow(2).mean(-1, keepdim=True) + NORM_EPS)
        o = o * self.o_norm.weight * torch.sigmoid(gate)
        return self.o_proj(o.reshape(-1)), (conv_q, conv_k, conv_v, memory)


class PredictionNetwork(nn.Module):
    """Embedding + pre-norm residual KDA blocks + final LayerNorm (``haas_asr.prednet``)."""

    def __init__(self, vocab_with_blank: int, shape: KDAShape, num_layers: int, final_norm: bool):
        super().__init__()
        self.embed = nn.Embedding(vocab_with_blank, shape.hidden)
        self.layers = nn.ModuleList(RecurrentKDA(shape) for _ in range(num_layers))
        self.norms = nn.ModuleList(
            nn.LayerNorm(shape.hidden, eps=NORM_EPS) for _ in range(num_layers)
        )
        self.final_norm = nn.LayerNorm(shape.hidden, eps=NORM_EPS) if final_norm else None

    def initial_state(self) -> tuple[LayerState, ...]:
        return tuple(layer.initial_state() for layer in self.layers)

    def step(
        self, x: torch.Tensor, state: tuple[LayerState, ...]
    ) -> tuple[torch.Tensor, tuple[LayerState, ...]]:
        """`x`: the step's input vector (label embedding plus any mode term)."""
        new_state = []
        for layer, norm, layer_state in zip(self.layers, self.norms, state, strict=True):
            out, layer_state = layer.step(norm(x), layer_state)
            x = x + out
            new_state.append(layer_state)
        if self.final_norm is not None:
            x = self.final_norm(x)
        return x, tuple(new_state)
