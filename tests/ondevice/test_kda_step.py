"""The reference's recurrent KDA step against flash-linear-attention's own naive recurrent kernel.

fla's package imports Triton, which macOS lacks, but its naive reference module
(``fla/ops/kda/naive.py``) needs only torch and einops, so it is loaded by file path.
The layer around the kernel (projections, short convolutions, gate, L2 norm, gated
RMSNorm) is written out in parallel form from ``fla.layers.kda`` and compared with
stepping the reference one token at a time.
"""

import importlib.util
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

from ondevice.reference.kda import KDAShape, PredictionNetwork, RecurrentKDA


def _fla_naive():
    spec = importlib.util.find_spec("fla")
    if spec is None or spec.origin is None:
        pytest.skip("flash-linear-attention is not installed")
    path = Path(spec.origin).parent / "ops" / "kda" / "naive.py"
    module_spec = importlib.util.spec_from_file_location("fla_kda_naive", path)
    module = importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(module)
    return module


def _random_layer(shape: KDAShape, seed: int) -> RecurrentKDA:
    torch.manual_seed(seed)
    layer = RecurrentKDA(shape)
    with torch.no_grad():
        for p in layer.parameters():
            p.normal_(0, 0.3)
        layer.A_log.uniform_(0, 2.5)  # fla initialises log(U(1, 16))
    return layer


def _parallel_layer(layer: RecurrentKDA, x: torch.Tensor):
    """fla's KimiDeltaAttention.forward for one sequence x [T, hidden], with its naive
    recurrent kernel."""
    s = layer.shape
    T = x.shape[0]

    def conv(proj, conv1d):
        y = F.conv1d(
            proj(x).T[None], conv1d.weight, padding=s.conv_size - 1, groups=proj.out_features
        )
        return F.silu(y[0, :, :T].T)

    q = conv(layer.q_proj, layer.q_conv1d).view(1, T, s.num_heads, s.head_dim)
    k = conv(layer.k_proj, layer.k_conv1d).view(1, T, s.num_heads, s.head_dim)
    v = conv(layer.v_proj, layer.v_conv1d).view(1, T, s.num_heads, s.head_v_dim)
    # fla.ops.kda.gate.naive_kda_gate (not importable: its module imports Triton)
    g = layer.f_proj(x).view(1, T, s.num_heads, s.head_dim) + layer.dt_bias.view(s.num_heads, -1)
    g = -layer.A_log.view(s.num_heads, 1).exp() * F.softplus(g)
    beta = torch.sigmoid(layer.b_proj(x)).view(1, T, s.num_heads)
    # use_qk_l2norm_in_kernel: x / sqrt(sum(x^2) + 1e-6)
    q = q / torch.sqrt((q * q).sum(-1, keepdim=True) + 1e-6)
    k = k / torch.sqrt((k * k).sum(-1, keepdim=True) + 1e-6)
    o, state = _fla_naive().naive_recurrent_kda(q, k, v, g, beta, output_final_state=True)
    gate = layer.g_proj(x).view(1, T, s.num_heads, s.head_v_dim)
    o = o * torch.rsqrt(o.pow(2).mean(-1, keepdim=True) + 1e-5) * layer.o_norm.weight
    o = o * torch.sigmoid(gate)
    return layer.o_proj(o.reshape(T, -1)), state[0]


def _step_layer(layer: RecurrentKDA, x: torch.Tensor):
    state = layer.initial_state()
    outs = []
    for t in range(x.shape[0]):
        out, state = layer.step(x[t], state)
        outs.append(out)
    return torch.stack(outs), state[3]


@pytest.mark.parametrize(
    "shape",
    [
        KDAShape(hidden=640, num_heads=5, head_dim=64, expand_v=1.0, conv_size=4),  # released
        KDAShape(hidden=24, num_heads=3, head_dim=8, expand_v=2.0, conv_size=3),
    ],
)
def test_step_matches_fla_naive_recurrent(shape):
    layer = _random_layer(shape, seed=0)
    x = torch.randn(128, shape.hidden, generator=torch.Generator().manual_seed(1))
    with torch.no_grad():
        want, want_state = _parallel_layer(layer, x)
        got, got_state = _step_layer(layer, x)
    # The tolerance allows for the fp32 rounding that builds up over the 128 steps.
    torch.testing.assert_close(got, want, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(got_state, want_state, rtol=1e-4, atol=1e-4)


def test_prediction_network_is_pre_norm_residual():
    shape = KDAShape(hidden=16, num_heads=2, head_dim=8, expand_v=1.0, conv_size=4)
    torch.manual_seed(0)
    net = PredictionNetwork(10, shape, num_layers=2, final_norm=True)
    x = torch.randn(16)
    with torch.no_grad():
        got, _ = net.step(x, net.initial_state())
        h = x
        for layer, norm in zip(net.layers, net.norms, strict=True):
            out, _ = layer.step(norm(h), layer.initial_state())
            h = h + out
        want = net.final_norm(h)
    torch.testing.assert_close(got, want)
