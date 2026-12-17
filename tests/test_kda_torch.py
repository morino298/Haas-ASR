"""Tests for the pure-PyTorch KDA layer and backend dispatch (CPU and CUDA)."""

from __future__ import annotations

import importlib.util
import math
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

from haas_asr import _kda
from haas_asr._kda import load_kda_class, resolve_kda_backend, use_kda_backend
from haas_asr._kda_torch import NORM_EPS, QK_L2NORM_EPS, TorchKDALayer, kda_recurrence
from haas_asr.model import AUTO, resolve_device, resolve_dtype
from haas_asr.prednet import KDAConfig, KDAPredictionNetwork, _LayerCache

# Released Haas prediction-network geometry.
H_DIM, N_HEADS, HEAD_DIM, CONV_W = 640, 5, 64, 4


def _load_fla_naive_module():
    spec = importlib.util.find_spec("fla")
    if spec is None or not spec.submodule_search_locations:
        pytest.skip("flash-linear-attention is not installed")
    naive_path = Path(next(iter(spec.submodule_search_locations))) / "ops" / "kda" / "naive.py"
    mod_spec = importlib.util.spec_from_file_location("fla_kda_naive_ref", naive_path)
    mod = importlib.util.module_from_spec(mod_spec)
    mod_spec.loader.exec_module(mod)
    return mod


def _make_layer(seed: int = 0) -> TorchKDALayer:
    torch.manual_seed(seed)
    layer = TorchKDALayer(
        hidden_size=H_DIM,
        head_dim=HEAD_DIM,
        num_heads=N_HEADS,
        conv_size=CONV_W,
        layer_idx=0,
    ).eval()
    with torch.no_grad():
        for p in layer.parameters():
            p.normal_(0.0, 0.05)
    return layer


def _reference_kda_step_by_step(q, k, v, raw_g, raw_b, a_log, dt_bias, init_state):
    """Independent K-first step-by-step reference implementation of the delta rule."""
    _, T, H, K = q.shape
    qn = q.float() / torch.sqrt(q.float().square().sum(-1, keepdim=True) + QK_L2NORM_EPS)
    qn = qn * (1.0 / math.sqrt(K))
    kn = k.float() / torch.sqrt(k.float().square().sum(-1, keepdim=True) + QK_L2NORM_EPS)
    g = -a_log.float().exp().view(1, 1, H, 1) * F.softplus(
        raw_g.float() + dt_bias.float().view(1, 1, H, K)
    )
    beta = torch.sigmoid(raw_b.float())
    mem = init_state.float().transpose(-1, -2).clone()
    outs = []
    for t in range(T):
        mem = mem * g[:, t].exp().unsqueeze(-1)
        pred = torch.einsum("bhk,bhkv->bhv", kn[:, t], mem)
        delta = (v[:, t].float() - pred) * beta[:, t].unsqueeze(-1)
        mem = mem + kn[:, t].unsqueeze(-1) * delta.unsqueeze(-2)
        outs.append(torch.einsum("bhk,bhkv->bhv", qn[:, t], mem))
    return torch.stack(outs, dim=1).to(v.dtype), mem.transpose(-1, -2)


@pytest.mark.parametrize("ref_fn", ["naive_recurrent_kda", "naive_chunk_kda"])
def test_kda_recurrence_matches_fla_naive_on_cpu(ref_fn):
    fla_naive = _load_fla_naive_module()
    torch.manual_seed(7)
    B, T = 2, 64
    q, k, v, g = (torch.randn(B, T, N_HEADS, HEAD_DIM) for _ in range(4))
    beta = torch.randn(B, T, N_HEADS)
    a_log = torch.linspace(-0.5, 1.5, N_HEADS)
    dt_bias = torch.randn(N_HEADS * HEAD_DIM) * 0.1
    init_k_first = torch.randn(B, N_HEADS, HEAD_DIM, HEAD_DIM) * 0.1
    init_v_first = init_k_first.transpose(-1, -2).contiguous()
    init_copy = init_v_first.clone()

    with torch.inference_mode():
        got_o, got_s = kda_recurrence(q, k, v, g, beta, a_log, dt_bias, init_v_first)
    # Initial state must never be mutated in place
    assert torch.equal(init_v_first, init_copy)

    qn = q * torch.rsqrt(q.square().sum(-1, keepdim=True) + QK_L2NORM_EPS)
    kn = k * torch.rsqrt(k.square().sum(-1, keepdim=True) + QK_L2NORM_EPS)
    gate = -a_log.view(N_HEADS, 1).exp() * F.softplus(g + dt_bias.view(N_HEADS, HEAD_DIM))
    ref_o, ref_s = getattr(fla_naive, ref_fn)(
        qn, kn, v, gate, beta.sigmoid(), initial_state=init_k_first.clone(), output_final_state=True
    )
    torch.testing.assert_close(got_o, ref_o, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(got_s.transpose(-1, -2), ref_s, rtol=1e-4, atol=1e-4)


def test_kda_recurrence_supports_autograd_and_matches_reference():
    torch.manual_seed(13)
    B, T = 2, 8
    q = torch.randn(B, T, N_HEADS, HEAD_DIM, requires_grad=True)
    k = torch.randn(B, T, N_HEADS, HEAD_DIM, requires_grad=True)
    v = torch.randn(B, T, N_HEADS, HEAD_DIM, requires_grad=True)
    g = torch.randn(B, T, N_HEADS, HEAD_DIM, requires_grad=True)
    beta = torch.randn(B, T, N_HEADS, requires_grad=True)
    a_log = torch.linspace(-0.5, 1.0, N_HEADS, requires_grad=True)
    dt_bias = torch.randn(N_HEADS * HEAD_DIM, requires_grad=True)
    init_s = torch.randn(B, N_HEADS, HEAD_DIM, HEAD_DIM, requires_grad=True)

    got_o, got_s = kda_recurrence(q, k, v, g, beta, a_log, dt_bias, init_s)
    (got_o.sum() + got_s.sum()).backward()
    for t in (q, k, v, g, beta, a_log, dt_bias, init_s):
        assert t.grad is not None and torch.isfinite(t.grad).all()

    with torch.no_grad():
        ref_o, ref_s = _reference_kda_step_by_step(q, k, v, g, beta, a_log, dt_bias, init_s)
    torch.testing.assert_close(got_o.detach(), ref_o, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(got_s.detach(), ref_s, rtol=1e-4, atol=1e-4)


def test_single_step_caching_matches_full_sequence_and_prednet():
    layer = _make_layer(3)
    x = torch.randn(2, 15, H_DIM)
    with torch.inference_mode():
        full, _, _ = layer(x, past_key_values=_LayerCache(), use_cache=True)
        cache, stepped = _LayerCache(), []
        for t in range(x.shape[1]):
            o_t, _, _ = layer(x[:, t : t + 1], past_key_values=cache, use_cache=True)
            stepped.append(o_t)
    torch.testing.assert_close(torch.cat(stepped, dim=1), full, rtol=1e-5, atol=1e-5)

    cfg = KDAConfig(
        num_heads=N_HEADS,
        head_dim=HEAD_DIM,
        expand_v=1.0,
        conv_size=CONV_W,
        final_norm=True,
    )
    with use_kda_backend("torch"):
        prednet = KDAPredictionNetwork(
            hidden_size=H_DIM, num_layers=2, config=cfg, norm_eps=NORM_EPS
        ).eval()
    assert isinstance(prednet.layers[0], TorchKDALayer)
    assert isinstance(prednet.layers[0].q_conv1d, torch.nn.Conv1d)
    y = torch.randn(10, 3, H_DIM)  # time-first NeMo contract
    with torch.inference_mode():
        full_y, _ = prednet(y)
        assert not torch.allclose(full_y, prednet.final_norm(y))  # non-vacuous KDA delta
        state, pieces = None, []
        for t in range(y.shape[0]):
            o_t, state = prednet(y[t : t + 1], state)
            pieces.append(o_t)
    torch.testing.assert_close(torch.cat(pieces, dim=0), full_y, rtol=1e-5, atol=1e-5)


@pytest.mark.skipif(not _kda.fla_available(), reason="requires CUDA and Triton")
def test_torch_kda_matches_fla_layer_on_cuda():
    from fla.layers.kda import KimiDeltaAttention

    torch_layer = _make_layer(11).cuda()
    fla_layer = KimiDeltaAttention(
        hidden_size=H_DIM,
        head_dim=HEAD_DIM,
        num_heads=N_HEADS,
        conv_size=CONV_W,
        layer_idx=0,
    ).cuda()
    fla_layer.load_state_dict(torch_layer.state_dict())
    fla_layer.eval()

    x = torch.randn(2, 16, H_DIM, device="cuda")
    with torch.inference_mode():
        c_torch, c_fla = _LayerCache(), _LayerCache()
        for t in range(x.shape[1]):
            o_torch, _, _ = torch_layer(x[:, t : t + 1], past_key_values=c_torch, use_cache=True)
            o_fla, _, _ = fla_layer(x[:, t : t + 1], past_key_values=c_fla, use_cache=True)
            torch.testing.assert_close(o_torch, o_fla, rtol=1e-3, atol=1e-3)


def test_backend_dispatch_precedence_and_device_resolution(monkeypatch):
    monkeypatch.setattr(_kda, "fla_available", lambda: True)
    monkeypatch.delenv(_kda.KDA_BACKEND_ENV, raising=False)
    assert resolve_kda_backend() == "fla"
    assert resolve_kda_backend(device="cuda:0") == "fla"
    assert resolve_kda_backend(device="cpu") == "torch"
    assert resolve_kda_backend(device="mps") == "torch"

    monkeypatch.setenv(_kda.KDA_BACKEND_ENV, "torch")
    assert resolve_kda_backend(device="cuda") == "torch"
    with use_kda_backend("fla"):
        assert resolve_kda_backend() == "fla"
        assert resolve_kda_backend("torch") == "torch"
    assert resolve_kda_backend() == "torch"

    monkeypatch.setattr(_kda, "fla_available", lambda: False)
    monkeypatch.delenv(_kda.KDA_BACKEND_ENV, raising=False)
    assert resolve_kda_backend() == "torch"
    assert resolve_kda_backend(device="cuda") == "torch"
    assert load_kda_class() is TorchKDALayer

    with pytest.raises(ValueError, match="unsupported KDA backend"):
        resolve_kda_backend("triton")
    monkeypatch.setenv(_kda.KDA_BACKEND_ENV, "gpu")
    with pytest.raises(ValueError, match="unsupported KDA backend"):
        resolve_kda_backend()

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
    assert resolve_device(AUTO) == "cpu"
    assert resolve_dtype(AUTO, "cpu") is torch.float32
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    assert resolve_device(AUTO) == "cuda"
    assert resolve_dtype(AUTO, "cuda") is torch.bfloat16
