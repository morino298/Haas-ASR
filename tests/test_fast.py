"""haas_asr.fast: each replaced part against NeMo's own module, on tiny random modules.

CPU tests check the math (fp32), the fall-back rules, which parts ``accelerate`` turns
on, and how the engine schedules and decodes. The bucketed STFT, the staging buffers and
the patched NeMo functions are checked bit for bit; the GPU tests compare the Triton
kernels with NeMo within bf16 rounding and run only on a CUDA host with Triton.
"""

import functools
import importlib.util
import threading
import types
import weakref

import numpy as np
import pytest
import torch
from conftest import TINY_ENCODER, TINY_VOCABULARY, clips, fast_on_cpu, unit_voiceprint
from nemo.collections.asr.modules.conformer_encoder import ConformerEncoder
from nemo.collections.asr.parts.preprocessing import features
from nemo.collections.asr.parts.submodules.conformer_modules import ConformerConvolution
from nemo.collections.asr.parts.submodules.multi_head_attention import (
    RelPositionalEncoding,
    RelPositionMultiHeadAttention,
)
from nemo.collections.asr.parts.utils import rnnt_utils
from omegaconf import ListConfig

import haas_asr
from haas_asr.fast import (
    _tdt_common,
    _util,
    accelerate,
    aoti,
    attention,
    conv,
    engine,
    fp8,
    kda,
    mxfp8,
    preprocessor,
    refresh,
    staging,
    stft,
    subsampling,
    tdt,
)
from haas_asr.fast import encoder as stack
from haas_asr.fast._nemo_patches import fast_batched_hyps_to_hypotheses, no_sync_normalize_batch
from haas_asr.fast.engine import plan, require_transducer, run_pipelined
from haas_asr.modes import decoding_computer
from haas_asr.streaming import StreamingContext, is_window_hook, streaming_mode

CUDA = torch.cuda.is_available()
TRITON = importlib.util.find_spec("triton") is not None
needs_triton_gpu = pytest.mark.skipif(
    not (CUDA and TRITON), reason="the Triton kernels need a CUDA GPU and Triton"
)


def _padding_masks(lengths, T):
    pad = torch.arange(T)[None, :] >= torch.tensor(lengths)[:, None]  # (B, T) True = padded
    att = pad[:, None, :] | pad[:, :, None]  # NeMo's (B, T, T): query or key padded
    return pad, att


def test_plan_covers_every_item_once_longest_first_within_the_budget():
    lens = [5, 40, 12, 40, 7, 100, 3, 25]
    groups = plan(lens, budget=80)
    assert sorted(i for g in groups for i in g) == list(range(len(lens)))
    for g in groups:
        assert [lens[i] for i in g] == sorted((lens[i] for i in g), reverse=True)
        assert len(g) == 1 or lens[g[0]] * len(g) <= 80
    assert groups[0] == [5]  # longer than the budget: alone
    assert plan(lens, budget=10**9) == [sorted(range(len(lens)), key=lambda i: -lens[i])]


def test_short_clips_are_placed_as_transcribes_dataset_pads_them():
    from nemo.collections.asr.parts.mixins.transcription import TranscriptionTensorDataset

    nemo = TranscriptionTensorDataset(
        {"audio_tensors": [], "channel_selector": None, "sample_rate": 100}
    )
    for n in (0, 1, 37, 99, 100, 250):
        x = torch.arange(1, n + 1, dtype=torch.float32)
        start, length = engine.placed(n, 100)
        row = torch.zeros(length)
        row[start : start + n] = x
        assert torch.equal(row, nemo._pad_audio(x)), n


def _staged_before(audios, pad_min, budget):
    """Reference staging, written the plain way: a zeroed buffer per sub-batch, each clip
    copied into its row."""
    rows = [engine.placed(len(a), pad_min) for a in audios]
    lens = [length for _, length in rows]
    for g in plan(lens, budget):
        host = torch.zeros(len(g), max(lens[i] for i in g))
        for k, i in enumerate(g):
            start = rows[i][0]
            host[k, start : start + len(audios[i])] = torch.from_numpy(
                np.ascontiguousarray(audios[i], dtype=np.float32)
            )
        yield host, torch.tensor([lens[i] for i in g]), torch.tensor(g)


def _staging_clips():
    g = np.random.default_rng(0)
    long = g.standard_normal(9000)  # float64: rounded to float32 on the way in
    return [
        g.standard_normal(n).astype(np.float32)
        for n in (3000, 0, 7000, 1000, 5000, 1500, 400, 2500)
    ] + [long, long[::3], np.full(1000, np.nan, np.float32)]  # strided; NaN kept as is


def _same_bits(a, b) -> bool:
    return a.shape == b.shape and torch.equal(a.view(torch.int32), b.view(torch.int32))


def _assert_same(got, want):
    _, host, ln, idx = got
    w_host, w_ln, w_idx = want
    assert host.dtype == torch.float32 and _same_bits(host, w_host)
    assert torch.equal(ln, w_ln) and torch.equal(idx, w_idx)


def test_staging_writes_what_the_zeroed_buffers_held(monkeypatch, restore_nemo):
    fast, _ = _cpu_transcriber(_Decoding())
    fast.pad_min, fast.budget = 2000, 12000  # short clips padded; several sub-batches
    audios = _staging_clips()
    got = list(fast._staged(audios, pin=False))
    want = list(_staged_before(audios, 2000, 12000))
    assert len(got) == len(want) > 3
    for g, w in zip(got, want, strict=True):
        assert g[0] is None  # no ring off the GPU
        _assert_same(g, w)


def test_ring_slots_are_reused_with_stale_contents_overwritten(monkeypatch, restore_nemo):
    fast, _ = _cpu_transcriber(_Decoding())
    fast.pad_min, fast.budget = 2000, 12000
    fast._ring = staging.PinnedBufferRing(slots=2, pin=False)  # the GPU path's ring, unpinned
    for slot in (fast._ring.take(12000, 8), fast._ring.take(12000, 8)):
        slot.floats.fill_(float("inf"))
        slot.ints.fill_(-1)
    audios = _staging_clips()
    for _ in range(2):  # every slot reused several times, across calls
        seen = []
        # each sub-batch is checked before the next is staged, as encode copies it
        for got, want in zip(
            fast._staged(audios, pin=True), _staged_before(audios, 2000, 12000), strict=True
        ):
            _assert_same(got, want)
            seen.append(got[0])
        assert len(seen) > 2 and len({id(s) for s in seen}) == 2


def test_a_ring_slot_is_handed_out_again_only_after_its_copies_ran():
    ring = staging.PinnedBufferRing(slots=2, pin=False)
    waits = []

    class Event:
        def synchronize(self):
            waits.append(1)

    first = ring.take(10, 2)
    first.event = Event()  # what Slot.copied records on a GPU
    assert ring.take(10, 2) is not first and waits == []
    assert ring.take(10, 2) is first and waits == [1]


def test_a_slot_grows_to_the_largest_sub_batch_and_keeps_its_buffer():
    ring = staging.PinnedBufferRing(slots=1, pin=False)
    small = ring.take(10, 2, minimum=100).floats
    assert small.numel() == 100 and ring.take(80, 2).floats is small
    assert ring.take(150, 2).floats.numel() == 150


def test_fill_refuses_a_clip_longer_than_its_row_or_not_1d():
    with pytest.raises(ValueError, match="does not fit"):
        staging.fill(torch.empty(4), [np.ones(3, np.float32)], [2], 4)
    with pytest.raises(ValueError, match="1-D"):
        staging.fill(torch.empty(4), [np.ones((4, 1), np.float32)], [0], 4)
    with pytest.raises(ValueError, match="at least one slot"):
        staging.PinnedBufferRing(slots=0)


def _ring_encode(fast, model, monkeypatch, slots=2):
    """``fast.encode`` taking the GPU path's ring on any device; returns the events seen:
    ("copied", slot) after a sub-batch's copies, ("forward", rows) for its encoder."""
    events = []
    fast._ring = staging.PinnedBufferRing(slots=slots, pin=torch.cuda.is_available())
    staged = fast._staged
    monkeypatch.setattr(fast, "_staged", lambda audios, pin: staged(audios, pin=True))
    copied = staging.Slot.copied

    def record(slot, device):
        events.append(("copied", id(slot)))
        if device.type == "cuda":
            copied(slot, device)

    monkeypatch.setattr(staging.Slot, "copied", record)
    if (
        next(model.parameters()).device.type != "cuda"
    ):  # .to("cpu") copies nothing: copy, as a GPU would
        real = staging.to_device
        monkeypatch.setattr(
            engine,
            "to_device",
            lambda slot, dev, *ts, **kw: real(slot, dev, *(t.clone() for t in ts), **kw),
        )
    forward = model.forward

    def encoder(input_signal, input_signal_length):
        events.append(("forward", input_signal.shape[0]))
        return forward(input_signal=input_signal, input_signal_length=input_signal_length)

    model.forward = encoder
    return events


def test_encode_records_each_slots_copies_before_its_encoder_runs(
    tokenizer_dir, monkeypatch, restore_nemo
):
    from conftest import tiny_v10_model

    model = tiny_v10_model(tokenizer_dir)
    fast = engine.FastTranscriber(model)
    fast.pad_min, fast.budget = 2000, 12000
    audios = _staging_clips()[:-1]  # no NaN through the model
    want, *_ = fast.encode(audios)  # the plain CPU path
    events = _ring_encode(fast, model, monkeypatch)
    got, *_ = fast.encode(audios)
    assert torch.equal(got, want)
    kinds = [kind for kind, _ in events]
    assert kinds == ["copied", "forward"] * (len(kinds) // 2) and len(kinds) > 4


@pytest.mark.skipif(not CUDA, reason="pinned staging needs a CUDA GPU")
def test_pinned_slots_are_not_refilled_while_their_copies_are_pending(
    tokenizer_dir, monkeypatch, restore_nemo
):
    from conftest import tiny_v10_model

    model = tiny_v10_model(tokenizer_dir).cuda()
    fast = engine.FastTranscriber(model)
    fast.pad_min, fast.budget = 2000, 12000
    events = _ring_encode(fast, model, monkeypatch)
    busy = torch.randn(4096, 4096, device="cuda")

    def encoder(input_signal, input_signal_length):  # the staged rows, after a long wait
        for _ in range(20):
            torch.mm(busy, busy)  # later copies queue behind this
        return input_signal[:, None, :].clone(), input_signal_length

    model.forward = encoder
    audios = _staging_clips()
    E, L, done = fast.encode(audios)
    done.synchronize()
    assert len(events) > 4  # more sub-batches than slots: every slot refilled
    for host, ln, idx in _staged_before(audios, 2000, 12000):
        for k, i in enumerate(idx.tolist()):
            assert _same_bits(E[i, 0, : host.shape[1]].cpu(), host[k]), i
            assert L[i] == ln[k]


def test_attention_matches_nemo_on_real_frames():
    torch.manual_seed(0)
    B, T, D, H = 3, 11, 32, 4
    attn = RelPositionMultiHeadAttention(
        n_head=H, n_feat=D, dropout_rate=0.0, pos_bias_u=None, pos_bias_v=None
    )
    torch.nn.init.normal_(attn.pos_bias_u, std=0.2)
    torch.nn.init.normal_(attn.pos_bias_v, std=0.2)
    attn.eval()
    pos = RelPositionalEncoding(d_model=D, dropout_rate=0.0)
    pos.extend_pe(T, torch.device("cpu"), torch.float32)
    x = torch.randn(B, T, D)
    _, pos_emb = pos(x)
    lengths = [T, 7, 2]
    _, att_mask = _padding_masks(lengths, T)
    with torch.no_grad():
        ref = attn(query=x, key=x, value=x, mask=att_mask, pos_emb=pos_emb)
        attention.derive(attn)
        out = attention.forward(attn, x, att_mask, pos_emb)
    for b, n in enumerate(lengths):  # padded query rows differ by design (NeMo zeroes them)
        torch.testing.assert_close(out[b, :n], ref[b, :n], rtol=1e-5, atol=1e-5)


def test_attention_refuses_a_positional_embedding_for_limited_context():
    attn = RelPositionMultiHeadAttention(
        n_head=2, n_feat=8, dropout_rate=0.0, pos_bias_u=None, pos_bias_v=None
    )
    with torch.no_grad():
        attention.derive(attn)
    with pytest.raises(ValueError, match="full context"):
        attention.forward(attn.eval(), torch.randn(1, 5, 8), None, torch.randn(1, 7, 8))


def test_conv_module_matches_nemo_with_folded_batch_norm():
    torch.manual_seed(0)
    B, T, D = 2, 13, 16
    mod = ConformerConvolution(d_model=D, kernel_size=5, norm_type="batch_norm")
    bn = mod.batch_norm
    bn.running_mean.normal_()
    bn.running_var.uniform_(0.5, 2.0)
    torch.nn.init.normal_(bn.weight)
    torch.nn.init.normal_(bn.bias)
    mod.eval()
    assert conv.check(mod) is None
    conv.fold(mod)
    x = torch.randn(B, T, D)
    pad, _ = _padding_masks([T, 9], T)
    with torch.no_grad():
        torch.testing.assert_close(
            conv.forward(mod, x, pad), mod(x, pad_mask=pad), rtol=1e-5, atol=1e-5
        )


def _tiny_encoder(**kw):
    torch.manual_seed(0)
    enc = ConformerEncoder(**{**TINY_ENCODER, "n_heads": 4, "conv_kernel_size": 5, **kw})
    for m in enc.modules():
        if isinstance(m, torch.nn.BatchNorm1d):
            m.running_mean.normal_(0, 0.1)
            m.running_var.uniform_(0.5, 2.0)
    return enc.eval()


def _run(enc, feats, lengths):
    with torch.no_grad():
        out, out_len = enc(audio_signal=feats, length=lengths)
    return out, out_len


def _installed():
    """A tiny encoder with the compiled stack installed, and a batch for it."""
    enc = _tiny_encoder()
    feats, lengths = torch.randn(2, 16, 96), torch.tensor([96, 57])
    stack.install(enc)
    return enc, feats, lengths


def _assert_close_on_frames(out, out_len, ref):
    for b, n in enumerate(out_len.tolist()):
        torch.testing.assert_close(out[b, :, :n], ref[b, :, :n], rtol=1e-4, atol=1e-4)


@pytest.fixture
def eager_compile(monkeypatch):
    """torch.compile as the identity: the stack's math, without a compiler on the test host."""
    monkeypatch.setattr(torch, "compile", lambda fn, **kw: fn)


def test_compiled_stack_matches_nemo_and_falls_back_outside_offline_inference(eager_compile):
    enc = _tiny_encoder()
    feats = torch.randn(2, 16, 96)
    lengths = torch.tensor([96, 57])
    ref, ref_len = _run(enc, feats, lengths)
    assert stack.check(enc) is None
    assert stack.install(enc) == 2
    out, out_len = _run(enc, feats, lengths)
    assert torch.equal(out_len, ref_len)
    _assert_close_on_frames(out, out_len, ref)
    calls = []
    first = enc.layers[0]._fast_stack
    first.compiled_stack = lambda *a, **k: calls.append(1) or stack._stack(*a, **k)
    _run(enc, feats, lengths)
    assert calls == [1]  # one stack call per encoder call
    out_g, _ = enc(audio_signal=feats, length=lengths)  # gradients on: NeMo's own forward
    assert calls == [1] and torch.equal(out_g.detach(), ref)
    # training: NeMo's own forward (dropout 0 and BN stats frozen here, so the same values)
    enc.train()
    for m in enc.modules():
        if isinstance(m, torch.nn.BatchNorm1d):
            m.eval()
    with torch.no_grad():
        out_t, _ = enc(audio_signal=feats, length=lengths)
    assert calls == [1] and torch.equal(out_t, ref)


def test_compiled_stack_refuses_hooks_and_limited_context():
    enc = _tiny_encoder()
    enc.layers[1].feed_forward1.register_forward_hook(lambda *a: None)
    assert stack.check(enc) is None  # a module the compiled layer calls: its hook runs
    enc = _tiny_encoder()
    enc.layers[1].self_attn.linear_v.register_forward_hook(lambda *a: None)
    assert "forward hooks" in stack.check(enc)  # read as derived weights: would be skipped
    with pytest.raises(ValueError, match="forward hooks"):
        stack.install(enc)
    enc = _tiny_encoder(att_context_size=[8, 0])
    lengths = torch.tensor([96, 57])
    feats = torch.randn(2, 16, 96)
    ref, _ = _run(enc, feats, lengths)
    stack.install(enc)
    with torch.no_grad():  # limited context: NeMo's own forward
        assert enc.layers[0]._fast_stack.decide(None, None) is None
    out, _ = _run(enc, feats, lengths)
    assert torch.equal(out, ref)


def _nemo_reference(enc, feats, lengths):
    """NeMo's own forward on an installed encoder (gradients on make it fall back)."""
    with torch.enable_grad():
        out, out_len = enc(audio_signal=feats, length=lengths)
    return out.detach(), out_len


def test_compiled_stack_follows_weights_changed_after_install(eager_compile):
    enc, feats, lengths = _installed()
    _run(enc, feats, lengths)  # derived weights in use
    layer = enc.layers[1]
    with torch.no_grad():  # as load_state_dict writes them: in place
        layer.self_attn.linear_k.weight.mul_(1.5)
        layer.conv.depthwise_conv.weight.add_(0.1)
        layer.conv.batch_norm.running_var.mul_(2.0)
    ref, _ = _nemo_reference(enc, feats, lengths)
    out, out_len = _run(enc, feats, lengths)
    _assert_close_on_frames(out, out_len, ref)


def test_compiled_stack_rechecks_hooks_added_after_install(eager_compile):
    enc, feats, lengths = _installed()
    _run(enc, feats, lengths)
    seen = []
    # a hook on a module the compiled layers bypass: NeMo's own forward, so the hook runs
    h = enc.layers[0].conv.pointwise_conv1.register_forward_hook(lambda *a: seen.append(1))
    out, _ = _run(enc, feats, lengths)
    assert enc.layers[0]._fast_stack.disabled and len(seen) == 1
    ref, _ = _nemo_reference(enc, feats, lengths)
    assert torch.equal(out, ref)
    h.remove()
    _run(enc, feats, lengths)
    assert enc.layers[0]._fast_stack.disabled is None and len(seen) == 2  # fast again


@pytest.fixture
def dynamo_eager(monkeypatch):
    """torch.compile through dynamo (guards, recompiles) with the eager backend: no
    compiler needed on the test host."""
    real = torch.compile
    monkeypatch.setattr(torch, "compile", lambda fn, **kw: real(fn, backend="eager", **kw))
    torch._dynamo.reset()
    yield
    torch._dynamo.reset()


def test_compiled_stack_runs_hooks_added_after_the_first_compile(dynamo_eager):
    enc, feats, lengths = _installed()
    _run(enc, feats, lengths)  # compiled without the hook
    seen = []

    def double(m, i, o):
        seen.append(1)
        return o * 2

    enc.layers[1].feed_forward2.register_forward_hook(double)  # a module the graph calls
    out, out_len = _run(enc, feats, lengths)
    assert seen == [1] and enc.layers[0]._fast_stack.mode == "stack"
    ref, _ = _nemo_reference(enc, feats, lengths)
    _assert_close_on_frames(out, out_len, ref)


def test_a_layer_called_on_its_own_runs_only_itself(eager_compile):
    enc = _tiny_encoder()
    stack.install(enc)
    x = torch.randn(2, 12, 32)
    _, pos_emb = enc.pos_enc(x)
    _, att_mask = _padding_masks([12, 12], 12)
    with torch.no_grad():
        got = enc.layers[0](x=x, att_mask=att_mask, pos_emb=pos_emb)
    with torch.enable_grad():
        ref = enc.layers[0](x=x, att_mask=att_mask, pos_emb=pos_emb).detach()
    torch.testing.assert_close(got, ref, rtol=1e-4, atol=1e-4)


def test_compiled_stack_installs_on_a_model_made_under_inference_mode(eager_compile):
    feats, lengths = torch.randn(2, 16, 96), torch.tensor([96, 57])
    with torch.inference_mode():  # inference tensors keep no version counter
        enc = _tiny_encoder()
        ref, _ = enc(audio_signal=feats, length=lengths)
        stack.install(enc)
        out, out_len = enc(audio_signal=feats, length=lengths)
        enc.to(torch.float64)  # buffers replaced under inference mode
        out64, _ = enc(audio_signal=feats.double(), length=lengths)
    _assert_close_on_frames(out, out_len, ref)
    _assert_close_on_frames(out64.float(), out_len, ref)


def test_compiled_stack_follows_buffers_replaced_after_install(eager_compile):
    enc, feats, lengths = _installed()
    _run(enc, feats, lengths)
    bn = enc.layers[0].conv.batch_norm
    bn.running_var = bn.running_var.clone()  # a new buffer object, as Module.to makes
    _run(enc, feats, lengths)
    with torch.no_grad():
        bn.running_var.mul_(3.0)  # then written in place
    out, out_len = _run(enc, feats, lengths)
    ref, _ = _nemo_reference(enc, feats, lengths)
    _assert_close_on_frames(out, out_len, ref)


def test_refresh_remakes_weights_after_writes_the_check_cannot_see(eager_compile):
    enc, feats, lengths = _installed()
    _run(enc, feats, lengths)
    enc.layers[1].self_attn.linear_q.weight.data.mul_(2.0)  # no version bump
    ref, _ = _nemo_reference(enc, feats, lengths)
    stale, _ = _run(enc, feats, lengths)
    assert not torch.allclose(stale, ref, atol=1e-4)
    refresh(types.SimpleNamespace(encoder=enc))
    out, out_len = _run(enc, feats, lengths)
    _assert_close_on_frames(out, out_len, ref)


def test_a_condition_on_the_first_layer_while_it_is_set(dynamo_eager):
    """A pre-hook with kwargs on the first layer that replaces its input, registered only
    while a condition is in use (as a speaker condition is): per-layer mode with the hook
    applied while it is there, the whole stack again once it is removed."""
    enc, feats, lengths = _installed()
    fast = enc.layers[0]._fast_stack
    plain, out_len = _run(enc, feats, lengths)
    assert fast.mode == "stack"
    condition = torch.randn(32)

    def conditioned(layer, args, kwargs):
        kwargs["x"] = kwargs["x"] + condition
        return args, kwargs

    handle = enc.layers[0].register_forward_pre_hook(conditioned, with_kwargs=True)
    out, _ = _run(enc, feats, lengths)
    assert fast.mode == "layers"
    ref, _ = _nemo_reference(enc, feats, lengths)
    _assert_close_on_frames(out, out_len, ref)
    assert not torch.allclose(out, plain, atol=1e-3)  # the condition took effect
    handle.remove()
    again, _ = _run(enc, feats, lengths)
    assert fast.mode == "stack"
    torch.testing.assert_close(again, plain)


@pytest.mark.parametrize(
    "ctx",
    [StreamingContext(left=3, chunk=2, right=1, offset=1), StreamingContext(4, 3, 0)],
    ids=["right1-offset1", "right0"],
)
@pytest.mark.parametrize("conditioned", [False, True], ids=["stack", "layers"])
def test_compiled_layers_apply_a_streaming_window_as_its_hooks_do(dynamo_eager, ctx, conditioned):
    """Inside ``streaming_mode`` the compiled layers run (whole stack, or layer by layer
    with a condition on a layer past the first) and give what NeMo's forward gives with the
    window's hooks; outside it, the offline encoder again."""
    enc = _tiny_encoder()
    feats, lengths = torch.randn(2, 16, 96), torch.tensor([96, 57])
    if conditioned:
        shift = lambda layer, args, kwargs: (args, {**kwargs, "x": kwargs["x"] + 0.5})  # noqa: E731
        enc.layers[1].register_forward_pre_hook(shift, with_kwargs=True)
    offline, _ = _run(enc, feats, lengths)
    with streaming_mode(enc, ctx):
        ref, ref_len = _run(enc, feats, lengths)  # NeMo's forward with the window's hooks
    stack.install(enc)
    fast = enc.layers[0]._fast_stack
    with streaming_mode(enc, ctx):
        assert stack.check(enc) is None  # the window's hooks are not refused
        out, out_len = _run(enc, feats, lengths)
        assert fast.mode == ("layers" if conditioned else "stack")
        nemo, _ = _nemo_reference(enc, feats, lengths)  # the fall-back keeps the hooks
    assert torch.equal(out_len, ref_len)
    _assert_close_on_frames(out, out_len, ref)
    torch.testing.assert_close(nemo, ref)
    assert not torch.allclose(ref, offline, atol=1e-3)  # the window took effect
    again, again_len = _run(enc, feats, lengths)
    assert fast.window == (None, None) and fast.mode == ("layers" if conditioned else "stack")
    _assert_close_on_frames(again, again_len, offline)


def test_hooks_added_where_a_streams_window_was_are_not_skipped(eager_compile):
    """Hooks registered right after a stream, one on each module the window hooked, leave
    as many hooks as the stream had: they are still noticed, and NeMo's forward runs them."""
    enc = _tiny_encoder()
    feats, lengths = torch.randn(2, 16, 96), torch.tensor([96, 57])
    stack.install(enc)
    fast = enc.layers[0]._fast_stack
    with streaming_mode(enc, StreamingContext(3, 2, 1)):
        _run(enc, feats, lengths)
        windowed = [
            m
            for m in enc.modules()
            if any(
                map(is_window_hook, (*m._forward_hooks.values(), *m._forward_pre_hooks.values()))
            )
        ]
    assert windowed
    seen = []
    for m in windowed:
        m.register_forward_hook(lambda *a: seen.append(1))
    out, out_len = _run(enc, feats, lengths)
    assert fast.mode is None and len(seen) == len(windowed)
    _assert_close_on_frames(out, out_len, _nemo_reference(enc, feats, lengths)[0])


def test_fast_hypotheses_equal_nemo(restore_nemo):
    hyps = rnnt_utils.BatchedHyps(batch_size=3, init_length=4, is_with_durations=True)
    for step in range(3):
        idx = torch.tensor([0, 2]) if step < 2 else torch.tensor([0])
        n = idx.numel()
        hyps.add_results_(
            idx, torch.tensor([5 + step] * n), torch.tensor([step] * n), torch.tensor([-0.5] * n),
            token_durations=torch.tensor([1 + step] * n),
        )  # fmt: skip
    ref = rnnt_utils.batched_hyps_to_hypotheses(hyps, None, batch_size=3)
    fast_batched_hyps_to_hypotheses()
    fast_batched_hyps_to_hypotheses()  # idempotent
    got = rnnt_utils.batched_hyps_to_hypotheses(hyps, None, batch_size=3)
    assert len(got) == len(ref) == 3
    for a, b in zip(got, ref, strict=True):
        assert a.score == b.score
        for k in ("y_sequence", "timestamp", "token_duration"):
            assert torch.equal(torch.as_tensor(getattr(a, k)), torch.as_tensor(getattr(b, k))), k


def test_normalize_without_the_sync_equals_nemo(restore_nemo):
    nemo = features.normalize_batch  # NeMo's own, before the patch
    no_sync_normalize_batch()
    no_sync_normalize_batch()  # idempotent
    fast = features.normalize_batch
    assert fast is not nemo
    torch.manual_seed(0)
    x = torch.randn(4, 8, 50)
    seq_len = torch.tensor([50, 31, 2, 17])
    for kind in ("per_feature", "all_features"):
        for got, ref in zip(fast(x, seq_len, kind), nemo(x, seq_len, kind), strict=True):
            assert torch.equal(got, ref), kind


class _FakeTransducer(torch.nn.Module):
    def __init__(self, decoding):
        super().__init__()
        self.lin = torch.nn.Linear(2, 2)
        self.decoding = decoding


class _Decoding:
    """Stands in for NeMo's decoding object: one hypothesis per item, its text the index."""

    def __init__(self):
        self.calls = []

    def rnnt_decoder_predictions_tensor(
        self, encoder_output, encoded_lengths, return_hypotheses=False, partial_hypotheses=None
    ):
        self.calls.append((encoder_output, encoded_lengths))
        return [types.SimpleNamespace(text=f" {i} ") for i in range(encoder_output.shape[0])]


def test_engine_refuses_non_transducers():
    with pytest.raises(ValueError, match="transducers"):
        require_transducer(_FakeTransducer(None))
    require_transducer(_FakeTransducer(_Decoding()))  # on any device


def test_accelerate_refuses_non_transducers_and_bad_args_before_changing():
    with pytest.raises(ValueError, match="transducers"):
        accelerate(_FakeTransducer(None))
    model = _FakeTransducer(_Decoding())  # no encoder or preprocessor: nothing is touched
    with pytest.raises(ValueError, match="attention_backend"):
        accelerate(model, attention_backend="flash")
    with pytest.raises(ValueError, match="precision"):
        accelerate(model, precision="int4")
    with pytest.raises(ValueError, match="encoder_backend"):
        accelerate(model, encoder_backend="trt")


def _accelerate_on_fake_cuda(monkeypatch, triton):
    """``accelerate`` on a stand-in model pretending to be on CUDA, with ``triton`` as the
    Triton module the subsampling imported (None: not installed)."""
    monkeypatch.setattr(subsampling, "triton", triton)
    monkeypatch.setattr(fp8, "triton", triton)
    model = _FakeTransducer(_Decoding())
    model.encoder = _tiny_encoder()
    model.preprocessor = types.SimpleNamespace(featurizer=_featurizer("cpu"))
    fake_cuda_param = types.SimpleNamespace(device=types.SimpleNamespace(type="cuda"))
    monkeypatch.setattr(model, "parameters", lambda: iter([fake_cuda_param]))
    return accelerate(model), model


SUB_BATCHES = "length-sorted sub-batches of at most 1000 padded s, pipelined decode"


def test_accelerate_skips_the_compiled_parts_without_triton(monkeypatch, restore_nemo, capsys):
    fast, model = _accelerate_on_fake_cuda(monkeypatch, triton=None)
    assert fast.installed == [SUB_BATCHES]
    assert not hasattr(model.encoder, "_fast_stack")  # NeMo's encoder, untouched
    err = capsys.readouterr().err.splitlines()
    assert err == [
        "haas_asr.fast: skipped compiled encoder stack (triton is not installed, and "
        "torch.compile needs it on a GPU)",
        "haas_asr.fast: skipped fused subsampling (triton is not installed)",
        "haas_asr.fast: skipped bucketed STFT (featurizer not on CUDA)",
    ]


def test_accelerate_installs_the_parts_that_apply(monkeypatch, restore_nemo, capsys, eager_compile):
    fast, model = _accelerate_on_fake_cuda(monkeypatch, triton=types.SimpleNamespace())
    assert fast.installed == [
        SUB_BATCHES,
        "2 conformer layers as one compiled graph, attention backend efficient",
    ]
    assert model.encoder._fast_stack is model.encoder.layers[0]._fast_stack
    err = capsys.readouterr().err.splitlines()
    assert err == [
        # the tiny encoder's subsampling has a shape the kernels do not tile
        "haas_asr.fast: skipped fused subsampling (16 channels (a multiple of 128 needed))",
        "haas_asr.fast: skipped bucketed STFT (featurizer not on CUDA)",
    ]


def test_accelerate_auto_backend_routes_blackwell_vs_hopper(
    monkeypatch, restore_nemo, eager_compile
):
    monkeypatch.setattr(subsampling, "triton", types.SimpleNamespace())
    monkeypatch.setattr(mxfp8, "derive", lambda layer: setattr(layer, "_fast_mxfp8", {}))
    monkeypatch.setattr(fp8, "derive", lambda layer: setattr(layer, "_fast_fp8", {}))
    monkeypatch.setattr(fp8, "probe_rowwise_fp8", lambda dev: (True, 2048))

    # Hopper (SM90): precision="auto", encoder_backend="auto" -> rowwise FP8 + AOTI
    m_hopper = _FakeTransducer(_Decoding())
    m_hopper.encoder = _tiny_encoder()
    m_hopper.preprocessor = types.SimpleNamespace(featurizer=_featurizer("cpu"))
    fake_cuda_param = types.SimpleNamespace(device=types.SimpleNamespace(type="cuda"))
    monkeypatch.setattr(m_hopper, "parameters", lambda: iter([fake_cuda_param]))
    orig_params = m_hopper.encoder.layers[0].parameters
    monkeypatch.setattr(m_hopper.encoder.layers[0], "parameters", lambda: iter([fake_cuda_param]))
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda dev=None: (9, 0))
    monkeypatch.setattr(mxfp8, "check", lambda enc: "SM90 < SM100")
    monkeypatch.setattr(fp8, "check", lambda enc: None)
    monkeypatch.setattr(aoti, "check", lambda enc, precision="bf16": None)
    fake_runner = types.SimpleNamespace(pt2_path=None, precision="fp8")
    aoti_calls = []
    monkeypatch.setattr(
        aoti,
        "build_or_load",
        lambda enc, precision="bf16", cache_dir=None: aoti_calls.append(precision) or fake_runner,
    )
    fast_h = accelerate(m_hopper)
    monkeypatch.setattr(m_hopper.encoder.layers[0], "parameters", orig_params)
    assert aoti_calls == ["fp8"]
    assert any("AOTInductor C++ (.pt2), dynamic rowwise FP8" in s for s in fast_h.installed)

    # Blackwell (SM100+): precision="auto", encoder_backend="auto" -> MXFP8 + torch.compile
    # (no AOTI)
    m_blackwell = _FakeTransducer(_Decoding())
    m_blackwell.encoder = _tiny_encoder()
    m_blackwell.preprocessor = types.SimpleNamespace(featurizer=_featurizer("cpu"))
    monkeypatch.setattr(m_blackwell, "parameters", lambda: iter([fake_cuda_param]))
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda dev=None: (10, 0))
    monkeypatch.setattr(mxfp8, "check", lambda enc: None)
    aoti_calls.clear()
    fast_b = accelerate(m_blackwell)
    assert aoti_calls == []
    assert any("one compiled graph, dynamic Blackwell MXFP8" in s for s in fast_b.installed)

    # Blackwell, precision="fp8" asked for: rowwise FP8 is kept, not upgraded to MXFP8
    m_fp8 = _FakeTransducer(_Decoding())
    m_fp8.encoder = _tiny_encoder()
    m_fp8.preprocessor = types.SimpleNamespace(featurizer=_featurizer("cpu"))
    monkeypatch.setattr(m_fp8, "parameters", lambda: iter([fake_cuda_param]))
    fast_fp8 = accelerate(m_fp8, precision="fp8")
    assert aoti_calls == []
    assert any("one compiled graph, dynamic rowwise FP8" in s for s in fast_fp8.installed)


def _accelerate_on_fake_hopper(monkeypatch, why_fp8, why_aoti, **options):
    """What ``accelerate`` printed on a stand-in model pretending to be on a Hopper GPU
    whose FP8 and AOTInductor checks answer ``why_fp8`` and ``why_aoti``."""
    monkeypatch.setattr(subsampling, "triton", types.SimpleNamespace())
    model = _FakeTransducer(_Decoding())
    model.encoder = _tiny_encoder()
    model.preprocessor = types.SimpleNamespace(featurizer=_featurizer("cpu"))
    fake_cuda_param = types.SimpleNamespace(device=types.SimpleNamespace(type="cuda"))
    monkeypatch.setattr(model, "parameters", lambda: iter([fake_cuda_param]))
    layer = model.encoder.layers[0]
    orig_params = layer.parameters
    # only the first call (the capability probe) sees the stand-in parameter
    calls = iter([iter([fake_cuda_param])])
    monkeypatch.setattr(layer, "parameters", lambda: next(calls, None) or orig_params())
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda dev=None: (9, 0))
    monkeypatch.setattr(mxfp8, "check", lambda enc: "not Blackwell")
    monkeypatch.setattr(fp8, "check", lambda enc: why_fp8)
    monkeypatch.setattr(aoti, "check", lambda enc, precision="bf16": why_aoti)
    accelerate(model, **options)
    return model


def test_auto_stays_quiet_only_about_what_the_host_lacks(
    monkeypatch, restore_nemo, capsys, eager_compile
):
    def messages(why_fp8, why_aoti, **options):
        capsys.readouterr()
        _accelerate_on_fake_hopper(monkeypatch, why_fp8, why_aoti, **options)
        err = capsys.readouterr().err
        return "rowwise FP8" in err, "AOTInductor" in err

    old_gpu = fp8.capability_reason(fp8.FP8_MIN_CAP, fp8.FP8_LABEL)
    assert old_gpu in fp8.QUIET_REASONS
    # "auto": a host without FP8 or without AOTInductor's needs is not worth a message
    for quiet in (_util.NO_TRITON, _util.ENCODER_NOT_ON_CUDA, old_gpu):
        assert messages(quiet, _util.NO_TRITON) == (False, False)
    assert messages(old_gpu, _util.ENCODER_NOT_ON_CUDA) == (False, False)
    # ... but a model that could have had them and did not is
    assert messages("encoder is torch.float32, not bfloat16", "no C++ compiler") == (True, True)
    # and so is anything that was asked for by name
    assert messages(old_gpu, _util.NO_TRITON, precision="fp8") == (True, False)
    assert messages(old_gpu, _util.NO_TRITON, encoder_backend="aoti") == (False, True)


def test_fp8_names_an_old_gpu_with_the_quiet_reason(monkeypatch):
    encoder = _tiny_encoder()
    fake_cuda_param = types.SimpleNamespace(
        device=types.SimpleNamespace(type="cuda"), dtype=torch.bfloat16
    )
    monkeypatch.setattr(fp8, "triton", types.SimpleNamespace())
    monkeypatch.setattr(encoder.layers[0], "parameters", lambda: iter([fake_cuda_param]))
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda dev=None: (8, 0))
    why = fp8.check(encoder)
    assert why == fp8.capability_reason(fp8.FP8_MIN_CAP, fp8.FP8_LABEL)
    assert why in fp8.QUIET_REASONS


def test_cxx_compiler_takes_the_program_cxx_names(monkeypatch):
    found = {"g++": "/bin/g++", "c++": "/bin/c++", "clang++": "/opt/clang++"}
    monkeypatch.setattr(_util.shutil, "which", found.get)
    monkeypatch.setenv("CXX", "clang++")
    assert _util.cxx_compiler() == "/opt/clang++"
    monkeypatch.setenv("CXX", "ccache g++ -fuse-ld=lld")  # a launcher: its first word
    assert _util.cxx_compiler() is None
    found["ccache"] = "/bin/ccache"
    assert _util.cxx_compiler() == "/bin/ccache"
    monkeypatch.setenv("CXX", "missing++")  # set but not there: no silent other compiler
    assert _util.cxx_compiler() is None
    monkeypatch.setenv("CXX", 'g++ "')  # unbalanced quotes: no compiler, no crash
    assert _util.cxx_compiler() is None
    monkeypatch.delenv("CXX")
    assert _util.cxx_compiler() == "/bin/g++"
    del found["g++"]
    assert _util.cxx_compiler() == "/bin/c++"
    del found["c++"]
    assert _util.cxx_compiler() is None


def test_check_win_spec_takes_only_int32_4_on_the_device():
    cpu = torch.device("cpu")
    _util.check_win_spec(torch.zeros(4, dtype=torch.int32), cpu)
    for bad in (
        torch.zeros(4, dtype=torch.int64),
        torch.zeros(3, dtype=torch.int32),
        torch.zeros(1, 4, dtype=torch.int32),
    ):
        with pytest.raises(ValueError, match=r"win_spec must be int32\[4\] on cpu"):
            _util.check_win_spec(bad, cpu)
    with pytest.raises(ValueError, match="on cuda:0, got .* on cpu"):
        _util.check_win_spec(torch.zeros(4, dtype=torch.int32), torch.device("cuda:0"))


def test_kda_check_layers_refuses_an_empty_or_mixed_prediction_network():
    def network(*head_dims):
        net = kda.KDAPredictionNetwork.__new__(kda.KDAPredictionNetwork)
        torch.nn.Module.__init__(net)
        net.layers = torch.nn.ModuleList(_KDALayerShape(d) for d in head_dims)
        return net

    assert kda.check_layers(torch.nn.Linear(2, 2)) == (
        "prediction network is Linear, not KDAPredictionNetwork"
    )
    assert kda.check_layers(network()) == "no KDA layers"
    assert kda.check_layers(network(32, 32)) is None
    assert kda.check_layers(network(32, 64)) == "layer 1 head geometry differs from layer 0"
    assert kda.check_layers(network(16, 16)) is None  # any width ...
    assert kda.check_layers(network(16, 16), head_dims=(32, 64, 128)) == (
        "layer 0 head_dim=16 not in (32, 64, 128)"  # ... unless the caller lists them
    )


class _KDALayerShape(torch.nn.Module):
    """The attributes of a KDA layer that ``kda.check_layers`` reads."""

    def __init__(self, head_dim):
        super().__init__()
        self.use_short_conv, self.conv_size, self.conv_bias = True, 4, False
        self.num_heads = self.num_v_heads = 2
        self.head_k_dim = self.head_v_dim = head_dim
        self.o_norm = torch.nn.Identity()
        self.o_norm.activation, self.o_norm.bias = "sigmoid", None


def test_only_the_mode_hook_on_the_prediction_network_is_not_foreign():
    dec_rnn = torch.nn.Linear(2, 2)
    decoder = torch.nn.Module()
    decoder.prediction = torch.nn.ModuleDict({"dec_rnn": dec_rnn})
    model = types.SimpleNamespace(decoder=decoder, joint=torch.nn.Linear(2, 2))
    assert not _tdt_common.has_foreign_hooks(model)

    def mode_hook(module, args):
        return None

    handle = dec_rnn.register_forward_pre_hook(mode_hook)
    assert _tdt_common.has_foreign_hooks(model)  # not known as the model's mode hook
    model._prednet_hook = mode_hook
    assert not _tdt_common.has_foreign_hooks(model)
    # the same function anywhere else, or as a forward hook, is foreign
    other = model.joint.register_forward_pre_hook(mode_hook)
    assert _tdt_common.has_foreign_hooks(model)
    other.remove()
    after = dec_rnn.register_forward_hook(lambda module, args, out: None)
    assert _tdt_common.has_foreign_hooks(model)
    after.remove()
    post = dec_rnn.register_forward_hook(mode_hook)
    assert _tdt_common.has_foreign_hooks(model)
    post.remove()
    handle.remove()
    assert not _tdt_common.has_foreign_hooks(model)


def _cpu_transcriber(decoding):
    """A FastTranscriber on a stand-in model on the CPU (decode only: the stand-in has no
    encoder)."""
    model = _FakeTransducer(decoding)
    model.preprocessor = types.SimpleNamespace(
        featurizer=types.SimpleNamespace(sample_rate=16000, hop_length=160, dither=1e-5, pad_to=16)
    )
    return fast_on_cpu(model), model


def test_decoding_goes_through_the_models_own_decoding_object(monkeypatch, restore_nemo):
    decoding = _Decoding()
    decoding.durations = ListConfig([0, 1, 2, 3, 4])
    fast, model = _cpu_transcriber(decoding)
    featurizer = model.preprocessor.featurizer
    assert (featurizer.dither, featurizer.pad_to) == (0.0, 0)  # as transcribe sets them
    assert decoding.durations == [0, 1, 2, 3, 4] and isinstance(decoding.durations, list)

    # A wrapper put on the decoding object after the transcriber was built, the way a
    # model class wraps it (a mode, for example): every decode must go through it.
    seen = []

    def with_mode(original, encoder_output, encoded_lengths, *args, **kwargs):
        seen.append(kwargs)
        return original(encoder_output, encoded_lengths, *args, **kwargs)

    decoding.rnnt_decoder_predictions_tensor = functools.partial(
        with_mode, decoding.rnnt_decoder_predictions_tensor
    )
    encoded, lengths = torch.zeros(3, 4, 5), torch.tensor([5, 3, 1])
    assert fast.decode(encoded, lengths) == ["0", "1", "2"]
    assert seen == [{"return_hypotheses": False}]
    assert decoding.calls[0][0] is encoded and decoding.calls[0][1] is lengths
    assert fast.decode(None, None) == []  # an empty call


def test_per_clip_voiceprints_through_use_speaker_vs_call(monkeypatch, restore_nemo, model):
    # Sub-batches are sorted by length, so external multi-row use_speaker is refused,
    # while speaker= on fast(...) reorders per-clip voiceprints to match each sub-batch.
    fast = fast_on_cpu(model)
    voiceprints = torch.stack([unit_voiceprint(0), unit_voiceprint(1)])
    with model.use_speaker(voiceprints), pytest.raises(ValueError, match="speaker="):
        fast.encode(clips(2))
    with model.use_speaker([voiceprints[0]]), pytest.raises(ValueError, match="speaker="):
        fast.encode(clips(2))
    assert model._speaker_rows == 0  # the block has ended
    with model.use_speaker(voiceprints[0]):
        assert model._speaker_rows == 1  # single broadcast voiceprint is accepted
    with model.use_speaker([None, None]):
        fast.encode(clips(2))  # all-None leaves nothing conditioned
    assert len(fast(clips(2), speaker=voiceprints)) == 2


def test_fast_multi_speaker_reorders_sub_batches_and_matches_transcribe(
    monkeypatch, restore_nemo, model
):
    # Different lengths with a tight budget so plan() reorders and splits into multiple sub-batches.
    fast = fast_on_cpu(model)
    fast.budget = int(4.5 * engine.sample_rate(model))
    base = clips()
    audios = [
        base[0],  # 1.0 s
        np.concatenate([base[1], base[1], base[1]]),  # 2.25 s
        np.concatenate([base[2], base[2]]),  # 1.125 s
        np.concatenate([base[0], base[0], base[0]]),  # 3.0 s
    ]
    v0 = model.embed_speaker(audios[0])
    v1 = model.embed_speaker(audios[1])
    v2 = model.embed_speaker(audios[2])

    plain = fast(audios)
    with_v0 = fast(audios, speaker=v0)
    with_v1 = fast(audios, speaker=v1)
    with_v2 = fast(audios, speaker=v2)

    mixed = [v0, None, v2, v1]
    got_mixed = fast(audios, speaker=mixed)
    assert got_mixed == [with_v0[0], plain[1], with_v2[2], with_v1[3]]
    assert got_mixed == haas_asr.transcribe(model, audios, batch_size=2, speaker=mixed)

    batched = torch.stack([v0, v1, v2, v0])
    got_batched = fast(audios, speaker=batched)
    assert got_batched == [with_v0[0], with_v1[1], with_v2[2], with_v0[3]]
    assert got_batched == haas_asr.transcribe(model, audios, batch_size=2, speaker=batched)

    assert fast(audios, speaker=[None] * len(audios)) == plain
    assert fast([], speaker=[]) == []
    assert fast([], speaker=v0) == []

    # Vocabulary + mode + mixed speakers
    want_vm = haas_asr.transcribe(
        model, audios, batch_size=2, vocabulary=TINY_VOCABULARY, mode="intended", speaker=mixed
    )
    assert fast(audios, vocabulary=TINY_VOCABULARY, mode="intended", speaker=mixed) == want_vm

    with pytest.raises(ValueError, match="2 voiceprints for 4 clips"):
        fast(audios, speaker=[v0, v1])
    with model.use_speaker(v0), pytest.raises(RuntimeError, match="do not nest"):
        fast(audios, speaker=mixed)
    assert model._speaker_rows == 0


def test_compiled_stack_keeps_fused_stack_mode_with_layer0_speaker_hook(dynamo_eager, model):
    """Layer-0 speaker conditioning keeps the compiled encoder in single-graph ``stack``
    mode (both offline and in streaming_mode), while foreign hooks still fall back cleanly."""
    audios = clips()
    v0, v2 = model.embed_speaker(audios[0]), model.embed_speaker(audios[2])
    lens = torch.tensor([len(a) for a in audios])
    wav = torch.zeros(len(audios), int(lens.max()))
    for i, a in enumerate(audios):
        wav[i, : len(a)] = torch.as_tensor(a)
    with torch.no_grad():
        feats, flens = model.preprocessor(input_signal=wav, length=lens)
        ref_plain, out_len = model.encoder(audio_signal=feats, length=flens)
        with model.use_speaker(v0):
            ref_v0, _ = model.encoder(audio_signal=feats, length=flens)
        with model.use_speaker([v0, None, v2]):
            ref_mixed, _ = model.encoder(audio_signal=feats, length=flens)
        ctx = StreamingContext(left=2, chunk=2, right=1)
        with streaming_mode(model.encoder, ctx), model.use_speaker([v0, None, v2]):
            ref_stream, _ = model.encoder(audio_signal=feats, length=flens)

    stack.install(model.encoder)
    fast = model.encoder._fast_stack
    with torch.inference_mode():
        with model.use_speaker(v0):
            got_v0, _ = model.encoder(audio_signal=feats, length=flens)
            assert fast.mode == "stack"
        with model.use_speaker([v0, None, v2]):
            got_mixed, _ = model.encoder(audio_signal=feats, length=flens)
            assert fast.mode == "stack"
        with streaming_mode(model.encoder, ctx), model.use_speaker([v0, None, v2]):
            got_stream, _ = model.encoder(audio_signal=feats, length=flens)
            assert fast.mode == "stack"
    _assert_close_on_frames(got_v0, out_len, ref_v0)
    _assert_close_on_frames(got_mixed, out_len, ref_mixed)
    torch.testing.assert_close(
        got_mixed[1, :, : int(out_len[1])], ref_plain[1, :, : int(out_len[1])], rtol=1e-4, atol=1e-4
    )
    _assert_close_on_frames(got_stream, out_len, ref_stream)

    # Foreign pre-hook added during or right after use_speaker is still detected and executed
    seen = []
    h = model.encoder.layers[0].register_forward_pre_hook(
        lambda m, a, k: seen.append(k["x"].shape[0]) or (a, k), with_kwargs=True
    )
    try:
        with torch.inference_mode(), model.use_speaker(v0):
            model.encoder(audio_signal=feats, length=flens)
            assert fast.mode == "layers"
        with torch.inference_mode():
            model.encoder(audio_signal=feats, length=flens)
            assert fast.mode == "layers"
    finally:
        h.remove()
    assert seen == [3, 3]
    with torch.inference_mode():
        model.encoder(audio_signal=feats, length=flens)
        assert fast.mode == "stack"


def test_a_call_takes_a_vocabulary_mode_and_voiceprint_as_transcribe_does(
    monkeypatch, restore_nemo, model
):
    fast = fast_on_cpu(model)  # no pinned buffers, no CUDA event
    encoded = []
    encode = fast.encode
    monkeypatch.setattr(
        fast, "encode", lambda audios: encoded.append(len(audios)) or encode(audios)
    )
    # 2.0, 1.5 and 1.1 s; then 1.0, 0.75, 0.56 and 0 s, padded to 1 s as transcribe pads them
    long, short = [np.concatenate([a, a]) for a in clips()], [*clips(), np.zeros(0, np.float32)]
    words = TINY_VOCABULARY  # boosted in every clip; the guard undoes some of it
    voiceprint = model.embed_speaker(long[0])
    calls = [
        {},
        {"vocabulary": words},
        {"vocabulary": words, "guard": False},
        {"vocabulary": words, "mode": "intended", "speaker": voiceprint},
    ]
    got = {}
    for name, audios in (("long", long), ("short", short)):
        encoded.clear()
        got[name] = [fast(audios, **kwargs) for kwargs in calls]
        assert encoded == [len(audios)] * len(calls)  # one encoder pass per call, words or not
        want = [haas_asr.transcribe(model, audios, batch_size=3, **kwargs) for kwargs in calls]
        assert got[name] == want, name
    plain, boosted, unguarded, _ = got["long"]
    assert plain != boosted != unguarded  # the words and the guard changed something
    assert model.mode == "verbatim" and model._speaker_rows == 0
    # the first call with words switched the decoding: the new object was adopted
    assert fast._adopted() is model.decoding and isinstance(model.decoding.durations, list)
    # each call's words are registered for its boosted decode only, also when it fails
    # (NeMo's multi-model keeps its count of models: a removed one is made inactive)
    multi = decoding_computer(model.decoding).biasing_multi_model
    assert not multi.model2active.any()
    decode = fast.decode

    def failing(E, L, done=None, partial_hypotheses=None):
        if partial_hypotheses is None:
            return decode(E, L, done)
        assert multi.model2active.any()
        raise RuntimeError("the boosted decode failed")

    monkeypatch.setattr(fast, "decode", failing)
    with pytest.raises(RuntimeError, match="boosted decode failed"):
        fast(long, vocabulary=words)
    assert not multi.model2active.any()


def test_pipeline_yields_in_order_and_runs_decode_in_one_worker():
    threads = set()

    def decode(x):
        threads.add(threading.get_ident())
        return x * 10

    got = list(run_pipelined(range(7), lambda c: (c,), decode, depth=2))
    assert got == [c * 10 for c in range(7)]
    assert len(threads) == 1 and threading.get_ident() not in threads
    assert list(run_pipelined([], lambda c: (c,), decode)) == []


def test_pipeline_raises_errors_from_either_thread():
    def bad_decode(x):
        if x == 3:
            raise KeyError("decode 3")
        return x

    with pytest.raises(KeyError, match="decode 3"):
        list(run_pipelined(range(10), lambda c: (c,), bad_decode, depth=1))

    def bad_encode(c):
        if c == 2:
            raise OSError("encode 2")
        return (c,)

    with pytest.raises(OSError, match="encode 2"):
        list(run_pipelined(range(10), bad_encode, lambda x: x))


def test_pipeline_stops_its_worker_when_closed_early():
    before = {t for t in threading.enumerate() if t.name == engine.DECODE_THREAD}
    gen = run_pipelined(range(100), lambda c: (c,), lambda x: x, depth=2)
    assert next(gen) == 0
    gen.close()
    left = {t for t in threading.enumerate() if t.name == engine.DECODE_THREAD} - before
    assert not any(t.is_alive() for t in left)


def _featurizer(device):
    from nemo.collections.asr.parts.preprocessing.features import FilterbankFeatures

    return FilterbankFeatures(
        sample_rate=16000, n_window_size=400, n_window_stride=160, nfilt=80, dither=0.0
    ).to(device)


@pytest.mark.parametrize("device", ["cpu"] + (["cuda"] if CUDA else []))
def test_bucketed_stft_is_bit_exact(device):
    f = _featurizer(device)
    bs = stft.BucketStft(f, quantum=64)
    for B, L in ((1, 1000), (3, 4321), (5, 16000)):
        x = torch.randn(B, L, device=device)
        ref = f.stft(x)
        got = bs(x)
        assert got.shape == ref.shape and got.stride() == ref.stride()
        assert torch.equal(got, ref)
    assert stft.install(f, 64, 200) == 4 and isinstance(f.stft, stft.BucketStft)


def test_bucketed_stft_falls_back_with_gradients():
    f = _featurizer("cpu")
    bs = stft.BucketStft(f, quantum=64)
    x = torch.randn(2, 1000, requires_grad=True)
    got = bs(x)
    assert got.requires_grad  # NeMo's own stft, which keeps the graph
    assert torch.equal(got.detach(), type(f).stft(f, x).detach())


def _subsampling(feats, channels):
    from nemo.collections.asr.parts.submodules.subsampling import ConvSubsampling

    return ConvSubsampling(
        subsampling="dw_striding", subsampling_factor=8, feat_in=feats, feat_out=512,
        conv_channels=channels, activation=torch.nn.ReLU(),
    )  # fmt: skip


@needs_triton_gpu
def test_fused_subsampling_refuses_shapes_the_kernels_do_not_tile():
    assert "power" in subsampling.check(_subsampling(80, 256))
    assert "channels" in subsampling.check(_subsampling(128, 192))


@needs_triton_gpu
@pytest.mark.parametrize("channels", [256, 512])
def test_fused_subsampling_matches_nemo_in_bf16(channels):
    feats = 128  # Haas's mel bins
    torch.manual_seed(0)
    pre = _subsampling(feats, channels)
    pre = pre.cuda().to(torch.bfloat16).eval()
    assert subsampling.check(pre) is None
    lengths = torch.tensor([1500, 1499, 733, 17, 3], device="cuda")
    x = torch.randn(5, 1500, feats, device="cuda", dtype=torch.bfloat16)
    with torch.inference_mode():
        ref, ref_len = pre(x=x, lengths=lengths)
        fused = subsampling.install(pre, out_bucket=1024)
        assert fused.warm(4096) == 4
        got, got_len = pre(x=x, lengths=lengths)
    assert torch.equal(got_len, ref_len)
    torch.testing.assert_close(got, ref, rtol=2e-2, atol=2e-2)
    with torch.no_grad():
        assert fused.applies(x) and not fused.applies(x.float())  # fp32 input: NeMo's forward
    assert not fused.applies(x)  # gradients on: NeMo's forward
    with torch.no_grad():  # weights written in place after install (a checkpoint load)
        pre.conv[0].weight.mul_(1.25)
        pre.out.bias.add_(0.5)
    with torch.inference_mode():
        got, _ = pre(x=x, lengths=lengths)
        ref, _ = type(pre).forward(pre, x, lengths)  # NeMo's own forward
    torch.testing.assert_close(got, ref, rtol=2e-2, atol=2e-2)


def test_staging_fill_parallel_matches_serial():
    rng = np.random.default_rng(42)
    width = 32768
    audios = [
        rng.standard_normal(int(rng.integers(4000, width))).astype(np.float32) for _ in range(12)
    ]
    starts = [int(rng.integers(0, width - len(a) + 1)) for a in audios]
    out_par = torch.empty(len(audios) * width, dtype=torch.float32)
    staging.fill(out_par, audios, starts, width)
    out_ser = torch.zeros(len(audios), width, dtype=torch.float32)
    for k, (a, s) in enumerate(zip(audios, starts, strict=True)):
        out_ser[k, s : s + len(a)] = torch.from_numpy(a)
    assert _same_bits(out_par.view(len(audios), width), out_ser)


def test_fast_decode_hypothesis_matches_nemo_and_falls_back(tokenizer_dir):
    from nemo.collections.asr.parts.utils.rnnt_utils import Hypothesis
    from nemo.collections.common.tokenizers.sentencepiece_tokenizer import SentencePieceTokenizer

    from haas_asr.fast._nemo_patches import fast_decode_hypothesis

    tok = SentencePieceTokenizer(str(tokenizer_dir / "tokenizer.model"))

    class _FakeDec:
        def __init__(self):
            self.tokenizer = tok
            self.blank_id = tok.vocab_size
            self._is_tdt = True
            self.big_blank_durations = []
            self.compute_hypothesis_token_set = False
            self.supported_punctuation = None

        def decode_tokens_to_str_with_strip_punctuation(self, tokens):
            return self.tokenizer.tokens_to_text(self.tokenizer.ids_to_tokens(tokens))

        def decode_hypothesis(self, hypotheses_list):
            for h in hypotheses_list:
                pred = [p for p in h.y_sequence.tolist() if p < self.blank_id]
                h.text = self.decode_tokens_to_str_with_strip_punctuation(pred)
            return hypotheses_list

    dec_ref, dec_fast = _FakeDec(), _FakeDec()
    fast_decode_hypothesis(dec_fast)
    seqs = [
        torch.tensor([1, 2, 3, tok.vocab_size, 4]),
        torch.tensor([0, 2, 5]),  # includes <unk>=0
        torch.tensor([], dtype=torch.long),
    ]
    ref_hyps = dec_ref.decode_hypothesis([Hypothesis(score=0.0, y_sequence=s) for s in seqs])
    fast_hyps = dec_fast.decode_hypothesis([Hypothesis(score=0.0, y_sequence=s) for s in seqs])
    assert [h.text for h in fast_hyps] == [h.text for h in ref_hyps]


@needs_triton_gpu
def test_fused_conv9_triton_matches_nemo_in_bf16():
    from nemo.collections.asr.parts.submodules.conformer_modules import ConformerConvolution

    torch.manual_seed(0)
    B, T, D = 4, 65, 512
    mod = ConformerConvolution(d_model=D, kernel_size=9, norm_type="batch_norm").cuda().eval()
    with torch.no_grad():
        mod.batch_norm.running_mean.uniform_(-0.2, 0.2)
        mod.batch_norm.running_var.uniform_(0.5, 1.5)
    mod = mod.to(torch.bfloat16)
    conv.fold(mod)
    lens = torch.tensor([65, 40, 13, 1], dtype=torch.int32, device="cuda")
    pad_mask = torch.arange(T, device="cuda")[None, :] >= lens[:, None]
    x = torch.randn(B, T, D, device="cuda", dtype=torch.bfloat16)
    with torch.inference_mode():
        ref = mod(x, pad_mask=pad_mask)
        got = conv.forward(mod, x, pad_mask, valid_lens=lens)
    valid = ~pad_mask
    torch.testing.assert_close(got[valid], ref[valid], rtol=2e-2, atol=2e-2)


@needs_triton_gpu
def test_relpos_flash_attn_triton_matches_nemo_in_bf16():
    from nemo.collections.asr.parts.submodules.multi_head_attention import (
        RelPositionMultiHeadAttention,
    )

    torch.manual_seed(0)
    B, T, D, H = 4, 70, 512, 8  # d_k = 64
    attn = (
        RelPositionMultiHeadAttention(
            n_head=H, n_feat=D, dropout_rate=0.0, pos_bias_u=None, pos_bias_v=None
        )
        .cuda()
        .eval()
    )
    with torch.no_grad():
        attn.pos_bias_u.normal_(0, 0.1)
        attn.pos_bias_v.normal_(0, 0.1)
    attn = attn.to(torch.bfloat16)
    attention.derive(attn)
    lens = torch.tensor([70, 45, 12, 1], dtype=torch.int32, device="cuda")
    pad = torch.arange(T, device="cuda")[None, :] >= lens[:, None]
    att_mask = pad[:, None, :] | pad[:, :, None]
    x = torch.randn(B, T, D, device="cuda", dtype=torch.bfloat16)
    pos_emb = torch.randn(1, 2 * T - 1, D, device="cuda", dtype=torch.bfloat16)
    with torch.inference_mode():
        ref = attn(x, x, x, att_mask, pos_emb)
        got = attention.forward(attn, x, att_mask, pos_emb, valid_lens=lens)
    valid = ~pad
    torch.testing.assert_close(got[valid], ref[valid], rtol=2e-2, atol=2e-2)


@needs_triton_gpu
def test_fused_preprocessor_matches_nemo():
    torch.manual_seed(0)
    f = _featurizer("cuda")
    f.dither = 0.0
    f.pad_to = 0
    assert preprocessor.check(f) is None
    x = torch.randn(4, 32000, device="cuda", dtype=torch.float32)
    lens = torch.tensor([32000, 17321, 1600, 0], device="cuda", dtype=torch.long)
    with torch.inference_mode():
        ref, ref_len = f(x, lens)
        n_plans = preprocessor.install(f, quantum=128, max_rows=1024)
        assert n_plans > 0
        got, got_len = f(x, lens)
    assert torch.equal(got_len, ref_len)
    torch.testing.assert_close(got, ref, rtol=1e-3, atol=1e-3)
    # Falls back on linear_spec=True and requires_grad=True
    x_g = x.clone().requires_grad_(True)
    got_g, _ = f(x_g, lens)
    assert got_g.requires_grad


@needs_triton_gpu
def test_fused_kda_prednet_matches_original_and_allows_outer_hooks():
    from haas_asr.prednet import KDAConfig, KDAPredictionNetwork

    torch.manual_seed(0)
    cfg = KDAConfig(num_heads=5, head_dim=64, expand_v=1.0, conv_size=4, final_norm=True)
    rnn = (
        KDAPredictionNetwork(hidden_size=320, num_layers=2, config=cfg)
        .cuda()
        .to(torch.bfloat16)
        .eval()
    )
    # A forward pre-hook on dec_rnn itself (as haas_asr.modes uses) must be allowed.
    hook_calls = []
    rnn.register_forward_pre_hook(lambda m, args: hook_calls.append(1))
    assert kda.check(rnn) is None

    B = 4
    ys = [torch.randn(1, B, 320, device="cuda", dtype=torch.bfloat16) for _ in range(4)]
    with torch.inference_mode():
        st_ref = rnn.empty_state(B, device="cuda", dtype=torch.bfloat16)
        ref_outs = []
        for y in ys:
            o, st_ref = rnn(y, st_ref)
            ref_outs.append(o)

        fused = kda.FusedKDAPredNet(rnn)
        rnn.forward = fused
        rnn.empty_state = fused.empty_state
        st_got = rnn.empty_state(B, device="cuda", dtype=torch.bfloat16)
        assert st_got[1].shape[-1] == rnn.layout.conv_total
        got_outs = []
        for y in ys:
            o, st_got = rnn(y, st_got)
            got_outs.append(o)
    assert len(hook_calls) == 8  # ran on all 4 ref + 4 fused calls
    for g, r in zip(got_outs, ref_outs, strict=True):
        torch.testing.assert_close(g, r, rtol=5e-2, atol=5e-2)
    # A conv state of NeMo's full width (layout.width) must also work cleanly
    with torch.inference_mode():
        st_wide = (
            st_got[0],
            torch.zeros(2, B, rnn.layout.width, device="cuda", dtype=torch.bfloat16),
        )
        o_w, st_w2 = rnn(ys[0], st_wide)
        assert st_w2[1].shape == st_wide[1].shape

    # P1: weight update keeps packed tensor addresses in place (safe for captured CUDA graphs)
    orig_ptrs = [p[0].data_ptr() for p in fused.packed]
    with torch.no_grad():
        rnn.layers[0].q_proj.weight.mul_(1.5)
    fused.sync()
    assert [p[0].data_ptr() for p in fused.packed] == orig_ptrs
    with torch.inference_mode():
        st0 = rnn.empty_state(B, device="cuda", dtype=torch.bfloat16)
        got_after, _ = rnn(ys[0], st0)
        st0_w = type(rnn).empty_state(rnn, B, device="cuda", dtype=torch.bfloat16)
        ref_after, _ = type(rnn).forward(rnn, ys[0], st0_w)
    torch.testing.assert_close(got_after, ref_after, rtol=5e-2, atol=5e-2)

    # P2: casting to float32 resets captured decoder graphs and falls back cleanly
    resets = []
    fake_comp = types.SimpleNamespace(reset_cuda_graphs_state=lambda: resets.append(1))
    fake_dec = types.SimpleNamespace(decoding=types.SimpleNamespace(decoding_computer=fake_comp))

    class _FakeModel:
        def __init__(self, decoding):
            self.decoding = decoding

    fake_model = _FakeModel(fake_dec)
    fused._model = weakref.ref(fake_model)
    rnn.float()
    with torch.inference_mode():
        st_f32 = rnn.empty_state(B, device="cuda", dtype=torch.float32)
        assert resets == [1]
        assert st_f32[1].shape[-1] == rnn.layout.width
        o_f32, st_f32_out = rnn(ys[0].float(), st_f32)
        assert o_f32.dtype == torch.float32 and st_f32_out[1].shape == st_f32[1].shape
        # Even a slim state passed to fallback preserves its incoming width without crashing.
        st_slim_f32 = (st_f32[0], st_f32[1][..., : rnn.layout.conv_total].contiguous())
        _, st_slim_out = rnn(ys[0].float(), st_slim_f32)
        assert st_slim_out[1].shape == st_slim_f32[1].shape


def test_staged_pipeline_orders_calls_handles_empty_early_close_and_errors(
    tokenizer_dir, monkeypatch, restore_nemo
):
    from conftest import tiny_v10_model

    model = tiny_v10_model(tokenizer_dir)
    fast = engine.FastTranscriber(model)
    fast.pad_min, fast.budget = 2000, 12000
    clips = _staging_clips()[:-1]  # no NaN
    # Clone copies since CPU .to("cpu") is a view into the reused ring slot, and skip CUDA
    # events on CPU just as _ring_encode does.
    monkeypatch.setattr(staging.Slot, "copied", lambda slot, dev: None)
    real_to_dev = staging.to_device
    monkeypatch.setattr(
        engine,
        "to_device",
        lambda slot, dev, *ts, **kw: real_to_dev(slot, dev, *(t.clone() for t in ts), **kw),
    )

    calls = [clips[:4], [], clips[4:]]
    want = [fast(c) for c in calls]
    got = list(fast._run_staged_pipeline(calls, torch.device("cpu"), fast.decode, 2, None))
    assert got == want

    # Early close stops the staging worker cleanly without hanging.
    gen = fast._run_staged_pipeline(
        (clips[:2] for _ in range(100)), torch.device("cpu"), fast.decode, 2, None
    )
    assert next(gen) == fast(clips[:2])
    gen.close()

    # Errors from `calls` propagate to the caller.
    def boom():
        yield clips[:2]
        raise RuntimeError("bad audio source")

    with pytest.raises(RuntimeError, match="bad audio source"):
        list(fast._run_staged_pipeline(boom(), torch.device("cpu"), fast.decode, 2, None))


@pytest.mark.skipif(not CUDA, reason="copy stream needs a CUDA GPU")
def test_to_device_copy_stream_transfers_and_records_event():
    ring = staging.PinnedBufferRing(slots=2, pin=True)
    dev = torch.device("cuda")
    cstream = torch.cuda.Stream(device=dev)
    slot = ring.take(16, 4)
    slot.floats[:16].copy_(torch.arange(16, dtype=torch.float32))
    (gpu_t,) = staging.to_device(slot, dev, slot.floats[:16], copy_stream=cstream)
    assert slot.event is not None
    assert torch.equal(gpu_t.cpu(), torch.arange(16, dtype=torch.float32))


def test_accelerate_rejects_unknown_precision(monkeypatch, restore_nemo):
    with pytest.raises(ValueError, match="precision"):
        accelerate(object(), precision="int4")
    with pytest.raises(ValueError, match="encoder_backend"):
        accelerate(object(), encoder_backend="trt")


def test_aoti_check_on_cpu_returns_reason():
    enc = ConformerEncoder(**TINY_ENCODER).eval()
    assert aoti.check(enc) is not None


def test_fp8_quantize_weight_and_cpu_checks():
    torch.manual_seed(0)
    w = torch.randn(48, 32, dtype=torch.bfloat16) * 2.5
    w_fp8_t, col_sc = fp8.quantize_weight(w)
    assert w_fp8_t.dtype == torch.float8_e4m3fn and w_fp8_t.shape == (32, 48)
    assert col_sc.dtype == torch.float32 and col_sc.shape == (1, 48)
    recon = (w_fp8_t.float() * col_sc).t()
    torch.testing.assert_close(recon, w.float(), rtol=0.1, atol=0.15)
    # Zero row clamps scale to 1e-12 without NaN/Inf
    wz = torch.zeros(16, 16, dtype=torch.bfloat16)
    wz_t, wz_sc = fp8.quantize_weight(wz)
    assert torch.isfinite(wz_t.float()).all() and (wz_sc == 1e-12).all()

    enc = ConformerEncoder(**TINY_ENCODER).eval()
    why = fp8.check(enc)
    assert why is not None  # CPU or missing Triton
    assert mxfp8.check(enc) is not None


def test_mxfp8_quantize_weight_on_cpu():
    if not hasattr(torch, "float8_e8m0fnu"):
        pytest.skip("PyTorch lacks float8_e8m0fnu")
    torch.manual_seed(0)
    N, K = 140, 160  # crosses 128-row and 4-col-block SWIZZLE_32_4_4 tile boundaries
    w = torch.randn(N, K, dtype=torch.bfloat16) * 2.0
    w_t, sc = mxfp8.quantize_weight(w)
    assert w_t.dtype == torch.float8_e4m3fn and w_t.shape == (K, N)
    assert sc.dtype == torch.float8_e8m0fnu
    # Verify exact SWIZZLE_32_4_4 tile layout and E8M0 dequantization on CPU
    sc_u8 = sc.view(torch.uint8)
    n_ct = -(-(K // 32) // 4)
    q = w_t.t().float().reshape(N, K // 32, 32)
    recon = torch.empty_like(q)
    for r in range(N):
        rt, r_in = divmod(r, 128)
        r_grp, r_sub = divmod(r_in, 32)
        for kb in range(K // 32):
            ct, c_in = divmod(kb, 4)
            off = (rt * n_ct + ct) * 512 + r_sub * 16 + r_grp * 4 + c_in
            exp_i32 = int(sc_u8[off].item())
            scale_f32 = torch.tensor(exp_i32 << 23, dtype=torch.int32).view(torch.float32).item()
            recon[r, kb] = q[r, kb] * scale_f32
    torch.testing.assert_close(recon.reshape(N, K), w.float(), rtol=0.15, atol=0.25)
    with pytest.raises(ValueError, match="divisible by 32"):
        mxfp8.quantize_weight(torch.randn(16, 48, dtype=torch.bfloat16))


def test_tdt_check_on_cpu_returns_reason(model):
    why = tdt.check(model)
    assert why is not None


@needs_triton_gpu
@pytest.mark.parametrize("D", [176, 512])
def test_fp8_triton_kernels_match_reference(D):
    if torch.cuda.get_device_capability() < (8, 9):
        pytest.skip("FP8 Tensor Cores require SM89+")
    torch.manual_seed(0)
    B, T = 3, 25
    M = B * T
    x = torch.randn(B, T, D, device="cuda", dtype=torch.bfloat16)
    res = torch.randn(B, T, D, device="cuda", dtype=torch.bfloat16)
    ln1 = torch.nn.LayerNorm(D, eps=1e-5).cuda().to(torch.bfloat16).eval()
    ln2 = torch.nn.LayerNorm(D, eps=1e-4).cuda().to(torch.bfloat16).eval()
    with torch.no_grad():
        ln1.weight.uniform_(0.5, 1.5)
        ln1.bias.uniform_(-0.2, 0.2)
        ln2.weight.uniform_(0.5, 1.5)
        ln2.bias.uniform_(-0.2, 0.2)

    with torch.inference_mode():
        y_f8, sc = fp8._ln_fp8(x, ln1.weight, ln1.bias, 1e-5)
        ref_ln = ln1(x).reshape(M, D).float()
        torch.testing.assert_close(y_f8.float() * sc, ref_ln, rtol=0.1, atol=0.15)

        r_out, a_f8, a_sc = fp8._add_ln_fp8(x, res, ln1.weight, ln1.bias, 0.5, 1e-5)
        ref_r = (x.float() + res.float() * 0.5).to(torch.bfloat16)
        torch.testing.assert_close(r_out, ref_r, rtol=1e-2, atol=1e-2)
        torch.testing.assert_close(
            a_f8.float() * a_sc, ln1(ref_r).reshape(M, D).float(), rtol=0.1, atol=0.15
        )

        xn, d_f8, d_sc = fp8._add_dbl_ln_fp8(
            x, res, ln1.weight, ln1.bias, ln2.weight, ln2.bias, 0.5, 1e-5, 1e-4
        )
        ref_xn = ln1(ref_r)
        torch.testing.assert_close(xn, ref_xn, rtol=2e-2, atol=2e-2)
        torch.testing.assert_close(
            d_f8.float() * d_sc, ln2(ref_xn).reshape(M, D).float(), rtol=0.1, atol=0.15
        )

        s_f8, s_sc = fp8._silu_fp8(x)
        ref_s = torch.nn.functional.silu(x.float()).reshape(M, D)
        torch.testing.assert_close(s_f8.float() * s_sc, ref_s, rtol=0.1, atol=0.15)

        q_f8, q_sc = fp8._quant_fp8(x)
        torch.testing.assert_close(
            q_f8.float() * q_sc, x.float().reshape(M, D), rtol=0.1, atol=0.15
        )


@needs_triton_gpu
def test_fp8_encoder_stack_matches_bf16_and_refreshes():
    if torch.cuda.get_device_capability() < (8, 9):
        pytest.skip("FP8 Tensor Cores require SM89+")
    torch.manual_seed(0)
    cfg = dict(
        feat_in=64,
        n_layers=2,
        d_model=256,
        n_heads=4,
        ff_expansion_factor=4,
        conv_kernel_size=9,
        subsampling="dw_striding",
        subsampling_factor=8,
        subsampling_conv_channels=128,
        self_attention_model="rel_pos",
        dropout=0.0,
        dropout_pre_encoder=0.0,
        dropout_emb=0.0,
        dropout_att=0.0,
    )
    enc = ConformerEncoder(**cfg).cuda().to(torch.bfloat16).eval()
    assert fp8.check(enc) is None
    B, T = 3, 40
    x = torch.randn(B, T, 256, device="cuda", dtype=torch.bfloat16)
    pos_emb = torch.randn(1, 2 * T - 1, 256, device="cuda", dtype=torch.bfloat16)
    lens = torch.tensor([40, 27, 9], dtype=torch.int32, device="cuda")
    pad = torch.arange(T, device="cuda")[None, :] >= lens[:, None]
    att = pad[:, None, :] | pad[:, :, None]

    with torch.inference_mode():
        ref = x
        for layer in enc.layers:
            ref = layer(x=ref, att_mask=att, pos_emb=pos_emb, pad_mask=pad)

        n = stack.install(enc, precision="fp8")
        assert n == 2 and enc._fast_stack.fp8_ready
        enc._fast_stack.in_encoder = 1
        try:
            got = enc.layers[0](x=x, att_mask=att, pos_emb=pos_emb, pad_mask=pad)
        finally:
            enc._fast_stack.in_encoder = 0
    valid = ~pad
    # FP8 across 2 layers is close to bf16
    cos = torch.nn.functional.cosine_similarity(got[valid].float(), ref[valid].float(), dim=-1)
    assert cos.min().item() > 0.99

    # Weight mutation after install (even while a transient hook is attached) is noticed
    h = enc.layers[0].norm_conv.register_forward_hook(lambda m, a, o: o)
    with torch.no_grad():
        enc.layers[0].feed_forward1.linear1.weight.mul_(0.5)
    with torch.inference_mode():
        enc._fast_stack.in_encoder = 1
        try:
            _ = enc.layers[0](x=x, att_mask=att, pos_emb=pos_emb, pad_mask=pad)
        finally:
            enc._fast_stack.in_encoder = 0
    h.remove()
    with torch.inference_mode():
        ref2 = x
        for layer in enc.layers:
            ref2 = type(layer).forward(layer, ref2, att, pos_emb, pad)
        enc._fast_stack.in_encoder = 1
        try:
            got2 = enc.layers[0](x=x, att_mask=att, pos_emb=pos_emb, pad_mask=pad)
        finally:
            enc._fast_stack.in_encoder = 0
    cos2 = torch.nn.functional.cosine_similarity(got2[valid].float(), ref2[valid].float(), dim=-1)
    assert cos2.min().item() > 0.99


@needs_triton_gpu
def test_mxfp8_encoder_stack_matches_bf16_and_refreshes():
    if torch.cuda.get_device_capability() < (10, 0):
        pytest.skip("MXFP8 requires Blackwell SM100+")
    torch.manual_seed(0)
    cfg = dict(
        feat_in=64,
        n_layers=2,
        d_model=256,
        n_heads=4,
        ff_expansion_factor=4,
        conv_kernel_size=9,
        subsampling="dw_striding",
        subsampling_factor=8,
        subsampling_conv_channels=128,
        self_attention_model="rel_pos",
        dropout=0.0,
        dropout_pre_encoder=0.0,
        dropout_emb=0.0,
        dropout_att=0.0,
    )
    enc = ConformerEncoder(**cfg).cuda().to(torch.bfloat16).eval()
    why = mxfp8.check(enc)
    if why is not None:
        pytest.skip(f"MXFP8 unavailable: {why}")
    B, T = 3, 40
    x = torch.randn(B, T, 256, device="cuda", dtype=torch.bfloat16)
    pos_emb = torch.randn(1, 2 * T - 1, 256, device="cuda", dtype=torch.bfloat16)
    lens = torch.tensor([40, 27, 9], dtype=torch.int32, device="cuda")
    pad = torch.arange(T, device="cuda")[None, :] >= lens[:, None]
    att = pad[:, None, :] | pad[:, :, None]

    with torch.inference_mode():
        ref = x
        for layer in enc.layers:
            ref = layer(x=ref, att_mask=att, pos_emb=pos_emb, pad_mask=pad)

        n = stack.install(enc, precision="mxfp8")
        assert n == 2 and enc._fast_stack.mxfp8_ready
        enc._fast_stack.in_encoder = 1
        try:
            got = enc.layers[0](x=x, att_mask=att, pos_emb=pos_emb, pad_mask=pad)
        finally:
            enc._fast_stack.in_encoder = 0
    valid = ~pad
    cos = torch.nn.functional.cosine_similarity(got[valid].float(), ref[valid].float(), dim=-1)
    assert cos.min().item() > 0.99

    # Weight mutation refreshes MXFP8 weights automatically
    with torch.no_grad():
        enc.layers[0].feed_forward1.linear1.weight.mul_(0.5)
    with torch.inference_mode():
        ref2 = x
        for layer in enc.layers:
            ref2 = type(layer).forward(layer, ref2, att, pos_emb, pad)
        enc._fast_stack.in_encoder = 1
        try:
            got2 = enc.layers[0](x=x, att_mask=att, pos_emb=pos_emb, pad_mask=pad)
        finally:
            enc._fast_stack.in_encoder = 0
    cos2 = torch.nn.functional.cosine_similarity(got2[valid].float(), ref2[valid].float(), dim=-1)
    assert cos2.min().item() > 0.99


@needs_triton_gpu
def test_fast_tdt_decoder_matches_nemo_modes_weights_and_fallbacks(tokenizer_dir):
    from conftest import unified_config

    from haas_asr.unified import UnifiedTransducerModel

    cfg = unified_config(tokenizer_dir, speaker=False, unified=True)
    cfg.decoder = {
        "_target_": "haas_asr.prednet.KDATransducerDecoder",
        "normalization_mode": None,
        "random_state_sampling": False,
        "blank_as_pad": True,
        "prednet": {
            "pred_hidden": 64,
            "pred_rnn_layers": 2,
            "dropout": 0.0,
            "kda_num_heads": 2,
            "kda_head_dim": 32,
            "kda_expand_v": 1.0,
            "kda_conv_size": 4,
            "kda_final_norm": True,
        },
    }
    cfg.joint.jointnet.pred_hidden = 64
    cfg.model_defaults.pred_hidden = 64
    m = UnifiedTransducerModel(cfg=cfg).cuda().to(torch.bfloat16).eval()
    kda.install(m)
    assert tdt.check(m) is None
    dec_fast = tdt.FastTDTDecoder(m, max_batch=4, max_time=16, max_out=64, chunk_steps=4)

    torch.manual_seed(0)
    D = m.encoder._feat_out
    E = torch.randn(5, D, 20, device="cuda", dtype=torch.bfloat16)  # B > max_batch and T > max_time
    L = torch.tensor([20, 15, 11, 6, 3], device="cuda", dtype=torch.long)

    with torch.inference_mode():
        for mode in m.modes:
            m.set_mode(mode)
            ref = engine.hypothesis_texts(
                m.decoding.rnnt_decoder_predictions_tensor(
                    encoder_output=E, encoded_lengths=L, return_hypotheses=False
                )
            )
            got = dec_fast.try_decode(E, L)
            assert got is not None and got == ref, mode

        # partial_hypotheses (phrase boosting) returns None so caller falls back to NeMo
        assert dec_fast.try_decode(E, L, partial_hypotheses=[object()]) is None

        # Zero-frame and zero-length inputs return empty strings without crashing
        assert dec_fast.try_decode(
            E[:2, :, :0], torch.zeros(2, device="cuda", dtype=torch.long)
        ) == [
            "",
            "",
        ]
        assert dec_fast.try_decode(E[:2], torch.zeros(2, device="cuda", dtype=torch.long)) == [
            "",
            "",
        ]

        # T exceeding max_time_cap falls back cleanly instead of growing enc_buf unboundedly
        capped = tdt.FastTDTDecoder(m, max_batch=4, max_time=8, max_time_cap=8, max_out=64)
        assert capped.try_decode(E[:2], L[:2]) is None

        # Guaranteed overflow returns None instead of silently truncating
        saved_bias = m.joint.joint_net[-1].bias.detach().clone()
        try:
            with torch.no_grad():
                # Force non-blank token 1 with duration 1 at every frame -> >= 15 tokens > max_out=1
                m.joint.joint_net[-1].bias.fill_(-100.0)
                m.joint.joint_net[-1].bias[1] = 100.0
                m.joint.joint_net[-1].bias[m.decoder.blank_idx + 2] = 100.0
            tiny = tdt.FastTDTDecoder(m, max_batch=4, max_time=32, max_out=1, chunk_steps=2)
            assert tiny.try_decode(E[:2], L[:2]) is None
        finally:
            with torch.no_grad():
                m.joint.joint_net[-1].bias.copy_(saved_bias)

        # In-place weight update preserves captured graph tensor addresses
        jw_ptr = dec_fast.jw.data_ptr()
        with torch.no_grad():
            m.joint.joint_net[-1].bias.add_(0.1)
        ref_w = engine.hypothesis_texts(
            m.decoding.rnnt_decoder_predictions_tensor(
                encoder_output=E[:2], encoded_lengths=L[:2], return_hypotheses=False
            )
        )
        got_w = dec_fast.try_decode(E[:2], L[:2])
        assert dec_fast.jw.data_ptr() == jw_ptr
        assert got_w == ref_w

        # Parameter replacement via load_state_dict(assign=True) re-captures graph cleanly
        sd = {k: v.detach().clone() for k, v in m.state_dict().items()}
        sd["joint.pred.bias"] = sd["joint.pred.bias"] + 0.25
        sd["decoder.prediction.dec_rnn.norms.0.bias"] = (
            sd["decoder.prediction.dec_rnn.norms.0.bias"] + 0.25
        )
        old_ptrs = dec_fast._graph_ptrs
        m.load_state_dict(sd, assign=True)
        dec_fast.refresh()
        assert dec_fast._graph_ptrs != old_ptrs
        ref_r = engine.hypothesis_texts(
            m.decoding.rnnt_decoder_predictions_tensor(
                encoder_output=E[:2], encoded_lengths=L[:2], return_hypotheses=False
            )
        )
        got_r = dec_fast.try_decode(E[:2], L[:2])
        assert got_r == ref_r


@needs_triton_gpu
@pytest.mark.parametrize("prec", ["bf16", "fp8"])
def test_aoti_encoder_backend_builds_caches_and_falls_back_on_mutation(tmp_path, prec):
    if prec == "fp8" and torch.cuda.get_device_capability() < (8, 9):
        pytest.skip("FP8 Tensor Cores require SM89+")
    torch.manual_seed(0)
    cfg = dict(
        feat_in=64,
        n_layers=2,
        d_model=256,
        n_heads=4,
        ff_expansion_factor=4,
        conv_kernel_size=9,
        subsampling="dw_striding",
        subsampling_factor=8,
        subsampling_conv_channels=128,
        self_attention_model="rel_pos",
        dropout=0.0,
        dropout_pre_encoder=0.0,
        dropout_emb=0.0,
        dropout_att=0.0,
    )
    enc = ConformerEncoder(**cfg).cuda().to(torch.bfloat16).eval()
    why = aoti.check(enc, precision=prec)
    if why is not None:
        pytest.skip(f"AOTInductor unavailable on this host: {why}")

    runner = aoti.build_or_load(enc, precision=prec, cache_dir=tmp_path, max_batch=16, max_time=128)
    assert runner.pt2_path.is_file()
    # Second call hits disk cache immediately with the same .pt2 path.
    runner2 = aoti.build_or_load(
        enc, precision=prec, cache_dir=tmp_path, max_batch=16, max_time=128
    )
    assert runner2.pt2_path == runner.pt2_path

    B, T = 3, 32
    x = torch.randn(B, T, 256, device="cuda", dtype=torch.bfloat16)
    pos_emb = torch.randn(1, 2 * T - 1, 256, device="cuda", dtype=torch.bfloat16)
    lens = torch.tensor([32, 21, 7], dtype=torch.int32, device="cuda")
    pad = torch.arange(T, device="cuda")[None, :] >= lens[:, None]
    att = pad[:, None, :] | pad[:, :, None]

    with torch.inference_mode():
        ref = x
        for layer in enc.layers:
            ref = layer(x=ref, att_mask=att, pos_emb=pos_emb, pad_mask=pad)

        stack.install(enc, precision=prec, aoti_runner=runner)
        enc._fast_stack.in_encoder = 1
        try:
            got = enc.layers[0](x=x, att_mask=att, pos_emb=pos_emb, pad_mask=pad)
        finally:
            enc._fast_stack.in_encoder = 0
    valid = ~pad
    if prec == "bf16":
        torch.testing.assert_close(got[valid], ref[valid], rtol=3e-2, atol=3e-2)
    else:
        cos = torch.nn.functional.cosine_similarity(got[valid].float(), ref[valid].float(), dim=-1)
        assert cos.min().item() > 0.99

    # T=1 falls back transparently to the compiled stack (AOTI dynamic T >= 2)
    x1 = torch.randn(2, 1, 256, device="cuda", dtype=torch.bfloat16)
    pos1 = torch.randn(1, 1, 256, device="cuda", dtype=torch.bfloat16)
    with torch.inference_mode():
        enc._fast_stack.in_encoder = 1
        try:
            got1 = enc.layers[0](x=x1, att_mask=None, pos_emb=pos1, pad_mask=None)
        finally:
            enc._fast_stack.in_encoder = 0
    assert got1.shape == (2, 1, 256) and torch.isfinite(got1).all()

    # Weight mutation invalidates baked AOTI weights and transparently falls back to compiled path.
    with torch.no_grad():
        enc.layers[0].feed_forward1.linear1.weight.mul_(0.5)
    with torch.inference_mode():
        ref2 = x
        for layer in enc.layers:
            ref2 = type(layer).forward(layer, ref2, att, pos_emb, pad)
        enc._fast_stack.in_encoder = 1
        try:
            got2 = enc.layers[0](x=x, att_mask=att, pos_emb=pos_emb, pad_mask=pad)
        finally:
            enc._fast_stack.in_encoder = 0
    cos2 = torch.nn.functional.cosine_similarity(got2[valid].float(), ref2[valid].float(), dim=-1)
    assert cos2.min().item() > 0.99


@needs_triton_gpu
@pytest.mark.parametrize("prec", ["bf16", "fp8", "mxfp8"])
def test_forward_internal_mask_free_fast_path_and_length_clamp(prec):
    if prec == "fp8" and torch.cuda.get_device_capability() < (8, 9):
        pytest.skip("FP8 requires SM89+")
    if prec == "mxfp8" and torch.cuda.get_device_capability() < (10, 0):
        pytest.skip("MXFP8 requires SM100+")
    torch.manual_seed(0)
    cfg = dict(
        feat_in=64,
        n_layers=2,
        d_model=256,
        n_heads=4,
        ff_expansion_factor=4,
        conv_kernel_size=9,
        subsampling="dw_striding",
        subsampling_factor=8,
        subsampling_conv_channels=128,
        self_attention_model="rel_pos",
        dropout=0.0,
        dropout_pre_encoder=0.0,
        dropout_emb=0.0,
        dropout_att=0.0,
    )
    enc = ConformerEncoder(**cfg).cuda().to(torch.bfloat16).eval()
    if prec == "fp8" and fp8.check(enc) is not None:
        pytest.skip("FP8 unsupported")
    if prec == "mxfp8" and mxfp8.check(enc) is not None:
        pytest.skip("MXFP8 unsupported")
    x = torch.randn(3, 64, 240, device="cuda", dtype=torch.bfloat16)
    # Include a length exceeding T=240 to verify safe clamping without out-of-bounds reads
    lens = torch.tensor([240, 137, 300], dtype=torch.int64, device="cuda")
    with torch.inference_mode():
        ref, ref_l = type(enc).forward_internal(enc, x, lens)
        stack.install(enc, precision=prec)
        got, got_l = enc.forward_internal(x, lens)
    assert torch.equal(got_l, ref_l)
    valid = (
        torch.arange(got.shape[-1], device="cuda")[None, :]
        < ref_l.clamp(max=got.shape[-1])[:, None]
    )
    got_v = got.transpose(1, 2)[valid]
    ref_v = ref.transpose(1, 2)[valid]
    if prec == "bf16":
        torch.testing.assert_close(got_v, ref_v, rtol=3e-2, atol=3e-2)
    else:
        cos = torch.nn.functional.cosine_similarity(got_v.float(), ref_v.float(), dim=-1)
        assert cos.min().item() > 0.99


@needs_triton_gpu
def test_scatter_enc_kernel_matches_zeroed_indexing():
    import triton

    torch.manual_seed(0)
    N, D, t_max = 7, 130, 95
    # Non-contiguous transposed layout matching encoder output x.transpose(1, 2)
    enc1 = torch.randn(3, 95, D, device="cuda", dtype=torch.bfloat16).transpose(1, 2)
    enc2 = torch.randn(4, 41, D, device="cuda", dtype=torch.bfloat16).transpose(1, 2)
    idx1 = torch.tensor([5, 1, 3], device="cuda", dtype=torch.long)
    idx2 = torch.tensor([0, 6, 2, 4], device="cuda", dtype=torch.long)

    ref = enc1.new_zeros(N, D, t_max)
    ref[idx1, :, :95] = enc1
    ref[idx2, :, :41] = enc2

    got = enc1.new_empty(N, D, t_max)
    BD, BT = 64, 64
    for idx_d, enc in ((idx1, enc1), (idx2, enc2)):
        b_k, _, t_k = enc.shape
        engine._scatter_enc_kernel[(b_k, triton.cdiv(D, BD), triton.cdiv(t_max, BT))](
            enc,
            idx_d,
            got,
            enc.stride(0),
            enc.stride(1),
            enc.stride(2),
            t_k,
            t_max,
            D=D,
            BD=BD,
            BT=BT,
            num_warps=4,
        )
    assert torch.equal(got, ref)


@needs_triton_gpu
@pytest.mark.parametrize("prec", ["bf16", "fp8", "mxfp8"])
def test_fast_focus_mode_stays_on_fused_fast_path_gpu(tokenizer_dir, prec):
    from conftest import unified_config

    from haas_asr.unified import UnifiedTransducerModel

    if prec == "fp8" and torch.cuda.get_device_capability() < (8, 9):
        pytest.skip("FP8 requires SM89+")
    if prec == "mxfp8" and torch.cuda.get_device_capability() < (10, 0):
        pytest.skip("MXFP8 requires SM100+")
    torch.manual_seed(0)
    cfg = unified_config(tokenizer_dir, speaker=True, unified=True)
    cfg.encoder.feat_in = 64
    cfg.encoder.d_model = 256
    cfg.encoder.n_heads = 4
    cfg.encoder.conv_kernel_size = 9
    cfg.encoder.subsampling_conv_channels = 128
    cfg.preprocessor.features = 64
    cfg.joint.jointnet.encoder_hidden = 256
    cfg.model_defaults.enc_hidden = 256
    m = UnifiedTransducerModel(cfg=cfg).cuda().to(torch.bfloat16).eval()
    if prec == "fp8" and fp8.check(m.encoder) is not None:
        pytest.skip("FP8 unsupported")
    if prec == "mxfp8" and mxfp8.check(m.encoder) is not None:
        pytest.skip("MXFP8 unsupported")

    audios = clips()
    v0 = m.embed_speaker(audios[0])
    v2 = m.embed_speaker(audios[2])
    mixed = [v0, None, v2]

    x = torch.randn(3, 64, 240, device="cuda", dtype=torch.bfloat16)
    lens = torch.tensor([240, 180, 120], dtype=torch.int64, device="cuda")

    with torch.inference_mode():
        ref_plain, ref_l = type(m.encoder).forward_internal(m.encoder, x, lens)
        with m.use_speaker(v0):
            ref_v0, _ = type(m.encoder).forward_internal(m.encoder, x, lens)
        with m.use_speaker(mixed):
            ref_mixed, _ = type(m.encoder).forward_internal(m.encoder, x, lens)

    stack.install(m.encoder, precision=prec)
    fs = m.encoder._fast_stack
    fallback_calls = []
    orig_layer0_fwd = m.encoder.layers[0].forward

    def spy_layer0(*a, **k):
        fallback_calls.append(1)
        return orig_layer0_fwd(*a, **k)

    m.encoder.layers[0].forward = spy_layer0
    try:
        with torch.inference_mode():
            got_plain, got_l = m.encoder.forward_internal(x, lens)
            with m.use_speaker(v0):
                assert fs.decide(None, None) == "stack"
                if prec == "fp8":
                    assert fs.fp8_ready
                elif prec == "mxfp8":
                    assert fs.mxfp8_ready
                got_v0, _ = m.encoder.forward_internal(x, lens)
            with m.use_speaker(mixed):
                assert fs.decide(None, None) == "stack"
                got_mixed, _ = m.encoder.forward_internal(x, lens)
    finally:
        m.encoder.layers[0].forward = orig_layer0_fwd

    # Mask-free fast path ran directly: NeMo's layer loop was never entered
    assert fallback_calls == []
    assert torch.equal(got_l, ref_l)
    # Row 1 (None) is bit-exact identical to unconditioned fast path
    assert torch.equal(got_mixed[1], got_plain[1])
    valid = (
        torch.arange(got_mixed.shape[-1], device="cuda")[None, :]
        < ref_l.clamp(max=got_mixed.shape[-1])[:, None]
    )
    for got_t, ref_t in ((got_v0, ref_v0), (got_mixed, ref_mixed)):
        gv, rv = got_t.transpose(1, 2)[valid], ref_t.transpose(1, 2)[valid]
        if prec == "bf16":
            torch.testing.assert_close(gv, rv, rtol=3e-2, atol=3e-2)
        else:
            cos = torch.nn.functional.cosine_similarity(gv.float(), rv.float(), dim=-1)
            assert cos.min().item() > 0.99

    # End-to-end FastTranscriber with reordered sub-batches and mixed speakers on CUDA
    fast = engine.FastTranscriber(m, budget_s=4.5)
    batch_audios = [
        audios[0],
        np.concatenate([audios[1], audios[1], audios[1]]),
        np.concatenate([audios[2], audios[2]]),
        np.concatenate([audios[0], audios[0], audios[0]]),
    ]
    batch_speakers = [v0, None, v2, v0]
    got_texts = fast(batch_audios, speaker=batch_speakers)
    assert len(got_texts) == 4 and all(isinstance(t, str) for t in got_texts)
    assert fast(batch_audios, speaker=[None] * 4) == fast(batch_audios)


@needs_triton_gpu
def test_aoti_runs_in_focus_mode_gpu(tokenizer_dir, tmp_path):
    from conftest import unified_config

    from haas_asr.unified import UnifiedTransducerModel

    torch.manual_seed(0)
    cfg = unified_config(tokenizer_dir, speaker=True, unified=True)
    cfg.encoder.feat_in = 64
    cfg.encoder.d_model = 256
    cfg.encoder.n_heads = 4
    cfg.encoder.conv_kernel_size = 9
    cfg.encoder.subsampling_conv_channels = 128
    cfg.preprocessor.features = 64
    cfg.joint.jointnet.encoder_hidden = 256
    cfg.model_defaults.enc_hidden = 256
    m = UnifiedTransducerModel(cfg=cfg).cuda().to(torch.bfloat16).eval()
    why = aoti.check(m.encoder, precision="bf16")
    if why is not None:
        pytest.skip(f"AOTInductor unavailable on this host: {why}")

    runner = aoti.build_or_load(
        m.encoder, precision="bf16", cache_dir=tmp_path, max_batch=16, max_time=128
    )
    audios = clips()
    v0, v2 = m.embed_speaker(audios[0]), m.embed_speaker(audios[2])
    mixed = [v0, None, v2]
    x = torch.randn(3, 64, 240, device="cuda", dtype=torch.bfloat16)
    lens = torch.tensor([240, 180, 120], dtype=torch.int64, device="cuda")

    with torch.inference_mode():
        ref_plain, ref_l = type(m.encoder).forward_internal(m.encoder, x, lens)
        with m.use_speaker(mixed):
            ref_mixed, _ = type(m.encoder).forward_internal(m.encoder, x, lens)

    stack.install(m.encoder, precision="bf16", aoti_runner=runner)
    aoti_calls = []

    class _SpyRunner:
        def can_run(self, *a, **k):
            return runner.can_run(*a, **k)

        def __call__(self, *a, **k):
            aoti_calls.append(1)
            return runner(*a, **k)

    m.encoder._fast_stack.aoti_runner = _SpyRunner()
    try:
        with torch.inference_mode():
            got_plain, _ = m.encoder.forward_internal(x, lens)
            with m.use_speaker(mixed):
                got_mixed, got_l = m.encoder.forward_internal(x, lens)
    finally:
        m.encoder._fast_stack.aoti_runner = runner

    assert aoti_calls == [1, 1]  # AOTI ran for both plain and focus-mode calls
    assert torch.equal(got_l, ref_l)
    assert torch.equal(got_mixed[1], got_plain[1])
    valid = (
        torch.arange(got_mixed.shape[-1], device="cuda")[None, :]
        < ref_l.clamp(max=got_mixed.shape[-1])[:, None]
    )
    torch.testing.assert_close(
        got_mixed.transpose(1, 2)[valid], ref_mixed.transpose(1, 2)[valid], rtol=3e-2, atol=3e-2
    )


def test_fast_transcribe_longform_matches_and_auto_routes(monkeypatch, restore_nemo, model):
    import copy
    import weakref

    fast = fast_on_cpu(model)
    assert haas_asr.fast.transcriber_for(model) is None
    audio = np.concatenate(clips() * 2)  # ~4.6 s
    v = model.embed_speaker(clips(1)[0])

    # Single-batch and multi-batch (batch_size=1 exercises pipelined())
    for kwargs in (
        {"chunk_seconds": 1.5, "search_seconds": 0.2, "batch_size": 4},
        {"chunk_seconds": 1.5, "search_seconds": 0.2, "batch_size": 1},
        {"chunk_seconds": 1.5, "search_seconds": 0.2, "batch_size": 1, "mode": "intended"},
        {"chunk_seconds": 1.5, "search_seconds": 0.2, "batch_size": 1, "speaker": v},
        {
            "chunk_seconds": 1.5,
            "search_seconds": 0.2,
            "batch_size": 2,
            "vocabulary": TINY_VOCABULARY,
            "mode": "intended",
            "speaker": v,
        },
    ):
        want = haas_asr.transcribe_longform(model, audio, **kwargs)
        got = fast.transcribe_longform(audio, **kwargs)
        assert got == want, kwargs
        assert haas_asr.transcribe_longform(fast, audio, **kwargs) == want, kwargs

    # Empty audio, invalid batch_size, and invalid speaker checks
    assert fast.transcribe_longform(np.zeros(0, np.float32), mode="intended", speaker=v) == ""
    with pytest.raises(ValueError, match="batch_size"):
        fast.transcribe_longform(audio, batch_size=0)
    with pytest.raises(ValueError, match="one voiceprint"):
        fast.transcribe_longform(audio, speaker=torch.stack([v, v]))

    # Auto-routing via WeakKeyDictionary when registered (and never leaked to deepcopy!)
    called = []
    orig = fast.transcribe_longform

    def spy(*a, **k):
        called.append(1)
        return orig(*a, **k)

    monkeypatch.setattr(fast, "transcribe_longform", spy)
    haas_asr.fast._FAST_TRANSCRIBERS[model] = weakref.ref(fast)
    try:
        haas_asr.transcribe_longform(model, audio, chunk_seconds=1.5, search_seconds=0.2)
        assert haas_asr.fast.transcriber_for(copy.copy(model)) is None
    finally:
        haas_asr.fast._FAST_TRANSCRIBERS.pop(model, None)
    assert called == [1]


@needs_triton_gpu
def test_fast_tdt_decoder_stays_active_after_boosting_enabled(tokenizer_dir):
    from conftest import unified_config

    from haas_asr import boosting
    from haas_asr.unified import UnifiedTransducerModel

    cfg = unified_config(tokenizer_dir, speaker=False, unified=True)
    cfg.decoder = {
        "_target_": "haas_asr.prednet.KDATransducerDecoder",
        "normalization_mode": None,
        "random_state_sampling": False,
        "blank_as_pad": True,
        "prednet": {
            "pred_hidden": 64,
            "pred_rnn_layers": 2,
            "dropout": 0.0,
            "kda_num_heads": 2,
            "kda_head_dim": 32,
            "kda_expand_v": 1.0,
            "kda_conv_size": 4,
            "kda_final_norm": True,
        },
    }
    cfg.joint.jointnet.pred_hidden = 64
    cfg.model_defaults.pred_hidden = 64
    m = UnifiedTransducerModel(cfg=cfg).cuda().to(torch.bfloat16).eval()
    kda.install(m)
    dec_fast = tdt.FastTDTDecoder(m, max_batch=4, max_time=16, max_out=64, chunk_steps=4)

    torch.manual_seed(0)
    E = torch.randn(3, m.encoder._feat_out, 12, device="cuda", dtype=torch.bfloat16)
    L = torch.tensor([12, 9, 5], device="cuda", dtype=torch.long)

    # Enable per-stream biasing (as the first vocabulary call does)
    boosting.enable(m)
    assert tdt.check(m) is None
    with torch.inference_mode():
        ref = engine.hypothesis_texts(
            m.decoding.rnnt_decoder_predictions_tensor(
                encoder_output=E, encoded_lengths=L, return_hypotheses=False
            )
        )
        got = dec_fast.try_decode(E, L)
        assert got is not None and got == ref
        # Boosted calls still fall back to NeMo
        assert dec_fast.try_decode(E, L, partial_hypotheses=[object()]) is None

    # Installing FastTDTDecoder AFTER boosting.enable(m) also succeeds
    dec_after = tdt.FastTDTDecoder(m, max_batch=4, max_time=16, max_out=64, chunk_steps=4)
    with torch.inference_mode():
        assert dec_after.try_decode(E, L) == ref


@needs_triton_gpu
@pytest.mark.parametrize(
    "ctx",
    [
        StreamingContext(left=12, chunk=4, right=4, offset=0),
        StreamingContext(left=8, chunk=4, right=2, offset=3),
        StreamingContext(left=8, chunk=4, right=2, offset=11),
        StreamingContext(left=0, chunk=3, right=0, offset=1),
    ],
    ids=["l12-c4-r4-o0", "l8-c4-r2-o3", "l8-c4-r2-o11", "l0-c3-r0-o1"],
)
def test_streaming_window_triton_attn_and_conv_match_reference_gpu(ctx):
    from nemo.collections.asr.parts.submodules.conformer_modules import ConformerConvolution
    from nemo.collections.asr.parts.submodules.multi_head_attention import (
        RelPositionMultiHeadAttention,
    )

    from haas_asr.streaming import allowed_attention, visible_end

    torch.manual_seed(0)
    B, T, D, H = 3, 75, 256, 4
    lens = torch.tensor([75, 42, 13], dtype=torch.int32, device="cuda")
    pad = torch.arange(T, device="cuda")[None, :] >= lens[:, None]
    att_mask = pad[:, None, :] | pad[:, :, None]
    blocked = ~allowed_attention(T, ctx, torch.device("cuda"))
    reach = visible_end(T, ctx, torch.device("cuda")) - torch.arange(T, device="cuda")
    win_spec = torch.tensor(
        [ctx.left, ctx.chunk, ctx.right, ctx.offset % ctx.chunk], dtype=torch.int32, device="cuda"
    )

    x = torch.randn(B, T, D, device="cuda", dtype=torch.bfloat16)
    pos_emb = torch.randn(1, 2 * T - 1, D, device="cuda", dtype=torch.bfloat16)
    valid = ~pad

    attn = (
        RelPositionMultiHeadAttention(H, D, dropout_rate=0.0, pos_bias_u=None, pos_bias_v=None)
        .cuda()
        .to(torch.bfloat16)
        .eval()
    )
    attention.derive(attn)
    with torch.inference_mode():
        ref_a = attention.forward(attn, x, att_mask, pos_emb, blocked=blocked)
        got_a = attention.forward(attn, x, None, pos_emb, valid_lens=lens, win_spec=win_spec)
    assert torch.isfinite(got_a).all()
    torch.testing.assert_close(got_a[valid], ref_a[valid], rtol=2e-2, atol=2e-2)

    cm = ConformerConvolution(D, kernel_size=9).cuda().to(torch.bfloat16).eval()
    conv.fold(cm)
    with torch.inference_mode():
        ref_c = conv.forward(cm, x, pad, reach=reach)
        got_c = conv.forward(cm, x, None, valid_lens=lens, win_spec=win_spec)
    assert torch.isfinite(got_c).all()
    torch.testing.assert_close(got_c[valid], ref_c[valid], rtol=2e-2, atol=2e-2)


@needs_triton_gpu
@pytest.mark.parametrize("prec", ["bf16", "fp8", "mxfp8"])
def test_streaming_stays_on_mask_free_fast_path_gpu(tokenizer_dir, prec):
    from conftest import unified_config

    from haas_asr.unified import UnifiedTransducerModel

    if prec == "fp8" and torch.cuda.get_device_capability() < (8, 9):
        pytest.skip("FP8 requires SM89+")
    if prec == "mxfp8" and torch.cuda.get_device_capability() < (10, 0):
        pytest.skip("MXFP8 requires SM100+")
    torch.manual_seed(0)
    cfg = unified_config(tokenizer_dir, speaker=True, unified=True)
    cfg.encoder.feat_in = 64
    cfg.encoder.d_model = 256
    cfg.encoder.n_heads = 4
    cfg.encoder.conv_kernel_size = 9
    cfg.encoder.subsampling_conv_channels = 128
    cfg.preprocessor.features = 64
    cfg.joint.jointnet.encoder_hidden = 256
    cfg.model_defaults.enc_hidden = 256
    m = UnifiedTransducerModel(cfg=cfg).cuda().to(torch.bfloat16).eval()
    if prec == "fp8" and fp8.check(m.encoder) is not None:
        pytest.skip("FP8 unsupported")
    if prec == "mxfp8" and mxfp8.check(m.encoder) is not None:
        pytest.skip("MXFP8 unsupported")

    audios = clips()
    v0, v2 = m.embed_speaker(audios[0]), m.embed_speaker(audios[2])
    mixed = [v0, None, v2]
    ctx = StreamingContext(left=8, chunk=4, right=2, offset=3)
    x = torch.randn(3, 64, 240, device="cuda", dtype=torch.bfloat16)
    lens = torch.tensor([240, 180, 100], dtype=torch.int64, device="cuda")

    with torch.inference_mode():
        with streaming_mode(m.encoder, ctx):
            ref_plain, ref_l = type(m.encoder).forward_internal(m.encoder, x, lens)
        with streaming_mode(m.encoder, ctx), m.use_speaker(mixed):
            ref_mixed, _ = type(m.encoder).forward_internal(m.encoder, x, lens)

    stack.install(m.encoder, precision=prec)
    fallback_calls = []
    orig_layer0 = m.encoder.layers[0].forward

    def spy_layer0(*a, **k):
        fallback_calls.append(1)
        return orig_layer0(*a, **k)

    m.encoder.layers[0].forward = spy_layer0
    try:
        with torch.inference_mode():
            with streaming_mode(m.encoder, ctx):
                got_plain, got_l = m.encoder.forward_internal(x, lens)
            with streaming_mode(m.encoder, ctx), m.use_speaker(mixed):
                got_mixed, _ = m.encoder.forward_internal(x, lens)
    finally:
        m.encoder.layers[0].forward = orig_layer0

    assert fallback_calls == []  # mask-free streaming fast path ran directly
    assert torch.equal(got_l, ref_l)
    assert torch.equal(got_mixed[1], got_plain[1])  # None row bit-exact with unconditioned
    valid = (
        torch.arange(got_plain.shape[-1], device="cuda")[None, :]
        < ref_l.clamp(max=got_plain.shape[-1])[:, None]
    )
    for got_t, ref_t in ((got_plain, ref_plain), (got_mixed, ref_mixed)):
        gv, rv = got_t.transpose(1, 2)[valid], ref_t.transpose(1, 2)[valid]
        if prec == "bf16":
            torch.testing.assert_close(gv, rv, rtol=3e-2, atol=3e-2)
        else:
            cos = torch.nn.functional.cosine_similarity(gv.float(), rv.float(), dim=-1)
            assert cos.min().item() > 0.99

    # End-to-end transcribe_streaming + StreamSession with focus mode on accelerated GPU model
    got_s = haas_asr.transcribe_streaming(m, audios, speaker=mixed)
    assert len(got_s) == 3 and all(isinstance(t, str) for t in got_s)
    sess = haas_asr.StreamSession(m, speaker=v0)
    sess.push(audios[0])
    assert isinstance(sess.flush(), str)


def _tiny_kda_model(tokenizer_dir, *, v10: bool = False):
    """A tiny KDA transducer on CPU using the pure-PyTorch KDA backend (v1.0 or v1.5)."""
    from conftest import unified_config
    from nemo.collections.asr.models import EncDecRNNTBPEModel

    from haas_asr.unified import UnifiedTransducerModel

    cfg = unified_config(tokenizer_dir, speaker=not v10, unified=not v10)
    cfg.decoder = {
        "_target_": "haas_asr.prednet.KDATransducerDecoder",
        "normalization_mode": None,
        "random_state_sampling": False,
        "blank_as_pad": True,
        "prednet": {
            "pred_hidden": 64,
            "pred_rnn_layers": 2,
            "dropout": 0.0,
            "kda_num_heads": 2,
            "kda_head_dim": 32,
            "kda_expand_v": 1.0,
            "kda_conv_size": 4,
            "kda_final_norm": True,
        },
    }
    cfg.joint.jointnet.pred_hidden = 64
    cfg.model_defaults.pred_hidden = 64
    if v10:
        for k in ("mode_tags", "unified", "speaker_condition"):
            if k in cfg:
                del cfg[k]
    with haas_asr.use_kda_backend("torch"):
        cls = EncDecRNNTBPEModel if v10 else UnifiedTransducerModel
        return cls(cfg=cfg).eval()


def test_fast_cpu_tdt_decoder_matches_nemo_v15_and_v10(tokenizer_dir):
    from haas_asr import boosting
    from haas_asr.fast import cpu_tdt

    torch.manual_seed(0)
    for v10 in (False, True):
        m = _tiny_kda_model(tokenizer_dir, v10=v10)
        # Bias non-special tokens so hypotheses are non-empty (not trivially [""])
        with torch.no_grad():
            m.joint.joint_net[-1].bias[5:8] += 2.0
        assert cpu_tdt.check(m) is None
        dec = cpu_tdt.FastCPUTDTDecoder(m)
        E = torch.randn(4, m.encoder._feat_out, 14)
        L = torch.tensor([14, 11, 6, 0], dtype=torch.long)

        modes = (None,) if v10 else m.modes
        with torch.inference_mode():
            for mode in modes:
                if mode is not None:
                    m.set_mode(mode)
                ref = engine.hypothesis_texts(
                    m.decoding.rnnt_decoder_predictions_tensor(
                        encoder_output=E, encoded_lengths=L, return_hypotheses=False
                    )
                )
                got = dec.try_decode(E, L)
                assert got is not None and got == ref and any(got[:3]), (v10, mode)

            # Stays active after boosting.enable(m), falls back only when partial_hypotheses given
            boosting.enable(m)
            assert cpu_tdt.check(m) is None
            assert dec.try_decode(E, L) == ref
            assert dec.try_decode(E, L, partial_hypotheses=[object()]) is None

            # Zero frames & joint/KDA weight mutations + dtype change
            assert dec.try_decode(E[:2, :, :0], torch.zeros(2, dtype=torch.long)) == ["", ""]
            with torch.no_grad():
                m.joint.joint_net[-1].bias.add_(0.2)
                m.decoder.prediction["dec_rnn"].layers[0].q_proj.weight.mul_(1.5)
            ref2 = engine.hypothesis_texts(
                m.decoding.rnnt_decoder_predictions_tensor(
                    encoder_output=E[:2], encoded_lengths=L[:2], return_hypotheses=False
                )
            )
            assert dec.try_decode(E[:2], L[:2]) == ref2


@pytest.mark.parametrize("v10", [False, True], ids=["v1.5", "v1.0"])
def test_accelerate_on_cpu_works_end_to_end_v15_and_v10(tokenizer_dir, restore_nemo, v10):
    from haas_asr.fast import cpu_tdt

    m = _tiny_kda_model(tokenizer_dir, v10=v10)
    audios = clips()
    want_plain = haas_asr.transcribe(m, audios)
    fast = accelerate(m, precision="fp32", encoder_backend="eager")
    assert fast.budget_s == 40.0
    assert isinstance(fast._fast_tdt, cpu_tdt.FastCPUTDTDecoder)
    assert any("folded eager stack (cpu fp32)" in s for s in fast.installed)
    assert any("active-row float32 CPU TDT greedy decoder" in s for s in fast.installed)

    plain = fast(audios)
    assert plain == want_plain
    assert fast(audios, vocabulary=TINY_VOCABULARY) == haas_asr.transcribe(
        m, audios, vocabulary=TINY_VOCABULARY
    )
    # Plain call AFTER vocabulary still uses FastCPUTDTDecoder
    assert fast(audios) == plain
    # Long-form auto-routes through FastTranscriber
    long_audio = np.concatenate(audios * 2)
    assert isinstance(
        haas_asr.transcribe_longform(m, long_audio, chunk_seconds=1.5, search_seconds=0.2), str
    )

    if not v10:
        v0, v2 = m.embed_speaker(audios[0]), m.embed_speaker(audios[2])
        want_f = haas_asr.transcribe(m, audios, mode="intended", speaker=[v0, None, v2])
        assert fast(audios, mode="intended", speaker=[v0, None, v2]) == want_f
        streamed = haas_asr.transcribe_streaming(m, audios, speaker=[v0, None, v2])
        assert len(streamed) == 3
        sess = haas_asr.StreamSession(m, mode="intended", speaker=v0)
        sess.push(audios[0])
        assert isinstance(sess.flush(), str)

    # Dynamic INT8 opt-in path on CPU (when a quantized backend is available)
    if getattr(torch.backends.quantized, "supported_engines", ()):
        m_i8 = _tiny_kda_model(tokenizer_dir, v10=v10)
        fast_i8 = accelerate(m_i8, precision="int8")
        assert any("dynamic INT8" in s for s in fast_i8.installed)
        plain_i8 = fast_i8(audios)
        assert len(plain_i8) == len(audios)
        if not v10:
            v0 = m_i8.embed_speaker(audios[0])
            # Verify speaker conditioning hooks run on the in-place quantized encoder
            foc_i8 = fast_i8(audios, mode="intended", speaker=[v0, None, v0])
            assert len(foc_i8) == 3

    # Default accelerate(m) on CPU (exercises Linux Inductor compile + hardware BF16 when present)
    m_auto = _tiny_kda_model(tokenizer_dir, v10=v10)
    fast_auto = accelerate(m_auto)
    assert fast_auto.budget_s == 40.0
    assert len(fast_auto(audios)) == len(audios)
    if not v10:
        assert m_auto.speaker_modulation.proj["0"].weight.dtype == torch.float32


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="needs Apple Silicon MPS")
def test_accelerate_on_mps_works_end_to_end(tokenizer_dir, restore_nemo):
    from haas_asr.fast import cpu_tdt
    from haas_asr.model import AUTO, resolve_dtype

    dt = resolve_dtype(AUTO, "mps")
    m = _tiny_kda_model(tokenizer_dir, v10=False).to("mps", dtype=dt)
    audios = clips()
    # Non-accelerated transcribe on MPS works before accelerate()
    plain_mps = haas_asr.transcribe(m, audios)
    assert len(plain_mps) == len(audios)
    v0, v2 = m.embed_speaker(audios[0]), m.embed_speaker(audios[2])
    fast = accelerate(m)
    assert fast.budget_s == 200.0
    assert isinstance(fast._fast_tdt, cpu_tdt.FastCPUTDTDecoder)
    got = fast(audios, mode="intended", speaker=[v0, None, v2])
    assert len(got) == 3 and all(isinstance(t, str) for t in got)
    assert m.speaker_modulation.proj["0"].weight.dtype == torch.float32


@pytest.mark.parametrize("use_mkldnn", [False, True], ids=["nhwc", "channels_last"])
def test_fast_cpu_subsampling_matches_nemo_and_refreshes(use_mkldnn):
    from haas_asr.fast import cpu_subsampling

    if use_mkldnn and not torch.backends.mkldnn.is_available():
        pytest.skip("oneDNN / mkldnn not available on this host")
    torch.manual_seed(0)
    enc = _tiny_encoder(d_model=32, n_heads=4, conv_kernel_size=9).eval()
    pre = enc.pre_encode
    assert cpu_subsampling.check(pre) is None

    x = torch.randn(4, 137, 16)
    lens = torch.tensor([137, 89, 25, 1], dtype=torch.long)
    with torch.inference_mode():
        ref, ref_l = pre(x=x, lengths=lens)

    fused = cpu_subsampling.install(pre, use_mkldnn=use_mkldnn)
    with torch.inference_mode():
        got, got_l = pre(x=x, lengths=lens)
    assert torch.equal(got_l, ref_l)
    torch.testing.assert_close(got, ref, rtol=1e-4, atol=1e-4)

    # Weight mutation and dtype cast after install are detected automatically via Sources
    with torch.no_grad():
        pre.conv[2].weight.mul_(1.5)
    with torch.inference_mode():
        ref2, _ = type(pre).forward(pre, x, lens)
        got2, _ = pre(x=x, lengths=lens)
    torch.testing.assert_close(got2, ref2, rtol=1e-4, atol=1e-4)

    # Forward hook falls back cleanly to NeMo
    seen = []
    h = pre.conv[2].register_forward_hook(lambda *a: seen.append(1))
    try:
        with torch.inference_mode():
            got3, _ = pre(x=x, lengths=lens)
        assert seen == [1]
        torch.testing.assert_close(got3, ref2, rtol=1e-4, atol=1e-4)
    finally:
        h.remove()
    with torch.inference_mode():
        assert fused._applies(x) is True

    # Dtype cast after install is detected automatically via Sources
    pre.to(torch.bfloat16)
    with torch.inference_mode():
        ref_bf, _ = type(pre).forward(pre, x.bfloat16(), lens)
        got_bf, _ = pre(x=x.bfloat16(), lengths=lens)
    torch.testing.assert_close(got_bf, ref_bf, rtol=2e-2, atol=2e-2)
