import copy
import itertools

import numpy as np
import pytest
import torch
from conftest import TINY_ENCODER, TINY_VOCABULARY, clips
from conftest import hooks as _hooks
from nemo.collections.asr.modules import ConformerEncoder
from nemo.collections.asr.parts.utils.rnnt_utils import BatchedHyps

import haas_asr
from haas_asr import streaming
from haas_asr.modes import decoding_computer, use_mode
from haas_asr.speaker import use_speaker
from haas_asr.streaming import (
    StreamingContext,
    StreamSession,
    _decode_step,
    allowed_attention,
    streaming_mode,
    transcribe_streaming,
    visible_end,
    window,
)
from haas_asr.vocabulary import Vocabulary

D = TINY_ENCODER["d_model"]


def _encoder(n_layers=2, **kwargs):
    torch.manual_seed(0)
    return ConformerEncoder(**{**TINY_ENCODER, "n_layers": n_layers, **kwargs}).eval()


def _encode(enc, x, lengths):
    out, _ = enc(audio_signal=x, length=lengths, bypass_pre_encode=True)
    return out  # [B, D, T]


# ---------------------------------------------------------------------------- the window
def test_the_window_is_the_chunk_from_left_context_to_right_context():
    ctx = StreamingContext(left=3, chunk=2, right=1)
    allowed = allowed_attention(8, ctx)
    # frame 4 is in chunk 2 (frames 4-5): it sees frames 1 (=4-3) .. 6 (=5+1)
    assert allowed[4].nonzero().flatten().tolist() == [1, 2, 3, 4, 5, 6]
    assert allowed[5].nonzero().flatten().tolist() == [1, 2, 3, 4, 5, 6]
    assert allowed[0].nonzero().flatten().tolist() == [0, 1, 2]  # clipped at 0
    assert visible_end(8, ctx).tolist() == [2, 2, 4, 4, 6, 6, 8, 8]
    shifted = StreamingContext(left=3, chunk=2, right=1, offset=1)  # chunks 0, 1-2, 3-4, ...
    assert visible_end(6, shifted).tolist() == [1, 3, 3, 5, 5, 7]
    assert allowed_attention(6, shifted)[3].nonzero().flatten().tolist() == [0, 1, 2, 3, 4, 5]
    with pytest.raises(ValueError):
        StreamingContext(left=1, chunk=0, right=0)


def test_outside_the_block_the_encoder_is_the_offline_model_with_no_hooks():
    enc = _encoder()
    pristine = copy.deepcopy(enc)
    x, lengths = torch.randn(2, 20, D), torch.tensor([20, 14])
    with torch.no_grad():
        want = _encode(pristine, x, lengths)
        with streaming_mode(enc, StreamingContext(left=4, chunk=2, right=1)):
            assert _hooks(enc) > 0
            assert not torch.allclose(_encode(enc, x, lengths), want)
        assert _hooks(enc) == 0
        assert torch.equal(_encode(enc, x, lengths), want)
        with streaming_mode(enc, None):
            assert _hooks(enc) == 0
    with pytest.raises(RuntimeError, match="boom"), streaming_mode(enc, StreamingContext(4, 2, 1)):
        raise RuntimeError("boom")
    assert _hooks(enc) == 0  # removed on an error too


def test_a_chunk_spanning_the_clip_is_the_offline_model():
    enc = _encoder()
    x, lengths = torch.randn(2, 20, D), torch.tensor([20, 14])
    with torch.no_grad():
        want = _encode(enc, x, lengths)
        with streaming_mode(enc, StreamingContext(left=100, chunk=64, right=0)):
            got = _encode(enc, x, lengths)
    torch.testing.assert_close(got, want)


@pytest.mark.parametrize("n", [13, 3, 2, 1])  # shorter than the kernel's right half too
def test_the_convolution_equals_convolving_inputs_zeroed_past_each_frames_limit(n):
    enc = _encoder(n_layers=1)
    conv = enc.layers[0].conv.depthwise_conv
    ctx = StreamingContext(left=5, chunk=3, right=1)
    x = torch.randn(2, conv.in_channels, n)
    end = visible_end(n, ctx)
    with torch.no_grad():
        want = torch.stack(
            [conv(x.masked_fill(torch.arange(n) > end[t], 0.0))[..., t] for t in range(n)],
            dim=-1,
        )
        with streaming_mode(enc, ctx):
            got = conv(x)
    torch.testing.assert_close(got, want)


@pytest.mark.parametrize(
    "ctx", [StreamingContext(4, 1, 0), StreamingContext(4, 2, 0), StreamingContext(6, 3, 0)]
)
def test_without_right_context_a_chunk_never_sees_past_its_end(ctx):
    enc = _encoder(n_layers=3)
    x, lengths = torch.randn(1, 18, D), torch.tensor([18])
    end = visible_end(18, ctx)
    with torch.no_grad(), streaming_mode(enc, ctx):
        base = _encode(enc, x, lengths)
        for t in range(18):
            later = x.clone()
            later[:, int(end[t]) + 1 :] = torch.randn_like(later[:, int(end[t]) + 1 :])
            torch.testing.assert_close(_encode(enc, later, lengths)[..., t], base[..., t])


def test_unsupported_encoders_nesting_and_the_cache_path_are_refused():
    with pytest.raises(ValueError, match="rel_pos_local_attn"):
        enc = _encoder(
            n_layers=1, self_attention_model="rel_pos_local_attn", att_context_size=[4, 4]
        )
        with streaming_mode(enc, StreamingContext(2, 2, 0)):
            pass
    enc = _encoder(n_layers=1)
    conv = enc.layers[0].conv.depthwise_conv
    with streaming_mode(enc, StreamingContext(2, 2, 0)):
        with pytest.raises(RuntimeError, match="do not nest"):
            with streaming_mode(enc, StreamingContext(2, 2, 0)):
                pass
        with pytest.raises(RuntimeError, match="cache-aware"):
            conv(torch.randn(1, conv.in_channels, 6), cache=torch.zeros(1, conv.in_channels, 4))
    assert _hooks(enc) == 0


# ---------------------------------------------------------------------------- buffered
def _offline_padded(model, audios, mode=None, speaker=None):
    """The offline model on the batch padded with a second of silence. NeMo's
    ``transcribe`` pads features to the batch's longest clip only, and its subsampling's
    last frame differs between no padding and some; a stream's buffers are padded."""
    lengths = torch.tensor([len(a) for a in audios])
    batch = torch.zeros(len(audios), int(lengths.max()) + 16000)
    for i, a in enumerate(audios):
        batch[i, : len(a)] = torch.as_tensor(a)
    with torch.inference_mode(), use_mode(model, mode), use_speaker(model, speaker):
        enc, enc_len = model(input_signal=batch, input_signal_length=lengths)
        hyps = model.decoding.rnnt_decoder_predictions_tensor(enc, enc_len, return_hypotheses=True)
    return [h.text.strip() for h in hyps]


def test_a_window_spanning_each_clip_gives_the_offline_transcript(model, monkeypatch):
    monkeypatch.setattr(streaming, "CHUNKS", (1, 2, 128))  # one chunk spans each clip
    audios = clips()
    voiceprint = model.embed_speaker(audios[0])
    for kwargs in ({}, {"mode": "intended"}, {"speaker": voiceprint}):
        want = _offline_padded(model, audios, **kwargs)
        assert any(want)
        got = transcribe_streaming(model, audios, chunk=128, right=0, **kwargs)
        assert got == want, kwargs
    assert model.mode == "verbatim" and _hooks(model.encoder) == 0


def test_the_default_window_is_the_models(model):
    assert window(model) == StreamingContext(6, 2, 1)
    assert window(model, chunk=1) == StreamingContext(6, 1, 1)
    assert abs(StreamSession(model).latency_seconds - 3 * 0.08) < 1e-9  # chunk + right


@pytest.mark.parametrize(
    ("mode", "speaker", "words"),
    [
        (None, False, False),
        ("intended", False, False),
        ("intended", True, False),
        (None, False, True),
        ("intended", True, True),
    ],
)
def test_a_clip_streams_the_same_alone_in_a_batch_or_live(model, mode, speaker, words):
    audios = clips()
    kwargs = {
        "mode": mode,
        "speaker": model.embed_speaker(audios[0]) if speaker else None,
        "vocabulary": TINY_VOCABULARY if words else None,
    }
    batched = transcribe_streaming(model, audios, **kwargs)
    assert any(batched)
    if mode:
        assert batched != transcribe_streaming(model, audios)
    for audio, want in zip(audios, batched, strict=True):
        assert transcribe_streaming(model, [audio], **kwargs) == [want]
        session = StreamSession(model, **kwargs)
        assert session.text == "" and not session.step()
        shown = [session.text]
        for piece in range(0, len(audio), 700):  # pieces not aligned to the chunks
            session.push(audio[piece : piece + 700])
            while session.ready():
                assert session.step()
                shown.append(session.text)
        shown.append(session.flush())
        assert shown[-1] == want and session.done
        assert all(after.startswith(before) for before, after in itertools.pairwise(shown))
    assert model.mode == "verbatim" and _hooks(model.encoder) == 0
    if words:
        assert not _multi(model).model2active.any()  # each step's words were removed


def test_a_step_after_offline_transcription_runs_in_eval_mode(model):
    """NeMo's transcribe returns with the encoder in training mode."""
    audio = clips(1)[0]
    want = transcribe_streaming(model, [audio])
    haas_asr.transcribe(model, [audio])
    assert model.encoder.training  # NeMo's teardown
    assert transcribe_streaming(model, [audio]) == want
    haas_asr.transcribe(model, [audio])
    session = StreamSession(model)
    session.push(audio)
    assert session.flush() == want[0]


def test_a_chunk_other_than_1_or_2_or_an_untrained_right_is_refused(model):
    assert window(model, chunk=2, right=0) == StreamingContext(6, 2, 0)
    for chunk in (3, 128):
        with pytest.raises(ValueError, match="chunk must be 1 or 2"):
            window(model, chunk=chunk)
    with pytest.raises(ValueError, match="outside the sizes the model was trained on"):
        window(model, right=2)


def test_a_session_keeps_the_mode_it_started_in(model):
    audio = clips(1)[0]
    want = transcribe_streaming(model, [audio], mode="verbatim")[0]
    session = StreamSession(model)  # the model's mode now: verbatim
    session.push(audio)
    assert session.step()
    model.set_mode("intended")
    assert session.flush() == want


def test_session_edge_cases(model):
    empty = StreamSession(model)
    assert empty.flush() == "" and empty.done
    with pytest.raises(RuntimeError, match="ended"):
        empty.push([0.0])
    one = StreamSession(model)
    one.push(torch.zeros(1))
    assert isinstance(one.flush(), str) and one.done


def test_audio_and_voiceprints_a_stream_cannot_take_are_refused(model):
    audio = clips(1)[0]
    v = model.embed_speaker(audio)
    two = torch.stack([v] * 2)
    with pytest.raises(ValueError, match="2 voiceprints for 1 clips"):
        transcribe_streaming(model, [audio], speaker=two)
    with pytest.raises(ValueError, match="one voiceprint"):
        StreamSession(model, speaker=two)
    with pytest.raises(ValueError, match="one voiceprint"):
        StreamSession(model, speaker=[v, None])
    session = StreamSession(model)
    with pytest.raises(ValueError, match="mono"):
        session.push(torch.zeros(100, 2))
    with pytest.raises(ValueError, match="float samples"):
        session.push(torch.zeros(100, dtype=torch.int16).numpy())
    with pytest.raises(ValueError, match="mono"):
        transcribe_streaming(model, [torch.zeros(2, 16000)])
    session.push(torch.zeros(1, 100))  # one channel, any layout
    session.push(torch.as_tensor(audio).flip(0).numpy()[::-1])  # a negative-stride view
    assert session.audio.shape == (100 + len(audio),)


def test_streaming_multi_speaker_and_mixed_none_matches_single_clips(model):
    from conftest import TINY_VOCABULARY

    audios = [*clips(), clips(1)[0] * 0.7]
    v0 = model.embed_speaker(audios[0])
    v1 = model.embed_speaker(audios[1])
    mixed = [v0, None, v1, None]

    for extra in ({}, {"mode": "intended", "vocabulary": TINY_VOCABULARY}):
        want = [
            transcribe_streaming(model, [a], speaker=s, **extra)[0]
            for a, s in zip(audios, mixed, strict=True)
        ]
        got = transcribe_streaming(model, audios, batch_size=2, speaker=mixed, **extra)
        assert got == want, extra

    batched = torch.stack([v0, v1, v0, v1])
    want_b = [
        transcribe_streaming(model, [a], speaker=s)[0] for a, s in zip(audios, batched, strict=True)
    ]
    assert transcribe_streaming(model, audios, batch_size=2, speaker=batched) == want_b
    plain = transcribe_streaming(model, audios, batch_size=2)
    assert transcribe_streaming(model, audios, batch_size=2, speaker=[None] * len(audios)) == plain

    # one voiceprint for every clip, over several batches: as one per clip, nothing left on
    one_for_all = transcribe_streaming(model, audios, batch_size=2, speaker=v0)
    assert one_for_all == transcribe_streaming(
        model, audios, batch_size=2, speaker=[v0] * len(audios)
    )
    assert one_for_all == [transcribe_streaming(model, [a], speaker=v0)[0] for a in audios]
    assert one_for_all != plain
    assert _hooks(model.encoder) == 0


def test_a_session_continues_after_a_vocabulary_call_swaps_the_decoder(model):
    audio = clips(1)[0]
    want = transcribe_streaming(model, [audio])[0]
    session = StreamSession(model)
    session.push(audio)
    assert session.step()
    haas_asr.transcribe(model, [audio], vocabulary=Vocabulary({"有難う": "ありがとう"}))
    assert session.flush() == want


def test_a_step_keeps_its_own_rows_of_a_larger_decoder_batch():
    """NeMo's CUDA-graph decoder returns a row for each row of the batch it was captured
    for, which another call may have enlarged since a stream's last step: a step keeps
    its own rows (two per stream with words), so a stream's steps always merge."""
    captured = BatchedHyps(
        batch_size=4, init_length=6, device="cpu", float_dtype=torch.float32, is_with_durations=True
    )  # a TDT decoder's
    captured.transcript[:, :2] = torch.arange(8).view(4, 2)
    captured.timestamps[:, :2] = torch.arange(8).view(4, 2) + 10
    captured.token_durations[:, :2] = torch.arange(8).view(4, 2) % 3
    captured.current_lengths.fill_(2)
    captured.scores.copy_(torch.arange(4.0))
    captured.last_timestamp.copy_(torch.arange(4) + 20)
    captured.last_timestamp_lasts.copy_(torch.arange(4) % 2)
    calls = []

    def computer(x, out_len, prev_batched_state=None, multi_biasing_ids=None):
        calls.append((x.shape[0], multi_biasing_ids))
        return captured, None, "the decoder's state"

    encoded, to_decode = torch.zeros(1, 3, 5), torch.tensor([3])
    hyps, state = _decode_step(computer, encoded, to_decode, None, None)
    assert state == "the decoder's state" and calls[-1] == (1, None)
    assert hyps.batch_size == 1 and hyps.transcript[:, :2].tolist() == [[0, 1]]
    hyps, _ = _decode_step(computer, encoded, to_decode, None, 7)
    assert calls[-1][0] == 2 and calls[-1][1].tolist() == [-1, 7]
    for name in (  # every field NeMo copies, of the first two rows
        "current_lengths", "transcript", "timestamps", "token_durations", "scores",
        "last_timestamp", "last_timestamp_lasts",
    ):  # fmt: skip
        assert torch.equal(getattr(hyps, name), getattr(captured, name)[:2]), name
    merged = hyps.clone().merge_(hyps)  # what a session does with its next step
    assert merged.transcript[:, :4].tolist() == [[0, 1, 0, 1], [2, 3, 2, 3]]
    big = torch.zeros(4, 3, 5), torch.full((4,), 3)
    assert _decode_step(computer, *big, None, None)[0] is captured  # all its rows: as it is


def test_read_only_audio_is_taken_without_a_warning(model, recwarn):
    session = StreamSession(model)
    session.push(np.frombuffer(np.zeros(100, dtype=np.float32).tobytes(), dtype=np.float32))
    assert session.audio.shape == (100,)
    assert not [w for w in recwarn if "not writable" in str(w.message)]


# ------------------------------------------------------------------ custom vocabulary
def _multi(model):
    return decoding_computer(model.decoding).biasing_multi_model


def test_custom_words_change_a_stream(model):
    audios = clips()  # boosted in every clip; the guard undoes some of it
    unguarded = transcribe_streaming(model, audios, vocabulary=TINY_VOCABULARY, guard=False)
    assert unguarded != transcribe_streaming(model, audios)


def test_a_stream_with_words_left_open_on_silence_or_empty(model):
    audio, words = clips(1)[0], TINY_VOCABULARY
    kwargs = {"mode": "intended", "speaker": model.embed_speaker(audio), "vocabulary": words}
    left_open = StreamSession(model, **kwargs)  # a page that left mid-stream
    left_open.push(audio)
    assert left_open.step()
    assert not _multi(model).model2active.any()
    assert model.mode == "verbatim" and _hooks(model.encoder) == 0
    quiet = StreamSession(model, vocabulary=words, guard=False)
    quiet.push(torch.zeros(16000))  # no speech: the plain decode
    assert quiet.flush() == transcribe_streaming(model, [torch.zeros(16000)])[0]
    empty = StreamSession(model, vocabulary=words)
    assert empty.flush() == "" and empty.done
