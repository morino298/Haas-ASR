"""The modules the converters trace, against the plain-PyTorch reference.

These run the traced modules in PyTorch (no Core ML), so they check the export wrappers:
padding into a window, the speaker FiLM, the prescaled LayerNorms, the decoder's state
layout and modes, ``decoder.bin`` and the NumPy frontend. They need a model: set
HAAS_NEMO to a ``.nemo`` file (e.g. Haas-ja-v1.0.nemo); without it they are skipped. Mode
and speaker parameters are injected with random values when the model has none.
"""

import numpy as np
import pytest
import torch
from conftest import unit_voiceprint
from ondevice_helpers import speech_like

from ondevice.common.decoder import (
    DECODER_BIN_HEADER,
    DECODER_BIN_MAGIC,
    DECODER_BIN_VERSION,
    NativeDecoderSession,
    NativeDecoderWeights,
    save_decoder_weights,
)
from ondevice.common.export import JointExport, StateLayout, StepExport, frontend_of
from ondevice.coreml.convert import FrameGrid
from ondevice.coreml.encoder import (
    EncoderExport,
    PrescaledLayerNorm,
    StreamingEncoderExport,
    prescale_layer_norms,
)


@pytest.fixture(scope="module")
def ref(nemo_path, nemo_ref):
    if nemo_ref.mode_term is not None and nemo_ref.film_weight is not None:
        return nemo_ref
    from ondevice.reference import load

    model = load(nemo_path)  # its own copy: other modules share nemo_ref
    generator = torch.Generator().manual_seed(0)
    hidden = model.prednet.embed.embedding_dim
    if model.mode_term is None:
        model.default_mode, model.mode_tags = "verbatim", ["intended"]
        model.mode_term = torch.randn(1, hidden, generator=generator) * 0.5
    if model.film_weight is None:
        d_model = int(model.config.encoder.d_model)
        model.speaker_dim = 192
        model.film_weight = torch.randn(2 * d_model, 192, generator=generator) * 0.02
        model.film_bias = torch.randn(2 * d_model, generator=generator) * 0.02
    return model


def test_frontend_matches_reference(ref):
    audio = speech_like(2.37)
    expected = ref.features(audio).numpy()
    got = frontend_of(ref)(audio)
    assert got.shape == expected.shape
    np.testing.assert_allclose(got, expected, atol=2e-3)


@pytest.fixture(scope="module")
def export(ref):
    return EncoderExport(ref).eval()


@pytest.fixture(scope="module")
def mel(ref):
    return ref.features(speech_like(3.1, seed=1))


def _run_window(export, mel, speaker=None, weight=0.0):
    frames = FrameGrid(sample_rate=16000, hop=160, multiple=16).frames(5.0)
    padded = torch.zeros(1, mel.shape[0], frames)
    padded[0, :, : mel.shape[1]] = mel
    args = [padded, torch.tensor([mel.shape[1]], dtype=torch.int32)]
    if speaker is not None:
        args += [speaker[None], torch.tensor([weight])]
    with torch.no_grad():
        encoded, projected, length = export(*args)
    n = int(length[0])
    return encoded[0, :n], projected[0, :n]


def test_encoder_in_a_window_matches_reference(ref, export, mel):
    expected = ref.encode(mel)
    encoded, projected = _run_window(export, mel)
    assert encoded.shape == expected.shape
    torch.testing.assert_close(encoded, expected, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(projected, ref.joint_enc(expected), atol=1e-4, rtol=1e-4)


def test_speaker_film_matches_reference(ref, export, mel):
    e = unit_voiceprint(3, ref.speaker_dim)
    expected = ref.encode(mel, speaker_embedding=e.numpy())
    encoded, _ = _run_window(export, mel, speaker=e, weight=1.0)
    torch.testing.assert_close(encoded, expected, atol=1e-4, rtol=1e-4)
    # Weight 0 is the plain encoder, exactly as without a speaker.
    plain, _ = _run_window(export, mel)
    off, _ = _run_window(export, mel, speaker=e, weight=0.0)
    assert torch.equal(off, plain)


def test_export_leaves_the_reference_as_it_is(ref, export):
    # The expected values above come from the reference's own (plain) LayerNorms only if
    # the export prescales a copy.
    assert not any(isinstance(m, PrescaledLayerNorm) for m in ref.encoder.modules())
    assert any(isinstance(m, PrescaledLayerNorm) for m in export.encoder.modules())
    with pytest.raises(ValueError, match="already prescaled"):
        prescale_layer_norms(export.encoder, 0.5)
    second = EncoderExport(ref)  # a second export of the same reference
    assert second.encoder is not export.encoder
    del second


@pytest.mark.parametrize("right", [0, 1, 3, 5])
def test_streaming_encoder_export_matches_streaming_mode(ref, mel, right):
    from haas_asr.streaming import StreamingContext, allowed_attention, streaming_mode, visible_end

    s_export = StreamingEncoderExport(ref).eval()
    frames = FrameGrid(sample_rate=16000, hop=160, multiple=16).frames(5.0)
    sub = int(ref.config.encoder.subsampling_factor)
    t_enc = frames // sub
    padded = torch.zeros(1, mel.shape[0], frames)
    padded[0, :, : mel.shape[1]] = mel
    ctx = StreamingContext(left=12, chunk=2, right=right, offset=4)
    attn_blocked = (~allowed_attention(t_enc, ctx)).float()[None]
    end = visible_end(t_enc, ctx)
    t = torch.arange(t_enc)
    right_pad = s_export.right_pad
    conv_mask = torch.stack(
        [((t + o > end) & (t + o < t_enc)).float() for o in range(1, right_pad + 1)], dim=0
    )[None]
    args = [padded, torch.tensor([mel.shape[1]], dtype=torch.int32), attn_blocked, conv_mask]
    if s_export.has_speaker:
        args += [torch.zeros(1, ref.speaker_dim), torch.zeros(1)]
    with torch.no_grad():
        got_enc, _, got_len = s_export(*args)
        n = int(got_len[0])
        with streaming_mode(ref.encoder, ctx):
            exp_enc, _ = ref.encoder.forward_internal(
                mel[None], torch.tensor([mel.shape[1]], dtype=torch.long)
            )
            exp_enc = exp_enc.transpose(1, 2)[0]
    torch.testing.assert_close(got_enc[0, :n], exp_enc, atol=1e-4, rtol=1e-4)

    if right >= right_pad:
        fast_export = StreamingEncoderExport(ref, include_conv_mask=False).eval()
        fast_args = [padded, torch.tensor([mel.shape[1]], dtype=torch.int32), attn_blocked]
        if fast_export.has_speaker:
            fast_args += [torch.zeros(1, ref.speaker_dim), torch.zeros(1)]
        with torch.no_grad():
            fast_proj, fast_len = fast_export(*fast_args)
            exp_proj = ref.joint_enc(exp_enc)
        torch.testing.assert_close(fast_proj[0, : int(fast_len[0])], exp_proj, atol=1e-4, rtol=1e-4)


def test_save_decoder_weights_writes_header(ref, tmp_path):
    import struct

    out = tmp_path / "decoder.bin"
    save_decoder_weights(ref, out)
    data = out.read_bytes()
    magic, ver, nl, H, nh, dk, dv, ks, has_fn, J, V, n_dur, n_modes, _, _ = struct.unpack_from(
        DECODER_BIN_HEADER, data, 0
    )
    assert magic == DECODER_BIN_MAGIC
    assert ver == DECODER_BIN_VERSION
    assert V == ref.blank_id
    assert n_dur == len(ref.durations)
    assert n_modes == 1 + len(ref.mode_tags)
    hk, hv = nh * dk, nh * dv
    n_out = V + 1 + n_dur
    layer_floats = (
        2 * H  # norm weight + bias
        + (2 * hk + hv + 2 * dv + nh) * H  # folded in_proj
        + (2 * hk + hv) * ks  # q/k/v conv1d
        + hk * dv  # f_proj[1]
        + nh  # A_log
        + hk  # dt_bias
        + hv * dv  # g_proj[1] weight
        + hv  # g_proj[1] bias
        + dv  # o_norm weight
        + H * hv  # o_proj weight
    )
    expected_floats = (
        (V + 1) * H  # embed
        + n_modes * H  # mode_terms
        + nl * layer_floats
        + (2 * H if has_fn else 0)  # final_norm
        + J * H  # joint_pred_w
        + J  # joint_pred_b
        + n_out * J  # joint_out_w
        + n_out  # joint_out_b
    )
    assert len(data) == struct.calcsize(DECODER_BIN_HEADER) + expected_floats * 4


@pytest.mark.parametrize("mode", [None, "intended"])
def test_decoder_bin_decodes_as_the_reference(ref, tmp_path, mode):
    """Greedy decoding with ``decoder.bin`` in NumPy, in one piece and chunk by chunk,
    gives the reference's labels."""
    save_decoder_weights(ref, tmp_path / "decoder.bin")
    weights = NativeDecoderWeights(tmp_path / "decoder.bin")
    with torch.no_grad():
        encoded = ref.encode(ref.features(speech_like(4.0, seed=2)))
        expected = ref.decode(encoded, mode)
        projected = ref.joint_enc(encoded).numpy()
    mode_index = 0 if mode is None else 1 + ref.mode_tags.index(mode)
    for chunk in (len(projected), 7):
        session = NativeDecoderSession(weights, ref.durations, ref.max_symbols, mode=mode_index)
        labels: list[int] = []
        for start in range(0, len(projected), chunk):
            session.decode_chunk(projected[start : start + chunk], labels)
        assert labels == expected, chunk


def test_state_layout_round_trips(ref):
    layout = StateLayout.of(ref.prednet)
    assert layout.size == sum(t.numel() for layer in ref.initial_state() for t in layer)
    flat = torch.randn(layout.size)
    assert torch.equal(layout.pack(layout.unpack(flat)), flat)


@pytest.mark.parametrize("mode", [None, "intended"])
def test_decoder_step_matches_reference(ref, mode):
    step, joint = StepExport(ref).eval(), JointExport(ref).eval()
    layout = StateLayout.of(ref.prednet)
    mode_index = torch.tensor([0 if mode is None else 1 + ref.mode_tags.index(mode)])
    frames = torch.randn(6, ref.joint_out.in_features, generator=torch.Generator().manual_seed(5))
    labels = [ref.blank_id, *(i % ref.blank_id for i in (17, 400, 3, 2900, 17))]

    ref_state, flat_state = ref.initial_state(), torch.zeros(1, layout.size)
    with torch.no_grad():
        for t, label in enumerate(labels):
            g, ref_state = ref.prednet_step(label, ref_state, mode)
            logits = ref.joint_out(torch.relu(frames[t] + ref.joint_pred(g)))
            projected, flat_state, token, duration, label_logits = step(
                torch.tensor([label], dtype=torch.int32),
                flat_state,
                mode_index.int(),
                frames[t : t + 1],
            )
            torch.testing.assert_close(projected[0], ref.joint_pred(g), atol=1e-5, rtol=1e-5)
            torch.testing.assert_close(flat_state[0], layout.pack(ref_state), atol=1e-5, rtol=1e-5)
            n = ref.blank_id + 1
            assert int(token[0]) == int(logits[:n].argmax())
            assert int(duration[0]) == int(logits[n:].argmax())
            torch.testing.assert_close(label_logits[0], logits[:n], atol=1e-5, rtol=1e-5)
            joint_token, joint_duration, joint_logits = joint(frames[t : t + 1], projected)
            assert [int(joint_token[0]), int(joint_duration[0])] == [
                int(token[0]),
                int(duration[0]),
            ]
            torch.testing.assert_close(joint_logits, label_logits)


def test_fast_streaming_window_holds_the_low_latency_settings():
    from types import SimpleNamespace

    from omegaconf import OmegaConf

    from ondevice.coreml.convert import streaming_windows

    fake_ref = SimpleNamespace(
        config=OmegaConf.create(
            {
                "encoder": {"subsampling_factor": 8},
                "unified": {
                    "left": 70,
                    "chunk": 2,
                    "right": 8,
                    "chunks": [1, 2, 7, 13],
                    "rights": [0, 1, 3, 7, 13],
                },
            }
        ),
        encoder=SimpleNamespace(
            layers=[
                SimpleNamespace(
                    conv=SimpleNamespace(depthwise_conv=SimpleNamespace(_right_padding=4))
                )
            ]
        ),
    )
    sc = streaming_windows(fake_ref, FrameGrid(sample_rate=16000, hop=160, multiple=16))
    assert sc is not None
    assert (sc["chunk"], sc["right"]) == (2, 8)
    # 70 left + 2 chunk + 12 right = 84 encoder frames, in mel frames
    assert (sc["window"], sc["fast_window"]) == (768, 672)
