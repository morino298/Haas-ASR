import numpy as np
import pytest
import torch
from conftest import TINY_EMBEDDER, clips, tiny_unified_model, unified_config
from conftest import hooks as _hooks
from nemo.collections.asr.models import ASRModel

import haas_asr
from haas_asr.speaker import (
    SpeakerEmbedder,
    SpeakerModulation,
    prepare_speakers,
    speaker_batches,
    use_speaker,
)
from haas_asr.unified import UnifiedTransducerModel


def test_the_state_dict_holds_the_speaker_network_under_its_released_names(model):
    keys = set(model.state_dict())
    assert "mode_tags.prednet_term" in keys
    assert {"speaker_modulation.proj.0.weight", "speaker_modulation.proj.0.bias"} <= keys
    net = {k for k in keys if k.startswith("speaker_embedder.net.")}
    assert net and net == {
        f"speaker_embedder.net.{k}" for k in model.speaker_embedder.net.state_dict()
    }
    assert _hooks(model.encoder) == 0  # nothing on the encoder outside a block


def test_a_config_without_a_streaming_window_is_refused(tokenizer_dir):
    cfg = unified_config(tokenizer_dir)
    del cfg.unified.right
    with pytest.raises(ValueError, match="`left`, `chunk` and `right`"):
        UnifiedTransducerModel(cfg=cfg)


@pytest.mark.parametrize(
    ("change", "match"),
    [
        ({"kind": "cln"}, "unsupported speaker_condition.kind"),
        ({"layers": [2]}, "out of range"),
        ({"embedding_dim": 8}, "16-d voiceprints"),
        ({"embedder": {**TINY_EMBEDDER, "pooling_func": "__class__"}}, "unknown speaker"),
        ({"embedder": {**TINY_EMBEDDER, "feat_type": "pt"}}, "unsupported speaker network"),
        ({"embedder": None}, r"needs \['embedder'\]"),
        ({"embedding_dim": None}, r"needs \['embedding_dim'\]"),
    ],
)
def test_a_bad_speaker_condition_is_refused(tokenizer_dir, change, match):
    cfg = unified_config(tokenizer_dir)
    for key, value in change.items():
        cfg.speaker_condition[key] = value
    with pytest.raises(ValueError, match=match):
        UnifiedTransducerModel(cfg=cfg)


def test_the_voiceprint_modulates_the_first_block_inside_the_block_only(model):
    audios = clips()
    plain = haas_asr.transcribe(model, audios)
    voiceprint = model.embed_speaker(audios[0])
    with model.use_speaker(voiceprint):
        conditioned = haas_asr.transcribe(model, audios)
    assert conditioned != plain
    assert _hooks(model.encoder) == 0
    assert haas_asr.transcribe(model, audios) == plain

    seen = {}

    def probe(name, layer):  # registered after the condition's hook: sees what the block gets
        return model.encoder.layers[layer].register_forward_pre_hook(
            lambda module, args, kwargs: seen.__setitem__(name, kwargs["x"].clone()),
            with_kwargs=True,
        )

    with torch.no_grad():
        feats, lengths = model.preprocessor(
            input_signal=torch.as_tensor(audios[0])[None], length=torch.tensor([len(audios[0])])
        )
        handles = [probe("plain", 0), probe("plain_1", 1)]
        model.encoder(audio_signal=feats, length=lengths)
        for h in handles:
            h.remove()
        with model.use_speaker(voiceprint):
            handles = [probe("film", 0), probe("film_1", 1)]
            model.encoder(audio_signal=feats, length=lengths)
        for h in handles:
            h.remove()
    gamma, beta = model.speaker_modulation.proj["0"](voiceprint[None]).chunk(2, dim=-1)
    x = seen["plain"]
    torch.testing.assert_close(seen["film"], x + x * gamma[:, None] + beta[:, None])
    assert not torch.allclose(seen["film_1"], seen["plain_1"])  # carried on, not re-applied


def test_voiceprints_are_checked_and_blocks_do_not_nest(model):
    audios = clips()
    v = model.embed_speaker(audios[0])
    assert v.shape == (16,) and abs(float(v.norm()) - 1.0) < 1e-5
    with pytest.raises(ValueError, match="at least 0.5 s"):
        model.embed_speaker(audios[0][:4000])
    with pytest.raises(ValueError, match="16 values"):
        with model.use_speaker(torch.zeros(8)):
            pass
    with model.use_speaker(v), pytest.raises(RuntimeError, match="do not nest"):
        with model.use_speaker(v):
            pass
    with pytest.raises(ValueError, match="voiceprints for a batch"):
        with model.use_speaker(torch.stack([v, v])), torch.no_grad():
            model(input_signal=torch.zeros(3, 16000), input_signal_length=torch.full((3,), 16000))
    for bad in (torch.stack([v, v]), torch.stack([v]), [v], [v, None], [None]):
        with pytest.raises(ValueError, match="voiceprints for 3 clips"):
            haas_asr.transcribe(model, audios, speaker=bad)
    with pytest.raises(ValueError, match="unit length"):
        haas_asr.transcribe(model, audios, speaker=[v, None, torch.zeros(16)])
    with pytest.raises(ValueError, match="16 values"):
        haas_asr.transcribe(model, audios, speaker=[v, torch.zeros(2, 16), v])
    with pytest.raises(ValueError, match="one voiceprint"):
        haas_asr.transcribe_longform(model, audios[0], speaker=torch.stack([v, v]))
    with pytest.raises(ValueError, match="one voiceprint"):
        haas_asr.transcribe_longform(model, audios[0], speaker=[v, None])
    assert _hooks(model.encoder) == 0


def test_multi_speaker_and_mixed_none_in_transcribe(model):
    from conftest import TINY_VOCABULARY

    audios = [*clips(), clips(1)[0] * 0.7]
    v0 = model.embed_speaker(audios[0])
    v1 = model.embed_speaker(audios[1])
    plain = haas_asr.transcribe(model, audios, batch_size=2)
    with_v0 = haas_asr.transcribe(model, audios, batch_size=2, speaker=v0)
    with_v1 = haas_asr.transcribe(model, audios, batch_size=2, speaker=v1)

    # Mixed [Tensor | None] across multiple batches matches per-row single-speaker / plain
    mixed = [v0, None, v1, None]
    got_mixed = haas_asr.transcribe(model, audios, batch_size=2, speaker=mixed)
    assert got_mixed == [with_v0[0], plain[1], with_v1[2], plain[3]]
    assert got_mixed != plain

    # [B, dim] tensor and sequence of tensors match
    batched = torch.stack([v0, v1, v0, v1])
    got_batched = haas_asr.transcribe(model, audios, batch_size=2, speaker=batched)
    assert got_batched == [with_v0[0], with_v1[1], with_v0[2], with_v1[3]]
    assert haas_asr.transcribe(model, audios, batch_size=2, speaker=[v0, v1, v0, v1]) == got_batched

    # All-None leaves inference unconditioned
    assert haas_asr.transcribe(model, audios, batch_size=2, speaker=[None] * len(audios)) == plain

    # Empty batch with valid speaker specifications (including inside an active use_speaker block)
    assert haas_asr.transcribe(model, [], speaker=None) == []
    assert haas_asr.transcribe(model, [], speaker=v0) == []
    assert haas_asr.transcribe(model, [], speaker=[]) == []
    assert haas_asr.transcribe(model, [], speaker=torch.empty(0, 16)) == []
    with model.use_speaker(v0):
        assert haas_asr.transcribe(model, []) == []
    with pytest.raises(ValueError, match="16 values"):
        haas_asr.transcribe(model, [], speaker=torch.empty(0, 8))
    with pytest.raises(ValueError, match="must be a tensor"):
        haas_asr.transcribe(model, audios[:2], speaker=np.array([None, None], dtype=object))

    # Vocabulary boosting + mode + mixed speakers across batches
    plain_bm = haas_asr.transcribe(
        model, audios, batch_size=2, vocabulary=TINY_VOCABULARY, mode="intended"
    )
    v0_bm = haas_asr.transcribe(
        model, audios, batch_size=2, vocabulary=TINY_VOCABULARY, mode="intended", speaker=v0
    )
    v1_bm = haas_asr.transcribe(
        model, audios, batch_size=2, vocabulary=TINY_VOCABULARY, mode="intended", speaker=v1
    )
    got_bm = haas_asr.transcribe(
        model, audios, batch_size=2, vocabulary=TINY_VOCABULARY, mode="intended", speaker=mixed
    )
    assert got_bm == [v0_bm[0], plain_bm[1], v1_bm[2], plain_bm[3]]
    assert _hooks(model.encoder) == 0


def test_speaker_batches_gives_each_batch_its_rows_and_voiceprints(model):
    assert list(speaker_batches(None, 0, 2)) == []
    assert list(speaker_batches(None, 3, 2)) == [(slice(0, 2), None), (slice(2, 3), None)]
    assert list(speaker_batches(None, 2, 8)) == [(slice(0, 2), None)]  # batch_size > count

    v0, v1 = (model.embed_speaker(a) for a in clips(2))
    assert list(speaker_batches(prepare_speakers(model, None, 3), 3, 2)) == [
        (slice(0, 2), None),
        (slice(2, 3), None),
    ]
    one = prepare_speakers(model, v0, 3)
    assert [(rows, s is one) for rows, s in speaker_batches(one, 3, 2)] == [
        (slice(0, 2), True),
        (slice(2, 3), True),
    ]
    (rows_a, a), (rows_b, b) = speaker_batches(prepare_speakers(model, [v0, v1, None], 3), 3, 2)
    assert (rows_a, rows_b) == (slice(0, 2), slice(2, 3))
    assert a.rows == 2 and a.mask is None and torch.equal(a.emb, torch.stack([v0, v1]).cpu())
    assert b.rows == 1 and b.emb is None  # an unconditioned batch


def test_unconditioned_rows_in_use_speaker_are_bit_exact(model):
    audios = clips()
    v0, v2 = model.embed_speaker(audios[0]), model.embed_speaker(audios[2])
    lens = torch.tensor([len(a) for a in audios])
    wav = torch.zeros(len(audios), int(lens.max()))
    for i, a in enumerate(audios):
        wav[i, : len(a)] = torch.as_tensor(a)
    with torch.no_grad():
        plain, _ = model(input_signal=wav, input_signal_length=lens)
        with model.use_speaker(v0):
            s0, _ = model(input_signal=wav, input_signal_length=lens)
        with model.use_speaker(v2):
            s2, _ = model(input_signal=wav, input_signal_length=lens)
        with model.use_speaker([v0, None, v2]):
            mixed, _ = model(input_signal=wav, input_signal_length=lens)
    assert torch.equal(mixed[1], plain[1])
    torch.testing.assert_close(mixed[0], s0[0], rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(mixed[2], s2[2], rtol=1e-5, atol=1e-5)
    assert _hooks(model.encoder) == 0


def test_the_package_function_enrolls_as_the_models_method(model):
    audio = clips(1)[0]
    assert torch.equal(haas_asr.embed_speaker(model, audio), model.embed_speaker(audio))


def test_a_model_without_a_speaker_condition_refuses_a_voiceprint(tokenizer_dir):
    model = tiny_unified_model(tokenizer_dir, speaker=False)
    assert model.speaker_embedder is None and not model.has_speaker_condition
    with pytest.raises(ValueError, match="no speaker condition"):
        haas_asr.transcribe(model, clips(1), speaker=torch.zeros(16))
    with pytest.raises(ValueError, match="no speaker condition"):
        haas_asr.transcribe(model, clips(2), speaker=[torch.zeros(16), None])
    plain = haas_asr.transcribe(model, clips(2))
    assert haas_asr.transcribe(model, clips(2), speaker=[None, None]) == plain
    with pytest.raises(ValueError, match="1 voiceprints for 2 clips"):
        haas_asr.transcribe(model, clips(2), speaker=[None])
    with use_speaker(torch.nn.Linear(1, 1), None):  # nothing asked: any model
        pass


def test_the_modulation_is_float32_under_autocast_and_the_input_dtype_otherwise():
    torch.manual_seed(0)
    mod = SpeakerModulation(4, 6, [0])
    x, emb = torch.randn(2, 3, 6), torch.randn(2, 4)
    want = (
        x
        + x * mod.proj["0"](emb).chunk(2, -1)[0][:, None]
        + mod.proj["0"](emb).chunk(2, -1)[1][:, None]
    )
    torch.testing.assert_close(mod(0, x, emb), want)
    assert mod(0, x.bfloat16(), emb).dtype == torch.bfloat16
    with torch.autocast("cpu", dtype=torch.bfloat16):
        out = mod(0, x.bfloat16(), emb)
    assert out.dtype == torch.float32
    # Masked row is untouched bit-for-bit (ignoring linear bias and any float32 round-trip)
    mask = torch.tensor([True, False])
    masked = mod(0, x.bfloat16(), emb, mask=mask)
    assert masked.dtype == torch.bfloat16
    assert torch.equal(masked[1], x.bfloat16()[1])
    assert torch.equal(masked[0], mod(0, x.bfloat16()[:1], emb[:1])[0])


def test_the_speaker_network_is_always_in_eval_mode():
    net = SpeakerEmbedder(TINY_EMBEDDER)
    net.train()
    assert not any(m.training for m in net.modules())
    wav = torch.randn(1, 16000)
    torch.testing.assert_close(net(wav), net(wav))


def test_a_saved_model_restores_with_its_speaker_network(model, tmp_path):
    audios = clips()
    voiceprint = model.embed_speaker(audios[0])
    want = {
        "plain": haas_asr.transcribe(model, audios),
        "intended": haas_asr.transcribe(model, audios, mode="intended"),
        "speaker": haas_asr.transcribe(model, audios, speaker=voiceprint),
    }
    path = tmp_path / "tiny.nemo"
    model.save_to(str(path))
    restored = haas_asr.load_model(path, device="cpu")
    assert type(restored) is UnifiedTransducerModel
    torch.testing.assert_close(restored.embed_speaker(audios[0]), voiceprint)
    assert haas_asr.transcribe(restored, audios) == want["plain"]
    assert haas_asr.transcribe(restored, audios, mode="intended") == want["intended"]
    assert haas_asr.transcribe(restored, audios, speaker=voiceprint) == want["speaker"]
    assert isinstance(ASRModel.restore_from(str(path), map_location="cpu"), UnifiedTransducerModel)


def test_an_enrollment_is_mono_float_audio_of_bounded_length(model):
    audio = clips(1)[0]
    want = model.embed_speaker(audio)
    as_tensor = torch.as_tensor(audio).clone().requires_grad_(True)
    torch.testing.assert_close(model.embed_speaker(as_tensor), want, rtol=0, atol=0)
    with pytest.raises(ValueError, match="mono"):
        model.embed_speaker(torch.zeros(2, 16000))
    with pytest.raises(ValueError, match="float samples"):
        model.embed_speaker(torch.zeros(16000, dtype=torch.int16).numpy())
    with pytest.raises(ValueError, match="longer than 60 s"):
        model.embed_speaker(torch.zeros(61 * 16000))


def test_a_voiceprint_must_be_unit_length(model):
    audios = clips()
    a, b = model.embed_speaker(audios[0]), model.embed_speaker(audios[1])
    for bad in (torch.zeros(16), 2 * a, 0.9 * a):
        with pytest.raises(ValueError, match="unit length"):
            with model.use_speaker(bad):
                pass
    mean = (a + b) / 2
    with model.use_speaker(mean / mean.norm()):  # an average, normalized again
        pass
    assert _hooks(model.encoder) == 0


def test_the_condition_is_removed_when_the_block_raises(model):
    v = model.embed_speaker(clips(1)[0])
    with pytest.raises(KeyError):
        with model.use_speaker(v):
            assert _hooks(model.encoder) == 1
            raise KeyError("boom")
    assert _hooks(model.encoder) == 0 and not model._speaker_active


@pytest.mark.parametrize(
    ("cast", "dtype"),
    [
        (lambda m: m.to(torch.bfloat16), torch.bfloat16),
        (lambda m: m.to("cpu", torch.bfloat16), torch.bfloat16),
        (lambda m: m.to(device="cpu", dtype=torch.float16), torch.float16),
        (lambda m: m.half(), torch.float16),
        (lambda m: m.type(torch.bfloat16), torch.bfloat16),
        (lambda m: m.to_empty(device="cpu"), torch.float32),
    ],
    ids=["to(dtype)", "to(device, dtype)", "to(device=, dtype=)", "half", "type", "to_empty"],
)
def test_every_way_to_cast_or_move_keeps_the_speaker_weights_float32(model, cast, dtype):
    cast(model)
    assert model.encoder.layers[0].feed_forward1.linear1.weight.dtype == dtype
    parts = (model.speaker_embedder, model.speaker_modulation)
    floats = {
        p.dtype for part in parts for p in part.state_dict().values() if p.is_floating_point()
    }
    assert floats == {torch.float32}


def test_a_bfloat16_model_transcribes_with_a_voiceprint(model):
    audios = clips()
    v = model.embed_speaker(audios[0])
    model.to(torch.bfloat16)
    texts = haas_asr.transcribe(model, audios, speaker=v)
    assert len(texts) == len(audios) and all(isinstance(t, str) for t in texts)
    streamed = haas_asr.transcribe_streaming(model, audios, speaker=v)
    assert len(streamed) == len(audios)
