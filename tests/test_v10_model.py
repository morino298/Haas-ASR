"""Haas-ja-v1.0's kind of model, NeMo's plain TDT model (no modes, streaming or speaker
condition), through every entry point of haas_asr: what it has works, and what only
Haas-ja-v1.5 has (modes, streaming, following a speaker) is refused with a ValueError
that names it, before the model runs and without changing its decoding."""

import numpy as np
import pytest
from conftest import TINY_VOCABULARY as WORDS
from conftest import clips, fast_on_cpu, hooks, tiny_modes_model, tiny_v10_model, unit_voiceprint
from omegaconf import OmegaConf

import haas_asr


@pytest.fixture
def v10(tokenizer_dir, restore_nemo):
    """The model, and the fast engine on it (on the CPU)."""
    model = tiny_v10_model(tokenizer_dir)
    return model, fast_on_cpu(model)


def test_transcription_long_form_vocabulary_and_the_fast_engine_work(v10):
    model, fast = v10
    audios = [*clips(), np.zeros(0, np.float32)]
    plain = fast(audios)
    assert any(plain)
    assert plain == haas_asr.transcribe(model, audios, batch_size=4)
    for kwargs in ({"vocabulary": WORDS}, {"vocabulary": WORDS, "guard": False}):
        got = fast(audios, **kwargs)
        assert got == haas_asr.transcribe(model, audios, batch_size=4, **kwargs), kwargs
    one = audios[0]
    assert haas_asr.transcribe_longform(model, one) == haas_asr.transcribe(model, [one])[0]


MODE, SPEAKER, STREAM = "no modes", "cannot follow a speaker", "trained for streaming"
V15_ONLY = {
    "transcribe, mode": (lambda m, f, a, v: haas_asr.transcribe(m, a, mode="intended"), MODE),
    "transcribe, speaker": (lambda m, f, a, v: haas_asr.transcribe(m, a, speaker=v), SPEAKER),
    "transcribe, words and mode": (
        lambda m, f, a, v: haas_asr.transcribe(m, a, vocabulary=WORDS, mode="intended"),
        MODE,
    ),
    "transcribe, words and speaker": (
        lambda m, f, a, v: haas_asr.transcribe(m, a, vocabulary=WORDS, speaker=v),
        SPEAKER,
    ),
    "long-form, mode": (
        lambda m, f, a, v: haas_asr.transcribe_longform(m, a[0], mode="intended"),
        MODE,
    ),
    "long-form, speaker": (
        lambda m, f, a, v: haas_asr.transcribe_longform(m, a[0], speaker=v),
        SPEAKER,
    ),
    "fast, mode": (lambda m, f, a, v: f(a, mode="intended"), MODE),
    "fast, speaker": (lambda m, f, a, v: f(a, speaker=v), SPEAKER),
    "fast, words and mode": (lambda m, f, a, v: f(a, vocabulary=WORDS, mode="intended"), MODE),
    "enrollment": (lambda m, f, a, v: haas_asr.embed_speaker(m, a[0]), SPEAKER),
    "streaming": (lambda m, f, a, v: haas_asr.transcribe_streaming(m, a), STREAM),
    "stream session": (lambda m, f, a, v: haas_asr.StreamSession(m), STREAM),
}


@pytest.mark.parametrize("name", V15_ONLY)
def test_what_only_v1_5_has_is_refused_before_any_work(name, v10):
    call, match = V15_ONLY[name]
    model, fast = v10
    before = (hooks(model), model.decoding, OmegaConf.to_container(model.cfg.decoding))

    def no_work(*args, **kwargs):
        raise AssertionError("the model ran")

    model.forward = no_work
    with pytest.raises(ValueError, match=match) as refused:
        call(model, fast, clips(), unit_voiceprint())
    assert "Haas-ja-v1.5" in str(refused.value)  # says which model has it
    # no hook added, and no vocabulary decoding switched in
    after = (hooks(model), model.decoding, OmegaConf.to_container(model.cfg.decoding))
    assert after[0] == before[0] and after[1] is before[1] and after[2] == before[2]


def test_a_model_with_modes_only_transcribes_in_a_mode(tokenizer_dir):
    """Its refusals of a speaker and streaming are V15_ONLY's: the same checks."""
    model = tiny_modes_model(tokenizer_dir)
    audios = clips()
    intended = haas_asr.transcribe(model, audios, mode="intended")
    assert intended != haas_asr.transcribe(model, audios) and model.mode == "verbatim"
