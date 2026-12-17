"""The converter and haas-gguf against the PyTorch reference on a tiny random-weight model
built here (no model file needed).

The model has every tensor kind the converter knows, two mode tags, speaker FiLM (with
the kind left to its default), a speaker network the converter must drop, a KDA value
size that int() truncates, a SentencePiece vocabulary with byte fallback, and joint
biases that emit long label sequences with several labels per frame, so the comparison
covers the KDA state over many labels, ``max_symbols`` and the detokenizer's byte pieces.
The converter tests always run; the runtime tests need ``HAAS_GGUF_BIN`` (the built
binary) and run on the CPU and, where available, Metal.
"""

import itertools
import os
import struct
import subprocess
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from conftest import unit_voiceprint
from ondevice_helpers import (
    CLIP_SECONDS,
    MAX_SYMBOLS,
    RATE,
    SPK,
    TAGS,
    chirp,
    config,
    needs_bin,
    read_dumps,
    reference_run,
    run_gguf,
    tokenizer,
    weights,
    write_nemo,
)

sf = pytest.importorskip("soundfile")
gguf = pytest.importorskip("gguf")
spm = pytest.importorskip("sentencepiece")
pytest.importorskip("nemo.collections.asr")

from omegaconf import OmegaConf  # noqa: E402

from ondevice.common.runtime import UNIT_TOLERANCE  # noqa: E402
from ondevice.gguf.convert import convert  # noqa: E402
from ondevice.reference.model import RefModel  # noqa: E402
from ondevice.reference.nemo_file import read_nemo  # noqa: E402


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    d = tmp_path_factory.mktemp("tiny")
    tok = tokenizer()
    vocab_size = spm.SentencePieceProcessor(model_proto=tok).get_piece_size()
    cfg = config(vocab_size)
    sd = weights(cfg, vocab_size)
    nemo = write_nemo(d / "tiny.nemo", cfg, sd, tok)
    model = d / "tiny-f32.gguf"
    convert(nemo, model, "f32")
    voiceprint = unit_voiceprint(2, SPK).numpy()
    (d / "voiceprint.f32").write_bytes(voiceprint.tobytes())
    clips = []
    for i, seconds in enumerate(CLIP_SECONDS):
        clips.append((d / f"clip{i}.wav", chirp(seconds, seed=i)))
        sf.write(clips[-1][0], clips[-1][1], RATE, subtype="FLOAT")
    return SimpleNamespace(
        dir=d,
        cfg=cfg,
        sd=sd,
        tok=tok,
        nemo=nemo,
        model=model,
        ref=RefModel(read_nemo(nemo)),
        voiceprint=voiceprint,
        clips=clips,
    )


# ---------------------------------------------------------------------- converter
def test_converter_keeps_every_tensor_and_drops_the_speaker_network(tiny):
    reader = gguf.GGUFReader(str(tiny.model))
    names = {t.name for t in reader.tensors}
    expected = {
        k for k in tiny.sd if not k.startswith("speaker_embedder.") and ".conv.batch_norm." not in k
    }
    assert names == expected
    fields = reader.fields
    assert fields["haas.speaker.kind"].contents() == "film"  # written although left out
    assert fields["haas.modes.tags"].contents() == TAGS
    assert fields["haas.decoding.max_symbols"].contents() == MAX_SYMBOLS
    assert fields["general.name"].contents() == "tiny-f32"


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda cfg, sd: sd.__setitem__("encoder.extra.weight", torch.zeros(2)), "unknown"),
        (lambda cfg, sd: cfg.encoder.__setattr__("reduction", "striding"), "reduction"),
        (lambda cfg, sd: cfg.decoder.__setattr__("normalization_mode", "layer"), "normalization"),
    ],
)
def test_converter_refuses_what_the_runtime_cannot_run(tiny, tmp_path, change, message):
    cfg, sd = OmegaConf.create(OmegaConf.to_container(tiny.cfg)), dict(tiny.sd)
    change(cfg, sd)
    nemo = write_nemo(tmp_path / "changed.nemo", cfg, sd, tiny.tok)
    with pytest.raises(ValueError, match=message):
        convert(nemo, tmp_path / "changed.gguf", "f32")


# ---------------------------------------------------------------------- reference
def test_the_model_exercises_the_decoding_paths(tiny):
    """Long label sequences with blanks, duration 0, byte pieces, and frames where
    max_symbols forces time on."""
    ref = tiny.ref
    v = ref.blank_id
    _, enc, ids, logits = reference_run(ref, tiny.clips[-1][1], None, None)
    assert len(ids) >= 60
    assert any(ref.sp.is_byte(i) for i in ids)
    assert (logits[:, : v + 1].argmax(1) == v).any()  # blank steps
    assert (logits[:, v + 1 :].argmax(1) == 0).sum() >= 10  # labels at one frame
    ref.max_symbols = 10  # a looser limit (None could loop: nothing forces time on)
    try:
        assert ref.decode(enc) != ids
    finally:
        ref.max_symbols = MAX_SYMBOLS


def test_reference_refuses_bad_voiceprints(tiny):
    e = tiny.voiceprint
    tiny.ref.film(e * np.float32(1 + UNIT_TOLERANCE / 2))  # near unit: accepted
    for bad in (2 * e, np.full_like(e, np.nan)):
        with pytest.raises(ValueError, match="unit length"):
            tiny.ref.film(bad)


# ---------------------------------------------------------------------- runtime
@needs_bin
@pytest.mark.parametrize("backend", ["cpu", "metal"])
def test_runtime_matches_reference(tiny, tmp_path, backend):
    combos = itertools.product([None, *TAGS], [False, True], range(len(tiny.clips)))
    for mode, with_voiceprint, i in combos:
        wav, audio = tiny.clips[i]
        voiceprint = tiny.voiceprint if with_voiceprint else None
        args = ["-f", wav, "--backend", backend, "--dump", tmp_path]
        args += ["--mode", mode] if mode else []
        args += ["--speaker", tiny.dir / "voiceprint.f32"] if with_voiceprint else []
        out = run_gguf(tiny.model, *args)
        case = f"{backend} mode={mode} voiceprint={with_voiceprint} clip={i}"
        assert out.returncode == 0, (case, out.stderr)

        mel, enc, ids, logits = reference_run(tiny.ref, audio, mode, voiceprint)
        dump = read_dumps(tmp_path, wav.stem)
        np.testing.assert_allclose(dump["mel"], mel.T.numpy(), atol=1e-3, err_msg=case)
        np.testing.assert_allclose(dump["encoded"], enc.numpy(), atol=1e-3, err_msg=case)
        assert dump["tokens"].tolist() == ids, case
        np.testing.assert_allclose(dump["logits"], logits, rtol=1e-4, atol=1e-3, err_msg=case)
        # One file: stdout is the text and a newline (bytes: the text may hold \r or \t).
        assert out.stdout.decode("utf-8")[:-1] == tiny.ref.detokenize(ids), case


@needs_bin
def test_runtime_refuses_bad_voiceprints(tiny, tmp_path):
    wav = tiny.clips[0][0]
    e = tiny.voiceprint
    for name, values, message in [
        ("near", e * np.float32(1 + UNIT_TOLERANCE / 2), None),
        ("long", 2 * e, "unit length"),
        ("nan", np.full_like(e, np.nan), "unit length"),
        ("short", e[:-1], f"has {SPK} values"),
    ]:
        path = tmp_path / f"{name}.f32"
        path.write_bytes(values.astype("<f4").tobytes())
        out = run_gguf(tiny.model, "-f", wav, "--backend", "cpu", "--speaker", path)
        assert (out.returncode == 0) == (message is None), (name, out.stderr)
        assert (message or "") in out.stderr, (name, out.stderr)


@needs_bin
@pytest.mark.parametrize("backend", ["cpu", "metal"])
def test_runtime_streaming_and_vocab(tiny, backend):
    wav = tiny.clips[1][0]
    out_stream = run_gguf(tiny.model, "-f", wav, "--backend", backend, "--stream")
    assert out_stream.returncode == 0, out_stream.stderr
    assert "streaming" in out_stream.stderr

    # Custom vocabulary works both offline and streaming.
    for extra in ([], ["--stream"]):
        out_vocab = run_gguf(
            tiny.model, "-f", wav, "--backend", backend, "--word", "Haas=ハース", *extra
        )
        assert out_vocab.returncode == 0, out_vocab.stderr

    # Long-form chunking works cleanly when chunk-seconds is smaller than the clip.
    out_long = run_gguf(
        tiny.model, "-f", tiny.clips[-1][0], "--backend", backend, "--chunk-seconds", "5"
    )
    assert out_long.returncode == 0, out_long.stderr

    # Cached encoder graph must return identical results across repeated runs (regression test
    # for ggml graph allocator reusing static input buffers on CPU).
    out_r1 = run_gguf(tiny.model, "-f", wav, "--backend", backend, "--repeat", "1")
    out_r2 = run_gguf(tiny.model, "-f", wav, "--backend", backend, "--repeat", "2")
    assert out_r1.returncode == 0 and out_r2.returncode == 0
    assert out_r1.stdout == out_r2.stdout, (backend, out_r1.stdout, out_r2.stdout)

    vp = tiny.clips[0][0].parent / "vp.f32"
    vp.write_bytes(tiny.voiceprint.astype("<f4").tobytes())
    out_s1 = run_gguf(tiny.model, "-f", wav, "--backend", backend, "--speaker", vp, "--repeat", "1")
    out_s2 = run_gguf(tiny.model, "-f", wav, "--backend", backend, "--speaker", vp, "--repeat", "2")
    assert out_s1.returncode == 0 and out_s2.returncode == 0
    assert out_s1.stdout == out_s2.stdout, (backend, out_s1.stdout, out_s2.stdout)


@needs_bin
@pytest.mark.parametrize(
    ("args", "message"),
    [
        (["--threads", "0"], "--threads must be at least 1"),
        (["--threads", "x"], "--threads needs an integer"),
        (["--repeat", "2.5"], "--repeat needs an integer"),
        (["--alpha", "0"], "--alpha must be at least"),
        (["--alpha", "-1"], "--alpha must be at least"),
        (["--alpha", "nan"], "--alpha needs a number"),
        (["--dump", "no-such-directory"], "no such directory"),
        (["--stream", "--right", "2147483647"], "must be at most 4096"),
        (["--stream", "--chunk", "4097"], "must be at most 4096"),
        (["--stream", "--right", "5"], "outside trained range"),
        (["--stream", "--chunk", "3"], "--chunk must be 1 or 2"),
    ],
)
def test_runtime_refuses_bad_options(tiny, args, message):
    out = run_gguf(tiny.model, "-f", tiny.clips[0][0], "--backend", "cpu", *args)
    assert out.returncode != 0 and message in out.stderr


def rewrite_gguf(src: Path, dst: Path, fields=None, tensors=None, drop=(), extra=None) -> Path:
    """Copy the F32 model file `src` to `dst` with the metadata values of `fields` and the
    arrays of `tensors` put in place of its own (stored in each array's own type), without
    the keys of `drop`, and with the tensors of `extra` added."""
    fields, tensors = fields or {}, tensors or {}
    reader = gguf.GGUFReader(str(src))
    writer = gguf.GGUFWriter(str(dst), "haas")
    for key, field in reader.fields.items():
        if key.startswith("GGUF.") or key == "general.architecture" or key in drop:
            continue
        kind = field.types[0]
        sub_type = field.types[-1] if kind == gguf.GGUFValueType.ARRAY else None
        writer.add_key_value(key, fields.get(key, field.contents()), kind, sub_type=sub_type)
    for tensor in reader.tensors:
        assert tensor.tensor_type == gguf.GGMLQuantizationType.F32
        writer.add_tensor(tensor.name, np.array(tensors.get(tensor.name, tensor.data)))
    for name, data in (extra or {}).items():
        writer.add_tensor(name, np.array(data))
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    return dst


def _tensor(tiny, name: str) -> np.ndarray:
    reader = gguf.GGUFReader(str(tiny.model))
    return np.array(next(t.data for t in reader.tensors if t.name == name))


def _with_byte_piece_renamed(tiny) -> dict:
    reader = gguf.GGUFReader(str(tiny.model))
    pieces = reader.fields["tokenizer.ggml.tokens"].contents()
    types = reader.fields["tokenizer.ggml.token_type"].contents()
    pieces[types.index(gguf.TokenType.BYTE)] = "<0x>"
    return {"fields": {"tokenizer.ggml.tokens": pieces}}


def _padded(tiny, name: str, axis: int) -> dict:
    """`name` with one more entry along `axis`."""
    data = _tensor(tiny, name)
    return {"tensors": {name: np.concatenate([data, data.take([0], axis)], axis)}}


def _stored_as(tiny, name: str, dtype) -> dict:
    """`name` stored in another type."""
    return {"tensors": {name: _tensor(tiny, name).astype(dtype)}}


@needs_bin
@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda t: _stored_as(t, "joint.enc.bias", np.int32), "joint.enc.bias is stored as i32"),
        (lambda t: _stored_as(t, "joint.enc.weight", np.float64), "is stored as f64"),
        (
            lambda t: _stored_as(t, "encoder.layers.0.feed_forward1.linear1.weight", np.int16),
            "is stored as i16",
        ),
        (
            lambda t: _stored_as(t, "encoder.layers.0.self_attn.linear_q.weight", np.int32),
            "is stored as i32",
        ),
        (lambda t: _stored_as(t, "encoder.layers.1.norm_out.weight", np.float64), "expected f32"),
        (
            lambda t: _stored_as(t, "encoder.layers.0.conv.depthwise_conv.weight", np.float16),
            "is stored as f16, expected f32",
        ),
        (lambda t: _stored_as(t, "encoder.pre_encode.conv.0.weight", np.float16), "expected f32"),
        (lambda t: _stored_as(t, "encoder.layers.0.self_attn.pos_bias_u", np.int8), "expected f32"),
        (lambda t: _stored_as(t, "joint.pred.weight", np.int32), "is stored as i32"),
        (lambda t: _stored_as(t, "joint.joint_net.2.bias", np.float64), "expected f32, f16"),
        (lambda t: _stored_as(t, "preprocessor.featurizer.window", np.int8), "is stored as i8"),
        (lambda t: {"fields": {"haas.unified.chunks": [1, 2, 5000]}}, "haas.unified.chunks must"),
        (
            lambda t: {"fields": {"haas.unified.rights": [0, 2, 1 << 30]}},
            "haas.unified.rights must",
        ),
        (lambda t: {"fields": {"haas.encoder.n_layers": 257}}, "haas.encoder.n_layers must be"),
        (lambda t: {"fields": {"haas.unified.left": 5000}}, "haas.unified.left must be"),
        (lambda t: {"fields": {"haas.unified.right": 5000}}, "haas.unified.right must be"),
        (lambda t: _padded(t, "joint.enc.weight", 0), "joint.enc.weight has shape"),
        (lambda t: _padded(t, "joint.enc.weight", 1), "joint.enc.weight has shape"),
        (lambda t: _padded(t, "joint.enc.bias", 0), "joint.enc.bias has shape"),
        (lambda t: _padded(t, "encoder.pre_encode.out.weight", 1), "has shape"),
        (lambda t: _padded(t, "encoder.pre_encode.conv.2.weight", 0), "has shape"),
        (lambda t: _padded(t, "encoder.layers.1.feed_forward1.linear1.bias", 0), "has shape"),
        (lambda t: _padded(t, "encoder.layers.0.self_attn.linear_out.weight", 1), "has shape"),
        (lambda t: _padded(t, "encoder.layers.0.self_attn.linear_k.weight", 0), "has shape"),
        (lambda t: _padded(t, "encoder.layers.0.self_attn.pos_bias_u", 1), "has shape"),
        (lambda t: _padded(t, "encoder.layers.1.norm_out.weight", 0), "has shape"),
        (lambda t: _padded(t, "joint.joint_net.2.bias", 0), "values, expected"),
        (lambda t: {"fields": {"haas.encoder.d_model": 1 << 20}}, "haas.encoder.d_model must be"),
        (lambda t: {"fields": {"haas.encoder.ff_expansion_factor": 1 << 16}}, "has shape"),
        (lambda t: {"fields": {"haas.prednet.kda_num_heads": 1 << 16}}, "values, expected"),
        (
            lambda t: {
                "fields": {
                    "haas.prednet.kda_num_heads": 1 << 16,
                    "haas.prednet.kda_head_dim": 1 << 15,
                }
            },
            "out of range",
        ),
        (lambda t: {"fields": {"haas.prednet.kda_expand_v": 1e30}}, "kda_expand_v must be"),
        (lambda t: {"fields": {"haas.vocab_size": (1 << 31) - 1}}, "haas.vocab_size must be"),
        (lambda t: {"fields": {"haas.blank_id": 7}}, "haas.blank_id must equal"),
        (lambda t: {"fields": {"haas.decoding.durations": [0, 1, 2, 3, 1 << 30]}}, "TDT duration"),
        (lambda t: {"fields": {"haas.decoding.durations": [0, 1, -2, 3, 4]}}, "TDT duration"),
        (lambda t: {"fields": {"haas.unified.left": -1}}, "haas.unified.left must be"),
        (lambda t: {"drop": ["haas.unified.left"]}, "haas.unified.left"),
        (lambda t: {"drop": ["haas.unified.right"]}, "haas.unified.right"),
        (lambda t: {"drop": ["haas.decoding.max_symbols"]}, "haas.decoding.max_symbols"),
        (_with_byte_piece_renamed, "is not written <0xNN>"),
    ],
)
def test_runtime_refuses_malformed_model_files(tiny, tmp_path, change, message):
    """A file whose metadata and tensors disagree, or whose sizes are out of range, is
    refused with an error when it is loaded: no crash, and nothing is read out of bounds."""
    model = rewrite_gguf(tiny.model, tmp_path / "changed.gguf", **change(tiny))
    out = run_gguf(model, "-f", tiny.clips[0][0], "--backend", "cpu")
    assert out.returncode == 1 and message in out.stderr, out.stderr


@needs_bin
@pytest.mark.parametrize(
    ("keep", "message"),
    [
        (0.999, "truncated GGUF file: tensor"),
        (0.5, "truncated GGUF file: tensor"),
        (0.05, "cannot read GGUF file"),  # cut inside the metadata
    ],
)
def test_runtime_refuses_a_truncated_model_file(tiny, tmp_path, keep, message):
    """A file that declares more tensor data than it holds is refused before any weight
    is read or allocated."""
    data = tiny.model.read_bytes()
    model = tmp_path / "truncated.gguf"
    model.write_bytes(data[: int(len(data) * keep)])
    out = run_gguf(model, "-f", tiny.clips[0][0], "--backend", "cpu")
    assert out.returncode == 1 and message in out.stderr, out.stderr


@needs_bin
def test_runtime_runs_matrices_stored_as_f16(tiny, tmp_path):
    """The matrix types the converter writes are accepted, also in a file rewritten here."""
    names = ["joint.enc.weight", "encoder.layers.0.feed_forward1.linear1.weight"]
    tensors = {name: _tensor(tiny, name).astype(np.float16) for name in names}
    model = rewrite_gguf(tiny.model, tmp_path / "f16.gguf", tensors=tensors)
    out = run_gguf(model, "-f", tiny.clips[0][0], "--backend", "cpu")
    assert out.returncode == 0, out.stderr


@needs_bin
def test_runtime_runs_an_encoder_with_many_layers(tiny, tmp_path):
    """The graph has room for an encoder much deeper than the released models, offline and
    in streaming with the convolution correction (right context 0)."""
    n_layers = 100
    reader = gguf.GGUFReader(str(tiny.model))
    last = "encoder.layers.1."
    extra = {
        f"encoder.layers.{i}.{t.name[len(last) :]}": np.array(t.data)
        for t in reader.tensors
        if t.name.startswith(last)
        for i in range(2, n_layers)
    }
    model = rewrite_gguf(
        tiny.model, tmp_path / "deep.gguf", fields={"haas.encoder.n_layers": n_layers}, extra=extra
    )
    for args in ([], ["--stream", "--right", "0"]):
        out = run_gguf(model, "-f", tiny.clips[0][0], "--backend", "cpu", *args)
        assert out.returncode == 0, (args, out.stderr)


@needs_bin
def test_runtime_runs_a_model_with_convolution_kernel_one(tiny, tmp_path):
    """The converter stores a depthwise kernel of size 1 as a matrix; the runtime takes it."""
    cfg = OmegaConf.create(OmegaConf.to_container(tiny.cfg))
    cfg.encoder.conv_kernel_size = 1
    vocab_size = int(cfg.decoder.vocab_size)
    nemo = write_nemo(tmp_path / "k1.nemo", cfg, weights(cfg, vocab_size), tiny.tok)
    model = tmp_path / "k1-f32.gguf"
    convert(nemo, model, "f32")
    wav, audio = tiny.clips[1]
    out = run_gguf(model, "-f", wav, "--backend", "cpu", "--dump", tmp_path)
    assert out.returncode == 0, out.stderr
    ref = RefModel(read_nemo(nemo))
    _, enc, ids, _ = reference_run(ref, audio, None, None)
    dump = read_dumps(tmp_path, wav.stem)
    np.testing.assert_allclose(dump["encoded"], enc.numpy(), atol=1e-3)
    assert dump["tokens"].tolist() == ids


def _frames(audio: np.ndarray, size: int) -> bytes:
    """`audio` as --stream-stdin input: frames of `size` samples, each after its count."""
    pieces = [audio[i : i + size].astype("<f4") for i in range(0, audio.size, size)]
    return b"".join(struct.pack("<I", p.size) + p.tobytes() for p in pieces)


@needs_bin
@pytest.mark.parametrize("words", [[], ["--word", "Haas=ハース", "--word", "the"]])
def test_stream_stdin_matches_stream(tiny, words):
    """Audio pushed in frames of any size gives the transcript of --stream on the file,
    whether the input ends with an empty frame or just ends."""
    wav, audio = tiny.clips[1]
    common = ["--backend", "cpu", "--threads", "2", *words]
    whole = run_gguf(tiny.model, "-f", wav, "--stream", *common)
    assert whole.returncode == 0, whole.stderr
    # One file: the text and a newline; --stream-stdin prints line breaks in it as spaces.
    expected = whole.stdout[:-1].replace(b"\n", b" ").replace(b"\r", b" ")
    assert expected.strip()
    for size in (800, 4000, 12345, audio.size):
        for end in (struct.pack("<I", 0), b""):
            data = _frames(audio, size) + end
            out = run_gguf(tiny.model, "--stream-stdin", *common, stdin=data)
            assert out.returncode == 0, (size, out.stderr)
            lines = out.stdout.split(b"\n")
            n_frames = -(-audio.size // size)
            # READY, one line per frame, the final line, and the last newline.
            assert lines[0] == b"READY" and len(lines) == n_frames + 3, (size, len(lines))
            assert lines[-2] == expected, (size, end)


@needs_bin
@pytest.mark.parametrize(
    ("data", "message"),
    [
        (struct.pack("<I", 60 * RATE + 1), "frame exceeds 60 s limit"),
        (struct.pack("<I", 100) + bytes(40), "truncated PCM frame"),
        (struct.pack("<I", 100) + bytes(399), "truncated PCM frame"),
        (b"\x01", "truncated frame count"),
        (struct.pack("<I", 4) + bytes(16) + b"\x01\x02\x03", "truncated frame count"),
    ],
)
def test_stream_stdin_refuses_malformed_input(tiny, data, message):
    out = run_gguf(tiny.model, "--backend", "cpu", "--stream-stdin", stdin=data)
    assert out.returncode == 1 and message in out.stderr, out.stderr
    assert out.stdout.startswith(b"READY\n")


def _talk() -> np.ndarray:
    """Two phrases, each followed by a pause."""
    pause = np.zeros(RATE, dtype=np.float32)
    return np.concatenate([chirp(1.5, seed=0), pause, chirp(2.0, seed=1), pause])


def _live_reference(tiny, tmp_path, audio, method: str, args) -> bytes:
    """The final --live-stdin text: ondevice.common.live's phrases of `audio`, each
    transcribed from a file (with --stream for the stream method)."""
    from ondevice.common import live

    segmenter = live.PhraseSegmenter(live.PhraseConfig().for_method(method))
    frame = int(live.FRAME_SECONDS * RATE)
    phrases = []
    for start in range(0, audio.size, frame):
        segmenter.push(audio[start : start + frame])
        if segmenter.ended():
            phrases.append(segmenter.take_phrase())
    while segmenter.has_speech():
        phrases.append(segmenter.take_phrase())
    assert len(phrases) == 2
    text = b""
    for i, phrase in enumerate(phrases):
        wav = tmp_path / f"phrase{i}.wav"
        sf.write(wav, phrase.audio, RATE, subtype="FLOAT")
        out = run_gguf(tiny.model, "-f", wav, *(["--stream"] if method == "stream" else []), *args)
        assert out.returncode == 0, out.stderr
        text += out.stdout[:-1]
    return text.replace(b"\n", b" ").replace(b"\r", b" ").replace(b"\t", b" ")


@needs_bin
@pytest.mark.parametrize("method", ["stream", "draft"])
def test_live_stdin_commits_phrases(tiny, tmp_path, method):
    """--live-stdin splits the input into the phrases of ondevice.common.live and commits
    each phrase's transcript; the draft method shows drafts on the way."""
    audio = _talk()
    common = ["--backend", "cpu", "--threads", "2", "--word", "Haas=ハース"]
    expected = _live_reference(tiny, tmp_path, audio, method, common)
    assert expected.strip()
    size = 4000
    data = _frames(audio, size) + struct.pack("<I", 0)
    out = run_gguf(tiny.model, "--live-stdin", "--method", method, *common, stdin=data)
    assert out.returncode == 0, out.stderr
    assert "live: audio 5.50 s" in out.stderr
    lines = out.stdout.split(b"\n")
    # READY, one line per frame, the final line, and the last newline.
    assert lines[0] == b"READY" and len(lines) == -(-audio.size // size) + 3
    shown = [line.split(b"\t") for line in lines[1:-2]]
    assert all(len(parts) == 2 for parts in shown)
    committed = [c for c, _ in shown]
    assert all(b.startswith(a) for a, b in itertools.pairwise([*committed, lines[-2]]))
    assert lines[-2] == expected
    drafts = [d for _, d in shown]
    assert any(drafts) if method == "draft" else not any(drafts)


@needs_bin
def test_live_stdin_drafts_on_a_model_without_streaming(tiny, tmp_path):
    reader = gguf.GGUFReader(str(tiny.model))
    unified = {key for key in reader.fields if key.startswith("haas.unified.")}
    model = rewrite_gguf(tiny.model, tmp_path / "offline.gguf", drop=unified)
    data = _frames(_talk(), 8000)
    out = run_gguf(model, "--backend", "cpu", "--live-stdin", stdin=data)
    assert out.returncode == 1 and "use --method draft" in out.stderr, out.stderr
    out = run_gguf(model, "--backend", "cpu", "--live-stdin", "--method", "draft", stdin=data)
    assert out.returncode == 0, out.stderr
    assert out.stdout.split(b"\n")[-2].strip()


@needs_bin
@pytest.mark.parametrize(
    ("args", "message"),
    [
        (["--live-stdin", "--method", "offline"], "one of stream, draft"),
        (["--live-stdin", "--stream"], "cannot be combined"),
        (["--live-stdin", "--method", "draft", "--chunk", "2"], "are for --method stream"),
        (["--live-stdin", "--pause", "0"], "--pause must be at least"),
        (["--live-stdin", "--max-phrase", "0.5"], "--max-phrase must be at least"),
        (["--live-stdin", "-f", "x.wav"], "it takes no files"),
        (["--live-stdin", "x.wav"], "it takes no files"),
        (["--live-stdin", "--warmup", "1"], "--warmup and --repeat are for files"),
        (["--live-stdin", "--repeat", "2"], "--warmup and --repeat are for files"),
        (["-f", "x.wav", "--pause", "1"], "are for --live-stdin"),
        (["-f", "x.wav", "--method", "draft"], "are for --live-stdin"),
    ],
)
def test_live_stdin_refuses_bad_options(tiny, args, message):
    out = run_gguf(tiny.model, "--backend", "cpu", *args, stdin=b"")
    assert out.returncode != 0 and message in out.stderr, out.stderr


@needs_bin
def test_rewriting_a_model_file_keeps_its_output(tiny, tmp_path):
    """The copy the malformed-file test starts from decodes as the original does."""
    model = rewrite_gguf(tiny.model, tmp_path / "copy.gguf")
    args = ["-f", tiny.clips[1][0], "--backend", "cpu"]
    original, copy = run_gguf(tiny.model, *args), run_gguf(model, *args)
    assert original.returncode == 0 and copy.returncode == 0, copy.stderr
    assert copy.stdout == original.stdout and original.stdout.strip()


@needs_bin
def test_runtime_stops_decoding_that_never_advances(tiny, tmp_path):
    """Without a limit on labels per frame, a model that always picks a label with
    duration 0 would decode forever; the runtime stops with an error instead."""
    bias = _tensor(tiny, "joint.joint_net.2.bias")
    blank = tiny.ref.blank_id
    bias[blank], bias[blank + 1] = -1e4, 1e4  # never blank, always duration 0
    model = rewrite_gguf(
        tiny.model,
        tmp_path / "stuck.gguf",
        fields={"haas.decoding.max_symbols": 0},
        tensors={"joint.joint_net.2.bias": bias},
    )
    out = run_gguf(model, "-f", tiny.clips[0][0], "--backend", "cpu")
    assert out.returncode == 1 and "decoding does not advance" in out.stderr, out.stderr


@needs_bin
@pytest.mark.parametrize("name", ["test_gguf_boosting", "test_gguf_files"])
def test_cpp_unit_tests(name):
    binary = Path(os.environ["HAAS_GGUF_BIN"])
    test_bin = binary.with_name(name + binary.suffix)  # ".exe" on Windows
    if not test_bin.exists():
        pytest.skip(f"{test_bin} not built")
    out = subprocess.run([str(test_bin)], capture_output=True, text=True, check=False)
    assert out.returncode == 0, out.stderr + out.stdout


@needs_bin
def test_runtime_refuses_two_dumps_with_one_name(tiny, tmp_path):
    other = tmp_path / "copy" / tiny.clips[0][0].name
    other.parent.mkdir()
    other.write_bytes(tiny.clips[0][0].read_bytes())
    out = run_gguf(tiny.model, "-f", tiny.clips[0][0], "-f", other, "--dump", tmp_path)
    assert out.returncode != 0 and "would overwrite" in out.stderr
