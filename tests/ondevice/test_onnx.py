"""Tests for ondevice/onnx/: converter (fp32/fp16/int8 + shared external weights),
native folded-KDA and pure-ORT decoders, modes, speaker FiLM, custom vocabulary,
long-form chunking, and buffered streaming (with and without DCC).
"""

from __future__ import annotations

import numpy as np
import pytest
from conftest import unit_voiceprint
from ondevice_helpers import RATE, SPK, TAGS, chirp, config, tokenizer, weights, write_nemo

onnx = pytest.importorskip("onnx")
ort = pytest.importorskip("onnxruntime")
pytest.importorskip("nemo.collections.asr")

import ondevice.onnx.run as run_module  # noqa: E402
from ondevice.onnx.boosting import (  # noqa: E402
    BoostingTree,
    StreamGuard,
    TextEncoder,
    Vocabulary,
    guarded,
    has_speech,
)
from ondevice.onnx.convert import convert  # noqa: E402
from ondevice.onnx.run import OnnxTranscriber  # noqa: E402
from ondevice.reference.model import RefModel  # noqa: E402
from ondevice.reference.nemo_file import read_nemo  # noqa: E402


@pytest.fixture(scope="module")
def tiny_onnx(tmp_path_factory):
    import sentencepiece as spm

    d = tmp_path_factory.mktemp("tiny_onnx")
    tok = tokenizer()
    vocab_size = spm.SentencePieceProcessor(model_proto=tok).get_piece_size()
    cfg = config(vocab_size)
    del cfg["speaker_condition"]["embedder"]
    sd = {
        k: v for k, v in weights(cfg, vocab_size).items() if not k.startswith("speaker_embedder.")
    }
    nemo = write_nemo(d / "tiny.nemo", cfg, sd, tok)
    ref = RefModel(read_nemo(nemo))
    dirs = convert(ref, "tiny", d / "out", precisions=["fp32", "fp16", "int8"], overwrite=True)
    vp = unit_voiceprint(2, SPK).numpy()
    audio = chirp(3.1, seed=1)
    return {
        "dir": d,
        "cfg": cfg,
        "sd": sd,
        "tok": tok,
        "ref": ref,
        "fp32": dirs[0],
        "fp16": dirs[1],
        "int8": dirs[2],
        "vp": vp,
        "audio": audio,
    }


def test_converter_deduplicates_weights_and_writes_assets(tiny_onnx):
    for key in ("fp32", "fp16", "int8"):
        out = tiny_onnx[key]
        for fname in (
            "encoder.onnx",
            "encoder_stream.onnx",
            "encoder_stream_fast.onnx",
            "encoder_weights.bin",
            "decoder.bin",
            "decoder_step.onnx",
            "decoder_joint.onnx",
            "config.json",
            "vocab.json",
            "tokenizer.json",
            "mel_window.f32",
            "mel_filterbank.f32",
        ):
            assert (out / fname).is_file(), (key, fname)
    # FP16 and INT8 shared weight files must be strictly smaller than FP32, and large
    # Constant tensors (like RelPositionalEncoding) must be externalized out of .onnx graphs.
    s32 = (tiny_onnx["fp32"] / "encoder_weights.bin").stat().st_size
    s16 = (tiny_onnx["fp16"] / "encoder_weights.bin").stat().st_size
    s8 = (tiny_onnx["int8"] / "encoder_weights.bin").stat().st_size
    assert s16 < s32 and s8 < s32
    for key in ("fp32", "fp16", "int8"):
        assert (tiny_onnx[key] / "encoder.onnx").stat().st_size < 500_000


@pytest.mark.parametrize("decoder_backend", ["native", "onnx"])
def test_offline_matches_reference(tiny_onnx, decoder_backend):
    ref = tiny_onnx["ref"]
    asr = OnnxTranscriber(tiny_onnx["fp32"], provider="cpu", decoder_backend=decoder_backend)
    audio = tiny_onnx["audio"]
    vp = tiny_onnx["vp"]
    for mode in (None, *TAGS):
        for speaker in (None, vp):
            mel = ref.features(audio)
            enc = ref.encode(mel, speaker_embedding=speaker)
            expected = ref.detokenize(ref.decode(enc, mode=mode))
            got = asr.transcribe(audio, mode=mode, speaker=speaker)
            assert got == expected, (decoder_backend, mode, speaker is not None)


@pytest.mark.parametrize("precision", ["fp16", "int8"])
def test_quantized_runs_offline_and_streaming(tiny_onnx, precision):
    asr = OnnxTranscriber(tiny_onnx[precision], provider="cpu")
    audio = tiny_onnx["audio"]
    assert isinstance(asr.transcribe(audio), str)
    # Streaming with DCC (right=2 < conv_right_pad=4) and without DCC (right=4 >= 4).
    assert isinstance(asr.transcribe_streaming(audio, chunk=2, right=2), str)
    assert isinstance(asr.transcribe_streaming(audio, chunk=2, right=4), str)
    # Streaming with custom vocabulary & speaker conditioning
    vocab = Vocabulary.parse(["Haas=ハース"])
    assert isinstance(
        asr.transcribe_streaming(
            audio, chunk=2, right=4, mode=TAGS[0], speaker=tiny_onnx["vp"], vocabulary=vocab
        ),
        str,
    )
    # Long-form chunking
    assert isinstance(asr.transcribe(audio, chunk_seconds=1.5), str)


@pytest.mark.parametrize("decoder_backend", ["native", "onnx"])
def test_stream_session_step_matches_transcribe_streaming(tiny_onnx, decoder_backend):
    asr = OnnxTranscriber(tiny_onnx["fp32"], provider="cpu", decoder_backend=decoder_backend)
    audio = tiny_onnx["audio"]
    whole = asr.transcribe_streaming(audio, chunk=2, right=2)
    sess = asr.make_stream_session(chunk=2, right=2)
    step = 1600
    for i in range(0, audio.size, step):
        sess.push(audio[i : i + step])
        while sess.ready():
            sess.step()
    assert sess.flush() == whole


def test_stream_session_keeps_only_the_audio_it_still_needs(tiny_onnx, monkeypatch):
    """A long session's buffer stays as short as its window, and every step still gets
    exactly the audio it would get from the whole recording, so the text is unchanged."""
    asr = OnnxTranscriber(tiny_onnx["fp32"], provider="cpu")
    audio = np.concatenate([chirp(3.0, seed=s) for s in range(4)])
    vocab = Vocabulary.parse(["Haas=ハース"])
    seen = []
    frontend = asr.frontend
    monkeypatch.setattr(asr, "frontend", lambda x: seen.append(x.copy()) or frontend(x))
    monkeypatch.setattr(run_module, "has_speech", lambda x, rate: seen.append(x.copy()) or True)

    session = asr.make_stream_session(vocabulary=vocab)
    window = session.left_samples + session.chunk_samples + session.right_samples
    piece = RATE // 4
    for start in range(0, audio.size, piece):
        session.push(audio[start : start + piece])
        while session.ready():
            session.step()
        assert session._audio.size <= window + piece
    text = session.flush()
    incremental, seen[:] = list(seen), []

    # The same steps on the whole recording, cut from it here.
    expected, decoded, heard = [], 0, 0
    while decoded < audio.size:
        end = decoded + session.chunk_samples + session.right_samples
        stop = min(end, audio.size)
        expected.append(audio[max(0, decoded - session.left_samples) : stop])
        if not heard:  # the guard listens once: the stand-in above reports speech
            expected.append(audio[heard:stop])
            heard = stop
        decoded = audio.size if end >= audio.size else decoded + session.chunk_samples
    assert len(incremental) == len(expected)
    for got, want in zip(incremental, expected, strict=True):
        np.testing.assert_array_equal(got, want)
    assert text == asr.transcribe_streaming(audio, vocabulary=vocab)


def test_v10_style_model_without_unified_modes_or_speaker(tmp_path):
    import sentencepiece as spm

    tok = tokenizer()
    vocab_size = spm.SentencePieceProcessor(model_proto=tok).get_piece_size()
    cfg = config(vocab_size)
    sd = weights(cfg, vocab_size)
    del cfg["mode_tags"], cfg["unified"], cfg["speaker_condition"]
    sd = {
        k: v
        for k, v in sd.items()
        if not k.startswith(("mode_tags.", "speaker_modulation.", "speaker_embedder."))
    }
    nemo = write_nemo(tmp_path / "v10.nemo", cfg, sd, tok)
    ref = RefModel(read_nemo(nemo))
    (out,) = convert(ref, "v10", tmp_path / "out", precisions=["fp32"], overwrite=True)
    assert not (out / "encoder_stream.onnx").exists()
    assert not (out / "speaker.onnx").exists()
    asr = OnnxTranscriber(out, provider="cpu")
    assert not asr.supports_streaming
    audio = chirp(2.0, seed=3)
    expected = ref.detokenize(ref.decode(ref.encode(ref.features(audio))))
    assert asr.transcribe(audio) == expected


def test_vocabulary_boosting_and_stream_guard(tiny_onnx):
    vocab = Vocabulary.parse(["Haas=ハース", "AIモデル"], alpha=2.0)
    assert vocab.format("ハースさんとai モデル") == "HaasさんとAIモデル"
    assert Vocabulary(["ありがとう"]).find("アリガトウ") == [(0, 5, "ありがとう")]
    assert Vocabulary({"NeMo": ["ニモ"], "Ruff": ["ラフ"]}).find("間にも棒グラフ") == []
    assert vocab.find("えーハースです") == [(2, 5, "Haas")]
    assert Vocabulary({"コーヒー": ["こーひー"]}).find("こーひーカップ") == [(0, 4, "コーヒー")]
    assert vocab.find("スーパーハース") == []
    assert Vocabulary(["a"]).alpha == 2.0
    assert Vocabulary([f"w{i}" for i in range(100)]).alpha == 1.63
    assert Vocabulary([f"w{i}" for i in range(500)]).alpha == 1.25
    for bad in (0.0, -1.0, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            Vocabulary(["Haas"], alpha=bad)
    assert guarded("ハスのデモです", "ハースです", vocab) == "ハースのデモです"
    assert guarded("えーハスです", "えーハースです", vocab) == "えーハースです"
    assert guarded("これは、はすです", "これはハースです", vocab) == "これはハースです"
    assert (
        guarded(
            "サートインスです", "サードインテリジェンスです", Vocabulary(["サードインテリジェンス"])
        )
        == "サートインスです"
    )
    assert guarded("バージョン1.5の話", "ハースの話", vocab) == "バージョン1.5の話"
    assert (
        guarded("東京ツリーに行く", "東京スカイツリーに行く", Vocabulary(["東京スカイツリー"]))
        == "東京スカイツリーに行く"
    )
    assert (
        guarded("テストで勝った", "テストプログラムで勝った", Vocabulary(["テストプログラム"]))
        == "テストで勝った"
    )
    assert (
        guarded("テストにで勝った", "テストプログラムで勝った", Vocabulary(["テストプログラム"]))
        == "テストにで勝った"
    )
    assert (
        guarded(
            "今日は、よい天気です",
            "今日テスト天気です",
            Vocabulary(["今日テスト"]),
        )
        == "今日は、よい天気です"
    )
    assert (
        guarded("きょうはあさからとてもよい天気です", "新東京天気です", Vocabulary(["新東京"]))
        == "きょうはあさからとてもよい天気です"
    )
    assert guarded("エーダブリューエスを使う", "awsを使う", Vocabulary(["AWS"])) == "awsを使う"
    assert (
        guarded("じんこうちのうがっかいの人", "人工知能学会の人", Vocabulary(["人工知能学会"]))
        == "人工知能学会の人"
    )
    assert (
        guarded(
            "音声認織の話",
            "おんせいにんしきの話",
            Vocabulary({"音声認識": ["おんせいにんしき"]}),
        )
        == "おんせいにんしきの話"
    )
    assert (
        guarded("gbtを使う", "ジーピーティーを使う", Vocabulary({"GPT": ["ジーピーティー"]}))
        == "ジーピーティーを使う"
    )
    assert not has_speech(np.full(RATE, 0.005, dtype=np.float32), RATE)
    enc = TextEncoder(tiny_onnx["fp32"] / "tokenizer.json")
    tree = BoostingTree(vocab, enc)
    scores, nxt = tree.advance(BoostingTree.ROOT)
    assert scores.shape == (enc.vocab_size,)
    assert nxt.shape == (enc.vocab_size,)
    sg = StreamGuard(vocab)
    assert sg.update("これはハ", "これはハー", speech=True) == "これは"
    assert sg.update("これはハスです。", "これはハースです。", speech=True) == "これはHaasです。"
    assert sg.finish("これはハスです。", "これはハースです。", speech=True) == "これはHaasです。"
    sg_k = StreamGuard(Vocabulary({"freee": ["フリー"]}))
    assert sg_k.update("フリー", "フリー", speech=True) == ""
    assert sg_k.finish("フリーダムです", "フリーダムです", speech=True) == "フリーダムです"
    sg_f = StreamGuard(vocab)
    assert sg_f.update("えーハスです", "えーハースです", speech=True) == "えーHaasです"
    assert sg_f.finish("えーハスです。", "えーハースです。", speech=True) == "えーHaasです。"
    spaced = Vocabulary({"Car": ["カ ー"]})
    sg_sp = StreamGuard(spaced)
    assert sg_sp.update("このカ ード", "このカ ード", speech=True) == "このCar"
    assert (
        sg_sp.finish("このカ ードです", "このカ ードです", speech=True)
        == spaced.format("このカ ードです")
        == "このCarドです"
    )


def test_streaming_short_buffers_and_small_windows_work(tiny_onnx):
    """Streaming steps with at most three encoder frames and a right context shorter than
    the convolution's right padding, where the convolution correction is active."""
    asr = OnnxTranscriber(tiny_onnx["fp32"], provider="cpu")
    # Small window: chunk=1, right=0 has T_enc=1 on first step.
    assert isinstance(asr.transcribe_streaming(tiny_onnx["audio"], chunk=1, right=0), str)
    # Very short clip (0.15 s -> T_enc=2) with right=2 (< conv_right_pad=4).
    short = chirp(0.15, seed=9)
    assert isinstance(asr.transcribe_streaming(short, chunk=2, right=2), str)


def test_longform_cuts_match_haas_asr():
    from haas_asr.longform import split_at_quiet_points as ref_split
    from ondevice.common.runtime import split_at_quiet_points as onnx_split

    rng = np.random.default_rng(42)
    audio = rng.standard_normal(75 * RATE).astype(np.float32) * 0.1
    got = onnx_split(audio, chunk=30 * RATE, search=2 * RATE, window=int(0.1 * RATE))
    expected = ref_split(audio, sample_rate=RATE, chunk_seconds=30.0)
    assert got == expected


def test_dictation_server_reads_the_word_list_from_the_body():
    """The custom words come before the audio in the body, their size in a header."""
    import http.client
    import json
    import threading

    from ondevice._dictate_ui import make_dictation_server, result

    seen = {}

    class Backend:
        def transcribe(self, audio, *, mode, follow, words):
            seen.update(audio=audio, mode=mode, follow=follow, words=words)
            return result("ok", audio.size / RATE, 0.5)

    server = make_dictation_server(Backend(), host="127.0.0.1", port=0)
    port = server.server_address[1]
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        words = "Haas=ハース、ハウス\n\n東京\n".encode()
        audio = chirp(0.1)
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        conn.request(
            "POST",
            "/api/transcribe?mode=intended&follow=1",
            body=words + audio.tobytes(),
            headers={"X-Words-Bytes": str(len(words))},
        )
        response = conn.getresponse()
        payload = json.loads(response.read())
        conn.close()
        assert response.status == 200
        assert payload == {"text": "ok", "seconds": 0.1, "elapsed": 0.5, "rtfx": 0.2}
        assert seen["words"] == ["Haas=ハース、ハウス", "東京"]
        assert seen["mode"] == "intended" and seen["follow"] is True
        np.testing.assert_array_equal(seen["audio"], audio)
    finally:
        server.shutdown()
        server.server_close()


def _raw_post(port: int, head: str, body: bytes = b"", wait: float = 5.0) -> tuple[int, dict]:
    """Send a POST to /api/transcribe written out by hand (`head` holds its extra header
    lines), and return the status and the JSON of the answer."""
    import json
    import socket

    request = f"POST /api/transcribe HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\n{head}\r\n"
    with socket.create_connection(("127.0.0.1", port), timeout=wait) as sock:
        sock.sendall(request.encode("latin-1") + body)
        answer = b""
        while chunk := sock.recv(65536):
            answer += chunk
    status = int(answer.split(b" ", 2)[1])
    return status, json.loads(answer.split(b"\r\n\r\n", 1)[1])


class _EchoBackend:
    def transcribe(self, audio, *, mode, follow, words):
        from ondevice._dictate_ui import result

        return result(f"{audio.size} samples", audio.size / RATE, 1.0)


@pytest.fixture
def echo_server():
    import threading

    from ondevice._dictate_ui import make_dictation_server

    server = make_dictation_server(_EchoBackend(), host="127.0.0.1", port=0)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield server.server_address[1]
    server.shutdown()
    server.server_close()


@pytest.mark.parametrize(
    ("head", "status"),
    [
        ("Content-Length: 8\r\nConnection: close\r\n", 200),
        ("Connection: close\r\n", 411),  # a POST must say how long its body is
        ("Transfer-Encoding: chunked\r\n", 501),
        ("Content-Length: 8\r\nTransfer-Encoding: chunked\r\n", 501),
        ("Content-Length: 1_6\r\n", 400),
        ("Content-Length: +8\r\n", 400),
        ("Content-Length: -8\r\n", 400),
        ("Content-Length: 1\xb2\r\n", 400),  # a digit to str.isdigit, not a number
        ("Content-Length: 0x8\r\n", 400),
        ("Content-Length: 1234567890123\r\n", 400),
        ("Content-Length: 8\r\nX-Words-Bytes: 0_4\r\nConnection: close\r\n", 400),
        ("Content-Length: 8\r\nX-Words-Bytes: +4\r\nConnection: close\r\n", 400),
    ],
)
def test_dictation_server_takes_only_plain_sizes(echo_server, head, status):
    """Body sizes are ASCII digits; a body of unknown or chunked length is refused. Every
    refusal is JSON naming the error."""
    got, payload = _raw_post(echo_server, head, bytes(8))
    assert got == status, payload
    assert payload == {
        "text": "2 samples",
        "seconds": 2 / RATE,
        "elapsed": 1.0,
        "rtfx": 2 / RATE,
    } or (status != 200 and "error" in payload)


def test_dictation_server_gives_up_on_a_slow_body(echo_server, monkeypatch):
    """A body that does not arrive in time is refused with 408 and the connection closed,
    so the client cannot hold up the requests behind it."""
    import socket
    import time

    import ondevice._dictate_ui as ui

    monkeypatch.setattr(ui, "BODY_GRACE_SECONDS", 0.5)
    monkeypatch.setattr(ui, "MIN_BODY_BYTES_PER_SECOND", 1e9)
    request = f"POST /api/transcribe HTTP/1.1\r\nHost: 127.0.0.1:{echo_server}\r\n"
    started = time.monotonic()
    with socket.create_connection(("127.0.0.1", echo_server), timeout=10) as sock:
        sock.sendall((request + "Content-Length: 64\r\n\r\n").encode())
        for _ in range(2):  # a few bytes now and then, never the whole body
            sock.sendall(bytes(4))
            time.sleep(0.2)
        answer = b""
        while chunk := sock.recv(65536):
            answer += chunk
    assert answer.startswith(b"HTTP/1.0 408") or answer.startswith(b"HTTP/1.1 408"), answer
    assert b"Connection: close" in answer and b"took too long" in answer
    assert time.monotonic() - started < 5
    # The server is free again at once.
    assert _raw_post(echo_server, "Content-Length: 8\r\nConnection: close\r\n", bytes(8))[0] == 200


def test_dictation_server_rejects_bad_host_origin_and_oversized_body(tiny_onnx):
    import http.client
    import json
    import threading

    from ondevice._dictate_ui import MAX_BODY_BYTES, MAX_WORDS_BYTES, make_dictation_server
    from ondevice.onnx.examples.dictate import OnnxDictationBackend

    asr = OnnxTranscriber(tiny_onnx["fp32"], provider="cpu")
    server = make_dictation_server(OnnxDictationBackend(asr), host="127.0.0.1", port=0)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        # Bad Host -> 403
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        conn.request("GET", "/api/info", headers={"Host": "evil.example"})
        assert conn.getresponse().status == 403
        conn.close()

        # Cross-origin Origin -> 403
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        conn.request(
            "POST",
            "/api/stream/start",
            body=b"",
            headers={"Host": f"127.0.0.1:{port}", "Origin": "http://evil.example"},
        )
        assert conn.getresponse().status == 403
        conn.close()

        # Oversized Content-Length -> 413
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        conn.request(
            "POST",
            "/api/transcribe",
            headers={
                "Host": f"127.0.0.1:{port}",
                "Content-Length": str(MAX_BODY_BYTES + 4),
            },
        )
        assert conn.getresponse().status == 413
        conn.close()

        # A word list longer than the body, or with audio that is not whole samples -> 400
        # So does a size that is negative, not a number, or over the word-list limit. Each
        # answer is JSON naming the error.
        big = bytes(MAX_WORDS_BYTES + 4)
        for body, words_bytes in (
            (b"abcd", 8),
            ("東京".encode() + b"\0\0", 6),
            (b"abcd", -4),
            (b"abcd", "four"),
            (big, len(big)),
        ):
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
            headers = {"Host": f"127.0.0.1:{port}", "X-Words-Bytes": str(words_bytes)}
            conn.request("POST", "/api/transcribe", body=body, headers=headers)
            response = conn.getresponse()
            assert response.status == 400, words_bytes
            assert "error" in json.loads(response.read())
            conn.close()
    finally:
        server.shutdown()
        server.server_close()
