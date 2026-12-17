"""Detokenisation of the Python runners, against SentencePiece and NeMo's spacing rule."""

import json

import numpy as np

from ondevice.common.runtime import Tokenizer, control_pieces, detokenize


def test_pieces_bytes_and_punctuation():
    pieces = ["▁今日", "は", "<0xE2>", "<0x80>", "<0x94>", "▁", "。", "▁ok"]
    assert detokenize(pieces, {"。"}) == "今日は—。 ok"


def test_invalid_bytes_are_replaced():
    assert detokenize(["<0xE3>", "あ"], set()) == "�あ"
    # One replacement character per invalid byte, as SentencePiece writes them.
    assert detokenize(["<0xE3>", "<0x81>", "<0xFF>", "a"], set()) == "���a"


def test_control_pieces_are_not_written():
    pieces = ["<s>", "▁<tag>", "あ", "</s>"]
    assert detokenize(pieces, set(), control={"<s>", "</s>"}) == "<tag>あ"
    # A control piece ends a run of bytes, as any other piece does.
    assert detokenize(["<0xC8>", "<s>", "<0xAE>"], set(), control={"<s>"}) == "��"
    assert detokenize(["<0xC8>", "<0xAE>"], set()) == "Ȯ"


def test_control_pieces_come_from_tokenizer_json(tmp_path):
    vocab = ["<unk>", "<s>", "<ctl>", "▁あ", "<0xE3>"]
    (tmp_path / "vocab.json").write_text(json.dumps(vocab), encoding="utf-8")
    # Without tokenizer.json: SentencePiece's default control pieces.
    assert control_pieces(tmp_path) == {"<s>", "</s>", "<pad>"}
    assert Tokenizer(tmp_path, []).text([1, 2, 3, 0]) == "<ctl> あ ⁇"
    types = ["unknown", "control", "control", "normal", "byte"]
    pieces = [[piece, 0.0, kind] for piece, kind in zip(vocab, types, strict=True)]
    text = json.dumps({"pieces": pieces})
    (tmp_path / "tokenizer.json").write_text(text, encoding="utf-8")
    assert control_pieces(tmp_path) == {"<s>", "<ctl>"}
    assert Tokenizer(tmp_path, []).text([1, 2, 3, 0]) == "あ ⁇"


def test_matches_reference_on_random_labels(nemo_ref):
    rng = np.random.default_rng(0)
    sp = nemo_ref.sp
    control = {sp.id_to_piece(i) for i in range(sp.get_piece_size()) if sp.is_control(i)}
    for _ in range(300):
        ids = rng.integers(0, len(nemo_ref.vocab), size=rng.integers(1, 30)).tolist()
        expected = nemo_ref.detokenize(ids)
        pieces = [nemo_ref.vocab[i] for i in ids]
        assert detokenize(pieces, nemo_ref.punctuation, control) == expected, ids
