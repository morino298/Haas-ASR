"""Custom vocabulary: what is boosted, where a transcript has the words, and the guards.

Three words throughout: Haas (ハース), 有難う (ありがとう) and AIモデル (no reading)."""

import itertools

import numpy as np
import pytest

from haas_asr import Vocabulary
from haas_asr.boosting import StreamGuard, _settled, choose, guarded, has_speech
from haas_asr.vocabulary import spellings

WORDS = {"Haas": ["ハース"], "有難う": ["ありがとう"], "AIモデル": []}
HAAS = Vocabulary({"Haas": ["ハース"]})


def test_words_are_cleaned():
    vocabulary = Vocabulary({" Haas ": ["ハース", " ハース", "Haas", ""], "有難う": "ありがとう"})
    assert vocabulary.words == {"Haas": ("ハース",), "有難う": ("ありがとう",)}
    assert not Vocabulary({})
    with pytest.raises(ValueError):
        Vocabulary([" "])


def test_words_parse_from_the_command_line_form():
    vocabulary = Vocabulary.parse(
        ["Haas=ハース,はーす", "AIモデル", "Haas＝ハウス、ハス，ハァス"], alpha=3.0
    )
    assert vocabulary.words == {
        "Haas": ("ハース", "はーす", "ハウス", "ハス", "ハァス"),
        "AIモデル": (),
    }
    assert vocabulary.alpha == 3.0


def test_default_alpha_scales_with_vocabulary_size_and_validates():
    assert Vocabulary(["a"]).alpha == 2.0
    assert Vocabulary([f"w{i}" for i in range(20)]).alpha == 2.0
    assert Vocabulary([f"w{i}" for i in range(21)]).alpha == 1.99
    assert Vocabulary([f"w{i}" for i in range(100)]).alpha == 1.63
    assert Vocabulary([f"w{i}" for i in range(171)]).alpha == 1.5
    assert Vocabulary([f"w{i}" for i in range(500)]).alpha == 1.25
    assert Vocabulary([f"w{i}" for i in range(500)], alpha=2.0).alpha == 2.0
    for bad in (0.0, -1.0, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            Vocabulary(["Haas"], alpha=bad)


def test_a_word_is_boosted_as_the_model_can_write_it():
    assert spellings("有難う", ["ありがとう"]) == ["ありがとう", "アリガトウ", "有難う"]
    assert HAAS.spellings == ("ハース", "haas")


def test_words_are_found_whatever_width_case_or_spacing_the_model_wrote():
    vocabulary = Vocabulary(WORDS)
    assert vocabulary.find("ＨＡＡＳ、アリガトウ") == [(0, 4, "Haas"), (5, 10, "有難う")]
    assert vocabulary.find("ai モデル") == [(0, 6, "AIモデル")]
    assert vocabulary.find("haasten") == []  # not inside a longer Latin word
    assert vocabulary.find("𠮷ハース") == [(1, 4, "Haas")]  # code points
    # Hiragana written forms also match katakana; katakana readings stay katakana and bounded.
    assert Vocabulary(["ありがとう"]).find("アリガトウ") == [(0, 5, "ありがとう")]
    assert Vocabulary({"NeMo": ["ニモ"], "濱田": ["ハマダ"]}).find("間にも私はまだ") == []
    assert (
        Vocabulary({"Ruff": ["ラフ"], "Bun": ["バン"], "freee": ["フリー"]}).find(
            "棒グラフとバングラデシュとフリーダイヤル"
        )
        == []
    )
    assert Vocabulary({"Haas": ["ハース"]}).find("ハースです") == [(0, 3, "Haas")]
    # Prolonged sound mark ー after hiragana (fillers, hiragana words) is not a katakana boundary.
    assert Vocabulary({"Haas": ["ハース"]}).find("えーハースです") == [(2, 5, "Haas")]
    assert Vocabulary({"Haas": ["ハース"]}).find("あーハース") == [(2, 5, "Haas")]
    assert Vocabulary({"コーヒー": ["こーひー"]}).find("こーひーカップ") == [(0, 4, "コーヒー")]
    assert Vocabulary({"Haas": ["ハース"]}).find("スーパーハース") == []


def test_found_words_are_written_as_given():
    assert Vocabulary(WORDS).format("ハースさん、ありがとう。ai モデルです") == (
        "Haasさん、有難う。AIモデルです"
    )


def test_the_longer_word_wins():
    vocabulary = Vocabulary({"Haas": ["ハース"], "Haas-ja-v1.0": ["ハースjaバージョン1.0"]})
    assert vocabulary.format("ハースjaバージョン1.0とハース") == "Haas-ja-v1.0とHaas"


def test_the_guard_keeps_whole_listed_words_and_undoes_the_rest():
    words = HAAS
    assert guarded("はすです", "ハースです", words) == "ハースです"  # a fix: kept
    assert guarded("ハスの最新", "ハース最新", words) == "ハース最新"  # its spelling drops の
    assert guarded("そうですね", "そうハー", words) == "そうですね"  # unsupported: undone
    assert guarded("ハスのデモです", "ハースです", words) == "ハースのデモです"  # skipped speech
    assert guarded("えーハスです", "えーハースです", words) == "えーハースです"  # after filler
    assert (
        guarded("これは、はすです", "これはハースです", words) == "これはハースです"
    )  # edge comma
    # All-or-nothing per found word: never emit a partial hybrid of plain and boosted.
    assert (
        guarded(
            "サートインスです", "サードインテリジェンスです", Vocabulary(["サードインテリジェンス"])
        )
        == "サートインスです"
    )
    assert guarded("バージョン1.5の話", "ハースの話", words) == "バージョン1.5の話"
    # In-word fix is kept, while hallucinated multi-char insertions/additions are rejected.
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
    # Reject interior clause-punctuation crossing and excessive plain shrinkage.
    assert (
        guarded(
            "今日は、よい天気です",
            "今日テスト天気です",
            Vocabulary(["今日テスト"]),
        )
        == "今日は、よい天気です"
    )
    assert (
        guarded(
            "きょうはあさからとてもよい天気です",
            "新東京天気です",
            Vocabulary(["新東京"]),
        )
        == "きょうはあさからとてもよい天気です"
    )
    # Legitimate kana <-> short Latin/kanji written form fixes are kept in both directions.
    assert guarded("エーダブリューエスを使う", "awsを使う", Vocabulary(["AWS"])) == "awsを使う"
    assert guarded("ダブリューエイチオーの発表", "whoの発表", Vocabulary(["WHO"])) == "whoの発表"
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


def test_silence_has_no_speech():
    assert not has_speech(np.full(16000, 0.005, np.float32))
    loud = np.zeros(16000, np.float32)
    loud[8000:8480] = 0.1
    assert has_speech(loud)


def test_the_end_of_a_text_waits_while_more_text_could_make_it_a_word():
    vocabulary = Vocabulary({"Haas": ["ハース"], "Hearst": ["ハースト"], "AI": []})
    assert vocabulary.unfinished("今日も") == 3
    assert vocabulary.unfinished("今日は") == 3  # hiragana は does not begin katakana ハース
    assert vocabulary.unfinished("今日はハ") == 3
    assert vocabulary.unfinished("今日はハース") == 3  # whole, but katakana could extend it
    assert vocabulary.unfinished("今日はハーストです") == 9
    assert vocabulary.unfinished("ハスです") == 4
    assert vocabulary.unfinished("my a") == 3
    assert vocabulary.unfinished("my ai") == 3  # a letter could still make it "aim"
    assert vocabulary.unfinished("my ai.") == 6
    assert vocabulary.unfinished("mai") == 3  # not inside a longer Latin word


def _shown(guard, steps):
    shown = [guard.update(plain, boosted, True) for plain, boosted in steps]
    assert all(after.startswith(before) for before, after in itertools.pairwise(shown))
    return shown


def test_a_streams_guarded_text_settles_as_it_goes_and_only_grows():
    guard = StreamGuard(HAAS)
    steps = [("今日は", "今日は"), ("今日はハ", "今日はハー"), ("今日はハス", "今日はハース")]
    # ハ waited; then ス alone was too little agreement to settle the word on
    assert _shown(guard, steps) == ["今日は", "今日は", "今日は"]
    assert guard.update("今日はハスです", "今日はハースです", True) == "今日はHaasです"
    assert guard.finish("今日はハスです。", "今日はハースです。", True) == "今日はHaasです。"


def test_a_stream_undoes_a_boost_no_whole_word_supports_and_keeps_plain_text_without_speech():
    words = HAAS
    guard = StreamGuard(words)
    steps = [
        ("今日は", "今日は"),
        ("今日ははい", "今日はハーい"),
        ("今日ははいそう", "今日はハーいそう"),
    ]
    assert _shown(guard, steps)[1:] == ["今日は", "今日ははいそう"]  # い alone: too little
    assert guard.finish("今日ははいそう", "今日はハーいそう", True) == "今日ははいそう"
    unguarded = StreamGuard(words, guard=False)
    assert unguarded.finish("ははい", "ハーい", True) == "ハーい"
    quiet = StreamGuard(words)
    assert quiet.finish("ハス", "ハース", False) == "ハス"  # no speech: nothing boosted


def test_a_stream_never_cuts_a_latin_or_katakana_word():
    words = Vocabulary({"AI": [], "freee": ["フリー"]})
    guard = StreamGuard(words)
    assert _shown(guard, [("th", "th"), ("thai", "thai")]) == ["", ""]
    assert guard.finish("thai です", "thai です", True) == "thai です" == words.format("thai です")
    guard = StreamGuard(words)
    assert _shown(guard, [("the ", "the "), ("the ai", "the ai")]) == ["the ", "the "]
    assert guard.finish("the ai です", "the ai です", True) == "the AI です"
    guard = StreamGuard(words)
    assert _shown(guard, [("フリー", "フリー"), ("フリーダム", "フリーダム")]) == ["", ""]
    assert guard.finish("フリーダムです", "フリーダムです", True) == "フリーダムです"
    guard = StreamGuard(words)
    assert _shown(guard, [("フリー", "フリー"), ("フリーです", "フリーです")]) == ["", "freeeです"]
    assert guard.finish("フリーです", "フリーです", True) == "freeeです"
    # Hiragana filler ー before a katakana word does not block matching or pull back the cut.
    guard = StreamGuard(HAAS)
    assert _shown(guard, [("えーハスです", "えーハースです")]) == ["えーHaasです"]
    assert guard.finish("えーハスです。", "えーハースです。", True) == "えーHaasです。"
    # Space before ー keeps stream and whole-clip formatting consistent.
    spaced = Vocabulary({"Car": ["カ ー"]})
    guard = StreamGuard(spaced)
    assert _shown(guard, [("このカ ード", "このカ ード")]) == ["このCar"]
    assert (
        guard.finish("このカ ードです", "このカ ードです", True)
        == spaced.format("このカ ードです")
        == "このCarドです"
    )


def test_a_coincidental_agreement_does_not_pair_the_wrong_parts_of_the_decodes():
    words = Vocabulary({"東京": ["トウキョウ"]})
    guard = StreamGuard(words)
    steps = [("あでっうで", "あトウキョウで"), ("あでっうでです", "あトウキョウでです")]
    assert _shown(guard, steps) == ["あ", "あ東京でです"]
    whole = choose("あでっうでです", "あトウキョウでです", words, True, True)
    assert guard.finish("あでっうでです", "あトウキョウでです", True) == whole == "あ東京でです"


def test_a_cut_is_moved_out_of_a_word_the_plain_decode_has():
    words = HAAS
    assert _settled("ハースです", "ハーズです", words) is None  # not inside ハース
    assert _settled("ハースですよね", "ハーズですよね", words) == (7, 7)


def test_a_half_decoded_character_waits():
    guard = StreamGuard(HAAS)
    assert guard.update("今日\ufffd", "今日\ufffd", True) == "今日"
    assert guard.finish("今日は", "今日は", True) == "今日は"
