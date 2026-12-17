// Custom vocabulary: the cases of haas_asr's tests/test_vocabulary.py, which the Swift
// port must give the same answers to.

import Foundation
import Testing

@testable import HaasCoreML

private let words: [(written: String, readings: [String])] = [
    ("Haas", ["ハース"]), ("有難う", ["ありがとう"]), ("AIモデル", []),
]

private func spans(_ found: [(start: Int, end: Int, written: String)]) -> [String] {
    found.map { "\($0.start)-\($0.end) \($0.written)" }
}

@Test func wordsAreCleaned() throws {
    let vocabulary = try Vocabulary([(" Haas ", ["ハース", " ハース", "Haas", ""]), ("有難う", ["ありがとう"])])
    #expect(vocabulary.words.map(\.written) == ["Haas", "有難う"])
    #expect(vocabulary.words.map(\.readings) == [["ハース"], ["ありがとう"]])
    #expect(try Vocabulary([String]()).isEmpty)
    #expect(throws: HaasError.self) { try Vocabulary([" "]) }
}

@Test func wordsParseFromTheCommandLineForm() throws {
    let vocabulary = try Vocabulary.parse(["Haas=ハース,はーす", "AIモデル", "Haas＝ハウス、ハァス"], alpha: 3)
    #expect(vocabulary.words.map(\.written) == ["Haas", "AIモデル"])
    #expect(vocabulary.words.map(\.readings) == [["ハース", "はーす", "ハウス", "ハァス"], []])
    #expect(vocabulary.alpha == 3)
}

@Test func aWordIsBoostedAsTheModelCanWriteIt() throws {
    #expect(Vocabulary.spellings(written: "有難う", readings: ["ありがとう"]) == ["ありがとう", "アリガトウ", "有難う"])
    #expect(try Vocabulary([("Haas", ["ハース"])]).spellings == ["ハース", "haas"])
}

@Test func wordsAreFoundWhateverWidthCaseOrSpacingTheModelWrote() throws {
    let vocabulary = try Vocabulary(words)
    #expect(spans(vocabulary.find("ＨＡＡＳ、アリガトウ")) == ["0-4 Haas", "5-10 有難う"])
    #expect(spans(vocabulary.find("ai モデル")) == ["0-6 AIモデル"])
    #expect(vocabulary.find("haasten").isEmpty)  // not inside a longer Latin word
    #expect(spans(vocabulary.find("𠮷ハース")) == ["1-4 Haas"])  // code points
    #expect(spans(try Vocabulary(["ありがとう"]).find("アリガトウ")) == ["0-5 ありがとう"])
    #expect(try Vocabulary([("NeMo", ["ニモ"]), ("濱田", ["ハマダ"])]).find("間にも私はまだ").isEmpty)
    #expect(try Vocabulary([("Ruff", ["ラフ"]), ("Bun", ["バン"]), ("freee", ["フリー"])])
        .find("棒グラフとバングラデシュとフリーダイヤル").isEmpty)
    // Prolonged sound mark ー after hiragana is not a katakana boundary.
    #expect(spans(try Vocabulary([("Haas", ["ハース"])]).find("えーハースです")) == ["2-5 Haas"])
    #expect(spans(try Vocabulary([("Haas", ["ハース"])]).find("あーハース")) == ["2-5 Haas"])
    #expect(spans(try Vocabulary([("コーヒー", ["こーひー"])]).find("こーひーカップ")) == ["0-4 コーヒー"])
    #expect(try Vocabulary([("Haas", ["ハース"])]).find("スーパーハース").isEmpty)
    // Size-adaptive default alpha + validation.
    #expect(try Vocabulary([String](repeating: "a", count: 1)).alpha == 2.0)
    #expect(try Vocabulary((0..<20).map { "w\($0)" }).alpha == 2.0)
    #expect(try Vocabulary((0..<21).map { "w\($0)" }).alpha == 1.99)
    #expect(try Vocabulary((0..<100).map { "w\($0)" }).alpha == 1.63)
    #expect(try Vocabulary((0..<171).map { "w\($0)" }).alpha == 1.5)
    #expect(try Vocabulary((0..<500).map { "w\($0)" }).alpha == 1.25)
    #expect(throws: HaasError.self) { try Vocabulary(["Haas"], alpha: 0) }
    #expect(throws: HaasError.self) { try Vocabulary(["Haas"], alpha: -1) }
    #expect(throws: HaasError.self) { try Vocabulary(["Haas"], alpha: .nan) }
    #expect(throws: HaasError.self) { try Vocabulary(["Haas"], alpha: .infinity) }
}

@Test func foundWordsAreWrittenAsGiven() throws {
    #expect(try Vocabulary(words).format("ハースさん、ありがとう。ai モデルです") == "Haasさん、有難う。AIモデルです")
}

@Test func theLongerWordWins() throws {
    let vocabulary = try Vocabulary([("Haas", ["ハース"]), ("Haas-ja-v1.0", ["ハースjaバージョン1.0"])])
    #expect(vocabulary.format("ハースjaバージョン1.0とハース") == "Haas-ja-v1.0とHaas")
}

@Test func theGuardKeepsWholeListedWordsAndUndoesTheRest() throws {
    let haas = try Vocabulary([("Haas", ["ハース"])])
    func guarded(_ plain: String, _ boosted: String) -> String {
        BoostingGuard.guarded(plain: plain, boosted: boosted, vocabulary: haas)
    }
    #expect(guarded("はすです", "ハースです") == "ハースです")  // a fix: kept
    #expect(guarded("ハスの最新", "ハース最新") == "ハース最新")  // its spelling drops の
    #expect(guarded("そうですね", "そうハー") == "そうですね")  // unsupported: undone
    #expect(guarded("ハスのデモです", "ハースです") == "ハースのデモです")  // skipped speech
    #expect(guarded("えーハスです", "えーハースです") == "えーハースです")  // after filler
    #expect(guarded("これは、はすです", "これはハースです") == "これはハースです")  // edge comma
    // All-or-nothing per found word (no partial hybrid).
    let ti = try Vocabulary(["サードインテリジェンス"])
    #expect(BoostingGuard.guarded(plain: "サートインスです", boosted: "サードインテリジェンスです", vocabulary: ti) == "サートインスです")
    #expect(guarded("バージョン1.5の話", "ハースの話") == "バージョン1.5の話")
    // In-word fix kept; hallucinated multi-char insertions/additions rejected.
    let sky = try Vocabulary(["東京スカイツリー"])
    #expect(BoostingGuard.guarded(plain: "東京ツリーに行く", boosted: "東京スカイツリーに行く", vocabulary: sky) == "東京スカイツリーに行く")
    let tp = try Vocabulary(["テストプログラム"])
    #expect(BoostingGuard.guarded(plain: "テストで勝った", boosted: "テストプログラムで勝った", vocabulary: tp) == "テストで勝った")
    #expect(BoostingGuard.guarded(plain: "テストにで勝った", boosted: "テストプログラムで勝った", vocabulary: tp) == "テストにで勝った")
    // Interior clause punctuation crossing and excessive plain shrinkage rejected.
    let kt = try Vocabulary(["今日テスト"])
    #expect(BoostingGuard.guarded(plain: "今日は、よい天気です", boosted: "今日テスト天気です", vocabulary: kt) == "今日は、よい天気です")
    let st = try Vocabulary(["新東京"])
    #expect(BoostingGuard.guarded(plain: "きょうはあさからとてもよい天気です", boosted: "新東京天気です", vocabulary: st) == "きょうはあさからとてもよい天気です")
    // Legitimate kana <-> short Latin/kanji written form fixes are kept in both directions.
    #expect(BoostingGuard.guarded(plain: "エーダブリューエスを使う", boosted: "awsを使う", vocabulary: try Vocabulary(["AWS"])) == "awsを使う")
    #expect(BoostingGuard.guarded(plain: "ダブリューエイチオーの発表", boosted: "whoの発表", vocabulary: try Vocabulary(["WHO"])) == "whoの発表")
    #expect(BoostingGuard.guarded(plain: "じんこうちのうがっかいの人", boosted: "人工知能学会の人", vocabulary: try Vocabulary(["人工知能学会"])) == "人工知能学会の人")
    #expect(BoostingGuard.guarded(plain: "音声認織の話", boosted: "おんせいにんしきの話", vocabulary: try Vocabulary([("音声認識", ["おんせいにんしき"])])) == "おんせいにんしきの話")
    #expect(BoostingGuard.guarded(plain: "gbtを使う", boosted: "ジーピーティーを使う", vocabulary: try Vocabulary([("GPT", ["ジーピーティー"])])) == "ジーピーティーを使う")
}

@Test func unfinishedWaitsOnBoundaryExtensions() throws {
    let vocabulary = try Vocabulary([("Haas", ["ハース"]), ("Hearst", ["ハースト"]), ("AI", [])])
    #expect(vocabulary.unfinished("今日も") == 3)
    #expect(vocabulary.unfinished("今日は") == 3)
    #expect(vocabulary.unfinished("今日はハ") == 3)
    #expect(vocabulary.unfinished("今日はハース") == 3)
    #expect(vocabulary.unfinished("今日はハーストです") == 9)
    #expect(vocabulary.unfinished("my ai") == 3)
    #expect(vocabulary.unfinished("my ai.") == 6)
}

@Test func silenceHasNoSpeech() {
    #expect(!BoostingGuard.hasSpeech([Float](repeating: 0.005, count: 16000)[...], sampleRate: 16000))
    var loud = [Float](repeating: 0, count: 16000)
    for i in 8000..<8480 { loud[i] = 0.1 }
    #expect(BoostingGuard.hasSpeech(loud[...], sampleRate: 16000))
}

@Test func aSharedPrefixKeepsTheLargerScoreAndAnUnfinishedWordGainsNothing() {
    // Two words, [5, 6, 7] and [5, 8]: 5 is shared.
    let tree = BoostingTree(sequences: [[5, 6, 7], [5, 8]], vocabularySize: 10, alpha: 2)
    let start = tree.advance(BoostingTree.root)
    #expect(start.scores[5] == 2)  // 1 per token, times alpha
    #expect(start.scores[0] == 0)  // not a word's first token
    let afterFive = tree.advance(start.next[5])
    #expect(abs(afterFive.scores[6] - 2 * Float(0.5 + log(2.0))) < 1e-6)  // deeper: 0.5 + log(depth)
    #expect(afterFive.scores[0] == -2)  // leaving the word takes back its first token's bonus
}

@Test func streamGuardSettlesMonotonically() throws {
    let vocab = try Vocabulary([("Haas", ["ハース"])])
    let guard_ = StreamGuard(vocabulary: vocab)
    // While boosted may be starting a listed word ("ハー"), nothing past that point settles.
    let s1 = guard_.update(plain: "これはハ", boosted: "これはハー", speech: true)
    #expect(s1 == "これは")
    // Once both agree past the finished word (3+ shared chars), the word settles formatted.
    let s2 = guard_.update(plain: "これはハスです。", boosted: "これはハースです。", speech: true)
    #expect(s2 == "これはHaasです。")
    let fin = guard_.finish(plain: "これはハスです。", boosted: "これはハースです。", speech: true)
    #expect(fin == "これはHaasです。")
    // Katakana boundary and hiragana filler ー in streaming.
    let freee = try Vocabulary([("freee", ["フリー"])])
    let sgK = StreamGuard(vocabulary: freee)
    #expect(sgK.update(plain: "フリー", boosted: "フリー", speech: true) == "")
    #expect(sgK.finish(plain: "フリーダムです", boosted: "フリーダムです", speech: true) == "フリーダムです")
    let sgF = StreamGuard(vocabulary: vocab)
    #expect(sgF.update(plain: "えーハスです", boosted: "えーハースです", speech: true) == "えーHaasです")
    #expect(sgF.finish(plain: "えーハスです。", boosted: "えーハースです。", speech: true) == "えーHaasです。")
}
