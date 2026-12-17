import Foundation
import Testing

@testable import HaasCoreML

private let vocab = ["<unk>", "<s>", "<ctl>", "\u{2581}今日", "は", "<0xE2>", "<0x80>", "<0x94>", "\u{2581}", "。", "<0xC8>", "<0xAE>"]

@Test func piecesBytesAndPunctuationAreWrittenAsSentencePieceDoes() {
    let tokenizer = Tokenizer(vocab: vocab, control: [], punctuation: ["。"])
    #expect(tokenizer.text([3, 4, 5, 6, 7, 8, 9, 3]) == "今日は—。 今日")
    #expect(tokenizer.text([0, 4]) == "\u{2047} は")
    // One replacement character per invalid byte.
    #expect(tokenizer.text([5, 6, 4]) == "\u{FFFD}\u{FFFD}は")
}

@Test func controlPiecesAreNotWritten() {
    let tokenizer = Tokenizer(vocab: vocab, control: ["<s>", "<ctl>"], punctuation: [])
    #expect(tokenizer.text([1, 4, 2, 4]) == "はは")
    // A control piece ends a run of bytes, as any other piece does.
    #expect(tokenizer.text([10, 11]) == "\u{022E}")
    #expect(tokenizer.text([10, 1, 11]) == "\u{FFFD}\u{FFFD}")
}

@Test func controlPiecesComeFromTokenizerJSON() throws {
    let directory = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
    try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
    defer { try? FileManager.default.removeItem(at: directory) }
    try JSONEncoder().encode(vocab).write(to: directory.appendingPathComponent("vocab.json"))
    // Without tokenizer.json: SentencePiece's default control pieces.
    #expect(try Tokenizer(directory: directory, punctuation: []).text([1, 2, 4]) == "<ctl>は")
    let pieces: [[Any]] = vocab.map { [$0, 0.0, ["<s>", "<ctl>"].contains($0) ? "control" : "normal"] }
    let json = try JSONSerialization.data(withJSONObject: ["pieces": pieces])
    try json.write(to: directory.appendingPathComponent("tokenizer.json"))
    #expect(try Tokenizer(directory: directory, punctuation: []).text([1, 2, 4]) == "は")
}

@Test func edgePiecesAreReadAsPythonAndCppReadThem() {
    // A word boundary followed by a combining mark is still a space; a signed hex is no byte.
    let tokenizer = Tokenizer(vocab: ["<unk>", "\u{2581}\u{3099}a", "<0x+f>", "は"], control: [], punctuation: [])
    #expect(tokenizer.text([3, 1]) == "は \u{3099}a")
    #expect(tokenizer.text([3, 2]) == "は<0x+f>")
}
