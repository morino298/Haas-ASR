// The custom vocabulary against SentencePiece, NeMo and haas_asr on a real tokenizer:
// token ids, word forms and the boosting tree's bonus along token paths, from the file
// `ondevice/coreml/vocabulary_check.py` writes. Set HAAS_VOCABULARY_CHECK to that file;
// without it these tests are skipped.

import Foundation
import Testing

@testable import HaasCoreML

private struct Check: Decodable {
    struct Encoded: Decodable {
        let text: String
        let ids: [Int]
        let forms: [[Int]]
    }
    struct Walk: Decodable {
        let path: [Int]
        let scores: [[Float]]
    }
    let tokenizer: String
    let words: [String: [String]]
    let alpha: Float
    let encoded: [Encoded]
    let walks: [Walk]
}

private let checkPath = ProcessInfo.processInfo.environment["HAAS_VOCABULARY_CHECK"]

/// The check file; set but unreadable is an error, not a skip.
private var check: Check? {
    guard let checkPath else { return nil }
    return try! JSONDecoder().decode(Check.self, from: Data(contentsOf: URL(fileURLWithPath: checkPath)))
}

@Test(.enabled(if: checkPath != nil, "set HAAS_VOCABULARY_CHECK to vocabulary_check.py's output"))
func textIsEncodedAsSentencePieceDoes() throws {
    let check = try #require(check)
    let encoder = try TextEncoder(contentsOf: URL(fileURLWithPath: check.tokenizer))
    for case_ in check.encoded {
        #expect(encoder.encode(case_.text) == case_.ids, "\(case_.text)")
        #expect(encoder.wordForms(case_.text) == case_.forms, "\(case_.text)")
    }
}

@Test(.enabled(if: checkPath != nil, "set HAAS_VOCABULARY_CHECK to vocabulary_check.py's output"))
func theBoostingTreeScoresAsNeMosDoes() throws {
    let check = try #require(check)
    let encoder = try TextEncoder(contentsOf: URL(fileURLWithPath: check.tokenizer))
    // The check's words, in a fixed order: the tree's scores do not depend on the order.
    let words = check.words.keys.sorted().map { ($0, check.words[$0]!) }
    let tree = BoostingTree(vocabulary: try Vocabulary(words, alpha: check.alpha), encoder: encoder)
    for walk in check.walks {
        var state = BoostingTree.root
        for (token, expected) in zip(walk.path, walk.scores) {
            let (scores, next) = tree.advance(state)
            let worst = zip(scores, expected).map { abs($0 - $1) }.max() ?? 0
            #expect(worst < 1e-4, "path \(walk.path) at token \(token): off by \(worst)")
            state = next[token]
        }
    }
}
