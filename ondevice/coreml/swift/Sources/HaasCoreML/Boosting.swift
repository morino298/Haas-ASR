import Foundation

/// Phrase boosting for greedy decoding with a custom vocabulary: the same tree and scores
/// as haas_asr's (NeMo's boosting tree, built from its context graph, with haas_asr's
/// settings: 1 per token, depth scaling 0.5, unknown tokens 0).
///
/// The tree holds each spelling's token sequence. While a sequence is being read, each of
/// its tokens gets a bonus that grows with the depth; leaving it before its end takes the
/// bonus back (the backoff weight), so an unfinished word gains nothing. Decoding adds
/// `alpha` times the bonus to the labels' scores, but never turns a blank into a label.
final class BoostingTree {
    static let contextScore = 1.0
    static let depthScaling = 0.5

    let alpha: Float
    let vocabularySize: Int
    private var nodes: [Node]
    private var cache: [Int: (scores: [Float], next: [Int])] = [:]

    struct Node {
        var token: Int
        var tokenScore: Double
        var nodeScore: Double
        var isEnd: Bool
        var level: Int
        var children: [Int: Int] = [:]  // token -> node
        var order: [Int] = []  // tokens in the order they were added
        var fail = 0
    }

    static let root = 0

    /// The tree of `sequences` (token ids, each below `vocabularySize`).
    init(sequences: [[Int]], vocabularySize: Int, alpha: Float) {
        self.alpha = alpha
        self.vocabularySize = vocabularySize
        nodes = [Node(token: -1, tokenScore: 0, nodeScore: 0, isEnd: false, level: 0)]
        build(sequences)
        fillFail()
    }

    /// The tree for a vocabulary: each spelling in its token forms (`wordForms`).
    convenience init(vocabulary: Vocabulary, encoder: TextEncoder) {
        let sequences = vocabulary.spellings.flatMap { encoder.wordForms($0) }
        self.init(sequences: sequences, vocabularySize: encoder.vocabularySize, alpha: vocabulary.alpha)
    }

    /// The bonus of each token from `state` (already times `alpha`) and the state after it.
    func advance(_ state: Int) -> (scores: [Float], next: [Int]) {
        if let cached = cache[state] { return cached }
        var scores = [Float](repeating: 0, count: vocabularySize)
        var next = [Int](repeating: -1, count: vocabularySize)
        var backoff: Float = 0
        var s = state
        while s != Self.root {
            for token in nodes[s].order where next[token] < 0 {
                let child = nodes[s].children[token]!
                scores[token] = backoff + Float(nodes[child].tokenScore)
                next[token] = child
            }
            backoff += backoffWeight(s)
            s = nodes[s].fail
        }
        for token in 0..<vocabularySize where next[token] < 0 {
            if let child = nodes[Self.root].children[token] {
                scores[token] = backoff + Float(nodes[child].tokenScore)
                next[token] = child
            } else {
                scores[token] = backoff  // an unknown token: 0, back at the root
                next[token] = Self.root
            }
        }
        for i in scores.indices { scores[i] *= alpha }
        cache[state] = (scores, next)
        return (scores, next)
    }

    /// Leaving a node takes back what reaching it gave, down to its failure node; leaving
    /// a word's last token takes nothing back.
    private func backoffWeight(_ s: Int) -> Float {
        nodes[s].isEnd ? 0 : Float(nodes[nodes[s].fail].nodeScore - nodes[s].nodeScore)
    }

    /// NeMo's `ContextGraph.build`: a trie whose token scores grow with depth, shared
    /// prefixes keeping the larger score.
    private func build(_ sequences: [[Int]]) {
        let score = Self.contextScore
        for tokens in sequences {
            var node = Self.root
            for (i, token) in tokens.enumerated() {
                let isLast = i == tokens.count - 1
                if let child = nodes[node].children[token] {
                    let tokenScore = max(score, nodes[child].tokenScore)
                    nodes[child].tokenScore = tokenScore
                    nodes[child].nodeScore = nodes[node].nodeScore + tokenScore
                    nodes[child].isEnd = isLast || nodes[child].isEnd
                    node = child
                } else {
                    let tokenScore = i > 0 ? score * Self.depthScaling + log(Double(i + 1)) : score
                    nodes.append(Node(
                        token: token, tokenScore: tokenScore, nodeScore: nodes[node].nodeScore + tokenScore,
                        isEnd: isLast, level: i + 1))
                    let child = nodes.count - 1
                    nodes[node].children[token] = child
                    nodes[node].order.append(token)
                    node = child
                }
            }
        }
    }

    /// NeMo's `ContextGraph._fill_fail_output` (Aho-Corasick failure links, breadth first).
    private func fillFail() {
        var queue: [Int] = []
        for token in nodes[Self.root].order {
            let child = nodes[Self.root].children[token]!
            nodes[child].fail = Self.root
            queue.append(child)
        }
        var head = 0
        while head < queue.count {
            let current = queue[head]
            head += 1
            for token in nodes[current].order {
                let child = nodes[current].children[token]!
                var fail = nodes[current].fail
                if let next = nodes[fail].children[token] {
                    fail = next
                } else {
                    fail = nodes[fail].fail
                    while nodes[fail].children[token] == nil {
                        fail = nodes[fail].fail
                        if nodes[fail].token == -1 { break }
                    }
                    if let next = nodes[fail].children[token] { fail = next }
                }
                nodes[child].fail = fail
                queue.append(child)
            }
        }
    }
}

extension TextEncoder {
    /// The token sequences `word` is boosted as (haas_asr's `word_forms`): inside an
    /// utterance (without the word-start mark) and at its start (with it). A Japanese
    /// transcript has the mark only where an utterance begins, so a word boosted only with
    /// it would be boosted only as an utterance's first. The mark is a piece of its own or
    /// merged into the first one; a merged piece is replaced by the same text without it,
    /// as one piece or one per character.
    func wordForms(_ word: String) -> [[Int]] {
        let ids = encode(word)
        // By scalars, as SentencePiece's bytes: a Character would join a combining mark to the mark.
        guard let firstID = ids.first, let first = piece(firstID),
              first.unicodeScalars.first == Self.wordStart.unicodeScalars.first
        else { return [ids] }
        let rest = String(String.UnicodeScalarView(first.unicodeScalars.dropFirst()))
        var inside: [Int]? = []
        if !rest.isEmpty {
            inside = pieceIDs([rest]) ?? pieceIDs(rest.unicodeScalars.map { String($0) })
        }
        guard let inside, !(inside + ids.dropFirst()).isEmpty else { return [ids] }
        return [inside + ids.dropFirst(), ids]
    }

    /// The ids of `pieces`, or nil when one is not in the vocabulary.
    private func pieceIDs(_ pieces: [String]) -> [Int]? {
        var out: [Int] = []
        for p in pieces {
            guard let id = id(ofPiece: p) else { return nil }
            out.append(id)
        }
        return out
    }
}
