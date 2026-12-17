import Foundation

/// Text to token ids, as SentencePiece encodes it (BPE), from `tokenizer.json` (written by
/// `convert.py`; see `ondevice/common/tokenizer.py`). A custom vocabulary is boosted as the token
/// sequences of its words, so they must be the ones the model writes them with.
///
/// The steps are SentencePiece's: normalise with the model's precompiled table (the
/// longest matching rule at each position, else the character as it is), add a word-start
/// mark in front and write spaces as it, split into characters, merge the adjacent pair
/// whose merged piece scores highest (the leftmost on a tie) until none is a piece, and
/// write what is left that is not a piece as its UTF-8 bytes.
struct TextEncoder {
    static let wordStart = "\u{2581}"

    private let pieces: [String]  // by id
    // Keyed by UTF-8 bytes: SentencePiece compares bytes, Swift strings canonical
    // equivalents (か + ゙ would find が).
    private let ids: [[UInt8]: Int]  // normal pieces
    private let reserved: [[UInt8]: Int]  // control, unknown and byte pieces
    private let scores: [Float]
    private let unknownID: Int
    private let addDummyPrefix: Bool
    private let removeExtraWhitespaces: Bool
    private let escapeWhitespaces: Bool
    private let normalizer: CharsMap?

    init(contentsOf url: URL) throws {
        let data = try Data(contentsOf: url)
        guard let json = try JSONSerialization.jsonObject(with: data) as? [String: Any],
              json["model_type"] as? String == "bpe",
              let pieces = json["pieces"] as? [[Any]]
        else { throw HaasError.unsupported("\(url.lastPathComponent) is not a BPE tokenizer") }
        var names: [String] = [], ids: [[UInt8]: Int] = [:], reserved: [[UInt8]: Int] = [:], scores: [Float] = []
        var unknown = -1
        for (id, entry) in pieces.enumerated() {
            guard entry.count == 3, let piece = entry[0] as? String, let score = entry[1] as? Double,
                  let type = entry[2] as? String
            else { throw HaasError.unsupported("malformed piece \(id) in \(url.lastPathComponent)") }
            names.append(piece)
            scores.append(Float(score))
            switch type {
            case "normal": ids[Array(piece.utf8)] = id
            case "unknown": reserved[Array(piece.utf8)] = id; unknown = id
            case "byte", "control": reserved[Array(piece.utf8)] = id
            default:  // the converter refuses these: their encoding is not reproduced here
                throw HaasError.unsupported("\(type) pieces are not supported in \(url.lastPathComponent)")
            }
        }
        guard unknown >= 0 else { throw HaasError.unsupported("the tokenizer has no unknown piece") }
        self.pieces = names
        self.ids = ids
        self.reserved = reserved
        self.scores = scores
        unknownID = unknown
        addDummyPrefix = json["add_dummy_prefix"] as? Bool ?? true
        removeExtraWhitespaces = json["remove_extra_whitespaces"] as? Bool ?? false
        escapeWhitespaces = json["escape_whitespaces"] as? Bool ?? true
        if let base64 = json["precompiled_charsmap"] as? String, !base64.isEmpty {
            guard let blob = Data(base64Encoded: base64) else {
                throw HaasError.unsupported("malformed normalisation table in \(url.lastPathComponent)")
            }
            normalizer = try CharsMap(blob)
        } else {
            normalizer = nil
        }
    }

    /// The number of pieces (labels, the blank not included).
    var vocabularySize: Int { pieces.count }

    /// The piece of `id`.
    func piece(_ id: Int) -> String? { pieces.indices.contains(id) ? pieces[id] : nil }

    /// The id of `piece`, nil when it is not one (SentencePiece's `PieceToId`, which would
    /// give the unknown piece's id).
    func id(ofPiece piece: String) -> Int? { reserved[Array(piece.utf8)] ?? ids[Array(piece.utf8)] }

    /// The token ids of `text`.
    func encode(_ text: String) -> [Int] {
        let normalized = normalize(text)
        // One symbol per character (Unicode scalar), as UTF-8 bytes, linked so merged ones drop out.
        var pieces = normalized.unicodeScalars.map { Array(String($0).utf8) }
        guard !pieces.isEmpty else { return [] }
        var prev = Array(-1..<(pieces.count - 1)), next = Array(1...pieces.count)
        next[pieces.count - 1] = -1
        var agenda = PairQueue()
        func addPair(_ left: Int, _ right: Int) {
            guard left >= 0, right >= 0 else { return }
            let merged = pieces[left] + pieces[right]
            guard let id = ids[merged] else { return }
            agenda.push(Pair(left: left, right: right, score: scores[id], size: merged.count))
        }
        for i in 1..<pieces.count { addPair(i - 1, i) }
        while let top = agenda.pop() {
            // A pair one of whose symbols has changed since it was queued is stale.
            guard !pieces[top.left].isEmpty, !pieces[top.right].isEmpty,
                  pieces[top.left].count + pieces[top.right].count == top.size
            else { continue }
            pieces[top.left] += pieces[top.right]
            next[top.left] = next[top.right]
            if next[top.right] >= 0 { prev[next[top.right]] = top.left }
            pieces[top.right] = []
            addPair(prev[top.left], top.left)
            addPair(top.left, next[top.left])
        }
        var out: [Int] = []
        var i = 0
        while i >= 0 {
            let piece = pieces[i]
            if let id = reserved[piece] ?? ids[piece], id != unknownID {
                out.append(id)
            } else {
                // Byte fallback: an unknown piece as its UTF-8 bytes.
                for byte in piece {
                    out.append(reserved[Array(String(format: "<0x%02X>", byte).utf8)] ?? unknownID)
                }
            }
            i = next[i]
        }
        return out
    }

    /// SentencePiece's normalisation (`Normalizer::Normalize`).
    func normalize(_ text: String) -> String {
        var input = Array(text.utf8)[...]
        if removeExtraWhitespaces {
            while input.first == 0x20 { input = input.dropFirst() }
        }
        guard !input.isEmpty else { return "" }
        var out: [UInt8] = []
        let space = escapeWhitespaces ? Array(Self.wordStart.utf8) : [0x20]
        if addDummyPrefix { out += space }
        var previousSpace = removeExtraWhitespaces
        while !input.isEmpty {
            let (replacement, consumed) = normalizePrefix(input)
            var piece = replacement[...]
            while previousSpace, piece.first == 0x20 { piece = piece.dropFirst() }
            if !piece.isEmpty {
                for byte in piece {
                    if escapeWhitespaces && byte == 0x20 { out += space } else { out.append(byte) }
                }
                previousSpace = piece.last == 0x20
            }
            input = input.dropFirst(consumed)
            if !removeExtraWhitespaces { previousSpace = false }
        }
        if removeExtraWhitespaces {
            while out.count >= space.count, out.suffix(space.count).elementsEqual(space) {
                out.removeLast(space.count)
            }
        }
        return String(decoding: out, as: UTF8.self)
    }

    /// The normalised form of the start of `input` and how many bytes it replaces.
    private func normalizePrefix(_ input: ArraySlice<UInt8>) -> ([UInt8], Int) {
        if let normalizer, let (length, replacement) = normalizer.longestMatch(input) {
            return (replacement, length)
        }
        let length = utf8Length(input)
        guard length > 0 else { return (Array("\u{FFFD}".utf8), 1) }
        return (Array(input.prefix(length)), length)
    }
}

/// The length of the valid UTF-8 character at the start of `bytes`, 0 if it is not one.
private func utf8Length(_ bytes: ArraySlice<UInt8>) -> Int {
    guard let first = bytes.first else { return 0 }
    let length: Int
    switch first {
    case 0x00...0x7F: return 1
    case 0xC2...0xDF: length = 2
    case 0xE0...0xEF: length = 3
    case 0xF0...0xF4: length = 4
    default: return 0
    }
    guard bytes.count >= length, String(bytes: bytes.prefix(length), encoding: .utf8) != nil else { return 0 }
    return length
}

/// SentencePiece's precompiled normalisation table: a uint32 (little-endian) trie size, a
/// Darts-clone double-array trie of the byte sequences that have a rule, then the
/// replacements, each NUL-terminated, at the offsets the trie holds.
private struct CharsMap {
    private let units: [UInt32]
    private let strings: [UInt8]

    init(_ blob: Data) throws {
        let bytes = [UInt8](blob)
        guard bytes.count >= 4 else { throw HaasError.unsupported("normalisation table too short") }
        let trieSize = Int(UInt32(bytes[0]) | UInt32(bytes[1]) << 8 | UInt32(bytes[2]) << 16 | UInt32(bytes[3]) << 24)
        guard trieSize % 4 == 0, 4 + trieSize <= bytes.count else {
            throw HaasError.unsupported("malformed normalisation table")
        }
        units = stride(from: 4, to: 4 + trieSize, by: 4).map { i in
            UInt32(bytes[i]) | UInt32(bytes[i + 1]) << 8 | UInt32(bytes[i + 2]) << 16 | UInt32(bytes[i + 3]) << 24
        }
        strings = Array(bytes[(4 + trieSize)...])
    }

    /// The longest rule matching the start of `key`: its length and its replacement.
    func longestMatch(_ key: ArraySlice<UInt8>) -> (Int, [UInt8])? {
        // Darts-clone's commonPrefixSearch, keeping the longest match.
        guard !units.isEmpty else { return nil }
        var position = Int(Self.offset(units[0]))
        var best: (length: Int, value: Int)?
        for (i, byte) in key.enumerated() {
            position ^= Int(byte)
            guard position < units.count else { break }
            let unit = units[position]
            guard Self.label(unit) == UInt32(byte) else { break }
            position ^= Int(Self.offset(unit))
            if Self.hasLeaf(unit), position < units.count {
                best = (i + 1, Int(Self.value(units[position])))
            }
        }
        guard let best, best.value < strings.count else { return nil }
        let end = strings[best.value...].firstIndex(of: 0) ?? strings.count
        return (best.length, Array(strings[best.value..<end]))
    }

    private static func hasLeaf(_ unit: UInt32) -> Bool { (unit >> 8) & 1 == 1 }
    private static func value(_ unit: UInt32) -> UInt32 { unit & ((1 << 31) - 1) }
    private static func label(_ unit: UInt32) -> UInt32 { unit & ((1 << 31) | 0xFF) }
    private static func offset(_ unit: UInt32) -> UInt32 { (unit >> 10) << ((unit & (1 << 9)) >> 6) }
}

/// A candidate merge: symbols `left` and `right`, the merged piece's score and byte length.
private struct Pair {
    let left: Int
    let right: Int
    let score: Float
    let size: Int

    /// SentencePiece's order: the higher score first, then the leftmost.
    func before(_ other: Pair) -> Bool {
        score != other.score ? score > other.score : left < other.left
    }
}

/// A binary heap of pairs in SentencePiece's merge order.
private struct PairQueue {
    private var heap: [Pair] = []

    mutating func push(_ pair: Pair) {
        heap.append(pair)
        var i = heap.count - 1
        while i > 0 {
            let parent = (i - 1) / 2
            guard heap[i].before(heap[parent]) else { break }
            heap.swapAt(i, parent)
            i = parent
        }
    }

    mutating func pop() -> Pair? {
        guard !heap.isEmpty else { return nil }
        heap.swapAt(0, heap.count - 1)
        let top = heap.removeLast()
        var i = 0
        while true {
            let l = 2 * i + 1, r = l + 1
            var first = i
            if l < heap.count, heap[l].before(heap[first]) { first = l }
            if r < heap.count, heap[r].before(heap[first]) { first = r }
            guard first != i else { break }
            heap.swapAt(i, first)
            i = first
        }
        return top
    }
}
