import Foundation

/// Label ids to text: SentencePiece decoding ("▁" is a space, a run of `<0xNN>` pieces is
/// UTF-8 bytes, control pieces are not written), then NeMo's rule of no space before
/// punctuation, stripped.
struct Tokenizer {
    private enum Piece {
        case text([Unicode.Scalar])
        case byte(UInt8)
        case control
    }

    /// SentencePiece's default control pieces, for a directory without `tokenizer.json`.
    static let defaultControlPieces: Set<String> = ["<s>", "</s>", "<pad>"]

    private let pieces: [Piece]
    private let punctuation: Set<Unicode.Scalar>

    /// The control pieces are those `tokenizer.json` marks as control. A directory without
    /// that file (the converter writes it for the tokenizers it can describe) does not say
    /// what its pieces are, so `defaultControlPieces` are taken.
    init(directory: URL, punctuation: [String]) throws {
        let data = try Data(contentsOf: directory.appendingPathComponent("vocab.json"))
        let vocab = try JSONDecoder().decode([String].self, from: data)
        var control = Tokenizer.defaultControlPieces
        let url = directory.appendingPathComponent("tokenizer.json")
        if FileManager.default.fileExists(atPath: url.path) {
            guard let json = try JSONSerialization.jsonObject(with: Data(contentsOf: url)) as? [String: Any],
                  let entries = json["pieces"] as? [[Any]]
            else { throw HaasError.unsupported("malformed \(url.lastPathComponent)") }
            control = Set(entries.compactMap { entry in
                entry.count == 3 && entry[2] as? String == "control" ? entry[0] as? String : nil
            })
        }
        self.init(vocab: vocab, control: control, punctuation: punctuation)
    }

    init(vocab: [String], control: Set<String>, punctuation: [String]) {
        pieces = vocab.map { Tokenizer.piece($0, control: control) }
        self.punctuation = Set(punctuation.compactMap(\.unicodeScalars.first))
    }

    private static func piece(_ piece: String, control: Set<String>) -> Piece {
        if piece == "<unk>" { return .text(Array(" \u{2047} ".unicodeScalars)) }  // SentencePiece's unknown
        let hex = piece.dropFirst(3).prefix(2)
        if piece.count == 6, piece.hasPrefix("<0x"), piece.hasSuffix(">"),
           hex.unicodeScalars.allSatisfy(\.properties.isASCIIHexDigit),
           let byte = UInt8(hex, radix: 16)
        {
            return .byte(byte)
        }
        if control.contains(piece) { return .control }
        return .text(piece.unicodeScalars.map { $0 == "\u{2581}" ? " " : $0 })  // per scalar, as Python and C++
    }

    func text(_ labels: [Int]) -> String {
        // Code points, as Python's str sees them (Characters would group combining marks).
        var scalars: [Unicode.Scalar] = []
        var run: [UInt8] = []  // consecutive byte pieces; any other piece ends the run
        for label in labels where label < pieces.count {
            if case .byte(let byte) = pieces[label] {
                run.append(byte)
                continue
            }
            if !run.isEmpty {
                scalars += decodeUTF8(run)
                run.removeAll(keepingCapacity: true)
            }
            if case .text(let text) = pieces[label] { scalars += text }
        }
        scalars += decodeUTF8(run)
        var kept = String.UnicodeScalarView()
        for (i, s) in scalars.enumerated() {
            let beforePunctuation = i + 1 < scalars.count && punctuation.contains(scalars[i + 1])
            if s.properties.isWhitespace && beforePunctuation { continue }
            kept.append(s)
        }
        return String(kept).trimmingCharacters(in: .whitespacesAndNewlines)
    }
}

/// UTF-8 with one U+FFFD per byte that does not start a valid character, as SentencePiece
/// decodes byte pieces.
func decodeUTF8(_ data: [UInt8]) -> [Unicode.Scalar] {
    var out: [Unicode.Scalar] = []
    var i = 0
    while i < data.count {
        let lead = data[i]
        let size = lead < 0x80 ? 1 : lead < 0xE0 ? 2 : lead < 0xF0 ? 3 : 4
        if i + size <= data.count, let s = String(validating: data[i..<(i + size)], as: UTF8.self),
           s.unicodeScalars.count == 1
        {
            out.append(s.unicodeScalars.first!)
            i += size
        } else {
            out.append("\u{FFFD}")
            i += 1
        }
    }
    return out
}
