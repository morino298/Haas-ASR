import Foundation

/// Custom vocabulary: words the model should recognise, and how to write them (haas_asr's
/// `Vocabulary`, the same rules).
///
/// A word has a written form ("Haas", "Third Intelligence") and optional readings, the
/// spellings Haas may write for it (ハース, サードインテリジェンス). While decoding, the
/// word's spellings are boosted; in the transcript, wherever one of them is found, the
/// written form replaces it.
///
/// Matching ignores what Haas's output varies in: full-width letters and digits, letter
/// case, and spaces between words or where the script changes. Hiragana and katakana stay
/// distinct so katakana readings do not collide with hiragana particles; hiragana readings
/// also match katakana, and katakana forms respect katakana word boundaries.
/// (Lower case is Swift's, which has no final-sigma rule: a Greek word ending in Σ is
/// boosted with σ where haas_asr uses ς.)
/// Boosting needs exact token sequences, so a word is boosted in the spellings Haas can
/// write: each reading as given and, for a reading in kana, in katakana too, and the
/// written form, all in lower case.
public struct Vocabulary: Sendable {
    /// The words in order: written form and readings.
    public let words: [(written: String, readings: [String])]
    /// The boosting strength. Larger values fix more missed words but also write listed
    /// words where they were not said more often; omitting `alpha` in the initializer
    /// scales automatically with vocabulary size (`defaultAlpha(wordCount:)`).
    public let alpha: Float
    /// What is boosted, in order (see `spellings(written:readings:)`).
    public let spellings: [String]
    let readingsByWritten: [String: [String]]
    private let forms: [Unicode.Scalar: [Form]]

    /// Default boosting strength calibrated by vocabulary size (`2.0` for small lists
    /// `<= 20` words, tapering smoothly with `log(N)` to `1.5` around 170 words and `1.25`
    /// at `>= 500` words).
    public static func defaultAlpha(wordCount: Int) -> Float {
        if wordCount <= 20 { return 2.0 }
        let t = log(Double(wordCount) / 20.0) / log(500.0 / 20.0)
        let raw = max(1.25, 2.0 - 0.75 * min(t, 1.0))
        return Float(floor(raw * 100.0 + 0.5) / 100.0)
    }

    /// - Parameter words: each written form with its readings (possibly none).
    public init(_ words: [(written: String, readings: [String])], alpha: Float? = nil) throws {
        if let a = alpha {
            guard a.isFinite, a > 0 else { throw HaasError.invalidInput("alpha must be a positive number") }
        }
        var order: [String] = [], table: [String: [String]] = [:]
        for (written, readings) in words {
            let text = clean(written)
            guard !text.isEmpty else { throw HaasError.invalidInput("a word's written form is empty") }
            var kept: [String] = []
            for reading in readings.map(clean) where !reading.isEmpty && reading != text && !kept.contains(reading) {
                kept.append(reading)
            }
            if table[text] == nil { order.append(text) }
            table[text] = kept
        }
        self.words = order.map { ($0, table[$0]!) }
        self.readingsByWritten = table
        self.alpha = alpha ?? Vocabulary.defaultAlpha(wordCount: self.words.count)
        var spellings: [String] = []
        for (text, readings) in self.words {
            for s in Vocabulary.spellings(written: text, readings: readings) where !spellings.contains(s) {
                spellings.append(s)
            }
        }
        self.spellings = spellings
        var unique: [Form] = []
        for (text, readings) in self.words {
            var matchSpellings: [String] = []
            for r in readings + [text] {
                matchSpellings.append(r)
                if r.unicodeScalars.allSatisfy({ (0x3040...0x30FF).contains($0.value) }) {
                    let kata = katakana(r)
                    if kata != r { matchSpellings.append(kata) }
                }
            }
            for spelling in matchSpellings {
                let form = Form(spelling, write: text)
                guard !form.chars.isEmpty else { continue }
                // Keyed by characters and written form, as haas_asr's dict: the first place, the last value.
                if let k = unique.firstIndex(where: { $0.chars == form.chars && $0.write == form.write }) {
                    unique[k] = form
                } else {
                    unique.append(form)
                }
            }
        }
        // By first character, so a position is tried only against the forms that can start
        // there; longest first (a stable sort), so a word inside a longer one is not matched alone.
        var forms: [Unicode.Scalar: [Form]] = [:]
        for form in stableSorted(unique, by: { $0.chars.count > $1.chars.count }) {
            forms[form.chars[0], default: []].append(form)
        }
        self.forms = forms
    }

    /// Written forms without readings.
    public init(_ written: [String], alpha: Float? = nil) throws {
        try self.init(written.map { ($0, []) }, alpha: alpha)
    }

    /// From `"written form=reading,reading"` strings, as on a command line.
    /// Accepts both ASCII (`=`, `,`) and Japanese IME (`＝`, `、`, `，`) separators.
    public static func parse(_ entries: [String], alpha: Float? = nil) throws -> Vocabulary {
        var order: [String] = [], readings: [String: [String]] = [:]
        let eqSet: Set<Character> = ["=", "＝"]
        let sepSet: Set<Character> = [",", "、", "，"]
        for entry in entries {
            let parts = entry.split(maxSplits: 1, omittingEmptySubsequences: false, whereSeparator: { eqSet.contains($0) })
            let text = strip(String(parts[0]))
            if readings[text] == nil { order.append(text) }
            let more = parts.count > 1
                ? parts[1].split(omittingEmptySubsequences: false, whereSeparator: { sepSet.contains($0) }).map(String.init)
                : [""]
            readings[text, default: []] += more
        }
        return try Vocabulary(order.map { ($0, readings[$0]!) }, alpha: alpha)
    }

    public var isEmpty: Bool { words.isEmpty }

    /// Where `text` (as Haas wrote it) holds the words: (start, end, written form), in
    /// Unicode scalar offsets.
    public func find(_ text: String) -> [(start: Int, end: Int, written: String)] {
        let scalars = Array(text.unicodeScalars)
        let folded = scalars.map(fold)
        var found: [(Int, Int, String)] = [], i = 0
        while i < scalars.count {
            var matched = false
            for form in forms[folded[i]] ?? [] {
                let end = form.match(scalars, folded, at: i)
                if end > i {
                    found.append((i, end, form.write))
                    i = end
                    matched = true
                    break
                }
            }
            if !matched { i += 1 }
        }
        return found
    }

    /// `text` with every word found in it in its written form.
    public func format(_ text: String) -> String {
        let scalars = Array(text.unicodeScalars)
        var out = String.UnicodeScalarView(), last = 0
        for (start, end, written) in find(text) {
            out.append(contentsOf: scalars[last..<start])
            out.append(contentsOf: written.unicodeScalars)
            last = end
        }
        out.append(contentsOf: scalars[last...])
        return String(out)
    }

    /// Earliest Unicode scalar position where a listed word may have begun at the end of
    /// `text` that more text could complete (or, for a Latin/katakana word, undo); `scalars.count` if none.
    func unfinished(_ text: String) -> Int {
        let scalars = Array(text.unicodeScalars)
        let folded = scalars.map(fold)
        for i in scalars.indices {
            if (forms[folded[i]] ?? []).contains(where: { $0.isOpen(scalars, folded, at: i) }) {
                return i
            }
        }
        return scalars.count
    }

    /// The spellings a word is boosted in: each reading, also in katakana when it is in
    /// kana, then the written form, all in lower case, without repeats.
    static func spellings(written: String, readings: [String]) -> [String] {
        var out: [String] = []
        for reading in readings {
            let kana = reading.unicodeScalars.allSatisfy { (0x3040...0x30FF).contains($0.value) }
            for variant in [reading, kana ? katakana(reading) : reading] where !out.contains(variant.lowercased()) {
                out.append(variant.lowercased())
            }
        }
        if !out.contains(written.lowercased()) { out.append(written.lowercased()) }
        return out
    }
}

/// A spelling as matching compares it: folded characters, where spaces may come between
/// them, and the written form it stands for.
private struct Form: Sendable {
    let chars: [Unicode.Scalar]
    let gaps: Set<Int>
    let write: String

    init(_ spelling: String, write: String) {
        var chars: [Unicode.Scalar] = [], gaps = Set<Int>()
        for c in spelling.unicodeScalars {
            if isSpace(c) {
                if !chars.isEmpty { gaps.insert(chars.count) }
                continue
            }
            let f = fold(c)
            if let last = chars.last, script(last) != script(f) { gaps.insert(chars.count) }
            chars.append(f)
        }
        self.chars = chars
        self.gaps = gaps
        self.write = write
    }

    /// Where this form ends if it is read at `i`; -1 if it is not there. Forms starting or
    /// ending in a Latin letter or katakana character are not matched inside a longer word.
    func match(_ text: [Unicode.Scalar], _ folded: [Unicode.Scalar], at i: Int) -> Int {
        if isLatin(chars[0]), i > 0, isLatin(folded[i - 1]) { return -1 }
        if isKatakanaLetter(chars[0]), i > 0, isKatakanaBase(folded, at: i - 1) { return -1 }
        var j = i
        for (k, c) in chars.enumerated() {
            if gaps.contains(k) {
                while j < text.count && isSpace(text[j]) { j += 1 }
            }
            if j >= text.count || folded[j] != c { return -1 }
            j += 1
        }
        if isLatin(chars[chars.count - 1]), j < text.count, isLatin(folded[j]) { return -1 }
        if isKatakanaBase(folded, at: j - 1), j < text.count, isKatakanaCont(folded[j]) { return -1 }
        return j
    }

    /// Whether this form read at `i` runs to the end of `text` so more text decides it.
    func isOpen(_ text: [Unicode.Scalar], _ folded: [Unicode.Scalar], at i: Int) -> Bool {
        if isLatin(chars[0]), i > 0, isLatin(folded[i - 1]) { return false }
        if isKatakanaLetter(chars[0]), i > 0, isKatakanaBase(folded, at: i - 1) { return false }
        var j = i
        for (k, c) in chars.enumerated() {
            if gaps.contains(k) {
                while j < text.count && isSpace(text[j]) { j += 1 }
            }
            if j >= text.count { return true }
            if folded[j] != c { return false }
            j += 1
        }
        return j == text.count && (isLatin(chars[chars.count - 1]) || isKatakanaBase(folded, at: j - 1))
    }
}

/// `pos`, or the start of the Latin or katakana run a cut at `pos` would split.
func wordRunStart(_ scalars: [Unicode.Scalar], at pos: Int) -> Int {
    guard pos > 0 else { return 0 }
    let folded = scalars.map(fold)
    var p = pos
    if isLatin(folded[p - 1]), (p == scalars.count || isLatin(folded[p])) {
        while p > 0, isLatin(folded[p - 1]) { p -= 1 }
    } else if isKatakanaBase(folded, at: p - 1), (p == scalars.count || isKatakanaCont(folded[p])) {
        while p > 0, isKatakanaCont(folded[p - 1]), isKatakanaBase(folded, at: p - 1) { p -= 1 }
    }
    return p
}

/// Python's `str.strip()`.
private func strip(_ text: String) -> String {
    let scalars = Array(text.unicodeScalars)
    guard let first = scalars.firstIndex(where: { !isSpace($0) }),
          let last = scalars.lastIndex(where: { !isSpace($0) })
    else { return "" }
    var view = String.UnicodeScalarView()
    view.append(contentsOf: scalars[first...last])
    return String(view)
}

private func clean(_ text: String) -> String { strip(text).precomposedStringWithCanonicalMapping }

/// Hiragana as katakana (other characters unchanged).
private func katakana(_ text: String) -> String {
    var out = String.UnicodeScalarView()
    for c in text.unicodeScalars {
        out.append((0x3041...0x3096).contains(c.value) ? Unicode.Scalar(c.value + 0x60)! : c)
    }
    return String(out)
}

/// One character as matching compares it: half-width, lower case, keeping hiragana and
/// katakana distinct. Always one character, so positions in folded text match the original.
private func fold(_ c: Unicode.Scalar) -> Unicode.Scalar {
    var c = c
    if (0xFF01...0xFF5E).contains(c.value) { c = Unicode.Scalar(c.value - 0xFEE0)! }
    if c.value == 0x3000 { return " " }
    let lower = String(c).lowercased().unicodeScalars
    return lower.count == 1 ? lower.first! : c
}

private func isKatakanaLetter(_ c: Unicode.Scalar) -> Bool {
    (0x30A1...0x30FA).contains(c.value)
}

private func isKatakanaCont(_ c: Unicode.Scalar) -> Bool {
    (0x30A1...0x30FA).contains(c.value) || c.value == 0x30FC
}

private func isKatakanaBase(_ chars: [Unicode.Scalar], at idx: Int) -> Bool {
    var k = idx
    while k >= 0, chars[k].value == 0x30FC { k -= 1 }
    return k >= 0 && (0x30A1...0x30FA).contains(chars[k].value)
}

private enum Script: Equatable {
    case latin, digit, kana, kanji
    case other(Unicode.Scalar)
}

private func script(_ c: Unicode.Scalar) -> Script {
    if isLatinLetter(c) { return .latin }
    if c.properties.numericType == .decimal || c.properties.numericType == .digit { return .digit }
    if (0x30A0...0x30FF).contains(c.value) || (0x3040...0x309F).contains(c.value) { return .kana }
    if (0x3400...0x9FFF).contains(c.value) || c.value == 0x3005 { return .kanji }
    return .other(c)
}

/// Python's `"a" <= c.lower() <= "z"` for one character.
private func isLatinLetter(_ c: Unicode.Scalar) -> Bool {
    let lower = Array(String(c).lowercased().unicodeScalars.map(\.value))
    return !lower.lexicographicallyPrecedes([0x61]) && !([0x7A] as [UInt32]).lexicographicallyPrecedes(lower)
}

private func isLatin(_ c: Unicode.Scalar) -> Bool { script(c) == .latin }

/// Python's `str.isspace` for one character: White_Space, and the separators 0x1C-0x1F.
func isSpace(_ c: Unicode.Scalar) -> Bool {
    c.properties.isWhitespace || (0x1C...0x1F).contains(c.value)
}

private func stableSorted<T>(_ items: [T], by before: (T, T) -> Bool) -> [T] {
    items.enumerated().sorted { a, b in
        before(a.element, b.element) || (!before(b.element, a.element) && a.offset < b.offset)
    }.map(\.element)
}
