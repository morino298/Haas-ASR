import Foundation

/// haas_asr's guards on boosting (`haas_asr.boosting`). The bonus does not depend on how
/// sure the model is, so on its own it can write a listed word where the audio says
/// little, and where it forces a token the audio does not support the decoder can skip the
/// speech after it. So audio with no speech is not boosted, and each audio is also decoded
/// without the words, a boosted change being kept only where it makes a bounded
/// whole-word edit for a listed word.
enum BoostingGuard {
    static let speechRMS: Float = 0.012  // a 30 ms frame this loud (about -38 dBFS) is speech

    /// Whether any 30 ms frame of `audio` (the last one zero-padded) is at least
    /// `speechRMS` loud.
    static func hasSpeech(_ audio: ArraySlice<Float>, sampleRate: Int) -> Bool {
        let frame = Int(0.03 * Double(sampleRate))
        guard !audio.isEmpty, frame > 0 else { return false }
        var start = audio.startIndex
        while start < audio.endIndex {
            let end = min(start + frame, audio.endIndex)
            var sum: Float = 0
            for x in audio[start..<end] { sum += x * x }
            if (sum / Float(frame)).squareRoot() >= speechRMS { return true }
            start = end
        }
        return false
    }

    private static let guardPunct: Set<Unicode.Scalar> = Set("、。？！?!,.".unicodeScalars)
    private static let guardMaxWholeInsert = 2
    private static let guardMaxExtraBoost = 3
    private static let guardMaxExtraPlain = 4

    private static func isAsciiDigit(_ c: Unicode.Scalar) -> Bool {
        (0x30...0x39).contains(c.value)
    }

    private static func hasInteriorPunct(_ s: ArraySlice<Unicode.Scalar>) -> Bool {
        guard s.count >= 3 else { return false }
        for idx in (s.startIndex + 1)..<(s.endIndex - 1) {
            let c = s[idx]
            if guardPunct.contains(c) {
                if (c == "." || c == ",") && isAsciiDigit(s[idx - 1]) && isAsciiDigit(s[idx + 1]) {
                    continue
                }
                return true
            }
        }
        return false
    }

    private static func scriptLen(_ s: ArraySlice<Unicode.Scalar>) -> Int {
        var total = 0
        for c in s {
            let v = c.value
            if (0x41...0x5A).contains(v) || (0x61...0x7A).contains(v)
                || (0xFF21...0xFF3A).contains(v) || (0xFF41...0xFF5A).contains(v) {
                total += 3
            } else if (0x3400...0x9FFF).contains(v) || v == 0x3005 {
                total += 2
            } else {
                total += 1
            }
        }
        return total
    }

    private static func spokenLenBudget(
        _ hs: ArraySlice<Unicode.Scalar>,
        readingsByWritten: [String: [String]],
        spans: [(start: Int, end: Int, written: String)]
    ) -> Int {
        var readingBudget = 0
        for sp in spans {
            var best = sp.end - sp.start
            for r in readingsByWritten[sp.written] ?? [] {
                let n = r.unicodeScalars.count
                if n > best { best = n }
            }
            readingBudget += best
        }
        return max(hs.count, max(readingBudget, scriptLen(hs)))
    }

    /// `boosted` where it agrees with `plain` or makes a bounded whole-word edit containing a
    /// listed word; elsewhere `plain`. Decides all-or-nothing per found word so partial edits
    /// never mix both decodes.
    static func guarded(plain: String, boosted: String, vocabulary: Vocabulary) -> String {
        let a = Array(plain.unicodeScalars), b = Array(boosted.unicodeScalars)
        let found = vocabulary.find(boosted)
        let ops = SequenceMatcher(a, b).opcodes()
        var intervals: [(lo: Int, hi: Int, spans: [(start: Int, end: Int, written: String)])] = []
        for f in found {
            var lo = -1, hi = -1
            for (k, op) in ops.enumerated() {
                let touches =
                    ((op.tag == .replace || op.tag == .insert) && f.start < op.j2 && f.end > op.j1)
                    || (op.tag == .delete && f.start < op.j1 && op.j1 < f.end)
                    || (op.tag == .delete && (op.i2 - op.i1) <= 1 && (op.j1 == f.start || op.j1 == f.end))
                if touches {
                    if lo < 0 { lo = k }
                    hi = k
                }
            }
            if lo >= 0 { intervals.append((lo, hi, [f])) }
        }
        intervals.sort { $0.lo < $1.lo }
        var merged: [(lo: Int, hi: Int, spans: [(start: Int, end: Int, written: String)])] = []
        for item in intervals {
            if !merged.isEmpty && item.lo <= merged[merged.count - 1].hi {
                merged[merged.count - 1].hi = max(merged[merged.count - 1].hi, item.hi)
                merged[merged.count - 1].spans.append(contentsOf: item.spans)
            } else {
                merged.append(item)
            }
        }
        var byStart: [Int: (hi: Int, spans: [(start: Int, end: Int, written: String)])] = [:]
        for m in merged { byStart[m.lo] = (m.hi, m.spans) }
        var out = String.UnicodeScalarView()
        var k = 0
        while k < ops.count {
            if let group = byStart[k] {
                let i1 = ops[k].i1, i2 = ops[group.hi].i2
                let j1 = ops[k].j1, j2 = ops[group.hi].j2
                let ps = a[i1..<i2], hs = b[j1..<j2]
                let crossPunct = hasInteriorPunct(ps) && !hs.contains(where: { guardPunct.contains($0) })
                let pureWholeInsert =
                    i1 == i2 && (j2 - j1) > guardMaxWholeInsert
                    && group.spans.contains(where: { $0.start >= j1 && $0.end <= j2 })
                let tooMuchBoost = (hs.count - scriptLen(ps)) > guardMaxExtraBoost
                let budget = spokenLenBudget(hs, readingsByWritten: vocabulary.readingsByWritten, spans: group.spans)
                let tooMuchPlain = (ps.count - budget) > guardMaxExtraPlain
                if !crossPunct && !pureWholeInsert && !tooMuchBoost && !tooMuchPlain {
                    out.append(contentsOf: hs)
                } else {
                    out.append(contentsOf: ps)
                }
                k = group.hi + 1
            } else {
                let op = ops[k]
                if op.tag == .equal {
                    out.append(contentsOf: b[op.j1..<op.j2])
                } else {
                    out.append(contentsOf: a[op.i1..<op.i2])
                }
                k += 1
            }
        }
        return String(out)
    }

    /// The text of one audio from its two decodes, in the words' written forms: the plain
    /// one where boosting changed nothing or the audio has no speech (`speech`: see
    /// `hasSpeech`), else `guarded`.
    static func choose(plain: String, boosted: String, speech: Bool, vocabulary: Vocabulary) -> String {
        let text = boosted == plain || !speech
            ? plain : guarded(plain: plain, boosted: boosted, vocabulary: vocabulary)
        return vocabulary.format(text)
    }
}

/// Monotonic streaming guard matching `haas_asr.boosting.StreamGuard`.
final class StreamGuard {
    private static let agreed = 3
    private let vocabulary: Vocabulary
    private(set) var text = ""
    private var settledPlain = 0
    private var settledBoosted = 0

    init(vocabulary: Vocabulary) {
        self.vocabulary = vocabulary
    }

    /// What is not settled yet of the two decodes' texts so far.
    private func unsettled(_ plain: String, _ boosted: String) -> (plain: [Unicode.Scalar], boosted: [Unicode.Scalar]) {
        (Array(plain.unicodeScalars.dropFirst(settledPlain)), Array(boosted.unicodeScalars.dropFirst(settledBoosted)))
    }

    @discardableResult
    func update(plain: String, boosted: String, speech: Bool) -> String {
        let (rp, rb) = unsettled(plain, boosted)
        if let (cp, cb) = settledCut(rp, rb) {
            settle(Array(rp[..<cp]), Array(rb[..<cb]), speech: speech)
            settledPlain += cp
            settledBoosted += cb
        }
        return text
    }

    @discardableResult
    func finish(plain: String, boosted: String, speech: Bool) -> String {
        let (rp, rb) = unsettled(plain, boosted)
        settle(rp, rb, speech: speech)
        settledPlain = plain.unicodeScalars.count
        settledBoosted = boosted.unicodeScalars.count
        return text
    }

    private func settle(_ plain: [Unicode.Scalar], _ boosted: [Unicode.Scalar], speech: Bool) {
        let p = String(String.UnicodeScalarView(plain))
        let b = String(String.UnicodeScalarView(boosted))
        text += BoostingGuard.choose(plain: p, boosted: b, speech: speech, vocabulary: vocabulary)
    }

    private func openFrom(_ scalars: [Unicode.Scalar], _ string: String) -> Int {
        var limit = vocabulary.unfinished(string)
        if let half = scalars.firstIndex(of: "\u{FFFD}"), half < limit { limit = half }
        return limit
    }

    private func settledCut(_ rp: [Unicode.Scalar], _ rb: [Unicode.Scalar]) -> (Int, Int)? {
        let rps = String(String.UnicodeScalarView(rp))
        let rbs = String(String.UnicodeScalarView(rb))
        let texts = [rp, rb]
        let limits = [openFrom(rp, rps), openFrom(rb, rbs)]
        let spans = [vocabulary.find(rps), vocabulary.find(rbs)]

        func before(_ pos: Int, side: Int) -> Int {
            var p = min(pos, limits[side])
            while true {
                var moved = wordRunStart(texts[side], at: p)
                if let match = spans[side].first(where: { $0.start < moved && moved < $0.end }) {
                    moved = match.start
                }
                if moved == p { return p }
                p = moved
            }
        }

        for (i, j, size) in SequenceMatcher(rp, rb).matchingBlocks().reversed() {
            if (i > 0 || j > 0) && size < Self.agreed { continue }
            var end = j + size
            while true {
                let b1 = before(end, side: 1)
                if b1 < j { end = j; break }
                let b0 = before(i + (b1 - j), side: 0)
                if b0 < i { end = j; break }
                let moved = (b0 - i) + j
                if moved == end { break }
                end = moved
            }
            if end > j { return (i + end - j, end) }
        }
        return nil
    }
}

/// Python's `difflib.SequenceMatcher(None, a, b, autojunk=False)`: its matching blocks and
/// opcodes, the same algorithm, so the same edits.
struct SequenceMatcher<T: Hashable> {
    enum Tag { case replace, delete, insert, equal }
    struct Opcode { let tag: Tag; let i1, i2, j1, j2: Int }

    private let a: [T], b: [T]
    private let b2j: [T: [Int]]

    init(_ a: [T], _ b: [T]) {
        self.a = a
        self.b = b
        var b2j: [T: [Int]] = [:]
        for (j, x) in b.enumerated() { b2j[x, default: []].append(j) }
        self.b2j = b2j
    }

    func longestMatch(_ alo: Int, _ ahi: Int, _ blo: Int, _ bhi: Int) -> (i: Int, j: Int, k: Int) {
        var besti = alo, bestj = blo, bestsize = 0
        var j2len: [Int: Int] = [:]
        for i in alo..<max(alo, ahi) {
            var newj2len: [Int: Int] = [:]
            for j in b2j[a[i]] ?? [] {
                if j < blo { continue }
                if j >= bhi { break }
                let k = (j2len[j - 1] ?? 0) + 1
                newj2len[j] = k
                if k > bestsize { (besti, bestj, bestsize) = (i - k + 1, j - k + 1, k) }
            }
            j2len = newj2len
        }
        while besti > alo, bestj > blo, a[besti - 1] == b[bestj - 1] {
            besti -= 1; bestj -= 1; bestsize += 1
        }
        while besti + bestsize < ahi, bestj + bestsize < bhi, a[besti + bestsize] == b[bestj + bestsize] {
            bestsize += 1
        }
        return (besti, bestj, bestsize)
    }

    func matchingBlocks() -> [(i: Int, j: Int, k: Int)] {
        var queue = [(0, a.count, 0, b.count)]
        var blocks: [(i: Int, j: Int, k: Int)] = []
        while let (alo, ahi, blo, bhi) = queue.popLast() {
            let m = longestMatch(alo, ahi, blo, bhi)
            guard m.k > 0 else { continue }
            blocks.append(m)
            if alo < m.i && blo < m.j { queue.append((alo, m.i, blo, m.j)) }
            if m.i + m.k < ahi && m.j + m.k < bhi { queue.append((m.i + m.k, ahi, m.j + m.k, bhi)) }
        }
        blocks.sort { ($0.i, $0.j, $0.k) < ($1.i, $1.j, $1.k) }
        var collapsed: [(i: Int, j: Int, k: Int)] = []
        var (i1, j1, k1) = (0, 0, 0)
        for (i2, j2, k2) in blocks {
            if i1 + k1 == i2 && j1 + k1 == j2 {
                k1 += k2
            } else {
                if k1 > 0 { collapsed.append((i1, j1, k1)) }
                (i1, j1, k1) = (i2, j2, k2)
            }
        }
        if k1 > 0 { collapsed.append((i1, j1, k1)) }
        collapsed.append((a.count, b.count, 0))
        return collapsed
    }

    func opcodes() -> [Opcode] {
        var i = 0, j = 0
        var answer: [Opcode] = []
        for (ai, bj, size) in matchingBlocks() {
            let tag: Tag? = i < ai && j < bj ? .replace : i < ai ? .delete : j < bj ? .insert : nil
            if let tag { answer.append(Opcode(tag: tag, i1: i, i2: ai, j1: j, j2: bj)) }
            (i, j) = (ai + size, bj + size)
            if size > 0 { answer.append(Opcode(tag: .equal, i1: ai, i2: i, j1: bj, j2: j)) }
        }
        return answer
    }
}
