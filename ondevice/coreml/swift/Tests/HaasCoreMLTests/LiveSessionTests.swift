// Live transcription (`PhraseSegmenter`, `LiveSession`) on synthetic audio: the cases of
// haas_asr's tests/test_live.py, and phrases and sessions checked against the NumPy
// mirror (`ondevice/common/live.py`) on a signal both regenerate bit for bit.

import Foundation
import HaasCoreML
import Testing

private let rate = 16_000
private let frame = rate / 10  // 100 ms frames, as LiveSession pushes them

/// A 32-bit linear congruential generator, the same in the Python that wrote the expected
/// values below.
private struct Generator {
    var state: UInt32

    mutating func next() -> UInt32 {
        state = 1_664_525 &* state &+ 1_013_904_223
        return state
    }

    /// Uniform in [-1, 1), exactly representable in float32.
    mutating func unit() -> Double {
        Double(next() >> 8) / 8_388_608 - 1
    }
}

private func samples(_ seconds: Double) -> Int { Int(seconds * Double(rate)) }

/// Loud noise standing in for speech.
private func speech(_ seconds: Double, seed: UInt32 = 0) -> [Float] {
    var generator = Generator(state: seed)
    return (0..<samples(seconds)).map { _ in Float(0.3 * generator.unit()) }
}

private func silence(_ seconds: Double) -> [Float] {
    [Float](repeating: 0, count: samples(seconds))
}

/// `audio` scaled to an RMS of `db` dBFS.
private func atDb(_ audio: [Float], _ db: Double) -> [Float] {
    let rms = (audio.reduce(0.0) { $0 + Double($1) * Double($1) } / Double(audio.count)).squareRoot()
    let gain = pow(10, db / 20) / rms
    return audio.map { Float(Double($0) * gain) }
}

private func feed(_ segmenter: PhraseSegmenter, _ audio: [Float]) {
    for start in stride(from: 0, to: audio.count, by: frame) {
        segmenter.push(audio[start..<min(start + frame, audio.count)])
    }
}

// MARK: The segmenter

@Test func theDefaultsAreHaasAsrs() {
    let config = PhraseConfig()
    #expect(config.pauseSeconds == 1.0 && config.minAudioSeconds == 0.8 && config.minSpeechSeconds == 0.3)
    #expect(config.floorMarginDb == 6 && config.floorSeconds == 10 && config.silenceRms == nil)
    #expect(config.forMethod(.stream).maxSeconds == 30 && config.forMethod(.stream).cutSearchSeconds == 0)
    #expect(config.forMethod(.draft).maxSeconds == 14 && config.forMethod(.draft).cutSearchSeconds == 3)
    #expect(PhraseConfig(maxSeconds: 5).forMethod(.stream).maxSeconds == 5)
    #expect(PhraseConfig.frameSeconds == 0.1 && PhraseConfig.quietDb == -70)
    #expect(abs(PhraseConfig.loudDb + 38.416) < 1e-3)
    #expect(LiveSession.defaultReadInterval == 0.25)
}

@Test func leadingSilenceIsDropped() throws {
    let segmenter = try PhraseSegmenter()
    feed(segmenter, silence(2) + speech(1))
    #expect(abs(segmenter.startSeconds - 2) < 1e-9)
    #expect(segmenter.audio.count == rate)
}

@Test func aShortFragmentIsNotReadable() throws {
    let segmenter = try PhraseSegmenter()
    feed(segmenter, speech(0.5))
    #expect(!segmenter.readable())
    feed(segmenter, speech(0.5, seed: 1))
    #expect(segmenter.readable())
}

@Test func aPauseEndsAPhrase() throws {
    let segmenter = try PhraseSegmenter()
    let pause = segmenter.config.pauseSeconds
    feed(segmenter, speech(2))
    #expect(!segmenter.endedByPause())
    feed(segmenter, silence(pause - 0.1))
    #expect(!segmenter.endedByPause())
    feed(segmenter, silence(0.1))
    #expect(segmenter.endedByPause())
    let phrase = segmenter.takePhrase()
    #expect(phrase.startSeconds == 0)
    #expect(abs(phrase.speechEndSeconds - 2) < 1e-9)
    #expect(phrase.audio.count == samples(2) + samples(pause - 0.1) + samples(0.1))
    #expect(segmenter.audio.isEmpty)
}

@Test func trailingSilenceAfterALengthCutIsDropped() throws {
    let segmenter = try PhraseSegmenter(config: PhraseConfig(pauseSeconds: 1.5, maxSeconds: 6, cutSearchSeconds: 2))
    feed(segmenter, speech(5) + silence(1.2))
    #expect(segmenter.tooLong())
    let phrase = segmenter.takePhrase()
    #expect(phrase.audio.count <= samples(6))
    #expect(segmenter.audio.isEmpty)
}

@Test func noiseFollowedByAPauseIsDropped() throws {
    let segmenter = try PhraseSegmenter()
    feed(segmenter, speech(0.1) + silence(1))
    #expect(segmenter.audio.isEmpty)
    #expect(!segmenter.endedByPause())
}

@Test func aLongPhraseIsCutAtTheQuietestPointAndNothingIsLost() throws {
    let segmenter = try PhraseSegmenter(config: PhraseConfig(maxSeconds: 14, cutSearchSeconds: 3))
    // A 0.3 s dip (quiet, but too short to end the phrase) 2 s before the limit.
    let dip = [Float](repeating: 0.001, count: samples(0.3))
    let audio = speech(11.7) + dip + speech(2, seed: 1)
    feed(segmenter, audio)
    #expect(segmenter.tooLong())
    let phrase = segmenter.takePhrase()
    let cut = phrase.audio.count
    #expect(samples(11.7) <= cut && cut <= samples(12))
    #expect(abs(segmenter.startSeconds - Double(cut) / Double(rate)) < 1e-9)
    #expect(phrase.audio + segmenter.audio == audio)
}

@Test func quietSpeechCountsAboveTheNoiseFloor() throws {
    // A whisper at -50 dBFS over a -75 dBFS floor: below the loud level, above the floor.
    let audio = atDb(speech(1, seed: 3), -75) + atDb(speech(1.5), -50) + atDb(speech(1, seed: 4), -75)
    let segmenter = try PhraseSegmenter()
    feed(segmenter, audio)
    #expect(segmenter.endedByPause())
    let phrase = segmenter.takePhrase()
    #expect(abs(phrase.startSeconds - 1) < 1e-9)
    #expect(abs(phrase.speechEndSeconds - 2.5) < 1e-9)
    // A fixed level does not hear it.
    let fixed = try PhraseSegmenter(config: PhraseConfig(silenceRms: 0.012))
    feed(fixed, audio)
    #expect(!fixed.readable() && fixed.audio.isEmpty)
}

@Test func loudAudioIsAlwaysSpeech() throws {
    // Anything louder than about -38 dBFS is speech, even a loud room's noise: there,
    // phrases end at maxSeconds.
    let room = atDb(speech(3, seed: 5), -30)
    let segmenter = try PhraseSegmenter()
    feed(segmenter, room)
    #expect(!segmenter.endedByPause() && segmenter.audio.count == room.count)
}

@Test func theFloorFollowsTheRoom() throws {
    // After digital silence, a -50 dBFS room first sounds like speech; once the silence is
    // older than floorSeconds, the room is the floor and its noise is a pause.
    let room = atDb(speech(3, seed: 7), -50)
    let segmenter = try PhraseSegmenter(config: PhraseConfig(floorSeconds: 2))
    feed(segmenter, silence(1) + room)
    #expect(segmenter.endedByPause())
    #expect(abs(segmenter.takePhrase().startSeconds - 1) < 1e-9)
}

@Test func aLengthCutWithoutASearchSpanTakesAllTheAudio() throws {
    let segmenter = try PhraseSegmenter(config: PhraseConfig(maxSeconds: 2, cutSearchSeconds: 0))
    feed(segmenter, speech(2))
    let phrase = segmenter.takePhrase()
    #expect(phrase.audio.count == 2 * rate && segmenter.audio.isEmpty)
}

// MARK: Against the NumPy mirror

/// Bursts of noise of random lengths (0.05 to 2.55 s) and levels (peaks of 2^-2 to 2^-12).
private func talk(seed: UInt32, seconds: Double) -> [Float] {
    var generator = Generator(state: seed)
    var audio: [Float] = []
    while Double(audio.count) < seconds * Double(rate) {
        let count = 800 + Int(generator.next() % 40_000)
        let scale = pow(2, -Double(2 + generator.next() % 11))
        for _ in 0..<count { audio.append(Float(generator.unit() * scale)) }
    }
    return audio
}

private struct Split: Sendable, CustomTestStringConvertible {
    let seed: UInt32
    let method: LiveMethod
    let config: PhraseConfig
    /// Each phrase's start, speech end and length, in samples.
    let phrases: [[Int]]

    var testDescription: String { "seed \(seed), \(method), \(config)" }
}

// ondevice.common.live.PhraseSegmenter on talk(seed:seconds: 30), 100 ms frames, phrases
// taken when ended() and, at the end, while readable().
private let splits = [
    Split(seed: 1, method: .draft, config: PhraseConfig(), phrases: [
        [0, 9600, 25600], [43200, 265758, 222558], [297600, 493354, 195754],
    ]),
    Split(seed: 1, method: .stream, config: PhraseConfig(), phrases: [
        [0, 9600, 25600], [43200, 265600, 238400], [297600, 493354, 195754],
    ]),
    Split(seed: 1, method: .draft, config: PhraseConfig(pauseSeconds: 0.3, maxSeconds: 4, cutSearchSeconds: 1.5), phrases: [
        [0, 9600, 14400], [43200, 104126, 60926], [104126, 157212, 53086], [157212, 198734, 41522],
        [198734, 243858, 45124], [243858, 265600, 26542], [297600, 344492, 46892], [344492, 385919, 41427],
        [385919, 431778, 45859], [431778, 456000, 29022], [467200, 493354, 26154],
    ]),
    Split(seed: 1, method: .draft, config: PhraseConfig(maxSeconds: 3, cutSearchSeconds: 0, floorMarginDb: 6), phrases: [
        [0, 9600, 25600], [43200, 91200, 48000], [91200, 139200, 48000], [139200, 187200, 48000],
        [187200, 235200, 48000], [235200, 265600, 46400], [297600, 345600, 48000], [345600, 393600, 48000],
        [393600, 441600, 48000], [441600, 489600, 48000],
    ]),
    Split(seed: 1, method: .draft, config: PhraseConfig(minAudioSeconds: 0.4, floorSeconds: 2, silenceRms: 0.02), phrases: [
        [0, 9600, 25600], [78400, 148800, 86400], [188800, 232000, 59200], [256000, 265600, 25600],
        [297600, 376000, 94400],
    ]),
    Split(seed: 2, method: .draft, config: PhraseConfig(), phrases: [
        [33600, 217600, 200000], [289600, 324800, 51200], [342400, 433600, 107200],
    ]),
    Split(seed: 2, method: .stream, config: PhraseConfig(), phrases: [
        [33600, 217600, 200000], [289600, 324800, 51200], [342400, 433600, 107200],
    ]),
    Split(seed: 2, method: .draft, config: PhraseConfig(pauseSeconds: 0.3, maxSeconds: 4, cutSearchSeconds: 1.5), phrases: [
        [33600, 91654, 58054], [91654, 136841, 45187], [136841, 178194, 41353], [178194, 217600, 44206],
        [289600, 324800, 40000], [342400, 384000, 46400], [388800, 433600, 49600],
    ]),
    Split(seed: 2, method: .draft, config: PhraseConfig(maxSeconds: 3, cutSearchSeconds: 0, floorMarginDb: 6), phrases: [
        [33600, 81600, 48000], [81600, 129600, 48000], [129600, 177600, 48000], [177600, 225600, 48000],
        [289600, 337600, 48000], [342400, 390400, 48000], [390400, 438400, 48000],
    ]),
    Split(seed: 2, method: .draft, config: PhraseConfig(minAudioSeconds: 0.4, floorSeconds: 2, silenceRms: 0.02), phrases: [
        [48000, 123200, 91200], [190400, 217600, 43200], [388800, 427200, 54400],
    ]),
]

@Test func theSignalIsTheMirrors() {
    #expect(talk(seed: 1, seconds: 30).count == 493_354)
    #expect(talk(seed: 2, seconds: 30).count == 481_787)
}

@Test(arguments: splits)
private func phrasesAreTheMirrors(_ split: Split) throws {
    let audio = talk(seed: split.seed, seconds: 30)
    let segmenter = try PhraseSegmenter(config: split.config.forMethod(split.method))
    var phrases: [PhraseSegmenter.Phrase] = []
    for start in stride(from: 0, to: audio.count, by: frame) {
        segmenter.push(audio[start..<min(start + frame, audio.count)])
        if segmenter.ended() { phrases.append(segmenter.takePhrase()) }
    }
    while segmenter.readable() { phrases.append(segmenter.takePhrase()) }
    let found = phrases.map { phrase in
        [Int((phrase.startSeconds * Double(rate)).rounded()),
         Int((phrase.speechEndSeconds * Double(rate)).rounded()), phrase.audio.count]
    }
    #expect(found == split.phrases)
    // Each phrase is the stream's audio from its start.
    for phrase in phrases {
        let start = Int((phrase.startSeconds * Double(rate)).rounded())
        #expect(Array(audio[start..<(start + phrase.audio.count)]) == phrase.audio)
    }
}

// MARK: The live session

/// A stand-in stream: its text is one letter per 0.5 s of audio decoded.
private final class FakeStream: LiveStream {
    var audio: [Float] = []
    var decoded = 0
    var text = ""
    /// Flushes that throw before one succeeds.
    var failingFlushes = 0

    func push(_ samples: [Float]) throws { audio += samples }
    var ready: Bool { audio.count >= decoded + 4000 }

    func step(final: Bool) async throws -> Bool {
        decoded += 2000
        text = String(repeating: "s", count: decoded / 8000)
        return true
    }

    func flush() async throws -> String {
        if failingFlushes > 0 {
            failingFlushes -= 1
            throw Failure()
        }
        decoded = audio.count
        text = String(repeating: "s", count: decoded / 8000) + "."
        return text
    }
}

private struct Failure: Error {}

/// A stand-in offline read: one letter per 0.5 s of audio.
private func fakeRead(_ audio: [Float]) -> String {
    String(repeating: "r", count: audio.count / 8000) + "."
}

private func session(
    _ method: LiveMethod, phrases: PhraseConfig = PhraseConfig(),
    readInterval: Double? = LiveSession.defaultReadInterval, keepAudio: Bool = false,
    read: @escaping ([Float]) async throws -> String = fakeRead,
    openStream: @escaping () -> any LiveStream = { FakeStream() }
) throws -> LiveSession {
    try LiveSession(
        method: method, phrases: phrases, readInterval: readInterval, keepAudio: keepAudio, read: read,
        openStream: openStream)
}

/// Pushes `audio` in blocks and steps after each until there is no work; what was shown
/// after each step (`text` and `openText` lengths).
private func run(_ live: LiveSession, _ audio: [Float], block: Int) async throws -> [String] {
    var shown: [String] = []
    for start in stride(from: 0, to: audio.count, by: block) {
        try live.push(Array(audio[start..<min(start + block, audio.count)]))
        while try await live.step() { shown.append("\(live.text.count):\(live.openText.count)") }
    }
    return shown
}

private struct Session: Sendable, CustomTestStringConvertible {
    let seed: UInt32
    let method: LiveMethod
    let shown: String
    let text: String
    /// Each committed phrase's start and speech end, in samples.
    let phrases: [[Int]]

    var testDescription: String { "seed \(seed), \(method)" }
}

// ondevice.common.live.LiveSession on talk(seed:seconds: 20) in blocks of 3000 samples,
// with the same stand-in stream and read.
private let sessions = [
    Session(
        seed: 5, method: .stream,
        shown: """
            0:0 0:0 0:0 1:1 1:1 1:1 1:1 2:2 2:2 2:2 2:2 3:3 3:3 3:3 3:3 4:4 4:4 4:4 4:4 5:5 5:5 5:5 5:5 6:6 \
            6:6 6:6 6:6 7:7 7:7 7:7 7:7 8:8 8:8 8:8 8:8 9:9 9:9 10:0 10:0 10:0 10:0 11:1 11:1 11:1 11:1 12:2 \
            12:2 12:2 12:2 13:3 13:3 13:3 13:3 14:4 14:4 14:4 14:4 15:5 15:5 15:5 15:5 16:6 16:6 16:6 16:6 \
            17:7 17:7 17:7 17:7 18:8 18:8 18:8 18:8 19:9 19:9 19:9 19:9 20:10 20:10 20:10 20:10 21:11 21:11 \
            21:11 21:11 22:12 22:12 22:12 22:12 23:13 23:13 23:13 23:13 24:14 24:14 24:14 24:14 25:15 25:15 \
            25:15 25:15 26:16 26:16 26:16 26:16 27:17 28:0 28:0 28:0 28:0 29:1 29:1 29:1 29:1 30:2 30:2 30:2 \
            30:2 31:3 31:3 31:3 31:3 32:4 32:4 32:4 32:4 33:5 33:5 33:5 33:5 34:6 34:6 34:6 34:6 35:7 35:7 \
            35:7 35:7 36:8 36:8 36:8 36:8 37:9 37:9 37:9 37:9 38:10 38:10 38:10 38:10
            """,
        text: "sssssssss.sssssssssssssssss.sssssssssss.",
        phrases: [[0, 62400], [91200, 217600], [248000, 337342]]),
    Session(
        seed: 5, method: .draft,
        shown: """
            0:2 0:3 0:4 0:5 0:5 0:6 0:7 0:8 0:8 0:9 0:10 10:0 10:2 10:3 10:4 10:4 10:5 10:6 10:7 10:7 10:8 \
            10:9 10:10 10:10 10:11 10:12 10:13 10:13 10:14 10:15 10:16 10:16 10:17 10:18 28:0 28:2 28:3 28:4 \
            28:4 28:5 28:6 28:7 28:7 28:8 28:9 28:10 28:10 28:11
            """,
        text: "rrrrrrrrr.rrrrrrrrrrrrrrrrr.rrrrrrrrrrr.",
        phrases: [[0, 62400], [91200, 217600], [248000, 337342]]),
    // One phrase longer than the draft limit, cut at a quiet point.
    Session(
        seed: 3, method: .draft,
        shown: """
            0:2 0:3 0:4 0:5 0:5 0:6 0:7 0:8 0:8 0:9 0:10 0:11 0:11 0:12 0:13 0:14 0:14 0:15 0:16 0:17 0:17 \
            0:18 0:19 0:20 0:20 0:21 0:22 0:23 0:23 0:24 0:25 0:26 0:26 0:27 0:28 25:0 25:4 25:5 25:5 25:6 \
            25:7 25:8 25:8 25:9 25:10 25:11 25:11 25:12 25:13 25:14 25:14 25:15 25:16 25:16
            """,
        text: "rrrrrrrrrrrrrrrrrrrrrrrr.rrrrrrrrrrrrrrr.",
        phrases: [[17600, 215470], [215470, 342552]]),
]

@Test(arguments: sessions)
private func sessionsAreTheMirrors(_ expected: Session) async throws {
    let audio = talk(seed: expected.seed, seconds: 20)
    let live = try session(expected.method, keepAudio: true)
    let shown = try await run(live, audio, block: 3000)
    #expect(shown.joined(separator: " ") == expected.shown)
    #expect(try await live.flush() == expected.text)
    let found = live.phrases.map {
        [Int(($0.startSeconds * Double(rate)).rounded()), Int(($0.endSeconds * Double(rate)).rounded())]
    }
    #expect(found == expected.phrases)
    #expect(live.phrases.map(\.text).joined() == live.text && live.draft.isEmpty)
    for phrase in live.phrases {
        let audio = try #require(phrase.audio)
        #expect(fakeRead(audio).count == phrase.text.count)
    }
}

@Test func theSplitDoesNotDependOnHowAudioIsPushed() async throws {
    let audio = talk(seed: 5, seconds: 20)
    var results: [[String]] = []
    for block in [160, 1600, 7000, audio.count] {
        let live = try session(.draft, readInterval: nil)
        _ = try await run(live, audio, block: block)
        _ = try await live.flush()
        results.append(live.phrases.map { "\($0.text) \($0.startSeconds) \($0.endSeconds)" })
    }
    #expect(results.allSatisfy { $0 == results[0] } && results[0].count == sessions[1].phrases.count)
}

@Test func withoutDraftsOnlyCommitsAreRead() async throws {
    var reads = 0
    let live = try session(.draft, readInterval: nil) { audio in
        reads += 1
        return fakeRead(audio)
    }
    let shown = try await run(live, talk(seed: 5, seconds: 20), block: 1600)
    _ = try await live.flush()
    #expect(reads == live.phrases.count && reads == sessions[1].phrases.count)
    #expect(shown.allSatisfy { $0.hasSuffix(":0") })
}

@Test func committedTextOnlyGrows() async throws {
    for method in LiveMethod.allCases {
        let live = try session(method)
        let audio = talk(seed: 7, seconds: 20)
        var texts = [live.text]
        for start in stride(from: 0, to: audio.count, by: 1100) {
            try live.push(Array(audio[start..<min(start + 1100, audio.count)]))
            while try await live.step() {
                texts.append(live.text)
                if method == .stream { #expect(live.draft.isEmpty) }
            }
        }
        texts.append(try await live.flush())
        #expect(zip(texts, texts.dropFirst()).allSatisfy { $1.hasPrefix($0) }, "\(method)")
    }
}

@Test func optionsAreCheckedAndASessionEnds() async throws {
    #expect(throws: HaasError.self) { try LiveSession(method: .stream, read: fakeRead) }
    for interval in [0, -1, Double.nan, .infinity] {
        #expect(throws: HaasError.self) { try session(.draft, readInterval: interval) }
    }
    let live = try session(.stream)
    #expect(try await live.flush() == "" && live.phrases.isEmpty && live.done)
    #expect(throws: HaasError.self) { try live.push(speech(0.1)) }
}

@Test func theStreamMethodCutsAtTheLimitOnly() throws {
    // A stream has decoded its phrase up to the limit: a cut before it would repeat text.
    #expect(throws: HaasError.self) { try session(.stream, phrases: PhraseConfig(cutSearchSeconds: 1)) }
    #expect(throws: HaasError.self) {
        try session(.stream, phrases: PhraseConfig(maxSeconds: 10, cutSearchSeconds: 0.5))
    }
    _ = try session(.stream, phrases: PhraseConfig(maxSeconds: 10, cutSearchSeconds: 0))
    _ = try session(.draft, phrases: PhraseConfig(cutSearchSeconds: 1))
}

@Test func outOfRangeConfigsAreRefused() throws {
    let refused = [
        PhraseConfig(pauseSeconds: 0), PhraseConfig(pauseSeconds: -1), PhraseConfig(pauseSeconds: .nan),
        PhraseConfig(maxSeconds: 0), PhraseConfig(maxSeconds: 0.05), PhraseConfig(floorMarginDb: -1), PhraseConfig(maxSeconds: .infinity),
        PhraseConfig(cutSearchSeconds: -1), PhraseConfig(cutSearchSeconds: .nan),
        PhraseConfig(minAudioSeconds: -1), PhraseConfig(minSpeechSeconds: -0.1),
        PhraseConfig(floorMarginDb: .nan), PhraseConfig(floorSeconds: -1), PhraseConfig(floorSeconds: .infinity),
        PhraseConfig(silenceRms: 0), PhraseConfig(silenceRms: -0.01),
    ]
    for config in refused {
        #expect(throws: HaasError.self, "\(config)") { try PhraseSegmenter(config: config) }
        #expect(throws: HaasError.self, "\(config)") { try session(.draft, phrases: config) }
    }
    let accepted = [
        PhraseConfig(maxSeconds: 3, cutSearchSeconds: 0), PhraseConfig(minAudioSeconds: 0, minSpeechSeconds: 0),
        // A search span as long as the limit or longer searches all of the phrase.
        PhraseConfig(maxSeconds: 2), PhraseConfig(maxSeconds: 2, cutSearchSeconds: 5),
        PhraseConfig(floorMarginDb: 0, floorSeconds: 0), PhraseConfig(silenceRms: 0.01),
    ]
    for config in accepted {
        let segmenter = try PhraseSegmenter(config: config)
        feed(segmenter, silence(0.5) + speech(1) + silence(1))
        _ = try session(.draft, phrases: config)
    }
}

@Test func flushReadsAShortPhraseCutOffByTheEnd() async throws {
    for method in LiveMethod.allCases {
        // 0.45 s of speech: too short to be read before the end, and not a whole frame.
        let live = try session(method, keepAudio: true)
        try live.push(silence(0.5) + speech(0.45))
        while try await live.step() {}
        #expect(live.phrases.isEmpty && live.text.isEmpty, "\(method)")
        #expect(try await live.flush() == ".", "\(method)")
        #expect(live.phrases.map { $0.audio?.count } == [samples(0.45)], "\(method)")
        #expect(live.phrases.map(\.startSeconds) == [0.5], "\(method)")
        // A short noise followed by a pause is still dropped.
        let noise = try session(method)
        try noise.push(speech(0.1) + silence(1))
        #expect(try await noise.flush() == "" && noise.phrases.isEmpty, "\(method)")
    }
}

@Test func aFailedCommitKeepsItsPhrase() async throws {
    let audio = speech(1.2) + silence(1)
    // Draft and commit: the read fails once, in step and then in flush.
    for failInFlush in [false, true] {
        var failures = 1
        let live = try session(.draft, readInterval: nil, keepAudio: true, read: { audio in
            if failures > 0 {
                failures -= 1
                throw Failure()
            }
            return fakeRead(audio)
        })
        try live.push(failInFlush ? speech(1.2) : audio)
        if !failInFlush {
            await #expect(throws: Failure.self) { try await live.step() }
            #expect(try await live.step())
        } else {
            await #expect(throws: Failure.self) { try await live.flush() }
            #expect(!live.done)
        }
        #expect(try await live.flush() == fakeRead(try #require(live.phrases.first?.audio)))
        #expect(live.phrases.count == 1 && live.done)
    }
    // Stream: the flush fails once; the same stream is flushed again, its audio not pushed twice.
    var streams: [FakeStream] = []
    let live = try session(.stream, keepAudio: true, openStream: {
        let stream = FakeStream()
        stream.failingFlushes = streams.isEmpty ? 1 : 0
        streams.append(stream)
        return stream
    })
    try live.push(audio)
    var failed = false
    while true {
        do {
            if try await !live.step() { break }
        } catch {
            failed = true
        }
    }
    let phrase = try #require(live.phrases.first?.audio)
    #expect(failed && streams.count == 1 && live.phrases.count == 1)
    #expect(streams[0].audio == phrase)
    #expect(live.text == String(repeating: "s", count: phrase.count / 8000) + ".")
}
