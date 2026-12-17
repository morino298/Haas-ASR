import Foundation

// Live transcription of an unbounded stream (a microphone, say), phrase by phrase, matching
// `haas_asr.LiveSession`. A live stream has no end to wait for, so `LiveSession` splits it
// into phrases at pauses (`PhraseSegmenter`) and transcribes each phrase with a
// `LiveMethod`.

/// How `LiveSession` transcribes each phrase.
public enum LiveMethod: String, CaseIterable, Sendable {
    /// Each phrase runs its own `StreamSession` (models with streaming): text appears chunk
    /// by chunk at the window's latency and is final as soon as it appears.
    case stream
    /// Draft and commit (any model): the open phrase is re-read offline and shown as a
    /// draft, then committed with one offline read of the whole phrase once it ends. More
    /// accurate than streaming, but a draft can change until it is committed.
    case draft
}

/// How a live stream is split into phrases, as `haas_asr.live.PhraseConfig`.
///
/// A phrase starts at the first speech and ends after `pauseSeconds` of silence or at
/// `maxSeconds` (nil: 14 s for `.draft`, 30 s for `.stream`), where it is cut at the
/// quietest point of its last `cutSearchSeconds` (nil: 3 s for `.draft`; `.stream` always
/// cuts at the limit). A frame is speech when it is `floorMarginDb` above the noise floor
/// (the quietest frame of the last `floorSeconds`), or a fixed `silenceRms` threshold if
/// given. A phrase is read once it holds `minAudioSeconds` of audio with
/// `minSpeechSeconds` of speech. Values out of range are refused (`validate()`).
public struct PhraseConfig: Sendable, Equatable {
    /// The segmenter's frame: speech or silence is decided per frame.
    public static let frameSeconds = 0.1
    /// A frame at least this loud (dBFS; an RMS of 0.012, about -38 dBFS) is always speech.
    public static let loudDb = 20 * log10(0.012)
    /// A frame quieter than this (dBFS) is never speech.
    public static let quietDb = -70.0

    /// The longest phrase by default: a stream keeps its phrase's audio; offline reads take
    /// up to about 30 s.
    public static func defaultMaxSeconds(for method: LiveMethod) -> Double {
        switch method {
        case .stream: 30
        case .draft: 14
        }
    }

    /// The span before the length limit searched for a quiet cut by default: none for
    /// `.stream` (its audio has already been decoded, so it is cut at the limit).
    public static func defaultCutSearchSeconds(for method: LiveMethod) -> Double {
        switch method {
        case .stream: 0
        case .draft: 3
        }
    }

    /// Silence that ends a phrase.
    public var pauseSeconds: Double
    /// The longest phrase; nil: the method's default (`defaultMaxSeconds(for:)`).
    public var maxSeconds: Double?
    /// The span before `maxSeconds` searched for the quietest point to cut a phrase that is
    /// too long; 0 cuts at the limit (`.stream` takes only 0). nil: the method's default
    /// (`defaultCutSearchSeconds(for:)`).
    public var cutSearchSeconds: Double?
    /// The shortest phrase worth transcribing.
    public var minAudioSeconds: Double
    /// The least speech a phrase worth transcribing holds.
    public var minSpeechSeconds: Double
    /// How far above the noise floor (dB) a frame is speech.
    public var floorMarginDb: Double
    /// The noise floor is the quietest frame of this many most recent seconds.
    public var floorSeconds: Double
    /// If given, a fixed RMS of a float frame below which it counts as silence, in place of
    /// the noise floor.
    public var silenceRms: Double?

    public init(
        pauseSeconds: Double = 1.0, maxSeconds: Double? = nil, cutSearchSeconds: Double? = nil,
        minAudioSeconds: Double = 0.8, minSpeechSeconds: Double = 0.3, floorMarginDb: Double = 6,
        floorSeconds: Double = 10, silenceRms: Double? = nil
    ) {
        self.pauseSeconds = pauseSeconds
        self.maxSeconds = maxSeconds
        self.cutSearchSeconds = cutSearchSeconds
        self.minAudioSeconds = minAudioSeconds
        self.minSpeechSeconds = minSpeechSeconds
        self.floorMarginDb = floorMarginDb
        self.floorSeconds = floorSeconds
        self.silenceRms = silenceRms
    }

    /// Throws unless every value is finite and in range: `pauseSeconds` positive;
    /// `maxSeconds` nil or at least one frame (0.1 s); `cutSearchSeconds` nil or not
    /// negative; `floorMarginDb`, `minAudioSeconds`, `minSpeechSeconds` and `floorSeconds`
    /// not negative; `silenceRms` nil or positive.
    public func validate() throws {
        func check(_ name: String, _ value: Double?, _ valid: (Double) -> Bool, _ rule: String) throws {
            guard let value else { return }
            if !(value.isFinite && valid(value)) { throw HaasError.invalidInput("\(name) \(value): \(rule)") }
        }
        try check("pauseSeconds", pauseSeconds, { $0 > 0 }, "positive seconds")
        try check("maxSeconds", maxSeconds, { $0 >= Self.frameSeconds }, "at least one frame (0.1 s) or nil")
        try check("cutSearchSeconds", cutSearchSeconds, { $0 >= 0 }, "seconds, 0 or more, or nil")
        try check("minAudioSeconds", minAudioSeconds, { $0 >= 0 }, "seconds, 0 or more")
        try check("minSpeechSeconds", minSpeechSeconds, { $0 >= 0 }, "seconds, 0 or more")
        try check("floorMarginDb", floorMarginDb, { $0 >= 0 }, "not negative")
        try check("floorSeconds", floorSeconds, { $0 >= 0 }, "seconds, 0 or more")
        try check("silenceRms", silenceRms, { $0 > 0 }, "a positive RMS or nil")
    }

    /// This config with the method's defaults filled in.
    public func forMethod(_ method: LiveMethod) -> PhraseConfig {
        var config = self
        config.maxSeconds = maxSeconds ?? Self.defaultMaxSeconds(for: method)
        config.cutSearchSeconds = cutSearchSeconds ?? Self.defaultCutSearchSeconds(for: method)
        return config
    }
}

/// Accumulates audio frames and splits them into phrases (see `PhraseConfig`).
///
/// Push frames of `PhraseConfig.frameSeconds`; after each, take the phrase if `ended()`.
public final class PhraseSegmenter {
    /// A phrase cut from the stream: its audio, its start, and where its speech ends
    /// (seconds since the stream started; before the trailing pause, if it ended at one).
    public struct Phrase: Sendable {
        public let audio: [Float]
        public let startSeconds: Double
        public let speechEndSeconds: Double
    }

    /// The configuration, with the defaults of `.draft` filled in where it leaves them nil.
    public let config: PhraseConfig
    public let sampleRate: Int
    /// The open phrase so far.
    public private(set) var audio: [Float] = []

    private let pauseSamples: Int
    private let maxSamples: Int
    private let cutSearchSamples: Int
    private let minAudioSamples: Int
    private let minSpeechSamples: Int
    private let floorSamples: Int

    private var speech = 0  // speech samples in the open phrase
    private var silence = 0  // trailing silent samples
    private var received = 0  // samples received in the stream
    private var start = 0  // stream sample where the open phrase starts
    private var levels: [(db: Double, samples: Int)] = []  // recent frames, oldest first
    private var levelSamples = 0

    /// Throws if `config` is out of range (`PhraseConfig.validate()`).
    public init(config: PhraseConfig = PhraseConfig(), sampleRate: Int = 16_000) throws {
        try config.validate()
        let config = config.forMethod(.draft)
        self.config = config
        self.sampleRate = sampleRate
        func samples(_ seconds: Double) -> Int { Int(seconds * Double(sampleRate)) }
        pauseSamples = samples(config.pauseSeconds)
        maxSamples = samples(config.maxSeconds!)
        cutSearchSamples = samples(config.cutSearchSeconds!)
        minAudioSamples = samples(config.minAudioSeconds)
        minSpeechSamples = samples(config.minSpeechSeconds)
        floorSamples = samples(config.floorSeconds)
    }

    /// Adds one frame of mono float32 audio at `sampleRate`.
    public func push<Frame: Collection<Float>>(_ frame: Frame) {
        let silent = isSilent(frame)
        if silent && speech == 0 {
            // Nothing said yet: drop the silence so the phrase starts at speech.
            received += frame.count
            return
        }
        if audio.isEmpty { start = received }
        audio.append(contentsOf: frame)
        received += frame.count
        if silent {
            silence += frame.count
            if silence >= pauseSamples && !readable() {
                // A short noise followed by a pause is not a phrase: drop it.
                reset(start: received)
            }
        } else {
            silence = 0
            speech += frame.count
        }
    }

    /// Where the open phrase starts (seconds since the stream started).
    public var startSeconds: Double { Double(start) / Double(sampleRate) }

    /// Audio received in the stream.
    public var receivedSeconds: Double { Double(received) / Double(sampleRate) }

    /// Whether the open phrase is long enough to be worth reading.
    public func readable() -> Bool {
        audio.count >= minAudioSamples && speech >= minSpeechSamples
    }

    /// Whether the open phrase holds any speech.
    public func hasSpeech() -> Bool {
        speech > 0
    }

    /// Whether the open phrase is worth reading and followed by a pause.
    public func endedByPause() -> Bool {
        readable() && silence >= pauseSamples
    }

    /// Whether the open phrase has reached the length limit.
    public func tooLong() -> Bool {
        audio.count >= maxSamples
    }

    /// Whether the open phrase is finished (a pause or the length limit).
    public func ended() -> Bool {
        tooLong() || endedByPause()
    }

    /// Closes the open phrase: at a pause, all of it; when too long, up to a cut, the rest
    /// starting the next phrase.
    public func takePhrase() -> Phrase {
        let rate = Double(sampleRate)
        let whole = audio, first = start
        if !tooLong() {
            let speechEnd = first + whole.count - silence
            reset(start: received)
            return Phrase(audio: whole, startSeconds: Double(first) / rate, speechEndSeconds: Double(speechEnd) / rate)
        }
        let cut = cutPoint(whole)
        let rest = Array(whole[cut...])
        let trailing = silence
        if rest.count <= trailing {
            // Only the pause after the cut is left: drop it so the next phrase starts at speech.
            reset(start: received)
        } else {
            reset(start: first + cut)
            audio = rest
            silence = min(trailing, rest.count)
            speech = rest.count - silence
        }
        return Phrase(
            audio: Array(whole[..<cut]), startSeconds: Double(first) / rate,
            speechEndSeconds: Double(first + cut) / rate)
    }

    private func isSilent<Frame: Collection<Float>>(_ frame: Frame) -> Bool {
        let squares = frame.map { Double($0) * Double($0) }
        let sum = squares.withUnsafeBufferPointer(pairwiseSum)
        let rms = squares.isEmpty ? 0 : (sum / Double(squares.count)).squareRoot()
        if let silenceRms = config.silenceRms { return rms < silenceRms }
        let level = 20 * log10(max(rms, 1e-10))
        levels.append((level, frame.count))
        levelSamples += frame.count
        var oldest = 0
        while oldest + 1 < levels.count && levelSamples - levels[oldest].samples >= floorSamples {
            levelSamples -= levels[oldest].samples
            oldest += 1
        }
        levels.removeFirst(oldest)
        let floor = levels.reduce(Double.infinity) { min($0, $1.db) }
        let threshold = min(max(floor + config.floorMarginDb, PhraseConfig.quietDb), PhraseConfig.loudDb)
        return level < threshold
    }

    private func reset(start: Int) {
        audio = []
        speech = 0
        silence = 0
        self.start = start
    }

    /// The centre of the lowest-energy 100 ms window in `cutSearchSeconds` before
    /// `maxSeconds`; with no search span, all of the audio.
    private func cutPoint(_ audio: [Float]) -> Int {
        if cutSearchSamples <= 0 { return audio.count }
        let window = sampleRate / 10
        let limit = min(audio.count, maxSamples)
        let first = max(0, limit - cutSearchSamples)
        if limit - first <= window { return limit }
        return first + quietestWindow(audio[first..<limit], window) + window / 2
    }
}

/// The sum of `values` as NumPy adds them (pairwise), so frame levels match haas_asr's to
/// the last bit and a frame at the threshold is told apart the same way.
private func pairwiseSum(_ values: UnsafeBufferPointer<Double>) -> Double {
    let n = values.count
    if n < 8 {
        var sum = 0.0
        for x in values { sum += x }
        return sum
    }
    if n <= 128 {
        var r = (values[0], values[1], values[2], values[3], values[4], values[5], values[6], values[7])
        var i = 8
        while i < n - n % 8 {
            r.0 += values[i]
            r.1 += values[i + 1]
            r.2 += values[i + 2]
            r.3 += values[i + 3]
            r.4 += values[i + 4]
            r.5 += values[i + 5]
            r.6 += values[i + 6]
            r.7 += values[i + 7]
            i += 8
        }
        var sum = ((r.0 + r.1) + (r.2 + r.3)) + ((r.4 + r.5) + (r.6 + r.7))
        while i < n {
            sum += values[i]
            i += 1
        }
        return sum
    }
    var half = n / 2
    half -= half % 8
    return pairwiseSum(UnsafeBufferPointer(rebasing: values[..<half]))
        + pairwiseSum(UnsafeBufferPointer(rebasing: values[half...]))
}

/// A committed phrase: its text, start and speech end (seconds since the session started),
/// and its audio with `keepAudio` (else nil).
public struct LivePhrase: Sendable {
    public let text: String
    public let startSeconds: Double
    public let endSeconds: Double
    public let audio: [Float]?
}

/// A phrase's stream as `LiveSession` drives it (`StreamSession` is one).
public protocol LiveStream: AnyObject {
    /// The finalized transcript so far.
    var text: String { get }
    /// Whether a step can decode more.
    var ready: Bool { get }
    /// Appends mono float32 audio.
    func push(_ samples: [Float]) throws
    /// Decodes the next piece (all the rest with `final`); whether a step ran.
    func step(final: Bool) async throws -> Bool
    /// Decodes everything pushed, ending the stream; the final text.
    func flush() async throws -> String
}

extension StreamSession: LiveStream {}

/// Transcribes an unbounded live stream phrase by phrase, matching `haas_asr.LiveSession`
/// (see `LiveMethod` and `PhraseConfig`).
///
///     let live = try LiveSession(transcriber: asr, method: .draft)
///     try live.push(samples)                // as audio arrives
///     while try await live.step() {}        // committed text in `text`, the rest in `draft`
///     let text = try await live.flush()     // at the end
///
/// Audio is split into phrases as it is pushed and transcribed in `step()`. Committed
/// phrases keep only their text unless `keepAudio` is set.
///
/// Not thread-safe: call `push`, `step()` and `flush()` from one task at a time, and do not
/// call other methods on its `HaasTranscriber` concurrently while `step()` or `flush()` runs.
public final class LiveSession {
    /// Seconds of new audio between draft re-reads by default.
    public static let defaultReadInterval = 0.25

    public let method: LiveMethod
    public let sampleRate: Int
    /// Seconds of new audio between draft re-reads (`.draft`); nil: no drafts, only commits.
    public let readInterval: Double?
    public let keepAudio: Bool
    /// The split into phrases.
    public let segmenter: PhraseSegmenter
    /// The committed phrases with text.
    public private(set) var phrases: [LivePhrase] = []
    /// The provisional text of the open phrase, after `text` (`.draft`).
    public private(set) var draft = ""
    /// Whether `flush()` has ended the session.
    public private(set) var done = false

    private let read: ([Float]) async throws -> String
    private let makeStream: (() throws -> any LiveStream)?
    private let frame: Int
    private var input: [Float] = []  // less than a frame, not yet segmented
    private var ended: [PhraseSegmenter.Phrase] = []  // cut, not yet committed
    private var committed = ""
    private var stream: (any LiveStream)?
    private var streamStart = -1.0  // start of the phrase the stream is decoding
    private var fed = 0  // samples of that phrase pushed to the stream
    private var lastRead = 0  // samples of the open phrase at its last draft

    /// A live session on a transcriber.
    ///
    /// - Parameters:
    ///   - method: `.stream` (models with streaming; `supportsStreaming`) or `.draft`.
    ///   - chunk, right: the streaming window (`.stream` only; see `makeStreamSession`).
    ///   - mode, speakerEmbedding, vocabulary: as for `transcribe`, fixed for the session.
    ///   - phrases: the split into phrases; the method's defaults fill what it leaves nil.
    ///   - readInterval: seconds of new audio between draft re-reads (`.draft`); nil: no
    ///     drafts, only commits.
    ///   - keepAudio: committed phrases keep their audio.
    ///
    /// Throws, before any audio, what the model cannot do: streaming (or this window), the
    /// mode, the voiceprint or the vocabulary.
    public convenience init(
        transcriber asr: HaasTranscriber, method: LiveMethod = .stream, chunk: Int? = nil, right: Int? = nil,
        mode: String? = nil, speakerEmbedding: [Float]? = nil, vocabulary: Vocabulary? = nil,
        phrases: PhraseConfig = PhraseConfig(), readInterval: Double? = LiveSession.defaultReadInterval,
        keepAudio: Bool = false
    ) throws {
        try Self.check(method: method, phrases: phrases, readInterval: readInterval)
        var makeStream: (() throws -> any LiveStream)?
        switch method {
        case .stream:
            let open = {
                try asr.makeStreamSession(
                    chunk: chunk, right: right, mode: mode, speakerEmbedding: speakerEmbedding,
                    vocabulary: vocabulary)
            }
            _ = try open()
            makeStream = open
        case .draft:
            if chunk != nil || right != nil {
                throw HaasError.invalidInput("chunk and right are for the stream method")
            }
            try asr.checkOptions(mode: mode, speakerEmbedding: speakerEmbedding, vocabulary: vocabulary)
        }
        try self.init(
            method: method, sampleRate: asr.config.sampleRate, phrases: phrases, readInterval: readInterval,
            keepAudio: keepAudio,
            read: { audio in
                try await asr.transcribe(
                    audio, mode: mode, speakerEmbedding: speakerEmbedding, vocabulary: vocabulary)
            },
            openStream: makeStream)
    }

    /// A live session on any recognizer: `read` transcribes one phrase offline, and, for
    /// `.stream`, `openStream` starts a stream for a phrase.
    public init(
        method: LiveMethod = .stream, sampleRate: Int = 16_000, phrases: PhraseConfig = PhraseConfig(),
        readInterval: Double? = LiveSession.defaultReadInterval, keepAudio: Bool = false,
        read: @escaping ([Float]) async throws -> String, openStream: (() throws -> any LiveStream)? = nil
    ) throws {
        if method == .stream && openStream == nil {
            throw HaasError.invalidInput("the stream method needs openStream")
        }
        try Self.check(method: method, phrases: phrases, readInterval: readInterval)
        self.method = method
        self.sampleRate = sampleRate
        self.readInterval = readInterval
        self.keepAudio = keepAudio
        self.segmenter = try PhraseSegmenter(config: phrases.forMethod(method), sampleRate: sampleRate)
        self.frame = Int(PhraseConfig.frameSeconds * Double(sampleRate))
        self.read = read
        self.makeStream = openStream
    }

    /// Throws for options a session cannot run with.
    private static func check(method: LiveMethod, phrases: PhraseConfig, readInterval: Double?) throws {
        try phrases.validate()
        if method == .stream, let search = phrases.forMethod(method).cutSearchSeconds, search > 0 {
            // A stream has decoded its phrase up to the limit: a cut before it would repeat text.
            throw HaasError.invalidInput("method stream cuts phrases at maxSeconds: cutSearchSeconds must be 0")
        }
        if let readInterval, !(readInterval.isFinite && readInterval > 0) {
            throw HaasError.invalidInput("readInterval \(readInterval): positive seconds or nil")
        }
    }

    // MARK: Input

    /// Appends mono float32 samples at `sampleRate` and splits them into phrases;
    /// transcription waits for `step()`.
    public func push(_ samples: [Float]) throws {
        if done { throw HaasError.invalidInput("the session has ended") }
        input.append(contentsOf: samples)
        let whole = input.count - input.count % frame
        for start in stride(from: 0, to: whole, by: frame) {
            pushFrame(input[start..<(start + frame)])
        }
        input.removeFirst(whole)
    }

    private func pushFrame(_ frame: ArraySlice<Float>) {
        segmenter.push(frame)
        if segmenter.ended() {
            ended.append(segmenter.takePhrase())
            lastRead = 0
        }
    }

    // MARK: Work

    /// Does the next piece of work: commits a finished phrase, or streams or re-reads the
    /// open one. Returns whether any work was done; call it until it returns false. A
    /// phrase whose commit throws is kept, and the next call tries it again.
    @discardableResult
    public func step() async throws -> Bool {
        if let phrase = ended.first {
            try await commit(phrase)  // a phrase that fails stays for the next try
            ended.removeFirst()
            return true
        }
        guard segmenter.readable() else { return false }
        let audio = segmenter.audio
        if method == .stream {
            return try await streamOpen(audio, start: segmenter.startSeconds)
        }
        guard let readInterval, audio.count - lastRead >= Int(readInterval * Double(sampleRate)) else {
            return false
        }
        lastRead = audio.count
        draft = try await read(audio)
        return true
    }

    /// Transcribes everything pushed so far, ending the session; returns the final text.
    /// If it throws, the phrase it failed on is kept and a new call tries it again.
    public func flush() async throws -> String {
        if !done {
            if !input.isEmpty {
                pushFrame(input[...])
                input = []
            }
            // A short phrase cut off by the end is still read.
            while segmenter.hasSpeech() { ended.append(segmenter.takePhrase()) }
            while let phrase = ended.first {
                try await commit(phrase)
                ended.removeFirst()
            }
            done = true
        }
        return text
    }

    private func openStream(start: Double) throws -> any LiveStream {
        if let stream, streamStart == start { return stream }
        let opened = try makeStream!()
        stream = opened
        streamStart = start
        fed = 0
        return opened
    }

    private func streamOpen(_ audio: [Float], start: Double) async throws -> Bool {
        let stream = try openStream(start: start)
        if audio.count > fed {
            try stream.push(Array(audio[fed...]))
            fed = audio.count
        }
        return stream.ready ? try await stream.step(final: false) : false
    }

    private func commit(_ phrase: PhraseSegmenter.Phrase) async throws {
        let text: String
        switch method {
        case .stream:
            let stream = try openStream(start: phrase.startSeconds)
            if phrase.audio.count > fed {
                try stream.push(Array(phrase.audio[fed...]))
                fed = phrase.audio.count
            }
            text = try await stream.flush()
            self.stream = nil  // only once flushed: a failed flush is tried again
        case .draft:
            text = try await read(phrase.audio)
            draft = ""
        }
        if !text.isEmpty {
            committed += text
            phrases.append(LivePhrase(
                text: text, startSeconds: phrase.startSeconds, endSeconds: phrase.speechEndSeconds,
                audio: keepAudio ? phrase.audio : nil))
        }
    }

    // MARK: State

    /// The final transcript so far: the committed phrases, and with `.stream` the text the
    /// open phrase's stream has emitted.
    public var text: String {
        // A stream always belongs to the earliest phrase not yet committed.
        committed + (stream?.text ?? "")
    }

    /// The text of the earliest phrase not yet committed: its stream's text (`.stream`,
    /// final) or its draft (`.draft`).
    public var openText: String {
        stream?.text ?? draft
    }
}
