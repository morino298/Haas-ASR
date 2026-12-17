import CoreML
import Foundation

/// Speech to text with a converted Haas model directory (`convert.py`'s output).
///
///     let asr = try await HaasTranscriber.load(directory: modelDir)
///     let text = try await asr.transcribe(try loadAudio(url: wav))
///
/// Not thread-safe: use one instance per task (models are shared by Core ML's cache).
public final class HaasTranscriber {
    public let config: ModelConfig
    /// Mode names, the default first; empty for a model without modes.
    public var modes: [String] { config.modes }
    public var hasSpeakerConditioning: Bool { config.speakerEmbeddingDim != nil }
    /// Whether the directory holds the speaker network, for `voiceprint(enrollment:)`.
    public var hasSpeakerNetwork: Bool { config.enrollmentSeconds != nil }
    /// Whether the directory supports unified buffered streaming (`makeStreamSession`, `transcribeStreaming`).
    public var supportsStreaming: Bool { config.streaming != nil }

    /// Seconds spent in each stage since loading, summed over calls.
    public struct Timings: Sendable {
        public var frontend = 0.0
        public var encoder = 0.0
        public var decoder = 0.0
    }
    public private(set) var timings = Timings()

    private let frontend: MelFrontend
    private let encoder: Encoder
    private let decoder: Decoder
    private let tokenizer: Tokenizer
    private let directory: URL
    private var speakerNetwork: SpeakerNetwork?  // loaded on the first enrollment
    private var textEncoder: TextEncoder?  // loaded on the first custom vocabulary
    private var boosting: (spellings: [String], alpha: Float, tree: BoostingTree)?  // the last one built

    // Long audio is cut into chunks of the longest window less `chunkMarginSeconds`, each
    // cut moved to the quietest 0.1 s within `searchSeconds` of its target.
    private static let searchSeconds = 2.0
    private static let quietWindowSeconds = 0.1
    private static let chunkMarginSeconds = 2.5
    /// The streaming chunk sizes offered, in encoder frames (`haas_asr.streaming.CHUNKS`).
    public static let streamChunks = [1, 2]

    /// How far from 1 a voiceprint's norm may be (haas_asr's rule).
    public static let voiceprintUnitTolerance: Float = 1e-3

    /// Core ML's compute units by the names command lines and settings use.
    public static let computeUnits: KeyValuePairs<String, MLComputeUnits> = [
        "all": .all, "cpuAndNeuralEngine": .cpuAndNeuralEngine, "cpuAndGPU": .cpuAndGPU, "cpuOnly": .cpuOnly,
    ]

    /// The compute units called `name` in `computeUnits`.
    public static func computeUnits(named name: String) throws -> MLComputeUnits {
        guard let units = computeUnits.first(where: { $0.key == name })?.value else {
            let names = computeUnits.map(\.key).joined(separator: ", ")
            throw HaasError.invalidInput("unknown compute units \(name); choose from \(names)")
        }
        return units
    }

    private init(
        config: ModelConfig, directory: URL, frontend: MelFrontend, encoder: Encoder, decoder: Decoder,
        tokenizer: Tokenizer
    ) {
        self.config = config
        self.directory = directory
        self.frontend = frontend
        self.encoder = encoder
        self.decoder = decoder
        self.tokenizer = tokenizer
    }

    /// Loads a model directory. The encoder runs on `computeUnits`; the decoder on the CPU;
    /// the speaker network (`voiceprint(enrollment:)`) on the GPU.
    /// Encoder windows are loaded when first needed; see `prepare()`.
    public static func load(directory: URL, computeUnits: MLComputeUnits = .all) async throws -> HaasTranscriber {
        let config = try ModelConfig.load(from: directory)
        let frontend = try MelFrontend(directory: directory, config: config.mel)
        let tokenizer = try Tokenizer(directory: directory, punctuation: config.punctuation)
        let encoderURL = try await ModelStore.compiledModel(named: "encoder", in: directory)
        let decoder = try Decoder.load(directory: directory, config: config)
        let encoder = Encoder(url: encoderURL, config: config, computeUnits: computeUnits)
        return HaasTranscriber(
            config: config, directory: directory, frontend: frontend, encoder: encoder, decoder: decoder,
            tokenizer: tokenizer)
    }

    /// Whether the directory supports custom vocabularies (`transcribe(_:vocabulary:)`):
    /// it holds `tokenizer.json`, which the converter writes for the tokenizers it supports.
    public var supportsVocabulary: Bool {
        FileManager.default.fileExists(atPath: directory.appendingPathComponent("tokenizer.json").path)
    }

    /// The voiceprint of an enrollment: mono float32 audio at `config.sampleRate` of one
    /// speaker alone, of a length within `config.enrollmentSeconds`. Pass it to
    /// `transcribe(_:speakerEmbedding:)`. The voiceprint is unit length; to combine several
    /// enrollments of one speaker, average their voiceprints and normalise the average to
    /// unit length before passing it.
    public func voiceprint(enrollment audio: [Float]) async throws -> [Float] {
        if speakerNetwork == nil {
            speakerNetwork = try await SpeakerNetwork.load(directory: directory, config: config)
        }
        return try speakerNetwork!.voiceprint(audio)
    }

    /// Loads and warms up the encoder ahead of use: every window (by default), or with
    /// `streaming` the function a stream with `chunk` and `right` (default: the model's)
    /// runs on. The first load on the Neural Engine compiles each function, which takes
    /// seconds. Loaded functions stay in memory until `releaseEncoder` frees them.
    public func prepare(
        windows: [Int]? = nil, streaming: Bool = false, chunk: Int? = nil, right: Int? = nil
    ) async throws {
        if streaming {
            var fast = false
            if let sc = config.streaming {
                let r = right ?? sc.right
                let longest = (sc.left + (chunk ?? sc.chunk) + r) * config.subsampling
                fast = encoder.canUseFastStream(frames: longest, right: r)
            }
            try await encoder.prepareStream(fast: fast)
        } else {
            for window in windows ?? config.windows { try await encoder.prepare(window: window) }
        }
    }

    /// Frees the memory of loaded encoder functions: the offline windows, the streaming
    /// functions, or both. Every loaded function stays in memory until released, and on a
    /// device with little memory all of them together can use enough for the system to
    /// terminate the app, so release the kind you stop using. Do not call it while a
    /// transcription or a session's `step` or `flush` is running; a live session loads what
    /// it needs again on its next step.
    public func releaseEncoder(windows: Bool = true, streaming: Bool = true) {
        encoder.release(windows: windows, streaming: streaming)
    }

    /// Creates a live buffered streaming session (`StreamSession`), matching `haas_asr.StreamSession`.
    public func makeStreamSession(
        chunk: Int? = nil, right: Int? = nil, mode: String? = nil,
        speakerEmbedding: [Float]? = nil, vocabulary: Vocabulary? = nil
    ) throws -> StreamSession {
        guard let sc = config.streaming else {
            throw HaasError.unsupported("this model has no streaming")
        }
        let c = chunk ?? sc.chunk
        let r = right ?? sc.right
        if !Self.streamChunks.contains(c) {
            throw HaasError.invalidInput("chunk must be 1 or 2, got \(c)")
        }
        if let lo = sc.rights.min(), let hi = sc.rights.max(), r < lo || r > hi {
            throw HaasError.invalidInput("right \(r) is outside trained range \(lo)...\(hi)")
        }
        let modeIndex = try index(of: mode)
        let speaker = try speakerEmbedding.map { try checkVoiceprint($0, dimension: config.speakerEmbeddingDim) }
        let boost = try vocabulary.flatMap { $0.isEmpty ? nil : try boostingTree($0) }
        return StreamSession(
            config: config, frontend: frontend, encoder: encoder, decoder: decoder, tokenizer: tokenizer,
            left: sc.left, chunk: c, right: r, mode: modeIndex, speaker: speaker,
            vocabulary: boost != nil ? vocabulary : nil, boost: boost)
    }

    /// Transcribes `audio` with buffered streaming (`StreamSession`) and returns the final text.
    public func transcribeStreaming(
        _ audio: [Float], chunk: Int? = nil, right: Int? = nil, mode: String? = nil,
        speakerEmbedding: [Float]? = nil, vocabulary: Vocabulary? = nil
    ) async throws -> String {
        let session = try makeStreamSession(
            chunk: chunk, right: right, mode: mode, speakerEmbedding: speakerEmbedding, vocabulary: vocabulary)
        try session.push(audio)
        let text = try await session.flush()
        timings.frontend += session.timings.frontend
        timings.encoder += session.timings.encoder
        timings.decoder += session.timings.decoder
        return text
    }

    /// The text of mono float32 audio at `config.sampleRate`, of any length (long audio is
    /// cut at quiet points into chunks for the longest window).
    ///
    /// - Parameters:
    ///   - mode: one of `modes` (models with modes); nil for the default mode.
    ///   - vocabulary: words to boost while decoding and to write in their written form
    ///     (`supportsVocabulary`). As haas_asr does, each chunk is also decoded without
    ///     them, and a boosted change is kept only where it includes a whole listed word;
    ///     audio with no speech is not boosted.
    ///   - speakerEmbedding: the target speaker's voiceprint (models with speaker
    ///     conditioning). It must be unit length (within `voiceprintUnitTolerance`) and is
    ///     used as given; anything else is refused, as haas_asr does.
    public func transcribe(
        _ audio: [Float], mode: String? = nil, speakerEmbedding: [Float]? = nil, vocabulary: Vocabulary? = nil
    ) async throws -> String {
        let modeIndex = try index(of: mode)
        let speaker = try speakerEmbedding.map { try checkVoiceprint($0, dimension: config.speakerEmbeddingDim) }
        let boost = try vocabulary.flatMap { $0.isEmpty ? nil : try boostingTree($0) }
        var texts: [String] = []
        for range in chunks(audio) {
            var start = ContinuousClock.now
            let mel = try frontend.features(Array(audio[range]))
            guard mel.frames > 0 else { continue }
            timings.frontend += seconds(since: start)
            let window = try encoder.window(forFrames: mel.frames)
            try await encoder.prepare(window: window)  // a first load is not encoder time
            start = ContinuousClock.now
            let encoded = try await encoder.encode(mel: mel.values, frames: mel.frames, speaker: speaker)
            timings.encoder += seconds(since: start)
            start = ContinuousClock.now
            let labels = decoder.decode(projected: encoded.projected, frames: encoded.frames, mode: modeIndex)
            if let boost, let vocabulary {
                let boosted = decoder.decode(
                    projected: encoded.projected, frames: encoded.frames, mode: modeIndex, boost: boost)
                texts.append(BoostingGuard.choose(
                    plain: tokenizer.text(labels), boosted: tokenizer.text(boosted),
                    speech: BoostingGuard.hasSpeech(audio[range], sampleRate: config.sampleRate),
                    vocabulary: vocabulary))
            } else {
                texts.append(tokenizer.text(labels))
            }
            timings.decoder += seconds(since: start)
        }
        return texts.joined()
    }

    /// Throws what `transcribe` would throw for these options before reading any audio: an
    /// unknown mode, a voiceprint the model cannot take, or a vocabulary it cannot boost.
    func checkOptions(mode: String?, speakerEmbedding: [Float]?, vocabulary: Vocabulary?) throws {
        _ = try index(of: mode)
        _ = try speakerEmbedding.map { try checkVoiceprint($0, dimension: config.speakerEmbeddingDim) }
        _ = try vocabulary.flatMap { $0.isEmpty ? nil : try boostingTree($0) }
    }

    /// The tree for `vocabulary`, kept for the next calls with the same words.
    private func boostingTree(_ vocabulary: Vocabulary) throws -> BoostingTree {
        if let boosting, boosting.spellings == vocabulary.spellings, boosting.alpha == vocabulary.alpha {
            return boosting.tree
        }
        if textEncoder == nil {
            let url = directory.appendingPathComponent("tokenizer.json")
            guard FileManager.default.fileExists(atPath: url.path) else {
                throw HaasError.missingFile("tokenizer.json in \(directory.path): custom vocabularies need it")
            }
            let encoder = try TextEncoder(contentsOf: url)
            guard encoder.vocabularySize == config.blankID else {
                throw HaasError.unsupported("tokenizer.json has \(encoder.vocabularySize) pieces, the model \(config.blankID)")
            }
            textEncoder = encoder
        }
        let tree = BoostingTree(vocabulary: vocabulary, encoder: textEncoder!)
        boosting = (vocabulary.spellings, vocabulary.alpha, tree)
        return tree
    }

    private func chunks(_ audio: [Float]) -> [Range<Int>] {
        if frontend.validFrames(samples: audio.count) <= encoder.longestWindow { return [0..<audio.count] }
        let rate = Double(config.sampleRate)
        let longest = Double(encoder.longestWindow * config.mel.hop) / rate
        return splitAtQuietPoints(
            audio,
            chunk: Int((longest - Self.chunkMarginSeconds) * rate),
            search: Int(Self.searchSeconds * rate),
            window: Int(Self.quietWindowSeconds * rate))
    }

    private func index(of mode: String?) throws -> Int {
        guard let mode else { return 0 }
        guard let i = config.modes.firstIndex(of: mode) else {
            throw HaasError.invalidInput("unknown mode \(mode); this model's modes are \(config.modes)")
        }
        return i
    }
}

/// Returns `voiceprint` unchanged if a model with `dimension`-sized speaker conditioning
/// (`config.speakerEmbeddingDim`; nil: none) can take it: the right size and unit length.
/// Throws otherwise; a voiceprint is never re-normalised.
public func checkVoiceprint(_ voiceprint: [Float], dimension: Int?) throws -> [Float] {
    guard let dimension else { throw HaasError.invalidInput("this model has no speaker conditioning") }
    guard voiceprint.count == dimension else {
        throw HaasError.invalidInput("a voiceprint has \(dimension) values, got \(voiceprint.count)")
    }
    let norm = voiceprint.reduce(Float(0)) { $0 + $1 * $1 }.squareRoot()
    let tolerance = HaasTranscriber.voiceprintUnitTolerance
    guard abs(norm - 1) <= tolerance else {
        throw HaasError.invalidInput(
            "a voiceprint must be unit length (norm 1 within \(tolerance)), got norm \(norm)")
    }
    return voiceprint
}

/// Seconds from `start` to now.
func seconds(since start: ContinuousClock.Instant) -> Double {
    (ContinuousClock.now - start) / .seconds(1)
}
