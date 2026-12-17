import CoreML
import Foundation
import HaasCoreML

let usage = """
    usage: haas-coreml <model dir> <audio> [<audio> ...] [--mode <name>]
                       [--speaker <voiceprint.f32> | --enroll <audio> [--save-voiceprint <out.f32>]]
                       [--word <written form=reading,...> ...] [--alpha <strength>]
                       [--stream [--chunk <frames>] [--right <frames>]]
                       [--compute-units all|cpuAndNeuralEngine|cpuAndGPU|cpuOnly] [--timing]
           haas-coreml <model dir> --enroll <audio> --save-voiceprint <out.f32>

    Transcribes audio files (WAV or any format Core Audio reads; mono 16 kHz needs no
    resampling) with a Core ML model directory written by convert.py. One file prints its
    text; several print "<file>\\t<text>" per line. --timing reports load and
    transcription times on stderr.

    Models with speaker conditioning follow one speaker: --speaker reads a voiceprint (raw
    little-endian float32 values, unit length; anything else is refused); --enroll computes
    it from a recording of that speaker alone with the model directory's speaker network,
    and --save-voiceprint writes it.

    --word (repeatable) adds a word to a custom vocabulary: its written form, then
    optionally "=" and the readings Haas may write it as, comma-separated (Haas=ハース).
    The words are boosted while decoding and written in their written form; --alpha sets
    the boosting strength (default: auto by vocabulary size, 2.0 down to 1.25).

    --stream transcribes with buffered streaming (models with streaming), as live audio
    would be; --chunk and --right set the chunk and the right context in encoder frames
    (80 ms each; default: the model's).
    """

struct Options {
    var modelDir = URL(fileURLWithPath: ".")
    var audio: [URL] = []
    var mode: String?
    var speaker: URL?
    var enroll: URL?
    var saveVoiceprint: URL?
    var computeUnits: MLComputeUnits = .all
    var timing = false
    var words: [String] = []
    var alpha: Float?
    var stream = false
    var chunk: Int?
    var right: Int?
}

func parse(_ args: [String]) throws -> Options {
    var options = Options()
    var positional: [String] = []
    var i = 0
    func value() throws -> String {
        i += 1
        guard i < args.count else { throw HaasError.invalidInput("\(args[i - 1]) needs a value") }
        return args[i]
    }
    func number<T: LosslessStringConvertible & Comparable>(atLeast low: T, _ what: String) throws -> T {
        let option = args[i]
        guard let n = T(try value()), n >= low else { throw HaasError.invalidInput("\(option) takes \(what)") }
        return n
    }
    while i < args.count {
        switch args[i] {
        case "--mode": options.mode = try value()
        case "--speaker": options.speaker = URL(fileURLWithPath: try value())
        case "--enroll": options.enroll = URL(fileURLWithPath: try value())
        case "--save-voiceprint": options.saveVoiceprint = URL(fileURLWithPath: try value())
        case "--compute-units": options.computeUnits = try HaasTranscriber.computeUnits(named: try value())
        case "--timing": options.timing = true
        case "--word": options.words.append(try value())
        case "--alpha":
            let text = try value()
            guard let a = Float(text), a.isFinite, a > 0 else { throw HaasError.invalidInput("--alpha takes a positive number") }
            options.alpha = a
        case "--stream": options.stream = true
        case "--chunk": options.chunk = try number(atLeast: 1, "a positive integer")
        case "--right": options.right = try number(atLeast: 0, "a non-negative integer")
        case "-h", "--help": print(usage); exit(0)
        default: positional.append(args[i])
        }
        i += 1
    }
    if options.speaker != nil && options.enroll != nil {
        throw HaasError.invalidInput("give --speaker or --enroll, not both")
    }
    if options.saveVoiceprint != nil && options.enroll == nil {
        throw HaasError.invalidInput("--save-voiceprint needs --enroll")
    }
    guard let modelDir = positional.first else { throw HaasError.invalidInput("need a model directory") }
    guard positional.count >= 2 || options.saveVoiceprint != nil else {
        throw HaasError.invalidInput("need an audio file")
    }
    options.modelDir = URL(fileURLWithPath: modelDir)
    options.audio = positional.dropFirst().map { URL(fileURLWithPath: $0) }
    return options
}

func stderr(_ line: String) { FileHandle.standardError.write(Data((line + "\n").utf8)) }

func run() async throws {
    let options = try parse(Array(CommandLine.arguments.dropFirst()))
    let clock = ContinuousClock()
    // Checked before the (slow) model load, so that a wrong file fails at once.
    let dimension = try ModelConfig.load(from: options.modelDir).speakerEmbeddingDim
    var speaker = try options.speaker.map { try checkVoiceprint(readFloat32(contentsOf: $0), dimension: dimension) }
    let vocabulary = options.words.isEmpty ? nil : try Vocabulary.parse(options.words, alpha: options.alpha)

    let loadStart = clock.now
    let asr = try await HaasTranscriber.load(directory: options.modelDir, computeUnits: options.computeUnits)
    // Every window up front, so that the timings below are warm.
    if options.timing {
        try await asr.prepare(streaming: options.stream, chunk: options.chunk, right: options.right)
    }
    let load = clock.now - loadStart

    if let enrollment = options.enroll {
        let audio = try loadAudio(url: enrollment, sampleRate: asr.config.sampleRate)
        let start = clock.now
        let voiceprint = try await asr.voiceprint(enrollment: audio)
        if options.timing { stderr(String(format: "enrollment %.3f s", seconds(clock.now - start))) }
        if let output = options.saveVoiceprint {
            try voiceprint.withUnsafeBufferPointer { Data(buffer: $0) }.write(to: output)
        }
        speaker = voiceprint
    }

    var audioSeconds = 0.0
    var busy = Duration.zero
    for url in options.audio {
        let audio = try loadAudio(url: url, sampleRate: asr.config.sampleRate)
        let start = clock.now
        let text: String
        if options.stream {
            text = try await asr.transcribeStreaming(
                audio, chunk: options.chunk, right: options.right,
                mode: options.mode, speakerEmbedding: speaker, vocabulary: vocabulary)
        } else {
            text = try await asr.transcribe(
                audio, mode: options.mode, speakerEmbedding: speaker, vocabulary: vocabulary)
        }
        busy += clock.now - start
        audioSeconds += Double(audio.count) / Double(asr.config.sampleRate)
        print(options.audio.count == 1 ? text : "\(url.path)\t\(text)")
    }
    if options.timing && !options.audio.isEmpty {
        stderr(String(format: "load %.2f s; %d files, %.1f s of audio in %.3f s: RTFx %.1f",
                      seconds(load), options.audio.count, audioSeconds, seconds(busy), audioSeconds / seconds(busy)))
        let t = asr.timings
        stderr(String(format: "frontend %.3f s, encoder %.3f s, decoder %.3f s", t.frontend, t.encoder, t.decoder))
    }
}

func seconds(_ d: Duration) -> Double { d / .seconds(1) }

do {
    try await run()
} catch {
    stderr("error: \(error)\n\n\(usage)")
    exit(1)
}
