import Foundation

/// `config.json` of a converted model directory (written by `convert.py`).
public struct ModelConfig: Decodable, Sendable {
    public struct Mel: Decodable, Sendable {
        public let nFFT: Int
        public let hop: Int
        public let preemph: Float
        public let logGuard: Float
        public let stdEps: Float
        public let nMels: Int

        enum CodingKeys: String, CodingKey {
            case nFFT = "n_fft", hop, preemph, logGuard = "log_guard", stdEps = "std_eps"
            case nMels = "n_mels"
        }
    }

    public struct Streaming: Decodable, Sendable {
        /// Mel frames of the `stream` encoder function's window, which holds every step.
        public let window: Int
        /// Mel frames of the `stream_fast` function's window, for the low-latency steps.
        public let fastWindow: Int
        public let left: Int
        public let chunk: Int
        public let right: Int
        public let chunks: [Int]
        public let rights: [Int]
        public let convRightPad: Int

        enum CodingKeys: String, CodingKey {
            case window, fastWindow = "fast_window", left, chunk, right, chunks, rights
            case convRightPad = "conv_right_pad"
        }
    }

    public let format: Int
    public let model: String
    public let precision: String
    public let sampleRate: Int
    public let mel: Mel
    public let subsampling: Int
    /// Encoder input windows in mel frames; the encoder has one function per window.
    public let windows: [Int]
    public let encoderDim: Int
    public let jointDim: Int
    public let blankID: Int
    public let durations: [Int]
    public let maxSymbols: Int?
    /// Mode names, the default first (index 0); empty for a model without modes.
    public let modes: [String]
    public let speakerEmbeddingDim: Int?
    /// Shortest and longest enrollment in seconds, for a directory with the speaker network.
    public let enrollmentSeconds: [Double]?
    /// Unified streaming window configuration, for models trained for streaming.
    public let streaming: Streaming?
    public let punctuation: [String]

    enum CodingKeys: String, CodingKey {
        case format, model, precision, sampleRate = "sample_rate", mel, subsampling, windows
        case encoderDim = "encoder_dim", jointDim = "joint_dim", blankID = "blank_id"
        case durations, maxSymbols = "max_symbols", modes
        case speakerEmbeddingDim = "speaker_embedding_dim", enrollmentSeconds = "enrollment_seconds"
        case streaming, punctuation
    }

    static let supportedFormat = 1

    public static func load(from directory: URL) throws -> ModelConfig {
        let data = try Data(contentsOf: directory.appendingPathComponent("config.json"))
        let config = try JSONDecoder().decode(ModelConfig.self, from: data)
        guard config.format == supportedFormat else {
            throw HaasError.unsupported("model format \(config.format); this library reads format \(supportedFormat)")
        }
        return config
    }
}

public enum HaasError: Error, CustomStringConvertible {
    case missingFile(String)
    case unsupported(String)
    case invalidInput(String)
    /// Core ML could not compile or load a model; the message includes the free storage.
    case loadFailed(String)

    public var description: String {
        switch self {
        case .missingFile(let s): return "missing file: \(s)"
        case .unsupported(let s): return "unsupported: \(s)"
        case .invalidInput(let s): return "invalid input: \(s)"
        case .loadFailed(let s): return s
        }
    }
}
