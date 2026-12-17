import CoreML
import Foundation

/// The speaker network (`speaker.mlpackage`): a voiceprint from a recording of one
/// speaker's voice alone (an enrollment), for `HaasTranscriber.transcribe(_:speakerEmbedding:)`.
///
/// It runs in float32, on the GPU where Core ML places it there: the Neural Engine computes
/// in float16, which changes a voiceprint, and the CPU path needs much more memory for the
/// network's flexible input length than an iPhone may give an app.
final class SpeakerNetwork {
    private let model: MLModel
    private let samples: ClosedRange<Int>

    private init(model: MLModel, samples: ClosedRange<Int>) {
        self.model = model
        self.samples = samples
    }

    static func load(directory: URL, config: ModelConfig) async throws -> SpeakerNetwork {
        guard let seconds = config.enrollmentSeconds, seconds.count == 2 else {
            throw HaasError.unsupported("this model directory has no speaker network")
        }
        let url = try await ModelStore.compiledModel(named: "speaker", in: directory)
        let model = try await ModelStore.load(url, computeUnits: .cpuAndGPU)
        let rate = Double(config.sampleRate)
        let samples = Int((seconds[0] * rate).rounded())...Int((seconds[1] * rate).rounded())
        return SpeakerNetwork(model: model, samples: samples)
    }

    /// The unit-length voiceprint of mono float32 audio at the model's sample rate.
    func voiceprint(_ audio: [Float]) throws -> [Float] {
        guard samples.contains(audio.count) else {
            throw HaasError.invalidInput(
                "an enrollment takes \(samples.lowerBound) to \(samples.upperBound) samples, got \(audio.count)")
        }
        let input = try MLMultiArray(shape: [1, NSNumber(value: audio.count)], dataType: .float32)
        input.withUnsafeMutableBufferPointer(ofType: Float.self) { dst, _ in
            _ = dst.update(fromContentsOf: audio)
        }
        let output = try model.prediction(from: MLDictionaryFeatureProvider(dictionary: ["audio": input]))
        guard let voiceprint = output.featureValue(for: "voiceprint")?.multiArrayValue,
            voiceprint.dataType == .float32
        else {
            throw HaasError.unsupported("the speaker network has no float32 voiceprint output")
        }
        let stride = voiceprint.strides.last!.intValue
        var values = [Float](repeating: 0, count: voiceprint.count)
        voiceprint.withUnsafeBufferPointer(ofType: Float.self) { src in
            for i in values.indices { values[i] = src[i * stride] }
        }
        return values
    }
}
