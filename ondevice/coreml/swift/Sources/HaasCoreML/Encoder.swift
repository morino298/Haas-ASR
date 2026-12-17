import Accelerate
import CoreML
import Foundation

/// The encoder: one Core ML function per fixed input window (`window_<mel frames>`), and for
/// models with streaming the functions `stream` and `stream_fast`. A clip is padded to the
/// smallest window that holds it; the model masks the padding, so the window does not change
/// the result. Input `MLMultiArray` buffers are preallocated per function and reused across
/// calls.
final class Encoder {
    private typealias Function<Buffers> = (model: MLModel, buffers: Buffers)

    private let url: URL
    private let config: ModelConfig
    private let computeUnits: MLComputeUnits
    private var windows: [Int: Function<EncoderBuffers>] = [:]
    private var stream: Function<StreamBuffers>?
    private var streamFast: Function<StreamBuffers>?

    init(url: URL, config: ModelConfig, computeUnits: MLComputeUnits) {
        self.url = url
        self.config = config
        self.computeUnits = computeUnits
    }

    var longestWindow: Int { config.windows.last ?? 0 }

    /// Whether `stream_fast` serves a step of `frames` mel frames with `right` frames of
    /// right context: it has no convolution mask, so the right context must cover the
    /// convolution's right padding, and its window is shorter than `stream`'s.
    func canUseFastStream(frames: Int, right: Int) -> Bool {
        guard let streaming = config.streaming else { return false }
        return right >= streaming.convRightPad && frames <= streaming.fastWindow
    }

    func window(forFrames frames: Int) throws -> Int {
        guard let window = config.windows.first(where: { $0 >= frames }) else {
            throw HaasError.invalidInput("\(frames) mel frames exceed the longest window, \(longestWindow)")
        }
        return window
    }

    /// Loads the function for `window` and runs it once, so that a later call is warm.
    func prepare(window: Int) async throws {
        if windows[window] != nil { return }
        let model = try await ModelStore.load(url, function: "window_\(window)", computeUnits: computeUnits)
        let buffers = try EncoderBuffers(
            nMels: config.mel.nMels, window: window, speakerDim: config.speakerEmbeddingDim)
        windows[window] = (model, buffers)
        buffers.fill(mel: silence, frames: 1, speaker: nil)
        _ = try run(model, buffers)
    }

    /// Loads a streaming function (`stream_fast` if `fast`, else `stream`) and runs it once,
    /// so that a later call is warm.
    func prepareStream(fast: Bool = false) async throws {
        guard let streaming = config.streaming else {
            throw HaasError.unsupported("this model has no streaming")
        }
        if (fast ? streamFast : stream) != nil { return }
        let window = fast ? streaming.fastWindow : streaming.window
        let model = try await ModelStore.load(
            url, function: fast ? "stream_fast" : "stream", computeUnits: computeUnits)
        let buffers = try StreamBuffers(
            nMels: config.mel.nMels, window: window, tEnc: window / config.subsampling,
            rightPad: fast ? 0 : max(streaming.convRightPad, 1), speakerDim: config.speakerEmbeddingDim)
        if fast { streamFast = (model, buffers) } else { stream = (model, buffers) }
        buffers.fill(
            mel: silence, frames: 1, left: streaming.left, chunk: streaming.chunk,
            right: fast ? max(streaming.right, streaming.convRightPad) : streaming.right,
            offset: 0, speaker: nil)
        _ = try run(model, buffers)
    }

    /// Drops the loaded window functions and/or streaming functions; a later call loads
    /// them again.
    func release(windows releaseWindows: Bool, streaming releaseStreaming: Bool) {
        if releaseWindows { windows = [:] }
        if releaseStreaming {
            stream = nil
            streamFast = nil
        }
    }

    /// `encoded_projected`, [frames, jointDim] row-major, of mel features [nMels, frames].
    func encode(mel: [Float], frames: Int, speaker: [Float]?) async throws -> (projected: [Float], frames: Int) {
        let window = try window(forFrames: frames)
        try await prepare(window: window)
        let (model, buffers) = windows[window]!
        buffers.fill(mel: mel, frames: frames, speaker: speaker)
        return try run(model, buffers)
    }

    /// One step of buffered streaming: `encoded_projected` of the step's mel features, whose
    /// chunk starts `offset` encoder frames in, with the step's attention (and convolution)
    /// masks.
    func encodeStream(
        mel: [Float], frames: Int, left: Int, chunk: Int, right: Int, offset: Int, speaker: [Float]?,
        useFast: Bool
    ) async throws -> (projected: [Float], frames: Int) {
        guard let streaming = config.streaming, frames <= streaming.window else {
            throw HaasError.invalidInput("\(frames) mel frames exceed the streaming window")
        }
        let fast = useFast && canUseFastStream(frames: frames, right: right)
        try await prepareStream(fast: fast)
        let (model, buffers) = (fast ? streamFast : stream)!
        buffers.fill(mel: mel, frames: frames, left: left, chunk: chunk, right: right, offset: offset, speaker: speaker)
        return try run(model, buffers)
    }

    /// One mel frame of zeros, for warming up.
    private var silence: [Float] { [Float](repeating: 0, count: config.mel.nMels) }

    private func run(_ model: MLModel, _ buffers: EncoderBuffers) throws -> (projected: [Float], frames: Int) {
        let output = try model.prediction(from: buffers.provider)
        let projected = output.featureValue(for: "encoded_projected")!.multiArrayValue!
        let count = output.featureValue(for: "encoded_length")!.multiArrayValue![0].intValue
        let dim = config.jointDim
        var values = [Float](repeating: 0, count: count * dim)
        copyRows(projected, rows: count, columns: dim, into: &values)
        return (values, count)
    }
}

/// The inputs of an encoder function, allocated once: the mel window, its valid length and,
/// for models with speaker conditioning, the voiceprint and its weight.
private class EncoderBuffers {
    let nMels: Int
    let mel: MLMultiArray
    let length: MLMultiArray
    let speakerEmbedding: MLMultiArray?
    let speakerWeight: MLMultiArray?
    let provider: MLDictionaryFeatureProvider

    /// `more`: the function's other inputs, by name.
    init(nMels: Int, window: Int, speakerDim: Int?, more: [String: MLMultiArray] = [:]) throws {
        self.nMels = nMels
        self.mel = try MLMultiArray(shape: [1, NSNumber(value: nMels), NSNumber(value: window)], dataType: .float32)
        self.length = int32Array([0])
        var features = more.mapValues { MLFeatureValue(multiArray: $0) }
        features["mel"] = MLFeatureValue(multiArray: mel)
        features["length"] = MLFeatureValue(multiArray: length)
        if let dim = speakerDim {
            let emb = try MLMultiArray(shape: [1, NSNumber(value: dim)], dataType: .float32)
            let w = try MLMultiArray(shape: [1], dataType: .float32)
            self.speakerEmbedding = emb
            self.speakerWeight = w
            features["speaker_embedding"] = MLFeatureValue(multiArray: emb)
            features["speaker_weight"] = MLFeatureValue(multiArray: w)
        } else {
            self.speakerEmbedding = nil
            self.speakerWeight = nil
        }
        self.provider = try MLDictionaryFeatureProvider(dictionary: features)
    }

    func fill(mel srcMel: [Float], frames: Int, speaker: [Float]?) {
        let nMels = self.nMels
        let window = mel.shape[2].intValue
        precondition(frames >= 0 && frames <= window && srcMel.count >= nMels * frames)
        mel.withUnsafeMutableBufferPointer(ofType: Float.self) { dst, strides in
            let rowStride = strides[1]
            let base = dst.baseAddress!
            memset(base, 0, dst.count * MemoryLayout<Float>.size)
            srcMel.withUnsafeBufferPointer { src in
                let sBase = src.baseAddress!
                for m in 0..<nMels {
                    memcpy(base + m * rowStride, sBase + m * frames, frames * MemoryLayout<Float>.size)
                }
            }
        }
        length[0] = NSNumber(value: Int32(frames))
        if let emb = speakerEmbedding, let w = speakerWeight {
            emb.withUnsafeMutableBufferPointer(ofType: Float.self) { dst, _ in
                if let speaker {
                    _ = dst.update(fromContentsOf: speaker)
                } else {
                    memset(dst.baseAddress!, 0, dst.count * MemoryLayout<Float>.size)
                }
            }
            w[0] = speaker == nil ? 0 : 1
        }
    }
}

/// The inputs of a streaming function: also the step's attention mask and, for `stream`
/// (`rightPad` > 0), its convolution mask.
private final class StreamBuffers: EncoderBuffers {
    let tEnc: Int
    let rightPad: Int
    let attnBlocked: MLMultiArray
    let convRightMask: MLMultiArray?
    private var lastMaskKey: (Int, Int, Int, Int)?

    init(nMels: Int, window: Int, tEnc: Int, rightPad: Int, speakerDim: Int?) throws {
        self.tEnc = tEnc
        self.rightPad = rightPad
        let attention = try MLMultiArray(
            shape: [1, NSNumber(value: tEnc), NSNumber(value: tEnc)], dataType: .float32)
        var more = ["attn_blocked": attention]
        var convolution: MLMultiArray?
        if rightPad > 0 {
            convolution = try MLMultiArray(
                shape: [1, NSNumber(value: rightPad), NSNumber(value: tEnc)], dataType: .float32)
            more["conv_right_mask"] = convolution
        }
        self.attnBlocked = attention
        self.convRightMask = convolution
        try super.init(nMels: nMels, window: window, speakerDim: speakerDim, more: more)
    }

    private static func floorDiv(_ a: Int, _ b: Int) -> Int {
        var q = a / b
        let r = a % b
        if r != 0 && ((r < 0) != (b < 0)) { q -= 1 }
        return q
    }

    func fill(
        mel srcMel: [Float], frames: Int, left: Int, chunk: Int, right: Int, offset: Int, speaker: [Float]?
    ) {
        fill(mel: srcMel, frames: frames, speaker: speaker)

        let key = (left, chunk, right, offset)
        if lastMaskKey == nil || lastMaskKey! != key {
            let rem = offset % chunk
            let T = tEnc
            attnBlocked.withUnsafeMutableBufferPointer(ofType: Float.self) { dst, strides in
                let rStride = strides[1]
                let cStride = strides[2]
                let base = dst.baseAddress!
                for i in 0..<T {
                    let cStart = Self.floorDiv(i - rem, chunk) * chunk + rem
                    let start = max(0, cStart - left)
                    let end = cStart + chunk - 1 + right
                    let row = base + i * rStride
                    for j in 0..<T {
                        row[j * cStride] = (j >= start && j <= end) ? 0.0 : 1.0
                    }
                }
            }
            if let convRightMask, rightPad > 0 {
                convRightMask.withUnsafeMutableBufferPointer(ofType: Float.self) { dst, strides in
                    let oStride = strides[1]
                    let tStride = strides[2]
                    let base = dst.baseAddress!
                    for o in 1...rightPad {
                        let row = base + (o - 1) * oStride
                        for t in 0..<T {
                            let cStart = Self.floorDiv(t - rem, chunk) * chunk + rem
                            let end = cStart + chunk - 1 + right
                            row[t * tStride] = (t + o > end && t + o < T) ? 1.0 : 0.0
                        }
                    }
                }
            }
            lastMaskKey = key
        }
    }
}

func int32Array(_ values: [Int32]) -> MLMultiArray {
    let array = try! MLMultiArray(shape: [NSNumber(value: values.count)], dataType: .int32)
    for (i, v) in values.enumerated() { array[i] = NSNumber(value: v) }
    return array
}

/// The first `rows` rows of a [1, R, columns] array as float32, whatever its storage type.
func copyRows(_ array: MLMultiArray, rows: Int, columns: Int, into values: inout [Float]) {
    guard rows > 0 && columns > 0 else { return }
    let rowStride = array.strides[1].intValue
    let columnStride = array.strides[2].intValue
    switch array.dataType {
    case .float32:
        array.withUnsafeBufferPointer(ofType: Float.self) { src in
            values.withUnsafeMutableBufferPointer { dst in
                let sBase = src.baseAddress!
                let dBase = dst.baseAddress!
                if columnStride == 1 && rowStride == columns {
                    memcpy(dBase, sBase, rows * columns * MemoryLayout<Float>.size)
                } else if columnStride == 1 {
                    for r in 0..<rows {
                        memcpy(dBase + r * columns, sBase + r * rowStride, columns * MemoryLayout<Float>.size)
                    }
                } else {
                    for r in 0..<rows {
                        for c in 0..<columns { dBase[r * columns + c] = sBase[r * rowStride + c * columnStride] }
                    }
                }
            }
        }
    #if arch(arm64)  // Swift has no Float16 on Intel Macs: they take the generic path below
    case .float16:
        array.withUnsafeBufferPointer(ofType: Float16.self) { src in
            values.withUnsafeMutableBufferPointer { dst in
                if columnStride == 1 && rowStride == columns {
                    var srcBuf = vImage_Buffer(
                        data: UnsafeMutableRawPointer(mutating: src.baseAddress!),
                        height: vImagePixelCount(rows), width: vImagePixelCount(columns),
                        rowBytes: columns * 2)
                    var dstBuf = vImage_Buffer(
                        data: dst.baseAddress!,
                        height: vImagePixelCount(rows), width: vImagePixelCount(columns),
                        rowBytes: columns * 4)
                    vImageConvert_Planar16FtoPlanarF(&srcBuf, &dstBuf, 0)
                } else {
                    for r in 0..<rows {
                        for c in 0..<columns { dst[r * columns + c] = Float(src[r * rowStride + c * columnStride]) }
                    }
                }
            }
        }
    #endif
    default:
        for r in 0..<rows {
            for c in 0..<columns {
                values[r * columns + c] = array[[0, NSNumber(value: r), NSNumber(value: c)]].floatValue
            }
        }
    }
}
