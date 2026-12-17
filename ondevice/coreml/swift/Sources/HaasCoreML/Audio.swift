import AVFoundation
import Foundation

/// Reads an audio file (WAV, or any format Core Audio reads: FLAC, CAF, M4A, ...) as mono
/// float32 at `sampleRate`. Channels are averaged; other rates are converted with
/// AVAudioConverter (16 kHz input avoids resampling, which may differ slightly from the
/// Python package's).
public func loadAudio(url: URL, sampleRate: Int = 16_000) throws -> [Float] {
    let file = try AVAudioFile(forReading: url, commonFormat: .pcmFormatFloat32, interleaved: false)
    let source = file.processingFormat
    guard file.length > 0 else { return [] }
    guard let buffer = AVAudioPCMBuffer(pcmFormat: source, frameCapacity: 1 << 16) else {
        throw HaasError.invalidInput("cannot read \(url.lastPathComponent)")
    }
    // One read can return fewer frames than asked for: read until the end of the file.
    var mono: [Float] = []
    mono.reserveCapacity(Int(file.length))
    while file.framePosition < file.length {
        try file.read(into: buffer)
        if buffer.frameLength == 0 { break }
        mono += average(buffer)
    }
    if Int(source.sampleRate) == sampleRate { return mono }
    return try resample(mono, from: source.sampleRate, to: Double(sampleRate))
}

private func average(_ buffer: AVAudioPCMBuffer) -> [Float] {
    let n = Int(buffer.frameLength), channels = Int(buffer.format.channelCount)
    var out = [Float](repeating: 0, count: n)
    for c in 0..<channels {
        let data = buffer.floatChannelData![c]
        for i in 0..<n { out[i] += data[i] }
    }
    if channels > 1 { for i in 0..<n { out[i] /= Float(channels) } }
    return out
}

private func resample(_ samples: [Float], from source: Double, to target: Double) throws -> [Float] {
    guard let inFormat = AVAudioFormat(standardFormatWithSampleRate: source, channels: 1),
          let outFormat = AVAudioFormat(standardFormatWithSampleRate: target, channels: 1),
          let converter = AVAudioConverter(from: inFormat, to: outFormat),
          let input = AVAudioPCMBuffer(pcmFormat: inFormat, frameCapacity: AVAudioFrameCount(samples.count))
    else { throw HaasError.unsupported("cannot resample \(source) Hz to \(target) Hz") }
    input.frameLength = AVAudioFrameCount(samples.count)
    samples.withUnsafeBufferPointer { input.floatChannelData![0].update(from: $0.baseAddress!, count: samples.count) }
    let capacity = AVAudioFrameCount(Double(samples.count) * target / source) + 1024
    guard let output = AVAudioPCMBuffer(pcmFormat: outFormat, frameCapacity: capacity) else {
        throw HaasError.unsupported("cannot allocate the resampled audio")
    }
    var fed = false
    var error: NSError?
    converter.convert(to: output, error: &error) { _, status in
        if fed {
            status.pointee = .endOfStream
            return nil
        }
        fed = true
        status.pointee = .haveData
        return input
    }
    if let error { throw error }
    return Array(UnsafeBufferPointer(start: output.floatChannelData![0], count: Int(output.frameLength)))
}

/// Cuts long audio into chunks for the encoder's longest window, each cut placed at the
/// quietest short span near its target (as `haas_asr.longform.split_at_quiet_points`).
/// Returns sample ranges that cover the audio without gaps.
public func splitAtQuietPoints(
    _ audio: [Float], chunk: Int, search: Int, window: Int
) -> [Range<Int>] {
    var bounds: [Range<Int>] = []
    var start = 0
    while audio.count - start > chunk {
        let target = start + chunk
        let low = max(start + chunk / 2, target - search)
        let high = min(audio.count - window, target + search)
        var cut = target
        if high > low { cut = low + quietestWindow(audio[low..<(high + window)], window) + window / 2 }
        bounds.append(start..<cut)
        start = cut
    }
    if start < audio.count { bounds.append(start..<audio.count) }
    return bounds
}

/// The offset in `audio` of its lowest-energy `window` samples (the first, on a tie).
/// `audio` holds at least `window` samples.
func quietestWindow(_ audio: ArraySlice<Float>, _ window: Int) -> Int {
    var energy = [Double](repeating: 0, count: audio.count + 1)
    for (i, x) in audio.enumerated() { energy[i + 1] = energy[i] + Double(x) * Double(x) }
    var best = 0, bestEnergy = Double.infinity
    for i in 0...(audio.count - window) where energy[i + window] - energy[i] < bestEnergy {
        best = i
        bestEnergy = energy[i + window] - energy[i]
    }
    return best
}
