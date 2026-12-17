// The microphone, read live for TranscribeView.swift: captures audio at the model's sample
// rate (mono float32) and emits audio levels every 40 ms for the waveform. Add this file
// alongside TranscribeView.swift in an iOS app (included in the `haas-coreml-app` target).

import AVFoundation

final class LiveMicrophone: @unchecked Sendable {
    /// Called on an audio thread with the level of every 40 ms of audio: 0 for silence to 1
    /// for loud. Set it before `start`.
    var onLevel: ((Float) -> Void)?

    private let engine = AVAudioEngine()
    // The tap appends on an audio thread while the app reads the audio so far.
    private let lock = NSLock()
    private var samples: [Float] = []
    // Used on the audio thread only. Made from the first buffer's format, which can differ
    // from take to take (a headset plugged in between them).
    private var converter: AVAudioConverter?
    private var format: AVAudioFormat?

    func start(sampleRate: Int) throws {
        guard let format = AVAudioFormat(
            commonFormat: .pcmFormatFloat32, sampleRate: Double(sampleRate), channels: 1, interleaved: false)
        else { throw NSError(domain: "LiveMicrophone", code: 1) }
        self.format = format
        converter = nil
        lock.withLock { samples.removeAll(keepingCapacity: true) }
        let input = engine.inputNode
        guard input.outputFormat(forBus: 0).sampleRate > 0 else {
            throw NSError(domain: "LiveMicrophone", code: 2,
                          userInfo: [NSLocalizedDescriptionKey: "no microphone input"])
        }
        input.installTap(onBus: 0, bufferSize: 1024, format: nil) { [weak self] buffer, _ in
            self?.append(buffer)
        }
        engine.prepare()
        do {
            try engine.start()
        } catch {
            input.removeTap(onBus: 0)  // a second tap on the bus would raise
            throw error
        }
    }

    /// Stops listening; returns the whole recording.
    func stop() -> [Float] {
        engine.inputNode.removeTap(onBus: 0)
        engine.stop()
        return audioSoFar()
    }

    func audioSoFar() -> [Float] { lock.withLock { samples } }

    /// Returns any new audio samples captured since `offset` (for live `StreamSession.push`).
    func audioSince(_ offset: Int) -> [Float] {
        lock.withLock {
            guard offset < samples.count else { return [] }
            return Array(samples[offset...])
        }
    }

    private func append(_ buffer: AVAudioPCMBuffer) {
        guard let format else { return }
        if converter?.inputFormat != buffer.format {
            converter = AVAudioConverter(from: buffer.format, to: format)
        }
        guard let converter else { return }
        let ratio = format.sampleRate / buffer.format.sampleRate
        let capacity = AVAudioFrameCount((Double(buffer.frameLength) * ratio).rounded(.up)) + 64
        guard let out = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: capacity) else { return }
        var given = false
        var error: NSError?
        // One input buffer per call; `.noDataNow` keeps the resampler's state for the next.
        converter.convert(to: out, error: &error) { _, status in
            if given {
                status.pointee = .noDataNow
                return nil
            }
            given = true
            status.pointee = .haveData
            return buffer
        }
        guard error == nil, let data = out.floatChannelData, out.frameLength > 0 else { return }
        let chunk = Array(UnsafeBufferPointer(start: data[0], count: Int(out.frameLength)))
        lock.withLock { samples += chunk }
        // iOS delivers about 100 ms per buffer: a level per 40 ms keeps the waveform smooth.
        let block = Int(format.sampleRate * 0.04)
        for start in stride(from: 0, to: chunk.count, by: block) {
            let part = chunk[start..<min(start + block, chunk.count)]
            let power = part.reduce(Float(0)) { $0 + $1 * $1 } / Float(part.count)
            let decibels = 10 * log10(max(power, 1e-10))
            onLevel?(min(max((decibels + 55) / 45, 0), 1))  // -55 dB (a quiet room) to -10 dB
        }
    }
}
