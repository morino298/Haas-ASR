import Accelerate
import Foundation

/// The log-mel frontend: NeMo's `AudioToMelSpectrogramPreprocessor` at inference, step for
/// step (the Python one is `ondevice/common/runtime.py`):
///
/// 1. pre-emphasis y[n] = x[n] - 0.97 x[n-1];
/// 2. STFT with the model's window centred in the n_fft frame, the signal zero-padded by
///    n_fft / 2 on both sides (real-to-complex `vDSP_fft_zrip`, setup cached once);
/// 3. power spectrum, the model's mel filterbank (`cblas_sgemm`), log(mel + 2^-24);
/// 4. per-feature normalisation over the valid frames (samples / hop): mean, and standard
///    deviation with N - 1 plus 1e-5.
public final class MelFrontend: @unchecked Sendable {
    public let config: ModelConfig.Mel
    private let window: [Float]  // n_fft long: the model's window, centred
    private let filterbank: [Float]  // [nMels, nBins], row-major
    private let nBins: Int
    private let log2n: vDSP_Length
    private let fftSetup: FFTSetup

    public init(directory: URL, config: ModelConfig.Mel) throws {
        self.config = config
        nBins = config.nFFT / 2 + 1
        let win = try readFloat32(contentsOf: directory.appendingPathComponent("mel_window.f32"))
        let left = (config.nFFT - win.count) / 2
        var padded = [Float](repeating: 0, count: config.nFFT)
        padded.replaceSubrange(left..<left + win.count, with: win)
        window = padded
        filterbank = try readFloat32(contentsOf: directory.appendingPathComponent("mel_filterbank.f32"))
        guard filterbank.count == config.nMels * nBins else {
            throw HaasError.unsupported("filterbank has \(filterbank.count) values, expected \(config.nMels * nBins)")
        }
        guard config.nFFT > 0, (config.nFFT & (config.nFFT - 1)) == 0 else {
            throw HaasError.unsupported("n_fft must be a positive power of two, got \(config.nFFT)")
        }
        log2n = vDSP_Length(lrint(log2(Double(config.nFFT))))
        guard let setup = vDSP_create_fftsetup(log2n, FFTRadix(kFFTRadix2)) else {
            throw HaasError.unsupported("cannot create vDSP FFT setup for n_fft=\(config.nFFT)")
        }
        fftSetup = setup
    }

    deinit {
        vDSP_destroy_fftsetup(fftSetup)
    }

    /// Feature frames for `samples` audio samples (the encoder's `length`).
    public func validFrames(samples: Int) -> Int { samples / config.hop }

    /// Normalised log-mel features, [nMels, frames] row-major, of mono 16 kHz audio.
    public func features(_ audio: [Float]) throws -> (values: [Float], frames: Int) {
        let frames = validFrames(samples: audio.count)
        guard frames > 0 else { return ([], 0) }
        let n = config.nFFT, hop = config.hop, half = n / 2

        // Pre-emphasis, written into the centre of a zero-padded buffer.
        var signal = [Float](repeating: 0, count: audio.count + 2 * half)
        signal[half] = audio[0]
        let preemph = config.preemph
        audio.withUnsafeBufferPointer { src in
            signal.withUnsafeMutableBufferPointer { dst in
                let s = src.baseAddress!
                let d = dst.baseAddress! + half
                for i in 1..<audio.count {
                    d[i] = s[i] - preemph * s[i - 1]
                }
            }
        }

        // Power spectrum stored [frames, nBins] row-major (contiguous writes per frame), then
        // mel = filterbank [nMels, nBins] * power^T [nBins, frames] via cblas_sgemm.
        var power = [Float](repeating: 0, count: frames * nBins)
        var frame = [Float](repeating: 0, count: n)
        var realp = [Float](repeating: 0, count: half)
        var imagp = [Float](repeating: 0, count: half)

        signal.withUnsafeBufferPointer { sigBuf in
            window.withUnsafeBufferPointer { winBuf in
                frame.withUnsafeMutableBufferPointer { frmBuf in
                    realp.withUnsafeMutableBufferPointer { rBuf in
                        imagp.withUnsafeMutableBufferPointer { iBuf in
                            power.withUnsafeMutableBufferPointer { powBuf in
                                var split = DSPSplitComplex(realp: rBuf.baseAddress!, imagp: iBuf.baseAddress!)
                                let sBase = sigBuf.baseAddress!
                                let wBase = winBuf.baseAddress!
                                let fBase = frmBuf.baseAddress!
                                let pBase = powBuf.baseAddress!
                                let rBase = rBuf.baseAddress!
                                let iBase = iBuf.baseAddress!
                                for f in 0..<frames {
                                    vDSP_vmul(sBase + f * hop, 1, wBase, 1, fBase, 1, vDSP_Length(n))
                                    fBase.withMemoryRebound(to: DSPComplex.self, capacity: half) { cPtr in
                                        vDSP_ctoz(cPtr, 2, &split, 1, vDSP_Length(half))
                                    }
                                    vDSP_fft_zrip(fftSetup, &split, 1, log2n, FFTDirection(kFFTDirection_Forward))
                                    // vDSP_fft_zrip scales forward real FFT outputs by 2; divide power by 4.
                                    let row = pBase + f * nBins
                                    row[0] = 0.25 * rBase[0] * rBase[0]
                                    row[half] = 0.25 * iBase[0] * iBase[0]
                                    for b in 1..<half {
                                        row[b] = 0.25 * (rBase[b] * rBase[b] + iBase[b] * iBase[b])
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        var mel = [Float](repeating: 0, count: config.nMels * frames)
        filterbank.withUnsafeBufferPointer { fb in
            power.withUnsafeBufferPointer { pw in
                mel.withUnsafeMutableBufferPointer { out in
                    cblas_sgemm(
                        CblasRowMajor, CblasNoTrans, CblasTrans,
                        Int32(config.nMels), Int32(frames), Int32(nBins),
                        1.0, fb.baseAddress!, Int32(nBins),
                        pw.baseAddress!, Int32(nBins),
                        0.0, out.baseAddress!, Int32(frames)
                    )
                }
            }
        }
        vDSP.add(config.logGuard, mel, result: &mel)
        var count = Int32(mel.count)
        mel.withUnsafeMutableBufferPointer { p in vvlogf(p.baseAddress!, p.baseAddress!, &count) }

        // Per-feature normalisation (in Double: the sums run over up to 3,000 frames).
        let stdEps = Double(config.stdEps)
        mel.withUnsafeMutableBufferPointer { melBuf in
            let base = melBuf.baseAddress!
            for m in 0..<config.nMels {
                let row = base + m * frames
                var sum = 0.0
                for f in 0..<frames { sum += Double(row[f]) }
                let mean = sum / Double(frames)
                var squares = 0.0
                for f in 0..<frames {
                    let d = Double(row[f]) - mean
                    squares += d * d
                }
                let std = frames > 1 ? (squares / Double(frames - 1)).squareRoot() : 0
                let scale = Float(1.0 / (std + stdEps))
                let meanF = Float(mean)
                for f in 0..<frames {
                    row[f] = (row[f] - meanF) * scale
                }
            }
        }
        return (mel, frames)
    }
}

/// The little-endian float32 values of a raw file (mel tables, speaker embeddings).
public func readFloat32(contentsOf url: URL) throws -> [Float] {
    guard let data = FileManager.default.contents(atPath: url.path) else {
        throw HaasError.missingFile(url.lastPathComponent)
    }
    return data.withUnsafeBytes { raw in
        (0..<data.count / 4).map { Float(bitPattern: UInt32(littleEndian: raw.loadUnaligned(fromByteOffset: $0 * 4, as: UInt32.self))) }
    }
}
