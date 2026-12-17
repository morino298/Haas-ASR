import Accelerate
import Foundation

/// The decoder (prediction network and joint), computed directly with Accelerate from
/// `decoder.bin`'s float32 weights: it is small and runs once per emitted label.
final class Decoder {
    private let weights: NativeDecoderWeights
    private let config: ModelConfig

    private init(weights: NativeDecoderWeights, config: ModelConfig) {
        self.weights = weights
        self.config = config
    }

    static func load(directory: URL, config: ModelConfig) throws -> Decoder {
        let url = directory.appendingPathComponent("decoder.bin")
        guard FileManager.default.fileExists(atPath: url.path) else {
            throw HaasError.missingFile("decoder.bin in \(directory.path)")
        }
        return Decoder(weights: try NativeDecoderWeights.load(from: url, config: config), config: config)
    }

    /// A decoding session for one stream; `mode` is the mode's index (0: the default mode)
    /// and `boost` the custom vocabulary's tree, if any.
    func makeSession(mode: Int, boost: BoostingTree? = nil) -> DecoderSession {
        DecoderSession(weights: weights, config: config, mode: mode, boost: boost)
    }

    /// The labels of one clip; `projected` is the encoder's `encoded_projected`
    /// [frames, jointDim].
    func decode(projected: [Float], frames: Int, mode: Int, boost: BoostingTree? = nil) -> [Int] {
        guard frames > 0 else { return [] }
        let session = makeSession(mode: mode, boost: boost)
        var labels: [Int] = []
        session.decodeChunk(projected: projected, frameOffset: 0, frames: frames, labels: &labels)
        return labels
    }
}

// MARK: - decoder.bin

private struct NativeKDALayer {
    let normW: [Float]
    let normB: [Float]
    let inProj: [Float]  // [2*HK + HV + 2*V + H, D]
    let qConv: [Float]   // [HK, W]
    let kConv: [Float]   // [HK, W]
    let vConv: [Float]   // [HV, W]
    let f1: [Float]      // [HK, V]
    let aLog: [Float]    // [H]
    let dtBias: [Float]  // [HK]
    let g1: [Float]      // [HV, V]
    let g1Bias: [Float]  // [HV]
    let oNorm: [Float]   // [V]
    let oProj: [Float]   // [D, HV]
}

private final class NativeDecoderWeights {
    let predLayers: Int
    let predHidden: Int
    let kdaHeads: Int
    let kdaHeadDim: Int
    let kdaHeadVDim: Int
    let kdaConv: Int
    let hasFinalNorm: Bool
    let jointHidden: Int
    let vocabSize: Int
    let nDurations: Int
    let nModes: Int
    let normEps: Float
    let qkL2NormEps: Float

    let embed: [Float]
    let modes: [Float]
    let layers: [NativeKDALayer]
    let finalNormW: [Float]
    let finalNormB: [Float]
    let jointPredW: [Float]
    let jointPredB: [Float]
    let jointOutW: [Float]
    let jointOutB: [Float]

    init(
        predLayers: Int, predHidden: Int, kdaHeads: Int, kdaHeadDim: Int, kdaHeadVDim: Int,
        kdaConv: Int, hasFinalNorm: Bool, jointHidden: Int, vocabSize: Int, nDurations: Int,
        nModes: Int, normEps: Float, qkL2NormEps: Float, embed: [Float], modes: [Float],
        layers: [NativeKDALayer], finalNormW: [Float], finalNormB: [Float],
        jointPredW: [Float], jointPredB: [Float], jointOutW: [Float], jointOutB: [Float]
    ) {
        self.predLayers = predLayers
        self.predHidden = predHidden
        self.kdaHeads = kdaHeads
        self.kdaHeadDim = kdaHeadDim
        self.kdaHeadVDim = kdaHeadVDim
        self.kdaConv = kdaConv
        self.hasFinalNorm = hasFinalNorm
        self.jointHidden = jointHidden
        self.vocabSize = vocabSize
        self.nDurations = nDurations
        self.nModes = nModes
        self.normEps = normEps
        self.qkL2NormEps = qkL2NormEps
        self.embed = embed
        self.modes = modes
        self.layers = layers
        self.finalNormW = finalNormW
        self.finalNormB = finalNormB
        self.jointPredW = jointPredW
        self.jointPredB = jointPredB
        self.jointOutW = jointOutW
        self.jointOutB = jointOutB
    }

    static func load(from url: URL, config: ModelConfig) throws -> NativeDecoderWeights {
        let data = try Data(contentsOf: url)
        let headerBytes = 4 + 12 * 4 + 2 * 4
        guard data.count >= headerBytes else {
            throw HaasError.unsupported("decoder.bin is truncated")
        }
        return try data.withUnsafeBytes { raw in
            let base = raw.baseAddress!
            let magic = Data(bytes: base, count: 4)
            guard magic == Data("HKDA".utf8) else {
                throw HaasError.unsupported("decoder.bin has invalid header")
            }
            var offset = 4
            func readU32() -> Int {
                var v: UInt32 = 0
                memcpy(&v, base.advanced(by: offset), 4)
                offset += 4
                return Int(UInt32(littleEndian: v))
            }
            func readF32() -> Float {
                var bits: UInt32 = 0
                memcpy(&bits, base.advanced(by: offset), 4)
                offset += 4
                return Float(bitPattern: UInt32(littleEndian: bits))
            }
            func readFloats(_ count: Int) throws -> [Float] {
                let bytes = count * MemoryLayout<Float>.size
                guard offset + bytes <= raw.count else {
                    throw HaasError.unsupported("decoder.bin is truncated")
                }
                var arr = [Float](repeating: 0, count: count)
                arr.withUnsafeMutableBytes { dst in
                    _ = memcpy(dst.baseAddress!, base.advanced(by: offset), bytes)
                }
                offset += bytes
                return arr
            }

            let version = readU32()
            guard version == 1 else {
                throw HaasError.unsupported("decoder.bin version \(version) is not supported")
            }
            let predLayers = readU32()
            let predHidden = readU32()
            let kdaHeads = readU32()
            let kdaHeadDim = readU32()
            let kdaHeadVDim = readU32()
            let kdaConv = readU32()
            let hasFinalNorm = readU32() != 0
            let jointHidden = readU32()
            let vocabSize = readU32()
            let nDurations = readU32()
            let nModes = readU32()
            let normEps = readF32()
            let qkL2NormEps = readF32()

            guard predLayers > 0, predHidden > 0, kdaHeads > 0, kdaHeadDim > 0, kdaHeadVDim > 0,
                  kdaConv > 0, jointHidden > 0, vocabSize > 0, nDurations > 0, nModes > 0
            else {
                throw HaasError.unsupported("decoder.bin header contains zero dimensions")
            }
            let expectedModes = max(1, config.modes.count)
            guard vocabSize == config.blankID, jointHidden == config.jointDim,
                  nDurations == config.durations.count, nModes == expectedModes
            else {
                throw HaasError.unsupported("decoder.bin dimensions disagree with config.json")
            }

            let hk = kdaHeads * kdaHeadDim
            let hv = kdaHeads * kdaHeadVDim
            let inRows = 2 * hk + hv + 2 * kdaHeadVDim + kdaHeads
            let embed = try readFloats((vocabSize + 1) * predHidden)
            let modes = try readFloats(nModes * predHidden)

            var layers: [NativeKDALayer] = []
            layers.reserveCapacity(predLayers)
            for _ in 0..<predLayers {
                let layer = try NativeKDALayer(
                    normW: readFloats(predHidden),
                    normB: readFloats(predHidden),
                    inProj: readFloats(inRows * predHidden),
                    qConv: readFloats(hk * kdaConv),
                    kConv: readFloats(hk * kdaConv),
                    vConv: readFloats(hv * kdaConv),
                    f1: readFloats(hk * kdaHeadVDim),
                    aLog: readFloats(kdaHeads),
                    dtBias: readFloats(hk),
                    g1: readFloats(hv * kdaHeadVDim),
                    g1Bias: readFloats(hv),
                    oNorm: readFloats(kdaHeadVDim),
                    oProj: readFloats(predHidden * hv)
                )
                layers.append(layer)
            }
            let finalNormW = hasFinalNorm ? try readFloats(predHidden) : []
            let finalNormB = hasFinalNorm ? try readFloats(predHidden) : []
            let jointPredW = try readFloats(jointHidden * predHidden)
            let jointPredB = try readFloats(jointHidden)
            let nOut = vocabSize + 1 + nDurations
            let jointOutW = try readFloats(nOut * jointHidden)
            let jointOutB = try readFloats(nOut)
            guard offset == raw.count else {
                throw HaasError.unsupported("decoder.bin has \(raw.count - offset) unexpected trailing bytes")
            }

            return NativeDecoderWeights(
                predLayers: predLayers, predHidden: predHidden, kdaHeads: kdaHeads,
                kdaHeadDim: kdaHeadDim, kdaHeadVDim: kdaHeadVDim, kdaConv: kdaConv,
                hasFinalNorm: hasFinalNorm, jointHidden: jointHidden, vocabSize: vocabSize,
                nDurations: nDurations, nModes: nModes, normEps: normEps, qkL2NormEps: qkL2NormEps,
                embed: embed, modes: modes, layers: layers, finalNormW: finalNormW, finalNormB: finalNormB,
                jointPredW: jointPredW, jointPredB: jointPredB, jointOutW: jointOutW, jointOutB: jointOutB
            )
        }
    }
}

/// Greedy TDT decoding of one stream (offline: one chunk; streaming: one chunk per step);
/// the prediction network's state is kept between chunks.
final class DecoderSession {
    private let w: NativeDecoderWeights
    private let config: ModelConfig
    private let modeOffset: Int
    private let boost: BoostingTree?

    // Persistent recurrent state across chunks
    private var convQ: [[Float]]
    private var convK: [[Float]]
    private var convV: [[Float]]
    private var memory: [[Float]]
    private var predProj: [Float]
    private var boostState = BoostingTree.root
    private var timeJump = 0

    // Preallocated scratch (zero per-token allocations)
    private var x: [Float]
    private var normed: [Float]
    private var layerOut: [Float]
    private var projBuf: [Float]
    private var gBuf: [Float]
    private var gateBuf: [Float]
    private var oBuf: [Float]
    private var deltaBuf: [Float]
    private var jointHidden: [Float]
    private var logits: [Float]

    fileprivate init(weights: NativeDecoderWeights, config: ModelConfig, mode: Int, boost: BoostingTree?) {
        self.w = weights
        self.config = config
        self.modeOffset = mode * weights.predHidden
        self.boost = boost

        let H = weights.kdaHeads, K = weights.kdaHeadDim, V = weights.kdaHeadVDim
        let HK = H * K, HV = H * V, D = weights.predHidden, J = weights.jointHidden
        let nOut = weights.vocabSize + 1 + weights.nDurations
        convQ = (0..<weights.predLayers).map { _ in [Float](repeating: 0, count: HK * weights.kdaConv) }
        convK = (0..<weights.predLayers).map { _ in [Float](repeating: 0, count: HK * weights.kdaConv) }
        convV = (0..<weights.predLayers).map { _ in [Float](repeating: 0, count: HV * weights.kdaConv) }
        memory = (0..<weights.predLayers).map { _ in [Float](repeating: 0, count: H * K * V) }
        predProj = [Float](repeating: 0, count: J)

        x = [Float](repeating: 0, count: D)
        normed = [Float](repeating: 0, count: D)
        layerOut = [Float](repeating: 0, count: D)
        projBuf = [Float](repeating: 0, count: 2 * HK + HV + 2 * V + H)
        gBuf = [Float](repeating: 0, count: HK)
        gateBuf = [Float](repeating: 0, count: HV)
        oBuf = [Float](repeating: 0, count: HV)
        deltaBuf = [Float](repeating: 0, count: V)
        jointHidden = [Float](repeating: 0, count: J)
        logits = [Float](repeating: 0, count: nOut)

        advance(label: config.blankID)
    }

    @inline(__always)
    private static func sigmoid(_ v: Float) -> Float { 1.0 / (1.0 + expf(-v)) }

    @inline(__always)
    private static func silu(_ v: Float) -> Float { v * (1.0 / (1.0 + expf(-v))) }

    @inline(__always)
    private static func softplus(_ v: Float) -> Float { v > 20.0 ? v : log1pf(expf(v)) }

    @inline(__always)
    private static func gemv(
        _ mat: [Float], _ x: UnsafePointer<Float>, _ y: UnsafeMutablePointer<Float>,
        rows: Int, cols: Int, bias: [Float]? = nil
    ) {
        mat.withUnsafeBufferPointer { mp in
            cblas_sgemv(
                CblasRowMajor, CblasNoTrans, Int32(rows), Int32(cols),
                1.0, mp.baseAddress!, Int32(cols), x, 1, 0.0, y, 1
            )
        }
        if let bias {
            bias.withUnsafeBufferPointer { bp in
                vDSP_vadd(y, 1, bp.baseAddress!, 1, y, 1, vDSP_Length(rows))
            }
        }
    }

    @inline(__always)
    private static func layerNorm(
        _ input: [Float], _ output: inout [Float], weight: [Float], bias: [Float], eps: Float
    ) {
        let n = input.count
        var mean = 0.0
        for i in 0..<n { mean += Double(input[i]) }
        mean /= Double(n)
        var variance = 0.0
        for i in 0..<n {
            let d = Double(input[i]) - mean
            variance += d * d
        }
        let rstd = Float(1.0 / sqrt(variance / Double(n) + Double(eps)))
        let mf = Float(mean)
        for i in 0..<n {
            output[i] = (input[i] - mf) * rstd * weight[i] + bias[i]
        }
    }

    @inline(__always)
    private static func shortConv(
        _ x: UnsafeMutablePointer<Float>, dim: Int, cache: inout [Float], weight: [Float], width: Int
    ) {
        cache.withUnsafeMutableBufferPointer { cp in
            weight.withUnsafeBufferPointer { wp in
                let cBase = cp.baseAddress!
                let wBase = wp.baseAddress!
                for c in 0..<dim {
                    let row = cBase + c * width
                    let wRow = wBase + c * width
                    for j in 0..<(width - 1) { row[j] = row[j + 1] }
                    row[width - 1] = x[c]
                    var acc: Float = 0
                    for j in 0..<width { acc += row[j] * wRow[j] }
                    x[c] = silu(acc)
                }
            }
        }
    }

    private func kdaStep(layerIdx: Int) {
        let L = w.layers[layerIdx]
        let H = w.kdaHeads, K = w.kdaHeadDim, V = w.kdaHeadVDim, D = w.predHidden
        let HK = H * K, HV = H * V
        let inRows = 2 * HK + HV + 2 * V + H

        normed.withUnsafeBufferPointer { xp in
            projBuf.withUnsafeMutableBufferPointer { pp in
                Self.gemv(L.inProj, xp.baseAddress!, pp.baseAddress!, rows: inRows, cols: D)
            }
        }

        projBuf.withUnsafeMutableBufferPointer { pp in
            let q = pp.baseAddress!
            let k = q + HK
            let v = k + HK
            let f0 = v + HV
            let g0 = f0 + V
            let beta = g0 + V

            Self.shortConv(q, dim: HK, cache: &convQ[layerIdx], weight: L.qConv, width: w.kdaConv)
            Self.shortConv(k, dim: HK, cache: &convK[layerIdx], weight: L.kConv, width: w.kdaConv)
            Self.shortConv(v, dim: HV, cache: &convV[layerIdx], weight: L.vConv, width: w.kdaConv)

            gBuf.withUnsafeMutableBufferPointer { gp in
                Self.gemv(L.f1, f0, gp.baseAddress!, rows: HK, cols: V)
            }
            gateBuf.withUnsafeMutableBufferPointer { gp in
                Self.gemv(L.g1, g0, gp.baseAddress!, rows: HV, cols: V, bias: L.g1Bias)
            }

            let scale = 1.0 / sqrtf(Float(K))
            memory[layerIdx].withUnsafeMutableBufferPointer { mp in
                oBuf.withUnsafeMutableBufferPointer { op in
                    deltaBuf.withUnsafeMutableBufferPointer { dp in
                        gBuf.withUnsafeBufferPointer { gp in
                            gateBuf.withUnsafeBufferPointer { gatep in
                                L.dtBias.withUnsafeBufferPointer { dtp in
                                    L.oNorm.withUnsafeBufferPointer { onp in
                                        let mBase = mp.baseAddress!
                                        let oBase = op.baseAddress!
                                        let dBase = dp.baseAddress!
                                        let gBase = gp.baseAddress!
                                        let gateBase = gatep.baseAddress!
                                        let dtBase = dtp.baseAddress!
                                        let onBase = onp.baseAddress!
                                        for h in 0..<H {
                                            let qh = q + h * K
                                            let kh = k + h * K
                                            let vh = v + h * V
                                            let gh = gBase + h * K
                                            let dth = dtBase + h * K
                                            let S = mBase + h * K * V
                                            var qq: Float = 0, kk: Float = 0
                                            for i in 0..<K {
                                                qq += qh[i] * qh[i]
                                                kk += kh[i] * kh[i]
                                            }
                                            let qn = scale / sqrtf(qq + w.qkL2NormEps)
                                            let kn = 1.0 / sqrtf(kk + w.qkL2NormEps)
                                            let a = expf(L.aLog[h])
                                            let b = Self.sigmoid(beta[h])
                                            for j in 0..<V { dBase[j] = 0 }
                                            for i in 0..<K {
                                                qh[i] *= qn
                                                let ki = kh[i] * kn
                                                kh[i] = ki
                                                let decay = expf(-a * Self.softplus(gh[i] + dth[i]))
                                                let Si = S + i * V
                                                for j in 0..<V {
                                                    let sij = Si[j] * decay
                                                    Si[j] = sij
                                                    dBase[j] += ki * sij
                                                }
                                            }
                                            for j in 0..<V { dBase[j] = (vh[j] - dBase[j]) * b }
                                            let oh = oBase + h * V
                                            for j in 0..<V { oh[j] = 0 }
                                            for i in 0..<K {
                                                let ki = kh[i], qi = qh[i]
                                                let Si = S + i * V
                                                for j in 0..<V {
                                                    let sij = Si[j] + ki * dBase[j]
                                                    Si[j] = sij
                                                    oh[j] += qi * sij
                                                }
                                            }
                                            var ms: Float = 0
                                            for j in 0..<V { ms += oh[j] * oh[j] }
                                            let rstd = 1.0 / sqrtf(ms / Float(V) + w.normEps)
                                            let gateH = gateBase + h * V
                                            for j in 0..<V {
                                                oh[j] = oh[j] * rstd * onBase[j] * Self.sigmoid(gateH[j])
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        oBuf.withUnsafeBufferPointer { op in
            layerOut.withUnsafeMutableBufferPointer { outp in
                Self.gemv(L.oProj, op.baseAddress!, outp.baseAddress!, rows: D, cols: HV)
            }
        }
    }

    private func advance(label: Int) {
        let D = w.predHidden
        let embOffset = label * D
        for i in 0..<D { x[i] = w.embed[embOffset + i] + w.modes[modeOffset + i] }
        for l in 0..<w.predLayers {
            let L = w.layers[l]
            Self.layerNorm(x, &normed, weight: L.normW, bias: L.normB, eps: w.normEps)
            kdaStep(layerIdx: l)
            for i in 0..<D { x[i] += layerOut[i] }
        }
        if w.hasFinalNorm {
            Self.layerNorm(x, &normed, weight: w.finalNormW, bias: w.finalNormB, eps: w.normEps)
            normed.withUnsafeBufferPointer { gp in
                predProj.withUnsafeMutableBufferPointer { pp in
                    Self.gemv(w.jointPredW, gp.baseAddress!, pp.baseAddress!,
                              rows: w.jointHidden, cols: D, bias: w.jointPredB)
                }
            }
        } else {
            x.withUnsafeBufferPointer { gp in
                predProj.withUnsafeMutableBufferPointer { pp in
                    Self.gemv(w.jointPredW, gp.baseAddress!, pp.baseAddress!,
                              rows: w.jointHidden, cols: D, bias: w.jointPredB)
                }
            }
        }
    }

    private func runJoint(projected: [Float], frameIndex: Int) -> (token: Int, duration: Int) {
        let J = w.jointHidden
        let nLabels = w.vocabSize + 1
        let nOut = nLabels + w.nDurations
        let base = frameIndex * J
        projected.withUnsafeBufferPointer { fp in
            predProj.withUnsafeBufferPointer { pp in
                jointHidden.withUnsafeMutableBufferPointer { hp in
                    let f = fp.baseAddress! + base
                    let p = pp.baseAddress!
                    let h = hp.baseAddress!
                    for i in 0..<J {
                        let s = f[i] + p[i]
                        h[i] = s > 0 ? s : 0
                    }
                    logits.withUnsafeMutableBufferPointer { lp in
                        Self.gemv(w.jointOutW, h, lp.baseAddress!, rows: nOut, cols: J, bias: w.jointOutB)
                    }
                }
            }
        }

        var token = 0
        var durIdx = 0
        logits.withUnsafeBufferPointer { lp in
            let p = lp.baseAddress!
            var bestVal = p[0]
            for i in 1..<nLabels where p[i] > bestVal {
                bestVal = p[i]
                token = i
            }
            if let boost, token != config.blankID {
                let bonus = boost.advance(boostState).scores
                var best = 0
                var bestScore = p[0] + bonus[0]
                for v in 1..<boost.vocabularySize {
                    let score = p[v] + bonus[v]
                    if score > bestScore {
                        bestScore = score
                        best = v
                    }
                }
                token = best
            }
            var bestDur = p[nLabels]
            for d in 1..<w.nDurations where p[nLabels + d] > bestDur {
                bestDur = p[nLabels + d]
                durIdx = d
            }
        }
        var duration = config.durations[durIdx]
        if token == config.blankID && duration == 0 { duration = 1 }
        return (token, duration)
    }

    /// Decodes `frames` encoder-projected frames starting at `frameOffset` in `projected`
    /// (`[totalFrames, jointDim]` row-major), appending newly emitted labels to `labels`.
    func decodeChunk(projected: [Float], frameOffset: Int, frames: Int, labels: inout [Int]) {
        guard frames > 0 else { return }
        let blank = config.blankID
        var lastTime = -1, repeats = 0
        var t = timeJump
        while t < frames {
            var labelTime = t
            var (token, duration) = runJoint(projected: projected, frameIndex: frameOffset + t)
            t += duration
            while token == blank && t < frames {
                labelTime = t
                (token, duration) = runJoint(projected: projected, frameIndex: frameOffset + t)
                t += duration
            }
            if token == blank { break }
            labels.append(token)
            repeats = lastTime == labelTime ? repeats + 1 : 1
            lastTime = labelTime
            advance(label: token)
            if let boost { boostState = boost.advance(boostState).next[token] }
            if t < frames, let maxSymbols = config.maxSymbols, repeats >= maxSymbols, lastTime == t {
                t += 1
            }
        }
        timeJump = t - frames
    }
}
