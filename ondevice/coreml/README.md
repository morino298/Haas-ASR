# Haas on Apple Devices (Core ML)

Run `Haas-ja-v1.5` and `Haas-ja-v1.0` locally on **macOS 15+** and **iOS 18+** using
Apple's Neural Engine, Metal GPU, and Accelerate via the `HaasCoreML` Swift package.

## Recommended Setup

| Device | Precision | Compute units | Encoder size | Notes |
|---|---|---|---|---|
| **Mac (Apple silicon)** | `fp16` | `cpuAndGPU` (or `cpuAndNeuralEngine` for ~0.2 GB RAM) | 1.2 GB | Fastest offline & streaming; CER within 0.01 pp of the GPU baseline (see [Benchmarks](#benchmarks)) |
| **iPhone / iPad** | `int8` | `cpuAndNeuralEngine` | 600 MB | Same CER as `fp16` at half the size (~0.2 GB RAM); verified on iPhone 13 (4 GB) |

*Other available precisions: `fp32` (2.3 GB), `pal4` (360 MB), `int4` (340 MB). The decoder (`decoder.bin`, 25 MB) and speaker enrollment network (`speaker.mlpackage`) are always float32.*

## 1. Convert a `.nemo` Checkpoint

Requires macOS or Linux with the `ondevice` dependency group (`coremltools`):

```bash
uv sync --group ondevice
uv run --group ondevice python -m ondevice.coreml.convert \
    --nemo Haas-ja-v1.5.nemo --name Haas-ja-v1.5 \
    --out outputs/coreml --precision fp16 int8
```

Pass `--compile` on macOS to pre-compile `.mlmodelc` bundles for shipping in an iOS/macOS
app; otherwise `HaasCoreML` compiles and caches them automatically on first launch.

## 2. Run from the Command Line (macOS)

```bash
cd ondevice/coreml/swift
swift build -c release

# Offline (WAV, FLAC, M4A, CAF, etc.; audio > 30 s is split at quiet points automatically)
.build/release/haas-coreml ../../../outputs/coreml/Haas-ja-v1.5-fp16 audio.wav

# Output mode (verbatim / intended)
.build/release/haas-coreml ../../../outputs/coreml/Haas-ja-v1.5-fp16 audio.wav --mode intended

# Focus mode (enroll a speaker on-device, or reuse a saved --speaker voiceprint.f32)
.build/release/haas-coreml ../../../outputs/coreml/Haas-ja-v1.5-fp16 meeting.wav \
    --enroll alice.wav --save-voiceprint alice.f32

# Custom vocabulary (accepts ASCII =/, and Japanese ＝/、/，)
.build/release/haas-coreml ../../../outputs/coreml/Haas-ja-v1.5-fp16 audio.wav \
    --word "Haas=ハース、ハウス" --word "Third Intelligence=サードインテリジェンス"

# Streaming (Haas-ja-v1.5; default chunk=2, right=8 -> 800 ms latency)
.build/release/haas-coreml ../../../outputs/coreml/Haas-ja-v1.5-fp16 audio.wav --stream
```

| Flag | Default | Description |
|---|---|---|
| `--compute-units` | `all` | Core ML accelerator: `all`, `cpuAndNeuralEngine`, `cpuAndGPU`, or `cpuOnly` |
| `--mode` | model default (`verbatim`) | Output style for models with modes (`verbatim` or `intended`) |
| `--speaker` | none | Path to a unit-length float32 voiceprint (`.f32`) for focus mode |
| `--enroll` | none | Compute a voiceprint on-device from an enrollment clip (a recording of the speaker alone) |
| `--save-voiceprint` | none | With `--enroll`: write the voiceprint to a `.f32` file for `--speaker`; without audio files to transcribe, only enrolls |
| `--word` | none | Repeatable custom vocabulary entry (`written=reading1,reading2`; accepts ASCII `=`, `,` and Japanese `＝`, `、`, `，`) |
| `--alpha` | auto (`2.0` up to 20 words, tapering to `1.25` at 500+) | Custom vocabulary boosting strength (positive float) |
| `--stream` | off | Enable native incremental streaming (`Haas-ja-v1.5`) |
| `--chunk` | `2` (160 ms) | Streaming step size in 80 ms encoder frames: `1` (for 0.56–0.64 s) or `2` (for 0.72–1.12 s) |
| `--right` | `8` (640 ms) | Streaming lookahead in 80 ms encoder frames (recommended: `6`–`7` with `chunk=1`, `7`–`12` with `chunk=2`) |
| `--timing` | off | Warm up model windows and report load, stage, and RTFx timings on stderr |

## 3. Use in a Swift App (iOS / macOS)

Add `ondevice/coreml/swift` as a Swift Package dependency and bundle a converted model directory:

```swift
import HaasCoreML

let asr = try await HaasTranscriber.load(directory: modelDir, computeUnits: .cpuAndNeuralEngine)
let audio = try loadAudio(url: recording)  // mono 16 kHz float32

// Offline transcription (with optional mode, speaker voiceprint, and custom vocabulary)
let text = try await asr.transcribe(audio, mode: "intended")

// On-device speaker enrollment & focus mode
let voiceprint = try await asr.voiceprint(enrollment: try loadAudio(url: aliceAlone))
let focused = try await asr.transcribe(audio, speakerEmbedding: voiceprint)

// Custom vocabulary
let words = try Vocabulary([("Haas", ["ハース", "ハウス"])])
let boosted = try await asr.transcribe(audio, vocabulary: words)

// Live streaming (Haas-ja-v1.5)
let stream = try asr.makeStreamSession(mode: "verbatim", speakerEmbedding: voiceprint, vocabulary: words)
try stream.push(chunkOfSamples)
while stream.ready { _ = try await stream.step() }
let finalText = try await stream.flush()
```

### Live transcription

For a live stream such as a microphone, `LiveSession` works as `haas_asr.LiveSession` does,
by streaming (`.stream`, `Haas-ja-v1.5`) or draft and commit (`.draft`, any model); see
[Live transcription](../../README.md#live-transcription) for how they differ.

```swift
let live = try LiveSession(transcriber: asr, method: .draft, mode: "intended", vocabulary: words)
try live.push(samples)          // as audio arrives (mono 16 kHz float32)
while try await live.step() {}  // transcribe what the new audio allows
// live.text: the final text so far; live.draft: the provisional text after it
let finalText = try await live.flush()  // at the end
```

A session is not thread-safe: call `push` and `step` from one task at a time.
`PhraseConfig` sets how phrases are split, and `live.phrases` lists the committed phrases.

## 4. Try the Example Dictation App

`swift/Examples/Dictation/` contains a reference SwiftUI dictation app (`TranscribeView.swift`,
`LiveMicrophone.swift`, `MacApp.swift`) showing live microphone capture, live text
(**Stream**, **Draft** or **Off** to transcribe when you stop), modes, custom words, and
on-device voice enrollment.

**Run directly on macOS:**

```bash
cd ondevice/coreml/swift
swift run -c release haas-coreml-app ../../../outputs/coreml/Haas-ja-v1.5-fp16
```

Without a model directory argument, the app reads it from the environment variable
`HAAS_COREML_MODEL` (handy when launching from Xcode, where a scheme sets environment
variables), and `--compute-units` works as for `haas-coreml` (default `cpuAndGPU`).

**Run on iOS:** add `TranscribeView.swift` and `LiveMicrophone.swift` to an iOS 18 Xcode
app depending on `HaasCoreML`, bundle your converted model directory as a folder reference
named `Haas-coreml`, and add `NSMicrophoneUsageDescription` to `Info.plist`.

## Benchmarks

### Apple M5 Max — Offline (`Haas-ja-v1.5`, `asr-ja-bench v2.0`, 19,817 clips / 25.58 h, batch size 1)

Duration-weighted average scored with `jacer v1.2` against the release H200 GPU baseline
(`haas_asr.fast` FP8 + AOTInductor, batch 512: CER strict **5.11%** / flex **2.97%** /
kana **2.13%**):

| Precision | Compute units | CER strict (Δ vs GPU) | CER flex / kana | Pooled RTFx |
|---|---|---:|---:|---:|
| `fp16` | `cpuAndGPU` | **5.12%** (+0.01 pp) | 2.98% / 2.14% | **331.5** |
| `int8` | `cpuAndNeuralEngine` | **5.12%** (+0.01 pp) | 2.98% / 2.14% | **318.7** |

### Streaming & Device Highlights

| Precision | Compute units | Mode | Throughput (M5 Max) |
|---|---|---|---|
| `fp16` | `cpuAndGPU` | Streaming (`chunk=1, right=6` / `chunk=2, right=8` / `chunk=2, right=12`) | **8.1 / 16.2 / 16.4 RTFx** |
| `int8` | `cpuAndNeuralEngine` | Streaming (`chunk=1, right=6` / `chunk=2, right=8` / `chunk=2, right=12`) | **7.0 / 14.1 / 13.7 RTFx** |

- **On-device speaker enrollment (`speaker.mlpackage`)**: 0.74 s on M5 Max GPU.
- **iPhone 13 (A15, 4 GB RAM, `int8` on Neural Engine)**: 47.0 s recording in **1.14 s** (~41 RTFx); 5 s voiceprint enrollment in **0.24 s** on GPU.

## Notes

- **First launch**: Core ML compiles and caches the model on-device (a few seconds on GPU,
  30–80 s on ANE); subsequent launches load in ~1–3 s. Ship pre-compiled `.mlmodelc`
  bundles (`convert.py --compile`) to skip device compilation.
- **Memory on iPhone**: every loaded encoder function stays in memory. On a 4 GB iPhone,
  keep only one kind loaded at a time, the streaming encoder or the offline windows
  (`prepare(streaming: true)` / `prepare(windows:)`), and free the other with
  `releaseEncoder(windows:streaming:)`, as the example app does on iOS.
- **App Store privacy**: `PrivacyInfo.xcprivacy` declares file-modification-date and
  free-storage reads used for compiled-model caching and load diagnostics.
- **Tests**: run `swift test` inside `ondevice/coreml/swift`.
