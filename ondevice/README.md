# Haas On-Device Runtimes

Everything needed to run Haas ASR models locally on phones, laptops, desktops, and edge
devices — offline or live streaming — without a cloud server or PyTorch at runtime.

## Supported Runtimes

Three runtimes cover Apple, Windows, Linux, and Android targets:

| Target device / OS | Recommended runtime | Hardware accelerators |
|---|---|---|
| **iPhone, iPad, Mac** (iOS 18+, macOS 15+) | **Core ML** ([`coreml/README.md`](coreml/README.md)) | Apple Neural Engine (ANE), Metal GPU, Accelerate CPU |
| **Linux, Windows, macOS, Android NDK, embedded C++** | **GGUF / ggml** ([`gguf/README.md`](gguf/README.md)) | Multi-core CPU (NEON/i8mm/AVX2), Metal, optional BLAS / Vulkan / CUDA |
| **Windows, Linux, macOS, Android (ONNX Runtime)** | **ONNX Runtime** ([`onnx/README.md`](onnx/README.md)) | CPU (tested); DirectML, OpenVINO, QNN, XNNPACK, CUDA via ONNX Runtime EPs |

- **Core ML** runs natively on Apple silicon (Neural Engine and Metal GPU) with low
  process memory (~0.2 GB on ANE) and a Swift package (`HaasCoreML`) with zero
  third-party dependencies.
- **GGUF (`haas-gguf`)** builds into a single static C++17 binary with no runtime
  dependencies and supports `F32`, `F16`, `Q8_0`, and `Q4_K` quantization in one
  self-contained file.
- **ONNX Runtime** exports standard ONNX graphs (with a zero-PyTorch Python runner) for
  deployment on ONNX Runtime across Windows, Linux, macOS, and Android.

## Feature Matrix

All three runtimes support both `Haas-ja-v1.5` and `Haas-ja-v1.0`:

| Feature | Python (`haas_asr`) | Core ML (`HaasCoreML`) | GGUF (`haas-gguf`) | ONNX Runtime (`ondevice.onnx`) |
|---|---|---|---|---|
| Offline transcription (v1.0 & v1.5) | Yes | Yes | Yes | Yes |
| Output modes (`verbatim` / `intended`) | Yes | Yes (`--mode`) | Yes (`--mode`) | Yes (`--mode`) |
| Focus mode / speaker conditioning | Yes | Yes (`--speaker` & `--enroll`) | Yes (`--speaker`) | Yes (`--speaker` & `--enroll`) |
| Custom vocabulary boosting + guard | Yes | Yes (`--word`, `--alpha`) | Yes (`--word`, `--alpha`) | Yes (`--word`, `--alpha`) |
| Live transcription: streaming (v1.5) / draft and commit | Yes (`LiveSession`) | Yes (`LiveSession`) | Yes (`--live-stdin`) | Yes (`ondevice.common.live.LiveSession`) |
| Streaming one utterance (v1.5) | Yes (`StreamSession`) | Yes (`--stream`, `StreamSession`) | Yes (`--stream`, `--stream-stdin`) | Yes (`--stream`, `OnnxStreamSession`) |
| Long-form audio (> 30 s, quiet-point cuts) | Yes | Yes (automatic) | Yes (automatic, `--chunk-seconds`) | Yes (automatic, `--chunk-seconds`) |
| Audio formats | Any (`soundfile` / `av`) | WAV, FLAC, M4A, CAF (AVFoundation) | WAV (mono 16 kHz PCM16 / float32) | Any `soundfile` format (WAV, FLAC, ...) |

> **Live transcription:** all three on-device runtimes offer the same two methods as
> `haas_asr.LiveSession`: streaming (`Haas-ja-v1.5`) and draft and commit (any model). See
> [Live transcription](../README.md#live-transcription) for how they differ.

## Quick Start & Example Apps

See each runtime's README for model conversion, CLI/library quick start, benchmarks, and
its runnable live dictation example app (provided as a reference for how to integrate
Haas into an application):

- **Apple (iOS / iPadOS / macOS):** [`coreml/README.md`](coreml/README.md) — Swift
  package (`HaasCoreML`), CLI (`haas-coreml`), and native SwiftUI dictation app
  (`haas-coreml-app` / `swift/Examples/Dictation/`). Use `fp16` on Mac and `int8` on
  iPhone/iPad; includes on-device voiceprint enrollment (`speaker.mlpackage`).
- **Cross-platform C++ / CLI / Android NDK:** [`gguf/README.md`](gguf/README.md) —
  single-file GGUF converter (`q8_0` ~634 MB, `q4_k` ~344 MB), static C++17 binary
  (`haas-gguf`), and local live dictation UI example (`gguf/examples/dictate.py`).
- **Windows / Linux / macOS / Android (ONNX Runtime):** [`onnx/README.md`](onnx/README.md) —
  `int8` (~625 MB shared weights) and `fp16` (~1.2 GB) converter, zero-PyTorch Python
  runner (`ondevice.onnx.run`), on-device voiceprint enrollment (`speaker.onnx`), and
  local live dictation UI example (`onnx/examples/dictate.py`).

## Benchmarks (`Haas-ja-v1.5`, `asr-ja-bench v2.0`)

Full 8-subset offline evaluation (19,817 clips, 25.58 h, **batch size 1** on Apple M5 Max,
duration-weighted average scored with `jacer v1.2`) compared against the release H200 GPU
baseline (`haas_asr.fast`, FP8 + AOTInductor, batch 512):

| Runtime / Config | Precision / Size | CER strict (Δ vs GPU) | CER flex / kana | Pooled RTFx |
|---|---|---:|---:|---:|
| *GPU baseline (`haas_asr.fast`, H200, bs=512)* | *FP8 + AOTI* | *5.11%* | *2.97% / 2.13%* | *23,217* |
| **Core ML** (`cpuAndGPU`, M5 Max, bs=1) | `fp16` (1.2 GB) | **5.12%** (+0.01 pp) | 2.98% / 2.14% | **331.5** |
| **Core ML** (`cpuAndNeuralEngine`, M5 Max, bs=1) | `int8` (600 MB) | **5.12%** (+0.01 pp) | 2.98% / 2.14% | **318.7** |
| **GGUF** (`metal`, M5 Max, bs=1) | `f16` (1.18 GB) | **5.12%** (+0.01 pp) | 2.98% / 2.14% | **207.6** |
| **GGUF** (`metal`, M5 Max, bs=1) | `q8_0` (634 MB) | **5.12%** (+0.01 pp) | 2.98% / 2.14% | **219.4** |
| **GGUF** (`metal`, M5 Max, bs=1) | `q4_k` (344 MB) | **5.14%** (+0.03 pp) | 2.99% / 2.16% | **216.9** |
| **ONNX Runtime** (`cpu`, M5 Max, bs=1) | `int8` (733 MB dir) | **5.13%** (+0.03 pp) | 2.99% / 2.14% | **76.2** |
| **ONNX Runtime** (`cpu`, M5 Max, bs=1) | `fp16` (1.29 GB dir) | **5.12%** (+0.01 pp) | 2.99% / 2.14% | **58.8** |

## Directory Layout

```
ondevice/
  README.md       This overview
  _dictate_ui.*   Shared zero-dependency local web dictation UI for GGUF and ONNX examples
  common/         Shared by the converters and Python runners: decoder.bin, config and asset
                  writer, NumPy frontend, detokenizer, voiceprint check, long-audio cuts
  coreml/         Core ML converter, Swift package (HaasCoreML), CLI, macOS/iOS SwiftUI app
  gguf/           GGUF converter (F32/F16/Q8_0/Q4_K), static C++17 runtime, dictation UI example
  onnx/           ONNX Runtime converter (FP32/FP16/INT8), zero-PyTorch runner, dictation UI example
  reference/      Plain-PyTorch FP32 reference model & clip verification harness
```
