# Haas on ONNX Runtime

Run `Haas-ja-v1.5` and `Haas-ja-v1.0` via **ONNX Runtime** on **Windows**, **Linux**,
**macOS**, and **Android** — with zero PyTorch or NeMo dependencies at inference time.

## Recommended Setup

| Precision | Shared weights size (`v1.5`) | Notes |
|---|---|---|
| `int8` | ~625 MB (733 MB total dir) | Recommended for CPU; per-channel `QInt8` dynamic quantization |
| `fp16` | ~1.18 GB (1.29 GB total dir) | Half-size FP16 weight storage on disk (cast to FP32 at compute) |
| `fp32` | ~2.3 GB | Exact FP32 reference |

*Benchmarked on Apple M5 Max CPU (`CPUExecutionProvider`). Other ONNX Runtime Execution
Providers (`--provider dml|openvino|qnn|xnnpack|cuda`) are wired through `--provider` but
not yet benchmarked here. Offline and streaming encoder graphs share a single deduplicated
`encoder_weights.bin` (batch size 1, dynamic time axis). Each directory also includes
standard ONNX decoder graphs (`decoder_step.onnx`, `decoder_joint.onnx`), `decoder.bin`
for fast native BLAS decoding, and `speaker.onnx` (ReDimNet2) for on-device voice enrollment.*

## 1. Convert a `.nemo` Checkpoint

```bash
uv sync --group ondevice
uv run --group ondevice python -m ondevice.onnx.convert \
    --nemo Haas-ja-v1.5.nemo --name Haas-ja-v1.5 \
    --out outputs/onnx --precision int8 fp16
```

## 2. Run (CLI & Python API)

At inference time, only `onnxruntime`, `numpy`, and `soundfile` are required (install
`onnxruntime-directml`, `onnxruntime-openvino`, `onnxruntime-qnn`, or `onnxruntime-gpu`
for hardware acceleration):

```bash
# Offline (WAV, FLAC, etc.; audio > 30 s is split at quiet points automatically)
python -m ondevice.onnx.run outputs/onnx/Haas-ja-v1.5-int8 audio.wav --timing

# Output mode + focus mode (on-device voiceprint enrollment via speaker.onnx)
python -m ondevice.onnx.run outputs/onnx/Haas-ja-v1.5-int8 meeting.wav \
    --mode intended --enroll alice.wav --save-voiceprint alice.f32

# Custom vocabulary (accepts ASCII =/, and Japanese ＝/、/，)
python -m ondevice.onnx.run outputs/onnx/Haas-ja-v1.5-int8 audio.wav \
    --word "Haas=ハース、ハウス" --word "Third Intelligence=サードインテリジェンス"

# Streaming (Haas-ja-v1.5; default chunk=2, right=8 -> 800 ms latency)
python -m ondevice.onnx.run outputs/onnx/Haas-ja-v1.5-int8 audio.wav --stream --timing
```

| Flag | Default | Description |
|---|---|---|
| `--provider` | `auto` | ONNX Runtime Execution Provider: `auto`, `cpu`, `cuda`, `dml`, `coreml`, `openvino`, `qnn`, or `xnnpack` |
| `-t`, `--threads` | `min(10, cores)` | Number of CPU intra-op threads |
| `--decoder` | `native` | Decoder backend: `native` (fast NumPy/BLAS via `decoder.bin`) or `onnx` (`decoder_step.onnx` + `decoder_joint.onnx`) |
| `--mode` | model default (`verbatim`) | Output style for models with modes (`verbatim` or `intended`) |
| `--speaker` | none | Path to a unit-length float32 voiceprint (`.f32`) for focus mode |
| `--enroll` | none | Compute a voiceprint on-device from an enrollment clip via `speaker.onnx` (use `--save-voiceprint` to save it) |
| `--word` | none | Repeatable custom vocabulary entry (`written=reading1,reading2`; accepts ASCII `=`, `,` and Japanese `＝`, `、`, `，`) |
| `--alpha` | auto (`2.0` up to 20 words, tapering to `1.25` at 500+) | Custom vocabulary boosting strength (positive float) |
| `--stream` | off | Enable native incremental streaming (`Haas-ja-v1.5`) |
| `--chunk` | `2` (160 ms) | Streaming step size in 80 ms encoder frames: `1` (for 0.56–0.64 s) or `2` (for 0.72–1.12 s) |
| `--right` | `8` (640 ms) | Streaming lookahead in 80 ms encoder frames (recommended: `6`–`7` with `chunk=1`, `7`–`12` with `chunk=2`) |
| `--chunk-seconds` | `30.0` | Maximum offline chunk length in seconds before splitting at quiet points (range: `(0, 300]`) |
| `--warmup` | off | Run an untimed warm-up pass on the first clip before timing |
| `--timing` | off | Print model load time and RTFx on stderr |

### Python API

```python
from pathlib import Path
import soundfile as sf
from ondevice.onnx.boosting import Vocabulary
from ondevice.onnx.run import OnnxTranscriber

asr = OnnxTranscriber(Path("outputs/onnx/Haas-ja-v1.5-int8"))
audio, _ = sf.read("audio.wav", dtype="float32")

# Offline with mode, focus voiceprint, and custom vocabulary
vp = asr.voiceprint(sf.read("alice.wav", dtype="float32")[0])
words = Vocabulary.parse(["Haas=ハース、ハウス"])
text = asr.transcribe(audio, mode="intended", speaker=vp, vocabulary=words)

# Live streaming (Haas-ja-v1.5; default chunk=2, right=8 -> 800 ms latency)
stream = asr.make_stream_session(chunk=2, right=8, speaker=vp, vocabulary=words)
stream.push(audio)
while stream.ready():
    stream.step()
final_text = stream.flush()
```

For a live stream such as a microphone, `ondevice.common.live.LiveSession` works as
`haas_asr.LiveSession` does, by streaming (`Haas-ja-v1.5`) or draft and commit
(`method="draft"`, any model); see [Live transcription](../../README.md#live-transcription)
for how they differ:

```python
from ondevice.common.live import LiveSession

live = LiveSession(
    lambda phrase: asr.transcribe(phrase, mode="intended"),
    method="stream",  # or "draft"
    open_stream=lambda: asr.make_stream_session(mode="intended"),
)
for samples in microphone():  # 16 kHz mono float32
    live.push(samples)
    while live.step():
        pass
    print(live.text + live.draft)
final_text = live.flush()
```

## 3. Try the Example Dictation App

A zero-dependency local browser dictation app (`examples/dictate.py`) runs
`OnnxTranscriber` live (streaming or draft and commit, modes, custom words, and on-device
voice enrollment) on macOS, Linux, and Windows:

```bash
uv run --group ondevice python -m ondevice.onnx.examples.dictate \
    outputs/onnx/Haas-ja-v1.5-int8
```

## Benchmarks

### Apple M5 Max CPU only — Offline (`Haas-ja-v1.5`, `asr-ja-bench v2.0`, 19,817 clips / 25.58 h, batch size 1)

Duration-weighted average scored with `jacer v1.2` against the release H200 GPU baseline
(`haas_asr.fast` FP8 + AOTInductor, batch 512: CER strict **5.11%** / flex **2.97%** /
kana **2.13%**):

| Precision | CER strict (Δ vs GPU) | CER flex / kana | Pooled RTFx |
|---|---:|---:|---:|
| `int8` CPU | **5.13%** (+0.03 pp) | 2.99% / 2.14% | **76.2** |
| `fp16` CPU | **5.12%** (+0.01 pp) | 2.99% / 2.14% | **58.8** |

- **Streaming (`int8` CPU, 10-clip FLEURS+JSUT set)**: **2.2 RTFx** (`chunk=1, right=6`, 0.56 s), **4.3 RTFx** (`chunk=2, right=8`, 0.80 s default), **4.0 RTFx** (`chunk=2, right=12`, 1.12 s).
- **On-device speaker enrollment (`speaker.onnx`)**: **0.31 s** on CPU.
