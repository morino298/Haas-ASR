# Haas in GGUF (C++ / ggml)

Run `Haas-ja-v1.5` and `Haas-ja-v1.0` from a single self-contained GGUF file using
`haas-gguf`, a zero-dependency static C++17 binary built on [ggml](https://github.com/ggml-org/ggml)
(Metal on Apple, multi-core CPU everywhere, plus optional BLAS / Vulkan / CUDA).

## Recommended Setup

| Target | Quantization | File size (`v1.5`) | Backend | Notes |
|---|---|---|---|---|
| **General on-device (default)** | `q8_0` | 634 MB | `metal` / `cpu` | Matches `f16` CER (5.12%) at half the size; fastest on CPU & Metal |
| **Storage-constrained devices** | `q4_k` | 344 MB | `metal` / `cpu` | Half the size of `q8_0` (+0.02 pp CER vs `q8_0`) |
| **Highest fidelity** | `f16` | 1.18 GB | `metal` / `cpu` | Full half-precision weights (+0.01 pp vs H200) |

## 1. Convert a `.nemo` Checkpoint

```bash
uv sync --group ondevice
uv run --group ondevice python -m ondevice.gguf.convert \
    --nemo Haas-ja-v1.5.nemo --out outputs/haas-ja-v1.5-q8_0.gguf --type q8_0
```

Available `--type` options: `f32`, `f16`, `q8_0`, `q4_k`.

### Model file

The file holds the weights under their NeMo names and the model's settings as `haas.*`
metadata keys (the layout is described at the top of `convert.py`). `haas-gguf` checks a
file when it loads it and refuses one whose metadata and tensors disagree. Besides the
architecture keys it requires:

| Key | Meaning |
|---|---|
| `haas.decoding.durations` | The TDT durations, in encoder frames |
| `haas.decoding.max_symbols` | Labels emitted at one frame before decoding moves on; `0` means the model sets no limit (decoding then stops with an error after 65,536 labels at one frame) |
| `haas.unified.left`, `haas.unified.chunk`, `haas.unified.right` | The streaming window in encoder frames, for a model with streaming; all three or none |

The converter always writes them.

## 2. Build `haas-gguf`

Requires CMake 3.18+ and a C++17 compiler (on macOS, Command Line Tools are sufficient):

```bash
cmake -S ondevice/gguf -B build
cmake --build build -j
```

Optional CMake flags for non-Apple platforms:
- `-DHAAS_GGUF_BLAS=ON` — OpenBLAS / MKL for CPU `f32`/`f16` matmuls and decoder GEMV
- `-DHAAS_GGUF_VULKAN=ON` — Vulkan GPU backend (Windows, Linux, Android)
- `-DHAAS_GGUF_CUDA=ON` — NVIDIA CUDA backend
- `-DGGML_NATIVE=OFF` — portable binary for distribution across CPUs

## 3. Run

Input audio must be mono 16 kHz WAV (16-bit PCM or 32-bit float). Audio longer than
`--chunk-seconds` (default 30 s) is automatically split at quiet points.

```bash
# Offline
build/haas-gguf -m outputs/haas-ja-v1.5-q8_0.gguf -f audio.wav

# Output mode (verbatim / intended)
build/haas-gguf -m outputs/haas-ja-v1.5-q8_0.gguf -f audio.wav --mode intended

# Focus mode (takes a unit-length 192-float32 voiceprint saved from haas_asr, Core ML, or ONNX)
build/haas-gguf -m outputs/haas-ja-v1.5-q8_0.gguf -f meeting.wav --speaker alice.f32

# Custom vocabulary (repeatable; accepts ASCII =/, and Japanese ＝/、/，)
build/haas-gguf -m outputs/haas-ja-v1.5-q8_0.gguf -f audio.wav \
    --word "Haas=ハース、ハウス" --word "Third Intelligence=サードインテリジェンス"

# Streaming (Haas-ja-v1.5; default chunk=2, right=8 -> 800 ms latency)
build/haas-gguf -m outputs/haas-ja-v1.5-q8_0.gguf -f audio.wav --stream
```

### Live transcription

`--live-stdin` transcribes a live stream such as a microphone as `haas_asr.LiveSession`
does, with `--method stream` (default; `Haas-ja-v1.5`) or `--method draft` (any model); see
[Live transcription](../../README.md#live-transcription) for how they differ.

The input is framed as for `--stream-stdin`: a `uint32` sample count followed by that many
`float32` samples (mono, 16 kHz), at most 60 s a frame; a count of `0`, or the end of the
input, ends the stream. `haas-gguf` prints `READY` once the model is loaded, then one line
after every frame: the committed text, a tab, and the current draft (always empty for
`stream`). Line breaks and tabs inside the texts are printed as spaces. The last line is the
final transcript (no tab), and timings go to stderr.

```bash
build/haas-gguf -m outputs/haas-ja-v1.5-q8_0.gguf --live-stdin --method draft
```

| Flag | Default | Description |
|---|---|---|
| `-m`, `--model` | required | Path to the `.gguf` model file |
| `-f`, `--file` | required (except with `--stream-stdin` and `--live-stdin`) | Audio file to transcribe (repeatable; a bare path works too) |
| `-h`, `--help` | | Print the options and exit |
| `--backend` | `auto` | Compute backend: `auto`, `cpu`, `metal`, `vulkan`, or `cuda` |
| `-t`, `--threads` | `min(16, cores)` | Number of CPU worker threads |
| `--mode` | model default (`verbatim`) | Output style for models with modes (`verbatim` or `intended`) |
| `--speaker` | none | Path to a unit-length 192-float32 voiceprint (`.f32`) for focus mode |
| `--word` | none | Repeatable custom vocabulary entry (`written=reading1,reading2`; accepts ASCII `=`, `,` and Japanese `＝`, `、`, `，`) |
| `--alpha` | auto (`2.0` up to 20 words, tapering to `1.25` at 500+) | Custom vocabulary boosting strength (positive float) |
| `--stream` | off | Enable native incremental streaming (`Haas-ja-v1.5`) |
| `--stream-stdin` | off | Read framed float32 PCM at the model's sample rate (16 kHz) from stdin (`uint32 count` + samples, at most 60 s a frame; `0` flushes) and print the transcript after each frame |
| `--live-stdin` | off | Live transcription phrase by phrase over stdin (framed as `--stream-stdin`; see [Live transcription](#live-transcription)) |
| `--method` | `stream` | `--live-stdin` method: `stream` (models with streaming) or `draft` (any model) |
| `--pause` | `1.0` | `--live-stdin`: seconds of silence that end a phrase |
| `--max-phrase` | `30` for `stream`, `14` for `draft` | `--live-stdin`: longest phrase in seconds; a longer one is cut (for `draft`, at the quietest point of its last 3 s) and the rest starts the next phrase |
| `--chunk` | the model's (`2`, 160 ms, for `Haas-ja-v1.5`) | Streaming step size in 80 ms encoder frames: `1` (for 0.56–0.64 s) or `2` (for 0.72–1.12 s) |
| `--right` | the model's (`8`, 640 ms, for `Haas-ja-v1.5`) | Streaming lookahead in 80 ms encoder frames (recommended: `6`–`7` with `chunk=1`, `7`–`12` with `chunk=2`) |
| `--chunk-seconds` | `30.0` | Maximum offline chunk length in seconds before splitting at quiet points (range: `5`–`300`) |
| `--warmup` | `0` | Number of untimed warm-up runs on the first file before timing |
| `--repeat` | `1` | Number of timed runs per file (reports median timings) |
| `--dump` | none | Directory to write each file's mel features, encoder output, joint logits and tokens to, as `.npy` (offline, audio within one chunk) |
| `--verbose` | off | Show ggml's log (backend and device details) on stderr |

To export a voiceprint from Python `haas_asr`:

```python
vp = model.embed_speaker(enrollment_audio)  # mono float32, 16 kHz
vp.float().cpu().numpy().astype("<f4").tofile("alice.f32")
```

## 4. Try the Example Dictation App

A zero-dependency local browser dictation app (`examples/dictate.py`) drives `haas-gguf`
live (`--live-stdin` with either method, modes, and custom words) on macOS, Linux, and
Windows:

```bash
uv run --group ondevice python -m ondevice.gguf.examples.dictate \
    --bin build/haas-gguf --model outputs/haas-ja-v1.5-q8_0.gguf
```

Pass `--speaker alice.f32` to enable focus mode in the UI.

## 5. Tests

The build also produces three unit-test binaries, which `ctest` runs:

```bash
(cd build && ctest)   # with a multi-config generator (Visual Studio, Xcode): ctest -C Release
```

The Python tests convert a tiny random-weight model built on the fly and compare
`haas-gguf` with the PyTorch reference (`ondevice/reference`) stage by stage, using
`--dump`. They need no model file; the ones that run the binary are skipped unless
`HAAS_GGUF_BIN` is set:

```bash
HAAS_GGUF_BIN=build/haas-gguf uv run --group ondevice pytest tests/ondevice -k gguf
```

| Variable | Used for |
|---|---|
| `HAAS_GGUF_BIN` | Path to the built `haas-gguf` (the unit-test binaries are looked up next to it) |
| `HAAS_GGUF` | A converted `.gguf` file: runs the input checks on a real model |
| `HAAS_NEMO` | The `.nemo` file it was converted from: with an `f32` file in `HAAS_GGUF`, compares the real model with the reference, and runs a full conversion |

To check transcripts of real speech, write a check file for your model with the reference,
transcribe the same clips with `haas-gguf`, and compare (see
`ondevice/reference/check_clips.py` for the clips and the file formats):

```bash
uv run --group ondevice python -m ondevice.reference.check_clips \
    --nemo Haas-ja-v1.5.nemo --name Haas-ja-v1.5 --manifests path/to/manifests \
    --out my_check.json
uv run --group ondevice python -m ondevice.reference.check_clips \
    --compare transcripts.json --check my_check.json
```

## Benchmarks

### Apple M5 Max — Offline (`Haas-ja-v1.5`, `asr-ja-bench v2.0`, 19,817 clips / 25.58 h, batch size 1)

Duration-weighted average scored with `jacer v1.2` against the release H200 GPU baseline
(`haas_asr.fast` FP8 + AOTInductor, batch 512: CER strict **5.11%** / flex **2.97%** /
kana **2.13%**):

| File | Backend | CER strict (Δ vs GPU) | CER flex / kana | Pooled RTFx |
|---|---|---:|---:|---:|
| `f16` (1.18 GB) | Metal | **5.12%** (+0.01 pp) | 2.98% / 2.14% | **207.6** |
| `q8_0` (634 MB) | Metal | **5.12%** (+0.01 pp) | 2.98% / 2.14% | **219.4** |
| `q4_k` (344 MB) | Metal | **5.14%** (+0.03 pp) | 2.99% / 2.16% | **216.9** |

### CPU & Streaming Highlights (Apple M5 Max, `q8_0`)

- **CPU offline (16 threads)**: **68.3 RTFx** (10-clip FLEURS+JSUT set)
- **Metal streaming**: **5.0 RTFx** (`chunk=1, right=6`, 0.56 s), **10.0 RTFx** (`chunk=2, right=8`, 0.80 s default), **10.1 RTFx** (`chunk=2, right=12`, 1.12 s)

## Notes & Licence

- `haas-gguf` does not embed the ReDimNet2 speaker enrollment network; pass a precomputed
  voiceprint via `--speaker`.
- ggml (v1.2.0) is MIT-licensed and statically linked into `haas-gguf`; ship ggml's
  `LICENSE` notice with any distributed binary.
