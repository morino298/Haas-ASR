<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/haas-asr-logo-dark.png">
    <img src="assets/haas-asr-logo-light.png" alt="Haas-ASR" width="400">
  </picture>
</p>

<!-- TODO(release): update the blog post link to the v1.5 post at release. -->
<p align="center">
  🤗 <a href="https://huggingface.co/third-intelligence/Haas-ja-v1.5">Model</a>&nbsp;&nbsp;|&nbsp;&nbsp;🖥️ <a href="https://huggingface.co/spaces/third-intelligence/Haas-ja-v1.5">Demo</a>&nbsp;&nbsp;|&nbsp;&nbsp;📑 <a href="https://third-intelligence.com/ja/posts/haas-ja-v1-release">Blog</a>&nbsp;&nbsp;|&nbsp;&nbsp;📊 <a href="https://huggingface.co/datasets/third-intelligence/asr-ja-bench">Benchmark</a>&nbsp;&nbsp;|&nbsp;&nbsp;📏 <a href="https://github.com/third-intelligence/jacer">jacer</a>
</p>

<p align="center">
  <b>English</b>&nbsp;&nbsp;|&nbsp;&nbsp;<a href="README_ja.md">日本語</a>
</p>

Inference code for the **Haas** (Hear Anything At Speed) speech recognition models.

## News

- **2026-12-18**: **Haas-ja-v1.5**
  ([model card](https://huggingface.co/third-intelligence/Haas-ja-v1.5)), adding
  [transcription modes](#transcription-modes), [live transcription](#live-transcription),
  [focus mode](#focus-mode), [fast transcription](#fast-transcription), and
  [on-device runtimes](#on-device). [Custom vocabulary](#custom-vocabulary) is updated
  so a registered word is less likely to appear where it was not said.
- **2026-10-22**: **Haas-ja-v1.0**
  ([model card](https://huggingface.co/third-intelligence/Haas-ja-v1.0)), the first
  release. Its results are in [docs/Haas-ja-v1.0.md](docs/Haas-ja-v1.0.md).

## Introduction

The current release, **Haas-ja-v1.5**, is a Japanese speech recognition model built on a
FastConformer encoder and a Token-and-Duration Transducer (TDT) decoder with a Kimi Delta
Attention (KDA) prediction network. One set of weights transcribes offline and as a live
stream, writes in the style you ask for (`verbatim` or `intended`), and can follow a
registered speaker in noisy or overlapping speech.

![Haas-ja-v1.5 architecture](assets/architecture.png)

## Models

This package runs every Haas model. Calling an unsupported feature on an earlier model
(such as `mode=`, a voiceprint, or streaming on Haas-ja-v1.0) raises a `ValueError`.

| | [Haas-ja-v1.5](https://huggingface.co/third-intelligence/Haas-ja-v1.5) | [Haas-ja-v1.0](https://huggingface.co/third-intelligence/Haas-ja-v1.0) |
|---|:-:|:-:|
| Offline & long-form transcription | ✓ | ✓ |
| [Custom vocabulary](#custom-vocabulary), [speaker labels](#speaker-labels-with-nemotron-3-diarization) | ✓ | ✓ |
| [Fast transcription](#fast-transcription), [on-device](#on-device) | ✓ | ✓ |
| [Live transcription](#live-transcription): draft and commit | ✓ | ✓ |
| [Transcription modes](#transcription-modes) | ✓ | |
| [Live transcription](#live-transcription): streaming | ✓ | |
| [Focus mode](#focus-mode) | ✓ | |
| Results | [below](#results) | [docs/Haas-ja-v1.0.md](docs/Haas-ja-v1.0.md) |

## Results

On [asr-ja-bench](https://huggingface.co/datasets/third-intelligence/asr-ja-bench) v2.0
(19,817 utterances / 25.58 h across 6 public Japanese corpora — 8 subsets including JVS
normal, whisper, and falsetto), **Haas-ja-v1.5** reaches a duration-weighted CER strict of
**5.11%** (flex **2.97%** / kana **2.13%**), a 15% relative reduction from Haas-ja-v1.0
(6.00%) and the lowest CER among evaluated open-weight models.

![Duration-weighted CER strict of each model on asr-ja-bench v2.0](assets/v1.5_cer_bars.png)

The table below gives each model's CER on every subset, with the weighted mean and RTFx.
In each cell, the top value is CER strict and the bottom values are CER flex / kana
(%, lower is better):

![CER of each model on asr-ja-bench v2.0 and RTFx](assets/v1.5_cer_table.png)

With `haas_asr.fast` on a single NVIDIA H200 (batch size 512), Haas-ja-v1.5 reaches
**23,217 RTFx** (~0.16 s per hour of audio) — roughly **7.3×** faster than Haas-ja-v1.0 on
its original release path (3,162 RTFx on the same GPU, batch size, and benchmark).

![Throughput (RTFx) of open-weight models on one NVIDIA H200](assets/v1.5_rtfx_bars.png)

In terms of inference cost, Haas-ja-v1.5 transcribes **1,752–2,348 hours of audio per
US\$1** (~US\$0.0004–0.0006/hour on H200) — roughly **175×** more audio per dollar than
MAI-Transcribe 2 / 2.5 (US\$0.10/hour):

![Accuracy (100 - CER strict) vs. audio hours transcribed per US$1](assets/v1.5_accuracy_vs_cost.png)

<!-- TODO(release): confirm v1.5 blog post URL. -->
For full evaluation details — including streaming, noise robustness (`asr-ja-noise-bench`),
Focus mode, punctuation F1, and on-device benchmarks — see the
[release blog post](https://third-intelligence.com/ja/posts/haas-ja-v1-5-release). Results
of earlier releases: [Haas-ja-v1.0](docs/Haas-ja-v1.0.md).

## Getting started

### Requirements

- **Python:** Python 3.11+ and NeMo 2.7 (installed automatically via `uv sync` or `pip`);
  runs on NVIDIA GPUs (CUDA), Apple Silicon (MPS), and CPU. Python 3.12 is required only
  when using the optional Nemotron-3-Diarization integration (`examples/speakers/`,
  `demos/diarizer/`).
- **On-device (optional):** Core ML (macOS 15+ / iOS 18+), GGUF (CMake 3.18+ and C++17),
  or ONNX Runtime — no PyTorch required at runtime.

### Install

Clone the repository and install with [uv](https://docs.astral.sh/uv/) (uses the exact
tested dependency versions in `uv.lock`):

```bash
git clone https://github.com/third-intelligence/Haas-ASR.git
cd Haas-ASR
uv sync
uv run python examples/quickstart.py --model third-intelligence/Haas-ja-v1.5 example.wav
```

Or install into an existing environment with `pip`:

```bash
pip install "haas-asr @ git+https://github.com/third-intelligence/Haas-ASR.git"
```

### Quickstart

```python
import haas_asr
import haas_asr.fast

model = haas_asr.load_model(
    "third-intelligence/Haas-ja-v1.5", device="auto"
)  # or "cuda" / "mps" / "cpu"
fast = haas_asr.fast.accelerate(model)

audio = haas_asr.load_audio("example.wav")  # WAV, FLAC, MP3, or OGG -> 16 kHz mono float32
texts = fast([audio])  # short clips (<= 30 s)
print(texts[0])

# Long recordings (> 30 s): splits at quiet points and transcribes in batches
long_text = haas_asr.transcribe_longform(model, haas_asr.load_audio("recording.flac"))
```

`haas_asr.fast.accelerate(model)` installs the fast inference engine in place across CUDA,
MPS, and CPU (and `transcribe_longform`, `LiveSession`, `StreamSession`, and
`transcribe_streaming` use it automatically). Call `haas_asr.transcribe(model, [audio])` directly if you want NeMo's
standard path. `load_model` returns a standard NeMo `ASRModel`; if you call
`ASRModel.from_pretrained` yourself, `import haas_asr` first so NeMo can build the custom
model classes. See [`examples/`](examples/) for runnable scripts.

## Features

### Transcription modes

Haas-ja-v1.5 writes the same audio in one of two styles, chosen per call or as a default:

- `verbatim` (default): what was said, fillers and restarts included;
- `intended`: what the speaker meant to say, without fillers or restarts.

```python
model.modes  # ['verbatim', 'intended']
texts = fast([audio], mode="intended")
model.set_mode("intended")  # default for subsequent calls
```

`transcribe`, `transcribe_longform`, `LiveSession`, and the other streaming APIs all accept
`mode=`.

### Live transcription

`LiveSession` transcribes audio as it arrives, such as a microphone or a call: push audio
in blocks of any size, and read the text so far at any time.

```python
live = haas_asr.LiveSession(model)  # streaming
# With options (draft and commit, intended mode, focus mode, custom vocabulary):
# live = haas_asr.LiveSession(model, method="draft", mode="intended", speaker=voiceprint, vocabulary=vocabulary)
for samples in microphone():  # 16 kHz mono float32, any block size
    live.push(samples)
    while live.step():
        pass
    print(live.text + live.draft)  # final text so far, then the draft ("draft" only)
text = live.flush()
```

The session splits the audio into phrases at silences and transcribes each phrase with one of
two methods (see the figure for how they work):

- **Streaming** (`method="stream"`, default): text is final as soon as it appears.
- **Draft and commit** (`method="draft"`, also Haas-ja-v1.0): a draft is shown and rewritten
  until the phrase ends, then committed. More accurate than streaming, for uses where
  accuracy matters more than final text at once.

![How draft and commit (a) and streaming (b) turn live audio into text](assets/v1.5_streaming_methods.png)

`live.phrases` lists the committed phrases with their times; `phrases=haas_asr.PhraseConfig(...)`
changes how the audio is split. The real-time demo offers both methods; see [`demos/README.md`](demos/README.md).

#### Streaming latency

Streaming decodes audio in chunks of 80 ms encoder frames once the configured right context
has arrived, giving an algorithmic latency of `(chunk + right) × 80 ms` plus compute time.
Set the window with `LiveSession(model, chunk=..., right=...)`, using `chunk` 1 or 2:

- `chunk=2`, `right` 7–12 (**0.72–1.12 s**; default `right=8`, 0.80 s);
- `chunk=1`, `right` 6–7 (**0.56–0.64 s**), for lower latency at about half the throughput.

Below 0.56 s, CER rises sharply.

![Streaming CER strict vs. algorithmic latency and throughput on asr-ja-bench v2.0](assets/v1.5_stream_cer_vs_latency.png)

#### Streaming one utterance

When your audio already comes in utterances (from your own voice activity detection, or
turns in a telephony stack), stream each one with `StreamSession`, which does not split:

```python
session = haas_asr.StreamSession(model)  # default: chunk=2, right=8 (0.80 s)
for samples in utterance_audio():
    session.push(samples)
    while session.ready():
        session.step()
    print(session.text)  # emitted tokens are final
text = session.flush()
```

`haas_asr.transcribe_streaming(model, audios, chunk=2, right=8)` streams whole clips in
batches, to evaluate streaming.

### Focus mode

Given a short enrollment clip of one speaker's voice alone (0.5–60 s), Haas-ja-v1.5
computes a voiceprint with its built-in [ReDimNet2](https://github.com/PalabraAI/redimnet2)
speaker encoder and follows that speaker in noisy or overlapping speech (without
guaranteeing other voices are completely excluded):

```python
enrollment = haas_asr.load_audio("speaker.wav")
voiceprint = haas_asr.embed_speaker(model, enrollment)

texts = fast([audio], speaker=voiceprint)
live = haas_asr.LiveSession(model, speaker=voiceprint)

# Mix multiple speakers and unconditioned clips (None) in a single batch:
texts = fast([a, b, c], speaker=[vp_a, None, vp_c])
```

Without a voiceprint (or for `None` entries), the model behaves identically to the
unconditioned model.

![Focus mode: CER strict vs. SIR on two-speaker overlapped speech](assets/v1.5_focus_cer_vs_sir.png)

On two-speaker overlapped speech built from JVS and SpeechBSD, focus mode lowers CER strict
from 21.54% to 5.84% at SIR 5 dB. Without overlap it matches the unconditioned model
(4.25% vs. 4.14%).

### Custom vocabulary

Register domain terms and names with optional readings (usually kana) to boost them during
decoding and format them in their written form:

```python
vocabulary = haas_asr.Vocabulary(
    {"Haas": ["ハース"], "Third Intelligence": ["サードインテリジェンス"]}
)
texts = fast([audio], vocabulary=vocabulary)
long_text = haas_asr.transcribe_longform(model, audio, vocabulary=vocabulary)
live = haas_asr.LiveSession(model, vocabulary=vocabulary)
```

- **Boosting & guard:** Readings are boosted via NeMo's
  [GPU phrase boosting](https://docs.nvidia.com/nemo-framework/user-guide/latest/nemotoolkit/asr/asr_customization/word_boosting.html),
  with default strength (`alpha`) scaling automatically with list size (`2.0` up to 20
  words, tapering to `1.25` at 500+ words; pass `alpha=` to override). Non-speech audio is
  skipped, and each clip is decoded both plain and boosted from a single encoder pass
  (~1.3× decode time), keeping only bounded whole-word edits. Streaming applies the same
  guard incrementally so emitted text never rewrites.
- **Matching:** Case-, width-, and space-insensitive; hiragana readings match both
  hiragana and katakana, while katakana readings match katakana only at katakana word
  boundaries (register katakana compounds separately if needed).

```bash
uv run python examples/transcribe_longform.py --model third-intelligence/Haas-ja-v1.5 \
    example.flac --words "Haas=ハース,ハウス" "Third Intelligence=サードインテリジェンス"
```

### Speaker labels with Nemotron-3-Diarization

Combine Haas with NVIDIA's
[Nemotron-3-Diarization](https://huggingface.co/nvidia/Nemotron-3-Diarization) to produce
speaker-labelled transcripts:

```bash
uv run --project examples/speakers python examples/speakers/transcribe_with_speakers.py \
    example.wav --fast
```

```
[00:00:00.8] Speaker 1: 本日はよろしくお願いします
[00:00:03.1] Speaker 2: こちらこそ、よろしくお願いします
```

Because Nemotron-3-Diarization requires a newer NeMo than `haas-asr` pins,
[`examples/speakers/`](examples/speakers/) uses its own `uv` environment (leaving the
default environment unchanged). Pass `--words` to combine with custom vocabulary.

## Fast transcription

`haas_asr.fast` runs the same model work as `haas_asr.transcribe` scheduled for high
throughput across **CUDA**, **CPU**, and **Apple Silicon (MPS)**:

- **CUDA:** dynamic MXFP8 on Blackwell, FP8 + AOTInductor on Hopper, BF16 on Ampere+,
  fused Triton kernels, and a fused CUDA-graph TDT decoder.
- **CPU:** pure-PyTorch KDA (no CUDA/Triton; also selectable via `HAAS_KDA_BACKEND=torch`),
  native hardware BF16 (AMX / AVX-512) or FP32, compiled/folded Conformer layers, and an
  active-row CPU TDT decoder (pass `precision="int8"` for opt-in dynamic INT8 on older x86
  CPUs, and `torch.set_num_threads(...)` to tune threads).
- **Apple Silicon (MPS):** folded BF16 encoder on Metal + active-row float32 CPU TDT decoder.

```python
fast = haas_asr.fast.accelerate(model)
for texts in fast.pipelined(batches):  # overlaps encode and decode across batches
    ...
```

Warm up with a few representative clips before benchmarking, as the first calls compile the
encoder. Some fused kernels round differently from NeMo's path, so occasional transcripts
can differ slightly. See [docs/fast-inference.md](docs/fast-inference.md) and
[`examples/transcribe_fast.py`](examples/transcribe_fast.py) for details.

## On-device

Haas also runs locally without an NVIDIA GPU or PyTorch, supporting offline, long-form,
streaming, modes, focus mode, and custom vocabulary on `Haas-ja-v1.5` (and offline + custom
vocabulary on `Haas-ja-v1.0`):

- **Core ML** ([`ondevice/coreml/README.md`](ondevice/coreml/README.md)): macOS 15+ and iOS 18+ (`HaasCoreML` Swift package, CLI, and SwiftUI dictation app on Apple GPU / Neural Engine / CPU).
- **GGUF** ([`ondevice/gguf/README.md`](ondevice/gguf/README.md)): macOS, Linux, Windows, and Android NDK (`haas-gguf` static C++17 binary on [ggml](https://github.com/ggml-org/ggml) with Metal, CPU, and optional BLAS / Vulkan / CUDA).
- **ONNX Runtime** ([`ondevice/onnx/README.md`](ondevice/onnx/README.md)): Windows, Linux, macOS, and Android (`ondevice.onnx` zero-PyTorch runner with on-device speaker enrollment).

See [`ondevice/README.md`](ondevice/README.md) for the feature matrix, benchmarks, and
conversion/build instructions.

## Demos

Two local browser demos run on your machine — CUDA GPU, Apple Silicon (MPS), or CPU (using
`haas_asr.fast` by default): long-form transcription of uploaded or recorded audio, and
real-time captions (streaming or draft and commit) from the microphone or a local file. Both pages support writing
styles (`verbatim` / `intended`), custom vocabulary, Focus mode, transcript download
(TXT / SRT), and optional speaker labels with NVIDIA's Nemotron-3-Diarization.

```bash
uv sync --group demo
uv run python -m demos.app      # then open http://localhost:7860
```

See [`demos/README.md`](demos/README.md) for options, enabling speaker labels, and how the
real-time demo works.

## Evaluation

The results above are measured on
[asr-ja-bench](https://huggingface.co/datasets/third-intelligence/asr-ja-bench) v2.0.
Because the dataset repository ships sample lists and a `rebuild.py` script (no audio),
build the benchmark directory locally (`asr-ja-bench-v2.0/`) as its card describes, then
evaluate with `--bench` pointing to that directory:

```bash
uv sync --group eval

# Fast inference (default precision/backend; add --precision bf16 for bfloat16)
uv run python examples/evaluate_asr_ja_bench.py \
    --model third-intelligence/Haas-ja-v1.5 --bench path/to/asr-ja-bench-v2.0 --fast

# Standard NeMo inference (bfloat16)
uv run python examples/evaluate_asr_ja_bench.py \
    --model third-intelligence/Haas-ja-v1.5 --bench path/to/asr-ja-bench-v2.0
```

Both commands evaluate every subset found in the benchmark directory (pass `--subset` to
pick some), preload audio into memory before timing, and report CER strict, flex, and kana
([jacer](https://github.com/third-intelligence/jacer)) alongside RTFx per subset and
overall. Pass `--mode intended` for intended style or `--out <dir>` to save hypotheses and
`summary.json`. For noise-robustness evaluation on
[asr-ja-noise-bench](https://huggingface.co/datasets/third-intelligence/asr-ja-noise-bench),
see [`examples/evaluate_asr_ja_noise_bench.py`](examples/evaluate_asr_ja_noise_bench.py).

## Acknowledgements

Haas stands on the work of many people, and we are grateful to all of them.
It builds on [NVIDIA NeMo](https://github.com/NVIDIA/NeMo) and the
[Parakeet-TDT](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v2) architecture: a
[FastConformer](https://arxiv.org/abs/2305.05084) encoder with a
[Token-and-Duration Transducer](https://arxiv.org/abs/2304.06795) decoder. Its
prediction network uses Kimi Delta Attention from
[Kimi Linear](https://arxiv.org/abs/2510.26692), run on the kernels of
[flash-linear-attention](https://github.com/fla-org/flash-linear-attention), and it was
trained with [Lhotse](https://github.com/lhotse-speech/lhotse). The speaker network is
[ReDimNet2](https://github.com/PalabraAI/redimnet2) (Yakovlev and Okhotnikov,
[arXiv 2603.11841](https://arxiv.org/abs/2603.11841); MIT). The on-device runtimes use
[ggml](https://github.com/ggml-org/ggml), [Core ML Tools](https://github.com/apple/coremltools),
and [ONNX Runtime](https://onnxruntime.ai/). The speaker-label example and demo use
NVIDIA's [Nemotron-3-Diarization](https://huggingface.co/nvidia/Nemotron-3-Diarization)
(OpenMDW-1.1). We thank the authors of these projects for making them openly available.

We also thank the creators of [ReazonSpeech](https://huggingface.co/datasets/reazon-research/reazonspeech),
[Common Voice](https://commonvoice.mozilla.org) and
[YODAS](https://huggingface.co/datasets/espnet/yodas), whose openly released speech
made training possible; the authors of JSUT, JVNV, TEDxJP-10K, FLEURS, SpeechBSD, and
JVS, whose test sets make up
[asr-ja-bench](https://huggingface.co/datasets/third-intelligence/asr-ja-bench); and the
authors of WHAM!, ESC-50, UrbanSound8K, and FMA, whose recordings provide the noise in
[asr-ja-noise-bench](https://huggingface.co/datasets/third-intelligence/asr-ja-noise-bench).

## License

The code in this repository is released under the [Apache 2.0 License](LICENSE), as
are the Haas-ja-v1.0 and Haas-ja-v1.5 model weights. Third-party components retain their
respective licenses; the copied ReDimNet2
code is under its MIT license ([`src/haas_asr/_redimnet2/LICENSE`](src/haas_asr/_redimnet2/LICENSE)).
