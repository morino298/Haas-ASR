# Fast transcription (`haas_asr.fast`)

`haas_asr.fast` accelerates both **Haas-ja-v1.5** and **Haas-ja-v1.0** on **NVIDIA GPUs
(CUDA)**, **CPUs (Linux / macOS / Windows)**, and **Apple Silicon GPUs (MPS)**. It takes
the same options as `haas_asr.transcribe` (custom vocabulary, mode, voiceprints), and
long-form and streaming on the same model run faster too. A few transcripts can differ
slightly from those of `haas_asr.transcribe`, because some parts round differently in
bfloat16 / FP8 / MXFP8.

On `asr-ja-bench v2.0`, `Haas-ja-v1.5` with `haas_asr.fast` reaches **23,217 RTFx** on a
single NVIDIA H200 (batch size 512, **5.11%** CER strict — ~7.3× faster than the original
v1.0 release path).

## Quick start

```python
import haas_asr
import haas_asr.fast

# Works with device="cuda" (NVIDIA GPU), device="cpu" (any CPU), or device="mps" (Mac GPU):
model = haas_asr.load_model("third-intelligence/Haas-ja-v1.5", device="auto")
fast = haas_asr.fast.accelerate(model)  # auto-selects the fastest stack for the device

audios = [haas_asr.load_audio(path) for path in paths]
texts = fast(audios)
```

[`examples/transcribe_fast.py`](../examples/transcribe_fast.py) transcribes a list of
files this way.

## How to use it

### 1. Load the model and accelerate it

Load the model on `"cuda"`, `"cpu"`, `"mps"`, or `"auto"`, then call `accelerate(model)`.
It picks the fastest path for the device automatically and changes the model in
place, so `model.transcribe`, `haas_asr.transcribe`, `haas_asr.transcribe_longform`, and
streaming on this model use the faster parts too. `fast.installed` lists the parts that
are on; anything that does not apply to the model is skipped with a message saying why.

### 2. Warm up

The first call of each kind compiles and is much slower; the results are the same
either way. Warm up when the first request must be fast (a server) or before timing
anything. A one-off batch job can skip this step: its first call takes the compile time
instead.

Run a batch of typical clips, then only the lines for the paths you use (each builds its
own graphs). In a long-running process, finish with `gc.freeze()`: it keeps Python's
garbage collector off the model's large heap, so that its full passes do not stall calls.

```python
import gc

warm = [haas_asr.load_audio(path) for path in sample_paths]  # a few typical clips

fast(warm)  # always: a batch, as large as your calls
fast(warm[:1])  # if you call with a single clip
fast(warm, speaker=voiceprint)  # if you use focus mode
fast(warm, vocabulary=vocabulary)  # if you use a custom vocabulary
haas_asr.transcribe_streaming(model, warm[:1])  # if you stream

gc.collect()
gc.freeze()
```

### 3. Transcribe

```python
texts = fast(audios)  # float32 arrays at 16 kHz, any lengths
texts = fast(audios, mode="intended")  # a transcription mode
texts = fast(audios, speaker=voiceprint)  # focus mode: one voiceprint for the call
texts = fast(audios, speaker=[vp_a, None, vp_b])  # per-clip speakers, mixing None
texts = fast(audios, vocabulary=vocabulary)  # a custom vocabulary
```

- **Give it many clips per call.** The engine sorts a call's clips by length, so one
  call of many clips wastes less work on padding than several small ones.
- **Per-clip speakers.** `speaker=` accepts a single voiceprint `[dim]`, a batch
  `[B, dim]`, or a length-`B` sequence mixing voiceprints and `None` (unconditioned);
  per-clip voiceprints are reordered with each length-sorted sub-batch. When
  conditioning layer 0 only (as in Haas-ja-v1.5), FiLM stays on the fused fast encoder
  path (AOTI / MXFP8 / FP8 / BF16). When using `model.use_speaker(...)` directly around
  `fast.pipelined(...)`, pass a single broadcast voiceprint `[dim]`.
- **A custom vocabulary** is boosted and checked as in `haas_asr.transcribe`. Both
  decodes share one fast encoder pass, and the unboosted pass (as well as all later
  plain `fast(...)` / `fast.pipelined(...)` calls) continues to run on
  `FastTDTDecoder`; only the boosted pass delegates to NeMo's GPU phrase-boosting
  decoder (which still uses the fused Triton KDA predictor). Call
  `haas_asr.boosting.enable(model)` at load so the first vocabulary request does not
  wait for the decoding-strategy swap.

### 4. Long-form audio

```python
text = haas_asr.transcribe_longform(model, long_audio, mode="intended", speaker=voiceprint)
# or equivalently:
text = fast.transcribe_longform(long_audio, mode="intended", speaker=voiceprint)
```

Once `fast = haas_asr.fast.accelerate(model)` has been called (and while `fast` is kept
alive), `haas_asr.transcribe_longform(model, ...)` automatically uses `FastTranscriber`
(pinned staging, length-sorted sub-batches, `FastTDTDecoder`, and pipelined encode/decode
across multi-batch recordings). You can also pass `fast` directly to
`haas_asr.transcribe_longform(fast, ...)`.

### 5. Many calls in a row

```python
from haas_asr.modes import use_mode
from haas_asr.speaker import use_speaker

with use_mode(model, "intended"), use_speaker(model, voiceprint):
    for texts in fast.pipelined(batches):  # batches: an iterable of clip lists
        ...
```

`pipelined` decodes each call while the next one is encoded. It takes plain calls (no
vocabulary): set a mode or a voiceprint around the whole loop, as above, not while it
is iterating. While it iterates, nothing else may transcribe with the model
(`fast(...)`, `model.transcribe`, `haas_asr.transcribe`).

### 6. Streaming

`haas_asr.LiveSession`, `haas_asr.StreamSession` and `haas_asr.transcribe_streaming`
need no change (a draft-and-commit `LiveSession` reads with `FastTranscriber`): on an
accelerated model each streaming step runs the fast preprocessor, subsampling and
encoder (at the precision `accelerate` chose, with the stream's chunk window and focus
mode applied inside it) and the fast prediction network inside NeMo's stateful decoder.
The streaming options, latency and results are those of the plain model, up to the
rounding differences described at the top. With a custom vocabulary, each step decodes
without and with the words from one encoder pass.

### If you change weights after `accelerate`

`accelerate` caches packed, folded, and quantized copies of the model's weights for its
custom kernels. Normal PyTorch weight updates (`model.load_state_dict(...)`, `.to(...)`,
or in-place ops under `torch.no_grad()`) are detected automatically on the next call,
rebuilding the derived weight caches (and falling back from any baked AOTInductor `.pt2`
package to `torch.compile`). Only low-level writes that bypass PyTorch's tensor version
counter (such as mutating `param.data` directly or in-place writes on inference tensors)
require a manual `haas_asr.fast.refresh(model)`.

## Default settings

`haas_asr.fast.accelerate(model)` defaults to the highest-throughput configuration for the
current GPU (with clean automatic fallbacks on older GPUs or hosts without C++/CUDA headers):

```python
# Default (best RTFx): MXFP8 + compile on Blackwell (SM100+), FP8 + AOTInductor on Hopper (SM90)
fast = haas_asr.fast.accelerate(model)

# Pure BF16 (no FP8/MXFP8 quantization)
fast = haas_asr.fast.accelerate(model, precision="bf16")

# Skip AOTInductor C++ packaging (faster first start, nothing written to the .pt2 disk cache)
fast = haas_asr.fast.accelerate(model, encoder_backend="compile")
```

Note on the AOTInductor disk cache: when AOTInductor runs (default on Hopper SM90, or
explicit `encoder_backend="aoti"`), each distinct checkpoint writes one compiled `.pt2`
package (it embeds the encoder weights) under `aoti_cache_dir`, so later runs of that
checkpoint load the package instead of compiling it. Set `HAAS_ASR_CACHE_DIR` or
`aoti_cache_dir` to choose the cache location. The cache is never pruned: a package
stays until you delete it, and every new checkpoint, `haas_asr` upgrade,
PyTorch/Triton/CUDA version or GPU model adds another. To clear it, delete the cache directory (by default
`~/.cache/haas_asr/aoti`); the next run rebuilds what it needs. If you load many
different checkpoints, pass `encoder_backend="compile"` so that nothing is cached.

Pass any option below by name to override it. `batch_hint`, `aoti_cache_dir`, `out_bucket`,
`stft_quantum` and `decode_priority` apply on CUDA only and are ignored on a CPU or MPS.
An explicit `"fp8"` or `"mxfp8"` is kept where the device supports it (`"fp8"` stays
rowwise FP8 on Blackwell; only `"auto"` picks MXFP8 there) and falls back with a message
where it does not; `"fp32"` and `"int8"` raise `ValueError` on a device that does not
take them. With `"auto"`, a GPU or host that simply has no FP8 (older than SM89, no
Triton) gets BF16 without a message; any other reason FP8 is not used is printed.

The fast prediction-network step and both fast TDT decoders need a KDA prediction
network with at least one layer whose layers all share one head geometry (as the Haas
models have); any other is refused with a message, and NeMo's own decoder runs.

| option | default | what it sets |
|---|---|---|
| `budget_s` | `None` | padded seconds of audio per encoder sub-batch (`1000` on CUDA, `40` on CPU, `200` on MPS); lower it if memory is tight |
| `batch_hint` | `512` | the largest call you expect, in clips, to size what is prepared up front |
| `compile_encoder` | `True` | fast conformer encoder stack (compiled on CUDA/Linux CPU, folded eager on macOS/MPS) |
| `precision` | `"auto"` | `"auto"` (CUDA: MXFP8 on SM100+, rowwise FP8 on SM90/SM89+, BF16 on older GPUs; CPU: hardware BF16 on AMX/AVX-512 BF16/Zen 4+ else FP32; MPS: BF16 if supported else FP32), `"bf16"`, `"fp8"`, `"mxfp8"`, `"fp32"` (CPU/MPS), or `"int8"` (opt-in CPU dynamic INT8) |
| `encoder_backend` | `"auto"` | `"auto"` (CUDA: `"aoti"` on Hopper SM90, `"compile"` elsewhere; CPU: `"compile"` on Linux with a C++ compiler (`$CXX`, `g++` or `c++`), `"eager"` on macOS; MPS: `"eager"`), `"compile"`, `"aoti"` (CUDA), or `"eager"` |
| `aoti_cache_dir` | `None` | cache directory for `.pt2` packages when AOTInductor runs (default: `$HAAS_ASR_CACHE_DIR/aoti`, `$XDG_CACHE_HOME/haas_asr/aoti`, or `~/.cache/haas_asr/aoti`) |
| `attention_backend` | `"efficient"` | the attention kernel on CUDA: `"efficient"`, `"cudnn"`, `"math"` or `"auto"` (PyTorch's choice) |
| `fused_subsampling` | `True` | fast subsampling (custom Triton kernels on CUDA; fast NHWC subsampling on CPU) |
| `fast_tdt_decoder` | `True` | fast KDA TDT greedy decoder (a CUDA-graph loop on CUDA; active-row float32 decoder on CPU/MPS; falls back to NeMo for boosting/beam/alignments) |
| `out_bucket` | `1024` | the subsampling output's rows are rounded up to a multiple of this |
| `stft_quantum` | `8192` | the STFT's rows are rounded up to a multiple of this; `0` turns this part off |
| `decode_priority` | `-1` | the CUDA stream priority of `pipelined`'s decoding (lower is higher) |

## What it changes

| stage | what changes | modules |
|---|---|---|
| Batching & transfer | sorts clips by length under `budget_s`, stages audio in pinned host memory on a background thread with an async host-to-device (H2D) stream, overlaps decoding batch *k* with encoding batch *k+1*, and removes unnecessary CPU–GPU syncs and slow Python detokenization loops | `engine`, `staging`, `_nemo_patches` |
| Audio frontend | replaces NeMo's log-mel spectrogram ops with fused Triton kernels and pre-warmed bucketed cuFFT plans | `preprocessor`, `stft` |
| Conformer encoder | replaces 8× strided subsampling, relative-position attention (no `(B, H, T, T)` bias tensor), and BatchNorm-folded depthwise conv with custom Triton kernels; runs all 24 layers as one compiled graph without unused offline masks | `subsampling`, `attention`, `conv`, `encoder` |
| Low precision & C++ | runs Conformer linear layers in calibration-free dynamic FP8 (rowwise on Hopper SM90; block-32 MXFP8 on Blackwell SM100+) with fused quantization, and packages the compiled encoder into a cached native C++ `.pt2` binary via AOTInductor on Hopper | `fp8`, `mxfp8`, `aoti` |
| TDT decoder | fuses the 2-layer KDA prediction step with a slim conv cache and replaces NeMo's label-looping step with a masked in-place CUDA-graph greedy loop (falling back to NeMo for custom vocabulary boosting, beam search, or alignments) | `kda`, `tdt` |

`accelerate` raises `ValueError` for a model that is not a transducer.
Importing `haas_asr.fast` needs neither a GPU nor Triton.
