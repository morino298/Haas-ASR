# Demos

Two local browser demos served by one web server, supporting every feature of `haas-asr`:

- **Long-form** (`/longform`): upload an audio/video file (drag and drop or file picker) or
  record directly from the microphone. The recording is split at quiet points into ~30 s
  chunks and transcribed in batches, showing processing time, real-time speed factor, a
  seekable waveform, clickable timestamps, audio replay, and TXT / SRT download.
- **Real-time** (`/realtime`): speak into the microphone or play a local file aloud to see
  live captions with end-to-end delay and model processing time. Supports both **streaming**
  (with selectable latency windows — 0.80 s default — where every word is final as it
  appears) and **draft and commit** (works with any model, including `Haas-ja-v1.0`, and
  commits each phrase as an offline transcription), plus audio replay after stopping and
  TXT / SRT download.

Both pages support:

- **Writing styles (`書き方`)**: switch between `verbatim` (逐語) and `intended` (整文) on
  models that provide modes (`Haas-ja-v1.5`).
- **Custom vocabulary (`カスタム語彙`)**: register terms with optional readings; words are
  boosted, guarded, highlighted in the transcript, and exported in their written form (works
  in long-form and in both real-time methods).
- **Focus mode (`フォーカス`)**: enroll a target speaker from the microphone or a 1–20 s audio
  file so transcription follows that speaker in noisy or overlapping speech. Neither the
  enrollment audio nor its voiceprint is stored on the server.
- **Speaker labels (`話者ラベル`)**: optional speaker diarization powered by NVIDIA's
  [Nemotron-3-Diarization](https://huggingface.co/nvidia/Nemotron-3-Diarization)
  (OpenMDW-1.1), adding speaker lanes under the waveform and per-speaker lines on both pages
  (not combined with Focus mode). Speakers are numbered by first appearance within a
  recording and overlapping speech is not separated (use Focus mode to follow one speaker in
  overlapping speech).

> These demos are simplified single-user local servers for trying out the model, without
> multi-tenant queueing or public-traffic rate limits.

## Run

From a clone of this repository (runs on CUDA GPU, Apple Silicon MPS, or CPU automatically
via `haas_asr.fast`):

```bash
uv sync --group demo
uv run python -m demos.app
```

Then open <http://localhost:7860>. The default model (`third-intelligence/Haas-ja-v1.5`) is
downloaded from Hugging Face on first run; pass `--model path/to/model.nemo` for a local
checkpoint or `--model third-intelligence/Haas-ja-v1.0` to compare with v1.0.

The server listens on `127.0.0.1` only. If the server is running on a remote machine, forward
the port over SSH:

```bash
ssh -L 7860:127.0.0.1:7860 <remote-host>
```

`--host 0.0.0.0` exposes the server on the network without authentication — use it only on a
trusted network. Browsers allow microphone access only on `localhost` or HTTPS.

### Speaker labels (optional)

`nvidia/Nemotron-3-Diarization` requires a newer NeMo than `haas-asr` pins, so it runs in its
own environment (`demos/diarizer/pyproject.toml`) as a small local HTTP server:

```bash
# Terminal 1: start the diarization server
uv run --project demos/diarizer python -m demos.diarizer.server --port 7861

# Terminal 2: start the demo pointed at it
uv run python -m demos.app --diarizer-url http://127.0.0.1:7861
```

Without `--diarizer-url` (or if the diarizer server is unreachable at startup), both pages
run normally with the `話者ラベル` toggle hidden.

## Options

| flag | default | description |
|---|---|---|
| `--model` | `third-intelligence/Haas-ja-v1.5` | Hugging Face id or local `.nemo` path |
| `--device` | `auto` | PyTorch device: `auto` (`cuda` → `mps` → `cpu`), `cuda`, `mps`, or `cpu` |
| `--engine` | `fast` | `fast` (`haas_asr.fast`, default on GPU/MPS/CPU) or `nemo` (`haas_asr.transcribe`) |
| `--host`, `--port` | `127.0.0.1`, `7860` | Listen address and port |
| `--max-upload-mb` | `500` | Maximum uploaded file size on `/longform` |
| `--longform-batch` | `128` | Long-form chunks per model call |
| `--diarizer-url` | *(none)* | URL of `demos.diarizer.server` to enable speaker labels |
| `--diarizer-wait-seconds` | `30` | Seconds to wait for `/ready` on startup when `--diarizer-url` is set |
| `--no-warmup` | `false` | Skip startup model warm-up |

### Audio formats

When `ffmpeg` is installed on `PATH` (or pointed to by the `FFMPEG` environment variable),
`/longform` decodes WAV, FLAC, MP3, OGG/Opus, M4A/AAC, MP4/MOV video, WebM, WMA, and other
ffmpeg formats straight to 16 kHz mono. Without `ffmpeg`, it falls back to `libsndfile`
(WAV, FLAC, MP3, OGG). On `/realtime`, files are decoded by the browser.

## How the real-time demo works

Each recording runs one `haas_asr.LiveSession`, which splits the incoming 16 kHz audio into
phrases at pauses:

- **Streaming** (default for `Haas-ja-v1.5`): each phrase runs a `haas_asr.StreamSession`
  chunk by chunk as audio arrives. Offered windows are `560 ms` (`chunk=1, right=6`),
  `640 ms` (`1, 7`), `720 ms` (`2, 7`), `800 ms` (`2, 8`, default), `960 ms` (`2, 10`), and
  `1120 ms` (`2, 12`). Text is shown as final once emitted and never rewrites earlier words;
  phrases end at a 1.0 s pause or at 30 s.
- **Draft and commit** (`下書きと確定`; automatic for `Haas-ja-v1.0`): re-reads the
  open phrase about every 250 ms of audio (shown as pending text) and settles it after a
  1.0 s pause or at 14 s (cut at the quietest point). Settled text is an offline transcription of the
  whole phrase, so it is more accurate than streaming, at the cost of pending text that can
  change and re-reads that cost more as a phrase grows.

## Files

| path | what it does |
|---|---|
| `app.py` | FastAPI server, `/api/info`, `/api/voiceprint`, and CLI |
| `inference.py` | model loading, `haas_asr.fast` setup, warm-up, and single-thread worker |
| `audio.py` | PCM16 framing and ffmpeg / libsndfile audio decoding |
| `longform.py` | `/ws/longform` WebSocket: upload, chunking, batched transcription, speaker labels |
| `realtime.py` | `/ws/realtime` WebSocket: streaming and draft-and-commit sessions, live speaker labels |
| `vocabulary.py` | custom vocabulary validation and transcript mark annotation |
| `focus.py` | Focus-mode enrollment and voiceprint validation |
| `speakers.py` | diarization client, speaker timeline, and per-speaker masked re-reading |
| `diarizer/` | optional standalone Nemotron-3-Diarization server and its `pyproject.toml` |
| `static/` | pages, scripts, shared stylesheet, and audio-capture worklet |
