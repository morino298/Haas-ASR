"""Streaming transcription: text while the audio is still arriving, at a fixed latency.

A unified model (``haas_asr.unified``) is one set of weights trained both offline (full
context) and streaming, where each encoder frame sees only a window around its chunk.
This module runs it with NVIDIA's buffered streaming algorithm for transducers (NeMo's
``speech_to_text_streaming_infer_rnnt.py``). Audio arrives in chunks; at each step

1. the buffer holds [left | chunk | right] of audio (the left part is shorter at the
   start; the last step has no right part);
2. the preprocessor and the encoder run on the whole buffer, the encoder with the
   streaming window aligned so the chunk is one chunk of it. Feature normalization is
   over the buffer, as a stream cannot know its future;
3. only the chunk's frames are decoded, by the greedy decoder continuing from the
   previous step's state: each token is final when it is emitted.

The window is in encoder frames (80 ms): ``chunk`` frames are decoded per step once
``right`` more frames have arrived, so the latency is (chunk + right) x 80 ms plus the
compute time; ``left`` frames of earlier audio are recomputed as context.

Inside a step, the streaming window is put on with forward hooks, registered only while
the encoder runs on a buffer (``streaming_mode``), so outside a stream the model is the
offline model. In attention, a frame in chunk k attends to frames from (start of chunk
k - left) to (end of chunk k + right); in each conformer convolution, it sees no input
past (end of chunk k + right). On a model accelerated with ``haas_asr.fast``, the
compiled layers apply the same window themselves.

Streaming and a voiceprint act through hooks on the model itself, so they apply to
every call on it while they are in use, from any thread: do not transcribe concurrently
on one model.

A custom vocabulary is boosted and guarded as in ``haas_asr.transcribe``: each step
decodes its chunk without and with the words from one encoder pass, and the text only
grows. Its end waits while the two decodes disagree or a listed word may be starting,
and settles once they agree again (``boosting.StreamGuard``).
"""

from __future__ import annotations

import contextlib
import functools
from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np
import torch
from nemo.collections.asr.parts.utils.rnnt_utils import BatchedHyps, batched_hyps_to_hypotheses
from nemo.collections.asr.parts.utils.streaming_utils import (
    ContextSize,
    StreamingBatchedAudioBuffer,
)

from haas_asr import boosting
from haas_asr.audio import SAMPLE_RATE, as_mono
from haas_asr.modes import decode_scope, use_mode
from haas_asr.speaker import (
    SpeakerInput,
    one_voiceprint,
    prepare_speakers,
    speaker_batches,
    use_speaker,
)
from haas_asr.vocabulary import Vocabulary


@dataclass(frozen=True)
class StreamingContext:
    """A streaming window in encoder frames. Chunks start at frame ``offset`` (mod
    ``chunk``); a buffered step sets it so the chunk it decodes, after its left context,
    is one chunk of the window."""

    left: int
    chunk: int
    right: int
    offset: int = 0

    def __post_init__(self):
        if self.chunk < 1 or self.left < 0 or self.right < 0 or self.offset < 0:
            raise ValueError(f"invalid streaming window {self}")


# ---------------------------------------------------------------------------- the window
def _chunk_start(n_frames: int, ctx: StreamingContext, device=None) -> torch.Tensor:
    """For each frame, the first frame of its chunk (< 0 before ``offset``)."""
    t = torch.arange(n_frames, device=device) - ctx.offset % ctx.chunk
    return torch.div(t, ctx.chunk, rounding_mode="floor") * ctx.chunk + ctx.offset % ctx.chunk


def visible_end(n_frames: int, ctx: StreamingContext, device=None) -> torch.Tensor:
    """For each frame, the last frame it may see: the end of its chunk + right."""
    return _chunk_start(n_frames, ctx, device) + ctx.chunk - 1 + ctx.right


def allowed_attention(n_frames: int, ctx: StreamingContext, device=None) -> torch.Tensor:
    """``[T, T]`` bool: frame i may attend to frame j."""
    start = (_chunk_start(n_frames, ctx, device) - ctx.left).clamp(min=0)
    end = visible_end(n_frames, ctx, device)
    j = torch.arange(n_frames, device=device).unsqueeze(0)
    return (j >= start.unsqueeze(1)) & (j <= end.unsqueeze(1))


def _refuse_cache(cache) -> None:
    if cache is not None:
        raise RuntimeError("streaming_mode: the encoder's cache-aware path is not supported")


def _attention_hook(ctx, module, args, kwargs):
    _refuse_cache(kwargs.get("cache"))
    mask = kwargs.get("mask")
    if mask is None:
        raise RuntimeError("streaming_mode: the self-attention got no mask to restrict")
    # NeMo's attention mask is True where attention is not allowed.
    blocked = ~allowed_attention(mask.shape[-1], ctx, mask.device)
    return args, {**kwargs, "mask": mask | blocked.unsqueeze(0)}


def _dcc_correction(x, conv_weight, end, shape, left: int, right: int) -> torch.Tensor:
    """The taps past each frame's visible end (``end``), summed in float32."""
    n = x.shape[-1]
    t = torch.arange(n, device=x.device)
    weight = conv_weight[:, 0, :].float()  # [C, K]; output t reads input t + (k - left)
    correction = torch.zeros(shape, dtype=torch.float32, device=x.device)
    for o in range(1, right + 1):
        past = ((t + o > end) & (t + o < n)).float()  # taps reading a frame past the limit
        # shifted[t] = x[t + o] (0 past the end; an input may be shorter than o)
        shifted = torch.nn.functional.pad(x[..., o:], (0, min(o, n))).float()
        correction = correction + weight[None, :, left + o, None] * shifted * past
    return correction


def _conv_hook(ctx, conv, args, kwargs, output):
    _refuse_cache(kwargs.get("cache"))
    x = args[0] if args else kwargs["x"]
    end = visible_end(x.shape[-1], ctx, x.device)
    correction = _dcc_correction(
        x, conv.weight, end, output.shape, conv._left_padding, conv._right_padding
    )
    return (output.float() - correction).to(output.dtype)


def _check_encoder(encoder) -> None:
    if getattr(encoder, "self_attention_model", None) == "rel_pos_local_attn":
        raise ValueError("streaming_mode: rel_pos_local_attn attention is not supported")
    if getattr(encoder, "reduction_position", None) is not None:
        raise ValueError("streaming_mode: an encoder with frame-rate reduction is not supported")
    for layer in encoder.layers:
        conv = getattr(layer, "conv", None)
        if not (hasattr(layer, "self_attn") and hasattr(conv, "depthwise_conv")):
            raise ValueError(f"streaming_mode: {type(layer).__name__} is not a Conformer layer")


@contextlib.contextmanager
def streaming_mode(encoder, ctx: StreamingContext | None):
    """Run a NeMo ``ConformerEncoder`` with the streaming window `ctx` inside the block
    (None: offline, nothing changes)."""
    if ctx is None:
        yield
        return
    _check_encoder(encoder)
    if window_of(encoder) is not None:
        raise RuntimeError("streaming_mode blocks do not nest")
    handles = []
    encoder._haas_window = ctx
    try:
        for layer in encoder.layers:
            handles.append(
                layer.self_attn.register_forward_pre_hook(
                    functools.partial(_attention_hook, ctx), with_kwargs=True
                )
            )
            conv = layer.conv.depthwise_conv
            if conv._right_padding > 0:
                handles.append(
                    conv.register_forward_hook(functools.partial(_conv_hook, ctx), with_kwargs=True)
                )
        yield
    finally:
        for h in handles:
            h.remove()
        encoder._haas_window = None


def window_of(encoder) -> StreamingContext | None:
    """The streaming window `encoder` runs with now (inside ``streaming_mode``), or None."""
    return getattr(encoder, "_haas_window", None)


def is_window_hook(hook) -> bool:
    """Whether `hook` is one of ``streaming_mode``'s window hooks."""
    return isinstance(hook, functools.partial) and hook.func in (_attention_hook, _conv_hook)


# ---------------------------------------------------------------------------- buffered steps
def samples_per_frame(model) -> int:
    """Audio samples per encoder frame (hop x subsampling)."""
    return int(model.preprocessor.featurizer.hop_length) * int(model.encoder.subsampling_factor)


def _eval(model) -> None:
    """Put the model back in eval mode, which NeMo's ``transcribe`` leaves partly off."""
    if model.training or any(
        getattr(model, k).training for k in ("preprocessor", "encoder", "decoder", "joint")
    ):
        model.eval()


def _decoding_computer(model):
    computer = model._decoding_computer()
    if computer is None:
        raise ValueError("streaming needs the greedy_batch decoding strategy (the default)")
    return computer


def _encode_buffer(model, samples, valid, left_frames: int, ctx: StreamingContext):
    """One step's buffer ``[B, S]`` (``valid`` samples per row): the encoder output
    ``[B, T, D]`` after its ``left_frames`` of left context, and the encoder lengths of
    the whole buffer."""
    aligned = StreamingContext(ctx.left, ctx.chunk, ctx.right, offset=left_frames)
    with streaming_mode(model.encoder, aligned):
        encoded, encoded_len = model(input_signal=samples, input_signal_length=valid)
    return encoded.transpose(1, 2)[:, left_frames:], encoded_len


def _encoder_chunks(
    model, audio: torch.Tensor, lengths: torch.Tensor, ctx: StreamingContext
) -> Iterator[tuple[torch.Tensor, torch.Tensor, int, torch.Tensor, torch.Tensor]]:
    """Per step, the chunk's encoder output ``[B, T, D]``, the frames of it to decode per
    row (0 once a row has ended), the audio sample the buffer ends at, which rows are
    still running and which of them end at this step."""
    per_frame = samples_per_frame(model)
    context = ContextSize(
        left=ctx.left * per_frame, chunk=ctx.chunk * per_frame, right=ctx.right * per_frame
    )
    # a chunk of silence at the end, so no clip's transcript depends on the others in its batch
    audio = torch.nn.functional.pad(audio, (0, context.chunk))
    batch, total = audio.shape
    buffer = StreamingBatchedAudioBuffer(
        batch_size=batch, context_samples=context, dtype=audio.dtype, device=audio.device
    )
    rest = lengths.clone()
    left_sample, right_sample = 0, min(context.chunk + context.right, total)
    while left_sample < total and bool((rest > 0).any()):
        chunk_length = min(right_sample, total) - left_sample
        last_batch = chunk_length >= rest
        last = right_sample >= total
        chunk_lengths = torch.where(last_batch, rest, torch.full_like(rest, chunk_length))
        buffer.add_audio_batch_(
            audio[:, left_sample:right_sample],
            audio_lengths=chunk_lengths,
            is_last_chunk=last,
            is_last_chunk_batch=last_batch,
        )
        size = buffer.samples.shape[1]
        start = min(right_sample, total) - size  # the audio sample at the buffer's start
        ended = rest <= 0  # rows that ended at an earlier step: nothing to decode
        # each row's own audio in the buffer (NeMo's count overstates it on a row's last step)
        valid = (lengths - start).clamp(0, size)
        valid = torch.where(ended, size, valid)  # computed, never decoded
        left_frames = buffer.context_size.left // per_frame
        encoded, encoded_len = _encode_buffer(model, buffer.samples, valid, left_frames, ctx)
        to_decode = torch.where(last_batch, encoded_len - left_frames, ctx.chunk)
        to_decode = torch.where(ended, 0, to_decode).clamp(min=0)
        yield encoded, to_decode, min(right_sample, total), ~ended, last_batch & ~ended
        rest = rest - chunk_lengths
        left_sample = right_sample
        right_sample = min(right_sample + context.chunk, total)


# The chunk sizes streaming offers, in encoder frames: larger chunks only add latency.
CHUNKS = (1, 2)


def window(model, chunk: int | None = None, right: int | None = None) -> StreamingContext:
    """The streaming window for `model`: its default chunk and right context unless
    given, and its left context. A chunk other than 1 or 2, or a right context outside
    the range of sizes the model was trained on (sizes between them are fine), is
    refused."""
    defaults = getattr(model, "streaming_window", None)
    if defaults is None:
        raise ValueError(
            "this model was not trained for streaming (no `unified` config; Haas-ja-v1.5 "
            "was): transcribe whole clips with haas_asr.transcribe"
        )
    ctx = StreamingContext(
        defaults.left,
        defaults.chunk if chunk is None else int(chunk),
        defaults.right if right is None else int(right),
    )
    if ctx.chunk not in CHUNKS:
        raise ValueError(f"chunk must be 1 or 2, got {ctx.chunk}")
    unified = model.cfg.get("unified") or {}
    for name, value, trained in (
        ("chunk", ctx.chunk, unified.get("chunks")),
        ("right", ctx.right, unified.get("rights")),
    ):
        if trained and not min(trained) <= value <= max(trained):
            raise ValueError(
                f"{name} {value} is outside the sizes the model was trained on "
                f"({min(trained)} to {max(trained)})"
            )
    return ctx


def _texts(model, hyps, batch_size: int) -> list[str]:
    if hyps is None:
        return [""] * batch_size
    hypotheses = batched_hyps_to_hypotheses(hyps, None, batch_size=batch_size)
    return [(h.text or "").strip() for h in model.decoding.decode_hypothesis(hypotheses)]


class _Words:
    """A custom vocabulary for `rows` streams decoded together: its compiled tree, a
    ``boosting.StreamGuard`` per row, and whether each row has had speech yet (text
    settled before it is the decode without the words)."""

    def __init__(self, model, vocabulary: Vocabulary, guard: bool, rows: int):
        self.tree = boosting.compiled(vocabulary, model.tokenizer)
        self.alpha = vocabulary.alpha
        self.guards = [boosting.StreamGuard(vocabulary, guard) for _ in range(rows)]
        self.speech = [False] * rows
        self.heard = [0] * rows  # samples of each row checked for speech
        self.finished = [False] * rows

    def added(self, computer):
        """The tree on `computer` for the block; its id there."""
        return boosting.added(computer, self.tree, self.alpha)

    def settle(self, model, hyps, audios, stops: dict[int, int], last: dict[int, bool]) -> None:
        """After a step: each row in `stops` heard up to its stop and its two texts
        (``hyps`` holds every row without the words, then every row with them) settled,
        finished for the rows `last` marks."""
        rows = len(self.guards)
        texts = _texts(model, hyps, 2 * rows)
        for row, stop in stops.items():
            if not self.speech[row] and stop > self.heard[row]:
                piece = np.asarray(audios[row][self.heard[row] : stop], dtype=np.float32)
                self.speech[row] = boosting.has_speech(piece)
            self.heard[row] = max(self.heard[row], stop)
            guard, plain, boosted = self.guards[row], texts[row], texts[rows + row]
            if last[row]:
                guard.finish(plain, boosted, self.speech[row])
                self.finished[row] = True
            else:
                guard.update(plain, boosted, self.speech[row])


def _decode_step(computer, encoded, to_decode, state, model_id: int | None):
    """One step's decoding: the hypotheses of this step's rows (NeMo's CUDA-graph decoder
    may return more, up to the largest batch it was captured for) and the decoder's
    state. With `model_id` (a vocabulary on the decoder), every row twice from
    its one encoder output: without the words, then with them."""
    if model_id is None:
        hyps, _, state = computer(x=encoded, out_len=to_decode, prev_batched_state=state)
        return _first_rows(hyps, encoded.shape[0]), state
    rows = encoded.shape[0]
    ids = torch.full((2 * rows,), -1, dtype=torch.long, device=encoded.device)
    ids[rows:] = model_id
    hyps, _, state = computer(
        x=torch.cat([encoded, encoded]),
        out_len=torch.cat([to_decode, to_decode]),
        prev_batched_state=state,
        multi_biasing_ids=ids,
    )
    return _first_rows(hyps, 2 * rows), state


def _first_rows(hyps: BatchedHyps, rows: int) -> BatchedHyps:
    """`hyps` for its first `rows` rows only: the fields ``BatchedHyps.clone`` copies."""
    if hyps.batch_size == rows:
        return hyps
    cut = BatchedHyps(
        batch_size=rows,
        init_length=hyps.transcript.shape[1],
        device=hyps.transcript.device,
        float_dtype=hyps.scores.dtype,
        is_with_durations=hyps.is_with_durations,
    )
    fields = ["current_lengths", "transcript", "timestamps", "scores"]
    fields += ["last_timestamp", "last_timestamp_lasts"]
    if hyps.is_with_durations:
        fields.append("token_durations")
    for name in fields:
        getattr(cut, name).copy_(getattr(hyps, name)[:rows])
    return cut


def _stream_batch(
    model, audios: list[torch.Tensor], ctx: StreamingContext, words: _Words | None = None
) -> list[str]:
    if not audios:
        return []
    device = next(model.parameters()).device
    lens = [len(a) for a in audios]
    audio_cpu = torch.zeros(len(audios), max(lens, default=0), dtype=torch.float32)
    for i, a in enumerate(audios):
        if lens[i]:
            audio_cpu[i, : lens[i]] = torch.as_tensor(a, dtype=torch.float32)
    audio = audio_cpu.to(device=device)
    lengths = torch.tensor(lens, device=device)
    computer = _decoding_computer(model)
    hyps, state = None, None
    with (
        words.added(computer) if words else contextlib.nullcontext() as model_id,
        torch.inference_mode(),
        decode_scope(model, device),
    ):
        for encoded, to_decode, end, running, last in _encoder_chunks(model, audio, lengths, ctx):
            chunk_hyps, state = _decode_step(computer, encoded, to_decode, state, model_id)
            if hyps is None:
                hyps = chunk_hyps
            else:
                hyps.merge_(chunk_hyps)
            if words:
                rows = running.nonzero().flatten().tolist()
                ends = last.tolist()
                stops = {r: min(end, len(audios[r])) for r in rows}
                words.settle(model, hyps, audios, stops, {r: ends[r] for r in rows})
    if words:
        return [guard.text for guard in words.guards]
    return _texts(model, hyps, len(audios))


def transcribe_streaming(
    model,
    audios: list[np.ndarray],
    *,
    chunk: int | None = None,
    right: int | None = None,
    batch_size: int = 16,
    mode: str | None = None,
    speaker: SpeakerInput = None,
    vocabulary: Vocabulary | None = None,
    guard: bool = True,
) -> list[str]:
    """The texts a live stream of each of `audios` would end with: mono float32 audio
    at 16 kHz, streamed with ``chunk`` and ``right`` encoder frames (80 ms each; the
    model's defaults unless given). A clip's text does not depend on the other clips in
    its batch. `mode`, `speaker` (a voiceprint ``[dim]``, ``[B, dim]``, or a sequence of
    voiceprints / ``None`` from ``haas_asr.embed_speaker``), `vocabulary` and `guard` are
    as in ``haas_asr.transcribe`` (a vocabulary as the module docstring says)."""
    ctx = window(model, chunk, right)
    audios = [as_mono(a) for a in audios]
    speakers = prepare_speakers(model, speaker, len(audios))
    _eval(model)
    texts: list[str] = []
    with use_mode(model, mode):
        if vocabulary:
            boosting.enable(model)
        for rows, voiceprints in speaker_batches(speakers, len(audios), batch_size):
            batch = audios[rows]
            words = _Words(model, vocabulary, guard, len(batch)) if vocabulary else None
            with use_speaker(model, voiceprints):
                texts.extend(_stream_batch(model, batch, ctx, words))
    return texts


class StreamSession:
    """One live stream (a microphone, say): push audio as it arrives; each chunk is
    decoded once its right context has arrived, and ``text`` is the transcript so far.

    The steps are those of ``transcribe_streaming`` for the whole recording, so a
    recording streamed live ends with the same text. The step whose buffer reaches the
    end of the audio decodes the rest, so it runs only at ``step(final=True)``. The
    audio is kept (on the CPU) for the session: use a session per utterance or phrase,
    not for an unbounded stream. `mode` (the model's current mode if None), `speaker`
    and `vocabulary` (with `guard`, as in ``haas_asr.transcribe``) are fixed for the
    session; with a vocabulary, ``text`` waits while its end may be the start of a
    listed word (see the module docstring). A session runs on the model itself: do not
    transcribe with the model from another thread while a step runs.
    """

    def __init__(
        self,
        model,
        *,
        chunk: int | None = None,
        right: int | None = None,
        mode: str | None = None,
        speaker=None,
        vocabulary: Vocabulary | None = None,
        guard: bool = True,
    ) -> None:
        self.model, self.ctx = model, window(model, chunk, right)
        one_voiceprint(speaker)
        self.mode = getattr(model, "mode", None) if mode is None else mode
        self.speaker = speaker
        with use_mode(model, self.mode), use_speaker(model, speaker):
            pass  # refuses an unknown mode or a voiceprint the model cannot take now
        if vocabulary:
            boosting.enable(model)  # first: it may swap the decoder
        # kept for every step: a decoder swapped in later could not continue its state
        self._computer = _decoding_computer(model)
        self._words = _Words(model, vocabulary, guard, 1) if vocabulary else None
        per_frame = samples_per_frame(model)
        self.per_frame = per_frame
        self.left = self.ctx.left * per_frame
        self.chunk = self.ctx.chunk * per_frame
        self.right = self.ctx.right * per_frame
        self.device = next(model.parameters()).device
        self.audio = torch.zeros(0)  # CPU: only a step's buffer goes to the device
        self.decoded = 0  # samples whose frames are decoded
        self.done = False
        self._hyps = self._state = None

    @property
    def latency_seconds(self) -> float:
        """Audio a chunk waits for before it is decoded (compute time not included)."""
        return (self.chunk + self.right) / SAMPLE_RATE

    def push(self, samples) -> None:
        """Append 16 kHz mono float samples (a numpy array or a tensor)."""
        if self.done:
            raise RuntimeError("the stream has ended")
        self.audio = torch.cat([self.audio, as_mono(samples)])

    def ready(self) -> bool:
        """Whether the next chunk and its right context have arrived (and more audio)."""
        return not self.done and self.audio.numel() > self.decoded + self.chunk + self.right

    def step(self, final: bool = False) -> bool:
        """Decode the next chunk (with ``final``, at the end of the audio: the rest).
        Whether a step ran."""
        total = self.audio.numel()
        end = self.decoded + self.chunk + self.right
        last = end >= total
        if self.done or total <= self.decoded or (last and not final):
            return False
        start = max(0, self.decoded - self.left)
        stop = min(end, total)
        samples = self.audio[start:stop].unsqueeze(0).to(self.device)
        valid = torch.tensor([stop - start], device=self.device)
        left_frames = (self.decoded - start) // self.per_frame
        model, words = self.model, self._words
        _eval(model)
        with (
            words.added(self._computer) if words else contextlib.nullcontext() as model_id,
            torch.inference_mode(),
            use_mode(model, self.mode),
            use_speaker(model, self.speaker),
            decode_scope(model, self.device),
        ):
            encoded, encoded_len = _encode_buffer(model, samples, valid, left_frames, self.ctx)
            to_decode = (
                encoded_len - left_frames if last else torch.full_like(encoded_len, self.ctx.chunk)
            )
            hyps, self._state = _decode_step(
                self._computer, encoded, to_decode.clamp(min=0), self._state, model_id
            )
            if self._hyps is None:
                self._hyps = hyps
            else:
                self._hyps.merge_(hyps)
            if words:
                words.settle(model, self._hyps, [self.audio], {0: stop}, {0: last})
        self.decoded = total if last else self.decoded + self.chunk
        self.done = last
        return True

    def flush(self) -> str:
        """Decode everything pushed so far, ending the stream; the final text."""
        while self.step(final=True):
            pass
        self.done = True
        if self._words and not self._words.finished[0]:  # nothing was pushed
            with torch.inference_mode():
                self._words.settle(self.model, self._hyps, [self.audio], {0: 0}, {0: True})
        return self.text

    @property
    def text(self) -> str:
        """The transcript so far (with a vocabulary, the part settled so far)."""
        if self._words:
            return self._words.guards[0].text
        with torch.inference_mode():
            return _texts(self.model, self._hyps, 1)[0]
