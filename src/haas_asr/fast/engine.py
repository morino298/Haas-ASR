"""``FastTranscriber``: the same model work as ``ASRModel.transcribe``, scheduled for throughput.

The model work is the model's ``forward`` (preprocessor and encoder) and greedy
decoding (through ``FastTDTDecoder`` when installed and applicable, otherwise through
the model's own decoding object, looked up on every call so transcription modes and
strategy changes apply as in ``transcribe``). What changes is how the work is
scheduled:

* audio is staged in a ring of pinned host buffers (``staging``) and copied
  asynchronously, without a DataLoader, so the host waits on the GPU only when it is a
  whole ring of sub-batches ahead;
* the encoder runs on length-sorted sub-batches whose padded size stays under
  ``budget_s`` seconds; the outputs go back into the call's order for one decode over
  the whole call;
* ``pipelined(calls)``: the decode of call k runs in a worker thread on a second CUDA
  stream while the main thread enqueues the encoder of call k+1;
* two NeMo host syncs are removed (``_nemo_patches``).

A call takes what ``haas_asr.transcribe`` takes: a custom vocabulary (both decodes,
without and with the words, share the call's one encoder pass), a mode and speaker
conditioning (a single voiceprint, a batch of voiceprints, or a sequence mixing
voiceprints and ``None``, reordered to match each length-sorted sub-batch).

Padding is masked everywhere in the model, so sub-batching does not change the math,
but bfloat16 GEMMs on other shapes can round differently, so a few transcripts can
differ.
"""

from __future__ import annotations

import queue
import threading
import weakref

import numpy as np
import torch

from haas_asr import boosting
from haas_asr.fast._nemo_patches import (
    fast_batched_hyps_to_hypotheses,
    fast_decode_hypothesis,
    no_sync_normalize_batch,
)
from haas_asr.fast._util import prediction_rnn
from haas_asr.fast.staging import PinnedBufferRing, fill, to_device
from haas_asr.modes import use_mode
from haas_asr.speaker import (
    SpeakerBatch,
    SpeakerInput,
    one_voiceprint,
    prepare_speakers,
    use_speaker,
)
from haas_asr.vocabulary import Vocabulary

try:
    import triton
    import triton.language as tl
except ImportError:  # no CUDA build of PyTorch / Triton (e.g. macOS)
    triton = tl = None

if triton is not None:

    @triton.jit(do_not_specialize=("s_b", "s_d", "s_t", "t_k", "t_max"))
    def _scatter_enc_kernel(
        src_ptr,
        idx_ptr,
        dst_ptr,
        s_b,
        s_d,
        s_t,
        t_k,
        t_max,
        D: tl.constexpr,
        BD: tl.constexpr,
        BT: tl.constexpr,
    ):
        b = tl.program_id(0)
        db = tl.program_id(1)
        tb = tl.program_id(2)
        dst_b = tl.load(idx_ptr + b).to(tl.int64)
        d = db * BD + tl.arange(0, BD)
        t = tb * BT + tl.arange(0, BT)
        dm = d < D
        tm = t < t_max
        in_src = dm[:, None] & (t < t_k)[None, :]
        src_off = (
            b.to(tl.int64) * s_b + d.to(tl.int64)[:, None] * s_d + t.to(tl.int64)[None, :] * s_t
        )
        v = tl.load(src_ptr + src_off, mask=in_src, other=0.0)
        dst_off = dst_b * (D * t_max) + d.to(tl.int64)[:, None] * t_max + t[None, :]
        tl.store(dst_ptr + dst_off, v, mask=dm[:, None] & tm[None, :])


POLL_S = 0.1  # how often a waiting thread checks that the other side is still there
# haas_asr.transcribe's NeMo dataset pads a shorter clip to this, silence on both sides
PAD_MIN_SECONDS = 1.0
DECODE_THREAD = "haas-asr-fast-decode"  # the name of the pipeline's worker thread


def require_transducer(model) -> None:
    """Fail early, before anything is installed, on a model the engine cannot run."""
    if not hasattr(getattr(model, "decoding", None), "rnnt_decoder_predictions_tensor"):
        raise ValueError(
            f"haas_asr.fast runs transducers (RNNT/TDT decoding); {type(model).__name__} has none"
        )


def default_budget_s(device: torch.device) -> float:
    """Default padded-seconds budget per sub-batch: 1000 s on CUDA (saturates SMs),
    40 s on CPU (fits L2/L3 cache), 200 s on Apple Silicon MPS."""
    if device.type == "cuda":
        return 1000.0
    if device.type == "mps":
        return 200.0
    return 40.0


def hypothesis_texts(hypotheses) -> list[str]:
    """The stripped text of each NeMo hypothesis (or string) a decode returns."""
    return [((h.text if hasattr(h, "text") else str(h)) or "").strip() for h in hypotheses]


def sample_rate(model) -> int:
    """The model's input sample rate (the preprocessor's, as NeMo configures it)."""
    pre = model.preprocessor
    sr = getattr(getattr(pre, "featurizer", None), "sample_rate", None)
    return int(sr or getattr(pre, "_sample_rate", None) or model.cfg.sample_rate)


def placed(n: int, minimum: int) -> tuple[int, int]:
    """Where a clip of ``n`` samples starts in its row, and the row's length: a clip
    shorter than ``minimum`` is padded to it with silence, half before it (rounded down)
    and the rest after, as NeMo's ``transcribe`` pads in-memory audio."""
    if n >= minimum:
        return 0, n
    return (minimum - n) // 2, minimum


def plan(lens: list[int], budget: int) -> list[list[int]]:
    """Sub-batches (indices into ``lens``), longest first, each padded to at most ``budget``
    samples (an item longer than the budget is a sub-batch of its own)."""
    order = sorted(range(len(lens)), key=lambda i: -lens[i])
    groups, cur = [], []
    for i in order:
        # cur[0] is the group's longest member, so the padded size is lens[cur[0]] * size
        if cur and lens[cur[0]] * (len(cur) + 1) > budget:
            groups.append(cur)
            cur = []
        cur.append(i)
    if cur:
        groups.append(cur)
    return groups


def split_speakers(speakers: SpeakerBatch) -> tuple[SpeakerBatch | None, SpeakerBatch | None]:
    """``(outer, per_clip)`` of a call's prepared speakers: a single voiceprint for every
    clip is set once around the call (``outer``); per-clip voiceprints go with the clips
    into each length-sorted sub-batch (``per_clip``). Both None without a voiceprint."""
    if speakers.emb is None:
        return None, None
    return (speakers, None) if speakers.broadcast else (None, speakers)


def run_pipelined(calls, encode, decode, depth: int = 2, setup=None):
    """Yield ``decode(*encode(call))`` for each call, in order: ``encode`` runs in this
    thread, ``decode`` in a worker thread (after ``setup()`` there), at most ``depth``
    encoded calls waiting between them (bounds memory).

    An error in either thread is raised here; a worker that stops without a result raises
    RuntimeError instead of hanging. Closing the generator early stops the worker after
    its current decode and drops what is queued."""
    todo: queue.Queue = queue.Queue(maxsize=depth)
    done_q: queue.Queue = queue.Queue()
    stop = threading.Event()

    def worker():
        try:
            if setup is not None:
                setup()
            while not stop.is_set():
                try:
                    item = todo.get(timeout=POLL_S)
                except queue.Empty:
                    continue
                if item is None:
                    return
                k, encoded = item
                result = decode(*encoded)
                done_q.put((k, result))
        except BaseException as e:  # noqa: BLE001 - handed to the main thread
            done_q.put((None, e))

    th = threading.Thread(target=worker, name=DECODE_THREAD, daemon=True)
    th.start()
    ready: dict = {}

    def take(block: bool) -> None:
        while True:
            try:
                k, r = done_q.get(timeout=POLL_S) if block else done_q.get_nowait()
                break
            except queue.Empty:
                if not block:
                    raise
                if not th.is_alive() and done_q.empty():
                    raise RuntimeError("the decode worker stopped without a result") from None
        if isinstance(r, BaseException):
            raise r
        ready[k] = r

    def put(item) -> None:
        while True:  # notice a worker that died instead of blocking forever
            try:
                todo.put(item, timeout=POLL_S)
                return
            except queue.Full:
                if not th.is_alive():
                    take(block=True)  # its error, or RuntimeError

    nxt = sent = 0
    try:
        for call in calls:
            encoded = encode(call)
            put((sent, encoded))
            sent += 1
            while True:  # hand out what is finished, without waiting
                try:
                    take(block=False)
                except queue.Empty:
                    break
            while nxt in ready:
                yield ready.pop(nxt)
                nxt += 1
        put(None)
        while nxt < sent:
            while nxt not in ready:
                take(block=True)
            yield ready.pop(nxt)
            nxt += 1
    finally:
        stop.set()
        while True:  # drop queued work (frees its GPU memory)
            try:
                todo.get_nowait()
            except queue.Empty:
                break
        th.join(timeout=60)


class FastTranscriber:
    """Transcribe lists of float32 arrays at the model's sample rate with a loaded NeMo
    transducer on an NVIDIA GPU (CUDA), a CPU, or an Apple Silicon GPU (MPS).

    Build it on the model as it will run (device, dtype, weights):
    ``haas_asr.fast.accelerate`` installs the kernel-level parts first and returns one.
    Building it applies ``_nemo_patches``, which hold for the whole process. A decoding
    strategy changed later (``change_decoding_strategy``, or the first call with a
    vocabulary) is used from the next call. A clip shorter than ``PAD_MIN_SECONDS`` is
    padded to it as ``transcribe`` pads it (``placed``).

    On CUDA the audio is staged in a ring of pinned host buffers
    (``staging.PinnedBufferRing``) of at least ``budget_s`` seconds of float32 samples
    each: 4 x 64 MB of page-locked memory at the default budget, kept for the
    transcriber's life (a slot grown for a clip longer than the budget keeps that size).
    On a CPU or MPS the audio is staged in plain host tensors."""

    def __init__(self, model, budget_s: float | None = None, decode_priority: int = -1):
        require_transducer(model)
        self.m = model
        dev = next(model.parameters()).device
        resolved_budget = default_budget_s(dev) if budget_s is None else float(budget_s)
        self.budget = int(resolved_budget * sample_rate(model))
        self.budget_s = resolved_budget
        # CUDA stream priority of the decode stream (lower = higher)
        self.decode_priority = decode_priority
        self.dstream = None
        self.cstream = None  # dedicated H2D copy stream, created on first CUDA encode
        self.installed: list[str] = []  # what accelerate() turned on
        self._adopted = None  # a weak reference to the decoding object last adopted
        self._fast_tdt = None  # optional FastTDTDecoder installed by accelerate()
        self._ring: PinnedBufferRing | None = None  # made at the first call on the GPU
        f = getattr(model.preprocessor, "featurizer", None)
        if f is not None:
            f.dither = 0.0
            f.pad_to = 0
        self.pad_min = int(PAD_MIN_SECONDS * sample_rate(model))
        no_sync_normalize_batch()
        fast_batched_hyps_to_hypotheses()
        self._decoding()

    def _decoding(self):
        """The model's decoding object, adopted when it is new: its duration lists made
        plain lists and its detokenization batched (``fast_decode_hypothesis``)."""
        dec = self.m.decoding
        if self._adopted is not None and self._adopted() is dec:
            return dec
        for k in ("big_blank_durations", "durations"):
            v = getattr(dec, k, None)
            if v is not None and not isinstance(v, list):
                setattr(dec, k, list(v))
        fast_decode_hypothesis(dec)
        self._adopted = weakref.ref(dec)
        return dec

    def _stage_into_slot(self, slot, audios: list[np.ndarray], rows, lens, g: list[int]):
        """Fill `slot` (or plain CPU tensors when `slot` is None) with sub-batch `g` and
        return `(slot, host, ln, idx)`. When `slot` is given, waits for its previous copies
        and ensures its capacity first."""
        T = max(lens[i] for i in g)
        n = len(g)
        ints = torch.tensor([lens[i] for i in g] + g, dtype=torch.long)
        if slot is not None:
            slot.acquire(n * T, 2 * n, minimum=self.budget)
            flat, ints = slot.floats[: n * T], slot.ints[: 2 * n].copy_(ints)
        else:
            flat = torch.empty(n * T, dtype=torch.float32)
        host = fill(flat, [audios[i] for i in g], [rows[i][0] for i in g], T)
        return slot, host, ints[:n], ints[n:]

    def _staged(self, audios: list[np.ndarray], pin: bool = True):
        """Per sub-batch, made lazily (each is enqueued before the next is filled):
        ``(slot, padded audio [rows, T], lengths, indices into audios)``. With `pin` the
        tensors are views of a slot of the pinned ring: copy them only through
        ``staging.to_device``, before the next sub-batch. Without, they are new CPU
        tensors and the slot is None."""
        rows = [placed(len(a), self.pad_min) for a in audios]
        lens = [length for _, length in rows]
        for g in plan(lens, self.budget):
            slot = None
            if pin:
                if self._ring is None:
                    self._ring = PinnedBufferRing()
                slot = self._ring.next_slot()  # _stage_into_slot acquires it
            yield self._stage_into_slot(slot, audios, rows, lens, g)

    @torch.inference_mode()
    def encode(self, audios: list[np.ndarray], *, speaker: SpeakerInput = None):
        """Enqueue the encoder for one call on the current stream of the model's device;
        returns (encoded, lengths, done event), in the call's order (all None for an empty
        call). A model on the CPU gets no pinned buffers and no event."""
        audios = list(audios)
        outer, per_clip = split_speakers(prepare_speakers(self.m, speaker, len(audios)))
        if len(audios) == 0:
            with use_speaker(self.m, outer):
                return None, None, None
        dev = next(self.m.parameters()).device
        sub_batches = (
            (slot, host, ln, idx, None)
            for slot, host, ln, idx in self._staged(audios, pin=dev.type == "cuda")
        )
        with use_speaker(self.m, outer):
            return self._encode_staged(len(audios), sub_batches, dev, speakers=per_clip)

    @torch.inference_mode()
    def decode(self, E, L, done=None, partial_hypotheses=None) -> list[str]:
        """The texts of one call's encoder output (``encode``), after its ``done`` event;
        ``partial_hypotheses``: NeMo's, one per clip (a vocabulary's biasing requests)."""
        if E is None:  # an empty call
            return []
        if done is not None:
            torch.cuda.current_stream(E.device).wait_event(done)
        if self._fast_tdt is not None:
            texts = self._fast_tdt.try_decode(E, L, partial_hypotheses=partial_hypotheses)
            if texts is not None:
                return texts
        fused_kda = getattr(prediction_rnn(self.m), "_fused_kda", None)
        if fused_kda is not None:
            fused_kda.sync()
        extra = {} if partial_hypotheses is None else {"partial_hypotheses": partial_hypotheses}
        hyps = self._decoding().rnnt_decoder_predictions_tensor(
            encoder_output=E, encoded_lengths=L, return_hypotheses=False, **extra
        )
        return hypothesis_texts(hyps)

    def __call__(
        self,
        audios: list[np.ndarray],
        *,
        vocabulary: Vocabulary | None = None,
        guard: bool = True,
        mode: str | None = None,
        speaker: SpeakerInput = None,
    ) -> list[str]:
        """The texts of `audios`, in order. `vocabulary`, `guard`, `mode` and `speaker`
        are those of ``haas_asr.transcribe``: the words boosted while decoding and written
        in their written form, the guard, the mode for this call, and speaker conditioning
        (``[dim]``, ``[B, dim]``, or a sequence of length ``B`` mixing ``[dim]``
        voiceprints and ``None``)."""
        audios = list(audios)
        outer, per_clip = split_speakers(prepare_speakers(self.m, speaker, len(audios)))
        with use_mode(self.m, mode), use_speaker(self.m, outer):
            if vocabulary:
                boosting.enable(self.m)  # once per model, as haas_asr.transcribe does
            E, L, _ = (
                self.encode(audios) if per_clip is None else self.encode(audios, speaker=per_clip)
            )
            plain = self.decode(E, L)
            if not vocabulary or E is None:
                return plain
            requests = boosting.requests(vocabulary, len(audios), self.m.tokenizer)
            with boosting.registered(self.m, requests):
                boosted = self.decode(E, L, partial_hypotheses=requests)
        return boosting.chosen(audios, zip(plain, boosted, strict=True), vocabulary, guard)

    def transcribe_longform(
        self,
        audio: np.ndarray,
        *,
        batch_size: int | None = None,
        separator: str = "",
        vocabulary: Vocabulary | None = None,
        guard: bool = True,
        mode: str | None = None,
        speaker: torch.Tensor | None = None,
        **split_kwargs,
    ) -> str:
        """Transcribe audio of any length with this ``FastTranscriber`` and join the chunk
        texts. Cuts at quiet points (``haas_asr.split_at_quiet_points``) and overlaps
        encode/decode via ``pipelined`` when there are multiple batches and no vocabulary."""
        from haas_asr.longform import split_at_quiet_points

        if batch_size is None:
            batch_size = (
                getattr(self._fast_tdt, "max_batch", 512) if self._fast_tdt is not None else 512
            )
        if batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {batch_size}")
        one_voiceprint(speaker)
        split_kwargs = dict(split_kwargs)
        split_kwargs.setdefault("sample_rate", sample_rate(self.m))
        chunks = [audio[start:end] for start, end in split_at_quiet_points(audio, **split_kwargs)]
        if not chunks:
            prepare_speakers(self.m, speaker, 0)
            with use_mode(self.m, mode):
                return ""
        if vocabulary or len(chunks) <= batch_size:
            texts: list[str] = []
            for first in range(0, len(chunks), batch_size):
                batch = chunks[first : first + batch_size]
                texts.extend(
                    self(
                        batch,
                        vocabulary=vocabulary,
                        guard=guard,
                        mode=mode,
                        speaker=speaker,
                    )
                )
            return separator.join(texts)
        batches = [
            chunks[first : first + batch_size] for first in range(0, len(chunks), batch_size)
        ]
        with use_mode(self.m, mode), use_speaker(self.m, speaker):
            texts = [text for batch_texts in self.pipelined(batches) for text in batch_texts]
        return separator.join(texts)

    @torch.inference_mode()
    def _encode_staged(
        self, n_audios: int, sub_batches, dev: torch.device, speakers: SpeakerBatch | None = None
    ):
        """Run encoder on pre-staged sub-batches (each ``(slot, host, ln, idx, on_copied)``)
        and return ``(E, L, done)``. Calls ``on_copied(slot)`` after each sub-batch's H2D."""
        if n_audios == 0:
            return None, None, None
        m = self.m
        if getattr(m, "_speaker_rows", 0) > 1 or (
            getattr(m, "_speaker_active", False) and not getattr(m, "_speaker_broadcast", True)
        ):
            raise ValueError(
                "haas_asr.fast reorders the clips of a call: pass per-clip voiceprints "
                "as fast(audios, speaker=...) instead of model.use_speaker(...)"
            )
        if m.training or any(
            getattr(m, k).training for k in ("preprocessor", "encoder", "decoder", "joint")
        ):
            m.eval()
        cstream = None
        if dev.type == "cuda":
            if self.cstream is None or self.cstream.device != dev:
                self.cstream = torch.cuda.Stream(device=dev)
            cstream = self.cstream
        per_clip = speakers if (speakers is not None and speakers.emb is not None) else None
        emb_d = per_clip.emb.to(device=dev, dtype=torch.float32) if per_clip is not None else None
        mask_cpu = per_clip.mask if per_clip is not None else None
        mask_d = mask_cpu.to(device=dev) if mask_cpu is not None else None
        outs = []
        for slot, host, ln, idx, on_copied in sub_batches:
            if per_clip is not None:
                if mask_cpu is None:
                    sub_has_any, sub_has_all = True, True
                else:
                    sub_m_cpu = mask_cpu[idx]
                    sub_has_any = bool(sub_m_cpu.any())
                    sub_has_all = sub_has_any and bool(sub_m_cpu.all())
            try:
                if cstream is not None:
                    sig, ln_d, idx_d = to_device(slot, dev, host, ln, idx, copy_stream=cstream)
                else:
                    sig, ln_d, idx_d = to_device(slot, dev, host, ln, idx)
            finally:
                if on_copied is not None:
                    on_copied(slot)
            if per_clip is not None and sub_has_any:
                sub_emb = emb_d.index_select(0, idx_d)
                sub_mask = None if sub_has_all else mask_d.index_select(0, idx_d)
                sub_speaker = SpeakerBatch(
                    emb=sub_emb, mask=sub_mask, broadcast=False, rows=sub_emb.shape[0]
                )
            else:
                sub_speaker = None
            with use_speaker(m, sub_speaker):
                enc, el = m.forward(input_signal=sig, input_signal_length=ln_d)
            outs.append((idx_d, enc, el))
        t_max = max(enc.shape[-1] for _, enc, _ in outs)
        D = outs[0][1].shape[1]
        if triton is not None and dev.type == "cuda" and t_max > 0:
            E = outs[0][1].new_empty(n_audios, D, t_max)
            L = outs[0][2].new_empty(n_audios)
            BD, BT = 64, 64
            for idx_d, enc, el in outs:
                b_k, _, t_k = enc.shape
                _scatter_enc_kernel[(b_k, triton.cdiv(D, BD), triton.cdiv(t_max, BT))](
                    enc,
                    idx_d,
                    E,
                    enc.stride(0),
                    enc.stride(1),
                    enc.stride(2),
                    t_k,
                    t_max,
                    D=D,
                    BD=BD,
                    BT=BT,
                    num_warps=4,
                )
                L[idx_d] = el
        else:
            E = outs[0][1].new_zeros(n_audios, D, t_max)
            L = outs[0][2].new_zeros(n_audios)
            for idx_d, enc, el in outs:
                E[idx_d, :, : enc.shape[-1]] = enc
                L[idx_d] = el
        if dev.type != "cuda":
            return E, L, None
        with torch.cuda.device(dev):  # record on the stream the encoder ran on
            done = torch.cuda.Event()
            done.record()
        return E, L, done

    def _run_staged_pipeline(self, calls, dev: torch.device, decode, depth: int, setup):
        """Run ``run_pipelined`` with a background staging thread feeding ``self._ring``."""
        if self._ring is None:
            self._ring = PinnedBufferRing(pin=dev.type == "cuda")

        # Overlap CPU audio staging (and any lazy disk reading in `calls`) with GPU encoding:
        # slot ownership passes linearly free_slots -> stage thread -> main thread -> free_slots.
        free_slots: queue.Queue = queue.Queue()
        for s in self._ring.slots:
            free_slots.put(s)
        staged_q: queue.Queue = queue.Queue(maxsize=2)
        stage_stop = threading.Event()

        def stage_put(item) -> None:
            while not stage_stop.is_set():
                try:
                    staged_q.put(item, timeout=POLL_S)
                    return
                except queue.Full:
                    continue

        def stage_worker():
            try:
                for call in calls:
                    if stage_stop.is_set():
                        return
                    audios = list(call)
                    if len(audios) == 0:
                        stage_put(("call", (0, 0)))
                        continue
                    rows = [placed(len(a), self.pad_min) for a in audios]
                    lens = [length for _, length in rows]
                    groups = plan(lens, self.budget)
                    stage_put(("call", (len(audios), len(groups))))
                    for g in groups:
                        while not stage_stop.is_set():
                            try:
                                slot = free_slots.get(timeout=POLL_S)
                                break
                            except queue.Empty:
                                continue
                        else:
                            return
                        try:
                            staged = self._stage_into_slot(slot, audios, rows, lens, g)
                        except BaseException:
                            free_slots.put(slot)
                            raise
                        stage_put(("sub", staged))
                stage_put(("eof", None))
            except BaseException as e:  # noqa: BLE001 - handed to the main thread
                stage_put(("err", e))

        st_th = threading.Thread(target=stage_worker, name="haas-asr-fast-stage", daemon=True)
        st_th.start()

        def take_staged():
            while True:
                try:
                    return staged_q.get(timeout=POLL_S)
                except queue.Empty:
                    if not st_th.is_alive() and staged_q.empty():
                        raise RuntimeError("the staging worker stopped unexpectedly") from None

        def staged_calls():
            while True:
                kind, payload = take_staged()
                if kind == "eof":
                    return
                if kind == "err":
                    raise payload
                yield payload

        def encode_from_stage(call_meta):
            n_audios, n_groups = call_meta

            def sub_iter():
                for _ in range(n_groups):
                    kind, payload = take_staged()
                    if kind == "err":
                        raise payload
                    slot, host, ln, idx = payload
                    yield slot, host, ln, idx, free_slots.put

            return self._encode_staged(n_audios, sub_iter(), dev)

        try:
            yield from run_pipelined(staged_calls(), encode_from_stage, decode, depth, setup=setup)
        finally:
            stage_stop.set()
            while True:
                try:
                    staged_q.get_nowait()
                except queue.Empty:
                    break
            st_th.join(timeout=60)

    def pipelined(self, calls, depth: int = 4):
        """Yield each call's texts, in order: on CUDA a background staging thread iterates
        ``calls`` (ahead by up to the pinned ring plus queue) and fills pinned host buffers,
        this thread enqueues the encoder, and a worker thread decodes call k on its own CUDA
        stream while call k+1 encodes (``run_pipelined``).

        No vocabulary: a call with one is a plain ``fast(audios, vocabulary=...)``.
        Thread safety: while the generator is live, the worker alone decodes, so nothing
        else may decode with the model: no ``fast(...)``, ``model.transcribe`` or
        ``haas_asr.transcribe`` until it is exhausted or closed. On CUDA, ``calls`` is
        consumed on the staging thread rather than the caller's thread. The worker reads
        settings such as the model's transcription mode when it decodes each call: change
        them only between runs of ``pipelined``."""
        dev = next(self.m.parameters()).device
        if dev.type != "cuda":
            yield from run_pipelined(calls, self.encode, self.decode, depth)
            return

        if self.dstream is None or self.dstream.device != dev:
            # on the model's device, which need not be the current one
            self.dstream = torch.cuda.Stream(device=dev, priority=self.decode_priority)
        dstream = self.dstream

        def setup():  # in the worker thread, whose current device and stream are its own
            torch.cuda.set_device(dev)
            torch.cuda.set_stream(dstream)

        def decode(E, L, ev):
            if E is not None:  # made on the main stream: freed only after this stream's use
                E.record_stream(dstream)
                L.record_stream(dstream)
            return self.decode(E, L, ev)

        yield from self._run_staged_pipeline(calls, dev, decode, depth, setup)
