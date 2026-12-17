"""Remove two host-device syncs from NeMo's inference path, for ``haas_asr.fast``.

A host-device sync makes the host wait for the GPU, so it cannot enqueue the next
sub-batch meanwhile. Both patches keep NeMo's results. They replace module-level NeMo
functions, so they apply to every model in the process from then on, including
``model.transcribe``; that is why only ``FastTranscriber`` applies them (when
``accelerate`` builds it), never importing this package.
"""

import threading

import torch

_PATCHED = "_haas_asr_no_sync"
_B2H_CACHE = threading.local()


def _pinned_buf(key: str, shape: tuple[int, ...], dtype: torch.dtype, pin: bool) -> torch.Tensor:
    """Thread-local reusable host buffer (pinned when ``pin``), grown on demand so repeated
    decodes avoid per-call ``cudaHostAlloc`` locks."""
    bufs = getattr(_B2H_CACHE, "bufs", None)
    if bufs is None:
        bufs = _B2H_CACHE.bufs = {}
    need = 1
    for d in shape:
        need *= d
    cur = bufs.get((key, dtype, pin))
    if cur is None or cur.numel() < need:
        cur = torch.empty(max(need, 1), dtype=dtype, pin_memory=pin)
        bufs[(key, dtype, pin)] = cur
    return cur[:need].view(shape)


def no_sync_normalize_batch() -> None:
    """Skip ``normalize_batch``'s ``torch.any(seq_len == 1).item()`` check.

    That check is a host-device sync on every preprocessor call. Only the
    ``per_feature`` normalisation is replaced; others call NeMo's. The check guards
    against an item of a single feature frame, which ``FastTranscriber`` never passes (it
    pads short clips); elsewhere in the process such an item gets zero features instead
    of an error, as in NeMo while it captures a CUDA graph. Idempotent.
    """
    from nemo.collections.asr.parts.preprocessing import features

    orig = features.normalize_batch
    if getattr(orig, _PATCHED, False):
        return

    def normalize_batch(x, seq_len, normalize_type):
        if normalize_type != "per_feature":
            return orig(x, seq_len, normalize_type)
        batch_size, max_time = x.shape[0], x.shape[2]
        time_steps = (
            torch.arange(max_time, device=x.device).unsqueeze(0).expand(batch_size, max_time)
        )
        valid_mask = time_steps < seq_len.unsqueeze(1)
        x_mean_numerator = torch.where(valid_mask.unsqueeze(1), x, 0.0).sum(axis=2)
        x_mean_denominator = valid_mask.sum(axis=1)
        x_mean = x_mean_numerator / x_mean_denominator.unsqueeze(1)
        x_std = torch.sqrt(
            torch.sum(
                torch.where(valid_mask.unsqueeze(1), x - x_mean.unsqueeze(2), 0.0) ** 2, axis=2
            )
            / (x_mean_denominator.unsqueeze(1) - 1.0)
        )
        x_std = x_std.masked_fill(x_std.isnan(), 0.0)
        x_std += features.CONSTANT
        return (x - x_mean.unsqueeze(2)) / x_std.unsqueeze(2), x_mean, x_std

    setattr(normalize_batch, _PATCHED, True)
    features.normalize_batch = normalize_batch


def fast_batched_hyps_to_hypotheses() -> None:
    """Build greedy-batch hypotheses from two syncs instead of about two per hypothesis.

    One sync for the lengths, one for pinned copies of the used prefix. Token ids,
    scores, timestamps and durations are the same values; ``token_duration`` is a host
    tensor instead of a GPU view. Calls that want alignments keep NeMo's code. Idempotent.
    """
    from nemo.collections.asr.parts.utils import rnnt_utils

    orig = rnnt_utils.batched_hyps_to_hypotheses
    if getattr(orig, _PATCHED, False):
        return

    def b2h(batched_hyps, alignments=None, batch_size=None):
        if alignments is not None:
            return orig(batched_hyps, alignments, batch_size)
        n = batched_hyps.scores.shape[0] if batch_size is None else batch_size
        lens_gpu = batched_hyps.current_lengths[:n]
        is_cuda = lens_gpu.is_cuda
        if is_cuda:
            lens_host = _pinned_buf("lens", (n,), lens_gpu.dtype, pin=True)
            lens_host.copy_(lens_gpu, non_blocking=True)
            torch.cuda.current_stream(lens_gpu.device).synchronize()
            lens = lens_host.tolist()
        else:
            lens = lens_gpu.tolist()
        m = max(lens, default=0)
        srcs = [
            ("scores", batched_hyps.scores[:n]),
            ("transcript", batched_hyps.transcript[:n, :m]),
            ("timestamps", batched_hyps.timestamps[:n, :m]),
        ]
        if batched_hyps.is_with_durations:
            srcs.append(("durations", batched_hyps.token_durations[:n, :m]))
        host = [_pinned_buf(k, tuple(t.shape), t.dtype, pin=t.is_cuda) for k, t in srcs]
        for h, (_, t) in zip(host, srcs, strict=True):
            h.copy_(t, non_blocking=True)
        if srcs[0][1].is_cuda:
            torch.cuda.current_stream(srcs[0][1].device).synchronize()
        scores = host[0].tolist()
        # Copy out of the reused pinned staging buffers so returned hypotheses stay valid
        # across later decode calls.
        transcript = host[1].clone()
        timestamps = host[2].clone()
        durs = host[3].clone() if batched_hyps.is_with_durations else None
        return [
            rnnt_utils.Hypothesis(
                score=scores[i],
                y_sequence=transcript[i, : lens[i]],
                timestamp=timestamps[i, : lens[i]],
                token_duration=durs[i, : lens[i]] if durs is not None else torch.empty(0),
                alignments=None,
                dec_state=None,
            )
            for i in range(n)
        ]

    setattr(b2h, _PATCHED, True)
    rnnt_utils.batched_hyps_to_hypotheses = b2h


def has_sp_detokenizer(dec) -> bool:
    """Whether ``dec`` has a SentencePiece tokenizer compatible with ``build_sp_detokenizer``."""
    tok = getattr(dec, "tokenizer", None)
    sp = getattr(tok, "tokenizer", None)
    orig_vocab = getattr(tok, "original_vocab_size", None)
    return (
        sp is not None
        and hasattr(sp, "DecodeIds")
        and hasattr(sp, "id_to_piece")
        and hasattr(sp, "decode_pieces")
        and isinstance(orig_vocab, int)
    )


def build_sp_detokenizer(dec):
    """Build a batched single-threaded C++ SentencePiece detokenizer callable for ``dec``,
    or return ``None`` if ``dec`` lacks a compatible SentencePiece tokenizer. Falls back
    per-sequence for any token whose ``DecodeIds`` differs from NeMo's ``decode_pieces``."""
    if not has_sp_detokenizer(dec):
        return None
    tok = dec.tokenizer
    sp = tok.tokenizer
    orig_vocab = tok.original_vocab_size
    diff_ids = frozenset(
        i for i in range(orig_vocab) if sp.decode_pieces([sp.id_to_piece(i)]) != sp.decode_ids([i])
    )

    def decode_seqs(seqs: list[list[int]]) -> list[str]:
        punct = bool(getattr(dec, "supported_punctuation", None))
        punct_re = dec.space_before_punct_pattern if punct else None
        out = [""] * len(seqs)
        fast_idx, fast_seqs = [], []
        for idx, pred in enumerate(seqs):
            if any(p >= orig_vocab or p in diff_ids for p in pred):
                out[idx] = dec.decode_tokens_to_str_with_strip_punctuation(pred)
            else:
                fast_idx.append(idx)
                fast_seqs.append(pred)
        if fast_seqs:
            # Force single-threaded C++ decode: default (-1) wakes all host CPU cores and
            # thrashes inside smaller CPU affinity sets.
            texts = sp.DecodeIds(fast_seqs, num_threads=1)
            if punct_re is not None:
                texts = [punct_re.sub(r"\2", t) for t in texts]
            for idx, text in zip(fast_idx, texts, strict=True):
                out[idx] = text
        return out

    return decode_seqs


def fast_decode_hypothesis(dec) -> None:
    """Replace ``dec.decode_hypothesis`` with batched C++ SentencePiece ``DecodeIds`` when
    possible, avoiding per-token Python string round-trips. Falls back per-sequence for any
    token whose ``DecodeIds`` differs from NeMo's ``decode_pieces(id_to_piece)`` path.
    Idempotent on ``dec``."""
    orig = getattr(dec, "decode_hypothesis", None)
    if orig is None or getattr(orig, _PATCHED, False):
        return
    decode_seqs = build_sp_detokenizer(dec)
    if decode_seqs is None:
        return

    def decode_hypothesis(hypotheses_list):
        if getattr(dec, "compute_hypothesis_token_set", False) or (
            getattr(dec, "big_blank_durations", None) not in (None, [])
        ):
            return orig(hypotheses_list)
        blank_id = dec.blank_id
        is_tdt = getattr(dec, "_is_tdt", False)
        seqs = []
        for hyp in hypotheses_list:
            pred = hyp.y_sequence
            if type(pred) is not list:
                pred = pred.tolist()
            if is_tdt:
                seqs.append([p for p in pred if p < blank_id])
            else:
                seqs.append([p for p in pred if p != blank_id])
        for hyp, text in zip(hypotheses_list, decode_seqs(seqs), strict=True):
            hyp.text = text
        return hypotheses_list

    setattr(decode_hypothesis, _PATCHED, True)
    dec.decode_hypothesis = decode_hypothesis
