"""Transcription with a custom vocabulary, using NeMo's GPU phrase boosting.

Haas's greedy TDT decoder takes one biasing request per audio (per-stream biasing): a
tree of the words' token sequences adds a bonus to each word's tokens while it is being
read, taken back if the word is not completed.

The bonus does not depend on how sure the model is, so on its own it can write a listed
word where the audio says little, and where it forces a token the audio does not support
the decoder can skip the speech after it. Two guards:

- audio with no speech is not boosted (`has_speech`);
- each audio is also decoded without the words, and a boosted change is kept only where
  it includes a whole listed word (`guarded`).

Boosting changes only the decoding, so both decodes share one encoder pass: with the
guard, transcription takes about 1.3x the time of a plain read, not 2x.
"""

from __future__ import annotations

import contextlib
import copy
import difflib
import hashlib
import json

import numpy as np

from haas_asr.audio import SAMPLE_RATE
from haas_asr.modes import decoding_computer
from haas_asr.speaker import SpeakerBatch, speaker_batches, use_speaker
from haas_asr.vocabulary import Vocabulary, word_run_start

WORD_START = "▁"  # SentencePiece's word-start piece
CONTEXT_SCORE = 1.0  # bonus per token along a word
DEPTH_SCALING = 0.5  # how the bonus grows deeper into a word
MAX_COMPILED = 32  # compiled vocabularies kept for reuse (NeMo's cache is otherwise unbounded)
SPEECH_RMS = 0.012  # a 30 ms frame this loud (about -38 dBFS) is speech, as in the demos
SPEECH_FRAME = int(0.03 * SAMPLE_RATE)
GUARD_PUNCT = frozenset("、。？！?!,.")
GUARD_MAX_WHOLE_INSERT = 2  # block pure whole-word insertions longer than 2 chars
GUARD_MAX_EXTRA_BOOST = 3  # block edits that add >3 extra chars over the plain span
GUARD_MAX_EXTRA_PLAIN = 4  # block edits that swallow >4 extra chars beyond expected spoken length


def transcribe(
    model,
    audios: list[np.ndarray],
    vocabulary: Vocabulary,
    *,
    batch_size: int,
    guard: bool,
    speaker: SpeakerBatch | None = None,
) -> list[str]:
    """The texts of `audios` with `vocabulary`'s words boosted and in their written form.

    `guard=False` keeps every boosted change: for comparing, not faster.
    """
    enable(model)
    texts = []
    with _decoded_twice(model):
        for rows, voiceprints in speaker_batches(speaker, len(audios), batch_size):
            batch = audios[rows]
            with use_speaker(model, voiceprints):
                # One request per audio, so each call is one of NeMo's batches.
                pairs = model.transcribe(
                    batch,
                    batch_size=len(batch),
                    verbose=False,
                    partial_hypothesis=requests(vocabulary, len(batch), model.tokenizer),
                )
            texts.extend(chosen(batch, pairs, vocabulary, guard))
    return texts


def chosen(audios, pairs, vocabulary: Vocabulary, guard: bool) -> list[str]:
    """Each audio's text from its two decodes, ``(plain, boosted)`` (without and with
    the words): `choose`, with whether the audio has speech."""
    return [
        choose(plain, boosted, vocabulary, guard, has_speech(audio))
        for audio, (plain, boosted) in zip(audios, pairs, strict=True)
    ]


def choose(plain: str, boosted: str, vocabulary: Vocabulary, guard: bool, speech: bool) -> str:
    """The text of two decodes of the same audio, without and with the words, in the
    words' written forms: the plain one where boosting changed nothing or there is no
    `speech`, else the boosted one (`guarded` with `guard`)."""
    if boosted == plain or not speech:
        text = plain
    elif guard:
        text = guarded(plain, boosted, vocabulary)
    else:
        text = boosted
    return vocabulary.format(text)


class StreamGuard:
    """`choose` for a stream decoded twice as it arrives, its text settled as it goes so
    it only grows.

    After each step, `update` takes both decodes so far and settles the part not
    settled yet up to a point where they agree, before any word either may have begun
    and not finished (``Vocabulary.unfinished``), and not inside a found word or a run of
    Latin or katakana characters, so no word can later be found across that point. That part
    is chosen as a whole clip is and never changes; while the decodes disagree, nothing more
    settles. `finish`, at the end of the stream, settles the rest.
    """

    def __init__(self, vocabulary: Vocabulary, guard: bool = True):
        self.vocabulary, self.guard = vocabulary, guard
        self.text = ""  # settled, in written forms
        self._plain = self._boosted = 0  # characters of each decode settled

    def update(self, plain: str, boosted: str, speech: bool) -> str:
        """Settle what can be settled of both decodes so far; the settled text."""
        rest_plain, rest_boosted = plain[self._plain :], boosted[self._boosted :]
        cut = _settled(rest_plain, rest_boosted, self.vocabulary)
        if cut is not None:
            self._settle(rest_plain[: cut[0]], rest_boosted[: cut[1]], speech)
            self._plain, self._boosted = self._plain + cut[0], self._boosted + cut[1]
        return self.text

    def finish(self, plain: str, boosted: str, speech: bool) -> str:
        """Settle the rest of both final decodes; the whole text."""
        self._settle(plain[self._plain :], boosted[self._boosted :], speech)
        self._plain, self._boosted = len(plain), len(boosted)
        return self.text

    def _settle(self, plain: str, boosted: str, speech: bool) -> None:
        self.text += choose(plain, boosted, self.vocabulary, self.guard, speech)


# Characters two decodes must share after a difference before `StreamGuard` cuts there:
# fewer can agree by chance and pair the wrong parts of them.
_AGREED = 3


def _settled(plain: str, boosted: str, vocabulary: Vocabulary) -> tuple[int, int] | None:
    """How much of two decodes' unsettled text `StreamGuard` can settle now, as
    ``(characters of plain, characters of boosted)``; None if nothing."""
    texts = (plain, boosted)
    limits = [_open_from(text, vocabulary) for text in texts]
    spans = [[(s, e) for s, e, _ in vocabulary.find(text)] for text in texts]

    def before(pos: int, side: int) -> int:
        """`pos`, or earlier: not past the limit, in a found word or in a Latin/katakana run."""
        pos = min(pos, limits[side])
        while True:
            moved = word_run_start(texts[side], pos)
            moved = next((s for s, e in spans[side] if s < moved < e), moved)
            if moved == pos:
                return pos
            pos = moved

    blocks = difflib.SequenceMatcher(None, plain, boosted, autojunk=False).get_matching_blocks()
    for i, j, size in reversed(blocks):  # stretches where the two agree, latest first
        if (i or j) and size < _AGREED:
            continue
        end = j + size  # in boosted's characters
        while True:  # a cut moved back for one decode is checked again for the other
            moved = before(i + before(end, 1) - j, 0) - i + j
            if moved == end:
                break
            end = moved
        if end > j:
            return i + end - j, end
    return None


def _open_from(text: str, vocabulary: Vocabulary) -> int:
    """Where the part of `text` more decoding could still change begins: a word begun and
    not finished, or a replacement character (half of a character still being decoded)."""
    half = text.find("�")
    return min(vocabulary.unfinished(text), len(text) if half < 0 else half)


@contextlib.contextmanager
def _decoded_twice(model):
    """Make `model.transcribe` decode each batch's encoder output twice, without and with
    the batch's biasing requests, and return ``(plain, boosted)`` text pairs.

    NeMo's transcribe hands the encoder output to ``_transcribe_output_processing``;
    replacing it on this instance for the call reuses the rest of transcribe as is. Like
    NeMo's transcribe itself, this is not for concurrent calls on one model.
    """

    def decode_twice(outputs, trcfg):
        encoded, lengths = outputs.pop("encoded"), outputs.pop("encoded_len")
        decode = model.decoding.rnnt_decoder_predictions_tensor
        plain = decode(encoded, lengths)
        boosted = decode(encoded, lengths, partial_hypotheses=trcfg.partial_hypothesis)
        return [(p.text.strip(), b.text.strip()) for p, b in zip(plain, boosted, strict=True)]

    model._transcribe_output_processing = decode_twice
    try:
        yield
    finally:
        del model._transcribe_output_processing


def enable(model) -> None:
    """Let the model's greedy decoding take a vocabulary per call (once per model).

    Transcripts without a vocabulary are unchanged by this.
    """
    from omegaconf import open_dict

    current = model.cfg.decoding
    if current.strategy == "greedy_batch" and current.greedy.get("enable_per_stream_biasing"):
        return
    # A copy: the model's own config changes only if the switch succeeds.
    decoding = copy.deepcopy(current)
    with open_dict(decoding):
        decoding.strategy = "greedy_batch"  # the label-looping decoder boosting runs in
        decoding.greedy.enable_per_stream_biasing = True
    model.change_decoding_strategy(decoding, verbose=False)


def requests(vocabulary: Vocabulary, count: int, tokenizer) -> list:
    """One biasing request per audio of a call, all for one compiled tree (compiled once
    and reused: compiling it per audio made a batch of 32 three times slower)."""
    from nemo.collections.asr.parts.context_biasing.biasing_multi_model import (
        BiasingRequestItemConfig,
    )
    from nemo.collections.asr.parts.utils.rnnt_utils import Hypothesis

    # One config for the whole batch: NeMo then adds the compiled tree to the batch's
    # boosting models once, not once per audio.
    config = BiasingRequestItemConfig(
        boosting_model_alpha=vocabulary.alpha,
        cache_key=_compiled(vocabulary.spellings, tokenizer),
    )
    return [Hypothesis.empty_with_biasing_cfg(config) for _ in range(count)]


@contextlib.contextmanager
def registered(model, hypotheses: list):
    """The biasing requests of `hypotheses` (``requests``) added to the model's decoder
    for the block, then removed, for decoding called directly, as NeMo's ``transcribe``
    does around its call."""
    multi = _multi_model(decoding_computer(model.decoding))
    configs = {
        id(h.biasing_cfg): h.biasing_cfg
        for h in hypotheses
        if h.has_biasing_request()
        and h.biasing_cfg.auto_manage_multi_model
        and h.biasing_cfg.multi_model_id is None
    }
    with contextlib.ExitStack() as added:  # each removed, even if another removal fails
        for config in configs.values():
            config.add_to_multi_model(tokenizer=model.tokenizer, biasing_multi_model=multi)
            added.callback(config.remove_from_multi_model, biasing_multi_model=multi)
        yield


@contextlib.contextmanager
def added(computer, tree, alpha: float):
    """A compiled vocabulary (`compiled`) added to a decoder (``modes.decoding_computer``)
    for the block, then removed; its id there, for the decoder's ``multi_biasing_ids``. A
    stream adds its own for each step, so a stream left open holds nothing on the model."""
    multi = _multi_model(computer)
    model_id = multi.add_model(model=tree, alpha=alpha)
    try:
        yield model_id
    finally:
        multi.remove_model(model_id)


def compiled(vocabulary: Vocabulary, tokenizer):
    """`vocabulary`'s words as one tree for the decoder (NeMo's ``GPUBoostingTreeModel``),
    compiled once and cached (`requests`)."""
    from nemo.collections.asr.parts.context_biasing import biasing_multi_model

    return biasing_multi_model._BIASING_MODEL_CACHE[_compiled(vocabulary.spellings, tokenizer)]


def _multi_model(computer):
    multi = getattr(computer, "biasing_multi_model", None)
    if multi is None:
        raise ValueError("the model's decoding takes no vocabulary: call enable(model) first")
    return multi


def _compiled(spellings: tuple[str, ...], tokenizer) -> str:
    """Compile the spellings' tree into NeMo's biasing cache once; its cache key.

    NeMo would tokenize each spelling as SentencePiece does, with a leading word-start
    piece, which a Japanese transcript has only where an utterance begins: a word would
    be boosted only as an utterance's first. So each spelling goes in twice, as it starts
    an utterance and as it appears inside one.
    """
    from nemo.collections.asr.parts.context_biasing import biasing_multi_model
    from nemo.collections.asr.parts.context_biasing.boosting_graph_batched import (
        BoostingTreeModelConfig,
        GPUBoostingTreeModel,
    )
    from nemo.collections.asr.parts.context_biasing.context_graph_universal import (
        ContextGraph,
    )

    # Keyed by the tokenizer object too: the token ids are the model's. A tree stays in
    # NeMo's cache after its model is deleted, until MAX_COMPILED newer ones replace it.
    tree = {"words": spellings, "context": CONTEXT_SCORE, "depth": DEPTH_SCALING}
    digest = hashlib.sha1(json.dumps(tree, ensure_ascii=False).encode()).hexdigest()
    key = f"haas-vocabulary-{id(tokenizer)}-{digest}"
    cache = biasing_multi_model._BIASING_MODEL_CACHE
    if key in cache:
        return key
    contexts, phrases = [], []
    for spelling in spellings:
        for tokens in word_forms(tokenizer, spelling):
            contexts.append(tokens)
            phrases.append(spelling)
    graph = ContextGraph(context_score=CONTEXT_SCORE, depth_scaling=DEPTH_SCALING)
    graph.build(token_ids=contexts, phrases=phrases, scores=[0.0] * len(contexts))
    defaults = BoostingTreeModelConfig()
    compiled = [k for k in cache if k.startswith("haas-vocabulary-")]
    for old in compiled[: max(0, len(compiled) - MAX_COMPILED + 1)]:
        del cache[old]  # oldest first
    cache[key] = GPUBoostingTreeModel.from_context_graph(
        context_graph=graph,
        vocab_size=tokenizer.vocab_size,
        unk_score=defaults.unk_score,
        final_eos_score=defaults.final_eos_score,
        use_triton=None,  # auto: Triton when available
        uniform_weights=defaults.uniform_weights,
    )
    return key


def word_forms(tokenizer, word: str) -> list[list[int]]:
    """The token sequences `word` is boosted as: inside an utterance (without the
    word-start marker) and at its start (with it). The marker is a piece of its own
    (▁ ハ ー ス) or merged into the first one (▁大 和); a merged piece is replaced by the
    same text without it, as one piece or one per character."""
    ids = tokenizer.text_to_ids(word)
    first = tokenizer.ids_to_tokens(ids[:1])[0] if ids else ""
    if not first.startswith(WORD_START):
        return [ids]
    rest = first[len(WORD_START) :]
    inside = _pieces(tokenizer, [rest]) or _pieces(tokenizer, list(rest)) if rest else []
    if inside is None or not inside + ids[1:]:
        return [ids]
    return [inside + ids[1:], ids]


def _pieces(tokenizer, pieces: list[str]) -> list[int] | None:
    """The ids of `pieces`, or None when one is not in the vocabulary."""
    ids = tokenizer.tokens_to_ids(pieces)
    return ids if tokenizer.ids_to_tokens(ids) == pieces else None


def has_speech(audio: np.ndarray, rms: float = SPEECH_RMS) -> bool:
    """Whether any 30 ms frame of `audio` is at least `rms` loud."""
    audio = np.asarray(audio, dtype=np.float32).ravel()
    if not audio.size:
        return False
    padded = np.pad(audio, (0, -audio.size % SPEECH_FRAME))  # the last, partial frame too
    frames = padded.reshape(-1, SPEECH_FRAME)
    return bool((np.sqrt((frames**2).mean(axis=1)) >= rms).any())


def _has_interior_punct(s: str) -> bool:
    """Whether `s` has clause punctuation strictly inside it (ignoring edge punctuation
    and ASCII `.`/`,` between digits such as ``1.5`` or ``1,000``)."""
    for idx in range(1, len(s) - 1):
        c = s[idx]
        if c in GUARD_PUNCT:
            if (
                c in ".,"
                and s[idx - 1].isascii()
                and s[idx - 1].isdigit()
                and s[idx + 1].isascii()
                and s[idx + 1].isdigit()
            ):
                continue
            return True
    return False


def _script_len(s: str) -> int:
    """Estimated kana length of `s` by script (Latin 3, kanji 2, other 1)."""
    return sum(
        3
        if (
            "a" <= c <= "z"
            or "A" <= c <= "Z"
            or "\uff21" <= c <= "\uff3a"
            or "\uff41" <= c <= "\uff5a"
        )
        else (2 if ("\u3400" <= c <= "\u9fff" or c == "\u3005") else 1)
        for c in s
    )


def _spoken_len_budget(
    hs: str,
    words: dict[str, tuple[str, ...]],
    spans: list[tuple[int, int, str]],
) -> int:
    """Upper estimate of the kana length corresponding to `hs` (from readings and script)."""
    reading_budget = sum(max([e - s, *(len(r) for r in words.get(w, ()))]) for s, e, w in spans)
    return max(len(hs), reading_budget, _script_len(hs))


def guarded(plain: str, boosted: str, vocabulary: Vocabulary) -> str:
    """`boosted` (decoded with the words) where it agrees with `plain` (decoded without
    them) or makes a bounded whole-word edit containing a listed word; elsewhere `plain`.
    Decides all-or-nothing per found word so partial edits never mix both decodes, and
    rejects pure whole-word insertions (>2 chars), excessive length growth (>3 chars),
    replacements crossing interior clause punctuation absent from the boosted span, and
    replacements swallowing excessive surrounding speech (>4 chars beyond expected length)."""
    found = vocabulary.find(boosted)
    ops = difflib.SequenceMatcher(None, plain, boosted, autojunk=False).get_opcodes()
    intervals: list[list] = []
    for s, e, w in found:
        lo = hi = None
        for k, (tag, i1, i2, j1, j2) in enumerate(ops):
            touches = (
                (tag in ("replace", "insert") and s < j2 and e > j1)
                or (tag == "delete" and s < j1 < e)
                or (tag == "delete" and i2 - i1 <= 1 and j1 in (s, e))
            )
            if touches:
                if lo is None:
                    lo = k
                hi = k
        if lo is not None:
            intervals.append([lo, hi, [(s, e, w)]])
    intervals.sort(key=lambda item: item[0])
    merged: list[list] = []
    for lo, hi, f_list in intervals:
        if merged and lo <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], hi)
            merged[-1][2].extend(f_list)
        else:
            merged.append([lo, hi, f_list])
    by_start = {lo: (hi, f_list) for lo, hi, f_list in merged}
    out = []
    k = 0
    while k < len(ops):
        if k in by_start:
            hi, f_list = by_start[k]
            i1, i2 = ops[k][1], ops[hi][2]
            j1, j2 = ops[k][3], ops[hi][4]
            ps, hs = plain[i1:i2], boosted[j1:j2]
            cross_punct = _has_interior_punct(ps) and not any(c in GUARD_PUNCT for c in hs)
            pure_whole_insert = (
                i1 == i2
                and (j2 - j1) > GUARD_MAX_WHOLE_INSERT
                and any(s >= j1 and e <= j2 for s, e, _ in f_list)
            )
            too_much_boost = (len(hs) - _script_len(ps)) > GUARD_MAX_EXTRA_BOOST
            budget = _spoken_len_budget(hs, vocabulary.words, f_list)
            too_much_plain = (len(ps) - budget) > GUARD_MAX_EXTRA_PLAIN
            if (
                not cross_punct
                and not pure_whole_insert
                and not too_much_boost
                and not too_much_plain
            ):
                out.append(hs)
            else:
                out.append(ps)
            k = hi + 1
        else:
            tag, i1, i2, j1, j2 = ops[k]
            out.append(boosted[j1:j2] if tag == "equal" else plain[i1:i2])
            k += 1
    return "".join(out)
