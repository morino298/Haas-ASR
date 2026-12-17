"""Custom vocabulary: words the model should recognise, and how to write them.

A word has a written form (``Haas``, ``Third Intelligence``) and optional readings, the
spellings Haas may write for it (ハース, サードインテリジェンス). While decoding, the
word's spellings are boosted (``haas_asr.boosting``); in the transcript, wherever one of
them is found, the written form replaces it.

Matching ignores full-width vs half-width ASCII, letter case, and spaces between words or
where the script changes, and respects word boundaries for Latin and katakana words so a
short reading cannot match inside a longer word (e.g. ``ラフ`` inside ``グラフ``). Katakana
readings match katakana only (avoiding false matches on hiragana particles or verbs such
as ``にも`` or ``はまだ``), while hiragana readings match both hiragana and katakana.
Boosting needs exact token sequences, so each word is boosted in the spellings Haas can
write (all lower case, plus katakana for kana readings).
"""

from __future__ import annotations

import math
import re
import unicodedata
from collections.abc import Iterable, Mapping
from dataclasses import dataclass

_ENTRY_SEP = re.compile(r"[=＝]")
_READING_SEP = re.compile(r"[,、，]")


def default_alpha(num_words: int) -> float:
    """Default boosting strength by vocabulary size: ``2.0`` for small lists
    (``<= 20`` words), tapering smoothly with ``log(N)`` to ``1.5`` around 170 words and
    ``1.25`` at ``>= 500`` words, to limit false accepts with larger glossaries."""
    if num_words <= 20:
        return 2.0
    t = math.log(num_words / 20.0) / math.log(500.0 / 20.0)
    raw = max(1.25, 2.0 - 0.75 * min(t, 1.0))
    return math.floor(raw * 100.0 + 0.5) / 100.0


class Vocabulary:
    """Words to boost while decoding, each with its written form.

    `words` maps each written form to its readings (a list, or one reading as a
    string), or is a list of written forms without readings::

        Vocabulary({"Haas": ["ハース"], "Third Intelligence": ["サードインテリジェンス"]})

    `alpha` is the boosting strength. Larger values fix more missed words but also
    write listed words where they were not said more often; ``None`` (the default) scales
    automatically with vocabulary size (``default_alpha``).
    """

    def __init__(
        self,
        words: Mapping[str, Iterable[str] | str] | Iterable[str],
        *,
        alpha: float | None = None,
    ):
        if alpha is not None and (not math.isfinite(alpha) or alpha <= 0):
            raise ValueError("alpha must be a positive number")
        if not isinstance(words, Mapping):
            words = dict.fromkeys(words, ())
        self.words: dict[str, tuple[str, ...]] = {}
        for text, readings in words.items():
            text = _clean(text)
            if not text:
                raise ValueError("a word's written form is empty")
            if isinstance(readings, str):
                readings = [readings]
            kept = dict.fromkeys(r for r in map(_clean, readings) if r and r != text)
            self.words[text] = tuple(kept)
        self.alpha = default_alpha(len(self.words)) if alpha is None else float(alpha)
        self.spellings = tuple(
            dict.fromkeys(
                s for text, readings in self.words.items() for s in spellings(text, readings)
            )
        )
        forms = {}
        for text, readings in self.words.items():
            for spelling in _match_spellings((*readings, text)):
                form = _form(spelling, text)
                if form.chars:
                    forms[(form.chars, form.write)] = form
        # By first character, so a position is tried only against the forms that can start
        # there; longest first, so a word inside a longer one is not matched alone.
        self._forms: dict[str, list[_Form]] = {}
        for form in sorted(forms.values(), key=lambda f: -len(f.chars)):
            self._forms.setdefault(form.chars[0], []).append(form)

    @classmethod
    def parse(cls, entries: Iterable[str], **kwargs) -> Vocabulary:
        """From ``"written form=reading,reading"`` strings, as on a command line:
        ``Vocabulary.parse(["Haas=ハース,ハウス", "AIモデル"])``. Also accepts Japanese
        IME separators (``＝``, ``、``, ``，``)."""
        words: dict[str, list[str]] = {}
        for entry in entries:
            parts = _ENTRY_SEP.split(entry, maxsplit=1)
            text = parts[0].strip()
            readings = _READING_SEP.split(parts[1]) if len(parts) == 2 else []
            words.setdefault(text, []).extend(readings)
        return cls(words, **kwargs)

    def __bool__(self) -> bool:
        return bool(self.words)

    def __repr__(self) -> str:
        return f"Vocabulary({self.words!r}, alpha={self.alpha!r})"

    def find(self, text: str) -> list[tuple[int, int, str]]:
        """Where `text` (as Haas wrote it) holds the words: ``(start, end, written form)``."""
        folded = [_fold(c) for c in text]
        found, i = [], 0
        while i < len(text):
            for form in self._forms.get(folded[i], ()):
                end = _match(text, folded, i, form)
                if end > i:
                    found.append((i, end, form.write))
                    i = end
                    break
            else:
                i += 1
        return found

    def format(self, text: str) -> str:
        """`text` with every word found in it in its written form."""
        out, last = [], 0
        for start, end, write in self.find(text):
            out += [text[last:start], write]
            last = end
        return "".join(out) + text[last:]

    def unfinished(self, text: str) -> int:
        """Where a word may have begun at the end of `text` that more text could still
        complete (or, for a word ending in a Latin or katakana character, undo): the
        earliest such position, or ``len(text)``. A word found once `text` grows starts
        there or later."""
        folded = [_fold(c) for c in text]
        for i in range(len(text)):
            if any(_open(text, folded, i, form) for form in self._forms.get(folded[i], ())):
                return i
        return len(text)


def word_run_start(text: str, pos: int) -> int:
    """`pos`, or the start of the Latin or katakana run a cut at `pos` would split: one
    between two characters of the same bounded script, or after one at the end of `text`
    (more may follow). A listed Latin or katakana word is found only at word boundaries,
    so each side of such a cut, read alone, could find a word the whole text does not."""
    if pos <= 0:
        return 0
    folded = [_fold(c) for c in text]
    if _latin(folded[pos - 1]) and (pos == len(text) or _latin(folded[pos])):
        while pos > 0 and _latin(folded[pos - 1]):
            pos -= 1
    elif _katakana_base(folded, pos - 1) and (pos == len(text) or _katakana_cont(folded[pos])):
        while pos > 0 and _katakana_cont(folded[pos - 1]) and _katakana_base(folded, pos - 1):
            pos -= 1
    return pos


def _match_spellings(entries: Iterable[str]) -> list[str]:
    """Spellings matched in transcripts: each entry as given, plus katakana for kana
    entries containing hiragana (katakana entries stay katakana-only so they never
    match hiragana particles or verbs)."""
    out = []
    for entry in entries:
        out.append(entry)
        if all("぀" <= c <= "ヿ" for c in entry):
            kata = _katakana(entry)
            if kata != entry:
                out.append(kata)
    return out


def spellings(text: str, readings: Iterable[str] = ()) -> list[str]:
    """The spellings a word is boosted in (see the module's docstring)."""
    out = []
    for reading in readings:
        kana = all("぀" <= c <= "ヿ" for c in reading)
        for variant in (reading, _katakana(reading) if kana else reading):
            if variant.lower() not in out:
                out.append(variant.lower())
    if text.lower() not in out:
        out.append(text.lower())
    return out


def _clean(text: str) -> str:
    return unicodedata.normalize("NFC", text.strip())


def _katakana(text: str) -> str:
    """Hiragana as katakana (other characters unchanged)."""
    return "".join(chr(ord(c) + 0x60) if 0x3041 <= ord(c) <= 0x3096 else c for c in text)


def _fold(c: str) -> str:
    """One character as matching compares it: half-width, lower case, keeping hiragana
    and katakana distinct. Always one character, so positions in folded text are positions
    in the original."""
    o = ord(c)
    if 0xFF01 <= o <= 0xFF5E:  # full-width ASCII -> ASCII
        c = chr(o - 0xFEE0)
    if c == "　":
        return " "
    lower = c.lower()
    return lower if len(lower) == 1 else c


def _script(c: str) -> str:
    if "a" <= c.lower() <= "z":
        return "latin"
    if c.isdigit():
        return "digit"
    if "゠" <= c <= "ヿ" or "぀" <= c <= "ゟ":
        return "kana"
    if "㐀" <= c <= "鿿" or c == "々":
        return "kanji"
    return "other " + c


def _latin(c: str | None) -> bool:
    return c is not None and _script(c) == "latin"


def _katakana_letter(c: str | None) -> bool:
    return c is not None and ("\u30a1" <= c <= "\u30fa")


def _katakana_cont(c: str | None) -> bool:
    return c is not None and (("\u30a1" <= c <= "\u30fa") or c == "ー")


def _katakana_base(chars: str | list[str], idx: int) -> bool:
    """Whether `chars[idx]` is a katakana letter or a prolonged sound mark ``ー`` extending
    a katakana letter (rather than extending hiragana as in ``えー`` or ``こーひー``)."""
    while idx >= 0 and chars[idx] == "ー":
        idx -= 1
    return idx >= 0 and ("\u30a1" <= chars[idx] <= "\u30fa")


@dataclass(frozen=True)
class _Form:
    chars: str  # folded, without spaces
    gaps: frozenset[int]  # where a transcript may have spaces between them
    write: str


def _form(spelling: str, write: str) -> _Form:
    chars, gaps = [], set()
    for c in spelling:
        if c.isspace():
            if chars:
                gaps.add(len(chars))
            continue
        f = _fold(c)
        if chars and _script(chars[-1]) != _script(f):
            gaps.add(len(chars))
        chars.append(f)
    return _Form("".join(chars), frozenset(gaps), write)


def _match(text: str, folded: list[str], i: int, form: _Form) -> int:
    """Where `form` ends if it is read at text[i]; -1 if it is not there. Forms starting
    or ending in a Latin letter or katakana character are not matched inside a longer
    word of that script."""
    if _latin(form.chars[0]) and i > 0 and _latin(folded[i - 1]):
        return -1
    if _katakana_letter(form.chars[0]) and i > 0 and _katakana_base(folded, i - 1):
        return -1
    j = i
    for k, c in enumerate(form.chars):
        if k in form.gaps:
            while j < len(text) and text[j].isspace():
                j += 1
        if j >= len(text) or folded[j] != c:
            return -1
        j += 1
    if _latin(form.chars[-1]) and j < len(text) and _latin(folded[j]):
        return -1
    if _katakana_base(folded, j - 1) and j < len(text) and _katakana_cont(folded[j]):
        return -1
    return j


def _open(text: str, folded: list[str], i: int, form: _Form) -> bool:
    """Whether `form` read at text[i] runs to the end of `text`, so more text decides it:
    cut off part way, or whole but ending in a Latin or katakana character that a longer
    word could extend."""
    if _latin(form.chars[0]) and i > 0 and _latin(folded[i - 1]):
        return False
    if _katakana_letter(form.chars[0]) and i > 0 and _katakana_base(folded, i - 1):
        return False
    j = i
    for k, c in enumerate(form.chars):
        if k in form.gaps:
            while j < len(text) and text[j].isspace():
                j += 1
        if j >= len(text):
            return True
        if folded[j] != c:
            return False
        j += 1
    return j == len(text) and (_latin(form.chars[-1]) or _katakana_base(folded, j - 1))
