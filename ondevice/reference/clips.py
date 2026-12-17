"""A fixed list of benchmark clips, a check file of transcripts, and a simple CER, shared
by the on-device checks.

Clips come from each set's ``<set>.jsonl`` manifest (one JSON object per line with fields
``id``, ``audio`` relative to an audio root, ``text`` and ``duration``) and are chosen by
id: the ids listed in a check file (``check_clips_v1.0.json``: 20 clips of each set). A
check file holds, per clip, the set, the id and the SHA-256 of a model's transcript
(UTF-8), not the text: a runtime's transcript matches when its hash does.
"""

from __future__ import annotations

import hashlib
import json
import unicodedata
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import soundfile as sf

SETS = ("fleurs", "jsut", "jvnv", "tedxjp10k", "speech-bsd")
SAMPLE_RATE = 16_000


@dataclass(frozen=True)
class Clip:
    set: str
    id: str
    audio: Path
    text: str
    duration: float

    @property
    def key(self) -> str:
        return f"{self.set}/{self.id}"


def read_clips(
    manifests: Path,
    audio_root: Path | None = None,
    sets=SETS,
    per_set: int = 20,
    *,
    ids: dict[str, list[str]] | None = None,
) -> list[Clip]:
    """The clips with the given ids ({set: [id, ...]}, e.g. ``check_ids(...)``), in that
    order; without ids, the first `per_set` rows of each of `sets`."""
    audio_root = audio_root or manifests
    clips = []
    for name in sets if ids is None else ids:
        path = Path(manifests) / f"{name}.jsonl"
        if not path.is_file():
            raise FileNotFoundError(f"{path}: no manifest for set {name}")
        with open(path, encoding="utf-8") as f:
            rows = [json.loads(line) for line in f if line.strip()]
        if ids is None:
            rows = rows[:per_set]
        else:
            by_id = {str(r["id"]): r for r in rows}
            if missing := [i for i in ids[name] if i not in by_id]:
                raise KeyError(f"{path}: no rows with ids {missing}")
            rows = [by_id[i] for i in ids[name]]
        clips += [
            Clip(name, str(r["id"]), Path(audio_root) / r["audio"], r["text"], float(r["duration"]))
            for r in rows
        ]
    return clips


def text_sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def read_check(path: Path) -> dict:
    """A check file (see the module docstring)."""
    return json.loads(Path(path).read_text(encoding="utf-8"))


def check_ids(check: dict) -> dict[str, list[str]]:
    """{set: [id, ...]} of a check file's clips, in its order."""
    ids: dict[str, list[str]] = {}
    for c in check["clips"]:
        ids.setdefault(c["set"], []).append(str(c["id"]))
    return ids


def compare_with_check(check: dict, texts: dict[str, str]) -> tuple[int, dict[str, str | None]]:
    """(identical count, {clip key: produced text or None if missing}) of `texts`, keyed
    ``<set>/<id>``, against a check file's transcript hashes."""
    same, differing = 0, {}
    for c in check["clips"]:
        key = f"{c['set']}/{c['id']}"
        text = texts.get(key)
        if text is not None and text_sha256(text) == c["text_sha256"]:
            same += 1
        else:
            differing[key] = text
    return same, differing


def load_audio(path: Path) -> np.ndarray:
    """Mono float32 at 16 kHz; other rates are refused (no resampling here)."""
    audio, rate = sf.read(path, dtype="float32", always_2d=True)
    if rate != SAMPLE_RATE:
        raise ValueError(f"{path}: {rate} Hz, expected {SAMPLE_RATE}")
    return np.ascontiguousarray(audio.mean(axis=1))


def _normalise(text: str) -> str:
    """Drop whitespace and punctuation (Unicode category P), after NFKC."""
    text = unicodedata.normalize("NFKC", text)
    return "".join(
        c for c in text if not c.isspace() and not unicodedata.category(c).startswith("P")
    )


def edit_distance(a: str, b: str) -> int:
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def cer(references: list[str], hypotheses: list[str]) -> float:
    """Micro-averaged character error rate after ``_normalise`` (a simple CER, not jacer's)."""
    refs = [_normalise(r) for r in references]
    hyps = [_normalise(h) for h in hypotheses]
    errors = sum(edit_distance(r, h) for r, h in zip(refs, hyps, strict=True))
    return errors / max(1, sum(len(r) for r in refs))


def cer_by_set(clips: list[Clip], hypotheses: dict[str, str]) -> dict[str, float]:
    """CER per set and over all clips ("all"), for the clips `hypotheses` covers (by key)."""
    out = {}
    for name in [*dict.fromkeys(c.set for c in clips), "all"]:
        chosen = [c for c in clips if name in ("all", c.set) and c.key in hypotheses]
        out[name] = cer([c.text for c in chosen], [hypotheses[c.key] for c in chosen])
    return out
