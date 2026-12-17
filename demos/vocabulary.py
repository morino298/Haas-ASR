"""Custom vocabulary for the demos: request validation and transcript marks.

The page sends ``"vocabulary": [{"text", "readings"}]`` with a recording. Boosting,
guarding and formatting use ``haas_asr.Vocabulary`` directly; this module validates the
request and attaches ``marks`` (``[[start, end, written_form]]`` in code points) next to
every ``"text"`` sent over the WebSocket so the UI can highlight matched words.
"""

from __future__ import annotations

import unicodedata

from haas_asr import Vocabulary

MAX_WORDS = 100
MAX_READINGS = 5
MAX_CHARS = 40
MAX_CACHED = 4096


def requested_words(raw) -> Vocabulary:
    """Validate a page's vocabulary payload into a ``haas_asr.Vocabulary``."""
    words: dict[str, list[str]] = {}
    for item in raw if isinstance(raw, list) else []:
        if isinstance(item, str):
            item = {"text": item}
        if not isinstance(item, dict) or not isinstance(item.get("text"), str):
            continue
        text = unicodedata.normalize("NFC", item["text"].strip())
        if not text or len(text) > MAX_CHARS:
            continue
        readings = item.get("readings") or []
        if isinstance(readings, str):
            readings = [readings]
        kept: list[str] = []
        for reading in readings if isinstance(readings, list) else []:
            if isinstance(reading, str) and (reading := reading.strip()):
                reading = unicodedata.normalize("NFC", reading)
                if len(reading) <= MAX_CHARS and reading not in kept and reading != text:
                    kept.append(reading)
        words[text] = kept[:MAX_READINGS]
        if len(words) >= MAX_WORDS:
            break
    return Vocabulary(words)


class Marks:
    """Cached code-point spans of vocabulary matches in transcripts."""

    def __init__(self, vocabulary: Vocabulary | None):
        self.vocabulary = vocabulary or Vocabulary({})
        self._marked: dict[str, list[list]] = {}

    def __bool__(self) -> bool:
        return bool(self.vocabulary)

    def __call__(self, text: str) -> list[list]:
        if (cached := self._marked.get(text)) is not None:
            return cached
        if len(self._marked) >= MAX_CACHED:
            self._marked.clear()
        self._marked[text] = [list(found) for found in self.vocabulary.find(text)]
        return self._marked[text]


def annotate(message, marks: Marks):
    """Attach ``"marks"`` beside every ``"text"`` string in ``message``."""
    if not marks:
        return message
    if isinstance(message, dict):
        out = {k: annotate(v, marks) for k, v in message.items()}
        if isinstance(message.get("text"), str):
            out["marks"] = marks(message["text"])
        return out
    if isinstance(message, list):
        return [annotate(v, marks) for v in message]
    return message


class MarkedSocket:
    """WebSocket wrapper that annotates every outgoing JSON message with vocabulary marks."""

    def __init__(self, websocket, marks: Marks):
        self._websocket, self.marks = websocket, marks

    async def send_json(self, message) -> None:
        await self._websocket.send_json(annotate(message, self.marks))

    def __getattr__(self, name):
        return getattr(self._websocket, name)
