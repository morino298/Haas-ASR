"""Transcribe the check clips with the reference and write a check file; or compare a
runtime's transcripts with one.

    uv run --group ondevice python -m ondevice.reference.check_clips \\
        --nemo Haas-ja-v1.5.nemo --name Haas-ja-v1.5 --manifests path/to/manifests \\
        [--mode intended] [--speaker voiceprint.f32] --out check_clips_v1.5.json

    uv run --group ondevice python -m ondevice.reference.check_clips \\
        --compare transcripts.json --check check_clips_v1.5.json

The clips are the ids of ``--clips`` (default: ``check_clips_v1.0.json`` next to this
file). A check file holds the clip ids and the SHA-256 of each transcript (see
``clips.py``), plus the simple CER of the transcripts against the benchmark's; no audio
and no text. ``--texts-out`` also writes the transcripts themselves ({"<set>/<id>": text}).
The check file names the model as ``--name``.

``--compare`` reads transcripts as {"<set>/<id>": text} (or under a "texts" key), prints
how many match the check file and the produced text of every clip that does not, and
exits 1 if any differ. haas_asr's own transcripts of the same clips (batch size 1,
float32, TF32 off) are compared the same way.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

from .clips import (
    cer_by_set,
    check_ids,
    compare_with_check,
    load_audio,
    read_check,
    read_clips,
    text_sha256,
)

DEFAULT_CLIPS = Path(__file__).with_name("check_clips_v1.0.json")


def write(args: argparse.Namespace) -> None:
    from .model import load  # slow (NeMo), only when transcribing

    clips = read_clips(args.manifests, args.audio_root, ids=check_ids(read_check(args.clips)))
    ref = load(args.nemo)
    voiceprint = np.fromfile(args.speaker, dtype="<f4") if args.speaker else None
    texts = {}
    start = time.time()
    for i, clip in enumerate(clips):
        texts[clip.key] = ref.transcribe(load_audio(clip.audio), args.mode, voiceprint)
        print(f"[{i + 1}/{len(clips)}] {clip.key}: {texts[clip.key]}", flush=True)
    scores = cer_by_set(clips, texts)
    record = {
        "model": args.name,
        "mode": args.mode or ref.default_mode,
        "voiceprint_sha256": (
            hashlib.sha256(voiceprint.tobytes()).hexdigest() if voiceprint is not None else None
        ),
        "cer_simple": {k: round(v, 5) for k, v in scores.items()},
        "clips": [
            {"set": c.set, "id": c.id, "text_sha256": text_sha256(texts[c.key])} for c in clips
        ],
    }
    args.out.write_text(json.dumps(record, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    if args.texts_out:
        args.texts_out.write_text(
            json.dumps(texts, ensure_ascii=False, indent=1) + "\n", encoding="utf-8"
        )
    print(f"{len(clips)} clips in {time.time() - start:.0f} s; CER {scores}")


def compare(args: argparse.Namespace) -> int:
    data = json.loads(args.compare.read_text(encoding="utf-8"))
    texts = data.get("texts", data)
    check = read_check(args.check)
    same, differing = compare_with_check(check, texts)
    print(f"{same}/{len(check['clips'])} identical to {args.check.name}")
    for key, text in differing.items():
        print(f"  {key}: {'(missing)' if text is None else text}")
    return 1 if differing else 0


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--compare", type=Path, help="transcripts to compare with --check")
    parser.add_argument("--check", type=Path, help="the check file --compare uses")
    parser.add_argument("--nemo", type=Path)
    parser.add_argument("--name", help="model name to record, e.g. Haas-ja-v1.5")
    parser.add_argument("--manifests", type=Path, help="dir with <set>.jsonl")
    parser.add_argument("--audio-root", type=Path, help="audio paths' root (default: --manifests)")
    parser.add_argument("--clips", type=Path, default=DEFAULT_CLIPS, help="check file with the ids")
    parser.add_argument("--mode", help="mode name (models with modes)")
    parser.add_argument(
        "--speaker", type=Path, help="voiceprint: unit-length raw little-endian float32"
    )
    parser.add_argument("--out", type=Path, help="the check file to write")
    parser.add_argument("--texts-out", type=Path, help="also write the transcripts (local use)")
    args = parser.parse_args()
    if args.compare:
        if not args.check:
            parser.error("--compare needs --check")
        sys.exit(compare(args))
    if missing := [f"--{k}" for k in ("nemo", "name", "manifests", "out") if not getattr(args, k)]:
        parser.error(f"writing a check file needs {', '.join(missing)}")
    write(args)


if __name__ == "__main__":
    main()
