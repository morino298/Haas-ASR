"""Check files (clip ids and transcript hashes, never text), clip selection by id, and
the comparison of transcripts with a check file (ondevice/reference/clips.py and
check_clips.py)."""

import json
import re
import subprocess
import sys

import pytest

pytest.importorskip("soundfile")

from ondevice.reference.check_clips import DEFAULT_CLIPS  # noqa: E402
from ondevice.reference.clips import (  # noqa: E402
    check_ids,
    compare_with_check,
    read_check,
    read_clips,
    text_sha256,
)


def test_the_shipped_check_file_holds_ids_and_hashes_only():
    check = read_check(DEFAULT_CLIPS)
    assert set(check) == {"model", "mode", "voiceprint_sha256", "cer_simple", "clips"}
    assert len(check["clips"]) == 100
    for c in check["clips"]:
        assert set(c) == {"set", "id", "text_sha256"}
        assert re.fullmatch(r"[0-9a-f]{64}", c["text_sha256"])
    keys = [f"{c['set']}/{c['id']}" for c in check["clips"]]
    assert len(set(keys)) == len(keys)


def test_text_sha256_is_of_the_utf8_text():
    # sha256 of the three bytes e3 81 82
    expected = "dc5a4d3d82f7e15792959dc661538ae0e541ce66494516f5c9cfd9cd3308494d"
    assert text_sha256("あ") == expected


def manifest(tmp_path, name, ids):
    rows = [{"id": i, "audio": f"{i}.wav", "text": f"text {i}", "duration": 1.0} for i in ids]
    lines = "".join(json.dumps(r) + "\n" for r in rows)
    (tmp_path / f"{name}.jsonl").write_text(lines, encoding="utf-8")


def test_read_clips_takes_the_ids_in_their_order(tmp_path):
    manifest(tmp_path, "a", ["1", "2", "3"])
    manifest(tmp_path, "b", ["x", "y"])
    clips = read_clips(tmp_path, ids={"b": ["y"], "a": ["3", "1"]})
    assert [c.key for c in clips] == ["b/y", "a/3", "a/1"]
    assert clips[0].audio == tmp_path / "y.wav" and clips[0].text == "text y"
    with pytest.raises(KeyError, match="'4'"):
        read_clips(tmp_path, ids={"a": ["4"]})


def check_file(texts: dict[str, str]) -> dict:
    clips = []
    for key, text in texts.items():
        name, clip_id = key.split("/")
        clips.append({"set": name, "id": clip_id, "text_sha256": text_sha256(text)})
    return {"model": "m", "mode": None, "voiceprint_sha256": None, "cer_simple": {}, "clips": clips}


def test_compare_with_check():
    check = check_file({"a/1": "おはよう", "a/2": "こんにちは", "b/x": ""})
    assert check_ids(check) == {"a": ["1", "2"], "b": ["x"]}
    same, differing = compare_with_check(check, {"a/1": "おはよう", "a/2": "こんばんは"})
    assert same == 1 and differing == {"a/2": "こんばんは", "b/x": None}
    assert compare_with_check(check, {"a/1": "おはよう", "a/2": "こんにちは", "b/x": ""}) == (3, {})


def test_check_clips_compare_prints_the_differing_text(tmp_path):
    check = check_file({"a/1": "おはよう", "a/2": "こんにちは"})
    (tmp_path / "check.json").write_text(json.dumps(check), encoding="utf-8")

    def compare(texts):
        (tmp_path / "texts.json").write_text(json.dumps(texts), encoding="utf-8")
        return subprocess.run(
            [sys.executable, "-m", "ondevice.reference.check_clips", "--compare"]
            + [str(tmp_path / "texts.json"), "--check", str(tmp_path / "check.json")],
            capture_output=True,
            text=True,
            encoding="utf-8",
        )

    out = compare({"texts": {"a/1": "おはよう", "a/2": "こんにちは"}})
    assert out.returncode == 0 and "2/2 identical" in out.stdout
    out = compare({"a/1": "おはよう", "a/2": "こんばんは"})
    assert out.returncode == 1 and "1/2 identical" in out.stdout
    assert "a/2: こんばんは" in out.stdout
