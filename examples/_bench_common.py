"""What the benchmark examples share (evaluate_asr_ja_bench.py and
evaluate_asr_ja_noise_bench.py): their common arguments, the model setup, manifest and
audio loading, timing, and the output files."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import jacer
import numpy as np
import soundfile as sf
import torch

import haas_asr
import haas_asr.fast  # needs neither a GPU nor Triton until --fast uses it
from haas_asr.modes import check_mode

MODEL_CARD_METRICS = "v1.2"  # the jacer metrics version the model card reports


def add_arguments(parser: argparse.ArgumentParser, dataset: str, unit: str) -> None:
    """The arguments both examples take. `dataset` names the benchmark in the help text;
    `unit` is what one manifest holds (a subset, a condition)."""
    parser.add_argument("--model", required=True, help="Hugging Face model id or .nemo path")
    parser.add_argument(
        "--bench",
        type=Path,
        required=True,
        help=f"benchmark data directory written by {dataset}'s rebuild.py (its --out)",
    )
    parser.add_argument(
        "--audio-root",
        type=Path,
        default=None,
        help="root directory for audio paths in manifests (default: --bench)",
    )
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--device", default="auto", help="device: auto, cuda, cpu, or mps")
    parser.add_argument(
        "--mode", help="a model with modes: the style to transcribe in (default: the model's)"
    )
    parser.add_argument(
        "--fast", action="store_true", help="transcribe with haas_asr.fast (CUDA, CPU, or MPS)"
    )
    parser.add_argument(
        "--precision",
        choices=haas_asr.fast.PRECISIONS,
        default=None,
        help="precision for --fast (default: auto)",
    )
    parser.add_argument(
        "--encoder-backend",
        choices=haas_asr.fast.ENCODER_BACKENDS,
        default=None,
        help="encoder backend for --fast (default: auto)",
    )
    parser.add_argument(
        "--out",
        type=Path,
        help=f"also write per-sample hypotheses (<{unit}>.jsonl) and summary.json here",
    )


def check_arguments(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    """Refuse argument values that cannot work, make the --out directory, and say so when
    jacer scores with another metrics version than the model card's."""
    if args.batch_size < 1:
        parser.error(f"--batch-size must be >= 1, got {args.batch_size}")
    if not args.fast and (args.precision is not None or args.encoder_backend is not None):
        parser.error("--precision and --encoder-backend require --fast")
    if args.out is not None:
        if args.out.resolve() == args.bench.resolve():
            raise SystemExit("--out must differ from --bench (would overwrite its manifests)")
        args.out.mkdir(parents=True, exist_ok=True)
    if jacer.METRICS_VERSION != MODEL_CARD_METRICS:
        print(
            f"note: jacer metrics {jacer.METRICS_VERSION}; the model card uses {MODEL_CARD_METRICS}"
        )


def check_bench_dir(bench: Path) -> None:
    """Stop with a clear message if `bench` is the dataset repository, not its data."""
    if (bench / "rebuild.py").is_file() or (bench / "data").is_dir():
        raise SystemExit(
            f"{bench} is the downloaded dataset repository, not the benchmark data. "
            "Run its rebuild.py and pass the directory given as --out."
        )


def no_manifests(bench: Path, what: str, dataset_url: str) -> SystemExit:
    """The error for a `bench` directory without `what` (the manifests looked for)."""
    return SystemExit(
        f"{bench} has no {what}. --bench must be the benchmark data directory written by "
        f"rebuild.py from {dataset_url}"
    )


def named_manifests(bench: Path, names: list[str], flag: str, dataset_url: str) -> tuple[str, ...]:
    """The manifests asked for by name with `flag` (``<name>.jsonl`` under `bench`),
    without repeats; stops unless each is a plain file name and exists."""
    names = tuple(dict.fromkeys(names))
    bad = [
        n for n in names if not n or "/" in n or "\\" in n or Path(n).name != n or n in (".", "..")
    ]
    if bad:
        raise SystemExit(f"invalid {flag} name(s) (must be plain file names): {', '.join(bad)}")
    missing = [n for n in names if not (bench / f"{n}.jsonl").is_file()]
    if missing:
        raise no_manifests(bench, ", ".join(f"{n}.jsonl" for n in missing), dataset_url)
    return names


def read_manifest(bench: Path, name: str) -> list[dict]:
    """The rows of ``<name>.jsonl``: one JSON object per line with ``id``, ``audio`` (a
    path under the audio root) and ``text`` (the reference)."""
    path = bench / f"{name}.jsonl"
    rows: list[dict] = []
    with open(path, encoding="utf-8") as f:
        for lineno, line in enumerate(f, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            for key in ("id", "audio", "text"):
                if key not in row:
                    raise SystemExit(f"{path}:{lineno}: missing required key {key!r}")
            rows.append(row)
    if not rows:
        raise SystemExit(f"{path}: the manifest is empty")
    return rows


def load_batches(
    audio_root: Path, rows: list[dict], batch_size: int
) -> tuple[list[list[np.ndarray]], float]:
    """Preload the rows' audio into RAM, grouped into batches in the manifest's order;
    the batches and the seconds of audio."""
    root = audio_root.resolve()
    audios: list[np.ndarray] = []
    audio_s = 0.0
    for r in rows:
        audio_path = (root / r["audio"]).resolve()
        if not audio_path.is_relative_to(root):
            raise SystemExit(f"{r['audio']}: path escapes audio root {root}")
        x, sr = sf.read(audio_path, dtype="float32")
        if sr != haas_asr.SAMPLE_RATE:
            raise SystemExit(f"{r['audio']}: {sr} Hz, expected {haas_asr.SAMPLE_RATE}")
        if x.ndim != 1:
            raise SystemExit(f"{r['audio']}: expected mono audio, got shape {x.shape}")
        x = np.ascontiguousarray(x, dtype=np.float32)
        audios.append(x)
        audio_s += len(x) / haas_asr.SAMPLE_RATE
    batches = [audios[i : i + batch_size] for i in range(0, len(audios), batch_size)]
    return batches, audio_s


def load_model(args: argparse.Namespace):
    """The model for the parsed arguments, in --mode, and its haas_asr.fast transcriber
    with --fast (else None): ``(model, mode, fast)``."""
    model = haas_asr.load_model(args.model, device=args.device)
    if args.mode is not None:
        try:
            check_mode(model, args.mode)
        except ValueError as e:
            raise SystemExit(f"--mode {args.mode}: {e}") from None
        model.set_mode(args.mode)
    mode = getattr(model, "mode", None)
    if mode is not None:
        print(f"mode: {mode}")
    fast = None
    if args.fast:
        fast_kwargs: dict = {"batch_hint": args.batch_size}
        if args.precision is not None:
            fast_kwargs["precision"] = args.precision
        if args.encoder_backend is not None:
            fast_kwargs["encoder_backend"] = args.encoder_backend
        fast = haas_asr.fast.accelerate(model, **fast_kwargs)
        print("haas_asr.fast: " + "; ".join(fast.installed))
    return model, mode, fast


def transcribe_batches(
    model, batches: list[list[np.ndarray]], batch_size: int, fast=None
) -> list[str]:
    if fast is not None:
        return [text for texts in fast.pipelined(batches) for text in texts]
    audios = [a for batch in batches for a in batch]
    return haas_asr.transcribe(model, audios, batch_size=batch_size)


def cuda_device(model) -> torch.device | None:
    """The model's device if it is a CUDA device, else None."""
    if torch.cuda.is_available():
        try:
            dev = next(model.parameters()).device
            if dev.type == "cuda":
                return dev
        except (AttributeError, StopIteration):
            pass
    return None


def sync_cuda(model) -> None:
    """Wait for the GPU work queued so far, so a timing covers all of it."""
    dev = cuda_device(model)
    if dev is not None:
        torch.cuda.synchronize(dev)


def timed_transcribe(
    model, batches: list[list[np.ndarray]], batch_size: int, fast=None
) -> tuple[list[str], float]:
    """`transcribe_batches` and its wall time in seconds."""
    sync_cuda(model)
    t0 = time.perf_counter()
    hyps = transcribe_batches(model, batches, batch_size, fast)
    sync_cuda(model)
    return hyps, time.perf_counter() - t0


def score_line(
    name: str,
    samples: int,
    cer: dict[str, float | None],
    rtfx: float | None = None,
    wall_s: float | None = None,
    width: int = 11,
) -> str:
    """One line of the printed table; a metric that is None prints as n/a."""
    line = f"{name:{width}s} {samples:6d} samples  " + "  ".join(
        f"{m} {'  n/a' if cer[m] is None else f'{cer[m] * 100:5.2f}'}" for m in jacer.METRICS
    )
    if rtfx is not None:
        line += f"  rtfx {rtfx:8.1f}"
    if wall_s is not None:
        line += f" ({wall_s:.2f}s)"
    return line


def write_hypotheses(path: Path, rows: list[dict], hypotheses: list[str]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for r, h in zip(rows, hypotheses, strict=True):
            record = {"id": r["id"], "reference": r["text"], "hypothesis": h}
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


def write_summary(out: Path, summary: dict) -> None:
    """``summary.json`` under `out`, with the jacer version and scoring environment."""
    summary = {
        **summary,
        "metrics_version": jacer.METRICS_VERSION,
        "scoring": jacer.scoring_environment(),
    }
    (out / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=1) + "\n", encoding="utf-8"
    )
