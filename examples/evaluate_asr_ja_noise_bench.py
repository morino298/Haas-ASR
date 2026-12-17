"""Evaluate a model on asr-ja-noise-bench, reproducing CER across noise types and SNRs.

asr-ja-noise-bench ships no speech or transcripts; build it first with the rebuild.py in
https://huggingface.co/datasets/third-intelligence/asr-ja-noise-bench, then point --bench
at the directory it wrote (its --out):

uv sync --group eval
uv run python examples/evaluate_asr_ja_noise_bench.py \\
    --model third-intelligence/Haas-ja-v1.5 --bench path/to/asr-ja-noise-bench

# Fast inference with haas_asr.fast:
uv run python examples/evaluate_asr_ja_noise_bench.py \\
    --model third-intelligence/Haas-ja-v1.5 --bench path/to/asr-ja-noise-bench --fast

Conditions are `clean` and `<noise>_<snr>db` (e.g. `cafe_+10db`, `white_+0db`). Audio is
preloaded per condition into RAM before timing so reported RTFx excludes disk I/O while
keeping peak memory bounded; jacer scoring runs after all conditions are transcribed.
Transcripts are scored with jacer (CER strict, flex and kana).
"""

from __future__ import annotations

import argparse
import gc
import re
from pathlib import Path

import _bench_common as common
import jacer

DATASET_URL = "https://huggingface.co/datasets/third-intelligence/asr-ja-noise-bench"
WIDTH = 18  # of the name column in the printed table
COND_RE = re.compile(r"^(?P<noise>[A-Za-z0-9_-]+)_(?P<snr>[+-]?\d+)db$")


def parse_condition(name: str) -> tuple[str, int] | None:
    m = COND_RE.match(name)
    if not m:
        return None
    return m.group("noise"), int(m.group("snr"))


def condition_sort_key(name: str) -> tuple[int, str, int]:
    if name == "clean":
        return (0, "", 0)
    parsed = parse_condition(name)
    if parsed is None:
        return (2, name, 0)
    noise, snr = parsed
    return (1, noise, -snr)


def discover_conditions(
    bench: Path,
    *,
    conditions: list[str] | None = None,
    noises: list[str] | None = None,
    snrs: list[int] | None = None,
) -> tuple[str, ...]:
    common.check_bench_dir(bench)
    if conditions:
        return common.named_manifests(bench, conditions, "--condition", DATASET_URL)

    raw = sorted((p.stem for p in bench.glob("*.jsonl")), key=condition_sort_key)
    found: list[str] = []
    skipped: list[str] = []
    for c in raw:
        if c == "clean" or parse_condition(c) is not None:
            found.append(c)
        else:
            skipped.append(c)
    if skipped:
        print(f"note: skipping non-condition manifest(s): {', '.join(skipped)}")
    if not found:
        raise common.no_manifests(bench, "<condition>.jsonl manifests", DATASET_URL)

    parsed_map = {c: parse_condition(c) for c in found}
    avail_noises = sorted({p[0] for p in parsed_map.values() if p is not None})
    avail_snrs = sorted({p[1] for p in parsed_map.values() if p is not None}, reverse=True)
    if noises is not None:
        unknown = sorted(set(noises) - set(avail_noises))
        if unknown:
            raise SystemExit(
                f"unknown --noise {', '.join(unknown)}; available: {', '.join(avail_noises)}"
            )
    if snrs is not None:
        unknown_s = sorted(set(snrs) - set(avail_snrs))
        if unknown_s:
            raise SystemExit(
                f"unknown --snr {', '.join(str(s) for s in unknown_s)}; "
                f"available: {', '.join(str(s) for s in avail_snrs)}"
            )
    if noises is not None or snrs is not None:
        noise_set = set(noises) if noises is not None else None
        snr_set = set(snrs) if snrs is not None else None
        filtered: list[str] = []
        for c in found:
            if c == "clean":
                filtered.append(c)
                continue
            p = parsed_map[c]
            if p is None:
                continue
            n, s = p
            if (noise_set is None or n in noise_set) and (snr_set is None or s in snr_set):
                filtered.append(c)
        found = filtered
    if not found:
        raise SystemExit(f"no conditions matched under {bench}")
    return tuple(found)


def _macro_mean(entries: list[dict]) -> dict[str, float | None]:
    out: dict[str, float | None] = {}
    for m in jacer.METRICS:
        vals = [e[m] for e in entries if e[m] is not None]
        out[m] = (sum(vals) / len(vals)) if vals else None
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    common.add_arguments(parser, "asr-ja-noise-bench", "condition")
    parser.add_argument(
        "--condition",
        action="append",
        help="repeatable condition name (e.g. clean, cafe_+0db; default: all in --bench)",
    )
    parser.add_argument(
        "--noise",
        action="append",
        help="repeatable noise type filter (e.g. white, cafe, domestic, urban, music)",
    )
    parser.add_argument(
        "--snr",
        action="append",
        type=int,
        help="repeatable SNR dB filter (e.g. 30, 20, 15, 10, 5, 0)",
    )
    args = parser.parse_args()
    if args.condition and (args.noise or args.snr):
        parser.error("--condition cannot be combined with --noise or --snr")
    common.check_arguments(parser, args)

    audio_root = args.audio_root or args.bench
    conditions = discover_conditions(
        args.bench, conditions=args.condition, noises=args.noise, snrs=args.snr
    )
    model, mode, fast = common.load_model(args)

    # Transcribe all conditions first (one condition preloaded in RAM at a time to bound memory),
    # deferring CPU jacer scoring until after all GPU timings finish.
    timed: list[tuple[str, list[dict], list[str], float, float]] = []
    warmed = False
    for cond in conditions:
        rows = common.read_manifest(args.bench, cond)
        batches, audio_s = common.load_batches(audio_root, rows, args.batch_size)
        if not warmed and common.cuda_device(model) is not None:
            # Warm across every batch of the first condition so all shapes compile before timing.
            common.transcribe_batches(model, batches, args.batch_size, fast)
            common.sync_cuda(model)
            if fast is not None:
                gc.collect()
                gc.freeze()
            warmed = True

        hyps, wall_s = common.timed_transcribe(model, batches, args.batch_size, fast)
        del batches
        timed.append((cond, rows, hyps, audio_s, wall_s))

    results: dict[str, dict] = {}
    total_audio_s = 0.0
    total_wall_s = 0.0
    for cond, rows, hyps, audio_s, wall_s in timed:
        rtfx = audio_s / wall_s if wall_s > 0 else 0.0
        cer = jacer.cer([r["text"] for r in rows], hyps, jacer.METRICS)
        total_audio_s += audio_s
        total_wall_s += wall_s
        results[cond] = {
            "samples": len(rows),
            "audio_s": round(audio_s, 1),
            "wall_s": round(wall_s, 4),
            "rtfx": round(rtfx, 1),
            **cer,
        }
        line = common.score_line(cond, len(rows), cer, rtfx=rtfx, wall_s=wall_s, width=WIDTH)
        print(line, flush=True)
        if args.out is not None:
            common.write_hypotheses(args.out / f"{cond}.jsonl", rows, hyps)

    n_samples = sum(r["samples"] for r in results.values())
    mean_all = _macro_mean(list(results.values()))
    noisy = {k: v for k, v in results.items() if k != "clean"}
    mean_noisy = _macro_mean(list(noisy.values())) if noisy else None
    total_rtfx = total_audio_s / total_wall_s if total_wall_s > 0 else 0.0
    print(
        common.score_line(
            "mean_all", n_samples, mean_all, rtfx=total_rtfx, wall_s=total_wall_s, width=WIDTH
        )
    )
    if mean_noisy is not None:
        noisy_samples = sum(r["samples"] for r in noisy.values())
        print(common.score_line("mean_noisy", noisy_samples, mean_noisy, width=WIDTH))

    if args.out is not None:
        common.write_summary(
            args.out,
            {
                "model": str(args.model),
                "bench": str(args.bench),
                "batch_size": args.batch_size,
                "mode": mode,
                "engine": "haas_asr.fast" if fast is not None else "transcribe",
                "precision": args.precision,
                "encoder_backend": args.encoder_backend,
                "fast_parts": fast.installed if fast is not None else None,
                "conditions": results,
                "mean_all": mean_all,
                "mean_noisy": mean_noisy,
                "total_audio_s": round(total_audio_s, 1),
                "total_wall_s": round(total_wall_s, 4),
                "total_rtfx": round(total_rtfx, 1),
            },
        )


if __name__ == "__main__":
    main()
