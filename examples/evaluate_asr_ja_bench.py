"""Evaluate a model on asr-ja-bench, reproducing both CER and throughput (RTFx).

asr-ja-bench ships no audio or transcripts; build it first with the rebuild.py
in https://huggingface.co/datasets/third-intelligence/asr-ja-bench, then point
--bench at the benchmark data directory it wrote (its --out), not at the
downloaded dataset repository:

uv sync --group eval
uv run python examples/evaluate_asr_ja_bench.py \\
    --model third-intelligence/Haas-ja-v1.5 --bench path/to/asr-ja-bench-v2.0

# Fast inference with haas_asr.fast (reproduces fast RTFx and CER):
uv run python examples/evaluate_asr_ja_bench.py \\
    --model third-intelligence/Haas-ja-v1.5 --bench path/to/asr-ja-bench-v2.0 --fast

The default path matches the published NeMo evaluation: bfloat16, batched greedy
decoding, batches of 512 in the benchmark's order. Audio is preloaded into RAM
before timing so reported RTFx excludes disk I/O. Transcripts are scored with
jacer (CER strict, flex and kana).

Every subset under --bench (each <subset>.jsonl) is evaluated unless --subset
names the ones to run. --mode picks the style of a model with modes (e.g. verbatim
or intended; the model's default otherwise). --fast transcribes with haas_asr.fast
(best-RTFx defaults: Blackwell MXFP8 on SM100+, hybrid FP8 + AOTInductor on Hopper
SM90; pass --precision bf16 for pure bfloat16).
"""

import argparse
import gc
from pathlib import Path

import _bench_common as common
import jacer

import haas_asr

DATASET_URL = "https://huggingface.co/datasets/third-intelligence/asr-ja-bench"


def discover_subsets(bench: Path, subsets: list[str] | None = None) -> tuple[str, ...]:
    """The subsets to evaluate: those named with --subset, or every ``<subset>.jsonl``
    under `bench`, by name."""
    common.check_bench_dir(bench)
    if subsets:
        return common.named_manifests(bench, subsets, "--subset", DATASET_URL)
    found = tuple(sorted(p.stem for p in bench.glob("*.jsonl")))
    if not found:
        raise common.no_manifests(bench, "<subset>.jsonl manifests", DATASET_URL)
    return found


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    common.add_arguments(parser, "asr-ja-bench", "subset")
    parser.add_argument(
        "--subset",
        action="append",
        help="repeatable subset name (<subset>.jsonl under --bench; default: all in --bench)",
    )
    args = parser.parse_args()
    common.check_arguments(parser, args)

    audio_root = args.audio_root or args.bench
    subsets = discover_subsets(args.bench, args.subset)
    model, mode, fast = common.load_model(args)

    # Preload audio into memory so reported RTFx excludes disk I/O.
    loaded: dict[str, tuple[list[dict], list[list], float]] = {}
    for subset in subsets:
        rows = common.read_manifest(args.bench, subset)
        batches, audio_s = common.load_batches(audio_root, rows, args.batch_size)
        loaded[subset] = (rows, batches, audio_s)

    # Warm up compiled graphs / CUDA kernels on one batch per subset before timing.
    if common.cuda_device(model) is not None:
        for subset in subsets:
            first = loaded[subset][1][0]
            if fast is not None:
                fast(first)
            else:
                haas_asr.transcribe(model, first, batch_size=len(first))
        common.sync_cuda(model)
        if fast is not None:
            gc.collect()
            gc.freeze()

    # Time all preloaded subsets first so jacer CPU scoring never interferes between subsets.
    timed: dict[str, tuple[list[str], float]] = {}
    for subset in subsets:
        timed[subset] = common.timed_transcribe(model, loaded[subset][1], args.batch_size, fast)

    results = {}
    total_audio_s = 0.0
    total_wall_s = 0.0
    for subset in subsets:
        rows, _, audio_s = loaded[subset]
        hyps, wall_s = timed[subset]
        rtfx = audio_s / wall_s if wall_s > 0 else 0.0
        cer = jacer.cer([r["text"] for r in rows], hyps, jacer.METRICS)
        hours = sum(r["duration"] for r in rows) / 3600 if "duration" in rows[0] else audio_s / 3600
        total_audio_s += audio_s
        total_wall_s += wall_s
        results[subset] = {
            "samples": len(rows),
            "hours": hours,
            "audio_s": round(audio_s, 1),
            "wall_s": round(wall_s, 4),
            "rtfx": round(rtfx, 1),
            **cer,
        }
        print(common.score_line(subset, len(rows), cer, rtfx=rtfx, wall_s=wall_s), flush=True)
        if args.out is not None:
            common.write_hypotheses(args.out / f"{subset}.jsonl", rows, hyps)

    n_samples = sum(r["samples"] for r in results.values())
    mean_cer = {m: sum(r[m] for r in results.values()) / len(results) for m in jacer.METRICS}
    mean_rtfx = sum(r["rtfx"] for r in results.values()) / len(results)
    total = sum(r["hours"] for r in results.values())
    weighted = (
        {m: sum(r[m] * r["hours"] for r in results.values()) / total for m in jacer.METRICS}
        if total > 0
        else {m: 0.0 for m in jacer.METRICS}
    )
    total_rtfx = total_audio_s / total_wall_s if total_wall_s > 0 else 0.0
    print(common.score_line("mean", n_samples, mean_cer, rtfx=mean_rtfx))
    print(common.score_line("weighted", n_samples, weighted, rtfx=total_rtfx, wall_s=total_wall_s))
    if args.out is not None:
        common.write_summary(
            args.out,
            {
                "model": str(args.model),
                "mode": mode,
                "engine": "haas_asr.fast" if fast is not None else "transcribe",
                "fast_parts": fast.installed if fast is not None else None,
                "subsets": results,
                "mean": mean_cer,
                "mean_rtfx": round(mean_rtfx, 1),
                "weighted": weighted,
                "total_rtfx": round(total_rtfx, 1),
                "total_wall_s": round(total_wall_s, 4),
            },
        )


if __name__ == "__main__":
    main()
