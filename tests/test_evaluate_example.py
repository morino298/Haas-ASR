"""examples/evaluate_asr_ja_bench.py: --mode and --fast on a tiny model (jacer stubbed;
it is only in the eval group)."""

import json
import sys
import types

import pytest
import soundfile as sf
from conftest import clips, load_example

import haas_asr
import haas_asr.fast


def load_bench_example(monkeypatch, name: str):
    """An evaluate example as a module, with jacer stubbed and the examples' shared module
    importable for the test."""
    jacer = types.ModuleType("jacer")
    jacer.METRICS = ("cer_strict",)
    jacer.METRICS_VERSION = "v1.2"
    jacer.cer = lambda refs, hyps, metrics: {m: 0.0 for m in metrics}
    jacer.scoring_environment = lambda: {}
    monkeypatch.setitem(sys.modules, "jacer", jacer)
    common = load_example("examples/_bench_common.py")
    monkeypatch.setitem(sys.modules, "_bench_common", common)
    return load_example(f"examples/{name}")


@pytest.fixture
def example(monkeypatch):
    return load_bench_example(monkeypatch, "evaluate_asr_ja_bench.py")


@pytest.fixture
def bench(tmp_path):
    d = tmp_path / "bench"
    d.mkdir()
    rows = []
    for i, audio in enumerate(clips()):
        sf.write(d / f"{i}.wav", audio, haas_asr.SAMPLE_RATE, subtype="FLOAT")  # read back as is
        rows.append({"id": str(i), "audio": f"{i}.wav", "text": "あ", "duration": 1.0})
    (d / "jsut.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    return d


def run(example, monkeypatch, model, bench, *args):
    monkeypatch.setattr(haas_asr, "load_model", lambda name, device: model)
    argv = ["evaluate_asr_ja_bench.py", "--model", "tiny", "--bench", str(bench)]
    monkeypatch.setattr(sys, "argv", [*argv, "--subset", "jsut", *args])
    example.main()


def hypotheses(out):
    return [json.loads(line)["hypothesis"] for line in (out / "jsut.jsonl").open()]


def test_mode_is_used_and_recorded(example, bench, tmp_path, model, monkeypatch):
    out = tmp_path / "out"
    run(example, monkeypatch, model, bench, "--mode", "intended", "--out", str(out))

    summary = json.loads((out / "summary.json").read_text())
    assert (summary["mode"], summary["engine"], summary["fast_parts"]) == (
        "intended",
        "transcribe",
        None,
    )
    # the same audio in one batch of 3, as the example's default batch size gives
    assert hypotheses(out) == haas_asr.transcribe(model, clips(), mode="intended")
    assert hypotheses(out) != haas_asr.transcribe(model, clips(), mode="verbatim")


def test_fast_runs_every_batch_in_order_with_the_mode_set_first(
    example, bench, tmp_path, model, monkeypatch
):
    seen = {}

    class Engine:
        installed = ["a part"]

        def pipelined(self, batches):
            for k, audio in enumerate(batches):
                yield [f"{k}-{i}" for i in range(len(audio))]

    def accelerate(m, batch_hint):
        seen.update(model=m, mode=m.mode, batch_hint=batch_hint)
        return Engine()

    monkeypatch.setattr(haas_asr.fast, "accelerate", accelerate)
    out = tmp_path / "out"
    run(example, monkeypatch, model, bench,
        "--fast", "--batch-size", "2", "--mode", "intended", "--out", str(out))  # fmt: skip

    assert seen == {"model": model, "mode": "intended", "batch_hint": 2}
    assert hypotheses(out) == ["0-0", "0-1", "1-0"]  # batches of 2 and 1, in order
    summary = json.loads((out / "summary.json").read_text())
    assert (summary["engine"], summary["fast_parts"]) == ("haas_asr.fast", ["a part"])
    assert summary["mean_rtfx"] > 0 and summary["total_rtfx"] > 0
    assert summary["subsets"]["jsut"]["rtfx"] > 0


def test_fast_forwards_precision_and_encoder_backend(example, bench, tmp_path, model, monkeypatch):
    seen = {}

    class Engine:
        installed = ["fast"]

        def pipelined(self, batches):
            for audio in batches:
                yield [""] * len(audio)

    def accelerate(m, **kwargs):
        seen.update(kwargs)
        return Engine()

    monkeypatch.setattr(haas_asr.fast, "accelerate", accelerate)
    run(
        example,
        monkeypatch,
        model,
        bench,
        "--fast",
        "--precision",
        "bf16",
        "--encoder-backend",
        "compile",
    )
    assert seen == {"batch_hint": 512, "precision": "bf16", "encoder_backend": "compile"}


def test_noise_bench_discover_conditions_and_end_to_end(tmp_path, model, monkeypatch):
    noise_ex = load_bench_example(monkeypatch, "evaluate_asr_ja_noise_bench.py")

    nb = tmp_path / "noise_bench"
    nb.mkdir()
    rows = []
    for i, audio in enumerate(clips()):
        sf.write(nb / f"{i}.wav", audio, haas_asr.SAMPLE_RATE, subtype="FLOAT")
        rows.append({"id": str(i), "audio": f"{i}.wav", "text": "あ", "duration": 1.0})
    manifest = "".join(json.dumps(r) + "\n" for r in rows)
    for name in ("clean", "cafe_+10db", "cafe_+0db", "white_+5db", "notes"):
        (nb / f"{name}.jsonl").write_text(manifest)

    # Stray manifests skipped; sorted clean first, then noise ascending, SNR descending.
    assert noise_ex.discover_conditions(nb) == ("clean", "cafe_+10db", "cafe_+0db", "white_+5db")
    assert noise_ex.discover_conditions(nb, noises=["cafe"]) == ("clean", "cafe_+10db", "cafe_+0db")
    assert noise_ex.discover_conditions(nb, snrs=[0]) == ("clean", "cafe_+0db")
    with pytest.raises(SystemExit, match="unknown --noise"):
        noise_ex.discover_conditions(nb, noises=["bogus"])
    with pytest.raises(SystemExit, match="invalid --condition"):
        noise_ex.discover_conditions(nb, conditions=["../clean"])

    class Engine:
        installed = ["fast"]

        def pipelined(self, batches):
            for k, audio in enumerate(batches):
                yield [f"{k}-{i}" for i in range(len(audio))]

    monkeypatch.setattr(haas_asr, "load_model", lambda name, device: model)
    monkeypatch.setattr(haas_asr.fast, "accelerate", lambda m, **kw: Engine())
    out = tmp_path / "noise_out"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "evaluate_asr_ja_noise_bench.py",
            "--model",
            "tiny",
            "--bench",
            str(nb),
            "--noise",
            "cafe",
            "--snr",
            "0",
            "--fast",
            "--batch-size",
            "2",
            "--out",
            str(out),
        ],
    )
    noise_ex.main()
    summary = json.loads((out / "summary.json").read_text())
    assert list(summary["conditions"]) == ["clean", "cafe_+0db"]
    assert summary["engine"] == "haas_asr.fast"
    assert [json.loads(line)["hypothesis"] for line in (out / "cafe_+0db.jsonl").open()] == [
        "0-0",
        "0-1",
        "1-0",
    ]


def test_mode_on_a_model_without_modes_stops(example, bench, monkeypatch):
    with pytest.raises(SystemExit, match="has no modes"):
        run(example, monkeypatch, object(), bench, "--mode", "intended")


def test_every_subset_under_bench_is_evaluated_unless_named(example, bench, tmp_path):
    (bench / "jvs.jsonl").write_text((bench / "jsut.jsonl").read_text())
    assert example.discover_subsets(bench) == ("jsut", "jvs")
    assert example.discover_subsets(bench, ["jvs", "jvs"]) == ("jvs",)
    with pytest.raises(SystemExit, match="invalid --subset"):
        example.discover_subsets(bench, ["../jsut"])
    with pytest.raises(SystemExit, match="has no fleurs.jsonl"):
        example.discover_subsets(bench, ["fleurs"])
    with pytest.raises(SystemExit, match="has no <subset>.jsonl"):
        example.discover_subsets(tmp_path)
