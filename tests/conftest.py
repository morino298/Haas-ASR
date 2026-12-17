"""Shared test helpers: tiny models for CPU tests of the model classes (random weights,
small sizes), their fixtures and inputs, the loader of the example scripts, and the model
file of the on-device tests (HAAS_NEMO)."""

import importlib.util
import os
from pathlib import Path

import pytest
import torch
from omegaconf import OmegaConf

from haas_asr.vocabulary import Vocabulary

ROOT = Path(__file__).parents[1]


def load_example(relative_path: str):
    """An example script (a path under the repository root) as a module, without running
    its main."""
    path = ROOT / relative_path
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


TINY_EMBEDDER = {
    "C": 4,
    "F": 72,
    "agg_gnorm": True,
    "block_1d_type": "conv+att",
    "block_2d_type": "basic_resnet",
    "causal": "none",
    "compress_tconvs": True,
    "dual_agg": False,
    "emb_bn": False,
    "embed_dim": 16,
    "feat_type": "tf",
    "fm_weigthing_type": "NC",
    "global_context_att": True,
    "group_divisor": 1,
    "hop_length": 160,
    "out_channels": 32,
    "pooling_func": "ASTP",
    "return_2d_output": True,
    "spec_in_channels": 1,
    "spec_params": {"do_preemph": True, "do_spec_aug": False, "norm_signal": True},
    "stages_setup": [[[1, 1], 1, 1, [[3, 3]], 8], [[2, 1], 1, 1, [[3, 3]], 8]],
}
DURATIONS = [0, 1, 2, 3, 4]
# A word of the tiny tokenizer's training text, for tests that boost words.
TINY_VOCABULARY = Vocabulary(["あいうえお"])
# The encoder of the tiny models, as ConformerEncoder's keyword arguments.
TINY_ENCODER = {
    "feat_in": 16,
    "n_layers": 2,
    "d_model": 32,
    "subsampling": "dw_striding",
    "subsampling_factor": 8,
    "subsampling_conv_channels": 16,
    "self_attention_model": "rel_pos",
    "n_heads": 2,
    "conv_kernel_size": 9,
    "dropout": 0.0,
    "dropout_pre_encoder": 0.0,
    "dropout_emb": 0.0,
    "dropout_att": 0.0,
}


@pytest.fixture(scope="session")
def tokenizer_dir(tmp_path_factory):
    import sentencepiece as spm

    d = tmp_path_factory.mktemp("tok")
    (d / "text.txt").write_text(
        "\n".join(["こんにちは 世界", "今日は いい 天気", "あいうえお かきくけこ"] * 20)
    )
    spm.SentencePieceTrainer.train(
        input=str(d / "text.txt"),
        model_prefix=str(d / "tokenizer"),
        vocab_size=30,
        model_type="bpe",
        character_coverage=1.0,
    )
    pieces = [line.split("\t")[0] for line in (d / "tokenizer.vocab").read_text().splitlines()]
    (d / "vocab.txt").write_text("\n".join(pieces) + "\n")
    return d


def unified_config(tokenizer_dir, *, speaker=True, unified=True):
    """The layout of a released v1.5 config at toy sizes (an LSTM prediction network
    stands in for the released one, which needs a GPU kernel library)."""
    cfg = {
        "sample_rate": 16000,
        "tokenizer": {"dir": str(tokenizer_dir), "type": "bpe"},
        "preprocessor": {
            "_target_": "nemo.collections.asr.modules.AudioToMelSpectrogramPreprocessor",
            "sample_rate": 16000,
            "features": 16,
            "n_fft": 512,
            "window_size": 0.025,
            "window_stride": 0.01,
            "dither": 0.0,
            "normalize": "per_feature",
        },
        "encoder": {"_target_": "nemo.collections.asr.modules.ConformerEncoder", **TINY_ENCODER},
        "decoder": {
            "_target_": "nemo.collections.asr.modules.RNNTDecoder",
            "prednet": {"pred_hidden": 32, "pred_rnn_layers": 1, "dropout": 0.0},
            "blank_as_pad": True,
        },
        "joint": {
            "_target_": "nemo.collections.asr.modules.RNNTJoint",
            "jointnet": {
                "joint_hidden": 32,
                "encoder_hidden": 32,
                "pred_hidden": 32,
                "activation": "relu",
                "dropout": 0.0,
            },
            "num_extra_outputs": len(DURATIONS),
        },
        "model_defaults": {"enc_hidden": 32, "pred_hidden": 32, "joint_hidden": 32},
        "loss": {"loss_name": "tdt", "tdt_kwargs": {"durations": DURATIONS, "sigma": 0.05}},
        "decoding": {
            "strategy": "greedy_batch",
            "model_type": "tdt",
            "durations": DURATIONS,
            "greedy": {"max_symbols": 5, "use_cuda_graph_decoder": False},
        },
        "mode_tags": {"default": "verbatim", "tags": ["intended"]},
        "train_ds": None,
        "validation_ds": None,
    }
    if unified:
        # Chunk 128 spans the test clips: streaming with it is the offline model.
        cfg["unified"] = {
            "left": 6,
            "chunk": 2,
            "right": 1,
            "chunks": [1, 2, 128],
            "rights": [0, 1],
        }
    if speaker:
        cfg["speaker_condition"] = {
            "kind": "film",
            "layers": [0],
            "embedding_dim": TINY_EMBEDDER["embed_dim"],
            "embedder": TINY_EMBEDDER,
        }
    return OmegaConf.create(cfg)


def _tiny(cls, cfg):
    """`cls` built from `cfg` with seed 0, in eval mode, whose decoder emits tokens and
    whose tags and speaker modulation, if it has them, are far from zero."""
    torch.manual_seed(0)
    model = cls(cfg=cfg).eval()
    with torch.no_grad():
        model.joint.joint_net[-1].bias[3] += 1.0  # a token the decoder emits
        if hasattr(model, "mode_tags"):
            model.mode_tags.prednet_term.normal_(0, 5.0)
        if getattr(model, "speaker_embedder", None) is not None:
            for lin in model.speaker_modulation.proj.values():
                lin.weight.normal_(0, 0.5)
                lin.bias.normal_(0, 0.5)
    return model


def tiny_unified_model(tokenizer_dir, **kwargs):
    """A UnifiedTransducerModel (the layout of Haas-ja-v1.5) at toy sizes."""
    from haas_asr.unified import UnifiedTransducerModel

    return _tiny(UnifiedTransducerModel, unified_config(tokenizer_dir, **kwargs))


@pytest.fixture
def model(tokenizer_dir):
    """A fresh tiny_unified_model per test: tests change its mode, dtype and decoder."""
    return tiny_unified_model(tokenizer_dir)


def tiny_modes_model(tokenizer_dir):
    """A model with modes but no streaming window or speaker condition, at toy sizes."""
    from haas_asr.modes import ModeTransducerModel

    return _tiny(ModeTransducerModel, unified_config(tokenizer_dir, speaker=False, unified=False))


def tiny_v10_model(tokenizer_dir):
    """A model like Haas-ja-v1.0 at toy sizes: NeMo's own TDT model class, without modes,
    streaming or a speaker condition (an LSTM prediction network stands in for the
    released one, as in ``unified_config``)."""
    from nemo.collections.asr.models import EncDecRNNTBPEModel

    cfg = unified_config(tokenizer_dir, speaker=False, unified=False)
    del cfg["mode_tags"]
    return _tiny(EncDecRNNTBPEModel, cfg)


def fast_on_cpu(model):
    """haas_asr.fast's transcriber on `model` on the CPU (the scheduling engine alone,
    without the parts ``accelerate`` installs)."""
    from haas_asr.fast import engine

    return engine.FastTranscriber(model)


def unit_voiceprint(seed=0, dim=TINY_EMBEDDER["embed_dim"]):
    """A unit-length voiceprint, by default for the tiny speaker network."""
    g = torch.Generator().manual_seed(seed)
    return torch.nn.functional.normalize(torch.randn(dim, generator=g), dim=0)


@pytest.fixture
def restore_nemo(monkeypatch):
    """Undo the process-wide NeMo patches a test applies (haas_asr.fast), when it ends."""
    from nemo.collections.asr.parts.preprocessing import features
    from nemo.collections.asr.parts.utils import rnnt_utils

    monkeypatch.setattr(features, "normalize_batch", features.normalize_batch)
    monkeypatch.setattr(
        rnnt_utils, "batched_hyps_to_hypotheses", rnnt_utils.batched_hyps_to_hypotheses
    )


def clips(n=3, seed=1):
    """Noise clips of 1.0, 0.75 and 0.56 s at 16 kHz."""
    g = torch.Generator().manual_seed(seed)
    return [(torch.randn(length, generator=g) * 0.1).numpy() for length in (16000, 12000, 9000)][:n]


def hooks(module) -> int:
    """The forward hooks registered anywhere in `module`."""
    return sum(len(m._forward_hooks) + len(m._forward_pre_hooks) for m in module.modules())


@pytest.fixture(scope="session")
def nemo_path() -> Path:
    """The .nemo file the on-device tests compare against; they skip without HAAS_NEMO."""
    path = os.environ.get("HAAS_NEMO")
    if not path or not Path(path).is_file():
        pytest.skip("set HAAS_NEMO to a .nemo file")
    return Path(path)


@pytest.fixture(scope="session")
def nemo_ref(nemo_path):
    """Its plain-PyTorch reference (ondevice.reference), loaded once and never changed."""
    from ondevice.reference import load

    return load(nemo_path)
