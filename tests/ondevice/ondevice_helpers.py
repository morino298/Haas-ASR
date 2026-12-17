"""Helpers shared by the on-device tests: synthetic audio, running haas-gguf next to the
reference, and a tiny random-weight model (no model file needed). The fixtures that need
the model file (``nemo_path``, ``nemo_ref``) are in tests/conftest.py, as a second
conftest.py here would shadow its ``from conftest import``."""

import io
import os
import subprocess
import tarfile
from pathlib import Path

import numpy as np
import pytest
import torch

RATE = 16000
BIN = os.environ.get("HAAS_GGUF_BIN")
needs_bin = pytest.mark.skipif(
    not (BIN and Path(BIN).is_file()), reason="set HAAS_GGUF_BIN to the built haas-gguf"
)


# Live sessions: phrase configs to compare, bursty noise to split, and stand-ins for a
# runner's offline read and stream session (the C++ helper mirrors them).
LIVE_CONFIGS = [
    {},
    {"pause_seconds": 0.3, "max_seconds": 4.0, "cut_search_seconds": 1.5},
    {"max_seconds": 3.0, "cut_search_seconds": 0.0, "floor_margin_db": 6.0},
    {"silence_rms": 0.02, "min_audio_seconds": 0.4, "floor_seconds": 2.0},
]


def talk(seed: int, seconds: float = 30.0) -> np.ndarray:
    """Bursts of noise at random levels (-75 to -15 dBFS) and lengths."""
    rng = np.random.default_rng(seed)
    pieces, total = [], 0
    while total < seconds * RATE:
        n = int(rng.uniform(0.05, 2.5) * RATE)
        level = 10 ** (rng.uniform(-75, -15) / 20)
        pieces.append(rng.normal(0, level, n).astype(np.float32))
        total += n
    return np.concatenate(pieces)


class StandInStream:
    """A stand-in stream: its text is one letter per 0.5 s of audio decoded."""

    def __init__(self):
        self.size = self.decoded = 0
        self.text = ""

    def push(self, samples):
        self.size += samples.size

    def ready(self):
        return self.size >= self.decoded + 4000

    def step(self):
        self.decoded += 2000
        self.text = "s" * (self.decoded // 8000)
        return True

    def flush(self):
        self.decoded = self.size
        self.text = "s" * (self.decoded // 8000) + "."
        return self.text


def stand_in_read(audio: np.ndarray) -> str:
    """A stand-in offline read: one letter per 0.5 s of audio."""
    return "r" * (audio.size // 8000) + "."


def chirp(seconds: float, seed: int = 0) -> np.ndarray:
    """A chirp plus noise: no speech, but it exercises every stage."""
    t = np.arange(int(seconds * RATE)) / RATE
    noise = 0.05 * np.random.default_rng(seed).standard_normal(t.size)
    return (0.2 * np.sin(2 * np.pi * (200 + 600 * t) * t) + noise).astype(np.float32)


def speech_like(seconds: float, seed: int = 0) -> np.ndarray:
    """Harmonics with a moving pitch plus noise: enough spectral structure for the frontend,
    the encoder and the speaker network, no recorded audio needed."""
    rng = np.random.default_rng(seed)
    t = np.arange(int(seconds * RATE)) / RATE
    pitch = 140 + 40 * np.sin(2 * np.pi * 0.7 * t)
    phase = 2 * np.pi * np.cumsum(pitch) / RATE
    audio = sum(np.sin(k * phase) / k for k in range(1, 12)) * (0.5 + 0.5 * np.sin(3 * t))
    return (0.1 * audio + 0.01 * rng.standard_normal(t.size)).astype(np.float32)


def run_gguf(model, *args, stdin: bytes | None = None) -> subprocess.CompletedProcess:
    """haas-gguf on the model file `model`, with `stdin` as its input if given. stdout
    stays bytes (a transcript may hold control characters that text mode would translate);
    stderr is decoded."""
    cmd = [BIN, "-m", str(model), *map(str, args)]
    out = subprocess.run(cmd, input=stdin, capture_output=True, check=False)
    out.stderr = out.stderr.decode()
    return out


def read_dumps(directory: Path, stem: str) -> dict[str, np.ndarray]:
    """What ``haas-gguf --dump directory`` wrote for the input file named `stem`."""
    names = ("mel", "encoded", "tokens", "logits")
    return {name: np.load(directory / f"{stem}.{name}.npy") for name in names}


def reference_run(ref, audio, mode, voiceprint):
    """The reference's mel, encoder output and token ids for `audio`, and the joint logits
    of every decoding step: what --dump writes."""
    trace = []
    hook = ref.joint_out.register_forward_hook(lambda m, i, o: trace.append(o.detach().clone()))
    try:
        mel = ref.features(audio)
        enc = ref.encode(mel, voiceprint)
        ids = ref.decode(enc, mode)
    finally:
        hook.remove()
    assert trace, "the reference ran no decoding step"
    return mel, enc, ids, torch.stack(trace).numpy()


# A tiny random-weight model with every tensor kind the converters know: two mode tags,
# speaker FiLM (with the kind left to its default), a speaker network, a KDA value size
# that int() truncates, a SentencePiece vocabulary with byte fallback, and joint biases
# that emit several labels per frame. The builders import NeMo and SentencePiece when
# called, so a test module that uses them must skip itself when those are missing.

D, H, J, SPK = 64, 24, 40, 12  # encoder width, prediction network, joint, voiceprint
HEADS, HEAD_DIM, EXPAND_V = 3, 8, 1.4375  # value size int(11.5) = 11; rounding gives 12
N_DURATIONS = 5
MAX_SYMBOLS = 2
TAGS = ["intended", "third"]
CLIP_SECONDS = (0.6, 3.1, 7.3)
CORPUS = [
    "こんにちは、世界。今日は天気がいいですね!",
    "the quick brown fox, jumps over; the lazy dog?",
    "音声認識のテストです。数字は1234、記号は#%&です。",
    "ÆØÅ café naïve — “quoted” ‘text’ ¿qué? ¡sí!",
]


def tokenizer() -> bytes:
    """A serialized SentencePiece BPE model with byte fallback, trained on CORPUS."""
    import sentencepiece as spm

    buf = io.BytesIO()
    spm.SentencePieceTrainer.train(
        sentence_iterator=iter(CORPUS * 20),
        model_writer=buf,
        vocab_size=420,
        model_type="bpe",
        character_coverage=0.98,
        byte_fallback=True,
        hard_vocab_limit=False,
        minloglevel=2,
    )
    return buf.getvalue()


def config(vocab_size: int):
    """The NeMo config of the tiny model: two mode tags, unified streaming and speaker FiLM."""
    from omegaconf import OmegaConf

    return OmegaConf.create(
        {
            "preprocessor": {
                "sample_rate": RATE,
                "normalize": "per_feature",
                "window_size": 0.025,
                "window_stride": 0.01,
                "window": "hann",
                "features": 32,
                "n_fft": 512,
                "log": True,
                "frame_splicing": 1,
                "dither": 0.0,
                "pad_to": 16,
            },
            "encoder": {
                "feat_in": 32,
                "feat_out": -1,
                "n_layers": 2,
                "d_model": D,
                "subsampling": "dw_striding",
                "subsampling_factor": 8,
                "subsampling_conv_channels": 32,
                "causal_downsampling": False,
                "ff_expansion_factor": 4,
                "self_attention_model": "rel_pos",
                "n_heads": 4,
                "att_context_size": [-1, -1],
                "xscaling": True,
                "untie_biases": True,
                "pos_emb_max_len": 5000,
                "conv_kernel_size": 9,
                "conv_norm_type": "batch_norm",
                "dropout": 0.0,
                "dropout_pre_encoder": 0.0,
                "dropout_emb": 0.0,
                "dropout_att": 0.0,
            },
            "decoder": {
                "vocab_size": vocab_size,
                "blank_as_pad": True,
                "prednet": {
                    "pred_hidden": H,
                    "pred_rnn_layers": 2,
                    "kda_num_heads": HEADS,
                    "kda_head_dim": HEAD_DIM,
                    "kda_expand_v": EXPAND_V,
                    "kda_conv_size": 3,
                    "kda_final_norm": True,
                },
            },
            "joint": {
                "num_extra_outputs": N_DURATIONS,
                "jointnet": {
                    "encoder_hidden": D,
                    "pred_hidden": H,
                    "joint_hidden": J,
                    "activation": "relu",
                    "dropout": 0.0,
                },
            },
            "decoding": {
                "durations": list(range(N_DURATIONS)),
                "greedy": {"max_symbols": MAX_SYMBOLS},
            },
            "tokenizer": {"model_path": "nemo:tokenizer.model"},
            "mode_tags": {"default": "verbatim", "tags": TAGS},
            "unified": {
                "left": 8,
                "chunk": 2,
                "right": 2,
                "chunks": [1, 2, 4],
                "rights": [0, 2, 4],
            },
            # No "kind": FiLM is the default, as in haas_asr.
            "speaker_condition": {"layers": [0], "embedding_dim": SPK, "embedder": {"dim": SPK}},
        }
    )


def weights(cfg, vocab_size: int) -> dict[str, torch.Tensor]:
    """Random weights for `cfg`, shaped so that greedy decoding emits long label sequences."""
    from nemo.collections.asr.modules import AudioToMelSpectrogramPreprocessor, ConformerEncoder
    from omegaconf import OmegaConf

    from ondevice.reference.kda import KDAShape, PredictionNetwork

    torch.manual_seed(0)
    gen = torch.Generator().manual_seed(1)

    def rnd(*shape, scale):
        return torch.randn(*shape, generator=gen) * scale

    sd = {}
    pre = AudioToMelSpectrogramPreprocessor(**OmegaConf.to_container(cfg.preprocessor))
    sd |= {f"preprocessor.{k}": v for k, v in pre.state_dict().items()}
    enc = ConformerEncoder(**OmegaConf.to_container(cfg.encoder))
    with torch.no_grad():
        for m in enc.modules():
            if isinstance(m, torch.nn.BatchNorm1d):  # non-trivial statistics to fold
                m.running_mean.normal_(0, 0.3)
                m.running_var.uniform_(0.5, 2.0)
                m.weight.normal_(1, 0.2)
                m.bias.normal_(0, 0.2)
    sd |= {f"encoder.{k}": v for k, v in enc.state_dict().items()}

    net = PredictionNetwork(vocab_size + 1, KDAShape(H, HEADS, HEAD_DIM, EXPAND_V, 3), 2, True)
    with torch.no_grad():
        for p in net.parameters():
            p.copy_(rnd(*p.shape, scale=0.3))
        for layer in net.layers:
            layer.A_log.uniform_(0, 2.5)
        net.embed.weight[vocab_size].zero_()  # blank is the padding index
    for k, v in net.state_dict().items():
        sd["decoder.prediction." + (k if k.startswith("embed") else "dec_rnn." + k)] = v

    v, n_out = vocab_size, vocab_size + 1 + N_DURATIONS
    sd |= {
        "joint.enc.weight": rnd(J, D, scale=0.3),
        "joint.enc.bias": rnd(J, scale=0.3),
        "joint.pred.weight": rnd(J, H, scale=1.5),  # the label history matters
        "joint.pred.bias": rnd(J, scale=0.3),
        "joint.joint_net.2.weight": rnd(n_out, J, scale=0.15),
        "joint.joint_net.2.bias": rnd(n_out, scale=0.3),
        "mode_tags.prednet_term": rnd(len(TAGS), H, scale=1.0),
        "speaker_modulation.proj.0.weight": rnd(2 * D, SPK, scale=0.2),
        "speaker_modulation.proj.0.bias": rnd(2 * D, scale=0.1),
        "speaker_embedder.net.stem.weight": rnd(4, 1, 3, 3, scale=1.0),
    }
    # Shape the joint's output so greedy decoding emits about one label per frame, with a
    # blank now and then and often duration 0 (several labels at one frame). Token rows
    # are zero-mean (the hidden units are ReLU outputs, so a row's mean would favour it),
    # blank's logit is its bias alone, and the duration biases were calibrated on clip 2
    # (test_gguf_tiny_model.py checks the result).
    w, b = sd["joint.joint_net.2.weight"], sd["joint.joint_net.2.bias"]
    w[:v] -= w[:v].mean(1, keepdim=True)
    w[v] = 0.0
    w[v + 1 :] *= 0.4
    b[v] = 3.7
    b[v + 1 :] = torch.tensor([-1.21, 0.471, -0.314, -1.019, -1.851])
    return sd


def write_nemo(path: Path, cfg, sd: dict, tok: bytes) -> Path:
    """Pack the config, weights and tokenizer into a .nemo archive at `path`."""
    from omegaconf import OmegaConf

    from ondevice.reference.nemo_file import WEIGHTS_SUFFIX

    with tarfile.open(path, "w") as tar:

        def add(name: str, data: bytes) -> None:
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))

        add("./model_config.yaml", OmegaConf.to_yaml(cfg).encode())
        buf = io.BytesIO()
        torch.save(sd, buf)
        add(f"./model_weights{WEIGHTS_SUFFIX}", buf.getvalue())
        add("./tokenizer.model", tok)
    return path
