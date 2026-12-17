"""What the converters share: the files every converted model directory holds besides
its models (``write_assets``), the model's speaker network (``speaker_network``), and
the decoder as traceable modules.

Every runtime can compute the decoder from ``decoder.bin`` (``ondevice.common.decoder``).
A converter that also writes it as graphs (ONNX does, for runtimes that only run graphs)
traces these two functions (they wrap a reference model's modules,
``ondevice.reference``, so an exported graph computes the reference's math):

``StepExport``: the prediction network after a label, then the joint at the next frame:

    label              [1]       int32, the label just emitted (the blank at the start)
    decoder_state      [1, S]    the prediction network's state (zeros at the start)
    mode               [1]       int32, the mode's index, the default first (v1.5: 0
                                 verbatim, 1 intended)
    encoded_projected  [1, 640]  the encoder's ``encoded_projected`` at the next frame
    ->
    decoder_projected  [1, 640]  the joint's prediction term after `label`
    next_decoder_state [1, S]
    token              [1]       int32, the joint's argmax over vocabulary + blank
    duration           [1]       int32, the argmax over the duration outputs (an index)
    label_logits       [1, V+1]  the joint's raw scores over vocabulary + blank, for
                                 decoding with a custom vocabulary (boosting adds to them)

``JointExport``: the joint at another frame with the same prediction term:

    encoded_projected, decoder_projected [1, 640] -> token, duration, label_logits

Greedy TDT decoding calls the step once per emitted label and the joint only for the
frames it visits between labels.

State layout: one flat float32 vector, per layer in order

    conv_q  [key_dim, conv_size]                the short-convolution caches: the last
    conv_k  [key_dim, conv_size]                conv_size inputs of each projection,
    conv_v  [value_dim, conv_size]              oldest first
    memory  [num_heads, head_dim, head_v_dim]   the recurrent memory S, key-first

each row-major. For the released geometry (2 layers, 5 heads of 64, conv 4) S is
2 x (1,280 + 1,280 + 1,280 + 20,480) = 48,640.

Modes: the mode's vector m (zero for the default mode, learned for the others) is
added to the label embedding at every step, the start step included. A model without
modes has only mode 0.

The files of a model directory written here (``write_assets``): ``config.json``,
``vocab.json``, ``tokenizer.json``, ``decoder.bin`` and the frontend's
``mel_window.f32`` and ``mel_filterbank.f32``.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import nn

from ondevice.common.decoder import save_decoder_weights
from ondevice.common.runtime import FORMAT_VERSION, MelConfig, MelFrontend
from ondevice.common.tokenizer import tokenizer_json

# NeMo's constant added to the standard deviation in per-feature normalisation.
STD_EPS = 1e-5


# ---------------------------------------------------------------------------- decoder
@dataclass(frozen=True)
class StateLayout:
    num_layers: int
    key_dim: int
    value_dim: int
    conv_size: int
    num_heads: int
    head_dim: int
    head_v_dim: int

    @classmethod
    def of(cls, prednet) -> StateLayout:
        s = prednet.layers[0].shape
        return cls(
            len(prednet.layers),
            s.key_dim,
            s.value_dim,
            s.conv_size,
            s.num_heads,
            s.head_dim,
            s.head_v_dim,
        )

    @property
    def shapes(self) -> list[tuple[int, ...]]:
        """One layer's tensors, in the reference's order (conv_q, conv_k, conv_v, memory)."""
        return [
            (self.key_dim, self.conv_size),
            (self.key_dim, self.conv_size),
            (self.value_dim, self.conv_size),
            (self.num_heads, self.head_dim, self.head_v_dim),
        ]

    @property
    def sizes(self) -> list[int]:
        return [int(torch.Size(s).numel()) for s in self.shapes]

    @property
    def size(self) -> int:
        return self.num_layers * sum(self.sizes)

    def unpack(self, flat: torch.Tensor) -> tuple:
        """[S] -> the reference's state (a tuple of tensors per layer)."""
        parts = torch.split(flat, self.sizes * self.num_layers)
        tensors = [p.reshape(s) for p, s in zip(parts, self.shapes * self.num_layers, strict=True)]
        n = len(self.shapes)
        return tuple(tuple(tensors[i : i + n]) for i in range(0, len(tensors), n))

    def pack(self, state: tuple) -> torch.Tensor:
        """The reference's state -> [S]."""
        return torch.cat([t.reshape(-1) for layer in state for t in layer])


def mode_table(ref) -> torch.Tensor:
    """[n_modes, pred_hidden]: each mode's vector, the default mode's (zeros) first."""
    zero = torch.zeros(1, ref.prednet.embed.embedding_dim)
    return zero if ref.mode_term is None else torch.cat([zero, ref.mode_term])


class JointExport(nn.Module):
    """encoded_projected, decoder_projected [1, H] -> token [1], duration [1],
    label_logits [1, V + 1]."""

    def __init__(self, ref):
        super().__init__()
        self.out = ref.joint_out
        self.num_labels = ref.blank_id + 1

    def forward(self, encoded_projected, decoder_projected):
        logits = self.out(torch.relu(encoded_projected + decoder_projected))
        labels = logits[:, : self.num_labels]
        token = labels.argmax(-1).int()
        duration = logits[:, self.num_labels :].argmax(-1).int()
        return token, duration, labels


class StepExport(nn.Module):
    """label, decoder_state, mode, encoded_projected -> decoder_projected,
    next_decoder_state, token, duration, label_logits (see the module docstring)."""

    def __init__(self, ref):
        super().__init__()
        self.net = ref.prednet
        self.project = ref.joint_pred
        self.joint = JointExport(ref)
        self.register_buffer("modes", mode_table(ref))
        self.layout = StateLayout.of(ref.prednet)

    def forward(self, label, state, mode, encoded_projected):
        x = self.net.embed.weight[label[0]] + self.modes[mode[0]]
        g, new_state = self.net.step(x, self.layout.unpack(state[0]))
        decoder_projected = self.project(g)[None]
        token, duration, labels = self.joint(encoded_projected, decoder_projected)
        return decoder_projected, self.layout.pack(new_state)[None], token, duration, labels


# ---------------------------------------------------------------------------- assets
def frontend_of(ref) -> MelFrontend:
    """The reference preprocessor's frontend, after checking it is the one
    ``ondevice.common.runtime.MelFrontend`` implements."""
    featurizer = ref.preprocessor.featurizer
    expected = {
        "normalize": "per_feature",
        "log": True,
        "log_zero_guard_type": "add",
        "mag_power": 2.0,
        "frame_splicing": 1,
        "exact_pad": False,
    }
    differs = {
        k: getattr(featurizer, k) for k, v in expected.items() if getattr(featurizer, k) != v
    }
    if differs:
        raise ValueError(f"preprocessor settings this frontend does not implement: {differs}")
    mel = MelConfig(
        n_fft=int(featurizer.n_fft),
        hop=int(featurizer.hop_length),
        preemph=float(featurizer.preemph),
        log_guard=float(featurizer.log_zero_guard_value),
        std_eps=STD_EPS,
        n_mels=int(featurizer.nfilt),
    )
    return MelFrontend.from_arrays(
        featurizer.window.float().numpy(), featurizer.fb.float().numpy()[0], mel
    )


def speaker_network(ref):
    """``(SpeakerEmbedder, (min_seconds, max_seconds))`` of a reference model
    (``ondevice.reference``) with a speaker network; None without one, or, with a message,
    when haas_asr's speaker code is not installed."""
    weights = getattr(ref, "speaker_embedder_weights", None)
    if not weights:
        return None
    try:
        import haas_asr.speaker as code
    except ImportError:
        print(
            "skipped the speaker network: its code, haas_asr.speaker, is not installed (a "
            "haas_asr with speaker conditioning provides it); the encoder still takes "
            "voiceprints computed elsewhere"
        )
        return None
    from omegaconf import OmegaConf

    spec = OmegaConf.to_container(ref.config.speaker_condition.embedder, resolve=True)
    embedder = code.SpeakerEmbedder(spec)
    missing, unexpected = embedder.load_state_dict(weights, strict=False)
    if missing or unexpected:
        raise ValueError(f"speaker network: missing {missing}, unexpected {unexpected}")
    if embedder.dim != ref.speaker_dim:
        raise ValueError(
            f"the speaker network gives {embedder.dim}-d voiceprints, the encoder takes "
            f"{ref.speaker_dim}"
        )
    return embedder.eval(), (code.MIN_ENROLLMENT_SECONDS, code.MAX_ENROLLMENT_SECONDS)


def streaming_config(ref) -> dict | None:
    """The model's streaming settings for config.json (in encoder frames), or None for a
    model without streaming."""
    unified = ref.config.get("unified")
    if unified is None:
        return None
    chunk = int(unified.chunk)
    right = int(unified.right)
    return {
        "left": int(unified.left),
        "chunk": chunk,
        "right": right,
        "chunks": [int(c) for c in (unified.get("chunks") or [chunk])],
        "rights": [int(r) for r in (unified.get("rights") or [right])],
        "conv_right_pad": int(ref.encoder.layers[0].conv.depthwise_conv._right_padding),
    }


def model_config(
    ref,
    name: str,
    precision: str,
    mel: MelConfig,
    enrollment_seconds: tuple[float, float] | None = None,
    streaming: dict | None = None,
    windows: list[int] | None = None,
) -> dict:
    """config.json. `enrollment_seconds` (shortest and longest enrollment) is set when
    the directory holds the speaker network; `windows` (mel frames) when the encoder
    takes fixed windows."""
    config = {
        "format": FORMAT_VERSION,
        "model": name,
        "precision": precision,
        "sample_rate": int(ref.config.preprocessor.sample_rate),
        "mel": mel.to_dict(),
        "subsampling": int(ref.config.encoder.subsampling_factor),
        "windows": windows,
        "encoder_dim": int(ref.config.encoder.d_model),
        "joint_dim": int(ref.joint_out.in_features),
        "blank_id": int(ref.blank_id),
        "durations": list(ref.durations),
        "max_symbols": None if ref.max_symbols is None else int(ref.max_symbols),
        "state_size": StateLayout.of(ref.prednet).size,
        "modes": list(ref.modes),
        "speaker_embedding_dim": ref.speaker_dim,
        "enrollment_seconds": None if enrollment_seconds is None else list(enrollment_seconds),
        "streaming": streaming,
        "punctuation": sorted(ref.punctuation),
    }
    if windows is None:
        del config["windows"]
    return config


def write_assets(
    ref,
    out: Path,
    name: str,
    precision: str,
    enrollment_seconds: tuple[float, float] | None = None,
    streaming: dict | None = None,
    windows: list[int] | None = None,
) -> None:
    """Write a model directory's files besides its models (see the module docstring)."""
    frontend = frontend_of(ref)
    frontend.save(out)
    save_decoder_weights(ref, out / "decoder.bin")
    config = model_config(
        ref, name, precision, frontend.config, enrollment_seconds, streaming, windows
    )
    text = json.dumps(config, indent=1, ensure_ascii=False) + "\n"
    (out / "config.json").write_text(text, encoding="utf-8")
    text = json.dumps(ref.vocab, ensure_ascii=False) + "\n"
    (out / "vocab.json").write_text(text, encoding="utf-8")
    try:
        tokenizer = tokenizer_json(ref.sp.serialized_model_proto())
    except ValueError as error:  # custom vocabularies are optional: the rest still works
        print(f"skipping tokenizer.json (no custom vocabularies): {error}", flush=True)
    else:
        text = json.dumps(tokenizer, ensure_ascii=False) + "\n"
        (out / "tokenizer.json").write_text(text, encoding="utf-8")
