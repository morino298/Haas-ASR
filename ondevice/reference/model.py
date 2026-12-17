"""A plain fp32 CPU reference of the whole Haas inference, read from a ``.nemo`` file.

NeMo's own preprocessor and Conformer encoder modules are built from the file's config
(they run anywhere); the KDA prediction network is ``kda.py``'s recurrent step, and the
joint and greedy TDT decoding are written out here. It also covers models with modes
and speaker conditioning:

* modes (``mode_tags`` in the config; parameter ``mode_tags.prednet_term`` [n, H], the
  learned mode vectors): the mode's vector m (zero for the default mode, else its learned
  row) is added to the prediction network's input at every step, the start step included;
* speaker conditioning (``speaker_condition: {kind: film, layers: [0], ...}``, parameters
  ``speaker_modulation.proj.0.{weight,bias}``): FiLM on the input of encoder block 0
  (after the subsampling and the positional encoding's x-scaling),
  ``x + x * gamma + beta`` with ``gamma, beta = split(W e + b)``, in fp32, for a voiceprint
  e of unit length. As in ``haas_asr``, e is used as given and refused unless its norm is
  1 within 1e-3. Without a voiceprint the encoder is the plain encoder. The speaker
  network that computes voiceprints (``speaker_embedder.*``, ReDimNet2) is not part of
  this reference: its weights are kept aside in ``RefModel.speaker_embedder_weights``.

Shapes: audio [samples] float32 at 16 kHz; mel [n_mels, frames]; encoder output
[frames / 8, d_model]; prediction network output g [pred_hidden]; joint logits
[vocab + 1 + n_durations] (raw, before any log-softmax).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import sentencepiece as spm
import torch
from omegaconf import DictConfig, OmegaConf
from torch import nn

from ondevice.common.runtime import check_voiceprint

from .kda import KDAShape, LayerState, PredictionNetwork
from .nemo_file import NemoFile, read_nemo, take, take_suffix
from .tdt import greedy_tdt

SPEAKER_EMBEDDER = "speaker_embedder."
FILM_WEIGHT = "speaker_modulation.proj.0.weight"
FILM_BIAS = "speaker_modulation.proj.0.bias"
MODE_TERM = "mode_tags.prednet_term"

PredState = tuple[LayerState, ...]


def _kwargs(section: DictConfig) -> dict:
    return {
        k: v for k, v in OmegaConf.to_container(section, resolve=True).items() if k != "_target_"
    }


def _load(module: nn.Module, weights: dict[str, torch.Tensor], name: str) -> None:
    missing, unexpected = module.load_state_dict(weights, strict=False)
    if missing or unexpected:
        raise ValueError(f"{name}: missing {missing}, unexpected {unexpected}")


def config_max_symbols(cfg: DictConfig) -> int | None:
    """NeMo's limit on labels emitted at one frame, read as NeMo reads it
    (``greedy.max_symbols or greedy.max_symbols_per_step``); None means no limit (also for
    0)."""
    greedy = cfg.decoding.get("greedy") or {}
    value = greedy.get("max_symbols") or greedy.get("max_symbols_per_step")
    return int(value) if value else None


def take_mode_tags(
    cfg: DictConfig, weights: dict
) -> tuple[str | None, list[str], torch.Tensor | None]:
    """(default mode, the modes with a learned vector, prednet_term [n, pred_hidden]) of a
    model with modes, or (None, [], None); the term is removed from `weights`."""
    term = take_suffix(weights, MODE_TERM)
    modes = cfg.get("mode_tags")
    if modes is None:
        if term is not None:
            raise ValueError(f"{MODE_TERM} is present but the config has no mode_tags")
        return None, [], None
    tags = [str(t) for t in modes.tags]
    if term is None or tuple(term.shape) != (len(tags), int(cfg.decoder.prednet.pred_hidden)):
        raise ValueError(f"{MODE_TERM} missing or not [n_tags, pred_hidden]")
    return str(modes.default), tags, term.float()


def take_speaker_embedder(weights: dict) -> dict[str, torch.Tensor]:
    """The speaker network's parameters (``speaker_embedder.*``, prefix stripped), removed
    from `weights`; empty for a model without one."""
    return take(weights, SPEAKER_EMBEDDER)


def take_speaker_film(cfg: DictConfig, weights: dict):
    """(embedding_dim, weight [2 * d_model, dim], bias [2 * d_model]) of a model with speaker
    conditioning, or (None, None, None); the parameters are removed from `weights`."""
    weight, bias = take_suffix(weights, FILM_WEIGHT), take_suffix(weights, FILM_BIAS)
    cond = cfg.get("speaker_condition")
    if cond is None:
        if weight is not None or bias is not None:
            raise ValueError("FiLM parameters are present but the config has no speaker_condition")
        return None, None, None
    if str(cond.get("kind", "film")) != "film" or list(cond.layers) != [0]:
        raise ValueError(f"only FiLM on encoder layer 0 is supported, got {cond}")
    dim, d_model = int(cond.embedding_dim), int(cfg.encoder.d_model)
    if weight is None or bias is None or tuple(weight.shape) != (2 * d_model, dim):
        raise ValueError(f"{FILM_WEIGHT} missing or not [2 * d_model, embedding_dim]")
    return dim, weight.float(), bias.float()


class RefModel:
    """See the module docstring. Build with ``load(path)``."""

    def __init__(self, nemo: NemoFile):
        # Slow imports, only when building.
        from nemo.collections.asr.modules import (
            AudioToMelSpectrogramPreprocessor,
            ConformerEncoder,
        )
        from nemo.collections.asr.parts.utils.tokenizer_utils import (
            extract_punctuation_from_vocab,
        )

        cfg = nemo.config
        self.config = cfg
        weights = dict(nemo.state_dict)

        self.preprocessor = AudioToMelSpectrogramPreprocessor(**_kwargs(cfg.preprocessor)).eval()
        _load(self.preprocessor, take(weights, "preprocessor."), "preprocessor")
        self.encoder = ConformerEncoder(**_kwargs(cfg.encoder)).eval()
        _load(self.encoder, take(weights, "encoder."), "encoder")

        self.sp = spm.SentencePieceProcessor(model_proto=nemo.tokenizer_model)
        self.vocab = [self.sp.id_to_piece(i) for i in range(self.sp.get_piece_size())]
        if "labels" in cfg and list(cfg.labels) != self.vocab:
            raise ValueError("config labels differ from the SentencePiece model's pieces")
        # NeMo's BPE decoding removes a space before these (see detokenize).
        self.punctuation = extract_punctuation_from_vocab(self.vocab)
        self.blank_id = len(self.vocab)
        self.durations = [int(d) for d in cfg.decoding.durations]
        self.max_symbols = config_max_symbols(cfg)

        self.prednet = self._build_prednet(cfg, take(weights, "decoder.prediction."))
        self._build_joint(cfg, take(weights, "joint."))
        self.default_mode, self.mode_tags, self.mode_term = take_mode_tags(cfg, weights)
        self.speaker_dim, self.film_weight, self.film_bias = take_speaker_film(cfg, weights)
        self.speaker_embedder_weights = take_speaker_embedder(weights)
        if weights:
            raise ValueError(f"parameters this reference does not know: {sorted(weights)}")

        self._film: tuple[torch.Tensor, torch.Tensor] | None = None
        self.encoder.layers[0].register_forward_pre_hook(self._film_hook, with_kwargs=True)

    # ------------------------------------------------------------------ building
    def _build_prednet(self, cfg: DictConfig, weights: dict) -> PredictionNetwork:
        p = cfg.decoder.prednet
        if cfg.decoder.get("normalization_mode") or not cfg.decoder.get("blank_as_pad", True):
            raise ValueError("expected blank_as_pad and no normalization_mode")
        shape = KDAShape(
            hidden=int(p.pred_hidden),
            num_heads=int(p.kda_num_heads),
            head_dim=int(p.kda_head_dim),
            expand_v=float(p.kda_expand_v),
            conv_size=int(p.kda_conv_size),
        )
        net = PredictionNetwork(
            self.blank_id + 1, shape, int(p.pred_rnn_layers), bool(p.kda_final_norm)
        ).eval()
        renamed = {k.removeprefix("dec_rnn."): v for k, v in weights.items()}
        _load(net, renamed, "decoder.prediction")
        return net

    def _build_joint(self, cfg: DictConfig, weights: dict) -> None:
        j = cfg.joint.jointnet
        if str(j.activation).lower() != "relu":
            raise ValueError(f"joint activation {j.activation} is not supported")
        self.joint_enc = nn.Linear(int(j.encoder_hidden), int(j.joint_hidden))
        self.joint_pred = nn.Linear(int(j.pred_hidden), int(j.joint_hidden))
        n_out = self.blank_id + 1 + len(self.durations)
        self.joint_out = nn.Linear(int(j.joint_hidden), n_out)
        _load(self.joint_enc, take(weights, "enc."), "joint.enc")
        _load(self.joint_pred, take(weights, "pred."), "joint.pred")
        _load(self.joint_out, take(weights, "joint_net.2."), "joint.joint_net.2")
        if weights:
            raise ValueError(f"unknown joint parameters: {sorted(weights)}")

    # ------------------------------------------------------------------ modes
    @property
    def modes(self) -> list[str]:
        """Mode names, the default first; empty for a model without modes."""
        return [self.default_mode, *self.mode_tags] if self.default_mode else []

    def mode_vector(self, mode: str | None) -> torch.Tensor:
        """The term added to the prediction network input (zeros for the default mode)."""
        zero = torch.zeros(self.prednet.embed.embedding_dim)
        if mode is None or mode == self.default_mode:
            return zero
        if mode not in self.mode_tags:
            raise ValueError(f"unknown mode {mode!r}; this model's modes are {self.modes}")
        return self.mode_term[self.mode_tags.index(mode)]

    # ------------------------------------------------------------------ speaker
    def film(self, speaker_embedding) -> tuple[torch.Tensor, torch.Tensor]:
        """(gamma, beta), each [d_model], for a unit-length voiceprint (used as given)."""
        dim = None if self.film_weight is None else self.speaker_dim
        e = torch.from_numpy(check_voiceprint(speaker_embedding, dim).copy())
        gamma, beta = (self.film_weight @ e + self.film_bias).chunk(2)
        return gamma, beta

    def _film_hook(self, module, args, kwargs):
        if self._film is None:
            return None
        gamma, beta = self._film
        x = kwargs["x"]
        kwargs["x"] = x + x * gamma + beta
        return args, kwargs

    # ------------------------------------------------------------------ inference
    @torch.no_grad()
    def features(self, audio) -> torch.Tensor:
        """Log-mel features [n_mels, frames] of mono float32 16 kHz audio."""
        x = torch.as_tensor(np.asarray(audio, dtype=np.float32)).reshape(1, -1)
        mel, length = self.preprocessor(input_signal=x, length=torch.tensor([x.shape[1]]))
        return mel[0, :, : int(length[0])]

    @torch.no_grad()
    def encode(self, mel, speaker_embedding=None) -> torch.Tensor:
        """Encoder output [frames, d_model] of mel features [n_mels, frames]."""
        mel = torch.as_tensor(mel, dtype=torch.float32)
        frames = mel.shape[1]
        # Pad like NeMo's preprocessor does (pad_to); the encoder masks the padding.
        pad_to = int(self.preprocessor.featurizer.pad_to)
        if pad_to > 0 and frames % pad_to:
            mel = torch.nn.functional.pad(mel, (0, pad_to - frames % pad_to))
        self._film = self.film(speaker_embedding) if speaker_embedding is not None else None
        try:
            out, length = self.encoder(audio_signal=mel[None], length=torch.tensor([frames]))
        finally:
            self._film = None
        return out[0, :, : int(length[0])].T.contiguous()

    def initial_state(self) -> PredState:
        """The prediction network's state before the start step."""
        return self.prednet.initial_state()

    @torch.no_grad()
    def prednet_step(self, token: int, state: PredState, mode: str | None = None):
        """(g, new_state) after `token`; the start step feeds the blank id."""
        x = self.prednet.embed.weight[token] + self.mode_vector(mode)
        return self.prednet.step(x, state)

    @torch.no_grad()
    def joint(self, enc_t: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
        """Joint logits for one encoder frame [d_model] and prediction output [pred_hidden]."""
        return self.joint_out(torch.relu(self.joint_enc(enc_t) + self.joint_pred(g)))

    @torch.no_grad()
    def decode(self, enc: torch.Tensor, mode: str | None = None) -> list[int]:
        """Greedy TDT token ids for an encoder output [frames, d_model]."""
        # Projections done once per frame / per label, as NeMo does.
        f = self.joint_enc(enc)
        mode_vec = self.mode_vector(mode)

        def predict(label: int, state: PredState):
            g, state = self.prednet.step(self.prednet.embed.weight[label] + mode_vec, state)
            return self.joint_pred(g), state

        def joint(t: int, p: torch.Tensor) -> torch.Tensor:
            return self.joint_out(torch.relu(f[t] + p))

        return greedy_tdt(
            enc.shape[0],
            joint,
            predict,
            predict(self.blank_id, self.initial_state()),
            blank_id=self.blank_id,
            durations=self.durations,
            max_symbols=self.max_symbols,
        )

    def detokenize(self, ids: list[int]) -> str:
        """Text as NeMo writes it: SentencePiece decoding, no space before punctuation, stripped."""
        text = self.sp.decode_pieces([self.vocab[i] for i in ids])
        chars = list(text)
        kept = [
            c
            for i, c in enumerate(chars)
            if not (c.isspace() and i + 1 < len(chars) and chars[i + 1] in self.punctuation)
        ]
        return "".join(kept).strip()

    def transcribe(self, audio, mode: str | None = None, speaker_embedding=None) -> str:
        enc = self.encode(self.features(audio), speaker_embedding)
        return self.detokenize(self.decode(enc, mode))


def load(nemo_path: str | Path) -> RefModel:
    """Build the reference from a ``.nemo`` file."""
    return RefModel(read_nemo(nemo_path))
