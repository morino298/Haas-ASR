"""What the two fast greedy TDT decoders (``tdt`` on CUDA, ``cpu_tdt`` on a CPU) share:
the checks that a model decodes the plain greedy way they implement, the tensors their
derived weights come from, and the cached detokenizer."""

from __future__ import annotations

import torch

from haas_asr.fast._nemo_patches import build_sp_detokenizer, has_sp_detokenizer
from haas_asr.fast._util import prediction_rnn
from haas_asr.modes import decoding_computer


def greedy_params(comp) -> tuple[list[int], int]:
    """``(durations, max_symbols)`` of NeMo's label-looping computer ``comp``;
    ``max_symbols`` 0 means unlimited."""
    durs = [int(d) for d in comp.durations.tolist()]
    max_sym = int(comp.max_symbols) if comp.max_symbols is not None else 0
    return durs, max_sym


def has_foreign_hooks(model) -> bool:
    """Whether the decoder or the joint has a forward hook besides the transcription
    mode's own forward-pre hook on the prediction network (the decoders fold that one
    in)."""
    dec_rnn = prediction_rnn(model)
    mode_hook = getattr(model, "_prednet_hook", None)
    for mod in (*model.decoder.modules(), *model.joint.modules()):
        if mod._forward_hooks:
            return True
        for hook in mod._forward_pre_hooks.values():
            if mod is dec_rnn and mode_hook is not None and hook == mode_hook:
                continue
            return True
    return False


def check_decoding(model) -> str | None:
    """Why ``model``'s decoding strategy is not plain greedy TDT (NeMo's batched
    label-looping computer, nothing extra requested), or None if it is."""
    decoding = getattr(model, "decoding", None)
    comp = decoding_computer(decoding)
    if comp is None or type(comp).__name__ != "GreedyBatchedTDTLabelLoopingComputer":
        return "decoding strategy is not NeMo GreedyBatchedTDTLabelLoopingComputer"
    try:
        has_fusion = comp.has_fusion_models(with_multi_model=False)
    except TypeError:
        has_fusion = bool(getattr(comp, "fusion_models", True))
    if has_fusion:
        return "fusion models enabled"
    if (
        comp.preserve_alignments
        or comp.preserve_frame_confidence
        or comp.include_duration
        or comp.include_duration_confidence
    ):
        return "alignments, confidence, or durations output requested"
    if getattr(decoding, "big_blank_durations", None) or getattr(
        decoding, "compute_hypothesis_token_set", False
    ):
        return "big blanks or token-set tracking enabled"
    durs, _ = greedy_params(comp)
    if not durs or any(d < 0 for d in durs):
        return f"unsupported TDT durations {durs}"
    return None


def check_joint(model) -> str | None:
    """Why ``model``'s decoder and joint are not the plain ``[ReLU, (Dropout), Linear]``
    transducer joint with a SentencePiece tokenizer and no hooks or adapters, or None if
    they are. Call after ``check_decoding``."""
    if model.decoder.is_adapter_available():
        return "decoder has adapters"
    joint = getattr(model, "joint", None)
    if joint is None or joint.is_adapter_available() or joint.log_softmax is True:
        return "joint has adapters or forced log_softmax"
    jnet = getattr(joint, "joint_net", None)
    if (
        jnet is None
        or len(jnet) not in (2, 3)
        or not isinstance(jnet[0], torch.nn.ReLU)
        or not all(isinstance(m, torch.nn.Dropout) for m in jnet[1:-1])
        or not isinstance(jnet[-1], torch.nn.Linear)
    ):
        return "joint_net is not [ReLU, (Dropout), Linear]"
    jlin = jnet[-1]
    durs, _ = greedy_params(decoding_computer(model.decoding))
    v_with_blank = int(model.decoder.blank_idx) + 1
    if v_with_blank + len(durs) != jlin.out_features:
        return (
            f"joint output width {jlin.out_features} != "
            f"vocab+blank ({v_with_blank}) + durations ({len(durs)})"
        )
    if not has_sp_detokenizer(model.decoding):
        return "decoding lacks a compatible SentencePiece tokenizer"
    if has_foreign_hooks(model):
        return "decoder or joint has forward hooks"
    return None


def decoder_sources(model) -> list[tuple]:
    """(module, name) of the embedding, joint and prediction-network norm tensors the
    decoders copy or bake in (see ``weights.Sources``); the KDA layers' own are
    ``kda.layer_sources``."""
    dec = model.decoder
    joint = model.joint
    rnn = dec.prediction["dec_rnn"]
    src: list[tuple] = [
        (dec.prediction["embed"], "weight"),
        (joint.enc, "weight"),
        (joint.enc, "bias"),
        (joint.pred, "weight"),
        (joint.pred, "bias"),
        (joint.joint_net[-1], "weight"),
        (joint.joint_net[-1], "bias"),
    ]
    for norm in rnn.norms:
        src.extend([(norm, "weight"), (norm, "bias")])
    if rnn.final_norm is not None:
        src.extend([(rnn.final_norm, "weight"), (rnn.final_norm, "bias")])
    if hasattr(model, "mode_tags"):
        src.append((model.mode_tags, "prednet_term"))
    return src


class Detokenizer:
    """Token id sequences to stripped texts through the model's decoding object, with the
    batched SentencePiece detokenizer built once per decoding object."""

    def __init__(self):
        self._fn = None
        self._dec = None

    def __call__(self, dec, seqs: list[list[int]]) -> list[str]:
        if self._fn is None or self._dec is not dec:
            self._fn = build_sp_detokenizer(dec)
            self._dec = dec
        return [text.strip() for text in self._fn(seqs)]
