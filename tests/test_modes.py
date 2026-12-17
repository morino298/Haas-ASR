import copy
import types

import pytest
import torch
from nemo.collections.asr.modules import RNNTDecoder, RNNTJoint
from nemo.collections.asr.parts.submodules.transducer_decoding.tdt_label_looping import (
    GreedyBatchedTDTLabelLoopingComputer,
)
from omegaconf import OmegaConf
from torch import nn

import haas_asr
from haas_asr.modes import ModeTransducerModel, use_mode


def _toy(pred=8):
    """A toy TDT decoder and joint, and NeMo's label-looping decoder over them (CPU)."""
    torch.manual_seed(0)
    vocab, durations, enc_dim = 12, [0, 1, 2, 3, 4], 8
    decoder = RNNTDecoder(prednet={"pred_hidden": pred, "pred_rnn_layers": 1}, vocab_size=vocab)
    joint = RNNTJoint(
        jointnet={
            "encoder_hidden": enc_dim,
            "pred_hidden": pred,
            "joint_hidden": 16,
            "activation": "relu",
        },
        num_classes=vocab,
        num_extra_outputs=len(durations),
    )
    computer = GreedyBatchedTDTLabelLoopingComputer(
        decoder=decoder.eval(),
        joint=joint.eval(),
        blank_index=vocab,
        durations=durations,
        max_symbols_per_step=5,
        allow_cuda_graphs=False,
    )
    return decoder, joint, computer, enc_dim


def _decode_on(computer, path, enc, lens):
    """``plain``: NeMo's torch path. ``state``: the path CUDA graphs replay (one state
    reused across batches), run without capturing. Labels and exact scores per row."""
    if path == "state":
        computer.cuda_graphs_mode = computer.CudaGraphsMode.NO_GRAPHS
        hyps, *_ = computer.cuda_graphs_impl(encoder_output=enc, encoder_output_length=lens)
    else:
        hyps, *_ = computer.torch_impl(encoder_output=enc, encoder_output_length=lens)
    return [
        (hyps.transcript[i, : hyps.current_lengths[i]].tolist(), float(hyps.scores[i]))
        for i in range(enc.shape[0])  # the state path returns its captured batch
    ]


class _Decoding:
    """Stands in for NeMo's decoding object (no closures, so a deepcopy follows it)."""

    def __init__(self, model, computer):
        self.model = model
        self.decoding = types.SimpleNamespace(decoding_computer=computer)

    def rnnt_decoder_predictions_tensor(self, enc, lens):  # inside the mode wrapper
        self.model.folded.append(self.model._fold_active)
        return _decode_on(self.decoding.decoding_computer, self.model.path, enc, lens)


def _model(tags=("intended",), scale=10.0):
    """A ModeTransducerModel around the toy decoder, set up by the class's own code,
    without the encoder and the rest of a full NeMo model."""
    decoder, joint, computer, enc_dim = _toy()
    model = ModeTransducerModel.__new__(ModeTransducerModel)
    nn.Module.__init__(model)
    model.decoder = decoder
    model.path, model.folded = "plain", []
    model.decoding = _Decoding(model, computer)
    model._setup_modes("verbatim", list(tags), decoder.pred_hidden)
    with torch.no_grad():
        model.mode_tags.prednet_term.normal_(0, scale)  # tags that dominate a toy model
    resets = []
    reset = computer.reset_cuda_graphs_state

    def counted_reset():
        resets.append(1)
        reset()

    computer.reset_cuda_graphs_state = counted_reset
    return model, computer, enc_dim, resets


def _decode(model, path, mode, enc, lens):
    model.path = path
    model.set_mode(mode)
    return model.decoding.rnnt_decoder_predictions_tensor(enc, lens)


def _rounded(hyps):  # NeMo's two paths batch differently: scores agree to rounding
    return [(labels, round(score, 4)) for labels, score in hyps]


def test_modes_are_named_by_the_config_and_checked():
    model, *_ = _model()
    assert model.modes == ["verbatim", "intended"] and model.mode == "verbatim"
    model.set_mode("intended")
    assert model.mode == "intended"
    with pytest.raises(ValueError, match="unknown mode"):
        model.set_mode("nonexistent")


@pytest.mark.parametrize(
    ("mode_tags", "match"),
    [
        (None, "needs `default` and `tags`"),
        ({"default": "verbatim", "tags": []}, "needs `default` and `tags`"),
        ({"default": "verbatim", "tags": ["verbatim"]}, "repeated mode names"),
    ],
)
def test_a_config_without_usable_modes_is_refused_before_the_model_is_built(mode_tags, match):
    cfg = OmegaConf.create({} if mode_tags is None else {"mode_tags": mode_tags})
    with pytest.raises(ValueError, match=match):
        ModeTransducerModel(cfg=cfg)


def test_use_mode_sets_the_mode_for_the_block_only():
    model, *_ = _model()
    with use_mode(model, "intended"):
        assert model.mode == "intended"
    assert model.mode == "verbatim"
    with use_mode(model, None):
        assert model.mode == "verbatim"
    with pytest.raises(RuntimeError), use_mode(model, "intended"):
        raise RuntimeError
    assert model.mode == "verbatim"


def test_transcribe_takes_a_mode_per_call():
    model, *_ = _model()
    seen = []

    def transcribe(audios, batch_size, verbose):
        seen.append(model.mode)
        return [types.SimpleNamespace(text=f" {model.mode} ") for _ in audios]

    model.transcribe = transcribe
    assert haas_asr.transcribe(model, [None], mode="intended") == ["intended"]
    assert haas_asr.transcribe(model, [None]) == ["verbatim"]
    assert seen == ["intended", "verbatim"] and model.mode == "verbatim"


def test_the_state_dict_holds_the_mode_vectors_under_their_released_names():
    model, *_ = _model()
    keys = set(model.state_dict())
    assert "mode_tags.prednet_term" in keys  # named by released .nemo files
    assert "decoder.prediction.embed.weight" in keys  # the folded lookup changes no name


@pytest.mark.parametrize("autocast", [False, True])
def test_folded_decodes_match_the_hook_bit_for_bit(autocast):
    """Folded decoding looks labels up in E + m instead of adding m after the lookup:
    the same labels and the same scores, bit for bit, in each mode, on both of NeMo's
    label-looping paths, also under the caller's autocast (NeMo runs the graph path with
    autocast off, so that case is the plain path only); a decode that takes the other
    path captures the graphs again."""
    model, computer, enc_dim, resets = _model()
    batches = [
        (0.1 * torch.randn(3, 20, enc_dim), torch.tensor([20, 15, 9])),
        (0.1 * torch.randn(2, 18, enc_dim), torch.tensor([18, 12])),  # rows beyond: unused
    ]
    paths = ("plain",) if autocast else ("plain", "state")
    got = {}
    with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16, enabled=autocast):
        for fold in (False, True):
            model.fold_mode_tags = fold
            for path in paths:
                for mode in model.modes:
                    got[fold, path, mode] = [_decode(model, path, mode, *b) for b in batches]
                    assert model.folded[-len(batches) :] == [fold] * len(batches)
            # captured at the first decode (a new mode buffer, then the path), again at
            # the switch, never in between
            assert len(resets) == (3 if fold else 2)
        prednet_term = model.mode_tags.prednet_term
        weight = model.decoder.prediction["embed"].weight
        hook_term = model._tag_buf @ prednet_term  # the last decode's, as the hook computes it
        assert torch.equal(model._fold_table, weight + hook_term.to(weight.dtype))
        assert torch.equal(model._fold_table, weight + prednet_term) != autocast
    for path in paths:
        for mode in model.modes:
            assert got[True, path, mode] == got[False, path, mode], (path, mode)
    assert got[False, "plain", "verbatim"] != got[False, "plain", "intended"]


@pytest.mark.parametrize("fold", [True, False])
def test_start_states_are_kept_per_mode_and_match_a_fresh_decode(fold):
    """A decode reuses its mode's start state, kept on the captured state, and still
    decodes as NeMo's plain path, also after a short first batch (every row of the
    captured batch has the mode's vector); an in-place weight change drops the kept ones."""
    model, computer, enc_dim, _ = _model()
    model.fold_mode_tags = fold
    enc, lens = 0.1 * torch.randn(6, 20, enc_dim), torch.tensor([20, 18, 15, 12, 9, 6])
    with torch.no_grad():
        plain = {m: _rounded(_decode(model, "plain", m, enc, lens)) for m in model.modes}
        _decode(model, "state", "verbatim", enc, lens)  # graphs captured at 6 rows
        _decode(model, "state", "intended", enc[:2], lens[:2])  # the mode's first decode: short
        for mode in ("intended", "verbatim", "intended"):
            assert _rounded(_decode(model, "state", mode, enc, lens)) == plain[mode]
        state = computer.state
        starts = state._mode_starts
        assert sorted(starts) == ["intended", "verbatim"]
        assert state.decoder_output_after_sos is starts["intended"][1]  # kept, reused
        next(model.decoder.prediction["dec_rnn"].parameters()).mul_(1.5)  # in place
        changed = _rounded(_decode(model, "plain", "verbatim", enc, lens))
        assert changed != plain["verbatim"]
        assert _rounded(_decode(model, "state", "verbatim", enc, lens)) == changed
        assert sorted(starts) == ["verbatim"]


def test_the_mode_selector_is_written_once_per_mode_into_one_normal_tensor():
    model, computer, enc_dim, _ = _model()
    enc, lens = 0.1 * torch.randn(2, 10, enc_dim), torch.tensor([10, 7])
    with torch.inference_mode():  # as in NeMo's transcribe
        _decode(model, "plain", "intended", enc, lens)
    buf = model._tag_buf
    assert buf.tolist() == [[1.0]] and not buf.is_inference()
    with torch.no_grad():
        _decode(model, "plain", "verbatim", enc, lens)
    assert model._tag_buf is buf and buf.tolist() == [[0.0]]


def test_a_folded_lookup_changed_before_the_prediction_network_raises():
    model, *_ = _model()
    decoder = model.decoder
    with torch.no_grad():
        model._tags_on(torch.device("cpu"))
        model._fold_table = decoder.prediction["embed"].weight.clone()
        model._fold_active = True
        labels = torch.zeros(2, 1, dtype=torch.long)
        decoder.predict(labels, None, add_sos=False, batch_size=2)  # the decode's call
        with pytest.raises(RuntimeError, match="folded label lookup"):
            decoder.predict(labels, None, add_sos=True, batch_size=2)  # a start vector first


def test_a_deep_copy_decodes_with_its_own_mode():
    model, computer, enc_dim, _ = _model()
    enc, lens = 0.1 * torch.randn(3, 20, enc_dim), torch.tensor([20, 15, 9])
    with torch.no_grad():
        expected = {m: _decode(model, "state", m, enc, lens) for m in model.modes}
        twin = copy.deepcopy(model)
        model.set_mode("intended")
        assert twin.decoding.rnnt_decoder_predictions_tensor.func.__self__ is twin
        assert _decode(twin, "state", "verbatim", enc, lens) == expected["verbatim"]
        assert model.mode == "intended"
        assert twin.decoding.decoding.decoding_computer is not computer


def test_a_mode_change_or_a_moved_buffer_captures_a_beam_decoders_graphs_again():
    """NeMo's batched beam decoders keep the start state they captured with, and their
    graphs read the mode buffer by address."""
    model, computer, enc_dim, _ = _model()
    beam_resets = []
    model.decoding.decoding._decoding_computer = types.SimpleNamespace(
        reset_cuda_graphs_state=lambda: beam_resets.append(1)
    )
    cpu = torch.device("cpu")
    model._tags_on(cpu)  # a new buffer: graphs captured before read another address
    model._tags_on(cpu)  # the same mode, the same buffer: the graphs stay
    assert len(beam_resets) == 1
    model.set_mode("intended")
    model._tags_on(cpu)
    model._tags_on(cpu)
    assert len(beam_resets) == 2
    model._tags_on(torch.device("meta"))  # the model moved: a new buffer, a new address
    assert len(beam_resets) == 3
