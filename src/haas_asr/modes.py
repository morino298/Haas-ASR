"""Mode control: one model, the transcription style a mode asks for.

Haas-ja-v1.5 takes a mode per call, which sets the transcription style: ``verbatim``
(what was said, fillers and restarts included; the default) or ``intended`` (what the
speaker meant to say, without them). The two are values of the same setting. The
decoder gets the mode as a vector m added to the prediction network's input at every
step, emb(y) + m: ``intended``'s was learned in training, and ``verbatim``'s is zero,
as the model writes verbatim when nothing is added. Haas-ja-v1.0 has no modes.

The model's config lists the modes under ``mode_tags``: ``default``, the mode whose
vector is zero, and ``tags``, the modes with a learned vector. This module's import
path, its class names and those config keys are named by released ``.nemo`` files:
never rename or move them.
"""

from __future__ import annotations

import contextlib
import functools
import itertools

import torch
import torch.nn.functional as F
from nemo.collections.asr.models import EncDecRNNTBPEModel
from torch import nn


def decoding_computer(decoding):
    """The batched label-looping decoder of a model's decoding object (``model.decoding``),
    or None (another strategy)."""
    return getattr(getattr(decoding, "decoding", None), "decoding_computer", None)


class ModeTagEmbedding(nn.Module):
    """The learned mode vectors, one per mode in ``mode_tags.tags``, added to the
    prediction network's input (the default mode's vector is zero and not stored)."""

    def __init__(self, n_tags: int, prednet_dim: int):
        super().__init__()
        self.prednet_term = nn.Parameter(torch.zeros(n_tags, prednet_dim))


class ModeTransducerModel(EncDecRNNTBPEModel):
    """A TDT model with modes (see the module docstring).

    ``mode_tags`` in the config: ``default``, the mode whose vector is zero (``verbatim``
    in Haas-ja-v1.5), and ``tags``, the modes with a learned vector, in the order of
    those vectors (``[intended]``).
    """

    def __init__(self, cfg, trainer=None):
        modes = cfg.get("mode_tags")
        if modes is None or not modes.get("default") or not modes.get("tags"):
            raise ValueError("model.mode_tags needs `default` and `tags`")
        names = [str(modes.default), *[str(t) for t in modes.tags]]
        if len(set(names)) != len(names):
            raise ValueError(f"model.mode_tags: repeated mode names {names}")
        super().__init__(cfg=cfg, trainer=trainer)
        self._setup_modes(
            str(modes.default), [str(t) for t in modes.tags], int(cfg.decoder.prednet.pred_hidden)
        )

    def _setup_modes(self, default: str, tags: list[str], prednet_dim: int) -> None:
        """Everything mode control adds to the built model."""
        self.default_mode = default
        self.mode_tag_names = list(tags)
        self.mode_tags = ModeTagEmbedding(len(self.mode_tag_names), prednet_dim)
        # fold m into the embedding table where the decoder allows; False always takes the hook
        self.fold_mode_tags = True
        self._mode = self.default_mode
        self._tag_buf: torch.Tensor | None = None  # (1, n_tags) float32, read by address
        self._tag_buf_mode: str | None = None  # the mode written into it
        self._fold_table: torch.Tensor | None = None  # E + m, read by address
        self._fold_active = False  # this decode looks its labels up in the table
        self._fold_out: int | None = None  # data_ptr of the last folded lookup
        self._graphs_folded: bool | None = None  # the path the graphs were captured with
        self._decode_active = False
        prediction = self.decoder.prediction
        prediction["dec_rnn"].register_forward_pre_hook(self._prednet_hook)
        # An instance attribute, so the state dict keeps decoder.prediction.embed.weight.
        prediction["embed"].forward = self._prednet_embed
        self._wrap_decoding()

    # ------------------------------------------------------------------ modes
    @property
    def modes(self) -> list[str]:
        """The mode names, the default first."""
        return [self.default_mode, *self.mode_tag_names]

    @property
    def mode(self) -> str:
        return self._mode

    def set_mode(self, mode: str) -> None:
        """Transcribe in `mode` from now on (one of ``modes``)."""
        check_mode(self, mode)
        self._mode = mode

    def _tags_on(self, device: torch.device) -> torch.Tensor:
        """The current mode's selector ``(1, n_tags)`` (one-hot, zeros for the default mode),
        in a persistent buffer on `device` rewritten only when the mode changes."""
        buf = self._tag_buf
        if buf is None or buf.device != device:
            # a normal tensor, not an inference tensor, so it can be written in any context
            with torch.inference_mode(False), torch.no_grad():
                buf = torch.zeros(1, len(self.mode_tag_names), device=device)
            self._tag_buf, self._tag_buf_mode = buf, None
            self._reset_graphs()  # captured graphs read the old buffer
            self._reset_beam_graphs()
        if self._tag_buf_mode != self._mode:
            vector = torch.zeros(1, len(self.mode_tag_names))
            if self._mode != self.default_mode:
                vector[0, self.mode_tag_names.index(self._mode)] = 1.0
            with torch.no_grad():
                buf.copy_(vector)
            if self._tag_buf_mode is not None:
                self._reset_beam_graphs()  # their captured start state is the old mode's
            self._tag_buf_mode = self._mode
        return buf

    # ------------------------------------------------------------------ prediction network
    def _prednet_hook(self, module, args):
        y = args[0]  # (U, B, H), time-first
        if self._fold_active:
            folded, self._fold_out = self._fold_out, None
            if folded is not None:
                if y.data_ptr() != folded:
                    raise RuntimeError(
                        "a folded label lookup reached the prediction network changed (a "
                        "start vector prepended?); set fold_mode_tags = False"
                    )
                return None  # the lookup already carries the mode's term
        prednet_term = self.mode_tags.prednet_term
        term = self._tags_on(y.device).to(prednet_term.dtype) @ prednet_term  # (1, H)
        return (y + term.to(y.dtype).unsqueeze(0), *args[1:])

    def _prednet_embed(self, y: torch.Tensor) -> torch.Tensor:
        """The label embedding: E[y], or (E + m)[y] in a folded decode."""
        embed = self.decoder.prediction["embed"]
        if not self._fold_active:
            return type(embed).forward(embed, y)
        out = F.embedding(y, self._fold_table, embed.padding_idx)
        self._fold_out = out.data_ptr()  # the hook skips its add for this tensor only
        return out

    # ------------------------------------------------------------------ decoding
    def _decoding_computer(self):
        """NeMo's batched label-looping decoder, or None (another strategy)."""
        return decoding_computer(getattr(self, "decoding", None))

    def _reset_graphs(self) -> None:
        computer = self._decoding_computer()
        if computer is not None and hasattr(computer, "reset_cuda_graphs_state"):
            computer.reset_cuda_graphs_state()

    def _reset_beam_graphs(self) -> None:
        """Make NeMo's batched beam decoders capture again (they keep the captured start state)."""
        beam = getattr(
            getattr(getattr(self, "decoding", None), "decoding", None), "_decoding_computer", None
        )
        if beam is not None and hasattr(beam, "reset_cuda_graphs_state"):
            beam.reset_cuda_graphs_state()

    def change_decoding_strategy(self, *args, **kwargs):
        out = super().change_decoding_strategy(*args, **kwargs)
        if hasattr(self, "mode_tags"):  # NeMo's __init__ may call this before ours ran
            self._graphs_folded = None  # a new decoder, no graphs yet
            self._wrap_decoding()
        return out

    # A forward pre-hook on the prediction network adds m to its input, for every
    # decoding strategy. With NeMo's batched label-looping decoder (greedy_batch, the
    # default), m is folded into the embedding table once per decode instead, so a
    # decoding step costs what it costs without modes.
    def _prepare_fold(self) -> None:
        """Choose this decode's path; for a folded one, write E + m into the table."""
        computer = self._decoding_computer()
        prednet_term = self.mode_tags.prednet_term
        tf32 = (
            prednet_term.dtype == torch.float32
            and prednet_term.is_cuda
            and torch.backends.cuda.matmul.allow_tf32
        )
        fold = bool(self.fold_mode_tags and computer is not None and not tf32)
        if fold:
            weight = self.decoder.prediction["embed"].weight
            graphs = (
                getattr(computer, "cuda_graphs_mode", None) is not None
                and self._tag_buf.device.type == "cuda"
            )
            # as the hook would run: NeMo turns autocast off around a CUDA-graph decode
            autocast = (
                torch.amp.autocast("cuda", enabled=False) if graphs else contextlib.nullcontext()
            )
            with torch.inference_mode(), autocast:
                term = self._tag_buf.to(prednet_term.dtype) @ prednet_term
                table = self._fold_table
                if (
                    table is None
                    or table.shape != weight.shape
                    or table.dtype != weight.dtype
                    or table.device != weight.device
                ):
                    table = torch.empty_like(weight)
                    self._fold_table = table
                    self._graphs_folded = None  # graphs read the old table: capture again
                torch.add(weight, term.to(weight.dtype), out=table)
        if computer is not None and fold != self._graphs_folded:
            self._reset_graphs()
            self._graphs_folded = fold
        self._fold_active = fold
        self._fold_out = None

    def _wrap_decoding(self) -> None:
        """Give every decode the current mode. Idempotent."""
        self._wrap_start_state()
        decoding = getattr(self, "decoding", None)
        if decoding is None or getattr(decoding, "_mode_tags_wrapped", False):
            return
        # a partial of a bound method, not a closure, so a deepcopy of the model rebinds it
        decoding.rnnt_decoder_predictions_tensor = functools.partial(
            self._decode_with_mode, decoding.rnnt_decoder_predictions_tensor
        )
        decoding._mode_tags_wrapped = True

    def _decode_with_mode(self, original, encoder_output, encoded_lengths, *args, **kwargs):
        with self._mode_decode(encoder_output.device):
            return original(encoder_output, encoded_lengths, *args, **kwargs)

    @contextlib.contextmanager
    def _mode_decode(self, device: torch.device):
        """The current mode for the decoder calls in the block (decodes do not nest)."""
        self._tags_on(device)
        self._prepare_fold()
        self._decode_active = True
        try:
            yield
        finally:
            self._decode_active = False
            self._fold_active = False
            self._fold_out = None

    def _wrap_start_state(self) -> None:
        """Give the label-looping decoder the current mode's start state, kept per mode
        until a decoder, joint or mode-vector parameter is replaced or changed in place
        (writes through ``.data`` are not seen). Idempotent."""
        computer = self._decoding_computer()
        if computer is None or getattr(computer, "_mode_tags_wrapped", False):
            return
        computer._init_decoding_state = functools.partial(
            self._init_with_mode_start, computer, computer._init_decoding_state
        )
        computer._mode_tags_wrapped = True

    def _init_with_mode_start(
        self, computer, original, current_batch_size, prev_batched_state=None
    ):
        state = computer.state
        if prev_batched_state is None and state is not None and self._decode_active:
            starts = state.__dict__.setdefault("_mode_starts", {})
            params = list(
                itertools.chain(
                    computer.decoder.parameters(),
                    computer.joint.parameters(),
                    self.mode_tags.parameters(),
                )
            )
            key = None if any(p.is_inference() for p in params) else self._mode
            if key is not None:
                stamp = state.__dict__.get("_mode_starts_weights")
                if (
                    stamp is None
                    or len(stamp) != len(params)
                    or not all(
                        p is q and p._version == v for p, (q, v) in zip(params, stamp, strict=True)
                    )
                ):
                    starts.clear()
                    state._mode_starts_weights = [(p, p._version) for p in params]
            start = starts.get(key) if key is not None else None
            if start is None:
                labels = torch.full_like(state.labels, computer._SOS)
                output, after_sos, *_ = computer.decoder.predict(
                    labels.unsqueeze(1),
                    computer.decoder.initialize_state(state.encoder_output_projected),
                    add_sos=False,
                    batch_size=state.batch_size,
                )
                start = (after_sos, computer.joint.project_prednet(output))
                if key is not None:
                    starts[key] = start
            state.decoder_state_after_sos, state.decoder_output_after_sos = start
        return original(
            current_batch_size=current_batch_size, prev_batched_state=prev_batched_state
        )


@contextlib.contextmanager
def decode_scope(model, device):
    """The model's mode for direct calls of NeMo's label-looping decoder in the block
    (streaming calls it step by step; ``model.decoding`` sets the mode itself). Any
    model: one without modes is left as it is."""
    if not isinstance(model, ModeTransducerModel):
        yield
        return
    device = torch.device(device)
    if device.type == "cuda" and device.index is None:  # the buffers live on "cuda:N"
        device = torch.device("cuda", torch.cuda.current_device())
    with model._mode_decode(device):
        yield


def check_mode(model, mode: str) -> None:
    """Refuse `mode` with a ValueError unless `model` has it: any model, so one without
    modes (Haas-ja-v1.0) is refused too, before any work."""
    if not isinstance(model, ModeTransducerModel):
        raise ValueError(f"mode={mode!r}, but this model has no modes (Haas-ja-v1.5 has them)")
    if mode not in model.modes:
        raise ValueError(f"unknown mode {mode!r}; this model's modes are {model.modes}")


@contextlib.contextmanager
def use_mode(model, mode: str | None):
    """Set `model`'s mode for the block, then restore it; None leaves it as it is. Any
    model: a mode it does not have is refused (``check_mode``)."""
    if mode is None:
        yield
        return
    check_mode(model, mode)
    previous = model.mode
    model.set_mode(mode)
    try:
        yield
    finally:
        model.set_mode(previous)
