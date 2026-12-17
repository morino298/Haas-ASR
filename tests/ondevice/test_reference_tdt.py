"""Greedy TDT decoding rules of the reference (ondevice/reference/tdt.py), with a scripted
joint: blank with duration 0 moves on, max_symbols forces a frame advance, and a label
is emitted even when its duration runs past the end; how max_symbols is read from a
model config; and the Python runners' loop (ondevice/common/decoder.py) against it."""

import random

import pytest
import torch
from omegaconf import OmegaConf

from ondevice.common.decoder import greedy_chunk
from ondevice.reference.model import config_max_symbols
from ondevice.reference.tdt import greedy_tdt

BLANK = 3  # labels 0..2, blank 3
DURATIONS = [0, 1, 2]


def logits(label: int, duration_index: int) -> torch.Tensor:
    out = torch.zeros(BLANK + 1 + len(DURATIONS))
    out[label] = 1.0
    out[BLANK + 1 + duration_index] = 1.0
    return out


def run(num_frames, script, max_symbols=None):
    """`script(t, n_emitted)` gives (label, duration index); returns labels and joint calls."""
    calls = []

    def joint(t, dec_out):
        calls.append(t)
        return logits(*script(t, dec_out))

    def predict(label, state):
        return state + 1, state + 1  # dec_out = number of labels fed so far

    labels = greedy_tdt(
        num_frames,
        joint,
        predict,
        (0, 0),
        blank_id=BLANK,
        durations=DURATIONS,
        max_symbols=max_symbols,
    )
    return labels, calls


def test_blank_with_zero_duration_moves_on():
    labels, calls = run(3, lambda t, n: (BLANK, 0))
    assert labels == [] and calls == [0, 1, 2]


def test_label_then_blanks_with_durations():
    # frame 0: label 1 for 2 frames; frame 2: blank for 1; frame 3: label 2 for 1.
    script = {0: (1, 2), 2: (BLANK, 1), 3: (2, 1), 4: (BLANK, 2)}
    labels, calls = run(5, lambda t, n: script[t])
    assert labels == [1, 2] and calls == [0, 2, 3, 4]


def test_max_symbols_forces_a_frame_advance():
    # Always label 0 with duration 0: at most 2 labels per frame, then t moves on by one.
    labels, calls = run(3, lambda t, n: (0, 0), max_symbols=2)
    assert labels == [0] * 6 and calls == [0, 0, 1, 1, 2, 2]


def test_label_past_the_end_is_emitted():
    labels, _ = run(2, lambda t, n: (1, 2) if t == 1 else (BLANK, 1))
    assert labels == [1]


@pytest.mark.parametrize(
    ("decoding", "expected"),
    [
        ({"greedy": {"max_symbols": 3, "max_symbols_per_step": 5}}, 3),
        ({"greedy": {"max_symbols_per_step": 5}}, 5),
        ({"greedy": {"max_symbols": 0}}, None),  # NeMo: 0 or None is no limit
        ({"greedy": None}, None),
    ],
)
def test_config_max_symbols_follows_nemo(decoding, expected):
    assert config_max_symbols(OmegaConf.create({"decoding": decoding})) == expected


class ToyJoint:
    """Deterministic random logits for (frame, emitted history); the biases set how often
    the blank and the duration 0 win."""

    def __init__(self, seed: int, blank_bias: float, zero_bias: float):
        self.seed, self.blank_bias, self.zero_bias = seed, blank_bias, zero_bias

    def logits(self, t: int, history: tuple) -> torch.Tensor:
        g = torch.Generator().manual_seed(hash((self.seed, t, history)) % (2**31))
        out = torch.randn(BLANK + 1 + len(DURATIONS), generator=g)
        out[BLANK] += self.blank_bias
        out[BLANK + 1] += self.zero_bias  # duration 0: labels repeat at one frame
        return out

    def pick(self, t: int, history: tuple) -> tuple[int, int]:
        out = self.logits(t, history)
        label = int(out[: BLANK + 1].argmax())
        duration = DURATIONS[int(out[BLANK + 1 :].argmax())]
        return label, max(duration, 1) if label == BLANK else duration


@pytest.mark.parametrize("chunked", [False, True])
@pytest.mark.parametrize("fused", [False, True])
@pytest.mark.parametrize("seed", range(40))
def test_runners_loop_gives_the_references_labels(seed, fused, chunked):
    """`fused`: a decoder whose prediction step also answers the joint at the next frame
    (the ONNX step graph), which gets the start label's answer as `first`. `chunked`: the
    frames arrive in chunks of random sizes, as in streaming."""
    rng = random.Random(seed)
    toy = ToyJoint(seed, blank_bias=rng.uniform(-1, 2), zero_bias=rng.uniform(-1, 3))
    frames = rng.randint(1, 40)
    max_symbols = rng.choice([None, 1, 3, 10])

    def predict(label, history):
        history = history + (label,)
        return history, history

    expected = greedy_tdt(
        frames,
        lambda t, history: toy.logits(t, history),
        predict,
        predict(BLANK, ()),
        blank_id=BLANK,
        durations=DURATIONS,
        max_symbols=max_symbols,
    )

    sizes = [frames]
    if chunked:
        sizes = []
        while sum(sizes) < frames:
            sizes.append(min(rng.randint(1, 6), frames - sum(sizes)))
    history = [(BLANK,)]
    labels: list[int] = []
    offset, carried = 0, 0
    for size in sizes:

        def emit(label, t, offset=offset):
            history[0] += (label,)
            return toy.pick(offset + t, history[0]) if fused else None

        first = None
        if fused and offset == 0:  # the start step, at the first frame
            first = toy.pick(0, history[0])
        carried = greedy_chunk(
            size,
            labels,
            lambda t, offset=offset: toy.pick(offset + t, history[0]),
            emit,
            blank_id=BLANK,
            max_symbols=max_symbols,
            start=carried,
            first=first,
        )
        offset += size
    assert labels == expected
    assert carried >= 0  # the frames the last duration reaches past the end


def test_runners_loop_makes_no_call_for_an_empty_clip():
    def fail(*args):
        raise AssertionError("no decoder call for an empty clip")

    labels: list[int] = []
    assert greedy_chunk(0, labels, fail, fail, blank_id=BLANK, max_symbols=None) == 0
    assert labels == []


def test_runners_loop_skips_a_chunk_the_last_duration_covers():
    def fail(*args):
        raise AssertionError("no decoder call for a chunk that is skipped")

    labels: list[int] = []
    assert greedy_chunk(2, labels, fail, fail, blank_id=BLANK, max_symbols=None, start=3) == 1
    assert labels == []
