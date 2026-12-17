"""Greedy TDT decoding of one utterance, with the semantics of NeMo's ``greedy_batch``.

NeMo's batched label-looping decoder (``GreedyBatchedTDTLoopLabelsComputer.torch_impl``)
written out for a batch of one:

* At frame t the joint gives a label (argmax over vocabulary + blank) and a duration
  (argmax over the duration outputs). A blank with duration 0 is moved on by 1.
* While the label is blank and t is still inside the utterance, t advances by the
  duration and the joint is asked again at the new frame.
* A non-blank label is emitted (even if its duration takes t past the end) and fed to
  the prediction network.
* After ``max_symbols`` labels at the same frame with no time advance, t is forced on
  by one frame.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import torch


def greedy_tdt(
    num_frames: int,
    joint: Callable[[int, Any], torch.Tensor],
    predict: Callable[[int, Any], tuple[Any, Any]],
    start: tuple[Any, Any],
    *,
    blank_id: int,
    durations: Sequence[int],
    max_symbols: int | None,
) -> list[int]:
    """The emitted labels.

    `joint(t, dec_out)` returns the logits at frame t: ``blank_id + 1`` label scores then
    one score per duration. `predict(label, state)` returns the prediction network's
    ``(dec_out, state)`` after `label`; `start` is that pair after the start label.
    """
    num_labels = blank_id + 1
    dec_out, state = start
    labels: list[int] = []
    last_time, repeats = -1, 0  # frame of the last emitted label, labels emitted there
    t = 0

    def step(frame: int) -> tuple[int, int]:
        logits = joint(min(frame, num_frames - 1), dec_out)
        label = int(logits[:num_labels].argmax())
        duration = durations[int(logits[num_labels:].argmax())]
        if label == blank_id and duration == 0:
            duration = 1
        return label, duration

    while t < num_frames:
        label_time = t
        label, duration = step(t)
        t += duration
        while label == blank_id and t < num_frames:
            label_time = t
            label, duration = step(t)
            t += duration
        if label == blank_id:
            continue  # t ran past the end
        labels.append(label)
        repeats = repeats + 1 if last_time == label_time else 1
        last_time = label_time
        dec_out, state = predict(label, state)
        if t < num_frames and max_symbols is not None and repeats >= max_symbols and last_time == t:
            t += 1
    return labels
