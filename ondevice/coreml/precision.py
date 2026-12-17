"""The float16 encoders' precision: everything in float16 except the length arithmetic.

NeMo computes sequence lengths in float: ``calc_length`` (the subsampling's output
length) casts the integer length to float, adds, divides and floors. In float16 the
integers above 2,048 are only the even ones, so a length such as 2,049 mel frames would
lose the last encoder frame.

``KeepLengthsInFloat32`` keeps in float32 the ops that compute lengths: ops that read no
signal input (only ``length`` and constants) and make no floating-point tensor larger
than a few values (one length per batch item). Float32 integers are exact up to 2**24.
The masks built from the lengths hold only 0 and 1, which float16 represents exactly, so
they stay in float16 with everything else (in float32 they would slow the Neural Engine).
"""

from __future__ import annotations

import math

# The encoder inputs that carry signal or streaming masks; `length` is the only other one.
SIGNAL_INPUTS = frozenset(
    {"mel", "speaker_embedding", "speaker_weight", "attn_blocked", "conv_right_mask"}
)
# Largest floating-point output of a length op: one value per batch item (batch 1 here).
LENGTH_VALUES = 16


def _inputs(op):
    for value in op.inputs.values():
        yield from value if isinstance(value, list | tuple) else (value,)


def _float_values(var) -> float:
    """How many values `var` holds if it is floating point (inf if its shape is not
    fixed), else 0."""
    from coremltools.converters.mil.mil import types

    if not types.is_float(var.dtype):
        return 0
    if not all(isinstance(d, int) for d in var.shape):
        return math.inf
    return math.prod(var.shape)


class KeepLengthsInFloat32:
    """``op_selector`` for ``ct.transform.FP16ComputePrecision``: False (float32) for the
    length ops, True (float16) for every other op. ``kept`` lists the ops kept in
    float32."""

    def __init__(self, signal_inputs: frozenset[str] = SIGNAL_INPUTS):
        self.signal_inputs = signal_inputs
        self.kept: list[str] = []
        # id(var) -> (var, reads a signal input). The var is held so that its id is not
        # reused while the pass rewrites the program.
        self._memo: dict[int, tuple[object, bool]] = {}

    def __call__(self, op) -> bool:
        if op.op_type == "const" or any(self._reads_signal(v) for v in _inputs(op)):
            return True
        if any(_float_values(v) > LENGTH_VALUES for v in op.outputs):
            return True  # a mask built from the lengths: 0 and 1, exact in float16
        self.kept.append(op.name)
        return False

    def _reads_signal(self, var) -> bool:
        # Iterative: the encoder's graph is deeper than Python's recursion limit.
        memo, stack = self._memo, [var]
        while stack:
            v = stack[-1]
            if id(v) in memo:
                stack.pop()
                continue
            parents = [] if v.op is None else list(_inputs(v.op))
            pending = [p for p in parents if id(p) not in memo]
            if pending:
                stack.extend(pending)
                continue
            if v.op is None:
                reads = v.name in self.signal_inputs
            else:
                reads = any(memo[id(p)][1] for p in parents)
            memo[id(v)] = (v, reads)
            stack.pop()
        return memo[id(var)][1]
