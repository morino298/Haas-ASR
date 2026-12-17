"""Host buffers for a call's audio on its way to the GPU.

Each sub-batch is one padded ``[rows, T]`` float32 buffer: each clip at its offset in its
row (``engine.placed``), zeros elsewhere. On a GPU the buffers are pinned, so the copies
are asynchronous.

The pinned (page-locked) CPU buffers come from ``PinnedBufferRing`` — a small circular
buffer of reusable host buffers — rather than PyTorch's caching host allocator. That
allocator hands a pinned block out again only once the copy that read it has run, and in
the pipeline the GPU runs that copy only after the work queued before it, so a sub-batch
can get a fresh page-locked allocation, and a memset of the whole buffer, on the thread
that enqueues the GPU work. A ring slot is refilled once a CUDA event recorded behind its
copies has passed: the host waits only when the GPU is a whole ring of sub-batches behind,
with that much work still queued.

A buffer is filled directly through its NumPy view, writing each clip once and zeroing
only the unused prefix/suffix of its row (no full-buffer memset and no per-clip tensor
allocations). On CUDA, ``to_device`` can enqueue the H2D copies on a dedicated copy
stream so PCIe transfers overlap with encoder compute on the main stream.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch

_FILL_POOL: ThreadPoolExecutor | None = None
_FILL_WORKERS = 4
_FILL_PARALLEL_MIN_ELEMS = 262_144  # ~1 MB: below this, inline copy avoids wakeup overhead


def _fill_pool() -> ThreadPoolExecutor:
    global _FILL_POOL
    if _FILL_POOL is None:
        _FILL_POOL = ThreadPoolExecutor(max_workers=_FILL_WORKERS, thread_name_prefix="haas-stage")
    return _FILL_POOL


def _fill_range(
    buf: np.ndarray, arrs: list[np.ndarray], starts: list[int], width: int, lo: int, hi: int
) -> None:
    for k in range(lo, hi):
        arr = arrs[k]
        start = starts[k]
        end = start + arr.shape[0]
        if start > 0:
            buf[k, :start] = 0.0
        buf[k, start:end] = arr
        if end < width:
            buf[k, end:] = 0.0


def fill(out: torch.Tensor, audios, starts: list[int], width: int) -> torch.Tensor:
    """Write ``len(audios)`` rows of ``width`` samples into the 1-D `out` (exactly that
    many elements) and return it as ``[rows, width]``: row k holds ``audios[k]`` (1-D, as
    float32) from ``starts[k]`` on, and zeros everywhere else."""
    n = len(audios)
    view = out.view(n, width)
    buf = view.numpy()
    arrs: list[np.ndarray] = []
    for audio, start in zip(audios, starts, strict=True):
        arr = np.asarray(audio, dtype=np.float32)
        if arr.ndim != 1:
            raise ValueError(f"a clip is 1-D (mono samples), got shape {tuple(arr.shape)}")
        end = start + arr.shape[0]
        if end > width:
            raise ValueError(f"a clip ending at sample {end} does not fit a row of {width}")
        arrs.append(arr)
    if n >= 8 and n * width >= _FILL_PARALLEL_MIN_ELEMS:
        step = max(1, (n + _FILL_WORKERS - 1) // _FILL_WORKERS)
        pool = _fill_pool()
        futs = [
            pool.submit(_fill_range, buf, arrs, starts, width, i, min(i + step, n))
            for i in range(0, n, step)
        ]
        for f in futs:
            f.result()
    else:
        _fill_range(buf, arrs, starts, width, 0, n)
    return view


def to_device(
    slot: Slot | None,
    device: torch.device,
    *tensors: torch.Tensor,
    copy_stream: torch.cuda.Stream | None = None,
):
    """`tensors` (views of `slot`, or plain CPU tensors with no slot) copied to `device`
    asynchronously; the slot is handed out again only after these copies ran. Copy a slot's
    tensors only through this. When `copy_stream` is given on CUDA, copies run on it and the
    current stream waits on the slot's event so H2D overlaps with earlier GPU compute."""
    if copy_stream is not None and device.type == "cuda":
        compute_stream = torch.cuda.current_stream(device)
        with torch.cuda.stream(copy_stream):
            try:
                gpu = [t.to(device, non_blocking=True) for t in tensors]
            finally:
                if slot is not None:
                    slot.copied(device)
            ev = slot.event if slot is not None else copy_stream.record_event()
        compute_stream.wait_event(ev)
        for t in gpu:
            t.record_stream(compute_stream)
        return gpu
    try:
        return [t.to(device, non_blocking=True) for t in tensors]
    finally:
        if slot is not None:
            slot.copied(device)


class PinnedBufferRing:
    """Circular buffer of ``slots`` reusable page-locked (pinned) host buffers, taken in
    turn. A slot is handed out again only after the GPU copies that read it ran
    (``to_device``), so its contents can be overwritten safely without reallocating pinned
    memory. Not thread-safe: one thread stages at a time."""

    def __init__(self, slots: int = 4, pin: bool = True):
        if slots < 1:
            raise ValueError(f"a ring needs at least one slot, got {slots}")
        self._slots = [Slot(pin) for _ in range(slots)]
        self._next = 0

    @property
    def slots(self) -> tuple[Slot, ...]:
        """Every slot of the ring, in the order ``next_slot`` hands them out."""
        return tuple(self._slots)

    def next_slot(self) -> Slot:
        """The next slot in turn, as it is: ``Slot.acquire`` it before filling it."""
        slot = self._slots[self._next]
        self._next = (self._next + 1) % len(self._slots)
        return slot

    def take(self, floats: int, ints: int, minimum: int = 0) -> Slot:
        """The next slot, once its earlier copies ran, holding at least `floats` float32
        and `ints` int64 values (``next_slot`` then ``Slot.acquire``)."""
        slot = self.next_slot()
        slot.acquire(floats, ints, minimum)
        return slot


class Slot:
    """One ring entry: a float32 and an int64 buffer, and the event behind their last
    copies."""

    def __init__(self, pin: bool):
        self.pin = pin
        self.floats: torch.Tensor | None = None
        self.ints: torch.Tensor | None = None
        self.event: torch.cuda.Event | None = None
        self.device: torch.device | None = None

    def wait(self) -> None:
        if self.event is not None:
            self.event.synchronize()

    def acquire(self, floats: int, ints: int, minimum: int = 0) -> None:
        """Wait until the copies that last read this slot ran, then make it hold at least
        `floats` float32 and `ints` int64 values (a new or grown buffer has at least
        `minimum` floats, so that sub-batches of up to that size reuse it)."""
        self.wait()
        self.reserve(floats, ints, minimum)

    def reserve(self, floats: int, ints: int, minimum: int) -> None:
        # Allocate outside inference_mode so buffers can be filled from any context/thread.
        with torch.inference_mode(False):
            if self.floats is None or self.floats.numel() < floats:
                self.floats = torch.empty(
                    max(floats, minimum), dtype=torch.float32, pin_memory=self.pin
                )
            if self.ints is None or self.ints.numel() < ints:
                self.ints = torch.empty(max(ints, 1024), dtype=torch.long, pin_memory=self.pin)

    def copied(self, device: torch.device) -> None:
        """Record, on `device`'s current stream, that the copies reading this slot are
        enqueued there: the slot is refilled only after they ran."""
        if self.event is None or self.device != device:
            self.event, self.device = torch.cuda.Event(), device
        with torch.cuda.device(device):
            self.event.record()
