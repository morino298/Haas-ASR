"""When to remake weights derived from a module's own (concatenated, folded, re-laid-out)."""


def signature(tensors) -> tuple:
    """A key that changes when any tensor is written in place, replaced, moved or cast:
    compare it before using weights derived from them. Writes through ``.data`` and
    in-place writes to inference tensors are not seen: after them, call
    ``haas_asr.fast.refresh(model)``."""
    return tuple(
        (0 if t.is_inference() else t._version, t.data_ptr(), t.dtype, t.device) for t in tensors
    )


class Sources:
    """The tensors derived weights are made from, looked up on every call, since
    ``Module.to`` and ``load_state_dict(assign=True)`` replace them."""

    def __init__(self, pairs):
        """``pairs``: (module, attribute name) of each parameter or buffer; absent (None)
        ones are left out."""
        self.slots = []
        for m, name in pairs:
            d = m._parameters if name in m._parameters else m._buffers
            if d.get(name) is not None:
                self.slots.append((d, name))

    def tensors(self) -> list:
        return [d[k] for d, k in self.slots]

    def signature(self) -> tuple:
        return signature(self.tensors())
