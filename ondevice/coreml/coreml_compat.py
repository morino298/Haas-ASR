"""A converter fix for coremltools 9.0 with NumPy 2.5 or later.

coremltools 9.0's ``int``/``bool`` converters (``ops._cast``) call ``int()`` on a
one-element array constant, which NumPy 2.5 refuses, so every encoder conversion fails.
``install()`` replaces those two converters, through coremltools' public
``register_torch_op`` hook, with ones that take the element of a one-element constant
first and hand every other case to coremltools' own converter. It does nothing when the
problem is absent (``needed()``).

``load()`` is how the converters import coremltools (with the fix installed), and
``deployment_target()`` the target every package is built for.
"""

from __future__ import annotations

import inspect

import numpy as np

_BUGGY_LINE = "dtype(x.val)"  # in coremltools 9.0's ops._cast
_installed = False


def needed() -> bool:
    """Whether NumPy refuses ``int()`` of a one-element array and coremltools' cast
    converter still calls it."""
    try:
        int(np.ones(1))
        return False
    except TypeError:
        pass
    from coremltools.converters.mil.frontend.torch import ops

    return _BUGGY_LINE in inspect.getsource(ops._cast)


def install() -> None:
    """Register the fixed ``int``/``bool`` converters if ``needed()``. Idempotent."""
    global _installed
    if _installed or not needed():
        return
    from coremltools.converters.mil import Builder as mb
    from coremltools.converters.mil.frontend.torch import ops
    from coremltools.converters.mil.frontend.torch.torch_op_registry import register_torch_op

    def element_first(python_type, original):
        def convert(context, node):
            x = context[node.inputs[0]]
            if x.can_be_folded_to_const() and np.ndim(x.val) > 0 and np.size(x.val) == 1:
                value = python_type(np.asarray(x.val).item())
                context.add(mb.const(val=value, name=node.name), node.name)
            else:
                original(context, node)

        return convert

    for name, python_type, original in (("int", int, ops._int), ("bool", bool, ops._bool)):
        convert = element_first(python_type, original)
        convert.__name__ = name
        register_torch_op(convert, override=True)
    _installed = True


def load():
    """coremltools, with ``install()`` done. Imported on use: the runtimes need only Core
    ML's Python API, not the converters."""
    import coremltools as ct

    install()
    return ct


def deployment_target(ct):
    """Multifunction models (one encoder function per window) need macOS 15 / iOS 18."""
    return ct.target.iOS18
