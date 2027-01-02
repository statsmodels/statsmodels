"""
Compatibility tools for differences between Python 2 and 3
"""

import platform
import sys

from statsmodels._deprecated_names import deprecated_getattr

PYTHON_IMPL_WASM = sys.platform == "emscripten" or platform.machine() in [
    "wasm32",
    "wasm64",
]

__all__ = [
    "PYTHON_IMPL_WASM",
    "asbytes",
    "lmap",
    "lrange",
    "lzip",
]


def asbytes(s):
    """
    Convert a string to bytes using latin1 encoding

    Parameters
    ----------
    s : bytes or str
        The value to convert.

    Returns
    -------
    bytes
        The bytes representation of `s`.
    """
    if isinstance(s, bytes):
        return s
    return s.encode("latin1")


# list-producing versions of the major Python iterating functions
def lrange(*args, **kwargs):
    """
    A list-producing version of range

    Parameters
    ----------
    *args
        Positional arguments passed to ``range``.
    **kwargs
        Keyword arguments passed to ``range``.

    Returns
    -------
    list
        The values produced by ``range``.
    """
    return list(range(*args, **kwargs))


def lzip(*args, **kwargs):
    """
    A list-producing version of zip

    Parameters
    ----------
    *args
        Positional arguments passed to ``zip``.
    **kwargs
        Keyword arguments passed to ``zip``.

    Returns
    -------
    list
        The values produced by ``zip``.

    Raises
    ------
    ValueError
        If the iterables do not all have the same length.
    """
    return list(zip(*args, strict=True, **kwargs))


def lmap(*args, **kwargs):
    """
    A list-producing version of map

    Parameters
    ----------
    *args
        Positional arguments passed to ``map``.
    **kwargs
        Keyword arguments passed to ``map``.

    Returns
    -------
    list
        The values produced by ``map``.
    """
    return list(map(*args, **kwargs))


def _asstr(s):
    """
    The asstr of statsmodels 0.15, deprecated

    Parameters
    ----------
    s : bytes or str
        The value to convert.

    Returns
    -------
    str
        `s`, decoded with latin1 if it is bytes.
    """
    if isinstance(s, str):
        return s
    return s.decode("latin1")


def _asunicode(x, _):
    """
    The asunicode of statsmodels 0.15, deprecated

    Parameters
    ----------
    x : object
        The object to convert.
    _ : str
        Unused.

    Returns
    -------
    str
        ``str(x)``.
    """
    return str(x)


def _with_metaclass(meta, *bases):
    """
    The with_metaclass of statsmodels 0.15, deprecated

    Parameters
    ----------
    meta : type
        The metaclass to use.
    *bases : type
        The base classes for the new class.

    Returns
    -------
    type
        A temporary base class that creates the class with `meta` and `bases`.
    """

    class metaclass(meta):
        def __new__(cls, name, this_bases, d):
            return meta(name, bases, d)

    return type.__new__(metaclass, "temporary_class", (), {})


# statsmodels 0.15 had these, deprecated until 0.18
__getattr__ = deprecated_getattr(
    __name__,
    {
        "asstr": (
            "statsmodels.compat.python:_asstr",
            'Use s.decode("latin1") instead.',
        ),
        "asunicode": (
            "statsmodels.compat.python:_asunicode",
            "Use str(x) instead.",
        ),
        "with_metaclass": (
            "statsmodels.compat.python:_with_metaclass",
            "Use the metaclass argument of the class statement instead.",
        ),
    },
)
