"""
Compatibility tools for differences between Python 2 and 3
"""

import platform
import sys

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
