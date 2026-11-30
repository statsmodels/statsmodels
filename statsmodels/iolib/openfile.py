"""Handle file opening for read/write"""
from pathlib import Path

from numpy.lib._iotools import _is_string_like


class EmptyContextManager:
    """
    This class is needed to allow a file-like object to be used as a
    context manager without being closed on exit
    """

    def __init__(self, obj):
        self._obj = obj

    def __enter__(self):
        """When entering, return the embedded object"""
        return self._obj

    def __exit__(self, *args):
        """Do not hide anything"""
        return False

    def __getattr__(self, name):
        return getattr(self._obj, name)


def _open(fname, mode, encoding):
    if fname.endswith(".gz"):
        import gzip

        return gzip.open(fname, mode, encoding=encoding)
    else:
        return Path(fname).open(mode, encoding=encoding)


def get_file_obj(fname, mode="r", encoding=None):
    """
    Light wrapper to handle strings, path objects and let files (anything
    else) pass through

    It also handles '.gz' files.

    Parameters
    ----------
    fname : str, path object or file-like object
        File to open / forward. Any object with an ``open`` method is opened
        by calling it with ``mode`` and ``encoding``.
    mode : str, optional
        Argument passed to the 'open' or 'gzip.open' function
    encoding : str, optional
        Specify the encoding of the file

    Returns
    -------
    file-like object
        A file-like object that is always a context-manager. If the `fname`
        was already a file-like object, the returned context manager *will
        not close the file*. Otherwise, the file that was opened is closed
        when the context manager exits.

    Raises
    ------
    ValueError
        If `fname` is not a string, a path object or an object with an
        ``open`` method, and it has no ``read`` method for a read mode or no
        ``write`` method for a write or append mode.

        .. versionchanged:: 0.16.0

           A ValueError is raised. Previously, an AssertionError was
           raised, or the object was accepted if Python ran with ``-O``.
    """

    if _is_string_like(fname):
        fname = Path(fname)
    if isinstance(fname, Path):
        return fname.open(mode=mode, encoding=encoding)
    elif hasattr(fname, "open"):
        return fname.open(mode=mode, encoding=encoding)
    try:
        return Path(fname).open(mode, encoding=encoding)
    except TypeError as exc:
        # Make sure the object has the read or write methods
        if ("r" in mode and not hasattr(fname, "read")) or (
            ("w" in mode or "a" in mode) and not hasattr(fname, "write")
        ):
            raise ValueError("fname must be a string or a file-like object") from exc
        return EmptyContextManager(fname)
