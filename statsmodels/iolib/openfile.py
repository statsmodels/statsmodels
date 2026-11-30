"""Handle file opening for read/write"""
import gzip
from pathlib import Path
import warnings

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

    It also handles '.gz' files: a str or path object whose name ends in
    ``.gz`` is read and written as a gzip file, in text mode unless `mode`
    contains ``b``.

    .. versionchanged:: 0.16.0

       A file whose name ends in ``.gz`` is read and written as a gzip file,
       as documented. Previously, it was read and written as an uncompressed
       file. Reading or appending to an existing file with a ``.gz`` name
       that is not gzip compressed is deprecated and warns, and the file is
       opened as an uncompressed file. It will raise an error after
       statsmodels 0.18 is released.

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
    """

    if _is_string_like(fname):
        fname = Path(fname)
    if isinstance(fname, Path):
        if fname.name.endswith(".gz"):
            return _open_gzip(fname, mode, encoding)
        return fname.open(mode=mode, encoding=encoding)
    elif hasattr(fname, "open"):
        return fname.open(mode=mode, encoding=encoding)
    try:
        return Path(fname).open(mode, encoding=encoding)
    except TypeError:
        try:
            # Make sure the object has the write methods
            if "r" in mode:
                assert hasattr(fname, "read")
            if "w" in mode or "a" in mode:
                assert hasattr(fname, "write")
        except AttributeError as exc:
            raise ValueError("fname must be a string or a file-like object") from exc
        return EmptyContextManager(fname)


def _open_gzip(path, mode, encoding):
    """Open a ``.gz`` file with gzip, in text mode unless "b" is in mode"""
    if "b" not in mode and "t" not in mode:
        mode += "t"
    if "w" not in mode and "x" not in mode and path.is_file():
        # Reading or extending an existing file
        with path.open("rb") as fh:
            head = fh.read(2)
        if head and head != b"\x1f\x8b":
            warnings.warn(
                f"The file {str(path)!r} has the extension .gz but is not gzip "
                "compressed. Reading or appending to an uncompressed file with "
                "this extension is deprecated and will raise an error after "
                "statsmodels 0.18 is released. Remove the .gz extension from "
                "the name of the file to use it as an uncompressed file.",
                FutureWarning,
                stacklevel=3,
            )
            return path.open(mode=mode, encoding=encoding)
    return gzip.open(path, mode, encoding=encoding)
