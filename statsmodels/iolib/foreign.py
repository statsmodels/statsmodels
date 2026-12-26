"""
Input/Output tools for working with binary data

See Also
--------
numpy.lib.io
"""
import warnings

import numpy as np

from statsmodels.iolib.openfile import get_file_obj
from statsmodels.tools._validation import array_like, string_like
from statsmodels.tools.sm_exceptions import _stacklevel_outside_statsmodels


def savetxt(fname, X, names=None, fmt="%.18e", delimiter=" "):
    """
    Save an array to a text file

    This is just a copy of numpy.savetxt patched to support structured arrays
    or a header of names.  Does not include py3 support now in savetxt.

    Parameters
    ----------
    fname : str, path object or file-like object
        A file-like object must be opened in text mode and is not closed.
        If the filename ends in ``.gz``, the file is automatically saved in
        compressed gzip format.  `loadtxt` understands gzipped files
        transparently.

        .. versionchanged:: 0.16.0

           A name that ends in ``.gz`` is compressed. Previously, the file
           was not compressed.
    X : array_like
        Data to be saved to a text file. It must have at most 2 dimensions.
        A scalar is one value, and a 1-dimensional array that is not
        structured is written as a single column.
    names : sequence of str, optional
        If given names will be the column header in the text file. The
        default is the field names of a structured array and no header
        otherwise. Each name must be a str. The number of names should be
        the number of columns.

        .. versionchanged:: 0.16.0

           A number of names that is not the number of columns warns. It
           will raise a ValueError after statsmodels 0.18 is released.
    fmt : str or sequence of str, optional
        A single format (%10.5f), a sequence of formats, or a
        multi-format string, e.g., 'Iteration %d -- %10.5f', in which
        case `delimiter` is ignored.
    delimiter : str, optional
        Character separating columns.

        .. versionchanged:: 0.16.0

           A delimiter that is not a str warns if it is not used, which is
           the case for a multi-format `fmt` and no names. It will raise a
           TypeError after statsmodels 0.18 is released.

    Raises
    ------
    TypeError
        If `fmt`, `names` or `delimiter` has the wrong type.
    ValueError
        If `X` has more than 2 dimensions, or if `fmt` has the wrong number
        of formats.

        .. versionchanged:: 0.16.0

           A ValueError is raised for the wrong number of formats.
           Previously, an AttributeError was raised. The arguments are
           checked before the file is opened, so that an invalid argument
           does not truncate an existing file.

    See Also
    --------
    save : Save an array to a binary file in NumPy ``.npy`` format
    savez : Save several arrays into a ``.npz`` compressed archive

    Notes
    -----
    Further explanation of the `fmt` parameter
    (``%[flag]width[.precision]specifier``):

    flags:
        ``-`` : left justify

        ``+`` : Forces to precede result with + or -.

        ``0`` : Left pad the number with zeros instead of space (see width).

    width:
        Minimum number of characters to be printed. The value is not truncated
        if it has more characters.

    precision:
        - For integer specifiers (eg. ``d,i,o,x``), the minimum number of
          digits.
        - For ``e, E`` and ``f`` specifiers, the number of digits to print
          after the decimal point.
        - For ``g`` and ``G``, the maximum number of significant digits.
        - For ``s``, the maximum number of characters.

    specifiers:
        ``c`` : character

        ``d`` or ``i`` : signed decimal integer

        ``e`` or ``E`` : scientific notation with ``e`` or ``E``.

        ``f`` : decimal floating point

        ``g,G`` : use the shorter of ``e,E`` or ``f``

        ``o`` : signed octal

        ``s`` : str of characters

        ``u`` : unsigned decimal integer

        ``x,X`` : unsigned hexadecimal integer

    This explanation of ``fmt`` is not complete, for an exhaustive
    specification see [1]_.

    References
    ----------
    .. [1] `Format Specification Mini-Language
           <http://docs.python.org/library/string.html#
           format-specification-mini-language>`_, Python Documentation.

    Examples
    --------
    >>> from io import StringIO
    >>> import numpy as np
    >>> from statsmodels.iolib.api import savetxt
    >>> x = np.array([1.0, 2.0, 3.0])
    >>> y, z = 2 * x, 3 * x
    >>> out = StringIO()  # a file name can be used instead
    >>> savetxt(out, x, delimiter=',')   # x is an array
    >>> savetxt(out, (x,y,z))   # x,y,z equal sized 1D arrays
    >>> savetxt(out, x, fmt='%1.4e')   # use exponential notation
    """

    X = array_like(X, "X", dtype=None, maxdim=2)
    if np.iterable(fmt) and not isinstance(fmt, str):
        fmt = [string_like(f, "fmt", lower=False) for f in fmt]
    else:
        fmt = string_like(fmt, "fmt", lower=False)
    if names is not None:
        if not np.iterable(names):
            raise TypeError("names must be a sequence of str")
        names = [string_like(name, "names", lower=False) for name in names]

    # Handle 1-dimensional arrays
    if X.ndim == 1:
        # Common case -- 1d array of numbers
        if X.dtype.names is None:
            X = np.atleast_2d(X).T
            ncol = 1

        # Complex dtype -- each field indicates a separate column
        else:
            ncol = len(X.dtype.descr)
    else:
        ncol = X.shape[1]

    if names is not None and len(names) != ncol:
        warnings.warn(
            f"names has {len(names)} elements but X has {ncol} columns. "
            "A header with a different number of names than columns is "
            "deprecated and will raise a ValueError after statsmodels 0.18 "
            "is released.",
            FutureWarning,
            stacklevel=_stacklevel_outside_statsmodels(),
        )

    # `fmt` can be a string with multiple insertion points or a list of formats.
    # e.g., '%10.5f\t%10d' or ('%10.5f', '$10d')
    if not isinstance(fmt, str):
        if len(fmt) != ncol:
            raise ValueError(f"fmt has wrong shape.  {fmt!s}")
    elif fmt.count("%") != 1 and fmt.count("%") != ncol:
        raise ValueError(f"fmt has wrong number of % formats.  {fmt}")

    # handle names
    if names is None and X.dtype.names:
        names = list(X.dtype.names)

    # The delimiter joins a list of formats and the names. A multi-format
    # string and no names do not use it.
    delimiter_used = (
        names is not None or not isinstance(fmt, str) or fmt.count("%") == 1
    )
    try:
        delimiter = string_like(delimiter, "delimiter", lower=False)
    except TypeError:
        if delimiter_used:
            raise
        warnings.warn(
            "delimiter must be a str. A delimiter that is not a str and is "
            "not used is deprecated and will raise a TypeError after "
            "statsmodels 0.18 is released.",
            FutureWarning,
            stacklevel=_stacklevel_outside_statsmodels(),
        )

    if isinstance(fmt, str):
        format = delimiter.join([fmt] * ncol) if fmt.count("%") == 1 else fmt
    else:
        format = delimiter.join(fmt)

    with get_file_obj(fname, "w") as fh:
        if names is not None:
            fh.write(delimiter.join(names) + "\n")

        for row in X:
            fh.write(format % tuple(row) + "\n")
