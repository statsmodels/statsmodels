"""Compatibility functions for NumPy versions"""

import numpy as np
from packaging.version import Version, parse

from statsmodels._deprecated_names import VERSION_FLAG, deprecated_getattr

NP_VERSION = parse(np.__version__)
NP_LT_22 = NP_VERSION < Version("2.1.99")
# Flags of statsmodels 0.15, deprecated, see __getattr__
_NP_LT_2 = False
_NP_LT_24 = NP_VERSION < Version("2.3.99")

__all__ = [
    "NP_LT_22",
    "NP_VERSION",
    "inplace_reshape",
    "np_matrix_rank",
]


def inplace_reshape(arr: np.ndarray, shape: tuple[int, ...]) -> np.ndarray:
    """
    Reshape an array without copying its data

    Parameters
    ----------
    arr : ndarray
        The array to reshape. It is not changed.
    shape : tuple of int
        The new shape.

    Returns
    -------
    ndarray
        A view of `arr` with the new shape.

    Raises
    ------
    ValueError, AttributeError
        If the array cannot be reshaped without copying its data
        (AttributeError on NumPy < 2.1).
    """
    try:
        return arr.reshape(shape, copy=False)
    except TypeError:
        # NumPy < 2.1 has no copy keyword. Setting the shape of a view, not
        # of arr, leaves the caller's array unchanged, as reshape does
        view = arr.view()
        view.shape = shape
        return view


def np_matrix_rank(m, tol=None, hermitian=False) -> int:
    """
    numpy.linalg.matrix_rank that also accepts a matrix without columns

    Parameters
    ----------
    m : array_like
        The matrix.
    tol : float, optional
        Passed to numpy.linalg.matrix_rank.
    hermitian : bool, optional
        Passed to numpy.linalg.matrix_rank.

    Returns
    -------
    int
        The rank of `m`, 0 if it has no rows or no columns.

    Notes
    -----
    numpy.linalg.matrix_rank raises a ValueError for a matrix without rows
    or columns on NumPy < 2.3.
    """
    m = np.asarray(m)
    if m.ndim == 2 and 0 in m.shape:
        return 0
    return int(np.linalg.matrix_rank(m, tol=tol, hermitian=hermitian))


# statsmodels 0.15 had these, deprecated until 0.18
__getattr__ = deprecated_getattr(
    __name__,
    {
        "NP_LT_2": (
            "statsmodels.compat.numpy:_NP_LT_2",
            VERSION_FLAG,
        ),
        "NP_LT_24": (
            "statsmodels.compat.numpy:_NP_LT_24",
            VERSION_FLAG,
        ),
        "np_new_unique": ("numpy:unique", "Use numpy.unique instead."),
    },
)
