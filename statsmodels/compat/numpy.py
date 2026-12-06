"""Compatibility functions for NumPy versions"""

import numpy as np
from packaging.version import Version, parse

__all__ = [
    "NP_LT_24",
    "inplace_reshape",
]

NP_LT_24 = parse(np.__version__) < Version("2.3.99")


def inplace_reshape(arr: np.ndarray, shape: tuple[int, ...]) -> np.ndarray:
    """
    Reshape an array without copying its data

    Parameters
    ----------
    arr : ndarray
        The array to reshape. It is not changed.
    shape : tuple[int, ...]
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
