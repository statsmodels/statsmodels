"""
Decorators for validating function arguments

.. deprecated:: 0.16.0

   This module is not used by statsmodels and will be removed in
   statsmodels 0.17.0. Call :func:`statsmodels.tools.validation.array_like`
   in the function instead.
"""

from functools import wraps
import warnings

import numpy as np

import statsmodels.tools.validation.validation as v

warnings.warn(
    "statsmodels.tools.validation.decorators is deprecated and will be "
    "removed in statsmodels 0.17.0. Call "
    "statsmodels.tools.validation.array_like in the function instead.",
    FutureWarning,
    stacklevel=2,
)


def array_like(
    pos,
    name,
    dtype=np.double,
    ndim=None,
    maxdim=None,
    shape=None,
    order="C",
    contiguous=False,
):
    """
    Decorate a function argument with array_like validation

    Parameters
    ----------
    pos : int
        Positional argument index to validate.
    name : str
        Argument name to use in exceptions and keyword lookup.
    dtype : dtype, optional
        Required dtype.
    ndim : int or None, optional
        Required number of dimensions.
    maxdim : int or None, optional
        Maximum allowed number of dimensions.
    shape : tuple or None, optional
        Required shape.
    order : {"C", "F"}, optional
        Required memory order.
    contiguous : bool, optional
        Whether to require contiguous memory.

    """

    def inner(func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            if pos < len(args):
                arg = args[pos]
                arg = v.array_like(
                    arg, name, dtype, ndim, maxdim, shape, order, contiguous
                )
                if pos == 0:
                    args = (arg, *args[1:])
                else:
                    args = (*args[:pos], arg, *args[pos + 1 :])
            else:
                arg = kwargs[name]
                arg = v.array_like(
                    arg, name, dtype, ndim, maxdim, shape, order, contiguous
                )
                kwargs[name] = arg

            return func(*args, **kwargs)

        return wrapper

    return inner
