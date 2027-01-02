"""Utilities for adding independent columns to design matrices"""

import warnings

import numpy as np

from statsmodels.tools.sm_exceptions import _stacklevel_outside_statsmodels


def add_indep(x, varnames, dtype=None):
    """
    Construct an array with independent columns

    .. deprecated:: 0.16.0

       ``add_indep`` is not used by statsmodels and will be removed after
       statsmodels 0.18 is released.

    Parameters
    ----------
    x : array_like
        Candidate columns. If `x` is a 2-dimensional ndarray, columns are
        assumed to represent variables and rows observations.
    varnames : list of str
        Names corresponding to the columns in `x`.
    dtype : dtype, optional
        dtype used to construct the output array. If omitted, uses the dtype
        of the first candidate column.

    Returns
    -------
    xout : ndarray
        Array containing only linearly independent columns.
    varnames_new : list of str
        Names of the retained columns.

    Notes
    -----
    `x` is either a list or tuple of candidate columns, or it is converted
    to a 2-dimensional array, for example from a DataFrame, in which each
    column is assumed to represent a variable with observations in rows.

    .. versionchanged:: 0.16.0

       A DataFrame and other array_like input that is not a list or tuple
       is converted to an array. A DataFrame was iterated, which gives its
       column labels instead of its columns, so the result was wrong for
       integer labels and other labels raised a KeyError.
    """
    warnings.warn(
        "add_indep is deprecated and will be removed after statsmodels 0.18 "
        "is released. It has no replacement.",
        FutureWarning,
        stacklevel=_stacklevel_outside_statsmodels(),
    )
    # TODO: this needs tests for subclasses

    if not isinstance(x, (list, tuple)):
        # the candidate variables are the columns of the array
        x = np.asarray(x).T

    nvars_orig = len(x)
    nobs = len(x[0])
    if not dtype:
        dtype = np.asarray(x[0]).dtype
    xout = np.zeros((nobs, nvars_orig), dtype=dtype)
    count = 0
    rank_old = 0
    varnames_new = []
    varnames_dropped = []
    for (xi, ni) in zip(x, varnames, strict=True):
        xout[:, count] = xi
        rank_new = np.linalg.matrix_rank(xout)
        if rank_new > rank_old:
            varnames_new.append(ni)
            rank_old = rank_new
            count += 1
        else:
            varnames_dropped.append(ni)

    return xout[:, :count], varnames_new
