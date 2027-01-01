"""
Some measures for evaluation of prediction, tests and model selection

Created on Tue Nov 08 15:23:20 2011
Updated on Wed Jun 03 10:42:20 2020

Authors: Josef Perktold & Peter Prescott
License: BSD-3

"""
import datetime
import warnings

import numpy as np
from pandas import isna
from scipy import sparse

from statsmodels.tools._decorators import _returns_python_scalars
from statsmodels.tools._validation import array_like
from statsmodels.tools._validation.labels import _match_elementwise
from statsmodels.tools._validation.validation import _to_float
from statsmodels.tools.sm_exceptions import _stacklevel_outside_statsmodels


def _nan_reduction_result(arr, axis):
    """
    Explicit nan with the shape a reduction of `arr` over `axis` would give

    Used for empty inputs, where the underlying numpy reduction has no
    identity element. Returns a scalar when the reduction collapses the
    whole array, otherwise an array of nan with the remaining shape.

    Parameters
    ----------
    arr : ndarray
        The array whose reduced shape determines the shape of the result.
    axis : None or int
        The axis that would be reduced over.

    Returns
    -------
    float or ndarray
        ``nan`` if `axis` is None or `arr` is 1d, otherwise an array of
        ``nan`` with the shape that reducing `arr` over `axis` would give.
    """
    if axis is None or arr.ndim <= 1:
        return np.nan
    axis = axis % arr.ndim
    return np.full(arr.shape[:axis] + arr.shape[axis + 1 :], np.nan)


def _is_dates(x):
    """
    Check if `x` holds only dates or datetimes, none of them missing
    """
    values = np.asarray(x)
    return (
        values.dtype == object
        and values.size > 0
        and all(isinstance(v, datetime.date) and not isna(v) for v in values.flat)
    )


def _to_arrays(x1, x2, dates=False, sparse_kind=None):
    """
    Convert x1 and x2 to floating point arrays

    Parameters
    ----------
    x1, x2 : array_like
        The inputs of the function that called this one.
    dates : bool, optional
        Keep object arrays of dates, which is deprecated.
    sparse_kind : {None, "array", "any"}, optional
        Convert SciPy sparse arrays, or with "any" also sparse matrices, to
        dense arrays, which is deprecated.

    Returns
    -------
    x1, x2 : ndarray
        The converted inputs.
    """
    try:
        return (
            array_like(x1, "x1", mindim=None),
            array_like(x2, "x2", mindim=None),
        )
    except (TypeError, ValueError):
        # inputs with a correct result before 0.16.0
        if dates and _is_dates(x1) and _is_dates(x2):
            warnings.warn(
                "Dates in object inputs are deprecated and will raise a "
                "TypeError in statsmodels 0.18. Their differences are used, "
                "and the result is a timedelta. Pass datetime64 arrays "
                "converted to numbers, such as the days from a reference date.",
                FutureWarning,
                stacklevel=_stacklevel_outside_statsmodels(),
            )
            return np.asarray(x1), np.asarray(x2)
        if (
            sparse_kind is not None
            and sparse.issparse(x1)
            and sparse.issparse(x2)
            and x1.shape == x2.shape
            # ** of a sparse matrix is the matrix power
            and (
                sparse_kind == "any"
                or not (sparse.isspmatrix(x1) or sparse.isspmatrix(x2))
            )
        ):
            warnings.warn(
                "SciPy sparse inputs are deprecated and will raise a "
                "ValueError in statsmodels 0.18. They are converted to dense "
                "arrays. Pass x1.toarray() and x2.toarray() instead.",
                FutureWarning,
                stacklevel=_stacklevel_outside_statsmodels(),
            )
            return _to_arrays(x1.toarray(), x2.toarray())
        raise


@_returns_python_scalars
def mse(x1, x2, axis=0):
    """
    Mean squared error

    Parameters
    ----------
    x1, x2 : array_like
       The performance measure depends on the difference between these two
       arrays.
    axis : int, optional
       axis along which the summary statistic is calculated

    Returns
    -------
    mse : ndarray or float
       mean squared error along given axis.

    Notes
    -----
    If ``x1`` and ``x2`` have different shapes, then they need to broadcast.
    The inputs are converted to floating point ndarrays, so a subclass of
    ndarray such as ``numpy.matrix`` or a masked array is converted as
    ``numpy.asarray`` does.

    .. versionchanged:: 0.16.0

       Integer and boolean inputs are now converted to float64, so results for
       narrow integer types such as int16 and uint8 are no longer wrong.

    .. deprecated:: 0.16.0

       A Series or DataFrame ``x2`` is paired with ``x1`` by position, with
       a ``LabelMatchingWarning`` where matching it by label would change
       the result. After statsmodels 0.18 is released, its index and the
       columns of a DataFrame are matched to those of ``x1``, as they are
       now with the option ``future.match_labels`` (see
       :ref:`labelled_inputs`).

    .. deprecated:: 0.16.0

       Two SciPy sparse arrays of the same shape are converted to dense arrays
       with a ``FutureWarning``. They will raise a ``ValueError`` in
       statsmodels 0.18.

    """
    x1, x2 = _match_elementwise(
        x1, x2, names=["x1", "x2"], func="mse", same_shape=True
    ).arrays
    return _mse(x1, x2, axis)


def _mse(x1, x2, axis):
    x1, x2 = _to_arrays(x1, x2, sparse_kind="array")
    return np.mean((x1 - x2) ** 2, axis=axis)


@_returns_python_scalars
def rmse(x1, x2, axis=0):
    """
    Root mean squared error

    Parameters
    ----------
    x1, x2 : array_like
       The performance measure depends on the difference between these two
       arrays.
    axis : int, optional
       axis along which the summary statistic is calculated

    Returns
    -------
    rmse : ndarray or float
       root mean squared error along given axis.

    Notes
    -----
    If ``x1`` and ``x2`` have different shapes, then they need to broadcast.
    The inputs are converted to floating point ndarrays, so a subclass of
    ndarray such as ``numpy.matrix`` or a masked array is converted as
    ``numpy.asarray`` does.

    .. versionchanged:: 0.16.0

       Integer and boolean inputs are now converted to float64, so results for
       narrow integer types such as int16 and uint8 are no longer wrong.

    .. deprecated:: 0.16.0

       A Series or DataFrame ``x2`` is paired with ``x1`` by position, with
       a ``LabelMatchingWarning`` where matching it by label would change
       the result. After statsmodels 0.18 is released, its index and the
       columns of a DataFrame are matched to those of ``x1``, as they are
       now with the option ``future.match_labels`` (see
       :ref:`labelled_inputs`).

    .. deprecated:: 0.16.0

       Two SciPy sparse arrays of the same shape are converted to dense arrays
       with a ``FutureWarning``. They will raise a ``ValueError`` in
       statsmodels 0.18.

    """
    x1, x2 = _match_elementwise(
        x1, x2, names=["x1", "x2"], func="rmse", same_shape=True
    ).arrays
    return np.sqrt(_mse(x1, x2, axis))


@_returns_python_scalars
def rmspe(y, y_hat, axis=0, zeros=np.nan):
    """
    Root Mean Squared Percentage Error

    Parameters
    ----------
    y : array_like
      The actual value.
    y_hat : array_like
       The predicted value.
    axis : int, optional
       Axis along which the summary statistic is calculated
    zeros : float, optional
       Value to assign to error where y is zero. Default is nan.

    Returns
    -------
    rmspe : ndarray or float
       Root Mean Squared Percentage Error along given axis, in percent.
       Computed as ``100 * sqrt(mean(((y - y_hat) / y) ** 2))``.

    Notes
    -----
    The inputs are converted to floating point ndarrays, so a subclass of
    ndarray such as ``numpy.matrix`` or a masked array is converted as
    ``numpy.asarray`` does.

    .. versionchanged:: 0.16.0

       Integer and boolean inputs are now converted to float64, so results for
       narrow integer types such as int16 and uint8 are no longer wrong.

    .. versionchanged:: 0.16.0

       The factor of 100 was incorrectly applied inside the square root,
       producing results that were ``sqrt(100)`` times too small.  Results
       are now 10 times larger than in previous versions.

    .. deprecated:: 0.16.0

       A Series or DataFrame ``y_hat`` is paired with ``y`` by position, with a
       ``LabelMatchingWarning`` where matching it by label would change
       the result. After statsmodels 0.18 is released, its index and the
       columns of a DataFrame are matched to those of ``y``, as they are
       now with the option ``future.match_labels`` (see
       :ref:`labelled_inputs`).

    """
    y, y_hat = _match_elementwise(
        y, y_hat, names=["y", "y_hat"], func="rmspe", same_shape=True
    ).arrays
    y_hat = array_like(y_hat, "y_hat", mindim=None)
    y = array_like(y, "y", mindim=None)
    error = y - y_hat
    loc = y != 0
    loc = loc.ravel()
    percentage_error = np.full_like(error, zeros)
    percentage_error.flat[loc] = error.flat[loc] / y.flat[loc]
    return np.sqrt(np.nanmean(percentage_error ** 2, axis=axis)) * 100


@_returns_python_scalars
def maxabs(x1, x2, axis=0):
    """
    Maximum absolute error

    Parameters
    ----------
    x1, x2 : array_like
       The performance measure depends on the difference between these two
       arrays.
    axis : int, optional
       axis along which the summary statistic is calculated

    Returns
    -------
    maxabs : ndarray or float
       maximum absolute difference along given axis.

    Notes
    -----
    If ``x1`` and ``x2`` have different shapes, then they need to broadcast.
    The inputs are converted to floating point ndarrays, so a subclass of
    ndarray such as ``numpy.matrix`` or a masked array is converted as
    ``numpy.asarray`` does.

    .. versionchanged:: 0.16.0

       Integer and boolean inputs are now converted to float64, so results for
       narrow integer types such as int16 and uint8 are no longer wrong.

    .. deprecated:: 0.16.0

       A Series or DataFrame ``x2`` is paired with ``x1`` by position, with
       a ``LabelMatchingWarning`` where matching it by label would change
       the result. After statsmodels 0.18 is released, its index and the
       columns of a DataFrame are matched to those of ``x1``, as they are
       now with the option ``future.match_labels`` (see
       :ref:`labelled_inputs`).

    .. deprecated:: 0.16.0

       Object inputs that hold only :class:`datetime.date` or
       :class:`datetime.datetime` values, such as a
       :class:`pandas.Timestamp`, give a timedelta result and a
       ``FutureWarning``. They will raise a ``TypeError`` in statsmodels
       0.18.

    .. deprecated:: 0.16.0

       Two SciPy sparse arrays or matrices of the same shape are converted to dense arrays
       with a ``FutureWarning``. They will raise a ``ValueError`` in
       statsmodels 0.18.

    """
    x1, x2 = _match_elementwise(
        x1, x2, names=["x1", "x2"], func="maxabs", same_shape=True
    ).arrays
    x1, x2 = _to_arrays(x1, x2, dates=True, sparse_kind="any")
    absdiff = np.abs(x1 - x2)
    if absdiff.size == 0:
        # np.max has no identity element for an empty input
        return _nan_reduction_result(absdiff, axis)
    return np.max(absdiff, axis=axis)


@_returns_python_scalars
def meanabs(x1, x2, axis=0):
    """
    Mean absolute error

    Parameters
    ----------
    x1, x2 : array_like
       The performance measure depends on the difference between these two
       arrays.
    axis : int, optional
       axis along which the summary statistic is calculated

    Returns
    -------
    meanabs : ndarray or float
       mean absolute difference along given axis.

    Notes
    -----
    If ``x1`` and ``x2`` have different shapes, then they need to broadcast.
    The inputs are converted to floating point ndarrays, so a subclass of
    ndarray such as ``numpy.matrix`` or a masked array is converted as
    ``numpy.asarray`` does.

    .. versionchanged:: 0.16.0

       Integer and boolean inputs are now converted to float64, so results for
       narrow integer types such as int16 and uint8 are no longer wrong.

    .. deprecated:: 0.16.0

       A Series or DataFrame ``x2`` is paired with ``x1`` by position, with
       a ``LabelMatchingWarning`` where matching it by label would change
       the result. After statsmodels 0.18 is released, its index and the
       columns of a DataFrame are matched to those of ``x1``, as they are
       now with the option ``future.match_labels`` (see
       :ref:`labelled_inputs`).

    .. deprecated:: 0.16.0

       Object inputs that hold only :class:`datetime.date` or
       :class:`datetime.datetime` values, such as a
       :class:`pandas.Timestamp`, give a timedelta result and a
       ``FutureWarning``. They will raise a ``TypeError`` in statsmodels
       0.18.

    .. deprecated:: 0.16.0

       Two SciPy sparse arrays or matrices of the same shape are converted to dense arrays
       with a ``FutureWarning``. They will raise a ``ValueError`` in
       statsmodels 0.18.

    """
    x1, x2 = _match_elementwise(
        x1, x2, names=["x1", "x2"], func="meanabs", same_shape=True
    ).arrays
    x1, x2 = _to_arrays(x1, x2, dates=True, sparse_kind="any")
    return np.mean(np.abs(x1 - x2), axis=axis)


@_returns_python_scalars
def medianabs(x1, x2, axis=0):
    """
    Median absolute error

    Parameters
    ----------
    x1, x2 : array_like
       The performance measure depends on the difference between these two
       arrays.
    axis : int, optional
       axis along which the summary statistic is calculated

    Returns
    -------
    medianabs : ndarray or float
       median absolute difference along given axis.

    Notes
    -----
    If ``x1`` and ``x2`` have different shapes, then they need to broadcast.
    The inputs are converted to floating point ndarrays, so a subclass of
    ndarray such as ``numpy.matrix`` or a masked array is converted as
    ``numpy.asarray`` does.

    .. versionchanged:: 0.16.0

       Integer and boolean inputs are now converted to float64, so results for
       narrow integer types such as int16 and uint8 are no longer wrong.

    .. deprecated:: 0.16.0

       A Series or DataFrame ``x2`` is paired with ``x1`` by position, with
       a ``LabelMatchingWarning`` where matching it by label would change
       the result. After statsmodels 0.18 is released, its index and the
       columns of a DataFrame are matched to those of ``x1``, as they are
       now with the option ``future.match_labels`` (see
       :ref:`labelled_inputs`).

    .. deprecated:: 0.16.0

       Object inputs that hold only :class:`datetime.date` or
       :class:`datetime.datetime` values, such as a
       :class:`pandas.Timestamp`, give a timedelta result and a
       ``FutureWarning``. They will raise a ``TypeError`` in statsmodels
       0.18.

    """
    x1, x2 = _match_elementwise(
        x1, x2, names=["x1", "x2"], func="medianabs", same_shape=True
    ).arrays
    x1, x2 = _to_arrays(x1, x2, dates=True)
    return np.median(np.abs(x1 - x2), axis=axis)


@_returns_python_scalars
def bias(x1, x2, axis=0):
    """
    bias, mean error

    Parameters
    ----------
    x1, x2 : array_like
       The performance measure depends on the difference between these two
       arrays.
    axis : int, optional
       axis along which the summary statistic is calculated

    Returns
    -------
    bias : ndarray or float
       bias, or mean difference along given axis.

    Notes
    -----
    If ``x1`` and ``x2`` have different shapes, then they need to broadcast.
    The inputs are converted to floating point ndarrays, so a subclass of
    ndarray such as ``numpy.matrix`` or a masked array is converted as
    ``numpy.asarray`` does.

    .. versionchanged:: 0.16.0

       Integer and boolean inputs are now converted to float64, so results for
       narrow integer types such as int16 and uint8 are no longer wrong.

    .. deprecated:: 0.16.0

       A Series or DataFrame ``x2`` is paired with ``x1`` by position, with
       a ``LabelMatchingWarning`` where matching it by label would change
       the result. After statsmodels 0.18 is released, its index and the
       columns of a DataFrame are matched to those of ``x1``, as they are
       now with the option ``future.match_labels`` (see
       :ref:`labelled_inputs`).

    .. deprecated:: 0.16.0

       Object inputs that hold only :class:`datetime.date` or
       :class:`datetime.datetime` values, such as a
       :class:`pandas.Timestamp`, give a timedelta result and a
       ``FutureWarning``. They will raise a ``TypeError`` in statsmodels
       0.18.

    .. deprecated:: 0.16.0

       Two SciPy sparse arrays or matrices of the same shape are converted to dense arrays
       with a ``FutureWarning``. They will raise a ``ValueError`` in
       statsmodels 0.18.

    """
    x1, x2 = _match_elementwise(
        x1, x2, names=["x1", "x2"], func="bias", same_shape=True
    ).arrays
    x1, x2 = _to_arrays(x1, x2, dates=True, sparse_kind="any")
    return np.mean(x1 - x2, axis=axis)


@_returns_python_scalars
def medianbias(x1, x2, axis=0):
    """
    Median bias, median error

    Parameters
    ----------
    x1, x2 : array_like
       The performance measure depends on the difference between these two
       arrays.
    axis : int, optional
       axis along which the summary statistic is calculated

    Returns
    -------
    medianbias : ndarray or float
       median bias, or median difference along given axis.

    Notes
    -----
    If ``x1`` and ``x2`` have different shapes, then they need to broadcast.
    The inputs are converted to floating point ndarrays, so a subclass of
    ndarray such as ``numpy.matrix`` or a masked array is converted as
    ``numpy.asarray`` does.

    .. versionchanged:: 0.16.0

       Integer and boolean inputs are now converted to float64, so results for
       narrow integer types such as int16 and uint8 are no longer wrong.

    .. deprecated:: 0.16.0

       A Series or DataFrame ``x2`` is paired with ``x1`` by position, with
       a ``LabelMatchingWarning`` where matching it by label would change
       the result. After statsmodels 0.18 is released, its index and the
       columns of a DataFrame are matched to those of ``x1``, as they are
       now with the option ``future.match_labels`` (see
       :ref:`labelled_inputs`).

    .. deprecated:: 0.16.0

       Object inputs that hold only :class:`datetime.date` or
       :class:`datetime.datetime` values, such as a
       :class:`pandas.Timestamp`, give a timedelta result and a
       ``FutureWarning``. They will raise a ``TypeError`` in statsmodels
       0.18.

    """
    x1, x2 = _match_elementwise(
        x1, x2, names=["x1", "x2"], func="medianbias", same_shape=True
    ).arrays
    x1, x2 = _to_arrays(x1, x2, dates=True)
    return np.median(x1 - x2, axis=axis)


@_returns_python_scalars
def vare(x1, x2, ddof=0, axis=0):
    """
    Variance of error

    Parameters
    ----------
    x1, x2 : array_like
       The performance measure depends on the difference between these two
       arrays.
    ddof : int, optional
       Delta degrees of freedom used in the variance calculation.
    axis : int, optional
       axis along which the summary statistic is calculated

    Returns
    -------
    vare : ndarray or float
       variance of difference along given axis.

    Notes
    -----
    If ``x1`` and ``x2`` have different shapes, then they need to broadcast.
    The inputs are converted to floating point ndarrays, so a subclass of
    ndarray such as ``numpy.matrix`` or a masked array is converted as
    ``numpy.asarray`` does.

    .. versionchanged:: 0.16.0

       Integer and boolean inputs are now converted to float64, so results for
       narrow integer types such as int16 and uint8 are no longer wrong.

    .. deprecated:: 0.16.0

       A Series or DataFrame ``x2`` is paired with ``x1`` by position, with
       a ``LabelMatchingWarning`` where matching it by label would change
       the result. After statsmodels 0.18 is released, its index and the
       columns of a DataFrame are matched to those of ``x1``, as they are
       now with the option ``future.match_labels`` (see
       :ref:`labelled_inputs`).

    """
    x1, x2 = _match_elementwise(
        x1, x2, names=["x1", "x2"], func="vare", same_shape=True
    ).arrays
    x1 = array_like(x1, "x1", mindim=None)
    x2 = array_like(x2, "x2", mindim=None)
    return np.var(x1 - x2, ddof=ddof, axis=axis)


@_returns_python_scalars
def stde(x1, x2, ddof=0, axis=0):
    """
    Standard deviation of error

    Parameters
    ----------
    x1, x2 : array_like
       The performance measure depends on the difference between these two
       arrays.
    ddof : int, optional
       Delta degrees of freedom used in the standard deviation calculation.
    axis : int, optional
       axis along which the summary statistic is calculated

    Returns
    -------
    stde : ndarray or float
       standard deviation of difference along given axis.

    Notes
    -----
    If ``x1`` and ``x2`` have different shapes, then they need to broadcast.
    The inputs are converted to floating point ndarrays, so a subclass of
    ndarray such as ``numpy.matrix`` or a masked array is converted as
    ``numpy.asarray`` does.

    .. versionchanged:: 0.16.0

       Integer and boolean inputs are now converted to float64, so results for
       narrow integer types such as int16 and uint8 are no longer wrong.

    .. deprecated:: 0.16.0

       A Series or DataFrame ``x2`` is paired with ``x1`` by position, with
       a ``LabelMatchingWarning`` where matching it by label would change
       the result. After statsmodels 0.18 is released, its index and the
       columns of a DataFrame are matched to those of ``x1``, as they are
       now with the option ``future.match_labels`` (see
       :ref:`labelled_inputs`).

    """
    x1, x2 = _match_elementwise(
        x1, x2, names=["x1", "x2"], func="stde", same_shape=True
    ).arrays
    x1 = array_like(x1, "x1", mindim=None)
    x2 = array_like(x2, "x2", mindim=None)
    return np.std(x1 - x2, ddof=ddof, axis=axis)


@_returns_python_scalars
def iqr(x1, x2, axis=0):
    """
    Interquartile range of error

    Parameters
    ----------
    x1 : array_like
       One of the inputs into the IQR calculation.
    x2 : array_like
       The other input into the IQR calculation.
    axis : int or None, optional
       Axis along which the summary statistic is calculated. If None, the
       differences are flattened and the interquartile range of all of them
       is returned.

    Returns
    -------
    iqr : float or ndarray of float
       Interquartile range along given axis.

    Notes
    -----
    If ``x1`` and ``x2`` have different shapes, then they must broadcast.
    The quartiles are those of the broadcast difference ``x1 - x2``.

    The result is the difference between the order statistics at the 0-based
    positions ``round((n - 1) * 0.75)`` and ``round((n - 1) * 0.25)`` of the
    ``n`` sorted errors ``x1 - x2``, where the rounding of a tie is to the
    even integer. There is no interpolation. This equals the difference
    between the quartiles of R's ``IQR(type = 7)`` and of ``numpy.percentile``
    with the default method if ``n = 1 (mod 4)``, where both positions are
    integers. For other ``n``, for example 6 or 10, the results generally
    differ.

    .. versionchanged:: 0.16.0

       Inputs that are broadcast, an ``x1`` of length 1 or a scalar ``x1``,
       and ``axis=None`` with ``x1`` and ``x2`` of different shapes, now use
       the broadcast difference. They used to return 0 (length 1), or raise
       an error (scalar, and different shapes with ``axis=None``).
       Singleton dimensions that are not reduced are preserved.

       Integer and boolean inputs are now converted to float64, so results for
       narrow integer types such as int16 and uint8 are no longer wrong.

    .. deprecated:: 0.16.0

       A Series or DataFrame ``x2`` is paired with ``x1`` by position, with
       a ``LabelMatchingWarning`` where matching it by label would change
       the result. After statsmodels 0.18 is released, its index and the
       columns of a DataFrame are matched to those of ``x1``, as they are
       now with the option ``future.match_labels`` (see
       :ref:`labelled_inputs`).

    .. deprecated:: 0.16.0

       Object inputs that hold only :class:`datetime.date` or
       :class:`datetime.datetime` values, such as a
       :class:`pandas.Timestamp`, give a timedelta result and a
       ``FutureWarning``. They will raise a ``TypeError`` in statsmodels
       0.18.

    """
    x1, x2 = _match_elementwise(
        x1, x2, names=["x1", "x2"], func="iqr", same_shape=True
    ).arrays
    x1, x2 = _to_arrays(x1, x2, dates=True)
    xdiff = x1 - x2
    if axis is None:
        xdiff = xdiff.ravel()
        axis = 0
    xdiff = np.sort(xdiff, axis=axis)
    # the number of errors, x1 alone can be smaller if the inputs broadcast
    nobs = xdiff.shape[axis]
    if nobs == 0:
        # no observations to take quantiles of
        return _nan_reduction_result(xdiff, axis)
    idx = np.round((nobs - 1) * np.array([0.25, 0.75])).astype(int)
    sl = [slice(None)] * xdiff.ndim
    sl[axis] = idx
    iqr = np.diff(xdiff[tuple(sl)], axis=axis)
    iqr = np.squeeze(iqr, axis=axis)  # drop the reduced dimension only
    return iqr


# Information Criteria
# ---------------------


@_returns_python_scalars
def aic(llf, nobs, df_modelwc):
    """
    Akaike information criterion

    Parameters
    ----------
    llf : float, ndarray or Series
        value of the loglikelihood
    nobs : int
        number of observations
    df_modelwc : int
        number of parameters including constant

    Returns
    -------
    aic : float, ndarray or Series
        information criterion

    References
    ----------
    https://en.wikipedia.org/wiki/Akaike_information_criterion

    """
    return -2.0 * llf + 2.0 * df_modelwc


@_returns_python_scalars
def aicc(llf, nobs, df_modelwc):
    """
    Akaike information criterion (AIC) with small sample correction

    Parameters
    ----------
    llf : float, ndarray or Series
        value of the loglikelihood
    nobs : int
        number of observations
    df_modelwc : int
        number of parameters including constant

    Returns
    -------
    aicc : float, ndarray or Series
        information criterion

    Notes
    -----
    Returns +inf if the effective degrees of freedom, defined as
    ``nobs - df_modelwc - 1.0``, is <= 0, with the type and shape of `llf`.

    .. versionchanged:: 0.16.0

       An ndarray or Series `llf` gives an ndarray or Series of +inf when
       the effective degrees of freedom are <= 0. A float +inf was
       returned. A nan `llf` gives nan, as when the degrees of freedom are
       positive.

    References
    ----------
    https://en.wikipedia.org/wiki/Akaike_information_criterion#AICc

    """
    dof_eff = nobs - df_modelwc - 1.0
    if dof_eff > 0:
        return -2.0 * llf + 2.0 * df_modelwc * nobs / dof_eff
    else:
        # the correction is +inf; adding it keeps the type and shape of llf
        return -2.0 * llf + np.inf


@_returns_python_scalars
def bic(llf, nobs, df_modelwc):
    """
    Bayesian information criterion (BIC) or Schwarz criterion

    Parameters
    ----------
    llf : float, ndarray or Series
        value of the loglikelihood
    nobs : int
        number of observations
    df_modelwc : int
        number of parameters including constant

    Returns
    -------
    bic : float, ndarray or Series
        information criterion

    Notes
    -----
    .. versionchanged:: 0.16.0

       An integer `nobs`, such as an int8 or uint8 NumPy integer, is converted to
       double. Its log was half precision.

    References
    ----------
    https://en.wikipedia.org/wiki/Bayesian_information_criterion

    """
    nobs = _to_float(nobs)
    return -2.0 * llf + np.log(nobs) * df_modelwc


@_returns_python_scalars
def hqic(llf, nobs, df_modelwc):
    """
    Hannan-Quinn information criterion (HQC)

    Parameters
    ----------
    llf : float, ndarray or Series
        value of the loglikelihood
    nobs : int
        number of observations
    df_modelwc : int
        number of parameters including constant

    Returns
    -------
    hqic : float, ndarray or Series
        information criterion

    Notes
    -----
    .. versionchanged:: 0.16.0

       An integer `nobs`, such as an int8 or uint8 NumPy integer, is converted to
       double. Its log was half precision.

    References
    ----------
    Wikipedia does not say much

    """
    nobs = _to_float(nobs)
    return -2.0 * llf + 2 * np.log(np.log(nobs)) * df_modelwc


# IC based on residual sigma


@_returns_python_scalars
def aic_sigma(sigma2, nobs, df_modelwc, islog=False):
    r"""
    Akaike information criterion

    Parameters
    ----------
    sigma2 : float, ndarray or Series
        estimate of the residual variance or determinant of Sigma_hat in the
        multivariate case. If islog is true, then it is assumed that sigma
        is already log-ed, for example logdetSigma.
    nobs : int
        number of observations
    df_modelwc : int
        number of parameters including constant
    islog : bool, optional
        If True, `sigma2` is already log-transformed.

    Returns
    -------
    aic : float, ndarray or Series
        information criterion

    Notes
    -----
    A constant has been dropped in comparison to the loglikelihood base
    information criteria. The information criteria should be used to compare
    only comparable models.

    For example, AIC is defined in terms of the loglikelihood as

    :math:`-2 llf + 2 k`

    in terms of :math:`\hat{\sigma}^2`

    :math:`log(\hat{\sigma}^2) + 2 k / n`

    in terms of the determinant of :math:`\hat{\Sigma}`

    :math:`log(\|\hat{\Sigma}\|) + 2 k / n`

    Note: In our definition we do not divide by n in the log-likelihood
    version.

    See, for example, lecture notes by Herman Bierens.

    .. versionchanged:: 0.16.0

       Integer and boolean `sigma2` is converted to double. Its log was half precision
       for int8 and uint8 values.

    References
    ----------
    https://en.wikipedia.org/wiki/Akaike_information_criterion

    """
    if not islog:
        sigma2 = np.log(_to_float(sigma2))
    return sigma2 + aic(0, nobs, df_modelwc) / nobs


@_returns_python_scalars
def aicc_sigma(sigma2, nobs, df_modelwc, islog=False):
    """
    Akaike information criterion (AIC) with small sample correction

    Parameters
    ----------
    sigma2 : float, ndarray or Series
        estimate of the residual variance or determinant of Sigma_hat in the
        multivariate case. If islog is true, then it is assumed that sigma
        is already log-ed, for example logdetSigma.
    nobs : int
        number of observations
    df_modelwc : int
        number of parameters including constant
    islog : bool, optional
        If True, `sigma2` is already log-transformed.

    Returns
    -------
    aicc : float, ndarray or Series
        information criterion

    Notes
    -----
    A constant has been dropped in comparison to the loglikelihood base
    information criteria. These should be used to compare for comparable
    models.

    .. versionchanged:: 0.16.0

       Integer and boolean `sigma2` is converted to double. Its log was half precision
       for int8 and uint8 values.

    References
    ----------
    https://en.wikipedia.org/wiki/Akaike_information_criterion#AICc

    """
    if not islog:
        sigma2 = np.log(_to_float(sigma2))
    return sigma2 + aicc(0, nobs, df_modelwc) / nobs


@_returns_python_scalars
def bic_sigma(sigma2, nobs, df_modelwc, islog=False):
    """
    Bayesian information criterion (BIC) or Schwarz criterion

    Parameters
    ----------
    sigma2 : float, ndarray or Series
        estimate of the residual variance or determinant of Sigma_hat in the
        multivariate case. If islog is true, then it is assumed that sigma
        is already log-ed, for example logdetSigma.
    nobs : int
        number of observations
    df_modelwc : int
        number of parameters including constant
    islog : bool, optional
        If True, `sigma2` is already log-transformed.

    Returns
    -------
    bic : float, ndarray or Series
        information criterion

    Notes
    -----
    A constant has been dropped in comparison to the loglikelihood base
    information criteria. These should be used to compare for comparable
    models.

    .. versionchanged:: 0.16.0

       Integer and boolean `sigma2` and an integer `nobs`, such as an int8 or uint8
       NumPy integer, are converted to double. Their log was half precision for int8 and
       uint8 values.

    References
    ----------
    https://en.wikipedia.org/wiki/Bayesian_information_criterion

    """
    if not islog:
        sigma2 = np.log(_to_float(sigma2))
    return sigma2 + bic(0, nobs, df_modelwc) / nobs


@_returns_python_scalars
def hqic_sigma(sigma2, nobs, df_modelwc, islog=False):
    """
    Hannan-Quinn information criterion (HQC)

    Parameters
    ----------
    sigma2 : float, ndarray or Series
        estimate of the residual variance or determinant of Sigma_hat in the
        multivariate case. If islog is true, then it is assumed that sigma
        is already log-ed, for example logdetSigma.
    nobs : int
        number of observations
    df_modelwc : int
        number of parameters including constant
    islog : bool, optional
        If True, `sigma2` is already log-transformed.

    Returns
    -------
    hqic : float, ndarray or Series
        information criterion

    Notes
    -----
    A constant has been dropped in comparison to the loglikelihood base
    information criteria. These should be used to compare for comparable
    models.

    .. versionchanged:: 0.16.0

       Integer and boolean `sigma2` and an integer `nobs`, such as an int8 or uint8
       NumPy integer, are converted to double. Their log was half precision for int8 and
       uint8 values.

    References
    ----------
    xxx

    """
    if not islog:
        sigma2 = np.log(_to_float(sigma2))
    return sigma2 + hqic(0, nobs, df_modelwc) / nobs


# from var_model.py, VAR only? separates neqs and k_vars per equation
# def fpe_sigma():
#     ((nobs + self.df_model) / self.df_resid) ** neqs * np.exp(ld)


__all__ = [
    "aic",
    "aic_sigma",
    "aicc",
    "aicc_sigma",
    "bias",
    "bic",
    "bic_sigma",
    "hqic",
    "hqic_sigma",
    "iqr",
    "maxabs",
    "meanabs",
    "medianabs",
    "medianbias",
    "mse",
    "rmse",
    "rmspe",
    "stde",
    "vare",
]
