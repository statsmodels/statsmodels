"""using scipy signal and numpy correlate to calculate some time series
statistics

original developer notes

see also scikits.timeseries  (movstat is partially inspired by it)
added 2009-08-29
timeseries moving stats are in c, autocorrelation similar to here
I thought I saw moving stats somewhere in python, maybe not)


TODO

moving statistics
- filters do not handle boundary conditions nicely (correctly ?)
e.g., minimum order filter uses 0 for out of bounds value
-> append and prepend with last resp. first value
- enhance for nd arrays, with axis = 0



Note: Equivalence for 1D signals

>>> import numpy as np
>>> from scipy import ndimage, signal
>>> x = np.arange(10)
>>> np.all(signal.correlate(x, [1, 1, 1], "valid") == np.correlate(x, [1, 1, 1]))
np.True_
>>> np.all(ndimage.correlate(x, [1, 1, 1], origin=-1)[:-3+1]
...        == np.correlate(x, [1, 1, 1]))
np.True_

# multidimensional, but, it looks like it uses common filter across time series, no VAR
ndimage.correlate(np.vstack([x,x]), np.array([[1,1,1],[0,0,0]]), origin=(0, 1))
ndimage.correlate(x, [1,1,1], origin=1)
ndimage.correlate(np.vstack([x,x]), np.full((2, 3), 0.5), origin=(0, 1))

>>> np.all(ndimage.correlate(np.vstack([x, x]), np.array([[1, 1, 1], [0, 0, 0]]),
...                          origin=(0, 1))[0]
...        == ndimage.correlate(x, [1, 1, 1], origin=1))
np.True_
>>> np.all(ndimage.correlate(np.vstack([x, x]), np.full((2, 3), 0.5),
...                          origin=(0, 1))[0]
...        == ndimage.correlate(x, [1, 1, 1], origin=1))
np.True_

update
2009-09-06: cosmetic changes, rearrangements
"""

import warnings

import numpy as np
from scipy import signal

from statsmodels.tools.sm_exceptions import _stacklevel_outside_statsmodels


def _deprecated(name, replacement):
    warnings.warn(
        f"statsmodels.sandbox.tsa.movstat.{name} is deprecated and will be "
        f"removed in statsmodels 0.18.0. Use {replacement} "
        "instead.",
        FutureWarning,
        stacklevel=_stacklevel_outside_statsmodels(),
    )


def expandarr(x, k):
    """
    Pad an array with its first and last value

    .. deprecated:: 0.16.0

       ``expandarr`` is deprecated and will be removed in statsmodels
       0.18.0. Use :func:`numpy.pad` with ``mode="edge"``
       instead.

    Parameters
    ----------
    x : array_like
        1-d array, or 2-d array that is padded along the rows.
    k : int
        The number of values added at each end.

    Returns
    -------
    ndarray
        The padded array, with ``2 * k`` more rows than ``x``.
    """
    _deprecated("expandarr", 'numpy.pad with mode="edge"')
    return _expandarr(x, k)


def _expandarr(x, k):
    # make it work for 2D or nD with axis
    kadd = k
    if np.ndim(x) == 2:
        kadd = (kadd, np.shape(x)[1])
    return np.r_[np.ones(kadd) * x[0], x, np.ones(kadd) * x[-1]]


def movorder(x, order="med", windsize=3, lag="lagged"):
    """moving order statistics

    .. deprecated:: 0.16.0

       ``movorder`` is deprecated and will be removed in statsmodels
       0.18.0. Use :func:`scipy.ndimage.rank_filter` or
       :func:`scipy.ndimage.median_filter` with ``mode="nearest"``
       instead. It is known to raise a TypeError for the string orders
       "med", "min" and "max".

    Parameters
    ----------
    x : ndarray
       time series data
    order : float or 'med', 'min', 'max'
       which order statistic to calculate
    windsize : int
       window size
    lag : 'lagged', 'centered', or 'leading'
       location of window relative to current position

    Returns
    -------
    filtered array


    """
    _deprecated(
        "movorder",
        "scipy.ndimage.rank_filter or scipy.ndimage.median_filter with "
        'mode="nearest"',
    )

    # if windsize is even should it raise ValueError
    if lag == "lagged":
        lead = windsize // 2
    elif lag == "centered":
        lead = 0
    elif lag == "leading":
        lead = -windsize // 2 + 1
    else:
        raise ValueError
    if np.isfinite(order):  # if np.isnumber(order):
        ord = order  # note: ord is a builtin function
    elif order == "med":
        ord = (windsize - 1) / 2
    elif order == "min":
        ord = 0
    elif order == "max":
        ord = windsize - 1
    else:
        raise ValueError

    # return signal.order_filter(x,np.ones(windsize),ord)[:-lead]
    xext = _expandarr(x, windsize)
    # np.r_[np.ones(windsize)*x[0],x,np.ones(windsize)*x[-1]]
    return signal.order_filter(xext, np.ones(windsize), ord)[
        windsize - lead : -(windsize + lead)
    ]


def movmean(x, windowsize=3, lag="lagged"):
    """moving window mean

    .. deprecated:: 0.16.0

       ``movmean`` is deprecated and will be removed in statsmodels
       0.18.0. Use :func:`scipy.ndimage.uniform_filter1d` with
       ``mode="nearest"`` or ``pandas.Series.rolling(windowsize).mean()``
       instead. It is known to return a result whose length differs from
       that of ``x`` for ``lag="leading"`` unless ``windowsize`` is 3 (with
       wrong values from ``windowsize=5`` on), and for ``lag="centered"``
       with an even ``windowsize``.

    Parameters
    ----------
    x : ndarray
       time series data
    windowsize : int
       window size
    lag : 'lagged', 'centered', or 'leading'
       location of window relative to current position

    Returns
    -------
    mk : ndarray
        moving mean, with same shape as x


    Notes
    -----
    for leading and lagging the data array x is extended by the closest value of the array


    """
    _deprecated(
        "movmean",
        'scipy.ndimage.uniform_filter1d with mode="nearest" or '
        "pandas.Series.rolling(windowsize).mean()",
    )
    return _movmoment(x, 1, windowsize=windowsize, lag=lag)


def movvar(x, windowsize=3, lag="lagged"):
    """moving window variance

    .. deprecated:: 0.16.0

       ``movvar`` is deprecated and will be removed in statsmodels 0.18.0.
       Use ``pandas.Series.rolling(windowsize).var(ddof=0)``
       instead. It is known to return a result whose length differs from
       that of ``x`` for ``lag="leading"`` unless ``windowsize`` is 3 (with
       wrong values from ``windowsize=5`` on), and for ``lag="centered"``
       with an even ``windowsize``, and to return inaccurate or negative
       variances when the mean of ``x`` is large relative to its
       variation.

    Parameters
    ----------
    x : ndarray
       time series data
    windowsize : int
       window size
    lag : 'lagged', 'centered', or 'leading'
       location of window relative to current position

    Returns
    -------
    mk : ndarray
        moving variance, with same shape as x


    """
    _deprecated("movvar", "pandas.Series.rolling(windowsize).var(ddof=0)")
    m1 = _movmoment(x, 1, windowsize=windowsize, lag=lag)
    m2 = _movmoment(x, 2, windowsize=windowsize, lag=lag)
    return m2 - m1 * m1


def movmoment(x, k, windowsize=3, lag="lagged"):
    """non-central moment

    .. deprecated:: 0.16.0

       ``movmoment`` is deprecated and will be removed in statsmodels
       0.18.0. Use :func:`scipy.ndimage.uniform_filter1d` of
       ``x**k`` with ``mode="nearest"`` instead. It is known to return a
       result whose length differs from that of ``x`` for
       ``lag="leading"`` unless ``windowsize`` is 3 (with wrong values from
       ``windowsize=5`` on), and for ``lag="centered"`` with an even
       ``windowsize``.

    Parameters
    ----------
    x : ndarray
       time series data
    k : int
       order of the moment
    windowsize : int
       window size
    lag : 'lagged', 'centered', or 'leading'
       location of window relative to current position

    Returns
    -------
    mk : ndarray
        k-th moving non-central moment, with same shape as x


    Notes
    -----
    If data x is 2d, then moving moment is calculated for each
    column.

    """
    _deprecated(
        "movmoment", 'scipy.ndimage.uniform_filter1d of x**k with mode="nearest"'
    )
    return _movmoment(x, k, windowsize=windowsize, lag=lag)


def _movmoment(x, k, windowsize=3, lag="lagged"):
    windsize = windowsize
    # if windsize is even should it raise ValueError
    if lag == "lagged":
        # lead = -0 + windsize # windsize//2
        lead = -0  # + (windsize-1) + windsize//2
        sl = slice((windsize - 1) or None, -2 * (windsize - 1) or None)
    elif lag == "centered":
        lead = -windsize // 2  # 0#-1 #+ #(windsize-1)
        sl = slice(
            (windsize - 1) + windsize // 2 or None,
            -(windsize - 1) - windsize // 2 or None,
        )
    elif lag == "leading":
        # lead = -windsize +1#+1 #+ (windsize-1)#//2 +1
        lead = -windsize + 2  # -windsize//2 +1
        sl = slice(
            2 * (windsize - 1) + 1 + lead or None,
            -(2 * (windsize - 1) + lead) + 1 or None,
        )
    else:
        raise ValueError

    avgkern = np.ones(windowsize) / float(windowsize)
    xext = _expandarr(x, windsize - 1)
    # Note: expandarr increases the array size by 2*(windsize-1)

    # sl = slice(2*(windsize-1)+1+lead or None, -(2*(windsize-1)+lead)+1 or None)
    print(sl)

    if xext.ndim == 1:
        return np.correlate(xext**k, avgkern, "full")[sl]
        # return np.correlate(xext**k, avgkern, 'same')[windsize-lead:-(windsize+lead)]
    else:
        print(xext.shape)
        print(avgkern[:, None].shape)

        # try first with 2d along columns, possibly ndim with axis
        return signal.correlate(xext**k, avgkern[:, None], "full")[sl, :]


__all__ = ["movmean", "movmoment", "movorder", "movvar"]
