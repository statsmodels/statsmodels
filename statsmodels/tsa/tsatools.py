from __future__ import annotations

from statsmodels.compat.python import lrange

from typing import TYPE_CHECKING, Literal, NamedTuple
import warnings

import numpy as np
import pandas as pd
from pandas import DataFrame
from pandas.tseries import offsets
from pandas.tseries.frequencies import to_offset

from statsmodels.tools._validation import (
    PandasWrapper,
    array_like,
    bool_like,
    int_like,
    is_int_like,
    string_like,
)
from statsmodels.tools._validation.validation import _to_float
from statsmodels.tools.data import _is_recarray, _is_using_pandas
from statsmodels.tools.sm_exceptions import (
    ValueWarning,
    _stacklevel_outside_statsmodels,
)

if TYPE_CHECKING:
    from statsmodels.tools.typing import NDArray

__all__ = [
    "LagmatResult",
    "add_trend",
    "commutation_matrix",
    "duplication_matrix",
    "elimination_matrix",
    "freq_to_period",
    "lagmat",
    "lagmat2ds",
    "unvec",
    "unvech",
    "vec",
    "vech",
]


def add_trend(x, trend="c", prepend=False, has_constant="skip"):
    """
    Add a trend and/or constant to an array

    Parameters
    ----------
    x : array_like
        Original array of data.
    trend : {'n', 'c', 't', 'ct', 'ctt'}, optional
        The trend to add.

        * 'n' add no trend.
        * 'c' add constant only.
        * 't' add trend only.
        * 'ct' add constant and linear trend.
        * 'ctt' add constant and linear and quadratic trend.
    prepend : bool, optional
        If True, prepends the new data to the columns of X.
    has_constant : {'raise', 'add', 'skip'}, optional
        Controls what happens when trend is 'c' and a constant column already
        exists in x. 'raise' will raise an error. 'add' will add a column of
        1s. 'skip' will return the data without change. 'skip' is the default.

    Returns
    -------
    ndarray, Series, or DataFrame
        The original data with the additional trend columns.  If x is a
        pandas Series or DataFrame, then the trend column names are 'const',
        'trend' and 'trend_squared'.  A Series is only returned when
        ``trend='n'`` and x is a Series, since no columns are added.

        .. versionchanged:: 0.16.0

           With ``trend='n'``, a list or a tuple is returned as an ndarray,
           as with the other trends. A list was returned as a list, and a
           tuple raised an ``AttributeError``.

    See Also
    --------
    statsmodels.tools.tools.add_constant
        Add a constant column to an array.

    Notes
    -----
    Returns columns as ['ctt','ct','c'] whenever applicable. There is currently
    no checking for an existing trend.
    """
    prepend = bool_like(prepend, "prepend")
    trend = string_like(trend, "trend", options=("n", "c", "t", "ct", "ctt"))
    has_constant = string_like(
        has_constant, "has_constant", options=("raise", "add", "skip")
    )

    # TODO: could be generalized for trend of aribitrary order
    columns = ["const", "trend", "trend_squared"]
    if trend == "n":
        if _is_using_pandas(x, None):
            return x.copy()
        # array_like input is returned as an array, as for the other trends
        return np.asanyarray(x).copy()
    elif trend == "c":  # handles structured arrays
        columns = columns[:1]
        trendorder = 0
    elif trend in {"ct", "t"}:
        columns = columns[:2]
        if trend == "t":
            columns = columns[1:2]
        trendorder = 1
    elif trend == "ctt":
        trendorder = 2

    if _is_recarray(x):
        from statsmodels.tools.sm_exceptions import recarray_exception

        raise NotImplementedError(recarray_exception)

    is_pandas = _is_using_pandas(x, None)
    if is_pandas:
        if isinstance(x, pd.Series):
            x = pd.DataFrame(x)
        else:
            x = x.copy()
    else:
        x = np.asanyarray(x)

    nobs = len(x)
    trendarr = np.vander(np.arange(1, nobs + 1, dtype=np.float64), trendorder + 1)
    # put in order ctt
    trendarr = np.fliplr(trendarr)
    if trend == "t":
        trendarr = trendarr[:, 1]

    if "c" in trend:
        if is_pandas:
            # Mixed type protection
            def safe_is_const(s):
                try:
                    return np.ptp(s) == 0.0 and np.any(s != 0.0)
                except Exception:
                    return False

            col_const = x.apply(safe_is_const, 0)
        else:
            ptp0 = np.ptp(np.asanyarray(x), axis=0)
            col_is_const = ptp0 == 0
            nz_const = col_is_const & (x[0] != 0)
            col_const = nz_const

        if np.any(col_const):
            if has_constant == "raise":
                if x.ndim == 1:
                    base_err = "x is constant."
                else:
                    columns = np.arange(x.shape[1])[col_const]
                    if isinstance(x, pd.DataFrame):
                        columns = x.columns[col_const]
                    const_cols = ", ".join([str(c) for c in columns])
                    base_err = (
                        "x contains one or more constant columns. Column(s) "
                        f"{const_cols} are constant."
                    )
                raise ValueError(
                    f"{base_err} Adding a constant with trend='{trend}' is "
                    "not allowed."
                )
            elif has_constant == "skip":
                columns = columns[1:]
                trendarr = trendarr[:, 1:]

    order = 1 if prepend else -1
    if is_pandas:
        trendarr = pd.DataFrame(trendarr, index=x.index, columns=columns)
        # Concatenating an empty frame is deprecated in pandas
        x = [trendarr, x] if trendarr.shape[1] else [x]
        x = pd.concat(x[::order], axis=1)
    else:
        x = [trendarr, x]
        x = np.column_stack(x[::order])

    return x


def add_lag(x, col=None, lags=1, drop=False, insert=True):
    """
    Returns an array with lags included given an array

    Parameters
    ----------
    x : array_like
        An array or NumPy ndarray subclass. Can be either a 1d or 2d array with
        variables in columns.
    col : int or label, optional
        `col` can be an int of the zero-based column index, or the label of
        a column (e.g., a string) when `x` is a pandas DataFrame. If it's a
        1d array `col` can be None.

        .. versionchanged:: 0.16.0

           A 0-d integer array is a column index, as an int is. It raised a
           TypeError or was looked up as a label. A bool is a label, so it
           raises a TypeError, or a KeyError for a DataFrame without such a
           column. True raised a ValueError after adding an axis.

        .. versionchanged:: 0.16.0

           A negative index that is before the first column raises an
           IndexError. It selected another column.
    lags : int, optional
        The number of lags desired.
    drop : bool, optional
        Whether to keep the contemporaneous variable for the data.
    insert : bool or int, optional
        If True, inserts the lagged values after `col`. If False, appends
        the data. If int inserts the lags at int.

        .. versionchanged:: 0.16.0

           A negative index that is before the first position raises a
           ValueError. It counted from the end a second time.

    Returns
    -------
    array : ndarray
        Array with lags

    Notes
    -----
    Trims the array both forward and backward, so that the length of the
    returned array is len(`x`) - lags. The lags are returned in increasing
    order, i.e., t-1,t-2,...,t-lags

    Examples
    --------
    >>> import statsmodels.api as sm
    >>> data = sm.datasets.macrodata.load()
    >>> data = data.data[['year','quarter','realgdp','cpi']]
    >>> data = sm.tsa.add_lag(data, 'realgdp', lags=2)
    """
    lags = int_like(lags, "lags", bool_deprecated="numpy")
    drop = bool_like(drop, "drop")
    if col is not None and not is_int_like(col, strict=True):
        # Resolve a pandas column label to its position before the
        # conversion below drops the labels; the docstring example passes a
        # column name.
        if not hasattr(x, "columns"):
            raise TypeError(
                "col can only be a label when x is a pandas DataFrame"
            )
        loc = x.columns.get_loc(col)
        if not is_int_like(loc, strict=True):
            raise ValueError(f"col={col!r} does not uniquely identify a column")
        col = int(loc)
    x = array_like(x, "x", ndim=2)
    if col is None:
        col = 0
    else:
        col = int(col)

    # handle negative index
    if col < 0:
        col = x.shape[1] + col
        if col < 0:
            raise IndexError(
                f"col is out of bounds for x with {x.shape[1]} column(s)"
            )
    if x.ndim == 1:
        x = x[:, None]
    contemp = x[:, col]

    if insert is True:
        ins_idx = col + 1
    elif insert is False:
        ins_idx = x.shape[1]
    else:
        if insert < 0:  # handle negative index
            insert = x.shape[1] + insert + 1
            if insert < 0:
                raise ValueError(
                    f"insert must be at least -{x.shape[1] + 1} for x with "
                    f"{x.shape[1]} column(s)"
                )
        if insert > x.shape[1]:
            insert = x.shape[1]

            warnings.warn(
                "insert > number of variables, inserting at the last position",
                ValueWarning,
                stacklevel=_stacklevel_outside_statsmodels(),
            )
        ins_idx = insert

    ndlags = lagmat(contemp, lags, trim="Both")
    first_cols = lrange(ins_idx)
    last_cols = lrange(ins_idx, x.shape[1])
    if drop:
        if col in first_cols:
            first_cols.pop(first_cols.index(col))
        else:
            last_cols.pop(last_cols.index(col))
    return np.column_stack((x[lags:, first_cols], ndlags, x[lags:, last_cols]))


def detrend(x, order=1, axis=0):
    """
    Detrend an array with a trend of given order along axis 0 or 1

    Parameters
    ----------
    x : ndarray, Series, or DataFrame
        Data, 1d or 2d. If 2d, then each row or column is independently
        detrended with the same trendorder, but independent trend estimates.
    order : int, optional
        The polynomial order of the trend, zero is constant, one is
        linear trend, two is quadratic trend.

        .. deprecated:: 0.16.0

           -1, which removes no trend and returns `x`, emits a
           ``FutureWarning`` and will raise a ValueError in statsmodels 0.18.
    axis : int, optional
        Axis can be either 0, observations by rows, or 1, observations by
        columns. A negative value counts from the last axis, so that -1 is
        the last axis.

    Returns
    -------
    ndarray, Series, or DataFrame
        The detrended series is the residual of the linear regression of the
        data on the trend of given order. It has the type, and for pandas
        input the index and columns, of `x`.

    Notes
    -----
    .. versionchanged:: 0.16.0
       A negative `axis` counts from the last axis. ``axis=-1`` with 2d
       data used to detrend along axis 0. An `axis` that is out of range
       for `x` warns and is used as axis 0, as before. It will raise after
       statsmodels 0.18 is released.

    .. versionchanged:: 0.16.0
       With ``order=0``, a NaN in a Series or DataFrame makes every value of
       the series that holds it NaN, as for an ndarray and for ``order >= 1``.
       The mean of the other values was subtracted.
    """
    order = int_like(order, "order", bool_deprecated="numpy")
    axis = int_like(axis, "axis", bool_deprecated="numpy")
    x = _to_float(x)
    if x.ndim > 2:
        raise NotImplementedError("x.ndim > 2 is not implemented until it is needed")
    ndim = max(x.ndim, 1)
    if -ndim <= axis < ndim:
        axis %= ndim
    else:
        warnings.warn(
            f"axis {axis} is out of bounds for data with {x.ndim} dimension(s) "
            "and is used as axis 0. It will raise after statsmodels 0.18 is "
            "released.",
            FutureWarning,
            stacklevel=_stacklevel_outside_statsmodels(),
        )
        axis = 0

    if x.ndim == 2 and axis == 1:
        x = x.T

    nobs = x.shape[0]
    if order == -1:
        # A trend with no terms, below, leaves x as it is
        warnings.warn(
            "order=-1 is deprecated and will raise a ValueError in "
            "statsmodels 0.18. No trend is removed and x is returned. Pass a "
            "non-negative order, or do not call detrend.",
            FutureWarning,
            stacklevel=_stacklevel_outside_statsmodels(),
        )
    elif order < 0:
        raise ValueError(f"order must be non-negative, got {order}")
    if order == 0:
        # Special case demean. The NumPy mean propagates NaN, as the
        # regression of order >= 1 does, also for pandas input
        resid = x - np.asarray(x).mean(axis=0)
    else:
        trends = np.vander(np.arange(float(nobs)), N=order + 1)
        beta = np.linalg.pinv(trends).dot(x)
        resid = x - np.dot(trends, beta)

    if x.ndim == 2 and axis == 1:
        resid = resid.T

    return resid


class LagmatResult(NamedTuple):
    """
    Result of :func:`lagmat`.

    Parameters
    ----------
    lags : ndarray or DataFrame
        The array with lagged observations.
    leads : ndarray, DataFrame, or None
        The original (unlagged) array, truncated to have the same number
        of rows as ``lags``.
    """

    lags: NDArray | DataFrame
    leads: NDArray | DataFrame | None


def lagmat(
    x,
    maxlag: int | list[int] | NDArray,
    trim: Literal["forward", "backward", "both", "none"] = "forward",
    original: Literal["ex", "sep", "in"] = "ex",
    use_pandas: bool = False,
    *,
    result_object: bool | None = None,
) -> NDArray | DataFrame | LagmatResult:
    """
    Create 2d array of lags

    Parameters
    ----------
    x : array_like
        Data; if 2d, observation in rows and variables in columns.
    maxlag : int or array_like of int
        The lags to be applied.

        * int : All lags from zero to maxlag are included.
        * array_like : All lags associated to the values in the array.
            Must contain non-negative integers.
    trim : {'forward', 'backward', 'both', 'none', None}, optional
        The trimming method to use.

        * 'forward' : trim invalid observations in front.
        * 'backward' : trim invalid initial observations.
        * 'both' : trim invalid observations on both sides.
        * 'none', None : no trimming of observations.
    original : {'ex','sep','in'}, optional
        How the original is treated.

        * 'ex' : drops the original array returning only the lagged values.
        * 'in' : returns the original array and the lagged values as a single
          array.
        * 'sep' : returns a tuple (original array, lagged values). The original
                  array is truncated to have the same number of rows as
                  the returned lagmat.
    use_pandas : bool, optional
        If true, returns a DataFrame when the input is a pandas
        Series or DataFrame.  If false, return numpy ndarrays.
    result_object : bool, optional
        Flag controlling whether a :class:`LagmatResult` is returned. When
        ``original="sep"`` a :class:`LagmatResult` is always returned. For
        other values of ``original`` a bare array is returned unless
        ``result_object=True``, which additionally yields a
        :class:`LagmatResult` with ``leads`` set to ``None``.

    Returns
    -------
    LagmatResult, ndarray, or DataFrame
        When ``original="sep"`` (or ``result_object=True``), a
        :class:`LagmatResult` with fields:

        lags : ndarray or DataFrame
            The array with lagged observations.
        leads : ndarray, DataFrame, or None
            The original (unlagged) array, truncated to have the same
            number of rows as ``lags``. ``None`` for other values of
            ``original``, where the original series was either excluded
            ("ex") or folded into ``lags`` ("in").

        For other values of ``original`` a bare array (or, when
        ``use_pandas=True`` and `x` is a pandas object, a DataFrame) of
        lagged observations is returned instead.

    Notes
    -----
    When using a pandas DataFrame or Series with use_pandas=True, trim can only
    be 'forward' or 'both' since it is not possible to consistently extend
    index values.

    .. versionchanged:: 0.16.0

       Complex ``x`` with a nonzero imaginary part is deprecated and gives a
       ``FutureWarning``. It will raise a ``TypeError`` after statsmodels 0.18 is
       released.

    Examples
    --------
    >>> from statsmodels.tsa.tsatools import lagmat
    >>> import numpy as np
    >>> X = np.arange(1,7).reshape(-1,2)
    >>> lagmat(X, maxlag=2, trim="forward", original='in')
    array([[1., 2., 0., 0., 0., 0.],
           [3., 4., 1., 2., 0., 0.],
           [5., 6., 3., 4., 1., 2.]])

    >>> lagmat(X, maxlag=2, trim="backward", original='in')
    array([[5., 6., 3., 4., 1., 2.],
           [0., 0., 5., 6., 3., 4.],
           [0., 0., 0., 0., 5., 6.]])

    >>> lagmat(X, maxlag=2, trim="both", original='in')
    array([[5., 6., 3., 4., 1., 2.]])

    >>> lagmat(X, maxlag=2, trim="none", original='in')
    array([[1., 2., 0., 0., 0., 0.],
           [3., 4., 1., 2., 0., 0.],
           [5., 6., 3., 4., 1., 2.],
           [0., 0., 5., 6., 3., 4.],
           [0., 0., 0., 0., 5., 6.]])

    >>> X = np.arange(1,11).reshape(-1,2)
    >>> lagmat(X, maxlag=[1, 3], trim="forward", original='ex')
    array([[0., 0., 0., 0.],
           [1., 2., 0., 0.],
           [3., 4., 0., 0.],
           [5., 6., 1., 2.],
           [7., 8., 3., 4.]])

    """
    if np.ndim(maxlag) == 0:
        maxlag = int_like(maxlag, "maxlag", bool_deprecated="numpy")
        if maxlag < 0:
            raise ValueError(f"`maxlag` must be non-negative. Got {maxlag}.")
        # Convert to array to simplify and use only array path
        lag_indices = np.arange(1, maxlag + 1, dtype=int)
    else:
        lag_indices = array_like(maxlag, "maxlag", dtype=int, ndim=1, maxdim=1)
        if not np.all(lag_indices >= 0):
            raise ValueError(
                f"All values in `maxlag` must be >=  0. Found {lag_indices[lag_indices < 0]}."
            )
        if len(np.unique(lag_indices)) != len(lag_indices):
            from collections import Counter

            bad_lags = [
                int(key) for key, val in Counter(lag_indices).items() if val > 1
            ]
            raise ValueError(
                f"`maxlag` must contain unique values. maxlag contains the following "
                f"duplicate values: {bad_lags}."
            )
        # Special case for lag_indices = [0] to empty to match above
        lag_indices = lag_indices[lag_indices > 0]
    use_pandas = bool_like(use_pandas, "use_pandas")
    result_object = bool_like(result_object, "result_object", optional=True)
    trim = string_like(
        trim,
        "trim",
        optional=True,
        options=("forward", "backward", "both", "none"),
    )
    original = string_like(original, "original", options=("ex", "sep", "in"))

    orig = x
    x = array_like(x, "x", ndim=2, dtype=None, allow_complex=False)
    is_pandas = _is_using_pandas(orig, None) and use_pandas
    trim = "none" if trim is None else trim
    if is_pandas and trim in ("none", "backward"):
        raise ValueError(
            "trim cannot be 'none' or 'backward' when used on Series or DataFrames"
        )

    dropidx = 0
    nobs, nvar = x.shape
    if original in ["ex", "sep"]:
        dropidx = nvar

    nlags = lag_indices.shape[0]
    max_lag_value = lag_indices.max() if nlags else 0
    if max_lag_value >= nobs:
        raise ValueError("maximum of maxlag should be < nobs")
    lm = np.zeros((nobs + max_lag_value, nvar * (nlags + 1)))
    for i, k in enumerate([0] + lag_indices.tolist()):
        lm[k : nobs + k, nvar * (i) : nvar * (i + 1)] = x

    if trim in ("none", "forward"):
        startobs = 0
    else:  # trim in ("backward", "both")
        startobs = max_lag_value

    if trim in ("none", "backward"):
        stopobs = len(lm)
    else:
        stopobs = nobs

    if is_pandas:
        x = orig
        if isinstance(x, DataFrame):
            x_columns = [str(c) for c in x.columns]
            if len(set(x_columns)) != x.shape[1]:
                raise ValueError(
                    "Columns names must be distinct after conversion to string "
                    "(if not already strings)."
                )
        else:
            x_columns = [str(x.name)]
        columns = [str(col) for col in x_columns]
        for lag in lag_indices:
            lag_str = str(lag)
            columns.extend([str(col) + ".L." + lag_str for col in x_columns])
        lm = PandasWrapper(x).wrap(lm[:stopobs], columns=columns)
        lags = lm.iloc[startobs:]
        if original in ("sep", "ex"):
            leads = lags[x_columns]
            lags = lags.drop(x_columns, axis=1)
    else:
        lags = lm[startobs:stopobs, dropidx:]
        if original == "sep":
            leads = lm[startobs:stopobs, :dropidx]

    # LagmatResult is always used when original="sep".  For other values of
    # `original` a bare array is returned, as before; pass
    # result_object=True to always get a LagmatResult.  `leads` is only
    # meaningful for "sep" -- for "ex" the caller asked for it to be
    # excluded and for "in" it is part of `lags`.
    if result_object or original == "sep":
        return LagmatResult(lags, leads if original == "sep" else None)
    return lags


def lagmat2ds(x, maxlag0, maxlagex=None, dropex=0, trim="forward", use_pandas=False):
    """
    Generate lagmatrix for 2d array, columns arranged by variables

    Parameters
    ----------
    x : ndarray, Series, or DataFrame
        Data, 1d or 2d. Observations in rows and variables in columns.
    maxlag0 : int
        The first variable all lags from zero to maxlag are included.
    maxlagex : int, optional
        The max lag for all other variables all lags from zero to maxlag are
        included. If None, defaults to maxlag0.
    dropex : int, optional
        Exclude first dropex lags from other variables. For all variables,
        except the first, lags from dropex to maxlagex are included.
    trim : {'forward', 'backward', 'both', 'none', None}, optional
        The trimming method to use.

        * 'forward' : trim invalid observations in front.
        * 'backward' : trim invalid initial observations.
        * 'both' : trim invalid observations on both sides.
        * 'none', None : no trimming of observations.
    use_pandas : bool, optional
        If true, returns a DataFrame when the input is a pandas
        Series or DataFrame.  If false, return numpy ndarrays.

    Returns
    -------
    ndarray or DataFrame
        The array with lagged observations, columns ordered by variable. A
        DataFrame is returned if `x` is a pandas Series or DataFrame and
        `use_pandas` is True.

    Notes
    -----
    Inefficient implementation for unequal lags, implemented for convenience.

    .. versionchanged:: 0.16.0

       A negative `maxlag0`, `maxlagex` or `dropex` raises a ValueError. The
       columns were then counted from the end.
    """
    maxlag0 = int_like(maxlag0, "maxlag0", bool_deprecated="numpy")
    maxlagex = int_like(maxlagex, "maxlagex", optional=True, bool_deprecated="numpy")
    trim = string_like(
        trim,
        "trim",
        optional=True,
        options=("forward", "backward", "both", "none"),
    )
    if maxlagex is None:
        maxlagex = maxlag0
    # negative values were used to slice the columns from the end
    for name, value in (
        ("maxlag0", maxlag0),
        ("maxlagex", maxlagex),
        ("dropex", dropex),
    ):
        if value < 0:
            raise ValueError(f"{name} must be non-negative, got {value}")
    maxlag = max(maxlag0, maxlagex)
    is_pandas = _is_using_pandas(x, None)

    if x.ndim == 1:
        if is_pandas:
            x = pd.DataFrame(x)
        else:
            x = x[:, None]
    elif x.ndim == 0 or x.ndim > 2:
        raise ValueError("Only supports 1 and 2-dimensional data.")

    nobs, nvar = x.shape

    if is_pandas and use_pandas:
        lags = lagmat(x.iloc[:, 0], maxlag, trim=trim, original="in", use_pandas=True)
        lagsli = [lags.iloc[:, : maxlag0 + 1]]
        for k in range(1, nvar):
            lags = lagmat(
                x.iloc[:, k], maxlag, trim=trim, original="in", use_pandas=True
            )
            lagsli.append(lags.iloc[:, dropex : maxlagex + 1])
        return pd.concat(lagsli, axis=1)
    elif is_pandas:
        x = array_like(x, "x", dtype=np.floating)

    lagsli = [lagmat(x[:, 0], maxlag, trim=trim, original="in")[:, : maxlag0 + 1]]
    for k in range(1, nvar):
        lagsli.append(
            lagmat(x[:, k], maxlag, trim=trim, original="in")[:, dropex : maxlagex + 1]
        )
    return np.column_stack(lagsli)


def vec(mat):
    """
    Vectorize a matrix by stacking its columns

    Parameters
    ----------
    mat : ndarray
        A 2d array.

    Returns
    -------
    ndarray
        A 1d array containing the columns of `mat` stacked on top of
        one another (Fortran, i.e. column-major, order).

    See Also
    --------
    unvec
        Inverse operation.
    vech
        Half-vectorization operator for symmetric matrices.
    """
    return mat.ravel("F")


def vech(mat):
    """
    Half-vectorize a symmetric matrix by stacking its lower triangle

    Parameters
    ----------
    mat : ndarray
        A square 2d array, usually symmetric. Only its lower triangle is
        used.

    Returns
    -------
    ndarray
        A 1d array containing the lower-triangular elements of `mat`,
        stacked column by column (Fortran, i.e. column-major, order).

    See Also
    --------
    unvech
        Inverse operation.
    vec
        Full vectorization operator.
    """
    # Gets Fortran-order
    return mat.T.take(_triu_indices(len(mat)))


# triu, suitable for ndarray.take


def _triu_indices(n):
    rows, cols = np.triu_indices(n)
    return rows * n + cols


def unvec(v):
    """
    Reconstruct a square matrix from its vectorized (stacked-column) form

    Parameters
    ----------
    v : ndarray
        A 1d array whose length is a perfect square.

    Returns
    -------
    ndarray
        The square matrix whose columns, stacked on top of one another,
        equal `v`.

    See Also
    --------
    vec
        Inverse operation.
    """
    k = int(np.sqrt(len(v)))
    assert k * k == len(v)
    return v.reshape((k, k), order="F")


def unvech(v):
    """
    Reconstruct a symmetric matrix from its half-vectorized form

    Parameters
    ----------
    v : array_like
        A 1d array containing the stacked lower-triangular elements of a
        symmetric matrix, as produced by :func:`vech`.

    Returns
    -------
    ndarray
        The symmetric matrix whose lower-triangular elements, stacked
        column by column, equal `v`.

    See Also
    --------
    vech
        Inverse operation.
    """
    # quadratic formula, correct fp error
    rows = 0.5 * (-1 + np.sqrt(1 + 8 * len(v)))
    rows = int(np.round(rows))

    result = np.zeros((rows, rows))
    result[np.triu_indices(rows)] = v
    result = result + result.T

    # divide diagonal elements by 2
    result[np.diag_indices(rows)] /= 2

    return result


def duplication_matrix(n):
    """
    Create duplication matrix D_n which satisfies vec(S) = D_n vech(S) for
    symmetric matrix S

    Parameters
    ----------
    n : int
        The number of rows/columns of the symmetric matrix S.

    Returns
    -------
    D_n : ndarray
        The duplication matrix.
    """
    n = int_like(n, "n", bool_deprecated="numpy")
    tmp = np.eye(n * (n + 1) // 2)
    return np.array([unvech(x).ravel() for x in tmp]).T


def elimination_matrix(n):
    """
    Create the elimination matrix L_n which satisfies vech(M) = L_n vec(M) for
    any matrix M

    Parameters
    ----------
    n : int
        The number of rows/columns of the matrix M.

    Returns
    -------
    L_n : ndarray
        The elimination matrix.
    """
    n = int_like(n, "n", bool_deprecated="numpy")
    vech_indices = vec(np.tril(np.ones((n, n))))
    return np.eye(n * n)[vech_indices != 0]


def commutation_matrix(p, q):
    """
    Create the commutation matrix K_{p,q} satisfying vec(A') = K_{p,q} vec(A)

    Parameters
    ----------
    p : int
        Number of rows of A.
    q : int
        Number of columns of A.

    Returns
    -------
    K : ndarray
        The commutation matrix, of shape `(pq, pq)`.
    """
    p = int_like(p, "p", bool_deprecated="numpy")
    q = int_like(q, "q", bool_deprecated="numpy")

    K = np.eye(p * q)
    indices = np.arange(p * q).reshape((p, q), order="F")
    return K.take(indices.ravel(), axis=0)


def unintegrate_levels(x, d):
    """
    Returns the successive differences needed to unintegrate the series

    .. deprecated:: 0.16.0
        ``unintegrate_levels`` has no callers in statsmodels. It will be
        removed after statsmodels 0.18 is released.

    Parameters
    ----------
    x : array_like
        The original series
    d : int
        The number of differences of the differenced series.

    Returns
    -------
    y : ndarray
        The increasing differences from 0 to d-1 of the first d elements
        of x.

    See Also
    --------
    unintegrate
    """
    warnings.warn(
        "statsmodels.tsa.tsatools.unintegrate_levels is deprecated and is not "
        "exported from any public statsmodels API; it has no callers in "
        "statsmodels. It will be removed after statsmodels 0.18 is released. "
        "If you rely on this function, please open an issue at "
        "https://github.com/statsmodels/statsmodels/issues.",
        FutureWarning,
        stacklevel=_stacklevel_outside_statsmodels(),
    )
    d = int_like(d, "d", bool_deprecated="numpy")
    x = x[:d]
    return np.asarray([np.diff(x, d - i)[0] for i in range(d, 0, -1)])


def unintegrate(x, levels):
    """
    After taking n-differences of a series, return the original series

    .. deprecated:: 0.16.0
        ``unintegrate`` has no callers in statsmodels. It will be removed
        after statsmodels 0.18 is released.

    Parameters
    ----------
    x : array_like
        The n-th differenced series
    levels : sequence of float
        The first value of each differenced series ``np.diff(y, k)`` of the
        original series ``y``, for k = 0, 1, ..., n - 1, as returned by
        `unintegrate_levels`.

    Returns
    -------
    y : ndarray
        The original series de-differenced

    Examples
    --------
    >>> import numpy as np
    >>> from statsmodels.tsa.tsatools import unintegrate, unintegrate_levels
    >>> x = np.array([1, 3, 9., 19, 8.])
    >>> levels = unintegrate_levels(x, 2)
    >>> levels
    array([1., 2.])
    >>> unintegrate(np.diff(x, 2), levels)
    array([ 1.,  3.,  9., 19.,  8.])
    """
    warnings.warn(
        "statsmodels.tsa.tsatools.unintegrate is deprecated and is not "
        "exported from any public statsmodels API; it has no callers in "
        "statsmodels. It will be removed after statsmodels 0.18 is released. "
        "If you rely on this function, please open an issue at "
        "https://github.com/statsmodels/statsmodels/issues.",
        FutureWarning,
        stacklevel=_stacklevel_outside_statsmodels(),
    )
    return _unintegrate(x, levels)


def _unintegrate(x, levels):
    levels = list(levels)[:]  # copy
    if len(levels) > 1:
        x0 = levels.pop(-1)
        return _unintegrate(np.cumsum(np.r_[x0, x]), levels)
    x0 = levels[0]
    return np.cumsum(np.r_[x0, x])


def freq_to_period(freq: str | offsets.DateOffset) -> int:
    """
    Convert a pandas frequency to a periodicity

    Parameters
    ----------
    freq : str or offset
        Frequency to convert

    Returns
    -------
    int
        Periodicity of freq

    Notes
    -----
    Annual maps to 1, quarterly maps to 4, monthly to 12, weekly to 52.
    Sub-daily frequencies map to the number of observations per day scaled
    by the multiplier, e.g. hourly to 24 and 5-minute to 288. The multiplier
    is honored for sub-daily frequencies only; calendar frequencies keep
    their standard period, e.g. "2W" still maps to 52. Business
    month/quarter/year frequencies (e.g. "BME", "BQS", "BYE") map to the
    same period as their calendar counterparts. Sub-second frequencies
    (milli-, micro- and nanoseconds) are not supported.

    .. versionchanged:: 0.16.0

       Millisecond frequencies ("ms") raise ValueError instead of being
       read as month start ("MS") and mapped to 12.
    """
    if not isinstance(freq, offsets.BaseOffset):
        freq = to_offset(freq)  # go ahead and standardize
    assert isinstance(freq, offsets.BaseOffset)
    n = getattr(freq, "n", 1)
    # Keep the sub-second rule codes as they are: upper-cased, "ms"
    # (millisecond) would become "MS" (month start).
    rule_code = freq.rule_code
    freq = rule_code if rule_code in ("ms", "us", "ns") else rule_code.upper()
    # Business month/quarter/year rules (BME, BQS, BYE, CBMS, ...) share
    # the seasonal period of their calendar counterparts, so reduce them
    # to the corresponding calendar rule (ME, QS, YE, MS) before mapping.
    # pandas < 2.2 spells the business year rules BA and BAS.
    if freq.startswith(("CBM", "BM", "BQ", "BY", "BA")):
        freq = freq.lstrip("BC")

    yearly_freqs = ("A-", "AS-", "Y-", "YS-", "YE-")
    if freq in ("A", "Y") or freq.startswith(yearly_freqs):
        return 1
    elif freq == "Q" or freq.startswith(("Q-", "QS", "QE")):
        return 4
    elif freq == "M" or freq.startswith(("M-", "MS", "ME")):
        return 12
    elif freq == "W" or freq.startswith("W-"):
        return 52
    elif freq == "D":
        return 7
    elif freq == "B":
        return 5
    elif freq in ("H", "T", "MIN", "S"):
        base = {"H": 24, "T": 1440, "MIN": 1440, "S": 86400}[freq]
        if n > 0 and base % n == 0:
            return base // n
    raise ValueError(
        f"freq {freq} not understood. Please report if you "
        "think this is in error."
    )
