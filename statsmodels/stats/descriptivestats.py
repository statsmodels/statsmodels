"""
Descriptive statistics of data in arrays and DataFrames

.. deprecated:: 0.16.0

   The module attributes ``MISSING`` and ``QUANTILES`` are deprecated and will
   be removed in statsmodels 0.18.0. ``MISSING`` has no replacement. Use
   ``np.array(PERCENTILES) / 100`` instead of ``QUANTILES``.
"""

from __future__ import annotations

from statsmodels.compat.pandas import is_numeric_dtype

import datetime as dt
from typing import TYPE_CHECKING
import warnings

import numpy as np
import pandas as pd
from pandas.api.types import is_extension_array_dtype, is_integer_dtype
from scipy import stats

from statsmodels._deprecated_names import VERSION_FLAG, deprecated_getattr
from statsmodels.iolib.table import SimpleTable
from statsmodels.stats.stattools import jarque_bera
from statsmodels.tools._decorators import _returns_python_scalars, cache_readonly
from statsmodels.tools._validation import (
    array_like,
    bool_like,
    float_like,
    int_like,
)
from statsmodels.tools._validation.validation import _check_complex
from statsmodels.tools.docstring import Docstring, Parameter
from statsmodels.tools.docstring_helpers import Appender
from statsmodels.tools.sm_exceptions import _stacklevel_outside_statsmodels

if TYPE_CHECKING:
    from collections.abc import Sequence


def is_categorical_dtype(dtype):
    return isinstance(dtype, pd.CategoricalDtype)


PERCENTILES = (1, 5, 10, 25, 50, 75, 90, 95, 99)
_QUANTILES = np.array(PERCENTILES) / 100.0


def _rounded_labels_are_valid(percentiles, decimals):
    labels = [f"{val:.{decimals}f}" for val in percentiles]
    distinct = len(set(labels)) == len(labels)
    inside_bounds = all(0 < float(label) < 100 for label in labels)
    return distinct and inside_bounds


def _percentile_labels(percentiles):
    if np.all(np.floor(percentiles) == percentiles):
        return [f"{int(val)}%" for val in percentiles]
    for decimals in range(1, 5):
        if np.all(np.round(percentiles, decimals) == percentiles):
            break
    else:
        decimals = 1
        while not _rounded_labels_are_valid(percentiles, decimals):
            decimals += 1
    return [f"{val:.{decimals}f}%" for val in percentiles]


def pd_ptp(df):
    return df.max() - df.min()


def _deprecated(name, alternative):
    warnings.warn(
        f"{name} is deprecated and will be removed in statsmodels 0.18.0. "
        f"Use {alternative} instead.",
        FutureWarning,
        stacklevel=_stacklevel_outside_statsmodels(),
    )


def nancount(x, axis=0):
    """
    Number of non-missing values along an axis

    .. deprecated:: 0.16.0

       nancount is deprecated and will be removed in statsmodels 0.18.0. Use
       ``np.sum(~np.isnan(x), axis=axis)`` instead.
    """
    _deprecated("nancount", "np.sum(~np.isnan(x), axis=axis)")
    return (1 - np.isnan(x)).sum(axis=axis)


def nanptp(arr, axis=0):
    """
    Range of the non-missing values along an axis

    .. deprecated:: 0.16.0

       nanptp is deprecated and will be removed in statsmodels 0.18.0. Use
       ``np.nanmax(arr, axis=axis) - np.nanmin(arr, axis=axis)`` instead.
    """
    _deprecated("nanptp", "np.nanmax(arr, axis=axis) - np.nanmin(arr, axis=axis)")
    return np.nanmax(arr, axis=axis) - np.nanmin(arr, axis=axis)


def nanuss(arr, axis=0):
    """
    Sum of the squared non-missing values along an axis

    .. deprecated:: 0.16.0

       nanuss is deprecated and will be removed in statsmodels 0.18.0. Use
       ``np.nansum(arr**2, axis=axis)`` instead.
    """
    _deprecated("nanuss", "np.nansum(arr**2, axis=axis)")
    return np.nansum(arr**2, axis=axis)


def nanpercentile(arr, axis=0):
    """
    Percentiles 1, 5, 10, 25, 50, 75, 90, 95 and 99 of the non-missing values

    .. deprecated:: 0.16.0

       nanpercentile is deprecated and will be removed in statsmodels 0.18.0.
       Use ``np.nanpercentile(arr, PERCENTILES, axis=axis)`` instead.
    """
    _deprecated("nanpercentile", "np.nanpercentile(arr, PERCENTILES, axis=axis)")
    return np.nanpercentile(arr, PERCENTILES, axis=axis)


def nankurtosis(arr, axis=0):
    """
    Excess kurtosis of the non-missing values along an axis

    .. deprecated:: 0.16.0

       nankurtosis is deprecated and will be removed in statsmodels 0.18.0.
       Use ``scipy.stats.kurtosis(arr, axis=axis, nan_policy="omit")``
       instead.
    """
    _deprecated(
        "nankurtosis", 'scipy.stats.kurtosis(arr, axis=axis, nan_policy="omit")'
    )
    return stats.kurtosis(arr, axis=axis, nan_policy="omit")


def nanskewness(arr, axis=0):
    """
    Skewness of the non-missing values along an axis

    .. deprecated:: 0.16.0

       nanskewness is deprecated and will be removed in statsmodels 0.18.0.
       Use ``scipy.stats.skew(arr, axis=axis, nan_policy="omit")`` instead.
    """
    _deprecated("nanskewness", 'scipy.stats.skew(arr, axis=axis, nan_policy="omit")')
    return stats.skew(arr, axis=axis, nan_policy="omit")


_MISSING = {
    "obs": nancount,
    "mean": np.nanmean,
    "std": np.nanstd,
    "max": np.nanmax,
    "min": np.nanmin,
    "ptp": nanptp,
    "var": np.nanvar,
    "skew": nanskewness,
    "uss": nanuss,
    "kurtosis": nankurtosis,
    "percentiles": nanpercentile,
}


@_returns_python_scalars
def sign_test(samp, mu0=0):
    """
    Signs test

    Parameters
    ----------
    samp : array_like
        1d array. The sample for which you want to perform the sign test. A
        2d array with a single column is used as a 1d array.

        .. versionchanged:: 0.16.0

           2d data with more than one column raises ValueError instead of
           pooling all values into one sample.

        .. deprecated:: 0.16.0

           A 2d array with a single row is used as a 1d array, and datetime64
           or timedelta64 data with a `mu0` of the same kind are compared with
           `mu0`. Both give a ``FutureWarning`` and will raise in statsmodels
           0.18.
    mu0 : float, optional
        The median under the null hypothesis. mu0 is 0 by default. Setting
        it to the sample median is not useful for data without ties, because
        N(+) and N(-) are then equal, so that M is 0 and the p-value is 1.
        See Notes for the definition of the sign test.

    Returns
    -------
    M : float
        The test statistic for the sign test.
    p : float
        The p-value for the test.

    Raises
    ------
    ValueError
        If `samp` has more than one column or more than 2 dimensions, or if
        no observation differs from `mu0`. All values are then discarded as
        ties and the test is not defined.

    See Also
    --------
    scipy.stats.wilcoxon

    Notes
    -----
    The signs test returns

    M = (N(+) - N(-))/2

    where N(+) is the number of values above `mu0`, N(-) is the number of
    values below.  Values equal to `mu0` are discarded.

    The p-value for M is calculated using the binomial distribution
    and can be interpreted the same as for a t-test. The test-statistic
    is distributed Binom(min(N(+), N(-)), n_trials, .5) where n_trials
    equals N(+) + N(-).

    .. versionchanged:: 0.16.0

       Complex ``samp`` with a nonzero imaginary part is deprecated and gives a
       ``FutureWarning``. It will raise a ``TypeError`` after statsmodels 0.18 is
       released.
    """
    raw = np.asarray(samp)
    if raw.dtype.kind in "mM" and (
        isinstance(mu0, (dt.date, dt.timedelta)) or np.asarray(mu0).dtype.kind in "mM"
    ):
        # dates and durations cannot be converted to double
        warnings.warn(
            "datetime64 and timedelta64 samp are deprecated and will raise a "
            "TypeError in statsmodels 0.18. The values are compared with mu0. "
            "Pass the numeric differences from mu0 instead, such as "
            "(samp - mu0) / np.timedelta64(1, 's').",
            FutureWarning,
            stacklevel=_stacklevel_outside_statsmodels(),
        )
        samp = raw
    else:
        samp = array_like(samp, "samp", dtype=np.floating, allow_complex=False)
    if samp.ndim == 2 and samp.shape[1] == 1:
        samp = samp[:, 0]
    elif (
        samp.ndim == 2
        and samp.shape[0] == 1
        and np.shape(mu0) in [(), samp.shape, samp.shape[1:]]
    ):
        warnings.warn(
            "samp with a single row is deprecated and will raise a ValueError "
            "in statsmodels 0.18. It is used as a 1d sample. Pass "
            "samp.ravel() instead.",
            FutureWarning,
            stacklevel=_stacklevel_outside_statsmodels(),
        )
        samp = samp[0]
        if np.ndim(mu0):
            mu0 = np.ravel(mu0)
    elif samp.ndim > 1:
        raise ValueError(
            "samp must be 1d or a 2d array with a single column, but has shape "
            f"{samp.shape}. The sign test does not pool several samples."
        )
    pos = np.sum(samp > mu0)
    neg = np.sum(samp < mu0)
    if pos + neg == 0:
        raise ValueError(
            "The sign test is not defined when no observation differs from "
            "mu0. Every value in samp is equal to mu0 (or samp is empty), and "
            "tied values are discarded."
        )
    M = (pos - neg) / 2.0
    p = stats.binomtest(min(pos, neg), pos + neg, 0.5).pvalue
    return M, p


NUMERIC_STATISTICS = (
    "nobs",
    "missing",
    "mean",
    "std_err",
    "ci",
    "std",
    "iqr",
    "iqr_normal",
    "mad",
    "mad_normal",
    "coef_var",
    "range",
    "max",
    "min",
    "skew",
    "kurtosis",
    "jarque_bera",
    "mode",
    "median",
    "percentiles",
)
CATEGORICAL_STATISTICS = ("nobs", "missing", "distinct", "top", "freq")
_additional = [
    stat for stat in CATEGORICAL_STATISTICS if stat not in NUMERIC_STATISTICS
]
DEFAULT_STATISTICS = NUMERIC_STATISTICS + tuple(_additional)


class Description:
    """
    Extended descriptive statistics for data

    Parameters
    ----------
    data : array_like
        Data to describe, with at most 2 dimensions. Must be convertible to a
        pandas DataFrame. 1-d input is described as a single column.
    stats : str or sequence of str, optional
        Statistics to include. If not provided the full set of statistics is
        computed. This list may evolve across versions to reflect best
        practices. Supported options are:
        "nobs", "missing", "mean", "std_err", "ci", "std", "iqr",
        "iqr_normal", "mad", "mad_normal", "coef_var", "range", "max",
        "min", "skew", "kurtosis", "jarque_bera", "mode",
        "median", "percentiles", "distinct", "top", and "freq". See Notes for
        details. A str selects a single statistic.

        .. versionchanged:: 0.16.0

           The rows of the results follow the order of ``stats`` also
           for numeric data when ``stats`` does not include
           "percentiles".
    numeric : bool, optional
        Whether to include numeric columns in the descriptive statistics.
        Default is True.
    categorical : bool, optional
        Whether to include categorical columns in the descriptive statistics.
        Default is True.
    alpha : float, optional
        A number between 0 and 1 representing the size used to compute the
        confidence interval, which has coverage 1 - alpha. Default is 0.05.
    use_t : bool, optional
        Use the Student's t distribution with nobs - 1 degrees of freedom,
        where nobs is the number of non-missing observations, to construct
        confidence intervals. Default is False, which uses the normal
        distribution.
    percentiles : sequence of float, optional
        A distinct sequence of floating point values all between 0 and 100.
        The default percentiles are 1, 5, 10, 25, 50, 75, 90, 95, 99.

        .. versionchanged:: 0.16.0

           Non-integer percentiles are labeled with rounded values that show
           enough decimals to be distinct and to lie strictly between 0% and
           100%, instead of truncated values.
    ntop : int, optional
        The number of top categorical labels to report. Default is 5.

    Attributes
    ----------
    numeric_statistics : tuple of str
        The list of supported statistics for numeric data
    categorical_statistics : tuple of str
        The list of supported statistics for categorical data
    default_statistics : tuple of str
        The default list of statistics

    See Also
    --------
    pandas.DataFrame.describe
        Basic descriptive statistics
    describe
        A simplified version that returns a DataFrame

    Notes
    -----
    The selectable statistics include:

    * "nobs" - Number of observations
    * "missing" - Number of missing observations
    * "mean" - Mean
    * "std_err" - Standard Error of the mean assuming no correlation
    * "ci" - Confidence interval with coverage (1 - alpha) using the normal or
      t. This option creates two entries in any tables: lower_ci and upper_ci.
    * "std" - Standard Deviation, using the number of non-missing observations
      minus 1 as the divisor
    * "iqr" - Interquartile range
    * "iqr_normal" - Interquartile range relative to a Normal
    * "mad" - Mean absolute deviation
    * "mad_normal" - Mean absolute deviation relative to a Normal
    * "coef_var" - Coefficient of variation
    * "range" - Range between the maximum and the minimum
    * "max" - The maximum
    * "min" - The minimum
    * "skew" - The skewness defined as the standardized 3rd central moment,
      :math:`m_3 / m_2^{3/2}`, where the central moments :math:`m_k` use the
      number of non-missing observations as the divisor (as in
      ``scipy.stats.skew``)
    * "kurtosis" - The kurtosis defined as the standardized 4th central moment,
      :math:`m_4 / m_2^2`. This is not the excess kurtosis, so that it is 3 for
      normal data (as in ``scipy.stats.kurtosis`` with ``fisher=False``)
    * "jarque_bera" - The Jarque-Bera test statistic for normality based on
      the skewness and kurtosis. This option creates two entries, jarque_bera
      and jarque_bera_pval.
    * "mode" - The mode of the data. This option creates two entries in all tables,
      mode and mode_freq which is the empirical frequency of the modal value.
    * "median" - The median of the data.
    * "percentiles" - The percentiles. Values included depend on the input value of
      ``percentiles``.
    * "distinct" - The number of distinct categories in a categorical. Unused
      categories, which have no observations, are not counted.
    * "top" - The most common categories. Labeled top_n for n in 1, 2, ..., ``ntop``.
      Unused categories are not listed.
    * "freq" - The frequency of the common categories. Labeled freq_n for n in 1,
      2, ..., ``ntop``.

    .. versionchanged:: 0.16.0

       "distinct", "top" and "freq" ignore unused categories, which were
       counted as distinct and listed among the top categories with a
       frequency of 0.

       The statistics of integer columns are computed in double. The
       "range" of small integer data, such as int8, overflowed and was
       wrong.

    .. versionchanged:: 0.16.0

       Boolean columns are described as numeric 0/1 data. They were left out, and data
       with only boolean columns raised a ValueError.

       Complex ``data`` with a nonzero imaginary part is deprecated and gives a
       ``FutureWarning``. It will raise a ``TypeError`` after statsmodels 0.18 is
       released.
    """

    _int_fmt = ("nobs", "missing", "distinct")
    numeric_statistics = NUMERIC_STATISTICS
    categorical_statistics = CATEGORICAL_STATISTICS
    default_statistics = DEFAULT_STATISTICS

    def __init__(
        self,
        data: np.ndarray | pd.Series | pd.DataFrame,
        stats: Sequence[str] | None = None,
        *,
        numeric: bool = True,
        categorical: bool = True,
        alpha: float = 0.05,
        use_t: bool = False,
        percentiles: Sequence[int | float] = PERCENTILES,
        ntop: int = 5,
    ):
        data = _check_complex(data, "data")
        data_arr = data
        if not isinstance(data, (pd.Series, pd.DataFrame)):
            # only the dimension is used, so keep the dtype (categories)
            data_arr = array_like(data, "data", maxdim=2, dtype=None)
        if data_arr.ndim == 1:
            data = pd.Series(data)
        numeric = bool_like(numeric, "numeric")
        categorical = bool_like(categorical, "categorical")
        include = []
        col_types = ""
        if numeric:
            include.append(np.number)
            col_types = "numeric"
        if categorical:
            include.append("category")
            col_types += " and " if col_types != "" else ""
            col_types += "categorical"
        if not numeric and not categorical:
            raise ValueError("At least one of numeric and categorical must be True")
        frame = pd.DataFrame(data)
        # bool columns are numeric 0/1 data, which select_dtypes would drop.
        # A categorical column with bool categories stays categorical.
        bool_columns = [i for i, dt in enumerate(frame.dtypes) if dt.kind == "b"]
        for i in bool_columns:
            # isetitem inserts a new array, so data is not changed. By
            # position, which also works with duplicate column labels.
            frame.isetitem(i, frame.iloc[:, i].astype(np.float64))
        self._data = frame.select_dtypes(include)
        if self._data.shape[1] == 0:

            raise ValueError(f"Selecting {col_types} results in an empty DataFrame")
        self._is_numeric = [is_numeric_dtype(dt) for dt in self._data.dtypes]
        self._is_cat_like = [is_categorical_dtype(dt) for dt in self._data.dtypes]

        if isinstance(stats, str):
            stats = [stats]
        if stats is not None:
            undef = [stat for stat in stats if stat not in DEFAULT_STATISTICS]
            if undef:
                raise ValueError(f"{', '.join(undef)} are not known statistics")
        self._stats = list(DEFAULT_STATISTICS) if stats is None else list(stats)
        self._ntop = int_like(ntop, "ntop", bool_deprecated="numpy")
        self._compute_top = "top" in self._stats
        self._compute_freq = "freq" in self._stats
        if self._compute_top and self._ntop <= 0 < sum(self._is_cat_like):
            raise ValueError("ntop must be a positive integer")

        # Expand special stats
        replacements = {
            "mode": ["mode", "mode_freq"],
            "ci": ["upper_ci", "lower_ci"],
            "jarque_bera": ["jarque_bera", "jarque_bera_pval"],
            "top": [f"top_{i}" for i in range(1, self._ntop + 1)],
            "freq": [f"freq_{i}" for i in range(1, self._ntop + 1)],
        }

        for key, value in replacements.items():
            if key in self._stats:
                idx = self._stats.index(key)
                self._stats = self._stats[:idx] + value + self._stats[idx + 1 :]

        self._percentiles = array_like(percentiles, "percentiles", maxdim=1, dtype="d")
        self._percentiles = np.sort(self._percentiles)
        if np.unique(self._percentiles).shape[0] != self._percentiles.shape[0]:
            raise ValueError("percentiles must be distinct")
        if not np.all((self._percentiles > 0) & (self._percentiles < 100)):
            raise ValueError("percentiles must be strictly between 0 and 100")
        self._alpha = float_like(alpha, "alpha")
        if not 0 < self._alpha < 1:
            raise ValueError("alpha must be strictly between 0 and 1")
        self._use_t = bool_like(use_t, "use_t")

    def _reorder(self, df: pd.DataFrame) -> pd.DataFrame:
        return df.loc[[s for s in self._stats if s in df.index]]

    @cache_readonly
    def frame(self) -> pd.DataFrame:
        """
        Descriptive statistics for both numeric and categorical data

        Returns
        -------
        DataFrame
            The statistics
        """
        numeric = self.numeric
        categorical = self.categorical
        if categorical.shape[1] == 0:
            return numeric
        elif numeric.shape[1] == 0:
            return categorical
        df = pd.concat([numeric, categorical], axis=1)
        return self._reorder(df[self._data.columns])

    @cache_readonly
    def numeric(self) -> pd.DataFrame:
        """
        Descriptive statistics for numeric data

        Returns
        -------
        DataFrame
            The statistics of the numeric columns
        """
        df: pd.DataFrame = self._data.loc[:, self._is_numeric]
        # Compute in double: max - min overflows in a small integer dtype
        df = df.astype(
            {col: np.float64 for col, dt in df.dtypes.items() if is_integer_dtype(dt)}
        )
        cols = df.columns
        _, k = df.shape
        std = df.std()
        count = df.count()
        mean = df.mean()
        mad = (df - mean).abs().mean()
        # the division gives double, also for float32 data
        std_err = std.astype(np.float64)
        std_err.loc[count > 0] /= count.loc[count > 0] ** 0.5
        if self._use_t:
            q = stats.t(count - 1).ppf(1.0 - self._alpha / 2)
        else:
            q = stats.norm.ppf(1.0 - self._alpha / 2)

        def _mode(ser):
            dtype = (
                ser.dtype if isinstance(ser.dtype, np.dtype) else ser.dtype.numpy_dtype
            )
            ser_no_missing = ser.dropna().to_numpy(dtype=dtype)
            if ser_no_missing.size == 0:
                # SciPy warns that there is no sample
                return np.nan, 0
            # mode and count are arrays with shape (1,) (keepdims=True)
            mode_res = stats.mode(ser_no_missing, keepdims=True)
            return [float(np.squeeze(val)) for val in mode_res]

        if df.shape[0] == 0:
            # No observations: the mode is undefined. Skip the apply since
            # pandas' empty-result path mis-sizes the output, raising
            # "Length of values (2) does not match length of index" (GH#9891).
            mode = np.full(k, np.nan)
            mode_counts = np.full(k, np.nan)
        else:
            mode_values = df.apply(_mode).T
            if mode_values.size > 0:
                mode = np.asarray(mode_values[0], dtype=float)
                mode_counts = np.asarray(mode_values[1], dtype=np.int64)
            else:
                mode = mode_counts = np.empty(0)
        loc = count > 0
        mode_freq = np.full(mode.shape[0], np.nan)
        mode_freq[loc] = mode_counts[loc] / count.loc[loc]
        # TODO: Workaround for pandas AbstractMethodError in extension
        #  types. Remove when quantile is supported for these
        _df = df.copy()
        for col in df:
            if is_extension_array_dtype(df[col].dtype):
                if _df[col].isna().any():
                    _df[col] = _df[col].fillna(np.nan)

        if df.shape[1] > 0:
            iqr = _df.quantile(0.75) - _df.quantile(0.25)
        else:
            iqr = mean

        def _safe_jarque_bera(c):
            a = np.asarray(c)
            if a.shape[0] < 2:
                return (np.nan,) * 4
            return jarque_bera(a)

        if df.size:
            jb = df.apply(
                lambda x: list(_safe_jarque_bera(x.dropna())),
                result_type="expand",
            ).T
        else:
            # No observations (or no numeric columns): Jarque-Bera is
            # undefined. Build a NaN frame with the expected four columns so
            # the skew/kurtosis/JB lookups below do not raise KeyError
            # (GH#9891).
            jb = pd.DataFrame(np.nan, index=cols, columns=range(4))
        nan_mean = mean.copy()
        nan_mean.loc[nan_mean == 0] = np.nan
        coef_var = std / nan_mean

        results = {
            "nobs": pd.Series(np.ones(k, dtype=np.int64) * df.shape[0], index=cols),
            "missing": df.shape[0] - count,
            "mean": mean,
            "std_err": std_err,
            "upper_ci": mean + q * std_err,
            "lower_ci": mean - q * std_err,
            "std": std,
            "iqr": iqr,
            "mad": mad,
            "coef_var": coef_var,
            "range": pd_ptp(df),
            "max": df.max(),
            "min": df.min(),
            "skew": jb[2],
            "kurtosis": jb[3],
            "iqr_normal": iqr / np.diff(stats.norm.ppf([0.25, 0.75])),
            "mad_normal": mad / np.sqrt(2 / np.pi),
            "jarque_bera": jb[0],
            "jarque_bera_pval": jb[1],
            "mode": pd.Series(mode, index=cols),
            "mode_freq": pd.Series(mode_freq, index=cols),
            "median": df.median(),
        }
        final = {k: v for k, v in results.items() if k in self._stats}
        results_df = pd.DataFrame(
            list(final.values()), columns=cols, index=list(final.keys())
        )
        if "percentiles" not in self._stats:
            return self._reorder(results_df)
        # Pandas before 1.0 cannot handle empty DF
        if df.shape[1] > 0:
            # TODO: Remove when extension types support quantile
            perc = _df.quantile(self._percentiles / 100).astype(float)
        else:
            perc = pd.DataFrame(index=self._percentiles / 100, dtype=float)
        perc.index = _percentile_labels(self._percentiles)

        # Add in the names of the percentiles to the output
        self._stats = self._stats + perc.index.tolist()

        return self._reorder(pd.concat([results_df, perc], axis=0))

    @cache_readonly
    def categorical(self) -> pd.DataFrame:
        """
        Descriptive statistics for categorical data

        Returns
        -------
        DataFrame
            The statistics of the categorical columns
        """

        df = self._data.loc[:, list(self._is_cat_like)]
        k = df.shape[1]
        cols = df.columns
        vc = {}
        for col in df:
            counts = df[col].value_counts(normalize=True)
            # unused categories have a count of 0 (nan if all are missing)
            vc[col] = counts[counts > 0]
        distinct = pd.Series({col: vc[col].shape[0] for col in vc}, dtype=np.int64)
        top = {}
        freq = {}
        for col, single in vc.items():
            if single.shape[0] >= self._ntop:
                top[col] = single.index[: self._ntop]
                freq[col] = np.asarray(single.iloc[: self._ntop])
            else:
                val = list(single.index)
                val += [None] * (self._ntop - len(val))
                top[col] = val
                freq_val = list(single)
                freq_val += [np.nan] * (self._ntop - len(freq_val))
                freq[col] = np.asarray(freq_val)
        index = [f"top_{i}" for i in range(1, self._ntop + 1)]
        top_df = pd.DataFrame(top, dtype="object", index=index, columns=cols)
        index = [f"freq_{i}" for i in range(1, self._ntop + 1)]
        freq_df = pd.DataFrame(freq, dtype="object", index=index, columns=cols)

        results = {
            "nobs": pd.Series(np.ones(k, dtype=np.int64) * df.shape[0], index=cols),
            "missing": df.shape[0] - df.count(),
            "distinct": distinct,
        }
        final = {k: v for k, v in results.items() if k in self._stats}
        results_df = pd.DataFrame(
            list(final.values()),
            columns=cols,
            index=list(final.keys()),
            dtype="object",
        )
        if self._compute_top:
            results_df = pd.concat([results_df, top_df], axis=0)
        if self._compute_freq:
            results_df = pd.concat([results_df, freq_df], axis=0)

        return self._reorder(results_df)

    def summary(self) -> SimpleTable:
        """
        Summary table of the descriptive statistics

        Returns
        -------
        SimpleTable
            A table instance supporting export to text, csv and LaTeX

            .. versionchanged:: 0.16.0

               bool categories are printed as True and False instead of 1
               and 0.
        """
        df = self.frame.astype(object)
        if df.isna().any().any():
            df = df.fillna("")
        cols = [str(col) for col in df.columns]
        stubs = [str(idx) for idx in df.index]
        data = df.to_numpy().tolist()

        def _formatter(v):
            if isinstance(v, str):
                return v
            elif isinstance(v, (bool, np.bool_)):
                # bool categories, which the number format prints as 1 and 0
                return str(v)
            try:
                if v // 1 == v:
                    return str(int(v))
                return f"{v:0.4g}"
            except TypeError:
                # categories that are not numbers, e.g., Timestamps or
                # Intervals
                return str(v)

        return SimpleTable(
            data,
            header=cols,
            stubs=stubs,
            title="Descriptive Statistics",
            txt_fmt={"data_fmts": {0: "%s", 1: _formatter}},
            datatypes=[1] * len(data),
        )

    def __str__(self) -> str:
        return str(self.summary().as_text())


ds = Docstring(Description.__doc__)
ds.replace_block("Returns", Parameter(None, "DataFrame", ["Descriptive statistics"]))
ds.replace_block("Attributes", [])
ds.replace_block(
    "See Also",
    [
        (
            [("pandas.DataFrame.describe", None)],
            ["Basic descriptive statistics"],
        ),
        (
            [("Description", None)],
            ["Descriptive statistics class with additional output options"],
        ),
    ],
)


@Appender(str(ds))
def describe(
    data: np.ndarray | pd.Series | pd.DataFrame,
    stats: Sequence[str] | None = None,
    *,
    numeric: bool = True,
    categorical: bool = True,
    alpha: float = 0.05,
    use_t: bool = False,
    percentiles: Sequence[int | float] = PERCENTILES,
    ntop: int = 5,
) -> pd.DataFrame:
    return Description(
        data,
        stats,
        numeric=numeric,
        categorical=categorical,
        alpha=alpha,
        use_t=use_t,
        percentiles=percentiles,
        ntop=ntop,
    ).frame


_DEPRECATED_CONSTANTS = {"MISSING": _MISSING, "QUANTILES": _QUANTILES}
_CONSTANT_REPLACEMENTS = {
    "MISSING": "It has no replacement.",
    "QUANTILES": "Use np.array(PERCENTILES) / 100 instead.",
}


# Names that statsmodels 0.15 had, deprecated until 0.18
_removed_name = deprecated_getattr(
    __name__,
    {
        "PD_LT_2": (
            "statsmodels.compat.pandas:_PD_LT_2",
            VERSION_FLAG,
        ),
        "SP_LT_19": (
            "statsmodels.compat.scipy:_SP_LT_19",
            VERSION_FLAG,
        ),
    },
)


def __getattr__(name):
    # MISSING and QUANTILES are deprecated and warn when they are used
    if name in _DEPRECATED_CONSTANTS:
        warnings.warn(
            f"{name} is deprecated and will be removed in statsmodels 0.18.0. "
            f"{_CONSTANT_REPLACEMENTS[name]}",
            FutureWarning,
            stacklevel=_stacklevel_outside_statsmodels(),
        )
        return _DEPRECATED_CONSTANTS[name]
    return _removed_name(name)
