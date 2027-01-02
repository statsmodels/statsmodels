"""
Seasonal Decomposition by Moving Averages
"""
from statsmodels.compat.pandas import _infer_freq_returns_offset

import warnings

import numpy as np
import pandas as pd

from statsmodels.tools._validation import (
    PandasWrapper,
    array_like,
    int_like,
    string_like,
)
from statsmodels.tools.sm_exceptions import _stacklevel_outside_statsmodels
from statsmodels.tsa.filters.filtertools import convolution_filter
from statsmodels.tsa.tsatools import freq_to_period

__all__ = [
    "DecomposeResult",
    "seasonal_decompose",
    "seasonal_mean",
]


def _extrapolate_trend(trend, npoints):
    """
    Replace nan values on trend's end-points with least-squares extrapolated
    values with regression considering npoints closest defined points.

    Parameters
    ----------
    trend : ndarray
        The trend series, which may contain NaN values at the start and/or
        end that will be replaced.
    npoints : int
        The number of closest defined points on each end to use in the
        extrapolating least-squares regression.

    Returns
    -------
    ndarray
        The trend array with NaN values at the endpoints replaced by
        extrapolated values.
    """
    front = next(i for i, vals in enumerate(trend) if not np.any(np.isnan(vals)))
    back = (
        trend.shape[0]
        - 1
        - next(i for i, vals in enumerate(trend[::-1]) if not np.any(np.isnan(vals)))
    )
    front_last = min(front + npoints, back + 1)
    back_first = max(front, back - npoints + 1)

    k, n = np.linalg.lstsq(
        np.c_[np.arange(front, front_last), np.ones(front_last - front)],
        trend[front:front_last],
        rcond=-1,
    )[0]
    extra = (np.arange(0, front) * np.c_[k] + np.c_[n]).T
    if trend.ndim == 1:
        extra = extra.squeeze()
    trend[:front] = extra

    k, n = np.linalg.lstsq(
        np.c_[np.arange(back_first, back + 1), np.ones(back + 1 - back_first)],
        trend[back_first : back + 1],
        rcond=-1,
    )[0]
    extra = (np.arange(back + 1, trend.shape[0]) * np.c_[k] + np.c_[n]).T
    if trend.ndim == 1:
        extra = extra.squeeze()
    trend[back + 1 :] = extra

    return trend


def seasonal_mean(x, period):
    """
    Return means for each period in x

    Parameters
    ----------
    x : array_like
        Time series values, with time in the first axis. If 2d, individual
        series are in columns.

        .. versionchanged:: 0.16.0

           ``x`` is converted with ``array_like``, so a list, tuple, Series
           or DataFrame works where it raised.
    period : int
        The number of periods per cycle, e.g., 12 for monthly data.

    Returns
    -------
    ndarray
        The mean value for each period, ignoring NaNs, with shape
        ``(period,) + x.shape[1:]``. A period without any non-NaN value has
        a NaN mean.
    """
    # dtype=None keeps float32 and complex x as before
    x = array_like(x, "x", dtype=None)
    with warnings.catch_warnings():
        # a period without any non-NaN value has a NaN mean, as before
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.array([np.nanmean(x[i::period], axis=0) for i in range(period)])


def seasonal_decompose(
    x,
    model="additive",
    filt=None,
    period=None,
    two_sided=True,
    extrapolate_trend=0,
):
    """
    Seasonal decomposition using moving averages.

    Parameters
    ----------
    x : array_like
        Time series. If 2d, individual series are in columns. x must contain 2
        complete cycles.

        .. versionchanged:: 0.16.0

           A DataFrame with more than one column is decomposed column by
           column, as a 2d ndarray is, and the components are DataFrames with
           the index and columns of x. It used to raise a TypeError.
    model : {"additive", "multiplicative"}, optional
        Type of seasonal component. The abbreviations "add" and "mul" are accepted.
    filt : array_like, optional
        The filter coefficients for filtering out the seasonal component.
        The concrete moving average method used in filtering is determined by
        two_sided.
    period : int, optional
        Period of the series (eg, 1 for annual, 4 for quarterly, etc). Must be
        used if x is not a pandas object or if the index of x does not have a
        frequency. Overrides default periodicity of x if x is a pandas object
        with a timeseries index. Must be at least 1. A period of 1, such as the
        one of annual data, has no seasonality: the trend is x unless filt is
        given.

        .. versionchanged:: 0.16.0

           A period below 1 raises a ValueError.
    two_sided : bool, optional
        The moving average method used in filtering.
        If True (default), a centered moving average is computed using the
        filt. If False, the filter coefficients are for past values only.
    extrapolate_trend : int or 'period', optional
        If set to > 0, the trend resulting from the convolution is
        linear least-squares extrapolated on both ends (or the single one
        if two_sided is False) considering this many (+1) closest points.
        If set to 'period', use `period` closest points. Setting this parameter
        results in no NaN values in trend or resid components. The default is 0.

        .. versionchanged:: 0.16.0

           The extrapolation at the end of the series uses the closest
           points, including the last trend value. It left out the last
           trend value and used one point further back before. When there
           are no more defined trend values than points to use, both ends
           use all of them; the start left out the last one before.

        .. deprecated:: 0.14
            ``extrapolate_trend="freq"`` is deprecated and will be removed
            in 0.16, use ``extrapolate_trend="period"`` instead.

    Returns
    -------
    DecomposeResult
        An object with seasonal, trend, and resid attributes.

    See Also
    --------
    statsmodels.tsa.filters.bk_filter.bkfilter
        Baxter-King filter.
    statsmodels.tsa.filters.cf_filter.cffilter
        Christiano-Fitzgerald asymmetric, random walk filter.
    statsmodels.tsa.filters.hp_filter.hpfilter
        Hodrick-Prescott filter.
    statsmodels.tsa.filters.hamilton_filter.hamilton_filter
        Hamilton's autoregression-based filter.
    statsmodels.tsa.filters.convolution_filter
        Linear filtering via convolution.
    statsmodels.tsa.seasonal.STL
        Season-Trend decomposition using LOESS.

    Notes
    -----
    This is a naive decomposition. More sophisticated methods should
    be preferred.

    The additive model is Y[t] = T[t] + S[t] + e[t]

    The multiplicative model is Y[t] = T[t] * S[t] * e[t]

    The results are obtained by first estimating the trend by applying
    a convolution filter to the data. The trend is then removed from the
    series and the average of this de-trended series for each period is
    the returned seasonal component.
    """
    pfreq = period
    pw = PandasWrapper(x)
    if period is None:
        if isinstance(x, (pd.Series, pd.DataFrame)):
            index = x.index
            if isinstance(index, pd.PeriodIndex):
                pfreq = index.freq
            else:
                with _infer_freq_returns_offset():
                    pfreq = getattr(index, "freq", None) or getattr(
                        index, "inferred_freq", None
                    )

    x = array_like(x, "x", maxdim=2)
    nobs = len(x)

    if not np.all(np.isfinite(x)):
        raise ValueError("This function does not handle missing values")
    model = string_like(model, "model", options=("additive", "multiplicative", "add", "mul"), lower=True)
    model = "additive" if model in ("additive", "add") else "multiplicative"
    if model == "multiplicative":
        if np.any(x <= 0):
            raise ValueError(
                "Multiplicative seasonality is not appropriate "
                "for zero and negative values"
            )

    if period is None:
        if pfreq is not None:
            pfreq = freq_to_period(pfreq)
            period = pfreq
        else:
            raise ValueError(
                "You must specify a period or x must be a pandas object with "
                "a PeriodIndex or a DatetimeIndex with a freq not set to None"
            )
    period = int_like(period, "period", optional=False, bool_deprecated=True)
    if period < 1:
        # period <= 0 crashed with ZeroDivisionError when building the
        # filter and negative periods silently produced garbage
        raise ValueError(f"period must be >= 1, got {period}")
    if x.shape[0] < 2 * period:
        raise ValueError(
            f"x must have 2 complete cycles requires {2 * period} "
            f"observations. x only has {x.shape[0]} observation(s)"
        )

    if filt is None:
        if period % 2 == 0:  # split weights at ends
            filt = np.array([0.5] + [1] * (period - 1) + [0.5]) / period
        else:
            filt = np.repeat(1.0 / period, period)

    nsides = int(two_sided) + 1
    trend = convolution_filter(x, filt, nsides)

    if isinstance(extrapolate_trend, str):
        extrapolate_trend = string_like(
            extrapolate_trend,
            "extrapolate_trend",
            options=("period", "freq"),
            lower=False,
        )

    if extrapolate_trend == "freq":
        warnings.warn(
            "`extrapolate_trend='freq'` is deprecated and will be "
            "removed in 0.17, use `extrapolate_trend='period'` instead.",
            FutureWarning,
            stacklevel=_stacklevel_outside_statsmodels(),
        )
        extrapolate_trend = "period"

    if extrapolate_trend == "period":
        extrapolate_trend = period - 1

    if extrapolate_trend > 0:
        trend = _extrapolate_trend(trend, extrapolate_trend + 1)

    if model == "multiplicative":
        detrended = x / trend
    else:
        detrended = x - trend

    period_averages = seasonal_mean(detrended, period)

    if model == "multiplicative":
        period_averages /= np.mean(period_averages, axis=0)
    else:
        period_averages -= np.mean(period_averages, axis=0)

    seasonal = np.tile(period_averages.T, nobs // period + 1).T[:nobs]

    if model == "multiplicative":
        resid = x / seasonal / trend
    else:
        resid = detrended - seasonal

    results = []
    for s, name in zip(
        (seasonal, trend, resid, x), ("seasonal", "trend", "resid", None), strict=True,
    ):
        s = s.squeeze()
        # a 1-d component is named, a 2-d component keeps the columns of x
        results.append(pw.wrap(s, columns=name if s.ndim == 1 else None))
    return DecomposeResult(
        seasonal=results[0],
        trend=results[1],
        resid=results[2],
        observed=results[3],
    )


class DecomposeResult:
    """
    Results class for seasonal decompositions

    Parameters
    ----------
    observed : ndarray, Series, or DataFrame
        The data series that has been decomposed.
    seasonal : ndarray, Series, or DataFrame
        The seasonal component of the data series.
    trend : ndarray, Series, or DataFrame
        The trend component of the data series.
    resid : ndarray, Series, or DataFrame
        The residual component of the data series.
    weights : ndarray, Series, or DataFrame, optional
        The weights used to reduce outlier influence.
    """

    def __init__(self, observed, seasonal, trend, resid, weights=None):
        self._seasonal = seasonal
        self._trend = trend
        if weights is None:
            weights = np.ones_like(observed)
            if isinstance(observed, pd.Series):
                weights = PandasWrapper(observed).wrap(weights, columns="weights")
        self._weights = weights
        self._resid = resid
        self._observed = observed

    @property
    def observed(self):
        """Observed data"""
        return self._observed

    @property
    def seasonal(self):
        """The estimated seasonal component"""
        return self._seasonal

    @property
    def trend(self):
        """The estimated trend component"""
        return self._trend

    @property
    def resid(self):
        """The estimated residuals"""
        return self._resid

    @property
    def weights(self):
        """The weights used in the robust estimation"""
        return self._weights

    @property
    def nobs(self):
        """Number of observations"""
        return self._observed.shape[0]

    def plot(
        self,
        observed=True,
        seasonal=True,
        trend=True,
        resid=True,
        weights=False,
    ):
        """
        Plot estimated components

        Parameters
        ----------
        observed : bool, optional
            Include the observed series in the plot
        seasonal : bool, optional
            Include the seasonal component in the plot
        trend : bool, optional
            Include the trend component in the plot
        resid : bool, optional
            Include the residual in the plot
        weights : bool, optional
            Include the weights in the plot (if any)

        Returns
        -------
        matplotlib.figure.Figure
            The figure instance containing the plot.
            In a Jupyter notebook, end the line with ``;`` or assign the result
            to avoid showing the figure twice.
        """
        from pandas.plotting import register_matplotlib_converters

        from statsmodels.graphics.utils import _import_mpl

        plt = _import_mpl()
        register_matplotlib_converters()
        series = [(self._observed, "Observed")] if observed else []
        series += [(self.trend, "trend")] if trend else []

        if self.seasonal.ndim == 1:
            series += [(self.seasonal, "seasonal")] if seasonal else []
        elif isinstance(self.seasonal, pd.DataFrame):
            for col in self.seasonal.columns:
                series += [(self.seasonal[col], "seasonal")] if seasonal else []
        else:
            for i in range(self.seasonal.shape[1]):
                series += [(self.seasonal[:, i], "seasonal")] if seasonal else []

        series += [(self.resid, "residual")] if resid else []
        series += [(self.weights, "weights")] if weights else []

        if isinstance(self._observed, (pd.DataFrame, pd.Series)):
            nobs = self._observed.shape[0]
            xlim = self._observed.index[0], self._observed.index[nobs - 1]
        else:
            xlim = (0, self._observed.shape[0] - 1)

        fig, axs = plt.subplots(len(series), 1, sharex=True)
        for i, (ax, (series, def_name)) in enumerate(zip(axs, series, strict=True)):  # noqa: B020
            if def_name != "residual":
                ax.plot(series)
            else:
                ax.plot(series, marker="o", linestyle="none")
                ax.plot(xlim, (0, 0), color="#000000", zorder=-3)
            name = getattr(series, "name", def_name)
            if def_name != "Observed":
                name = name.capitalize()
            title = ax.set_title if i == 0 and observed else ax.set_ylabel
            title(name)
            ax.set_xlim(xlim)

        fig.tight_layout()
        return fig
