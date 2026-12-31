"""
Hamilton (2018) filter — regression-based trend-cycle decomposition.

References
----------
Hamilton, J. D. (2018). Why You Should Never Use the Hodrick-Prescott Filter.
*Review of Economics and Statistics*, 100(5), 831-843.
"""

import numpy as np

from statsmodels.tools._validation import PandasWrapper, array_like, int_like
from statsmodels.tsa.ar_model import AutoReg
from statsmodels.tsa.filters.filtertools import CycleTrendResult


def hamilton_filter(x, h=8, p=4):
    r"""
    Hamilton (2018) regression-based trend-cycle decomposition.

    Parameters
    ----------
    x : array_like
        The time series to decompose, 1-d or 2-d with at least ``2 p + h`` observations
    h : int, optional
        Forecast horizon used in the projection.  Hamilton recommends:

        * **8** for quarterly data (two years ahead, default)
        * **24** for monthly data (two years ahead)
        * **2** for annual data

    p : int, optional
        Number of lagged values of ``x`` to include as regressors.
        Hamilton recommends **4** for quarterly data (one year of lags),
        **12** for monthly data (one year of lags), and **1** for annual
        data (following the same one-year-of-lags rule).

    Returns
    -------
    CycleTrendResult
        A result object with fields:

        cycle : ndarray, Series, or DataFrame
            Estimated cyclical component.  The first ``p + h - 1`` values
            are ``NaN`` because no regression can be formed for those
            periods.
        trend : ndarray, Series, or DataFrame
            Estimated trend component.  The first ``p + h - 1`` values are
            likewise ``NaN``.

    See Also
    --------
    statsmodels.tsa.filters.hp_filter.hpfilter
        Hodrick-Prescott filter.
    statsmodels.tsa.filters.bk_filter.bkfilter
        Baxter-King bandpass filter.
    statsmodels.tsa.filters.cf_filter.cffilter
        Christiano-Fitzgerald asymmetric filter.
    statsmodels.tsa.ar_model.AutoReg
        Autoregression estimation using OLS.

    Notes
    -----
    Decomposes a time series into trend and cycle components by projecting
    ``h``-period-ahead values on the ``p`` most recent lags and a constant:

    .. math::

        y_{t+h} = \alpha_0 + \alpha_1 y_t + \alpha_2 y_{t-1}
                  + \cdots + \alpha_p y_{t-p+1} + v_{t+h}

    The cycle at time ``t + h`` is the residual :math:`\hat{v}_{t+h}` from
    this OLS regression.  The trend is the corresponding fitted value.

    Unlike the HP filter, the Hamilton filter uses only lagged information and
    produces stationary residuals when the underlying series is I(1) or I(2).
    [Hamilton2018]_ shows that the HP filter introduces spurious cyclical
    dynamics; the regression-based filter avoids this by construction.

    The regression is estimated once on all available observations (i.e., this
    is *not* a rolling regression).  With ``h = 8`` and ``p = 4`` (the
    quarterly defaults), the first ``11`` observations of the output are
    ``NaN``.

    ``x`` must have at least ``2 * p + h`` observations so that the
    regression has at least ``p + 1`` usable observations (one per
    parameter, including the constant).  At exactly this minimum length,
    the regression is exactly determined and produces a degenerate,
    zero-residual fit -- the returned ``cycle`` is identically zero and
    ``trend`` equals ``x`` over the non-``NaN`` range.  Provide more
    observations than this bare minimum for a meaningful decomposition.

    References
    ----------
    .. [Hamilton2018] Hamilton, J. D. (2018). Why You Should Never Use the
       Hodrick-Prescott Filter. *Review of Economics and Statistics*, 100(5), 831-843.

    Examples
    --------
    >>> import statsmodels.api as sm
    >>> import pandas as pd
    >>> dta = sm.datasets.macrodata.load_pandas().data
    >>> index = pd.period_range('1959Q1', '2009Q3', freq='Q')
    >>> dta = dta.set_axis(index)
    >>> cycle, trend = sm.tsa.filters.hamilton_filter(dta[["infl", "unemp"]], h=8, p=4)

    >>> import matplotlib.pyplot as plt
    >>> fig, ax = plt.subplots()
    >>> ax = cycle.plot(ax=ax, style=['r--', 'b-'])
    >>> title = ax.set_title("Cycle extracted using Hamilton Filter (h=8, p=4)")
    >>> plt.show()

    .. plot:: plots/graphics-hamilton-filter.py
    """
    pw = PandasWrapper(x)
    x = array_like(x, "x", maxdim=2)
    h = int_like(h, "h", strict=True, optional=False)
    p = int_like(p, "p", strict=True, optional=False)
    t = len(x)

    if h < 1:
        raise ValueError("h must be a positive integer.")
    if p < 1:
        raise ValueError("p must be a positive integer.")
    if t < (2 * p + h):
        raise ValueError(
            f"x must have at least 2p + h = {2 * p + h} observations; got {t}."
        )

    if x.ndim == 1:
        cycle, trend = _single_hamilton_filter(x, h, p)
    else:
        cycles = []
        trends = []
        for i in range(x.shape[1]):
            _cycle, _trend = _single_hamilton_filter(x[:, i], h, p)
            cycles.append(_cycle)
            trends.append(_trend)
        cycle = np.column_stack(cycles)
        trend = np.column_stack(trends)

    return CycleTrendResult(
        pw.wrap(cycle, append="cycle"), pw.wrap(trend, append="trend")
    )


def _single_hamilton_filter(x: np.ndarray, h: int, p: int):
    """
    Compute Hamilton's filter for a single series stored as a NumPy array

    Parameters
    ----------
    x : array
        1-d array of time series values
    h : int
        Number of leads to use
    p : int
        Number of lags to use

    Returns
    -------
    cycle : ndarray
        The extracted cycle (nobs, ).
    trend : ndarray
        The extracted trend (nobs, ).
    """
    t = x.shape[0]
    lags = list(range(h, h + p))
    # The scale is 0 / 0 if the regression is exactly determined, and not used
    with np.errstate(divide="ignore", invalid="ignore"):
        res = AutoReg(x, lags=lags, trend="c").fit(use_t=True)

    fitted = res.fittedvalues  # trend values at t+h
    resid = res.resid  # cycle values at t+h

    # Place results at the correct positions in output arrays
    trend = np.full(t, np.nan)
    cycle = np.full(t, np.nan)
    trend[p + h - 1 :] = fitted
    cycle[p + h - 1 :] = resid
    return cycle, trend
