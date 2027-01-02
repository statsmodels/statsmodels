"""Statistical tools for time series analysis"""

from __future__ import annotations

from statsmodels.compat.python import lzip
from statsmodels.compat.scipy import _next_regular

from dataclasses import dataclass
from typing import ClassVar, Literal, NamedTuple
import warnings

import numpy as np
import pandas as pd
from scipy import stats
from scipy.interpolate import interp1d
from scipy.linalg import solve_triangular
from scipy.signal import correlate

from statsmodels.regression.linear_model import OLS, yule_walker
from statsmodels.stats._results_store import ResultsStore
from statsmodels.stats.base import LimitedIterationMixin
from statsmodels.tools._decorators import _python_scalars, _returns_python_scalars
from statsmodels.tools._validation import (
    array_like,
    bool_like,
    float_like,
    int_like,
    string_like,
)
from statsmodels.tools._validation.labels import _match_to_first
from statsmodels.tools.sm_exceptions import (
    CollinearityWarning,
    InfeasibleTestError,
    InterpolationWarning,
    MissingDataError,
    ValueWarning,
    _stacklevel_outside_statsmodels,
)
from statsmodels.tools.tools import add_constant
from statsmodels.tsa._bds import bds
from statsmodels.tsa._innovations import innovations_algo, innovations_filter
from statsmodels.tsa._lagselect import nested_lag_ols
from statsmodels.tsa.adfvalues import mackinnoncrit, mackinnonp
from statsmodels.tsa.tsatools import add_trend, lagmat, lagmat2ds

ArrayLike1D = np.ndarray | pd.Series | list[float]

__all__ = [
    "ADFullerResult",
    "AcfResult",
    "BreakvarHeteroskedasticityResult",
    "CcfResult",
    "CointResult",
    "JackknifeResult",
    "KPSSResult",
    "LevinsonDurbinPacfResult",
    "LevinsonDurbinResult",
    "PacfBurgResult",
    "PacfResult",
    "PccfResult",
    "QStatResult",
    "RURResult",
    "acf",
    "acovf",
    "adfuller",
    "bds",
    "block_jackknife",
    "breakvar_heteroskedasticity_test",
    "ccf",
    "ccovf",
    "coint",
    "grangercausalitytests",
    "innovations_algo",
    "innovations_filter",
    "kpss",
    "lagmat",
    "levinson_durbin",
    "levinson_durbin_pacf",
    "pacf",
    "pacf_burg",
    "pacf_ols",
    "pacf_yw",
    "pccf",
    "q_stat",
    "range_unit_root_test",
    "zivot_andrews",
]

SQRTEPS = np.sqrt(np.finfo(np.double).eps)


def _autolag(
    mod,
    endog,
    exog,
    startlag,
    maxlag,
    method,
    modargs=(),
    fitargs=(),
    regresults=False,
):
    """
    Returns the results for the lag length that maximizes the info criterion

    Parameters
    ----------
    mod : Model class
        Model estimator class
    endog : array_like
        nobs array containing endogenous variable
    exog : array_like
        nobs by (startlag + maxlag) array containing lags and possibly other
        variables
    startlag : int
        The first zero-indexed column to hold a lag.  See Notes.
    maxlag : int
        The highest lag order for lag length selection.
    method : {"aic", "bic", "t-stat"}
        aic - Akaike Information Criterion
        bic - Bayes Information Criterion
        t-stat - Based on last lag
    modargs : tuple, optional
        args to pass to model.  See notes.
    fitargs : tuple, optional
        args to pass to fit.  See notes.
    regresults : bool, optional
        Flag indicating to return optional return results

    Returns
    -------
    icbest : float
        Best information criteria.
    bestlag : int
        The lag length that maximizes the information criterion.
    results : dict, optional
        Dictionary containing all estimation results

    Notes
    -----
    Does estimation like mod(endog, exog[:,:i], *modargs).fit(*fitargs)
    where i goes from lagstart to lagstart+maxlag+1.  Therefore, lags are
    assumed to be in contiguous columns from low to high lag length with
    the highest lag in the last column.
    """
    # TODO: can tcol be replaced by maxlag + 2?
    # TODO: This could be changed to laggedRHS and exog keyword arguments if
    #    this will be more general.

    method = string_like(method, "method", options=("aic", "bic", "t-stat"))
    results = {}
    # Keep only the criterion of each fit unless the results are requested,
    # since every results instance holds several nobs-sized arrays
    crit = {}
    for lag in range(startlag, startlag + maxlag + 1):
        mod_instance = mod(endog, exog[:, :lag], *modargs)
        res = mod_instance.fit()
        if method == "aic":
            crit[lag] = res.aic
        elif method == "bic":
            crit[lag] = res.bic
        else:
            crit[lag] = np.abs(res.tvalues[-1])
        if regresults:
            results[lag] = res

    if method in ("aic", "bic"):
        icbest, bestlag = min((v, k) for k, v in crit.items())
    else:  # method == "t-stat"
        # stop = stats.norm.ppf(.95)
        stop = 1.6448536269514722
        # Default values to ensure that always set
        bestlag = startlag + maxlag
        icbest = 0.0
        for lag in range(startlag + maxlag, startlag - 1, -1):
            icbest = crit[lag]
            bestlag = lag
            if np.abs(icbest) >= stop:
                # Break for first lag with a significant t-stat
                break

    if not regresults:
        return icbest, bestlag
    else:
        return icbest, bestlag, results


def _adf_autolag(x, maxlag, regression, method):
    """
    Select the lag length of the ADF regression from a single QR decomposition

    Parameters
    ----------
    x : ndarray
        The data series, 1d.
    maxlag : int
        The largest number of lagged differences considered.
    regression : {"c", "ct", "ctt", "n"}
        Constant and trend order included in the regression.
    method : {"aic", "bic", "t-stat"}
        The lag length selection criterion.

    Returns
    -------
    tuple or None
        The best criterion value, a float (the absolute t-statistic of the
        last lag for "t-stat"), and the selected number of lagged
        differences, an int. None
        if the regressors are close to singular or the largest regression
        fits almost perfectly. ``_autolag`` is used in these cases.

    Notes
    -----
    Gives the same result as ``_autolag`` with OLS on the regressors
    ``X = [trend, level, lag 1, ..., lag maxlag]`` that ``adfuller`` builds.
    All candidate regressions use the first ``j`` columns of ``X`` and the
    same sample, so ``nested_lag_ols`` gives the criteria of all lag
    lengths from one QR decomposition without forming the lagged regressor
    matrix.
    """
    xdiff = np.diff(x)
    nobs = xdiff.shape[0] - maxlag
    ntrend = len(regression) if regression != "n" else 0
    startlag = ntrend + 1
    k = startlag + maxlag
    # Row t of windows is xdiff[t + maxlag], xdiff[t + maxlag - 1], ...,
    # xdiff[t], i.e., the dependent variable followed by its maxlag lags
    windows = np.lib.stride_tricks.sliding_window_view(xdiff, maxlag + 1)[:, ::-1]
    exog = np.empty((nobs, startlag))
    exog[:, :ntrend] = np.vander(np.arange(1.0, nobs + 1), ntrend, increasing=True)
    exog[:, ntrend] = x[maxlag:-1]
    # OLS treats singular values below ncols * eps times the largest one as
    # zero
    res = nested_lag_ols(
        windows[:, 0], windows[:, 1:], exog, rcond=k * np.finfo(float).eps
    )
    if res is None:
        return None

    if method == "t-stat":
        crit = np.abs(res.tvalues_last)
        # stop = stats.norm.ppf(.95)
        significant = np.flatnonzero(crit >= 1.6448536269514722)
        bestlag = significant[-1] if significant.size else 0
    else:
        ssr = res.ssr
        nobs2 = nobs / 2.0
        llf = -nobs2 * np.log(2 * np.pi) - nobs2 * np.log(ssr / nobs) - nobs2
        penalty = 2.0 if method == "aic" else np.log(nobs)
        crit = -2 * llf + penalty * res.df_model
        bestlag = np.argmin(crit)
    return crit[bestlag], int(bestlag)


def _adf_max_maxlag(nobs, regression):
    """
    The largest number of lagged differences of the ADF regression

    Parameters
    ----------
    nobs : int
        The number of observations of the series.
    regression : {"c", "ct", "ctt", "n"}
        Constant and trend order included in the regression.

    Returns
    -------
    int
        The largest maxlag, ``min(nobs // 2 - ntrend - 1,
        (nobs - ntrend - 3) // 2)``, where ntrend is the number of trend
        terms. It is negative if the sample is too short for any lag.
    """
    ntrend = len(regression) if regression != "n" else 0
    # The regression with maxlag lags has nobs - 1 - maxlag rows and
    # 1 + ntrend + maxlag columns. The second bound keeps at least one
    # residual degree of freedom; it is only binding when ntrend is 0 and
    # nobs is even, where nobs // 2 - 1 lags would give an exact fit.
    return min(nobs // 2 - ntrend - 1, (nobs - ntrend - 3) // 2)


def _adf_default_maxlag(nobs, regression):
    """
    The default maxlag of adfuller

    Parameters
    ----------
    nobs : int
        The number of observations of the series.
    regression : {"c", "ct", "ctt", "n"}
        Constant and trend order included in the regression.

    Returns
    -------
    int
        ``ceil(12 * (nobs / 100) ** (1 / 4))`` (Schwert, 1989), or the
        largest maxlag of the regression if that is smaller.

    Raises
    ------
    ValueError
        If the sample is too short for the regression.
    """
    # from Greene referencing Schwert 1989
    maxlag = int(np.ceil(12.0 * np.power(nobs / 100.0, 1 / 4.0)))
    maxlag = min(_adf_max_maxlag(nobs, regression), maxlag)
    if maxlag < 0:
        raise ValueError(
            "sample size is too short to use selected regression component"
        )
    return maxlag


@dataclass(frozen=True, slots=True, repr=False)
class ADFullerResult(LimitedIterationMixin[float]):
    """
    Result of :func:`adfuller`.

    Parameters
    ----------
    statistic : float
        The test statistic.
    pvalue : float
        MacKinnon's approximate p-value based on MacKinnon (1994, 2010).
    lags : int
        The number of lags used.
    nobs : int
        The number of observations used for the ADF regression and
        calculation of the critical values.
    critical_values : dict of str to float
        Critical values for the test statistic at the 1 %, 5 %, and 10 %
        levels. Based on MacKinnon (2010).
    icbest : float or None
        The criterion of the selected lag length if autolag is not None,
        otherwise None: the smallest AIC or BIC, or with "t-stat" the
        absolute t-statistic of the last lag.
    resstore : ResultsStore or None
        A dummy class with results attached as attributes, if ``store`` was
        True, otherwise None.

    Notes
    -----
    Unpacks as ``statistic, pvalue = result``. Other values are only
    accessible using attributes.
    """

    statistic: float
    pvalue: float
    lags: int
    nobs: int
    critical_values: dict[str, float]
    icbest: float | None
    resstore: ResultsStore | None

    _iter_fields: ClassVar[tuple[str, ...]] = ("statistic", "pvalue")

    def __repr__(self) -> str:
        return f"""\
{self.__class__.__name__}
ADF Statistic: {self.statistic:0.5f}
P-value: {self.pvalue:0.5f}
Used Lag: {self.lags}
Nobs: {self.nobs}
Critical Values: {self.critical_values}
"""


# See:
# Ng and Perron(2001), Lag length selection and the construction of unit root
# tests with good size and power, Econometrica, Vol 69 (6) pp 1519-1554
# TODO: include drift keyword, only valid with regression == "c"
# just changes the distribution of the test statistic to a t distribution
def adfuller(
    x,
    maxlag: int | None = None,
    regression="c",
    autolag="AIC",
    store=False,
    regresults=False,
    *,
    result_object: bool | None = None,
):
    """
    Augmented Dickey-Fuller unit root test

    The Augmented Dickey-Fuller test can be used to test for a unit root in a
    univariate process in the presence of serial correlation.

    Parameters
    ----------
    x : array_like, 1d
        The data series to test.
    maxlag : int, optional
        Maximum lag which is included in test. If ``None``,
        ``ceil(12 * (nobs / 100) ** (1 / 4))`` is used, or
        ``min(nobs // 2 - ntrend - 1, (nobs - ntrend - 3) // 2)`` if that is
        smaller, where ntrend is the number of trend terms in
        ``regression``. A larger maxlag raises ValueError.
    regression : {"c","ct","ctt","n"}, optional
        Constant and trend order to include in regression.

        * "c" : constant only (default).
        * "ct" : constant and trend.
        * "ctt" : constant, and linear and quadratic trend.
        * "n" : no constant, no trend.

    autolag : {"AIC", "BIC", "t-stat", None}, optional
        Method to use when automatically determining the lag length among the
        values 0, 1, ..., maxlag.

        * If "AIC" (default) or "BIC", then the number of lags is chosen
          to minimize the corresponding information criterion.
        * "t-stat" based choice of maxlag.  Starts with maxlag and drops a
          lag until the t-statistic on the last lag length is significant
          using a 5%-sized test.
        * If None, then the number of included lags is set to maxlag.
    store : bool, optional
        If True, then a result instance is returned additionally to
        the adf statistic. Default is False.
    regresults : bool, optional
        If True, the full regression results are returned. Default is False.
    result_object : bool, optional
        Flag indicating whether to return the results as an
        ``ADFullerResult`` instead of a plain tuple. If ``None``
        (the default), the current tuple-returning behavior is used and a
        ``FutureWarning`` is issued.

        .. deprecated:: 0.15.0

            In release 0.17.0 or after July 2027, whichever is later, the
            default will change to always return an ``ADFullerResult``.
            Set ``result_object=True`` to opt in now, or
            ``result_object=False`` to silence the warning and keep the
            current return type.

    Returns
    -------
    ADFullerResult
        If ``result_object=True``, a result object with fields ``statistic``,
        ``pvalue``, ``lags``, ``nobs``, ``critical_values``, ``icbest``,
        and ``resstore`` (``icbest``/``resstore`` are ``None`` when not
        computed). See :class:`~statsmodels.tsa.stattools.ADFullerResult`.

    Otherwise (the deprecated default), a plain tuple whose length depends
    on `store` and `autolag`, made up of a subset of:

    statistic : float
        The test statistic.
    pvalue : float
        MacKinnon's approximate p-value based on MacKinnon (1994, 2010).
    lags : int
        The number of lags used.
    nobs : int
        The number of observations used for the ADF regression and calculation
        of the critical values.
    critical_values : dict
        Critical values for the test statistic at the 1 %, 5 %, and 10 %
        levels. Based on MacKinnon (2010).
    icbest : float
        The criterion of the selected lag length if autolag is not None:
        the smallest AIC or BIC, or with "t-stat" the absolute t-statistic
        of the last lag.
    resstore : ResultsStore, optional
        A dummy class with results attached as attributes.

    Notes
    -----
    The null hypothesis of the Augmented Dickey-Fuller is that there is a unit
    root, with the alternative that there is no unit root. If the pvalue is
    above a critical size, then we cannot reject that there is a unit root.

    The p-values are obtained through regression surface approximation from
    MacKinnon 1994, but using the updated 2010 tables. If the p-value is close
    to significant, then the critical values should be used to judge whether
    to reject the null.

    The autolag option and maxlag for it are described in Greene.

    See the notebook `Stationarity and detrending (ADF/KPSS)
    <../examples/notebooks/generated/stationarity_detrending_adf_kpss.html>`__
    for an overview.

    References
    ----------
    .. [1] W. Green.  "Econometric Analysis," 5th ed., Pearson, 2003.

    .. [2] Hamilton, J.D.  "Time Series Analysis".  Princeton, 1994.

    .. [3] MacKinnon, J.G. 1994.  "Approximate asymptotic distribution functions for
        unit-root and cointegration tests.  *Journal of Business and Economic
        Statistics* 12, 167-76.

    .. [4] MacKinnon, J.G. 2010. "Critical Values for Cointegration Tests."  Queen's
        University, Dept of Economics, Working Papers.  Available at
        http://ideas.repec.org/p/qed/wpaper/1227.html
    """
    x = array_like(x, "x", ndim=1)
    maxlag = int_like(maxlag, "maxlag", optional=True, bool_deprecated="numpy")
    regression = string_like(regression, "regression", options=("c", "ct", "ctt", "n"))
    autolag = string_like(
        autolag, "autolag", optional=True, options=("aic", "bic", "t-stat")
    )
    store = bool_like(store, "store")
    regresults = bool_like(regresults, "regresults")
    result_object = bool_like(result_object, "result_object", optional=True)

    if x.max() == x.min():
        raise ValueError("Invalid input, x is constant")

    if regresults:
        store = True

    nobs = x.shape[0]

    max_maxlag = _adf_max_maxlag(nobs, regression)
    if maxlag is None:
        maxlag = _adf_default_maxlag(nobs, regression)
    elif maxlag > max_maxlag:
        raise ValueError(
            f"maxlag must be less than or equal to {max_maxlag} when nobs is "
            f'{nobs} and regression is "{regression}"'
        )
    xdiff = np.diff(x)

    if store:
        resstore = ResultsStore()
    if autolag:
        # search for lag length with smallest information criteria
        # Note: use the same number of observations to have comparable IC
        # aic and bic: smaller is better
        lag_search = None
        if not regresults:
            # All lag lengths from one QR decomposition, without forming the
            # lagged regressor matrix
            lag_search = _adf_autolag(x, maxlag, regression, autolag)
        if lag_search is not None:
            icbest, bestlag = lag_search
        else:
            xdall = lagmat(xdiff[:, None], maxlag, trim="both", original="in")
            nobs = xdall.shape[0]
            xdall[:, 0] = x[-nobs - 1 : -1]  # replace 0 xdiff with level of x
            xdshort = xdiff[-nobs:]
            if regression != "n":
                fullRHS = add_trend(xdall, regression, prepend=True)
            else:
                fullRHS = xdall
            startlag = fullRHS.shape[1] - xdall.shape[1] + 1
            # 1 for level
            if not regresults:
                icbest, bestlag = _autolag(
                    OLS, xdshort, fullRHS, startlag, maxlag, autolag
                )
            else:
                icbest, bestlag, alres = _autolag(
                    OLS,
                    xdshort,
                    fullRHS,
                    startlag,
                    maxlag,
                    autolag,
                    regresults=regresults,
                )
                resstore.autolag_results = alres

            icbest = float(icbest)
            bestlag -= startlag  # convert to lag not column index
        usedlag = bestlag
    else:
        usedlag = maxlag
        icbest = None

    # run ols with the selected or fixed lag on the full available sample
    xdall = lagmat(xdiff[:, None], usedlag, trim="both", original="in")
    nobs = xdall.shape[0]
    xdall[:, 0] = x[-nobs - 1 : -1]  # replace 0 xdiff with level of x
    xdshort = xdiff[-nobs:]
    if regression != "n":
        resols = OLS(xdshort, add_trend(xdall[:, : usedlag + 1], regression)).fit()
    else:
        resols = OLS(xdshort, xdall[:, : usedlag + 1]).fit()

    adfstat = float(resols.tvalues[0])
    #    adfstat = (resols.params[0]-1.0)/resols.bse[0]
    # the "asymptotically correct" z statistic is obtained as
    # nobs/(1-np.sum(resols.params[1:-(trendorder+1)])) (resols.params[0] - 1)
    # I think this is the statistic that is used for series that are integrated
    # for orders higher than I(1), ie., not ADF but cointegration tests.

    # Get approx p-value and critical values
    pvalue = mackinnonp(adfstat, regression=regression, N=1)
    critvalues = mackinnoncrit(N=1, regression=regression, nobs=nobs).tolist()
    critvalues = {
        "1%": critvalues[0],
        "5%": critvalues[1],
        "10%": critvalues[2],
    }
    if store:
        resstore.resols = resols
        resstore.maxlag = maxlag
        resstore.usedlag = usedlag
        resstore.adfstat = adfstat
        resstore.critvalues = critvalues
        resstore.nobs = nobs
        resstore.H0 = "The coefficient on the lagged level equals 1 - unit root"
        resstore.HA = "The coefficient on the lagged level < 1 - stationary"
        resstore.icbest = icbest
        resstore._str = "Augmented Dickey-Fuller Test Results"
    else:
        resstore = None

    if result_object is None:
        warnings.warn(
            "adfuller currently returns a plain tuple whose length depends "
            "on the store and autolag arguments. In release 0.17 or after "
            "July 2027, whichever is later, the default behavior will "
            "switch to always returning an ADFullerResult. Set "
            "result_object=True to switch now, or result_object=False "
            "to keep the current behavior and silence this warning.",
            FutureWarning,
            stacklevel=_stacklevel_outside_statsmodels(),
        )
    if result_object:
        return ADFullerResult(
            adfstat, pvalue, usedlag, nobs, critvalues, icbest, resstore
        )
    if store:
        return adfstat, pvalue, critvalues, resstore
    elif not autolag:
        return adfstat, pvalue, usedlag, nobs, critvalues
    else:
        return adfstat, pvalue, usedlag, nobs, critvalues, icbest


def acovf(x, adjusted=False, demean=True, fft=True, missing="none", nlag=None):
    """
    Estimate autocovariances

    Parameters
    ----------
    x : array_like
        Time series data. Must be 1d.
    adjusted : bool, optional
        If True, then denominators is n-k, otherwise n.
    demean : bool, optional
        If True, then subtract the mean x from each element of x.
    fft : bool, optional
        If True, use FFT convolution.  This method should be preferred
        for long time series.
    missing : {"none", "raise", "conservative", "drop"}, optional
        Specifies how the NaNs are to be treated. "none" performs no checks.
        "raise" raises an exception if NaN values are found. "drop" removes
        the missing observations and then estimates the autocovariances
        treating the non-missing as contiguous. "conservative" computes the
        autocovariance using nan-ops so that nans are removed when computing
        the mean and cross-products that are used to estimate the
        autocovariance. When using "conservative", n is set to the number of
        non-missing observations.
    nlag : int, optional
        Limit the number of autocovariances returned.  Size of returned
        array is nlag + 1.  Setting nlag when fft is False uses a simple,
        direct estimator of the autocovariances that only computes the first
        nlag + 1 values. This can be much faster when the time series is long
        and only a small number of autocovariances are needed.

    Returns
    -------
    ndarray
        The estimated autocovariances.

    References
    ----------
    .. [1] Parzen, E., 1963. On spectral analysis with missing observations
           and amplitude modulation. Sankhya: The Indian Journal of
           Statistics, Series A, pp.383-392.
    """
    adjusted = bool_like(adjusted, "adjusted")
    demean = bool_like(demean, "demean")
    fft = bool_like(fft, "fft", optional=False)
    missing = string_like(
        missing, "missing", options=("none", "raise", "conservative", "drop")
    )
    nlag = int_like(nlag, "nlag", optional=True, bool_deprecated="numpy")

    x = array_like(x, "x", ndim=1)

    if missing == "none":
        deal_with_masked = False
    else:
        deal_with_masked = has_missing(x)
    notmask_bool = ~np.isnan(x)
    if deal_with_masked:
        if missing == "raise":
            raise MissingDataError("NaNs were encountered in the data")
        if missing == "drop" and notmask_bool.sum() == 0:
            raise ValueError("All observations are missing after dropping.")
        if missing == "conservative":
            # Must copy for thread safety
            x = x.copy()
            x[~notmask_bool] = 0
        else:  # "drop"
            x = x[notmask_bool]  # copies non-missing
        notmask_int = notmask_bool.astype(int)  # int

    if demean and deal_with_masked:
        # whether "drop" or "conservative":
        x_valid = x if missing == "drop" else x[notmask_bool]
        if x_valid.size > 0 and np.ptp(x_valid) == 0:
            xo = np.zeros_like(x)
        else:
            xo = x - x.sum() / notmask_int.sum()
            if missing == "conservative":
                xo[~notmask_bool] = 0
    elif demean:
        if x.size > 0 and np.ptp(x) == 0:
            xo = np.zeros_like(x)
        else:
            xo = x - x.mean()
    else:
        xo = x

    n = len(x)
    if nlag is not None and nlag < 0:
        raise ValueError(f"nlag must be non-negative, got {nlag}")
    lag_len = nlag
    if nlag is None:
        lag_len = n - 1
    elif nlag > n - 1:
        raise ValueError("nlag must be smaller than nobs - 1")

    if not fft and nlag is not None:
        acov = np.empty(lag_len + 1)
        acov[0] = xo.dot(xo)
        for i in range(lag_len):
            acov[i + 1] = xo[i + 1 :].dot(xo[: -(i + 1)])
        if not deal_with_masked or missing == "drop":
            if adjusted:
                acov /= n - np.arange(lag_len + 1)
            else:
                acov /= n
        elif adjusted:
            divisor = np.empty(lag_len + 1, dtype=np.int64)
            divisor[0] = notmask_int.sum()
            for i in range(lag_len):
                divisor[i + 1] = notmask_int[i + 1 :].dot(notmask_int[: -(i + 1)])
            divisor[divisor == 0] = 1
            acov /= divisor
        else:  # biased, missing data but npt "drop"
            acov /= notmask_int.sum()
        return acov

    if adjusted and deal_with_masked and missing == "conservative":
        d = np.correlate(notmask_int, notmask_int, "full")
        d[d == 0] = 1
    elif adjusted:
        xi = np.arange(1, n + 1)
        d = np.hstack((xi, xi[:-1][::-1]))
    elif deal_with_masked:
        # biased and NaNs given and ("drop" or "conservative")
        d = notmask_int.sum() * np.ones(2 * n - 1)
    else:  # biased and no NaNs or missing=="none"
        d = n * np.ones(2 * n - 1)

    if fft:
        nobs = len(xo)
        n = _next_regular(2 * nobs + 1)
        Frf = np.fft.fft(xo, n=n)
        acov = np.fft.ifft(Frf * np.conjugate(Frf))[:nobs] / d[nobs - 1 :]
        acov = acov.real
    else:
        acov = np.correlate(xo, xo, "full")[n - 1 :] / d[n - 1 :]

    if deal_with_masked and notmask_bool.sum() == 0:
        acov[:] = np.nan

    if nlag is not None:
        # Copy to allow gc of full array rather than view
        return acov[: lag_len + 1].copy()
    return acov


class JackknifeResult(NamedTuple):
    """
    Result of :func:`block_jackknife`.

    Parameters
    ----------
    theta_jack : float or ndarray
        The bias-corrected jackknife point estimate.
    se : float or ndarray
        The jackknife standard error estimate.
    """

    theta_jack: float | np.ndarray
    se: float | np.ndarray


def block_jackknife(x, statistic, n_blocks=-1):
    """
    Delete-k (block) jackknife estimate of bias and standard error

    Computes the jackknife point estimate and standard error of a statistic
    by systematically leaving out contiguous blocks of the sample and
    recomputing the statistic, generalizing the classical delete-1 jackknife
    to allow for serial dependence in the data.

    Parameters
    ----------
    x : array_like
        The data series, 1-D.
    statistic : callable
        Function that takes an array and returns a scalar or array-valued
        estimate.
    n_blocks : int, optional
        The number of blocks to use. If -1 (default), uses ``n_blocks =
        len(x)``, i.e., the classical delete-1 jackknife.

    Returns
    -------
    JackknifeResult
        A result object with fields:

        theta_jack : float or ndarray
            The bias-corrected jackknife point estimate.
        se : float or ndarray
            The jackknife standard error estimate.

    Notes
    -----
    For data with serial dependence, ``n_blocks`` should be chosen small
    enough (equivalently, block size large enough) that observations in
    different blocks are approximately uncorrelated; this is a modeling
    choice left to the user and is not verified automatically.

    This implementation performs single-order bias correction only. A
    known residual bias of order O(1/n^2) remains uncorrected; an iterated
    jackknife (Schucany, Gray & Owen 1971) would address this at added
    computational cost. Additionally, non-overlapping block placement
    introduces some sensitivity to the arbitrary choice of block
    boundaries; overlapping/moving-block schemes (Kunsch 1989) would
    reduce this. Both are natural extensions but out of scope here.

    To avoid O(n_blocks * n) cumulative memory allocation, a single
    internal buffer is allocated once and reused across all delete-block
    computations. As a result, ``statistic`` must not modify the array
    it receives in place; doing so will silently corrupt results in
    later iterations.

    References
    ----------
    .. [1] Quenouille, M.H. (1949). "Approximate tests of correlation in
       time-series." Journal of the Royal Statistical Society, Series B,
       11: 68-84.
    .. [2] Tukey, J.W. (1958). "Bias and confidence in not-quite large
       samples." Annals of Mathematical Statistics, 29: 614.
    .. [3] Kunsch, H.R. (1989). "The jackknife and the bootstrap for
       general stationary observations." Annals of Statistics, 17:
       1217-1241.

    Examples
    --------
    >>> import numpy as np
    >>> from statsmodels.tsa.stattools import block_jackknife
    >>> rng = np.random.default_rng(12345)
    >>> x = rng.standard_normal(100)
    >>> theta_jack, se = block_jackknife(x, np.mean, n_blocks=10)
    """
    x = array_like(x, "x", ndim=1)
    n = x.shape[0]

    if n_blocks == -1:
        n_blocks = n
    n_blocks = int_like(n_blocks, "n_blocks")

    if n_blocks <= 1:
        raise ValueError("n_blocks must be greater than 1.")
    if n_blocks > n:
        raise ValueError("n_blocks cannot exceed the number of observations.")
    if not callable(statistic):
        raise ValueError("statistic must be callable.")

    block_sizes = np.full(n_blocks, n // n_blocks)
    block_sizes[: n % n_blocks] += 1
    block_bounds = np.cumsum(block_sizes)

    theta_full = np.asarray(statistic(x))

    max_reduced_len = n - block_sizes.min()
    buffer = np.empty(max_reduced_len, dtype=float)

    theta_delete = np.empty((n_blocks,) + theta_full.shape, dtype=float)
    start = 0
    for b in range(n_blocks):
        end = block_bounds[b]
        reduced_len = n - (end - start)

        buffer[:start] = x[:start]
        buffer[start:reduced_len] = x[end:]

        theta_delete[b] = statistic(buffer[:reduced_len])
        start = end

    pseudo_values = n_blocks * theta_full - (n_blocks - 1) * theta_delete
    theta_jack = np.mean(pseudo_values, axis=0)
    variance = np.sum((pseudo_values - theta_jack) ** 2, axis=0) / (
        n_blocks * (n_blocks - 1)
    )
    se = np.sqrt(variance)

    if theta_full.shape == ():
        theta_jack = float(theta_jack)
        se = float(se)

    return JackknifeResult(theta_jack, se)


class QStatResult(NamedTuple):
    """
    Result of :func:`q_stat`.

    Parameters
    ----------
    statistic : ndarray
        Ljung-Box Q-statistic for autocorrelation parameters.
    pvalue : ndarray
        P-value of the Q statistic.
    """

    statistic: np.ndarray
    pvalue: np.ndarray


def q_stat(x, nobs):
    """
    Compute Ljung-Box Q Statistic

    Parameters
    ----------
    x : array_like
        Array of autocorrelation coefficients.  Can be obtained from acf.
        The array is 1-D; a column with shape (nlags, 1) is also accepted.

        .. versionchanged:: 0.16.0

           A column with shape (nlags, 1) now gives the same result as the
           1-D array, and input with more than one column raises
           ValueError.
    nobs : int
        Number of observations in the entire sample (ie., not just the length
        of the autocorrelation function results).

    Returns
    -------
    QStatResult
        A result object with fields:

        statistic : ndarray
            Ljung-Box Q-statistic for autocorrelation parameters.
        pvalue : ndarray
            P-value of the Q statistic.

    See Also
    --------
    statsmodels.stats.diagnostic.acorr_ljungbox
        Ljung-Box Q-test for autocorrelation in time series based
        on a time series rather than the estimated autocorrelation
        function.

    Notes
    -----
    Designed to be used with acf.
    """
    x = array_like(x, "x", ndim=1)
    nobs = int_like(nobs, "nobs")
    if nobs <= len(x):
        raise ValueError(
            f"nobs must be larger than the number of lags in x, got nobs={nobs}, "
            f"len(x)={len(x)}"
        )

    ret = (
        nobs * (nobs + 2) * np.cumsum((1.0 / (nobs - np.arange(1, len(x) + 1))) * x**2)
    )
    chi2 = stats.chi2.sf(ret, np.arange(1, len(x) + 1))
    return QStatResult(ret, chi2)


# NOTE: Changed unbiased to False
# see for example
# http://www.itl.nist.gov/div898/handbook/eda/section3/autocopl.htm
class AcfResult(NamedTuple):
    """
    Result of :func:`acf`.

    Parameters
    ----------
    acf : ndarray
        The autocorrelation function for lags 0, 1, ..., nlags. Shape
        (nlags+1,).
    confint : ndarray or None
        Confidence intervals for the ACF at lags 0, 1, ..., nlags. Shape
        (nlags + 1, 2). ``None`` unless ``alpha`` was not None.
    qstat : ndarray or None
        The Ljung-Box Q-statistic for autocorrelation parameters. ``None``
        unless ``qstat`` was True.
    pvalues : ndarray or None
        The p-values associated with the Q-statistics of the Ljung-Box
        autocorrelation test. ``None`` unless ``qstat`` was True.
    """

    acf: np.ndarray
    confint: np.ndarray | None
    qstat: np.ndarray | None
    pvalues: np.ndarray | None


def _rescale_for_correlation(x):
    """Avoid overflow in lag products without changing correlation units."""
    # A centered FFT coefficient can be as large as 2 * n * max(abs(x)).
    # Ignore NaNs here so acovf can still apply its missing-data policy.
    peak = np.fmax.reduce(np.abs(x), axis=None, initial=0.0)
    limit = np.sqrt(np.finfo(float).max) / (2 * max(x.size, 1))
    if np.isfinite(peak) and peak > limit:
        # A power of two preserves small differences between large values.
        return np.ldexp(x, -np.frexp(peak)[1])
    return x


def _float_not_bool(value, name, optional=False):
    """
    float_like for arguments that have never accepted a bool

    A bool read as 0 or 1 would give, for example, intervals of infinite width
    for alpha=False.
    """
    if isinstance(value, (bool, np.bool_)):
        extra = " or None" if optional else ""
        raise TypeError(f"{name} must be float_like (float or np.inexact){extra}")
    return float_like(value, name, optional=optional)


def acf(
    x,
    adjusted=False,
    nlags=None,
    qstat=False,
    fft=True,
    alpha=None,
    bartlett_confint=True,
    missing="none",
    *,
    result_object: bool | None = None,
):
    """
    Calculate the autocorrelation function

    Parameters
    ----------
    x : array_like
       The time series data.
    adjusted : bool, optional
       If True, then denominators for autocovariance are n-k, otherwise n.
    nlags : int, optional
        Number of lags to return autocorrelation for. If not provided,
        uses min(10 * np.log10(nobs), nobs - 1). The returned value
        includes lag 0 (ie., 1) so size of the acf vector is (nlags + 1,).
        When missing is "drop" or "conservative", nobs is the number of
        non-missing observations.

        .. versionchanged:: 0.16.0

           The default counts only the non-missing observations when
           missing is "drop" or "conservative". It used to count the NaNs
           as observations, so it could give more lags, or raise because
           the default was not smaller than the number of non-missing
           observations.

        .. deprecated:: 0.16.0

           nlags that is not smaller than the number of observations emits a
           ``FutureWarning``, and only the lags that can be computed are
           returned, as before. It will raise a ``ValueError`` in statsmodels
           0.18.
    qstat : bool, optional
        If True, returns the Ljung-Box q statistic for each autocorrelation
        coefficient.  See q_stat for more information.
    fft : bool, optional
        If True, computes the ACF via FFT.
    alpha : float, optional
        If a number is given, the confidence intervals for the given level are
        returned. For instance if alpha=.05, 95 % confidence intervals are
        returned where the standard deviation is computed according to
        Bartlett's formula.

        .. versionchanged:: 0.16.0

           The intervals are finite for ``alpha`` below about 1e-16. Their
           width was infinite.

        .. deprecated:: 0.16.0

           alpha=1, which gives intervals of zero width, emits a
           ``FutureWarning`` and will raise a ``ValueError`` in statsmodels
           0.18.
    bartlett_confint : bool, optional
        Confidence intervals for ACF values are generally placed at 2
        standard errors around r_k. The formula used for standard error
        depends upon the situation. If the autocorrelations are being used
        to test for randomness of residuals as part of the ARIMA routine,
        the standard errors are determined assuming the residuals are white
        noise. The approximate formula for any lag is that standard error
        of each r_k = 1/sqrt(N). See section 9.4 of [2] for more details on
        the 1/sqrt(N) result. For more elementary discussion, see section 5.3.2
        in [3].
        For the ACF of raw data, the standard error at a lag k is
        found as if the right model was an MA(k-1). This allows the possible
        interpretation that if all autocorrelations past a certain lag are
        within the limits, the model might be an MA of order defined by the
        last significant autocorrelation. In this case, a moving average
        model is assumed for the data and the standard errors for the
        confidence intervals should be generated using Bartlett's formula.
        For more details on Bartlett formula result, see section 7.2 in [2].
    missing : {"none", "raise", "conservative", "drop"}, optional
        Specifies how the NaNs are to be treated. "none" performs no checks.
        "raise" raises an exception if NaN values are found. "drop" removes
        the missing observations and then estimates the autocovariances
        treating the non-missing as contiguous. "conservative" computes the
        autocovariance using nan-ops so that nans are removed when computing
        the mean and cross-products that are used to estimate the
        autocovariance. When using "conservative", n is set to the number of
        non-missing observations.
    result_object : bool, optional
        Flag indicating whether to return the results as an ``AcfResult``
        instead of a plain tuple. ``AcfResult`` always carries all four
        fields, matching the legacy tuple's contents only when both
        ``qstat`` is True and ``alpha`` is not None; that combination is
        always returned, with no warning. Requesting only one of
        ``qstat`` or ``alpha`` still returns the shorter legacy tuple by
        default and issues a ``FutureWarning``, because ``AcfResult``
        would change how many values are returned. Ignored when
        ``qstat`` is False and ``alpha`` is None, since ``acf`` returns a
        single array in that case.

        .. deprecated:: 0.15.0

            In release 0.17.0 or after July 2027, whichever is later, the
            default will change to always return an ``AcfResult``. Set
            ``result_object=True`` to opt in now, or
            ``result_object=False`` to silence the warning and keep the
            current return type.

    Returns
    -------
    acf : ndarray
        The autocorrelation function for lags 0, 1, ..., nlags. Shape
        (nlags+1,). Returned directly (not part of a tuple) unless
        ``qstat`` is True or ``alpha`` is not None.
    AcfResult
        A result object with fields ``acf``, ``confint``, ``qstat`` and
        ``pvalues`` (each of the latter three is ``None`` when it was not
        computed). See :class:`~statsmodels.tsa.stattools.AcfResult`.

        This is returned whenever ``result_object=True``. It is also
        returned by default when both ``qstat`` is True and ``alpha`` is
        not None, because ``AcfResult`` then has exactly the same four
        values as the legacy tuple; that case is adopted silently.
        Requesting only one of ``qstat`` or ``alpha`` still returns the
        shorter legacy tuple below and warns, since ``AcfResult`` would
        change how many values are returned.
    confint : ndarray, optional
        Confidence intervals for the ACF at lags 0, 1, ..., nlags. Shape
        (nlags + 1, 2). Returned (as part of a plain tuple, the
        deprecated default) if alpha is not None. The confidence
        intervals are centered on the estimated ACF values. This behavior
        differs from plot_acf which centers the confidence intervals on 0.
    qstat : ndarray, optional
        The Ljung-Box Q-Statistic for lags 1, 2, ..., nlags (excludes lag
        zero). Returned (as part of a plain tuple, the deprecated
        default) if qstat is True.
    pvalues : ndarray, optional
        The p-values associated with the Q-statistics for lags 1, 2, ...,
        nlags (excludes lag zero). Returned (as part of a plain tuple,
        the deprecated default) if qstat is True.

    Notes
    -----
    The acf at lag 0 (ie., 1) is returned.

    For very long time series it is recommended to use fft convolution instead.
    When fft is False uses a simple, direct estimator of the autocovariances
    that only computes the first nlag + 1 values. This can be much faster when
    the time series is long and only a small number of autocovariances are
    needed.

    If adjusted is true, the denominator for the autocovariance is adjusted
    for the loss of data.

    .. versionchanged:: 0.16.0

       Returns 1.0 for lag 0 and NaN for lags 1 and higher when `x` is
       constant.
       Large finite values are rescaled before computing autocorrelations
       to avoid overflow.

    References
    ----------
    .. [1] Parzen, E., 1963. On spectral analysis with missing observations
       and amplitude modulation. Sankhya: The Indian Journal of
       Statistics, Series A, pp.383-392.
    .. [2] Brockwell and Davis, 1987. Time Series Theory and Methods
    .. [3] Brockwell and Davis, 2010. Introduction to Time Series and
       Forecasting, 2nd edition.

    See Also
    --------
    statsmodels.tsa.stattools.acovf
        Estimate the autocovariances.
    statsmodels.graphics.tsaplots.plot_acf
        Plot autocorrelations and confidence intervals.
    """
    adjusted = bool_like(adjusted, "adjusted")
    nlags = int_like(nlags, "nlags", optional=True, bool_deprecated="numpy")
    qstat = bool_like(qstat, "qstat")
    fft = bool_like(fft, "fft", optional=False)
    alpha = _float_not_bool(alpha, "alpha", optional=True)
    result_object = bool_like(result_object, "result_object", optional=True)
    missing = string_like(
        missing, "missing", options=("none", "raise", "conservative", "drop")
    )
    x = array_like(x, "x")
    nobs = x.shape[0]
    if missing in ("drop", "conservative"):
        # "drop" removes the NaNs and "conservative" zeroes them out, and
        # acovf uses the non-missing count as the divisor in both cases
        # (see the missing docstring), so nobs must match.
        nobs = int(np.sum(~np.isnan(x)))
        if nobs == 0:
            raise ValueError("All observations are missing after dropping.")
    if nlags is None:
        nlags = min(int(10 * np.log10(nobs)), nobs - 1)
    if nlags < 0:
        raise ValueError(f"nlags must be non-negative, got {nlags}")
    if nlags >= nobs:
        # the slice of avf below keeps the lags that exist
        warnings.warn(
            "nlags must be smaller than the number of observations "
            f"({nobs}), got {nlags}. Only the lags that can be computed are "
            "returned for now. This will raise a ValueError in statsmodels "
            "0.18, use for example nlags=min(nlags, len(x) - 1).",
            FutureWarning,
            stacklevel=_stacklevel_outside_statsmodels(),
        )

    x = _rescale_for_correlation(x)
    avf = acovf(x, adjusted=adjusted, demean=True, fft=fft, missing=missing)
    with np.errstate(invalid="ignore", divide="ignore"):
        acf = avf[: nlags + 1] / avf[0]
    if avf[0] == 0:
        acf[0] = 1.0

    confint = None
    if alpha == 1:
        warnings.warn(
            "alpha=1 is deprecated and will raise a ValueError in statsmodels "
            "0.18. The confidence intervals have zero width for now. Pass "
            "alpha in (0, 1).",
            FutureWarning,
            stacklevel=_stacklevel_outside_statsmodels(),
        )
    elif alpha is not None and not 0 < alpha < 1:
        raise ValueError(f"alpha must be in the range (0, 1), got {alpha}")

    if alpha is not None:
        if bartlett_confint:
            varacf = np.ones_like(acf) / nobs
            varacf[0] = 0
            varacf[1] = 1.0 / nobs
            varacf[2:] *= 1 + 2 * np.cumsum(acf[1:-1] ** 2)
        else:
            varacf = 1.0 / nobs
        interval = stats.norm.isf(alpha / 2.0) * np.sqrt(varacf)
        confint = np.array(lzip(acf - interval, acf + interval))

    qstat_vals = pvalue = None
    if qstat:
        qstat_vals, pvalue = q_stat(acf[1:], nobs=nobs)  # drop lag 0

    # AcfResult always carries all four fields, matching the legacy tuple's
    # contents only when both qstat and alpha were requested; in that case
    # it is adopted silently.  Requesting just one of the two still returns
    # the shorter legacy tuple and warns.  Only the qstat/alpha paths return
    # more than one value today, so the single-output path stays quiet --
    # warning there would fire for every internal use of acf.
    same_arity_as_legacy = qstat and alpha is not None
    if (
        result_object is None
        and (qstat or alpha is not None)
        and not same_arity_as_legacy
    ):
        warnings.warn(
            "acf currently returns a plain tuple whose length depends on "
            "the qstat and alpha arguments. In release 0.17 or after "
            "July 2027, whichever is later, the default behavior will "
            "switch to always returning an AcfResult. Set "
            "result_object=True to switch now, or result_object=False "
            "to keep the current behavior and silence this warning.",
            FutureWarning,
            stacklevel=_stacklevel_outside_statsmodels(),
        )
    if result_object or same_arity_as_legacy:
        return AcfResult(acf, confint, qstat_vals, pvalue)

    if not (qstat or alpha):
        return acf
    elif not qstat:
        return acf, confint
    return acf, qstat_vals, pvalue


def _pacf_yw_levinson(x, nlags, adjusted):
    """
    Partial autocorrelations of the Yule-Walker estimator by Levinson-Durbin

    Parameters
    ----------
    x : ndarray
        The data series, 1d.
    nlags : int
        The largest lag, smaller than the number of observations.
    adjusted : bool
        Use the denominator nobs - k for the autocovariance at lag k if
        True, nobs if False.

    Returns
    -------
    ndarray
        The partial autocorrelations for lags 0, 1, ..., m with m <= nlags.
        m < nlags if the Toeplitz matrix of the autocovariances at lags
        0, ..., m is not positive definite or the autocovariances are not
        finite. Lags above m are left to ``yule_walker``.

    Notes
    -----
    The autocovariances are computed exactly as ``yule_walker`` computes
    them. The PACF at lag k is the last coefficient of the AR(k) Yule-Walker
    solution, which is the k-th reflection coefficient of the Levinson-Durbin
    recursion, so all lags are found in O(nlags ** 2) operations from a
    single autocovariance sequence. The recursion stops at the first leading
    Toeplitz matrix that is not positive definite, where it is no longer
    known to be stable.
    """
    nobs = x.shape[0]
    pacf = np.empty(nlags + 1)
    pacf[0] = 1.0
    # Invalid values produce non-finite autocovariances, and yule_walker
    # then repeats the calculation and its warnings
    with np.errstate(all="ignore"):
        x = x - x.mean()
        acov = np.empty(nlags + 1)
        acov[0] = (x**2).sum() / nobs
        for k in range(1, nlags + 1):
            acov[k] = (x[:-k] * x[k:]).sum() / (nobs - k * adjusted)
    if not np.all(np.isfinite(acov)):
        return pacf[:1]
    # phi[:k - 1] holds the coefficients of the AR(k - 1) model, and sigma
    # its innovation variance
    phi = np.empty(nlags)
    sigma = acov[0]
    for k in range(1, nlags + 1):
        if not sigma > 0:
            return pacf[:k]
        refl = (acov[k] - phi[: k - 1] @ acov[k - 1 : 0 : -1]) / sigma
        phi[: k - 1] -= refl * phi[: k - 1][::-1]
        phi[k - 1] = refl
        sigma *= 1.0 - refl * refl
        pacf[k] = refl
    return pacf


def pacf_yw(
    x: ArrayLike1D,
    nlags: int | None = None,
    method: Literal["adjusted", "mle"] = "adjusted",
) -> np.ndarray:
    """
    Partial autocorrelation estimated with Yule-Walker

    Parameters
    ----------
    x : array_like
        The observations of time series for which pacf is calculated.
    nlags : int, optional
        Number of lags to return autocorrelation for. If not provided,
        uses min(10 * np.log10(nobs), nobs - 1).
    method : {"adjusted", "mle"}, optional
        The method for the autocovariance calculations in yule walker.

    Returns
    -------
    ndarray
        The partial autocorrelations for lags 0, 1, ..., nlags, an array
        with shape (nlags + 1,).

    See Also
    --------
    statsmodels.tsa.stattools.pacf
        Partial autocorrelation estimation.
    statsmodels.tsa.stattools.pacf_ols
        Partial autocorrelation estimation using OLS.
    statsmodels.tsa.stattools.pacf_burg
        Partial autocorrelation estimation using Burg's method.

    Notes
    -----
    The value at lag k is the last coefficient of the AR(k) model estimated
    by ``yule_walker``. All lags are computed from one autocovariance
    sequence using the Levinson-Durbin recursion. ``yule_walker`` is used
    for the lags where the recursion is not known to be stable, which are
    those where the Toeplitz matrix of the autocovariances is not positive
    definite.
    """
    x = array_like(x, "x")
    nlags = int_like(nlags, "nlags", optional=True, bool_deprecated="numpy")
    nobs = x.shape[0]
    if nlags is None:
        nlags = max(min(int(10 * np.log10(nobs)), nobs - 1), 1)
    method = string_like(method, "method", options=("adjusted", "mle"))
    if (x.ndim == 1 or x.shape[1:] == (1,)) and 0 < nlags < nobs:
        pacf = _pacf_yw_levinson(x.reshape(-1), nlags, method == "adjusted")
    else:
        pacf = np.ones(1)
    if pacf.shape[0] > nlags:
        return pacf
    with warnings.catch_warnings():
        warnings.simplefilter("once", ValueWarning)
        rest = [
            yule_walker(x, k, method=method, result_object=False)[0][-1]
            for k in range(pacf.shape[0], nlags + 1)
        ]
    return np.concatenate([pacf, rest])


class PacfBurgResult(NamedTuple):
    """
    Result of :func:`pacf_burg`.

    Parameters
    ----------
    pacf : ndarray
        Partial autocorrelations for lags 0, 1, ..., nlag.
    sigma2 : ndarray
        Residual variance estimates where the value in position m is the
        residual variance in an AR model that includes m lags.
    """

    pacf: np.ndarray
    sigma2: np.ndarray


def pacf_burg(
    x: ArrayLike1D, nlags: int | None = None, demean: bool = True
) -> PacfBurgResult:
    """
    Calculate Burg's partial autocorrelation estimator

    Parameters
    ----------
    x : array_like
        Observations of time series for which pacf is calculated. The
        series is 1-D; a column with shape (nobs, 1) is also accepted.

        .. versionchanged:: 0.16.0

           A column with shape (nobs, 1) now gives the same result as the
           1-D series, and input with more than one column raises
           ValueError.
    nlags : int, optional
        Number of lags to return autocorrelation for. If not provided,
        uses min(10 * np.log10(nobs), nobs - 1).
    demean : bool, optional
        Flag indicating to demean that data. Set to False if x has been
        previously demeaned.

    Returns
    -------
    PacfBurgResult
        A result object with fields:

        pacf : ndarray
            Partial autocorrelations for lags 0, 1, ..., nlag.
        sigma2 : ndarray
            Residual variance estimates where the value in position m is
            the residual variance in an AR model that includes m lags.

    See Also
    --------
    statsmodels.tsa.stattools.pacf
        Partial autocorrelation estimation.
    statsmodels.tsa.stattools.pacf_yw
         Partial autocorrelation estimation using Yule-Walker.
    statsmodels.tsa.stattools.pacf_ols
        Partial autocorrelation estimation using OLS.

    References
    ----------
    .. [1] Brockwell, P.J. and Davis, R.A., 2016. Introduction to time series
        and forecasting. Springer.
    """
    x = array_like(x, "x", ndim=1)
    if demean:
        x = x - x.mean()
    nobs = x.shape[0]
    p = nlags if nlags is not None else min(int(10 * np.log10(nobs)), nobs - 1)
    p = max(p, 1)
    if p > nobs - 1:
        raise ValueError("nlags must be smaller than nobs - 1")
    d = np.zeros(p + 1)
    d[0] = 2 * x.dot(x)
    pacf = np.zeros(p + 1)
    u = x[::-1].copy()
    v = x[::-1].copy()
    d[1] = u[:-1].dot(u[:-1]) + v[1:].dot(v[1:])
    with np.errstate(invalid="ignore", divide="ignore"):
        pacf[1] = 2 / d[1] * v[1:].dot(u[:-1])
        last_u = np.empty_like(u)
        last_v = np.empty_like(v)
        for i in range(1, p):
            last_u[:] = u
            last_v[:] = v
            u[1:] = last_u[:-1] - pacf[i] * last_v[1:]
            v[1:] = last_v[1:] - pacf[i] * last_u[:-1]
            d[i + 1] = (1 - pacf[i] ** 2) * d[i] - v[i] ** 2 - u[-1] ** 2
            pacf[i + 1] = 2 / d[i + 1] * v[i + 1 :].dot(u[i:-1])
        sigma2 = (1 - pacf**2) * d / (2.0 * (nobs - np.arange(0, p + 1)))
    pacf[0] = 1  # Insert the 0 lag partial autocorrel

    return PacfBurgResult(pacf, sigma2)


def _pacf_ols_qr(x, nlags, efficient):
    """
    Partial autocorrelations of the OLS estimator from a single QR

    Parameters
    ----------
    x : ndarray
        The data series, 1d, demeaned by the caller. When efficient is
        True, the regressions include a constant, so demeaning does not
        change them but improves their conditioning.
    nlags : int
        The largest lag, at most nobs // 2.
    efficient : bool
        If True, the k-lag regression includes a constant and uses the
        observations k, ..., nobs - 1. If False, it has no constant and
        uses the observations nlags, ..., nobs - 1.

    Returns
    -------
    ndarray or None
        The partial autocorrelations for lags 0, 1, ..., nlags. None if a
        regression is close to singular or the data are not finite, where
        ``pacf_ols`` solves the regressions one by one.

    Notes
    -----
    Gives the same result as the least squares fit of each regression in
    ``pacf_ols``. The k-lag regression uses the first k columns of
    ``[lag 1, ..., lag nlags]``, and a constant if efficient is True, so
    ``nested_lag_ols`` gives the last coefficient of every regression. When
    efficient is True the samples differ, and the regressions use the
    observations k, ..., nobs - 1 through its ``start`` argument. The lags
    before the start of the sample are set to zero, as in lagmat, and do
    not affect the results.
    """
    nobs = x.shape[0]
    # lstsq treats singular values below max(nrows, ncols) * eps times the
    # largest one as zero, and max(nrows, ncols) <= nobs
    rcond = nobs * np.finfo(float).eps
    if efficient:
        # Row t of windows is x[t], x[t - 1], ..., x[t - nlags], with zeros
        # before the start of the sample
        padded = np.concatenate([np.zeros(nlags), x])
        windows = np.lib.stride_tricks.sliding_window_view(padded, nlags + 1)
        windows = windows[:, ::-1]
        res = nested_lag_ols(
            windows[:, 0],
            windows[:, 1:],
            np.ones((nobs, 1)),
            rcond=rcond,
            start=np.arange(nlags + 1),
            check_fit=False,
        )
    else:
        # Row t of windows is x[t + nlags], x[t + nlags - 1], ..., x[t]
        windows = np.lib.stride_tricks.sliding_window_view(x, nlags + 1)[:, ::-1]
        res = nested_lag_ols(
            windows[:, 0], windows[:, 1:], rcond=rcond, check_fit=False
        )
    if res is None:
        return None
    pacf = res.params_last
    pacf[0] = 1.0
    return pacf


def pacf_ols(
    x: ArrayLike1D,
    nlags: int | None = None,
    efficient: bool = True,
    adjusted: bool = False,
) -> np.ndarray:
    """
    Calculate partial autocorrelations via OLS

    Parameters
    ----------
    x : array_like
        Observations of time series for which pacf is calculated.
    nlags : int, optional
        Number of lags to return autocorrelation for. If not provided,
        uses min(10 * np.log10(nobs), nobs // 2). At most nobs // 2.
    efficient : bool, optional
        If true, uses the maximum number of available observations to compute
        each partial autocorrelation. If not, uses the same number of
        observations to compute all pacf values.
    adjusted : bool, optional
        Adjust each partial autocorrelation by n / (n - lag).

    Returns
    -------
    ndarray
        The partial autocorrelations, an array with shape (nlags + 1,)
        corresponding to lags 0, 1, ..., nlags.

    See Also
    --------
    statsmodels.tsa.stattools.pacf
        Partial autocorrelation estimation.
    statsmodels.tsa.stattools.pacf_yw
         Partial autocorrelation estimation using Yule-Walker.
    statsmodels.tsa.stattools.pacf_burg
        Partial autocorrelation estimation using Burg's method.

    Notes
    -----
    This estimates a separate OLS regression for each desired lag using
    method in [1]_. The regressions share their regressors, so all of them
    are computed from a single QR decomposition. Setting efficient to True
    has two effects. First, it uses
    `nobs - lag` observations of estimate each pacf.  Second, it re-estimates
    the mean in each regression. If efficient is False, then the data are first
    demeaned, and then `nobs - maxlag` observations are used to estimate each
    partial autocorrelation.

    The inefficient estimator appears to have better finite sample properties.
    This option should only be used in time series that are covariance
    stationary.

    OLS estimation of the pacf does not guarantee that all pacf values are
    between -1 and 1.

    References
    ----------
    .. [1] Box, G. E., Jenkins, G. M., Reinsel, G. C., & Ljung, G. M. (2015).
       Time series analysis: forecasting and control. John Wiley & Sons, p. 66
    """
    x = array_like(x, "x")
    nlags = int_like(nlags, "nlags", optional=True, bool_deprecated="numpy")
    efficient = bool_like(efficient, "efficient")
    adjusted = bool_like(adjusted, "adjusted")
    nobs = x.shape[0]
    if nlags is None:
        nlags = max(min(int(10 * np.log10(nobs)), nobs // 2), 1)
    if nlags > nobs // 2:
        raise ValueError(f"nlags must be smaller than nobs // 2 ({nobs // 2})")
    if not efficient:
        x = x - np.mean(x)
    pacf = None
    if (x.ndim == 1 or x.shape[1:] == (1,)) and 0 < nlags:
        xd = x.reshape(-1)
        if efficient:
            xd = xd - xd.mean()
        pacf = _pacf_ols_qr(xd, nlags, efficient)
    if pacf is not None:
        if adjusted:
            pacf *= nobs / (nobs - np.arange(nlags + 1))
        return pacf
    pacf = np.empty(nlags + 1)
    pacf[0] = 1.0
    if efficient:
        _lagmat_result = lagmat(x, nlags, original="sep")
        xlags, x0 = _lagmat_result.lags, _lagmat_result.leads
        xlags = add_constant(xlags)
        for k in range(1, nlags + 1):
            params = np.linalg.lstsq(xlags[k:, : k + 1], x0[k:], rcond=None)[0]
            pacf[k] = np.squeeze(params[-1])
    else:
        # Create a single set of lags for multivariate OLS
        _lagmat_result = lagmat(x, nlags, original="sep", trim="both")
        xlags, x0 = _lagmat_result.lags, _lagmat_result.leads
        for k in range(1, nlags + 1):
            params = np.linalg.lstsq(xlags[:, :k], x0, rcond=None)[0]
            # Last coefficient corresponds to PACF value (see [1])
            pacf[k] = np.squeeze(params[-1])
    if adjusted:
        pacf *= nobs / (nobs - np.arange(nlags + 1))
    return pacf


class PacfResult(NamedTuple):
    """
    Result of :func:`pacf`.

    Parameters
    ----------
    pacf : ndarray
        Partial autocorrelations for lags 0, 1, ..., nlags.
    confint : ndarray or None
        Confidence intervals for the PACF at lags 0, 1, ..., nlags. Shape
        (nlags + 1, 2). ``None`` when ``alpha`` is None.
    """

    pacf: np.ndarray
    confint: np.ndarray | None


def pacf(
    x: ArrayLike1D,
    nlags: int | None = None,
    method: Literal[
        "yw",
        "ywa",
        "ywadjusted",
        "yw_adjusted",
        "ywm",
        "ywmle",
        "yw_mle",
        "ols",
        "ols-inefficient",
        "ols-adjusted",
        "ld",
        "lda",
        "ldadjusted",
        "ld_adjusted",
        "ldb",
        "ldbiased",
        "ld_biased",
        "burg",
    ] = "ywadjusted",
    alpha: float | None = None,
    *,
    result_object: bool | None = None,
) -> np.ndarray | PacfResult:
    """
    Partial autocorrelation estimate

    Parameters
    ----------
    x : array_like
        Observations of time series for which pacf is calculated.

        .. versionchanged:: 0.16.0

           With method="burg", a column with shape (nobs, 1) now gives the
           same result as the 1-D series, as with the other methods.
    nlags : int, optional
        Number of lags to return autocorrelation for. If not provided,
        uses min(10 * np.log10(nobs), nobs // 2 - 1). The returned value
        includes lag 0 (ie., 1) so size of the pacf vector is (nlags + 1,).
    method : str, optional
        Specifies which method for the calculations to use.

        - "yw", "ywa", "ywadjusted" or "yw_adjusted" : Yule-Walker with
          sample-size adjustment in denominator for acovf. Default.
        - "ywm", "ywmle" or "yw_mle" : Yule-Walker without adjustment.
        - "ols" : regression of time series on lags of it and on constant.
        - "ols-inefficient" : regression of time series on lags using a single
          common sample to estimate all pacf coefficients.
        - "ols-adjusted" : regression of time series on lags with a bias
          adjustment.
        - "ld", "lda", "ldadjusted" or "ld_adjusted" : Levinson-Durbin
          recursion with bias correction.
        - "ldb", "ldbiased" or "ld_biased" : Levinson-Durbin recursion
          without bias correction.
        - "burg" :  Burg's partial autocorrelation estimator.

    alpha : float, optional
        If a number is given, the confidence intervals for the given level are
        returned. For instance if alpha=.05, 95 % confidence intervals are
        returned where the standard deviation is computed according to
        1/sqrt(len(x)).

        .. versionchanged:: 0.16.0

           The intervals are finite for ``alpha`` below about 1e-16. Their
           width was infinite.
    result_object : bool, optional
        Flag controlling whether a :class:`PacfResult` is returned. When
        ``alpha`` is not None a :class:`PacfResult` is always returned; it
        holds the same two values as the legacy tuple it replaces. When
        ``alpha`` is None a bare array is returned unless
        ``result_object=True``, which additionally yields a
        :class:`PacfResult` with ``confint`` set to ``None``.

    Returns
    -------
    PacfResult or ndarray
        When ``alpha`` is not None (or ``result_object=True``), a
        result object with fields:

        pacf : ndarray
            The partial autocorrelations for lags 0, 1, ..., nlags. Shape
            (nlags+1,).
        confint : ndarray or None
            Confidence intervals for the PACF at lags 0, 1, ..., nlags.
            Shape (nlags + 1, 2). ``None`` when ``alpha`` is None.

        See :class:`~statsmodels.tsa.stattools.PacfResult`.

        When ``alpha`` is None a bare ndarray of partial autocorrelations
        is returned instead.

    See Also
    --------
    statsmodels.tsa.stattools.acf
        Estimate the autocorrelation function.
    statsmodels.tsa.stattools.pacf_yw
         Partial autocorrelation estimation using Yule-Walker.
    statsmodels.tsa.stattools.pacf_ols
        Partial autocorrelation estimation using OLS.
    statsmodels.tsa.stattools.pacf_burg
        Partial autocorrelation estimation using Burg's method.
    statsmodels.graphics.tsaplots.plot_pacf
        Plot partial autocorrelations and confidence intervals.

    Notes
    -----
    Based on simulation evidence across a range of low-order ARMA models,
    the best methods based on root MSE are Yule-Walker (MLW), Levinson-Durbin
    (MLE) and Burg, respectively. The estimators with the lowest bias included
    included these three in addition to OLS and OLS-adjusted.

    Yule-Walker (adjusted) and Levinson-Durbin (adjusted) performed
    consistently worse than the other options.

    .. versionchanged:: 0.16.0

       Returns 1.0 for lag 0 and NaN for lags 1 and higher when `x` is
       constant.
    """
    result_object = bool_like(result_object, "result_object", optional=True)
    nlags = int_like(nlags, "nlags", optional=True, bool_deprecated="numpy")
    methods = (
        "ols",
        "ols-inefficient",
        "ols-adjusted",
        "yw",
        "ywa",
        "ld",
        "ywadjusted",
        "yw_adjusted",
        "ywm",
        "ywmle",
        "yw_mle",
        "lda",
        "ldadjusted",
        "ld_adjusted",
        "ldb",
        "ldbiased",
        "ld_biased",
        "burg",
    )
    x = array_like(x, "x", maxdim=2)
    method = string_like(method, "method", options=methods)
    alpha = _float_not_bool(alpha, "alpha", optional=True)

    nobs = x.shape[0]
    if nlags is None:
        nlags = min(int(10 * np.log10(nobs)), nobs // 2 - 1)
    if nlags < 0:
        raise ValueError(f"nlags must be non-negative, got {nlags}")
    nlags = max(nlags, 1)
    if nlags > x.shape[0] // 2:
        raise ValueError(
            "Can only compute partial correlations for lags up to 50% of the "
            f"sample size. The requested nlags {nlags} must be < "
            f"{x.shape[0] // 2}."
        )
    # x.size == nobs: a vector or one column; other shapes raise below
    if x.size > 0 and x.size == nobs and np.ptp(x) == 0:
        ret = np.full(nlags + 1, np.nan)
        ret[0] = 1.0
    elif method in ("ols", "ols-inefficient", "ols-adjusted"):
        efficient = "inefficient" not in method
        adjusted = "adjusted" in method
        ret = pacf_ols(x, nlags=nlags, efficient=efficient, adjusted=adjusted)
    elif method in ("yw", "ywa", "ywadjusted", "yw_adjusted"):
        ret = pacf_yw(x, nlags=nlags, method="adjusted")
    elif method in ("ywm", "ywmle", "yw_mle"):
        ret = pacf_yw(x, nlags=nlags, method="mle")
    elif method in ("ld", "lda", "ldadjusted", "ld_adjusted"):
        acv = acovf(x, adjusted=True, fft=False)
        ret = levinson_durbin(acv, nlags=nlags, isacov=True).pacf
    elif method == "burg":
        ret = pacf_burg(x, nlags=nlags, demean=True).pacf
    # inconsistent naming with ywmle
    else:  # method in ("ldb", "ldbiased", "ld_biased")
        acv = acovf(x, adjusted=False, fft=False)
        ret = levinson_durbin(acv, nlags=nlags, isacov=True).pacf
    confint = None
    if alpha is not None and not 0 < alpha < 1:
        raise ValueError(f"alpha must be in the range (0, 1), got {alpha}")

    if alpha is not None:
        varacf = 1.0 / len(x)  # for all lags >=1
        interval = stats.norm.isf(alpha / 2.0) * np.sqrt(varacf)
        confint = np.array(lzip(ret - interval, ret + interval))
        confint[0] = ret[0]  # fix confidence interval for lag 0 to varpacf=0

    # PacfResult is always used when alpha is not None.  When alpha is
    # None a bare array is returned, as before; pass result_object=True
    # to always get a PacfResult.
    if result_object or alpha is not None:
        return PacfResult(ret, confint)
    return ret


def ccovf(x, y, adjusted=True, demean=True, fft=True):
    """
    Calculate the cross-covariance between two series

    Parameters
    ----------
    x, y : array_like
        The time series data to use in the calculation. Each series is 1-D;
        a column with shape (nobs, 1) is also accepted.

        .. versionchanged:: 0.16.0

           A column with shape (nobs, 1) now gives the same result as the
           1-D series, and input with more than one column raises
           ValueError.
    adjusted : bool, optional
       If True, then denominators for cross-covariance are the number of
       overlapping observations at each lag k, min(m, n-k), otherwise n.
    demean : bool, optional
        Flag indicating whether to demean x and y.
    fft : bool, optional
        If True, use FFT convolution.  This method should be preferred
        for long time series.

    Returns
    -------
    ndarray
        The estimated cross-covariance function: the element at index k
        is the covariance between {x[k], x[k+1], ..., x[n]} and
        {y[0], y[1], ..., y[m-k]}, where n and m are the lengths of x and y,
        respectively.

    Notes
    -----
    .. deprecated:: 0.16.0

       Series `x` and `y` are paired by position, with a
       ``LabelMatchingWarning`` where matching them by label would change
       the result. After statsmodels 0.18 is released, the index of `y` is
       matched to the index of `x`, as it is now with the option
       ``future.match_labels`` (see :ref:`labelled_inputs`).
    """
    (y,) = _match_to_first(x, y, names=["x", "y"], func="ccovf").arrays
    x = array_like(x, "x", ndim=1)
    y = array_like(y, "y", ndim=1)
    adjusted = bool_like(adjusted, "adjusted")
    demean = bool_like(demean, "demean")
    fft = bool_like(fft, "fft", optional=False)

    n = len(x)
    m = len(y)
    if demean:
        xo = x - x.mean()
        yo = y - y.mean()
    else:
        xo = x
        yo = y
    if adjusted:
        d = np.minimum(np.arange(n, 0, -1), m)
    else:
        d = n

    method = "fft" if fft else "direct"
    # When y is shorter than x, the denominator counts must follow len(y)
    # to match the actual number of overlapping observations at each lag.
    return correlate(xo, yo, "full", method=method)[m - 1 :] / d


class CcfResult(NamedTuple):
    """
    Result of :func:`ccf`.

    Parameters
    ----------
    ccf : ndarray
        The cross-correlation function of x and y: the element at index k
        is the correlation between {x[k], x[k+1], ..., x[n]} and
        {y[0], y[1], ..., y[m-k]}, where n and m are the lengths of x and
        y, respectively.
    confint : ndarray or None
        Confidence intervals for the CCF at lags 0, 1, ..., nlags-1. Shape
        (nlags, 2). ``None`` when ``alpha`` is None.
    """

    ccf: np.ndarray
    confint: np.ndarray | None


def ccf(
    x,
    y,
    adjusted=True,
    fft=True,
    *,
    nlags=None,
    alpha=None,
    result_object: bool | None = None,
):
    """
    The cross-correlation function

    Parameters
    ----------
    x, y : array_like
        The time series data to use in the calculation. Each series is 1-D;
        a column with shape (nobs, 1) is also accepted.

        .. versionchanged:: 0.16.0

           A column with shape (nobs, 1) now gives the same result as the
           1-D series, and input with more than one column raises
           ValueError.
    adjusted : bool, optional
        If True, then denominators for cross-covariance are the number of
        overlapping observations at each lag k, min(m, n-k), otherwise n.
    fft : bool, optional
        If True, use FFT convolution.  This method should be preferred
        for long time series.
    nlags : int, optional
        Number of lags to return cross-correlations for. If not provided,
        the number of lags equals len(x).

        .. deprecated:: 0.16.0

           nlags larger than len(x) emits a ``FutureWarning``, and only the
           len(x) lags that exist are returned, as before. It will raise a
           ``ValueError`` in statsmodels 0.18.
    alpha : float, optional
        If a number is given, the confidence intervals for the given level are
        returned. For instance if alpha=.05, 95 % confidence intervals are
        returned where the standard deviation is computed according to
        1/sqrt(len(x)).

        .. versionchanged:: 0.16.0

           The intervals are finite for ``alpha`` below about 1e-16. Their
           width was infinite.
    result_object : bool, optional
        Flag controlling whether a :class:`CcfResult` is returned. When
        ``alpha`` is not None a :class:`CcfResult` is always returned; it
        holds the same two values as the legacy tuple it replaces. When
        ``alpha`` is None a bare array is returned unless
        ``result_object=True``, which additionally yields a
        :class:`CcfResult` with ``confint`` set to ``None``.

    Returns
    -------
    CcfResult or ndarray
        When ``alpha`` is not None (or ``result_object=True``), a
        result object with fields:

        ccf : ndarray
            The cross-correlation function of x and y: the element at
            index k is the correlation between {x[k], x[k+1], ..., x[n]}
            and {y[0], y[1], ..., y[m-k]}, where n and m are the lengths
            of x and y, respectively.
        confint : ndarray or None
            Confidence intervals for the CCF at lags 0, 1, ..., nlags-1
            using the level given by alpha and the standard deviation
            calculated as 1/sqrt(len(x)) [1]_. Shape (nlags, 2). ``None``
            when ``alpha`` is None.

        See :class:`~statsmodels.tsa.stattools.CcfResult`.

        When ``alpha`` is None a bare ndarray of cross-correlations is
        returned instead.

    See Also
    --------
    statsmodels.tsa.stattools.pccf
        Partial cross-correlation function.
    statsmodels.tsa.stattools.acf
        Autocorrelation function.
    statsmodels.tsa.stattools.pacf
        Partial autocorrelation function.
    statsmodels.graphics.tsaplots.plot_ccf
        Plot cross-correlations and confidence intervals.

    Notes
    -----
    If adjusted is True, the denominator for the cross-correlation is adjusted.

    .. versionchanged:: 0.16.0

       Returns NaN when either series is constant.
       Large finite values in either series are rescaled before computing
       cross-correlations to avoid overflow.

    .. deprecated:: 0.16.0

       Series `x` and `y` are paired by position, with a
       ``LabelMatchingWarning`` where matching them by label would change
       the result. After statsmodels 0.18 is released, the index of `y` is
       matched to the index of `x`, as it is now with the option
       ``future.match_labels`` (see :ref:`labelled_inputs`).

    References
    ----------
    .. [1] Brockwell and Davis, 2016. Introduction to Time Series and
       Forecasting, 3rd edition, p. 242.
    """
    (y,) = _match_to_first(x, y, names=["x", "y"], func="ccf").arrays
    x = array_like(x, "x", ndim=1)
    y = array_like(y, "y", ndim=1)
    adjusted = bool_like(adjusted, "adjusted")
    fft = bool_like(fft, "fft", optional=False)
    result_object = bool_like(result_object, "result_object", optional=True)
    nlags = int_like(nlags, "nlags", optional=True)
    if nlags is not None:
        if nlags < 0:
            raise ValueError(f"nlags must be non-negative, got {nlags}")
        if nlags > len(x):
            warnings.warn(
                "nlags must be smaller than the number of observations in x "
                f"({len(x)}), got {nlags}. Only the lags that can be computed "
                "are returned for now. This will raise a ValueError in "
                "statsmodels 0.18, use for example nlags=min(nlags, len(x)).",
                FutureWarning,
                stacklevel=_stacklevel_outside_statsmodels(),
            )
            nlags = len(x)

    confint = None
    if alpha is not None and not 0 < alpha < 1:
        raise ValueError(f"alpha must be in the range (0, 1), got {alpha}")

    x = _rescale_for_correlation(x)
    y = _rescale_for_correlation(y)
    x_valid = x[~np.isnan(x)]
    y_valid = y[~np.isnan(y)]
    is_constant = (x_valid.size > 0 and np.ptp(x_valid) == 0) or (
        y_valid.size > 0 and np.ptp(y_valid) == 0
    )
    denom = np.std(x) * np.std(y)
    if is_constant or denom == 0:
        n_ret = nlags if nlags is not None else len(x)
        ret = np.full(n_ret, np.nan)
        if alpha is not None:
            confint = np.full((n_ret, 2), np.nan)
        if result_object or alpha is not None:
            return CcfResult(ret, confint)
        return ret

    cvf = ccovf(x, y, adjusted=adjusted, demean=True, fft=fft)
    ret = cvf / denom
    ret = ret[:nlags]

    if alpha is not None:
        interval = stats.norm.isf(alpha / 2.0) / np.sqrt(len(x))
        confint = ret.reshape(-1, 1) + interval * np.array([-1, 1])

    # CcfResult is always used when alpha is not None.  When alpha is
    # None a bare array is returned, as before; pass result_object=True
    # to always get a CcfResult.
    if result_object or alpha is not None:
        return CcfResult(ret, confint)
    return ret


def _pccf_yw(x, y, nlags, adjusted=False):
    """PCCF via multivariate Levinson-Durbin recursion."""
    nobs = len(x)
    if np.ptp(x) == 0 or np.ptp(y) == 0:
        return np.full(nlags, np.nan)
    xo = x - x.mean()
    yo = y - y.mean()
    # Standardizing does not change the PCCF, and it makes the checks below
    # relative to the variances of x and y. Dividing by the largest absolute
    # value first avoids overflow and underflow.
    for z in (xo, yo):
        z /= np.max(np.abs(z))
        z /= np.sqrt(z.dot(z) / nobs)

    gamma = np.empty((nlags + 1, 2, 2))
    for h in range(nlags + 1):
        if h == 0:
            gamma[h] = [[xo.dot(xo), yo.dot(xo)], [xo.dot(yo), yo.dot(yo)]]
        else:
            gamma[h] = [
                [xo[h:].dot(xo[:-h]), yo[h:].dot(xo[:-h])],
                [xo[h:].dot(yo[:-h]), yo[h:].dot(yo[:-h])],
            ]
        gamma[h] /= nobs - h if adjusted else nobs

    # Rounding leaves the smallest singular value of a singular matrix at up
    # to about nobs * eps times the largest; the factor 100 is a margin.
    tol = 100 * nobs * np.finfo(np.float64).eps

    def singular(cov):
        sv = np.linalg.svd(cov, compute_uv=False)
        return sv[-1] <= tol * sv[0]

    if singular(gamma[0]):
        return np.full(nlags, np.nan)

    sig_f = gamma[0].copy()
    sig_b = gamma[0].copy()

    phi_prev = [None] * (nlags + 1)
    psi_prev = [None] * (nlags + 1)

    pccf_vals = np.empty(nlags)

    for s in range(1, nlags + 1):
        delta_f = gamma[s].copy()
        delta_b = gamma[s].T.copy()
        for j in range(1, s):
            delta_f -= phi_prev[j] @ gamma[s - j]
            delta_b -= psi_prev[j] @ gamma[s - j].T

        v_f = sig_f[0, 0]
        v_b = sig_b[1, 1]
        if v_f <= tol or v_b <= tol:
            pccf_vals[s - 1 :] = np.nan
            break

        d_f = np.sqrt(v_f)
        d_b = np.sqrt(v_b)

        pccf_vals[s - 1] = delta_f[0, 1] / (d_f * d_b)

        # Lag s only uses the diagonals of sig_f and sig_b; the later lags
        # need their inverses
        if singular(sig_f) or singular(sig_b):
            pccf_vals[s:] = np.nan
            break

        phi_ss = np.linalg.solve(sig_b.T, delta_f.T).T
        psi_ss = np.linalg.solve(sig_f.T, delta_b.T).T

        phi_new = [None] * (nlags + 1)
        psi_new = [None] * (nlags + 1)
        phi_new[s] = phi_ss
        psi_new[s] = psi_ss
        for j in range(1, s):
            phi_new[j] = phi_prev[j] - phi_ss @ psi_prev[s - j]
            psi_new[j] = psi_prev[j] - psi_ss @ phi_prev[s - j]

        sig_f = sig_f - phi_ss @ delta_b
        sig_b = sig_b - psi_ss @ delta_f
        phi_prev = phi_new
        psi_prev = psi_new

    return pccf_vals


def _pccf_ols(x, y, nlags):
    """PCCF via OLS regression on intervening observations."""
    nobs = len(x)
    pccf_vals = []

    for h in range(1, nlags + 1):
        if h == 1:
            resid_x = x[: nobs - 1]
            resid_y = y[1:nobs]
        else:
            indices = np.arange(0, nobs - h)
            n_carriers = 2 * (h - 1) + 1
            if len(indices) <= n_carriers:
                pccf_vals.append(np.nan)
                continue

            carriers = add_constant(
                np.column_stack(
                    [x[indices + j] for j in range(1, h)]
                    + [y[indices + j] for j in range(1, h)]
                )
            )
            targets = np.column_stack([x[indices], y[indices + h]])
            coeffs = np.linalg.lstsq(carriers, targets, rcond=None)[0]
            resids = targets - carriers.dot(coeffs)
            resid_x = resids[:, 0]
            resid_y = resids[:, 1]

        if resid_x.size < 2 or np.ptp(resid_x) == 0 or np.ptp(resid_y) == 0:
            pccf_vals.append(np.nan)
        else:
            pccf_vals.append(np.corrcoef(resid_x, resid_y)[0, 1])

    return np.array(pccf_vals)


class PccfResult(NamedTuple):
    """
    Result of :func:`pccf`.

    Parameters
    ----------
    pccf : ndarray
        The partial cross-correlation function for lags 1, 2, ..., nlags.
    confint : ndarray or None
        Confidence intervals for the PCCF at lags 1, 2, ..., nlags. Shape
        (nlags, 2). ``None`` when ``alpha`` is None.
    """

    pccf: np.ndarray
    confint: np.ndarray | None


def pccf(
    x: ArrayLike1D,
    y: ArrayLike1D,
    *,
    nlags: int | None = None,
    method: Literal[
        "yw",
        "ywa",
        "ywadjusted",
        "yw_adjusted",
        "ywm",
        "ywmle",
        "yw_mle",
        "ols",
    ] = "ywm",
    alpha: float | None = None,
    result_object: bool | None = None,
) -> np.ndarray | PccfResult:
    """
    Partial Cross-Correlation Function

    Computes the (1,2) element of the partial lag correlation
    matrix P(s) for the bivariate series (x, y) at lags
    1, 2, ..., nlags. At lag h, this is the correlation between
    x_t and y_{t+h} after removing the linear dependence on all
    intervening observations of both series.

    Parameters
    ----------
    x, y : array_like
        The time series data to use in the calculation. Each series is 1-D;
        a column with shape (nobs, 1) is also accepted.

        .. versionchanged:: 0.16.0

           A column with shape (nobs, 1) now gives the same result as the
           1-D series, and input with more than one column raises
           ValueError.
    nlags : int, optional
        Number of lags to return partial cross-correlations for.
        If not provided, uses
        min(10 * np.log10(nobs), nobs // 2 - 1).
    method : str, optional
        Specifies which method for the calculations to use.

        - "ywm", "ywmle" or "yw_mle" : Yule-Walker via the
          multivariate Levinson-Durbin recursion without sample-size
          adjustment in the autocovariance denominator. Default.
        - "yw", "ywa", "ywadjusted" or "yw_adjusted" : Yule-Walker
          via the multivariate Levinson-Durbin recursion with
          sample-size adjustment in the autocovariance denominator.
        - "ols" : OLS regression of x_t and y_{t+h} on all
          intervening observations.
    alpha : float, optional
        If a number is given, the confidence intervals for the
        given level are returned. For instance if alpha=.05,
        95 % confidence intervals are returned where the standard
        deviation is 1/sqrt(n).

        .. versionchanged:: 0.16.0

           The intervals are finite for ``alpha`` below about 1e-16. Their
           width was infinite.
    result_object : bool, optional
        Flag controlling whether a :class:`PccfResult` is returned. When
        ``alpha`` is not None a :class:`PccfResult` is always returned;
        it holds the same two values as the legacy tuple it replaces.
        When ``alpha`` is None a bare array is returned unless
        ``result_object=True``, which additionally yields a
        :class:`PccfResult` with ``confint`` set to ``None``.

    Returns
    -------
    PccfResult or ndarray
        When ``alpha`` is not None (or ``result_object=True``), a
        result object with fields:

        pccf : ndarray
            The partial cross-correlation function for lags
            1, 2, ..., nlags.
        confint : ndarray or None
            Confidence intervals for the PCCF at lags 1, 2, ..., nlags
            using the level given by alpha. Shape (nlags, 2). ``None``
            when ``alpha`` is None.

        See :class:`~statsmodels.tsa.stattools.PccfResult`.

        When ``alpha`` is None a bare ndarray of partial
        cross-correlations is returned instead.

    See Also
    --------
    statsmodels.tsa.stattools.ccf
        Cross-correlation function.
    statsmodels.tsa.stattools.acf
        Autocorrelation function.
    statsmodels.tsa.stattools.pacf
        Partial autocorrelation function.
    statsmodels.graphics.tsaplots.plot_pccf
        Plot partial cross-correlations and confidence intervals.

    Notes
    -----
    The PCCF at lag h is the (1,2) element of the partial lag
    correlation matrix P(h) defined by Heyse and Wei (1985) [2]_.

    pccf(x, y) is not symmetric: pccf(x, y) != pccf(y, x) in
    general. The (1,2) element measures the partial association
    from x to y, while pccf(y, x) measures the reverse direction.

    The Yule-Walker methods use the multivariate Levinson-Durbin
    recursion on the bivariate autocovariance matrix sequence. For
    stationary series, this is asymptotically equivalent to OLS by
    the Frisch-Waugh-Lovell theorem [3]_, but is O(n * nlags)
    versus O(n * nlags^3) for OLS. The two methods may differ
    substantially on non-stationary (e.g., trending) data.

    The "ols" method computes pccf(h) as the sample correlation
    between the backward residual (x_t regressed on the
    intervening observations) and the forward residual (y_{t+h}
    regressed on the same intervening observations). Both
    regressions include an intercept. For h=1, there are no
    intervening observations, so pccf(1) is the correlation between
    x[:-1] and y[1:].

    For a bivariate VAR(p) process, P(h) = 0 for h > p,
    providing a useful identification tool.

    The Yule-Walker methods return NaN for all lags if x or y is
    constant or the covariance matrix of x and y is singular, that is,
    x and y are perfectly collinear. Their recursion stops when a
    prediction error variance is not positive or a prediction error
    covariance matrix is singular, as happens when the lagged values are
    perfectly collinear: the lags that would divide by that variance, or
    need the inverse of that matrix, are NaN. These decisions are made on
    the standardized series, so they do not depend on the scales of x
    and y. A variance counts as not positive when it is at most
    ``100 * nobs * eps``, where ``eps`` is the machine epsilon of float64,
    and a matrix as singular when its smallest singular value is at most
    ``100 * nobs * eps`` times its largest.

    .. versionchanged:: 0.16.0

       These decisions no longer depend on the scales of x and y
       (rescaling one series could make every lag NaN). Series that are
       collinear to working precision give NaN instead of inaccurate
       values. The lags after a singular prediction error covariance
       matrix are NaN on every platform instead of depending on
       rounding, and the lag computed just before it is no longer
       dropped.

    The OLS method returns NaN for lags where either residual series
    has zero variance.

    The confidence intervals use the asymptotic standard deviation
    1/sqrt(n), following Wei (2006, Section 11.2) [1]_.

    .. deprecated:: 0.16.0

       Series `x` and `y` are paired by position, with a
       ``LabelMatchingWarning`` where matching them by label would change
       the result. After statsmodels 0.18 is released, the index of `y` is
       matched to the index of `x`, as it is now with the option
       ``future.match_labels`` (see :ref:`labelled_inputs`).

    References
    ----------
    .. [1] Wei, W. W. S. (2006). Time Series Analysis:
       Univariate and Multivariate Methods, 2nd edition.
       Pearson.
    .. [2] Heyse, J. F. and Wei, W. W. S. (1985). Inverse
       and partial lag autocorrelation for vector time series.
       American Statistical Association Proceedings of Business
       and Economic Statistics Section, pp. 233-237.
    .. [3] Frisch, R. and Waugh, F. V. (1933). Partial time
       regressions as compared with individual trends.
       Econometrica, 1(4), 387-401.

    Examples
    --------
    >>> import numpy as np
    >>> from statsmodels.tsa.stattools import pccf
    >>> rng = np.random.default_rng(12345)
    >>> x = rng.standard_normal(100)
    >>> y = 0.5 * x + rng.standard_normal(100)
    >>> result = pccf(x, y, nlags=5)
    >>> result_with_ci = pccf(x, y, nlags=5, alpha=0.05, result_object=True)
    >>> result_with_ci.pccf.shape
    (5,)
    >>> result_with_ci.confint.shape
    (5, 2)
    """
    (y,) = _match_to_first(x, y, names=["x", "y"], func="pccf").arrays
    x = array_like(x, "x", ndim=1)
    y = array_like(y, "y", ndim=1)
    nlags = int_like(nlags, "nlags", optional=True, bool_deprecated="numpy")
    methods = (
        "ols",
        "yw",
        "ywa",
        "ywadjusted",
        "yw_adjusted",
        "ywm",
        "ywmle",
        "yw_mle",
    )
    method = string_like(method, "method", options=methods)
    alpha = _float_not_bool(alpha, "alpha", optional=True)
    result_object = bool_like(result_object, "result_object", optional=True)

    nobs = len(x)
    if len(y) != nobs:
        raise ValueError("x and y must have the same length")
    if np.any(~np.isfinite(x)) or np.any(~np.isfinite(y)):
        raise MissingDataError("x and y must not contain NaN or inf values")

    if nlags is None:
        nlags = min(int(10 * np.log10(nobs)), nobs // 2 - 1)
        nlags = max(nlags, 1)
    elif nlags <= 0:
        raise ValueError("nlags must be a positive integer")
    if nlags > nobs // 2:
        raise ValueError(
            "Can only compute partial correlations for lags up to 50% "
            f"of the sample size. The requested nlags {nlags} must be "
            f"<= {nobs // 2}."
        )

    if method == "ols":
        ret = _pccf_ols(x, y, nlags)
    else:
        adjusted = method in ("yw", "ywa", "ywadjusted", "yw_adjusted")
        ret = _pccf_yw(x, y, nlags, adjusted=adjusted)

    confint = None
    if alpha is not None and not 0 < alpha < 1:
        raise ValueError(f"alpha must be in the range (0, 1), got {alpha}")

    if alpha is not None:
        interval = stats.norm.isf(alpha / 2.0) / np.sqrt(nobs)
        confint = ret.reshape(-1, 1) + interval * np.array([-1, 1])

    # PccfResult is always used when alpha is not None.  When alpha is
    # None a bare array is returned, as before; pass result_object=True
    # to always get a PccfResult.
    if result_object or alpha is not None:
        return PccfResult(ret, confint)
    return ret


# moved from sandbox.tsa.examples.try_ld_nitime, via nitime
class LevinsonDurbinResult(NamedTuple):
    """
    Result of :func:`levinson_durbin`.

    Parameters
    ----------
    sigma_v : float
        The estimate of the error variance.
    arcoefs : ndarray
        The estimate of the autoregressive coefficients for a model
        including nlags.
    pacf : ndarray
        The partial autocorrelation function.
    sigma : ndarray
        The entire sigma array from intermediate result, last value is
        sigma_v.
    phi : ndarray
        The entire phi array from intermediate result, last column
        contains autoregressive coefficients for AR(nlags).
    """

    sigma_v: float
    arcoefs: np.ndarray
    pacf: np.ndarray
    sigma: np.ndarray
    phi: np.ndarray


@_returns_python_scalars
def levinson_durbin(s, nlags=10, isacov=False):
    """
    Levinson-Durbin recursion for autoregressive processes

    Parameters
    ----------
    s : array_like
        If isacov is False, then this is the time series. If isacov is true
        then this is interpreted as autocovariance starting with lag 0. The
        array is 1-D; a column with shape (n, 1) is also accepted.

        .. versionchanged:: 0.16.0

           With isacov=True, a column with shape (n, 1) now gives the same
           result as the 1-D array, as it did with isacov=False. Input with
           more than one column raises a ValueError that says that s must
           be 1-D.
    nlags : int, optional
        The largest lag to include in recursion or order of the autoregressive
        process.
    isacov : bool, optional
        Flag indicating whether the first argument, s, contains the
        autocovariances or the data series.

    Returns
    -------
    LevinsonDurbinResult
        A result object with fields:

        sigma_v : float
            The estimate of the error variance.
        arcoefs : ndarray
            The estimate of the autoregressive coefficients for a model
            including nlags.
        pacf : ndarray
            The partial autocorrelation function.
        sigma : ndarray
            The entire sigma array from intermediate result, last value is
            sigma_v.
        phi : ndarray
            The entire phi array from intermediate result, last column
            contains autoregressive coefficients for AR(nlags).

    Notes
    -----
    This function returns currently all results, but maybe we drop sigma and
    phi from the returns.

    If this function is called with the time series (isacov=False), then the
    sample autocovariance function is calculated with the default options
    (biased, no fft).
    """
    s = array_like(s, "s", ndim=1)
    nlags = int_like(nlags, "nlags", bool_deprecated="numpy")
    isacov = bool_like(isacov, "isacov")

    if nlags < 1:
        raise ValueError(f"nlags must be positive, got {nlags}")

    order = nlags

    if isacov:
        sxx_m = s
    else:
        sxx_m = acovf(s, fft=False)[: order + 1]  # not tested

    if order >= len(sxx_m):
        raise ValueError(
            "The autocovariances available from s are too short for the "
            f"requested number of lags: nlags={order} requires at least "
            f"{order + 1} autocovariances, but only {len(sxx_m)} are "
            "available."
        )

    phi = np.zeros((order + 1, order + 1), "d")
    sig = np.zeros(order + 1)
    # initial points for the recursion
    with np.errstate(invalid="ignore", divide="ignore"):
        phi[1, 1] = sxx_m[1] / sxx_m[0]
        sig[1] = sxx_m[0] - phi[1, 1] * sxx_m[1]
        for k in range(2, order + 1):
            phi[k, k] = (sxx_m[k] - np.dot(phi[1:k, k - 1], sxx_m[1:k][::-1])) / sig[k - 1]
            for j in range(1, k):
                phi[j, k] = phi[j, k - 1] - phi[k, k] * phi[k - j, k - 1]
            sig[k] = sig[k - 1] * (1 - phi[k, k] ** 2)

    sigma_v = sig[-1]
    arcoefs = phi[1:, -1]
    pacf_ = np.diag(phi).copy()
    pacf_[0] = 1.0
    return LevinsonDurbinResult(sigma_v, arcoefs, pacf_, sig, phi)  # return everything


class LevinsonDurbinPacfResult(NamedTuple):
    """
    Result of :func:`levinson_durbin_pacf`.

    Parameters
    ----------
    arcoefs : ndarray
        AR coefficients computed from the partial autocorrelations.
    acf : ndarray
        The acf computed from the partial autocorrelations. Contains the
        autocorrelations corresponding to lags 0, 1, ..., p.
    """

    arcoefs: np.ndarray
    acf: np.ndarray


def levinson_durbin_pacf(pacf, nlags=None):
    """
    Levinson-Durbin algorithm that returns the acf and ar coefficients

    Parameters
    ----------
    pacf : array_like
        Partial autocorrelation array for lags 0, 1, ... p.
    nlags : int, optional
        Number of lags in the AR model.  If omitted, returns coefficients from
        an AR(p) and the first p autocorrelations.

    Returns
    -------
    LevinsonDurbinPacfResult
        A result object with fields:

        arcoefs : ndarray
            AR coefficients computed from the partial autocorrelations.
        acf : ndarray
            The acf computed from the partial autocorrelations. Array
            returned contains the autocorrelations corresponding to lags
            0, 1, ..., p.

    References
    ----------
    .. [1] Brockwell, P.J. and Davis, R.A., 2016. Introduction to time series
        and forecasting. Springer.
    """
    pacf = array_like(pacf, "pacf")
    nlags = int_like(nlags, "nlags", optional=True, bool_deprecated="numpy")
    pacf = np.squeeze(np.asarray(pacf))

    if pacf[0] != 1:
        raise ValueError(
            "The first entry of the pacf corresponds to lags 0 and so must be 1."
        )
    pacf = pacf[1:]
    n = pacf.shape[0]
    if nlags is not None:
        if nlags > n:
            raise ValueError(
                "Must provide at least as many values from the "
                "pacf as the number of lags."
            )
        pacf = pacf[:nlags]
        n = pacf.shape[0]

    acf = np.zeros(n + 1)
    acf[1] = pacf[0]
    nu = np.cumprod(1 - pacf**2)
    arcoefs = pacf.copy()
    for i in range(1, n):
        prev = arcoefs[: -(n - i)].copy()
        arcoefs[: -(n - i)] = prev - arcoefs[i] * prev[::-1]
        acf[i + 1] = arcoefs[i] * nu[i - 1] + prev.dot(acf[1 : -(n - i)][::-1])
    acf[0] = 1
    return LevinsonDurbinPacfResult(arcoefs, acf)


class BreakvarHeteroskedasticityResult(NamedTuple):
    """
    Result of :func:`breakvar_heteroskedasticity_test`.

    Parameters
    ----------
    statistic : float or ndarray
        Test statistic(s) H(h).
    pvalue : float or ndarray
        p-value(s) of test statistic(s).
    """

    statistic: float | np.ndarray
    pvalue: float | np.ndarray


@_returns_python_scalars
def breakvar_heteroskedasticity_test(
    resid, subset_length=1 / 3, alternative="two-sided", use_f=True
):
    r"""
    Test for heteroskedasticity of residuals

    Tests whether the sum-of-squares in the first subset of the sample is
    significantly different than the sum-of-squares in the last subset
    of the sample. Analogous to a Goldfeld-Quandt test. The null hypothesis
    is of no heteroskedasticity.

    Parameters
    ----------
    resid : array_like
        Residuals of a time series model.
        The shape is 1d (nobs,) or 2d (nobs, nvars).
    subset_length : int or float, optional
        Length of the subsets to test (h in Notes below).
        If a float in 0 < subset_length < 1, it is interpreted as fraction.
        A value of 1 or more is the number of observations and must be a
        whole number, such as 40 or 40.0. Default is 1/3.
    alternative : {"increasing", "decreasing", "two-sided"}, optional
        This specifies the alternative for the p-value calculation. Default
        is two-sided.
    use_f : bool, optional
        If True (default), compare the statistic against the F distribution,
        which assumes normally distributed residuals. If False, use a test
        based on the log of the ratio of the variances, which is valid in
        large samples without that assumption (see Notes).

        .. versionchanged:: 0.16.0

           ``use_f=False`` no longer compares :math:`h H(h)` against a
           chi-squared distribution, which rejected a true null hypothesis
           too often in samples of any size.

    Returns
    -------
    BreakvarHeteroskedasticityResult
        A result object with fields:

        statistic : float or ndarray
            Test statistic(s) H(h).
        pvalue : float or ndarray
            p-value(s) of test statistic(s).

    Notes
    -----
    The null hypothesis is of no heteroskedasticity. That means different
    things depending on which alternative is selected:

    - Increasing: Null hypothesis is that the variance is not increasing
        throughout the sample; that the sum-of-squares in the later
        subsample is *not* greater than the sum-of-squares in the earlier
        subsample.
    - Decreasing: Null hypothesis is that the variance is not decreasing
        throughout the sample; that the sum-of-squares in the earlier
        subsample is *not* greater than the sum-of-squares in the later
        subsample.
    - Two-sided: Null hypothesis is that the variance is not changing
        throughout the sample. Both that the sum-of-squares in the earlier
        subsample is not greater than the sum-of-squares in the later
        subsample *and* that the sum-of-squares in the later subsample is
        not greater than the sum-of-squares in the earlier subsample.

    For :math:`h = [T/3]`, the test statistic is:

    .. math::

        H(h) = \sum_{t=T-h+1}^T  \tilde v_t^2
        \Bigg / \sum_{t=1}^{h} \tilde v_t^2

    This statistic is tested against an :math:`F(h,h)` distribution, which is
    exact for independent and normally distributed residuals. With fat tails,
    the test rejects a true null hypothesis too often, also in large samples.

    With ``use_f=False``, the p-value is instead that of

    .. math::

        z = \frac{\log H(h)}{\sqrt{2 (\hat\kappa - 1) / h}}

    in the standard normal distribution, where :math:`\hat\kappa` is the
    kurtosis of the residuals in the two subsets, the mean of
    :math:`\tilde v_t^4` divided by the square of the mean of
    :math:`\tilde v_t^2` [2]_. This needs independent residuals with a finite
    fourth moment, but not a normal distribution.

    See section 5.4 of [1]_ for the above formula and discussion, as well
    as additional details.

    .. versionchanged:: 0.16.0

       Complex ``resid`` with a nonzero imaginary part is deprecated and gives a
       ``FutureWarning``. It will raise a ``TypeError`` after statsmodels 0.18 is
       released.

    References
    ----------
    .. [1] Harvey, Andrew C. 1990. *Forecasting, Structural Time Series*
            *Models and the Kalman Filter.* Cambridge University Press.
    .. [2] Layard, M. W. J. 1973. "Robust Large-Sample Tests for Homogeneity
            of Variances." *Journal of the American Statistical Association*
            68 (341): 195-198.
    """
    alternative = string_like(
        alternative,
        "alternative",
        options=("increasing", "decreasing", "two-sided"),
        lower=True,
        deprecated={
            "i": "increasing",
            "inc": "increasing",
            "d": "decreasing",
            "dec": "decreasing",
            "2": "two-sided",
            "2-sided": "two-sided",
        },
        removed_after="0.17",
    )
    squared_resid = array_like(resid, "resid", mindim=2) ** 2
    nobs = len(resid)

    length = _float_not_bool(subset_length, "subset_length")
    if 0 < length < 1:
        h = int(np.round(nobs * length))
    elif length >= 1 and length.is_integer():
        h = int(length)
    else:
        raise ValueError(
            "subset_length must be a fraction in (0, 1) or a positive integer, "
            f"got {subset_length!r}"
        )

    numer_resid = squared_resid[-h:]
    numer_dof = (~np.isnan(numer_resid)).sum(axis=0)
    numer_squared_sum = np.nansum(numer_resid, axis=0)
    for i, dof in enumerate(numer_dof):
        if dof < 2:
            warnings.warn(
                f"Later subset of data for variable {i:d}"
                " has too few non-missing observations to"
                " calculate test statistic.",
                stacklevel=_stacklevel_outside_statsmodels(),
            )
            numer_squared_sum[i] = np.nan

    denom_resid = squared_resid[:h]
    denom_dof = (~np.isnan(denom_resid)).sum(axis=0)
    denom_squared_sum = np.nansum(denom_resid, axis=0)
    for i, dof in enumerate(denom_dof):
        if dof < 2:
            warnings.warn(
                f"Early subset of data for variable {i:d}"
                " has too few non-missing observations to"
                " calculate test statistic.",
                stacklevel=_stacklevel_outside_statsmodels(),
            )
            denom_squared_sum[i] = np.nan

    test_statistic = numer_squared_sum / denom_squared_sum

    # Under the null the two sums of squares are independent and, divided by
    # the common variance, are chi2 with dfn and dfd degrees of freedom.  The
    # ratio of their *means* is F(dfn, dfd), so H(h) -- a ratio of *sums* --
    # must be rescaled by dfd / dfn before being referred to that
    # distribution.  The two agree when dfn == dfd, which is the usual case;
    # they differ only when missing observations leave the two subsets with
    # different numbers of usable residuals.
    #
    # The alternative uses the delta method: the log of a mean of n squares
    # has the asymptotic variance (kurtosis - 1) / n.
    if use_f:

        def tail_pvalues(stat, dfn, dfd):
            """Lower- and upper-tail p-values for the statistic."""
            scaled = stat * dfd / dfn
            return stats.f.cdf(scaled, dfn, dfd), stats.f.sf(scaled, dfn, dfd)

    else:
        pooled = np.concatenate([numer_resid, denom_resid])
        nobs_pooled = numer_dof + denom_dof
        kurtosis = (
            nobs_pooled * np.nansum(pooled**2, axis=0) / np.nansum(pooled, axis=0) ** 2
        )

        def tail_pvalues(stat, dfn, dfd):
            """Lower- and upper-tail p-values for the statistic."""
            std_err = np.sqrt((kurtosis - 1) * (1 / dfn + 1 / dfd))
            z = np.log(stat * dfd / dfn) / std_err
            return stats.norm.cdf(z), stats.norm.sf(z)

    # Calculate the one- or two-sided p-values.  Inverting the statistic for
    # the "decreasing" alternative swaps the roles of the two subsets, so the
    # degrees of freedom have to swap with it.
    if alternative == "decreasing":
        test_statistic = 1.0 / test_statistic
        numer_dof, denom_dof = denom_dof, numer_dof
    lower, upper = tail_pvalues(test_statistic, numer_dof, denom_dof)
    if alternative == "two-sided":
        p_value = 2 * np.minimum(lower, upper)
    else:  # "increasing" or "decreasing"
        p_value = upper

    if len(test_statistic) == 1:
        return BreakvarHeteroskedasticityResult(test_statistic[0], p_value[0])

    return BreakvarHeteroskedasticityResult(test_statistic, p_value)


def grangercausalitytests(x, maxlag, addconst=True):
    """
    Four tests for Granger non-causality of 2 time series

    All four tests give similar results. `params_ftest` and `ssr_ftest` are
    equivalent based on F test.

    Parameters
    ----------
    x : array_like
        The data, with two columns, for testing whether the time series in
        the second column Granger causes the time series in the first column.
        Missing values are not supported.

        .. versionchanged:: 0.16.0

           x with a number of columns other than two raises a ValueError
           that says so.
    maxlag : int or sequence of int
        If an integer, computes the test for all lags up to maxlag. If a
        sequence, computes the tests only for the lags in maxlag.

        .. versionchanged:: 0.16.0

           A sequence with one element, such as ``np.array([3])`` or a
           Series, gives only that lag, as a list does. It used to give
           all lags up to its element.
    addconst : bool, optional
        Include a constant in the model. Only True is implemented; False
        raises NotImplementedError.

    Returns
    -------
    dict
        All test results, dictionary keys are the number of lags. For each
        lag the values are a tuple, with the first element a dictionary with
        test statistic, pvalues, degrees of freedom, the second element are
        the OLS estimation results for the restricted model, the unrestricted
        model and the restriction (contrast) matrix for the parameter f_test.

    Notes
    -----
    TODO: convert to class and attach results properly

    The Null hypothesis for grangercausalitytests is that the time series in
    the second column, x2, does NOT Granger cause the time series in the first
    column, x1. Grange causality means that past values of x2 have a
    statistically significant effect on the current value of x1, taking past
    values of x1 into account as regressors. We reject the null hypothesis
    that x2 does not Granger cause x1 if the pvalues are below a desired size
    of the test.

    The null hypothesis for all four test is that the coefficients
    corresponding to past values of the second time series are zero.

    `params_ftest`, `ssr_ftest` are based on F distribution

    `ssr_chi2test`, `lrtest` are based on chi-square distribution

    References
    ----------
    .. [1] https://en.wikipedia.org/wiki/Granger_causality

    .. [2] Greene: Econometric Analysis

    Examples
    --------
    >>> import statsmodels.api as sm
    >>> from statsmodels.tsa.stattools import grangercausalitytests
    >>> import numpy as np
    >>> data = sm.datasets.macrodata.load_pandas()
    >>> data = data.data[["realgdp", "realcons"]].pct_change().dropna()

    All lags up to 4

    >>> gc_res = grangercausalitytests(data, 4)

    Only lag 4

    >>> gc_res = grangercausalitytests(data, [4])
    """
    x = array_like(x, "x", ndim=2)
    if x.shape[1] != 2:
        raise ValueError(f"x must have exactly 2 columns, but it has {x.shape[1]}.")
    if not np.isfinite(x).all():
        raise ValueError("x contains NaN or inf values.")
    addconst = bool_like(addconst, "addconst")

    is_int = False
    # int_like would squeeze a sequence with one element, such as
    # np.array([3]), to an int, so only a scalar is treated as an int
    if np.ndim(maxlag) == 0:
        try:
            maxlag = int_like(maxlag, "maxlag", bool_deprecated="numpy")
            is_int = True
        except TypeError:
            pass
    if is_int:
        if maxlag <= 0:
            raise ValueError("maxlag must be a positive integer")
        lags = np.arange(1, maxlag + 1)
    else:
        lags = np.array([int(lag) for lag in maxlag])
        if lags.size == 0 or lags.min() <= 0:
            raise ValueError(
                "maxlag must be a non-empty list containing only positive integers"
            )
        maxlag = int(lags.max())

    nobs = x.shape[0]
    if nobs <= 3 * maxlag + int(addconst):
        # The largest lag that passes this check
        max_lag = (nobs - int(addconst) - 1) // 3
        if max_lag > 0:
            detail = f"Maximum allowable lag is {max_lag}."
        else:
            detail = "x has too few observations for any lag."
        raise ValueError(f"Insufficient observations. {detail}")

    resli = {}

    for mlg in lags.tolist():
        result = {}
        mxlg = mlg

        # create lagmat of both time series
        dta = lagmat2ds(x, mxlg, trim="both", dropex=1)

        # add constant
        if addconst:
            dtaown = add_constant(dta[:, 1 : (mxlg + 1)], prepend=False)
            dtajoint = add_constant(dta[:, 1:], prepend=False)
            if (
                dtajoint.shape[1] == (dta.shape[1] - 1)
                or (dtajoint.max(0) == dtajoint.min(0)).sum() != 1
            ):
                raise InfeasibleTestError(
                    "The x values include a column with constant values and so"
                    " the test statistic cannot be computed."
                )
        else:
            raise NotImplementedError("Not Implemented")
            # dtaown = dta[:, 1:mxlg]
            # dtajoint = dta[:, 1:]

        # Run ols on both models without and with lags of second variable
        res2down = OLS(dta[:, 0], dtaown).fit()
        res2djoint = OLS(dta[:, 0], dtajoint).fit()

        # print results
        # for ssr based tests see:
        # http://support.sas.com/rnd/app/examples/ets/granger/index.htm
        # the other tests are made-up

        # Granger Causality test using ssr (F statistic)
        if res2djoint.model.k_constant:
            tss = res2djoint.centered_tss
        else:
            tss = res2djoint.uncentered_tss
        if (
            tss == 0
            or res2djoint.ssr == 0
            or np.isnan(res2djoint.rsquared)
            or (res2djoint.ssr / tss) < np.finfo(float).eps
            or res2djoint.params.shape[0] != dtajoint.shape[1]
        ):
            raise InfeasibleTestError(
                "The Granger causality test statistic cannot be computed "
                "because the VAR has a perfect fit of the data."
            )
        fgc1 = (
            (res2down.ssr - res2djoint.ssr)
            / res2djoint.ssr
            / mxlg
            * res2djoint.df_resid
        )
        result["ssr_ftest"] = (
            fgc1,
            stats.f.sf(fgc1, mxlg, res2djoint.df_resid),
            res2djoint.df_resid,
            mxlg,
        )

        # Granger Causality test using ssr (ch2 statistic)
        fgc2 = res2down.nobs * (res2down.ssr - res2djoint.ssr) / res2djoint.ssr
        result["ssr_chi2test"] = (fgc2, stats.chi2.sf(fgc2, mxlg), mxlg)

        # likelihood ratio test pvalue:
        lr = -2 * (res2down.llf - res2djoint.llf)
        result["lrtest"] = (lr, stats.chi2.sf(lr, mxlg), mxlg)

        # F test that all lag coefficients of exog are zero
        rconstr = np.column_stack(
            (np.zeros((mxlg, mxlg)), np.eye(mxlg, mxlg), np.zeros((mxlg, 1)))
        )
        ftres = res2djoint.f_test(rconstr)
        result["params_ftest"] = (
            np.squeeze(ftres.fvalue)[()],
            np.squeeze(ftres.pvalue)[()],
            ftres.df_denom,
            ftres.df_num,
        )

        result = {key: _python_scalars(val) for key, val in result.items()}
        resli[mxlg] = (result, [res2down, res2djoint, rconstr])

    return resli


class CointResult(NamedTuple):
    """
    Result of :func:`coint`.

    Parameters
    ----------
    coint_t : float
        The t-statistic of unit-root test on residuals.
    pvalue : float
        MacKinnon's approximate, asymptotic p-value based on MacKinnon
        (1994).
    critical_values : ndarray
        Critical values for the test statistic at the 1 %, 5 %, and 10 %
        levels based on regression curve. This depends on the number of
        observations. For trend "n" they are not available and are NaN.
    """

    coint_t: float
    pvalue: float
    critical_values: np.ndarray


def coint(
    y0,
    y1,
    trend="c",
    method="aeg",
    maxlag=None,
    autolag: str | None = "aic",
    return_results=None,
):
    """
    Test for no-cointegration of a univariate equation

    The null hypothesis is no cointegration. Variables in y0 and y1 are
    assumed to be integrated of order 1, I(1).

    This uses the augmented Engle-Granger two-step cointegration test.
    Constant or trend is included in 1st stage regression, i.e., in
    cointegrating equation.

    **Warning:** The autolag default has changed compared to statsmodels 0.8.
    In 0.8 autolag was always None, now the keyword is used and defaults to
    "aic". Use `autolag=None` to avoid the lag search.

    Parameters
    ----------
    y0 : array_like
        The first element in cointegrated system. Must be 1-d.
    y1 : array_like
        The remaining elements in cointegrated system.
    trend : {"c", "ct", "ctt", "n"}, optional
        The trend term included in regression for cointegrating equation.

        * "c" : constant (default).
        * "ct" : constant and linear trend.
        * "ctt" : constant and quadratic trend.
        * "n" : no constant.

    method : {"aeg"}, optional
        Only "aeg" (augmented Engle-Granger) is available.
    maxlag : int, optional
        Argument for `adfuller`, largest or given number of lags.
    autolag : {"AIC", "BIC", "t-stat", None}, optional
        Argument for `adfuller`, lag selection criterion.

        * If None, then maxlag lags are used without lag search.
        * If "AIC" (default) or "BIC", then the number of lags is chosen
          to minimize the corresponding information criterion.
        * "t-stat" based choice of maxlag.  Starts with maxlag and drops a
          lag until the t-statistic on the last lag length is significant
          using a 5%-sized test.
    return_results : bool, optional
        Not used. A ``CointResult`` is returned for every value. It is a
        named tuple, so it also unpacks as the tuple
        ``coint_t, pvalue, critical_values``.

        .. deprecated:: 0.16.0

            ``return_results`` has no effect and will be removed after
            statsmodels 0.18 is released. Passing any value other than
            None issues a ``FutureWarning``.

    Returns
    -------
    CointResult
        A result object with fields:

        coint_t : float
            The t-statistic of unit-root test on residuals.
        pvalue : float
            MacKinnon's approximate, asymptotic p-value based on MacKinnon
            (1994).
        critical_values : ndarray
            Critical values for the test statistic at the 1 %, 5 %, and
            10 % levels based on regression curve. This depends on the
            number of observations. For trend "n" they are not available
            and are NaN.

            .. versionchanged:: 0.16.0

               With trend "n", critical_values is an ndarray, as it is for
               the other trends. It was a list.

    Notes
    -----
    The Null hypothesis is that there is no cointegration, the alternative
    hypothesis is that there is cointegrating relationship. If the pvalue is
    small, below a critical size, then we can reject the hypothesis that there
    is no cointegrating relationship.

    P-values and critical values are obtained through regression surface
    approximation from MacKinnon 1994 and 2010.

    If the two series are almost perfectly collinear, then computing the
    test is numerically unstable. However, the two series will be cointegrated
    under the maintained assumption that they are integrated. In this case
    the t-statistic will be set to -inf and the pvalue to zero.

    TODO: We could handle gaps in data by dropping rows with nans in the
    Auxiliary regressions. Not implemented yet, currently assumes no nans
    and no gaps in time series.

    .. deprecated:: 0.16.0

       A Series `y0` and a Series or DataFrame `y1` are paired by position,
       with a ``LabelMatchingWarning`` where matching them by label would
       change the result. After statsmodels 0.18 is released, the index of
       `y1` is matched to the index of `y0`, as it is now with the option
       ``future.match_labels`` (see :ref:`labelled_inputs`).

    References
    ----------
    .. [1] MacKinnon, J.G. 1994  "Approximate Asymptotic Distribution Functions
       for Unit-Root and Cointegration Tests." Journal of Business & Economics
       Statistics, 12.2, 167-76.
    .. [2] MacKinnon, J.G. 2010.  "Critical Values for Cointegration Tests."
       Queen's University, Dept of Economics Working Papers 1227.
       http://ideas.repec.org/p/qed/wpaper/1227.html
    """
    (y1,) = _match_to_first(y0, y1, names=["y0", "y1"], func="coint").arrays
    y0 = array_like(y0, "y0")
    y1 = array_like(y1, "y1", ndim=2)
    trend = string_like(trend, "trend", options=("c", "n", "ct", "ctt"))
    string_like(method, "method", options=("aeg",))
    maxlag = int_like(maxlag, "maxlag", optional=True, bool_deprecated="numpy")
    autolag = string_like(
        autolag, "autolag", optional=True, options=("aic", "bic", "t-stat")
    )
    return_results = bool_like(return_results, "return_results", optional=True)
    if return_results is not None:
        warnings.warn(
            "return_results has no effect and will be removed after "
            "statsmodels 0.18 is released. coint always returns a "
            "CointResult. Remove the return_results argument to silence "
            "this warning.",
            FutureWarning,
            stacklevel=_stacklevel_outside_statsmodels(),
        )

    nobs, k_vars = y1.shape
    k_vars += 1  # add 1 for y0

    if trend == "n":
        xx = y1
    else:
        xx = add_trend(y1, trend=trend, prepend=False)

    res_co = OLS(y0, xx).fit()

    if res_co.rsquared < 1 - 100 * SQRTEPS:
        res_adf = adfuller(
            res_co.resid,
            maxlag=maxlag,
            autolag=autolag,
            regression="n",
            result_object=False,
        )
    else:
        warnings.warn(
            "y0 and y1 are (almost) perfectly colinear."
            "Cointegration test is not reliable in this case.",
            CollinearityWarning,
            stacklevel=_stacklevel_outside_statsmodels(),
        )
        # Edge case where series are too similar
        res_adf = (-np.inf,)

    # no constant or trend, see egranger in Stata and MacKinnon
    if trend == "n":
        crit = np.full(3, np.nan)  # 2010 critical values not available
    else:
        crit = mackinnoncrit(N=k_vars, regression=trend, nobs=nobs - 1)
        #  nobs - 1, the -1 is to match egranger in Stata, I do not know why.
        #  TODO: check nobs or df = nobs - k

    pval_asy = mackinnonp(res_adf[0], regression=trend, N=k_vars)
    return CointResult(res_adf[0], pval_asy, crit)


@dataclass(frozen=True, slots=True)
class DieboldMarianoResult(LimitedIterationMixin[float]):
    """
    Result of :func:`diebold_mariano_test`.

    Parameters
    ----------
    statistic : float
        The Diebold-Mariano test statistic. Asymptotically standard normal
        under the null of equal predictive accuracy, or Student's t with
        ``nobs - 1`` degrees of freedom when the Harvey et al. (1997)
        small-sample correction is applied.
    pvalue : float
        The p-value for the null of equal predictive accuracy against the
        alternative given by ``alternative``.
    lags : int
        The number of lags used in the HAC estimator of the long-run
        variance of the loss differential.
    harvey_adj_factor : float or None
        The finite-sample adjustment factor of Harvey et al. (1997) that
        was applied to ``statistic``. ``None`` unless ``harvey_adj`` was
        True.
    alternative : str
        The alternative hypothesis, one of "two-sided", "larger" or
        "smaller".

        .. versionadded:: 0.16.0
    kernel : str
        The kernel of the HAC estimator, "bartlett" or "uniform".

        .. versionadded:: 0.16.0

    Notes
    -----
    Unpacks as ``statistic, pvalue = result``. The other fields are only
    available through attribute access.
    """

    statistic: float
    pvalue: float
    lags: int
    harvey_adj_factor: float | None
    alternative: str = "two-sided"
    kernel: str = "bartlett"

    _iter_fields: ClassVar[tuple[str, ...]] = ("statistic", "pvalue")


def _hac_mean_tstat(d, lags, kernel, name):
    """
    Compute the t-statistic of the mean of d with a HAC variance estimate.

    Parameters
    ----------
    d : ndarray
        The series whose mean is tested.
    lags : int
        The number of lags of the HAC estimator.
    kernel : {"bartlett", "uniform"}
        The kernel of the HAC estimator.
    name : str
        The name of ``d`` used in error messages.

    Returns
    -------
    float
        The mean of ``d`` divided by the square root of its estimated
        variance.

    Raises
    ------
    MissingDataError
        If ``d`` contains non-finite values.
    ValueError
        If ``lags`` is too large for the number of observations, if ``d`` is
        constant up to rounding error, or if the estimated variance of its
        mean is not positive.
    """
    nobs = d.shape[0]
    if lags >= nobs:
        raise ValueError(
            f"lags ({lags}) must be smaller than the number of observations "
            f"({nobs})."
        )
    if kernel == "uniform" and lags >= nobs - 1:
        raise ValueError(
            f"With kernel='uniform', lags ({lags}) must be smaller than the "
            f"number of observations minus one ({nobs - 1}), since the "
            "estimate of the long-run variance is otherwise identically zero."
        )
    if not np.all(np.isfinite(d)):
        raise MissingDataError(
            f"The {name} contains non-finite values. Check y and the forecasts."
        )
    if np.ptp(d) <= SQRTEPS * np.max(np.abs(d)):
        raise ValueError(
            f"The {name} is constant up to rounding error, so its variance is "
            "zero and the test is undefined. This happens if the forecasts are "
            "identical or if both forecast errors are constant."
        )
    res = OLS(d, np.ones_like(d)).fit(
        cov_type="HAC", cov_kwds={"maxlags": lags, "kernel": kernel}
    )
    variance = res.cov_params()[0, 0]
    if not variance > 0:
        msg = (
            f"The estimated long-run variance of the {name} is not positive "
            f"({variance:.6g}) with kernel='{kernel}' and lags={lags}."
        )
        if kernel == "uniform":
            msg += (
                " Use kernel='bartlett', which always gives a non-negative "
                "estimate, or fewer lags."
            )
        raise ValueError(msg)
    return float(res.params[0] / np.sqrt(variance))


def diebold_mariano_test(
    y,
    forecast_a,
    forecast_b,
    *,
    lags=None,
    criterion="mse",
    power=2,
    harvey_adj=False,
    horizon=1,
    alternative="two-sided",
    kernel="bartlett",
):
    """
    Performs a Diebold-Mariano test under the null hypothesis of
    equal predictive accuracy between two forecasts.

    Parameters
    ----------
    y : array_like
        Array of the observed variable. The array is 1-D; a column with
        shape (nobs, 1) is also accepted.
    forecast_a : array_like
        Array of forecasted values from the first model. The array is 1-D;
        a column with shape (nobs, 1) is also accepted.
    forecast_b : array_like
        Array of forecasted values from the second model. The array is 1-D;
        a column with shape (nobs, 1) is also accepted.

        .. versionchanged:: 0.16.0

           A column with shape (nobs, 1), such as a one-column DataFrame,
           in y, forecast_a or forecast_b now gives the same result as the
           1-D array. It raised ValueError.
    lags : int, optional
        The number of lags to include in the HAC variance estimator used for
        the loss differential. Must be non-negative if provided. If not
        provided, ``max(horizon - 1, ceil(nobs ** (1/3)))`` is used with the
        Bartlett kernel and ``horizon - 1`` with the uniform kernel, so this
        also depends on ``horizon`` even when ``harvey_adj`` is False. See
        the Notes for details. Must be smaller than ``nobs``, and smaller
        than ``nobs - 1`` with the uniform kernel.
    criterion : str or callable, optional
        The loss function used to score each forecast. Default is 'mse'.
        Implemented criteria are 'mse', 'mad' (equivalently 'mae') and
        'mape'; 'poly' selects a generalized power loss whose exponent is
        set with ``power``. See the Notes for the definition of each
        criterion. Alternatively, ``criterion`` can be a callable that
        accepts two array_like arguments and returns an array of losses
        with signature ``loss = criterion(y, forecast)``, allowing
        problem-specific loss functions (e.g., QLIKE, see Examples).
    power : float, optional
        The exponent used to compute the loss when ``criterion='poly'``,
        i.e., the loss is ``|y - forecast| ** power``. Default is 2, which
        reproduces 'mse'. Ignored unless ``criterion='poly'``.
    harvey_adj : bool, optional
        Indicates if the Harvey-Leybourne-Newbold (1997) correction for
        small samples should be applied. Default is False. When True, the
        test statistic is rescaled and the p-value is computed from a
        Student's t distribution with ``nobs - 1`` degrees of freedom
        instead of the standard normal. The adjustment factor depends only
        on ``nobs`` and ``horizon``. Harvey et al. (1997) derive it for the
        uniform kernel with ``lags=horizon - 1``; with other kernels or lags
        it is applied unchanged. See the Notes.
    horizon : int, optional
        The forecast horizon used to (1) form the default number of HAC
        lags and (2) compute the Harvey et al. (1997) adjustment when
        ``harvey_adj`` is True. Must be a positive integer. Must be smaller
        than ``nobs`` if ``harvey_adj`` is True or ``lags`` is not provided,
        and is otherwise not used. Default is 1.
    alternative : {"two-sided", "larger", "smaller"}, optional
        The alternative hypothesis, in terms of the mean loss differential
        :math:`E[d_t]` defined in the Notes. "larger" is
        :math:`E[d_t] > 0`, i.e. ``forecast_b`` is more accurate than
        ``forecast_a``, and "smaller" is :math:`E[d_t] < 0`, i.e.
        ``forecast_a`` is more accurate. Default is "two-sided".

        .. versionadded:: 0.16.0
    kernel : {"bartlett", "uniform"}, optional
        The kernel of the HAC estimator of the long-run variance of the
        loss differential. "bartlett" (the default) is the Newey-West
        estimator. "uniform" weights all autocovariances up to ``lags``
        equally, which with ``lags=horizon - 1`` is the estimator of
        Diebold and Mariano (1995) and Harvey et al. (1997). See the Notes.

        .. versionadded:: 0.16.0

    Returns
    -------
    DieboldMarianoResult
        A result object with the test statistic, the p-value, the number of
        lags, the Harvey et al. (1997) adjustment factor, the alternative
        and the kernel. Unpacks as ``statistic, pvalue``.

    Raises
    ------
    MissingDataError
        If the loss differential contains non-finite values.
    ValueError
        If ``horizon`` or ``lags`` is too large for the number of
        observations, if ``criterion`` does not return one loss per
        observation, if the loss differential is constant up to rounding
        error, for example when the two forecasts are identical, or if the
        estimated long-run variance is not positive, which can happen with
        the uniform kernel. The loss differential is constant up to rounding
        error if its range is at most ``sqrt(eps)`` times its largest
        absolute value, which is a heuristic, see the Notes.

    See Also
    --------
    clark_west_test
        Test of equal predictive accuracy of forecasts from nested models.

    Notes
    -----
    The Diebold-Mariano (1995) test compares the predictive accuracy of two
    competing forecasts, ``forecast_a`` and ``forecast_b``, of the same
    series ``y``. Accuracy is measured with a loss function :math:`g(y, f)`
    (chosen via ``criterion``), and the test is based on the loss
    differential

    .. math::

        d_t = g(y_t, \\text{forecast}_{a,t}) - g(y_t, \\text{forecast}_{b,t}).

    Under the null hypothesis of equal predictive accuracy,
    :math:`E[d_t] = 0`. The test statistic is the t-statistic from
    regressing :math:`d_t` on a constant using a HAC covariance estimator
    with :math:`L` = ``lags`` lags, i.e.

    .. math::

        DM = \\frac{\\bar{d}}{\\sqrt{\\widehat{\\mathrm{avar}}(\\bar{d})}},
        \\qquad
        \\widehat{\\mathrm{avar}}(\\bar{d}) = \\frac{1}{T}\\left(
        \\hat{\\gamma}_0 + 2 \\sum_{j=1}^{L} w_j \\hat{\\gamma}_j\\right),

    where :math:`\\bar{d}` is the sample mean of :math:`d_t`,
    :math:`\\hat{\\gamma}_j` is its sample autocovariance at lag :math:`j`
    (with divisor :math:`T`) and :math:`w_j` are the kernel weights. The
    Bartlett kernel uses :math:`w_j = 1 - j / (L + 1)`, which always gives
    a non-negative variance. The uniform kernel uses :math:`w_j = 1`. The
    h-step forecast errors of an optimal forecast are at most MA(h - 1), so
    Diebold and Mariano (1995) use the uniform kernel with
    :math:`L = h - 1`, and Harvey et al. (1997) derive their correction for
    this estimator. Its estimate of the variance can be negative, in which
    case a ``ValueError`` is raised. When ``lags`` is not supplied,
    ``max(horizon - 1, ceil(nobs ** (1/3)))`` lags are used with the
    Bartlett kernel and ``horizon - 1`` with the uniform kernel. Under the
    null, ``statistic`` is asymptotically standard normal.

    The loss differential is constant up to rounding error if its range,
    ``np.ptp(d)``, is at most ``sqrt(eps) * np.max(np.abs(d))``, where
    ``eps`` is the machine epsilon of float64. This relative threshold is a
    heuristic. A loss differential that varies only slightly relative to its
    largest value raises a ``ValueError`` even if it is not exactly
    constant. If the losses are large relative to their difference, for
    example for forecasts that differ from a series ``y`` of very large scale
    by constants, rounding error can make the loss differential vary by more
    than the threshold. The constant differential is then not detected and
    the statistic is meaningless.

    Because ``forecast_a`` and ``forecast_b`` are typically generated from
    overlapping information sets (e.g., multi-step-ahead forecasts), the
    loss differential is often serially correlated even under the null,
    which is why a HAC estimator rather than the usual OLS standard error
    is used.

    For small samples, Harvey, Leybourne and Newbold (1997) propose
    rescaling the statistic by

    .. math::

        DM^{HLN} = \\sqrt{\\frac{T + 1 - 2h + h(h - 1) / T}{T}}\\, DM,

    where :math:`T` is the number of observations and :math:`h` is the
    forecast ``horizon``, and comparing ``DM^{HLN}`` to a Student's t
    distribution with :math:`T - 1` degrees of freedom rather than the
    standard normal. This correction is enabled with ``harvey_adj=True``.

    The built-in criteria are:

    * ``'mse'``: squared error loss, :math:`g(y, f) = (y - f)^2`. Penalizes
      large errors more heavily than small ones; the corresponding DM test
      answers "which forecast has lower mean squared error?"
    * ``'mad'`` / ``'mae'``: mean absolute (deviation) error loss,
      :math:`g(y, f) = |y - f|`. More robust to outliers than 'mse' since
      errors are not squared.
    * ``'mape'``: mean absolute percentage error loss,
      :math:`g(y, f) = |(y - f) / y|`. Expresses errors relative to the
      level of ``y``, which is useful when comparing series of different
      scales, but is undefined when any element of ``y`` is zero and can
      be dominated by observations where ``y`` is close to zero.
    * ``'poly'``: generalized power loss, :math:`g(y, f) = |y - f|^p`
      where :math:`p` is set with ``power``. Setting ``power=2`` is
      equivalent to 'mse' and ``power=1`` is equivalent to 'mad'.

    Any other loss can be supplied directly through ``criterion`` as a
    callable, for example an asymmetric loss or a loss appropriate for
    strictly positive series such as QLIKE (see Examples).

    .. versionchanged:: 0.16.0

       A ``ValueError`` is raised if the loss differential is constant up
       to rounding error, if ``horizon`` or ``lags`` is too large for the
       number of observations, or if ``criterion`` does not return one loss
       per observation. These cases returned ``nan`` or a statistic that is
       not meaningful before, or raised a ``TypeError`` if ``criterion``
       returned a scalar. A ``ValueError`` is also raised if the estimated
       long-run variance is not positive, which only happens with
       ``kernel="uniform"``.

    .. deprecated:: 0.16.0

       Series `y`, `forecast_a` and `forecast_b` are paired by position,
       with a ``LabelMatchingWarning`` where matching them by label would
       change the result. After statsmodels 0.18 is released, the indexes
       of the forecasts are matched to the index of `y`, as they are now
       with the option ``future.match_labels`` (see
       :ref:`labelled_inputs`).

    References
    ----------

    .. [1] Diebold, Francis X., and Roberto S. Mariano. "Comparing predictive
       accuracy." Journal of Business & Economic Statistics 13, no. 3
       (1995): 253-263.
    .. [2] Harvey, David, Stephen Leybourne, and Paul Newbold. "Testing the
       equality of prediction mean squared errors." International Journal
       of Forecasting 13, no. 2 (1997): 281-291.

    Examples
    --------
    Comparing two forecasts of a strictly positive series (e.g., realized
    variance) using the QLIKE loss, which is standard in the volatility
    forecasting literature and only defined for non-negative ``y`` and
    strictly positive forecasts:

    >>> import numpy as np
    >>> from statsmodels.tsa.stattools import diebold_mariano_test
    >>> rng = np.random.default_rng(0)
    >>> y = rng.standard_normal(200) ** 2
    >>> scale = rng.chisquare(5, size=y.shape) / 5
    >>> forecast_a = (0.9 * scale * y)
    >>> forecast_b = scale * y

    >>> def qlike(y, forecast):
    ...     ratio = y / forecast
    ...     return ratio - np.log(ratio) - 1

    >>> res = diebold_mariano_test(y, forecast_a, forecast_b, criterion=qlike)
    >>> print(f"{res.statistic:.3f}, {res.pvalue:.2e}")
    4.073, 4.64e-05
    """

    forecast_a, forecast_b = _match_to_first(
        y,
        forecast_a,
        forecast_b,
        names=["y", "forecast_a", "forecast_b"],
        func="diebold_mariano_test",
    ).arrays
    y = array_like(y, "y", ndim=1, dtype=float)
    forecast_a = array_like(forecast_a, "forecast_a", ndim=1, dtype=float)
    forecast_b = array_like(forecast_b, "forecast_b", ndim=1, dtype=float)
    lags = int_like(lags, "lags", optional=True, bool_deprecated="numpy")
    harvey_adj = bool_like(harvey_adj, "harvey_adj")
    power = float_like(power, "power", optional=True)
    horizon = int_like(horizon, "horizon", bool_deprecated="numpy")
    alternative = string_like(
        alternative, "alternative", options=("two-sided", "larger", "smaller")
    )
    kernel = string_like(kernel, "kernel", options=("bartlett", "uniform"))

    if horizon < 1:
        raise ValueError("horizon must be a positive integer.")
    if lags is not None and lags < 0:
        raise ValueError("lags must be a non-negative integer.")

    t = len(y)
    if forecast_a.shape[0] != t or forecast_b.shape[0] != t:
        raise ValueError("y, forecast_a and forecast_b must all have equal length.")
    # horizon is only used for the default lags and the Harvey adjustment
    if horizon >= t and (harvey_adj or lags is None):
        raise ValueError(
            f"horizon ({horizon}) must be smaller than the number of "
            f"observations ({t})."
        )

    if lags is None:
        if kernel == "uniform":
            lags = horizon - 1
        else:
            lags = int(max(horizon - 1, np.ceil(t ** (1 / 3))))

    if isinstance(criterion, str):
        criterion = string_like(
            criterion, "criterion", options=("mse", "mad", "mae", "mape", "poly")
        )
        if criterion == "mse":

            def criterion_func(y, f):
                return (y - f) ** 2

        elif criterion == "mape":

            def criterion_func(y, f):
                return np.abs((y - f) / y)

        elif criterion in ("mae", "mad"):

            def criterion_func(y, f):
                return np.abs(y - f)

        else:  # criterion == "poly"

            def criterion_func(y, f):
                return np.abs(y - f) ** power

    else:
        criterion_func = criterion

    # calculate d based on criterion
    loss_1 = criterion_func(y, forecast_a)
    loss_2 = criterion_func(y, forecast_b)
    d = np.asarray(loss_1 - loss_2, dtype=float)
    if d.shape == (t, 1):
        d = d[:, 0]
    if d.shape != (t,):
        raise ValueError(
            "criterion must return one loss per observation, an array with "
            f"shape ({t},), but the loss differential has shape {d.shape}."
        )

    dm_stat = _hac_mean_tstat(d, lags, kernel, "loss differential")

    # Harvey et. al (1997) small-sample adjustment
    if harvey_adj:
        adj_factor = np.sqrt(
            (t + 1 - (2 * horizon) + (horizon * (horizon - 1) / t)) / t
        )
        dm_stat = adj_factor * dm_stat
        dist = stats.t(df=t - 1)
    else:
        adj_factor = None
        dist = stats.norm

    if alternative == "two-sided":
        p_value = 2 * dist.cdf(-np.abs(dm_stat))
    elif alternative == "larger":
        p_value = dist.sf(dm_stat)
    else:
        p_value = dist.cdf(dm_stat)

    return DieboldMarianoResult(
        dm_stat, float(p_value), lags, adj_factor, alternative, kernel
    )


@dataclass(frozen=True, slots=True)
class ClarkWestResult(LimitedIterationMixin[float]):
    """
    Result of :func:`clark_west_test`.

    .. versionadded:: 0.16.0

    Parameters
    ----------
    statistic : float
        The Clark-West test statistic, approximately standard normal under
        the null of equal predictive accuracy.
    pvalue : float
        The one-sided p-value against the alternative that the unrestricted
        model is more accurate, from the standard normal distribution.
    lags : int
        The number of lags used in the HAC estimator of the long-run
        variance of the adjusted loss differential.
    kernel : str
        The kernel of the HAC estimator, "bartlett" or "uniform".
    mspe_restricted : float
        The mean squared prediction error of ``forecast_restricted``.
    mspe_unrestricted : float
        The mean squared prediction error of ``forecast_unrestricted``.
    adjustment : float
        The mean squared difference between the two forecasts. The mean of
        the adjusted loss differential is
        ``mspe_restricted - (mspe_unrestricted - adjustment)``.

    Notes
    -----
    Unpacks as ``statistic, pvalue = result``. The other fields are only
    available through attribute access.
    """

    statistic: float
    pvalue: float
    lags: int
    kernel: str
    mspe_restricted: float
    mspe_unrestricted: float
    adjustment: float

    _iter_fields: ClassVar[tuple[str, ...]] = ("statistic", "pvalue")


def clark_west_test(
    y,
    forecast_restricted,
    forecast_unrestricted,
    *,
    lags=None,
    horizon=1,
    kernel="bartlett",
):
    """
    Clark-West test of equal predictive accuracy of nested models.

    .. versionadded:: 0.16.0

    Parameters
    ----------
    y : array_like
        The observed values of the forecast variable. The array is 1-D; a
        column with shape (nobs, 1) is also accepted.
    forecast_restricted : array_like
        The forecasts of ``y`` from the restricted model, for example the
        historical mean or a random walk. The array is 1-D; a column with
        shape (nobs, 1) is also accepted.
    forecast_unrestricted : array_like
        The forecasts of ``y`` from the unrestricted model, which nests the
        restricted model. The array is 1-D; a column with shape (nobs, 1) is
        also accepted.
    lags : int, optional
        The number of lags to include in the HAC variance estimator used for
        the adjusted loss differential. Must be non-negative if provided. If
        not provided, ``max(horizon - 1, ceil(nobs ** (1/3)))`` is used with
        the Bartlett kernel and ``horizon - 1`` with the uniform kernel, as
        in :func:`diebold_mariano_test`. Must be smaller than ``nobs``, and
        smaller than ``nobs - 1`` with the uniform kernel.
    horizon : int, optional
        The forecast horizon, used to form the default number of lags. Must
        be a positive integer. Must be smaller than ``nobs`` if ``lags`` is not
        provided, and is otherwise not used. Default is 1.
    kernel : {"bartlett", "uniform"}, optional
        The kernel of the HAC estimator. "bartlett" (the default) is the
        Newey-West estimator. "uniform" weights all autocovariances up to
        ``lags`` equally. See :func:`diebold_mariano_test`.

    Returns
    -------
    ClarkWestResult
        A result object containing the test statistic, its one-sided p-value
        and the mean squared prediction errors.

    Raises
    ------
    MissingDataError
        If the adjusted loss differential contains non-finite values.
    ValueError
        If ``horizon`` or ``lags`` is too large for the number of
        observations, if the adjusted loss differential is constant up to
        rounding error, for example when the two forecasts are identical, or
        if its estimated long-run variance is not positive, which can happen
        with the uniform kernel.

    See Also
    --------
    diebold_mariano_test
        Test of equal predictive accuracy of two forecasts.

    Notes
    -----
    If the restricted model is nested in the unrestricted model, the
    comparison of their mean squared prediction errors (MSPE), for example
    with :func:`diebold_mariano_test`, is biased against the unrestricted
    model. Under the null hypothesis the additional parameters of the
    unrestricted model are zero, but their estimation adds noise to its
    forecasts, so its MSPE is expected to be larger. Clark and West (2007)
    adjust the MSPE of the unrestricted model for this noise. With the
    forecast errors :math:`e_{1,t}` and :math:`e_{2,t}` and the forecasts
    :math:`\\hat{y}_{1,t}` and :math:`\\hat{y}_{2,t}` of the restricted and
    the unrestricted model, the test is based on the adjusted loss
    differential

    .. math::

        f_t = e_{1,t}^2 - \\left[e_{2,t}^2
        - (\\hat{y}_{1,t} - \\hat{y}_{2,t})^2\\right]
        = 2 e_{1,t} (\\hat{y}_{2,t} - \\hat{y}_{1,t}).

    The statistic is the t-statistic of the mean of :math:`f_t`, computed
    with a HAC estimate of its variance as in :func:`diebold_mariano_test`.
    The null hypothesis is equal predictive accuracy and the alternative is
    that the unrestricted model is more accurate, so the test is one-sided
    and rejects for large values of the statistic. Because of the
    adjustment, ``forecast_restricted`` and ``forecast_unrestricted`` are
    not interchangeable: swapping them does not only change the sign of the
    statistic.

    The statistic is not exactly normal under the null. Clark and West
    (2007) recommend the standard normal critical values 1.282 for a test
    at the 10% level and 1.645 at the 5% level, and find that these tests
    reject slightly less often than the nominal level. The p-value is
    computed from the standard normal distribution and is approximate.

    The forecasts must be out-of-sample, for example from rolling or
    recursive estimation, and ``y[t]`` is the observation that
    ``forecast_restricted[t]`` and ``forecast_unrestricted[t]`` predict.
    The errors of forecasts ``h > 1`` steps ahead are serially correlated,
    and Clark and West (2007) only state that an autocorrelation consistent
    standard error should be used. For one-step forecasts they use the
    least squares standard error, which corresponds to ``lags=0`` and not
    to the default number of lags. With ``lags=0`` the statistic is the
    least squares t-statistic of the mean of :math:`f_t` multiplied by
    :math:`\\sqrt{T / (T - 1)}`, since the HAC estimator divides by
    :math:`T`.

    .. deprecated:: 0.16.0

       Series `y`, `forecast_restricted` and `forecast_unrestricted` are
       paired by position, with a ``LabelMatchingWarning`` where matching
       them by label would change the result. After statsmodels 0.18 is
       released, the indexes of the forecasts are matched to the index of
       `y`, as they are now with the option ``future.match_labels`` (see
       :ref:`labelled_inputs`).

    References
    ----------
    .. [1] Clark, Todd E., and Kenneth D. West. "Approximately normal tests
       for equal predictive accuracy in nested models." Journal of
       Econometrics 138, no. 1 (2007): 291-311.

    Examples
    --------
    Compare the historical mean with a predictive regression on ``x``,
    where ``x[t]`` is known before ``y[t]`` is observed. Both forecasts use
    recursive estimation windows.

    >>> import numpy as np
    >>> from statsmodels.tsa.stattools import clark_west_test, diebold_mariano_test
    >>> rng = np.random.default_rng(0)
    >>> x = rng.standard_normal(400)
    >>> y = 0.05 * x + rng.standard_normal(400)
    >>> f_restricted, f_unrestricted = [], []
    >>> for t in range(200, 400):
    ...     f_restricted.append(y[:t].mean())
    ...     slope, intercept = np.polyfit(x[:t], y[:t], 1)
    ...     f_unrestricted.append(intercept + slope * x[t])
    >>> res = clark_west_test(y[200:], f_restricted, f_unrestricted)
    >>> print(f"{res.statistic:.3f}, {res.pvalue:.4f}")
    1.873, 0.0306

    The one-sided Diebold-Mariano test of the same forecasts does not adjust
    for the noise from the estimated slope and does not reject at the 5%
    level.

    >>> dm = diebold_mariano_test(
    ...     y[200:], f_restricted, f_unrestricted, alternative="larger"
    ... )
    >>> print(f"{dm.statistic:.3f}, {dm.pvalue:.4f}")
    1.251, 0.1056
    """
    forecast_restricted, forecast_unrestricted = _match_to_first(
        y,
        forecast_restricted,
        forecast_unrestricted,
        names=["y", "forecast_restricted", "forecast_unrestricted"],
        func="clark_west_test",
    ).arrays
    y = array_like(y, "y", ndim=1, dtype=float)
    forecast_restricted = array_like(
        forecast_restricted, "forecast_restricted", ndim=1, dtype=float
    )
    forecast_unrestricted = array_like(
        forecast_unrestricted, "forecast_unrestricted", ndim=1, dtype=float
    )
    lags = int_like(lags, "lags", optional=True)
    horizon = int_like(horizon, "horizon")
    kernel = string_like(kernel, "kernel", options=("bartlett", "uniform"))

    if horizon < 1:
        raise ValueError("horizon must be a positive integer.")
    if lags is not None and lags < 0:
        raise ValueError("lags must be a non-negative integer.")

    t = len(y)
    if forecast_restricted.shape[0] != t or forecast_unrestricted.shape[0] != t:
        raise ValueError(
            "y, forecast_restricted and forecast_unrestricted must all have "
            "equal length."
        )
    if horizon >= t and lags is None:
        raise ValueError(
            f"horizon ({horizon}) must be smaller than the number of "
            f"observations ({t})."
        )

    if lags is None:
        if kernel == "uniform":
            lags = horizon - 1
        else:
            lags = int(max(horizon - 1, np.ceil(t ** (1 / 3))))

    sq_err_restricted = (y - forecast_restricted) ** 2
    sq_err_unrestricted = (y - forecast_unrestricted) ** 2
    sq_diff = (forecast_restricted - forecast_unrestricted) ** 2
    adj_loss_diff = sq_err_restricted - (sq_err_unrestricted - sq_diff)

    statistic = _hac_mean_tstat(
        adj_loss_diff, lags, kernel, "adjusted loss differential"
    )
    pvalue = float(stats.norm.sf(statistic))

    return ClarkWestResult(
        statistic,
        pvalue,
        lags,
        kernel,
        float(np.mean(sq_err_restricted)),
        float(np.mean(sq_err_unrestricted)),
        float(np.mean(sq_diff)),
    )


def has_missing(data):
    """
    Returns True if `data` contains missing entries, otherwise False

    Parameters
    ----------
    data : array_like
        The data to check for missing entries.

    Returns
    -------
    bool
        True if data contains missing entries, otherwise False.
    """
    return np.isnan(np.sum(data))


@dataclass(frozen=True, slots=True, repr=False)
class KPSSResult(LimitedIterationMixin[float]):
    """
    Result of :func:`kpss`.

    Parameters
    ----------
    statistic : float
        The KPSS test statistic.
    pvalue : float
        The p-value of the test. The p-value is interpolated from Table 1
        in Kwiatkowski et al. (1992), and a boundary point is returned if
        the test statistic is outside the table of critical values, that
        is, if the p-value is outside the interval (0.01, 0.1).
    lags : int
        The truncation lag parameter.
    critical_values : dict of str to float
        The critical values at 10%, 5%, 2.5% and 1%. Based on Kwiatkowski
        et al. (1992).
    resstore : ResultsStore or None
        An instance of a dummy class with results attached as attributes,
        if ``store`` was True, otherwise None.

    Notes
    -----
    Unpacks as ``statistic, pvalue = result``. Other values are only
    available through attribute access.
    """

    statistic: float
    pvalue: float
    lags: int
    critical_values: dict[str, float]
    resstore: ResultsStore | None

    _iter_fields: ClassVar[tuple[str, ...]] = ("statistic", "pvalue")

    def __repr__(self) -> str:
        return f"""\
{self.__class__.__name__}
KPSS Statistic: {self.statistic:0.5f}
P-value: {self.pvalue:0.5f}
Lags: {self.lags}
Critical Values: {self.critical_values}
"""


@_returns_python_scalars
def kpss(
    x,
    regression: Literal["c", "ct"] = "c",
    nlags: Literal["auto", "legacy"] | int = "auto",
    store: bool = False,
    *,
    result_object: bool | None = None,
) -> (
        tuple[float, float, int, dict[str, float]]
        | tuple[float, float, dict[str, float], ResultsStore]
        | KPSSResult
):
    """
    Kwiatkowski-Phillips-Schmidt-Shin test for stationarity

    Computes the Kwiatkowski-Phillips-Schmidt-Shin (KPSS) test for the null
    hypothesis that x is level or trend stationary.

    Parameters
    ----------
    x : array_like, 1d
        The data series to test. A column with shape (nobs, 1) is also
        accepted.

        .. versionchanged:: 0.16.0

           A column with shape (nobs, 1) now gives the same result as the
           1-D series with regression="c", as it did with "ct".
    regression : {"c", "ct"}, optional
        The null hypothesis for the KPSS test.

        * "c" : The data is stationary around a constant (default).
        * "ct" : The data is stationary around a trend.
    nlags : {"auto", "legacy"} or int, optional
        Indicates the number of lags to be used. If "auto" (default), lags
        is calculated using the data-dependent method of Hobijn et al. (1998).
        See also Andrews (1991), Newey & West (1994), and Schwert (1989). If
        set to "legacy", uses ceil(12 * (n / 100) ** (1 / 4)), as outlined in
        Schwert (1989), and at most n - 1.
    store : bool, optional
        If True, then a result instance is returned additionally to
        the KPSS statistic (default is False).
    result_object : bool, optional
        Flag indicating whether to return the results as a ``KPSSResult``
        instead of a plain tuple. If ``None`` (the default), the
        current tuple-returning behavior is used and a ``FutureWarning`` is
        issued.

        .. deprecated:: 0.15.0

            In release 0.17.0 or after July 2027, whichever is later, the
            default will change to always return a ``KPSSResult``. Set
            ``result_object=True`` to opt in now, or
            ``result_object=False`` to silence the warning and keep the
            current return type.

    Returns
    -------
    KPSSResult
        If ``result_object=True``, a result object with fields ``statistic``,
        ``pvalue``, ``lags``, ``critical_values``, and ``resstore``
        (``resstore`` is ``None`` when not computed). See
        :class:`~statsmodels.tsa.stattools.KPSSResult`.

    Otherwise (the deprecated default), a plain tuple made up of:

    statistic : float
        The KPSS test statistic.
    pvalue : float
        The p-value of the test. The p-value is interpolated from
        Table 1 in Kwiatkowski et al. (1992), and a boundary point
        is returned if the test statistic is outside the table of
        critical values, that is, if the p-value is outside the
        interval (0.01, 0.1).
    lags : int
        The truncation lag parameter. Only returned when ``store=False``;
        when ``store=True`` the lag is instead available as
        ``resstore.lags``.
    crit : dict
        The critical values at 10%, 5%, 2.5% and 1%. Based on
        Kwiatkowski et al. (1992).
    resstore : instance of ResultsStore
        Only returned when ``store=True`` (and, in that case, in place of
        ``lags``). An instance of a dummy class with results attached as
        attributes.

    Notes
    -----
    To estimate sigma^2 the Newey-West estimator is used. If lags is "legacy",
    the truncation lag parameter is set to ceil(12 * (n / 100) ** (1 / 4)),
    as outlined in Schwert (1989). The p-values are interpolated from
    Table 1 of Kwiatkowski et al. (1992). If the computed statistic is
    outside the table of critical values, then a warning message is
    generated.

    Missing values are not handled.

    See the notebook `Stationarity and detrending (ADF/KPSS)
    <../examples/notebooks/generated/stationarity_detrending_adf_kpss.html>`__
    for an overview.

    References
    ----------
    .. [1] Andrews, D.W.K. (1991). Heteroskedasticity and autocorrelation
       consistent covariance matrix estimation. Econometrica, 59: 817-858.

    .. [2] Hobijn, B., Frances, B.H., & Ooms, M. (2004). Generalizations of the
       KPSS-test for stationarity. Statistica Neerlandica, 52: 483-502.

    .. [3] Kwiatkowski, D., Phillips, P.C.B., Schmidt, P., & Shin, Y. (1992).
       Testing the null hypothesis of stationarity against the alternative of a
       unit root. Journal of Econometrics, 54: 159-178.

    .. [4] Newey, W.K., & West, K.D. (1994). Automatic lag selection in
       covariance matrix estimation. Review of Economic Studies, 61: 631-653.

    .. [5] Schwert, G. W. (1989). Tests for unit roots: A Monte Carlo
       investigation. Journal of Business and Economic Statistics, 7 (2):
       147-159.
    """
    x = array_like(x, "x", ndim=1)
    regression = string_like(regression, "regression", options=("c", "ct"))
    store = bool_like(store, "store")
    result_object = bool_like(result_object, "result_object", optional=True)

    if not np.isfinite(x).all():
        # without this, a NaN crashed deep inside the lag computation with
        # "cannot convert float NaN to integer"
        raise MissingDataError("`x` must contain only finite values, NaNs or infs found.")

    nobs = x.shape[0]
    hypo = regression

    if x.max() == x.min():
        # the residual variance is zero, so the statistic is undefined
        raise ValueError("Invalid input, x is constant")

    if hypo == "ct":
        # p. 162 Kwiatkowski et al. (1992): y_t = beta * t + r_t + e_t,
        # where beta is the trend, r_t a random walk and e_t a stationary
        # error term.
        resids = OLS(x, add_constant(np.arange(1, nobs + 1))).fit().resid
        crit = [0.119, 0.146, 0.176, 0.216]
    else:  # hypo == "c"
        # special case of the model above, where beta = 0 (so the null
        # hypothesis is that the data is stationary around r_0).
        resids = x - x.mean()
        crit = [0.347, 0.463, 0.574, 0.739]

    if nlags is None:
        raise ValueError(
            "None is not a valid value for nlags. nlags must be an integer, 'auto' "
            "or 'legacy'."
        )
    if isinstance(nlags, str):
        nlags = string_like(nlags, "nlags", options=("auto", "legacy"))
    if nlags == "legacy":
        nlags = int(np.ceil(12.0 * np.power(nobs / 100.0, 1 / 4.0)))
        nlags = min(nlags, nobs - 1)
    elif nlags == "auto":
        # autolag method of Hobijn et al. (1998)
        nlags = _kpss_autolag(resids, nobs)
        nlags = min(nlags, nobs - 1)
    else:
        nlags = int_like(nlags, "nlags", optional=False, bool_deprecated="numpy")

        if nlags < 0:
            raise ValueError(f"nlags must be non-negative, got {nlags}")
        if nlags >= nobs:
            raise ValueError(
                f"lags ({nlags}) must be < number of observations ({nobs})"
            )

    pvals = [0.10, 0.05, 0.025, 0.01]

    eta = np.sum(resids.cumsum() ** 2) / (nobs**2)  # eq. 11, p. 165
    s_hat = _sigma_est_kpss(resids, nobs, nlags)

    kpss_stat = eta / s_hat
    p_value = np.interp(kpss_stat, crit, pvals)

    warn_msg = (
        "The test statistic is outside of the range of p-values available in the "
        "look-up table. The actual p-value is {direction} than the p-value returned."
    )

    if p_value == pvals[-1]:
        warnings.warn(
            warn_msg.format(direction="smaller"),
            InterpolationWarning,
            stacklevel=_stacklevel_outside_statsmodels(),
        )
    elif p_value == pvals[0]:
        warnings.warn(
            warn_msg.format(direction="greater"),
            InterpolationWarning,
            stacklevel=_stacklevel_outside_statsmodels(),
        )

    crit_dict = {"10%": crit[0], "5%": crit[1], "2.5%": crit[2], "1%": crit[3]}

    if store:
        rstore = ResultsStore()
        rstore.lags = nlags
        rstore.nobs = nobs

        stationary_type = "level" if hypo == "c" else "trend"
        rstore.H0 = f"The series is {stationary_type} stationary"
        rstore.HA = f"The series is not {stationary_type} stationary"
    else:
        rstore = None

    if result_object is None:
        warnings.warn(
            "kpss currently returns a plain tuple whose length and layout "
            "depends on the store argument (and which silently drops "
            "`lags` when store=True). In release 0.17 or after July 2027, "
            "whichever is later, the default behavior will switch to "
            "always returning a KPSSResult. Set "
            "result_object=True to switch now, or result_object=False "
            "to keep the current behavior and silence this warning.",
            FutureWarning,
            stacklevel=_stacklevel_outside_statsmodels(),
        )
    if result_object:
        return KPSSResult(kpss_stat, p_value, nlags, crit_dict, rstore)
    if store:
        return kpss_stat, p_value, crit_dict, rstore
    else:
        return kpss_stat, p_value, nlags, crit_dict


def _sigma_est_kpss(resids, nobs, lags):
    """
    Computes equation 10, p. 164 of Kwiatkowski et al. (1992)

    This is the consistent estimator for the variance.

    Parameters
    ----------
    resids : ndarray
        The residuals from the regression used to compute the test.
    nobs : int
        The number of observations.
    lags : int
        The number of lags to use in the covariance estimate.

    Returns
    -------
    float
        The estimated variance.
    """
    s_hat = np.sum(resids**2)
    for i in range(1, lags + 1):
        resids_prod = np.dot(resids[i:], resids[: nobs - i])
        s_hat += 2 * resids_prod * (1.0 - (i / (lags + 1.0)))
    return s_hat / nobs


def _kpss_autolag(resids, nobs):
    """
    Computes the number of lags for covariance matrix estimation in KPSS test

    Uses method of Hobijn et al (1998). See also Andrews (1991), Newey &
    West (1994), and Schwert (1989). Assumes Bartlett / Newey-West kernel.

    Parameters
    ----------
    resids : ndarray
        The residuals from the regression used to compute the test.
    nobs : int
        The number of observations.

    Returns
    -------
    int
        The number of lags to use in covariance matrix estimation.
    """
    covlags = int(np.power(nobs, 2.0 / 9.0))
    s0 = np.sum(resids**2) / nobs
    s1 = 0
    for i in range(1, covlags + 1):
        resids_prod = np.dot(resids[i:], resids[: nobs - i])
        resids_prod /= nobs / 2.0
        s0 += resids_prod
        s1 += i * resids_prod
    s_hat = s1 / s0
    pwr = 1.0 / 3.0
    gamma_hat = 1.1447 * np.power(s_hat * s_hat, pwr)
    autolags = int(gamma_hat * np.power(nobs, pwr))
    return autolags


@dataclass(frozen=True, slots=True, repr=False)
class RURResult(LimitedIterationMixin[float]):
    """
    Result of :func:`range_unit_root_test` when ``result_object=True``.

    Parameters
    ----------
    statistic : float
        The RUR test statistic.
    pvalue : float
        The p-value of the test. The p-value is the smallest probability
        level in Table 1 of Aparicio et al. (2006) whose critical value is
        larger than the statistic. The boundary value 0.01 is returned if the
        statistic is below the 1% critical value, and 0.95 if it is at or
        above the 95% critical value, that is, if the actual p-value is
        outside the interval (0.01, 0.95).
    critical_values : dict of str to float
        The critical values at 10%, 5%, 2.5% and 1%. Based on Aparicio et
        al. (2006).
    resstore : ResultsStore or None
        An instance of a dummy class with results attached as attributes,
        if ``store`` was True, otherwise None.

    Notes
    -----
    Unpacks as ``statistic, pvalue = result``. Other values are only
    accessible using attributes.
    """

    statistic: float
    pvalue: float
    critical_values: dict[str, float]
    resstore: ResultsStore | None

    _iter_fields: ClassVar[tuple[str, ...]] = ("statistic", "pvalue")

    def __repr__(self) -> str:
        return f"""\
{self.__class__.__name__}
RUR Statistic: {self.statistic:0.5f}
P-value: {self.pvalue:0.5f}
Critical Values: {self.critical_values}
"""


@_returns_python_scalars
def range_unit_root_test(x, store=False, *, result_object: bool | None = None):
    """
    Range unit-root test for stationarity

    Computes the Range Unit-Root (RUR) test for the null
    hypothesis that x has a unit root, i.e. is not stationary. The null is
    rejected for small values of the statistic.

    Parameters
    ----------
    x : array_like, 1d
        The data series to test. A column with shape (nobs, 1) is also
        accepted.

        .. versionchanged:: 0.16.0

           A column with shape (nobs, 1) now gives the same result as the
           1-D series.
    store : bool, optional
        If True, then a result instance is returned additionally to
        the RUR statistic (default is False).
    result_object : bool, optional
        Flag indicating whether to return the results as a
        ``RURResult`` instead of a plain tuple. The legacy tuple (whose
        length depends on `store`) is returned by default and a
        ``FutureWarning`` is issued.

        .. deprecated:: 0.15.0

            In release 0.17.0 or after July 2027, whichever is later, the
            default will change to always return a
            ``RURResult``. Set ``result_object=True`` to opt
            in now, or ``result_object=False`` to silence the warning and
            keep the current return type.

    Returns
    -------
    RURResult
        If ``result_object=True``, a result object with fields
        ``statistic``, ``pvalue``, ``critical_values``, and ``resstore``
        (``resstore`` is ``None`` when not computed). See
        :class:`~statsmodels.tsa.stattools.RURResult`.

    Otherwise (the deprecated default), a plain tuple whose length depends
    on `store`, made up of a subset of:

    statistic : float
        The RUR test statistic.
    pvalue : float
        The p-value of the test. The p-value is the smallest probability
        level in Table 1 of Aparicio et al. (2006) whose critical value is
        larger than the statistic. The boundary value 0.01 is returned if the
        statistic is below the 1% critical value, and 0.95 if it is at or
        above the 95% critical value, that is, if the actual p-value is
        outside the interval (0.01, 0.95).
    crit : dict
        The critical values at 10%, 5%, 2.5% and 1%. Based on
        Aparicio et al. (2006).
    resstore : (optional) instance of ResultsStore
        An instance of a dummy class with results attached as attributes.

    Notes
    -----
    The critical values are interpolated in the number of observations from
    Table 1 of Aparicio et al. (2006). The p-value is the smallest tabulated
    probability level whose critical value is larger than the statistic. If
    the computed statistic is below the 1% critical value or at or above the
    95% critical value, then an ``InterpolationWarning`` is issued. In the
    first case the actual p-value is smaller than the reported 0.01 and in
    the second it is larger than the reported 0.95.

    .. versionchanged:: 0.16.0

       The null hypothesis is documented correctly: the null is that `x` has
       a unit root, and it is rejected for small values of the statistic. The
       ``InterpolationWarning`` previously reported the opposite direction,
       and was raised when the p-value was 0.95 or 0.01 rather than when the
       statistic was outside of the tabulated critical values. It is now
       raised when the statistic is below the 1% critical value (the actual
       p-value is smaller) or at or above the 95% critical value (the actual
       p-value is larger).

    Missing values are not handled.

    References
    ----------
    .. [1] Aparicio, F., Escribano A., Sipols, A.E. (2006). Range Unit-Root (RUR)
        tests: robust against nonlinearities, error distributions, structural breaks
        and outliers. Journal of Time Series Analysis, 27 (4): 545-576.
    """
    x = array_like(x, "x", ndim=1)
    store = bool_like(store, "store")
    result_object = bool_like(result_object, "result_object", optional=True)

    nobs = x.shape[0]

    # Table from [1] has been replicated using 200,000 samples
    # Critical values for new n_obs values have been identified
    pvals = [0.01, 0.025, 0.05, 0.10, 0.90, 0.95]
    n = np.array([25, 50, 100, 150, 200, 250, 500, 1000, 2000, 3000, 4000, 5000])
    crit = np.array(
        [
            [0.6626, 0.8126, 0.9192, 1.0712, 2.4863, 2.7312],
            [0.7977, 0.9274, 1.0478, 1.1964, 2.6821, 2.9613],
            [0.9070, 1.0243, 1.1412, 1.2888, 2.8317, 3.1393],
            [0.9543, 1.0768, 1.1869, 1.3294, 2.8915, 3.2049],
            [0.9833, 1.0984, 1.2101, 1.3494, 2.9308, 3.2482],
            [0.9982, 1.1137, 1.2242, 1.3632, 2.9571, 3.2842],
            [1.0494, 1.1643, 1.2712, 1.4076, 3.0207, 3.3584],
            [1.0846, 1.1959, 1.2988, 1.4344, 3.0653, 3.4073],
            [1.1121, 1.2200, 1.3230, 1.4556, 3.0948, 3.4439],
            [1.1204, 1.2295, 1.3303, 1.4656, 3.1054, 3.4632],
            [1.1309, 1.2347, 1.3378, 1.4693, 3.1165, 3.4717],
            [1.1377, 1.2402, 1.3408, 1.4729, 3.1252, 3.4807],
        ]
    )

    # Interpolation for nobs
    inter_crit = np.zeros((1, crit.shape[1]))
    for i in range(crit.shape[1]):
        f = interp1d(n, crit[:, i])
        inter_crit[0, i] = f(nobs)

    # Calculate RUR stat
    xs = pd.Series(x)
    exp_max = xs.expanding(1).max().shift(1)
    exp_min = xs.expanding(1).min().shift(1)
    count = (xs > exp_max).sum() + (xs < exp_min).sum()

    rur_stat = count / np.sqrt(len(x))

    k = len(pvals) - 1
    for i in range(len(pvals) - 1, -1, -1):
        if rur_stat < inter_crit[0, i]:
            k = i
        else:
            break

    p_value = pvals[k]

    warn_msg = """\
The test statistic is outside of the range of p-values available in the
look-up table. The actual p-value is {direction} than the p-value returned.
"""
    # the null is rejected for small statistics, so a statistic below the
    # table has a smaller p-value than reported and one above it a larger one
    direction = ""
    if rur_stat < inter_crit[0, 0]:
        direction = "smaller"
    elif rur_stat >= inter_crit[0, -1]:
        direction = "larger"

    if direction:
        warnings.warn(
            warn_msg.format(direction=direction),
            InterpolationWarning,
            stacklevel=_stacklevel_outside_statsmodels(),
        )

    crit_dict = {
        "10%": float(inter_crit[0, 3]),
        "5%": float(inter_crit[0, 2]),
        "2.5%": float(inter_crit[0, 1]),
        "1%": float(inter_crit[0, 0]),
    }

    if store:
        rstore = ResultsStore()
        rstore.nobs = nobs

        rstore.H0 = "The series is not stationary"
        rstore.HA = "The series is stationary"
    else:
        rstore = None

    if result_object is None:
        warnings.warn(
            "range_unit_root_test currently returns a plain tuple whose "
            "length depends on the store argument. In release 0.17 or "
            "after July 2027, whichever is later, the default behavior "
            "will switch to always returning a RURResult. "
            "Set result_object=True to switch now, or "
            "result_object=False to keep the current behavior and "
            "silence this warning.",
            FutureWarning,
            stacklevel=_stacklevel_outside_statsmodels(),
        )
    if result_object:
        return RURResult(rur_stat, p_value, crit_dict, rstore)
    if store:
        return rur_stat, p_value, crit_dict, rstore
    return rur_stat, p_value, crit_dict


class ZivotAndrewsUnitRoot:
    """Class wrapper for Zivot-Andrews structural-break unit-root test"""

    def __init__(self):
        """
        Critical values for the three different models specified for the
        Zivot-Andrews unit-root test.

        Notes
        -----
        The p-values are generated through Monte Carlo simulation using
        20,000,000 replications, 2000 data points, the default trim of 0.15
        and no lags. See
        arch/unitroot/critical_values/simulation/zivot_andrews_critical_values_simulation.py
        in the arch package, https://github.com/bashtage/arch.

        .. versionchanged:: 0.16.0

           The tables were replaced, which changes the p-values and critical
           values. The "t" table was wrong at and below 1%, where the 1%
           critical value was -5.03 instead of -4.90, and the "c" and "ct"
           tables were wrong far in the lower tail.
        """
        self._za_critical_values = {}
        # constant-only model
        self._c = (
            (0.001, -6.81302),
            (0.010, -6.36974),
            (0.020, -6.22974),
            (0.050, -6.03360),
            (0.100, -5.87505),
            (0.200, -5.71088),
            (0.300, -5.61108),
            (0.400, -5.53857),
            (0.500, -5.48106),
            (0.600, -5.43343),
            (0.700, -5.39228),
            (0.800, -5.35641),
            (0.900, -5.32415),
            (1.000, -5.29457),
            (2.500, -5.02631),
            (5.000, -4.80116),
            (7.500, -4.65721),
            (10.000, -4.54787),
            (12.500, -4.45858),
            (15.000, -4.38141),
            (17.500, -4.31306),
            (20.000, -4.25151),
            (22.500, -4.19460),
            (25.000, -4.14173),
            (27.500, -4.09186),
            (30.000, -4.04457),
            (32.500, -3.99918),
            (35.000, -3.95554),
            (37.500, -3.91326),
            (40.000, -3.87205),
            (42.500, -3.83172),
            (45.000, -3.79201),
            (47.500, -3.75275),
            (50.000, -3.71378),
            (52.500, -3.67498),
            (55.000, -3.63623),
            (57.500, -3.59719),
            (60.000, -3.55790),
            (65.000, -3.47731),
            (70.000, -3.39255),
            (75.000, -3.30105),
            (80.000, -3.19872),
            (85.000, -3.07813),
            (90.000, -2.92272),
            (92.500, -2.81948),
            (95.000, -2.68065),
            (96.000, -2.60671),
            (97.000, -2.51370),
            (98.000, -2.38617),
            (99.000, -2.17599),
            (99.900, -1.54491),
        )
        self._za_critical_values["c"] = np.asarray(self._c)
        # trend-only model
        self._t = (
            (0.001, -6.49604),
            (0.010, -6.02305),
            (0.020, -5.87373),
            (0.050, -5.66866),
            (0.100, -5.50547),
            (0.200, -5.33419),
            (0.300, -5.22915),
            (0.400, -5.15343),
            (0.500, -5.09337),
            (0.600, -5.04328),
            (0.700, -4.99977),
            (0.800, -4.96124),
            (0.900, -4.92749),
            (1.000, -4.89725),
            (2.500, -4.61564),
            (5.000, -4.37812),
            (7.500, -4.22597),
            (10.000, -4.11040),
            (12.500, -4.01532),
            (15.000, -3.93345),
            (17.500, -3.86099),
            (20.000, -3.79520),
            (22.500, -3.73478),
            (25.000, -3.67855),
            (27.500, -3.62550),
            (30.000, -3.57528),
            (32.500, -3.52712),
            (35.000, -3.48077),
            (37.500, -3.43595),
            (40.000, -3.39218),
            (42.500, -3.34947),
            (45.000, -3.30758),
            (47.500, -3.26637),
            (50.000, -3.22554),
            (52.500, -3.18492),
            (55.000, -3.14446),
            (57.500, -3.10402),
            (60.000, -3.06332),
            (65.000, -2.98081),
            (70.000, -2.89518),
            (75.000, -2.80450),
            (80.000, -2.70572),
            (85.000, -2.59384),
            (90.000, -2.45785),
            (92.500, -2.37328),
            (95.000, -2.26701),
            (96.000, -2.21413),
            (97.000, -2.15032),
            (98.000, -2.06811),
            (99.000, -1.94454),
            (99.900, -1.62477),
        )
        self._za_critical_values["t"] = np.asarray(self._t)
        # constant + trend model
        self._ct = (
            (0.001, -7.12460),
            (0.010, -6.66627),
            (0.020, -6.52526),
            (0.050, -6.32813),
            (0.100, -6.17167),
            (0.200, -6.00836),
            (0.300, -5.90865),
            (0.400, -5.83631),
            (0.500, -5.77854),
            (0.600, -5.73107),
            (0.700, -5.69053),
            (0.800, -5.65431),
            (0.900, -5.62228),
            (1.000, -5.59333),
            (2.500, -5.32563),
            (5.000, -5.10012),
            (7.500, -4.95599),
            (10.000, -4.84664),
            (12.500, -4.75707),
            (15.000, -4.67972),
            (17.500, -4.61114),
            (20.000, -4.54917),
            (22.500, -4.49200),
            (25.000, -4.43887),
            (27.500, -4.38881),
            (30.000, -4.34127),
            (32.500, -4.29560),
            (35.000, -4.25184),
            (37.500, -4.20951),
            (40.000, -4.16804),
            (42.500, -4.12755),
            (45.000, -4.08777),
            (47.500, -4.04864),
            (50.000, -4.00986),
            (52.500, -3.97128),
            (55.000, -3.93271),
            (57.500, -3.89407),
            (60.000, -3.85517),
            (65.000, -3.77597),
            (70.000, -3.69358),
            (75.000, -3.60562),
            (80.000, -3.50884),
            (85.000, -3.39743),
            (90.000, -3.25911),
            (92.500, -3.17110),
            (95.000, -3.05715),
            (96.000, -2.99858),
            (97.000, -2.92639),
            (98.000, -2.83054),
            (99.000, -2.67804),
            (99.900, -2.23700),
        )
        self._za_critical_values["ct"] = np.asarray(self._ct)

    def _za_crit(self, stat, model="c"):
        """
        Linear interpolation for Zivot-Andrews p-values and critical values

        Parameters
        ----------
        statistic : float
            The ZA test statistic
        model : {"c","t","ct"}, optional
            The model used when computing the ZA statistic. "c" is default.

        Returns
        -------
        pvalue : float
            The interpolated p-value
        cvdict : dict
            Critical values for the test statistic at the 1%, 5%, and 10%
            levels

        Notes
        -----
        The p-values are linear interpolated from the quantiles of the
        simulated ZA test statistic distribution
        """
        table = self._za_critical_values[model]
        pcnts = table[:, 0]
        stats = table[:, 1]
        # ZA cv table contains quantiles multiplied by 100
        pvalue = np.interp(stat, stats, pcnts) / 100.0
        cv = [1.0, 5.0, 10.0]
        crit_value = np.interp(cv, pcnts, stats).tolist()
        cvdict = {
            "1%": crit_value[0],
            "5%": crit_value[1],
            "10%": crit_value[2],
        }
        return pvalue, cvdict

    def _quick_ols(self, endog, exog):
        """
        Minimal implementation of LS estimator for internal use

        Parameters
        ----------
        endog : ndarray
            The dependent variable.
        exog : ndarray
            The independent variables.

        Returns
        -------
        ndarray
            The t-statistics of the estimated coefficients.
        """
        xpxi = np.linalg.inv(exog.T.dot(exog))
        xpy = exog.T.dot(endog)
        nobs, k_exog = exog.shape
        b = xpxi.dot(xpy)
        e = endog - exog.dot(b)
        sigma2 = e.T.dot(e) / (nobs - k_exog)
        return b / np.sqrt(np.diag(sigma2 * xpxi))

    def _format_regression_data(self, series, nobs, const, trend, cols, lags):
        """
        Create the endog/exog data for the auxiliary regressions
        from the original (standardized) series under test.

        Parameters
        ----------
        series : ndarray
            The standardized series under test.
        nobs : int
            The number of observations in series.
        const : float
            The normalized constant term value to use in exog.
        trend : ndarray
            The normalized trend values to use in exog.
        cols : int
            The number of non-lag columns in exog.
        lags : int
            The number of lagged difference terms to include in exog.

        Returns
        -------
        endog : ndarray
            The standardized first difference of series.
        exog : ndarray
            The regressor matrix for the auxiliary regression.
        """
        # first-diff y and standardize for numerical stability
        endog = np.diff(series, axis=0)
        endog /= np.sqrt(endog.T.dot(endog))
        series = series / np.sqrt(series.T.dot(series))
        # reserve exog space
        exog = np.zeros((endog[lags:].shape[0], cols + lags))
        exog[:, 0] = const
        # lagged y and dy
        exog[:, cols - 1] = series[lags : (nobs - 1)]
        exog[:, cols:] = lagmat(endog, lags, trim="none")[lags : exog.shape[0] + lags]
        return endog, exog

    def _update_regression_exog(
        self, exog, regression, period, nobs, const, trend, cols, lags
    ):
        """
        Update the exog array for the next regression

        Parameters
        ----------
        exog : ndarray
            The regressor matrix to update in place.
        regression : {"c", "t", "ct"}
            The trend order to include in the regression.
        period : int
            The candidate break period.
        nobs : int
            The number of observations in series.
        const : float
            The normalized constant term value to use in exog.
        trend : ndarray
            The normalized trend values to use in exog.
        cols : int
            The number of non-lag columns in exog.
        lags : int
            The number of lagged difference terms included in exog.

        Returns
        -------
        ndarray
            The updated regressor matrix.
        """
        cutoff = period - (lags + 1)
        if regression != "t":
            exog[:cutoff, 1] = 0
            exog[cutoff:, 1] = const
            exog[:, 2] = trend[(lags + 2) : (nobs + 1)]
            if regression == "ct":
                exog[:cutoff, 3] = 0
                exog[cutoff:, 3] = trend[1 : (nobs - period + 1)]
        else:
            exog[:, 1] = trend[(lags + 2) : (nobs + 1)]
            exog[: (cutoff - 1), 2] = 0
            exog[(cutoff - 1) :, 2] = trend[0 : (nobs - period + 1)]
        return exog

    def _break_tvalues(
        self, endog, exog, regression, periods, nobs, const, trend, cols, lags
    ):
        """
        t-statistics of the lagged level for all candidate break periods

        Parameters
        ----------
        endog : ndarray
            The dependent variable of the auxiliary regressions.
        exog : ndarray
            The regressor matrix from ``_format_regression_data``. Only the
            lagged level and the lagged differences are used.
        regression : {"c", "t", "ct"}
            The trend order to include in the regression.
        periods : ndarray
            The candidate break periods, increasing integers.
        nobs : int
            The number of observations in series.
        const : float
            The normalized constant term value to use in exog.
        trend : ndarray
            The normalized trend values to use in exog.
        cols : int
            The number of non-lag columns in exog.
        lags : int
            The number of lagged difference terms included in exog.

        Returns
        -------
        ndarray or None
            The t-statistic of the lagged level in the regression of each
            period. None if the data are not finite, the regressors of a
            period are close to singular or a regression fits almost
            perfectly. The regressions are then fit one period at a time.

        Notes
        -----
        The regressors of every period are ``X = [const, trend, lagged
        differences, lagged level]`` and the break dummies ``D``, which are
        zero before the first affected row ``f``: the level shift
        ``1(i >= f)`` ("c"), the trend shift ``(i - f + 1) 1(i >= f)`` ("t")
        or both ("ct"). They span the same space as the dummies that
        ``_update_regression_exog`` sets, so the t-statistic of the level is
        the same.

        ``nested_lag_ols`` gives ``[X, endog] = QR``. The cross products
        ``[X, endog]' D`` are sums over the rows from ``f`` on, which reverse
        cumulative sums give for all periods at once, and ``C = Q' D``
        solves ``R' C = [X, endog]' D``. Let ``C_a`` and ``C_b`` be the rows
        of ``C`` for the regressors other than the level and for
        ``[level, endog]``, and ``R_b`` the corresponding block of ``R``. The
        Schur complement ``S = D' D - C_a' C_a`` is the cross product of the
        part of ``D`` orthogonal to the other regressors. By the
        Frisch-Waugh-Lovell theorem, the cross product of the level and endog
        after partialling out the other regressors and ``D`` is

            G = R_b' R_b - W' S^{-1} W,  W = C_b' R_b,

        and the t-statistic of the level follows from ``G``. This costs
        O(nobs k^2) for ``k`` regressors, instead of O(nobs^2 k^2) for one
        fit per period.
        """
        nreg = exog.shape[0]
        nper = periods.shape[0]
        k_fixed = lags + 2
        ndummy = 2 if regression == "ct" else 1
        # The first row of each regression where the dummies are not zero
        first = periods - (lags + 1)
        if regression == "t":
            first = first - 1
        if (
            nper == 0
            or nreg <= k_fixed + ndummy + 1
            or first[0] < 0
            or first[-1] >= nreg
        ):
            # No residual degrees of freedom, or a dummy that is zero or
            # wraps around the start of the sample
            return None
        fixed = np.empty((nreg, k_fixed))
        fixed[:, 0] = const
        fixed[:, 1] = trend[(lags + 2) : (nobs + 1)]
        fixed[:, 2:] = exog[:, cols:]
        level = exog[:, cols - 1 : cols]
        # Ill-conditioned problems are left to the per-period loop. The cross
        # product inverse of _quick_ols loses about cond(exog)**2 * eps, so
        # the cutoff is sqrt(eps) rather than the k * eps of the other
        # callers. The same constant bounds the cancellation in S and G
        # below (the Schur diagonal, the pivot, the level and the ssr), so
        # the accepted designs give t-values good to about 1e-8 rather than
        # 1e-12.
        tol = np.sqrt(np.finfo(float).eps)
        res = nested_lag_ols(endog, level, fixed, rcond=tol)
        if res is None:
            return None
        r = res.r

        # r belongs to the data after nested_lag_ols subtracts res.offset (the
        # means of the level and endog, as fixed has a constant column), so
        # the cross products below use the same columns. The shift adds
        # multiples of the constant, which changes no t-statistic.
        data = np.column_stack([fixed, level, endog]) - res.offset
        # tail[f] is the sum of the rows f, f + 1, ... of data, the cross
        # product with the level shift. The sum of tail[f:] is the cross
        # product with the trend shift.
        tail = np.cumsum(data[::-1], axis=0)[::-1]
        length = (nreg - first).astype(float)
        ncols = data.shape[1]
        xd = np.empty((ncols, nper, ndummy))
        dd = np.empty((nper, ndummy, ndummy))
        if regression != "t":
            xd[:, :, 0] = tail[first].T
            dd[:, 0, 0] = length
        if regression != "c":
            xd[:, :, -1] = np.cumsum(tail[::-1], axis=0)[::-1][first].T
            dd[:, -1, -1] = length * (length + 1) * (2 * length + 1) / 6
        if regression == "ct":
            dd[:, 0, 1] = dd[:, 1, 0] = length * (length + 1) / 2

        c = solve_triangular(r, xd.reshape(ncols, -1), trans="T")
        c = c.reshape(ncols, nper, ndummy).transpose(1, 0, 2)
        c_a = c[:, :k_fixed]
        s = dd - c_a.transpose(0, 2, 1) @ c_a
        # The dummies must not be (almost) in the span of the regressors
        # before them. The squared diagonal of chol(s) is s[0, 0] and
        # s[1, 1] - s[0, 1] ** 2 / s[0, 0].
        full_rank = s[:, 0, 0] > tol * dd[:, 0, 0]
        if ndummy == 2:
            with np.errstate(divide="ignore", invalid="ignore"):
                pivot = s[:, 1, 1] - s[:, 0, 1] ** 2 / s[:, 0, 0]
            full_rank &= pivot > tol * dd[:, 1, 1]
        if not np.all(full_rank):
            return None
        chol = np.linalg.cholesky(s)
        r_b = r[k_fixed:, k_fixed:]
        v = np.linalg.solve(chol, c[:, k_fixed:].transpose(0, 2, 1) @ r_b)
        g = r_b.T @ r_b - v.transpose(0, 2, 1) @ v
        g_level = g[:, 0, 0]
        with np.errstate(divide="ignore", invalid="ignore"):
            r_level_endog = g[:, 0, 1] / np.sqrt(g_level)
        ssr = g[:, 1, 1] - r_level_endog**2
        # Nor may the level, or endog (an almost perfect fit)
        if not (
            np.all(g_level > tol * r_b[0, 0] ** 2)
            and np.all(ssr > tol * r_b[1, 1] ** 2)
        ):
            return None
        df_resid = nreg - (k_fixed + ndummy + 1)
        return r_level_endog / np.sqrt(ssr / df_resid)

    @_returns_python_scalars
    def run(self, x, trim=0.15, maxlag=None, regression="c", autolag="AIC"):
        """
        Zivot-Andrews structural-break unit-root test

        The Zivot-Andrews test tests for a unit root in a univariate process
        in the presence of serial correlation and a single structural break.

        Parameters
        ----------
        x : array_like
            The data series to test.
        trim : float, optional
            The percentage of series at begin/end to exclude from break-period
            calculation in range [0, 0.333] (default=0.15).
        maxlag : int, optional
            The maximum lag which is included in test. If None, the default
            of ``adfuller`` with ``regression="ct"`` is used,
            ceil(12 * (nobs / 100) ** (1 / 4)) (Schwert, 1989), or
            nobs // 2 - 3 if that is smaller. It is the largest lag of the
            lag search, or the number of lags if autolag is None. Use 0 for
            a test without lagged differences.

            .. versionchanged:: 0.16.0

               With autolag=None, the default is the same as with a lag
               search. It was int(12 * (nobs / 100) ** (1 / 4)), which is
               one lag fewer for most nobs, and was not capped.
        regression : {"c","t","ct"}, optional
            Constant and trend order to include in regression.

            * "c" : constant only (default).
            * "t" : trend only.
            * "ct" : constant and trend.
        autolag : {"AIC", "BIC", "t-stat", None}, optional
            The method to select the lag length when using automatic selection.

            * if None, then maxlag lags are used,
            * if "AIC" (default) or "BIC", then the number of lags is chosen
              to minimize the corresponding information criterion,
            * "t-stat" based choice of maxlag.  Starts with maxlag and drops a
              lag until the t-statistic on the last lag length is significant
              using a 5%-sized test.

        Returns
        -------
        statistic : float
            The test statistic.
        pvalue : float
            The pvalue based on MC-derived critical values.
        cvdict : dict
            The critical values for the test statistic at the 1%, 5%, and 10%
            levels.
        baselag : int
            The number of lags used for period regressions.
        bpidx : int
            The index of x of the last observation before the endogenously
            calculated break, for all three models.

            .. versionchanged:: 0.16.0

               With ``regression="t"``, ``bpidx`` is the last observation
               before the break, as with "c" and "ct". It used to be the
               observation after it, one larger. The statistic is unchanged.

        Notes
        -----
        H0 = unit root with a single structural break

        The p-values and critical values are quantiles of simulated test
        statistics with 2000 observations, ``trim=0.15`` and no lags.

        .. versionchanged:: 0.16.0

           The simulated quantiles were replaced. The p-values and critical
           values change, mostly with ``regression="t"`` in the lower tail,
           where the 1% critical value is -4.90 and was -5.03, and with "c" in
           the middle of the distribution.

        Algorithm follows Baum (2004/2015) approximation to original
        Zivot-Andrews method. Rather than performing an autolag regression at
        each candidate break period (as per the original paper), a single
        autolag regression is run up-front on the base model (constant + trend
        with no dummies) to determine the best lag length. This lag length is
        then used for all subsequent break-period regressions. This results in
        significant run time reduction but also slightly more pessimistic test
        statistics than the original Zivot-Andrews method, although no attempt
        has been made to characterize the size/power trade-off.

        A candidate break is skipped if its dummies are collinear with the
        constant and the trend over the rows of the regression, which start
        at observation ``baselag + 1``, since it then has no test statistic.
        A level shift needs at least one row before the break and one after
        it, and a trend shift two rows before it (and, next to a level
        shift, two after it). So the last observation before the break, the
        returned ``bpidx``, is at least ``baselag + 1`` ("c") or
        ``baselag + 2`` ("t" and "ct"), and at most ``nobs - 2`` ("c" and
        "t") or ``nobs - 3`` ("ct"). A ValueError is raised if no candidate
        break is left. Within these bounds, ``bpidx`` is between ``trimcnt``
        and ``nobs - trimcnt - 1`` for all three models, where
        ``trimcnt = int(trim * nobs)``.

        .. versionchanged:: 0.16.0

           These break periods are skipped. They used to give a NaN or
           meaningless statistic, or raise, when the number of lags was not
           smaller than the number of trimmed observations, or with
           ``trim=0``. With ``regression="t"``, the trimmed candidate breaks
           are the same as for "c" and "ct"; they used to be one observation
           earlier, so the statistic and break can differ when the minimum
           is at the edge of the trimmed range.

        References
        ----------
        .. [1] Baum, C.F. (2004). "ZANDREWS: Stata module to calculate
           Zivot-Andrews unit root test in presence of structural break,"
           Statistical Software Components S437301, Boston College Department
           of Economics, revised 2015.

        .. [2] Schwert, G.W. (1989). Tests for unit roots: A Monte Carlo
           investigation. Journal of Business & Economic Statistics, 7:
           147-159.

        .. [3] Zivot, E., and Andrews, D.W.K. (1992). Further evidence on the
           great crash, the oil-price shock, and the unit-root hypothesis.
           Journal of Business & Economic Studies, 10: 251-270.
        """
        x = array_like(x, "x", dtype=np.double, ndim=1)
        trim = float_like(trim, "trim")
        maxlag = int_like(maxlag, "maxlag", optional=True, bool_deprecated="numpy")
        regression = string_like(regression, "regression", options=("c", "t", "ct"))
        autolag = string_like(
            autolag, "autolag", options=("aic", "bic", "t-stat"), optional=True
        )
        if trim < 0 or trim > (1.0 / 3.0):
            raise ValueError("trim value must be a float in range [0, 1/3)")
        if maxlag is not None and maxlag < 0:
            raise ValueError("maxlag must be a non-negative integer")
        nobs = x.shape[0]
        if autolag:
            adf_res = adfuller(
                x,
                maxlag=maxlag,
                regression="ct",
                autolag=autolag,
                result_object=False,
            )
            baselags = adf_res[2]
        elif maxlag is not None:
            baselags = maxlag
        else:
            # the largest lag of the lag search above
            baselags = _adf_default_maxlag(nobs, "ct")
        trimcnt = int(nobs * trim)
        start_period = trimcnt
        end_period = nobs - trimcnt
        # The regressions start at period baselags + 1. For a break period
        # whose dummies are zero, constant or a linear trend over those rows,
        # the dummies are collinear with the constant and the trend, so the
        # period has no t-statistic and is skipped. The level shift needs a
        # zero and a nonzero row, the trend shift two zero rows and, next to
        # the level shift ("ct"), two nonzero rows. The shifts of period p
        # start at observation p for "c" and "ct" but at p - 1 for "t" (see
        # _update_regression_exog), so the first valid period of "t" is one
        # larger than that of "ct" although both need two zero rows.
        if regression == "c":
            first_valid, last_valid = baselags + 2, nobs - 1
        elif regression == "t":
            first_valid, last_valid = baselags + 4, nobs
        else:
            first_valid, last_valid = baselags + 3, nobs - 2
        # The break of period p is after observation p - 1 for "c" and "ct"
        # but after p - 2 for "t", so the trimmed periods of "t" are shifted
        # by one to give all three models the same candidate breaks
        shift = int(regression == "t")
        periods = np.arange(
            max(start_period + 1 + shift, first_valid),
            min(end_period + shift, last_valid) + 1,
        )
        if periods.shape[0] == 0:
            raise ValueError(
                f"No break period is left: with {baselags} lags and trim={trim}, "
                "the break dummies of every candidate period are collinear with "
                "the constant and the trend. Use fewer lags or a smaller trim."
            )
        if regression == "ct":
            basecols = 5
        else:
            basecols = 4
        # normalize constant and trend terms for stability
        c_const = 1 / np.sqrt(nobs)
        t_const = np.arange(1.0, nobs + 2)
        t_const *= np.sqrt(3) / nobs ** (3 / 2)
        # format the auxiliary regression data
        endog, exog = self._format_regression_data(
            x, nobs, c_const, t_const, basecols, baselags
        )
        stats = np.full(end_period + 2, np.inf)
        tvalues = self._break_tvalues(
            endog[baselags:],
            exog,
            regression,
            periods,
            nobs,
            c_const,
            t_const,
            basecols,
            baselags,
        )
        if tvalues is not None:
            stats[periods] = tvalues
        else:
            # iterate through the time periods
            for bp in periods:
                # update intercept dummy / trend / trend dummy
                exog = self._update_regression_exog(
                    exog,
                    regression,
                    bp,
                    nobs,
                    c_const,
                    t_const,
                    basecols,
                    baselags,
                )
                # check exog rank on first iteration
                if bp == periods[0]:
                    o = OLS(endog[baselags:], exog, hasconst=1).fit()
                    if o.df_model < exog.shape[1] - 1:
                        raise ValueError(
                            "ZA: auxiliary exog matrix is not full rank.\n"
                            f"  cols (exc intercept) = {exog.shape[1] - 1}"
                            f"  rank = {o.df_model}"
                        )
                    stats[bp] = o.tvalues[basecols - 1]
                else:
                    stats[bp] = self._quick_ols(endog[baselags:], exog)[basecols - 1]
        # return best seen. bpidx is the last observation before the break,
        # where the dummies are still zero: p - 1 for "c" and "ct", but
        # p - 2 for "t", whose trend shift starts at p - 1.
        zastat = np.min(stats)
        bpidx = np.argmin(stats) - (2 if regression == "t" else 1)
        crit = self._za_crit(zastat, regression)
        pval = crit[0]
        cvdict = crit[1]
        return zastat, pval, cvdict, baselags, bpidx

    def __call__(self, x, trim=0.15, maxlag=None, regression="c", autolag="AIC"):
        return self.run(
            x, trim=trim, maxlag=maxlag, regression=regression, autolag=autolag
        )


zivot_andrews = ZivotAndrewsUnitRoot()
zivot_andrews.__doc__ = zivot_andrews.run.__doc__
