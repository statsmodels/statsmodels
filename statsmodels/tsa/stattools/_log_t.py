"""Log t test of convergence in a panel"""

from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar

import numpy as np
from scipy import stats

from statsmodels.regression.linear_model import OLS
from statsmodels.stats.base import LimitedIterationMixin
from statsmodels.stats.sandwich_covariance import S_hac_simple
from statsmodels.tools._validation import array_like, float_like
from statsmodels.tools.sm_exceptions import MissingDataError
from statsmodels.tools.tools import add_constant

# the AR(1) regression of the bandwidth has a constant and a slope, and needs
# at least one degree of freedom
_MIN_NOBS = 4


@dataclass(frozen=True, slots=True)
class LogTResult(LimitedIterationMixin[float]):
    """
    Result of :func:`log_t_test`.

    .. versionadded:: 0.16.0

    Parameters
    ----------
    statistic : float
        The t-statistic of the slope of the log t regression.
    pvalue : float
        The one-sided p-value against the alternative that the slope is
        negative, from the standard normal distribution.
    slope : float
        The estimated slope, twice the estimated speed of convergence.
    bse : float
        The HAC standard error of the slope.
    bandwidth : float
        The bandwidth of the Quadratic Spectral kernel.
    nobs : int
        The number of periods used in the regression.

    Notes
    -----
    Unpacks as ``statistic, pvalue = result``. The other fields are only
    available through attribute access.
    """

    statistic: float
    pvalue: float
    slope: float
    bse: float
    bandwidth: float
    nobs: int

    _iter_fields: ClassVar[tuple[str, ...]] = ("statistic", "pvalue")


def _weights_qs(z):
    """Quadratic Spectral kernel, by its Taylor series near 0"""
    small = z < 0.1
    s = np.where(small, 1.0, z)
    return np.where(
        small,
        1 - z**2 / 10 + z**4 / 280 - z**6 / 15120,
        3 / s**2 * (np.sin(s) / s - np.cos(s)),
    )


def _long_run_variance_qs(resid):
    """
    Long-run variance with the Quadratic Spectral kernel of Andrews (1991)

    The bandwidth is the automatic one of Andrews (1991) for an AR(1).

    Parameters
    ----------
    resid : ndarray
        The residuals, 1-D.

    Returns
    -------
    lrvar : float
        The long-run variance.
    bandwidth : float
        The bandwidth.
    """
    nobs = resid.shape[0]
    rho = OLS(resid[1:], add_constant(resid[:-1])).fit().params[1]
    alpha = 4 * rho**2 / (1 - rho) ** 4
    bandwidth = 1.3221 * (alpha * nobs) ** 0.2

    lrvar = (
        S_hac_simple(
            resid,
            nobs - 1,
            weights_func=lambda nlags: _weights_qs(
                6 * np.pi * np.arange(nlags + 1) / (5 * bandwidth)
            ),
        )
        / nobs
    )
    return float(lrvar[0, 0]), float(bandwidth)


def log_t_test(x, *, trim=0.3):
    """
    Phillips-Sul log t test of convergence in a panel.

    .. versionadded:: 0.16.0

    Parameters
    ----------
    x : array_like
        The panel, with periods in rows and units, for example countries, in
        columns. It must be balanced. The common practice is to use the trend
        of the logarithm of the variable, for example from
        :func:`~statsmodels.tsa.filters.hp_filter.hpfilter`.
    trim : float, optional
        The fraction of the first periods that the regression leaves out,
        between 0 and 1. The number of periods is rounded down, and must be at
        least 1. Default is 0.3, as recommended by Phillips and Sul (2007).

    Returns
    -------
    LogTResult
        A result object containing the test statistic, its one-sided p-value,
        the slope and its standard error.

    Raises
    ------
    MissingDataError
        If ``x`` contains non-finite values.
    ValueError
        If ``x`` has fewer than two units, if the average of the units is not
        positive in every period, if all units are equal in some period, if
        ``trim`` leaves out no period, or if it leaves fewer than 4.

    See Also
    --------
    statsmodels.tsa.filters.hp_filter.hpfilter
        Hodrick-Prescott filter, to extract the trend.

    Notes
    -----
    The null hypothesis is that all units converge, and the test rejects for
    large negative values of the statistic, for example below -1.65 at the 5%
    level.

    For unit :math:`i` in period :math:`t`, the relative transition path and
    its cross-sectional variance are

    .. math::

        h_{it} = \\frac{x_{it}}{N^{-1} \\sum_{j=1}^N x_{jt}}, \\qquad
        H_t = N^{-1} \\sum_{i=1}^N (h_{it} - 1)^2.

    The statistic is the t-statistic of :math:`b` in the regression

    .. math::

        \\log(H_1 / H_t) - 2 \\log(\\log t) = a + b \\log t + u_t,
        \\qquad t = [rT] + 1, \\ldots, T,

    where :math:`r` is ``trim``. Under the null :math:`b = 2 \\alpha \\geq 0`,
    where :math:`\\alpha` is the speed of convergence. The standard error of
    :math:`b` is

    .. math::

        \\left[\\hat{\\omega}^2 \\Big/
        \\sum_t (\\log t - \\overline{\\log t})^2\\right]^{1/2},

    where :math:`\\hat{\\omega}^2` is a HAC estimate of the long-run variance
    of :math:`u_t`. Phillips and Sul (2007) do not require a particular
    kernel. This function uses the Quadratic Spectral kernel with the
    automatic bandwidth of Andrews (1991).

    The residuals are often very persistent, because ``x`` is smooth, and then
    the statistic is sensitive to the estimate of the long-run variance. Other
    software can use a different one and give a different statistic for the
    same slope.

    A rejection does not mean that no units converge. Some groups of units can
    still converge among themselves.

    References
    ----------
    .. [1] Phillips, Peter C. B., and Donggyu Sul. "Transition modeling and
       econometric convergence tests." Econometrica 75, no. 6 (2007):
       1771-1855.

    .. [2] Phillips, Peter C. B., and Donggyu Sul. "Economic transition and
       growth." Journal of Applied Econometrics 24, no. 7 (2009): 1153-1185.

    .. [3] Andrews, Donald W. K. "Heteroskedasticity and autocorrelation
       consistent covariance matrix estimation." Econometrica 59, no. 3
       (1991): 817-858.

    Examples
    --------
    Test whether the market values of the firms in the Grunfeld data converge.

    >>> from statsmodels.datasets import grunfeld
    >>> from statsmodels.tsa.stattools import log_t_test
    >>> data = grunfeld.load_pandas().data
    >>> value = data.pivot(index="year", columns="firm", values="value")
    >>> res = log_t_test(value)
    >>> print(f"{res.slope:.3f}, {res.statistic:.2f}, {res.pvalue:.4f}")
    -0.634, -11.70, 0.0000

    The statistic is below -1.65, so convergence is rejected at the 5% level.
    """
    x = array_like(x, "x", ndim=2, dtype=float, allow_complex=False)
    trim = float_like(trim, "trim")
    if not 0 < trim < 1:
        raise ValueError(f"trim must be between 0 and 1, got {trim}")
    if not np.isfinite(x).all():
        raise MissingDataError("x must contain only finite values, NaNs or infs found.")
    nperiods, nunits = x.shape
    if nunits < 2:
        raise ValueError("x must have at least two units (columns)")
    # the tolerance keeps, for example, 0.29 * 100 at 29
    first = int(np.floor(trim * nperiods + 1e-8))
    nobs = nperiods - first
    if first < 1 or nobs < _MIN_NOBS:
        raise ValueError(
            f"trim={trim} leaves out {first} of the {nperiods} periods. It must "
            f"leave out at least 1 and keep at least {_MIN_NOBS}"
        )
    mean = x.mean(axis=1)
    if not (mean > 0).all():
        raise ValueError("the average of the units must be positive in every period")
    if (x.max(axis=1) == x.min(axis=1)).any():
        raise ValueError("all units are equal in at least one period")

    variation = ((x / mean[:, None] - 1) ** 2).mean(axis=1)
    log_t = np.log(np.arange(first + 1, nperiods + 1))
    endog = np.log(variation[0] / variation[first:]) - 2 * np.log(log_t)
    res = OLS(endog, add_constant(log_t)).fit()

    lrvar, bandwidth = _long_run_variance_qs(res.resid)
    slope = float(res.params[1])
    bse = float(np.sqrt(lrvar / ((log_t - log_t.mean()) ** 2).sum()))
    statistic = slope / bse
    return LogTResult(
        statistic=statistic,
        pvalue=float(stats.norm.cdf(statistic)),
        slope=slope,
        bse=bse,
        bandwidth=bandwidth,
        nobs=nobs,
    )
