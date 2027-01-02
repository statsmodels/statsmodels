"""
Created on Sun Sep 25 21:23:38 2011

Author: Josef Perktold and Scipy developers
License : BSD-3
"""
import warnings

import numpy as np
from scipy import stats

from statsmodels.tools._decorators import _returns_python_scalars
from statsmodels.tools._validation import array_like, bool_like, int_like


@_returns_python_scalars
def anderson_statistic(x, dist="norm", fit=True, params=(), axis=0):
    """
    Calculate the Anderson-Darling a2 statistic

    Parameters
    ----------
    x : array_like
        The data to test.
    dist : {'norm', callable}, optional
        The assumed distribution under the null of test statistic.
    fit : bool, optional
        If True, then the distribution parameters are estimated.
        Currently only for 1d data x, except in case dist='norm'. A
        distribution of scipy is fit with ``dist.fit``, which also estimates
        loc. With ``stats.expon`` loc is then the smallest observation and the
        statistic is infinite; use ``fit=False`` and ``params=(0, x.mean())``
        for an exponential distribution that starts at 0.
    params : tuple, optional
        The optional distribution parameters if fit is False.
    axis : int, optional
        If dist is 'norm' or fit is False, then data can be an n-dimensional
        and axis specifies the axis of a variable.

    Returns
    -------
    float or ndarray
        The Anderson-Darling statistic.

    Notes
    -----
    The logarithms of the cdf and of the survival function are computed with
    the ``logcdf`` and ``logsf`` methods of the distribution, if it has them.
    Otherwise they are computed from ``cdf``, and the statistic is infinite if
    ``cdf`` rounds to 0 or 1 at one of the observations.

    .. versionchanged:: 0.16.0

       The statistic is finite for observations far in the upper tail, for
       example more than 8.3 standard deviations above the mean with
       ``dist="norm"``. It was infinite and the p-value of `normal_ad` was 0.
    """
    x = array_like(x, "x", mindim=None)
    fit = bool_like(fit, "fit")
    axis = int_like(axis, "axis", bool_deprecated="numpy")
    y = np.sort(x, axis=axis)
    nobs = y.shape[axis]
    if fit:
        if dist == "norm":
            xbar = np.expand_dims(np.mean(x, axis=axis), axis)
            s = np.expand_dims(np.std(x, ddof=1, axis=axis), axis)
            y = (y - xbar) / s
            dist, params = stats.norm, ()
        elif callable(dist):
            params = dist.fit(x)
        else:
            raise ValueError("dist must be 'norm' or a Callable")
    elif not callable(dist):
        raise ValueError("if fit is false, then dist must be callable")

    i = np.arange(1, nobs + 1)
    sl1 = [None] * x.ndim
    sl1[axis] = slice(None)
    sl1 = tuple(sl1)
    sl2 = [slice(None)] * x.ndim
    sl2[axis] = slice(None, None, -1)
    sl2 = tuple(sl2)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="divide by zero encountered in log")
        # log(1 - cdf) is -inf where the cdf rounds to 1, logsf is not
        if hasattr(dist, "logcdf") and hasattr(dist, "logsf"):
            logcdf = dist.logcdf(y, *params)
            logsf = dist.logsf(y, *params)
        else:
            z = dist.cdf(y, *params)
            logcdf, logsf = np.log(z), np.log1p(-z)
        ad_values = (2 * i[sl1] - 1.0) / nobs * (logcdf + logsf[sl2])
        s = np.sum(ad_values, axis=axis)
    a2 = -nobs - s
    return a2


@_returns_python_scalars
def normal_ad(x, axis=0):
    """
    Anderson-Darling test for normal distribution unknown mean and variance

    Parameters
    ----------
    x : array_like
        The data array.

        .. versionchanged:: 0.16.0

           A list or a tuple is accepted. It used to raise an AttributeError.
    axis : int, optional
        The axis to perform the test along.

    Returns
    -------
    ad2 : float or ndarray
        Anderson Darling test statistic.
    pval : float or ndarray
        The pvalue for hypothesis that the data comes from a normal
        distribution with unknown mean and variance.

        .. versionchanged:: 0.16.0

           The pvalue of a statistic above 13 (after the small sample
           adjustment) is 0 also for an n-dimensional x, where it was
           computed from a formula that exceeds 1 for statistics above
           about 300. A nan statistic has a nan pvalue also for 1-d x, where
           it was 0.

    See Also
    --------
    statsmodels.stats.diagnostic.anderson_statistic
        The Anderson-Darling a2 statistic.
    statsmodels.stats.diagnostic.kstest_fit
        Kolmogorov-Smirnov test with estimated parameters for Normal or
        Exponential distributions.
    """
    x = array_like(x, "x", mindim=None)
    ad2 = anderson_statistic(x, dist="norm", fit=True, axis=axis)
    n = x.shape[axis]

    ad2a = ad2 * (1 + 0.75 / n + 2.25 / n ** 2)

    if np.size(ad2a) == 1:
        if (ad2a >= 0.00 and ad2a < 0.200):
            pval = 1 - np.exp(-13.436 + 101.14 * ad2a - 223.73 * ad2a ** 2)
        elif ad2a < 0.340:
            pval = 1 - np.exp(-8.318 + 42.796 * ad2a - 59.938 * ad2a ** 2)
        elif ad2a < 0.600:
            pval = np.exp(0.9177 - 4.279 * ad2a - 1.38 * ad2a ** 2)
        elif ad2a <= 13:
            pval = np.exp(1.2937 - 5.709 * ad2a + 0.0186 * ad2a ** 2)
        elif ad2a > 13:
            pval = 0.0  # is < 4.9542108058458799e-31
        else:
            # nan statistic, for example from nan in x
            pval = np.nan

    else:
        bounds = np.array([0.0, 0.200, 0.340, 0.600])

        def pval0(ad2a):
            return np.nan * np.ones_like(ad2a)

        def pval1(ad2a):
            return 1 - np.exp(-13.436 + 101.14 * ad2a - 223.73 * ad2a ** 2)

        def pval2(ad2a):
            return 1 - np.exp(-8.318 + 42.796 * ad2a - 59.938 * ad2a ** 2)

        def pval3(ad2a):
            return np.exp(0.9177 - 4.279 * ad2a - 1.38 * ad2a ** 2)

        def pval4(ad2a):
            return np.exp(1.2937 - 5.709 * ad2a + 0.0186 * ad2a ** 2)

        pvalli = [pval0, pval1, pval2, pval3, pval4]

        idx = np.searchsorted(bounds, ad2a, side="right")
        # the last formula increases again above 153 and is only used up to
        # 13, larger statistics have a pvalue below 4.95e-31 that is set to 0
        idx[ad2a > 13] = 5
        pval = np.nan * np.ones_like(ad2a)
        for i in range(5):
            mask = (idx == i)
            pval[mask] = pvalli[i](ad2a[mask])
        pval[idx == 5] = 0.0

    return ad2, pval
