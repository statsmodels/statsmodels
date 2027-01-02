"""
Helper functions for conversion between moments

Contains:

* conversion between central and non-central moments, skew, kurtosis and
  cumulants
* cov2corr : convert covariance matrix to correlation matrix


Author: Josef Perktold
License: BSD-3

"""

from typing import NamedTuple

import numpy as np
from scipy.special import comb

from statsmodels.tools._decorators import _returns_python_scalars
from statsmodels.tools._validation import array_like, bool_like


def _convert_from_multidim(x, totype=list):
    if len(x.shape) < 2:
        return totype(x)
    return x.T


@_returns_python_scalars
def mc2mnc(mc):
    """
    Convert central to non-central moments, uses recursive formula

    Optionally adjusts first moment to return mean.

    Parameters
    ----------
    mc : array_like
        Central moments, with the first element equal to the mean.

        A 2-d array has one set of values in each column. The result then
        is an array with one row for each column of `mc`.

    Returns
    -------
    mnc : ndarray or list
        Non-central moments.
    """
    x = array_like(mc, "mc", dtype=None, mindim=0)

    def _local_counts(mc):
        mean = mc[0]
        mc = [1, *list(mc)]  # add zero moment = 1
        mc[1] = 0  # define central mean as zero for formula
        mnc = [1, mean]  # zero and first raw moments
        for nn, _ in enumerate(mc[2:]):
            n = nn + 2
            mnc.append(0)
            for k in range(n + 1):
                mnc[n] += comb(n, k, exact=True) * mc[k] * mean ** (n - k)
        return mnc[1:]

    res = np.apply_along_axis(_local_counts, 0, x)
    # for backward compatibility convert 1-dim output to list/tuple
    return _convert_from_multidim(res)


@_returns_python_scalars
def mnc2mc(mnc, wmean=True):
    """
    Convert non-central to central moments, uses recursive formula

    Optionally adjusts first moment to return mean.

    Parameters
    ----------
    mnc : array_like
        Non-central moments, with the first element equal to the mean.

        A 2-d array has one set of values in each column. The result then
        is an array with one row for each column of `mnc`.
    wmean : bool, optional
        If True (default), the first returned moment is the mean instead
        of zero.

    Returns
    -------
    mu : ndarray or list
        Central moments.
    """
    X = array_like(mnc, "mnc", dtype=None, mindim=0)

    def _local_counts(mnc):
        mean = mnc[0]
        mnc = [1, *list(mnc)]  # add zero moment = 1
        mu = []
        for n, _ in enumerate(mnc):
            mu.append(0)
            for k in range(n + 1):
                sgn_comb = (-1) ** (n - k) * comb(n, k, exact=True)
                mu[n] += sgn_comb * mnc[k] * mean ** (n - k)
        if wmean:
            mu[1] = mean
        return mu[1:]

    res = np.apply_along_axis(_local_counts, 0, X)
    # for backward compatibility convert 1-dim output to list/tuple
    return _convert_from_multidim(res)


@_returns_python_scalars
def cum2mc(kappa):
    """
    Convert cumulants to central moments

    Recursive formula produces as many central moments as cumulants.

    Parameters
    ----------
    kappa : array_like
        Cumulants.

        A 2-d array has one set of values in each column. The result then
        is an array with one row for each column of `kappa`.

    Returns
    -------
    mc : ndarray or list
        Central moments.

    References
    ----------
    Kenneth Lange: Numerical Analysis for Statisticians, page 40
    """
    X = array_like(kappa, "kappa", dtype=None, mindim=0)

    def _local_counts(kappa):
        mc = [1, 0.0]  # _kappa[0]]  # insert 0-moment and mean
        kappa0 = kappa[0]
        kappa = [1, *list(kappa)]
        for nn, _ in enumerate(kappa[2:]):
            n = nn + 2
            mc.append(0)
            for k in range(n - 1):
                mc[n] += comb(n - 1, k, exact=True) * kappa[n - k] * mc[k]
        mc[1] = kappa0  # insert mean as first moments by convention
        return mc[1:]

    res = np.apply_along_axis(_local_counts, 0, X)
    # for backward compatibility convert 1-dim output to list/tuple
    return _convert_from_multidim(res)


@_returns_python_scalars
def mnc2cum(mnc):
    """
    Convert non-central moments to cumulants

    Recursive formula produces as many cumulants as moments.

    Parameters
    ----------
    mnc : array_like
        Non-central moments.

        A 2-d array has one set of values in each column. The result then
        is an array with one row for each column of `mnc`.

    Returns
    -------
    kappa : ndarray or list
        Cumulants.

    References
    ----------
    https://en.wikipedia.org/wiki/Cumulant#Cumulants_and_moments
    """
    X = array_like(mnc, "mnc", dtype=None, mindim=0)

    def _local_counts(mnc):
        mnc = [1, *list(mnc)]
        kappa = [1]
        for nn, m in enumerate(mnc[1:]):
            n = nn + 1
            kappa.append(m)
            for k in range(1, n):
                num_ways = comb(n - 1, k - 1, exact=True)
                kappa[n] -= num_ways * kappa[k] * mnc[n - k]
        return kappa[1:]

    res = np.apply_along_axis(_local_counts, 0, X)
    # for backward compatibility convert 1-dim output to list/tuple
    return _convert_from_multidim(res)


@_returns_python_scalars
def mc2cum(mc):
    """
    Convert central moments to cumulants

    Just chained because there is still a test case for it.

    Parameters
    ----------
    mc : array_like
        Central moments.

    Returns
    -------
    kappa : ndarray or list
        Cumulants.
    """
    first_step = mc2mnc(mc)
    if isinstance(first_step, np.ndarray):
        first_step = first_step.T
    return mnc2cum(first_step)
    # return np.apply_along_axis(lambda x: mnc2cum(mc2mnc(x)), 0, mc)


@_returns_python_scalars
def mvsk2mc(args):
    """
    Convert mean, variance, skew, kurtosis to central moments

    Parameters
    ----------
    args : array_like
        Sequence containing the mean, variance, skew, and kurtosis, in
        that order.

        A 2-d array has one set of values in each column. The result then
        is an array with one row for each column of `args`.

    Returns
    -------
    mc : tuple or ndarray
        Central moments (mean, variance, 3rd and 4th central moments).
    """
    X = array_like(args, "args", dtype=None, mindim=0)

    def _local_counts(args):
        mu, sig2, sk, kur = args
        cnt = [None] * 4
        cnt[0] = mu
        cnt[1] = sig2
        cnt[2] = sk * sig2**1.5
        cnt[3] = (kur + 3.0) * sig2**2.0
        return tuple(cnt)

    res = np.apply_along_axis(_local_counts, 0, X)
    # for backward compatibility convert 1-dim output to list/tuple
    return _convert_from_multidim(res, tuple)


@_returns_python_scalars
def mvsk2mnc(args):
    """
    Convert mean, variance, skew, kurtosis to non-central moments

    Parameters
    ----------
    args : array_like
        Sequence containing the mean, variance, skew, and kurtosis, in
        that order.

        A 2-d array has one set of values in each column. The result then
        is an array with one row for each column of `args`.

    Returns
    -------
    mnc : tuple or ndarray
        Non-central moments.
    """
    X = array_like(args, "args", dtype=None, mindim=0)

    def _local_counts(args):
        mc, mc2, skew, kurt = args
        mnc = mc
        mnc2 = mc2 + mc * mc
        mc3 = skew * (mc2**1.5)  # 3rd central moment
        mnc3 = mc3 + 3 * mc * mc2 + mc**3  # 3rd non-central moment
        mc4 = (kurt + 3.0) * (mc2**2.0)  # 4th central moment
        mnc4 = mc4 + 4 * mc * mc3 + 6 * mc * mc * mc2 + mc**4
        return (mnc, mnc2, mnc3, mnc4)

    res = np.apply_along_axis(_local_counts, 0, X)
    # for backward compatibility convert 1-dim output to list/tuple
    return _convert_from_multidim(res, tuple)


@_returns_python_scalars
def mc2mvsk(args):
    """
    Convert central moments to mean, variance, skew, kurtosis

    Parameters
    ----------
    args : array_like
        Sequence containing the central moments (mean, variance, 3rd and
        4th central moments), in that order.

        A 2-d array has one set of values in each column. The result then
        is an array with one row for each column of `args`.

    Returns
    -------
    res : tuple or ndarray
        Mean, variance, skew, and kurtosis.
    """
    X = array_like(args, "args", dtype=None, mindim=0)

    def _local_counts(args):
        mc, mc2, mc3, mc4 = args
        skew = np.divide(mc3, mc2**1.5)
        kurt = np.divide(mc4, mc2**2.0) - 3.0
        return (mc, mc2, skew, kurt)

    res = np.apply_along_axis(_local_counts, 0, X)
    # for backward compatibility convert 1-dim output to list/tuple
    return _convert_from_multidim(res, tuple)


@_returns_python_scalars
def mnc2mvsk(args):
    """
    Convert non-central moments to mean, variance, skew, kurtosis

    Parameters
    ----------
    args : array_like
        Sequence containing the non-central moments, in order.

        A 2-d array has one set of values in each column. The result then
        is an array with one row for each column of `args`.

    Returns
    -------
    res : tuple or ndarray
        Mean, variance, skew, and kurtosis.
    """
    X = array_like(args, "args", dtype=None, mindim=0)

    def _local_counts(args):
        # convert four non-central moments to central moments
        mnc, mnc2, mnc3, mnc4 = args
        mc = mnc
        mc2 = mnc2 - mnc * mnc
        mc3 = mnc3 - (3 * mc * mc2 + mc**3)  # 3rd central moment
        mc4 = mnc4 - (4 * mc * mc3 + 6 * mc * mc * mc2 + mc**4)
        return mc2mvsk((mc, mc2, mc3, mc4))

    res = np.apply_along_axis(_local_counts, 0, X)
    # for backward compatibility convert 1-dim output to list/tuple
    return _convert_from_multidim(res, tuple)


class Cov2CorrResult(NamedTuple):
    """
    Result of :func:`cov2corr` when the standard deviations are returned.

    Parameters
    ----------
    corr : ndarray
        Correlation matrix.
    std : ndarray
        Standard deviation taken from the diagonal of the covariance
        matrix.
    """

    corr: np.ndarray
    std: np.ndarray


def cov2corr(cov, return_std=False, *, result_object: bool | None = None):
    """
    Convert covariance matrix to correlation matrix

    Parameters
    ----------
    cov : array_like, 2d
        Covariance matrix, see Notes.
    return_std : bool, optional
        If this is true then the standard deviation is also returned.
        By default only the correlation matrix is returned.
    result_object : bool, optional
        Flag controlling whether a ``Cov2CorrResult`` NamedTuple is
        returned. When ``return_std=True`` a ``Cov2CorrResult`` is always
        returned; it holds the same two elements as the legacy tuple, so it
        unpacks and indexes identically. When ``return_std=False`` a bare
        correlation matrix is returned unless ``result_object=True``, which
        yields a ``Cov2CorrResult`` carrying the standard deviations too.

    Returns
    -------
    Cov2CorrResult or ndarray
        When ``return_std=True`` (or ``result_object=True``), a NamedTuple
        with fields:

        corr : ndarray
            Correlation matrix.
        std : ndarray
            Standard deviation from the diagonal of cov.

        ``Cov2CorrResult`` has the same length and contents as the plain
        ``(corr, std_)`` tuple it replaces, so it unpacks and indexes
        identically. See
        :class:`~statsmodels.stats.moment_helpers.Cov2CorrResult`.

        When ``return_std=False`` and ``result_object`` is not True, a bare
        correlation matrix is returned instead.

    Notes
    -----
    .. versionchanged:: 0.16.0

       Integer and boolean `cov` is converted to double. The standard deviations of int8
       and uint8 covariances were computed in half precision.

       A masked array or another subclass of ndarray, such as ``np.matrix``, is
       converted to an ndarray, so a mask is ignored and the correlation matrix is an
       ndarray.

       Complex ``cov`` with a nonzero imaginary part is deprecated and gives a
       ``FutureWarning``. It will raise a ``TypeError`` after statsmodels 0.18 is
       released.
    """
    result_object = bool_like(result_object, "result_object", optional=True)
    cov = array_like(cov, "cov", dtype=np.floating, allow_complex=False)
    if np.any(np.diag(cov) < 0):
        raise ValueError(
            "diagonal of cov must be non-negative (variances), got "
            "negative values"
        )
    std_ = np.sqrt(np.diag(cov))
    corr = cov / np.outer(std_, std_)
    # Cov2CorrResult has exactly the same length and contents as the legacy
    # (corr, std_) tuple, so it unpacks and indexes identically and is always
    # used when return_std is True.  When return_std is False a bare
    # correlation matrix is returned, as before; pass result_object=True to
    # always get a Cov2CorrResult.  The standard deviations are computed
    # either way, so nothing needs to be None-filled.
    if result_object or return_std:
        return Cov2CorrResult(corr, std_)
    return corr


def corr2cov(corr, std):
    """
    Convert correlation matrix to covariance matrix given standard deviation

    Parameters
    ----------
    corr : array_like, 2d
        Correlation matrix, see Notes.
    std : array_like, 1d
        Standard deviation.

    Returns
    -------
    cov : ndarray
        Covariance matrix.

    Notes
    -----
    .. versionchanged:: 0.16.0

       Integer `corr` is converted to double. A masked array or another subclass of
       ndarray is converted to an ndarray, so a mask is ignored and the covariance
       matrix is an ndarray.
    """
    corr = array_like(corr, "corr", dtype=np.floating)
    std_ = np.asanyarray(std)
    if np.any(std_ < 0):
        raise ValueError(
            "standard deviations must be non-negative, got negative values"
        )
    cov = corr * np.outer(std_, std_)
    return cov


def se_cov(cov):
    """
    Get standard deviation from covariance matrix

    Just a shorthand function np.sqrt(np.diag(cov)).

    Parameters
    ----------
    cov : array_like, square
        Covariance matrix.

    Returns
    -------
    std : ndarray
        Standard deviation from diagonal of cov.

    Notes
    -----
    .. versionchanged:: 0.16.0

       Complex ``cov`` with a nonzero imaginary part is deprecated and gives a
       ``FutureWarning``. It will raise a ``TypeError`` after statsmodels 0.18 is
       released.

       Integer and boolean `cov` is converted to double. The standard deviations of int8
       and uint8 covariances were computed in half precision. A masked array is
       converted to an ndarray, so a mask is ignored.
    """
    cov = array_like(cov, "cov", dtype=np.floating, allow_complex=False)
    return np.sqrt(np.diag(cov))
