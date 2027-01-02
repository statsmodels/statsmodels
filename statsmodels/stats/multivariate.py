"""
Created on Sun Nov  5 14:48:19 2017

Author: Josef Perktold
License: BSD-3
"""

from collections.abc import ValuesView
from dataclasses import dataclass
from typing import ClassVar
import warnings

import numpy as np
import pandas as pd
from scipy import stats

from statsmodels.stats.base import LimitedIterationMixin
from statsmodels.stats.moment_helpers import cov2corr
from statsmodels.tools._decorators import _returns_python_scalars
from statsmodels.tools._validation import (
    array_like,
    bool_like,
    float_like,
    int_like,
    match_by_labels,
)
from statsmodels.tools.sm_exceptions import _stacklevel_outside_statsmodels


# shortcut function
def _logdet(x):
    return np.linalg.slogdet(x)[1]


def _check_psd(cov, name):
    """
    Raise ValueError if cov has a negative eigenvalue beyond rounding noise

    _logdet drops the sign of the determinant, which gives a meaningless test
    statistic for such a matrix.
    """
    # complex input is deprecated and has given a warning
    if not np.iscomplexobj(cov) and np.isfinite(cov).all():
        evals = np.linalg.eigvalsh(cov)
        if evals[0] < -1e-8 * np.abs(evals).max():
            raise ValueError(f"{name} is not positive semidefinite")


def _check_nonsingular(samples):
    """
    Raise ValueError if the within sample covariance matrix is singular

    Rounding hides that a matrix is singular, and solving it gives an arbitrary
    test statistic.
    """
    deviations = np.concatenate([x - x.mean(0) for x in samples])
    if not np.isfinite(deviations).all():
        # the result is nan
        return
    if not np.all([np.ptp(x, axis=0) == 0 for x in samples], axis=0).any():
        deviations = deviations / np.linalg.norm(deviations, axis=0)
        if np.linalg.matrix_rank(deviations, tol=1e-10) == deviations.shape[1]:
            return
    raise ValueError(
        "the covariance matrix of the data is singular, a variable is constant "
        "or a linear combination of the other variables"
    )


@dataclass(frozen=True, slots=True)
class HotellingResult(LimitedIterationMixin[float]):
    """
    Result of :func:`test_mvmean` and :func:`test_mvmean_2indep`.

    Parameters
    ----------
    statistic : float
        Hotelling's T-squared test statistic, rescaled to be F-distributed.
    pvalue : float
        p-value based on the F distribution.
    df : tuple
        Numerator and denominator degrees of freedom of the F distribution.
    t2 : float
        Hotelling's T-squared statistic.
    distribution : str
        Name of the reference distribution used for `pvalue`, ``"F"``.

    Notes
    -----
    Unpacks as ``statistic, pvalue = result``. Other values are only
    accessible using attributes.
    """

    _iter_fields: ClassVar[tuple[str, ...]] = ("statistic", "pvalue")

    statistic: float
    pvalue: float
    df: tuple
    t2: float
    distribution: str


@_returns_python_scalars
def test_mvmean(data, mean_null=0, return_results=True):
    """
    Hotelling's test for multivariate mean in one sample

    Parameters
    ----------
    data : array_like
        data with observations in rows and variables in columns. A
        1-dimensional array is treated as a single variable (one column).
        The number of observations must be larger than the number of
        variables.
    mean_null : array_like, optional
        mean of the multivariate data under the null hypothesis. It is either
        a scalar, which is used for all variables, or has one element for
        each variable.
    return_results : bool, optional
        If true, then a results instance is returned. If False, then only
        the test statistic and pvalue are returned.

    Returns
    -------
    HotellingResult
        Result object with attributes statistic, pvalue, t2 and df.
    (statistic, pvalue) : tuple
        If return_results is false, then only the test statistic and the
        pvalue are returned.

    Raises
    ------
    ValueError
        If the number of observations is not larger than the number of
        variables, or if ``mean_null`` does not have one element for each
        variable.

    Notes
    -----
    .. versionchanged:: 0.16.0

       The arguments are validated. A 1-dimensional ``data`` is treated as a
       single variable instead of raising an unrelated error, and a
       ``mean_null`` of the wrong shape or too few observations raise a
       ``ValueError`` instead of an unrelated error or a meaningless result.

       A singular covariance matrix of `data`, for example with a constant
       variable or shares that sum to one, raises a ``ValueError``. The
       statistic was arbitrary because of rounding.
    """
    if isinstance(mean_null, pd.Series) and mean_null.shape[0] == 1:
        # a scalar for all variables
        mean_null = mean_null.to_numpy()
    m = match_by_labels(
        data,
        mean_null,
        names=["data", "mean_null"],
        func="test_mvmean",
        axis=[1, 0],
    )
    data, mean_null = m.arrays
    x = array_like(data, "data", ndim=2)
    return_results = bool_like(return_results, "return_results")
    nobs, k_vars = x.shape
    if nobs <= k_vars:
        raise ValueError(
            "the number of observations must be larger than the number of "
            "variables"
        )
    mean_null = array_like(mean_null, "mean_null", ndim=1)
    if mean_null.shape[0] not in (1, k_vars):
        raise ValueError(
            "mean_null must be a scalar or have one element for each variable"
        )
    _check_nonsingular([x])
    mean = x.mean(0)
    # np.cov returns a 0-d array when there is a single variable; keep the
    # covariance 2-d so np.linalg.solve works for k_vars == 1 as well.
    cov = np.atleast_2d(np.cov(x, rowvar=False, ddof=1))
    diff = mean - mean_null
    t2 = nobs * diff.dot(np.linalg.solve(cov, diff))
    factor = (nobs - 1) * k_vars / (nobs - k_vars)
    statistic = t2 / factor
    df = (k_vars, nobs - k_vars)
    pvalue = stats.f.sf(statistic, df[0], df[1])
    if return_results:
        res = HotellingResult(
            statistic=statistic, pvalue=pvalue, df=df, t2=t2, distribution="F"
        )
        return res
    else:
        return statistic, pvalue


def test_mvmean_2indep(data1, data2):
    """
    Hotelling's test for multivariate mean in two independent samples

    The null hypothesis is that both samples have the same mean.
    The alternative hypothesis is that means differ.

    Parameters
    ----------
    data1 : array_like
        first sample data with observations in rows and variables in columns.
        A 1-dimensional array is treated as a single variable (one column).
    data2 : array_like
        second sample data with observations in rows and variables in columns

    Returns
    -------
    HotellingResult
        Result object with attributes statistic, pvalue, t2 and df.

    Raises
    ------
    ValueError
        If the samples have a different number of variables, if a sample has
        fewer than 2 observations, or if the total number of observations is
        not larger than the number of variables plus one.

    Notes
    -----
    .. versionchanged:: 0.16.0

       The test works with a single variable, which raised a ``LinAlgError``.
       Too few observations raise a ``ValueError`` instead of an unrelated
       error or a NaN result.

       A singular pooled covariance matrix raises a ``ValueError``. The
       statistic was arbitrary because of rounding.
    """
    m = match_by_labels(
        data1, data2, names=["data1", "data2"], func="test_mvmean_2indep", axis=1
    )
    data1, data2 = m.arrays
    x1 = array_like(data1, "x1", ndim=2)
    x2 = array_like(data2, "x2", ndim=2)
    nobs1, k_vars = x1.shape
    nobs2, k_vars2 = x2.shape
    if k_vars2 != k_vars:
        msg = "both samples need to have the same number of columns"
        raise ValueError(msg)
    if min(nobs1, nobs2) < 2 or nobs1 + nobs2 <= k_vars + 1:
        raise ValueError(
            "each sample needs at least 2 observations and the total number "
            "of observations must be larger than the number of variables "
            "plus one"
        )
    _check_nonsingular([x1, x2])
    mean1 = x1.mean(0)
    mean2 = x2.mean(0)
    # np.cov returns a 0-d array when there is a single variable
    cov1 = np.atleast_2d(np.cov(x1, rowvar=False, ddof=1))
    cov2 = np.atleast_2d(np.cov(x2, rowvar=False, ddof=1))
    nobs_t = nobs1 + nobs2
    combined_cov = ((nobs1 - 1) * cov1 + (nobs2 - 1) * cov2) / (nobs_t - 2)
    diff = mean1 - mean2
    t2 = (nobs1 * nobs2) / nobs_t * diff @ np.linalg.solve(combined_cov, diff)
    factor = ((nobs_t - 2) * k_vars) / (nobs_t - k_vars - 1)
    statistic = t2 / factor
    df = (k_vars, nobs_t - 1 - k_vars)
    pvalue = stats.f.sf(statistic, df[0], df[1])
    return HotellingResult(
        statistic=statistic, pvalue=pvalue, df=df, t2=t2, distribution="F"
    )


def confint_mvmean(data, lin_transf=None, alpha=0.05, simult=False):
    """
    Confidence interval for linear transformation of a multivariate mean

    Either pointwise or simultaneous confidence intervals are returned.

    Parameters
    ----------
    data : array_like
        data with observations in rows and variables in columns. A
        1-dimensional array is treated as a single variable (one column).
    lin_transf : array_like or None, optional
        The linear transformation or contrast matrix for transforming the
        vector of means. If this is None, then the identity matrix is used
        which specifies the means themselves.
    alpha : float in (0, 1), optional
        confidence level for the confidence interval, commonly used is
        alpha=0.05.
    simult : bool, optional
        If ``simult`` is False (default), then the pointwise confidence
        interval is returned.
        Otherwise, a simultaneous confidence interval is returned.
        Warning: additional simultaneous confidence intervals might be added
        and the default for those might change.

        .. versionchanged:: 0.16.0

            Other false values than False, such as 0 or ``numpy.False_``, give
            the pointwise interval. They gave the simultaneous interval.

    Returns
    -------
    low : ndarray
        lower confidence bound on the linear transformed
    upp : ndarray
        upper confidence bound on the linear transformed
    values : ndarray
        mean or their linear transformation, center of the confidence region

    Notes
    -----
    Pointwise confidence interval is based on Johnson and Wichern
    equation (5-21) page 224.

    Simultaneous confidence interval is based on Johnson and Wichern
    Result 5.3 page 225.
    This looks like Sheffe simultaneous confidence intervals.

    Bonferroni corrected simultaneous confidence interval might be added in
    future

    .. versionchanged:: 0.16.0

        The simultaneous confidence interval uses the sample covariance with
        denominator ``nobs - 1``, as in Johnson and Wichern. Previously it used
        the denominator ``nobs`` and was too narrow by the factor
        ``sqrt((nobs - 1) / nobs)``.

    References
    ----------
    Johnson, Richard A., and Dean W. Wichern. 2007. Applied Multivariate
    Statistical Analysis. 6th ed. Upper Saddle River, N.J: Pearson Prentice
    Hall.
    """
    # the columns of lin_transf, or the elements of a 1-d one, are the variables
    m = match_by_labels(
        data,
        lin_transf,
        names=["data", "lin_transf"],
        func="confint_mvmean",
        axis=[1, 0 if np.ndim(lin_transf) == 1 else 1],
    )
    data, lin_transf = m.arrays
    x = array_like(data, "data", ndim=2)
    nobs, k_vars = x.shape
    mean = x.mean(0)
    cov = np.cov(x, rowvar=False, ddof=1)

    ci = confint_mvmean_fromstats(
        mean, cov, nobs, lin_transf=lin_transf, alpha=alpha, simult=simult, ddof=1
    )
    return ci


def confint_mvmean_fromstats(
    mean, cov, nobs, lin_transf=None, alpha=0.05, simult=False, ddof=None
):
    """
    Confidence interval for linear transformation of a multivariate mean

    Either pointwise or simultaneous confidence intervals are returned.
    Data is provided in the form of summary statistics, mean, cov, nobs.

    Parameters
    ----------
    mean : array_like
        Mean of the multivariate data.
    cov : array_like
        Covariance matrix of the multivariate data, with the denominator
        ``nobs - ddof``.
    nobs : int
        Number of observations used in the estimation of mean and cov.

        .. deprecated:: 0.16.0

            An array with one count, larger than 1, for each variable is used
            in the pointwise interval of the means, with a ``FutureWarning``.
            It will raise a ``TypeError`` in statsmodels 0.18.
    lin_transf : array_like or None, optional
        The linear transformation or contrast matrix for transforming the
        vector of means. If this is None, then the identity matrix is used
        which specifies the means themselves.
    alpha : float in (0, 1), optional
        confidence level for the confidence interval, commonly used is
        alpha=0.05.

        .. deprecated:: 0.16.0

            1, the center of the interval, and an array of levels, used
            elementwise, give a ``FutureWarning``. They will raise a
            ``ValueError`` and a ``TypeError`` in statsmodels 0.18.
    simult : bool, optional
        If simult is False (default), then pointwise confidence interval is
        returned.
        Otherwise, a simultaneous confidence interval is returned.
        Warning: additional simultaneous confidence intervals might be added
        and the default for those might change.

        .. versionchanged:: 0.16.0

            Other false values than False, such as 0 or ``numpy.False_``, give
            the pointwise interval. They gave the simultaneous interval.
    ddof : {0, 1}, optional
        The denominator of `cov` is ``nobs - ddof``: 1 for the sample
        covariance, 0 for the covariance with denominator ``nobs``. If None
        (default), it is 0 for the pointwise and 1 for the simultaneous
        interval.

        .. versionadded:: 0.16.0

        .. versionchanged:: 0.16.0

            The default for the pointwise interval will change to 1 in
            statsmodels 0.18.0, the denominator ``nobs - 1`` that the
            simultaneous interval uses. Until then the pointwise interval
            issues a FutureWarning if `ddof` is not given.

    Returns
    -------
    low : ndarray
        lower confidence bound on the linear transformed
    upp : ndarray
        upper confidence bound on the linear transformed
    values : ndarray
        mean or their linear transformation, center of the confidence region

    Notes
    -----
    Pointwise confidence interval is based on Johnson and Wichern
    equation (5-21) page 224.

    Simultaneous confidence interval is based on Johnson and Wichern
    Result 5.3 page 225.
    This looks like Sheffe simultaneous confidence intervals.

    Both use the sample covariance, the covariance with denominator
    ``nobs - 1``, which is `cov` rescaled by ``(nobs - ddof) / (nobs - 1)``.

    Bonferroni corrected simultaneous confidence interval might be added in
    future

    .. versionchanged:: 0.16.0
       When `lin_transf` is None, the identity matrix is used as documented.
       Previously the omitted default raised a ``ValueError``.

    References
    ----------
    Johnson, Richard A., and Dean W. Wichern. 2007. Applied Multivariate
    Statistical Analysis. 6th ed. Upper Saddle River, N.J: Pearson Prentice
    Hall.

    """
    # an array of levels broadcasts with the limits, one level for each of them
    alpha_array = (
        isinstance(alpha, np.ndarray) and alpha.size > 1 and alpha.dtype.kind == "f"
    )
    if not alpha_array:
        alpha = float_like(alpha, "alpha")
    if not np.all((alpha > 0) & (alpha <= 1)):
        raise ValueError(f"alpha must be in the range (0, 1), got {alpha}")
    if alpha_array:
        warnings.warn(
            "An array alpha is deprecated and will raise a TypeError in statsmodels "
            "0.18. The levels are used elementwise. Pass a float and call once for "
            "each level.",
            FutureWarning,
            stacklevel=_stacklevel_outside_statsmodels(),
        )
    if np.any(alpha == 1):
        warnings.warn(
            "alpha=1 is deprecated and will raise a ValueError in statsmodels 0.18. "
            "Both limits are the center of the interval. Pass alpha in (0, 1).",
            FutureWarning,
            stacklevel=_stacklevel_outside_statsmodels(),
        )
    ddof = int_like(ddof, "ddof", optional=True)
    if ddof not in (None, 0, 1):
        raise ValueError(f"ddof must be 0, 1 or None, got {ddof}")
    m = match_by_labels(
        mean,
        cov,
        lin_transf,
        names=["mean", "cov", "lin_transf"],
        func="confint_mvmean_fromstats",
        axis=[0, (0, 1), 0 if np.ndim(lin_transf) == 1 else 1],
    )
    mean, cov, lin_transf = m.arrays
    mean = np.asarray(mean)
    cov = array_like(cov, "cov", dtype=np.floating)
    k_vars = len(mean)
    if lin_transf is None:
        lin_transf = np.eye(k_vars)
    c = np.atleast_2d(lin_transf)

    pointwise = simult is not None and not simult
    # the pointwise interval of each mean can have its own number of observations
    if (
        pointwise
        and isinstance(nobs, np.ndarray)
        and k_vars > 1
        and nobs.shape == (k_vars,)
        and nobs.dtype.kind in "iuf"
        and np.all(nobs > 1)
        and np.array_equal(c, np.eye(k_vars))
    ):
        warnings.warn(
            "An array nobs is deprecated and will raise a TypeError in statsmodels "
            "0.18. The interval of each variable uses its own number of "
            "observations. Pass an int.",
            FutureWarning,
            stacklevel=_stacklevel_outside_statsmodels(),
        )
        nobs = nobs.astype(float)
    else:
        nobs = float_like(nobs, "nobs")
        if not nobs > 0:
            raise ValueError(f"nobs must be positive, got {nobs}")

    if pointwise:
        values = c.dot(mean)
        if ddof is None:
            warnings.warn(
                "The pointwise interval of confint_mvmean_fromstats takes cov "
                "to have the denominator nobs (ddof=0). In statsmodels 0.18.0 "
                "it will take the denominator nobs - 1 (ddof=1) of the sample "
                "covariance, as the simultaneous interval does. Pass ddof=1 "
                "for the future behavior, or ddof=0 to keep the current one, "
                "and silence this warning.",
                FutureWarning,
                stacklevel=_stacklevel_outside_statsmodels(),
            )
            ddof = 0
        # quadratic form of the sample covariance, denominator nobs - 1
        quad_form = (c * cov.dot(c.T).T).sum(1) * (nobs - ddof) / (nobs - 1)
        df = nobs - 1
        t_critval = stats.t.isf(alpha / 2, df)
        ci_diff = np.sqrt(quad_form / nobs) * t_critval
        low = values - ci_diff
        upp = values + ci_diff
    else:
        if ddof is None:
            ddof = 1
        values = c.dot(mean)
        quad_form = (c * cov.dot(c.T).T).sum(1) * (nobs - ddof) / (nobs - 1)
        factor = (nobs - 1) * k_vars / (nobs - k_vars) / nobs
        df = (k_vars, nobs - k_vars)
        f_critval = stats.f.isf(alpha, df[0], df[1])
        ci_diff = np.sqrt(factor * quad_form * f_critval)
        low = values - ci_diff
        upp = values + ci_diff

    return low, upp, values  # , (f_critval, factor, quad_form, df)


"""
Created on Tue Nov  7 13:22:44 2017

Author: Josef Perktold


References
----------
Stata manual for mvtest covariances
Rencher and Christensen 2012
Bartlett 1954

Stata refers to Rencher and Christensen for the formulas. Those correspond
to the formula collection in Bartlett 1954 for several of them.


"""  # pylint: disable=W0105


@dataclass(frozen=True, slots=True)
class CovTestResult(LimitedIterationMixin[float]):
    """
    Result of :func:`test_cov`, :func:`test_cov_spherical`,
    :func:`test_cov_diagonal` and :func:`test_cov_blockdiagonal`.

    Parameters
    ----------
    statistic : float
        Chi-square test statistic.
    pvalue : float
        p-value based on the chi-square distribution.
    df : float
        Degrees of freedom of the chi-square distribution.
    distribution : str
        Name of the reference distribution used for `pvalue`, ``"chi2"``.
    null : str
        Short description of the null hypothesis being tested.
    cov_null : ndarray or None, optional
        Covariance matrix under the null hypothesis. Only set by
        :func:`test_cov`, otherwise None.

    Notes
    -----
    Unpacks as ``statistic, pvalue = result``. Other values are only
    accessible using attributes.
    """

    _iter_fields: ClassVar[tuple[str, ...]] = ("statistic", "pvalue")

    statistic: float
    pvalue: float
    df: float
    distribution: str
    null: str
    cov_null: np.ndarray | None = None


def test_cov(cov, nobs, cov_null):
    """
    One sample hypothesis test for covariance equal to null covariance

    The Null hypothesis is that cov = cov_null, against the alternative that
    it is not equal to cov_null

    Parameters
    ----------
    cov : array_like
        Covariance matrix of the data, estimated with denominator ``(N - 1)``,
        i.e., `ddof=1`.
    nobs : int
        number of observations used in the estimation of the covariance,
        at least 2.

        .. versionchanged:: 0.16.0

            Smaller values raise ValueError. Previously 0 gave nan, a
            negative number a test statistic and 1 ZeroDivisionError.
    cov_null : array_like
        covariance under the null hypothesis, positive definite

        .. versionchanged:: 0.16.0

            A matrix that is not positive definite raises ValueError, as does
            a `cov` that is not positive semidefinite. The statistic was
            meaningless, for example negative.

    Returns
    -------
    CovTestResult
        Result object with ``statistic, pvalue`` and other attributes like
        ``df``.

    References
    ----------
    Bartlett, M. S. 1954. “A Note on the Multiplying Factors for Various Χ2
    Approximations.” Journal of the Royal Statistical Society. Series B
    (Methodological) 16 (2): 296-98.

    Rencher, Alvin C., and William F. Christensen. 2012. Methods of
    Multivariate Analysis: Rencher/Methods. Wiley Series in Probability and
    Statistics. Hoboken, NJ, USA: John Wiley & Sons, Inc.
    https://doi.org/10.1002/9781118391686.

    StataCorp, L. P. Stata Multivariate Statistics: Reference Manual.
    Stata Press Publication.

    """
    # using Stata formulas where cov_sample use nobs in denominator
    # Bartlett 1954 has fewer terms
    m = match_by_labels(
        cov, cov_null, names=["cov", "cov_null"], func="test_cov", axis=(0, 1)
    )
    cov, cov_null = m.arrays
    cov = array_like(cov, "cov", ndim=2)
    nobs = int_like(nobs, "nobs")
    if nobs < 2:
        raise ValueError(f"nobs must be larger than 1, got {nobs}")
    cov_null = array_like(cov_null, "cov_null", ndim=2)
    _check_psd(cov, "cov")
    if np.isfinite(cov_null).all():
        # positive definite, judged for the correlation matrix so that the
        # scale of the variables does not matter
        var = np.diag(cov_null)
        positive = (var > 0).all()
        if positive:
            corr_null = cov_null / np.sqrt(np.outer(var, var))
            tol = 100 * len(var) * np.finfo(float).eps
            positive = np.linalg.eigvalsh(corr_null)[0] > tol
        if not positive:
            raise ValueError("cov_null must be positive definite")

    S = cov * (nobs - 1) / nobs
    S0 = cov_null
    k = cov.shape[0]
    n = nobs

    fact = nobs - 1.0
    fact *= 1 - (2 * k + 1 - 2 / (k + 1)) / (6 * (n - 1) - 1)
    fact2 = _logdet(S0) - _logdet(n / (n - 1) * S)
    fact2 += np.trace(n / (n - 1) * np.linalg.solve(S0, S)) - k
    statistic = fact * fact2
    df = k * (k + 1) / 2
    pvalue = stats.chi2.sf(statistic, df)
    return CovTestResult(
        statistic=statistic,
        pvalue=pvalue,
        df=df,
        distribution="chi2",
        null="equal value",
        cov_null=cov_null,
    )


def test_cov_spherical(cov, nobs):
    r"""
    One sample hypothesis test that covariance matrix is spherical

    The Null and alternative hypotheses are

    .. math::

       H0 &: \Sigma = \sigma I \\
       H1 &: \Sigma \neq \sigma I

    where :math:`\sigma` is the common variance with unspecified value.

    Parameters
    ----------
    cov : array_like
        Covariance matrix of the data, estimated with denominator ``(N - 1)``,
        i.e., `ddof=1`.
    nobs : int or array_like
        number of observations used in the estimation of the covariance

    Returns
    -------
    CovTestResult
        Result object with ``statistic, pvalue`` and other attributes like
        ``df``.

    Notes
    -----
    .. versionchanged:: 0.16.0

       Complex ``cov`` with a nonzero imaginary part is deprecated and gives a
       ``FutureWarning``. It will raise a ``TypeError`` after statsmodels 0.18 is
       released.

    .. versionchanged:: 0.16.0

       A `cov` that is not positive semidefinite raises a ``ValueError``. The
       statistic was meaningless, for example negative.

    References
    ----------
    Bartlett, M. S. 1954. “A Note on the Multiplying Factors for Various Χ2
    Approximations.” Journal of the Royal Statistical Society. Series B
    (Methodological) 16 (2): 296-98.

    Rencher, Alvin C., and William F. Christensen. 2012. Methods of
    Multivariate Analysis: Rencher/Methods. Wiley Series in Probability and
    Statistics. Hoboken, NJ, USA: John Wiley & Sons, Inc.
    https://doi.org/10.1002/9781118391686.

    StataCorp, L. P. Stata Multivariate Statistics: Reference Manual.
    Stata Press Publication.
    """
    if not np.all(np.greater(nobs, 0)):
        raise ValueError(f"nobs must be positive, got {nobs}")

    # unchanged Stata formula, but denom is cov cancels, AFAICS
    # Bartlett 1954 correction factor in IIIc
    cov = array_like(cov, "cov", dtype=np.floating, allow_complex=False)
    _check_psd(cov, "cov")
    k = cov.shape[0]

    statistic = nobs - 1 - (2 * k**2 + k + 2) / (6 * k)
    statistic *= k * np.log(np.trace(cov)) - _logdet(cov) - k * np.log(k)
    df = k * (k + 1) / 2 - 1
    pvalue = stats.chi2.sf(statistic, df)
    return CovTestResult(
        statistic=statistic, pvalue=pvalue, df=df, distribution="chi2", null="spherical"
    )


def test_cov_diagonal(cov, nobs):
    r"""
    One sample hypothesis test that covariance matrix is diagonal matrix

    The Null and alternative hypotheses are

    .. math::

       H0 &: \Sigma = diag(\sigma_i) \\
       H1 &: \Sigma \neq diag(\sigma_i)

    where :math:`\sigma_i` are the variances with unspecified values.

    Parameters
    ----------
    cov : array_like
        Covariance matrix of the data, estimated with denominator ``(N - 1)``,
        i.e., `ddof=1`.
    nobs : int or array_like
        number of observations used in the estimation of the covariance

    Returns
    -------
    CovTestResult
        Result object with ``statistic, pvalue`` and other attributes like
        ``df``.

    Notes
    -----
    .. versionchanged:: 0.16.0

       Complex ``cov`` with a nonzero imaginary part is deprecated and gives a
       ``FutureWarning``. It will raise a ``TypeError`` after statsmodels 0.18 is
       released.

    .. versionchanged:: 0.16.0

       A `cov` that is not positive semidefinite raises a ``ValueError``. The
       statistic was meaningless, for example negative.

    References
    ----------
    Rencher, Alvin C., and William F. Christensen. 2012. Methods of
    Multivariate Analysis: Rencher/Methods. Wiley Series in Probability and
    Statistics. Hoboken, NJ, USA: John Wiley & Sons, Inc.
    https://doi.org/10.1002/9781118391686.

    StataCorp, L. P. Stata Multivariate Statistics: Reference Manual.
    Stata Press Publication.
    """
    if not np.all(np.greater(nobs, 0)):
        raise ValueError(f"nobs must be positive, got {nobs}")
    cov = array_like(cov, "cov", dtype=np.floating, allow_complex=False)
    _check_psd(cov, "cov")
    k = cov.shape[0]
    R = cov2corr(cov)

    statistic = -(nobs - 1 - (2 * k + 5) / 6) * _logdet(R)
    df = k * (k - 1) / 2
    pvalue = stats.chi2.sf(statistic, df)
    return CovTestResult(
        statistic=statistic, pvalue=pvalue, df=df, distribution="chi2", null="diagonal"
    )


def _get_blocks(mat, block_len):
    """
    Get diagonal blocks from matrix

    Parameters
    ----------
    mat : ndarray
        Square matrix.
    block_len : list of int
        List of length of each square diagonal block.

    Returns
    -------
    blocks : list of ndarray
        List of diagonal blocks extracted from mat.
    idx_blocks : list of ndarray
        List of arrays containing the indices for each block.
    """
    k = len(mat)
    idx = np.cumsum(block_len)
    if idx[-1] == k:
        idx = idx[:-1]
    elif idx[-1] > k:
        raise ValueError("sum of block_len larger than shape of mat")
    else:
        # allow one missing block that is the remainder
        pass
    idx_blocks = np.split(np.arange(k), idx)
    blocks = [mat[ii[:, None], ii] for ii in idx_blocks]
    return blocks, idx_blocks


def test_cov_blockdiagonal(cov, nobs, block_len):
    r"""
    One sample hypothesis test that covariance is block diagonal

    The Null and alternative hypotheses are

    .. math::

       H0 &: \Sigma = diag(\Sigma_i) \\
       H1 &: \Sigma \neq diag(\Sigma_i)

    where :math:`\Sigma_i` are covariance blocks with unspecified values.

    Parameters
    ----------
    cov : array_like
        Covariance matrix of the data, estimated with denominator ``(N - 1)``,
        i.e., `ddof=1`.
    nobs : int or array_like
        number of observations used in the estimation of the covariance
    block_len : list of int
        list of length of each square block. The last block can be left
        out, it is the remainder. There must be at least two blocks.

        .. versionchanged:: 0.16.0

            A single block raises ValueError. Previously it raised
            ZeroDivisionError.

    Returns
    -------
    CovTestResult
        Result object with ``statistic, pvalue`` and other attributes like
        ``df``.

    Notes
    -----
    .. versionchanged:: 0.16.0

       Complex ``cov`` with a nonzero imaginary part is deprecated and gives a
       ``FutureWarning``. It will raise a ``TypeError`` after statsmodels 0.18 is
       released.

    .. versionchanged:: 0.16.0

       A `cov` that is not positive semidefinite raises a ``ValueError``. The
       statistic was meaningless, for example negative.

    References
    ----------
    Rencher, Alvin C., and William F. Christensen. 2012. Methods of
    Multivariate Analysis: Rencher/Methods. Wiley Series in Probability and
    Statistics. Hoboken, NJ, USA: John Wiley & Sons, Inc.
    https://doi.org/10.1002/9781118391686.

    StataCorp, L. P. Stata Multivariate Statistics: Reference Manual.
    Stata Press Publication.
    """
    if not np.all(np.greater(nobs, 0)):
        raise ValueError(f"nobs must be positive, got {nobs}")
    cov = array_like(cov, "cov", dtype=np.floating, allow_complex=False)
    _check_psd(cov, "cov")
    cov_blocks = _get_blocks(cov, block_len)[0]
    k = cov.shape[0]
    k_blocks = [c.shape[0] for c in cov_blocks]
    if k != sum(k_blocks):
        msg = "sample covariances and blocks do not have matching shape"
        raise ValueError(msg)
    if sum(ki > 0 for ki in k_blocks) < 2:
        raise ValueError(
            "block_len must give at least two blocks, got one block of all "
            f"{k} variables"
        )
    logdet_blocks = sum(_logdet(c) for c in cov_blocks)
    a2 = k**2 - sum(ki**2 for ki in k_blocks)
    a3 = k**3 - sum(ki**3 for ki in k_blocks)

    statistic = nobs - 1 - (2 * a3 + 3 * a2) / (6.0 * a2)
    statistic *= logdet_blocks - _logdet(cov)

    df = a2 / 2
    pvalue = stats.chi2.sf(statistic, df)
    return CovTestResult(
        statistic=statistic,
        pvalue=pvalue,
        df=df,
        distribution="chi2",
        null="block-diagonal",
    )


@dataclass(frozen=True, slots=True)
class CovOnewayResult(LimitedIterationMixin[float]):
    """
    Result of :func:`test_cov_oneway`.

    Parameters
    ----------
    statistic : float
        Test statistic of the F-test version, same value as `statistic_f`.
    pvalue : float
        p-value of the F-test version, same value as `pvalue_f`.
    statistic_base : float
        Box's M statistic before the chi-square or F approximation
        correction factors are applied.
    statistic_chi2 : float
        Test statistic of the chi-square approximation.
    pvalue_chi2 : float
        p-value based on the chi-square approximation.
    df_chi2 : float
        Degrees of freedom of the chi-square approximation.
    distribution_chi2 : str
        Name of the chi-square reference distribution, ``"chi2"``.
    statistic_f : float
        Test statistic of the F approximation, same value as `statistic`.
    pvalue_f : float
        p-value based on the F approximation, same value as `pvalue`.
    df_f : tuple
        Numerator and denominator degrees of freedom of the F
        approximation.
    distribution_f : str
        Name of the F reference distribution, ``"F"``.

    Notes
    -----
    Unpacks as ``statistic, pvalue = result``. Other values are only
    accessible using attributes.
    """

    _iter_fields: ClassVar[tuple[str, ...]] = ("statistic", "pvalue")

    statistic: float
    pvalue: float
    statistic_base: float
    statistic_chi2: float
    pvalue_chi2: float
    df_chi2: float
    distribution_chi2: str
    statistic_f: float
    pvalue_f: float
    df_f: tuple
    distribution_f: str


def test_cov_oneway(cov_list, nobs_list):
    r"""
    Multiple sample hypothesis test that covariance matrices are equal

    This is commonly known as Box-M test.

    The Null and alternative hypotheses are

    .. math::

       H0 &: \Sigma_i = \Sigma_j  \text{ for all i and j} \\
       H1 &: \Sigma_i \neq \Sigma_j \text{ for at least one i and j}

    where :math:`\Sigma_i` is the covariance of sample `i`.

    .. versionchanged:: 0.16.0

       ``nobs_list`` is converted to double. The sums and products of int8, uint8 and
       int16 sample sizes overflowed and gave a wrong statistic.

    Parameters
    ----------
    cov_list : list of array_like
        Covariance matrices of the sample, estimated with denominator
        ``(N - 1)``, i.e., `ddof=1`. At least two samples are needed.

        .. versionchanged:: 0.16.0

            A single sample raises ValueError. Previously it raised
            ZeroDivisionError.
    nobs_list : list of int
        List of the number of observations used in the estimation of the
        covariance for each sample.

    Returns
    -------
    CovOnewayResult
        Result object containing test statistic and pvalues for both chisquare
        and F distribution based tests, identified by the name ending
        "_chi2" and "_f". Attributes ``statistic, pvalue`` refer to the
        F-test version.

    Notes
    -----
    approximations to distribution of test statistic is by Box

    The F approximation has two forms, which depend on the sign of
    ``c2 - c1**2`` for the correction terms ``c1`` and ``c2`` of Box. The
    form for ``c2 < c1**2`` is used, for example, for a single variable and
    for two samples of about the same size with two variables.

    .. versionchanged:: 0.16.0

       The F statistic for ``c2 < c1**2`` is ``a2 M / (a1 (b - M))``, where
       ``M`` is Box's statistic, ``a1`` and ``a2`` are the degrees of
       freedom and ``b = a2 / (1 - c1 + 2 / a2)``. It is infinite, with a
       p-value of 0, when ``M >= b``. Before, ``b + M`` was used instead of
       ``b - M``, which gave an F statistic that was too small and a p-value
       that was too large.

    .. versionchanged:: 0.16.0

       Complex ``cov_list`` with a nonzero imaginary part is deprecated and gives a
       ``FutureWarning``. It will raise a ``TypeError`` after statsmodels 0.18 is
       released.

    .. versionchanged:: 0.16.0

       A matrix in `cov_list` that is not positive semidefinite raises a ``ValueError``. The
       statistic was meaningless, for example negative.

    References
    ----------
    Box, G. E. P. 1949. "A General Distribution Theory for a Class of
    Likelihood Criteria." Biometrika 36 (3/4): 317-46.

    Rencher, Alvin C., and William F. Christensen. 2012. Methods of
    Multivariate Analysis: Rencher/Methods. Wiley Series in Probability and
    Statistics. Hoboken, NJ, USA: John Wiley & Sons, Inc.
    https://doi.org/10.1002/9781118391686.

    StataCorp, L. P. Stata Multivariate Statistics: Reference Manual.
    Stata Press Publication.
    """
    # NumPy does not convert a view, such as dict.values(), to an array of numbers
    if isinstance(nobs_list, ValuesView):
        nobs_list = list(nobs_list)
    # integer sample sizes overflow in the sums and squares below
    nobs_list = array_like(nobs_list, "nobs_list", dtype=np.floating, ndim=1)
    if np.any(nobs_list <= 0):
        raise ValueError(
            f"nobs must be positive in all samples, got {nobs_list}"
        )
    if not isinstance(cov_list, np.ndarray):
        cov_list = list(cov_list)
        m = match_by_labels(
            *cov_list,
            names=[f"cov_list[{i}]" for i in range(len(cov_list))],
            func="test_cov_oneway",
            axis=(0, 1),
        )
        cov_list = list(m.arrays)
    # Note stata uses nobs in cov, this uses nobs - 1
    cov_list = [
        array_like(cov, "cov_list", dtype=np.floating, allow_complex=False)
        for cov in cov_list
    ]
    m = len(cov_list)
    if m < 2:
        raise ValueError(f"test_cov_oneway needs at least two samples, got {m}")
    for i, cov in enumerate(cov_list):
        _check_psd(cov, f"cov_list[{i}]")
    nobs = sum(nobs_list)  # total number of observations
    k = cov_list[0].shape[0]

    cov_pooled = sum((n - 1) * c for (n, c) in zip(nobs_list, cov_list, strict=True))
    cov_pooled /= nobs - m
    stat0 = (nobs - m) * _logdet(cov_pooled)
    stat0 -= sum((n - 1) * _logdet(c) for (n, c) in zip(nobs_list, cov_list, strict=True))

    # Box's chi2
    c1 = sum(1 / (n - 1) for n in nobs_list) - 1 / (nobs - m)
    c1 *= (2 * k * k + 3 * k - 1) / (6 * (k + 1) * (m - 1))
    df_chi2 = (m - 1) * k * (k + 1) / 2
    statistic_chi2 = (1 - c1) * stat0
    pvalue_chi2 = stats.chi2.sf(statistic_chi2, df_chi2)

    c2 = sum(1 / (n - 1) ** 2 for n in nobs_list) - 1 / (nobs - m) ** 2
    c2 *= (k - 1) * (k + 2) / (6 * (m - 1))
    a1 = df_chi2
    a2 = (a1 + 2) / abs(c2 - c1**2)
    b1 = (1 - c1 - a1 / a2) / a1
    b2 = (1 - c1 + 2 / a2) / a2
    if c2 > c1**2:
        statistic_f = b1 * stat0
    else:
        # Box's approximation for c2 < c1**2 is F = a2 M / (a1 (b - M))
        # with b = 1 / b2. It grows without bound as M approaches b, so
        # M >= b gives an infinite F and a p-value of 0.
        tmp = b2 * stat0
        if tmp >= 1:
            statistic_f = np.inf
        else:
            statistic_f = a2 / a1 * tmp / (1 - tmp)
    df_f = (a1, a2)
    pvalue_f = stats.f.sf(statistic_f, *df_f)
    return CovOnewayResult(
        statistic=statistic_f,  # name convention, using F here
        pvalue=pvalue_f,  # name convention, using F here
        statistic_base=stat0,
        statistic_chi2=statistic_chi2,
        pvalue_chi2=pvalue_chi2,
        df_chi2=df_chi2,
        distribution_chi2="chi2",
        statistic_f=statistic_f,
        pvalue_f=pvalue_f,
        df_f=df_f,
        distribution_f="F",
    )
