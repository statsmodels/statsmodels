"""
BDS test for IID time series

References
----------

Broock, W. A., J. A. Scheinkman, W. D. Dechert, and B. LeBaron. 1996.
"A Test for Independence Based on the Correlation Dimension."
Econometric Reviews 15 (3): 197-235.

Kanzler, Ludwig. 1999.
"Very Fast and Correctly Sized Estimation of the BDS Statistic".
SSRN Scholarly Paper ID 151669. Rochester, NY: Social Science Research Network.

LeBaron, Blake. 1997.
"A Fast Algorithm for the BDS Statistic."
Studies in Nonlinear Dynamics & Econometrics 2 (2) (January 1).
"""

import warnings

import numpy as np
from scipy import stats

from statsmodels.tools._decorators import _returns_python_scalars
from statsmodels.tools._validation import array_like
from statsmodels.tools.sm_exceptions import (
    MissingDataError,
    _stacklevel_outside_statsmodels,
)


def distance_indicators(x, epsilon=None, distance=1.5):
    """
    Calculate all pairwise threshold distance indicators for a time series

    Parameters
    ----------
    x : array_like
        observations of time series for which heaviside distance indicators
        are calculated. Must be 1-D.

        .. deprecated:: 0.16.0

           Input with more than one dimension is deprecated. After
           statsmodels 0.18 is released, a column with shape (nobs, 1)
           will give the result of the 1-D series, and other input with
           more than one dimension will raise a ValueError.
    epsilon : float, optional
        the threshold distance to use in calculating the heaviside
        indicators. If not provided, computed as ``distance`` times the
        standard deviation of ``x``
    distance : float, optional
        if epsilon is omitted, specifies the distance multiplier to use when
        computing it

    Returns
    -------
    indicators : ndarray
        The (nobs, nobs) boolean matrix of distance threshold indicators,
        which is True where the absolute difference of two observations is
        less than ``epsilon``.

    Notes
    -----
    Since this can be a very large matrix, it is stored as bool to save
    some space.
    """
    x = array_like(x, "x")
    if x.ndim > 1:
        # A column gives an (nobs, nobs, 1) array, and k columns the
        # indicators of each column with one epsilon, (nobs, nobs, k)
        if x.ndim == 2 and x.shape[1] == 1:
            future = (
                "After statsmodels 0.18 is released, a column with shape "
                "(nobs, 1) will give the (nobs, nobs) result of the 1-D series."
            )
        else:
            future = "It will raise a ValueError after statsmodels 0.18 is released."
        warnings.warn(
            f"x must be 1-D. Passing an array with {x.ndim} dimensions is "
            f"deprecated. {future}",
            FutureWarning,
            stacklevel=_stacklevel_outside_statsmodels(),
        )

    if epsilon is not None and epsilon <= 0:
        raise ValueError("Threshold distance must be positive if specified."
                         f" Got epsilon of {epsilon:f}")
    if distance <= 0:
        raise ValueError("Threshold distance must be positive."
                         f" Got distance multiplier {distance:f}")

    # TODO: add functionality to select epsilon optimally
    # TODO: and/or compute for a range of epsilons in [0.5*s, 2.0*s]?
    #      or [1.5*s, 2.0*s]?
    if epsilon is None:
        epsilon = distance * x.std(ddof=1)
        if not epsilon > 0:
            raise ValueError(
                "The standard deviation of x is not positive, for example because x "
                "is constant, so no threshold distance can be computed from it."
            )

    return np.abs(x[:, None] - x) < epsilon


def correlation_sum(indicators, embedding_dim):
    """
    Calculate a correlation sum

    Useful as an estimator of a correlation integral.

    Parameters
    ----------
    indicators : ndarray
        2d array of distance threshold indicators
    embedding_dim : int
        embedding dimension

    Returns
    -------
    corrsum : float
        Correlation sum
    indicators_joint : ndarray
        matrix of joint-distance-threshold indicators
    """
    if not indicators.ndim == 2:
        raise ValueError("Indicators must be a matrix")
    if not indicators.shape[0] == indicators.shape[1]:
        raise ValueError("Indicator matrix must be symmetric (square)")

    if embedding_dim == 1:
        indicators_joint = indicators
    else:
        corrsum, indicators = correlation_sum(indicators, embedding_dim - 1)
        indicators_joint = indicators[1:, 1:]*indicators[:-1, :-1]

    nobs = len(indicators_joint)
    corrsum = np.mean(indicators_joint[np.triu_indices(nobs, 1)])
    return corrsum, indicators_joint


def correlation_sums(indicators, max_dim):
    """
    Calculate all correlation sums for embedding dimensions 1:max_dim

    Parameters
    ----------
    indicators : ndarray
        matrix of distance threshold indicators
    max_dim : int
        maximum embedding dimension

    Returns
    -------
    corrsums : ndarray
        The correlation sums for the embedding dimensions 1, ..., max_dim,
        of shape (1, max_dim).
    """

    corrsums = np.zeros((1, max_dim))

    corrsums[0, 0], indicators = correlation_sum(indicators, 1)
    for i in range(1, max_dim):
        corrsums[0, i], indicators = correlation_sum(indicators, 2)

    return corrsums


def _var(indicators, max_dim):
    """
    Calculate the variance of a BDS effect

    Parameters
    ----------
    indicators : ndarray
        2d array of distance threshold indicators
    max_dim : int
        maximum embedding dimension

    Returns
    -------
    variances : ndarray
        Variance of the BDS effect for each embedding dimension from 2 to
        max_dim.
    k : float
        Intermediate probability estimate used in the variance calculation.
    """
    nobs = len(indicators)
    corrsum_1dim, _ = correlation_sum(indicators, 1)
    k = ((indicators.sum(1)**2).sum() - 3*indicators.sum() +
         2*nobs) / (nobs * (nobs - 1) * (nobs - 2))

    variances = np.zeros((1, max_dim - 1))

    for embedding_dim in range(2, max_dim + 1):
        tmp = 0
        for j in range(1, embedding_dim):
            tmp += (k**(embedding_dim - j))*(corrsum_1dim**(2 * j))
        variances[0, embedding_dim-2] = 4 * (
            k**embedding_dim +
            2 * tmp +
            ((embedding_dim - 1)**2) * (corrsum_1dim**(2 * embedding_dim)) -
            (embedding_dim**2) * k * (corrsum_1dim**(2 * embedding_dim - 2)))

    return variances, k


@_returns_python_scalars
def bds(x, max_dim=2, epsilon=None, distance=1.5):
    """
    BDS Test Statistic for Independence of a Time Series

    Parameters
    ----------
    x : array_like
        Observations of time series for which bds statistics is calculated.
        Must not contain NaN or inf values.

        .. versionchanged:: 0.16.0

           NaN or inf values raise a MissingDataError, and a constant x raises
           a ValueError if epsilon is not given. A statistic of 0 with a
           p-value of 1 was returned.
    max_dim : int, optional
        The maximum embedding dimension.
    epsilon : float, optional
        The threshold distance to use in calculating the correlation sum.
        If not provided, computed as ``distance`` times the standard
        deviation of ``x``.
    distance : float, optional
        Specifies the distance multiplier to use when computing the test
        statistic if epsilon is omitted.

    Returns
    -------
    bds_stat : float or ndarray
        The BDS statistic for each embedding dimension 2, ..., max_dim, of
        shape (max_dim - 1,). It is a float if max_dim is 2.

        .. versionchanged:: 0.16.0

           A float if max_dim is 2. It was a 0-dimensional array.
    pvalue : float or ndarray
        The p-values associated with the BDS statistic, of the same shape
        as ``bds_stat``.

    Notes
    -----
    The null hypothesis of the test statistic is for an independent and
    identically distributed (i.i.d.) time series, and an unspecified
    alternative hypothesis.

    This test is often used as a residual diagnostic.

    The calculation involves matrices of size (nobs, nobs), so this test
    will not work with very long datasets.

    Implementation conditions on the first m-1 initial values, which are
    required to calculate the m-histories:
    x_t^m = (x_t, x_{t-1}, ... x_{t-(m-1)})
    """
    x = array_like(x, "x", ndim=1)
    if not np.isfinite(x).all():
        raise MissingDataError("x must contain only finite values, NaNs or infs found.")
    nobs_full = len(x)

    if max_dim < 2 or max_dim >= nobs_full:
        raise ValueError("Maximum embedding dimension must be in the range"
                         f" [2,len(x)-1]. Got {max_dim:d}.")

    # Cache the indicators
    indicators = distance_indicators(x, epsilon, distance)

    # Get estimates of m-dimensional correlation integrals
    corrsum_mdims = correlation_sums(indicators, max_dim)

    # Get variance of effect
    variances, k = _var(indicators, max_dim)
    stddevs = np.sqrt(variances)

    bds_stats = np.zeros((1, max_dim - 1))
    pvalues = np.zeros((1, max_dim - 1))
    for embedding_dim in range(2, max_dim+1):
        ninitial = (embedding_dim - 1)
        nobs = nobs_full - ninitial

        # Get estimates of 1-dimensional correlation integrals
        # (see Kanzler footnote 10 for why indicators are truncated)
        corrsum_1dim, _ = correlation_sum(indicators[ninitial:, ninitial:], 1)
        corrsum_mdim = corrsum_mdims[0, embedding_dim - 1]

        # Get the intermediate values for the statistic
        effect = corrsum_mdim - (corrsum_1dim**embedding_dim)
        sd = stddevs[0, embedding_dim - 2]

        # Calculate the statistic: bds_stat ~ N(0,1)
        bds_stats[0, embedding_dim - 2] = np.sqrt(nobs) * effect / sd

        # Calculate the p-value (two-tailed test)
        pvalue = 2*stats.norm.sf(np.abs(bds_stats[0, embedding_dim - 2]))
        pvalues[0, embedding_dim - 2] = pvalue

    return np.squeeze(bds_stats), np.squeeze(pvalues)
