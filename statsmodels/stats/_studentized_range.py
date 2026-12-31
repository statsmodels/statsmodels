"""Fast p-values and critical values of the studentized range distribution

`scipy.stats.studentized_range` computes a new double integral for every value.
The functions here share most of the work between all pairs of a multiple
comparison, which have the same number of groups.
"""

from functools import lru_cache

import numpy as np
from scipy import optimize, stats
from scipy.special import gammainc, ndtr

# SciPy uses the limit distribution, which is fast, from this df on
_MAX_DF = 1e5


@lru_cache(maxsize=16)
def _range_nodes(k, df):
    """
    Nodes and probability weights for the range of k standard normal variables

    The studentized range is ``R / S``, where R is the range and ``df * S**2``
    has a chi-square distribution with df degrees of freedom, so that ::

        P(R / S > q) = E[P(S < R / q)] = E[gammainc(df / 2, df * (R / q)**2 / 2)]

    The distribution of R depends only on k. Its density is ::

        k * (k - 1) / (2 * pi) * exp(-r**2 / 4)
            * int exp(-u**2) * (Phi(u + r / 2) - Phi(u - r / 2))**(k - 2) du

    The integrals over u and over log(r) use the trapezoidal rule, which
    converges exponentially for these smooth integrands.

    Parameters
    ----------
    k : int
        Number of groups, at least 2.
    df : float
        The largest degrees of freedom that the nodes are used for.

    Returns
    -------
    r : ndarray
        The nodes.
    weights : ndarray
        The probability weight of each node.
    """
    # The standard deviation of log(S) is close to 1 / sqrt(2 * df)
    step = min(0.04, 0.5 / np.sqrt(df))
    # P(R > 60) < 1e-300, and P(R < r) is below exp(-40) at the lower end
    r = np.exp(np.arange(np.log(60), -40 / (k - 1) - 1, -step))
    # The integrand is symmetric in u
    u = 0.1 * np.arange(66)
    u_weights = 0.2 * np.exp(-(u**2))
    u_weights[0] /= 2
    half = r[:, None] / 2
    inner = (ndtr(u + half) - ndtr(u - half)) ** (k - 2) @ u_weights
    weights = k * (k - 1) / (2 * np.pi) * np.exp(-(r**2) / 4) * inner * r * step
    return r, weights


def _sf(q, df, r, weights):
    """Survival function for scalar q and df, given the nodes for the range"""
    return min(gammainc(df / 2, df * (r / q) ** 2 / 2) @ weights, 1.0)


def _studentized_range_sf(q, k, df):
    """
    Survival function of the studentized range distribution

    Parameters
    ----------
    q : array_like
        Values of the studentized range.
    k : int
        Number of groups.
    df : array_like
        Degrees of freedom, broadcast against q.

    Returns
    -------
    float or ndarray
        The probability of a larger studentized range. This is
        ``scipy.stats.studentized_range.sf(q, k, df)``, but accurate also if
        the probability is tiny.
    """
    q, df = np.broadcast_arrays(np.asarray(q, float), np.asarray(df, float))
    # SciPy also handles the degenerate values, for example nan
    fast = (k >= 2) & (q > 0) & (df > 0) & (df < _MAX_DF)
    res = np.empty(q.shape)
    res[~fast] = stats.studentized_range.sf(q[~fast], k, df[~fast])
    if fast.any():
        nodes = _range_nodes(k, df[fast].max())
        res[fast] = [
            _sf(q_i, df_i, *nodes) for q_i, df_i in zip(q[fast], df[fast], strict=True)
        ]
    return res[()]


def _studentized_range_isf(p, k, df):
    """
    Inverse survival function of the studentized range distribution

    Parameters
    ----------
    p : float
        Probability of a larger studentized range.
    k : int
        Number of groups.
    df : array_like
        Degrees of freedom.

    Returns
    -------
    float or ndarray
        The critical values, ``scipy.stats.studentized_range.isf(p, k, df)``.
    """
    df = np.asarray(df, float)
    fast = (k >= 2) & (0 < p < 1) & (df > 0) & (df < _MAX_DF)
    res = np.empty(df.shape)
    res[~fast] = stats.studentized_range.ppf(1 - p, k, df[~fast])
    if fast.any():
        nodes = _range_nodes(k, df[fast].max())

        def excess(q, df_i):
            return _sf(q, df_i, *nodes) - p

        crit = []
        for df_i in df[fast]:
            upper = 8.0
            while excess(upper, df_i) > 0:
                upper *= 2
            crit.append(optimize.brentq(excess, 1e-10, upper, args=(df_i,)))
        res[fast] = crit
    return res[()]
