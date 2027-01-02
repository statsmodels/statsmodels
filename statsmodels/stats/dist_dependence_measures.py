"""
Distance dependence measure and the dCov test

Implementation of Székely et al. (2007) calculation of distance
dependence statistics, including the Distance covariance (dCov) test
for independence of random vectors of arbitrary length.

Author: Ron Itzikovitch

References
----------
.. Szekely, G.J., Rizzo, M.L., and Bakirov, N.K. (2007)
   "Measuring and testing dependence by correlation of distances".
   Annals of Statistics, Vol. 35 No. 6, pp. 2769-2794.

"""

from typing import NamedTuple
import warnings

import numpy as np
from scipy.spatial.distance import pdist, squareform
from scipy.stats import norm

from statsmodels._deprecated_names import deprecated_getattr
from statsmodels.tools._decorators import _returns_python_scalars
from statsmodels.tools._validation import array_like, match_by_labels, string_like
from statsmodels.tools.rng_qrng import check_random_state
from statsmodels.tools.sm_exceptions import _stacklevel_outside_statsmodels


class DistDependStat(NamedTuple):
    """
    Result of :func:`distance_statistics`.

    Parameters
    ----------
    test_statistic : float
        The "basic" test statistic (i.e., the one used when the `emp`
        method is chosen when calling ``distance_covariance_test()``).
    distance_correlation : float
        The distance correlation between `x` and `y`, 0 if `x` or `y` is
        constant.
    distance_covariance : float
        The distance covariance of `x` and `y`.
    dvar_x : float
        The distance variance of `x`.
    dvar_y : float
        The distance variance of `y`.
    S : float
        The mean of the euclidean distances in `x` multiplied by those
        of `y`. Mostly used internally.
    """

    test_statistic: float
    distance_correlation: float
    distance_covariance: float
    dvar_x: float
    dvar_y: float
    S: float


def _match_observations(x, y, func):
    """Pair the observations (rows) of x and y"""
    m = match_by_labels(x, y, names=["x", "y"], func=func, stacklevel=None)
    return m.arrays


def _as_observations(value, name, dist):
    """
    value as a 2-d float array, or as given where only its rows are counted
    """
    try:
        return array_like(
            value, name, dtype=np.floating, mindim=2, allow_complex=False
        )
    except (TypeError, ValueError):
        arr = np.asarray(value)
        if dist is None or arr.dtype.kind not in "OSU" or arr.ndim not in (1, 2):
            raise
        warnings.warn(
            f"Non-numeric {name} is deprecated and will raise a ValueError in "
            f"statsmodels 0.18. Only the number of observations in {name} is "
            f"used with {name}_dist. Pass {name}=np.arange(n) instead.",
            FutureWarning,
            stacklevel=_stacklevel_outside_statsmodels(),
        )
        return arr


def _as_arrays(x, y):
    # converted as in distance_statistics, so that it does not pair them again
    x = array_like(x, "x", dtype=np.floating, mindim=2, allow_complex=False)
    y = array_like(y, "y", dtype=np.floating, mindim=2, allow_complex=False)
    return x, y


@_returns_python_scalars
def distance_covariance_test(x, y, B=None, method="auto", rng=None):
    r"""
    The Distance Covariance (dCov) test

    Apply the Distance Covariance (dCov) test of independence to `x` and `y`.
    This test was introduced in [1]_, and is based on the distance covariance
    statistic. The test is applicable to random vectors of arbitrary length
    (see the notes section for more details).

    Parameters
    ----------
    x : array_like, 1-D or 2-D
        If `x` is 1-D than it is assumed to be a vector of observations of a
        single random variable. If `x` is 2-D than the rows should be
        observations and the columns are treated as the components of a
        random vector, i.e., each column represents a different component of
        the random vector `x`.
    y : array_like, 1-D or 2-D
        Same as `x`, but only the number of observation has to match that of
        `x`. If `y` is 2-D note that the number of columns of `y` (i.e., the
        number of components in the random vector) does not need to match
        the number of columns in `x`.
    B : int, optional
        The number of iterations to perform when evaluating the null
        distribution of the test statistic when the `emp` method is
        applied (see below). if `B` is `None` than as in [1]_ we set
        `B` to be ``B = 200 + 5000/n``, where `n` is the number of
        observations.
    method : {'auto', 'emp', 'asym'}, optional
        The method by which to obtain the p-value for the test.

        - `auto` : Default method. The number of observations will be used to
          determine the method.
        - `emp` : Empirical evaluation of the p-value using permutations of
          the rows of `y` to obtain the null distribution (see Notes).
        - `asym` : An asymptotic approximation of the distribution of the test
          statistic is used to find the p-value.

    rng : int, array_like of int, numpy.random.Generator, numpy.random.RandomState, optional
        If `rng` is None, a new ``Generator`` is created using fresh
        entropy from the operating system. If `rng` is an int or array
        of ints, a new ``Generator`` is created, seeded with `rng`. If
        `rng` is already a ``Generator`` or ``RandomState`` instance,
        that instance is used.

    Returns
    -------
    test_statistic : float
        The value of the test statistic used in the test.
    pval : float
        The p-value. The `emp` p-value is at least ``1 / (B + 1)``.
    chosen_method : str
        The method that was used to obtain the p-value. Mostly relevant when
        the function is called with `method='auto'`.

    Notes
    -----
    The test applies to random vectors of arbitrary dimensions, i.e., `x`
    can be a 1-D vector of observations for a single random variable while
    `y` can be a `k` by `n` 2-D array (where `k > 1`). In other words, it
    is also possible for `x` and `y` to both be 2-D arrays and have the
    same number of rows (observations) while differing in the number of
    columns.

    As noted in [1]_ the statistics are sensitive to all types of departures
    from independence, including nonlinear or nonmonotone dependence
    structure.

    The `emp` method computes the test statistics :math:`T^*_b`,
    :math:`b = 1, \ldots, B`, of `x` and `B` random permutations of the rows
    of `y`. Under independence, the data are one more random arrangement of
    the rows of `y`, so their statistic :math:`T` is counted among the
    :math:`B + 1` statistics, and the p-value is

    .. math::

       p = \frac{1 + \#\{b : T^*_b \geq T\}}{1 + B}.

    It is never 0. Its smallest value is :math:`1 / (B + 1)`, when no
    permutation gives a statistic as large as :math:`T`, and it is 1 when
    none gives a smaller one.

    .. versionchanged:: 0.16.0

       The `emp` p-value is :math:`(1 + \#\{b : T^*_b \geq T\}) / (1 + B)`.
       It was :math:`\#\{b : T^*_b \geq T\} / B`, and when that was 0 or 1,
       the function warned and returned the asymptotic p-value instead.

    If `x` or `y` is constant, its distance variance is 0 and `x` and `y`
    are independent. Both methods then return a test statistic of 0 and a
    p-value of 1, without a warning. This agrees with the distance
    correlation of 0 of constant input (see :func:`distance_correlation`),
    and 1 is the exact permutation p-value, since every permutation of the
    rows of `y` gives the same statistic.

    .. versionchanged:: 0.16.0

       Constant `x` or `y` gives a test statistic of 0 and a p-value of 1.
       The asymptotic method returned nan for both, and the empirical
       method warned and fell back to the asymptotic p-value, nan.

    References
    ----------
    .. [1] Szekely, G.J., Rizzo, M.L., and Bakirov, N.K. (2007)
       "Measuring and testing dependence by correlation of distances".
       Annals of Statistics, Vol. 35 No. 6, pp. 2769-2794.

    Examples
    --------
    >>> import numpy as np
    >>> from statsmodels.stats.dist_dependence_measures import (
    ...     distance_covariance_test)
    >>> rng = np.random.default_rng(12345)
    >>> data = rng.random((1000, 10))
    >>> x, y = data[:, :3], data[:, 3:]
    >>> x.shape
    (1000, 3)
    >>> y.shape
    (1000, 7)

    The result is the test statistic, the p-value and the method that was used.

    >>> distance_covariance_test(x, y)
    (0.9947, 0.3199, 'asym')
    """
    x, y = _match_observations(x, y, "distance_covariance_test")
    # a 1-d x or y is a single variable, a column
    x = array_like(x, "x", dtype=np.floating, mindim=2)
    y = array_like(y, "y", dtype=np.floating, mindim=2)
    if x.shape[0] != y.shape[0]:
        raise ValueError("x and y must have the same number of observations (rows).")

    method = string_like(
        method, "method", options=("auto", "emp", "asym"), lower=False
    )

    n = x.shape[0]
    stats = distance_statistics(x, y)

    if (method == "auto" and n <= 500) or method == "emp":
        chosen_method = "emp"
    else:  # method == "asym", or method == "auto" and n > 500
        chosen_method = "asym"

    if stats.dvar_x == 0 or stats.dvar_y == 0:
        # A constant x or y is independent of the other. Every permutation of
        # y gives the statistic 0, so the exact permutation p-value is 1.
        return np.float64(0.0), np.float64(1.0), chosen_method

    if chosen_method == "emp":
        rng = check_random_state(rng)
        test_statistic, pval = _empirical_pvalue(x, y, B, n, stats, rng)
    else:
        test_statistic, pval = _asymptotic_pvalue(stats)

    return test_statistic, pval, chosen_method


def _empirical_pvalue(x, y, B, n, stats, rng):
    r"""
    Calculate the empirical p-value based on permutations of `y`'s rows

    Parameters
    ----------
    x : array_like, 1-D or 2-D
        If `x` is 1-D than it is assumed to be a vector of observations of a
        single random variable. If `x` is 2-D than the rows should be
        observations and the columns are treated as the components of a
        random vector, i.e., each column represents a different component of
        the random vector `x`.
    y : array_like, 1-D or 2-D
        Same as `x`, but only the number of observation has to match that of
        `x`. If `y` is 2-D note that the number of columns of `y` (i.e., the
        number of components in the random vector) does not need to match
        the number of columns in `x`.
    B : int
        The number of iterations when evaluating the null distribution.
    n : int
        Number of observations found in each of `x` and `y`.
    stats : DistDependStat
        The result obtained from calling ``distance_statistics(x, y)``.
    rng : int, array_like of int, numpy.random.Generator, numpy.random.RandomState, optional
        If `rng` is None, a new ``Generator`` is created using fresh
        entropy from the operating system. If `rng` is an int or array
        of ints, a new ``Generator`` is created, seeded with `rng`. If
        `rng` is already a ``Generator`` or ``RandomState`` instance,
        that instance is used.

    Returns
    -------
    test_statistic : float
        The empirical test statistic.
    pval : float
        The empirical p-value.

    """
    B = int(B) if B else int(np.floor(200 + 5000 / n))
    empirical_dist = _get_test_statistic_distribution(x, y, B, rng)
    # The data are one of the B + 1 equally likely arrangements under the
    # null, so the p-value counts them too and is never 0
    n_extreme = np.count_nonzero(empirical_dist >= stats.test_statistic)
    pval = np.float64((1 + n_extreme) / (1 + B))
    test_statistic = stats.test_statistic
    if np.isnan(test_statistic):
        # no permutation is counted against nan, which is not evidence
        pval = np.float64(np.nan)

    return test_statistic, pval


def _asymptotic_pvalue(stats):
    r"""
    Calculate the p-value using an asymptotic approximation of the null distribution

    Parameters
    ----------
    stats : DistDependStat
        The result obtained from calling ``distance_statistics(x, y)``.

    Returns
    -------
    test_statistic : float
        The test statistic.
    pval : float
        The asymptotic p-value.

    """
    test_statistic = np.sqrt(np.divide(stats.test_statistic, stats.S))
    # (1 - norm.cdf(t)) * 2 loses the upper tail to cancellation
    pval = 2 * norm.sf(test_statistic)

    return test_statistic, pval


def _get_test_statistic_distribution(x, y, B, rng):
    r"""
    Compute the empirical distribution of the test statistic under permutation

    Parameters
    ----------
    x : array_like, 1-D or 2-D
        If `x` is 1-D than it is assumed to be a vector of observations of a
        single random variable. If `x` is 2-D than the rows should be
        observations and the columns are treated as the components of a
        random vector, i.e., each column represents a different component of
        the random vector `x`.
    y : array_like, 1-D or 2-D
        Same as `x`, but only the number of observation has to match that of
        `x`. If `y` is 2-D note that the number of columns of `y` (i.e., the
        number of components in the random vector) does not need to match
        the number of columns in `x`.
    B : int
        The number of iterations to perform when evaluating the null
        distribution.
    rng : int, array_like of int, numpy.random.Generator, numpy.random.RandomState, optional
        If `rng` is None, a new ``Generator`` is created using fresh
        entropy from the operating system. If `rng` is an int or array
        of ints, a new ``Generator`` is created, seeded with `rng`. If
        `rng` is already a ``Generator`` or ``RandomState`` instance,
        that instance is used.

    Returns
    -------
    emp_dist : ndarray
        The empirical distribution of the test statistic.

    """
    y = y.copy()
    emp_dist = np.zeros(B)
    x_dist = squareform(pdist(x, "euclidean"))
    for i in range(B):
        rng.shuffle(y)
        emp_dist[i] = distance_statistics(x, y, x_dist=x_dist).test_statistic

    return emp_dist


@_returns_python_scalars
def distance_statistics(x, y, x_dist=None, y_dist=None):
    r"""
    Calculate various distance dependence statistics

    Calculate several distance dependence statistics as described in [1]_.

    Parameters
    ----------
    x : array_like, 1-D or 2-D
        If `x` is 1-D than it is assumed to be a vector of observations of a
        single random variable. If `x` is 2-D than the rows should be
        observations and the columns are treated as the components of a
        random vector, i.e., each column represents a different component of
        the random vector `x`.
    y : array_like, 1-D or 2-D
        Same as `x`, but only the number of observation has to match that of
        `x`. If `y` is 2-D note that the number of columns of `y` (i.e., the
        number of components in the random vector) does not need to match
        the number of columns in `x`.
    x_dist : array_like, 2-D, optional
        A square 2-D array_like object whose values are the euclidean
        distances between `x`'s rows.
    y_dist : array_like, 2-D, optional
        A square 2-D array_like object whose values are the euclidean
        distances between `y`'s rows.

        .. deprecated:: 0.16.0

           Non-numeric `x` with `x_dist`, or `y` with `y_dist`, gives a
           ``FutureWarning`` and will raise a ``ValueError`` in statsmodels
           0.18.

    Returns
    -------
    DistDependStat
        A named tuple of distance dependence statistics. See
        :class:`DistDependStat` for the full list of fields.

    Notes
    -----
    .. versionchanged:: 0.16.0

       Complex ``x`` or ``y`` with a nonzero imaginary part is deprecated and gives a
       ``FutureWarning``. It will raise a ``TypeError`` after statsmodels 0.18 is
       released.

    References
    ----------
    .. [1] Szekely, G.J., Rizzo, M.L., and Bakirov, N.K. (2007)
       "Measuring and testing dependence by correlation of distances".
       Annals of Statistics, Vol. 35 No. 6, pp. 2769-2794.

    Examples
    --------

    >>> import numpy as np
    >>> from statsmodels.stats.dist_dependence_measures import (
    ...     distance_statistics)
    >>> rng = np.random.default_rng(12345)
    >>> distance_statistics(rng.random(1000), rng.random(1000))
    DistDependStat(test_statistic=0.0894,
    distance_correlation=0.0456,
    distance_covariance=0.0095,
    dvar_x=0.2049, dvar_y=0.2098,
    S=0.1082)

    """
    x, y = _match_observations(x, y, "distance_statistics")
    # a 1-d x or y is a single variable, a column
    x = _as_observations(x, "x", x_dist)
    y = _as_observations(y, "y", y_dist)
    if x.shape[0] != y.shape[0]:
        raise ValueError("x and y must have the same number of observations (rows).")

    n = x.shape[0]

    if x_dist is not None:
        a = np.asarray(x_dist)
    else:
        a = squareform(pdist(x, "euclidean"))
    if y_dist is not None:
        b = np.asarray(y_dist)
    else:
        b = squareform(pdist(y, "euclidean"))

    a_row_means = a.mean(axis=0, keepdims=True)
    b_row_means = b.mean(axis=0, keepdims=True)
    a_col_means = a.mean(axis=1, keepdims=True)
    b_col_means = b.mean(axis=1, keepdims=True)
    a_mean = a.mean()
    b_mean = b.mean()

    A = a - a_row_means - a_col_means + a_mean
    B = b - b_row_means - b_col_means + b_mean

    S = a_mean * b_mean
    dcov = np.sqrt(np.multiply(A, B).mean())
    dvar_x = np.sqrt(np.multiply(A, A).mean())
    dvar_y = np.sqrt(np.multiply(B, B).mean())
    if dvar_x == 0 or dvar_y == 0:
        # The distance variance of a constant is 0, and the distance
        # correlation is then defined as 0 [1]_.
        dcor = np.float64(0.0)
    else:
        dcor = dcov / np.sqrt(dvar_x * dvar_y)

    test_statistic = n * dcov**2

    return DistDependStat(
        test_statistic=test_statistic,
        distance_correlation=dcor,
        distance_covariance=dcov,
        dvar_x=dvar_x,
        dvar_y=dvar_y,
        S=S,
    )


@_returns_python_scalars
def distance_covariance(x, y):
    r"""
    Distance covariance

    Calculate the empirical distance covariance as described in [1]_.

    Parameters
    ----------
    x : array_like, 1-D or 2-D
        If `x` is 1-D than it is assumed to be a vector of observations of a
        single random variable. If `x` is 2-D than the rows should be
        observations and the columns are treated as the components of a
        random vector, i.e., each column represents a different component of
        the random vector `x`.
    y : array_like, 1-D or 2-D
        Same as `x`, but only the number of observation has to match that of
        `x`. If `y` is 2-D note that the number of columns of `y` (i.e., the
        number of components in the random vector) does not need to match
        the number of columns in `x`.

    Returns
    -------
    float
        The empirical distance covariance between `x` and `y`.

    References
    ----------
    .. [1] Szekely, G.J., Rizzo, M.L., and Bakirov, N.K. (2007)
       "Measuring and testing dependence by correlation of distances".
       Annals of Statistics, Vol. 35 No. 6, pp. 2769-2794.

    Examples
    --------

    >>> import numpy as np
    >>> from statsmodels.stats.dist_dependence_measures import (
    ...     distance_covariance)
    >>> rng = np.random.default_rng(12345)
    >>> distance_covariance(rng.random(1000), rng.random(1000))
    0.0095

    """
    x, y = _match_observations(x, y, "distance_covariance")
    return distance_statistics(*_as_arrays(x, y)).distance_covariance


def distance_variance(x):
    r"""
    Distance variance

    Calculate the empirical distance variance as described in [1]_.

    Parameters
    ----------
    x : array_like, 1-D or 2-D
        If `x` is 1-D than it is assumed to be a vector of observations of a
        single random variable. If `x` is 2-D than the rows should be
        observations and the columns are treated as the components of a
        random vector, i.e., each column represents a different component of
        the random vector `x`.

    Returns
    -------
    float
        The empirical distance variance of `x`.

    References
    ----------
    .. [1] Szekely, G.J., Rizzo, M.L., and Bakirov, N.K. (2007)
       "Measuring and testing dependence by correlation of distances".
       Annals of Statistics, Vol. 35 No. 6, pp. 2769-2794.

    Examples
    --------

    >>> import numpy as np
    >>> from statsmodels.stats.dist_dependence_measures import (
    ...     distance_variance)
    >>> rng = np.random.default_rng(12345)
    >>> distance_variance(rng.random(1000))
    0.2049

    """
    return distance_covariance(x, x)


@_returns_python_scalars
def distance_correlation(x, y):
    r"""
    Distance correlation

    Calculate the empirical distance correlation as described in [1]_.
    This statistic is analogous to product-moment correlation and describes
    the dependence between `x` and `y`, which are random vectors of
    arbitrary length. The statistics' values range between 0 (implies
    independence) and 1 (implies complete dependence).

    Parameters
    ----------
    x : array_like, 1-D or 2-D
        If `x` is 1-D than it is assumed to be a vector of observations of a
        single random variable. If `x` is 2-D than the rows should be
        observations and the columns are treated as the components of a
        random vector, i.e., each column represents a different component of
        the random vector `x`.
    y : array_like, 1-D or 2-D
        Same as `x`, but only the number of observation has to match that of
        `x`. If `y` is 2-D note that the number of columns of `y` (i.e., the
        number of components in the random vector) does not need to match
        the number of columns in `x`.

    Returns
    -------
    float
        The empirical distance correlation between `x` and `y`. It is 0 if
        `x` or `y` is constant, so that its distance variance is 0, as
        defined in [1]_.

        .. versionchanged:: 0.16.0

           Constant `x` or `y` gives 0 instead of nan.

    References
    ----------
    .. [1] Szekely, G.J., Rizzo, M.L., and Bakirov, N.K. (2007)
       "Measuring and testing dependence by correlation of distances".
       Annals of Statistics, Vol. 35 No. 6, pp. 2769-2794.

    Examples
    --------

    >>> import numpy as np
    >>> from statsmodels.stats.dist_dependence_measures import (
    ...     distance_correlation)
    >>> rng = np.random.default_rng(12345)
    >>> distance_correlation(rng.random(1000), rng.random(1000))
    0.0456

    """
    x, y = _match_observations(x, y, "distance_correlation")
    return distance_statistics(*_as_arrays(x, y)).distance_correlation


# statsmodels 0.15 had these, deprecated until 0.18
__getattr__ = deprecated_getattr(
    __name__,
    {
        "HypothesisTestWarning": (
            "statsmodels.tools.sm_exceptions:HypothesisTestWarning"
        ),
    },
)
