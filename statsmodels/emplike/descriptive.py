"""
Empirical likelihood inference on descriptive statistics

This module conducts hypothesis tests and constructs confidence
intervals for the mean, variance, skewness, kurtosis and correlation.

If matplotlib is installed, this module can also generate multivariate
confidence region plots as well as mean-variance contour plots.

See _OptFuncts docstring for technical details and optimization variable
definitions.

References
----------
Owen, A. (2001). "Empirical Likelihood." Chapman and Hall
"""

import functools
import itertools
import numbers
from typing import NamedTuple
import warnings

import numpy as np
import pandas as pd
from scipy import optimize
from scipy.special import logsumexp
from scipy.stats import chi2, kurtosis, norm, skew

from statsmodels.graphics import utils
from statsmodels.tools._decorators import _returns_python_scalars
from statsmodels.tools._validation import (
    array_like,
    bool_like,
    is_int_like,
    match_by_labels,
)
from statsmodels.tools._validation.validation import _check_complex
from statsmodels.tools.sm_exceptions import (
    ConvergenceWarning,
    _stacklevel_outside_statsmodels,
)


class EmpLikeTestResult(NamedTuple):
    """
    Result of an empirical likelihood hypothesis test.

    Returned by the ``test_*`` methods of
    :class:`~statsmodels.emplike.descriptive.DescStatUV` and
    :class:`~statsmodels.emplike.descriptive.DescStatMV`, and by
    :meth:`statsmodels.emplike.originregress.OriginResults.el_test`.

    Parameters
    ----------
    llr : float
        -2 times the log-likelihood ratio, the test statistic.
    pvalue : float
        The p-value of the test statistic.
    weights : ndarray or None
        The observation weights that maximize the likelihood under the
        null hypothesis.
    """

    llr: float
    pvalue: float
    weights: np.ndarray | None


def _warn_not_converged(warnflag, optimizer, nuisance):
    """
    Warn if the optimization over the nuisance parameters did not converge

    A nonzero `warnflag` of the scipy optimizer means that it stopped before
    it converged, so that the statistic, the smallest value found, may be too
    large.
    """
    if warnflag:
        warnings.warn(
            f"The {optimizer} optimization over {nuisance} did not converge, "
            "so the statistic may be too large and the p-value too small.",
            ConvergenceWarning,
            stacklevel=_stacklevel_outside_statsmodels(),
        )


def _warn_newton(nuisance):
    """
    Warn if the Newton iteration did not converge at the smallest statistic

    No weights that meet the hypothesis were found at the nuisance parameters
    of the smallest statistic, so that it is not an empirical likelihood
    ratio statistic.
    """
    warnings.warn(
        "The Newton iteration for the Lagrange multiplier did not converge at "
        f"the minimum over {nuisance}, so the weights do not meet the "
        "hypothesis and the statistic may be wrong.",
        ConvergenceWarning,
        stacklevel=_stacklevel_outside_statsmodels(),
    )


def _log_star(z, nobs):
    """
    Owen's pseudo-logarithm, log extended below 1 / nobs by a quadratic

    The quadratic has the value and the first two derivatives of the log at
    1 / nobs, so that the function is concave and defined everywhere.
    """
    out = np.empty_like(z)
    small = z < 1.0 / nobs
    out[~small] = np.log(z[~small])
    nz = nobs * z[small]
    out[small] = np.log(1.0 / nobs) - 1.5 + nz * (2.0 - nz / 2)
    return out


def _warn_return_weights(name):
    """Emit the ``return_weights`` variable-arity FutureWarning for ``name``."""
    warnings.warn(
        f"{name} currently returns a plain tuple whose length depends on the "
        "return_weights argument. In release 0.17.0 or after July 2027, "
        "whichever is later, the default behavior will switch to always "
        "returning an EmpLikeTestResult NamedTuple. Set result_object=True "
        "to switch now, or result_object=False to keep the current behavior "
        "and silence this warning.",
        FutureWarning,
        stacklevel=_stacklevel_outside_statsmodels(),
    )


def _legacy_arg(value, name, convert, legacy, expected):
    """
    Convert an argument, accepting a form that worked before with a warning

    Parameters
    ----------
    value : object
        The argument.
    name : str
        The name of the argument, used in the warning.
    convert : callable
        The conversion of the valid forms.  It raises a TypeError or a
        ValueError for any other form.
    legacy : callable
        The conversion used before 0.16.0, restricted to the forms that gave
        the same result as a valid form.  It raises a TypeError or a
        ValueError for any other form.
    expected : str
        The valid forms, used in the warning.

    Returns
    -------
    object
        The converted argument.  A form that only `legacy` accepts issues a
        FutureWarning; a form that neither accepts raises the error of
        `convert`.
    """
    try:
        return convert(value)
    except (TypeError, ValueError) as exc:
        error = exc
    try:
        converted = legacy(value)
    except (TypeError, ValueError):
        raise error from None
    warnings.warn(
        f"Passing {name} in this form is deprecated and will raise a "
        f"{type(error).__name__} after statsmodels 0.18 is released.  Pass "
        f"{expected} instead.",
        FutureWarning,
        stacklevel=_stacklevel_outside_statsmodels(),
    )
    return converted


def _legacy_number(value, sequences=True):
    """
    Return the single number or bool that value holds as a float

    Arithmetic and comparisons used such a value as that number before 0.16.0.
    Lists and tuples are accepted only if `sequences`, and other containers,
    such as a Series, not at all: they failed or gave a different result.
    """
    types = (numbers.Real, np.bool_, np.number, np.ndarray)
    if sequences:
        types += (list, tuple)
    arr = np.asarray(value) if isinstance(value, types) else None
    if arr is None or arr.dtype.kind not in "biuf":
        raise TypeError("value is not a single real number")
    # item raises a ValueError unless arr holds a single value
    return float(arr.item())


def _int_positions(param_nums):
    """
    Convert param_nums to a 1-d array of integers

    Parameters
    ----------
    param_nums : array_like of int
        The positions of the tested parameters.

    Returns
    -------
    ndarray
        The positions as a 1-d integer array.
    """
    param_nums = array_like(param_nums, "param_nums", dtype=None, ndim=1)
    if not all(is_int_like(val, strict=True) for val in param_nums):
        raise TypeError(f"param_nums must contain integers, got {param_nums}")
    return param_nums


def _check_test_values(b0_vals, param_nums, nparams, first=0, broadcast=False):
    """
    Validate the hypothesized values and positions of a parameter test

    Parameters
    ----------
    b0_vals : array_like
        The hypothesized values, one for each entry of `param_nums`.
    param_nums : array_like of int
        The distinct positions of the tested parameters.  Negative positions
        count from the end.
    nparams : int
        The number of parameters.
    first : int, optional
        The first position that can be tested.
    broadcast : bool, optional
        If True, a single value in `b0_vals` is used for every tested
        parameter with a FutureWarning.  If False, this raises.

    Returns
    -------
    b0_vals : ndarray
        The hypothesized values as a 1-d float array.
    param_nums : ndarray
        The positions as a 1-d integer array.
    """
    b0_vals = array_like(b0_vals, "b0_vals", ndim=1)
    param_nums = _int_positions(param_nums)
    positions = np.where(param_nums < 0, param_nums + nparams, param_nums)
    if (
        positions.size == 0
        or np.any(positions < first)
        or np.any(positions >= nparams)
        or np.unique(positions).size != positions.size
    ):
        raise ValueError(
            f"param_nums must be distinct positions from {first} to "
            f"{nparams - 1} (negative positions count from the end), got "
            f"{param_nums}"
        )
    if broadcast and b0_vals.size == 1 and param_nums.size > 1:
        warnings.warn(
            "Using a single value of b0_vals for every entry of param_nums is "
            "deprecated and will raise a ValueError after statsmodels 0.18 is "
            "released.  Pass one value for each entry of param_nums.",
            FutureWarning,
            stacklevel=_stacklevel_outside_statsmodels(),
        )
        b0_vals = np.repeat(b0_vals, param_nums.size)
    if b0_vals.size != param_nums.size:
        raise ValueError(
            f"b0_vals must have one value for each entry of param_nums, got "
            f"{b0_vals.size} values for {param_nums.size} entries"
        )
    return b0_vals, param_nums


def _hull_margin(est_vect):
    """
    The largest smallest weight, times nobs, of weights that average to 0

    Parameters
    ----------
    est_vect : ndarray
        The estimating equations, one row for each observation.

    Returns
    -------
    float
        The largest ``s`` such that weights ``u / nobs`` with ``u >= s`` and
        ``mean(u) = 1`` give a weighted mean of the rows of 0.  It is at most
        1, positive if 0 is in the relative interior of the convex hull of
        the rows, and 0 or negative otherwise.  It is -inf if no weights,
        negative or not, give a mean of 0.

    Notes
    -----
    A linear program finds ``s``, with ``u = v + s`` and ``v >= 0``, subject
    to ``mean(u) = 1`` and ``est_vect.T @ u = 0``.  Each column is scaled by
    its largest absolute value, so that ``s`` does not depend on the units
    of the data.
    """
    nobs, k = est_vect.shape
    scale = np.max(np.abs(est_vect), axis=0)
    scale[scale == 0] = 1.0
    scaled = est_vect / scale
    a_eq = np.empty((k + 1, nobs + 1))
    a_eq[0, :nobs] = 1.0 / nobs
    a_eq[0, nobs] = 1.0
    a_eq[1:, :nobs] = scaled.T
    a_eq[1:, nobs] = scaled.sum(0)
    b_eq = np.zeros(k + 1)
    b_eq[0] = 1.0
    cost = np.zeros(nobs + 1)
    cost[nobs] = -1.0
    bounds = [(0, None)] * nobs + [(None, 1)]
    res = optimize.linprog(cost, A_eq=a_eq, b_eq=b_eq, bounds=bounds, method="highs")
    return -res.fun if res.status == 0 else -np.inf


def _inside_hull(est_vect):
    """
    Check whether 0 is strictly inside the convex hull of the rows of est_vect

    Parameters
    ----------
    est_vect : ndarray
        The estimating equations, one row for each observation.

    Returns
    -------
    bool
        True if 0 is in the relative interior of the convex hull of the rows.

    Notes
    -----
    A point is in the relative interior of the convex hull of finitely many
    points if, and only if, it is a convex combination of them with every
    weight positive, so that the margin of ``_hull_margin`` is positive.
    """
    # a margin below the precision of the solution counts as the boundary
    return _hull_margin(est_vect) > np.sqrt(np.finfo(float).eps)


def _bracket_limit(stat, estimate, bound):
    """
    Move a bound outward until it brackets a confidence limit

    Parameters
    ----------
    stat : callable
        The statistic less the critical value, a function of the parameter.
    estimate : float
        The estimate of the parameter, where `stat` is negative.
    bound : float
        The first bound.

    Returns
    -------
    float
        The first of `bound` and the bounds at 2, 4, ..., 1024 times its
        distance from `estimate` at which `stat` is positive, or the last of
        these if it is at none.
    """
    for _ in range(10):
        if stat(bound) > 0:
            break
        bound = estimate + 2 * (bound - estimate)
    return bound


def _feasible_means(endog, var):
    """
    Intervals of the means of weighted data with a given variance

    Parameters
    ----------
    endog : ndarray
        The data, 1-d.
    var : float
        The variance of the weighted data.

    Returns
    -------
    ndarray
        The lower and the upper ends of the intervals, in two columns.  These
        can be equal.  The only row is the middle of the range if the
        variance is not between 0 and its maximum.

    Notes
    -----
    With the mean m the variance is at most (max - m) * (m - min), and at
    least (b - m) * (m - a) for the neighboring observations a < m < b.  A
    variance that is small relative to the gaps between the observations thus
    leaves several intervals.
    """
    values = np.unique(endog)
    middle = (values[0] + values[-1]) / 2
    outer2 = ((values[-1] - values[0]) / 2) ** 2 - var
    if var <= 0 or outer2 <= 0:
        return np.array([[middle, middle]])
    outer = np.sqrt(outer2)
    center = (values[1:] + values[:-1]) / 2
    half = np.diff(values) / 2
    wide = half**2 > var
    root = np.sqrt(half[wide] ** 2 - var)
    low = np.append(middle - outer, center[wide] + root)
    upp = np.append(center[wide] - root, middle + outer)
    return np.column_stack((low, upp))[low <= upp]


def _line_sign(endog):
    """
    The sign of the slope of points on a line

    Parameters
    ----------
    endog : ndarray
        The data, with two columns that are not constant.

    Returns
    -------
    float
        1.0 or -1.0 if the points are on a line, the sign of its slope, and
        nan if they are not.  Every weighting of points on a line has the
        correlation of that sign.

    Notes
    -----
    The points are on a line if the standardized data have a rank of 1,
    which does not depend on the units.
    """
    std = (endog - endog.mean(0)) / endog.std(0)
    if np.linalg.matrix_rank(std) < 2:
        return float(np.sign(np.sum(std[:, 0] * std[:, 1])))
    return np.nan


def _concordance(x, y):
    """
    The common sign of the products of the differences of pairs

    Parameters
    ----------
    x, y : ndarray
        1-d arrays of the same length.

    Returns
    -------
    int
        1 if no product ``(x[i] - x[j]) * (y[i] - y[j])`` is negative and
        one is positive, -1 if no product is positive and one is negative,
        and 0 otherwise.

    Notes
    -----
    The weighted covariance of x and y is half the weighted sum of these
    products over all pairs, with the products of the weights.  If the
    result is 1 or -1, every positive weighting has a covariance of that
    sign, so that a covariance of 0 or of the other sign is impossible.
    No product is negative if, and only if, every y of a group of equal x is
    at least every y of the groups with a smaller x.
    """
    order = np.lexsort((y, x))
    x = x[order]
    y = y[order]
    start = np.flatnonzero(np.r_[True, x[1:] != x[:-1]])
    if start.size < 2:
        return 0
    low = np.minimum.reduceat(y, start)
    high = np.maximum.reduceat(y, start)
    increasing = np.all(np.maximum.accumulate(high)[:-1] <= low[1:])
    decreasing = np.all(np.minimum.accumulate(low)[:-1] >= high[1:])
    if increasing and not decreasing:
        return 1
    if decreasing and not increasing:
        return -1
    return 0


def _corr_start(endog, corr0):
    """
    Means and variances of positive weights with a given correlation

    Parameters
    ----------
    endog : ndarray
        The data, with two columns that are not constant.
    corr0 : float
        The correlation.

    Returns
    -------
    ndarray or None
        The means and the variances, in the order of the nuisance parameters
        of ``test_corr``, or None if this construction finds no such weights.

    Notes
    -----
    The weights mix equal weights with two observations whose differences
    have a product of the sign needed, so that their correlation is 1 or -1.
    One of the two is an observation with the smallest or the largest sum,
    or difference, of the standardized variables, and the other has the
    largest product with it.  The correlation of the mixture moves from the
    sample correlation towards 1 or -1 as the share of the pair grows, and a
    root finder chooses the share.  Every weight is positive, so that the
    estimating equations of ``test_corr`` have a solution at these means and
    variances.
    """
    nobs = endog.shape[0]
    std = (endog - endog.mean(0)) / endog.std(0)
    sample = np.mean(std[:, 0] * std[:, 1])
    sign = np.sign(corr0 - sample)
    if sign == 0 or not abs(corr0) < 1:
        return None
    along = std[:, 0] + sign * std[:, 1]
    best = 0.0
    for first in (np.argmin(along), np.argmax(along)):
        diff = std[first] - std
        prod = sign * diff[:, 0] * diff[:, 1]
        if prod.max() > best:
            best = prod.max()
            pair = [first, np.argmax(prod)]
    if not best > 0:
        return None

    def weights(share):
        w = np.full(nobs, (1 - share) / nobs)
        w[pair] += share / 2
        return w

    def corr_diff(share):
        w = weights(share)
        dev = std - w @ std
        cov = (w * dev.T) @ dev
        return cov[0, 1] / np.sqrt(cov[0, 0] * cov[1, 1]) - corr0

    # the largest share of the pair, which keeps every weight positive
    largest = 1 - 1e-8
    if not sign * corr_diff(largest) > 0:
        return None
    share = optimize.brentq(corr_diff, 0.0, largest, xtol=1e-300)
    w = weights(share)
    mean = w @ endog
    var = w @ (endog - mean) ** 2
    return np.array([mean[0], var[0], mean[1], var[1]])


def _three_point_probs(values, skew0, kurt0):
    """
    Every set of positive probabilities on three values with given moments

    Parameters
    ----------
    values : ndarray
        Three distinct values.
    skew0 : float
        The skewness.
    kurt0 : float
        The excess kurtosis.

    Returns
    -------
    list of ndarray
        The probabilities of the values, one array for each solution, or
        None if the equations below degenerate.

    Notes
    -----
    Standardized by the mean ``m`` and the standard deviation ``s`` of the
    probabilities, the values are the roots ``x`` of the cubic
    ``x**3 - e1 * x**2 + e2 * x - e3``, whose expectations times 1 and times
    ``x`` are 0.  With a mean of 0, a variance of 1 and the skewness and
    kurtosis ``k = kurt0 + 3`` of the hypothesis, these are
    ``e1 + e3 = skew0`` and ``k - e1 * skew0 + e2 = 0``.  Multiplied by
    powers of ``s``, they are polynomials in ``m`` and ``s``, quadratic and
    cubic in ``s``.  Eliminating ``s`` leaves a polynomial in ``m`` of
    degree at most 6.  Its real roots, each with the ``s`` that solve the
    quadratic, are refined by a root finder.  The probabilities follow from
    the mean and the variance, and the solutions with positive probabilities
    are returned.
    """
    # the values in units of their standard deviation, so that the
    # polynomials are well scaled
    u = (values - values.mean()) / values.std()
    poly = np.polynomial.polynomial
    kappa = kurt0 + 3.0
    # sums of the values less m, of their products in pairs, and their
    # product, as polynomials in m
    s1 = np.array([u.sum(), -3.0])
    e2 = np.zeros(1)
    for i, j in itertools.combinations(range(3), 2):
        e2 = poly.polyadd(e2, poly.polymul([u[i], -1.0], [u[j], -1.0]))
    e3 = poly.polymul(poly.polymul([u[0], -1.0], [u[1], -1.0]), [u[2], -1.0])
    # s = num / den solves both equations
    num = poly.polysub(
        (kappa - skew0**2) * poly.polymul(s1, e2), kappa**2 * e3
    )
    den = skew0 * poly.polyadd(
        (kappa - skew0**2) * poly.polymul(s1, s1), kappa * e2
    )
    resultant = poly.polyadd(
        poly.polysub(
            kappa * poly.polymul(num, num),
            skew0 * poly.polymul(s1, poly.polymul(num, den)),
        ),
        poly.polymul(e2, poly.polymul(den, den)),
    )
    if not np.any(np.abs(resultant) > 1e-12 * np.abs(resultant).sum()):
        return None

    def equations(point):
        x = (u - point[0]) / point[1]
        e1 = x.sum()
        pairs = x[0] * x[1] + x[0] * x[2] + x[1] * x[2]
        return [e1 + x.prod() - skew0, kappa - e1 * skew0 + pairs]

    # Roots that are double, as for skew0 = 0, have imaginary parts of the
    # order of the square root of the precision
    roots = poly.polyroots(resultant)
    roots = roots[np.abs(roots.imag) <= 1e-5 * (1 + np.abs(roots))].real
    solutions = []
    for mean in roots[(roots > u.min()) & (roots < u.max())]:
        # k s**2 - skew0 * s1 s + e2 = 0
        b = -skew0 * poly.polyval(mean, s1)
        c = poly.polyval(mean, e2)
        disc = max(b**2 - 4 * kappa * c, 0.0)
        root = np.sqrt(disc)
        for std in ((-b + root) / (2 * kappa), (-b - root) / (2 * kappa)):
            if not std > 0:
                continue
            res = optimize.root(equations, [mean, std], method="hybr")
            if not (res.success and res.x[1] > 0):
                continue
            x = (u - res.x[0]) / res.x[1]
            # the probabilities with a mean of 0 and a variance of 1
            probs = np.linalg.solve(np.vstack([np.ones(3), x, x**2]), [1.0, 0, 1])
            if not np.all(probs > 0):
                continue
            moments = [probs @ x**3 - skew0, (probs @ x**4 - kappa) / kappa]
            if np.max(np.abs(moments)) > 1e-10 * (1 + abs(skew0)):
                continue
            if all(np.max(np.abs(probs - other)) > 1e-10 for other in solutions):
                solutions.append(probs)
    return solutions


def _corr_tilt_start(endog, corr0):
    """
    Means and variances of exponentially tilted weights with a correlation

    Parameters
    ----------
    endog : ndarray
        The data, with two columns that are not constant.
    corr0 : float
        The correlation.

    Returns
    -------
    ndarray or None
        The means and the variances, in the order of the nuisance parameters
        of ``test_corr``, or None if this construction finds no such weights.

    Notes
    -----
    The weights are proportional to ``exp(t * z[:, 0] * z[:, 1])``, where
    ``z`` are the standardized data, so that ``t = 0`` gives equal weights
    and a positive ``t`` weights the observations that add to the
    covariance more.  A root finder chooses ``t``, after the correlation
    has been found on both sides of `corr0` at ``t = 0`` and at one of
    ``+-2**k``, ``k = 0, ..., 10``.
    """
    std = (endog - endog.mean(0)) / endog.std(0)
    prod = std[:, 0] * std[:, 1]

    def weights(t):
        tilt = t * prod
        w = np.exp(tilt - tilt.max())
        return w / w.sum()

    def corr_diff(t):
        w = weights(t)
        dev = std - w @ std
        cov = (w * dev.T) @ dev
        return cov[0, 1] / np.sqrt(cov[0, 0] * cov[1, 1]) - corr0

    sign = np.sign(-corr_diff(0.0))
    if sign == 0 or not abs(corr0) < 1:
        return None
    for k in range(11):
        bound = sign * 2.0**k
        with np.errstate(invalid="ignore", divide="ignore"):
            diff = corr_diff(bound)
        # weights that are too concentrated have a variance of 0
        if np.isfinite(diff) and sign * diff > 0:
            break
    else:
        return None
    tilt = optimize.brentq(corr_diff, 0.0, bound, xtol=1e-300)
    w = weights(tilt)
    mean = w @ endog
    var = w @ (endog - mean) ** 2
    return np.array([mean[0], var[0], mean[1], var[1]])


def _moment_start(endog, skew0=None, kurt0=None):
    """
    Mean and variance of positive weights with a given skewness or kurtosis

    Parameters
    ----------
    endog : ndarray
        The data, a 1-d array.
    skew0 : float, optional
        The skewness.
    kurt0 : float, optional
        The excess kurtosis.  If both `skew0` and `kurt0` are given, the
        weights have both.

    Returns
    -------
    ndarray or None
        The mean and the variance, or None if this construction finds no
        such weights.

    Notes
    -----
    The weights mix equal weights, with a share of at least 1e-8, with point
    masses: on the smallest or the largest observation for the skewness, and
    on the observation closest to the mean or equally on the smallest and
    the largest for the kurtosis.  A root finder chooses the share of the
    point masses.

    For both, the point masses are on the smallest, the largest and a middle
    observation, with nearly all of the weight.  Weights on two points have
    an excess kurtosis of the squared skewness less 2, and the kurtosis
    grows without bound as the weight of one point approaches 1, so that
    weights on three points can have any skewness with a larger kurtosis.
    For each split between the smallest and the largest observation of the
    weight that is not on the middle one, a root finder chooses a weight of
    the middle observation below or above the one with the smallest
    kurtosis at which the kurtosis is `kurt0`.  A second root finder
    chooses the split with the skewness `skew0`.  The search can miss the
    weights, and it tries up to five middle observations, the closest to
    the mean first.
    """
    std = endog.std()
    if std == 0:
        return None
    z = (endog - endog.mean()) / std
    # the raw moments of the standardized data
    base = np.array([np.mean(z**power) for power in range(1, 5)])

    def moments(share, values, masses):
        # the mean, variance, skewness and excess kurtosis of the mixture of
        # equal weights and point masses at values, a column of masses each
        powers = np.asarray(values, dtype=float) ** np.arange(1, 5)[:, None]
        raw = (1 - share) * base[:, None] + share * (powers @ np.asarray(masses))
        mean = raw[0]
        var = raw[1] - mean**2
        third = raw[2] - 3 * mean * raw[1] + 2 * mean**3
        fourth = raw[3] - 4 * mean * raw[2] + 6 * mean**2 * raw[1] - 3 * mean**4
        return mean, var, third / var**1.5, fourth / var**2 - 3

    def solve(func, lower, upper):
        # a root of func between lower and upper, if it changes sign there
        flow, fupp = func(lower), func(upper)
        if not (np.isfinite(flow) and np.isfinite(fupp) and flow * fupp < 0):
            return None
        try:
            root, info = optimize.brentq(
                func, lower, upper, xtol=1e-300, full_output=True, disp=False
            )
        except ValueError:
            # func is nan between lower and upper
            return None
        return root if info.converged else None

    # the largest share of the point masses, which keeps every weight positive
    largest = 1 - 1e-8
    low, high = z.min(), z.max()
    inside = z[(z > low) & (z < high)]
    if kurt0 is None or (skew0 is not None and inside.size == 0):
        # The skewness grows without bound with the share of the smallest
        # observation, and falls with that of the largest.  Weights on two
        # values have the excess kurtosis of their skewness.
        values = [low if skew0 > base[2] else high]
        masses = np.ones((1, 1))
        share = solve(lambda s: moments(s, values, masses)[2][0] - skew0, 0, largest)
    elif skew0 is None:
        if kurt0 > base[3] - 3:
            values, masses = [z[np.argmin(np.abs(z))]], np.ones((1, 1))
        else:
            values, masses = [low, high], np.full((2, 1), 0.5)
        share = solve(lambda s: moments(s, values, masses)[3][0] - kurt0, 0, largest)
    else:
        if not kurt0 > skew0**2 - 2:
            return None
        share = largest
        ends = np.logspace(-8, -1, 15)
        grid = np.r_[0, ends, np.linspace(0.1, 0.9, 33), 1 - ends[::-1]]

        def split(upper, mid):
            mid = np.atleast_1d(mid)
            return np.array([(1 - mid) * (1 - upper), mid, (1 - mid) * upper])

        def three_points(values):
            # the masses on values with the skewness and the kurtosis, or None

            def kurt_diff(mid, upper):
                return moments(share, values, split(upper, mid))[3][0] - kurt0

            def mid_root(upper, last):
                # The weight of the middle observation below or above the
                # smallest kurtosis at which the kurtosis is kurt0. Starting
                # from weights on two points, the kurtosis falls and then
                # grows without bound.
                kurt = moments(share, values, split(upper, grid))[3]
                pos = np.argmin(kurt)
                lowest = optimize.minimize_scalar(
                    kurt_diff,
                    bounds=(grid[max(pos - 1, 0)], grid[min(pos + 1, grid.size - 1)]),
                    args=(upper,),
                    method="bounded",
                    options={"xatol": 1e-14},
                ).x
                if last:
                    return solve(lambda m: kurt_diff(m, upper), lowest, grid[-1])
                return solve(lambda m: kurt_diff(m, upper), 0.0, lowest)

            def skew_diff(upper, last):
                mid = mid_root(upper, last)
                if mid is None:
                    return np.nan
                return moments(share, values, split(upper, mid))[2][0] - skew0

            # The first and the last weight with the kurtosis kurt0 meet where
            # the kurtosis stops reaching kurt0, and the splits next to these
            # points are added to the search.
            uppers = list(grid)
            found = np.array([mid_root(upper, True) is not None for upper in grid])
            for pos in np.flatnonzero(found[:-1] != found[1:]):
                inner, outer = grid[pos], grid[pos + 1]
                if not found[pos]:
                    inner, outer = outer, inner
                for _ in range(50):
                    half = (inner + outer) / 2
                    if mid_root(half, True) is None:
                        outer = half
                    else:
                        inner = half
                uppers.append(inner)
            uppers = np.unique(uppers)
            for last in (True, False):
                diffs = np.array([skew_diff(upper, last) for upper in uppers])

                def branch(upper, last=last):
                    return skew_diff(upper, last)

                for pos in np.flatnonzero(diffs[:-1] * diffs[1:] < 0):
                    upper = solve(branch, uppers[pos], uppers[pos + 1])
                    if upper is not None:
                        return split(upper, mid_root(upper, last))
            return None

        # up to five middle observations, the closest to the mean first
        middle = np.unique(inside)
        for value in middle[np.argsort(np.abs(middle))][:5]:
            values = [low, value, high]
            masses = three_points(values)
            if masses is not None:
                break
        else:
            return None
    if share is None:
        return None
    mean, var, skew, kurt = (val[0] for val in moments(share, values, masses))
    # the root finders can stop at a jump, where the moments are not those
    for val, target in ((skew, skew0), (kurt, kurt0)):
        if target is not None and not np.isclose(val, target, rtol=1e-6, atol=1e-6):
            return None
    return np.array([endog.mean() + std * mean, std**2 * var])


def _moment_tilt_start(endog, skew0=None, kurt0=None):
    """
    Mean and variance of exponentially tilted weights with given moments

    Parameters
    ----------
    endog : ndarray
        The data, a 1-d array that is not constant.
    skew0 : float, optional
        The skewness.
    kurt0 : float, optional
        The excess kurtosis.  If both `skew0` and `kurt0` are given, the
        weights have both.

    Returns
    -------
    ndarray or None
        The mean and the variance, or None if this construction finds no
        such weights.

    Notes
    -----
    The weights are proportional to the exponential of a polynomial of
    degree 4 in the data, so that they are positive and can be large at both
    ends and in the middle, like the weights ``1 / (nobs * (1 + p))``, with a
    polynomial ``p`` of degree 4 in the data, that maximize the empirical
    likelihood.  The empirical likelihood is maximized over the four
    coefficients, subject to the moments, from equal weights and from
    weights tilted by each Legendre polynomial of degree 1 to 4 in both
    directions, and the weights with the largest one are used.
    """
    low, high = endog.min(), endog.max()
    u = (2 * endog - low - high) / (high - low)
    basis = np.polynomial.legendre.legvander(u, 4)[:, 1:]
    given = [skew0 is not None, kurt0 is not None]
    target = np.array([val for val in (skew0, kurt0) if val is not None], dtype=float)

    def weights(coef):
        tilt = basis @ coef
        w = np.exp(tilt - tilt.max())
        return w / w.sum()

    def neg_loglike(coef):
        # the mean of -log(nobs * w) and its gradient
        tilt = basis @ coef
        value = logsumexp(tilt, b=1 / tilt.size) - tilt.mean()
        return value, weights(coef) @ basis - basis.mean(0)

    def moments(coef):
        # the differences of the moments from the target and their derivatives
        w = weights(coef)
        dev = u - w @ u
        centered = basis - w @ basis
        mean_deriv = (w * dev) @ centered
        var, third, fourth = (w @ dev**power for power in (2, 3, 4))
        var_deriv = (w * dev**2) @ centered
        third_deriv = (w * dev**3) @ centered - 3 * var * mean_deriv
        fourth_deriv = (w * dev**4) @ centered - 4 * third * mean_deriv
        skew = third / var**1.5
        kurt = fourth / var**2
        value = np.array([skew, kurt - 3])[given] - target
        deriv = np.array(
            [
                third_deriv / var**1.5 - 1.5 * skew * var_deriv / var,
                fourth_deriv / var**2 - 2 * kurt * var_deriv / var,
            ]
        )[given]
        return value, deriv

    best = None
    for start in np.vstack([np.zeros(4), 2 * np.eye(4), -2 * np.eye(4)]):
        # weights that are too concentrated have a variance of 0
        with np.errstate(all="ignore"):
            res = optimize.minimize(
                neg_loglike,
                start,
                method="SLSQP",
                jac=True,
                constraints={
                    "type": "eq",
                    "fun": lambda coef: moments(coef)[0],
                    "jac": lambda coef: moments(coef)[1],
                },
            )
            diff = np.abs(moments(res.x)[0])
        if np.all(diff <= 1e-6 * (1 + np.abs(target))) and (
            best is None or res.fun < best.fun
        ):
            best = res
    if best is None:
        return None
    w = weights(best.x)
    mean = w @ endog
    return np.array([mean, w @ (endog - mean) ** 2])


def DescStat(endog):
    """
    Return an instance to conduct inference on descriptive statistics

    Uses empirical likelihood.  See DescStatUV and DescStatMV for more
    information.

    Parameters
    ----------
    endog : array_like
        Array of data

    Returns
    -------
    DescStatUV or DescStatMV
        If k=1, the function returns a univariate instance, DescStatUV.
        If k>1, the function returns a multivariate instance, DescStatMV.
    """
    endog = array_like(endog, "endog", dtype=np.floating)

    if endog.size == 0:
        raise ValueError("endog must contain data")
    if endog.ndim == 0:
        endog = endog.reshape(1, 1)
    elif endog.ndim == 1:
        endog = endog.reshape(len(endog), 1)
    elif endog.ndim > 2:
        raise ValueError("endog must be 1D or 2D")

    if endog.shape[1] == 1:
        return DescStatUV(endog)
    return DescStatMV(endog)


class _OptFuncts:
    """
    A class that holds functions that are optimized/solved

    The general setup of the class is simple.  Any method that starts with
    _opt_ creates a vector of estimating equations named est_vect such that
    np.dot(p, (est_vect))=0 where p is the weight on each
    observation as a 1 x n array and est_vect is n x k.  Then _modif_Newton is
    called to determine the optimal p by solving for the Lagrange multiplier
    (eta) in the profile likelihood maximization problem.  In the presence
    of nuisance parameters, _opt_ functions are optimized over to profile
    out the nuisance parameters.

    Any method starting with _ci_limits calculates the log likelihood
    ratio for a specific value of a parameter and then subtracts a
    pre-specified critical value.  This is solved so that llr - crit = 0.
    """

    def __init__(self, endog):
        pass

    def _hess(self, eta, est_vect, weights, nobs):
        """
        Calculate the hessian of a weighted empirical likelihood problem

        Parameters
        ----------
        eta : ndarray, (1,m)
            Lagrange multiplier in the profile likelihood maximization

        est_vect : ndarray (n,k)
            Estimating equations vector

        weights : 1darray
            Observation weights

        nobs : int
            Number of observations

        Returns
        -------
        hess : m x m array
            Weighted hessian used in _modif_newton
        """
        # eta = np.squeeze(eta)
        data_star_doub_prime = np.sum(weights) + np.dot(est_vect, eta)
        idx = data_star_doub_prime < 1.0 / nobs
        not_idx = ~idx
        data_star_doub_prime[idx] = -(nobs**2)
        data_star_doub_prime[not_idx] = -((data_star_doub_prime[not_idx]) ** -2)
        wtd_dsdp = weights * data_star_doub_prime
        return np.dot(est_vect.T, wtd_dsdp[:, None] * est_vect)

    def _grad(self, eta, est_vect, weights, nobs):
        """
        Calculate the gradient of a weighted empirical likelihood problem

        Parameters
        ----------
        eta : ndarray, (1,m)
            Lagrange multiplier in the profile likelihood maximization

        est_vect : ndarray, (n,k)
            Estimating equations vector

        weights : 1darray
            Observation weights

        nobs : int
            Number of observations

        Returns
        -------
        gradient : ndarray (m,1)
            The gradient used in _modif_newton
        """
        # eta = np.squeeze(eta)
        data_star_prime = np.sum(weights) + np.dot(est_vect, eta)
        idx = data_star_prime < 1.0 / nobs
        not_idx = ~idx
        data_star_prime[idx] = nobs * (2 - nobs * data_star_prime[idx])
        data_star_prime[not_idx] = 1.0 / data_star_prime[not_idx]
        return np.dot(weights * data_star_prime, est_vect)

    def _modif_newton(self, eta, est_vect, weights, return_converged=False):
        """
        Modified Newton's method for maximizing the log 'star' equation

        Parameters
        ----------
        eta : ndarray, (1,m)
            Lagrange multiplier in the profile likelihood maximization

        est_vect : ndarray, (n,k)
            Estimating equations vector

        weights : 1darray
            Observation weights

        return_converged : bool, optional
            If True, also return whether the Newton iteration converged.

        Returns
        -------
        params : 1xm array
            Lagrange multiplier that maximizes the log-likelihood
        converged : bool
            Whether the Newton iteration converged.  Only returned if
            `return_converged` is True.

        Notes
        -----
        Scaling a column of `est_vect` scales the multiplier of that column
        inversely and leaves the weights unchanged.  The iteration is run on
        the columns divided by their root mean square, and it stops when no
        element of the Newton step is larger than 1e-8, or when the step
        changes no weight by more than a relative 1e-8, so that the weights
        do not depend on the units of the data.  The second applies when
        some weights are so small that the multiplier is too large for an
        absolute step of 1e-8, and it requires positive weights that sum to
        1.  The step solves the Newton equations by least squares, so that a
        column of zeros, whose restriction holds for all weights, and
        repeated columns need no ridge on the Hessian.

        The multiplier maximizes the sum of the weighted pseudo-logarithms
        of ``sum(weights) + est_vect @ eta``, a concave function.  If 50
        Newton steps do not converge, which happens close to the boundary of
        the hypotheses that some weights meet, where a full step can
        overshoot, up to 100 steps that are halved until they do not
        decrease that sum are tried, until the multiplier shows that no
        weights solve the equations.  If these do not converge either, the
        multiplier of the first iteration is returned.
        """
        nobs = len(est_vect)
        # a column of zeros is left as it is
        scale = np.sqrt(np.mean(est_vect**2, axis=0))
        scale[scale == 0] = 1.0
        est_vect = est_vect / scale
        # keep one dimension when there is a single estimating equation, and
        # use the multiplier of the scaled columns
        start = np.ravel(eta) * scale
        total = np.sum(weights)

        def objective(eta):
            return np.sum(weights * _log_star(total + est_vect @ eta, nobs))

        def iterate(eta, maxiter, damped):
            current = objective(eta)
            for _ in range(maxiter):
                hess = self._hess(eta, est_vect, weights, nobs)
                if not np.all(np.isfinite(hess)):
                    break
                grad = self._grad(eta, est_vect, weights, nobs)
                step = np.linalg.lstsq(hess, grad, rcond=None)[0]
                if damped:
                    trial = objective(eta - step)
                    while not trial >= current and np.any(np.abs(step) > 1e-8):
                        step = step / 2
                        trial = objective(eta - step)
                    current = trial
                eta = eta - step
                if damped and np.all(est_vect @ eta > 0):
                    # every weighted sum of the rows has a positive product
                    # with eta, so that no weights solve the equations
                    return eta, False
                denom = total + est_vect @ eta
                if np.all(np.abs(step) <= 1e-8):
                    # The weights sum to 1 at the solution. When no weights
                    # solve the equations the multiplier grows without bound,
                    # until least squares drops the direction in which it
                    # grows and the step is small with weights that sum to
                    # much less than 1.
                    wsum = np.sum(weights / denom)
                    return eta, abs(wsum - 1) <= 1e-8
                if (
                    np.all(denom > 0)
                    and np.all(np.abs(est_vect @ step) <= 1e-8 * denom)
                    and abs(np.sum(weights / denom) - 1) <= 1e-8
                ):
                    # no weight changes by more than 1e-8 relative, and they
                    # sum to 1, with a multiplier too large for an absolute
                    # step of 1e-8
                    return eta, True
            return eta, False

        eta, converged = iterate(start, 50, False)
        if not converged:
            damped, converged = iterate(start, 100, True)
            if converged:
                eta = damped
        eta = eta / scale
        if return_converged:
            return eta, converged
        return eta

    def _find_eta(self, eta):
        """
        Find the root of sum(xi-h0)/(1+eta(xi-mu))

        Solves for eta when computing ELR for univariate mean.

        Parameters
        ----------
        eta : float
            Lagrange multiplier in the empirical likelihood maximization

        Returns
        -------
        diff : float
            The value of the estimating equation at eta.  The root of
            this function with respect to eta is used to construct the
            likelihood ratio for the mean.
        """
        return np.sum((self.endog - self.mu0) / (1.0 + eta * (self.endog - self.mu0)))

    def _ci_limits_mu(self, mu):
        """
        Calculate the difference between the log likelihood of mu_test and a
        specified critical value

        Parameters
        ----------
        mu : float
           Hypothesized value of the mean.

        Returns
        -------
        diff : float
            The difference between the log likelihood value of mu0 and
            a specified value.
        """
        return self.test_mean(mu, result_object=True).llr - self.r0

    def _find_gamma(self, gamma):
        """
        Finds gamma that satisfies
        sum(log(n * w(gamma))) - log(r0) = 0

        Used for confidence intervals for the mean

        Parameters
        ----------
        gamma : float
            Lagrange multiplier when computing confidence interval

        Returns
        -------
        diff : float
            The difference between the log-likelihood when the Lagrange
            multiplier is gamma and a pre-specified value
        """
        denom = np.sum((self.endog - gamma) ** -1)
        new_weights = (self.endog - gamma) ** -1 / denom
        return -2 * np.sum(np.log(self.nobs * new_weights)) - self.r0

    def _opt_var(self, nuisance_mu, pval=False):
        """
        This is the function to be optimized over a nuisance mean parameter
        to determine the likelihood ratio for the variance

        Parameters
        ----------
        nuisance_mu : float
            Value of a nuisance mean parameter

        pval : bool, optional
            If True, return the p-value for the likelihood ratio instead
            of the -2 x log-likelihood ratio.  Used for contour plotting.
            Default is False.

        Returns
        -------
        llr : float
            -2 x log likelihood of a pre-specified variance holding the
            nuisance parameter constant.  If pval is True, the p-value of
            this statistic is returned instead.
        """
        endog = self.endog
        nobs = self.nobs
        sig_data = (endog - nuisance_mu) ** 2 - self.sig2_0
        mu_data = endog - nuisance_mu
        est_vect = np.column_stack((mu_data, sig_data))
        eta_star, self._converged = self._modif_newton(
            np.zeros(2),
            est_vect,
            np.ones(nobs) * (1.0 / nobs),
            return_converged=True,
        )

        denom = 1 + np.dot(eta_star, est_vect.T)
        self.new_weights = 1.0 / nobs * 1.0 / denom
        llr = np.sum(np.log(nobs * self.new_weights))
        if pval:  # Used for contour plotting
            return chi2.sf(-2 * llr, 1)
        return -2 * llr

    def _ci_limits_var(self, var):
        """
        Used to determine the confidence intervals for the variance

        It calls test_var and when called by an optimizer,
        finds the value of sig2_0 that is chi2.ppf(significance-level)

        Parameters
        ----------
        var : float
            Hypothesized value of the variance

        Returns
        -------
        diff : float
            The difference between the log likelihood ratio at var and a
            pre-specified value.
        """
        return self.test_var(var, result_object=True).llr - self.r0

    def _opt_skew(self, nuis_params):
        """
        Called by test_skew.  This function is optimized over
        nuisance parameters mu and sigma

        Parameters
        ----------
        nuis_params : 1darray
            An array with a nuisance mean and variance parameter

        Returns
        -------
        llr : float
            The log likelihood ratio of a pre-specified skewness holding
            the nuisance parameters constant.
        """
        endog = self.endog
        nobs = self.nobs
        mu_data = endog - nuis_params[0]
        sig_data = ((endog - nuis_params[0]) ** 2) - nuis_params[1]
        skew_data = (
            ((endog - nuis_params[0]) ** 3) / (nuis_params[1] ** 1.5)
        ) - self.skew0
        est_vect = np.column_stack((mu_data, sig_data, skew_data))
        eta_star, self._converged = self._modif_newton(
            np.zeros(3),
            est_vect,
            np.ones(nobs) * (1.0 / nobs),
            return_converged=True,
        )
        denom = 1.0 + np.dot(eta_star, est_vect.T)
        self.new_weights = 1.0 / nobs * 1.0 / denom
        llr = np.sum(np.log(nobs * self.new_weights))
        return -2 * llr

    def _opt_kurt(self, nuis_params):
        """
        Called by test_kurt.  This function is optimized over
        nuisance parameters mu and sigma

        Parameters
        ----------
        nuis_params : 1darray
            An array with a nuisance mean and variance parameter

        Returns
        -------
        llr : float
            The log likelihood ratio of a pre-specified kurtosis holding the
            nuisance parameters constant
        """
        endog = self.endog
        nobs = self.nobs
        mu_data = endog - nuis_params[0]
        sig_data = ((endog - nuis_params[0]) ** 2) - nuis_params[1]
        kurt_data = (
            (((endog - nuis_params[0]) ** 4) / (nuis_params[1] ** 2)) - 3
        ) - self.kurt0
        est_vect = np.column_stack((mu_data, sig_data, kurt_data))
        eta_star, self._converged = self._modif_newton(
            np.zeros(3),
            est_vect,
            np.ones(nobs) * (1.0 / nobs),
            return_converged=True,
        )
        denom = 1 + np.dot(eta_star, est_vect.T)
        self.new_weights = 1.0 / nobs * 1.0 / denom
        llr = np.sum(np.log(nobs * self.new_weights))
        return -2 * llr

    def _opt_skew_kurt(self, nuis_params):
        """
        Called by test_joint_skew_kurt.  This function is optimized over
        nuisance parameters mu and sigma

        Parameters
        ----------
        nuis_params : 1darray
            An array with a nuisance mean and variance parameter

        Returns
        -------
        llr : float
            The log likelihood ratio of a pre-specified skewness and
            kurtosis holding the nuisance parameters constant.
        """
        endog = self.endog
        nobs = self.nobs
        mu_data = endog - nuis_params[0]
        sig_data = ((endog - nuis_params[0]) ** 2) - nuis_params[1]
        skew_data = (
            ((endog - nuis_params[0]) ** 3) / (nuis_params[1] ** 1.5)
        ) - self.skew0
        kurt_data = (
            (((endog - nuis_params[0]) ** 4) / (nuis_params[1] ** 2)) - 3
        ) - self.kurt0
        est_vect = np.column_stack((mu_data, sig_data, skew_data, kurt_data))
        eta_star, self._converged = self._modif_newton(
            np.zeros(4),
            est_vect,
            np.ones(nobs) * (1.0 / nobs),
            return_converged=True,
        )
        denom = 1.0 + np.dot(eta_star, est_vect.T)
        self.new_weights = 1.0 / nobs * 1.0 / denom
        llr = np.sum(np.log(nobs * self.new_weights))
        return -2 * llr

    def _ci_limits_skew(self, skew):
        """
        Calculate the difference between the log likelihood ratio at skew
        and a pre-specified critical value

        Parameters
        ----------
        skew : float
            Hypothesized value of skewness

        Returns
        -------
        diff : float
            The difference between the log likelihood ratio at skew and a
            pre-specified value.
        """
        return self.test_skew(skew, result_object=True).llr - self.r0

    def _ci_limits_kurt(self, kurt):
        """
        Calculate the difference between the log likelihood ratio at kurt
        and a pre-specified critical value

        Parameters
        ----------
        kurt : float
            Hypothesized value of kurtosis

        Returns
        -------
        diff : float
            The difference between the log likelihood ratio at kurt and a
            pre-specified value.
        """
        return self.test_kurt(kurt, result_object=True).llr - self.r0

    def _opt_correl(self, nuis_params, corr0, endog, nobs, x0, weights0):
        """
        Calculate the log-likelihood ratio of the correlation coefficient

        Called by test_corr.  This function is optimized over nuisance
        parameters mu1, sigma1, mu2 and sigma2.

        Parameters
        ----------
        nuis_params : 1darray
            Array containing two nuisance means and two nuisance variances

        corr0 : float
            Hypothesized value of the correlation coefficient

        endog : ndarray
            Data with two columns, one for each variable

        nobs : int
            Number of observations

        x0 : 1darray
            Starting values for the Lagrange multiplier in _modif_newton

        weights0 : 1darray
            Starting values for the observation weights in _modif_newton

        Returns
        -------
        llr : float
            The log-likelihood of the correlation coefficient holding nuisance
            parameters constant.  It is inf if a variance is not positive,
            which no weights give unless a column is constant, or if the
            Newton iteration returns negative weights, so that the search
            rejects such values.

        Notes
        -----
        With ``u`` and ``v`` the data standardized with the nuisance means
        and variances, ``s`` the sign of `corr0` (1 for 0) and
        ``d = v - s * u``, the estimating equations are ``u``, ``d``,
        ``u**2 - 1``, ``d * (d + 2 * s * u)``, which is ``v**2 - u**2``, and
        ``d**2 - 2 * (1 - s * corr0)``, which is
        ``u**2 + v**2 - 2 - 2 * s * (u * v - corr0)``.  They are invertible
        linear combinations of those of the two means, the two variances and
        the correlation, so that the same weights meet them.  For data near
        a line ``s * u * v``, ``u**2`` and ``v**2`` are nearly equal, so
        that the equations of the variances and the correlation are nearly
        linearly dependent and their differences lose precision, while
        ``d`` and ``d**2`` keep the distance from the line.
        """
        if nuis_params[1] <= 0 or nuis_params[3] <= 0:
            return np.inf
        std_data = (endog - nuis_params[::2]) / np.sqrt(nuis_params[1::2])
        u_data = std_data[:, 0]
        sign = -1.0 if corr0 < 0 else 1.0
        diff = std_data[:, 1] - sign * u_data
        est_vect = np.column_stack(
            (
                u_data,
                diff,
                u_data**2 - 1,
                diff * (diff + 2 * sign * u_data),
                diff**2 - 2 * (1 - sign * corr0),
            )
        )
        eta_star, self._converged = self._modif_newton(
            x0, est_vect, weights0, return_converged=True
        )
        denom = 1.0 + np.dot(est_vect, eta_star)
        self.new_weights = 1.0 / nobs * 1.0 / denom
        if np.any(denom <= 0):
            # The Newton iteration did not converge, and some weights are
            # negative, which have no likelihood
            return np.inf
        llr = np.sum(np.log(nobs * self.new_weights))
        return -2 * llr

    def _ci_limits_corr(self, corr):
        """
        Calculate the difference between the log likelihood ratio at corr
        and a pre-specified critical value

        Parameters
        ----------
        corr : float
            Hypothesized value of the correlation coefficient

        Returns
        -------
        diff : float
            The difference between the log likelihood ratio at corr and a
            pre-specified value.
        """
        return self.test_corr(corr, result_object=True).llr - self.r0


class DescStatUV(_OptFuncts):
    """
    A class to compute confidence intervals and hypothesis tests involving
    mean, variance, kurtosis and skewness of a univariate random variable.

    Parameters
    ----------
    endog : ndarray
        Data to be analyzed, a 1-d array or a single column.

    Attributes
    ----------
    endog : ndarray
        Data to be analyzed, as a 1-d array.

    nobs : int
        Number of observations

    Notes
    -----
    .. versionchanged:: 0.16.0

       Complex ``endog`` with a nonzero imaginary part is deprecated and gives a
       ``FutureWarning``. It will raise a ``TypeError`` after statsmodels 0.18 is
       released.

    .. versionchanged:: 0.16.0

       The tests and the confidence intervals for the variance, the
       skewness and the kurtosis do not depend on the units of the data.
       The Newton iteration for the Lagrange multiplier and the search over
       the mean in ``test_var`` had absolute tolerances, so that the
       statistics were wrong for data with a small variance, and the
       intervals raised a ValueError.
    """

    def __init__(self, endog):
        endog = _check_complex(endog, "endog")
        self.endog = np.squeeze(endog)
        self.nobs = endog.shape[0]

    @_returns_python_scalars
    def test_mean(self, mu0, return_weights=False, *, result_object=None):
        """
        Returns - 2 x log-likelihood ratio, p-value and weights
        for a hypothesis test of the mean.

        Parameters
        ----------
        mu0 : float
            Mean value to be tested

        return_weights : bool, optional
            If return_weights is True the function returns
            the weights of the observations under the null hypothesis.
            Default is False
        result_object : bool, optional
            Flag indicating whether to return the results as an
            ``EmpLikeTestResult`` NamedTuple instead of a plain tuple. When
            ``return_weights=True`` the NamedTuple holds the same three
            elements as the legacy tuple, so it unpacks identically and is
            always returned, with no warning. When ``return_weights=False``
            the legacy two-element tuple is returned by default and a
            ``FutureWarning`` is issued.

            .. deprecated:: 0.15.0

                In release 0.17.0 or after July 2027, whichever is later, the
                default will change to always return an
                ``EmpLikeTestResult``. Set ``result_object=True`` to opt in
                now, or ``result_object=False`` to silence the warning and
                keep the current return type.

        Returns
        -------
        EmpLikeTestResult or tuple
            If ``result_object=True`` or ``return_weights=True``, a
            NamedTuple with fields ``llr``, ``pvalue`` and ``weights``. See
            :class:`~statsmodels.emplike.descriptive.EmpLikeTestResult`.

            Otherwise (the deprecated default), the plain ``(llr, pvalue)``
            tuple.

        Notes
        -----
        The empirical likelihood ratio is 0 if `mu0` is not strictly between
        the smallest and the largest observation, since then no weights on
        the observations that have the mean `mu0` are all positive.  The test
        statistic is then infinite: ``llr`` is ``inf``, the p-value is 0 and
        the weights are nan.

        .. versionchanged:: 0.16.0

           A `mu0` outside the range of the data gave a nan statistic and
           p-value with a RuntimeWarning, and a `mu0` equal to the smallest or
           the largest observation raised a ValueError.
        """
        result_object = bool_like(result_object, "result_object", optional=True)
        self.mu0 = mu0
        endog = self.endog
        nobs = self.nobs
        if mu0 <= endog.min() or mu0 >= endog.max():
            # the likelihood ratio is 0 outside the range and at its ends
            llr, pval = np.inf, 0.0
            new_weights = np.full(nobs, np.nan)
        else:
            eta_min = (1.0 - (1.0 / nobs)) / (self.mu0 - max(endog))
            eta_max = (1.0 - (1.0 / nobs)) / (self.mu0 - min(endog))
            # the default tolerance of brentq in the units of the multiplier,
            # the inverse of those of the data
            eta_star = optimize.brentq(
                self._find_eta, eta_min, eta_max, xtol=2e-12 / (endog.std() or 1.0)
            )
            new_weights = (1.0 / nobs) * 1.0 / (1.0 + eta_star * (endog - self.mu0))
            llr = -2 * np.sum(np.log(nobs * new_weights))
            pval = chi2.sf(llr, 1)
        if result_object is None and not return_weights:
            _warn_return_weights("DescStatUV.test_mean")
        if result_object or return_weights:
            return EmpLikeTestResult(llr, pval, new_weights)
        return llr, pval

    @_returns_python_scalars
    def ci_mean(
        self,
        sig=0.05,
        method="gamma",
        epsilon=None,
        gamma_low=None,
        gamma_high=None,
    ):
        """
        Returns the confidence interval for the mean

        Parameters
        ----------
        sig : float, optional
            Significance level. Default is .05

        method : {"gamma", "nested-brent"}, optional
            Root finding method.  Default is 'gamma'

            'gamma' Tries to solve for the gamma parameter in the
            Lagrange (see Owen pg 22) and then determine the weights.

            'nested-brent' uses Brent's method to find the confidence
            intervals but must maximize the likelihood ratio on every
            iteration.

            gamma is generally much faster.  If the optimization does not
            converge, try expanding the gamma_high and gamma_low
            variables.

        epsilon : float, optional
            When using 'nested-brent', the fraction of the distance between
            the mean and the maximum (minimum) of the data by which the
            search stops short of the maximum (minimum).  This is to protect
            against the likelihood ratio being zero at the maximum
            (minimum) value of the data.  Default is 1e-8.

            When using 'gamma', amount to decrease (increase) the
            minimum (maximum) by to start the search for gamma.
            If function returns f(a) and f(b) must have different signs,
            consider lowering epsilon.  Default is 1e-8 times the standard
            deviation of the data.

            .. versionchanged:: 0.16.0

               The default for 'gamma' is relative to the standard deviation
               of the data.  It was 1e-8 in the units of the data.

        gamma_low : float, optional
            Lower bound for gamma when finding lower limit.
            If function returns f(a) and f(b) must have different signs,
            consider lowering gamma_low.  Default is the smallest observation
            less 1e10 times the standard deviation of the data.

            .. versionchanged:: 0.16.0

               The default is relative to the data.  It was -1e10.

        gamma_high : float, optional
            Upper bound for gamma when finding upper limit.
            If function returns f(a) and f(b) must have different signs,
            consider raising gamma_high.  Default is the largest observation
            plus 1e10 times the standard deviation of the data.

            .. versionchanged:: 0.16.0

               The default is relative to the data.  It was 1e10.

        Returns
        -------
        Interval : tuple of float
            Confidence interval for the mean

        Notes
        -----
        .. versionchanged:: 0.16.0

           The tolerances of the root finders are relative to the standard
           deviation of the data.  They were absolute, so that the limits
           were imprecise for data in small units.
        """
        endog = self.endog
        sig = 1 - sig
        # the default tolerance of brentq in the units of the data
        std = endog.std() or 1.0
        xtol = 2e-12 * std
        if method == "nested-brent":
            if epsilon is None:
                epsilon = 1e-8
            self.r0 = chi2.ppf(sig, 1)
            middle = np.mean(endog)
            epsilon_u = (max(endog) - np.mean(endog)) * epsilon
            epsilon_l = (np.mean(endog) - min(endog)) * epsilon
            ulim = optimize.brentq(
                self._ci_limits_mu, middle, max(endog) - epsilon_u, xtol=xtol
            )
            llim = optimize.brentq(
                self._ci_limits_mu, middle, min(endog) + epsilon_l, xtol=xtol
            )
            return llim, ulim

        if method == "gamma":
            if epsilon is None:
                epsilon = 1e-8 * std
            if gamma_low is None:
                gamma_low = min(endog) - 1e10 * std
            if gamma_high is None:
                gamma_high = max(endog) + 1e10 * std
            self.r0 = chi2.ppf(sig, 1)
            gamma_star_l = optimize.brentq(
                self._find_gamma, gamma_low, min(endog) - epsilon, xtol=xtol
            )
            gamma_star_u = optimize.brentq(
                self._find_gamma, max(endog) + epsilon, gamma_high, xtol=xtol
            )
            weights_low = ((endog - gamma_star_l) ** -1) / np.sum(
                (endog - gamma_star_l) ** -1
            )
            weights_high = ((endog - gamma_star_u) ** -1) / np.sum(
                (endog - gamma_star_u) ** -1
            )
            mu_low = np.sum(weights_low * endog)
            mu_high = np.sum(weights_high * endog)
            return mu_low, mu_high

    @_returns_python_scalars
    def test_var(self, sig2_0, return_weights=False, *, result_object=None):
        """
        Returns  -2 x log-likelihood ratio and the p-value for the
        hypothesized variance

        Parameters
        ----------
        sig2_0 : float
            Hypothesized variance to be tested

        return_weights : bool, optional
            If True, returns the weights that maximize the
            likelihood of observing sig2_0. Default is False
        result_object : bool, optional
            Flag indicating whether to return the results as an
            ``EmpLikeTestResult`` NamedTuple instead of a plain tuple. When
            ``return_weights=True`` the NamedTuple holds the same three
            elements as the legacy tuple, so it unpacks identically and is
            always returned, with no warning. When ``return_weights=False``
            the legacy two-element tuple is returned by default and a
            ``FutureWarning`` is issued.

            .. deprecated:: 0.15.0

                In release 0.17.0 or after July 2027, whichever is later, the
                default will change to always return an
                ``EmpLikeTestResult``. Set ``result_object=True`` to opt in
                now, or ``result_object=False`` to silence the warning and
                keep the current return type.

        Returns
        -------
        EmpLikeTestResult or tuple
            If ``result_object=True`` or ``return_weights=True``, a
            NamedTuple with fields ``llr``, ``pvalue`` and ``weights``. See
            :class:`~statsmodels.emplike.descriptive.EmpLikeTestResult`.

            Otherwise (the deprecated default), the plain ``(llr, pvalue)``
            tuple.

        Warns
        -----
        ConvergenceWarning
            If the bounded optimization over the mean does not converge.
            The statistic is then the smallest value found, which may be
            too large, and the p-value may be too small.

            .. versionchanged:: 0.16.0

               SciPy's ``OptimizeWarning`` about its ``maxfun`` argument was
               issued instead.

        ConvergenceWarning
            If the Newton iteration for the Lagrange multiplier does not
            converge at the smallest value found, so that the weights do
            not meet the hypothesis.  Infinite statistics, described in the
            notes, are not warned about.

            .. versionchanged:: 0.16.0

               The statistic, which is then not an empirical likelihood
               ratio statistic, was returned without a warning.

        Notes
        -----
        Positive weights on the observations give a variance that is at most
        the square of half the range of the data, and that is positive
        unless all observations are equal.  The empirical likelihood ratio
        is 0 for every mean if `sig2_0` is negative, larger than that bound,
        or 0 for data that are not all equal, and the test statistic is
        infinite: ``llr`` is ``inf``, the p-value is 0 and the weights are
        nan.

        .. versionchanged:: 0.16.0

           Such a `sig2_0` gave a large finite statistic, which depended on
           the iteration limit of the Newton iteration for the Lagrange
           multiplier, with weights that did not sum to 1.

        .. versionchanged:: 0.16.0

           The Newton iteration halves steps that overshoot, so that it
           converges close to the bound.  A `sig2_0` close to it gave a large
           statistic, with weights that did not sum to 1.

        .. versionchanged:: 0.16.0

           The statistic is minimized over the mean, where it can have
           several local minima.  The search starts from the best of a grid
           of means.  It could stop at a local minimum without a warning, so
           that the statistic was too large.

        Examples
        --------
        >>> import numpy as np
        >>> import statsmodels.api as sm
        >>> rng = np.random.default_rng(12345)
        >>> random_numbers = rng.standard_normal(1000)*100
        >>> el_analysis = sm.emplike.DescStat(random_numbers)
        >>> hyp_test = el_analysis.test_var(9500, result_object=True)
        """
        result_object = bool_like(result_object, "result_object", optional=True)
        self.sig2_0 = sig2_0
        mu_max = max(self.endog)
        mu_min = min(self.endog)

        def objective(mean):
            llr = self._opt_var(mean)
            return llr if self._converged else np.inf

        # The statistic has local minima in the mean: search around the best
        # of about 40 means that can have the variance
        intervals = _feasible_means(self.endog, sig2_0)
        length = np.sum(intervals[:, 1] - intervals[:, 0]) or 1.0
        best = np.inf
        low, upp = intervals[0]
        for start, stop in intervals:
            num = max(int(np.ceil(40 * (stop - start) / length)), 1)
            grid = np.linspace(start, stop, num + 2)
            for i in range(1, len(grid) - 1):
                llr = objective(grid[i])
                if llr < best:
                    best, mean, low, upp = llr, grid[i], grid[i - 1], grid[i + 1]
        # the default tolerance for the mean in the units of the data
        res = optimize.fminbound(
            objective,
            low,
            upp,
            xtol=1e-5 * (self.endog.std() or 1.0),
            full_output=1,
            disp=0,
        )
        # the minimum and the error flag, the second and third of the output
        if res[1] <= best:
            mean = res[0]
        # the weights at the minimum, not at the last point that was tried
        llr = self._opt_var(mean)
        bound = ((mu_max - mu_min) / 2) ** 2
        if not self._converged and (
            sig2_0 < 0 or sig2_0 > bound or sig2_0 == 0 < bound
        ):
            # Popoviciu's inequality: no weights give the variance sig2_0, so
            # that the Newton iteration fails for every mean
            llr = np.inf
            self.new_weights = np.full(self.nobs, np.nan)
        else:
            _warn_not_converged(res[2], "bounded", "the mean")
            if not self._converged:
                _warn_newton("the mean")
        p_val = chi2.sf(llr, 1)
        if result_object is None and not return_weights:
            _warn_return_weights("DescStatUV.test_var")
        if result_object or return_weights:
            return EmpLikeTestResult(llr, p_val, self.new_weights.T)
        return llr, p_val

    def ci_var(self, lower_bound=None, upper_bound=None, sig=0.05):
        """
        Returns the confidence interval for the variance

        Parameters
        ----------
        lower_bound : float, optional
            The minimum value the lower confidence interval can
            take. The p-value from test_var(lower_bound) must be lower
            than the significance level. Default is the lower limit of
            the 99.98% confidence interval assuming normality, moved outward
            until it brackets the limit.

        upper_bound : float, optional
            The maximum value the upper confidence interval
            can take. The p-value from test_var(upper_bound) must be lower
            than the significance level.  Default is the upper limit of
            the 99.98% confidence interval assuming normality, moved outward
            until it brackets the limit.

        sig : float, optional
            The significance level. Default is .05

        Returns
        -------
        Interval : tuple of float
            Confidence interval for the variance

        Examples
        --------
        >>> import numpy as np
        >>> import statsmodels.api as sm
        >>> rng = np.random.default_rng(12345)
        >>> random_numbers = rng.standard_normal(100)
        >>> el_analysis = sm.emplike.DescStat(random_numbers)
        >>> el_analysis.ci_var()
        (0.692341, 1.152869)
        >>> el_analysis.ci_var(.5, 2)
        (0.692341, 1.152869)

        Notes
        -----
        If the function returns the error f(a) and f(b) must have
        different signs, consider lowering lower_bound and raising
        upper_bound.

        .. versionchanged:: 0.16.0

           The default bounds are moved outward until they bracket the
           limits.  They were not, so that this error was raised for data
           with heavier tails than the normal distribution.
        """
        endog = self.endog
        self.r0 = chi2.ppf(1 - sig, 1)
        # the bounds and the root finders share the ends of the brackets
        stat = functools.cache(self._ci_limits_var)
        if upper_bound is None:
            upper_bound = ((self.nobs - 1) * endog.var()) / (
                chi2.ppf(0.0001, self.nobs - 1)
            )
            upper_bound = _bracket_limit(stat, endog.var(), upper_bound)
        if lower_bound is None:
            lower_bound = ((self.nobs - 1) * endog.var()) / (
                chi2.ppf(0.9999, self.nobs - 1)
            )
            lower_bound = _bracket_limit(stat, endog.var(), lower_bound)
        # the default tolerance of brentq in the units of the variance
        xtol = 2e-12 * (endog.var() or 1.0)
        llim = optimize.brentq(stat, lower_bound, endog.var(), xtol=xtol)
        ulim = optimize.brentq(stat, endog.var(), upper_bound, xtol=xtol)
        return llim, ulim

    def plot_contour(
        self,
        mu_low,
        mu_high,
        var_low,
        var_high,
        mu_step,
        var_step,
        levs=(0.001, 0.01, 0.05, 0.1, 0.2),
    ):
        """
        Returns a plot of the confidence region for a univariate
        mean and variance.

        Parameters
        ----------
        mu_low : float
            Lowest value of the mean to plot

        mu_high : float
            Highest value of the mean to plot

        var_low : float
            Lowest value of the variance to plot

        var_high : float
            Highest value of the variance to plot

        mu_step : float
            Increments to evaluate the mean

        var_step : float
            Increments to evaluate the variance

        levs : sequence of float, optional
            Which values of significance the contour lines will be drawn.
            Must be given in increasing order. Default is
            (.001, .01, .05, .1, .2)

        Returns
        -------
        Figure
            The contour plot.
            In a Jupyter notebook, end the line with ``;`` or assign the result
            to avoid showing the figure twice.
        """
        fig, ax = utils.create_mpl_ax()
        ax.set_ylabel("Variance")
        ax.set_xlabel("Mean")
        mu_vect = list(np.arange(mu_low, mu_high, mu_step))
        var_vect = list(np.arange(var_low, var_high, var_step))
        z = []
        for sig0 in var_vect:
            self.sig2_0 = sig0
            for mu0 in mu_vect:
                z.append(self._opt_var(mu0, pval=True))
        z = np.asarray(z).reshape(len(var_vect), len(mu_vect))
        ax.contour(mu_vect, var_vect, z, levels=levs)
        return fig

    # the logarithm of negative weights, and differences of inf in the search
    @np.errstate(invalid="ignore")
    def _powell_mean_var(self, opt, skew0=None, kurt0=None):
        """
        Minimize a function of the nuisance mean and variance with Powell

        Parameters
        ----------
        opt : callable
            The function to minimize, of an array with the nuisance mean and
            variance.
        skew0, kurt0 : float, optional
            The hypothesized skewness and excess kurtosis, for a second start
            of the search.

        Returns
        -------
        tuple
            The full output of ``optimize.fmin_powell``.  The weights and
            whether the Newton iteration converged are those at the minimum.

        Notes
        -----
        The search is over ``(a, b)``, with the mean ``mean + std * a`` and
        the variance ``var * exp(b)``, from the sample mean and variance at
        ``(0, 0)``.  The variance stays positive, and the steps of the search
        do not depend on the location and the scale of the data.

        The surface has local minima, so that the search also starts from the
        mean and the variance of exponentially tilted weights that meet the
        hypothesis, if ``_moment_tilt_start`` finds them, and, if no weights
        meet it with the sample mean and variance, from those of
        ``_moment_start``.  The smallest minimum at which the Newton
        iteration converges is kept.
        """
        mean = self.endog.mean()
        var = self.endog.var()
        std = np.sqrt(var)

        def objective(params):
            llr = opt(np.array([mean + std * params[0], var * np.exp(params[1])]))
            # Some weights can be negative where the Newton iteration does not
            # converge.  They have no likelihood, and nan misleads the search.
            return np.inf if np.any(self.new_weights < 0) else llr

        def search(start):
            res = optimize.fmin_powell(objective, start, full_output=1, disp=0)
            # the weights at the minimum, not at the last point that was tried
            objective(res[0])
            return res, self._converged

        objective(np.zeros(2))
        start_converged = self._converged
        res, converged = search(np.zeros(2))
        if var > 0:
            starts = [_moment_tilt_start(self.endog, skew0, kurt0)]
            if not start_converged:
                starts.append(_moment_start(self.endog, skew0, kurt0))
            for start in starts:
                if start is not None:
                    start = np.array([(start[0] - mean) / std, np.log(start[1] / var)])
                    other, other_converged = search(start)
                    if (other_converged, -other[1]) > (converged, -res[1]):
                        res, converged = other, other_converged
            objective(res[0])
        return res

    @_returns_python_scalars
    def test_skew(self, skew0, return_weights=False, *, result_object=None):
        """
        Returns  -2 x log-likelihood and p-value for the hypothesized
        skewness.

        Parameters
        ----------
        skew0 : float
            Skewness value to be tested

        return_weights : bool, optional
            If True, function also returns the weights that
            maximize the likelihood ratio. Default is False.
        result_object : bool, optional
            Flag indicating whether to return the results as an
            ``EmpLikeTestResult`` NamedTuple instead of a plain tuple. When
            ``return_weights=True`` the NamedTuple holds the same three
            elements as the legacy tuple, so it unpacks identically and is
            always returned, with no warning. When ``return_weights=False``
            the legacy two-element tuple is returned by default and a
            ``FutureWarning`` is issued.

            .. deprecated:: 0.15.0

                In release 0.17.0 or after July 2027, whichever is later, the
                default will change to always return an
                ``EmpLikeTestResult``. Set ``result_object=True`` to opt in
                now, or ``result_object=False`` to silence the warning and
                keep the current return type.

        Returns
        -------
        EmpLikeTestResult or tuple
            If ``result_object=True`` or ``return_weights=True``, a
            NamedTuple with fields ``llr``, ``pvalue`` and ``weights``. See
            :class:`~statsmodels.emplike.descriptive.EmpLikeTestResult`.

            Otherwise (the deprecated default), the plain ``(llr, pvalue)``
            tuple.

        Warns
        -----
        ConvergenceWarning
            If the Powell optimization over the mean and the variance does
            not converge.  The statistic is then the smallest value found,
            which may be too large, and the p-value may be too small.

            .. versionchanged:: 0.16.0

               The statistic was returned without a warning.

        ConvergenceWarning
            If the Newton iteration for the Lagrange multiplier does not
            converge at the smallest value found, so that the weights do
            not meet the hypothesis.

            .. versionchanged:: 0.16.0

               The statistic, which is then not an empirical likelihood
               ratio statistic, was returned without a warning.

        Notes
        -----
        The empirical likelihood ratio can have several local maxima in the
        mean and the variance.  The search starts from the sample mean and
        variance and from those of weights that meet the hypothesis and have
        a large empirical likelihood, and the smallest minimum of the
        statistic is used.  A smaller minimum can still be missed, mostly in
        small samples.

        .. versionchanged:: 0.16.0

           Only the sample mean and variance were used as a start, so that
           the statistic could be too large.
        """
        result_object = bool_like(result_object, "result_object", optional=True)
        self.skew0 = skew0
        res = self._powell_mean_var(self._opt_skew, skew0=skew0)
        # the minimum and the warning flag, the last of the output
        llr = res[1]
        _warn_not_converged(res[-1], "Powell", "the mean and the variance")
        if not self._converged:
            _warn_newton("the mean and the variance")
        p_val = chi2.sf(llr, 1)
        if result_object is None and not return_weights:
            _warn_return_weights("DescStatUV.test_skew")
        if result_object or return_weights:
            return EmpLikeTestResult(llr, p_val, self.new_weights.T)
        return llr, p_val

    @_returns_python_scalars
    def test_kurt(self, kurt0, return_weights=False, *, result_object=None):
        """
        Returns -2 x log-likelihood and the p-value for the hypothesized
        kurtosis.

        Parameters
        ----------
        kurt0 : float
            Kurtosis value to be tested

        return_weights : bool, optional
            If True, function also returns the weights that
            maximize the likelihood ratio. Default is False.
        result_object : bool, optional
            Flag indicating whether to return the results as an
            ``EmpLikeTestResult`` NamedTuple instead of a plain tuple. When
            ``return_weights=True`` the NamedTuple holds the same three
            elements as the legacy tuple, so it unpacks identically and is
            always returned, with no warning. When ``return_weights=False``
            the legacy two-element tuple is returned by default and a
            ``FutureWarning`` is issued.

            .. deprecated:: 0.15.0

                In release 0.17.0 or after July 2027, whichever is later, the
                default will change to always return an
                ``EmpLikeTestResult``. Set ``result_object=True`` to opt in
                now, or ``result_object=False`` to silence the warning and
                keep the current return type.

        Returns
        -------
        EmpLikeTestResult or tuple
            If ``result_object=True`` or ``return_weights=True``, a
            NamedTuple with fields ``llr``, ``pvalue`` and ``weights``. See
            :class:`~statsmodels.emplike.descriptive.EmpLikeTestResult`.

            Otherwise (the deprecated default), the plain ``(llr, pvalue)``
            tuple.

        Warns
        -----
        ConvergenceWarning
            If the Powell optimization over the mean and the variance does
            not converge.  The statistic is then the smallest value found,
            which may be too large, and the p-value may be too small.

            .. versionchanged:: 0.16.0

               The statistic was returned without a warning.

        ConvergenceWarning
            If the Newton iteration for the Lagrange multiplier does not
            converge at the smallest value found, so that the weights do
            not meet the hypothesis.  Infinite statistics, described in the
            notes, are not warned about.

            .. versionchanged:: 0.16.0

               The statistic, which is then not an empirical likelihood
               ratio statistic, was returned without a warning.

        Notes
        -----
        `kurt0` is an excess kurtosis, which is at least -2 for every
        distribution.  The empirical likelihood ratio is 0 for every mean and
        variance if `kurt0` is smaller than -2, and the test statistic is
        infinite: ``llr`` is ``inf``, the p-value is 0 and the weights are
        nan.

        .. versionchanged:: 0.16.0

           Such a `kurt0` gave a large finite statistic, which depended on
           the iteration limit of the Newton iteration for the Lagrange
           multiplier.

        The empirical likelihood ratio can have several local maxima in the
        mean and the variance.  The search starts from the sample mean and
        variance and from those of weights that meet the hypothesis and have
        a large empirical likelihood, and the smallest minimum of the
        statistic is used.  A smaller minimum can still be missed, mostly in
        small samples.

        .. versionchanged:: 0.16.0

           Only the sample mean and variance were used as a start, so that
           the statistic could be too large.
        """
        result_object = bool_like(result_object, "result_object", optional=True)
        self.kurt0 = kurt0
        res = self._powell_mean_var(self._opt_kurt, kurt0=kurt0)
        # the minimum and the warning flag, the last of the output
        llr = res[1]
        if not self._converged and kurt0 < -2:
            # the fourth central moment is at least the squared variance, so
            # that the Newton iteration fails for every mean and variance
            llr = np.inf
            self.new_weights = np.full(self.nobs, np.nan)
        else:
            _warn_not_converged(res[-1], "Powell", "the mean and the variance")
            if not self._converged:
                _warn_newton("the mean and the variance")
        p_val = chi2.sf(llr, 1)
        if result_object is None and not return_weights:
            _warn_return_weights("DescStatUV.test_kurt")
        if result_object or return_weights:
            return EmpLikeTestResult(llr, p_val, self.new_weights.T)
        return llr, p_val

    @_returns_python_scalars
    def test_joint_skew_kurt(
        self, skew0, kurt0, return_weights=False, *, result_object=None
    ):
        """
        Returns - 2 x log-likelihood and the p-value for the joint
        hypothesis test for skewness and kurtosis

        Parameters
        ----------
        skew0 : float
            Skewness value to be tested
        kurt0 : float
            Kurtosis value to be tested

        return_weights : bool, optional
            If True, function also returns the weights that
            maximize the likelihood ratio. Default is False.
        result_object : bool, optional
            Flag indicating whether to return the results as an
            ``EmpLikeTestResult`` NamedTuple instead of a plain tuple. When
            ``return_weights=True`` the NamedTuple holds the same three
            elements as the legacy tuple, so it unpacks identically and is
            always returned, with no warning. When ``return_weights=False``
            the legacy two-element tuple is returned by default and a
            ``FutureWarning`` is issued.

            .. deprecated:: 0.15.0

                In release 0.17.0 or after July 2027, whichever is later, the
                default will change to always return an
                ``EmpLikeTestResult``. Set ``result_object=True`` to opt in
                now, or ``result_object=False`` to silence the warning and
                keep the current return type.

        Returns
        -------
        EmpLikeTestResult or tuple
            If ``result_object=True`` or ``return_weights=True``, a
            NamedTuple with fields ``llr``, ``pvalue`` and ``weights``. See
            :class:`~statsmodels.emplike.descriptive.EmpLikeTestResult`.

            Otherwise (the deprecated default), the plain ``(llr, pvalue)``
            tuple.

        Warns
        -----
        ConvergenceWarning
            If the Powell optimization over the mean and the variance does
            not converge.  The statistic is then the smallest value found,
            which may be too large, and the p-value may be too small.

            .. versionchanged:: 0.16.0

               The statistic was returned without a warning.

        ConvergenceWarning
            If the Newton iteration for the Lagrange multiplier does not
            converge at the smallest value found, so that the weights do
            not meet the hypothesis.  Infinite statistics, described in the
            notes, are not warned about.

            .. versionchanged:: 0.16.0

               The statistic, which is then not an empirical likelihood
               ratio statistic, was returned without a warning.

        Notes
        -----
        `kurt0` is an excess kurtosis.  The excess kurtosis of every
        distribution is at least its squared skewness minus 2 (Pearson's
        inequality), so the empirical likelihood ratio is 0 for every mean
        and variance if `kurt0` is smaller than ``skew0 ** 2 - 2``, and the
        test statistic is infinite: ``llr`` is ``inf``, the p-value is 0 and
        the weights are nan.  Every weighting of data with only two distinct
        values has an excess kurtosis of exactly ``skew0 ** 2 - 2``, so that
        the statistic is also infinite if `kurt0` is larger for such data.

        .. versionchanged:: 0.16.0

           Such a hypothesis gave a large finite statistic, which depended on
           the iteration limit of the Newton iteration for the Lagrange
           multiplier, or nan.

        The empirical likelihood ratio can have several local maxima in the
        mean and the variance.  The search starts from the sample mean and
        variance and from those of weights that meet the hypothesis and have
        a large empirical likelihood, and the smallest minimum of the
        statistic is used.  A smaller minimum can still be missed, mostly in
        small samples.

        .. versionchanged:: 0.16.0

           Only the sample mean and variance were used as a start, so that
           the statistic could be too large.

        For data with three distinct values, the weights that meet the
        hypothesis are isolated points, at which the estimating equations
        have only two independent directions, so that the search over the
        mean and the variance cannot reach them.  The weights are then
        computed directly: the shares of the three values solve polynomial
        equations, the weights of the observations of each value are equal,
        and the solution with the largest empirical likelihood is used.  The
        statistic is infinite if there is no solution with positive shares.

        .. versionchanged:: 0.16.0

           The search stopped near a solution, with weights whose kurtosis
           was off by about 1e-4, and without a warning, or warned that the
           Newton iteration did not converge.
        """
        result_object = bool_like(result_object, "result_object", optional=True)
        self.skew0 = skew0
        self.kurt0 = kurt0
        values, inverse, counts = np.unique(
            self.endog, return_inverse=True, return_counts=True
        )
        solutions = None
        if values.size == 3:
            solutions = _three_point_probs(values, skew0, kurt0)
        if solutions is not None:
            if solutions:
                # the weights of the observations of a value are equal at the
                # largest empirical likelihood with these shares
                shares = max(solutions, key=lambda p: counts @ np.log(p / counts))
                self.new_weights = (shares / counts)[inverse.ravel()]
                llr = -2 * np.sum(np.log(self.nobs * self.new_weights))
            else:
                llr = np.inf
                self.new_weights = np.full(self.nobs, np.nan)
        else:
            res = self._powell_mean_var(self._opt_skew_kurt, skew0, kurt0)
            # the minimum and the warning flag, the last of the output
            llr = res[1]
            # Pearson's inequality, which every weighting of data with two values
            # meets with equality
            two_values = values.size == 2
            if not self._converged and (
                kurt0 < skew0**2 - 2 or (two_values and kurt0 > skew0**2 - 2)
            ):
                # the Newton iteration fails for every mean and variance
                llr = np.inf
                self.new_weights = np.full(self.nobs, np.nan)
            else:
                _warn_not_converged(res[-1], "Powell", "the mean and the variance")
                if not self._converged:
                    _warn_newton("the mean and the variance")
        p_val = chi2.sf(llr, 2)
        if result_object is None and not return_weights:
            _warn_return_weights("DescStatUV.test_joint_skew_kurt")
        if result_object or return_weights:
            return EmpLikeTestResult(llr, p_val, self.new_weights.T)
        return llr, p_val

    def ci_skew(self, sig=0.05, upper_bound=None, lower_bound=None):
        """
        Returns the confidence interval for skewness

        Parameters
        ----------
        sig : float, optional
            The significance level.  Default is .05

        upper_bound : float, optional
            Maximum value of skewness the upper limit can be.
            Default is .99 confidence limit assuming normality, moved
            outward until it brackets the limit.

        lower_bound : float, optional
            Minimum value of skewness the lower limit can be.
            Default is .99 confidence level assuming normality, moved
            outward until it brackets the limit.

        Returns
        -------
        Interval : tuple of float
            Confidence interval for the skewness

        Notes
        -----
        If function returns f(a) and f(b) must have different signs, consider
        expanding lower and upper bounds

        .. versionchanged:: 0.16.0

           The default bounds are moved outward until they bracket the
           limits.  They were not, so that this error was raised for many
           data sets, mostly with heavier tails than the normal
           distribution.
        """
        nobs = self.nobs
        endog = self.endog
        estimate = skew(endog)
        self.r0 = chi2.ppf(1 - sig, 1)
        # the bounds and the root finders share the ends of the brackets
        stat = functools.cache(self._ci_limits_skew)
        if upper_bound is None:
            upper_bound = (
                estimate
                + 2.5
                * (
                    (6.0 * nobs * (nobs - 1.0))
                    / ((nobs - 2.0) * (nobs + 1.0) * (nobs + 3.0))
                )
                ** 0.5
            )
            upper_bound = _bracket_limit(stat, estimate, upper_bound)
        if lower_bound is None:
            lower_bound = (
                estimate
                - 2.5
                * (
                    (6.0 * nobs * (nobs - 1.0))
                    / ((nobs - 2.0) * (nobs + 1.0) * (nobs + 3.0))
                )
                ** 0.5
            )
            lower_bound = _bracket_limit(stat, estimate, lower_bound)
        llim = optimize.brentq(stat, lower_bound, estimate)
        ulim = optimize.brentq(stat, estimate, upper_bound)
        return llim, ulim

    def ci_kurt(self, sig=0.05, upper_bound=None, lower_bound=None):
        """
        Returns the confidence interval for kurtosis

        Parameters
        ----------
        sig : float, optional
            The significance level.  Default is .05

        upper_bound : float, optional
            Maximum value of kurtosis the upper limit can be.
            Default is .99 confidence limit assuming normality, moved
            outward until it brackets the limit.

        lower_bound : float, optional
            Minimum value of kurtosis the lower limit can be.
            Default is .99 confidence limit assuming normality, moved
            outward until it brackets the limit.

        Returns
        -------
        Interval : tuple of float
            Lower and upper confidence limit

        Notes
        -----
        If function returns f(a) and f(b) must have different signs, consider
        expanding the bounds.  Consider using test_kurt to find values close
        to the desired significance level.

        .. versionchanged:: 0.16.0

           The default bounds are moved outward until they bracket the
           limits.  They were not, so that this error was raised for many
           data sets, mostly with heavier tails than the normal
           distribution.
        """
        endog = self.endog
        nobs = self.nobs
        estimate = kurtosis(endog)
        self.r0 = chi2.ppf(1 - sig, 1)
        # the bounds and the root finders share the ends of the brackets
        stat = functools.cache(self._ci_limits_kurt)
        if upper_bound is None:
            upper_bound = estimate + (
                2.5
                * (
                    2.0
                    * (
                        (6.0 * nobs * (nobs - 1.0))
                        / ((nobs - 2.0) * (nobs + 1.0) * (nobs + 3.0))
                    )
                    ** 0.5
                )
                * (((nobs**2.0) - 1.0) / ((nobs - 3.0) * (nobs + 5.0))) ** 0.5
            )
            upper_bound = _bracket_limit(stat, estimate, upper_bound)
        if lower_bound is None:
            lower_bound = estimate - (
                2.5
                * (
                    2.0
                    * (
                        (6.0 * nobs * (nobs - 1.0))
                        / ((nobs - 2.0) * (nobs + 1.0) * (nobs + 3.0))
                    )
                    ** 0.5
                )
                * (((nobs**2.0) - 1.0) / ((nobs - 3.0) * (nobs + 5.0))) ** 0.5
            )
            lower_bound = _bracket_limit(stat, estimate, lower_bound)
        llim = optimize.brentq(stat, lower_bound, estimate)
        ulim = optimize.brentq(stat, estimate, upper_bound)
        return llim, ulim


class DescStatMV(_OptFuncts):
    """
    A class for conducting inference on multivariate means and correlation

    Parameters
    ----------
    endog : ndarray
        Data to be analyzed

    Attributes
    ----------
    endog : ndarray
        Data to be analyzed

    nobs : int
        Number of observations

    Notes
    -----
    .. versionchanged:: 0.16.0

       Complex ``endog`` with a nonzero imaginary part is deprecated and gives a
       ``FutureWarning``. It will raise a ``TypeError`` after statsmodels 0.18 is
       released.

    .. versionchanged:: 0.16.0

       The tests of the mean and the correlation and the confidence interval
       for the correlation do not depend on the units of the data.  The
       Newton iteration for the Lagrange multiplier and the search over the
       means and the variances in ``test_corr`` had absolute tolerances, so
       that the statistics were wrong for data with a small variance, and
       ``ci_corr`` raised a ValueError.
    """

    def __init__(self, endog):
        # The columns of endog, to which mu_array of mv_test_mean is matched
        self._endog_columns = None
        if isinstance(endog, pd.DataFrame):
            self._endog_columns = endog.columns
        endog = array_like(endog, "endog", dtype=np.floating, allow_complex=False)
        self.endog = endog
        self.nobs = endog.shape[0]

    @_returns_python_scalars
    def mv_test_mean(self, mu_array, return_weights=False, *, result_object=None):
        """
        Returns -2 x log likelihood and the p-value
        for a multivariate hypothesis test of the mean

        Parameters
        ----------
        mu_array : array_like
            Hypothesized values for the mean.  Must have same number of
            elements as columns in endog

            .. versionchanged:: 0.16.0

               Lists and other array_like values are accepted. Only an
               ndarray was accepted before.

            .. deprecated:: 0.16.0

               A Series `mu_array` is paired with the columns of `endog`
               by position, with a ``LabelMatchingWarning`` where matching
               it by label would change the result. After statsmodels 0.18
               is released, its index is matched to the columns of a
               DataFrame `endog`, as it is now with the option
               ``future.match_labels`` (see :ref:`labelled_inputs`).

        return_weights : bool, optional
            If True, returns the weights that maximize the
            likelihood of mu_array. Default is False.
        result_object : bool, optional
            Flag indicating whether to return the results as an
            ``EmpLikeTestResult`` NamedTuple instead of a plain tuple. When
            ``return_weights=True`` the NamedTuple holds the same three
            elements as the legacy tuple, so it unpacks identically and is
            always returned, with no warning. When ``return_weights=False``
            the legacy two-element tuple is returned by default and a
            ``FutureWarning`` is issued.

            .. deprecated:: 0.15.0

                In release 0.17.0 or after July 2027, whichever is later, the
                default will change to always return an
                ``EmpLikeTestResult``. Set ``result_object=True`` to opt in
                now, or ``result_object=False`` to silence the warning and
                keep the current return type.

        Returns
        -------
        EmpLikeTestResult or tuple
            If ``result_object=True`` or ``return_weights=True``, a
            NamedTuple with fields ``llr``, ``pvalue`` and ``weights``. See
            :class:`~statsmodels.emplike.descriptive.EmpLikeTestResult`.

            Otherwise (the deprecated default), the plain ``(llr, pvalue)``
            tuple.

        Warns
        -----
        ConvergenceWarning
            If the Newton iteration for the Lagrange multiplier does not
            converge although `mu_array` is inside the convex hull of the
            observations, which can happen very close to its boundary.  The
            statistic may then be too small and the p-value too large.

            .. versionchanged:: 0.16.0

               The statistic was returned without a warning.

        Notes
        -----
        The empirical likelihood ratio is 0 if `mu_array` is not strictly
        inside the convex hull of the observations, since then no weights on
        the observations that have the mean `mu_array` are all positive.  The
        test statistic is then infinite: ``llr`` is ``inf``, the p-value is 0
        and the weights are nan.  The Newton iteration for the Lagrange
        multiplier does not converge for such a mean; when it does not
        converge, a linear program checks whether `mu_array` is strictly
        inside the convex hull.

        .. versionchanged:: 0.16.0

           A `mu_array` outside the convex hull or on its boundary gave a
           large finite statistic, which depended on the iteration limit,
           with a p-value close to 0 and weights that did not sum to 1.
        """
        result_object = bool_like(result_object, "result_object", optional=True)
        # The elements of mu_array are the means of the columns of endog
        columns = getattr(self, "_endog_columns", None)
        if columns is not None and len(columns) != self.endog.shape[1]:
            columns = None
        mu_array = match_by_labels(
            mu_array,
            names=["mu_array"],
            func="DescStatMV.mv_test_mean",
            reference=columns,
            reference_name="endog.columns",
        ).arrays[0]
        mu_array = array_like(mu_array, "mu_array", ndim=1)
        endog = self.endog
        nobs = self.nobs
        if len(mu_array) != endog.shape[1]:
            raise ValueError(
                "mu_array must have the same number of "
                "elements as the columns of the data."
            )
        mu_array = mu_array.reshape(1, endog.shape[1])
        means = np.ones((endog.shape[0], endog.shape[1]))
        means = mu_array * means
        est_vect = endog - means
        start_vals = np.zeros(endog.shape[1])
        eta_star, converged = self._modif_newton(
            start_vals, est_vect, np.ones(nobs) * (1.0 / nobs), return_converged=True
        )
        if not converged and not _inside_hull(est_vect):
            # the likelihood ratio is 0 outside the convex hull and on it
            self.new_weights = np.full(nobs, np.nan)
            llr, p_val = np.inf, 0.0
        else:
            if not converged:
                warnings.warn(
                    "The Newton iteration for the Lagrange multiplier did not "
                    "converge, so the statistic may be too small and the "
                    "p-value too large.",
                    ConvergenceWarning,
                    stacklevel=_stacklevel_outside_statsmodels(),
                )
            denom = 1 + np.dot(eta_star, est_vect.T)
            self.new_weights = 1 / nobs * 1 / denom
            llr = -2 * np.sum(np.log(nobs * self.new_weights))
            p_val = chi2.sf(llr, mu_array.shape[1])
        if result_object is None and not return_weights:
            _warn_return_weights("DescStatMV.mv_test_mean")
        if result_object or return_weights:
            return EmpLikeTestResult(llr, p_val, self.new_weights.T)
        return llr, p_val

    def mv_mean_contour(
        self,
        mu1_low,
        mu1_upp,
        mu2_low,
        mu2_upp,
        step1,
        step2,
        levs=(0.001, 0.01, 0.05, 0.1, 0.2),
        var1_name=None,
        var2_name=None,
        plot_dta=False,
    ):
        """
        Creates a confidence region plot for the mean of bivariate data

        Parameters
        ----------
        mu1_low : float
            Minimum value of the mean for variable 1
        mu1_upp : float
            Maximum value of the mean for variable 1
        mu2_low : float
            Minimum value of the mean for variable 2
        mu2_upp : float
            Maximum value of the mean for variable 2
        step1 : float
            Increment of evaluations for variable 1
        step2 : float
            Increment of evaluations for variable 2
        levs : sequence of float, optional
            The p-values at which the contour lines are drawn, in
            increasing order.  Default =  (.001, .01, .05, .1, .2)
        var1_name : str, optional
            Name of variable 1 to be plotted on the x-axis
        var2_name : str, optional
            Name of variable 2 to be plotted on the y-axis
        plot_dta : bool, optional
            If True, makes a scatter plot of the data on
            top of the contour plot. Default is False.

        Returns
        -------
        Figure
            The contour plot of the p-value of the test of the mean.
            In a Jupyter notebook, end the line with ``;`` or assign the result
            to avoid showing the figure twice.

        Notes
        -----
        The smaller the step size, the more accurate the intervals
        will be

        If the function returns optimization failed, consider narrowing
        the boundaries of the plot

        Examples
        --------
        >>> import numpy as np
        >>> import statsmodels.api as sm
        >>> rng = np.random.default_rng(12345)
        >>> two_rvs = rng.standard_normal((20, 2))
        >>> el_analysis = sm.emplike.DescStat(two_rvs)
        >>> contourp = el_analysis.mv_mean_contour(-1.5, 1.5, -1.5, 1.5, .1, .1)
        >>> contourp.show()
        """
        if self.endog.shape[1] != 2:
            raise ValueError("Data must contain exactly two variables")
        fig, ax = utils.create_mpl_ax()
        if var2_name is None:
            ax.set_ylabel("Variable 2")
        else:
            ax.set_ylabel(var2_name)
        if var1_name is None:
            ax.set_xlabel("Variable 1")
        else:
            ax.set_xlabel(var1_name)
        x = np.arange(mu1_low, mu1_upp, step1)
        y = np.arange(mu2_low, mu2_upp, step2)
        pairs = itertools.product(x, y)
        z = []
        for i in pairs:
            # levs are p-values (significance levels), so contour the
            # p-value, not the unbounded -2 log-likelihood ratio.
            z.append(self.mv_test_mean(np.asarray(i), result_object=True).pvalue)
        X, Y = np.meshgrid(x, y)
        z = np.asarray(z)
        z = z.reshape(X.shape[1], Y.shape[0])
        ax.contour(x, y, z.T, levels=levs)
        if plot_dta:
            ax.plot(self.endog[:, 0], self.endog[:, 1], "bo")
        return fig

    @_returns_python_scalars
    def test_corr(self, corr0, return_weights=0, *, result_object=None):
        """
        Returns -2 x log-likelihood ratio and  p-value for the
        correlation coefficient between 2 variables

        Parameters
        ----------
        corr0 : float
            Hypothesized value to be tested

        return_weights : bool, optional
            If True, returns the weights that maximize
            the log-likelihood at the hypothesized value
        result_object : bool, optional
            Flag indicating whether to return the results as an
            ``EmpLikeTestResult`` NamedTuple instead of a plain tuple. When
            ``return_weights=True`` the NamedTuple holds the same three
            elements as the legacy tuple, so it unpacks identically and is
            always returned, with no warning. When ``return_weights=False``
            the legacy two-element tuple is returned by default and a
            ``FutureWarning`` is issued.

            .. deprecated:: 0.15.0

                In release 0.17.0 or after July 2027, whichever is later, the
                default will change to always return an
                ``EmpLikeTestResult``. Set ``result_object=True`` to opt in
                now, or ``result_object=False`` to silence the warning and
                keep the current return type.

        Returns
        -------
        EmpLikeTestResult or tuple
            If ``result_object=True`` or ``return_weights=True``, a
            NamedTuple with fields ``llr``, ``pvalue`` and ``weights``. See
            :class:`~statsmodels.emplike.descriptive.EmpLikeTestResult`.

            Otherwise (the deprecated default), the plain ``(llr, pvalue)``
            tuple.

        Warns
        -----
        ConvergenceWarning
            If the Nelder-Mead optimization over the means and the variances
            does not converge.  The statistic is then the smallest value
            found, which may be too large, and the p-value may be too small.

            .. versionchanged:: 0.16.0

               The statistic was returned without a warning.

        ConvergenceWarning
            If the Newton iteration for the Lagrange multiplier does not
            converge at the smallest value found, so that the weights do
            not meet the hypothesis.  Infinite statistics, described in the
            notes, are not warned about.

            .. versionchanged:: 0.16.0

               The statistic, which is then not an empirical likelihood
               ratio statistic, was returned without a warning.

        Notes
        -----
        The empirical likelihood ratio is 0 for every mean and variance if
        no positive weights give the correlation `corr0`, and the test
        statistic is infinite: ``llr`` is ``inf``, the p-value is 0 and the
        weights are nan.  This is the case if the absolute value of `corr0`
        is larger than 1, or is 1 and the data are not on a line, if the data
        are on a line and `corr0` is not the sign of its slope, and if no
        pair of observations has a negative product of the differences of
        the two variables while some pair has a positive one and `corr0` is
        not positive, or the reverse.

        .. versionchanged:: 0.16.0

           Such a `corr0` gave a large finite statistic, which depended on
           the iteration limit of the Newton iteration for the Lagrange
           multiplier.

        .. versionchanged:: 0.16.0

           A `corr0` of 1 or -1 for data that are not on a line gave a large
           finite statistic with a ``ConvergenceWarning``, or for data near a
           line a small one without a warning.

        It is also the case for every `corr0` if a column is constant, since
        every weighting of it has a variance of 0, so that no weights have a
        correlation.  If the data are on a line and `corr0` is the sign of its
        slope, every weighting has the correlation `corr0`, and the statistic
        is 0 with equal weights.

        .. versionchanged:: 0.16.0

           A constant column gave a statistic of about 0, a p-value of 1 and
           equal weights for every `corr0`.

        The statistic can have several local minima over the means and the
        variances.  The Nelder-Mead search starts from the sample means and
        variances and from those of weights proportional to
        ``exp(t * z0 * z1)`` with the correlation `corr0`, where ``z0`` and
        ``z1`` are the standardized data.  If no weights give `corr0` with
        the sample means and variances, it also starts from those of equal
        weights mixed with a pair of observations.  The smallest minimum at
        which the Newton iteration for the Lagrange multiplier converges is
        used, and the search is restarted there, once and then, up to 10
        times, while it stops at its iteration limit.  The search can still
        stop at a local minimum that is not the smallest.

        .. versionchanged:: 0.16.0

           Only the sample means and variances were used as a start.  A
           `corr0` far from the sample correlation gave a large statistic
           with weights that did not sum to 1, and the search could stop at
           a local minimum or short of one.

        .. versionchanged:: 0.16.0

           The search over the means and the variances rejects negative
           variances.  It tried them with a RuntimeWarning about the square
           root of a negative number.

        For data near a line the estimating equations of the variances and
        the correlation are combined so that they keep the distance from the
        line, and the restarts are in coordinates relative to the line, in
        which the statistic changes at similar rates, so that the search is
        not stretched along it.

        .. versionchanged:: 0.16.0

           For data with one less the absolute value of the sample
           correlation below about 1e-7, the statistic lost its precision,
           and could be about 0 at a `corr0` that is not the sample
           correlation.  The search, stretched along the line, stopped a few
           percent above the minimum for one less the correlation of 1e-9.
        """
        result_object = bool_like(result_object, "result_object", optional=True)
        nobs = self.nobs
        endog = self.endog
        if endog.shape[1] != 2:
            raise NotImplementedError("Correlation matrix not yet implemented")
        mean = endog.mean(0)
        var = endog.var(0)
        constant = np.any(np.all(endog == endog[0], axis=0))
        line_sign = np.nan if constant else _line_sign(endog)
        if constant:
            # Every weighting of a constant column has a variance of 0, so
            # that no weights have a correlation
            llr = np.inf
            self.new_weights = np.full(nobs, np.nan)
        elif corr0 == line_sign:
            # every weighting of points on a line has the correlation corr0,
            # so that equal weights maximize the likelihood
            llr = 0.0
            self.new_weights = np.full(nobs, 1.0 / nobs)
        else:
            sign = _concordance(endog[:, 0], endog[:, 1])
            collinear = not np.isnan(line_sign)
            impossible = (
                # the Cauchy-Schwarz inequality, an equality only for points on
                # a line, whose correlation of the sign of the slope is above
                abs(corr0) >= 1
                # every weighting has a covariance of the sign of every pair
                or sign * corr0 < 0
                or (sign != 0 and corr0 == 0)
                # every weighting of points on a line has a correlation of
                # 1 or -1
                or (collinear and abs(corr0) < 1)
            )
            # The search is over the means and the variances in units of the
            # standard deviations and the variances of the data, so that it
            # does not depend on the units.  Its first steps change each by 5%.
            units = np.array([np.sqrt(var[0]), var[0], np.sqrt(var[1]), var[1]])
            nuis0 = np.array([mean[0], var[0], mean[1], var[1]]) / units

            x0 = np.zeros(5)
            weights0 = np.array([1.0 / nobs] * int(nobs))

            def objective(params):
                return self._opt_correl(
                    units * params, corr0, endog, nobs, x0, weights0
                )

            # Near a line the statistic changes fast across it and slowly
            # along it, so that the search, stretched along the line, can
            # stop short of a minimum.  The restarts are in the coordinates
            # 1 + m0, v0, 1 + (m1 - s * m0) / h and 1 + (v1 - v0) / h, where
            # m0, m1, v0 and v1 are the means and the variances of the data
            # standardized with the sample means and variances, z0 and z1,
            # s is the sign of the sample correlation and h the standard
            # deviation of z1 - s * z0, in which it changes at similar rates.
            std = (endog - mean) / np.sqrt(var)
            sample_coords = mean / np.sqrt(var)
            corr_sign = -1.0 if np.mean(std[:, 0] * std[:, 1]) < 0 else 1.0
            # 0 only for points on a line, for which every correlation tested
            # is impossible, so that there are no restarts
            spread = np.std(std[:, 1] - corr_sign * std[:, 0])

            def to_params(coords):
                m0 = coords[0] - 1
                m1 = corr_sign * m0 + spread * (coords[2] - 1)
                v1 = coords[1] + spread * (coords[3] - 1)
                means = sample_coords + np.array([m0, m1])
                return np.array([means[0], coords[1], means[1], v1])

            def to_coords(params):
                m0, m1 = params[::2] - sample_coords
                v0, v1 = params[1::2]
                diff_m = (m1 - corr_sign * m0) / spread
                return np.array([1 + m0, v0, 1 + diff_m, 1 + (v1 - v0) / spread])

            def search(start, line=False):
                if line:
                    res = optimize.fmin(
                        lambda coords: objective(to_params(coords)),
                        to_coords(start),
                        full_output=1,
                        disp=0,
                    )
                    res = (to_params(res[0]),) + res[1:]
                else:
                    res = optimize.fmin(objective, start, full_output=1, disp=0)
                # whether the Newton iteration converges at the minimum
                objective(res[0])
                return res, self._converged

            objective(nuis0)
            start_converged = self._converged
            res, converged = search(nuis0)
            if not impossible:
                # The surface has local minima, so that the search also
                # starts from the means and the variances of exponentially
                # tilted weights with the correlation corr0, and, if no
                # weights give it with the sample values, from those of equal
                # weights mixed with a pair.  The smallest minimum at which
                # the Newton iteration converges is kept.
                starts = [_corr_tilt_start(endog, corr0)]
                if not start_converged:
                    starts.append(_corr_start(endog, corr0))
                for start in starts:
                    if start is not None:
                        other, other_converged = search(start / units)
                        if (other_converged, -other[1]) > (converged, -res[1]):
                            res, converged = other, other_converged
                # Nelder-Mead can stop short of a minimum, near a line or at
                # its iteration limit, so that it is restarted where it
                # stopped, in the coordinates relative to the line, once and
                # then while it stops at its iteration limit, up to 10 times
                for _ in range(10):
                    other, other_converged = search(res[0], line=True)
                    if (other_converged, -other[1]) < (converged, -res[1]):
                        break
                    res, converged = other, other_converged
                    if not res[-1]:
                        break
            # the minimum and the warning flag, the last of the output
            llr = objective(res[0])
            if not self._converged and impossible:
                # the Newton iteration fails for every mean and variance
                llr = np.inf
                self.new_weights = np.full(nobs, np.nan)
            else:
                _warn_not_converged(
                    res[-1], "Nelder-Mead", "the means and the variances"
                )
                if not self._converged:
                    _warn_newton("the means and the variances")
        p_val = chi2.sf(llr, 1)
        if result_object is None and not return_weights:
            _warn_return_weights("DescStatMV.test_corr")
        if result_object or return_weights:
            return EmpLikeTestResult(llr, p_val, self.new_weights.T)
        return llr, p_val

    def ci_corr(self, sig=0.05, upper_bound=None, lower_bound=None):
        """
        Returns the confidence intervals for the correlation coefficient

        Parameters
        ----------
        sig : float, optional
            The significance level.  Default is .05

        upper_bound : float, optional
            Maximum value the upper confidence limit can be.  Default is the
            99% confidence limit of Fisher's z transformation assuming
            normality, moved outward on that scale until the statistic there
            is above the critical value.

        lower_bound : float, optional
            Minimum value the lower confidence limit can be.  Default is the
            99% confidence limit of Fisher's z transformation assuming
            normality, moved outward on that scale until the statistic there
            is above the critical value.

            .. versionchanged:: 0.16.0

               The default bounds are those of Fisher's z transformation,
               moved outward until they bracket the limits.  They were
               ``r +- 2.5 * sqrt((1 - r**2) / (nobs - 2))``, with ``r`` the
               sample correlation, capped at 0.999 and -0.999.  A limit
               beyond the cap, for a sample correlation near 1 or -1, raised
               a ``ValueError`` from the root finder.

        Returns
        -------
        Interval : tuple of float
            Confidence interval for the correlation.  For points on a line,
            ``(1.0, 1.0)`` if its slope is positive and ``(-1.0, -1.0)`` if
            it is negative: every weighting has that correlation, so that
            ``test_corr`` is finite only there.

            .. versionchanged:: 0.16.0

               Points on a line raised a ``ValueError`` from the root finder.

        Raises
        ------
        ValueError
            If a column is constant.  Every weighting of it has a variance of
            0, so that no weights give a correlation, ``test_corr`` is
            ``inf`` for every value and the interval is empty.

            .. versionchanged:: 0.16.0

               The root finder raised a ``ValueError`` about a function
               value of nan, after a ``RuntimeWarning`` about the sample
               correlation.
        """
        endog = self.endog
        nobs = self.nobs
        if np.any(np.all(endog == endog[0], axis=0)):
            raise ValueError(
                "The confidence interval for the correlation is empty when a "
                "column is constant: no weights give a correlation, and "
                "test_corr is inf for every value."
            )
        line_sign = _line_sign(endog)
        if not np.isnan(line_sign):
            # every weighting of points on a line has the correlation of the
            # sign of its slope, the only value in the interval
            return line_sign, line_sign
        self.r0 = chi2.ppf(1 - sig, 1)
        point_est = np.corrcoef(endog[:, 0], endog[:, 1])[0, 1]
        # the statistic less the critical value at each correlation tried,
        # which the two root finders and the bounds share
        values = {}

        def limit_stat(corr):
            if corr not in values:
                values[corr] = self._ci_limits_corr(corr)
            return values[corr]

        def bracket(direction):
            # The 99% limit of Fisher's z transformation of the sample
            # correlation under normality, moved outward on the z scale, to
            # twice its distance from the sample correlation each time, until
            # the statistic there is above the critical value, so that it
            # brackets the limit.  Near 1 or -1 the interval has a width
            # proportional to 1 - r**2, and the normal limit of the
            # correlation itself, proportional to sqrt(1 - r**2), is far
            # outside it.
            step = norm.ppf(0.995) / np.sqrt(max(nobs - 3, 1))
            for _ in range(10):
                bound = np.tanh(np.arctanh(point_est) + direction * step)
                if limit_stat(bound) > 0:
                    break
                step *= 2
            return bound

        if upper_bound is None:
            upper_bound = bracket(1.0)
        if lower_bound is None:
            lower_bound = bracket(-1.0)

        llim = optimize.brenth(limit_stat, lower_bound, point_est)
        ulim = optimize.brenth(limit_stat, point_est, upper_bound)
        return llim, ulim
