"""
Tests and Confidence Intervals for Binomial Proportions

Created on Fri Mar 01 00:23:07 2013

Author: Josef Perktold
License: BSD-3
"""

from statsmodels.compat.python import lzip
from statsmodels.compat.scipy import SP_LT_118

from collections.abc import Callable
from dataclasses import dataclass
from typing import ClassVar, NamedTuple
import warnings

import numpy as np
import pandas as pd
from scipy import optimize, stats

from statsmodels.stats.base import AllPairsResults, LimitedIterationMixin
from statsmodels.stats.power import normal_power_het, normal_sample_size_one_tail
from statsmodels.stats.weightstats import _zstat_generic2
from statsmodels.tools._decorators import _python_scalars, _returns_python_scalars
from statsmodels.tools._validation import (
    PandasWrapper,
    array_like,
    bool_like,
    float_like,
    is_int_like,
    string_like,
)
from statsmodels.tools._validation.labels import (
    _inputs_paired,
    _match_elementwise,
    _wrap_results,
)
from statsmodels.tools._validation.validation import _check_complex, _to_float
from statsmodels.tools.sm_exceptions import (
    HypothesisTestWarning,
    _stacklevel_outside_statsmodels,
)

FLOAT_INFO = np.finfo(float)
# relative size of a rounding error in counts and proportions
_ROUNDING_TOL = 1e-12


def _isnan(x):
    """
    Elements of a number or array_like that are nan

    Data that is not numeric, such as None, has no nan elements, so that it
    raises where it did.
    """
    arr = np.asarray(_to_float(x))
    if arr.dtype.kind not in "fc":
        return np.zeros(arr.shape, dtype=bool)
    return np.isnan(arr)


def _all_of(mask):
    """Whether there is an element in mask and all of them are True"""
    mask = np.asarray(mask)
    return mask.size > 0 and bool(mask.all())


def _bound_proportion_confint(
    func: Callable[[float], float], qi: float, lower: bool = True
) -> float:
    """
    Try hard to find a bound different from eps/1 - eps in proportion_confint

    Parameters
    ----------
    func : callable
        Callable function to use as the objective of the search
    qi : float
        The empirical success rate
    lower : bool, optional
        Whether to find a lower bound for the left side of the CI

    Returns
    -------
    float
        The coarse bound
    """
    default = FLOAT_INFO.eps if lower else 1.0 - FLOAT_INFO.eps

    def step(v):
        return v / 8 if lower else v + (1.0 - v) / 8

    x = step(qi)
    w = func(x)
    cnt = 1
    while w > 0 and cnt < 10:
        x = step(x)
        w = func(x)
        cnt += 1
    return x if cnt < 10 else default


def _bisection_search_conservative(
    func: Callable[[float], float], lb: float, ub: float, steps: int = 27
) -> tuple[float, float]:
    """
    Private function used as a fallback by proportion_confint

    Used when brentq returns a non-conservative bound for the CI

    Parameters
    ----------
    func : callable
        Callable function to use as the objective of the search
    lb : float
        Lower bound
    ub : float
        Upper bound
    steps : int, optional
        Number of steps to use in the bisection

    Returns
    -------
    est : float
        The estimated value.  Will always produce a negative value of func
    func_val : float
        The value of the function at the estimate
    """
    upper = func(ub)
    lower = func(lb)
    best = upper if upper < 0 else lower
    best_pt = ub if upper < 0 else lb
    if np.sign(lower) == np.sign(upper):
        raise ValueError("problem with signs")
    mp = (ub + lb) / 2
    mid = func(mp)
    if (mid < 0) and (mid > best):
        best = mid
        best_pt = mp
    for _ in range(steps):
        if np.sign(mid) == np.sign(upper):
            ub = mp
            upper = mid
        else:
            lb = mp
        mp = (ub + lb) / 2
        mid = func(mp)
        if (mid < 0) and (mid > best):
            best = mid
            best_pt = mp
    return best_pt, best


# The two-sided p-value of scipy.stats.binomtest adds the probabilities of the
# outcomes that are at most this factor times the probability of the count.
_BINOMTEST_RELERR = 1 + 1e-7


def _binom_test_lower_outer(count: int, nobs: int, alpha: float, limit: float):
    """
    Smallest proportion below limit that the two-sided binomtest accepts

    Used by proportion_confint to continue the search for a limit of the
    "binom_test" interval outwards. The p-value of nobs - count at 1 - p is
    the p-value of count at p, so that this also gives the upper limit.

    Parameters
    ----------
    count : int
        Number of successes, at least 1.
    nobs : int
        Number of trials.
    alpha : float
        Significance level.
    limit : float
        A lower limit found by root finding, a proportion where the p-value
        crosses alpha.

    Returns
    -------
    float or None
        The smallest proportion with a p-value above alpha, if it is below
        `limit`, otherwise None.

    Notes
    -----
    The two-sided p-value adds the probabilities of the outcomes that are not
    more likely than `count`. Below count / nobs, the outcome i < count is one
    of them from the proportion p_i on, where its probability is
    _BINOMTEST_RELERR times that of count. Between p_(i-1) and p_i, the p-value
    is P(K <= i - 1) + P(K >= count), which first decreases and then increases
    (the probability of the outcomes from i to count - 1 is unimodal in the
    proportion), and it jumps up by P(K = i) at p_i. The p-value is not
    monotone, and the set of accepted proportions can have gaps. The first
    accepted proportion is either a p_i, or the root of the p-value in the
    interval before the first p_i whose p-value is above alpha.
    """
    i = np.arange(count)
    log_ratio = stats.binom.logpmf(i, nobs, 0.5) - stats.binom.logpmf(count, nobs, 0.5)
    log_odds = (log_ratio - np.log(_BINOMTEST_RELERR)) / (count - i)
    p_jump = 1 / (1 + np.exp(-log_odds))
    # The root finding error of limit is far below this relative margin.
    below = p_jump < limit * (1 - 1e-10)
    i, p_jump = i[below], p_jump[below]
    pval_jump = stats.binom.cdf(i, nobs, p_jump) + stats.binom.sf(
        count - 1, nobs, p_jump
    )
    accepted = np.flatnonzero(pval_jump > alpha)
    if accepted.size == 0:
        return None
    j = accepted[0]

    def func(p):
        # the p-value between p_(j-1) and p_j
        return (
            stats.binom.cdf(i[j] - 1, nobs, p)
            + stats.binom.sf(count - 1, nobs, p)
            - alpha
        )

    if func(p_jump[j]) <= 0:
        return p_jump[j]
    p_low = p_jump[j - 1] if j > 0 else 0.0
    return optimize.brentq(
        func, p_low, p_jump[j], xtol=FLOAT_INFO.tiny, rtol=4 * FLOAT_INFO.eps
    )


def _binom_test_rejected_above(func: Callable[[float], float], limit: float):
    """
    Step up from an upper limit to the first proportion that binomtest rejects

    The limits of the "binom_test" interval are proportions where the test
    rejects, func(limit) <= 0. At a limit from `_binom_test_lower_outer`,
    rounding can leave the p-value of binomtest above alpha.
    """
    step = 4 * FLOAT_INFO.eps * (1 - limit)
    val = limit
    while func(val) > 0:
        val = min(limit + step, 1.0)
        step *= 2
    return val


@_returns_python_scalars
def proportion_confint(
    count, nobs, alpha: float = 0.05, method="normal", alternative: str = "two-sided"
):
    """
    Confidence interval for a binomial proportion

    .. versionchanged:: 0.16.0

       Complex ``alpha`` with a nonzero imaginary part is deprecated and gives a
       ``FutureWarning``. It will raise a ``TypeError`` after statsmodels 0.18 is
       released.

       A pandas ``count`` or ``nobs`` with a single value next to a longer one
       broadcasts like a scalar, whatever its label. A single ``count`` used to raise.

       A pandas ``count`` that ``nobs`` broadcasts to a larger shape, such as a
       Series of the columns of a DataFrame ``nobs``, gives a result labelled by
       ``count`` on the axes it spans and numbered on the others. It used to raise.

    Parameters
    ----------
    count : {int or float, array_like}
        number of successes, can be pandas Series or DataFrame. Arrays
        must contain integer values if method is "binom_test".
    nobs : {int or float, array_like}
        total number of trials.  Arrays must contain integer values if method
        is "binom_test".
    alpha : float, optional
        Significance level, default 0.05. Must be in (0, 1)

        .. deprecated:: 0.16.0

           An array ``alpha``, and an ``alpha`` of 0 or 1 where the limit of the
           interval exists, are deprecated and will raise a ``ValueError`` in
           statsmodels 0.18.
    method : {"normal", "agresti_coull", "beta", "wilson", "jeffreys", "binom_test"}, optional
        default: "normal"
        method to use for confidence interval. Supported methods:

         - `normal` : asymptotic normal approximation
         - `agresti_coull` : Agresti-Coull interval
         - `beta` : Clopper-Pearson interval based on Beta distribution
         - `wilson` : Wilson Score interval
         - `jeffreys` : Jeffreys Bayesian Interval
         - `binom_test` : Numerical inversion of binom_test

    alternative : {"two-sided", "larger", "smaller"}, optional
        default: "two-sided"
        specifies whether to calculate a two-sided or one-sided confidence interval.

    Returns
    -------
    ci_low, ci_upp : float, ndarray, Series or DataFrame
        larger and smaller confidence level with coverage (approximately) 1-alpha.
        When a pandas object is returned, then the index is taken from `count`.
        For DataFrames, columns are also taken from `count` when the output has
        the same number of columns. When side is not "two-sided", lower or upper
        bound is set to 0 or 1 respectively, with the same type and shape as the
        other bound.

        .. versionchanged:: 0.16.0
           DataFrame columns are preserved when the output has the same number of
           columns as `count`. For array or pandas input, the bound that is set
           to 0 or 1 is an array or pandas object like the other bound. Before,
           it was the scalar 0 or 1.

    Notes
    -----
    .. deprecated:: 0.16.0

       ``nobs=0``, and a ``count`` that is below 0 or above ``nobs`` by rounding
       error, are deprecated and will raise a ``ValueError`` in statsmodels
       0.18.

    Beta, the Clopper-Pearson exact interval has coverage at least 1-alpha,
    but is in general conservative. Most of the other methods have average
    coverage equal to 1-alpha, but will have smaller coverage in some cases.

    The "beta" and "jeffreys" interval are central, they use alpha/2 in each
    tail, and alpha is not adjusted at the boundaries. In the extreme case
    when `count` is zero or equal to `nobs`, the lower limit is 0 or the
    upper limit is 1, and the coverage will be only 1 - alpha/2 in the case
    of "beta" and "jeffreys".

    .. versionchanged:: 0.16.0

       Before, the "jeffreys" interval did not reach 0 when `count` is zero
       or 1 when `count` equals `nobs`, so it did not contain the estimate.

    The confidence intervals are clipped to be in the [0, 1] interval in the
    case of "normal", "agresti_coull" and "wilson". The "wilson" interval is
    contained in [0, 1] mathematically, but floating point error could
    otherwise produce bounds slightly outside of it.

    Method "binom_test" directly inverts the binomial test in scipy.stats,
    which has discrete steps. The two-sided p-value is not monotone in the
    proportion, so that the set of proportions that the test does not reject
    can have gaps. The interval is the smallest interval that contains all of
    them.

    .. versionchanged:: 0.16.0

       Before, a limit could be the inner edge of such a gap, so that the
       interval left out proportions that the test does not reject.

    References
    ----------
    .. [1] https://en.wikipedia.org/wiki/Binomial_proportion_confidence_interval

    .. [2] Brown, Lawrence D.; Cai, T. Tony; DasGupta, Anirban (2001).
       "Interval Estimation for a Binomial Proportion", Statistical
       Science 16 (2): 101-133. doi:10.1214/ss/1009213286.
    """
    # a single value broadcasts like a scalar also with the option off
    match = _match_elementwise(
        count, nobs, names=["count", "nobs"], func="proportion_confint", scalars=True
    )
    count, nobs = match.arrays
    alpha = _check_complex(alpha, "alpha")
    is_scalar = np.isscalar(count) and np.isscalar(nobs)
    is_pandas = isinstance(count, (pd.Series, pd.DataFrame))
    count_a = array_like(count, "count", optional=False, mindim=None)
    nobs_a = array_like(nobs, "nobs", optional=False, mindim=None)
    # weighted counts can be outside [0, nobs] by rounding error only
    tol = _ROUNDING_TOL * nobs_a
    if np.any((count_a < 0) | (count_a > nobs_a)) and np.all(
        (count_a >= -tol) & (count_a <= nobs_a + tol)
    ):
        warnings.warn(
            "A count that is below 0 or above nobs by rounding error is "
            "deprecated and will raise a ValueError in statsmodels 0.18. 0 or "
            "nobs is used as the count. Pass counts in [0, nobs].",
            FutureWarning,
            stacklevel=_stacklevel_outside_statsmodels(),
        )
        count_a = np.clip(count_a, 0, nobs_a)
    if np.any(count_a < 0):
        raise ValueError("count must be non-negative")
    # nobs=0 without successes is checked below, it depends on the method
    if np.any((nobs_a < 0) | ((nobs_a == 0) & (count_a != 0))):
        raise ValueError("nobs must be positive")
    if np.any(count_a > nobs_a):
        raise ValueError("count must not exceed nobs")

    def _check(x: np.ndarray, name: str) -> np.ndarray:
        # x is float, array_like converts count and nobs to float64
        y = x.astype(np.int64, casting="unsafe")
        if np.any(y != x):
            raise ValueError(
                f"{name} must have an integral dtype. Found data with "
                f"dtype {x.dtype}"
            )
        return y

    if method == "binom_test":
        count_a = _check(np.asarray(count_a), "count")
        nobs_a = _check(np.asarray(nobs_a), "nobs")

    # 0/0 of an empty sample, which is checked below
    with np.errstate(invalid="ignore"):
        q_ = count_a / nobs_a

    alternative = string_like(
        alternative, "alternative", options=("two-sided", "larger", "smaller"),
        lower=False,
    )
    two_sided = alternative == "two-sided"
    if not is_scalar and np.ndim(alpha) > 0 and np.size(alpha) > 1:
        alpha_a = np.asarray(alpha)
        if not isinstance(alpha, (np.ndarray, pd.Series)) or not np.all(
            (alpha_a > 0) & (alpha_a < 1)
        ):
            raise ValueError(f"alpha must be in the range (0, 1), got {alpha}")
        warnings.warn(
            "An array alpha is deprecated and will raise a ValueError in "
            "statsmodels 0.18. It is broadcast against count and nobs. Call "
            "proportion_confint once for each alpha.",
            FutureWarning,
            stacklevel=_stacklevel_outside_statsmodels(),
        )
        alpha = alpha_a
    elif not 0 < alpha < 1:
        # 1 and 0 are the limits of the intervals that exist there
        exact = (
            method[:4] == "jeff"
            or method == "beta"
            or (method == "binom_test" and not two_sided)
        )
        inner = method == "normal" and np.all((count_a > 0) & (count_a < nobs_a))
        # binom_test at alpha=1 is not the limit of the inverted test
        one = alpha == 1 and two_sided and method != "binom_test"
        is_bool = np.asarray(alpha).dtype.kind == "b"
        if is_bool or not (one or (alpha == 0 and (exact or inner))):
            raise ValueError(f"alpha must be in the range (0, 1), got {alpha}")
        warnings.warn(
            "alpha equal to 0 or 1 is deprecated and will raise a ValueError in "
            "statsmodels 0.18. The limit of the interval is returned. Use alpha "
            "strictly between 0 and 1.",
            FutureWarning,
            stacklevel=_stacklevel_outside_statsmodels(),
        )
    empty = nobs_a == 0
    if np.any(empty):
        # without data, these are intervals over (almost) all of [0, 1], the
        # other methods give nan
        defined = (
            method[:4] == "jeff"
            # at alpha=1 agresti_coull is 0/0 without data
            or (method == "agresti_coull" and np.all(np.not_equal(alpha, 1)))
            or (method == "binom_test" and two_sided)
        )
        if not defined and np.all(empty):
            raise ValueError("nobs must be positive")
        warnings.warn(
            "nobs=0 is deprecated and will raise a ValueError in statsmodels "
            "0.18. The interval of an empty sample is nan for the normal, beta "
            "and wilson methods. Remove empty samples.",
            FutureWarning,
            stacklevel=_stacklevel_outside_statsmodels(),
        )

    if two_sided:
        if method != "binom_test":
            alpha = alpha / 2.0

    if method == "normal":
        std_ = np.sqrt(q_ * (1 - q_) / nobs_a)
        dist = stats.norm.isf(alpha) * std_
        ci_low = q_ - dist
        ci_upp = q_ + dist
    elif method == "binom_test" and alternative == "two-sided":

        def func_factory(count: int, nobs: int) -> Callable[[float], float]:
            def func(qi):
                return stats.binomtest(count, nobs, p=qi).pvalue - alpha

            return func

        bcast = np.broadcast(count_a, nobs_a)
        ci_low = np.zeros(bcast.shape)
        ci_upp = np.zeros(bcast.shape)
        index = bcast.index
        for c, n in bcast:
            # Enforce symmetry
            reverse = False
            _q = q_.flat[index]
            c_work = c
            if c > n // 2:
                c_work = n - c
                reverse = True
                _q = 1 - _q
            func = func_factory(c_work, n)
            if c_work == 0:
                ci_low.flat[index] = 0.0
            else:
                lower_bnd = _bound_proportion_confint(func, _q, lower=True)
                val, _z = optimize.brentq(func, lower_bnd, _q, full_output=True)
                if func(val) > 0:
                    power = 10
                    new_lb = val - (val - lower_bnd) / 2**power
                    while func(new_lb) > 0 and power >= 0:
                        power -= 1
                        new_lb = val - (val - lower_bnd) / 2**power
                    val, _ = _bisection_search_conservative(func, new_lb, _q)
                ci_low.flat[index] = val
            if c_work == n:
                ci_upp.flat[index] = 1.0
            else:
                upper_bnd = _bound_proportion_confint(func, _q, lower=False)
                val, _z = optimize.brentq(func, _q, upper_bnd, full_output=True)
                if func(val) > 0:
                    power = 10
                    new_ub = val + (upper_bnd - val) / 2**power
                    while func(new_ub) > 0 and power >= 0:
                        power -= 1
                        new_ub = val + (upper_bnd - val) / 2**power
                    val, _ = _bisection_search_conservative(func, _q, new_ub)
                # The set of accepted proportions can have gaps above
                # c_work / n, on the side away from 0 (a scan of all
                # nobs <= 120 found none below it). If proportions above val
                # are accepted, continue outwards to the last of them. The
                # p-value of n - c_work at 1 - p is the p-value of c_work at p.
                outer = _binom_test_lower_outer(n - c_work, n, alpha, 1 - val)
                if outer is not None:
                    val = _binom_test_rejected_above(func, 1 - outer)
                ci_upp.flat[index] = val
            if reverse:
                temp = ci_upp.flat[index]
                ci_upp.flat[index] = 1 - ci_low.flat[index]
                ci_low.flat[index] = 1 - temp
            index = bcast.index
    elif method == "beta" or (method == "binom_test" and alternative != "two-sided"):
        ci_low = stats.beta.ppf(alpha, count_a, nobs_a - count_a + 1)
        ci_upp = stats.beta.isf(alpha, count_a + 1, nobs_a - count_a)

        if np.ndim(ci_low) > 0:
            ci_low.flat[q_.flat == 0] = 0
            ci_upp.flat[q_.flat == 1] = 1
        else:
            ci_low = 0 if q_ == 0 else ci_low
            ci_upp = 1 if q_ == 1 else ci_upp
    elif method == "agresti_coull":
        crit = stats.norm.isf(alpha)
        nobs_c = nobs_a + crit**2
        q_c = (count_a + crit**2 / 2.0) / nobs_c
        std_c = np.sqrt(q_c * (1.0 - q_c) / nobs_c)
        dist = crit * std_c
        ci_low = q_c - dist
        ci_upp = q_c + dist
    elif method == "wilson":
        crit = stats.norm.isf(alpha)
        crit2 = crit**2
        # the interval of an empty sample is nan
        with np.errstate(divide="ignore", invalid="ignore"):
            denom = 1 + crit2 / nobs_a
            center = (q_ + crit2 / (2 * nobs_a)) / denom
            var_ = q_ * (1.0 - q_) / nobs_a + crit2 / (4.0 * nobs_a**2)
            dist = crit * np.sqrt(var_)
            dist /= denom
        ci_low = center - dist
        ci_upp = center + dist
    # method adjusted to be more forgiving of misspellings or incorrect option name
    elif method[:4] == "jeff":
        ci_low = stats.beta.ppf(alpha, count_a + 0.5, nobs_a - count_a + 0.5)
        ci_upp = stats.beta.isf(alpha, count_a + 0.5, nobs_a - count_a + 0.5)

        # As for "beta", the interval contains the estimate when count is
        # zero or equal to nobs.
        if np.ndim(ci_low) > 0:
            ci_low.flat[q_.flat == 0] = 0
            ci_upp.flat[q_.flat == 1] = 1
        else:
            ci_low = 0 if q_ == 0 else ci_low
            ci_upp = 1 if q_ == 1 else ci_upp
    else:
        raise NotImplementedError(f"method {method} is not available")
    if method in ["normal", "agresti_coull", "wilson"]:
        ci_low = np.clip(ci_low, 0, 1)
        ci_upp = np.clip(ci_upp, 0, 1)
    if alternative == "larger":
        ci_low = np.zeros(np.shape(ci_upp))
    elif alternative == "smaller":
        ci_upp = np.ones(np.shape(ci_low))
    if is_pandas:
        # count labels the axes of the result that it spans. An axis that count
        # is broadcast along, as next to a larger nobs, is numbered from 0
        shape = np.shape(ci_low)
        if isinstance(count, pd.Series) and len(shape) == 2:
            # like a 1-d array, a Series spans the columns of a 2-d result
            container = pd.DataFrame
            kwargs = {"columns": count.index}
        else:
            container = pd.Series if isinstance(count, pd.Series) else pd.DataFrame
            kwargs = {}
            if shape[0] == count.shape[0]:
                kwargs["index"] = count.index
            if isinstance(count, pd.DataFrame) and shape[1] == count.shape[1]:
                kwargs["columns"] = count.columns
        ci_low = container(ci_low, **kwargs)
        ci_upp = container(ci_upp, **kwargs)
    if is_scalar:
        return float(ci_low), float(ci_upp)
    return _wrap_results(match, (ci_low, ci_upp))


def multinomial_proportions_confint(counts, alpha=0.05, method="goodman"):
    """
    Confidence intervals for multinomial proportions

    Parameters
    ----------
    counts : array_like of int, 1-D
        Number of observations in each category. A 2-D array with one
        column, shape (k, 1), is used as the 1-D array of its k values.

        .. versionchanged:: 0.16.0

           A (k, 1) array gives a (k, 2) array of confidence intervals.
           Before, the result had the shape (1, k, 2).
    alpha : float in (0, 1), optional
        Significance level, defaults to 0.05.
    method : {'goodman', 'sison-glaz'}, optional
        Method to use to compute the confidence intervals; available methods
        are:

         - `goodman`: based on a chi-squared approximation, valid if all
           values in `counts` are greater or equal to 5 [2]_
         - `sison-glaz`: less conservative than `goodman`, but only valid if
           `counts` has 7 or more categories (``len(counts) >= 7``) [3]_

    Returns
    -------
    confint : ndarray, 2-D
        Array of [lower, upper] confidence levels for each category, such that
        overall coverage is (approximately) `1-alpha`.

    Raises
    ------
    ValueError
        If `alpha` is not in `(0, 1)` (bounds excluded), or if the values in
        `counts` are not all positive or null.
    NotImplementedError
        If `method` is not known.
    Exception
        When ``method == 'sison-glaz'``, if for some reason `c` cannot be
        computed; this signals a bug and should be reported.

    Notes
    -----
    The `goodman` method [2]_ is based on approximating a statistic based on
    the multinomial as a chi-squared random variable. The usual recommendation
    is that this is valid if all the values in `counts` are greater than or
    equal to 5. There is no condition on the number of categories for this
    method.

    .. versionchanged:: 0.16.0

       With ``method="goodman"`` the bounds are accurate for a very small
       ``alpha``. Before, they lost digits below ``alpha=1e-8`` and were all
       nan if ``alpha`` was below about 5.6e-17 times the number of categories.

    The `sison-glaz` method [3]_ approximates the multinomial probabilities,
    and evaluates that with a maximum-likelihood estimator. The first
    approximation is an Edgeworth expansion that converges when the number of
    categories goes to infinity, and the maximum-likelihood estimator converges
    when the number of observations (``sum(counts)``) goes to infinity. In
    their paper, Sison & Glaz demo their method with at least 7 categories, so
    ``len(counts) >= 7`` with all values in `counts` at or above 5 can be used
    as a rule of thumb for the validity of this method. This method is less
    conservative than the `goodman` method (i.e., it will yield confidence
    intervals closer to the desired significance level), but produces
    confidence intervals of uniform width over all categories (except when the
    intervals reach 0 or 1, in which case they are truncated), which makes it
    most useful when proportions are of similar magnitude.

    Aside from the original sources ([1]_, [2]_, and [3]_), the implementation
    uses the formulas (though not the code) presented in [4]_ and [5]_.

    .. versionchanged:: 0.16.0

       Complex ``counts`` with a nonzero imaginary part is deprecated and gives a
       ``FutureWarning``. It will raise a ``TypeError`` after statsmodels 0.18 is
       released.

       Complex ``alpha`` with a nonzero imaginary part is deprecated and gives a
       ``FutureWarning``. It will raise a ``TypeError`` after statsmodels 0.18 is
       released.

    References
    ----------
    .. [1] Levin, Bruce, "A representation for multinomial cumulative
           distribution functions," The Annals of Statistics, Vol. 9, No. 5,
           1981, pp. 1123-1126.

    .. [2] Goodman, L.A., "On simultaneous confidence intervals for multinomial
           proportions," Technometrics, Vol. 7, No. 2, 1965, pp. 247-254.

    .. [3] Sison, Cristina P., and Joseph Glaz, "Simultaneous Confidence
           Intervals and Sample Size Determination for Multinomial
           Proportions," Journal of the American Statistical Association,
           Vol. 90, No. 429, 1995, pp. 366-369.

    .. [4] May, Warren L., and William D. Johnson, "A SAS® macro for
           constructing simultaneous confidence intervals  for multinomial
           proportions," Computer methods and programs in Biomedicine, Vol. 53,
           No. 3, 1997, pp. 153-162.

    .. [5] May, Warren L., and William D. Johnson, "Constructing two-sided
           simultaneous confidence intervals for multinomial proportions for
           small counts in a large number of cells," Journal of Statistical
           Software, Vol. 5, No. 6, 2000, pp. 1-24.
    """
    alpha = _check_complex(alpha, "alpha")
    alpha = float_like(alpha, "alpha")
    if not 0 < alpha < 1:
        raise ValueError("alpha must be in (0, 1), bounds excluded")
    counts = array_like(counts, "counts")
    if counts.ndim == 2 and counts.shape[1] == 1:
        # one column, for example a one-column DataFrame
        counts = counts[:, 0]
    if (counts < 0).any():
        raise ValueError("counts must be >= 0")

    n = counts.sum()
    k = len(counts)
    proportions = counts / n
    if method == "goodman":
        # The survival function is used instead of ``ppf(1 - alpha / k, 1)``
        # because ``1 - alpha / k`` rounds to exactly 1.0 for a very small
        # alpha, and ``chi2.ppf(1.0, 1)`` is inf, which turns every bound into
        # nan. ``isf`` stays finite for the same alpha.
        chi2 = stats.chi2.isf(alpha / k, 1)
        delta = chi2**2 + (4 * n * proportions * chi2 * (1 - proportions))
        region = (
            (2 * n * proportions + chi2 + np.array([-np.sqrt(delta), np.sqrt(delta)]))
            / (2 * (chi2 + n))
        ).T
    elif method[:5] == "sison":  # We accept any name starting with 'sison'
        # Define a few functions we'll use a lot.
        def poisson_interval(interval, p):
            """
            Compute P(b <= Z <= a) where Z ~ Poisson(p)

            Parameters
            ----------
            interval : tuple
                The bounds ``(b, a)`` of the interval.
            p : float
                The Poisson parameter.

            Returns
            -------
            float
                The probability that Z falls in ``interval``.
            """
            b, a = interval
            prob = stats.poisson.cdf(a, p) - stats.poisson.cdf(b - 1, p)
            return prob

        def truncated_poisson_factorial_moment(interval, r, p):
            """
            Compute mu_r, the r-th factorial moment of a truncated Poisson

            Parameters
            ----------
            interval : tuple
                The bounds ``(b, a)`` to which the Poisson variable of
                parameter `p` is truncated.
            r : int
                The order of the factorial moment.
            p : float
                The Poisson parameter.

            Returns
            -------
            float
                The r-th factorial moment mu_r.
            """
            b, a = interval
            return p**r * (
                1
                - (
                    (
                        poisson_interval((a - r + 1, a), p)
                        - poisson_interval((b - r, b - 1), p)
                    )
                    / poisson_interval((b, a), p)
                )
            )

        def edgeworth(intervals):
            """
            Compute the Edgeworth expansion term of Sison & Glaz's formula (1)

            Approximated probability for multinomial proportions in a
            given box.

            Parameters
            ----------
            intervals : list of tuple
                The per-category intervals ``(b, a)`` defining the box.

            Returns
            -------
            float
                The Edgeworth expansion term.
            """
            # Compute means and central moments of the truncated poisson
            # variables.
            mu_r1, mu_r2, mu_r3, mu_r4 = (
                np.array(
                    [
                        truncated_poisson_factorial_moment(interval, r, p)
                        for (interval, p) in zip(intervals, counts, strict=True)
                    ]
                )
                for r in range(1, 5)
            )
            mu = mu_r1
            mu2 = mu_r2 + mu - mu**2
            mu3 = mu_r3 + mu_r2 * (3 - 3 * mu) + mu - 3 * mu**2 + 2 * mu**3
            mu4 = (
                mu_r4
                + mu_r3 * (6 - 4 * mu)
                + mu_r2 * (7 - 12 * mu + 6 * mu**2)
                + mu
                - 4 * mu**2
                + 6 * mu**3
                - 3 * mu**4
            )

            # Compute expansion factors, gamma_1 and gamma_2.
            g1 = mu3.sum() / mu2.sum() ** 1.5
            g2 = (mu4.sum() - 3 * (mu2**2).sum()) / mu2.sum() ** 2

            # Compute the expansion itself.
            x = (n - mu.sum()) / np.sqrt(mu2.sum())
            phi = np.exp(-(x**2) / 2) / np.sqrt(2 * np.pi)
            H3 = x**3 - 3 * x
            H4 = x**4 - 6 * x**2 + 3
            H6 = x**6 - 15 * x**4 + 45 * x**2 - 15
            f = phi * (1 + g1 * H3 / 6 + g2 * H4 / 24 + g1**2 * H6 / 72)
            return f / np.sqrt(mu2.sum())

        def approximated_multinomial_interval(intervals):
            """
            Compute approximated probability for Multinomial(n, proportions)

            The probability that Multinomial(n, proportions) falls in
            `intervals` (Sison & Glaz's formula (1)).

            Parameters
            ----------
            intervals : list of tuple
                The per-category intervals ``(b, a)`` defining the box.

            Returns
            -------
            float
                The approximated probability.
            """
            return np.exp(
                np.sum(
                    np.log(
                        [
                            poisson_interval(interval, p)
                            for (interval, p) in zip(intervals, counts, strict=True)
                        ]
                    )
                )
                + np.log(edgeworth(intervals))
                - np.log(stats.poisson._pmf(n, n))
            )

        def nu(c):
            """
            Compute interval coverage for a given `c` (Sison & Glaz's formula (7))

            Parameters
            ----------
            c : float
                The half-width added to and subtracted from each observed
                count to form the per-category interval.

            Returns
            -------
            float
                The approximated interval coverage.
            """
            return approximated_multinomial_interval(
                [
                    (np.maximum(count - c, 0), np.minimum(count + c, n))
                    for count in counts
                ]
            )

        # Find the value of `c` that will give us the confidence intervals
        # (solving nu(c) <= 1 - alpha < nu(c + 1)).
        # The coverage of the degenerate box (`c` = 0) is taken to be zero,
        # following the reference implementation in R's MultinomialCI, so
        # that `c` = 0 is a valid solution when nu(1) already exceeds
        # 1 - alpha (possible for very small `n`).  Once `c` >= `n`, the box
        # [count - c, count + c] contains the full support {0, ..., n} of
        # every cell, so its coverage is exactly one; the Edgeworth-based
        # approximation `nu` is not used there, as it can plateau below
        # 1 - alpha for small or sparse counts (see GH#9587).
        c = 0.0
        nuc = 0.0
        nucp1 = nu(c + 1) if c + 1 < n else 1.0
        while not (nuc <= (1 - alpha) < nucp1):
            if c > n:
                raise Exception(
                    "Couldn't find a value for `c` that "
                    "solves nu(c) <= 1 - alpha < nu(c + 1)"
                )
            c += 1
            nuc = nucp1
            nucp1 = nu(c + 1) if c + 1 < n else 1.0

        # Compute gamma and the corresponding confidence intervals.
        g = (1 - alpha - nuc) / (nucp1 - nuc)
        ci_lower = np.maximum(proportions - c / n, 0)
        ci_upper = np.minimum(proportions + (c + 2 * g) / n, 1)
        region = np.array([ci_lower, ci_upper]).T
    else:
        raise NotImplementedError(f'method "{method}" is not available')
    return region


@_returns_python_scalars
def samplesize_confint_proportion(proportion, half_length, alpha=0.05, method="normal"):
    """
    Find sample size for a desired margin of error of a proportion

    Parameters
    ----------
    proportion : float or array_like in [0, 1]
        Planning value of the proportion. All values have to be in the closed
        interval [0, 1].
    half_length : float or array_like, positive
        Desired margin of error, that is, the distance between the estimated
        and the planning proportion that is to be achieved with probability
        ``1 - alpha`` if the planning value is the true proportion. All
        values have to be positive.
    alpha : float or array_like in (0, 1), optional
        Significance level, default 0.05. If the true proportion equals
        ``proportion``, the estimate is within ``half_length`` of
        ``proportion`` with probability approximately ``1 - alpha``. All
        values have to be in the open interval (0, 1).
    method : {"normal"}, optional
        Method to use for the sample size calculation. Currently only the
        normal approximation is available.

    Returns
    -------
    n : float, ndarray, Series or DataFrame
        Sample size at which the normal-approximation margin of error at
        ``proportion`` equals ``half_length``. The sample size is not rounded
        to an integer, and it is 0 if ``proportion`` is 0 or 1. The result is
        a float if all arguments are scalars, and an ndarray if the arguments
        are array_like. It is a pandas Series or DataFrame if ``proportion``
        or ``half_length`` is one, in which case the result has the index of
        that argument.

    Raises
    ------
    ValueError
        If a value of ``alpha`` is not in (0, 1), a value of ``half_length``
        is zero or nan, or a value of ``proportion`` is not in [0, 1]. The
        check of ``alpha`` also rejects nan. NumPy raises a ``ValueError`` if
        an argument, for example a string, cannot be converted to float.
    TypeError
        If ``proportion``, ``half_length`` or ``alpha`` is None.
    NotImplementedError
        If ``method`` is not "normal".

    Notes
    -----
    For the normal approximation, the sample size solves the margin-of-error
    equation

    ``n = proportion * (1 - proportion) / (half_length / z) ** 2``,

    where ``z`` is the ``1 - alpha / 2`` quantile of the standard normal
    distribution. If the true proportion equals ``proportion``, then
    ``Pr(|p_hat - proportion| <= half_length)`` is approximately
    ``1 - alpha``.

    This is a statement about the sampling error of the estimate ``p_hat``
    at the planning value. It does not describe the confidence interval that
    the study will produce. The realized half-width
    ``z * sqrt(p_hat * (1 - p_hat) / n)`` is random and is at most
    ``half_length`` only when
    ``abs(p_hat - 0.5) >= abs(proportion - 0.5)``, which happens with
    probability about one half when ``proportion != 0.5``; see [2]_. No
    property of the realized confidence interval is guaranteed.

    The normal approximation also under-covers when the true proportion is
    close to 0 or 1. The usual safeguards that
    ``n * min(proportion, 1 - proportion) >= 5`` or ``10`` do not ensure
    adequate coverage; see [1]_. Only the normal approximation is available.

    A possible application is the number of replications in bootstrap
    samples.

    .. deprecated:: 0.16.0

       A negative ``half_length``, nan elements of ``proportion`` next to
       other values, and a ``proportion`` above 1 by rounding error are
       deprecated and will raise a ``ValueError`` in statsmodels 0.18.

    .. versionchanged:: 0.16.0

       Values of ``alpha``, ``half_length`` and ``proportion`` that are out of
       range or nan raise a ``ValueError``. Previously the function returned
       ``inf``, ``nan`` or a meaningless, possibly negative, sample size.
       Lists are accepted for the three arguments.

       pandas inputs are matched by label, see :ref:`labelled_inputs`. ``proportion``
       and ``half_length`` used to be aligned by label, with nan for labels that only
       one of them has, and ``alpha`` was paired with them by position. A Series next to
       a DataFrame is paired with its columns, as NumPy pairs a 1-d array with the last
       axis. This used to raise or give nan for some of the arguments.

    References
    ----------
    .. [1] Brown, Lawrence D.; Cai, T. Tony; DasGupta, Anirban (2001).
       "Interval Estimation for a Binomial Proportion", Statistical Science
       16 (2): 101-133. doi:10.1214/ss/1009213286.

    .. [2] Kupper, Lawrence L.; Hafner, Kerry B. (1989). "How Appropriate Are
       Popular Sample Size Formulas?" The American Statistician 43 (2):
       101-105.
    """
    match = _match_elementwise(
        proportion,
        half_length,
        alpha,
        names=["proportion", "half_length", "alpha"],
        func="samplesize_confint_proportion",
        always=True,
    )
    proportion, half_length, alpha = match.arrays
    # array_like converts lists and raises a TypeError for None
    proportion_a = array_like(proportion, "proportion", mindim=None)
    half_length_a = array_like(half_length, "half_length", mindim=None)
    alpha_a = array_like(alpha, "alpha", mindim=None)
    # the np.all form is vector safe and rejects nan
    if not np.all(np.greater(alpha_a, 0) & np.less(alpha_a, 1)):
        raise ValueError(f"alpha must be in the range (0, 1), got {alpha}")
    negative = not np.all(np.greater(half_length_a, 0))
    if negative:
        # the formula uses the square of half_length
        if not np.all(np.abs(half_length_a) > 0):
            raise ValueError(f"half_length must be positive, got {half_length}")
        warnings.warn(
            "A negative half_length is deprecated and will raise a ValueError "
            "in statsmodels 0.18. The absolute value is used. Pass a positive "
            "half_length.",
            FutureWarning,
            stacklevel=_stacklevel_outside_statsmodels(),
        )
        half_length_a = np.abs(half_length_a)
    missing = np.isnan(proportion_a)
    inside = np.greater_equal(proportion_a, 0) & np.less_equal(proportion_a, 1)
    if not np.all(inside):
        # nan is missing data, and a proportion can be above 1 by rounding error
        rounding = np.greater(proportion_a, 1) & np.less_equal(
            proportion_a, 1 + _ROUNDING_TOL
        )
        if np.all(missing) or not np.all(inside | missing | rounding):
            raise ValueError(
                f"proportion must be in the range [0, 1], got {proportion}"
            )
        warnings.warn(
            "A nan element of proportion, and a proportion above 1 by rounding "
            "error, are deprecated and will raise a ValueError in statsmodels "
            "0.18. The sample size of a nan element is nan. Pass proportions in "
            "[0, 1].",
            FutureWarning,
            stacklevel=_stacklevel_outside_statsmodels(),
        )
        proportion_a = np.minimum(proportion_a, 1)
        if isinstance(proportion, (pd.Series, pd.DataFrame)):
            proportion = proportion.clip(upper=1)

    # keep pandas objects in the computation so that the result is a pandas
    # object with the index of the input
    pandas_types = (pd.Series, pd.DataFrame)
    q_ = proportion if isinstance(proportion, pandas_types) else proportion_a
    if isinstance(half_length, pandas_types):
        half_length_a = np.abs(half_length)
    if method == "normal":
        n = q_ * (1 - q_) / (half_length_a / stats.norm.isf(alpha_a / 2.0)) ** 2
    else:
        raise NotImplementedError('only "normal" is available')

    return _wrap_results(match, n)


@_returns_python_scalars
def proportion_effectsize(prop1, prop2, method="normal"):
    """
    Effect size for a test comparing two proportions

    for use in power function

    Parameters
    ----------
    prop1, prop2 : float or array_like
        The proportion value(s).
    method : str, optional
        Effect size method to use, currently only 'normal' is implemented.

    Returns
    -------
    es : float, ndarray or Series
        effect size for (transformed) prop1 - prop2. A Series if prop1 or
        prop2 is a Series.

    Notes
    -----
    .. deprecated:: 0.16.0

       Proportions outside [0, 1] are deprecated and will raise a
       ``ValueError`` in statsmodels 0.18.

    only method='normal' is implemented to match pwr.p2.test
    see http://www.statmethods.net/stats/power.html

    Effect size for `normal` is defined as ::

        2 * (arcsin(sqrt(prop1)) - arcsin(sqrt(prop2)))

    I think other conversions to normality can be used, but I need to check.

    .. versionchanged:: 0.16.0

       Integer and boolean `prop1` and `prop2` are converted to double. The effect size
       of int8, uint8 and boolean proportions was computed in half precision.

       Complex ``prop1`` and ``prop2`` with a nonzero imaginary part are deprecated and
       give a ``FutureWarning``. They will raise a ``TypeError`` after statsmodels 0.18
       is released.

       pandas inputs are matched by label, see :ref:`labelled_inputs`. They used to be
       aligned by label, with nan for labels that only some of them have and the labels
       sorted if they are in another order. A Series next to a DataFrame is paired with
       its columns, as NumPy pairs a 1-d array with the last axis. This used to give nan
       for some of the arguments.

    Examples
    --------
    >>> import statsmodels.api as sm
    >>> sm.stats.proportion_effectsize(0.5, 0.4)
    0.20135792
    >>> sm.stats.proportion_effectsize([0.3, 0.4, 0.5], 0.4)
    array([-0.21015893,  0.        ,  0.20135792])
    """
    match = _match_elementwise(
        prop1,
        prop2,
        names=["prop1", "prop2"],
        func="proportion_effectsize",
        always=True,
    )
    prop1, prop2 = match.arrays
    prop1 = _check_complex(prop1, "prop1")
    prop2 = _check_complex(prop2, "prop2")
    if method != "normal":
        raise ValueError('only "normal" is implemented')
    outside1 = (np.asarray(prop1) < 0) | (np.asarray(prop1) > 1)
    outside2 = (np.asarray(prop2) < 0) | (np.asarray(prop2) > 1)
    deprecated = np.any(outside1) or np.any(outside2)

    prop1, prop2 = (
        _to_float(np.asarray(p) if isinstance(p, (list, tuple)) else p)
        for p in (prop1, prop2)
    )
    if deprecated:
        # a proportion can be above 1 by rounding error, and in an array the
        # other elements outside [0, 1] are nan. Some pair has to be valid.
        upper = 1 + _ROUNDING_TOL
        valid1 = (np.asarray(prop1) >= 0) & (np.asarray(prop1) <= upper)
        valid2 = (np.asarray(prop2) >= 0) & (np.asarray(prop2) <= upper)
        if not np.any(valid1 & valid2):
            name = "prop1" if np.any(outside1) else "prop2"
            raise ValueError(f"{name} must be in the range [0, 1]")
        warnings.warn(
            "prop1 or prop2 outside [0, 1] is deprecated and will raise a "
            "ValueError in statsmodels 0.18. A value above 1 by rounding error "
            "is used as 1, the effect size of the other elements outside [0, 1] "
            "is nan. Pass proportions in [0, 1].",
            FutureWarning,
            stacklevel=_stacklevel_outside_statsmodels(),
        )
        prop1, prop2 = (
            p.where(valid).clip(upper=1)
            if isinstance(p, (pd.Series, pd.DataFrame))
            else np.where(valid, np.minimum(p, 1), np.nan)
            for p, valid in ((prop1, valid1), (prop2, valid2))
        )
    es = 2 * (np.arcsin(np.sqrt(prop1)) - np.arcsin(np.sqrt(prop2)))
    return _wrap_results(match, es)


@_returns_python_scalars
def std_prop(prop, nobs):
    """
    Standard error for the estimate of a proportion

    This is just ``np.sqrt(p * (1. - p) / nobs)``

    Parameters
    ----------
    prop : float or array_like
        proportion
    nobs : int or array_like
        number of observations

    Returns
    -------
    std : float, ndarray, Series or DataFrame
        standard error for a proportion of nobs independent observations. A
        pandas object if prop or nobs is one.

    Notes
    -----
    .. versionchanged:: 0.16.0

       Complex ``prop`` and ``nobs`` with a nonzero imaginary part are deprecated and
       give a ``FutureWarning``. They will raise a ``TypeError`` after statsmodels 0.18
       is released.

       ``prop`` and ``nobs`` are converted to a floating dtype: ``float16`` input is
       computed in double precision, and a pandas nullable dtype gives a Series of
       floats.

       pandas inputs are matched by label, see :ref:`labelled_inputs`. They used to be
       aligned by label, with nan for labels that only some of them have and the labels
       sorted if they are in another order. A Series next to a DataFrame is paired with
       its columns, as NumPy pairs a 1-d array with the last axis. This used to give nan
       for some of the arguments.
    """
    match = _match_elementwise(
        prop, nobs, names=["prop", "nobs"], func="std_prop", always=True
    )
    prop, nobs = match.arrays
    # pandas input keeps its type, so that the standard error has its index
    prop, nobs = (
        PandasWrapper(x).wrap(
            array_like(x, name, dtype=np.floating, mindim=0, allow_complex=False)
        )
        for x, name in ((prop, "prop"), (nobs, "nobs"))
    )
    return _wrap_results(match, np.sqrt(prop * (1.0 - prop) / nobs))


def _std_diff_prop(p1, p2, ratio=1):
    return np.sqrt(p1 * (1 - p1) + p2 * (1 - p2) / ratio)


def _power_ztost(
    mean_low,
    var_low,
    mean_upp,
    var_upp,
    mean_alt,
    var_alt,
    alpha=0.05,
    discrete=True,
    dist="norm",
    nobs=None,
    continuity=0,
    critval_continuity=0,
):
    """
    Generic statistical power function for normal based equivalence test

    This includes options to adjust the normal approximation and can use
    the binomial to evaluate the probability of the rejection region

    see power_ztost_prop for a description of the options
    """
    # TODO: refactor structure, separate norm and binom better
    if not isinstance(continuity, tuple):
        continuity = (continuity, continuity)
    crit = stats.norm.isf(alpha)
    k_low = mean_low + np.sqrt(var_low) * crit
    k_upp = mean_upp - np.sqrt(var_upp) * crit
    if discrete or dist == "binom":
        k_low = np.ceil(k_low * nobs + 0.5 * critval_continuity)
        k_upp = np.trunc(k_upp * nobs - 0.5 * critval_continuity)
        if dist == "norm":
            # need proportion
            k_low = (k_low) * 1.0 / nobs  # -1 to match PASS
            k_upp = k_upp * 1.0 / nobs
    #    else:
    #        if dist == 'binom':
    #            # need counts
    #            k_low *= nobs
    #            k_upp *= nobs
    # print mean_low, np.sqrt(var_low), crit, var_low
    # print mean_upp, np.sqrt(var_upp), crit, var_upp
    if np.any(k_low > k_upp):  # vectorize
        import warnings

        warnings.warn(
            "no overlap, power is zero",
            HypothesisTestWarning,
            stacklevel=_stacklevel_outside_statsmodels(),
        )
    std_alt = np.sqrt(var_alt)
    z_low = (k_low - mean_alt - continuity[0] * 0.5 / nobs) / std_alt
    z_upp = (k_upp - mean_alt + continuity[1] * 0.5 / nobs) / std_alt
    if dist == "norm":
        power = stats.norm.cdf(z_upp) - stats.norm.cdf(z_low)
    else:  # "binom", power_ztost_prop checks dist
        power = stats.binom.cdf(k_upp, nobs, mean_alt) - stats.binom.cdf(
            k_low - 1, nobs, mean_alt
        )
    return power, (k_low, k_upp, z_low, z_upp)


@_returns_python_scalars
def binom_tost(count, nobs, low, upp):
    """
    Exact TOST test for one proportion using binomial distribution

    Parameters
    ----------
    count : {int, array_like}
        the number of successes in nobs trials.
    nobs : int or array_like
        the number of trials or observations.
    low, upp : float or array_like
        lower and upper limit of equivalence region

    Returns
    -------
    pvalue : float or ndarray
        p-value of equivalence test
    pval_low, pval_upp : float or ndarray
        p-values of lower and upper one-sided tests

    Notes
    -----
    .. deprecated:: 0.16.0

       ``low`` equal to ``upp`` is deprecated and will raise a ``ValueError``
       in statsmodels 0.18.

    .. versionchanged:: 0.16.0

       Complex ``count``, ``nobs``, ``low`` and ``upp`` with a nonzero imaginary part
       are deprecated and give a ``FutureWarning``. They will raise a ``TypeError``
       after statsmodels 0.18 is released.

       pandas inputs are matched by label, see :ref:`labelled_inputs`. ``count`` and
       ``nobs`` with different labels used to raise, and ``low`` and ``upp`` were paired
       with them by position. A Series next to a DataFrame is paired with its columns,
       as NumPy pairs a 1-d array with the last axis. This used to raise for some of the
       arguments.
    """
    match = _match_elementwise(
        count,
        nobs,
        low,
        upp,
        names=["count", "nobs", "low", "upp"],
        func="binom_tost",
        always=True,
    )
    count, nobs, low, upp = match.arrays
    low = _check_complex(low, "low")
    upp = _check_complex(upp, "upp")
    if np.any(np.asarray(low) > np.asarray(upp)):
        raise ValueError(
            f"the equivalence interval must satisfy low < upp, got low={low}, upp={upp}"
        )
    if np.any(np.asarray(low) == np.asarray(upp)):
        warnings.warn(
            "low equal to upp is deprecated and will raise a ValueError in "
            "statsmodels 0.18. The p-value is the larger one of the two "
            "one-sided tests. Use low < upp.",
            FutureWarning,
            stacklevel=_stacklevel_outside_statsmodels(),
        )
    # binom_test_stat only returns pval
    tt1 = binom_test(count, nobs, alternative="larger", prop=low)
    tt2 = binom_test(count, nobs, alternative="smaller", prop=upp)
    return _wrap_results(match, (np.maximum(tt1, tt2), tt1, tt2))


@_returns_python_scalars
def binom_tost_reject_interval(low, upp, nobs, alpha=0.05):
    """
    Rejection region for binomial TOST

    The interval includes the end points,
    `reject` if and only if `r_low <= x <= r_upp`.

    The interval might be empty with `r_upp < r_low`.

    Parameters
    ----------
    low, upp : float or array_like
        lower and upper limit of equivalence region
    nobs : int or array_like
        the number of trials or observations.
    alpha : float or array_like, optional
        Significance level of the test, default 0.05.

    Returns
    -------
    x_low, x_upp : float or ndarray
        lower and upper bound of rejection region. x_low has the shape that
        low, nobs and alpha broadcast to, and x_upp the shape of upp, nobs
        and alpha.

    Notes
    -----
    .. deprecated:: 0.16.0

       ``low`` equal to ``upp``, ``nobs=0``, and nan elements of ``low``,
       ``upp`` or ``nobs`` next to other values are deprecated and will raise a
       ``ValueError`` in statsmodels 0.18.

    .. versionchanged:: 0.16.0

       Complex ``low``, ``upp``, ``nobs`` and ``alpha`` with a nonzero imaginary part
       are deprecated and give a ``FutureWarning``. They will raise a ``TypeError``
       after statsmodels 0.18 is released.

       pandas inputs are matched by label, see :ref:`labelled_inputs`. ``low`` and
       ``upp`` with different labels used to raise, and ``nobs`` and ``alpha`` were
       paired with them by position. A Series next to a DataFrame is paired with its
       columns, as NumPy pairs a 1-d array with the last axis. This used to raise for
       some of the arguments.
    """
    match = _match_elementwise(
        low,
        upp,
        nobs,
        alpha,
        names=["low", "upp", "nobs", "alpha"],
        func="binom_tost_reject_interval",
        always=True,
    )
    low, upp, nobs, alpha = match.arrays
    low = _check_complex(low, "low")
    upp = _check_complex(upp, "upp")
    nobs = _check_complex(nobs, "nobs")
    alpha = _check_complex(alpha, "alpha")
    margin_nan = _isnan(low) | _isnan(upp)
    if _all_of(margin_nan) or not np.all(np.less_equal(low, upp) | margin_nan):
        raise ValueError(
            f"the equivalence interval must satisfy low < upp, got low={low}, upp={upp}"
        )
    if not np.all(np.greater(alpha, 0) & np.less(alpha, 1)):
        raise ValueError(f"alpha must be in the range (0, 1), got {alpha}")
    nobs_nan = _isnan(nobs)
    if _all_of(nobs_nan) or not np.all(np.greater_equal(nobs, 0) | nobs_nan):
        raise ValueError(f"nobs must be positive, got {nobs}")
    if (
        np.any(margin_nan)
        or np.any(nobs_nan)
        or np.any(np.equal(low, upp))
        or np.any(np.equal(nobs, 0))
    ):
        warnings.warn(
            "low equal to upp, nobs=0 and nan elements of low, upp or nobs are "
            "deprecated and will raise a ValueError in statsmodels 0.18. The "
            "bounds of a nan element are nan. Use low < upp and a positive "
            "nobs.",
            FutureWarning,
            stacklevel=_stacklevel_outside_statsmodels(),
        )
    x_low = stats.binom.isf(alpha, nobs, low) + 1
    x_upp = stats.binom.ppf(alpha, nobs, upp) - 1
    return _wrap_results(match, (x_low, x_upp))


def binom_test_reject_interval(value, nobs, alpha=0.05, alternative="two-sided"):
    """
    Rejection region for binomial test for one sample proportion

    The interval includes the end points of the rejection region.

    Parameters
    ----------
    value : float or array_like
        proportion under the Null hypothesis, `0 <= value <= 1`.
    nobs : int or array_like
        the number of trials or observations.
    alpha : float or array_like, optional
        Significance level of the test, default 0.05.
    alternative : {'two-sided', 'smaller', 'larger'}, optional
        alternative hypothesis, which can be two-sided or either one of the
        one-sided tests.

    Returns
    -------
    x_low, x_upp : int or ndarray of int
        lower and upper bound of rejection region. The bounds are integers,
        and arrays with the shape that ``value``, ``nobs`` and ``alpha``
        broadcast to if any of them is an array.

    Raises
    ------
    ValueError
        If ``value`` is not in [0, 1], ``alpha`` is not in (0, 1), or
        ``nobs`` is not a positive integer. This includes NaN values.

    See Also
    --------
    binom_test
        Exact binomial test for one sample proportion.
    binom_tost_reject_interval
        Rejection region of the exact equivalence test.

    Notes
    -----
    .. deprecated:: 0.16.0

       ``nobs=0`` is deprecated and will raise a ``ValueError`` in statsmodels
       0.18.

    For the two-sided alternative, the null hypothesis is rejected if and only
    if ``count <= x_low`` or ``count >= x_upp``. The region is equal-tailed,
    the probability of each tail is at most ``alpha / 2`` under the null
    hypothesis. It differs in general from the rejection region of the
    two-sided test in :func:`binom_test`, which is based on the probabilities
    of the outcomes, as in ``scipy.stats.binomtest``.

    For the one-sided alternatives, the null hypothesis is rejected if and
    only if ``count <= x_low`` for ``'smaller'`` and ``count >= x_upp`` for
    ``'larger'``. The other bound is not used, it is ``nobs`` for
    ``'smaller'`` and ``0`` for ``'larger'``, broadcast to the shape of the
    result.

    .. versionchanged:: 0.16.0

        ``value``, ``nobs`` and ``alpha`` can be array_like. Invalid
        arguments raise a ``ValueError``.

        Complex ``value``, ``nobs`` and ``alpha`` with a nonzero imaginary part are
        deprecated and give a ``FutureWarning``. They will raise a ``TypeError`` after
        statsmodels 0.18 is released.
    """
    match = _match_elementwise(
        value,
        nobs,
        alpha,
        names=["value", "nobs", "alpha"],
        func="binom_test_reject_interval",
    )
    value, nobs, alpha = match.arrays
    value = _check_complex(value, "value")
    nobs = _check_complex(nobs, "nobs")
    alpha = _check_complex(alpha, "alpha")
    alternative = string_like(
        alternative,
        "alternative",
        options=("two-sided", "larger", "smaller"),
        lower=False,
        deprecated={"2s": "two-sided"},
        removed_after="0.17",
    )
    if not np.all(np.greater_equal(value, 0) & np.less_equal(value, 1)):
        raise ValueError(f"value must be in the range [0, 1], got {value}")
    if not np.all(np.greater(alpha, 0) & np.less(alpha, 1)):
        raise ValueError(f"alpha must be in the range (0, 1), got {alpha}")
    if not np.all(np.greater_equal(nobs, 0)):
        raise ValueError(f"nobs must be positive, got {nobs}")
    if not np.all(np.equal(np.mod(nobs, 1), 0)):
        raise ValueError(f"nobs must be an integer, got {nobs}")
    if np.any(np.equal(nobs, 0)):
        warnings.warn(
            "nobs=0 is deprecated and will raise a ValueError in statsmodels "
            "0.18. The rejection region without data is empty. Use a positive "
            "nobs.",
            FutureWarning,
            stacklevel=_stacklevel_outside_statsmodels(),
        )

    if alternative == "two-sided":
        alpha = np.asarray(alpha) / 2

    if alternative in ["two-sided", "smaller"]:
        x_low = stats.binom.ppf(alpha, nobs, value)
        # Old SciPy versions return 0 instead of nobs for the degenerate
        # distribution at value=1
        x_low = np.where(np.equal(value, 1), nobs, x_low) - 1
    else:
        x_low = 0
    if alternative in ["two-sided", "larger"]:
        x_upp = stats.binom.isf(alpha, nobs, value) + 1
    else:
        x_upp = nobs

    # the arguments are valid, so the bounds are finite integers
    shape = np.broadcast(value, nobs, alpha).shape
    x_low = np.broadcast_to(x_low, shape).astype(np.int64)
    x_upp = np.broadcast_to(x_upp, shape).astype(np.int64)
    if shape == ():
        return int(x_low), int(x_upp)
    return _wrap_results(match, (x_low, x_upp))


def _binomtest_pvalue(count, nobs, prop):
    """Two-sided p-value of binomtest for scalars, NaN if not integral"""
    if not (is_int_like(count) and is_int_like(nobs)):
        return np.nan
    return stats.binomtest(int(count), n=int(nobs), p=prop).pvalue


@_returns_python_scalars
def binom_test(count, nobs, prop=0.5, alternative="two-sided"):
    """
    Perform a test that the probability of success is p

    This is an exact, two-sided test of the null hypothesis
    that the probability of success in a Bernoulli experiment
    is `p`.

    Parameters
    ----------
    count : {int, array_like}
        the number of successes in nobs trials.
    nobs : int or array_like
        the number of trials or observations.
    prop : float or array_like, optional
        The probability of success under the null hypothesis,
        `0 <= prop <= 1`. The default value is `prop = 0.5`
    alternative : {'two-sided', 'smaller', 'larger'}, optional
        alternative hypothesis, which can be two-sided or either one of the
        one-sided tests.

    Returns
    -------
    p-value : float or ndarray
        The p-value of the hypothesis test

    Notes
    -----
    .. deprecated:: 0.16.0

       ``nobs=0``, and nan elements of ``nobs`` or ``prop`` next to other
       values, are deprecated and will raise a ``ValueError`` in statsmodels
       0.18.

    This uses scipy.stats.binomtest for the two-sided alternative. The
    p-value is NaN if `count` or `nobs` is not integral. Floats with an
    integral value, such as ``30.0``, are used as integers.

    All alternatives broadcast over `count`, `nobs` and `prop`, which is used
    by `binom_tost` and `test_poisson_2indep`.

    .. versionchanged:: 0.16.0

       The two-sided alternative accepts arrays with every supported version of
       SciPy. It raised a ``TypeError`` with SciPy 1.17 and older, also for a
       ``count`` or ``nobs`` that is not integral, which now gives NaN.

       Complex ``count``, ``nobs`` and ``prop`` with a nonzero imaginary part are
       deprecated and give a ``FutureWarning``. They will raise a ``TypeError`` after
       statsmodels 0.18 is released.

       pandas inputs are matched by label, see :ref:`labelled_inputs`. ``count`` and
       ``nobs`` with different labels used to raise, and ``prop`` was paired with them
       by position. A Series next to a DataFrame is paired with its columns, as NumPy
       pairs a 1-d array with the last axis. This used to raise for some of the
       arguments.
    """
    match = _match_elementwise(
        count,
        nobs,
        prop,
        names=["count", "nobs", "prop"],
        func="binom_test",
        always=True,
    )
    count, nobs, prop = match.arrays
    count = _check_complex(count, "count")
    nobs = _check_complex(nobs, "nobs")
    prop = _check_complex(prop, "prop")
    alternative = string_like(
        alternative,
        "alternative",
        options=("two-sided", "larger", "smaller"),
        lower=False,
        deprecated={"2s": "two-sided", "l": "larger", "s": "smaller"},
        removed_after="0.17",
    )

    prop_nan = _isnan(prop)
    if _all_of(prop_nan) or not np.all(
        (np.greater_equal(prop, 0) & np.less_equal(prop, 1)) | prop_nan
    ):
        raise ValueError("p must be in range [0,1]")
    if np.any(np.less(count, 0)):
        raise ValueError("count must be non-negative")
    nobs_nan = _isnan(nobs)
    if (
        _all_of(nobs_nan)
        or not np.all(np.greater_equal(nobs, 0) | nobs_nan)
        or np.any(np.equal(nobs, 0) & np.greater(count, 0))
    ):
        raise ValueError("nobs must be positive")
    if np.any(np.greater(count, nobs)):
        raise ValueError("count must not exceed nobs")
    # an element with a nan p-value or, if one-sided and nobs=0, a p-value of 1
    empty = np.equal(nobs, 0)
    unusable = prop_nan | nobs_nan | (empty & (alternative == "two-sided"))
    if _all_of(unusable):
        if np.all(empty | nobs_nan):
            raise ValueError("nobs must be positive")
        raise ValueError("p must be in range [0,1]")
    if np.any(empty) or np.any(prop_nan) or np.any(nobs_nan):
        warnings.warn(
            "nobs=0 and nan elements of nobs or prop are deprecated and will "
            "raise a ValueError in statsmodels 0.18. The p-value of a nan "
            "element is nan, and without data it is 1 if one-sided and nan if "
            "two-sided. Remove these elements.",
            FutureWarning,
            stacklevel=_stacklevel_outside_statsmodels(),
        )

    if alternative == "two-sided":
        if np.any(unusable):
            # binomtest raises for these, their p-values are set to nan below
            count = np.where(unusable, 0, count)
            nobs = np.where(unusable, 1, nobs)
            prop = np.where(unusable, 0.5, prop)
        if SP_LT_118:
            # binomtest accepts only scalars, and only integers for k and n
            pval = np.vectorize(_binomtest_pvalue, otypes=[float])(
                _to_float(count), _to_float(nobs), _to_float(prop)
            )[()]
        else:
            # binomtest computes in the common dtype of its arguments, which
            # is float32 if count, nobs and prop are float32 or float16
            pval = stats.binomtest(
                np.asarray(count, dtype=np.float64),
                n=np.asarray(nobs, dtype=np.float64),
                p=np.asarray(prop, dtype=np.float64),
            ).pvalue
        if np.any(unusable):
            pval = np.where(unusable, np.nan, pval)[()]
    elif alternative == "larger":
        # count - 1 of an unsigned integer count of 0 wraps around
        pval = stats.binom.sf(np.subtract(_to_float(count), 1), nobs, prop)
    elif alternative == "smaller":
        pval = stats.binom.cdf(count, nobs, prop)
    return _wrap_results(match, pval)


@_returns_python_scalars
def power_binom_tost(low, upp, nobs, p_alt=None, alpha=0.05):
    """
    Power for exact binomial equivalence test

    Parameters
    ----------
    low, upp : float or array_like
        lower and upper limit of equivalence region
    nobs : int or array_like
        the number of trials or observations.
    p_alt : float or array_like in [0, 1], optional
        proportion under the alternative. If p_alt is None, then the
        midpoint of the equivalence region, ``0.5 * (low + upp)``, is used.
    alpha : float or array_like in (0, 1), optional
        significance level of the test

    Returns
    -------
    power : float or ndarray
        statistical power of the equivalence test.

    Raises
    ------
    ValueError
        If ``p_alt`` is not in [0, 1] (this includes NaN values), or if the
        arguments of :func:`binom_tost_reject_interval` are not valid.

    See Also
    --------
    binom_tost_reject_interval
        Rejection region of the exact equivalence test.

    Notes
    -----
    .. deprecated:: 0.16.0

       Elements with ``low`` equal to ``upp`` or ``nobs=0``, which have a power
       of zero, and nan elements of ``low``, ``upp``, ``nobs`` or ``p_alt`` are
       deprecated and will raise a ``ValueError`` in statsmodels 0.18.

    The power is the probability of the rejection region of the exact
    equivalence test under the alternative. The rejection region can be
    empty, for example if the equivalence region is narrow relative to the
    sample size. In this case the power is zero.

    .. versionchanged:: 0.16.0

        The power is zero if the rejection region is empty. Previously a
        negative value was returned.

       Complex ``low``, ``upp``, ``nobs``, ``p_alt`` and ``alpha`` with a nonzero
       imaginary part are deprecated and give a ``FutureWarning``. They will raise a
       ``TypeError`` after statsmodels 0.18 is released.

       pandas inputs are matched by label, see :ref:`labelled_inputs`. ``low`` and
       ``upp`` with different labels used to raise, and the other inputs were paired
       with them by position. A Series next to a DataFrame is paired with its columns,
       as NumPy pairs a 1-d array with the last axis. This used to raise for some of the
       arguments.
    """
    match = _match_elementwise(
        low,
        upp,
        nobs,
        p_alt,
        alpha,
        names=["low", "upp", "nobs", "p_alt", "alpha"],
        func="power_binom_tost",
        always=True,
    )
    low, upp, nobs, p_alt, alpha = match.arrays
    nobs = _check_complex(nobs, "nobs")
    p_alt = _check_complex(p_alt, "p_alt")
    if p_alt is None:
        p_alt = 0.5 * (np.asarray(low) + np.asarray(upp))
    else:
        p_nan = _isnan(p_alt)
        if _all_of(p_nan) or not np.all(
            (np.greater_equal(p_alt, 0) & np.less_equal(p_alt, 1)) | p_nan
        ):
            raise ValueError("p_alt must be in the range [0, 1]")
        if np.any(p_nan):
            warnings.warn(
                "A nan element of p_alt is deprecated and will raise a "
                "ValueError in statsmodels 0.18. The power of this element is "
                "nan. Remove nan elements.",
                FutureWarning,
                stacklevel=_stacklevel_outside_statsmodels(),
            )
    # only some elements can have an empty equivalence region or no data
    if _all_of(np.equal(low, upp)):
        raise ValueError(
            f"the equivalence interval must satisfy low < upp, got low={low}, upp={upp}"
        )
    if _all_of(np.equal(nobs, 0)):
        raise ValueError(f"nobs must be positive, got {nobs}")
    x_low, x_upp = binom_tost_reject_interval(low, upp, nobs, alpha=alpha)
    power = stats.binom.cdf(x_upp, nobs, p_alt) - stats.binom.cdf(
        x_low - 1, nobs, p_alt
    )
    # the rejection region is empty if x_low > x_upp, then the difference of
    # the cdfs is negative and the power is zero
    return _wrap_results(match, np.maximum(power, 0))


class _ZtostCritLimits(tuple):
    """
    Tuple of length one with the critical limits of power_ztost_prop

    power_ztost_prop returns it if ``nested_limits`` is not given. Using the
    limits warns, because the default of ``nested_limits`` changes to False
    after statsmodels 0.18 is released, and the second return value is then
    the tuple of the limits itself. Indexing, iteration, unpacking, ``len``,
    ``bool`` and ``np.asarray`` warn; equality, ``repr``, copying and
    pickling do not.
    """

    __slots__ = ()

    @staticmethod
    def _warn():
        warnings.warn(
            "The second return value of power_ztost_prop is a tuple of length "
            "one that contains the tuple (k_low, k_upp, z_low, z_upp). The "
            "default of nested_limits changes to False after statsmodels 0.18 "
            "is released, and the second return value is then the tuple "
            "(k_low, k_upp, z_low, z_upp) itself. Pass nested_limits=False to "
            "get it now, or nested_limits=True to keep the tuple of length one "
            "and silence this warning.",
            FutureWarning,
            stacklevel=_stacklevel_outside_statsmodels(),
        )

    def __getitem__(self, index):
        self._warn()
        return super().__getitem__(index)

    def __iter__(self):
        # also used for unpacking and np.asarray
        self._warn()
        return super().__iter__()

    def __len__(self):
        # also used for bool
        self._warn()
        return super().__len__()


@_returns_python_scalars
def power_ztost_prop(
    low,
    upp,
    nobs,
    p_alt,
    alpha=0.05,
    dist="norm",
    variance_prop=None,
    discrete=True,
    continuity=0,
    critval_continuity=0,
    *,
    nested_limits=None,
):
    """
    Power of proportions equivalence test based on normal distribution

    Parameters
    ----------
    low, upp : float or array_like
        lower and upper limit of equivalence region
    nobs : int or array_like
        number of observations
    p_alt : float or array_like in (0,1)
        proportion under the alternative
    alpha : float or array_like in (0,1), optional
        significance level of the test
    dist : {"norm", "binom"}, optional
        This defines the distribution to evaluate the power of the test. The
        critical values of the TOST test are always based on the normal
        approximation, but the distribution for the power can be either the
        normal (default) or the binomial (exact) distribution.
    variance_prop : float in (0,1), optional
        If this is None, then the variances for the two one sided tests are
        based on the proportions equal to the equivalence limits.
        If variance_prop is given, then it is used to calculate the variance
        for the TOST statistics. If this is based on an sample, then the
        estimated proportion can be used.
    discrete : bool, optional
        If true, then the critical values of the rejection region are converted
        to integers. If dist is "binom", this is automatically assumed.
        If discrete is false, then the TOST critical values are used as
        floating point numbers, and the power is calculated based on the
        rejection region that is not discretized.
    continuity : bool, float or tuple of two floats, optional
        adjust the rejection region for the normal power probability. This has
        an effect only if ``dist='norm'``. A tuple gives the adjustment of the
        lower and of the upper limit of the rejection region.
    critval_continuity : bool or float, optional
        If this is non-zero, then the critical values of the tost rejection
        region are adjusted before converting to integers. This affects both
        distributions, ``dist='norm'`` and ``dist='binom'``.
    nested_limits : bool, optional
        The form of the second return value. If True, it is a tuple of length
        one that contains the tuple of the critical limits ``(k_low, k_upp,
        z_low, z_upp)``. If False, it is the tuple of the critical limits
        itself. If not given, the tuple of length one is returned, and a
        ``FutureWarning`` is issued when it is used: indexed, iterated,
        unpacked, converted with ``np.asarray``, or its length or truth value
        taken. Using only the power does not warn.

        .. versionadded:: 0.16.0

        .. deprecated:: 0.16.0

           The default changes to False after statsmodels 0.18 is released.
           Pass ``nested_limits=False`` to get the tuple of the limits now,
           or ``nested_limits=True`` to keep the tuple of length one and
           silence the warning.

    Returns
    -------
    power : float or ndarray
        statistical power of the equivalence test.
    limits : tuple
        The critical limits in intermediate steps, ``(k_low, k_upp, z_low,
        z_upp)``, floats or ndarrays, if ``nested_limits=False``. Otherwise a
        tuple of length one that contains this tuple.

    Notes
    -----
    .. deprecated:: 0.16.0

       ``low`` equal to ``upp``, ``alpha`` of 0 or 1, and elements of ``nobs``
       that are 0 or nan and nan elements of ``low`` or ``upp`` next to other
       values are deprecated and will raise a ``ValueError`` in statsmodels
       0.18.

    In small samples the power for the ``discrete`` version, has a sawtooth
    pattern as a function of the number of observations. As a consequence,
    small changes in the number of observations or in the normal approximation
    can have a large effect on the power.

    ``continuity`` and ``critval_continuity`` are added to match some results
    of PASS, and are mainly to investigate the sensitivity of the ztost power
    to small changes in the rejection region. From my interpretation of the
    equations in the SAS manual, both are zero in SAS.

    works vectorized

    With ``dist='norm'`` and the default ``discrete=True`` and
    ``continuity=0``, the limits of the rejection region are counts, and the
    normal distribution is used between them without a continuity correction.
    This omits about one count, so that the power is below the exact power of
    ``dist='binom'``, for example by up to 0.09 for equivalence limits 0.4 and
    0.6, ``p_alt=0.5`` and 80 to 400 observations. With ``discrete=False`` the
    power is the usual normal approximation with critical values that are not
    rounded, and ``discrete=True`` with ``continuity=1`` is close to
    ``dist='binom'``.

    **verification:**

    The ``dist='binom'`` results match PASS.

    .. versionchanged:: 0.16.0

       Complex ``low``, ``upp``, ``nobs``, ``p_alt``, ``alpha`` and ``variance_prop``
       with a nonzero imaginary part are deprecated and give a ``FutureWarning``. They
       will raise a ``TypeError`` after statsmodels 0.18 is released.

       pandas inputs are matched by label, see :ref:`labelled_inputs`. They used to be
       aligned partly by label and partly by position, and ``low`` and ``upp`` with
       different labels raised. A Series next to a DataFrame is paired with its columns,
       as NumPy pairs a 1-d array with the last axis. This used to raise or give nan for
       some of the arguments.

    References
    ----------
    SAS Manual: Chapter 68: The Power Procedure, Computational Resources
    PASS Chapter 110: Equivalence Tests for One Proportion.
    """
    match = _match_elementwise(
        low,
        upp,
        nobs,
        p_alt,
        alpha,
        variance_prop,
        names=["low", "upp", "nobs", "p_alt", "alpha", "variance_prop"],
        func="power_ztost_prop",
        always=True,
    )
    low, upp, nobs, p_alt, alpha, variance_prop = match.arrays
    low = _check_complex(low, "low")
    upp = _check_complex(upp, "upp")
    nobs = _check_complex(nobs, "nobs")
    p_alt = _check_complex(p_alt, "p_alt")
    alpha = _check_complex(alpha, "alpha")
    variance_prop = _check_complex(variance_prop, "variance_prop")
    margin_nan = _isnan(low) | _isnan(upp)
    if _all_of(margin_nan) or not np.all(np.less_equal(low, upp) | margin_nan):
        raise ValueError(
            f"the equivalence interval must satisfy low < upp, got low={low}, upp={upp}"
        )
    if np.asarray(alpha).dtype.kind == "b" or not np.all(
        np.greater_equal(alpha, 0) & np.less_equal(alpha, 1)
    ):
        raise ValueError(f"alpha must be in the range (0, 1), got {alpha}")
    nobs_nan = _isnan(nobs)
    empty = np.equal(nobs, 0)
    if _all_of(nobs_nan | empty) or not np.all(
        np.greater_equal(nobs, 0) | nobs_nan
    ):
        raise ValueError(f"nobs must be positive, got {nobs}")
    if p_alt is not None and (
        np.any(np.asarray(p_alt) < 0) or np.any(np.asarray(p_alt) > 1)
    ):
        raise ValueError("p_alt must be in the range [0, 1]")
    dist = string_like(dist, "dist", options=("norm", "binom"), lower=False)
    nested_limits = bool_like(
        nested_limits, "nested_limits", optional=True, strict=True
    )

    # the variances of an empty sample are infinite
    errstate = {"divide": "ignore", "invalid": "ignore"} if np.any(empty) else {}
    with np.errstate(**errstate):
        mean_low = low
        var_low = std_prop(low, nobs) ** 2
        mean_upp = upp
        var_upp = std_prop(upp, nobs) ** 2
        mean_alt = p_alt
        var_alt = std_prop(p_alt, nobs) ** 2
        if variance_prop is not None:
            var_low = var_upp = std_prop(variance_prop, nobs) ** 2
        power, limits = _power_ztost(
            mean_low,
            var_low,
            mean_upp,
            var_upp,
            mean_alt,
            var_alt,
            alpha=alpha,
            discrete=discrete,
            dist=dist,
            nobs=nobs,
            continuity=continuity,
            critval_continuity=critval_continuity,
        )
    alpha_end = np.equal(alpha, 0) | np.equal(alpha, 1)
    # a limit of 0 or 1 has no variance, and inf * 0 is nan
    undefined = alpha_end & np.isnan(power) & ~(margin_nan | nobs_nan | empty)
    if np.any(undefined):
        raise ValueError(f"alpha must be in the range (0, 1), got {alpha}")
    # a continuity correction can give power to an empty equivalence region
    equal = np.equal(low, upp) & np.less(alpha, 0.5) & ~(nobs_nan | empty)
    if np.any(equal & (power > _ROUNDING_TOL)):
        raise ValueError(
            f"the equivalence interval must satisfy low < upp, got low={low}, "
            f"upp={upp}"
        )
    if (
        np.any(margin_nan)
        or np.any(nobs_nan)
        or np.any(empty)
        or np.any(np.equal(low, upp))
        or np.any(alpha_end)
    ):
        warnings.warn(
            "low equal to upp, alpha equal to 0 or 1, and nobs=0 or nan "
            "elements of low, upp or nobs are deprecated and will raise a "
            "ValueError in statsmodels 0.18. The power is 0 for low equal to "
            "upp, 0 or 1 at alpha 0 or 1, and nan for nobs=0 and nan elements.",
            FutureWarning,
            stacklevel=_stacklevel_outside_statsmodels(),
        )
    if np.any(empty):
        power = np.where(empty, np.nan, power)
    power, limits = _wrap_results(match, (np.maximum(power, 0), limits))
    limits = _python_scalars(limits)
    if nested_limits is None:
        return power, _ZtostCritLimits((limits,))
    if nested_limits:
        return power, (limits,)
    return power, limits


def _table_proportion(count, nobs):
    """
    Create a k by 2 contingency table for proportion

    helper function for proportions_chisquare

    Parameters
    ----------
    count : {int, array_like}
        the number of successes in nobs trials.
    nobs : int
        the number of trials or observations.

    Returns
    -------
    table : ndarray
        (k, 2) contingency table

    Notes
    -----
    recent scipy has more elaborate contingency table functions

    count and nobs are validated and converted by the caller,
    proportions_chisquare.
    """
    table = np.column_stack((count, nobs - count))
    expected = table.sum(0) * table.sum(1)[:, None] * 1.0 / table.sum()
    n_rows = table.shape[0]
    return table, expected, n_rows


def _more_than_two_samples(count, nobs):
    """
    Whether proportions_ztest raises NotImplementedError for count and nobs

    The labels of such inputs are not paired, so that the error does not come
    after a LabelMatchingWarning or instead of it a ValueError for the labels.
    """
    try:
        shape = np.broadcast_shapes(np.shape(count), np.shape(nobs))
    except ValueError:
        # inputs that do not broadcast raise later
        return False
    return np.prod(shape) > 2


@_returns_python_scalars
def proportions_ztest(count, nobs, value=None, alternative="two-sided", prop_var=False):
    """
    Test for proportions based on normal (z) test

    Parameters
    ----------
    count : {int, array_like}
        the number of successes in nobs trials. If this is array_like, then
        the assumption is that this represents the number of successes for
        each independent sample
    nobs : {int, array_like}
        the number of trials or observations, with the same length as
        count.
    value : float or array_like, optional
        This is the value of the null hypothesis equal to the proportion in the
        case of a one sample test. In the case of a two-sample test, the
        null hypothesis is that prop[0] - prop[1] = value, where prop is the
        proportion in the two samples. If not provided value = 0 and the null
        is prop[0] = prop[1]
    alternative : {'two-sided', 'smaller', 'larger'}, optional
        The alternative hypothesis can be either two-sided or one of the one-
        sided tests, smaller means that the alternative hypothesis is
        ``prop < value`` and larger means ``prop > value``. In the two sample
        test, smaller means that the alternative hypothesis is ``p1 < p2`` and
        larger means ``p1 > p2`` where ``p1`` is the proportion of the first
        sample and ``p2`` of the second one.
    prop_var : False or float in (0, 1), optional
        If prop_var is false, then the variance of the proportion estimate is
        calculated based on the sample proportion. In the two-sample test, this
        is the proportion of the pooled samples if value is 0, and the
        proportion of each sample if it is not. Alternatively, a proportion
        can be specified to calculate this variance. Common use case is to
        use the proportion under the Null hypothesis to specify the variance
        of the proportion estimate.

    Returns
    -------
    zstat : float
        test statistic for the z-test
    p-value : float
        p-value for the z-test

    Examples
    --------
    >>> import numpy as np
    >>> from statsmodels.stats.proportion import proportions_ztest
    >>> count = 5
    >>> nobs = 83
    >>> value = .05
    >>> stat, pval = proportions_ztest(count, nobs, value)
    >>> print('{0:0.3f}'.format(pval))
    0.695

    >>> count = np.array([5, 12])
    >>> nobs = np.array([83, 99])
    >>> stat, pval = proportions_ztest(count, nobs)
    >>> print('{0:0.3f}'.format(pval))
    0.159

    Notes
    -----
    This uses a simple normal test for proportions. It should be the same as
    running the mean z-test on the data encoded 1 for event and 0 for no event
    so that the sum corresponds to the count.

    In the one and two sample cases with two-sided alternative, this test
    produces the same p-value as ``proportions_chisquare``, since the
    chisquare is the distribution of the square of a standard normal
    distribution.

    .. versionchanged:: 0.16.0

       The two-sample test with a nonzero ``value`` uses the variances of the
       two samples. It used the variance of the pooled samples, which is only
       valid if the proportions are equal under the null hypothesis.

    .. versionchanged:: 0.16.0

       Complex ``count``, ``nobs`` and ``value`` with a nonzero imaginary part are
       deprecated and give a ``FutureWarning``. They will raise a ``TypeError`` after
       statsmodels 0.18 is released.

    .. deprecated:: 0.16.0

       A ``value`` that is a little outside [0, 1] in a one-sample test, nan
       elements of ``value``, and a ``count`` that is larger than ``nobs`` by
       rounding error are deprecated and will raise a ``ValueError`` in
       statsmodels 0.18.
    """
    if not _more_than_two_samples(count, nobs):
        count, nobs = _match_elementwise(
            count, nobs, names=["count", "nobs"], func="proportions_ztest"
        ).arrays
    count = array_like(count, "count", dtype=np.floating, allow_complex=False, mindim=0)
    nobs = array_like(nobs, "nobs", dtype=np.floating, allow_complex=False, mindim=0)
    value = _check_complex(value, "value")
    # TODO: verify that this really holds
    # TODO: add continuity correction or other improvements for small samples
    # TODO: change options similar to propotion_ztost ?

    if nobs.size == 1:
        nobs = nobs * np.ones_like(count)

    if not np.all(np.isfinite(count)):
        # NaN and inf pass the sign comparisons below and come back as NaN
        # p-values
        raise ValueError("count must be finite")
    if not np.all(np.isfinite(nobs)):
        raise ValueError("nobs must be finite")
    if np.any(count < 0):
        raise ValueError("count must be non-negative")
    if np.any(nobs <= 0):
        raise ValueError("nobs must be positive")
    if np.any(count > nobs):
        # a count that is above nobs by rounding only has a result if the
        # variance does not use the proportion of the sample
        if not prop_var or np.any(count > nobs * (1 + _ROUNDING_TOL)):
            raise ValueError("count must not exceed nobs")
        warnings.warn(
            "A count that is larger than nobs by rounding error is deprecated "
            "and will raise a ValueError in statsmodels 0.18. nobs is used as "
            "the count. Pass count <= nobs.",
            FutureWarning,
            stacklevel=_stacklevel_outside_statsmodels(),
        )
        count = np.minimum(count, nobs)

    prop = count * 1.0 / nobs
    k_sample = np.size(prop)
    if value is None:
        if k_sample == 1:
            raise ValueError("value must be provided for a 1-sample test")
        value = 0
    else:
        value_arr = np.asarray(value)
        # 1-sample: value is a proportion; 2-sample: a difference of
        # proportions. Non-finite or out-of-range values used to produce
        # silently wrong p-values.
        lo, hi = (0.0, 1.0) if k_sample == 1 else (-1.0, 1.0)
        missing = np.isnan(value_arr)
        inside = (value_arr >= lo) & (value_arr <= hi)
        # the bound p0 - margin or p0 + margin of a one-sample
        # non-inferiority test can be a little outside [0, 1]
        tol = 0.2 if k_sample == 1 else 0.0
        near = (value_arr >= lo - tol) & (value_arr <= hi + tol)
        if _all_of(missing) or not np.all(missing | near):
            raise ValueError(
                f"value must be finite and in [{lo}, {hi}] for a "
                f"{k_sample}-sample test, got {value!r}"
            )
        if not np.all(inside):
            warnings.warn(
                f"A value outside [{lo}, {hi}] or a nan element in value, or "
                "in low or upp of proportions_ztost, is deprecated and will "
                "raise a ValueError in statsmodels 0.18. The test uses the "
                "values as given, and the results of nan elements are nan. "
                f"Pass values in [{lo}, {hi}].",
                FutureWarning,
                stacklevel=_stacklevel_outside_statsmodels(),
            )
    if k_sample == 1:
        diff = prop - value
    elif k_sample == 2:
        diff = prop[0] - prop[1] - value
    else:
        msg = "more than two samples are not implemented yet"
        raise NotImplementedError(msg)

    p_pooled = np.sum(count) * 1.0 / np.sum(nobs)

    nobs_fact = np.sum(1.0 / nobs)
    if prop_var:
        prop_var = float_like(prop_var, "prop_var")
        if not 0 < prop_var < 1:
            raise ValueError(
                f"prop_var must be in the range (0, 1), got {prop_var}"
            )
        p_pooled = prop_var
    var_ = p_pooled * (1 - p_pooled) * nobs_fact
    if k_sample == 2 and not prop_var:
        # pooling is only valid if the proportions are equal under the null
        var_unpooled = np.sum(prop * (1 - prop) / nobs)
        var_ = np.where(np.asarray(value) == 0, var_, var_unpooled)[()]
    std_diff = np.sqrt(var_)
    from statsmodels.stats.weightstats import _zstat_generic2

    return _zstat_generic2(diff, std_diff, alternative)


@_returns_python_scalars
def proportions_ztost(count, nobs, low, upp, prop_var="sample"):
    """
    Equivalence test based on normal distribution

    Parameters
    ----------
    count : {int, array_like}
        the number of successes in nobs trials. If this is array_like, then
        the assumption is that this represents the number of successes for
        each independent sample
    nobs : int or array_like
        the number of trials or observations, with the same length as
        count.
    low, upp : float
        equivalence interval low < prop1 - prop2 < upp
    prop_var : str or float in (0, 1), optional
        prop_var determines which proportion is used for the calculation
        of the standard deviation of the proportion estimate
        The available options for string are 'sample' (default), 'null' and
        'limits'. If prop_var is a float, then it is used directly. 'null'
        and 'limits' are only available for one sample: with two samples, low
        and upp are differences and not proportions.

    Returns
    -------
    pvalue : float
        pvalue of the non-equivalence test
    t1, pv1 : tuple of floats
        test statistic and pvalue for lower threshold test
    t2, pv2 : tuple of floats
        test statistic and pvalue for upper threshold test

    Notes
    -----
    With two samples and ``prop_var='sample'``, the variances of the two samples
    are used at a nonzero margin, see ``proportions_ztest``.

    .. versionchanged:: 0.16.0

       With two samples, the variance of the pooled samples is not used at
       nonzero margins, and ``prop_var`` of 'null' or 'limits' raises a
       ``ValueError``. The p-values of these cases were wrong.

    .. versionchanged:: 0.16.0

       Complex ``count``, ``nobs``, ``low`` and ``upp`` with a nonzero imaginary part
       are deprecated and give a ``FutureWarning``. They will raise a ``TypeError``
       after statsmodels 0.18 is released.

    .. deprecated:: 0.16.0

       ``low`` equal to ``upp``, ``low`` or ``upp`` outside [0, 1] with one
       sample, and ``upp=1`` with ``prop_var='limits'`` are deprecated and will
       raise a ``ValueError`` in statsmodels 0.18.
    """
    # more than two samples raise NotImplementedError in proportions_ztest,
    # without pairing the labels first
    matched = False
    if not _more_than_two_samples(count, nobs):
        match = _match_elementwise(
            count, nobs, names=["count", "nobs"], func="proportions_ztost"
        )
        count, nobs = match.arrays
        matched = match.matched
    low = _check_complex(low, "low")
    upp = _check_complex(upp, "upp")
    if np.any(np.asarray(low) > np.asarray(upp)):
        raise ValueError(
            f"the equivalence interval must satisfy low < upp, got low={low}, upp={upp}"
        )
    if np.any(np.asarray(low) == np.asarray(upp)):
        warnings.warn(
            "low equal to upp is deprecated and will raise a ValueError in "
            "statsmodels 0.18. The p-value is the larger one of the two "
            "one-sided tests. Use low < upp.",
            FutureWarning,
            stacklevel=_stacklevel_outside_statsmodels(),
        )
    if prop_var in ("limits", "null") and np.broadcast(count, nobs).size == 2:
        raise ValueError(
            f"prop_var={prop_var!r} is only available for one sample, because low "
            "and upp are not proportions with two samples"
        )
    if prop_var == "limits":
        prop_var_low = low
        prop_var_upp = upp
    elif prop_var == "sample":
        prop_var_low = prop_var_upp = False  # ztest uses sample
    elif prop_var == "null":
        prop_var_low = prop_var_upp = 0.5 * (low + upp)
    elif np.isreal(prop_var):
        prop_var_low = prop_var_upp = prop_var
    else:
        raise ValueError(
            "prop_var must be 'sample', 'null', 'limits' or a float in (0, 1), "
            f"got {prop_var!r}"
        )

    # the variance at a limit of 1 is zero, so that the statistic of the upper
    # test is -inf if not all trials are successes
    upp_is_one = (
        prop_var == "limits"
        and np.ndim(upp) == 0
        and upp == 1
        and np.all(np.less(count, nobs))
    )
    if upp_is_one:
        warnings.warn(
            "upp=1 with prop_var='limits' is deprecated and will raise a "
            "ValueError in statsmodels 0.18. The p-value of the upper test is "
            "0. Use prop_var='sample'.",
            FutureWarning,
            stacklevel=_stacklevel_outside_statsmodels(),
        )
        prop_var_upp = False

    # the inputs are paired already, so that proportions_ztest does not pair
    # them again or warn
    with _inputs_paired(not matched):
        tt1 = proportions_ztest(
            count, nobs, alternative="larger", prop_var=prop_var_low, value=low
        )
        tt2 = proportions_ztest(
            count, nobs, alternative="smaller", prop_var=prop_var_upp, value=upp
        )
    if upp_is_one:
        stat = np.full_like(tt2[0], -np.inf, dtype=float)[()]
        tt2 = (stat, np.zeros_like(tt2[1])[()])
    pvalue = np.maximum(tt1[1], tt2[1])
    # a deprecated limit must not go with a nan p-value, e.g., 0/0 for count=0
    # at a limit of 0
    deprecated = upp_is_one or np.any(
        np.equal(low, upp) | np.less(low, 0) | np.greater(upp, 1)
    )
    missing = _isnan(low) | _isnan(upp) | _isnan(count) | _isnan(nobs)
    if deprecated and np.any(np.isnan(pvalue) & ~missing):
        raise ValueError(
            "the test is undefined, the equivalence interval must satisfy "
            f"0 <= low < upp <= 1, got low={low}, upp={upp}"
        )
    return (
        pvalue,
        tt1,
        tt2,
    )


@_returns_python_scalars
def proportions_chisquare(count, nobs, value=None):
    """
    Test for proportions based on chisquare test

    Parameters
    ----------
    count : {int, array_like}
        the number of successes in nobs trials. If this is array_like, then
        the assumption is that this represents the number of successes for
        each independent sample
    nobs : int or array_like
        the number of trials or observations, with the same length as
        count.
    value : float or array_like, optional
        Value of the proportion under the null hypothesis. If value is
        given, then all proportions are jointly tested against this value.
        If value is not given and count and nobs are not scalar, then the
        null hypothesis is that all samples have the same proportion.
        value is required for a single sample.

    Returns
    -------
    chi2stat : float
        test statistic for the chisquare test
    p-value : float
        p-value for the chisquare test
    (table, expected) : tuple of ndarray
        table is a (k, 2) contingency table, ``expected`` is the corresponding
        table of counts that are expected under independence with given
        margins

    Notes
    -----
    Recent version of scipy.stats have a chisquare test for independence in
    contingency tables.

    This function provides a similar interface to chisquare tests as
    ``prop.test`` in R, however without the option for Yates continuity
    correction.

    count can be the count for the number of events for a single proportion,
    or the counts for several independent proportions. If value is given, then
    all proportions are jointly tested against this value. If value is not
    given and count and nobs are not scalar, then the null hypothesis is
    that all samples have the same proportion.

    .. versionchanged:: 0.16.0

       Complex ``count``, ``nobs`` and ``value`` with a nonzero imaginary part are
       deprecated and give a ``FutureWarning``. They will raise a ``TypeError`` after
       statsmodels 0.18 is released.

       A pandas ``value`` with a single value next to longer ``count`` and ``nobs``
       broadcasts like a scalar, whatever its label. It used to raise.

       A pandas ``value`` broadcasts against ``nobs`` as in NumPy. A Series of the
       columns of a 2-d ``count`` and ``nobs`` used to raise.
    """
    # a single value broadcasts like a scalar also with the option off
    count, nobs, value = _match_elementwise(
        count,
        nobs,
        value,
        names=["count", "nobs", "value"],
        func="proportions_chisquare",
        scalars=True,
    ).arrays
    # double count, so that the table is double also for float32 input. The
    # real part of a complex count is used: the FutureWarning of its
    # deprecation is the only warning, without NumPy's ComplexWarning
    count = array_like(count, "count", dtype=np.floating, allow_complex=False)
    count = np.asarray(count.real, dtype=np.double)
    nobs = array_like(nobs, "nobs", dtype=np.floating, allow_complex=False)
    value = _check_complex(value, "value")
    if not np.all(np.isfinite(count)):
        raise ValueError("count must be finite")
    if not np.all(np.isfinite(nobs)):
        raise ValueError("nobs must be finite")
    if np.any(count < 0):
        raise ValueError("count must be non-negative")
    if np.any(nobs <= 0):
        raise ValueError("nobs must be positive")
    if np.any(count > nobs):
        raise ValueError("count must not exceed nobs")
    if value is not None:
        value_arr = np.asarray(value)
        # value scales the expected counts, so non-finite or out-of-range
        # values used to produce silently wrong chi-square statistics
        if (
            not np.all(np.isfinite(value_arr))
            or np.any(value_arr < 0)
            or np.any(value_arr > 1)
        ):
            raise ValueError(f"value must be finite and in [0, 1], got {value!r}")
    table, expected, n_rows = _table_proportion(count, nobs)
    if value is None and n_rows == 1:
        # a single sample has no null hypothesis without value, the statistic
        # would be 0 and the p-value nan
        raise ValueError("value must be provided for a 1-sample test")
    if value is not None:
        if not np.isscalar(value):
            # an array, so that a list or a tuple value works and a pandas value
            # broadcasts against nobs as in NumPy. A scalar is kept, as an array
            # would make expected double for a float32 nobs
            value = np.asarray(value)
        expected = np.column_stack((nobs * value, nobs * (1 - value)))
        ddof = n_rows - 1
    else:
        ddof = n_rows

    # print table, expected
    chi2stat, pval = stats.chisquare(table.ravel(), expected.ravel(), ddof=ddof)
    return chi2stat, pval, (table, expected)


def _pairwise_chisquare(count, nobs, all_pairs):
    """
    p-values of proportions_chisquare for pairs of samples

    A pair with an empty sample, nobs=0, has a nan p-value, which is
    deprecated.
    """
    empty = (count == 0) & (nobs == 0)
    skip = [bool(empty[list(pair)].any()) for pair in all_pairs]
    if all(skip):
        # no pair can be tested, proportions_chisquare raises
        skip = [False] * len(all_pairs)
    elif any(skip):
        warnings.warn(
            "A sample with nobs=0 is deprecated and will raise a ValueError in "
            "statsmodels 0.18. The p-values of the pairs with this sample are "
            "nan. Remove empty samples.",
            FutureWarning,
            stacklevel=_stacklevel_outside_statsmodels(),
        )
    return [
        np.nan
        if skipped
        else proportions_chisquare(count[list(pair)], nobs[list(pair)])[1]
        for pair, skipped in zip(all_pairs, skip, strict=True)
    ]


def proportions_chisquare_allpairs(count, nobs, multitest_method="hs"):
    """
    Chisquare test of proportions for all pairs of k samples

    Performs a chisquare test for proportions for all pairwise comparisons.
    The alternative is two-sided

    Parameters
    ----------
    count : array_like
        the number of successes in nobs trials, one count per sample.
    nobs : int or array_like
        the number of trials or observations, either the same for all
        samples or one per sample.
    multitest_method : str, optional
        This chooses the method for the multiple testing p-value correction,
        that is used as default in the results.
        It can be any method that is available in  ``multipletesting``.
        The default is Holm-Sidak 'hs'.

    Returns
    -------
    result : AllPairsResults instance
        The returned results instance has several statistics, such as p-values,
        attached, and additional methods for using a non-default
        ``multitest_method``.

    Notes
    -----
    Yates continuity correction is not available.

    .. versionchanged:: 0.16.0

       Complex ``count`` and ``nobs`` with a nonzero imaginary part are deprecated and
       give a ``FutureWarning``. They will raise a ``TypeError`` after statsmodels 0.18
       is released.

    .. deprecated:: 0.16.0

       A sample with ``nobs=0``, whose pairs have a nan p-value, is deprecated
       and will raise a ``ValueError`` in statsmodels 0.18.
    """
    count, nobs = _match_elementwise(
        count, nobs, names=["count", "nobs"], func="proportions_chisquare_allpairs"
    ).arrays
    count = np.asarray(count)
    nobs = np.broadcast_to(np.asarray(nobs), count.shape)
    # all_pairs = lmap(list, lzip(*np.triu_indices(4, 1)))
    all_pairs = lzip(*np.triu_indices(len(count), 1))
    pvals = _pairwise_chisquare(count, nobs, all_pairs)
    return AllPairsResults(pvals, all_pairs, multitest_method=multitest_method)


def proportions_chisquare_pairscontrol(
    count, nobs, value=None, multitest_method="hs", alternative="two-sided"
):
    """
    Chisquare test of proportions for pairs of k samples compared to control

    Performs a chisquare test for proportions for pairwise comparisons with a
    control (Dunnet's test). The control is assumed to be the first element
    of ``count`` and ``nobs``. The alternative is two-sided, larger or
    smaller.

    Parameters
    ----------
    count : array_like
        the number of successes in nobs trials, one count per sample.
    nobs : int or array_like
        the number of trials or observations, either the same for all
        samples or one per sample.
    value : None or float, optional
        Value of the proportion under the null hypothesis. Not yet
        implemented.
    multitest_method : str, optional
        This chooses the method for the multiple testing p-value correction,
        that is used as default in the results.
        It can be any method that is available in  ``multipletesting``.
        The default is Holm-Sidak 'hs'.
    alternative : {'two-sided', 'smaller', 'larger'}, optional
        alternative hypothesis, which can be two-sided or either one of the
        one-sided tests.

    Returns
    -------
    result : AllPairsResults instance
        The returned results instance has several statistics, such as p-values,
        attached, and additional methods for using a non-default
        ``multitest_method``.

    Notes
    -----
    Yates continuity correction is not available.

    ``value`` and ``alternative`` options are not yet implemented.

    .. versionchanged:: 0.16.0

       Complex ``count`` and ``nobs`` with a nonzero imaginary part are deprecated and
       give a ``FutureWarning``. They will raise a ``TypeError`` after statsmodels 0.18
       is released.

    .. deprecated:: 0.16.0

       A sample with ``nobs=0``, whose pairs have a nan p-value, is deprecated
       and will raise a ``ValueError`` in statsmodels 0.18.
    """
    _ = string_like(
        alternative,
        "alternative",
        options=("two-sided",),
        lower=False,
        deprecated={"2s": "two-sided"},
        removed_after="0.17",
    )
    if value is not None:
        raise NotImplementedError
    count, nobs = _match_elementwise(
        count, nobs, names=["count", "nobs"], func="proportions_chisquare_pairscontrol"
    ).arrays
    count = np.asarray(count)
    nobs = np.broadcast_to(np.asarray(nobs), count.shape)
    # all_pairs = lmap(list, lzip(*np.triu_indices(4, 1)))
    all_pairs = [(0, k) for k in range(1, len(count))]
    pvals = _pairwise_chisquare(count, nobs, all_pairs)
    return AllPairsResults(pvals, all_pairs, multitest_method=multitest_method)


@_returns_python_scalars
def confint_proportions_2indep(
    count1,
    nobs1,
    count2,
    nobs2,
    method=None,
    compare="diff",
    alpha=0.05,
    correction=True,
):
    """
    Confidence intervals for comparing two independent proportions

    This assumes that we have two independent binomial samples.

    .. versionchanged:: 0.16.0

       NumPy integer and boolean counts and sample sizes are converted to double. The
       score intervals of int8 and uint8 counts were wrong or raised, and depending on
       ``compare`` also those of int16 and uint64 counts, such as the sum of a uint8
       indicator.

       Complex ``count1``, ``nobs1``, ``count2``, ``nobs2`` and ``alpha`` with a nonzero
       imaginary part are deprecated and give a ``FutureWarning``. They will raise a
       ``TypeError`` after statsmodels 0.18 is released.

       pandas inputs are matched by label, see :ref:`labelled_inputs`. They used to be
       aligned by label, with nan for labels that only some of them have, and with the
       default method of ``compare="diff"``, "newcomb", partly by label and partly by
       position. A Series next to a DataFrame is paired with its columns, as NumPy pairs
       a 1-d array with the last axis. This used to raise or give nan for some of the
       arguments.

    Parameters
    ----------
    count1, nobs1 : float
        Count and sample size for first sample.
    count2, nobs2 : float
        Count and sample size for the second sample.
    method : str, optional
        Method for computing confidence interval. If method is None, then a
        default method is used. The default might change as more methods are
        added.

        diff:
         - 'wald',
         - 'agresti-caffo'
         - 'newcomb' (default)
         - 'score'

        ratio:
         - 'log'
         - 'log-adjusted' (default)
         - 'score'

        odds-ratio:
         - 'logit'
         - 'logit-adjusted' (default)
         - 'score'

        .. versionchanged:: 0.16.0

           The 'score' interval of the ratio has the lower limit 0 if
           ``count1`` is 0 and the upper limit inf if ``count2`` is 0. The
           lower limit was 0 only up to rounding, possibly negative, and
           both limits were nan if both counts are 0.

    compare : str in ['diff', 'ratio', 'odds-ratio'], optional
        If compare is diff, then the confidence interval is for diff = p1 - p2.
        If compare is ratio, then the confidence interval is for the risk ratio
        defined by ratio = p1 / p2.
        If compare is odds-ratio, then the confidence interval is for the
        odds-ratio defined by or = p1 / (1 - p1) / (p2 / (1 - p2).
    alpha : float, optional
        Significance level for the confidence interval, default is 0.05.
        The nominal coverage probability is 1 - alpha.
    correction : bool, optional
        If correction is True (default), then the Miettinen and Nurminen
        small sample correction to the variance nobs / (nobs - 1) is used.
        Applies only if method='score'.

    Returns
    -------
    low, upp : float
        Lower and upper confidence limits for the chosen comparison
        (`compare`) of the two proportions.

    Raises
    ------
    ValueError
        If compare is "odds-ratio", and method is "logit" and a count is 0
        or equal to its nobs, or method is "logit-smoothed" and both counts
        are 0 or both are equal to their nobs. The log odds ratio or its
        variance is not finite in these cases.

        .. versionchanged:: 0.16.0

           Before, these cases raised a ZeroDivisionError for Python
           integers, and returned limits of nan, 0 or inf with
           RuntimeWarnings for NumPy numbers.

    See Also
    --------
    test_proportions_2indep
    tost_proportions_2indep

    Notes
    -----
    .. deprecated:: 0.16.0

       These are deprecated and will raise an error in statsmodels 0.18: an
       array ``alpha``; ``alpha=1``; samples with ``nobs=0`` next to samples
       with data, with the methods "wald", "newcomb", "log" and "logit"; and
       zero or full cells next to other cells with method "logit".

    Status: experimental, API and defaults might still change.
        more ``methods`` will be added.

    References
    ----------
    .. [1] Fagerland, Morten W., Stian Lydersen, and Petter Laake. 2015.
       “Recommended Confidence Intervals for Two Independent Binomial
       Proportions.” Statistical Methods in Medical Research 24 (2): 224-54.
       https://doi.org/10.1177/0962280211415469.
    .. [2] Koopman, P. A. R. 1984. “Confidence Intervals for the Ratio of Two
       Binomial Proportions.” Biometrics 40 (2): 513-17.
       https://doi.org/10.2307/2531405.
    .. [3] Miettinen, Olli, and Markku Nurminen. "Comparative analysis of two
       rates." Statistics in medicine 4, no. 2 (1985): 213-226.
    .. [4] Newcombe, Robert G. 1998. “Interval Estimation for the Difference
       between Independent Proportions: Comparison of Eleven Methods.”
       Statistics in Medicine 17 (8): 873-90.
       https://doi.org/10.1002/(SICI)1097-0258(19980430)17:8<873::AID-
       SIM779>3.0.CO;2-I.
    .. [5] Newcombe, Robert G., and Markku M. Nurminen. 2011. “In Defence of
       Score Intervals for Proportions and Their Differences.” Communications
       in Statistics - Theory and Methods 40 (7): 1271-82.
       https://doi.org/10.1080/03610920903576580.
    """
    match = _match_elementwise(
        count1,
        nobs1,
        count2,
        nobs2,
        names=["count1", "nobs1", "count2", "nobs2"],
        func="confint_proportions_2indep",
        always=True,
    )
    count1, nobs1, count2, nobs2 = match.arrays
    count1 = _check_complex(count1, "count1")
    nobs1 = _check_complex(nobs1, "nobs1")
    count2 = _check_complex(count2, "count2")
    nobs2 = _check_complex(nobs2, "nobs2")
    alpha = _check_complex(alpha, "alpha")
    if np.any(np.asarray(count1) < 0) or np.any(np.asarray(count2) < 0):
        raise ValueError("count1 and count2 must be non-negative")
    empty1 = np.equal(nobs1, 0)
    empty2 = np.equal(nobs2, 0)
    empty = empty1 | empty2
    # some methods give nan for a pair with an empty sample, which is checked
    # below, but only if another pair has data
    if (
        np.any(np.asarray(nobs1) < 0)
        or np.any(np.asarray(nobs2) < 0)
        or np.any(empty1 & np.not_equal(count1, 0))
        or np.any(empty2 & np.not_equal(count2, 0))
        or _all_of(empty)
    ):
        raise ValueError("nobs1 and nobs2 must be positive")
    # some methods broadcast an array alpha, which is checked below
    alpha_array = isinstance(alpha, (np.ndarray, pd.Series)) and np.size(alpha) > 1
    if not alpha_array:
        alpha = float_like(alpha, "alpha")
        if not (0 < alpha < 1 or alpha == 1):
            raise ValueError(f"alpha must be in the range (0, 1), got {alpha}")
    # NumPy integer counts, such as the sum of a uint8 indicator, overflow or
    # wrap around in the products and negations of the score methods
    count1, nobs1, count2, nobs2 = (
        _to_float(x) for x in (count1, nobs1, count2, nobs2)
    )

    method_default = {
        "diff": "newcomb",
        "ratio": "log-adjusted",
        "odds-ratio": "logit-adjusted",
    }
    # normalize compare name
    if compare.lower() == "or":
        compare = "odds-ratio"
    if method is None:
        if compare not in method_default:
            raise ValueError("compare not recognized")
        method = method_default[compare]

    method = method.lower()
    if method.startswith("agr"):
        method = "agresti-caffo"

    if alpha_array:
        if method in ["newcomb", "newcombe", "score"]:
            # raises the TypeError for an array
            float_like(alpha, "alpha")
        alpha_a = np.asarray(alpha)
        if not np.all((alpha_a > 0) & (alpha_a < 1)):
            raise ValueError(f"alpha must be in the range (0, 1), got {alpha}")
        warnings.warn(
            "An array alpha is deprecated and will raise a TypeError in "
            "statsmodels 0.18. It is broadcast against the counts. Call "
            "confint_proportions_2indep once for each alpha.",
            FutureWarning,
            stacklevel=_stacklevel_outside_statsmodels(),
        )
        alpha = alpha_a
    elif alpha == 1:
        if method == "score":
            raise ValueError(f"alpha must be in the range (0, 1), got {alpha}")
        warnings.warn(
            "alpha equal to 1 is deprecated and will raise a ValueError in "
            "statsmodels 0.18. Both limits are the estimate. Use alpha "
            "strictly between 0 and 1.",
            FutureWarning,
            stacklevel=_stacklevel_outside_statsmodels(),
        )
    if np.any(empty):
        nan_if_empty = {
            "diff": ("wald", "newcomb", "newcombe"),
            "ratio": ("log",),
            "odds-ratio": ("logit",),
        }
        if method not in nan_if_empty.get(compare, ()):
            raise ValueError("nobs1 and nobs2 must be positive")
        warnings.warn(
            "nobs1=0 and nobs2=0 are deprecated and will raise a ValueError in "
            "statsmodels 0.18. The limits of a pair with an empty sample are "
            "nan. Remove empty samples.",
            FutureWarning,
            stacklevel=_stacklevel_outside_statsmodels(),
        )
        # nan arithmetic does not warn
        nobs1 = np.where(empty1, np.nan, nobs1)[()]
        nobs2 = np.where(empty2, np.nan, nobs2)[()]

    p1 = count1 / nobs1
    p2 = count2 / nobs2
    diff = p1 - p2
    addone = 1 if method == "agresti-caffo" else 0

    if compare == "diff":
        if method in ["wald", "agresti-caffo"]:
            count1_, nobs1_ = count1 + addone, nobs1 + 2 * addone
            count2_, nobs2_ = count2 + addone, nobs2 + 2 * addone
            p1_ = count1_ / nobs1_
            p2_ = count2_ / nobs2_
            diff_ = p1_ - p2_
            var = p1_ * (1 - p1_) / nobs1_ + p2_ * (1 - p2_) / nobs2_
            z = stats.norm.isf(alpha / 2)
            d_wald = z * np.sqrt(var)
            low = diff_ - d_wald
            upp = diff_ + d_wald

        elif method.startswith("newcomb"):
            low1, upp1 = proportion_confint(count1, nobs1, method="wilson", alpha=alpha)
            low2, upp2 = proportion_confint(count2, nobs2, method="wilson", alpha=alpha)
            d_low = np.sqrt((p1 - low1) ** 2 + (upp2 - p2) ** 2)
            d_upp = np.sqrt((p2 - low2) ** 2 + (upp1 - p1) ** 2)
            low = diff - d_low
            upp = diff + d_upp

        elif method == "score":
            low, upp = _score_confint_inversion(
                count1,
                nobs1,
                count2,
                nobs2,
                compare=compare,
                alpha=alpha,
                correction=correction,
            )

        else:
            raise ValueError("method not recognized")

    elif compare == "ratio":
        # ratio = p1 / p2
        if method in ["log", "log-adjusted"]:
            addhalf = 0.5 if method == "log-adjusted" else 0
            count1_, nobs1_ = count1 + addhalf, nobs1 + addhalf
            count2_, nobs2_ = count2 + addhalf, nobs2 + addhalf
            p1_ = count1_ / nobs1_
            p2_ = count2_ / nobs2_
            ratio_ = p1_ / p2_
            var = (1 / count1_) - 1 / nobs1_ + 1 / count2_ - 1 / nobs2_
            z = stats.norm.isf(alpha / 2)
            d_log = z * np.sqrt(var)
            low = np.exp(np.log(ratio_) - d_log)
            upp = np.exp(np.log(ratio_) + d_log)

        elif method == "score":
            if count1 == nobs1 or count2 == nobs2:
                # The closed form of Koopman/Nam picks the wrong roots of the
                # cubic, or complex ones, if a count is equal to nobs.
                low, upp = _score_confint_inversion_ratio(
                    count1, nobs1, count2, nobs2, alpha=alpha, correction=correction
                )
            else:
                res = _confint_riskratio_koopman(
                    count1, nobs1, count2, nobs2, alpha=alpha, correction=correction
                )
                low, upp = res.confint

        else:
            raise ValueError("method not recognized")

    elif compare == "odds-ratio":
        # odds_ratio = p1 / (1 - p1) / p2 * (1 - p2)
        if method in ["logit", "logit-adjusted", "logit-smoothed"]:
            c1, n1, c2, n2 = map(np.asarray, (count1, nobs1, count2, nobs2))
            not_finite = (c1 == 0) | (c1 == n1) | (c2 == 0) | (c2 == n2)
            if method == "logit" and _all_of(not_finite):
                raise ValueError(
                    'method "logit" needs counts strictly between 0 and nobs. The '
                    "log odds ratio or its variance is not finite if a count is 0 "
                    'or equal to nobs. Use method "logit-adjusted" instead.'
                )
            if method == "logit" and np.any(not_finite & ~empty):
                warnings.warn(
                    'A count of 0 or equal to nobs with method "logit" is '
                    "deprecated and will raise a ValueError in statsmodels "
                    "0.18. The limits of these elements are 0, inf or nan. Use "
                    'method "logit-adjusted" instead.',
                    FutureWarning,
                    stacklevel=_stacklevel_outside_statsmodels(),
                )
            if method == "logit-smoothed" and np.any(
                ((c1 == 0) & (c2 == 0)) | ((c1 == n1) & (c2 == n2))
            ):
                raise ValueError(
                    'method "logit-smoothed" needs counts that are not both 0 and '
                    "not both equal to nobs. The smoothing adds nothing to the "
                    "empty cells then, and the log odds ratio is not finite. Use "
                    'method "logit-adjusted" instead.'
                )
            if method == "logit-smoothed":
                adjusted = _shrink_prob(
                    count1, nobs1, count2, nobs2, shrink_factor=2
                )[0]
                count1_, nobs1_, count2_, nobs2_ = adjusted

            else:
                addhalf = 0.5 if method == "logit-adjusted" else 0
                count1_, nobs1_ = count1 + addhalf, nobs1 + 2 * addhalf
                count2_, nobs2_ = count2 + addhalf, nobs2 + 2 * addhalf
            p1_ = count1_ / nobs1_
            p2_ = count2_ / nobs2_
            # only method "logit" can have zero or full cells here
            errstate = (
                {"divide": "ignore", "invalid": "ignore"}
                if method == "logit" and np.any(not_finite)
                else {}
            )
            with np.errstate(**errstate):
                odds_ratio_ = p1_ / (1 - p1_) / p2_ * (1 - p2_)
                var = (
                    1 / count1_
                    + 1 / (nobs1_ - count1_)
                    + 1 / count2_
                    + 1 / (nobs2_ - count2_)
                )
                z = stats.norm.isf(alpha / 2)
                d_log = z * np.sqrt(var)
                low = np.exp(np.log(odds_ratio_) - d_log)
                upp = np.exp(np.log(odds_ratio_) + d_log)

        elif method == "score":
            if count1 in (0, nobs1) or count2 in (0, nobs2):
                # The estimate is 0, inf or not defined, and a limit is 0 or
                # inf. The logit interval gives no starting values.
                low, upp = _score_confint_inversion_ratio(
                    count1,
                    nobs1,
                    count2,
                    nobs2,
                    alpha=alpha,
                    correction=correction,
                    compare="odds-ratio",
                )
            else:
                low, upp = _score_confint_inversion(
                    count1,
                    nobs1,
                    count2,
                    nobs2,
                    compare=compare,
                    alpha=alpha,
                    correction=correction,
                )

        else:
            raise ValueError("method not recognized")

    else:
        raise ValueError("compare not recognized")

    return _wrap_results(match, (low, upp))


def confint_proportions_paired(table, method="newcomb", alpha=0.05):
    """
    Confidence interval for the difference of two paired proportions

    This assumes that each of ``n`` units is classified twice as success or
    failure, for example before and after a treatment, or by two raters, so
    that the two proportions are correlated. The confidence interval is for
    the difference ``p1 - p2`` of the two marginal proportions.

    Parameters
    ----------
    table : array_like
        2x2 contingency table of counts, ``[[n11, n12], [n21, n22]]``. Rows
        correspond to the first classification and columns to the second,
        with success in the first row and first column. ``n12`` and ``n21``
        are the discordant counts. The first marginal proportion is
        ``p1 = (n11 + n12) / n`` and the second is ``p2 = (n11 + n21) / n``,
        where ``n`` is the total count.
    method : {"newcomb", "newcombe", "wald"}, optional
        Method for computing the confidence interval.

        - "newcomb" : Newcombe's method 10, which combines the Wilson score
          intervals of the two marginal proportions with a correction for the
          correlation between them. This is the default. The spelling
          "newcombe" is accepted as an alias; "newcomb" matches the method
          name in :func:`confint_proportions_2indep`.
        - "wald" : simple asymptotic (Wald) interval without continuity
          correction, Newcombe's method 1. It degenerates to a zero-width
          interval when there are no discordant pairs.

    alpha : float, optional
        Significance level for the confidence interval, default is 0.05.
        The nominal coverage probability is 1 - alpha.

    Returns
    -------
    low : float
        Lower confidence limit for ``p1 - p2``.
    upp : float
        Upper confidence limit for ``p1 - p2``.

    See Also
    --------
    confint_proportions_2indep : Confidence interval for two independent
        proportions.
    statsmodels.stats.contingency_tables.mcnemar : Hypothesis test for
        marginal homogeneity of paired binary data.

    Notes
    -----
    Newcombe's method 10 is the paired analogue of the hybrid score interval
    recommended for independent proportions in [1]_. Let ``(l1, u1)`` and
    ``(l2, u2)`` be the Wilson score limits of ``p1`` and ``p2``, and let
    ``phi`` be the corrected phi coefficient of the table, which is zero if
    any marginal count is zero. The limits are

    ``p1 - p2 - sqrt((p1 - l1)**2 - 2 * phi * (p1 - l1) * (u2 - p2) + (u2 - p2)**2)``

    and

    ``p1 - p2 + sqrt((u1 - p1)**2 - 2 * phi * (u1 - p1) * (p2 - l2) + (p2 - l2)**2)``.

    The interval always lies within ``[-1, 1]`` and has positive width even
    when all pairs are concordant. The Wald interval is not bounded.

    .. versionchanged:: 0.16.0

       Complex ``alpha`` with a nonzero imaginary part is deprecated and gives a
       ``FutureWarning``. It will raise a ``TypeError`` after statsmodels 0.18 is
       released.

    References
    ----------
    .. [1] Newcombe, Robert G. 1998. "Improved Confidence Intervals for the
       Difference between Binomial Proportions Based on Paired Data."
       Statistics in Medicine 17 (22): 2635-50.
       https://doi.org/10.1002/(SICI)1097-0258(19981130)17:22<2635::AID-
       SIM954>3.0.CO;2-C.

    Examples
    --------
    Of 37 patients, 15 respond to treatment A and 12 to treatment B, with 10
    responding to both.

    >>> from statsmodels.stats.proportion import confint_proportions_paired
    >>> table = [[10, 5], [2, 20]]
    >>> confint_proportions_paired(table)
    (-0.0643926050711..., 0.2211160178958...)
    >>> confint_proportions_paired(table, method="wald")
    (-0.0566130751996..., 0.2187752373618...)
    """
    alpha = _check_complex(alpha, "alpha")
    method = string_like(method, "method", options=("newcomb", "newcombe", "wald"))
    alpha = float_like(alpha, "alpha")
    if not 0 < alpha < 1:
        raise ValueError(f"alpha must be in the range (0, 1), got {alpha}")
    table = array_like(table, "table", shape=(2, 2))
    if not np.all(np.isfinite(table)):
        raise ValueError("table counts must be finite")
    if np.any(table < 0):
        raise ValueError("table counts must be non-negative")
    n11, n12, n21, n22 = table.ravel()
    nobs = table.sum()
    if nobs <= 0:
        raise ValueError("table must contain at least one observation")

    p1 = (n11 + n12) / nobs
    p2 = (n11 + n21) / nobs
    diff = p1 - p2

    if method == "wald":
        z = stats.norm.isf(alpha / 2)
        half_width = z * np.sqrt(n12 + n21 - (n12 - n21) ** 2 / nobs) / nobs
        low = diff - half_width
        upp = diff + half_width

    else:
        l1, u1 = proportion_confint(n11 + n12, nobs, alpha=alpha, method="wilson")
        l2, u2 = proportion_confint(n11 + n21, nobs, alpha=alpha, method="wilson")

        # phi coefficient with Newcombe's n / 2 adjustment of a positive
        # covariance term; the marginal product is zero when a marginal
        # proportion is 0 or 1, in which case the correlation is undefined
        # and Newcombe sets phi to zero.
        marg_prod = (n11 + n12) * (n21 + n22) * (n11 + n21) * (n12 + n22)
        if marg_prod == 0:
            phi = 0.0
        else:
            cov = n11 * n22 - n12 * n21
            if cov > 0:
                cov = max(cov - nobs / 2, 0.0)
            phi = cov / np.sqrt(marg_prod)

        dl = p1 - l1
        du = u2 - p2
        low = diff - np.sqrt(dl**2 - 2 * phi * dl * du + du**2)
        dl = u1 - p1
        du = p2 - l2
        upp = diff + np.sqrt(dl**2 - 2 * phi * dl * du + du**2)

    return float(low), float(upp)


def _shrink_prob(count1, nobs1, count2, nobs2, shrink_factor=2):
    """
    Shrink observed counts towards independence

    Helper function for 'logit-smoothed' inference for the odds-ratio of two
    independent proportions.

    Parameters
    ----------
    count1, nobs1 : float or int
        count and sample size for first sample
    count2, nobs2 : float or int
        count and sample size for the second sample
    shrink_factor : float, optional
        This corresponds to the number of observations that are added in total
        proportional to the probabilities under independence.

    Returns
    -------
    count1_corr, nobs1_corr, count2_corr, nobs2_corr : float
        corrected counts, i.e., original counts plus correction term
    prob_indep : ndarray
        TODO/Warning : this will change most likely
        probabilities under independence
    """
    vectorized = any(np.size(i) > 1 for i in [count1, nobs1, count2, nobs2])
    if vectorized:
        raise ValueError("function is not vectorized")
    nobs_col = np.array([count1 + count2, nobs1 - count1 + nobs2 - count2])
    nobs_row = np.array([nobs1, nobs2])
    nobs = nobs1 + nobs2
    prob_indep = (nobs_col * nobs_row[:, None]) / nobs**2
    corr = shrink_factor * prob_indep
    return (
        count1 + corr[0, 0],
        nobs1 + corr[0].sum(),
        count2 + corr[1, 0],
        nobs2 + corr[1].sum(),
    ), prob_indep


@dataclass(frozen=True, slots=True)
class ScoreTestProportionsResult(LimitedIterationMixin[float]):
    """
    Result of :func:`score_test_proportions_2indep`.

    Parameters
    ----------
    statistic : float
        Test statistic, asymptotically normal distributed N(0, 1).
    pvalue : float
        p-value based on the normal distribution.
    compare : {"diff", "ratio", "odds-ratio"}
        Which comparison of the two proportions the test is for.
    method : str
        Method used to compute the test, always ``"score"``.
    variance : float
        Estimated variance of the test statistic under the null hypothesis.
    alternative : {'two-sided', 'smaller', 'larger'}
        The alternative hypothesis used for the test.
    prop1_null : float
        Constrained estimate of the first proportion under the null
        hypothesis.
    prop2_null : float
        Constrained estimate of the second proportion under the null
        hypothesis.

    Notes
    -----
    Unpacks as ``statistic, pvalue = result``. Other values are only
    accessible using attributes.
    """

    _iter_fields: ClassVar[tuple[str, ...]] = ("statistic", "pvalue")

    statistic: float
    pvalue: float
    compare: str
    method: str
    variance: float
    alternative: str
    prop1_null: float
    prop2_null: float


@_returns_python_scalars
def score_test_proportions_2indep(
    count1,
    nobs1,
    count2,
    nobs2,
    value=None,
    compare="diff",
    alternative="two-sided",
    correction=True,
    return_results=True,
):
    """
    Score test for two independent proportions

    This uses the constrained estimate of the proportions to compute
    the variance under the Null hypothesis.

    .. versionchanged:: 0.16.0

       NumPy integer and boolean counts and sample sizes are converted to double. The
       products of int8 and boolean counts overflowed and gave a wrong statistic.

       pandas inputs are matched by label, see :ref:`labelled_inputs`. They used to be
       aligned by label, with nan for labels that only some of them have and the labels
       sorted if they are in another order. A Series next to a DataFrame is paired with
       its columns, as NumPy pairs a 1-d array with the last axis. This used to give nan
       for some of the arguments.

       Complex ``count1``, ``nobs1``, ``count2``, ``nobs2`` and ``value`` with a nonzero
       imaginary part are deprecated and give a ``FutureWarning``. They will raise a
       ``TypeError`` after statsmodels 0.18 is released.

    Parameters
    ----------
    count1, nobs1 : int
        count and sample size for first sample
    count2, nobs2 : int
        count and sample size for the second sample
    value : float, optional
        diff, ratio or odds-ratio under the null hypothesis. If value is None,
        then equality of proportions under the Null is assumed,
        i.e., value=0 for 'diff' or value=1 for either rate or odds-ratio.
    compare : {"diff", "ratio", "odds-ratio", "or"}, optional
        If compare is diff, then the confidence interval is for diff = p1 - p2.
        If compare is ratio, then the confidence interval is for the risk ratio
        defined by ratio = p1 / p2.
        If compare is odds-ratio, then the confidence interval is for the
        odds-ratio defined by or = p1 / (1 - p1) / (p2 / (1 - p2). "or" is
        an alias of "odds-ratio".
    alternative : {'two-sided', 'smaller', 'larger'}, optional
        alternative hypothesis, which can be two-sided or either one of the
        one-sided tests.
    correction : bool, optional
        If correction is True (default), then the Miettinen and Nurminen
        small sample correction to the variance nobs / (nobs - 1) is used.
    return_results : bool, optional
        If true, then a results instance with extra information is returned,
        otherwise a tuple with statistic and pvalue is returned.

    Returns
    -------
    ScoreTestProportionsResult or tuple
        If return_results is True (default), then a
        :class:`ScoreTestProportionsResult` result object is returned.
        If return_results is False, then only a plain ``(statistic,
        pvalue)`` tuple is returned.

    Notes
    -----
    Status: experimental, the type or extra information in the return might
    change.
    """
    match = _match_elementwise(
        count1,
        nobs1,
        count2,
        nobs2,
        names=["count1", "nobs1", "count2", "nobs2"],
        func="score_test_proportions_2indep",
        always=True,
    )
    count1, nobs1, count2, nobs2 = match.arrays
    count1 = _check_complex(count1, "count1")
    nobs1 = _check_complex(nobs1, "nobs1")
    count2 = _check_complex(count2, "count2")
    nobs2 = _check_complex(nobs2, "nobs2")
    value = _check_complex(value, "value")
    compare = string_like(
        compare, "compare", options=("diff", "ratio", "or", "odds-ratio"), lower=False
    )

    value_default = 0 if compare == "diff" else 1
    if value is None:
        value = value_default

    # NumPy integer counts overflow in the products below
    count1, nobs1, count2, nobs2 = (
        _to_float(x) for x in (count1, nobs1, count2, nobs2)
    )
    nobs = nobs1 + nobs2
    count = count1 + count2
    p1 = count1 / nobs1
    p2 = count2 / nobs2
    if value == value_default:
        # use pooled estimator if equality test
        # shortcut, but required for odds ratio
        prop0 = prop1 = count / nobs
    # this uses index 0 from Miettinen Nurminned 1985
    count0, nobs0 = count2, nobs2
    p0 = p2

    if compare == "diff":
        diff = value  # hypothesis value

        if diff != 0:
            tmp3 = nobs
            tmp2 = (nobs1 + 2 * nobs0) * diff - nobs - count
            tmp1 = (nobs0 * diff - nobs - 2 * count0) * diff + count
            tmp0 = count0 * diff * (1 - diff)
            q = (
                (tmp2 / (3 * tmp3)) ** 3
                - tmp1 * tmp2 / (6 * tmp3**2)
                + tmp0 / (2 * tmp3)
            )
            # np.sign(q) is 0 for q == 0, which happens for symmetric tables
            p = np.copysign(1.0, q) * np.sqrt(
                (tmp2 / (3 * tmp3)) ** 2 - tmp1 / (3 * tmp3)
            )
            # rounding can put q / p**3 outside of [-1, 1] if the cubic has
            # a double root, for some tables with a count of 0 or nobs
            a = (np.pi + np.arccos(np.clip(q / p**3, -1, 1))) / 3

            prop0 = 2 * p * np.cos(a) - tmp2 / (3 * tmp3)
            prop1 = prop0 + diff

        var = prop1 * (1 - prop1) / nobs1 + prop0 * (1 - prop0) / nobs0
        if correction:
            var *= nobs / (nobs - 1)

        diff_stat = p1 - p0 - diff

    elif compare == "ratio":
        # risk ratio
        ratio = value

        if ratio != 1:
            a = nobs * ratio
            b = -(nobs1 * ratio + count1 + nobs0 + count0 * ratio)
            c = count
            prop0 = (-b - np.sqrt(b**2 - 4 * a * c)) / (2 * a)
            prop1 = prop0 * ratio

        var = prop1 * (1 - prop1) / nobs1 + ratio**2 * prop0 * (1 - prop0) / nobs0
        if correction:
            var *= nobs / (nobs - 1)

        # NCSS looks incorrect for var, but it is what should be reported
        # diff_stat = (p1 / p0 - ratio)   # NCSS/PASS
        diff_stat = p1 - ratio * p0  # Miettinen Nurminen

    else:  # "or" or "odds-ratio"
        # odds ratio
        oratio = value

        if oratio != 1:
            # Note the constraint estimator does not handle odds-ratio = 1
            a = nobs0 * (oratio - 1)
            b = nobs1 * oratio + nobs0 - count * (oratio - 1)
            c = -count
            prop0 = (-b + np.sqrt(b**2 - 4 * a * c)) / (2 * a)
            prop1 = prop0 * oratio / (1 + prop0 * (oratio - 1))

        # try to avoid 0 and 1 proportions,
        # those raise Zero Division Runtime Warnings
        eps = 1e-10
        prop0 = np.clip(prop0, eps, 1 - eps)
        prop1 = np.clip(prop1, eps, 1 - eps)

        var = 1 / (prop1 * (1 - prop1) * nobs1) + 1 / (prop0 * (1 - prop0) * nobs0)
        if correction:
            var *= nobs / (nobs - 1)

        diff_stat = (p1 - prop1) / (prop1 * (1 - prop1)) - (p0 - prop0) / (
            prop0 * (1 - prop0)
        )

    statistic, pvalue = _zstat_generic2(
        diff_stat, np.sqrt(var), alternative=alternative
    )
    statistic, pvalue, var, prop1, prop0 = _wrap_results(
        match, (statistic, pvalue, var, prop1, prop0)
    )

    if return_results:
        res = ScoreTestProportionsResult(
            statistic=statistic,
            pvalue=pvalue,
            compare=compare,
            method="score",
            variance=var,
            alternative=alternative,
            prop1_null=prop1,
            prop2_null=prop0,
        )
        return res
    else:
        return statistic, pvalue


@dataclass(frozen=True, slots=True)
class Proportions2indepTestResult(LimitedIterationMixin[float]):
    """
    Result of :func:`test_proportions_2indep`.

    Parameters
    ----------
    statistic : float
        Test statistic, asymptotically normal distributed N(0, 1).
    pvalue : float
        p-value based on the normal distribution.
    compare : {"diff", "ratio", "odds-ratio"}
        Which comparison of the two proportions the test is for.
    method : str
        Method used to compute the test.
    diff : float
        Observed difference, ``prop1 - prop2``.
    ratio : float
        Observed risk ratio, ``prop1 / prop2``.
    odds_ratio : float
        Observed odds ratio.
    variance : float
        Estimated variance of the test statistic under the null hypothesis.
    alternative : {'two-sided', 'smaller', 'larger'}
        The alternative hypothesis used for the test.
    value : float
        Value of the difference, risk ratio or odds ratio under the null
        hypothesis.
    prop1_null : float or None, optional
        Constrained estimate of the first proportion under the null
        hypothesis. Only set if ``method="score"``, otherwise None.
    prop2_null : float or None, optional
        Constrained estimate of the second proportion under the null
        hypothesis. Only set if ``method="score"``, otherwise None.

    Notes
    -----
    Unpacks as ``statistic, pvalue = result``. Other values are only
    accessible using attributes.
    """

    _iter_fields: ClassVar[tuple[str, ...]] = ("statistic", "pvalue")

    statistic: float
    pvalue: float
    compare: str
    method: str
    diff: float
    ratio: float
    odds_ratio: float
    variance: float
    alternative: str
    value: float
    prop1_null: float | None = None
    prop2_null: float | None = None


@_returns_python_scalars
def test_proportions_2indep(
    count1,
    nobs1,
    count2,
    nobs2,
    value=None,
    method=None,
    compare="diff",
    alternative="two-sided",
    correction=True,
    return_results=True,
):
    """
    Hypothesis test for comparing two independent proportions

    This assumes that we have two independent binomial samples.

    The Null and alternative hypothesis are

    for compare = 'diff'

    - H0: prop1 - prop2 - value = 0
    - H1: prop1 - prop2 - value != 0  if alternative = 'two-sided'
    - H1: prop1 - prop2 - value > 0   if alternative = 'larger'
    - H1: prop1 - prop2 - value < 0   if alternative = 'smaller'

    for compare = 'ratio'

    - H0: prop1 / prop2 - value = 0
    - H1: prop1 / prop2 - value != 0  if alternative = 'two-sided'
    - H1: prop1 / prop2 - value > 0   if alternative = 'larger'
    - H1: prop1 / prop2 - value < 0   if alternative = 'smaller'

    for compare = 'odds-ratio'

    - H0: or - value = 0
    - H1: or - value != 0  if alternative = 'two-sided'
    - H1: or - value > 0   if alternative = 'larger'
    - H1: or - value < 0   if alternative = 'smaller'

    where odds-ratio or = prop1 / (1 - prop1) / (prop2 / (1 - prop2))

    .. versionchanged:: 0.16.0

       NumPy integer and boolean counts and sample sizes are converted to double. The
       score methods gave wrong results for int8 and boolean counts, and the
       ``"logit-smoothed"`` method also for uint8 and int16 counts. NumPy half
       precision counts and sample sizes are also converted, which changes the
       results of some methods slightly.

       Complex ``count1``, ``nobs1``, ``count2``, ``nobs2`` and ``value`` with a nonzero
       imaginary part are deprecated and give a ``FutureWarning``. They will raise a
       ``TypeError`` after statsmodels 0.18 is released.

    Parameters
    ----------
    count1 : int
        Count for first sample.
    nobs1 : int
        Sample size for first sample.
    count2 : int
        Count for the second sample.
    nobs2 : int
        Sample size for the second sample.
    value : float, optional
        Value of the difference, risk ratio or odds ratio of 2 independent
        proportions under the null hypothesis.
        Default is equal proportions, 0 for diff and 1 for risk-ratio and for
        odds-ratio.
    method : str, optional
        Method for computing the hypothesis test. If method is None, then a
        default method is used. The default might change as more methods are
        added.

        diff:

        - 'wald',
        - 'agresti-caffo'
        - 'score' if correction is True, then this uses the degrees of freedom
           correction ``nobs / (nobs - 1)`` as in Miettinen Nurminen 1985

        ratio:

        - 'log': wald test using log transformation
        - 'log-adjusted': wald test using log transformation,
           adds 0.5 to counts
        - 'score': if correction is True, then this uses the degrees of freedom
           correction ``nobs / (nobs - 1)`` as in Miettinen Nurminen 1985

        odds-ratio:

        - 'logit': wald test using logit transformation
        - 'logit-adjusted': wald test using logit transformation,
           adds 0.5 to counts
        - 'logit-smoothed': wald test using logit transformation, biases
           cell counts towards independence by adding two observations in
           total.
        - 'score' if correction is True, then this uses the degrees of freedom
           correction ``nobs / (nobs - 1)`` as in Miettinen Nurminen 1985

    compare : {'diff', 'ratio', 'odds-ratio'}, optional
        If compare is `diff`, then the hypothesis test is for the risk
        difference diff = p1 - p2.
        If compare is `ratio`, then the hypothesis test is for the
        risk ratio defined by ratio = p1 / p2.
        If compare is `odds-ratio`, then the hypothesis test is for the
        odds-ratio defined by or = p1 / (1 - p1) / (p2 / (1 - p2)
    alternative : {'two-sided', 'smaller', 'larger'}, optional
        alternative hypothesis, which can be two-sided or either one of the
        one-sided tests.
    correction : bool, optional
        If correction is True (default), then the Miettinen and Nurminen
        small sample correction to the variance nobs / (nobs - 1) is used.
        Applies only if method='score'.
    return_results : bool, optional
        If true, then a results instance with extra information is returned,
        otherwise a tuple with statistic and pvalue is returned.

    Returns
    -------
    Proportions2indepTestResult or tuple
        If return_results is True (default), then a
        :class:`Proportions2indepTestResult` result object is returned.
        If return_results is False, then only a plain ``(statistic,
        pvalue)`` tuple is returned.

    See Also
    --------
    tost_proportions_2indep
    confint_proportions_2indep

    Notes
    -----
    Status: experimental, API and defaults might still change.
        More ``methods`` will be added.

    The current default methods are

    - 'diff': 'agresti-caffo',
    - 'ratio': 'log-adjusted',
    - 'odds-ratio': 'logit-adjusted'
    """
    match = _match_elementwise(
        count1,
        nobs1,
        count2,
        nobs2,
        value,
        names=["count1", "nobs1", "count2", "nobs2", "value"],
        func="test_proportions_2indep",
    )
    count1, nobs1, count2, nobs2, value = match.arrays
    value = _check_complex(value, "value")
    method_default = {
        "diff": "agresti-caffo",
        "ratio": "log-adjusted",
        "odds-ratio": "logit-adjusted",
    }
    # normalize compare name
    if compare.lower() == "or":
        compare = "odds-ratio"
    if method is None:
        if compare not in method_default:
            raise ValueError(f'compare "{compare}" not recognized')
        method = method_default[compare]

    method = method.lower()
    if method.startswith("agr"):
        method = "agresti-caffo"

    if value is None:
        value = 0 if compare == "diff" else 1

    # integer counts overflow in the products of the score and smoothed methods
    count1, nobs1, count2, nobs2 = (
        array_like(x, name, dtype=np.floating, allow_complex=False, mindim=0)
        for x, name in (
            (count1, "count1"),
            (nobs1, "nobs1"),
            (count2, "count2"),
            (nobs2, "nobs2"),
        )
    )

    p1 = count1 / nobs1
    p2 = count2 / nobs2
    diff = p1 - p2
    # The estimates are inf (or nan) if a count is 0 or equal to nobs
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = p1 / p2
        odds_ratio = p1 / (1 - p1) / p2 * (1 - p2)
    res = None

    if compare == "diff":
        if method in ["wald", "agresti-caffo"]:
            addone = 1 if method == "agresti-caffo" else 0
            count1_, nobs1_ = count1 + addone, nobs1 + 2 * addone
            count2_, nobs2_ = count2 + addone, nobs2 + 2 * addone
            p1_ = count1_ / nobs1_
            p2_ = count2_ / nobs2_
            diff_stat = p1_ - p2_ - value
            var = p1_ * (1 - p1_) / nobs1_ + p2_ * (1 - p2_) / nobs2_
            statistic = diff_stat / np.sqrt(var)
            distr = "normal"

        elif method.startswith("newcomb"):
            msg = "newcomb not available for hypothesis test"
            raise NotImplementedError(msg)

        elif method == "score":
            # Note score part is the same call for all compare
            res = score_test_proportions_2indep(
                count1,
                nobs1,
                count2,
                nobs2,
                value=value,
                compare=compare,
                alternative=alternative,
                correction=correction,
                return_results=return_results,
            )
            if return_results is False:
                statistic, pvalue = res[:2]
            distr = "normal"
            # TODO/Note score_test_proportion_2samp returns statistic  and
            #     not diff_stat
            diff_stat = None
        else:
            raise ValueError("method not recognized")

    elif compare == "ratio":
        if method in ["log", "log-adjusted"]:
            addhalf = 0.5 if method == "log-adjusted" else 0
            count1_, nobs1_ = count1 + addhalf, nobs1 + addhalf
            count2_, nobs2_ = count2 + addhalf, nobs2 + addhalf
            p1_ = count1_ / nobs1_
            p2_ = count2_ / nobs2_
            ratio_ = p1_ / p2_
            var = (1 / count1_) - 1 / nobs1_ + 1 / count2_ - 1 / nobs2_
            diff_stat = np.log(ratio_) - np.log(value)
            statistic = diff_stat / np.sqrt(var)
            distr = "normal"

        elif method == "score":
            res = score_test_proportions_2indep(
                count1,
                nobs1,
                count2,
                nobs2,
                value=value,
                compare=compare,
                alternative=alternative,
                correction=correction,
                return_results=return_results,
            )
            if return_results is False:
                statistic, pvalue = res[:2]
            distr = "normal"
            diff_stat = None

        else:
            raise ValueError("method not recognized")

    elif compare == "odds-ratio":

        if method in ["logit", "logit-adjusted", "logit-smoothed"]:
            if method == "logit-smoothed":
                adjusted = _shrink_prob(
                    count1, nobs1, count2, nobs2, shrink_factor=2
                )[0]
                count1_, nobs1_, count2_, nobs2_ = adjusted

            else:
                addhalf = 0.5 if method == "logit-adjusted" else 0
                count1_, nobs1_ = count1 + addhalf, nobs1 + 2 * addhalf
                count2_, nobs2_ = count2 + addhalf, nobs2 + 2 * addhalf
            p1_ = count1_ / nobs1_
            p2_ = count2_ / nobs2_
            odds_ratio_ = p1_ / (1 - p1_) / p2_ * (1 - p2_)
            var = (
                1 / count1_
                + 1 / (nobs1_ - count1_)
                + 1 / count2_
                + 1 / (nobs2_ - count2_)
            )

            diff_stat = np.log(odds_ratio_) - np.log(value)
            statistic = diff_stat / np.sqrt(var)
            distr = "normal"

        elif method == "score":
            res = score_test_proportions_2indep(
                count1,
                nobs1,
                count2,
                nobs2,
                value=value,
                compare=compare,
                alternative=alternative,
                correction=correction,
                return_results=return_results,
            )
            if return_results is False:
                statistic, pvalue = res[:2]
            distr = "normal"
            diff_stat = None
        else:
            raise ValueError(f'method "{method}" not recognized')

    else:
        raise ValueError(f'compare "{compare}" not recognized')

    if distr == "normal" and diff_stat is not None:
        statistic, pvalue = _zstat_generic2(
            diff_stat, np.sqrt(var), alternative=alternative
        )

    if return_results:
        if res is None:
            res = Proportions2indepTestResult(
                statistic=statistic,
                pvalue=pvalue,
                compare=compare,
                method=method,
                diff=diff,
                ratio=ratio,
                odds_ratio=odds_ratio,
                variance=var,
                alternative=alternative,
                value=value,
            )
        else:
            # we already have a return result from score test;
            # rebuild with the missing attributes added
            res = Proportions2indepTestResult(
                statistic=res.statistic,
                pvalue=res.pvalue,
                compare=res.compare,
                method=res.method,
                diff=diff,
                ratio=ratio,
                odds_ratio=odds_ratio,
                variance=res.variance,
                alternative=res.alternative,
                value=value,
                prop1_null=res.prop1_null,
                prop2_null=res.prop2_null,
            )
        fields = ["statistic", "pvalue", "diff", "ratio", "odds_ratio", "variance"]
        if res.prop1_null is not None:
            fields += ["prop1_null", "prop2_null"]
        return _wrap_results(match, res, fields)
    else:
        return _wrap_results(match, (statistic, pvalue))


@dataclass(frozen=True, slots=True)
class TostProportionsResult(LimitedIterationMixin[float]):
    """
    Result of :func:`tost_proportions_2indep`.

    Parameters
    ----------
    statistic : float
        Test statistic of the one-sided test that has the larger pvalue.
    pvalue : float
        p-value of the equivalence test given by the larger pvalue of the
        two one-sided tests.
    compare : {"diff", "ratio", "odds-ratio"}
        Which comparison of the two proportions the test is for.
    method : str
        Method used to compute the underlying one-sided tests.
    results_larger : Proportions2indepTestResult
        Results instance for the one-sided test at the lower equivalence
        margin.
    results_smaller : Proportions2indepTestResult
        Results instance for the one-sided test at the upper equivalence
        margin.
    title : str
        Descriptive title of the equivalence test.

    Notes
    -----
    Unpacks as ``statistic, pvalue = result``. Other values are only
    accessible using attributes.
    """

    _iter_fields: ClassVar[tuple[str, ...]] = ("statistic", "pvalue")

    statistic: float
    pvalue: float
    compare: str
    method: str
    results_larger: Proportions2indepTestResult
    results_smaller: Proportions2indepTestResult
    title: str


def tost_proportions_2indep(
    count1, nobs1, count2, nobs2, low, upp, method=None, compare="diff", correction=True
):
    """
    Equivalence test based on two one-sided `test_proportions_2indep`

    This assumes that we have two independent binomial samples.

    The Null and alternative hypothesis for equivalence testing are

    for compare = 'diff'

    - H0: prop1 - prop2 <= low or upp <= prop1 - prop2
    - H1: low < prop1 - prop2 < upp

    for compare = 'ratio'

    - H0: prop1 / prop2 <= low or upp <= prop1 / prop2
    - H1: low < prop1 / prop2 < upp


    for compare = 'odds-ratio'

    - H0: or <= low or upp <= or
    - H1: low < or < upp

    where odds-ratio or = prop1 / (1 - prop1) / (prop2 / (1 - prop2))

    Parameters
    ----------
    count1, nobs1 : int
        count and sample size for first sample
    count2, nobs2 : int
        count and sample size for the second sample
    low, upp : float
        equivalence margin for diff, risk ratio or odds ratio
    method : str, optional
        method for computing the hypothesis test. If method is None, then a
        default method is used. The default might change as more methods are
        added.

        diff:
         - 'wald',
         - 'agresti-caffo'
         - 'score' if correction is True, then this uses the degrees of freedom
           correction ``nobs / (nobs - 1)`` as in Miettinen Nurminen 1985.

        ratio:
         - 'log': wald test using log transformation
         - 'log-adjusted': wald test using log transformation,
            adds 0.5 to counts
         - 'score' if correction is True, then this uses the degrees of freedom
           correction ``nobs / (nobs - 1)`` as in Miettinen Nurminen 1985.

        odds-ratio:
         - 'logit': wald test using logit transformation
         - 'logit-adjusted': : wald test using logit transformation,
            adds 0.5 to counts
         - 'logit-smoothed': : wald test using logit transformation, biases
            cell counts towards independence by adding two observations in
            total.
         - 'score' if correction is True, then this uses the degrees of freedom
            correction ``nobs / (nobs - 1)`` as in Miettinen Nurminen 1985

    compare : str in ['diff', 'ratio', 'odds-ratio'], optional
        If compare is `diff`, then the hypothesis test is for
        diff = p1 - p2.
        If compare is `ratio`, then the hypothesis test is for the
        risk ratio defined by ratio = p1 / p2.
        If compare is `odds-ratio`, then the hypothesis test is for the
        odds-ratio defined by or = p1 / (1 - p1) / (p2 / (1 - p2).
    correction : bool, optional
        If correction is True (default), then the Miettinen and Nurminen
        small sample correction to the variance nobs / (nobs - 1) is used.
        Applies only if method='score'.

    Returns
    -------
    TostProportionsResult
        See :class:`TostProportionsResult` for a description of the
        attributes.

    See Also
    --------
    test_proportions_2indep
    confint_proportions_2indep

    Notes
    -----
    Status: experimental, API and defaults might still change.

    The TOST equivalence test delegates to `test_proportions_2indep` and has
    the same method and comparison options.

    .. versionchanged:: 0.16.0

       Complex ``count1``, ``nobs1``, ``count2``, ``nobs2``, ``low`` and ``upp`` with a
       nonzero imaginary part are deprecated and give a ``FutureWarning``. They will
       raise a ``TypeError`` after statsmodels 0.18 is released.
    """
    match = _match_elementwise(
        count1,
        nobs1,
        count2,
        nobs2,
        low,
        upp,
        names=["count1", "nobs1", "count2", "nobs2", "low", "upp"],
        func="tost_proportions_2indep",
    )
    count1, nobs1, count2, nobs2, low, upp = match.arrays
    low = _check_complex(low, "low")
    upp = _check_complex(upp, "upp")

    # the inputs are paired already, so that test_proportions_2indep does not
    # pair them again or warn
    with _inputs_paired(not match.matched):
        tt1 = test_proportions_2indep(
            count1,
            nobs1,
            count2,
            nobs2,
            value=low,
            method=method,
            compare=compare,
            alternative="larger",
            correction=correction,
            return_results=True,
        )
        tt2 = test_proportions_2indep(
            count1,
            nobs1,
            count2,
            nobs2,
            value=upp,
            method=method,
            compare=compare,
            alternative="smaller",
            correction=correction,
            return_results=True,
        )

    # idx_max = 1 if t1.pvalue < t2.pvalue else 0
    idx_max = np.asarray(tt1.pvalue < tt2.pvalue, int)
    statistic = np.choose(idx_max, [tt1.statistic, tt2.statistic])
    pvalue = np.choose(idx_max, [tt1.pvalue, tt2.pvalue])

    res = TostProportionsResult(
        statistic=statistic,
        pvalue=pvalue,
        compare=compare,
        method=method,
        results_larger=tt1,
        results_smaller=tt2,
        title="Equivalence test for 2 independent proportions",
    )

    return _wrap_results(match, res, ["statistic", "pvalue"])


def _std_2prop_power(diff, p2, ratio=1, alpha=0.05, value=0):
    """
    Compute standard error under null and alternative for 2 proportions

    helper function for power and sample size computation
    """
    if not -1 < value < 1:
        raise ValueError(f"value must be in the range (-1, 1), got {value}")

    nobs_ratio = ratio
    p1 = p2 + diff
    # The following contains currently redundant variables that will
    # be useful for different options for the null variance
    p_pooled = (p1 + p2 * ratio) / (1 + ratio)
    # probabilities for the variance for the null statistic
    if value == 0:
        p1_vnull, p2_vnull = p_pooled, p_pooled
    else:
        # Constrained maximum likelihood estimate under the null,
        # p1 - p2 = value, at the proportions of the alternative. This is the
        # estimate of the score test with nobs1 = 1 and nobs2 = ratio.
        res = score_test_proportions_2indep(
            p1, 1, p2 * ratio, ratio, value=value, compare="diff", correction=False
        )
        p1_vnull, p2_vnull = res.prop1_null, res.prop2_null
    p2_alt = p2
    p1_alt = p2_alt + diff

    std_null = _std_diff_prop(p1_vnull, p2_vnull, ratio=nobs_ratio)
    std_alt = _std_diff_prop(p1_alt, p2_alt, ratio=nobs_ratio)
    return p_pooled, std_null, std_alt


class PowerProportionsResult(NamedTuple):
    """
    Result of :func:`power_proportions_2indep`.

    Parameters
    ----------
    power : float
        Power of the test.
    p_pooled : float
        Pooled proportion, used for `std_null` if ``value`` is zero.
    std_null : float
        Standard error of the difference under the null hypothesis
        (without ``sqrt(nobs1)``).
    std_alt : float
        Standard error of the difference under the alternative hypothesis
        (without ``sqrt(nobs1)``).
    nobs1 : float or int
        Number of observations in sample 1.
    nobs2 : float or int
        Number of observations in sample 2.
    nobs_ratio : float
        Sample size ratio, ``nobs2 = nobs_ratio * nobs1``.
    alpha : float
        Significance level used for the power computation.
    """

    power: float
    p_pooled: float
    std_null: float
    std_alt: float
    nobs1: float
    nobs2: float
    nobs_ratio: float
    alpha: float


def _check_props_2indep(diff, prop2):
    """
    Check that prop2 and prop1 = prop2 + diff are proportions

    nan elements next to other values are deprecated.
    """
    prop1 = np.add(prop2, diff)
    nan2 = _isnan(prop2)
    nan1 = _isnan(prop1)
    if _all_of(nan2) or not np.all(
        (np.greater_equal(prop2, 0) & np.less_equal(prop2, 1)) | nan2
    ):
        raise ValueError(f"prop2 must be in the range [0, 1], got {prop2}")
    if _all_of(nan1) or not np.all(
        (np.greater_equal(prop1, 0) & np.less_equal(prop1, 1)) | nan1
    ):
        raise ValueError(
            f"diff must keep prop1 = prop2 + diff inside [0, 1], got "
            f"prop2={prop2}, diff={diff}"
        )
    if np.any(nan1):
        warnings.warn(
            "A nan element of diff or prop2 is deprecated and will raise a "
            "ValueError in statsmodels 0.18. The result of this element is "
            "nan. Remove nan elements.",
            FutureWarning,
            stacklevel=_stacklevel_outside_statsmodels(),
        )


@_returns_python_scalars
def power_proportions_2indep(
    diff,
    prop2,
    nobs1,
    ratio=1,
    alpha=0.05,
    value=0,
    alternative="two-sided",
    return_results=True,
):
    """
    Power for ztest that two independent proportions are equal

    This assumes that the variance is based on the pooled proportion
    under the null and the non-pooled variance under the alternative

    If ``value`` is not zero, then this is the power of the score test for
    the null hypothesis that the difference of the proportions is ``value``,
    for example a non-inferiority margin. The variance under the null is then
    based on the constrained maximum likelihood estimate of the proportions,
    see Notes.

    .. versionchanged:: 0.16.0

       ``value`` can be different from zero. This raised a
       ``NotImplementedError``.

       NumPy integer and boolean sample sizes are converted to double. The square roots
       of int8 and uint8 sample sizes were half precision, which changed the power.

       Complex ``diff``, ``prop2``, ``nobs1``, ``ratio``, ``alpha`` and ``value`` with a
       nonzero imaginary part are deprecated and give a ``FutureWarning``. They will
       raise a ``TypeError`` after statsmodels 0.18 is released.

       ``nobs1`` and ``nobs2`` of the results are floats also for an integer
       ``nobs1``: ``nobs2`` overflowed for an int8 ``nobs1``. A ``float16`` argument
       is computed in double precision.

       pandas inputs are matched by label, see :ref:`labelled_inputs`. ``diff`` and
       ``prop2`` used to be aligned by label in some steps and paired by position in
       others, and ``nobs1``, ``ratio`` and ``alpha`` were paired with them by position.
       A Series next to a DataFrame is paired with its columns, as NumPy pairs a 1-d
       array with the last axis. This used to raise for some of the arguments.

    Parameters
    ----------
    diff : float or array_like
        difference between proportion 1 and 2 under the alternative
    prop2 : float or array_like
        proportion for the reference case, prop2, proportions for the
        first case will be computed using p2 and diff
        p1 = p2 + diff
    nobs1 : float or array_like
        number of observations in sample 1
    ratio : float, optional
        sample size ratio, nobs2 = ratio * nobs1
    alpha : float or array_like in interval (0,1), optional
        Significance level, e.g., 0.05, is the probability of a type I
        error, that is wrong rejections if the Null Hypothesis is true.
    value : float, optional
        Difference between proportion 1 and 2 under the null hypothesis, in
        the interval (-1, 1). The default 0 is the test for equality.
    alternative : {'two-sided', 'larger', 'smaller'}, optional
        Alternative hypothesis whether the power is calculated for a
        two-sided (default) or one sided test. The one-sided test can be
        either 'larger', 'smaller', that is the difference of the proportions
        is larger or smaller than ``value``.
    return_results : bool, optional
        If true, then a results instance with extra information is returned,
        otherwise only the computed power is returned.

    Returns
    -------
    PowerProportionsResult, float or ndarray
        If return_results is True (default), then a
        :class:`PowerProportionsResult` namedtuple is returned.
        If return_results is False, then only the power is returned as a
        float, or as an ndarray if an argument is array_like.

    See Also
    --------
    samplesize_proportions_2indep_onetail : Sample size for a given power.
    test_proportions_2indep : Hypothesis test for two independent proportions.

    Notes
    -----
    .. deprecated:: 0.16.0

       nan elements of ``diff`` and ``prop2`` next to other values, and an
       ``alpha`` of 0 or 1, are deprecated and will raise a ``ValueError`` in
       statsmodels 0.18.

    The power is based on the normal distribution of the difference of the
    sample proportions, with the standard deviation ``std_null`` under the
    null hypothesis and ``std_alt`` under the alternative.

    If ``value`` is not zero, then ``std_null`` uses the proportions that
    maximize the likelihood under the constraint ``p1 - p2 = value`` when the
    proportions in the samples are those of the alternative, [1]_. These are
    the constrained estimates in the score test of
    :func:`test_proportions_2indep` with ``method="score"`` and
    ``compare="diff"``. The power does not include the small sample
    correction of the variance, ``correction``, of that test. The constrained
    estimates are the pooled proportion if ``value`` is zero.

    References
    ----------
    .. [1] Farrington, C. P., and G. Manning. 1990. "Test Statistics and
       Sample Size Formulae for Comparative Binomial Trials with Null
       Hypothesis of Non-Zero Risk Difference or Non-Unity Relative Risk."
       Statistics in Medicine 9 (12): 1447-54.

    Examples
    --------
    Power of a non-inferiority test with margin 0.1, if both proportions are
    0.75 and there are 300 observations in each sample. The null hypothesis is
    that the first proportion is smaller than the second by 0.1 or more.

    >>> from statsmodels.stats.proportion import power_proportions_2indep
    >>> res = power_proportions_2indep(
    ...     0, 0.75, 300, alpha=0.025, value=-0.1, alternative="larger"
    ... )
    >>> print(f"{res.power:.4f}")
    0.8064

    The sample size in each group for a power of 0.9

    >>> from statsmodels.stats.proportion import (
    ...     samplesize_proportions_2indep_onetail,
    ... )
    >>> nobs1 = samplesize_proportions_2indep_onetail(
    ...     0, 0.75, 0.9, alpha=0.025, value=-0.1, alternative="larger"
    ... )
    >>> print(f"{nobs1:.2f}")
    394.91
    """
    match = _match_elementwise(
        diff,
        prop2,
        nobs1,
        ratio,
        alpha,
        names=["diff", "prop2", "nobs1", "ratio", "alpha"],
        func="power_proportions_2indep",
        always=True,
    )
    diff, prop2, nobs1, ratio, alpha = match.arrays
    converted = []
    for x, name in (
        (diff, "diff"),
        (prop2, "prop2"),
        (nobs1, "nobs1"),
        (alpha, "alpha"),
    ):
        arr = array_like(x, name, dtype=np.floating, mindim=0, allow_complex=False)
        # pandas input keeps its type, and a scalar stays a scalar, since nobs1
        # and alpha are attributes of the results
        converted.append(PandasWrapper(x).wrap(arr) if arr.ndim else arr[()])
    diff, prop2, nobs1, alpha = converted
    ratio = _check_complex(ratio, "ratio")
    value = _check_complex(value, "value")
    _check_props_2indep(diff, prop2)

    p_pooled, std_null, std_alt = _std_2prop_power(
        diff, prop2, ratio=ratio, alpha=alpha, value=value
    )

    pow_ = normal_power_het(
        diff - value,
        nobs1,
        alpha,
        std_null=std_null,
        std_alternative=std_alt,
        alternative=alternative,
    )

    if return_results:
        res = PowerProportionsResult(
            power=pow_,
            p_pooled=p_pooled,
            std_null=std_null,
            std_alt=std_alt,
            nobs1=nobs1,
            nobs2=ratio * nobs1,
            nobs_ratio=ratio,
            alpha=alpha,
        )
        return PowerProportionsResult(*_wrap_results(match, tuple(res)))
    else:
        return _wrap_results(match, pow_)


@_returns_python_scalars
def samplesize_proportions_2indep_onetail(
    diff, prop2, power, ratio=1, alpha=0.05, value=0, alternative="two-sided"
):
    """
    Required sample size assuming normal distribution based on one tail

    This uses an explicit computation for the sample size that is required
    to achieve a given power corresponding to the appropriate tails of the
    normal distribution. This ignores the far tail in a two-sided test
    which is negligible in the common case when alternative and null are
    far apart.

    The standard deviations under the null and under the alternative are
    those of :func:`power_proportions_2indep`.

    Parameters
    ----------
    diff : float or array_like
        Difference between proportion 1 and 2 under the alternative
    prop2 : float or array_like
        proportion for the reference case, prop2, proportions for the
        first case will be computing using p2 and diff
        p1 = p2 + diff
    power : float or array_like
        Power for which sample size is computed.
    ratio : float, optional
        Sample size ratio, nobs2 = ratio * nobs1
    alpha : float or array_like in interval (0,1), optional
        Significance level, e.g., 0.05, is the probability of a type I
        error, that is wrong rejections if the Null Hypothesis is true.
    value : float, optional
        Difference between proportion 1 and 2 under the null hypothesis, in
        the interval (-1, 1). The default 0 is the test for equality. If
        ``value`` is not zero, then the variance under the null is based on
        the constrained maximum likelihood estimate of the proportions, as in
        the score test for the difference.
    alternative : {'two-sided', 'larger', 'smaller'}, optional
        Alternative hypothesis whether the power is calculated for a
        two-sided (default) or one sided test. In the case of a one-sided
        alternative, it is assumed that the test is in the appropriate tail.

    Returns
    -------
    nobs1 : float, ndarray or Series
        Number of observations in sample 1. An ndarray if an argument is
        array_like, a Series if diff or prop2 is a Series.

    See Also
    --------
    power_proportions_2indep : Power for a given sample size.

    Notes
    -----
    .. deprecated:: 0.16.0

       nan elements of ``diff``, ``prop2`` and ``power`` next to other values
       are deprecated and will raise a ``ValueError`` in statsmodels 0.18.

    .. versionchanged:: 0.16.0

       ``value`` can be different from zero. This raised a
       ``NotImplementedError``.

       Complex ``diff``, ``prop2``, ``power``, ``ratio``, ``alpha`` and ``value`` with a
       nonzero imaginary part are deprecated and give a ``FutureWarning``. They will
       raise a ``TypeError`` after statsmodels 0.18 is released.

       A ``float16`` argument is computed in double precision.

       pandas inputs are matched by label, see :ref:`labelled_inputs`. ``diff`` and
       ``prop2`` used to be aligned by label, with nan for labels that only one of them
       has, and ``power``, ``ratio`` and ``alpha`` were paired with them by position. A
       Series next to a DataFrame is paired with its columns, as NumPy pairs a 1-d array
       with the last axis. This used to raise for some of the arguments.
    """
    match = _match_elementwise(
        diff,
        prop2,
        power,
        ratio,
        alpha,
        names=["diff", "prop2", "power", "ratio", "alpha"],
        func="samplesize_proportions_2indep_onetail",
        always=True,
    )
    diff, prop2, power, ratio, alpha = match.arrays
    # pandas input keeps its type, so that the sample size has its index
    diff, prop2, power, alpha = (
        PandasWrapper(x).wrap(
            array_like(x, name, dtype=np.floating, mindim=0, allow_complex=False)
        )
        for x, name in (
            (diff, "diff"),
            (prop2, "prop2"),
            (power, "power"),
            (alpha, "alpha"),
        )
    )
    ratio = _check_complex(ratio, "ratio")
    value = _check_complex(value, "value")
    alternative = string_like(
        alternative,
        "alternative",
        options=("two-sided", "larger", "smaller"),
        lower=False,
        deprecated={"2s": "two-sided"},
        removed_after="0.17",
    )
    if not np.all(np.greater(alpha, 0) & np.less(alpha, 1)):
        raise ValueError(f"alpha must be in the range (0, 1), got {alpha}")
    power_nan = _isnan(power)
    if _all_of(power_nan) or not np.all(
        (np.greater(power, 0) & np.less(power, 1)) | power_nan
    ):
        raise ValueError(f"power must be in the range (0, 1), got {power}")
    if np.any(power_nan):
        warnings.warn(
            "A nan element of power is deprecated and will raise a ValueError "
            "in statsmodels 0.18. The sample size of this element is nan. "
            "Remove nan elements.",
            FutureWarning,
            stacklevel=_stacklevel_outside_statsmodels(),
        )
    _check_props_2indep(diff, prop2)

    if alternative == "two-sided":
        alpha = alpha / 2

    _, std_null, std_alt = _std_2prop_power(
        diff, prop2, ratio=ratio, alpha=alpha, value=value
    )

    nobs = normal_sample_size_one_tail(
        diff - value, power, alpha, std_null=std_null, std_alternative=std_alt
    )
    return _wrap_results(match, nobs)


def _score_confint_inversion(
    count1, nobs1, count2, nobs2, compare="diff", alpha=0.05, correction=True
):
    """
    Compute score confidence interval by inverting score test

    Parameters
    ----------
    count1, nobs1 : int
        Count and sample size for first sample.
    count2, nobs2 : int
        Count and sample size for the second sample.
    compare : str in ['diff', 'ratio', 'odds-ratio'], optional
        If compare is `diff`, then the confidence interval is for
        diff = p1 - p2.
        If compare is `ratio`, then the confidence interval is for the
        risk ratio defined by ratio = p1 / p2.
        If compare is `odds-ratio`, then the confidence interval is for the
        odds-ratio defined by or = p1 / (1 - p1) / (p2 / (1 - p2).
    alpha : float in interval (0,1), optional
        Significance level, e.g., 0.05, is the probability of a type I
        error, that is wrong rejections if the Null Hypothesis is true.
    correction : bool, optional
        If correction is True (default), then the Miettinen and Nurminen
        small sample correction to the variance nobs / (nobs - 1) is used.
        Applies only if method='score'.

    Returns
    -------
    low : float
        Lower confidence bound. For `diff`, it is -1 if the estimate is -1.
    upp : float
        Upper confidence bound. For `diff`, it is 1 if the estimate is 1.
    """

    def func(v):
        if compare == "diff" and v == param:
            # The p-value is 1 at the estimate. The score test divides 0 by 0
            # there if both counts are 0, both are equal to nobs, or the
            # estimate is -1 or 1.
            return 1 - alpha
        r = test_proportions_2indep(
            count1,
            nobs1,
            count2,
            nobs2,
            value=v,
            compare=compare,
            method="score",
            correction=correction,
            alternative="two-sided",
        )
        return r.pvalue - alpha

    # only the estimates are used. The default null value, equal proportions,
    # avoids the degenerate ratio of 0, which divides 0 by 0. The statistic is
    # still 0 / 0 if both counts are 0 or both are equal to nobs.
    with np.errstate(invalid="ignore"):
        rt0 = test_proportions_2indep(
            count1,
            nobs1,
            count2,
            nobs2,
            value=None,
            compare=compare,
            method="score",
            correction=correction,
            alternative="two-sided",
        )

    # use default method to get starting values
    # this will not work if score confint becomes default
    # maybe use "wald" as alias that works for all compare statistics
    use_method = {"diff": "wald", "ratio": "log", "odds-ratio": "logit"}
    rci0 = confint_proportions_2indep(
        count1,
        nobs1,
        count2,
        nobs2,
        method=use_method[compare],
        compare=compare,
        alpha=alpha,
    )

    # Note diff might be negative
    ub = rci0[1] + np.abs(rci0[1]) * 0.5
    lb = rci0[0] - np.abs(rci0[0]) * 0.25
    if compare == "diff":
        param = rt0.diff
        # 1 might not be the correct upper bound because
        #     rootfinding is for the `diff` and not for a probability.
        ub = min(ub, 0.99999)
    elif compare == "ratio":
        param = rt0.ratio
        ub *= 2  # add more buffer
    if compare == "odds-ratio":
        param = rt0.odds_ratio

    if compare == "diff":
        # The starting values based on the Wald interval can be inside the
        # score interval (too narrow) and outside of the parameter space
        # (-1, 1). Move them towards the limit of the parameter space until the
        # p-value is below alpha.
        lb = max(lb, -0.99999)

        def _expand(x, limit):
            for _ in range(60):
                if func(x) <= 0:
                    return x
                x = x + 0.5 * (limit - x)
            return x

        if param < 1:
            ub = _expand(ub, 0.99999)
        if param > -1:
            lb = _expand(lb, -0.99999)

    # root finding for confint bounds. If the estimate of the difference is -1
    # or 1, then it is also a limit, the p-value is 1 there.
    if compare == "diff" and param == 1:
        upp = 1.0
    else:
        upp = optimize.brentq(func, param, ub)
    if compare == "diff" and param == -1:
        low = -1.0
    else:
        low = optimize.brentq(func, lb, param)
    return low, upp


def _score_confint_inversion_ratio(
    count1, nobs1, count2, nobs2, alpha=0.05, correction=True, compare="ratio"
):
    """
    Compute score confidence interval of the risk or odds ratio by inversion

    For the risk ratio, this is used if a count is equal to nobs. Then the
    closed form of Koopman/Nam in `_confint_riskratio_koopman` does not apply,
    because the constrained estimate is on the boundary of the parameter space
    for part of the range of the ratio.

    For the odds ratio, this is used if a count is 0 or equal to nobs. Then
    the estimate is 0, inf or not defined, and `_score_confint_inversion` has
    no starting values.

    Parameters
    ----------
    count1, nobs1 : int
        Count and sample size for first sample.
    count2, nobs2 : int
        Count and sample size for the second sample.
    alpha : float in interval (0,1), optional
        Significance level, e.g., 0.05, is the probability of a type I
        error, that is wrong rejections if the Null Hypothesis is true.
    correction : bool, optional
        If correction is True (default), then the Miettinen and Nurminen
        small sample correction to the variance nobs / (nobs - 1) is used.
    compare : {"ratio", "odds-ratio"}, optional
        The risk ratio p1 / p2 or the odds ratio p1 / (1 - p1) / (p2 / (1 - p2)).
        For the odds ratio, a count must be 0 or equal to nobs.

    Returns
    -------
    low : float
        Lower confidence bound, it is 0 if count1 is 0, and for the odds ratio
        also if count2 is equal to nobs2.
    upp : float
        Upper confidence bound, it is inf if count2 is 0, and for the odds
        ratio also if count1 is equal to nobs1.
    """
    if compare == "ratio" and count1 == nobs1 and count2 == nobs2:
        # The estimate is ratio=1, where the score test is 0 / 0. For ratio > 1
        # the constrained estimate is p1 = 1, p2 = 1 / ratio, and for ratio < 1
        # it is p1 = ratio, p2 = 1. The squared score statistic is then
        # (ratio - 1) * nobs2 / c and (1 - ratio) * nobs1 / (c * ratio), with
        # c = nobs / (nobs - 1) if correction is True, else 1.
        nobs = nobs1 + nobs2
        c_z2 = stats.norm.isf(alpha / 2) ** 2
        if correction:
            c_z2 *= nobs / (nobs - 1)
        return nobs1 / (nobs1 + c_z2), 1 + c_z2 / nobs2

    # The p-value stays above alpha towards a ratio of 0 if the estimate is 0,
    # and towards a ratio of inf if it is inf. Then the limit is 0 or inf.
    if compare == "ratio":
        low_zero, upp_inf = count1 == 0, count2 == 0
    else:
        # the odds ratio is 0 if p1 = 0 or p2 = 1, and inf if p1 = 1 or p2 = 0
        low_zero = count1 == 0 or count2 == nobs2
        upp_inf = count2 == 0 or count1 == nobs1
    if low_zero and upp_inf:
        # The ratio is not defined, the p-value is 1 for all values
        return 0.0, np.inf

    def func(log_ratio):
        res = score_test_proportions_2indep(
            count1,
            nobs1,
            count2,
            nobs2,
            value=np.exp(log_ratio),
            compare=compare,
            correction=correction,
        )
        return res.pvalue - alpha

    def limit(log_inside, sign):
        # The p-value is above alpha at log_inside and goes to 0, so that it
        # is below alpha at some point in the direction sign. Expand the
        # bracket until it contains the limit.
        step = 1.0
        for _ in range(9):
            log_outside = log_inside + sign * step
            if func(log_outside) < 0:
                break
            log_inside = log_outside
            step *= 2
        bracket = sorted((log_inside, log_outside))
        return np.exp(optimize.brentq(func, *bracket))

    if not (low_zero or upp_inf):
        # The p-value is 1 at the estimate (only the risk ratio gets here)
        log_inside = np.log(count1 / nobs1 * nobs2 / count2)
    else:
        # The estimate is 0 or inf. Start at the estimate with 0.5 added to
        # the counts (log-adjusted or logit-adjusted) and move to the side
        # where the p-value goes to 1.
        if compare == "ratio":
            log_inside = np.log(
                (count1 + 0.5) / (nobs1 + 0.5) * (nobs2 + 0.5) / (count2 + 0.5)
            )
        else:
            log_inside = np.log(
                (count1 + 0.5)
                / (nobs1 - count1 + 0.5)
                * (nobs2 - count2 + 0.5)
                / (count2 + 0.5)
            )
        for step in 2.0 ** np.arange(9):
            if func(log_inside) > 0:
                break
            log_inside += step if upp_inf else -step

    low = 0.0 if low_zero else limit(log_inside, -1)
    upp = np.inf if upp_inf else limit(log_inside, 1)
    return low, upp


class KoopmanConfintResult(NamedTuple):
    """
    Result of :func:`_confint_riskratio_koopman`.

    Parameters
    ----------
    confint : ndarray
        Lower and upper confidence limits for the risk ratio.
    p_roots : ndarray
        All roots of the cubic equation used to compute `confint`, sorted
        in ascending order; `confint` is derived from the two smallest.
        Kept for unit tests, otherwise not used.
    """

    confint: np.ndarray
    p_roots: np.ndarray


def _confint_riskratio_koopman(
    count1, nobs1, count2, nobs2, alpha=0.05, correction=True
):
    """
    Score confidence interval for ratio or proportions, Koopman/Nam

    signature not consistent with other functions

    When correction is True, then the small sample correction nobs / (nobs - 1)
    by Miettinen/Nurminen is used.
    """
    # The names below follow Nam
    x0, x1, n0, n1 = count2, count1, nobs2, nobs1
    x = x0 + x1
    n = n0 + n1
    z = stats.norm.isf(alpha / 2) ** 2
    if correction:
        # Mietinnen/Nurminen small sample correction
        z *= n / (n - 1)
    # z = stats.chi2.isf(alpha, 1)
    # equ 6 in Nam 1995
    a1 = n0 * (n0 * n * x1 + n1 * (n0 + x1) * z)
    a2 = -n0 * (n0 * n1 * x + 2 * n * x0 * x1 + n1 * (n0 + x0 + 2 * x1) * z)
    a3 = 2 * n0 * n1 * x0 * x + n * x0 * x0 * x1 + n0 * n1 * x * z
    a4 = -n1 * x0 * x0 * x

    p_roots_ = np.sort(np.roots([a1, a2, a3, a4]))
    p_roots = p_roots_[:2][::-1]

    # equ 5
    # If count2 is 0, a root is 0 and the upper limit is inf. If both counts
    # are 0, both roots are 0 and the limits are 0 / 0.
    with np.errstate(divide="ignore", invalid="ignore"):
        ci = (1 - (n1 - x1) * (1 - p_roots) / (x0 + n1 - n * p_roots)) / p_roots
    # The lower limit is 0 if count1 is 0, and the upper limit is inf if count2
    # is 0. The roots give the lower limit only up to rounding, and neither
    # limit if both counts are 0.
    if x1 == 0:
        ci[0] = 0
    if x0 == 0:
        ci[1] = np.inf

    return KoopmanConfintResult(confint=ci, p_roots=p_roots_)


class _PairedNamConfintResult(NamedTuple):
    """
    Result of :func:`_confint_riskratio_paired_nam`.

    Parameters
    ----------
    confint : list
        Lower and upper confidence limits for the marginal risk ratio.
    p : tuple
        The two marginal proportions, ``(p1, p0)``.
    p_roots : ndarray
        All roots of the quartic equation used to compute `confint`,
        sorted in ascending order. Kept for unit tests, otherwise not
        used.
    """

    confint: list
    p: tuple
    p_roots: np.ndarray


class PairedNamConfintResult(_PairedNamConfintResult):
    """
    Result of the private function ``_confint_riskratio_paired_nam``.

    .. deprecated:: 0.16.0

       ``PairedNamConfintResult`` is deprecated and will be removed in
       statsmodels 0.18.0. No public function returns it.

    Parameters
    ----------
    confint : list
        Lower and upper confidence limits for the marginal risk ratio.
    p : tuple
        The two marginal proportions, ``(p1, p0)``.
    p_roots : ndarray
        All roots of the quartic equation used to compute `confint`,
        sorted in ascending order.
    """

    __slots__ = ()

    def __init__(self, *args, **kwargs):
        warnings.warn(
            "PairedNamConfintResult is deprecated and will be removed in "
            "statsmodels 0.18.0. No public function returns it.",
            FutureWarning,
            stacklevel=_stacklevel_outside_statsmodels(),
        )


def _confint_riskratio_paired_nam(table, alpha=0.05):
    """
    Confidence interval for marginal risk ratio for matched pairs

    need full table

             success fail  marginal
    success    x11    x10  x1.
    fail       x01    x00  x0.
    marginal   x.1    x.0   n

    The confidence interval is for the ratio p1 / p0 where
    p1 = x1. / n and
    p0 = x.1 / n
    Todo: rename p1 to pa and p2 to pb, so we have a, b for treatment and
    0, 1 for success/failure

    current namings follow Nam 2009

    status
    testing:
    compared to example in Nam 2009
    internal polynomial coefficients in calculation correspond at around
        4 decimals
    confidence interval agrees only at 2 decimals
    """
    x11, x10, x01, x00 = np.ravel(table)
    n = np.sum(table)  # nobs
    p10, p01 = x10 / n, x01 / n
    p1 = (x11 + x10) / n
    p0 = (x11 + x01) / n
    q00 = 1 - x00 / n

    z2 = stats.norm.isf(alpha / 2) ** 2
    # z = stats.chi2.isf(alpha, 1)
    # before equ 3 in Nam 2009

    g1 = (n * p0 + z2 / 2) * p0
    g2 = -(2 * n * p1 * p0 + z2 * q00)
    g3 = (n * p1 + z2 / 2) * p1

    a0 = g1**2 - (z2 * p0 / 2) ** 2
    a1 = 2 * g1 * g2
    a2 = g2**2 + 2 * g1 * g3 + z2**2 * (p1 * p0 - 2 * p10 * p01) / 2
    a3 = 2 * g2 * g3
    a4 = g3**2 - (z2 * p1 / 2) ** 2

    p_roots = np.sort(np.roots([a0, a1, a2, a3, a4]))
    # p_roots = np.sort(np.roots([1, a1 / a0, a2 / a0, a3 / a0, a4 / a0]))

    ci = [p_roots.min(), p_roots.max()]
    return _PairedNamConfintResult(confint=ci, p=(p1, p0), p_roots=p_roots)
