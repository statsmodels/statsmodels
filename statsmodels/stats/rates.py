"""
Test for ratio of Poisson intensities in two independent samples

Author: Josef Perktold
License: BSD-3

"""

from dataclasses import dataclass
from typing import ClassVar
import warnings

import numpy as np
import pandas as pd
from scipy import optimize, stats

from statsmodels.stats._inference_tools import _mover_confint
from statsmodels.stats.base import LimitedIterationMixin
from statsmodels.stats.power import normal_power_het
from statsmodels.stats.weightstats import _zstat_generic2
from statsmodels.tools._decorators import _returns_python_scalars
from statsmodels.tools._validation import PandasWrapper, array_like, string_like
from statsmodels.tools._validation.labels import _inputs_paired, _match_elementwise
from statsmodels.tools._validation.validation import _check_complex, _to_float
from statsmodels.tools.sm_exceptions import _stacklevel_outside_statsmodels

# shorthand
norm = stats.norm


def _pandas_result_wrapper(*args):
    """
    Wrapper that gives array results the index of the pandas arguments

    The functions compute with their arguments as arrays, by position, so
    that pandas arguments are not aligned by label and the values of the
    results do not depend on the index.

    Parameters
    ----------
    *args
        The array arguments of a function, as given.

    Returns
    -------
    callable
        ``wrap(result)`` returns an array ``result`` that has the shape of
        the pandas arguments as a Series or DataFrame with their index and
        columns, and with the name of the Series arguments if they all have
        the same name. Tuples are wrapped elementwise. Other results, such as
        scalars, are returned unchanged, and so are all results if the pandas
        arguments differ in shape, index or columns.
    """
    pandas_args = [x for x in args if isinstance(x, (pd.Series, pd.DataFrame))]
    template = pandas_args[0] if pandas_args else None

    def same_labels(other):
        if isinstance(template, pd.Series):
            return isinstance(other, pd.Series) and other.index.equals(template.index)
        return (
            isinstance(other, pd.DataFrame)
            and other.index.equals(template.index)
            and other.columns.equals(template.columns)
        )

    if template is not None and not all(same_labels(x) for x in pandas_args[1:]):
        # no index labels the results, which are computed by position
        template = None
    wrapper = PandasWrapper(template)
    columns = None
    if isinstance(template, pd.Series):
        names = [x.name for x in pandas_args]
        columns = [names[0] if all(name == names[0] for name in names) else None]

    def wrap(result):
        if isinstance(result, tuple):
            return tuple(wrap(x) for x in result)
        if template is None or np.shape(result) != template.shape:
            return result
        return wrapper.wrap(result, columns=columns)

    return wrap


def _result_wrapper(match):
    """
    The function that labels the array results of a rates function

    With the inputs matched by label (the option future.match_labels), the
    ``wrap`` of the match, which labels them with the reference labels.
    Otherwise as in earlier releases: with the index of the pandas arguments
    if they all have the same index, see _pandas_result_wrapper.
    """
    return match.wrap if match.matched else _pandas_result_wrapper(*match.arrays)


method_names_poisson_1samp = {
    "test": [
        "wald",
        "score",
        "exact-c",
        "midp-c",
        "waldccv",
        "sqrt-a",
        "sqrt-v",
        "sqrt",
    ],
    "confint": [
        "wald",
        "score",
        "exact-c",
        "midp-c",
        "jeff",
        "waldccv",
        "sqrt-a",
        "sqrt-v",
        "sqrt",
        "sqrt-cent",
        "sqrt-centcc",
    ],
}


@dataclass(frozen=True, slots=True)
class PoissonTestResult(LimitedIterationMixin[float]):
    """
    Result of :func:`test_poisson`.

    Parameters
    ----------
    statistic : float, ndarray, Series or DataFrame
        Test statistic.
    pvalue : float, ndarray, Series or DataFrame
        p-value of the test.
    distribution : str
        Name of the reference distribution used for `pvalue`.
    method : str
        Method used to compute the test statistic and p-value.
    alternative : str
        The alternative hypothesis used for the test.
    rate : float, ndarray, Series or DataFrame
        The observed rate, ``count / nobs``.
    nobs : float, ndarray, Series or DataFrame
        Total exposure time, same as the `nobs` argument to `test_poisson`.

    Notes
    -----
    Unpacks as ``statistic, pvalue = result``. Other values are only
    accessible using attributes.

    For array arguments the values are arrays, and Series or DataFrames with
    the index of the pandas arguments of the function.
    """

    _iter_fields: ClassVar[tuple[str, ...]] = ("statistic", "pvalue")

    statistic: float
    pvalue: float
    distribution: str
    method: str
    alternative: str
    rate: float
    nobs: float


def test_poisson(
    count, nobs, value, method=None, alternative="two-sided", dispersion=1
):
    """
    Test for one sample poisson mean or rate

    .. versionchanged:: 0.16.0

       The p-value of the ``"sqrt-v"`` method is the significance level at which
       `value` is a limit of ``confint_poisson``. It used the critical value for
       the 5% level in the statistic, so that it agreed with the interval only
       for ``alpha=0.05``.

    .. versionchanged:: 0.16.0

       The nan ``statistic`` of the methods 'exact-c' and 'midp-c' has the shape of
       ``pvalue``. It was a scalar.

       NumPy integer and boolean ``count`` and ``nobs`` are converted to double. The
       square roots of int8 and uint8 counts were half precision, which changed the
       results of the ``"sqrt"`` method.

       NumPy integer and boolean ``value`` is converted to double as well. The score
       test multiplies it by the dispersion, which overflowed for an int8 ``value``
       and an integer ``dispersion`` and gave a wrong or nan statistic.

       Pandas arguments give pandas results: ``statistic``, ``pvalue``, ``rate``
       and ``nobs`` are Series or DataFrames with the index of the pandas
       arguments; ``pvalue`` was an ndarray. The arguments are used by position, as
       arrays, so that Series with different indexes give ndarray results; they
       were aligned by label.

       Complex ``count``, ``nobs``, ``value`` and ``dispersion`` with a nonzero
       imaginary part are deprecated and give a ``FutureWarning``. They will raise a
       ``TypeError`` after statsmodels 0.18 is released.

    Parameters
    ----------
    count : array_like
        Observed count, number of events.
    nobs : array_like
        Currently this is total exposure time of the count variable.
        This will likely change.
    value : float or array_like
        This is the value of poisson rate under the null hypothesis.
    method : str, optional
        Method to use for the hypothesis test.
        This is required, there is currently no default method.
        See Notes for available methods.
    alternative : {'two-sided', 'smaller', 'larger'}, optional
        Alternative hypothesis, which can be two-sided or either one of the
        one-sided tests.

        .. deprecated:: 0.15.0

           The aliases ``"2-sided"`` and ``"2s"`` of ``"two-sided"``, ``"l"``
           of ``"larger"`` and ``"s"`` of ``"smaller"`` are deprecated and will
           be removed after statsmodels 0.17 is released.
    dispersion : float, optional
        Dispersion scale coefficient for Poisson QMLE. Default is that the
        data follows a Poisson distribution. Dispersion different from 1
        corresponds to excess-dispersion in Poisson quasi-likelihood (GLM).
        Dispersion coefficient different from one is currently only used in
        the wald, waldccv and score methods.

        .. versionchanged:: 0.16.0

           The waldccv method uses the dispersion, it used to raise a
           ``ValueError``.

    Returns
    -------
    PoissonTestResult
        Result object with test statistic, pvalue and other attributes.

    Notes
    -----
    The implementation of the hypothesis test is mainly based on the
    references for the confidence interval, see confint_poisson.

    Available methods are:

    - "score" : based on score test, uses variance under null value
    - "wald" : based on wald test, uses variance base on estimated rate.
    - "waldccv" : based on wald test with 0.5 count added to variance
      computation. This does not use continuity correction for the center of
      the confidence interval.
    - "exact-c" central confidence interval based on gamma distribution
    - "midp-c" : based on midp correction of central exact confidence interval.
    - "sqrt" : based on square root transformed counts
    - "sqrt-a" based on Anscombe square root transformation of counts + 3/8.
    - "sqrt-v" based on Vandenbroucke square root transformation of counts.

    See Also
    --------
    confint_poisson
    """
    # pandas arguments are paired by position, as arrays, and the results
    # get their index, or by label with the option future.match_labels
    match = _match_elementwise(
        count,
        nobs,
        value,
        names=["count", "nobs", "value"],
        func="test_poisson",
    )
    count, nobs, value = match.arrays
    wrap = _result_wrapper(match)
    # Lists, tuples and pandas objects are converted to arrays. Scalars and
    # arrays are used as they are, so that the results have their types. The
    # square roots of NumPy integer counts are half or single precision, and
    # the product of an integer value and dispersion overflows.
    count, nobs, value = (
        array_like(x, name, dtype=np.floating, mindim=0, allow_complex=False)
        if isinstance(x, (list, tuple, pd.Series, pd.DataFrame))
        else _to_float(_check_complex(x, name))
        for x, name in ((count, "count"), (nobs, "nobs"), (value, "value"))
    )
    dispersion = _check_complex(dispersion, "dispersion")
    # a negative count or exposure or a zero exposure used to flow through
    # the arithmetic silently (nan statistics, nonsense rates) or crash with
    # a bare ZeroDivisionError
    if np.any(np.asarray(count) < 0):
        raise ValueError("count must be non-negative")
    if np.any(np.asarray(nobs) <= 0):
        raise ValueError("nobs must be positive")
    if np.any(np.asarray(value) < 0):
        raise ValueError("value must be non-negative")

    n = nobs  # short hand
    rate = count / n

    if method is None:
        msg = "method needs to be specified, currently no default method"
        raise ValueError(msg)

    if dispersion != 1:
        if method not in ["wald", "waldccv", "score"]:
            msg = (
                "excess dispersion only supported in wald, waldccv and score "
                "methods"
            )
            raise ValueError(msg)

    dist = "normal"

    if method == "wald":
        std = np.sqrt(dispersion * rate / n)
        statistic = (rate - value) / std

    elif method == "waldccv":
        # WCC in Barker 2002
        # add 0.5 event, not 0.5 event rate as in waldcc
        # std = np.sqrt((rate + 0.5 / n) / n)
        # statistic = (rate + 0.5 / n - value) / std
        std = np.sqrt(dispersion * (rate + 0.5 / n) / n)
        statistic = (rate - value) / std

    elif method == "score":
        std = np.sqrt(dispersion * value / n)
        statistic = (rate - value) / std
        pvalue = stats.norm.sf(statistic)

    elif method.startswith(("exact-c", "midp-c")):
        pv1 = stats.poisson.cdf(count, n * value)
        pv2 = stats.poisson.sf(count - 1, n * value)
        if method.startswith("midp-c"):
            pv1 = pv1 - 0.5 * stats.poisson.pmf(count, n * value)
            pv2 = pv2 - 0.5 * stats.poisson.pmf(count, n * value)
        if alternative == "two-sided":
            pvalue = 2 * np.minimum(pv1, pv2)
        elif alternative == "larger":
            pvalue = pv2
        elif alternative == "smaller":
            pvalue = pv1
        else:
            msg = 'alternative should be "two-sided", "larger" or "smaller"'
            raise ValueError(msg)

        statistic = np.full_like(pvalue, np.nan)
        dist = "Poisson"

    elif method == "sqrt":
        std = 0.5
        statistic = (np.sqrt(count) - np.sqrt(n * value)) / std

    elif method == "sqrt-a":
        # anscombe, based on Swift 2009 (with transformation to rate)
        std = 0.5
        statistic = (np.sqrt(count + 3 / 8) - np.sqrt(n * value + 3 / 8)) / std

    elif method == "sqrt-v":
        # vandenbroucke, based on Swift 2009 (with transformation to rate)
        # The statistic z solves
        # sqrt(count + (z**2 + 2) / 12) - z / 2 = sqrt(n * value)
        # so that value is a limit of confint_poisson at the level of the p-value
        mu = n * value
        statistic = 3 * (np.sqrt(mu + 2 / 3 * (count + 1 / 6 - mu)) - np.sqrt(mu))

    else:
        raise ValueError(f"unknown method {method}")

    if dist == "normal":
        statistic, pvalue = _zstat_generic2(statistic, 1, alternative)

    res = PoissonTestResult(
        statistic=wrap(statistic),
        pvalue=wrap(np.clip(pvalue, 0, 1)),
        distribution=dist,
        method=method,
        alternative=alternative,
        rate=wrap(rate),
        nobs=wrap(n),
    )
    return res


@_returns_python_scalars
def confint_poisson(count, exposure, method=None, alpha=0.05, alternative="two-sided"):
    """
    Confidence interval for a Poisson mean or rate

    The function is vectorized for all methods. "midp-c" inverts the
    hypothesis test function numerically for each element.

    All current methods are central, that is the probability of each tail is
    smaller or equal to alpha / 2.

    .. versionchanged:: 0.16.0

       The limit 0 or infinity of a one-sided interval is a float with the shape of the
       other limit. It was a scalar, and 0 was an integer.

       Integer and boolean ``count`` and ``exposure`` are converted to double. The
       square roots of int8 and uint8 counts were half precision, which changed the
       ``"sqrt"`` intervals.

       Complex ``count``, ``exposure`` and ``alpha`` with a nonzero imaginary part are
       deprecated and give a ``FutureWarning``. They will raise a ``TypeError`` after
       statsmodels 0.18 is released.

    Parameters
    ----------
    count : array_like
        Observed count, number of events.
    exposure : array_like
        Currently this is total exposure time of the count variable.
        This will likely change.
    method : str, optional
        Method to use for confidence interval.
        This is required, there is currently no default method.
    alpha : float or array_like in (0, 1), optional
        Significance level, nominal coverage of the confidence interval is
        1 - alpha.
    alternative : {"two-sided", "larger", "smaller"}, optional
        Default: "two-sided".
        Specifies whether to calculate a two-sided or one-sided confidence
        interval.

    Returns
    -------
    tuple (low, upp)
        Confidence limits, floats, ndarrays, or Series or DataFrames with the
        index of the pandas arguments.
        When alternative is not "two-sided", lower or upper bound is set to
        0 or inf respectively.

    Notes
    -----
    Methods are mainly based on Barker (2002) [1]_ and Swift (2009) [3]_.

    Available methods are:

    - "exact-c" central confidence interval based on gamma distribution
    - "score" : based on score test, uses variance under null value
    - "wald" : based on wald test, uses variance base on estimated rate.
    - "waldccv" : based on wald test with 0.5 count added to variance
      computation. This does not use continuity correction for the center of
      the confidence interval.
    - "midp-c" : based on midp correction of central exact confidence interval.
      this uses numerical inversion of the test function, for each element
      of the broadcast arguments.
    - "jeffreys" : based on Jeffreys' prior. computed using gamma distribution
    - "sqrt" : based on square root transformed counts
    - "sqrt-a" based on Anscombe square root transformation of counts + 3/8.
    - "sqrt-centcc" will likely be dropped. anscombe with continuity corrected
      center.
      (Similar to R survival cipoisson, but without the 3/8 right shift of
      the confidence interval).

    sqrt-cent is the same as sqrt-a, using a different computation, will be
    deleted.

    sqrt-v is a corrected square root method attributed to vandenbrouke, which
    might also be deleted.

    .. versionchanged:: 0.16.0
       Array-like inputs are converted to ndarrays for `count`, `exposure`, and
       `alpha` and used by position; pandas inputs are not aligned by label.
       Scalar inputs retain scalar results. Pandas inputs give Series or
       DataFrame limits with their index; Series with different indexes give
       ndarray limits.

    .. versionchanged:: 0.16.0
       The lower limit of the "sqrt" interval is 0 for small counts, where the
       "sqrt" test of ``test_poisson`` does not reject any rate below the
       estimate. It was positive: for ``count = 0`` the interval had width 0
       and excluded the estimate, and for small counts with small ``alpha`` it
       excluded rates that the test does not reject.

    .. versionchanged:: 0.16.0
       The "midp-c" limits are found by root finding. Previously a small
       count with a small ``alpha`` raised a ``ValueError`` and the limits
       were accurate to about 1e-5 only.

    .. versionchanged:: 0.16.0
       The "midp-c" limits are vectorized: ``count``, ``exposure`` and
       ``alpha`` broadcast, and the limits of each element are those of the
       scalar arguments. Arguments with more than one element raised an
       error, and an array with a single element gave scalar limits.

    .. versionchanged:: 0.16.0
       The lower limit of the "jeffreys" interval is 0 for ``count = 0``, as
       for "gamma" and "exact-c". It was positive, so that the interval
       excluded the estimate, for example 4.9e-5 for ``count = 0`` and
       ``exposure = 10``.

    .. versionchanged:: 0.16.0
       The upper limit of ``alternative="larger"`` is at least 0. It was
       negative with some methods if ``alpha`` was above 0.5.

    Todo:

    - missing dispersion,
    - maybe split nobs and exposure (? needed in NB). Exposure could be used
      to standardize rate.
    - modified wald, switch method if count=0.

    See Also
    --------
    test_poisson

    References
    ----------
    .. [1] Barker, Lawrence. 2002. “A Comparison of Nine Confidence Intervals
       for a Poisson Parameter When the Expected Number of Events Is ≤ 5.”
       The American Statistician 56 (2): 85-89.
       https://doi.org/10.1198/000313002317572736.
    .. [2] Patil, VV, and HV Kulkarni. 2012. “Comparison of Confidence
       Intervals for the Poisson Mean: Some New Aspects.”
       REVSTAT-Statistical Journal 10(2): 211-27.
    .. [3] Swift, Michael Bruce. 2009. “Comparison of Confidence Intervals for
       a Poisson Mean - Further Considerations.” Communications in Statistics -
       Theory and Methods 38 (5): 748-59.
       https://doi.org/10.1080/03610920802255856.

    """
    # pandas arguments are paired by position, as arrays, and the limits
    # get their index, or by label with the option future.match_labels
    match = _match_elementwise(
        count,
        exposure,
        alpha,
        names=["count", "exposure", "alpha"],
        func="confint_poisson",
    )
    count, exposure, alpha = match.arrays
    wrap = _result_wrapper(match)
    count = array_like(count, "count", dtype=np.floating, mindim=0, allow_complex=False)
    exposure = array_like(
        exposure, "exposure", dtype=np.floating, mindim=0, allow_complex=False
    )
    alpha = array_like(alpha, "alpha", dtype=None, mindim=0, allow_complex=False)
    count = count.item() if count.ndim == 0 else count
    exposure = exposure.item() if exposure.ndim == 0 else exposure
    alpha = alpha.item() if alpha.ndim == 0 else alpha
    if np.any(np.asarray(count) < 0):
        raise ValueError("count must be non-negative")
    if np.any(np.asarray(exposure) <= 0):
        raise ValueError("exposure must be positive")
    if not np.all(np.greater(alpha, 0) & np.less(alpha, 1)):
        raise ValueError(f"alpha must be in the range (0, 1), got {alpha}")

    n = exposure  # short hand
    rate = count / exposure

    alternative = string_like(
        alternative, "alternative", options=("two-sided", "larger", "smaller"),
        lower=False,
    )
    if alternative == "two-sided":
        alpha = alpha / 2

    if method is None:
        msg = "method needs to be specified, currently no default method"
        raise ValueError(msg)

    if method == "wald":
        whalf = stats.norm.isf(alpha) * np.sqrt(rate / n)
        ci = (rate - whalf, rate + whalf)

    elif method == "waldccv":
        # based on WCC in Barker 2002
        # add 0.5 event, not 0.5 event rate as in BARKER waldcc
        whalf = stats.norm.isf(alpha) * np.sqrt((rate + 0.5 / n) / n)
        ci = (rate - whalf, rate + whalf)

    elif method == "score":
        crit = stats.norm.isf(alpha)
        center = count + crit**2 / 2
        whalf = crit * np.sqrt(count + crit**2 / 4)
        ci = ((center - whalf) / n, (center + whalf) / n)

    elif method == "midp-c":
        # note local alpha above is for one tail
        if np.any(np.greater_equal(alpha, 0.5) & np.greater(count, 0)):
            # the start interval of the root search needs 2 * alpha < 1
            raise ValueError(
                "alpha must be smaller than 0.5 for a one-sided interval of "
                f"method 'midp-c' with a positive count, got {alpha}"
            )
        ci = _invert_test_confint(
            count, n, alpha=2 * alpha, method="midp-c", method_start="exact-c"
        )

    elif method == "sqrt":
        # invert the sqrt test: |sqrt(count) - sqrt(n * rate)| <= crit / 2
        # sqrt(n * rate) cannot be negative, so the lower limit is clipped
        # at 0 before squaring (needed when sqrt(count) < crit / 2).
        crit = stats.norm.isf(alpha)
        center = np.sqrt(count)
        whalf = crit / 2
        ci = (
            np.maximum(center - whalf, 0) ** 2 / n,
            (center + whalf) ** 2 / n,
        )

    elif method == "sqrt-cent":
        crit = stats.norm.isf(alpha)
        center = count + crit**2 / 4
        whalf = crit * np.sqrt(count + 3 / 8)
        ci = ((center - whalf) / n, (center + whalf) / n)

    elif method == "sqrt-centcc":
        # drop with cc, does not match cipoisson in R survival
        crit = stats.norm.isf(alpha)
        # avoid sqrt of negative value if count=0
        center_low = np.sqrt(np.maximum(count + 3 / 8 - 0.5, 0))
        center_upp = np.sqrt(count + 3 / 8 + 0.5)
        whalf = crit / 2
        # above is for ci of count
        ci = (
            ((np.maximum(center_low - whalf, 0)) ** 2 - 3 / 8) / n,
            ((center_upp + whalf) ** 2 - 3 / 8) / n,
        )

        # crit = stats.norm.isf(alpha)
        # center = count
        # whalf = crit * np.sqrt((count + 3 / 8 + 0.5))
        # ci = ((center - whalf - 0.5) / n, (center + whalf + 0.5) / n)

    elif method == "sqrt-a":
        # anscombe, based on Swift 2009 (with transformation to rate)
        crit = stats.norm.isf(alpha)
        center = np.sqrt(count + 3 / 8)
        whalf = crit / 2
        # above is for ci of count
        ci = (
            ((np.maximum(center - whalf, 0)) ** 2 - 3 / 8) / n,
            ((center + whalf) ** 2 - 3 / 8) / n,
        )

    elif method == "sqrt-v":
        # vandenbroucke, based on Swift 2009 (with transformation to rate)
        crit = stats.norm.isf(alpha)
        center = np.sqrt(count + (crit**2 + 2) / 12)
        whalf = crit / 2
        # above is for ci of count
        ci = (np.maximum(center - whalf, 0)) ** 2 / n, (center + whalf) ** 2 / n

    elif method in ["gamma", "exact-c"]:
        # garwood exact, gamma
        low = stats.gamma.ppf(alpha, count) / exposure
        upp = stats.gamma.isf(alpha, count + 1) / exposure
        if np.isnan(low).any():
            # case with count = 0
            if np.size(low) == 1:
                low = 0.0
            else:
                low[np.isnan(low)] = 0.0

        ci = (low, upp)

    elif method.startswith("jeff"):
        # jeffreys, gamma
        countc = count + 0.5
        low = stats.gamma.ppf(alpha, countc) / exposure
        upp = stats.gamma.isf(alpha, countc) / exposure
        # the lower limit is 0 for count 0, so that the interval contains the
        # estimate
        low = np.where(count == 0, 0.0, low)
        ci = (low, upp)

    else:
        raise ValueError(f"unknown method {method}")

    if alternative == "larger":
        ci = (np.zeros_like(ci[1]), ci[1])
    elif alternative == "smaller":
        ci = (ci[0], np.full_like(ci[0], np.inf))

    # a rate is not negative, also the upper limit of "larger" if alpha > 0.5
    ci = (np.maximum(ci[0], 0), np.maximum(ci[1], 0))
    return wrap(ci)


@_returns_python_scalars
def tolerance_int_poisson(
    count,
    exposure,
    prob=0.95,
    exposure_new=1.0,
    method=None,
    alpha=0.05,
    alternative="two-sided",
):
    """
    Tolerance interval for a poisson observation

    Parameters
    ----------
    count : array_like
        Observed count, number of events.
    exposure : array_like
        Currently this is total exposure time of the count variable.
    prob : float or array_like in (0, 1), optional
        Probability of poisson interval, often called "content".
        With known parameters, each tail would have at most probability
        ``1 - prob / 2`` in the two-sided interval.
    exposure_new : float, optional
        Exposure of the new or predicted observation.
    method : str, optional
        Method to used for confidence interval of the estimate of the
        poisson rate, used in `confint_poisson`.
        This is required, there is currently no default method.
    alpha : float or array_like in (0, 1), optional
        Significance level for the confidence interval of the estimate of the
        Poisson rate. Nominal coverage of the confidence interval is
        1 - alpha.
    alternative : {"two-sided", "larger", "smaller"}, optional
        The tolerance interval can be two-sided or one-sided.
        Alternative "larger" provides the upper bound of the confidence
        interval, larger counts are outside the interval.

    Returns
    -------
    tuple (low, upp)
        Limits of tolerance interval, floats, ndarrays, or Series or
        DataFrames with the index of the pandas arguments.
        The tolerance interval is a closed interval, that is both ``low`` and
        ``upp`` are in the interval.

    Notes
    -----
    .. versionchanged:: 0.16.0

       The limit 0 or infinity of a one-sided interval is a float with the shape of the
       other limit. It was a scalar, and 0 was an integer.

       Complex ``count``, ``exposure``, ``prob``, ``exposure_new`` and ``alpha`` with a
       nonzero imaginary part are deprecated and give a ``FutureWarning``. They will
       raise a ``TypeError`` after statsmodels 0.18 is released.

       Pandas arguments give Series or DataFrame limits with their index; the
       limits were ndarrays. The arguments are used by position, as arrays, so
       that Series with different indexes give ndarray limits.

    See Also
    --------
    confint_poisson
    confint_quantile_poisson

    References
    ----------
    .. [1] Hahn, Gerald J., and William Q. Meeker. 1991. Statistical Intervals:
       A Guide for Practitioners. 1st ed. Wiley Series in Probability and
       Statistics. Wiley. https://doi.org/10.1002/9780470316771.
    .. [2] Hahn, Gerald J., and Ramesh Chandra. 1981. “Tolerance Intervals for
       Poisson and Binomial Variables.” Journal of Quality Technology 13 (2):
       100-110. https://doi.org/10.1080/00224065.1981.11980998.
    """
    # pandas arguments are paired by position, as arrays, and the limits
    # get their index, or by label with the option future.match_labels
    match = _match_elementwise(
        count,
        exposure,
        prob,
        alpha,
        names=["count", "exposure", "prob", "alpha"],
        func="tolerance_int_poisson",
    )
    count, exposure, prob, alpha = match.arrays
    wrap = _result_wrapper(match)
    exposure_new = _check_complex(exposure_new, "exposure_new")
    count, exposure, prob, alpha = (
        array_like(x, name, dtype=np.floating, mindim=0, allow_complex=False)[()]
        for x, name in (
            (count, "count"),
            (exposure, "exposure"),
            (prob, "prob"),
            (alpha, "alpha"),
        )
    )
    if np.any(np.asarray(count) < 0):
        raise ValueError("count must be non-negative")
    if np.any(np.asarray(exposure) <= 0):
        raise ValueError("exposure must be positive")
    if not np.all(np.greater(prob, 0) & np.less(prob, 1)):
        raise ValueError(f"prob must be in the range (0, 1), got {prob}")
    if not np.all(np.greater(alpha, 0) & np.less(alpha, 1)):
        raise ValueError(f"alpha must be in the range (0, 1), got {alpha}")

    alternative = string_like(
        alternative, "alternative", options=("two-sided", "larger", "smaller"),
        lower=False,
    )
    prob_tail = 1 - prob
    alpha_ = alpha
    if alternative != "two-sided":
        # confint_poisson does not have one-sided alternatives
        alpha_ = alpha * 2
    low, upp = confint_poisson(count, exposure, method=method, alpha=alpha_)

    if exposure_new != 1:
        low *= exposure_new
        upp *= exposure_new

    if alternative == "two-sided":
        low_pred = stats.poisson.ppf(prob_tail / 2, low)
        upp_pred = stats.poisson.ppf(1 - prob_tail / 2, upp)
    elif alternative == "larger":
        upp_pred = stats.poisson.ppf(1 - prob_tail, upp)
        low_pred = np.zeros_like(upp_pred)
    else:  # alternative == "smaller"
        low_pred = stats.poisson.ppf(prob_tail, low)
        upp_pred = np.full_like(low_pred, np.inf)

    # clip -1 of ppf(0)
    low_pred = np.maximum(low_pred, 0)
    return wrap((low_pred, upp_pred))


@_returns_python_scalars
def confint_quantile_poisson(
    count,
    exposure,
    prob,
    exposure_new=1.0,
    method=None,
    alpha=0.05,
    alternative="two-sided",
):
    """
    Confidence interval for quantile of poisson random variable

    Parameters
    ----------
    count : array_like
        Observed count, number of events.
    exposure : array_like
        Currently this is total exposure time of the count variable.
    prob : float or array_like in (0, 1)
        Probability for the quantile, e.g., 0.95 to get the upper 95% quantile.
        With known mean mu, the quantile would be poisson.ppf(prob, mu).
    exposure_new : float, optional
        Exposure of the new or predicted observation.
    method : str, optional
        Method to used for confidence interval of the estimate of the
        poisson rate, used in `confint_poisson`.
        This is required, there is currently no default method.
    alpha : float or array_like in (0, 1), optional
        Significance level for the confidence interval of the estimate of the
        Poisson rate. Nominal coverage of the confidence interval is
        1 - alpha.
    alternative : {"two-sided", "larger", "smaller"}, optional
        The tolerance interval can be two-sided or one-sided.
        Alternative "larger" provides the upper bound of the confidence
        interval, larger counts are outside the interval.

    Returns
    -------
    tuple (low, upp)
        Limits of tolerance interval, floats, ndarrays, or Series or
        DataFrames with the index of the pandas arguments.
        The confidence interval is a closed interval, that is both ``low``
        and ``upp`` are in the interval.

    See Also
    --------
    confint_poisson
    tolerance_int_poisson

    Notes
    -----
    .. versionchanged:: 0.16.0

       The limit 0 or infinity of a one-sided interval is a float with the shape of the
       other limit. It was a scalar, and 0 was an integer.

       Complex ``count``, ``exposure``, ``prob``, ``exposure_new`` and ``alpha`` with a
       nonzero imaginary part are deprecated and give a ``FutureWarning``. They will
       raise a ``TypeError`` after statsmodels 0.18 is released.

       Pandas arguments give Series or DataFrame limits with their index; the
       limits were ndarrays. The arguments are used by position, as arrays, so
       that Series with different indexes give ndarray limits.

    References
    ----------
    Hahn, Gerald J, and William Q Meeker. 2010. Statistical Intervals: A Guide
    for Practitioners.
    """
    # pandas arguments are paired by position, as arrays, and the limits
    # get their index, or by label with the option future.match_labels
    match = _match_elementwise(
        count,
        exposure,
        prob,
        alpha,
        names=["count", "exposure", "prob", "alpha"],
        func="confint_quantile_poisson",
    )
    count, exposure, prob, alpha = match.arrays
    wrap = _result_wrapper(match)
    exposure_new = _check_complex(exposure_new, "exposure_new")
    count, exposure, prob, alpha = (
        array_like(x, name, dtype=np.floating, mindim=0, allow_complex=False)[()]
        for x, name in (
            (count, "count"),
            (exposure, "exposure"),
            (prob, "prob"),
            (alpha, "alpha"),
        )
    )
    if np.any(np.asarray(count) < 0):
        raise ValueError("count must be non-negative")
    if np.any(np.asarray(exposure) <= 0):
        raise ValueError("exposure must be positive")
    if not np.all(np.greater(prob, 0) & np.less(prob, 1)):
        raise ValueError(f"prob must be in the range (0, 1), got {prob}")
    if not np.all(np.greater(alpha, 0) & np.less(alpha, 1)):
        raise ValueError(f"alpha must be in the range (0, 1), got {alpha}")

    alternative = string_like(
        alternative, "alternative", options=("two-sided", "larger", "smaller"),
        lower=False,
    )
    alpha_ = alpha
    if alternative != "two-sided":
        # confint_poisson does not have one-sided alternatives
        alpha_ = alpha * 2
    low, upp = confint_poisson(count, exposure, method=method, alpha=alpha_)
    if exposure_new != 1:
        low *= exposure_new
        upp *= exposure_new

    if alternative == "two-sided":
        low_pred = stats.poisson.ppf(prob, low)
        upp_pred = stats.poisson.ppf(prob, upp)
    elif alternative == "larger":
        upp_pred = stats.poisson.ppf(prob, upp)
        low_pred = np.zeros_like(upp_pred)
    else:  # alternative == "smaller"
        low_pred = stats.poisson.ppf(prob, low)
        upp_pred = np.full_like(low_pred, np.inf)

    # clip -1 of ppf(0)
    low_pred = np.maximum(low_pred, 0)
    return wrap((low_pred, upp_pred))


def _limits_elementwise(func, *args, **kwds):
    """
    Confidence limits of a scalar inversion for each element of the arguments

    Parameters
    ----------
    func : callable
        ``func(*args, **kwds)`` returns the lower and the upper limit for
        scalar ``args``.
    *args : array_like
        Arguments of `func` that broadcast to a common shape.
    **kwds
        Keyword arguments of `func`.

    Returns
    -------
    tuple
        Lower and upper confidence limits, arrays with the broadcast shape of
        `args`.
    """
    arrays = np.broadcast_arrays(*(np.asarray(x, dtype=np.double) for x in args))
    low, upp = np.empty(arrays[0].shape), np.empty(arrays[0].shape)
    for idx in np.ndindex(arrays[0].shape):
        low[idx], upp[idx] = func(*(x[idx].item() for x in arrays), **kwds)
    return low, upp


def _invert_test_confint(
    count, nobs, alpha=0.05, method="midp-c", method_start="exact-c"
):
    """
    Invert hypothesis test to get confidence interval

    Parameters
    ----------
    count : array_like
        Observed count, number of events.
    nobs : array_like
        Total exposure time of the count variable.
    alpha : array_like in (0, 1), optional
        Significance level, nominal coverage of the confidence interval is
        1 - alpha.
    method : str, optional
        Method to use for the p-value in the inverted hypothesis test.
    method_start : str, optional
        Method used to compute the starting confidence interval for the
        numerical inversion.

    Returns
    -------
    tuple
        Lower and upper confidence limits, scalars for scalar arguments and
        arrays with the broadcast shape of the arguments otherwise.
    """
    if np.broadcast_shapes(np.shape(count), np.shape(nobs), np.shape(alpha)):
        # the test is inverted for each element
        return _limits_elementwise(
            _invert_test_confint,
            count,
            nobs,
            alpha,
            method=method,
            method_start=method_start,
        )
    count = array_like(count, "count", dtype=np.double)
    nobs = array_like(nobs, "nobs", dtype=np.double)
    count = count.item()
    nobs = nobs.item()

    if count == 0:
        # The two-sided mid-p value is exp(-nobs * rate), which is 1 at rate 0.
        # There is no lower root, the lower limit is 0, and the upper limit
        # solves exp(-nobs * rate) = alpha.
        return np.float64(0), np.float64(-np.log(alpha) / nobs)

    # The limits are the roots of the one-sided p-values, which are monotone
    # in the rate: the "larger" p-value increases and the "smaller" p-value
    # decreases. The two-sided p-value is twice the smaller of the two, so
    # these are also the roots of the two-sided p-value minus alpha.
    # The mid-p tails are smaller than the exact tails, so the central exact
    # interval at the same alpha brackets both roots. A local minimizer of
    # (pvalue - alpha)**2 can step to negative rates, which test_poisson
    # rejects, and stops at an absolute tolerance that is coarse for small
    # rates.
    ci_start = confint_poisson(count, nobs, method=method_start, alpha=alpha)
    low_start, upp_start = float(ci_start[0]), float(ci_start[1])

    def pvalue(r, alternative):
        res = test_poisson(count, nobs, value=r, method=method, alternative=alternative)
        return res.pvalue - alpha / 2

    low = optimize.brentq(
        pvalue, low_start, upp_start, args=("larger",), xtol=1e-300, rtol=1e-13
    )
    upp = optimize.brentq(
        pvalue, low_start, upp_start, args=("smaller",), xtol=1e-300, rtol=1e-13
    )
    return np.float64(low), np.float64(upp)


def _invert_test_confint_2indep(
    count1,
    exposure1,
    count2,
    exposure2,
    alpha=0.05,
    method="score",
    compare="diff",
):
    """
    Invert hypothesis test to get confidence interval for 2indep

    Parameters
    ----------
    count1 : float or array_like
        Number of events in first sample, treatment group. Arrays of counts,
        exposures and alpha broadcast, and the test is inverted for each
        element.
    exposure1 : float or array_like
        Total exposure (time * subjects) in first sample.
    count2 : float or array_like
        Number of events in second sample, control group.
    exposure2 : float or array_like
        Total exposure (time * subjects) in second sample.
    alpha : array_like in (0, 1), optional
        Significance level, nominal coverage of the confidence interval is
        1 - alpha.
    method : str, optional
        Method to use for the p-value in the inverted hypothesis test.
    compare : {'diff', 'ratio'}, optional
        Whether the confidence interval is for the difference or the ratio
        of the two rates.

    Returns
    -------
    tuple
        Lower and upper confidence limits, scalars for scalar arguments and
        arrays with the broadcast shape of the arguments otherwise.

    Notes
    -----
    The p-value of the score test is 1 at the estimate and decreases on both
    sides of it, so the confidence interval is the set between the two roots
    of ``pvalue - alpha`` next to the estimate. Each root is bracketed by
    steps of doubling length away from the estimate, until the p-value is
    below alpha, and then found with ``brentq``. The ratio is inverted on the
    log scale, x = log(ratio * exposure1 / exposure2). With a zero count the
    estimate of the ratio is 0 or inf, the p-value goes to 1 there, and that
    limit is 0 or inf.

    A local minimizer of (pvalue - alpha)**2 stops where the p-value is flat,
    for example at 0 far from the estimate, which is not a limit.
    """
    args = {
        "count1": count1,
        "exposure1": exposure1,
        "count2": count2,
        "exposure2": exposure2,
    }
    if np.broadcast_shapes(*(np.shape(x) for x in [*args.values(), alpha])):
        # the test is inverted for each element
        return _limits_elementwise(
            _invert_test_confint_2indep,
            *args.values(),
            alpha,
            method=method,
            compare=compare,
        )
    values = {name: array_like(x, name, dtype=np.double) for name, x in args.items()}
    y1, n1, y2, n2 = (x.item() for x in values.values())

    if compare == "ratio":
        if y1 == 0 and y2 == 0:
            # the test statistic is 0 / 0 for all ratios
            return np.float64(0), np.float64(np.inf)
        with np.errstate(divide="ignore"):
            x_est = np.log(y1) - np.log(y2)
        step = 1.0
    else:
        x_est = y1 / n1 - y2 / n2
        # standard error of the 'waldccv' interval, positive for zero counts
        step = np.sqrt((y1 + 0.5) / n1**2 + (y2 + 0.5) / n2**2)

    def func(x):
        if x == x_est:
            # The p-value is 1 at the estimate. With two zero counts the
            # score statistic of the difference is 0 / 0 there.
            return 1 - alpha
        value = np.exp(x) * n2 / n1 if compare == "ratio" else x
        res = test_poisson_2indep(
            y1, n1, y2, n2, value=value, method=method, compare=compare
        )
        return res.pvalue - alpha

    def step_until(x, sign, inside):
        # Step from x in direction sign with doubling steps until func(x) > 0
        # is `inside`, return the last two points
        x_prev, size = x, step
        # x is finite unless alpha is not in (0, 1)
        while np.isfinite(x) and (func(x) > 0) != inside:
            x_prev, x = x, x + sign * size
            size *= 2
        return x_prev, x

    if np.isfinite(x_est):
        x_in = x_est
    else:
        # A zero count, start at the estimate with 0.5 added to the counts
        # and step towards the estimate 0 or inf until the test does not
        # reject.
        x_start = np.log(y1 + 0.5) - np.log(y2 + 0.5)
        x_in = step_until(x_start, np.sign(x_est), inside=True)[1]

    limits = []
    for sign in (-1, 1):
        if x_est == sign * np.inf:
            # the limit is the estimate, the ratio 0 or inf
            limits.append(x_est)
            continue
        x_last, x_out = step_until(x_in, sign, inside=False)
        limits.append(
            optimize.brentq(
                func, *sorted((x_last, x_out)), xtol=1e-14 * step, rtol=1e-14
            )
        )
    if compare == "ratio":
        limits = [np.exp(x) * n2 / n1 for x in limits]
    return np.float64(limits[0]), np.float64(limits[1])


def _confint_score_log_ratio(y1, n1, y2, n2, alpha):
    """
    Confidence interval for the rate ratio by inverting the 'score-log' test.

    With t = log(ratio * n1 / n2), N = y1 + y2 and L = log(y1 / y2), the
    'score-log' (W4A) statistic of ``test_poisson_2indep`` is

        z(t) = sqrt(N) * (L - t) / (2 * cosh(t / 2))

    |z(t)| is not monotone on either side of L: it goes back to 0 as
    t -> -inf and t -> inf, so the set of not rejected ratios is not an
    interval. The confidence interval is the part of that set that contains
    the estimate. On each side of L, sqrt(N) * |L - t| - 2 * crit * cosh(t / 2)
    is concave with its maximum at t = -+2 * arcsinh(sqrt(N) / crit). If that
    maximum is not positive, no ratio on that side is rejected and the limit
    is 0 or inf.

    ``alpha`` is the one-tail level, ``crit = norm.isf(alpha)``.
    """
    y1, n1, y2, n2 = float(y1), float(n1), float(y2), float(n2)
    if np.isnan(y1) or np.isnan(y2):
        # a missing count, or an element of array counts with a zero count
        return np.nan, np.nan
    crit = stats.norm.isf(alpha)
    nt = y1 + y2
    lr = np.log(y1 / y2)
    s = np.sqrt(nt)

    def g(t, sign):
        return s * sign * (lr - t) - 2 * crit * np.cosh(t / 2)

    t_peak = 2 * np.arcsinh(s / crit)
    # lower limit, t < lr
    t_lo = -t_peak
    if t_lo < lr and g(t_lo, 1) > 0:
        low = np.exp(optimize.brentq(g, t_lo, lr, args=(1,), xtol=1e-14))
    else:
        low = 0.0
    # upper limit, t > lr
    t_up = t_peak
    if t_up > lr and g(t_up, -1) > 0:
        upp = np.exp(optimize.brentq(g, lr, t_up, args=(-1,), xtol=1e-14))
    else:
        upp = np.inf
    # transform from ratio of expected counts to ratio of rates
    return low * n2 / n1, upp * n2 / n1


method_names_poisson_2indep = {
    "test": {
        "ratio": [
            "wald",
            "score",
            "score-log",
            "wald-log",
            "exact-cond",
            "cond-midp",
            "sqrt",
            "etest-score",
            "etest-wald",
        ],
        "diff": ["wald", "score", "waldccv", "etest-score", "etest-wald"],
    },
    "confint": {
        "ratio": [
            "waldcc",
            "score",
            "score-log",
            "wald-log",
            "sqrtcc",
            "mover",
        ],
        "diff": ["wald", "score", "waldccv", "mover"],
    },
}


@dataclass(frozen=True, slots=True)
class PoissonTest2indepResult(LimitedIterationMixin[float]):
    """
    Result of :func:`test_poisson_2indep`.

    Parameters
    ----------
    statistic : float, ndarray, Series or DataFrame
        Test statistic.
    pvalue : float, ndarray, Series or DataFrame
        p-value of the test.
    distribution : str
        Name of the reference distribution used for `pvalue`.
    compare : {"diff", "ratio"}
        Whether the test is for the difference or ratio of the two rates.
    method : str
        Method used to compute the test statistic and p-value.
    alternative : str
        The alternative hypothesis used for the test.
    rates : tuple
        The two observed rates, ``(rate1, rate2)``.
    ratio : float, ndarray, Series or DataFrame
        The observed rate ratio, ``rate1 / rate2``.
    diff : float, ndarray, Series or DataFrame
        The observed rate difference, ``rate1 - rate2``.
    value : float, ndarray, Series or DataFrame
        Value of the ratio or difference under the null hypothesis.
    rates_cmle : tuple or None
        Constrained maximum likelihood estimates of the two rates under
        the null hypothesis, ``(rate1_cmle, rate2_cmle)``. Only set for
        ``compare="diff"`` and ``method="score"``, otherwise None.

    Notes
    -----
    Unpacks as ``statistic, pvalue = result``. Other values are only
    accessible using attributes.

    For array arguments the values are arrays, and Series or DataFrames with
    the index of the pandas arguments of the function.
    """

    _iter_fields: ClassVar[tuple[str, ...]] = ("statistic", "pvalue")

    statistic: float
    pvalue: float
    distribution: str
    compare: str
    method: str
    alternative: str
    rates: tuple
    ratio: float
    diff: float
    value: float
    rates_cmle: tuple | None


def _check_counts_exposures_2indep(y1, n1, y2, n2):
    # counts and exposures of two independent samples
    if np.any(y1 < 0) or np.any(y2 < 0):
        raise ValueError("count1 and count2 must be non-negative")
    if np.any(n1 <= 0) or np.any(n2 <= 0):
        raise ValueError("exposure1 and exposure2 must be positive")


def _positive_counts_log(y1, y2, count1, count2, method, other_methods):
    # the methods based on the log of the ratio of the counts need positive
    # counts. Two scalar counts raise for a zero count, arrays of counts are
    # returned with nan in the elements that have a zero count
    zero = (y1 == 0) | (y2 == 0)
    if not np.any(zero):
        return y1, y2
    if np.ndim(zero) == 0:
        raise ValueError(
            f"count1 and count2 must be positive with method '{method}', the "
            f"log of a zero count is undefined, got count1={count1}, "
            f"count2={count2}. Use method {other_methods} for zero counts."
        )
    return np.where(zero, np.nan, y1), np.where(zero, np.nan, y2)


def test_poisson_2indep(
    count1,
    exposure1,
    count2,
    exposure2,
    value=None,
    method=None,
    compare="ratio",
    alternative="two-sided",
    etest_kwds=None,
):
    """
    Test for comparing two sample Poisson intensity rates

    Rates are defined as expected count divided by exposure.

    The Null and alternative hypothesis for the rates, rate1 and rate2, of two
    independent Poisson samples are

    for compare = 'diff'

    - H0: rate1 - rate2 - value = 0
    - H1: rate1 - rate2 - value != 0  if alternative = 'two-sided'
    - H1: rate1 - rate2 - value > 0   if alternative = 'larger'
    - H1: rate1 - rate2 - value < 0   if alternative = 'smaller'

    for compare = 'ratio'

    - H0: rate1 / rate2 - value = 0
    - H1: rate1 / rate2 - value != 0  if alternative = 'two-sided'
    - H1: rate1 / rate2 - value > 0   if alternative = 'larger'
    - H1: rate1 / rate2 - value < 0   if alternative = 'smaller'

    .. versionchanged:: 0.16.0

       The nan ``statistic`` of the methods 'exact-cond' and 'cond-midp' has the shape
       of ``pvalue``. It was a scalar.

       NumPy integer and boolean counts and exposures are converted to double. The
       products of int8 counts overflowed and gave wrong score tests.

       NumPy integer and boolean ``value`` is converted to double as well, and a list
       or tuple to an array. With ``compare="diff"`` the score test multiplies
       ``value`` by 4, which overflowed for int8 values from 32 (from 5 for an int8
       Series) and repeated a list instead of multiplying it, so the statistic was
       wrong. The e-tests gave a nan p-value or raised a ``ValueError`` for an int8
       value from 32.

       Pandas arguments give pandas results: ``statistic``, ``pvalue``, ``rates``,
       ``ratio``, ``diff``, ``value`` and ``rates_cmle`` are Series or DataFrames
       with the index of the pandas arguments. They were ndarrays or pandas objects,
       depending on the method and the argument. The arguments are used by position,
       as arrays, so that Series with different indexes give ndarray results; with
       method 'waldccv' some of them were aligned by label.

       Complex ``count1``, ``exposure1``, ``count2``, ``exposure2`` and ``value`` with a
       nonzero imaginary part are deprecated and give a ``FutureWarning``. They will
       raise a ``TypeError`` after statsmodels 0.18 is released.

       With method 'wald-log' or 'score-log', the log of the ratio of the counts
       is not finite for a zero count. Two scalar counts raise a ``ValueError``,
       as in ``confint_poisson_2indep``, and with array counts the statistic and
       p-value of the elements with a zero count are nan. 'wald-log' returned a
       nan statistic and p-value, 'score-log' an infinite statistic with a
       p-value of 0 if one count is 0, with a ``RuntimeWarning``. Use 'score' or
       'exact-cond' for zero counts. A zero ``count2`` gives an infinite
       ``ratio`` without a ``RuntimeWarning``.

    Parameters
    ----------
    count1 : int or array_like
        Number of events in first sample, treatment group. All methods
        except the etests ('etest', 'etest-score' and 'etest-wald') accept
        an array of counts and compute the test elementwise; the etests need
        scalar counts.
    exposure1 : float
        Total exposure (time * subjects) in first sample.
    count2 : int or array_like
        Number of events in second sample, control group. Arrays as for
        ``count1``.
    exposure2 : float
        Total exposure (time * subjects) in second sample.
    value : float or array_like, optional
        Value of the ratio or difference of 2 independent rates under the null
        hypothesis. Default is equal rates, i.e., 1 for ratio and 0 for diff.
        Arrays as for ``count1``.
    method : str, optional
        Method for the test statistic and the p-value. Defaults to `'score'`.
        see Notes.

        ratio:

        - 'wald': method W1A, wald test, variance based on observed rates
        - 'score': method W2A, score test, variance based on estimate under
          the Null hypothesis
        - 'wald-log': W3A, uses log-ratio, variance based on observed rates
        - 'score-log': W4A, uses log-ratio, variance based on estimate under
          the Null hypothesis
        - 'sqrt': W5A, based on variance stabilizing square root transformation
        - 'exact-cond': exact conditional test based on binomial distribution
           This uses ``binom_test`` which is minlike in the two-sided case.
        - 'cond-midp': midpoint-pvalue of exact conditional test
        - 'etest' or 'etest-score': etest with score test statistic
        - 'etest-wald': etest with wald test statistic

        diff:

        - 'wald',
        - 'waldccv'
        - 'score'
        - 'etest-score' or 'etest': etest with score test statistic
        - 'etest-wald': etest with wald test statistic

    compare : {'diff', 'ratio'}, optional
        Default is "ratio".
        If compare is `ratio`, then the hypothesis test is for the
        rate ratio defined by ratio = rate1 / rate2.
        If compare is `diff`, then the hypothesis test is for
        diff = rate1 - rate2.
    alternative : {"two-sided", "larger", "smaller"}, optional
        The alternative hypothesis, H1, has to be one of the following

        - 'two-sided': H1: ratio, or diff, of rates is not equal to value
        - 'larger' :   H1: ratio, or diff, of rates is larger than value
        - 'smaller' :  H1: ratio, or diff, of rates is smaller than value

        .. deprecated:: 0.15.0

           The aliases ``"2-sided"`` and ``"2s"`` of ``"two-sided"``, ``"l"``
           of ``"larger"`` and ``"s"`` of ``"smaller"`` are deprecated and will
           be removed after statsmodels 0.17 is released.
    etest_kwds : dict, optional
        Additional optional parameters to be passed to the etest_poisson_2indep
        function, namely y_grid.

    Returns
    -------
    PoissonTest2indepResult
        The two main attributes are test statistic `statistic` and p-value
        `pvalue`. See :class:`PoissonTest2indepResult` for the full list.

    Raises
    ------
    ValueError
        If a count is negative or an exposure is not positive, or if a count
        is zero with method 'wald-log' or 'score-log' and both counts are
        scalars.

    See Also
    --------
    tost_poisson_2indep
    etest_poisson_2indep

    Notes
    -----
    The hypothesis tests for compare="ratio" are based on Gu et al 2018.
    The e-tests are also based on ...

    - 'wald': method W1A, wald test, variance based on separate estimates
    - 'score': method W2A, score test, variance based on estimate under Null
    - 'wald-log': W3A, wald test for log transformed ratio
    - 'score-log': W4A, score test for log transformed ratio
    - 'sqrt': W5A, based on variance stabilizing square root transformation
    - 'exact-cond': exact conditional test based on binomial distribution
    - 'cond-midp': midpoint-pvalue of exact conditional test
    - 'etest': etest with score test statistic
    - 'etest-wald': etest with wald test statistic

    The hypothesis test for compare="diff" are mainly based on Ng et al 2007
    and ...

    - wald
    - score
    - etest-score
    - etest-wald

    Note the etests use the constraint maximum likelihood estimate (cmle) as
    parameters for the underlying Poisson probabilities. The constraint cmle
    parameters are the same as in the score test.
    The E-test in Krishnamoorty and Thomson uses a moment estimator instead of
    the score estimator.

    References
    ----------
    .. [1] Gu, Ng, Tang, Schucany 2008: Testing the Ratio of Two Poisson Rates,
       Biometrical Journal 50 (2008) 2, 2008

    .. [2] Ng, H. K. T., K. Gu, and M. L. Tang. 2007. “A Comparative Study of
       Tests for the Difference of Two Poisson Means.”
       Computational Statistics & Data Analysis 51 (6): 3085-99.
       https://doi.org/10.1016/j.csda.2006.02.004.

    """
    # pandas arguments are paired by position, as arrays, and the results
    # get their index, or by label with the option future.match_labels
    match = _match_elementwise(
        count1,
        exposure1,
        count2,
        exposure2,
        value,
        names=["count1", "exposure1", "count2", "exposure2", "value"],
        func="test_poisson_2indep",
    )
    count1, exposure1, count2, exposure2, value = match.arrays
    wrap = _result_wrapper(match)
    # NumPy integer counts and exposures, such as the sum of a uint8 column,
    # overflow or wrap around in the products and differences below
    y1, n1, y2, n2 = (
        array_like(x, name, dtype=np.floating, mindim=0, allow_complex=False)
        for x, name in (
            (count1, "count1"),
            (exposure1, "exposure1"),
            (count2, "count2"),
            (exposure2, "exposure2"),
        )
    )
    # and so do integer values. Python arithmetic with lists and tuples
    # repeats them. Scalars and arrays are used as they are, so that the value
    # in the results keeps its type.
    value = (
        array_like(value, "value", dtype=np.floating, mindim=0, allow_complex=False)
        if isinstance(value, (list, tuple, pd.Series, pd.DataFrame))
        else _to_float(_check_complex(value, "value"))
    )
    _check_counts_exposures_2indep(y1, n1, y2, n2)
    d = n2 / n1
    rate1, rate2 = y1 / n1, y2 / n2
    rates_cmle = None

    compare = string_like(compare, "compare", options=("diff", "ratio"), lower=False)
    if compare == "ratio":
        if method is None:
            # default method
            method = "score"

        if value is None:
            # default value
            value = 1

        r = value
        r_d = r / d  # r1 * n1 / (r2 * n2)

        if method in ("score-log", "wald-log"):
            y1, y2 = _positive_counts_log(
                y1, y2, count1, count2, method, "'score' or 'exact-cond'"
            )
        if method == "score":
            stat = (y1 - y2 * r_d) / np.sqrt((y1 + y2) * r_d)
            dist = "normal"
        elif method == "wald":
            stat = (y1 - y2 * r_d) / np.sqrt(y1 + y2 * r_d**2)
            dist = "normal"
        elif method == "score-log":
            stat = np.log(y1 / y2) - np.log(r_d)
            stat /= np.sqrt((2 + 1 / r_d + r_d) / (y1 + y2))
            dist = "normal"
        elif method == "wald-log":
            stat = (np.log(y1 / y2) - np.log(r_d)) / np.sqrt(1 / y1 + 1 / y2)
            dist = "normal"
        elif method == "sqrt":
            stat = 2 * (np.sqrt(y1 + 3 / 8.0) - np.sqrt((y2 + 3 / 8.0) * r_d))
            stat /= np.sqrt(1 + r_d)
            dist = "normal"
        elif method in ["exact-cond", "cond-midp"]:
            from statsmodels.stats import proportion

            bp = r_d / (1 + r_d)
            y_total = y1 + y2
            pvalue = proportion.binom_test(
                y1, y_total, prop=bp, alternative=alternative
            )
            if method == "cond-midp":
                # not inplace in case we still want binom pvalue
                pvalue = pvalue - 0.5 * stats.binom.pmf(y1, y_total, bp)

            stat = np.full_like(pvalue, np.nan)
            dist = "binomial"
        elif method.startswith("etest"):
            if method.endswith("wald"):
                method_etest = "wald"
            else:
                method_etest = "score"
            if etest_kwds is None:
                etest_kwds = {}

            stat, pvalue = etest_poisson_2indep(
                y1,
                n1,
                y2,
                n2,
                value=value,
                method=method_etest,
                alternative=alternative,
                **etest_kwds,
            )

            dist = "poisson"
        else:
            raise ValueError(f'method "{method}" not recognized')

    else:  # compare == "diff"
        if method is None:
            # default method
            method = "score"
        if value is None:
            value = 0
        if method == "wald":
            stat = (rate1 - rate2 - value) / np.sqrt(rate1 / n1 + rate2 / n2)
            dist = "normal"
            "waldccv"
        elif method == "waldccv":
            stat = rate1 - rate2 - value
            stat /= np.sqrt((y1 + 0.5) / n1**2 + (y2 + 0.5) / n2**2)
            dist = "normal"
        elif method == "score":
            # estimate rates with constraint MLE
            count_pooled = y1 + y2
            rate_pooled = count_pooled / (n1 + n2)
            dt = rate_pooled - value
            r2_cmle = 0.5 * (dt + np.sqrt(dt**2 + 4 * value * y2 / (n1 + n2)))
            r1_cmle = r2_cmle + value

            stat = (rate1 - rate2 - value) / np.sqrt(r1_cmle / n1 + r2_cmle / n2)
            rates_cmle = (r1_cmle, r2_cmle)
            dist = "normal"
        elif method.startswith("etest"):
            if method.endswith("wald"):
                method_etest = "wald"
            else:
                method_etest = "score"
                if method == "etest":
                    method = method + "-score"

            if etest_kwds is None:
                etest_kwds = {}

            stat, pvalue = etest_poisson_2indep(
                y1,
                n1,
                y2,
                n2,
                value=value,
                method=method_etest,
                compare="diff",
                alternative=alternative,
                **etest_kwds,
            )

            dist = "poisson"
        else:
            raise ValueError(f'method "{method}" not recognized')

    if dist == "normal":
        stat, pvalue = _zstat_generic2(stat, 1, alternative)

    rates = (rate1, rate2)
    # the ratio is inf for a zero count2, nan if both counts are zero
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = rate1 / rate2
    diff = rate1 - rate2
    res = PoissonTest2indepResult(
        statistic=wrap(stat),
        pvalue=wrap(pvalue),
        distribution=dist,
        compare=compare,
        method=method,
        alternative=alternative,
        rates=wrap(rates),
        ratio=wrap(ratio),
        diff=wrap(diff),
        value=wrap(value),
        rates_cmle=wrap(rates_cmle),
    )
    return res


def _score_diff(y1, n1, y2, n2, value=0, return_cmle=False):
    """
    Score test and cmle for difference of 2 independent poisson rates

    Parameters
    ----------
    y1 : array_like
        Number of events in first sample.
    n1 : array_like
        Total exposure in first sample.
    y2 : array_like
        Number of events in second sample.
    n2 : array_like
        Total exposure in second sample.
    value : float, optional
        Value of the difference of the two rates under the null hypothesis.
    return_cmle : bool, optional
        If True, also return the constrained maximum likelihood estimates of
        the two rates.

    Returns
    -------
    stat : float
        Score test statistic.
    r1_cmle : float
        Constrained maximum likelihood estimate of the first rate. Only
        returned if ``return_cmle`` is True.
    r2_cmle : float
        Constrained maximum likelihood estimate of the second rate. Only
        returned if ``return_cmle`` is True.
    """
    count_pooled = y1 + y2
    rate1, rate2 = y1 / n1, y2 / n2
    rate_pooled = count_pooled / (n1 + n2)
    dt = rate_pooled - value
    r2_cmle = 0.5 * (dt + np.sqrt(dt**2 + 4 * value * y2 / (n1 + n2)))
    r1_cmle = r2_cmle + value
    eps = 1e-20  # avoid zero division in stat_func
    v = r1_cmle / n1 + r2_cmle / n2
    stat = (rate1 - rate2 - value) / np.sqrt(v + eps)

    if return_cmle:
        return stat, r1_cmle, r2_cmle
    else:
        return stat


@_returns_python_scalars
def etest_poisson_2indep(
    count1,
    exposure1,
    count2,
    exposure2,
    value=None,
    method="score",
    compare="ratio",
    alternative="two-sided",
    y_grid=None,
):
    """
    E-test for ratio of two sample Poisson rates

    Rates are defined as expected count divided by exposure. The Null and
    alternative hypothesis for the rates, rate1 and rate2, of two independent
    Poisson samples are:

    for compare = 'diff'

    - H0: rate1 - rate2 - value = 0
    - H1: rate1 - rate2 - value != 0  if alternative = 'two-sided'
    - H1: rate1 - rate2 - value > 0   if alternative = 'larger'
    - H1: rate1 - rate2 - value < 0   if alternative = 'smaller'

    for compare = 'ratio'

    - H0: rate1 / rate2 - value = 0
    - H1: rate1 / rate2 - value != 0  if alternative = 'two-sided'
    - H1: rate1 / rate2 - value > 0   if alternative = 'larger'
    - H1: rate1 / rate2 - value < 0   if alternative = 'smaller'

    .. versionchanged:: 0.16.0

       Integer and boolean counts and exposures are converted to double. int8 counts
       raised a ``ValueError``.

       Integer and boolean ``value`` is converted to double as well. With
       ``compare="diff"`` the constrained estimates multiply it by 4, which
       overflowed for int8 values from 32 and gave a nan p-value or raised a
       ``ValueError``.

       Complex ``count1``, ``exposure1``, ``count2``, ``exposure2`` and ``value`` with a
       nonzero imaginary part are deprecated and give a ``FutureWarning``. They will
       raise a ``TypeError`` after statsmodels 0.18 is released.

    Parameters
    ----------
    count1 : int
        Number of events in first sample.
    exposure1 : float
        Total exposure (time * subjects) in first sample.
    count2 : int
        Number of events in second sample.
    exposure2 : float
        Total exposure (time * subjects) in second sample.
    value : float, optional
        Value of the ratio or diff of 2 independent rates under the null
        hypothesis. Default is equal rates, i.e., 1 for ratio and 0 for diff.
    method : {"score", "wald"}, optional
        Method for the test statistic that defines the rejection region.
    compare : {'diff', 'ratio'}, optional
        Default is "ratio".
        If compare is `ratio`, then the hypothesis test is for the
        rate ratio defined by ratio = rate1 / rate2.
        If compare is `diff`, then the hypothesis test is for
        diff = rate1 - rate2.
    alternative : {"two-sided", "larger", "smaller"}, optional
        The alternative hypothesis, H1, has to be one of the following

        - 'two-sided': H1: ratio of rates is not equal to value (default)
        - 'larger' :   H1: ratio of rates is larger than value
        - 'smaller' :  H1: ratio of rates is smaller than value

        .. deprecated:: 0.15.0

           The aliases ``"2-sided"`` and ``"2s"`` of ``"two-sided"``, ``"l"``
           of ``"larger"`` and ``"s"`` of ``"smaller"`` are deprecated and will
           be removed after statsmodels 0.17 is released.

    y_grid : array_like, optional
        Grid values for counts of the Poisson distribution used for computing
        the pvalue. By default truncation is based on an upper tail Poisson
        quantiles.

    Returns
    -------
    stat_sample : float
        Test statistic for the sample.
    pvalue : float
        P-value of the e-test.

    Raises
    ------
    ValueError
        If a count is negative or an exposure is not positive.

    References
    ----------
    Gu, Ng, Tang, Schucany 2008: Testing the Ratio of Two Poisson Rates,
    Biometrical Journal 50 (2008) 2, 2008
    Ng, H. K. T., K. Gu, and M. L. Tang. 2007. “A Comparative Study of Tests
    for the Difference of Two Poisson Means.” Computational Statistics & Data
    Analysis 51 (6): 3085-99. https://doi.org/10.1016/j.csda.2006.02.004.
    """
    # NumPy integer counts overflow in the products below
    y1, n1, y2, n2 = (
        array_like(x, name, dtype=np.floating, mindim=0, allow_complex=False)
        for x, name in (
            (count1, "count1"),
            (exposure1, "exposure1"),
            (count2, "count2"),
            (exposure2, "exposure2"),
        )
    )
    # and so does an integer value in the constrained estimates of the diff
    value = array_like(
        value,
        "value",
        dtype=np.floating,
        mindim=0,
        optional=True,
        allow_complex=False,
    )
    alternative = string_like(
        alternative,
        "alternative",
        options=("two-sided", "larger", "smaller"),
        lower=False,
        deprecated={
            "2-sided": "two-sided",
            "2s": "two-sided",
            "l": "larger",
            "s": "smaller",
        },
        removed_after="0.17",
    )
    _check_counts_exposures_2indep(y1, n1, y2, n2)
    d = n2 / n1

    eps = 1e-20  # avoid zero division in stat_func

    compare = string_like(compare, "compare", options=("diff", "ratio"), lower=False)
    if compare == "ratio":
        if value is None:
            # default value
            value = 1

        r = value  # rate1 / rate2
        r_d = r / d
        rate2_cmle = (y1 + y2) / n2 / (1 + r_d)
        rate1_cmle = rate2_cmle * r

        if method == "score":

            def stat_func(x1, x2):
                return (x1 - x2 * r_d) / np.sqrt((x1 + x2) * r_d + eps)

            # TODO: do I need these? return_results ?
            # rate2_cmle = (y1 + y2) / n2 / (1 + r_d)
            # rate1_cmle = rate2_cmle * r
            # rate1 = rate1_cmle
            # rate2 = rate2_cmle
        elif method == "wald":

            def stat_func(x1, x2):
                return (x1 - x2 * r_d) / np.sqrt(x1 + x2 * r_d**2 + eps)

            # rate2_mle = y2 / n2
            # rate1_mle = y1 / n1
            # rate1 = rate1_mle
            # rate2 = rate2_mle
        else:
            raise ValueError("method not recognized")

    else:  # compare == "diff"
        if value is None:
            value = 0
        tmp = _score_diff(y1, n1, y2, n2, value=value, return_cmle=True)
        _, rate1_cmle, rate2_cmle = tmp

        if method == "score":

            def stat_func(x1, x2):
                return _score_diff(x1, n1, x2, n2, value=value)

        elif method == "wald":

            def stat_func(x1, x2):
                rate1, rate2 = x1 / n1, x2 / n2
                stat = rate1 - rate2 - value
                stat /= np.sqrt(rate1 / n1 + rate2 / n2 + eps)
                return stat

        else:
            raise ValueError("method not recognized")

    # The sampling distribution needs to be based on the null hypotheis
    # use constrained MLE from 'score' calculation
    rate1 = rate1_cmle
    rate2 = rate2_cmle
    mean1 = n1 * rate1
    mean2 = n2 * rate2

    stat_sample = stat_func(y1, y2)

    # The following uses a fixed truncation for evaluating the probabilities
    # It will currently only work for small counts, so that sf at truncation
    # point is small
    # We can make it depend on the amount of truncated sf.
    # Some numerical optimization or checks for large means need to be added.
    if y_grid is None:
        threshold = stats.poisson.isf(1e-13, max(mean1, mean2))
        threshold = max(threshold, 100)  # keep at least 100
        y_grid = np.arange(threshold + 1)
    else:
        y_grid = array_like(y_grid, "y_grid", dtype=None, mindim=0, shape=(None,))
    pdf1 = stats.poisson.pmf(y_grid, mean1)
    pdf2 = stats.poisson.pmf(y_grid, mean2)

    stat_space = stat_func(y_grid[:, None], y_grid[None, :])  # broadcasting
    eps = 1e-15  # correction for strict inequality check

    if alternative == "two-sided":
        mask = np.abs(stat_space) >= (np.abs(stat_sample) - eps)
    elif alternative == "larger":
        mask = stat_space >= (stat_sample - eps)
    elif alternative == "smaller":
        mask = stat_space <= (stat_sample + eps)

    pvalue = ((pdf1[:, None] * pdf2[None, :])[mask]).sum()
    return stat_sample, pvalue


@dataclass(frozen=True, slots=True)
class TostPoissonResult(LimitedIterationMixin[float]):
    """
    Result of :func:`tost_poisson_2indep`.

    Parameters
    ----------
    statistic : float, ndarray, Series or DataFrame
        Test statistic of the one-sided test that has the larger pvalue.
    pvalue : float, ndarray, Series or DataFrame
        p-value of the equivalence test given by the larger pvalue of the
        two one-sided tests.
    method : str
        Method used to compute the underlying one-sided tests.
    compare : {"diff", "ratio"}
        Whether the test is for the difference or ratio of the two rates.
    equiv_limits : tuple
        The equivalence margin, ``(low, upp)``.
    results_larger : PoissonTest2indepResult
        Results instance for the one-sided test at the lower equivalence
        margin.
    results_smaller : PoissonTest2indepResult
        Results instance for the one-sided test at the upper equivalence
        margin.
    title : str
        Descriptive title of the equivalence test.

    Notes
    -----
    Unpacks as ``statistic, pvalue = result``. Other values are only
    accessible using attributes.

    For array arguments the values are arrays, and Series or DataFrames with
    the index of the pandas arguments of the function.
    """

    _iter_fields: ClassVar[tuple[str, ...]] = ("statistic", "pvalue")

    statistic: float
    pvalue: float
    method: str
    compare: str
    equiv_limits: tuple
    results_larger: PoissonTest2indepResult
    results_smaller: PoissonTest2indepResult
    title: str


def tost_poisson_2indep(
    count1, exposure1, count2, exposure2, low, upp, method="score", compare="ratio"
):
    """
    Equivalence test based on two one-sided `test_poisson_2indep`

    This assumes that we have two independent poisson samples.

    The Null and alternative hypothesis for equivalence testing are

    for compare = 'ratio'

    - H0: rate1 / rate2 <= low or upp <= rate1 / rate2
    - H1: low < rate1 / rate2 < upp

    for compare = 'diff'

    - H0: rate1 - rate2 <= low or upp <= rate1 - rate2
    - H1: low < rate1 - rate2 < upp

    .. versionchanged:: 0.16.0

       NumPy integer and boolean counts and exposures are converted to double. The
       products of int8 counts overflowed and gave wrong tests.

       Pandas arguments give pandas results: ``statistic``, ``pvalue`` and
       ``equiv_limits`` are Series or DataFrames with the index of the pandas
       arguments, and ``results_larger`` and ``results_smaller`` are the results of
       ``test_poisson_2indep`` with pandas margins as pandas objects. They were
       ndarrays. The arguments are used by position, as arrays, so that Series with
       different indexes give ndarray results.

       Complex ``count1``, ``exposure1``, ``count2``, ``exposure2``, ``low`` and ``upp``
       with a nonzero imaginary part are deprecated and give a ``FutureWarning``. They
       will raise a ``TypeError`` after statsmodels 0.18 is released.

    Parameters
    ----------
    count1 : int
        Number of events in first sample.
    exposure1 : float
        Total exposure (time * subjects) in first sample.
    count2 : int
        Number of events in second sample.
    exposure2 : float
        Total exposure (time * subjects) in second sample.
    low, upp : float or array_like
        Equivalence margin for the ratio or difference of Poisson rates.
    method : str, optional
        TOST uses ``test_poisson_2indep`` and has the same methods.

        ratio:

        - 'wald': method W1A, wald test, variance based on observed rates
        - 'score': method W2A, score test, variance based on estimate under
          the Null hypothesis
        - 'wald-log': W3A, uses log-ratio, variance based on observed rates
        - 'score-log': W4A, uses log-ratio, variance based on estimate under
          the Null hypothesis
        - 'sqrt': W5A, based on variance stabilizing square root transformation
        - 'exact-cond': exact conditional test based on binomial distribution
           This uses ``binom_test`` which is minlike in the two-sided case.
        - 'cond-midp': midpoint-pvalue of exact conditional test
        - 'etest' or 'etest-score': etest with score test statistic
        - 'etest-wald': etest with wald test statistic

        diff:

        - 'wald',
        - 'waldccv'
        - 'score'
        - 'etest-score' or 'etest': etest with score test statistic
        - 'etest-wald': etest with wald test statistic

    compare : {'diff', 'ratio'}, optional
        Default is "ratio".
        If compare is `ratio`, then the equivalence test is for the
        rate ratio defined by ratio = rate1 / rate2.
        If compare is `diff`, then the equivalence test is for
        diff = rate1 - rate2.

    Returns
    -------
    TostPoissonResult
        The two main attributes are test statistic `statistic` and p-value
        `pvalue`. See :class:`TostPoissonResult` for the full list.

    References
    ----------
    Gu, Ng, Tang, Schucany 2008: Testing the Ratio of Two Poisson Rates,
    Biometrical Journal 50 (2008) 2, 2008

    See Also
    --------
    test_poisson_2indep
    confint_poisson_2indep
    """
    # pandas arguments are paired by position, as arrays, and the results
    # get their index, or by label with the option future.match_labels
    match = _match_elementwise(
        count1,
        exposure1,
        count2,
        exposure2,
        low,
        upp,
        names=["count1", "exposure1", "count2", "exposure2", "low", "upp"],
        func="tost_poisson_2indep",
    )
    count1, exposure1, count2, exposure2, low, upp = match.arrays
    wrap = _result_wrapper(match)
    margins = tuple(
        array_like(x, name, dtype=np.floating, mindim=0, allow_complex=False)[()]
        for x, name in ((low, "low"), (upp, "upp"))
    )
    if not np.all(np.less_equal(*margins)):
        raise ValueError(
            "the equivalence interval must satisfy low <= upp, got "
            f"low={margins[0]}, upp={margins[1]}"
        )

    # the one-sided tests at the margins, with pandas margins as pandas
    # objects, so that their results have the types of test_poisson_2indep
    value_low, value_upp = (
        _pandas_result_wrapper(x)(margin)
        for x, margin in zip((low, upp), margins, strict=True)
    )
    # With the option future.match_labels off, the inputs are paired by
    # position, and test_poisson_2indep does not warn again
    with _inputs_paired(not match.matched):
        tt1 = test_poisson_2indep(
            count1,
            exposure1,
            count2,
            exposure2,
            value=value_low,
            method=method,
            compare=compare,
            alternative="larger",
        )
        tt2 = test_poisson_2indep(
            count1,
            exposure1,
            count2,
            exposure2,
            value=value_upp,
            method=method,
            compare=compare,
            alternative="smaller",
        )

    # by position, also for pandas results with different indexes
    stat1, stat2, pv1, pv2 = (
        np.asarray(x) for x in (tt1.statistic, tt2.statistic, tt1.pvalue, tt2.pvalue)
    )
    # idx_max = 1 if t1.pvalue < t2.pvalue else 0
    idx_max = np.asarray(pv1 < pv2, int)
    statistic = np.choose(idx_max, [stat1, stat2])
    pvalue = np.choose(idx_max, [pv1, pv2])

    res = TostPoissonResult(
        statistic=wrap(statistic),
        pvalue=wrap(pvalue),
        method=method,
        compare=compare,
        equiv_limits=wrap(margins),
        results_larger=tt1,
        results_smaller=tt2,
        title="Equivalence test for 2 independent Poisson rates",
    )

    return res


@dataclass(frozen=True, slots=True)
class NonequivalencePoissonResult(LimitedIterationMixin[float]):
    """
    Result of :func:`nonequivalence_poisson_2indep`.

    Parameters
    ----------
    statistic : float, ndarray, Series or DataFrame
        Test statistic of the one-sided test that has the smaller pvalue.
    pvalue : float, ndarray, Series or DataFrame
        p-value of the non-equivalence test, ``2 * min(pvalue_low,
        pvalue_upp)``.
    method : str
        Method used to compute the underlying one-sided tests.
    results_larger : PoissonTest2indepResult
        Results instance for the one-sided test at the lower boundary.
    results_smaller : PoissonTest2indepResult
        Results instance for the one-sided test at the upper boundary.
    title : str
        Descriptive title of the non-equivalence test.

    Notes
    -----
    Unpacks as ``statistic, pvalue = result``. Other values are only
    accessible using attributes.

    For array arguments the values are arrays, and Series or DataFrames with
    the index of the pandas arguments of the function.
    """

    _iter_fields: ClassVar[tuple[str, ...]] = ("statistic", "pvalue")

    statistic: float
    pvalue: float
    method: str
    results_larger: PoissonTest2indepResult
    results_smaller: PoissonTest2indepResult
    title: str


def nonequivalence_poisson_2indep(
    count1, exposure1, count2, exposure2, low, upp, method="score", compare="ratio"
):
    """
    Test for non-equivalence, minimum effect for poisson

    This reverses null and alternative hypothesis compared to equivalence
    testing. The null hypothesis is that the effect, ratio (or diff), is in
    an interval that specifies a range of irrelevant or unimportant
    differences between the two samples.

    The Null and alternative hypothesis comparing the ratio of rates are

    for compare = 'ratio':

    - H0: low < rate1 / rate2 < upp
    - H1: rate1 / rate2 <= low or upp <= rate1 / rate2

    for compare = 'diff':

    - H0: low < rate1 - rate2 < upp
    - H1: rate1 - rate2 <= low or upp <= rate1 - rate2

    .. versionchanged:: 0.16.0

       NumPy integer and boolean counts and exposures are converted to double. The
       products of int8 counts overflowed and gave wrong tests.

       Pandas arguments give pandas results: ``statistic`` and ``pvalue`` are Series
       or DataFrames with the index of the pandas arguments, and ``results_larger``
       and ``results_smaller`` are the results of ``test_poisson_2indep`` with
       pandas margins as pandas objects. They were ndarrays. The arguments are used
       by position, as arrays, so that Series with different indexes give ndarray
       results.

       Complex ``count1``, ``exposure1``, ``count2``, ``exposure2``, ``low`` and ``upp``
       with a nonzero imaginary part are deprecated and give a ``FutureWarning``. They
       will raise a ``TypeError`` after statsmodels 0.18 is released.

       ``statistic`` is the statistic of the one-sided test with the smaller p-value,
       the test that gives ``pvalue``. It was the statistic of the other one-sided
       test.

    Parameters
    ----------
    count1 : int
        Number of events in first sample.
    exposure1 : float
        Total exposure (time * subjects) in first sample.
    count2 : int
        Number of events in second sample.
    exposure2 : float
        Total exposure (time * subjects) in second sample.
    low, upp : float or array_like
        Equivalence margin for the ratio or difference of Poisson rates.
    method : str, optional
        TOST uses ``test_poisson_2indep`` and has the same methods.
    compare : {'diff', 'ratio'}, optional
        Default is "ratio".
        If compare is `ratio`, then the test is for the rate ratio defined
        by ratio = rate1 / rate2.
        If compare is `diff`, then the test is for diff = rate1 - rate2.

    Returns
    -------
    NonequivalencePoissonResult
        The two main attributes are test statistic `statistic` and p-value
        `pvalue`. See :class:`NonequivalencePoissonResult` for the full
        list.

    Notes
    -----
    This is implemented as two one-sided tests at the minimum effect boundaries
    (low, upp) with (nominal) size alpha / 2 each.
    The size of the test is the sum of the two one-tailed tests, which
    corresponds to an equal-tailed two-sided test.
    If low and upp are equal, then the result is the same as the standard
    two-sided test.

    The p-value is computed as `2 * min(pvalue_low, pvalue_upp)` in analogy to
    two-sided equal-tail tests.

    In large samples the nominal size of the test will be below alpha.

    References
    ----------
    .. [1] Hodges, J. L., Jr., and E. L. Lehmann. 1954. Testing the Approximate
       Validity of Statistical Hypotheses. Journal of the Royal Statistical
       Society, Series B (Methodological) 16: 261-68.

    .. [2] Kim, Jae H., and Andrew P. Robinson. 2019. “Interval-Based
       Hypothesis Testing and Its Applications to Economics and Finance.”
       Econometrics 7 (2): 21. https://doi.org/10.3390/econometrics7020021.

    """
    # pandas arguments are paired by position, as arrays, and the results
    # get their index, or by label with the option future.match_labels
    match = _match_elementwise(
        count1,
        exposure1,
        count2,
        exposure2,
        low,
        upp,
        names=["count1", "exposure1", "count2", "exposure2", "low", "upp"],
        func="nonequivalence_poisson_2indep",
    )
    count1, exposure1, count2, exposure2, low, upp = match.arrays
    wrap = _result_wrapper(match)
    margins = tuple(
        array_like(x, name, dtype=np.floating, mindim=0, allow_complex=False)[()]
        for x, name in ((low, "low"), (upp, "upp"))
    )
    if not np.all(np.less_equal(*margins)):
        raise ValueError(
            "the equivalence interval must satisfy low <= upp, got "
            f"low={margins[0]}, upp={margins[1]}"
        )
    # the one-sided tests at the margins, with pandas margins as pandas
    # objects, so that their results have the types of test_poisson_2indep
    value_low, value_upp = (
        _pandas_result_wrapper(x)(margin)
        for x, margin in zip((low, upp), margins, strict=True)
    )
    # With the option future.match_labels off, the inputs are paired by
    # position, and test_poisson_2indep does not warn again
    with _inputs_paired(not match.matched):
        tt1 = test_poisson_2indep(
            count1,
            exposure1,
            count2,
            exposure2,
            value=value_low,
            method=method,
            compare=compare,
            alternative="smaller",
        )
        tt2 = test_poisson_2indep(
            count1,
            exposure1,
            count2,
            exposure2,
            value=value_upp,
            method=method,
            compare=compare,
            alternative="larger",
        )

    # by position, also for pandas results with different indexes
    stat1, stat2, pv1, pv2 = (
        np.asarray(x) for x in (tt1.statistic, tt2.statistic, tt1.pvalue, tt2.pvalue)
    )
    # idx_min = 1 if tt2.pvalue < tt1.pvalue else 0: the statistic of the
    # one-sided test with the smaller p-value
    idx_min = np.asarray(pv2 < pv1, int)
    pvalue = 2 * np.minimum(pv1, pv2)
    statistic = np.choose(idx_min, [stat1, stat2])
    res = NonequivalencePoissonResult(
        statistic=wrap(statistic),
        pvalue=wrap(pvalue),
        method=method,
        results_larger=tt1,
        results_smaller=tt2,
        title="Non-equivalence test for 2 independent Poisson rates",
    )

    return res


@_returns_python_scalars
def confint_poisson_2indep(
    count1,
    exposure1,
    count2,
    exposure2,
    method="score",
    compare="ratio",
    alpha=0.05,
    method_mover="score",
):
    """
    Confidence interval for ratio or difference of 2 indep poisson rates

    .. versionchanged:: 0.16.0

       NumPy integer and boolean counts and exposures are converted to double. The score
       intervals of int8 counts were wrong, and with ``compare="diff"`` also those of
       uint8 counts.

       Pandas arguments give Series or DataFrame limits with their index. They were
       ndarrays for some methods and pandas objects for others, 'wald-log', 'waldcc'
       and 'waldccv', which aligned some of the arguments by label. The arguments
       are used by position, as arrays, so that Series with different indexes give
       ndarray limits. Lists and tuples are converted to arrays; they raised a
       ``TypeError`` with the methods 'wald', 'wald-log', 'waldcc', 'waldccv',
       'sqrtcc' and 'mover'.

       Complex ``count1``, ``exposure1``, ``count2``, ``exposure2`` and ``alpha`` with a
       nonzero imaginary part are deprecated and give a ``FutureWarning``. They will
       raise a ``TypeError`` after statsmodels 0.18 is released.

    Parameters
    ----------
    count1 : int or array_like
        Number of events in first sample. Arrays of counts, exposures and
        ``alpha`` broadcast, and the limits are computed elementwise. 'score'
        and 'score-log' invert a test numerically for each element.

        .. versionchanged:: 0.16.0

           'score' and 'score-log' accept arrays. Arrays with more than one
           element raised an error, and an array with a single element gave
           scalar limits.
    exposure1 : float or array_like
        Total exposure (time * subjects) in first sample.
    count2 : int or array_like
        Number of events in second sample. Arrays as for ``count1``.
    exposure2 : float or array_like
        Total exposure (time * subjects) in second sample.
    method : str, optional
        Method for the test statistic and the p-value. Defaults to `'score'`.
        see Notes.

        ratio:

        - 'wald': NOT YET, method W1A, wald test, variance based on observed
          rates
        - 'waldcc' : like 'wald-log' with 0.5 added to both counts
        - 'score': method W2A, score test, variance based on estimate under
          the Null hypothesis. The lower limit is 0 if ``count1 = 0`` and the
          upper limit is infinite if ``count2 = 0``.

          .. versionchanged:: 0.16.0

             With a zero count both limits used to be at the one limit that
             exists, for example (1.15, 1.15) instead of (0, 1.15).
        - 'wald-log': W3A, uses log-ratio, variance based on observed rates
        - 'score-log': W4A, uses log-ratio, variance based on estimate under
          the Null hypothesis. The p-value of this test is not monotone in
          the ratio, the interval is the set of not rejected ratios that
          contains the estimate. The lower limit is 0 or the upper limit is
          inf if the test does not reject any ratio on that side of the
          estimate, for example when one count is much larger than the
          other; this depends on the counts, not on the exposures. A zero
          count raises a ``ValueError`` or gives nan limits, as with
          'wald-log'.
        - 'sqrt': W5A, based on variance stabilizing square root transformation
        - 'sqrtcc' : Fieller interval for the square root of the ratio of the
          expected counts, based on the square roots of the counts plus 0.5
          [1]_. The upper limit is infinite if ``count2 + 0.5`` is not larger
          than ``crit**2 / 4``, where ``crit`` is the critical value of the
          standard normal distribution (this is ``count2 = 0`` at the default
          ``alpha``). Likewise the lower limit is 0 if ``count1 + 0.5`` is not
          larger than ``crit**2 / 4``.
        - 'exact-cond': NOT YET, exact conditional test based on binomial
          distribution
          This uses ``binom_test`` which is minlike in the two-sided case.
        - 'cond-midp': NOT YET, midpoint-pvalue of exact conditional test
        - 'mover' :

        diff:

        - 'wald',
        - 'waldccv'
        - 'score'
        - 'mover'

        .. versionchanged:: 0.16.0

            The 'score' interval for the ratio has the lower limit 0 if
            ``count1 = 0`` and the upper limit inf if ``count2 = 0``. It
            collapsed to a point, or returned the starting interval if both
            counts are 0.

            The 'score' limits, for the ratio and the difference, are the
            roots of the p-value minus ``alpha`` next to the estimate. With
            ``compare="diff"`` a limit could be a value that the test rejects
            with p-value 0 when the exposures differ a lot, and small limits
            of the ratio were inaccurate.

            The 'score-log' interval for the ratio is the set of not rejected
            ratios that contains the estimate. Previously the numerical
            inversion could return limits at which the p-value was not
            ``alpha``, for small counts. A zero count raises a
            ``ValueError`` for two scalar counts and gives nan limits in the
            elements of array counts; it returned the starting interval of the
            numerical inversion with a ``RuntimeWarning``.

            The upper limit of the 'mover' interval for the ratio is inf if
            the confidence set of the ratio is unbounded, as for
            ``count2 = 0``, and the lower limit is 0 if the set contains 0.
            These limits were nan or negative.

    compare : {'diff', 'ratio'}, optional
        Default is "ratio".
        If compare is `diff`, then the hypothesis test is for
        diff = rate1 - rate2.
        If compare is `ratio`, then the hypothesis test is for the
        rate ratio defined by ratio = rate1 / rate2.
    alpha : float in (0, 1), optional
        Significance level, nominal coverage of the confidence interval is
        1 - alpha.
    method_mover : str, optional
        Method to used for the score confidence interval of the individual
        rates in the 'mover' method.

    Returns
    -------
    tuple (low, upp)
        Confidence limits, floats, ndarrays, or Series or DataFrames with the
        index of the pandas arguments.

    Raises
    ------
    ValueError
        If a count is negative or an exposure is not positive, or if a count
        is zero with method 'wald-log' or 'score-log' and both counts are
        scalars.

    Notes
    -----
    .. versionchanged:: 0.16.0

       With method 'wald-log' or 'score-log', two scalar counts raise a
       ``ValueError`` if one is zero, and with array counts the limits of the
       elements with a zero count are nan. 'wald-log' used to raise a
       ``ZeroDivisionError`` for Python integers, and to return a limit of nan
       with a ``RuntimeWarning`` for NumPy integers. Use 'score' for zero
       counts.

    References
    ----------
    .. [1] Price, Robert M., and Douglas G. Bonett. 2000. "Estimating the
       Ratio of Two Poisson Rates." Computational Statistics & Data Analysis
       34 (3): 345-356. https://doi.org/10.1016/S0167-9473(99)00100-0.
    """
    # pandas arguments are paired by position, as arrays, and the limits
    # get their index, or by label with the option future.match_labels
    match = _match_elementwise(
        count1,
        exposure1,
        count2,
        exposure2,
        alpha,
        names=["count1", "exposure1", "count2", "exposure2", "alpha"],
        func="confint_poisson_2indep",
    )
    count1, exposure1, count2, exposure2, alpha = match.arrays
    wrap = _result_wrapper(match)
    # NumPy integer counts and exposures, such as the sum of a uint8 column,
    # overflow or wrap around in the products and differences below
    y1, n1, y2, n2, alpha = (
        array_like(x, name, dtype=np.floating, mindim=0, allow_complex=False)
        for x, name in (
            (count1, "count1"),
            (exposure1, "exposure1"),
            (count2, "count2"),
            (exposure2, "exposure2"),
            (alpha, "alpha"),
        )
    )
    _check_counts_exposures_2indep(y1, n1, y2, n2)
    rate1, rate2 = y1 / n1, y2 / n2
    alpha = alpha[()] / 2  # two-sided only

    compare = string_like(compare, "compare", options=("diff", "ratio"), lower=False)
    if compare == "ratio":

        if method == "score":
            # The score statistic is -sqrt(count2 * r_d) for count1 = 0, so the
            # p-value goes to 1 as the ratio goes to 0 and the lower limit is
            # 0; for count2 = 0 the upper limit is inf.
            ci = _invert_test_confint_2indep(
                y1,
                n1,
                y2,
                n2,
                alpha=alpha * 2,  # check how alpha is defined
                method="score",
                compare="ratio",
            )

        elif method == "wald-log":
            # the interval is based on the log of the counts
            y1, y2 = _positive_counts_log(y1, y2, count1, count2, method, "'score'")
            crit = stats.norm.isf(alpha)
            c = 0
            center = (y1 + c) / (y2 + c) * n2 / n1
            std = np.sqrt(1 / (y1 + c) + 1 / (y2 + c))

            ci = (center * np.exp(-crit * std), center * np.exp(crit * std))

        elif method == "score-log":
            # log(y1 / y2) is not finite for a zero count, the score-log test
            # rejects every ratio and there is no interval to invert
            y1, y2 = _positive_counts_log(y1, y2, count1, count2, method, "'score'")
            args = (y1, n1, y2, n2, alpha)
            if np.broadcast_shapes(*(np.shape(x) for x in args)):
                # the test is inverted for each element
                ci = _limits_elementwise(_confint_score_log_ratio, *args)
            else:
                ci = _confint_score_log_ratio(*args)

        elif method == "waldcc":
            crit = stats.norm.isf(alpha)
            center = (y1 + 0.5) / (y2 + 0.5) * n2 / n1
            std = np.sqrt(1 / (y1 + 0.5) + 1 / (y2 + 0.5))

            ci = (center * np.exp(-crit * std), center * np.exp(crit * std))

        elif method == "sqrtcc":
            # coded based on Price, Bonett 2000 equ (2.4)
            # Fieller interval for sqrt(mu1 / mu2) of the expected counts,
            # the bounds are then rescaled from counts to rates by n2 / n1
            # With a = sqrt(y1 + 0.5), b = sqrt(y2 + 0.5) and th = sqrt(mu1 / mu2),
            # the interval is the set of th >= 0 with
            # (a - th * b)**2 <= crit**2 / 4 * (1 + th**2), a quadratic in th
            # with leading coefficient denom = b**2 - crit**2 / 4.
            crit = stats.norm.isf(alpha)
            c1, c2 = y1 + 0.5, y2 + 0.5
            center = np.sqrt(c1 * c2)
            # the radicand is negative only if both counts are 0 and alpha is small
            std = 0.5 * np.sqrt(np.maximum(c1 + c2 - 0.25 * crit**2, 0))
            denom = c2 - 0.25 * crit**2

            # (center - crit * std) / denom, without the division by denom. It
            # is negative if c1 < crit**2 / 4, and th is not negative.
            low_sqrt = np.maximum((c1 - 0.25 * crit**2) / (center + crit * std), 0)
            # If denom <= 0 the set is unbounded above.
            with np.errstate(divide="ignore", invalid="ignore"):
                upp_sqrt = (center + crit * std) / denom
            upp_sqrt = np.where(denom > 0, upp_sqrt, np.inf)[()]

            ci = (low_sqrt**2 * n2 / n1, upp_sqrt**2 * n2 / n1)

        elif method == "mover":
            method_p = method_mover
            ci1 = confint_poisson(y1, n1, method=method_p, alpha=2 * alpha)
            ci2 = confint_poisson(y2, n2, method=method_p, alpha=2 * alpha)

            ci = _mover_confint(rate1, rate2, ci1, ci2, contrast="ratio")

        else:
            raise ValueError(f'method "{method}" not recognized')

        ci = (np.maximum(ci[0], 0), ci[1])

    else:  # noqa: PLR5501, compare == "diff" path

        if method == "wald":
            crit = stats.norm.isf(alpha)
            center = rate1 - rate2
            half = crit * np.sqrt(rate1 / n1 + rate2 / n2)
            ci = center - half, center + half

        elif method == "waldccv":
            crit = stats.norm.isf(alpha)
            center = rate1 - rate2
            std = np.sqrt((y1 + 0.5) / n1**2 + (y2 + 0.5) / n2**2)
            half = crit * std
            ci = center - half, center + half

        elif method == "score":
            ci = _invert_test_confint_2indep(
                y1,
                n1,
                y2,
                n2,
                alpha=alpha * 2,  # check how alpha is defined
                method="score",
                compare="diff",
            )

        elif method == "mover":
            method_p = method_mover
            ci1 = confint_poisson(y1, n1, method=method_p, alpha=2 * alpha)
            ci2 = confint_poisson(y2, n2, method=method_p, alpha=2 * alpha)

            ci = _mover_confint(rate1, rate2, ci1, ci2, contrast="diff")
        else:
            raise ValueError(f'method "{method}" not recognized')

    return wrap(ci)


@dataclass(frozen=True, slots=True, kw_only=True)
class PowerResult(LimitedIterationMixin[float]):
    """
    Common base for the power-computation result classes in this module.

    Behaves like the scalar `power` when converted to an array, e.g., with
    ``np.asarray`` or in ``numpy.testing.assert_allclose``, so that it can
    be compared directly against a plain power value.

    Parameters
    ----------
    power : float, ndarray, Series or DataFrame
        Power of the test.
    std_alt : float
        Standard error of the test statistic under the alternative
        hypothesis (without ``sqrt(nobs_1)``).
    nobs_1 : float or int
        Number of observations in sample 1.
    nobs_2 : float or int
        Number of observations in sample 2.
    nobs_ratio : float
        Sample size ratio, ``nobs_2 = nobs_ratio * nobs_1``.
    alpha : float
        Significance level used for the power computation.

    Notes
    -----
    Unpacks as a length-1 sequence, ``(power,) = result``. Other values are
    only accessible using attributes.

    For array arguments the values are arrays, and Series or DataFrames with
    the index of the pandas arguments of the function.
    """

    _iter_fields: ClassVar[tuple[str, ...]] = ("power",)

    power: float
    std_alt: float
    nobs_1: float
    nobs_2: float
    nobs_ratio: float
    alpha: float

    def __array__(self, dtype=None, copy=None):
        return np.asarray(self.power, dtype=dtype)


@dataclass(frozen=True, slots=True, kw_only=True)
class PowerRatioResult(PowerResult):
    """
    Result of :func:`power_poisson_ratio_2indep`.

    Extends :class:`PowerResult` with `p_pooled` and `std_null`.

    Parameters
    ----------
    power : float, ndarray, Series or DataFrame
        Power of the test.
    p_pooled : float or None
        Not currently computed, reserved for future use.
    std_null : float
        Standard error of the test statistic under the null hypothesis
        (without ``sqrt(nobs_1)``).
    std_alt : float
        Standard error of the test statistic under the alternative
        hypothesis (without ``sqrt(nobs_1)``).
    nobs_1 : float or int
        Number of observations in sample 1.
    nobs_2 : float or int
        Number of observations in sample 2.
    nobs_ratio : float
        Sample size ratio, ``nobs_2 = nobs_ratio * nobs_1``.
    alpha : float
        Significance level used for the power computation.

    See Also
    --------
    PowerResult

    Notes
    -----
    Unpacks as a length-1 sequence, ``(power,) = result``. Other values are
    only accessible using attributes.

    For array arguments the values are arrays, and Series or DataFrames with
    the index of the pandas arguments of the function.
    """

    p_pooled: float | None
    std_null: float


def _check_rates(rate1, rate2):
    """
    Check the rates under the alternative of the power functions

    Parameters
    ----------
    rate1, rate2 : float or array_like
        Rates of the two samples under the alternative hypothesis.

    Raises
    ------
    ValueError
        If any element of ``rate1`` or ``rate2`` is zero or negative.
    """
    if np.any(np.asarray(rate1) <= 0) or np.any(np.asarray(rate2) <= 0):
        raise ValueError(
            f"rate1 and rate2 must be positive, got rate1={rate1}, rate2={rate2}"
        )


@_returns_python_scalars
def power_poisson_ratio_2indep(
    rate1,
    rate2,
    nobs1,
    nobs_ratio=1,
    exposure=1,
    value=1,
    alpha=0.05,
    dispersion=1,
    alternative="smaller",
    method_var="alt",
    return_results=True,
):
    """
    Power of test of ratio of 2 independent poisson rates

    This is based on Zhu and Zhu and Lakkis. It does not directly correspond
    to `test_poisson_2indep`.

    .. versionchanged:: 0.16.0

       NumPy integer and boolean sample sizes are converted to double. The square roots
       of int8 and uint8 sample sizes were half precision, which changed the power.

       Pandas arguments give pandas results: the power and the arrays of the result,
       such as ``std_alt``, ``nobs_1``, ``nobs_2`` and ``alpha``, are Series or
       DataFrames with the index of the pandas arguments. They were ndarrays. The
       arguments are used by position, as arrays, so that Series with different
       indexes give ndarray results.

       Complex ``rate1``, ``rate2``, ``nobs1``, ``exposure``, ``value``, ``alpha`` and
       ``dispersion`` with a nonzero imaginary part are deprecated and give a
       ``FutureWarning``. They will raise a ``TypeError`` after statsmodels 0.18 is
       released.

    Parameters
    ----------
    rate1 : float
        Poisson rate for the first sample, treatment group, under the
        alternative hypothesis.
    rate2 : float
        Poisson rate for the second sample, reference group, under the
        alternative hypothesis. Both rates must be positive.

        .. versionchanged:: 0.16.0

            A rate that is not positive raises a ``ValueError``. Previously
            the power was nan, with a ``RuntimeWarning``.
    nobs1 : float or array_like
        Number of observations in sample 1.

        .. deprecated:: 0.16.0

            A nobs1 of 0 with ``method_var="alt"``, where the power is alpha,
            gives a ``FutureWarning`` and will raise a ``ValueError`` in
            statsmodels 0.18.
    nobs_ratio : float, optional
        Sample size ratio, nobs2 = nobs_ratio * nobs1. It must be positive
        and finite.

        .. versionchanged:: 0.16.0

            A nobs_ratio that is not positive and finite raises a
            ``ValueError``. Previously it returned nan, or a power for a
            negative nobs_ratio.
    exposure : float, optional
        Exposure for each observation. Total exposure is nobs1 * exposure
        and nobs2 * exposure.
    value : float or array_like, optional
        Rate ratio, rate1 / rate2, under the null hypothesis. The default of
        1 is the null hypothesis that both rates are equal. The value must be
        positive and finite because the test is based on the log of the rate
        ratio.

        .. versionchanged:: 0.16.0

            The default was changed from 0 to 1. A rate ratio of 0 made
            the power 0, 1 or nan with a divide by zero warning. Values that
            are not positive and finite now raise a ``ValueError``.
    alpha : float or array_like in interval (0,1), optional
        Significance level, e.g., 0.05, is the probability of a type I
        error, that is wrong rejections if the Null Hypothesis is true.
    dispersion : float or array_like, optional
        Dispersion coefficient for quasi-Poisson. Dispersion different from
        one can capture over or under dispersion relative to Poisson
        distribution.
    alternative : {'smaller', 'two-sided', 'larger'}, optional
        Alternative hypothesis whether the power is calculated for a
        one-sided or two-sided test. Default is 'smaller'.

        .. deprecated:: 0.15.0

           The alias ``"2s"`` of ``"two-sided"`` is deprecated and will be
           removed after statsmodels 0.17 is released.
    method_var : {"score", "alt"}, optional
        The variance of the test statistic for the null hypothesis given the
        rates under the alternative can be either equal to the rates under the
        alternative ``method_var="alt"``, or estimated under the constrained
        of the null hypothesis, ``method_var="score"``.
    return_results : bool, optional
        If true, then a results instance with extra information is returned,
        otherwise only the computed power is returned.

    Returns
    -------
    PowerRatioResult, float, ndarray, Series or DataFrame
        If return_results is False, then only the power is returned as a
        float, an ndarray, or a Series or DataFrame for pandas arguments.
        If return_results is True (default), then a
        :class:`PowerRatioResult` result object is returned; it behaves like
        the scalar power in numeric comparisons (e.g., ``assert_allclose``),
        while also exposing `std_null`, `std_alt` and other attributes.

    Raises
    ------
    ValueError
        If ``rate1``, ``rate2`` or ``nobs1`` is not positive, ``nobs_ratio``
        or ``value`` is not positive and finite, ``alpha`` is not in the
        interval (0, 1), or ``dispersion`` is negative.

    References
    ----------
    .. [1] Zhu, Haiyuan. 2017. “Sample Size Calculation for Comparing Two
       Poisson or Negative Binomial Rates in Noninferiority or Equivalence
       Trials.” Statistics in Biopharmaceutical Research, March.
       https://doi.org/10.1080/19466315.2016.1225594
    .. [2] Zhu, Haiyuan, and Hassan Lakkis. 2014. “Sample Size Calculation for
       Comparing Two Negative Binomial Rates.” Statistics in Medicine 33 (3):
       376-87. https://doi.org/10.1002/sim.5947.
    .. [3] PASS documentation
    """
    # pandas arguments are paired by position, as arrays, and the results
    # get their index, or by label with the option future.match_labels
    match = _match_elementwise(
        rate1,
        rate2,
        nobs1,
        nobs_ratio,
        exposure,
        value,
        alpha,
        dispersion,
        names=[
            "rate1",
            "rate2",
            "nobs1",
            "nobs_ratio",
            "exposure",
            "value",
            "alpha",
            "dispersion",
        ],
        func="power_poisson_ratio_2indep",
    )
    paired = match.arrays
    wrap = _result_wrapper(match)
    rate1, rate2, nobs1, nobs_ratio, exposure, value, alpha, dispersion = paired
    rate1 = array_like(rate1, "rate1", dtype=np.floating, mindim=0, allow_complex=False)
    rate2 = array_like(rate2, "rate2", dtype=np.floating, mindim=0, allow_complex=False)
    nobs1 = array_like(nobs1, "nobs1", dtype=np.floating, mindim=0, allow_complex=False)
    value = array_like(value, "value", mindim=0)
    exposure, alpha, dispersion = (
        array_like(x, name, dtype=np.floating, mindim=0, allow_complex=False)[()]
        for x, name in (
            (exposure, "exposure"),
            (alpha, "alpha"),
            (dispersion, "dispersion"),
        )
    )
    # only method_var="alt" gives the power alpha without observations
    if np.any(nobs1 < 0) or (np.any(nobs1 == 0) and method_var != "alt"):
        raise ValueError("nobs1 must be positive")
    if not np.all(np.greater(alpha, 0) & np.less(alpha, 1)):
        raise ValueError(f"alpha must be in the range (0, 1), got {alpha}")
    if not np.all(np.greater_equal(dispersion, 0)):
        raise ValueError(
            f"dispersion must be non-negative, got {dispersion}"
        )
    # the power is based on the log of the rate ratio
    if not np.all((value > 0) & np.isfinite(value)):
        raise ValueError(f"value must be positive and finite, got {value}")
    nobs_ratio = _check_nobs_ratio(nobs_ratio)
    _check_rates(rate1, rate2)
    nobs2 = nobs_ratio * nobs1
    v1 = dispersion / exposure * (1 / rate1 + 1 / (nobs_ratio * rate2))
    method_var = string_like(
        method_var, "method_var", options=("score", "alt"), lower=False
    )
    if method_var == "alt":
        v0 = v1
    else:  # method_var == "score"
        # nobs_ratio = 1 / nobs_ratio
        v0 = dispersion / exposure * (1 + value / nobs_ratio) ** 2
        v0 /= value / nobs_ratio * (rate1 + (nobs_ratio * rate2))

    std_null = np.sqrt(v0)
    std_alt = np.sqrt(v1)
    es = np.log(rate1 / rate2) - np.log(value)

    pow_ = normal_power_het(
        es,
        nobs1,
        alpha,
        std_null=std_null,
        std_alternative=std_alt,
        alternative=alternative,
    )
    _warn_nobs1_zero(nobs1, pow_)

    p_pooled = None  # TODO: replace or remove

    if return_results:
        res = PowerRatioResult(
            power=wrap(pow_),
            p_pooled=p_pooled,
            std_null=wrap(std_null),
            std_alt=wrap(std_alt),
            nobs_1=wrap(nobs1),
            nobs_2=wrap(nobs2),
            nobs_ratio=wrap(nobs_ratio),
            alpha=wrap(alpha),
        )
        return res

    return wrap(pow_)


@dataclass(frozen=True, slots=True, kw_only=True)
class PowerEquivalenceResult(PowerResult):
    """
    Result of :func:`power_equivalence_poisson_2indep` and
    :func:`power_equivalence_neginb_2indep`.

    Extends :class:`PowerResult` with `power_margins`, `std_null_low` and
    `std_null_upp`.

    Parameters
    ----------
    power : float, ndarray, Series or DataFrame
        Power of the equivalence test.
    power_margins : tuple
        Power contributions from the lower and upper equivalence margins.
    std_null_low : float
        Standard error of the test statistic under the null hypothesis at
        the lower equivalence margin.
    std_null_upp : float
        Standard error of the test statistic under the null hypothesis at
        the upper equivalence margin.
    std_alt : float
        Standard error of the test statistic under the alternative
        hypothesis.
    nobs_1 : float or int
        Number of observations in sample 1.
    nobs_2 : float or int
        Number of observations in sample 2.
    nobs_ratio : float
        Sample size ratio, ``nobs_2 = nobs_ratio * nobs_1``.
    alpha : float
        Significance level used for the power computation.

    See Also
    --------
    PowerResult

    Notes
    -----
    Unpacks as a length-1 sequence, ``(power,) = result``. Other values are
    only accessible using attributes.

    For array arguments the values are arrays, and Series or DataFrames with
    the index of the pandas arguments of the function.
    """

    power_margins: np.ndarray
    std_null_low: float
    std_null_upp: float


def _warn_nobs1_zero(nobs1, power):
    """
    Deprecation warning for a nobs1 of 0, if the power there is finite

    Parameters
    ----------
    nobs1 : ndarray
        Number of observations in sample 1.
    power : float or ndarray
        The power, which is alpha where nobs1 is 0.

    Raises
    ------
    ValueError
        If the power of an element with nobs1 of 0 is not finite.
    """
    zero = np.broadcast_to(nobs1 == 0, np.shape(power))
    if not zero.any():
        return
    if not np.isfinite(np.asarray(power)[zero]).all():
        raise ValueError("nobs1 must be positive")
    warnings.warn(
        'nobs1 of 0 with method_var="alt" is deprecated and will raise a '
        "ValueError in statsmodels 0.18. The power is alpha. Use a positive "
        "nobs1.",
        FutureWarning,
        stacklevel=_stacklevel_outside_statsmodels(),
    )


def _check_nobs_ratio(nobs_ratio):
    """
    Convert nobs_ratio to float or ndarray and check that it is valid

    Parameters
    ----------
    nobs_ratio : float or array_like
        Sample size ratio, nobs2 = nobs_ratio * nobs1.

    Returns
    -------
    float or ndarray
        The sample size ratio, a float if the input is a scalar.

    Raises
    ------
    ValueError
        If any element of nobs_ratio is not positive and finite, or if
        nobs_ratio cannot be converted to float.
    """
    nobs_ratio = array_like(nobs_ratio, "nobs_ratio", dtype=np.double, mindim=0)
    if not np.all(np.isfinite(nobs_ratio) & (nobs_ratio > 0)):
        raise ValueError(
            f"nobs_ratio must be positive and finite, got {nobs_ratio}"
        )
    if nobs_ratio.ndim == 0:
        return float(nobs_ratio)
    return nobs_ratio


def _check_equivalence_margins(low, upp):
    """
    Check that the margins of the equivalence powers are not negative or NaN

    Parameters
    ----------
    low : float or array_like
        Lower equivalence margin for the rate ratio.
    upp : float or array_like
        Upper equivalence margin for the rate ratio.

    Raises
    ------
    ValueError
        If any element of ``low`` or ``upp`` is negative or NaN. ``low=0`` is
        allowed, it gives the power of a one-sided test.
    """
    if not (np.all(np.greater_equal(low, 0)) and np.all(np.greater_equal(upp, 0))):
        raise ValueError(
            "the margins of the equivalence interval must be non-negative and "
            f"not NaN, got low={low}, upp={upp}"
        )


def _finite_margins(low, upp):
    """
    Equivalence margins for the variance under the null hypothesis

    Parameters
    ----------
    low : float or ndarray
        Lower equivalence margin for the rate ratio.
    upp : float or ndarray
        Upper equivalence margin for the rate ratio.

    Returns
    -------
    low, upp : ndarray
        The margins with a margin of 0 or inf replaced by 1, so that the
        variance under the null hypothesis can be computed without division
        by zero or inf. The variance at a rate ratio of 0 or inf is infinite,
        and ``_var_null_open_margins`` sets it.
    """
    low = np.where(np.equal(low, 0) | np.isposinf(low), 1.0, low)
    upp = np.where(np.equal(upp, 0) | np.isposinf(upp), 1.0, upp)
    return low, upp


def _var_null_open_margins(v0_low, v0_upp, low, upp):
    """
    Variances under the null hypothesis at the equivalence margins

    Parameters
    ----------
    v0_low, v0_upp : float or ndarray
        The variances at the margins returned by ``_finite_margins``.
    low : float or ndarray
        Lower equivalence margin for the rate ratio.
    upp : float or ndarray
        Upper equivalence margin for the rate ratio.

    Returns
    -------
    v0_low, v0_upp : ndarray
        The variances, inf at a margin of 0 or inf.
    """
    v0_low = np.where(np.equal(low, 0) | np.isposinf(low), np.inf, v0_low)
    v0_upp = np.where(np.equal(upp, 0) | np.isposinf(upp), np.inf, v0_upp)
    return v0_low, v0_upp


@_returns_python_scalars
def power_equivalence_poisson_2indep(
    rate1,
    rate2,
    nobs1,
    low,
    upp,
    nobs_ratio=1,
    exposure=1,
    alpha=0.05,
    dispersion=1,
    method_var="alt",
    return_results=False,
):
    """
    Power of equivalence test of ratio of 2 independent poisson rates

    .. versionchanged:: 0.16.0

       NumPy integer and boolean sample sizes are converted to double. The square roots
       of int8 and uint8 sample sizes were half precision, which changed the power.
       Half precision `nobs1` is also converted to double.

       Pandas arguments give pandas results: the power and the arrays of the result,
       such as ``std_alt``, ``nobs_1``, ``nobs_2`` and ``alpha``, are Series or
       DataFrames with the index of the pandas arguments. They were ndarrays. The
       arguments are used by position, as arrays, so that Series with different
       indexes give ndarray results.

       Complex ``rate1``, ``rate2``, ``nobs1``, ``low``, ``upp``, ``exposure``,
       ``alpha`` and ``dispersion`` with a nonzero imaginary part are deprecated and
       give a ``FutureWarning``. They will raise a ``TypeError`` after statsmodels 0.18
       is released.

    Parameters
    ----------
    rate1 : float
        Poisson rate for the first sample, treatment group, under the
        alternative hypothesis.
    rate2 : float
        Poisson rate for the second sample, reference group, under the
        alternative hypothesis. Both rates must be positive.

        .. versionchanged:: 0.16.0

            A rate that is not positive raises a ``ValueError``. Previously
            the power was nan, with a ``RuntimeWarning``.
    nobs1 : float or array_like
        Number of observations in sample 1.
    low : float or array_like
        Lower equivalence margin for the rate ratio, rate1 / rate2. The
        margins must be non-negative and not NaN. ``low=0`` gives the power
        of the one-sided test of the null hypothesis ``rate1 / rate2 >= upp``.

        .. versionchanged:: 0.16.0

            A negative or NaN margin raises a ``ValueError``. Previously a
            negative margin returned nan.
    upp : float or array_like
        Upper equivalence margin for the rate ratio, rate1 / rate2.
        ``upp=np.inf`` gives the power of the one-sided test of the null
        hypothesis ``rate1 / rate2 <= low``. With ``low=0`` and
        ``upp=np.inf`` the null hypothesis is empty and the power is 1.
    nobs_ratio : float or array_like, optional
        Sample size ratio, nobs2 = nobs_ratio * nobs1. All values must be
        positive and finite.

        .. versionchanged:: 0.16.0

            A nobs_ratio that is not positive and finite raises a
            ``ValueError``. Previously it returned nan or an arbitrary power.
    exposure : float, optional
        Exposure for each observation. Total exposure is nobs1 * exposure
        and nobs2 * exposure.
    alpha : float or array_like in interval (0,1), optional
        Significance level, e.g., 0.05, is the probability of a type I
        error, that is wrong rejections if the Null Hypothesis is true.
    dispersion : float or array_like, optional
        Dispersion coefficient for quasi-Poisson. Dispersion different from
        one can capture over or under dispersion relative to Poisson
        distribution.
    method_var : {"score", "alt"}, optional
        The variance of the test statistic for the null hypothesis given the
        rates under the alternative, can be either equal to the rates under
        the alternative ``method_var="alt"``, or estimated under the
        constrained of the null hypothesis, ``method_var="score"``. With
        ``method_var="score"`` the variance under the null hypothesis is
        infinite at ``low=0`` and at ``upp=np.inf``, and `std_null_low` or
        `std_null_upp` of the results is inf.

        .. versionchanged:: 0.16.0

            ``low=0`` and ``upp=np.inf`` give the power of the one-sided
            test, as with ``method_var="alt"``. The power used to be nan.
    return_results : bool, optional
        If true, then a results instance with extra information is returned,
        otherwise only the computed power is returned.

    Returns
    -------
    PowerEquivalenceResult, float, ndarray, Series or DataFrame
        If return_results is False (default), then only the power is
        returned as a float, an ndarray, or a Series or DataFrame for pandas
        arguments. If return_results is True, then a
        :class:`PowerEquivalenceResult` result object is returned; it behaves
        like the scalar power in numeric comparisons (e.g.
        ``assert_allclose``), while also exposing `std_null_low`,
        `std_null_upp`, `std_alt` and other attributes.

    Notes
    -----
    A margin of 0 or inf is an empty side of the null hypothesis, which the
    test always rejects, and the power is that of the one-sided test at the
    other margin. With ``method_var="score"`` the variance under the null
    hypothesis grows without bound as a margin approaches 0 or inf, and the
    power falls toward 0. It is not continuous at a margin of 0 or inf.

    .. versionchanged:: 0.16.0

        The power is changed if ``nobs_ratio`` is not equal to 1. The variances
        of the test statistic used the wrong sample size and, for
        ``method_var="score"``, the wrong sample size ratio. Results for
        ``nobs_ratio=1`` are unchanged.

    References
    ----------
    .. [1] Zhu, Haiyuan. 2017. “Sample Size Calculation for Comparing Two
       Poisson or Negative Binomial Rates in Noninferiority or Equivalence
       Trials.” Statistics in Biopharmaceutical Research, March.
       https://doi.org/10.1080/19466315.2016.1225594
    .. [2] Zhu, Haiyuan, and Hassan Lakkis. 2014. “Sample Size Calculation for
       Comparing Two Negative Binomial Rates.” Statistics in Medicine 33 (3):
       376-87. https://doi.org/10.1002/sim.5947.
    .. [3] PASS documentation
    """
    # pandas arguments are paired by position, as arrays, and the results
    # get their index, or by label with the option future.match_labels
    match = _match_elementwise(
        rate1,
        rate2,
        nobs1,
        low,
        upp,
        nobs_ratio,
        exposure,
        alpha,
        dispersion,
        names=[
            "rate1",
            "rate2",
            "nobs1",
            "low",
            "upp",
            "nobs_ratio",
            "exposure",
            "alpha",
            "dispersion",
        ],
        func="power_equivalence_poisson_2indep",
    )
    paired = match.arrays
    wrap = _result_wrapper(match)
    rate1, rate2, nobs1, low, upp, nobs_ratio, exposure, alpha, dispersion = paired
    rate1 = array_like(rate1, "rate1", dtype=np.floating, mindim=0, allow_complex=False)
    rate2 = array_like(rate2, "rate2", dtype=np.floating, mindim=0, allow_complex=False)
    # np.sqrt of int8 and uint8 sample sizes is half precision
    nobs1 = array_like(nobs1, "nobs1", dtype=np.floating, mindim=0, allow_complex=False)
    low, upp, exposure, alpha, dispersion = (
        array_like(x, name, dtype=np.floating, mindim=0, allow_complex=False)[()]
        for x, name in (
            (low, "low"),
            (upp, "upp"),
            (exposure, "exposure"),
            (alpha, "alpha"),
            (dispersion, "dispersion"),
        )
    )
    if np.any(nobs1 <= 0):
        raise ValueError("nobs1 must be positive")
    if not np.all(np.greater(alpha, 0) & np.less(alpha, 1)):
        raise ValueError(f"alpha must be in the range (0, 1), got {alpha}")
    if not np.all(np.greater_equal(dispersion, 0)):
        raise ValueError(f"dispersion must be non-negative, got {dispersion}")
    _check_equivalence_margins(low, upp)
    if not np.all(np.less_equal(low, upp)):
        raise ValueError(
            f"the equivalence interval must satisfy low <= upp, "
            f"got low={low}, upp={upp}"
        )
    nobs_ratio = _check_nobs_ratio(nobs_ratio)
    _check_rates(rate1, rate2)

    nobs2 = nobs_ratio * nobs1
    v1 = dispersion / exposure * (1 / rate1 + 1 / (nobs_ratio * rate2))

    method_var = string_like(
        method_var, "method_var", options=("score", "alt"), lower=False
    )
    if method_var == "alt":
        v0_low = v0_upp = v1
    else:  # method_var == "score"
        low_v0, upp_v0 = _finite_margins(low, upp)
        v0_low = dispersion / exposure * (low_v0 + nobs_ratio) ** 2
        v0_low /= low_v0 * nobs_ratio * (rate1 + (nobs_ratio * rate2))
        v0_upp = dispersion / exposure * (upp_v0 + nobs_ratio) ** 2
        v0_upp /= upp_v0 * nobs_ratio * (rate1 + (nobs_ratio * rate2))
        v0_low, v0_upp = _var_null_open_margins(v0_low, v0_upp, low, upp)

    # log(0) = -inf for low = 0, the one-sided test
    with np.errstate(divide="ignore"):
        log_low, log_upp = np.log(low), np.log(upp)
    es_low = np.log(rate1 / rate2) - log_low
    es_upp = np.log(rate1 / rate2) - log_upp
    std_null_low = np.sqrt(v0_low)
    std_null_upp = np.sqrt(v0_upp)
    std_alternative = np.sqrt(v1)

    pow_ = _power_equivalence_het(
        es_low,
        es_upp,
        nobs1,
        alpha=alpha,
        std_null_low=std_null_low,
        std_null_upp=std_null_upp,
        std_alternative=std_alternative,
    )

    if return_results:
        res = PowerEquivalenceResult(
            power=wrap(pow_[0]),
            power_margins=wrap(pow_[1:]),
            std_null_low=wrap(std_null_low),
            std_null_upp=wrap(std_null_upp),
            std_alt=wrap(std_alternative),
            nobs_1=wrap(nobs1),
            nobs_2=wrap(nobs2),
            nobs_ratio=wrap(nobs_ratio),
            alpha=wrap(alpha),
        )
        return res
    else:
        return wrap(pow_[0])


def _power_equivalence_het(
    es_low,
    es_upp,
    nobs,
    alpha=0.05,
    std_null_low=None,
    std_null_upp=None,
    std_alternative=None,
):
    """
    Power for equivalence test

    Parameters
    ----------
    es_low : float
        Effect size relative to the lower equivalence margin.
    es_upp : float
        Effect size relative to the upper equivalence margin.
    nobs : float or int
        Number of observations.
    alpha : float in interval (0, 1), optional
        Significance level of the test.
    std_null_low : float, optional
        Standard deviation under the null hypothesis at the lower margin.
    std_null_upp : float, optional
        Standard deviation under the null hypothesis at the upper margin.
    std_alternative : float, optional
        Standard deviation under the alternative hypothesis.

    Returns
    -------
    pow_ : float
        Power of the equivalence test.
    p1 : float
        Tail probability corresponding to the lower margin.
    p2 : float
        Tail probability corresponding to the upper margin.
    """

    s0_low = std_null_low
    s0_upp = std_null_upp
    s1 = std_alternative

    crit = norm.isf(alpha)

    # Note: rejection region is an interval [low, upp]
    # Here we compute the complement of the two tail probabilities
    with np.errstate(invalid="ignore"):
        # inf - inf at a margin of 0 or inf with an infinite std_null
        p1 = norm.sf((np.sqrt(nobs) * es_low - crit * s0_low) / s1)
        p2 = norm.cdf((np.sqrt(nobs) * es_upp + crit * s0_upp) / s1)
    # A margin of 0 or inf, an infinite effect size, is an empty side of the
    # null hypothesis that is always rejected, the test is one-sided
    p1 = np.where(np.isposinf(es_low), 0.0, p1)[()]
    p2 = np.where(np.isneginf(es_upp), 0.0, p2)[()]
    # the two tail probabilities add up to more than one if the margins are
    # too narrow for the sample size, and the power is zero then
    pow_ = np.maximum(1 - (p1 + p2), 0)
    return pow_, p1, p2


def _std_2poisson_power(
    rate1,
    rate2,
    nobs_ratio=1,
    alpha=0.05,
    exposure=1,
    dispersion=1,
    value=0,
    method_var="score",
):
    rates_pooled = (rate1 + rate2 * nobs_ratio) / (1 + nobs_ratio)
    # v1 = dispersion / exposure * (1 / rate2 + 1 / (nobs_ratio * rate1))
    if method_var == "alt":
        v0 = v1 = rate1 + rate2 / nobs_ratio
    else:
        # uaw n1 = 1 as normalization
        _, r1_cmle, r2_cmle = _score_diff(
            rate1, 1, rate2 * nobs_ratio, nobs_ratio, value=value, return_cmle=True
        )
        v1 = rate1 + rate2 / nobs_ratio
        v0 = r1_cmle + r2_cmle / nobs_ratio
    return rates_pooled, np.sqrt(v0), np.sqrt(v1)


@dataclass(frozen=True, slots=True, kw_only=True)
class PowerDiffResult(PowerResult):
    """
    Result of :func:`power_poisson_diff_2indep`.

    Extends :class:`PowerResult` with `rates_alt` and `std_null`.

    Parameters
    ----------
    power : float, ndarray, Series or DataFrame
        Power of the test.
    rates_alt : tuple
        The two rates under the alternative hypothesis, ``(rate1, rate2)``.
    std_null : float
        Standard error of the test statistic under the null hypothesis
        (without ``sqrt(nobs_1)``).
    std_alt : float
        Standard error of the test statistic under the alternative
        hypothesis (without ``sqrt(nobs_1)``).
    nobs_1 : float or int
        Number of observations in sample 1.
    nobs_2 : float or int
        Number of observations in sample 2.
    nobs_ratio : float
        Sample size ratio, ``nobs_2 = nobs_ratio * nobs_1``.
    alpha : float
        Significance level used for the power computation.

    See Also
    --------
    PowerResult

    Notes
    -----
    Unpacks as a length-1 sequence, ``(power,) = result``. Other values are
    only accessible using attributes.

    For array arguments the values are arrays, and Series or DataFrames with
    the index of the pandas arguments of the function.
    """

    rates_alt: tuple
    std_null: float


@_returns_python_scalars
def power_poisson_diff_2indep(
    rate1,
    rate2,
    nobs1,
    nobs_ratio=1,
    alpha=0.05,
    value=0,
    method_var="score",
    alternative="two-sided",
    return_results=True,
):
    """
    Power of ztest for the difference between two independent poisson rates

    .. versionchanged:: 0.16.0

       NumPy integer and boolean sample sizes are converted to double. The square roots
       of int8 and uint8 sample sizes were half precision, which changed the power.

       Pandas arguments give pandas results: the power and the arrays of the result,
       such as ``std_alt``, ``nobs_1``, ``nobs_2`` and ``alpha``, are Series or
       DataFrames with the index of the pandas arguments. They were ndarrays. The
       arguments are used by position, as arrays, so that Series with different
       indexes give ndarray results.

       NumPy integer and boolean ``value`` is converted to double, and a list or tuple
       to an array. The variance with ``method_var="score"`` multiplies ``value`` by
       4, which overflowed for int8 values from 32 and gave a wrong or nan power,
       and a list or tuple raised a ``TypeError``.

       Complex ``rate1``, ``rate2``, ``nobs1``, ``alpha`` and ``value`` with a nonzero
       imaginary part are deprecated and give a ``FutureWarning``. They will raise a
       ``TypeError`` after statsmodels 0.18 is released.

    Parameters
    ----------
    rate1 : float
        Poisson rate for the first sample, treatment group, under the
        alternative hypothesis.
    rate2 : float
        Poisson rate for the second sample, reference group, under the
        alternative hypothesis. Both rates must be positive.

        .. versionchanged:: 0.16.0

            A rate that is not positive raises a ``ValueError``. Previously
            a zero rate gave a power, and a negative rate nan with a
            ``RuntimeWarning``.
    nobs1 : float or array_like
        Number of observations in sample 1.

        .. deprecated:: 0.16.0

            A nobs1 of 0 with ``method_var="alt"``, where the power is alpha,
            gives a ``FutureWarning`` and will raise a ``ValueError`` in
            statsmodels 0.18.
    nobs_ratio : float, optional
        Sample size ratio, nobs2 = nobs_ratio * nobs1. It must be positive
        and finite.

        .. versionchanged:: 0.16.0

            A nobs_ratio that is not positive and finite raises a
            ``ValueError``. Previously the power was nan.
    alpha : float or array_like in interval (0,1), optional
        Significance level, e.g., 0.05, is the probability of a type I
        error, that is wrong rejections if the Null Hypothesis is true.
    value : float or array_like, optional
        Difference between rates 1 and 2 under the null hypothesis.
    method_var : {"score", "alt"}, optional
        The variance of the test statistic for the null hypothesis given the
        rates under the alternative, can be either equal to the rates under
        the alternative ``method_var="alt"``, or estimated under the
        constrained of the null hypothesis, ``method_var="score"``.

        .. versionchanged:: 0.16.0

            Other values raise a ``ValueError``, they used to be treated as
            ``"score"``.

        .. deprecated:: 0.16.0

            ``"score"`` in another case, such as ``"Score"``, gives a
            ``FutureWarning`` and will raise a ``ValueError`` in statsmodels
            0.18.
    alternative : {'two-sided', 'larger', 'smaller'}, optional
        Alternative hypothesis whether the power is calculated for a
        two-sided (default) or one sided test. The one-sided test can be
        either 'larger', 'smaller'.

        .. deprecated:: 0.15.0

           The alias ``"2s"`` of ``"two-sided"`` is deprecated and will be
           removed after statsmodels 0.17 is released.
    return_results : bool, optional
        If true, then a results instance with extra information is returned,
        otherwise only the computed power is returned.

    Returns
    -------
    PowerDiffResult, float, ndarray, Series or DataFrame
        If return_results is False, then only the power is returned as a
        float, an ndarray, or a Series or DataFrame for pandas arguments.
        If return_results is True (default), then a
        :class:`PowerDiffResult` result object is returned; it behaves like
        the scalar power in numeric comparisons (e.g., ``assert_allclose``),
        while also exposing `std_null`, `std_alt` and other attributes.

    Raises
    ------
    ValueError
        If ``rate1``, ``rate2`` or ``nobs1`` is not positive, ``nobs_ratio``
        is not positive and finite, or ``alpha`` is not in the interval
        (0, 1).

    References
    ----------
    .. [1] Stucke, Kathrin, and Meinhard Kieser. 2013. “Sample Size
       Calculations for Noninferiority Trials with Poisson Distributed Count
       Data.” Biometrical Journal 55 (2): 203-16.
       https://doi.org/10.1002/bimj.201200142.
    .. [2] PASS manual chapter 436

    """
    # pandas arguments are paired by position, as arrays, and the results
    # get their index, or by label with the option future.match_labels
    match = _match_elementwise(
        rate1,
        rate2,
        nobs1,
        nobs_ratio,
        alpha,
        value,
        names=["rate1", "rate2", "nobs1", "nobs_ratio", "alpha", "value"],
        func="power_poisson_diff_2indep",
    )
    rate1, rate2, nobs1, nobs_ratio, alpha, value = match.arrays
    wrap = _result_wrapper(match)
    rate1 = array_like(rate1, "rate1", dtype=np.floating, mindim=0, allow_complex=False)
    rate2 = array_like(rate2, "rate2", dtype=np.floating, mindim=0, allow_complex=False)
    nobs1 = array_like(nobs1, "nobs1", dtype=np.floating, mindim=0, allow_complex=False)
    alpha, value = (
        array_like(x, name, dtype=np.floating, mindim=0, allow_complex=False)[()]
        for x, name in ((alpha, "alpha"), (value, "value"))
    )
    # only method_var="alt" gives the power alpha without observations
    if np.any(nobs1 < 0) or (np.any(nobs1 == 0) and method_var != "alt"):
        raise ValueError("nobs1 must be positive")
    if not np.all(np.greater(alpha, 0) & np.less(alpha, 1)):
        raise ValueError(f"alpha must be in the range (0, 1), got {alpha}")
    nobs_ratio = _check_nobs_ratio(nobs_ratio)
    _check_rates(rate1, rate2)
    # "Score" was used as "score". So was "Alt", which stays an error
    if (
        isinstance(method_var, str)
        and method_var != "score"
        and method_var.lower() == "score"
    ):
        warnings.warn(
            f"method_var {method_var!r} is deprecated and will raise a "
            "ValueError in statsmodels 0.18. It is used as 'score'. Use "
            "'score'.",
            FutureWarning,
            stacklevel=_stacklevel_outside_statsmodels(),
        )
        method_var = "score"
    # _std_2poisson_power treats any value other than "alt" as "score"
    method_var = string_like(
        method_var, "method_var", options=("score", "alt"), lower=False
    )

    diff = rate1 - rate2
    _, std_null, std_alt = _std_2poisson_power(
        rate1,
        rate2,
        nobs_ratio=nobs_ratio,
        alpha=alpha,
        value=value,
        method_var=method_var,
    )

    pow_ = normal_power_het(
        diff - value,
        nobs1,
        alpha,
        std_null=std_null,
        std_alternative=std_alt,
        alternative=alternative,
    )
    _warn_nobs1_zero(nobs1, pow_)

    if return_results:
        res = PowerDiffResult(
            power=wrap(pow_),
            rates_alt=wrap((rate2 + diff, rate2)),
            std_null=wrap(std_null),
            std_alt=wrap(std_alt),
            nobs_1=wrap(nobs1),
            nobs_2=wrap(nobs_ratio * nobs1),
            nobs_ratio=wrap(nobs_ratio),
            alpha=wrap(alpha),
        )
        return res
    else:
        return wrap(pow_)


def _var_cmle_negbin(rate1, rate2, nobs_ratio, exposure=1, value=1, dispersion=0):
    """
    Variance based on constrained cmle, for score test version

    For ratio comparison of two negative binomial samples.

    value = rate1 / rate2 under the null.

    Parameters
    ----------
    rate1 : float
        Poisson or negative binomial rate for the first sample.
    rate2 : float
        Poisson or negative binomial rate for the second sample.
    nobs_ratio : float
        Sample size ratio, nobs2 = nobs_ratio * nobs1.
    exposure : float, optional
        Exposure for each observation.
    value : float, optional
        Rate ratio, rate1 / rate2, under the null hypothesis.
    dispersion : float, optional
        Dispersion parameter for the Negative Binomial distribution.

    Returns
    -------
    v : float
        Constrained variance, scaled by nobs_ratio.
    r1 : float
        Constrained maximum likelihood estimate of the first rate.
    r2 : float
        Constrained maximum likelihood estimate of the second rate.
    """
    # definitions in Zhu
    # nobs_ratio = n1 / n0
    # value = ratio = r1 / r0
    rate0 = rate2  # control
    nobs_ratio = 1 / nobs_ratio

    a = -dispersion * exposure * value * (1 + nobs_ratio)
    b = dispersion * exposure * (rate0 * value + nobs_ratio * rate1) - (
        1 + nobs_ratio * value
    )
    c = rate0 + nobs_ratio * rate1
    # The quadratic equation for r0 is linear in the Poisson case, dispersion
    # = 0, where the quadratic formula divides 0 by 0. dispersion can be an
    # array with zero and positive elements.
    with np.errstate(divide="ignore", invalid="ignore"):
        r0_quad = (-b - np.sqrt(b**2 - 4 * a * c)) / (2 * a)
    r0 = np.where(np.equal(dispersion, 0), -c / b, r0_quad)[()]
    r1 = r0 * value
    v = (
        1 / exposure / r0 * (1 + 1 / value / nobs_ratio)
        + (1 + nobs_ratio) / nobs_ratio * dispersion
    )

    r2 = r0
    return v * nobs_ratio, r1, r2


@dataclass(frozen=True, slots=True, kw_only=True)
class PowerNegbinRatioResult(PowerResult):
    """
    Result of :func:`power_negbin_ratio_2indep`.

    Extends :class:`PowerResult` with `std_null`.

    Parameters
    ----------
    power : float, ndarray, Series or DataFrame
        Power of the test.
    std_null : float
        Standard error of the test statistic under the null hypothesis
        (without ``sqrt(nobs_1)``).
    std_alt : float
        Standard error of the test statistic under the alternative
        hypothesis (without ``sqrt(nobs_1)``).
    nobs_1 : float or int
        Number of observations in sample 1.
    nobs_2 : float or int
        Number of observations in sample 2.
    nobs_ratio : float
        Sample size ratio, ``nobs_2 = nobs_ratio * nobs_1``.
    alpha : float
        Significance level used for the power computation.

    See Also
    --------
    PowerResult

    Notes
    -----
    Unpacks as a length-1 sequence, ``(power,) = result``. Other values are
    only accessible using attributes.

    For array arguments the values are arrays, and Series or DataFrames with
    the index of the pandas arguments of the function.
    """

    std_null: float


@_returns_python_scalars
def power_negbin_ratio_2indep(
    rate1,
    rate2,
    nobs1,
    nobs_ratio=1,
    exposure=1,
    value=1,
    alpha=0.05,
    dispersion=0.01,
    alternative="two-sided",
    method_var="alt",
    return_results=True,
):
    """
    Power of test of ratio of 2 independent negative binomial rates

    .. versionchanged:: 0.16.0

       NumPy integer and boolean sample sizes are converted to double. The square roots
       of int8 and uint8 sample sizes were half precision, which changed the power.

       Pandas arguments give pandas results: the power and the arrays of the result,
       such as ``std_alt``, ``nobs_1``, ``nobs_2`` and ``alpha``, are Series or
       DataFrames with the index of the pandas arguments. They were ndarrays. The
       arguments are used by position, as arrays, so that Series with different
       indexes give ndarray results.

       A list or tuple ``dispersion`` is converted to an array; it raised a
       ``TypeError``.

       Complex ``rate1``, ``rate2``, ``nobs1``, ``exposure``, ``value``, ``alpha`` and
       ``dispersion`` with a nonzero imaginary part are deprecated and give a
       ``FutureWarning``. They will raise a ``TypeError`` after statsmodels 0.18 is
       released.

    Parameters
    ----------
    rate1 : float
        Poisson rate for the first sample, treatment group, under the
        alternative hypothesis.
    rate2 : float
        Poisson rate for the second sample, reference group, under the
        alternative hypothesis. Both rates must be positive.

        .. versionchanged:: 0.16.0

            A rate that is not positive raises a ``ValueError``. Previously
            the power was nan, with a ``RuntimeWarning``.
    nobs1 : float or array_like
        Number of observations in sample 1.

        .. deprecated:: 0.16.0

            A nobs1 of 0 with ``method_var="alt"``, where the power is alpha,
            gives a ``FutureWarning`` and will raise a ``ValueError`` in
            statsmodels 0.18.
    nobs_ratio : float, optional
        Sample size ratio, nobs2 = nobs_ratio * nobs1. It must be positive
        and finite.

        .. versionchanged:: 0.16.0

            A nobs_ratio that is not positive and finite raises a
            ``ValueError``. Previously it raised a ``ZeroDivisionError``
            for 0, and returned nan, or a power for a negative nobs_ratio.
    exposure : float, optional
        Exposure for each observation. Total exposure is nobs1 * exposure
        and nobs2 * exposure.
    value : float or array_like, optional
        Rate ratio, rate1 / rate2, under the null hypothesis. The value must
        be positive and finite because the test is based on the log of the
        rate ratio.

        .. versionchanged:: 0.16.0

            Values that are not positive and finite now raise a
            ``ValueError``. A rate ratio of 0 previously gave a divide by zero
            warning and a power of 1 or ``nan``.
    alpha : float or array_like in interval (0,1), optional
        Significance level, e.g., 0.05, is the probability of a type I
        error, that is wrong rejections if the Null Hypothesis is true.
    dispersion : float or array_like >= 0., optional
        Dispersion parameter for Negative Binomial distribution.
        The Poisson limiting case corresponds to ``dispersion=0``.
    alternative : {'two-sided', 'larger', 'smaller'}, optional
        Alternative hypothesis whether the power is calculated for a
        two-sided (default) or one sided test. The one-sided test can be
        either 'larger', 'smaller'.

        .. deprecated:: 0.15.0

           The alias ``"2s"`` of ``"two-sided"`` is deprecated and will be
           removed after statsmodels 0.17 is released.
    method_var : {"score", "alt", "ftotal"}, optional
        The variance of the test statistic for the null hypothesis given the
        rates under the alternative, can be either equal to the rates under the
        alternative ``method_var="alt"``, or estimated under the constrained
        of the null hypothesis, ``method_var="score"``, or based on a moment
        constrained estimate, ``method_var="ftotal"``. see references.
    return_results : bool, optional
        If true, then a results instance with extra information is returned,
        otherwise only the computed power is returned.

    Returns
    -------
    PowerNegbinRatioResult, float, ndarray, Series or DataFrame
        If return_results is False, then only the power is returned as a
        float, an ndarray, or a Series or DataFrame for pandas arguments.
        If return_results is True (default), then a
        :class:`PowerNegbinRatioResult` result object is returned; it behaves
        like the scalar power in numeric comparisons (e.g.
        ``assert_allclose``), while also exposing `std_null`, `std_alt`
        and other attributes.

    Raises
    ------
    ValueError
        If ``rate1``, ``rate2`` or ``nobs1`` is not positive, ``nobs_ratio``
        or ``value`` is not positive and finite, ``alpha`` is not in the
        interval (0, 1), or ``dispersion`` is negative.

    References
    ----------
    .. [1] Zhu, Haiyuan. 2017. “Sample Size Calculation for Comparing Two
       Poisson or Negative Binomial Rates in Noninferiority or Equivalence
       Trials.” Statistics in Biopharmaceutical Research, March.
       https://doi.org/10.1080/19466315.2016.1225594
    .. [2] Zhu, Haiyuan, and Hassan Lakkis. 2014. “Sample Size Calculation for
       Comparing Two Negative Binomial Rates.” Statistics in Medicine 33 (3):
       376-87. https://doi.org/10.1002/sim.5947.
    .. [3] PASS documentation
    """
    # pandas arguments are paired by position, as arrays, and the results
    # get their index, or by label with the option future.match_labels
    match = _match_elementwise(
        rate1,
        rate2,
        nobs1,
        nobs_ratio,
        exposure,
        value,
        alpha,
        dispersion,
        names=[
            "rate1",
            "rate2",
            "nobs1",
            "nobs_ratio",
            "exposure",
            "value",
            "alpha",
            "dispersion",
        ],
        func="power_negbin_ratio_2indep",
    )
    paired = match.arrays
    wrap = _result_wrapper(match)
    rate1, rate2, nobs1, nobs_ratio, exposure, value, alpha, dispersion = paired
    rate1 = array_like(rate1, "rate1", dtype=np.floating, mindim=0, allow_complex=False)
    rate2 = array_like(rate2, "rate2", dtype=np.floating, mindim=0, allow_complex=False)
    nobs1 = array_like(nobs1, "nobs1", dtype=np.floating, mindim=0, allow_complex=False)
    value = array_like(value, "value", mindim=0)
    exposure, alpha, dispersion = (
        array_like(x, name, dtype=np.floating, mindim=0, allow_complex=False)[()]
        for x, name in (
            (exposure, "exposure"),
            (alpha, "alpha"),
            (dispersion, "dispersion"),
        )
    )
    # only method_var="alt" gives the power alpha without observations
    if np.any(nobs1 < 0) or (np.any(nobs1 == 0) and method_var != "alt"):
        raise ValueError("nobs1 must be positive")
    if not np.all(np.greater(alpha, 0) & np.less(alpha, 1)):
        raise ValueError(f"alpha must be in the range (0, 1), got {alpha}")
    if not np.all(np.greater_equal(dispersion, 0)):
        raise ValueError(
            f"dispersion must be non-negative, got {dispersion}"
        )
    # the power is based on the log of the rate ratio
    if not np.all((value > 0) & np.isfinite(value)):
        raise ValueError(f"value must be positive and finite, got {value}")
    nobs_ratio = _check_nobs_ratio(nobs_ratio)
    _check_rates(rate1, rate2)
    nobs2 = nobs_ratio * nobs1
    v1 = (1 / rate1 + 1 / (nobs_ratio * rate2)) / exposure + (
        1 + nobs_ratio
    ) / nobs_ratio * dispersion
    method_var = string_like(
        method_var, "method_var", options=("score", "alt", "ftotal"), lower=False
    )
    if method_var == "alt":
        v0 = v1
    elif method_var == "ftotal":
        v0 = (value + nobs_ratio) ** 2 / (
            exposure * nobs_ratio * value * (rate1 + nobs_ratio * rate2)
        )
        v0 += (1 + nobs_ratio) / nobs_ratio * dispersion
    else:  # method_var == "score"
        v0 = _var_cmle_negbin(
            rate1,
            rate2,
            nobs_ratio,
            exposure=exposure,
            value=value,
            dispersion=dispersion,
        )[0]

    std_null = np.sqrt(v0)
    std_alt = np.sqrt(v1)
    es = np.log(rate1 / rate2) - np.log(value)

    pow_ = normal_power_het(
        es,
        nobs1,
        alpha,
        std_null=std_null,
        std_alternative=std_alt,
        alternative=alternative,
    )
    _warn_nobs1_zero(nobs1, pow_)

    if return_results:
        res = PowerNegbinRatioResult(
            power=wrap(pow_),
            std_null=wrap(std_null),
            std_alt=wrap(std_alt),
            nobs_1=wrap(nobs1),
            nobs_2=wrap(nobs2),
            nobs_ratio=wrap(nobs_ratio),
            alpha=wrap(alpha),
        )
        return res

    return wrap(pow_)


@_returns_python_scalars
def power_equivalence_neginb_2indep(
    rate1,
    rate2,
    nobs1,
    low,
    upp,
    nobs_ratio=1,
    exposure=1,
    alpha=0.05,
    dispersion=0,
    method_var="alt",
    return_results=False,
):
    """
    Power of equivalence test of ratio of 2 indep. negative binomial rates

    .. versionchanged:: 0.16.0

       NumPy integer and boolean sample sizes are converted to double. The square roots
       of int8 and uint8 sample sizes were half precision, which changed the power.
       Half precision `nobs1` is also converted to double.

       Pandas arguments give pandas results: the power and the arrays of the result,
       such as ``std_alt``, ``nobs_1``, ``nobs_2`` and ``alpha``, are Series or
       DataFrames with the index of the pandas arguments. They were ndarrays. The
       arguments are used by position, as arrays, so that Series with different
       indexes give ndarray results.

       A list or tuple ``dispersion`` is converted to an array; it raised a
       ``TypeError``.

       Complex ``rate1``, ``rate2``, ``nobs1``, ``low``, ``upp``, ``exposure``,
       ``alpha`` and ``dispersion`` with a nonzero imaginary part are deprecated and
       give a ``FutureWarning``. They will raise a ``TypeError`` after statsmodels 0.18
       is released.

    Parameters
    ----------
    rate1 : float
        Poisson rate for the first sample, treatment group, under the
        alternative hypothesis.
    rate2 : float
        Poisson rate for the second sample, reference group, under the
        alternative hypothesis. Both rates must be positive.

        .. versionchanged:: 0.16.0

            A rate that is not positive raises a ``ValueError``. Previously
            the power was nan, with a ``RuntimeWarning``.
    nobs1 : float or array_like
        Number of observations in sample 1.
    low : float or array_like
        Lower equivalence margin for the rate ratio, rate1 / rate2. The
        margins must be non-negative and not NaN. ``low=0`` gives the power
        of the one-sided test of the null hypothesis ``rate1 / rate2 >= upp``.

        .. versionchanged:: 0.16.0

            A negative or NaN margin raises a ``ValueError``. Previously a
            negative margin returned nan.
    upp : float or array_like
        Upper equivalence margin for the rate ratio, rate1 / rate2.
        ``upp=np.inf`` gives the power of the one-sided test of the null
        hypothesis ``rate1 / rate2 <= low``. With ``low=0`` and
        ``upp=np.inf`` the null hypothesis is empty and the power is 1.
    nobs_ratio : float or array_like, optional
        Sample size ratio, nobs2 = nobs_ratio * nobs1. All values must be
        positive and finite.

        .. versionchanged:: 0.16.0

            A nobs_ratio that is not positive and finite raises a
            ``ValueError``. Previously it returned nan or raised a
            ``ZeroDivisionError``.
    exposure : float, optional
        Exposure for each observation. Total exposure is nobs1 * exposure
        and nobs2 * exposure.
    alpha : float or array_like in interval (0,1), optional
        Significance level, e.g., 0.05, is the probability of a type I
        error, that is wrong rejections if the Null Hypothesis is true.
    dispersion : float or array_like >= 0., optional
        Dispersion parameter for Negative Binomial distribution.
        The Poisson limiting case corresponds to ``dispersion=0``.
    method_var : {"score", "alt", "ftotal"}, optional
        The variance of the test statistic for the null hypothesis given the
        rates under the alternative, can be either equal to the rates under the
        alternative ``method_var="alt"``, or estimated under the constrained
        of the null hypothesis, ``method_var="score"``, or based on a moment
        constrained estimate, ``method_var="ftotal"``. see references.
        With ``method_var="score"`` and ``"ftotal"`` the variance under the
        null hypothesis is infinite at ``low=0`` and at ``upp=np.inf``, and
        `std_null_low` or `std_null_upp` of the results is inf.

        .. versionchanged:: 0.16.0

            ``low=0`` and ``upp=np.inf`` give the power of the one-sided
            test, as with ``method_var="alt"``. The power used to be nan or,
            for "score" and ``low=0``, a ``ZeroDivisionError`` was raised.
    return_results : bool, optional
        If true, then a results instance with extra information is returned,
        otherwise only the computed power is returned.

    Returns
    -------
    PowerEquivalenceResult, float, ndarray, Series or DataFrame
        If return_results is False (default), then only the power is returned
        as a float, an ndarray, or a Series or DataFrame for pandas arguments.
        If return_results is True, then a
        :class:`PowerEquivalenceResult` result object is returned; it behaves
        like the scalar power in numeric comparisons (e.g.
        ``assert_allclose``), while also exposing `std_null_low`,
        `std_null_upp`, `std_alt` and other attributes.

    Notes
    -----
    A margin of 0 or inf is an empty side of the null hypothesis, which the
    test always rejects, and the power is that of the one-sided test at the
    other margin. With ``method_var="score"`` and ``"ftotal"`` the variance
    under the null hypothesis grows without bound as a margin approaches 0 or
    inf, and the power falls toward 0. It is not continuous at a margin of 0
    or inf.

    .. versionchanged:: 0.16.0

        The power is changed if ``nobs_ratio`` is not equal to 1. The variances
        of the test statistic used the wrong sample size and, for
        ``method_var="alt"``, the rates of the two samples were interchanged.
        For ``method_var="ftotal"`` the variance under the null hypothesis
        used the wrong sample size ratio; with ``dispersion=0`` it is now equal
        to ``method_var="score"``. Results for ``nobs_ratio=1`` are unchanged.

    References
    ----------
    .. [1] Zhu, Haiyuan. 2017. “Sample Size Calculation for Comparing Two
       Poisson or Negative Binomial Rates in Noninferiority or Equivalence
       Trials.” Statistics in Biopharmaceutical Research, March.
       https://doi.org/10.1080/19466315.2016.1225594
    .. [2] Zhu, Haiyuan, and Hassan Lakkis. 2014. “Sample Size Calculation for
       Comparing Two Negative Binomial Rates.” Statistics in Medicine 33 (3):
       376-87. https://doi.org/10.1002/sim.5947.
    .. [3] PASS documentation
    """
    # pandas arguments are paired by position, as arrays, and the results
    # get their index, or by label with the option future.match_labels
    match = _match_elementwise(
        rate1,
        rate2,
        nobs1,
        low,
        upp,
        nobs_ratio,
        exposure,
        alpha,
        dispersion,
        names=[
            "rate1",
            "rate2",
            "nobs1",
            "low",
            "upp",
            "nobs_ratio",
            "exposure",
            "alpha",
            "dispersion",
        ],
        func="power_equivalence_neginb_2indep",
    )
    paired = match.arrays
    wrap = _result_wrapper(match)
    rate1, rate2, nobs1, low, upp, nobs_ratio, exposure, alpha, dispersion = paired
    rate1 = array_like(rate1, "rate1", dtype=np.floating, mindim=0, allow_complex=False)
    rate2 = array_like(rate2, "rate2", dtype=np.floating, mindim=0, allow_complex=False)
    # np.sqrt of int8 and uint8 sample sizes is half precision
    nobs1 = array_like(nobs1, "nobs1", dtype=np.floating, mindim=0, allow_complex=False)
    low, upp, exposure, alpha, dispersion = (
        array_like(x, name, dtype=np.floating, mindim=0, allow_complex=False)[()]
        for x, name in (
            (low, "low"),
            (upp, "upp"),
            (exposure, "exposure"),
            (alpha, "alpha"),
            (dispersion, "dispersion"),
        )
    )
    if np.any(nobs1 <= 0):
        raise ValueError("nobs1 must be positive")
    if not np.all(np.greater(alpha, 0) & np.less(alpha, 1)):
        raise ValueError(f"alpha must be in the range (0, 1), got {alpha}")
    if not np.all(np.greater_equal(dispersion, 0)):
        raise ValueError(f"dispersion must be non-negative, got {dispersion}")
    _check_equivalence_margins(low, upp)
    if not np.all(np.less_equal(low, upp)):
        raise ValueError(
            f"the equivalence interval must satisfy low <= upp, "
            f"got low={low}, upp={upp}"
        )
    nobs_ratio = _check_nobs_ratio(nobs_ratio)
    _check_rates(rate1, rate2)

    nobs2 = nobs_ratio * nobs1

    v1 = (1 / rate1 + 1 / (nobs_ratio * rate2)) / exposure + (
        1 + nobs_ratio
    ) / nobs_ratio * dispersion
    method_var = string_like(
        method_var, "method_var", options=("score", "alt", "ftotal"), lower=False
    )
    low_v0, upp_v0 = _finite_margins(low, upp)
    if method_var == "alt":
        v0_low = v0_upp = v1
    elif method_var == "ftotal":
        v0_low = (low_v0 + nobs_ratio) ** 2 / (
            exposure * nobs_ratio * low_v0 * (rate1 + nobs_ratio * rate2)
        )
        v0_low += (1 + nobs_ratio) / nobs_ratio * dispersion
        v0_upp = (upp_v0 + nobs_ratio) ** 2 / (
            exposure * nobs_ratio * upp_v0 * (rate1 + nobs_ratio * rate2)
        )
        v0_upp += (1 + nobs_ratio) / nobs_ratio * dispersion
    else:  # method_var == "score"
        v0_low = _var_cmle_negbin(
            rate1,
            rate2,
            nobs_ratio,
            exposure=exposure,
            value=low_v0,
            dispersion=dispersion,
        )[0]
        v0_upp = _var_cmle_negbin(
            rate1,
            rate2,
            nobs_ratio,
            exposure=exposure,
            value=upp_v0,
            dispersion=dispersion,
        )[0]
    if method_var != "alt":
        v0_low, v0_upp = _var_null_open_margins(v0_low, v0_upp, low, upp)

    # log(0) = -inf for low = 0, the one-sided test
    with np.errstate(divide="ignore"):
        log_low, log_upp = np.log(low), np.log(upp)
    es_low = np.log(rate1 / rate2) - log_low
    es_upp = np.log(rate1 / rate2) - log_upp
    std_null_low = np.sqrt(v0_low)
    std_null_upp = np.sqrt(v0_upp)
    std_alternative = np.sqrt(v1)

    pow_ = _power_equivalence_het(
        es_low,
        es_upp,
        nobs1,
        alpha=alpha,
        std_null_low=std_null_low,
        std_null_upp=std_null_upp,
        std_alternative=std_alternative,
    )

    if return_results:
        res = PowerEquivalenceResult(
            power=wrap(pow_[0]),
            power_margins=wrap(pow_[1:]),
            std_null_low=wrap(std_null_low),
            std_null_upp=wrap(std_null_upp),
            std_alt=wrap(std_alternative),
            nobs_1=wrap(nobs1),
            nobs_2=wrap(nobs2),
            nobs_ratio=wrap(nobs_ratio),
            alpha=wrap(alpha),
        )
        return res
    else:
        return wrap(pow_[0])
