# pylint: disable-msg=W0142
"""
Statistical power, solving for nobs, ... - trial version

Created on Sat Jan 12 21:48:06 2013

Author: Josef Perktold

Examples
--------
Round trip: solve for the sample size of a one sample t-test, then solve for
each of the other variables at that sample size.

>>> from statsmodels.stats.power import TTestPower
>>> tt = TTestPower()
>>> nobs = tt.solve_power(effect_size=0.5, nobs=None, alpha=0.05, power=0.8)
>>> nobs
33.3671
>>> tt.solve_power(effect_size=None, nobs=nobs, alpha=0.05, power=0.8)
0.5000
>>> tt.solve_power(effect_size=0.5, nobs=nobs, alpha=None, power=0.8)
0.0500
>>> tt.power(effect_size=0.5, nobs=nobs, alpha=0.05)
0.8000


TODO:
refactoring
 - rename beta -> power,    beta (type 2 error is beta = 1-power)  DONE
 - I think the current implementation can handle any kinds of extra keywords
   (except for maybe raising meaningful exceptions
 - streamline code, I think internally classes can be merged
   how to extend to k-sample tests?
   user interface for different tests that map to the same (internal) test class
 - sequence of arguments might be inconsistent,
   arg and/or kwds so python checks what's required and what can be None.
 - templating for docstrings ?


"""

import warnings

import numpy as np
from scipy import optimize, special, stats

from statsmodels.graphics.utils import _import_mpl
from statsmodels.stats._fast_dist import (
    norm_cdf,
    norm_isf,
    norm_ppf,
    norm_sf,
    t_isf,
    t_ppf,
)
from statsmodels.tools._decorators import _returns_python_scalars
from statsmodels.tools._validation import (
    PandasWrapper,
    array_like,
    float_like,
    string_like,
)
from statsmodels.tools._validation.labels import (
    _inputs_paired,
    _match_elementwise,
    _wrap_results,
)
from statsmodels.tools._validation.validation import _check_complex, _to_float
from statsmodels.tools.rootfinding import brentq_expanding
from statsmodels.tools.sm_exceptions import _stacklevel_outside_statsmodels

# Undocumented short form accepted for backwards compatibility by
# ttest_power, normal_power and normal_power_het. Deprecated in favor of
# the documented spelling.
_ALTERNATIVE_ALIASES = {"2s": "two-sided"}

# Largest absolute value of the power equation, ``power(x) - target``, at which
# ``Power.solve_power`` accepts a root. It must exceed the roughly 1e-5
# accuracy of the CDFLIB functions in scipy.special, which are used to compute
# the power, or valid roots are rejected.
_POWER_ROOT_TOL = 1e-4


def _check_alpha(alpha):
    """
    Check that alpha is strictly between 0 and 1

    nan elements of an array `alpha` next to other elements are deprecated.
    """
    values = np.asarray(alpha)
    inside = np.greater(values, 0) & np.less(values, 1)
    if np.all(inside):
        return
    missing = np.isnan(values)
    if np.all(missing) or not np.all(inside | missing):
        raise ValueError(f"alpha must be in the range (0, 1), got {alpha}")
    warnings.warn(
        "A nan element of alpha is deprecated and will raise a ValueError in "
        "statsmodels 0.18. The power of this element is nan. Remove nan "
        "elements.",
        FutureWarning,
        stacklevel=_stacklevel_outside_statsmodels(),
    )


def _check_df(df_num, df_denom):
    """
    Check that the degrees of freedom of the F-test classes are positive

    An array in which only some elements are not positive is deprecated.
    """
    bad = (np.asarray(df_num) <= 0) | (np.asarray(df_denom) <= 0)
    if not np.any(bad):
        return
    if np.all(bad):
        raise ValueError("df_num and df_denom must be positive")
    warnings.warn(
        "df_num or df_denom that is not positive in some elements of an array is "
        "deprecated and will raise a ValueError in statsmodels 0.18. The power of "
        "these elements is nan. Pass positive degrees of freedom.",
        FutureWarning,
        stacklevel=_stacklevel_outside_statsmodels(),
    )


@_returns_python_scalars
def nct_cdf(x, df, nc):
    """
    Cumulative distribution function of the noncentral t distribution

    Parameters
    ----------
    x : array_like
        Quantiles.
    df : array_like
        Degrees of freedom.
    nc : array_like
        Noncentrality parameter.

    Returns
    -------
    cdf : float or ndarray
        The cdf at ``x``, with the type of the input if it is a pandas Series.

    Notes
    -----
    This uses ``scipy.special.nctdtr``. Its absolute accuracy is about 1e-15
    and it can return nan far in the tail opposite to the sign of ``nc``. The
    reflection ``cdf(x; nc) = 1 - cdf(-x; -nc)`` is tried for those values. If
    that is nan too, then the probability is below the resolution of the
    function and 0 (``x < 0 < nc``) or 1 (``nc < 0 < x``) is returned.
    Values in the tails are therefore not accurate in a relative sense.

    .. versionchanged:: 0.16.0

       Complex ``x``, ``df`` and ``nc`` with a nonzero imaginary part are deprecated and
       give a ``FutureWarning``. They will raise a ``TypeError`` after statsmodels 0.18
       is released.
    """
    x = _check_complex(x, "x")
    df = _check_complex(df, "df")
    nc = _check_complex(nc, "nc")
    res = special.nctdtr(df, nc, x)
    nan = np.asarray(np.isnan(res))
    if not nan.any():
        return res
    # CDFLIB can return nan far in the tail opposite to the sign of ``nc``.
    # Retry with the reflection cdf(x; nc) = 1 - cdf(-x; -nc), which leaves
    # already finite values unchanged.
    x_, df_, nc_ = np.broadcast_arrays(
        np.asarray(x, dtype=float),
        np.asarray(df, dtype=float),
        np.asarray(nc, dtype=float),
    )
    alt = 1 - special.nctdtr(df_, -nc_, -x_)
    # If the reflection is nan too, the probability is below the resolution
    # of CDFLIB (absolute error of about 1e-15; the exact values in all such
    # cases we checked are smaller than 1e-17), so use the limit 0 or 1.
    # Invalid arguments stay nan.
    valid = np.isfinite(x_) & np.isfinite(nc_) & (df_ > 0)
    alt = np.where(np.isnan(alt) & valid & (x_ < 0) & (nc_ > 0), 0.0, alt)
    alt = np.where(np.isnan(alt) & valid & (x_ > 0) & (nc_ < 0), 1.0, alt)
    if np.ndim(res) == 0:
        return np.asarray(np.where(nan, alt, res))[()]
    # assign in place to keep the type of the input, e.g. a pandas Series
    res[nan] = alt[nan]
    return res


@_returns_python_scalars
def nct_sf(x, df, nc):
    """
    Survival function of the noncentral t distribution

    Parameters
    ----------
    x : array_like
        Quantiles.
    df : array_like
        Degrees of freedom.
    nc : array_like
        Noncentrality parameter.

    Returns
    -------
    sf : float or ndarray
        The survival function at ``x``, with the type of the input if it is a
        pandas Series.

    Notes
    -----
    This is ``nct_cdf(-x, df, -nc)``, which keeps the relative accuracy in the
    upper tail, where ``1 - nct_cdf(x, df, nc)`` cancels most digits. See
    `nct_cdf` for the handling of nan in the far tail.

    .. versionchanged:: 0.16.0

       Integer and boolean `x` and `nc` are converted to double. Their negatives wrapped
       around for unsigned integers, and the result was wrong.

       Complex ``x``, ``df`` and ``nc`` with a nonzero imaginary part are deprecated and
       give a ``FutureWarning``. They will raise a ``TypeError`` after statsmodels 0.18
       is released.
    """
    x, nc = _to_float(x), _to_float(nc)
    return nct_cdf(np.negative(x), df, np.negative(nc))


@_returns_python_scalars
def ncf_cdf(x, dfn, dfd, nc):
    """
    Cumulative distribution function of the noncentral F distribution

    Parameters
    ----------
    x : array_like
        Quantiles.
    dfn : array_like
        Numerator degrees of freedom.
    dfd : array_like
        Denominator degrees of freedom.
    nc : array_like
        Noncentrality parameter.

    Returns
    -------
    cdf : float or ndarray
        The cdf at ``x``, with the type of the input if it is a pandas Series
        or DataFrame.

    Notes
    -----
    This uses ``scipy.special.ncfdtr``.

    .. versionchanged:: 0.16.0

       Complex ``x``, ``dfn``, ``dfd`` and ``nc`` with a nonzero imaginary part are
       deprecated and give a ``FutureWarning``. They will raise a ``TypeError`` after
       statsmodels 0.18 is released.
    """
    x = _check_complex(x, "x")
    dfn = _check_complex(dfn, "dfn")
    dfd = _check_complex(dfd, "dfd")
    nc = _check_complex(nc, "nc")
    return special.ncfdtr(dfn, dfd, nc, x)


@_returns_python_scalars
def ncf_sf(x, dfn, dfd, nc):
    """
    Survival function of the noncentral F distribution

    Parameters
    ----------
    x : array_like
        Quantiles.
    dfn : array_like
        Numerator degrees of freedom.
    dfd : array_like
        Denominator degrees of freedom.
    nc : array_like
        Noncentrality parameter.

    Returns
    -------
    sf : float or ndarray
        The survival function at ``x``, with the type of the input if it is a
        pandas Series or DataFrame.

    Notes
    -----
    This uses ``scipy.stats.ncf.sf``, which keeps the relative accuracy in
    the upper tail, where ``1 - ncf_cdf(x, dfn, dfd, nc)`` cancels most
    digits and returns 0 in the far tail. For ``nc == 0`` the central F
    survival function is used, because ``scipy.stats.ncf.sf`` can return
    invalid values there.

    .. versionchanged:: 0.16.0
       The upper tail keeps its relative accuracy, where
       ``1 - ncf_cdf(x, dfn, dfd, nc)`` returned 0 or lost all digits.
       ``x < 0`` returns 1.0 instead of nan.

       Complex ``x``, ``dfn``, ``dfd`` and ``nc`` with a nonzero imaginary part are
       deprecated and give a ``FutureWarning``. They will raise a ``TypeError`` after
       statsmodels 0.18 is released.
    """
    x = _check_complex(x, "x")
    dfn = _check_complex(dfn, "dfn")
    dfd = _check_complex(dfd, "dfd")
    nc = _check_complex(nc, "nc")
    res = 1 - special.ncfdtr(dfn, dfd, nc, x)
    x_, dfn_, dfd_, nc_ = np.broadcast_arrays(x, dfn, dfd, nc)
    sf = np.where(
        nc_ == 0, stats.f.sf(x_, dfn_, dfd_), stats.ncf.sf(x_, dfn_, dfd_, nc_)
    )
    if np.ndim(res) == 0:
        return sf[()]
    # assign in place to keep the type of the input, e.g. a pandas Series
    res[:] = sf
    return res


@_returns_python_scalars
def ncf_ppf(q, dfn, dfd, nc):
    """
    Quantile function of the noncentral F distribution

    Parameters
    ----------
    q : array_like
        Probabilities.
    dfn : array_like
        Numerator degrees of freedom.
    dfd : array_like
        Denominator degrees of freedom.
    nc : array_like
        Noncentrality parameter.

    Returns
    -------
    ppf : float or ndarray
        The quantile at ``q``, with the type of the input if it is a pandas
        Series or DataFrame.

    Notes
    -----
    This uses ``scipy.special.ncfdtri`` for ``q <= 0.5``. For ``q > 0.5`` the
    survival function is inverted with ``scipy.stats.ncf.isf``, because
    ``ncfdtri`` cannot resolve quantiles when ``q`` is close to 1.

    .. versionchanged:: 0.16.0

       The quantiles for ``q > 0.5`` keep their accuracy when ``q`` is close to
       1. ``ncfdtri`` returned a quantile that was too small, or a very large
       number in old versions of SciPy, for ``q`` above about ``1 - 1e-10``.

       Complex ``q``, ``dfn``, ``dfd`` and ``nc`` with a nonzero imaginary part are
       deprecated and give a ``FutureWarning``. They will raise a ``TypeError`` after
       statsmodels 0.18 is released.
    """
    q = _check_complex(q, "q")
    dfn = _check_complex(dfn, "dfn")
    dfd = _check_complex(dfd, "dfd")
    nc = _check_complex(nc, "nc")
    res = special.ncfdtri(dfn, dfd, nc, q)
    q_, dfn_, dfd_, nc_ = np.broadcast_arrays(q, dfn, dfd, nc)
    upper = q_ > 0.5
    if not upper.any():
        return res
    ppf = np.array(res, dtype=float)
    ppf[upper] = stats.ncf.isf(1 - q_[upper], dfn_[upper], dfd_[upper], nc_[upper])
    if np.ndim(res) == 0:
        return ppf[()]
    # assign in place to keep the type of the input, e.g. a pandas Series
    res[:] = ppf
    return res


@_returns_python_scalars
def ttest_power(effect_size, nobs, alpha, df=None, alternative="two-sided"):
    """
    Calculate power of a ttest

    .. versionchanged:: 0.16.0

       NumPy integer and boolean values are converted to double. With int8 and uint8
       sample sizes the square root was half precision and products overflowed, which
       gave a wrong power or nan.

       Complex ``effect_size``, ``nobs``, ``alpha`` and ``df`` with a nonzero imaginary
       part are deprecated and give a ``FutureWarning``. They will raise a ``TypeError``
       after statsmodels 0.18 is released.

       pandas inputs are matched by label, see :ref:`labelled_inputs`. They used to be
       aligned partly by label and partly by position, which gave wrong powers for
       labels in another order and raised for a default index next to other labels. A
       Series next to a DataFrame is paired with its columns, as NumPy pairs a 1-d array
       with the last axis, and the result is a DataFrame. This used to raise for some of
       the arguments.

    Parameters
    ----------
    effect_size : float or array_like
        Standardized effect size, mean divided by the standard deviation.
    nobs : int, float or array_like
        Sample size, number of observations.
    alpha : float or array_like in interval (0,1)
        Significance level, e.g., 0.05, is the probability of a type I
        error, that is wrong rejections if the Null Hypothesis is true.
    df : int, float or array_like, optional
        Degrees of freedom. By default this is None, and ``df = nobs - 1``
        is used. The power is nan where ``df`` is not positive.

        .. versionchanged:: 0.16.0

           With array arguments the power is nan only for the elements with
           ``df <= 0``; the whole result used to be a scalar nan.
    alternative : {'two-sided', 'larger', 'smaller'}, optional
        Extra argument to choose whether the power is calculated for a
        two-sided (default) or one sided test. The one-sided test can be
        either 'larger', 'smaller'.

        .. deprecated:: 0.15.0

           The alias ``"2s"`` of ``"two-sided"`` is deprecated and will be
           removed after statsmodels 0.17 is released.

    Returns
    -------
    power : float or ndarray
        Power of the test, e.g., 0.8, is one minus the probability of a
        type II error. Power is the probability that the test correctly
        rejects the Null Hypothesis if the Alternative Hypothesis is true.
    """
    match = _match_elementwise(
        effect_size,
        nobs,
        alpha,
        df,
        names=["effect_size", "nobs", "alpha", "df"],
        func="ttest_power",
        always=True,
    )
    effect_size, nobs, alpha, df = match.arrays
    # pandas input keeps its type, so that the power has its index
    effect_size, nobs, alpha = (
        PandasWrapper(x).wrap(
            array_like(x, name, dtype=np.floating, mindim=0, allow_complex=False)
        )
        for x, name in ((effect_size, "effect_size"), (nobs, "nobs"), (alpha, "alpha"))
    )
    if df is not None:
        df = PandasWrapper(df).wrap(
            array_like(df, "df", dtype=np.floating, mindim=0, allow_complex=False)
        )
    if not np.all(np.greater(alpha, 0) & np.less(alpha, 1)):
        raise ValueError(f"alpha must be in the range (0, 1), got {alpha}")
    d = effect_size
    if df is None:
        df = nobs - 1

    alternative = string_like(
        alternative,
        "alternative",
        options=("two-sided", "larger", "smaller"),
        lower=False,
        deprecated=_ALTERNATIVE_ALIASES,
        removed_after="0.17",
    )
    if alternative == "two-sided":
        alpha_ = alpha / 2.0  # no inplace changes, does not work
    else:
        alpha_ = alpha

    pow_ = 0
    # The critical values are nan where df <= 0, and the noncentral t
    # functions return nan there, so the power is nan for those elements only.
    # (A guard against an endless loop of these functions at nan in old SciPy,
    # https://github.com/scipy/scipy/issues/2667, returned a scalar nan.)
    # A negative nobs, e.g. in the root finding of solve_power, has df < 0 by
    # default and a nan noncentrality.
    with np.errstate(invalid="ignore"):
        nc = d * np.sqrt(nobs)
    if alternative in ["two-sided", "larger"]:
        crit_upp = t_isf(alpha_, df)
        # print crit_upp, df, d*np.sqrt(nobs)
        # use private methods, generic methods return nan with negative d
        # pow_ = stats.nct._sf(crit_upp, df, d*np.sqrt(nobs))
        # use scipy.special
        pow_ = nct_sf(crit_upp, df, nc)
    if alternative in ["two-sided", "smaller"]:
        crit_low = t_ppf(alpha_, df)
        # print crit_low, df, d*np.sqrt(nobs)
        # pow_ += stats.nct._cdf(crit_low, df, d*np.sqrt(nobs))
        pow_ += nct_cdf(crit_low, df, nc)
    return _wrap_results(match, pow_)


@_returns_python_scalars
def normal_power(effect_size, nobs, alpha, alternative="two-sided", sigma=1.0):
    """
    Calculate power of a normal distributed test statistic

    .. versionchanged:: 0.16.0

       NumPy integer and boolean values are converted to double. With int8 and uint8
       sample sizes the square root was half precision and products overflowed, which
       gave a wrong power or nan.

       Complex ``effect_size``, ``nobs``, ``alpha`` and ``sigma`` with a nonzero
       imaginary part are deprecated and give a ``FutureWarning``. They will raise a
       ``TypeError`` after statsmodels 0.18 is released.

    Parameters
    ----------
    effect_size : float or array_like
        difference in the estimated means or statistics under the alternative
        normalized by the standard deviation (without division by sqrt(nobs).
    nobs : float, int or array_like
        number of observations
    alpha : float or array_like in interval (0,1)
        significance level, e.g., 0.05, is the probability of a type I
        error, that is wrong rejections if the Null Hypothesis is true.

        .. deprecated:: 0.16.0

           nan elements of an array `alpha` next to other elements are
           deprecated and will raise a ``ValueError`` in statsmodels 0.18.
           Until then their power is nan.
    alternative : {'two-sided', 'larger', 'smaller'}, optional
        extra argument to choose whether the power is calculated for a
        two-sided (default) or one sided test. The one-sided test can be
        either 'larger', 'smaller'.

        .. deprecated:: 0.15.0

           The alias ``"2s"`` of ``"two-sided"`` is deprecated and will be
           removed after statsmodels 0.17 is released.
    sigma : float or array_like, optional
        The standard deviation used to standardize the effect size.

    Returns
    -------
    power : float or ndarray
        Power of the test, e.g., 0.8, is one minus the probability of a
        type II error. Power is the probability that the test correctly
        rejects the Null Hypothesis if the Alternative Hypothesis is true.
    """
    match = _match_elementwise(
        effect_size,
        nobs,
        alpha,
        sigma,
        names=["effect_size", "nobs", "alpha", "sigma"],
        func="normal_power",
    )
    effect_size, nobs, alpha, sigma = match.arrays
    effect_size, nobs, alpha, sigma = (
        array_like(x, name, dtype=np.floating, mindim=0, allow_complex=False)
        for x, name in (
            (effect_size, "effect_size"),
            (nobs, "nobs"),
            (alpha, "alpha"),
            (sigma, "sigma"),
        )
    )
    _check_alpha(alpha)

    d = effect_size

    alternative = string_like(
        alternative,
        "alternative",
        options=("two-sided", "larger", "smaller"),
        lower=False,
        deprecated=_ALTERNATIVE_ALIASES,
        removed_after="0.17",
    )
    if alternative == "two-sided":
        alpha_ = alpha / 2.0  # no inplace changes, does not work
    else:
        alpha_ = alpha

    pow_ = 0
    if alternative in ["two-sided", "larger"]:
        crit = norm_isf(alpha_)
        pow_ = norm_sf(crit - d * np.sqrt(nobs) / sigma)
    if alternative in ["two-sided", "smaller"]:
        crit = norm_ppf(alpha_)
        pow_ += norm_cdf(crit - d * np.sqrt(nobs) / sigma)
    return _wrap_results(match, pow_)


@_returns_python_scalars
def normal_power_het(
    diff, nobs, alpha, std_null=1.0, std_alternative=None, alternative="two-sided"
):
    """
    Calculate power of a normal distributed test statistic

    This is a generalization of `normal_power` when variance under Null and
    Alternative differ.

    .. versionchanged:: 0.16.0

       NumPy integer and boolean values are converted to double. With int8 and uint8
       sample sizes the square root was half precision and products overflowed, which
       gave a wrong power or nan.

       Complex ``diff``, ``nobs``, ``alpha``, ``std_null`` and ``std_alternative`` with
       a nonzero imaginary part are deprecated and give a ``FutureWarning``. They will
       raise a ``TypeError`` after statsmodels 0.18 is released.

    Parameters
    ----------
    diff : float or array_like
        difference in the estimated means or statistics under the alternative.
    nobs : float, int or array_like
        number of observations
    alpha : float or array_like in interval (0,1)
        significance level, e.g., 0.05, is the probability of a type I
        error, that is wrong rejections if the Null Hypothesis is true.

        .. deprecated:: 0.16.0

           nan elements of an array `alpha` next to other elements are
           deprecated and will raise a ``ValueError`` in statsmodels 0.18.
           Until then their power is nan.
    std_null : float or array_like, optional
        standard deviation under the Null hypothesis without division by
        sqrt(nobs)
    std_alternative : float or array_like, optional
        standard deviation under the Alternative hypothesis without division
        by sqrt(nobs). If None, ``std_alternative`` is set to the value of
        ``std_null``.
    alternative : {'two-sided', 'larger', 'smaller'}, optional
        extra argument to choose whether the power is calculated for a
        two-sided (default) or one sided test. The one-sided test can be
        either 'larger', 'smaller'.

        .. deprecated:: 0.15.0

           The alias ``"2s"`` of ``"two-sided"`` is deprecated and will be
           removed after statsmodels 0.17 is released.

    Returns
    -------
    power : float or ndarray
        Power of the test, e.g., 0.8, is one minus the probability of a
        type II error. Power is the probability that the test correctly
        rejects the Null Hypothesis if the Alternative Hypothesis is true.
    """
    match = _match_elementwise(
        diff,
        nobs,
        alpha,
        std_null,
        std_alternative,
        names=["diff", "nobs", "alpha", "std_null", "std_alternative"],
        func="normal_power_het",
    )
    diff, nobs, alpha, std_null, std_alternative = match.arrays
    diff, nobs, alpha, std_null = (
        array_like(x, name, dtype=np.floating, mindim=0, allow_complex=False)
        for x, name in (
            (diff, "diff"),
            (nobs, "nobs"),
            (alpha, "alpha"),
            (std_null, "std_null"),
        )
    )
    std_alternative = array_like(
        std_alternative,
        "std_alternative",
        dtype=np.floating,
        mindim=0,
        optional=True,
        allow_complex=False,
    )
    _check_alpha(alpha)

    d = diff
    if std_alternative is None:
        std_alternative = std_null

    alternative = string_like(
        alternative,
        "alternative",
        options=("two-sided", "larger", "smaller"),
        lower=False,
        deprecated=_ALTERNATIVE_ALIASES,
        removed_after="0.17",
    )
    if alternative == "two-sided":
        alpha_ = alpha / 2.0  # no inplace changes, does not work
    else:
        alpha_ = alpha

    std_ratio = std_null / std_alternative
    pow_ = 0
    if alternative in ["two-sided", "larger"]:
        crit = stats.norm.isf(alpha_)
        pow_ = stats.norm.sf(crit * std_ratio - d * np.sqrt(nobs) / std_alternative)
    if alternative in ["two-sided", "smaller"]:
        crit = stats.norm.ppf(alpha_)
        pow_ += stats.norm.cdf(crit * std_ratio - d * np.sqrt(nobs) / std_alternative)
    return _wrap_results(match, pow_)


@_returns_python_scalars
def ttest_power_het(
    diff,
    nobs,
    alpha,
    std_null=1.0,
    std_alternative=None,
    alternative="two-sided",
    *,
    ddof=1,
):
    """
    Calculate power of a t distributed test statistic with heterogeneous scales

    This is the t distribution version of `normal_power_het`, for a test
    statistic whose standard deviation differs under the null and the
    alternative hypothesis.

    .. versionadded:: 0.16.0

    Parameters
    ----------
    diff : float or array_like
        Difference in the estimated means or statistics under the
        alternative.
    nobs : float or array_like
        Number of observations.
    alpha : float or array_like in interval (0,1)
        Significance level, e.g., 0.05, is the probability of a type I
        error, that is wrong rejections if the Null Hypothesis is true.
    std_null : float or array_like, optional
        Standard deviation under the null hypothesis without division by
        sqrt(nobs). Default is 1.
    std_alternative : float or array_like, optional
        Standard deviation under the alternative hypothesis without division
        by sqrt(nobs). If None, ``std_alternative`` is set to the value of
        ``std_null``.
    alternative : {"two-sided", "larger", "smaller"}, optional
        Whether the power is calculated for a two-sided (default) or a
        one-sided test, with the alternative hypothesis that the difference
        is larger or smaller than 0.
    ddof : float, optional
        Degrees of freedom correction, a non-negative number. The degrees of
        freedom of the t distribution are ``df = nobs - ddof``. Default is 1,
        the one-sample t-test.

    Returns
    -------
    power : float or ndarray
        Power of the test, e.g., 0.8, is one minus the probability of a
        type II error. Power is the probability that the test correctly
        rejects the Null Hypothesis if the Alternative Hypothesis is true.
        The power is nan where ``nobs``, ``std_null`` or ``std_alternative``
        is not positive and finite, or where ``df = nobs - ddof`` is not
        positive.

    Raises
    ------
    ValueError
        If ``alpha`` is not in the interval (0, 1), or if ``ddof`` is
        negative or not finite.

    See Also
    --------
    normal_power_het
        The power with a normal distributed test statistic.
    ttest_power
        The power of the t-test, equal to this power if ``std_null`` and
        ``std_alternative`` are equal.
    ttest_sample_size_one_tail
        The sample size for a given power.

    Notes
    -----
    The test statistic is ``T = sqrt(nobs) * d / s``, where ``d`` is the
    estimate of the difference and ``s`` the estimate of its standard
    deviation, with ``df`` degrees of freedom. Under the alternative
    hypothesis the power is computed for

    ``T = (sqrt(nobs) * diff + std_alternative * Z) / (std_null * sqrt(V / df))``

    with independent ``Z``, a standard normal random variable, and ``V``, a
    chi-square random variable with ``df`` degrees of freedom. The scaled
    statistic ``T * std_null / std_alternative`` has the noncentral t
    distribution with noncentrality ``sqrt(nobs) * diff / std_alternative``.
    The null hypothesis is rejected if ``T`` is in the tails of the t
    distribution with ``df`` degrees of freedom.

    The power is exact if ``std_null`` is equal to ``std_alternative``, and
    then equal to the power of `ttest_power` with effect size
    ``diff / std_null`` and ``df = nobs - ddof``. Otherwise it is an
    approximation. An example is the two-sample t-test with pooled variance
    if the variances of the two groups differ. With ``nobs1`` and ``nobs2``
    observations, group variances ``var1`` and ``var2`` and
    ``nobs = nobs1 + nobs2``, ``ddof=2``,

    ``std_alternative = sqrt(nobs * (var1 / nobs1 + var2 / nobs2))``

    is the standard deviation of the difference in means and

    ``std_null = sqrt(nobs * var_pooled * (1 / nobs1 + 1 / nobs2))``

    with the expected value of the pooled variance,
    ``var_pooled = ((nobs1 - 1) * var1 + (nobs2 - 1) * var2) / (nobs - 2)``.
    The pooled variance is not a scaled chi-square random variable with
    ``nobs - 2`` degrees of freedom if the variances differ.
    """
    match = _match_elementwise(
        diff,
        nobs,
        alpha,
        std_null,
        std_alternative,
        names=["diff", "nobs", "alpha", "std_null", "std_alternative"],
        func="ttest_power_het",
    )
    diff, nobs, alpha, std_null, std_alternative = match.arrays
    diff = array_like(diff, "diff", mindim=0)
    nobs = array_like(nobs, "nobs", mindim=0)
    alpha = array_like(alpha, "alpha", mindim=0)
    std_null = array_like(std_null, "std_null", mindim=0)
    std_alternative = array_like(
        std_alternative, "std_alternative", mindim=0, optional=True
    )
    ddof = float_like(ddof, "ddof")
    alternative = string_like(
        alternative,
        "alternative",
        options=("two-sided", "larger", "smaller"),
        lower=False,
    )
    if not np.all(np.greater(alpha, 0) & np.less(alpha, 1)):
        raise ValueError(f"alpha must be in the range (0, 1), got {alpha}")
    if not (np.isfinite(ddof) and ddof >= 0):
        raise ValueError(f"ddof must be non-negative and finite, got {ddof}")
    if std_alternative is None:
        std_alternative = std_null

    df = nobs - ddof
    # The power is nan for invalid values, elementwise as in ttest_power. The
    # critical values and the noncentral t functions are nan where df <= 0 or
    # nobs is not finite, but not for invalid scales.
    valid = (
        np.isfinite(std_null)
        & (std_null > 0)
        & np.isfinite(std_alternative)
        & (std_alternative > 0)
    )
    alpha_ = alpha / 2 if alternative == "two-sided" else alpha
    with np.errstate(invalid="ignore", divide="ignore"):
        std_ratio = std_null / std_alternative
        nc = diff * np.sqrt(nobs) / std_alternative
    power = 0.0
    if alternative in ("two-sided", "larger"):
        power = nct_sf(std_ratio * stats.t.isf(alpha_, df), df, nc)
    if alternative in ("two-sided", "smaller"):
        power = power + nct_cdf(std_ratio * stats.t.ppf(alpha_, df), df, nc)
    return _wrap_results(match, np.where(valid, power, np.nan)[()])


@_returns_python_scalars
def normal_sample_size_one_tail(diff, power, alpha, std_null=1.0, std_alternative=None):
    """
    Explicit sample size computation if only one tail is relevant

    The sample size is based on the power in one tail assuming that the
    alternative is in the tail where the test has power that increases
    with sample size.
    Use alpha/2 to compute the one tail approximation to the two-sided
    test, i.e., consider only one tail of two-sided test.

    Parameters
    ----------
    diff : float or array_like
        difference in the estimated means or statistics under the alternative.
    power : float or array_like in interval (0,1)
        power of the test, e.g., 0.8, is one minus the probability of a type II
        error. Power is the probability that the test correctly rejects the
        Null Hypothesis if the Alternative Hypothesis is true.
    alpha : float or array_like in interval (0,1)
        significance level, e.g., 0.05, is the probability of a type I
        error, that is wrong rejections if the Null Hypothesis is true.
        Note: alpha is used for one tail. Use alpha/2 for two-sided
        alternative.
    std_null : float or array_like, optional
        standard deviation under the Null hypothesis without division by
        sqrt(nobs)
    std_alternative : float or array_like, optional
        standard deviation under the Alternative hypothesis without division
        by sqrt(nobs). Defaults to None. If None, ``std_alternative`` is set
        to the value of ``std_null``.

    Returns
    -------
    nobs : float or ndarray
        Sample size to achieve (at least) the desired power.
        If the minimum power is satisfied for all positive sample sizes, then
        ``nobs`` will be zero. This will be the case when power <= alpha if
        std_alternative is equal to std_null.

    Notes
    -----
    .. versionchanged:: 0.16.0

       Complex ``diff``, ``power``, ``alpha``, ``std_null`` and ``std_alternative`` with
       a nonzero imaginary part are deprecated and give a ``FutureWarning``. They will
       raise a ``TypeError`` after statsmodels 0.18 is released.

       pandas inputs are matched by label, see :ref:`labelled_inputs`. ``diff``,
       ``std_null`` and ``std_alternative`` used to be aligned by label, with nan for
       labels that only some of them have, and ``power`` and ``alpha`` were paired with
       them by position. A Series next to a DataFrame is paired with its columns, as
       NumPy pairs a 1-d array with the last axis, and the result is a DataFrame. This
       used to raise for some of the arguments.
    """
    match = _match_elementwise(
        diff,
        power,
        alpha,
        std_null,
        std_alternative,
        names=["diff", "power", "alpha", "std_null", "std_alternative"],
        func="normal_sample_size_one_tail",
        always=True,
    )
    diff, power, alpha, std_null, std_alternative = match.arrays
    # pandas input keeps its type, so that the sample size has its index
    diff, power, alpha, std_null = (
        PandasWrapper(x).wrap(
            array_like(x, name, dtype=np.floating, mindim=0, allow_complex=False)
        )
        for x, name in (
            (diff, "diff"),
            (power, "power"),
            (alpha, "alpha"),
            (std_null, "std_null"),
        )
    )
    if std_alternative is None:
        std_alternative = std_null
    else:
        std_alternative = PandasWrapper(std_alternative).wrap(
            array_like(
                std_alternative,
                "std_alternative",
                dtype=np.floating,
                mindim=0,
                allow_complex=False,
            )
        )

    crit_power = stats.norm.isf(power)
    crit = stats.norm.isf(alpha)
    n1 = (np.maximum(crit * std_null - crit_power * std_alternative, 0) / diff) ** 2
    return _wrap_results(match, n1)


@_returns_python_scalars
def ttest_sample_size_one_tail(
    diff, power, alpha, std_null=1.0, std_alternative=None, *, ddof=1
):
    """
    Sample size of a t distributed test statistic if only one tail is relevant

    This is the t distribution version of `normal_sample_size_one_tail`. It
    solves the power in the tail of ``diff`` of `ttest_power_het` for the
    number of observations. Use alpha/2 to compute the one tail approximation
    to the two-sided test, i.e., consider only one tail of two-sided test.

    .. versionadded:: 0.16.0

    Parameters
    ----------
    diff : float or array_like
        Difference in the estimated means or statistics under the
        alternative.
    power : float or array_like in interval (0,1)
        Power of the test, e.g., 0.8, is one minus the probability of a type
        II error. Power is the probability that the test correctly rejects
        the Null Hypothesis if the Alternative Hypothesis is true.
    alpha : float or array_like in interval (0,1)
        Significance level, e.g., 0.05, is the probability of a type I
        error, that is wrong rejections if the Null Hypothesis is true.
        Note: alpha is used for one tail. Use alpha/2 for two-sided
        alternative.
    std_null : float or array_like, optional
        Standard deviation under the null hypothesis without division by
        sqrt(nobs). Default is 1.
    std_alternative : float or array_like, optional
        Standard deviation under the alternative hypothesis without division
        by sqrt(nobs). If None, ``std_alternative`` is set to the value of
        ``std_null``.
    ddof : float, optional
        Degrees of freedom correction, a non-negative number. The degrees of
        freedom of the t distribution are ``df = nobs - ddof``. Default is 1,
        the one-sample t-test.

    Returns
    -------
    nobs : float or ndarray
        Sample size to achieve the desired power. If the power is at least
        ``power`` for all sample sizes with at least one degree of freedom,
        then ``nobs`` is ``ddof + 1``. ``nobs`` is nan where ``diff`` is 0 or
        not finite, or where ``std_null`` or ``std_alternative`` is not
        positive and finite.

    Raises
    ------
    ValueError
        If ``power`` or ``alpha`` is not in the interval (0, 1), or if
        ``ddof`` is negative or not finite.

    See Also
    --------
    normal_sample_size_one_tail
        The sample size with a normal distributed test statistic.
    ttest_power_het
        The power of the test statistic.

    Notes
    -----
    The sample size is not an integer. The power of the t-test is not
    monotonic in the sample size if the degrees of freedom are small, and
    the sample size is the root of the power equation that is found by a
    search that starts at the sample size of `normal_sample_size_one_tail`.
    """
    match = _match_elementwise(
        diff,
        power,
        alpha,
        std_null,
        std_alternative,
        names=["diff", "power", "alpha", "std_null", "std_alternative"],
        func="ttest_sample_size_one_tail",
    )
    diff, power, alpha, std_null, std_alternative = match.arrays
    diff = array_like(diff, "diff", mindim=0)
    power = array_like(power, "power", mindim=0)
    alpha = array_like(alpha, "alpha", mindim=0)
    std_null = array_like(std_null, "std_null", mindim=0)
    std_alternative = array_like(
        std_alternative, "std_alternative", mindim=0, optional=True
    )
    ddof = float_like(ddof, "ddof")
    if not np.all(np.greater(power, 0) & np.less(power, 1)):
        raise ValueError(f"power must be in the range (0, 1), got {power}")
    if not np.all(np.greater(alpha, 0) & np.less(alpha, 1)):
        raise ValueError(f"alpha must be in the range (0, 1), got {alpha}")
    if not (np.isfinite(ddof) and ddof >= 0):
        raise ValueError(f"ddof must be non-negative and finite, got {ddof}")
    if std_alternative is None:
        std_alternative = std_null

    # the power in the tail of diff is the power in the upper tail of |diff|
    diff, power, alpha, std_null, std_alternative = np.broadcast_arrays(
        np.abs(diff), power, alpha, std_null, std_alternative
    )
    valid = (
        np.isfinite(diff)
        & (diff > 0)
        & np.isfinite(std_null)
        & (std_null > 0)
        & np.isfinite(std_alternative)
        & (std_alternative > 0)
    )
    nobs = np.full(diff.shape, np.nan)
    for idx in np.ndindex(diff.shape):
        if valid[idx]:
            nobs[idx] = _ttest_nobs_one_tail(
                diff[idx],
                power[idx],
                alpha[idx],
                std_null[idx],
                std_alternative[idx],
                ddof,
            )
    return _wrap_results(match, nobs[()])


def _ttest_nobs_one_tail(diff, power, alpha, std_null, std_alternative, ddof):
    """
    Sample size of the upper tail of ttest_power_het for scalar arguments

    Parameters
    ----------
    diff : float
        Positive difference under the alternative.
    power : float
        Power of the test, in the interval (0, 1).
    alpha : float
        Significance level of the upper tail, in the interval (0, 1).
    std_null : float
        Positive standard deviation under the null hypothesis.
    std_alternative : float
        Positive standard deviation under the alternative hypothesis.
    ddof : float
        Non-negative degrees of freedom correction.

    Returns
    -------
    float
        The sample size. See `ttest_sample_size_one_tail`.
    """

    def func(nobs):
        power_nobs = ttest_power_het(
            diff,
            nobs,
            alpha,
            std_null,
            std_alternative,
            alternative="larger",
            ddof=ddof,
        )
        return power_nobs - power

    # at least one degree of freedom
    nobs_min = ddof + 1
    nobs_normal = normal_sample_size_one_tail(
        diff, power, alpha, std_null, std_alternative
    )
    upp = max(nobs_normal, nobs_min)
    # the power increases to 1 with the sample size since diff > 0
    while func(upp) < 0:
        upp = 2 * upp
    # halve the degrees of freedom until the power is below the target, the
    # power is not monotonic in the sample size for small degrees of freedom
    low = upp
    while low > nobs_min:
        low = max(ddof + (low - ddof) / 2, nobs_min)
        if func(low) < 0:
            return optimize.brentq(func, low, upp)
    return nobs_min


@_returns_python_scalars
def ftest_anova_power(effect_size, nobs, alpha, k_groups=2, df=None):
    """
    Power for ftest for one way anova with k equal sized groups

    nobs total sample size, sum over all groups

    should be general nobs observations, k_groups restrictions ???

    Parameters
    ----------
    effect_size : float or array_like
        Standardized effect size, according to Cohen's f definition.
    nobs : int, float or array_like
        Total sample size, sum over all groups.
    alpha : float or array_like in interval (0,1)
        Significance level, e.g., 0.05, is the probability of a type I
        error, that is wrong rejections if the Null Hypothesis is true.

        .. deprecated:: 0.16.0

           nan elements of an array `alpha` next to other elements are
           deprecated and will raise a ``ValueError`` in statsmodels 0.18.
           Until then their power is nan.
    k_groups : int or array_like, optional
        Number of groups in the one-way ANOVA. Default is 2.
    df : None
        Unused. Included for compatibility; degrees of freedom are
        computed internally from ``nobs`` and ``k_groups``.

    Returns
    -------
    power : float or ndarray
        Power of the test, e.g., 0.8, is one minus the probability of a
        type II error. Power is the probability that the test correctly
        rejects the Null Hypothesis if the Alternative Hypothesis is true.

    Notes
    -----
    .. versionchanged:: 0.16.0

       Complex ``effect_size``, ``nobs``, ``alpha``, ``k_groups`` and ``df`` with a
       nonzero imaginary part are deprecated and give a ``FutureWarning``. They will
       raise a ``TypeError`` after statsmodels 0.18 is released.

       pandas inputs are matched by label, see :ref:`labelled_inputs`. They used to be
       aligned partly by label and partly by position, which gave wrong powers for
       labels in another order and raised for a default index next to other labels. A
       Series next to a DataFrame is paired with its columns, as NumPy pairs a 1-d array
       with the last axis, and the result is a DataFrame. This used to raise for some of
       the arguments.
    """
    match = _match_elementwise(
        effect_size,
        nobs,
        alpha,
        k_groups,
        names=["effect_size", "nobs", "alpha", "k_groups"],
        func="ftest_anova_power",
        always=True,
    )
    effect_size, nobs, alpha, k_groups = match.arrays
    df = _check_complex(df, "df")
    # pandas input keeps its type, so that the power has its index
    effect_size, nobs, alpha, k_groups = (
        PandasWrapper(x).wrap(
            array_like(x, name, dtype=np.floating, mindim=0, allow_complex=False)
        )
        for x, name in (
            (effect_size, "effect_size"),
            (nobs, "nobs"),
            (alpha, "alpha"),
            (k_groups, "k_groups"),
        )
    )
    _check_alpha(alpha)
    df_num = k_groups - 1
    df_denom = nobs - k_groups
    crit = stats.f.isf(alpha, df_num, df_denom)
    pow_ = ncf_sf(crit, df_num, df_denom, effect_size**2 * nobs)
    return _wrap_results(match, pow_)


@_returns_python_scalars
def ftest_power(effect_size, df2, df1, alpha, ncc=1):
    """
    Calculate the power of a F-test

    Parameters
    ----------
    effect_size : float or array_like
        The effect size is here Cohen's ``f``, the square root of ``f2``.
    df2 : int, float or array_like
        Denominator degrees of freedom.
        This corresponds to the df_resid in Wald tests.
    df1 : int, float or array_like
        Numerator degrees of freedom.
        This corresponds to the number of constraints in Wald tests.
    alpha : float or array_like in interval (0,1)
        significance level, e.g., 0.05, is the probability of a type I
        error, that is wrong rejections if the Null Hypothesis is true.

        .. deprecated:: 0.16.0

           nan elements of an array `alpha` next to other elements are
           deprecated and will raise a ``ValueError`` in statsmodels 0.18.
           Until then their power is nan.
    ncc : int, optional
        degrees of freedom correction for non-centrality parameter.
        see Notes

    Returns
    -------
    power : float or ndarray
        Power of the test, e.g., 0.8, is one minus the probability of a
        type II error. Power is the probability that the test correctly
        rejects the Null Hypothesis if the Alternative Hypothesis is true.

    Notes
    -----
    changed in 0.14: use df2, df1 instead of df_num, df_denom as arg names.
    The latter had reversed meaning.

    The sample size is given implicitly by ``df2`` with fixed number of
    constraints given by numerator degrees of freedom ``df1``:

        nobs = df2 + df1 + ncc

    Set ncc=0 to match t-test, or f-test in LikelihoodModelResults.
    ncc=1 matches the non-centrality parameter of Cohen (1988)

    ftest_power with ncc=0 should also be correct for f_test in regression
    models, with df_num (df1) as number of constraints and d_denom (df2) as
    df_resid.

    .. versionchanged:: 0.16.0

       Complex ``effect_size``, ``df2``, ``df1``, ``alpha`` and ``ncc`` with a nonzero
       imaginary part are deprecated and give a ``FutureWarning``. They will raise a
       ``TypeError`` after statsmodels 0.18 is released.

       pandas inputs are matched by label, see :ref:`labelled_inputs`. They used to be
       aligned partly by label and partly by position, which gave wrong powers for
       labels in another order and raised for a default index next to other labels. A
       Series next to a DataFrame is paired with its columns, as NumPy pairs a 1-d array
       with the last axis, and the result is a DataFrame. This used to raise for some of
       the arguments.
    """
    match = _match_elementwise(
        effect_size,
        df2,
        df1,
        alpha,
        ncc,
        names=["effect_size", "df2", "df1", "alpha", "ncc"],
        func="ftest_power",
        always=True,
    )
    effect_size, df2, df1, alpha, ncc = match.arrays
    ncc = _check_complex(ncc, "ncc")
    # pandas input keeps its type, so that the power has its index
    effect_size, df2, df1, alpha = (
        PandasWrapper(x).wrap(
            array_like(x, name, dtype=np.floating, mindim=0, allow_complex=False)
        )
        for x, name in (
            (effect_size, "effect_size"),
            (df2, "df2"),
            (df1, "df1"),
            (alpha, "alpha"),
        )
    )
    _check_alpha(alpha)
    df_num, df_denom = df1, df2
    nc = effect_size**2 * (df_denom + df_num + ncc)
    crit = stats.f.isf(alpha, df_num, df_denom)
    # pow_ = stats.ncf.sf(crit, df_num, df_denom, nc)
    # use scipy.special for ncf
    pow_ = ncf_sf(crit, df_num, df_denom, nc)
    return _wrap_results(match, pow_)


@_returns_python_scalars
def ftest_power_f2(effect_size, df_num, df_denom, alpha, ncc=1):
    """
    Calculate the power of a F-test

    Based on Cohen's `f^2` effect size.

    This assumes

        df_num : numerator degrees of freedom, (number of constraints)
        df_denom : denominator degrees of freedom (df_resid in regression)
        nobs = df_denom + df_num + ncc
        nc = effect_size * nobs  (noncentrality index)

    Power is computed one-sided in the upper tail.

    Parameters
    ----------
    effect_size : float or array_like
        Cohen's f2 effect size or noncentrality divided by nobs.
    df_num : int, float or array_like
        Numerator degrees of freedom.
        This corresponds to the number of constraints in Wald tests.
    df_denom : int, float or array_like
        Denominator degrees of freedom.
        This corresponds to the df_resid in Wald tests.
    alpha : float or array_like in interval (0,1)
        significance level, e.g., 0.05, is the probability of a type I
        error, that is wrong rejections if the Null Hypothesis is true.

        .. deprecated:: 0.16.0

           nan elements of an array `alpha` next to other elements are
           deprecated and will raise a ``ValueError`` in statsmodels 0.18.
           Until then their power is nan.
    ncc : int, optional
        degrees of freedom correction for non-centrality parameter.
        see Notes

    Returns
    -------
    power : float or ndarray
        Power of the test, e.g., 0.8, is one minus the probability of a
        type II error. Power is the probability that the test correctly
        rejects the Null Hypothesis if the Alternative Hypothesis is true.

    Notes
    -----
    The sample size is given implicitly by ``df_denom`` with fixed number of
    constraints given by numerator degrees of freedom ``df_num``:

        nobs = df_denom + df_num + ncc

    Set ncc=0 to match t-test, or f-test in LikelihoodModelResults.
    ncc=1 matches the non-centrality parameter of Cohen (1988)

    ftest_power with ncc=0 should also be correct for f_test in regression
    models, with df_num (df1) as number of constraints and d_denom (df2) as
    df_resid.

    .. versionchanged:: 0.16.0

       Complex ``effect_size``, ``df_num``, ``df_denom``, ``alpha`` and ``ncc`` with a
       nonzero imaginary part are deprecated and give a ``FutureWarning``. They will
       raise a ``TypeError`` after statsmodels 0.18 is released.

       pandas inputs are matched by label, see :ref:`labelled_inputs`. They used to be
       aligned partly by label and partly by position, which gave wrong powers for
       labels in another order and raised for a default index next to other labels. A
       Series next to a DataFrame is paired with its columns, as NumPy pairs a 1-d array
       with the last axis, and the result is a DataFrame. This used to raise for some of
       the arguments.
    """
    match = _match_elementwise(
        effect_size,
        df_num,
        df_denom,
        alpha,
        ncc,
        names=["effect_size", "df_num", "df_denom", "alpha", "ncc"],
        func="ftest_power_f2",
        always=True,
    )
    effect_size, df_num, df_denom, alpha, ncc = match.arrays
    ncc = _check_complex(ncc, "ncc")
    # a list effect_size used to be repeated by the multiplication below;
    # pandas input keeps its type, so that the power has its index
    effect_size, df_num, df_denom, alpha = (
        PandasWrapper(x).wrap(
            array_like(x, name, dtype=np.floating, mindim=0, allow_complex=False)
        )
        for x, name in (
            (effect_size, "effect_size"),
            (df_num, "df_num"),
            (df_denom, "df_denom"),
            (alpha, "alpha"),
        )
    )
    _check_alpha(alpha)

    nc = effect_size * (df_denom + df_num + ncc)
    crit = stats.f.isf(alpha, df_num, df_denom)
    # pow_ = stats.ncf.sf(crit, df_num, df_denom, nc)
    # use scipy.special for ncf
    pow_ = ncf_sf(crit, df_num, df_denom, nc)
    return _wrap_results(match, pow_)


# class based implementation
# --------------------------


class Power:
    """
    Statistical Power calculations, Base Class

    so far this could all be class methods
    """

    def __init__(self):
        # Populated by `solve_power`; declared here so they exist (as
        # None) even before `solve_power` has been called.
        self._counter = None
        self.cache_fit_res = None

        # used only for instance level start values
        self.start_ttp = {
            "effect_size": 0.01,
            "nobs": 10.0,
            "alpha": 0.15,
            "power": 0.6,
            "nobs1": 10.0,
            "ratio": 1,
            "df_num": 10,
            "df_denom": 3,  # for FTestPower
        }
        # TODO: nobs1 and ratio are for ttest_ind,
        #      need start_ttp for each test/class separately,
        # possible rootfinding problem for effect_size, starting small seems to
        # work
        from collections import defaultdict

        self.start_bqexp = defaultdict(dict)
        for key in ["nobs", "nobs1", "df_num", "df_denom"]:
            self.start_bqexp[key] = {"low": 2.0, "start_upp": 50.0}
        for key in ["df_denom"]:
            self.start_bqexp[key] = {"low": 1.0, "start_upp": 50.0}
        for key in ["ratio"]:
            # a float, the expanding bracket search multiplies the upper bound
            # by 10, and an int overflows int64 if there is no solution
            self.start_bqexp[key] = {"low": 1e-8, "start_upp": 2.0}
        for key in ["alpha"]:
            self.start_bqexp[key] = {
                "low": 1e-12,
                "upp": 1 - 1e-12,
                # roots can be far below the default xtol of 1e-5 of brentq_expanding
                "xtol": 1e-18,
            }

    def power(self, *args, **kwds):
        """
        Calculate the power of the test

        The base class has no power function, it is defined by the subclasses
        for the specific test.

        Parameters
        ----------
        *args
            Positional arguments of the power function of the subclass.
        **kwds
            Keyword arguments of the power function of the subclass.

        Returns
        -------
        power : float or ndarray
            Power of the test, see the ``power`` method of the subclass.

        Raises
        ------
        NotImplementedError
            Always for the base class.
        """
        raise NotImplementedError

    def _power_identity(self, *args, **kwds):
        power_ = kwds.pop("power")
        return self.power(*args, **kwds) - power_

    @_returns_python_scalars
    def solve_power(self, **kwds):
        """
        Solve for any one of the parameters of a t-test

        for t-test the keywords are:
            effect_size, nobs, alpha, power

        exactly one needs to be ``None``, all others need numeric values

        Parameters
        ----------
        **kwds
            The keyword arguments of the power function for the specific
            test, exactly one of which must be ``None``; the others must
            be given numeric values.

        Returns
        -------
        value : float
            The value of the parameter that was set to None in the call.
            The value solves the power equation given the remaining
            parameters.

        Notes
        -----
        This method attaches the following to the instance:

        cache_fit_res : list
            Cache of the result of the root finding procedure for the latest
            call to ``solve_power``, mainly for debugging purposes.
            The first element is the success indicator, one if successful.
            The remaining elements contain the return information of the up to
            three solvers that have been tried.

        If no solver finds a value that solves the power equation, for example
        because the equation has no solution, a ``ConvergenceWarning`` is
        issued and ``nan`` is returned.

        """
        # TODO: maybe use explicit kwds,
        #    nicer but requires inspect? and not generic across tests
        #    I'm duplicating this in the subclass to get informative docstring
        key = [k for k, v in kwds.items() if v is None]
        # print kwds, key
        if len(key) != 1:
            raise ValueError("need exactly one keyword that is None")
        key = key[0]

        if key == "power":
            del kwds["power"]
            return self.power(**kwds)

        if kwds["effect_size"] == 0:
            import warnings

            from statsmodels.tools.sm_exceptions import HypothesisTestWarning

            warnings.warn(
                "Warning: Effect size of 0 detected",
                HypothesisTestWarning,
                stacklevel=_stacklevel_outside_statsmodels(),
            )
            if key == "power":
                return kwds["alpha"]
            if key == "alpha":
                return kwds["power"]
            else:
                raise ValueError(
                    "Cannot detect an effect-size of 0. Try changing your effect-size."
                )

        # GH#9378 intercept impossible one-sided cases before root finding:
        # if the effect size points into the tail opposite to the
        # alternative, the attained power is smaller than alpha for any
        # sample size, so no solution exists unless the requested power is
        # also smaller than alpha.
        alternative = kwds.get("alternative")
        if key in ("nobs", "nobs1", "ratio") and alternative in (
            "larger",
            "smaller",
        ):
            effect_size = kwds["effect_size"]
            wrong_sign = (
                effect_size < 0
                if alternative == "larger"
                else effect_size > 0
            )
            if wrong_sign and kwds["power"] >= kwds["alpha"]:
                raise ValueError(
                    f"No solution exists for {key}: with alternative="
                    f"{alternative!r} the attained power is smaller than "
                    f"alpha for any {key} because effect_size is "
                    f"{'negative' if effect_size < 0 else 'positive'}. A "
                    "one-sided alternative requires an effect size with "
                    "matching sign: positive for 'larger', negative for "
                    "'smaller'."
                )

        self._counter = 0

        def func(x):
            kwds[key] = x
            fval = self._power_identity(**kwds)
            self._counter += 1
            # print self._counter,
            if self._counter > 500:
                raise RuntimeError("possible endless loop (500 NaNs)")
            if np.isnan(fval):
                return np.inf
            else:
                return fval

        # TODO: I'm using the following so I get a warning when start_ttp is not defined
        try:
            start_value = self.start_ttp[key]
        except KeyError:
            start_value = 0.9
            import warnings

            from statsmodels.tools.sm_exceptions import ValueWarning

            warnings.warn(
                f"Warning: using default start_value for {key}",
                ValueWarning,
                stacklevel=_stacklevel_outside_statsmodels(),
            )

        fit_kwds = self.start_bqexp[key]
        fit_res = []
        # print vars()
        # ensure ``val`` is bound for the warning below even if the first
        # solver raises before assigning it and no backup solver runs
        val = np.nan
        try:
            val, res = brentq_expanding(func, full_output=True, **fit_kwds)
            failed = False
            fit_res.append(res)
        except ValueError:
            failed = True
            fit_res.append(None)

        success = None
        if (not failed) and res.converged and np.abs(func(val)) < _POWER_ROOT_TOL:
            success = 1
        else:
            # try backup
            # TODO: check more cases to make this robust
            if not np.isnan(start_value):
                try:
                    val, infodict, ier, msg = optimize.fsolve(
                        func, start_value, full_output=True
                    )  # scalar
                except ValueError:
                    # fsolve left the range of valid arguments of the power
                    # function, for example alpha outside (0, 1)
                    ier = -1
                    fval = 1
                    fit_res.append([None])
                else:
                    # val = optimize.newton(func, start_value) # scalar
                    # fsolve returns an array with one element
                    val = val.item()
                    fval = infodict["fvec"]
                    fit_res.append(infodict)
            else:
                ier = -1
                fval = 1
                fit_res.append([None])

            if ier == 1 and np.abs(fval) < _POWER_ROOT_TOL:
                success = 1
            # print infodict
            elif key in ["alpha", "power", "effect_size"]:
                try:
                    val, r = optimize.brentq(
                        func, 1e-8, 1 - 1e-8, full_output=True
                    )  # scalar
                except ValueError:
                    # func has the same sign at both bounds, so the bracket
                    # contains no root, or an even number of them
                    success = 0
                    fit_res.append(None)
                else:
                    # brentq also "converges" to a jump of func, e.g. to the
                    # boundary where power returns nan (mapped to inf above),
                    # so require that val actually solves the power equation
                    solved = r.converged and np.abs(func(val)) < _POWER_ROOT_TOL
                    success = 1 if solved else 0
                    fit_res.append(r)
            else:
                success = 0

        if not success == 1:
            import warnings

            from statsmodels.tools.sm_exceptions import (
                ConvergenceWarning,
                convergence_doc,
            )

            # the root finder did not converge, so ``val`` is not a solution
            # (it is the last point the solver evaluated, e.g., a bracket
            # bound). Report it in the warning for diagnostics, but return
            # nan instead so it cannot masquerade as a valid answer.
            warnings.warn(
                convergence_doc
                + f"The last value evaluated by the root finder was {val}; "
                "returning nan instead. Solver details are stored in the "
                "``cache_fit_res`` attribute.",
                ConvergenceWarning,
                stacklevel=_stacklevel_outside_statsmodels(),
            )
            val = np.nan

        # attach fit_res, for reading only, should be needed only for debugging
        fit_res.insert(0, success)
        self.cache_fit_res = fit_res
        return val

    def plot_power(
        self,
        dep_var="nobs",
        nobs=None,
        effect_size=None,
        alpha=0.05,
        ax=None,
        title=None,
        plt_kwds=None,
        **kwds,
    ):
        """
        Plot power with number of observations or effect size on x-axis

        Parameters
        ----------
        dep_var : {'nobs', 'effect_size', 'es', 'effect size', 'alpha'}, optional
            This specifies which variable is used for the horizontal axis.
            If dep_var='nobs' (default), then one curve is created for each
            value of ``effect_size``. If dep_var='effect_size' or alpha, then
            one curve is created for each value of ``nobs``. 'es' and
            'effect size' are aliases of 'effect_size'.
        nobs : array_like, optional
            specifies the values of the number of observations in the plot
        effect_size : array_like, optional
            specifies the values of the effect_size in the plot
        alpha : float or array_like, optional
            The significance level (type I error) used in the power
            calculation. Can only be more than a scalar, if ``dep_var='alpha'``
        ax : AxesSubplot, optional
            If ax is None, than a matplotlib figure is created. If ax is a
            matplotlib axis instance, then it is reused, and the plot elements
            are created with it.
        title : str, optional
            Title for the axis. Use an empty string, ``''``, to avoid a
            title. If not given, the default title "Power of Test" is used.
        plt_kwds : dict, optional
            Not used yet.
        **kwds
            These remaining keyword arguments are used as arguments to the
            power function. Many power functions support ``alternative`` as
            a keyword argument, two-sample tests support ``ratio``.

        Returns
        -------
        Figure
            If `ax` is None, the created figure.  Otherwise the figure to which
            `ax` is connected.

        Notes
        -----
        This works only for classes where the ``power`` method has
        ``effect_size``, ``nobs`` and ``alpha`` as the first three arguments.
        If the second argument is ``nobs1``, then the number of observations
        in the plot are those for the first sample.
        ``FTestPower`` and ``FTestPowerF2`` have their own ``plot_power``.
        TODO: fix this for GofChisquarePower

        TODO: maybe add line variable, if we want more than nobs and effectsize
        """
        # if pwr_kwds is None:
        #    pwr_kwds = {}
        from statsmodels.graphics import utils
        from statsmodels.graphics.plottools import rainbow

        plt = _import_mpl()
        fig, ax = utils.create_mpl_ax(ax)

        colormap = plt.cm.Dark2  # pylint: disable-msg=E1101
        plt_alpha = 1  # 0.75
        lw = 2
        if dep_var == "nobs":
            colors = rainbow(len(effect_size))
            colors = [colormap(i) for i in np.linspace(0, 0.9, len(effect_size))]
            for ii, es in enumerate(effect_size):
                power = self.power(es, nobs, alpha, **kwds)
                ax.plot(
                    nobs,
                    power,
                    lw=lw,
                    alpha=plt_alpha,
                    color=colors[ii],
                    label=f"es={es:4.2F}",
                )
                xlabel = "Number of Observations"
        elif dep_var in ["effect size", "effect_size", "es"]:
            colors = rainbow(len(nobs))
            colors = [colormap(i) for i in np.linspace(0, 0.9, len(nobs))]
            for ii, n in enumerate(nobs):
                power = self.power(effect_size, n, alpha, **kwds)
                ax.plot(
                    effect_size,
                    power,
                    lw=lw,
                    alpha=plt_alpha,
                    color=colors[ii],
                    label=f"N={n:4.2F}",
                )
                xlabel = "Effect Size"
        elif dep_var == "alpha":
            # experimental nobs as defining separate lines
            colors = rainbow(len(nobs))

            for ii, n in enumerate(nobs):
                power = self.power(effect_size, n, alpha, **kwds)
                ax.plot(
                    alpha,
                    power,
                    lw=lw,
                    alpha=plt_alpha,
                    color=colors[ii],
                    label=f"N={n:4.2F}",
                )
                xlabel = "alpha"
        else:
            raise ValueError("depvar not implemented")

        if title is None:
            title = "Power of Test"
        ax.set_xlabel(xlabel)
        ax.set_title(title)
        ax.legend(loc="lower right")
        return fig


def _solve_alternative(alternative, effect_size, alpha):
    """
    Check the alternative argument of solve_power

    With ``effect_size=0`` and ``alpha=None`` the solution is the requested
    power for every alternative. An unknown string, which was ignored there, is
    deprecated.
    """
    options = ("two-sided", "larger", "smaller")
    if (
        isinstance(alternative, str)
        and alternative not in (*options, *_ALTERNATIVE_ALIASES)
        and alpha is None
        and effect_size == 0
    ):
        warnings.warn(
            f"alternative={alternative!r} is deprecated and will raise a ValueError "
            "in statsmodels 0.18. It is not used, because alpha equals the power "
            "at effect_size=0. Use 'two-sided', 'larger' or 'smaller'.",
            FutureWarning,
            stacklevel=_stacklevel_outside_statsmodels(),
        )
        return "two-sided"
    return string_like(
        alternative,
        "alternative",
        options=options,
        lower=False,
        deprecated=_ALTERNATIVE_ALIASES,
        removed_after="0.17",
    )


class TTestPower(Power):
    """Statistical Power calculations for one sample or paired sample t-test"""

    def power(self, effect_size, nobs, alpha, df=None, alternative="two-sided"):
        """
        Calculate the power of a t-test for one sample or paired samples

        .. versionchanged:: 0.16.0

           NumPy integer and boolean values are converted to double. With int8 and uint8
           sample sizes the square root was half precision and products overflowed,
           which gave a wrong power or nan.

           Complex ``effect_size``, ``nobs``, ``alpha`` and ``df`` with a nonzero
           imaginary part are deprecated and give a ``FutureWarning``. They will raise a
           ``TypeError`` after statsmodels 0.18 is released.

           pandas inputs are matched by label, see :ref:`labelled_inputs`. They used to
           be aligned partly by label and partly by position, which gave wrong powers
           for labels in another order and raised for a default index next to other
           labels. A Series next to a DataFrame is paired with its columns, as NumPy
           pairs a 1-d array with the last axis, and the result is a DataFrame. This
           used to raise for some of the arguments.

        Parameters
        ----------
        effect_size : float
            standardized effect size, mean divided by the standard deviation.
            effect size has to be positive.
        nobs : int or float
            sample size, number of observations.
        alpha : float or array_like in interval (0,1)
            significance level, e.g., 0.05, is the probability of a type I
            error, that is wrong rejections if the Null Hypothesis is true.
        df : int or float, optional
            degrees of freedom. By default this is None, and the df from the
            one sample or paired ttest is used, ``df = nobs1 - 1``
        alternative : {'two-sided', 'larger', 'smaller'}, optional
            extra argument to choose whether the power is calculated for a
            two-sided (default) or one sided test. The one-sided test can be
            either 'larger', 'smaller'.

            .. deprecated:: 0.15.0

               The alias ``"2s"`` of ``"two-sided"`` is deprecated and will be
               removed after statsmodels 0.17 is released.

        Returns
        -------
        power : float or ndarray
            Power of the test, e.g., 0.8, is one minus the probability of a
            type II error. Power is the probability that the test correctly
            rejects the Null Hypothesis if the Alternative Hypothesis is true.

        """
        match = _match_elementwise(
            effect_size,
            nobs,
            alpha,
            df,
            names=["effect_size", "nobs", "alpha", "df"],
            func="TTestPower.power",
            always=True,
        )
        effect_size, nobs, alpha, df = match.arrays
        if not np.all(np.greater(alpha, 0) & np.less(alpha, 1)):
            raise ValueError(f"alpha must be in the range (0, 1), got {alpha}")
        # for debugging
        # print 'calling ttest power with', (effect_size, nobs, alpha, df, alternative)
        res = ttest_power(effect_size, nobs, alpha, df=df, alternative=alternative)
        return _wrap_results(match, res)

    # method is only added to have explicit keywords and docstring
    def solve_power(
        self,
        effect_size=None,
        nobs=None,
        alpha=None,
        power=None,
        alternative="two-sided",
    ):
        """
        Solve for any one parameter of the power of a one sample t-test

        for the one sample t-test the keywords are:
            effect_size, nobs, alpha, power

        Exactly one needs to be ``None``, all others need numeric values.

        This test can also be used for a paired t-test, where effect size is
        defined in terms of the mean difference, and nobs is the number of
        pairs.

        Parameters
        ----------
        effect_size : None or float
            Standardized effect size, mean divided by the standard
            deviation.
        nobs : None or int or float
            sample size, number of observations.
        alpha : None or float in interval (0,1)
            significance level, e.g., 0.05, is the probability of a type I
            error, that is wrong rejections if the Null Hypothesis is true.
        power : None or float in interval (0,1)
            power of the test, e.g., 0.8, is one minus the probability of a
            type II error. Power is the probability that the test correctly
            rejects the Null Hypothesis if the Alternative Hypothesis is true.
        alternative : {'two-sided', 'larger', 'smaller'}, optional
            extra argument to choose whether the power is calculated for a
            two-sided (default) or one sided test. The one-sided test can be
            either 'larger', 'smaller'.

            .. deprecated:: 0.16.0

               An unknown string with ``effect_size=0`` and ``alpha=None``, where the
               argument is not used, is deprecated and will raise a ``ValueError`` in
               statsmodels 0.18.

            .. deprecated:: 0.15.0

               The alias ``"2s"`` of ``"two-sided"`` is deprecated and will be
               removed after statsmodels 0.17 is released.

        Returns
        -------
        value : float
            The value of the parameter that was set to None in the call. The
            value solves the power equation given the remaining parameters.

        Notes
        -----
        This method attaches the following to the instance:

        cache_fit_res : list
            Cache of the result of the root finding procedure for the latest
            call to ``solve_power``, mainly for debugging purposes.
            The first element is the success indicator, one if successful.
            The remaining elements contain the return information of the up to
            three solvers that have been tried.

        The function uses scipy.optimize for finding the value that satisfies
        the power equation. It first uses ``brentq`` with a prior search for
        bounds. If this fails to find a root, ``fsolve`` is used. If ``fsolve``
        also fails, then, for ``alpha``, ``power`` and ``effect_size``,
        ``brentq`` with fixed bounds is used. If these also fail to find a solution
        of the power equation, for example because it has no solution, a
        ``ConvergenceWarning`` is issued and ``nan`` is returned.

        .. versionchanged:: 0.16.0

           Complex ``effect_size``, ``nobs``, ``alpha`` and ``power`` with a nonzero
           imaginary part are deprecated and give a ``FutureWarning``. They will raise a
           ``TypeError`` after statsmodels 0.18 is released.
        """
        power = _check_complex(power, "power")
        # Validate `alternative` up front so an invalid value raises a clear
        # error instead of being swallowed by the root finder (GH#9378).
        # Otherwise e.g. ``alternative="one-sided"`` returns ``nan`` with a
        # confusing ``ConvergenceWarning``.
        alternative = _solve_alternative(alternative, effect_size, alpha)

        # for debugging
        # print 'calling ttest solve with', (effect_size, nobs, alpha, power, alternative)
        return super().solve_power(
            effect_size=effect_size,
            nobs=nobs,
            alpha=alpha,
            power=power,
            alternative=alternative,
        )


def _validate_ratio(ratio):
    """
    Check that ``ratio`` of ``TTestIndPower`` is non-negative and not NaN.

    Parameters
    ----------
    ratio : float or array_like
        Ratio of the number of observations in sample 2 relative to sample 1.

    Raises
    ------
    ValueError
        If any element of ``ratio`` is negative or NaN.
    """
    if not np.all(np.greater_equal(ratio, 0)):
        raise ValueError(f"ratio must be non-negative and not NaN, got {ratio}")


class TTestIndPower(Power):
    """
    Statistical Power calculations for t-test for two independent sample

    currently only uses pooled variance

    """

    def power(
        self, effect_size, nobs1, alpha, ratio=1, df=None, alternative="two-sided"
    ):
        """
        Calculate the power of a t-test for two independent sample

        .. versionchanged:: 0.16.0

           NumPy integer and boolean values are converted to double. With int8 and uint8
           sample sizes the square root was half precision and products overflowed,
           which gave a wrong power or nan.

           Complex ``effect_size``, ``nobs1``, ``alpha``, ``ratio`` and ``df`` with a
           nonzero imaginary part are deprecated and give a ``FutureWarning``. They will
           raise a ``TypeError`` after statsmodels 0.18 is released.

        Parameters
        ----------
        effect_size : float
            standardized effect size, difference between the two means divided
            by the standard deviation. `effect_size` has to be positive.
        nobs1 : int or float
            number of observations of sample 1. The number of observations of
            sample two is ratio times the size of sample 1,
            i.e., ``nobs2 = nobs1 * ratio``
        alpha : float in interval (0,1)
            significance level, e.g., 0.05, is the probability of a type I
            error, that is wrong rejections if the Null Hypothesis is true.
        ratio : float or array_like, optional
            ratio of the number of observations in sample 2 relative to
            sample 1. see description of nobs1. ``ratio`` must be
            non-negative and not NaN.
            ``ratio`` can be set to zero in order to get the power of the
            one sample t-test with ``nobs1`` observations, in which case the
            default degrees of freedom are ``df = nobs1 - 1``. This is a
            convention and not the limit of ``ratio`` going to zero: a ratio
            close to zero, e.g. ``1e-9``, means that sample 2 has almost no
            observations and the power is close to alpha, while ``ratio=0``
            returns the one sample power.
        df : int or float, optional
            degrees of freedom. By default this is None, and the df from the
            ttest with pooled variance is used, ``df = (nobs1 - 1 + nobs2 - 1)``
            or ``df = nobs1 - 1`` if ``ratio=0``.
        alternative : {'two-sided', 'larger', 'smaller'}, optional
            extra argument to choose whether the power is calculated for a
            two-sided (default) or one sided test. The one-sided test can be
            either 'larger', 'smaller'.

            .. deprecated:: 0.15.0

               The alias ``"2s"`` of ``"two-sided"`` is deprecated and will be
               removed after statsmodels 0.17 is released.

        Returns
        -------
        power : float or ndarray
            Power of the test, e.g., 0.8, is one minus the probability of a
            type II error. Power is the probability that the test correctly
            rejects the Null Hypothesis if the Alternative Hypothesis is true.
            The result is a float for scalar arguments and an array if
            ``ratio`` or another argument is array_like.

        Raises
        ------
        ValueError
            If any element of ``ratio`` is negative or NaN.

        Notes
        -----
        If ``ratio`` is an array_like, then the one sample convention for
        ``ratio=0`` is applied to the elements that are zero.

        .. versionchanged:: 0.16.0

           ``ratio=0`` returns the power of the one sample t-test, it used to
           raise a ``ZeroDivisionError`` or to return alpha with a
           ``RuntimeWarning``. A negative or NaN ``ratio`` raises a
           ``ValueError``.

           pandas inputs are matched by label, see :ref:`labelled_inputs`. They used to
           be aligned partly by label and partly by position, which gave wrong powers
           for labels in another order and raised for a default index next to other
           labels. A Series next to a DataFrame is paired with its columns, as NumPy
           pairs a 1-d array with the last axis, and the result is a DataFrame. This
           used to raise for some of the arguments.

        """
        match = _match_elementwise(
            effect_size,
            nobs1,
            alpha,
            ratio,
            df,
            names=["effect_size", "nobs1", "alpha", "ratio", "df"],
            func="TTestIndPower.power",
            always=True,
        )
        effect_size, nobs1, alpha, ratio, df = match.arrays
        ratio = _check_complex(ratio, "ratio")

        # negative ratios have no sample-size interpretation and used to
        # crash with a bare ZeroDivisionError or return nan
        _validate_ratio(ratio)
        if isinstance(ratio, (list, tuple)):
            ratio = np.asarray(ratio, dtype=float)
        # nobs2 and df of NumPy integer nobs1 overflow; pandas input keeps its
        # type, so that the power has its index
        nobs1 = PandasWrapper(nobs1).wrap(
            array_like(
                nobs1, "nobs1", dtype=np.floating, mindim=0, allow_complex=False
            )
        )

        is_one_sample = np.equal(ratio, 0)
        if np.any(is_one_sample):
            # ratio == 0 is the convention for the one-sample t-test with nobs1
            # observations (see the docstring), applied elementwise. It is not
            # the limit of ratio -> 0, where nobs2 -> 0 and the power -> alpha.
            # asarray, so that division by zero gives inf instead of an
            # exception for Python scalars
            nobs2 = np.asarray(nobs1 * ratio, dtype=float)
            with np.errstate(divide="ignore"):
                nobs = np.where(
                    is_one_sample, nobs1, 1.0 / (1.0 / nobs1 + 1.0 / nobs2)
                )
            if df is None:
                df = np.where(is_one_sample, nobs1 - 1, nobs1 - 1 + nobs2 - 1)
            res = ttest_power(effect_size, nobs, alpha, df=df, alternative=alternative)
            # return a scalar for scalar input
            res = res[()] if isinstance(res, np.ndarray) else res
            return _wrap_results(match, res)

        nobs2 = nobs1 * ratio
        # pooled variance
        if df is None:
            df = nobs1 - 1 + nobs2 - 1

        nobs = 1.0 / (1.0 / nobs1 + 1.0 / nobs2)
        # print 'calling ttest power with', (effect_size, nobs, alpha, df, alternative)
        res = ttest_power(effect_size, nobs, alpha, df=df, alternative=alternative)
        return _wrap_results(match, res)

    # method is only added to have explicit keywords and docstring
    def solve_power(
        self,
        effect_size=None,
        nobs1=None,
        alpha=None,
        power=None,
        ratio=1.0,
        alternative="two-sided",
    ):
        """
        Solve for any one parameter of the power of a two sample t-test

        for t-test the keywords are:
            effect_size, nobs1, alpha, power, ratio

        exactly one needs to be ``None``, all others need numeric values

        Parameters
        ----------
        effect_size : None or float
            standardized effect size, difference between the two means divided
            by the standard deviation. `effect_size` has to be positive.
        nobs1 : None or int or float
            number of observations of sample 1. The number of observations of
            sample two is ratio times the size of sample 1,
            i.e., ``nobs2 = nobs1 * ratio``
        alpha : None or float in interval (0,1)
            significance level, e.g., 0.05, is the probability of a type I
            error, that is wrong rejections if the Null Hypothesis is true.
        power : None or float in interval (0,1)
            power of the test, e.g., 0.8, is one minus the probability of a
            type II error. Power is the probability that the test correctly
            rejects the Null Hypothesis if the Alternative Hypothesis is true.
        ratio : None or float, optional
            ratio of the number of observations in sample 2 relative to
            sample 1. see description of nobs1. ``ratio`` must be
            non-negative and not NaN.
            ``ratio`` can be set to zero in order to get the power of the
            one sample t-test with ``nobs1`` observations (``df = nobs1 - 1``).
            This is a convention and not the limit of ``ratio`` going to
            zero: a ratio close to zero, e.g. ``1e-9``, means that sample 2
            has almost no observations and the power is close to alpha.
            The default for ratio is 1; to solve for ratio given the other
            arguments it has to be explicitly set to None.
        alternative : {'two-sided', 'larger', 'smaller'}, optional
            extra argument to choose whether the power is calculated for a
            two-sided (default) or one sided test. The one-sided test can be
            either 'larger', 'smaller'.

            .. deprecated:: 0.16.0

               An unknown string with ``effect_size=0`` and ``alpha=None``, where the
               argument is not used, is deprecated and will raise a ``ValueError`` in
               statsmodels 0.18.

            .. deprecated:: 0.15.0

               The alias ``"2s"`` of ``"two-sided"`` is deprecated and will be
               removed after statsmodels 0.17 is released.

        Returns
        -------
        value : float
            The value of the parameter that was set to None in the call. The
            value solves the power equation given the remaining parameters.

        Raises
        ------
        ValueError
            If ``ratio`` is negative or NaN.

        Notes
        -----
        The function uses scipy.optimize for finding the value that satisfies
        the power equation. It first uses ``brentq`` with a prior search for
        bounds. If this fails to find a root, ``fsolve`` is used. If ``fsolve``
        also fails, then, for ``alpha``, ``power`` and ``effect_size``,
        ``brentq`` with fixed bounds is used. If these also fail to find a solution
        of the power equation, for example because it has no solution, a
        ``ConvergenceWarning`` is issued and ``nan`` is returned.

        .. versionchanged:: 0.16.0

           ``ratio=0`` solves the power equation of the one sample t-test, it
           used to raise a ``ZeroDivisionError`` or to give wrong results. A
           negative or NaN ``ratio`` raises a ``ValueError``, it used to
           return nan with a ``ConvergenceWarning``.

           Complex ``effect_size``, ``nobs1``, ``alpha``, ``power`` and ``ratio`` with a
           nonzero imaginary part are deprecated and give a ``FutureWarning``. They will
           raise a ``TypeError`` after statsmodels 0.18 is released.

        """
        power = _check_complex(power, "power")
        if ratio is not None:
            # validate before the root finding, which swallows ValueError and
            # returns nan with a ConvergenceWarning instead
            _validate_ratio(ratio)
        # Validate `alternative` up front so an invalid value raises a clear
        # error instead of being swallowed by the root finder (GH#9378).
        alternative = _solve_alternative(alternative, effect_size, alpha)

        return super().solve_power(
            effect_size=effect_size,
            nobs1=nobs1,
            alpha=alpha,
            power=power,
            ratio=ratio,
            alternative=alternative,
        )


class NormalIndPower(Power):
    """
    Statistical Power calculations for z-test for two independent samples

    currently only uses pooled variance

    Parameters
    ----------
    ddof : int, optional
        Degrees of freedom correction for the standard deviation used in
        computing the effective sample size. Used, e.g., for a correlation
        coefficient where ddof=3.
    **kwds
        Additional keyword arguments passed to the ``Power`` base class.

    """

    def __init__(self, ddof=0, **kwds):
        self.ddof = ddof
        super().__init__(**kwds)

    def power(self, effect_size, nobs1, alpha, ratio=1, alternative="two-sided"):
        """
        Calculate the power of a z-test for two independent sample

        .. versionchanged:: 0.16.0

           NumPy integer and boolean values are converted to double. With int8 sample
           sizes the square root was half precision and products overflowed, which gave
           a wrong power or nan.

           Complex ``effect_size``, ``nobs1``, ``alpha`` and ``ratio`` with a nonzero
           imaginary part are deprecated and give a ``FutureWarning``. They will raise a
           ``TypeError`` after statsmodels 0.18 is released.

        Parameters
        ----------
        effect_size : float
            standardized effect size, difference between the two means divided
            by the standard deviation. effect size has to be positive.
        nobs1 : int or float
            number of observations of sample 1. The number of observations of
            sample two is ratio times the size of sample 1,
            i.e., ``nobs2 = nobs1 * ratio``
            ``ratio`` can be set to zero in order to get the power for a
            one sample test.
        alpha : float or array_like in interval (0,1)
            significance level, e.g., 0.05, is the probability of a type I
            error, that is wrong rejections if the Null Hypothesis is true.

            .. deprecated:: 0.16.0

               nan elements of an array `alpha` next to other elements are
               deprecated and will raise a ``ValueError`` in statsmodels 0.18.
               Until then their power is nan.
        ratio : float or array_like, optional
            ratio of the number of observations in sample 2 relative to
            sample 1. see description of nobs1. ``ratio`` must be
            non-negative and not NaN. If ``ratio`` is an array, the one
            sample test of ``ratio=0`` is used for the elements that are
            zero.

            .. versionchanged:: 0.16.0

               A negative or NaN ``ratio`` raises a ``ValueError``, it used
               to return the power of the one sample test. An array
               ``ratio`` is accepted, it used to raise a ``ValueError``.
        alternative : {'two-sided', 'larger', 'smaller'}, optional
            extra argument to choose whether the power is calculated for a
            two-sided (default) or one sided test. The one-sided test can be
            either 'larger', 'smaller'.

            .. deprecated:: 0.15.0

               The alias ``"2s"`` of ``"two-sided"`` is deprecated and will be
               removed after statsmodels 0.17 is released.

        Returns
        -------
        power : float or ndarray
            Power of the test, e.g., 0.8, is one minus the probability of a
            type II error. Power is the probability that the test correctly
            rejects the Null Hypothesis if the Alternative Hypothesis is true.

        Raises
        ------
        ValueError
            If ``ratio`` is negative or NaN.
        """
        match = _match_elementwise(
            effect_size,
            nobs1,
            alpha,
            ratio,
            names=["effect_size", "nobs1", "alpha", "ratio"],
            func="NormalIndPower.power",
        )
        effect_size, nobs1, alpha, ratio = match.arrays
        ratio = _check_complex(ratio, "ratio")
        # a negative or NaN ratio used to fall into the one sample case below
        _validate_ratio(ratio)
        # nobs2 of NumPy integer nobs1 overflows
        nobs1 = array_like(
            nobs1, "nobs1", dtype=np.floating, mindim=0, allow_complex=False
        )

        ddof = self.ddof  # for correlation, ddof=3

        # get effective nobs, factor for std of test statistic
        if np.ndim(ratio) > 0:
            # ratio=0 is the one sample test, as for a scalar, elementwise
            ratio = np.asarray(ratio, dtype=float)
            nobs2 = nobs1 * ratio
            with np.errstate(divide="ignore"):
                # the elements with ratio=0 are replaced below
                nobs_two = 1.0 / (1.0 / (nobs1 - ddof) + 1.0 / (nobs2 - ddof))
            nobs = np.where(ratio > 0, nobs_two, nobs1 - ddof)
        elif ratio > 0:
            nobs2 = nobs1 * ratio
            # equivalent to nobs = n1*n2/(n1+n2)=n1*ratio/(1+ratio)
            nobs = 1.0 / (1.0 / (nobs1 - ddof) + 1.0 / (nobs2 - ddof))
        else:
            nobs = nobs1 - ddof
        # the inputs are paired already, so that normal_power does not pair
        # them again or warn
        with _inputs_paired(not match.matched):
            res = normal_power(effect_size, nobs, alpha, alternative=alternative)
        return _wrap_results(match, res)

    # method is only added to have explicit keywords and docstring
    def solve_power(
        self,
        effect_size=None,
        nobs1=None,
        alpha=None,
        power=None,
        ratio=1.0,
        alternative="two-sided",
    ):
        """
        Solve for any one parameter of the power of a two sample z-test

        for z-test the keywords are:
            effect_size, nobs1, alpha, power, ratio

        exactly one needs to be ``None``, all others need numeric values

        Parameters
        ----------
        effect_size : None or float
            standardized effect size, difference between the two means divided
            by the standard deviation.
            If ratio=0, then this is the standardized mean in the one sample
            test.
        nobs1 : None or int or float
            number of observations of sample 1. The number of observations of
            sample two is ratio times the size of sample 1,
            i.e., ``nobs2 = nobs1 * ratio``
            ``ratio`` can be set to zero in order to get the power for a
            one sample test.
        alpha : None or float in interval (0,1)
            significance level, e.g., 0.05, is the probability of a type I
            error, that is wrong rejections if the Null Hypothesis is true.
        power : None or float in interval (0,1)
            power of the test, e.g., 0.8, is one minus the probability of a
            type II error. Power is the probability that the test correctly
            rejects the Null Hypothesis if the Alternative Hypothesis is true.
        ratio : None or float, optional
            ratio of the number of observations in sample 2 relative to
            sample 1. see description of nobs1. ``ratio`` must be
            non-negative and not NaN.
            The default for ratio is 1; to solve for ratio given the other
            arguments it has to be explicitly set to None.
        alternative : {'two-sided', 'larger', 'smaller'}, optional
            extra argument to choose whether the power is calculated for a
            two-sided (default) or one sided test. The one-sided test can be
            either 'larger', 'smaller'.

            .. deprecated:: 0.16.0

               An unknown string with ``effect_size=0`` and ``alpha=None``, where the
               argument is not used, is deprecated and will raise a ``ValueError`` in
               statsmodels 0.18.

            .. deprecated:: 0.15.0

               The alias ``"2s"`` of ``"two-sided"`` is deprecated and will be
               removed after statsmodels 0.17 is released.

        Returns
        -------
        value : float
            The value of the parameter that was set to None in the call. The
            value solves the power equation given the remaining parameters.

        Raises
        ------
        ValueError
            If ``ratio`` is negative or NaN, or ``alternative`` is not one of
            the options.

        Notes
        -----
        The function uses scipy.optimize for finding the value that satisfies
        the power equation. It first uses ``brentq`` with a prior search for
        bounds. If this fails to find a root, ``fsolve`` is used. If ``fsolve``
        also fails, then, for ``alpha``, ``power`` and ``effect_size``,
        ``brentq`` with fixed bounds is used. If these also fail to find a solution
        of the power equation, for example because it has no solution, a
        ``ConvergenceWarning`` is issued and ``nan`` is returned.

        .. versionchanged:: 0.16.0

           A negative or NaN ``ratio`` and an invalid ``alternative`` raise a
           ``ValueError``. The root finding used to swallow the error and
           return nan with a ``ConvergenceWarning``, or the power of the one
           sample test was used for a negative ``ratio``.

           Complex ``effect_size``, ``nobs1``, ``alpha``, ``power`` and ``ratio`` with a
           nonzero imaginary part are deprecated and give a ``FutureWarning``. They will
           raise a ``TypeError`` after statsmodels 0.18 is released.
        """
        power = _check_complex(power, "power")
        if ratio is not None:
            # validate before the root finding, which swallows ValueError and
            # returns nan with a ConvergenceWarning instead
            _validate_ratio(ratio)
        alternative = _solve_alternative(alternative, effect_size, alpha)
        return super().solve_power(
            effect_size=effect_size,
            nobs1=nobs1,
            alpha=alpha,
            power=power,
            ratio=ratio,
            alternative=alternative,
        )


class _FTestNobsPower(Power):
    """
    Power of a F-test as function of nobs, only used for ``plot_power``

    Parameters
    ----------
    power_func : callable
        Function with arguments ``effect_size``, ``df_constraints``,
        ``df_resid``, ``alpha`` and ``ncc``.
    df_name : str
        Name of the keyword for ``df_constraints``, used in the error message.
    """

    def __init__(self, power_func, df_name):
        super().__init__()
        self._power_func = power_func
        self._df_name = df_name

    def power(self, effect_size, nobs, alpha, df_constraints, ncc=1):
        """Power with ``nobs = df_resid + df_constraints + ncc``"""
        df_resid = nobs - df_constraints - ncc
        return self._power_func(effect_size, df_constraints, df_resid, alpha, ncc)

    def plot_power(self, *, nobs, df_constraints, ncc, **kwds):
        """Validate nobs, df_constraints and ncc and plot the power"""
        nobs = array_like(nobs, "nobs", ndim=1)
        df_constraints = float_like(df_constraints, self._df_name)
        ncc = float_like(ncc, "ncc")
        if not (np.isfinite(df_constraints) and df_constraints > 0):
            raise ValueError(
                f"{self._df_name} must be positive and finite, got {df_constraints}"
            )
        if not np.isfinite(ncc):
            raise ValueError(f"ncc must be finite, got {ncc}")
        if not np.all(np.isfinite(nobs) & (nobs > df_constraints + ncc)):
            raise ValueError(
                f"nobs must be finite and larger than {self._df_name} + ncc, "
                f"{df_constraints + ncc:g}"
            )
        return super().plot_power(
            nobs=nobs, df_constraints=df_constraints, ncc=ncc, **kwds
        )


class FTestPower(Power):
    """
    Statistical Power calculations for generic F-test of a constraint

    This class is not recommended, use `FTestPowerF2` with corrected interface.

    This is based on Cohen's f as effect size measure.

    Warning: Methods in this class have the names df_num and df_denom reversed.

    See Also
    --------
    FTestPowerF2 :
        Class with Cohen's f-squared as effect size, corrected keyword names.

    Examples
    --------
    Sample size and power for multiple regression base on R-squared

    Compute effect size from R-squared

    >>> import numpy as np
    >>> from statsmodels.stats.power import FTestPower
    >>> r2 = 0.1
    >>> f2 = r2 / (1 - r2)
    >>> f = np.sqrt(f2)
    >>> r2, f2, f
    (0.1, 0.1111, np.float64(0.3333))

    Find sample size by solving for denominator df, wrongly named ``df_num``

    >>> df1 = 1  # number of constraints in hypothesis test
    >>> df2 = FTestPower().solve_power(effect_size=f, alpha=0.1, power=0.9,
    ...                                df_denom=df1)
    >>> ncc = 1  # default
    >>> nobs = df2 + df1 + ncc
    >>> df2, nobs
    (76.4647, 78.4647)

    verify power at df2

    >>> FTestPower().power(effect_size=f, alpha=0.1, df_denom=df1, df_num=df2)
    0.9000

    """

    def power(self, effect_size, df_num, df_denom, alpha, ncc=1):
        """
        Calculate the power of a F-test

        The effect size is Cohen's ``f``, square root of ``f2``.

        The sample size is given by ``nobs = df_denom + df_num + ncc``

        Warning: The meaning of df_num and df_denom is reversed.

        Parameters
        ----------
        effect_size : float
            Standardized effect size. The effect size is here Cohen's ``f``,
            square root of ``f2``.
        df_num : int or float
            Warning incorrect name
            denominator degrees of freedom,
            This corresponds to the number of constraints in Wald tests.
        df_denom : int or float
            Warning incorrect name
            numerator degrees of freedom.
            This corresponds to the df_resid in Wald tests.

            .. deprecated:: 0.16.0

               An array `df_num` or `df_denom` in which only some elements are not
               positive is deprecated and will raise a ``ValueError`` in statsmodels
               0.18. Until then the power of these elements is nan.
        alpha : float or array_like in interval (0,1)
            significance level, e.g., 0.05, is the probability of a type I
            error, that is wrong rejections if the Null Hypothesis is true.

            .. deprecated:: 0.16.0

               nan elements of an array `alpha` next to other elements are
               deprecated and will raise a ``ValueError`` in statsmodels 0.18.
               Until then their power is nan.
        ncc : int, optional
            degrees of freedom correction for non-centrality parameter.
            see Notes

        Returns
        -------
        power : float or ndarray
            Power of the test, e.g., 0.8, is one minus the probability of a
            type II error. Power is the probability that the test correctly
            rejects the Null Hypothesis if the Alternative Hypothesis is true.

        Notes
        -----

        sample size is given implicitly by df_num

        set ncc=0 to match t-test, or f-test in LikelihoodModelResults.
        ncc=1 matches the non-centrality parameter of Cohen (1988)

        ftest_power with ncc=0 should also be correct for f_test in regression
        models, with df_num and d_denom as defined there. (not verified yet)

        .. versionchanged:: 0.16.0

           Complex ``effect_size``, ``df_num``, ``df_denom``, ``alpha`` and ``ncc`` with
           a nonzero imaginary part are deprecated and give a ``FutureWarning``. They
           will raise a ``TypeError`` after statsmodels 0.18 is released.

           pandas inputs are matched by label, see :ref:`labelled_inputs`. They used to
           be aligned partly by label and partly by position, which gave wrong powers
           for labels in another order and raised for a default index next to other
           labels. A Series next to a DataFrame is paired with its columns, as NumPy
           pairs a 1-d array with the last axis, and the result is a DataFrame. This
           used to raise for some of the arguments.
        """
        match = _match_elementwise(
            effect_size,
            df_num,
            df_denom,
            alpha,
            ncc,
            names=["effect_size", "df_num", "df_denom", "alpha", "ncc"],
            func="FTestPower.power",
            always=True,
        )
        effect_size, df_num, df_denom, alpha, ncc = match.arrays
        df_num = _check_complex(df_num, "df_num")
        df_denom = _check_complex(df_denom, "df_denom")
        _check_df(df_num, df_denom)

        pow_ = ftest_power(effect_size, df_num, df_denom, alpha, ncc=ncc)
        # print effect_size, df_num, df_denom, alpha, pow_
        return _wrap_results(match, pow_)

    # method is only added to have explicit keywords and docstring
    def solve_power(
        self,
        effect_size=None,
        df_num=None,
        df_denom=None,
        alpha=None,
        power=None,
        ncc=1,
        **kwargs,
    ):
        """
        Solve for any one parameter of the power of a F-test

        for the one sample F-test the keywords are:
            effect_size, df_num, df_denom, alpha, power

        Exactly one needs to be ``None``, all others need numeric values.

        The effect size is Cohen's ``f``, square root of ``f2``.

        The sample size is given by ``nobs = df_denom + df_num + ncc``.

        Warning: The meaning of df_num and df_denom is reversed.

        Parameters
        ----------
        effect_size : None or float
            Standardized effect size. The effect size is here Cohen's ``f``,
            square root of ``f2``.
        df_num : None or int or float
            Warning incorrect name
            denominator degrees of freedom,
            This corresponds to the number of constraints in Wald tests.
            Sample size is given by ``nobs = df_denom + df_num + ncc``
        df_denom : None or int or float
            Warning incorrect name
            numerator degrees of freedom.
            This corresponds to the df_resid in Wald tests.
        alpha : None or float in interval (0,1)
            significance level, e.g., 0.05, is the probability of a type I
            error, that is wrong rejections if the Null Hypothesis is true.
        power : None or float in interval (0,1)
            power of the test, e.g., 0.8, is one minus the probability of a
            type II error. Power is the probability that the test correctly
            rejects the Null Hypothesis if the Alternative Hypothesis is true.
        ncc : int, optional
            degrees of freedom correction for non-centrality parameter.
            see Notes
        **kwargs
            ``kwargs`` are not used and included for backwards compatibility.
            If ``nobs`` is used as keyword, then a warning is issued. All
            other keywords in ``kwargs`` raise a ValueError.

        Returns
        -------
        value : float
            The value of the parameter that was set to None in the call. The
            value solves the power equation given the remaining parameters.


        Notes
        -----
        The method uses scipy.optimize for finding the value that satisfies
        the power equation. It first uses ``brentq`` with a prior search for
        bounds. If this fails to find a root, ``fsolve`` is used. If ``fsolve``
        also fails, then, for ``alpha``, ``power`` and ``effect_size``,
        ``brentq`` with fixed bounds is used. If these also fail to find a solution
        of the power equation, for example because it has no solution, a
        ``ConvergenceWarning`` is issued and ``nan`` is returned.

        .. versionchanged:: 0.16.0

           Complex ``effect_size``, ``df_num``, ``df_denom``, ``alpha``, ``power`` and
           ``ncc`` with a nonzero imaginary part are deprecated and give a
           ``FutureWarning``. They will raise a ``TypeError`` after statsmodels 0.18 is
           released.
        """
        power = _check_complex(power, "power")
        if kwargs:
            if "nobs" in kwargs:
                warnings.warn(
                    "nobs is not used", stacklevel=_stacklevel_outside_statsmodels()
                )
            else:
                raise ValueError(f"incorrect keyword(s) {kwargs}")
        return super().solve_power(
            effect_size=effect_size,
            df_num=df_num,
            df_denom=df_denom,
            alpha=alpha,
            power=power,
            ncc=ncc,
        )

    def plot_power(
        self,
        dep_var="nobs",
        nobs=None,
        effect_size=None,
        alpha=0.05,
        ax=None,
        title=None,
        plt_kwds=None,
        *,
        df_denom,
        ncc=1,
    ):
        """
        Plot power with number of observations or effect size on x-axis

        .. versionadded:: 0.16.0

        Parameters
        ----------
        dep_var : {'nobs', 'effect_size', 'es', 'effect size', 'alpha'}, optional
            This specifies which variable is used for the horizontal axis.
            If dep_var='nobs' (default), then one curve is created for each
            value of ``effect_size``. If dep_var='effect_size' or alpha, then
            one curve is created for each value of ``nobs``. 'es' and
            'effect size' are aliases of 'effect_size'.
        nobs : array_like
            Specifies the values of the number of observations in the plot.
            All values must be larger than ``df_denom + ncc``.
        effect_size : array_like
            Specifies the values of the effect size in the plot. The effect
            size is here Cohen's ``f``.
        alpha : float or array_like, optional
            The significance level (type I error) used in the power
            calculation. Can only be more than a scalar, if ``dep_var='alpha'``.
        ax : AxesSubplot, optional
            If ax is None, then a matplotlib figure is created. If ax is a
            matplotlib axis instance, then it is reused, and the plot elements
            are created with it.
        title : str, optional
            Title for the axis. Use an empty string, ``''``, to avoid a
            title. If not given, the default title "Power of Test" is used.
        plt_kwds : dict, optional
            Not used yet.
        df_denom : int or float
            Number of constraints in the hypothesis test. This is the
            numerator degrees of freedom, the names are reversed in this class.
        ncc : int, optional
            Degrees of freedom correction for non-centrality parameter, see
            the Notes of ``power``.

        Returns
        -------
        Figure
            If `ax` is None, the created figure.  Otherwise the figure to which
            `ax` is connected.

        Notes
        -----
        The degrees of freedom of the residuals are computed from ``nobs``
        using ``nobs = df_num + df_denom + ncc``.
        """

        def _power(effect_size, df_constraints, df_resid, alpha, ncc):
            # df_num and df_denom are reversed in this class
            return self.power(effect_size, df_resid, df_constraints, alpha, ncc)

        nobs_power = _FTestNobsPower(_power, "df_denom")
        return nobs_power.plot_power(
            dep_var=dep_var,
            nobs=nobs,
            effect_size=effect_size,
            alpha=alpha,
            ax=ax,
            title=title,
            plt_kwds=plt_kwds,
            df_constraints=df_denom,
            ncc=ncc,
        )


class FTestPowerF2(Power):
    """
    Statistical Power calculations for generic F-test of a constraint

    This is based on Cohen's f^2 as effect size measure.

    Examples
    --------
    Sample size and power for multiple regression base on R-squared

    Compute effect size from R-squared

    >>> import numpy as np
    >>> from statsmodels.stats.power import FTestPowerF2
    >>> r2 = 0.1
    >>> f2 = r2 / (1 - r2)
    >>> f = np.sqrt(f2)
    >>> r2, f2, f
    (0.1, 0.1111, np.float64(0.3333))

    Find sample size by solving for denominator degrees of freedom.

    >>> df1 = 1  # number of constraints in hypothesis test
    >>> df2 = FTestPowerF2().solve_power(effect_size=f2, alpha=0.1, power=0.9,
    ...                                  df_num=df1)
    >>> ncc = 1  # default
    >>> nobs = df2 + df1 + ncc
    >>> df2, nobs
    (76.4647, 78.4647)

    verify power at df2

    >>> FTestPowerF2().power(effect_size=f2, alpha=0.1, df_num=df1, df_denom=df2)
    0.9000

    """

    def power(self, effect_size, df_num, df_denom, alpha, ncc=1):
        """
        Calculate the power of a F-test

        The effect size is Cohen's ``f^2``.

        The sample size is given by ``nobs = df_denom + df_num + ncc``

        Parameters
        ----------
        effect_size : float
            The effect size is here Cohen's ``f2``. This is equal to
            the noncentrality of an F-test divided by nobs.
        df_num : int or float
            Numerator degrees of freedom,
            This corresponds to the number of constraints in Wald tests.
        df_denom : int or float
            Denominator degrees of freedom.
            This corresponds to the df_resid in Wald tests.

            .. deprecated:: 0.16.0

               An array `df_num` or `df_denom` in which only some elements are not
               positive is deprecated and will raise a ``ValueError`` in statsmodels
               0.18. Until then the power of these elements is nan.
        alpha : float or array_like in interval (0,1)
            Significance level, e.g., 0.05, is the probability of a type I
            error, that is wrong rejections if the Null Hypothesis is true.

            .. deprecated:: 0.16.0

               nan elements of an array `alpha` next to other elements are
               deprecated and will raise a ``ValueError`` in statsmodels 0.18.
               Until then their power is nan.
        ncc : int, optional
            Degrees of freedom correction for non-centrality parameter.
            see Notes

        Returns
        -------
        power : float or ndarray
            Power of the test, e.g., 0.8, is one minus the probability of a
            type II error. Power is the probability that the test correctly
            rejects the Null Hypothesis if the Alternative Hypothesis is true.

        Notes
        -----
        The sample size is given implicitly by df_denom

        set ncc=0 to match t-test, or f-test in LikelihoodModelResults.
        ncc=1 matches the non-centrality parameter of Cohen (1988)

        ftest_power with ncc=0 should also be correct for f_test in regression
        models, with df_num and d_denom as defined there. (not verified yet)

        .. versionchanged:: 0.16.0

           Complex ``effect_size``, ``df_num``, ``df_denom``, ``alpha`` and ``ncc`` with
           a nonzero imaginary part are deprecated and give a ``FutureWarning``. They
           will raise a ``TypeError`` after statsmodels 0.18 is released.

           pandas inputs are matched by label, see :ref:`labelled_inputs`. They used to
           be aligned partly by label and partly by position, which gave wrong powers
           for labels in another order and raised for a default index next to other
           labels. A Series next to a DataFrame is paired with its columns, as NumPy
           pairs a 1-d array with the last axis, and the result is a DataFrame. This
           used to raise for some of the arguments.
        """
        match = _match_elementwise(
            effect_size,
            df_num,
            df_denom,
            alpha,
            ncc,
            names=["effect_size", "df_num", "df_denom", "alpha", "ncc"],
            func="FTestPowerF2.power",
            always=True,
        )
        effect_size, df_num, df_denom, alpha, ncc = match.arrays
        _check_df(df_num, df_denom)

        pow_ = ftest_power_f2(effect_size, df_num, df_denom, alpha, ncc=ncc)
        return _wrap_results(match, pow_)

    # method is only added to have explicit keywords and docstring
    def solve_power(
        self,
        effect_size=None,
        df_num=None,
        df_denom=None,
        alpha=None,
        power=None,
        ncc=1,
    ):
        """
        Solve for any one parameter of the power of a F-test

        for the one sample F-test the keywords are:
            effect_size, df_num, df_denom, alpha, power

        Exactly one needs to be ``None``, all others need numeric values.

        The effect size is Cohen's ``f2``.

        The sample size is given by ``nobs = df_denom + df_num + ncc``, and
        can be found by solving for df_denom.

        Parameters
        ----------
        effect_size : None or float
            The effect size is here Cohen's ``f2``. This is equal to
            the noncentrality of an F-test divided by nobs.
        df_num : None or int or float
            Numerator degrees of freedom,
            This corresponds to the number of constraints in Wald tests.
        df_denom : None or int or float
            Denominator degrees of freedom.
            This corresponds to the df_resid in Wald tests.
        alpha : None or float in interval (0,1)
            significance level, e.g., 0.05, is the probability of a type I
            error, that is wrong rejections if the Null Hypothesis is true.
        power : None or float in interval (0,1)
            power of the test, e.g., 0.8, is one minus the probability of a
            type II error. Power is the probability that the test correctly
            rejects the Null Hypothesis if the Alternative Hypothesis is true.
        ncc : int, optional
            degrees of freedom correction for non-centrality parameter.
            see Notes

        Returns
        -------
        value : float
            The value of the parameter that was set to None in the call. The
            value solves the power equation given the remaining parameters.


        Notes
        -----
        The function uses scipy.optimize for finding the value that satisfies
        the power equation. It first uses ``brentq`` with a prior search for
        bounds. If this fails to find a root, ``fsolve`` is used. If ``fsolve``
        also fails, then, for ``alpha``, ``power`` and ``effect_size``,
        ``brentq`` with fixed bounds is used. If these also fail to find a solution
        of the power equation, for example because it has no solution, a
        ``ConvergenceWarning`` is issued and ``nan`` is returned.

        .. versionchanged:: 0.16.0

           Complex ``effect_size``, ``df_num``, ``df_denom``, ``alpha``, ``power`` and
           ``ncc`` with a nonzero imaginary part are deprecated and give a
           ``FutureWarning``. They will raise a ``TypeError`` after statsmodels 0.18 is
           released.
        """
        power = _check_complex(power, "power")

        return super().solve_power(
            effect_size=effect_size,
            df_num=df_num,
            df_denom=df_denom,
            alpha=alpha,
            power=power,
            ncc=ncc,
        )

    def plot_power(
        self,
        dep_var="nobs",
        nobs=None,
        effect_size=None,
        alpha=0.05,
        ax=None,
        title=None,
        plt_kwds=None,
        *,
        df_num,
        ncc=1,
    ):
        """
        Plot power with number of observations or effect size on x-axis

        .. versionadded:: 0.16.0

        Parameters
        ----------
        dep_var : {'nobs', 'effect_size', 'es', 'effect size', 'alpha'}, optional
            This specifies which variable is used for the horizontal axis.
            If dep_var='nobs' (default), then one curve is created for each
            value of ``effect_size``. If dep_var='effect_size' or alpha, then
            one curve is created for each value of ``nobs``. 'es' and
            'effect size' are aliases of 'effect_size'.
        nobs : array_like
            Specifies the values of the number of observations in the plot.
            All values must be larger than ``df_num + ncc``.
        effect_size : array_like
            Specifies the values of the effect size in the plot. The effect
            size is here Cohen's ``f2``.
        alpha : float or array_like, optional
            The significance level (type I error) used in the power
            calculation. Can only be more than a scalar, if ``dep_var='alpha'``.
        ax : AxesSubplot, optional
            If ax is None, then a matplotlib figure is created. If ax is a
            matplotlib axis instance, then it is reused, and the plot elements
            are created with it.
        title : str, optional
            Title for the axis. Use an empty string, ``''``, to avoid a
            title. If not given, the default title "Power of Test" is used.
        plt_kwds : dict, optional
            Not used yet.
        df_num : int or float
            Number of constraints in the hypothesis test.
        ncc : int, optional
            Degrees of freedom correction for non-centrality parameter, see
            the Notes of ``power``.

        Returns
        -------
        Figure
            If `ax` is None, the created figure.  Otherwise the figure to which
            `ax` is connected.

        Notes
        -----
        The degrees of freedom of the residuals are computed from ``nobs``
        using ``nobs = df_num + df_denom + ncc``.
        """
        nobs_power = _FTestNobsPower(self.power, "df_num")
        return nobs_power.plot_power(
            dep_var=dep_var,
            nobs=nobs,
            effect_size=effect_size,
            alpha=alpha,
            ax=ax,
            title=title,
            plt_kwds=plt_kwds,
            df_constraints=df_num,
            ncc=ncc,
        )


class FTestAnovaPower(Power):
    """
    Statistical Power calculations F-test for one factor balanced ANOVA

    This is based on Cohen's f as effect size measure.

    See Also
    --------
    statsmodels.stats.oneway.effectsize_oneway

    """

    def power(self, effect_size, nobs, alpha, k_groups=2):
        """
        Calculate the power of a F-test for one factor ANOVA

        Parameters
        ----------
        effect_size : float
            standardized effect size. The effect size is here Cohen's f, square
            root of "f2".
        nobs : int or float
            sample size, number of observations.
        alpha : float in interval (0,1)
            significance level, e.g., 0.05, is the probability of a type I
            error, that is wrong rejections if the Null Hypothesis is true.

            .. deprecated:: 0.16.0

               nan elements of an array `alpha` next to other elements are
               deprecated and will raise a ``ValueError`` in statsmodels 0.18.
               Until then their power is nan.
        k_groups : int or float
            number of groups in the ANOVA or k-sample comparison. Default is 2.

        Returns
        -------
        power : float or ndarray
            Power of the test, e.g., 0.8, is one minus the probability of a
            type II error. Power is the probability that the test correctly
            rejects the Null Hypothesis if the Alternative Hypothesis is true.

        Notes
        -----
        .. versionchanged:: 0.16.0

           Complex ``effect_size``, ``nobs``, ``alpha`` and ``k_groups`` with a nonzero
           imaginary part are deprecated and give a ``FutureWarning``. They will raise a
           ``TypeError`` after statsmodels 0.18 is released.

           pandas inputs are matched by label, see :ref:`labelled_inputs`. They used to
           be aligned partly by label and partly by position, which gave wrong powers
           for labels in another order and raised for a default index next to other
           labels. A Series next to a DataFrame is paired with its columns, as NumPy
           pairs a 1-d array with the last axis, and the result is a DataFrame. This
           used to raise for some of the arguments.
        """
        match = _match_elementwise(
            effect_size,
            nobs,
            alpha,
            k_groups,
            names=["effect_size", "nobs", "alpha", "k_groups"],
            func="FTestAnovaPower.power",
            always=True,
        )
        effect_size, nobs, alpha, k_groups = match.arrays
        res = ftest_anova_power(effect_size, nobs, alpha, k_groups=k_groups)
        return _wrap_results(match, res)

    # method is only added to have explicit keywords and docstring
    def solve_power(
        self, effect_size=None, nobs=None, alpha=None, power=None, k_groups=2
    ):
        """
        Solve for any one parameter of the power of a F-test

        for the one sample F-test the keywords are:
            effect_size, nobs, alpha, power

        Exactly one needs to be ``None``, all others need numeric values.


        Parameters
        ----------
        effect_size : None or float
            standardized effect size. The effect size is here Cohen's f,
            square root of "f2". effect size has to be positive.
        nobs : None or int or float
            sample size, number of observations.
        alpha : None or float in interval (0,1)
            significance level, e.g., 0.05, is the probability of a type I
            error, that is wrong rejections if the Null Hypothesis is true.
        power : None or float in interval (0,1)
            power of the test, e.g., 0.8, is one minus the probability of a
            type II error. Power is the probability that the test correctly
            rejects the Null Hypothesis if the Alternative Hypothesis is true.
        k_groups : int or float, optional
            number of groups in the ANOVA or k-sample comparison. Default is 2.

        Returns
        -------
        value : float
            The value of the parameter that was set to None in the call. The
            value solves the power equation given the remaining parameters.


        Notes
        -----
        The function uses scipy.optimize for finding the value that satisfies
        the power equation. It first uses ``brentq`` with a prior search for
        bounds. If this fails to find a root, ``fsolve`` is used. If ``fsolve``
        also fails, then, for ``alpha``, ``power`` and ``effect_size``,
        ``brentq`` with fixed bounds is used. If these also fail to find a solution
        of the power equation, for example because it has no solution, a
        ``ConvergenceWarning`` is issued and ``nan`` is returned.

        The effect size is found with ``brentq``, starting with the bracket
        (1e-8, 1 - 1e-8), whose upper bound is doubled up to 1000 while the
        power at it is below the target.

        .. versionchanged:: 0.16.0

           Effect sizes larger than 1 are found, and nan with a
           ``ConvergenceWarning`` is returned if there is no solution. Both
           cases used to raise a ``ValueError``.

           Complex ``effect_size``, ``nobs``, ``alpha``, ``power`` and ``k_groups`` with
           a nonzero imaginary part are deprecated and give a ``FutureWarning``. They
           will raise a ``TypeError`` after statsmodels 0.18 is released.
        """
        power = _check_complex(power, "power")
        k_groups = _check_complex(k_groups, "k_groups")
        # update start values for root finding
        if k_groups is not None:
            # k_groups * 10 of a small integer k_groups wraps around
            k_groups = _to_float(k_groups)
            self.start_ttp["nobs"] = k_groups * 10
            self.start_bqexp["nobs"] = {"low": k_groups * 2, "start_upp": k_groups * 10}
        # first attempt at special casing
        if effect_size is None:
            return self._solve_effect_size(
                effect_size=effect_size,
                nobs=nobs,
                alpha=alpha,
                k_groups=k_groups,
                power=power,
            )

        return super().solve_power(
            effect_size=effect_size,
            nobs=nobs,
            alpha=alpha,
            k_groups=k_groups,
            power=power,
        )

    def _solve_effect_size(
        self, effect_size=None, nobs=None, alpha=None, power=None, k_groups=2
    ):
        """experimental, test failure in solve_power for effect_size"""

        def func(x):
            effect_size = x
            return self._power_identity(
                effect_size=effect_size,
                nobs=nobs,
                alpha=alpha,
                k_groups=k_groups,
                power=power,
            )

        # Cohen's f is not bounded by 1. The power increases with f, so the
        # upper bound is doubled until the power at it exceeds the target.
        upp = 1 - 1e-8
        while func(upp) < 0 and upp < 1000:
            upp *= 2
        try:
            val, r = optimize.brentq(func, 1e-8, upp, full_output=True)
        except ValueError:
            # no sign change in the bracket, e.g. for a power below alpha
            from statsmodels.tools.sm_exceptions import (
                ConvergenceWarning,
                convergence_doc,
            )

            warnings.warn(
                convergence_doc
                + "The power equation has no solution for the effect size in "
                f"(1e-8, {upp}); returning nan.",
                ConvergenceWarning,
                stacklevel=_stacklevel_outside_statsmodels(),
            )
            return np.nan
        if not r.converged:
            print(r)
        return val


class GofChisquarePower(Power):
    """Statistical Power calculations for one sample chisquare test"""

    def power(
        self, effect_size, nobs, alpha, n_bins, ddof=0
    ):  # alternative='two-sided'):
        """
        Calculate the power of a chisquare test for one sample

        Only two-sided alternative is implemented

        Parameters
        ----------
        effect_size : float
            standardized effect size, according to Cohen's definition.
            see :func:`statsmodels.stats.gof.chisquare_effectsize`
        nobs : int or float
            sample size, number of observations.
        alpha : float in interval (0,1)
            significance level, e.g., 0.05, is the probability of a type I
            error, that is wrong rejections if the Null Hypothesis is true.
        n_bins : int
            number of bins or cells in the distribution.
        ddof : int, optional
            Degrees of freedom correction for the chisquare distribution.

        Returns
        -------
        power : float or ndarray
            Power of the test, e.g., 0.8, is one minus the probability of a
            type II error. Power is the probability that the test correctly
            rejects the Null Hypothesis if the Alternative Hypothesis is true.

        Notes
        -----
        .. versionchanged:: 0.16.0

           Complex ``alpha`` with a nonzero imaginary part is deprecated and gives a
           ``FutureWarning``. It will raise a ``TypeError`` after statsmodels 0.18 is
           released.
        """
        from statsmodels.stats.gof import chisquare_power

        match = _match_elementwise(
            effect_size,
            nobs,
            alpha,
            n_bins,
            names=["effect_size", "nobs", "alpha", "n_bins"],
            func="GofChisquarePower.power",
        )
        effect_size, nobs, alpha, n_bins = match.arrays
        # the inputs are paired already, and chisquare_power pairs them by
        # position
        with _inputs_paired(not match.matched):
            res = chisquare_power(effect_size, nobs, n_bins, alpha, ddof=ddof)
        return _wrap_results(match, res)

    # method is only added to have explicit keywords and docstring
    def solve_power(
        self, effect_size=None, nobs=None, alpha=None, power=None, n_bins=2
    ):
        """
        Solve for any one parameter of the power of a one sample chisquare-test

        for the one sample chisquare-test the keywords are:
            effect_size, nobs, alpha, power

        Exactly one needs to be ``None``, all others need numeric values.

        n_bins needs to be defined, a default=2 is used.


        Parameters
        ----------
        effect_size : None or float
            standardized effect size, according to Cohen's definition.
            see :func:`statsmodels.stats.gof.chisquare_effectsize`
        nobs : None or int or float
            sample size, number of observations.
        alpha : None or float in interval (0,1)
            significance level, e.g., 0.05, is the probability of a type I
            error, that is wrong rejections if the Null Hypothesis is true.
        power : None or float in interval (0,1)
            power of the test, e.g., 0.8, is one minus the probability of a
            type II error. Power is the probability that the test correctly
            rejects the Null Hypothesis if the Alternative Hypothesis is true.
        n_bins : int, optional
            number of bins or cells in the distribution

        Returns
        -------
        value : float
            The value of the parameter that was set to None in the call. The
            value solves the power equation given the remaining parameters.


        Notes
        -----
        The function uses scipy.optimize for finding the value that satisfies
        the power equation. It first uses ``brentq`` with a prior search for
        bounds. If this fails to find a root, ``fsolve`` is used. If ``fsolve``
        also fails, then, for ``alpha``, ``power`` and ``effect_size``,
        ``brentq`` with fixed bounds is used. If these also fail to find a solution
        of the power equation, for example because it has no solution, a
        ``ConvergenceWarning`` is issued and ``nan`` is returned.

        .. versionchanged:: 0.16.0

           Complex ``alpha`` and ``power`` with a nonzero imaginary part are deprecated
           and give a ``FutureWarning``. They will raise a ``TypeError`` after
           statsmodels 0.18 is released.
        """
        power = _check_complex(power, "power")
        return super().solve_power(
            effect_size=effect_size, nobs=nobs, n_bins=n_bins, alpha=alpha, power=power
        )


# shortcut functions
tt_solve_power = TTestPower().solve_power
tt_ind_solve_power = TTestIndPower().solve_power
zt_ind_solve_power = NormalIndPower().solve_power
