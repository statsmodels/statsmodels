# we cannot import test_poisson_2indep directly, pytest treats that as test
import dataclasses
from pathlib import Path
import warnings

import numpy as np
from numpy import arange
from numpy.testing import assert_allclose, assert_array_equal, assert_equal
import pandas as pd
import pytest
from scipy import stats

from statsmodels import option_context
import statsmodels.stats.rates as smr
from statsmodels.stats.rates import (  # test_poisson, # cannot import functions that start with test
    confint_poisson,
    confint_poisson_2indep,
    confint_quantile_poisson,
    etest_poisson_2indep,
    method_names_poisson_1samp,
    method_names_poisson_2indep,
    nonequivalence_poisson_2indep,
    power_equivalence_neginb_2indep,
    power_equivalence_poisson_2indep,
    power_negbin_ratio_2indep,
    power_poisson_diff_2indep,
    power_poisson_ratio_2indep,
    tolerance_int_poisson,
)
from statsmodels.tools._testing import is_python_float
from statsmodels.tools.sm_exceptions import LabelMatchingWarning

methods = [
    "wald",
    "score",
    "exact-c",
    "waldccv",
    "sqrt-a",
    "sqrt-v",
    "midp-c",
    "sqrt",
]


class _ArrayLike:
    def __init__(self, values):
        self.values = np.asarray(values)

    def __array__(self, dtype=None, copy=None):
        values = np.asarray(self.values, dtype=dtype)
        return values.copy() if copy else values


@pytest.mark.parametrize("method", methods)
def test_rate_poisson_consistency(method):
    # check consistency between test and confint for one poisson rate
    count, nobs = 15, 400
    ci = confint_poisson(count, nobs, method=method)
    pv1 = smr.test_poisson(count, nobs, value=ci[0], method=method).pvalue
    pv2 = smr.test_poisson(count, nobs, value=ci[1], method=method).pvalue

    rtol = 1e-10
    if method == "midp-c":
        # numerical root finding, lower precision
        rtol = 1e-6
    assert_allclose(pv1, 0.05, rtol=rtol)
    assert_allclose(pv2, 0.05, rtol=rtol)

    # check one-sided, note all confint are central
    pv1 = smr.test_poisson(
        count, nobs, value=ci[0], method=method, alternative="larger"
    ).pvalue
    pv2 = smr.test_poisson(
        count, nobs, value=ci[1], method=method, alternative="smaller"
    ).pvalue

    assert_allclose(pv1, 0.025, rtol=rtol)
    assert_allclose(pv2, 0.025, rtol=rtol)


def test_rate_poisson_r():
    count, nobs = 15, 400

    # DescTools
    # PoissonCI(x=15, n=400, method = c("exact","score", "wald", "byar"))
    # exact 0.0375 0.0209884653319583 0.0618505471787146
    # score 0.0375 0.0227264749053794 0.0618771721463559
    # wald  0.0375 0.0185227303217751 0.0564772696782249
    # byar  0.0375 0.0219084369245707 0.0602933510943048

    # > rr = poisson.exact(15, 400, r=0.05, tsmethod="central")
    # > rr$p.value
    # > rr$conf.int
    pv2 = 0.313026269279486
    ci2 = (0.0209884653319583, 0.0618505471787146)
    rt = smr.test_poisson(count, nobs, value=0.05, method="exact-c")
    ci = confint_poisson(count, nobs, method="exact-c")
    assert_allclose(rt.pvalue, pv2, rtol=1e-12)
    assert_allclose(ci, ci2, rtol=1e-12)

    # R package ratesci
    # sr = scoreci(15, 400, contrast="p", distrib = "poi", skew=FALSE,
    #      theta0=0.05)
    # pval computed from 2 * min(pval_left, pval_right)
    pv2 = 0.263552477282973
    # ci2 = (0.022726, 0.061877)  # no additional digits available
    ci2 = (0.0227264749053794, 0.0618771721463559)  # from DescTools
    rt = smr.test_poisson(count, nobs, value=0.05, method="score")
    ci = confint_poisson(count, nobs, method="score")
    assert_allclose(rt.pvalue, pv2, rtol=1e-12)
    assert_allclose(ci, ci2, rtol=1e-12)

    # > jeffreysci(15, 400, distrib = "poi")
    ci2 = (0.0219234232268444, 0.0602898619930649)
    ci = confint_poisson(count, nobs, method="jeff")
    assert_allclose(ci, ci2, rtol=1e-12)

    # from DescTools
    ci2 = (0.0185227303217751, 0.0564772696782249)
    ci = confint_poisson(count, nobs, method="wald")
    assert_allclose(ci, ci2, rtol=1e-12)

    # from ratesci
    # rateci(15, 400, distrib = "poi")
    # I think their lower ci is wrong, it also doesn't match for exact_c
    ci2 = (0.0243357599260795, 0.0604627555786095)
    ci = confint_poisson(count, nobs, method="midp-c")
    assert_allclose(ci[1], ci2[1], rtol=1e-5)


@pytest.mark.parametrize("alpha", [0.01, 0.1, 0.2])
@pytest.mark.parametrize("count, nobs", [(1, 2.5), (15, 400), (60, 1)])
def test_rate_poisson_sqrt_v_consistency(count, nobs, alpha):
    # the p-value at a limit of the interval is the level of the interval, for
    # levels other than 5%
    ci = confint_poisson(count, nobs, method="sqrt-v", alpha=alpha)
    for value, alternative in zip(ci, ["larger", "smaller"], strict=True):
        res = smr.test_poisson(count, nobs, value=value, method="sqrt-v")
        assert_allclose(res.pvalue, alpha, rtol=1e-10)
        res = smr.test_poisson(
            count, nobs, value=value, method="sqrt-v", alternative=alternative
        )
        assert_allclose(res.pvalue, alpha / 2, rtol=1e-10)


@pytest.mark.parametrize(
    "value, pvalue_r", [(0.02, 0.025488), (0.03, 0.383560), (0.05, 0.261377)]
)
def test_rate_poisson_sqrt_v_midp(value, pvalue_r):
    # sqrt-v approximates the mid-p test, here computed in R with m = 400 * value,
    # p = ppois(14, m) + dpois(15, m) / 2 and pvalue = 2 * min(p, 1 - p)
    res = smr.test_poisson(15, 400, value=value, method="sqrt-v")
    assert_allclose(res.pvalue, pvalue_r, rtol=0.015)


@pytest.mark.parametrize("nobs", [1, 2.5, 400])
@pytest.mark.parametrize("alpha", [0.01, 0.05, 0.1])
def test_confint_poisson_midp_zero_count(nobs, alpha):
    # with count = 0 the two-sided mid-p p-value is exp(-nobs * rate), so the
    # lower limit is 0 and the upper limit is -log(alpha) / nobs
    ci = confint_poisson(0, nobs, alpha=alpha, method="midp-c")
    assert_equal(ci[0], 0)
    assert_allclose(ci[1], -np.log(alpha) / nobs, rtol=1e-6)


@pytest.mark.parametrize(
    "method, count, alpha",
    [
        ("midp-c", 0, 0.6),
        ("midp-c", 0, 0.9),
        ("waldccv", 0, 0.6),
        ("sqrt-a", 0, 0.6),
        ("sqrt-cent", 0, 0.6),
        ("sqrt-centcc", 0, 0.9),
        ("wald", 1, 0.9),
    ],
)
def test_confint_poisson_upper_limit_not_negative(method, count, alpha):
    # With alpha above 0.5 the one-sided upper limit of these methods is below
    # 0, and it was returned. For "midp-c" and count 0 the p-value of rate 0 is
    # 0.5 < alpha, so that no rate is left and the limit is the boundary 0.
    low, upp = confint_poisson(
        count, 10, method=method, alpha=alpha, alternative="larger"
    )
    assert_equal(low, 0)
    assert_equal(upp, 0)
    # each element of an array, next to one with a positive limit
    upp = confint_poisson(
        count, 10, method=method, alpha=[alpha, 0.05], alternative="larger"
    )[1]
    assert_equal(upp[0], 0)
    assert upp[1] > 0


@pytest.mark.parametrize("nobs", [1, 2.5, 400])
@pytest.mark.parametrize("alpha", [0.001, 0.01, 0.05, 0.1])
@pytest.mark.parametrize("count", [0, 1, 2, 3, 15])
def test_confint_poisson_sqrt_small_count(count, nobs, alpha):
    # the sqrt interval is the set of rates that test_poisson(method="sqrt")
    # does not reject. Without clipping at 0, count=0 gave a zero-width
    # interval at z**2 / 4 that excluded the estimate 0, and small counts with
    # small alpha gave a positive lower limit although the test does not
    # reject rates below it.
    def pvalue(value):
        return smr.test_poisson(count, nobs, value=value, method="sqrt").pvalue

    ci = confint_poisson(count, nobs, alpha=alpha, method="sqrt")
    assert ci[0] <= count / nobs <= ci[1]
    # the test rejects at exactly alpha at a limit that is not clipped
    # (rtol: the p-value at a limit equals alpha up to rounding, about 1e-14)
    assert_allclose(pvalue(ci[1]), alpha, rtol=1e-12)
    if ci[0] > 0:
        assert_allclose(pvalue(ci[0]), alpha, rtol=1e-12)
    else:
        # a clipped limit: no rate between 0 and the estimate is rejected
        assert pvalue(1e-12) > alpha
    # and does not reject any rate inside the interval
    assert np.all(pvalue(np.linspace(ci[0], ci[1], 7)[1:-1]) > alpha)


@pytest.mark.parametrize("nobs", [1e3, 1e6, 1e9])
def test_confint_poisson_midp_zero_count_closed_form(nobs):
    # the upper limit is the closed form, not the result of a numerical search
    # with an absolute tolerance
    ci = confint_poisson(0, nobs, alpha=0.05, method="midp-c")
    assert_equal(ci[0], 0)
    assert_allclose(ci[1], -np.log(0.05) / nobs, rtol=1e-12)


@pytest.mark.parametrize(
    "nobs, alpha, upp",
    [
        (1, 0.05, 2.995731417),
        (1, 0.1, 2.302585452),
        (1, 0.01, 4.605171048),
        (1, 1e-4, 9.210329656),
        (10, 0.05, 0.2995731417),
        (100, 0.05, 0.02995731417),
    ],
)
def test_confint_poisson_midp_zero_count_r(nobs, alpha, upp):
    # R package exactci 1.4.5 (R 4.6.1), mid-p, central
    # > library(exactci)
    # > poisson.exact(0, 1, r=1, tsmethod="central", conf.level=0.95,
    #                 midp=TRUE)$conf.int
    # 0.000000000 2.995731417
    # The root finder of exactci is accurate to about 1e-6, the closed form
    # -log(alpha) / nobs is 2.99573227355399.
    ci = confint_poisson(0, nobs, alpha=alpha, method="midp-c")
    assert_equal(ci[0], 0)
    assert_allclose(ci[1], upp, rtol=1e-5)


def test_confint_poisson_midp_r():
    # R package exactci 1.4.5 (R 4.6.1), mid-p, central, count above zero
    # > poisson.exact(1, 1, r=1, tsmethod="central", conf.level=0.95,
    #                 midp=TRUE)$conf.int
    # 0.05002545907 4.93186435767
    # > poisson.exact(5, 1, r=1, tsmethod="central", conf.level=0.95,
    #                 midp=TRUE)$conf.int
    # 1.83199243707 11.08241578906
    # The limits are found by fmin with xtol=1e-8, hence the low precision.
    ci = confint_poisson(1, 1, method="midp-c")
    assert_allclose(ci, (0.05002545907, 4.93186435767), rtol=1e-3)
    ci = confint_poisson(5, 1, method="midp-c")
    assert_allclose(ci, (1.83199243707, 11.08241578906), rtol=1e-3)


@pytest.mark.parametrize("nobs", [1, 2.5, 400])
@pytest.mark.parametrize("alpha", [0.001, 0.01, 0.05, 0.1])
@pytest.mark.parametrize("count", [1, 2, 3, 4, 15])
def test_confint_poisson_midp_small_count(count, nobs, alpha):
    # The limits are the rates at which the one-sided mid-p p-values are
    # alpha / 2. Small counts with a small alpha used to raise, because the
    # numerical inversion stepped to negative rates.
    low, upp = confint_poisson(count, nobs, alpha=alpha, method="midp-c")
    assert 0 < low < count / nobs < upp
    pv_low = smr.test_poisson(
        count, nobs, value=low, method="midp-c", alternative="larger"
    ).pvalue
    pv_upp = smr.test_poisson(
        count, nobs, value=upp, method="midp-c", alternative="smaller"
    ).pvalue
    assert_allclose(pv_low, alpha / 2, rtol=1e-10)
    assert_allclose(pv_upp, alpha / 2, rtol=1e-10)


def test_confint_poisson_midp_mpmath():
    # Roots of the mid-p tails computed with mpmath.findroot at 30 digits. For
    # count 1 and nobs 1 and alpha = 0.05 the limits are
    #   mp.mp.dps = 30
    #   tail = lambda m: mp.exp(-m) * (1 + m / 2)  # P(X < 1) + P(X = 1) / 2
    #   mp.findroot(lambda m: 1 - tail(m) - mp.mpf("0.025"), 0.05)  # lower
    #   mp.findroot(lambda m: tail(m) - mp.mpf("0.025"), 5)  # upper
    ci = confint_poisson(1, 1, method="midp-c")
    assert_allclose(ci, (0.0500203448353354895, 4.93186052470677337), rtol=1e-11)
    ci = confint_poisson(5, 1, method="midp-c")
    assert_allclose(ci, (1.83199480852841676, 11.0824156649920162), rtol=1e-11)
    ci = confint_poisson(1, 1, alpha=0.01, method="midp-c")
    assert_allclose(ci, (0.0100001658440650, 6.77734404759924), rtol=1e-11)


@pytest.mark.parametrize("count", [0, 2])
def test_confint_poisson_midp_array_like(count):
    # inputs with a single element are accepted, also if not scalars, and
    # the limits have their shape, as for the other methods
    ci = confint_poisson(count, 2.5, method="midp-c")
    if count == 0:
        assert_equal(ci[0], 0)
    for count_, nobs_ in [
        ([count], 2.5),
        ((count,), (2.5,)),
        (pd.Series([count]), 2.5),
        (pd.Series([count]), pd.Series([2.5])),
        (np.array([count]), np.array([2.5])),
        (np.array(count), np.array(2.5)),
        (np.array([[count]]), 2.5),
    ]:
        shape = np.broadcast_shapes(np.shape(count_), np.shape(nobs_))
        for bound, expected in zip(
            confint_poisson(count_, nobs_, method="midp-c"), ci, strict=True
        ):
            assert np.shape(bound) == shape
            assert_allclose(bound, np.full(shape, expected), rtol=1e-12)


@pytest.mark.parametrize(
    "count, nobs",
    [
        (np.array([0, 1]), 1.0),
        (0, np.array([1.0, 2.0])),
        (np.array([0, 1]), np.array([1.0, 2.0])),
        (pd.Series([0, 1]), pd.Series([1.0, 2.0])),
        ([0, 1], [1.0, 2.0]),
        ((0, 1), (1.0, 2.0)),
        ([0, 1], 1.0),
        (0, [1.0, 2.0]),
        ([2], 1.5),
        (np.array([[0], [3]]), [1.0, 2.0, 4.0]),
    ],
)
@pytest.mark.parametrize("alternative", ["two-sided", "larger", "smaller"])
def test_confint_poisson_midp_vectorized(count, nobs, alternative):
    # The numerical inversion raised a ValueError for more than one element
    # and gave scalar limits for one element. The limits have the broadcast
    # shape of the arguments and are those of the scalar arguments.
    ndim = len(np.broadcast_shapes(np.shape(count), np.shape(nobs)))
    alphas = np.array([0.1, 0.01]).reshape((2,) + (1,) * ndim)
    for alpha in [0.05, alphas]:
        ci = confint_poisson(
            count, nobs, method="midp-c", alpha=alpha, alternative=alternative
        )
        args = np.broadcast_arrays(count, nobs, alpha)
        expected = [
            confint_poisson(c, n, method="midp-c", alpha=a, alternative=alternative)
            for c, n, a in zip(*(x.ravel() for x in args), strict=True)
        ]
        for i, bound in enumerate(ci):
            assert np.shape(bound) == args[0].shape
            assert_equal(np.ravel(bound), [limits[i] for limits in expected])


# "midp-c" inverts the test for each element
vectorized_methods = method_names_poisson_1samp["confint"]


@pytest.mark.parametrize("method", vectorized_methods)
@pytest.mark.parametrize("alternative", ["two-sided", "larger", "smaller"])
@pytest.mark.parametrize(
    "count, exposure",
    [
        ([0, 2], [1.0, 2.0]),
        ((0, 2), (1.0, 2.0)),
        ([0, 2], 2.0),
        (2, [1.0, 2.0]),
        (np.array([0, 2]), np.array([1.0, 2.0])),
        (
            pd.Series([0, 2], index=pd.Index(["a", "b"], name="group")),
            pd.Series([1.0, 2.0], index=pd.Index(["a", "b"], name="group")),
        ),
    ],
    ids=["list-list", "tuple-tuple", "list-scalar", "scalar-list", "array", "series"],
)
def test_confint_poisson_sequence(method, alternative, count, exposure):
    # Array-like inputs have the same elementwise results as arrays, including
    # scalar broadcasting. Pandas inputs are used by position, as arrays, and
    # the limits are Series with their index.
    count_arr, exposure_arr = np.broadcast_arrays(count, exposure)
    expected = [
        confint_poisson(c, e, method=method, alternative=alternative)
        for c, e in zip(count_arr, exposure_arr, strict=True)
    ]
    ci = confint_poisson(count, exposure, method=method, alternative=alternative)
    actual = np.column_stack(
        [np.broadcast_to(bound, count_arr.shape) for bound in ci]
    )
    assert_allclose(actual, expected, rtol=1e-13)

    if isinstance(count, pd.Series):
        for bound in ci:
            if alternative != "two-sided" and np.isscalar(bound):
                # the limit 0 or inf of a one-sided interval stays a scalar
                continue
            assert isinstance(bound, pd.Series)
            assert bound.index.equals(count.index)


@pytest.mark.parametrize("container", [range, pd.Index, _ArrayLike])
def test_confint_poisson_array_like_containers(container):
    count = range(0, 4, 2) if container is range else container([0, 2])
    exposure = range(1, 3) if container is range else container([1, 2])
    ci = confint_poisson(count, exposure, method="exact-c")
    expected = np.column_stack(
        [
            confint_poisson(c, e, method="exact-c")
            for c, e in zip([0, 2], [1, 2], strict=True)
        ]
    )
    assert_allclose(ci, expected, rtol=1e-14, atol=0)


def test_confint_poisson_pandas_positional():
    # Series with different indexes are used by position, and no index labels
    # the limits. The labels in another order will be matched after
    # statsmodels 0.18 is released, which gives a warning.
    count = pd.Series([0, 2], index=["a", "b"])
    exposure = pd.Series([2, 1], index=["b", "a"])
    with pytest.warns(LabelMatchingWarning, match="will be reordered"):
        ci = confint_poisson(count, exposure, method="exact-c")
    expected = np.column_stack(
        [
            confint_poisson(c, e, method="exact-c")
            for c, e in zip([0, 2], [2, 1], strict=True)
        ]
    )
    assert_allclose(ci, expected, rtol=1e-14, atol=0)
    assert all(isinstance(bound, np.ndarray) for bound in ci)


@pytest.mark.parametrize("container", [pd.Index, _ArrayLike])
def test_confint_poisson_array_like_alpha(container):
    alpha = container([0.05, 0.1])
    ci = confint_poisson([0, 2], [1, 2], method="exact-c", alpha=alpha)
    expected = np.column_stack(
        [
            confint_poisson(0, 1, method="exact-c", alpha=0.05),
            confint_poisson(2, 2, method="exact-c", alpha=0.1),
        ]
    )
    assert_allclose(ci, expected, rtol=1e-14, atol=0)


def test_confint_poisson_array_like_inputs_not_modified():
    count = pd.Series([0, 2], index=["a", "b"])
    exposure = pd.Index([1, 2])
    alpha = _ArrayLike([0.05, 0.1])
    count_before = count.copy(deep=True)
    exposure_before = exposure.copy()
    alpha_before = alpha.values.copy()
    confint_poisson(count, exposure, method="exact-c", alpha=alpha)
    pd.testing.assert_series_equal(count, count_before)
    assert_array_equal(exposure, exposure_before)
    assert_array_equal(alpha.values, alpha_before)


@pytest.mark.parametrize("method", vectorized_methods)
@pytest.mark.parametrize(
    "count, exposure",
    [(0, 1), (2, 2), (np.array(2), np.array(2.0)), (np.float64(2), np.float64(2))],
)
def test_confint_poisson_scalar_result(method, count, exposure):
    ci = confint_poisson(count, exposure, method=method)
    for bound in ci:
        assert np.isscalar(bound)


@pytest.mark.parametrize("method", vectorized_methods)
def test_confint_poisson_broadcast(method):
    count = np.array([[0], [2]])
    exposure = [1.0, 2.0, 3.0]
    expected = [
        [confint_poisson(c, e, method=method) for e in exposure] for c in count[:, 0]
    ]
    ci = confint_poisson(count, exposure, method=method)
    assert np.shape(ci) == (2, 2, 3)
    assert_allclose(np.asarray(ci).transpose(1, 2, 0), expected, rtol=1e-13)


@pytest.mark.parametrize("method", vectorized_methods)
def test_confint_poisson_incompatible_shapes(method):
    with pytest.raises(ValueError, match="broadcast"):
        confint_poisson([0, 2], [1.0, 2.0, 3.0], method=method)


@pytest.mark.parametrize("container", [list, tuple])
@pytest.mark.parametrize(
    "count, exposure, expected",
    [
        # Garwood limits, independently evaluated with scipy.stats.gamma and
        # the equivalent chi-square quantiles: chi2.ppf(q, 2*k) / (2*exposure),
        # with q = 1 - alpha / 2 for two-sided intervals.
        (0, 1, (0.0, 3.6888794541139363)),
        (2, 2, (0.12110463927198245, 3.6123438338619804)),
    ],
)
def test_confint_poisson_exact_c_oracle(container, count, exposure, expected):
    ci = confint_poisson(
        container([count]), container([exposure]), method="exact-c"
    )
    actual = np.column_stack([np.broadcast_to(bound, (1,)) for bound in ci])
    assert_allclose(actual, np.asarray(expected)[None, :], rtol=1e-14, atol=0)


@pytest.mark.parametrize("container", [list, tuple])
@pytest.mark.parametrize(
    "alternative, expected",
    [
        ("two-sided", (0.0, 3.6888794541139363)),
        ("larger", (0.0, 2.9957322735539913)),
        ("smaller", (0.0, np.inf)),
    ],
)
def test_confint_poisson_sequence_zero_count(container, alternative, expected):
    ci = confint_poisson(
        container([0]), container([1]), method="exact-c", alternative=alternative
    )
    actual = np.column_stack([np.broadcast_to(bound, (1,)) for bound in ci])
    assert_allclose(actual, np.asarray(expected)[None, :], rtol=1e-14, atol=0)


@pytest.mark.parametrize(
    "count, exposure, message",
    [
        ([2, -1], [1, 2], "count must be non-negative"),
        ((2, -1), (1, 2), "count must be non-negative"),
        (np.array([2, -1]), np.array([1, 2]), "count must be non-negative"),
        (pd.Series([2, -1]), pd.Series([1, 2]), "count must be non-negative"),
        ([2, -1], 1, "count must be non-negative"),
        ([2, 3], [1, 0], "exposure must be positive"),
        ((2, 3), (1, -1), "exposure must be positive"),
        (np.array([2, 3]), np.array([1, 0]), "exposure must be positive"),
        (pd.Series([2, 3]), pd.Series([1, -1]), "exposure must be positive"),
        (2, [1, 0], "exposure must be positive"),
    ],
)
def test_confint_poisson_sequence_invalid(count, exposure, message):
    with pytest.raises(ValueError, match=message):
        confint_poisson(count, exposure, method="exact-c")


@pytest.mark.parametrize("container", [list, tuple])
@pytest.mark.parametrize("alternative", ["two-sided", "larger", "smaller"])
def test_confint_poisson_sequence_alpha(container, alternative):
    count, exposure = [0, 2], [1.0, 2.0]
    alpha = container([0.05, 0.1])
    expected = [
        confint_poisson(c, e, method="exact-c", alpha=a, alternative=alternative)
        for c, e, a in zip(count, exposure, alpha, strict=True)
    ]
    ci = confint_poisson(
        count, exposure, method="exact-c", alpha=alpha, alternative=alternative
    )
    actual = np.column_stack(
        [np.broadcast_to(bound, (2,)) for bound in ci]
    )
    assert_allclose(actual, expected, rtol=1e-13)


@pytest.mark.parametrize("alpha", [[0.05, 1.5], (0.05, 0.0), [0.05, np.nan]])
def test_confint_poisson_sequence_alpha_invalid(alpha):
    with pytest.raises(ValueError, match="alpha must be in the range"):
        confint_poisson([0, 2], [1.0, 2.0], method="exact-c", alpha=alpha)


@pytest.mark.parametrize("alternative", ["larger", "smaller"])
@pytest.mark.parametrize("alpha", [0.5, 0.6])
@pytest.mark.parametrize("count", [5, [0, 5]])
def test_confint_poisson_midp_one_sided_large_alpha(count, alpha, alternative):
    # the message names the alpha of the call, not twice its value
    msg = f"alpha must be smaller than 0.5 for a one-sided.*got {alpha}"
    with pytest.raises(ValueError, match=msg):
        confint_poisson(
            count, 10.0, method="midp-c", alpha=alpha, alternative=alternative
        )
    # a zero count needs no root search
    ci = confint_poisson(0, 10.0, method="midp-c", alpha=alpha, alternative=alternative)
    assert ci[0] == 0


cases_tolint = [
    ("wald", 15, 1, 1, (3, 32), (3, np.inf), (0, 31)),
    ("score", 15, 1, 1, (4, 35), (4, np.inf), (0, 33)),
    ("wald", 150, 100, 100, (104, 200), (108, np.inf), (0, 196)),
    ("score", 150, 100, 100, (106, 202), (109, np.inf), (0, 198)),
    ("exact-c", 150, 100, 100, (105, 202), (109, np.inf), (0, 198)),
]


@pytest.mark.parametrize("case", cases_tolint)
def test_tol_int(case):
    # results values are from R package `tolerance, e.g.
    # poistol.int(15, 1, m = 1, alpha = 0.05, P = 0.975, side = 1, method="LS")
    # poistol.int(150, 100, m = 100, alpha = 0.05, P = 0.95, side = 2,
    #     method="SC")
    # exact-c is method="TAB"

    prob = 0.95
    prob_one = 0.975
    meth, count, exposure, exposure_new, r2, rs, rl = case
    ti = tolerance_int_poisson(
        count,
        exposure,
        prob,
        exposure_new=exposure_new,
        method=meth,
        alpha=0.05,
        alternative="two-sided",
    )
    assert_equal(ti, r2)
    ti = tolerance_int_poisson(
        count,
        exposure,
        prob_one,
        exposure_new=exposure_new,
        method=meth,
        alpha=0.05,
        alternative="larger",
    )
    assert_equal(ti, rl)
    ti = tolerance_int_poisson(
        count,
        exposure,
        prob_one,
        exposure_new=exposure_new,
        method=meth,
        alpha=0.05,
        alternative="smaller",
    )
    assert_equal(ti, rs)

    # check without parameter uncertainty, confint at alpha=1
    if meth != "exact-c":
        # confint for "exact-c" does not collapse to point if alpha=1, check
        ti = tolerance_int_poisson(
            count,
            exposure,
            prob,
            exposure_new=exposure_new,
            method=meth,
            alpha=0.99999,
            alternative="two-sided",
        )
        ci = stats.poisson.interval(prob, count / exposure * exposure_new)
        assert_equal(ti, ci)

    # check confint_quantile_poisson,
    # should same as upper tol_int
    ciq = confint_quantile_poisson(
        count,
        exposure,
        prob_one,
        exposure_new=exposure_new,
        method=meth,
        alpha=0.05,
        alternative="two-sided",
    )

    assert_equal(ciq[1], r2[1])

    ciq = confint_quantile_poisson(
        count,
        exposure,
        prob_one,
        exposure_new=exposure_new,
        method=meth,
        alpha=0.05,
        alternative="larger",
    )

    assert_equal(ciq[1], rl[1])

    # should same as lower tol_int
    prob_low = 0.025
    ciq = confint_quantile_poisson(
        count,
        exposure,
        prob_low,
        exposure_new=exposure_new,
        method=meth,
        alpha=0.05,
        alternative="two-sided",
    )

    assert_equal(ciq[0], r2[0])

    ciq = confint_quantile_poisson(
        count,
        exposure,
        prob_low,
        exposure_new=exposure_new,
        method=meth,
        alpha=0.05,
        alternative="smaller",
    )

    assert_equal(ciq[0], rs[0])


class TestMethodsCompar1samp:
    # check that all methods for test and confint produce similar results

    @pytest.mark.parametrize("meth", method_names_poisson_1samp["test"])
    def test_test(self, meth):
        count1, n1 = 60, 514.775
        tst = smr.test_poisson(
            count1, n1, method=meth, value=0.1, alternative="two-sided"
        )

        assert_allclose(tst.pvalue, 0.25, rtol=0.1)

    @pytest.mark.parametrize("meth", method_names_poisson_1samp["confint"])
    def test_confint(self, meth):
        count1, n1 = 60, 514.775
        ci = confint_poisson(count1, n1, method=meth, alpha=0.05)
        assert_allclose(ci, [0.089, 0.158], rtol=0.1)


# ######## below are 2indep tests


methods_diff = [
    "wald",
    "score",
    "waldccv",
]


@pytest.mark.parametrize("method", methods_diff)
def test_rate_poisson_diff_consistency(method):
    # check consistency between test and confint for diff of poisson rates
    count1, n1, count2, n2 = 30, 400 / 10, 7, 300 / 10  # avoid low=0
    ci = confint_poisson_2indep(count1, n1, count2, n2, method=method, compare="diff")
    pv1 = smr.test_poisson_2indep(
        count1, n1, count2, n2, value=ci[0], method=method, compare="diff"
    ).pvalue
    pv2 = smr.test_poisson_2indep(
        count1, n1, count2, n2, value=ci[1], method=method, compare="diff"
    ).pvalue

    rtol = 1e-10
    if method == "score":
        # numerical root finding, lower precision
        rtol = 1e-6
    assert_allclose(pv1, 0.05, rtol=rtol)
    assert_allclose(pv2, 0.05, rtol=rtol)

    # check one-sided, note all confint are central
    pv1 = smr.test_poisson_2indep(
        count1,
        n1,
        count2,
        n2,
        value=ci[0],
        method=method,
        compare="diff",
        alternative="larger",
    ).pvalue
    pv2 = smr.test_poisson_2indep(
        count1,
        n1,
        count2,
        n2,
        value=ci[1],
        method=method,
        compare="diff",
        alternative="smaller",
    ).pvalue

    assert_allclose(pv1, 0.025, rtol=rtol)
    assert_allclose(pv2, 0.025, rtol=rtol)


methods_ratio = [
    "wald-log",
    "score-log",  # "waldccv",
]


@pytest.mark.parametrize("method", methods_ratio)
def test_rate_poisson_ratio_consistency(method):
    compare = "ratio"
    # check consistency between test and confint for ratio of poisson rates
    count1, n1, count2, n2 = 30, 400 / 10, 7, 300 / 10  # avoid low=0
    ci = confint_poisson_2indep(count1, n1, count2, n2, method=method, compare=compare)
    pv1 = smr.test_poisson_2indep(
        count1, n1, count2, n2, value=ci[0], method=method, compare=compare
    ).pvalue
    pv2 = smr.test_poisson_2indep(
        count1, n1, count2, n2, value=ci[1], method=method, compare=compare
    ).pvalue

    rtol = 1e-10
    if method in ["score", "score-log"]:
        # numerical root finding, lower precision
        rtol = 1e-6
    assert_allclose(pv1, 0.05, rtol=rtol)
    assert_allclose(pv2, 0.05, rtol=rtol)

    # check one-sided, note all confint are central
    pv1 = smr.test_poisson_2indep(
        count1,
        n1,
        count2,
        n2,
        value=ci[0],
        method=method,
        compare=compare,
        alternative="larger",
    ).pvalue
    pv2 = smr.test_poisson_2indep(
        count1,
        n1,
        count2,
        n2,
        value=ci[1],
        method=method,
        compare=compare,
        alternative="smaller",
    ).pvalue

    assert_allclose(pv1, 0.025, rtol=rtol)
    assert_allclose(pv2, 0.025, rtol=rtol)


methods_diff_ratio = [
    "wald",
    "score",
    "etest",
    "etest-wald",
]


@pytest.mark.parametrize("method", methods_diff_ratio)
def test_rate_poisson_diff_ratio_consistency(method):
    # check consistency between test for rate and diff for equality null
    count1, n1, count2, n2 = 30, 400 / 10, 7, 300 / 10  # avoid low=0
    t1 = smr.test_poisson_2indep(count1, n1, count2, n2, method=method, compare="ratio")
    t2 = smr.test_poisson_2indep(count1, n1, count2, n2, method=method, compare="diff")

    assert_allclose((t1.statistic, t1.pvalue), (t2.statistic, t2.pvalue), rtol=1e-13)

    t1 = smr.test_poisson_2indep(
        count1, n1, count2, n2, method=method, compare="ratio", alternative="larger"
    )
    t2 = smr.test_poisson_2indep(
        count1, n1, count2, n2, method=method, compare="diff", alternative="larger"
    )

    assert_allclose((t1.statistic, t1.pvalue), (t2.statistic, t2.pvalue), rtol=1e-13)

    t1 = smr.test_poisson_2indep(
        count1, n1, count2, n2, method=method, compare="ratio", alternative="smaller"
    )
    t2 = smr.test_poisson_2indep(
        count1, n1, count2, n2, method=method, compare="diff", alternative="smaller"
    )

    assert_allclose((t1.statistic, t1.pvalue), (t2.statistic, t2.pvalue), rtol=1e-13)


def test_twosample_poisson():
    # testing against two examples in Gu et al

    # example 1
    count1, n1, count2, n2 = 60, 51477.5, 30, 54308.7
    s1, pv1 = smr.test_poisson_2indep(count1, n1, count2, n2, method="wald")
    pv1r = 0.000356
    assert_allclose(pv1, pv1r * 2, rtol=0, atol=5e-6)
    assert_allclose(s1, 3.384913, atol=0, rtol=5e-6)  # regression test

    s2, pv2 = smr.test_poisson_2indep(count1, n1, count2, n2, method="score")
    pv2r = 0.000316
    assert_allclose(pv2, pv2r * 2, rtol=0, atol=5e-6)
    assert_allclose(s2, 3.417402, atol=0, rtol=5e-6)  # regression test

    s2, pv2 = smr.test_poisson_2indep(count1, n1, count2, n2, method="wald-log")
    pv2r = 0.000420
    assert_allclose(pv2, pv2r * 2, rtol=0, atol=5e-6)
    assert_allclose(s2, 3.3393, atol=0, rtol=5e-6)

    s2, pv2 = smr.test_poisson_2indep(count1, n1, count2, n2, method="score-log")
    pv2r = 0.000200
    assert_allclose(pv2, pv2r * 2, rtol=0, atol=5e-6)
    assert_allclose(s2, 3.5406, atol=0, rtol=5e-5)

    s2, pv2 = smr.test_poisson_2indep(count1, n1, count2, n2, method="sqrt")
    pv2r = 0.000285
    assert_allclose(pv2, pv2r * 2, rtol=0, atol=5e-6)
    assert_allclose(s2, 3.445485, atol=0, rtol=5e-6)  # regression test

    # two-sided
    # example2
    # I don't know why it's only 2.5 decimal agreement, rounding?
    count1, n1, count2, n2 = 41, 28010, 15, 19017
    s1, pv1 = smr.test_poisson_2indep(
            count1, n1, count2, n2, method="wald", value=1.5
        )
    pv1r = 0.2309
    assert_allclose(pv1, pv1r * 2, rtol=0, atol=5e-4)
    assert_allclose(s1, 0.735447, atol=0, rtol=5e-6)  # regression test

    s2, pv2 = smr.test_poisson_2indep(
            count1, n1, count2, n2, method="score", value=1.5
        )
    pv2r = 0.2398
    assert_allclose(pv2, pv2r * 2, rtol=0, atol=5e-4)
    assert_allclose(s2, 0.706631, atol=0, rtol=5e-6)  # regression test

    s2, pv2 = smr.test_poisson_2indep(
            count1, n1, count2, n2, method="wald-log", value=1.5
        )
    pv2r = 0.2402
    assert_allclose(pv2, pv2r * 2, rtol=0, atol=5e-4)
    assert_allclose(s2, 0.7056, atol=0, rtol=5e-4)

    s2, pv2 = smr.test_poisson_2indep(
            count1, n1, count2, n2, method="score-log", value=1.5
        )
    pv2r = 0.2303
    assert_allclose(pv2, pv2r * 2, rtol=0, atol=5e-4)
    assert_allclose(s2, 0.7380, atol=0, rtol=5e-4)

    s2, pv2 = smr.test_poisson_2indep(
            count1, n1, count2, n2, method="sqrt", value=1.5
        )
    pv2r = 0.2499
    assert_allclose(pv2, pv2r * 2, rtol=0, atol=5e-3)
    assert_allclose(s2, 0.674401, atol=0, rtol=5e-6)  # regression test

    # one-sided
    # example 1 onesided
    count1, n1, count2, n2 = 60, 51477.5, 30, 54308.7

    s1, pv1 = smr.test_poisson_2indep(
            count1, n1, count2, n2, method="wald", alternative="larger"
        )
    pv1r = 0.000356
    assert_allclose(pv1, pv1r, rtol=0, atol=5e-6)

    s2, pv2 = smr.test_poisson_2indep(
            count1, n1, count2, n2, method="score", alternative="larger"
        )
    pv2r = 0.000316
    assert_allclose(pv2, pv2r, rtol=0, atol=5e-6)

    s2, pv2 = smr.test_poisson_2indep(
            count1, n1, count2, n2, method="sqrt", alternative="larger"
        )
    pv2r = 0.000285
    assert_allclose(pv2, pv2r, rtol=0, atol=5e-6)

    # 'exact-cond', 'cond-midp'
    s2, pv2 = smr.test_poisson_2indep(
            count1, n1, count2, n2, method="exact-cond", value=1, alternative="larger"
        )
    pv2r = 0.000428  # typo in Gu et al, switched pvalues between C and M
    assert_allclose(pv2, pv2r, rtol=0, atol=5e-7)

    s2, pv2 = smr.test_poisson_2indep(
            count1, n1, count2, n2, method="cond-midp", value=1, alternative="larger"
        )
    pv2r = 0.000310
    assert_allclose(pv2, pv2r, rtol=0, atol=5e-7)

    _, pve1 = etest_poisson_2indep(
        count1, n1, count2, n2, method="score", alternative="larger"
    )
    pve1r = 0.000298
    assert_allclose(pve1, pve1r, rtol=0, atol=5e-7)

    _, pve1 = etest_poisson_2indep(
        count1, n1, count2, n2, method="wald", alternative="larger"
    )
    pve1r = 0.000298
    assert_allclose(pve1, pve1r, rtol=0, atol=5e-7)

    # example2 onesided
    # I don't know why it's only 2.5 decimal agreement, rounding?
    count1, n1, count2, n2 = 41, 28010, 15, 19017
    s1, pv1 = smr.test_poisson_2indep(
            count1, n1, count2, n2, method="wald", value=1.5, alternative="larger"
        )
    pv1r = 0.2309
    assert_allclose(pv1, pv1r, rtol=0, atol=5e-4)

    s2, pv2 = smr.test_poisson_2indep(
            count1, n1, count2, n2, method="score", value=1.5, alternative="larger"
        )
    pv2r = 0.2398
    assert_allclose(pv2, pv2r, rtol=0, atol=5e-4)

    s2, pv2 = smr.test_poisson_2indep(
            count1, n1, count2, n2, method="sqrt", value=1.5, alternative="larger"
        )
    pv2r = 0.2499
    assert_allclose(pv2, pv2r, rtol=0, atol=5e-4)

    # 'exact-cond', 'cond-midp'

    s2, pv2 = smr.test_poisson_2indep(
            count1, n1, count2, n2, method="exact-cond", value=1.5, alternative="larger"
        )
    pv2r = 0.2913
    assert_allclose(pv2, pv2r, rtol=0, atol=5e-4)

    s2, pv2 = smr.test_poisson_2indep(
            count1, n1, count2, n2, method="cond-midp", value=1.5, alternative="larger"
        )
    pv2r = 0.2450
    assert_allclose(pv2, pv2r, rtol=0, atol=5e-4)

    _, pve2 = etest_poisson_2indep(
        count1, n1, count2, n2, method="score", value=1.5, alternative="larger"
    )
    pve2r = 0.2453
    assert_allclose(pve2, pve2r, rtol=0, atol=5e-4)

    _, pve2 = etest_poisson_2indep(
        count1, n1, count2, n2, method="wald", value=1.5, alternative="larger"
    )
    pve2r = 0.2453
    assert_allclose(pve2, pve2r, rtol=0, atol=5e-4)


cases_diff_ng = [
    ("wald", (2.2047, 0.0137), (1.5514, 0.06040)),
    ("score", (2.0818, 0.0187), (1.5023, 0.06651)),
    ("etest-wald", (2.2047, 0.0184), (1.5514, 0.06626)),
    # Ng reports 0.07088 at value=0.0002, looks strange
    ("etest-score", (2.0818, 0.0179), (1.5023, 0.06626)),  # 0.07088)),
]


@pytest.mark.parametrize("case", cases_diff_ng)
def test_twosample_poisson_diff(case):
    # testing against two examples Ng et al 2007
    # methods_diff = ["wald", "score", "etest-wald", "etest"]

    meth, res1, res2 = case
    count1, exposure1, count2, exposure2 = 41, 28010, 15, 19017

    value = 0
    t = smr.test_poisson_2indep(
        count1,
        exposure1,
        count2,
        exposure2,
        value=value,
        method=meth,
        compare="diff",
        alternative="larger",
        etest_kwds=None,
    )
    assert_allclose((t.statistic, t.pvalue), res1, atol=0.0006)

    value = 0.0002
    t = smr.test_poisson_2indep(
        count1,
        exposure1,
        count2,
        exposure2,
        value=value,
        method=meth,
        compare="diff",
        alternative="larger",
        etest_kwds=None,
    )
    assert_allclose((t.statistic, t.pvalue), res2, atol=0.0007)


@pytest.mark.parametrize(
    "value, expected", [(None, (2.0818, 0.0187)), (0.0002, (1.5023, 0.06651))]
)
def test_twosample_poisson_diff_default_method(value, expected):
    # the documented default method is "score" for the difference too, it
    # used to raise an AttributeError; score test of Ng et al 2007, see
    # cases_diff_ng
    t = smr.test_poisson_2indep(
        41, 28010, 15, 19017, value=value, compare="diff", alternative="larger"
    )
    assert t.method == "score"
    assert_allclose((t.statistic, t.pvalue), expected, atol=0.0006)


def test_twosample_poisson_r():
    # testing against R package `exactci
    from .results.results_rates import res_pexact_cond, res_pexact_cond_midp

    # example 1 from Gu
    count1, n1, count2, n2 = 60, 51477.5, 30, 54308.7

    res2 = res_pexact_cond
    res1 = smr.test_poisson_2indep(count1, n1, count2, n2, method="exact-cond")
    assert_allclose(res1.pvalue, res2.p_value, rtol=1e-13)
    assert_allclose(res1.ratio, res2.estimate, rtol=1e-13)
    assert_equal(res1.value, res2.null_value)

    res2 = res_pexact_cond_midp
    res1 = smr.test_poisson_2indep(count1, n1, count2, n2, method="cond-midp")
    assert_allclose(res1.pvalue, res2.p_value, rtol=0, atol=5e-6)
    assert_allclose(res1.ratio, res2.estimate, rtol=1e-13)
    assert_equal(res1.value, res2.null_value)

    # one-sided
    # > pe = poisson.exact(c(60, 30), c(51477.5, 54308.7), r=1.2,
    #                      alternative="less", tsmethod="minlike", midp=TRUE)
    # > pe$p.value
    pv2 = 0.9949053964701466
    rest = smr.test_poisson_2indep(
        count1, n1, count2, n2, method="cond-midp", value=1.2, alternative="smaller"
    )
    assert_allclose(rest.pvalue, pv2, rtol=1e-12)
    # > pe = poisson.exact(c(60, 30), c(51477.5, 54308.7), r=1.2,
    #           alternative="greater", tsmethod="minlike", midp=TRUE)
    # > pe$p.value
    pv2 = 0.005094603529853279
    rest = smr.test_poisson_2indep(
        count1, n1, count2, n2, method="cond-midp", value=1.2, alternative="larger"
    )
    assert_allclose(rest.pvalue, pv2, rtol=1e-12)
    # > pe = poisson.exact(c(60, 30), c(51477.5, 54308.7), r=1.2,
    #           alternative="greater", tsmethod="minlike", midp=FALSE)
    # > pe$p.value
    pv2 = 0.006651774552714537
    rest = smr.test_poisson_2indep(
        count1, n1, count2, n2, method="exact-cond", value=1.2, alternative="larger"
    )
    assert_allclose(rest.pvalue, pv2, rtol=1e-12)
    # > pe = poisson.exact(c(60, 30), c(51477.5, 54308.7), r=1.2,
    #                      alternative="less", tsmethod="minlike", midp=FALSE)
    # > pe$p.value
    pv2 = 0.9964625674930079
    rest = smr.test_poisson_2indep(
        count1, n1, count2, n2, method="exact-cond", value=1.2, alternative="smaller"
    )
    assert_allclose(rest.pvalue, pv2, rtol=1e-12)


@pytest.mark.parametrize("count1", [1, 2, 3, 5, 8, 30])
@pytest.mark.parametrize("count2", [1, 3, 4, 7, 12])
@pytest.mark.parametrize("exposures", [(10, 10), (5, 20), (100, 3)])
@pytest.mark.parametrize("alpha", [0.1, 0.05, 0.01])
def test_confint_poisson_2indep_score_log_small_counts(
    count1, count2, exposures, alpha
):
    # The score-log (W4A) p-value is not monotone in the ratio: it goes back
    # to 1 for ratio -> 0 and ratio -> inf. The numerical inversion with fmin
    # returned local minima of the p-value (where pvalue != alpha) or the outer
    # root, e.g. (0.0738, 11.454) for counts 3 and 4 at alpha=0.05, an interval
    # that contained rejected ratios (pvalue(9.09) = 0.0486) and excluded not
    # rejected ones. The interval is the set of not rejected ratios that
    # contains the estimate.
    n1, n2 = exposures

    def pv(r):
        return smr.test_poisson_2indep(
            count1, n1, count2, n2, value=r, method="score-log"
        ).pvalue

    low, upp = confint_poisson_2indep(
        count1, n1, count2, n2, method="score-log", alpha=alpha
    )
    est = (count1 / n1) / (count2 / n2)
    assert 0 <= low < est < upp
    # finite limits are roots of pvalue = alpha
    if low > 0:
        assert_allclose(pv(low), alpha, rtol=1e-8)
    if np.isfinite(upp):
        assert_allclose(pv(upp), alpha, rtol=1e-8)
    # no ratio between the estimate and the limits is rejected
    lo_grid = est * np.geomspace(max(low / est, 1e-6), 1, 50)[1:-1]
    up_grid = est * np.geomspace(1, min(upp / est, 1e6), 50)[1:-1]
    assert np.all(pv(np.concatenate([lo_grid, up_grid])) > alpha)
    # swapping the samples inverts the interval
    low2, upp2 = confint_poisson_2indep(
        count2, n2, count1, n1, method="score-log", alpha=alpha
    )
    with np.errstate(divide="ignore"):
        # a lower limit of 0 is an upper limit of inf of the swapped samples
        expected = np.divide(1, [upp2, low2])
    assert_allclose([low, upp], expected, rtol=1e-8)
    # intervals are nested in alpha
    low99, upp99 = confint_poisson_2indep(
        count1, n1, count2, n2, method="score-log", alpha=alpha / 5
    )
    assert low99 <= low
    assert upp99 >= upp


def test_confint_poisson_2indep_score_log_length1():
    # a length-1 array or Series is valid input; the scalar conversion in
    # the score-log branch used to raise a TypeError on it. The limits have
    # the shape of the input
    ci_scalar = confint_poisson_2indep(3, 1.0, 4, 1.0, method="score-log")
    assert 0 <= ci_scalar[0] < 0.75 < ci_scalar[1]
    for count1, count2 in [
        (np.array([3.0]), np.array([4.0])),
        (pd.Series([3.0]), pd.Series([4.0])),
    ]:
        ci = confint_poisson_2indep(count1, 1.0, count2, 1.0, method="score-log")
        assert np.shape(ci) == (2, 1)
        assert_allclose(np.squeeze(ci), ci_scalar, rtol=1e-12)


def test_confint_poisson_2indep_score_log_values():
    # counts 3 and 4 with equal exposure: the score-log test does not reject
    # any ratio below the estimate at alpha = 0.05, pvalue >= 0.1207
    ci = confint_poisson_2indep(3, 10, 4, 10, method="score-log", alpha=0.05)
    assert_equal(ci[0], 0)
    assert_allclose(ci[1], 7.307913482196, rtol=1e-9)
    ci = confint_poisson_2indep(3, 10, 4, 10, method="score-log", alpha=0.01)
    assert_equal(ci, (0, np.inf))
    # larger counts are unchanged from statsmodels 0.15.0 (0.2531, 1.2033);
    # the reference values are the roots of pvalue(ratio) = alpha of
    # test_poisson_2indep(method="score-log"), found with scipy's brentq
    ci = confint_poisson_2indep(12, 10, 20, 10, method="score-log", alpha=0.05)
    assert_allclose(ci, (0.2531480760659334, 1.2033339789905635), rtol=1e-9)


@pytest.mark.parametrize("counts", [(0, 4), (3, 0), (0, 0)])
def test_confint_poisson_2indep_score_log_zero_count(counts):
    # with a zero count log(count1 / count2) is not finite and the score-log
    # test rejects every ratio, there is no interval to invert. It raises as
    # 'wald-log' does; previously the waldcc start values of the numerical
    # inversion were returned
    count1, count2 = counts
    match = "count1 and count2 must be positive with method 'score-log'.*'score'"
    with pytest.raises(ValueError, match=match):
        confint_poisson_2indep(count1, 10, count2, 10, method="score-log")


@pytest.mark.parametrize("method", ["score-log", "wald-log"])
@pytest.mark.parametrize("counts", [(0, 4), (3, 0), (0, 0)])
def test_poisson_2indep_log_methods_zero_count_raises(method, counts):
    # log(count1 / count2) is not finite for a zero count. 'wald-log' returned
    # a nan statistic and p-value, and 'score-log' an infinite statistic with
    # a p-value of 0 for one zero count, with RuntimeWarnings
    count1, count2 = counts
    match = (
        f"count1 and count2 must be positive with method '{method}'.*"
        "Use method 'score' or 'exact-cond' for zero counts"
    )
    with pytest.raises(ValueError, match=match):
        smr.test_poisson_2indep(count1, 10, count2, 10, method=method)
    # the equivalence test uses test_poisson_2indep
    with pytest.raises(ValueError, match=match):
        smr.tost_poisson_2indep(count1, 10, count2, 10, 0.5, 2, method=method)


def _zero_count_arrays(counts, container):
    # two elements with positive counts around one with a zero count
    count1, count2 = counts
    return container([5, count1, 12]), container([6, count2, 4])


@pytest.mark.parametrize("container", [list, np.array, pd.Series])
@pytest.mark.parametrize("method", ["score-log", "wald-log"])
@pytest.mark.parametrize("counts", [(0, 4), (3, 0), (0, 0)])
def test_poisson_2indep_log_methods_zero_count_in_array(counts, method, container):
    # only the elements with a zero count are nan, the others are the results
    # of scalar counts
    count1, count2 = _zero_count_arrays(counts, container)
    scalar = [
        smr.test_poisson_2indep(c1, 10, c2, 20, method=method)
        for c1, c2 in ((5, 6), (12, 4))
    ]
    expected = np.array([scalar[0].pvalue, np.nan, scalar[1].pvalue])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        res = smr.test_poisson_2indep(count1, 10, count2, 20, method=method)
        tost = smr.tost_poisson_2indep(count1, 10, count2, 20, 0.5, 2, method=method)
        noneq = smr.nonequivalence_poisson_2indep(
            count1, 10, count2, 20, 0.5, 2, method=method
        )
    assert_allclose(res.pvalue, expected, rtol=1e-13)
    assert_allclose(
        res.statistic, [scalar[0].statistic, np.nan, scalar[1].statistic], rtol=1e-13
    )
    for result in (tost, noneq):
        assert_array_equal(np.isnan(result.pvalue), [False, True, False])
        assert_array_equal(np.isnan(result.statistic), [False, True, False])


@pytest.mark.parametrize("container", [list, np.array, pd.Series])
@pytest.mark.parametrize("method", ["score-log", "wald-log"])
@pytest.mark.parametrize("counts", [(0, 4), (3, 0), (0, 0)])
def test_confint_poisson_2indep_log_methods_zero_count_in_array(
    counts, method, container
):
    count1, count2 = _zero_count_arrays(counts, container)
    scalar = [
        confint_poisson_2indep(c1, 10, c2, 20, method=method)
        for c1, c2 in ((5, 6), (12, 4))
    ]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        low, upp = confint_poisson_2indep(count1, 10, count2, 20, method=method)
    assert_allclose(low, [scalar[0][0], np.nan, scalar[1][0]], rtol=1e-13)
    assert_allclose(upp, [scalar[0][1], np.nan, scalar[1][1]], rtol=1e-13)


@pytest.mark.parametrize(
    "method",
    ["score", "wald", "sqrt", "exact-cond", "cond-midp", "etest-score", "etest-wald"],
)
def test_poisson_2indep_zero_count2_ratio(method):
    # The ratio of the rates is inf for count2 = 0, the division warned.
    # Exposures 100 and 200, the expected share of count1 under the null is
    # 1/3.
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        res = smr.test_poisson_2indep(5, 100, 0, 200, method=method)
    assert np.isposinf(res.ratio)
    if method == "score":
        # (y1 - y2 * r_d) / sqrt((y1 + y2) * r_d) with r_d = 1 / 2
        stat = 5 / np.sqrt(5 / 2)
        assert_allclose(res.statistic, stat, rtol=1e-13)
        assert_allclose(res.pvalue, 2 * stats.norm.sf(stat), rtol=1e-13)
    elif method == "exact-cond":
        # all 5 events in sample 1, which has probability (1/3)**5 under the
        # null and the smallest probability of all outcomes
        assert_allclose(res.pvalue, (1 / 3) ** 5, rtol=1e-13)


def test_confint_poisson_2indep():
    # test other confint methods

    count1, exposure1, count2, exposure2 = 60, 51477.5, 30, 54308.7

    ci = confint_poisson_2indep(
        count1,
        exposure1,
        count2,
        exposure2,
        method="mover",
        compare="ratio",
        alpha=0.1,
        method_mover="jeff",
    )
    ci1 = (1.4667, 3.0608)  # LTW 2014
    assert_allclose(ci, ci1, atol=0.05)
    # moverci(60, 51477.5, 30, 54308.7, type = "jeff", distrib="poi",
    # contrast="RR", cc=0, level=0.9)
    #   Lower Estimate    Upper
    # est 1.466768 2.104135 3.058634
    # ratesci uses different center for mover-jeffreys
    ci1 = (1.466768, 3.058634)
    assert_allclose(ci, ci1, rtol=0.001)

    ci = confint_poisson_2indep(
        count1,
        exposure1,
        count2,
        exposure2,
        method="mover",
        compare="ratio",
        alpha=0.1,
        method_mover="score",
    )
    ci1 = (1.4611, 3.0424)  # LTW 2014
    assert_allclose(ci, ci1, atol=0.05)

    ci = confint_poisson_2indep(
        count1,
        exposure1,
        count2,
        exposure2,
        method="waldcc",
        compare="ratio",
        alpha=0.1,
    )
    ci1 = (1.4523, 3.0154)  # LTW 2014
    assert_allclose(ci, ci1, atol=0.0005)

    ci = confint_poisson_2indep(
        count1,
        exposure1,
        count2,
        exposure2,
        method="score",
        compare="ratio",
        alpha=0.05,
    )
    ci1 = (1.365962, 3.259306)
    assert_allclose(ci, ci1, atol=5e-6)

    # with diff
    # use larger rates for diff
    exposure1 /= 1000
    exposure2 /= 1000
    ci = confint_poisson_2indep(
        count1,
        exposure1,
        count2,
        exposure2,
        method="mover",
        compare="diff",
        alpha=0.05,
        method_mover="jeff",
    )
    # moverci(60, 51477.5/1000, 30, 54308.7/1000, type = "jeff", distrib="poi",
    # contrast="RD", cc=0, level=0.95)
    ci1 = (0.2629322, 0.9786493)
    assert_allclose(ci, ci1, atol=0.005)
    ci = confint_poisson_2indep(
        count1,
        exposure1,
        count2,
        exposure2,
        method="score",
        compare="diff",
        alpha=0.05,
    )
    # scoreci(60, 51477.5/1000, 30, 54308.7/1000, distrib="poi", contrast="RD",
    # skew=FALSE, cc=0, level=0.95)
    ci1 = (0.265796, 0.989192)
    assert_allclose(ci, ci1, atol=5e-6)

    # example in Li et al 2011, scaled
    ci = confint_poisson_2indep(
        count2,
        exposure2,
        count1,
        exposure1,
        method="mover",
        compare="diff",
        alpha=0.1,
        method_mover="jeff",
    )
    # moverci(30, 54308.7/1000, 60, 51477.5/1000, type = "jeff", distrib="poi",
    # contrast="RD", cc=0, level=0.90)
    ci1 = (-0.9183272231752, -0.3188611692202)
    assert_allclose(ci, ci1, atol=0.005)
    ci1 = (-0.9195, -0.3193)  # from Li et al 2011
    assert_allclose(ci, ci1, atol=0.005)

    ci = confint_poisson_2indep(
        count2,
        exposure2,
        count1,
        exposure1,
        method="mover",
        compare="diff",
        alpha=0.1,
        method_mover="jeff",
    )
    # scoreci(30, 54308.7/1000, 60, 51477.5/1000, distrib="poi", contrast="RD",
    # skew=FALSE, cc=0, level=0.90)
    ci1 = (-0.9232, -0.3188)  # from Li et al 2011
    assert_allclose(ci, ci1, atol=0.006)


@pytest.mark.parametrize("convert", [list, tuple, pd.Series])
@pytest.mark.parametrize(
    "func, method, compare",
    [
        ("test", "waldccv", "diff"),
        ("confint", "waldccv", "diff"),
        ("confint", "waldcc", "ratio"),
        ("confint", "wald-log", "ratio"),
    ],
)
def test_poisson_2indep_sequence_counts(func, method, compare, convert):
    # These methods used the counts as given, and lists and tuples raised a
    # TypeError (list + float). The results are the closed forms, elementwise.
    # Series give Series, with their index.
    count1, exposure1 = np.array([60, 6]), np.array([51477.5, 51.0])
    count2, exposure2 = np.array([30, 1]), np.array([54308.7, 54.0])
    alpha = 0.1
    args = (convert(count1), convert(exposure1), convert(count2), convert(exposure2))
    crit = stats.norm.isf(alpha / 2)
    rate1, rate2 = count1 / exposure1, count2 / exposure2
    std_ccv = np.sqrt((count1 + 0.5) / exposure1**2 + (count2 + 0.5) / exposure2**2)
    if func == "test":
        res = smr.test_poisson_2indep(*args, method=method, compare=compare)
        stat = (rate1 - rate2) / std_ccv
        assert_allclose(res.statistic, stat, rtol=1e-12)
        assert_allclose(res.pvalue, 2 * stats.norm.sf(np.abs(stat)), rtol=1e-12)
        if convert is pd.Series:
            assert isinstance(res.statistic, pd.Series)
        return

    ci = confint_poisson_2indep(*args, method=method, compare=compare, alpha=alpha)
    if method == "waldccv":
        expected = (rate1 - rate2 - crit * std_ccv, rate1 - rate2 + crit * std_ccv)
    else:
        c = 0.5 if method == "waldcc" else 0
        log_ratio = np.log((count1 + c) / (count2 + c) * exposure2 / exposure1)
        half = crit * np.sqrt(1 / (count1 + c) + 1 / (count2 + c))
        expected = (np.exp(log_ratio - half), np.exp(log_ratio + half))
    assert_allclose(ci[0], expected[0], rtol=1e-12)
    assert_allclose(ci[1], expected[1], rtol=1e-12)
    if method == "waldcc":
        # Li, Tang and Wong (2014), published to four decimals, as in
        # test_confint_poisson_2indep
        assert_allclose([ci[0][0], ci[1][0]], (1.4523, 3.0154), atol=0.0005)
    if convert is pd.Series:
        assert isinstance(ci[0], pd.Series)
        assert isinstance(ci[1], pd.Series)


def test_tost_poisson():

    count1, n1, count2, n2 = 60, 51477.5, 30, 54308.7
    # # central conf_int from R exactci
    low, upp = 1.339735721772650, 3.388365573616252

    res = smr.tost_poisson_2indep(count1, n1, count2, n2, low, upp, method="exact-cond")

    assert_allclose(res.pvalue, 0.025, rtol=1e-12)
    methods = ["wald", "score", "sqrt", "exact-cond", "cond-midp"]

    # test that we are in the correct range for other methods
    for meth in methods:
        res = smr.tost_poisson_2indep(count1, n1, count2, n2, low, upp, method=meth)
        assert_allclose(res.pvalue, 0.025, atol=0.01)


cases_alt = {
    ("two-sided", "wald"): 0.07136366497984171,
    ("two-sided", "score"): 0.0840167525117227,
    ("two-sided", "sqrt"): 0.0804675114297235,
    ("two-sided", "exact-cond"): 0.1301269270479679,
    ("two-sided", "cond-midp"): 0.09324590196774807,
    ("two-sided", "etest"): 0.09054824785458056,
    ("two-sided", "etest-wald"): 0.06895289560607239,
    ("larger", "wald"): 0.03568183248992086,
    ("larger", "score"): 0.04200837625586135,
    ("larger", "sqrt"): 0.04023375571486175,
    ("larger", "exact-cond"): 0.08570447732927276,
    ("larger", "cond-midp"): 0.04882345224905293,
    ("larger", "etest"): 0.043751060642682936,
    ("larger", "etest-wald"): 0.043751050280207024,
    ("smaller", "wald"): 0.9643181675100791,
    ("smaller", "score"): 0.9579916237441386,
    ("smaller", "sqrt"): 0.9597662442851382,
    ("smaller", "exact-cond"): 0.9880575728311669,
    ("smaller", "cond-midp"): 0.9511765477509471,
    ("smaller", "etest"): 0.9672396898656999,
    ("smaller", "etest-wald"): 0.9672397002281757,
}


@pytest.mark.parametrize("case", list(cases_alt.keys()))
def test_alternative(case):
    # regression test numbers, but those are close to each other
    alt, meth = case
    count1, n1, count2, n2 = 6, 51.0, 1, 54.0
    _, pv = smr.test_poisson_2indep(
            count1, n1, count2, n2, method=meth, value=1.2, alternative=alt
        )
    assert_allclose(pv, cases_alt[case], rtol=1e-13)


class TestMethodsCompare2indep:
    # check that all methods for test and confint produce similar results

    @pytest.mark.parametrize(
        "compare, meth",
        [("ratio", meth) for meth in method_names_poisson_2indep["test"]["ratio"]]
        + [("diff", meth) for meth in method_names_poisson_2indep["test"]["diff"]],
    )
    def test_test(self, meth, compare):
        count1, n1, count2, n2 = 60, 514.775, 40, 543.0870000
        tst = smr.test_poisson_2indep(
            count1,
            n1,
            count2,
            n2,
            method=meth,
            compare=compare,
            value=None,
            alternative="two-sided",
        )

        assert_allclose(tst.pvalue, 0.0245, rtol=0.2)

        # compare with degenerate interval for nonequivalence
        if compare == "ratio":
            f = 1.00
            low, upp = 1 / f, f
        else:
            v = 0.00
            low, upp = -v, v

        tst2 = nonequivalence_poisson_2indep(
            count1, n1, count2, n2, low, upp, method=meth, compare=compare
        )
        if "cond" in meth or "etest" in meth:
            # comparison is not exact for noncentral methods
            rtol = 0.1
        else:
            rtol = 1e-12
        assert_allclose(tst2.pvalue, tst.pvalue, rtol=rtol)

        # check corner case count2 = 0, see issue #8313. The ratio of the
        # rates is inf without a RuntimeWarning, and the methods based on the
        # log of the counts raise.
        kwds = dict(method=meth, compare=compare, alternative="two-sided")
        if meth in ("score-log", "wald-log"):
            with pytest.raises(ValueError, match="must be positive with method"):
                smr.test_poisson_2indep(count1, n1, 0, n2, **kwds)
            return
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            tst0 = smr.test_poisson_2indep(count1, n1, 0, n2, **kwds)
        assert np.isposinf(tst0.ratio)

    @pytest.mark.parametrize(
        "compare, meth",
        [("ratio", meth) for meth in method_names_poisson_2indep["confint"]["ratio"]]
        + [("diff", meth) for meth in method_names_poisson_2indep["confint"]["diff"]],
    )
    def test_confint(self, meth, compare):
        count1, n1, count2, n2 = 60, 514.775, 40, 543.0870000
        if compare == "ratio":
            ci_val = [1.04, 2.34]
        else:
            ci_val = [0.0057, 0.081]

        ci = confint_poisson_2indep(
            count1, n1, count2, n2, method=meth, compare=compare, alpha=0.05
        )
        assert_allclose(ci, ci_val, rtol=0.1)

    @pytest.mark.parametrize(
        "compare, meth",
        [("ratio", meth) for meth in method_names_poisson_2indep["test"]["ratio"]]
        + [("diff", meth) for meth in method_names_poisson_2indep["test"]["diff"]],
    )
    def test_test_vectorized(self, meth, compare):
        if "etest" in meth:
            pytest.skip("nonequivalence etest not vectorized")

        count1, n1, count2, n2 = 60, 514.775, 40, 543.0870000
        count1v = np.array([count1, count2])
        n1v = np.array([n1, n2])
        nfact = 1.0
        # scipy binom test requires int dtype
        count2v = np.array([count2, count1 * nfact], dtype=int)
        n2v = np.array([n2, n1 * nfact])
        count1, n1, count2, n2 = count1v, n1v, count2v, n2v

        # compare with degenerate interval for nonequivalence
        if compare == "ratio":
            f = 1.00
            low, upp = 1 / f, f
        else:
            v = 0.00
            low, upp = -v, v

        tst2 = nonequivalence_poisson_2indep(
            count1, n1, count2, n2, low, upp, method=meth, compare=compare
        )
        assert tst2.statistic.shape == (2,)
        assert tst2.pvalue.shape == (2,)

        if not ("cond" in meth or "etest" in meth):
            # not all methods are vectorized for smr.test_poisson_2indep
            tst = smr.test_poisson_2indep(
                count1,
                n1,
                count2,
                n2,
                method=meth,
                compare=compare,
                value=None,
                alternative="two-sided",
            )

            assert_allclose(tst2.pvalue, tst.pvalue, rtol=1e-12)

        # check vectorized equivalence test
        if compare == "ratio":
            f = 1.5
            low, upp = 1 / f, f
        else:
            v = 0.5
            low, upp = -v, v

        tst0 = smr.tost_poisson_2indep(
            count1[0], n1[0], count2[0], n2[0], low, upp, method=meth, compare=compare
        )
        tst1 = smr.tost_poisson_2indep(
            count1[1], n1[1], count2[1], n2[1], low, upp, method=meth, compare=compare
        )

        tst2 = smr.tost_poisson_2indep(
            count1, n1, count2, n2, low, upp, method=meth, compare=compare
        )
        assert tst2.statistic.shape == (2,)
        assert tst2.pvalue.shape == (2,)

        assert_allclose(tst2.statistic[0], tst0.statistic, rtol=1e-12)
        assert_allclose(tst2.pvalue[0], tst0.pvalue, rtol=1e-12)
        assert_allclose(tst2.statistic[1], tst1.statistic, rtol=1e-12)
        assert_allclose(tst2.pvalue[1], tst1.pvalue, rtol=1e-12)


def test_y_grid_regression():
    y_grid = arange(1000)

    _, pv = etest_poisson_2indep(60, 51477.5, 30, 54308.7, y_grid=y_grid)
    assert_allclose(pv, 0.000567261758250953, atol=1e-15)

    _, pv = etest_poisson_2indep(41, 28010, 15, 19017, y_grid=y_grid)
    assert_allclose(pv, 0.03782053187021494, atol=1e-15)

    _, pv = etest_poisson_2indep(1, 1, 1, 1, y_grid=[1])
    assert_allclose(pv, 0.1353352832366127, atol=1e-15)


def test_invalid_y_grid():
    # check y_grid validity
    with pytest.raises(ValueError) as e:
        etest_poisson_2indep(1, 1, 1, 1, y_grid=1)
    assert "y_grid" in str(e.value)


@pytest.mark.parametrize("convert", [list, np.asarray, pd.Series])
@pytest.mark.parametrize("compare", ["ratio", "diff"])
def test_y_grid_array_like(convert, compare):
    # for small counts the default grid is 0, 1, ..., 100
    expected = etest_poisson_2indep(10, 20, 15, 25, compare=compare)
    res = etest_poisson_2indep(
        10, 20, 15, 25, compare=compare, y_grid=convert(range(101))
    )
    assert_allclose(res, expected, rtol=1e-13)


@pytest.mark.parametrize(
    "y_grid",
    [arange(5)[:, None], arange(5)[None, :], np.array(3)],
    ids=["column", "row", "0d"],
)
def test_y_grid_rejects_non_1d(y_grid):
    with pytest.raises(ValueError, match="y_grid must have"):
        etest_poisson_2indep(1, 1, 1, 1, y_grid=y_grid)


@pytest.mark.parametrize(
    "compare, method", [("ratio", "etest"), ("ratio", "etest-wald"),
                        ("diff", "etest"), ("diff", "etest-wald")]
)
def test_poisson_2indep_etest_kwds(compare, method):
    # etest_kwds are passed on to etest_poisson_2indep. For these small counts
    # the default grid is 0, 1, ..., 100, a shorter grid truncates the
    # distribution and changes the p-value.
    method_etest = "wald" if method.endswith("wald") else "score"
    args = (10, 20, 15, 25)
    res_default = smr.test_poisson_2indep(*args, method=method, compare=compare)
    res = smr.test_poisson_2indep(
        *args, method=method, compare=compare,
        etest_kwds={"y_grid": np.arange(101)},
    )
    assert_allclose(res.pvalue, res_default.pvalue, rtol=1e-13)

    y_grid = np.arange(16)
    res = smr.test_poisson_2indep(
        *args, method=method, compare=compare, etest_kwds={"y_grid": y_grid}
    )
    expected = etest_poisson_2indep(
        *args, method=method_etest, compare=compare, y_grid=y_grid
    )
    assert_allclose([res.statistic, res.pvalue], expected, rtol=1e-13)
    assert res.pvalue < res_default.pvalue - 0.01


def test_poisson_power_2ratio():
    # power compared to PASS documentation

    rate1, rate2 = 2.2, 2.2
    nobs1, nobs2 = 95, 95
    # nobs_ratio = 1
    alpha = 0.025
    exposure = 2.5
    low, upp = 0.8, 1.25
    dispersion = 1

    # check power of equivalence test
    cases = [
        (1.9, 704, 704, 0.90012),
        (2.0, 246, 246, 0.90057),
        (2.2, 95, 95, 0.90039),
        (2.5, 396, 396, 0.90045),
    ]

    for case in cases:
        rate1, nobs1, nobs2, p = case
        pow_ = power_equivalence_poisson_2indep(
            rate1,
            rate2,
            nobs1,
            low,
            upp,
            nobs_ratio=nobs2 / nobs1,
            exposure=exposure,
            alpha=alpha,
            dispersion=dispersion,
        )
        assert_allclose(pow_, p, atol=5e-5)

        # compare other method_var for similar results
        pow_2 = power_equivalence_poisson_2indep(
            rate1,
            rate2,
            nobs1,
            low,
            upp,
            nobs_ratio=nobs2 / nobs1,
            exposure=exposure,
            alpha=alpha,
            method_var="score",
            dispersion=dispersion,
        )

        assert_allclose(pow_2, p, rtol=5e-3)

    # check power of onesided test, smaller with a margin
    # non-inferiority
    # alternative smaller H1: rate1 / rate2 < R
    cases = [
        (1.8, 29, 29, 0.90056),
        (1.9, 39, 39, 0.90649),
        (2.2, 115, 115, 0.90014),
        (2.4, 404, 404, 0.90064),
    ]

    low = 1.2
    for case in cases:
        rate1, nobs1, nobs2, p = case
        pow_ = power_poisson_ratio_2indep(
            rate1,
            rate2,
            nobs1,
            nobs_ratio=nobs2 / nobs1,
            exposure=exposure,
            value=low,
            alpha=0.025,
            dispersion=1,
            alternative="smaller",
        )

        assert_allclose(pow_, p, atol=5e-5)

        pow_ = power_poisson_ratio_2indep(
            rate1,
            rate2,
            nobs1,
            nobs_ratio=nobs2 / nobs1,
            exposure=exposure,
            value=low,
            alpha=0.05,
            dispersion=1,
            alternative="two-sided",
        )
        assert_allclose(pow_, p, atol=5e-5)

    # check size, power at null
    pow_ = power_poisson_ratio_2indep(
        rate1,
        rate2,
        nobs1,
        nobs_ratio=nobs2 / nobs1,
        exposure=exposure,
        value=rate1 / rate2,
        alpha=0.05,
        dispersion=1,
        alternative="two-sided",
    )
    assert_allclose(pow_, 0.05, atol=5e-5)

    # check power of onesided test, larger with a margin (superiority)
    # alternative larger H1: rate1 / rate2 > R
    # here I just reverse the case of smaller alternative

    cases = [
        (1.8, 29, 29, 0.90056),
        (1.9, 39, 39, 0.90649),
        (2.2, 115, 115, 0.90014),
        (2.4, 404, 404, 0.90064),
    ]

    rate1 = 2.2
    low = 1 / 1.2
    for case in cases:
        rate2, nobs1, nobs2, p = case
        pow_ = power_poisson_ratio_2indep(
            rate1,
            rate2,
            nobs1,
            nobs_ratio=nobs2 / nobs1,
            exposure=exposure,
            value=low,
            alpha=0.025,
            dispersion=1,
            alternative="larger",
        )
        assert_allclose(pow_, p, atol=5e-5)

        # compare other method_var for similar results
        pow_2 = power_poisson_ratio_2indep(
            rate1,
            rate2,
            nobs1,
            nobs_ratio=nobs2 / nobs1,
            exposure=exposure,
            value=low,
            alpha=0.025,
            method_var="score",
            dispersion=1,
            alternative="larger",
        )
        assert_allclose(pow_2, p, rtol=5e-3)

        pow_ = power_poisson_ratio_2indep(
            rate1,
            rate2,
            nobs1,
            nobs_ratio=nobs2 / nobs1,
            exposure=exposure,
            value=low,
            alpha=0.05,
            dispersion=1,
            alternative="two-sided",
        )
        assert_allclose(pow_, p, atol=5e-5)

        # compare other method_var for similar results
        pow_2 = power_poisson_ratio_2indep(
            rate1,
            rate2,
            nobs1,
            nobs_ratio=nobs2 / nobs1,
            exposure=exposure,
            value=low,
            alpha=0.05,
            method_var="score",
            dispersion=1,
            alternative="two-sided",
        )
        assert_allclose(pow_2, p, rtol=5e-3)


def test_power_poisson_equal():

    # Example from Chapter 436: Tests for the Difference Between Two Poisson
    # Rates
    # equality null H0: rate1 = rate2
    #
    # Power N1 N2 N rate1 rate2 diff(rate2-rate1) ratio(rate2/rate1) Alpha
    # 0.82566 8 6 14 10.00 15.00 5.00 1.5000 0.050
    #
    # "1" is reference group
    # we use group 2 reference

    nobs1, nobs2 = 6, 8
    nobs_ratio = nobs2 / nobs1
    rate1, rate2 = 15, 10

    pow_ = power_poisson_diff_2indep(
        rate1,
        rate2,
        nobs1,
        nobs_ratio=nobs_ratio,
        alpha=0.05,
        value=0,
        method_var="alt",
        alternative="larger",
        return_results=True,
    )
    assert_allclose(pow_.power, 0.82566, atol=5e-5)

    # This supports now nonzero value
    # example in table 1 of Stucke, Kieser (2013)
    # regression numbers but close to exact power in table

    pow_ = power_poisson_diff_2indep(
        0.6,
        0.6,
        97,
        3 / 2,
        value=0.3,
        alpha=0.025,
        alternative="smaller",
        method_var="score",
        return_results=True,
    )

    assert_allclose(pow_.power, 0.802596, atol=5e-5)

    pow_ = power_poisson_diff_2indep(
        0.6,
        0.6,
        128,
        2 / 3,
        value=0.3,
        alpha=0.025,
        alternative="smaller",
        method_var="score",
        return_results=True,
    )

    assert_allclose(pow_.power, 0.80194, atol=5e-5)


def test_power_negbin():

    # example from PASS ch. 468, last example Zhu 2016
    # Note, the table has wrong RU, does not correspond to text
    rate1, rate2 = 2.5, 2.5
    nobs1, nobs2 = 965, 965
    alpha = 0.05
    exposure = 0.9
    low, upp = 0.875, 1 / 0.875
    dispersion = 0.35

    pow1 = 0.90022
    pow_ = power_equivalence_neginb_2indep(
        rate1,
        rate2,
        nobs1,
        low,
        upp,
        nobs_ratio=nobs2 / nobs1,
        exposure=exposure,
        alpha=alpha,
        dispersion=dispersion,
        method_var="alt",
    )
    assert_allclose(pow_, pow1, atol=5e-5)

    nobs1, nobs2 = 966, 966

    pow1 = 0.90015
    pow_ = power_equivalence_neginb_2indep(
        rate1,
        rate2,
        nobs1,
        low,
        upp,
        nobs_ratio=nobs2 / nobs1,
        exposure=exposure,
        alpha=alpha,
        dispersion=dispersion,
        method_var="ftotal",
    )
    assert_allclose(pow_, pow1, atol=5e-5)

    pow1 = 0.90034
    pow_ = power_equivalence_neginb_2indep(
        rate1,
        rate2,
        nobs1,
        low,
        upp,
        nobs_ratio=nobs2 / nobs1,
        exposure=exposure,
        alpha=alpha,
        dispersion=dispersion,
        method_var="score",
    )
    assert_allclose(pow_, pow1, atol=5e-5)

    # test with unequal sample size agains R
    # R packages MKmisc and PASSED have only equality test, ratio=1, for negbin
    # package PASSED has same results as MKmisc but different signature
    # in R: treatment and control are reversed, theta = 1 / dispersion
    # > power_NegativeBinomial(n1 = 100, n2=50, mu1 = 0.5, mu2 = 0.3, theta=2,
    #   duration = 2, approach = 3))

    rate2, nobs2, rate1, nobs1, exposure = 0.3, 50, 0.5, 100, 2
    pow1 = 0.6207448
    pow_ = power_negbin_ratio_2indep(
        rate2,
        rate1,
        nobs2,
        nobs_ratio=nobs1 / nobs2,
        exposure=exposure,
        value=1,
        alpha=alpha,
        dispersion=0.5,
        alternative="two-sided",
        method_var="score",
        return_results=False,
    )
    assert_allclose(pow_, pow1, atol=5e-5)

    # flip nobs ratio
    pow1 = 0.5825763
    nobs1, nobs2 = nobs2, nobs1
    pow_ = power_negbin_ratio_2indep(
        rate2,
        rate1,
        nobs2,
        nobs_ratio=nobs1 / nobs2,
        exposure=exposure,
        value=1,
        alpha=alpha,
        dispersion=0.5,
        alternative="two-sided",
        method_var="score",
        return_results=False,
    )
    assert_allclose(pow_, pow1, atol=5e-5)

    # corner case poisson
    # > power_NegativeBinomial(n1 = 50, n2=100, mu1 = 0.5, mu2 = 0.3,
    #   theta=200000, duration = 2, approach = 3)
    pow1 = 0.7248956
    pow_ = power_negbin_ratio_2indep(
        rate2,
        rate1,
        nobs2,
        nobs_ratio=nobs1 / nobs2,
        exposure=exposure,
        value=1,
        alpha=alpha,
        dispersion=0,
        alternative="two-sided",
        method_var="score",
        return_results=False,
    )

    assert_allclose(pow_, pow1, atol=5e-5)

    pow_p = power_poisson_ratio_2indep(
        rate2,
        rate1,
        nobs2,
        nobs_ratio=nobs1 / nobs2,
        exposure=exposure,
        value=1,
        alpha=alpha,
        dispersion=1,
        alternative="two-sided",
        method_var="score",
        return_results=True,
    )

    assert_allclose(pow_p, pow1, atol=5e-5)
    assert_allclose(pow_p, pow_, rtol=1e-13)

    # test one-sided
    pow1 = 0.823889
    pow_ = power_negbin_ratio_2indep(
        rate2,
        rate1,
        nobs2,
        nobs_ratio=nobs1 / nobs2,
        exposure=exposure,
        value=1,
        alpha=alpha,
        dispersion=0,
        alternative="smaller",
        method_var="score",
        return_results=False,
    )

    pow_p = power_poisson_ratio_2indep(
        rate2,
        rate1,
        nobs2,
        nobs_ratio=nobs1 / nobs2,
        exposure=exposure,
        value=1,
        alpha=alpha,
        dispersion=1,
        alternative="smaller",
        method_var="score",
        return_results=True,
    )

    assert_allclose(pow_p, pow1, atol=5e-5)
    assert_allclose(pow_p, pow_, rtol=1e-13)

    # reverse 2 samples
    pow_ = power_negbin_ratio_2indep(
        rate1,
        rate2,
        nobs1,
        nobs_ratio=nobs2 / nobs1,
        exposure=exposure,
        value=1,
        alpha=alpha,
        dispersion=0,
        alternative="larger",
        method_var="score",
        return_results=False,
    )

    pow_p = power_poisson_ratio_2indep(
        rate1,
        rate2,
        nobs1,
        nobs_ratio=nobs2 / nobs1,
        exposure=exposure,
        value=1,
        alpha=alpha,
        dispersion=1,
        alternative="larger",
        method_var="score",
        return_results=True,
    )

    assert_allclose(pow_p, pow1, atol=5e-5)
    assert_allclose(pow_p, pow_, rtol=1e-13)


@pytest.mark.parametrize("count", [0, 1, 10, 100])
@pytest.mark.parametrize("exposure", [1, 10, 100, 1000])
@pytest.mark.parametrize("alpha", [0.01, 0.05, 0.1])
@pytest.mark.parametrize("method", method_names_poisson_1samp["confint"])
@pytest.mark.parametrize("alternative", ["larger", "smaller"])
def test_confint_poisson_alternative(count, exposure, method, alpha, alternative):
    # regression test
    two_sided_ci = confint_poisson(
        count, exposure, method=method, alpha=alpha * 2, alternative="two-sided"
    )
    one_sided_ci = confint_poisson(
        count, exposure, method=method, alpha=alpha, alternative=alternative
    )
    if alternative == "larger":
        two_sided_ci = (0, two_sided_ci[1])
        assert_allclose(one_sided_ci, two_sided_ci, rtol=1e-12)
    elif alternative == "smaller":
        two_sided_ci = (two_sided_ci[0], np.inf)
        assert_allclose(one_sided_ci, two_sided_ci, rtol=1e-12)


def test_poisson_invalid_alternative_raises():
    with pytest.raises(ValueError, match="alternative"):
        confint_poisson(5, 10, method="wald", alternative="not-a-real-alternative")
    with pytest.raises(ValueError, match="alternative"):
        tolerance_int_poisson(
            5, 10, method="wald", alternative="not-a-real-alternative"
        )
    with pytest.raises(ValueError, match="alternative"):
        confint_quantile_poisson(
            5, 10, prob=0.9, method="wald", alternative="not-a-real-alternative"
        )


def test_poisson_2indep_invalid_compare_raises():
    with pytest.raises(ValueError, match="compare"):
        smr.test_poisson_2indep(5, 10, 8, 10, method="wald", compare="not-a-compare")
    with pytest.raises(ValueError, match="compare"):
        etest_poisson_2indep(5, 10, 8, 10, method="score", compare="not-a-compare")
    with pytest.raises(ValueError, match="compare"):
        confint_poisson_2indep(5, 10, 8, 10, method="score", compare="not-a-compare")


@pytest.mark.parametrize("compare", ["ratio", "diff"])
def test_poisson_2indep_invalid_method_raises(compare):
    with pytest.raises(ValueError, match='method "not-a-method" not recognized'):
        smr.test_poisson_2indep(5, 10, 8, 10, method="not-a-method", compare=compare)
    with pytest.raises(ValueError, match='method "not-a-method" not recognized'):
        confint_poisson_2indep(
            5, 10, 8, 10, method="not-a-method", compare=compare
        )
    with pytest.raises(ValueError, match="method not recognized"):
        etest_poisson_2indep(5, 10, 8, 10, method="not-a-method", compare=compare)


@pytest.mark.parametrize("value", [None, 1.5])
def test_poisson_2indep_ratio_default_method(value):
    # the documented default method for the ratio is "score"
    res = smr.test_poisson_2indep(60, 514.775, 40, 543.087, value=value)
    res_score = smr.test_poisson_2indep(
        60, 514.775, 40, 543.087, value=value, method="score"
    )
    assert res.method == "score"
    assert_allclose(res.statistic, res_score.statistic, rtol=1e-13)
    assert_allclose(res.pvalue, res_score.pvalue, rtol=1e-13)


@pytest.mark.parametrize(
    "count1, exposure1, count2, exposure2",
    [
        (-5, 100, 3, 100),
        (5, 100, -3, 100),
    ],
)
def test_poisson_2indep_negative_count_raises(count1, exposure1, count2, exposure2):
    # negative event counts are impossible; previously they were silently
    # accepted and produced nan test statistics
    with pytest.raises(ValueError, match="count1 and count2 must be non-negative"):
        smr.test_poisson_2indep(count1, exposure1, count2, exposure2)


@pytest.mark.parametrize(
    "count1, exposure1, count2, exposure2",
    [
        (5, -100, 3, 100),
        (5, 100, 3, 0),
    ],
)
def test_poisson_2indep_nonpositive_exposure_raises(count1, exposure1, count2, exposure2):
    # exposures must be strictly positive; previously zero or negative
    # exposures silently produced meaningless results
    with pytest.raises(ValueError, match="exposure1 and exposure2 must be positive"):
        smr.test_poisson_2indep(count1, exposure1, count2, exposure2)


@pytest.mark.parametrize(
    "func, kwds",
    [
        (smr.etest_poisson_2indep, {"method": "score", "compare": "ratio"}),
        (smr.etest_poisson_2indep, {"method": "wald", "compare": "diff"}),
        (smr.confint_poisson_2indep, {"method": "score", "compare": "ratio"}),
        (smr.confint_poisson_2indep, {"method": "wald-log", "compare": "ratio"}),
        (smr.confint_poisson_2indep, {"method": "waldcc", "compare": "diff"}),
        (smr.confint_poisson_2indep, {"method": "mover", "compare": "diff"}),
    ],
)
@pytest.mark.parametrize(
    "count1, exposure1, count2, exposure2, message",
    [
        (-5, 100, 3, 100, "count1 and count2 must be non-negative"),
        (5, 100, -3, 100, "count1 and count2 must be non-negative"),
        (5, -100, 3, 100, "exposure1 and exposure2 must be positive"),
        (5, 100, 3, 0, "exposure1 and exposure2 must be positive"),
    ],
)
def test_poisson_2indep_other_functions_invalid_inputs_raise(
    func, kwds, count1, exposure1, count2, exposure2, message
):
    # etest_poisson_2indep and confint_poisson_2indep accepted the inputs that
    # test_poisson_2indep rejects and returned nan, inf or meaningless values
    with pytest.raises(ValueError, match=message):
        func(count1, exposure1, count2, exposure2, **kwds)
    # arrays are checked elementwise
    with pytest.raises(ValueError, match=message):
        func(
            np.array([count1, 4]),
            np.array([exposure1, 90]),
            np.array([count2, 6]),
            np.array([exposure2, 100]),
            **kwds,
        )


@pytest.mark.parametrize("count1, count2", [(0, 5), (5, 0), (0, 0)])
@pytest.mark.parametrize("convert", [int, np.int64, np.asarray])
def test_confint_poisson_2indep_wald_log_zero_count_raises(count1, count2, convert):
    # The wald-log interval is exp(log(ratio) +- crit * sqrt(1/count1 +
    # 1/count2)), undefined for a zero count. Python ints used to raise a
    # ZeroDivisionError and NumPy ints to return a nan limit with
    # RuntimeWarnings.
    match = "count1 and count2 must be positive with method 'wald-log'"
    with pytest.raises(ValueError, match=match):
        confint_poisson_2indep(
            convert(count1), 20, convert(count2), 30, method="wald-log"
        )


def test_confint_poisson_2indep_wald_log_closed_form():
    # positive counts, also in arrays, are unchanged
    count1, count2 = np.array([1, 4, 12]), np.array([7, 6, 3])
    crit = stats.norm.isf(0.05)
    log_ratio = np.log(count1 / 20) - np.log(count2 / 30)
    half = crit * np.sqrt(1 / count1 + 1 / count2)
    expected = np.exp([log_ratio - half, log_ratio + half])
    ci = confint_poisson_2indep(count1, 20, count2, 30, method="wald-log", alpha=0.1)
    assert_allclose(ci, expected, rtol=1e-13)
    ci = confint_poisson_2indep(1, 20, 7, 30, method="wald-log", alpha=0.1)
    assert_allclose(ci, expected[:, 0], rtol=1e-13)


@pytest.mark.parametrize("compare", ["ratio", "diff"])
def test_poisson_2indep_other_functions_zero_counts_valid(compare):
    # zero counts are valid, only negative counts and non-positive exposures
    # are rejected
    _, pvalue = smr.etest_poisson_2indep(0, 100, 3, 100, compare=compare)
    assert 0 < pvalue < 1
    low, upp = smr.confint_poisson_2indep(0, 100, 3, 100, compare=compare)
    assert low < upp


@pytest.mark.parametrize(
    "method, alternative, expected",
    [
        ("exact-cond", "two-sided", 1.0),
        ("exact-cond", "larger", 1.0),
        ("exact-cond", "smaller", 1.0),
        ("cond-midp", "two-sided", 0.5),
        ("cond-midp", "larger", 0.5),
        ("cond-midp", "smaller", 0.5),
    ],
)
@pytest.mark.parametrize("count1, count2", [(0, 0), (np.nan, 2)])
def test_poisson_2indep_exact_cond_without_events(
    count1, count2, method, alternative, expected
):
    # Without any event the conditional distribution has the single outcome 0.
    # R: poisson.test(c(0, 0), c(20, 30)) gives 1, exactci::poisson.exact with
    # midp=TRUE and tsmethod="minlike" gives 0.5. A missing count gives nan.
    if np.isnan(count1):
        expected = np.nan
    kwds = {"method": method, "alternative": alternative}
    res = smr.test_poisson_2indep(count1, 20, count2, 30, **kwds)
    assert_allclose(res.pvalue, expected, rtol=1e-15)
    assert_equal(res.statistic, np.nan)

    # the other elements of an array are not changed
    res = smr.test_poisson_2indep(
        np.array([count1, 3]), 20, np.array([count2, 5]), 30, **kwds
    )
    single = smr.test_poisson_2indep(3, 20, 5, 30, **kwds)
    assert_allclose(res.pvalue, [expected, single.pvalue], rtol=1e-13)


@pytest.mark.parametrize("method", ["exact-cond", "cond-midp"])
@pytest.mark.parametrize("name", ["exposure1", "exposure2", "value"])
def test_poisson_2indep_exact_cond_missing_value(name, method):
    # a missing exposure or value raised "p must be in range [0,1]", 0.15.0
    # returned a nan p-value
    kwds = {"exposure1": 20.0, "exposure2": 30.0, "value": 1.0}
    complete = smr.test_poisson_2indep(3, count2=5, method=method, **kwds)
    kwds[name] = np.array([np.nan, kwds[name]])
    res = smr.test_poisson_2indep(3, count2=5, method=method, **kwds)
    assert_allclose(res.pvalue, [np.nan, complete.pvalue], rtol=1e-13)

    kwds[name] = np.nan
    res = smr.test_poisson_2indep(3, count2=5, method=method, **kwds)
    assert_equal(res.pvalue, np.nan)


@pytest.mark.parametrize("method, tost", [("exact-cond", 1), ("cond-midp", 0.5)])
def test_poisson_2indep_exact_cond_interval_without_events(method, tost):
    # used to raise because the binomial test needs at least one trial
    res = smr.tost_poisson_2indep(0, 20, 0, 30, 0.8, 1.25, method=method)
    assert_allclose(res.pvalue, tost, rtol=1e-15)


def test_nonequivalence_exact_cond_without_events():
    # twice the smaller one-sided p-value: 1 for cond-midp, for exact-cond it
    # would be 2, which still raises
    res = nonequivalence_poisson_2indep(0, 20, 0, 30, 0.8, 1.25, method="cond-midp")
    assert_allclose(res.pvalue, 1, rtol=1e-15)
    with pytest.raises(ValueError, match="both are zero"):
        nonequivalence_poisson_2indep(0, 20, 0, 30, 0.8, 1.25, method="exact-cond")


@pytest.mark.parametrize(
    "count1, exposure1, count2, exposure2, prop_low, prop_upp",
    [
        (0, 20, 5, 30, 0.0, 0.434482464783175),
        (5, 20, 0, 30, 0.565517535216825, 1.0),
        (0, 100, 3, 100, 0.0, 0.561497031755045),
        (3, 100, 0, 100, 0.438502968244955, 1.0),
        (2, 20, 5, 30, 0.0822189240040568, 0.641065548167381),
        (0, 20, 0, 30, 0.0, 1.0),
    ],
)
def test_confint_poisson_2indep_ratio_score_wilson(
    count1, exposure1, count2, exposure2, prop_low, prop_upp
):
    # Given the total count, count1 is binomial with p = r_d / (1 + r_d),
    # r_d = ratio * exposure1 / exposure2, and the score test of the ratio is
    # the score test of p. The score interval of the ratio is the Wilson
    # interval of p transformed by ratio = exposure2 / exposure1 * p / (1 - p).
    # A zero count has lower limit 0 or upper limit inf, both limits used to
    # be at the limit that exists.
    # R 4.6.2: prop.test(count1, count1 + count2, correct = FALSE)$conf.int,
    # and (0, 1) for count1 = count2 = 0
    prop = np.array([prop_low, prop_upp])
    with np.errstate(divide="ignore"):
        expected = exposure2 / exposure1 * prop / (1 - prop)
    ci = confint_poisson_2indep(
        count1, exposure1, count2, exposure2, method="score", compare="ratio"
    )
    # The limits were found by fmin with xtol=1e-8, rtol=1e-6 was needed. fmin
    # also stepped to negative ratios, which gave RuntimeWarnings for count2 = 0
    assert_allclose(ci, expected, rtol=1e-10)


def _invert_on_grid(pvalue, x_est, grid, alpha):
    # Limits of the part of the set {x : pvalue(x) > alpha} that contains the
    # estimate x_est, located on a dense grid and refined by bisection. A
    # limit is -inf or inf if the set reaches the end of the grid.
    inside = pvalue(grid) > alpha
    out_low = np.flatnonzero(~inside & (grid < x_est))
    out_upp = np.flatnonzero(~inside & (grid > x_est))

    def bisect(x_in, x_out):
        for _ in range(200):
            x_mid = (x_in + x_out) / 2
            if pvalue(x_mid) > alpha:
                x_in = x_mid
            else:
                x_out = x_mid
        return x_in

    if out_low.size == 0:
        low = -np.inf
    else:
        low = bisect(grid[out_low[-1] + 1], grid[out_low[-1]])
    if out_upp.size == 0:
        upp = np.inf
    else:
        upp = bisect(grid[out_upp[0] - 1], grid[out_upp[0]])
    return low, upp


@pytest.mark.parametrize(
    "compare, method, counts, alpha",
    [
        # score-log, (0.0713, 1.8286) before #11473; the p-value is 0.148 at
        # 0.0713 and above 0.1 for all lower ratios
        ("ratio", "score-log", (3, 20, 7, 30), 0.1),
        ("ratio", "score-log", (12, 10, 20, 10), 0.05),
        ("ratio", "score", (3, 20, 7, 30), 0.1),
        ("ratio", "score", (60, 51477.5, 30, 54308.7), 0.05),
        ("ratio", "score", (1, 100, 2, 0.1), 0.05),
        ("ratio", "score", (1, 10000, 2, 0.1), 0.05),
        ("ratio", "score", (1, 100, 0, 0.1), 0.05),
        ("ratio", "score", (0, 100, 2, 0.1), 0.01),
        # a 40% interval, the test rejects the estimate with 0.5 added to
        # the zero count
        ("ratio", "score", (0, 100, 2, 0.1), 0.6),
        ("ratio", "score", (1, 100, 0, 0.1), 0.6),
        ("diff", "score", (3, 20, 7, 30), 0.1),
        ("diff", "score", (60, 51.4775, 30, 54.3087), 0.05),
        ("diff", "score", (1, 100, 1, 1), 0.05),
        # (-0.728, 0.111) contained 0, where the p-value is 6e-45
        ("diff", "score", (2, 2000, 2, 10), 0.05),
        ("diff", "score", (7, 12.8, 3, 0.064), 0.01),
        ("diff", "score", (2, 4.5, 1, 1600), 0.01),
        ("diff", "score", (1, 100, 0, 1), 0.05),
        ("diff", "score", (0, 10, 1, 0.1), 0.05),
    ],
)
def test_confint_poisson_2indep_inverted_grid(compare, method, counts, alpha):
    # The interval is the set of values that test_poisson_2indep does not
    # reject, the part of it that contains the estimate, here found on a
    # dense grid and refined by bisection. The score p-value is 1 at the
    # estimate and decreases on both sides; the score-log p-value goes back
    # to 1 for ratio -> 0 and ratio -> inf.
    # The fmin inversion of the score test stopped where (pvalue - alpha)**2
    # is flat: for counts (1, 100, 1, 1) the 'diff' interval was
    # (-5.655, 1.411) with pvalue 0 at 1.411, the upper limit is -0.166. For
    # a ratio of order 1e-5, its absolute xtol=1e-8 gave relative errors of
    # 1e-5 to 1e-3.
    count1, exposure1, count2, exposure2 = counts
    rate1, rate2 = count1 / exposure1, count2 / exposure2

    if compare == "ratio":
        # x = log(ratio), the estimate is -inf for count1 = 0 and inf for
        # count2 = 0
        if count1 > 0 and count2 > 0:
            x_est = np.log(rate1 / rate2)
        else:
            x_est = -np.inf if count1 == 0 else np.inf
        grid = np.log(exposure2 / exposure1) + np.linspace(-50, 50, 100000)

        def value(x):
            return np.exp(x)

    else:
        x_est = rate1 - rate2
        # a symmetric grid around the estimate, finer close to it
        scale = np.sqrt((count1 + 1) / exposure1**2 + (count2 + 1) / exposure2**2)
        grid = x_est + scale * np.sinh(np.linspace(-25, 25, 100000))

        def value(x):
            return x

    def pvalue(x):
        return smr.test_poisson_2indep(
            *counts, value=value(x), method=method, compare=compare
        ).pvalue

    expected = [value(x) for x in _invert_on_grid(pvalue, x_est, grid, alpha)]
    ci = confint_poisson_2indep(*counts, method=method, compare=compare, alpha=alpha)
    assert_allclose(ci, expected, rtol=1e-9)
    # finite limits are roots of pvalue = alpha
    for x in ci:
        if 0 < abs(x) < np.inf:
            assert_allclose(pvalue(np.log(x) if compare == "ratio" else x), alpha)


@pytest.mark.parametrize("exposures", [(100, 1), (1, 100), (3.5, 1.4)])
@pytest.mark.parametrize("alpha", [0.1, 0.05, 0.01])
def test_confint_poisson_2indep_diff_score_zero_counts(exposures, alpha):
    # With count1 = count2 = 0 the constrained MLE of the rates are (d, 0)
    # for a difference d > 0 and (0, -d) for d < 0, the score statistic is
    # -sqrt(d * exposure1) and sqrt(-d * exposure2), and the interval is
    # (-crit**2 / exposure2, crit**2 / exposure1). The statistic is 0 / 0 at
    # the estimate 0. The fmin inversion returned the upper limit 1.386 for
    # exposures (100, 1) at all three alphas, the limits are 0.027 to 0.066.
    exposure1, exposure2 = exposures
    crit = stats.norm.isf(alpha / 2)
    # test_poisson_2indep warns about the observed ratio 0 / 0 at every value
    with np.errstate(invalid="ignore"):
        ci = confint_poisson_2indep(
            0, exposure1, 0, exposure2, method="score", compare="diff", alpha=alpha
        )
    assert_allclose(ci, (-(crit**2) / exposure2, crit**2 / exposure1), rtol=1e-10)


@pytest.mark.parametrize(
    "method, compare", [("score", "ratio"), ("score", "diff"), ("score-log", "ratio")]
)
def test_confint_poisson_2indep_inversion_vectorized(method, compare):
    # The numerical inversion raised an error for more than one element. The
    # limits have the broadcast shape of the arguments and are those of the
    # scalar arguments, also for zero counts with 'score'.
    zero = 0 if method == "score" else 1
    args = (np.array([[3], [zero], [12]]), 20.0, [zero, 8], np.array([30.0, 25.0]))
    alpha = np.array([0.05, 0.1])
    kwds = {"method": method, "compare": compare}
    # test_poisson_2indep warns about the observed ratio 0 / 0
    with np.errstate(invalid="ignore", divide="ignore"):
        ci = confint_poisson_2indep(*args, alpha=alpha, **kwds)
        arrays = np.broadcast_arrays(*args, alpha)
        expected = [
            confint_poisson_2indep(*values[:4], alpha=values[4], **kwds)
            for values in zip(*(x.ravel() for x in arrays), strict=True)
        ]
    assert np.shape(ci) == (2, 3, 2)
    assert_equal(np.reshape(ci, (2, -1)).T, expected)
    # Series give Series limits with their index
    index = pd.Index(["a", "b"], name="group")
    ci = confint_poisson_2indep(
        pd.Series([3, 12], index=index), 20.0, pd.Series([7, 8], index=index), 30.0,
        **kwds,
    )
    for bound, i in zip(ci, (0, 1), strict=True):
        assert isinstance(bound, pd.Series)
        assert bound.index.equals(index)
        assert_equal(
            bound.to_numpy(),
            [confint_poisson_2indep(c1, 20.0, c2, 30.0, **kwds)[i]
             for c1, c2 in [(3, 7), (12, 8)]],
        )


def test_power_2indep_invalid_method_var_raises():
    with pytest.raises(ValueError, match="method_var"):
        power_poisson_ratio_2indep(
            rate1=2, rate2=1, nobs1=20, method_var="not-a-method-var"
        )
    with pytest.raises(ValueError, match="method_var"):
        power_equivalence_poisson_2indep(
            rate1=2, rate2=1, nobs1=20, low=0.5, upp=2,
            method_var="not-a-method-var",
        )
    with pytest.raises(ValueError, match="method_var"):
        power_negbin_ratio_2indep(
            rate1=2, rate2=1, nobs1=20, method_var="not-a-method-var"
        )
    with pytest.raises(ValueError, match="method_var"):
        power_equivalence_neginb_2indep(
            rate1=2, rate2=1, nobs1=20, low=0.5, upp=2,
            method_var="not-a-method-var",
        )


@pytest.mark.parametrize("method_var", ["not-a-method-var", "Alt", "ftotal"])
def test_power_poisson_diff_invalid_method_var_raises(method_var):
    # values other than "score" and "alt" were silently treated as "score"
    with pytest.raises(ValueError, match="method_var"):
        power_poisson_diff_2indep(0.1, 0.15, 300, method_var=method_var)


def test_power_poisson_diff_method_var_alt():
    # with method_var="alt" the variance under the null is the variance at
    # the rates of the alternative, rate1 + rate2 / nobs_ratio per nobs1,
    # closed form of the two-sided power
    rate1, rate2, nobs1, nobs_ratio, value = 0.1, 0.15, 300, 2.0, 0.01
    std = np.sqrt(rate1 + rate2 / nobs_ratio)
    shift = (rate1 - rate2 - value) * np.sqrt(nobs1) / std
    crit = stats.norm.isf(0.025)
    expected = stats.norm.sf(crit - shift) + stats.norm.cdf(-crit - shift)
    res = power_poisson_diff_2indep(
        rate1, rate2, nobs1, nobs_ratio=nobs_ratio, value=value, method_var="alt"
    )
    assert_allclose(res.power, expected, rtol=1e-12)
    assert_allclose(res.std_null, std, rtol=1e-13)
    res_score = power_poisson_diff_2indep(
        rate1, rate2, nobs1, nobs_ratio=nobs_ratio, value=value
    )
    assert abs(res_score.power - res.power) > 1e-3


@pytest.mark.parametrize(
    "alias,canonical", [("2s", "two-sided"), ("l", "larger"), ("s", "smaller")]
)
def test_etest_poisson_2indep_alternative_deprecated_alias(alias, canonical):
    # undocumented short forms still work but warn, and are equivalent to
    # spelling out the documented alternative
    with pytest.warns(FutureWarning, match="is a deprecated alias"):
        alias_result = etest_poisson_2indep(60, 51477.5, 30, 54308.7, alternative=alias)
    canonical_result = etest_poisson_2indep(
        60, 51477.5, 30, 54308.7, alternative=canonical
    )
    assert_allclose(alias_result, canonical_result)

    with pytest.raises(ValueError, match="alternative must be one of"):
        etest_poisson_2indep(60, 51477.5, 30, 54308.7, alternative="bogus")


@pytest.mark.parametrize("count", [-5, np.array([1, -2])])
def test_test_poisson_negative_count(count):
    # negative counts used to flow through the arithmetic silently, e.g.
    # returning a nan statistic from the wald path
    with pytest.raises(ValueError, match="count must be non-negative"):
        smr.test_poisson(count, 10, 0.3, method="wald")


@pytest.mark.parametrize("method", ["wald", "score", "exact-c"])
def test_test_poisson_result_types(method):
    # The arguments are validated as arrays but used as they are, so that the
    # attributes of the result have the types of the arguments
    res = smr.test_poisson(10, 2, 4.0, method=method)
    assert res.nobs == 2
    assert type(res.nobs) is int
    assert is_python_float(res.rate)
    assert_allclose(res.rate, 5.0, rtol=1e-14)

    index = pd.Index(["a", "b", "c"], name="group")
    count = pd.Series([10, 12, 9], index=index)
    nobs = pd.Series([2.0, 3.0, 2.5], index=index)
    res = smr.test_poisson(count, nobs, 4.0, method=method)
    for attr in ["rate", "nobs"]:
        assert isinstance(getattr(res, attr), pd.Series)
        assert getattr(res, attr).index.equals(index)
    assert_allclose(res.rate, [5.0, 4.0, 3.6], rtol=1e-14)
    assert_allclose(res.nobs, [2.0, 3.0, 2.5], rtol=1e-14)

    # the values do not depend on the container
    res_arr = smr.test_poisson(
        count.to_numpy(), nobs.to_numpy(), 4.0, method=method
    )
    assert_allclose(res.statistic, res_arr.statistic, rtol=1e-13)
    assert_allclose(res.pvalue, res_arr.pvalue, rtol=1e-13)
    res_list = smr.test_poisson([10, 12, 9], [2.0, 3.0, 2.5], 4.0, method=method)
    assert_allclose(res_list.statistic, res_arr.statistic, rtol=1e-13)
    assert_allclose(res_list.pvalue, res_arr.pvalue, rtol=1e-13)
    assert_allclose(res_list.nobs, [2.0, 3.0, 2.5], rtol=1e-14)


@pytest.mark.parametrize("dispersion", [0.5, 2.5])
def test_test_poisson_waldccv_dispersion(dispersion):
    # waldccv adds 0.5 to the count in the variance, which quasi-Poisson
    # scales by the dispersion; dispersion different from 1 used to raise
    count, nobs, value = 12, 20.0, 0.4
    rate = count / nobs
    z = (rate - value) / np.sqrt(dispersion * (rate + 0.5 / nobs) / nobs)
    res = smr.test_poisson(
        count, nobs, value, method="waldccv", dispersion=dispersion
    )
    assert_allclose(res.statistic, z, rtol=1e-13)
    assert_allclose(res.pvalue, 2 * stats.norm.sf(abs(z)), rtol=1e-12)
    res1 = smr.test_poisson(count, nobs, value, method="waldccv")
    assert_allclose(res.statistic * np.sqrt(dispersion), res1.statistic, rtol=1e-13)
    # "waldcc" is not a method, the check of the dispersion listed it instead
    # of "waldccv"
    with pytest.raises(ValueError, match="excess dispersion only supported"):
        smr.test_poisson(count, nobs, value, method="waldcc", dispersion=2)


@pytest.mark.parametrize("nobs", [0, -10])
def test_test_poisson_bad_exposure(nobs):
    # a zero exposure used to leak a bare ZeroDivisionError and a negative
    # exposure silently produced a nonsense statistic
    with pytest.raises(ValueError, match="nobs must be positive"):
        smr.test_poisson(5, nobs, 0.3, method="wald")


def test_test_poisson_negative_value():
    with pytest.raises(ValueError, match="value must be non-negative"):
        smr.test_poisson(5, 10, -0.3, method="score")


def test_test_poisson_invalid_options_raise():
    with pytest.raises(ValueError, match="method needs to be specified"):
        smr.test_poisson(5, 10, 0.3)
    with pytest.raises(ValueError, match="unknown method"):
        smr.test_poisson(5, 10, 0.3, method="not-a-method")
    with pytest.raises(ValueError, match="alternative should be"):
        smr.test_poisson(5, 10, 0.3, method="exact-c", alternative="not-an-alt")
    with pytest.raises(ValueError, match="excess dispersion only supported"):
        smr.test_poisson(5, 10, 0.3, method="sqrt", dispersion=2)


@pytest.mark.parametrize("method", ["wald", "score"])
@pytest.mark.parametrize("alternative", ["two-sided", "larger", "smaller"])
def test_test_poisson_dispersion(method, alternative):
    # quasi-Poisson: the variance of the count is dispersion * mean, closed
    # form of the z statistic with the variance at the estimated rate (wald)
    # or at the rate under the null (score)
    count, nobs, value, dispersion = 12, 20.0, 0.4, 2.5
    rate = count / nobs
    var_rate = rate if method == "wald" else value
    z = (rate - value) / np.sqrt(dispersion * var_rate / nobs)
    pvalue = {
        "two-sided": 2 * stats.norm.sf(abs(z)),
        "larger": stats.norm.sf(z),
        "smaller": stats.norm.cdf(z),
    }[alternative]
    res = smr.test_poisson(
        count, nobs, value, method=method, alternative=alternative,
        dispersion=dispersion,
    )
    assert_allclose(res.statistic, z, rtol=1e-13)
    assert_allclose(res.pvalue, pvalue, rtol=1e-12)


@pytest.mark.parametrize(
    "fn, kwargs",
    [
        (smr.power_poisson_ratio_2indep, {}),
        (smr.power_poisson_diff_2indep, {}),
        (smr.power_negbin_ratio_2indep, {"dispersion": 0.5}),
        (smr.power_equivalence_poisson_2indep, {"low": 0.5, "upp": 2}),
        (smr.power_equivalence_neginb_2indep, {"low": 0.5, "upp": 2, "dispersion": 0.5}),
    ],
)
def test_power_functions_invalid_inputs_raises(fn, kwargs):
    # impossible nobs1 and alpha previously returned nan power silently
    with pytest.raises(ValueError, match="nobs1 must be positive"):
        fn(2, 1, -5, **kwargs)
    with pytest.raises(ValueError, match="alpha must be in the range"):
        fn(2, 1, 20, alpha=2, **kwargs)


@pytest.mark.parametrize(
    "fn, kwargs",
    [
        (smr.power_poisson_ratio_2indep, {}),
        (smr.power_poisson_diff_2indep, {}),
        (smr.power_poisson_diff_2indep, {"method_var": "alt"}),
        (smr.power_negbin_ratio_2indep, {"dispersion": 0.5}),
        (smr.power_equivalence_poisson_2indep, {"low": 0.5, "upp": 2}),
        (smr.power_equivalence_neginb_2indep, {"low": 0.5, "upp": 2, "dispersion": 0.5}),
    ],
)
def test_power_functions_nonpositive_rates_raise(fn, kwargs):
    # A zero or negative rate returned nan with RuntimeWarnings, and
    # power_poisson_diff_2indep returned a power for a zero rate
    kwargs = {"return_results": False, **kwargs}
    bad_rates = [
        (0, 1.0),
        (1.0, 0),
        (-1.0, 1.0),
        (1.0, -0.5),
        (np.array([0.5, 0.0]), 1.0),
        ([1.0, 2.0], [1.0, -1.0]),
    ]
    for rate1, rate2 in bad_rates:
        with pytest.raises(ValueError, match="rate1 and rate2 must be positive"):
            fn(rate1, rate2, 20, **kwargs)
    # positive rates give the same power in an array as one at a time
    rate1 = np.array([0.5, 1.0, 2.0])
    res = fn(rate1, 1.0, 20, **kwargs)
    assert_allclose(res, [fn(r, 1.0, 20, **kwargs) for r in rate1], rtol=1e-13)
    assert np.all((res >= 0) & (res <= 1))


@pytest.mark.parametrize("method", ["wald", "score", "exact-c", "sqrt"])
def test_confint_poisson_invalid_inputs_raises(method):
    # negative counts and exposures previously returned nan bounds, and
    # out-of-range alpha silently produced lower > upper intervals
    with pytest.raises(ValueError, match="count must be non-negative"):
        smr.confint_poisson(-1, 10, method=method)
    with pytest.raises(ValueError, match="exposure must be positive"):
        smr.confint_poisson(5, 0, method=method)
    with pytest.raises(ValueError, match="alpha must be in the range"):
        smr.confint_poisson(5, 10, method=method, alpha=1.5)


def test_confint_poisson_invalid_method_raises():
    with pytest.raises(ValueError, match="method needs to be specified"):
        smr.confint_poisson(5, 10)
    with pytest.raises(ValueError, match="unknown method"):
        smr.confint_poisson(5, 10, method="not-a-method")


def test_confint_poisson_exact_zero_count_array():
    # the lower limit for a zero count is 0 also in an array of counts
    # R 4.6.2: poisson.test(0, 10)$conf.int and poisson.test(3, 10)$conf.int
    # 0.000000000000000 0.368887945411394
    # 0.0618672122895602 0.876727306974232
    low, upp = smr.confint_poisson(np.array([0, 3]), 10, method="exact-c")
    assert_equal(low[0], 0)
    assert_allclose(low[1], 0.0618672122895602, rtol=1e-12)
    assert_allclose(upp, [0.368887945411394, 0.876727306974232], rtol=1e-12)


@pytest.mark.parametrize(
    "count, exposure, alpha, low, upp",
    [
        # R 4.6.2, ratesci 1.1.1: jeffreysci(count, exposure, distrib = "poi",
        # level = 1 - alpha)$estimates. The lower limit is 0 for count 0.
        (0, 1, 0.05, 0.0, 2.51194309365744),
        (0, 2.5, 0.05, 0.0, 1.00477723746298),
        (0, 10, 0.05, 0.0, 0.251194309365744),
        (0, 400, 0.05, 0.0, 0.00627985773414361),
        (0, 10, 0.1, 0.0, 0.192072941034706),
        (1, 1, 0.05, 0.107897641311949, 4.67420180224807),
        (1, 10, 0.05, 0.0107897641311949, 0.467420180224807),
        (3, 10, 0.05, 0.0844934590338678, 0.800638213731466),
    ],
)
def test_confint_poisson_jeffreys_r(count, exposure, alpha, low, upp):
    # atol=0 so that the lower limit of 0 must be exactly 0
    ci = confint_poisson(count, exposure, method="jeffreys", alpha=alpha)
    assert_allclose(ci, (low, upp), rtol=1e-12, atol=0)


@pytest.mark.parametrize("alternative", ["larger", "smaller"])
def test_confint_poisson_jeffreys_zero_count_one_sided(alternative):
    # R 4.6.2, ratesci 1.1.1: jeffreysci(0, 10, distrib = "poi",
    # level = 0.9)$estimates, the two-sided limits at alpha = 0.1, is the one
    # sided limit at alpha = 0.05
    ci = confint_poisson(
        0, 10, method="jeffreys", alpha=0.05, alternative=alternative
    )
    expected = {"larger": (0.0, 0.192072941034706), "smaller": (0.0, np.inf)}
    assert_allclose(ci, expected[alternative], rtol=1e-12, atol=0)


@pytest.mark.parametrize(
    "dtype",
    [bool, np.int8, np.uint8, np.intp, np.float32, np.float64],
    ids=lambda dt: np.dtype(dt).name,
)
@pytest.mark.parametrize("container", [np.asarray, list, pd.Series])
def test_confint_poisson_jeffreys_zero_count_array(container, dtype):
    # the lower limit of the zero count is 0 and the others are unchanged, in
    # arrays of counts of every dtype; float32 counts keep single precision
    count = container(np.array([0, 1], dtype=dtype))
    low, upp = confint_poisson(count, 10, method="jeffreys")
    rtol = 1e-6 if dtype is np.float32 else 1e-12
    assert_allclose(low, [0.0, 0.0107897641311949], rtol=rtol, atol=0)
    assert_allclose(upp, [0.251194309365744, 0.467420180224807], rtol=rtol, atol=0)
    if container is pd.Series:
        assert isinstance(low, pd.Series)
        assert low.index.equals(count.index)


def test_tolerance_int_poisson_invalid_inputs_raises():
    with pytest.raises(ValueError, match="count must be non-negative"):
        smr.tolerance_int_poisson(-1, 10, prob=0.9, method="wald")
    with pytest.raises(ValueError, match="exposure must be positive"):
        smr.tolerance_int_poisson(5, 0, prob=0.9, method="wald")
    with pytest.raises(ValueError, match="prob must be in the range"):
        smr.tolerance_int_poisson(5, 10, prob=1.5, method="wald")
    with pytest.raises(ValueError, match="alpha must be in the range"):
        smr.tolerance_int_poisson(5, 10, prob=0.9, method="wald", alpha=2)


def test_confint_quantile_poisson_invalid_inputs_raises():
    with pytest.raises(ValueError, match="count must be non-negative"):
        smr.confint_quantile_poisson(-1, 10, prob=0.5, method="exact-c")
    with pytest.raises(ValueError, match="exposure must be positive"):
        smr.confint_quantile_poisson(5, 0, prob=0.5, method="exact-c")
    with pytest.raises(ValueError, match="prob must be in the range"):
        smr.confint_quantile_poisson(5, 10, prob=0, method="exact-c")
    with pytest.raises(ValueError, match="alpha must be in the range"):
        smr.confint_quantile_poisson(5, 10, prob=0.5, method="exact-c", alpha=1.5)


def test_power_equivalence_neginb_negative_dispersion_raises():
    # a negative dispersion coefficient silently produced a negative power
    with pytest.raises(ValueError, match="dispersion must be non-negative"):
        power_equivalence_neginb_2indep(
            0.1, 0.15, 100, low=0.1, upp=0.3, dispersion=-0.01
        )

    # dispersion = 0 is the documented Poisson limiting case and stays valid
    p = power_equivalence_neginb_2indep(
        0.1, 0.15, 100, low=0.1, upp=0.3, dispersion=0.0, return_results=False
    )
    assert np.isfinite(p)


def test_power_ratio_negative_dispersion_raises():
    # negative dispersion made the standard errors NaN and power NaN
    # without an error
    with pytest.raises(ValueError, match="dispersion must be non-negative"):
        power_poisson_ratio_2indep(0.1, 0.15, nobs1=100, dispersion=-1.0)
    with pytest.raises(ValueError, match="dispersion must be non-negative"):
        power_negbin_ratio_2indep(0.1, 0.15, nobs1=100, dispersion=-0.01)

    # dispersion = 0 is the documented Poisson limiting case and stays valid
    p = power_negbin_ratio_2indep(
        0.1, 0.15, nobs1=100, value=1.0, dispersion=0.0, return_results=False
    )
    assert np.isfinite(p)

    # default dispersion keeps working
    p = power_poisson_ratio_2indep(
        0.1, 0.15, nobs1=100, value=1.0, return_results=False
    )
    assert np.isfinite(p)


def test_power_equivalence_poisson_invalid_interval_raises():
    # an inverted equivalence interval previously returned a negative
    # "power" without an error
    args = (0.1, 0.15, 100)
    kwds = dict(nobs_ratio=1, exposure=1, alpha=0.05)

    with pytest.raises(ValueError, match="low <= upp"):
        power_equivalence_poisson_2indep(*args, low=0.3, upp=0.1, **kwds)
    with pytest.raises(ValueError, match="low <= upp"):
        power_equivalence_neginb_2indep(
            *args, low=0.3, upp=0.1, dispersion=0.01, **kwds
        )

    # low == upp remains a valid point null
    p = power_equivalence_poisson_2indep(
        *args, low=0.2, upp=0.2, return_results=False, **kwds
    )
    assert np.isfinite(p)


EQUIVALENCE_POWERS = [
    (power_equivalence_poisson_2indep, {}),
    (power_equivalence_neginb_2indep, {"dispersion": 0.5}),
]


@pytest.mark.parametrize("func, kwds", EQUIVALENCE_POWERS)
@pytest.mark.parametrize(
    "low, upp",
    [
        (-0.5, 1.5),
        (-2.0, -1.0),
        (np.nan, 1.5),
        (0.8, np.nan),
        ([0.8, -0.1], 1.25),
        (0.8, [1.25, np.nan]),
    ],
)
def test_power_equivalence_margins_invalid(func, kwds, low, upp):
    # a negative margin returned nan with RuntimeWarnings, and a NaN margin
    # raised the error for low > upp
    match = "margins of the equivalence interval must be non-negative and not NaN"
    with pytest.raises(ValueError, match=match):
        func(1.0, 1.1, 100, low, upp, **kwds)


@pytest.mark.filterwarnings("error::RuntimeWarning")
@pytest.mark.parametrize(
    "func, kwds, func_one_sided",
    [
        (power_equivalence_poisson_2indep, {"dispersion": 1.5}, power_poisson_ratio_2indep),
        (power_equivalence_neginb_2indep, {"dispersion": 0.5}, power_negbin_ratio_2indep),
    ],
)
def test_power_equivalence_low_zero_one_sided(func, kwds, func_one_sided):
    # With low = 0 the equivalence test is the one-sided test of the null
    # hypothesis rate1 / rate2 >= upp. Its power is the power of the ratio test
    # with value = upp and alternative "smaller", here with the variance under
    # the alternative in both. log(0) used to warn.
    kwds = {"nobs_ratio": 2, "method_var": "alt", **kwds}
    for upp in [1.25, 1.5]:
        expected = func_one_sided(
            1.0, 1.1, 100, value=upp, alternative="smaller", return_results=False, **kwds
        )
        assert_allclose(func(1.0, 1.1, 100, 0, upp, **kwds), expected, rtol=1e-12)
    # elementwise in an array of margins
    res = func(1.0, 1.1, 100, np.array([0, 0.8]), 1.5, **kwds)
    expected = [func(1.0, 1.1, 100, low, 1.5, **kwds) for low in [0, 0.8]]
    assert_allclose(res, expected, rtol=1e-12)
    assert res[0] > res[1] > 0
    # the interval [0, 0] has no power
    assert func(1.0, 1.1, 100, 0, 0, **kwds) == 0


@pytest.mark.filterwarnings("error::RuntimeWarning")
@pytest.mark.parametrize(
    "func, kwds, func_one_sided, method_var",
    [
        (power_equivalence_poisson_2indep, {}, power_poisson_ratio_2indep, "alt"),
        (power_equivalence_poisson_2indep, {}, power_poisson_ratio_2indep, "score"),
        (
            power_equivalence_neginb_2indep,
            {"dispersion": 0.5},
            power_negbin_ratio_2indep,
            "alt",
        ),
        (
            power_equivalence_neginb_2indep,
            {"dispersion": 0.5},
            power_negbin_ratio_2indep,
            "score",
        ),
        (
            power_equivalence_neginb_2indep,
            {"dispersion": 0.5},
            power_negbin_ratio_2indep,
            "ftotal",
        ),
    ],
)
def test_power_equivalence_open_margin_one_sided(
    func, kwds, func_one_sided, method_var
):
    # A margin of 0 or inf is an empty side of the null hypothesis that is
    # always rejected. The power is the power of the one-sided test at the
    # other margin, the ratio test with value = upp and alternative "smaller"
    # for low = 0, and with value = low and alternative "larger" for
    # upp = inf, with the same variance under the null hypothesis. With
    # "score" and "ftotal", low = 0 raised NotImplementedError (nan in 0.15),
    # and upp = inf returned nan with a RuntimeWarning.
    kwds = {"nobs_ratio": 2, "method_var": method_var, **kwds}
    args = (1.0, 1.1, 100)
    for low, upp, value, alternative in [
        (0, 1.25, 1.25, "smaller"),
        (0.0, 1.5, 1.5, "smaller"),
        (0.8, np.inf, 0.8, "larger"),
        (0.9, np.inf, 0.9, "larger"),
    ]:
        res = func(*args, low, upp, return_results=True, **kwds)
        expected = func_one_sided(
            *args, value=value, alternative=alternative, return_results=True, **kwds
        )
        assert_allclose(res.power, expected.power, rtol=1e-12)
        # the variance under the null hypothesis is infinite on the empty
        # side, except with method_var="alt"
        std_open = res.std_null_low if low == 0 else res.std_null_upp
        std_margin = res.std_null_upp if low == 0 else res.std_null_low
        assert_allclose(std_margin, expected.std_null, rtol=1e-12)
        if method_var == "alt":
            assert_allclose(std_open, res.std_alt, rtol=1e-12)
        else:
            assert np.isposinf(std_open)
        # the tail probabilities of the two sides are scalars, one of them 0
        assert all(np.isscalar(p) for p in res.power_margins)
        assert_allclose(sum(res.power_margins), 1 - expected.power, rtol=1e-12)
    # both margins open: the null hypothesis is empty and the power is 1
    assert_allclose(func(*args, 0, np.inf, **kwds), 1, rtol=1e-15)
    # the intervals [0, 0] and [inf, inf] are empty and have no power
    for margin in [0, np.inf]:
        res = func(*args, margin, margin, return_results=True, **kwds)
        # atol, the power is 0
        assert_allclose(res.power, 0, atol=1e-15)
        if method_var != "alt":
            assert np.isposinf(res.std_null_low)
            assert np.isposinf(res.std_null_upp)
    # elementwise in arrays of margins
    res = func(*args, np.array([0, 0.8, 0.8]), np.array([1.5, 1.5, np.inf]), **kwds)
    expected = [
        func(*args, low, upp, **kwds) for low, upp in [(0, 1.5), (0.8, 1.5), (0.8, np.inf)]
    ]
    assert_allclose(res, expected, rtol=1e-12)
    # positive margins, the power is between that of the narrower and of the
    # wider interval
    powers = [
        func(1.0, 1.1, 1000, low, upp, **kwds)
        for low, upp in [(0.9, 1.4), (0.8, 1.5), (0.7, 1.6)]
    ]
    assert 0 < powers[0] < powers[1] < powers[2] < 1


# MKpower 1.1, power.nb.test(n, mu0, mu1, theta, duration=1, ssize.ratio,
# sig.level=0.05, alternative="one.sided", approach), the one-sided test of a
# rate ratio of 1. n and mu0 are the size and rate of the control group, the
# second sample here; ssize.ratio is the size of the treatment group relative
# to it. approach=2 is method_var="alt", approach=3 is method_var="ftotal".
MKPOWER_NB_ONE_SIDED = [
    # (n, mu0, mu1, theta, ssize.ratio, power approach 2, power approach 3)
    (400, 1.3, 1.0, 2, 1, 0.934270378739, 0.935409094536),
    (400, 1.0, 1.3, 2, 1, 0.934270378739, 0.935409094536),
    (300, 1.0, 0.8, 1, 2, 0.705917720275, 0.696336732175),
    (250, 0.8, 1.0, 4, 0.5, 0.547461765027, 0.530416800887),
]


@pytest.mark.parametrize("n, mu0, mu1, theta, ratio, power2, power3", MKPOWER_NB_ONE_SIDED)
def test_power_equivalence_neginb_one_sided_mkpower(
    n, mu0, mu1, theta, ratio, power2, power3
):
    # The one-sided test of a rate ratio of 1 is the equivalence test with a
    # margin of 0 (H0: ratio >= 1) or inf (H0: ratio <= 1)
    low, upp = (0, 1) if mu1 < mu0 else (1, np.inf)
    kwds = dict(nobs_ratio=1 / ratio, dispersion=1 / theta)
    args = (mu1, mu0, n * ratio, low, upp)
    power = power_equivalence_neginb_2indep(*args, method_var="alt", **kwds)
    assert_allclose(power, power2, rtol=1e-10)
    power = power_equivalence_neginb_2indep(*args, method_var="ftotal", **kwds)
    assert_allclose(power, power3, rtol=1e-10)


def test_power_equivalence_dispersion_raises():
    # power_equivalence_poisson_2indep had no check of dispersion, unlike the
    # other three functions with this argument; a negative dispersion returned nan
    args = (0.1, 0.1, 1000)
    kwds = dict(low=0.8, upp=1.25, return_results=False)
    for dispersion in [-1, -1e-9, np.nan, [1.0, -1.0]]:
        with pytest.raises(ValueError, match="dispersion must be non-negative"):
            power_equivalence_poisson_2indep(*args, dispersion=dispersion, **kwds)
    p = power_equivalence_poisson_2indep(*args, dispersion=np.array([1.0, 1.5]), **kwds)
    assert p.shape == (2,)
    assert_allclose(
        p[0], power_equivalence_poisson_2indep(*args, dispersion=1.0, **kwds), rtol=1e-12
    )


@pytest.mark.parametrize("nobs1", [10, 50, 1000])
def test_power_equivalence_not_negative(nobs1):
    # The two tail probabilities add up to more than one if the equivalence
    # margins are too narrow for the sample size, which gave a negative power.
    # The power is zero then.
    args = (0.1, 0.1, nobs1)
    for low, upp in [(0.8, 1.25), (0.9, 1.1), (0.99, 1.01)]:
        p1 = power_equivalence_poisson_2indep(
            *args, low=low, upp=upp, return_results=False
        )
        p2 = power_equivalence_neginb_2indep(
            *args, low=low, upp=upp, dispersion=0.5, return_results=False
        )
        assert 0 <= p1 <= 1
        assert 0 <= p2 <= 1
    # wide margins and a large sample have a power that is not zero
    p = power_equivalence_poisson_2indep(
        0.1, 0.1, 10000, low=0.8, upp=1.25, return_results=False
    )
    assert 0.5 < p < 1


def test_poisson_tost_nonequivalence_invalid_interval_raises():
    # inverted equivalence intervals previously returned results silently
    with pytest.raises(ValueError, match="equivalence interval must satisfy low <= upp"):
        smr.tost_poisson_2indep(5, 100, 3, 100, low=2, upp=1)
    with pytest.raises(ValueError, match="equivalence interval must satisfy low <= upp"):
        smr.nonequivalence_poisson_2indep(5, 100, 3, 100, low=2, upp=1)
    res = smr.tost_poisson_2indep(5, 100, 3, 100, low=0.5, upp=2)
    assert np.isfinite(res.pvalue)


def test_nonequivalence_poisson_title_and_hypotheses():
    # nonequivalence_poisson_2indep had title and diff-hypotheses
    # copy-pasted from the equivalence version
    res = smr.nonequivalence_poisson_2indep(
        10, 100, 5, 100, low=0.5, upp=2.0
    )
    assert "Non-equivalence" in res.title


_NONEQUIV_COUNTS = {
    "rate1-larger": (60, 51, 30, 54),
    "rate1-smaller": (30, 54, 60, 51),
}
_NONEQUIV_MARGINS = [("ratio", 0.8, 1.25), ("diff", -0.2, 0.2)]


@pytest.mark.parametrize("compare, low, upp", _NONEQUIV_MARGINS)
@pytest.mark.parametrize("order", ["rate1-larger", "rate1-smaller"])
def test_nonequivalence_poisson_statistic_of_smaller_pvalue(order, compare, low, upp):
    # the statistic was the one of the one-sided test with the larger p-value,
    # while the p-value is twice the smaller one-sided p-value
    counts = _NONEQUIV_COUNTS[order]
    res = nonequivalence_poisson_2indep(*counts, low, upp, compare=compare)
    kwds = {"method": "score", "compare": compare}
    at_low = smr.test_poisson_2indep(*counts, value=low, alternative="smaller", **kwds)
    at_upp = smr.test_poisson_2indep(*counts, value=upp, alternative="larger", **kwds)
    # a larger rate1 rejects at the upper margin, a smaller one at the lower
    expected, other = (at_upp, at_low) if order == "rate1-larger" else (at_low, at_upp)
    assert expected.pvalue < 0.01
    assert other.pvalue > 0.99
    assert_allclose(res.statistic, expected.statistic, rtol=1e-13)
    assert_allclose(res.pvalue, 2 * expected.pvalue, rtol=1e-13)


@pytest.mark.parametrize("compare, low, upp", _NONEQUIV_MARGINS)
def test_nonequivalence_poisson_statistic_of_smaller_pvalue_vectorized(
    compare, low, upp
):
    # one element rejects at each margin: each gets the statistic of its own
    # one-sided test with the smaller p-value
    cases = [_NONEQUIV_COUNTS["rate1-larger"], _NONEQUIV_COUNTS["rate1-smaller"]]
    # count1, exposure1, count2 and exposure2 as arrays
    arrays = [np.array(x) for x in zip(*cases, strict=True)]
    res = nonequivalence_poisson_2indep(*arrays, low, upp, compare=compare)
    kwds = {"method": "score", "compare": compare}
    at_upp = smr.test_poisson_2indep(*cases[0], value=upp, alternative="larger", **kwds)
    at_low = smr.test_poisson_2indep(
        *cases[1], value=low, alternative="smaller", **kwds
    )
    assert_allclose(res.statistic, [at_upp.statistic, at_low.statistic], rtol=1e-13)
    assert_allclose(res.pvalue, [2 * at_upp.pvalue, 2 * at_low.pvalue], rtol=1e-13)
    # the same as the scalar tests, element by element
    for i, counts in enumerate(cases):
        scalar = nonequivalence_poisson_2indep(*counts, low, upp, compare=compare)
        assert_allclose(res.statistic[i], scalar.statistic, rtol=1e-13)


@pytest.mark.parametrize(
    "kwds, power_ref",
    [
        (dict(rate1=1.0, rate2=1.0, nobs1=100, low=0.8, upp=1.25,
              nobs_ratio=2, method_var="alt"), 0.14057474528496827),
        (dict(rate1=1.0, rate2=1.0, nobs1=100, low=0.8, upp=1.25,
              nobs_ratio=2, method_var="score"), 0.1322713225152679),
        (dict(rate1=1.2, rate2=1.0, nobs1=150, low=0.8, upp=1.25,
              nobs_ratio=1.5, exposure=2.0, dispersion=1.2,
              method_var="alt"), 0.13165128176061502),
        (dict(rate1=1.2, rate2=1.0, nobs1=150, low=0.8, upp=1.25,
              nobs_ratio=1.5, exposure=2.0, dispersion=1.2,
              method_var="score"), 0.13232477481604865),
        (dict(rate1=0.9, rate2=1.0, nobs1=200, low=0.7, upp=1.4,
              nobs_ratio=0.5, method_var="alt"), 0.6154941088614008),
        (dict(rate1=0.9, rate2=1.0, nobs1=200, low=0.7, upp=1.4,
              nobs_ratio=0.5, method_var="score"), 0.6215982882422717),
    ],
)
def test_power_equivalence_poisson_nobs_ratio(kwds, power_ref):
    # GH regression test (gh-10519): the power was computed with nobs2 instead
    # of nobs1, and the score variance used (1 + margin * nobs_ratio)^2
    # instead of (margin + nobs_ratio)^2; both are invisible at
    # nobs_ratio = 1.
    # Reference values are from an independent closed-form implementation of
    # the normal-approximation TOST power for the log rate ratio
    # (Zhu 2017), scaled per nobs1, with the constrained-CMLE null variance
    # of power_poisson_ratio_2indep for method_var="score":
    #     v1 = dispersion / exposure * (1 / rate1 + 1 / (nobs_ratio * rate2))
    #     v0 = dispersion / exposure * (margin + nobs_ratio)**2
    #          / (margin * nobs_ratio * (rate1 + nobs_ratio * rate2))
    #     p1 = norm.sf((sqrt(nobs1) * es_low - crit * sqrt(v0_low)) / sqrt(v1))
    #     p2 = norm.cdf((sqrt(nobs1) * es_upp + crit * sqrt(v0_upp)) / sqrt(v1))
    #     power = max(1 - p1 - p2, 0)
    # The first case was cross-checked against a Monte Carlo simulation of
    # Poisson counts (N=50000, seed 1234, power 0.142, MC se 0.002); the
    # closed form is exact for the large-sample normal approximation.
    pow_ = power_equivalence_poisson_2indep(**kwds)
    assert_allclose(pow_, power_ref, rtol=1e-12)


@pytest.mark.parametrize(
    "kwds, power_ref",
    [
        (dict(rate1=1.1, rate2=1.0, nobs1=100, low=0.8, upp=1.25,
              nobs_ratio=2, dispersion=0.1, method_var="alt"),
         0.08469265870933862),
        (dict(rate1=1.15, rate2=1.0, nobs1=150, low=0.8, upp=1.25,
              nobs_ratio=2, dispersion=0.05, method_var="alt"),
         0.19322399350958452),
        (dict(rate1=1.1, rate2=1.0, nobs1=200, low=0.8, upp=1.25,
              nobs_ratio=1.5, dispersion=0.2, method_var="alt"),
         0.315074494076511),
    ],
)
def test_power_equivalence_negbin_nobs_ratio(kwds, power_ref):
    # GH regression test (gh-10519): the alternative variance had rate1 and
    # rate2 swapped relative to the per-nobs1 scaling used by
    # power_negbin_ratio_2indep, invisible when rate1 == rate2 or
    # nobs_ratio == 1.
    # Reference values are from an independent closed-form implementation
    # (Zhu and Lakkis 2014), alternative variance of the log rate ratio per
    # nobs1 by the delta method:
    #     v1 = (1 / rate1 + 1 / (nobs_ratio * rate2)) / exposure
    #          + (1 + nobs_ratio) / nobs_ratio * dispersion
    # The first case was cross-checked against a Monte Carlo simulation of
    # negative binomial counts (variance mu * (1 + dispersion * mu) per
    # observation, N=200000, seed 777, oracle standard error, power 0.082,
    # MC se 0.001); at 4 times the sample size the MC matches the closed
    # form to within 2 MC standard errors.
    pow_ = power_equivalence_neginb_2indep(**kwds)
    assert_allclose(pow_, power_ref, rtol=1e-12)


@pytest.mark.parametrize(
    "rate1, rate2, nobs1, nobs_ratio",
    [(1.2, 1.0, 80, 2), (0.9, 1.1, 120, 0.5), (1.0, 1.0, 100, 3)],
)
@pytest.mark.parametrize(
    "method_var, method_var_poisson",
    [("alt", "alt"), ("score", "score"), ("ftotal", "score")],
)
def test_power_equivalence_negbin_poisson_limit(
    rate1, rate2, nobs1, nobs_ratio, method_var, method_var_poisson
):
    # the negative binomial equivalence power with dispersion=0 must agree
    # with the Poisson equivalence power with dispersion=1. The ftotal
    # variance of the negative binomial is equal to the score variance of the
    # Poisson in the limit, there is no ftotal option for the Poisson.
    pow_p = power_equivalence_poisson_2indep(
        rate1,
        rate2,
        nobs1,
        0.8,
        1.25,
        nobs_ratio=nobs_ratio,
        method_var=method_var_poisson,
    )
    pow_nb = power_equivalence_neginb_2indep(
        rate1,
        rate2,
        nobs1,
        0.8,
        1.25,
        nobs_ratio=nobs_ratio,
        dispersion=0,
        method_var=method_var,
    )
    assert_allclose(pow_nb, pow_p, rtol=1e-13)


@pytest.mark.parametrize("method_var", ["score", "alt", "ftotal"])
def test_power_negbin_dispersion_array(method_var):
    # dispersion is documented as array_like, the result is the array of the
    # results for the elements; "score" raised "The truth value of an array
    # with more than one element is ambiguous"
    dispersion = np.array([0.0, 0.1, 0.5])
    kwds = {"nobs_ratio": 1.5, "method_var": method_var}
    pow_ = power_negbin_ratio_2indep(
        0.1, 0.15, 500, dispersion=dispersion, return_results=False, **kwds
    )
    expected = [
        power_negbin_ratio_2indep(
            0.1, 0.15, 500, dispersion=disp, return_results=False, **kwds
        )
        for disp in dispersion
    ]
    assert pow_.shape == (3,)
    assert_allclose(pow_, expected, rtol=1e-13)
    # the variance under the alternative grows with the dispersion
    assert np.all(np.diff(pow_) < 0)

    pow_ = power_equivalence_neginb_2indep(
        0.1, 0.12, 2000, 0.8, 1.25, dispersion=dispersion, **kwds
    )
    expected = [
        power_equivalence_neginb_2indep(
            0.1, 0.12, 2000, 0.8, 1.25, dispersion=disp, **kwds
        )
        for disp in dispersion
    ]
    assert pow_.shape == (3,)
    assert_allclose(pow_, expected, rtol=1e-13)
    # dispersion 0 is the Poisson case, see the test above
    method_var_poisson = "score" if method_var == "ftotal" else method_var
    pow_p = power_equivalence_poisson_2indep(
        0.1, 0.12, 2000, 0.8, 1.25, nobs_ratio=1.5, method_var=method_var_poisson
    )
    assert_allclose(pow_[0], pow_p, rtol=1e-13)


def _tost_power_exact(
    rate1, rate2, nobs1, low, upp, nobs_ratio, method, alpha=0.05
):
    # Exact power of tost_poisson_2indep by enumeration of the joint
    # distribution of the two Poisson counts, each tail truncated at 1e-12.
    mean1 = nobs1 * rate1
    mean2 = nobs1 * nobs_ratio * rate2
    ranges = [
        np.arange(
            int(stats.poisson.ppf(1e-12, mean)),
            int(stats.poisson.isf(1e-12, mean)) + 1,
        )
        for mean in (mean1, mean2)
    ]
    count1, count2 = np.meshgrid(*ranges, indexing="ij")
    prob = stats.poisson.pmf(count1, mean1) * stats.poisson.pmf(count2, mean2)
    res = smr.tost_poisson_2indep(
        count1,
        nobs1,
        count2,
        nobs1 * nobs_ratio,
        low,
        upp,
        method=method,
    )
    return np.sum(prob[np.asarray(res.pvalue) < alpha])


@pytest.mark.parametrize(
    "rate1, rate2, nobs1, nobs_ratio, low, upp",
    [
        (1.1, 1.0, 100, 2, 0.7, 1 / 0.7),
        (1.1, 1.0, 100, 4, 0.7, 1 / 0.7),
        (1.0, 1.2, 100, 4, 0.7, 1 / 0.7),
        (0.9, 1.0, 80, 0.5, 0.6, 1 / 0.6),
        (2.0, 1.5, 60, 4, 0.6, 1 / 0.6),
    ],
)
def test_power_equivalence_nobs_ratio_enumeration(
    rate1, rate2, nobs1, nobs_ratio, low, upp
):
    # gh-10519: independent check of the normal approximation of the power
    # against the exact rejection probability of the Poisson TOST for
    # nobs_ratio != 1. The expected value is the sum of the probabilities of
    # all pairs of counts for which tost_poisson_2indep rejects at the 5%
    # level. The score variance corresponds to the "score-log" test, the
    # alternative variance to the Wald test for the log ratio, "wald-log".
    args = (rate1, rate2, nobs1, low, upp)
    # the tolerances are for the error of the normal approximation
    exact_score = _tost_power_exact(*args, nobs_ratio, "score-log")
    exact_wald = _tost_power_exact(*args, nobs_ratio, "wald-log")
    assert 0.3 < exact_score < 0.9

    for func, kwds in [
        (power_equivalence_poisson_2indep, {}),
        (power_equivalence_neginb_2indep, {"dispersion": 0}),
    ]:
        power_alt = func(*args, nobs_ratio=nobs_ratio, method_var="alt", **kwds)
        power_score = func(
            *args, nobs_ratio=nobs_ratio, method_var="score", **kwds
        )
        assert_allclose(power_alt, exact_wald, atol=0.02)
        assert_allclose(power_score, exact_score, atol=0.01)

    # ftotal in the limit of dispersion zero is the score variance
    power_ftotal = power_equivalence_neginb_2indep(
        *args,
        nobs_ratio=nobs_ratio,
        dispersion=0,
        method_var="ftotal",
    )
    assert_allclose(power_ftotal, exact_score, atol=0.01)


def test_power_equivalence_ftotal_poisson_limit_nobs_ratio():
    # gh-10519: the ftotal null variance used (1 + margin * nobs_ratio)^2
    # instead of (margin + nobs_ratio)^2, so that it differed from the score
    # variance at dispersion=0. The error is invisible if rate1 == rate2 or
    # nobs_ratio == 1, because the errors at the lower and upper margin
    # cancel or because the two expressions are equal.
    kwds = dict(
        rate1=1.1, rate2=1.0, nobs1=400, low=0.8, upp=1.25, nobs_ratio=4
    )
    power_score = power_equivalence_neginb_2indep(
        **kwds, dispersion=0, method_var="score"
    )
    power_ftotal = power_equivalence_neginb_2indep(
        **kwds, dispersion=0, method_var="ftotal"
    )
    # 0.78415 is the score variance power, the exact power of the TOST with
    # the "score-log" test is 0.7874 and the ftotal power was 0.7121.
    assert_allclose(power_score, 0.7841466147889693, rtol=1e-10)
    assert_allclose(power_ftotal, power_score, rtol=1e-12)
    # for small dispersion, ftotal and score are approximations to the same
    # variance
    for dispersion in [0.01, 0.05]:
        p_score, p_ftotal = (
            power_equivalence_neginb_2indep(
                **kwds, dispersion=dispersion, method_var=method_var
            )
            for method_var in ["score", "ftotal"]
        )
        assert_allclose(p_ftotal, p_score, atol=0.005)

    # one sided test of the ratio function, which has the same ftotal variance
    ratio_kwds = dict(
        rate1=1.1,
        rate2=1.0,
        nobs1=400,
        nobs_ratio=4,
        value=0.9,
        dispersion=0,
        alternative="larger",
        return_results=True,
    )
    res_score = power_negbin_ratio_2indep(method_var="score", **ratio_kwds)
    res_ftotal = power_negbin_ratio_2indep(method_var="ftotal", **ratio_kwds)
    assert_allclose(res_ftotal.std_null, res_score.std_null, rtol=1e-12)
    assert_allclose(res_ftotal.power, res_score.power, rtol=1e-12)


@pytest.mark.parametrize(
    "func, kwds",
    [
        (power_equivalence_poisson_2indep, {}),
        (power_equivalence_neginb_2indep, {"dispersion": 0.5}),
    ],
)
@pytest.mark.parametrize("nobs_ratio", [0, -1, np.inf, -np.inf, np.nan])
def test_power_equivalence_nobs_ratio_invalid(func, kwds, nobs_ratio):
    # gh-10519: nobs_ratio of 0 or -1 returned nan, 0 raised a
    # ZeroDivisionError in the negative binomial function
    with pytest.raises(ValueError, match="nobs_ratio must be positive and finite"):
        func(1.1, 1.0, 100, 0.8, 1.25, nobs_ratio=nobs_ratio, **kwds)


@pytest.mark.parametrize(
    "func",
    [power_poisson_ratio_2indep, power_poisson_diff_2indep, power_negbin_ratio_2indep],
)
@pytest.mark.parametrize(
    "nobs_ratio", [0, -1, -0.5, np.inf, np.nan, np.array([1.0, -1.0])]
)
def test_power_2indep_nobs_ratio_invalid(func, nobs_ratio):
    # as in the equivalence power functions; nobs_ratio=-1 returned a power
    # of 0.986 for the ratio and 0.970 for the negative binomial ratio, 0
    # returned nan or raised a ZeroDivisionError (negative binomial)
    with pytest.raises(ValueError, match="nobs_ratio must be positive and finite"):
        func(0.1, 0.15, 300, nobs_ratio=nobs_ratio)


@pytest.mark.parametrize(
    "func, kwds",
    [
        (power_equivalence_poisson_2indep, {}),
        (power_equivalence_neginb_2indep, {"dispersion": 0.5}),
    ],
)
@pytest.mark.parametrize("bad", [0, -1, np.inf, np.nan])
def test_power_equivalence_nobs_ratio_invalid_array(func, kwds, bad):
    # an invalid element in an array or list raises
    for nobs_ratio in [[1.0, bad], np.array([bad, 2.0, 1.0])]:
        with pytest.raises(
            ValueError, match="nobs_ratio must be positive and finite"
        ):
            func(1.1, 1.0, 100, 0.8, 1.25, nobs_ratio=nobs_ratio, **kwds)


@pytest.mark.parametrize(
    "func, kwds",
    [
        (power_equivalence_poisson_2indep, {}),
        (power_equivalence_neginb_2indep, {"dispersion": 0.5}),
    ],
)
def test_power_equivalence_nobs_ratio_not_numeric(func, kwds):
    with pytest.raises(ValueError, match="could not convert string to float"):
        func(1.1, 1.0, 100, 0.8, 1.25, nobs_ratio="abc", **kwds)


@pytest.mark.parametrize(
    "func, kwds",
    [
        (power_equivalence_poisson_2indep, {}),
        (power_equivalence_neginb_2indep, {"dispersion": 0.5}),
    ],
)
@pytest.mark.parametrize("method_var", ["alt", "score"])
def test_power_equivalence_nobs_ratio_array(func, kwds, method_var):
    # array_like nobs_ratio broadcasts with nobs1 and the rates
    kwds = dict(kwds, method_var=method_var)
    nobs_ratio = [0.5, 2.0, 4.0]
    nobs1 = np.array([60, 100, 150])
    args = (1.1, 1.0, nobs1, 0.8, 1.25)
    expected = [
        func(1.1, 1.0, n1, 0.8, 1.25, nobs_ratio=nr, **kwds)
        for n1, nr in zip(nobs1, nobs_ratio, strict=True)
    ]
    for ratio in [nobs_ratio, np.array(nobs_ratio)]:
        pow_ = func(*args, nobs_ratio=ratio, **kwds)
        assert_allclose(pow_, expected, rtol=1e-12)
    # broadcasting nobs_ratio against the rates
    rate1 = np.array([1.0, 1.1, 1.2])
    expected = [
        func(r1, 1.0, 100, 0.8, 1.25, nobs_ratio=nr, **kwds)
        for r1, nr in zip(rate1, nobs_ratio, strict=True)
    ]
    pow_ = func(rate1, 1.0, 100, 0.8, 1.25, nobs_ratio=nobs_ratio, **kwds)
    assert_allclose(pow_, expected, rtol=1e-12)
    res = func(*args, nobs_ratio=nobs_ratio, return_results=True, **kwds)
    assert_allclose(res.nobs_2, nobs1 * np.array(nobs_ratio))


@pytest.mark.parametrize(
    "func", [power_equivalence_poisson_2indep, power_equivalence_neginb_2indep]
)
def test_power_equivalence_nobs_ratio_types(func):
    args = (1.1, 1.0, 100, 0.8, 1.25)
    expected = func(*args, nobs_ratio=2.0)
    for nobs_ratio in [2, np.int64(2), np.float64(2.0), np.array(2.0)]:
        assert_allclose(func(*args, nobs_ratio=nobs_ratio), expected, rtol=1e-14)
    res = func(*args, nobs_ratio=2, return_results=True)
    assert res.nobs_ratio == 2
    assert_allclose(res.nobs_2, 200)


def test_power_poisson_ratio_2indep_default_value():
    # the default null rate ratio is 1, a ratio of 0 made log(value) infinite
    rate1, rate2, nobs1 = 1.0, 2.0, 10
    res = power_poisson_ratio_2indep(rate1, rate2, nobs1)
    # Wald test of log(rate1 / rate2) = 0 with the variance under the
    # alternative, method_var="alt"
    sd = np.sqrt((1 / rate1 + 1 / rate2) / nobs1)
    expected = stats.norm.cdf((-np.log(rate1 / rate2) - stats.norm.ppf(0.95) * sd) / sd)
    assert_allclose(res.power, expected, rtol=1e-12)


# the old default of 0 raised a divide by zero warning in log(value)
@pytest.mark.filterwarnings("error:divide by zero:RuntimeWarning")
@pytest.mark.parametrize("alternative", ["smaller", "larger", "two-sided"])
@pytest.mark.parametrize("method_var", ["alt", "score"])
def test_power_poisson_ratio_2indep_default_value_alternatives(
    alternative, method_var
):
    kwds = {"alternative": alternative, "method_var": method_var}
    power = power_poisson_ratio_2indep(1.0, 2.0, 10, **kwds).power
    assert 0 < power < 1
    explicit = power_poisson_ratio_2indep(1.0, 2.0, 10, value=1, **kwds).power
    assert_allclose(power, explicit, rtol=1e-12)
    # without an effect, rate1 == rate2, the power is the size of the test
    size = power_poisson_ratio_2indep(1.0, 1.0, 100, **kwds).power
    assert_allclose(size, 0.05, rtol=1e-10)


@pytest.mark.parametrize("value", [0, -1, np.inf, -np.inf, np.nan, [1.0, 0.0]])
@pytest.mark.parametrize("method_var", ["alt", "score"])
@pytest.mark.parametrize(
    "func",
    [power_poisson_ratio_2indep, power_negbin_ratio_2indep],
)
def test_power_ratio_2indep_value_invalid(func, method_var, value):
    # the power is based on log(value), which must be positive and finite
    with pytest.raises(ValueError, match="value must be positive and finite"):
        func(1.0, 2.0, 10, value=value, method_var=method_var)


@pytest.mark.parametrize("method_var", ["alt", "score"])
@pytest.mark.parametrize(
    "func",
    [power_poisson_ratio_2indep, power_negbin_ratio_2indep],
)
def test_power_ratio_2indep_value_array_like(func, method_var):
    values = [0.8, 1.0, 1.5]
    kwds = {"method_var": method_var, "return_results": False}
    expected = [func(1.0, 2.0, 10, value=v, **kwds) for v in values]
    for value in [values, np.array(values), pd.Series(values)]:
        power = func(1.0, 2.0, 10, value=value, **kwds)
        assert_allclose(power, expected, rtol=1e-12)


def _tost_pvalue(**kwds):
    return smr.tost_poisson_2indep(**kwds).pvalue


def _nonequivalence_pvalue(**kwds):
    return nonequivalence_poisson_2indep(**kwds).pvalue


_TWO_SAMPLES = {"count1": 10, "exposure1": 100, "count2": 12, "exposure2": 100}
# (id, function, fixed arguments, argument, values)
_SEQUENCE_CASES = [
    ("confint_poisson-count", confint_poisson,
     {"exposure": 10.0, "method": "exact-c"}, "count", [3, 7]),
    ("confint_poisson-exposure", confint_poisson,
     {"count": 5, "method": "score"}, "exposure", [10.0, 20.0]),
    ("confint_poisson-alpha", confint_poisson,
     {"count": 5, "exposure": 10.0, "method": "wald"}, "alpha", [0.05, 0.1]),
    ("tolerance_int_poisson-count", tolerance_int_poisson,
     {"exposure": 1.0, "method": "score"}, "count", [15, 30]),
    ("tolerance_int_poisson-prob", tolerance_int_poisson,
     {"count": 10, "exposure": 2.0, "method": "exact-c"}, "prob", [0.9, 0.95]),
    ("tolerance_int_poisson-alpha", tolerance_int_poisson,
     {"count": 10, "exposure": 2.0, "method": "exact-c", "alternative": "larger"},
     "alpha", [0.05, 0.1]),
    ("confint_quantile_poisson-count", confint_quantile_poisson,
     {"exposure": 2.0, "prob": 0.5, "method": "exact-c"}, "count", [10, 20]),
    ("confint_quantile_poisson-alpha", confint_quantile_poisson,
     {"count": 10, "exposure": 2.0, "prob": 0.5, "method": "exact-c",
      "alternative": "smaller"}, "alpha", [0.05, 0.1]),
    ("tost_poisson_2indep-low", _tost_pvalue,
     dict(_TWO_SAMPLES, upp=0.05, compare="diff"), "low", [-0.05, -0.04]),
    ("nonequivalence_poisson_2indep-upp", _nonequivalence_pvalue,
     dict(_TWO_SAMPLES, low=-0.05, compare="diff"), "upp", [0.05, 0.06]),
    ("power_poisson_ratio_2indep-alpha", power_poisson_ratio_2indep,
     {"rate1": 0.1, "rate2": 0.15, "nobs1": 300, "alternative": "two-sided",
      "return_results": False}, "alpha", [0.05, 0.1]),
    ("power_poisson_ratio_2indep-dispersion", power_poisson_ratio_2indep,
     {"rate1": 0.1, "rate2": 0.15, "nobs1": 300, "return_results": False},
     "dispersion", [1.0, 1.5]),
    ("power_poisson_diff_2indep-alpha", power_poisson_diff_2indep,
     {"rate1": 0.1, "rate2": 0.15, "nobs1": 300, "return_results": False},
     "alpha", [0.05, 0.1]),
    ("power_negbin_ratio_2indep-alpha", power_negbin_ratio_2indep,
     {"rate1": 0.1, "rate2": 0.15, "nobs1": 500, "dispersion": 0.5,
      "return_results": False}, "alpha", [0.05, 0.1]),
    ("power_negbin_ratio_2indep-dispersion", power_negbin_ratio_2indep,
     {"rate1": 0.1, "rate2": 0.15, "nobs1": 500, "return_results": False},
     "dispersion", [0.2, 0.5]),
    ("power_equivalence_poisson_2indep-low", power_equivalence_poisson_2indep,
     {"rate1": 0.1, "rate2": 0.1, "nobs1": 1000, "upp": 1.25,
      "method_var": "score"}, "low", [0.8, 0.85]),
    ("power_equivalence_poisson_2indep-dispersion",
     power_equivalence_poisson_2indep,
     {"rate1": 0.1, "rate2": 0.1, "nobs1": 1000, "low": 0.8, "upp": 1.25},
     "dispersion", [1.0, 1.5]),
    ("power_equivalence_neginb_2indep-low", power_equivalence_neginb_2indep,
     {"rate1": 0.1, "rate2": 0.1, "nobs1": 1000, "upp": 1.25, "dispersion": 0.5,
      "method_var": "ftotal"}, "low", [0.8, 0.85]),
    ("power_equivalence_neginb_2indep-upp", power_equivalence_neginb_2indep,
     {"rate1": 0.1, "rate2": 0.1, "nobs1": 1000, "low": 0.8, "dispersion": 0.5,
      "method_var": "score"}, "upp", [1.25, 1.3]),
    ("power_equivalence_neginb_2indep-dispersion",
     power_equivalence_neginb_2indep,
     {"rate1": 0.1, "rate2": 0.1, "nobs1": 1000, "low": 0.8, "upp": 1.25},
     "dispersion", [0.5, 0.7]),
]


@pytest.mark.parametrize("convert", [list, tuple])
@pytest.mark.parametrize(
    "func, fixed, arg, values",
    [case[1:] for case in _SEQUENCE_CASES],
    ids=[case[0] for case in _SEQUENCE_CASES],
)
def test_rates_sequence_arguments(func, fixed, arg, values, convert):
    # arguments documented as array_like accept lists and tuples, the result
    # is the array of the results for the elements. Python arithmetic with
    # a list raised a TypeError.
    def leaves(result):
        if isinstance(result, tuple):
            return [np.asarray(item, dtype=float) for item in result]
        return [np.asarray(result, dtype=float)]

    expected = [leaves(func(**fixed, **{arg: value})) for value in values]
    result = leaves(func(**fixed, **{arg: convert(values)}))
    assert len(result) == len(expected[0])
    for k, leaf in enumerate(result):
        desired = np.array([e[k] for e in expected])
        assert_allclose(np.broadcast_to(leaf, desired.shape), desired, rtol=1e-12)


_DTYPES = [np.bool_, np.int8, np.uint8, np.intp, np.float32, np.float64]


@pytest.mark.parametrize("dtype", _DTYPES, ids=lambda dt: np.dtype(dt).name)
@pytest.mark.parametrize("method_var", ["score", "alt", "ftotal"])
@pytest.mark.parametrize(
    "func, kwds",
    [
        (power_negbin_ratio_2indep, {}),
        (power_equivalence_neginb_2indep, {"low": 0.8, "upp": 1.25}),
    ],
    ids=["negbin_ratio", "equivalence_neginb"],
)
def test_power_negbin_dispersion_dtypes(func, kwds, method_var, dtype):
    # integer and boolean dispersions are converted to double. The score
    # variance negates the dispersion, which wrapped around for unsigned
    # integers and raised a TypeError for booleans.
    dispersion = np.array([0, 1])
    kwds = {"rate1": 5.0, "rate2": 5.2, "nobs1": 200, "method_var": method_var, **kwds}
    expected = func(**kwds, dispersion=dispersion.astype(np.float64))
    res = func(**kwds, dispersion=dispersion.astype(dtype))
    # float32 is kept, and the variance is computed at single precision
    rtol = 1e-6 if dtype is np.float32 else 1e-12
    assert_allclose(res, expected, rtol=rtol)


@pytest.mark.parametrize(
    "dtype",
    [np.int8, np.uint8, np.intp, np.float32, np.float64],
    ids=lambda dt: np.dtype(dt).name,
)
@pytest.mark.parametrize("method_var", ["score", "alt"])
@pytest.mark.parametrize(
    "func, dispersion",
    [(power_equivalence_poisson_2indep, 1), (power_equivalence_neginb_2indep, 0.5)],
)
def test_power_equivalence_margin_dtypes(func, dispersion, method_var, dtype):
    # integer margins are converted to double; the log of int8 and uint8
    # margins was half precision, and changed the power by up to 3e-4
    low, upp = np.array([0, 1]), np.array([2, 3])
    kwds = {"rate1": 5.0, "rate2": 5.2, "nobs1": 20, "method_var": method_var}
    kwds["dispersion"] = dispersion
    expected = func(**kwds, low=low.astype(np.float64), upp=upp.astype(np.float64))
    res = func(**kwds, low=low.astype(dtype), upp=upp.astype(dtype))
    # the log of float32 margins is single precision
    rtol = 1e-6 if dtype is np.float32 else 1e-12
    assert_allclose(res, expected, rtol=rtol)


@pytest.mark.parametrize(
    "dtype",
    [np.int8, np.intp, np.float32, np.float64],
    ids=lambda dt: np.dtype(dt).name,
)
@pytest.mark.parametrize(
    "func", [smr.tost_poisson_2indep, nonequivalence_poisson_2indep]
)
def test_equivalence_tests_margin_dtypes(func, dtype):
    # integer margins are converted to double; the score test of the
    # difference multiplies the margin by 4, which overflowed for int8
    low, upp = np.array([-40, -3]), np.array([40, 3])
    counts = {"count1": 6000, "exposure1": 100, "count2": 6400, "exposure2": 100}
    kwds = {**counts, "method": "score", "compare": "diff"}
    expected = func(**kwds, low=low.astype(np.float64), upp=upp.astype(np.float64))
    res = func(**kwds, low=low.astype(dtype), upp=upp.astype(dtype))
    assert_allclose(res.statistic, expected.statistic, rtol=1e-12)
    assert_allclose(res.pvalue, expected.pvalue, rtol=1e-12)
    # the one-sided tests use the margins as the null values
    assert_allclose(res.results_larger.value, low, rtol=1e-15)
    assert_allclose(res.results_smaller.value, upp, rtol=1e-15)


_VALUE_DTYPES = [np.int8, np.uint8, np.intp, np.float32, np.float64]


def _convert_values(values, container):
    # the null values in a container, a NumPy scalar is the last value
    if container == "numpy scalar":
        return values[-1]
    if container == "list":
        return values.tolist()
    if container == "tuple":
        return tuple(values.tolist())
    if container == "Series":
        return pd.Series(values, index=pd.Index(["a", "b"], name="group"))
    return values


@pytest.mark.parametrize("dtype", _VALUE_DTYPES, ids=lambda dt: np.dtype(dt).name)
@pytest.mark.parametrize(
    "container", ["numpy scalar", "ndarray", "Series", "list", "tuple"]
)
@pytest.mark.parametrize("method", ["score", "wald"])
def test_poisson_2indep_diff_value_types(method, container, dtype):
    # value is converted as the counts are: integer values to double, lists
    # and tuples to arrays. The score test multiplies the value by 4, which
    # overflowed for int8 values from 32 (an int8 Series from 5) and repeated
    # a list instead of multiplying it, and gave wrong statistics.
    values = np.array([36, 40], dtype=dtype)
    kwds = {"count1": 4300, "exposure1": 100, "count2": 500, "exposure2": 100}
    kwds.update(method=method, compare="diff")
    value = _convert_values(values, container)
    # float32 is kept, and part of the arithmetic is at single precision
    rtol = 1e-5 if dtype is np.float32 else 1e-12
    expected = smr.test_poisson_2indep(
        **kwds, value=np.asarray(value, dtype=np.float64)
    )
    res = smr.test_poisson_2indep(**kwds, value=value)
    assert_allclose(res.statistic, expected.statistic, rtol=rtol)
    assert_allclose(res.pvalue, expected.pvalue, rtol=rtol)
    assert_allclose(res.value, np.asarray(value, dtype=np.float64), rtol=1e-15)
    if container == "Series":
        # pandas values are kept, as before
        assert isinstance(res.statistic, pd.Series)
        assert res.statistic.index.equals(value.index)


@pytest.mark.parametrize("dtype", _VALUE_DTYPES, ids=lambda dt: np.dtype(dt).name)
@pytest.mark.parametrize("method", ["score", "wald"])
def test_etest_poisson_2indep_diff_value_dtypes(method, dtype):
    # integer values are converted to double. The constrained estimates of
    # the rates multiply the value by 4, which overflowed for int8 values
    # from 32, and the p-value was nan or the grid could not be computed.
    counts = (45, 1, 8, 1)
    value = np.array(35, dtype=dtype)[()]
    rtol = 1e-5 if dtype is np.float32 else 1e-12
    expected = etest_poisson_2indep(*counts, value=35.0, method=method, compare="diff")
    res = etest_poisson_2indep(*counts, value=value, method=method, compare="diff")
    assert_allclose(res, expected, rtol=rtol)
    # the p-value is not at a bound, the null distribution is used
    assert 0.5 < expected[1] < 0.9

    res = smr.test_poisson_2indep(
        *counts, value=value, method="etest-" + method, compare="diff"
    )
    assert_allclose(res.statistic, expected[0], rtol=rtol)
    assert_allclose(res.pvalue, expected[1], rtol=rtol)


@pytest.mark.parametrize("dtype", _VALUE_DTYPES, ids=lambda dt: np.dtype(dt).name)
@pytest.mark.parametrize("container", ["numpy scalar", "ndarray", "Series"])
@pytest.mark.parametrize("method", ["score", "wald"])
def test_poisson_value_dtypes(method, container, dtype):
    # integer values are converted to double. The score test multiplies the
    # value by the dispersion, which overflowed for an int8 value and an
    # integer dispersion and gave a nan statistic.
    values = np.array([100, 110], dtype=dtype)
    kwds = {"method": method, "dispersion": 2}
    value = _convert_values(values, container)
    # float32 is kept, and part of the arithmetic is at single precision
    rtol = 1e-5 if dtype is np.float32 else 1e-12
    expected = smr.test_poisson(10500, 100, np.asarray(value, dtype=np.float64), **kwds)
    res = smr.test_poisson(10500, 100, value, **kwds)
    assert_allclose(res.statistic, expected.statistic, rtol=rtol)
    assert_allclose(res.pvalue, expected.pvalue, rtol=rtol)
    # closed form of the score statistic, (rate - value) / sqrt(2 * value / nobs)
    if method == "score":
        value64 = np.asarray(value, dtype=np.float64)
        stat = (105 - value64) / np.sqrt(2 * value64 / 100)
        assert_allclose(res.statistic, stat, rtol=rtol)
    if container == "Series":
        assert isinstance(res.statistic, pd.Series)
        assert res.statistic.index.equals(value.index)


@pytest.mark.parametrize("dtype", _VALUE_DTYPES, ids=lambda dt: np.dtype(dt).name)
@pytest.mark.parametrize("container", ["numpy scalar", "ndarray", "list", "tuple"])
@pytest.mark.parametrize("method_var", ["score", "alt"])
def test_power_poisson_diff_2indep_value_types(method_var, container, dtype):
    # integer values are converted to double, lists and tuples to arrays. The
    # score variance multiplies the value by 4, which overflowed for int8
    # values from 32 and gave a nan power; lists raised a TypeError.
    values = np.array([36, 40], dtype=dtype)
    kwds = {"rate1": 100.0, "rate2": 55.0, "nobs1": 20, "method_var": method_var}
    value = _convert_values(values, container)
    # float32 is kept, and part of the arithmetic is at single precision
    rtol = 1e-5 if dtype is np.float32 else 1e-12
    expected = power_poisson_diff_2indep(
        **kwds, value=np.asarray(value, dtype=np.float64)
    )
    res = power_poisson_diff_2indep(**kwds, value=value)
    assert_allclose(res.power, expected.power, rtol=rtol)
    assert_allclose(res.std_null, expected.std_null, rtol=rtol)
    # the power is not at a bound
    assert np.all((expected.power > 0.4) & (expected.power < 0.99))


@pytest.mark.parametrize(
    "count1, exposure1, count2, exposure2, alpha, expected",
    [
        # Fieller interval for the square root of the counts plus 0.5
        # (Price and Bonett 2000), computed with mpmath
        (30, 40, 7, 30, 0.05, (1.47154318121965, 7.79924774711104)),
        (41, 2969, 15, 1106, 0.05, (0.572597458480372, 1.88405289435914)),
        (30, 100, 30, 100, 0.05, (0.601326646534805, 1.66298966753358)),
        (30, 40, 7, 30, 0.1, (1.64315068905795, 6.53938273635582)),
        (41, 2969, 15, 1106, 0.1, (0.624299391492279, 1.68582171890881)),
        (30, 100, 30, 100, 0.01, (0.509107956357521, 1.96421994100157)),
    ],
)
def test_confint_poisson_2indep_sqrtcc(
    count1, exposure1, count2, exposure2, alpha, expected
):
    kwds = {"method": "sqrtcc", "compare": "ratio", "alpha": alpha}
    ci = confint_poisson_2indep(count1, exposure1, count2, exposure2, **kwds)
    assert_allclose(ci, expected, rtol=1e-12)

    # the interval is for the ratio of rates, so it scales with the exposures
    ci_scaled = confint_poisson_2indep(
        count1, 10 * exposure1, count2, exposure2, **kwds
    )
    assert_allclose(ci_scaled, np.asarray(ci) / 10, rtol=1e-12)

    # at the limits the square root statistic equals the critical value
    crit = stats.norm.isf(alpha / 2)
    for ratio in ci:
        th = np.sqrt(ratio * exposure1 / exposure2)
        stat = 2 * (np.sqrt(count1 + 0.5) - th * np.sqrt(count2 + 0.5))
        assert_allclose(np.abs(stat) / np.sqrt(1 + th**2), crit, rtol=1e-12)


# Fieller set of th = sqrt(mu1 / mu2) >= 0 for small counts, computed with
# mpmath at 40 digits from the roots of the quadratic. The exposures are 10 and
# 10, so the interval for the ratio of the rates is the one for th**2.
sqrtcc_small_counts = [
    # count2 + 0.5 <= crit**2 / 4: the set is unbounded above
    (5, 0, 0.05, (1.38437226171637, np.inf)),
    (5, 1, 0.01, (0.431336745037868, np.inf)),
    (2, 1, 0.01, (0.0463611940547854, np.inf)),
    # count1 + 0.5 <= crit**2 / 4: the lower root is negative
    (0, 3, 0.05, (0.0, 1.42479513204755)),
    (0, 3, 0.01, (0.0, 3.19955094443433)),
    # both: the set contains every th >= 0, with and without real roots
    (0, 0, 0.05, (0.0, np.inf)),
    (0, 0, 0.01, (0.0, np.inf)),
    (1, 1, 0.01, (0.0, np.inf)),
]


@pytest.mark.filterwarnings("error")
@pytest.mark.parametrize("count1, count2, alpha, expected", sqrtcc_small_counts)
def test_confint_poisson_2indep_sqrtcc_small_counts(count1, count2, alpha, expected):
    ci = confint_poisson_2indep(
        count1, 10, count2, 10, method="sqrtcc", compare="ratio", alpha=alpha
    )
    assert_allclose(ci, expected, rtol=1e-12)


@pytest.mark.filterwarnings("error")
def test_confint_poisson_2indep_sqrtcc_array_like():
    # lists and arrays give the same limits as one call for each element
    count1, count2, alpha = [30, 5, 0, 0], [7, 0, 3, 0], 0.05
    expected = np.array(
        [
            confint_poisson_2indep(
                c1, 10, c2, 10, method="sqrtcc", compare="ratio", alpha=alpha
            )
            for c1, c2 in zip(count1, count2, strict=True)
        ]
    )
    for counts in [(count1, count2), tuple(np.asarray(c) for c in (count1, count2))]:
        ci = confint_poisson_2indep(
            counts[0], 10, counts[1], 10, method="sqrtcc", compare="ratio", alpha=alpha
        )
        assert_allclose(np.column_stack(ci), expected, rtol=1e-12)


# Pandas arguments are used by position, as arrays, and the arrays of the
# results that have the shape of the pandas arguments get their index.
# Each case: the function, its array arguments and other keyword arguments.
_COUNTS_2INDEP = {
    "count1": [60, 6, 30],
    "exposure1": [51.0, 50.0, 60.0],
    "count2": [30, 3, 35],
    "exposure2": [54.0, 49.0, 61.0],
}
_RATES_POWER = {
    "rate1": [0.1, 0.12, 0.2],
    "rate2": [0.15, 0.15, 0.25],
    "nobs1": [300, 400, 500],
}
_RATES_EQUIV = {
    "rate1": [0.1, 0.11, 0.2],
    "rate2": [0.1, 0.1, 0.21],
    "nobs1": [1000, 1500, 2000],
    "low": [0.8, 0.75, 0.85],
    "upp": [1.25, 1.3, 1.2],
}
_SETTINGS_POWER = {
    "nobs_ratio": [1.0, 2.0, 1.5],
    "exposure": [1.0, 2.0, 1.0],
    "alpha": [0.05, 0.1, 0.05],
}
_PANDAS_CASES = {
    **{
        f"test_poisson {method}": (
            smr.test_poisson,
            {"count": [10, 12, 9], "nobs": [2.0, 3.0, 2.5], "value": [4.0, 4.5, 3.0]},
            {"method": method},
        )
        for method in method_names_poisson_1samp["test"]
    },
    **{
        f"confint_poisson {method}": (
            confint_poisson,
            {
                "count": [0, 2, 9],
                "exposure": [1.0, 2.0, 2.5],
                "alpha": [0.05, 0.1, 0.05],
            },
            {"method": method},
        )
        for method in vectorized_methods
    },
    "confint_poisson exact-c larger": (
        confint_poisson,
        {"count": [0, 2, 9], "exposure": [1.0, 2.0, 2.5], "alpha": [0.05, 0.1, 0.05]},
        {"method": "exact-c", "alternative": "larger"},
    ),
    **{
        f"{func.__name__} {alternative}": (
            func,
            {
                "count": [15, 30, 150],
                "exposure": [1.0, 2.0, 100.0],
                "prob": [0.95, 0.9, 0.5],
                "alpha": [0.05, 0.1, 0.05],
            },
            {"method": "score", "alternative": alternative},
        )
        for func in (tolerance_int_poisson, confint_quantile_poisson)
        for alternative in ("two-sided", "larger")
    },
    **{
        f"test_poisson_2indep {method} ratio": (
            smr.test_poisson_2indep,
            {**_COUNTS_2INDEP, "value": [1.0, 1.2, 0.8]},
            {"method": method},
        )
        # the e-tests take scalar counts only, and the conditional tests use
        # scipy.stats.binomtest, which takes arrays in recent SciPy only
        for method in method_names_poisson_2indep["test"]["ratio"]
        if not method.startswith("etest") and method not in ("exact-cond", "cond-midp")
    },
    **{
        f"test_poisson_2indep {method} diff": (
            smr.test_poisson_2indep,
            {**_COUNTS_2INDEP, "value": [0.0, 0.05, -0.1]},
            {"method": method, "compare": "diff"},
        )
        for method in method_names_poisson_2indep["test"]["diff"]
        if not method.startswith("etest")
    },
    **{
        f"{func.__name__} {compare}": (
            func,
            {**_COUNTS_2INDEP, "low": low, "upp": upp},
            {"compare": compare},
        )
        for func in (smr.tost_poisson_2indep, nonequivalence_poisson_2indep)
        for compare, low, upp in (
            ("ratio", [0.8, 0.7, 0.9], [1.25, 1.4, 1.1]),
            ("diff", [-0.2, -0.3, -0.1], [0.2, 0.3, 0.1]),
        )
    },
    **{
        f"confint_poisson_2indep {method} {compare}": (
            confint_poisson_2indep,
            {**_COUNTS_2INDEP, "alpha": [0.05, 0.1, 0.05]},
            {"method": method, "compare": compare},
        )
        for compare in ("ratio", "diff")
        for method in method_names_poisson_2indep["confint"][compare]
    },
    **{
        f"power_poisson_ratio_2indep {method_var} {return_results}": (
            power_poisson_ratio_2indep,
            {
                **_RATES_POWER,
                **_SETTINGS_POWER,
                "value": [1.0, 1.1, 0.9],
                "dispersion": [1.0, 1.2, 0.8],
            },
            {"method_var": method_var, "return_results": return_results},
        )
        for method_var in ("alt", "score")
        for return_results in (True, False)
    },
    **{
        f"power_equivalence_poisson_2indep {method_var}": (
            power_equivalence_poisson_2indep,
            {**_RATES_EQUIV, **_SETTINGS_POWER, "dispersion": [1.0, 1.2, 0.8]},
            {"method_var": method_var, "return_results": True},
        )
        for method_var in ("alt", "score")
    },
    **{
        f"power_poisson_diff_2indep {method_var}": (
            power_poisson_diff_2indep,
            {
                **_RATES_POWER,
                "nobs_ratio": [1.0, 2.0, 1.5],
                "alpha": [0.05, 0.1, 0.05],
                "value": [0.0, 0.01, -0.02],
            },
            {"method_var": method_var},
        )
        for method_var in ("alt", "score")
    },
    **{
        f"power_negbin_ratio_2indep {method_var}": (
            power_negbin_ratio_2indep,
            {
                **_RATES_POWER,
                **_SETTINGS_POWER,
                "value": [1.0, 1.1, 0.9],
                "dispersion": [0.5, 0.2, 0.1],
            },
            {"method_var": method_var},
        )
        for method_var in ("alt", "score", "ftotal")
    },
    **{
        f"power_equivalence_neginb_2indep {method_var}": (
            power_equivalence_neginb_2indep,
            {**_RATES_EQUIV, **_SETTINGS_POWER, "dispersion": [0.5, 0.2, 0.1]},
            {"method_var": method_var, "return_results": True},
        )
        for method_var in ("alt", "score", "ftotal")
    },
}
_PANDAS_INDEX = pd.Index(["a", "b", "c"], name="group")


def _result_items(res, path="res"):
    # the values of a result by attribute path, also in tuples and in the
    # results of the one-sided tests
    if dataclasses.is_dataclass(res):
        for field in dataclasses.fields(res):
            yield from _result_items(getattr(res, field.name), f"{path}.{field.name}")
    elif isinstance(res, tuple):
        for i, value in enumerate(res):
            yield from _result_items(value, f"{path}[{i}]")
    elif res is not None and not isinstance(res, str):
        yield path, res


def _assert_pandas_results(res, expected, template):
    # The arrays of the result for array arguments that have the shape of the
    # pandas arguments are pandas objects with their index and the same
    # values, other values have the same type and value.
    items, expected_items = dict(_result_items(res)), dict(_result_items(expected))
    assert items.keys() == expected_items.keys()
    n_pandas = 0
    for path, value in expected_items.items():
        actual = items[path]
        if np.shape(value) == template.shape:
            assert isinstance(actual, type(template)), path
            assert actual.index.equals(template.index), path
            if isinstance(template, pd.DataFrame):
                assert actual.columns.equals(template.columns), path
            actual = actual.to_numpy()
            n_pandas += 1
        else:
            assert type(actual) is type(value), path
        assert_allclose(actual, value, rtol=1e-14, atol=0, err_msg=path)
    return n_pandas


@pytest.mark.parametrize("case", sorted(_PANDAS_CASES))
@pytest.mark.parametrize("pandas_args", ["all", "first", "last", "first, ndarrays"])
def test_rates_pandas_results(case, pandas_args):
    # Series arguments give the results for their values as ndarrays, with the
    # index, also mixed with scalar and ndarray arguments. The arguments that
    # are not Series are scalars, or ndarrays in "first, ndarrays".
    func, arrays, kwds = _PANDAS_CASES[case]
    names = list(arrays)
    series = {"all": names, "last": names[-1:]}.get(pandas_args, names[:1])
    other = (
        np.asarray
        if pandas_args in ("all", "first, ndarrays")
        else (lambda values: values[0])
    )
    args = {
        name: np.asarray(values) if name in series else other(values)
        for name, values in arrays.items()
    }
    expected = func(**args, **kwds)
    for name in series:
        args[name] = pd.Series(args[name], index=_PANDAS_INDEX)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        res = func(**args, **kwds)
    template = args[series[0]]
    n_pandas = _assert_pandas_results(res, expected, template)
    # the main result, and the echoed Series arguments, are Series
    assert n_pandas > 0
    for path, value in _result_items(res):
        if path in (f"res.{name}" for name in series) or path.endswith(".alpha"):
            if np.ndim(value) > 0:
                assert isinstance(value, pd.Series), path


@pytest.mark.parametrize("case", sorted(_PANDAS_CASES))
def test_rates_pandas_dataframe(case):
    func, arrays, kwds = _PANDAS_CASES[case]
    # two columns, the second with the values in reverse order
    arrays = {
        name: np.column_stack([values, values[::-1]]) for name, values in arrays.items()
    }
    expected = func(**arrays, **kwds)
    frames = {
        name: pd.DataFrame(values, index=_PANDAS_INDEX, columns=["x", "y"])
        for name, values in arrays.items()
    }
    res = func(**frames, **kwds)
    template = next(iter(frames.values()))
    assert _assert_pandas_results(res, expected, template) > 0


@pytest.mark.parametrize("case", sorted(_PANDAS_CASES))
def test_rates_lists(case):
    # lists give the results of ndarrays; some methods of
    # confint_poisson_2indep and the negative binomial power raised a
    # TypeError for lists
    func, arrays, kwds = _PANDAS_CASES[case]
    expected = func(**{name: np.asarray(x) for name, x in arrays.items()}, **kwds)
    res = func(**{name: list(x) for name, x in arrays.items()}, **kwds)
    items, expected_items = dict(_result_items(res)), dict(_result_items(expected))
    assert items.keys() == expected_items.keys()
    for path, value in expected_items.items():
        assert type(items[path]) is type(value), path
        assert_allclose(items[path], value, rtol=1e-14, atol=0, err_msg=path)


@pytest.mark.parametrize("case", sorted(_PANDAS_CASES))
def test_rates_pandas_different_indexes(case):
    # Series with different indexes are used by position, and no index labels
    # the results, which are ndarrays as for ndarray arguments. Some methods
    # aligned some Series by label, so that a result mixed values of different
    # rows. The labels in another order will be matched after statsmodels 0.18
    # is released, which gives a warning.
    func, arrays, kwds = _PANDAS_CASES[case]
    args = {name: np.asarray(values) for name, values in arrays.items()}
    expected = func(**args, **kwds)
    first, second = list(args)[:2]
    args[first] = pd.Series(args[first], index=_PANDAS_INDEX)
    args[second] = pd.Series(args[second], index=_PANDAS_INDEX[::-1])
    with pytest.warns(LabelMatchingWarning, match="will be reordered"):
        res = func(**args, **kwds)
    items, expected_items = dict(_result_items(res)), dict(_result_items(expected))
    assert items.keys() == expected_items.keys()
    for path, value in expected_items.items():
        assert type(items[path]) is type(value), path
        assert_allclose(items[path], value, rtol=1e-14, atol=0, err_msg=path)


@pytest.mark.parametrize(
    "names, expected",
    [(["x", "x"], "x"), (["x", "y"], None), ([None, "x"], None)],
)
def test_rates_pandas_names(names, expected):
    # Series results have the name that the Series arguments share
    counts = [
        pd.Series(values, index=_PANDAS_INDEX, name=name)
        for values, name in zip(([60, 6, 30], [30, 3, 35]), names, strict=True)
    ]
    res = smr.test_poisson_2indep(counts[0], 51.0, counts[1], 54.0)
    for value in (res.statistic, res.pvalue, res.ratio):
        assert value.name == expected
    ci = confint_poisson_2indep(counts[0], 51.0, counts[1], 54.0, method="waldcc")
    assert [bound.name for bound in ci] == [expected, expected]


def test_rates_pandas_echoed_arguments():
    # result attributes that repeat a pandas argument are pandas objects
    # again, as in statsmodels 0.15
    low = pd.Series([-0.2, -0.1], index=_PANDAS_INDEX[:2])
    upp = pd.Series([0.2, 0.1], index=_PANDAS_INDEX[:2])
    res = smr.tost_poisson_2indep(60, 51.0, 30, 54.0, low, upp, compare="diff")
    for value, margin in [
        (res.equiv_limits[0], low),
        (res.equiv_limits[1], upp),
        (res.results_larger.value, low),
        (res.results_smaller.value, upp),
    ]:
        pd.testing.assert_series_equal(value, margin)
    # Series with different names give results without a name
    alpha = pd.Series([0.05, 0.1], index=_PANDAS_INDEX[:2], name="alpha")
    nobs1 = pd.Series([300, 400], index=_PANDAS_INDEX[:2], name="nobs")
    for func in (
        power_poisson_ratio_2indep,
        power_negbin_ratio_2indep,
        power_poisson_diff_2indep,
    ):
        res = func(0.1, 0.15, nobs1, alpha=alpha)
        pd.testing.assert_series_equal(res.alpha, alpha.rename(None))
        pd.testing.assert_series_equal(res.nobs_1, nobs1.astype(float).rename(None))
        expected = func(0.1, 0.15, nobs1.to_numpy(), alpha=alpha.to_numpy())
        pd.testing.assert_series_equal(
            res.power, pd.Series(expected.power, index=_PANDAS_INDEX[:2])
        )


# Labelled inputs are paired by position, with a LabelMatchingWarning where
# matching them by label changes the result, and matched by label with the
# option future.match_labels. The expected values are those of the inputs put
# in order by hand.
OPTION = "future.match_labels"
LAB = ["d", "b", "a", "c"]
PERM = [2, 0, 3, 1]
_TWO_SAMPLES = {
    "count1": [3.0, 8.0, 5.0, 12.0],
    "exposure1": [10.0, 20.0, 15.0, 30.0],
    "count2": [7.0, 2.0, 9.0, 4.0],
    "exposure2": [12.0, 15.0, 25.0, 18.0],
}
_ONE_SAMPLE = {
    "count": [3.0, 8.0, 5.0, 12.0],
    "exposure": [10.0, 20.0, 15.0, 30.0],
    "prob": [0.9, 0.95, 0.8, 0.99],
    "alpha": [0.05, 0.1, 0.01, 0.2],
}
_RATES = {
    "rate1": [0.5, 1.0, 1.5, 2.0],
    "rate2": [0.6, 1.4, 1.2, 2.5],
    "nobs1": [50.0, 80.0, 100.0, 60.0],
}


def _with_kwds(func, **kwds):
    def call(**args):
        return func(**args, **kwds)

    return call


LABEL_SITES = {
    "test_poisson": (
        _with_kwds(smr.test_poisson, method="score"),
        {
            "count": _ONE_SAMPLE["count"],
            "nobs": _ONE_SAMPLE["exposure"],
            "value": [0.3, 0.5, 0.25, 0.4],
        },
    ),
    "confint_poisson": (
        _with_kwds(confint_poisson, method="exact-c"),
        {k: _ONE_SAMPLE[k] for k in ("count", "exposure", "alpha")},
    ),
    "tolerance_int_poisson": (
        _with_kwds(tolerance_int_poisson, method="score"),
        _ONE_SAMPLE,
    ),
    "confint_quantile_poisson": (
        _with_kwds(confint_quantile_poisson, method="score"),
        _ONE_SAMPLE,
    ),
    "test_poisson_2indep": (smr.test_poisson_2indep, _TWO_SAMPLES),
    "tost_poisson_2indep": (
        _with_kwds(smr.tost_poisson_2indep, low=0.5, upp=2.0),
        _TWO_SAMPLES,
    ),
    "nonequivalence_poisson_2indep": (
        _with_kwds(nonequivalence_poisson_2indep, low=0.5, upp=2.0),
        _TWO_SAMPLES,
    ),
    "confint_poisson_2indep": (
        _with_kwds(confint_poisson_2indep, method="wald-log"),
        _TWO_SAMPLES,
    ),
    "power_poisson_ratio_2indep": (
        power_poisson_ratio_2indep,
        {**_RATES, "nobs_ratio": [1.0, 2.0, 0.5, 1.5], "alpha": [0.05, 0.1, 0.01, 0.2]},
    ),
    "power_equivalence_poisson_2indep": (
        _with_kwds(power_equivalence_poisson_2indep, return_results=True),
        {**_RATES, "low": [0.5, 0.4, 0.6, 0.3], "upp": [2.0, 2.5, 1.8, 3.0]},
    ),
    "power_poisson_diff_2indep": (
        power_poisson_diff_2indep,
        {**_RATES, "nobs_ratio": [1.0, 2.0, 0.5, 1.5], "alpha": [0.05, 0.1, 0.01, 0.2]},
    ),
    "power_negbin_ratio_2indep": (
        power_negbin_ratio_2indep,
        {**_RATES, "dispersion": [0.01, 0.1, 0.05, 0.2]},
    ),
    "power_equivalence_neginb_2indep": (
        _with_kwds(power_equivalence_neginb_2indep, return_results=True),
        {
            **_RATES,
            "low": [0.5, 0.4, 0.6, 0.3],
            "upp": [2.0, 2.5, 1.8, 3.0],
            "dispersion": [0.01, 0.1, 0.05, 0.2],
        },
    ),
}


def _labelled(values, index=LAB):
    return {name: pd.Series(v, index=index) for name, v in values.items()}


def _arrays(values):
    return {name: np.asarray(v) for name, v in values.items()}


def _assert_same(res, expected):
    # the same types, labels and values
    items, expected_items = dict(_result_items(res)), dict(_result_items(expected))
    assert items.keys() == expected_items.keys()
    for path, value in expected_items.items():
        assert type(items[path]) is type(value), path
        if isinstance(value, pd.Series):
            pd.testing.assert_series_equal(items[path], value, rtol=1e-13, obj=path)
        else:
            assert_allclose(items[path], value, rtol=1e-13, atol=0, err_msg=path)


def _assert_values(res, expected):
    # the same values, whatever the types and labels
    items, expected_items = dict(_result_items(res)), dict(_result_items(expected))
    assert items.keys() == expected_items.keys()
    for path, value in expected_items.items():
        assert_allclose(
            np.asarray(items[path]), np.asarray(value), rtol=1e-13, err_msg=path
        )


def _check_warning(record, site, text):
    # one warning, also where the function calls another one
    assert len(record) == 1
    message = str(record[0].message)
    assert message.startswith(f"{site} pairs labelled inputs by position")
    assert text in message
    # the warning points at the call in this file
    assert record[0].filename == __file__


@pytest.mark.parametrize("site", list(LABEL_SITES))
def test_rates_labels_reordered(site):
    func, values = LABEL_SITES[site]
    name = list(values)[1]
    reordered = _labelled(values)
    reordered[name] = reordered[name].iloc[::-1]
    by_position = _arrays(values)
    by_position[name] = by_position[name][::-1]
    with pytest.warns(LabelMatchingWarning) as record:
        res = func(**reordered)
    _check_warning(record, site, f"{name}.index has the labels of")
    # the result of before: by position, and not labelled
    _assert_same(res, func(**by_position))
    with option_context(OPTION, True), warnings.catch_warnings():
        warnings.simplefilter("error", LabelMatchingWarning)
        res = func(**reordered)
        expected = func(**_labelled(values))
    _assert_same(res, expected)
    _assert_values(res, func(**_arrays(values)))


@pytest.mark.parametrize("site", list(LABEL_SITES))
def test_rates_labels_different(site):
    func, values = LABEL_SITES[site]
    first, name = list(values)[:2]
    inputs = _labelled(values)
    inputs[name] = pd.Series(values[name], index=["w", "x", "y", "z"])
    with pytest.warns(LabelMatchingWarning) as record:
        res = func(**inputs)
    _check_warning(record, site, "which will raise a ValueError")
    _assert_same(res, func(**_arrays(values)))
    msg = f"{site}: {name}.index and {first}.index have different labels"
    with option_context(OPTION, True), pytest.raises(ValueError, match=msg):
        func(**inputs)


@pytest.mark.parametrize("case", ["arrays", "labels", "default index"])
@pytest.mark.parametrize("site", list(LABEL_SITES))
def test_rates_labels_unchanged(site, case):
    # The same result with either rule: no warning
    func, values = LABEL_SITES[site]
    if case == "arrays":
        inputs = _arrays(values)
    else:
        inputs = _labelled(values)
        if case == "default index":
            name = list(values)[1]
            inputs[name] = pd.Series(values[name])
    with warnings.catch_warnings():
        warnings.simplefilter("error", LabelMatchingWarning)
        res = func(**inputs)
        with option_context(OPTION, True):
            res_on = func(**inputs)
    _assert_values(res, func(**_arrays(values)))
    if case == "default index":
        # labelled with the option on
        _assert_values(res_on, res)
    else:
        _assert_same(res_on, res)


@pytest.mark.parametrize("site", list(LABEL_SITES))
def test_rates_labels_shuffled_default_index(site):
    func, values = LABEL_SITES[site]
    name = list(values)[1]
    inputs = _labelled(values, pd.RangeIndex(4))
    inputs[name] = inputs[name].iloc[PERM]
    by_position = _arrays(values)
    by_position[name] = by_position[name][PERM]
    with pytest.warns(LabelMatchingWarning, match="labels of"):
        res = func(**inputs)
    _assert_same(res, func(**by_position))
    with option_context(OPTION, True):
        res = func(**inputs)
    # all inputs in the order of the shuffled labels
    _assert_values(res, func(**{k: v[PERM] for k, v in _arrays(values).items()}))


def _to_numpy(inputs):
    return {
        name: x.to_numpy() if isinstance(x, (pd.Series, pd.DataFrame)) else x
        for name, x in inputs.items()
    }


@pytest.mark.parametrize("site", list(LABEL_SITES))
def test_rates_labels_series_columns(site):
    # A Series next to a DataFrame is paired with the columns, as NumPy pairs
    # a 1-d array with the last axis: by position as before, with a warning
    # for labels in another order, and by label with the option on
    func, values = LABEL_SITES[site]
    first, second = list(values)[:2]
    inputs = {name: v[0] for name, v in values.items()}
    frame = np.c_[values[first], values[first][::-1]]
    inputs[first] = pd.DataFrame(frame, index=LAB, columns=["u", "v"])
    inputs[second] = pd.Series(values[second][:2], index=["u", "v"])
    reordered = dict(inputs, **{second: inputs[second].iloc[::-1]})
    with warnings.catch_warnings():
        warnings.simplefilter("error", LabelMatchingWarning)
        res = func(**inputs)
        with option_context(OPTION, True):
            res_on = func(**inputs)
            res_reordered_on = func(**reordered)
    _assert_same(res, func(**_to_numpy(inputs)))
    _assert_values(res_on, res)
    _assert_values(res_reordered_on, res)
    for result in (res_on, res_reordered_on):
        for path, value in _result_items(result):
            if np.shape(value) == (4, 2):
                assert isinstance(value, pd.DataFrame), path
                assert list(value.index) == LAB
                assert list(value.columns) == ["u", "v"]
    with pytest.warns(LabelMatchingWarning) as record:
        res = func(**reordered)
    _check_warning(record, site, f"{second}.index has the labels of")
    _assert_same(res, func(**_to_numpy(reordered)))


@pytest.mark.parametrize("option", [False, True])
def test_rates_labels_single_value(option):
    # A single labelled value broadcasts like a scalar, whatever its label
    count = pd.Series([3.0, 8.0, 5.0], index=["a", "b", "c"])
    exposure = pd.Series([10.0], index=["x"])
    with option_context(OPTION, option), warnings.catch_warnings():
        warnings.simplefilter("error", LabelMatchingWarning)
        low, upp = confint_poisson(count, exposure, method="exact-c")
    expected = confint_poisson(count.to_numpy(), 10.0, method="exact-c")
    assert_allclose(low, expected[0], rtol=1e-13)
    assert_allclose(upp, expected[1], rtol=1e-13)


def test_rates_labels_output():
    # With the option on, the results have the reference labels
    count = pd.Series([3.0, 8.0], index=["a", "b"])
    exposure = pd.Series([20.0, 10.0], index=["b", "a"])
    expected = smr.test_poisson_2indep(
        np.array([3.0, 8.0]), np.array([10.0, 20.0]), 5.0, 12.0
    )
    with option_context(OPTION, True):
        res = smr.test_poisson_2indep(count, exposure, 5.0, 12.0)
    for name in ("statistic", "pvalue", "ratio"):
        pd.testing.assert_series_equal(
            getattr(res, name),
            pd.Series(getattr(expected, name), index=["a", "b"]),
            rtol=1e-13,
        )
    # by position, with the warning, the results are not labelled
    with pytest.warns(LabelMatchingWarning, match="will be reordered"):
        res = smr.test_poisson_2indep(count, exposure, 5.0, 12.0)
    expected = smr.test_poisson_2indep(
        np.array([3.0, 8.0]), np.array([20.0, 10.0]), 5.0, 12.0
    )
    assert_allclose(res.statistic, expected.statistic, rtol=1e-13)
    assert isinstance(res.statistic, np.ndarray)


# Reference values for tests, intervals and power, see
# results/generate_results_rates.R for the packages
_results_dir = Path(__file__).resolve().parent / "results"
_r_tests = pd.read_csv(
    _results_dir / "rates_tests_r_results.csv", keep_default_na=False,
    na_values={"statistic": "", "count2": "", "exposure2": "", "upp": ""},
)
_r_power = pd.read_csv(_results_dir / "rates_power_r_results.csv")


@pytest.mark.parametrize(
    "method",
    ["wald", "waldccv", "score", "exact-c", "midp-c", "sqrt", "sqrt-a"],
)
def test_poisson_r(method):
    # R glm with identity link (wald, waldccv, score), also with dispersion, and
    # with square root link (sqrt, sqrt-a), and exactci poisson.exact
    df = _r_tests.query("func == 'test_poisson' and method == @method")
    assert len(df) == (12 if method in ["wald", "waldccv", "score"] else 6)
    for row in df.itertuples():
        res = smr.test_poisson(
            row.count1, row.exposure1, value=row.value, method=method,
            alternative=row.alternative, dispersion=row.dispersion,
        )
        # the statistic is nan for exact-c and midp-c
        assert_allclose(res, (row.statistic, row.pvalue), rtol=1e-10, err_msg=str(row))


@pytest.mark.parametrize(
    "compare, method",
    [
        ("diff", "score"),
        ("diff", "wald"),
        ("diff", "waldccv"),
        ("diff", "etest-score"),
        ("diff", "etest-wald"),
        ("ratio", "score"),
        ("ratio", "wald-log"),
        ("ratio", "exact-cond"),
        ("ratio", "cond-midp"),
        ("ratio", "etest-score"),
        ("ratio", "etest-wald"),
    ],
)
def test_poisson_2indep_r(compare, method):
    # R ratesci scoreci (score), glm (wald, waldccv, wald-log), exactci
    # poisson.exact (exact-cond, cond-midp) and sums over all outcomes with null
    # rates from glm (e-tests), with and without a null of equality
    df = _r_tests.query("compare == @compare and method == @method")
    df_test = df.query("func == 'test_poisson_2indep'")
    assert len(df_test) == (12 if method in ["exact-cond", "cond-midp"] else 18)
    # the null rates of the difference are limited by the glm iterations
    rtol = 1e-7 if method.startswith("etest") else 1e-10
    for row in df_test.itertuples():
        args = (row.count1, row.exposure1, row.count2, row.exposure2)
        kwds = {"value": row.value, "alternative": row.alternative, "compare": compare}
        expected = (row.statistic, row.pvalue)
        res = smr.test_poisson_2indep(*args, method=method, **kwds)
        assert_allclose(res, expected, rtol=rtol, err_msg=str(row))
        if method.startswith("etest"):
            res = etest_poisson_2indep(*args, method=method[6:], **kwds)
            assert_allclose(res, expected, rtol=rtol, err_msg=str(row))
    # equivalence, the larger p-value of the one-sided tests in R
    df_tost = df.query("func == 'tost_poisson_2indep'")
    assert len(df_tost) == 2
    for row in df_tost.itertuples():
        res = smr.tost_poisson_2indep(
            row.count1, row.exposure1, row.count2, row.exposure2, row.value, row.upp,
            method=method, compare=compare,
        )
        assert_allclose(res, (row.statistic, row.pvalue), rtol=rtol, err_msg=str(row))


@pytest.mark.parametrize("alternative", ["two-sided", "larger", "smaller"])
@pytest.mark.parametrize(
    "args", [(41, 28010, 15, 19017), (60, 51477.5, 30, 54308.7), (12, 20, 9, 11)]
)
def test_etest_poisson_2indep_scipy(args, alternative):
    # The E-test of Krishnamoorthy and Thomson (2004) in scipy. It has the same
    # null rates for value=0 only, otherwise it uses a moment estimator instead of
    # the constrained maximum likelihood estimator. scipy leaves out the outcome
    # with two zero counts, which has probability 7e-10 in the last sample.
    kwds = {"two-sided": "two-sided", "larger": "greater", "smaller": "less"}
    expected = stats.poisson_means_test(*args, alternative=kwds[alternative])
    res = etest_poisson_2indep(
        *args, method="wald", compare="diff", alternative=alternative
    )
    # scipy truncates the lower tail at 1e-10
    assert_allclose(res, (expected.statistic, expected.pvalue), rtol=2e-7)


@pytest.mark.parametrize(
    "func",
    [
        power_poisson_ratio_2indep,
        power_negbin_ratio_2indep,
        power_equivalence_poisson_2indep,
        power_equivalence_neginb_2indep,
        power_poisson_diff_2indep,
    ],
)
def test_power_r(func):
    # Power for unequal sample sizes. R MKpower power.nb.test for a null ratio of
    # 1 and rpact getPowerCounts for method_var="alt" and other null ratios. For
    # the other options the variance under the null is computed from the
    # constrained estimates of a glm.
    df = _r_power.query("func == @func.__name__")
    assert len(df) >= 4
    for row in df.itertuples():
        kwds = {
            "nobs_ratio": row.nobs_ratio,
            "alpha": row.alpha,
            "method_var": row.method_var,
            "return_results": False,
        }
        if func is not power_poisson_diff_2indep:
            kwds.update(exposure=row.exposure, dispersion=row.dispersion)
        args = (row.rate1, row.rate2, row.nobs1)
        if "equivalence" in func.__name__:
            power = func(*args, low=row.value, upp=row.upp, **kwds)
        else:
            kwds["value"] = row.value
            power = func(*args, alternative=row.alternative, **kwds)
        if row.source == "MKpower" and row.alternative == "two-sided":
            # MKpower has only the rejections in the direction of the effect
            kwds["alpha"] /= 2
            power -= func(*args, alternative="larger", **kwds)
        # limited by the glm iterations
        assert_allclose(power, row.power, rtol=1e-8, err_msg=str(row))


@pytest.mark.parametrize("method_var, nobs, power", [
    ("alt", 2705, 0.80012), ("score", 2709, 0.80001)
])
def test_power_equivalence_poisson_pass(method_var, nobs, power):
    # PASS documentation, Equivalence Tests for the Ratio of Two Poisson Rates,
    # examples 2a and 2b, which validate against Zhu (2017)
    res = power_equivalence_poisson_2indep(
        1, 1, nobs, low=0.9, upp=1 / 0.9, exposure=0.7, alpha=0.025,
        method_var=method_var,
    )
    assert_allclose(res, power, rtol=0, atol=6e-6)


@pytest.mark.parametrize(
    "count, exposure, alpha, sqrt, sqrt_a, waldccv, cipoisson",
    [
        (
            15, 400, 0.05,
            (0.02092364208470894, 0.05887818144115872),
            (0.02068789056503067, 0.05911393296083698),
            (0.01820903519119007, 0.05679096480880994),
            (0.02069037946492971, 0.06161134039482061),
        ),
        (
            7, 20, 0.1,
            (0.1662256111753824, 0.6014129751770028),
            (0.160473244554588, 0.6071653417977971),
            (0.1247691411811228, 0.5752308588188771),
            (0.1619271634397589, 0.6583622453053759),
        ),
    ],
)
def test_confint_poisson_r(count, exposure, alpha, sqrt, sqrt_a, waldccv, cipoisson):
    # R glm with square root link (sqrt, sqrt-a) and identity link (waldccv), and
    # survival cipoisson with method="anscombe" (sqrt-centcc)
    expected = {"sqrt": sqrt, "sqrt-a": sqrt_a, "sqrt-cent": sqrt_a, "waldccv": waldccv}
    for method, ci_r in expected.items():
        ci = confint_poisson(count, exposure, method=method, alpha=alpha)
        assert_allclose(ci, ci_r, rtol=1e-11, err_msg=method)
    # cipoisson does not subtract the 3/8, that were added to the count, from the
    # limits for the mean count
    ci = confint_poisson(count, exposure, method="sqrt-centcc", alpha=alpha)
    assert_allclose(np.add(ci, 3 / 8 / exposure), cipoisson, rtol=1e-11)


@pytest.mark.parametrize(
    "alpha, ci_r",
    [
        (0.01, (42.30570995408448, 82.45205936089506)),
        (0.05, (46.19373373481922, 76.70226300454827)),
        (0.2, (50.75030358043555, 70.67868799502938)),
    ],
)
def test_confint_poisson_sqrt_v_midp(alpha, ci_r):
    # The term (z**2 + 2) / 12 is the shift for which the square root interval
    # approximates the mid-p interval, here from R exactci poisson.exact. The error
    # is 2.5e-4, and about 5e-3 or more without the shift.
    ci = confint_poisson(60, 1, method="sqrt-v", alpha=alpha)
    assert_allclose(ci, ci_r, rtol=3e-4)


@pytest.mark.parametrize(
    "compare, method, ci_05, ci_10",
    [
        # R epitools rateratio.wald
        (
            "ratio", "wald-log",
            (1.361280126302506, 3.270516969129075),
            (1.460657014415905, 3.048004910715364),
        ),
        # inversion in R of the tests based on glm with log and square root link
        (
            "ratio", "score-log",
            (1.390341123384501, 3.434824947378186),
            (1.484175209670494, 3.147274034700612),
        ),
        (
            "ratio", "sqrtcc",
            (1.369628709428948, 3.301438038260234),
            (1.464664687112383, 3.057668917903078),
        ),
        # R glm with identity link
        (
            "diff", "wald",
            (0.0002581223514639487, 0.0009681978201711484),
            (0.0003152030265743421, 0.000911117145060755),
        ),
        (
            "diff", "waldccv",
            (0.0002561897310911798, 0.0009701304405439174),
            (0.0003135811204297681, 0.0009127390512053291),
        ),
    ],
)
def test_confint_poisson_2indep_r(compare, method, ci_05, ci_10):
    for alpha, ci_r in [(0.05, ci_05), (0.1, ci_10)]:
        ci = confint_poisson_2indep(
            60, 51477.5, 30, 54308.7, method=method, compare=compare, alpha=alpha
        )
        assert_allclose(ci, ci_r, rtol=1e-9)


@pytest.mark.parametrize("alternative", ["two-sided", "larger", "smaller"])
@pytest.mark.parametrize(
    "func, rates",
    [
        (power_poisson_ratio_2indep, (0.5, 0.6)),
        (power_poisson_diff_2indep, (0.6, 0.5)),
        (power_negbin_ratio_2indep, (0.5, 0.6)),
    ],
)
def test_power_2indep_nobs1_zero_deprecated(func, rates, alternative):
    # without observations the power is alpha with method_var="alt"
    kwds = {"alpha": 0.1, "alternative": alternative, "method_var": "alt"}
    kwds["return_results"] = False
    match = "nobs1 of 0 with method_var"
    with pytest.warns(FutureWarning, match=match):
        assert_allclose(func(*rates, 0, **kwds), 0.1, rtol=1e-12)
    with pytest.warns(FutureWarning, match=match):
        power = func(*rates, np.array([0, 50]), **kwds)
    assert_allclose(power, [0.1, func(*rates, 50, **kwds)], rtol=1e-12)
    # the other variances do not give alpha, and a power can be nan
    others = ["score"]
    if func is power_negbin_ratio_2indep:
        others.append("ftotal")
    for method_var in others:
        kwds["method_var"] = method_var
        for nobs1 in [0, np.array([0, 50])]:
            with pytest.raises(ValueError, match="nobs1 must be positive"):
                func(*rates, nobs1, **kwds)
    kwds["method_var"] = "alt"
    with (
        np.errstate(invalid="ignore"),
        pytest.raises(ValueError, match="nobs1 must be positive"),
    ):
        func(np.inf, 0.3, 0, **kwds)


@pytest.mark.parametrize("method_var", ["Score", "SCORE"])
def test_power_poisson_diff_method_var_case_deprecated(method_var):
    args = (0.6, 0.5, 100)
    with pytest.warns(FutureWarning, match="It is used as 'score'"):
        power = power_poisson_diff_2indep(
            *args, method_var=method_var, return_results=False
        )
    expected = power_poisson_diff_2indep(
        *args, method_var="score", return_results=False
    )
    assert_equal(power, expected)
    # "Alt" was used as "score", not as "alt"
    with pytest.raises(ValueError, match="method_var must be one of"):
        power_poisson_diff_2indep(*args, method_var="Alt")
