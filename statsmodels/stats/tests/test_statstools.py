# TODO: Test robust skewness
# TODO: Test robust kurtosis
import warnings

import numpy as np
from numpy.testing import assert_allclose, assert_almost_equal, assert_equal
import pandas as pd
import pytest
from scipy import stats

from statsmodels.datasets import macrodata
from statsmodels.stats._adnorm import anderson_statistic, normal_ad
from statsmodels.stats.stattools import (
    _medcouple_1d,
    durbin_watson,
    expected_robust_kurtosis,
    jarque_bera,
    medcouple,
    omni_normtest,
    robust_kurtosis,
    robust_skewness,
)
from statsmodels.stats.tests.results.results_diagnostics import r_values
from statsmodels.tools.sm_exceptions import ValueWarning

# a random array, rounded to 4 decimals
x = np.array(
    [
        -0.1184,
        -1.3403,
        0.0063,
        -0.612,
        -0.3869,
        -0.2313,
        -2.8485,
        -0.2167,
        0.4153,
        1.8492,
        -0.3706,
        0.9726,
        -0.1501,
        -0.0337,
        -1.4423,
        1.2489,
        0.9182,
        -0.2331,
        -0.6182,
        0.183,
    ]
)


def test_durbin_watson():
    # benchmark values from R car::durbinWatsonTest(x)
    # library("car")
    # > durbinWatsonTest(x)
    # [1] 1.95298958377419
    # > durbinWatsonTest(x**2)
    # [1] 1.848802400319998
    # > durbinWatsonTest(x[2:20]+0.5*x[1:19])
    # [1] 1.09897993228779
    # > durbinWatsonTest(x[2:20]+0.8*x[1:19])
    # [1] 0.937241876707273
    # > durbinWatsonTest(x[2:20]+0.9*x[1:19])
    # [1] 0.921488912587806
    st_R = 1.95298958377419
    assert_almost_equal(durbin_watson(x), st_R, 14)

    st_R = 1.848802400319998
    assert_almost_equal(durbin_watson(x**2), st_R, 14)

    st_R = 1.09897993228779
    assert_almost_equal(durbin_watson(x[1:] + 0.5 * x[:-1]), st_R, 14)

    st_R = 0.937241876707273
    assert_almost_equal(durbin_watson(x[1:] + 0.8 * x[:-1]), st_R, 14)

    st_R = 0.921488912587806
    assert_almost_equal(durbin_watson(x[1:] + 0.9 * x[:-1]), st_R, 14)

    X = np.array([x, x])
    st_R = 1.95298958377419
    assert_almost_equal(durbin_watson(X, axis=1), np.array([st_R, st_R]), 14)
    assert_almost_equal(durbin_watson(X.T, axis=0), np.array([st_R, st_R]), 14)


def test_omni_normtest():
    # tests against R fBasics
    from scipy import stats

    st_pv_R = np.array(
        [
            [3.994138321207883, -1.129304302161460, 1.648881473704978],
            [0.1357325110375005, 0.2587694866795507, 0.0991719192710234],
        ]
    )

    nt = omni_normtest(x)
    assert_almost_equal(nt, st_pv_R[:, 0], 14)

    st = stats.skewtest(x)
    assert_almost_equal(st, st_pv_R[:, 1], 14)

    kt = stats.kurtosistest(x)
    assert_almost_equal(kt, st_pv_R[:, 2], 11)

    st_pv_R = np.array(
        [
            [34.523210399523926, 4.429509162503833, 3.860396220444025],
            [3.186985686465249e-08, 9.444780064482572e-06, 1.132033129378485e-04],
        ]
    )

    x2 = x**2
    results = [omni_normtest(x2), stats.skewtest(x2), stats.kurtosistest(x2)]
    for (statistic, pvalue), (st_R, pv_R) in zip(results, st_pv_R.T, strict=True):
        assert_allclose(statistic, st_R, rtol=1e-14)
        assert_allclose(pvalue, pv_R, rtol=1e-10)


@pytest.mark.parametrize(
    "shape, axis",
    [
        ((7,), 0),
        ((7, 3), 0),
        ((3, 7), 1),
        ((3, 7), -1),
        ((2, 7, 3), 1),
        ((7, 3, 2), -3),
    ],
)
def test_omni_normtest_too_few_observations_shape(shape, axis):
    # The test needs 8 observations along axis. With fewer, 2-d data gave a
    # scalar nan instead of one nan for each series.
    data = np.random.default_rng(20261129).standard_normal(shape)
    with pytest.warns(ValueWarning, match="less than 8 observations; 7 samples"):
        stat, pval = omni_normtest(data, axis=axis)
    # the shape is that of the result for data with enough observations, 21
    # so that the kurtosis test of SciPy < 1.16 does not warn
    valid = omni_normtest(np.concatenate([data] * 3, axis=axis), axis=axis)
    expected = np.shape(valid.statistic)
    assert np.shape(stat) == expected
    assert np.shape(pval) == expected
    assert np.isnan(stat).all()
    assert np.isnan(pval).all()
    if not expected:
        # 1-d data gives floats, not 0-d arrays
        assert isinstance(stat, float)
        assert isinstance(pval, float)


def test_omni_normtest_axis():
    # test axis of omni_normtest
    rs = np.random.RandomState(3281321)
    x = rs.randn(25, 3)
    nt1 = omni_normtest(x)
    nt2 = omni_normtest(x, axis=0)
    nt3 = omni_normtest(x.T, axis=1)
    assert_almost_equal(nt2, nt1, decimal=13)
    assert_almost_equal(nt3, nt1, decimal=13)


def test_omni_normtest_too_few_observations():
    # the kurtosis test of scipy needs at least 8 observations
    with pytest.warns(ValueWarning, match="less than 8 observations; 7 samples"):
        stat, pval = omni_normtest(x[:7])
    assert np.isnan(stat)
    assert np.isnan(pval)


def test_jarque_bera():
    # tests against R fBasics
    st_pv_R = np.array([1.9662677226861689, 0.3741367669648314])
    jb = jarque_bera(x)[:2]
    assert_almost_equal(jb, st_pv_R, 14)

    st_pv_R = np.array([78.329987305556, 0.000000000000])
    jb = jarque_bera(x**2)[:2]
    assert_almost_equal(jb, st_pv_R, 13)

    st_pv_R = np.array([5.7135750796706670, 0.0574530296971343])
    jb = jarque_bera(np.log(x**2))[:2]
    assert_almost_equal(jb, st_pv_R, 14)

    st_pv_R = np.array([2.6489315748495761, 0.2659449923067881])
    jb = jarque_bera(np.exp(-(x**2)))[:2]
    assert_almost_equal(jb, st_pv_R, 14)


@pytest.mark.parametrize("resids", [[], [1.0], np.array([[2.0]])])
def test_jarque_bera_too_few_elements(resids):
    with pytest.raises(ValueError, match="at least 2 elements"):
        jarque_bera(resids)


def test_anderson_statistic_distributions():
    # R, DescTools 0.99.60:
    # > m <- mean(x); s <- sqrt(mean((x - m)^2))
    # > AndersonDarlingTest(x, null = "pnorm", mean = m, sd = s)$statistic
    # > AndersonDarlingTest(abs(x), null = "pexp", rate = 1)$statistic
    # > AndersonDarlingTest(abs(x), null = "pexp", rate = 2)$statistic
    # a fitted callable distribution uses the maximum likelihood estimates
    # of its fit method, here the standard deviation with divisor n
    a2 = anderson_statistic(x, dist=stats.norm)
    assert_allclose(a2, 0.57222886526900396, rtol=1e-12)
    a2 = anderson_statistic(np.abs(x), dist=stats.expon, fit=False, params=(0, 1))
    assert_allclose(a2, 1.1773934089600928, rtol=1e-12)
    a2 = anderson_statistic(np.abs(x), dist=stats.expon, fit=False, params=(0, 0.5))
    assert_allclose(a2, 1.1830721312227972, rtol=1e-12)
    # columns of a 2-d array with given parameters
    a2 = anderson_statistic(
        np.column_stack([np.abs(x), np.abs(x)]),
        dist=stats.expon,
        fit=False,
        params=(0, 0.5),
    )
    assert_allclose(a2, [1.1830721312227972] * 2, rtol=1e-12)


@pytest.mark.parametrize("sign", [1, -1])
def test_anderson_statistic_far_observation(sign):
    # one observation 9.9 standard deviations from the mean, on either side.
    # A2 computed in R with log.p of pnorm, the formula of nortest::ad.test
    data = stats.norm.ppf((np.arange(1, 5001) - 0.5) / 5000)
    data[2499] = 10.0
    ad2, pval = normal_ad(sign * data)
    assert_allclose(ad2, 0.1315307277300235, rtol=1e-10)
    assert_allclose(pval, 0.9817, atol=5e-5)  # 4 digits in the reference


def test_anderson_statistic_far_observation_callable():
    # the exponential cdf rounds to 1 at 45. R with log.p of pexp
    data = np.r_[stats.expon.ppf((np.arange(1, 100) - 0.5) / 99), 45]
    a2 = anderson_statistic(data, dist=stats.expon, fit=False, params=(0, 1))
    assert_allclose(a2, 0.4445553279357455, rtol=1e-10)

    # a distribution that only has cdf
    class CdfOnly:
        def __call__(self):
            return self

        def cdf(self, x):
            return stats.expon.cdf(x)

    a2_cdf = anderson_statistic(data[:-1], dist=CdfOnly(), fit=False)
    a2 = anderson_statistic(data[:-1], dist=stats.expon, fit=False)
    assert_allclose(a2_cdf, a2, rtol=1e-10)


def test_anderson_statistic_invalid_dist():
    with pytest.raises(ValueError, match="dist must be 'norm' or a Callable"):
        anderson_statistic(x, dist="t")
    with pytest.raises(ValueError, match="if fit is false, then dist must be"):
        anderson_statistic(x, dist="norm", fit=False)


def test_normal_ad_small_statistic():
    # Normal quantiles give a statistic below 0.2, where the p-value is
    # 1 - exp(-13.436 + 101.14 z - 223.73 z ** 2) with the adjusted statistic
    # z = A2 (1 + 0.75 / n + 2.25 / n ** 2) (D'Agostino and Stephens, 1986).
    # > x <- round(qnorm(((1:20) - 0.5) / 20), 4)
    # > a <- AndersonDarlingTest(x, null = "pnorm", mean = mean(x), sd = sd(x))
    # > z <- a$statistic * (1 + 0.75 / 20 + 2.25 / 400)
    # > 1 - exp(-13.436 + 101.14 * z - 223.73 * z^2)
    q = np.round(stats.norm.ppf((np.arange(1, 21) - 0.5) / 20), 4)
    ad2, pval = normal_ad(q)
    # rtol: the statistic is a small difference of sums of logs
    assert_allclose(ad2, 0.044267067888775102, rtol=1e-11)
    assert_allclose(pval, 0.99990319333864275, rtol=1e-12)
    # the same branch for the columns of a 2-d array
    ad2_2d, pval_2d = normal_ad(np.column_stack([q, q]))
    assert_allclose(pval_2d, [pval, pval], rtol=1e-12)


def test_shapiro():
    # tests against R fBasics
    # testing scipy.stats
    from scipy.stats import shapiro

    st_pv_R = np.array([0.939984787255526, 0.239621898000460])
    sh = shapiro(x)
    assert_almost_equal(sh, st_pv_R, 4)

    # st is ok -7.15e-06, pval agrees at -3.05e-10
    st_pv_R = np.array([5.799574255943298e-01, 1.838456834681376e-06 * 1e4])
    sh = shapiro(x**2) * np.array([1, 1e4])
    assert_almost_equal(sh, st_pv_R, 5)

    st_pv_R = np.array([0.91730442643165588, 0.08793704167882448])
    sh = shapiro(np.log(x**2))
    assert_almost_equal(sh, st_pv_R, 5)

    # diff is [  9.38773155e-07,   5.48221246e-08]
    st_pv_R = np.array([0.818361863493919373, 0.001644620895206969])
    sh = shapiro(np.exp(-(x**2)))
    assert_almost_equal(sh, st_pv_R, 5)


@pytest.mark.parametrize("container", [list, tuple])
def test_adnorm_sequence(container):
    # a list or tuple failed with an AttributeError when the number of
    # observations was read from x.shape; R values from test_adnorm
    ad = normal_ad(container(x))
    assert_allclose(ad, [0.5867235358882148, 0.1115380760041617], rtol=1e-11)
    data = np.column_stack((x, x**2))
    ad = normal_ad(container(map(container, data)))
    st_pv_R = [
        [0.5867235358882148, 2.976266267594575],
        [0.1115380760041617, 8.753003709960645e-08],
    ]
    assert_allclose(ad, st_pv_R, rtol=1e-10)


def test_adnorm():
    # tests against R fBasics
    st_pv = []
    st_pv_R = np.array([0.5867235358882148, 0.1115380760041617])
    ad = normal_ad(x)
    assert_almost_equal(ad, st_pv_R, 12)
    st_pv.append(st_pv_R)

    st_pv_R = np.array([2.976266267594575e00, 8.753003709960645e-08])
    ad = normal_ad(x**2)
    assert_almost_equal(ad, st_pv_R, 11)
    st_pv.append(st_pv_R)

    st_pv_R = np.array([0.4892557856308528, 0.1968040759316307])
    ad = normal_ad(np.log(x**2))
    assert_almost_equal(ad, st_pv_R, 12)
    st_pv.append(st_pv_R)

    st_pv_R = np.array([1.4599014654282669312, 0.0006380009232897535])
    ad = normal_ad(np.exp(-(x**2)))
    assert_almost_equal(ad, st_pv_R, 12)
    st_pv.append(st_pv_R)

    ad = normal_ad(np.column_stack((x, x**2, np.log(x**2), np.exp(-(x**2)))).T, axis=1)
    assert_almost_equal(ad, np.column_stack(st_pv), 11)


@pytest.mark.parametrize("nobs", [1170, 1180])
def test_adnorm_pvalue_large_statistic(nobs):
    # Above 13, the adjusted statistic z = A2 (1 + 0.75 / n + 2.25 / n ** 2)
    # has a pvalue below 4.95e-31 that is reported as 0. Below it the pvalue is
    # exp(1.2937 - 5.709 z + 0.0186 z ** 2) (D'Agostino and Stephens, 1986).
    # The columns of a 2-d array used that formula above 13 as well.
    # Equally spaced data on (0, 1): z is 12.98 for 1170 and 13.09 for 1180
    # observations.
    u = (np.arange(nobs) + 0.5) / nobs
    ad2, pval = normal_ad(u)
    z = ad2 * (1 + 0.75 / nobs + 2.25 / nobs**2)
    if z <= 13:
        expected = np.exp(1.2937 - 5.709 * z + 0.0186 * z**2)
        assert 1e-31 < expected < 1e-30
    else:
        expected = 0.0
    assert_allclose(pval, expected, rtol=1e-12)
    ad2_2d, pval_2d = normal_ad(np.column_stack((u, u)))
    # rtol: the sums over the columns of the 2-d array differ at 1e-13, and
    # the pvalue changes by a factor of about 5 z per unit of relative change
    assert_allclose(ad2_2d, [ad2, ad2], rtol=1e-12)
    assert_allclose(pval_2d, [expected, expected], rtol=1e-9)


def test_adnorm_pvalue_huge_statistic_and_nan():
    # Two well separated clusters give a statistic above 1000, where the
    # formula for the columns of a 2-d array overflowed to inf.
    rs = np.random.default_rng(3283219)
    data = np.r_[rs.standard_normal(3000), 1000 + rs.standard_normal(3000)]
    ad2, pval = normal_ad(data)
    assert ad2 > 1000
    assert_equal(pval, 0.0)
    ad2_2d, pval_2d = normal_ad(np.column_stack((data, data)))
    assert_allclose(ad2_2d, [ad2, ad2], rtol=1e-12)
    assert_equal(pval_2d, [0.0, 0.0])

    # nan data has no pvalue, the 1-d path returned 0 for it
    x_nan = x.copy()
    x_nan[3] = np.nan
    ad2, pval = normal_ad(x_nan)
    assert np.isnan(ad2)
    assert np.isnan(pval)
    # R value of test_adnorm for the second column
    ad2_2d, pval_2d = normal_ad(np.column_stack((x_nan, x)))
    assert np.isnan(ad2_2d[0])
    assert np.isnan(pval_2d[0])
    assert_allclose(pval_2d[1], 0.1115380760041617, rtol=1e-11)


def test_durbin_watson_pandas():
    rs = np.random.RandomState(3283218)
    x = rs.randn(50)
    x_series = pd.Series(x)
    assert_almost_equal(durbin_watson(x), durbin_watson(x_series), decimal=13)


class TestStattools:
    @classmethod
    def setup_class(cls):
        rs = np.random.RandomState(32392131)
        x = rs.standard_normal(1000)
        e1, e2, e3, e4, e5, e6, e7 = np.percentile(
            x, (12.5, 25.0, 37.5, 50.0, 62.5, 75.0, 87.5)
        )
        c05, c50, c95 = np.percentile(x, (5.0, 50.0, 95.0))
        f025, f25, f75, f975 = np.percentile(x, (2.5, 25.0, 75.0, 97.5))
        mean = np.mean
        kr1 = mean(((x - mean(x)) / np.std(x)) ** 4.0) - 3.0
        kr2 = ((e7 - e5) + (e3 - e1)) / (e6 - e2) - 1.2330951154852172
        kr3 = (mean(x[x > c95]) - mean(x[x < c05])) / (
            mean(x[x > c50]) - mean(x[x < c50])
        ) - 2.5852271228708048
        kr4 = (f975 - f025) / (f75 - f25) - 2.9058469516701639
        cls.kurtosis_x = x
        cls.expected_kurtosis = np.array([kr1, kr2, kr3, kr4])
        cls.kurtosis_constants = np.array(
            [3.0, 1.2330951154852172, 2.5852271228708048, 2.9058469516701639]
        )

    def test_medcouple_no_axis(self):
        x = np.reshape(np.arange(100.0), (50, 2))
        mc = medcouple(x, axis=None)
        assert_almost_equal(mc, medcouple(x.ravel()))

    def test_medcouple_1d(self):
        x = np.reshape(np.arange(100.0), (50, 2))
        with pytest.raises(ValueError):
            _medcouple_1d(x)

    def test_medcouple_symmetric(self):
        with pytest.warns(UserWarning, match="Fast medcouple algorithm"):
            mc = medcouple(np.arange(5.0))
        assert_almost_equal(mc, 0)

    def test_medcouple_nonzero(self):
        with pytest.warns(UserWarning, match="Fast medcouple algorithm"):
            mc = medcouple(np.array([1, 2, 7, 9, 10.0]))
        assert_almost_equal(mc, -0.3333333)

    def test_medcouple_int(self):
        # GH 4243
        with pytest.warns(UserWarning, match="Fast medcouple algorithm"):
            mc1 = medcouple(np.array([1, 2, 7, 9, 10]))
        with pytest.warns(UserWarning, match="Fast medcouple algorithm"):
            mc2 = medcouple(np.array([1, 2, 7, 9, 10.0]))
        assert_equal(mc1, mc2)

    def test_medcouple_symmetry(self):
        rs = np.random.RandomState(32392131)
        x = rs.standard_normal(100)
        mcp = medcouple(x)
        mcn = medcouple(-x)
        assert_allclose(mcp + mcn, 0, atol=1e-2)

    def test_medcouple_ties(self):
        x = np.array([1, 2, 2, 3, 4])
        mc = medcouple(x, use_fast=False)
        assert_almost_equal(mc, 1.0 / 6.0)

    def test_medcouple_consistency_fast_vs_legacy(self):
        x = np.array([1.0, 2.0, 7.0, 9.0, 10.0])
        with pytest.warns(UserWarning, match="Fast medcouple algorithm"):
            mc_fast = medcouple(x, use_fast=True)
        mc_legacy = medcouple(x, use_fast=False)
        assert_almost_equal(mc_fast, mc_legacy, decimal=7)

    def test_medcouple_even_hcount_regression(self):
        # Regression test for GH#10098: the fast algorithm returned one of
        # the two central h-kernel order statistics instead of their
        # average whenever their count (n_plus * n_minus) was even, which
        # happens for roughly half of all sample sizes. n=4 here gives
        # n_plus = n_minus = 2, so exactly 4 (even) pairwise h-values.
        x = np.array([1.0, 2.0, 3.0, 10.0])
        with pytest.warns(UserWarning, match="Fast medcouple algorithm"):
            mc_fast = medcouple(x, use_fast=True)
        mc_legacy = medcouple(x, use_fast=False)
        assert_allclose(mc_fast, 1.0 / 3.0, rtol=1e-12)
        assert_allclose(mc_fast, mc_legacy, rtol=1e-12)

    def test_medcouple_r_reference_ties(self):
        # External verification against R's robustbase::mc() (v0.99.7),
        # the reference implementation for this algorithm, on inputs with
        # moderate ties. Values are `mc(x)` at defaults (doReflect=TRUE,
        # the default for length(x) <= 100, doScale=FALSE). n=10 for the
        # third case is even, which also exercises the even/odd h-kernel
        # count fix from GH#10098 on a realistic tied dataset rather than
        # only on tie-free random data.
        cases = [
            (np.array([1.0, 2.0, 2.0, 3.0, 4.0]), 1.0 / 6.0),
            (np.array([1.0, 3.0, 5.0, 7.0, 7.0, 7.0, 8.0, 8.0, 9.0, 9.0, 9.0]),
             -1.0 / 6.0),
            (np.array([2.0, 2.0, 3.0, 3.0, 3.0, 4.0, 5.0, 5.0, 8.0, 10.0]), 0.5),
        ]
        for x, expected in cases:
            if x.shape[0] < 10:
                with pytest.warns(UserWarning, match="Fast medcouple algorithm"):
                    mc_fast = medcouple(x, use_fast=True)
            else:
                mc_fast = medcouple(x, use_fast=True)
            mc_legacy = medcouple(x, use_fast=False)
            assert_allclose(mc_fast, expected, rtol=1e-12)
            assert_allclose(mc_legacy, expected, rtol=1e-12)

    def test_medcouple_r_reference_majority_tied(self):
        # External verification against R's robustbase::mc() (v0.99.7) for
        # data where a strict majority is tied at one extreme, including
        # the fully degenerate (constant) case. use_fast=True's early-return
        # shortcut for "one extreme equals the median" matches R's
        # convention of +-1 here exactly (this also regression-tests
        # GH#10098, where an earlier, incorrect attempt at "fixing" this
        # shortcut was caught by comparing against these R values).
        #
        # use_fast=False (legacy) uses a different, longstanding tie-break
        # convention for this specific edge case (an O(n**2) antisymmetric
        # rank-based rule) that does not match R here -- e.g. it returns
        # 0.5 rather than 1.0 for the first case below. That is a known,
        # pre-existing difference between the two code paths for heavily
        # tied data, not something asserted here.
        cases = [
            (np.array([1.0] * 9 + [5.0]), 1.0),
            (np.array([1.0] * 9 + [-5.0]), -1.0),
            (np.array([1.0] * 6 + [5.0] * 4), 1.0),
            (np.ones(10), -1.0),
        ]
        for x, expected in cases:
            assert_allclose(medcouple(x, use_fast=True), expected, rtol=1e-12)

        with pytest.warns(UserWarning, match="Fast medcouple algorithm"):
            assert_allclose(medcouple(np.ones(5), use_fast=True), -1.0, rtol=1e-12)

    def test_medcouple_axis_consistency(self):
        x = np.arange(100.0).reshape(10, 10)
        mc_fast = medcouple(x, axis=1, use_fast=True)
        mc_legacy = medcouple(x, axis=1, use_fast=False)
        np.testing.assert_allclose(mc_fast, mc_legacy, rtol=1e-7)

    def test_medcouple_nan_propagation(self):
        x = np.array([1, 2, np.nan, 4, 5])
        assert np.isnan(medcouple(x, use_fast=True))

    @pytest.mark.parametrize("n_inf", [1, 20])
    @pytest.mark.parametrize("sign", ["inf", "-inf", "both"])
    def test_medcouple_inf(self, n_inf, sign):
        # With an infinite value, the fast algorithm divided the data by an
        # infinite scale and returned 0.0, or raised an IndexError when most
        # values were infinite. The O(N**2) algorithm returns nan.
        y = np.random.default_rng(20261129).standard_normal(30)
        z = y.copy()
        values = {"inf": [np.inf], "-inf": [-np.inf], "both": [np.inf, -np.inf]}
        z[:n_inf] = np.resize(values[sign], n_inf)
        with warnings.catch_warnings():
            # the O(N**2) algorithm computes inf / inf
            warnings.simplefilter("ignore", RuntimeWarning)
            assert np.isnan(medcouple(z, use_fast=False))
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            assert np.isnan(medcouple(z, use_fast=True))
            # each column on its own, the one without infinite values is
            # unchanged
            mc = medcouple(np.column_stack([y, z]), use_fast=True)
        assert np.isnan(mc[1])
        assert_allclose(mc[0], medcouple(y, use_fast=False), rtol=1e-10)

    def test_medcouple_short_input(self):
        x = np.array([1, 2])
        with pytest.warns(ValueWarning, match="medcouple is undefined"):
            res = medcouple(x, use_fast=True)
        assert np.isnan(res)

    def test_medcouple_large_random(self):
        # rtol was previously loosened to 2e-2 to paper over GH#10098 (the
        # fast algorithm silently returned one of the two central h-kernel
        # order statistics instead of their average whenever their count
        # was even); now that this is fixed, fast and legacy agree to
        # machine precision.
        rs = np.random.default_rng(238201381)
        x = rs.standard_normal(500)
        mc_fast = medcouple(x, use_fast=True)
        mc_legacy = medcouple(x, use_fast=False)
        assert_allclose(mc_fast, mc_legacy, rtol=1e-8, atol=1e-10)

    def test_durbin_watson(self):
        rs = np.random.RandomState(32392131)
        x = rs.standard_normal(100)
        dw = sum(np.diff(x) ** 2.0) / np.dot(x, x)
        assert_almost_equal(dw, durbin_watson(x))

    def test_durbin_watson_2d(self):
        shape = (1, 10)
        rs = np.random.RandomState(32392131)
        x = rs.standard_normal(100)
        dw = sum(np.diff(x) ** 2.0) / np.dot(x, x)
        x = np.tile(x[:, None], shape)
        assert_almost_equal(np.squeeze(dw * np.ones(shape)), durbin_watson(x))

    def test_durbin_watson_3d(self):
        shape = (10, 1, 10)
        rs = np.random.RandomState(32392131)
        x = rs.standard_normal(100)
        dw = sum(np.diff(x) ** 2.0) / np.dot(x, x)
        x = np.tile(x[None, :, None], shape)
        assert_almost_equal(np.squeeze(dw * np.ones(shape)), durbin_watson(x, axis=1))

    def test_robust_skewness_1d(self):
        x = np.arange(21.0)
        sk = robust_skewness(x)
        assert_almost_equal(np.array(sk), np.zeros(4))
        sk_2 = robust_skewness(x, axis=None)
        assert_almost_equal(np.array(sk_2), np.zeros(4))

    def test_robust_skewness_1d_2d(self):
        rs = np.random.RandomState(3283281)
        x = rs.randn(21)
        y = x[:, None]
        sk_x = robust_skewness(x)
        sk_y = robust_skewness(y, axis=None)
        assert_almost_equal(np.array(sk_x), np.array(sk_y))

    def test_robust_skewness_symmetric(self):
        rs = np.random.RandomState(32392131)
        x = rs.standard_normal(100)
        x = np.hstack([x, np.zeros(1), -x])
        sk = robust_skewness(x)
        assert_almost_equal(np.array(sk), np.zeros(4))

    def test_robust_skewness_3d(self):
        rs = np.random.RandomState(32392131)
        x = rs.standard_normal(100)
        x = np.hstack([x, np.zeros(1), -x])
        x = np.tile(x, (10, 10, 1))
        sk_3d = robust_skewness(x, axis=2)
        result = np.zeros((10, 10))
        for sk in sk_3d:
            assert_almost_equal(sk, result)

    def test_robust_skewness_4(self):
        rs = np.random.RandomState(32392131)
        x = rs.standard_normal(1000)
        x[x > 0] *= 3
        m = np.median(x)
        s = x.std(ddof=0)
        expected = (x.mean() - m) / s
        _, _, _, sk4 = robust_skewness(x)
        assert_allclose(expected, sk4)

    def test_robust_kurtosis_1d_2d(self):
        rs = np.random.RandomState(3283283)
        x = rs.randn(100)
        y = x[:, None]
        kr_x = np.array(robust_kurtosis(x))
        kr_y = np.array(robust_kurtosis(y, axis=None))
        kr_y_list = np.array(robust_kurtosis(y.tolist(), axis=None))
        assert_almost_equal(kr_x, kr_y)
        assert_almost_equal(kr_x, kr_y_list)

    def test_robust_kurtosis(self):
        x = self.kurtosis_x
        assert_almost_equal(np.array(robust_kurtosis(x)), self.expected_kurtosis)

    def test_robust_kurtosis_3d(self):
        x = np.tile(self.kurtosis_x, (10, 10, 1))
        kurtosis = np.array(robust_kurtosis(x, axis=2))
        for i, r in enumerate(self.expected_kurtosis):
            assert_almost_equal(r * np.ones((10, 10)), kurtosis[i])

    def test_robust_kurtosis_excess_false(self):
        x = self.kurtosis_x
        expected = self.expected_kurtosis + self.kurtosis_constants
        kurtosis = np.array(robust_kurtosis(x, excess=False))
        assert_almost_equal(expected, kurtosis)

    def test_robust_kurtosis_ab(self):
        # Test custom alpha, beta in kr3
        x = self.kurtosis_x
        alpha, beta = (10.0, 45.0)
        kurtosis = robust_kurtosis(self.kurtosis_x, ab=(alpha, beta), excess=False)
        num = np.mean(x[x > np.percentile(x, 100.0 - alpha)]) - np.mean(
            x[x < np.percentile(x, alpha)]
        )
        denom = np.mean(x[x > np.percentile(x, 100.0 - beta)]) - np.mean(
            x[x < np.percentile(x, beta)]
        )
        assert_almost_equal(kurtosis[2], num / denom)

    def test_robust_kurtosis_dg(self):
        # Test custom delta, gamma in kr4
        x = self.kurtosis_x
        delta, gamma = (10.0, 45.0)
        kurtosis = robust_kurtosis(self.kurtosis_x, dg=(delta, gamma), excess=False)
        q = np.percentile(x, [delta, 100.0 - delta, gamma, 100.0 - gamma])
        assert_almost_equal(kurtosis[3], (q[1] - q[0]) / (q[3] - q[2]))


def test_omni_normtest_axis_validation():
    # an out-of-range axis used to leak a bare IndexError from the shape
    # lookup instead of naming the problem
    rs = np.random.RandomState(12345)
    data = rs.standard_normal((40, 2))
    with pytest.raises(ValueError, match="out of bounds"):
        omni_normtest(data, axis=99)
    # negative indexing stays valid, and the 1-d default path is unchanged
    # the last axis of data.T has 40 observations, enough for omni_normtest
    omni_normtest(data.T, axis=-1)
    res = omni_normtest(rs.standard_normal(40))
    assert np.ndim(res[0]) == 0


@pytest.mark.parametrize(
    "shape, axis",
    [
        ((5, 5), -1),
        ((6, 40), -1),
        ((40, 6), -2),
        ((6, 40), 1),
        ((3, 4, 40), -1),
        ((3, 40, 4), -2),
        ((40, 3, 4), -3),
    ],
)
def test_robust_skewness_negative_axis(shape, axis):
    # a negative axis put the reduced axis back in the wrong place for the
    # mean and median, so sk3 and sk4 were wrong for square input and other
    # shapes raised
    rng = np.random.default_rng(20261208)
    y = rng.standard_exponential(shape)
    sk = robust_skewness(y, axis=axis)

    slices = np.moveaxis(y, axis, -1).reshape(-1, shape[axis])
    out_shape = np.delete(np.array(shape), axis)
    expected = np.array([robust_skewness(s) for s in slices])
    for i in range(4):
        assert_allclose(sk[i], expected[:, i].reshape(out_shape), rtol=1e-12)

    mean = slices.mean(1)
    median = np.median(slices, 1)
    mad = np.abs(slices - median[:, None]).mean(1)
    sk3 = (mean - median) / mad
    sk4 = (mean - median) / slices.std(1)
    assert_allclose(sk[2], sk3.reshape(out_shape), rtol=1e-12)
    assert_allclose(sk[3], sk4.reshape(out_shape), rtol=1e-12)


def test_robust_kurtosis_invalid_percentile_bands_raises():
    rs = np.random.RandomState(937652345)
    x = rs.standard_normal(200)

    # reversed bands put the numerator quantiles inside the denominator
    # band and silently return meaningless kurtosis values
    with pytest.raises(ValueError, match="ab must satisfy"):
        robust_kurtosis(x, ab=(50.0, 5.0))
    with pytest.raises(ValueError, match="dg must satisfy"):
        robust_kurtosis(x, dg=(25.0, 2.5))
    with pytest.raises(ValueError, match="ab must satisfy"):
        robust_kurtosis(x, ab=(-5.0, 50.0))
    with pytest.raises(ValueError, match="dg must satisfy"):
        robust_kurtosis(x, dg=(2.5, 125.0))

    # defaults remain valid
    kr1, kr2, kr3, kr4 = robust_kurtosis(x)
    assert np.isfinite([kr1, kr2, kr3, kr4]).all()


# A single observation has no kurtosis: the measures are NaN, with
# RuntimeWarnings from 0 / 0 and the mean of an empty tail
_ONE_OBS = pytest.mark.filterwarnings("ignore::RuntimeWarning")


@pytest.mark.parametrize(
    "shape, axis",
    [
        ((40, 1), 0),
        pytest.param((40, 1), 1, marks=_ONE_OBS),
        pytest.param((40, 1), -1, marks=_ONE_OBS),
        ((40, 1), None),
        pytest.param((1, 40), 0, marks=_ONE_OBS),
        ((1, 40), 1),
        ((1, 40), None),
        ((40, 1, 1), 0),
        pytest.param((40, 1, 1), 2, marks=_ONE_OBS),
    ],
)
def test_robust_kurtosis_axis_column_row(shape, axis):
    # An (n, 1) column or a (1, n) row was flattened whatever the axis, so
    # axis=1 on a column gave the measures of the column, and axis=0 gave
    # scalars. Now each 1-D slice along axis gives its own measures, as in
    # robust_skewness.
    rng = np.random.default_rng(20261220)
    y = rng.standard_t(5, size=shape)
    kr = robust_kurtosis(y, axis=axis)

    if axis is None:
        slices = y.reshape((1, -1))
        out_shape = ()
    else:
        slices = np.moveaxis(y, axis, -1).reshape((-1, shape[axis]))
        out_shape = tuple(int(s) for s in np.delete(np.array(shape), axis))
    expected = np.array([robust_kurtosis(s) for s in slices])
    for i in range(4):
        assert np.shape(kr[i]) == out_shape
        assert_allclose(kr[i], expected[:, i].reshape(out_shape), rtol=1e-12)
        if slices.shape[1] == 1:
            assert np.isnan(kr[i]).all()
    # kr1 is the excess kurtosis of each slice
    excess = stats.kurtosis(slices, axis=1, fisher=True)
    assert_allclose(kr[0], excess.reshape(out_shape), rtol=1e-12)


def test_robust_skewness_kurtosis_r():
    # sk2 and kr2 are the measures of Bowley and Moors in R sn::fournum, the
    # others are computed in R from the definitions in Kim and White (2004)
    d = macrodata.load_pandas().data
    ginv = 400 * np.diff(np.log(d["realinv"].to_numpy()))
    sk = r_values("robust_skewness")
    expected = [sk[name][0] for name in ("sk2", "sk3", "sk4")]
    assert_allclose(robust_skewness(ginv)[1:], expected, rtol=1e-10)

    ref = {name: value[0] for name, value in r_values("robust_kurtosis").items()}
    for kwds, kr3, kr4 in (
        ({}, "kr3 5 50", "kr4 2.5 25"),
        ({"ab": (10, 40), "dg": (10, 40)}, "kr3 10 40", "kr4 10 40"),
    ):
        names = ("kr2", kr3, kr4)
        expected = np.array([ref[name] for name in names])
        normal = np.array([ref[f"normal {name}"] for name in names])
        actual = robust_kurtosis(ginv, excess=False, **kwds)[1:]
        assert_allclose(actual, expected, rtol=1e-10)
        assert_allclose(robust_kurtosis(ginv, **kwds)[1:], expected - normal, rtol=1e-9)
        assert_allclose(expected_robust_kurtosis(**kwds)[1:], normal, rtol=1e-10)


@pytest.mark.parametrize("axis", [True, False])
def test_omni_normtest_bool_axis_deprecated(axis):
    y = np.random.default_rng(110).standard_normal((30, 30))
    with pytest.warns(FutureWarning, match="axis"):
        res = omni_normtest(y, axis=axis)
    assert_allclose(res, omni_normtest(y, axis=int(axis)), rtol=1e-13)
