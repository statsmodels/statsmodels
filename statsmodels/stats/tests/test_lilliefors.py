import numpy as np
from numpy.testing import assert_allclose, assert_almost_equal, assert_equal
import pandas as pd
import pytest
from scipy import stats

from statsmodels.stats._lilliefors import (
    get_lilliefors_table,
    ksstat,
    kstest_exponential,
    kstest_fit,
    lilliefors,
    pval_lf,
)

# P-values of the statistics of the two samples of 500 observations below, from
# 320,000 simulated samples of the null distribution. Their standard error is
# below 0.001, and the p-values are interpolated between critical values that
# are far apart in this range, so they are compared with atol=0.003.
PVALUE_NORM = 0.5861
PVALUE_EXP = 0.6787


class TestLilliefors:

    def test_normal(self):
        rs = np.random.RandomState(3975)
        x_n = stats.norm.rvs(size=500, random_state=rs)

        # R function call:
        # require(nortest)
        # lillie.test(x_n)

        d_ks_norm, p_norm = lilliefors(x_n, dist="norm", pvalmethod="approx")
        # shift normal distribution > 0 to exactly mirror R `KScorrect` test
        # R `KScorrect` requires all values tested for exponential
        # distribution to be > 0
        # R function call:
        # require(KScorrect)
        # LcKS(x_n+abs(min(x_n))+0.001, 'pexp')

        d_ks_exp, p_exp = lilliefors(
            x_n + np.abs(x_n.min()) + 0.001, dist="exp", pvalmethod="approx"
        )
        # assert normal
        assert_almost_equal(d_ks_norm, 0.025957, decimal=3)
        assert_allclose(p_norm, PVALUE_NORM, atol=0.003)
        # assert exp
        assert_almost_equal(d_ks_exp, 0.3436007, decimal=3)
        assert_almost_equal(p_exp, 0.001, decimal=3)

    def test_normal_table(self):
        rs = np.random.RandomState(3975)
        x_n = stats.norm.rvs(size=500, random_state=rs)

        d_ks_norm, p_norm = lilliefors(x_n, dist="norm", pvalmethod="table")
        # assert normal
        assert_almost_equal(d_ks_norm, 0.025957, decimal=3)
        assert_allclose(p_norm, PVALUE_NORM, atol=0.003)

    def test_expon(self):
        rs = np.random.RandomState(3975)
        x_e = stats.expon.rvs(size=500, random_state=rs)
        # R function call:
        # require(nortest)
        # lillie.test(x_n)
        d_ks_norm, p_norm = lilliefors(x_e, dist="norm", pvalmethod="approx")
        # R function call:
        # require(KScorrect)
        # LcKS(x_e, 'pexp')
        d_ks_exp, p_exp = lilliefors(x_e, dist="exp", pvalmethod="approx")
        # assert normal
        assert_almost_equal(d_ks_norm, 0.15581, decimal=3)
        assert_almost_equal(p_norm, 2.2e-16, decimal=3)
        # assert exp
        assert_almost_equal(d_ks_exp, 0.02763748, decimal=3)
        assert_allclose(p_exp, PVALUE_EXP, atol=0.003)

    def test_pval_bounds(self):
        x = stats.norm.ppf((np.arange(10.0) + 0.5) / 10)
        d_ks_n, p_n = lilliefors(x, dist="norm", pvalmethod="approx")
        x = stats.expon.ppf((np.arange(10.0) + 0.5) / 10)
        d_ks_e, p_e = lilliefors(x, dist="exp", pvalmethod="approx")

        assert_almost_equal(p_n, 0.99, decimal=7)
        assert_almost_equal(p_e, 0.99, decimal=7)

    def test_min_nobs(self):
        x = np.arange(3.0)
        with pytest.raises(ValueError):
            lilliefors(x, dist="norm", pvalmethod="approx")
        x = np.arange(2.0)
        with pytest.raises(ValueError):
            lilliefors(x, dist="exp", pvalmethod="approx")

    @pytest.mark.smoke
    def test_large_sample(self):
        rs = np.random.RandomState(32891032)
        x = rs.randn(10000)
        lilliefors(x, pvalmethod="approx")

    def test_x_dims(self):
        rs = np.random.RandomState(3975)
        x_n = stats.norm.rvs(size=500, random_state=rs)

        # 1d array
        data = x_n
        d_ks_norm, p_norm = lilliefors(data, dist="norm", pvalmethod="approx")
        assert_almost_equal(d_ks_norm, 0.025957, decimal=3)
        assert_allclose(p_norm, PVALUE_NORM, atol=0.003)

        # 2d array with size 1 second dimension
        data = x_n.reshape(-1, 1)
        d_ks_norm, p_norm = lilliefors(data, dist="norm", pvalmethod="approx")
        assert_almost_equal(d_ks_norm, 0.025957, decimal=3)
        assert_allclose(p_norm, PVALUE_NORM, atol=0.003)

        # 2d array with larger second dimension
        data = np.array([x_n, x_n]).T
        with pytest.raises(ValueError):
            lilliefors(data, dist="norm", pvalmethod="approx")

        # single-column DataFrame
        data = pd.DataFrame(data=x_n)
        d_ks_norm, p_norm = lilliefors(data, dist="norm", pvalmethod="approx")
        assert_almost_equal(d_ks_norm, 0.025957, decimal=3)
        assert_allclose(p_norm, PVALUE_NORM, atol=0.003)

        # two-column DataFrame
        data = pd.DataFrame(data=[x_n, x_n])
        with pytest.raises(ValueError):
            lilliefors(data, dist="norm", pvalmethod="approx")

        # DataFrame with observations in columns
        data = pd.DataFrame(data=x_n.reshape(-1, 1).T)
        with pytest.raises(ValueError):
            lilliefors(data, dist="norm", pvalmethod="approx")


@pytest.mark.parametrize(
    "dist, nobs, power, statistic, pvalue",
    [
        ("norm", 75, 1.61, 0.10164862305178, 0.05321473),
        ("norm", 150, 1.42, 0.072891130641582, 0.05021975),
        ("norm", 300, 1.29, 0.051724323912496, 0.05173474),
        ("norm", 1100, 1.148, 0.027167405715873, 0.05167948),
        ("exp", 75, 1.36, 0.12354288800118, 0.05152974),
        ("exp", 150, 1.25, 0.087363943143798, 0.05325973),
        ("exp", 300, 1.18, 0.063530706363817, 0.04347978),
        ("exp", 1100, 1.092, 0.032944769110807, 0.04894951),
        ("norm", 60, 1.86, 0.13349557399972, 0.009059955),
        ("norm", 60, 1.63, 0.10538231977946, 0.09486453),
        ("norm", 250, 1.38, 0.065941390132194, 0.01040995),
        ("norm", 250, 1.29, 0.051988444211122, 0.1015845),
        ("exp", 60, 1.5, 0.16493657896585, 0.009024955),
        ("exp", 60, 1.36, 0.12471613850891, 0.1029895),
        ("exp", 250, 1.24, 0.083205885162832, 0.007309963),
        ("exp", 250, 1.18, 0.063783760487373, 0.08447958),
    ],
)
def test_pvalue_between_table_sizes(dist, nobs, power, statistic, pvalue):
    # Sample sizes between the rows of the table of critical values, where the
    # p-values were up to 50% too large. Expected values from R KScorrect, see
    # results/generate_results_lilliefors.R
    prob = (np.arange(1, nobs + 1) - 0.5) / nobs
    q = getattr(stats, {"norm": "norm", "exp": "expon"}[dist]).ppf(prob)
    x = np.sign(q) * np.abs(q) ** power
    res = kstest_fit(x, dist=dist)
    assert_allclose(res[0], statistic, rtol=1e-10)
    # atol: simulation error of R and linear interpolation between the
    # tabulated probabilities 0.01, 0.025, 0.05, 0.075, 0.1 and 0.25
    atol = 0.001 if pvalue < 0.02 else 0.003
    assert_allclose(res[1], pvalue, rtol=0, atol=atol)


@pytest.mark.parametrize(
    "nobs, power, statistic, pvalue, atol",
    [
        # atol: linear interpolation between the probabilities 0.1 and 0.25
        (10, 1.9, 0.28729467463161, 0.1208188, 0.007),
        (10, 2.2, 0.34833346620233, 0.02706973, 0.0025),
        (20, 1.7, 0.22730521496109, 0.06300937, 0.0025),
        (20, 1.9, 0.27442237139675, 0.01101989, 0.0025),
        (40, 1.5, 0.16763631271926, 0.05079949, 0.0025),
        # nobs above the table. The standard error of the 5% p-value is 0.0015
        (2500, 1.06, 0.021599740199692, 0.05159742, 0.005),
        (2500, 1.07, 0.025102804761056, 0.01239938, 0.0025),
    ],
)
def test_kstest_exponential_r_reference(nobs, power, statistic, pvalue, atol):
    # R KScorrect, see results/generate_results_lilliefors.R
    x = stats.expon.ppf((np.arange(1, nobs + 1) - 0.5) / nobs) ** power
    res = kstest_exponential(x)
    assert_allclose(res[0], statistic, rtol=1e-10)
    assert_allclose(res[1], pvalue, rtol=0, atol=atol)


def test_kstest_exponential_negative_mean():
    # -x gave the same statistic and p-value as x
    rng = np.random.default_rng(20270102)
    x = rng.exponential(size=50)
    with pytest.raises(ValueError, match="mean of x must be positive"):
        kstest_exponential(-x)
    with pytest.raises(ValueError, match="mean of x must be positive"):
        lilliefors(-x, dist="exp", pvalmethod="approx")


def test_get_lilliefors_errors():
    with pytest.raises(ValueError):
        get_lilliefors_table(dist="unknown")
    rs = np.random.RandomState(84390204)
    with pytest.raises(ValueError):
        kstest_fit(rs.standard_normal(100), dist="unknown", pvalmethod="table")


def test_pval_lf_array_unchanged():
    # For n > 100, d_max was scaled in place, which changed the array of the
    # caller, so that a second call returned a different pvalue.
    d_max = np.array([0.05, 0.08])
    original = d_max.copy()
    pval = pval_lf(d_max, 400)
    assert_equal(d_max, original)
    assert_allclose(pval_lf(d_max, 400), pval, rtol=1e-15)
    # Dallal and Wilkinson (1986): the statistic is scaled by (n / 100) ** 0.49
    # and the formula is evaluated at n = 100
    d = original * 4**0.49
    nd = 100 + 2.78019
    expected = np.exp(
        -7.01256 * d**2 * nd
        + 2.99587 * d * np.sqrt(nd)
        - 0.122119
        + 0.974598 / 10
        + 1.67997 / 100
    )
    assert_allclose(pval, expected, rtol=1e-12)
    assert_allclose(pval_lf(0.05, 400), expected[0], rtol=1e-12)


def test_ksstat():
    rs = np.random.RandomState(328903821)
    x = rs.uniform(0, 1, 100)
    with pytest.warns(FutureWarning, match="alternative='two_sided' is a deprecated"):
        two_sided = ksstat(x, "uniform", alternative="two_sided")
    with pytest.warns(FutureWarning, match="alternative='greater' is a deprecated"):
        greater = ksstat(x, "uniform", alternative="greater")
    with pytest.warns(FutureWarning, match="alternative='less' is a deprecated"):
        lower = ksstat(x, stats.uniform, alternative="less")

    assert lower <= two_sided
    assert greater <= two_sided
