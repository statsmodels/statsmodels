"""

Created on Thu Feb 28 13:24:59 2013

Author: Josef Perktold
"""
import warnings

import numpy as np
from numpy.testing import assert_allclose, assert_almost_equal, assert_equal
import pandas as pd
import pytest

try:
    from numpy.exceptions import AxisError
except ImportError:
    from numpy import AxisError
from scipy import stats

from statsmodels.stats.gof import (
    ChisquareResult,
    chisquare,
    chisquare_effectsize,
    chisquare_power,
    gof_binning_discrete,
    gof_chisquare_discrete,
    powerdiscrepancy,
)
from statsmodels.stats.tests.results.results_diagnostics import r_values
from statsmodels.tools.testing import Holder


def test_powerdiscrepancy_lambd_aliases():
    observed = np.array([2.0, 4.0, 2.0, 1.0, 1.0])
    expected = np.array([0.2, 0.2, 0.2, 0.2, 0.2])

    lambd_and_a = [
        ("loglikeratio", 0),
        ("freeman_tukey", -0.5),
        ("pearson", 1),
        ("modified_loglikeratio", -1),
        ("cressie_read", 2 / 3.0),
    ]
    for lambd, a in lambd_and_a:
        d_str, p_str = powerdiscrepancy(observed, expected, lambd=lambd)
        d_num, p_num = powerdiscrepancy(observed, expected, lambd=a)
        assert_almost_equal(d_str, d_num, decimal=13)
        assert_almost_equal(p_str, p_num, decimal=13)

    with pytest.raises(ValueError, match="lambd"):
        powerdiscrepancy(observed, expected, lambd="not-a-lambd")


@pytest.mark.parametrize("lambd", [0, 1, 2 / 3, -0.5])
@pytest.mark.parametrize("axis", [0, 1])
def test_powerdiscrepancy_2d_expected(lambd, axis):
    # expected counts for each series, as counts or as probabilities
    observed = np.array([[2.0, 4.0, 2.0, 1.0, 1.0], [3.0, 1.0, 6.0, 5.0, 5.0]])
    probs = np.array([[0.1, 0.3, 0.2, 0.2, 0.2], [0.3, 0.1, 0.2, 0.2, 0.2]])
    counts = probs * observed.sum(1, keepdims=True)
    if axis == 0:
        observed, probs, counts = observed.T, probs.T, counts.T
    ref = stats.power_divergence(observed, counts, lambda_=lambd, axis=axis)
    for expected in [counts, probs]:
        stat, pval = powerdiscrepancy(observed, expected, lambd=lambd, axis=axis)
        assert stat.shape == pval.shape == (1, 2)
        assert_allclose(stat.ravel(), ref.statistic, rtol=1e-12)
        assert_allclose(pval.ravel(), ref.pvalue, rtol=1e-12)


def test_powerdiscrepancy_errors():
    observed = np.array([2.0, 4.0, 2.0, 1.0, 1.0])
    with pytest.raises(ValueError, match="same number of observations"):
        powerdiscrepancy(observed, np.full(5, 1.5))
    with pytest.raises(ValueError, match="same number of bins"):
        powerdiscrepancy(observed, np.full(4, 0.25))


# Reference values for zero observed counts, G (log likelihood ratio) test
# against equal cell probabilities, computed in R 4.6.1 with DescTools 0.99.60:
#   DescTools::GTest(c(0, 15, 15), p = rep(1/3, 3))
#   DescTools::GTest(c(0, 0, 30), p = rep(1/3, 3))
# printed with options(digits = 17); (G statistic, p-value)
ZERO_COUNTS_R = {
    (0, 15, 15): (24.327906486489862, 5.2150950508465653e-06),
    (0, 0, 30): (65.916737320086582, 4.8569357496188591e-15),
}


@pytest.mark.parametrize("lambd", [0, "loglikeratio"], ids=["0", "name"])
def test_powerdiscrepancy_zero_counts(lambd):
    # GH 10703: zero observed counts should not produce NaN or warnings
    # for G-test / log-likelihood ratio (lambd=0)
    observed = np.array([0, 15, 15])
    expected = np.array([10, 10, 10])

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        stat, pval = powerdiscrepancy(observed, expected, lambd=lambd)
    ref = stats.power_divergence(observed, expected, lambda_=0)

    assert_allclose(stat, ref.statistic, rtol=1e-12)
    assert_allclose(pval, ref.pvalue, rtol=1e-12)
    r_stat, r_pval = ZERO_COUNTS_R[(0, 15, 15)]
    assert_allclose(stat, r_stat, rtol=1e-12)
    assert_allclose(pval, r_pval, rtol=1e-12)


@pytest.mark.parametrize(
    "observed", [(0, 15, 15), (0, 0, 30)], ids=["one_zero", "two_zeros"]
)
def test_powerdiscrepancy_zero_counts_reference(observed):
    # expected given as probabilities, as in the R calls above
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        stat, pval = powerdiscrepancy(observed, np.ones(3) / 3, lambd=0)
    ref = stats.power_divergence(observed, lambda_=0)

    r_stat, r_pval = ZERO_COUNTS_R[observed]
    assert_allclose(stat, r_stat, rtol=1e-12)
    assert_allclose(pval, r_pval, rtol=1e-12)
    assert_allclose(stat, ref.statistic, rtol=1e-12)
    assert_allclose(pval, ref.pvalue, rtol=1e-12)


@pytest.mark.parametrize("axis", [0, 1])
def test_powerdiscrepancy_zero_counts_2d(axis):
    # rows (or columns) with one zero, two zeros and no zero count
    observed = np.array([[0, 15, 15], [0, 0, 30], [10, 10, 10]])
    if axis == 0:
        observed = observed.T

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        stat, pval = powerdiscrepancy(
            observed, np.ones(3) / 3, lambd=0, axis=axis
        )
    ref = stats.power_divergence(observed, lambda_=0, axis=axis)

    assert stat.shape == pval.shape == (1, 3)
    assert_allclose(stat.ravel(), ref.statistic, rtol=1e-12)
    assert_allclose(pval.ravel(), ref.pvalue, rtol=1e-12)
    for i, key in enumerate([(0, 15, 15), (0, 0, 30)]):
        r_stat, r_pval = ZERO_COUNTS_R[key]
        assert_allclose(stat[0, i], r_stat, rtol=1e-12)
        assert_allclose(pval[0, i], r_pval, rtol=1e-12)
    # equal counts: no discrepancy
    assert_equal(stat[0, 2], 0.0)
    assert_equal(pval[0, 2], 1.0)


def test_gof_binning_discrete_bernoulli():
    # With nsupp=20 and a 2-point support, each mass (0.7, 0.3) already
    # exceeds the minimum bin mass 1/20, so the algorithm's bins align
    # exactly with the distribution's support: bin 0 catches rvs==0 and
    # bin 1 catches rvs==1. This lets freq/expfreq be hand-verified
    # directly from the sample and from the Bernoulli pmf, independently
    # of the general binning algorithm.
    rng = np.random.default_rng(12345)
    p = 0.3
    n = 500
    rvs = (rng.random(n) < p).astype(int)
    distfn = stats.bernoulli
    arg = (p,)

    freq, expfreq, histsupp = gof_binning_discrete(rvs, distfn, arg, nsupp=20)

    assert_equal(freq, np.array([(rvs == 0).sum(), (rvs == 1).sum()]))
    assert_allclose(expfreq, n * np.array([1 - p, p]))
    assert freq.sum() == n
    expected_supp = [0.0, np.nextafter(0.0, 1.0), np.nextafter(1.0, 2.0)]
    assert_equal(histsupp, expected_supp)


def test_gof_chisquare_discrete_bernoulli():
    # Check the test against scipy.stats.chisquare with the
    # independently verified Bernoulli binning above.
    rng = np.random.default_rng(12345)
    p = 0.3
    n = 500
    rvs = (rng.random(n) < p).astype(int)
    distfn = stats.bernoulli
    arg = (p,)
    alpha = 0.05

    chis, pval, truefalse, outstr = gof_chisquare_discrete(
        distfn, arg, rvs, alpha, "bernoulli test"
    )

    freq, expfreq, _ = gof_binning_discrete(rvs, distfn, arg, nsupp=20)
    chis_expected, pval_expected = stats.chisquare(freq, expfreq)

    assert_almost_equal(chis, chis_expected, decimal=12)
    assert_almost_equal(pval, pval_expected, decimal=12)
    assert truefalse == (pval_expected > alpha)
    assert "bernoulli test" in outstr
    assert str(arg) in outstr
    assert str(pval) in outstr


@pytest.mark.parametrize("loc", [-4000, 0, 4000])
def test_gof_discrete_large_poisson(loc):
    # The support must not be truncated at -1000 or 1000 (GH-4359).
    rng = np.random.default_rng(24)
    sample = stats.poisson.rvs(2000, size=2000, random_state=rng) + loc
    arg = (2000, loc)
    freq, expfreq, edges = gof_binning_discrete(sample, stats.poisson, arg)

    assert len(freq) == 19
    assert freq.sum() == len(sample)
    assert_allclose(expfreq.sum(), len(sample))
    # Independent probabilities from SciPy, including the unbounded upper tail.
    expected = len(sample) * np.diff(stats.poisson.cdf(edges, *arg))
    assert_allclose(expfreq, expected)
    assert np.all(expfreq > 5)
    reference = stats.chisquare(freq, expected)
    chis, pval, passed, _ = gof_chisquare_discrete(
        stats.poisson, arg, sample, 0.05, "large Poisson"
    )
    assert np.isfinite(pval)
    assert_allclose([chis, pval], reference)
    assert passed == (reference.pvalue > 0.05)

    # The ppf based binning is checked against the cdf scan rule of the previous
    # implementation (an internal equivalence check, not an external standard),
    # reproduced in R 4.5.2 by scanning CDF values independently of the PPF search:
    # np.savetxt("sample.csv", sample - loc, fmt="%d")
    # x <- scan("sample.csv")
    # last <- 0; cuts <- c()
    # for (k in 0:5000) {
    #     current <- ppois(k, 2000)
    #     if (current - last >= 1/20 - 1e-14) {
    #         cuts <- c(cuts, k); last <- current
    #         if (current > 1 - 1/20) break
    #     }
    # }
    # breaks <- c(0, cuts + 0.5, Inf)
    # observed <- table(cut(x, breaks, right=FALSE, include.lowest=TRUE))
    # chisq.test(observed, p=diff(ppois(breaks, 2000)))
    assert_allclose([chis, pval], [20.3236798472953, 0.314894584643616], rtol=1e-11)
    reference_cuts = [
        1927, 1943, 1954, 1963, 1971, 1978, 1985, 1991, 1997,
        2003, 2009, 2015, 2022, 2029, 2037, 2046, 2058, 2076,
    ]
    assert_equal(np.floor(edges[1:-1]) - loc, reference_cuts)


@pytest.mark.parametrize("low", [-2020, 0, 2000])
@pytest.mark.parametrize("nsupp", [1, 4, 20])
def test_gof_binning_discrete_randint(low, nsupp):
    # Each of the 20 integers has probability 1/20. These expected bins
    # and counts follow directly, without using the binning implementation.
    counts = 5 * np.arange(1, 21)
    sample = np.repeat(np.arange(low, low + 20), counts)
    freq, expfreq, edges = gof_binning_discrete(
        sample, stats.randint, (low, low + 20), nsupp=nsupp
    )
    assert_equal(freq, counts.reshape(nsupp, 20 // nsupp).sum(axis=1))
    assert_allclose(expfreq, np.full(nsupp, len(sample) / nsupp))
    expected_edges = np.r_[low, low - 1 + np.arange(1, nsupp + 1) * (20 // nsupp)]
    expected_edges = expected_edges.astype(float)
    expected_edges[1:] = np.nextafter(expected_edges[1:], np.inf)
    assert_equal(edges, expected_edges)


@pytest.mark.parametrize("loc", [-2000, 0, 2000])
def test_gof_binning_discrete_unbounded_support(loc):
    sample = np.repeat([-10000, -2, -1, 0, 1, 2, 10000], [1, 10, 10, 10, 10, 10, 1])
    sample = sample + loc
    freq, expfreq, edges = gof_binning_discrete(sample, stats.dlaplace, (1, loc))
    # For a=1, CDF(-3) < .05 < CDF(-2), and CDF(2) > .95.
    # Interior atoms each exceed .05, so no other grouping is necessary.
    assert_equal(freq, [11, 10, 10, 10, 10, 1])
    expected_edges = np.r_[
        -np.inf, np.nextafter(np.arange(-2, 3) + loc, np.inf), np.inf
    ]
    assert_equal(edges, expected_edges)
    expected = len(sample) * np.diff(stats.dlaplace.cdf(expected_edges, 1, loc))
    assert_allclose(expfreq, expected)
    assert freq.sum() == len(sample)
    assert_allclose(expfreq.sum(), len(sample))


def _cdf_scan_cuts(distfn, arg, ks, nsupp=20):
    # Brute force version of the binning rule by scanning the cdf in order.
    cdf = distfn.cdf(ks, *arg)
    wsupp = 1.0 / nsupp
    last = 0.0
    cuts = []
    for k, current in zip(ks, cdf, strict=True):
        if current - last >= wsupp - 1e-14:
            cuts.append(k)
            last = current
            if last >= 1 - wsupp:
                break
    return np.array(cuts)


class NoPpf:
    """Wrap a distribution so that ``ppf`` fails like SciPy's generic ppf."""

    def __init__(self, dist):
        self.dist = dist

    def support(self, *arg):
        return self.dist.support(*arg)

    def cdf(self, x, *arg):
        return self.dist.cdf(x, *arg)

    def ppf(self, q, *arg):
        raise RuntimeError("updating stopped, endless loop")


@pytest.mark.parametrize("mu", [1e9, 1e10])
def test_gof_binning_discrete_large_mean_edges(mu):
    # Adding a fixed epsilon to an edge is lost in floating point for values
    # of this size, and an observation equal to an edge moved to the next bin.
    sd = np.sqrt(mu)
    ks = np.arange(np.floor(mu - 3 * sd), np.ceil(mu + 3 * sd))
    scan = _cdf_scan_cuts(stats.poisson, (mu,), ks)
    assert len(scan) > 10
    _, _, edges0 = gof_binning_discrete(np.array([mu]), stats.poisson, (mu,))
    cuts = np.floor(edges0[1:-1])
    # The accuracy of the ppf of SciPy for the Poisson distribution at means
    # this large depends on the SciPy version (it was off by up to 7 for a mean
    # of 1e9), so the edges agree with the scan of the cdf up to this accuracy.
    assert_allclose(cuts, scan, rtol=1e-7)
    # exactly on the edges and next to them
    sample = np.sort(np.r_[cuts, cuts + 1, cuts[:5] - 1, mu])

    freq, expfreq, edges = gof_binning_discrete(sample, stats.poisson, (mu,))

    assert_equal(np.floor(edges[1:-1]), cuts)
    # bin i holds cuts[i - 1] < x <= cuts[i]
    expected = np.bincount(np.searchsorted(cuts, sample), minlength=len(cuts) + 1)
    assert_equal(freq, expected)
    assert freq.sum() == len(sample)
    assert_allclose(expfreq.sum(), len(sample))


def test_gof_binning_discrete_outside_support():
    # Observations outside the support are dropped, and the largest value in
    # the support is counted.
    sample = np.array([-3, 0, 1, 2, 3, 19, 20, 21, 25])
    freq, expfreq, edges = gof_binning_discrete(sample, stats.randint, (0, 20))
    assert freq.sum() == 5
    assert freq[0] == 1
    assert freq[-1] == 1
    assert_allclose(expfreq.sum(), len(sample))


@pytest.mark.parametrize("nsupp", [0, -1, -20])
def test_gof_binning_discrete_nsupp_invalid(nsupp):
    sample = np.arange(10)
    with pytest.raises(ValueError, match="nsupp"):
        gof_binning_discrete(sample, stats.randint, (0, 10), nsupp=nsupp)
    with pytest.raises(TypeError, match="nsupp"):
        gof_binning_discrete(sample, stats.randint, (0, 10), nsupp=nsupp + 0.5)


@pytest.mark.parametrize(
    "dist, arg",
    [
        (stats.poisson, (50.5, 3)),
        (stats.poisson, (3, 0)),
        (stats.nbinom, (5, 0.2)),
        (stats.dlaplace, (0.3, -7)),
        (stats.randint, (-5, 40)),
        (stats.bernoulli, (0.3,)),
        (stats.skellam, (30.5, 20.25)),
    ],
)
def test_gof_binning_discrete_cdf_fallback(dist, arg):
    # Without a working ppf the bins use the cdf and are identical.
    rng = np.random.default_rng(7654321)
    sample = dist.rvs(*arg, size=400, random_state=rng)
    expected = gof_binning_discrete(sample, dist, arg)
    result = gof_binning_discrete(sample, NoPpf(dist), arg)
    for res, exp in zip(result, expected, strict=True):
        assert_allclose(res, exp, rtol=1e-13)
    assert_equal(result[0], expected[0])
    assert_equal(result[2], expected[2])


@pytest.mark.parametrize("nsupp", [4, 20])
@pytest.mark.parametrize("loc", [-300, 0, 150])
def test_gof_binning_discrete_cdf_fallback_cdf_scan(loc, nsupp):
    # The fallback agrees with a brute force scan of the cdf.
    mu = 80.5
    ks = np.arange(0, 400) + loc
    cuts = _cdf_scan_cuts(stats.poisson, (mu, loc), ks, nsupp=nsupp)
    sample = np.arange(loc, loc + 150)
    freq, expfreq, edges = gof_binning_discrete(
        sample, NoPpf(stats.poisson), (mu, loc), nsupp=nsupp
    )
    assert_equal(np.floor(edges[1:-1]), cuts)
    expected = np.bincount(np.searchsorted(cuts, sample), minlength=len(cuts) + 1)
    assert_equal(freq, expected)


@pytest.mark.parametrize(
    "arg",
    [(449.79, 396.15), (339.91, 435.17)],
)
def test_gof_binning_discrete_skellam_generic_ppf(arg):
    # SciPy's generic ppf of skellam can raise RuntimeError for large
    # parameters, which previously made the binning fail.
    rng = np.random.default_rng(6)
    sample = stats.skellam.rvs(*arg, size=500, random_state=rng)
    freq, expfreq, edges = gof_binning_discrete(sample, stats.skellam, arg)

    assert freq.sum() == len(sample)
    assert_allclose(expfreq.sum(), len(sample))
    cuts = np.floor(edges[1:-1])
    cdf = stats.skellam.cdf(cuts, *arg)
    previous = np.r_[0.0, cdf[:-1]]
    # each bin holds at least 1/20 of the mass, and not any fewer integers
    assert np.all(cdf - previous >= 0.05 - 1e-12)
    assert np.all(stats.skellam.cdf(cuts - 1, *arg) - previous < 0.05)
    expected = len(sample) * np.diff(stats.skellam.cdf(edges, *arg))
    assert_allclose(expfreq, expected, rtol=1e-8, atol=1e-8)
    chis, pval, _, _ = gof_chisquare_discrete(
        stats.skellam, arg, sample, 0.05, "skellam"
    )
    assert_allclose([chis, pval], stats.chisquare(freq, expfreq))


class ConstantCdf(NoPpf):
    """A distribution without a usable ppf whose cdf is a constant."""

    def __init__(self, dist, value):
        super().__init__(dist)
        self.value = value

    def cdf(self, x, *arg):
        return np.full(np.shape(x), self.value)


@pytest.mark.parametrize(
    "dist, value",
    [(stats.poisson, np.nan), (stats.dlaplace, 1.0)],
    ids=["nan-above", "one-below"],
)
def test_gof_binning_discrete_cdf_fallback_no_bracket(dist, value):
    # The search with the cdf expands towards an infinite end of the support.
    # A cdf that never reaches the quantile (nan), or that reaches it
    # everywhere (1, unbounded below), gives no bracket. The doubling steps
    # overflow to infinity before the search gives up.
    sample = np.arange(10)
    with np.errstate(over="ignore"):
        with pytest.raises(RuntimeError, match="could not bracket the quantile"):
            gof_binning_discrete(sample, ConstantCdf(dist, value), (0.5,))


def test_chisquare_power():
    from .results.results_power import pwr_chisquare
    for case in pwr_chisquare.values():
        power = chisquare_power(case.w, case.N, case.df + 1,
                                alpha=case.sig_level)
        assert_almost_equal(power, case.power, decimal=6,
                            err_msg=repr(vars(case)))


def test_chisquare_uniform_2d():
    # Without f_exp, a 2-d f_obs (also a DataFrame with one column) raised,
    # because the totals of the columns were filled into a 1-d array.
    # > freq = c(1048,  660,  510,  420,  362)
    # > chisq.test(freq)
    freq = np.array([1048, 660, 510, 420, 362])
    f_obs = np.column_stack([freq, freq[::-1] + 10])
    stat, pval = chisquare(f_obs)
    assert stat.shape == pval.shape == (2,)
    ref = stats.chisquare(f_obs, axis=0)
    assert_allclose(stat, ref.statistic, rtol=1e-12)
    assert_allclose(pval, ref.pvalue, rtol=1e-12)
    assert_allclose(stat[0], 502.4133333333333, rtol=1e-12)
    assert_allclose(pval[0], 2.0141295982790926e-107, rtol=1e-10)

    stat, pval = chisquare(pd.DataFrame(freq))
    assert_allclose(stat, [502.4133333333333], rtol=1e-12)
    assert_allclose(pval, [2.0141295982790926e-107], rtol=1e-10)

    # the noncentrality uses the total of each column
    stat, pval = chisquare(f_obs, value=0.05)
    nc = 0.05**2 * f_obs.sum(0)
    assert_allclose(pval, stats.ncx2.sf(ref.statistic, 4, nc), rtol=1e-10)


def test_chisquare():
    # TODO: no tests for ``value`` yet
    res1 = Holder()
    res2 = Holder()
    # > freq = c(1048,  660,  510,  420,  362)
    # > pr1 = c(1020,  690,  510,  420,  360)
    # > pr2 = c(1050,  660,  510,  420,  360)
    # > c = chisq.test(freq, p=pr1, rescale.p = TRUE)
    # > cat_items(c, "res1.")
    res1.statistic = 2.084086388178453
    res1.parameter = 4
    res1.p_value = 0.72029651761105
    res1.method = "Chi-squared test for given probabilities"
    res1.data_name = "freq"
    res1.observed = np.array([
         1048, 660, 510, 420, 362
        ])
    res1.expected = np.array([
         1020, 690, 510, 420, 360
        ])
    res1.residuals = np.array([
         0.876714007519206, -1.142080481440321, -2.517068894406109e-15,
         -2.773674830645328e-15, 0.105409255338946
        ])

    # > c = chisq.test(freq, p=pr2, rescale.p = TRUE)
    # > cat_items(c, "res2.")
    res2.statistic = 0.01492063492063492
    res2.parameter = 4
    res2.p_value = 0.999972309849908
    res2.method = "Chi-squared test for given probabilities"
    res2.data_name = "freq"
    res2.observed = np.array([
         1048, 660, 510, 420, 362
        ])
    res2.expected = np.array([
         1050, 660, 510, 420, 360
        ])
    res2.residuals = np.array([
         -0.06172133998483677, 0, -2.517068894406109e-15,
         -2.773674830645328e-15, 0.105409255338946
        ])

    freq = np.array([1048,  660,  510,  420,  362])
    pr1 = np.array([1020,  690,  510,  420,  360])
    pr2 = np.array([1050,  660,  510,  420,  360])

    for pr, res in zip([pr1, pr2], [res1, res2], strict=True):
        stat, pval = chisquare(freq, pr)
        assert_almost_equal(stat, res.statistic, decimal=12)
        assert_almost_equal(pval, res.p_value, decimal=13)


def test_chisquare_uniform():
    # > freq = c(1048,  660,  510,  420,  362)
    # > ct = chisq.test(freq)
    # printed with options(digits = 17)
    freq = np.array([1048, 660, 510, 420, 362])
    stat, pval = chisquare(freq)
    assert_allclose(stat, 502.4133333333333, rtol=1e-12)
    assert_allclose(pval, 2.0141295982790926e-107, rtol=1e-10)


@pytest.mark.parametrize(
    "value, ddof, r_pvalue",
    [
        (0.05, 0, 0.98100228966613856),
        (0.1, 0, 0.99999724840509674),
        (0.05, 1, 0.96531121163492439),
    ],
)
def test_chisquare_value(value, ddof, r_pvalue):
    # Under the null hypothesis that the effect size is value, the statistic
    # has a noncentral chisquare distribution with noncentrality
    # value ** 2 * nobs.
    # > freq = c(1048,  660,  510,  420,  362)
    # > pr1 = c(1020,  690,  510,  420,  360)
    # > c1 = chisq.test(freq, p = pr1, rescale.p = TRUE)
    # > pchisq(c1$statistic, 4 - ddof, ncp = value^2 * sum(freq),
    # +        lower.tail = FALSE)
    freq = np.array([1048, 660, 510, 420, 362])
    pr1 = np.array([1020, 690, 510, 420, 360])
    stat, pval = chisquare(freq, pr1, value=value, ddof=ddof)
    assert_allclose(stat, 2.084086388178453, rtol=1e-12)
    assert_allclose(pval, r_pvalue, rtol=1e-12)

    res = chisquare(freq, pr1, value=value, ddof=ddof, return_basic=False)
    assert isinstance(res, ChisquareResult)
    assert_allclose([res.chisq, res.pvalue], [stat, pval], rtol=1e-15)
    assert res.df == 4 - ddof
    assert res.distribution == "ncx2"
    res0 = chisquare(freq, pr1, return_basic=False)
    assert_allclose(res0.pvalue, 0.72029651761105, rtol=1e-12)
    assert res0.df == 4
    assert res0.distribution == "chi2"


def test_chisquare_effectsize():

    pr1 = np.array([1020,  690,  510,  420,  360])
    pr2 = np.array([1050,  660,  510,  420,  360])
    # > library(pwr)
    # > ES.w1(pr1/3000, pr2/3000)
    es_r = 0.02699815282115563
    es1 = chisquare_effectsize(pr1, pr2)
    es2 = chisquare_effectsize(pr1, pr2, cohen=False)
    assert_almost_equal(es1, es_r, decimal=14)
    assert_almost_equal(es2, es_r**2, decimal=14)

    # regression tests for correction
    res1 = chisquare_effectsize(pr1, pr2, cohen=False,
                                correction=(3000, len(pr1)-1))
    res0 = 0  # -0.00059994422693327625
    assert_equal(res1, res0)
    pr3 = pr2 + [0, 0, 0, 50, 50]
    res1 = chisquare_effectsize(pr1, pr3, cohen=False,
                                correction=(3000, len(pr1)-1))
    res0 = 0.0023106468846296755
    assert_almost_equal(res1, res0, decimal=14)
    # compare
    # res_nc = chisquare_effectsize(pr1, pr3, cohen=False)
    # 0.0036681143072077533


def test_chisquare_effectsize_negative_probs_raises():
    # negative probability entries previously returned nan silently
    with pytest.raises(ValueError, match="probs0 and probs1 must be non-negative"):
        chisquare_effectsize(np.array([-0.1, 0.6]), np.array([0.5, 0.5]))
    es = chisquare_effectsize(np.array([0.3, 0.7]), np.array([0.5, 0.5]))
    assert np.isfinite(es)
    assert es >= 0


@pytest.mark.parametrize("container", [list, tuple])
def test_chisquare_power_sequences(container):
    # effect_size, nobs and n_bins as lists or tuples raised a TypeError in
    # the arithmetic; the reference values are those of test_chisquare_power
    # from pwr.chisq.test of the R package pwr
    from .results.results_power import pwr_chisquare

    cases = list(pwr_chisquare.values())
    power = chisquare_power(
        container(case.w for case in cases),
        container(case.N for case in cases),
        container(case.df + 1 for case in cases),
        alpha=container(case.sig_level for case in cases),
    )
    # atol: as in test_chisquare_power, the R values are matched to 6 decimals
    assert_allclose(power, [case.power for case in cases], rtol=0, atol=1e-6)
    # a scalar result stays a scalar
    assert np.ndim(chisquare_power(cases[0].w, cases[0].N, cases[0].df + 1)) == 0
    # one sequence among scalars, against the scalar results
    args = (0.3, 50, 5)
    for pos, values in enumerate([(0.2, 0.3), (50, 80), (4, 5)]):
        seq_args = list(args)
        seq_args[pos] = container(values)
        expected = []
        for value in values:
            scalar_args = list(args)
            scalar_args[pos] = value
            expected.append(chisquare_power(*scalar_args))
        assert_allclose(chisquare_power(*seq_args), expected, rtol=1e-13)


def test_chisquare_power_invalid_inputs_raises():
    # impossible inputs previously returned nan power silently
    with pytest.raises(ValueError, match="nobs must be positive"):
        chisquare_power(0.3, -5, 5, alpha=0.1)
    with pytest.raises(ValueError, match="n_bins must be at least 1"):
        chisquare_power(0.3, 50, 0, alpha=0.1)
    with pytest.raises(ValueError, match="alpha must be in the range"):
        chisquare_power(0.3, 50, 5, alpha=2)
    # NaN is not in any of the valid ranges
    with pytest.raises(ValueError, match="alpha must be in the range"):
        chisquare_power(0.3, 50, 5, alpha=np.nan)
    with pytest.raises(ValueError, match="alpha must be in the range"):
        chisquare_power(0.3, 50, 5, alpha=[0.05, np.nan])
    with pytest.raises(ValueError, match="nobs must be positive"):
        chisquare_power(0.3, np.nan, 5, alpha=0.1)
    with pytest.raises(ValueError, match="n_bins must be at least 1"):
        chisquare_power(0.3, 50, np.nan, alpha=0.1)
    p = chisquare_power(0.3, 50, 5, alpha=0.1)
    assert np.isfinite(p)
    assert 0 < p < 1


@pytest.mark.parametrize(
    "observed, expected, axis",
    [
        (np.array([[2.0, 4.0], [5.0, 1.0]]),
         np.array([[3.0, 3.0], [3.0, 3.0]]), -3),
        (np.array([[2.0, 4.0], [5.0, 1.0]]),
         np.array([[3.0, 3.0], [3.0, 3.0]]), -4),
        (np.array([2.0, 4.0, 4.0]), np.array([0.2, 0.3, 0.5]), -2),
        (np.array([[2.0, 4.0], [5.0, 1.0]]),
         np.array([[3.0, 3.0], [3.0, 3.0]]), 3),
        (np.array([2.0, 4.0, 4.0]), np.array([0.2, 0.3, 0.5]), 2),
    ],
)
def test_powerdiscrepancy_invalid_axis_rejected(observed, expected, axis):
    # Out-of-range axes must remain errors; only in-range negative axes
    # are normalized to their positive equivalents.
    with pytest.raises(AxisError):
        powerdiscrepancy(observed, expected, axis=axis)


def test_powerdiscrepancy_legal_negative_axis_1d():
    observed = np.array([2.0, 4.0, 4.0])
    expected = np.array([0.2, 0.3, 0.5])
    d_pos, p_pos = powerdiscrepancy(observed, expected, axis=0)
    d_neg, p_neg = powerdiscrepancy(observed, expected, axis=-1)
    assert_allclose(d_pos, d_neg, rtol=1e-13, atol=1e-13)
    assert_allclose(p_pos, p_neg, rtol=1e-13, atol=1e-13)


@pytest.mark.parametrize("axis", [None, 1.0, -1.0, "a", "0", (0,), [0], 0.5])
def test_powerdiscrepancy_axis_type_rejected(axis):
    observed = np.array([[2.0, 4.0], [5.0, 1.0]])
    expected = np.array([[3.0, 3.0], [3.0, 3.0]])
    with pytest.raises(TypeError, match="axis must be integer_like"):
        powerdiscrepancy(observed, expected, axis=axis)


@pytest.mark.parametrize("axis", [True, np.False_])
def test_powerdiscrepancy_axis_bool_warns(axis):
    observed = np.array([[2.0, 4.0], [5.0, 1.0]])
    # the same expected count in each of the two bins in axis
    total = observed.sum(int(axis), keepdims=True)
    expected = np.broadcast_to(total / 2, observed.shape)
    with pytest.warns(FutureWarning, match="axis of type bool"):
        result = powerdiscrepancy(observed, expected, axis=axis)
    assert_allclose(result, powerdiscrepancy(observed, expected, axis=int(axis)))


@pytest.mark.parametrize(
    "axis, positive",
    [(np.int64(-2), 0), (np.int32(-1), 1), (np.array(-2), 0), (np.array(-1), 1)],
)
def test_powerdiscrepancy_integer_like_axis(axis, positive):
    # the counts of the two samples are in the columns for axis 0
    observed = np.array([[2.0, 5.0], [4.0, 3.0], [4.0, 12.0]])
    expected = np.array([0.2, 0.3, 0.5])
    if positive == 1:
        observed = observed.T
    d_int, p_int = powerdiscrepancy(observed, expected, axis=positive)
    d, p = powerdiscrepancy(observed, expected, axis=axis)
    assert np.shape(d) == (1, 2)
    assert_allclose(d, d_int, rtol=1e-13)
    assert_allclose(p, p_int, rtol=1e-13)


def test_powerdiscrepancy_axis_not_modified():
    # a 0-d array axis used to be changed in place by ``axis += o.ndim``
    observed = np.array([[2.0, 4.0], [5.0, 1.0]])
    expected = np.array([[3.0, 3.0], [3.0, 3.0]])
    axis = np.array(-1)
    powerdiscrepancy(observed, expected, axis=axis)
    assert axis == -1


POWERDISCREPANCY_NEG_AXIS_CASES = [
    pytest.param(
        [[2, 4, 4], [5, 3, 12]], [0.2, 0.3, 0.5], 0.0, 1, -1, 0, 3,
        [[0.5163081691005691, 2.4482697928373365]],
        [[0.7724761962890626, 0.29401194111858137]],
        id="non_square_2x3_gtest",
    ),
    pytest.param(
        [[2, 4, 4], [5, 3, 12]], [0.2, 0.3, 0.5], "pearson", 1, -1, 0, 3,
        [[0.5333333333333332, 2.1499999999999995]],
        [[0.7659283383646487, 0.34129775530099377]],
        id="non_square_2x3_pearson",
    ),
    pytest.param(
        [[2, 4, 4], [5, 3, 12]], [0.2, 0.3, 0.5], "cressie_read", 1, -1, 0, 3,
        [[0.5269507528860957, 2.2370155789411674]],
        [[0.7683765423698412, 0.3267670362112144]],
        id="non_square_2x3_cressie_read",
    ),
    pytest.param(
        [[2, 4, 4], [5, 3, 12]], [0.2, 0.3, 0.5], -0.5, 1, -1, 0, 3,
        [[0.5100994389013245, 2.6461776622224997]],
        [[0.7748779704962834, 0.2663114391757649]],
        id="non_square_2x3_freeman_tukey",
    ),
    pytest.param(
        [[2, 4, 4], [5, 3, 12]], [0.2, 0.3, 0.5], -1, 1, -1, 0, 3,
        [[0.5053430784314121, 2.8861866203265736]],
        [[0.7767229629629628, 0.23619599999999996]],
        id="non_square_2x3_modified_loglikeratio",
    ),
    pytest.param(
        [[2, 4, 4]], [[2.0, 3.0, 5.0]], 2 / 3.0, 1, -1, 0, 3,
        [0.5269507528860957], [0.7683765423698412],
        id="single_row_1x3",
    ),
    pytest.param(
        [[2], [5], [13]], [[4.0], [6.0], [10.0]], 2 / 3.0, 0, -2, 0, 3,
        [2.1104363082768822], [0.34811647597205697],
        id="single_column_3x1",
    ),
    pytest.param(
        [[2, 5], [4, 3], [4, 12]], [0.2, 0.3, 0.5], "pearson", 0, -2, 0, 3,
        [[0.5333333333333332, 2.1499999999999995]],
        [[0.7659283383646487, 0.34129775530099377]],
        id="shared_probability_vector_axis0",
    ),
    pytest.param(
        [[3, 5, 7, 5], [4, 6, 6, 4], [5, 5, 5, 5]],
        [0.25, 0.25, 0.25, 0.25], "pearson", 1, -1, 0, 4,
        [[1.5999999999999992, 0.7999999999999998, 0.0]],
        [[0.6593898197119852, 0.8494670333918256, 1.0]],
        id="shared_probability_vector_axis1",
    ),
    pytest.param(
        [[2, 4, 4], [5, 3, 12]],
        [[2.0, 3.0, 5.0], [4.0, 6.0, 10.0]], 0.0, 1, -1, 0, 3,
        [[0.5163081691005691, 2.4482697928373365]],
        [[0.7724761962890626, 0.29401194111858137]],
        id="per_sample_expected_counts",
    ),
    pytest.param(
        [[2, 4, 4], [5, 3, 12]], [0.2, 0.3, 0.5], 2 / 3.0, 1, -1, 1, 3,
        [[0.5269507528860957, 2.2370155789411674]],
        [[0.4678916549398682, 0.13474081964075177]],
        id="ddof_one",
    ),
]


@pytest.mark.parametrize(
    "observed, expected, lambd, pos_axis, neg_axis, ddof, k, d_ref, p_ref",
    POWERDISCREPANCY_NEG_AXIS_CASES,
)
def test_powerdiscrepancy_negative_axis(
    observed, expected, lambd, pos_axis, neg_axis, ddof, k, d_ref, p_ref
):
    # The negative axis is an alias and must reproduce the positive-axis
    # result exactly, including shape and degrees of freedom.
    d_pos, p_pos = powerdiscrepancy(
        observed, expected, lambd=lambd, axis=pos_axis, ddof=ddof
    )
    d_neg, p_neg = powerdiscrepancy(
        observed, expected, lambd=lambd, axis=neg_axis, ddof=ddof
    )

    assert np.shape(d_neg) == np.shape(d_pos) == np.shape(d_ref)
    assert np.shape(p_neg) == np.shape(p_pos) == np.shape(p_ref)
    assert_allclose(d_pos, d_ref, rtol=1e-12, atol=1e-12)
    assert_allclose(p_pos, p_ref, rtol=1e-12, atol=1e-12)
    assert_allclose(d_neg, d_ref, rtol=1e-12, atol=1e-12)
    assert_allclose(p_neg, p_ref, rtol=1e-12, atol=1e-12)
    assert_allclose(d_neg, d_pos, rtol=1e-13, atol=1e-13)
    assert_allclose(p_neg, p_pos, rtol=1e-13, atol=1e-13)
    # ddof is reflected in the chi-square degrees of freedom k - 1 - ddof.
    assert_allclose(p_neg, stats.chi2.sf(d_ref, k - 1 - ddof), rtol=1e-12, atol=1e-12)


def _effectsize_1d(p0, p1, correction):
    # The effect size of one pair of probability vectors, from its definition
    p0 = p0 / p0.sum()
    p1 = p1 / p1.sum()
    d2 = ((p1 - p0) ** 2 / p0).sum()
    if correction is not None:
        nobs, df = correction
        d2 = max((d2 * nobs - ((p1 - p0) / p0).sum() - df) / (nobs - 1.0), 0)
    return d2


@pytest.mark.parametrize("correction", [None, (1000, 3)])
@pytest.mark.parametrize(
    "shape, axis",
    [
        ((3, 4, 5), 0),
        ((3, 4, 5), 1),
        ((3, 4, 5), 2),
        ((3, 4, 5), -1),
        ((3, 4, 5), -2),
        ((3, 4, 5), -3),
        ((4, 4), 1),
        ((4, 4), -1),
    ],
)
def test_chisquare_effectsize_axis(shape, axis, correction):
    # An axis other than 0 used to raise a broadcast error or, for square
    # arrays, normalize along the wrong axis
    rng = np.random.default_rng(6540)
    p0 = rng.uniform(0.5, 2.0, size=shape)
    p1 = rng.uniform(0.5, 2.0, size=shape)
    res = chisquare_effectsize(p0, p1, correction=correction, cohen=False, axis=axis)
    m0 = np.moveaxis(p0, axis, -1).reshape(-1, shape[axis])
    m1 = np.moveaxis(p1, axis, -1).reshape(-1, shape[axis])
    expected = [_effectsize_1d(a, b, correction) for a, b in zip(m0, m1, strict=True)]
    expected = np.reshape(expected, np.delete(shape, axis))
    assert np.all(expected > 0)  # the correction does not truncate
    assert_allclose(res, expected, rtol=1e-12)


@pytest.mark.parametrize("axis", [1, -1])
def test_chisquare_effectsize_axis_broadcast(axis):
    # axis is an axis of the broadcast arrays: probs0 of shape (5,) is the
    # same null for each of the 3 rows of probs1
    probs0 = np.array([1020, 690, 510, 420, 360])
    probs1 = np.array([[1050, 660, 510, 420, 360], [1000, 700, 520, 420, 360],
                       [800, 800, 500, 500, 400]])
    res = chisquare_effectsize(probs0, probs1, axis=axis)
    expected = [np.sqrt(_effectsize_1d(probs0, p1, None)) for p1 in probs1]
    assert_allclose(res, expected, rtol=1e-12)
    # the first row is the pair with the reference value of
    # test_chisquare_effectsize
    assert_allclose(res[0], 0.02699815282115563, rtol=1e-12)


def test_chisquare_effectsize_axis_none():
    rng = np.random.default_rng(6541)
    p0 = rng.uniform(0.5, 2.0, size=(3, 4))
    p1 = rng.uniform(0.5, 2.0, size=(3, 4))
    res = chisquare_effectsize(p0, p1, axis=None)
    expected = np.sqrt(_effectsize_1d(p0.ravel(), p1.ravel(), None))
    assert_allclose(res, expected, rtol=1e-12)


FREQ = np.array([1048.0, 660, 510, 420, 362])
PROBS = np.array([1020.0, 690, 510, 420, 360]) / 3000


@pytest.mark.parametrize(
    "f_obs, f_exp",
    [
        (np.array([3.0, 7, 12]), np.array([[7.0], [8.0], [7.0]])),
        (np.array([3.0, 7, 12]), np.array([[7.0, 8.0, 7.0]])),
        (FREQ[:, None], 3000 * PROBS),
        # a single bin in f_obs against two in f_exp
        (FREQ[None, :], 3000 * np.ones((2, 1))),
    ],
)
def test_chisquare_f_exp_adds_samples(f_obs, f_exp):
    # f_exp was broadcast to samples that f_obs does not have, and gave one
    # statistic for each bin or for each column of f_exp
    msg = "f_exp with shape .* does not broadcast to the shape"
    with pytest.raises(ValueError, match=msg):
        chisquare(f_obs, f_exp)


def test_chisquare_single_bin_adds_series_raises():
    # one bin has no degrees of freedom, the p-values would be nan
    with pytest.raises(ValueError, match="does not broadcast"):
        chisquare(np.array([[3.0]]), np.array([[3.0, 4.0]]))


def test_chisquare_f_exp_broadcast():
    # f_exp that broadcasts to the shape of f_obs
    f_obs = np.column_stack([FREQ, FREQ[::-1]])
    stat, pval = chisquare(f_obs, 3000 * PROBS[:, None])
    for i in range(2):
        ref = stats.chisquare(f_obs[:, i], 3000 * PROBS)
        assert_allclose([stat[i], pval[i]], ref, rtol=1e-12)
    # the same expected count in each bin
    stat, pval = chisquare(FREQ, np.array([600.0]))
    assert_allclose([stat, pval], stats.chisquare(FREQ), rtol=1e-12)


@pytest.mark.parametrize(
    "observed, expected, axis",
    [
        (np.array([3.0, 7, 12]), np.array([[7.0], [8.0], [7.0]]), 0),
        (np.array([3.0, 7, 12]), np.array([[0.3, 0.4, 0.3]]), 0),
        # a single bin in observed against several in expected
        (FREQ[None, :], np.vstack([PROBS, PROBS]), 0),
        (FREQ[:, None], np.column_stack([PROBS, PROBS]), 1),
    ],
)
def test_powerdiscrepancy_expected_adds_series(observed, expected, axis):
    # expected was broadcast to series that observed does not have
    msg = "expected with shape .* does not broadcast to the shape"
    with pytest.raises(ValueError, match=msg):
        powerdiscrepancy(observed, expected, axis=axis)


@pytest.mark.parametrize("axis", [0, 1, -1, -2])
@pytest.mark.parametrize("lambd", [0, 1, 2 / 3])
def test_powerdiscrepancy_single_series_1d_expected(axis, lambd):
    # a 1-d expected holds the bins of each series of a 2-d observed, also
    # of a single series. A single column gave one statistic for each bin,
    # a single row raised an AxisError
    observed = FREQ[:, None] if axis in (0, -2) else FREQ[None, :]
    stat, pval = powerdiscrepancy(observed, PROBS, lambd=lambd, axis=axis)
    expected = PROBS[:, None] if axis in (0, -2) else PROBS[None, :]
    stat2, pval2 = powerdiscrepancy(observed, expected, lambd=lambd, axis=axis)
    assert stat.shape == pval.shape == (1,)
    assert_allclose(stat, stat2, rtol=1e-13)
    assert_allclose(pval, pval2, rtol=1e-13)
    ref = stats.power_divergence(FREQ, FREQ.sum() * PROBS, lambda_=lambd)
    assert_allclose([stat[0], pval[0]], ref, rtol=1e-12)


@pytest.mark.parametrize(
    "probs1, axis",
    [
        (PROBS[:, None], 0),
        (PROBS[:, None], 1),
        (np.vstack([PROBS, PROBS[::-1]]), 0),
        (np.vstack([PROBS, PROBS[::-1]]), -2),
    ],
)
def test_chisquare_effectsize_broadcast_bins(probs1, axis):
    # the bins of probs0 were broadcast over axis and gave a wrong effect
    # size for each element of the other axis
    msg = "probs0 and probs1 must have the same length in axis"
    with pytest.raises(ValueError, match=msg):
        chisquare_effectsize(PROBS[::-1], probs1, axis=axis)


def test_chisquare_effectsize_broadcast_series():
    # probs0 with one series is the null for each series of probs1
    probs1 = np.column_stack([PROBS[::-1], PROBS])
    res = chisquare_effectsize(PROBS[:, None], probs1, axis=0)
    assert_allclose(res, [chisquare_effectsize(PROBS, PROBS[::-1]), 0], atol=1e-15)


@pytest.mark.parametrize(
    "case, probs0, counts",
    [
        ("correction", [1020, 690, 510, 420, 360], [1050, 660, 510, 470, 410]),
        ("correction small", [0.5, 0.3, 0.2], [1, 2, 7]),
    ],
)
def test_chisquare_effectsize_correction_unbiased(case, probs0, counts):
    # With correction, the squared effect size is the unbiased estimator of
    # sum(p^2 / p0) - 1 if nobs is the number of observations in probs1. The
    # script for R checks that it is unbiased with all multinomial samples
    correction = (np.sum(counts), len(counts) - 1)
    actual = chisquare_effectsize(probs0, counts, correction=correction, cohen=False)
    expected = r_values("chisquare_effectsize")[case][0]
    assert_allclose(actual, expected, rtol=1e-10)


@pytest.mark.parametrize("func", ["chisquare", "powerdiscrepancy-0",
                                  "powerdiscrepancy-1"])
def test_one_series_several_expected_warns(func):
    f_exp = np.column_stack([3000 * PROBS, np.full(5, 600.0)])
    f_obs = FREQ[:, None]
    if func == "chisquare":
        match = "Each series of f_exp is compared with f_obs"
        with pytest.warns(FutureWarning, match=match):
            stat, pval = chisquare(f_obs, f_exp)
        repeated = chisquare(np.broadcast_to(f_obs, f_exp.shape), f_exp)
    else:
        axis = int(func[-1])
        if axis == 1:
            f_obs, f_exp = f_obs.T, f_exp.T
        match = "Each series of expected is compared with observed"
        with pytest.warns(FutureWarning, match=match):
            stat, pval = powerdiscrepancy(f_obs, f_exp, lambd=1, axis=axis)
        repeated = powerdiscrepancy(
            np.broadcast_to(f_obs, f_exp.shape), f_exp, lambd=1, axis=axis
        )
    assert_allclose(np.ravel(stat), np.ravel(repeated[0]), rtol=1e-13)
    assert_allclose(np.ravel(pval), np.ravel(repeated[1]), rtol=1e-13)
    ref = [stats.chisquare(FREQ, e) for e in (3000 * PROBS, np.full(5, 600.0))]
    assert_allclose(np.ravel(stat), [r[0] for r in ref], rtol=1e-12)
    assert_allclose(np.ravel(pval), [r[1] for r in ref], rtol=1e-12)


class _OnlyCdf:
    # the support in the attributes a and b, and no support or ppf method
    a, b = 0, np.inf

    def cdf(self, k, mu):
        return stats.poisson.cdf(k, mu)


def test_gof_binning_discrete_without_support_warns():
    rng = np.random.default_rng(33)
    sample = rng.poisson(3, 200)
    expected = gof_binning_discrete(sample, stats.poisson, (3,))
    with pytest.warns(FutureWarning, match="without a support method"):
        result = gof_binning_discrete(sample, _OnlyCdf(), (3,))
    assert_equal(result[0], expected[0])
    assert_allclose(result[1], expected[1], rtol=1e-13)
    # poisson has the support 0, 1, ..., and the lower edge is a
    assert_allclose(result[2], expected[2], rtol=1e-13)


@pytest.mark.parametrize("nsupp", [7.5, np.float64(1.5), np.float32(12.5)])
def test_gof_binning_discrete_non_integer_nsupp_warns(nsupp):
    rng = np.random.default_rng(33)
    sample = rng.poisson(3, 200)
    with pytest.warns(FutureWarning, match="non-integer nsupp"):
        freq, expfreq, edges = gof_binning_discrete(
            sample, stats.poisson, (3,), nsupp=nsupp
        )
    # each bin but the last has at least the probability 1 / nsupp, and no
    # smaller upper edge does
    upper = np.floor(edges[1:-1])
    lower = np.r_[-1, upper[:-1]]
    mass = stats.poisson.cdf(upper, 3) - stats.poisson.cdf(lower, 3)
    assert np.all(mass >= 1 / nsupp - 1e-14)
    assert np.all(
        stats.poisson.cdf(upper - 1, 3) - stats.poisson.cdf(lower, 3) < 1 / nsupp
    )
    assert_allclose(expfreq[:-1], 200 * mass, rtol=1e-12)
    assert_equal(freq, np.histogram(sample, edges)[0])


@pytest.mark.parametrize("nsupp", [np.inf, np.nan, 0.5])
def test_gof_binning_discrete_non_integer_nsupp_raises(nsupp):
    with pytest.raises(TypeError, match="nsupp"):
        gof_binning_discrete(np.arange(10), stats.randint, (0, 10), nsupp=nsupp)


def test_chisquare_power_nobs_zero_warns():
    nobs = np.array([0, 50, 100])
    with pytest.warns(FutureWarning, match="nobs=0 is deprecated"):
        power = chisquare_power(0.3, nobs, 4, alpha=0.1)
    # without observations the test rejects with probability alpha
    expected = np.r_[0.1, chisquare_power(0.3, nobs[1:], 4, alpha=0.1)]
    assert_allclose(power, expected, rtol=1e-12)


@pytest.mark.parametrize("alpha", [0, 1, [0, 0.05, 1]])
def test_chisquare_power_alpha_end_points_warns(alpha):
    with pytest.warns(FutureWarning, match="alpha equal to 0 or 1"):
        power = chisquare_power(0.3, 100, 4, alpha=alpha)
    # a test of level 0 never rejects and one of level 1 always does
    inner = chisquare_power(0.3, 100, 4, alpha=0.05)
    expected = [inner if a == 0.05 else a for a in np.atleast_1d(alpha)]
    assert_allclose(np.atleast_1d(power), expected, rtol=1e-12)


@pytest.mark.parametrize(
    "kwds, match",
    [
        # no degrees of freedom, or a nan or inf argument: nan power
        ({"nobs": 0, "n_bins": 1}, "nobs must be positive"),
        ({"nobs": [0, 50], "n_bins": 4, "ddof": 3}, "nobs must be positive"),
        ({"nobs": 0, "effect_size": np.inf}, "nobs must be positive"),
        ({"nobs": 0, "effect_size": [0.3, np.nan]}, "nobs must be positive"),
        ({"alpha": 0, "n_bins": 1}, "alpha must be in the range"),
        ({"alpha": 1, "effect_size": np.nan}, "alpha must be in the range"),
        ({"alpha": 0, "effect_size": np.nan}, "alpha must be in the range"),
    ],
)
def test_chisquare_power_limits_undefined_raises(kwds, match):
    kwds = {"effect_size": 0.3, "nobs": 100, "n_bins": 4} | kwds
    with pytest.raises(ValueError, match=match):
        chisquare_power(**kwds)
