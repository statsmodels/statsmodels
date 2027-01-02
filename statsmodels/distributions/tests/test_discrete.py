from statsmodels.compat.python import PYTHON_IMPL_WASM

import json
from pathlib import Path
import warnings

import numpy as np
from numpy.testing import assert_allclose, assert_equal
import pandas as pd
import pytest
from scipy import stats
from scipy.special import gammaln, poch, stirling2
from scipy.stats import nbinom, poisson

from statsmodels.distributions.discrete import (
    DiscretizedCount,
    DiscretizedModel,
    genpoisson_p,
    truncatednegbin,
    truncatedpoisson,
    zigenpoisson,
    zinegbin,
    zipoisson,
)
from statsmodels.tools.tools import Bunch

# see results/generate_results_distributions.R
RESULTS_R = json.loads(
    (Path(__file__).parent / "results" / "results_distributions_r.json").read_text()
)


@pytest.mark.parametrize(
    "dist, args, lower",
    [
        (genpoisson_p, (20.0, 0.3, 1.0), 0),
        (genpoisson_p, (50.0, 0.3, 2.0), 0),
        (zigenpoisson, (50.0, 0.3, 1.0, 0.2), 0),
        (truncatedpoisson, (20.0, 15), 16),
        (truncatedpoisson, (50.0, 0), 1),
        (truncatednegbin, (50.0, 0.5, 2.0, 0), 1),
    ],
    ids=["gp1", "gp2", "zigp", "truncpoisson15", "truncpoisson0", "truncnegbin"],
)
def test_ppf_rvs_large_mean(dist, args, lower):
    # The ppf of scipy's rv_discrete raised "RuntimeError: updating stopped,
    # endless loop" for about 1% of the probabilities if the mean is large
    # (for example for q = 0.1827 with truncatedpoisson and mu=20).
    k = np.arange(lower, 6000)
    cdf = np.cumsum(dist.pmf(k, *args))
    q = np.random.default_rng(0).uniform(size=400)
    q = np.concatenate([q, [0.18271237892656245, 0.18294332467571872]])
    assert_equal(dist.ppf(q, *args), lower + np.searchsorted(cdf, q, side="left"))
    assert_equal(dist.isf(q, *args), lower + np.searchsorted(cdf, 1 - q, side="left"))

    # rvs inverts the cdf at uniform draws
    size = 300
    u = np.random.default_rng(1).uniform(size=size)
    rvs = dist.rvs(*args, size=size, random_state=np.random.default_rng(1))
    assert_equal(rvs, lower + np.searchsorted(cdf, u, side="left"))


class TestGenpoisson_p:
    # Test Generalized Poisson Distribution

    def test_mean_var_scipy_methods(self):
        # mean and var are implemented as stats, they accept lists and loc
        # and are nan for arguments outside of the parameter space.
        # The dispersion factor is (1 + alpha * mu**(p - 1))**2.
        mean = genpoisson_p.mean([1.0, 2.0], 0.1, 2)
        var = genpoisson_p.var([1.0, 2.0], 0.1, 2)
        assert_allclose(mean, [1.0, 2.0], rtol=1e-12)
        assert_allclose(var, [1.0 * 1.1**2, 2.0 * 1.2**2], rtol=1e-12)
        assert_allclose(genpoisson_p.mean(3.0, 0.1, 1, loc=2), 5.0, rtol=1e-12)
        assert_allclose(genpoisson_p(3.0, 0.1, 1, loc=2).var(), 3.0 * 1.1**2, rtol=1e-12)
        assert np.isnan(genpoisson_p.mean(-1.0, 0.1, 2))
        assert np.isnan(genpoisson_p.var(1.0, 0.1, -2))
        assert np.isnan(genpoisson_p.var(1.0, np.nan, 2))

    def test_pmf_p1(self):
        poisson_pmf = poisson.pmf(1, 1)
        genpoisson_pmf = genpoisson_p.pmf(1, 1, 0, 1)
        assert_allclose(poisson_pmf, genpoisson_pmf, rtol=1e-15)

    def test_pmf_p2(self):
        poisson_pmf = poisson.pmf(2, 2)
        genpoisson_pmf = genpoisson_p.pmf(2, 2, 0, 2)
        assert_allclose(poisson_pmf, genpoisson_pmf, rtol=1e-15)

    def test_pmf_p5(self):
        poisson_pmf = poisson.pmf(10, 2)
        genpoisson_pmf_5 = genpoisson_p.pmf(10, 2, 1e-25, 5)
        assert_allclose(poisson_pmf, genpoisson_pmf_5, rtol=1e-12)

    def test_logpmf_p1(self):
        poisson_pmf = poisson.logpmf(5, 2)
        genpoisson_pmf = genpoisson_p.logpmf(5, 2, 0, 1)
        assert_allclose(poisson_pmf, genpoisson_pmf, rtol=1e-15)

    def test_logpmf_p2(self):
        poisson_pmf = poisson.logpmf(6, 1)
        genpoisson_pmf = genpoisson_p.logpmf(6, 1, 0, 2)
        assert_allclose(poisson_pmf, genpoisson_pmf, rtol=1e-15)

    # Reference values for mu=3, alpha=0.3 computed with the
    # (theta, lambda) parameterization of Consul's generalized Poisson
    # distribution: VGAM::dgenpois0, pgenpois0 and qgenpois0 called with
    # theta = mu / a1, lambda = 1 - 1 / a1, a1 = 1 + alpha * mu**(p - 1),
    # for q = [0.01, 0.3, 0.5, 0.9, 0.99].
    @pytest.mark.parametrize(
        "p, pmf, cdf, ppf",
        [
            (
                1.0,
                [0.099490580494858455, 0.18227959867922039, 0.20037586631454854,
                 0.17233985204260596, 0.1281678873643014, 0.086645547338641812,
                 0.054800683477685637],
                [0.099490580494858455, 0.28177017917407887, 0.48214604548862738,
                 0.65448589753123343, 0.78265378489553472, 0.86929933223417655,
                 0.92410001571186218],
                [0, 2, 3, 6, 10],
            ),
            (
                1.5,
                [0.13887459658931381, 0.19476384453986945, 0.18388286090836248,
                 0.14743324587914541, 0.10858911028795222, 0.076127122336327346,
                 0.051752943752740276],
                [0.13887459658931384, 0.33363844112918328, 0.51752130203754576,
                 0.66495454791669117, 0.77354365820464355, 0.84967078054097089,
                 0.90142372429371109],
                [0, 1, 2, 6, 12],
            ),
            (
                2.0,
                [0.20619202825140898, 0.20273143088360335, 0.15946313120505395,
                 0.11791674087125671, 0.085492010675385172, 0.061673235670455101,
                 0.044527142020036457],
                [0.20619202825140892, 0.40892345913501227, 0.56838659034006611,
                 0.68630333121132281, 0.77179534188670795, 0.83346857755716308,
                 0.87799571957719957],
                [0, 1, 2, 7, 15],
            ),
        ],
    )
    def test_reference(self, p, pmf, cdf, ppf):
        k = np.arange(7)
        q = [0.01, 0.3, 0.5, 0.9, 0.99]
        assert_allclose(genpoisson_p.pmf(k, 3.0, 0.3, p), pmf, rtol=1e-10)
        assert_allclose(genpoisson_p.cdf(k, 3.0, 0.3, p), cdf, rtol=1e-10)
        assert_allclose(genpoisson_p.sf(k, 3.0, 0.3, p), 1 - np.array(cdf), rtol=1e-10)
        assert_equal(genpoisson_p.ppf(q, 3.0, 0.3, p), ppf)

    @pytest.mark.parametrize("p", [1.0, 1.5, 2.0])
    def test_mean_var_consul(self, p):
        # Consul's (theta, lambda) parameterization has mean
        # theta / (1 - lambda) and variance theta / (1 - lambda)**3
        mu = np.array([0.5, 3.0, 12.0])
        alpha = 0.3
        a1 = 1 + alpha * mu ** (p - 1)
        theta, lam = mu / a1, 1 - 1 / a1
        assert_allclose(genpoisson_p.mean(mu, alpha, p), theta / (1 - lam), rtol=1e-12)
        assert_allclose(genpoisson_p.var(mu, alpha, p), theta / (1 - lam) ** 3, rtol=1e-12)
        # scalar arguments and the frozen distribution
        frozen = genpoisson_p(mu[1], alpha, p)
        assert_allclose(frozen.mean(), mu[1], rtol=1e-12)
        assert_allclose(frozen.var(), mu[1] * a1[1] ** 2, rtol=1e-12)
        assert_allclose(frozen.std(), np.sqrt(mu[1]) * a1[1], rtol=1e-12)

    def test_underdispersed(self):
        # a negative alpha gives variance below the mean, and the pmf is
        # zero beyond mu / (1 - a1)
        mu, alpha, p = 3.0, -0.05, 1.0
        k = np.arange(100)
        pmf = genpoisson_p.pmf(k, mu, alpha, p)
        assert_allclose(pmf.sum(), 1, rtol=1e-12)
        assert_allclose((k * pmf).sum(), mu, rtol=1e-12)
        var = ((k - mu) ** 2 * pmf).sum()
        assert_allclose(var, mu * (1 + alpha) ** 2, rtol=1e-12)
        assert_allclose(genpoisson_p.var(mu, alpha, p), var, rtol=1e-12)
        assert var < mu


class TestTruncatedPoisson:
    """
    Test Truncated Poisson distribution
    """

    def test_pmf_zero(self):
        poisson_pmf = poisson.pmf(2, 2) / poisson.sf(0, 2)
        tpoisson_pmf = truncatedpoisson.pmf(2, 2, 0)
        assert_allclose(poisson_pmf, tpoisson_pmf, rtol=1e-7)

    def test_logpmf_zero(self):
        poisson_logpmf = poisson.logpmf(2, 2) - np.log(poisson.sf(0, 2))
        tpoisson_logpmf = truncatedpoisson.logpmf(2, 2, 0)
        assert_allclose(poisson_logpmf, tpoisson_logpmf, rtol=1e-7)

    def test_pmf(self):
        poisson_pmf = poisson.pmf(4, 6) / (1 - poisson.cdf(2, 6))
        tpoisson_pmf = truncatedpoisson.pmf(4, 6, 2)
        assert_allclose(poisson_pmf, tpoisson_pmf, rtol=1e-7)

    def test_logpmf(self):
        poisson_logpmf = poisson.logpmf(4, 6) - np.log(poisson.sf(2, 6))
        tpoisson_logpmf = truncatedpoisson.logpmf(4, 6, 2)
        assert_allclose(poisson_logpmf, tpoisson_logpmf, rtol=1e-7)

    # Reference values for mu=2.5 from VGAM::dgaitdpois, pgaitdpois and
    # qgaitdpois with truncate=0:2 (also called with truncate=0), for
    # q = [0.01, 0.3, 0.5, 0.9, 0.99].
    def test_reference(self):
        k = np.arange(9)
        pmf = [0, 0, 0, 0.4685865041114734, 0.2928665650696709,
               0.1464332825348354, 0.061013867722848086,
               0.021790667043874321, 0.0068095834512107243]
        cdf = [0, 0, 0, 0.46858650411147335, 0.7614530691811443,
               0.90788635171597964, 0.96890021943882776,
               0.99069088648270209, 0.99750046993391284]
        assert_allclose(truncatedpoisson.pmf(k, 2.5, 2), pmf, rtol=1e-10)
        assert_allclose(truncatedpoisson.cdf(k, 2.5, 2), cdf, rtol=1e-10, atol=1e-15)
        q = [0.01, 0.3, 0.5, 0.9, 0.99]
        assert_equal(truncatedpoisson.ppf(q, 2.5, 2), [3, 3, 4, 5, 7])

        pmf0 = [0, 0.22356372458463003, 0.27945465573078754,
                0.23287887977565633, 0.14554929985978521,
                0.072774649929892576, 0.03032277080412191,
                0.010829561001472114, 0.0033842378129600348]
        assert_allclose(truncatedpoisson.pmf(k, 2.5, 0), pmf0, rtol=1e-10)

    @pytest.mark.parametrize("trunc", [0, 2, 5])
    def test_cdf_sf_ppf_parent(self, trunc):
        mu = 3.0
        k = np.arange(0, 20)
        norm = poisson.sf(trunc, mu)
        cdf = np.where(k > trunc, (poisson.cdf(k, mu) - poisson.cdf(trunc, mu)) / norm, 0)
        assert_allclose(truncatedpoisson.cdf(k, mu, trunc), cdf, atol=1e-14)
        assert_allclose(truncatedpoisson.sf(k, mu, trunc), 1 - cdf, atol=1e-14)
        # inverse of the renormalised parent cdf
        q = np.array([0.01, 0.2, 0.5, 0.8, 0.99])
        ppf = poisson.ppf(poisson.cdf(trunc, mu) + q * norm, mu)
        assert_equal(truncatedpoisson.ppf(q, mu, trunc), ppf)
        assert_equal(truncatedpoisson.support(mu, trunc), (trunc + 1, np.inf))

    def test_mean_var(self):
        # truncated moments by direct summation of the parent's pmf
        mu, trunc = 4.0, 3
        k = np.arange(4, 100)
        pmf = poisson.pmf(k, mu) / poisson.sf(trunc, mu)
        mean = (k * pmf).sum()
        var = ((k - mean) ** 2 * pmf).sum()
        assert_allclose(truncatedpoisson.mean(mu, trunc), mean, rtol=1e-9)
        assert_allclose(truncatedpoisson.var(mu, trunc), var, rtol=1e-9)


class TestZIPoisson:

    def test_pmf_zero(self):
        poisson_pmf = poisson.pmf(3, 2)
        zipoisson_pmf = zipoisson.pmf(3, 2, 0)
        assert_allclose(poisson_pmf, zipoisson_pmf, rtol=1e-12)

    def test_logpmf_zero(self):
        poisson_logpmf = poisson.logpmf(5, 1)
        zipoisson_logpmf = zipoisson.logpmf(5, 1, 0)
        assert_allclose(poisson_logpmf, zipoisson_logpmf, rtol=1e-12)

    def test_pmf(self):
        poisson_pmf = poisson.pmf(2, 2)
        zipoisson_pmf = zipoisson.pmf(2, 2, 0.1)
        assert_allclose(poisson_pmf, zipoisson_pmf, rtol=5e-2, atol=5e-2)

    def test_logpmf(self):
        poisson_logpmf = poisson.logpmf(7, 3)
        zipoisson_logpmf = zipoisson.logpmf(7, 3, 0.1)
        assert_allclose(poisson_logpmf, zipoisson_logpmf, rtol=5e-2, atol=5e-2)

    def test_cdf_zero(self):
        poisson_cdf = poisson.cdf(3, 2)
        zipoisson_cdf = zipoisson.cdf(3, 2, 0)
        assert_allclose(poisson_cdf, zipoisson_cdf, rtol=1e-12)

    def test_ppf_zero(self):
        poisson_ppf = poisson.ppf(5, 1)
        zipoisson_ppf = zipoisson.ppf(5, 1, 0)
        assert_allclose(poisson_ppf, zipoisson_ppf, rtol=1e-12)

    def test_mean_var(self):
        poisson_mean, poisson_var = poisson.mean(12), poisson.var(12)
        zipoisson_mean = zipoisson.mean(12, 0)
        zipoisson_var = zipoisson.var(12, 0)
        assert_allclose(poisson_mean, zipoisson_mean, rtol=1e-10)
        assert_allclose(poisson_var, zipoisson_var, rtol=1e-10)

        m = np.array([1, 5, 10])
        poisson_mean, poisson_var = poisson.mean(m), poisson.var(m)
        zipoisson_mean = zipoisson.mean(m, 0)
        zipoisson_var = zipoisson.var(m, 0.0)
        assert_allclose(poisson_mean, zipoisson_mean, rtol=1e-10)
        assert_allclose(poisson_var, zipoisson_var, rtol=1e-10)

    def test_mean_var_scipy_methods(self):
        # mean and var are implemented as stats, they accept lists and loc
        # and are nan for arguments outside of the parameter space.
        # mean (1 - w) * mu, var (1 - w) * mu * (1 + w * mu)
        mean = zipoisson.mean([1.0, 2.0], [0.1, 0.2])
        var = zipoisson.var([1.0, 2.0], [0.1, 0.2])
        assert_allclose(mean, [0.9, 1.6], rtol=1e-12)
        assert_allclose(var, [0.9 * 1.1, 1.6 * 1.4], rtol=1e-12)
        assert_allclose(zipoisson.mean(2.0, 0.3, loc=1), 1.4 + 1, rtol=1e-12)
        assert_allclose(zipoisson(2.0, 0.3, loc=1).var(), 1.4 * 1.6, rtol=1e-12)
        assert np.isnan(zipoisson.mean(2.0, 1.5))
        assert np.isnan(zipoisson.var(2.0, 1.5))
        assert np.isnan(zipoisson.mean(-2.0, 0.3))

    @pytest.mark.parametrize("mu, w", [(2.5, 0.3), (200.0, 0.1)])
    def test_raw_moments(self, mu, w):
        # E[X**k] = sum_j S(k, j) E[(X)_j] with the Stirling numbers of the
        # second kind and the factorial moments E[(X)_j] = mu**j of the
        # Poisson distribution, times 1 - w
        for k in range(1, 7):
            raw = sum(stirling2(k, j, exact=True) * mu**j for j in range(1, k + 1))
            assert_allclose(zipoisson.moment(k, mu, w), (1 - w) * raw, rtol=1e-10)

    def test_moments(self):
        poisson_m1, poisson_m2 = poisson.moment(1, 12), poisson.moment(2, 12)
        zip_m0 = zipoisson.moment(0, 12, 0)
        zip_m1 = zipoisson.moment(1, 12, 0)
        zip_m2 = zipoisson.moment(2, 12, 0)
        assert_allclose(1, zip_m0, rtol=1e-10)
        assert_allclose(poisson_m1, zip_m1, rtol=1e-10)
        assert_allclose(poisson_m2, zip_m2, rtol=1e-10)

    # Reference values for mu=2.5, w=0.3 from VGAM::dzipois, pzipois and
    # qzipois (pstr0=0.3)
    def test_reference(self):
        k = np.arange(7)
        pmf = [0.35745949903672913, 0.14364874759182289, 0.17956093448977861,
               0.14963411207481553, 0.093521320046759712,
               0.046760660023379835, 0.019483608343074936]
        cdf = [0.35745949903672913, 0.50110824662855202, 0.68066918111833075,
               0.830303293193146, 0.92382461323990595, 0.97058527326328559,
               0.99006888160636053]
        assert_allclose(zipoisson.pmf(k, 2.5, 0.3), pmf, rtol=1e-10)
        assert_allclose(zipoisson.cdf(k, 2.5, 0.3), cdf, rtol=1e-10)
        q = [0.1, 0.3, 0.31, 0.5, 0.9, 0.99]
        assert_equal(zipoisson.ppf(q, 2.5, 0.3), [0, 0, 0, 1, 4, 6])

    @pytest.mark.parametrize("w", [0.0, 0.3, 0.999])
    def test_zero_and_nonzero(self, w):
        # the inflated point mass at zero is w + (1 - w) * poisson.pmf(0)
        mu = 2.0
        assert_allclose(zipoisson.pmf(0, mu, w), w + (1 - w) * np.exp(-mu), rtol=1e-12)
        k = np.arange(1, 8)
        assert_allclose(zipoisson.pmf(k, mu, w), (1 - w) * poisson.pmf(k, mu), rtol=1e-12)
        assert_allclose(zipoisson.logpmf(0, mu, w), np.log(w + (1 - w) * np.exp(-mu)), rtol=1e-12)

    def test_w_zero_all_methods(self):
        # a zero inflation of zero is the Poisson distribution
        mu = 4.5
        k = np.arange(15)
        assert_allclose(zipoisson.sf(k, mu, 0), poisson.sf(k, mu), rtol=1e-12)
        assert_allclose(zipoisson.logcdf(k, mu, 0), poisson.logcdf(k, mu), rtol=1e-12)
        q = np.array([0.001, 0.1, 0.5, 0.9, 0.999])
        assert_equal(zipoisson.ppf(q, mu, 0), poisson.ppf(q, mu))
        assert_equal(zipoisson.isf(q, mu, 0), poisson.isf(q, mu))
        assert_allclose(zipoisson.stats(mu, 0, moments="mvsk"),
                        poisson.stats(mu, moments="mvsk"), rtol=1e-8)
        assert_allclose(zipoisson.entropy(mu, 0), poisson.entropy(mu), rtol=1e-8)

    def test_moments_closed_form(self):
        # raw moments of the Poisson are (1 - w) * (mu, mu + mu**2, ...)
        mu, w = 3.0, 0.2
        raw = [mu, mu + mu**2, mu + 3 * mu**2 + mu**3, mu + 7 * mu**2 + 6 * mu**3 + mu**4]
        for n, expected in enumerate(raw, start=1):
            assert_allclose(zipoisson.moment(n, mu, w), (1 - w) * expected, rtol=1e-8)
        m1 = (1 - w) * mu
        assert_allclose(zipoisson.mean(mu, w), m1, rtol=1e-12)
        assert_allclose(zipoisson.var(mu, w), (1 - w) * raw[1] - m1**2, rtol=1e-12)

    def test_ppf_w_near_one(self):
        # all mass below the first non-zero cdf jump is at zero
        w = 1 - 1e-9
        assert_equal(zipoisson.ppf([0.5, 0.9, w], 2.0, w), [0, 0, 0])
        # the mixture cdf w + (1 - w) F(k) reaches q = 1 - 1e-12 where
        # F(k) reaches 1 - 1e-12 / (1 - w) = 0.999
        assert_equal(zipoisson.ppf(1 - 1e-12, 2.0, w), poisson.ppf(0.999, 2.0))

    @pytest.mark.parametrize("w", [0.01, 0.99])
    def test_rvs_scalar(self, w):
        # a scalar variate is the ppf at one uniform draw, 0 if u <= w
        u = np.random.default_rng(12345).uniform()
        rv = zipoisson.rvs(2.5, w, random_state=np.random.default_rng(12345))
        assert_equal(rv, zipoisson.ppf(u, 2.5, w))
        assert_equal(rv, 0 if u <= w else poisson.ppf((u - w) / (1 - w), 2.5))

    def test_rvs_frequencies(self):
        # frequencies of 20000 draws have standard deviation of at most
        # sqrt(0.25 / 20000) = 0.0035; allow five standard deviations
        mu, w, n = 2.5, 0.3, 20000
        rvs = zipoisson.rvs(mu, w, size=n, random_state=np.random.default_rng(6))
        freq = np.bincount(rvs, minlength=12)[:12] / n
        pmf = zipoisson.pmf(np.arange(12), mu, w)
        assert_allclose(freq, pmf, atol=5 * np.sqrt(0.25 / n))


class TestZIGeneralizedPoisson:
    def test_mean_var_scipy_methods(self):
        # mean (1 - w) * mu, var (1 - w) * mu * ((1 + alpha * mu**(p-1))**2 + w * mu)
        mean = zigenpoisson.mean([1.0, 2.0], 0.1, 2, [0.1, 0.2])
        var = zigenpoisson.var([1.0, 2.0], 0.1, 2, [0.1, 0.2])
        assert_allclose(mean, [0.9, 1.6], rtol=1e-12)
        assert_allclose(var, [0.9 * (1.1**2 + 0.1), 1.6 * (1.2**2 + 0.4)], rtol=1e-12)
        assert_allclose(zigenpoisson.mean(2.0, 0.1, 1, 0.3, loc=1), 1.4 + 1, rtol=1e-12)
        assert np.isnan(zigenpoisson.mean(2.0, 0.1, 1, 1.5))
        assert np.isnan(zigenpoisson.var(-2.0, 0.1, 1, 0.5))

    def test_pmf_zero(self):
        gp_pmf = genpoisson_p.pmf(3, 2, 1, 1)
        zigp_pmf = zigenpoisson.pmf(3, 2, 1, 1, 0)
        assert_allclose(gp_pmf, zigp_pmf, rtol=1e-12)

    def test_logpmf_zero(self):
        gp_logpmf = genpoisson_p.logpmf(7, 3, 1, 1)
        zigp_logpmf = zigenpoisson.logpmf(7, 3, 1, 1, 0)
        assert_allclose(gp_logpmf, zigp_logpmf, rtol=1e-12)

    def test_pmf(self):
        gp_pmf = genpoisson_p.pmf(3, 2, 2, 2)
        zigp_pmf = zigenpoisson.pmf(3, 2, 2, 2, 0.1)
        assert_allclose(gp_pmf, zigp_pmf, rtol=5e-2, atol=5e-2)

    def test_logpmf(self):
        gp_logpmf = genpoisson_p.logpmf(2, 3, 0, 2)
        zigp_logpmf = zigenpoisson.logpmf(2, 3, 0, 2, 0.1)
        assert_allclose(gp_logpmf, zigp_logpmf, rtol=5e-2, atol=5e-2)

    def test_mean_var(self):

        # compare with Poisson special case
        m = np.array([1, 5, 10])
        poisson_mean, poisson_var = poisson.mean(m), poisson.var(m)
        zigenpoisson_mean = zigenpoisson.mean(m, 0, 1, 0)
        zigenpoisson_var = zigenpoisson.var(m, 0.0, 1, 0)
        assert_allclose(poisson_mean, zigenpoisson_mean, rtol=1e-10)
        assert_allclose(poisson_var, zigenpoisson_var, rtol=1e-10)

    @pytest.mark.parametrize("w", [0.0, 0.3, 0.999])
    @pytest.mark.parametrize("p", [1.0, 2.0])
    def test_zero_and_nonzero(self, w, p):
        # pmf(0) = w + (1 - w) * exp(-theta), theta = mu / (1 + alpha * mu**(p-1)),
        # in Consul's parameterization of the parent distribution
        mu, alpha = 3.0, 0.3
        theta = mu / (1 + alpha * mu ** (p - 1))
        assert_allclose(zigenpoisson.pmf(0, mu, alpha, p, w),
                        w + (1 - w) * np.exp(-theta), rtol=1e-12)
        k = np.arange(1, 8)
        assert_allclose(zigenpoisson.pmf(k, mu, alpha, p, w),
                        (1 - w) * genpoisson_p.pmf(k, mu, alpha, p), rtol=1e-12)

    def test_cdf_ppf(self):
        # mixture of a point mass at zero and the generalized Poisson
        mu, alpha, p, w = 3.0, 0.3, 2.0, 0.2
        k = np.arange(25)
        cdf = zigenpoisson.cdf(k, mu, alpha, p, w)
        assert_allclose(cdf, w + (1 - w) * genpoisson_p.cdf(k, mu, alpha, p), rtol=1e-12)
        assert_allclose(zigenpoisson.sf(k, mu, alpha, p, w),
                        (1 - w) * genpoisson_p.sf(k, mu, alpha, p), rtol=1e-12)
        # ppf at q <= cdf(0) is zero, above it the parent's quantile
        q = np.array([0.05, 0.2, 0.3, 0.5, 0.9, 0.99])
        expected = np.searchsorted(cdf, q, side="left")
        assert_equal(zigenpoisson.ppf(q, mu, alpha, p, w), expected)

    def test_mean_var_summation(self):
        mu, alpha, p, w = 3.0, 0.3, 2.0, 0.2
        k = np.arange(300)
        pmf = zigenpoisson.pmf(k, mu, alpha, p, w)
        mean = (k * pmf).sum()
        var = ((k - mean) ** 2 * pmf).sum()
        assert_allclose(zigenpoisson.mean(mu, alpha, p, w), mean, rtol=1e-9)
        assert_allclose(zigenpoisson.var(mu, alpha, p, w), var, rtol=1e-9)


class TestZiNBP:

    def test_pmf_p2(self):
        n, p = zinegbin.convert_params(30, 0.1, 2)
        nb_pmf = nbinom.pmf(100, n, p)
        tnb_pmf = zinegbin.pmf(100, 30, 0.1, 2, 0.01)
        assert_allclose(nb_pmf, tnb_pmf, rtol=1e-5, atol=1e-5)

    def test_logpmf_p2(self):
        n, p = zinegbin.convert_params(10, 1, 2)
        nb_logpmf = nbinom.logpmf(200, n, p)
        tnb_logpmf = zinegbin.logpmf(200, 10, 1, 2, 0.01)
        assert_allclose(nb_logpmf, tnb_logpmf, rtol=1e-2, atol=1e-2)

    def test_cdf_p2(self):
        n, p = zinegbin.convert_params(30, 0.1, 2)
        nbinom_cdf = nbinom.cdf(10, n, p)
        zinbinom_cdf = zinegbin.cdf(10, 30, 0.1, 2, 0)
        assert_allclose(nbinom_cdf, zinbinom_cdf, rtol=1e-12, atol=1e-12)

    def test_ppf_p2(self):
        n, p = zinegbin.convert_params(100, 1, 2)
        nbinom_ppf = nbinom.ppf(0.27, n, p)
        zinbinom_ppf = zinegbin.ppf(0.27, 100, 1, 2, 0)
        assert_allclose(nbinom_ppf, zinbinom_ppf, rtol=1e-12, atol=1e-12)

    def test_mran_var_p2(self):
        n, p = zinegbin.convert_params(7, 1, 2)
        nbinom_mean, nbinom_var = nbinom.mean(n, p), nbinom.var(n, p)
        zinb_mean = zinegbin.mean(7, 1, 2, 0)
        zinb_var = zinegbin.var(7, 1, 2, 0)
        assert_allclose(nbinom_mean, zinb_mean, rtol=1e-10)
        assert_allclose(nbinom_var, zinb_var, rtol=1e-10)

    def test_moments_p2(self):
        n, p = zinegbin.convert_params(7, 1, 2)
        nb_m1, nb_m2 = nbinom.moment(1, n, p), nbinom.moment(2, n, p)
        zinb_m0 = zinegbin.moment(0, 7, 1, 2, 0)
        zinb_m1 = zinegbin.moment(1, 7, 1, 2, 0)
        zinb_m2 = zinegbin.moment(2, 7, 1, 2, 0)
        assert_allclose(1, zinb_m0, rtol=1e-10)
        assert_allclose(nb_m1, zinb_m1, rtol=1e-10)
        assert_allclose(nb_m2, zinb_m2, rtol=1e-10)

    def test_pmf(self):
        n, p = zinegbin.convert_params(1, 0.9, 1)
        nb_logpmf = nbinom.pmf(2, n, p)
        tnb_pmf = zinegbin.pmf(2, 1, 0.9, 2, 0.5)
        assert_allclose(nb_logpmf, tnb_pmf * 2, rtol=1e-7)

    def test_logpmf(self):
        n, p = zinegbin.convert_params(5, 1, 1)
        nb_logpmf = nbinom.logpmf(2, n, p)
        tnb_logpmf = zinegbin.logpmf(2, 5, 1, 1, 0.005)
        assert_allclose(nb_logpmf, tnb_logpmf, rtol=1e-2, atol=1e-2)

    def test_cdf(self):
        n, p = zinegbin.convert_params(1, 0.9, 1)
        nbinom_cdf = nbinom.cdf(2, n, p)
        zinbinom_cdf = zinegbin.cdf(2, 1, 0.9, 2, 0)
        assert_allclose(nbinom_cdf, zinbinom_cdf, rtol=1e-12, atol=1e-12)

    def test_ppf(self):
        n, p = zinegbin.convert_params(5, 1, 1)
        nbinom_ppf = nbinom.ppf(0.71, n, p)
        zinbinom_ppf = zinegbin.ppf(0.71, 5, 1, 1, 0)
        assert_allclose(nbinom_ppf, zinbinom_ppf, rtol=1e-12, atol=1e-12)

    def test_convert(self):
        n, p = zinegbin.convert_params(25, 0.85, 2)
        n_true, p_true = 1.1764705882352942, 0.04494382022471911
        assert_allclose(n, n_true, rtol=1e-12, atol=1e-12)
        assert_allclose(p, p_true, rtol=1e-12, atol=1e-12)

        n, p = zinegbin.convert_params(7, 0.17, 1)
        n_true, p_true = 41.17647058823529, 0.8547008547008547
        assert_allclose(n, n_true, rtol=1e-12, atol=1e-12)
        assert_allclose(p, p_true, rtol=1e-12, atol=1e-12)

    def test_mean_var(self):
        for m in [9, np.array([1, 5, 10])]:
            n, p = zinegbin.convert_params(m, 1, 1)
            nbinom_mean, nbinom_var = nbinom.mean(n, p), nbinom.var(n, p)
            zinb_mean = zinegbin.mean(m, 1, 1, 0)
            zinb_var = zinegbin.var(m, 1, 1, 0)
            assert_allclose(nbinom_mean, zinb_mean, rtol=1e-10)
            assert_allclose(nbinom_var, zinb_var, rtol=1e-10)

    def test_mean_var_scipy_methods(self):
        # mean (1 - w) * mu, var (1 - w) * mu * (1 + alpha * mu**(p-1) + w * mu)
        mean = zinegbin.mean([1.0, 2.0], 0.5, 2, [0.1, 0.2])
        var = zinegbin.var([1.0, 2.0], 0.5, 2, [0.1, 0.2])
        assert_allclose(mean, [0.9, 1.6], rtol=1e-12)
        assert_allclose(var, [0.9 * (1 + 0.5 + 0.1), 1.6 * (1 + 1.0 + 0.4)], rtol=1e-12)
        assert_allclose(zinegbin.mean(2.0, 0.5, 1, 0.3, loc=1), 1.4 + 1, rtol=1e-12)
        assert np.isnan(zinegbin.mean(2.0, 0.5, 1, 1.5))
        assert np.isnan(zinegbin.var(-2.0, 0.5, 1, 0.5))

    @pytest.mark.parametrize(
        "mu, alpha, p, w", [(3.0, 0.5, 2.0, 0.2), (50.0, 3.0, 2.0, 0.1), (20.0, 2.0, 1.0, 0.3)]
    )
    def test_raw_moments(self, mu, alpha, p, w):
        # E[X**k] = sum_j S(k, j) E[(X)_j] with the Stirling numbers of the
        # second kind and the factorial moments of the negative binomial
        # distribution E[(X)_j] = n (n + 1) ... (n + j - 1) ((1 - prob) / prob)**j,
        # times 1 - w. The sum of the pmf converges slowly for the second case.
        n, prob = zinegbin.convert_params(mu, alpha, p)
        raw = [
            (1 - w) * sum(
                stirling2(k, j, exact=True) * poch(n, j) * ((1 - prob) / prob) ** j
                for j in range(1, k + 1)
            )
            for k in range(1, 5)
        ]
        for k in range(1, 5):
            assert_allclose(zinegbin.moment(k, mu, alpha, p, w), raw[k - 1], rtol=1e-10)
        # skewness and kurtosis from the central moments
        m1, m2, m3, m4 = raw
        var = m2 - m1**2
        skew = (m3 - 3 * m1 * m2 + 2 * m1**3) / var**1.5
        kurt = (m4 - 4 * m1 * m3 + 6 * m1**2 * m2 - 3 * m1**4) / var**2 - 3
        assert_allclose(zinegbin.stats(mu, alpha, p, w, moments="mvsk"), [m1, var, skew, kurt], rtol=1e-9)

    def test_moments(self):
        n, p = zinegbin.convert_params(9, 1, 1)
        nb_m1, nb_m2 = nbinom.moment(1, n, p), nbinom.moment(2, n, p)
        zinb_m0 = zinegbin.moment(0, 9, 1, 1, 0)
        zinb_m1 = zinegbin.moment(1, 9, 1, 1, 0)
        zinb_m2 = zinegbin.moment(2, 9, 1, 1, 0)
        assert_allclose(1, zinb_m0, rtol=1e-10)
        assert_allclose(nb_m1, zinb_m1, rtol=1e-10)
        assert_allclose(nb_m2, zinb_m2, rtol=1e-10)

    # Reference values from VGAM::dzinegbin, pzinegbin and qzinegbin with
    # size = mu**(2 - p) / alpha and prob = size / (size + mu)
    def test_reference_nb2(self):
        # mu=3, alpha=0.5, p=2, w=0.2: size=2, prob=0.4
        k = np.arange(7)
        pmf = [0.32800000000000007, 0.15360000000000001, 0.13824,
               0.11059200000000001, 0.082943999999999976, 0.05971968,
               0.041803776000000022]
        cdf = [0.32800000000000001, 0.4816, 0.61984, 0.73043200000000019,
               0.8133760000000001, 0.87309568000000004, 0.91489945600000011]
        assert_allclose(zinegbin.pmf(k, 3, 0.5, 2, 0.2), pmf, rtol=1e-10)
        assert_allclose(zinegbin.cdf(k, 3, 0.5, 2, 0.2), cdf, rtol=1e-10)
        q = [0.1, 0.2, 0.3, 0.5, 0.9, 0.99]
        assert_equal(zinegbin.ppf(q, 3, 0.5, 2, 0.2), [0, 0, 0, 2, 6, 12])

    def test_reference_nb1(self):
        # mu=3, alpha=0.5, p=1, w=0.25: size=6, prob=2/3
        pmf = [0.31584362139917693, 0.13168724279835392, 0.15363511659807955,
               0.13656454808718183, 0.10242341106538638, 0.068282274043590913,
               0.041728056359972232]
        assert_allclose(zinegbin.pmf(np.arange(7), 3, 0.5, 1, 0.25), pmf, rtol=1e-10)

    @pytest.mark.parametrize("w", [0.0, 0.3, 0.999])
    def test_zero_and_nonzero(self, w):
        mu, alpha, p = 3.0, 0.5, 2.0
        n, prob = zinegbin.convert_params(mu, alpha, p)
        assert_allclose(zinegbin.pmf(0, mu, alpha, p, w),
                        w + (1 - w) * nbinom.pmf(0, n, prob), rtol=1e-12)
        k = np.arange(1, 8)
        assert_allclose(zinegbin.pmf(k, mu, alpha, p, w),
                        (1 - w) * nbinom.pmf(k, n, prob), rtol=1e-12)

    def test_w_zero_all_methods(self):
        # a zero inflation of zero is the negative binomial distribution
        mu, alpha, p = 5.0, 0.4, 1.5
        n, prob = zinegbin.convert_params(mu, alpha, p)
        k = np.arange(25)
        assert_allclose(zinegbin.pmf(k, mu, alpha, p, 0), nbinom.pmf(k, n, prob), rtol=1e-12)
        assert_allclose(zinegbin.sf(k, mu, alpha, p, 0), nbinom.sf(k, n, prob), rtol=1e-10)
        q = np.array([0.001, 0.1, 0.5, 0.9, 0.999])
        assert_equal(zinegbin.ppf(q, mu, alpha, p, 0), nbinom.ppf(q, n, prob))
        assert_equal(zinegbin.isf(q, mu, alpha, p, 0), nbinom.isf(q, n, prob))
        assert_allclose(zinegbin.stats(mu, alpha, p, 0, moments="mvsk"),
                        nbinom.stats(n, prob, moments="mvsk"), rtol=1e-6)

    def test_ppf_w_near_one(self):
        w = 1 - 1e-9
        assert_equal(zinegbin.ppf([0.5, 0.9, w], 3.0, 0.5, 2, w), [0, 0, 0])
        n, prob = zinegbin.convert_params(3.0, 0.5, 2)
        # F(k) reaches 1 - 1e-12 / (1 - w) = 0.999
        assert_equal(zinegbin.ppf(1 - 1e-12, 3.0, 0.5, 2, w), nbinom.ppf(0.999, n, prob))

    @pytest.mark.parametrize("w", [0.01, 0.99])
    def test_rvs_scalar(self, w):
        u = np.random.default_rng(12345).uniform()
        rv = zinegbin.rvs(3.0, 0.5, 2, w, random_state=np.random.default_rng(12345))
        n, prob = zinegbin.convert_params(3.0, 0.5, 2)
        assert_equal(rv, 0 if u <= w else nbinom.ppf((u - w) / (1 - w), n, prob))

    def test_rvs_frequencies(self):
        # standard deviation of a frequency from 20000 draws is at most
        # sqrt(0.25 / 20000) = 0.0035; allow five standard deviations
        n = 20000
        rvs = zinegbin.rvs(3.0, 0.5, 2, 0.2, size=n, random_state=np.random.default_rng(7))
        freq = np.bincount(rvs, minlength=15)[:15] / n
        pmf = zinegbin.pmf(np.arange(15), 3.0, 0.5, 2, 0.2)
        assert_allclose(freq, pmf, atol=5 * np.sqrt(0.25 / n))

    def test_var_closed_form(self):
        # variance of the mixture (1 - w) * NB + w * point mass at zero:
        # (1 - w) * (V + mu**2) - ((1 - w) * mu)**2 with V the NB variance
        mu, alpha, p, w = 6.0, 0.4, 1.5, 0.35
        v = mu + alpha * mu**p
        expected = (1 - w) * (v + mu**2) - ((1 - w) * mu) ** 2
        assert_allclose(zinegbin.var(mu, alpha, p, w), expected, rtol=1e-12)
        assert_allclose(zinegbin.mean(mu, alpha, p, w), (1 - w) * mu, rtol=1e-12)


@pytest.mark.parametrize(
    "dist, args",
    [
        (zipoisson, (2.0, 0.3)),
        (zinegbin, (2.0, 0.5, 2, 0.2)),
        (zinegbin, (4.0, 1.0, 1, 0.25)),
    ],
)
def test_zero_inflated_ppf_at_w(dist, args):
    # cdf(0) > w, so ppf(w) is 0. The base distribution's ppf(0) is -1.
    w = args[-1]
    assert_equal(dist.ppf(w, *args), 0)
    assert_equal(dist.ppf([w / 2, w, 0.99], *args)[:2], [0, 0])


# Identities that hold for every count distribution. Each case is
# (distribution, shape arguments, first support point, positions of the
# shape arguments that are varied in the broadcasting test).
count_cases = [
    pytest.param(genpoisson_p, (3.0, 0.3, 1.0), 0, (0, 1), id="genpoisson_p1"),
    pytest.param(genpoisson_p, (3.0, 0.3, 2.0), 0, (0, 1), id="genpoisson_p2"),
    pytest.param(genpoisson_p, (3.0, -0.05, 1.5), 0, (0, 1), id="genpoisson_under"),
    pytest.param(zipoisson, (2.5, 0.0), 0, (0, 1), id="zipoisson_w0"),
    pytest.param(zipoisson, (2.5, 0.3), 0, (0, 1), id="zipoisson"),
    pytest.param(zipoisson, (0.4, 0.9), 0, (0, 1), id="zipoisson_w09"),
    pytest.param(zigenpoisson, (3.0, 0.3, 2.0, 0.2), 0, (0, 1, 3), id="zigenpoisson"),
    pytest.param(zigenpoisson, (2.0, 0.2, 1.0, 0.0), 0, (0, 1, 3), id="zigenpoisson_w0"),
    pytest.param(zinegbin, (3.0, 0.5, 2.0, 0.2), 0, (0, 1, 3), id="zinegbin_nb2"),
    pytest.param(zinegbin, (4.0, 1.0, 1.0, 0.25), 0, (0, 1, 3), id="zinegbin_nb1"),
    pytest.param(zinegbin, (3.0, 0.5, 1.5, 0.0), 0, (0, 1, 3), id="zinegbin_w0"),
    pytest.param(truncatedpoisson, (3.0, 0), 1, (0,), id="truncatedpoisson0"),
    pytest.param(truncatedpoisson, (3.0, 2), 3, (0,), id="truncatedpoisson2"),
    pytest.param(truncatedpoisson, (8.0, 5), 6, (0,), id="truncatedpoisson5"),
    pytest.param(truncatednegbin, (3.0, 0.5, 2.0, 0), 1, (0, 1), id="truncatednegbin0"),
    pytest.param(truncatednegbin, (3.0, 0.4, 1.0, 3), 4, (0, 1), id="truncatednegbin3"),
]
# number of support points summed over, much more than the mass needs
KMAX = 400


@pytest.mark.parametrize("dist, args, a, vary", count_cases)
class TestCountDistributions:
    """Methods of the count distributions against direct summation."""

    def test_pmf_cdf_sf(self, dist, args, a, vary):
        k = np.arange(KMAX)
        pmf = dist.pmf(k, *args)
        assert_allclose(pmf.sum(), 1, rtol=1e-10)
        assert_equal(pmf[:a], 0)
        assert np.all(pmf[a:] >= 0)
        cdf = dist.cdf(k, *args)
        assert_allclose(cdf, np.cumsum(pmf), rtol=1e-10, atol=1e-14)
        assert_allclose(dist.sf(k, *args), 1 - cdf, atol=1e-12)
        # compare logs only where the pmf does not underflow
        pos = pmf > 1e-100
        assert_allclose(dist.logpmf(k, *args)[pos], np.log(pmf[pos]), rtol=1e-10)
        # atol: log of cdf values that differ from 1 by a few rounding errors (1e-16 each)
        assert_allclose(dist.logcdf(k[a:60], *args), np.log(cdf[a:60]), rtol=1e-10, atol=1e-14)
        # outside of the support
        assert_equal(dist.pmf([-1, a - 1, 0.5 + a], *args), 0)
        assert_equal(dist.cdf(a - 1, *args), 0)
        assert_equal(dist.support(*args), (a, np.inf))

    def test_ppf_isf(self, dist, args, a, vary):
        k = np.arange(KMAX)
        cdf = np.cumsum(dist.pmf(k, *args))
        q = np.array([1e-6, 0.01, 0.1, 0.25, 0.5, 0.75, 0.9, 0.99, 1 - 1e-6])
        # smallest k with cdf(k) >= q
        assert_equal(dist.ppf(q, *args), np.searchsorted(cdf, q, side="left"))
        # just below and just above the cdf values of points with a pmf
        # and a survival function of at least 1e-6
        pmf = np.diff(cdf, prepend=0)
        ks = np.flatnonzero((pmf > 1e-6) & (1 - cdf > 1e-6))[:6]
        assert_equal(dist.ppf(cdf[ks] - 1e-8, *args), ks)
        assert_equal(dist.ppf(cdf[ks] + 1e-8, *args), ks + 1)
        # smallest k with sf(k) <= q
        assert_equal(dist.isf(q, *args), np.searchsorted(cdf, 1 - q, side="left"))
        # the ends
        assert_equal(dist.ppf([0, 1], *args), [a - 1, np.inf])
        assert_equal(dist.median(*args), dist.ppf(0.5, *args))
        assert_equal(dist.interval(0.9, *args), dist.ppf([0.05, 0.95], *args))

    def test_moments(self, dist, args, a, vary):
        k = np.arange(KMAX)
        pmf = dist.pmf(k, *args)
        m1 = (k * pmf).sum()
        var = ((k - m1) ** 2 * pmf).sum()
        skew = ((k - m1) ** 3 * pmf).sum() / var**1.5
        kurt = ((k - m1) ** 4 * pmf).sum() / var**2 - 3
        assert_allclose(dist.mean(*args), m1, rtol=1e-8)
        assert_allclose(dist.var(*args), var, rtol=1e-8)
        assert_allclose(dist.std(*args), np.sqrt(var), rtol=1e-8)
        assert_allclose(dist.stats(*args, moments="mvsk"), [m1, var, skew, kurt], rtol=1e-6)
        for n in range(1, 5):
            assert_allclose(dist.moment(n, *args), (k**n * pmf).sum(), rtol=1e-6)
        with np.errstate(divide="ignore", invalid="ignore"):
            entropy = -np.nansum(pmf * np.log(pmf))
        assert_allclose(dist.entropy(*args), entropy, rtol=1e-7)
        # frozen distribution
        frozen = dist(*args)
        assert_allclose(frozen.mean(), m1, rtol=1e-8)
        assert_allclose(frozen.var(), var, rtol=1e-8)
        assert_allclose(frozen.pmf(k[:10]), pmf[:10], rtol=1e-12)

    def test_rvs_is_ppf_of_uniform(self, dist, args, a, vary):
        # rvs generates variates by inverting the cdf at uniform draws
        size = 150
        u = np.random.default_rng(2468).uniform(size=size)
        rvs = dist.rvs(*args, size=size, random_state=np.random.default_rng(2468))
        assert_equal(rvs, dist.ppf(u, *args))
        assert rvs.min() >= a

    def test_broadcast(self, dist, args, a, vary):
        # arrays in the shape arguments broadcast against x
        x = np.arange(a, a + 5)[:, None]
        # scaling keeps the zero inflation weight inside [0, 1]
        scales = np.array([0.4, 0.7, 1.0])
        arr_args = [arg * scales if i in vary else arg for i, arg in enumerate(args)]

        def column(j):
            # scalar shape arguments of column j
            return [arg[j] if i in vary else arg for i, arg in enumerate(arr_args)]

        pmf = dist.pmf(x, *arr_args)
        cdf = dist.cdf(x, *arr_args)
        assert pmf.shape == cdf.shape == (5, 3)
        q = np.array([[0.2], [0.6], [0.95]])
        ppf = dist.ppf(q, *arr_args)
        assert ppf.shape == (3, 3)
        mean = dist.mean(*arr_args)
        var = dist.var(*arr_args)
        assert mean.shape == var.shape == (3,)
        for j in range(3):
            assert_allclose(pmf[:, j], dist.pmf(x[:, 0], *column(j)), rtol=1e-12)
            assert_allclose(cdf[:, j], dist.cdf(x[:, 0], *column(j)), rtol=1e-12)
            assert_equal(ppf[:, j], dist.ppf(q[:, 0], *column(j)))
            assert_allclose(mean[j], dist.mean(*column(j)), rtol=1e-12)
            assert_allclose(var[j], dist.var(*column(j)), rtol=1e-12)

    def test_array_like(self, dist, args, a, vary):
        x = np.arange(a, a + 6)
        expected = dist.pmf(x, *args)
        cdf = dist.cdf(x, *args)
        for convert in (list, tuple, pd.Series):
            assert_allclose(dist.pmf(convert(x), *args), expected, rtol=1e-12)
            assert_allclose(dist.cdf(convert(x), *args), cdf, rtol=1e-12)
        assert_allclose(dist.pmf(x.astype(float), *args), expected, rtol=1e-12)
        # shape arguments as one-element lists and as 1-d arrays
        listed = [[arg] for arg in args]
        assert_allclose(dist.pmf(x[:, None], *listed), expected[:, None], rtol=1e-12)
        series = [pd.Series([arg]) for arg in args]
        assert_allclose(dist.pmf(x[:, None], *[s.to_numpy() for s in series]), expected[:, None], rtol=1e-12)


class CheckDiscretized:

    def convert_params(self, params):
        args = params.tolist()
        args.insert(-1, 0)
        return args

    def test_basic(self):
        d_offset = self.d_offset
        ddistr = self.ddistr
        paramg = self.paramg
        paramd = self.paramd
        shapes = self.shapes
        start_params = self.start_params

        dp = DiscretizedCount(ddistr, d_offset)
        assert dp.shapes == shapes
        xi = np.arange(5)
        p = dp._pmf(xi, *paramd)

        cdf1 = ddistr.cdf(xi, *paramg)
        p1 = np.diff(cdf1)
        assert_allclose(p[: len(p1)], p1, rtol=1e-13)
        cdf = dp._cdf(xi, *paramd)
        assert_allclose(cdf[: len(cdf1) - 1], cdf1[1:], rtol=1e-13)

        # check that scipy dispatch methods work
        p2 = dp.pmf(xi, *paramd)
        assert_allclose(p2, p, rtol=1e-13)
        cdf2 = dp.cdf(xi, *paramd)
        assert_allclose(cdf2, cdf, rtol=1e-13)
        sf = dp.sf(xi, *paramd)
        assert_allclose(sf, 1 - cdf, rtol=1e-13)

        nobs = 2000
        rs = np.random.RandomState(987146)
        # scipy method, so use random_state until they implement SPEC-007
        xx = dp.rvs(*paramd, size=nobs, random_state=rs)
        # check that we go a non-trivial rvs
        assert len(xx) == nobs
        assert xx.var() > 0.001
        mod = DiscretizedModel(xx, distr=dp)
        res = mod.fit(start_params=start_params)
        p = mod.predict(res.params, which="probs")
        args = self.convert_params(res.params)
        p1 = -np.diff(ddistr.sf(np.arange(21), *args))
        assert_allclose(p, p1, rtol=1e-13)

        # using cdf limits precision to computation around 1
        p1 = np.diff(ddistr.cdf(np.arange(21), *args))
        assert_allclose(p, p1, rtol=1e-13, atol=1e-15)
        freq = np.bincount(xx.astype(int))
        # truncate at last observed
        k = len(freq)
        if k > 10:
            # reduce low count bins for heavy tailed distributions
            k = 10
            freq[k - 1] += freq[k:].sum()
            freq = freq[:k]
        p = mod.predict(res.params, which="probs", k_max=k)
        p[k - 1] += 1 - p[:k].sum()
        tchi2 = stats.chisquare(freq, p[:k] * nobs)
        assert tchi2.pvalue > 0.01

        # estimated distribution methods rvs, ppf
        # frozen distribution with estimated parameters
        # Todo results method
        dfr = mod.get_distr(res.params)
        nobs_rvs = 500
        rvs = dfr.rvs(size=nobs_rvs, random_state=rs)
        # TypeError: Cannot cast array data from dtype('int64') to
        # dtype('int32') according to the rule 'safe'.
        # To fix this, change the dtype of rvs to int32 so that it
        # can bepassed to np.bincount
        if PYTHON_IMPL_WASM:
            rvs = rvs.astype(np.int32)
        freq = np.bincount(rvs)
        p = mod.predict(res.params, which="probs", k_max=nobs_rvs)
        k = len(freq)
        p[k - 1] += 1 - p[:k].sum()
        tchi2 = stats.chisquare(freq, p[:k] * nobs_rvs)
        assert tchi2.pvalue > 0.01

        # round trip cdf-ppf
        q = dfr.ppf(dfr.cdf(np.arange(-1, 5) + 1e-6))
        q1 = np.array([-1.0, 1.0, 2.0, 3.0, 4.0, 5.0])
        assert_equal(q, q1)
        p = np.maximum(dfr.cdf(np.arange(-1, 5)) - 1e-6, 0)
        q = dfr.ppf(p)
        q1 = np.arange(-1, 5)
        assert_equal(q, q1)
        q = dfr.ppf(dfr.cdf(np.arange(5)))
        q1 = np.arange(0, 5)
        assert_equal(q, q1)
        q = dfr.isf(1 - dfr.cdf(np.arange(-1, 5) + 1e-6))
        q1 = np.array([-1.0, 1.0, 2.0, 3.0, 4.0, 5.0])
        assert_equal(q, q1)


class TestDiscretizedGamma(CheckDiscretized):

    @classmethod
    def setup_class(cls):
        cls.d_offset = 0
        cls.ddistr = stats.gamma
        cls.paramg = (5, 0, 0.5)  # include constant so we can use args
        cls.paramd = (5, 0.5)
        cls.shapes = "a, s"

        cls.start_params = (1, 0.5)


class TestDiscretizedNoScale:
    # add_scale=False: the scale of the continuous distribution is one and
    # its shape parameters are the parameters of the discrete distribution

    def test_gamma(self):
        dist = DiscretizedCount(stats.gamma, add_scale=False)
        assert dist.shapes == "a"
        k = np.arange(15)
        cdf = stats.gamma.cdf(np.arange(16), 2.5)
        assert_allclose(dist.pmf(k, 2.5), np.diff(cdf), rtol=1e-10)
        assert_allclose(dist.cdf(k, 2.5), cdf[1:], rtol=1e-10)
        assert_allclose(dist.sf(k, 2.5), stats.gamma.sf(k + 1, 2.5), rtol=1e-10)
        q = np.array([0.1, 0.5, 0.9])
        assert_equal(dist.ppf(q, 2.5), np.searchsorted(cdf[1:], q))

    def test_burr12(self):
        # two shape parameters
        dist = DiscretizedCount(stats.burr12, add_scale=False)
        assert dist.shapes == "c, d"
        k = np.arange(15)
        cdf = stats.burr12.cdf(np.arange(16), 2.0, 1.5)
        assert_allclose(dist.pmf(k, 2.0, 1.5), np.diff(cdf), rtol=1e-10)

    def test_model(self):
        y = np.repeat(np.arange(5), [46, 76, 24, 9, 1])
        mod = DiscretizedModel(y, distr=DiscretizedCount(stats.gamma, add_scale=False))
        cdf = stats.gamma.cdf(np.arange(6), 2.5)
        expected = np.log(np.diff(cdf))[y].sum()
        assert_allclose(mod.loglike([2.5]), expected, rtol=1e-10)
        assert mod.df_resid == len(y) - 1


class TestDiscretizedFrozen:
    # A frozen distribution is made with a copy of the distribution that is
    # created from its constructor arguments.

    def test_d_offset(self):
        dist = DiscretizedCount(stats.expon, d_offset=0.5)
        frozen = dist(2.0)
        k = np.arange(10)
        assert_allclose(frozen.pmf(k), dist.pmf(k, 2.0), rtol=1e-12)
        assert_allclose(frozen.cdf(k), dist.cdf(k, 2.0), rtol=1e-12)
        q = np.array([0.1, 0.5, 0.9])
        assert_equal(frozen.ppf(q), np.floor(-2.0 * np.log1p(-q) + 0.5))

    def test_add_scale(self):
        dist = DiscretizedCount(stats.gamma, add_scale=False)
        frozen = dist(2.5)
        k = np.arange(10)
        cdf = stats.gamma.cdf(np.arange(11), 2.5)
        assert_allclose(frozen.pmf(k), np.diff(cdf), rtol=1e-10)
        assert_allclose(frozen.cdf(k), cdf[1:], rtol=1e-10)

    def test_model_get_distr(self):
        y = np.repeat(np.arange(5), [46, 76, 24, 9, 1])
        mod = DiscretizedModel(y, distr=DiscretizedCount(stats.expon, d_offset=0.5))
        frozen = mod.get_distr([1.5])
        # the same distribution as the one that is not frozen
        pmf = mod.predict([1.5], which="probs", k_max=7)
        assert_allclose(frozen.pmf(np.arange(7)), pmf, rtol=1e-12)
        q = np.array([0.1, 0.5, 0.9])
        assert_equal(frozen.ppf(q), np.floor(-1.5 * np.log1p(-q) + 0.5))


class TestDiscretizedExponential(CheckDiscretized):

    @classmethod
    def setup_class(cls):
        cls.d_offset = 0
        cls.ddistr = stats.expon
        cls.paramg = (0, 5)  # include constant so we can use args
        cls.paramd = (5,)
        cls.shapes = "s"

        cls.start_params = 0.5


class TestDiscretizedLomax(CheckDiscretized):

    @classmethod
    def setup_class(cls):
        cls.d_offset = 0
        cls.ddistr = stats.lomax  # instead of pareto to avoid p(y=0) = 0
        cls.paramg = (2, 0, 1.5)  # include constant so we can use args
        cls.paramd = (
            2,
            1.5,
        )
        cls.shapes = "c, s"

        cls.start_params = (0.5, 0.5)


class TestDiscretizedBurr12(CheckDiscretized):

    @classmethod
    def setup_class(cls):
        cls.d_offset = 0
        cls.ddistr = stats.burr12  # should be lomax as special case of burr12
        cls.paramg = (2, 1, 0, 1.5)
        cls.paramd = (2, 1, 1.5)
        cls.shapes = "c, d, s"

        cls.start_params = (0.5, 1, 0.5)


class TestDiscretizedOffset:
    # y = floor(x + d_offset) for a continuous x, so that
    # P(y = k) = F(k + 1 - d_offset) - F(k - d_offset), with F(x) = 0 for x < 0

    @pytest.mark.parametrize("d_offset", [0.25, 0.5, 1.0])
    def test_expon(self, d_offset):
        scale = 2.0
        dist = DiscretizedCount(stats.expon, d_offset=d_offset)
        k = np.arange(80)
        cdf = stats.expon.cdf(k + 1 - d_offset, scale=scale)
        pmf = np.diff(stats.expon.cdf(np.arange(81) - d_offset, scale=scale))
        assert_allclose(pmf.sum(), 1, rtol=1e-12)
        assert_allclose(dist.pmf(k, scale), pmf, rtol=1e-10, atol=1e-16)
        assert_allclose(dist.cdf(k, scale), cdf, rtol=1e-10)
        assert_allclose(dist.sf(k, scale), 1 - cdf, rtol=1e-8, atol=1e-14)
        # for d_offset=1 the pmf at zero is zero
        assert_allclose(dist.logpmf(k[1:30], scale), np.log(pmf[1:30]), rtol=1e-10)
        # the quantile function inverts the cdf, just below and above its values
        ks = np.flatnonzero((pmf > 1e-6) & (1 - cdf > 1e-6))[:8]
        assert_equal(dist.ppf(cdf[ks] - 1e-8, scale), ks)
        assert_equal(dist.ppf(cdf[ks] + 1e-8, scale), ks + 1)
        sf = 1 - cdf
        assert_equal(dist.isf(sf[ks] + 1e-8, scale), ks)
        assert_equal(dist.isf(sf[ks] - 1e-8, scale), ks + 1)
        # moments by summation
        mean = (k * pmf).sum()
        var = ((k - mean) ** 2 * pmf).sum()
        assert_allclose(dist.mean(scale), mean, rtol=1e-8)
        assert_allclose(dist.var(scale), var, rtol=1e-8)

    @pytest.mark.parametrize("d_offset", [0.3, 0.7])
    def test_gamma(self, d_offset):
        args = (2.5, 1.2)
        dist = DiscretizedCount(stats.gamma, d_offset=d_offset)
        k = np.arange(100)
        cdf = stats.gamma.cdf(k + 1 - d_offset, args[0], scale=args[1])
        pmf = np.diff(stats.gamma.cdf(np.arange(101) - d_offset, args[0], scale=args[1]))
        assert_allclose(dist.pmf(k, *args), pmf, rtol=1e-10, atol=1e-16)
        assert_allclose(dist.cdf(k, *args), cdf, rtol=1e-10)
        assert_allclose(np.cumsum(dist.pmf(k, *args)), cdf, rtol=1e-10)

    # rvs warns about ``random_state`` also if it is not passed
    @pytest.mark.filterwarnings(
        "ignore:the 'random_state' keyword is deprecated:FutureWarning"
    )
    @pytest.mark.parametrize("d_offset", [0.25, 0.5])
    def test_rvs_frequencies(self, d_offset):
        # the frequencies of rvs agree with the pmf. The standard deviation
        # of a frequency in 40000 draws is at most sqrt(0.25 / 40000) =
        # 0.0025: allow five standard deviations.
        scale, n = 2.0, 40000
        dist = DiscretizedCount(stats.expon, d_offset=d_offset)
        rvs = dist.rvs(scale, size=n, random_state=np.random.default_rng(321))
        freq = np.bincount(rvs.astype(int), minlength=12)[:12] / n
        assert_allclose(freq, dist.pmf(np.arange(12), scale), atol=5 * np.sqrt(0.25 / n))


class TestDiscretizedGammaEx:
    # strike outbreaks example from Ch... 2012

    @pytest.mark.slow
    def test_all(self):
        # expand frequencies to observations, (no freq_weights yet)
        freq = [46, 76, 24, 9, 1]
        y = np.repeat(np.arange(5), freq)
        # results from article table 7
        res1 = Bunch(
            params=[3.52636, 0.425617],
            llf=-187.469,
            chi2=1.701208,  # chisquare test
            df_model=0,
            p=0.4272,  # p-value for chi2
            aic=378.938,
            probs=[46.48, 73.72, 27.88, 6.5, 1.42],
        )

        dp = DiscretizedCount(stats.gamma)
        mod = DiscretizedModel(y, distr=dp)
        res = mod.fit(start_params=[1, 1])
        nobs = len(y)

        assert_allclose(res.params, res1.params, rtol=1e-5)
        assert_allclose(res.llf, res1.llf, atol=6e-3)
        assert_allclose(res.aic, res1.aic, atol=6e-3)
        assert_equal(res.df_model, res1.df_model)

        probs = mod.predict(res.params, which="probs")
        probs_trunc = probs[: len(res1.probs)]
        probs_trunc[-1] += 1 - probs_trunc.sum()
        assert_allclose(probs_trunc * nobs, res1.probs, atol=6e-2)

        assert_allclose(np.sum(freq), (probs_trunc * nobs).sum(), rtol=1e-10)
        res_chi2 = stats.chisquare(freq, probs_trunc * nobs, ddof=len(res.params))
        # regression test, numbers from running test
        # close but not identical to article
        assert_allclose(res_chi2.statistic, 1.70409356, rtol=1e-7)
        assert_allclose(res_chi2.pvalue, 0.42654100, rtol=1e-7)

        # smoke test for summary
        res.summary()

        rs = np.random.RandomState(987146)
        res_boots = res.bootstrap(rng=rs)
        # only loose check, small default n_rep=100, agreement at around 3%
        assert_allclose(res.params, res_boots[0], rtol=0.05)
        assert_allclose(res.bse, res_boots[1], rtol=0.05)


def test_discretized_gamma_r():
    # maximum likelihood with the pmf of R extraDistr::ddgamma, strike outbreaks
    res1 = RESULTS_R["discrete_gamma"]
    y = np.repeat(np.arange(5), [46, 76, 24, 9, 1])
    mod = DiscretizedModel(y, distr=DiscretizedCount(stats.gamma))
    assert_allclose(mod.loglike(res1["params"]), res1["llf"], rtol=1e-12)
    res = mod.fit(start_params=[1, 1], method="bfgs", gtol=1e-8, disp=False)
    assert_allclose(res.params, res1["params"], rtol=1e-6)
    assert_allclose([res.llf, res.aic], [res1["llf"], res1["aic"]], rtol=1e-10)
    # numerical Hessian in both
    assert_allclose(res.cov_params(), res1["cov"], rtol=1e-5)
    assert_allclose(res.bse, np.sqrt(np.diag(res1["cov"])), rtol=1e-5)


def test_discretized_weibull_r():
    # maximum likelihood with the pmf of R extraDistr::ddweibull. The survival
    # function is q**(y**c) there and exp(-(y / s)**c) here: q = exp(-s**(-c))
    res1 = RESULTS_R["discrete_weibull"]
    y = np.repeat(np.arange(5), [46, 76, 24, 9, 1])
    mod = DiscretizedModel(y, distr=DiscretizedCount(stats.weibull_min))
    res = mod.fit(start_params=[1.5, 1.5], method="bfgs", gtol=1e-8, disp=False)
    c, s = res.params
    q = np.exp(-(s**-c))
    assert_allclose([q, c], res1["params"], rtol=1e-6)
    assert_allclose([res.llf, res.aic], [res1["llf"], res1["aic"]], rtol=1e-10)
    # delta method for (q, c)
    jac = np.array([[q * s**-c * np.log(s), q * c * s ** (-c - 1)], [1, 0]])
    assert_allclose(jac @ res.cov_params() @ jac.T, res1["cov"], rtol=1e-5)


class TestDiscretizedModel:
    # Discretized exponential: with q = exp(-1 / scale) the pmf is the
    # geometric pmf (1 - q) * q**y on 0, 1, ...
    y = np.random.default_rng(3).geometric(1 - np.exp(-1 / 1.5), size=300) - 1

    def test_loglike_predict(self):
        mod = DiscretizedModel(self.y, distr=DiscretizedCount(stats.expon))
        scale = 1.7
        q = np.exp(-1 / scale)
        llf = np.sum(np.log(1 - q) + self.y * np.log(q))
        assert_allclose(mod.loglike([scale]), llf, rtol=1e-12)
        probs = mod.predict([scale], which="probs", k_max=7)
        assert_allclose(probs, (1 - q) * q ** np.arange(7), rtol=1e-12)
        assert mod.predict([scale], which="probs").shape == (20,)
        # frozen distribution
        distr = mod.get_distr([scale])
        assert_allclose(distr.pmf(np.arange(7)), probs, rtol=1e-12)
        assert_allclose(distr.cdf(np.arange(7)), 1 - q ** (np.arange(7) + 1), rtol=1e-12)

    def test_fit_closed_form(self):
        # MLE of the geometric: q = ybar / (1 + ybar), scale = -1 / log(q)
        ybar = self.y.mean()
        scale = 1 / np.log((1 + ybar) / ybar)
        mod = DiscretizedModel(self.y, distr=DiscretizedCount(stats.expon))
        # default start_params, interior optimum, loose optimizer tolerance
        res = mod.fit(disp=False)
        assert_allclose(res.params, [scale], rtol=1e-4)
        q = np.exp(-1 / scale)
        assert_allclose(res.llf, np.sum(np.log(1 - q) + self.y * np.log(q)), rtol=1e-8)
        assert_equal(mod.start_params, [0.5])
        # one parameter, no regressors and no constant
        assert_equal(mod.k_extra, 1)
        assert_equal(mod.df_model, 0)
        assert_equal(mod.df_resid, len(self.y) - 1)
        assert_equal(res.nobs, len(self.y))

    def test_bootstrap_closed_form(self):
        # the models of the replications get the name of the parameter from
        # the fitted model; the parameter stays counted once in df_resid,
        # otherwise the fit of each replication warns
        mod = DiscretizedModel(self.y, distr=DiscretizedCount(stats.expon))
        res = mod.fit(method="bfgs", disp=False)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            boot = res.bootstrap(nrep=3, method="bfgs", rng=5)[2]
        rng = np.random.default_rng(5)
        nobs = len(self.y)
        for row in boot:
            ybar = self.y[rng.integers(nobs, size=nobs)].mean()
            # MLE of the geometric, bfgs stops at a gradient norm of 1e-5
            assert_allclose(row, [1 / np.log((1 + ybar) / ybar)], rtol=1e-4)

    @pytest.mark.parametrize("convert", [list, pd.Series, lambda y: y.astype(np.int32)])
    def test_endog_types(self, convert):
        distr = DiscretizedCount(stats.gamma)
        mod = DiscretizedModel(convert(self.y), distr=distr)
        ref = DiscretizedModel(self.y, distr=distr)
        params = [2.0, 0.8]
        assert_allclose(mod.loglike(params), ref.loglike(params), rtol=1e-12)
        # two parameters
        assert_equal(mod.df_resid, len(self.y) - 2)
        assert_equal(mod.start_params, [0.5, 0.5])

    def test_errors(self):
        distr = DiscretizedCount(stats.expon)
        with pytest.raises(ValueError, match="exog is not supported"):
            DiscretizedModel(self.y, exog=np.ones((len(self.y), 1)), distr=distr)
        mod = DiscretizedModel(self.y, distr=distr)
        with pytest.raises(ValueError, match="exog is not supported"):
            mod.predict([1.0], exog=np.ones((3, 1)), which="probs")
        for which in (None, "mean"):
            with pytest.raises(ValueError, match="which="):
                mod.predict([1.0], which=which)

    @pytest.mark.parametrize(
        "name, add_scale, names",
        [
            ("gamma", True, ["a", "s"]),
            ("gamma", False, ["a"]),
            ("expon", True, ["s"]),
            ("lognorm", True, ["s", "scale"]),
        ],
    )
    def test_param_names(self, name, add_scale, names):
        # The parameters have the names of the shape parameters. They were
        # named par0, par1, ... by the first fit. The scale of lognorm, whose
        # shape parameter is called s, raised SyntaxError
        distr = DiscretizedCount(getattr(stats, name), add_scale=add_scale)
        assert distr.shapes == ", ".join(names)
        mod = DiscretizedModel(self.y, distr=distr)
        assert mod.exog_names == names
        res = mod.fit(disp=False)
        assert mod.exog_names == names
        rows = [str(row[0]).strip() for row in res.summary().tables[1].data[1:]]
        assert rows == names
        # every parameter is counted once, no constant
        k_params = len(names)
        df = [res.df_model, res.df_resid]
        assert_allclose(df, [0, len(self.y) - k_params], rtol=1e-12)
        assert_allclose(res.aic, -2 * res.llf + 2 * k_params, rtol=1e-12)

    def test_no_parameters(self):
        # Without shape parameters and scale the distribution has no
        # parameters, and the model no names
        mod = DiscretizedModel(
            self.y, distr=DiscretizedCount(stats.expon, add_scale=False)
        )
        assert mod.exog_names is None
        q = np.exp(-1)
        llf = np.sum(np.log(1 - q) + self.y * np.log(q))
        assert_allclose(mod.loglike([]), llf, rtol=1e-12)

    def test_lognorm(self):
        # P(k <= X < k + 1) for a lognormal X with shape s and the scale, which
        # is called scale because the shape parameter of lognorm is called s
        distr = DiscretizedCount(stats.lognorm)
        k = np.arange(15)
        cdf = stats.lognorm.cdf(np.arange(16), 0.8, scale=2.0)
        assert_allclose(distr.pmf(k, 0.8, 2.0), np.diff(cdf), rtol=1e-10)
        assert_allclose(distr.pmf(k, s=0.8, scale=2.0), np.diff(cdf), rtol=1e-10)
        assert_allclose(distr(s=0.8, scale=2.0).pmf(k), np.diff(cdf), rtol=1e-10)
        # s is not the first shape parameter of powerlognorm
        distr_c = DiscretizedCount(stats.powerlognorm)
        assert distr_c.shapes == "c, s, scale"
        mod = DiscretizedModel(self.y, distr=distr_c)
        assert mod.exog_names == ["c", "s", "scale"]

        y = np.repeat(np.arange(5), [46, 76, 24, 9, 1])
        res = DiscretizedModel(y, distr=distr).fit(disp=False)
        s, scale = res.params
        cdf = stats.lognorm.cdf(np.arange(6), s, scale=scale)
        assert_allclose(res.llf, np.log(np.diff(cdf))[y].sum(), rtol=1e-12)
        # a hypothesis on the scale, by name
        tt = res.t_test("scale = 1", future_shape=True)
        assert_allclose(tt.effect, scale, rtol=1e-12)
        assert_allclose(tt.sd, res.bse[1], rtol=1e-12)
        assert_allclose(tt.tvalue, (scale - 1) / res.bse[1], rtol=1e-12)


@pytest.mark.singleton_randomstate
@pytest.mark.parametrize(
    "rng",
    [None, 0, np.random.RandomState(0), np.random.default_rng(0)],
    ids=["none", "int", "randomstate", "generator"],
)
def test_discretized_count_rvs_rng_types(rng):
    # GH: _rvs used to forward the raw rng value straight to the
    # underlying SciPy distribution's ``random_state`` kwarg without
    # normalizing it with check_random_state first, so int/array seeds
    # were not handled consistently with the rest of statsmodels.
    #
    # SciPy's public rv_frozen.rvs() only recognizes ``random_state``
    # (it calls the private ``_rvs`` hook that way).
    # For rng=None, SciPy's own dispatcher resolves the value to its
    # process-global singleton RandomState *before* our ``_rvs`` ever
    # sees it, so that specific case is exempted from the
    # no-global-state-mutation check (``singleton_randomstate`` marker)
    # -- this is inherent SciPy behavior, not something check_random_state
    # can intercept from inside ``_rvs``.
    dp = DiscretizedCount(stats.gamma)(3.5, 0.4)
    rvs = dp.rvs(size=50, random_state=rng)
    assert rvs.shape == (50,)
    assert np.all(rvs >= 0)


# without random_state scipy uses its global RandomState
@pytest.mark.singleton_randomstate
def test_discretized_count_rvs_no_warning():
    # rvs used to warn that ``random_state`` is deprecated although scipy
    # only accepts that name and the caller did not pass it
    dp = DiscretizedCount(stats.gamma)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        rvs = dp.rvs(3.5, 0.4, size=5)
        assert rvs.shape == (5,)
        rv = dp(3.5, 0.4).rvs()
        assert rv >= 0
        rvs = dp(3.5, 0.4).rvs(size=(2, 3), random_state=np.random.default_rng(1))
        assert rvs.shape == (2, 3)
    # a scalar variate is the integer part of a gamma variate
    rv = dp.rvs(3.5, 0.4, random_state=np.random.default_rng(5))
    x = stats.gamma.rvs(3.5, scale=0.4, random_state=np.random.default_rng(5))
    assert_equal(rv, np.floor(x))


def test_discretized_count_rvs_reproducible():
    dp = DiscretizedCount(stats.gamma)(3.5, 0.4)
    rvs1 = dp.rvs(size=50, random_state=0)
    rvs2 = dp.rvs(size=50, random_state=0)
    assert_allclose(rvs1, rvs2)


# DiscretizedCount.rvs warns about ``random_state`` even if the caller does
# not pass it, because scipy always calls ``_rvs`` with that keyword. The
# tests below do not test the warning.
ignore_rvs_random_state = pytest.mark.filterwarnings(
    "ignore:the 'random_state' keyword is deprecated:FutureWarning"
)


class TestDiscretizedCountMethods:
    """Methods of DiscretizedCount against the parent's cdf and summation."""

    @pytest.mark.parametrize(
        "parent, args",
        [
            (stats.gamma, (2.5, 1.2)),
            (stats.expon, (2.0,)),
            (stats.lomax, (5.0, 1.5)),
        ],
        ids=["gamma", "expon", "lomax"],
    )
    def test_summation(self, parent, args):
        dist = DiscretizedCount(parent)
        k = np.arange(3000)
        shape, scale = args[:-1], args[-1]
        # the pmf is the difference of the parent's cdf at integer bounds
        cdf_parent = parent.cdf(np.arange(3001), *shape, scale=scale)
        pmf = np.diff(cdf_parent)
        assert_allclose(dist.pmf(k, *args), pmf, rtol=1e-8, atol=1e-15)
        assert_allclose(dist.cdf(k, *args), cdf_parent[1:], rtol=1e-12)
        assert_allclose(dist.sf(k, *args), 1 - cdf_parent[1:], rtol=1e-8, atol=1e-14)
        assert_allclose(dist.logpmf(k[:20], *args), np.log(pmf[:20]), rtol=1e-8)
        assert_allclose(dist.pmf(-1, *args), 0)
        assert_equal(dist.support(*args), (0, np.inf))

        # moments by direct summation (the tail beyond 3000 is negligible
        # for the mean and variance of these cases)
        m1 = (k * pmf).sum()
        var = ((k - m1) ** 2 * pmf).sum()
        assert_allclose(dist.mean(*args), m1, rtol=1e-6)
        assert_allclose(dist.var(*args), var, rtol=1e-5)
        assert_allclose(dist.moment(2, *args), (k**2 * pmf).sum(), rtol=1e-5)
        with np.errstate(divide="ignore", invalid="ignore"):
            entropy = -np.nansum(pmf * np.log(pmf))
        assert_allclose(dist.entropy(*args), entropy, rtol=1e-6)

        # quantiles: smallest k with cdf(k) >= q, and smallest k with sf(k) <= q
        q = np.array([1e-6, 0.01, 0.1, 0.5, 0.9, 0.99, 1 - 1e-6])
        cdf = cdf_parent[1:]
        assert_equal(dist.ppf(q, *args), np.searchsorted(cdf, q, side="left"))
        assert_equal(dist.isf(q, *args), np.searchsorted(cdf, 1 - q, side="left"))
        assert_equal(dist.ppf([0, 1], *args), [-1, np.inf])
        assert_equal(dist.isf([0, 1], *args), [np.inf, -1])

    def test_broadcast_array_like(self):
        dist = DiscretizedCount(stats.gamma)
        scale = np.array([0.5, 1.0, 2.0])
        k = np.arange(4)[:, None]
        pmf = dist.pmf(k, 2.0, scale)
        assert pmf.shape == (4, 3)
        # pmf(k) = F(k + 1) - F(k) with the gamma cdf F
        expected = stats.gamma.cdf(k + 1, 2.0, scale=scale) - stats.gamma.cdf(k, 2.0, scale=scale)
        assert_allclose(pmf, expected, rtol=1e-12)
        assert_allclose(dist.pmf([0, 1, 2, 3], 2.0, 1.0), pmf[:, 1], rtol=1e-12)
        assert_allclose(dist.pmf(pd.Series([0, 1, 2, 3]), 2.0, 1.0), pmf[:, 1], rtol=1e-12)
        ppf = dist.ppf([[0.2], [0.8]], 2.0, scale)
        assert ppf.shape == (2, 3)
        assert_equal(ppf[:, 1], dist.ppf([0.2, 0.8], 2.0, 1.0))

    def test_stats_frozen(self):
        dist = DiscretizedCount(stats.gamma)
        frozen = dist(2.5, 1.2)
        k = np.arange(3000)
        pmf = dist.pmf(k, 2.5, 1.2)
        m1 = (k * pmf).sum()
        var = ((k - m1) ** 2 * pmf).sum()
        skew = ((k - m1) ** 3 * pmf).sum() / var**1.5
        kurt = ((k - m1) ** 4 * pmf).sum() / var**2 - 3
        assert_allclose(frozen.stats(moments="mvsk"), [m1, var, skew, kurt], rtol=1e-5)
        assert_allclose(frozen.median(), np.searchsorted(np.cumsum(pmf), 0.5))

    def test_add_scale_false(self):
        # without a scale parameter the exponential has scale 1 and the
        # discretized distribution is geometric on 0, 1, ...
        dist = DiscretizedCount(stats.expon, add_scale=False)
        assert dist.shapes is None
        k = np.arange(10)
        q = np.exp(-1.0)
        assert_allclose(dist.pmf(k), (1 - q) * q**k, rtol=1e-12)
        assert_allclose(dist.cdf(k), 1 - q ** (k + 1), rtol=1e-12)
        assert_allclose(dist.sf(k), q ** (k + 1), rtol=1e-12)
        # smallest k with k + 1 >= -log(1 - p)
        assert_equal(dist.ppf([0.3, 0.9]), [0, 2])
        assert_equal(dist.isf([0.7, 0.1]), [0, 2])

    @pytest.mark.parametrize("d_offset", [0.25, 0.5])
    def test_ppf_isf_d_offset(self, d_offset):
        # y = floor(x + d_offset) for the exponential x with scale 2
        scale = 2.0
        dist = DiscretizedCount(stats.expon, d_offset=d_offset)
        p = np.array([0.05, 0.3, 0.6, 0.8, 0.95])
        assert_equal(dist.ppf(p, scale), np.floor(-scale * np.log1p(-p) + d_offset))
        assert_equal(dist.isf(p, scale), np.floor(-scale * np.log(p) + d_offset))

    @ignore_rvs_random_state
    @pytest.mark.parametrize("d_offset", [0.0, 0.25, 0.5])
    def test_rvs_d_offset(self, d_offset):
        # y = floor(x + d_offset) with x exponential with scale 2:
        # P(y = k) = F(k + 1 - d_offset) - F(k - d_offset) with F(x) = 0 for x < 0.
        # Frequencies of 40000 draws have a standard deviation of at most
        # sqrt(0.25 / 40000) = 0.0025, allow 5 standard deviations.
        scale, n = 2.0, 40000
        dist = DiscretizedCount(stats.expon, d_offset=d_offset)
        rvs = dist.rvs(scale, size=n, random_state=np.random.default_rng(321))
        freq = np.bincount(rvs.astype(int), minlength=12)[:12] / n
        # the exponential cdf is zero for negative arguments
        pmf = np.diff(stats.expon.cdf(np.arange(13) - d_offset, scale=scale))
        assert_allclose(freq, pmf, atol=5 * np.sqrt(0.25 / n))

    @ignore_rvs_random_state
    def test_rvs_shape_scalar(self):
        dist = DiscretizedCount(stats.gamma)
        rng = np.random.default_rng(5)
        assert dist.rvs(2.0, 1.5, size=(3, 4), random_state=rng).shape == (3, 4)
        # a scalar variate is the integer part of a gamma variate
        rv = dist(2.0, 1.5).rvs(random_state=np.random.default_rng(5))
        x = stats.gamma.rvs(2.0, scale=1.5, random_state=np.random.default_rng(5))
        assert_equal(rv, np.floor(x))


class TestGeometric:

    def test_all(self):
        p_geom = 0.6
        scale_dexpon = -1 / np.log(1 - p_geom)
        dgeo = stats.geom(p_geom, loc=-1)
        dpg = DiscretizedCount(stats.expon)(scale_dexpon)

        xi = np.arange(6)
        pmf1 = dgeo.pmf(xi)
        pmf = dpg.pmf(xi)
        assert_allclose(pmf, pmf1, rtol=1e-10)
        cdf1 = dgeo.cdf(xi)
        cdf = dpg.cdf(xi)
        assert_allclose(cdf, cdf1, rtol=1e-10)
        sf1 = dgeo.sf(xi)
        sf = dpg.sf(xi)
        assert_allclose(sf, sf1, rtol=1e-10)

        ppf1 = dgeo.ppf(cdf1)
        ppf = dpg.ppf(cdf1)
        assert_equal(ppf, ppf1)
        ppf1 = dgeo.ppf(cdf1 - 1e-8)
        ppf = dpg.ppf(cdf1 - 1e-8)
        assert_equal(ppf, ppf1)
        ppf1 = dgeo.ppf(cdf1 + 1e-8)
        ppf = dpg.ppf(cdf1 + 1e-8)
        assert_equal(ppf, ppf1)
        ppf1 = dgeo.ppf(0)  # incorrect in scipy < 1.5.0
        ppf = dpg.ppf(0)
        assert_equal(ppf, -1)

        # isf
        isf1 = dgeo.isf(sf1)
        isf = dpg.isf(sf1)
        assert_equal(isf, isf1)
        isf1 = dgeo.isf(sf1 - 1e-8)
        isf = dpg.isf(sf1 - 1e-8)
        assert_equal(isf, isf1)
        isf1 = dgeo.isf(sf1 + 1e-8)
        isf = dpg.isf(sf1 + 1e-8)
        assert_equal(isf, isf1)
        isf1 = dgeo.isf(0)
        isf = dpg.isf(0)
        assert_equal(isf, isf1)  # inf
        isf1 = dgeo.isf(1)  # currently incorrect in scipy
        isf = dpg.isf(1)
        assert_equal(isf, -1)


class TestTruncationArgument:
    """The truncation point of truncatedpoisson and truncatednegbin"""

    def test_minus_one_poisson(self):
        # truncation=-1 is allowed by the argument check and does not truncate
        k = np.arange(12)
        mu = 3.5
        assert_allclose(truncatedpoisson.pmf(k, mu, -1), poisson.pmf(k, mu), rtol=1e-12)
        assert_allclose(truncatedpoisson.logpmf(k, mu, -1), poisson.logpmf(k, mu), rtol=1e-12)
        assert_allclose(truncatedpoisson.cdf(k, mu, -1), poisson.cdf(k, mu), rtol=1e-12)
        assert_equal(truncatedpoisson.ppf([0.1, 0.5, 0.9], mu, -1), poisson.ppf([0.1, 0.5, 0.9], mu))
        assert_allclose(truncatedpoisson.mean(mu, -1), mu, rtol=1e-8)
        assert_equal(truncatedpoisson.support(mu, -1), (0, np.inf))

    def test_minus_one_negbin(self):
        k = np.arange(20)
        mu, alpha, p = 3.5, 0.4, 2.0
        n, prob = truncatednegbin.convert_params(mu, alpha, p)
        assert_allclose(truncatednegbin.pmf(k, mu, alpha, p, -1), nbinom.pmf(k, n, prob), rtol=1e-12)
        assert_allclose(truncatednegbin.cdf(k, mu, alpha, p, -1), nbinom.cdf(k, n, prob), rtol=1e-12)
        assert_equal(truncatednegbin.ppf([0.1, 0.5, 0.9], mu, alpha, p, -1), nbinom.ppf([0.1, 0.5, 0.9], n, prob))

    @pytest.mark.parametrize("trunc", [-1, 0, 2])
    def test_negbin_poisson_limit(self, trunc):
        # alpha = 0 is the truncated Poisson distribution, the pmf was nan
        k = np.arange(12)
        args = (3.5, 0, 2.0, trunc)
        expected = truncatedpoisson.pmf(k, 3.5, trunc)
        assert_allclose(truncatednegbin.pmf(k, *args), expected, rtol=1e-12)
        assert_allclose(truncatednegbin.cdf(k, *args), np.cumsum(expected), rtol=1e-12)
        # alpha can be an array, only the first value was returned
        pmf = truncatednegbin.pmf(5, 3.5, np.array([0, 0.4]), 2.0, trunc)
        desired = [expected[5], truncatednegbin.pmf(5, 3.5, 0.4, 2.0, trunc)]
        assert_allclose(pmf, desired, rtol=1e-12)

    def test_array_poisson(self):
        # each element is normalised with its own truncation point
        mu = np.array([3.0, 3.0, 4.5, 2.0])
        trunc = np.array([0, 2, 4, 1])
        x = 6
        expected = poisson.pmf(x, mu) / poisson.sf(trunc, mu)
        assert_allclose(truncatedpoisson.pmf(x, mu, trunc), expected, rtol=1e-12)
        assert_allclose(truncatedpoisson.logpmf(x, mu, trunc), np.log(expected), rtol=1e-12)
        # x below or at the truncation point has zero probability
        assert_equal(truncatedpoisson.pmf(np.array([0, 2, 4, 1]), mu, trunc), 0)

    def test_array_negbin(self):
        mu, alpha, p = 3.5, 0.4, 2.0
        trunc = np.array([0, 2, 4, 6])
        n, prob = truncatednegbin.convert_params(mu, alpha, p)
        expected = nbinom.pmf(7, n, prob) / nbinom.sf(trunc, n, prob)
        assert_allclose(truncatednegbin.pmf(7, mu, alpha, p, trunc), expected, rtol=1e-12)
        assert_allclose(truncatednegbin.logpmf(7, mu, alpha, p, trunc), np.log(expected), rtol=1e-12)


class TestTruncatedNBP:
    """
    Test Truncated Poisson distribution
    """

    # Reference values for mu=3, alpha=0.5, p=2 (size 2) from
    # VGAM::dgaitdnbinom, pgaitdnbinom and qgaitdnbinom with truncate=0:2
    # (also called with truncate=0), for q = [0.01, 0.3, 0.5, 0.9, 0.99].
    def test_reference(self):
        k = np.arange(9)
        pmf = [0, 0, 0, 0.29090909090909095, 0.21818181818181814,
               0.15709090909090911, 0.10996363636363643,
               0.075403636363636256, 0.050897454545454614]
        cdf = [0, 0, 0, 0.29090909090909101, 0.50909090909090915,
               0.66618181818181821, 0.77614545454545458,
               0.85154909090909092, 0.90244654545454539]
        assert_allclose(truncatednegbin.pmf(k, 3, 0.5, 2, 2), pmf, rtol=1e-10)
        assert_allclose(truncatednegbin.cdf(k, 3, 0.5, 2, 2), cdf, rtol=1e-10)
        q = [0.01, 0.3, 0.5, 0.9, 0.99]
        assert_equal(truncatednegbin.ppf(q, 3, 0.5, 2, 2), [3, 4, 4, 8, 14])

        pmf0 = [0, 0.22857142857142859, 0.20571428571428574,
                0.16457142857142859, 0.12342857142857139, 0.08886857142857145,
                0.062208000000000034, 0.04265691428571422,
                0.028793417142857183]
        assert_allclose(truncatednegbin.pmf(k, 3, 0.5, 2, 0), pmf0, rtol=1e-10)

    @pytest.mark.parametrize("trunc", [0, 3])
    @pytest.mark.parametrize("p", [1.0, 2.0])
    def test_cdf_sf_ppf_parent(self, trunc, p):
        mu, alpha = 3.0, 0.4
        n, prob = truncatednegbin.convert_params(mu, alpha, p)
        k = np.arange(0, 30)
        norm = nbinom.sf(trunc, n, prob)
        cdf = np.where(k > trunc, (nbinom.cdf(k, n, prob) - nbinom.cdf(trunc, n, prob)) / norm, 0)
        assert_allclose(truncatednegbin.cdf(k, mu, alpha, p, trunc), cdf, atol=1e-14)
        assert_allclose(truncatednegbin.sf(k, mu, alpha, p, trunc), 1 - cdf, atol=1e-14)
        q = np.array([0.01, 0.2, 0.5, 0.8, 0.99])
        ppf = nbinom.ppf(nbinom.cdf(trunc, n, prob) + q * norm, n, prob)
        assert_equal(truncatednegbin.ppf(q, mu, alpha, p, trunc), ppf)
        assert_equal(truncatednegbin.support(mu, alpha, p, trunc), (trunc + 1, np.inf))

    def test_mean_var(self):
        mu, alpha, p, trunc = 4.0, 0.3, 2.0, 2
        n, prob = truncatednegbin.convert_params(mu, alpha, p)
        k = np.arange(trunc + 1, 400)
        pmf = nbinom.pmf(k, n, prob) / nbinom.sf(trunc, n, prob)
        mean = (k * pmf).sum()
        var = ((k - mean) ** 2 * pmf).sum()
        assert_allclose(truncatednegbin.mean(mu, alpha, p, trunc), mean, rtol=1e-8)
        assert_allclose(truncatednegbin.var(mu, alpha, p, trunc), var, rtol=1e-8)

    def test_pmf_zero(self):
        n, p = truncatednegbin.convert_params(5, 0.1, 2)
        nb_pmf = nbinom.pmf(1, n, p) / nbinom.sf(0, n, p)
        tnb_pmf = truncatednegbin.pmf(1, 5, 0.1, 2, 0)
        assert_allclose(nb_pmf, tnb_pmf, rtol=1e-5)

    def test_logpmf_zero(self):
        n, p = truncatednegbin.convert_params(5, 1, 2)
        nb_logpmf = nbinom.logpmf(1, n, p) - np.log(nbinom.sf(0, n, p))
        tnb_logpmf = truncatednegbin.logpmf(1, 5, 1, 2, 0)
        assert_allclose(nb_logpmf, tnb_logpmf, rtol=1e-2, atol=1e-2)

    def test_pmf(self):
        n, p = truncatednegbin.convert_params(2, 0.5, 2)
        nb_logpmf = nbinom.pmf(6, n, p) / nbinom.sf(5, n, p)
        tnb_pmf = truncatednegbin.pmf(6, 2, 0.5, 2, 5)
        assert_allclose(nb_logpmf, tnb_pmf, rtol=1e-7)

        tnb_pmf = truncatednegbin.pmf(5, 2, 0.5, 2, 5)
        assert_equal(tnb_pmf, 0)

    def test_logpmf(self):
        n, p = truncatednegbin.convert_params(5, 0.1, 2)
        nb_logpmf = nbinom.logpmf(6, n, p) - np.log(nbinom.sf(5, n, p))
        tnb_logpmf = truncatednegbin.logpmf(6, 5, 0.1, 2, 5)

        assert_allclose(nb_logpmf, tnb_logpmf, rtol=1e-7)

        tnb_logpmf = truncatednegbin.logpmf(5, 5, 0.1, 2, 5)
        assert np.isneginf(tnb_logpmf)


@pytest.mark.parametrize("p", [1, 1.5, 2])
@pytest.mark.parametrize("truncation", [-1, 0, 2])
def test_truncatednegbin_small_alpha(p, truncation):
    # prob = size / (size + mu) rounds to 1 for small alpha. The pmf had errors
    # of 1e-3 at alpha=1e-12 and was nan at alpha=1e-16
    x = np.arange(truncation + 1, truncation + 12)
    mu = np.array([1e-3, 0.5, 3.0, 20.0])[:, None]
    limit = truncatedpoisson.pmf(x, mu, truncation)
    for alpha in [1e-9, 1e-12, 1e-16, 1e-25]:
        pmf = truncatednegbin.pmf(x, mu, alpha, p, truncation)
        # the difference from the Poisson distribution is of order
        # alpha * x**2 / mu
        assert_allclose(pmf, limit, rtol=max(2e5 * alpha, 1e-11))
    total = truncatednegbin.pmf(np.arange(100), mu, 1e-13, p, truncation).sum(1)
    assert_allclose(total, 1, rtol=1e-11)


@pytest.mark.parametrize("p", [1, 2])
@pytest.mark.parametrize("truncation", [0, 1])
def test_truncatednegbin_small_alpha_product(p, truncation):
    # pmf from its definition with a product instead of the gamma function
    mu = 2.5
    for alpha in [1e-1, 1e-2, 1e-3, 1e-5, 1e-7]:
        size = mu ** (2 - p) / alpha
        x = np.arange(15)
        log_ratio = [np.log1p(np.arange(k) / size).sum() for k in x]
        logpmf = log_ratio + x * np.log(mu) - gammaln(x + 1)
        logpmf -= (size + x) * np.log1p(mu / size)
        pmf = np.exp(logpmf)
        expected = pmf[truncation + 1 :] / (1 - pmf[: truncation + 1].sum())
        result = truncatednegbin.pmf(x[truncation + 1 :], mu, alpha, p, truncation)
        assert_allclose(result, expected, rtol=1e-9)
