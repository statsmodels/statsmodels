from statsmodels.compat.python import PYTHON_IMPL_WASM

import numpy as np
from numpy.testing import assert_allclose, assert_equal
import pytest
from scipy import stats
from scipy.special import poch, stirling2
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
        with pytest.warns(FutureWarning):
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
        with pytest.warns(FutureWarning):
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
    # (it calls the private ``_rvs`` hook that way), so exercising this
    # through the public API always goes through the deprecated name.
    # For rng=None, SciPy's own dispatcher resolves the value to its
    # process-global singleton RandomState *before* our ``_rvs`` ever
    # sees it, so that specific case is exempted from the
    # no-global-state-mutation check (``singleton_randomstate`` marker)
    # -- this is inherent SciPy behavior, not something check_random_state
    # can intercept from inside ``_rvs``.
    dp = DiscretizedCount(stats.gamma)(3.5, 0.4)
    with pytest.warns(FutureWarning, match="random_state"):
        rvs = dp.rvs(size=50, random_state=rng)
    assert rvs.shape == (50,)
    assert np.all(rvs >= 0)


def test_discretized_count_rvs_reproducible():
    dp = DiscretizedCount(stats.gamma)(3.5, 0.4)
    with pytest.warns(FutureWarning, match="random_state"):
        rvs1 = dp.rvs(size=50, random_state=0)
    with pytest.warns(FutureWarning, match="random_state"):
        rvs2 = dp.rvs(size=50, random_state=0)
    assert_allclose(rvs1, rvs2)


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


class TestTruncatedNBP:
    """
    Test Truncated Poisson distribution
    """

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
