# Copyright (c) 2013 Ana Martinez Pardo <anamartinezpardo@gmail.com>
# License: BSD-3 [see LICENSE.txt]

import numpy as np
import numpy.testing as npt
import pandas as pd
import pytest
from scipy import integrate, special, stats

from statsmodels.distributions.mixture_rvs import (
    MixtureDistribution,
    mixture_rvs,
    mv_mixture_rvs,
)


class _RngOnly:
    # multivariate normal component whose rvs takes only the keyword rng
    def __init__(self, mean, cov):
        self._frozen = stats.multivariate_normal(mean, cov)

    def rvs(self, size, rng):
        return self._frozen.rvs(size=size, random_state=rng)


class _RandomStateOnly:
    # multivariate normal component whose rvs takes only random_state
    def __init__(self, mean, cov):
        self._frozen = stats.multivariate_normal(mean, cov)

    def rvs(self, size, random_state):
        return self._frozen.rvs(size=size, random_state=random_state)


def _mixture_mean_cov(prob, means, covs):
    # The mean of a mixture is the weighted mean of the component means, the
    # covariance is the weighted component covariances plus the covariance of
    # the component means.
    prob = np.asarray(prob)
    means = np.asarray(means, dtype=float)
    mean = prob @ means
    cov = sum(
        p * (np.asarray(c) + np.outer(m - mean, m - mean))
        for p, m, c in zip(prob, means, covs, strict=True)
    )
    return mean, cov


class TestMixtureDistributions:

    def test_mixture_rvs_random(self):
        # Test only medium small sample at 1 decimal
        rs = np.random.RandomState(0)
        mix = MixtureDistribution()
        res = mix.rvs(
            [0.75, 0.25],
            1000,
            dist=[stats.norm, stats.norm],
            kwargs=(
                dict(loc=-1, scale=0.5, random_state=rs),
                dict(loc=1, scale=0.5, random_state=rs),
            ),
            rng=rs,
        )
        npt.assert_almost_equal(
            np.array([res.std(), res.mean(), res.var()]),
            np.array([1, -0.5, 1]),
            decimal=1,
        )

    def test_mv_mixture_rvs_random(self):
        cov3 = np.array([[1.00, 0.5, 0.75], [0.50, 1.5, 0.60], [0.75, 0.6, 2.00]])
        mu = np.array([-1, 0.0, 2.0])
        mu2 = np.array([4, 2.0, 2.0])
        mvn3 = stats.multivariate_normal(mu, cov3)
        mvn32 = stats.multivariate_normal(mu2, cov3 / 2.0)
        rs = np.random.RandomState(0)
        res = mv_mixture_rvs([0.4, 0.6], 5000, [mvn3, mvn32], 3, rng=rs)
        npt.assert_almost_equal(
            np.array([res.std(), res.mean(), res.var()]),
            np.array([1.874, 1.733, 3.512]),
            decimal=1,
        )

    def test_mixture_pdf(self):
        mix = MixtureDistribution()
        grid = np.linspace(-4, 4, 10)
        res = mix.pdf(
            grid,
            [1 / 3.0, 2 / 3.0],
            dist=[stats.norm, stats.norm],
            kwargs=(dict(loc=-1, scale=0.25), dict(loc=1, scale=0.75)),
        )
        npt.assert_almost_equal(
            res,
            np.array(
                [
                    7.92080017e-11,
                    1.05977272e-07,
                    3.82368500e-05,
                    2.21485447e-01,
                    1.00534607e-01,
                    2.69531536e-01,
                    3.21265627e-01,
                    9.39899015e-02,
                    6.74932493e-03,
                    1.18960201e-04,
                ]
            ),
        )

    def test_mixture_cdf(self):
        mix = MixtureDistribution()
        grid = np.linspace(-4, 4, 10)
        res = mix.cdf(
            grid,
            [1 / 3.0, 2 / 3.0],
            dist=[stats.norm, stats.norm],
            kwargs=(dict(loc=-1, scale=0.25), dict(loc=1, scale=0.75)),
        )
        npt.assert_almost_equal(
            res,
            np.array(
                [
                    8.72261646e-12,
                    1.40592960e-08,
                    5.95819161e-06,
                    3.10250226e-02,
                    3.46993159e-01,
                    4.86283549e-01,
                    7.81092904e-01,
                    9.65606734e-01,
                    9.98373155e-01,
                    9.99978886e-01,
                ]
            ),
        )

    @pytest.mark.parametrize("prob_type", [list, tuple, np.asarray])
    @pytest.mark.parametrize("kwargs_type", [tuple, list])
    def test_mixture_normal_closed_form(self, prob_type, kwargs_type):
        prob = [0.2, 0.5, 0.3]
        loc = [-2.0, 0.5, 3.0]
        scale = [0.5, 1.5, 1.0]
        pars = zip(loc, scale, strict=True)
        kwargs = kwargs_type(dict(loc=m, scale=s) for m, s in pars)
        x = np.linspace(-6, 8, 29)
        mix = MixtureDistribution()
        dist = [stats.norm] * 3

        pdf = sum(
            p / (s * np.sqrt(2 * np.pi)) * np.exp(-0.5 * ((x - m) / s) ** 2)
            for p, m, s in zip(prob, loc, scale, strict=True)
        )
        cdf = sum(
            p * special.ndtr((x - m) / s)
            for p, m, s in zip(prob, loc, scale, strict=True)
        )
        npt.assert_allclose(mix.pdf(x, prob_type(prob), dist, kwargs), pdf, rtol=1e-12)
        npt.assert_allclose(mix.cdf(x, prob_type(prob), dist, kwargs), cdf, rtol=1e-12)

    @pytest.mark.parametrize("method", ["pdf", "cdf"])
    @pytest.mark.parametrize(
        "make_x",
        [list, pd.Series, lambda x: x[:, None], lambda x: x[0], lambda x: x[:2]],
        ids=["list", "series", "column", "scalar", "pair"],
    )
    def test_mixture_x_inputs(self, method, make_x):
        # list, Series and (n, 1) column inputs of x, and scalars
        prob = [0.25, 0.75]
        kwargs = (dict(loc=-1, scale=0.5), dict(loc=1, scale=2.0))
        x = np.array([-1.5, 0.0, 0.7, 2.0])
        mix = MixtureDistribution()
        func = getattr(mix, method)
        ref = getattr(stats.norm, method)
        res = func(make_x(x), prob, [stats.norm, stats.norm], kwargs)
        x_in = np.asarray(make_x(x), dtype=float)
        expected = 0.25 * ref(x_in, -1, 0.5) + 0.75 * ref(x_in, 1, 2.0)
        assert np.shape(res) == np.shape(x_in)
        npt.assert_allclose(res, expected, rtol=1e-12)

    @pytest.mark.parametrize("method", ["pdf", "cdf"])
    def test_mixture_default_kwargs(self, method):
        # without kwargs every component has loc=0 and scale=1
        prob = [0.5, 0.3, 0.2]
        x = np.linspace(-3, 3, 13)
        func = getattr(MixtureDistribution(), method)
        dist = [stats.norm, stats.logistic, stats.laplace]
        res = func(x, prob, dist)
        expected = sum(
            p * getattr(d, method)(x) for p, d in zip(prob, dist, strict=True)
        )
        npt.assert_allclose(res, expected, rtol=1e-12)

    @pytest.mark.parametrize("method", ["pdf", "cdf"])
    def test_mixture_shape_args(self, method):
        # components with shape arguments, args in kwargs
        prob = [0.3, 0.5, 0.2]
        x = np.linspace(-2, 6, 17)
        kwargs = (
            dict(loc=0.5, scale=2.0),
            dict(args=(5,), loc=1.0, scale=2.0),
            dict(args=(2.5,), loc=-1.0, scale=0.7),
        )
        func = getattr(MixtureDistribution(), method)
        res = func(x, prob, [stats.norm, stats.t, stats.gamma], kwargs)
        # the same with the parameters as the scipy functions take them
        ref = [
            getattr(stats.norm, method)(x, 0.5, 2.0),
            getattr(stats.t, method)(x, 5, 1.0, 2.0),
            getattr(stats.gamma, method)(x, 2.5, -1.0, 0.7),
        ]
        expected = sum(p * r for p, r in zip(prob, ref, strict=True))
        npt.assert_allclose(res, expected, rtol=1e-12)

    def test_mixture_cdf_integrates_pdf(self):
        prob = [0.4, 0.6]
        dist = [stats.norm, stats.t]
        kwargs = (dict(loc=-1, scale=0.5), dict(args=(6,), loc=1, scale=1.5))
        mix = MixtureDistribution()
        # the mass in an interval, and in the whole line
        for low, high in [(-2.0, 0.5), (0.0, 3.0), (-np.inf, 1.0), (-np.inf, np.inf)]:
            mass = integrate.quad(mix.pdf, low, high, args=(prob, dist, kwargs))[0]
            cdf_low = 0.0 if low == -np.inf else mix.cdf(low, prob, dist, kwargs)
            cdf_high = 1.0 if high == np.inf else mix.cdf(high, prob, dist, kwargs)
            npt.assert_allclose(mass, cdf_high - cdf_low, rtol=1e-7)

    @pytest.mark.parametrize(
        "call",
        [
            lambda prob, dist: MixtureDistribution().pdf(0.0, prob, dist),
            lambda prob, dist: MixtureDistribution().cdf(0.0, prob, dist),
            lambda prob, dist: MixtureDistribution().rvs(prob, 5, dist, rng=1),
            lambda prob, dist: mixture_rvs(prob, 5, dist, rng=1),
            lambda prob, dist: mv_mixture_rvs(prob, 5, dist, 2, rng=1),
        ],
        ids=["pdf", "cdf", "rvs", "mixture_rvs", "mv_mixture_rvs"],
    )
    def test_prob_validation(self, call):
        dist = [stats.norm, stats.norm]
        with pytest.raises(ValueError, match="as many probabilities as"):
            call([0.5, 0.25, 0.25], dist)
        with pytest.raises(ValueError, match="does not sum to 1"):
            call([0.5, 0.6], dist)

    @pytest.mark.parametrize("kwargs_type", [None, tuple, list])
    def test_mixture_rvs_moments(self, kwargs_type):
        # Mean and variance of 20000 draws. Without kwargs, both components
        # are standard normal: the sample mean has sd 0.007 and the sample
        # variance 0.010. With kwargs the mixture has variance 6.55 and
        # kurtosis 1.6: the sd of the sample mean and variance are 0.018
        # and 0.036. The tolerances are 5 sd.
        prob = [0.4, 0.6]
        if kwargs_type is None:
            kwargs = None
            mean, var = 0.0, 1.0
            atol_mean, atol_var = 0.035, 0.05
        else:
            kwargs = kwargs_type(
                [dict(loc=-3, scale=1), dict(loc=2, scale=0.5)]
            )
            mean = 0.4 * -3 + 0.6 * 2
            var = 0.4 * (1 + 3**2) + 0.6 * (0.25 + 2**2) - mean**2
            atol_mean, atol_var = 0.09, 0.18
        rng = np.random.default_rng(9876)
        nobs = 20000
        res = mixture_rvs(prob, nobs, [stats.norm, stats.norm], kwargs, rng=rng)
        assert res.shape == (nobs,)
        npt.assert_allclose(res.mean(), mean, atol=atol_mean)
        npt.assert_allclose(res.var(), var, atol=atol_var)

    @pytest.mark.parametrize("prob_type", [list, np.asarray])
    def test_mixture_rvs_components(self, prob_type):
        # Components with disjoint supports: uniform on [0, 1] and on
        # [10, 12]. The share of each component is binomial, with standard
        # deviation sqrt(0.3 * 0.7 / nobs) = 0.0032; tolerance 5 sd.
        nobs = 20000
        rng = np.random.default_rng(2468)
        kwargs = (dict(loc=0, scale=1), dict(loc=10, scale=2))
        res = mixture_rvs(
            prob_type([0.3, 0.7]), nobs, [stats.uniform] * 2, kwargs, rng=rng
        )
        low = res < 5
        npt.assert_allclose(low.mean(), 0.3, atol=0.016)
        assert res[low].min() >= 0
        assert res[low].max() <= 1
        assert res[~low].min() >= 10
        assert res[~low].max() <= 12
        # means of uniform variables, sd sqrt(1/12/n_comp) and sqrt(4/12/n_comp)
        npt.assert_allclose(res[low].mean(), 0.5, atol=5 * np.sqrt(1 / 12 / low.sum()))
        npt.assert_allclose(
            res[~low].mean(), 11.0, atol=5 * np.sqrt(4 / 12 / (~low).sum())
        )

    def test_mixture_rvs_args(self):
        # gamma(a) has mean a * scale and variance a * scale**2 (plus loc)
        nobs = 20000
        kwargs = (dict(args=(2.0,), loc=1.0, scale=3.0), dict(loc=-20, scale=1.0))
        rng = np.random.default_rng(1357)
        res = mixture_rvs([0.9, 0.1], nobs, [stats.gamma, stats.norm], kwargs, rng=rng)
        gam = res[res > -10]
        # share of the gamma component, binomial sd = 0.0021
        npt.assert_allclose(gam.shape[0] / nobs, 0.9, atol=0.011)
        # sd of the mean of nobs * 0.9 draws is sqrt(18 / 18000) = 0.032; of the
        # variance sqrt(5 * 18**2 / 18000) = 0.30 (excess kurtosis of gamma is 3)
        npt.assert_allclose(gam.mean(), 1.0 + 2.0 * 3.0, atol=0.16)
        npt.assert_allclose(gam.var(), 2.0 * 9.0, atol=1.5)
        assert gam.min() >= 1.0

    def test_mixture_rvs_reproducible(self):
        prob = [0.5, 0.5]
        dist = [stats.norm, stats.expon]
        res1 = mixture_rvs(prob, 50, dist, rng=np.random.default_rng(11))
        res2 = mixture_rvs(prob, 50, dist, rng=np.random.default_rng(11))
        res3 = mixture_rvs(prob, 50, dist, rng=np.random.default_rng(12))
        npt.assert_array_equal(res1, res2)
        assert not np.allclose(res1, res3)

    def test_mixture_rvs_random_state_keyword(self):
        # the deprecated keyword random_state of MixtureDistribution.rvs
        mix = MixtureDistribution()
        dist = [stats.norm, stats.norm]
        kwargs = (dict(loc=-1), dict(loc=1))
        new = mix.rvs([0.5, 0.5], 20, dist, kwargs, rng=np.random.RandomState(3))
        with pytest.warns(FutureWarning, match="random_state"):
            old = mix.rvs(
                [0.5, 0.5], 20, dist, kwargs, random_state=np.random.RandomState(3)
            )
        npt.assert_array_equal(old, new)

    @pytest.mark.parametrize(
        "make",
        [
            stats.multivariate_normal,
            _RngOnly,
            _RandomStateOnly,
        ],
        ids=["scipy-frozen", "rng-only", "random_state-only"],
    )
    def test_mv_mixture_rvs_moments(self, make):
        # Mean and covariance of 40000 draws against the moments of the
        # mixture. The largest variance of the mixture is 6.7 (first
        # variable, the means of the components are 5 apart): the sd of an
        # element of the sample mean is at most sqrt(6.7 / 40000) = 0.013 and
        # that of an element of the sample covariance below 0.05, the
        # tolerances are 5 sd.
        cov3 = np.array([[1.0, 0.5, 0.75], [0.5, 1.5, 0.6], [0.75, 0.6, 2.0]])
        means = [np.array([-1.0, 0.0, 2.0]), np.array([4.0, 2.0, 2.0])]
        covs = [cov3, cov3 / 2]
        prob = [0.4, 0.6]
        nobs = 40000
        rng = np.random.default_rng(5551)
        dist = [make(m, c) for m, c in zip(means, covs, strict=True)]
        res = mv_mixture_rvs(prob, nobs, dist, 3, rng=rng)
        assert res.shape == (nobs, 3)
        mean, cov = _mixture_mean_cov(prob, means, covs)
        npt.assert_allclose(res.mean(axis=0), mean, atol=0.07)
        npt.assert_allclose(np.cov(res.T), cov, atol=0.25)

    def test_mv_mixture_rvs_components(self):
        # Components far apart in the first variable: the share with a
        # negative first variable is the probability of the first component.
        # Binomial sd sqrt(0.3 * 0.7 / 20000) = 0.0032, tolerance 5 sd.
        nobs = 20000
        rng = np.random.default_rng(8642)
        dist = [
            stats.multivariate_normal([-100.0, 0.0], np.eye(2)),
            stats.multivariate_normal([100.0, 5.0], np.eye(2)),
        ]
        res = mv_mixture_rvs([0.3, 0.7], nobs, dist, 2, rng=rng)
        first = res[:, 0] < 0
        npt.assert_allclose(first.mean(), 0.3, atol=0.016)
        # the second variable separates the components in the same way
        npt.assert_allclose(res[first, 1].mean(), 0.0, atol=5 / np.sqrt(first.sum()))
        npt.assert_allclose(
            res[~first, 1].mean(), 5.0, atol=5 / np.sqrt((~first).sum())
        )

    def test_mixture_rvs_fixed(self):
        mix = MixtureDistribution()
        rs = np.random.RandomState(1234)
        res = mix.rvs(
            [0.15, 0.85],
            50,
            dist=[stats.norm, stats.norm],
            kwargs=(
                dict(loc=1, scale=0.5, random_state=rs),
                dict(loc=-1, scale=0.5, random_state=rs),
            ),
            rng=rs,
        )
        npt.assert_almost_equal(
            res,
            np.array(
                [
                    -0.5794956,
                    -1.72290504,
                    -1.70098664,
                    -1.0504591,
                    -1.27412122,
                    -1.07230975,
                    -0.82298983,
                    -1.01775651,
                    -0.71713085,
                    -0.2271706,
                    -1.48711817,
                    -1.03517244,
                    -0.84601557,
                    -1.10424938,
                    -0.48309963,
                    -2.20022682,
                    0.01530181,
                    1.1238961,
                    -1.57131564,
                    -0.89405831,
                    -0.64763969,
                    -1.39271761,
                    0.55142161,
                    -0.76897013,
                    -0.64788589,
                    -0.73824602,
                    -1.46312716,
                    0.00392148,
                    -0.88651873,
                    -1.57632955,
                    -0.68401028,
                    -0.98024366,
                    -0.76780384,
                    0.93160258,
                    -2.78175833,
                    -0.33944719,
                    -0.92368472,
                    -0.91773523,
                    -1.21504785,
                    -0.61631563,
                    1.0091446,
                    -0.50754008,
                    1.37770699,
                    -0.86458208,
                    -0.3040069,
                    -0.96007884,
                    1.10763429,
                    -1.19998229,
                    -1.51392528,
                    -1.29235911,
                ]
            ),
        )

    def test_mv_mixture_rvs_fixed(self):
        rs = np.random.RandomState(1234)
        cov3 = np.array([[1.00, 0.5, 0.75], [0.50, 1.5, 0.60], [0.75, 0.6, 2.00]])
        mu = np.array([-1, 0.0, 2.0])
        mu2 = np.array([4, 2.0, 2.0])
        mvn3 = stats.multivariate_normal(mu, cov3)
        mvn32 = stats.multivariate_normal(mu2, cov3 / 2)
        res = mv_mixture_rvs([0.2, 0.8], 10, [mvn3, mvn32], 3, rng=rs)
        npt.assert_almost_equal(
            res,
            np.array(
                [
                    [-0.23955497, 1.73426482, 0.36100243],
                    [+2.52063189, 1.08326770, 1.89947131],
                    [+4.36755379, 2.14480498, 2.22003966],
                    [+3.11415450, 1.21250505, 2.58511199],
                    [+4.19802020, 2.50017561, 1.87324933],
                    [+3.48717503, 0.91847424, 2.14004598],
                    [+3.55904133, 2.74367622, 0.68619582],
                    [+3.60521933, 1.57316531, 0.82784584],
                    [+3.86102275, 0.62118120, 1.33016426],
                    [+3.91074761, 2.03715500, 2.22247051],
                ]
            ),
        )

    def test_mixture_rvs_int_rng(self):
        # An integer rng seeds one generator, which draws the component of each
        # observation and the observations: the same as rng=default_rng(seed).
        # Components used to get a new generator with the same seed each,
        # and so the same standard random numbers.
        mix = MixtureDistribution()
        prob = [0.5, 0.5]
        dist = [stats.norm, stats.norm]
        kwargs = (dict(loc=0, scale=1), dict(loc=100, scale=1))
        for seed in [1234, [1, 2, 3]]:
            res = mix.rvs(prob, 1000, dist, kwargs, rng=seed)
            expected = mix.rvs(
                prob, 1000, dist, kwargs, rng=np.random.default_rng(seed)
            )
            npt.assert_array_equal(res, expected)

            # the draws of the two components are independent: the correlation
            # of two samples of m = 500 has standard deviation 1/sqrt(m)
            first = res[res < 50]
            second = res[res > 50] - 100
            nobs = min(first.shape[0], second.shape[0])
            corr = np.corrcoef(first[:nobs], second[:nobs])[0, 1]
            assert abs(corr) < 5 / np.sqrt(nobs)

    def test_mixture_rvs_none_rng(self):
        # rng=None creates a new Generator, it does not use the global
        # RandomState
        state = np.random.get_state()
        mix = MixtureDistribution()
        dist = [stats.norm, stats.norm]
        kwargs = (dict(loc=0, scale=1), dict(loc=100, scale=1))
        res = mix.rvs([0.5, 0.5], 100, dist, kwargs)
        assert res.shape == (100,)
        state_after = np.random.get_state()
        assert state[0] == state_after[0]
        npt.assert_array_equal(state[1], state_after[1])
        assert state[2:] == state_after[2:]

    def test_mv_mixture_rvs_int_rng(self):
        # same as test_mixture_rvs_int_rng, for the multivariate mixture
        mvn = stats.multivariate_normal(np.zeros(2), np.eye(2))
        mvn2 = stats.multivariate_normal(np.array([100.0, 0.0]), np.eye(2))
        for seed in [4321, [4, 5, 6]]:
            res = mv_mixture_rvs([0.5, 0.5], 1000, [mvn, mvn2], 2, rng=seed)
            expected = mv_mixture_rvs(
                [0.5, 0.5], 1000, [mvn, mvn2], 2, rng=np.random.default_rng(seed)
            )
            npt.assert_array_equal(res, expected)

            first = res[res[:, 0] < 50]
            second = res[res[:, 0] > 50] - np.array([100.0, 0.0])
            nobs = min(first.shape[0], second.shape[0])
            corr = np.corrcoef(first[:nobs, 0], second[:nobs, 0])[0, 1]
            assert abs(corr) < 5 / np.sqrt(nobs)


class _NoneOrRandomState:
    # a component that only works with None or a RandomState for rng
    def __init__(self, mean, seed):
        self.mean = mean
        self.seed = seed

    def rvs(self, size, rng=None):
        rs = np.random.RandomState(self.seed) if rng is None else rng
        return self.mean + rs.randn(size, 2)


def test_mv_mixture_rvs_randomstate_component_deprecated():
    # with rng=None the component is called with None, as in 0.15.0
    dist = [_NoneOrRandomState(0.0, 1), _NoneOrRandomState(100.0, 2)]
    with pytest.warns(FutureWarning, match="None or a RandomState"):
        res = mv_mixture_rvs([0.5, 0.5], 200, dist, 2)
    first = res[:, 0] < 50
    for mask, mean, seed in [(first, 0.0, 1), (~first, 100.0, 2)]:
        expected = mean + np.random.RandomState(seed).randn(mask.sum(), 2)
        npt.assert_allclose(res[mask], expected, rtol=1e-14)


def test_mv_mixture_rvs_randomstate_component_rng():
    dist = [_NoneOrRandomState(0.0, 1), _NoneOrRandomState(100.0, 2)]
    # a RandomState is passed on without a warning
    res = mv_mixture_rvs([0.5, 0.5], 20, dist, 2, rng=np.random.RandomState(3))
    assert res.shape == (20, 2)
    # a Generator was asked for, explicitly or by a seed
    for rng in [1, np.random.default_rng(1)]:
        with pytest.raises(AttributeError, match="randn"):
            mv_mixture_rvs([0.5, 0.5], 20, dist, 2, rng=rng)
