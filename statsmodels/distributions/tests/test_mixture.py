# Copyright (c) 2013 Ana Martinez Pardo <anamartinezpardo@gmail.com>
# License: BSD-3 [see LICENSE.txt]

import numpy as np
import numpy.testing as npt
from scipy import stats

from statsmodels.distributions.mixture_rvs import MixtureDistribution, mv_mixture_rvs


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
