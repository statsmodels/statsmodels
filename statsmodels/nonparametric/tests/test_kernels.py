"""

Created on Sat Dec 14 17:23:25 2013

Author: Josef Perktold
"""
from pathlib import Path

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal, assert_array_less
import pandas as pd
import pytest
from scipy import integrate, stats

from statsmodels.nonparametric.kernels import (
    aitchison_aitken,
    aitchison_aitken_cdf,
    aitchison_aitken_convolution,
    aitchison_aitken_reg,
    gaussian,
    gaussian_cdf,
    gaussian_convolution,
    tricube,
    wang_ryzin,
    wang_ryzin_cdf,
    wang_ryzin_convolution,
    wang_ryzin_reg,
)
from statsmodels.sandbox.nonparametric import kernels

curdir = Path(__file__).resolve().parent
fname = "results/results_kernel_regression.csv"
results = pd.read_csv(Path(curdir).joinpath(fname))

y = results["accident"].to_numpy(copy=True)
x = results["service"].to_numpy(copy=True)
positive = x >= 0
x = np.log(x[positive])
y = y[positive]
xg = np.linspace(x.min(), x.max(), 40)  # grid points default in Stata


# FIXME: do not leave this commented-out; use or move/remove
# kern_name = 'gau'
# kern = kernels.Gaussian()
# kern_name = 'epan2'
# kern = kernels.Epanechnikov()
# kern_name = 'rec'
# kern = kernels.Uniform()  # ours looks awful
# kern_name = 'tri'
# kern = kernels.Triangular()
# kern_name = 'cos'
# kern = kernels.Cosine()  # does not match up, nan in Stata results ?
# kern_name = 'bi'
# kern = kernels.Biweight()


class CheckKernelMixin:

    se_rtol = 0.7
    upp_rtol = 0.1
    low_rtol = 0.2
    low_atol = 0.3

    def test_smoothconf(self):
        kern_name = self.kern_name
        kern = self.kern
        # fittedg = np.array([kernels.Epanechnikov().smoothconf(x, y, xi) for xi in xg])
        fittedg = np.array([kern.smoothconf(x, y, xi) for xi in xg])
        # attach for inspection from outside of test run
        self.fittedg = fittedg

        res_fitted = results["s_" + kern_name]
        res_se = results["se_" + kern_name]
        crit = 1.9599639845400545  # norm.isf(0.05 / 2)
        # implied standard deviation from conf_int
        se = (fittedg[:, 2] - fittedg[:, 1]) / crit
        fitted = fittedg[:, 1]

        # check both rtol & atol
        assert_allclose(fitted, res_fitted, rtol=5e-7, atol=1e-20)
        assert_allclose(fitted, res_fitted, rtol=0, atol=1e-6)

        # TODO: check we are using a different algorithm for se
        # The following are very rough checks

        self.se = se
        self.res_se = res_se
        se_valid = np.isfinite(res_se)
        # if np.any(~se_valid):
        #    print('nan in stata result', self.__class__.__name__)
        assert_allclose(se[se_valid], res_se[se_valid], rtol=self.se_rtol, atol=0.2)
        # check that most values are closer
        mask = np.abs(se - res_se) > (0.2 + 0.2 * res_se)
        if not hasattr(self, "se_n_diff"):
            se_n_diff = 40 * 0.125
        else:
            se_n_diff = self.se_n_diff
        assert_array_less(mask.sum(), se_n_diff + 1)  # at most 5 large diffs

        # Stata only displays ci, does not save it
        res_upp = res_fitted + crit * res_se
        res_low = res_fitted - crit * res_se
        self.res_fittedg = np.column_stack((res_low, res_fitted, res_upp))
        assert_allclose(
            fittedg[se_valid, 2], res_upp[se_valid], rtol=self.upp_rtol, atol=0.2
        )
        assert_allclose(
            fittedg[se_valid, 0],
            res_low[se_valid],
            rtol=self.low_rtol,
            atol=self.low_atol,
        )

        # assert_allclose(fitted, res_fitted, rtol=0, atol=1e-6)

    @pytest.mark.slow
    @pytest.mark.smoke  # TOOD: make this an actual test?
    def test_smoothconf_data(self):
        kern = self.kern
        # no reference results saved to csv yet
        np.array([kern.smoothconf(x, y, xi) for xi in x])


class TestEpan(CheckKernelMixin):
    kern_name = "epan2"
    kern = kernels.Epanechnikov()


class TestGau(CheckKernelMixin):
    kern_name = "gau"
    kern = kernels.Gaussian()


class TestUniform(CheckKernelMixin):
    kern_name = "rec"
    kern = kernels.Uniform()
    se_rtol = 0.8
    se_n_diff = 8
    upp_rtol = 0.4
    low_rtol = 0.2
    low_atol = 0.8


class TestTriangular(CheckKernelMixin):
    kern_name = "tri"
    kern = kernels.Triangular()
    se_n_diff = 10
    upp_rtol = 0.15
    low_rtol = 0.3


class TestCosine(CheckKernelMixin):
    # Stata results for Cosine look strange, has nans
    kern_name = "cos"
    kern = kernels.Cosine2()

    @pytest.mark.xfail(reason="NaN mismatch", raises=AssertionError, strict=True)
    def test_smoothconf(self):
        super().test_smoothconf()


class TestBiweight(CheckKernelMixin):
    kern_name = "bi"
    kern = kernels.Biweight()
    se_n_diff = 9
    low_rtol = 0.3


def test_discrete_regression_kernels():
    # The kernels of KernelCensoredReg (Li and Racine): a weight of 1 for the
    # same value, h for another unordered value and h ** |Xi - x| for an
    # ordered one
    Xi = np.array([0.0, 1.0, 2.0, 1.0, 4.0])
    expected = [0.3, 1, 0.3, 1, 0.3]
    assert_allclose(aitchison_aitken_reg(0.3, Xi, 1.0), expected, rtol=1e-12)
    assert_allclose(wang_ryzin_reg(0.3, Xi, 1.0), [0.3, 1, 0.3, 1, 0.027], rtol=1e-12)
    # with h = 1 the variable has no effect, with h = 0 only the same value
    # has weight
    assert_allclose(aitchison_aitken_reg(1.0, Xi, 1.0), np.ones(5), rtol=1e-12)
    assert_allclose(wang_ryzin_reg(1.0, Xi, 1.0), np.ones(5), rtol=1e-12)
    assert_allclose(aitchison_aitken_reg(0.0, Xi, 1.0), [0, 1, 0, 1, 0], rtol=1e-12)
    assert_allclose(wang_ryzin_reg(0.0, Xi, 1.0), [0, 1, 0, 1, 0], rtol=1e-12)


@pytest.mark.parametrize("h", [0.1, 0.5, 0.75])
def test_discrete_kernels_are_probabilities(h):
    # Aitchison-Aitken: 1 - h for the same level and h / (c - 1) for each of
    # the c - 1 other levels.  Wang-Ryzin: 1 - h for the same value and
    # (1 - h) / 2 * h ** |Xi - x| otherwise, a probability on the integers.
    levels = np.arange(4.0)
    Xi = np.array([0.0, 1.0, 3.0])
    aa = np.array([aitchison_aitken(h, Xi, x, num_levels=4) for x in levels])
    assert_allclose(aa.sum(axis=0), np.ones(3), rtol=1e-12)
    assert_allclose(aa[1], [h / 3, 1 - h, h / 3], rtol=1e-12)
    # the number of levels is the number of distinct values of Xi if not given
    assert_allclose(aitchison_aitken(h, Xi, 1.0), [h / 2, 1 - h, h / 2], rtol=1e-12)
    # the omitted tail of the support has probability below h ** 200
    support = np.arange(-200.0, 204.0)
    wr = np.array([wang_ryzin(h, Xi, x) for x in support])
    assert_allclose(wr.sum(axis=0), np.ones(3), rtol=1e-12)
    expected = [(1 - h) * h / 2, 1 - h, (1 - h) * h**2 / 2]
    assert_allclose(wang_ryzin(h, Xi, 1.0), expected, rtol=1e-12)
    # the cdf kernels sum the kernels over the distinct values of Xi up to x_u
    assert_allclose(
        aitchison_aitken_cdf(h, Xi, 1),
        aitchison_aitken(h, Xi, 0.0) + aitchison_aitken(h, Xi, 1.0),
        rtol=1e-12,
    )
    assert_allclose(
        wang_ryzin_cdf(h, Xi, 1.0),
        wang_ryzin(h, Xi, 0.0) + wang_ryzin(h, Xi, 1.0),
        rtol=1e-12,
    )
    # the convolution kernels sum the products over the distinct values of Xi
    Xj = np.array(1.0)
    expected = sum(
        aitchison_aitken(h, Xi, x, num_levels=3) * aitchison_aitken(h, Xj, x, 3)
        for x in np.unique(Xi)
    )
    assert_allclose(aitchison_aitken_convolution(h, Xi, Xj), expected, rtol=1e-12)
    expected = sum(wang_ryzin(h, Xi, x) * wang_ryzin(h, Xj, x) for x in np.unique(Xi))
    assert_allclose(wang_ryzin_convolution(h, Xi, Xj), expected, rtol=1e-12)


def test_gaussian_kernels():
    # gaussian is the standard normal density of (Xi - x) / h, without the
    # factor 1 / h, gaussian_convolution the convolution of two of them and
    # gaussian_cdf h times the normal cdf of (x - Xi) / h
    h = 0.7
    Xi = np.array([-1.0, 0.2, 0.5, 2.0])
    x = 0.4
    assert_allclose(gaussian(h, Xi, x), stats.norm.pdf((Xi - x) / h), rtol=1e-12)
    conv = [
        integrate.quad(
            lambda t, xi=xi: gaussian(h, xi, t) * gaussian(h, x, t) / h,
            -np.inf,
            np.inf,
        )[0]
        for xi in Xi
    ]
    assert_allclose(gaussian_convolution(h, Xi, x), conv, rtol=1e-8)
    assert_allclose(
        gaussian_cdf(h, Xi, x) / h, stats.norm.cdf((x - Xi) / h), rtol=1e-12
    )


def test_tricube():
    # > library(kedd)
    # > xx = c(-1., -0.75, -0.5, -0.25, 0., 0.25, 0.5, 0.75, 1.)
    # > res = kernel.fun(x = xx, kernel="tricube",deriv.order=0)
    # > res$kx

    res_kx = [
        0.0000000000000000,
        0.1669853116259163,
        0.5789448302469136,
        0.8243179321289062,
        0.8641975308641975,
        0.8243179321289062,
        0.5789448302469136,
        0.1669853116259163,
        0.0000000000000000,
    ]
    xx = np.linspace(-1, 1, 9)
    kx = kernels.Tricube()(xx)
    assert_allclose(kx, res_kx, rtol=1e-10)


def test_tricube_function_zero_outside_support():
    # GH#10541 nonparametric.kernels.tricube returned its peak value 70 / 81
    #  for |u| > 1 instead of 0; inside the support it matches the R values
    #  in test_tricube
    inside = np.linspace(-1, 1, 9)
    assert_allclose(tricube(1.0, inside, 0.0), kernels.Tricube()(inside), rtol=1e-10)

    outside = np.array([-100.0, -3.0, -1.00001, 1.00001, 3.0, 100.0])
    assert_allclose(tricube(1.0, outside, 0.0), np.zeros(6), atol=0)

    # the support scales with the bandwidth, |Xi - x| / h = 0.75 here
    res = tricube(4.0, np.array([-100.0, -3.0, 3.0, 100.0]), 0.0)
    assert_allclose(res, [0, 0.1669853116259163, 0.1669853116259163, 0], rtol=1e-10)


def test_tricube_function_scalar_and_nan():
    # GH#10541 scalar Xi and x raised because u was modified in place
    expected = kernels.Tricube()(np.array([0.5]))[0]
    assert_allclose(tricube(1.0, 0.5, 0.0), expected, rtol=1e-10)
    assert_allclose(tricube(2.0, 1.0, 0.0), expected, rtol=1e-10)
    assert tricube(1.0, 3.0, 0.0) == 0

    # missing values are propagated and not mapped to a kernel value
    res = tricube(1.0, np.array([np.nan, 0.0]), 0.0)
    assert np.isnan(res[0])
    assert_allclose(res[1], 70.0 / 81, rtol=1e-12)


@pytest.mark.parametrize("num_levels", [None, 1, 2])
def test_aitchison_aitken_zero_bandwidth_single_level(num_levels):
    # GH 3790: a zero bandwidth does not smooth categorical data.
    # The unsmoothed kernel is a unit point mass even in a single-level
    # sub-sample; evaluating it must not divide by levels - 1.
    data = np.array([0, 0, 0, 0])
    with np.errstate(divide="raise", invalid="raise"):
        assert_array_equal(
            aitchison_aitken(0.0, data, 0, num_levels), np.ones(4)
        )
        assert_array_equal(
            aitchison_aitken(0.0, data, 1, num_levels), np.zeros(4)
        )


def test_aitchison_aitken_zero_bandwidth_reported_categories():
    # The original report's five observations give empirical masses 4/5
    # and 1/5, independently of the numeric name of the second category.
    data = np.array([0, 0, 0, 0, 1000])
    assert_array_equal(aitchison_aitken(0.0, data, 0), [1, 1, 1, 1, 0])
    assert_array_equal(aitchison_aitken(0.0, data, 1000), [0, 0, 0, 0, 1])


@pytest.mark.parametrize("num_levels", [None, 1])
def test_aitchison_aitken_single_level_positive_bandwidth(num_levels):
    data = np.array([0, 0, 0, 0])
    with np.errstate(divide="raise", invalid="raise"):
        assert_array_equal(aitchison_aitken(0.2, data, 0, num_levels), np.ones(4))
        assert_array_equal(aitchison_aitken(0.2, data, 1, num_levels), np.zeros(4))
        assert_array_equal(
            aitchison_aitken_convolution(0.2, data, data, num_levels), np.ones(4)
        )


def test_aitchison_aitken_convolution_closed_form():
    # With all levels in Xi, the closed form for a given number of levels is
    # the sum over the levels of the products of the kernels
    rng = np.random.default_rng(10740)
    xi = rng.permutation(np.r_[0:4, rng.integers(0, 4, 16)])
    for level in range(4):
        xj = np.full(xi.shape, level)
        assert_allclose(
            aitchison_aitken_convolution(0.3, xi, xj, num_levels=4),
            aitchison_aitken_convolution(0.3, xi, xj),
            rtol=1e-14,
        )


def test_aitchison_aitken_convolution_retains_missing_level():
    # Omitting the rare observation of GH 3790 must retain its contribution
    # to the integral: .8**2 + .2**2 = .68 for two matching observations.
    data = np.array([0, 0, 0, 0])
    with np.errstate(divide="raise", invalid="raise"):
        assert_allclose(aitchison_aitken_convolution(0.2, data, 0, num_levels=2), 0.68)
        assert_allclose(aitchison_aitken_convolution(0.2, data, 1, num_levels=2), 0.32)
