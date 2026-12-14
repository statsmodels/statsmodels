"""

Created on Sat Dec 14 17:23:25 2013

Author: Josef Perktold
"""

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
import pytest
from scipy import integrate, stats

from statsmodels.nonparametric import kde_kernels as kernels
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


def test_d_gaussian_is_derivative_of_gaussian():
    # d_gaussian returned twice the derivative of gaussian with respect to x.
    # It is deprecated, it is not used by any estimator.
    from statsmodels.nonparametric.kernels import d_gaussian

    h = 0.7
    Xi = np.array([-1.0, 0.2, 0.5, 2.0])
    x = 0.4
    with pytest.warns(FutureWarning, match="d_gaussian is deprecated"):
        deriv = d_gaussian(h, Xi, x)
    # d/dx phi((Xi - x) / h) = (Xi - x) / h**2 * phi((Xi - x) / h)
    expected = (Xi - x) / h**2 * stats.norm.pdf((Xi - x) / h)
    assert_allclose(deriv, expected, rtol=1e-12)
    # central difference, truncation error of order eps**2
    eps = 1e-5
    diff = (gaussian(h, Xi, x + eps) - gaussian(h, Xi, x - eps)) / (2 * eps)
    assert_allclose(deriv, diff, rtol=1e-8)


def test_tricube_function_zero_outside_support():
    # GH#10541 nonparametric.kernels.tricube returned its peak value 70 / 81
    #  for |u| > 1 instead of 0; inside the support it matches the R values
    #  in test_kde_kernels.py::test_tricube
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
        assert_array_equal(aitchison_aitken(0.0, data, 0, num_levels), np.ones(4))
        assert_array_equal(aitchison_aitken(0.0, data, 1, num_levels), np.zeros(4))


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
