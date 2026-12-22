"""
Created on Sun Oct 16 17:33:56 2011

Author: Josef Perktold
"""
import numpy as np
from numpy.testing import assert_, assert_allclose, assert_almost_equal, assert_equal
import pandas as pd
import pytest
from scipy import stats as scipy_stats

from statsmodels.stats import moment_helpers
from statsmodels.stats.moment_helpers import (
    cov2corr,
    cum2mc,
    mc2cum,
    mc2mnc,
    mc2mvsk,
    mnc2cum,
    mnc2mc,
    mnc2mvsk,
    mvsk2mc,
)


def test_cov2corr():
    cov_a = np.ones((3, 3)) + np.diag(np.arange(1, 4) ** 2 - 1)
    corr_a = np.array([[1, 1 / 2., 1 / 3.],
                       [1 / 2., 1, 1 / 2. / 3.],
                       [1 / 3., 1 / 2. / 3., 1]])

    corr = cov2corr(cov_a)
    assert_almost_equal(corr, corr_a, decimal=15)

    cov_mat = cov_a
    corr_mat = cov2corr(cov_mat)
    assert_(isinstance(corr_mat, np.ndarray))
    assert_equal(corr_mat, corr)



ms = [([0.0, 1, 0, 3], [0.0, 1.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]),
      ([1.0, 1, 0, 3], [1.0, 1.0, 0.0, 0.0], [1.0, 0.0, -1.0, 6.0]),
      ([0.0, 1, 1, 3], [0.0, 1.0, 1.0, 0.0], [0.0, 1.0, 1.0, 0.0]),
      ([1.0, 1, 1, 3], [1.0, 1.0, 1.0, 0.0], [1.0, 0.0, 0.0, 2.0]),
      ([1.0, 1, 1, 4], [1.0, 1.0, 1.0, 1.0], [1.0, 0.0, 0.0, 3.0]),
      ([1.0, 2, 0, 3], [1.0, 2.0, 0.0, -9.0], [1.0, 1.0, -4.0, 9.0]),
      ([0.0, 2, 1, 3], [0.0, 2.0, 1.0, -9.0], [0.0, 2.0, 1.0, -9.0]),
      # neg.variance if mnc2<mnc1
      ([1.0, 0.5, 0, 3], [1.0, 0.5, 0.0, 2.25], [1.0, -0.5, 0.5, 2.25]),
      ([0.0, 0.5, 1, 3], [0.0, 0.5, 1.0, 2.25], [0.0, 0.5, 1.0, 2.25]),
      ([0.0, 1, 0, 3, 0], [0.0, 1.0, 0.0, 0.0, 0.0], [0., 1., 0., 0., 0.]),
      ([1.0, 1, 0, 3, 1], [1.0, 1.0, 0.0, 0.0, 1.0], [1., 0., -1., 6., -20.])]


@pytest.mark.parametrize("mom", ms)
def test_moment_conversion(mom):
    # this was initially written for an old version of moment_helpers
    # I'm not sure whether there are not redundant cases after moving functions

    # test moment -> cumulant
    assert_equal(mnc2cum(mc2mnc(mom[0])), mom[1])
    assert_equal(mnc2cum(mom[0]), mom[2])
    if len(mom) <= 4:
        assert_equal(mc2cum(mom[0]), mom[1])

    # test   cumulant -> moment
    assert_equal(cum2mc(mom[1]), mom[0])
    assert_equal(mc2mnc(cum2mc(mom[2])), mom[0])
    if len(mom) <= 4:
        assert_equal(cum2mc(mom[1]), mom[0])

    # round trip: mnc -> cum -> mc == mnc -> mc,
    assert_equal(cum2mc(mnc2cum(mom[0])), mnc2mc(mom[0]))

    # round trip: mc -> mnc -> mc ==  mc,
    assert_equal(mc2mnc(mnc2mc(mom[0])), mom[0])

    if len(mom[0]) == 4:
        # round trip: mc -> mvsk -> mc ==  mc
        assert_equal(mvsk2mc(mc2mvsk(mom[0])), mom[0])

        # round trip: mc -> mvsk -> mnc ==  mc -> mnc
        # TODO: mvsk2mnc not defined
        # assert_equal(mvsk2mnc(mc2mvsk(mom[0])), mc2mnc(mom[0]))


rs = np.random.RandomState(12345)
random_vals = rs.randint(0, 100, 12).reshape(4, 3)
multidimension_test_vals = [np.array([[5., 10., 1.],
                                      [5., 10., 1.],
                                      [5., 10., 1.],
                                      [80., 310., 4.]]),
                            random_vals]


@pytest.mark.parametrize("test_vals", multidimension_test_vals)
def test_multidimensional(test_vals):
    assert_almost_equal(cum2mc(mnc2cum(mc2mnc(test_vals).T).T).T, test_vals)
    assert_almost_equal(cum2mc(mc2cum(test_vals).T).T, test_vals)
    assert_almost_equal(mvsk2mc(mc2mvsk(test_vals).T).T, test_vals)


def test_mnc2mvsk_exponential():
    # Exponential(scale=1) has textbook non-central moments E[X^k] = k!,
    # and well-known mean/var/skew/excess-kurtosis of 1/1/2/6; also cross
    # check against scipy's independently computed reference values.
    mnc = [1.0, 2.0, 6.0, 24.0]
    mean, var, skew, kurt = mnc2mvsk(mnc)
    assert_almost_equal(mean, 1.0, decimal=13)
    assert_almost_equal(var, 1.0, decimal=13)
    assert_almost_equal(skew, 2.0, decimal=13)
    assert_almost_equal(kurt, 6.0, decimal=13)

    mnc_scipy = [scipy_stats.expon.moment(k) for k in range(1, 5)]
    assert_allclose(mnc_scipy, mnc)
    res = mnc2mvsk(mnc_scipy)
    expected = scipy_stats.expon.stats(moments="mvsk")
    assert_allclose(res, expected, atol=1e-13)


def test_mnc2mc_exponential():
    # Exponential(scale=1): non-central moments k!, central moments
    # 1, 2 and 9 for k = 2, 3, 4
    mnc = [1.0, 2.0, 6.0, 24.0]
    assert_allclose(mnc2mc(mnc), [1.0, 1.0, 2.0, 9.0], rtol=1e-13)
    # wmean=False returns the first central moment, zero, instead of the mean
    assert_allclose(mnc2mc(mnc, wmean=False), [0.0, 1.0, 2.0, 9.0], rtol=1e-13)
    # a Series is converted like a list
    res = mnc2mc(pd.Series(mnc))
    assert isinstance(res, list)
    assert_allclose(res, [1.0, 1.0, 2.0, 9.0], rtol=1e-13)
    assert_allclose(mc2mnc(pd.Series([1.0, 1.0, 2.0, 9.0])), mnc, rtol=1e-13)


def test_mnc2mvsk_standard_normal():
    # standard normal non-central moments are 0, 1, 0, 3
    mnc = [0.0, 1.0, 0.0, 3.0]
    mean, var, skew, kurt = mnc2mvsk(mnc)
    assert_almost_equal(mean, 0.0, decimal=13)
    assert_almost_equal(var, 1.0, decimal=13)
    assert_almost_equal(skew, 0.0, decimal=13)
    assert_almost_equal(kurt, 0.0, decimal=13)


@pytest.mark.parametrize("func_name", ["cum2mc", "mc2cum", "mc2mnc",
                                       "mc2mvsk", "mnc2cum", "mnc2mc",
                                       "mvsk2mc", "mvsk2mnc"])
def test_moment_conversion_types(func_name):
    # written in 2009
    # TODO: why did I use list as return type?
    func = getattr(moment_helpers, func_name)

    assert (isinstance(func([1.0, 1, 0, 3]), list) or
            isinstance(func(np.array([1.0, 1, 0, 3])), (tuple, np.ndarray)))

    assert (isinstance(func(np.array([1.0, 1, 0, 3])), list) or
            isinstance(func(np.array([1.0, 1, 0, 3])), (tuple, np.ndarray)))

    assert (isinstance(func((1.0, 1, 0, 3)), list) or
            isinstance(func(np.array([1.0, 1, 0, 3])), (tuple, np.ndarray)))


def test_cov2corr_corr2cov_negative_scales_raise():
    cov_bad = np.array([[1.0, 0.5], [0.5, -2.0]])
    with pytest.raises(ValueError, match="diagonal of cov must be non-negative"):
        cov2corr(cov_bad)

    corr = np.array([[1.0, 0.5], [0.5, 1.0]])
    with pytest.raises(ValueError, match="standard deviations must be non-negative"):
        moment_helpers.corr2cov(corr, np.array([1.0, -2.0]))

    # valid inputs unchanged
    res = cov2corr(np.array([[4.0, 1.0], [1.0, 9.0]]), return_std=True)
    assert_allclose(np.diag(res.corr), 1.0)
    assert_allclose(res.std, [2.0, 3.0])
    cov = moment_helpers.corr2cov(corr, np.array([1.0, 2.0]))
    assert_allclose(cov, [[1.0, 1.0], [1.0, 4.0]])


@pytest.mark.parametrize(
    "func",
    [
        cov2corr,
        lambda corr: moment_helpers.corr2cov(corr, np.array([1.0, 2, 3])),
        moment_helpers.se_cov,
    ],
)
def test_masked_array_is_converted(func):
    # the mask is ignored and the result is an ndarray, as for plain data
    cov = np.array([[4.0, 2, 1], [2, 3, 1], [1, 1, 2]])
    result = func(np.ma.array(cov, mask=np.eye(3, k=1, dtype=bool)))
    assert type(result) is np.ndarray
    assert_allclose(result, func(cov), rtol=1e-15)


_CONVERSIONS = [
    "cum2mc",
    "mc2cum",
    "mc2mnc",
    "mc2mvsk",
    "mnc2cum",
    "mnc2mc",
    "mnc2mvsk",
    "mvsk2mc",
    "mvsk2mnc",
]


@pytest.mark.filterwarnings("ignore:the matrix subclass:PendingDeprecationWarning")
@pytest.mark.parametrize("func_name", _CONVERSIONS)
def test_moment_conversion_matrix_and_masked_array(func_name):
    # array subclasses are converted to an ndarray, as for cov2corr. A column
    # np.matrix returned its input or raised, and the mask of a masked array
    # was kept in the result.
    func = getattr(moment_helpers, func_name)
    moments = np.array([[0.5, 1.5, 0.3, 4.0], [1.0, 2.0, 0.0, 3.0]]).T
    expected = func(moments)
    res = func(np.asmatrix(moments))
    assert_allclose(res, expected, rtol=1e-15)
    res = func(np.ma.array(moments, mask=np.eye(4, 2, dtype=bool)))
    assert type(res) is np.ndarray
    assert_allclose(res, expected, rtol=1e-15)
