"""
Created on Sun Oct 16 17:33:56 2011

Author: Josef Perktold
"""
from math import comb
import warnings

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

    cov_ma = np.ma.array(cov_a)
    corr_ma = cov2corr(cov_ma)
    assert_equal(corr_mat, corr)

    assert_(isinstance(corr_ma, np.ma.core.MaskedArray))

    cov_ma2 = np.ma.array(cov_a, mask=[[False, True, False],
                                       [True, False, False],
                                       [False, False, False]])

    corr_ma2 = cov2corr(cov_ma2)
    assert_(np.ma.allclose(corr_ma, corr, atol=1e-15))
    assert_equal(corr_ma2.mask, cov_ma2.mask)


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


def _mc2mnc_binomial(central):
    """Independent binomial-expansion oracle using only Python integers."""
    values = [int(value) for value in central]
    mean = values[0]
    mu = [1, 0, *values[1:]]
    return [
        sum(comb(n, k) * mu[k] * mean ** (n - k) for k in range(n + 1))
        for n in range(1, len(values) + 1)
    ]


def _assert_exact_python_ints(actual, expected):
    assert isinstance(actual, list)
    assert actual == expected
    assert all(type(value) is int for value in actual)


@pytest.mark.parametrize(
    "central",
    [
        pytest.param([100000, 0, 0, 0], id="list"),
        pytest.param((100000, 0, 0, 0), id="tuple"),
        pytest.param(
            np.array([100000, 0, 0, 0], dtype=np.int32), id="int32"
        ),
        pytest.param(
            np.array([100000, 0, 0, 0], dtype=np.int64), id="int64"
        ),
        pytest.param(
            np.ma.array([100000, 0, 0, 0], mask=False, dtype=np.int64),
            id="unmasked_masked_array",
        ),
    ],
)
def test_mc2mnc_integer_overflow_exact(central):
    expected = [100000, 10**10, 10**15, 10**20]
    _assert_exact_python_ints(mc2mnc(central), expected)


@pytest.mark.parametrize("container", [pd.Series, pd.Index])
def test_mc2mnc_pandas_integer_overflow_exact(container):
    central = container([100000, 0, 0, 0], dtype=np.int64)
    _assert_exact_python_ints(mc2mnc(central), [100000, 10**10, 10**15, 10**20])


def test_mc2mnc_pandas_dataframe_integer_overflow_exact():
    central = pd.DataFrame(
        [[1, 100000], [1, 0], [0, 0], [3, 0]], dtype=np.int64
    )
    result = mc2mnc(central)
    assert isinstance(result, np.ndarray)
    assert result.shape == (2, 4)
    assert result.dtype == np.dtype(object)
    assert all(type(value) is int for value in result.flat)
    assert result.tolist() == [
        _mc2mnc_binomial(central.iloc[:, 0]),
        _mc2mnc_binomial(central.iloc[:, 1]),
    ]


def test_mc2mnc_pandas_integer_dtype_preserved_when_representable():
    central = pd.Series([1, 1, 0, 3], dtype=np.int32)
    result = mc2mnc(central)
    assert result == [1, 2, 4, 10]
    assert all(isinstance(value, np.int32) for value in result)

    matrix = pd.DataFrame({"a": central, "b": central})
    result = mc2mnc(matrix)
    assert result.dtype == np.dtype(np.int32)
    assert_equal(result, [[1, 2, 4, 10], [1, 2, 4, 10]])


def test_mc2mnc_integer_overflow_multidimensional_last_column():
    # The first column is small, so apply_along_axis must not size its output
    # buffer from that column and truncate the exact integers in the last one.
    central = np.array(
        [[1, 100000], [1, 0], [0, 0], [3, 0]], dtype=np.int64
    )
    original = central.copy()
    expected = np.array(
        [
            _mc2mnc_binomial(central[:, 0]),
            _mc2mnc_binomial(central[:, 1]),
        ],
        dtype=object,
    )
    result = mc2mnc(central)
    assert isinstance(result, np.ndarray)
    assert result.shape == (2, 4)
    assert result.dtype == np.dtype(object)
    assert all(type(value) is int for value in result.flat)
    assert result.tolist() == expected.tolist()
    assert_equal(central, original)


@pytest.mark.parametrize("dtype", [np.int32, np.int64, np.uint32, np.uint64])
def test_mc2mnc_integer_dtype_preserved_when_representable(dtype):
    central = np.array([1, 1, 0, 3], dtype=dtype)
    expected = _mc2mnc_binomial(central)
    result = mc2mnc(central)
    assert result == expected
    assert all(isinstance(value, np.dtype(dtype).type) for value in result)

    matrix = np.column_stack((central, central))
    result = mc2mnc(matrix)
    assert result.dtype == np.dtype(dtype)
    assert_equal(result, [expected, expected])


def test_mc2mnc_integer_signed_representability_boundaries():
    maximum = np.iinfo(np.int64).max
    minimum = np.iinfo(np.int64).min

    # Every final value fits, including the upper endpoint itself.
    central = np.array([1, 0, 0, maximum - 1], dtype=np.int64)
    result = mc2mnc(central)
    assert result == [1, 1, 1, maximum]
    assert all(isinstance(value, np.int64) for value in result)

    # A single unrepresentable final value makes the whole result exact.
    central = np.array([1, 0, maximum, 0], dtype=np.int64)
    _assert_exact_python_ints(mc2mnc(central), _mc2mnc_binomial(central))

    # Expansion, not just the input values, crosses the signed lower bound.
    central = np.array([1, 0, minimum, 0], dtype=np.int64)
    expected = _mc2mnc_binomial(central)
    assert expected[2] == minimum + 1
    assert expected[3] < minimum
    _assert_exact_python_ints(mc2mnc(central), expected)


@pytest.mark.parametrize("dtype", [np.int32, np.int64])
@pytest.mark.parametrize("mean", [100000, -100000])
def test_mc2cum_integer_overflow_downstream(dtype, mean):
    central = np.array([mean, 0, 0, 0], dtype=dtype)
    result = mc2cum(central)
    assert isinstance(result, list)
    assert [int(value) for value in result] == [mean, 0, 0, 0]


def test_mc2cum_integer_overflow_multidimensional_downstream():
    central = np.array(
        [[1, 100000], [1, 0], [0, 0], [3, 0]], dtype=np.int64
    )
    result = mc2cum(central)
    assert isinstance(result, np.ndarray)
    assert result.shape == (2, 4)
    assert result.tolist() == [[1, 1, 0, 0], [100000, 0, 0, 0]]


@pytest.mark.parametrize("dtype", [np.int32, np.int64, np.uint32, np.uint64])
def test_mc2cum_integer_dtype_preserved_when_representable(dtype):
    central = np.array([1, 1, 0, 3], dtype=dtype)
    result = mc2cum(central)
    assert result == [1, 1, 0, 0]
    assert all(isinstance(value, np.dtype(dtype).type) for value in result)


def test_mc2mnc_bool_input_unchanged():
    result = mc2mnc(np.array([True, False, False, False]))
    assert result == [1, 1, 1, 1]
    assert all(isinstance(value, np.integer) for value in result)


def test_mc2mnc_float_inputs_unchanged():
    mean = 2**32
    with np.errstate(over="ignore"):
        expected = np.array(
            [np.float32(mean) ** n for n in range(1, 5)], dtype=np.float32
        )
        result = mc2mnc(np.array([mean, 0, 0, 0], dtype=np.float32))
    assert_equal(result, expected)
    assert np.isinf(result[-1])
    assert all(isinstance(value, np.float32) for value in result)

    result = mc2mnc(np.array([mean, 0, 0, 0], dtype=np.float64))
    assert_equal(result, [float(mean**n) for n in range(1, 5)])
    assert all(isinstance(value, np.float64) for value in result)


@pytest.mark.parametrize("dtype", [np.int32, np.int64, np.uint32, np.uint64])
@pytest.mark.parametrize(
    "central, expected",
    [
        ([100000, 0, 0, 0], [np.nan, np.nan, np.nan, np.nan]),
        ([1, 1, 0, 3], [1.0, np.nan, np.nan, np.nan]),
    ],
)
def test_mc2mnc_masked_array_unchanged(dtype, central, expected):
    mask = [False, False, False, False]
    mask[0 if np.isnan(expected[0]) else 1] = True
    values = np.ma.array(central, mask=mask, dtype=dtype)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        result = mc2mnc(values)
    assert_allclose(result, expected, equal_nan=True)


def test_mc2mnc_complex_input_unchanged():
    central = np.array([1 + 1j, 1, 0, 3], dtype=np.complex128)
    result = mc2mnc(central)
    assert_equal(result, [1 + 1j, 1 + 2j, 1 + 5j, -1 + 12j])
    assert all(isinstance(value, np.complex128) for value in result)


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


@pytest.mark.parametrize("mean", [3462800226, -3462800226])
def test_mc2mnc_large_int64_raw_moment_exact(mean):
    # 3462800226**2 = 11990985405185651076; adding the variance gives
    # 11990985405185651960, which lies in [2**63, 2**64) and must stay an
    # exact Python int rather than wrapping into int64.
    variance = 884
    raw = mc2mnc(np.array([mean, variance], dtype=np.int64))
    assert int(raw[0]) == mean
    assert int(raw[1]) == mean**2 + variance == 11990985405185651960
    assert raw[1] > np.iinfo(np.int64).max


@pytest.mark.parametrize("mean", [3462800226, -3462800226])
def test_mc2cum_large_int64_mean_exact(mean):
    # Regression for mc2cum: the exact raw moments from mc2mnc must not be
    # cast to float64 before the cumulant cancellation.
    variance = 884
    kappa = mc2cum(np.array([mean, variance], dtype=np.int64))
    assert [int(value) for value in kappa] == [mean, variance]
    assert all(isinstance(value, np.integer) for value in kappa)


@pytest.mark.parametrize(
    "dtype, mean, variance",
    [(np.uint8, 200, 10), (np.uint64, 2**63 + 5, 7)],
)
def test_mc2mnc_unsigned_overflow_exact(dtype, mean, variance):
    # Regression guard for restricting the object conversion to np.integer:
    # unsigned arrays must also avoid fixed-width wraparound.
    mc = np.array([mean, variance, 0, 0], dtype=dtype)
    result = mc2mnc(mc)
    assert [int(value) for value in result] == _mc2mnc_binomial(mc)
    assert all(type(value) is int for value in result)


def test_mc2cum_large_uint64_mean_exact():
    mean = 2**63 + 5
    variance = 7
    kappa = mc2cum(np.array([mean, variance, 0, 0], dtype=np.uint64))
    # The raw moments are exact Python ints, so the second cumulant cancels
    # back to the variance instead of wrapping modulo 2**64.
    assert int(kappa[1]) == variance
    assert float(kappa[0]) == pytest.approx(mean)


def test_mc2cum_float_multidim_unchanged():
    mc = np.array([[1.0, 2.0], [1.0, 3.0], [0.0, 0.0], [3.0, 0.0]])
    result = mc2cum(mc)
    assert isinstance(result, np.ndarray)
    assert result.shape == (2, 4)
    assert result.dtype == np.dtype(np.float64)
    assert_allclose(result[:, :2], [[1.0, 1.0], [2.0, 3.0]])
