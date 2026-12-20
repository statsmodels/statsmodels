"""
Created on Tue Nov 08 22:28:48 2011

@author: josef
"""

from contextlib import ExitStack, contextmanager

import numpy as np
from numpy.testing import assert_allclose, assert_almost_equal, assert_equal
import pandas as pd
import pytest

from statsmodels.tools.eval_measures import (
    aic,
    aic_sigma,
    aicc,
    aicc_sigma,
    bias,
    bic,
    bic_sigma,
    hqic,
    hqic_sigma,
    iqr,
    maxabs,
    meanabs,
    medianabs,
    medianbias,
    mse,
    rmse,
    rmspe,
    stde,
    vare,
)
from statsmodels.tools.testing import warns_or_none


def test_eval_measures():
    # mainly regression tests
    x = np.arange(20).reshape(4, 5)
    y = np.ones((4, 5))

    assert_equal(iqr(x, y), 5 * np.ones(5))
    assert_equal(iqr(x, y, axis=1), 2 * np.ones(4))
    assert_equal(iqr(x, y, axis=None), 9)

    assert_equal(mse(x, y), np.array([73.5, 87.5, 103.5, 121.5, 141.5]))
    assert_equal(mse(x, y, axis=1), np.array([3.0, 38.0, 123.0, 258.0]))

    assert_almost_equal(
        rmse(x, y),
        np.array([8.5732141, 9.35414347, 10.17349497, 11.02270384, 11.89537725]),
    )
    assert_almost_equal(
        rmse(x, y, axis=1),
        np.array([1.73205081, 6.164414, 11.09053651, 16.0623784]),
    )

    err = x - y
    loc = np.where(x != 0)
    err[loc] /= x[loc]
    err[np.where(x == 0)] = np.nan
    expected = np.sqrt(np.nanmean(err**2, 0)) * 100
    assert_almost_equal(rmspe(x, y), expected)
    err[np.where(np.isnan(err))] = 0.0
    expected = np.sqrt(np.nanmean(err**2, 0)) * 100
    assert_almost_equal(rmspe(x, y, zeros=0), expected)

    # a 10 % prediction error must produce 10.0
    assert_almost_equal(rmspe(np.array([100.0, 100.0]), np.array([90.0, 110.0])), 10.0)

    # integer input must not truncate the percentage errors
    y_int, y_hat_int = np.array([2, 4]), np.array([1, 3])
    expected = np.sqrt(np.mean(np.array([1 / 2, 1 / 4]) ** 2)) * 100
    assert_almost_equal(rmspe(y_int, y_hat_int), expected)
    assert_almost_equal(rmspe(y_int, y_hat_int), rmspe(y_int * 1.0, y_hat_int))
    # a zero in integer y uses ``zeros``, nan could not be stored in an int array
    y_int = np.array([0, 4])
    assert_almost_equal(rmspe(y_int, y_hat_int), np.sqrt((1 / 4) ** 2) * 100)
    assert_almost_equal(
        rmspe(y_int, y_hat_int, zeros=0), np.sqrt(np.mean([0, (1 / 4) ** 2])) * 100
    )

    assert_equal(maxabs(x, y), np.array([14.0, 15.0, 16.0, 17.0, 18.0]))
    assert_equal(maxabs(x, y, axis=1), np.array([3.0, 8.0, 13.0, 18.0]))

    assert_equal(meanabs(x, y), np.array([7.0, 7.5, 8.5, 9.5, 10.5]))
    assert_equal(meanabs(x, y, axis=1), np.array([1.4, 6.0, 11.0, 16.0]))
    assert_equal(meanabs(x, y, axis=0), np.array([7.0, 7.5, 8.5, 9.5, 10.5]))

    assert_equal(medianabs(x, y), np.array([6.5, 7.5, 8.5, 9.5, 10.5]))
    assert_equal(medianabs(x, y, axis=1), np.array([1.0, 6.0, 11.0, 16.0]))

    assert_equal(bias(x, y), np.array([6.5, 7.5, 8.5, 9.5, 10.5]))
    assert_equal(bias(x, y, axis=1), np.array([1.0, 6.0, 11.0, 16.0]))

    assert_equal(medianbias(x, y), np.array([6.5, 7.5, 8.5, 9.5, 10.5]))
    assert_equal(medianbias(x, y, axis=1), np.array([1.0, 6.0, 11.0, 16.0]))

    assert_equal(vare(x, y), np.array([31.25, 31.25, 31.25, 31.25, 31.25]))
    assert_equal(vare(x, y, axis=1), np.array([2.0, 2.0, 2.0, 2.0]))


ics = [aic, aicc, bic, hqic]
ics_sig = [aic_sigma, aicc_sigma, bic_sigma, hqic_sigma]


@pytest.mark.parametrize(("ic", "ic_sig"), list(zip(ics, ics_sig, strict=True)))
def test_ic_equivalence(ic, ic_sig):
    # consistency check

    assert ic(np.array(2), 10, 2).dtype == float
    assert ic_sig(np.array(2), 10, 2).dtype == float

    assert_almost_equal(
        ic(-10.0 / 2.0 * np.log(2.0), 10, 2) / 10, ic_sig(2, 10, 2), decimal=14
    )

    assert_almost_equal(
        ic_sig(np.log(2.0), 10, 2, islog=True), ic_sig(2, 10, 2), decimal=14
    )


def test_ic():
    # test information criteria

    # examples penalty directly from formula
    n = 10
    k = 2
    assert_almost_equal(aic(0, 10, 2), 2 * k, decimal=14)
    # next see Wikipedia
    assert_almost_equal(
        aicc(0, 10, 2),
        aic(0, n, k) + 2 * k * (k + 1.0) / (n - k - 1.0),
        decimal=14,
    )
    assert_almost_equal(bic(0, 10, 2), np.log(n) * k, decimal=14)
    assert_almost_equal(hqic(0, 10, 2), 2 * np.log(np.log(n)) * k, decimal=14)


@pytest.mark.parametrize("nobs, k", [(3, 2), (3, 5)])
def test_aicc_no_effective_dof(nobs, k):
    # the correction 2 k (k + 1) / (n - k - 1) has a zero or negative
    # denominator, and the documented value is +inf
    assert aicc(-1.5, nobs, k) == np.inf
    assert aicc_sigma(0.7, nobs, k) == np.inf
    # with one more observation, AIC plus the correction (Wikipedia)
    assert_allclose(aicc(-1.5, k + 2, k), 3.0 + 2 * k + 2 * k * (k + 1), rtol=1e-14)


@pytest.mark.parametrize(
    "llf",
    [
        pytest.param(-1.5, id="float"),
        pytest.param(np.array([-1.5, 2.0, -7.0]), id="ndarray"),
        pytest.param(pd.Series([-1.5, 2.0, -7.0], index=["a", "b", "c"]), id="series"),
    ],
)
def test_aicc_no_effective_dof_shape(llf):
    # +inf of the same type and shape as the finite value
    res = aicc(llf, 3, 2)
    finite = aicc(llf, 10, 2)
    assert type(res) is type(finite)
    assert np.shape(res) == np.shape(llf)
    assert_equal(np.asarray(res), np.full(np.shape(llf), np.inf))
    if isinstance(llf, pd.Series):
        pd.testing.assert_index_equal(res.index, llf.index)


def test_iqr_axis():
    rs = np.random.RandomState(32893190)
    x1 = rs.standard_normal((100, 100))
    x2 = rs.standard_normal((100, 100))
    ax_none = iqr(x1, x2, axis=None)
    ax_none_direct = iqr(x1.ravel(), x2.ravel())
    assert_equal(ax_none, ax_none_direct)

    ax_0 = iqr(x1, x2, axis=0)
    assert ax_0.shape == (100,)
    ax_0_direct = [iqr(x1[:, i], x2[:, i]) for i in range(100)]
    assert_almost_equal(ax_0, np.array(ax_0_direct))

    ax_1 = iqr(x1, x2, axis=1)
    assert ax_1.shape == (100,)
    ax_1_direct = [iqr(x1[i, :], x2[i, :]) for i in range(100)]
    assert_almost_equal(ax_1, np.array(ax_1_direct))

    assert any(ax_0 != ax_1)


@pytest.mark.parametrize(
    "shape1, shape2, axis",
    [
        pytest.param((1,), (21,), 0, id="x1-length-1"),
        pytest.param((), (21,), 0, id="x1-scalar"),
        pytest.param((21,), (), 0, id="x2-scalar"),
        pytest.param((1, 3), (21, 3), 0, id="x1-row-axis0"),
        pytest.param((21, 1), (21, 3), 0, id="x1-column-axis0"),
        pytest.param((21, 3), (3,), 0, id="x2-1d-axis0"),
        pytest.param((4, 1), (4, 21), 1, id="x1-column-axis1"),
        pytest.param((4, 1), (1, 21), 1, id="both-broadcast-axis1"),
        pytest.param((1, 3), (7, 3), None, id="x1-row-axis-none"),
        pytest.param((7, 1), (7, 3), None, id="x1-column-axis-none"),
    ],
)
def test_iqr_broadcast(shape1, shape2, axis):
    # the quartiles are those of the broadcast difference, GH 10757
    rs = np.random.RandomState(9876789)
    x1 = rs.standard_normal(shape1)
    x2 = rs.standard_normal(shape2)
    b1, b2 = np.broadcast_arrays(x1, x2)
    # same shape, so that this does not depend on broadcasting in iqr
    expected = iqr(b1.copy(), b2.copy(), axis=axis)
    res = iqr(x1, x2, axis=axis)
    assert_equal(res, expected)
    assert np.all(res > 0)

    # independent check: the quartiles of n = 21 sorted errors are the 0-based
    # order statistics round((n - 1) * 0.25) = 5 and round((n - 1) * 0.75) = 15
    if axis is None:
        err = np.sort((b1 - b2).ravel())
        assert err.shape == (21,)
        q1, q3 = err[5], err[15]
    else:
        err = np.sort(b1 - b2, axis=axis)
        assert err.shape[axis] == 21
        q1, q3 = np.take(err, 5, axis=axis), np.take(err, 15, axis=axis)
    assert_equal(res, q3 - q1)


@contextmanager
def empty_input_warnings(measure):
    # numpy warns for the mean or the variance of an empty array
    if measure in (iqr, maxabs):
        yield
        return
    first = "Degrees of freedom <= 0" if measure is vare else "Mean of empty slice"
    with ExitStack() as stack:
        stack.enter_context(pytest.warns(RuntimeWarning, match=first))
        if measure is not rmspe:
            # divide of the sum by the zero count, the message depends on the shape
            stack.enter_context(
                warns_or_none(RuntimeWarning, match="invalid value encountered")
            )
        yield


@pytest.mark.parametrize(
    "measure",
    [bias, iqr, maxabs, meanabs, medianabs, medianbias, mse, rmse, rmspe, vare],
)
def test_measures_empty_input(measure):
    # maxabs and iqr used to raise on an empty input, np.max because it has no
    # identity element and iqr because it indexes into the sorted differences,
    # while every other measure here returned nan.
    empty = np.empty(0)

    with empty_input_warnings(measure):
        res = measure(empty, empty)
    assert np.isnan(res)


@pytest.mark.parametrize(
    "measure",
    [bias, iqr, maxabs, meanabs, medianabs, medianbias, mse, rmse, rmspe, vare],
)
def test_measures_empty_input_keeps_axis_shape(measure):
    # reducing over an empty axis drops that axis and keeps the rest, so a
    # (0, 3) input reduces to three nans rather than a scalar
    empty = np.empty((0, 3))

    with empty_input_warnings(measure):
        res = measure(empty, empty)
    assert_equal(res, np.full(3, np.nan))


def test_stde():
    # stde is std(x1 - x2, ddof, axis); check both against a direct
    # hand-computable formula and against the (separately tested) vare,
    # since variance is standard deviation squared
    x1 = np.array([1.0, 2.0, 3.0, 4.0])
    x2 = np.array([2.0, 2.0, 2.0, 2.0])
    diff = x1 - x2

    expected_pop = np.sqrt(np.mean((diff - diff.mean()) ** 2))
    assert_almost_equal(stde(x1, x2), expected_pop, decimal=14)
    assert_almost_equal(stde(x1, x2, ddof=0), np.std(diff, ddof=0), decimal=14)

    expected_sample = np.sqrt(np.sum((diff - diff.mean()) ** 2) / (len(diff) - 1))
    assert_almost_equal(stde(x1, x2, ddof=1), expected_sample, decimal=14)

    assert_almost_equal(stde(x1, x2, ddof=1) ** 2, vare(x1, x2, ddof=1), decimal=14)


def test_stde_axis():
    rs = np.random.RandomState(32893190)
    x1 = rs.standard_normal((6, 4))
    x2 = rs.standard_normal((6, 4))

    assert_almost_equal(stde(x1, x2, axis=0) ** 2, vare(x1, x2, axis=0), decimal=14)
    assert_almost_equal(stde(x1, x2, axis=1) ** 2, vare(x1, x2, axis=1), decimal=14)
    assert_equal(stde(x1, x2, axis=0).shape, (4,))
    assert_equal(stde(x1, x2, axis=1).shape, (6,))


@pytest.mark.parametrize("axis, expected_shape", [(0, (1, 3)), (-1, (10, 1))])
def test_iqr_keeps_singleton_dimensions(axis, expected_shape):
    # The singleton dimension that is not reduced used to be squeezed away
    rng = np.random.default_rng(35130)
    x1 = rng.standard_normal((10, 1, 3))
    x2 = rng.standard_normal((10, 1, 3))
    res = iqr(x1, x2, axis=axis)
    assert res.shape == expected_shape
    expected = iqr(x1[:, 0], x2[:, 0], axis=0 if axis == 0 else -1)
    assert_allclose(res, np.expand_dims(expected, 1 if axis == -1 else 0), rtol=1e-14)


@pytest.mark.parametrize(
    "dtype, x1, x2",
    [
        pytest.param(
            np.int16, [1000, 2000, 3000], [1000, 1000, 1000], id="int16"
        ),
        pytest.param(np.uint8, [1, 2, 3], [3, 2, 1], id="uint8"),
        pytest.param(
            np.bool_, [True, False, True], [False, False, True], id="bool"
        ),
    ],
)
@pytest.mark.parametrize(
    "measure",
    [bias, iqr, maxabs, meanabs, medianabs, medianbias, mse, rmse, rmspe, vare, stde],
)
def test_measures_narrow_integer_input(measure, dtype, x1, x2):
    # The difference, or its square, used to be computed in the input dtype,
    # so it wrapped around for narrow integer types, GH 11500
    x1 = np.array(x1, dtype=dtype)
    x2 = np.array(x2, dtype=dtype)
    expected = measure(x1.astype(np.float64), x2.astype(np.float64))
    res = measure(x1, x2)
    assert_allclose(res, expected, rtol=1e-14)
    assert np.asarray(res).dtype == np.float64


@pytest.mark.filterwarnings("ignore:the matrix subclass")
def test_rmspe_matrix_input():
    # array_like converts a subclass to an ndarray, as np.asarray does, so the
    # flat iterator of a 2-D matrix no longer raises, GH 11502
    x1 = np.matrix([[1.0, 2.0], [3.0, 4.0]])
    x2 = np.matrix([[1.5, 2.5], [3.5, 4.5]])
    expected = rmspe(np.asarray(x1), np.asarray(x2))
    assert_equal(rmspe(x1, x2), expected)
