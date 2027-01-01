"""
Created on Tue Nov 08 22:28:48 2011

@author: josef
"""

from contextlib import ExitStack, contextmanager
import datetime
import warnings

import numpy as np
from numpy.testing import assert_allclose, assert_almost_equal, assert_equal
import pandas as pd
import pytest
from scipy import sparse

from statsmodels import option_context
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
from statsmodels.tools.sm_exceptions import LabelMatchingWarning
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


# Reference values from R, see results/generate_results_eval_measures.R
Y = np.array([12.1, 8.4, -3.7, 5.2, 9.9, 14.3, -1.8, 7.7, 2.6, 11.5, 4.1, 6.8, 10.4])
Y_HAT = np.array([11.2, 9.1, -3.1, 5.9, 9.2, 15.8, -2.3, 7.1, 3.3, 11.9, 3.2, 7.5, 9.6])


@pytest.mark.parametrize("n, expected", [(5, 1.4), (9, 1.3), (13, 1.400000000000001)])
def test_iqr_r(n, expected):
    # IQR(type = 7), which does not interpolate for n = 1 (mod 4)
    assert_allclose(iqr(Y[:n], Y_HAT[:n]), expected, rtol=1e-12)


@pytest.mark.parametrize("n", range(1, 14))
def test_iqr_nearest(n):
    # For other n, R interpolates and iqr uses the nearest order statistics
    q1, q3 = np.percentile(Y[:n] - Y_HAT[:n], [25, 75], method="nearest")
    assert_allclose(iqr(Y[:n], Y_HAT[:n]), q3 - q1, rtol=1e-12)


def test_rmspe_r():
    # MLmetrics::RMSPE, which is a fraction and not a percentage
    expected = 100 * 0.1505181372487735
    assert_allclose(rmspe(Y, Y_HAT), expected, rtol=1e-12)
    # R gives Inf if y has zeros. They are left out by default, and with zeros=0
    # they only count as observations in the mean.
    y, y_hat = np.append(Y, [0, 0, 0]), np.append(Y_HAT, [1, -1, 2])
    assert_allclose(rmspe(y, y_hat), expected, rtol=1e-12)
    assert_allclose(rmspe(y, y_hat, zeros=0), expected * np.sqrt(13 / 16), rtol=1e-12)


ics = [aic, aicc, bic, hqic]
ics_sig = [aic_sigma, aicc_sigma, bic_sigma, hqic_sigma]


@pytest.mark.parametrize(("ic", "ic_sig"), list(zip(ics, ics_sig, strict=True)))
def test_ic_equivalence(ic, ic_sig):
    # consistency check

    assert type(ic(np.array(2), 10, 2)) is float
    assert type(ic_sig(np.array(2), 10, 2)) is float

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


# Labelled inputs. x2 is paired with x1 by position, with a
# LabelMatchingWarning where matching its index (and the columns of a
# DataFrame) to those of x1 changes the result, and matched with the option
# future.match_labels on. The expected values are those of the inputs put in
# order by hand.
LABEL_FUNCS = [
    mse,
    rmse,
    rmspe,
    maxabs,
    meanabs,
    medianabs,
    bias,
    medianbias,
    vare,
    stde,
    iqr,
]
LABEL_INDEX = pd.Index([f"r{i}" for i in range(25)])
LABEL_PERM = np.random.default_rng(1221).permutation(25)


def _label_values():
    rng = np.random.default_rng(20261221)
    return 3 + rng.standard_normal(25), 3 + rng.standard_normal(25)


def _check_label_warnings(record, count=1):
    found = [w for w in record if issubclass(w.category, LabelMatchingWarning)]
    assert [w.filename for w in found] == [__file__] * count


@pytest.mark.parametrize("option", [False, True])
@pytest.mark.parametrize(
    "case", ["identical", "default index", "array", "list", "length 1"]
)
@pytest.mark.parametrize("func", LABEL_FUNCS)
def test_labels_unchanged(func, case, option):
    x1, x2 = _label_values()
    expected = func(x1, x2)
    s1 = pd.Series(x1, index=LABEL_INDEX)
    s2 = {
        "identical": pd.Series(x2, index=LABEL_INDEX),
        "default index": pd.Series(x2),
        "array": x2,
        "list": list(x2),
        # broadcast, paired by position
        "length 1": pd.Series(x2[:1], index=["r3"]),
    }[case]
    if case == "length 1":
        expected = func(x1, x2[:1])
    with option_context("future.match_labels", option), warnings.catch_warnings():
        warnings.simplefilter("error", LabelMatchingWarning)
        actual = func(s1, s2)
    assert_allclose(actual, expected, rtol=1e-12)


@pytest.mark.parametrize("default", [False, True], ids=["labels", "default index"])
@pytest.mark.parametrize("func", LABEL_FUNCS)
def test_labels_reordered(func, default):
    x1, x2 = _label_values()
    index = None if default else LABEL_INDEX
    s1 = pd.Series(x1, index=index)
    s2 = pd.Series(x2, index=index).iloc[LABEL_PERM]
    positional = func(x1, x2[LABEL_PERM])
    with pytest.warns(LabelMatchingWarning, match=f"{func.__name__} pairs") as rec:
        actual = func(s1, s2)
    _check_label_warnings(rec)
    assert_allclose(actual, positional, rtol=1e-12)
    with option_context("future.match_labels", True):
        actual = func(s1, s2)
    assert_allclose(actual, func(x1, x2), rtol=1e-12)
    if func is not bias:
        # The mean of the differences does not depend on how they are paired
        assert not np.allclose(positional, func(x1, x2))


@pytest.mark.parametrize("func", LABEL_FUNCS)
def test_labels_different(func):
    x1, x2 = _label_values()
    s1 = pd.Series(x1, index=LABEL_INDEX)
    s2 = pd.Series(x2, index=[f"s{i}" for i in range(25)])
    with pytest.warns(LabelMatchingWarning, match="different labels") as rec:
        actual = func(s1, s2)
    _check_label_warnings(rec)
    assert_allclose(actual, func(x1, x2), rtol=1e-12)
    with option_context("future.match_labels", True):
        with pytest.raises(ValueError, match="different labels"):
            func(s1, s2)


@pytest.mark.parametrize("axis", [0, 1, None])
@pytest.mark.parametrize("how", ["rows", "columns", "both"])
@pytest.mark.parametrize("func", [mse, iqr])
def test_labels_dataframes(func, how, axis):
    # The rows and the columns are matched, whatever the axis of the result
    rng = np.random.default_rng(20261221)
    columns = ["a", "b", "c"]
    df1 = pd.DataFrame(rng.standard_normal((25, 3)), LABEL_INDEX, columns)
    df2 = pd.DataFrame(rng.standard_normal((25, 3)), LABEL_INDEX, columns)
    reordered = df2
    if how in ("rows", "both"):
        reordered = reordered.iloc[LABEL_PERM]
    if how in ("columns", "both"):
        reordered = reordered[["c", "a", "b"]]
    positional = func(df1.to_numpy(), reordered.to_numpy(), axis=axis)
    count = 2 if how == "both" else 1
    with pytest.warns(LabelMatchingWarning, match=f"{func.__name__} pairs") as rec:
        actual = func(df1, reordered, axis=axis)
    _check_label_warnings(rec, count)
    assert_allclose(actual, positional, rtol=1e-12)
    expected = func(df1.to_numpy(), df2.to_numpy(), axis=axis)
    with option_context("future.match_labels", True):
        actual = func(df1, reordered, axis=axis)
    assert isinstance(actual, (float, np.ndarray))
    assert_allclose(actual, expected, rtol=1e-12)


def test_labels_dataframe_column_broadcast():
    # A single column is broadcast against the columns, its rows are matched
    rng = np.random.default_rng(20261221)
    df1 = pd.DataFrame(rng.standard_normal((25, 3)), LABEL_INDEX, ["a", "b", "c"])
    col = pd.DataFrame({"z": rng.standard_normal(25)}, index=LABEL_INDEX)
    reordered = col.iloc[LABEL_PERM]
    with pytest.warns(LabelMatchingWarning, match="mse pairs"):
        actual = mse(df1, reordered)
    assert_allclose(actual, mse(df1.to_numpy(), reordered.to_numpy()))
    with option_context("future.match_labels", True):
        actual = mse(df1, reordered)
        assert_allclose(actual, mse(df1.to_numpy(), col.to_numpy()))
        other = df1.set_axis(["x", "y", "z"], axis=1)
        with pytest.raises(ValueError, match="different labels"):
            mse(df1, other)


_DATE_MEASURES = [maxabs, meanabs, medianabs, bias, medianbias, iqr]


@pytest.mark.parametrize("func", _DATE_MEASURES)
@pytest.mark.parametrize(
    "convert",
    [
        lambda days: np.array([datetime.date(2020, 1, d) for d in days], object),
        lambda days: pd.Series([datetime.date(2020, 1, d) for d in days]),
        lambda days: [datetime.datetime(2020, 1, d) for d in days],
        lambda days: np.array([pd.Timestamp(2020, 1, d) for d in days], object),
    ],
    ids=["date", "date-Series", "datetime-list", "Timestamp"],
)
def test_dates_deprecated(func, convert):
    # the result is the timedelta of the result for the day numbers
    x1, x2 = [1, 3, 8, 10, 15], [2, 2, 5, 12, 4]
    with pytest.warns(FutureWarning, match="Dates in object inputs") as record:
        result = func(convert(x1), convert(x2))
    assert record[0].filename == __file__
    expected = func(np.array(x1, dtype=float), np.array(x2, dtype=float))
    assert result / datetime.timedelta(days=1) == expected


@pytest.mark.parametrize("func", _DATE_MEASURES + [mse, rmse, vare, stde])
@pytest.mark.parametrize(
    "x2",
    [
        np.array([datetime.date(2020, 1, 1), None], object),
        np.array([pd.Timestamp(2020, 1, 1), pd.NaT], object),
        np.array([1.0, 2.0]),
        np.array(["a", "b"], object),
    ],
    ids=["None", "NaT", "float", "str"],
)
def test_dates_rejected(func, x2):
    x1 = np.array([datetime.date(2020, 1, 1), datetime.date(2020, 1, 3)], object)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with pytest.raises((TypeError, ValueError)):
            func(x1, x2)


@pytest.mark.parametrize("func", [mse, rmse, vare, stde])
def test_dates_without_a_result_rejected(func):
    # these had no result for dates
    x1 = np.array([datetime.date(2020, 1, 1), datetime.date(2020, 1, 3)], object)
    with pytest.raises(TypeError):
        func(x1, x1[::-1])


_SPARSE_X1 = np.array([[1.0, 2.0], [4.0, 0.0]])
_SPARSE_X2 = np.array([[2.0, 2.0], [2.0, 2.0]])


@pytest.mark.parametrize("axis", [0, 1, None])
@pytest.mark.parametrize(
    "func, cls",
    [(f, sparse.csr_array) for f in [mse, rmse, maxabs, meanabs, bias]]
    + [(f, sparse.csr_matrix) for f in [maxabs, meanabs, bias]],
)
def test_sparse_deprecated(func, cls, axis):
    expected = func(_SPARSE_X1, _SPARSE_X2, axis=axis)
    with pytest.warns(FutureWarning, match="SciPy sparse inputs") as record:
        result = func(cls(_SPARSE_X1), cls(_SPARSE_X2), axis=axis)
    assert record[0].filename == __file__
    assert type(result) is type(expected)
    assert_allclose(result, expected, rtol=1e-15)


@pytest.mark.parametrize(
    "func, x1, x2",
    # ** of a sparse matrix is the matrix power, so these had wrong results
    [(f, sparse.csr_matrix(_SPARSE_X1), sparse.csr_matrix(_SPARSE_X2)) for f in
     [mse, rmse]]
    + [
        (f, sparse.csr_array(_SPARSE_X1), sparse.csr_array(_SPARSE_X2))
        for f in [medianabs, medianbias, vare, stde, iqr]
    ]
    + [
        (f, sparse.csr_array(_SPARSE_X1), _SPARSE_X2)
        for f in [mse, maxabs, meanabs, bias]
    ]
    + [
        (f, sparse.csr_array(_SPARSE_X1), sparse.csr_array(_SPARSE_X2[:1]))
        for f in [mse, maxabs]
    ],
)
def test_sparse_rejected(func, x1, x2):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with pytest.raises(ValueError, match="setting an array element"):
            func(x1, x2)
