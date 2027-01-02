"""
Test functions for models.tools
"""

from statsmodels.compat.pandas import assert_frame_equal, assert_series_equal
from statsmodels.compat.python import lrange

import itertools
import warnings

import numpy as np
from numpy.testing import (
    assert_allclose,
    assert_almost_equal,
    assert_array_equal,
    assert_equal,
    assert_string_equal,
)
import pandas as pd
import pytest

from statsmodels.datasets import longley
from statsmodels.emplike.originregress import ELOriginRegress
from statsmodels.regression.linear_model import OLS
from statsmodels.stats.oaxaca import OaxacaBlinder
from statsmodels.tools import tools
from statsmodels.tools.sm_exceptions import InfeasibleTestError
from statsmodels.tools.tools import pinv_extended
from statsmodels.tsa.arima.estimators.gls import gls
from statsmodels.tsa.arima.estimators.statespace import statespace
from statsmodels.tsa.stattools import grangercausalitytests, leybourne


@pytest.mark.parametrize(
    "value, expected",
    [
        pytest.param("café", "café", id="str"),
        # latin1 maps every byte to the code point with the same value
        pytest.param(b"caf\xe9", "café", id="bytes"),
        pytest.param(12, "12", id="int"),
        pytest.param(None, "None", id="none"),
    ],
)
def test_asstr2(value, expected):
    with pytest.warns(FutureWarning, match="asstr2 is deprecated") as record:
        out = tools.asstr2(value)
    # the warning points at the caller
    assert record[0].filename == __file__
    assert type(out) is str
    assert out == expected


class TestTools:
    def test_add_constant_list(self):
        x = lrange(1, 5)
        x = tools.add_constant(x)
        y = np.asarray([[1, 1, 1, 1], [1, 2, 3, 4.0]]).T
        assert_equal(x, y)

    def test_add_constant_1d(self):
        x = np.arange(1, 5)
        x = tools.add_constant(x)
        y = np.asarray([[1, 1, 1, 1], [1, 2, 3, 4.0]]).T
        assert_equal(x, y)

    def test_add_constant_has_constant1d(self):
        x1d = np.ones(5)
        x = tools.add_constant(x1d, has_constant="skip")
        assert_equal(x, np.ones((5, 1)))

        with pytest.raises(ValueError, match="Column\\(s\\) 0 are constant"):
            tools.add_constant(x, has_constant="raise")
        with pytest.raises(ValueError, match="data is constant"):
            tools.add_constant(x1d, has_constant="raise")

        assert_equal(tools.add_constant(x, has_constant="add"), np.ones((5, 2)))

    def test_add_constant_has_constant2d(self):
        x = np.asarray([[1, 1, 1, 1], [1, 2, 3, 4.0]]).T
        y = tools.add_constant(x, has_constant="skip")
        assert_equal(x, y)

        with pytest.raises(ValueError, match="Column\\(s\\) 0 are constant"):
            tools.add_constant(x, has_constant="raise")

        assert_equal(
            tools.add_constant(x, has_constant="add"),
            np.column_stack((np.ones(4), x)),
        )

    @pytest.mark.parametrize(
        "has_constant, expected",
        [
            ("Skip", [[2.0]] * 3),
            ("ADD", [[1.0, 2.0]] * 3),
            ("Raise", None),
        ],
    )
    def test_add_constant_has_constant_case(self, has_constant, expected):
        # has_constant is not case-sensitive, as in add_trend, which
        # add_constant uses for pandas input
        x = np.full(3, 2.0)
        for data in (x, pd.Series(x)):
            if expected is None:
                with pytest.raises(ValueError, match="constant"):
                    tools.add_constant(data, has_constant=has_constant)
            else:
                out = tools.add_constant(data, has_constant=has_constant)
                assert_equal(np.asarray(out), np.array(expected))

    @pytest.mark.parametrize(
        "data",
        [
            pytest.param(np.full(3, 2.0), id="constant-ndarray"),
            pytest.param(pd.Series(np.arange(3.0)), id="series"),
        ],
    )
    @pytest.mark.parametrize(
        "has_constant, error",
        [("bad", ValueError), (True, TypeError)],
    )
    def test_add_constant_has_constant_invalid(self, data, has_constant, error):
        with pytest.raises(error, match="has_constant must be"):
            tools.add_constant(data, has_constant=has_constant)

    @pytest.mark.parametrize("data", [np.arange(3.0), np.eye(3), [[0.0], [1.0]]])
    @pytest.mark.parametrize(
        "has_constant, error",
        [
            ("bad", "ValueError"),
            (True, "TypeError"),
            (False, "TypeError"),
        ],
    )
    def test_add_constant_has_constant_no_effect(self, data, has_constant, error):
        # without a constant column, has_constant does not change the result
        match = f"has_constant=.* is deprecated and will raise a {error}"
        with pytest.warns(FutureWarning, match=match) as record:
            result = tools.add_constant(data, has_constant=has_constant)
        assert record[0].filename == __file__
        assert_equal(result, tools.add_constant(data, has_constant="add"))

    @pytest.mark.parametrize(
        "data",
        [
            pytest.param(np.full(3, 2.0), id="1d"),
            pytest.param(np.column_stack([np.arange(3.0), np.ones(3)]), id="2d"),
            pytest.param([[1.0, 0.0], [1.0, 1.0]], id="list"),
            pytest.param(pd.Series(np.full(3, 2.0), name="x"), id="series"),
            pytest.param(
                pd.DataFrame({"x": [1.0, 2.0, 3.0], "const": 1.0}), id="frame"
            ),
        ],
    )
    @pytest.mark.parametrize("prepend", [True, False])
    def test_add_constant_skip_warns(self, data, prepend):
        match = "already has a constant column, so no constant was added"
        with pytest.warns(UserWarning, match=match) as record:
            out = tools.add_constant(data, prepend=prepend)
        # the warning points at the caller
        assert record[0].filename == __file__
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            expected = tools.add_constant(data, prepend=prepend, has_constant="skip")
        if isinstance(data, (pd.Series, pd.DataFrame)):
            assert_frame_equal(out, expected)
        else:
            assert_equal(out, expected)

    @pytest.mark.parametrize(
        "data",
        [
            np.arange(3.0),
            np.zeros((3, 2)),
            pd.Series(np.arange(3.0)),
            pd.DataFrame({"x": [0.0, 0.0, 0.0], "y": ["a", "b", "c"]}),
        ],
    )
    def test_add_constant_added_no_warning(self, data):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            out = tools.add_constant(data)
        assert_equal(np.asarray(out)[:, 0], np.ones(3))

    @pytest.mark.parametrize(
        "caller",
        ["arima_gls", "arima_statespace", "granger", "leybourne", "oaxaca", "origin"],
    )
    def test_add_constant_internal_callers_silent(self, caller):
        # functions that add a constant to data of the user, which can have a
        # constant column, do not pass the warning of add_constant on
        rng = np.random.default_rng(12345)
        y = rng.standard_normal(60)
        exog = np.column_stack([np.ones(60), rng.standard_normal(60)])
        with warnings.catch_warnings():
            warnings.filterwarnings("error", "data already has a constant column")
            if caller == "arima_gls":
                gls(y, exog=exog, order=(1, 0, 0))
            elif caller == "arima_statespace":
                statespace(y, exog=exog, order=(1, 0, 0))
            elif caller == "granger":
                data = np.column_stack([y, np.ones(60)])
                with pytest.raises(InfeasibleTestError, match="constant values"):
                    grangercausalitytests(data, 1)
            elif caller == "leybourne":
                # the differences of a linear trend are constant
                leybourne(np.arange(50.0), regression="ct")
            elif caller == "oaxaca":
                group = np.repeat([0.0, 1.0], 30)
                x = np.column_stack([group, exog])
                OaxacaBlinder(y, x, 0, hasconst=False).two_fold()
            else:
                ELOriginRegress(y, exog).fit()

    def test_add_constant_series(self):
        s = pd.Series([1.0, 2.0, 3.0])
        output = tools.add_constant(s)
        expected = pd.Series([1.0, 1.0, 1.0], name="const")
        assert_series_equal(expected, output["const"])

    def test_add_constant_dataframe(self):
        df = pd.DataFrame([[1.0, "a", 4], [2.0, "bc", 9], [3.0, "def", 16]])
        output = tools.add_constant(df)
        expected = pd.Series([1.0, 1.0, 1.0], name="const")
        assert_series_equal(expected, output["const"])
        dfc = df.copy()
        dfc.insert(0, "const", np.ones(3))
        assert_frame_equal(dfc, output)

    def test_add_constant_zeros(self):
        a = np.zeros(100)
        output = tools.add_constant(a)
        assert_equal(output[:, 0], np.ones(100))

        s = pd.Series([0.0, 0.0, 0.0])
        output = tools.add_constant(s)
        expected = pd.Series([1.0, 1.0, 1.0], name="const")
        assert_series_equal(expected, output["const"])

        df = pd.DataFrame([[0.0, "a", 4], [0.0, "bc", 9], [0.0, "def", 16]])
        output = tools.add_constant(df)
        dfc = df.copy()
        dfc.insert(0, "const", np.ones(3))
        assert_frame_equal(dfc, output)

        df = pd.DataFrame([[1.0, "a", 0], [0.0, "bc", 0], [0.0, "def", 0]])
        output = tools.add_constant(df)
        dfc = df.copy()
        dfc.insert(0, "const", np.ones(3))
        assert_frame_equal(dfc, output)

    def test_add_constant_3d(self):
        with pytest.raises(ValueError, match="Only implemented for 2-dimensional"):
            tools.add_constant(np.ones((4, 2, 2)))

    @pytest.mark.parametrize(
        "x",
        [
            pytest.param(np.array([True, False, True, True]), id="1d"),
            pytest.param(np.array([[True, False], [False, False], [True, True]]), id="2d"),
        ],
    )
    def test_add_constant_bool(self, x):
        out = tools.add_constant(x)
        expected = np.column_stack([np.ones(x.shape[0]), x.astype(np.float64)])
        assert_equal(out, expected)

    def test_add_constant_bool_constant(self):
        # a column that is all True is a constant, as a column of ones is
        x = np.ones(3, dtype=bool)
        with pytest.warns(UserWarning, match="no constant was added"):
            out = tools.add_constant(x)
        assert_equal(out, x[:, None])
        with pytest.raises(ValueError, match="data is constant"):
            tools.add_constant(x, has_constant="raise")

    def test_drop_missing(self):
        _y = np.array([[1.0, 2.0, np.nan], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]])
        # axis=1 looks for missing values across the columns of each row, so
        # the row holding the nan is dropped
        assert_almost_equal(
            tools.drop_missing(_y, axis=1),
            np.array([[4.0, 5.0, 6.0], [7.0, 8.0, 9.0]]),
        )
        # axis=0 looks across the rows of each column, so the column holding
        # the nan is dropped instead
        assert_almost_equal(
            tools.drop_missing(_y, axis=0),
            np.array([[1.0, 2.0], [4.0, 5.0], [7.0, 8.0]]),
        )

    def test_drop_missing_x(self):
        _y = np.array([[1.0, 2.0], [3.0, np.nan], [5.0, 6.0]])
        _x = np.array([[1.0, np.nan], [1.0, 1.0], [1.0, 1.0]])
        y, x = tools.drop_missing(_y, _x, axis=0)
        assert_almost_equal(y, np.array([[1.0], [3.0], [5.0]]))
        assert_almost_equal(x, np.array([[1.0], [1.0], [1.0]]))

        # axis=1 with two variables: a row is dropped if either _y or _x
        # is missing anywhere in that row
        _y = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
        _x = np.array([[1.0, 1.0], [1.0, np.nan], [1.0, 1.0]])
        y, x = tools.drop_missing(_y, _x, axis=1)
        assert_almost_equal(y, np.array([[1.0, 2.0], [5.0, 6.0]]))
        assert_almost_equal(x, np.array([[1.0, 1.0], [1.0, 1.0]]))

    def test_drop_missing_1d(self):
        # 1d inputs are columns, so an observation is an element
        _y = [1.0, np.nan, 3.0, 4.0]
        assert_equal(tools.drop_missing(_y), np.array([[1.0], [3.0], [4.0]]))

        _x = pd.Series([2.0, 3.0, 4.0, np.nan])
        y, x = tools.drop_missing(_y, _x)
        assert_equal(y, np.array([[1.0], [3.0]]))
        assert_equal(x, np.array([[2.0], [4.0]]))

    @pytest.mark.parametrize("axis", [1, -1, 0, -2])
    def test_drop_missing_axis(self, axis):
        # a negative axis used to raise an AxisError
        _y = np.array([[1.0, 2.0, np.nan], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]])
        _x = np.array([[1.0, 1.0, 1.0], [1.0, 1.0, 1.0], [np.nan, 1.0, 1.0]])
        if axis in (1, -1):
            # rows with a nan anywhere in y (and x) are dropped
            expected, expected_y, expected_x = _y[[1, 2]], _y[[1]], _x[[1]]
        else:
            # columns with a nan anywhere in y (and x) are dropped
            expected, expected_y, expected_x = _y[:, :2], _y[:, [1]], _x[:, [1]]
        assert_equal(tools.drop_missing(_y, axis=axis), expected)
        y, x = tools.drop_missing(_y, _x, axis=axis)
        assert_equal(y, expected_y)
        assert_equal(x, expected_x)

    def test_drop_missing_scalar(self):
        # a scalar is one observation of one variable
        assert_array_equal(tools.drop_missing(2.0), [[2.0]])
        assert tools.drop_missing(np.nan).shape == (0, 1)

    def test_drop_missing_nullable(self, nullable_dtype):
        data = pd.DataFrame([[1.0, 2.0], [np.nan, 1.0], [3.0, 4.0]])
        data = data.astype(nullable_dtype)
        expected = [[1.0, 2.0], [3.0, 4.0]]
        for result in [tools.drop_missing(data), *tools.drop_missing(data, data)]:
            assert result.dtype == np.float64
            assert_array_equal(result, expected)

    def test_drop_missing_none(self):
        with pytest.raises(TypeError, match="y must be array_like, not None"):
            tools.drop_missing(None)

    @pytest.mark.parametrize("axis", [2, -3])
    def test_drop_missing_axis_out_of_range(self, axis):
        with pytest.raises(np.exceptions.AxisError):
            tools.drop_missing(np.ones((3, 2)), axis=axis)

    def test_recipr(self):
        X = np.array([[2, 1], [-1, 0]])
        Y = tools.recipr(X)
        assert_almost_equal(Y, np.array([[0.5, 1], [0, 0]]))

    def test_recipr0(self):
        X = np.array([[2, 1], [-4, 0]])
        Y = tools.recipr0(X)
        assert_almost_equal(Y, np.array([[0.5, 1], [-0.25, 0]]))

    def test_extendedpinv(self):
        rs = np.random.RandomState(4783891)
        X = rs.standard_normal((40, 10))
        np_inv = np.linalg.pinv(X)
        np_sing_vals = np.linalg.svd(X, 0, 0)
        sm_inv, sing_vals = pinv_extended(X)
        assert_almost_equal(np_inv, sm_inv)
        assert_almost_equal(np_sing_vals, sing_vals)

    def test_extendedpinv_singular(self):
        rs = np.random.RandomState(4783893)
        X = rs.standard_normal((40, 10))
        X[:, 5] = X[:, 1] + X[:, 3]
        np_inv = np.linalg.pinv(X)
        np_sing_vals = np.linalg.svd(X, 0, 0)
        sm_inv, sing_vals = pinv_extended(X)
        assert_almost_equal(np_inv, sm_inv)
        assert_almost_equal(np_sing_vals, sing_vals)

    def test_fullrank(self):
        import warnings

        rs = np.random.RandomState(4783895)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            X = rs.standard_normal((40, 10))
            X[:, 0] = X[:, 1] + X[:, 2]

            Y = tools.fullrank(X)
            assert_equal(Y.shape, (40, 9))

            X[:, 5] = X[:, 3] + X[:, 4]
            Y = tools.fullrank(X)
            assert_equal(Y.shape, (40, 8))
            warnings.simplefilter("ignore")

    @pytest.mark.parametrize("r", [None, 3, 2])
    def test_fullrank_span(self, r):
        rng = np.random.default_rng(4783895)
        base = rng.standard_normal((20, 3))
        x = np.column_stack([base, base[:, 0] - 2.0 * base[:, 2]])
        y = tools.fullrank(x, r=r)
        # r is the rank of x, 3, if it is not given
        k = 3 if r is None else r
        assert_equal(y.shape, (20, k))
        # orthonormal columns; atol because the entries that are zero are
        # zero only up to rounding, here and below
        assert_allclose(y.T @ y, np.eye(k), rtol=1e-12, atol=1e-12)
        # that span the leading k left singular vectors of x, the
        # eigenvectors of x x' with the k largest eigenvalues
        evecs = np.linalg.eigh(x @ x.T)[1][:, ::-1][:, :k]
        assert_allclose(y @ y.T, evecs @ evecs.T, rtol=1e-8, atol=1e-10)
        if k == 3:
            # the column space of x, which the projection leaves unchanged
            assert_allclose(y @ (y.T @ x), x, rtol=1e-10, atol=1e-10)

    def test_clean0(self):
        rng = np.random.default_rng(3352)
        a, b = rng.standard_normal((2, 5))
        zero = np.zeros(5)
        out = tools.clean0(np.column_stack([zero, a, zero, zero, b]))
        # the columns that are not all zero, in their order, copied
        assert_equal(out, np.column_stack([a, b]))

    @pytest.mark.parametrize(
        "matrix, expected",
        [
            # a matrix of zeros keeps its rows
            pytest.param(np.zeros((3, 2)), np.zeros((3, 0)), id="zeros"),
            # values whose squares underflow to zero are not zero
            pytest.param(
                np.array([[1e-170, 0.0], [-1e-170, 0.0]]),
                np.array([[1e-170], [-1e-170]]),
                id="tiny",
            ),
            # a column with a zero or with negative values only is kept
            pytest.param(
                np.array([[0.0, -1.0, 0.0], [2.0, -3.0, 0.0]]),
                np.array([[0.0, -1.0], [2.0, -3.0]]),
                id="partly-zero-negative",
            ),
        ],
    )
    def test_clean0_edge_cases(self, matrix, expected):
        out = tools.clean0(matrix)
        assert_equal(out.shape, expected.shape)
        assert_equal(out, expected)


def test_estimable():
    rng = np.random.RandomState(20120713)
    N, P = (40, 10)
    X = rng.normal(size=(N, P))
    C = rng.normal(size=(1, P))
    isestimable = tools.isestimable
    assert isestimable(C, X)
    assert isestimable(np.eye(P), X)
    for row in np.eye(P):
        assert isestimable(row, X)
    X = np.ones((40, 2))
    assert isestimable([1, 1], X)
    assert not isestimable([1, 0], X)
    assert not isestimable([0, 1], X)
    assert not isestimable(np.eye(2), X)
    halfX = rng.normal(size=(N, 5))
    X = np.hstack([halfX, halfX])
    assert not isestimable(np.hstack([np.eye(5), np.zeros((5, 5))]), X)
    assert not isestimable(np.hstack([np.zeros((5, 5)), np.eye(5)]), X)
    assert isestimable(np.hstack([np.eye(5), np.eye(5)]), X)
    # Test array_like for design
    XL = X.tolist()
    assert isestimable(np.hstack([np.eye(5), np.eye(5)]), XL)
    # Test ValueError for incorrect number of columns
    X = rng.normal(size=(N, 5))
    for n in range(1, 4):
        with pytest.raises(ValueError):
            isestimable(np.ones((n,)), X)
    with pytest.raises(ValueError):
        isestimable(np.eye(4), X)


@pytest.mark.parametrize(
    "method, expected",
    [("QR", 2), ("Qr", 2), ("SVD", 1), ("IP", 1)],
)
def test_matrix_rank_method_case(method, expected):
    # The pivoted R of m has the absolute diagonal sqrt(1 + 1e-6) and
    # 1e-3 / sqrt(1 + 1e-6), both above tol. The singular values of m are
    # about sqrt(2) and 1e-3 / sqrt(2), and the eigenvalues of the inner
    # product of the normalized columns about 2 and 5e-7, one above tol.
    m = np.array([[1.0, 1.0], [0.0, 1e-3]])
    assert tools.matrix_rank(m, tol=8e-4, method=method) == expected


@pytest.mark.parametrize("method", ["ip", "qr", "svd"])
def test_matrix_rank_no_columns(method):
    assert tools.matrix_rank(np.empty((5, 0)), method=method) == 0


def test_matrix_rank_method_invalid():
    with pytest.raises(ValueError, match="method must be one of"):
        tools.matrix_rank(np.eye(2), method="bogus")


@pytest.mark.parametrize("method", ["ip", "qr", "svd"])
def test_matrix_rank_column_order(method):
    # the rank of a matrix is a property of its column space, so it does not
    # depend on the order the columns are given in. The regressor here is
    # measured on a much larger scale than the intercept, which is the case
    # that separates a tolerance taken from the leading diagonal element of
    # the R matrix from one taken from the largest.
    x = 1e3 * np.arange(1.0, 41.0) / 7.0
    exog = np.column_stack((np.ones(40), x, 2.0 * x))

    for cols in itertools.permutations(range(exog.shape[1])):
        rank = tools.matrix_rank(exog[:, list(cols)], method=method)
        assert_equal(rank, 2, err_msg=f"column order {cols}")


@pytest.mark.parametrize("method", ["qr", "svd"])
@pytest.mark.parametrize("tol, expected", [(None, 3), (1e-5, 2), (1e-2, 1)])
def test_matrix_rank_tol(method, tol, expected):
    # the singular values of a diagonal matrix, and the absolute diagonal of
    # its column-pivoted R, are the absolute diagonal elements
    m = np.diag([1e-3, -1.0, 1e-8])
    assert tools.matrix_rank(m, tol=tol, method=method) == expected


def test_pandas_const_series():
    dta = longley.load_pandas()
    series = dta.exog["GNP"]
    series = tools.add_constant(series, prepend=False)
    assert_string_equal("const", series.columns[1])
    assert_equal(series.var(axis=0).iloc[1], 0)


def test_pandas_const_series_prepend():
    dta = longley.load_pandas()
    series = dta.exog["GNP"]
    series = tools.add_constant(series, prepend=True)
    assert_string_equal("const", series.columns[0])
    assert_equal(series.var(axis=0).iloc[0], 0)


def test_pandas_const_df():
    dta = longley.load_pandas().exog
    dta = tools.add_constant(dta, prepend=False)
    assert_string_equal("const", dta.columns[-1])
    assert_equal(dta.var(axis=0).iloc[-1], 0)


def test_pandas_const_df_prepend():
    dta = longley.load_pandas().exog
    # regression test for #1025
    dta["UNEMP"] /= dta["UNEMP"].std()
    dta = tools.add_constant(dta, prepend=True)
    assert_string_equal("const", dta.columns[0])
    assert_equal(dta.var(axis=0).iloc[0], 0)


@pytest.mark.parametrize(
    "a, b, expected",
    [
        # nan * 0 = 0
        pytest.param([1.0, np.nan], [2.0, 0.0], 2.0, id="1d-nan-zero"),
        # nan * x = nan if x != 0
        pytest.param([1.0, np.nan], [2.0, 3.0], np.nan, id="1d-nan-nonzero"),
        pytest.param([1.0, 4.0], [2.0, 0.5], 4.0, id="1d"),
        pytest.param(
            [[np.nan, 1.0], [2.0, 3.0]], [0.0, 1.0], [1.0, 3.0], id="2d-1d-nan-zero"
        ),
        pytest.param(
            [[np.nan, 1.0], [2.0, 3.0]], [1.0, 0.0], [np.nan, 2.0], id="2d-1d-nan"
        ),
    ],
)
def test_nan_dot_vector(a, b, expected):
    a, b = np.array(a), np.array(b)
    res = tools.nan_dot(a, b)
    # the type and shape np.dot gives, a scalar for two 1d arrays
    assert type(res) is type(np.dot(a, b))
    # products of small integers are exact
    assert_equal(res, np.array(expected))


class TestNanDot:
    @classmethod
    def setup_class(cls):
        nan = np.nan
        cls.mx_1 = np.array([[nan, 1.0], [2.0, 3.0]])
        cls.mx_2 = np.array([[nan, nan], [2.0, 3.0]])
        cls.mx_3 = np.array([[0.0, 0.0], [0.0, 0.0]])
        cls.mx_4 = np.array([[1.0, 0.0], [1.0, 0.0]])
        cls.mx_5 = np.array([[0.0, 1.0], [0.0, 1.0]])
        cls.mx_6 = np.array([[1.0, 2.0], [3.0, 4.0]])

    def test_11(self):
        test_res = tools.nan_dot(self.mx_1, self.mx_1)
        expected_res = np.array([[np.nan, np.nan], [np.nan, 11.0]])
        assert_array_equal(test_res, expected_res)

    def test_12(self):
        nan = np.nan
        test_res = tools.nan_dot(self.mx_1, self.mx_2)
        expected_res = np.array([[nan, nan], [nan, nan]])
        assert_array_equal(test_res, expected_res)

    def test_13(self):
        test_res = tools.nan_dot(self.mx_1, self.mx_3)
        expected_res = np.array([[0.0, 0.0], [0.0, 0.0]])
        assert_array_equal(test_res, expected_res)

    def test_14(self):
        nan = np.nan
        test_res = tools.nan_dot(self.mx_1, self.mx_4)
        expected_res = np.array([[nan, 0.0], [5.0, 0.0]])
        assert_array_equal(test_res, expected_res)

    def test_41(self):
        nan = np.nan
        test_res = tools.nan_dot(self.mx_4, self.mx_1)
        expected_res = np.array([[nan, 1.0], [nan, 1.0]])
        assert_array_equal(test_res, expected_res)

    def test_23(self):
        test_res = tools.nan_dot(self.mx_2, self.mx_3)
        expected_res = np.array([[0.0, 0.0], [0.0, 0.0]])
        assert_array_equal(test_res, expected_res)

    def test_32(self):
        test_res = tools.nan_dot(self.mx_3, self.mx_2)
        expected_res = np.array([[0.0, 0.0], [0.0, 0.0]])
        assert_array_equal(test_res, expected_res)

    def test_24(self):
        nan = np.nan
        test_res = tools.nan_dot(self.mx_2, self.mx_4)
        expected_res = np.array([[nan, 0.0], [5.0, 0.0]])
        assert_array_equal(test_res, expected_res)

    def test_25(self):
        nan = np.nan
        test_res = tools.nan_dot(self.mx_2, self.mx_5)
        expected_res = np.array([[0.0, nan], [0.0, 5.0]])
        assert_array_equal(test_res, expected_res)

    def test_66(self):
        test_res = tools.nan_dot(self.mx_6, self.mx_6)
        expected_res = np.array([[7.0, 10.0], [15.0, 22.0]])
        assert_array_equal(test_res, expected_res)


@pytest.mark.parametrize("axis", [0, 1, 2, -1])
def test_unsqueeze(axis):
    rng = np.random.default_rng(3401)
    x = rng.standard_normal((3, 4, 5))
    m = tools.unsqueeze(x.mean(axis), axis, x.shape)
    expected = x.mean(axis, keepdims=True)
    assert_equal(m.shape, expected.shape)
    assert_allclose(m, expected, rtol=1e-14)


def test_maybe_unwrap_results():
    rng = np.random.default_rng(1915)
    res = OLS(rng.standard_normal(10), np.ones(10)).fit()
    unwrapped = res._results
    assert unwrapped is not res
    assert tools.maybe_unwrap_results(res) is unwrapped
    # a results instance that is not wrapped is returned as it is
    assert tools.maybe_unwrap_results(unwrapped) is unwrapped


class TestEnsure2d:
    @classmethod
    def setup_class(cls):
        x = np.arange(400.0).reshape((100, 4))
        cls.df = pd.DataFrame(x, columns=["a", "b", "c", "d"])
        cls.series = cls.df.iloc[:, 0]
        cls.ndarray = x

    def test_enfore_numpy(self):
        results = tools._ensure_2d(self.df, True)
        assert_array_equal(results[0], self.ndarray)
        assert_array_equal(results[1], self.df.columns)
        results = tools._ensure_2d(self.series, True)
        assert_array_equal(results[0], self.ndarray[:, [0]])
        assert_array_equal(results[1], self.df.columns[0])

    def test_pandas(self):
        results = tools._ensure_2d(self.df, False)
        assert_frame_equal(results[0], self.df)
        assert_array_equal(results[1], self.df.columns)

        results = tools._ensure_2d(self.series, False)
        assert_frame_equal(results[0], self.df.iloc[:, [0]])
        assert_equal(results[1], self.df.columns[0])

    def test_numpy(self):
        results = tools._ensure_2d(self.ndarray)
        assert_array_equal(results[0], self.ndarray)
        assert_equal(results[1], None)

        results = tools._ensure_2d(self.ndarray[:, 0])
        assert_array_equal(results[0], self.ndarray[:, [0]])
        assert_equal(results[1], None)

    def test_3d_raises(self):
        x = self.ndarray.reshape((100, 2, 2))
        with pytest.raises(ValueError, match="x must be 1 or 2-dimensional"):
            tools._ensure_2d(x, True)
