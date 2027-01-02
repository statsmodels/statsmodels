from statsmodels.compat.pandas import (
    assert_frame_equal,
    assert_series_equal,
    make_dataframe,
)
from statsmodels.compat.python import PYTHON_IMPL_WASM

import json
import pickle
import subprocess
import sys
import warnings

import numpy as np
from numpy.testing import assert_allclose, assert_equal
import pandas as pd
import pytest

from statsmodels import option_context
from statsmodels.base import data as sm_data
from statsmodels.datasets import macrodata
from statsmodels.discrete.count_model import ZeroInflatedPoisson
from statsmodels.discrete.discrete_model import Logit
from statsmodels.formula import handle_formula_data, options as formula_options
from statsmodels.genmod import families
from statsmodels.genmod.generalized_linear_model import GLM
from statsmodels.miscmodels.ordinal_model import OrderedModel
from statsmodels.othermod.betareg import BetaModel
from statsmodels.regression.linear_model import OLS
from statsmodels.tools.sm_exceptions import (
    LabelMatchingWarning,
    MissingDataError,
    ValueWarning,
)
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.statespace.sarimax import SARIMAX


class TestArrays:
    @classmethod
    def setup_class(cls):
        rs = np.random.RandomState(8643652)
        cls.endog = rs.random(10)
        cls.exog = np.c_[np.ones(10), rs.random((10, 2))]
        cls.data = sm_data.handle_data(cls.endog, cls.exog)
        nrows = 10
        nvars = 3
        cls.col_result = cls.col_input = rs.random(nvars)
        cls.row_result = cls.row_input = rs.random(nrows)
        cls.cov_result = cls.cov_input = rs.random((nvars, nvars))
        cls.xnames = ["const", "x1", "x2"]
        cls.ynames = "y"
        cls.row_labels = None

    def test_orig(self):
        np.testing.assert_equal(self.data.orig_endog, self.endog)
        np.testing.assert_equal(self.data.orig_exog, self.exog)

    def test_endogexog(self):
        np.testing.assert_equal(self.data.endog, self.endog)
        np.testing.assert_equal(self.data.exog, self.exog)

    def test_attach(self):
        data = self.data
        # this makes sure what the wrappers need work but not the wrapped
        # results themselves
        np.testing.assert_equal(
            data.wrap_output(self.col_input, "columns"), self.col_result
        )
        np.testing.assert_equal(
            data.wrap_output(self.row_input, "rows"), self.row_result
        )
        np.testing.assert_equal(
            data.wrap_output(self.cov_input, "cov"), self.cov_result
        )

    def test_names(self):
        data = self.data
        np.testing.assert_equal(data.xnames, self.xnames)
        np.testing.assert_equal(data.ynames, self.ynames)

    def test_labels(self):
        np.testing.assert_array_equal(self.data.row_labels, self.row_labels)


class TestArrays2dEndog(TestArrays):
    @classmethod
    def setup_class(cls):
        super().setup_class()
        rs = np.random.RandomState(8643652)
        cls.endog = rs.random((10, 1))
        cls.exog = np.c_[np.ones(10), rs.random((10, 2))]
        cls.data = sm_data.handle_data(cls.endog, cls.exog)

    def test_endogexog(self):
        np.testing.assert_equal(self.data.endog, self.endog.squeeze())
        np.testing.assert_equal(self.data.exog, self.exog)


class TestArrays1dExog(TestArrays):
    @classmethod
    def setup_class(cls):
        rs = np.random.RandomState(8643652)
        super().setup_class()
        cls.endog = rs.random(10)
        exog = rs.random(10)
        cls.data = sm_data.handle_data(cls.endog, exog)
        cls.exog = exog[:, None]
        cls.xnames = ["x1"]
        cls.ynames = "y"

    def test_orig(self):
        np.testing.assert_equal(self.data.orig_endog, self.endog)
        np.testing.assert_equal(self.data.orig_exog, self.exog.squeeze())


class TestDataFrames(TestArrays):
    @classmethod
    def setup_class(cls):
        rs = np.random.RandomState(8643652)
        cls.endog = pd.DataFrame(rs.random(10), columns=["y_1"])
        exog = pd.DataFrame(rs.random((10, 2)), columns=["x_1", "x_2"])
        exog.insert(0, "const", 1)
        cls.exog = exog
        cls.data = sm_data.handle_data(cls.endog, cls.exog)
        nrows = 10
        nvars = 3
        cls.col_input = rs.random(nvars)
        cls.col_result = pd.Series(cls.col_input, index=exog.columns)
        cls.row_input = rs.random(nrows)
        cls.row_result = pd.Series(cls.row_input, index=exog.index)
        cls.cov_input = rs.random((nvars, nvars))
        cls.cov_result = pd.DataFrame(
            cls.cov_input, index=exog.columns, columns=exog.columns
        )
        cls.xnames = ["const", "x_1", "x_2"]
        cls.ynames = "y_1"
        cls.row_labels = cls.exog.index

    def test_orig(self):
        assert_frame_equal(self.data.orig_endog, self.endog)
        assert_frame_equal(self.data.orig_exog, self.exog)

    def test_endogexog(self):
        np.testing.assert_equal(self.data.endog, self.endog.values.squeeze())
        np.testing.assert_equal(self.data.exog, self.exog.values)

    def test_attach(self):
        data = self.data
        # this makes sure what the wrappers need work but not the wrapped
        # results themselves
        assert_series_equal(
            data.wrap_output(self.col_input, "columns"), self.col_result
        )
        assert_series_equal(data.wrap_output(self.row_input, "rows"), self.row_result)
        assert_frame_equal(data.wrap_output(self.cov_input, "cov"), self.cov_result)


class TestDataFramesWithMultiIndex(TestDataFrames):
    @classmethod
    def setup_class(cls):
        rs = np.random.RandomState(8643652)
        cls.endog = pd.DataFrame(rs.random(10), columns=["y_1"])
        mi = pd.MultiIndex.from_product([["x"], ["1", "2"]])
        exog = pd.DataFrame(rs.random((10, 2)), columns=mi)
        exog_flattened_idx = pd.Index(["const", "x_1", "x_2"])
        exog.insert(0, ("", "const"), 1)
        cls.exog = exog
        cls.data = sm_data.handle_data(cls.endog, cls.exog)
        nrows = 10
        nvars = 3
        cls.col_input = rs.random(nvars)
        cls.col_result = pd.Series(cls.col_input, index=exog_flattened_idx)
        cls.row_input = rs.random(nrows)
        cls.row_result = pd.Series(cls.row_input, index=exog.index)
        cls.cov_input = rs.random((nvars, nvars))
        cls.cov_result = pd.DataFrame(
            cls.cov_input, index=exog_flattened_idx, columns=exog_flattened_idx
        )
        cls.xnames = ["const", "x_1", "x_2"]
        cls.ynames = "y_1"
        cls.row_labels = cls.exog.index


class TestLists(TestArrays):
    @classmethod
    def setup_class(cls):
        super().setup_class()
        rs = np.random.RandomState(8643652)
        cls.endog = rs.random(10).tolist()
        cls.exog = np.c_[np.ones(10), rs.random((10, 2))].tolist()
        cls.data = sm_data.handle_data(cls.endog, cls.exog)


class TestListDataFrame(TestDataFrames):
    @classmethod
    def setup_class(cls):
        rs = np.random.RandomState(8643652)
        cls.endog = rs.random(10).tolist()

        exog = pd.DataFrame(rs.random((10, 2)), columns=["x_1", "x_2"])
        exog.insert(0, "const", 1)
        cls.exog = exog
        cls.data = sm_data.handle_data(cls.endog, cls.exog)
        nrows = 10
        nvars = 3
        cls.col_input = rs.random(nvars)
        cls.col_result = pd.Series(cls.col_input, index=exog.columns)
        cls.row_input = rs.random(nrows)
        cls.row_result = pd.Series(cls.row_input, index=exog.index)
        cls.cov_input = rs.random((nvars, nvars))
        cls.cov_result = pd.DataFrame(
            cls.cov_input, index=exog.columns, columns=exog.columns
        )
        cls.xnames = ["const", "x_1", "x_2"]
        cls.ynames = "y"
        cls.row_labels = cls.exog.index

    def test_endogexog(self):
        np.testing.assert_equal(self.data.endog, self.endog)
        np.testing.assert_equal(self.data.exog, self.exog.values)

    def test_orig(self):
        np.testing.assert_equal(self.data.orig_endog, self.endog)
        assert_frame_equal(self.data.orig_exog, self.exog)


class TestDataFrameList(TestDataFrames):
    @classmethod
    def setup_class(cls):
        rs = np.random.RandomState(8643652)
        cls.endog = pd.DataFrame(rs.random(10), columns=["y_1"])

        exog = pd.DataFrame(rs.random((10, 2)), columns=["x1", "x2"])
        exog.insert(0, "const", 1)
        cls.exog = exog.values.tolist()
        cls.data = sm_data.handle_data(cls.endog, cls.exog)
        nrows = 10
        nvars = 3
        cls.col_input = rs.random(nvars)
        cls.col_result = pd.Series(cls.col_input, index=exog.columns)
        cls.row_input = rs.random(nrows)
        cls.row_result = pd.Series(cls.row_input, index=exog.index)
        cls.cov_input = rs.random((nvars, nvars))
        cls.cov_result = pd.DataFrame(
            cls.cov_input, index=exog.columns, columns=exog.columns
        )
        cls.xnames = ["const", "x1", "x2"]
        cls.ynames = "y_1"
        cls.row_labels = cls.endog.index

    def test_endogexog(self):
        np.testing.assert_equal(self.data.endog, self.endog.values.squeeze())
        np.testing.assert_equal(self.data.exog, self.exog)

    def test_orig(self):
        assert_frame_equal(self.data.orig_endog, self.endog)
        np.testing.assert_equal(self.data.orig_exog, self.exog)


class TestArrayDataFrame(TestDataFrames):
    @classmethod
    def setup_class(cls):
        rs = np.random.RandomState(8643652)
        cls.endog = rs.random(10)

        exog = pd.DataFrame(rs.random((10, 2)), columns=["x_1", "x_2"])
        exog.insert(0, "const", 1)
        cls.exog = exog
        cls.data = sm_data.handle_data(cls.endog, exog)
        nrows = 10
        nvars = 3
        cls.col_input = rs.random(nvars)
        cls.col_result = pd.Series(cls.col_input, index=exog.columns)
        cls.row_input = rs.random(nrows)
        cls.row_result = pd.Series(cls.row_input, index=exog.index)
        cls.cov_input = rs.random((nvars, nvars))
        cls.cov_result = pd.DataFrame(
            cls.cov_input, index=exog.columns, columns=exog.columns
        )
        cls.xnames = ["const", "x_1", "x_2"]
        cls.ynames = "y"
        cls.row_labels = cls.exog.index

    def test_endogexog(self):
        np.testing.assert_equal(self.data.endog, self.endog)
        np.testing.assert_equal(self.data.exog, self.exog.values)

    def test_orig(self):
        np.testing.assert_equal(self.data.orig_endog, self.endog)
        assert_frame_equal(self.data.orig_exog, self.exog)


class TestDataFrameArray(TestDataFrames):
    @classmethod
    def setup_class(cls):
        rs = np.random.RandomState(8643652)
        cls.endog = pd.DataFrame(rs.random(10), columns=["y_1"])

        exog = pd.DataFrame(
            rs.random((10, 2)), columns=["x1", "x2"]
        )  # names mimic defaults
        exog.insert(0, "const", 1)
        cls.exog = exog.values
        cls.data = sm_data.handle_data(cls.endog, cls.exog)
        nrows = 10
        nvars = 3
        cls.col_input = rs.random(nvars)
        cls.col_result = pd.Series(cls.col_input, index=exog.columns)
        cls.row_input = rs.random(nrows)
        cls.row_result = pd.Series(cls.row_input, index=exog.index)
        cls.cov_input = rs.random((nvars, nvars))
        cls.cov_result = pd.DataFrame(
            cls.cov_input, index=exog.columns, columns=exog.columns
        )
        cls.xnames = ["const", "x1", "x2"]
        cls.ynames = "y_1"
        cls.row_labels = cls.endog.index

    def test_endogexog(self):
        np.testing.assert_equal(self.data.endog, self.endog.values.squeeze())
        np.testing.assert_equal(self.data.exog, self.exog)

    def test_orig(self):
        assert_frame_equal(self.data.orig_endog, self.endog)
        np.testing.assert_equal(self.data.orig_exog, self.exog)


class TestSeriesDataFrame(TestDataFrames):
    @classmethod
    def setup_class(cls):
        rs = np.random.RandomState(8643652)
        cls.endog = pd.Series(rs.random(10), name="y_1")

        exog = pd.DataFrame(rs.random((10, 2)), columns=["x_1", "x_2"])
        exog.insert(0, "const", 1)
        cls.exog = exog
        cls.data = sm_data.handle_data(cls.endog, cls.exog)
        nrows = 10
        nvars = 3
        cls.col_input = rs.random(nvars)
        cls.col_result = pd.Series(cls.col_input, index=exog.columns)
        cls.row_input = rs.random(nrows)
        cls.row_result = pd.Series(cls.row_input, index=exog.index)
        cls.cov_input = rs.random((nvars, nvars))
        cls.cov_result = pd.DataFrame(
            cls.cov_input, index=exog.columns, columns=exog.columns
        )
        cls.xnames = ["const", "x_1", "x_2"]
        cls.ynames = "y_1"
        cls.row_labels = cls.exog.index

    def test_orig(self):
        assert_series_equal(self.data.orig_endog, self.endog)
        assert_frame_equal(self.data.orig_exog, self.exog)


class TestSeriesSeries(TestDataFrames):
    @classmethod
    def setup_class(cls):
        rs = np.random.RandomState(8643652)
        cls.endog = pd.Series(rs.random(10), name="y_1")

        exog = pd.Series(rs.random(10), name="x_1")
        cls.exog = exog
        cls.data = sm_data.handle_data(cls.endog, cls.exog)
        nrows = 10
        nvars = 1
        cls.col_input = rs.random(nvars)
        cls.col_result = pd.Series(cls.col_input, index=[exog.name])
        cls.row_input = rs.random(nrows)
        cls.row_result = pd.Series(cls.row_input, index=exog.index)
        cls.cov_input = rs.random((nvars, nvars))
        cls.cov_result = pd.DataFrame(
            cls.cov_input, index=[exog.name], columns=[exog.name]
        )
        cls.xnames = ["x_1"]
        cls.ynames = "y_1"
        cls.row_labels = cls.exog.index

    def test_orig(self):
        assert_series_equal(self.data.orig_endog, self.endog)
        assert_series_equal(self.data.orig_exog, self.exog)

    def test_endogexog(self):
        np.testing.assert_equal(self.data.endog, self.endog.values.squeeze())
        np.testing.assert_equal(self.data.exog, self.exog.values[:, None])


def test_alignment():
    # Fix Issue GH#206
    from statsmodels.datasets.macrodata import load_pandas

    d = load_pandas().data
    # growth rates
    gs_l_realinv = 400 * np.log(d["realinv"]).diff().dropna()
    gs_l_realgdp = 400 * np.log(d["realgdp"]).diff().dropna()
    lint = d["realint"][:-1]  # incorrect indexing for test purposes

    endog = gs_l_realinv

    # re-index because they will not conform to lint
    realgdp = gs_l_realgdp.reindex(lint.index, method="bfill")
    data = dict(const=np.ones_like(lint), lrealgdp=realgdp, lint=lint)
    exog = pd.DataFrame(data)

    # exog has the default index 0, ..., n - 1, which is paired by position
    # with the index of endog and gets its labels
    # the index of endog is 1, ..., n, so a shift is likely
    with pytest.warns(ValueWarning, match="the index of endog is 1, ..., 202"):
        res = OLS(endog, exog).fit()
    assert res.fittedvalues.index.equals(endog.index)
    expected = OLS(endog.to_numpy(), exog.to_numpy()).fit()
    assert_allclose(res.params, expected.params, rtol=1e-10)
    # other labels raise
    with pytest.raises(ValueError, match="different labels"):
        OLS(endog, exog.set_axis(exog.index + 2))


@pytest.mark.parametrize("use_pandas", [False, True])
@pytest.mark.parametrize("dtype", [np.bool_, np.int8, np.uint8, np.int64])
def test_integer_data_to_double(dtype, use_pandas):
    endog = np.array([0, 1, 1, 0, 1, 1], dtype=dtype)
    exog = np.array([[1, 0], [1, 1], [1, 0], [1, 1], [1, 1], [1, 0]], dtype=dtype)
    if use_pandas:
        endog, exog = pd.Series(endog), pd.DataFrame(exog)
    data = sm_data.handle_data(endog, exog)
    assert data.endog.dtype == np.float64
    assert data.exog.dtype == np.float64
    assert_equal(data.endog, np.asarray(endog, dtype=np.float64))
    assert_equal(data.exog, np.asarray(exog, dtype=np.float64))


def test_float32_data_kept():
    endog = np.arange(6, dtype=np.float32)
    exog = np.ones((6, 2), dtype=np.float32)
    data = sm_data.handle_data(endog, exog)
    assert data.endog.dtype == np.float32
    assert data.exog.dtype == np.float32


@pytest.mark.parametrize("use_pandas", [False, True])
@pytest.mark.parametrize("dtype", [np.int8, np.uint8, np.int16])
def test_ols_integer_data(dtype, use_pandas):
    # Sums of squares and cross products of small integer data overflowed
    # silently in the integer dtype
    rng = np.random.default_rng(1234)
    endog = rng.integers(0, 100, size=200)
    exog = rng.integers(0, 100, size=(200, 2))
    endog_int, exog_int = endog.astype(dtype), exog.astype(dtype)
    if use_pandas:
        endog_int, exog_int = pd.Series(endog_int), pd.DataFrame(exog_int)
    res = OLS(endog.astype(float), exog.astype(float)).fit()
    res_int = OLS(endog_int, exog_int).fit()
    # no constant: rsquared and fvalue use the uncentered total sum of squares
    for attr in ("uncentered_tss", "rsquared", "rsquared_adj", "fvalue"):
        assert_allclose(getattr(res_int, attr), getattr(res, attr), rtol=1e-10)
    params = np.array([0.5, 0.3])
    model, model_int = res.model, res_int.model
    assert_allclose(model_int.score(params), model.score(params), rtol=1e-10)
    assert_allclose(model_int.hessian(params), model.hessian(params), rtol=1e-10)


@pytest.mark.parametrize("use_pandas", [False, True])
def test_logit_uint8_endog(use_pandas):
    # 2 * endog - 1 wrapped around to 255 for a uint8 endog equal to 0
    rng = np.random.default_rng(4321)
    exog = np.column_stack([np.ones(100), rng.standard_normal(100)])
    endog = (exog[:, 1] + rng.standard_normal(100) > 0).astype(np.uint8)
    endog_int = pd.Series(endog) if use_pandas else endog
    res = Logit(endog.astype(float), exog).fit(disp=0)
    res_int = Logit(endog_int, exog).fit(disp=0)
    assert_allclose(res_int.params, res.params, rtol=1e-10)
    assert_allclose(res_int.llf, res.llf, rtol=1e-10)
    assert_allclose(res_int.llr, res.llr, rtol=1e-10)


class TestMultipleEqsArrays(TestArrays):
    @classmethod
    def setup_class(cls):
        rs = np.random.RandomState(8643652)
        cls.endog = rs.random((10, 4))
        cls.exog = np.c_[np.ones(10), rs.random((10, 2))]
        cls.data = sm_data.handle_data(cls.endog, cls.exog)
        nrows = 10
        nvars = 3
        neqs = 4
        cls.col_result = cls.col_input = rs.random(nvars)
        cls.row_result = cls.row_input = rs.random(nrows)
        cls.cov_result = cls.cov_input = rs.random((nvars, nvars))
        cls.cov_eq_result = cls.cov_eq_input = rs.random((neqs, neqs))
        cls.col_eq_result = cls.col_eq_input = np.array((neqs, nvars))
        cls.xnames = ["const", "x1", "x2"]
        cls.ynames = ["y1", "y2", "y3", "y4"]
        cls.row_labels = None

    def test_attach(self):
        data = self.data
        # this makes sure what the wrappers need work but not the wrapped
        # results themselves
        np.testing.assert_equal(
            data.wrap_output(self.col_input, "columns"), self.col_result
        )
        np.testing.assert_equal(
            data.wrap_output(self.row_input, "rows"), self.row_result
        )
        np.testing.assert_equal(
            data.wrap_output(self.cov_input, "cov"), self.cov_result
        )
        np.testing.assert_equal(
            data.wrap_output(self.cov_eq_input, "cov_eq"), self.cov_eq_result
        )
        np.testing.assert_equal(
            data.wrap_output(self.col_eq_input, "columns_eq"), self.col_eq_result
        )


class TestMultipleEqsDataFrames(TestDataFrames):
    @classmethod
    def setup_class(cls):
        rs = np.random.RandomState(8643652)
        cls.endog = endog = pd.DataFrame(
            rs.random((10, 4)), columns=["y_1", "y_2", "y_3", "y_4"]
        )
        exog = pd.DataFrame(rs.random((10, 2)), columns=["x_1", "x_2"])
        exog.insert(0, "const", 1)
        cls.exog = exog
        cls.data = sm_data.handle_data(cls.endog, cls.exog)
        nrows = 10
        nvars = 3
        neqs = 4
        cls.col_input = rs.random(nvars)
        cls.col_result = pd.Series(cls.col_input, index=exog.columns)
        cls.row_input = rs.random(nrows)
        cls.row_result = pd.Series(cls.row_input, index=exog.index)
        cls.cov_input = rs.random((nvars, nvars))
        cls.cov_result = pd.DataFrame(
            cls.cov_input, index=exog.columns, columns=exog.columns
        )
        cls.cov_eq_input = rs.random((neqs, neqs))
        cls.cov_eq_result = pd.DataFrame(
            cls.cov_eq_input, index=endog.columns, columns=endog.columns
        )
        cls.col_eq_input = rs.random((nvars, neqs))
        cls.col_eq_result = pd.DataFrame(
            cls.col_eq_input, index=exog.columns, columns=endog.columns
        )
        cls.xnames = ["const", "x_1", "x_2"]
        cls.ynames = ["y_1", "y_2", "y_3", "y_4"]
        cls.row_labels = cls.exog.index

    def test_attach(self):
        data = self.data
        assert_series_equal(
            data.wrap_output(self.col_input, "columns"), self.col_result
        )
        assert_series_equal(data.wrap_output(self.row_input, "rows"), self.row_result)
        assert_frame_equal(data.wrap_output(self.cov_input, "cov"), self.cov_result)
        assert_frame_equal(
            data.wrap_output(self.cov_eq_input, "cov_eq"), self.cov_eq_result
        )
        assert_frame_equal(
            data.wrap_output(self.col_eq_input, "columns_eq"), self.col_eq_result
        )


class TestMissingArray:
    @classmethod
    def setup_class(cls):
        rs = np.random.RandomState(8643652)
        X = rs.random((25, 4))
        y = rs.random(25)
        y[10] = np.nan
        X[2, 3] = np.nan
        X[14, 2] = np.nan
        cls.y, cls.X = y, X

    @pytest.mark.smoke
    def test_raise_no_missing(self):
        # GH#1700
        rs = np.random.RandomState(8643652)
        sm_data.handle_data(rs.random(20), rs.random((20, 2)), "raise")

    def test_raise(self):
        with pytest.raises(MissingDataError):
            # TODO: be more specific about exception
            sm_data.handle_data(self.y, self.X, "raise")

    def test_drop(self):
        y = self.y
        X = self.X
        combined = np.c_[y, X]
        idx = ~np.isnan(combined).any(axis=1)
        y = y[idx]
        X = X[idx]
        data = sm_data.handle_data(self.y, self.X, "drop")
        np.testing.assert_array_equal(data.endog, y)
        np.testing.assert_array_equal(data.exog, X)

    def test_none(self):
        data = sm_data.handle_data(self.y, self.X, "none", hasconst=False)
        np.testing.assert_array_equal(data.endog, self.y)
        np.testing.assert_array_equal(data.exog, self.X)
        assert data.k_constant == 0

    def test_endog_only_raise(self):
        with pytest.raises(MissingDataError):
            # TODO: be more specific about exception
            sm_data.handle_data(self.y, None, "raise")

    def test_endog_only_drop(self):
        y = self.y
        y = y[~np.isnan(y)]
        data = sm_data.handle_data(self.y, None, "drop")
        np.testing.assert_array_equal(data.endog, y)

    def test_mv_endog(self):
        y = self.X
        y = y[~np.isnan(y).any(axis=1)]
        data = sm_data.handle_data(self.X, None, "drop")
        np.testing.assert_array_equal(data.endog, y)

    def test_extra_kwargs_2d(self):
        rs = np.random.RandomState(8643652)
        sigma = rs.random((25, 25))
        sigma = sigma + sigma.T - np.diag(np.diag(sigma))
        data = sm_data.handle_data(self.y, self.X, "drop", sigma=sigma)
        idx = ~np.isnan(np.c_[self.y, self.X]).any(axis=1)
        sigma = sigma[idx][:, idx]
        np.testing.assert_array_equal(data.sigma, sigma)

    def test_extra_kwargs_1d(self):
        rs = np.random.RandomState(8643652)
        weights = rs.random(25)
        data = sm_data.handle_data(self.y, self.X, "drop", weights=weights)
        idx = ~np.isnan(np.c_[self.y, self.X]).any(axis=1)
        weights = weights[idx]
        np.testing.assert_array_equal(data.weights, weights)


class TestMissingPandas:
    @classmethod
    def setup_class(cls):
        rs = np.random.RandomState(8643652)
        X = rs.random((25, 4))
        y = rs.random(25)
        y[10] = np.nan
        X[2, 3] = np.nan
        X[14, 2] = np.nan
        cls.y = pd.Series(y)
        cls.X = pd.DataFrame(X)

    @pytest.mark.smoke
    def test_raise_no_missing(self):
        # GH#1700
        rs = np.random.RandomState(8643652)
        sm_data.handle_data(
            pd.Series(rs.random(20)),
            pd.DataFrame(rs.random((20, 2))),
            "raise",
        )

    def test_raise(self):
        with pytest.raises(MissingDataError):
            # TODO: be more specific about exception
            sm_data.handle_data(self.y, self.X, "raise")

    def test_drop(self):
        y = self.y
        X = self.X
        combined = np.c_[y, X]
        idx = ~np.isnan(combined).any(axis=1)
        y = y.loc[idx]
        X = X.loc[idx]
        data = sm_data.handle_data(self.y, self.X, "drop")
        np.testing.assert_array_equal(data.endog, y.values)
        assert_series_equal(data.orig_endog, self.y.loc[idx])
        np.testing.assert_array_equal(data.exog, X.values)
        assert_frame_equal(data.orig_exog, self.X.loc[idx])

    def test_none(self):
        data = sm_data.handle_data(self.y, self.X, "none", hasconst=False)
        np.testing.assert_array_equal(data.endog, self.y.values)
        np.testing.assert_array_equal(data.exog, self.X.values)
        assert data.k_constant == 0

    def test_endog_only_raise(self):
        with pytest.raises(MissingDataError):
            # TODO: be more specific about exception
            sm_data.handle_data(self.y, None, "raise")

    def test_endog_only_drop(self):
        y = self.y
        y = y.dropna()
        data = sm_data.handle_data(self.y, None, "drop")
        np.testing.assert_array_equal(data.endog, y.values)

    def test_mv_endog(self):
        y = self.X
        y = y.loc[~np.isnan(y.values).any(axis=1)]
        data = sm_data.handle_data(self.X, None, "drop")
        np.testing.assert_array_equal(data.endog, y.values)

    def test_labels(self):
        labels = pd.Index(
            [
                0,
                1,
                3,
                4,
                5,
                6,
                7,
                8,
                9,
                11,
                12,
                13,
                15,
                16,
                17,
                18,
                19,
                20,
                21,
                22,
                23,
                24,
            ]
        )
        data = sm_data.handle_data(self.y, self.X, "drop")
        assert data.row_labels.equals(labels)


class TestConstant:
    @classmethod
    def setup_class(cls):
        from statsmodels.datasets.longley import load_pandas

        cls.data = load_pandas()

    def test_array_constant(self):
        exog = self.data.exog.copy()
        exog["const"] = 1
        data = sm_data.handle_data(self.data.endog.values, exog.values)
        np.testing.assert_equal(data.k_constant, 1)
        np.testing.assert_equal(data.const_idx, 6)

    def test_pandas_constant(self):
        exog = self.data.exog.copy()
        exog["const"] = 1
        data = sm_data.handle_data(self.data.endog, exog)
        np.testing.assert_equal(data.k_constant, 1)
        np.testing.assert_equal(data.const_idx, 6)

    def test_pandas_noconstant(self):
        exog = self.data.exog.copy()
        data = sm_data.handle_data(self.data.endog, exog)
        np.testing.assert_equal(data.k_constant, 0)
        np.testing.assert_equal(data.const_idx, None)

    def test_array_noconstant(self):
        exog = self.data.exog.copy()
        data = sm_data.handle_data(self.data.endog.values, exog.values)
        np.testing.assert_equal(data.k_constant, 0)
        np.testing.assert_equal(data.const_idx, None)


class TestHandleMissing:

    def test_pandas(self):

        df = make_dataframe()
        df.iloc[[2, 5, 10], [2, 3, 1]] = np.nan
        y, X = df[df.columns[0]], df[df.columns[1:]]
        data, _ = sm_data.handle_missing(y, X, missing="drop")

        df = df.dropna()
        y_exp, X_exp = df[df.columns[0]], df[df.columns[1:]]
        assert_frame_equal(data["exog"], X_exp)
        assert_series_equal(data["endog"], y_exp)

    def test_arrays(self):
        rs = np.random.RandomState(8643652)
        arr = rs.randn(20, 4)
        arr[[2, 5, 10], [2, 3, 1]] = np.nan
        y, X = arr[:, 0], arr[:, 1:]
        data, _ = sm_data.handle_missing(y, X, missing="drop")

        bools_mask = np.ones(20, dtype=bool)
        bools_mask[[2, 5, 10]] = False
        y_exp = arr[bools_mask, 0]
        X_exp = arr[bools_mask, 1:]
        np.testing.assert_array_equal(data["endog"], y_exp)
        np.testing.assert_array_equal(data["exog"], X_exp)

    def test_pandas_array(self):
        df = make_dataframe()
        df.iloc[[2, 5, 10], [2, 3, 1]] = np.nan
        y, X = df[df.columns[0]], df[df.columns[1:]].values
        data, _ = sm_data.handle_missing(y, X, missing="drop")

        df = df.dropna()
        y_exp, X_exp = df[df.columns[0]], df[df.columns[1:]].values
        np.testing.assert_array_equal(data["exog"], X_exp)
        assert_series_equal(data["endog"], y_exp)

    def test_array_pandas(self):
        df = make_dataframe()
        df.iloc[[2, 5, 10], [2, 3, 1]] = np.nan
        y, X = df[df.columns[0]].values, df[df.columns[1:]]
        data, _ = sm_data.handle_missing(y, X, missing="drop")

        df = df.dropna()
        y_exp, X_exp = df[df.columns[0]].values, df[df.columns[1:]]
        assert_frame_equal(data["exog"], X_exp)
        np.testing.assert_array_equal(data["endog"], y_exp)

    def test_noop(self):
        df = make_dataframe()
        df.iloc[[2, 5, 10], [2, 3, 1]] = np.nan
        y, X = df[df.columns[0]], df[df.columns[1:]]
        data, _ = sm_data.handle_missing(y, X, missing="none")

        y_exp, X_exp = df[df.columns[0]], df[df.columns[1:]]
        assert_frame_equal(data["exog"], X_exp)
        assert_series_equal(data["endog"], y_exp)


class CheckHasConstant:

    def test_hasconst(self):
        for x, result in zip(self.exogs, self.results, strict=True):
            mod = self.mod(self.y, x)
            assert_equal(mod.k_constant, result[0])
            assert_equal(mod.data.k_constant, result[0])
            if result[1] is None:
                assert mod.data.const_idx is None
            else:
                assert_equal(mod.data.const_idx, result[1])

            # extra check after fit, some models raise on singular
            fit_kwds = getattr(self, "fit_kwds", {})
            try:
                res = mod.fit(**fit_kwds)
            except np.linalg.LinAlgError:
                pass
            else:
                assert_equal(res.model.k_constant, result[0])
                assert_equal(res.model.data.k_constant, result[0])

    @classmethod
    def setup_class(cls):
        # create data
        rs = np.random.RandomState(0)
        cls.y_c = rs.randn(20)
        cls.y_bin = (cls.y_c > 0).astype(int)
        x1 = np.column_stack((np.ones(20), rs.standard_normal(20)))
        result1 = (1, 0)
        x2 = np.column_stack((np.arange(20) < 10.5, np.arange(20) > 10.5)).astype(float)
        result2 = (1, None)
        x3 = np.column_stack((np.arange(20), rs.standard_normal(20)))
        result3 = (0, None)
        x4 = np.column_stack((np.arange(20), rs.standard_normal((20, 2))))
        result4 = (0, None)
        x5 = np.column_stack((rs.standard_normal(20), 0.5 * np.ones(20)))
        result5 = (1, 1)
        x5b = np.column_stack((np.arange(20), np.ones((20, 1))))
        result5b = (1, 1)
        x5c = np.column_stack((rs.standard_normal(20), np.arange(20), np.ones(20) * (-2)))
        result5c = (1, 2)
        # implicit and zero column
        x6 = np.column_stack(
            (np.arange(20) < 10.5, np.arange(20) > 10.5, rs.standard_normal(20))
        ).astype(float)
        result6 = (1, None)
        x7 = np.column_stack(
            (np.arange(20) < 10.5, np.arange(20) > 10.5, rs.standard_normal((20, 2)))
        ).astype(float)
        result7 = (1, None)

        cls.exogs = (x1, x2, x3, x4, x5, x5b, x5c, x6, x7)
        cls.results = (
            result1,
            result2,
            result3,
            result4,
            result5,
            result5b,
            result5c,
            result6,
            result7,
        )
        cls._initialize()


class TestHasConstantOLS(CheckHasConstant):

    @classmethod
    def _initialize(cls):

        cls.mod = OLS
        cls.y = cls.y_c


class TestHasConstantGLM(CheckHasConstant):

    @staticmethod
    def mod(y, x):
        return GLM(y, x, family=families.Binomial())

    @classmethod
    def _initialize(cls):
        cls.y = cls.y_bin


class TestHasConstantLogit(CheckHasConstant):

    @classmethod
    def _initialize(cls):
        cls.mod = Logit
        cls.y = cls.y_bin
        cls.fit_kwds = {"disp": False}


@pytest.mark.parametrize("hasconst, k_constant", [(None, 0), (False, 0), (True, 1)])
@pytest.mark.parametrize("pandas", [False, True])
def test_handle_constant_exog_without_columns(hasconst, k_constant, pandas):
    # matrix_rank of an exog without columns raised on older NumPy
    y = np.arange(10.0)
    x = np.empty((10, 0))
    if pandas:
        y, x = pd.Series(y), pd.DataFrame(x)
    data = sm_data.handle_data(y, x, hasconst=hasconst)
    assert data.k_constant == k_constant
    assert data.const_idx is None
    assert OLS(y, x, hasconst=hasconst).k_constant == k_constant


def _fit_empty_exog(name, y, x):
    import statsmodels.api as sm

    groups = np.repeat(np.arange(10), 3)
    models = {
        "OLS": lambda: sm.OLS(y, x).fit(),
        "WLS": lambda: sm.WLS(y, x, weights=np.ones(len(y))).fit(),
        "GLM": lambda: sm.GLM(y, x).fit(),
        "GEE": lambda: sm.GEE(y, x, groups=groups).fit(),
        "PHReg": lambda: sm.PHReg(np.abs(y) + 1, x).fit(),
        "RLM": lambda: sm.RLM(y, x).fit(),
        "QuantReg": lambda: sm.QuantReg(y, x).fit(0.5, bandwidth_scale="resid"),
    }
    return models[name]()


@pytest.mark.parametrize(
    "name", ["OLS", "WLS", "GLM", "GEE", "PHReg", "RLM", "QuantReg"]
)
def test_fit_exog_without_columns(name):
    # numpy.linalg.matrix_rank and the pseudo-inverse raised for an exog
    # without columns on NumPy < 2.3
    y = np.random.default_rng(0).standard_normal(30)
    x = np.empty((30, 0))
    res = _fit_empty_exog(name, y, x)
    assert np.asarray(res.params).shape == (0,)
    assert res.model.df_resid == 30


def test_generic_likelihood_exog_without_columns():
    from statsmodels.base.model import GenericLikelihoodModel

    mod = GenericLikelihoodModel(np.zeros(30), np.empty((30, 0)))
    assert mod.df_resid == 30


def test_dtype_object():
    # see GH#880
    rs = np.random.RandomState(8643652)
    X = rs.random((40, 2))
    df = pd.DataFrame(X)
    df[2] = rs.randint(2, size=40).astype("object")
    df["constant"] = 1

    y = pd.Series(rs.randint(2, size=40))
    out = sm_data.handle_data(y, df)
    assert isinstance(out, sm_data.PandasData)
    assert_equal(out.endog, np.array(y))
    assert_equal(out.exog, np.array(df))


def test_dtype_actual_object():
    rs = np.random.RandomState(8643652)
    X = rs.random((40, 2))
    df = pd.DataFrame(X)
    df[2] = rs.randint(2, size=40).astype("object")
    df["constant"] = "A"
    y = pd.Series(rs.randint(2, size=40))
    with pytest.raises(ValueError):
        sm_data.handle_data(y, df)


@pytest.mark.parametrize(
    "how",
    [
        "columns",
        "rows",
        "cov",
        "dates",
        "columns_eq",
        "cov_eq",
        "generic_columns",
        "generic_columns_2d",
        "ynames",
        "multivariate_confint",
        "unknown",
    ],
)
def test_wrap_output_ndarray_unchanged(how):
    # numpy data are not wrapped
    rng = np.random.default_rng(0)
    data = sm_data.handle_data(rng.standard_normal(5), rng.standard_normal((5, 2)))
    obj = np.arange(4.0)
    assert data.wrap_output(obj, how=how, names="param_names") is obj


@pytest.fixture
def pandas_two_endog():
    rng = np.random.default_rng(1)
    index = list("abcdef")
    endog = pd.DataFrame(rng.standard_normal((6, 2)), columns=["y1", "y2"], index=index)
    exog = pd.DataFrame(
        rng.standard_normal((6, 3)), columns=["c", "x1", "x2"], index=index
    )
    return sm_data.handle_data(endog, exog)


def test_wrap_output_pandas_equations(pandas_two_endog):
    data = pandas_two_endog
    xnames, ynames = ["c", "x1", "x2"], ["y1", "y2"]
    arr = np.arange(6.0).reshape(3, 2)
    expected = pd.DataFrame(arr, index=xnames, columns=ynames)
    pd.testing.assert_frame_equal(data.wrap_output(arr, how="columns_eq"), expected)
    cov = np.array([[2.0, 0.5], [0.5, 1.0]])
    expected = pd.DataFrame(cov, index=ynames, columns=ynames)
    pd.testing.assert_frame_equal(data.wrap_output(cov, how="cov_eq"), expected)
    expected = pd.DataFrame(arr, index=xnames, columns=["lower", "upper"])
    pd.testing.assert_frame_equal(
        data.wrap_output(arr, how="multivariate_confint"), expected
    )
    # ynames: one row for each endog variable, or one value for each
    rows = np.arange(8.0).reshape(4, 2)
    pd.testing.assert_frame_equal(
        data.wrap_output(rows, how="ynames"), pd.DataFrame(rows, columns=ynames)
    )
    # a single endog variable names the Series
    data_1 = sm_data.handle_data(data.orig_endog["y1"], data.orig_exog)
    res_1d = data_1.wrap_output(np.array([1.0, 2.0]), how="ynames")
    pd.testing.assert_series_equal(res_1d, pd.Series([1.0, 2.0], name="y1"))
    # one row of the two endog variables gets the last row label
    res_row = data.wrap_output(np.array([[1.0, 2.0]]), how="rows")
    expected = pd.DataFrame([[1.0, 2.0]], index=["f"], columns=ynames)
    pd.testing.assert_frame_equal(res_row, expected)


def test_wrap_output_pandas_dates(pandas_two_endog):
    data = pandas_two_endog
    dates = pd.date_range("2001-01-01", periods=3, freq="D")
    data.predict_dates = dates
    arr = np.arange(6.0).reshape(3, 2)
    expected = pd.DataFrame(arr, index=dates, columns=["y1", "y2"])
    pd.testing.assert_frame_equal(data.wrap_output(arr, how="dates"), expected)
    data.predict_dates = dates[:1]
    expected = pd.DataFrame([[1.0, 2.0]], index=dates[:1], columns=["y1", "y2"])
    res = data.wrap_output(np.array([[1.0, 2.0]]), how="dates")
    pd.testing.assert_frame_equal(res, expected)
    # a single endog variable gives a Series
    data_1 = sm_data.handle_data(data.orig_endog["y1"], data.orig_exog)
    data_1.predict_dates = dates
    res = data_1.wrap_output(np.arange(3.0), how="dates")
    pd.testing.assert_series_equal(res, pd.Series(np.arange(3.0), index=dates))


def test_wrap_output_pandas_generic_columns(pandas_two_endog):
    data = pandas_two_endog
    names = ["c", "x1", "x2"]
    res = data.wrap_output(np.arange(3.0), how="generic_columns", names="xnames")
    pd.testing.assert_series_equal(res, pd.Series(np.arange(3.0), index=names))
    arr = np.arange(9.0).reshape(3, 3)
    res = data.wrap_output(arr, how="generic_columns_2d", names="xnames")
    pd.testing.assert_frame_equal(res, pd.DataFrame(arr, index=names, columns=names))
    # names of the covariance can differ from the names of the parameters
    data.cov_names = ["a", "b", "c"]
    assert data.cov_names == ["a", "b", "c"]
    res = data.wrap_output(arr, how="cov")
    expected = pd.DataFrame(arr, index=["a", "b", "c"], columns=["a", "b", "c"])
    pd.testing.assert_frame_equal(res, expected)


def test_row_labels_from_pandas_endog():
    # with pandas endog and numpy exog, the rows are labeled by endog
    rng = np.random.default_rng(2)
    endog = pd.Series(rng.standard_normal(5), index=list("vwxyz"), name="y")
    exog = rng.standard_normal((5, 2))
    data = sm_data.handle_data(endog, exog)
    assert list(data.row_labels) == list("vwxyz")
    res = data.wrap_output(np.arange(5.0), how="rows")
    pd.testing.assert_series_equal(res, pd.Series(np.arange(5.0), index=list("vwxyz")))


def test_structured_arrays():
    rng = np.random.default_rng(3)
    values = rng.standard_normal((6, 2))
    exog = np.empty(6, dtype=[("a", float), ("b", float)])
    exog["a"], exog["b"] = values[:, 0], values[:, 1]
    endog = np.empty(6, dtype=[("y", float)])
    endog["y"] = rng.standard_normal(6)
    data = sm_data.handle_data(endog, exog)
    assert list(data.xnames) == ["a", "b"]
    assert list(data.ynames) == ["y"]
    assert_allclose(data.exog, values, rtol=1e-15)
    assert_allclose(data.endog, endog["y"], rtol=1e-15)
    with pytest.raises(NotImplementedError, match="recarray support has been"):
        sm_data.handle_data(np.rec.array(endog), exog)


def test_single_observation_endog():
    # a single observation is not squeezed to a scalar
    data = sm_data.handle_data(np.array([[2.0]]), np.array([[1.0, 3.0]]))
    assert data.endog.shape == (1,)
    assert_allclose(data.endog, [2.0], rtol=1e-15)


def test_handle_data_errors():
    rng = np.random.default_rng(4)
    with pytest.raises(ValueError, match="endog and exog matrices are different"):
        sm_data.handle_data(rng.standard_normal(5), rng.standard_normal((4, 2)))
    with pytest.raises(ValueError, match="exog is not 1d or 2d"):
        sm_data.handle_data(rng.standard_normal(5), rng.standard_normal((5, 2, 2)))
    with pytest.raises(ValueError, match="Pandas data cast to numpy dtype of object"):
        sm_data.handle_data(pd.Series(list("abcde")), rng.standard_normal((5, 2)))
    with pytest.raises(ValueError, match="unrecognized data structures"):
        sm_data.handle_data({"y": [1.0, 2.0]}, None)
    with pytest.raises(ValueError, match="missing must be one of"):
        sm_data.handle_missing(rng.standard_normal(5), missing="omit")


@pytest.mark.parametrize("missing", [1, b"drop"])
def test_missing_not_a_string(missing):
    x = np.arange(5.0)
    with pytest.raises(TypeError, match="missing must be a string"):
        sm_data.handle_missing(x, missing=missing)


@pytest.mark.parametrize(
    "model",
    [
        lambda y, x, missing: OLS(y, x, missing=missing),
        lambda y, x, missing: SARIMAX(y, x, missing=missing),
        lambda y, x, missing: ARIMA(y, x[:, 1], order=(1, 0, 0), missing=missing),
        lambda y, x, missing: ZeroInflatedPoisson(
            (y > 0).astype(float), x, exog_infl=x, missing=missing
        ),
    ],
    ids=["OLS", "SARIMAX", "ARIMA", "ZeroInflatedPoisson"],
)
def test_missing_none_is_deprecated(model):
    # None was accepted in statsmodels 0.15, sktime passes it by default
    rng = np.random.default_rng(12505)
    x = np.column_stack((np.ones(50), rng.standard_normal(50)))
    y = x.sum(1) + rng.standard_normal(50)
    expected = model(y, x, "none")
    with pytest.warns(FutureWarning, match="missing=None is deprecated") as record:
        result = model(y, x, None)
    assert {w.filename for w in record} == {__file__}
    assert_allclose(result.endog, expected.endog, rtol=1e-15)
    assert_allclose(np.asarray(result.exog), np.asarray(expected.exog), rtol=1e-15)


def test_missing_none_keeps_missing_rows():
    y = np.array([1.0, np.nan, 3.0, 4.0])
    x = np.ones((4, 1))
    for func in (sm_data.handle_data, sm_data.handle_missing):
        with pytest.warns(FutureWarning, match="missing=None is deprecated"):
            result = func(y, x, missing=None)
        endog = result[0]["endog"] if isinstance(result, tuple) else result.endog
        assert_equal(endog, y)


@pytest.mark.parametrize("use_pandas", [False, True])
@pytest.mark.parametrize(
    "missing", ["Drop", "Raise", "skip", "None", False, True, 1, b"drop"]
)
def test_missing_unknown_without_nan_deprecated(missing, use_pandas):
    y = np.array([1.0, 3.0, 2.0, 5.0, 4.0])
    x = np.column_stack((np.ones(5), np.arange(5.0)))
    if use_pandas:
        y, x = pd.Series(y), pd.DataFrame(x, columns=["const", "x"])
    expected = OLS(y, x).fit()
    with pytest.warns(FutureWarning, match="missing=.* is deprecated"):
        res = OLS(y, x, missing=missing).fit()
    assert_allclose(res.params, expected.params, rtol=1e-12)
    assert res.nobs == 5


@pytest.mark.parametrize(
    "missing, error, match",
    [
        ("Drop", ValueError, "missing must be one of"),
        (False, TypeError, "missing must be a string"),
    ],
)
@pytest.mark.parametrize("where", ["endog", "exog", "extra"])
def test_missing_unknown_with_nan_raises(missing, error, match, where):
    y = np.array([1.0, 3.0, 2.0, 5.0, 4.0])
    x = np.column_stack((np.ones(5), np.arange(5.0)))
    weights = np.ones(5)
    {"endog": y, "exog": x[:, 1], "extra": weights}[where][2] = np.nan
    with pytest.raises(error, match=match):
        sm_data.handle_data(y, x, missing=missing, weights=weights)


@pytest.mark.parametrize("missing", [False, 0, "", "ignore", "Drop"])
@pytest.mark.parametrize("has_nan", [False, True])
def test_missing_unknown_from_formula_raises(has_nan, missing, formula_engine):
    # from_formula drops the rows with missing values before handle_data
    df = pd.DataFrame({"y": [1.0, 3.0, 2.0, 5.0], "x": np.arange(4.0)})
    if has_nan:
        df.loc[2, "x"] = np.nan
    with pytest.raises((TypeError, ValueError), match=r"missing|NA"):
        OLS.from_formula("y ~ x", df, missing=missing)


def test_data_class_factory_patsy():
    patsy = pytest.importorskip("patsy")
    df = pd.DataFrame({"y": [1.0, 2.0, 4.0, 3.0], "x": [0.5, 1.0, 2.5, 2.0]})
    endog, exog = patsy.dmatrices("y ~ x", df)
    data = sm_data.handle_data(endog, exog)
    assert type(data) is sm_data.PatsyData
    assert data.xnames == ["Intercept", "x"]
    assert data.ynames == "y"


def test_data_class_factory_ndarray_subclass():
    # ndarray subclasses that are not design matrices

    class _Subclass(np.ndarray):
        pass

    x = np.array([0.5, 1.0, 2.5, 2.0])
    endog = np.array([[1.0], [2.0], [4.0], [3.0]]).view(_Subclass)
    exog = np.column_stack((np.ones(4), x)).view(_Subclass)
    assert type(sm_data.handle_data(endog, exog)) is sm_data.ModelData
    assert type(sm_data.handle_data(endog, None)) is sm_data.ModelData


def test_data_class_factory_formulaic():
    formulaic = pytest.importorskip("formulaic")
    df = pd.DataFrame({"y": [1.0, 2.0, 4.0, 3.0], "x": [0.5, 1.0, 2.5, 2.0]})
    endog, exog = formulaic.model_matrix("y ~ x", df, output="numpy")
    data = sm_data.handle_data(endog, exog)
    assert type(data) is sm_data.FormulaicData
    assert data.xnames == ["Intercept", "x"]


@pytest.mark.parametrize("units", [1, 1e9, 1e14])
def test_implicit_constant_units_r_reference(units):
    # R 4.6.2: summary(lm(infl ~ 0 + realgdp + unemp)) on macrodata, the same
    # for realgdp in billions and in dollars. There is no constant, and with
    # realgdp in dollars a column of ones was not seen by the rank of exog
    data = macrodata.load_pandas().data
    exog = data[["realgdp", "unemp"]] * [units, 1]
    res = OLS(data["infl"], exog).fit()
    assert res.k_constant == 0
    assert res.df_model == 2
    assert_allclose(res.rsquared, 0.57959133387529, rtol=1e-10)
    assert_allclose(res.rsquared_adj, 0.575408163068079, rtol=1e-10)
    assert_allclose(res.fvalue, 138.553112121594, rtol=1e-10)


def test_ordered_model_no_implicit_constant_large_units():
    # OrderedModel raised "There should not be a constant in the model"
    data = macrodata.load_pandas().data
    exog = data[["realgdp", "unemp"]] * [1e9, 1]
    endog = np.digitize(data["infl"], data["infl"].quantile([0.3, 0.7]))
    mod = OrderedModel(endog, exog, distr="logit")
    assert mod.k_constant == 0


@pytest.mark.parametrize(
    "columns, k_constant",
    [
        (["d0", "d1", "large"], 1),
        (["large", "rest"], 1),
        (["share0", "share1"], 1),
        (["zero", "d0", "d1"], 1),
        (["d0", "large"], 0),
        (["d0", "d0", "large"], 0),
        (["large", "large"], 0),
        (["zero", "large"], 0),
    ],
)
def test_implicit_constant_scaled_columns(columns, k_constant):
    # a constant spanned by the columns is found, also next to large values
    # and with collinear columns
    rng = np.random.default_rng(20261231)
    large = 1e13 * rng.uniform(1, 2, 100)
    d0 = (np.arange(100) % 3 == 0).astype(float)
    share = rng.uniform(size=100)
    data = {
        "d0": d0,
        "d1": 1 - d0,
        "large": large,
        "rest": 3e13 - large,
        "share0": share,
        "share1": 1 - share,
        "zero": np.zeros(100),
    }
    exog = np.column_stack([data[name] for name in columns])
    model_data = sm_data.handle_data(rng.standard_normal(100), exog)
    assert model_data.k_constant == k_constant


@pytest.mark.parametrize(
    "const_values, k_constant, const_idx",
    [([2.0, 3.0], 1, 1), ([0.0, 3.0], 1, 2), ([0.0, 0.0], 0, None)],
)
def test_several_constant_columns(const_values, k_constant, const_idx):
    # without a column of ones, the first nonzero constant column is the
    # constant, and columns of zeros are no constant
    rng = np.random.default_rng(5)
    x = rng.standard_normal(10)
    exog = np.column_stack(
        [x, np.full(10, const_values[0]), np.full(10, const_values[1])]
    )
    data = sm_data.handle_data(rng.standard_normal(10), exog)
    assert data.k_constant == k_constant
    assert data.const_idx == const_idx


def test_missing_drop_extra_column_array():
    # an extra array with one column loses the rows like a 1-d array
    rng = np.random.default_rng(6)
    endog = rng.standard_normal(6)
    endog[2] = np.nan
    exog = rng.standard_normal((6, 2))
    extra = rng.standard_normal((6, 1))
    data = sm_data.handle_data(endog, exog, missing="drop", extra=extra)
    keep = np.arange(6) != 2
    assert data.extra.shape == (5, 1)
    assert_allclose(data.extra, extra[keep], rtol=1e-15)
    assert_allclose(data.endog, endog[keep], rtol=1e-15)


@pytest.mark.parametrize("kind", ["numpy", "pandas", "pandas_sigma"])
@pytest.mark.parametrize("nan", [False, True])
def test_missing_drop_square_array(kind, nan):
    # rows and columns of a square array are dropped, also of an ndarray with
    # pandas endog and exog
    rng = np.random.default_rng(7)
    endog = rng.standard_normal(6)
    if nan:
        endog[2] = np.nan
    exog = rng.standard_normal((6, 2))
    if kind != "numpy":
        endog, exog = pd.Series(endog), pd.DataFrame(exog)
    sigma = np.diag(np.arange(1.0, 7.0)) + 0.1
    sigma_in = pd.DataFrame(sigma) if kind == "pandas_sigma" else sigma
    data = sm_data.handle_data(endog, exog, missing="drop", sigma=sigma_in)
    keep = np.arange(6) != 2 if nan else np.ones(6, dtype=bool)
    # the square arrays are converted to ndarrays
    assert isinstance(data.sigma, np.ndarray)
    assert_allclose(data.sigma, sigma[np.ix_(keep, keep)], rtol=1e-15)
    assert data.endog.shape == (keep.sum(),)


def test_results_wrapper_dir():
    # the wrapper lists the attributes of the results that it wraps
    rng = np.random.default_rng(8)
    exog = pd.DataFrame(rng.standard_normal((10, 2)), columns=["a", "b"])
    res = OLS(pd.Series(rng.standard_normal(10)), exog).fit()
    assert dir(res) == dir(res._results)
    assert "params" in dir(res)


def test_formula_missing_extra_arrays_1d_and_2d():
    # Missing values in a 1-d extra array changed the mask that selected the
    # rows of endog and exog from the rows of the square 2-d arrays, which
    # raised a broadcast error
    rng = np.random.default_rng(20261208)
    nobs = 10
    data = pd.DataFrame(
        {"y": rng.standard_normal(nobs), "x": rng.standard_normal(nobs)}
    )
    data.loc[2, "y"] = np.nan
    weights = rng.uniform(size=nobs)
    weights[6] = np.nan
    sigma = np.eye(nobs) + 0.5
    (endog, exog), missing_idx, _ = handle_formula_data(
        data, None, "y ~ x", depth=2, missing="drop"
    )

    model_data = sm_data.handle_data(
        endog,
        exog,
        missing="drop",
        missing_idx=missing_idx,
        weights=weights,
        sigma=sigma,
    )

    keep = np.ones(nobs, dtype=bool)
    keep[[2, 6]] = False
    assert_equal(np.asarray(model_data.endog), data["y"].to_numpy()[keep])
    assert_equal(np.asarray(model_data.exog)[:, 1], data["x"].to_numpy()[keep])
    assert_equal(model_data.weights, weights[keep])
    assert_equal(model_data.sigma, sigma[np.ix_(keep, keep)])


def test_formula_missing_extra_arrays():
    rs = np.random.RandomState(1)
    # because patsy cannot turn off missing data-handling as of 0.3.0, we need
    # separate tests to make sure that missing values are handled correctly
    # when going through formulas

    # there is a handle_formula_data step
    # then there is the regular handle_data step
    # see GH#2083

    # the untested cases are endog/exog have missing. extra has missing.
    # endog/exog are fine. extra has missing.
    # endog/exog do or do not have missing and extra has wrong dimension
    y = rs.randn(10)
    y_missing = y.copy()
    y_missing[[2, 5]] = np.nan
    X = rs.randn(10)
    X_missing = X.copy()
    X_missing[[1, 3]] = np.nan

    weights = rs.uniform(size=10)
    weights_missing = weights.copy()
    weights_missing[[6]] = np.nan

    weights_wrong_size = rs.randn(12)

    data = {
        "y": y,
        "X": X,
        "y_missing": y_missing,
        "X_missing": X_missing,
        "weights": weights,
        "weights_missing": weights_missing,
    }
    data = pd.DataFrame.from_dict(data)
    data["constant"] = 1

    formula = "y_missing ~ X_missing"

    (endog, exog), missing_idx, model_spec = handle_formula_data(
        data, None, formula, depth=2, missing="drop"
    )

    kwargs = {
        "missing_idx": missing_idx,
        "missing": "drop",
        "weights": data["weights_missing"],
    }

    model_data = sm_data.handle_data(endog, exog, **kwargs)
    data_nona = data.dropna()
    assert_equal(data_nona["y"].values, model_data.endog)
    assert_equal(data_nona[["constant", "X"]].values, model_data.exog)
    assert_equal(data_nona["weights"].values, model_data.weights)

    tmp = handle_formula_data(data, None, formula, depth=2, missing="drop")
    (endog, exog), missing_idx, model_spec = tmp
    weights_2d = rs.randn(10, 10)
    weights_2d[[8, 7], [7, 8]] = np.nan  # symmetric missing values
    kwargs.update({"weights": weights_2d, "missing_idx": missing_idx})

    model_data2 = sm_data.handle_data(endog, exog, **kwargs)

    good_idx = [0, 4, 6, 9]
    assert_equal(data.loc[good_idx, "y"], model_data2.endog)
    assert_equal(data.loc[good_idx, ["constant", "X"]], model_data2.exog)
    assert_equal(weights_2d[good_idx][:, good_idx], model_data2.weights)

    tmp = handle_formula_data(data, None, formula, depth=2, missing="drop")
    (endog, exog), missing_idx, model_spec = tmp

    kwargs.update({"weights": weights_wrong_size, "missing_idx": missing_idx})
    with pytest.raises(ValueError):
        sm_data.handle_data(endog, exog, **kwargs)


def _data_2d_extra(pandas):
    rng = np.random.default_rng(20261208)
    nobs = 10
    endog = rng.standard_normal(nobs)
    exog = np.column_stack([np.ones(nobs), rng.standard_normal(nobs)])
    # an array with one row for each observation, such as more regressors,
    # and a square nobs x nobs array, such as sigma of GLS
    extra = rng.standard_normal((nobs, 2))
    sigma = rng.standard_normal((nobs, nobs))
    if pandas:
        endog = pd.Series(endog, name="y")
        exog = pd.DataFrame(exog, columns=["const", "x"])
        extra = pd.DataFrame(extra, columns=["z1", "z2"])
    return endog, exog, extra, sigma


@pytest.mark.parametrize("pandas", [False, True])
@pytest.mark.parametrize("nan_in", ["exog", "extra", "sigma"])
def test_missing_drop_2d_extra_arrays(pandas, nan_in):
    # Every 2-d extra array was treated as an nobs x nobs matrix, so that
    # dropping the columns of an array with two columns raised an IndexError.
    # Only the rows of an array that is not square are dropped.
    endog, exog, extra, sigma = _data_2d_extra(pandas)
    if nan_in == "exog":
        if pandas:
            exog.iloc[[2, 5], 1] = np.nan
        else:
            exog[[2, 5], 1] = np.nan
    elif nan_in == "extra":
        if pandas:
            extra.iloc[2, 0] = extra.iloc[5, 1] = np.nan
        else:
            extra[2, 0] = extra[5, 1] = np.nan
    else:
        sigma[[2, 5], [5, 2]] = np.nan
    keep = np.ones(10, dtype=bool)
    keep[[2, 5]] = False

    data = sm_data.handle_data(endog, exog, "drop", extra=extra, sigma=sigma)
    assert_equal(data.missing_row_idx, [2, 5])
    assert_equal(np.asarray(data.endog), np.asarray(endog)[keep])
    assert_equal(np.asarray(data.exog), np.asarray(exog)[keep])
    assert_equal(data.extra, np.asarray(extra)[keep])
    assert_equal(data.sigma, sigma[np.ix_(keep, keep)])


def test_missing_drop_3d_extra_array_raises():
    endog, exog, _, _ = _data_2d_extra(False)
    exog[2, 1] = np.nan
    with pytest.raises(ValueError, match="more than 2 dimensions"):
        sm_data.handle_data(endog, exog, "drop", extra=np.ones((10, 2, 2)))


@pytest.mark.parametrize("nan_in_extra", [False, True])
def test_formula_missing_2d_extra_arrays(nan_in_extra):
    # With the formula interface, the rows with missing values are dropped
    # from endog and exog before the data handling. An extra array with two
    # columns raised "Shape mismatch between endog/exog and extra 2d arrays".
    endog, exog, extra, sigma = _data_2d_extra(False)
    data = pd.DataFrame({"y": endog, "x": exog[:, 1]})
    data.loc[[2, 5], "y"] = np.nan
    keep = np.ones(10, dtype=bool)
    keep[[2, 5]] = False
    extra_arrays = {"extra": extra, "sigma": sigma}
    if nan_in_extra:
        extra[7, 1] = np.nan
        keep[7] = False
        del extra_arrays["sigma"]

    (endog, exog), missing_idx, _ = handle_formula_data(
        data, None, "y ~ x", depth=2, missing="drop"
    )
    model_data = sm_data.handle_data(
        endog, exog, "drop", missing_idx=missing_idx, **extra_arrays
    )
    assert_equal(np.asarray(model_data.endog), data["y"].to_numpy()[keep])
    assert_equal(np.asarray(model_data.exog)[:, 1], data["x"].to_numpy()[keep])
    assert_equal(model_data.extra, extra[keep])
    if not nan_in_extra:
        assert_equal(model_data.sigma, sigma[np.ix_(keep, keep)])


@pytest.mark.parametrize("nan_in", ["x", "z"])
@pytest.mark.parametrize("pandas", [False, True])
def test_missing_drop_beta_exog_precision_2d(pandas, nan_in):
    # BetaModel with missing="drop" and an exog_precision with two columns
    # raised an IndexError if a row had a missing value
    rng = np.random.default_rng(20261208)
    nobs = 40
    x = rng.standard_normal(nobs)
    z = rng.uniform(1, 3, nobs)
    mu = 1 / (1 + np.exp(-0.3 - 0.5 * x))
    data = pd.DataFrame({"y": rng.beta(20 * mu, 20 * (1 - mu)), "x": x, "z": z})
    data["const"] = 1.0
    data.loc[[3, 17], nan_in] = np.nan
    complete = data.dropna()
    endog, exog, exog_precision = data["y"], data[["const", "x"]], data[["const", "z"]]
    if not pandas:
        endog, exog, exog_precision = map(np.asarray, (endog, exog, exog_precision))

    res = BetaModel(endog, exog, exog_precision=exog_precision, missing="drop").fit()
    res_complete = BetaModel(
        complete["y"].to_numpy(),
        complete[["const", "x"]].to_numpy(),
        exog_precision=complete[["const", "z"]].to_numpy(),
    ).fit()
    assert_equal(res.nobs, 38)
    assert_equal(res.model.exog_precision, complete[["const", "z"]].to_numpy())
    assert_allclose(res.params, res_complete.params, rtol=1e-10)
    assert_allclose(res.bse, res_complete.bse, rtol=1e-10)


@pytest.mark.parametrize("nan_in", ["y", "x"])
def test_formula_missing_beta_exog_precision_formula(nan_in):
    # BetaModel.from_formula with a precision formula with two columns and a
    # missing value in the variables of the mean formula raised "Shape
    # mismatch between endog/exog and extra 2d arrays"
    rng = np.random.default_rng(1208)
    nobs = 40
    x = rng.standard_normal(nobs)
    z = rng.uniform(1, 3, nobs)
    mu = 1 / (1 + np.exp(-0.3 - 0.5 * x))
    data = pd.DataFrame({"y": rng.beta(20 * mu, 20 * (1 - mu)), "x": x, "z": z})
    data.loc[[3, 17], nan_in] = np.nan

    res = BetaModel.from_formula("y ~ x", data, exog_precision_formula="~ z").fit()
    res_complete = BetaModel.from_formula(
        "y ~ x", data.dropna(), exog_precision_formula="~ z"
    ).fit()
    assert_equal(res.nobs, 38)
    assert_equal(res.model.exog_precision, res_complete.model.exog_precision)
    assert_allclose(res.params, res_complete.params, rtol=1e-10)
    assert_allclose(res.bse, res_complete.bse, rtol=1e-10)


@pytest.mark.parametrize("use_formula", [True, False])
def test_cov_params_subset_pandas(use_formula):
    # cov_params with r_matrix, other or column is not k x k, so it cannot be
    # labelled with the parameter names. Pandas and formula results raised a
    # ValueError (shape mismatch), and a scalar column gave a k x k frame
    # filled with that one variance
    from statsmodels.formula.api import ols
    from statsmodels.stats.contrast import wald_test_noncent

    rng = np.random.default_rng(1)
    df = pd.DataFrame(
        {"a": np.repeat(["x", "y", "z", "w"], 10), "x": rng.standard_normal(40)}
    )
    df["y"] = df["x"] + (df["a"] == "y") + rng.standard_normal(40)
    if use_formula:
        res = ols("y ~ C(a) + x", df).fit()
    else:
        exog = pd.get_dummies(df["a"], prefix="a", drop_first=True, dtype=float)
        exog.insert(0, "const", 1.0)
        exog["x"] = df["x"]
        res = OLS(df["y"], exog).fit()
    cov = res.cov_params()
    assert isinstance(cov, pd.DataFrame)
    assert cov.shape == (5, 5)
    cov_arr = cov.to_numpy()

    r_matrix = np.eye(5)[[1, 2]]
    other = np.eye(5)[[3]]
    cov_r = res.cov_params(r_matrix=r_matrix)
    assert isinstance(cov_r, np.ndarray)
    assert_allclose(cov_r, r_matrix @ cov_arr @ r_matrix.T, rtol=1e-12)
    cov_ro = res.cov_params(r_matrix=r_matrix, other=other)
    assert_allclose(cov_ro, r_matrix @ cov_arr @ other.T, rtol=1e-12)
    assert_allclose(res.cov_params(column=[1, 2]), cov_arr[1:3, 1:3], rtol=1e-12)
    assert_allclose(res.cov_params(column=1), cov_arr[1, 1], rtol=1e-12)
    assert np.ndim(res.cov_params(column=1)) == 0
    # a k x k result keeps the parameter names
    assert_frame_equal(res.cov_params(r_matrix=np.eye(5)), cov)

    # wald_test_noncent uses cov_params(r_matrix=...), with value 0 it is the
    # chi2 Wald statistic
    stat = wald_test_noncent(res.params.to_numpy(), r_matrix, 0, res)
    wald = res.wald_test(r_matrix, use_f=False, scalar=True)
    assert_allclose(stat, wald.statistic, rtol=1e-10)


def test_raise_nonfinite_exog():
    # we raise now in the has constant check before hitting the linear algebra
    from statsmodels.tools.sm_exceptions import MissingDataError

    x = np.arange(10)[:, None] ** ([0.0, 1.0])
    # random numbers for y
    y = np.array([-0.6, -0.1, 0.0, -0.7, -0.5, 0.5, 0.1, -0.8, -2.0, 1.1])

    # -inf is only found by the column minimum, and raised a LinAlgError in the
    # rank computation of the implicit constant check
    for bad_value in [np.inf, -np.inf, np.nan]:
        x[1, 1] = bad_value
        with pytest.raises(MissingDataError, match="exog contains inf or nans"):
            OLS(y, x)


def test_nan_rows_bool_first():
    # a boolean array is data, not a mask of missing rows
    nan_rows = sm_data._nan_rows(
        np.array([True, False, True]), np.array([1.0, np.nan, 2.0])
    )
    assert_equal(nan_rows, [False, True, False])


@pytest.mark.parametrize("pandas", [False, True])
@pytest.mark.parametrize("missing_exog", [False, True])
def test_missing_drop_bool_endog(pandas, missing_exog):
    # GH 5445: a boolean endog failed with missing="drop"
    rng = np.random.default_rng(5445)
    x = np.linspace(0, 1, 50)
    endog = (5 * x - 3 + rng.standard_normal(50)) > 0
    exog = np.column_stack([np.ones(50), x])
    if missing_exog:
        exog[[3, 20], 1] = np.nan
    keep = ~np.isnan(exog).any(axis=1)
    endog_cc = endog[keep]
    exog_cc = exog[keep]
    if pandas:
        endog = pd.Series(endog, name="y")
        exog = pd.DataFrame(exog, columns=["const", "x"])

    data = sm_data.handle_data(endog, exog, "drop")
    assert_equal(np.asarray(data.endog), endog_cc)
    assert_equal(np.asarray(data.exog), exog_cc)

    res = Logit(endog, exog, missing="drop").fit(disp=0)
    res_cc = Logit(endog_cc.astype(float), exog_cc).fit(disp=0)
    assert_allclose(np.asarray(res.params), res_cc.params, rtol=1e-10)
    assert_equal(res.nobs, keep.sum())


@pytest.mark.parametrize("pandas", [False, True])
def test_nan_rows_single_row(pandas):
    # GH 4417: the mask for a single row was squeezed to a scalar
    endog = np.array([1.0])
    exog = np.array([[np.nan]])
    if pandas:
        index = pd.DatetimeIndex(["2017-01-01"])
        endog = pd.Series(endog, index=index)
        exog = pd.DataFrame(exog, index=index)
    nan_rows = sm_data._nan_rows(endog, exog)
    assert nan_rows.shape == (1,)
    assert_equal(nan_rows, [True])


@pytest.mark.parametrize("pandas", [False, True])
@pytest.mark.parametrize("nobs", [1, 3])
def test_missing_drop_all_rows(pandas, nobs):
    # GH 4417: dropping every row gave a KeyError or a zero-size reduction
    endog = np.full(nobs, np.nan)
    exog = np.column_stack([np.ones(nobs), np.arange(nobs, dtype=float)])
    if pandas:
        index = pd.date_range("2017-01-01", periods=nobs, freq="YS")
        endog = pd.Series(endog, index=index)
        exog = pd.DataFrame(exog, index=index, columns=["const", "x"])
    with pytest.raises(MissingDataError, match="All observations"):
        OLS(endog, exog, missing="drop")


# Load a pickle of formula results at the top level of a script, where the
# call stack is shorter than the frame depths that the formula is evaluated in
TOP_LEVEL_LOAD = """
import json
import pickle
import sys

res = pickle.loads(sys.stdin.buffer.read())
print(json.dumps(res.predict(res.model.data.frame.iloc[:3]).tolist()))
"""


@pytest.mark.skipif(PYTHON_IMPL_WASM, reason="no subprocesses in Pyodide")
def test_formula_pickle_load_top_level():
    rs = np.random.RandomState(0)
    df = pd.DataFrame(rs.standard_normal((50, 2)), columns=["x1", "x2"])
    df["y"] = df["x1"] + rs.standard_normal(50)
    df["g"] = np.where(rs.random_sample(50) < 0.5, "a", "b")
    res = OLS.from_formula("y ~ x1 + np.log(x2 ** 2) + C(g)", data=df).fit()
    proc = subprocess.run(
        [sys.executable, "-c", TOP_LEVEL_LOAD],
        input=pickle.dumps(res),
        capture_output=True,
        timeout=300,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr.decode()
    predicted = json.loads(proc.stdout.decode().strip().splitlines()[-1])
    assert_allclose(predicted, res.predict(df.iloc[:3]), rtol=1e-13)


def formula_pickle(monkeypatch, change):
    # Pickle formula results with the state changed by change(state)
    rs = np.random.RandomState(0)
    df = pd.DataFrame(rs.standard_normal((50, 2)), columns=["x1", "x2"])
    df["y"] = df["x1"] + rs.standard_normal(50)
    df["g"] = np.where(rs.random_sample(50) < 0.5, "a", "b")
    res = OLS.from_formula("y ~ x1 + np.log(x2 ** 2) + C(g)", data=df).fit()
    getstate = sm_data.ModelData.__getstate__

    def getstate_changed(self):
        state = getstate(self)
        change(state)
        return state

    with monkeypatch.context() as m:
        m.setattr(sm_data.ModelData, "__getstate__", getstate_changed)
        return res, df, pickle.dumps(res)


def test_formula_pickle_014(monkeypatch):
    # Pickles written by statsmodels 0.14 mark the design to build again with
    # restore_design_info
    def as_014(state):
        state["restore_design_info"] = state.pop("restore_model_spec")

    res, df, pkl = formula_pickle(monkeypatch, as_014)
    res2 = pickle.loads(pkl)
    data = res2.model.data
    assert data.model_spec is not None
    assert "restore_design_info" not in data.__dict__
    assert_allclose(res2.predict(df.iloc[:5]), res.predict(df.iloc[:5]), rtol=1e-13)


def test_formula_pickle_other_columns(monkeypatch):
    def rename(state):
        state["orig_exog"] = state["orig_exog"].add_suffix(" old")

    _, _, pkl = formula_pickle(monkeypatch, rename)
    with pytest.raises(ValueError, match="model was estimated with"):
        pickle.loads(pkl)


@pytest.fixture(params=["patsy", "formulaic"])
def formula_engine(request, monkeypatch):
    pytest.importorskip(request.param)
    monkeypatch.setattr(formula_options, "formula_engine", request.param)
    return request.param


@pytest.mark.thread_unsafe(reason="changes the global formula engine")
def test_formula_pickle_drop_cols(formula_engine):
    # PHReg.from_formula drops the intercept with drop_cols; the pickle loads
    # and predicts with the same columns
    from statsmodels.duration.hazard_regression import PHReg

    rng = np.random.default_rng(0)
    df = pd.DataFrame(rng.standard_normal((50, 2)), columns=["x1", "x2"])
    df["t"] = rng.exponential(size=50)
    res = PHReg.from_formula("t ~ x1 + x2", data=df).fit()
    res2 = pickle.loads(pickle.dumps(res))
    assert res2.model.exog_names == ["x1", "x2"]
    assert_allclose(res2.params, res.params, rtol=1e-13)
    assert_allclose(
        res2.predict(exog=df.iloc[:5]).predicted_values,
        res.predict(exog=df.iloc[:5]).predicted_values,
        rtol=1e-13,
    )


@pytest.mark.thread_unsafe(reason="changes the global formula engine")
def test_formula_pickle_drop_several_cols(formula_engine):
    # Several dropped terms, one of them not leading, are all removed again
    rng = np.random.default_rng(0)
    df = pd.DataFrame(rng.standard_normal((50, 3)), columns=["x1", "x2", "x3"])
    df["y"] = df["x1"] + rng.standard_normal(50)
    res = OLS.from_formula(
        "y ~ x1 + x2 + x3", data=df, drop_cols=["Intercept", "x2"]
    ).fit()
    assert res.model.exog_names == ["x1", "x3"]
    res2 = pickle.loads(pickle.dumps(res))
    assert res2.model.exog_names == ["x1", "x3"]
    assert_allclose(res2.params, res.params, rtol=1e-13)
    assert_allclose(res2.predict(df.iloc[:5]), res.predict(df.iloc[:5]), rtol=1e-13)


def test_formula_pickle_reordered_columns(monkeypatch):
    # The rebuilt design holds every estimated column, but in another order
    def reverse(state):
        state["orig_exog"] = state["orig_exog"].iloc[:, ::-1]

    _, _, pkl = formula_pickle(monkeypatch, reverse)
    with pytest.raises(ValueError, match="model was estimated with"):
        pickle.loads(pkl)


def test_formula_pickle_extra_column(monkeypatch):
    # The model was estimated with a column the rebuilt design does not have
    def extra(state):
        state["orig_exog"] = state["orig_exog"].assign(extra=1.0)

    _, _, pkl = formula_pickle(monkeypatch, extra)
    with pytest.raises(ValueError, match="model was estimated with"):
        pickle.loads(pkl)


def test_formula_pickle_dropped_and_reordered(monkeypatch):
    # Columns left out and the rest reordered: not what drop_cols produces
    def drop_and_reverse(state):
        state["orig_exog"] = state["orig_exog"].iloc[:, 1:].iloc[:, ::-1]

    _, _, pkl = formula_pickle(monkeypatch, drop_and_reverse)
    with pytest.raises(ValueError, match="model was estimated with"):
        pickle.loads(pkl)


def _labelled_endog_exog():
    rng = np.random.default_rng(5129)
    nobs = 30
    labels = [f"r{i}" for i in range(nobs)]
    exog = pd.DataFrame(
        {
            "const": 1.0,
            "x1": rng.standard_normal(nobs),
            "x2": rng.standard_normal(nobs),
        },
        index=labels,
    )
    endog = pd.Series(
        exog.to_numpy() @ [1.0, 0.5, -0.3] + rng.standard_normal(nobs),
        index=labels,
        name="y",
    )
    return endog, exog, rng.permutation(nobs)


LABELLED_MODELS = {
    "OLS": lambda endog, exog, **kw: OLS(endog, exog, **kw).fit(),
    "GLM": lambda endog, exog, **kw: GLM(endog, exog, **kw).fit(),
    "Logit": lambda endog, exog, **kw: Logit(
        (endog > endog.median()).astype(float), exog, **kw
    ).fit(disp=0),
}


@pytest.mark.parametrize("option", [False, True])
@pytest.mark.parametrize("which", ["exog", "endog"])
@pytest.mark.parametrize("model", list(LABELLED_MODELS))
def test_endog_exog_reordered(model, which, option):
    # The same labels in another order are matched to the order of endog,
    # regardless of the option; before, they raised
    fit = LABELLED_MODELS[model]
    endog, exog, perm = _labelled_endog_exog()
    if which == "endog":
        endog = endog.iloc[perm]
    expected = fit(endog, exog.loc[endog.index])
    with option_context("future.match_labels", option):
        with warnings.catch_warnings():
            warnings.simplefilter("error", LabelMatchingWarning)
            res = fit(endog, exog.iloc[perm] if which == "exog" else exog)
    assert_series_equal(res.params, expected.params, rtol=1e-10)
    # the rows follow endog
    assert_series_equal(res.fittedvalues, expected.fittedvalues, rtol=1e-10)
    assert list(res.fittedvalues.index) == list(endog.index)


@pytest.mark.parametrize("option", [False, True])
@pytest.mark.parametrize("model", list(LABELLED_MODELS))
def test_endog_exog_different_labels(model, option):
    endog, exog, _ = _labelled_endog_exog()
    other = exog.set_axis([f"z{i}" for i in range(len(exog))])
    msg = (
        "The indices for endog and exog are not aligned: exog.index and "
        "endog.index have different labels"
    )
    with option_context("future.match_labels", option):
        with pytest.raises(ValueError, match=msg):
            LABELLED_MODELS[model](endog, other)
        # also when only the number of rows differs
        with pytest.raises(ValueError, match=msg):
            LABELLED_MODELS[model](endog, exog.iloc[:-1])
        with pytest.raises(ValueError, match="cannot be matched because the labels"):
            dup = list(exog.index[:-1]) + [exog.index[0]]
            LABELLED_MODELS[model](endog.set_axis(dup), exog.set_axis(dup).iloc[::-1])


@pytest.mark.parametrize("default", ["endog", "exog", "both-shuffled"])
@pytest.mark.parametrize("model", list(LABELLED_MODELS))
def test_endog_exog_default_index(model, default):
    # A default index is paired by position and gets the labels of the other,
    # unless both are 0, 1, ..., n - 1, which are matched by label
    fit = LABELLED_MODELS[model]
    endog, exog, perm = _labelled_endog_exog()
    expected = fit(endog, exog)
    if default == "endog":
        res = fit(endog.reset_index(drop=True), exog)
        labels = exog.index
    elif default == "exog":
        res = fit(endog, exog.reset_index(drop=True))
        labels = endog.index
    else:
        endog = endog.reset_index(drop=True)
        res = fit(endog, exog.reset_index(drop=True).iloc[perm])
        expected = fit(endog, exog.reset_index(drop=True))
        labels = endog.index
    with warnings.catch_warnings():
        warnings.simplefilter("error", LabelMatchingWarning)
        assert_allclose(res.params, expected.params, rtol=1e-10)
    assert_allclose(res.fittedvalues, expected.fittedvalues, rtol=1e-10)
    assert list(res.fittedvalues.index) == list(labels)


@pytest.mark.parametrize("start", [1, 5])
@pytest.mark.parametrize("default", ["endog", "exog"])
@pytest.mark.parametrize("model", list(LABELLED_MODELS))
def test_endog_exog_shifted_index_warns(model, default, start):
    # paired by position as with other labels, but probably a mistake
    fit = LABELLED_MODELS[model]
    endog, exog, _ = _labelled_endog_exog()
    endog, exog = endog.reset_index(drop=True), exog.reset_index(drop=True)
    expected = fit(endog, exog)
    index = pd.RangeIndex(start, start + len(endog))
    other = "exog" if default == "endog" else "endog"
    if other == "exog":
        exog = exog.set_axis(index)
    else:
        endog = endog.set_axis(index)
    match = f"the index of {other} is {start}, ..., {index[-1]}"
    with pytest.warns(ValueWarning, match=match) as record:
        res = fit(endog, exog)
    assert {w.filename for w in record} == {__file__}
    assert_allclose(res.params, expected.params, rtol=1e-10)
    assert list(res.fittedvalues.index) == list(index)


@pytest.mark.parametrize(
    "labels",
    [
        lambda n: np.random.default_rng(5).permutation(2 * n)[:n],
        lambda n: np.delete(np.arange(n + 3), [1, 4, 7]),
        lambda n: np.arange(n) * 2,
        lambda n: np.arange(n, 2 * n),
        lambda n: np.arange(-5, n - 5),
        lambda n: pd.date_range("2001-01-01", periods=n),
        lambda n: [f"r{i}" for i in range(n)],
    ],
    ids=[
        "random-subset",
        "dropped-rows",
        "every-other",
        "no-overlap",
        "negative",
        "dates",
        "str",
    ],
)
def test_endog_exog_default_index_no_warning(labels):
    # pairing by position is usual here, for example after train_test_split
    # with an exog that a transformer returned without its index
    endog, exog, _ = _labelled_endog_exog()
    endog = endog.set_axis(pd.Index(labels(len(endog))))
    with warnings.catch_warnings():
        warnings.simplefilter("error", ValueWarning)
        OLS(endog, exog.reset_index(drop=True))


@pytest.mark.parametrize("model", ["OLS", "GLM"])
def test_endog_exog_reordered_missing_drop(model):
    # The rows are matched before the rows with missing values are dropped
    fit = LABELLED_MODELS[model]
    endog, exog, perm = _labelled_endog_exog()
    endog.iloc[3] = np.nan
    exog.iloc[7, 1] = np.nan
    expected = fit(endog, exog, missing="drop")
    res = fit(endog, exog.iloc[perm], missing="drop")
    assert res.nobs == len(endog) - 2
    assert_series_equal(res.params, expected.params, rtol=1e-10)
    assert_series_equal(res.fittedvalues, expected.fittedvalues, rtol=1e-10)
    with pytest.raises(MissingDataError):
        fit(endog, exog.iloc[perm], missing="raise")


def test_endog_exog_reordered_dates_and_arrays():
    endog, exog, perm = _labelled_endog_exog()
    dates = pd.date_range("2000-01-01", periods=len(endog), freq="D")
    endog, exog = endog.set_axis(dates), exog.set_axis(dates)
    res = OLS(endog, exog.iloc[perm]).fit()
    assert_series_equal(res.params, OLS(endog, exog).fit().params, rtol=1e-10)
    assert res.fittedvalues.index.equals(dates)
    # arrays have no labels and are paired by position
    res = OLS(endog, exog.iloc[perm].to_numpy()).fit()
    expected = OLS(endog.to_numpy(), exog.iloc[perm].to_numpy()).fit()
    assert_allclose(res.params, expected.params, rtol=1e-10)


def test_endog_exog_reordered_keeps_freq():
    # Reordered exog had the dates of endog without their freq, so that a
    # time series model, which reads the dates from exog, inferred the freq
    # with a ValueWarning
    endog, exog, perm = _labelled_endog_exog()
    dates = pd.date_range("2000-01-01", periods=len(endog), freq="MS")
    endog, exog = endog.set_axis(dates), exog.set_axis(dates)
    _, matched = sm_data._match_endog_exog(endog, exog.iloc[perm])
    assert matched.index.freq == dates.freq
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        mod = SARIMAX(endog, exog=exog.iloc[perm], order=(1, 0, 0))
    assert mod._index.equals(dates)
    assert mod._index.freq == dates.freq
    expected = SARIMAX(endog, exog=exog, order=(1, 0, 0))
    assert_equal(mod.exog, expected.exog)
