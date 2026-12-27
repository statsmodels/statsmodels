"""
Results of time series models are pandas objects if the data are

Each result has the labels of a related result that was already labelled,
the values are those of the unlabelled results, and NumPy data give arrays.
"""

import numpy as np
from numpy.testing import assert_allclose
import pandas as pd
from pandas.testing import assert_frame_equal, assert_index_equal, assert_series_equal
import pytest

from statsmodels.tsa.api import SARIMAX, VAR, VARMAX, AutoReg
from statsmodels.tsa.exponential_smoothing.ets import ETSModel
from statsmodels.tsa.statespace.dynamic_factor import DynamicFactor

NOBS = 120
INDEX = pd.period_range("2000-01", periods=NOBS, freq="M")
RNG = np.random.default_rng(20261227)
ENDOG = pd.DataFrame(
    RNG.normal(size=(NOBS, 3)) + 0.2 * RNG.normal(size=(NOBS, 3)).cumsum(0),
    index=INDEX,
    columns=["a", "b", "c"],
)
EXOG = pd.DataFrame({"x": RNG.normal(size=NOBS)}, index=INDEX)
SERIES = ENDOG["a"] + 20


@pytest.fixture(scope="module")
def ets_model():
    return ETSModel(SERIES)


@pytest.mark.parametrize("param_index", ["names", "integer"])
def test_ets_params(ets_model, param_index):
    # smooth with fixed parameters, the covariance is that of the approximation
    params = [0.3, 20.0]
    res = ets_model.smooth(params, param_index=param_index)
    names = ets_model.param_names if param_index == "names" else [0, 1]
    assert list(res.params.index) == names
    assert_series_equal(res.zvalues, res.tvalues)
    assert_frame_equal(res.cov_params_approx, res.cov_params())
    assert_frame_equal(res.cov_params_default, res.cov_params())
    assert list(res.cov_params_default.columns) == names
    assert_allclose(res.zvalues, res._results.zvalues)


@pytest.mark.parametrize("index", [None, list("uvwxyz")])
@pytest.mark.parametrize("method", ["exact", "simulated"])
def test_ets_prediction_variance(ets_model, method, index):
    res = ets_model.smooth([0.3, 20.0], param_index="names")
    kwargs = {}
    if method == "simulated":
        kwargs = {"simulate_repetitions": 20, "rng": np.random.default_rng(0)}
    # a new index can only be given to forecasts
    start = NOBS - 2 if index is None else NOBS
    pred = res.get_prediction(
        start=start, end=start + 5, method=method, index=index, **kwargs
    )
    for attr in ("var_pred_mean", "forecast_variance"):
        value = getattr(pred, attr)
        assert isinstance(value, pd.Series)
        assert_index_equal(value.index, pred.predicted_mean.index)
        assert np.all(value > 0)
        assert_allclose(value, pred._results.forecast_variance)


@pytest.mark.parametrize(
    "exog, trend, k_det",
    [(None, "c", 1), (None, "n", 0), (EXOG, "ct", 3), (EXOG, "n", 1)],
)
def test_var_parts(exog, trend, k_det):
    res = VAR(ENDOG, exog=exog).fit(2, trend=trend)
    res_np = VAR(np.asarray(ENDOG), exog=None if exog is None else np.asarray(exog))
    res_np = res_np.fit(2, trend=trend)
    for name in ("stderr", "tvalues", "pvalues"):
        full = getattr(res, name)
        det, lagged = getattr(res, f"{name}_dt"), getattr(res, f"{name}_endog_lagged")
        assert len(det) == k_det
        assert_frame_equal(det, full.iloc[:k_det])
        assert_frame_equal(lagged, full.iloc[k_det:])
        assert lagged.index[0] == "L1.a"
        for part in ("dt", "endog_lagged"):
            value = getattr(res_np, f"{name}_{part}")
            assert isinstance(value, np.ndarray)
            assert_allclose(getattr(res, f"{name}_{part}"), value)


def test_var_resid_corr():
    res = VAR(ENDOG).fit(1)
    expected = np.corrcoef(res.resid, rowvar=False)
    expected = pd.DataFrame(expected, index=ENDOG.columns, columns=ENDOG.columns)
    assert_frame_equal(res.resid_corr, expected)
    assert isinstance(VAR(np.asarray(ENDOG)).fit(1).resid_corr, np.ndarray)


@pytest.mark.parametrize("alternative", ["two-sided", "larger", "smaller"])
def test_prediction_t_test(alternative):
    res = AutoReg(SERIES, 1).fit()
    pred = res.get_prediction(NOBS - 2, NOBS + 2)
    stat, pvalue = pred.t_test(value=20, alternative=alternative)
    assert isinstance(pvalue, pd.Series)
    assert_index_equal(pvalue.index, stat.index)
    pred_np = AutoReg(np.asarray(SERIES), 1).fit().get_prediction(NOBS - 2, NOBS + 2)
    pvalue_np = pred_np.t_test(value=20, alternative=alternative)[1]
    assert_allclose(pvalue, pvalue_np)


def test_statespace_prediction_t_test():
    params = [0.5, 1.0]
    pred = SARIMAX(SERIES).smooth(params).get_prediction(NOBS - 2, NOBS + 2)
    stat, pvalue = pred.t_test(value=20)
    assert_index_equal(pvalue.index, stat.index)
    mod = VARMAX(ENDOG[["a", "b"]], order=(1, 0))
    pred = mod.smooth(mod.start_params).get_prediction(NOBS - 2, NOBS + 2)
    stat, pvalue = pred.t_test()
    assert isinstance(pvalue, pd.DataFrame)
    assert_index_equal(pvalue.index, stat.index)
    assert_index_equal(pvalue.columns, stat.columns)
    pred = SARIMAX(np.asarray(SERIES)).smooth(params).get_prediction(NOBS - 2, NOBS + 2)
    assert isinstance(pred.t_test()[1], np.ndarray)


def test_dynamic_factor_coefficients_of_determination():
    mod = DynamicFactor(ENDOG, k_factors=2, factor_order=1)
    value = mod.smooth(mod.start_params).coefficients_of_determination
    assert isinstance(value, pd.DataFrame)
    assert list(value.index) == ["a", "b", "c"]
    assert list(value.columns) == ["f1", "f2"]
    mod_np = DynamicFactor(np.asarray(ENDOG), k_factors=2, factor_order=1)
    value_np = mod_np.smooth(mod.start_params).coefficients_of_determination
    assert isinstance(value_np, np.ndarray)
    assert_allclose(value, value_np)
