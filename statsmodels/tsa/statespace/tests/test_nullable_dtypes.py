"""
Tests of state space models with pandas data of nullable dtypes

pandas dtypes that hold missing values as ``pd.NA`` (``Float64``, ``Int64``,
pyarrow dtypes, ...) must give the results of the float64 data with NaN in
the same places, see GH#12267. ``np.asarray`` of a DataFrame with two or more
such columns is an object array, so the tests use two-column ``exog`` frames.
"""

import numpy as np
from numpy.testing import assert_allclose
import pandas as pd
import pytest

from statsmodels.tools.sm_exceptions import MissingDataError
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.statespace.dynamic_factor import DynamicFactor
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tsa.statespace.structural import UnobservedComponents
from statsmodels.tsa.statespace.varmax import VARMAX

NOBS = 40
NFCAST = 5

MODELS = {
    "SARIMAX": (1, lambda y, x: SARIMAX(y, exog=x, order=(1, 0, 0))),
    "SARIMAX-state-regression": (
        1,
        lambda y, x: SARIMAX(y, exog=x, order=(1, 0, 0), mle_regression=False),
    ),
    "ARIMA": (1, lambda y, x: ARIMA(y, exog=x, order=(1, 0, 0))),
    "UnobservedComponents": (
        1,
        lambda y, x: UnobservedComponents(y, "llevel", exog=x),
    ),
    "VARMAX": (2, lambda y, x: VARMAX(y, exog=x, order=(1, 0))),
    "DynamicFactor": (
        2,
        lambda y, x: DynamicFactor(y, exog=x, k_factors=1, factor_order=1),
    ),
}


def _data(k_endog):
    rng = np.random.default_rng(12267)
    index = pd.period_range("2000-01", periods=NOBS + NFCAST, freq="M")
    endog = pd.DataFrame(
        rng.integers(0, 10, size=(NOBS + NFCAST, k_endog)).astype(float),
        index=index,
        columns=[f"y{i}" for i in range(k_endog)],
    )
    # missing observations, in the sample and in the extension
    endog.iloc[[3, 10, 25, NOBS + 1], 0] = np.nan
    if k_endog == 1:
        endog = endog.iloc[:, 0]
    exog = pd.DataFrame(
        rng.integers(0, 10, size=(NOBS + NFCAST, 2)).astype(float),
        index=index,
        columns=["x0", "x1"],
    )
    return endog, exog


@pytest.mark.parametrize("model", list(MODELS))
def test_model_nullable_data(model, nullable_dtype):
    k_endog, make = MODELS[model]
    endog, exog = _data(k_endog)
    endog, exog = endog[:NOBS], exog[:NOBS]
    mod = make(endog, exog)
    params = mod.start_params
    expected = mod.smooth(params)
    result = make(endog.astype(nullable_dtype), exog.astype(nullable_dtype))
    result = result.smooth(params)
    assert_allclose(result.llf, expected.llf, rtol=1e-12)
    # the standard errors use complex step differentiation
    assert_allclose(result.bse, expected.bse, rtol=1e-12)
    assert_allclose(result.smoothed_state, expected.smoothed_state, rtol=1e-12)


@pytest.mark.parametrize("model", list(MODELS))
def test_out_of_sample_nullable_exog(model, nullable_dtype):
    k_endog, make = MODELS[model]
    endog, exog = _data(k_endog)
    mod = make(endog[:NOBS], exog[:NOBS])
    res = mod.smooth(mod.start_params)
    new_exog = exog[NOBS:]
    nullable_exog = new_exog.astype(nullable_dtype)

    expected = res.forecast(NFCAST, exog=new_exog)
    result = res.forecast(NFCAST, exog=nullable_exog)
    assert_allclose(result, expected, rtol=1e-12)

    expected = res.get_prediction(start=NOBS - 5, end=NOBS + NFCAST - 1, exog=new_exog)
    result = res.get_prediction(
        start=NOBS - 5, end=NOBS + NFCAST - 1, exog=nullable_exog
    )
    assert_allclose(result.predicted_mean, expected.predicted_mean, rtol=1e-12)
    assert_allclose(result.var_pred_mean, expected.var_pred_mean, rtol=1e-12)

    expected = res.simulate(
        NFCAST, anchor="end", exog=new_exog, rng=np.random.default_rng(0)
    )
    result = res.simulate(
        NFCAST, anchor="end", exog=nullable_exog, rng=np.random.default_rng(0)
    )
    assert_allclose(result, expected, rtol=1e-12)

    # exog with missing values raises
    new_exog = new_exog.copy()
    new_exog.iloc[1, 0] = np.nan
    with pytest.raises(MissingDataError):
        res.forecast(NFCAST, exog=new_exog)
    with pytest.raises(MissingDataError):
        res.forecast(NFCAST, exog=new_exog.astype(nullable_dtype))


def test_sarimax_simple_differencing_forecast(nullable_dtype):
    endog, exog = _data(1)
    params = [0.5, -0.2, 0.3, 2.0]

    def make(y, x):
        return SARIMAX(y, exog=x, order=(1, 1, 0), simple_differencing=True)

    res = make(endog[:NOBS], exog[:NOBS]).smooth(params)
    expected = res.forecast(NFCAST, exog=exog[NOBS:])
    res = make(endog[:NOBS].astype(nullable_dtype), exog[:NOBS].astype(nullable_dtype))
    result = res.smooth(params).forecast(NFCAST, exog=exog[NOBS:])
    assert_allclose(result, expected, rtol=1e-12)


@pytest.mark.parametrize(
    "make",
    [
        lambda y, x: SARIMAX(y, exog=x, trend="c"),
        lambda y, x: ARIMA(y, exog=x, order=(1, 0, 0)),
    ],
    ids=["SARIMAX", "ARIMA"],
)
def test_constant_check_nullable_exog_missing(make, nullable_dtype):
    # the check for a constant column in exog, with a constant trend
    endog, exog = _data(1)
    exog.iloc[4, 1] = np.nan
    with pytest.raises(MissingDataError):
        make(endog, exog)
    with pytest.raises(MissingDataError):
        make(endog, exog.astype(nullable_dtype))


def test_representation_extend(nullable_dtype):
    endog, _ = _data(2)
    mod = VARMAX(endog[:NOBS], order=(1, 0))
    mod.update(mod.start_params)
    expected = mod.ssm.extend(endog[NOBS:]).filter()
    result = mod.ssm.extend(endog[NOBS:].astype(nullable_dtype)).filter()
    assert_allclose(result.llf, expected.llf, rtol=1e-12)
    assert_allclose(result.filtered_state, expected.filtered_state, rtol=1e-12)
