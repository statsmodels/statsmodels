"""
Tests of time series functions and models with pandas data with nullable
dtypes, which hold missing values as ``pd.NA`` (issue #12267). The results
must be those of the same data as float64 with NaN in the same places.
"""

from functools import partial

import numpy as np
from numpy.testing import assert_allclose
import pandas as pd
import pytest

from statsmodels.tools.sm_exceptions import MissingDataError
from statsmodels.tsa.ar_model import AutoReg
from statsmodels.tsa.ardl import ARDL, UECM
from statsmodels.tsa.regime_switching.markov_autoregression import (
    MarkovAutoregression,
)
from statsmodels.tsa.regime_switching.markov_regression import MarkovRegression
from statsmodels.tsa.stattools import breakvar_heteroskedasticity_test
from statsmodels.tsa.tsatools import detrend, lagmat2ds

NOBS = 60
COLUMNS = ["x0", "x1"]


def _frame(rng, nobs, index=None):
    values = rng.integers(0, 10, size=(nobs, 2)).astype(float)
    return pd.DataFrame(values, columns=COLUMNS, index=index)


@pytest.fixture
def ar_data():
    rng = np.random.default_rng(12267)
    endog = pd.Series(rng.integers(0, 10, size=NOBS).astype(float), name="y")
    exog = _frame(rng, NOBS)
    # A replacement exog and an out-of-sample exog with missing values
    exog_new = _frame(rng, NOBS)
    exog_new.iloc[[20, 41], 0] = np.nan
    exog_oos = _frame(rng, 5, index=pd.RangeIndex(NOBS, NOBS + 5))
    exog_oos.iloc[2, 1] = np.nan
    return endog, exog, exog_new, exog_oos


MODELS = {
    "AutoReg": lambda endog, exog: AutoReg(endog, 2, exog=exog),
    "ARDL": lambda endog, exog: ARDL(endog, 2, exog, 2),
    "UECM": lambda endog, exog: UECM(endog, 2, exog, 2),
}


@pytest.mark.parametrize(
    "model, method",
    [
        ("AutoReg", "forecast"),
        ("AutoReg", "predict"),
        ("AutoReg", "dynamic"),
        ("ARDL", "forecast"),
        ("ARDL", "predict"),
        ("ARDL", "dynamic"),
        ("UECM", "predict"),
    ],
)
def test_prediction_exog(ar_data, nullable_dtype, model, method):
    endog, exog, exog_new, exog_oos = ar_data
    res = MODELS[model](endog, exog).fit()

    def predict(exog_new, exog_oos):
        if method == "forecast":
            return res.forecast(5, exog=exog_oos)
        if method == "predict":
            return res.predict(exog=exog_new)
        return res.predict(exog=exog_new, dynamic=30)

    expected = predict(exog_new, exog_oos)
    result = predict(exog_new.astype(nullable_dtype), exog_oos.astype(nullable_dtype))
    assert_allclose(result, expected, rtol=1e-12)


def test_ardl_predict_fixed_oos(ar_data, nullable_dtype):
    endog, exog, _, exog_oos = ar_data
    res = ARDL(endog, 2, fixed=exog).fit()
    expected = res.predict(start=NOBS, end=NOBS + 4, fixed_oos=exog_oos)
    result = res.predict(
        start=NOBS, end=NOBS + 4, fixed_oos=exog_oos.astype(nullable_dtype)
    )
    assert_allclose(result, expected, rtol=1e-12)


@pytest.mark.parametrize("missing", [False, True])
def test_autoreg_append_frame(ar_data, nullable_dtype, missing):
    endog, exog, _, exog_oos = ar_data
    # A model of arrays, to which pandas data are appended
    res = AutoReg(endog.to_numpy(), 2, exog=exog.to_numpy()).fit()
    endog_new = pd.Series([3.0, 1.0, 4.0, 1.0, 5.0], index=exog_oos.index)
    exog_new = exog_oos if missing else exog_oos.fillna(2.0)
    if missing:
        with pytest.raises(MissingDataError):
            res.append(endog_new, exog=exog_new)
        with pytest.raises(MissingDataError):
            res.append(endog_new, exog=exog_new.astype(nullable_dtype))
        return
    expected = res.append(endog_new, exog=exog_new).fittedvalues
    result = res.append(endog_new, exog=exog_new.astype(nullable_dtype)).fittedvalues
    assert_allclose(result, expected, rtol=1e-12)


MARKOV = {
    "MarkovRegression": partial(MarkovRegression, k_regimes=2),
    "MarkovAutoregression": partial(MarkovAutoregression, k_regimes=2, order=1),
}


@pytest.mark.parametrize("model", list(MARKOV))
def test_markov_exog_frame_array_endog(ar_data, nullable_dtype, model):
    endog, exog, _, _ = ar_data
    mod = MARKOV[model](endog.to_numpy(), exog=exog)
    params = mod.start_params
    expected = mod.loglike(params)
    result = MARKOV[model](endog.to_numpy(), exog=exog.astype(nullable_dtype))
    assert_allclose(result.loglike(params), expected, rtol=1e-12)


@pytest.mark.parametrize("model", list(MARKOV))
@pytest.mark.parametrize("arg", ["exog", "exog_tvtp"])
def test_markov_missing_raises(ar_data, nullable_dtype, model, arg):
    endog, _, exog_new, _ = ar_data
    with pytest.raises(MissingDataError):
        MARKOV[model](endog, **{arg: exog_new})
    with pytest.raises(MissingDataError):
        MARKOV[model](endog, **{arg: exog_new.astype(nullable_dtype)})


@pytest.mark.parametrize("model", list(MARKOV))
def test_markov_regime_transition_matrix(ar_data, nullable_dtype, model):
    endog, exog, exog_new, _ = ar_data
    mod = MARKOV[model](endog, exog_tvtp=exog)
    params = mod.start_params.copy()
    params[mod.parameters["regime_transition"]] = [0.2, -0.1, -0.3, 0.1]
    expected = mod.regime_transition_matrix(params, exog_tvtp=exog_new)
    result = mod.regime_transition_matrix(
        params, exog_tvtp=exog_new.astype(nullable_dtype)
    )
    assert_allclose(result, expected, rtol=1e-12)


def test_breakvar_heteroskedasticity_test(ar_data, nullable_dtype):
    _, _, resid, _ = ar_data
    expected = breakvar_heteroskedasticity_test(resid)
    result = breakvar_heteroskedasticity_test(resid.astype(nullable_dtype))
    assert_allclose(result.statistic, expected.statistic, rtol=1e-12)
    assert_allclose(result.pvalue, expected.pvalue, rtol=1e-12)


@pytest.mark.parametrize(
    "func, transpose",
    [
        (partial(detrend, order=0), False),
        (partial(detrend, order=1), False),
        (partial(detrend, order=2, axis=1), True),
        (partial(lagmat2ds, maxlag0=2), False),
    ],
    ids=["detrend-0", "detrend-1", "detrend-2-axis-1", "lagmat2ds"],
)
def test_tsatools_frame(ar_data, nullable_dtype, func, transpose):
    _, _, x, _ = ar_data
    x = x.T if transpose else x
    expected = func(x)
    result = func(x.astype(nullable_dtype))
    assert type(result) is type(expected)
    assert_allclose(result, expected, rtol=1e-12)
