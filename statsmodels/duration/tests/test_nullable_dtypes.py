"""
pandas data with nullable dtypes in the duration models

The pandas dtypes that hold missing values as ``pd.NA``, such as ``Float64``,
``Int64``, ``boolean`` and the pyarrow dtypes, give the results of the float64
data with NaN in the same places (GH#12267).
"""

import numpy as np
from numpy.testing import assert_allclose
import pandas as pd
import pytest

from statsmodels.duration.hazard_regression import PHReg
from statsmodels.duration.survfunc import CumIncidenceRight, SurvfuncRight, survdiff


def _data():
    rng = np.random.default_rng(12267)
    nobs = 40
    time = pd.Series(rng.integers(1, 20, size=nobs).astype(float))
    status = pd.Series(rng.integers(0, 2, size=nobs).astype(float))
    # The causes 1 and 2 of a cumulative incidence function, 0 is censoring
    cause = pd.Series(rng.integers(0, 3, size=nobs).astype(float))
    group = pd.Series(rng.integers(0, 2, size=nobs).astype(float))
    strata = pd.Series(rng.integers(0, 2, size=nobs).astype(float))
    exog = pd.DataFrame(
        rng.integers(0, 5, size=(nobs, 2)).astype(float), columns=["x1", "x2"]
    )
    return time, status, cause, group, strata, exog


@pytest.mark.parametrize("pred_type", ["lhr", "hr", "surv", "cumhaz"])
def test_phreg_predict(nullable_dtype, pred_type):
    time, status, _, _, _, exog = _data()
    mod = PHReg(time, exog, status=status)
    params = np.array([0.2, -0.1])
    cov_params = np.array([[0.04, 0.01], [0.01, 0.09]])
    exog_new = exog.iloc[:10].copy()
    exog_new.iloc[[2, 5], 0] = np.nan
    kwds = {"endog": time.iloc[:10], "cov_params": cov_params, "pred_type": pred_type}
    expected = mod.predict(params, exog=exog_new, **kwds)
    result = mod.predict(params, exog=exog_new.astype(nullable_dtype), **kwds)
    assert_allclose(result.predicted_values, expected.predicted_values, rtol=1e-12)
    if pred_type == "lhr":
        assert_allclose(result.standard_errors, expected.standard_errors, rtol=1e-12)


@pytest.mark.parametrize("dimred", [True, False])
def test_cum_incidence_right_exog(nullable_dtype, dimred):
    time, _, cause, _, _, exog = _data()
    expected = CumIncidenceRight(time, cause, exog=exog, dimred=dimred)
    result = CumIncidenceRight(
        time, cause, exog=exog.astype(nullable_dtype), dimred=dimred
    )
    assert_allclose(result.times, expected.times, rtol=1e-12)
    assert_allclose(result.cinc, expected.cinc, rtol=1e-12)


@pytest.mark.parametrize("arg", ["status", "strata"])
def test_survdiff_boolean(arg):
    # A boolean Series with NA is an object array, not a float array with NaN
    time, status, _, group, strata, _ = _data()
    data = {"status": status, "strata": strata}
    data[arg].iloc[[3, 8]] = np.nan
    expected = survdiff(time, data["status"], group, strata=data["strata"])
    data[arg] = data[arg].astype("boolean")
    result = survdiff(time, data["status"], group, strata=data["strata"])
    assert_allclose(result, expected, rtol=1e-12)


def test_survfunc_right_exog(nullable_dtype):
    time, status, _, _, _, exog = _data()
    expected = SurvfuncRight(time, status, exog=exog)
    result = SurvfuncRight(time, status, exog=exog.astype(nullable_dtype))
    assert_allclose(result.surv_times, expected.surv_times, rtol=1e-12)
    assert_allclose(result.surv_prob, expected.surv_prob, rtol=1e-12)


@pytest.mark.parametrize(
    "cls, kwds",
    [
        (CumIncidenceRight, {"dimred": True}),
        (CumIncidenceRight, {"dimred": False}),
        (SurvfuncRight, {}),
    ],
)
def test_kernel_exog_missing_raises(nullable_dtype, cls, kwds):
    # Missing values in exog are not supported, pd.NA raises as NaN does
    time, status, cause, _, _, exog = _data()
    exog.iloc[3, 1] = np.nan
    endog = cause if cls is CumIncidenceRight else status
    with pytest.raises(ValueError, match="exog contains NaN or infinite"):
        cls(time, endog, exog=exog, **kwds)
    with pytest.raises(ValueError, match="exog contains NaN or infinite"):
        cls(time, endog, exog=exog.astype(nullable_dtype), **kwds)
