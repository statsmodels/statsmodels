"""
pandas data with nullable dtypes in GAM

The pandas dtypes that hold missing values as ``pd.NA``, such as ``Float64``,
``Int64`` and the pyarrow dtypes, give the results of the float64 data with
NaN in the same places (GH#12267).
"""

import numpy as np
from numpy.testing import assert_allclose
import pandas as pd
import pytest

from statsmodels.gam.api import BSplines, CyclicCubicSplines, GLMGam

NOBS = 60

SMOOTHERS = {
    "BSplines": lambda x: BSplines(x, df=[5, 5], degree=[3, 3]),
    "CyclicCubicSplines": lambda x: CyclicCubicSplines(x, df=[5, 5]),
}


def _data():
    rng = np.random.default_rng(12267)
    x_smooth = pd.DataFrame(
        rng.integers(0, 20, size=(NOBS, 2)).astype(float), columns=["s1", "s2"]
    )
    data = pd.DataFrame({"x1": rng.integers(0, 5, size=NOBS).astype(float)})
    endog = pd.Series(rng.integers(0, 10, size=NOBS).astype(float))
    return endog, data, x_smooth


def _fit(formula=False):
    endog, data, x_smooth = _data()
    smoother = BSplines(x_smooth, df=[5, 5], degree=[3, 3])
    if formula:
        data["y"] = endog
        mod = GLMGam.from_formula(
            "y ~ x1", data=data, smoother=smoother, alpha=[1.0, 1.0]
        )
        # the linear part of the design matrix, recognized by its column names
        exog_new = pd.DataFrame({"Intercept": 1.0, "x1": data["x1"].iloc[:8]})
    else:
        exog = pd.concat([pd.Series(1.0, index=data.index, name="const"), data], axis=1)
        mod = GLMGam(endog, exog, smoother=smoother, alpha=[1.0, 1.0])
        exog_new = exog.iloc[:8].copy()
    res = mod.fit()
    exog_new.iloc[2, 1] = np.nan
    x_smooth_new = x_smooth.iloc[:8].copy()
    x_smooth_new.iloc[5, 0] = np.nan
    return res, exog_new, x_smooth_new


@pytest.mark.parametrize("smoother", list(SMOOTHERS))
def test_smoother(nullable_dtype, smoother):
    _, _, x_smooth = _data()
    expected = SMOOTHERS[smoother](x_smooth)
    result = SMOOTHERS[smoother](x_smooth.astype(nullable_dtype))
    assert_allclose(result.basis, expected.basis, rtol=1e-12)
    assert result.variable_names == ["s1", "s2"]


def test_smoother_missing(nullable_dtype):
    _, _, x_smooth = _data()
    x_smooth.iloc[[4, 9], 0] = np.nan
    # the knots of the variable with NaN are those of its valid values, and
    # its basis columns are NaN in the rows with NaN
    expected = SMOOTHERS["BSplines"](x_smooth)
    result = SMOOTHERS["BSplines"](x_smooth.astype(nullable_dtype))
    assert_allclose(result.basis, expected.basis, rtol=1e-12)
    with pytest.raises(ValueError, match="No data values"):
        CyclicCubicSplines(x_smooth, df=[5, 5])
    with pytest.raises(ValueError, match="No data values"):
        CyclicCubicSplines(x_smooth.astype(nullable_dtype), df=[5, 5])


@pytest.mark.parametrize("method", ["predict", "get_prediction"])
@pytest.mark.parametrize("formula", [False, True], ids=["array", "formula"])
def test_glmgam_predict(nullable_dtype, method, formula):
    res, exog_new, x_smooth_new = _fit(formula)
    expected = getattr(res, method)(exog_new, x_smooth_new)
    result = getattr(res, method)(
        exog_new.astype(nullable_dtype), x_smooth_new.astype(nullable_dtype)
    )
    if method == "get_prediction":
        expected, result = expected.predicted, result.predicted
    assert_allclose(result, expected, rtol=1e-12)


def test_glmgam_predict_basis(nullable_dtype):
    # with transform=False, exog_smooth is the basis of the smooth terms
    res, exog_new, _ = _fit()
    basis = res.model.smoother.basis[:8]
    expected = res.predict(exog_new, basis, transform=False)
    result = res.predict(exog_new.astype(nullable_dtype), basis, transform=False)
    assert_allclose(result, expected, rtol=1e-12)
