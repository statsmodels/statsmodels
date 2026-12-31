"""
pandas data with nullable dtypes in OrderedModel and TLinearModel

The pandas dtypes that hold missing values as ``pd.NA``, such as ``Float64``,
``Int64`` and the pyarrow dtypes, give the results of the float64 data with
NaN in the same places (GH#12267).
"""

import numpy as np
from numpy.testing import assert_allclose
import pandas as pd
import pytest

from statsmodels.miscmodels.ordinal_model import OrderedModel
from statsmodels.miscmodels.tmodel import TLinearModel


def _data():
    rng = np.random.default_rng(12267)
    nobs = 60
    exog = pd.DataFrame(
        rng.integers(0, 5, size=(nobs, 2)).astype(float), columns=["x1", "x2"]
    )
    endog = pd.Series(rng.integers(0, 3, size=nobs).astype(float))
    exog_new = exog.iloc[:8].copy()
    exog_new.iloc[[2, 5], 0] = np.nan
    return endog, exog, exog_new


@pytest.mark.parametrize("which", ["prob", "linpred", "cumprob"])
def test_ordered_model_predict(nullable_dtype, which):
    endog, exog, exog_new = _data()
    mod = OrderedModel(endog, exog, distr="logit")
    params = np.array([0.2, -0.1, 0.3, 0.5])
    expected = mod.predict(params, exog=exog_new, which=which)
    result = mod.predict(params, exog=exog_new.astype(nullable_dtype), which=which)
    assert_allclose(result, expected, rtol=1e-12)


def test_tlinear_model_predict(nullable_dtype):
    endog, exog, exog_new = _data()
    mod = TLinearModel(endog, exog)
    params = np.array([0.5, 0.25, 5.0, 1.0])
    expected = mod.predict(params, exog_new)
    result = mod.predict(params, exog_new.astype(nullable_dtype))
    assert_allclose(result, expected, rtol=1e-12)
