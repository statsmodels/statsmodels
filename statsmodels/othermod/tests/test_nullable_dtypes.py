"""
pandas data with nullable dtypes in BetaModel

The pandas dtypes that hold missing values as ``pd.NA``, such as ``Float64``,
``Int64`` and the pyarrow dtypes, give the results of the float64 data with
NaN in the same places (GH#12267).
"""

import numpy as np
from numpy.testing import assert_allclose
import pandas as pd
import pytest

from statsmodels.othermod.betareg import BetaModel

PREDICT = {
    "mean": lambda mod, params, exog, exog_prec: mod.predict(
        params, exog, exog_prec, which="mean"
    ),
    "linear": lambda mod, params, exog, exog_prec: mod.predict(
        params, exog, exog_prec, which="linear"
    ),
    "var": lambda mod, params, exog, exog_prec: mod.predict(
        params, exog, exog_prec, which="var"
    ),
    "get_distribution": lambda mod, params, exog, exog_prec: mod.get_distribution(
        params, exog, exog_prec
    ).mean(),
}


@pytest.mark.parametrize("method", list(PREDICT))
def test_beta_model_predict(nullable_dtype, method):
    rng = np.random.default_rng(12267)
    nobs = 60
    exog = pd.DataFrame(
        {"const": 1.0, "x1": rng.integers(0, 10, size=nobs).astype(float)}
    )
    exog_prec = pd.DataFrame(
        {"const": 1.0, "z1": rng.integers(0, 5, size=nobs).astype(float)}
    )
    endog = pd.Series(rng.integers(1, 10, size=nobs) / 10)
    mod = BetaModel(endog, exog, exog_precision=exog_prec)
    params = np.array([-0.5, 0.1, 2.0, 0.1])
    exog_new = exog.iloc[:8].copy()
    exog_new.iloc[[2, 5], 1] = np.nan
    exog_prec_new = exog_prec.iloc[:8].copy()
    exog_prec_new.iloc[3, 1] = np.nan

    predict = PREDICT[method]
    expected = predict(mod, params, exog_new, exog_prec_new)
    result = predict(
        mod,
        params,
        exog_new.astype(nullable_dtype),
        exog_prec_new.astype(nullable_dtype),
    )
    assert_allclose(result, expected, rtol=1e-12)
