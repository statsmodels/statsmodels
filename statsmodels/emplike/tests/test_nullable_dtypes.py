"""
pandas data with nullable dtypes in empirical likelihood

The pandas dtypes that hold missing values as ``pd.NA``, such as ``Float64``,
``Int64`` and the pyarrow dtypes, give the results of the float64 data with
NaN in the same places (GH#12267).
"""

import numpy as np
from numpy.testing import assert_allclose
import pandas as pd
import pytest

from statsmodels.emplike.aft_el import emplikeAFT
from statsmodels.emplike.descriptive import DescStat
from statsmodels.emplike.originregress import ELOriginRegress


def _data():
    rng = np.random.default_rng(12267)
    nobs = 40
    exog = pd.DataFrame(
        rng.integers(1, 10, size=(nobs, 2)).astype(float), columns=["x1", "x2"]
    )
    endog = pd.Series(rng.integers(1, 10, size=nobs).astype(float))
    censors = pd.Series(rng.integers(0, 2, size=nobs).astype(float))
    return endog, exog, censors


def test_descstat(nullable_dtype):
    _, data, _ = _data()
    mu = np.array([4.0, 5.0])
    expected = DescStat(data).mv_test_mean(mu, result_object=True)
    result = DescStat(data.astype(nullable_dtype)).mv_test_mean(mu, result_object=True)
    assert_allclose(result.llr, expected.llr, rtol=1e-12)
    assert_allclose(result.pvalue, expected.pvalue, rtol=1e-12)


MODELS = {
    # the params of ELOriginRegress include the intercept, which is 0
    "ELOriginRegress": (
        lambda endog, exog, censors: ELOriginRegress(endog, exog),
        np.array([0.0, 0.5, 0.25]),
    ),
    "emplikeAFT": (emplikeAFT, np.array([0.5, 0.25])),
}


@pytest.mark.parametrize("model", list(MODELS))
def test_predict(nullable_dtype, model):
    endog, exog, censors = _data()
    make_model, params = MODELS[model]
    mod = make_model(endog, exog, censors)
    exog_new = exog.iloc[:8].copy()
    exog_new.iloc[[2, 5], 0] = np.nan
    expected = mod.predict(params, exog_new)
    result = mod.predict(params, exog_new.astype(nullable_dtype))
    assert_allclose(result, expected, rtol=1e-12)
