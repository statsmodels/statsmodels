"""
Tests of pandas data with nullable dtypes in the discrete models

pandas dtypes that hold missing values as ``pd.NA``, such as ``Float64``,
``Int64`` and the pyarrow dtypes, give the results of the float64 data with
NaN in the same places, issue #12267.
"""

import numpy as np
from numpy.testing import assert_allclose, assert_equal
import pandas as pd
import pytest

from statsmodels.discrete.count_model import (
    ZeroInflatedGeneralizedPoisson,
    ZeroInflatedNegativeBinomialP,
    ZeroInflatedPoisson,
)
from statsmodels.discrete.discrete_model import (
    GeneralizedPoisson,
    Logit,
    NegativeBinomial,
    NegativeBinomialP,
    Poisson,
    Probit,
)
from statsmodels.discrete.truncated_model import (
    HurdleCountModel,
    TruncatedLFGeneralizedPoisson,
    TruncatedLFNegativeBinomialP,
    TruncatedLFPoisson,
)

NOBS = 50
NEW = 8


def _data():
    rng = np.random.default_rng(12267)
    exog = pd.DataFrame(
        rng.integers(0, 5, size=(NOBS, 2)).astype(float), columns=["a", "b"]
    )
    exog.insert(0, "const", 1.0)
    endog = pd.Series(rng.integers(0, 5, size=NOBS).astype(float), name="y")
    offset = pd.Series(rng.integers(0, 2, size=NOBS).astype(float), name="offset")
    return endog, exog, offset


def _new_exog(exog, rows):
    # the first rows of exog with NaN in a few places
    new = exog.iloc[:NEW].copy()
    new.iloc[rows, 1] = np.nan
    return new


PREDICT_MODELS = [
    (Poisson, [0.2, 0.1, -0.1]),
    (NegativeBinomial, [0.2, 0.1, -0.1, 0.5]),
    (NegativeBinomialP, [0.2, 0.1, -0.1, 0.5]),
    (GeneralizedPoisson, [0.2, 0.1, -0.1, 0.1]),
    (Logit, [0.2, 0.1, -0.1]),
    (Probit, [0.2, 0.1, -0.1]),
    (TruncatedLFPoisson, [0.2, 0.1, -0.1]),
    (TruncatedLFNegativeBinomialP, [0.2, 0.1, -0.1, 0.5]),
    (TruncatedLFGeneralizedPoisson, [0.2, 0.1, -0.1, 0.1]),
    (HurdleCountModel, [0.2, 0.1, -0.1, 0.3, -0.1, 0.1]),
]


@pytest.mark.parametrize(
    "model_class, params",
    PREDICT_MODELS,
    ids=[model_class.__name__ for model_class, _ in PREDICT_MODELS],
)
def test_predict_exog(nullable_dtype, model_class, params):
    endog, exog, _ = _data()
    if model_class in (Logit, Probit):
        endog = (endog > 1).astype(float)
    elif model_class.__name__.startswith("Truncated"):
        # the truncated models need counts larger than the truncation point
        endog = endog + 1
    model = model_class(endog, exog)
    new = _new_exog(exog, [1, 5])
    expected = model.predict(np.array(params), exog=new)
    result = model.predict(np.array(params), exog=new.astype(nullable_dtype))
    assert_allclose(result, expected, rtol=1e-12)


ZERO_INFLATED_MODELS = [
    (ZeroInflatedPoisson, [0.1, -0.2, 0.2, 0.1, -0.1]),
    (ZeroInflatedGeneralizedPoisson, [0.1, -0.2, 0.2, 0.1, -0.1, 0.1]),
    (ZeroInflatedNegativeBinomialP, [0.1, -0.2, 0.2, 0.1, -0.1, 0.5]),
]


@pytest.mark.parametrize("model_class, params", ZERO_INFLATED_MODELS)
def test_zero_inflated_predict(nullable_dtype, model_class, params):
    endog, exog, offset = _data()
    exog_infl = exog[["const", "a"]]
    model = model_class(endog, exog, exog_infl=exog_infl)
    new = _new_exog(exog, [1, 5])
    new_infl = _new_exog(exog_infl, [2, 6])
    new_offset = offset.iloc[:NEW].copy()
    new_offset.iloc[3] = np.nan
    expected = model.predict(
        np.array(params), exog=new, exog_infl=new_infl, offset=new_offset
    )
    result = model.predict(
        np.array(params),
        exog=new.astype(nullable_dtype),
        exog_infl=new_infl.astype(nullable_dtype),
        offset=new_offset.astype(nullable_dtype),
    )
    assert_allclose(result, expected, rtol=1e-12)


@pytest.mark.parametrize("model_class, params", ZERO_INFLATED_MODELS)
def test_zero_inflated_missing_drop(nullable_dtype, model_class, params):
    # a different row with a missing value in endog, exog and exog_infl
    endog, exog, _ = _data()
    exog_infl = exog[["const", "a"]].copy()
    endog.iloc[3] = np.nan
    exog.iloc[13, 1] = np.nan
    exog_infl.iloc[23, 1] = np.nan
    expected = model_class(endog, exog, exog_infl=exog_infl, missing="drop")
    model = model_class(
        endog, exog, exog_infl=exog_infl.astype(nullable_dtype), missing="drop"
    )
    assert len(model.endog) == NOBS - 3
    assert model.exog_names == expected.exog_names
    assert model.exog_infl.dtype == np.float64
    assert_equal(model.exog_infl, expected.exog_infl)
    params = np.array(params)
    assert_allclose(model.loglikeobs(params), expected.loglikeobs(params), rtol=1e-12)
    assert_allclose(model.score(params), expected.score(params), rtol=1e-12)


def test_zero_inflated_offset_series():
    # A float64 offset Series is used by position, as an ndarray offset, also
    # if its index differs from the index of exog. Before, predict aligned it
    # by its index, which gave NaN, and get_prediction raised AttributeError.
    rng = np.random.default_rng(12267)
    nobs = 200
    exog = pd.DataFrame(
        rng.integers(0, 5, size=(nobs, 2)).astype(float), columns=["a", "b"]
    )
    exog.insert(0, "const", 1.0)
    exog_infl = exog[["const", "a"]]
    mu = np.exp(0.5 + 0.2 * exog["a"] - 0.1 * exog["b"])
    prob_infl = 1 / (1 + np.exp(1 - 0.3 * exog["a"]))
    counts = np.where(rng.uniform(size=nobs) < prob_infl, 0, rng.poisson(mu))
    endog = pd.Series(counts.astype(float))
    res = ZeroInflatedPoisson(endog, exog, exog_infl=exog_infl).fit(disp=0)
    new = exog.iloc[:NEW]
    new_infl = exog_infl.iloc[:NEW]
    values = rng.integers(0, 2, size=NEW).astype(float)
    series = pd.Series(values, index=np.arange(NEW) + 100)
    expected = res.predict(new, exog_infl=new_infl, offset=values)
    result = res.predict(new, exog_infl=new_infl, offset=series)
    assert_allclose(result, expected, rtol=1e-12)
    expected = res.get_prediction(new, exog_infl=new_infl, offset=values)
    result = res.get_prediction(new, exog_infl=new_infl, offset=series)
    assert_allclose(result.predicted, expected.predicted, rtol=1e-12)
    assert_allclose(result.se, expected.se, rtol=1e-12)


def test_poisson_diagnostic_zeroinflation_exog_infl(nullable_dtype):
    # without NaN: NaN in exog_infl raises LinAlgError, which is not reliable
    # on all platforms
    endog, exog, _ = _data()
    res = Poisson(endog, exog).fit(disp=0)
    diagnostic = res.get_diagnostic()
    exog_infl = exog[["a", "b"]]
    expected = diagnostic.test_poisson_zeroinflation(
        method="broek", exog_infl=exog_infl
    )
    result = diagnostic.test_poisson_zeroinflation(
        method="broek", exog_infl=exog_infl.astype(nullable_dtype)
    )
    assert_allclose(
        [result.statistic, result.pvalue],
        [expected.statistic, expected.pvalue],
        rtol=1e-12,
    )
