"""
Tests of the lower case aliases in statsmodels.formula.api
"""

import numpy as np
from numpy.testing import assert_allclose
import pandas as pd
import pytest

import statsmodels.api as sm
import statsmodels.formula.api as smf

COUNT_MODELS = [
    "GeneralizedPoisson",
    "NegativeBinomialP",
    "ZeroInflatedPoisson",
    "ZeroInflatedGeneralizedPoisson",
    "ZeroInflatedNegativeBinomialP",
    "TruncatedLFPoisson",
    "TruncatedLFGeneralizedPoisson",
    "TruncatedLFNegativeBinomialP",
    "HurdleCountModel",
]


@pytest.fixture(scope="module")
def count_data():
    rng = np.random.default_rng(9823)
    nobs = 300
    x = rng.uniform(-1, 1, size=nobs)
    group = np.tile(["a", "b", "c"], nobs // 3)
    counts = rng.poisson(np.exp(1 + 0.3 * x + 0.2 * (group == "b")))
    counts[rng.uniform(size=nobs) < 0.2] = 0
    data = pd.DataFrame({"y": counts, "x": x, "group": group})
    # Missing values are dropped by the formula
    data.loc[7, "x"] = np.nan
    return data


@pytest.mark.parametrize("name", COUNT_MODELS)
def test_count_model_alias(count_data, name):
    # GH 7734, compare with the model for the design matrix
    data = count_data
    if name.startswith("TruncatedLF"):
        data = data[data["y"] > 0]
    complete = data.dropna()
    exog = pd.DataFrame(
        {
            "Intercept": 1.0,
            "group[T.b]": (complete["group"] == "b").astype(float),
            "group[T.c]": (complete["group"] == "c").astype(float),
            "x": complete["x"],
        }
    )
    cls = getattr(sm, name)

    mod = getattr(smf, name.lower())("y ~ x + group", data)
    expected = cls(complete["y"], exog)
    assert type(mod) is cls
    assert mod.formula == "y ~ x + group"
    assert mod.exog_names == expected.exog_names
    assert_allclose(mod.exog, expected.exog)

    res = mod.fit(disp=0)
    res_expected = expected.fit(disp=0)
    assert_allclose(res.llf, res_expected.llf, rtol=1e-8)
    assert_allclose(res.params, res_expected.params, rtol=1e-4, atol=1e-6)
    assert list(res.params.index) == list(res_expected.params.index)
    # predict applies the formula to new data
    assert_allclose(
        res.predict(complete.iloc[:5]),
        res_expected.predict(exog.iloc[:5]),
        rtol=1e-4,
    )


def test_all():
    public = {name for name in vars(smf) if not name.startswith("_")}
    assert public == set(smf.__all__)
