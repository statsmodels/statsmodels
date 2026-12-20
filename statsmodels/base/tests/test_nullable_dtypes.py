"""
Tests of pandas data with nullable dtypes in the base results methods

Columns with a nullable dtype, such as ``Float64``, ``Int64`` or a pyarrow
dtype, hold missing values as ``pd.NA``. Such data must give the results of
the float64 data with NaN in the same places, see issue #12267.
"""

import numpy as np
from numpy.testing import assert_allclose
import pandas as pd
import pytest

from statsmodels.base.distributed_estimation import (
    DistributedModel,
    DistributedResults,
)
from statsmodels.discrete.discrete_model import NegativeBinomialP, Poisson
from statsmodels.genmod import families
from statsmodels.genmod.generalized_linear_model import GLM
from statsmodels.othermod.betareg import BetaModel
from statsmodels.regression.linear_model import OLS

NOBS = 60


@pytest.fixture(scope="module")
def data():
    rng = np.random.default_rng(12267)
    x = rng.integers(0, 5, size=(NOBS, 2)).astype(float)
    exog = pd.DataFrame(x, columns=["x1", "x2"])
    exog.insert(0, "const", 1.0)
    # overdispersed counts, so that alpha of NegativeBinomialP is identified
    mu = np.exp(0.5 + 0.2 * x[:, 0])
    endog = pd.Series(rng.negative_binomial(2, 2 / (2 + mu)).astype(float))
    extra = pd.DataFrame(
        rng.integers(0, 5, size=(NOBS, 2)).astype(float), columns=["e1", "e2"]
    )
    groups = pd.DataFrame(
        {"g1": rng.integers(0, 6, NOBS), "g2": rng.integers(0, 5, NOBS)}
    ).astype(float)
    # new exog for prediction, with a missing value
    exog_new = exog.iloc[:5].copy()
    exog_new.iloc[2, 1] = np.nan
    return endog, exog, extra, groups, exog_new


def test_score_test_separate(data, nullable_dtype):
    endog, exog, extra = data[:3]
    res = GLM(endog, exog, family=families.Poisson()).fit()
    expected = res.score_test(exog_extra=extra, hypothesis="separate")
    result = res.score_test(
        exog_extra=extra.astype(nullable_dtype), hypothesis="separate"
    )
    # the tests of the extra columns; those of the estimated parameters are
    # zero up to rounding
    assert_allclose(result.statistic[3:], expected.statistic[3:], rtol=1e-12)
    assert_allclose(result.pvalue[3:], expected.pvalue[3:], rtol=1e-12)


@pytest.mark.parametrize("part", ["mean", "dispersion"])
def test_score_test_two_parts(data, nullable_dtype, part):
    endog, exog, extra = data[:3]
    res = NegativeBinomialP(endog, exog).fit(method="newton", disp=0)

    def score_test(extra):
        exog_extra = (extra, None) if part == "mean" else (None, extra)
        return res.score_test(exog_extra=exog_extra)

    expected = score_test(extra)
    result = score_test(extra.astype(nullable_dtype))
    assert_allclose(result.statistic, expected.statistic, rtol=1e-12)
    assert_allclose(result.pvalue, expected.pvalue, rtol=1e-12)


@pytest.mark.parametrize("model", ["poisson", "beta"])
def test_get_prediction(data, nullable_dtype, model):
    endog, exog = data[:2]
    exog_new = data[4]
    if model == "poisson":
        res = Poisson(endog, exog).fit(method="newton", disp=0)
    else:
        # BetaModel is a GenericLikelihoodModel
        res = BetaModel((endog.clip(upper=9) + 0.5) / 10, exog).fit(disp=0)
    expected = res.get_prediction(exog_new)
    result = res.get_prediction(exog_new.astype(nullable_dtype))
    assert_allclose(result.predicted, expected.predicted, rtol=1e-12)
    assert_allclose(result.se, expected.se, rtol=1e-12)


def test_distributed_results_predict(data, nullable_dtype):
    endog, exog = data[:2]
    exog_new = data[4]

    def data_gen():
        yield endog.iloc[:30], exog.iloc[:30]
        yield endog.iloc[30:], exog.iloc[30:]

    mod = DistributedModel(2, model_class=OLS, results_class=DistributedResults)
    res = mod.fit(data_gen(), parallel_method="sequential", fit_kwds={"alpha": 0.1})
    expected = res.predict(exog_new)
    result = res.predict(exog_new.astype(nullable_dtype))
    assert_allclose(result, expected, rtol=1e-12)


def test_cluster_two_way(data, nullable_dtype):
    endog, exog = data[:2]
    groups = data[3]
    mod = GLM(endog, exog, family=families.Poisson())
    expected = mod.fit(cov_type="cluster", cov_kwds={"groups": groups})
    result = mod.fit(
        cov_type="cluster", cov_kwds={"groups": groups.astype(nullable_dtype)}
    )
    assert_allclose(result.bse, expected.bse, rtol=1e-12)
