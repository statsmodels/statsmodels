"""Results of discrete models with pandas data have the labels of the data"""

import pickle

import numpy as np
from numpy.testing import assert_allclose
import pandas as pd
from pandas.testing import assert_frame_equal, assert_index_equal
import pytest

from statsmodels.discrete.conditional_models import ConditionalMNLogit
from statsmodels.discrete.count_model import (
    ZeroInflatedGeneralizedPoisson,
    ZeroInflatedNegativeBinomialP,
    ZeroInflatedPoisson,
)
from statsmodels.discrete.discrete_model import (
    GeneralizedPoisson,
    Logit,
    MNLogit,
    NegativeBinomial,
    NegativeBinomialP,
    Poisson,
    Probit,
)
from statsmodels.discrete.truncated_model import (
    HurdleCountModel,
    TruncatedLFPoisson,
)
from statsmodels.miscmodels.ordinal_model import OrderedModel
from statsmodels.othermod.betareg import BetaModel
from statsmodels.regression.quantile_regression import QuantRegSmoothed

NOBS = 300
RNG = np.random.default_rng(0)
INDEX = pd.Index([f"r{i}" for i in range(NOBS)])
EXOG = pd.DataFrame({"const": 1.0, "x1": RNG.normal(size=NOBS)}, index=INDEX)
# overdispersed, so that the dispersion is not at its boundary
MEAN = np.exp(0.6 + 0.3 * EXOG["x1"]) * RNG.gamma(2, 1 / 2, size=NOBS)
COUNTS = pd.Series(RNG.poisson(MEAN), index=INDEX)
BINARY = (COUNTS > 1).astype(int)
CATEGORIES = COUNTS.clip(upper=2).map({0: "a", 1: "b", 2: "c"})
PROPORTION = 1 / (1 + np.exp(-0.3 * EXOG["x1"] - RNG.normal(size=NOBS)))

COUNT_MODELS = [
    Poisson,
    NegativeBinomial,
    NegativeBinomialP,
    GeneralizedPoisson,
    ZeroInflatedPoisson,
    ZeroInflatedNegativeBinomialP,
    ZeroInflatedGeneralizedPoisson,
]


def _check_rows(res, name):
    value = getattr(res, name)
    assert isinstance(value, pd.Series)
    assert_index_equal(value.index, INDEX)
    assert_allclose(value, getattr(res._results, name), rtol=1e-12)


def _check_cov(res, name):
    value = getattr(res, name)
    assert isinstance(value, pd.DataFrame)
    names = res.cov_params().index
    assert_index_equal(value.index, names)
    assert_index_equal(value.columns, names)
    assert_allclose(value, getattr(res._results, name), rtol=1e-12)


def _check_residuals(res, endog):
    _check_rows(res, "resid_response")
    _check_rows(res, "resid_pearson")
    assert_allclose(res.resid_response, endog - res.predict(EXOG), atol=1e-10)
    _check_cov(res, "im_ratio")


@pytest.mark.parametrize("cls", COUNT_MODELS)
@pytest.mark.filterwarnings("ignore:.*onverge")
@pytest.mark.parametrize("method", ["fit", "fit_regularized"])
def test_count(cls, method):
    kwds = {"alpha": 0.5} if method == "fit_regularized" else {}
    res = getattr(cls(COUNTS, EXOG), method)(disp=0, maxiter=200, **kwds)
    _check_rows(res, "resid_response")
    _check_rows(res, "resid_pearson")
    _check_cov(res, "im_ratio")
    if cls in (Poisson, NegativeBinomial):
        _check_residuals(res, COUNTS)


def test_truncated_and_hurdle():
    res = HurdleCountModel(COUNTS, EXOG).fit(disp=0)
    _check_rows(res, "resid_response")
    _check_rows(res, "resid_pearson")
    _check_cov(res, "im_ratio")

    keep = COUNTS > 0
    res = TruncatedLFPoisson(COUNTS[keep], EXOG[keep]).fit(disp=0)
    for name in ("resid_response", "resid_pearson"):
        value = getattr(res, name)
        assert isinstance(value, pd.Series)
        assert_index_equal(value.index, INDEX[keep])


@pytest.mark.parametrize("cls", [Logit, Probit])
def test_binary_regularized(cls):
    res = cls(BINARY, EXOG).fit_regularized(alpha=0.5, disp=0)
    _check_residuals(res, BINARY)
    _check_rows(res, "resid_dev")


@pytest.mark.parametrize("method", ["fit", "fit_regularized"])
def test_mnlogit(method):
    kwds = {"alpha": 0.5} if method == "fit_regularized" else {}
    res = getattr(MNLogit(CATEGORIES, EXOG), method)(disp=0, **kwds)
    # the columns of predict, in the order of the categories
    prob = res.predict(EXOG)
    dummies = pd.get_dummies(CATEGORIES, dtype=float)
    assert_frame_equal(res.resid_response, dummies - prob, check_names=False)
    expected = (dummies - prob) / np.sqrt(prob * (1 - prob))
    assert_frame_equal(res.resid_pearson, expected, check_names=False)

    # the linear predictor of the reference category, 0, is left out
    linear = res.predict(EXOG, which="linear")
    assert list(res.fittedvalues.columns) == ["b", "c"]
    assert_frame_equal(res.fittedvalues, linear[["b", "c"]], check_names=False)

    _check_rows(res, "resid_misclassified")
    _check_cov(res, "im_ratio")
    ci = res.conf_int()
    assert_index_equal(ci.index, res.cov_params().index)
    assert_allclose(ci, res._results.conf_int().reshape((-1, 2)), rtol=1e-12)


def test_mnlogit_pickle():
    res = MNLogit(CATEGORIES, EXOG).fit(disp=0)
    loaded = pickle.loads(pickle.dumps(res))
    assert_frame_equal(loaded.fittedvalues, res.fittedvalues)
    assert_frame_equal(loaded.resid_response, res.resid_response)


def test_conditional_mnlogit_fittedvalues():
    # groups without variation in endog are dropped
    groups = pd.Series(np.tile(np.arange(60), 5), index=INDEX)
    endog = COUNTS.clip(upper=2).where(groups != 3, 1)
    with pytest.warns(UserWarning, match="Dropped"):
        model = ConditionalMNLogit(endog, EXOG[["x1"]], groups=groups)
    res = model.fit(start_params=np.zeros(2), disp=0)
    fitted = res.fittedvalues
    assert isinstance(fitted, pd.DataFrame)
    expected = EXOG.loc[fitted.index, ["x1"]].to_numpy() @ np.asarray(res.params)
    assert_allclose(fitted, expected, rtol=1e-12)


@pytest.mark.parametrize("cls", [Logit, Poisson, MNLogit])
def test_cov_params_default(cls):
    endog = {Logit: BINARY, Poisson: COUNTS, MNLogit: CATEGORIES}[cls]
    res = cls(endog, EXOG).fit(cov_type="HC0", disp=0)
    assert_frame_equal(res.cov_params_default, res.cov_params())


def test_ordered():
    endog = COUNTS.clip(upper=2)
    model = OrderedModel(endog, EXOG[["x1"]], distr="logit")
    _check_rows(model.fit(method="bfgs", disp=0), "resid_prob")


def test_beta():
    res = BetaModel(PROPORTION, EXOG, exog_precision=EXOG).fit(disp=0)
    _check_rows(res, "resid_pearson")
    _check_rows(res, "fitted_precision")


def test_arrays_stay_arrays():
    exog = EXOG.to_numpy()
    res = Poisson(COUNTS.to_numpy(), exog).fit(cov_type="HC0", disp=0)
    names = ["resid_response", "resid_pearson", "im_ratio", "cov_params_default"]
    for name in names:
        assert type(getattr(res, name)) is np.ndarray
    endog = COUNTS.clip(upper=2).to_numpy()
    res = MNLogit(endog, exog).fit_regularized(alpha=0.5, disp=0)
    for name in ("resid_response", "resid_pearson", "fittedvalues", "im_ratio"):
        assert type(getattr(res, name)) is np.ndarray
    assert res.conf_int().shape == (2, 2, 2)


@pytest.mark.parametrize(
    "fit",
    [
        lambda f: OrderedModel(f(COUNTS.clip(upper=2)), f(EXOG[["x1"]])).fit(
            method="bfgs", disp=0
        ),
        lambda f: BetaModel(f(PROPORTION), f(EXOG), exog_precision=f(EXOG)).fit(disp=0),
        lambda f: QuantRegSmoothed(f(PROPORTION), f(EXOG)).fit(),
    ],
    ids=["OrderedModel", "BetaModel", "QuantRegSmoothed"],
)
def test_generic_likelihood(fit):
    res = fit(lambda x: x)
    names = res.params.index
    # QuantRegSmoothed has no covariances that are based on a likelihood
    likelihood = not isinstance(res.model, QuantRegSmoothed)
    covs = ("covjac", "covjhj") if likelihood else ()
    bses = ("bsejac", "bsejhj") if likelihood else ()
    for name in ("hessv", *covs):
        _check_cov(res, name)
    for name in bses:
        value = getattr(res, name)
        assert isinstance(value, pd.Series)
        assert_index_equal(value.index, names)
        assert_allclose(value, getattr(res._results, name), rtol=1e-12)
    # one row for each observation and one column for each parameter
    assert_index_equal(res.score_obsv.index, INDEX)
    assert_index_equal(res.score_obsv.columns, names)
    assert_allclose(res.score_obsv, res._results.score_obsv, rtol=1e-12)

    res = fit(np.asarray)
    for name in ("hessv", "score_obsv", *covs, *bses):
        assert type(getattr(res, name)) is np.ndarray, name
