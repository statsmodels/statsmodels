"""
Labels of a Series of penalty weights in fit_regularized

A Series ``alpha`` is paired with the parameters by label, see
docs/source/labelled_inputs.rst. Coordinate descent (OLS, GLM, PHReg,
ConditionalLogit) and the L1 fit of MixedLM raised a KeyError for labels that
are not integers, so they match by label regardless of the option. The other
fits paired the weights by position and warn where matching would change the
result.
"""

import warnings

import numpy as np
from numpy.testing import assert_allclose
import pandas as pd
import pytest

import statsmodels.api as sm
from statsmodels.discrete.conditional_models import ConditionalLogit
from statsmodels.discrete.count_model import ZeroInflatedPoisson
from statsmodels.discrete.truncated_model import (
    HurdleCountModel,
    TruncatedLFPoisson,
)
from statsmodels.tools.sm_exceptions import LabelMatchingWarning

NOBS = 120


@pytest.fixture(scope="module")
def data():
    rng = np.random.default_rng(91235)
    exog = pd.DataFrame(
        {
            "const": 1.0,
            "x1": rng.standard_normal(NOBS),
            "x2": rng.standard_normal(NOBS),
        }
    )
    lin = exog @ [0.5, 1.0, 3.0]
    groups = np.repeat(np.arange(NOBS // 5), 5)
    mean = np.exp(0.2 + 0.3 * exog["x1"])
    return {
        "exog": exog,
        "y": lin + rng.standard_normal(NOBS),
        "ybin": (lin + rng.logistic(size=NOBS) > 1).astype(float),
        "count": pd.Series(rng.poisson(mean)),
        # overdispersed counts for the models with a dispersion parameter
        "nbcount": pd.Series(rng.poisson(mean * rng.gamma(2.0, 0.5, NOBS))),
        "ymixed": lin + rng.standard_normal(NOBS // 5)[groups]
        + rng.standard_normal(NOBS),
        "weights": rng.uniform(0.5, 2, NOBS),
        "time": rng.exponential(1, NOBS),
        "groups": groups,
    }


def _ols(d):
    return sm.OLS(d["y"], d["exog"]), {"L1_wt": 1.0}


def _ols_net(d):
    return sm.OLS(d["y"], d["exog"]), {"L1_wt": 0.5}


def _ols_ridge(d):
    return sm.OLS(d["y"], d["exog"]), {"L1_wt": 0.0}


def _wls(d):
    return sm.WLS(d["y"], d["exog"], weights=d["weights"]), {"L1_wt": 1.0}


def _gls(d):
    return sm.GLS(d["y"], d["exog"], sigma=d["weights"]), {"L1_wt": 0.0}


def _glm(d):
    return sm.GLM(d["y"], d["exog"]), {"L1_wt": 1.0}


def _glm_ridge(d):
    return sm.GLM(d["y"], d["exog"]), {"L1_wt": 0.0}


def _glm_slsqp(d):
    return sm.GLM(d["y"], d["exog"]), {"method": "l1_slsqp"}


def _logit(d):
    return sm.Logit(d["ybin"], d["exog"]), {"disp": 0}


def _poisson(d):
    return sm.Poisson(d["count"], d["exog"]), {"disp": 0}


def _negbin(d):
    return sm.NegativeBinomial(d["nbcount"], d["exog"]), {"disp": 0}


def _genpoisson(d):
    return sm.GeneralizedPoisson(d["nbcount"], d["exog"]), {"disp": 0}


def _negbinp(d):
    return sm.NegativeBinomialP(d["nbcount"], d["exog"]), {"disp": 0}


def _zip(d):
    return ZeroInflatedPoisson(d["count"], d["exog"]), {"disp": 0}


def _truncated(d):
    return TruncatedLFPoisson(d["count"] + 1, d["exog"]), {"disp": 0}


def _hurdle(d):
    return HurdleCountModel(d["count"], d["exog"]), {"disp": 0}


def _conditional(d):
    exog = d["exog"][["x1", "x2"]]
    return ConditionalLogit(d["ybin"], exog, groups=d["groups"]), {}


def _phreg(d):
    return sm.PHReg(d["time"], d["exog"][["x1", "x2"]]), {}


def _mixedlm(d):
    return sm.MixedLM(d["ymixed"], d["exog"], groups=d["groups"]), {}


# (model, the fit raised for a labelled Series before)
CASES = {
    "OLS": (_ols, True),
    "OLS-net": (_ols_net, True),
    "OLS-ridge": (_ols_ridge, False),
    "WLS": (_wls, False),
    "GLS-ridge": (_gls, False),
    "GLM": (_glm, True),
    "GLM-ridge": (_glm_ridge, False),
    "GLM-slsqp": (_glm_slsqp, False),
    "Logit": (_logit, False),
    "Poisson": (_poisson, False),
    "NegativeBinomial": (_negbin, False),
    "GeneralizedPoisson": (_genpoisson, False),
    "NegativeBinomialP": (_negbinp, False),
    "ZeroInflatedPoisson": (_zip, False),
    "TruncatedLFPoisson": (_truncated, False),
    "HurdleCountModel": (_hurdle, False),
    "ConditionalLogit": (_conditional, True),
    "PHReg": (_phreg, True),
    "MixedLM": (_mixedlm, True),
}
# the scale of the weights, so that the penalty changes the estimates
SCALE = {
    "OLS": 1.0,
    "OLS-net": 1.0,
    "OLS-ridge": 1.0,
    "WLS": 1.0,
    "GLS-ridge": 1.0,
    "GLM": 1.0,
    "GLM-ridge": 1.0,
    "GLM-slsqp": 1.0,
    "ConditionalLogit": 0.2,
    "PHReg": 0.1,
    "MixedLM": 40.0,
}


def _setup(case, data):
    make, fixed = CASES[case]
    model, kwds = make(data)
    names = list(model.exog_names)
    if case == "HurdleCountModel":
        names = ["zm_" + name for name in model.model1.exog_names]
        names += list(model.model2.exog_names)
    weights = np.linspace(0.0, 0.6, len(names)) * SCALE.get(case, 10.0)
    return model, kwds, names, weights, fixed


def _params(model, kwds, alpha):
    res = model.fit_regularized(alpha=alpha, **kwds)
    return np.asarray(res.params, dtype=float).ravel()


@pytest.fixture(params=list(CASES))
def case(request):
    return request.param


@pytest.mark.parametrize("option", [False, True])
def test_reordered(case, data, option):
    model, kwds, names, weights, fixed = _setup(case, data)
    order = np.r_[len(names) - 1, np.arange(len(names) - 1)]
    alpha = pd.Series(weights, index=names).iloc[order]
    expected = _params(model, kwds, weights)
    position = _params(model, kwds, weights[order])
    # the weights matter, so that the test can tell label from position
    assert not np.allclose(expected, position, rtol=1e-3, atol=1e-5)
    with sm.option_context("future.match_labels", option):
        if option or fixed:
            with warnings.catch_warnings():
                warnings.simplefilter("error", LabelMatchingWarning)
                assert_allclose(_params(model, kwds, alpha), expected, rtol=1e-6)
        else:
            with pytest.warns(LabelMatchingWarning, match="another order") as rec:
                params = _params(model, kwds, alpha)
            assert_allclose(params, position, rtol=1e-6)
            assert rec[0].filename == __file__
            assert ".fit_regularized pairs labelled inputs" in str(rec[0].message)


@pytest.mark.parametrize("option", [False, True])
def test_different_labels(case, data, option):
    model, kwds, names, weights, fixed = _setup(case, data)
    alpha = pd.Series(weights, index=[f"z{i}" for i in range(len(names))])
    with sm.option_context("future.match_labels", option):
        if option or fixed:
            with pytest.raises(ValueError, match="different labels"):
                model.fit_regularized(alpha=alpha, **kwds)
        else:
            with pytest.warns(LabelMatchingWarning, match="will raise"):
                params = _params(model, kwds, alpha)
            assert_allclose(params, _params(model, kwds, weights), rtol=1e-6)


@pytest.mark.parametrize("option", [False, True])
@pytest.mark.parametrize("kind", ["same", "default", "array", "length-1"])
def test_unchanged(case, data, option, kind):
    model, kwds, names, weights, _ = _setup(case, data)
    alpha = {
        "same": pd.Series(weights, index=names),
        "default": pd.Series(weights),
        "array": weights,
        "length-1": pd.Series([weights[1]], index=[names[1]]),
    }[kind]
    # one value is the weight of every parameter
    expected = weights[1] if kind == "length-1" else weights
    if case == "HurdleCountModel" and kind == "length-1":
        # float_like deprecates arrays of length 1
        with pytest.warns(FutureWarning, match="Passing alpha of type"):
            assert_allclose(
                _params(model, kwds, alpha), _params(model, kwds, weights[1])
            )
        return
    with sm.option_context("future.match_labels", option), warnings.catch_warnings():
        warnings.simplefilter("error", LabelMatchingWarning)
        params = _params(model, kwds, alpha)
    assert_allclose(params, _params(model, kwds, expected), rtol=1e-6)


@pytest.mark.parametrize("option", [False, True])
def test_integer_labels(data, option):
    # Coordinate descent read alpha[k], the label k, so that 2, 0, 1 were
    # matched by label to the default names 0, 1, 2 of a DataFrame without
    # column labels, and are matched by label in both modes. With the names
    # of exog they are other labels, which are read by label as before with
    # a warning, and raise with the option.
    weights = np.array([0.0, 0.1, 0.6])
    order = [2, 0, 1]
    alpha = pd.Series(weights[order], index=order)
    exog = data["exog"].set_axis(range(3), axis=1)
    expected = _params(sm.OLS(data["y"], exog), {}, weights)
    with sm.option_context("future.match_labels", option), warnings.catch_warnings():
        warnings.simplefilter("error", LabelMatchingWarning)
        params = _params(sm.OLS(data["y"], exog), {}, alpha)
    assert_allclose(params, expected, rtol=1e-6)
    model = sm.OLS(data["y"], data["exog"])
    with sm.option_context("future.match_labels", option):
        if option:
            with pytest.raises(ValueError, match="different labels"):
                model.fit_regularized(alpha=alpha)
        else:
            with pytest.warns(LabelMatchingWarning, match="will raise"):
                params = _params(model, {}, alpha)
            assert_allclose(params, _params(model, {}, weights), rtol=1e-6)


def test_multinomial_positional(data):
    # The parameters of MNLogit are a matrix; a Series is used by position
    endog = np.digitize(data["y"], [0.0, 1.5])
    model = sm.MNLogit(endog, data["exog"])
    weights = np.linspace(0.0, 5.0, 6)
    alpha = pd.Series(weights, index=list("abcdef"))
    with sm.option_context("future.match_labels", True), warnings.catch_warnings():
        warnings.simplefilter("error", LabelMatchingWarning)
        params = _params(model, {"disp": 0}, alpha)
    assert_allclose(params, _params(model, {"disp": 0}, weights), rtol=1e-6)


@pytest.mark.parametrize(
    "build",
    [
        lambda d: sm.OLS(d["y"], d["exog"]),
        lambda d: sm.WLS(d["y"], d["exog"], weights=d["weights"]),
        lambda d: sm.GLS(d["y"], d["exog"], sigma=d["weights"]),
        lambda d: sm.GLM(d["y"], d["exog"]),
        lambda d: sm.PHReg(d["time"], d["exog"][["x1", "x2"]]),
        lambda d: ConditionalLogit(
            d["ybin"], d["exog"][["x1", "x2"]], groups=d["groups"]
        ),
    ],
    ids=["OLS", "WLS", "GLS", "GLM", "PHReg", "ConditionalLogit"],
)
@pytest.mark.parametrize("value", [np.array([0.1]), [0.1]], ids=["array", "list"])
def test_one_value_array_alpha(data, build, value):
    # an array with one value is the weight of every parameter, as a scalar
    # is; the elastic net raised an IndexError
    mod = build(data)
    expected = mod.fit_regularized(alpha=0.1, L1_wt=1.0).params
    with warnings.catch_warnings():
        warnings.simplefilter("error", LabelMatchingWarning)
        result = mod.fit_regularized(alpha=value, L1_wt=1.0).params
    assert_allclose(np.asarray(result), np.asarray(expected), rtol=1e-12)


@pytest.mark.parametrize("value", [np.array([0.1]), [0.1]], ids=["array", "list"])
def test_one_value_array_alpha_mixedlm(data, value):
    mod = sm.MixedLM(data["ymixed"], data["exog"], groups=data["groups"])
    expected = mod.fit_regularized(alpha=0.1).fe_params
    with warnings.catch_warnings():
        warnings.simplefilter("error", LabelMatchingWarning)
        result = mod.fit_regularized(alpha=value).fe_params
    assert_allclose(np.asarray(result), np.asarray(expected), rtol=1e-12)
