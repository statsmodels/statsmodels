"""
Tests for statsmodels.base.covtype.get_robustcov_results

The robust covariances of a Poisson regression are compared with sandwich
covariances computed here from the closed-form score and Hessian of the
Poisson log-likelihood, at the estimated parameters.
"""
# The hand-written sandwiches were checked against the R package sandwich
# (vcovHC with type "HC0", NeweyWest with prewhite=FALSE and adjust=FALSE,
# vcovCL with type "HC1" for one- and two-way clustering, and vcovPL with
# adjust=FALSE for the Driscoll-Kraay covariance) on a data set saved from
# this code.

import warnings

import numpy as np
from numpy.testing import assert_allclose
import pandas as pd
import pytest
from scipy import stats

from statsmodels.base.covtype import get_robustcov_results
from statsmodels.base.model import LikelihoodModel
from statsmodels.discrete.discrete_model import Logit, NegativeBinomial, Poisson
from statsmodels.genmod import families
from statsmodels.genmod.generalized_linear_model import GLM
from statsmodels.regression.linear_model import OLS
from statsmodels.tools.sm_exceptions import SpecificationWarning
from statsmodels.tools.tools import add_constant
from statsmodels.tsa.regime_switching.markov_regression import MarkovRegression
from statsmodels.tsa.statespace.sarimax import SARIMAX

NOBS = 60
N_UNITS = 6  # panel units, each with 10 consecutive periods


@pytest.fixture(scope="module")
def data():
    rng = np.random.default_rng(93412)
    x = rng.standard_normal((NOBS, 2))
    exog = np.column_stack([np.ones(NOBS), x])
    endog = rng.poisson(np.exp(0.2 + 0.3 * x[:, 0] - 0.2 * x[:, 1]))
    unit = np.repeat(np.arange(N_UNITS), NOBS // N_UNITS)
    time = np.tile(np.arange(NOBS // N_UNITS), N_UNITS)
    # a second cluster dimension that cuts across the units
    group2 = np.tile(np.arange(4), NOBS // 4)
    return endog.astype(float), exog, unit, time, group2


@pytest.fixture(scope="module")
def res_nonrobust(data):
    endog, exog = data[:2]
    return Poisson(endog, exog).fit(method="newton", disp=0)


def _sandwich_parts(res):
    # closed-form Poisson score_obs and Hessian at the estimated params
    exog = res.model.exog
    mu = np.exp(exog @ res.params)
    scores = (res.model.endog - mu)[:, None] * exog
    bread = np.linalg.inv((exog * mu[:, None]).T @ exog)
    return scores, bread


def _hac_meat(scores, weights):
    # weights[j] is the kernel weight of lag j, weights[0] = 1
    meat = scores.T @ scores
    for lag in range(1, len(weights)):
        cross = scores[lag:].T @ scores[:-lag]
        meat += weights[lag] * (cross + cross.T)
    return meat


def _cluster_meat(scores, groups):
    meat = np.zeros((scores.shape[1], scores.shape[1]))
    for g in np.unique(groups):
        sg = scores[groups == g].sum(0)
        meat += np.outer(sg, sg)
    return meat


def _cluster_cov(scores, bread, groups, use_correction=True):
    nobs, k_params = scores.shape
    cov = bread @ _cluster_meat(scores, groups) @ bread
    if use_correction:
        n_groups = len(np.unique(groups))
        cov *= n_groups / (n_groups - 1) * (nobs - 1) / (nobs - k_params)
    return cov


def _fit(data, cov_type, cov_kwds=None, **kwds):
    endog, exog = data[:2]
    if cov_kwds is not None:
        kwds["cov_kwds"] = cov_kwds
    mod = Poisson(endog, exog)
    return mod.fit(method="newton", disp=0, cov_type=cov_type, **kwds)


def test_hc0(data):
    res = _fit(data, "HC0")
    scores, bread = _sandwich_parts(res)
    expected = bread @ (scores.T @ scores) @ bread
    assert_allclose(res.cov_params(), expected, rtol=1e-10)
    assert res.cov_type == "HC0"
    assert "(HC0)" in res.cov_kwds["description"]


@pytest.mark.parametrize("cov_type", ["HC1", "HC2", "HC3"])
def test_hcx_falls_back_to_hc0(data, cov_type):
    # only linear regression models implement HC1-HC3
    res0 = _fit(data, "HC0")
    with pytest.warns(SpecificationWarning, match=f"cov_type '{cov_type}'") as rec:
        res = _fit(data, cov_type)
    # the warning points at the caller outside of statsmodels, this file
    assert rec[0].filename == __file__
    assert res.cov_type == "HC0"
    assert "(HC0)" in res.cov_kwds["description"]
    assert_allclose(res.cov_params(), res0.cov_params(), rtol=1e-13)


def test_hc_with_keywords_raises(data):
    with pytest.raises(ValueError, match="does not use keywords"):
        _fit(data, "HC0", cov_kwds={"maxlags": 2})


@pytest.mark.parametrize("use_correction", [False, True])
@pytest.mark.parametrize(
    "kernel, weights",
    [
        (None, [1, 2 / 3, 1 / 3]),
        ("bartlett", [1, 2 / 3, 1 / 3]),
        ("uniform", [1, 1, 1]),
    ],
)
def test_hac(data, kernel, weights, use_correction):
    cov_kwds = {"maxlags": 2, "use_correction": use_correction}
    if kernel is not None:
        cov_kwds["kernel"] = kernel
    res = _fit(data, "HAC", cov_kwds=cov_kwds)
    scores, bread = _sandwich_parts(res)
    expected = bread @ _hac_meat(scores, weights) @ bread
    nobs, k_params = scores.shape
    if use_correction:
        expected *= nobs / (nobs - k_params)
    assert_allclose(res.cov_params(), expected, rtol=1e-10)
    assert res.cov_kwds["maxlags"] == 2
    assert res.cov_kwds["use_correction"] is use_correction
    correction = "with" if use_correction else "without"
    assert f"using 2 lags and {correction} small" in res.cov_kwds["description"]
    # HAC does not change the degrees of freedom
    assert not hasattr(res, "df_resid_inference")


def test_hac_callable_weights_func(data):
    def weights_func(nlags):
        return np.array([1.0, 0.5, 0.25])[: nlags + 1]

    res = _fit(data, "HAC", cov_kwds={"maxlags": 2, "weights_func": weights_func})
    scores, bread = _sandwich_parts(res)
    expected = bread @ _hac_meat(scores, [1.0, 0.5, 0.25]) @ bread
    assert_allclose(res.cov_params(), expected, rtol=1e-10)
    assert res.cov_kwds["weights_func"] is weights_func


@pytest.mark.parametrize("use_correction", [True, False])
@pytest.mark.parametrize("df_correction", [True, False])
def test_cluster_one_way(data, use_correction, df_correction):
    unit = data[2]
    cov_kwds = {
        "groups": unit,
        "use_correction": use_correction,
        "df_correction": df_correction,
    }
    res = _fit(data, "cluster", cov_kwds=cov_kwds, use_t=True)
    scores, bread = _sandwich_parts(res)
    expected = _cluster_cov(scores, bread, unit, use_correction)
    assert_allclose(res.cov_params(), expected, rtol=1e-10)
    assert res.cov_kwds["adjust_df"] is df_correction
    if df_correction:
        assert res.df_resid_inference == N_UNITS - 1
        df = N_UNITS - 1
    else:
        assert not hasattr(res, "df_resid_inference")
        df = res.df_resid
    # the t distribution uses the degrees of freedom of the clusters
    tvalues = res.params / np.sqrt(np.diag(expected))
    assert_allclose(res.pvalues, 2 * stats.t.sf(np.abs(tvalues), df), rtol=1e-10)


@pytest.mark.parametrize("form", ["ndarray", "column", "dataframe", "list", "strings"])
def test_cluster_groups_forms(data, form):
    unit, group2 = data[2], data[4]
    if form == "ndarray":
        groups = np.column_stack([unit, group2])
    elif form == "column":
        # a single column of labels is one-way clustering
        groups = unit[:, None]
    elif form == "dataframe":
        groups = pd.DataFrame({"unit": unit, "g2": group2})
    elif form == "list":
        groups = [unit, group2]
    else:
        # labels need not be integers
        groups = [unit.astype(str), np.char.add("g", group2.astype(str))]
    res = _fit(data, "cluster", cov_kwds={"groups": groups})
    scores, bread = _sandwich_parts(res)
    if form == "column":
        expected = _cluster_cov(scores, bread, unit)
        assert res.df_resid_inference == N_UNITS - 1
    else:
        # two-way clustering: V_unit + V_g2 - V_intersection, each with the
        # small sample correction of its own number of clusters
        inter = unit * 10 + group2
        expected = (
            _cluster_cov(scores, bread, unit)
            + _cluster_cov(scores, bread, group2)
            - _cluster_cov(scores, bread, inter)
        )
        # the smaller number of clusters gives the degrees of freedom
        assert res.df_resid_inference == 4 - 1
    assert_allclose(res.cov_params(), expected, rtol=1e-10)
    assert "(CRV1)" in res.cov_kwds["description"]


def test_cluster_two_way_without_df_correction(data):
    unit, group2 = data[2], data[4]
    groups = np.column_stack([unit, group2])
    res = _fit(data, "cluster", cov_kwds={"groups": groups})
    res_nodf = _fit(
        data, "cluster", cov_kwds={"groups": groups, "df_correction": False}
    )
    assert not hasattr(res_nodf, "df_resid_inference")
    assert res_nodf.cov_kwds["adjust_df"] is False
    assert_allclose(res_nodf.cov_params(), res.cov_params(), rtol=1e-13)


def _panel_hac_meat(scores, unit, weights):
    # Newey-West within each panel unit, no cross terms between units
    meat = np.zeros((scores.shape[1], scores.shape[1]))
    for u in np.unique(unit):
        meat += _hac_meat(scores[unit == u], weights)
    return meat


@pytest.mark.parametrize("cov_type", ["hac-panel", "nw-panel"])
@pytest.mark.parametrize("index", ["groups", "time"])
@pytest.mark.parametrize("use_correction", ["hac", "cluster", False])
def test_hac_panel(data, cov_type, index, use_correction):
    unit, time = data[2], data[3]
    cov_kwds = {"maxlags": 2, "use_correction": use_correction}
    if index == "groups":
        cov_kwds["groups"] = unit
    else:
        # increasing time periods within each unit identify the units
        cov_kwds["time"] = time
    res = _fit(data, cov_type, cov_kwds=cov_kwds)
    scores, bread = _sandwich_parts(res)
    nobs, k_params = scores.shape
    expected = bread @ _panel_hac_meat(scores, unit, [1, 2 / 3, 1 / 3]) @ bread
    if use_correction == "hac":
        expected *= nobs / (nobs - k_params)
    elif use_correction == "cluster":
        expected *= N_UNITS / (N_UNITS - 1) * (nobs - 1) / (nobs - k_params)
    assert_allclose(res.cov_params(), expected, rtol=1e-10)
    assert res.cov_type == "hac-panel"
    assert res.df_resid_inference == N_UNITS - 1
    assert "(HAC-Panel)" in res.cov_kwds["description"]


def test_hac_panel_requires_groups_or_time(data):
    with pytest.raises(ValueError, match="either time or groups"):
        _fit(data, "hac-panel", cov_kwds={"maxlags": 2})


def test_hac_groupsum_groups(data):
    # The covariance sums the scores of each period, so it does not depend on
    # the order of the rows. Stacked by period instead of by unit, the units
    # are counted from groups: the degrees of freedom are N_UNITS - 1.
    endog, exog, unit, time = data[:4]
    expected = _fit(data, "hac-groupsum", cov_kwds={"time": time, "maxlags": 2})
    order = np.lexsort((unit, time))
    by_period = (endog[order], exog[order])
    cov_kwds = {"time": time[order], "groups": unit[order], "maxlags": 2}
    res = _fit(by_period, "hac-groupsum", cov_kwds=cov_kwds)
    assert_allclose(res.cov_params(), expected.cov_params(), rtol=1e-10)
    assert res.df_resid_inference == expected.df_resid_inference == N_UNITS - 1
    assert res.f_test(np.eye(3)[1:]).df_denom == N_UNITS - 1
    assert_allclose(res.cov_kwds["groups"], unit[order])
    # without groups, the units cannot be counted from time
    del cov_kwds["groups"]
    with pytest.raises(ValueError, match="same value in two consecutive"):
        _fit(by_period, "hac-groupsum", cov_kwds=cov_kwds)
    cov_kwds["df_correction"] = False
    res = _fit(by_period, "hac-groupsum", cov_kwds=cov_kwds)
    assert not hasattr(res, "df_resid_inference")
    assert_allclose(res.cov_params(), expected.cov_params(), rtol=1e-10)


@pytest.mark.parametrize("cov_type", ["hac-groupsum", "nw-groupsum"])
@pytest.mark.parametrize("use_correction", ["cluster", "hac", False])
def test_hac_groupsum(data, cov_type, use_correction):
    # Driscoll and Kraay: Newey-West on the sums of the scores of each period
    time = data[3]
    cov_kwds = {"time": time, "maxlags": 2, "use_correction": use_correction}
    res = _fit(data, cov_type, cov_kwds=cov_kwds)
    scores, bread = _sandwich_parts(res)
    nobs, k_params = scores.shape
    periods = np.unique(time)
    sums = np.array([scores[time == t].sum(0) for t in periods])
    expected = bread @ _hac_meat(sums, [1, 2 / 3, 1 / 3]) @ bread
    if use_correction == "hac":
        expected *= nobs / (nobs - k_params)
    elif use_correction == "cluster":
        n_periods = len(periods)
        expected *= n_periods / (n_periods - 1) * (nobs - 1) / (nobs - k_params)
    assert_allclose(res.cov_params(), expected, rtol=1e-10)
    assert res.cov_type == "hac-groupsum"
    assert "(HAC-Groupsum)" in res.cov_kwds["description"]


def test_hac_groupsum_default_correction(data):
    time = data[3]
    res = _fit(data, "hac-groupsum", cov_kwds={"time": time, "maxlags": 2})
    res_c = _fit(
        data,
        "hac-groupsum",
        cov_kwds={"time": time, "maxlags": 2, "use_correction": "cluster"},
    )
    assert res.cov_kwds["use_correction"] == "cluster"
    assert_allclose(res.cov_params(), res_c.cov_params(), rtol=1e-13)
    assert res.df_resid_inference == N_UNITS - 1
    res_nodf = _fit(
        data,
        "hac-groupsum",
        cov_kwds={"time": time, "maxlags": 2, "df_correction": False},
    )
    assert not hasattr(res_nodf, "df_resid_inference")
    assert_allclose(res_nodf.cov_params(), res.cov_params(), rtol=1e-13)


@pytest.mark.parametrize("model", ["Poisson", "GLM"])
@pytest.mark.parametrize("form", ["list", "tuple", "series", "series-index"])
def test_hac_groupsum_time_array_like(data, model, form):
    # time is documented as array_like; a list or tuple raised in np.nonzero
    # and a Series in the comparison of its misaligned slices
    endog, exog, _, time = data[:4]
    alt = {
        "list": time.tolist(),
        "tuple": tuple(time),
        "series": pd.Series(time),
        "series-index": pd.Series(time, index=np.arange(100, 100 + NOBS)),
    }[form]

    def fit(time):
        cov_kwds = {"time": time, "maxlags": 2}
        if model == "GLM":
            mod = GLM(endog, exog, family=families.Poisson())
            return mod.fit(cov_type="hac-groupsum", cov_kwds=cov_kwds)
        return _fit(data, "hac-groupsum", cov_kwds=cov_kwds)

    expected = fit(time)
    res = fit(alt)
    assert_allclose(res.cov_params(), expected.cov_params(), rtol=1e-12)
    assert res.df_resid_inference == expected.df_resid_inference == N_UNITS - 1
    assert_allclose(res.cov_kwds["time"], time)


@pytest.mark.parametrize("cov_type", ["HC0", "HAC"])
def test_scaling_factor(data, cov_type):
    cov_kwds = {"maxlags": 1} if cov_type == "HAC" else {}
    res = _fit(data, cov_type, cov_kwds=cov_kwds or None)
    res_s = _fit(data, cov_type, cov_kwds={**cov_kwds, "scaling_factor": 1.5})
    assert_allclose(res_s.cov_params(), 1.5 * res.cov_params(), rtol=1e-13)
    assert res_s.cov_kwds["scaling_factor"] == 1.5
    assert res.cov_kwds["scaling_factor"] is None


def test_unknown_cov_type_raises(data):
    with pytest.raises(ValueError, match="cov_type not recognized"):
        _fit(data, "hc5")


class _PoissonLikelihood(LikelihoodModel):
    # a minimal LikelihoodModel, whose fit returns a LikelihoodModelResults
    def loglike(self, params):
        xb = self.exog @ params
        return np.sum(self.endog * xb - np.exp(xb))

    def score(self, params):
        mu = np.exp(self.exog @ params)
        return (self.endog - mu) @ self.exog

    def score_obs(self, params):
        mu = np.exp(self.exog @ params)
        return (self.endog - mu)[:, None] * self.exog

    def hessian(self, params):
        mu = np.exp(self.exog @ params)
        return -(self.exog * mu[:, None]).T @ self.exog


def test_get_robustcov_results_returns_new_instance(data, res_nonrobust):
    endog, exog = data[:2]
    mod = _PoissonLikelihood(endog, exog)
    res = mod.fit(start_params=np.zeros(3), method="newton", disp=0)
    assert_allclose(res.params, res_nonrobust.params, rtol=1e-8)
    cov_nonrobust = res.cov_params()

    res_hac = get_robustcov_results(res, cov_type="HAC", maxlags=2)

    assert res_hac is not res
    assert type(res_hac) is type(res)
    scores, bread = _sandwich_parts(res)
    expected = bread @ _hac_meat(scores, [1, 2 / 3, 1 / 3]) @ bread
    assert_allclose(res_hac.cov_params(), expected, rtol=1e-10)
    assert_allclose(res_hac.params, res.params, rtol=1e-15)
    # the original results are unchanged
    assert not hasattr(res, "cov_type")
    assert_allclose(res.cov_params(), cov_nonrobust, rtol=1e-15)


@pytest.mark.parametrize("use_t", [True, False])
def test_use_t(data, use_t):
    res = _fit(data, "HC0", use_t=use_t)
    assert res.use_t is use_t
    assert res.cov_kwds["use_t"] is use_t


@pytest.mark.parametrize("model", [OLS, Poisson, GLM])
@pytest.mark.parametrize(
    "misspelled, keyword",
    [
        ("use_corection", "use_correction"),
        ("df_corection", "df_correction"),
        ("USE_CORRECTION", "use_correction"),
    ],
)
def test_misspelled_cov_kwds_warns(data, model, misspelled, keyword):
    # The warning names the keyword that was probably meant. The misspelled
    # keyword is not used, so the results are those without it.
    endog, exog, unit = data[:3]
    kwargs = {} if model is OLS else {"disp": 0}
    mod = model(endog, exog)
    expected = mod.fit(cov_type="cluster", cov_kwds={"groups": unit}, **kwargs)
    cov_kwds = {"groups": unit, misspelled: False}
    match = f"'{misspelled}' is not a keyword.*Did you mean '{keyword}'"
    with pytest.warns(FutureWarning, match=match) as record:
        res = mod.fit(cov_type="cluster", cov_kwds=cov_kwds, **kwargs)
    assert len(record) == 1
    assert record[0].filename == __file__
    assert_allclose(res.cov_params(), expected.cov_params(), rtol=1e-10)


def test_unknown_cov_kwds_lists_keywords(data):
    # no keyword has a similar spelling
    endog, exog, unit = data[:3]
    res = OLS(endog, exog).fit()
    match = "'xyz' is not a keyword.*available keywords are 'maxlags', 'kernel'"
    with pytest.warns(FutureWarning, match=match):
        res.get_robustcov_results("cluster", groups=unit, xyz=1)


@pytest.mark.parametrize("model", [OLS, Poisson])
def test_misspelled_required_cov_kwds(data, model):
    # The hint is given before the exception for the missing keyword
    endog, exog, unit = data[:3]
    with pytest.warns(FutureWarning, match="Did you mean 'groups'"):
        with pytest.raises(KeyError, match="groups"):
            model(endog, exog).fit(cov_type="cluster", cov_kwds={"grups": unit})


@pytest.mark.parametrize("model", [OLS, Poisson])
def test_hc_cov_kwds_raise_without_warning(data, model, recwarn):
    # HC0 to HC3 have no keywords and raise for all of them
    endog, exog = data[:2]
    with pytest.raises(ValueError, match="does not use keywords"):
        model(endog, exog).fit(cov_type="HC0", cov_kwds={"use_corection": True})
    assert not [w for w in recwarn if issubclass(w.category, FutureWarning)]


@pytest.mark.parametrize("model", [OLS, GLM, Logit, Poisson, NegativeBinomial])
def test_cov_kwds_nonrobust(model):
    # the keywords had no effect, without any message
    rng = np.random.default_rng(7126)
    x = add_constant(rng.standard_normal(60))
    endog = x[:, 1] + rng.standard_normal(60) > 0
    if model is NegativeBinomial:
        endog = rng.negative_binomial(2, 0.4, 60)
    mod = model(endog.astype(float), x)
    kwds = {} if model in (OLS, GLM) else {"disp": 0}
    kwds["cov_type"] = "nonrobust"
    res = mod.fit(**kwds)
    groups = np.arange(60) // 6
    with pytest.warns(FutureWarning, match="cov_kwds has no effect") as record:
        res_k = mod.fit(cov_kwds={"groups": groups}, **kwds)
    assert len(record) == 1
    assert record[0].filename == __file__
    assert_allclose(res_k.bse, res.bse, rtol=1e-13)
    # nothing to ignore
    for cov_kwds in (None, {}, res.cov_kwds):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            mod.fit(cov_kwds=cov_kwds, **kwds)


@pytest.mark.parametrize("name", ["sarimax", "markov"])
def test_misspelled_cov_kwds_time_series(name):
    endog = np.random.default_rng(842).standard_normal(100)
    if name == "sarimax":
        mod = SARIMAX(endog, order=(1, 0, 0))
        params = [0.1, 1.0]
    else:
        mod = MarkovRegression(endog, k_regimes=2)
        params = [0.9, 0.2, -0.5, 0.5, 1.0]
    expected = mod.smooth(params, cov_type="approx")
    match = "'approx_centred' is not a keyword.*Did you mean 'approx_centered'"
    with pytest.warns(FutureWarning, match=match) as record:
        res = mod.smooth(
            params, cov_type="approx", cov_kwds={"approx_centred": True}
        )
    assert len(record) == 1
    assert record[0].filename == __file__
    assert_allclose(res.cov_params_default, expected.cov_params_default, rtol=1e-10)
