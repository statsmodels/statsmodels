"""
Labelled inputs of models with one row for each observation

Weights, sigma, offset, exposure, groups and the other inputs that models
pair with the rows of endog are matched to the index of endog, before rows
with missing values are dropped, or to the rows of the data of a formula.
With the option ``future.match_labels`` off they are used by position, with a
``LabelMatchingWarning`` where matching changes the result.
"""

import warnings

import numpy as np
from numpy.testing import assert_allclose, assert_equal
import pandas as pd
import pytest

from statsmodels import option_context
import statsmodels.api as sm
import statsmodels.formula.api as smf
from statsmodels.gam.generalized_additive_model import GLMGam, LogitGam
from statsmodels.gam.smooth_basis import BSplines, CubicSplines, CyclicCubicSplines
from statsmodels.othermod.betareg import BetaModel
from statsmodels.sandbox.regression.gmm import IV2SLS
from statsmodels.tools.sm_exceptions import LabelMatchingWarning
from statsmodels.treatment.treatment_effects import TreatmentEffect

# Inputs paired by position in another order give fits that do not converge
# or have singular covariances, which the tests compare but do not check
pytestmark = [
    pytest.mark.filterwarnings(
        "ignore::statsmodels.tools.sm_exceptions.ConvergenceWarning"
    ),
    pytest.mark.filterwarnings(
        "ignore::statsmodels.tools.sm_exceptions.HessianInversionWarning"
    ),
    pytest.mark.filterwarnings("ignore:Random effects covariance is singular"),
    pytest.mark.filterwarnings("ignore:Dropped .* groups"),
]

NOBS = 80
LABELS = [f"r{i}" for i in range(NOBS)]


@pytest.fixture(scope="module")
def data():
    rng = np.random.default_rng(912)
    exog = pd.DataFrame(
        {
            "const": 1.0,
            "x1": rng.standard_normal(NOBS),
            "x2": rng.standard_normal(NOBS),
        },
        index=LABELS,
    )
    endog = pd.Series(exog.to_numpy() @ [1.0, 0.5, -0.3], index=LABELS)
    endog += rng.standard_normal(NOBS)
    groups = pd.Series(np.repeat(np.arange(NOBS // 4), 4), index=LABELS)
    effect = pd.Series(rng.standard_normal(NOBS // 4)[groups], index=LABELS)
    share = 1 / (1 + np.exp(-(0.2 + 0.5 * exog["x1"])))
    share += 0.05 * rng.standard_normal(NOBS)
    return {
        "exog": exog,
        "endog": endog,
        "count": pd.Series(rng.poisson(np.exp(0.2 + 0.3 * exog["x1"])), index=LABELS),
        "binary": (endog > 1).astype(float),
        "mixed": endog + effect,
        "share": share.clip(0.02, 0.98),
        "weights": pd.Series(rng.uniform(0.5, 2, NOBS), index=LABELS),
        "groups": groups,
        "perm": rng.permutation(NOBS),
    }


def _poisson(d, **kwds):
    return sm.GLM(d["count"], d["exog"], family=sm.families.Poisson(), **kwds)


def _iv2sls(d, instrument):
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", ".*gmm.IV2SLS is", FutureWarning)
        return IV2SLS(d["endog"], d["exog"][["const", "x1"]], instrument).fit().params


def _gee_nested(d, dep_data):
    cov_struct = sm.cov_struct.Nested()
    groups = np.arange(NOBS) // 8
    mod = sm.GEE(
        d["mixed"], d["exog"], groups, dep_data=dep_data, cov_struct=cov_struct
    )
    return mod.fit().params


def _gam(d, smooth, basis=BSplines):
    kwds = {"degree": [3]} if basis is BSplines else {"constraints": "center"}
    smoother = basis(smooth, df=[5], **kwds)
    exog = d["exog"][["const", "x1"]]
    # the fitted values also check the basis of the results
    return GLMGam(d["endog"], exog, smoother=smoother, alpha=1.0).fit().fittedvalues


def _gam_formula(d, smooth):
    smoother = BSplines(smooth, df=[5], degree=[3])
    df = d["exog"].assign(y=d["endog"])
    return GLMGam.from_formula("y ~ x1", df, smoother=smoother, alpha=1.0).fit().params


def _logit_gam(d, smooth):
    smoother = CubicSplines(smooth, df=[4], constraints=None)
    return LogitGam(d["binary"], smoother, 1.0).fit(method="newton", disp=0).params


# name: (input name, builder of the input from the data, fit with the input)
CASES = {
    "GEE-dep_data": (
        "dep_data",
        lambda d: d["groups"],
        _gee_nested,
    ),
    "GLMGam-BSplines": ("smoother", lambda d: d["exog"]["x2"], _gam),
    "GLMGam-CyclicCubicSplines": (
        "smoother",
        lambda d: d["exog"][["x2"]],
        lambda d, v: _gam(d, v, CyclicCubicSplines),
    ),
    "GLMGam-formula": ("smoother", lambda d: d["exog"]["x2"], _gam_formula),
    "LogitGam-CubicSplines": ("smoother", lambda d: d["exog"]["x2"], _logit_gam),
    "WLS-weights": (
        "weights",
        lambda d: d["weights"],
        lambda d, v: sm.WLS(d["endog"], d["exog"], weights=v).fit().params,
    ),
    "GLS-sigma": (
        "sigma",
        lambda d: d["weights"],
        lambda d, v: sm.GLS(d["endog"], d["exog"], sigma=v).fit().params,
    ),
    "GLM-offset": (
        "offset",
        lambda d: d["weights"] / 4,
        lambda d, v: _poisson(d, offset=v).fit().params,
    ),
    "GLM-exposure": (
        "exposure",
        lambda d: d["weights"],
        lambda d, v: _poisson(d, exposure=v).fit().params,
    ),
    "GLM-freq_weights": (
        "freq_weights",
        lambda d: np.round(2 * d["weights"]),
        lambda d, v: _poisson(d, freq_weights=v).fit().params,
    ),
    "GLM-var_weights": (
        "var_weights",
        lambda d: d["weights"],
        lambda d, v: _poisson(d, var_weights=v).fit().params,
    ),
    "Poisson-offset": (
        "offset",
        lambda d: d["weights"] / 4,
        lambda d, v: sm.Poisson(d["count"], d["exog"], offset=v).fit(disp=0).params,
    ),
    "NegativeBinomial-exposure": (
        "exposure",
        lambda d: d["weights"],
        lambda d, v: (
            sm.NegativeBinomial(d["count"], d["exog"], exposure=v).fit(disp=0).params
        ),
    ),
    "ZeroInflatedPoisson-exog_infl": (
        "exog_infl",
        lambda d: d["exog"][["const", "x1"]],
        lambda d, v: (
            sm.ZeroInflatedPoisson(d["count"], d["exog"], exog_infl=v)
            .fit(disp=0, maxiter=300)
            .params
        ),
    ),
    "GEE-groups": (
        "groups",
        lambda d: d["groups"],
        lambda d, v: (
            sm.GEE(
                d["mixed"], d["exog"], groups=v, cov_struct=sm.cov_struct.Exchangeable()
            )
            .fit()
            .params
        ),
    ),
    "OrdinalGEE-groups": (
        "groups",
        lambda d: d["groups"],
        lambda d, v: (
            sm.OrdinalGEE(
                d["count"].clip(0, 2),
                d["exog"][["x1", "x2"]],
                groups=v,
                cov_struct=sm.cov_struct.GlobalOddsRatio("ordinal"),
            )
            .fit()
            .params
        ),
    ),
    "NominalGEE-groups": (
        "groups",
        lambda d: d["groups"],
        # the robust standard errors depend on the groups
        lambda d, v: (
            sm.NominalGEE(d["count"].clip(0, 2), d["exog"], groups=v).fit().bse
        ),
    ),
    "MixedLM-groups": (
        "groups",
        lambda d: d["groups"],
        lambda d, v: sm.MixedLM(d["mixed"], d["exog"], groups=v).fit().fe_params,
    ),
    "ConditionalLogit-groups": (
        "groups",
        lambda d: d["groups"],
        lambda d, v: (
            sm.ConditionalLogit(d["binary"], d["exog"][["x1", "x2"]], groups=v)
            .fit(disp=0)
            .params
        ),
    ),
    "PHReg-status": (
        "status",
        lambda d: (d["weights"] > 1).astype(float),
        lambda d, v: (
            sm.PHReg(
                d["endog"] - d["endog"].min() + 0.1, d["exog"][["x1", "x2"]], status=v
            )
            .fit()
            .params
        ),
    ),
    "BetaModel-exog_precision": (
        "exog_precision",
        lambda d: d["exog"][["const", "x1"]],
        lambda d, v: (
            BetaModel(d["share"], d["exog"], exog_precision=v).fit(disp=0).params
        ),
    ),
    "IV2SLS-instrument": (
        "instrument",
        lambda d: d["exog"],
        _iv2sls,
    ),
}


def _quiet(fn, *args):
    with warnings.catch_warnings():
        warnings.simplefilter("error", LabelMatchingWarning)
        return np.asarray(fn(*args))


@pytest.mark.parametrize("case", list(CASES))
@pytest.mark.parametrize("option", [False, True])
def test_reordered(data, case, option):
    name, build, fit = CASES[case]
    value = build(data)
    perm = value.iloc[data["perm"]]
    by_position = _quiet(fit, data, perm.to_numpy())
    matched = _quiet(fit, data, value.to_numpy())
    assert not np.allclose(by_position, matched)
    with option_context("future.match_labels", option):
        if option:
            assert_allclose(_quiet(fit, data, perm), matched, rtol=1e-7)
        else:
            with pytest.warns(LabelMatchingWarning, match="another order") as rec:
                result = np.asarray(fit(data, perm))
            assert len([w for w in rec if w.category is LabelMatchingWarning]) == 1
            msg = str(rec[0].message)
            assert f"{name}.index has the labels of endog.index" in msg
            assert rec[0].filename == __file__
            assert_allclose(result, by_position, rtol=1e-7)


@pytest.mark.parametrize("case", list(CASES))
@pytest.mark.parametrize("option", [False, True])
def test_different_and_unchanged(data, case, option):
    name, build, fit = CASES[case]
    value = build(data)
    matched = _quiet(fit, data, value.to_numpy())
    with option_context("future.match_labels", option):
        for same in (value, value.reset_index(drop=True), value.to_numpy()):
            assert_allclose(_quiet(fit, data, same), matched, rtol=1e-7)
        other = value.set_axis([f"z{i}" for i in range(NOBS)])
        if option:
            with pytest.raises(ValueError, match="different labels"):
                fit(data, other)
        else:
            with pytest.warns(LabelMatchingWarning, match="will raise") as rec:
                result = np.asarray(fit(data, other))
            assert rec[0].filename == __file__
            assert_allclose(result, matched, rtol=1e-7)


@pytest.mark.parametrize("option", [False, True])
def test_gls_sigma_2d(data, option):
    sigma = pd.DataFrame(
        np.diag(data["weights"].to_numpy()) + 0.1, index=LABELS, columns=LABELS
    )
    perm = data["perm"]
    sigma_perm = sigma.iloc[perm, perm]

    def fit(s):
        return sm.GLS(data["endog"], data["exog"], sigma=s).fit().params

    by_position = _quiet(fit, sigma_perm.to_numpy())
    matched = _quiet(fit, sigma.to_numpy())
    with option_context("future.match_labels", option):
        if option:
            assert_allclose(_quiet(fit, sigma_perm), matched, rtol=1e-8)
        else:
            with pytest.warns(LabelMatchingWarning) as rec:
                result = np.asarray(fit(sigma_perm))
            assert rec[0].filename == __file__
            assert_allclose(result, by_position, rtol=1e-8)


@pytest.mark.parametrize("option", [False, True])
def test_missing_drop(data, option):
    # the reference is the index of endog before rows with missing values
    # are dropped
    endog = data["endog"].copy()
    endog.iloc[3] = np.nan
    weights = data["weights"]
    perm = weights.iloc[data["perm"]]

    def fit(w):
        return sm.WLS(endog, data["exog"], weights=w, missing="drop").fit().params

    by_position = _quiet(fit, perm.to_numpy())
    matched = _quiet(fit, weights.to_numpy())
    with option_context("future.match_labels", option):
        if option:
            assert_allclose(_quiet(fit, perm), matched, rtol=1e-10)
        else:
            with pytest.warns(LabelMatchingWarning):
                assert_allclose(np.asarray(fit(perm)), by_position, rtol=1e-10)


@pytest.mark.parametrize("option", [False, True])
def test_formula(data, option):
    # with a formula, the inputs are matched to the rows of the data, before
    # the rows with missing values are dropped
    df = data["exog"].assign(y=data["endog"], g=data["groups"])
    df.loc["r5", "x1"] = np.nan
    weights = data["weights"]
    perm = weights.iloc[data["perm"]]

    def fit(w):
        return smf.wls("y ~ x1 + x2", df, weights=w).fit().params

    by_position = _quiet(fit, perm.to_numpy())
    matched = _quiet(fit, weights.to_numpy())
    with option_context("future.match_labels", option):
        if option:
            assert_allclose(_quiet(fit, perm), matched, rtol=1e-10)
        else:
            with pytest.warns(LabelMatchingWarning) as rec:
                assert_allclose(np.asarray(fit(perm)), by_position, rtol=1e-10)
            assert len(rec) == 1
            assert "WLS.from_formula" in str(rec[0].message)
        # a column name of the data
        gee = _quiet(lambda: smf.gee("y ~ x1", "g", df).fit().params)
        expected = smf.gee("y ~ x1", groups=df["g"].to_numpy(), data=df).fit().params
        assert_allclose(gee, expected, rtol=1e-10)


def test_unlabelled_endog(data):
    # endog without an index has no labels to match
    weights = data["weights"]
    perm = weights.iloc[data["perm"]]
    res = _quiet(
        lambda: (
            sm.WLS(data["endog"].to_numpy(), data["exog"], weights=perm).fit().params
        )
    )
    expected = sm.WLS(data["endog"].to_numpy(), data["exog"], weights=perm.to_numpy())
    assert_allclose(res, expected.fit().params, rtol=1e-12)


def _cluster_bse(data, groups, endog=None, **kwds):
    endog = data["endog"] if endog is None else endog
    res = sm.OLS(endog, data["exog"], **kwds).fit(
        cov_type="cluster", cov_kwds={"groups": groups}
    )
    return res.bse


def _glm_cluster_bse(data, groups):
    res = _poisson(data).fit(cov_type="cluster", cov_kwds={"groups": groups})
    return res.bse


def _hac_panel_bse(data, groups):
    res = sm.OLS(data["endog"], data["exog"]).fit(
        cov_type="hac-panel", cov_kwds={"groups": groups, "maxlags": 1}
    )
    return res.bse


def _hac_groupsum_bse(data, time):
    res = sm.OLS(data["endog"], data["exog"]).fit(
        cov_type="hac-groupsum",
        cov_kwds={"time": time, "maxlags": 2, "df_correction": False},
    )
    return res.bse


def _treatment_effect(data, treatment):
    exog = data["exog"].assign(treat=(data["weights"] > 1).astype(float))
    res_select = sm.Logit(exog["treat"], data["exog"]).fit(disp=0)
    teff = TreatmentEffect(sm.OLS(data["endog"], data["exog"]), treatment, res_select)
    return teff.ipw(return_results=False)


def _gam_predict(d, smooth):
    exog = d["exog"][["const", "x1"]]
    smoother = BSplines(d["exog"]["x2"], df=[5], degree=[3])
    res = GLMGam(d["endog"], exog, smoother=smoother, alpha=1.0).fit()
    return res.predict(exog, exog_smooth=smooth)


def _cluster_ways(d, groups):
    # two-way clusters, given as a list with one array for each way
    cov_kwds = {"groups": [groups, np.arange(NOBS) % 10]}
    mod = sm.OLS(d["endog"], d["exog"])
    return mod.fit(cov_type="cluster", cov_kwds=cov_kwds).bse


def _cluster_ways_glm(d, groups):
    cov_kwds = {"groups": [groups, np.arange(NOBS) % 10]}
    return _poisson(d).fit(cov_type="cluster", cov_kwds=cov_kwds).bse


ROW_CASES = {
    "GLMGam.predict-exog_smooth": (lambda d: d["exog"]["x2"], _gam_predict),
    "OLS.fit-groups-list": (lambda d: d["groups"], _cluster_ways),
    "GLM.fit-groups-list": (lambda d: d["groups"], _cluster_ways_glm),
    "OLS-cov_kwds-groups": (lambda d: d["groups"], _cluster_bse),
    "GLM-cov_kwds-groups": (lambda d: d["groups"], _glm_cluster_bse),
    "OLS-cov_kwds-groups-two-way": (
        lambda d: pd.DataFrame(
            {"a": d["groups"], "b": np.tile(np.arange(4), NOBS // 4)}, index=LABELS
        ),
        _cluster_bse,
    ),
    "OLS-cov_kwds-hac-panel": (lambda d: d["groups"], _hac_panel_bse),
    "OLS-cov_kwds-time": (
        lambda d: pd.Series(np.tile(np.arange(4), NOBS // 4), index=LABELS),
        _hac_groupsum_bse,
    ),
    "TreatmentEffect": (
        lambda d: (d["weights"] > 1).astype(float),
        _treatment_effect,
    ),
}


@pytest.mark.parametrize("case", list(ROW_CASES))
@pytest.mark.parametrize("option", [False, True])
def test_rows_of_results(data, case, option):
    build, fit = ROW_CASES[case]
    value = build(data)
    perm = value.iloc[data["perm"]]
    by_position = _quiet(fit, data, perm.to_numpy())
    matched = _quiet(fit, data, value.to_numpy())
    assert not np.allclose(by_position, matched)
    with option_context("future.match_labels", option):
        for same in (value, value.reset_index(drop=True)):
            assert_allclose(_quiet(fit, data, same), matched, rtol=1e-10)
        if option:
            assert_allclose(_quiet(fit, data, perm), matched, rtol=1e-10)
            with pytest.raises(ValueError, match="different labels"):
                fit(data, value.set_axis([f"z{i}" for i in range(NOBS)]))
        else:
            with pytest.warns(LabelMatchingWarning, match="another order") as rec:
                result = np.asarray(fit(data, perm))
            assert len([w for w in rec if w.category is LabelMatchingWarning]) == 1
            assert rec[0].filename == __file__
            assert_allclose(result, by_position, rtol=1e-10)


@pytest.mark.parametrize("option", [False, True])
@pytest.mark.parametrize("formula", [False, True])
@pytest.mark.parametrize("full", [False, True])
def test_cov_kwds_groups_missing_drop(data, option, formula, full):
    # groups with a row for each observation used, or for each row before the
    # rows with missing values were dropped
    endog = data["endog"].copy()
    endog.iloc[[3, 10]] = np.nan
    keep = endog.notna().to_numpy()
    groups = data["groups"] if full else data["groups"][keep]
    perm = groups.sample(frac=1.0, random_state=0)

    def fit(g):
        if formula:
            df = data["exog"].assign(y=endog)
            mod = smf.ols("y ~ x1 + x2", df)
        else:
            mod = sm.OLS(endog, data["exog"], missing="drop")
        return mod.fit(cov_type="cluster", cov_kwds={"groups": g}).bse

    by_position = _quiet(fit, perm.to_numpy())
    matched = _quiet(fit, groups.to_numpy())
    assert not np.allclose(by_position, matched)
    with option_context("future.match_labels", option):
        if option:
            assert_allclose(_quiet(fit, perm), matched, rtol=1e-10)
        else:
            with pytest.warns(LabelMatchingWarning) as rec:
                assert_allclose(np.asarray(fit(perm)), by_position, rtol=1e-10)
            assert rec[0].filename == __file__


def test_cov_kwds_groups_warns_once(data):
    # the groups are matched by fit, and the sandwich functions get arrays, so
    # that there is one warning, which points at the call of fit
    groups = data["groups"].iloc[data["perm"]]
    mod = sm.OLS(data["endog"], data["exog"])
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        mod.fit(cov_type="cluster", cov_kwds={"groups": groups})
    found = [w for w in rec if issubclass(w.category, LabelMatchingWarning)]
    assert len(found) == 1
    assert found[0].filename == __file__
    assert str(found[0].message).startswith("OLS.fit pairs labelled inputs")


@pytest.mark.parametrize("option", [False, True])
@pytest.mark.parametrize("model", [sm.OrdinalGEE, sm.NominalGEE])
def test_dep_data_categorical_gee(data, model, option):
    # one row of dep_data for each observation and cut point or category
    endog = pd.Series(np.arange(NOBS) % 3, index=LABELS)
    dep_data = pd.Series(np.arange(NOBS), index=LABELS)
    perm = dep_data.iloc[data["perm"]]

    def stored(value):
        mod = model(endog, data["exog"][["x1"]], np.arange(NOBS) // 8, dep_data=value)
        return np.ravel(mod.dep_data)

    with option_context("future.match_labels", option):
        if option:
            assert_equal(stored(perm), np.repeat(np.arange(NOBS), 2))
        else:
            with pytest.warns(LabelMatchingWarning, match="another order") as rec:
                result = stored(perm)
            assert rec[0].filename == __file__
            assert_equal(result, np.repeat(data["perm"], 2))


def test_cov_kwds_groups_list_warns_once(data):
    # one warning that names every way
    ways = [data["groups"], pd.Series(np.arange(NOBS) % 10, index=LABELS)]
    ways = [way.iloc[data["perm"]] for way in ways]
    mod = sm.OLS(data["endog"], data["exog"])
    with pytest.warns(LabelMatchingWarning) as rec:
        mod.fit(cov_type="cluster", cov_kwds={"groups": ways})
    assert len(rec) == 1
    assert "groups[0]" in str(rec[0].message)
    assert "groups[1]" in str(rec[0].message)
