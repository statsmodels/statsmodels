"""
Tests for ``groups`` and ``time`` in ``cov_kwds`` if the model dropped rows

GH#1220: the arrays in the constructor of a model are handled by
``missing="drop"``, but the arrays in ``cov_kwds`` of ``fit`` have to be
adjusted for the rows that the model dropped. The reference is always the fit
on the data in which the rows with missing values were removed by hand, with
``groups`` and ``time`` subset by hand.
"""

import numpy as np
from numpy.testing import assert_allclose
import pandas as pd
import pytest
from scipy import stats

import statsmodels.api as sm
from statsmodels.base.model import GenericLikelihoodModel
import statsmodels.formula.api as smf

N_GROUPS = 12
N_TIME = 5
NOBS = N_GROUPS * N_TIME
# one row with a missing endog and one with a missing exog, in different groups
ROW_ENDOG = 3
ROW_EXOG = 22


def make_data(model_name):
    rng = np.random.default_rng(1220)
    exog = sm.add_constant(rng.standard_normal((NOBS, 2)))
    linpred = exog @ np.array([0.2, 0.4, -0.3])
    # a group effect, so that the clusters matter
    effect = np.repeat(rng.standard_normal(N_GROUPS), N_TIME)
    if model_name == "OLS":
        endog = linpred + effect + rng.standard_normal(NOBS)
    elif model_name == "GLM":
        endog = rng.poisson(np.exp(linpred + 0.3 * effect)).astype(float)
    else:
        prob = 1 / (1 + np.exp(-(linpred + effect)))
        endog = (rng.uniform(size=NOBS) < prob).astype(float)
    groups = np.repeat(np.arange(N_GROUPS), N_TIME)
    time = np.tile(np.arange(N_TIME), N_GROUPS)
    return endog, exog, groups, time


def get_model(model_name, endog, exog, **kwds):
    if model_name == "OLS":
        return sm.OLS(endog, exog, **kwds)
    elif model_name == "GLM":
        return sm.GLM(endog, exog, family=sm.families.Poisson(), **kwds)
    return sm.Logit(endog, exog, **kwds)


def fit_model(model, **kwds):
    if isinstance(model, sm.Logit):
        kwds["disp"] = False
    return model.fit(**kwds)


def make_array(values, kind):
    if kind == "series":
        return pd.Series(values, index=np.arange(100, 100 + len(values)))
    if kind == "list":
        return list(values)
    return values


@pytest.fixture(params=["OLS", "GLM", "Logit"])
def model_name(request):
    return request.param


# (cov_type, name of the array in cov_kwds, other cov_kwds)
cov_cases = [
    ("cluster", "groups", {}),
    ("hac-panel", "groups", {"maxlags": 1}),
    ("hac-panel", "time", {"maxlags": 1}),
    ("hac-groupsum", "time", {"maxlags": 1}),
]


@pytest.mark.parametrize("kind", ["array", "series", "list"])
@pytest.mark.parametrize("cov_type, name, extra", cov_cases)
def test_cov_kwds_aligned_with_original_rows(model_name, cov_type, name, extra, kind):
    endog, exog, groups, time = make_data(model_name)
    array = {"groups": groups, "time": time}[name]
    endog_nan = endog.copy()
    endog_nan[ROW_ENDOG] = np.nan
    exog_nan = exog.copy()
    exog_nan[ROW_EXOG, 1] = np.nan

    mod = get_model(model_name, endog_nan, exog_nan, missing="drop")
    assert mod.exog.shape[0] == NOBS - 2
    cov_kwds = {name: make_array(array, kind), **extra}
    res = fit_model(mod, cov_type=cov_type, cov_kwds=cov_kwds)

    keep = np.ones(NOBS, dtype=bool)
    keep[[ROW_ENDOG, ROW_EXOG]] = False
    mod_ref = get_model(model_name, endog[keep], exog[keep])
    res_ref = fit_model(
        mod_ref, cov_type=cov_type, cov_kwds={name: array[keep], **extra}
    )

    assert_allclose(res.params, res_ref.params, rtol=1e-12)
    assert_allclose(res.cov_params(), res_ref.cov_params(), rtol=1e-12)
    assert_allclose(res.bse, res_ref.bse, rtol=1e-12)
    assert_allclose(res.df_resid_inference, res_ref.df_resid_inference, rtol=1e-12)
    # the stored array has one row for each observation used
    assert len(res.cov_kwds[name]) == NOBS - 2
    # the array of the user is not changed
    assert len(cov_kwds[name]) == NOBS


@pytest.mark.parametrize("kind", ["array", "series", "list"])
def test_hac_groupsum_groups_aligned_with_original_rows(model_name, kind):
    # Stacked by period, the units of hac-groupsum come from groups, from
    # which the rows that the model dropped are dropped as from time
    endog, exog, groups, time = make_data(model_name)
    order = np.lexsort((groups, time))
    endog, exog, groups, time = endog[order], exog[order], groups[order], time[order]
    endog_nan = endog.copy()
    endog_nan[ROW_ENDOG] = np.nan
    exog_nan = exog.copy()
    exog_nan[ROW_EXOG, 1] = np.nan

    mod = get_model(model_name, endog_nan, exog_nan, missing="drop")
    cov_kwds = {"groups": make_array(groups, kind), "time": time, "maxlags": 1}
    res = fit_model(mod, cov_type="hac-groupsum", cov_kwds=cov_kwds)

    keep = np.ones(NOBS, dtype=bool)
    keep[[ROW_ENDOG, ROW_EXOG]] = False
    mod_ref = get_model(model_name, endog[keep], exog[keep])
    cov_kwds_ref = {"groups": groups[keep], "time": time[keep], "maxlags": 1}
    res_ref = fit_model(mod_ref, cov_type="hac-groupsum", cov_kwds=cov_kwds_ref)

    assert_allclose(res.cov_params(), res_ref.cov_params(), rtol=1e-12)
    # the two dropped rows are in different units, so all of them remain
    assert res.df_resid_inference == res_ref.df_resid_inference == N_GROUPS - 1
    assert len(res.cov_kwds["groups"]) == NOBS - 2


@pytest.mark.parametrize("kind", ["array", "series"])
def test_cov_kwds_already_dropped(model_name, kind):
    # an array with one row for each observation used is still accepted
    endog, exog, groups, _ = make_data(model_name)
    endog[ROW_ENDOG] = np.nan
    mod = get_model(model_name, endog, exog, missing="drop")
    keep = ~np.isnan(endog)
    res = fit_model(
        mod, cov_type="cluster", cov_kwds={"groups": make_array(groups[keep], kind)}
    )
    mod_ref = get_model(model_name, endog[keep], exog[keep])
    res_ref = fit_model(mod_ref, cov_type="cluster", cov_kwds={"groups": groups[keep]})
    assert_allclose(res.bse, res_ref.bse, rtol=1e-12)


@pytest.mark.parametrize("name", ["groups", "time"])
def test_cov_kwds_wrong_length(model_name, name):
    endog, exog, groups, time = make_data(model_name)
    endog[ROW_ENDOG] = np.nan
    mod = get_model(model_name, endog, exog, missing="drop")
    array = {"groups": groups, "time": time}[name]
    cov_type, extra = (
        ("cluster", {}) if name == "groups" else ("hac-groupsum", {"maxlags": 1})
    )
    # neither the number of observations used (59) nor the rows of the data (60)
    with pytest.raises(ValueError, match=f"{name} has {NOBS - 3} rows"):
        fit_model(mod, cov_type=cov_type, cov_kwds={name: array[:-3], **extra})


def test_ols_get_robustcov_results():
    endog, exog, groups, _ = make_data("OLS")
    endog[ROW_ENDOG] = np.nan
    res = sm.OLS(endog, exog, missing="drop").fit()
    res_cluster = res.get_robustcov_results("cluster", groups=groups)
    keep = ~np.isnan(endog)
    res_ref = sm.OLS(endog[keep], exog[keep]).fit(
        cov_type="cluster", cov_kwds={"groups": groups[keep]}
    )
    assert_allclose(res_cluster.bse, res_ref.bse, rtol=1e-12)
    assert_allclose(res_cluster.df_resid_inference, res_ref.df_resid_inference)


@pytest.mark.parametrize("two_way", ["array", "list", "frame"])
def test_ols_two_way_groups(two_way):
    endog, exog, groups, time = make_data("OLS")
    endog[ROW_ENDOG] = np.nan
    both = np.column_stack([groups, time])
    value = {
        "array": both,
        "list": [groups, time],
        "frame": pd.DataFrame(both, columns=["g", "t"]),
    }[two_way]
    res = sm.OLS(endog, exog, missing="drop").fit(
        cov_type="cluster", cov_kwds={"groups": value}
    )
    keep = ~np.isnan(endog)
    res_ref = sm.OLS(endog[keep], exog[keep]).fit(
        cov_type="cluster", cov_kwds={"groups": both[keep]}
    )
    assert_allclose(res.bse, res_ref.bse, rtol=1e-12)
    assert res.cov_kwds["groups"].shape == (NOBS - 1, 2)


def test_ols_formula():
    endog, exog, groups, _ = make_data("OLS")
    df = pd.DataFrame(
        {"y": endog, "x1": exog[:, 1], "x2": exog[:, 2], "g": groups},
        index=np.arange(100, 100 + NOBS),
    )
    df.loc[df.index[ROW_ENDOG], "y"] = np.nan
    df.loc[df.index[ROW_EXOG], "x1"] = np.nan
    mod = smf.ols("y ~ x1 + x2", df, missing="drop")
    res = mod.fit(cov_type="cluster", cov_kwds={"groups": df["g"]})
    clean = df.dropna()
    res_ref = smf.ols("y ~ x1 + x2", clean).fit(
        cov_type="cluster", cov_kwds={"groups": clean["g"]}
    )
    assert_allclose(res.bse, res_ref.bse, rtol=1e-12)
    assert_allclose(res.cov_params(), res_ref.cov_params(), rtol=1e-12)


class _NormalMean(GenericLikelihoodModel):
    def loglikeobs(self, params):
        return stats.norm.logpdf(self.endog, loc=params[0])

    def loglike(self, params):
        return self.loglikeobs(params).sum()


@pytest.mark.parametrize("original_length", [False, True])
def test_generic_model_without_exog(original_length):
    rng = np.random.default_rng(1220)
    endog = 1.0 + rng.standard_normal(NOBS)
    endog[ROW_ENDOG] = np.nan
    groups = np.repeat(np.arange(N_GROUPS), N_TIME)
    groups_kept = np.delete(groups, ROW_ENDOG)
    mod = _NormalMean(endog, exog=None, missing="drop")
    res = mod.fit(
        start_params=[0.0],
        disp=False,
        cov_type="cluster",
        cov_kwds={"groups": groups if original_length else groups_kept},
    )
    res_ref = _NormalMean(np.delete(endog, ROW_ENDOG)).fit(
        start_params=[0.0],
        disp=False,
        cov_type="cluster",
        cov_kwds={"groups": groups_kept},
    )
    assert_allclose(res.params, res_ref.params, rtol=1e-12)
    assert_allclose(res.bse, res_ref.bse, rtol=1e-12)


@pytest.mark.parametrize("model_name", ["GLM", "Logit"])
def test_cov_kwds_groups_3d_deprecated(model_name):
    endog, exog, groups, _ = make_data(model_name)
    endog[ROW_ENDOG] = np.nan
    keep = ~np.isnan(endog)
    mod = get_model(model_name, endog, exog, missing="drop")
    cov_kwds = {"groups": groups[keep][:, None, None]}
    with pytest.warns(FutureWarning, match="more than 2 dimensions"):
        res = fit_model(mod, cov_type="cluster", cov_kwds=cov_kwds)
    res_ref = fit_model(mod, cov_type="cluster", cov_kwds={"groups": groups[keep]})
    assert_allclose(res.bse, res_ref.bse, rtol=1e-12)
    assert res.df_resid_inference == N_GROUPS - 1


@pytest.mark.parametrize("model_name", ["OLS", "GLM", "Logit"])
@pytest.mark.parametrize(
    "cov_type, name, extra",
    [
        ("HAC", "time", {"maxlags": 1}),
        ("HAC", "groups", {"maxlags": 1}),
        ("cluster", "time", {}),
    ],
)
def test_cov_kwds_unused_wrong_length_deprecated(model_name, cov_type, name, extra):
    endog, exog, groups, _ = make_data(model_name)
    endog[ROW_ENDOG] = np.nan
    if cov_type == "cluster":
        extra = {"groups": groups}
    mod = get_model(model_name, endog, exog, missing="drop")
    with pytest.warns(FutureWarning, match=f"does not use {name}"):
        res = fit_model(mod, cov_type=cov_type, cov_kwds={name: np.arange(7), **extra})
    res_ref = fit_model(mod, cov_type=cov_type, cov_kwds=extra)
    assert_allclose(res.bse, res_ref.bse, rtol=1e-12)
