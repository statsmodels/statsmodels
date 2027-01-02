"""
Use results pickled by statsmodels 0.15 with this version.

Classes that have new attributes since 0.15 have to work when a pickle lacks
them. The tests make such a pickle by removing the attributes from a fresh
result, so no binary files are needed.
"""

import pickle

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
import pandas as pd
import pytest

from statsmodels._options import option_context
import statsmodels.api as sm
from statsmodels.discrete.truncated_model import HurdleCountModel
from statsmodels.duration.api import PHReg, SurvfuncRight
from statsmodels.gam.api import BSplines, GLMGam
from statsmodels.multivariate.api import MANOVA
from statsmodels.othermod.betareg import BetaModel
from statsmodels.tsa.api import SVAR, VAR, ExponentialSmoothing
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.statespace.sarimax import SARIMAX


def roundtrip(obj):
    return pickle.loads(pickle.dumps(obj))


def as_v015(obj, strip):
    """
    A copy of obj as it is loaded from a pickle made by statsmodels 0.15

    `strip` changes a copy of obj to what 0.15 stored.
    """
    copy = roundtrip(obj)
    strip(copy)
    return roundtrip(copy)


def delete(obj, *names):
    # KeyError if obj does not store the attribute, so that a rename is noticed
    obj = getattr(obj, "_results", obj)
    for name in names:
        del obj.__dict__[name]


@pytest.fixture(scope="module")
def data():
    rng = np.random.default_rng(28479)
    nobs = 200
    df = pd.DataFrame(rng.standard_normal((nobs, 2)), columns=["a", "b"])
    df["y"] = 1 + df["a"] - 0.5 * df["b"] + rng.standard_normal(nobs)
    df["count"] = rng.negative_binomial(2, 0.4, size=nobs)
    df["binary"] = (df["y"] > 1).astype(float)
    df["prop"] = 1 / (1 + np.exp(-df["y"] / 2))
    df["ordered"] = np.digitize(df["y"], [0, 2])
    df["group"] = np.repeat(np.arange(nobs // 5), 5)
    df["time"] = rng.exponential(size=nobs) + 0.1
    df["status"] = rng.integers(0, 2, size=nobs)
    return df


@pytest.fixture(scope="module")
def series():
    rng = np.random.default_rng(4927)
    index = pd.date_range("2005-01-01", periods=120, freq="MS")
    return pd.Series(np.cumsum(rng.standard_normal(120)) + 100, index=index)


@pytest.mark.parametrize(
    "cls, kwargs, params",
    [
        (ARIMA, {"order": (1, 1, 1)}, [0.3, 0.2, 1.0]),
        (
            SARIMAX,
            {"order": (1, 0, 0), "seasonal_order": (1, 0, 0, 12)},
            [0.5, 0.2, 1.0],
        ),
        (SARIMAX, {"order": (1, 0, 0), "measurement_error": True}, [0.9, 0.5, 1.0]),
    ],
)
def test_sarimax_forecast(series, cls, kwargs, params):
    res = cls(series, **kwargs).smooth(params)

    old = as_v015(res, lambda r: delete(r.model, "_measurement_variance_param"))

    assert_allclose(old.forecast(3), res.forecast(3))
    assert_allclose(old.get_forecast(3).conf_int(), res.get_forecast(3).conf_int())
    assert_allclose(old.predict(), res.predict())
    assert old.model.param_names == res.model.param_names
    assert_allclose(old.model.loglike(old.params), res.llf)


@pytest.mark.parametrize(
    "fit",
    [
        lambda df: sm.OLS(df["y"], sm.add_constant(df[["a", "b"]])).fit(),
        lambda df: sm.OLS.from_formula("y ~ a + b", df).fit(),
        lambda df: sm.WLS(df["y"], sm.add_constant(df[["a", "b"]])).fit(),
        lambda df: sm.RLM(df["y"], sm.add_constant(df[["a", "b"]])).fit(),
        lambda df: sm.GLM(df["y"], sm.add_constant(df[["a", "b"]])).fit(),
        lambda df: sm.Logit(df["binary"], sm.add_constant(df[["a", "b"]])).fit(disp=0),
    ],
    ids=["ols", "ols-formula", "wls", "rlm", "glm", "logit"],
)
def test_predict_after_remove_data(data, fit):
    res = fit(data)
    new = data[["a", "b"]].iloc[:4]
    if not hasattr(res.model, "formula"):
        new = sm.add_constant(new, has_constant="add")
    expected = res.predict(new)
    res.remove_data()

    old = as_v015(res, lambda r: delete(r.model, "_k_exog_cols"))

    assert_allclose(old.predict(new), expected)
    if not hasattr(res.model, "formula"):
        assert_allclose(old.predict(new.to_numpy()), expected)


@pytest.mark.parametrize("with_precision", [False, True])
@option_context("future.pandas_predict", True)
def test_betamodel(data, with_precision):
    exog = sm.add_constant(data[["a", "b"]])
    exog_prec = sm.add_constant(data[["a"]]) if with_precision else None
    res = BetaModel(data["prop"], exog, exog_precision=exog_prec).fit(disp=0)

    def strip(r):
        delete(r.model, "_k_mean", "_default_exog_precision")

    old = as_v015(res, strip)

    assert old.model._k_mean == 3
    assert_allclose(old.fittedvalues, res.fittedvalues)
    assert_allclose(old.resid, res.resid)
    kwargs = {"exog": exog.iloc[:4]}
    if with_precision:
        kwargs["exog_precision"] = exog_prec.iloc[:4]
    assert_allclose(old.predict(**kwargs), res.predict(**kwargs))
    assert_allclose(old.predict(which="precision"), res.predict(which="precision"))

    res.remove_data()
    old = as_v015(res, strip)
    assert_allclose(old.predict(**kwargs), res.predict(**kwargs))


def test_glmgam(data):
    smoother = BSplines(data[["a"]], df=[5], degree=[3])
    res = GLMGam(data["y"], smoother=smoother, alpha=[1.0]).fit()
    old = as_v015(res, lambda r: delete(r, "_observed_cov"))

    assert_allclose(old.get_hat_matrix_diag(), res.get_hat_matrix_diag())
    assert_allclose(
        old.get_influence().cooks_distance[0],
        res.get_influence().cooks_distance[0],
    )


def test_kde_multivariate(data):
    values = np.column_stack([data["a"], data["ordered"]])
    kde = sm.nonparametric.KDEMultivariate(values, var_type="cu", bw=[0.5, 0.2])
    old = as_v015(kde, lambda k: delete(k, "_num_levels"))

    assert_allclose(old.pdf(values[:5]), kde.pdf(values[:5]))


def test_kde_multivariate_conditional(data):
    kde = sm.nonparametric.KDEMultivariateConditional(
        data["ordered"],
        data["a"],
        dep_type="u",
        indep_type="c",
        bw=[0.2, 0.5],
    )
    old = as_v015(kde, lambda k: delete(k, "_num_levels"))

    exog = data["a"].to_numpy()[:5]
    endog = data["ordered"].to_numpy()[:5]
    assert_allclose(old.pdf(endog, exog), kde.pdf(endog, exog))


def test_mixedlm(data):
    rng = np.random.default_rng(928)
    effects = rng.standard_normal((data["group"].max() + 1, 2))
    y = data["y"] + effects[data["group"], 0] + effects[data["group"], 1] * data["a"]
    res = sm.MixedLM.from_formula(
        "y ~ a + b", data.assign(y=y), groups="group", re_formula="~a"
    ).fit()

    def strip(r):
        delete(r, "_llf_fe_fixed", "_fe_nonzero")
        del r.model.data.variance_param_names

    old = as_v015(res, strip)

    assert_allclose(old.llf, res.llf)
    assert_allclose(old.aic, res.aic)
    assert_allclose(old.bic, res.bic)
    assert_allclose(old.bse_re, res.bse_re)
    assert_array_equal(old.bse_re.index, res.bse_re.index)
    assert old.summary().tables[1].equals(res.summary().tables[1])


@pytest.mark.parametrize("cls", [sm.OrdinalGEE, sm.NominalGEE])
def test_multicategory_gee(data, cls):
    exog = data[["a", "b"]]
    if cls is sm.NominalGEE:
        exog = sm.add_constant(exog)
    res = cls(data["ordered"], exog, groups=data["group"]).fit()

    def strip(r):
        model = r.model
        if cls is sm.OrdinalGEE:
            delete(model, "ncut")
        # 0.15 had an offset of zeros if none was given
        model.offset = np.zeros(model.endog.shape[0])
        model._offset_exposure = model.offset
        model._has_offset = True

    old = as_v015(res, strip)

    assert_allclose(old.predict(exog.iloc[:4]), res.predict(exog.iloc[:4]))
    assert old.model.ncut == 2
    assert old.model.offset is None
    assert "Offset" not in str(old.summary())
    if cls is sm.OrdinalGEE:
        assert_allclose(old.get_margeff().margeff, res.get_margeff().margeff)


def test_gee_exchangeable(data):
    res = sm.GEE(
        data["y"],
        sm.add_constant(data[["a", "b"]]),
        groups=data["group"],
        cov_struct=sm.cov_struct.Exchangeable(),
    ).fit()
    old = as_v015(res, lambda r: delete(r.model.cov_struct, "bias_correction"))

    assert_allclose(old.model.fit().params, res.params)


def _fit_count(cls, data, **kwargs):
    exog = sm.add_constant(data[["a", "b"]])
    return cls(data["count"], exog, **kwargs).fit(disp=0, maxiter=200)


@pytest.mark.parametrize(
    "cls, kwargs",
    [
        (sm.Poisson, {}),
        (sm.NegativeBinomial, {"loglike_method": "nb2"}),
        (sm.NegativeBinomial, {"loglike_method": "geometric"}),
        (sm.NegativeBinomialP, {}),
        (sm.ZeroInflatedNegativeBinomialP, {}),
    ],
)
def test_count_model_attributes(data, cls, kwargs):
    res = _fit_count(cls, data, **kwargs)
    expected = res.model._nonnegative_alpha

    old = as_v015(res, lambda r: r.model.__dict__.pop("_nonnegative_alpha", None))

    assert old.model._nonnegative_alpha is expected
    refit = old.model.fit(start_params=np.asarray(res.params), disp=0)
    assert_allclose(refit.llf, res.llf, rtol=1e-6)


def test_hurdle_attributes(data):
    res = _fit_count(
        HurdleCountModel,
        data,
        dist="negbin",
        zerodist="negbin",
    )

    def strip(r):
        model = r.model
        for part in [model.model1, model.model2, model.model1.model_main]:
            part.__dict__.pop("_nonnegative_alpha", None)

    old = as_v015(res, strip)

    assert old.model.model1._nonnegative_alpha
    assert old.model.model2._nonnegative_alpha


@option_context("future.pandas_predict", True)
def test_phreg(data):
    exog = data[["a", "b"]]
    res = PHReg(data["time"], exog, status=data["status"], strata=None).fit()

    def strip(r):
        delete(r.model, "weights")
        delete(r.model.surv, "weights_s")

    old = as_v015(res, strip)

    assert_allclose(old.llf, res.llf)
    assert_allclose(
        old.baseline_cumulative_hazard[0][2], res.baseline_cumulative_hazard[0][2]
    )
    assert_allclose(old.martingale_residuals, res.martingale_residuals)
    assert_allclose(old.schoenfeld_residuals, res.schoenfeld_residuals)
    assert_allclose(
        old.predict(pred_type="surv").predicted_values,
        res.predict(pred_type="surv").predicted_values,
    )
    assert_allclose(old.model.fit().params, res.params)


def test_survfunc(data):
    # censored at the last time, so that the survival function stays above 0
    status = data["status"].where(data["time"] < data["time"].max(), 0)
    surv = SurvfuncRight(data["time"], status)
    old = as_v015(surv, lambda s: delete(s, "freq_weights"))

    for actual, expected in zip(
        old.simultaneous_cb(), surv.simultaneous_cb(), strict=True
    ):
        assert_allclose(actual, expected)


def test_mv_test_summary(data):
    res = MANOVA.from_formula("a + b ~ ordered", data).mv_test()

    def strip(r):
        # 0.15 stored the degrees of freedom in columns of dtype object
        for value in r.results.values():
            value["stat"] = value["stat"].astype(object)

    old = as_v015(res, strip)

    assert str(old.summary()) == str(res.summary())


def test_recursive_ls(data):
    res = sm.RecursiveLS(data["y"], sm.add_constant(data[["a", "b"]])).fit()
    old = as_v015(res, lambda r: delete(r.filter_results, "_nobs_diffuse_finite"))

    assert_allclose(old.ssr, res.ssr)
    assert_allclose(old.rsquared, res.rsquared)
    assert old.summary().tables[0].data[1:] == res.summary().tables[0].data[1:]


def test_holt_winters_refit(series):
    res = ExponentialSmoothing(series, trend="add").fit()
    old = as_v015(res, lambda r: delete(r.model, "_restrict_trend"))

    assert_allclose(
        old.model.fit().params["smoothing_level"],
        res.params["smoothing_level"],
        rtol=1e-6,
    )


@pytest.mark.parametrize("trend", ["c", "ct", "n"])
@pytest.mark.parametrize("exog", [None, ["a"]])
def test_var_refit(data, trend, exog):
    exog = None if exog is None else data[exog]
    mod = VAR(data[["y", "b"]], exog=exog)
    res = mod.fit(1, trend=trend)
    old = as_v015(res, lambda r: delete(r.model, "_orig_exog_names"))

    refit = old.model.fit(1, trend=trend)

    assert refit.exog_names == res.exog_names
    assert_allclose(refit.params, res.params)


def test_var_unfitted(data):
    mod = VAR(data[["y", "b"]], exog=data[["a"]])
    old = as_v015(mod, lambda m: delete(m, "_orig_exog_names"))

    assert old.fit(1).exog_names == mod.fit(1).exog_names


@pytest.mark.parametrize("trend", ["c", "ct", "n"])
def test_svar_results(data, trend):
    a = np.array([[1, 0], ["E", 1]])
    res = SVAR(data[["y", "b"]], svar_type="A", A=a).fit(maxlags=1, trend=trend)

    old = as_v015(res, lambda r: delete(r, "coefs_exog", "exog", "trend"))

    assert old.trend == trend
    assert old.exog is None
    assert_allclose(old.coefs_exog, res.coefs_exog)
    last = np.asarray(res.endog)[-1:]
    assert_allclose(old.forecast(last, 3), res.forecast(last, 3))
