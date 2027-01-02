"""
Tests for Results.predict
"""

from statsmodels.compat.pandas import testing as pdt

from io import BytesIO
import warnings

import numpy as np
from numpy.testing import assert_allclose, assert_equal
import pandas as pd
import pytest
from scipy import stats
from scipy.special import expit

from statsmodels._options import option_context
from statsmodels.base._prediction_inference import get_prediction_monotonic
from statsmodels.base.model import GenericLikelihoodModel
from statsmodels.discrete.discrete_model import MNLogit, NegativeBinomial, Poisson
from statsmodels.genmod import families
from statsmodels.genmod.generalized_linear_model import GLM
from statsmodels.miscmodels.ordinal_model import OrderedModel
from statsmodels.regression.linear_model import OLS


@pytest.mark.parametrize("model_class", [NegativeBinomial, OrderedModel])
@pytest.mark.parametrize("nobs", [1, 3])
def test_predict_series_extra_params(model_class, nobs):
    rng = np.random.default_rng(76452)
    x = pd.Series(rng.normal(size=200), name="x")
    if model_class is NegativeBinomial:
        y = rng.negative_binomial(2, 2 / (2 + np.exp(0.4 * x)))
        model = model_class(y, x)
    else:
        y = np.digitize(0.4 * x + rng.logistic(size=200), [-0.5, 0.8])
        model = model_class(y, x, distr="logit")
    res = model.fit(method="bfgs", disp=False)
    assert res.mle_retvals["converged"]

    exog = pd.Series(
        [-0.4, 0.1, 0.7], index=pd.Index([13, 8, 2], name="case"), name="x"
    ).iloc[:nobs]
    params = np.asarray(res.params)
    xb = exog.to_numpy() * params[0]
    if model_class is NegativeBinomial:
        # The NB2 conditional mean is exp(x beta), independent of dispersion.
        expected = np.exp(xb)
    else:
        # Ordered logit probabilities are differences of logistic CDFs at
        # the cutpoints minus x beta; the second cutpoint is an increment.
        cutpoints = [-np.inf, params[1], params[1] + np.exp(params[2]), np.inf]
        expected = np.diff(expit(np.asarray(cutpoints) - xb[:, None]), axis=1)

    pred_frame = res.predict(exog.to_frame())
    pdt.assert_index_equal(pred_frame.index, exog.index)
    assert_allclose(pred_frame, expected, rtol=1e-13)
    pred = res.predict(exog)
    pdt.assert_index_equal(pred.index, exog.index)
    assert_allclose(pred, expected, rtol=1e-13)


@pytest.mark.parametrize("nobs", [1, 3])
def test_predict_series_mnlogit(nobs):
    # One exog column and two sets of parameters, so params.size is 2, and the
    # prediction is a DataFrame with one column for each category
    rng = np.random.default_rng(76452)
    x = pd.Series(rng.normal(size=300), name="x")
    eta = np.column_stack([np.zeros(300), 0.8 * x, -0.6 * x])
    prob = np.exp(eta)
    prob /= prob.sum(axis=1, keepdims=True)
    y = (rng.uniform(size=(300, 1)) > np.cumsum(prob, axis=1)).sum(axis=1)
    res = MNLogit(y, x).fit(disp=False)
    assert np.asarray(res.params).shape == (1, 2)

    exog = pd.Series(
        [-0.4, 0.1, 0.7], index=pd.Index([13, 8, 2], name="case"), name="x"
    ).iloc[:nobs]
    # The first category is the reference category
    eta = np.column_stack(
        [np.zeros(nobs), exog.to_numpy()[:, None] * np.asarray(res.params)]
    )
    expected = np.exp(eta)
    expected /= expected.sum(axis=1, keepdims=True)

    pred = res.predict(exog)
    pdt.assert_index_equal(pred.index, exog.index)
    assert_allclose(pred, expected, rtol=1e-12)


def test_predict_series_is_one_row_with_two_exog():
    # A Series is a single observation if the model has more than one exog
    # column, which is the case that the condition on exog.shape[1] preserves
    rng = np.random.default_rng(76452)
    exog = pd.DataFrame(rng.normal(size=(50, 2)), columns=["x1", "x2"])
    y = 0.5 * exog["x1"] - exog["x2"] + rng.normal(size=50)
    res = OLS(y, exog).fit()
    row = pd.Series([0.3, -0.2], index=["x1", "x2"], name="obs")
    pred = res.predict(row)
    assert np.asarray(pred).shape == (1,)
    expected = 0.3 * res.params["x1"] - 0.2 * res.params["x2"]
    assert_allclose(np.asarray(pred), [expected], rtol=1e-12)


@pytest.mark.parametrize("formula", ["y ~ x", "y ~ x - 1"])
@pytest.mark.parametrize("nobs", [1, 3])
@pytest.mark.parametrize("persist", [False, True])
def test_formula_series_after_remove_data(formula, nobs, persist):
    # These cases pass without the change of the condition on exog.shape[1]:
    # for formula models the index is set again later. They protect the
    # guard for a model without exog, which is what remove_data leaves.
    data = pd.DataFrame(
        {"x": [-2., -1., 0., 1., 2., 3.], "y": [-3., -0.8, 1.1, 2.7, 5.2, 6.8]}
    )
    result = OLS.from_formula(formula, data).fit()
    values = pd.Series(
        [-0.5, 0.2, 1.3], index=pd.Index([9, 4, 2], name="case"), name="x"
    ).iloc[:nobs]
    expected = np.asarray(
        result.params["x"] * values + result.params.get("Intercept", 0)
    )
    if persist:
        stream = BytesIO()
        result.save(stream, remove_data=True)
        stream.seek(0)
        result = type(result).load(stream)
    else:
        result.remove_data()
    assert result.model.exog is None
    prediction = result.predict(values)
    pdt.assert_index_equal(prediction.index, values.index)
    assert_allclose(prediction, expected, rtol=1e-13)


@pytest.mark.parametrize("model_class", [Poisson, NegativeBinomial, GLM])
@pytest.mark.parametrize("formula", [False, True])
def test_get_prediction_mean_after_remove_data(model_class, formula):
    # get_prediction with which="mean" read the number of columns of the exog
    # of the model, which remove_data deletes, and raised an AttributeError
    rng = np.random.default_rng(20261208)
    data = pd.DataFrame({"x": rng.standard_normal(100)})
    mu = np.exp(0.3 + 0.4 * data["x"])
    data["y"] = rng.negative_binomial(2, 2 / (2 + mu))
    new = pd.DataFrame({"x": [-0.5, 0.2, 1.3]}, index=[9, 4, 2])
    kwds = {"family": families.Poisson()} if model_class is GLM else {}
    if formula:
        model = model_class.from_formula("y ~ x", data, **kwds)
        exog = new
    else:
        exog_fit = data.assign(const=1.0)[["const", "x"]]
        model = model_class(data["y"], exog_fit, **kwds)
        exog = new.assign(const=1.0)[["const", "x"]]
    result = model.fit() if model_class is GLM else model.fit(disp=0)
    result.remove_data()
    assert result.model.exog is None

    frame = result.get_prediction(exog, which="mean").summary_frame()

    # delta method with the parameters of exog, without alpha of
    # NegativeBinomial, and the endpoint confidence interval
    exog_new = np.column_stack([np.ones(3), new["x"]])
    params = np.asarray(result.params)[:2]
    cov = np.asarray(result.cov_params())[:2, :2]
    linpred = exog_new @ params
    se_linpred = np.sqrt(np.sum(exog_new @ cov * exog_new, axis=1))
    q = stats.norm.ppf(0.975)
    pdt.assert_index_equal(frame.index, new.index)
    assert_allclose(frame["predicted"], np.exp(linpred), rtol=1e-12)
    assert_allclose(frame["se"], np.exp(linpred) * se_linpred, rtol=1e-10)
    lower = np.exp(linpred - q * se_linpred)
    upper = np.exp(linpred + q * se_linpred)
    assert_allclose(frame["ci_lower"], lower, rtol=1e-10)
    assert_allclose(frame["ci_upper"], upper, rtol=1e-10)


# Prediction at new rows for the Poisson GLM
#   ctl <- glm.control(epsilon=1e-15, maxit=200)
#   fr <- glm(EXECUTIONS ~ INCOME + PERPOVERTY + PERBLACK, family=poisson,
#             data=cpunish, control=ctl)
#   nd <- data.frame(INCOME=c(30000, 35000, 40000), PERPOVERTY=c(10, 15, 12),
#                    PERBLACK=c(5, 20, 10))
#   predict(fr, nd, type="link", se.fit=TRUE)
#   predict(fr, nd, type="response", se.fit=TRUE)
# in R 4.6.2
PRED_LINK = [-0.59326882278297299, 1.5680584430244877, 1.5595979552148029]
PRED_LINK_SE = [0.50549540176556851, 0.13670496565789861, 0.17807869953412578]
PRED_MEAN = [0.55251824540226457, 4.7973248662603076, 4.7569083704289783]
PRED_MEAN_SE = [0.27929543244242472, 0.65581813109189835, 0.84710405640898989]


@pytest.fixture(scope="module")
def cpunish_poisson():
    from statsmodels.datasets import cpunish

    data = cpunish.load_pandas()
    exog = data.exog[["INCOME", "PERPOVERTY", "PERBLACK"]].assign(const=1.0)
    exog = exog[["const", "INCOME", "PERPOVERTY", "PERBLACK"]]
    new = pd.DataFrame(
        {
            "const": 1.0,
            "INCOME": [30000.0, 35000, 40000],
            "PERPOVERTY": [10.0, 15, 12],
            "PERBLACK": [5.0, 20, 10],
        },
        index=["a", "b", "c"],
    )
    return data.endog, exog, new


def _quantile(use_t, df):
    return stats.t.ppf(0.975, df) if use_t else stats.norm.ppf(0.975)


@pytest.mark.parametrize("use_t", [False, True])
def test_get_prediction_glm_mean(cpunish_poisson, use_t):
    # get_prediction of GLM without `which` returns PredictionResultsMean
    endog, exog, new = cpunish_poisson
    res = GLM(endog, exog, family=families.Poisson()).fit(tol=1e-12, use_t=use_t)
    pred = res.get_prediction(new)
    # the restricted estimates are only as precise as the optimizers
    assert_allclose(pred.predicted_mean, PRED_MEAN, rtol=1e-7)
    assert_allclose(pred.predicted, PRED_MEAN, rtol=1e-7)
    assert_allclose(pred.se_mean, PRED_MEAN_SE, rtol=1e-6)
    assert_allclose(pred.var_pred_mean, np.square(PRED_MEAN_SE), rtol=1e-6)
    assert_allclose(pred.linpred.predicted_mean, PRED_LINK, rtol=1e-7)
    assert_allclose(pred.linpred.se_mean, PRED_LINK_SE, rtol=1e-6)
    assert_allclose(pred.var_resid, 1, rtol=1e-13)

    q = _quantile(use_t, res.df_resid)
    # endpoint transformation of the confidence interval of the linear
    # predictor, and delta method
    link, link_se = np.array(PRED_LINK), np.array(PRED_LINK_SE)
    ci_endpoint = np.exp(np.column_stack((link - q * link_se, link + q * link_se)))
    mean, mean_se = np.array(PRED_MEAN), np.array(PRED_MEAN_SE)
    ci_delta = np.column_stack((mean - q * mean_se, mean + q * mean_se))
    assert_allclose(pred.conf_int(), ci_endpoint, rtol=1e-6)
    assert_allclose(pred.conf_int(method="delta"), ci_delta, rtol=1e-6)

    frame = pred.summary_frame()
    assert_equal(
        list(frame.columns), ["mean", "mean_se", "mean_ci_lower", "mean_ci_upper"]
    )
    pdt.assert_index_equal(frame.index, new.index)
    assert_allclose(frame[["mean_ci_lower", "mean_ci_upper"]], ci_endpoint, rtol=1e-6)
    frame90 = pred.summary_frame(alpha=0.1)
    assert_allclose(frame90["mean_ci_lower"], pred.conf_int(alpha=0.1)[:, 0])
    assert np.all(frame90["mean_ci_lower"] > frame["mean_ci_lower"])

    with pytest.raises(ValueError, match="alpha must be in the range"):
        pred.conf_int(alpha=1.5)
    with pytest.raises(ValueError, match="method"):
        pred.conf_int(method="exact")

    labels = ["x", "y", "z"]
    frame = res.get_prediction(new.values, row_labels=labels).summary_frame()
    assert_equal(list(frame.index), labels)


@pytest.mark.parametrize(
    "family, inverse",
    [
        (families.Gamma(), lambda z: 1 / z),
        (families.InverseGaussian(), lambda z: 1 / np.sqrt(z)),
        (families.Binomial(families.links.LogC()), lambda z: 1 - np.exp(z)),
    ],
    ids=["inverse", "inverse_squared", "logc"],
)
def test_get_prediction_decreasing_link(family, inverse):
    # the lower and the upper limit were interchanged
    rng = np.random.default_rng(65432)
    x = rng.uniform(size=400)
    exog = np.column_stack([np.ones(400), x])
    if isinstance(family, families.Binomial):
        mean = 1 - np.exp(-0.5 - 0.6 * x)
        endog = (rng.uniform(size=400) < mean).astype(float)
    else:
        mean = inverse(0.5 + 0.5 * x)
        endog = rng.gamma(20, mean / 20)
    res = GLM(endog, exog, family=family).fit()

    exog_new = exog[:5]
    linpred = exog_new @ res.params
    se = np.sqrt(np.diag(exog_new @ res.cov_params() @ exog_new.T))
    q = stats.norm.ppf(0.975)
    expected = np.column_stack([inverse(linpred + q * se), inverse(linpred - q * se)])
    assert np.all(expected[:, 0] < expected[:, 1])

    pred = res.get_prediction(exog_new)
    assert_allclose(pred.conf_int(), expected, rtol=1e-10)
    frame = pred.summary_frame()
    assert_allclose(frame[["mean_ci_lower", "mean_ci_upper"]], expected, rtol=1e-10)
    pred = get_prediction_monotonic(res, exog_new)
    assert_allclose(pred.conf_int(), expected, rtol=1e-10)


def test_get_prediction_glm_identity_link():
    # with the identity link, the endpoint and delta method intervals are
    # the same, and those of a Gaussian GLM with use_t are those of OLS
    rng = np.random.default_rng(97531)
    exog = np.column_stack((np.ones(40), rng.standard_normal((40, 2))))
    endog = exog.sum(1) + rng.standard_normal(40)
    new = exog[:4] + 0.5
    res = GLM(endog, exog, family=families.Gaussian()).fit(use_t=True)
    frame_ols = OLS(endog, exog).fit().get_prediction(new).summary_frame()
    ci_ols = frame_ols[["mean_ci_lower", "mean_ci_upper"]].to_numpy()
    pred = res.get_prediction(new)
    assert_allclose(pred.se_mean, frame_ols["mean_se"], rtol=1e-12)
    assert_allclose(pred.conf_int(), ci_ols, rtol=1e-12)
    assert_allclose(pred.conf_int(method="delta"), ci_ols, rtol=1e-12)
    # the generic get_prediction with which="mean"
    pred_m = res.get_prediction(new, which="mean")
    assert_allclose(pred_m.conf_int(), ci_ols, rtol=1e-12)
    assert_allclose(pred_m.conf_int(method="delta"), ci_ols, rtol=1e-12)


@pytest.mark.parametrize(
    "model, use_t", [("glm", False), ("glm", True), ("poisson", False)]
)
def test_get_prediction_which_mean_linear(cpunish_poisson, model, use_t):
    endog, exog, new = cpunish_poisson
    if model == "glm":
        res = GLM(endog, exog, family=families.Poisson()).fit(
            tol=1e-12, use_t=use_t
        )
    else:
        start = GLM(endog, exog, family=families.Poisson()).fit().params
        res = Poisson(endog, exog).fit(start_params=start, disp=0)
    q = _quantile(use_t, res.df_resid)
    dist = stats.t(res.df_resid) if use_t else stats.norm
    link, link_se = np.array(PRED_LINK), np.array(PRED_LINK_SE)

    pred = res.get_prediction(new, which="linear")
    assert_allclose(pred.predicted, PRED_LINK, rtol=1e-7)
    assert_allclose(pred.se, PRED_LINK_SE, rtol=1e-6)
    assert_allclose(pred.tvalues, link / link_se, rtol=1e-6)
    ci_link = np.column_stack((link - q * link_se, link + q * link_se))
    assert_allclose(pred.conf_int(), ci_link, rtol=1e-6)
    frame = pred.summary_frame()
    assert_equal(list(frame.columns), ["predicted", "se", "ci_lower", "ci_upper"])
    pdt.assert_index_equal(frame.index, new.index)
    assert_allclose(frame[["ci_lower", "ci_upper"]], ci_link, rtol=1e-6)
    with pytest.warns(FutureWarning, match="alpha equal to 0 or 1"):
        ci0 = pred.conf_int(alpha=0)
    assert_equal(ci0, [[-np.inf, np.inf]] * len(link))

    # z- or t-tests of the linear predictor against 1
    z = (link - 1) / link_se
    for alternative, pvalue in [
        ("two-sided", 2 * dist.sf(np.abs(z))),
        ("larger", dist.sf(z)),
        ("smaller", dist.cdf(z)),
    ]:
        stat, pval = pred.t_test(value=1, alternative=alternative)
        assert_allclose(stat, z, rtol=1e-6)
        assert_allclose(pval, pvalue, rtol=1e-5)

    pred = res.get_prediction(new, which="mean")
    assert_allclose(pred.predicted, PRED_MEAN, rtol=1e-7)
    assert_allclose(pred.se, PRED_MEAN_SE, rtol=1e-6)
    ci_endpoint = np.exp(ci_link)
    assert_allclose(pred.conf_int(), ci_endpoint, rtol=1e-6)
    mean, mean_se = np.array(PRED_MEAN), np.array(PRED_MEAN_SE)
    ci_delta = np.column_stack((mean - q * mean_se, mean + q * mean_se))
    assert_allclose(pred.conf_int(method="delta"), ci_delta, rtol=1e-6)
    frame = pred.summary_frame()
    assert_allclose(frame[["ci_lower", "ci_upper"]], ci_endpoint, rtol=1e-6)
    with pytest.warns(FutureWarning, match="alpha equal to 0 or 1"):
        ci1 = pred.conf_int(alpha=1)
    assert_allclose(ci1, np.column_stack((pred.predicted, pred.predicted)))


@pytest.mark.parametrize("model", ["glm", "poisson"])
def test_get_prediction_delta_method(cpunish_poisson, model):
    # predictions that are not the mean or the linear predictor, and
    # averages, use the delta method
    endog, exog, new = cpunish_poisson
    if model == "glm":
        res = GLM(endog, exog, family=families.Poisson()).fit(tol=1e-12)
    else:
        start = GLM(endog, exog, family=families.Poisson()).fit().params
        res = Poisson(endog, exog).fit(start_params=start, disp=0)
    # the variance of the Poisson distribution is its mean
    which = "var_unscaled" if model == "glm" else "var"
    pred = res.get_prediction(new, which=which)
    assert_allclose(pred.predicted, PRED_MEAN, rtol=1e-7)
    # the delta method uses numerical derivatives
    assert_allclose(pred.se, PRED_MEAN_SE, rtol=1e-3)

    # weighted average of the means, the derivative of mean(w * mu) with
    # respect to the parameters is mean(w * mu * x)
    exog_new = new.to_numpy()
    mu = np.exp(exog_new @ np.asarray(res.params))
    cov = np.asarray(res.cov_params())
    for weights in [None, np.array([1.0, 2.0, 0.5])]:
        w = np.ones(3) if weights is None else weights
        pred = res.get_prediction(
            new, which="mean", average=True, agg_weights=weights
        )
        assert_allclose(pred.predicted, np.mean(w * mu), rtol=1e-10)
        grad = np.mean((w * mu)[:, None] * exog_new, axis=0)
        assert_allclose(pred.se, np.sqrt(grad @ cov @ grad), rtol=1e-3)
        q = stats.norm.ppf(0.975)
        ci = pred.predicted + q * pred.se * np.array([-1, 1])
        assert_allclose(pred.conf_int().squeeze(), ci, rtol=1e-12)


@pytest.mark.parametrize("which", [None, "mean", "linear"])
@option_context("future.pandas_predict", True)
def test_get_prediction_exog_forms(which):
    # predictions without exog use the exog of the model and its row labels;
    # lists, 1-dim arrays of a model with one column and pandas Series for
    # formulas give the same predictions as a 2-dim array
    rng = np.random.default_rng(1357)
    data = pd.DataFrame({"x": rng.uniform(0, 2, 50)}, index=np.arange(100, 150))
    data["y"] = rng.poisson(np.exp(0.5 * data["x"]))
    kwds = {"which": which} if which is not None else {}
    family = families.Poisson()
    res = GLM(data["y"], data[["x"]], family=family).fit()

    frame = res.get_prediction(**kwds).summary_frame()
    frame_exog = res.get_prediction(data[["x"]].to_numpy(), **kwds).summary_frame()
    pdt.assert_index_equal(frame.index, data.index)
    assert_allclose(frame, frame_exog, rtol=1e-12)
    predicted = res.predict(which="linear" if which == "linear" else "mean")
    assert_allclose(frame.iloc[:, 0], predicted, rtol=1e-12)
    labels = [f"r{i}" for i in range(50)]
    frame = res.get_prediction(row_labels=labels, **kwds).summary_frame()
    assert_equal(list(frame.index), labels)

    new = [0.5, 1.0, 1.5]
    frame_2d = res.get_prediction(np.array(new)[:, None], **kwds).summary_frame()
    for exog in [new, np.array(new)]:
        frame = res.get_prediction(exog, **kwds).summary_frame()
        pdt.assert_index_equal(frame.index, pd.RangeIndex(3))
        assert_allclose(frame, frame_2d, rtol=1e-12)

    res_f = GLM.from_formula("y ~ x", data, family=family).fit()
    series = pd.Series(new, name="x", index=["a", "b", "c"])
    frame = res_f.get_prediction(series, **kwds).summary_frame()
    frame_df = res_f.get_prediction(series.to_frame(), **kwds).summary_frame()
    pdt.assert_frame_equal(frame, frame_df)
    pdt.assert_index_equal(frame.index, series.index)


def test_get_prediction_linear_extra_params():
    # the linear predictor of NegativeBinomial uses the parameters of exog,
    # not alpha
    rng = np.random.default_rng(2468)
    exog = np.column_stack((np.ones(200), rng.standard_normal(200)))
    mu = np.exp(0.3 + 0.4 * exog[:, 1])
    endog = rng.negative_binomial(2, 2 / (2 + mu))
    res = NegativeBinomial(endog, exog).fit(disp=0)
    new = np.column_stack((np.ones(3), [-0.5, 0.2, 1.3]))
    pred = res.get_prediction(new, which="linear")
    params = res.params[:2]
    cov = res.cov_params()[:2, :2]
    assert_allclose(pred.predicted, new @ params, rtol=1e-12)
    assert_allclose(pred.se, np.sqrt(np.sum(new @ cov * new, axis=1)), rtol=1e-10)


def test_get_prediction_linear_index():
    # index selects the parameters of exog if they are not the first ones,
    # here those of the count model after the inflation constant of a
    # zero-inflated Poisson model. It was replaced by the first parameters.
    from statsmodels.base._prediction_inference import get_prediction_linear
    from statsmodels.discrete.count_model import ZeroInflatedPoisson

    rng = np.random.default_rng(1357)
    exog = np.column_stack((np.ones(300), rng.standard_normal(300)))
    endog = rng.poisson(np.exp(0.5 + 0.3 * exog[:, 1]))
    endog[rng.uniform(size=300) < 0.2] = 0
    res = ZeroInflatedPoisson(endog, exog).fit(method="newton", disp=0)
    new = np.column_stack((np.ones(3), [-0.5, 0.2, 1.3]))
    pred = get_prediction_linear(res, new, index=np.arange(1, 3))
    params = res.params[1:]
    cov = res.cov_params()[1:, 1:]
    assert_allclose(pred.predicted, new @ params, rtol=1e-12)
    assert_allclose(pred.se, np.sqrt(np.sum(new @ cov * new, axis=1)), rtol=1e-10)


@pytest.mark.parametrize(
    "link, transform", [(None, None), (None, "logit"), ("logit", "identity")]
)
def test_params_transform_univariate(cpunish_poisson, link, transform):
    # transform is an alias of link, used if link is None; it was ignored, so
    # that transform without link raised AttributeError. The default is the
    # log link.
    from statsmodels.base._prediction_inference import params_transform_univariate

    get_link = {"logit": families.links.Logit, "identity": families.links.Identity}
    kwds = {}
    if link is not None:
        kwds["link"] = get_link[link]()
    if transform is not None:
        kwds["transform"] = get_link[transform]()
    endog, exog, _ = cpunish_poisson
    res = GLM(endog, exog, family=families.Poisson()).fit()
    pt = params_transform_univariate(res.params, res.cov_params(), **kwds)

    params, bse = res.params, res.bse
    if kwds:
        inverse, deriv = expit, expit(params) * (1 - expit(params))
    else:
        inverse, deriv = np.exp, np.exp(params)
    assert_allclose(pt.predicted_mean, inverse(params), rtol=1e-12)
    assert_allclose(pt.se_mean, deriv * bse, rtol=1e-12)
    q = stats.norm.ppf(0.975)
    ci = inverse(np.column_stack((params - q * bse, params + q * bse)))
    assert_allclose(pt.conf_int(), ci, rtol=1e-12)
    pdt.assert_index_equal(pt.summary_frame().index, params.index)


def test_get_prediction_logit_mean():
    # the endpoint transformation uses the link of the model
    from statsmodels.discrete.discrete_model import Logit

    rng = np.random.default_rng(8642)
    exog = np.column_stack((np.ones(200), rng.standard_normal(200)))
    endog = (rng.uniform(size=200) < expit(0.2 + exog[:, 1])).astype(float)
    res = Logit(endog, exog).fit(disp=0)
    new = np.column_stack((np.ones(3), [-0.5, 0.2, 1.3]))
    pred = res.get_prediction(new, which="mean")
    linpred = new @ res.params
    se_linpred = np.sqrt(np.sum(new @ res.cov_params() * new, axis=1))
    prob = expit(linpred)
    assert_allclose(pred.predicted, prob, rtol=1e-12)
    assert_allclose(pred.se, prob * (1 - prob) * se_linpred, rtol=1e-10)
    q = stats.norm.ppf(0.975)
    ci = expit(np.column_stack((linpred - q * se_linpred, linpred + q * se_linpred)))
    assert_allclose(pred.conf_int(), ci, rtol=1e-10)


class CheckPredictReturns:

    def test_2d(self):
        res = self.res
        data = self.data

        fitted = res.fittedvalues.iloc[1:10:2]

        pred = res.predict(data.iloc[1:10:2])
        pdt.assert_index_equal(pred.index, fitted.index)
        assert_allclose(pred.values, fitted.values, rtol=1e-13)

        # plain dict
        xd = dict(zip(data.columns, data.iloc[1:10:2].values.T, strict=True))
        with pytest.warns(DeprecationWarning, match="Using"):
            pred = res.predict(xd)
        assert_equal(pred.index, np.arange(len(pred)))
        assert_allclose(pred.values, fitted.values, rtol=1e-13)

    def test_1d(self):
        # one observation
        res = self.res
        data = self.data

        pred = res.predict(data.iloc[:1])
        pdt.assert_index_equal(pred.index, data.iloc[:1].index)
        fv = np.asarray(res.fittedvalues)
        assert_allclose(pred.values, fv[0], rtol=1e-13)

        fittedm = res.fittedvalues.mean()
        xmean = data.mean()
        pred = res.predict(xmean.to_frame().T)
        assert_equal(pred.index, np.arange(1))
        assert_allclose(pred, fittedm, rtol=1e-13)

        # Series
        pred = res.predict(data.mean())
        assert_equal(pred.index, np.arange(1))
        assert_allclose(pred.values, fittedm, rtol=1e-13)

        # dict with scalar value (is plain dict)
        # Note: this warns about dropped nan, even though there are None -FIXED
        with pytest.warns(DeprecationWarning, match="Using"):
            pred = res.predict(data.mean().to_dict())
        assert_equal(pred.index, np.arange(1))
        assert_allclose(pred.values, fittedm, rtol=1e-13)

    def test_without_formula(self):
        res = self.res
        data = self.data
        fitted = res.fittedvalues.iloc[1:10:2]

        # plain numpy array
        pred = res.predict(res.model.exog[1:10:2], transform=False)
        assert_allclose(pred, fitted.values, rtol=1e-13)

        # pandas DataFrame
        x = pd.DataFrame(
            res.model.exog[1:10:2],
            index=data.index[1:10:2],
            columns=res.model.exog_names,
        )
        pred = res.predict(x)
        pdt.assert_index_equal(pred.index, fitted.index)
        assert_allclose(pred.values, fitted.values, rtol=1e-13)

        # one observation - 1-D
        pred = res.predict(res.model.exog[1], transform=False)
        assert_allclose(pred, fitted.values[0], rtol=1e-13)

        # one observation - pd.Series
        pred = res.predict(x.iloc[0])
        pdt.assert_index_equal(pred.index, fitted.index[:1])
        assert_allclose(pred.values[0], fitted.values[0], rtol=1e-13)


class TestPredictOLS(CheckPredictReturns):

    @classmethod
    def setup_class(cls):
        nobs = 30
        rs = np.random.RandomState(987128)
        x = rs.randn(nobs, 3)
        y = x.sum(1) + rs.randn(nobs)
        index = [f"obs{i:02d}" for i in range(nobs)]
        # add one extra column to check that it does not matter
        cls.data = pd.DataFrame(
            np.round(np.column_stack((y, x)), 4),
            columns="y var1 var2 var3".split(),
            index=index,
        )

        cls.res = OLS.from_formula("y ~ var1 + var2", data=cls.data).fit()


class TestPredictGLM(CheckPredictReturns):

    @classmethod
    def setup_class(cls):
        nobs = 30
        rs = np.random.RandomState(987128)
        x = rs.randn(nobs, 3)
        y = x.sum(1) + rs.randn(nobs)
        index = [f"obs{i:02d}" for i in range(nobs)]
        # add one extra column to check that it does not matter
        cls.data = pd.DataFrame(
            np.round(np.column_stack((y, x)), 4),
            columns="y var1 var2 var3".split(),
            index=index,
        )

        cls.res = GLM.from_formula("y ~ var1 + var2", data=cls.data).fit()

    def test_predict_offset(self):
        res = self.res
        data = self.data

        fitted = res.fittedvalues.iloc[1:10:2]
        offset = np.arange(len(fitted))
        fitted = fitted + offset

        pred = res.predict(data.iloc[1:10:2], offset=offset)
        pdt.assert_index_equal(pred.index, fitted.index)
        assert_allclose(pred.values, fitted.values, rtol=1e-13)

        # plain dict
        xd = dict(zip(data.columns, data.iloc[1:10:2].values.T, strict=True))
        with pytest.warns(DeprecationWarning, match="Using"):
            pred = res.predict(xd, offset=offset)
        assert_equal(pred.index, np.arange(len(pred)))
        assert_allclose(pred.values, fitted.values, rtol=1e-13)

        # offset as pandas.Series
        data2 = data.iloc[1:10:2].copy()
        data2["offset"] = offset
        pred = res.predict(data2, offset=data2["offset"])
        pdt.assert_index_equal(pred.index, fitted.index)
        assert_allclose(pred.values, fitted.values, rtol=1e-13)

        # check nan in exog is ok, preserves index matching offset length
        data2 = data.iloc[1:10:2].copy()
        data2["offset"] = offset
        data2.iloc[0, 1] = np.nan
        pred = res.predict(data2, offset=data2["offset"])
        pdt.assert_index_equal(pred.index, fitted.index)
        fitted_nan = fitted.copy()
        fitted_nan.iloc[0] = np.nan
        assert_allclose(pred.values, fitted_nan.values, rtol=1e-13)


@pytest.mark.parametrize("which", [None, "mean"])
@pytest.mark.parametrize(
    "family",
    [families.Gamma, families.InverseGaussian],
)
def test_get_prediction_inverse_links_no_warning(family, which):
    # The check for a linear link evaluated the inverse link at 0, which warned
    # "divide by zero encountered in power"
    rng = np.random.default_rng(34567)
    exog = np.column_stack([np.ones(100), rng.uniform(0.5, 1.5, size=100)])
    endog = rng.gamma(5.0, 0.2 / (exog @ [0.5, 0.5]))
    res = GLM(endog, exog, family=family()).fit()
    kwds = {} if which is None else {"which": which}
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        frame = res.get_prediction(exog[:3], **kwds).summary_frame()
    linpred = exog[:3] @ res.params
    se = np.sqrt((exog[:3] @ res.cov_params() * exog[:3]).sum(1))
    q = stats.norm.isf(0.025)
    ends = res.model.family.link.inverse(
        np.column_stack([linpred - q * se, linpred + q * se])
    )
    # the confidence interval is in the last two columns, the inverse link is
    # decreasing so that the order of the limits is not used
    assert_allclose(np.sort(frame.iloc[:, -2:]), np.sort(ends), rtol=1e-10)


@pytest.mark.parametrize("weights", [None, np.array([1.0, 2.0, 0.5])])
@pytest.mark.parametrize("model", ["glm", "poisson"])
def test_get_prediction_linear_average(cpunish_poisson, model, weights):
    # the average of w * x'b is xbar'b with xbar the average of w * x
    endog, exog, new = cpunish_poisson
    if model == "glm":
        res = GLM(endog, exog, family=families.Poisson()).fit()
    else:
        start = GLM(endog, exog, family=families.Poisson()).fit().params
        res = Poisson(endog, exog).fit(start_params=start, disp=0)
    w = np.ones(3) if weights is None else weights
    xbar = np.mean(w[:, None] * new.to_numpy(), axis=0)
    pred = res.get_prediction(new, which="linear", average=True, agg_weights=weights)
    assert_allclose(pred.predicted, [xbar @ np.asarray(res.params)], rtol=1e-10)
    # the delta method uses numerical derivatives
    cov = np.asarray(res.cov_params())
    assert_allclose(pred.se, [np.sqrt(xbar @ cov @ xbar)], rtol=1e-6)


@pytest.mark.parametrize("kind", ["list", "series", "reordered"])
@pytest.mark.parametrize("model", ["glm", "poisson"])
def test_get_prediction_agg_weights_array_like(cpunish_poisson, model, kind):
    # only an ndarray could be used for agg_weights, a Series is matched to
    # the rows of exog
    endog, exog, new = cpunish_poisson
    if model == "glm":
        res = GLM(endog, exog, family=families.Poisson()).fit()
    else:
        start = GLM(endog, exog, family=families.Poisson()).fit().params
        res = Poisson(endog, exog).fit(start_params=start, disp=0)
    values = [1.0, 2.0, 0.5]
    weights = {
        "list": values,
        "series": pd.Series(values, index=new.index),
        "reordered": pd.Series(values, index=new.index)[::-1],
    }[kind]
    expected = np.mean(np.asarray(res.predict(new)) * values)
    # which is None by default in GLM, which does not average
    pred = res.get_prediction(new, which="mean", average=True, agg_weights=weights)
    assert_allclose(pred.predicted, [expected], rtol=1e-12)


def test_get_prediction_agg_weights_other_labels(cpunish_poisson):
    endog, exog, new = cpunish_poisson
    res = GLM(endog, exog, family=families.Poisson()).fit()
    weights = pd.Series([1.0, 2.0, 0.5], index=["x", "y", "z"])
    with pytest.raises(ValueError, match="agg_weights"):
        res.get_prediction(new, which="mean", average=True, agg_weights=weights)


def _prediction(kind):
    rng = np.random.default_rng(3579)
    exog = np.column_stack((np.ones(100), rng.standard_normal(100)))
    endog = rng.poisson(np.exp(exog @ [0.5, 0.4]))
    res = GLM(endog, exog, family=families.Poisson()).fit()
    new = exog[:2]
    if kind == "mean_delta":
        return res.get_prediction(new), {"method": "delta"}
    if kind == "linear":
        return res.get_prediction(new, which="linear"), {}
    return get_prediction_monotonic(res, new), {}


@pytest.mark.parametrize("alpha", [0, 1])
def test_conf_int_alpha_limits_mean_raises(alpha):
    pred, kwds = _prediction("mean_delta")
    with pytest.raises(ValueError, match="alpha must be in the range"):
        pred.conf_int(alpha=alpha, **kwds)


@pytest.mark.parametrize("kind", ["linear", "monotonic"])
def test_conf_int_alpha_limits_deprecated(kind):
    pred, kwds = _prediction(kind)
    predicted = np.column_stack((pred.predicted, pred.predicted))
    if kind == "monotonic":
        limits = [[0, np.inf]] * 2
    else:
        limits = [[-np.inf, np.inf]] * 2
    with pytest.warns(FutureWarning, match="alpha equal to 0 or 1"):
        ci0 = pred.conf_int(alpha=0, **kwds)
    assert_equal(ci0, limits)
    with pytest.warns(FutureWarning, match="alpha equal to 0 or 1"):
        ci1 = pred.conf_int(alpha=1.0, **kwds)
    assert_allclose(ci1, predicted, rtol=1e-12)


def test_summary_frame_alpha_limits_deprecated():
    pred, _ = _prediction("linear")
    with pytest.warns(FutureWarning, match="alpha equal to 0 or 1"):
        frame = pred.summary_frame(alpha=0)
    assert_equal(
        frame[["ci_lower", "ci_upper"]].to_numpy(), [[-np.inf, np.inf]] * 2
    )


@pytest.mark.parametrize("kind", ["mean_delta", "linear", "monotonic"])
def test_conf_int_alpha_array_deprecated(kind):
    pred, kwds = _prediction(kind)
    expected = np.vstack(
        (
            pred.conf_int(alpha=0.05, **kwds)[0],
            pred.conf_int(alpha=0.2, **kwds)[1],
        )
    )
    with pytest.warns(FutureWarning, match="An array alpha"):
        ci = pred.conf_int(alpha=np.array([0.05, 0.2]), **kwds)
    assert_allclose(ci, expected, rtol=1e-12)


@pytest.mark.parametrize(
    "alpha",
    [np.array([0.05, 95]), np.array([0.05, np.nan]), np.array([0.05, 0.1, 0.2])],
    ids=["above_one", "nan", "wrong_length"],
)
def test_conf_int_alpha_array_invalid(alpha):
    pred, _ = _prediction("linear")
    with pytest.raises(TypeError, match="alpha must be"):
        pred.conf_int(alpha=alpha)


@pytest.mark.parametrize(
    "family", [families.Gamma(), families.InverseGaussian()], ids=["inv", "inv_sq"]
)
def test_conf_int_alpha_zero_no_limit_interval(family):
    # the infinite limits of the linear predictor are not mapped to an interval
    rng = np.random.default_rng(65432)
    exog = np.column_stack((np.ones(100), rng.uniform(size=100)))
    mean = 1 / (1 + exog[:, 1])
    endog = rng.gamma(20, mean / 20)
    res = GLM(endog, exog, family=family).fit()
    pred = get_prediction_monotonic(res, exog[:2])
    with (
        pytest.raises(ValueError, match="alpha must be in the range"),
        pytest.warns(FutureWarning, match="alpha equal to 0 or 1"),
    ):
        pred.conf_int(alpha=0)


@pytest.mark.parametrize("container", ["array", "list"])
def test_predict_object_na_deprecated(container):
    rng = np.random.default_rng(2468)
    exog = np.column_stack((np.ones(30), rng.standard_normal(30)))
    res = OLS(exog @ [1.0, 0.5] + rng.standard_normal(30), exog).fit()
    new = [[1.0, pd.NA], [1.0, 2.0]]
    if container == "array":
        new = np.array(new, dtype=object)
    expected = res.predict(np.array([[1.0, np.nan], [1.0, 2.0]]))
    with pytest.warns(FutureWarning, match="pd.NA in an object exog"):
        predicted = res.predict(new)
    assert predicted.dtype == np.float64
    assert_allclose(predicted, expected, rtol=1e-13)


def test_predict_object_strings_raises():
    rng = np.random.default_rng(2468)
    exog = np.column_stack((np.ones(30), rng.standard_normal(30)))
    res = OLS(exog @ [1.0, 0.5] + rng.standard_normal(30), exog).fit()
    new = np.array([[1.0, "a"], [1.0, pd.NA]], dtype=object)
    with pytest.raises(ValueError, match="could not convert string"):
        res.predict(new)
    with pytest.raises(ValueError, match="could not convert string"):
        res.predict(np.array([["a", "b"]]))


class _LabelModel(GenericLikelihoodModel):
    def nloglikeobs(self, params):
        return 0.5 * (self.endog - params[0]) ** 2

    def predict(self, params, exog=None):
        return np.array([f"{value}:{params[0]:.1f}" for value in np.ravel(exog)])


def test_predict_user_model_non_numeric_exog_deprecated(monkeypatch):
    # a model that is defined outside of statsmodels
    monkeypatch.setattr(_LabelModel.predict, "__module__", "user_module")
    res = _LabelModel(np.arange(10.0), np.ones((10, 1))).fit(disp=0)
    exog = np.array(["a", "b"])
    expected = res.model.predict(res.params, exog)
    with pytest.warns(FutureWarning, match="cannot be converted to float"):
        predicted = res.predict(exog, transform=False)
    assert_equal(predicted, expected)
