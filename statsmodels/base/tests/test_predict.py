"""
Tests for Results.predict
"""

from statsmodels.compat.pandas import testing as pdt
from statsmodels.compat.pytest import pytest_warns

from io import BytesIO

import numpy as np
from numpy.testing import assert_allclose, assert_equal
import pandas as pd
import pytest
from scipy import stats
from scipy.special import expit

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

    # NegativeBinomial has no link, and the endpoint transformation of its
    # mean warns that it uses the log link
    warn = UserWarning if model_class is NegativeBinomial else None
    with pytest_warns(warn):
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
