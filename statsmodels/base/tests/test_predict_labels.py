"""
The predictions for the data of a model are labelled if the data are

With the option ``future.pandas_predict``, ``results.predict()`` has the
labels of ``results.predict(exog)`` for the exog of the model, and is an array
for NumPy data. Without it, it is an array with a FutureWarning for pandas
data.
"""

import inspect
import warnings

import numpy as np
from numpy.testing import assert_allclose, assert_equal
import pandas as pd
from pandas.testing import assert_frame_equal, assert_index_equal, assert_series_equal
import pytest

from statsmodels import option_context
from statsmodels.discrete._diagnostics_count import (
    test_poisson_zeroinflation_broek as zeroinflation_broek,
    test_poisson_zeroinflation_jh as zeroinflation_jh,
    test_poisson_zeros as poisson_zeros,
)
from statsmodels.discrete.count_model import (
    ZeroInflatedNegativeBinomialP,
    ZeroInflatedPoisson,
)
from statsmodels.discrete.diagnostic import CountDiagnostic
from statsmodels.discrete.discrete_model import (
    GeneralizedPoisson,
    Logit,
    MNLogit,
    NegativeBinomial,
    NegativeBinomialP,
    Poisson,
)
from statsmodels.discrete.truncated_model import HurdleCountModel
from statsmodels.duration.hazard_regression import PHReg
from statsmodels.formula.api import mnlogit, ols
from statsmodels.gam.api import BSplines, GLMGam
from statsmodels.genmod.families import Poisson as PoissonFamily
from statsmodels.genmod.generalized_estimating_equations import GEE
from statsmodels.genmod.generalized_linear_model import GLM
from statsmodels.miscmodels.ordinal_model import OrderedModel
from statsmodels.multivariate.multivariate_ols import MultivariateLS
from statsmodels.othermod.betareg import BetaModel
from statsmodels.regression.linear_model import OLS
from statsmodels.regression.mixed_linear_model import MixedLM
from statsmodels.regression.quantile_regression import QuantReg
from statsmodels.robust.robust_linear_model import RLM
from statsmodels.stats._diagnostic_other import lm_test_glm
from statsmodels.treatment.treatment_effects import TreatmentEffect
from statsmodels.tsa.arima.model import ARIMA

OPTION = "future.pandas_predict"
MATCH = "Set the option future.pandas_predict to True"
NOBS = 90
RNG = np.random.default_rng(20261227)
# labels that are neither sorted nor positions
INDEX = pd.Index([f"r{i}" for i in RNG.permutation(NOBS)])
EXOG = pd.DataFrame({"const": 1.0, "x": RNG.normal(size=NOBS)}, index=INDEX)
Y = pd.Series(EXOG["x"] + RNG.normal(size=NOBS), name="y")
COUNT = pd.Series(RNG.poisson(np.exp(0.8 + 0.2 * EXOG["x"])), index=INDEX, name="c")
BINARY = (Y > 0).astype(int)
LEVEL = pd.Series(np.digitize(Y, [-0.5, 0.5]), index=INDEX, name="o")
PROPORTION = pd.Series(RNG.uniform(0.05, 0.95, size=NOBS), index=INDEX, name="p")
GROUPS = np.arange(NOBS) % 15

MODELS = {
    "ols": lambda y, x: OLS(y(Y), x(EXOG)).fit(),
    "ols_elastic_net": lambda y, x: OLS(y(Y), x(EXOG)).fit_regularized(alpha=0.1),
    "quantreg": lambda y, x: QuantReg(y(Y), x(EXOG)).fit(),
    "rlm": lambda y, x: RLM(y(Y), x(EXOG)).fit(),
    "mixedlm": lambda y, x: MixedLM(y(Y), x(EXOG), groups=GROUPS).fit(),
    "glm": lambda y, x: GLM(y(COUNT), x(EXOG), family=PoissonFamily()).fit(),
    "gee": lambda y, x: GEE(y(Y), x(EXOG), groups=GROUPS).fit(),
    "logit": lambda y, x: Logit(y(BINARY), x(EXOG)).fit(disp=0),
    "poisson": lambda y, x: Poisson(y(COUNT), x(EXOG)).fit(disp=0),
    "zip": lambda y, x: ZeroInflatedPoisson(y(COUNT), x(EXOG)).fit(disp=0),
    "hurdle": lambda y, x: HurdleCountModel(y(COUNT), x(EXOG)).fit(disp=0),
    "ordered": lambda y, x: OrderedModel(y(LEVEL), x(EXOG[["x"]])).fit(disp=0),
    "beta": lambda y, x: BetaModel(y(PROPORTION), x(EXOG)).fit(disp=0),
    "mnlogit": lambda y, x: MNLogit(y(LEVEL), x(EXOG)).fit(disp=0),
    "mnlogit_l1": lambda y, x: MNLogit(y(LEVEL), x(EXOG)).fit_regularized(
        alpha=0.1, disp=0
    ),
}
CASES = [(name, {}) for name in MODELS]
CASES += [
    ("glm", {"which": "linear"}),
    ("poisson", {"which": "prob"}),
    ("poisson", {"which": "var"}),
    ("poisson", {"which": "prob", "y_values": [0]}),
    ("zip", {"which": "prob-zero"}),
    ("ordered", {"which": "linpred"}),
    ("mnlogit", {"which": "linear"}),
]


def same(x):
    return x


def fit(name, y, x):
    with warnings.catch_warnings():
        # the convergence of the fits does not matter
        warnings.simplefilter("ignore")
        return MODELS[name](y, x)


@pytest.fixture
def labelled():
    with option_context(OPTION, True):
        yield


def no_future_warning(func, *args, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        return func(*args, **kwargs)


def check_default(res, **kwargs):
    """
    Without the option the predictions are an array with one FutureWarning
    """
    with option_context(OPTION, True):
        expected = no_future_warning(res.predict, **kwargs)
    assert isinstance(expected, (pd.Series, pd.DataFrame))
    assert_index_equal(expected.index, INDEX)
    for args in [{}, {"exog": None}]:
        with pytest.warns(FutureWarning, match=MATCH) as record:
            predicted = res.predict(**args, **kwargs)
        assert len(record) == 1
        # the warning points at the code of the user
        assert record[0].filename == __file__
        assert type(predicted) is np.ndarray
        assert predicted.dtype == np.float64
        assert predicted.shape == expected.shape
        assert_allclose(predicted, expected.to_numpy(), rtol=1e-12)


@pytest.mark.parametrize("name, kwargs", CASES)
def test_in_sample_default(name, kwargs):
    check_default(fit(name, same, same), **kwargs)


@pytest.mark.parametrize("name, kwargs", CASES)
def test_other_calls_do_not_warn(name, kwargs):
    res = fit(name, same, same)
    exog = EXOG[["x"]] if name == "ordered" else EXOG
    predicted = no_future_warning(res.predict, exog, **kwargs)
    assert isinstance(predicted, (pd.Series, pd.DataFrame))
    predicted = no_future_warning(res.predict, np.asarray(exog), **kwargs)
    assert type(predicted) is np.ndarray

    res = fit(name, np.asarray, np.asarray)
    assert type(no_future_warning(res.predict, **kwargs)) is np.ndarray


@pytest.mark.parametrize("value", [False, True])
def test_already_pandas(value):
    # these returned pandas objects in 0.15, and do so with either value
    dates = pd.period_range("2000-01", periods=NOBS, freq="M")
    arima = ARIMA(pd.Series(Y.to_numpy(), index=dates), order=(1, 0, 0)).fit()
    with option_context(OPTION, value):
        assert isinstance(no_future_warning(arima.predict), pd.Series)


@pytest.mark.parametrize("kind", ["frame", "dict"])
def test_mnlogit_formula(kind):
    data = EXOG.assign(o=LEVEL)
    if kind == "dict":
        data = {name: np.asarray(data[name]) for name in data}
    res = mnlogit("o ~ x", data).fit(disp=0)
    index = INDEX if kind == "frame" else pd.RangeIndex(NOBS)
    with option_context(OPTION, True):
        labelled = no_future_warning(res.predict)
    # the positions of a dict are int32 on 32-bit platforms, Pyodide
    assert_index_equal(labelled.index, index, exact=kind == "frame")
    assert list(labelled.columns) == [0, 1, 2]
    with pytest.warns(FutureWarning, match=MATCH) as record:
        predicted = res.predict()
    assert len(record) == 1
    assert record[0].filename == __file__
    assert type(predicted) is np.ndarray
    assert_allclose(predicted, labelled.to_numpy(), rtol=1e-12)


def test_mnlogit_dropped_rows():
    # pandas endog and NumPy exog: the labels still include the dropped rows
    exog = EXOG.to_numpy().copy()
    exog[[3, 7], 1] = np.nan
    res = MNLogit(LEVEL, exog, missing="drop").fit(disp=0)
    with option_context(OPTION, True):
        labelled = no_future_warning(res.predict)
    assert_index_equal(labelled.index, INDEX.delete([3, 7]))
    with pytest.warns(FutureWarning, match=MATCH) as record:
        predicted = res.predict()
    assert len(record) == 1
    assert record[0].filename == __file__
    assert type(predicted) is np.ndarray
    assert_allclose(predicted, labelled.to_numpy(), rtol=1e-12)
    # the diagnostics use the predictions of the model and do not warn
    no_future_warning(res.pred_table)
    for name in ("resid_response", "resid_misclassified"):
        no_future_warning(getattr, res._results, name)


@pytest.mark.usefixtures("labelled")
@pytest.mark.parametrize("name, kwargs", CASES)
def test_in_sample(name, kwargs):
    res = fit(name, same, same)
    exog = EXOG[["x"]] if name == "ordered" else EXOG
    expected = res.predict(exog, **kwargs)
    predicted = res.predict(**kwargs)
    assert_index_equal(predicted.index, INDEX)
    if expected.ndim == 1:
        assert_series_equal(predicted, expected)
    else:
        assert_frame_equal(predicted, expected)
    # an array for new data without labels
    assert type(res.predict(np.asarray(exog), **kwargs)) is np.ndarray

    res = fit(name, np.asarray, np.asarray)
    predicted_np = res.predict(**kwargs)
    assert type(predicted_np) is np.ndarray
    assert_allclose(predicted_np, predicted, rtol=1e-6)


@pytest.mark.usefixtures("labelled")
def test_missing():
    data = EXOG.assign(y=Y)
    data.loc[INDEX[[3, 7]], "y"] = np.nan
    data.loc[INDEX[5], "x"] = np.nan
    expected = INDEX.delete([3, 5, 7])
    res = ols("y ~ x", data).fit()
    assert_index_equal(res.predict().index, expected)
    assert_series_equal(res.predict(), res.fittedvalues)
    res = OLS(data["y"], data[["const", "x"]], missing="drop").fit()
    assert_index_equal(res.predict().index, expected)


def fit_gam():
    smoother = BSplines(EXOG[["x"]], df=[5], degree=[3], include_intercept=False)
    return GLMGam(Y, smoother=smoother).fit()


def test_gam_default():
    res = fit_gam()
    check_default(res)
    new = np.asarray(EXOG[["x"]])
    predicted = no_future_warning(res.predict, exog_smooth=new)
    assert type(predicted) is np.ndarray


@pytest.mark.usefixtures("labelled")
def test_gam_new_smooth():
    # new values for the smooth terms are not the data of the model
    res = fit_gam()
    assert_series_equal(res.predict(), res.fittedvalues)
    new = np.asarray(EXOG[["x"]])[::-1]
    for predicted in (res.predict(None, new), res.predict(exog_smooth=new)):
        assert type(predicted) is np.ndarray
        assert_allclose(predicted, res.fittedvalues.iloc[::-1])


@pytest.mark.parametrize("use_endog_names", [True, False, None])
def test_multivariate_ls_default(use_endog_names):
    endog = pd.DataFrame({"a": Y, "b": PROPORTION})
    res = MultivariateLS(endog, EXOG).fit(use_endog_names=use_endog_names)
    # one warning, and none about the names of the columns of a DataFrame
    with pytest.warns(FutureWarning, match=MATCH) as record:
        predicted = res.predict()
    assert len(record) == 1
    assert record[0].filename == __file__
    assert type(predicted) is np.ndarray
    assert_allclose(predicted, res._results.fittedvalues, rtol=1e-12)
    # without the wrapper the predictions are arrays, as in earlier releases
    predicted = no_future_warning(res._results.predict)
    assert type(predicted) is np.ndarray


@pytest.mark.usefixtures("labelled")
@pytest.mark.parametrize("use_endog_names", [True, False])
def test_multivariate_ls(use_endog_names):
    endog = pd.DataFrame({"a": Y, "b": PROPORTION})
    res = MultivariateLS(endog, EXOG).fit(use_endog_names=use_endog_names)
    columns = ["a", "b"] if use_endog_names else [0, 1]
    predicted = res.predict()
    assert_equal(list(predicted.columns), columns)
    assert_frame_equal(predicted, res.predict(EXOG))
    assert type(res._results.fittedvalues) is np.ndarray


@pytest.mark.usefixtures("labelled")
@pytest.mark.parametrize("pred_type", ["lhr", "hr", "cumhaz", "surv"])
def test_phreg_bunch(pred_type):
    # PHReg returns a Bunch, whose arrays are labelled for the data
    res = PHReg(PROPORTION, EXOG[["x"]]).fit()
    res_np = PHReg(np.asarray(PROPORTION), np.asarray(EXOG[["x"]])).fit()
    predicted = res.predict(pred_type=pred_type)
    expected = res_np.predict(pred_type=pred_type)
    attrs = ["predicted_values"]
    if pred_type == "lhr":
        attrs.append("standard_errors")
    else:
        assert predicted.standard_errors is None
    for attr in attrs:
        value, value_np = getattr(predicted, attr), getattr(expected, attr)
        assert type(value_np) is np.ndarray
        assert_series_equal(value, pd.Series(value_np, index=PROPORTION.index))
    # new data are not labelled, neither are the predictions of the model
    new = res.predict(exog=EXOG[["x"]], endog=PROPORTION, pred_type=pred_type)
    assert type(new.predicted_values) is np.ndarray
    model_predicted = res.model.predict(np.asarray(res.params))
    assert type(model_predicted.predicted_values) is np.ndarray


@pytest.mark.parametrize("pred_type", ["lhr", "hr", "cumhaz", "surv"])
def test_phreg_bunch_default(pred_type):
    # without the option, the arrays of 0.15 with a warning
    res = PHReg(PROPORTION, EXOG[["x"]]).fit()
    res_np = PHReg(np.asarray(PROPORTION), np.asarray(EXOG[["x"]])).fit()
    expected = res_np.predict(pred_type=pred_type)
    msg = "predict without exog returns arrays.*future.pandas_predict"
    with pytest.warns(FutureWarning, match=msg) as record:
        predicted = res.predict(pred_type=pred_type)
    assert len(record) == 1
    assert record[0].filename == __file__
    assert type(predicted.predicted_values) is np.ndarray
    assert_allclose(predicted.predicted_values, expected.predicted_values)
    if pred_type == "lhr":
        assert type(predicted.standard_errors) is np.ndarray
        assert_allclose(predicted.standard_errors, expected.standard_errors)
    else:
        assert predicted.standard_errors is None
    # no warning for new data or for a model without pandas data
    no_future_warning(
        res.predict, exog=EXOG[["x"]], endog=PROPORTION, pred_type=pred_type
    )
    no_future_warning(res_np.predict, pred_type=pred_type)


def test_signature_and_doc():
    # as for the method of the results without the wrapper
    res = fit("ols", same, same)
    assert inspect.signature(res.predict) == inspect.signature(res._results.predict)
    assert res.predict.__doc__ == res._results.predict.__doc__


@pytest.mark.parametrize("value", [False, True])
def test_functions_of_results(value):
    # functions that use the in-sample prediction give the same results and
    # do not warn
    with option_context(OPTION, value), warnings.catch_warnings():
        warnings.filterwarnings("error", ".*future.pandas_predict", FutureWarning)
        check_functions_of_results()


def check_functions_of_results():
    res = fit("poisson", same, same)
    res_np = fit("poisson", np.asarray, np.asarray)
    for func in (zeroinflation_jh, zeroinflation_broek, poisson_zeros):
        assert_allclose(func(res).statistic, func(res_np).statistic, rtol=1e-6)
    probs = CountDiagnostic(res).probs_predicted
    assert type(probs) is np.ndarray
    test = CountDiagnostic(res).test_chisquare_prob(bin_edges=np.arange(4))
    test_np = CountDiagnostic(res_np).test_chisquare_prob(bin_edges=np.arange(4))
    assert_allclose(test.statistic, test_np.statistic, rtol=1e-6)
    extra = np.asarray(EXOG["x"]) ** 2
    lm = lm_test_glm(fit("glm", same, same), extra)
    lm_np = lm_test_glm(fit("glm", np.asarray, np.asarray), extra)
    assert_allclose(lm.c1, lm_np.c1, rtol=1e-6)


# models that predict from another fit for their starting values
@pytest.mark.parametrize(
    "klass",
    [
        GeneralizedPoisson,
        NegativeBinomial,
        NegativeBinomialP,
        ZeroInflatedNegativeBinomialP,
    ],
)
def test_internal_calls_do_not_warn(klass):
    model = klass(COUNT, EXOG)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        warnings.filterwarnings("error", ".*future.pandas_predict", FutureWarning)
        res = model.fit(disp=0)
        res.summary()
        res.get_prediction().summary_frame()
        assert isinstance(res.fittedvalues, pd.Series)
        res.resid  # noqa: B018


def test_treatment_effect_does_not_warn():
    treatment = (RNG.uniform(size=NOBS) < 0.5).astype(int)
    select = Logit(pd.Series(treatment, index=INDEX), EXOG).fit(disp=0)
    with warnings.catch_warnings():
        warnings.filterwarnings("error", ".*future.pandas_predict", FutureWarning)
        teff = TreatmentEffect(OLS(Y, EXOG), treatment, results_select=select)
        teff.ipw()
        teff.overlap_summary()
