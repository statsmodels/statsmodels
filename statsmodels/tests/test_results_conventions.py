"""
Conventions for the output of fitted models

Every public attribute of the results of the main models is checked, so that a
new attribute or a new model cannot break the conventions unnoticed:

- a scalar is a Python scalar, not a NumPy scalar or an array;
- the statistics of the parameters have the shape and the type of ``params``;
- with pandas data, output with one row for each observation or parameter has
  the labels of the data or of ``params``; NumPy data give arrays.

The known exceptions are listed for each model, and a test also fails if an
exception is not needed anymore.
"""

from functools import cache
import warnings

import numpy as np
from numpy.testing import assert_allclose, assert_equal
import pandas as pd
from pandas.testing import assert_index_equal
import pytest

from statsmodels.discrete.conditional_models import (
    ConditionalLogit,
    ConditionalMNLogit,
    ConditionalPoisson,
)
from statsmodels.discrete.count_model import ZeroInflatedPoisson
from statsmodels.discrete.discrete_model import (
    GeneralizedPoisson,
    Logit,
    MNLogit,
    NegativeBinomial,
    NegativeBinomialP,
    Poisson,
    Probit,
)
from statsmodels.discrete.truncated_model import HurdleCountModel, TruncatedLFPoisson
from statsmodels.duration.hazard_regression import PHReg
from statsmodels.gam.api import BSplines, GLMGam
from statsmodels.genmod.families import Poisson as PoissonFamily
from statsmodels.genmod.generalized_estimating_equations import (
    GEE,
    NominalGEE,
    OrdinalGEE,
)
from statsmodels.genmod.generalized_linear_model import GLM
from statsmodels.miscmodels.ordinal_model import OrderedModel
from statsmodels.multivariate.multivariate_ols import MultivariateLS
from statsmodels.othermod.betareg import BetaModel
from statsmodels.regression.linear_model import GLS, GLSAR, OLS, WLS
from statsmodels.regression.mixed_linear_model import MixedLM
from statsmodels.regression.quantile_regression import QuantReg
from statsmodels.regression.recursive_ls import RecursiveLS
from statsmodels.robust.robust_linear_model import RLM
from statsmodels.tsa.api import (
    ARDL,
    ARIMA,
    SARIMAX,
    STL,
    SVAR,
    UECM,
    VAR,
    VARMAX,
    VECM,
    AutoReg,
    DynamicFactor,
    ETSModel,
    ExponentialSmoothing,
    MarkovRegression,
    UnobservedComponents,
)

NOBS = 120
RNG = np.random.default_rng(20261228)
# labels that are neither sorted nor positions
INDEX = pd.Index([f"r{i}" for i in RNG.permutation(NOBS)])
X = pd.DataFrame(RNG.normal(size=(NOBS, 2)), index=INDEX, columns=["x1", "x2"])
EXOG = X.assign(const=1.0)
Y = pd.Series(X["x1"] + RNG.normal(size=NOBS), name="y")
COUNT = pd.Series(RNG.poisson(np.exp(0.8 + 0.2 * X["x1"])), index=INDEX, name="c")
BINARY = (Y > 0).astype(int)
LEVEL = pd.Series(np.digitize(Y, [-0.5, 0.5]), index=INDEX, name="o")
PROPORTION = pd.Series(RNG.uniform(0.05, 0.95, size=NOBS), index=INDEX, name="p")
GROUPS = np.arange(NOBS) % 20
WEIGHTS = np.linspace(1, 2, NOBS)

DATES = pd.period_range("2000-01", periods=NOBS, freq="M")
TS = pd.Series(10 + 0.3 * RNG.normal(size=NOBS).cumsum(), index=DATES, name="ts")
TS += 0.5 * RNG.normal(size=NOBS)
TS_EXOG = pd.DataFrame({"z": RNG.normal(size=NOBS), "const": 1.0}, index=DATES)
TS_MULTI = pd.DataFrame(RNG.normal(size=(NOBS, 3)), index=DATES, columns=list("abc"))
TS_MULTI = TS_MULTI.add(TS_MULTI["a"].shift(1, fill_value=0), axis=0)
# the level changes every 15 periods
REGIMES = 5.0 * (np.arange(NOBS) // 15 % 2) + TS_MULTI["b"]

POISSON = PoissonFamily()

# f converts the data: np.asarray or the identity
MODELS = {
    "OLS": lambda f: OLS(f(Y), f(EXOG)).fit(),
    "OLS-HC1": lambda f: OLS(f(Y), f(EXOG)).fit(cov_type="HC1"),
    "OLS-regularized": lambda f: OLS(f(Y), f(EXOG)).fit_regularized(alpha=0.1),
    "WLS": lambda f: WLS(f(Y), f(EXOG), weights=WEIGHTS).fit(),
    "GLS": lambda f: GLS(f(Y), f(EXOG), sigma=WEIGHTS).fit(),
    "GLSAR": lambda f: GLSAR(f(Y), f(EXOG), rho=1).iterative_fit(2),
    "QuantReg": lambda f: QuantReg(f(Y), f(EXOG)).fit(),
    "MixedLM": lambda f: MixedLM(f(Y), f(EXOG), groups=GROUPS).fit(),
    "RecursiveLS": lambda f: RecursiveLS(f(TS), f(TS_EXOG)).fit(),
    "MultivariateLS": lambda f: MultivariateLS(f(X), f(EXOG[["const"]])).fit(),
    "RLM": lambda f: RLM(f(Y), f(EXOG)).fit(),
    "GLM": lambda f: GLM(f(COUNT), f(EXOG), family=POISSON).fit(),
    "GLM-lbfgs": lambda f: GLM(f(COUNT), f(EXOG), family=POISSON).fit(
        method="lbfgs", disp=0
    ),
    "GEE": lambda f: GEE(f(COUNT), f(EXOG), groups=GROUPS, family=POISSON).fit(),
    "OrdinalGEE": lambda f: OrdinalGEE(f(LEVEL), f(X), groups=GROUPS).fit(),
    "NominalGEE": lambda f: NominalGEE(f(LEVEL), f(EXOG), groups=GROUPS).fit(),
    "GLMGam": lambda f: GLMGam(
        f(COUNT),
        f(EXOG[["const", "x2"]]),
        smoother=BSplines(f(X[["x1"]]), df=[5], degree=[3]),
        family=POISSON,
    ).fit(),
    "Logit": lambda f: Logit(f(BINARY), f(EXOG)).fit(disp=0),
    "Logit-l1": lambda f: Logit(f(BINARY), f(EXOG)).fit_regularized(disp=0, alpha=0.01),
    "Probit": lambda f: Probit(f(BINARY), f(EXOG)).fit(disp=0),
    "MNLogit": lambda f: MNLogit(f(LEVEL), f(EXOG)).fit(disp=0),
    "Poisson": lambda f: Poisson(f(COUNT), f(EXOG)).fit(disp=0),
    "NegativeBinomial": lambda f: NegativeBinomial(f(COUNT), f(EXOG)).fit(disp=0),
    "NegativeBinomialP": lambda f: NegativeBinomialP(f(COUNT), f(EXOG)).fit(disp=0),
    "GeneralizedPoisson": lambda f: GeneralizedPoisson(f(COUNT), f(EXOG)).fit(disp=0),
    "ZeroInflatedPoisson": lambda f: ZeroInflatedPoisson(f(COUNT), f(EXOG)).fit(disp=0),
    "TruncatedLFPoisson": lambda f: TruncatedLFPoisson(
        f(COUNT.clip(lower=1)), f(EXOG)
    ).fit(disp=0),
    "HurdleCountModel": lambda f: HurdleCountModel(f(COUNT), f(EXOG)).fit(disp=0),
    "ConditionalLogit": lambda f: ConditionalLogit(f(BINARY), f(X), groups=GROUPS).fit(
        disp=0
    ),
    "ConditionalPoisson": lambda f: ConditionalPoisson(
        f(COUNT), f(X), groups=GROUPS
    ).fit(disp=0),
    "ConditionalMNLogit": lambda f: ConditionalMNLogit(
        f(LEVEL), f(X), groups=GROUPS
    ).fit(start_params=np.zeros(4), disp=0),
    "OrderedModel": lambda f: OrderedModel(f(LEVEL), f(X)).fit(disp=0),
    "BetaModel": lambda f: BetaModel(f(PROPORTION), f(EXOG)).fit(disp=0),
    "PHReg": lambda f: PHReg(f(PROPORTION), f(X)).fit(),
    "AutoReg": lambda f: AutoReg(f(TS), 2).fit(),
    "ARDL": lambda f: ARDL(f(TS), 1, f(TS_EXOG[["z"]]), 1).fit(),
    "UECM": lambda f: UECM(f(TS), 1, f(TS_EXOG[["z"]]), 1).fit(),
    "ARIMA": lambda f: ARIMA(f(TS), order=(1, 0, 1)).fit(),
    "SARIMAX": lambda f: SARIMAX(f(TS), f(TS_EXOG), order=(1, 0, 0)).fit(disp=0),
    "UnobservedComponents": lambda f: UnobservedComponents(f(TS), "llevel").fit(disp=0),
    "VARMAX": lambda f: VARMAX(f(TS_MULTI[["a", "b"]]), order=(1, 0)).fit(
        disp=0, maxiter=5
    ),
    "DynamicFactor": lambda f: DynamicFactor(
        f(TS_MULTI), k_factors=1, factor_order=1
    ).fit(disp=0, maxiter=5),
    "MarkovRegression": lambda f: MarkovRegression(f(REGIMES), 2).fit(disp=0),
    "ExponentialSmoothing": lambda f: ExponentialSmoothing(f(TS), trend="add").fit(),
    "ETSModel": lambda f: ETSModel(f(TS)).fit(disp=0),
    "VAR": lambda f: VAR(f(TS_MULTI)).fit(2),
    "SVAR": lambda f: SVAR(
        f(TS_MULTI[["a", "b"]]), svar_type="A", A=np.array([[1, 0], ["E", 1]])
    ).fit(maxlags=2),
    "VECM": lambda f: VECM(f(TS_MULTI)).fit(),
    "STL": lambda f: STL(f(TS), period=4).fit(),
}

# Records of the optimizers and the arguments they were called with
OPTIMIZER = {"fit_history", "history", "mle_retvals", "mle_settings"}

# Models without inference for params, or without params
NO_INFERENCE = {"OLS-regularized", "ExponentialSmoothing", "VECM", "STL"}
# The confidence intervals have an additional level for the equations
CONF_INT_BY_EQUATION = {"MNLogit", "ConditionalMNLogit", "MultivariateLS"}
# f_test is asymptotic, because the results do not have df_resid
NO_DF_RESID = {"ConditionalLogit", "ConditionalPoisson", "MarkovRegression"}

# Arrays with one row for each observation or parameter that have no labels with
# pandas data. Remove an attribute from this list after adding the labels.
UNLABELLED = {
    "OLS": {"eigenvals"},
    "OLS-HC1": {"eigenvals"},
    "WLS": {"eigenvals"},
    "GLS": {"eigenvals"},
    "GLSAR": {"eigenvals"},
    "QuantReg": {"eigenvals"},
    "RecursiveLS": {"llf_obs", "llf_recursive_obs"},
    "Logit-l1": {"trimmed"},
    "OrderedModel": {"endog", "exog"},
    "BetaModel": {"endog", "exog"},
    "ARIMA": {"llf_obs"},
    "SARIMAX": {"llf_obs"},
    "UnobservedComponents": {"llf_obs"},
    "VARMAX": {"llf_obs"},
    "DynamicFactor": {"llf_obs"},
    "MarkovRegression": {"joint_likelihoods", "joint_loglikelihoods", "llf_obs"},
    "VAR": {"endog", "endog_lagged"},
    "SVAR": {"endog", "endog_lagged"},
}

# These use one row for each observation and level, and always have labels
MULTICATEGORY_GEE = {"OrdinalGEE", "NominalGEE"}


def same(x):
    return x


@cache
def fit(name, convert):
    """The results and their public attributes that are not methods"""
    members = {}
    with warnings.catch_warnings():
        # neither the convergence of the fits nor deprecated attributes matter
        warnings.simplefilter("ignore")
        res = MODELS[name](convert)
        for attr in dir(res):
            if attr.startswith("_"):
                continue
            try:
                value = getattr(res, attr)
            except (AttributeError, NotImplementedError):
                # inherited, but not available for this model
                continue
            if not callable(value):
                members[attr] = value
    return res, members


def numpy_scalars(value, path):
    """Paths of the NumPy scalars and 0-dim arrays, also inside of containers"""
    if isinstance(value, np.generic) or (
        isinstance(value, np.ndarray) and value.ndim == 0
    ):
        return [path]
    if isinstance(value, dict):
        items = value.items()
    elif isinstance(value, (list, tuple)):
        items = enumerate(value)
    else:
        return []
    return [p for key, val in items for p in numpy_scalars(val, f"{path}[{key!r}]")]


def is_pandas(value):
    return isinstance(value, (pd.Series, pd.DataFrame))


def row_counts(members):
    # some models lose the first observations
    nobs = members.get("nobs", NOBS)
    return {NOBS} if isinstance(nobs, tuple) else {NOBS, nobs}


@pytest.mark.parametrize("convert", [np.asarray, same], ids=["numpy", "pandas"])
@pytest.mark.parametrize("name", MODELS)
def test_python_scalars(name, convert):
    _, members = fit(name, convert)
    found = []
    for attr, value in members.items():
        if attr not in OPTIMIZER:
            found += numpy_scalars(value, attr)
    assert_equal(found, [])


@pytest.mark.parametrize("convert", [np.asarray, same], ids=["numpy", "pandas"])
@pytest.mark.parametrize("name", MODELS)
def test_parameter_inference(name, convert):
    res, members = fit(name, convert)
    assert ("bse" in members) == (name not in NO_INFERENCE)
    if name in NO_INFERENCE:
        return
    params = members["params"]

    def check(value, shape):
        assert type(value) is (pd.DataFrame if is_pandas(params) else np.ndarray)
        assert_equal(value.shape, shape)
        if is_pandas(params) and params.ndim == 1:
            assert_index_equal(value.index, params.index)

    for attr in ("bse", "tvalues", "pvalues"):
        value = members[attr]
        assert type(value) is type(params)
        assert_equal(value.shape, params.shape)
        if is_pandas(params):
            for axis, axis_params in zip(value.axes, params.axes, strict=True):
                assert_index_equal(axis, axis_params)
    if hasattr(res, "conf_int") and name not in CONF_INT_BY_EQUATION:
        check(res.conf_int(), (*params.shape, 2))
    if params.ndim == 1:
        check(res.cov_params(), (params.size, params.size))


@pytest.mark.parametrize("convert", [np.asarray, same], ids=["numpy", "pandas"])
@pytest.mark.parametrize("name", MODELS)
def test_hypothesis_tests(name, convert):
    res, members = fit(name, convert)
    if not hasattr(res, "t_test") or np.ndim(members["params"]) != 1:
        pytest.skip("no t_test for a vector of parameters")
    assert hasattr(res, "df_resid") == (name not in NO_DF_RESID)
    k_params = len(members["params"])
    # the t_test of MixedLM is for the fixed effects
    k_effects = len(members.get("fe_params", members["params"]))
    for j in (1, 2):
        joint = res.wald_test(np.eye(j, k_params), scalar=True)
        assert type(joint.statistic) is float
        assert type(joint.pvalue) is float
        f_test = res.f_test(np.eye(j, k_params))
        assert type(f_test.pvalue) is float
        assert np.isfinite(f_test.pvalue)
        if name in NO_DF_RESID:
            chi2_test = res.wald_test(np.eye(j, k_params), use_f=False, scalar=True)
            assert_allclose(f_test.pvalue, chi2_test.pvalue, rtol=1e-10)
            assert_allclose(f_test.statistic * j, chi2_test.statistic, rtol=1e-10)
        test = res.t_test(np.eye(j, k_effects), future_shape=True)
        for attr in ("effect", "sd", "statistic", "tvalue", "pvalue"):
            assert_equal(np.shape(getattr(test, attr)), (j,), err_msg=attr)
        assert_equal(test.conf_int().shape, (j, 2))
    # the shapes of 0.15 are the default for one statistic, with a warning
    with pytest.warns(FutureWarning, match="t_test with a single"):
        test = res.t_test(np.eye(1, k_effects))
    for attr in ("sd", "statistic", "tvalue"):
        assert_equal(np.shape(getattr(test, attr)), (1, 1), err_msg=attr)
    assert_equal(np.shape(test.pvalue), ())
    assert_equal(test.conf_int().shape, (1, 2))
    with pytest.warns(FutureWarning, match="wald_test with scalar=False"):
        joint = res.wald_test(np.eye(2, k_params), scalar=False)
    assert_equal(np.shape(joint.statistic), (1, 1))
    assert_equal(np.shape(joint.pvalue), ())
    joint = res.wald_test(np.eye(2, k_params), scalar=False, future_shape=True)
    assert_equal(np.shape(joint.statistic), (1,))
    assert_equal(np.shape(joint.pvalue), (1,))


@pytest.mark.parametrize("name", MODELS)
def test_pandas_labels(name):
    _, members = fit(name, same)
    rows = row_counts(members)
    params = members.get("params")
    k_params = len(params) if hasattr(params, "shape") else None
    by_param = [np.shape(params), (k_params, k_params)]
    unlabelled = set()
    for attr, value in members.items():
        if type(value) is np.ndarray and value.ndim in (1, 2):
            if value.shape[0] in rows or value.shape in by_param:
                unlabelled.add(attr)
        elif is_pandas(value) and len(value) in rows:
            if name not in MULTICATEGORY_GEE:
                dates = isinstance(value.index, pd.PeriodIndex)
                expected = (DATES if dates else INDEX)[-len(value) :]
                assert_index_equal(value.index, expected, check_names=False)
        elif is_pandas(value) and is_pandas(params) and len(value) == k_params:
            assert_index_equal(value.index, params.index, check_names=False)
    assert_equal(unlabelled, UNLABELLED.get(name, set()))


@pytest.mark.parametrize("name", MODELS)
def test_numpy_data(name):
    _, members = fit(name, np.asarray)
    _, members_pd = fit(name, same)
    assert_equal(set(members), set(members_pd))
    labelled = {attr for attr, value in members.items() if is_pandas(value)}
    if name in MULTICATEGORY_GEE:
        assert "params" in labelled
    elif name == "ExponentialSmoothing":
        # a table of the parameters
        assert_equal(labelled, {"params_formatted"})
    else:
        assert_equal(labelled, set())
    for attr, value in members.items():
        if isinstance(value, np.ndarray) or is_pandas(value):
            assert_equal(value.shape, np.shape(members_pd[attr]), err_msg=attr)
