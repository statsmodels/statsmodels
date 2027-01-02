"""
Tests that models give the same results for integer, boolean and pandas
nullable inputs as for the same values stored as float.
"""

import numpy as np
from numpy.testing import assert_allclose
import pandas as pd
import pytest

from statsmodels.discrete.discrete_model import Logit, NegativeBinomial, Poisson
from statsmodels.genmod import families
from statsmodels.genmod.bayes_mixed_glm import BinomialBayesMixedGLM
from statsmodels.genmod.cov_struct import Unstructured
from statsmodels.genmod.generalized_estimating_equations import GEE
from statsmodels.genmod.generalized_linear_model import GLM
from statsmodels.regression.linear_model import OLS, WLS
from statsmodels.regression.mixed_linear_model import MixedLM
from statsmodels.regression.quantile_regression import QuantReg
from statsmodels.robust.robust_linear_model import RLM
from statsmodels.tools.sm_exceptions import MissingDataError
from statsmodels.tsa.ar_model import AutoReg
from statsmodels.tsa.arima.model import ARIMA

NOBS = 100
GROUPS = np.repeat(np.arange(20), 5)
MISSING = [3, 40]
# the estimates are equal up to the rounding of the linear algebra
TOL = {"rtol": 1e-6, "atol": 1e-8}


def _data():
    rng = np.random.default_rng(10477)
    x = rng.integers(0, 10, size=(NOBS, 2))
    exog = np.column_stack([np.ones(NOBS, dtype=int), x])
    group_effect = rng.integers(-3, 4, 20)[GROUPS]
    # overdispersed counts so that alpha of NegativeBinomial is identified
    mu = np.exp(0.5 + 0.1 * x[:, 0])
    endog = {
        "continuous": 3 * x[:, 0]
        - 2 * x[:, 1]
        + group_effect
        + rng.integers(-5, 6, NOBS),
        "count": rng.negative_binomial(2, 2 / (2 + mu)),
        "binary": (rng.random(NOBS) < 0.4).astype(int),
    }
    return endog, exog


ENDOG, EXOG = _data()

MODELS = {
    "OLS": ("continuous", lambda y, x, **kw: OLS(y, x, **kw).fit()),
    "WLS": (
        "continuous",
        lambda y, x, **kw: WLS(y, x, weights=np.arange(1.0, NOBS + 1), **kw).fit(),
    ),
    "QuantReg": (
        "continuous",
        lambda y, x, **kw: QuantReg(y, x, **kw).fit(bandwidth_scale="resid"),
    ),
    "RLM": ("continuous", lambda y, x, **kw: RLM(y, x, **kw).fit()),
    "GLM-Gaussian": ("continuous", lambda y, x, **kw: GLM(y, x, **kw).fit()),
    "GLM-Poisson": (
        "count",
        lambda y, x, **kw: GLM(y, x, family=families.Poisson(), **kw).fit(),
    ),
    "GLM-Binomial": (
        "binary",
        lambda y, x, **kw: GLM(y, x, family=families.Binomial(), **kw).fit(),
    ),
    "Logit": ("binary", lambda y, x, **kw: Logit(y, x, **kw).fit(disp=0)),
    "Poisson": ("count", lambda y, x, **kw: Poisson(y, x, **kw).fit(disp=0)),
    "NegativeBinomial": (
        "count",
        lambda y, x, **kw: NegativeBinomial(y, x, **kw).fit(disp=0),
    ),
    "MixedLM": (
        "continuous",
        lambda y, x, **kw: MixedLM(y, x, groups=GROUPS, **kw).fit(),
    ),
    "GEE": ("continuous", lambda y, x, **kw: GEE(y, x, groups=GROUPS, **kw).fit()),
}


def _convert(values, dtype):
    if dtype in ("int64", "int32"):
        return np.asarray(values).astype(dtype)
    if np.ndim(values) == 1:
        return pd.Series(values, dtype=dtype)
    return pd.DataFrame(values).astype(dtype)


@pytest.mark.parametrize(
    "dtype", ["int64", "int32", "Int64"]
)
@pytest.mark.parametrize("model", list(MODELS))
def test_integer_inputs(model, dtype):
    kind, fit = MODELS[model]
    endog = ENDOG[kind]
    expected = fit(endog.astype(float), EXOG.astype(float))
    res = fit(_convert(endog, dtype), _convert(EXOG, dtype))
    assert_allclose(np.asarray(res.params), np.asarray(expected.params), **TOL)


@pytest.mark.parametrize("model", list(MODELS))
def test_bool_dummy_exog(model):
    kind, fit = MODELS[model]
    endog = ENDOG[kind].astype(float)
    exog = pd.DataFrame(
        {"const": 1.0, "x0": EXOG[:, 1].astype(float), "d": EXOG[:, 2] > 4}
    )
    expected = fit(endog, exog.astype(float))
    res = fit(endog, exog)
    assert_allclose(np.asarray(res.params), np.asarray(expected.params), **TOL)


@pytest.mark.parametrize("dtype", ["Int64", "Float64"])
@pytest.mark.parametrize("model", list(MODELS))
def test_nullable_with_missing(model, dtype):
    # pd.NA in nullable inputs is dropped in the same way as nan in floats
    kind, fit = MODELS[model]
    endog = ENDOG[kind].astype(float)
    endog[MISSING] = np.nan
    expected = fit(endog, EXOG.astype(float), missing="drop")
    endog_na = pd.Series(ENDOG[kind], dtype=dtype)
    endog_na[MISSING] = pd.NA
    res = fit(endog_na, _convert(EXOG, dtype), missing="drop")
    assert res.nobs == NOBS - len(MISSING)
    assert_allclose(np.asarray(res.params), np.asarray(expected.params), **TOL)


@pytest.mark.parametrize("dtype", [bool, "boolean"])
@pytest.mark.parametrize("model", ["GLM-Binomial", "Logit"])
def test_boolean_endog(model, dtype):
    _, fit = MODELS[model]
    endog = ENDOG["binary"]
    expected = fit(endog.astype(float), EXOG.astype(float))
    res = fit(pd.Series(endog.astype(bool), dtype=dtype), EXOG)
    assert_allclose(np.asarray(res.params), np.asarray(expected.params), **TOL)


TS_MODELS = {
    "AutoReg": lambda y: AutoReg(y, 2).fit(),
    "ARIMA": lambda y: ARIMA(y, order=(1, 0, 0), trend="c").fit(),
}


@pytest.mark.parametrize(
    "dtype", ["int64", "int32", "Int64"]
)
@pytest.mark.parametrize("model", list(TS_MODELS))
def test_integer_time_series(model, dtype):
    rng = np.random.default_rng(5445)
    endog = np.cumsum(rng.integers(-3, 4, NOBS)) + 50
    fit = TS_MODELS[model]
    expected = fit(endog.astype(float))
    res = fit(_convert(endog, dtype))
    assert_allclose(np.asarray(res.params), np.asarray(expected.params), **TOL)


# ---------------------------------------------------------------------------
# Float64 extension dtypes and DataFrames with pd.NA, issue #12267.
# Each case must match the same data as plain float64.


def _poisson_with_exog_frame():
    from statsmodels.tools.tools import add_constant

    rng = np.random.default_rng(0)
    exog = add_constant(
        pd.DataFrame(rng.standard_normal((100, 2)), columns=["a", "b"])
    )
    endog = pd.Series(rng.poisson(3, 100))
    return exog, endog


def test_predict_float64_exog():
    # repro from #12267
    from statsmodels.discrete.discrete_model import Poisson

    exog, endog = _poisson_with_exog_frame()
    fitted = Poisson(endog, exog).fit(disp=0)
    control = fitted.predict(exog)
    result = fitted.predict(exog.astype("Float64"))
    assert_allclose(result, control, **TOL)


def test_predict_float64_exog_with_na():
    from statsmodels.discrete.discrete_model import Poisson

    exog, endog = _poisson_with_exog_frame()
    fitted = Poisson(endog, exog).fit(disp=0)

    case = exog.astype("Float64")
    case.iloc[5, 1] = pd.NA
    control = exog.to_numpy(dtype=np.float64)
    control[5, 1] = np.nan

    result = fitted.predict(case)
    assert_allclose(result, fitted.predict(control), **TOL)
    assert np.isnan(result[5])


def test_var_float64_endog():
    from statsmodels.tsa.api import VAR

    rng = np.random.default_rng(7)
    z = pd.DataFrame(10 * rng.standard_normal((80, 2)), columns=["a", "b"]).round()
    control = VAR(z).fit(1).params
    result = VAR(z.astype("Float64")).fit(1).params
    assert_allclose(result, control, **TOL)


def test_var_float64_endog_with_na():
    from statsmodels.tsa.api import VAR

    rng = np.random.default_rng(8)
    z = pd.DataFrame(10 * rng.standard_normal((80, 2)), columns=["a", "b"]).round()
    case = z.astype("Float64")
    case.iloc[3, 0] = pd.NA
    control = z.to_numpy(dtype=np.float64, copy=True)
    control[3, 0] = np.nan
    # nan endog is not estimable, and VAR says so the same way for the
    # extension dtype with NA as for plain float64 with nan. The exception
    # type is not asserted: AGENTS.md asks not to rely on LinAlgError, which
    # Pyodide need not raise for a singular system.
    def fit_error(endog):
        try:
            VAR(endog).fit(1)
        except Exception as exc:
            return type(exc)
        return None

    assert fit_error(case) is fit_error(control)


def test_multivariate_ls_float64_endog():
    from statsmodels.multivariate.multivariate_ols import MultivariateLS
    from statsmodels.tools.tools import add_constant

    rng = np.random.default_rng(9)
    endog = pd.DataFrame(rng.standard_normal((60, 2)), columns=["y1", "y2"])
    exog = add_constant(rng.standard_normal((60, 1)))
    # use_endog_names is passed to avoid the FutureWarning of its default
    control = MultivariateLS(endog.to_numpy(), exog).fit(use_endog_names=False)
    result = MultivariateLS(endog.astype("Float64"), exog).fit(use_endog_names=False)
    assert_allclose(result.params, control.params, **TOL)


def test_sarimax_float64_exog():
    from statsmodels.tsa.statespace.sarimax import SARIMAX

    rng = np.random.default_rng(10)
    endog = rng.standard_normal(60)
    exog = pd.DataFrame(rng.standard_normal((60, 1)), columns=["x"])
    control = SARIMAX(endog, exog=exog.to_numpy()).fit(disp=0, maxiter=10)
    result = SARIMAX(endog, exog=exog.astype("Float64")).fit(disp=0, maxiter=10)
    assert_allclose(result.params, control.params, **TOL)


def test_array_like_float64_frame_with_na():
    from statsmodels.tools._validation.validation import array_like

    frame = pd.DataFrame(
        {
            "a": pd.array([1.0, None, 3.0], dtype="Float64"),
            "b": pd.array([4.0, 5.0, 6.0], dtype="Float64"),
        }
    )
    arr = array_like(frame, "frame", ndim=2)
    assert arr.dtype == np.float64
    expected = np.array([[1, 4], [np.nan, 5], [3, 6]], dtype=float)
    np.testing.assert_allclose(arr, expected)
    assert arr.flags.writeable


def test_to_float_float64_columns():
    from statsmodels.tools._validation.validation import _to_float

    frame = pd.DataFrame(
        {
            "a": pd.array([1.0, None], dtype="Float64"),
            "b": pd.array([1, 2], dtype="Int64"),
        }
    )
    fixed = _to_float(frame)
    assert isinstance(fixed.dtypes.iloc[0], np.dtype)
    assert fixed.dtypes.iloc[0] == np.float64
    assert fixed.dtypes.iloc[1] == np.float64
    assert np.isnan(fixed["a"].iloc[1])
    untouched = pd.DataFrame({"a": [1.0, 2.0]})
    assert _to_float(untouched) is untouched


def test_pinv_fullrank_float64_frame():
    from statsmodels.tools.tools import fullrank, pinv_extended

    rng = np.random.default_rng(11)
    x = pd.DataFrame(rng.standard_normal((20, 5)), columns=list("abcde"))
    x64 = x.astype("Float64")
    cinv, s = pinv_extended(x)
    kinv, s64 = pinv_extended(x64)
    assert_allclose(s, s64, **TOL)
    assert_allclose(cinv, kinv, **TOL)
    assert_allclose(fullrank(x64), fullrank(x), **TOL)


def test_covm_float64_frame():
    from statsmodels.robust.covariance import CovM

    rng = np.random.default_rng(12)
    data = pd.DataFrame(rng.standard_normal((100, 3)), columns=list("abc"))
    control = CovM(data.to_numpy()).fit()
    result = CovM(data.astype("Float64")).fit()
    assert_allclose(result.cov, control.cov, **TOL)


def test_covdetmcd_float64_frame():
    from statsmodels.robust.covariance import CovDetMCD

    rng = np.random.default_rng(18)
    data = pd.DataFrame(rng.standard_normal((100, 3)), columns=list("abc"))
    control = CovDetMCD(data.to_numpy()).fit(None)
    result = CovDetMCD(data.astype("Float64")).fit(None)
    assert_allclose(result.cov, control.cov, **TOL)


def test_covdets_float64_frame():
    from statsmodels.robust.covariance import CovDetS

    rng = np.random.default_rng(19)
    data = pd.DataFrame(rng.standard_normal((100, 3)), columns=list("abc"))
    control = CovDetS(data.to_numpy()).fit()
    result = CovDetS(data.astype("Float64")).fit()
    assert_allclose(result.cov, control.cov, **TOL)


def test_covdetmm_float64_frame():
    from statsmodels.robust.covariance import CovDetMM

    rng = np.random.default_rng(20)
    data = pd.DataFrame(rng.standard_normal((100, 3)), columns=list("abc"))
    control = CovDetMM(data.to_numpy()).fit()
    result = CovDetMM(data.astype("Float64")).fit()
    assert_allclose(result.cov, control.cov, **TOL)


def test_huber_float64_frame_and_series():
    from statsmodels.robust.scale import huber

    rng = np.random.default_rng(13)
    frame = pd.DataFrame(rng.standard_normal((100, 1)), columns=["x"])
    loc_c, scale_c = huber(frame.to_numpy())
    loc, scale = huber(frame.astype("Float64"))
    assert_allclose(loc, loc_c, **TOL)
    assert_allclose(scale, scale_c, **TOL)


def test_descstatmv_float64_frame():
    from statsmodels.emplike.descriptive import DescStatMV

    rng = np.random.default_rng(14)
    data = pd.DataFrame(rng.standard_normal((100, 2)), columns=["a", "b"])
    control = DescStatMV(data.to_numpy())
    case = DescStatMV(data.astype("Float64"))

    # mv_test_mean drives endog through the likelihood machinery.
    mu = np.zeros(2)
    stat_c, pval_c = control.mv_test_mean(mu, result_object=False)
    stat, pval = case.mv_test_mean(mu, result_object=False)
    assert_allclose(stat, stat_c, **TOL)
    assert_allclose(pval, pval_c, **TOL)


def test_miso_lfilter_float64_frame():
    from statsmodels.tsa.filters.filtertools import miso_lfilter

    rng = np.random.default_rng(15)
    x = pd.DataFrame(rng.standard_normal((50, 2)), columns=["a", "b"])
    ar = np.array([1.0, -0.4])
    ma = np.array([[0.5, 0.6], [0.25, 0.1]])
    control = miso_lfilter(ar, ma, x.to_numpy())
    result = miso_lfilter(ar, ma, x.astype("Float64"))
    assert_allclose(result, control, **TOL)


@pytest.mark.thread_unsafe(reason="Uses matplotlib")
@pytest.mark.matplotlib
def test_corr_nearest_and_plot_float64_frame(close_figures):
    from statsmodels.graphics.correlation import plot_corr
    from statsmodels.stats.correlation_tools import corr_nearest

    rng = np.random.default_rng(16)
    data = rng.standard_normal((30, 4))
    corr = np.corrcoef(data)
    corr_frame = pd.DataFrame(corr)
    control = corr_nearest(corr)
    result = corr_nearest(corr_frame.astype("Float64"))
    assert_allclose(result, control, **TOL)

    plot_corr(corr_frame.astype("Float64"))


@pytest.mark.thread_unsafe(reason="Uses matplotlib")
@pytest.mark.matplotlib
def test_fboxplot_float64_frame(close_figures):
    from statsmodels.graphics.functional import fboxplot

    rng = np.random.default_rng(21)
    data = pd.DataFrame(rng.standard_normal((20, 12)))
    control = fboxplot(data.to_numpy(), factor=1.5)
    result = fboxplot(data.astype("Float64"), factor=1.5)
    assert_allclose(result[1], control[1], **TOL)
    assert_allclose(result[2], control[2])
    assert_allclose(result[3], control[3])


def test_survfunc_right_float64_exog():
    from statsmodels.duration.survfunc import SurvfuncRight

    rng = np.random.default_rng(17)
    time = rng.uniform(0, 10, 50)
    status = rng.integers(0, 2, 50)
    exog = pd.DataFrame(rng.standard_normal((50, 1)), columns=["x"])
    control = SurvfuncRight(time, status, exog=exog.to_numpy())
    case = SurvfuncRight(time, status, exog=exog.astype("Float64"))
    assert_allclose(case.surv_prob, control.surv_prob, **TOL)


@pytest.mark.parametrize("missing", ["none", "raise", "drop"])
def test_model_exog_frame_with_na(nullable_dtype, missing):
    # NA in a nullable exog frame is handled like NaN in float64, issue #12267
    rng = np.random.default_rng(12267)
    exog = pd.DataFrame(
        rng.integers(0, 10, size=(50, 2)).astype(float), columns=["a", "b"]
    )
    endog = pd.Series(rng.integers(0, 10, size=50).astype(float))
    exog.iloc[[3, 17], 0] = np.nan
    if missing == "drop":
        expected = OLS(endog, exog, missing=missing).fit().params
        res = OLS(endog, exog.astype(nullable_dtype), missing=missing).fit()
        assert_allclose(res.params, expected, rtol=1e-12)
    else:
        with pytest.raises(MissingDataError):
            OLS(endog, exog, missing=missing)
        with pytest.raises(MissingDataError):
            OLS(endog, exog.astype(nullable_dtype), missing=missing)


@pytest.mark.parametrize("dtype", ["Int64", "UInt8", "int64[pyarrow]"])
def test_integer_labels_nullable_dtype(dtype):
    # labels that must be integer, such as the time of GEE and the variance
    # component index of the Bayes mixed GLMs, accept nullable integer data
    if "pyarrow" in dtype:
        pytest.importorskip("pyarrow")
    rng = np.random.default_rng(12267)
    nobs = 60
    groups = np.repeat(np.arange(15), 4)
    time = np.tile(np.arange(4), 15)
    exog = np.column_stack([np.ones(nobs), rng.standard_normal(nobs)])
    endog = exog[:, 1] + rng.standard_normal(nobs)
    expected = GEE(endog, exog, groups, time=time, cov_struct=Unstructured()).fit()
    res = GEE(
        endog,
        exog,
        groups,
        time=pd.Series(time, dtype=dtype),
        cov_struct=Unstructured(),
    ).fit()
    assert_allclose(res.params, expected.params, rtol=1e-12)
    assert_allclose(res.bse, expected.bse, rtol=1e-12)

    ident = np.zeros(15, dtype=np.int64)
    model = BinomialBayesMixedGLM(
        (endog > 0).astype(float),
        exog,
        np.eye(15)[groups],
        pd.Series(ident, dtype=dtype),
    )
    np.testing.assert_equal(model.ident, ident)
