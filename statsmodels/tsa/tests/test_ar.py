"""
Test AR Model
"""

from __future__ import annotations

import datetime as dt
from itertools import product
import json
from pathlib import Path
from typing import NamedTuple
import warnings

import numpy as np
from numpy.testing import assert_allclose, assert_almost_equal
import pandas as pd
from pandas import Index, Series, date_range, period_range
from pandas.testing import assert_series_equal
import pytest
from scipy import stats

from statsmodels import option_context
from statsmodels.datasets import danish_data, macrodata, sunspots
from statsmodels.iolib.summary import Summary
from statsmodels.regression.linear_model import OLS
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.tools.numdiff import approx_fprime
from statsmodels.tools.sm_exceptions import (
    EstimationWarning,
    LabelMatchingWarning,
    SingularMatrixWarning,
    SpecificationWarning,
    ValueWarning,
)
from statsmodels.tools.testing import warns_or_none
from statsmodels.tools.tools import Bunch
from statsmodels.tsa.ar_model import (
    AutoReg,
    AutoRegResultsWrapper,
    InformationCriteria,
    ar_select_order,
)
from statsmodels.tsa.ardl import ARDL, UECM
from statsmodels.tsa.arima_process import arma_generate_sample
from statsmodels.tsa.deterministic import (
    DeterministicProcess,
    Seasonality,
    TimeTrend,
)
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tsa.tests.results import results_ar

DECIMAL_6 = 6
DECIMAL_5 = 5
DECIMAL_4 = 4

SUNSPOTS_DATA = sunspots.load()

DANE_DATA = danish_data.load_pandas().data
RESULTS_PATH = Path(__file__).resolve().parent / "results"
# R 4.6.2, see results/generate_results_autoreg.R
R_AUTOREG = json.loads((RESULTS_PATH / "results_autoreg_r.json").read_text())
R_SPECS = {
    "n": {"lags": 3, "trend": "n"},
    "t": {"lags": 2, "trend": "t"},
    "ctt": {"lags": 2, "trend": "ctt"},
    "full": {
        "lags": [1, 2, 4],
        "trend": "ct",
        "seasonal": True,
        "exog": DANE_DATA[["lry", "ide"]],
    },
}


def gen_ar_data(nobs):
    rs = np.random.RandomState(982739)
    idx = pd.date_range(dt.datetime(1900, 1, 1), freq="ME", periods=nobs)
    return pd.Series(rs.standard_normal(nobs), index=idx), rs


def gen_ols_regressors(ar, seasonal, trend, exog):
    nobs = 500
    y, rs = gen_ar_data(nobs)
    maxlag = ar if isinstance(ar, int) else max(ar)
    reg = []
    if "c" in trend:
        const = pd.Series(np.ones(nobs), index=y.index, name="const")
        reg.append(const)
    if "t" in trend:
        time = np.arange(1, nobs + 1)
        time = pd.Series(time, index=y.index, name="time")
        reg.append(time)
    if isinstance(ar, int) and ar:
        lags = np.arange(1, ar + 1)
    elif ar == 0:
        lags = None
    else:
        lags = ar
    if seasonal:
        seasons = np.zeros((500, 12))
        for i in range(12):
            seasons[i::12, i] = 1
        cols = [f"s.{i}" for i in range(12)]
        seasons = pd.DataFrame(seasons, columns=cols, index=y.index)
        if "c" in trend:
            seasons = seasons.iloc[:, 1:]
        reg.append(seasons)
    if maxlag:
        reg.extend([y.shift(lag) for lag in lags])
    if exog:
        x = rs.standard_normal((nobs, exog))
        cols = [f"x.{i}" for i in range(exog)]
        x = pd.DataFrame(x, columns=cols, index=y.index)
        reg.append(x)
    else:
        x = None
    reg.insert(0, y)
    df = pd.concat(reg, axis=1).dropna()
    endog = df.iloc[:, 0]
    exog = df.iloc[:, 1:]
    return y, x, endog, exog


ar = [0, 3, [1, 3], [3]]
seasonal = [True, False]
trend = ["n", "c", "t", "ct"]
exog = [None, 2]
covs = ["nonrobust", "HC0"]
params = list(product(ar, seasonal, trend, exog, covs))
final = []
for param in params:
    if param[0] != 0 or param[1] or param[2] != "n" or param[3]:
        final.append(param)
params = final
names = ("AR", "Seasonal", "Trend", "Exog", "Cov Type")
ids = [
    ", ".join([n + ": " + str(p) for n, p in zip(names, param, strict=True)])
    for param in params
]


@pytest.fixture(scope="module", params=params, ids=ids)
def ols_autoreg_result(request):
    ar, seasonal, trend, exog, cov_type = request.param
    y, x, endog, exog = gen_ols_regressors(ar, seasonal, trend, exog)
    ar_mod = AutoReg(y, ar, seasonal=seasonal, trend=trend, exog=x)
    ar_res = ar_mod.fit(cov_type=cov_type)
    ols = OLS(endog, exog)
    ols_res = ols.fit(cov_type=cov_type, use_t=False)
    return ar_res, ols_res


attributes = [
    "bse",
    "cov_params",
    "df_model",
    "df_resid",
    "fittedvalues",
    "llf",
    "nobs",
    "params",
    "resid",
    "scale",
    "tvalues",
    "use_t",
    "ssr",
    "ess",
    "uncentered_tss",
    "centered_tss",
    "rsquared",
]


def fix_ols_attribute(val, attrib, res):
    """
    fixes to correct for df adjustment b/t OLS and AutoReg with nonrobust cov
    """
    nparam = res.k_constant + res.df_model
    nobs = nparam + res.df_resid
    df_correction = (nobs - nparam) / nobs
    if attrib == "scale":
        return val * df_correction
    elif attrib == "df_model":
        return val + res.k_constant
    elif res.cov_type != "nonrobust":
        return val
    elif attrib in ("bse", "conf_int"):
        return val * np.sqrt(df_correction)
    elif attrib in ("cov_params", "scale"):
        return val * df_correction
    elif attrib == "f_test":
        return val / df_correction
    elif attrib == "tvalues":
        return val / np.sqrt(df_correction)

    return val


@pytest.mark.parametrize("attribute", attributes)
def test_equiv_ols_autoreg(ols_autoreg_result, attribute):
    a, o = ols_autoreg_result

    assert a.model.k_constant == o.model.k_constant, (
        a.model.k_constant,
        o.model.k_constant,
    )
    ols_a = getattr(o, attribute)
    ar_a = getattr(a, attribute)
    if callable(ols_a):
        ols_a = ols_a()
        ar_a = ar_a()
    ols_a = fix_ols_attribute(ols_a, attribute, o)
    assert_allclose(ols_a, ar_a, atol=1e-12)


def test_conf_int_ols_autoreg(ols_autoreg_result):
    a, o = ols_autoreg_result
    a_ci = a.conf_int()
    o_ci = o.conf_int()
    if o.cov_type == "nonrobust":
        spread = o_ci.T - o.params
        spread = fix_ols_attribute(spread, "conf_int", o)
        o_ci = (spread + o.params).T

    assert_allclose(a_ci, o_ci)


def test_f_test_ols_autoreg(ols_autoreg_result):
    a, o = ols_autoreg_result
    r = np.eye(a.params.shape[0])
    a_f = a.f_test(r).fvalue
    o_f = o.f_test(r).fvalue
    o_f = fix_ols_attribute(o_f, "f_test", o)

    assert_allclose(a_f, o_f)


@pytest.mark.smoke
def test_other_tests_autoreg(ols_autoreg_result):
    a, _ = ols_autoreg_result
    r = np.ones_like(a.params)
    a.t_test(r, future_shape=True)
    r = np.eye(a.params.shape[0])
    a.wald_test(r, scalar=True)


@pytest.mark.parametrize("pandas", [True, False])
@pytest.mark.parametrize("nexog", [0, 2])
def test_summary_after_remove_data(pandas, nexog):
    data = gen_data(250, nexog, pandas)
    # exog = {} if nexog == 0 else {"exog": data.exog}
    mod = AutoReg(data.endog, 0, trend="n", seasonal=pandas, exog=data.exog)
    res = mod.fit()

    assert isinstance(res.summary(), Summary)
    res.remove_data()
    assert isinstance(res.summary(), Summary)


params = product(
    [0, 1, 3, [1, 3]],
    ["n", "c", "t", "ct"],
    [True, False],
    [0, 2],
    [None, 11],
    ["none", "drop"],
    [True, False],
    [None, 12],
)
params = list(params)
params = [
    param for param in params if (param[0] or param[1] != "n" or param[2] or param[3])
]
params = [
    param for param in params if not param[2] or (param[2] and (param[4] or param[6]))
]
param_fmt = """\
lags: {0}, trend: {1}, seasonal: {2}, nexog: {3}, periods: {4}, \
missing: {5}, pandas: {6}, hold_back{7}"""

ids = [param_fmt.format(*param) for param in params]


def gen_data(nobs, nexog, pandas, seed=92874765):
    rs = np.random.RandomState(seed)
    endog = rs.standard_normal(nobs)
    exog = rs.standard_normal((nobs, nexog)) if nexog else None
    if pandas:
        index = pd.date_range(dt.datetime(1999, 12, 31), periods=nobs, freq="ME")
        endog = pd.Series(endog, name="endog", index=index)
        if nexog:
            cols = [f"exog.{i}" for i in range(exog.shape[1])]
            exog = pd.DataFrame(exog, columns=cols, index=index)

    class DataSet(NamedTuple):
        endog: np.ndarray | pd.Series
        exog: np.ndarray | pd.DataFrame

    return DataSet(endog=endog, exog=exog)


@pytest.fixture(scope="module", params=params, ids=ids)
def ar_data(request):
    lags, trend, seasonal = request.param[:3]
    nexog, period, missing, use_pandas, hold_back = request.param[3:]
    data = gen_data(250, nexog, use_pandas)
    return Bunch(
        trend=trend,
        lags=lags,
        seasonal=seasonal,
        period=period,
        endog=data.endog,
        exog=data.exog,
        missing=missing,
        hold_back=hold_back,
    )


@pytest.fixture(scope="module")
def ar2(request):
    gen = np.random.RandomState(20210623)
    e = gen.standard_normal(52)
    y = 10 * np.ones_like(e)
    for i in range(2, y.shape[0]):
        y[i] = 1 + 0.5 * y[i - 1] + 0.4 * y[i - 2] + e[i]
    index = pd.period_range("2000-01-01", periods=e.shape[0] - 2, freq="M")
    return pd.Series(y[2:], index=index)


params = product(
    [0, 3, [1, 3]],
    ["c"],
    [True, False],
    [0],
    [None, 11],
    ["drop"],
    [True, False],
    [None, 12],
)
params = list(params)
params = [
    param for param in params if (param[0] or param[1] != "n" or param[2] or param[3])
]
params = [
    param for param in params if not param[2] or (param[2] and (param[4] or param[6]))
]
param_fmt = """\
lags: {0}, trend: {1}, seasonal: {2}, nexog: {3}, periods: {4}, \
missing: {5}, pandas: {6}, hold_back: {7}"""

ids = [param_fmt.format(*param) for param in params]


# Only test 1/3 to save time
@pytest.fixture(scope="module", params=params[::3], ids=ids[::3])
def plot_data(request):
    lags, trend, seasonal = request.param[:3]
    nexog, period, missing, use_pandas, hold_back = request.param[3:]
    data = gen_data(250, nexog, use_pandas)
    return Bunch(
        trend=trend,
        lags=lags,
        seasonal=seasonal,
        period=period,
        endog=data.endog,
        exog=data.exog,
        missing=missing,
        hold_back=hold_back,
    )


@pytest.mark.thread_unsafe(reason="Uses matplotlib")
@pytest.mark.matplotlib
@pytest.mark.smoke
def test_autoreg_smoke_plots(plot_data, close_figures):
    from matplotlib.figure import Figure

    mod = AutoReg(
        plot_data.endog,
        plot_data.lags,
        trend=plot_data.trend,
        seasonal=plot_data.seasonal,
        exog=plot_data.exog,
        hold_back=plot_data.hold_back,
        period=plot_data.period,
        missing=plot_data.missing,
    )
    res = mod.fit()
    fig = res.plot_diagnostics()
    assert isinstance(fig, Figure)
    if plot_data.exog is None:
        fig = res.plot_predict(end=300)
        assert isinstance(fig, Figure)
        fig = res.plot_predict(end=300, alpha=None, in_sample=False)
        assert isinstance(fig, Figure)
    assert isinstance(res.summary(), Summary)


@pytest.mark.smoke
def test_autoreg_predict_smoke(ar_data):
    mod = AutoReg(
        ar_data.endog,
        ar_data.lags,
        trend=ar_data.trend,
        seasonal=ar_data.seasonal,
        exog=ar_data.exog,
        hold_back=ar_data.hold_back,
        period=ar_data.period,
        missing=ar_data.missing,
    )
    res = mod.fit()
    summary = res.summary()
    assert isinstance(summary, Summary)
    exog_oos = None
    if ar_data.exog is not None:
        exog_oos = np.zeros((1, ar_data.exog.shape[1]))
    mod.predict(res.params, 0, 250, exog_oos=exog_oos)
    if ar_data.lags == 0 and ar_data.exog is None:
        mod.predict(res.params, 0, 350, exog_oos=exog_oos)
    if isinstance(ar_data.endog, pd.Series) and (
        not ar_data.seasonal or ar_data.period is not None
    ):
        ar_data.endog.index = list(range(ar_data.endog.shape[0]))
        if ar_data.exog is not None:
            ar_data.exog.index = list(range(ar_data.endog.shape[0]))
        mod = AutoReg(
            ar_data.endog,
            ar_data.lags,
            trend=ar_data.trend,
            seasonal=ar_data.seasonal,
            exog=ar_data.exog,
            period=ar_data.period,
            missing=ar_data.missing,
        )
        mod.predict(res.params, 0, 250, exog_oos=exog_oos)


@pytest.mark.thread_unsafe(reason="Uses matplotlib")
@pytest.mark.matplotlib
def test_parameterless_autoreg(close_figures):
    data = gen_data(250, 0, False)
    mod = AutoReg(data.endog, 0, trend="n", seasonal=False, exog=None)
    res = mod.fit()
    for attr in dir(res):
        if attr.startswith("_"):
            continue

        # TODO
        if attr in (
            "predict",
            "f_test",
            "t_test",
            "initialize",
            "load",
            "remove_data",
            "save",
            "t_test",
            "t_test_pairwise",
            "wald_test",
            "wald_test_terms",
            "apply",
            "append",
        ):
            continue
        value = getattr(res, attr)
        if callable(value):
            if attr == "test_serial_correlation":
                # The default model_df will change
                with pytest.warns(FutureWarning, match="default model_df"):
                    value()
            else:
                value()
        else:
            assert isinstance(value, object)


def test_predict_errors():
    data = gen_data(250, 2, True)
    mod = AutoReg(data.endog, 3)
    res = mod.fit()
    with pytest.raises(ValueError, match="exog and exog_oos cannot be used"):
        mod.predict(res.params, exog=data.exog)
    with pytest.raises(ValueError, match="exog and exog_oos cannot be used"):
        mod.predict(res.params, exog_oos=data.exog)
    with pytest.raises(ValueError, match="hold_back must be >= lags"):
        AutoReg(data.endog, 3, hold_back=1)
    with pytest.raises(ValueError, match="freq cannot be inferred"):
        AutoReg(data.endog.values, 3, seasonal=True)

    mod = AutoReg(data.endog, 3, exog=data.exog)
    res = mod.fit()
    with pytest.raises(ValueError, match=r"The shape of exog \(200, 2\)"):
        mod.predict(res.params, exog=data.exog.iloc[:200])
    with pytest.raises(ValueError, match="The number of columns in exog_oos"):
        mod.predict(res.params, exog_oos=data.exog.iloc[:, :1])
    with pytest.raises(ValueError, match="Prediction must have `end` after"):
        mod.predict(res.params, start=200, end=199)
    with pytest.raises(ValueError, match="exog_oos must be provided"):
        mod.predict(res.params, end=250, exog_oos=None)

    mod = AutoReg(data.endog, 0, exog=data.exog)
    res = mod.fit()
    with pytest.raises(ValueError, match="start and end indicate that 10"):
        mod.predict(res.params, end=259, exog_oos=data.exog.iloc[:5])


def test_spec_errors():
    data = gen_data(250, 2, True)
    with pytest.raises(ValueError, match="lags must be a non-negative scalar"):
        AutoReg(data.endog, -1)
    with pytest.raises(ValueError, match="All values in lags must be pos"):
        AutoReg(data.endog, [1, 1, 1])
    with pytest.raises(ValueError, match="All values in lags must be pos"):
        AutoReg(data.endog, [1, -2, 3])


@pytest.mark.smoke
def test_dynamic_forecast_smoke(ar_data):
    mod = AutoReg(
        ar_data.endog,
        ar_data.lags,
        trend=ar_data.trend,
        seasonal=ar_data.seasonal,
        exog=ar_data.exog,
        hold_back=ar_data.hold_back,
        period=ar_data.period,
        missing=ar_data.missing,
    )
    res = mod.fit()
    res.predict(dynamic=True)
    if ar_data.exog is None:
        res.predict(end=260, dynamic=True)


@pytest.mark.smoke
def test_ar_select_order_smoke():
    data = sunspots.load().data["SUNACTIVITY"]
    ar_select_order(data, 4, glob=True, trend="n")
    ar_select_order(data, 4, glob=False, trend="n")
    ar_select_order(data, 4, seasonal=True, period=12)
    ar_select_order(data, 4, seasonal=False)
    ar_select_order(data, 4, glob=True)
    ar_select_order(data, 4, glob=True, seasonal=True, period=12)


def test_ar_select_order_ics_are_information_criteria():
    data = sunspots.load().data["SUNACTIVITY"]
    res = ar_select_order(data, 4)
    assert len(res._ics) > 0
    for _, ic in res._ics:
        assert isinstance(ic, InformationCriteria)
        assert ic[0] == ic.aic
        assert ic[1] == ic.bic
        assert ic[2] == ic.hqic


@pytest.mark.parametrize("glob", [False, True])
@pytest.mark.parametrize(
    "kwargs",
    [
        {"trend": "n"},
        {"trend": "c"},
        {"trend": "t"},
        {"trend": "ct"},
        {"trend": "n", "seasonal": True, "period": 11},
        {"trend": "c", "seasonal": True, "period": 11},
    ],
    ids=["n", "c", "t", "ct", "n-seasonal", "c-seasonal"],
)
def test_ar_select_order_ics_match_autoreg(kwargs, glob):
    # The penalty of the constant was left out of the criteria
    data = sunspots.load().data["SUNACTIVITY"]
    res = ar_select_order(data, 3, glob=glob, **kwargs)
    for ic in ("aic", "bic", "hqic"):
        for lags, value in getattr(res, ic).items():
            lags = list(lags) if lags else 0
            fit = AutoReg(data, lags, hold_back=3, **kwargs).fit()
            assert_allclose(value, getattr(fit, ic), rtol=1e-10)


@pytest.mark.parametrize(
    "trend, lags, expected",
    [
        # R 4.6.2: AIC(m), BIC(m) and AIC(m, k = 2 * log(log(n))) of the lm fit
        # of the selected model on the observations after the first 4
        ("n", (1, 2, 3, 4), [2642.03793414, 2660.63949303, 2649.47816725]),
        ("c", (1, 2), [2588.56216149, 2603.44340860, 2594.51434797]),
        ("ct", (1, 2), [2583.36836668, 2601.96992556, 2590.80859978]),
    ],
)
def test_ar_select_order_ics_r(trend, lags, expected):
    data = sunspots.load().data["SUNACTIVITY"]
    res = ar_select_order(data, 4, trend=trend)
    actual = [res.aic[lags], res.bic[lags], res.hqic[lags]]
    assert_allclose(actual, expected, rtol=1e-10)


def test_predict_ar_constant():
    """
    Test AutoReg fit by OLS with a constant.
    """
    endog = SUNSPOTS_DATA.endog.copy()
    endog.index = list(range(len(endog)))
    res1 = AutoReg(endog, lags=9).fit()
    res2 = results_ar.ARResultsOLS(constant=True)

    model = res1.model
    params = res1.params
    assert_almost_equal(
        model.predict(params)[model.hold_back :],
        res2.FVOLSnneg1start0,
        DECIMAL_4,
    )
    assert_almost_equal(
        model.predict(params)[model.hold_back :],
        res2.FVOLSnneg1start9,
        DECIMAL_4,
    )
    assert_almost_equal(
        model.predict(params, start=100),
        res2.FVOLSnneg1start100,
        DECIMAL_4,
    )
    assert_almost_equal(
        model.predict(params, start=9, end=200),
        res2.FVOLSn200start0,
        DECIMAL_4,
    )
    assert_almost_equal(
        model.predict(params)[model.hold_back :],
        res2.FVOLSdefault,
        DECIMAL_4,
    )
    assert_almost_equal(
        model.predict(params, start=200, end=400),
        res2.FVOLSn200start200,
        DECIMAL_4,
    )
    assert_almost_equal(
        model.predict(params, start=308, end=424),
        res2.FVOLSn100start325,
        DECIMAL_4,
    )
    assert_almost_equal(
        model.predict(params, start=9, end=310),
        res2.FVOLSn301start9,
        DECIMAL_4,
    )
    assert_almost_equal(
        model.predict(params, start=308, end=316),
        res2.FVOLSn4start312,
        DECIMAL_4,
    )
    assert_almost_equal(
        model.predict(params, start=308, end=327),
        res2.FVOLSn15start312,
        DECIMAL_4,
    )


def test_predict_ar_no_constant():
    """Test AR fit by OLS without a constant."""
    res1 = AutoReg(np.asarray(SUNSPOTS_DATA.endog), lags=9, trend="n").fit()
    res2 = results_ar.ARResultsOLS(constant=False)
    model = res1.model
    params = res1.params
    assert_almost_equal(
        model.predict(params)[model.hold_back :],
        res2.FVOLSnneg1start0,
        DECIMAL_4,
    )
    assert_almost_equal(
        model.predict(params)[model.hold_back :],
        res2.FVOLSnneg1start9,
        DECIMAL_4,
    )
    assert_almost_equal(
        model.predict(params, start=100),
        res2.FVOLSnneg1start100,
        DECIMAL_4,
    )
    assert_almost_equal(
        model.predict(params, start=9, end=200),
        res2.FVOLSn200start0,
        DECIMAL_4,
    )
    assert_almost_equal(
        model.predict(params)[model.hold_back :],
        res2.FVOLSdefault,
        DECIMAL_4,
    )
    assert_almost_equal(
        model.predict(params, start=200, end=400),
        res2.FVOLSn200start200,
        DECIMAL_4,
    )
    assert_almost_equal(
        model.predict(params, start=308, end=424),
        res2.FVOLSn100start325,
        DECIMAL_4,
    )
    assert_almost_equal(
        model.predict(params, start=9, end=310),
        res2.FVOLSn301start9,
        DECIMAL_4,
    )
    assert_almost_equal(
        model.predict(params, start=308, end=316),
        res2.FVOLSn4start312,
        DECIMAL_4,
    )
    assert_almost_equal(
        model.predict(params, start=308, end=327),
        res2.FVOLSn15start312,
        DECIMAL_4,
    )


@pytest.mark.parametrize("lag", list(np.arange(1, 16 + 1)))
def test_autoreg_info_criterion(lag):
    data = sunspots.load()
    endog = np.asarray(data.endog)
    endog_tmp = endog[16 - lag :]
    r = AutoReg(endog_tmp, lags=lag).fit()
    # See issue #324 for the corrections vs. R
    aic = r.aic
    hqic = r.hqic
    bic = r.bic

    res1 = np.array([aic, hqic, bic, r.fpe])
    res2 = results_ar.ARLagResults("const").ic.T
    comp = res2[lag - 1, :].copy()
    # R reports log(sigma2) + pen * (lag + 1) / nobs: add the constant of the
    # likelihood and the penalty for sigma2
    pen = np.array([2, 2 * np.log(np.log(r.nobs)), np.log(r.nobs)])
    comp[:3] = r.nobs * (comp[:3] + np.log(2 * np.pi) + 1) + pen
    assert_almost_equal(res1, comp, DECIMAL_6)

    r2 = AutoReg(endog, lags=lag, hold_back=16).fit()
    assert_allclose(r.aic, r2.aic)
    assert_allclose(r.bic, r2.bic)
    assert_allclose(r.hqic, r2.hqic)
    assert_allclose(r.fpe, r2.fpe)


def test_autoreg_named_series():
    rs = np.random.RandomState(982738)
    dates = period_range(start="2011-1", periods=72, freq="M")
    y = Series(rs.randn(72), name="foobar", index=dates)
    results = AutoReg(y, lags=2).fit()
    idx = Index(["const", "foobar.L1", "foobar.L2"])
    assert results.params.index.equals(idx)


@pytest.mark.smoke
def test_autoreg_series():
    # GH#773
    dta = macrodata.load_pandas().data["cpi"].diff().dropna()
    dates = period_range(start="1959Q1", periods=len(dta), freq="Q")
    dta.index = dates
    ar = AutoReg(dta, lags=15).fit()
    assert isinstance(ar.bse, pd.Series)


def test_ar_order_select():
    # GH#2118
    rs = np.random.RandomState(12345)
    y = arma_generate_sample([1, -0.75, 0.3], [1], 100, distrvs=rs.standard_normal)
    ts = Series(
        y,
        index=date_range(start=dt.datetime(1990, 1, 1), periods=100, freq="ME"),
    )
    res = ar_select_order(ts, maxlag=12, ic="aic")
    assert tuple(res.ar_lags) == (1, 2)
    assert isinstance(res.aic, dict)
    assert isinstance(res.bic, dict)
    assert isinstance(res.hqic, dict)
    assert isinstance(res.model, AutoReg)
    assert not res.seasonal
    assert res.trend == "c"
    assert res.period is None


def test_ar_select_order_invalid_ic_raises():
    rs = np.random.RandomState(12345)
    y = arma_generate_sample([1, -0.75, 0.3], [1], 100, distrvs=rs.standard_normal)
    with pytest.raises(ValueError, match="ic"):
        ar_select_order(y, maxlag=4, ic="not-a-real-ic")


def test_autoreg_constant_column_trend():
    sample = np.array(
        [
            0.46341460943222046,
            0.46341460943222046,
            0.39024388790130615,
            0.4146341383457184,
            0.4146341383457184,
            0.4146341383457184,
            0.3414634168148041,
            0.4390243887901306,
            0.46341460943222046,
            0.4390243887901306,
        ]
    )

    with pytest.raises(ValueError, match="The model specification cannot"):
        AutoReg(sample, lags=7)
    with pytest.raises(ValueError, match="The model specification cannot"):
        AutoReg(sample, lags=7, trend="n")


@pytest.mark.parametrize("model", [AutoReg, ARDL])
@pytest.mark.parametrize("constant", [True, False])
def test_rsquared_user_deterministic(model, constant):
    # The default trend="c" is not used with deterministic. A constant was
    # assumed anyway, so rsquared used the centered total sum of squares
    rng = np.random.default_rng(0)
    y = pd.Series(5 + rng.standard_normal(60), name="y")
    dp = DeterministicProcess(y.index, order=1, constant=constant)
    res = model(y, 1, deterministic=dp).fit()
    endog = np.asarray(y)[1:]
    center = endog.mean() if constant else 0.0
    tss = np.sum((endog - center) ** 2)
    assert res.model.k_constant == int(constant)
    assert_allclose(res.rsquared, 1 - res.ssr / tss, rtol=1e-12)
    assert_allclose(res.ess, tss - res.ssr, rtol=1e-12)


def test_rsquared_redundant_exog_without_constant():
    # The constant was found by comparing the rank of the regressors with a
    # constant to their number, which is wrong if they are collinear
    rng = np.random.default_rng(0)
    y = 5 + rng.standard_normal(60)
    x = rng.standard_normal(60)
    mod = AutoReg(y, 1, trend="n", exog=np.column_stack([x, x]))
    with pytest.warns(SingularMatrixWarning):
        res = mod.fit()
    regressors = np.column_stack([y[:-1], x[1:], x[1:]])
    assert res.model.k_constant == 0
    with pytest.warns(SingularMatrixWarning):
        expected = OLS(y[1:], regressors).fit().rsquared
    assert_allclose(res.rsquared, expected, rtol=1e-12)


def test_autoreg_summary_corner():
    data = macrodata.load_pandas().data["cpi"].diff().dropna()
    dates = period_range(start="1959Q1", periods=len(data), freq="Q")
    data.index = dates
    res = AutoReg(data, lags=4).fit()
    summ = res.summary().as_text()
    assert "AutoReg(4)" in summ
    assert "cpi.L4" in summ
    assert "03-31-1960" in summ
    res = AutoReg(data, lags=0).fit()
    summ = res.summary().as_text()
    assert "const" in summ
    assert "AutoReg(0)" in summ


@pytest.mark.smoke
def test_autoreg_score():
    data = sunspots.load_pandas()
    ar = AutoReg(np.asarray(data.endog), 3)
    res = ar.fit()
    score = ar.score(res.params)
    assert isinstance(score, np.ndarray)
    assert score.shape == (4,)
    assert ar.information(res.params).shape == (4, 4)
    assert_allclose(-ar.hessian(res.params), ar.information(res.params))


@pytest.mark.parametrize("model", ["AutoReg", "ARDL", "UECM"])
def test_autoreg_score_is_gradient(model):
    data = danish_data.load_pandas().data
    if model == "AutoReg":
        mod = AutoReg(data.lrm, 2, trend="ct")
    elif model == "ARDL":
        mod = ARDL(data.lrm, 2, data[["lry", "ibo"]], 1)
    else:
        mod = UECM(data.lrm, 2, data[["lry", "ibo"]], 1)
    # Away from the estimates, where the score is not zero
    params = 1.05 * np.asarray(mod.fit().params) + 0.001
    expected = approx_fprime(params, mod.loglike, centered=True)
    assert_allclose(mod.score(params), expected, rtol=1e-5)


def test_autoreg_score_r():
    # R 4.6.2: numDeriv::grad of the concentrated log-likelihood
    data = sunspots.load_pandas()
    mod = AutoReg(np.asarray(data.endog), 2)
    score = mod.score([15.0, 1.3, -0.6])
    expected = [-0.017664707663, 30.307131029518, -27.208748531698]
    assert_allclose(score, expected, rtol=1e-7)


def test_autoreg_roots():
    data = sunspots.load_pandas()
    ar = AutoReg(np.asarray(data.endog), lags=1)
    res = ar.fit()
    assert_almost_equal(res.roots, np.array([1.0 / res.params[-1]]))


def test_equiv_dynamic():
    rs = np.random.RandomState(42121221)
    e = rs.standard_normal(1001)
    y = np.empty(1001)
    y[0] = e[0] * np.sqrt(1.0 / (1 - 0.9**2))
    for i in range(1, 1001):
        y[i] = 0.9 * y[i - 1] + e[i]
    mod = AutoReg(y, 1)
    res = mod.fit()
    pred0 = res.predict(500, 800, dynamic=0)
    pred1 = res.predict(500, 800, dynamic=True)
    idx = pd.date_range(dt.datetime(2000, 1, 30), periods=1001, freq="ME")
    y = pd.Series(y, index=idx)
    mod = AutoReg(y, 1)
    res = mod.fit()
    pred2 = res.predict(idx[500], idx[800], dynamic=idx[500])
    pred3 = res.predict(idx[500], idx[800], dynamic=0)
    pred4 = res.predict(idx[500], idx[800], dynamic=True)
    assert_allclose(pred0, pred1)
    assert_allclose(pred0, pred2)
    assert_allclose(pred0, pred3)
    assert_allclose(pred0, pred4)


def test_dynamic_against_sarimax():
    rs = np.random.RandomState(12345678)
    e = rs.standard_normal(1001)
    y = np.empty(1001)
    y[0] = e[0] * np.sqrt(1.0 / (1 - 0.9**2))
    for i in range(1, 1001):
        y[i] = 0.9 * y[i - 1] + e[i]
    smod = SARIMAX(y, order=(1, 0, 0), trend="c")
    from statsmodels.compat.scipy import SP_LT_118

    kwargs = {"iprint": -1} if SP_LT_118 else {}
    sres = smod.fit(disp=False, **kwargs)
    mod = AutoReg(y, 1)
    spred = sres.predict(900, 1100)
    pred = mod.predict(sres.params[:2], 900, 1100)
    assert_allclose(spred, pred)

    spred = sres.predict(900, 1100, dynamic=True)
    pred = mod.predict(sres.params[:2], 900, 1100, dynamic=True)
    assert_allclose(spred, pred)

    spred = sres.predict(900, 1100, dynamic=50)
    pred = mod.predict(sres.params[:2], 900, 1100, dynamic=50)
    assert_allclose(spred, pred)


def test_predict_seasonal():
    rs = np.random.RandomState(12345678)
    e = rs.standard_normal(1001)
    y = np.empty(1001)
    y[0] = e[0] * np.sqrt(1.0 / (1 - 0.9**2))
    effects = 10 * np.cos(np.arange(12) / 11 * 2 * np.pi)
    for i in range(1, 1001):
        y[i] = 10 + 0.9 * y[i - 1] + e[i] + effects[i % 12]
    ys = pd.Series(
        y,
        index=pd.date_range(dt.datetime(1950, 1, 1), periods=1001, freq="ME"),
    )

    mod = AutoReg(ys, 1, seasonal=True)
    res = mod.fit()
    c = res.params.iloc[0]
    seasons = np.zeros(12)
    seasons[1:] = res.params.iloc[1:-1]
    ar = res.params.iloc[-1]
    pred = res.predict(900, 1100, True)
    direct = np.zeros(201)
    direct[0] = y[899] * ar + c + seasons[900 % 12]
    for i in range(1, 201):
        direct[i] = direct[i - 1] * ar + c + seasons[(900 + i) % 12]
    direct = pd.Series(
        direct, index=pd.date_range(ys.index[900], periods=201, freq="ME")
    )
    assert_series_equal(pred, direct)

    pred = res.predict(900, dynamic=False)
    direct = y[899:-1] * ar + c + seasons[np.arange(900, 1001) % 12]
    direct = pd.Series(
        direct, index=pd.date_range(ys.index[900], periods=101, freq="ME")
    )
    assert_series_equal(pred, direct)


def test_predict_exog():
    rs = np.random.RandomState(12345678)
    e = rs.standard_normal(1001)
    y = np.empty(1001)
    x = rs.standard_normal((1001, 2))
    y[:3] = e[:3] * np.sqrt(1.0 / (1 - 0.9**2)) + x[:3].sum(1)
    for i in range(3, 1001):
        y[i] = 10 + 0.9 * y[i - 1] - 0.5 * y[i - 3] + e[i] + x[i].sum()
    ys = pd.Series(
        y,
        index=pd.date_range(dt.datetime(1950, 1, 1), periods=1001, freq="ME"),
    )
    xdf = pd.DataFrame(x, columns=["x0", "x1"], index=ys.index)
    mod = AutoReg(ys, [1, 3], trend="c", exog=xdf)
    res = mod.fit()
    assert "-X" in str(res.summary())

    pred = res.predict(900)
    c = res.params.iloc[0]
    ar = res.params.iloc[1:3]
    ex = np.asarray(res.params.iloc[3:])
    phi_1 = ar.iloc[0]
    phi_2 = ar.iloc[1]
    direct = c + phi_1 * y[899:-1] + phi_2 * y[897:-3]
    direct += ex[0] * x[900:, 0] + ex[1] * x[900:, 1]
    idx = pd.date_range(ys.index[900], periods=101, freq="ME")
    direct = pd.Series(direct, index=idx)
    assert_series_equal(pred, direct)
    exog_oos = rs.standard_normal((100, 2))

    pred = res.predict(900, 1100, dynamic=True, exog_oos=exog_oos)
    direct = np.zeros(201)
    phi_1 = ar.iloc[0]
    phi_2 = ar.iloc[1]
    direct[0] = c + phi_1 * y[899] + phi_2 * y[897] + x[900] @ ex
    direct[1] = c + phi_1 * direct[0] + phi_2 * y[898] + x[901] @ ex
    direct[2] = c + phi_1 * direct[1] + phi_2 * y[899] + x[902] @ ex
    for i in range(3, 201):
        direct[i] = c + phi_1 * direct[i - 1] + phi_2 * direct[i - 3]
        if 900 + i < x.shape[0]:
            direct[i] += x[900 + i] @ ex
        else:
            direct[i] += exog_oos[i - 101] @ ex

    direct = pd.Series(
        direct, index=pd.date_range(ys.index[900], periods=201, freq="ME")
    )
    assert_series_equal(pred, direct)


def test_predict_irregular_ar():
    rs = np.random.RandomState(12345678)
    e = rs.standard_normal(1001)
    y = np.empty(1001)
    y[:3] = e[:3] * np.sqrt(1.0 / (1 - 0.9**2))
    for i in range(3, 1001):
        y[i] = 10 + 0.9 * y[i - 1] - 0.5 * y[i - 3] + e[i]
    ys = pd.Series(
        y, index=pd.date_range(dt.datetime(1950, 1, 1), periods=1001, freq="ME")
    )
    mod = AutoReg(ys, [1, 3], trend="ct")
    res = mod.fit()
    c = res.params.iloc[0]
    t = res.params.iloc[1]
    ar = np.asarray(res.params.iloc[2:])

    pred = res.predict(900, 1100, True)
    direct = np.zeros(201)
    direct[0] = c + t * 901 + ar[0] * y[899] + ar[1] * y[897]
    direct[1] = c + t * 902 + ar[0] * direct[0] + ar[1] * y[898]
    direct[2] = c + t * 903 + ar[0] * direct[1] + ar[1] * y[899]
    for i in range(3, 201):
        direct[i] = c + t * (901 + i) + ar[0] * direct[i - 1] + ar[1] * direct[i - 3]
    direct = pd.Series(
        direct, index=pd.date_range(ys.index[900], periods=201, freq="ME")
    )
    assert_series_equal(pred, direct)

    pred = res.predict(900)
    direct = c + t * np.arange(901, 901 + 101) + ar[0] * y[899:-1] + ar[1] * y[897:-3]
    idx = pd.date_range(ys.index[900], periods=101, freq="ME")
    direct = pd.Series(direct, index=idx)
    assert_series_equal(pred, direct)


@pytest.mark.parametrize("dynamic", [True, False])
def test_forecast_start_end_equiv(dynamic):
    rs = np.random.RandomState(12345678)
    e = rs.standard_normal(1001)
    y = np.empty(1001)
    y[0] = e[0] * np.sqrt(1.0 / (1 - 0.9**2))
    effects = 10 * np.cos(np.arange(12) / 11 * 2 * np.pi)
    for i in range(1, 1001):
        y[i] = 10 + 0.9 * y[i - 1] + e[i] + effects[i % 12]
    ys = pd.Series(
        y, index=pd.date_range(dt.datetime(1950, 1, 1), periods=1001, freq="ME")
    )
    mod = AutoReg(ys, 1, seasonal=True)
    res = mod.fit()
    pred_int = res.predict(1000, 1020, dynamic=dynamic)
    dates = pd.date_range(dt.datetime(1950, 1, 1), periods=1021, freq="ME")
    pred_dates = res.predict(dates[1000], dates[1020], dynamic=dynamic)
    assert_series_equal(pred_int, pred_dates)


@pytest.mark.parametrize("start", [21, 25])
def test_autoreg_start(start):
    rs = np.random.RandomState(982731)
    y_train = pd.Series(rs.normal(size=20))
    m = AutoReg(y_train, lags=2)
    mf = m.fit()
    end = start + 5
    pred = mf.predict(start=start, end=end)
    assert pred.shape[0] == end - start + 1


def test_deterministic():
    rs = np.random.RandomState(982737)
    y = pd.Series(rs.normal(size=200))
    terms = [TimeTrend(constant=True, order=1), Seasonality(12)]
    dp = DeterministicProcess(y.index, additional_terms=terms)
    m = AutoReg(y, trend="n", seasonal=False, lags=2, deterministic=dp)
    res = m.fit()
    m2 = AutoReg(y, trend="ct", seasonal=True, lags=2, period=12)
    res2 = m2.fit()
    assert_almost_equal(np.asarray(res.params), np.asarray(res2.params))
    with pytest.warns(SpecificationWarning, match="When using deterministic, trend"):
        AutoReg(y, trend="ct", seasonal=False, lags=2, deterministic=dp)
    with pytest.raises(TypeError, match="deterministic must be"):
        AutoReg(y, 2, deterministic="ct")


def test_autoreg_predict_forecast_equiv():
    rs = np.random.RandomState(982735)
    e = rs.normal(size=1000)
    nobs = e.shape[0]
    idx = pd.date_range(dt.datetime(2020, 1, 1), freq="D", periods=nobs)
    for i in range(1, nobs):
        e[i] = 0.95 * e[i - 1] + e[i]
    y = pd.Series(e, index=idx)
    m = AutoReg(y, trend="c", lags=1)
    res = m.fit()
    a = res.forecast(12)
    b = res.predict(nobs, nobs + 11)
    c = res.forecast("2022-10-08")
    assert_series_equal(a, b)
    assert_series_equal(a, c)
    sarimax_res = SARIMAX(y, order=(1, 0, 0), trend="c").fit(disp=False)
    d = sarimax_res.forecast(12)
    pd.testing.assert_index_equal(a.index, d.index)


def test_autoreg_forecast_period_index():
    pi = pd.period_range("1990-1-1", periods=524, freq="M")
    rs = np.random.RandomState(0)
    y = rs.standard_normal(500)
    ys = pd.Series(y, index=pi[:500], name="y")
    mod = AutoReg(ys, 3, seasonal=True)
    res = mod.fit()
    fcast = res.forecast(24)
    assert isinstance(fcast.index, pd.PeriodIndex)
    pd.testing.assert_index_equal(fcast.index, pi[-24:])


@pytest.mark.thread_unsafe(reason="Uses matplotlib")
@pytest.mark.matplotlib
def test_autoreg_plot_err(close_figures):
    rs = np.random.RandomState(982734)
    y = rs.standard_normal(100)
    mod = AutoReg(y, lags=[1, 3])
    res = mod.fit()
    with pytest.raises(ValueError):
        res.plot_predict(0, end=50, in_sample=False)


def test_autoreg_resids():
    idx = pd.date_range(dt.datetime(1900, 1, 1), periods=250, freq="ME")
    rs = np.random.RandomState(982733)
    idx_dates = sorted(rs.choice(idx, size=100, replace=False))
    e = rs.standard_normal(250)
    y = np.zeros(250)
    y[:2] = e[:2]
    for i in range(2, 250):
        y[i] = 2 + 1.8 * y[i - 1] - 0.95 * y[i - 2] + e[i]
    ys = pd.Series(y[-100:], index=idx_dates, name="y")
    with pytest.warns(ValueWarning):
        res = AutoReg(ys, lags=2).fit()
    assert np.all(np.isfinite(res.resid))


def test_dynamic_predictions(ar2):
    mod = AutoReg(ar2, 2, trend="c")
    res = mod.fit()

    d25 = res.predict(dynamic=25)
    s10_d15 = res.predict(start=10, dynamic=15)
    sd_index = res.predict(start=ar2.index[10], dynamic=ar2.index[25])
    reference = [np.nan, np.nan]
    p = np.asarray(res.params)
    for i in range(2, ar2.shape[0]):
        lag1 = ar2.iloc[i - 1]
        lag2 = ar2.iloc[i - 2]
        if i > 25:
            lag1 = reference[i - 1]
        if i > 26:
            lag2 = reference[i - 2]
        reference.append(p[0] + p[1] * lag1 + p[2] * lag2)
    expected = pd.Series(reference, index=ar2.index)
    assert_allclose(expected, d25)

    assert_allclose(s10_d15, sd_index)
    assert_allclose(d25[25:], sd_index[15:])

    full = res.predict()
    assert_allclose(d25[:25], full[:25])


def test_dynamic_predictions_oos(ar2):
    mod = AutoReg(ar2, 2, trend="c")
    res = mod.fit()

    d25_end = res.predict(dynamic=25, end=61)
    s10_d15_end = res.predict(start=10, dynamic=15, end=61)
    end = ar2.index[-1] + 12 * (ar2.index[-1] - ar2.index[-2])
    sd_index_end = res.predict(start=ar2.index[10], dynamic=ar2.index[25], end=end)
    assert_allclose(s10_d15_end, sd_index_end)
    assert_allclose(d25_end[25:], sd_index_end[15:])

    reference = [np.nan, np.nan]
    p = np.asarray(res.params)
    for i in range(2, d25_end.shape[0]):
        if i < ar2.shape[0]:
            lag1 = ar2.iloc[i - 1]
            lag2 = ar2.iloc[i - 2]
        if i > 25:
            lag1 = reference[i - 1]
        if i > 26:
            lag2 = reference[i - 2]
        reference.append(p[0] + p[1] * lag1 + p[2] * lag2)
    expected = pd.Series(reference, index=d25_end.index)
    assert_allclose(expected, d25_end)


@pytest.mark.parametrize("index_type", ["numpy", "range", "date", "period"])
@pytest.mark.parametrize("dynamic", [False, True, 1, 4, 10])
@pytest.mark.parametrize("start", [8, 10])
def test_predict_oos_start(index_type, dynamic, start):
    y = np.array([2, 7, 1, 3, -1, 5, 2, 4], dtype=float)
    index = pd.RangeIndex(13)
    if index_type == "date":
        index = pd.date_range("2000-01-01", periods=13, freq="MS")
    elif index_type == "period":
        index = pd.period_range("2000-01", periods=13, freq="M")
    if index_type != "numpy":
        y = pd.Series(y, index=index[:8])
    model = AutoReg(y, 2)
    # y[t] = 1 + 0.5*y[t-1] - 0.25*y[t-2], with final observations 2, 4.
    expected = np.array([2.5, 1.25, 1, 1.1875, 1.34375])
    end = 12
    if index_type in ("date", "period"):
        prediction = model.predict([1, 0.5, -0.25], index[start], index[end], dynamic)
    else:
        prediction = model.predict([1, 0.5, -0.25], start, end, dynamic)
    assert_allclose(prediction, expected[start - 8 :])
    if index_type != "numpy":
        pd.testing.assert_index_equal(prediction.index, index[start : end + 1])
    if index_type in ("date", "period"):
        prediction = model.predict(
            [1, 0.5, -0.25], index[start], index[end], dynamic=index[start + 1]
        )
        assert_allclose(prediction, expected[start - 8 :])
        with pytest.raises(ValueError, match="Dynamic prediction cannot begin prior"):
            model.predict(
                [1, 0.5, -0.25], index[start], index[end], dynamic=index[start - 1]
            )


@pytest.mark.parametrize("dynamic", [3, 4, 8, 20])
def test_predict_dynamic_after_sample(dynamic):
    y = np.array([2, 7, 1, 3, -1, 5, 2, 4], dtype=float)
    model = AutoReg(y, 2)
    prediction = model.predict([1, 0.5, -0.25], 5, 12, dynamic)
    # One-step predictions for 5, 6 and 7 use the observations, and the
    # out-of-sample observations from 8 are forecast whatever the offset is.
    expected = [-0.25, 3.75, 0.75, 2.5, 1.25, 1, 1.1875, 1.34375]
    assert_allclose(prediction, expected)


@pytest.mark.parametrize("trend", ["n", "ct"])
@pytest.mark.parametrize("seasonal", [False, True])
@pytest.mark.parametrize("use_exog", [False, True])
@pytest.mark.parametrize("dynamic", [False, True, 2])
@pytest.mark.parametrize("start", [20, 23])
def test_predict_oos_start_matches_forecast(trend, seasonal, use_exog, dynamic, start):
    y, rs = gen_ar_data(20)
    exog = exog_oos = None
    if use_exog:
        x = rs.standard_normal((28, 2))
        exog, exog_oos = x[:20], x[20:]
    res = AutoReg(y, 2, trend=trend, seasonal=seasonal, period=4, exog=exog).fit()
    forecast = res.forecast(8, exog=exog_oos)
    prediction = res.predict(start, 27, dynamic=dynamic, exog_oos=exog_oos)
    assert_series_equal(prediction, forecast.iloc[start - 20 :])


@pytest.mark.parametrize("start", [8, 10])
def test_get_prediction_oos_start(start):
    y = np.array([2, 7, 1, 3, -1, 5, 2, 4], dtype=float)
    index = pd.date_range("2000-01-01", periods=13, freq="MS")
    res = AutoReg(pd.Series(y, index=index[:8]), 1).fit()
    const, phi = res.params
    prediction = res.get_prediction(start, 12)
    horizons = np.arange(start - 7, 6)
    expected_mean = const * (1 - phi**horizons) / (1 - phi) + phi**horizons * 4
    expected_var = [
        res.sigma2 * sum(phi ** (2 * i) for i in range(h)) for h in horizons
    ]
    assert_allclose(prediction.predicted_mean, expected_mean)
    assert_allclose(prediction.var_pred_mean, expected_var)
    pd.testing.assert_index_equal(prediction.predicted_mean.index, index[start:13])


@pytest.mark.parametrize("model", [AutoReg, ARDL])
@pytest.mark.parametrize(
    "start,end,dynamic,first_recursive",
    [
        (4, 7, True, 4),
        (4, 10, 2, 6),
        (4, 10, "2000-07", 6),
        (0, 8, np.bool_(True), 3),  # predictions start after hold_back
        (4, 10, 0, 4),  # offset zero is distinct from False
        (4, 10, np.bool_(False), 8),
        (4, 10, 12, 8),  # there are no actual observations beyond the sample
        (10, 12, True, 8),
    ],
)
def test_dynamic_prediction_variance(model, start, end, dynamic, first_recursive):
    y = [2.0, 7.0, 1.0, 3.0, -1.0, 5.0, 2.0, 4.0]
    index = pd.date_range("2000-01-01", periods=len(y), freq="MS")
    res = model(pd.Series(y, index=index), 1, hold_back=3).fit()
    pred = res.get_prediction(start, end, dynamic=dynamic)
    phi = res.params.iloc[1]

    # For an AR(1), each recursive step adds a new innovation and carries
    # forward phi times the preceding forecast error.
    variance = res.sigma2
    expected = []
    for t in range(min(start, first_recursive), end + 1):
        if t > first_recursive:
            variance = res.sigma2 + phi**2 * variance
        if t >= start:
            expected.append(variance if t >= 3 else np.nan)
    assert_allclose(pred.var_pred_mean, expected)


@pytest.mark.parametrize("model", [AutoReg, ARDL])
@pytest.mark.parametrize(
    "lags",
    [2, [1, 3], [2]],
    ids=["lags-2", "lags-1-3", "lag-2-only"],
)
@pytest.mark.parametrize(
    "start,end,dynamic,first_recursive",
    [
        (10, 20, True, 10),
        (10, 20, 3, 13),
        (0, 12, True, 4),  # predictions start after hold_back
        (30, 45, True, 30),  # recursive steps cross into the out-of-sample period
        (45, 50, True, 40),  # the window starts after the first recursive step
        (10, 45, False, 40),
    ],
)
def test_dynamic_prediction_variance_ar_polynomial(
    model, lags, start, end, dynamic, first_recursive
):
    nobs, hold_back = 40, 4
    rng = np.random.default_rng(20261128)
    y = arma_generate_sample(
        [1, -0.5, -0.2, 0.3], [1], nobs, distrvs=rng.standard_normal
    )
    index = pd.date_range("2000-01-01", periods=nobs, freq="MS")
    res = model(pd.Series(y, index=index), lags, hold_back=hold_back).fit()
    pred = res.get_prediction(start, end, dynamic=dynamic)

    ar_lags = [1, 2] if lags == 2 else lags
    phi = dict(zip(ar_lags, res.params.iloc[1 : 1 + len(ar_lags)], strict=True))
    # The test is only informative if every AR coefficient is clearly non-zero.
    assert min(abs(value) for value in phi.values()) > 0.1

    # The psi-weights of the AR polynomial: psi_0 = 1 and
    # psi_j = sum_i phi_i psi_{j-i}. Variances accumulate from the first
    # recursive prediction.
    n_steps = end - first_recursive + 1
    psi = [1.0]
    for j in range(1, max(n_steps, 1)):
        psi.append(sum(value * psi[j - lag] for lag, value in phi.items() if j >= lag))
    cumulative = res.sigma2 * np.cumsum(np.square(psi))
    expected = []
    for t in range(start, end + 1):
        if t < hold_back:
            expected.append(np.nan)
        elif t < first_recursive:
            expected.append(res.sigma2)
        else:
            expected.append(cumulative[t - first_recursive])
    assert_allclose(pred.var_pred_mean, expected)


def test_invalid_dynamic(ar2):
    mod = AutoReg(ar2, 2, trend="c")
    res = mod.fit()
    with pytest.raises(ValueError, match="Dynamic prediction cannot"):
        res.predict(dynamic=-1)
    with pytest.raises(ValueError, match="Dynamic prediction cannot"):
        res.predict(start=ar2.index[10], dynamic=ar2.index[5])


def test_exog_prediction(ar2):
    gen = np.random.RandomState(20210623)
    exog = pd.DataFrame(
        gen.standard_normal((ar2.shape[0], 2)),
        columns=["x1", "x2"],
        index=ar2.index,
    )
    mod = AutoReg(ar2, 2, trend="c", exog=exog)
    res = mod.fit()
    pred_base = res.predict()
    pred_repl = res.predict(exog=exog)
    assert_allclose(pred_base, pred_repl)

    dyn_base = res.predict(dynamic=25)
    dyn_repl = res.predict(dynamic=25, exog=exog)
    assert_allclose(dyn_base, dyn_repl)


def test_new_names(ar2):
    new = AutoReg(ar2, 2, trend="ct", seasonal=True)

    assert new.trend == "ct"
    assert new.period == 12

    assert "const" in new.exog_names
    assert "s(2,12)" in new.exog_names


def test_diagnostic_summary_short(ar2):
    res = AutoReg(ar2[:10], 2).fit()
    assert isinstance(res.diagnostic_summary(), Summary)


def test_ar_model_predict(ar2):
    mod = AutoReg(ar2[:10], 2)
    res = mod.fit()
    res_pred = res.predict()
    mod_pred = mod.predict(res.params)
    assert_allclose(res_pred, mod_pred)


def test_autoreg_no_variables(ar2):
    mod = AutoReg(ar2[:10], None, trend="n")
    res = mod.fit()
    summary = res.summary()
    summ_txt = summary.as_text()
    assert "AutoReg(0)" in summ_txt
    assert "No Model Parameters" in summ_txt


def test_removal(ar2):
    from statsmodels.tsa.ar_model import AR, ARResults

    with pytest.raises(NotImplementedError):
        AR(ar2)
    with pytest.raises(NotImplementedError):
        ARResults(ar2)


def test_autoreg_apply(ols_autoreg_result):
    res, _ = ols_autoreg_result
    y = res.model.endog
    n = y.shape[0] // 2
    y = y[:n]
    x = res.model.exog
    if x is not None:
        x = x[:n]
    res_apply = res.apply(endog=y, exog=x)
    assert "using a different" in str(res_apply.summary())
    assert isinstance(res_apply, AutoRegResultsWrapper)
    assert_allclose(res.params, res_apply.params)
    exog_oos = None
    if res.model.exog is not None:
        exog_oos = res.model.exog[-10:]
    fcasts_apply = res_apply.forecast(10, exog=exog_oos)
    assert isinstance(fcasts_apply, np.ndarray)
    assert fcasts_apply.shape == (10,)

    res_refit = res.apply(endog=y, exog=x, refit=True)
    assert not np.allclose(res.params, res_refit.params)
    assert not np.allclose(res.llf, res_refit.llf)
    assert res_apply.fittedvalues.shape == res_refit.fittedvalues.shape
    assert not np.allclose(res_apply.llf, res_refit.llf)
    if res.model.exog is None:
        fcasts_refit = res_refit.forecast(10, exog=exog_oos)
        assert isinstance(fcasts_refit, np.ndarray)
        assert fcasts_refit.shape == (10,)
        assert not np.allclose(fcasts_refit, fcasts_apply)


def test_autoreg_apply_exception():
    rs = np.random.RandomState(982732)
    y = rs.standard_normal(250)
    mod = AutoReg(y, lags=10)
    res = mod.fit()
    with pytest.raises(ValueError, match="An exception occurred"):
        res.apply(y[:5])

    x = rs.standard_normal((y.shape[0], 3))
    res = AutoReg(y, lags=1, exog=x).fit()
    with pytest.raises(ValueError, match="exog must be provided"):
        res.apply(y[50:150])
    x = rs.standard_normal((y.shape[0], 3))
    res = AutoReg(y, lags=1, exog=x).fit()
    with pytest.raises(ValueError, match="The number of exog"):
        res.apply(y[50:150], exog=x[50:150, :2])

    res = AutoReg(y, lags=1).fit()
    with pytest.raises(ValueError, match="exog must be None"):
        res.apply(y[50:150], exog=x[50:150])


@pytest.fixture
def append_data():
    rs = np.random.RandomState(0)
    y = rs.standard_normal(250)
    x = rs.standard_normal((250, 3))
    x_oos = rs.standard_normal((10, 3))
    y_oos = rs.standard_normal(10)
    index = pd.date_range(
        "2020-1-1", periods=y.shape[0] + y_oos.shape[0], freq="ME"
    )
    y = pd.Series(y, index=index[: y.shape[0]], name="y")
    x = pd.DataFrame(
        x,
        index=index[: y.shape[0]],
        columns=[f"x{i}" for i in range(x.shape[1])],
    )
    y_oos = pd.Series(y_oos, index=index[y.shape[0] :], name="y")
    x_oos = pd.DataFrame(x_oos, index=index[y.shape[0] :], columns=x.columns)
    y_both = pd.concat([y, y_oos], axis=0)
    x_both = pd.concat([x, x_oos], axis=0)

    class AppendData(NamedTuple):
        y: pd.Series
        y_oos: pd.Series
        y_both: pd.Series
        x: pd.Series
        x_oos: pd.DataFrame
        x_both: pd.DataFrame

    return AppendData(y, y_oos, y_both, x, x_oos, x_both)


@pytest.mark.parametrize("trend", ["n", "ct"])
@pytest.mark.parametrize("use_pandas", [True, False])
@pytest.mark.parametrize("lags", [0, 1, 3])
@pytest.mark.parametrize("seasonal", [True, False])
def test_autoreg_append(append_data, use_pandas, lags, trend, seasonal):
    period = 12 if not use_pandas else None
    y = append_data.y
    y_oos = append_data.y_oos
    y_both = append_data.y_both
    x = append_data.x
    x_oos = append_data.x_oos
    x_both = append_data.x_both
    if not use_pandas:
        y = np.asarray(y)
        x = np.asarray(x)
        y_oos = np.asarray(y_oos)
        x_oos = np.asarray(x_oos)
        y_both = np.asarray(y_both)
        x_both = np.asarray(x_both)

    res = AutoReg(y, lags=lags, trend=trend, seasonal=seasonal, period=period).fit()
    res_append = res.append(y_oos, refit=True)
    res_direct = AutoReg(
        y_both, lags=lags, trend=trend, seasonal=seasonal, period=period
    ).fit()
    res_exog = AutoReg(
        y, exog=x, lags=lags, trend=trend, seasonal=seasonal, period=period
    ).fit()
    res_exog_append = res_exog.append(y_oos, exog=x_oos, refit=True)
    res_exog_direct = AutoReg(
        y_both,
        exog=x_both,
        lags=lags,
        trend=trend,
        seasonal=seasonal,
        period=period,
    ).fit()

    assert_allclose(res_direct.params, res_append.params)
    assert_allclose(res_exog_direct.params, res_exog_append.params)
    if use_pandas:
        with pytest.raises(TypeError, match="endog must have the same type"):
            res.append(np.asarray(y_oos))
        with pytest.raises(TypeError, match="exog must have the same type"):
            res_exog.append(y_oos, np.asarray(x_oos))
    with pytest.raises(ValueError, match="Original model does"):
        res.append(y_oos, exog=x_oos)
    with pytest.raises(ValueError, match="Original model has exog"):
        res_exog.append(y_oos)


def test_autoreg_append_deterministic(append_data):
    y = append_data.y
    y_oos = append_data.y_oos
    y_both = append_data.y_both
    x = append_data.x
    x_oos = append_data.x_oos
    x_both = append_data.x_both

    terms = [TimeTrend(constant=True, order=1), Seasonality(12)]
    dp = DeterministicProcess(y.index, additional_terms=terms)

    res = AutoReg(y, lags=3, trend="n", deterministic=dp).fit()
    res_append = res.append(y_oos, refit=True)
    res_direct = AutoReg(
        y_both, lags=3, trend="n", deterministic=dp.apply(y_both.index)
    ).fit()
    assert_allclose(res_append.params, res_direct.params)

    res_np = AutoReg(np.asarray(y), lags=3, trend="n", deterministic=dp).fit()
    res_append_np = res_np.append(np.asarray(y_oos))
    assert_allclose(res_np.params, res_append_np.params)

    res = AutoReg(y, exog=x, lags=3, trend="n", deterministic=dp).fit()
    res_append = res.append(y_oos, exog=x_oos, refit=True)
    res_direct = AutoReg(
        y_both,
        exog=x_both,
        lags=3,
        trend="n",
        deterministic=dp.apply(y_both.index),
    ).fit()
    assert_allclose(res_append.params, res_direct.params)


@pytest.mark.parametrize("refit", [True, False])
def test_autoreg_append_1d_exog(append_data, refit):
    # A 1-D ndarray exog is accepted by the model, so append must accept it too
    y = np.asarray(append_data.y)
    y_oos = np.asarray(append_data.y_oos)
    x = np.asarray(append_data.x)[:, 0]
    x_oos = np.asarray(append_data.x_oos)[:, 0]
    res = AutoReg(y, lags=2, exog=x).fit()
    res_append = res.append(y_oos, exog=x_oos, refit=refit)
    res_direct = AutoReg(
        np.concatenate([y, y_oos]), lags=2, exog=np.concatenate([x, x_oos])
    )
    params = res_direct.fit().params if refit else res.params
    assert_allclose(res_append.params, params, rtol=1e-12)
    assert_allclose(
        res_append.fittedvalues, res_direct.predict(params)[2:], rtol=1e-12
    )


def test_no_obs_for_adjustment():
    # Ensure model work when there are insufficient observations to
    # apply a small sample adjustment
    rs = np.random.RandomState(0)
    x = rs.standard_normal(7)
    mod = AutoReg(x, lags=3, trend="c")
    with pytest.warns(EstimationWarning, match="The adjusted number of observations"):
        # The scale divides by the zero residual degrees of freedom
        with warns_or_none(RuntimeWarning, match="divide by zero encountered"):
            mod.fit()


@pytest.mark.parametrize("trend, n_trend, n_seasonal", [("c", 1, 11), ("n", 0, 12)])
def test_autoreg_seasonal_too_few_observations(trend, n_trend, n_seasonal):
    # The error counts the seasonal dummies, one fewer when there is a constant
    y = np.random.default_rng(20261120).standard_normal(12)
    n_reg = n_trend + n_seasonal + 1
    msg = (
        rf"The model contains {n_reg} regressors \({n_trend} trend, "
        rf"{n_seasonal} seasonal, 1 lags\).*only 11 data points"
    )
    with pytest.raises(ValueError, match=msg):
        AutoReg(y, 1, trend=trend, seasonal=True, period=12)


def _arch_lm_by_hand(resid, lag):
    # Engle's LM test: nobs * R2 of resid**2 on a constant and lag lags of it
    e2 = resid**2
    y = e2[lag:]
    x = np.column_stack([np.ones_like(y)] + [e2[lag - j : -j] for j in range(1, lag + 1)])
    beta = np.linalg.lstsq(x, y, rcond=None)[0]
    u = y - x @ beta
    r2 = 1 - (u @ u) / np.sum((y - y.mean()) ** 2)
    return y.shape[0] * r2


@pytest.mark.parametrize("lags", [1, 3])
def test_autoreg_test_heteroskedasticity_lags(lags):
    from scipy import stats

    rng = np.random.default_rng(20261121)
    e = rng.standard_normal(250) * np.sqrt(1 + 0.5 * np.sin(np.arange(250)) ** 2)
    res = AutoReg(e, 2).fit()
    out = res.test_heteroskedasticity(lags=lags)
    resid = np.asarray(res.resid)
    expected = np.array([_arch_lm_by_hand(resid, lag) for lag in range(1, lags + 1)])
    assert_allclose(out["ARCH-LM"], expected, rtol=1e-8)
    assert_allclose(
        out["P-value"], stats.chi2.sf(expected, np.arange(1, lags + 1)), rtol=1e-8
    )
    assert list(out.index) == list(range(1, lags + 1))
    assert list(out["DF"]) == list(range(1, lags + 1))


def _contract_ar_data(n=120):
    rng = np.random.default_rng(20261122)
    e = rng.standard_normal(n)
    y = np.zeros(n)
    for t in range(2, n):
        y[t] = 0.5 * y[t - 1] - 0.2 * y[t - 2] + e[t]
    return 10 + y, rng.standard_normal((n, 2))


def _contract_endog_forms(y):
    from statsmodels.tsa.tests._contract import series_forms

    forms = dict(series_forms(y))
    forms["period"] = Series(y, index=period_range("2000-01", periods=y.shape[0], freq="M"))
    forms["range"] = Series(y, index=pd.RangeIndex(y.shape[0]))
    return forms


@pytest.mark.parametrize(
    "form", ["list", "tuple", "series", "column", "dataframe", "period", "range"]
)
def test_autoreg_endog_input_forms(form):
    # endog is documented as array_like: every form of a 1-D series gives the
    # OLS estimates of the ndarray, and pandas input gives pandas forecasts
    # that continue the index
    y, _ = _contract_ar_data()
    x = np.column_stack([np.ones(118), y[1:-1], y[:-2]])
    expected = np.linalg.lstsq(x, y[2:], rcond=None)[0]
    endog = _contract_endog_forms(y)[form]
    res = AutoReg(endog, 2).fit()
    assert_allclose(np.asarray(res.params), expected, rtol=1e-10)
    fcast = res.forecast(2)
    first = expected[0] + expected[1] * y[-1] + expected[2] * y[-2]
    assert_allclose(np.asarray(fcast)[0], first, rtol=1e-10)
    if isinstance(endog, (pd.Series, pd.DataFrame)):
        index = endog.index
        if isinstance(index, pd.RangeIndex):
            expected_index = [120, 121]
        elif isinstance(index, pd.PeriodIndex):
            expected_index = list(period_range("2010-01", periods=2, freq="M"))
        else:
            expected_index = list(date_range("2010-01-01", periods=2, freq="MS"))
        assert isinstance(fcast, pd.Series)
        assert list(fcast.index) == expected_index
    else:
        assert isinstance(fcast, np.ndarray)


def test_autoreg_endog_integer():
    # Integer endog gives the result of the same values as floats
    y, _ = _contract_ar_data()
    y_int = np.round(4 * y).astype(np.int64)
    res = AutoReg(y_int, 2).fit()
    expected = AutoReg(y_int.astype(float), 2).fit()
    assert_allclose(res.params, expected.params, rtol=1e-12)


@pytest.mark.parametrize("form", ["ndarray", "list", "dataframe", "integer"])
def test_autoreg_exog_input_forms(form):
    # exog is documented as array_like
    y, x = _contract_ar_data()
    if form == "integer":
        x = np.round(4 * x).astype(np.int64)
    exog = {
        "ndarray": x,
        "list": x.tolist(),
        "dataframe": pd.DataFrame(x, columns=["a", "b"]),
        "integer": x,
    }[form]
    res = AutoReg(y, 2, exog=exog).fit()
    reg = np.column_stack([np.ones(118), y[1:-1], y[:-2], x[2:]])
    expected = np.linalg.lstsq(reg, y[2:], rcond=None)[0]
    assert_allclose(np.asarray(res.params), expected, rtol=1e-10)


@pytest.mark.parametrize(
    "lags", [[1, 3], (1, 3), np.array([1, 3]), range(1, 4, 2)], ids=str
)
def test_autoreg_lags_sequence_forms(lags):
    # lags is documented as a sequence of int
    y, _ = _contract_ar_data()
    res = AutoReg(y, lags).fit()
    reg = np.column_stack([np.ones(117), y[2:-1], y[:-3]])
    expected = np.linalg.lstsq(reg, y[3:], rcond=None)[0]
    assert_allclose(np.asarray(res.params), expected, rtol=1e-10)
    assert res.ar_lags == [1, 3]


@pytest.mark.parametrize(
    "lags",
    [np.array(2), np.array(2, dtype=np.int32), np.array(2.0)],
    ids=["0d-int64", "0d-int32", "0d-float"],
)
def test_autoreg_lags_0d_array(lags):
    # A 0-d array is a number of lags, as the number it holds is. It is
    # iterable, so it raised "iteration over a 0-d array"
    y, _ = _contract_ar_data()
    res = AutoReg(y, lags).fit()
    reg = np.column_stack([np.ones(118), y[1:-1], y[:-2]])
    expected = np.linalg.lstsq(reg, y[2:], rcond=None)[0]
    assert_allclose(np.asarray(res.params), expected, rtol=1e-10)
    assert res.ar_lags == [1, 2]


@pytest.mark.parametrize(
    "lags, exception, match",
    [
        (np.array(2.5), TypeError, "lags must be integer_like"),
        (np.array(-1), ValueError, "lags must be a non-negative scalar"),
    ],
    ids=["0d-non-integral", "0d-negative"],
)
def test_autoreg_lags_0d_array_invalid(lags, exception, match):
    # A 0-d array is checked as the number it holds
    y, _ = _contract_ar_data()
    with pytest.raises(exception, match=match):
        AutoReg(y, lags)


@pytest.mark.parametrize(
    "trend, names",
    [
        ("n", ["y.L1"]),
        ("c", ["const", "y.L1"]),
        ("t", ["trend", "y.L1"]),
        ("ct", ["const", "trend", "y.L1"]),
        ("ctt", ["const", "trend", "trend_squared", "y.L1"]),
    ],
)
def test_autoreg_trend_values(trend, names):
    # Each documented trend adds its terms, with the time trend 1, 2, ..., nobs
    y, _ = _contract_ar_data()
    res = AutoReg(y, 1, trend=trend).fit()
    assert res.model.exog_names == names
    t = np.arange(2, 121, dtype=float)
    terms = {"n": [], "c": [1.0], "t": [t], "ct": [1.0, t], "ctt": [1.0, t, t**2]}
    reg = [np.broadcast_to(term, (119,)) for term in terms[trend]]
    reg = np.column_stack(reg + [y[:-1]])
    expected = np.linalg.lstsq(reg, y[1:], rcond=None)[0]
    assert_allclose(np.asarray(res.params), expected, rtol=1e-8)


@pytest.mark.parametrize("func", ["AutoReg", "ar_select_order"])
def test_autoreg_invalid_trend(func):
    y, _ = _contract_ar_data()
    with pytest.raises(ValueError, match="trend must be one of"):
        if func == "AutoReg":
            AutoReg(y, 1, trend="x")
        else:
            ar_select_order(y, 2, trend="x")


def test_autoreg_missing_values():
    # missing="drop" drops the observations with NaNs, "raise" raises
    from statsmodels.tools.sm_exceptions import MissingDataError

    y, _ = _contract_ar_data()
    y_nan = y.copy()
    y_nan[5] = np.nan
    res = AutoReg(y_nan, 1, missing="drop").fit()
    expected = AutoReg(np.delete(y, 5), 1).fit()
    assert_allclose(res.params, expected.params, rtol=1e-12)
    assert res.nobs == 118
    with pytest.raises(MissingDataError):
        AutoReg(y_nan, 1, missing="raise")
    with pytest.raises(ValueError, match="missing must be one of"):
        AutoReg(y_nan, 1, missing="x")


@pytest.mark.parametrize(
    "form", ["list", "tuple", "series", "column", "dataframe", "period", "range"]
)
def test_ar_select_order_endog_input_forms(form):
    # endog is documented as array_like: every form selects the same model
    # with the same criteria
    y, _ = _contract_ar_data()
    expected = ar_select_order(y, 4, ic="aic")
    res = ar_select_order(_contract_endog_forms(y)[form], 4, ic="aic")
    assert res.ar_lags == expected.ar_lags
    assert list(res.aic) == list(expected.aic)
    assert_allclose(list(res.aic.values()), list(expected.aic.values()), rtol=1e-10)


@pytest.mark.parametrize("start", [0, 1, 2, 60, 99, 100, 103])
def test_autoreg_dynamic_predict_start_by_hand(start):
    # Dynamic predictions that start before hold_back, in the sample, at
    # the first out-of-sample observation and after it
    rng = np.random.default_rng(20261131)
    nobs = 100
    e = rng.standard_normal(nobs)
    y = np.zeros(nobs)
    for t in range(2, nobs):
        y[t] = 0.5 + 0.6 * y[t - 1] - 0.3 * y[t - 2] + e[t]
    res = AutoReg(y, 2, trend="c").fit()
    const, phi1, phi2 = res.params
    end = 107
    pred = res.predict(start=start, end=end, dynamic=True)

    # The recursion begins at start, but not before hold_back and not after
    # the first out-of-sample observation; earlier lags are data
    first = min(max(start, 2), nobs)
    path = np.r_[y, np.zeros(end + 1 - nobs)]
    for t in range(first, end + 1):
        path[t] = const + phi1 * path[t - 1] + phi2 * path[t - 2]
    expected = path[start : end + 1].copy()
    expected[: max(2 - start, 0)] = np.nan
    assert_allclose(pred, expected, rtol=1e-10)


RANGE_INDEXES = [pd.RangeIndex(2, 42), pd.RangeIndex(10, 90, 2), pd.RangeIndex(40, 0, -1)]
RANGE_INDEX_IDS = ["start", "step", "decreasing"]


def _range_index_oos(index, nobs, steps):
    # The RangeIndex extended by steps observations
    start = index.start + nobs * index.step
    return pd.RangeIndex(start, start + steps * index.step, index.step)


@pytest.mark.parametrize("index", RANGE_INDEXES, ids=RANGE_INDEX_IDS)
def test_autoreg_range_index_labels(index):
    # The default end was the last label of the index used as a location, so
    # fittedvalues and get_prediction raised, predict() included forecasts
    # (with shifted values) or stopped early, and forecasts were labelled as
    # if the index were 0, 1, ..., nobs - 1
    rng = np.random.default_rng(20261204)
    nobs = 40
    y = rng.standard_normal(nobs).cumsum()
    res = AutoReg(pd.Series(y, index=index), 2, trend="ct").fit()
    # The same model on the default index
    expected = AutoReg(pd.Series(y), 2, trend="ct").fit()
    oos_index = _range_index_oos(index, nobs, 3)

    fitted = res.fittedvalues
    pd.testing.assert_index_equal(fitted.index, index[2:])
    assert_allclose(fitted.to_numpy(), expected.fittedvalues.to_numpy(), rtol=1e-10)
    pred = res.predict()
    pd.testing.assert_index_equal(pred.index, index)
    assert_allclose(pred.to_numpy(), expected.predict().to_numpy(), rtol=1e-10)
    pred_res = res.get_prediction()
    pd.testing.assert_index_equal(pred_res.predicted_mean.index, index)
    expected_var = expected.get_prediction().var_pred_mean.to_numpy()
    assert_allclose(pred_res.var_pred_mean.to_numpy(), expected_var, rtol=1e-10)
    fcast = res.forecast(3)
    pd.testing.assert_index_equal(fcast.index, oos_index)
    assert_allclose(fcast.to_numpy(), expected.forecast(3).to_numpy(), rtol=1e-10)
    # In and out of sample
    pred = res.predict(start=nobs - 2, end=nobs + 2)
    pd.testing.assert_index_equal(pred.index, index[-2:].append(oos_index))
    expected_pred = expected.predict(start=nobs - 2, end=nobs + 2).to_numpy()
    assert_allclose(pred.to_numpy(), expected_pred, rtol=1e-10)


@pytest.mark.matplotlib
@pytest.mark.parametrize("index", RANGE_INDEXES, ids=RANGE_INDEX_IDS)
def test_autoreg_range_index_plot_predict(index, close_figures):
    # The default end was the last label of the index used as a location
    rng = np.random.default_rng(20261205)
    nobs = 40
    y = rng.standard_normal(nobs).cumsum()
    res = AutoReg(pd.Series(y, index=index), 2).fit()
    expected = AutoReg(pd.Series(y), 2).fit()
    fig = res.plot_predict()
    ax = fig.axes[0]
    line = ax.get_lines()[0]
    np.testing.assert_array_equal(line.get_xdata(), index.to_numpy())
    assert_allclose(line.get_ydata(), expected.predict().to_numpy(), rtol=1e-10)
    # Without forecasts, there is no confidence band
    assert len(ax.collections) == 0
    with pytest.raises(ValueError, match="in_sample is False but there are no"):
        res.plot_predict(in_sample=False)


def test_predict_dynamic_key_covers_several_dates():
    # A dynamic date key that covers several dates (all of April 2001 in daily
    # data) gives a slice of locations, which raised a TypeError. Dynamic
    # prediction begins at the first date of the key.
    rng = np.random.default_rng(20261121)
    index = pd.date_range("2000-01-01", periods=500, freq="D")
    y = pd.Series(rng.standard_normal(500).cumsum(), index=index)
    res = AutoReg(y, 1).fit()
    loc = 366 + 31 + 28 + 31
    assert index[loc] == pd.Timestamp("2001-04-01")
    pred = res.predict(start=10, dynamic="2001-04")
    expected = res.predict(start=10, dynamic=loc - 10)
    assert_allclose(pred, expected, rtol=1e-12)
    pd.testing.assert_index_equal(pred.index, index[10:])


def _ljung_box_reference(resid, nlags, model_df):
    # The Ljung-Box statistic, its test degree of freedom and p-value
    lb = acorr_ljungbox(resid, lags=nlags, model_df=model_df)
    df = np.maximum(np.arange(1, nlags + 1) - model_df, 0)
    pvalue = np.full(nlags, np.nan)
    pvalue[df > 0] = stats.chi2.sf(lb["lb_stat"].to_numpy()[df > 0], df[df > 0])
    return lb["lb_stat"].to_numpy(), pvalue, df


@pytest.mark.parametrize("lags", [None, 1, 6])
@pytest.mark.parametrize("model_df", [None, "regressors", "ar", 0, 2])
def test_test_serial_correlation_ljung_box(lags, model_df):
    # The statistics were all NaN since 0.14.0
    rng = np.random.default_rng(20261121)
    nobs = 250
    y = np.zeros(nobs)
    e = rng.standard_normal(nobs)
    for t in range(2, nobs):
        y[t] = 0.4 * y[t - 1] - 0.3 * y[t - 2] + e[t]
    res = AutoReg(y, 2, trend="c").fit()
    if model_df is None:
        with pytest.warns(FutureWarning, match="default model_df will change"):
            sc = res.test_serial_correlation(lags=lags)
    else:
        sc = res.test_serial_correlation(lags=lags, model_df=model_df)

    # The residuals of the regression on a constant and two lags
    x = np.column_stack([np.ones(nobs - 2), y[1:-1], y[:-2]])
    resid = OLS(y[2:], x).fit().resid
    # Default lags: min(10, nobs // 5) of the 248 residuals. The default
    # model_df, "regressors", is df_model, the three parameters; "ar" is the
    # two autoregressive lags.
    nlags = 10 if lags is None else lags
    mdf = {None: 3, "regressors": 3, "ar": 2}.get(model_df, model_df)
    stat, pvalue, df = _ljung_box_reference(resid, nlags, mdf)

    assert list(sc.columns) == ["Ljung-Box", "LB P-value", "DF"]
    assert sc.index.name == "Lag"
    assert_allclose(sc.index, np.arange(1, nlags + 1))
    assert_allclose(sc["Ljung-Box"], stat, rtol=1e-8)
    assert_allclose(sc["LB P-value"], pvalue, rtol=1e-8)
    assert_allclose(sc["DF"], df)
    assert np.isfinite(sc["LB P-value"]).sum() == np.sum(df > 0)


def test_test_serial_correlation_model_df_options():
    # The FutureWarning for the default points at the caller, "ar" without
    # autoregressive lags is 0, and other strings raise
    rng = np.random.default_rng(20261124)
    y = rng.standard_normal(120)
    res = AutoReg(y, [1, 3], trend="c").fit()
    with pytest.warns(FutureWarning, match="default model_df will change") as rec:
        res.test_serial_correlation(lags=6)
    assert rec[0].filename == __file__
    resid = res.resid
    lb = acorr_ljungbox(resid, lags=6, model_df=2)
    assert_allclose(
        res.test_serial_correlation(lags=6, model_df="ar")["Ljung-Box"],
        lb["lb_stat"],
        rtol=1e-12,
    )
    assert_allclose(
        res.test_serial_correlation(lags=6, model_df="ar")["DF"],
        np.maximum(np.arange(1, 7) - 2, 0),
    )
    res0 = AutoReg(y, 0, trend="c").fit()
    sc_ar = res0.test_serial_correlation(lags=6, model_df="ar")
    sc_zero = res0.test_serial_correlation(lags=6, model_df=0)
    pd.testing.assert_frame_equal(sc_ar, sc_zero)
    with pytest.raises(ValueError, match="model_df"):
        res.test_serial_correlation(model_df="lags")


def test_diagnostic_summary_serial_correlation():
    # The serial correlation table was missing since 0.14.0; its rows are
    # the lags with a positive test degree of freedom
    rng = np.random.default_rng(20261122)
    nobs = 300
    y = np.zeros(nobs)
    e = rng.standard_normal(nobs)
    for t in range(1, nobs):
        y[t] = 0.6 * y[t - 1] + e[t]
    res = AutoReg(y, 1, trend="ct").fit()
    tab = res.diagnostic_summary().tables[0]
    assert tab.title == "Test of No Serial Correlation"
    rows = np.array([[cell.data for cell in row] for row in tab[1:]], dtype=float)

    x = np.column_stack([np.ones(nobs - 1), np.arange(2, nobs + 1), y[:-1]])
    resid = OLS(y[1:], x).fit().resid
    # Ten lags (299 // 5 > 10) and three parameters: lags 4, ..., 10
    stat, pvalue, df = _ljung_box_reference(resid, 10, 3)
    assert_allclose(rows[:, 0], np.arange(4, 11))
    assert_allclose(rows[:, 1], stat[3:], rtol=1e-8)
    assert_allclose(rows[:, 2], pvalue[3:], rtol=1e-8)
    assert_allclose(rows[:, 3], df[3:])


@pytest.mark.parametrize(
    "steps",
    [np.int64(3), np.int32(3), np.array(3), 3.0],
    ids=["int64", "int32", "0d-array", "float"],
)
@pytest.mark.parametrize("use_pandas", [False, True])
def test_autoreg_forecast_int_like_steps(steps, use_pandas):
    # A 0-d integer array and an integral float are a number of steps, as an
    # int is. They were the location of the last forecast, which raised.
    rng = np.random.default_rng(20261126)
    y = rng.standard_normal(100)
    if use_pandas:
        y = pd.Series(y, index=pd.date_range("2000-01-01", periods=100, freq="MS"))
    res = AutoReg(y, 2).fit()
    fcast = res.forecast(steps)
    # The AR(2) recursion by hand
    const, phi1, phi2 = np.asarray(res.params)
    path = list(np.asarray(y)[-2:])
    for _ in range(3):
        path.append(const + phi1 * path[-1] + phi2 * path[-2])
    assert_allclose(np.asarray(fcast), path[2:], rtol=1e-10)
    if use_pandas:
        expected = pd.date_range("2008-05-01", periods=3, freq="MS")
        pd.testing.assert_index_equal(fcast.index, expected)


@pytest.mark.parametrize("steps", [True, np.True_], ids=["True", "np.True_"])
@pytest.mark.parametrize("use_pandas", [False, True])
def test_autoreg_forecast_bool_steps(steps, use_pandas):
    # A bool is not a number of steps: True was one step. It is the location
    # of the last forecast, which raises.
    rng = np.random.default_rng(20261126)
    y = rng.standard_normal(100)
    if use_pandas:
        y = pd.Series(y, index=pd.date_range("2000-01-01", periods=100, freq="MS"))
    res = AutoReg(y, 2).fit()
    with pytest.raises(TypeError if use_pandas else KeyError):
        res.forecast(steps)


NUMPY_BOOLS = [
    (np.True_, True),
    (np.False_, False),
    (np.array(True), True),
    (np.array(False), False),
]
NUMPY_BOOL_IDS = ["np.True_", "np.False_", "0-d True", "0-d False"]


@pytest.mark.parametrize("dynamic, expected", NUMPY_BOOLS, ids=NUMPY_BOOL_IDS)
def test_predict_dynamic_numpy_bool(ar2, dynamic, expected):
    # A NumPy bool was taken as an integer offset: np.False_ as 0 (all
    # predictions dynamic) and np.True_ as 1 (dynamic from the second one)
    res = AutoReg(ar2, 2, trend="c").fit()
    pred = res.predict(start=10, dynamic=dynamic)
    assert_allclose(pred, res.predict(start=10, dynamic=expected), rtol=1e-12)
    other = res.predict(start=10, dynamic=not expected)
    assert np.max(np.abs(pred - other)) > 1e-3


# Labelled exog_oos. Its rows are the periods after the sample and its columns
# the exog of the model. They are paired by position, with a
# LabelMatchingWarning where matching them to the index of these periods and
# to the exog names of the model changes the forecasts, and matched with the
# option future.match_labels on.
AR_LABEL_CALLS = {
    "forecast": lambda res, exog: res.forecast(3, exog=exog),
    "predict": lambda res, exog: res.predict(start=60, end=62, exog_oos=exog),
    "get_prediction": lambda res, exog: res.get_prediction(
        start=58, end=62, exog_oos=exog
    ).predicted_mean,
}


def _ar_label_data():
    rng = np.random.default_rng(20261221)
    index = date_range("2000-01-01", periods=60, freq="MS")
    exog = pd.DataFrame(
        rng.standard_normal((60, 2)), index=index, columns=["a", "b"]
    )
    endog = exog["a"] - 0.5 * exog["b"] + rng.standard_normal(60)
    future = date_range(index[-1], periods=6, freq="MS")[1:]
    new = pd.DataFrame(
        rng.standard_normal((5, 2)), index=future, columns=["a", "b"]
    )
    return endog, exog, new


def _check_label_warnings(record):
    found = [w for w in record if issubclass(w.category, LabelMatchingWarning)]
    assert [w.filename for w in found] == [__file__]


@pytest.mark.parametrize("rows", [3, 5])
@pytest.mark.parametrize("how", ["rows", "columns"])
@pytest.mark.parametrize("call", list(AR_LABEL_CALLS))
def test_exog_oos_labels_reordered(call, how, rows):
    endog, exog, new = _ar_label_data()
    res = AutoReg(endog, 2, exog=exog).fit()
    new = new.iloc[:rows]
    reordered = new.iloc[::-1] if how == "rows" else new[["b", "a"]]
    positional = AR_LABEL_CALLS[call](res, reordered.to_numpy())
    pattern = rf"AutoRegResults\.{call} pairs"
    with pytest.warns(LabelMatchingWarning, match=pattern) as record:
        actual = AR_LABEL_CALLS[call](res, reordered)
    _check_label_warnings(record)
    assert_allclose(actual, positional, rtol=1e-12)
    expected = AR_LABEL_CALLS[call](res, new)
    with option_context("future.match_labels", True):
        actual = AR_LABEL_CALLS[call](res, reordered)
    assert_allclose(actual, expected, rtol=1e-12)
    assert not np.allclose(positional, expected)


@pytest.mark.parametrize("how", ["rows", "columns"])
def test_exog_oos_labels_different(how):
    endog, exog, new = _ar_label_data()
    res = AutoReg(endog, 2, exog=exog).fit()
    new = new.iloc[:3]
    if how == "rows":
        other = new.set_axis(date_range("1990-01-01", periods=3, freq="MS"))
    else:
        other = new.set_axis(["c", "d"], axis=1)
    with pytest.warns(LabelMatchingWarning, match="different labels") as record:
        actual = res.forecast(3, exog=other)
    _check_label_warnings(record)
    assert_allclose(actual, res.forecast(3, exog=new), rtol=1e-12)
    with option_context("future.match_labels", True):
        with pytest.raises(ValueError, match="different labels"):
            res.forecast(3, exog=other)


@pytest.mark.parametrize("option", [False, True])
@pytest.mark.parametrize("case", ["identical", "default index", "array", "in sample"])
def test_exog_oos_labels_unchanged(case, option):
    endog, exog, new = _ar_label_data()
    res = AutoReg(endog, 2, exog=exog).fit()
    new = new.iloc[:3]
    expected = res.forecast(3, exog=new.to_numpy())
    exog_oos = {
        "identical": new,
        "default index": new.reset_index(drop=True),
        "array": new.to_numpy(),
        "in sample": new.iloc[::-1],
    }[case]
    with option_context("future.match_labels", option), warnings.catch_warnings():
        warnings.simplefilter("error", LabelMatchingWarning)
        if case == "in sample":
            # exog_oos is not used without out-of-sample forecasts
            actual = res.predict(start=50, end=59, exog_oos=exog_oos)
            expected = res.predict(start=50, end=59)
        else:
            actual = res.forecast(3, exog=exog_oos)
    assert_allclose(actual, expected, rtol=1e-12)


@pytest.mark.parametrize("option", [False, True])
def test_exog_oos_labels_series(option):
    endog, exog, new = _ar_label_data()
    res = AutoReg(endog, 1, exog=exog["a"]).fit()
    reordered = new["a"].iloc[:3].iloc[::-1]
    with option_context("future.match_labels", option):
        if option:
            actual = res.forecast(3, exog=reordered)
            expected = res.forecast(3, exog=new["a"].iloc[:3])
        else:
            with pytest.warns(LabelMatchingWarning, match="forecast pairs"):
                actual = res.forecast(3, exog=reordered)
            expected = res.forecast(3, exog=reordered.to_numpy())
    assert_allclose(actual, expected, rtol=1e-12)


@pytest.mark.parametrize("trend", ["n", "c"])
def test_rsquared_zero_total_sum_of_squares(trend):
    exog = np.random.default_rng(0).normal(size=(20, 1))
    res = AutoReg(np.zeros(20), 0, trend=trend, exog=exog).fit()
    with np.errstate(divide="ignore", invalid="ignore"):
        assert np.isnan(res.rsquared)


@pytest.mark.parametrize("constant", [True, False])
def test_autoreg_estimates_stata_gretl(constant):
    ref = results_ar.ARResultsOLS(constant=constant)
    mod = AutoReg(np.asarray(SUNSPOTS_DATA.endog), lags=9, trend="c" if constant else "n")
    res = mod.fit()
    assert_allclose(res.params, ref.params, rtol=1e-8)
    # Stata var divides the sum of squared residuals by nobs, gretl by nobs - k
    assert_allclose(res.bse, ref.bse_stata, rtol=1e-8)
    assert_allclose(mod.fit(use_t=True).bse, ref.bse_gretl, rtol=5e-6)
    assert_allclose(res.llf, ref.llf, rtol=1e-10)
    assert_allclose(res.fpe, ref.fpe, rtol=1e-10)


@pytest.mark.parametrize("name", list(R_SPECS))
def test_autoreg_estimates_r(name):
    # lm, sandwich and MuMIn
    expected = R_AUTOREG["fit"][name]
    mod = AutoReg(DANE_DATA.lrm, **R_SPECS[name])
    res = mod.fit()
    assert list(res.params.index) == expected["names"]
    assert_allclose(res.params, expected["params"], rtol=1e-8)
    # The default divides the sum of squared residuals by nobs, not df_resid
    assert_allclose(res.bse, expected["bse_mle"], rtol=1e-8)
    assert_allclose(mod.fit(use_t=True).bse, expected["bse_ols"], rtol=1e-8)
    for cov_type in ("HC0", "HC1", "HC2", "HC3", "HAC"):
        cov_kwds = {"maxlags": 4} if cov_type == "HAC" else None
        bse = mod.fit(cov_type=cov_type, cov_kwds=cov_kwds).bse
        assert_allclose(bse, expected[cov_type], rtol=1e-7)
    for stat in ("llf", "aic", "bic", "hqic", "aicc"):
        assert_allclose(getattr(res, stat), expected[stat], rtol=1e-10)


@pytest.mark.parametrize("model_df", ["ar", "regressors"])
def test_autoreg_serial_correlation_r(model_df):
    # Box.test with fitdf the 3 lags or all 10 regressors
    res = AutoReg(DANE_DATA.lrm, **R_SPECS["full"]).fit()
    lb = res.test_serial_correlation(15, model_df=model_df)
    expected = np.array(R_AUTOREG["ljung_box"][model_df])
    # R has no result for lags <= fitdf, where the p-value is missing
    lags = expected[:, 0].astype(int)
    assert_allclose(lb.loc[lags, ["Ljung-Box", "LB P-value"]], expected[:, 1:])
    assert lb["LB P-value"].notna().sum() == lags.shape[0]


def test_autoreg_roots_r():
    # polyroot
    res = AutoReg(np.asarray(SUNSPOTS_DATA.endog), lags=9).fit()
    order = np.lexsort((res.arfreq, np.round(np.abs(res.roots), 8)))
    expected = R_AUTOREG["roots"]
    assert_allclose(np.abs(res.roots)[order], expected["abs"], rtol=1e-8)
    assert_allclose(res.arfreq[order], expected["freq"], atol=1e-10)


@pytest.mark.parametrize("name", ["sunspots", "autoreg_full"])
def test_autoreg_get_prediction_gretl(name):
    # See results/generate_results_ar_forecasts.inp
    ref = pd.read_csv(RESULTS_PATH / "results_ar_forecasts_gretl.csv")
    ref = ref[ref.model == name]
    kwargs = {}
    if name == "sunspots":
        mod = AutoReg(np.asarray(SUNSPOTS_DATA.endog)[:299], lags=9)
    else:
        exog = DANE_DATA[["lry", "ide"]]
        spec = {**R_SPECS["full"], "exog": exog.iloc[:45]}
        mod = AutoReg(DANE_DATA.lrm.iloc[:45], **spec)
        kwargs["exog_oos"] = exog.iloc[45:]
    start = mod.endog.shape[0]
    pred = mod.fit().get_prediction(start, start + 9, **kwargs)
    assert_allclose(pred.predicted_mean, ref["mean"], rtol=1e-9)
    # gretl divides the sum of squared residuals by nobs - k, statsmodels by nobs
    se = ref["se"] * np.sqrt((ref["nobs"] - ref["k"]) / ref["nobs"])
    assert_allclose(pred.se_mean, se, rtol=1e-8)
    q = stats.norm.ppf(0.975)
    conf_int = np.column_stack([ref["mean"] - q * se, ref["mean"] + q * se])
    assert_allclose(pred.conf_int(), conf_int, rtol=1e-8)


@pytest.mark.parametrize("ic", ["aic", "hqic", "bic"])
def test_ar_select_order_r(ic):
    # vars::VARselect with a trend, seasonal dummies and exog. Its criteria leave
    # out the constant of the likelihood, and those of ar_select_order the penalty
    # of the constant term, so the differences between the models are compared
    index = ["aic", "hqic", "bic"].index(ic)
    spec = {k: v for k, v in R_SPECS["full"].items() if k != "lags"}
    res = ar_select_order(DANE_DATA.lrm, 6, ic=ic, **spec)
    assert len(res.ar_lags) == R_AUTOREG["varselect"]["selection"][index]
    values = getattr(res, ic)
    actual = np.array([values[tuple(range(1, i + 1))] for i in range(1, 7)])
    nobs = DANE_DATA.shape[0] - 6
    expected = nobs * np.array(R_AUTOREG["varselect"]["criteria"][index])
    assert_allclose(actual - actual[0], expected - expected[0], atol=1e-8)


@pytest.mark.parametrize("ic", ["aic", "hqic", "bic"])
def test_ar_select_order_glob_r(ic):
    # The best model of each size according to leaps::regsubsets. As above, the
    # criteria are compared up to a constant.
    res = ar_select_order(np.asarray(SUNSPOTS_DATA.endog), 10, ic=ic, glob=True)
    expected = R_AUTOREG["subsets"][ic]
    assert res.ar_lags == expected["lags"]
    values = getattr(res, ic)
    best = np.array(
        [
            min(value for lags, value in values.items() if lags and len(lags) == size)
            for size in range(1, 11)
        ]
    )
    by_size = np.array(expected["by_size"])
    assert_allclose(best - best.min(), by_size - by_size.min(), atol=1e-8)
