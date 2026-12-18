"""
Complex data are checked where they enter a model or a function

No statistic in statsmodels is defined for complex data. Models fit complex
data, but results are complex arrays, some of them wrong, and many results
methods raise. Each case passes one complex argument through the public API.
With a nonzero imaginary part it must give a FutureWarning that names it.
With a zero imaginary part the data are real data stored as complex: they are
converted, nothing warns, and nothing complex is stored or returned. The same
values stored as float64 must not warn.
"""

from contextlib import nullcontext
import warnings

import numpy as np
from numpy.testing import assert_allclose
import pandas as pd
import pytest
from scipy import stats

import statsmodels.api as sm
from statsmodels.discrete.count_model import ZeroInflatedPoisson
from statsmodels.duration.survfunc import survdiff
from statsmodels.emplike.descriptive import DescStat
from statsmodels.gam.smooth_basis import PolynomialSmoother
from statsmodels.graphics.dotplots import dot_plot
from statsmodels.graphics.factorplots import interaction_plot
from statsmodels.graphics.gofplots import qqline
from statsmodels.graphics.tsaplots import month_plot, quarter_plot
from statsmodels.imputation.ros import impute_ros
from statsmodels.nonparametric.api import KDEMultivariate, KernelReg
from statsmodels.nonparametric.bandwidths import bw_scott, select_bandwidth
from statsmodels.othermod.betareg import BetaModel
from statsmodels.regression.gmm import IVGMM
from statsmodels.regression.mixed_linear_model import VCSpec
from statsmodels.regression.process_regression import ProcessMLE
from statsmodels.regression.rolling import RollingOLS
from statsmodels.stats.contingency_tables import cochrans_q
from statsmodels.stats.correlation_tools import corr_thresholded
from statsmodels.stats.covariance import corr_rank
from statsmodels.stats.descriptivestats import sign_test
from statsmodels.stats.diagnostic import breaks_cusumolsresid
from statsmodels.stats.gof import gof_binning_discrete
from statsmodels.stats.multicomp import MultiComparison
from statsmodels.stats.multitest import NullDistribution
from statsmodels.stats.nonparametric import jonckheere_terpstra, rankdata_2samp
from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.stats.proportion import multinomial_proportions_confint
from statsmodels.stats.robust_compare import scale_transform
from statsmodels.stats.stattools import durbin_watson, jarque_bera, medcouple
from statsmodels.stats.weightstats import DescrStatsW
from statsmodels.tools.tools import fullrank, recipr, recipr0
from statsmodels.tsa.innovations.arma_innovations import arma_score, arma_scoreobs
from statsmodels.tsa.interp.denton import dentonm
from statsmodels.tsa.statespace.mlemodel import MLEModel
from statsmodels.tsa.stattools import (
    acf,
    acovf,
    breakvar_heteroskedasticity_test,
    ccf,
    pacf,
    pccf,
)
from statsmodels.tsa.stl.mstl import MSTL
from statsmodels.tsa.tsatools import lagmat

NOBS = 60


def _nonzero_imaginary(dtype):
    def cast(arr):
        return (np.asarray(arr) + 0.5j).astype(dtype)

    return cast


def _zero_imaginary(dtype):
    def cast(arr):
        return np.asarray(arr).astype(dtype)

    return cast


def _leaves(obj, depth=2):
    # the arrays returned, or stored as attributes of a returned object
    if isinstance(obj, (np.ndarray, pd.Series, pd.DataFrame, np.generic, complex)):
        yield obj
    elif depth == 0 or isinstance(obj, type):
        return
    elif isinstance(obj, (tuple, list)):
        for value in obj:
            yield from _leaves(value, depth - 1)
    elif isinstance(obj, dict):
        for value in obj.values():
            yield from _leaves(value, depth - 1)
    elif hasattr(obj, "__dict__"):
        for value in vars(obj).values():
            yield from _leaves(value, depth - 1)


def _complex_leaves(obj):
    def is_complex(value):
        if isinstance(value, pd.DataFrame):
            return any(dtype.kind == "c" for dtype in value.dtypes)
        return np.iscomplexobj(value)

    return [value for value in _leaves(obj) if is_complex(value)]


def _data():
    rng = np.random.default_rng(1218)
    exog = sm.add_constant(rng.standard_normal(NOBS))
    endog = exog @ [1.0, 0.5] + rng.standard_normal(NOBS)
    positive = rng.uniform(1.0, 2.0, NOBS)
    counts = rng.poisson(np.exp(exog @ [0.5, 0.3]) * positive)
    return endog, exog, positive, counts


def _ivgmm(cast):
    endog, exog, positive, _ = _data()
    instrument = np.column_stack([exog, positive])
    return IVGMM(endog, exog, cast(instrument))


def _beta_predict(cast):
    _, exog, positive, _ = _data()
    endog = positive / 2.5
    mod = BetaModel(endog, exog, exog_precision=np.ones((NOBS, 1)))
    params = np.array([0.0, 0.1, 1.0])
    return mod.predict(
        params, exog, exog_precision=cast(np.ones((NOBS, 1))), which="precision"
    )


def _poisson_predict(cast):
    _, exog, positive, counts = _data()
    mod = sm.Poisson(counts, exog)
    return mod.predict(np.array([0.5, 0.3]), exog, exposure=cast(positive))


def _zip_predict(cast):
    _, exog, positive, counts = _data()
    mod = ZeroInflatedPoisson(counts, exog)
    return mod.predict(
        np.array([-1.0, 0.5, 0.3]),
        exog,
        exog_infl=np.ones((NOBS, 1)),
        exposure=cast(positive),
    )


def _glm_predict(cast):
    _, exog, positive, counts = _data()
    mod = sm.GLM(counts, exog, family=sm.families.Poisson())
    return mod.predict(np.array([0.5, 0.3]), exog, exposure=cast(positive))


def _groups():
    return np.repeat(np.arange(6), NOBS // 6)


def _dentonm(cast, which):
    # quarterly indicator and annual benchmark 10% above its annual sums
    indicator = _data()[2][:20]
    benchmark = 1.1 * indicator.reshape(5, 4).sum(1)
    if which == "indicator":
        return dentonm(cast(indicator), benchmark, freq="aq")
    return dentonm(indicator, cast(benchmark), freq="aq")


def _survival(cast, which):
    # durations, censoring and later entry times, each before its duration
    _, exog, positive, _ = _data()
    time = 2.0 * positive
    status = (positive > 1.3).astype(float)
    entry = cast(0.5 * positive)
    if which == "PHReg":
        return sm.PHReg(time, exog[:, 1], status=status, entry=entry)
    if which == "SurvfuncRight":
        return sm.SurvfuncRight(time, status, entry=entry)
    return survdiff(time, status, _groups() % 2, entry=entry)


def _process_mle(cast):
    endog, exog, positive, _ = _data()
    time = np.tile(np.arange(10.0), NOBS // 10)
    return ProcessMLE(endog, exog, exog, exog, None, cast(time), _groups())


def _mixedlm_vc(cast):
    endog, exog, _, _ = _data()
    groups = _groups()
    mats = [[cast(exog[groups == g, 1:]) for g in range(6)]]
    vcs = VCSpec(["slope"], [["x"] * 6], mats)
    return sm.MixedLM(endog, exog, groups, exog_vc=vcs)


def _tables(cast, which):
    counts = _data()[3][:16].reshape(4, 4) + 1
    if which == "Table":
        return sm.stats.Table(cast(counts))
    if which == "Table2x2":
        return sm.stats.Table2x2(cast(counts[:2, :2]))
    return sm.stats.StratifiedTable([cast(counts[:2, :2]), cast(counts[2:, 2:])])


def _ordinal_gee(cast):
    endog, exog, _, _ = _data()
    return sm.OrdinalGEE(np.digitize(endog, [0.0, 1.0]), cast(exog[:, 1:]), _groups())


def _nominal_gee(cast):
    endog, exog, _, _ = _data()
    return sm.NominalGEE(np.digitize(endog, [0.0, 1.0]), cast(exog), _groups())


def _impute_ros(cast):
    _, _, positive, _ = _data()
    censored = np.arange(NOBS) % 4 == 0
    # complex observations make pandas compare NaN while ranking them
    with np.errstate(invalid="ignore"):
        return impute_ros(cast(positive), censored)


# name of the complex argument, and a call that passes it through ``cast``
CASES = {
    "OLS endog": ("endog", lambda c: sm.OLS(c(_data()[0]), _data()[1])),
    "OLS exog": ("exog", lambda c: sm.OLS(_data()[0], c(_data()[1]))),
    "RollingOLS endog": (
        "endog",
        lambda c: RollingOLS(c(_data()[0]), _data()[1], window=20),
    ),
    "WLS weights": (
        "weights",
        lambda c: sm.WLS(_data()[0], _data()[1], weights=c(_data()[2])),
    ),
    "GLS sigma": (
        "sigma",
        lambda c: sm.GLS(_data()[0], _data()[1], sigma=c(_data()[2])),
    ),
    "GLM offset": ("offset", lambda c: sm.GLM(*_data()[:2], offset=c(_data()[2]))),
    "GLM exposure": (
        "exposure",
        lambda c: sm.GLM(
            _data()[3],
            _data()[1],
            family=sm.families.Poisson(),
            exposure=c(_data()[2]),
        ),
    ),
    "GLM freq_weights": (
        "freq_weights",
        lambda c: sm.GLM(*_data()[:2], freq_weights=c(_data()[2])),
    ),
    "GLM var_weights": (
        "var_weights",
        lambda c: sm.GLM(*_data()[:2], var_weights=c(_data()[2])),
    ),
    "GLM.predict exposure": ("exposure", _glm_predict),
    "Poisson exposure": (
        "exposure",
        lambda c: sm.Poisson(_data()[3], _data()[1], exposure=c(_data()[2])),
    ),
    "Poisson offset": (
        "offset",
        lambda c: sm.Poisson(_data()[3], _data()[1], offset=c(_data()[2])),
    ),
    "Poisson.predict exposure": ("exposure", _poisson_predict),
    "ZeroInflatedPoisson.predict exposure": ("exposure", _zip_predict),
    "IVGMM instrument": ("instrument", _ivgmm),
    "BetaModel.predict exog_precision": ("exog_precision", _beta_predict),
    "KDEMultivariate data": (
        "data",
        lambda c: KDEMultivariate(c(_data()[1][:, 1]), var_type="c", bw=[0.5]),
    ),
    "KernelReg exog": (
        "exog",
        lambda c: KernelReg(_data()[0], c(_data()[1][:, 1]), "c", bw=[0.5]),
    ),
    "impute_ros observations": ("observations", _impute_ros),
    "breaks_cusumolsresid resid": (
        "resid",
        lambda c: breaks_cusumolsresid(c(_data()[0])),
    ),
    "durbin_watson resids": ("resids", lambda c: durbin_watson(c(_data()[0]))),
    "acf x": ("x", lambda c: acf(c(_data()[0]), nlags=5)),
    "acovf x": ("x", lambda c: acovf(c(_data()[0]), nlag=5)),
    "ccf y": ("y", lambda c: ccf(_data()[0], c(_data()[2]), nlags=5)),
    "pacf x": ("x", lambda c: pacf(c(_data()[0]), nlags=5)),
    "pccf x": ("x", lambda c: pccf(c(_data()[0]), _data()[2], nlags=5)),
    "lagmat x": ("x", lambda c: lagmat(c(_data()[0]), 2)),
    "cochrans_q x": ("x", lambda c: cochrans_q(c(np.column_stack(_data()[:3]) > 1))),
    "jonckheere_terpstra samples": (
        "samples",
        lambda c: jonckheere_terpstra(np.split(c(_data()[0]), 3)),
    ),
    "jarque_bera resids": ("resids", lambda c: jarque_bera(c(_data()[0]))),
    "medcouple y": ("y", lambda c: medcouple(c(_data()[0]))),
    "yule_walker x": (
        "x",
        lambda c: sm.regression.yule_walker(c(_data()[0]), 2, result_object=True),
    ),
    "breakvar_heteroskedasticity_test resid": (
        "resid",
        lambda c: breakvar_heteroskedasticity_test(c(_data()[0])),
    ),
    "variance_inflation_factor exog": (
        "exog",
        lambda c: variance_inflation_factor(c(_data()[1]), 1),
    ),
    "DescrStatsW weights": (
        "weights",
        lambda c: DescrStatsW(_data()[0], weights=c(_data()[2])),
    ),
    "rankdata_2samp x1": ("x1", lambda c: rankdata_2samp(c(_data()[0]), _data()[2])),
    "rankdata_2samp x2": ("x2", lambda c: rankdata_2samp(_data()[0], c(_data()[2]))),
    "sign_test samp": ("samp", lambda c: sign_test(c(_data()[0]))),
    "scale_transform data": ("data", lambda c: scale_transform(c(_data()[0]))),
    "dentonm indicator": ("indicator", lambda c: _dentonm(c, "indicator")),
    "dentonm benchmark": ("benchmark", lambda c: _dentonm(c, "benchmark")),
    "corr_thresholded data": (
        "data",
        lambda c: corr_thresholded(c(_data()[1].T), minabs=0.1),
    ),
    "bw_scott x": ("x", lambda c: bw_scott(c(_data()[0]))),
    "select_bandwidth x with weights": (
        "x",
        lambda c: select_bandwidth(c(_data()[0]), "scott", None, weights=_data()[2]),
    ),
    "gof_binning_discrete rvs": (
        "rvs",
        lambda c: gof_binning_discrete(c(_data()[3]), stats.poisson, (3.0,)),
    ),
    "MixedLM exog_re": (
        "exog_re",
        lambda c: sm.MixedLM(*_data()[:2], _groups(), exog_re=c(_data()[1])),
    ),
    "OrdinalGEE exog": ("exog", _ordinal_gee),
    "NominalGEE exog": ("exog", _nominal_gee),
    "MSTL endog": ("endog", lambda c: MSTL(c(_data()[0]), periods=4)),
    "MultiComparison data": (
        "data",
        lambda c: MultiComparison(c(_data()[0]), _groups()),
    ),
    "DescStatMV endog": ("endog", lambda c: DescStat(c(_data()[1]))),
    "GEE time": (
        "time",
        lambda c: sm.GEE(
            *_data()[:2],
            _groups(),
            time=c(np.tile(np.arange(10.0), NOBS // 10)),
            cov_struct=sm.cov_struct.Autoregressive(grid=False),
        ),
    ),
    "PHReg entry": ("entry", lambda c: _survival(c, "PHReg")),
    "SurvfuncRight entry": ("entry", lambda c: _survival(c, "SurvfuncRight")),
    "survdiff entry": ("entry", lambda c: _survival(c, "survdiff")),
    "ProcessMLE time": ("time", _process_mle),
    "MixedLM exog_vc": ("exog_vc", _mixedlm_vc),
    "Table table": ("table", lambda c: _tables(c, "Table")),
    "Table2x2 table": ("table", lambda c: _tables(c, "Table2x2")),
    "StratifiedTable tables": ("tables", lambda c: _tables(c, "StratifiedTable")),
    "multinomial_proportions_confint counts": (
        "counts",
        lambda c: multinomial_proportions_confint(c(_data()[3][:5] + 1)),
    ),
    "corr_rank data": (
        "data",
        lambda c: corr_rank(c(np.column_stack([_data()[0], _data()[1][:, 1]]))),
    ),
    "fullrank x": ("x", lambda c: fullrank(c(_data()[1]))),
    "recipr x": ("x", lambda c: recipr(c(_data()[0]))),
    "recipr0 x": ("x", lambda c: recipr0(c(_data()[0]))),
    "arma_score endog": (
        "endog",
        lambda c: arma_score(c(_data()[0]), ar_params=[0.5]),
    ),
    "arma_scoreobs endog": (
        "endog",
        lambda c: arma_scoreobs(c(_data()[0]), ar_params=[0.5]),
    ),
    "PolynomialSmoother x": (
        "x",
        lambda c: PolynomialSmoother(c(_data()[1][:, 1:]), degrees=[3]),
    ),
    "NullDistribution zscores": (
        "zscores",
        lambda c: NullDistribution(c(_data()[0] - 1.0), null_lb=-2, null_ub=2),
    ),
}
# Complex input raised a TypeError here before it was deprecated, and still
# does after the warning
RAISES = {"impute_ros observations"}
# Converted to double after the warning, which drops the imaginary part with a
# ComplexWarning, as before
DROPS_IMAGINARY = {
    "DescrStatsW weights",
    "MixedLM exog_vc",
    "StratifiedTable tables",
    "Table table",
    "Table2x2 table",
    "fullrank x",
    "multinomial_proportions_confint counts",
    "recipr x",
    "recipr0 x",
    "MSTL endog",
    "MixedLM exog_re",
    "NominalGEE exog",
    "OrdinalGEE exog",
    "RollingOLS endog",
    "breakvar_heteroskedasticity_test resid",
    "cochrans_q x",
    "dentonm benchmark",
    "dentonm indicator",
    "jarque_bera resids",
    "jonckheere_terpstra samples",
    "medcouple y",
    "select_bandwidth x with weights",
    "variance_inflation_factor exog",
    "yule_walker x",
    "acf x",
    "acovf x",
    "ccf y",
    "pacf x",
    "pccf x",
    "lagmat x",
    "PolynomialSmoother x",
    "NullDistribution zscores",
}


@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
@pytest.mark.parametrize("case", sorted(CASES))
def test_complex_input_warns(case, dtype):
    name, func = CASES[case]
    cast = _nonzero_imaginary(dtype)
    raises = pytest.raises(TypeError) if case in RAISES else nullcontext()
    drops = nullcontext()
    if case in DROPS_IMAGINARY:
        drops = pytest.warns(np.exceptions.ComplexWarning)
    with drops, pytest.warns(FutureWarning, match=f"^{name} is complex"), raises:
        func(cast)


@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
@pytest.mark.parametrize("case", sorted(CASES))
def test_complex_zero_imaginary_part_is_real(case, dtype):
    _, func = CASES[case]
    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        warnings.simplefilter("error", np.exceptions.ComplexWarning)
        out = func(_zero_imaginary(dtype))
    assert _complex_leaves(out) == []


@pytest.mark.parametrize("case", sorted(CASES))
def test_real_input_does_not_warn(case):
    _, func = CASES[case]
    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        func(lambda arr: np.asarray(arr, dtype=np.float64))


def _seasonal(cast, freq):
    index = pd.period_range("2000-01", periods=48, freq=freq)
    return pd.Series(cast(_data()[0][:48]), index=index)


# Plots of complex data drop the imaginary part, which matplotlib warns about
PLOT_CASES = {
    "dot_plot points": ("points", lambda c, ax: dot_plot(c(_data()[2][:8]), ax=ax)),
    "dot_plot intervals": (
        "intervals",
        lambda c, ax: dot_plot(_data()[2][:8], intervals=c(_data()[2][:8] / 4), ax=ax),
    ),
    "interaction_plot response": (
        "response",
        lambda c, ax: interaction_plot(
            np.arange(NOBS) % 3, np.arange(NOBS) % 2, c(_data()[0]), ax=ax
        ),
    ),
    "month_plot x": ("x", lambda c, ax: month_plot(_seasonal(c, "M"), ax=ax)),
    "quarter_plot x": ("x", lambda c, ax: quarter_plot(_seasonal(c, "Q"), ax=ax)),
    "qqline x": (
        "x",
        lambda c, ax: qqline(ax, "s", x=c(np.sort(_data()[0])), y=np.sort(_data()[0])),
    ),
    "qqline y": (
        "y",
        lambda c, ax: qqline(
            ax, "q", x=np.sort(_data()[0]), y=c(np.sort(_data()[0])), dist=stats.norm
        ),
    ),
}


@pytest.mark.matplotlib
@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
@pytest.mark.parametrize("case", sorted(PLOT_CASES))
def test_plot_complex_data_warns(case, dtype, close_figures):
    import matplotlib.pyplot as plt

    name, func = PLOT_CASES[case]
    ax = plt.figure().add_subplot()
    with (
        pytest.warns(np.exceptions.ComplexWarning),
        pytest.warns(FutureWarning, match=f"^{name} is complex"),
    ):
        func(_nonzero_imaginary(dtype), ax)


@pytest.mark.matplotlib
@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
@pytest.mark.parametrize("case", sorted(PLOT_CASES))
def test_plot_complex_zero_imaginary_part_is_real(case, dtype, close_figures):
    import matplotlib.pyplot as plt

    _, func = PLOT_CASES[case]
    ax = plt.figure().add_subplot()
    # matplotlib warns if it drops an imaginary part
    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        warnings.simplefilter("error", np.exceptions.ComplexWarning)
        func(_zero_imaginary(dtype), ax)


@pytest.mark.matplotlib
@pytest.mark.parametrize("case", sorted(PLOT_CASES))
def test_plot_real_data_does_not_warn(case, close_figures):
    import matplotlib.pyplot as plt

    _, func = PLOT_CASES[case]
    ax = plt.figure().add_subplot()
    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        func(lambda arr: np.asarray(arr, dtype=np.float64), ax)


@pytest.mark.parametrize(
    "container",
    [
        list,
        pd.Series,
        lambda arr: pd.DataFrame({"y": arr}),
    ],
    ids=["list", "Series", "DataFrame"],
)
def test_model_complex_endog_containers(container):
    endog, exog, _, _ = _data()
    with pytest.warns(FutureWarning, match="^endog is complex"):
        sm.OLS(container(endog + 0.5j), exog, missing="drop")


@pytest.mark.parametrize(
    "container",
    [
        list,
        lambda arr: pd.Series(arr, index=pd.RangeIndex(10, 10 + NOBS)),
        lambda arr: pd.DataFrame({"y": arr}, index=pd.RangeIndex(10, 10 + NOBS)),
    ],
    ids=["list", "Series", "DataFrame"],
)
def test_model_complex_endog_zero_imaginary_part(container):
    endog, exog, _, _ = _data()
    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        mod = sm.OLS(container(endog.astype(complex)), exog, missing="drop")
    assert mod.endog.dtype == np.float64
    assert_allclose(mod.endog, endog, rtol=1e-15)
    if container is not list:
        # the pandas index is kept
        assert list(mod.data.row_labels) == list(range(10, 10 + NOBS))


@pytest.mark.parametrize("imaginary", [0.0, 0.5], ids=["zero", "nonzero"])
def test_model_complex_column_of_frame(imaginary):
    # only one column of the DataFrame is complex
    endog, exog, _, _ = _data()
    frame = pd.DataFrame({"const": exog[:, 0], "x": exog[:, 1] + 1j * imaginary})
    if imaginary:
        # pandas exog is converted to double, without the imaginary part
        with pytest.warns(np.exceptions.ComplexWarning):
            with pytest.warns(FutureWarning, match="^exog is complex"):
                mod = sm.OLS(endog, frame)
    else:
        with warnings.catch_warnings():
            warnings.simplefilter("error", FutureWarning)
            warnings.simplefilter("error", np.exceptions.ComplexWarning)
            mod = sm.OLS(endog, frame)
    assert mod.exog.dtype == np.float64
    assert_allclose(mod.exog, exog, rtol=1e-15)
    assert mod.exog_names == ["const", "x"]


@pytest.mark.parametrize(
    "model",
    [
        lambda endog: MLEModel(endog, k_states=1, k_posdef=1),
        lambda endog: sm.tsa.SARIMAX(endog, order=(1, 0, 0)),
    ],
    ids=["MLEModel", "SARIMAX"],
)
def test_state_space_complex_endog_does_not_warn(model):
    # The state space representation has complex variants
    endog = _data()[0].astype(complex)
    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        mod = model(endog)
    assert mod.ssm.prefix == "z"


def test_complex_input_results_unchanged():
    # Until complex data raise, the estimates are the complex least squares
    # estimates
    endog, exog, _, _ = _data()
    endog = endog + 1j * np.linspace(-1.0, 1.0, NOBS)
    expected = np.linalg.lstsq(exog, endog, rcond=None)[0]
    with pytest.warns(FutureWarning, match="^endog is complex"):
        res = sm.OLS(endog, exog).fit()
    assert np.iscomplexobj(res.params)
    assert_allclose(res.params, expected, rtol=1e-10)


@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
def test_complex_zero_imaginary_part_results(dtype):
    # real data stored as complex give the results of the real data
    endog, exog, _, _ = _data()
    real = np.finfo(dtype).dtype
    expected = sm.OLS(endog.astype(real), exog).fit()
    res = sm.OLS(endog.astype(dtype), exog).fit()
    assert res.params.dtype == np.float64
    assert_allclose(res.params, expected.params, rtol=1e-12)
    assert_allclose(res.f_pvalue, expected.f_pvalue, rtol=1e-12)
    res.summary()
