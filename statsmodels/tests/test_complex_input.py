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

from contextlib import nullcontext, suppress
import functools
import warnings

import numpy as np
from numpy.testing import assert_allclose
import pandas as pd
import pytest
from scipy import stats

import statsmodels.api as sm
from statsmodels.base.transform import BoxCox
from statsmodels.discrete.count_model import ZeroInflatedPoisson
from statsmodels.discrete.diagnostic import PoissonDiagnostic
from statsmodels.distributions.bernstein import BernsteinDistributionUV
from statsmodels.distributions.copula.api import CopulaDistribution, GaussianCopula
from statsmodels.distributions.empirical_distribution import (
    ECDF,
    ECDFDiscrete,
    StepFunction,
)
from statsmodels.distributions.mixture_rvs import MixtureDistribution
from statsmodels.duration.hazard_regression import rv_discrete_float
from statsmodels.duration.survfunc import CumIncidenceRight, survdiff
from statsmodels.emplike.descriptive import DescStat, DescStatUV
from statsmodels.formula._manager import FormulaManager
from statsmodels.gam.smooth_basis import (
    PolynomialSmoother,
    UnivariateCubicCyclicSplines,
    UnivariatePolynomialSmoother,
    get_knots_bsplines,
)
from statsmodels.graphics.boxplots import beanplot, violinplot
from statsmodels.graphics.correlation import plot_corr
from statsmodels.graphics.dotplots import dot_plot
from statsmodels.graphics.factorplots import interaction_plot
from statsmodels.graphics.gofplots import qqline
from statsmodels.graphics.mosaicplot import mosaic
from statsmodels.graphics.plot_grids import scatter_ellipse
from statsmodels.graphics.regressionplots import (
    add_ellipse,
    ceres_resids,
    plot_partregress,
)
from statsmodels.graphics.tsaplots import month_plot, quarter_plot
from statsmodels.imputation.ros import impute_ros
from statsmodels.multivariate.factor_rotation import (
    procrustes,
    rotate_factors,
    target_rotation,
)
from statsmodels.nonparametric.api import KDEMultivariate, KernelReg
from statsmodels.nonparametric.bandwidths import bw_scott, select_bandwidth
from statsmodels.nonparametric.kde_kernels import Gaussian
from statsmodels.nonparametric.kernels_asymmetric import (
    kernel_dict_cdf,
    kernel_dict_pdf,
)
from statsmodels.othermod.betareg import BetaModel
from statsmodels.regression.gmm import IVGMM
from statsmodels.regression.mixed_linear_model import VCSpec
from statsmodels.regression.process_regression import ProcessMLE
from statsmodels.regression.rolling import RollingOLS
from statsmodels.robust.covariance import (
    CovDetMCD,
    CovDetMM,
    CovDetS,
    CovM,
    cov_ogk,
    cov_weighted,
    median,
)
from statsmodels.robust.norms import estimate_location
from statsmodels.robust.scale import scale_tau, scale_trimmed
from statsmodels.stats import (
    diagnostic_gen,
    gof,
    meta_analysis,
    multivariate,
    nonparametric,
    oneway,
    power,
    proportion,
    rates,
)
from statsmodels.stats.anova import AnovaRM
from statsmodels.stats.contingency_tables import cochrans_q
from statsmodels.stats.contrast import Contrast, wald_test_noncent_generic
from statsmodels.stats.correlation_tools import (
    FactoredPSDMatrix,
    GaussianMultivariateKernel,
    corr_clipped,
    corr_nearest,
    corr_nearest_factor,
    corr_thresholded,
    cov_nearest,
    cov_nearest_factor_homog,
)
from statsmodels.stats.covariance import corr_quadrant, corr_rank
from statsmodels.stats.descriptivestats import Description, sign_test
from statsmodels.stats.diagnostic import (
    breaks_cusumolsresid,
    het_goldfeldquandt,
    lilliefors,
)
from statsmodels.stats.dist_dependence_measures import distance_statistics
from statsmodels.stats.gof import gof_binning_discrete
from statsmodels.stats.meta_analysis import combine_effects
from statsmodels.stats.moment_helpers import cov2corr, se_cov
from statsmodels.stats.multicomp import MultiComparison
from statsmodels.stats.multitest import (
    NullDistribution,
    fdrcorrection,
    fdrcorrection_twostage,
)
from statsmodels.stats.nonparametric import jonckheere_terpstra, rankdata_2samp
from statsmodels.stats.oneway import anova_generic, anova_oneway
from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.stats.proportion import multinomial_proportions_confint
from statsmodels.stats.robust_compare import TrimmedMean, scale_transform, trim_mean
from statsmodels.stats.sandwich_covariance import (
    S_hac_simple,
    S_nw_panel,
    S_white_simple,
)
from statsmodels.stats.stattools import durbin_watson, jarque_bera, medcouple
from statsmodels.stats.weightstats import (
    CompareMeans,
    DescrStatsW,
    ttest_ind,
    ttost_ind,
    ttost_paired,
    zconfint,
    ztest,
    ztost,
)
from statsmodels.tools.grouputils import group_sums
from statsmodels.tools.tools import fullrank, recipr, recipr0
from statsmodels.treatment.treatment_effects import ate_ipw
from statsmodels.tsa.ar_model import sumofsq
from statsmodels.tsa.arima.estimators.burg import burg
from statsmodels.tsa.arima.estimators.durbin_levinson import durbin_levinson
from statsmodels.tsa.arima.estimators.gls import gls as arima_gls
from statsmodels.tsa.arima.estimators.hannan_rissanen import hannan_rissanen
from statsmodels.tsa.arima.estimators.innovations import innovations, innovations_mle
from statsmodels.tsa.arima.estimators.statespace import statespace
from statsmodels.tsa.arima.estimators.yule_walker import (
    yule_walker as arima_yule_walker,
)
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


def _real(dtype):
    # the real dtype of the same precision, which zero imaginary parts become
    def cast(arr):
        return np.asarray(arr).astype(np.empty(0, dtype).real.dtype)

    return cast


def _attributes(obj):
    # also of objects with __slots__ and no __dict__, such as the dataclasses
    # that the tests in stats.proportion and stats.rates return
    if hasattr(obj, "__dict__"):
        return vars(obj)
    names = []
    for cls in type(obj).__mro__:
        slots = getattr(cls, "__slots__", ())
        names += [slots] if isinstance(slots, str) else list(slots)
    return {name: getattr(obj, name) for name in names if hasattr(obj, name)}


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
    else:
        for value in _attributes(obj).values():
            yield from _leaves(value, depth - 1)


def _complex_leaves(obj):
    def is_complex(value):
        if isinstance(value, pd.DataFrame):
            return any(dtype.kind == "c" for dtype in value.dtypes)
        return np.iscomplexobj(value)

    return [value for value in _leaves(obj) if is_complex(value)]


def _leaf_items(obj, path="", depth=2):
    # the arrays returned, or stored as attributes of a returned object, by path
    if isinstance(obj, (np.ndarray, pd.Series, pd.DataFrame, np.generic, complex)):
        yield path, obj
    elif depth == 0 or isinstance(obj, type):
        return
    elif isinstance(obj, (tuple, list)):
        for i, value in enumerate(obj):
            yield from _leaf_items(value, f"{path}[{i}]", depth - 1)
    elif isinstance(obj, dict):
        for key, value in obj.items():
            yield from _leaf_items(value, f"{path}[{key!r}]", depth - 1)
    else:
        for key, value in _attributes(obj).items():
            yield from _leaf_items(value, f"{path}.{key}", depth - 1)


def _assert_leaves_equal(actual, expected):
    actual, expected = dict(_leaf_items(actual)), dict(_leaf_items(expected))
    assert actual.keys() == expected.keys()
    for key, exp in expected.items():
        if "._tmp" in key:
            # work buffers of uninitialized memory, such as GLM._tmp_like_exog
            continue
        if isinstance(exp, pd.DataFrame):
            numeric = all(dtype.kind in "fiub" for dtype in exp.dtypes)
        else:
            numeric = np.asarray(exp).dtype.kind in "fiub"
        if numeric:
            act = np.asarray(actual[key], dtype=np.float64)
            exp = np.asarray(exp, dtype=np.float64)
            assert_allclose(act, exp, rtol=1e-12, equal_nan=True, err_msg=key)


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


def _process_mle(cast, which="time"):
    endog, exog, positive, _ = _data()
    args = {
        "exog_scale": exog,
        "exog_smooth": exog,
        "exog_noise": exog,
        "time": np.tile(np.arange(10.0), NOBS // 10),
    }
    args[which] = cast(args[which])
    return ProcessMLE(endog, exog, *args.values(), _groups())


def _formula_frame(cast):
    endog, exog, positive, _ = _data()
    return pd.DataFrame({"y": cast(endog), "x": exog[:, 1], "z": positive})


def _multivariate():
    endog, exog, positive, _ = _data()
    return np.column_stack([endog, exog[:, 1], positive])


def _survfunc(cast, which):
    _, _, positive, _ = _data()
    args = {
        "time": 2.0 * positive,
        "status": (positive > 1.3).astype(float),
        "freq_weights": 1.0 + (positive > 1.5),
    }
    args[which] = cast(args[which])
    return sm.SurvfuncRight(**args)


def _chisquare_binning(cast, which):
    # observed choices, one-hot in rows, and their predicted probabilities
    rng = np.random.default_rng(1218)
    prob = rng.dirichlet([2.0, 3.0, 4.0], size=NOBS)
    choice = (prob.cumsum(1) < rng.random((NOBS, 1))).sum(1)
    args = {"counts": np.eye(3)[choice], "expected": prob}
    args[which] = cast(args[which])
    return diagnostic_gen.test_chisquare_binning(
        *args.values(), sort_var=prob[:, 0], bins=5
    )


def _anova_rm(cast):
    rng = np.random.default_rng(1218)
    data = pd.DataFrame(
        {
            "subject": np.repeat(np.arange(20), 3),
            "cond": np.tile(["a", "b", "c"], 20),
            "y": cast(rng.standard_normal(60)),
        }
    )
    return AnovaRM(data, "y", "subject", within=["cond"]).fit()


def _cov_tests(cast, which):
    cov = np.cov(_multivariate(), rowvar=False)
    if which == "cov_null":
        return multivariate.test_cov(cov, NOBS, cast(np.eye(3)))
    if which == "cov_list":
        return multivariate.test_cov_oneway([cast(cov), 1.1 * cov], [NOBS, NOBS])
    func = {
        "test_cov": lambda cov: multivariate.test_cov(cov, NOBS, np.eye(3)),
        "test_cov_spherical": lambda cov: multivariate.test_cov_spherical(cov, NOBS),
        "test_cov_diagonal": lambda cov: multivariate.test_cov_diagonal(cov, NOBS),
        "test_cov_blockdiagonal": lambda cov: multivariate.test_cov_blockdiagonal(
            cov, NOBS, [1, 2]
        ),
    }[which]
    return func(cast(cov))


def _arima_gls(cast, which):
    endog, exog, _, _ = _data()
    args = {"endog": endog, "exog": exog[:, 1:]}
    args[which] = cast(args[which])
    return arima_gls(*args.values(), order=(1, 0, 0))


def _copula(cast, method):
    dist = CopulaDistribution(GaussianCopula(corr=0.5), [stats.norm, stats.norm])
    return getattr(dist, method)(cast(_multivariate()[:, :2]))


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
    if which == "StratifiedTable array":
        # a 2x2xn array, not a list of tables
        return sm.stats.StratifiedTable(
            cast(np.dstack([counts[:2, :2], counts[2:, 2:]]))
        )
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



def _ate_ipw(cast):
    endog, exog, _, _ = _data()
    treated = (exog[:, 1] > 0).astype(float)
    return ate_ipw(cast(endog), treated, np.full(NOBS, 0.5))


def _mixture(cast, method):
    kwargs = ({"loc": -1.0}, {"loc": 1.0})
    func = getattr(MixtureDistribution(), method)
    return func(cast(_data()[0]), [0.4, 0.6], [stats.norm, stats.norm], kwargs=kwargs)


def _kernel_density(cast, which):
    endog = _data()[0]
    if which == "xs":
        return Gaussian(h=0.5).density(cast(endog), 0.3)
    return Gaussian(h=0.5).density(endog, cast(endog[:10]))


def _multivariate_kernel(cast, which):
    kernel = GaussianMultivariateKernel()
    kernel.set_bandwidth(np.array([0.5, 0.8]))
    data = _multivariate()[:, :2]
    if which == "x":
        return kernel.call(cast(data[0]), data)
    return kernel.call(data[0], cast(data))


def _corr_nearest_factor(cast):
    corr = np.corrcoef(_multivariate(), rowvar=False)
    # trial steps of the optimizer can overflow in float32, as for real float32
    # input, and are rejected; the result is unaffected
    with np.errstate(over="ignore"):
        return corr_nearest_factor(cast(corr), 1, rng=0)


LOADINGS = np.array(
    [[0.8, 0.1], [0.7, 0.2], [0.6, 0.3], [0.2, 0.7], [0.1, 0.8], [0.3, 0.6]]
)
TARGET = np.array(
    [[1.0, 0.0], [1.0, 0.0], [1.0, 0.0], [0.0, 1.0], [0.0, 1.0], [0.0, 1.0]]
)
PROBS = np.array([[0.2, 0.3, 0.5], [0.1, 0.6, 0.3], [0.4, 0.4, 0.2]])


def _pvals():
    return np.linspace(0.001, 0.3, 20)


def _contrast(cast, which):
    design = _data()[1]
    term = design[:, 1]
    if which == "term":
        return Contrast(cast(term), design).contrast_matrix
    return Contrast(term, cast(design)).contrast_matrix


def _wald_noncent(cast, which):
    params = np.array([1.0, 0.5, 0.2])
    cov_params = np.diag([0.1, 0.2, 0.3]) + 0.01
    r_matrix = np.eye(3)[1:]
    if which == "params":
        return wald_test_noncent_generic(cast(params), r_matrix, None, cov_params)
    return wald_test_noncent_generic(params, r_matrix, None, cast(cov_params))


def _factored_psd(cast, which):
    diag = np.array([1.0, 2.0, 3.0, 1.0, 2.0, 3.0])
    if which == "diag":
        matrix = FactoredPSDMatrix(cast(diag), LOADINGS)
    else:
        matrix = FactoredPSDMatrix(diag, cast(LOADINGS))
    return matrix.to_matrix(), matrix.logdet()


def _rv_discrete_float(cast, which):
    xk = np.sort(_data()[2][:40].reshape(10, 4), axis=1)
    pk = np.tile([0.1, 0.2, 0.3, 0.4], (10, 1))
    if which == "xk":
        dist = rv_discrete_float(cast(xk), pk)
    else:
        dist = rv_discrete_float(xk, cast(pk))
    return dist.mean(), dist.var()


def _two_samples(cast, func, which):
    endog = _data()[0]
    other = endog[:40] + 0.3
    if which == "x1":
        return func(cast(endog), other)
    return func(endog, cast(other))


def _trimmed_mean(cast):
    trimmed = TrimmedMean(cast(_data()[0]), 0.1)
    return trimmed.mean_trimmed, trimmed.var_winsorized, trimmed.std_mean_trimmed


def _step_function(cast):
    # complex values ``y`` are allowed, so only the breakpoints are checked
    func = StepFunction(cast(np.arange(10.0)), np.linspace(0.1, 1.0, 10))
    return func, func(np.array([0.5, 3.2, 8.7]))


def _ecdf(cast):
    ecdf = ECDF(cast(_data()[0]))
    return ecdf, ecdf(_data()[0])


def _ecdf_discrete(cast, which):
    x = np.array([1.0, 2.0, 3.0, 5.0])
    freq_weights = np.array([2.0, 3.0, 1.0, 4.0])
    if which == "x":
        ecdf = ECDFDiscrete(cast(x), freq_weights)
    else:
        ecdf = ECDFDiscrete(x, cast(freq_weights))
    return ecdf, ecdf(np.array([1.5, 3.0, 4.0]))


def _bernstein(cast):
    cdf_grid = stats.beta.cdf(np.linspace(0, 1, 11), 2, 3)
    dist = BernsteinDistributionUV(cast(cdf_grid))
    points = np.array([0.2, 0.5, 0.8])
    return dist.cdf(points), dist.pdf(points)


def _cum_incidence(cast):
    status = np.tile([0, 1, 2], NOBS // 3)
    return CumIncidenceRight(cast(_data()[2]), status)


def _asymmetric_kernel(cast, kernel, which):
    # in (0, 1), the support of the beta kernels
    sample = _data()[2] - 1.0
    x = np.array([[0.3], [0.6]])
    if which == "x":
        return kernel(cast(x), sample, 0.1)
    return kernel(x, cast(sample), 0.1)


def _combine_effects(cast, which):
    # five studies
    effect = np.array([0.2, 0.5, 0.1, 0.4, 0.3])
    variance = np.array([0.01, 0.02, 0.015, 0.03, 0.02])
    if which == "effect":
        res = combine_effects(cast(effect), variance)
    else:
        res = combine_effects(effect, cast(variance))
    return res.summary_frame().to_numpy(), res.test_homogeneity().pvalue


def _scalar_call(cast, func, kwargs, name):
    # An array is cast as it is. A scalar of complex128 or float64 is passed as
    # a Python scalar and one of complex64 or float32 as a NumPy scalar, so that
    # both kinds of scalars are tested.
    kwargs = dict(kwargs)
    value = cast(np.asarray(kwargs[name]))
    if value.ndim == 0:
        python = value.dtype in (np.complex128, np.float64)
        value = value.item() if python else value[()]
    kwargs[name] = value
    return func(**kwargs)


def _not_psd_corr():
    # a symmetric matrix with unit diagonal and a negative eigenvalue, so that
    # the nearest correlation matrix differs from it
    return np.array([[1.0, 0.9, -0.6], [0.9, 1.0, 0.4], [-0.6, 0.4, 1.0]])


def _cov():
    return np.cov(_multivariate(), rowvar=False)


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
    "StratifiedTable tables array": (
        "tables",
        lambda c: _tables(c, "StratifiedTable array"),
    ),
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
    "ProcessMLE exog_scale": ("exog_scale", lambda c: _process_mle(c, "exog_scale")),
    "ProcessMLE exog_smooth": (
        "exog_smooth",
        lambda c: _process_mle(c, "exog_smooth"),
    ),
    "ProcessMLE exog_noise": ("exog_noise", lambda c: _process_mle(c, "exog_noise")),
    "OLS.predict exog": (
        "exog",
        lambda c: sm.OLS(*_data()[:2]).fit().predict(c(_data()[1])),
    ),
    "OLS.from_formula data": (
        "data",
        lambda c: sm.OLS.from_formula(
            "y ~ x", data=pd.DataFrame({"y": c(_data()[0]), "x": _data()[1][:, 1]})
        ),
    ),
    "SurvfuncRight time": ("time", lambda c: _survfunc(c, "time")),
    "SurvfuncRight status": ("status", lambda c: _survfunc(c, "status")),
    "SurvfuncRight freq_weights": (
        "freq_weights",
        lambda c: _survfunc(c, "freq_weights"),
    ),
    "burg endog": ("endog", lambda c: burg(c(_data()[0]), ar_order=2)),
    "durbin_levinson endog": (
        "endog",
        lambda c: durbin_levinson(c(_data()[0]), ar_order=2),
    ),
    "arima gls endog": ("endog", lambda c: _arima_gls(c, "endog")),
    "arima gls exog": ("exog", lambda c: _arima_gls(c, "exog")),
    "hannan_rissanen endog": (
        "endog",
        lambda c: hannan_rissanen(
            c(_data()[0]), ar_order=1, ma_order=1, unbiased=False
        ),
    ),
    "innovations endog": ("endog", lambda c: innovations(c(_data()[0]), ma_order=2)),
    "innovations_mle endog": (
        "endog",
        lambda c: innovations_mle(c(_data()[0]), order=(1, 0, 0)),
    ),
    "arima statespace endog": (
        "endog",
        lambda c: statespace(c(_data()[0]), order=(1, 0, 0)),
    ),
    "arima statespace exog": (
        "exog",
        lambda c: statespace(_data()[0], exog=c(_data()[1][:, 1]), order=(1, 0, 0)),
    ),
    "arima yule_walker endog": (
        "endog",
        lambda c: arima_yule_walker(c(_data()[0]), ar_order=2),
    ),
    "group_sums x": ("x", lambda c: group_sums(c(_data()[1]), _groups())),
    "het_goldfeldquandt y": (
        "y",
        lambda c: het_goldfeldquandt(c(_data()[0]), _data()[1], result_object=True),
    ),
    "het_goldfeldquandt x": (
        "x",
        lambda c: het_goldfeldquandt(_data()[0], c(_data()[1]), result_object=True),
    ),
    "cov_ogk data": ("data", lambda c: cov_ogk(c(_multivariate()))),
    "CovDetMCD data": ("data", lambda c: CovDetMCD(c(_multivariate())).fit(h=40)),
    "CovDetS data": ("data", lambda c: CovDetS(c(_multivariate())).fit()),
    "CovDetMM data": ("data", lambda c: CovDetMM(c(_multivariate())).fit()),
    "CovM data": ("data", lambda c: CovM(c(_multivariate())).fit()),
    "cov_weighted data": (
        "data",
        lambda c: cov_weighted(c(_multivariate()), _data()[2]),
    ),
    "robust median x": ("x", lambda c: median(c(_multivariate()))),
    "scale_trimmed data": ("data", lambda c: scale_trimmed(c(_data()[0]), 0.1)),
    "cov_nearest cov": ("cov", lambda c: cov_nearest(c(_cov()))),
    "cov_nearest_factor_homog cov": (
        "cov",
        lambda c: cov_nearest_factor_homog(c(_cov()), 1, rng=0),
    ),
    "corr_nearest_factor corr": ("corr", _corr_nearest_factor),
    "cov2corr cov": ("cov", lambda c: cov2corr(c(_cov()))),
    "GaussianMultivariateKernel.call x": ("x", lambda c: _multivariate_kernel(c, "x")),
    "GaussianMultivariateKernel.call loc": (
        "loc",
        lambda c: _multivariate_kernel(c, "loc"),
    ),
    "S_white_simple x": ("x", lambda c: S_white_simple(c(_multivariate()))),
    "S_hac_simple x": ("x", lambda c: S_hac_simple(c(_multivariate()), nlags=2)),
    "S_nw_panel xw": (
        "xw",
        lambda c: S_nw_panel(
            c(_multivariate()),
            np.array([1.0, 0.5]),
            [(start, start + 9) for start in range(0, NOBS, 10)],
        ),
    ),
    "sumofsq x": ("x", lambda c: sumofsq(c(_multivariate()))),
    "BoxCox.transform_boxcox x": (
        "x",
        lambda c: BoxCox().transform_boxcox(c(_data()[2])),
    ),
    "BoxCox.untransform_boxcox x": (
        "x",
        lambda c: BoxCox().untransform_boxcox(c(_data()[2]), 0.5),
    ),
    "ate_ipw endog": ("endog", _ate_ipw),
    "MixtureDistribution.pdf x": ("x", lambda c: _mixture(c, "pdf")),
    "MixtureDistribution.cdf x": ("x", lambda c: _mixture(c, "cdf")),
    "Gaussian.density xs": ("xs", lambda c: _kernel_density(c, "xs")),
    "Gaussian.density x": ("x", lambda c: _kernel_density(c, "x")),
    "fdrcorrection pvals": ("pvals", lambda c: fdrcorrection(c(_pvals()))),
    "fdrcorrection_twostage pvals": (
        "pvals",
        lambda c: fdrcorrection_twostage(c(_pvals())),
    ),
    "Contrast term": ("term", lambda c: _contrast(c, "term")),
    "Contrast design": ("design", lambda c: _contrast(c, "design")),
    "wald_test_noncent_generic params": (
        "params",
        lambda c: _wald_noncent(c, "params"),
    ),
    "wald_test_noncent_generic cov_params": (
        "cov_params",
        lambda c: _wald_noncent(c, "cov_params"),
    ),
    "procrustes A": ("A", lambda c: procrustes(c(LOADINGS), TARGET)),
    "procrustes H": ("H", lambda c: procrustes(LOADINGS, c(TARGET))),
    "target_rotation A": ("A", lambda c: target_rotation(c(LOADINGS), TARGET)),
    "target_rotation H": ("H", lambda c: target_rotation(LOADINGS, c(TARGET))),
    "rotate_factors A": ("A", lambda c: rotate_factors(c(LOADINGS), "varimax")),
    "FactoredPSDMatrix diag": ("diag", lambda c: _factored_psd(c, "diag")),
    "FactoredPSDMatrix root": ("root", lambda c: _factored_psd(c, "root")),
    "rv_discrete_float xk": ("xk", lambda c: _rv_discrete_float(c, "xk")),
    "rv_discrete_float pk": ("pk", lambda c: _rv_discrete_float(c, "pk")),
    "prob_larger_ordinal_choice prob": (
        "prob",
        lambda c: diagnostic_gen.prob_larger_ordinal_choice(c(PROBS)),
    ),
    "prob_larger_2ordinal probs1": (
        "probs1",
        lambda c: diagnostic_gen.prob_larger_2ordinal(c(PROBS[0]), PROBS[1]),
    ),
    "prob_larger_2ordinal probs2": (
        "probs2",
        lambda c: diagnostic_gen.prob_larger_2ordinal(PROBS[0], c(PROBS[1])),
    ),
    "cov_multinomial probs": (
        "probs",
        lambda c: diagnostic_gen.cov_multinomial(c(PROBS)),
    ),
    "var_multinomial probs": (
        "probs",
        lambda c: diagnostic_gen.var_multinomial(c(PROBS)),
    ),
    "ztest x1": ("x1", lambda c: _two_samples(c, ztest, "x1")),
    "ztest x2": ("x2", lambda c: _two_samples(c, ztest, "x2")),
    "zconfint x1": ("x1", lambda c: _two_samples(c, zconfint, "x1")),
    "zconfint x2": ("x2", lambda c: _two_samples(c, zconfint, "x2")),
    "ztost x1": ("x1", lambda c: ztost(c(_data()[0]), -0.5, 0.5)),
    "trim_mean a": ("a", lambda c: trim_mean(c(_data()[0]), 0.1)),
    "TrimmedMean data": ("data", _trimmed_mean),
    "lilliefors x": ("x", lambda c: lilliefors(c(_data()[0]))),
    "scale_tau data": ("data", lambda c: scale_tau(c(_data()[0]))),
    "se_cov cov": ("cov", lambda c: se_cov(c(_cov()))),
    "corr_quadrant data": ("data", lambda c: corr_quadrant(c(_multivariate()))),
    "StepFunction x": ("x", _step_function),
    "ECDF x": ("x", _ecdf),
    "ECDFDiscrete x": ("x", lambda c: _ecdf_discrete(c, "x")),
    "ECDFDiscrete freq_weights": (
        "freq_weights",
        lambda c: _ecdf_discrete(c, "freq_weights"),
    ),
    "BernsteinDistributionUV cdf_grid": ("cdf_grid", _bernstein),
    "estimate_location a": (
        "a",
        lambda c: estimate_location(c(_data()[0]), scale=1.0),
    ),
    "CumIncidenceRight time": ("time", _cum_incidence),
    "combine_effects effect": ("effect", lambda c: _combine_effects(c, "effect")),
    "combine_effects variance": (
        "variance",
        lambda c: _combine_effects(c, "variance"),
    ),
    "corr_nearest corr": ("corr", lambda c: corr_nearest(c(_not_psd_corr()))),
    "corr_clipped corr": ("corr", lambda c: corr_clipped(c(_not_psd_corr()))),
    "DescStatUV endog": (
        "endog",
        lambda c: DescStatUV(c(_data()[0])).test_mean(1.0, result_object=True),
    ),
    "Description data": ("data", lambda c: Description(c(_data()[0])).frame),
    "test_chisquare_binning counts": (
        "counts",
        lambda c: _chisquare_binning(c, "counts"),
    ),
    "test_chisquare_binning expected": (
        "expected",
        lambda c: _chisquare_binning(c, "expected"),
    ),
    "distance_statistics x": (
        "x",
        lambda c: distance_statistics(c(_data()[1][:, 1]), _data()[0]),
    ),
    "distance_statistics y": (
        "y",
        lambda c: distance_statistics(_data()[1][:, 1], c(_data()[0])),
    ),
    "test_cov cov": ("cov", lambda c: _cov_tests(c, "test_cov")),
    "test_cov cov_null": ("cov_null", lambda c: _cov_tests(c, "cov_null")),
    "test_cov_spherical cov": ("cov", lambda c: _cov_tests(c, "test_cov_spherical")),
    "test_cov_diagonal cov": ("cov", lambda c: _cov_tests(c, "test_cov_diagonal")),
    "test_cov_blockdiagonal cov": (
        "cov",
        lambda c: _cov_tests(c, "test_cov_blockdiagonal"),
    ),
    "test_cov_oneway cov_list": ("cov_list", lambda c: _cov_tests(c, "cov_list")),
    "anova_generic means": (
        "means",
        lambda c: anova_generic(c([1.0, 1.2, 0.9]), [1.0, 1.1, 0.8], [20, 20, 20]),
    ),
    "anova_generic variances": (
        "variances",
        lambda c: anova_generic([1.0, 1.2, 0.9], c([1.0, 1.1, 0.8]), [20, 20, 20]),
    ),
    "anova_oneway data": (
        "data",
        lambda c: anova_oneway([c(_data()[0][:30]), _data()[0][30:]]),
    ),
    "test_scale_oneway data": (
        "data",
        lambda c: oneway.test_scale_oneway([c(_data()[0][:30]), _data()[0][30:]]),
    ),
    "equivalence_scale_oneway data": (
        "data",
        lambda c: oneway.equivalence_scale_oneway(
            [c(_data()[0][:30]), _data()[0][30:]], 0.5
        ),
    ),
    "AnovaRM data": ("data", _anova_rm),
    "DescrStatsW data": (
        "data",
        lambda c: DescrStatsW(c(_data()[0])).ttest_mean(1.0),
    ),
    "get_knots_bsplines x": (
        "x",
        lambda c: get_knots_bsplines(c(_data()[1][:, 1]), df=6),
    ),
    "UnivariateCubicCyclicSplines x": (
        "x",
        lambda c: UnivariateCubicCyclicSplines(c(_data()[1][:, 1]), df=6),
    ),
    "UnivariatePolynomialSmoother x": (
        "x",
        lambda c: UnivariatePolynomialSmoother(c(_data()[1][:, 1]), degree=3),
    ),
    "CopulaDistribution.cdf y": ("y", lambda c: _copula(c, "cdf")),
    "CopulaDistribution.pdf y": ("y", lambda c: _copula(c, "pdf")),
    "CopulaDistribution.logpdf y": ("y", lambda c: _copula(c, "logpdf")),
    "PoissonDiagnostic exog_infl": (
        "exog_infl",
        lambda c: PoissonDiagnostic(
            sm.Poisson(_data()[3], _data()[1]).fit(disp=0)
        ).test_poisson_zeroinflation(method="broek", exog_infl=c(_data()[1])),
    ),
    "ceres_resids cond_means": (
        "cond_means",
        lambda c: ceres_resids(
            sm.OLS(_data()[0], _multivariate()).fit(),
            1,
            cond_means=c(_multivariate()[:, 1:2] ** 2),
        ),
    ),
}
CASES.update(
    {
        f"{kernel.__name__} {which}": (
            which,
            functools.partial(_asymmetric_kernel, kernel=kernel, which=which),
        )
        for kernels in (kernel_dict_pdf, kernel_dict_cdf)
        for kernel in kernels.values()
        for which in ("x", "sample")
    }
)
# Counts, sample sizes, rates, proportions, effect sizes and the settings of
# tests computed from them: one valid call each, and the arguments to cast
SCALAR_CALLS = {
    "test_proportions_2indep": (
        proportion.test_proportions_2indep,
        dict(count1=30.0, nobs1=100.0, count2=45.0, nobs2=110.0, value=-0.05),
        ["count1", "nobs1", "count2", "nobs2", "value"],
    ),
    "score_test_proportions_2indep": (
        proportion.score_test_proportions_2indep,
        dict(count1=30.0, nobs1=100.0, count2=45.0, nobs2=110.0, value=-0.05),
        ["count1", "nobs1", "count2", "nobs2", "value"],
    ),
    "tost_proportions_2indep": (
        proportion.tost_proportions_2indep,
        dict(count1=30.0, nobs1=100.0, count2=45.0, nobs2=110.0, low=-0.2, upp=0.2),
        ["count1", "nobs1", "count2", "nobs2", "low", "upp"],
    ),
    "confint_proportions_2indep": (
        proportion.confint_proportions_2indep,
        dict(count1=30.0, nobs1=100.0, count2=45.0, nobs2=110.0, alpha=0.1),
        ["count1", "nobs1", "count2", "nobs2", "alpha"],
    ),
    "power_proportions_2indep": (
        proportion.power_proportions_2indep,
        dict(diff=0.1, prop2=0.4, nobs1=100.0, ratio=1.5, alpha=0.05, value=0.0),
        ["diff", "prop2", "nobs1", "ratio", "alpha", "value"],
    ),
    "samplesize_proportions_2indep_onetail": (
        proportion.samplesize_proportions_2indep_onetail,
        dict(diff=0.1, prop2=0.4, power=0.8, ratio=1.5, alpha=0.05, value=0.0),
        ["diff", "prop2", "power", "ratio", "alpha", "value"],
    ),
    "proportion_effectsize": (
        proportion.proportion_effectsize,
        dict(prop1=0.3, prop2=0.4),
        ["prop1", "prop2"],
    ),
    "proportion_confint": (
        proportion.proportion_confint,
        dict(count=30.0, nobs=100.0, alpha=0.1),
        ["alpha"],
    ),
    "proportions_ztest": (
        proportion.proportions_ztest,
        dict(count=30.0, nobs=100.0, value=0.4),
        ["count", "nobs", "value"],
    ),
    "binom_test": (
        proportion.binom_test,
        dict(count=30.0, nobs=100.0, prop=0.4),
        ["count", "nobs", "prop"],
    ),
    "binom_test_reject_interval": (
        proportion.binom_test_reject_interval,
        dict(value=0.4, nobs=100.0, alpha=0.05),
        ["value", "nobs", "alpha"],
    ),
    "binom_tost": (
        proportion.binom_tost,
        dict(count=30.0, nobs=100.0, low=0.2, upp=0.4),
        ["count", "nobs", "low", "upp"],
    ),
    "binom_tost_reject_interval": (
        proportion.binom_tost_reject_interval,
        dict(low=0.2, upp=0.4, nobs=100.0, alpha=0.05),
        ["low", "upp", "nobs", "alpha"],
    ),
    "power_binom_tost": (
        proportion.power_binom_tost,
        dict(low=0.2, upp=0.4, nobs=100.0, p_alt=0.3, alpha=0.05),
        ["low", "upp", "nobs", "p_alt", "alpha"],
    ),
    "power_ztost_prop": (
        proportion.power_ztost_prop,
        dict(
            low=0.2,
            upp=0.4,
            nobs=100.0,
            p_alt=0.3,
            alpha=0.05,
            variance_prop=0.3,
            continuity=1,
            nested_limits=False,
        ),
        ["low", "upp", "nobs", "p_alt", "alpha", "variance_prop"],
    ),
    "proportions_chisquare": (
        proportion.proportions_chisquare,
        # float32 nobs * value must be exact for the check of the sums in scipy
        dict(count=30.0, nobs=100.0, value=0.5),
        ["count", "nobs", "value"],
    ),
    "std_prop": (proportion.std_prop, dict(prop=0.3, nobs=100.0), ["prop", "nobs"]),
    "proportions_ztost": (
        proportion.proportions_ztost,
        dict(count=30.0, nobs=100.0, low=0.2, upp=0.4),
        ["count", "nobs", "low", "upp"],
    ),
    "confint_proportions_paired": (
        proportion.confint_proportions_paired,
        dict(table=[[20.0, 15.0], [5.0, 60.0]], alpha=0.1),
        ["alpha"],
    ),
    "multinomial_proportions_confint": (
        proportion.multinomial_proportions_confint,
        dict(counts=[20.0, 35.0, 45.0], alpha=0.1),
        ["alpha"],
    ),
    "proportions_chisquare_allpairs": (
        proportion.proportions_chisquare_allpairs,
        dict(count=[20.0, 35.0, 45.0], nobs=[100.0, 110.0, 120.0]),
        ["count", "nobs"],
    ),
    "proportions_chisquare_pairscontrol": (
        proportion.proportions_chisquare_pairscontrol,
        dict(count=[20.0, 35.0, 45.0], nobs=[100.0, 110.0, 120.0]),
        ["count", "nobs"],
    ),
    "test_poisson_2indep": (
        rates.test_poisson_2indep,
        dict(count1=30.0, exposure1=100.0, count2=45.0, exposure2=110.0, value=0.9),
        ["count1", "exposure1", "count2", "exposure2", "value"],
    ),
    "tost_poisson_2indep": (
        rates.tost_poisson_2indep,
        dict(
            count1=30.0, exposure1=100.0, count2=45.0, exposure2=110.0, low=0.6, upp=1.5
        ),
        ["count1", "exposure1", "count2", "exposure2", "low", "upp"],
    ),
    "nonequivalence_poisson_2indep": (
        rates.nonequivalence_poisson_2indep,
        dict(
            count1=30.0, exposure1=100.0, count2=45.0, exposure2=110.0, low=0.9, upp=1.1
        ),
        ["count1", "exposure1", "count2", "exposure2", "low", "upp"],
    ),
    "confint_poisson_2indep": (
        rates.confint_poisson_2indep,
        dict(count1=30.0, exposure1=100.0, count2=45.0, exposure2=110.0, alpha=0.1),
        ["count1", "exposure1", "count2", "exposure2", "alpha"],
    ),
    "etest_poisson_2indep": (
        rates.etest_poisson_2indep,
        dict(count1=30.0, exposure1=100.0, count2=45.0, exposure2=110.0, value=0.9),
        ["count1", "exposure1", "count2", "exposure2", "value"],
    ),
    "power_poisson_ratio_2indep": (
        rates.power_poisson_ratio_2indep,
        dict(
            rate1=0.3,
            rate2=0.4,
            nobs1=100.0,
            exposure=2.0,
            value=1.1,
            alpha=0.05,
            dispersion=1.2,
        ),
        ["rate1", "rate2", "nobs1", "exposure", "value", "alpha", "dispersion"],
    ),
    "power_poisson_diff_2indep": (
        rates.power_poisson_diff_2indep,
        dict(rate1=0.3, rate2=0.4, nobs1=100.0, alpha=0.05, value=0.02),
        ["rate1", "rate2", "nobs1", "alpha", "value"],
    ),
    "power_equivalence_poisson_2indep": (
        rates.power_equivalence_poisson_2indep,
        dict(
            rate1=5.0,
            rate2=5.2,
            nobs1=100.0,
            low=0.8,
            upp=1.25,
            exposure=2.0,
            alpha=0.05,
            dispersion=1.2,
        ),
        ["rate1", "rate2", "nobs1", "low", "upp", "exposure", "alpha", "dispersion"],
    ),
    "power_negbin_ratio_2indep": (
        rates.power_negbin_ratio_2indep,
        dict(
            rate1=0.3,
            rate2=0.4,
            nobs1=100.0,
            exposure=2.0,
            value=1.1,
            alpha=0.05,
            dispersion=0.2,
        ),
        ["rate1", "rate2", "nobs1", "exposure", "value", "alpha", "dispersion"],
    ),
    "power_equivalence_neginb_2indep": (
        rates.power_equivalence_neginb_2indep,
        dict(
            rate1=5.0,
            rate2=5.2,
            nobs1=100.0,
            low=0.8,
            upp=1.25,
            exposure=2.0,
            alpha=0.05,
            dispersion=0.2,
        ),
        ["rate1", "rate2", "nobs1", "low", "upp", "exposure", "alpha", "dispersion"],
    ),
    "confint_poisson": (
        rates.confint_poisson,
        dict(count=30.0, exposure=100.0, alpha=0.1, method="score"),
        ["count", "exposure", "alpha"],
    ),
    "test_poisson": (
        rates.test_poisson,
        dict(count=30.0, nobs=100.0, value=0.4, method="score", dispersion=1.2),
        ["count", "nobs", "value", "dispersion"],
    ),
    "confint_quantile_poisson": (
        rates.confint_quantile_poisson,
        dict(
            count=30.0,
            exposure=100.0,
            prob=0.9,
            exposure_new=2.0,
            alpha=0.1,
            method="exact-c",
        ),
        ["count", "exposure", "prob", "exposure_new", "alpha"],
    ),
    "tolerance_int_poisson": (
        rates.tolerance_int_poisson,
        dict(
            count=30.0,
            exposure=100.0,
            prob=0.9,
            exposure_new=2.0,
            alpha=0.1,
            method="score",
        ),
        ["count", "exposure", "prob", "exposure_new", "alpha"],
    ),
    "ncf_cdf": (
        power.ncf_cdf,
        dict(x=2.0, dfn=3.0, dfd=40.0, nc=1.5),
        ["x", "dfn", "dfd", "nc"],
    ),
    "ncf_ppf": (
        power.ncf_ppf,
        dict(q=0.4, dfn=3.0, dfd=40.0, nc=1.5),
        ["q", "dfn", "dfd", "nc"],
    ),
    "ncf_sf": (
        power.ncf_sf,
        dict(x=2.0, dfn=3.0, dfd=40.0, nc=1.5),
        ["x", "dfn", "dfd", "nc"],
    ),
    "nct_cdf": (power.nct_cdf, dict(x=2.0, df=40.0, nc=1.5), ["x", "df", "nc"]),
    "nct_sf": (power.nct_sf, dict(x=2.0, df=40.0, nc=1.5), ["x", "df", "nc"]),
    "normal_power_het": (
        power.normal_power_het,
        dict(diff=0.3, nobs=50.0, alpha=0.05, std_null=1.0, std_alternative=1.2),
        ["diff", "nobs", "alpha", "std_null", "std_alternative"],
    ),
    "normal_sample_size_one_tail": (
        power.normal_sample_size_one_tail,
        dict(diff=0.3, power=0.8, alpha=0.05, std_null=1.0, std_alternative=1.2),
        ["diff", "power", "alpha", "std_null", "std_alternative"],
    ),
    "ttest_power_het": (
        power.ttest_power_het,
        dict(diff=0.3, nobs=50.0, alpha=0.05, std_null=1.0, std_alternative=1.2),
        ["diff", "nobs", "alpha", "std_null", "std_alternative"],
    ),
    "ttest_sample_size_one_tail": (
        power.ttest_sample_size_one_tail,
        dict(diff=0.3, power=0.8, alpha=0.05, std_null=1.0, std_alternative=1.2),
        ["diff", "power", "alpha", "std_null", "std_alternative"],
    ),
    "ttest_power": (
        power.ttest_power,
        dict(effect_size=0.3, nobs=50.0, alpha=0.05, df=45.0),
        ["effect_size", "nobs", "alpha", "df"],
    ),
    "normal_power": (
        power.normal_power,
        dict(effect_size=0.3, nobs=50.0, alpha=0.05, sigma=1.2),
        ["effect_size", "nobs", "alpha", "sigma"],
    ),
    "ftest_anova_power": (
        power.ftest_anova_power,
        dict(effect_size=0.3, nobs=50.0, alpha=0.05, k_groups=3.0, df=45.0),
        ["effect_size", "nobs", "alpha", "k_groups", "df"],
    ),
    "ftest_power": (
        power.ftest_power,
        dict(effect_size=0.3, df2=40.0, df1=3.0, alpha=0.05, ncc=1.0),
        ["effect_size", "df2", "df1", "alpha", "ncc"],
    ),
    "ftest_power_f2": (
        power.ftest_power_f2,
        dict(effect_size=0.1, df_num=3.0, df_denom=40.0, alpha=0.05, ncc=1.0),
        ["effect_size", "df_num", "df_denom", "alpha", "ncc"],
    ),
    "TTestPower.power": (
        power.TTestPower().power,
        dict(effect_size=0.3, nobs=50.0, alpha=0.05, df=45.0),
        ["effect_size", "nobs", "alpha", "df"],
    ),
    "TTestPower.solve_power nobs": (
        power.TTestPower().solve_power,
        dict(effect_size=0.3, nobs=None, alpha=0.05, power=0.8),
        ["effect_size", "alpha", "power"],
    ),
    "TTestPower.solve_power effect_size": (
        power.TTestPower().solve_power,
        dict(effect_size=None, nobs=50.0, alpha=0.05, power=0.8),
        ["nobs"],
    ),
    "TTestIndPower.power": (
        power.TTestIndPower().power,
        dict(effect_size=0.3, nobs1=50.0, alpha=0.05, ratio=1.5, df=120.0),
        ["effect_size", "nobs1", "alpha", "ratio", "df"],
    ),
    "TTestIndPower.solve_power nobs1": (
        power.TTestIndPower().solve_power,
        dict(effect_size=0.3, nobs1=None, alpha=0.05, power=0.8, ratio=1.5),
        ["effect_size", "alpha", "power", "ratio"],
    ),
    "TTestIndPower.solve_power effect_size": (
        power.TTestIndPower().solve_power,
        dict(effect_size=None, nobs1=50.0, alpha=0.05, power=0.8, ratio=1.5),
        ["nobs1"],
    ),
    "NormalIndPower.power": (
        power.NormalIndPower().power,
        dict(effect_size=0.3, nobs1=50.0, alpha=0.05, ratio=1.5),
        ["effect_size", "nobs1", "alpha", "ratio"],
    ),
    "NormalIndPower.solve_power nobs1": (
        power.NormalIndPower().solve_power,
        dict(effect_size=0.3, nobs1=None, alpha=0.05, power=0.8, ratio=1.5),
        ["effect_size", "alpha", "power", "ratio"],
    ),
    "NormalIndPower.solve_power effect_size": (
        power.NormalIndPower().solve_power,
        dict(effect_size=None, nobs1=50.0, alpha=0.05, power=0.8, ratio=1.5),
        ["nobs1"],
    ),
    "FTestAnovaPower.power": (
        power.FTestAnovaPower().power,
        dict(effect_size=0.3, nobs=50.0, alpha=0.05, k_groups=3.0),
        ["effect_size", "nobs", "alpha", "k_groups"],
    ),
    "FTestAnovaPower.solve_power nobs": (
        power.FTestAnovaPower().solve_power,
        dict(effect_size=0.3, nobs=None, alpha=0.05, power=0.8, k_groups=3.0),
        ["effect_size", "alpha", "power", "k_groups"],
    ),
    "FTestAnovaPower.solve_power effect_size": (
        power.FTestAnovaPower().solve_power,
        dict(effect_size=None, nobs=50.0, alpha=0.05, power=0.8, k_groups=3.0),
        ["nobs"],
    ),
    "FTestPower.power": (
        power.FTestPower().power,
        dict(effect_size=0.3, df_num=3.0, df_denom=40.0, alpha=0.05, ncc=1.0),
        ["effect_size", "df_num", "df_denom", "alpha", "ncc"],
    ),
    "FTestPower.solve_power alpha": (
        power.FTestPower().solve_power,
        dict(
            effect_size=0.3, df_num=3.0, df_denom=40.0, alpha=None, power=0.8, ncc=1.0
        ),
        ["effect_size", "df_num", "df_denom", "power", "ncc"],
    ),
    "FTestPower.solve_power effect_size": (
        power.FTestPower().solve_power,
        dict(
            effect_size=None, df_num=3.0, df_denom=40.0, alpha=0.05, power=0.8, ncc=1.0
        ),
        ["alpha"],
    ),
    "FTestPowerF2.power": (
        power.FTestPowerF2().power,
        dict(effect_size=0.1, df_num=3.0, df_denom=40.0, alpha=0.05, ncc=1.0),
        ["effect_size", "df_num", "df_denom", "alpha", "ncc"],
    ),
    "FTestPowerF2.solve_power alpha": (
        power.FTestPowerF2().solve_power,
        dict(
            effect_size=0.1, df_num=3.0, df_denom=40.0, alpha=None, power=0.8, ncc=1.0
        ),
        ["effect_size", "df_num", "df_denom", "power", "ncc"],
    ),
    "FTestPowerF2.solve_power effect_size": (
        power.FTestPowerF2().solve_power,
        dict(
            effect_size=None, df_num=3.0, df_denom=40.0, alpha=0.05, power=0.8, ncc=1.0
        ),
        ["alpha"],
    ),
    "GofChisquarePower.power": (
        power.GofChisquarePower().power,
        dict(effect_size=0.3, nobs=50.0, alpha=0.05, n_bins=4.0),
        ["alpha"],
    ),
    "GofChisquarePower.solve_power nobs": (
        power.GofChisquarePower().solve_power,
        dict(effect_size=0.3, nobs=None, alpha=0.05, power=0.8, n_bins=4.0),
        ["alpha", "power"],
    ),
    "chisquare_power": (
        gof.chisquare_power,
        dict(effect_size=0.3, nobs=50.0, n_bins=4.0, alpha=0.05),
        ["alpha"],
    ),
    "chisquare_effectsize": (
        gof.chisquare_effectsize,
        dict(probs0=[0.2, 0.3, 0.5], probs1=[0.25, 0.25, 0.5]),
        ["probs0", "probs1"],
    ),
    "samplesize_rank_compare_onetail": (
        nonparametric.samplesize_rank_compare_onetail,
        dict(
            synthetic_sample=[1.2, 3.4, 2.2, 5.1, 0.7],
            reference_sample=[2.1, 1.1, 0.4, 3.3],
            alpha=0.05,
            power=0.8,
            nobs_ratio=1.5,
        ),
        ["synthetic_sample", "reference_sample", "alpha", "power", "nobs_ratio"],
    ),
    "cohensd2problarger": (nonparametric.cohensd2problarger, dict(d=0.4), ["d"]),
    "rank_compare_2ordinal": (
        nonparametric.rank_compare_2ordinal,
        dict(count1=[5.0, 10.0, 15.0], count2=[8.0, 12.0, 6.0]),
        ["count1", "count2"],
    ),
    "anova_generic nobs": (
        oneway.anova_generic,
        dict(means=[1.0, 1.5, 2.2], variances=[1.0, 1.3, 0.8], nobs=[20.0, 25.0, 30.0]),
        ["nobs"],
    ),
    "confint_effectsize_oneway": (
        oneway.confint_effectsize_oneway,
        dict(f_stat=3.5, df=(2.0, 60.0), alpha=0.1, nobs=63.0),
        ["f_stat", "df", "alpha", "nobs"],
    ),
    "confint_noncentrality": (
        oneway.confint_noncentrality,
        dict(f_stat=3.5, df=(2.0, 60.0), alpha=0.1),
        ["f_stat", "df", "alpha"],
    ),
    "convert_effectsize_fsqu f2": (
        oneway.convert_effectsize_fsqu,
        dict(f2=0.2),
        ["f2"],
    ),
    "convert_effectsize_fsqu eta2": (
        oneway.convert_effectsize_fsqu,
        dict(eta2=0.2),
        ["eta2"],
    ),
    "effectsize_oneway": (
        oneway.effectsize_oneway,
        dict(means=[1.0, 1.5, 2.2], vars_=[1.0, 1.3, 0.8], nobs=[20.0, 25.0, 30.0]),
        ["means", "vars_", "nobs"],
    ),
    "equivalence_oneway_generic": (
        oneway.equivalence_oneway_generic,
        dict(
            f_stat=1.5,
            n_groups=3.0,
            nobs=np.array([25.0, 25.0, 25.0]),
            equiv_margin=0.5,
            df=(2.0, 72.0),
            alpha=0.05,
        ),
        ["f_stat", "n_groups", "nobs", "equiv_margin", "df", "alpha"],
    ),
    "f2_to_wellek": (
        oneway.f2_to_wellek,
        dict(f2=0.2, n_groups=3.0),
        ["f2", "n_groups"],
    ),
    "fstat_to_wellek": (
        oneway.fstat_to_wellek,
        dict(f_stat=3.5, n_groups=3.0, nobs_mean=25.0),
        ["f_stat", "n_groups", "nobs_mean"],
    ),
    "wellek_to_f2": (
        oneway.wellek_to_f2,
        dict(eps=0.5, n_groups=3.0),
        ["eps", "n_groups"],
    ),
    "power_equivalence_oneway": (
        oneway.power_equivalence_oneway,
        dict(
            f2_alt=0.05,
            equiv_margin=0.5,
            nobs_t=75.0,
            n_groups=3.0,
            df=(2.0, 72.0),
            alpha=0.05,
        ),
        ["f2_alt", "equiv_margin", "nobs_t", "n_groups", "df", "alpha"],
    ),
    "effectsize_2proportions": (
        meta_analysis.effectsize_2proportions,
        dict(
            count1=[20.0, 30.0],
            nobs1=[100.0, 110.0],
            count2=[25.0, 40.0],
            nobs2=[100.0, 120.0],
        ),
        ["count1", "nobs1", "count2", "nobs2"],
    ),
    "effectsize_smd": (
        meta_analysis.effectsize_smd,
        dict(
            mean1=[1.0, 1.2],
            sd1=[0.5, 0.6],
            nobs1=[20.0, 30.0],
            mean2=[0.8, 1.1],
            sd2=[0.4, 0.7],
            nobs2=[25.0, 35.0],
        ),
        ["mean1", "sd1", "nobs1", "mean2", "sd2", "nobs2"],
    ),
}


def _weightstats_data():
    rng = np.random.default_rng(1219)
    x1 = rng.normal(0.0, 1.0, size=40)
    x2 = rng.normal(0.4, 1.2, size=35)
    # paired with x1
    x3 = x1 + rng.normal(0.2, 0.5, size=40)
    return x1, x2, x3


_WS_X1, _WS_X2, _WS_X3 = _weightstats_data()
_DESCR = DescrStatsW(_WS_X1)
_COMPARE = CompareMeans.from_data(_WS_X1, _WS_X2)


def _compare_means_summary(**kwargs):
    # the numbers of the table, whose cells are text; a complex number such as
    # "-0.6789+0.0000j" cannot be read as a float
    table = _COMPARE.summary(**kwargs)
    return np.array([float(cell) for cell in table.data[1][1:]])


SCALAR_CALLS.update(
    {
        "DescrStatsW.quantile": (
            _DESCR.quantile,
            dict(probs=[0.1, 0.5, 0.9], return_pandas=False),
            ["probs"],
        ),
        "DescrStatsW.tconfint_mean": (
            _DESCR.tconfint_mean,
            dict(alpha=0.05),
            ["alpha"],
        ),
        "DescrStatsW.zconfint_mean": (
            _DESCR.zconfint_mean,
            dict(alpha=0.05),
            ["alpha"],
        ),
        "DescrStatsW.ttest_mean": (_DESCR.ttest_mean, dict(value=0.1), ["value"]),
        "DescrStatsW.ttost_mean": (
            _DESCR.ttost_mean,
            dict(low=-0.5, upp=0.5),
            ["low", "upp"],
        ),
        "DescrStatsW.ztest_mean": (_DESCR.ztest_mean, dict(value=0.1), ["value"]),
        "DescrStatsW.ztost_mean": (
            _DESCR.ztost_mean,
            dict(low=-0.5, upp=0.5),
            ["low", "upp"],
        ),
        "CompareMeans.summary": (
            _compare_means_summary,
            dict(alpha=0.05, value=0.1),
            ["alpha", "value"],
        ),
        "CompareMeans.ttest_ind": (_COMPARE.ttest_ind, dict(value=0.1), ["value"]),
        "CompareMeans.ztest_ind": (_COMPARE.ztest_ind, dict(value=0.1), ["value"]),
        "CompareMeans.tconfint_diff": (
            _COMPARE.tconfint_diff,
            dict(alpha=0.05),
            ["alpha"],
        ),
        "CompareMeans.zconfint_diff": (
            _COMPARE.zconfint_diff,
            dict(alpha=0.05),
            ["alpha"],
        ),
        "CompareMeans.ttost_ind": (
            _COMPARE.ttost_ind,
            dict(low=-0.5, upp=0.5),
            ["low", "upp"],
        ),
        "CompareMeans.ztost_ind": (
            _COMPARE.ztost_ind,
            dict(low=-0.5, upp=0.5),
            ["low", "upp"],
        ),
        "ttest_ind": (ttest_ind, dict(x1=_WS_X1, x2=_WS_X2, value=0.1), ["value"]),
        "ttost_ind": (
            ttost_ind,
            dict(x1=_WS_X1, x2=_WS_X2, low=-0.5, upp=0.5),
            ["low", "upp"],
        ),
        "ttost_paired": (
            ttost_paired,
            dict(x1=_WS_X1, x2=_WS_X3, low=-0.5, upp=0.5),
            ["low", "upp"],
        ),
        "ztest": (ztest, dict(x1=_WS_X1, x2=_WS_X2, value=0.1), ["value"]),
        "zconfint": (
            zconfint,
            dict(x1=_WS_X1, x2=_WS_X2, value=0.1, alpha=0.05),
            ["value", "alpha"],
        ),
        "ztost": (
            ztost,
            dict(x1=_WS_X1, low=-0.5, upp=0.5, x2=_WS_X2),
            ["low", "upp"],
        ),
    }
)
SCALAR_CASES = {
    f"{label} {name}": (
        name,
        functools.partial(_scalar_call, func=func, kwargs=kwargs, name=name),
    )
    for label, (func, kwargs, names) in SCALAR_CALLS.items()
    for name in names
}
# Complex input raised a TypeError here before it was deprecated, and still
# does after the warning
# Raise after the warning, as before, when the imaginary part is not zero
RAISES = {
    "AnovaRM data": TypeError,
    "CopulaDistribution.cdf y": TypeError,
    "CopulaDistribution.logpdf y": TypeError,
    "CopulaDistribution.pdf y": TypeError,
    "CovDetMCD data": TypeError,
    "CovDetMM data": TypeError,
    "CovDetS data": TypeError,
    "DescStatUV endog": ValueError,
    "Description data": TypeError,
    "OLS.from_formula data": TypeError,
    "PoissonDiagnostic exog_infl": TypeError,
    "SurvfuncRight freq_weights": TypeError,
    "SurvfuncRight status": TypeError,
    "UnivariateCubicCyclicSplines x": TypeError,
    "anova_generic means": TypeError,
    "anova_generic variances": TypeError,
    "arima statespace endog": ValueError,
    "combine_effects effect": TypeError,
    "combine_effects variance": TypeError,
    "cov_ogk data": TypeError,
    "distance_statistics x": ValueError,
    "distance_statistics y": ValueError,
    "get_knots_bsplines x": TypeError,
    "group_sums x": TypeError,
    "het_goldfeldquandt x": TypeError,
    "het_goldfeldquandt y": TypeError,
    "impute_ros observations": TypeError,
    "kernel_cdf_beta sample": TypeError,
    "kernel_cdf_beta x": TypeError,
    "kernel_cdf_beta2 sample": TypeError,
    "kernel_cdf_beta2 x": TypeError,
    "kernel_cdf_gamma sample": TypeError,
    "kernel_cdf_gamma x": TypeError,
    "kernel_cdf_gamma2 sample": TypeError,
    "kernel_cdf_gamma2 x": TypeError,
    "kernel_cdf_invgamma sample": TypeError,
    "kernel_cdf_invgauss x": TypeError,
    "kernel_cdf_recipinvgauss x": TypeError,
    "kernel_pdf_beta sample": TypeError,
    "kernel_pdf_beta x": TypeError,
    "kernel_pdf_beta2 sample": TypeError,
    "kernel_pdf_beta2 x": TypeError,
    "kernel_pdf_bs x": TypeError,
    "kernel_pdf_gamma x": TypeError,
    "kernel_pdf_gamma2 x": TypeError,
    "kernel_pdf_invgamma x": TypeError,
    "kernel_pdf_invgauss x": TypeError,
    "kernel_pdf_lognorm x": TypeError,
    "kernel_pdf_recipinvgauss x": TypeError,
    "kernel_pdf_weibull x": TypeError,
    "lilliefors x": TypeError,
    "test_chisquare_binning counts": TypeError,
    "test_chisquare_binning expected": TypeError,
    "test_cov_spherical cov": TypeError,
}
# With formulaic, the formulas pass complex data to the model, which warns and
# fits, and the cubic cyclic spline raises formulaic's own error
FORMULAIC = FormulaManager().engine == "formulaic"
if FORMULAIC:
    from formulaic.errors import FactorEvaluationError

    del RAISES["OLS.from_formula data"]
    RAISES["UnivariateCubicCyclicSplines x"] = FactorEvaluationError
# Converted to double after the warning, which drops the imaginary part with a
# ComplexWarning, as before
DROPS_IMAGINARY = {
    "kernel_pdf_weibull x",
    "kernel_pdf_lognorm x",
    "kernel_pdf_invgamma x",
    "kernel_pdf_bs x",
    "kernel_cdf_weibull x",
    "kernel_cdf_lognorm x",
    "kernel_cdf_invgamma x",
    "kernel_cdf_bs x",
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
    "Gaussian.density xs",
    "Gaussian.density x",
}
# The complex data reach scipy.optimize.minimize as a complex objective, so what
# follows the warning depends on SciPy. From SciPy 2.0 the line search of BFGS
# can raise a ValueError, depending on the data and the BLAS. Only the warning
# is tested
OPTIMIZER_MAY_RAISE = {
    "arima gls endog",
    "arima gls exog",
    "innovations_mle endog",
}


def _check_warnings(record, name, drops):
    # All warnings are recorded, since complex data can give other warnings
    # later on, such as those of a model that a function fits to the data
    future = [str(w.message) for w in record if issubclass(w.category, FutureWarning)]
    assert any(msg.startswith(f"{name} is complex") for msg in future), future
    if drops:
        # the imaginary part is dropped with a warning, as before
        complex_warning = np.exceptions.ComplexWarning
        assert any(issubclass(w.category, complex_warning) for w in record)


@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
@pytest.mark.parametrize("case", sorted(CASES))
def test_complex_input_warns(case, dtype):
    name, func = CASES[case]
    if case in RAISES:
        raises = pytest.raises(RAISES[case])
    elif case in OPTIMIZER_MAY_RAISE:
        raises = suppress(ValueError)
    else:
        raises = nullcontext()
    with warnings.catch_warnings(record=True) as record, raises:
        warnings.simplefilter("always")
        func(_nonzero_imaginary(dtype))
    _check_warnings(record, name, drops=case in DROPS_IMAGINARY)


@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
@pytest.mark.parametrize("case", sorted(SCALAR_CASES))
def test_complex_scalar_warns(case, dtype):
    # The warning is given where the value enters. Most of these functions
    # raise afterwards, as before, because complex values cannot be compared or
    # passed to the distributions in scipy.stats, which is not tested.
    name, func = SCALAR_CASES[case]
    with warnings.catch_warnings(record=True) as record, suppress(Exception):
        warnings.simplefilter("always")
        func(_nonzero_imaginary(dtype))
    _check_warnings(record, name, drops=False)


ALL_CASES = {**CASES, **SCALAR_CASES}


@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
@pytest.mark.parametrize("case", sorted(ALL_CASES))
def test_complex_zero_imaginary_part_is_real(case, dtype):
    _, func = ALL_CASES[case]
    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        warnings.simplefilter("error", np.exceptions.ComplexWarning)
        out = func(_zero_imaginary(dtype))
    assert _complex_leaves(out) == []
    # the same results as the same values stored as real data
    _assert_leaves_equal(out, func(_real(dtype)))


@pytest.mark.parametrize("case", sorted(ALL_CASES))
def test_real_input_does_not_warn(case):
    _, func = ALL_CASES[case]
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
    "violinplot data": (
        "data",
        lambda c, ax: violinplot([c(_data()[0][:30]), _data()[0][30:]], ax=ax),
    ),
    "beanplot data": (
        "data",
        lambda c, ax: beanplot([c(_data()[0][:30]), _data()[0][30:]], ax=ax),
    ),
    "plot_corr dcorr": (
        "dcorr",
        lambda c, ax: plot_corr(c(np.corrcoef(_multivariate(), rowvar=False)), ax=ax),
    ),
    "mosaic data": (
        "data",
        lambda c, ax: mosaic(c(np.array([[10.0, 20.0], [30.0, 40.0]])), ax=ax),
    ),
    "scatter_ellipse data": (
        "data",
        lambda c, ax: scatter_ellipse(c(_multivariate()), fig=ax.figure),
    ),
    "add_ellipse x": (
        "x",
        lambda c, ax: add_ellipse(c(_data()[1][:, 1]), _data()[0], ax=ax),
    ),
    "add_ellipse y": (
        "y",
        lambda c, ax: add_ellipse(_data()[1][:, 1], c(_data()[0]), ax=ax),
    ),
    "plot_partregress data": (
        "data",
        lambda c, ax: plot_partregress(
            "y",
            "x",
            ["z"],
            data=_formula_frame(c),
            obs_labels=False,
            ax=ax,
            result_object=True,
        ),
    ),
}
# Raise after the warning, as before, when the imaginary part is not zero
PLOT_RAISES = {
    "add_ellipse x": TypeError,
    "add_ellipse y": TypeError,
    "beanplot data": ValueError,
    "plot_corr dcorr": TypeError,
    "plot_partregress data": TypeError,
    "scatter_ellipse data": ValueError,
    "violinplot data": ValueError,
}
if FORMULAIC:
    del PLOT_RAISES["plot_partregress data"]


@pytest.mark.matplotlib
@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
@pytest.mark.parametrize("case", sorted(PLOT_CASES))
def test_plot_complex_data_warns(case, dtype, close_figures):
    import matplotlib.pyplot as plt

    name, func = PLOT_CASES[case]
    ax = plt.figure().add_subplot()
    raises = nullcontext()
    if case in PLOT_RAISES:
        raises = pytest.raises(PLOT_RAISES[case])
    with warnings.catch_warnings(record=True) as record, raises:
        warnings.simplefilter("always")
        func(_nonzero_imaginary(dtype), ax)
    _check_warnings(record, name, drops=case not in PLOT_RAISES)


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
