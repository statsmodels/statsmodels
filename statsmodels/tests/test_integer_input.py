"""
Integer data give the same results as the same values stored as double

Products, powers and differences of small integer data, such as int8, wrap
around silently in the integer dtype. Public functions convert integer input
to floating point where it enters, so int8, uint8 and int16 data must give the
results of the same values stored as float64.

Each case draws its data from ``make``. The two runs of a case see identical
values, as float64 in the reference run and in the integer dtype under test
in the other.
"""

import numpy as np
from numpy.testing import assert_allclose
import pandas as pd
import pytest
from scipy import stats

import statsmodels.api as sm
from statsmodels.base.transform import BoxCox
from statsmodels.discrete.count_model import ZeroInflatedPoisson
from statsmodels.distributions.copula.api import (
    ArchimedeanCopula,
    ClaytonCopula,
    ExtremeValueCopula,
    FrankCopula,
    GumbelCopula,
    StudentTCopula,
)
from statsmodels.distributions.copula.archimedean import tau_frank
from statsmodels.distributions.copula.depfunc_ev import (
    AsymLogistic,
    AsymMixed,
    AsymNegLogistic,
)
from statsmodels.distributions.copula.transforms import (
    TransfClayton,
    TransfFrank,
    TransfGumbel,
)
from statsmodels.distributions.empirical_distribution import monotone_fn_inverter
from statsmodels.distributions.skewt import ACSkewT_gen
from statsmodels.emplike.aft_el import emplikeAFT
from statsmodels.gam.smooth_basis import (
    CubicSplines,
    PolynomialSmoother,
    UnivariateCubicSplines,
    UnivariatePolynomialSmoother,
    get_knots_bsplines,
)
from statsmodels.imputation.ros import impute_ros
from statsmodels.multivariate.multivariate_ols import multivariate_stats
from statsmodels.nonparametric import kde_kernels, kernels
from statsmodels.nonparametric.api import (
    KDEMultivariate,
    KDEMultivariateConditional,
    KernelCensoredReg,
    KernelReg,
)
from statsmodels.othermod.betareg import BetaModel
from statsmodels.regression.gmm import IVGMM
from statsmodels.robust import norms
from statsmodels.robust.covariance import cov_gk, cov_gk1, cov_weighted, mahalanobis
from statsmodels.robust.scale import HuberScale
from statsmodels.robust.tools import scale_bias_cov_biw
from statsmodels.stats import multivariate, proportion, rates
from statsmodels.stats.contrast import contrastfromcols
from statsmodels.stats.correlation_tools import FactoredPSDMatrix, kernel_covariance
from statsmodels.stats.covariance import transform_corr_normal
from statsmodels.stats.descriptivestats import describe
from statsmodels.stats.diagnostic import breaks_cusumolsresid, linear_lm
from statsmodels.stats.diagnostic_gen import cov_multinomial
from statsmodels.stats.meta_analysis import combine_effects, effectsize_smd
from statsmodels.stats.moment_helpers import cov2corr
from statsmodels.stats.multitest import local_fdr
from statsmodels.stats.oneway import anova_generic
from statsmodels.stats.power import (
    NormalIndPower,
    TTestIndPower,
    nct_sf,
    normal_power_het,
    tt_solve_power,
    ttest_power_het,
)
from statsmodels.stats.sandwich_covariance import (
    S_hac_simple,
    S_nw_panel,
    S_white_simple,
    weights_bartlett,
)
from statsmodels.stats.stattools import durbin_watson
from statsmodels.stats.weightstats import ttost_ind, ttost_paired
from statsmodels.tools.eval_measures import (
    aic,
    aic_sigma,
    aicc,
    aicc_sigma,
    bic,
    bic_sigma,
    hqic,
    hqic_sigma,
)
from statsmodels.tools.tools import nan_dot
from statsmodels.tsa.ar_model import sumofsq
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.regime_switching.markov_switching import cy_kim_smoother_log
from statsmodels.tsa.statespace.kalman_filter import KalmanFilter
from statsmodels.tsa.statespace.tools import (
    companion_matrix,
    constrain_stationary_multivariate,
    constrain_stationary_multivariate_python,
    constrain_stationary_univariate,
    diff,
    is_invertible,
    solve_discrete_lyapunov,
)
from statsmodels.tsa.varma_process import VarmaPoly, varfilter
from statsmodels.tsa.vector_ar.util import acf_to_acorr

DTYPES = [np.int8, np.uint8, np.int16]
# Realistic magnitudes that fit the dtype; their squares and sums do not
RANGES = {np.int8: (-100, 100), np.uint8: (0, 200), np.int16: (-2000, 2000)}


class Maker:
    """Draw integer-valued data, stored as ``dtype``, in the range of ``kind``"""

    def __init__(self, dtype, kind):
        self.dtype = dtype
        self.low, self.high = RANGES[kind]
        self.rng = np.random.default_rng(20261218)

    def __call__(self, shape, const=False, positive=False):
        low = 1 if positive else self.low
        values = self.rng.integers(low, self.high, size=shape, endpoint=True)
        if const:
            values = np.column_stack([np.ones(values.shape[0], dtype=int), values])
        return values.astype(self.dtype)


def _linear_lm(make):
    lm, lm_pval, ftest = linear_lm(make(200), make((200, 2), const=True))
    return lm, lm_pval, ftest.fvalue


def _bw(x):
    # A bandwidth of the scale of the data, the same in both runs
    return np.std(np.asarray(x, dtype=float), axis=0)


def _kde_multivariate(make):
    data = make((60, 2))
    kde = KDEMultivariate(data, var_type="cc", bw="normal_reference")
    return kde.bw, kde.pdf(), kde.cdf(data[:5])


def _kde_conditional(make):
    endog, exog = make(60), make(60)
    kde = KDEMultivariateConditional(
        endog, exog, dep_type="c", indep_type="c", bw="normal_reference"
    )
    return kde.bw, kde.pdf(), kde.cdf()


def _kernel_reg(make):
    endog, exog = make(60), make((60, 1))
    mean, mfx = KernelReg(endog, exog, var_type="c", bw=_bw(exog)).fit(exog[:5])
    return mean, mfx


def _kernel_censored_reg(make):
    endog, exog = make(60, positive=True), make((60, 1))
    mod = KernelCensoredReg(endog, exog, var_type="c", reg_type="ll", bw=_bw(exog))
    return mod.fit()


def _monotone_fn_inverter(make):
    x = np.sort(make(50, positive=True))
    inverse = monotone_fn_inverter(np.sqrt, x)
    low, high = np.sqrt(float(x[0])), np.sqrt(float(x[-1]))
    return inverse(np.linspace(low, high, 20))


def _float_data(nobs):
    # Continuous data, the same in both runs
    rng = np.random.default_rng(1218)
    exog = sm.add_constant(rng.standard_normal(nobs))
    return rng.standard_normal(nobs), exog, rng


def _glm_exposure(make):
    _, exog, rng = _float_data(200)
    exposure = make(200, positive=True)
    endog = rng.poisson(np.exp(exog @ [-2.0, 0.3]) * exposure.astype(float))
    mod = sm.GLM(endog, exog, family=sm.families.Poisson(), exposure=exposure)
    params = np.array([-2.0, 0.2])
    predicted = mod.predict(params, exog[:5], exposure=exposure[:5])
    return mod.loglike(params), mod.score(params), predicted


def _glm_weights(make):
    endog, exog, _ = _float_data(200)
    var_weights, freq_weights = make(200, positive=True), make(200, positive=True)
    mod = sm.GLM(endog, exog, var_weights=var_weights, freq_weights=freq_weights)
    res = mod.fit()
    return mod.loglike(np.array([0.1, 0.2]), scale=1.5), res.llf, res.resid_pearson


def _count_exposure(make):
    _, exog, rng = _float_data(200)
    exposure = make(200, positive=True)
    endog = rng.poisson(np.exp(exog @ [-2.0, 0.3]) * exposure.astype(float))
    params = np.array([-2.0, 0.2])
    mod = sm.Poisson(endog, exog, exposure=exposure)
    predicted = mod.predict(params, exog[:5], exposure=exposure[:5])
    zip_mod = ZeroInflatedPoisson(endog, exog, exposure=exposure)
    zip_predicted = zip_mod.predict(
        np.array([-1.0, -2.0, 0.2]),
        exog[:5],
        exog_infl=np.ones((5, 1)),
        exposure=exposure[:5],
    )
    return mod.loglike(params), mod.score(params), predicted, zip_predicted


def _wls(make):
    endog, exog, _ = _float_data(200)
    mod = sm.WLS(endog, exog, weights=make(200, positive=True))
    res = mod.fit()
    return mod.whiten(endog), mod.loglike(np.array([0.1, 0.2])), res.params, res.llf


def _gls(make):
    endog, exog, _ = _float_data(100)
    variances = make(100, positive=True)
    res_1d = sm.GLS(endog, exog, sigma=variances).fit()
    res_2d = sm.GLS(endog, exog, sigma=np.diag(variances)).fit()
    return res_1d.params, res_1d.bse, res_2d.params, res_2d.bse


def _ivgmm(make):
    # a constant, a dummy and a count as instruments
    dummy, count = make(300) % 2, make(300, positive=True)
    instrument = np.column_stack([np.ones_like(count), dummy, count])
    rng = np.random.default_rng(1218)
    regressor = 0.5 * dummy + 0.01 * count + rng.standard_normal(300)
    exog = sm.add_constant(regressor)
    endog = exog @ [1.0, 0.4] + rng.standard_normal(300)
    res = IVGMM(endog, exog, instrument).fit(maxiter=2, optim_args={"disp": 0})
    return res.params, res.bse, res.jval


def _recursive_ls(make):
    # without a constant, rsquared uses the uncentered total sum of squares
    res = sm.RecursiveLS(make(100), make((100, 2))).fit()
    return res.params, res.uncentered_tss, res.rsquared, res.llf


def _emplike_aft(make):
    rng = np.random.default_rng(1218)
    exog = sm.add_constant(rng.standard_normal(60))
    endog = np.exp(1 + 0.5 * exog[:, 1] + 0.3 * rng.standard_normal(60))
    # ties of the event times are sorted by the censoring indicator
    endog[1::4] = endog[::4]
    censors = make(60) % 2
    res = emplikeAFT(endog, exog, censors).fit()
    return res.params, res.test_beta([0.5], [1])


def _impute_ros(make):
    rng = np.random.default_rng(1218)
    observations = make(40, positive=True)
    # ROS with 30% censored and substitution with 90% censored
    censored = rng.random(40) < 0.3
    mostly_censored = rng.random(40) < 0.9
    # ROS cannot impute values above the largest uncensored observation
    largest = observations == observations.max()
    censored[largest] = mostly_censored[largest] = False
    return (
        impute_ros(observations, censored),
        impute_ros(observations, mostly_censored),
    )


def _arima(make):
    # the start parameters are estimated from the differenced data
    return ARIMA(make(100), order=(1, 1, 0), trend="t").start_params


def _scalars(make, *values):
    # NumPy integer scalars, such as the sum of a uint8 indicator column
    return tuple(np.array(v).astype(make.dtype)[()] for v in values)


def _proportions_2indep(make):
    counts = _scalars(make, 45, 100, 62, 95)
    out = []
    for compare in ("diff", "ratio", "odds-ratio"):
        res = proportion.test_proportions_2indep(
            *counts, compare=compare, method="score"
        )
        ci = proportion.confint_proportions_2indep(
            *counts, compare=compare, method="score"
        )
        out += [res.statistic, res.pvalue, *ci]
    # the smoothed methods add products of the counts
    smoothed = (("diff", "agresti-caffo"), ("odds-ratio", "logit-smoothed"))
    for compare, method in smoothed:
        res = proportion.test_proportions_2indep(
            *counts, compare=compare, method=method
        )
        out += [res.statistic, res.pvalue]
    res = proportion.score_test_proportions_2indep(*counts, compare="diff")
    return (*out, res.statistic, res.pvalue)


def _rates_2indep(make):
    counts = _scalars(make, 60, 100, 75, 110)
    out = []
    for compare in ("ratio", "diff"):
        res = rates.test_poisson_2indep(*counts, compare=compare, method="score")
        ci = rates.confint_poisson_2indep(*counts, compare=compare, method="score")
        out += [res.statistic, res.pvalue, *ci]
    return (*out, *rates.etest_poisson_2indep(*counts))


def _poisson_1samp(make):
    # np.sqrt of int8 and uint8 counts is half precision
    res = rates.test_poisson(_scalars(make, 37)[0], 120.0, 0.25, method="sqrt")
    counts = np.array([37, 52]).astype(make.dtype)
    return (res.statistic, res.pvalue, *rates.confint_poisson(counts, 120.0, "sqrt"))


def _ttost(make):
    # paired scores from 1 to 5; x1 - x2 of uint8 data wrapped around
    rng = np.random.default_rng(1218)
    x1 = rng.integers(1, 6, 80)
    x2 = np.clip(x1 + rng.integers(-1, 2, 80), 1, 5)
    x1, x2 = x1.astype(make.dtype), x2.astype(make.dtype)
    pvalue, lower, upper = ttost_paired(x1, x2, -0.5, 0.5)
    pvalue_log, lower_log, upper_log = ttost_ind(x1, x2, 0.8, 1.25, transform=np.log)
    return pvalue, *lower[:2], *upper[:2], pvalue_log, *lower_log[:2], *upper_log[:2]


def _information_criteria(make):
    # the log of an int8 or uint8 nobs or sigma2 was half precision
    (nobs,) = _scalars(make, 120)
    sigma2 = make(4, positive=True)
    return (
        *(ic(-250.0, nobs, 3) for ic in (aic, aicc, bic, hqic)),
        *(ic(sigma2, nobs, 3) for ic in (aic_sigma, aicc_sigma, bic_sigma, hqic_sigma)),
    )


def _power(make):
    # nobs2 = nobs1 * ratio and the degrees of freedom overflowed
    (nobs,) = _scalars(make, 120)
    return (
        TTestIndPower().power(0.3, nobs, 0.05, ratio=2),
        NormalIndPower().power(0.3, nobs, 0.05, ratio=2),
        tt_solve_power(effect_size=0.2, nobs=nobs, alpha=0.05),
        normal_power_het(0.2, nobs, 0.05, std_null=1.0, std_alternative=1.2),
        ttest_power_het(0.2, nobs, 0.05, std_null=1.0, std_alternative=1.2),
    )


def _power_2indep(make):
    # np.sqrt of the sample sizes was half precision
    nobs = np.array([50, 100, 120]).astype(make.dtype)
    results = (
        proportion.power_proportions_2indep(0.1, 0.4, nobs),
        rates.power_poisson_ratio_2indep(0.5, 0.7, nobs),
        rates.power_poisson_diff_2indep(0.5, 0.7, nobs),
        rates.power_negbin_ratio_2indep(1.2, 0.5, nobs),
        rates.power_equivalence_poisson_2indep(5.0, 5.2, nobs, 0.8, 1.25),
        rates.power_equivalence_neginb_2indep(5.0, 5.2, nobs, 0.8, 1.25),
    )
    # some return the power, others a results instance
    return tuple(getattr(res, "power", res) for res in results)


def _effectsize_smd(make):
    nobs1 = np.array([60, 70]).astype(make.dtype)
    nobs2 = np.array([55, 65]).astype(make.dtype)
    mean1, sd1 = np.array([5.2, 4.1]), np.array([1.1, 1.3])
    mean2, sd2 = np.array([4.8, 3.6]), np.array([1.2, 1.1])
    return effectsize_smd(mean1, sd1, nobs1, mean2, sd2, nobs2)


def _cov_oneway(make):
    cov1 = np.array([[1.0, 0.3], [0.3, 1.2]])
    cov2 = np.array([[1.1, 0.25], [0.25, 0.9]])
    nobs = np.array([90, 110]).astype(make.dtype)
    res = multivariate.test_cov_oneway([cov1, cov2], nobs)
    return res.statistic, res.pvalue, res.statistic_chi2, res.pvalue_chi2


def _fixed(make, values):
    # Fixed values that fit every dtype under test
    return np.array(values).astype(make.dtype)


def _boxcox(make):
    # the log of int8 and uint8 data was half precision
    x = make(60, positive=True)
    box_cox = BoxCox()
    return (
        *box_cox.transform_boxcox(x, method="loglik"),
        box_cox.transform_boxcox(x, 0.0)[0],
    )


def _gam_smoothers(make):
    # powers of small integer data overflowed, and x - min of the spline
    # domain and the range of equally spaced knots wrapped around
    x = make((50, 2))
    return (
        PolynomialSmoother(x, degrees=[3, 3]).basis,
        UnivariatePolynomialSmoother(x[:, 0], degree=3).basis,
        CubicSplines(x, df=[5, 5]).basis,
        UnivariateCubicSplines(x[:, 0], df=5).basis,
        get_knots_bsplines(x[:, 0], df=6, spacing="equal"),
    )


def _robust_covariance(make):
    # sums and differences of small integer data wrapped around, weighted
    # cross products overflowed, and np.sqrt of an int8 covariance is half
    # precision
    x = make((40, 2))
    cov = _fixed(make, [[30, 10], [10, 20]])
    return (
        cov_gk1(x[:, 0], x[:, 1]),
        cov_gk(x),
        *cov_weighted(x, make(40, positive=True)),
        mahalanobis(x, cov=cov),
    )


def _nonparametric_kernels(make):
    # squared differences of small integer points overflowed, and absolute
    # differences of unsigned ordered levels wrapped around
    xi, x = make(30), _fixed(make, 7)
    levels, level = _fixed(make, [0, 1, 2, 3, 4, 5]), _fixed(make, 3)
    return (
        kernels.gaussian(20.0, xi, x),
        # points below 90 wrapped around for uint8, and int8 overflowed
        kernels.tricube(200.0, xi, _fixed(make, 90)),
        kernels.gaussian_convolution(20.0, xi, x),
        kernels.gaussian_cdf(20.0, xi, x),
        kernels.wang_ryzin(0.5, levels, level),
        kernels.wang_ryzin_reg(0.5, levels, level),
    )


def _stationarity_transforms(make):
    # the univariate transform was truncated to the integer dtype, small
    # integer input selected single precision, and a - I wrapped around for an
    # unsigned transition matrix
    variance = _fixed(make, [[4, 1], [1, 3]])
    unconstrained = _fixed(make, [[1, 2, 0, 1], [3, 1, 2, 0]])
    return (
        constrain_stationary_univariate(make(3)),
        *constrain_stationary_multivariate(
            unconstrained, variance, transform_variance=True
        ),
        constrain_stationary_multivariate_python(
            unconstrained, variance, transform_variance=True
        )[1],
        solve_discrete_lyapunov(_fixed(make, [[0, 1], [0, 0]]), np.eye(2)),
    )


def _kalman_filter(make):
    # small integer endog and system matrices selected single precision
    matrices = {
        "design": [[1, 0]],
        "obs_intercept": [1],
        "obs_cov": [[4]],
        "transition": [[0, 1], [0, 0]],
        "state_intercept": [2, 0],
        "selection": [[1], [0]],
        "state_cov": [[9]],
    }
    kf = KalmanFilter(
        1, 2, k_posdef=1, **{k: _fixed(make, v) for k, v in matrices.items()}
    )
    kf.bind(make(50))
    kf.initialize_known(np.array([1.0, 0.0]), 10 * np.eye(2))
    res = kf.filter()
    return res.llf, res.filtered_state


def _varma_tools(make):
    # the reduced form had the integer dtype, the filter and the squares of
    # small integer data overflowed, and np.sqrt of int8 autocovariances is
    # half precision
    apoly = _fixed(make, [[[2, 0], [0, 1]], [[1, 1], [0, 1]]])
    acov = _fixed(make, [[[50, 20], [20, 60]], [[10, 5], [5, 12]]])
    with pytest.warns(FutureWarning, match="varfilter in statsmodels.tsa"):
        filtered = varfilter(make((50, 2)), _fixed(make, [[1, 2], [3, 1]]))
    return (
        VarmaPoly(apoly).reduceform(apoly),
        filtered,
        acf_to_acorr(acov),
        sumofsq(make(50)),
    )


def _kernel_covariance(make):
    # squared bandwidths and squared distances of small integer locations
    # overflowed
    exog, loc = make((40, 2)), make(40)
    groups = np.repeat(np.arange(8), 5)
    cov = kernel_covariance(exog, loc, groups, bw=_fixed(make, [20]))
    return cov(_fixed(make, [3]), _fixed(make, [10]))


def _factored_psd_matrix(make):
    # np.sqrt of int8 and uint8 diagonals is half precision, and the products
    # of the root overflowed
    root = _fixed(make, [[12, 11], [10, 12], [11, 10]])
    mat = FactoredPSDMatrix(_fixed(make, [4, 9, 16]), root)
    return mat.to_matrix(), mat.scales, mat.logdet()


def _correlation(make):
    # the standard deviations and arcsin of int8 and uint8 values are half
    # precision
    cov = _fixed(make, [[10, 3, 2], [3, 10, 3], [2, 3, 10]])
    corr = _fixed(make, [[1, 0, 0], [0, 1, 1], [0, 1, 1]])
    return (
        *cov2corr(cov, return_std=True),
        transform_corr_normal(corr, "quadrant", return_var=True)[1],
    )


def _sandwich_inner(make):
    # the inner products of small integer scores overflowed
    scores = make((60, 2))
    return (
        S_white_simple(scores),
        S_hac_simple(scores, nlags=2),
        S_nw_panel(scores, weights_bartlett(2), [(0, 30), (30, 60)]),
    )


def _stats_misc(make):
    # (nobs - 1) * variances overflowed, np.sqrt of int8 and uint8 variances
    # and proportions is half precision, and negating unsigned values wrapped
    # around
    anova = anova_generic(
        _fixed(make, [10, 12, 15]),
        _fixed(make, [40, 50, 60]),
        _fixed(make, [100, 110, 120]),
        use_var="equal",
    )
    meta = combine_effects(make(8), make(8, positive=True))
    return (
        anova.statistic,
        anova.pvalue,
        meta.summary_frame().to_numpy(),
        proportion.proportion_effectsize(
            _fixed(make, [0, 1, 1, 0, 1, 1]), _fixed(make, [1, 0, 1, 0, 0, 1])
        ),
        cov_multinomial(_fixed(make, np.eye(4)[[0, 2, 1, 3, 2, 0, 1, 1, 3, 2]])),
        nct_sf(*_scalars(make, 2, 20, 1)),
        contrastfromcols(_fixed(make, [[1, 2, 0], [0, 1, 3]]), make((30, 3))),
    )


def _local_fdr(make):
    # the design matrix of integer z-scores had an integer dtype
    rng = np.random.default_rng(1218)
    zscores = np.clip(np.round(1.5 * rng.standard_normal(400)) + 5, 0, 10)
    return local_fdr(
        zscores.astype(make.dtype), null_pdf=stats.norm(5, 1.5).pdf, deg=5
    )


def _frank(make):
    # theta 1 uses the series expansion of tau, the others the Debye function
    thetas = _scalars(make, 1, 5, 60)
    return tuple(tau_frank(theta) for theta in thetas) + (
        FrankCopula(theta=thetas[1]).tau(),
    )


def _copulas(make):
    # copula parameters given as NumPy integer scalars
    two, three, five = _scalars(make, 2, 3, 5)
    u = np.random.default_rng(1219).uniform(0.05, 0.95, (25, 2))
    out = []
    for cop in (
        ClaytonCopula(theta=two),
        FrankCopula(theta=three),
        GumbelCopula(theta=three),
        ArchimedeanCopula(TransfFrank(), args=(three,)),
        ExtremeValueCopula(AsymLogistic(), args=(0.5, 0.8, two)),
    ):
        out += [cop.cdf(u), cop.pdf(u), cop.logpdf(u)]
    # the parameter as an argument of the method
    clayton = ClaytonCopula()
    out += [clayton.cdf(u, args=(two,)), clayton.pdf(u, args=(two,))]
    t_copula = StudentTCopula(corr=[[1.0, 0.4], [0.4, 1.0]], df=five)
    out += [t_copula.pdf(u), t_copula.logpdf(u), t_copula.tau()]
    return tuple(out)


def _copula_generators(make):
    # the generators and dependence functions, called directly
    one, two, three = _scalars(make, 1, 2, 3)
    t = np.linspace(0.05, 0.95, 9)
    phi = np.linspace(0.2, 3.0, 9)
    clayton, frank, gumbel = TransfClayton(), TransfFrank(), TransfGumbel()
    neg_logistic = AsymNegLogistic()
    return (
        clayton.evaluate(t, two),
        clayton.deriv(t, two),
        clayton.deriv2(t, two),
        clayton.deriv_inverse(phi, two),
        frank.evaluate(t, three),
        frank.inverse(phi, three),
        frank.deriv2_inverse(phi, three),
        frank.deriv3_inverse(phi, three),
        frank.deriv4_inverse(phi, three),
        gumbel.deriv(t, two),
        gumbel.deriv3_inverse(phi, two),
        AsymLogistic().deriv2(t, 0.5, 0.8, two),
        neg_logistic(t, 0.5, 0.8, two),
        neg_logistic.deriv(t, 0.5, 0.8, two),
        neg_logistic.deriv2(t, 0.5, 0.8, two),
        # an int k keeps theta + k in uint8, so its negation wrapped around
        AsymMixed().deriv(t, one, 0),
    )


def _skewt(make):
    df, alpha = _scalars(make, 5, 2)
    x = np.linspace(-2.0, 2.0, 11)
    dist = ACSkewT_gen(name="skewt")
    return (
        dist.pdf(x, df, 2.0),
        dist.logpdf(x, df, 2.0),
        dist.stats(6.0, alpha, moments="mvsk"),
    )


def _robust_constants(make):
    one, two, four, five = _scalars(make, 1, 2, 4, 5)
    z = np.linspace(-6.0, 6.0, 25)
    out = []
    for norm in (norms.RamsayE(a=one), norms.StudentT(c=2.0, df=four)):
        out += [norm.rho(z), norm.psi(z), norm.weights(z)]
    resid = np.random.default_rng(1219).standard_normal(100)
    out += [HuberScale(d=two)(98, 100, resid), scale_bias_cov_biw(five, 3)]
    return tuple(out)


def _kernel_bandwidth(make):
    # the density divides by nobs * h, which overflowed for an int8 h
    (three,) = _scalars(make, 3)
    xs = np.random.default_rng(1219).standard_normal(60) * 3
    out = []
    for kernel in (kde_kernels.Gaussian, kde_kernels.Epanechnikov):
        out.append(kernel(h=three).density(xs, 0.5))
        k = kernel(h=2.0)
        k.seth(three)
        out.append(k.density(xs, 0.5))
    return tuple(out)


def _multivariate_stats(make):
    # the ranks p < q wrapped around in p - q for uint8
    p, q = _scalars(make, 2, 3)
    # squared canonical correlations, one for each of the min(p, q) roots
    eigenvals = np.array([0.6, 0.25])
    return multivariate_stats(eigenvals, p, q, 96).to_numpy(dtype=float)


def _kim_smoother(make):
    # log probabilities, which are not integers in practice, only checked for
    # the conversion
    transition = np.array([[0.9, 0.2], [0.1, 0.8]])[:, :, None]
    predicted = _fixed(make, np.arange(60).reshape(2, 30) % 3)
    filtered = _fixed(make, np.arange(60).reshape(2, 30) % 4)
    return cy_kim_smoother_log(transition, predicted, filtered)


def _binom_test(make):
    # count - 1 of a uint8 count of 0 wrapped around to 255
    count, nobs = _scalars(make, 0, 50)
    counts = _fixed(make, [0, 3, 10])
    return (
        proportion.binom_test(count, nobs, prop=0.1, alternative="larger"),
        proportion.binom_test(counts, nobs, prop=0.1, alternative="larger"),
        *proportion.binom_tost(count, nobs, 0.1, 0.3),
    )


def _ordinal_association(make):
    # the squares of int8 scores of 12 or more, and of uint8 scores of 16 or
    # more, wrapped around
    table = np.array([[20, 15, 10], [12, 18, 14], [8, 12, 25], [5, 9, 30]])
    row_scores = _fixed(make, [0, 10, 20, 40])
    col_scores = _fixed(make, [15, 25, 35])
    results = (
        sm.stats.Table(table).test_ordinal_association(row_scores, col_scores),
        sm.stats.SquareTable(table[:3]).test_ordinal_association(
            col_scores, col_scores
        ),
    )
    return tuple(
        value
        for res in results
        for value in (res.statistic, res.null_mean, res.null_sd, res.pvalue)
    )


def _gee_autoregressive(make):
    # the distances of uint8 times wrapped around when the rows of a group
    # were not in the order of the times
    rng = np.random.default_rng(1221)
    n_groups, days = 40, np.array([0, 7, 14, 28, 56])
    groups = np.repeat(np.arange(n_groups), days.size)
    time = np.concatenate([rng.permutation(days) for _ in range(n_groups)])
    exog = sm.add_constant(rng.standard_normal((groups.size, 2)))
    endog = exog @ [1.0, 0.5, -0.3] + np.repeat(rng.standard_normal(n_groups), 5)
    endog += rng.standard_normal(groups.size)
    cov_struct = sm.cov_struct.Autoregressive(grid=False)
    mod = sm.GEE(endog, exog, groups, time=_fixed(make, time), cov_struct=cov_struct)
    res = mod.fit()
    return res.params, res.bse, res.cov_struct.dep_params


def _score_test(make):
    # the squares of int8 and int16 exog_extra wrapped around in the rank
    # check; with these int8 values it raised
    _, exog, rng = _float_data(300)
    endog = rng.poisson(np.exp(0.2 + 0.3 * exog[:, 1]))
    exog_extra = make((300, 2))
    results = (
        sm.GLM(endog, exog, family=sm.families.Poisson()).fit(),
        sm.Poisson(endog, exog).fit(disp=0),
    )
    out = []
    for res in results:
        score_test = res.score_test(exog_extra=exog_extra)
        out += [score_test.statistic, score_test.pvalue]
    return tuple(out)


def _tukeyhsd(make):
    # the total degrees of freedom, the number of groups times df, of a small
    # integer number of observations or df wrapped around
    means = np.array([10.2, 11.0, 12.1, 10.5])
    nobs, df = _scalars(make, 70, 69)
    # all results but the indices of the pairs
    return (
        *sm.stats.tukeyhsd(means, nobs, 1.3)[1:],
        *sm.stats.tukeyhsd(means, 70, 1.3, df=df)[1:],
    )


def _anova_power(make):
    # the start values k_groups * 10 of the sample size wrapped around
    return tuple(
        sm.stats.FTestAnovaPower().solve_power(0.25, None, 0.05, 0.8, k_groups=k)
        for k in _scalars(make, 13, 26)
    )


def _effectsize_2proportions(make):
    # nobs1 + nobs2 of int8 sample sizes wrapped around in the treatment arm
    # continuity correction
    counts = _fixed(make, [[0, 3, 5], [1, 2, 0]])
    nobs = _fixed(make, [[100, 40, 30], [120, 40, 25]])
    return tuple(
        value
        for statistic in ("diff", "risk-ratio", "odds-ratio", "arcsin")
        for value in sm.stats.effectsize_2proportions(
            counts[0],
            nobs[0],
            counts[1],
            nobs[1],
            statistic=statistic,
            zero_correction="tac",
        )
    )


CASES = {
    "ARIMA": _arima,
    "GLM exposure": _glm_exposure,
    "GLM freq_weights and var_weights": _glm_weights,
    "GLS": _gls,
    "IVGMM": _ivgmm,
    "Poisson and ZeroInflatedPoisson exposure": _count_exposure,
    "RecursiveLS": _recursive_ls,
    "WLS": _wls,
    "emplikeAFT": _emplike_aft,
    "impute_ros": _impute_ros,
    "KDEMultivariate": _kde_multivariate,
    "KDEMultivariateConditional": _kde_conditional,
    "KernelCensoredReg": _kernel_censored_reg,
    "KernelReg": _kernel_reg,
    "monotone_fn_inverter": _monotone_fn_inverter,
    "breaks_cusumolsresid": lambda make: breaks_cusumolsresid(make(200))[:2],
    "describe": lambda make: describe(make((200, 2))).to_numpy(),
    "durbin_watson": lambda make: durbin_watson(make((200, 2))),
    "linear_lm": _linear_lm,
    "statespace.tools.diff": lambda make: diff(
        make(200), k_diff=1, k_seasonal_diff=1, seasonal_periods=4
    ),
    # the start parameters difference exog, which wrapped around for uint8
    "confint_poisson and test_poisson": _poisson_1samp,
    "effectsize_smd": _effectsize_smd,
    "information criteria": _information_criteria,
    "power of the t and normal tests": _power,
    "power of two-sample proportions and rates": _power_2indep,
    "proportions of two samples": _proportions_2indep,
    "rates of two samples": _rates_2indep,
    "test_cov_oneway": _cov_oneway,
    "ttost_paired and ttost_ind": _ttost,
    "FactoredPSDMatrix": _factored_psd_matrix,
    "KalmanFilter": _kalman_filter,
    "anova_generic, combine_effects and other stats functions": _stats_misc,
    "cov2corr and transform_corr_normal": _correlation,
    "kernel_covariance": _kernel_covariance,
    "BoxCox": _boxcox,
    "FrankCopula and tau_frank": _frank,
    "copulas": _copulas,
    "copula generators and dependence functions": _copula_generators,
    "ACSkewT_gen": _skewt,
    "robust norms and scales": _robust_constants,
    "kernel bandwidth": _kernel_bandwidth,
    "multivariate_stats": _multivariate_stats,
    "cy_kim_smoother_log": _kim_smoother,
    "nan_dot": lambda make: nan_dot(make((5, 3)), make((3, 4))),
    "gam smoothers": _gam_smoothers,
    "local_fdr": _local_fdr,
    "nonparametric kernels": _nonparametric_kernels,
    "robust covariance": _robust_covariance,
    "sandwich inner products": _sandwich_inner,
    "statespace stationarity transforms": _stationarity_transforms,
    "varma tools": _varma_tools,
    "SARIMAX differenced exog": lambda make: sm.tsa.SARIMAX(
        np.cumsum(np.random.default_rng(1218).standard_normal(150)),
        exog=make((150, 2)),
        order=(1, 1, 0),
    ).start_params,
    "binom_test and binom_tost": _binom_test,
    "test_ordinal_association": _ordinal_association,
    "GEE time with Autoregressive": _gee_autoregressive,
    "score_test exog_extra": _score_test,
    "tukeyhsd": _tukeyhsd,
    "FTestAnovaPower.solve_power": _anova_power,
    "effectsize_2proportions": _effectsize_2proportions,
}


@pytest.mark.parametrize("dtype", DTYPES, ids=lambda dt: np.dtype(dt).name)
@pytest.mark.parametrize("name", sorted(CASES))
def test_integer_input(name, dtype):
    func = CASES[name]
    expected = func(Maker(np.float64, dtype))
    actual = func(Maker(dtype, dtype))
    if not isinstance(expected, tuple):
        expected, actual = (expected,), (actual,)
    assert len(actual) == len(expected)
    for act, exp in zip(actual, expected, strict=True):
        assert_allclose(np.asarray(act, dtype=float), exp, rtol=1e-10)


def _as_kind(values, kind):
    values = np.asarray(values)
    if kind == "Int8":
        return (pd.DataFrame if values.ndim == 2 else pd.Series)(values, dtype=kind)
    # a NumPy scalar for a scalar value
    return values.astype(kind)[()]


def _boxcox_kinds(convert):
    x = convert(np.r_[1:10, 2:8])
    box_cox = BoxCox()
    return (
        *box_cox.transform_boxcox(x, method="loglik"),
        box_cox.transform_boxcox(x, 0.5)[0],
    )


def _mahalanobis_kinds(convert):
    x = np.random.default_rng(1219).standard_normal((20, 2))
    return mahalanobis(x, cov=convert([[30, 10], [10, 20]]))


def _proportions_kinds(convert):
    counts = [convert(v) for v in (45, 100, 62, 95)]
    out = []
    for compare in ("diff", "ratio", "odds-ratio"):
        res = proportion.test_proportions_2indep(*counts, compare=compare)
        out += [res.statistic, res.pvalue]
    return tuple(out)


def _power_equivalence_kinds(convert):
    nobs = convert([50, 100, 120])
    return (
        rates.power_equivalence_poisson_2indep(5.0, 5.2, nobs, 0.8, 1.25),
        rates.power_equivalence_neginb_2indep(5.0, 5.2, nobs, 0.8, 1.25),
    )


def _varmax_kinds(convert):
    y = np.random.default_rng(1219).integers(1, 9, (60, 2))
    return sm.tsa.VARMAX(convert(y), order=(1, 0)).endog


# array_like(..., dtype=np.floating) also converts half precision data, which
# were used in half precision, and object arrays and pandas nullable dtypes,
# which raised or were kept as object arrays
KIND_CASES = [
    ("BoxCox", _boxcox_kinds, "float16"),
    ("BoxCox", _boxcox_kinds, "object"),
    ("BoxCox", _boxcox_kinds, "Int8"),
    ("mahalanobis", _mahalanobis_kinds, "float16"),
    ("mahalanobis", _mahalanobis_kinds, "object"),
    ("mahalanobis", _mahalanobis_kinds, "Int8"),
    ("test_proportions_2indep", _proportions_kinds, "float16"),
    ("power_equivalence", _power_equivalence_kinds, "float16"),
    ("VARMAX", _varmax_kinds, "float16"),
    ("VARMAX", _varmax_kinds, "Int8"),
]


@pytest.mark.parametrize(
    "func, kind",
    [case[1:] for case in KIND_CASES],
    ids=[f"{case[0]}-{case[2]}" for case in KIND_CASES],
)
def test_other_input_kinds(func, kind):
    expected = func(lambda values: _as_kind(values, np.float64))
    actual = func(lambda values: _as_kind(values, kind))
    if not isinstance(expected, tuple):
        expected, actual = (expected,), (actual,)
    assert len(actual) == len(expected)
    for act, exp in zip(actual, expected, strict=True):
        assert np.asarray(act).dtype == np.float64
        assert_allclose(act, exp, rtol=1e-12)


@pytest.mark.parametrize("dtype", DTYPES, ids=lambda dt: np.dtype(dt).name)
@pytest.mark.parametrize("model", [sm.Poisson, sm.NegativeBinomial])
def test_count_model_offset(model, dtype):
    # The offset enters the start values through exp(offset)
    _, exog, rng = _float_data(50)
    offset = Maker(dtype, dtype)(50)
    mod = model(rng.poisson(2.0, 50), exog, offset=offset)
    assert mod.offset.dtype == np.float64
    assert_allclose(mod.offset, offset.astype(float), rtol=1e-12)


FAMILIES = [
    sm.families.Poisson(),
    sm.families.Gaussian(),
    sm.families.Gamma(),
    sm.families.Binomial(),
    sm.families.InverseGaussian(),
    sm.families.NegativeBinomial(alpha=1.0),
    sm.families.Tweedie(var_power=1.5),
    sm.families.Tweedie(var_power=1.5, eql=True),
]


@pytest.mark.parametrize("dtype", DTYPES, ids=lambda dt: np.dtype(dt).name)
@pytest.mark.parametrize(
    "family",
    FAMILIES,
    ids=lambda f: type(f).__name__ + ("-eql" if getattr(f, "eql", False) else ""),
)
def test_family_methods(family, dtype):
    # Direct calls of the family methods, outside GLM: integer endog and
    # var_weights overflowed, wrapped around or were half precision
    rng = np.random.default_rng(1218)
    if isinstance(family, sm.families.Binomial):
        endog = rng.integers(0, 2, 60)
        mu = rng.uniform(0.2, 0.8, 60)
    else:
        endog = rng.integers(1, 30, 60)
        mu = endog + rng.uniform(-0.4, 0.4, 60)
    var_weights = rng.integers(1, 5, 60)

    def methods(endog, var_weights):
        return (
            family.loglike_obs(endog, mu, var_weights=var_weights, scale=1.3),
            family.loglike(endog, mu, var_weights=var_weights, scale=1.3),
            family.deviance(endog, mu, var_weights=var_weights),
            family.resid_dev(endog, mu, var_weights=var_weights),
            family.resid_anscombe(endog, mu, var_weights=var_weights),
            family.starting_mu(endog),
        )

    expected = methods(endog.astype(float), var_weights.astype(float))
    actual = methods(endog.astype(dtype), var_weights.astype(dtype))
    for act, exp in zip(actual, expected, strict=True):
        assert_allclose(act, exp, rtol=1e-10)


links = sm.families.links
# Links of a mean, whose argument can be a count. The argument of a link of
# a probability is not an integer (0 and 1 map to infinity), only its linear
# predictor is used.
MEAN_LINKS = [
    links.Identity(),
    links.Log(),
    links.Power(2),
    links.Power(2.0),
    links.Power(0.5),
    links.InversePower(),
    links.InverseSquared(),
    links.NegativeBinomial(alpha=0.5),
]
PROBABILITY_LINKS = [
    links.Logit(),
    links.Probit(),
    links.Cauchy(),
    links.CLogLog(),
    links.LogLog(),
    links.LogC(),
]


def _link_methods(link, p, z):
    values = (link.inverse(z), link.inverse_deriv(z), link.inverse_deriv2(z))
    if p is None:
        return values
    return values + (link(p), link.deriv(p), link.deriv2(p))


@pytest.mark.parametrize("container", [np.asarray, pd.Series])
@pytest.mark.parametrize("dtype", DTYPES, ids=lambda dt: np.dtype(dt).name)
@pytest.mark.parametrize(
    "link",
    MEAN_LINKS + PROBABILITY_LINKS,
    ids=lambda link: (
        f"Power({link.power})" if type(link) is links.Power else type(link).__name__
    ),
)
def test_link_methods(link, dtype, container):
    # Direct calls of the link methods with integer means and linear
    # predictors: exp and log of int8 and uint8 were half precision, squares
    # overflowed and negatives of unsigned values wrapped around. np.clip of an
    # integer Series keeps its dtype, where an integer array becomes double.
    rng = np.random.default_rng(1218)
    p = None if link in PROBABILITY_LINKS else rng.integers(1, 30, 40)
    low = 0 if np.dtype(dtype).kind == "u" else -5
    z = rng.integers(low, 6, 40)
    if isinstance(link, (links.Power, links.NegativeBinomial)) and not isinstance(
        link, links.Identity
    ):
        # inside the domain of the inverse
        z = rng.integers(1, 6, 40)
        if isinstance(link, links.NegativeBinomial):
            z = -z
            if np.dtype(dtype).kind == "u":
                pytest.skip("the linear predictor is negative")
    expected = _link_methods(link, None if p is None else p.astype(float), 1.0 * z)
    actual = _link_methods(
        link,
        None if p is None else container(p.astype(dtype)),
        container(z.astype(dtype)),
    )
    for act, exp in zip(actual, expected, strict=True):
        assert_allclose(np.asarray(act), exp, rtol=1e-10)


VARIANCE_FUNCTIONS = {
    "constant": sm.families.varfuncs.constant,
    "mu": sm.families.varfuncs.mu,
    "mu_squared": sm.families.varfuncs.mu_squared,
    "mu_cubed": sm.families.varfuncs.mu_cubed,
    "Power(1.5)": sm.families.varfuncs.Power(1.5),
    "binary": sm.families.varfuncs.binary,
    "NegativeBinomial": sm.families.varfuncs.NegativeBinomial(alpha=0.5),
}


@pytest.mark.parametrize("dtype", DTYPES, ids=lambda dt: np.dtype(dt).name)
@pytest.mark.parametrize("name", sorted(VARIANCE_FUNCTIONS))
def test_variance_functions(name, dtype):
    # integer means were half precision (fabs of int8) or overflowed
    variance = VARIANCE_FUNCTIONS[name]
    rng = np.random.default_rng(1218)
    if isinstance(variance, sm.families.varfuncs.Binomial):
        mu = rng.integers(0, 2, 40)
    else:
        mu = rng.integers(1, 30, 40)
    for method in (variance, variance.deriv):
        assert_allclose(
            method(mu.astype(dtype)), method(mu.astype(float)), rtol=1e-10
        )


@pytest.mark.parametrize("dtype", ["uint8", "UInt8", "Int8", "int16", "bool"])
@pytest.mark.parametrize("frame", [False, True], ids=["Series", "DataFrame"])
def test_statespace_diff_pandas(dtype, frame):
    # Series.diff wraps around for uint8, keeps nullable integer dtypes and
    # takes the xor of bool
    kind = {"uint8": np.uint8, "UInt8": np.uint8, "Int8": np.int8}.get(dtype, np.int16)
    values = Maker(np.float64, kind)(40)
    if dtype == "bool":
        values = values % 2
    data = pd.Series(values).astype(dtype)
    if frame:
        data = pd.DataFrame({"x": data, "y": np.arange(40, dtype=np.float32)})
    kwargs = {"k_diff": 1, "k_seasonal_diff": 1, "seasonal_periods": 4}
    expected = diff(np.asarray(data, dtype=float), **kwargs)
    actual = diff(data, **kwargs)
    assert isinstance(actual, type(data))
    assert_allclose(np.asarray(actual, dtype=float), expected, rtol=1e-12)
    if frame:
        assert actual["y"].dtype == np.float32


@pytest.mark.parametrize("dtype", ["int8", "uint8", "int16", "Int8", "bool"])
def test_integer_frame_columns(dtype):
    # the integer columns of a DataFrame were not converted, so squares, sums
    # and products of small integer data overflowed or wrapped around
    kind = np.uint8 if dtype == "uint8" else np.int8
    values = Maker(np.float64, kind)((60, 2))
    if dtype == "bool":
        values = values % 2
    data = pd.DataFrame(values, columns=["a", "a"]).astype(dtype)
    data["z"] = np.linspace(-1, 1, 60, dtype=np.float32)
    weights = np.linspace(0.5, 1.5, 60)
    # the float32 column is kept, so the results agree to single precision
    expected = data.astype(float)
    assert_allclose(sumofsq(data), sumofsq(expected), rtol=1e-6)
    actual = cov_weighted(data, weights)
    for act, exp in zip(actual, cov_weighted(expected, weights), strict=True):
        assert_allclose(np.asarray(act), np.asarray(exp), rtol=1e-6)


@pytest.mark.parametrize("dtype", ["Int8", "UInt8", "Int16"])
def test_nullable_integer_frame_endog(dtype):
    # a DataFrame endog with nullable integer columns was an object array
    kind = np.uint8 if dtype == "UInt8" else np.int8
    values = Maker(np.float64, kind)((80, 2))
    expected = sm.tsa.VAR(pd.DataFrame(values, columns=["a", "b"])).fit(1)
    data = pd.DataFrame(values, columns=["a", "b"]).astype(dtype)
    res = sm.tsa.VAR(data).fit(1)
    assert_allclose(res.params, expected.params, rtol=1e-12)


def test_nan_dot_bool():
    # two boolean arrays gave a boolean product, so 2 became True
    a = np.array([[True, False], [True, True]])
    b = np.array([[True, True], [False, True]])
    expected = a.astype(np.float64) @ b.astype(np.float64)
    res = nan_dot(a, b)
    assert res.dtype == np.float64
    assert_allclose(res, expected, rtol=1e-15)


def test_beta_model_bool_frame_exog_precision():
    # boolean dummies in a DataFrame made an object array
    rng = np.random.default_rng(1218)
    exog = sm.add_constant(rng.standard_normal(200))
    dummy = rng.random(200) < 0.5
    endog = rng.beta(2 + dummy, 3, size=200)
    frame = pd.DataFrame({"const": 1.0, "dummy": dummy})
    expected = BetaModel(endog, exog, exog_precision=frame.astype(float))
    model = BetaModel(endog, exog, exog_precision=frame)
    params = np.array([0.1, 0.2, 1.5, 0.5])
    assert_allclose(model.loglike(params), expected.loglike(params), rtol=1e-12)
    new = {"exog": exog[:5], "which": "precision"}
    assert_allclose(
        model.predict(params, exog_precision=frame[:5], **new),
        expected.predict(params, exog_precision=frame.astype(float)[:5], **new),
        rtol=1e-12,
    )


def test_emplike_aft_bool_censors():
    rng = np.random.default_rng(1218)
    exog = sm.add_constant(rng.standard_normal(60))
    endog = np.exp(1 + 0.5 * exog[:, 1] + 0.3 * rng.standard_normal(60))
    censors = rng.random(60) < 0.8
    expected = emplikeAFT(endog, exog, censors.astype(float)).fit().params
    actual = emplikeAFT(endog, exog, censors).fit().params
    assert_allclose(actual, expected, rtol=1e-10)


@pytest.mark.parametrize("dtype", [int, np.int8, np.uint8, np.int16])
def test_companion_matrix_integer_coefficients(dtype):
    # the coefficients are divided by the leading one, 2, and negated
    polynomial = np.array([2, 1, 3], dtype=dtype)
    expected = companion_matrix(polynomial.astype(float))
    assert_allclose(expected, [[-0.5, 1.0], [-1.5, 0.0]], rtol=1e-12)
    assert_allclose(companion_matrix(polynomial), expected, rtol=1e-12)
    assert_allclose(companion_matrix(polynomial.tolist()), expected, rtol=1e-12)
    # matrix coefficients, with a leading matrix that is not the identity,
    # with the identity given as 1, and stacked in a 3-dim array
    leading = 2 * np.eye(2, dtype=dtype)
    lag = np.array([[1, 2], [3, 4]], dtype=dtype)
    for coefficients in ([leading, lag], [1, lag], np.stack([leading, lag])):
        expected = companion_matrix([np.asarray(c, dtype=float) for c in coefficients])
        assert_allclose(companion_matrix(coefficients), expected, rtol=1e-12)


@pytest.mark.parametrize(
    "polynomial, invertible",
    # 2 - L - L**2 = (1 - L)(2 + L) has a unit root
    [(np.array([2, -1, -1]), False), (np.array([4, 1, 1], dtype=np.uint8), True)],
    ids=["unit-root", "uint8"],
)
def test_is_invertible_integer_coefficients(polynomial, invertible):
    assert is_invertible(polynomial.astype(float)) == invertible
    assert is_invertible(polynomial) == invertible

