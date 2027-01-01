"""
Created on Mar. 12, 2024 11:10:14 a.m.

Author: Josef Perktold
License: BSD-3
"""

import itertools

import numpy as np
from numpy.testing import assert_allclose
import pytest
from scipy import integrate, stats
from scipy.integrate import IntegrationWarning

from statsmodels.robust.norms import (
    AndrewWave,
    Hampel,
    HuberT,
    StudentT,
    TrimmedMean,
    TukeyBiweight,
    TukeyQuartic,
)
import statsmodels.robust.tools as rtools
from statsmodels.robust.tools import (
    _get_tuning_param,
    _var_normal,
    _var_normal_jump,
    eff_mvmean,
    eff_mvshape,
    scale_bias_cov,
    scale_bias_cov_biw,
    tukeybiweight_mvmean_eff,
    tuning_m_cov_eff,
    tuning_s_cov,
    tuning_s_estimator_mean,
)
from statsmodels.tools.testing import warns_or_none

from .results import results_norms as res_r

effs = [0.9, 0.95, 0.98, 0.99]

results_menenez = [
    (HuberT, {}, [0.9818, 1.345, 1.7459, 2.0102]),
    (TukeyBiweight, {}, [3.8827, 4.6851, 5.9207, 7.0414]),
    (TukeyQuartic, {}, [3.1576, 3.6175, 4.2103, 4.6664]),
    (TukeyQuartic, dict(k=2), [3.8827, 4.6851, 5.9207, 7.0414]),  # biweight
    (StudentT, dict(df=1), [1.7249, 2.3849, 3.3962, 4.2904]),  # Cauchy
    (AndrewWave, {}, [1.1117, 1.338, 1.6930, 2.0170]),
    # (Hampel(), [4.4209, 5.4, 7.00609, 8.0456]),ru
    # rounding problem in Hampel, menenez use a as tuning parameter
    (Hampel, {}, [4.4208, 5.5275, 7.006, 8.0456]),
    (TrimmedMean, {}, [2.5003, 2.7955, 3.1365, 3.3682]),
]


def test_tukeybiweight_mvmean_eff_km_deprecated():
    match = "tools.tukeybiweight_mvmean_eff_km is not used by statsmodels"
    with pytest.warns(FutureWarning, match=match) as rec:
        from statsmodels.robust.tools import tukeybiweight_mvmean_eff_km
    # the warning points at the caller
    assert rec[0].filename == __file__
    # Table 2 of Kudraszow and Maronna (2011), with (4, 0.95) changed
    assert len(tukeybiweight_mvmean_eff_km) == 18
    assert_allclose(tukeybiweight_mvmean_eff_km[(4, 0.95)], 5.81, rtol=1e-15)
    assert_allclose(tukeybiweight_mvmean_eff_km[(10, 0.8)], 5.39, rtol=1e-15)
    # other names still raise
    with pytest.raises(ImportError, match="cannot import name 'not_a_name'"):
        from statsmodels.robust.tools import not_a_name  # noqa: F401


@pytest.mark.slow
@pytest.mark.parametrize("case", results_menenez)
def test_eff(case):
    norm_cls, norm_kwargs, res2 = case
    norm = norm_cls(**norm_kwargs)
    use_jump = False

    if norm.continuous == 2:
        var_func = _var_normal
    else:
        var_func = _var_normal_jump
        use_jump = True

    res_eff = []
    for c in res2:
        norm._set_tuning_param(c, inplace=True)
        res_eff.append(1 / var_func(norm))

    assert_allclose(res_eff, effs, atol=0.0005)

    for c in res2:
        # bp = stats.norm.expect(lambda x : norm.rho(x)) / norm.rho(norm.c)
        norm._set_tuning_param(c, inplace=True)
        eff = 1 / var_func(norm)
        tune = _get_tuning_param(norm, eff, use_jump=use_jump)
        assert_allclose(tune, c, rtol=1e-6, atol=5e-4)


def test_var_normal_huber_closed_form():
    # psi_deriv has jumps at -c and c
    for c in (0.5, 1.345, 2.5):
        prob = 2 * stats.norm.cdf(c) - 1
        num = prob - 2 * c * stats.norm.pdf(c) + 2 * c**2 * stats.norm.sf(c)
        assert_allclose(_var_normal(HuberT(c)), num / prob**2, rtol=1e-8)


def test_tuning_s_estimator_mean_hampel_eff():
    # The efficiency was 0.29223 instead of 0.29242
    res = tuning_s_estimator_mean(Hampel(), breakdown=0.5)
    norm = Hampel()._set_tuning_param(res.param, inplace=False)
    points = [0, norm.a, norm.b, norm.c]

    def expect(func):
        # split at the jumps of psi_deriv, all functions are even
        return 2 * sum(
            integrate.quad(lambda x: func(x) * stats.norm.pdf(x), low, upp)[0]
            for low, upp in itertools.pairwise(points)
        )

    eff = expect(norm.psi_deriv) ** 2 / expect(lambda x: norm.psi(x) ** 2)
    assert_allclose(res.eff, eff, rtol=1e-6)


def test_hampel_eff():
    # we cannot solve for multiple tuning parameters
    eff = 0.95
    # tuning parameters from Menezes et al 2021
    res_eff = 1 / _var_normal_jump(Hampel(a=1.35, b=2.70, c=5.40))
    assert_allclose(res_eff, eff, atol=0.005)


@pytest.mark.parametrize("breakdown", [0.5, [0.5, 0.25]])
@pytest.mark.parametrize(
    "norm_cls, names, defaults",
    [
        (TukeyBiweight, ["c"], [4.685]),
        (TukeyQuartic, ["c", "k"], [3.61752, 4]),
    ],
)
def test_tuning_s_estimator_mean_norm_unchanged(norm_cls, names, defaults, breakdown):
    # The norm used to keep the tuning parameter of the last breakdown point,
    # so a norm reused afterwards, for example in RLM, silently had another
    # tuning parameter
    norm = norm_cls()
    res = tuning_s_estimator_mean(norm, breakdown=breakdown)
    assert_allclose([getattr(norm, name) for name in names], defaults, rtol=0)
    x = np.linspace(-10, 10, 41)
    assert_allclose(norm.psi(x), norm_cls().psi(x), rtol=0)
    if norm_cls is TukeyBiweight:
        # biweight at breakdown point 0.5, robustbase 0.99.7, R 4.6.2:
        #   uniroot(function(c) robustbase:::lmrob.bp("bisquare", c,
        #           rel.tol=1e-13) - 0.5, c(0.5, 20), tol=1e-13)$root
        assert_allclose(np.atleast_1d(res.param)[0], 1.5476449809, rtol=1e-7)


def test_tuning_biweight():
    # regression numbers but verified at 5 decimals
    norm = TukeyBiweight()
    res = tuning_s_estimator_mean(norm, breakdown=0.5)
    res1 = [0.28682611623149523, 1.5476449837305166, 0.1996004163055662]
    assert_allclose(res.all[1:], res1, rtol=1e-7)


@pytest.mark.parametrize("breakdown", [None, [0.5, 0.25], 0.3])
def test_tuning_s_estimator_mean_breakdown(breakdown):
    # tuning constant, efficiency and scale bias of the biweight S-estimator
    # of the mean, compared with values computed with robustbase
    res = tuning_s_estimator_mean(TukeyBiweight(), breakdown=breakdown)
    if breakdown is None:
        bps = [0.5, 0.45, 0.40, 0.35, 0.30, 0.25, 0.20, 0.15, 0.1, 0.05]
    else:
        bps = np.atleast_1d(breakdown).tolist()
    expected = np.array([res_r.biweight_bp[bp] for bp in bps])
    if np.ndim(breakdown) == 0 and breakdown is not None:
        # a scalar breakdown point gives scalars and a list of the four
        expected = expected[0]
        assert np.ndim(res.param) == 0
        assert isinstance(res.all, list)
    assert_allclose(res.breakdown, bps if breakdown is None else breakdown, rtol=0)
    assert_allclose(res.param, expected.T[0], rtol=1e-7)
    assert_allclose(res.eff, expected.T[1], rtol=1e-7)
    assert_allclose(res.scale_bias, expected.T[2], rtol=1e-7)
    stacked = [res.breakdown, res.eff, res.param, res.scale_bias]
    assert_allclose(res.all, np.array(stacked), rtol=0)


@pytest.mark.parametrize("bdp, k_vars", sorted(res_r.biweight_s_cov))
def test_tuning_s_cov_biweight(bdp, k_vars):
    # multivariate biweight S-estimator, compared with rrcov
    c_ref, scale_bias_ref = res_r.biweight_s_cov[(bdp, k_vars)]
    # closed form of the scale bias for the biweight
    c = tuning_s_cov(TukeyBiweight(), k_vars, breakdown_point=bdp, limits=(1, 12))
    assert_allclose(c, c_ref, rtol=1e-7)
    scale_bias, bp = scale_bias_cov_biw(c_ref, k_vars)
    assert_allclose([scale_bias, bp], [scale_bias_ref, bdp], rtol=1e-7)
    # numerical integration for a norm that is not a TukeyBiweight instance,
    # the quartic norm with power 2 is the biweight; it is not modified
    quartic = TukeyQuartic(c=3.5, k=2)
    c = tuning_s_cov(quartic, k_vars, breakdown_point=bdp)
    assert_allclose(c, c_ref, rtol=1e-7)
    assert_allclose(quartic.c, 3.5, rtol=0)
    scale_bias, bp = scale_bias_cov(TukeyBiweight(c=c_ref), k_vars)
    assert_allclose([scale_bias, bp], [scale_bias_ref, bdp], rtol=1e-7)


@pytest.mark.parametrize(
    "norm, eff, rtol",
    [
        (HuberT(), res_r.eff_huber_1345, 1e-7),
        (TukeyBiweight(), res_r.eff_biweight_4685, 1e-7),
        (Hampel(), res_r.eff_hampel_248, 1e-7),
        # 95% constants of Menezes et al. (2021), rounded
        (AndrewWave(), 0.95, 1e-4),
        (TukeyQuartic(), 0.95, 1e-6),
    ],
    ids=["HuberT", "TukeyBiweight", "Hampel", "AndrewWave", "TukeyQuartic"],
)
def test_eff_mvmean_one_dimension(norm, eff, rtol):
    # in one dimension the efficiency of the multivariate mean is the
    # relative efficiency of the M-estimator of location at the default
    # tuning constant of the norm
    res = eff_mvmean(norm, 1)
    assert_allclose(res[0], eff, rtol=rtol)
    assert_allclose(res[0], res[2] ** 2 / res[1], rtol=1e-14)


@pytest.mark.parametrize("k_vars", [1, 2, 5])
@pytest.mark.parametrize(
    "norm",
    [
        TukeyBiweight(c=5.0),
        HuberT(t=1.5),
        AndrewWave(),
        StudentT(c=2.3849),
        TukeyQuartic(),
    ],
    ids=["TukeyBiweight", "HuberT", "AndrewWave", "StudentT", "TukeyQuartic"],
)
def test_eff_mvshape_is_mvmean_two_more_dimensions(norm, k_vars):
    # A chi(k) expectation of d**2 f(d) is k times the chi(k + 2) expectation
    # of f(d). So, with alpha and beta of the mean in k + 2 dimensions,
    # a = k**2 (k + 2)**2 alpha and b = k (k + 2) beta, and the efficiency of
    # shape in k dimensions is the efficiency of the mean in k + 2 dimensions.
    eff, a, b = eff_mvshape(norm, k_vars)
    eff_mean, alpha, beta = eff_mvmean(norm, k_vars + 2)
    k = k_vars
    assert_allclose(a, k**2 * (k + 2) ** 2 * alpha, rtol=1e-7)
    assert_allclose(b, k * (k + 2) * beta, rtol=1e-7)
    assert_allclose(eff, eff_mean, rtol=1e-7)
    assert_allclose(eff, b**2 / a, rtol=1e-14)


@pytest.mark.parametrize("eff_mean", [True, False])
@pytest.mark.parametrize(
    "k_vars, efficiency, limits", [(1, 0.95, ()), (3, 0.8, (2.0, 12.0)), (10, 0.9, ())]
)
def test_tuning_m_cov_eff_biweight(k_vars, efficiency, limits, eff_mean):
    # compared with rrcov, which stops a fixed point iteration at a change
    # of 1e-8 in the tuning constant
    refs = res_r.biweight_mm_mean if eff_mean else res_r.biweight_mm_shape
    expected = refs[(k_vars, efficiency)]
    norm = TukeyBiweight()
    c = tuning_m_cov_eff(
        norm, k_vars, efficiency=efficiency, eff_mean=eff_mean, limits=limits
    )
    assert_allclose(c, expected, rtol=2e-7)
    # the norm is copied, not modified
    assert_allclose(norm.c, 4.685, rtol=0)
    # the tables have five decimals
    table = tukeybiweight_mvmean_eff(k_vars, efficiency, eff_mean=eff_mean)
    assert_allclose(table, expected, rtol=0, atol=6e-6)


def test_tukeybiweight_mvmean_eff_not_tabulated(monkeypatch):
    # an efficiency that is not tabulated is computed and cached; copies of
    # the tables keep the module state unchanged
    for name in ["tukeybiweight_mvmean_eff_d", "tukeybiweight_mvshape_eff_d"]:
        monkeypatch.setattr(rtools, name, dict(getattr(rtools, name)))
    c_shape = tukeybiweight_mvmean_eff(1, 0.92, eff_mean=False)
    c_mean = tukeybiweight_mvmean_eff(3, 0.92)
    assert rtools.tukeybiweight_mvshape_eff_d[(1, 0.92)] == c_shape
    assert rtools.tukeybiweight_mvmean_eff_d[(3, 0.92)] == c_mean
    assert_allclose(eff_mvshape(TukeyBiweight(c=c_shape), 1)[0], 0.92, rtol=1e-8)
    assert_allclose(eff_mvmean(TukeyBiweight(c=c_mean), 3)[0], 0.92, rtol=1e-8)
    # the shape efficiency in k dimensions is the mean efficiency in k + 2
    assert_allclose(c_shape, c_mean, rtol=1e-7)


@pytest.mark.parametrize("case", results_menenez)
def test_tuning_smoke(case):
    # regression numbers but verified at 5 decimals
    norm_cls, norm_kwargs, _ = case
    norm = norm_cls(**norm_kwargs)
    # norm = Norm()
    if np.isfinite(norm.max_rho()):
        # scipy quad can hit the subdivision limit for rho with kinks
        with warns_or_none(IntegrationWarning, match="The maximum number of sub"):
            res = tuning_s_estimator_mean(norm, breakdown=0.5)
        assert res is not None
