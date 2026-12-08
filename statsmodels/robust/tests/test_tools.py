"""
Created on Mar. 12, 2024 11:10:14 a.m.

Author: Josef Perktold
License: BSD-3
"""

import numpy as np
from numpy.testing import assert_allclose
import pytest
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
from statsmodels.robust.tools import (
    _get_tuning_param,
    _var_normal,
    _var_normal_jump,
    tuning_s_estimator_mean,
)
from statsmodels.tools.testing import warns_or_none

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


def test_hampel_eff():
    # we cannot solve for multiple tuning parameters
    eff = 0.95
    # tuning parameters from Menezes et al 2021
    res_eff = 1 / _var_normal_jump(Hampel(a=1.35, b=2.70, c=5.40))
    assert_allclose(res_eff, eff, atol=0.005)


def test_tuning_biweight():
    # regression numbers but verified at 5 decimals
    norm = TukeyBiweight()
    res = tuning_s_estimator_mean(norm, breakdown=0.5)
    res1 = [0.28682611623149523, 1.5476449837305166, 0.1996004163055662]
    assert_allclose(res.all[1:], res1, rtol=1e-7)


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
