"""
Tests for RLMDetS and RLMDetSMM (statsmodels.robust.resistant_linear_model).

Neither estimator has a closed-form solution, so correctness is checked
three independent ways:

* the M-scale defining equation ``sum(rho(resid / scale)) / (nobs -
  k_params) == scale_bias`` must hold at the returned ``(params, scale)``,
  and the S-estimating equations use the same scale;
* on the stackloss data, both estimators match the S- and MM-estimates of
  R robustbase ``lmrob``, which uses the same definition of the M-scale;
* under gross contamination, both estimators must recover the true
  regression coefficients far better than OLS, which is the entire
  reason to use them.
"""
from pathlib import Path

import numpy as np
from numpy.testing import assert_allclose
import pytest
from scipy import optimize, stats

import statsmodels.api as sm
from statsmodels.robust import norms
from statsmodels.robust.resistant_linear_model import (
    DetSStartResult,
    RLMDetS,
    RLMDetSMM,
)
from statsmodels.robust.robust_linear_model import RLM

from .results.results_robust_r import results_r

cur_dir = Path(__file__).parent.resolve()


def _moment_condition(mod, res, rtol=1e-4):
    """(params, scale) satisfy the S-estimator's M-scale equation.

    Only valid where the scale was solved from the residuals with
    ``mod.norm``/``mod.mscale`` -- i.e. for ``RLMDetS.fit`` and for the
    M-scale fit of ``RLMDetSMM.fit``'s second (M) stage, not for its
    fixed-scale fit, which does not re-solve the scale equation at all.

    The M-scale divides the sum of rho by the residual degrees of freedom,
    ``nobs - k_params``.
    """
    endog, exog = mod.endog, mod.exog
    resid = endog - exog @ res.params
    df_resid = exog.shape[0] - exog.shape[1]
    lhs = np.sum(mod.norm.rho(resid / res.scale)) / df_resid
    assert_allclose(lhs, mod.mscale.scale_bias, rtol=rtol)


def _normal_equations(mod, res, norm, atol=1e-4):
    """The weighted normal equations X' W(resid/scale) resid == 0 hold.

    This is the first-order condition any converged (weighted) IRLS fit
    satisfies for the norm that produced its final weights, regardless of
    how the scale itself was obtained -- so unlike ``_moment_condition``
    it applies uniformly to every RLMDetS/RLMDetSMM code path.
    """
    endog, exog = mod.endog, mod.exog
    resid = endog - exog @ res.params
    weights = norm.weights(resid / res.scale)
    grad = exog.T @ (weights * resid)
    assert_allclose(grad, 0, atol=atol)


def _stackloss():
    from statsmodels.datasets.stackloss import load
    data = load()
    endog = np.asarray(data.endog)
    exog = sm.add_constant(np.asarray(data.exog))
    return endog, exog


class _Biweight(norms.TukeyBiweight):
    # a user norm class, to check that the user norm is used
    pass


def _contaminated(n=200, k=3, frac=0.2, seed=12345):
    rng = np.random.default_rng(seed)
    exog = sm.add_constant(rng.standard_normal((n, k)))
    beta = np.array([1.0, 2.0, -1.5, 0.5])
    endog = exog @ beta + rng.standard_normal(n) * 0.5
    n_out = int(frac * n)
    idx = rng.choice(n, n_out, replace=False)
    endog[idx] += rng.choice([-1, 1], n_out) * rng.uniform(15, 25, n_out)
    return endog, exog, beta


# R 4.6.2, robustbase 0.99-7, with the biweight constants of statsmodels:
#   c_s <- 1.547645; bb <- 0.1996 / (c_s^2 / 6)
#   ctrl <- lmrob.control(nResample = 5000, tuning.chi = c_s, bb = bb,
#       tuning.psi = 4.685065, k.max = 1000, refine.tol = 1e-13,
#       rel.tol = 1e-13, maxit.scale = 1000, scale.tol = 1e-15,
#       solve.tol = 1e-14, max.it = 1000)
#   fit <- lmrob(stack.loss ~ ., data = stackloss, control = ctrl)
#   fit$init.S$coefficients; fit$init.S$scale; coef(fit)
LMROB_STACKLOSS_S_PARAMS = np.array(
    [-36.925410644785735, 0.84957479086115173, 0.43047405615658324,
     -0.073539017624212596]
)
LMROB_STACKLOSS_S_SCALE = 1.9123520385302704
LMROB_STACKLOSS_MM_PARAMS = np.array(
    [-41.524616505894166, 0.93884544462028019, 0.57955310927939163,
     -0.11292186459247516]
)


class TestRLMDetS:

    def test_fit_moment_condition_and_start_results(self):
        endog, exog = _stackloss()
        mod = RLMDetS(endog, exog, breakdown_point=0.5)
        res = mod.fit(h=14)
        _moment_condition(mod, res)

        assert res.model_dets is mod
        results_iter = res._results.results_iter
        assert len(results_iter) > 0
        for entry in results_iter.values():
            assert isinstance(entry, DetSStartResult)
            assert entry.scale > 0
            assert entry.params.shape == (exog.shape[1],)

    def test_fit_beats_ols_under_contamination(self):
        endog, exog, beta = _contaminated()
        mod = RLMDetS(endog, exog)
        res = mod.fit(h=120)
        ols = sm.OLS(endog, exog).fit()

        err_dets = np.linalg.norm(res.params - beta)
        err_ols = np.linalg.norm(ols.params - beta)
        assert err_dets < 0.3
        assert err_dets < 0.3 * err_ols
        _moment_condition(mod, res)
        _normal_equations(mod, res, mod.norm)

    def test_s_estimating_equations(self):
        # The S-estimate minimizes the M-scale s(params). At the minimum, the
        # first order conditions sum(psi(resid / s) * x) = 0 hold with the
        # same s. The biweight rho and psi are written out, and the scale is
        # found by root finding.
        endog, exog = _stackloss()
        res = RLMDetS(endog, exog).fit(h=14)
        c, scale_bias = 1.547645, 0.1996
        nobs, k_params = exog.shape
        resid = endog - exog @ res.params

        def rho(u):
            return c**2 / 6 * (1 - np.clip(1 - (u / c) ** 2, 0, None) ** 3)

        def scale_equation(s):
            return rho(resid / s).sum() / (nobs - k_params) - scale_bias

        s = optimize.brentq(scale_equation, 0.1, 100, xtol=1e-14, rtol=1e-14)
        # the M-scale iteration stops at a relative change of 1e-6
        assert_allclose(res.scale, s, rtol=1e-5)
        u = resid / s
        psi = u * np.clip(1 - (u / c) ** 2, 0, None) ** 2
        # zero, so atol, after dividing by the size of the terms of each sum
        score = exog.T @ psi / (np.abs(exog.T) @ np.abs(psi))
        assert_allclose(score, 0, atol=1e-5)

    def test_stackloss_lmrob(self):
        endog, exog = _stackloss()
        mod = RLMDetS(endog, exog)
        res = mod.fit(h=14)
        assert_allclose(res.params, LMROB_STACKLOSS_S_PARAMS, rtol=1e-5)
        assert_allclose(res.scale, LMROB_STACKLOSS_S_SCALE, rtol=1e-5)
        _moment_condition(mod, res)
        # the summary names the norm of the M-scale
        assert "Scale Est.:        TukeyBiweight(c=1.547645)" in str(res.summary())

    def test_start_params_extra(self):
        endog, exog = _stackloss()
        mod = RLMDetS(endog, exog)
        ols_params = sm.OLS(endog, exog).fit().params
        res = mod.fit(h=14, start_params_extra=[np.asarray(ols_params)])
        _moment_condition(mod, res)

    def test_univariate_quantile_start(self):
        # exog is constant-only, so data_start is empty and
        # _get_start_params falls back to endog quantiles.
        endog, _ = _stackloss()
        exog = np.ones((len(endog), 1))
        mod = RLMDetS(endog, exog)

        starts = mod._get_start_params(h=14)
        assert len(starts) == 3
        assert_allclose(sorted(s[0] for s in starts),
                        np.quantile(endog, [0.25, 0.5, 0.75]))

        res = mod.fit(h=14)
        _moment_condition(mod, res)

    def test_include_endog_and_col_indices(self):
        endog, exog = _stackloss()
        n_extra = exog.shape[1] - 1

        mod = RLMDetS(endog, exog, include_endog=True)
        assert mod.data_start.shape == (len(endog), n_extra + 1)
        res = mod.fit(h=14)
        _moment_condition(mod, res)

        mod2 = RLMDetS(endog, exog, col_indices=[1, 2])
        assert mod2.data_start.shape == (len(endog), 2)
        res2 = mod2.fit(h=14)
        _moment_condition(mod2, res2)

    @pytest.mark.parametrize("breakdown_point", [0.25, 0.5])
    def test_norm_is_retuned(self, breakdown_point):
        # a user norm is retuned to the breakdown point, without changing the
        # instance that was passed, so the result does not depend on its c
        endog, exog = _stackloss()
        norm = _Biweight(c=4.685)
        mod = RLMDetS(endog, exog, norm=norm, breakdown_point=breakdown_point)
        c, _, scale_bias = norms.TukeyBiweight.get_tuning(bp=breakdown_point)
        assert_allclose(norm.c, 4.685, rtol=1e-15)
        assert type(mod.norm) is _Biweight
        assert_allclose(mod.norm.c, c, rtol=1e-15)
        assert_allclose(mod.mscale.scale_bias, scale_bias, rtol=1e-15)
        # the usual constants of the biweight S-estimator with 50% and 25%
        # breakdown point, c = 1.548 and 2.937
        assert_allclose(c, {0.25: 2.937, 0.5: 1.548}[breakdown_point], rtol=4e-4)
        mod_default = RLMDetS(endog, exog, breakdown_point=breakdown_point)
        res = mod.fit(h=14)
        res_default = mod_default.fit(h=14)
        assert_allclose(res.params, res_default.params, rtol=1e-12)
        assert_allclose(res.scale, res_default.scale, rtol=1e-12)
        _moment_condition(mod, res)


class TestRLMDetSMM:

    def test_fit_default_h(self):
        # Regression test: h=None previously reached np.argpartition(d,
        # None) inside _get_detcov_startidx and raised a bare
        # "TypeError: Partition index must be integer" -- fit()'s
        # documented default was unreachable.
        endog, exog = _stackloss()
        mod = RLMDetSMM(endog, exog)
        res = mod.fit()
        assert np.isfinite(res.scale)
        assert res.scale > 0
        assert res._results.results_dets is not None
        # The IRLS of the second stage stops after the default 50 iterations
        # and the normal equations hold to about 1e-3, X is of order 10.
        _normal_equations(mod, res, mod.norm_mean, atol=2e-3)

    def test_fit_beats_ols_under_contamination(self):
        endog, exog, beta = _contaminated()
        mod = RLMDetSMM(endog, exog, efficiency=0.95)
        res = mod.fit(h=120)
        ols = sm.OLS(endog, exog).fit()

        err_detsmm = np.linalg.norm(res.params - beta)
        err_ols = np.linalg.norm(ols.params - beta)
        assert err_detsmm < 0.3
        assert err_detsmm < 0.3 * err_ols
        _normal_equations(mod, res, mod.norm_mean)

    @pytest.mark.parametrize("scale_binding", [True, False])
    def test_stackloss_lmrob(self, scale_binding):
        endog, exog = _stackloss()
        mod = RLMDetSMM(endog, exog)
        res = mod.fit(h=14, scale_binding=scale_binding)
        # The M-scale of the second stage is not smaller than the S-scale, so
        # both return the MM-estimate with the scale of the S-estimate.
        assert_allclose(res.params, LMROB_STACKLOSS_MM_PARAMS, rtol=1e-5)
        assert_allclose(res.scale, LMROB_STACKLOSS_S_SCALE, rtol=1e-5)
        _normal_equations(mod, res, mod.norm_mean)
        # the second stage alone, from the S-estimate of lmrob
        start = (LMROB_STACKLOSS_S_PARAMS, LMROB_STACKLOSS_S_SCALE)
        res_mm = mod.fit(start=start, scale_binding=True)
        assert_allclose(res_mm.params, LMROB_STACKLOSS_MM_PARAMS, rtol=1e-6)

    def test_ols_start_mscale_second_stage(self):
        # From an OLS start on contaminated data, the M-scale of the second
        # stage is far below the OLS scale, so that fit is returned. Its scale
        # is the M-scale of its residuals.
        endog, exog, _ = _contaminated()
        ols = sm.OLS(endog, exog).fit()
        mod = RLMDetSMM(endog, exog)
        res = mod.fit(start=(ols.params, np.sqrt(ols.scale)))
        assert res.scale < np.sqrt(ols.scale) / 5
        _moment_condition(mod, res)
        _normal_equations(mod, res, mod.norm_mean)

    def test_efficiency_close_to_ols_on_clean_data(self):
        rng = np.random.default_rng(999)
        n, k = 300, 3
        exog = sm.add_constant(rng.standard_normal((n, k)))
        beta = np.array([1.0, 2.0, -1.5, 0.5])
        endog = exog @ beta + rng.standard_normal(n) * 0.5

        mod = RLMDetSMM(endog, exog, efficiency=0.95)
        res = mod.fit(h=200)
        ols = sm.OLS(endog, exog).fit()
        assert_allclose(res.params, ols.params, atol=0.25)
        _normal_equations(mod, res, mod.norm_mean)

    @pytest.mark.parametrize("kwds", [{"maxiter": 1}, {"tol": 1e-2}])
    @pytest.mark.parametrize("scale_binding", [True, False])
    def test_second_stage_options(self, scale_binding, kwds):
        endog, exog = _stackloss()
        mod = RLMDetSMM(endog, exog)
        # A start scale much larger than the M-scale of the residuals, so that
        # scale_binding=False returns the fit with the reestimated scale
        start_params = sm.OLS(endog, exog).fit().params
        start = (start_params, 30.0)
        res = mod.fit(start=start, scale_binding=scale_binding, **kwds)

        mod_m = RLM(endog, exog, M=mod.norm_mean)
        if scale_binding:
            res_m = mod_m.fit(
                start_params=start_params,
                start_scale=30.0,
                update_scale=False,
                **kwds,
            )
        else:
            res_m = mod_m.fit(
                start_params=start_params, scale_est=mod._scale_est, **kwds
            )
        assert_allclose(res.params, res_m.params, rtol=1e-12)
        assert_allclose(res.scale, res_m.scale, rtol=1e-12)
        assert res.fit_history["iteration"] == res_m.fit_history["iteration"]
        default = mod.fit(start=start, scale_binding=scale_binding)
        assert res.fit_history["iteration"] < default.fit_history["iteration"]

    def test_scale_binding(self):
        endog, exog = _stackloss()
        mod = RLMDetSMM(endog, exog)
        res = mod.fit(h=14, scale_binding=True)
        assert np.isfinite(res.scale)
        assert res.scale > 0
        assert res._results.results_dets is not None
        _normal_equations(mod, res, mod.norm_mean)

    def test_start_tuple_skips_s_stage(self):
        endog, exog = _stackloss()
        res_s = RLMDetS(endog, exog).fit(h=14)

        mod = RLMDetSMM(endog, exog)
        res = mod.fit(start=(np.asarray(res_s.params), res_s.scale))
        assert res._results.results_dets is None
        assert np.isfinite(res.scale)
        assert res.scale > 0
        _normal_equations(mod, res, mod.norm_mean)

    @pytest.mark.parametrize("scale_binding", [True, False])
    def test_start_scale_too_large(self, scale_binding):
        # With a start scale much larger than the M-scale of the residuals,
        # scale_binding=False returns the fit with the reestimated M-scale,
        # scale_binding=True the fit with the scale fixed at the start scale.
        endog, exog = _stackloss()
        start_params = sm.OLS(endog, exog).fit().params
        start_scale = 30.0
        mod = RLMDetSMM(endog, exog)
        res = mod.fit(start=(start_params, start_scale), scale_binding=scale_binding)
        assert res._results.results_dets is None
        if scale_binding:
            assert_allclose(res.scale, start_scale, rtol=1e-15)
            assert res.fit_options["scale_est"] == "fixed"
        else:
            assert res.scale < start_scale / 5
            assert res.fit_options["scale_est"] != "fixed"
        _normal_equations(mod, res, mod.norm_mean)

    def test_norm_is_retuned(self):
        # a user norm is retuned to the efficiency in the second stage, and to
        # the breakdown point in the first stage, so the result does not
        # depend on its c
        endog, exog = _stackloss()
        norm = _Biweight(c=2.0)
        mod = RLMDetSMM(endog, exog, norm=norm, efficiency=0.95)
        assert_allclose(norm.c, 2.0, rtol=1e-15)
        assert type(mod.norm) is _Biweight
        assert type(mod.norm_mean) is _Biweight
        # 4.685 is the usual constant for 95% efficiency at the normal
        assert_allclose(mod.norm_mean.c, 4.685, rtol=1e-4)
        assert_allclose(
            mod.norm_mean.c, norms.TukeyBiweight.get_tuning(eff=0.95)[0], rtol=1e-15
        )
        assert_allclose(
            mod.norm.c, norms.TukeyBiweight.get_tuning(bp=0.5)[0], rtol=1e-15
        )
        res = mod.fit(h=14)
        res_default = RLMDetSMM(endog, exog, efficiency=0.95).fit(h=14)
        assert_allclose(res.params, res_default.params, rtol=1e-12)
        assert_allclose(res.scale, res_default.scale, rtol=1e-12)
        _normal_equations(mod, res, mod.norm_mean)

    @pytest.mark.parametrize("breakdown_point", [0.25, 0.5])
    def test_breakdown_point_passthrough(self, breakdown_point):
        endog, exog = _stackloss()
        mod = RLMDetSMM(endog, exog, breakdown_point=breakdown_point)
        assert mod.breakdown_point == breakdown_point
        res = mod.fit(h=14)
        assert np.isfinite(res.scale)
        assert res.scale > 0
        _normal_equations(mod, res, mod.norm_mean)


def _data(name):
    if name == "stackloss":
        return _stackloss()
    data = sm.datasets.statecrime.load_pandas().data
    exog = data[["urban", "poverty", "hs_grad", "single"]]
    return data["murder"].to_numpy(), sm.add_constant(exog).to_numpy()


# In both tests rtol is limited by the relative tolerance 1e-6 of the M-scale


@pytest.mark.parametrize("kwds", [{}, {"include_endog": True}, {"col_indices": [1, 2]}])
@pytest.mark.parametrize("breakdown_point", [0.5, 0.25, 0.1])
@pytest.mark.parametrize("name", ["crime", "stackloss"])
def test_dets_lmrob(name, breakdown_point, kwds):
    # The options change the starting sets, not the S-estimate. The standard
    # errors are those of .vcov.w with the options for H1.
    endog, exog = _data(name)
    mod = RLMDetS(endog, exog, breakdown_point=breakdown_point, **kwds)
    res = mod.fit(h=len(endog) // 2 + 1, maxiter=1000)
    expected = results_r[f"lmrob_s_{name}_{breakdown_point}"]
    assert_allclose(res.params, expected["params"], rtol=1e-5)
    assert_allclose(res.scale, expected["scale"], rtol=5e-6)
    assert_allclose(res.bse, expected["bse"], rtol=1e-5)
    _check_inference(res, expected)


@pytest.mark.parametrize(
    "breakdown_point, efficiency", [(0.5, 0.95), (0.5, 0.85), (0.5, 0.99), (0.25, 0.95)]
)
@pytest.mark.parametrize("name", ["crime", "stackloss"])
def test_detsmm_lmrob(name, breakdown_point, efficiency):
    endog, exog = _data(name)
    mod = RLMDetSMM(
        endog, exog, breakdown_point=breakdown_point, efficiency=efficiency
    )
    res = mod.fit(maxiter=1000, tol=1e-12)
    expected = results_r[f"lmrob_mm_{name}_{breakdown_point}_{efficiency}"]
    assert_allclose(res.params, expected["params"], rtol=1e-5)
    assert_allclose(res.scale, expected["scale"], rtol=5e-6)
    assert_allclose(res.bse, expected["bse"], rtol=1e-5)
    _check_inference(res, expected)


def _check_inference(res, expected):
    # inference uses the normal distribution
    tvalues = expected["params"] / expected["bse"]
    assert_allclose(res.tvalues, tvalues, rtol=1e-5)
    # the smallest p-value is 5e-34, its relative error is about 140 times larger
    assert_allclose(res.pvalues, 2 * stats.norm.sf(np.abs(tvalues)), rtol=2e-3)
    half_width = stats.norm.ppf(0.975) * expected["bse"]
    ci = np.column_stack(
        (expected["params"] - half_width, expected["params"] + half_width)
    )
    assert_allclose(res.conf_int(), ci, rtol=1e-4)
