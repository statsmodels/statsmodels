"""
Tests, profile likelihoods, crossed effects and penalized fits of MixedLM
against R

The reference values are from the R packages lme4, nlme, car and glmnet, see
results/generate_results_mixedlm_inference.R.
"""

from pathlib import Path

import numpy as np
from numpy.testing import assert_allclose
import pandas as pd
import pytest

from statsmodels.base import _penalties as penalties
from statsmodels.regression.mixed_linear_model import MixedLM

RESULTS_DIR = Path(__file__).parent / "results"
RESULTS = pd.read_csv(RESULTS_DIR / "results_mixedlm_inference.csv")


def reference(case, columns=None):
    values = RESULTS.loc[RESULTS["case"] == case, "value"].to_numpy()
    assert len(values) > 0
    if columns is not None:
        # R stores matrices by column
        values = values.reshape(-1, columns, order="F")
    return values


@pytest.fixture(scope="module")
def dietox():
    data = pd.read_csv(RESULTS_DIR / "dietox.csv")
    data["Time2"] = data["Time"] ** 2 / 10
    return data


@pytest.fixture(scope="module")
def res_dietox(dietox):
    # REML with a random intercept
    mod = MixedLM.from_formula("Weight ~ Time + Time2 + C(Cu)", dietox, groups="Pig")
    # the fixed effects are Intercept, Cu 2, Cu 3, Time, Time2; the order in R
    # is Intercept, Time, Time2, Cu 2, Cu 3
    assert mod.exog_names[1:3] == ["C(Cu)[T.2]", "C(Cu)[T.3]"]
    return mod.fit(gtol=1e-8)


ORDER = [0, 3, 4, 1, 2]
CU = np.eye(5)[1:3]
CONTRASTS = np.array([[0, -1, 1, 0, 0], [0, 0, 0, 10, 1.0]])


@pytest.mark.parametrize("use_t", [True, False])
def test_t_test(res_dietox, use_t):
    # The t distribution of MixedLM has nobs - rank(X) degrees of freedom,
    # which are those of nlme::gls with exchangeable errors, the same model.
    # The normal distribution is the default, as Wald intervals of lme4.
    res = res_dietox.t_test(np.eye(5)[ORDER], use_t=use_t)
    assert_allclose(res.statistic.ravel(), reference("t_value"), rtol=1e-6)
    ci = reference("conf_int_t" if use_t else "conf_int_z", columns=2)
    assert_allclose(res.conf_int(), ci, rtol=1e-6)
    if use_t:
        # rtol: a p-value of 1e-200 magnifies the difference of the statistics
        assert res.df_denom == 861 - 5
        assert_allclose(res.pvalue, reference("t_pvalue"), rtol=1e-3)
    else:
        assert_allclose(res.statistic.ravel(), reference("z_value"), rtol=1e-6)


def test_f_test(res_dietox):
    # F tests with nobs - rank(X) denominator degrees of freedom of nlme::gls
    fvalue, pvalue, df_num = reference("cu_F")
    res = res_dietox.f_test(CU)
    assert_allclose(res.statistic, fvalue, rtol=1e-6)
    assert_allclose(res.pvalue, pvalue, rtol=1e-6)
    assert (res.df_num, res.df_denom) == (df_num, 861 - 5)

    for j, contrast in enumerate(CONTRASTS, start=1):
        fvalue, pvalue = reference(f"contrast_F_{j}")
        res = res_dietox.f_test(contrast)
        assert_allclose(res.statistic, fvalue, rtol=1e-6)
        assert_allclose(res.pvalue, pvalue, rtol=1e-3)
        res = res_dietox.t_test(contrast, use_t=True, future_shape=True)
        assert_allclose(res.statistic**2, [fvalue], rtol=1e-6)
        assert_allclose(res.pvalue, [pvalue], rtol=1e-3)


@pytest.mark.parametrize(
    "case, restriction",
    [("cu_chi2", CU), ("contrasts_chi2", (CONTRASTS, np.array([1.0, 60.0])))],
)
def test_wald_test(res_dietox, case, restriction):
    statistic, pvalue, df = reference(case)
    res = res_dietox.wald_test(restriction, scalar=True)
    assert_allclose(res.statistic, statistic, rtol=1e-6)
    assert_allclose(res.pvalue, pvalue, rtol=1e-6)
    assert res.df_denom == df


@pytest.mark.parametrize("reml", [True, False])
def test_crossed(reml):
    # crossed random effects: one group with two variance components
    data = pd.read_csv(RESULTS_DIR / "penicillin.csv")
    data["one"] = 1
    mod = MixedLM.from_formula(
        "diameter ~ 1",
        data,
        groups="one",
        re_formula="0",
        vc_formula={"plate": "0 + C(plate)", "sample": "0 + C(sample)"},
    )
    res = mod.fit(reml=reml, gtol=1e-8)
    suffix = "reml" if reml else "ml"
    params, bse, plate, sample, scale, llf = reference(f"crossed_{suffix}")
    assert_allclose(res.fe_params, params, rtol=1e-8)
    assert_allclose(res.llf, llf, rtol=1e-9)
    assert_allclose(res.vcomp, [plate, sample], rtol=1e-5)
    assert_allclose(res.scale, scale, rtol=1e-6)
    assert_allclose(res.bse_fe, bse, rtol=1e-5)
    # BLUPs of the plates, then of the samples, with their joint conditional
    # covariance (the reference has the entries of two plates, the last plate
    # and two samples)
    ranef = res.random_effects[1]
    assert_allclose(ranef, reference(f"crossed_ranef_{suffix}"), rtol=1e-5, atol=1e-8)
    cov = np.asarray(res.random_effects_cov[1])
    ix = np.array([1, 2, 24, 25, 30]) - 1
    expected = reference(f"crossed_condvar_{suffix}", columns=5)
    assert_allclose(cov[np.ix_(ix, ix)], expected, rtol=1e-5)


def test_random_effects_cov_nested():
    pastes = pd.read_csv(RESULTS_DIR / "pastes.csv")
    res = MixedLM.from_formula(
        "strength ~ 1",
        pastes,
        groups="batch",
        re_formula="1",
        vc_formula={"cask": "0 + C(cask)"},
    ).fit(gtol=1e-8)
    batch, cask = reference("nested_condvar")
    diag = np.diag(res.random_effects_cov["A"])
    assert_allclose(diag, [batch, cask, cask, cask], rtol=1e-5)


@pytest.mark.parametrize("reml", [True, False])
@pytest.mark.parametrize("alpha", [5, 15, 30, 60])
def test_fit_regularized_l1(alpha, reml):
    # glmnet on data whitened with the variances of lme4. For the penalty
    # alpha of MixedLM, lambda of glmnet is alpha / (2 nobs).
    data = pd.read_csv(RESULTS_DIR / "mixedlm_penalized.csv")
    exog = data[["x1", "x2", "x3", "x4", "x5"]].to_numpy()
    mod = MixedLM(data["y"].to_numpy(), exog, data["g"].to_numpy())
    res = mod.fit_regularized(alpha=alpha, reml=reml, gtol=1e-8, ptol=1e-10)
    expected = reference(f"lasso_{'reml' if reml else 'ml'}_{alpha}")
    # atol: glmnet sets coefficients to exactly zero
    assert_allclose(res.fe_params, expected[:-1], rtol=1e-6, atol=1e-10)
    assert_allclose(res.llf, expected[-1], rtol=1e-9)


@pytest.mark.parametrize("reml", [True, False])
@pytest.mark.parametrize("use_regularized", [True, False])
def test_fe_pen_l2(use_regularized, reml):
    # ridge regression on data whitened with the variances of lme4
    data = pd.read_csv(RESULTS_DIR / "mixedlm_penalized.csv")
    exog = data[["x1", "x2", "x3", "x4", "x5"]].to_numpy()
    mod = MixedLM(data["y"].to_numpy(), exog, data["g"].to_numpy())
    pen = penalties.L2()
    if use_regularized:
        res = mod.fit_regularized(method=pen, alpha=10, reml=reml, gtol=1e-8)
    else:
        pen.alpha = 10
        res = mod.fit(fe_pen=pen, reml=reml, gtol=1e-8)
    expected = reference(f"ridge_{'reml' if reml else 'ml'}")
    assert_allclose(res.fe_params, expected[:-1], rtol=1e-6)
    assert_allclose(res.llf, expected[-1], rtol=1e-9)


@pytest.mark.parametrize("reml", [True, False])
def test_cov_pen_psd(reml):
    # The penalty -weight * logdet(cov_re / scale) is a Wishart prior of blme
    # with df = 2 * weight + k_re + 1 and infinite scale.
    data = pd.read_csv(RESULTS_DIR / "mixedlm_optimum.csv")
    data = data[data["case"] == "slope_reml"]
    mod = MixedLM.from_formula("y ~ x + z", data, groups="g", re_formula="~x")
    res = mod.fit(cov_pen=penalties.PSD(weight=0.75), reml=reml, gtol=1e-8)
    expected = reference(f"cov_pen_{'reml' if reml else 'ml'}")
    assert_allclose(res.fe_params, expected[:3], rtol=1e-5)
    assert_allclose(res.bse_fe, expected[3:6], rtol=1e-5)
    cov_re = np.asarray(res.cov_re)[np.tril_indices(2)]
    assert_allclose(cov_re, expected[6:9], rtol=1e-4)
    assert_allclose(res.scale, expected[9], rtol=1e-5)


def test_bse_observed_information():
    # The standard errors of MixedLM are from the Hessian in all parameters.
    # lme4 has those of the expected information, inv(X' V^-1 X), which are the
    # same only if the fixed effects are uncorrelated with the variances, as in
    # the data of the tests above.
    data = pd.read_csv(RESULTS_DIR / "mixedlm_optimum.csv")
    data = data[data["case"] == "slope_ml"]
    mod = MixedLM.from_formula("y ~ x + z", data, groups="g", re_formula="~x")
    res = mod.fit(gtol=1e-8)
    expected = reference("observed_information")
    assert_allclose(res.fe_params, expected[:3], rtol=1e-5)
    assert_allclose(res.bse_fe, expected[3:], rtol=1e-5)

    # inv(X' V^-1 X) at the estimates
    xvx = 0
    for x, z in zip(mod.exog_li, mod.exog_re_li, strict=True):
        v = res.scale * np.eye(len(z)) + z @ np.asarray(res.cov_re) @ z.T
        xvx = xvx + x.T @ np.linalg.solve(v, x)
    bse = np.sqrt(np.diag(np.linalg.inv(xvx)))
    assert_allclose(bse, reference("expected_information")[3:], rtol=1e-5)
