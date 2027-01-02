"""
Tests of the score test, the information matrix ratio and the information
criteria for misspecified models in statsmodels.base._parameter_inference,
through the results methods of GLM and of the discrete models.
"""

from pathlib import Path
import warnings

import numpy as np
from numpy.testing import assert_allclose, assert_equal
import pandas as pd
import pytest
from scipy import special, stats

from statsmodels.datasets import cpunish, spector
from statsmodels.discrete.discrete_model import (
    GeneralizedPoisson,
    MNLogit,
    NegativeBinomialP,
    Poisson,
)
from statsmodels.genmod import families
from statsmodels.genmod.generalized_linear_model import GLM
import statsmodels.genmod.tests.results as genmod_results
from statsmodels.regression.linear_model import OLS, WLS
from statsmodels.tools._testing import is_python_float
from statsmodels.tools.numdiff import approx_fprime, approx_hess3
from statsmodels.tools.tools import add_constant


@pytest.fixture(scope="module")
def cpunish_data():
    data = cpunish.load_pandas()
    exog = add_constant(data.exog[["INCOME", "PERPOVERTY", "PERBLACK"]])
    exog_extra = pd.DataFrame(
        {"LNVC": np.log(data.exog["VC100k96"]), "SOUTH": data.exog["SOUTH"]}
    )
    return data.endog, exog, exog_extra


@pytest.fixture(scope="module")
def poisson_data():
    rng = np.random.default_rng(97531)
    nobs = 300
    exog = add_constant(rng.standard_normal((nobs, 2)))
    exog_extra = rng.standard_normal((nobs, 2)) + 0.5
    mean = np.exp(0.2 + 0.5 * exog[:, 1] + 0.15 * exog_extra[:, 0])
    endog = rng.poisson(mean)
    return endog, exog, exog_extra


# Rao score statistic and p-value of
#   ctl <- glm.control(epsilon=1e-15, maxit=200)
#   fr <- glm(EXECUTIONS ~ INCOME + PERPOVERTY + PERBLACK, family=poisson,
#             control=ctl)
#   fu <- update(fr, . ~ . + log(VC100k96) + SOUTH)
#   anova(fr, fu, test="Rao")
# in R 4.6.2, cpunish data
RAO_POISSON = (68.634458790985406, 1.2480059023934492e-15)


@pytest.mark.parametrize(
    "route",
    [
        "glm_extra",
        "glm_constrained",
        "glm_params_constrained",
        "poisson_extra",
        "poisson_constrained",
    ],
)
def test_score_test_poisson_rao(cpunish_data, route):
    # The three ways of specifying the restricted model give the same test,
    # for GLM and for the discrete Poisson model
    endog, exog, exog_extra = cpunish_data
    exog_full = pd.concat([exog, exog_extra], axis=1)
    constraints = "LNVC = 0, SOUTH = 0"
    if route == "glm_extra":
        res = GLM(endog, exog, family=families.Poisson()).fit()
        st = res.score_test(exog_extra=exog_extra)
    elif route == "glm_constrained":
        mod = GLM(endog, exog_full, family=families.Poisson())
        st = mod.fit_constrained(constraints).score_test()
    elif route == "glm_params_constrained":
        mod = GLM(endog, exog_full, family=families.Poisson())
        res_c = mod.fit_constrained(constraints)
        st = mod.fit().score_test(
            params_constrained=res_c.params, k_constraints=2
        )
    elif route == "poisson_extra":
        start = GLM(endog, exog, family=families.Poisson()).fit().params
        res = Poisson(endog, exog).fit(start_params=start, disp=0)
        st = res.score_test(exog_extra=exog_extra)
    else:
        mod = Poisson(endog, exog_full)
        start = GLM(endog, exog_full, family=families.Poisson()).fit().params
        res_c = mod.fit_constrained(constraints, start_params=start, disp=0)
        st = res_c.score_test()

    # the restricted estimates are only as precise as the optimizer
    assert_allclose(st.statistic, RAO_POISSON[0], rtol=1e-6)
    assert_allclose(st.pvalue, RAO_POISSON[1], rtol=1e-5)
    assert_equal(st.k_constraint, 2)
    assert st.distribution == "chi2"
    statistic, pvalue = st
    assert_allclose(statistic, st.statistic, rtol=1e-15)
    assert_allclose(pvalue, stats.chi2.sf(statistic, 2), rtol=1e-12)


# Rao score statistic and p-value of
#   pr <- glm(GRADE ~ GPA, family=binomial(link="probit"), control=ctl)
#   pu <- update(pr, . ~ . + TUCE + PSI)
#   anova(pr, pu, test="Rao")
# in R 4.6.2, spector data. R uses the expected information.
RAO_PROBIT_EIM = (6.8787900929398518, 0.032084088840960694)


@pytest.mark.parametrize("observed", [True, False])
@pytest.mark.parametrize("route", ["extra", "constrained"])
def test_score_test_probit_observed(route, observed):
    # The probit link is not the canonical link of the binomial family, so the
    # observed and the expected information differ.
    data = spector.load_pandas()
    exog = add_constant(data.exog[["GPA"]])
    exog_full = add_constant(data.exog[["GPA", "TUCE", "PSI"]])
    family = families.Binomial(link=families.links.Probit())
    mod_full = GLM(data.endog, exog_full, family=family)
    res_c = mod_full.fit_constrained("TUCE = 0, PSI = 0")
    if route == "extra":
        res = GLM(data.endog, exog, family=family).fit(tol=1e-12)
        st = res.score_test(
            exog_extra=data.exog[["TUCE", "PSI"]], observed=observed
        )
    else:
        st = res_c.score_test(observed=observed)

    if observed:
        # quadratic form in the score of the full model, using its analytic
        # score and observed Hessian at the restricted estimates
        params = np.asarray(res_c.params)
        score = mod_full.score(params)
        hess = mod_full.hessian(params, observed=True)
        expected = -score @ np.linalg.solve(hess, score)
        assert_allclose(st.statistic, expected, rtol=1e-6)
        assert not np.allclose(st.statistic, RAO_PROBIT_EIM[0], rtol=1e-2)
    else:
        assert_allclose(st.statistic, RAO_PROBIT_EIM[0], rtol=1e-6)
        assert_allclose(st.pvalue, RAO_PROBIT_EIM[1], rtol=1e-6)
    assert_equal(st.k_constraint, 2)


# Score tests in R 4.6.2 for adding ptl, ht and ui to age, lwt and smoke in the
# birth weight data, from stats/tests/results/generate_results_score_moment_tests.R
# "separate" is statmod::glm.scoretest, "centered" survey::svyscoretest,
# "uncentered" mmmgee::mmmgee.test with one observation per cluster, and "observed"
# uses the numerical Hessian of the log-likelihood.
RESULTS_LBW_SCORE = {
    "poisson": {
        "separate": [-0.646810000774622, -1.48566594275162, -0.476080198986076],
        "centered": (2.34780057564988, 0.503425483420878),
        "uncentered": (2.33117644362523, 0.506574652519414),
    },
    "probit": {
        "separate": [2.14668099856216, 2.8654365872824, 1.8415867913519],
        "centered": (11.5603991899499, 0.00905127660509935),
        "uncentered": (10.9486423943901, 0.012006851921916),
        "observed": 14.0899924683913,
    },
}


@pytest.mark.parametrize("case", ["poisson", "probit"])
def test_score_test_options_r(case):
    path = Path(genmod_results.__file__).parent / "stata_lbw_glm.csv"
    data = pd.read_csv(path)
    exog = add_constant(data[["age", "lwt", "smoke"]])
    extra = data[["ptl", "ht", "ui"]]
    if case == "poisson":
        mod = GLM(data["ftv"], exog, family=families.Poisson())
    else:
        family = families.Binomial(link=families.links.Probit())
        mod = GLM(data["low"], exog, family=family)
    res = mod.fit(tol=1e-14)
    expected = RESULTS_LBW_SCORE[case]

    # the functions in R use the expected information
    st = res.score_test(exog_extra=extra, hypothesis="separate", observed=False)
    # rtol: glm in R uses the weights of the iteration before the last
    assert_allclose(st.statistic[-3:], expected["separate"], rtol=5e-7)
    assert_allclose(
        st.pvalue[-3:], 2 * stats.norm.sf(np.abs(expected["separate"])), rtol=5e-6
    )
    for demean, key in [(True, "centered"), (False, "uncentered")]:
        st = res.score_test(
            exog_extra=extra, cov_type="HC0", demean=demean, observed=False
        )
        assert_allclose((st.statistic, st.pvalue), expected[key], rtol=1e-9)
    if case == "probit":
        st = res.score_test(exog_extra=extra, observed=True)
        assert_allclose(st.statistic, expected["observed"], rtol=1e-8)


def test_score_test_gaussian_closed_form():
    # For the Gaussian family with the scale estimated in the restricted
    # model, the score statistic for omitted variables is
    # (ssr_r - ssr_u) / (ssr_r / df_resid_r)
    rng = np.random.default_rng(24680)
    nobs = 80
    exog = add_constant(rng.standard_normal((nobs, 2)))
    exog_extra = rng.standard_normal((nobs, 2))
    endog = exog.sum(1) + 0.3 * exog_extra[:, 1] + rng.standard_normal(nobs)
    res = GLM(endog, exog, family=families.Gaussian()).fit()
    st = res.score_test(exog_extra=exog_extra)

    res_r = OLS(endog, exog).fit()
    res_u = OLS(endog, np.column_stack((exog, exog_extra))).fit()
    expected = (res_r.ssr - res_u.ssr) / (res_r.ssr / res_r.df_resid)
    assert_allclose(st.statistic, expected, rtol=1e-10)
    assert_allclose(st.pvalue, stats.chi2.sf(expected, 2), rtol=1e-9)


@pytest.mark.parametrize("redundant", [False, True])
def test_score_test_redundant_exog_extra(poisson_data, redundant):
    # A column of exog_extra that is a linear combination of the other
    # columns and of exog adds no constraint. The reference is the quadratic
    # form in the analytic score and Hessian of the full model with the two
    # independent columns, at the restricted estimates.
    endog, exog, exog_extra = poisson_data
    res = GLM(endog, exog, family=families.Poisson()).fit(tol=1e-12)
    extra = exog_extra
    if redundant:
        combination = exog_extra[:, 0] - 2 * exog[:, 1] + 1
        extra = np.column_stack((exog_extra, combination))
    st = res.score_test(exog_extra=extra)

    exog_full = np.column_stack((exog, exog_extra))
    mod_full = GLM(endog, exog_full, family=families.Poisson())
    params = np.r_[res.params, 0, 0]
    score = mod_full.score(params)
    expected = -score @ np.linalg.solve(mod_full.hessian(params), score)
    assert_allclose(st.statistic, expected, rtol=1e-10)
    assert_equal(st.k_constraint, 2)
    assert_allclose(st.pvalue, stats.chi2.sf(expected, 2), rtol=1e-9)


def test_score_test_exog_extra_invalid(poisson_data):
    endog, exog, exog_extra = poisson_data
    res = GLM(endog, exog, family=families.Poisson()).fit()
    with pytest.raises(ValueError, match="same number of rows"):
        res.score_test(exog_extra=exog_extra[:-1])
    extra_nan = exog_extra.copy()
    extra_nan[3, 1] = np.nan
    with pytest.raises(ValueError, match="nan or infinite"):
        res.score_test(exog_extra=extra_nan)
    with pytest.raises(ValueError, match="in the span of exog"):
        res.score_test(exog_extra=exog[:, 1:] @ [[1.0], [-2.0]] + 3)


@pytest.mark.parametrize("model", ["glm", "poisson"])
def test_score_test_separate(poisson_data, model):
    # The z-test of each extra column is the score test of adding that column
    # alone, so its square is the joint statistic for that column.
    endog, exog, exog_extra = poisson_data
    if model == "glm":
        res = GLM(endog, exog, family=families.Poisson()).fit(tol=1e-12)
    else:
        res = Poisson(endog, exog).fit(disp=0, method="newton", tol=1e-12)
    st = res.score_test(exog_extra=exog_extra, hypothesis="separate")
    assert st.distribution == "norm"
    assert st.k_constraint is None
    for j in range(2):
        st_j = res.score_test(exog_extra=exog_extra[:, j])
        assert_allclose(st.statistic[3 + j] ** 2, st_j.statistic, rtol=1e-10)
        assert_allclose(st.pvalue[3 + j], st_j.pvalue, rtol=1e-9)
    # the score of the estimated parameters is zero at the estimates, up to
    # the tolerance of the optimizer
    assert_allclose(st.statistic[:3], 0, atol=1e-6)
    assert_allclose(st.pvalue, 2 * stats.norm.sf(np.abs(st.statistic)), rtol=1e-12)


def test_score_test_separate_constrained(poisson_data):
    endog, exog, exog_extra = poisson_data
    res = GLM(endog, exog, family=families.Poisson()).fit(tol=1e-12)
    st = res.score_test(exog_extra=exog_extra, hypothesis="separate")
    exog_full = np.column_stack((exog, exog_extra))
    mod_full = GLM(endog, exog_full, family=families.Poisson())
    res_c = mod_full.fit_constrained("x3 = 0, x4 = 0")
    st_c = res_c.score_test(hypothesis="separate")
    assert_allclose(st_c.statistic[3:], st.statistic[3:], rtol=1e-6)

    # with a single constraint that restricts two parameters, both z-tests
    # are the joint test
    res_c1 = mod_full.fit_constrained("x1 - x2 = 0")
    st1 = res_c1.score_test(hypothesis="separate")
    st_joint = res_c1.score_test()
    assert_allclose(st1.statistic[1:3] ** 2, st_joint.statistic, rtol=1e-10)
    assert_allclose(st1.statistic[1], -st1.statistic[2], rtol=1e-10)
    assert_allclose(st1.pvalue[1:3], st_joint.pvalue, rtol=1e-9)


@pytest.mark.parametrize("from_fit", [False, True])
@pytest.mark.parametrize("model", ["glm", "poisson"])
def test_score_test_separate_robust_not_implemented(poisson_data, model, from_fit):
    # the joint chisquare test was returned for hypothesis="separate"
    endog, exog, exog_extra = poisson_data
    fit_kwds = {"cov_type": "HC0"} if from_fit else {}
    if model == "glm":
        res = GLM(endog, exog, family=families.Poisson()).fit(**fit_kwds)
    else:
        res = Poisson(endog, exog).fit(disp=0, **fit_kwds)
    kwds = {} if from_fit else {"cov_type": "HC0"}
    with pytest.raises(NotImplementedError, match="separate"):
        res.score_test(
            exog_extra=exog_extra, hypothesis="separate", demean=False, **kwds
        )


def test_score_test_separate_in_span(poisson_data):
    # the score of a column in the span of exog has no variance
    endog, exog, exog_extra = poisson_data
    res = GLM(endog, exog, family=families.Poisson()).fit(tol=1e-12)
    extra = np.column_stack((exog_extra[:, 0], exog[:, 1] - 2))
    st = res.score_test(exog_extra=extra, hypothesis="separate")
    st_0 = res.score_test(exog_extra=exog_extra[:, 0])
    assert_allclose(st.statistic[3] ** 2, st_0.statistic, rtol=1e-10)
    assert np.isnan(st.statistic[4])
    assert np.isnan(st.pvalue[4])


def test_score_test_separate_params_constrained_warns(poisson_data):
    # without the constraints, the variance of the score cannot account for
    # the estimation of the free parameters
    endog, exog, exog_extra = poisson_data
    exog_full = np.column_stack((exog, exog_extra))
    mod_full = GLM(endog, exog_full, family=families.Poisson())
    params_c = mod_full.fit_constrained("x3 = 0, x4 = 0").params
    res = mod_full.fit()
    with pytest.warns(FutureWarning, match="hypothesis='separate'"):
        st = res.score_test(
            params_constrained=params_c, k_constraints=2, hypothesis="separate"
        )
    score = mod_full.score(params_c)
    bse = np.sqrt(np.diag(-mod_full.hessian(params_c)))
    assert_allclose(st.statistic[3:], score[3:] / bse[3:], rtol=1e-10)


@pytest.mark.parametrize("demean", [True, False])
@pytest.mark.parametrize("model", ["glm", "poisson"])
def test_score_test_hc0_auxiliary_regression(poisson_data, model, demean):
    # Robust score test against the auxiliary regression of Wooldridge:
    # u_i = resid_i * r_i where r_i are the residuals of the weighted
    # regression of exog_extra on exog with weights mu, and lm_u = nobs - SSR
    # of the regression of ones on u is the robust score test with the
    # uncentered outer product of the scores, demean=False. With demean=True
    # the covariance of the score is nobs times the sample covariance of the
    # scores, which is centered and has the divisor nobs - 1. By the
    # Sherman-Morrison formula, the statistic is then
    # (nobs - 1) / nobs * lm_u / (1 - lm_u/nobs)
    endog, exog, exog_extra = poisson_data
    nobs = exog.shape[0]
    if model == "glm":
        res = GLM(endog, exog, family=families.Poisson()).fit(
            cov_type="HC0", tol=1e-12
        )
    else:
        res = Poisson(endog, exog).fit(
            disp=0, method="newton", tol=1e-12, cov_type="HC0"
        )
    # cov_type of the results is used by default
    st = res.score_test(exog_extra=exog_extra, demean=demean)
    st_hc0 = res.score_test(exog_extra=exog_extra, cov_type="HC0", demean=demean)
    assert_allclose(st_hc0.statistic, st.statistic, rtol=1e-13)

    mu = res.predict()
    r = np.column_stack(
        [ex - WLS(ex, exog, weights=mu).fit().fittedvalues for ex in exog_extra.T]
    )
    u = (endog - mu)[:, None] * r
    lm_u = nobs - OLS(np.ones(nobs), u).fit().ssr
    if demean:
        expected = (nobs - 1) / nobs * lm_u / (1 - lm_u / nobs)
    else:
        expected = lm_u
    assert_allclose(st.statistic, expected, rtol=1e-7)
    assert_allclose(st.pvalue, stats.chi2.sf(expected, 2), rtol=1e-6)
    assert_equal(st.k_constraint, 2)


@pytest.mark.parametrize("model", ["glm", "poisson"])
def test_score_test_hc0_demean_default(poisson_data, model):
    # The default demean=None is demean=True, with a FutureWarning only when
    # the HC0 statistic is computed, also with the cov_type of the results
    endog, exog, exog_extra = poisson_data
    if model == "glm":
        res = GLM(endog, exog, family=families.Poisson()).fit(tol=1e-12)
        res_hc0 = GLM(endog, exog, family=families.Poisson()).fit(
            cov_type="HC0", tol=1e-12
        )
    else:
        res = Poisson(endog, exog).fit(disp=0, method="newton", tol=1e-12)
        res_hc0 = Poisson(endog, exog).fit(
            disp=0, method="newton", tol=1e-12, cov_type="HC0"
        )
    st_true = res.score_test(exog_extra=exog_extra, cov_type="HC0", demean=True)
    st_false = res.score_test(exog_extra=exog_extra, cov_type="HC0", demean=False)
    # the centered and the uncentered statistic differ
    assert not np.allclose(st_true.statistic, st_false.statistic, rtol=1e-3)
    for res_, cov_type in [(res, "HC0"), (res_hc0, None)]:
        with pytest.warns(FutureWarning, match="demean=False") as rec:
            st = res_.score_test(exog_extra=exog_extra, cov_type=cov_type)
        # the warning points to the caller of score_test
        assert rec[0].filename == __file__
        assert_allclose(st.statistic, st_true.statistic, rtol=1e-13)
        assert_allclose(st.pvalue, st_true.pvalue, rtol=1e-13)

    # demean is not used by the nonrobust test, so there is no warning
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        st_nonrobust = res.score_test(exog_extra=exog_extra)
        for demean in [True, False]:
            st = res.score_test(exog_extra=exog_extra, demean=demean)
            assert_allclose(st.statistic, st_nonrobust.statistic, rtol=1e-13)
        st = res_hc0.score_test(exog_extra=exog_extra, cov_type="nonrobust")
        assert_allclose(st.statistic, st_nonrobust.statistic, rtol=1e-13)


@pytest.mark.parametrize("demean", [np.array([True, False]), "False", 0])
def test_score_test_demean_invalid(poisson_data, demean):
    # demean is new, so only bools are accepted: "False" would be True
    endog, exog, exog_extra = poisson_data
    res = GLM(endog, exog, family=families.Poisson()).fit()
    df_resid = res.model.df_resid
    with pytest.raises(TypeError, match="demean must be a bool"):
        res.score_test(
            exog_extra=exog_extra, cov_type="HC0", demean=demean, k_constraints=2
        )
    # GLMResults.score_test restores the df_resid of the model it changed
    assert_allclose(res.model.df_resid, df_resid, rtol=1e-15)


@pytest.mark.parametrize("demean", [True, False])
def test_score_test_hc0_constrained(poisson_data, demean):
    # the robust test of a fit_constrained result is the same as the robust
    # test for omitted variables
    endog, exog, exog_extra = poisson_data
    res = GLM(endog, exog, family=families.Poisson()).fit(tol=1e-12)
    st = res.score_test(exog_extra=exog_extra, cov_type="HC0", demean=demean)
    exog_full = np.column_stack((exog, exog_extra))
    mod_full = GLM(endog, exog_full, family=families.Poisson())
    res_c = mod_full.fit_constrained("x3 = 0, x4 = 0")
    st_c = res_c.score_test(cov_type="HC0", demean=demean)
    assert_allclose(st_c.statistic, st.statistic, rtol=1e-6)
    assert_equal(st_c.k_constraint, 2)


@pytest.mark.parametrize(
    "cov_type, demean", [("nonrobust", None), ("HC0", True), ("HC0", False)]
)
def test_score_test_mnlogit(cov_type, demean):
    # multinomial models have one parameter per extra column and equation,
    # the reference uses the analytic scores and Hessian of the full model
    # at the restricted estimates
    rng = np.random.default_rng(13579)
    nobs = 400
    exog = add_constant(rng.standard_normal((nobs, 2)))
    exog_extra = rng.standard_normal((nobs, 2)) + 0.5
    linpred = np.column_stack(
        (
            np.zeros(nobs),
            0.3 + 0.5 * exog[:, 1] + 0.3 * exog_extra[:, 0],
            -0.2 + 0.4 * exog[:, 2],
        )
    )
    prob = np.exp(linpred)
    prob /= prob.sum(1, keepdims=True)
    endog = (prob.cumsum(1) < rng.uniform(size=(nobs, 1))).sum(1)
    res = MNLogit(endog, exog).fit(disp=0, method="newton", tol=1e-12)
    st = res.score_test(exog_extra=exog_extra, cov_type=cov_type, demean=demean)

    mod_full = MNLogit(endog, np.column_stack((exog, exog_extra)))
    params = np.vstack((res.params, np.zeros((2, 2)))).ravel(order="F")
    score = mod_full.score(params)
    info = -mod_full.hessian(params)
    if cov_type == "nonrobust":
        expected = score @ np.linalg.solve(info, score)
    else:
        # the parameters of each equation are those of the 3 columns of exog
        # followed by those of the 2 columns of exog_extra; sandwich form in
        # the scores of the tested parameters after projecting out the scores
        # of the estimated parameters, see the HC0 test above
        idx_test = np.array([3, 4, 8, 9])
        idx_est = np.array([0, 1, 2, 5, 6, 7])
        proj = info[np.ix_(idx_test, idx_est)] @ np.linalg.inv(
            info[np.ix_(idx_est, idx_est)]
        )
        score_obs = mod_full.score_obs(params)
        u = score_obs[:, idx_test] - score_obs[:, idx_est] @ proj.T
        score_test = score[idx_test]
        # nobs times the sample covariance, or the uncentered outer product
        cov_u = nobs * np.cov(u.T) if demean else u.T @ u
        expected = score_test @ np.linalg.solve(cov_u, score_test)
    assert_allclose(st.statistic, expected, rtol=1e-10)
    # two extra columns in each of the two equations
    assert_equal(st.k_constraint, 4)
    assert_allclose(st.pvalue, stats.chi2.sf(expected, 4), rtol=1e-9)


def _nb2_loglikeobs(params, endog, exog, exog2):
    # NB2 log-likelihood of the observations in which the dispersion is
    # linear in exog2, written independently of NegativeBinomialP
    k = exog.shape[1]
    mu = np.exp(exog @ params[:k])
    alpha = exog2 @ params[k:]
    size = 1 / alpha
    return (
        special.gammaln(endog + size)
        - special.gammaln(size)
        - special.gammaln(endog + 1)
        + size * np.log(size / (size + mu))
        + endog * np.log(mu / (size + mu))
    )


@pytest.mark.parametrize(
    "cov_type, demean", [("nonrobust", None), ("HC0", True), ("HC0", False)]
)
@pytest.mark.parametrize("which", ["mean", "dispersion", "both", "mean_array"])
def test_score_test_negbin_two_parts(which, cov_type, demean):
    # A tuple exog_extra tests omitted variables in the mean and in the
    # dispersion of NegativeBinomialP. The reference uses the numerical
    # scores and Hessian of an independently written log-likelihood of the
    # extended model at the restricted estimates.
    rng = np.random.default_rng(86420)
    nobs = 500
    exog = add_constant(rng.standard_normal(nobs))
    extra = rng.standard_normal((nobs, 1))
    extra2 = rng.uniform(size=(nobs, 1))
    mu = np.exp(0.5 + 0.4 * exog[:, 1])
    endog = rng.negative_binomial(2, 2 / (2 + mu))
    res = NegativeBinomialP(endog, exog, p=2).fit(
        disp=0, method="newton", tol=1e-12
    )
    ex_mean = extra if which in ("mean", "both", "mean_array") else None
    ex_disp = extra2 if which in ("dispersion", "both") else None
    if which == "mean_array":
        # an array exog_extra is added to the mean
        st = res.score_test(exog_extra=extra, cov_type=cov_type, demean=demean)
    else:
        st = res.score_test(
            exog_extra=(ex_mean, ex_disp), cov_type=cov_type, demean=demean
        )

    exog_full = exog if ex_mean is None else np.column_stack((exog, ex_mean))
    exog2 = np.ones((nobs, 1))
    if ex_disp is not None:
        exog2 = np.column_stack((exog2, ex_disp))
    k_mean_extra = exog_full.shape[1] - exog.shape[1]
    params = np.concatenate(
        (res.params[:-1], np.zeros(k_mean_extra), res.params[-1:])
    )
    params = np.concatenate((params, np.zeros(exog2.shape[1] - 1)))

    def loglikeobs(p):
        return _nb2_loglikeobs(p, endog, exog_full, exog2)

    def loglike(p):
        return loglikeobs(p).sum()

    score = approx_fprime(params, loglike, centered=True)
    hess = approx_hess3(params, loglike)
    k_constr = k_mean_extra + exog2.shape[1] - 1
    if cov_type == "nonrobust":
        expected = -score @ np.linalg.solve(hess, score)
    else:
        # sandwich form in the scores of the tested parameters after
        # projecting out the scores of the estimated parameters, with nobs
        # times the sample covariance of the scores or their uncentered outer
        # product, see the HC0 test above
        k_mean = exog_full.shape[1]
        idx_test = np.r_[
            np.arange(exog.shape[1], k_mean),
            k_mean + 1 + np.arange(k_constr - k_mean_extra),
        ]
        idx_est = np.setdiff1d(np.arange(len(params)), idx_test)
        info = -hess
        proj = info[np.ix_(idx_test, idx_est)] @ np.linalg.inv(
            info[np.ix_(idx_est, idx_est)]
        )
        score_obs = approx_fprime(params, loglikeobs, centered=True)
        u = score_obs[:, idx_test] - score_obs[:, idx_est] @ proj.T
        score_test = score[idx_test]
        if demean:
            cov_u = nobs * np.atleast_2d(np.cov(u.T))
        else:
            cov_u = u.T @ u
        expected = score_test @ np.linalg.solve(cov_u, score_test)
    # numerical derivatives
    assert_allclose(st.statistic, expected, rtol=1e-4)
    assert_equal(st.k_constraint, k_constr)
    assert_allclose(st.pvalue, stats.chi2.sf(st.statistic, k_constr), rtol=1e-12)


@pytest.mark.parametrize("hypothesis", ["joint", "separate"])
def test_score_test_generalized_poisson_array(poisson_data, hypothesis):
    # an array exog_extra is added to the mean of models with a second
    # parameter component
    endog, exog, exog_extra = poisson_data
    res = GeneralizedPoisson(endog, exog).fit(disp=0, method="newton", tol=1e-12)
    st = res.score_test(exog_extra=exog_extra, hypothesis=hypothesis)
    st_tuple = res.score_test(exog_extra=(exog_extra, None), hypothesis=hypothesis)
    assert_allclose(st.statistic, st_tuple.statistic, rtol=1e-13)
    assert_allclose(st.pvalue, st_tuple.pvalue, rtol=1e-13)
    if hypothesis == "joint":
        assert_equal(st.k_constraint, 2)
        # quadratic form in the analytic score and Hessian of the full model
        mod_full = GeneralizedPoisson(endog, np.column_stack((exog, exog_extra)))
        params = np.r_[res.params[:-1], 0, 0, res.params[-1]]
        score = mod_full.score(params)
        expected = -score @ np.linalg.solve(mod_full.hessian(params), score)
        assert_allclose(st.statistic, expected, rtol=1e-8)


@pytest.mark.parametrize("cov_type", ["nonrobust", "HC0"])
@pytest.mark.parametrize("k_extra", [1, 2])
def test_score_test_joint_float(poisson_data, k_extra, cov_type):
    # the joint test has one statistic, a float for each cov_type
    endog, exog, extra = poisson_data
    demean = None if cov_type == "nonrobust" else False
    results = [
        Poisson(endog, exog).fit(disp=0),
        GLM(endog, exog, family=families.Poisson()).fit(),
    ]
    for res in results:
        st = res.score_test(exog_extra=extra[:, :k_extra], cov_type=cov_type, demean=demean)
        assert is_python_float(st.statistic)
        assert is_python_float(st.pvalue)
        assert type(st.k_constraint) is int
    stat, pvalue, _ = results[1].model.score_test(
        results[1].params, exog_extra=extra[:, :k_extra]
    )
    assert is_python_float(stat)
    assert is_python_float(pvalue)


def test_score_test_errors(poisson_data):
    endog, exog, exog_extra = poisson_data
    res = GLM(endog, exog, family=families.Poisson()).fit()
    with pytest.raises(ValueError, match="k_constraints needs to be given"):
        res.score_test()
    with pytest.raises(NotImplementedError, match="Only cov_type"):
        res.score_test(exog_extra=exog_extra, cov_type="HC1")
    exog_full = np.column_stack((exog, exog_extra))
    mod_full = GLM(endog, exog_full, family=families.Poisson())
    res_c = mod_full.fit_constrained("x3 = 0, x4 = 0")
    with pytest.raises(NotImplementedError, match="constrained fit result"):
        res_c.score_test(exog_extra=exog_extra)


@pytest.mark.parametrize("model", ["glm", "poisson"])
@pytest.mark.parametrize("return_object", [True, False])
def test_score_test_return_object_deprecated(poisson_data, model, return_object):
    # return_object has no effect
    endog, exog, exog_extra = poisson_data
    if model == "glm":
        res = GLM(endog, exog, family=families.Poisson()).fit()
    else:
        res = Poisson(endog, exog).fit(disp=0)
    st = res.score_test(exog_extra=exog_extra)
    with pytest.warns(FutureWarning, match="return_object has no effect") as rec:
        st_ro = res.score_test(exog_extra=exog_extra, return_object=return_object)
    # the warning points to the caller of score_test
    assert rec[0].filename == __file__
    assert_allclose(st_ro.statistic, st.statistic, rtol=1e-13)
    assert_allclose(st_ro.pvalue, st.pvalue, rtol=1e-13)
    assert_equal(st_ro.k_constraint, st.k_constraint)


@pytest.mark.parametrize("model", ["glm", "poisson"])
@pytest.mark.parametrize("cov_kwds", [{}, {"groups": np.arange(300) // 10}])
def test_score_test_cov_kwds_deprecated(poisson_data, model, cov_kwds):
    # cov_kwds has no effect, also with options of a cluster covariance
    endog, exog, exog_extra = poisson_data
    if model == "glm":
        res = GLM(endog, exog, family=families.Poisson()).fit()
    else:
        res = Poisson(endog, exog).fit(disp=0)
    st = res.score_test(exog_extra=exog_extra)
    with pytest.warns(FutureWarning, match="cov_kwds has no effect") as rec:
        st_kw = res.score_test(exog_extra=exog_extra, cov_kwds=cov_kwds)
    # the warning points to the caller of score_test
    assert rec[0].filename == __file__
    assert_allclose(st_kw.statistic, st.statistic, rtol=1e-13)
    assert_allclose(st_kw.pvalue, st.pvalue, rtol=1e-13)
    assert_equal(st_kw.k_constraint, st.k_constraint)


@pytest.fixture(scope="module")
def poisson_overdispersed():
    rng = np.random.default_rng(1122)
    nobs = 400
    exog = add_constant(rng.standard_normal((nobs, 2)))
    mu = np.exp(0.5 + 0.5 * exog[:, 1])
    endog = rng.negative_binomial(1, 1 / (1 + mu))
    res = Poisson(endog, exog).fit(disp=0, method="newton", tol=1e-12)
    res_hc0 = Poisson(endog, exog).fit(
        disp=0, method="newton", tol=1e-12, cov_type="HC0"
    )
    return res, res_hc0


def test_im_ratio_tic_gbic(poisson_overdispersed):
    # im_ratio is inv(-H) times the outer product of the scores; with
    # cov_type HC0 it is computed as the sandwich covariance times -H, which
    # is the same matrix
    res, res_hc0 = poisson_overdispersed
    imr = res.im_ratio
    assert_allclose(res_hc0.im_ratio, imr, rtol=1e-8)
    # the overdispersion makes the variance of the score larger than the
    # information
    assert np.trace(imr) > 1.5 * 3

    tic = -2 * res.llf + 2 * np.trace(res_hc0.im_ratio)
    assert_allclose(res.info_criteria("tic"), tic, rtol=1e-10)
    # without misspecification tic would be close to aic
    assert res.info_criteria("tic") > res.aic + 3

    k_params = 3
    gbic = (
        -2 * res.llf
        + k_params * np.log(res.nobs)
        - np.linalg.slogdet(res_hc0.im_ratio)[1]
    )
    gbic_val, gbicp_val = res.info_criteria("gbic")
    assert_allclose(gbic_val, gbic, rtol=1e-10)
    assert_allclose(gbicp_val, gbic + np.trace(res_hc0.im_ratio), rtol=1e-10)
