"""
Created on Feb 3, 2022 1:04:22 PM

Author: Josef Perktold
License: BSD-3
"""
from pathlib import Path

import numpy as np
from numpy.testing import assert_allclose
import pandas as pd
import pytest

from statsmodels._options import option_context
from statsmodels.discrete.discrete_model import Logit, Poisson, Probit
from statsmodels.genmod import families
from statsmodels.genmod.generalized_linear_model import GLM
from statsmodels.regression.linear_model import GLS, OLS, WLS
from statsmodels.treatment.treatment_effects import (
    TreatmentEffect,
    _aipw_pom_terms,
    ate_ipw,
)

from .results import results_teffects as res_st

cur_dir = Path(__file__).parent.resolve()

file_name = "cataneo2.csv"
file_path = Path(cur_dir).joinpath("results", file_name)

dta_cat = pd.read_csv(file_path)

formula = "mbsmoke_ ~ mmarried_ + mage + mage2 + fbaby_ + medu"
res_probit = Probit.from_formula(formula, dta_cat).fit()

methods = [
    ("ra", res_st.results_ra),
    ("ipw", res_st.results_ipw),
    ("aipw", res_st.results_aipw),
    ("aipw_wls", res_st.results_aipw_wls),
    ("ipw_ra", res_st.results_ipwra),
    ]

method_labels = [
    ("ra", "RA"),
    ("ipw", "IPW"),
    ("aipw", "AIPW"),
    ("aipw_wls", "AIPW-WLS"),
    ("ipw_ra", "IPW-RA"),
    ]


class TestTEffects:

    @classmethod
    def setup_class(cls):
        formula_outcome = "bweight ~ prenatal1_ + mmarried_ + mage + fbaby_"
        mod = OLS.from_formula(formula_outcome, dta_cat)
        tind = np.asarray(dta_cat["mbsmoke_"])
        cls.teff = TreatmentEffect(mod, tind, results_select=res_probit)

    @option_context("future.pandas_predict", True)
    def test_aux(self):
        prob = res_probit.predict()
        assert prob.shape == (4642,)

    def test_from_data_deprecated(self):
        endog = self.teff.model_pool.endog
        exog = self.teff.model_pool.exog
        with pytest.warns(FutureWarning, match="from_data is a placeholder"):
            with pytest.raises(NotImplementedError):
                TreatmentEffect.from_data(endog, exog, self.teff.treatment)

    @pytest.mark.parametrize("case", method_labels)
    def test_method_label(self, case):
        # each estimator must label its own results, not report "IPW"
        meth, label = case
        res = getattr(self.teff, meth)(return_results=True)
        assert res.method == label

    @pytest.mark.parametrize("case", methods)
    def test_effects(self, case):
        meth, res2 = case
        teff = self.teff

        res1 = getattr(teff, meth)(return_results=False)
        assert_allclose(res1[:2], res2.table[:2, 0], rtol=1e-4)

        # if meth in ["ipw", "aipw", "aipw_wls", "ra", "ipw_ra"]:
        res0 = getattr(teff, meth)(return_results=True)
        assert_allclose(res1, res0.effect, rtol=1e-4)
        res1 = res0.results_gmm
        # TODO: check ra and ipw difference 5e-6, others pass at 1e-12
        assert_allclose(res0.start_params, res1.params, rtol=1e-5)
        assert_allclose(res1.params[:2], res2.table[:2, 0], rtol=1e-5)
        assert_allclose(res1.bse[:2], res2.table[:2, 1], rtol=1e-7)
        assert_allclose(res1.tvalues[:2], res2.table[:2, 2], rtol=1e-3)
        assert_allclose(res1.pvalues[:2], res2.table[:2, 3],
                        rtol=1e-4, atol=1e-15)
        ci = res1.conf_int()
        assert_allclose(ci[:2, 0], res2.table[:2, 4], rtol=5e-4)
        assert_allclose(ci[:2, 1], res2.table[:2, 5], rtol=5e-4)

        # test all GMM params
        # constant is in different position in Stata, `idx` rearanges
        k_p = len(res1.params)
        if k_p == 8:
            # IPW, no outcome regression
            idx = [0, 1, 7, 2, 3, 4, 5, 6]
        elif k_p == 18:
            idx = [0, 1, 6, 2, 3, 4, 5, 11, 7, 8, 9, 10, 17, 12, 13, 14,
                   15, 16]
        elif k_p == 12:
            # RA, no selection regression
            idx = [0, 1, 6, 2, 3, 4, 5, 11, 7, 8, 9, 10]
        else:
            idx = np.arange(k_p)

        # TODO: check if improved optimization brings values closer
        assert_allclose(res1.params, res2.table[idx, 0], rtol=1e-4)
        assert_allclose(res1.bse, res2.table[idx, 1], rtol=5e-6)

        # test effects on the treated, no Stata reference values for aipw
        if not meth.startswith("aipw"):
            table = res2.table_t

            res1 = getattr(teff, meth)(return_results=False, effect_group=1)
            assert_allclose(res1[:2], table[:2, 0], rtol=1e-4)

            res0 = getattr(teff, meth)(return_results=True, effect_group=1)
            # TODO: check ipw difference 1e-5, others pass at 1e-12
            assert_allclose(res1, res0.effect, rtol=2e-5)
            res1 = res0.results_gmm
            # TODO: check ra difference 4e-5, others pass at 1e-12
            assert_allclose(res0.start_params, res1.params, rtol=5e-5)
            assert_allclose(res1.params[:2], table[:2, 0], rtol=5e-5)
            assert_allclose(res1.bse[:2], table[:2, 1], rtol=1e-7)
            assert_allclose(res1.tvalues[:2], table[:2, 2], rtol=1e-3)
            assert_allclose(res1.pvalues[:2], table[:2, 3],
                            rtol=1e-4, atol=1e-15)
            ci = res1.conf_int()
            assert_allclose(ci[:2, 0], table[:2, 4], rtol=5e-4)
            assert_allclose(ci[:2, 1], table[:2, 5], rtol=5e-4)

            # consistency check, effect on untreated,  not in Stata
            res1 = getattr(teff, meth)(return_results=False, effect_group=0)
            res0 = getattr(teff, meth)(return_results=True, effect_group=0)
            assert_allclose(res1, res0.effect, rtol=1e-12)
            assert_allclose(res0.start_params, res0.results_gmm.params,
                            rtol=1e-12)

    @pytest.mark.parametrize("meth", ["aipw", "aipw_wls"])
    @pytest.mark.parametrize("disp", [False, True])
    def test_aipw_positional_disp(self, meth, disp):
        estimate = getattr(self.teff, meth)
        assert_allclose(estimate(False, disp), estimate(return_results=False),
                        rtol=1e-12)

    @pytest.mark.parametrize("meth", ["aipw", "aipw_wls"])
    @pytest.mark.parametrize("effect_group", [1, 0])
    @option_context("future.pandas_predict", True)
    def test_aipw_effect_group(self, meth, effect_group):
        # no Stata reference values, check against direct computation
        teff = self.teff
        res1 = getattr(teff, meth)(return_results=False,
                                   effect_group=effect_group)
        res0 = getattr(teff, meth)(return_results=True,
                                   effect_group=effect_group)
        assert_allclose(res1, res0.effect, rtol=1e-12)
        assert_allclose(res0.start_params, res0.results_gmm.params,
                        rtol=1e-12)
        assert res0.effect_group == effect_group

        tind = teff.treatment
        endog = teff.model_pool.endog
        exog = teff.model_pool.exog
        prob = res_probit.predict()
        if meth == "aipw":
            fit0 = teff.results0.predict(exog)
            fit1 = teff.results1.predict(exog)
        else:
            fit0 = teff.results_ipwwls0.predict(exog)
            fit1 = teff.results_ipwwls1.predict(exog)
        if effect_group == 0:
            # ATC by symmetry: swap treatment and control
            tind, prob = 1 - tind, 1 - prob
            fit0, fit1 = fit1, fit0
        treated = tind == 1
        odds = prob / (1 - prob)
        pom_t = endog[treated].mean()
        pom_c = (fit0[treated].sum()
                 + (odds * (endog - fit0))[~treated].sum()) / treated.sum()
        if effect_group == 0:
            pom_t, pom_c = pom_c, pom_t
        assert_allclose(res1, [pom_t - pom_c, pom_c, pom_t], rtol=1e-12)

    @pytest.mark.parametrize("meth", ["aipw", "aipw_wls"])
    def test_aipw_effect_group_invalid(self, meth):
        with pytest.raises(ValueError, match="incorrect option"):
            getattr(self.teff, meth)(effect_group="invalid")

    @pytest.mark.parametrize("meth", ["ipw", "ra", "ipw_ra"])
    def test_effect_group_invalid(self, meth):
        with pytest.raises(ValueError, match="incorrect option"):
            getattr(self.teff, meth)(return_results=False,
                                     effect_group="invalid")

    @pytest.mark.parametrize("meth", ["ipw", "ra", "aipw", "aipw_wls", "ipw_ra"])
    @pytest.mark.parametrize(
        "name, code", [("treated", 1), ("untreated", 0), ("control", 0)]
    )
    def test_effect_group_names(self, meth, name, code):
        # the documented names of the groups select the same effects as the
        # integer codes
        estimate = getattr(self.teff, meth)
        assert_allclose(estimate(return_results=False, effect_group=name),
                        estimate(return_results=False, effect_group=code),
                        rtol=1e-13)


@pytest.mark.parametrize("effect_group", ["all", 1])
def test_ra_float_treatment(effect_group):
    # A treatment indicator with float dtype, as from a float column of a
    # DataFrame, gives the same results as an integer indicator. The
    # reference values are from Stata, as in TestTEffects.test_effects.
    formula_outcome = "bweight ~ prenatal1_ + mmarried_ + mage + fbaby_"
    mod = OLS.from_formula(formula_outcome, dta_cat)
    tind = np.asarray(dta_cat["mbsmoke_"], dtype=float)
    teff = TreatmentEffect(mod, tind, results_select=res_probit)
    res = teff.ra(effect_group=effect_group)
    res2 = res_st.results_ra
    table = res2.table if effect_group == "all" else res2.table_t
    assert_allclose(res.results_gmm.params[:2], table[:2, 0], rtol=5e-5)
    assert_allclose(res.results_gmm.bse[:2], table[:2, 1], rtol=1e-3)


@pytest.mark.parametrize("effect_group", ["all", 1])
def test_ra_without_selection_model(effect_group):
    # Regression adjustment does not use a selection model, so it does not
    # need results_select. The reference values are from Stata, as in
    # TestTEffects.test_effects.
    formula_outcome = "bweight ~ prenatal1_ + mmarried_ + mage + fbaby_"
    mod = OLS.from_formula(formula_outcome, dta_cat)
    tind = np.asarray(dta_cat["mbsmoke_"])
    res = TreatmentEffect(mod, tind).ra(effect_group=effect_group)
    res2 = res_st.results_ra
    table = res2.table if effect_group == "all" else res2.table_t
    assert_allclose(res.results_gmm.params[:2], table[:2, 0], rtol=5e-5)
    assert_allclose(res.results_gmm.bse[:2], table[:2, 1], rtol=1e-3)

    teff = TreatmentEffect(mod, tind, results_select=res_probit)
    res_select = teff.ra(effect_group=effect_group)
    assert_allclose(res.effect, res_select.effect, rtol=1e-13)
    assert_allclose(res.sd, res_select.sd, rtol=1e-13)


def test_aipw_pom_terms_invalid():
    x = np.full(3, 0.5)
    with pytest.raises(ValueError, match="incorrect option"):
        _aipw_pom_terms(x, x, x, x, x, "treated")


@pytest.mark.parametrize(
    "weighted, probt, expected",
    [
        # the means of t * y / p and (1 - t) * y / (1 - p)
        (False, None, [7 / 3 - 11 / 6, 11 / 6, 7 / 3]),
        # the means of y within each group with weights 1 / p for the
        # treated, (2, 4 / 3), and 1 / (1 - p) for the controls, (4 / 3, 2)
        (True, None, [2.8 - 2.2, 2.2, 2.8]),
        # the effect on the treated: the weights are 1 for the treated and
        # p / (1 - p) for the controls, (1 / 3, 1)
        (True, "prob", [3 - 2.5, 2.5, 3]),
    ],
    ids=["unnormalized", "normalized", "treated"],
)
def test_ate_ipw(weighted, probt, expected):
    endog = np.array([1.0, 2.0, 3.0, 4.0])
    tind = np.array([0.0, 1.0, 0.0, 1.0])
    prob = np.array([0.25, 0.5, 0.5, 0.75])
    probt = prob if probt == "prob" else None
    res = ate_ipw(endog, tind, prob, weighted=weighted, probt=probt)
    assert_allclose(res, expected, rtol=1e-13)


@pytest.mark.parametrize("meth", ["aipw", "aipw_wls"])
@pytest.mark.parametrize("effect_group", [1, 0])
def test_aipw_effect_group_doubleml(meth, effect_group):
    # reference values from DoubleML, see results_teffects.py
    xnames = "prenatal1_ + mmarried_ + mage + mage2 + fbaby_ + medu"
    res_logit = Logit.from_formula("mbsmoke_ ~ " + xnames, dta_cat).fit(disp=0)
    mod = OLS.from_formula("bweight ~ " + xnames, dta_cat)
    tind = np.asarray(dta_cat["mbsmoke_"])
    teff = TreatmentEffect(mod, tind, results_select=res_logit,
                           ps_bounds=(0.01, 0.99))
    res = getattr(teff, meth)(return_results=False, effect_group=effect_group)
    key = meth + ("_att" if effect_group == 1 else "_atc")
    assert_allclose(res[0], res_st.results_aipw_atet_dml[key], rtol=1e-7)


@pytest.mark.parametrize("meth", ["ipw", "ra", "aipw", "aipw_wls", "ipw_ra"])
@option_context("future.pandas_predict", True)
def test_effect_untreated_swapped_groups(meth):
    # Stata has no reference values for the effects on the untreated.
    # Swapping treated and controls turns them into the effects on the
    # treated, which match Stata in TestTEffects.test_effects, with the sign
    # of the ATE flipped and the two potential outcome means exchanged. The
    # probit of 1 - t predicts 1 - p.
    formula_outcome = "bweight ~ prenatal1_ + mmarried_ + mage + fbaby_"
    mod = OLS.from_formula(formula_outcome, dta_cat)
    tind = np.asarray(dta_cat["mbsmoke_"])
    res_swap = Probit(1 - tind, res_probit.model.exog).fit(disp=0)
    assert_allclose(res_swap.predict(), 1 - res_probit.predict(), rtol=1e-12)

    teff = TreatmentEffect(mod, tind, results_select=res_probit)
    teff_swap = TreatmentEffect(mod, 1 - tind, results_select=res_swap)
    res = getattr(teff, meth)(effect_group=0)
    res2 = getattr(teff_swap, meth)(effect_group=1)
    assert list(res.summary_frame().index) == ["ATE", "POM0", "POM1"]
    assert_allclose(res.effect, res2.effect[[0, 2, 1]] * [-1, 1, 1],
                    rtol=1e-10)
    # the standard errors use numerical derivatives of the moment conditions,
    # which differ at about 5e-9 between the two fits
    assert_allclose(res.sd, res2.sd[[0, 2, 1]], rtol=1e-7)


@pytest.fixture(scope="module")
def teff_constant_prob():
    # A selection model with only a constant predicts the share of treated
    # observations for every observation.
    tind = np.asarray(dta_cat["mbsmoke_"])
    res_select = Logit(tind, np.ones((len(tind), 1))).fit(disp=0)
    assert_allclose(res_select.predict(), tind.mean(), rtol=1e-10)
    formula_outcome = "bweight ~ prenatal1_ + mmarried_ + mage + fbaby_"
    mod = OLS.from_formula(formula_outcome, dta_cat)
    return TreatmentEffect(mod, tind, results_select=res_select)


@pytest.mark.parametrize("effect_group", ["all", 1, 0])
def test_ipw_constant_prob(teff_constant_prob, effect_group):
    # The normalized weights are constant within each treatment group, so
    # IPW is the difference in group means for every target group. The
    # derivative of the moment conditions with respect to the propensity
    # parameter is zero at the estimates, so the standard errors are those
    # of the group means, sqrt(var / nobs) with ddof=0.
    endog = teff_constant_prob.model_pool.endog
    tind = teff_constant_prob.treatment
    y0, y1 = endog[tind == 0], endog[tind == 1]
    se0, se1 = np.sqrt(y0.var() / len(y0)), np.sqrt(y1.var() / len(y1))

    res = teff_constant_prob.ipw(effect_group=effect_group)
    assert_allclose(res.effect, [y1.mean() - y0.mean(), y0.mean(), y1.mean()],
                    rtol=1e-12)
    # numerical derivatives of the moment conditions, error about 2e-9
    assert_allclose(res.sd, [np.hypot(se0, se1), se0, se1], rtol=1e-7)


@pytest.mark.parametrize("meth", ["aipw", "aipw_wls", "ipw_ra"])
@pytest.mark.parametrize("effect_group", ["all", 1, 0])
def test_constant_prob_equals_ra(teff_constant_prob, meth, effect_group):
    # With a constant propensity score, the weights are constant within each
    # treatment group: the weighted outcome regressions of aipw_wls and ipw_ra
    # are the unweighted ones of ra, and the correction terms of aipw and
    # aipw_wls are sums of residuals within a group of a regression with a
    # constant, which are zero. The estimators are then ra. The moment
    # conditions differ from those of ra only by a scaling and by moments
    # whose derivative with respect to the propensity parameter is zero at
    # the estimates, so the standard errors are those of ra as well.
    teff = teff_constant_prob
    res_ra = teff.ra(effect_group=effect_group)
    point = getattr(teff, meth)(return_results=False,
                                effect_group=effect_group)
    assert_allclose(point, res_ra.effect, rtol=1e-10)
    res = getattr(teff, meth)(effect_group=effect_group)
    # numerical derivatives of the moment conditions, error about 5e-10
    assert_allclose(res.sd, res_ra.sd, rtol=1e-7)


@pytest.mark.parametrize("effect_group", ["all", 1, 0])
def test_ra_saturated_cell_means(effect_group):
    # With a single binary covariate, the outcome regression of each treatment
    # group is saturated and predicts the cell means. The potential outcome
    # means of RA are then the cell means averaged over the covariate
    # distribution of the target population. The point estimates need no
    # selection model.
    endog = dta_cat["bweight"].to_numpy(dtype=float)
    married = dta_cat["mmarried_"].to_numpy(dtype=float)
    tind = dta_cat["mbsmoke_"].to_numpy()
    mod = OLS(endog, np.column_stack((np.ones(len(endog)), married)))
    teff = TreatmentEffect(mod, tind)

    cells = dta_cat.groupby(["mbsmoke_", "mmarried_"])["bweight"].mean()
    if effect_group == "all":
        share = married.mean()
    else:
        share = married[tind == effect_group].mean()
    pom = [(1 - share) * cells[(t, 0)] + share * cells[(t, 1)]
           for t in (0, 1)]
    res = teff.ra(return_results=False, effect_group=effect_group)
    assert_allclose(res, [pom[1] - pom[0], pom[0], pom[1]], rtol=1e-12)


def _exog_covariates(covariates):
    nobs = dta_cat.shape[0]
    columns = [dta_cat[name].to_numpy(dtype=float) for name in covariates]
    return np.column_stack([np.ones(nobs)] + columns)


def _ra_sandwich(endog, exog, tind, res_select=None):
    # ATE, POM0 and POM1 of regression adjustment, unweighted (ra) or with
    # the inverse probability weights 1 / (1 - p) and 1 / p (ipw_ra), and
    # their HC0 standard errors from the stacked estimating equations of the
    # effects, the two outcome regressions and the selection model, with
    # analytic derivatives: inv(A) B inv(A)' / nobs
    nobs, k = exog.shape
    if res_select is None:
        w0 = w1 = np.ones(nobs)
        k_all = 2 + 2 * k
    else:
        z = res_select.model.exog
        linpred = z @ res_select.params
        prob = res_select.model.cdf(linpred)
        dprob = res_select.model.pdf(linpred)[:, None] * z
        w0, w1 = 1 / (1 - prob), 1 / prob
        k_all = 2 + 2 * k + z.shape[1]
    xw0 = exog.T * ((1 - tind) * w0)
    xw1 = exog.T * (tind * w1)
    b0 = np.linalg.solve(xw0 @ exog, xw0 @ endog)
    b1 = np.linalg.solve(xw1 @ exog, xw1 @ endog)
    resid0, resid1 = endog - exog @ b0, endog - exog @ b1
    ate, pom0 = np.mean(exog @ (b1 - b0)), np.mean(exog @ b0)
    psi = [exog @ (b1 - b0) - ate, exog @ b0 - pom0,
           xw0.T * resid0[:, None], xw1.T * resid1[:, None]]
    # A, the derivative of the mean of psi with respect to the parameters
    # (ate, pom0, b0, b1, params of the selection model)
    jac = np.zeros((k_all, k_all))
    i0, i1 = slice(2, 2 + k), slice(2 + k, 2 + 2 * k)
    xbar = exog.mean(0)
    jac[0, 0] = jac[1, 1] = -1
    jac[0, i0], jac[0, i1], jac[1, i0] = -xbar, xbar, xbar
    jac[i0, i0] = -xw0 @ exog / nobs
    jac[i1, i1] = -xw1 @ exog / nobs
    if res_select is not None:
        isel = slice(2 + 2 * k, k_all)
        psi.append(res_select.model.score_obs(res_select.params))
        # through the weights 1 / (1 - p) and 1 / p
        jac[i0, isel] = (exog.T * ((1 - tind) * resid0 / (1 - prob) ** 2)
                         @ dprob / nobs)
        jac[i1, isel] = -(exog.T * (tind * resid1 / prob**2)) @ dprob / nobs
        jac[isel, isel] = res_select.model.hessian(res_select.params) / nobs
    infl = np.linalg.solve(jac, np.column_stack(psi).T)[:2]
    contrast = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
    cov = contrast @ (infl @ infl.T / nobs**2) @ contrast.T
    return np.array([ate, pom0, ate + pom0]), np.sqrt(np.diag(cov))


@pytest.mark.parametrize("covariates", [[], ["mage"], ["mmarried_"]],
                         ids=["constant", "mage", "mmarried"])
@pytest.mark.parametrize("meth", ["ra", "ipw_ra"])
def test_ra_few_covariates_bse(meth, covariates):
    # With at most one covariate besides the constant in the outcome model,
    # the moment conditions of ATE and POM0 are constant or both linear in
    # the covariate, so the covariance of the moment conditions is singular.
    # The GMM is exactly identified and its covariance does not need the
    # inverse of that matrix. The standard errors used to raise LinAlgError
    # or be NaN or wrong (by a factor of up to 100).
    endog = dta_cat["bweight"].to_numpy(dtype=float)
    tind = dta_cat["mbsmoke_"].to_numpy(dtype=float)
    exog = _exog_covariates(covariates)
    teff = TreatmentEffect(OLS(endog, exog), tind,
                           results_select=res_probit)
    res = getattr(teff, meth)()
    res_select = res_probit if meth == "ipw_ra" else None
    effect, sd = _ra_sandwich(endog, exog, tind, res_select=res_select)
    assert_allclose(res.effect, effect, rtol=1e-10)
    # numerical derivatives of the moment conditions, error about 1e-8
    assert_allclose(res.sd, sd, rtol=1e-6)


@pytest.mark.parametrize("meth", ["ra", "ipw_ra"])
def test_ra_constant_only_bse(meth):
    # With only a constant in the outcome model, ra is the difference in
    # group means, with the standard errors sqrt(var / nobs) (ddof=0) of the
    # group means, and ipw_ra is the difference in inverse probability
    # weighted group means, which is ipw with other moment conditions.
    endog = dta_cat["bweight"].to_numpy(dtype=float)
    tind = dta_cat["mbsmoke_"].to_numpy(dtype=float)
    teff = TreatmentEffect(OLS(endog, _exog_covariates([])), tind,
                           results_select=res_probit)
    res = getattr(teff, meth)()
    if meth == "ra":
        y0, y1 = endog[tind == 0], endog[tind == 1]
        se0, se1 = np.sqrt(y0.var() / len(y0)), np.sqrt(y1.var() / len(y1))
        effect = [y1.mean() - y0.mean(), y0.mean(), y1.mean()]
        sd = [np.hypot(se0, se1), se0, se1]
    else:
        res_ipw = teff.ipw()
        effect, sd = res_ipw.effect, res_ipw.sd
    assert_allclose(res.effect, effect, rtol=1e-10)
    # numerical derivatives of the moment conditions, error about 1e-8
    assert_allclose(res.sd, sd, rtol=1e-7)


@pytest.mark.parametrize("effect_group", ["all", 1, 0])
@pytest.mark.parametrize("meth", ["ipw", "ra", "aipw", "aipw_wls", "ipw_ra"])
def test_bse_units(meth, effect_group):
    # The units of the regressors do not matter, and the units of the outcome
    # only scale the effects and standard errors. The derivative of the moment
    # conditions used the step 1e-4 for all parameters. That is larger than the
    # coefficient of an income in dollars, and is lost in the rounding of the
    # coefficients if the outcome is large.
    rng = np.random.default_rng(20261230)
    nobs = 500
    age, income = rng.uniform(20, 60, nobs), rng.uniform(20, 120, nobs)
    linpred = 0.02 * (age - 40) + 0.01 * (income - 70)
    tind = (linpred + rng.logistic(size=nobs) > 0).astype(float)
    endog = 1 + tind + 0.05 * age + 0.02 * income + rng.normal(size=nobs)

    def effects(age, income, endog):
        exog = np.column_stack([np.ones(nobs), age, income])
        res_select = Logit(tind, exog).fit(method="newton", tol=1e-12, disp=0)
        # the bounds change some of the propensity scores
        teff = TreatmentEffect(
            OLS(endog, exog), tind, results_select=res_select, ps_bounds=(0.4, 0.6)
        )
        assert 0.1 < np.mean(np.isin(teff.prob_select, [0.4, 0.6])) < 0.9
        return getattr(teff, meth)(effect_group=effect_group)

    res = effects((age - 40) / 20, (income - 70) / 50, endog)
    for unit in [1, 1e4]:
        res_unit = effects(age, income * unit, endog)
        assert_allclose(res_unit.effect, res.effect, rtol=1e-8)
        assert_allclose(res_unit.sd, res.sd, rtol=1e-7)
    res_unit = effects(age, income, endog * 1e8)
    assert_allclose(res_unit.effect, res.effect * 1e8, rtol=1e-8)
    assert_allclose(res_unit.sd, res.sd * 1e8, rtol=1e-7)


@pytest.mark.parametrize("meth", ["ipw_ra", "aipw_wls"])
def test_select_params_not_six(meth):
    # GMM moment conditions used to hardcode 6 selection parameters
    formula_sel = "mbsmoke_ ~ mmarried_ + mage + fbaby_"
    res_sel = Probit.from_formula(formula_sel, dta_cat).fit(disp=0)
    formula_outcome = "bweight ~ prenatal1_ + mmarried_ + mage + fbaby_"
    mod = OLS.from_formula(formula_outcome, dta_cat)
    tind = np.asarray(dta_cat["mbsmoke_"])
    teff = TreatmentEffect(mod, tind, results_select=res_sel)

    res1 = getattr(teff, meth)(return_results=False)
    res0 = getattr(teff, meth)(return_results=True)
    assert_allclose(res1, res0.effect, rtol=1e-12)
    assert_allclose(res0.start_params, res0.results_gmm.params, rtol=1e-12)


@pytest.mark.parametrize("meth", ["ipw", "aipw", "aipw_wls", "ipw_ra"])
@pytest.mark.parametrize("effect_group", ["all", 1, 0])
@option_context("future.pandas_predict", True)
def test_ps_bounds_gmm(meth, effect_group):
    # The moment conditions of the GMM have to clip the propensity score at
    # the same bounds as the point estimates. The estimates solve the exactly
    # identified moment conditions, so the GMM stays at them if it does.
    bounds = (0.1, 0.3)
    prob = res_probit.predict()
    # more than 40% of the propensity scores are clipped
    assert np.mean((prob < bounds[0]) | (prob > bounds[1])) > 0.4
    formula_outcome = "bweight ~ prenatal1_ + mmarried_ + mage + fbaby_"
    mod = OLS.from_formula(formula_outcome, dta_cat)
    tind = np.asarray(dta_cat["mbsmoke_"])
    teff = TreatmentEffect(mod, tind, results_select=res_probit,
                           ps_bounds=bounds)
    assert_allclose(teff.prob_select, np.clip(prob, *bounds), rtol=1e-12)

    point = getattr(teff, meth)(return_results=False,
                                effect_group=effect_group)
    res = getattr(teff, meth)(return_results=True, effect_group=effect_group)
    assert_allclose(res.effect, point, rtol=1e-12)
    assert_allclose(res.start_params, res.results_gmm.params, rtol=1e-12)

    # the bounds change the estimate
    teff_default = TreatmentEffect(mod, tind, results_select=res_probit)
    point_default = getattr(teff_default, meth)(
        return_results=False, effect_group=effect_group)
    assert abs(point[0] - point_default[0]) > 0.5


@pytest.mark.parametrize("kind", ["list", "tuple", "series", "frame", "bool"])
@pytest.mark.parametrize("meth", ["ipw", "ra", "aipw", "aipw_wls", "ipw_ra"])
def test_treatment_array_like(kind, meth):
    # The treatment indicator is array_like: a list, a tuple or a DataFrame
    # with one column raised an exception.
    formula_outcome = "bweight ~ prenatal1_ + mmarried_ + mage + fbaby_"
    mod = OLS.from_formula(formula_outcome, dta_cat)
    tind = np.asarray(dta_cat["mbsmoke_"])
    convert = {"list": list, "tuple": tuple, "series": pd.Series,
               "frame": lambda x: pd.DataFrame({"mbsmoke_": x}),
               "bool": lambda x: x.astype(bool)}[kind]
    teff = TreatmentEffect(mod, convert(tind), results_select=res_probit)
    teff_array = TreatmentEffect(mod, tind, results_select=res_probit)
    assert_allclose(getattr(teff, meth)(return_results=False),
                    getattr(teff_array, meth)(return_results=False),
                    rtol=1e-13)


@pytest.mark.parametrize("coding", ["one_two", "one_zero_two", "missing"])
def test_treatment_not_binary(coding):
    # Only a 0/1 (or boolean) treatment is valid. A treatment coded 1 for the
    # treated and 2 for the controls was accepted, and ipw, aipw and aipw_wls
    # used the codes in their weights and gave wrong estimates.
    formula_outcome = "bweight ~ prenatal1_ + mmarried_ + mage + fbaby_"
    mod = OLS.from_formula(formula_outcome, dta_cat)
    tind = np.asarray(dta_cat["mbsmoke_"], dtype=float)
    if coding == "one_two":
        treatment = np.where(tind == 1, 1.0, 2.0)
    elif coding == "one_zero_two":
        treatment = tind.copy()
        treatment[10] = 2
    else:
        treatment = tind.copy()
        treatment[10] = np.nan
    with pytest.raises(ValueError, match="treatment must be coded 1"):
        TreatmentEffect(mod, treatment, results_select=res_probit)
    with pytest.raises(ValueError, match="treatment must be coded 1"):
        TreatmentEffect(mod, treatment)


def test_treatment_minus_one_one_deprecated():
    # 1 is the larger code, so that it is the treated group. ra for all
    # observations and ipw_ra only use which observations are treated.
    formula_outcome = "bweight ~ prenatal1_ + mmarried_ + mage + fbaby_"
    mod = OLS.from_formula(formula_outcome, dta_cat)
    tind = np.asarray(dta_cat["mbsmoke_"])
    with pytest.warns(FutureWarning, match="A treatment coded -1 and 1") as rec:
        teff = TreatmentEffect(mod, 2 * tind - 1, results_select=res_probit)
    assert rec[0].filename == __file__
    ref = TreatmentEffect(mod, tind, results_select=res_probit)

    assert_allclose(teff.ra(return_results=False),
                    ref.ra(return_results=False), rtol=1e-13)
    assert_allclose(teff.ra().results_gmm.bse, ref.ra().results_gmm.bse,
                    rtol=1e-13)
    for effect_group in ["all", 1, 0]:
        assert_allclose(
            teff.ipw_ra(effect_group=effect_group, return_results=False),
            ref.ipw_ra(effect_group=effect_group, return_results=False),
            rtol=1e-13)

    # estimators that used the codes, and were wrong
    for meth in [teff.ipw, teff.aipw, teff.aipw_wls]:
        with pytest.raises(ValueError, match="treatment must be coded 1"):
            meth(return_results=False)
    for effect_group in [1, "treated", 0, "control"]:
        with pytest.raises(ValueError, match="treatment must be coded 1"):
            teff.ra(effect_group=effect_group, return_results=False)


@pytest.mark.parametrize(
    "bounds",
    [(0, 0.5), (0.5, 1), (0.6, 0.4), (0.3, 0.3), (-0.1, 0.9), (0.1, 1.5),
     (np.nan, 0.9), (0.1, np.nan)],
)
def test_ps_bounds_invalid(bounds):
    formula_outcome = "bweight ~ prenatal1_ + mmarried_ + mage + fbaby_"
    mod = OLS.from_formula(formula_outcome, dta_cat)
    tind = np.asarray(dta_cat["mbsmoke_"])
    with pytest.raises(ValueError, match="ps_bounds values must satisfy"):
        TreatmentEffect(mod, tind, results_select=res_probit, ps_bounds=bounds)


@pytest.mark.parametrize("bounds", [(0.1,), (0.1, 0.5, 0.9), 0.5])
def test_ps_bounds_shape(bounds):
    formula_outcome = "bweight ~ prenatal1_ + mmarried_ + mage + fbaby_"
    mod = OLS.from_formula(formula_outcome, dta_cat)
    tind = np.asarray(dta_cat["mbsmoke_"])
    with pytest.raises(ValueError, match="ps_bounds"):
        TreatmentEffect(mod, tind, results_select=res_probit, ps_bounds=bounds)


@pytest.fixture(scope="module")
def teff_geex():
    # The selection model of the other tests with mage2 / 1000. The standard
    # errors need derivatives with the absolute step 1e-4 of the GMM, which is
    # too large for the coefficient of mage2, see res_probit_scaled.
    data = dta_cat.assign(mage2=dta_cat["mage2"] / 1000)
    res_select = Probit.from_formula(formula, data).fit(disp=0, tol=1e-12)
    mod = OLS.from_formula("bweight ~ prenatal1_ + mmarried_ + mage + fbaby_", data)
    tind = np.asarray(dta_cat["mbsmoke_"])
    table = pd.read_csv(cur_dir / "results" / "teffects_geex.csv")
    table = table.set_index(["meth", "group", "lower"])
    return mod, tind, res_select, table


@pytest.mark.parametrize("effect_group", ["all", 1, 0])
@pytest.mark.parametrize(
    "meth, bounds",
    [(meth, None) for meth in ("ipw", "ra", "aipw", "aipw_wls", "ipw_ra")]
    # more than 40% of the propensity scores are at these bounds
    + [(meth, (0.1, 0.3)) for meth in ("ipw", "aipw", "aipw_wls", "ipw_ra")],
)
def test_geex(teff_geex, meth, bounds, effect_group):
    # estimates and standard errors of the stacked estimating equations from
    # R geex, see results/generate_results_teffects_geex.R
    mod, tind, res_select, table = teff_geex
    kwds = {} if bounds is None else {"ps_bounds": bounds}
    res2 = table.loc[(meth, str(effect_group), 0 if bounds is None else bounds[0])]
    teff = TreatmentEffect(mod, tind, results_select=res_select, **kwds)
    res = getattr(teff, meth)(effect_group=effect_group)
    assert_allclose(res.effect, res2[["ate", "pom0", "pom1"]], rtol=1e-9)
    # With binding bounds, the step of the derivative moves some propensity
    # scores across a bound, which gives an error of up to 1e-3. Otherwise the
    # error of the numerical derivative is at most 6e-7.
    rtol = 1e-6 if bounds is None else 2e-3
    sd2 = res2[["se_ate", "se_pom0", "se_pom1"]]
    assert_allclose(res.sd, sd2, rtol=rtol)
    # normal distribution
    ci = res.conf_int()
    q = 1.959963984540054
    assert_allclose(ci[:, 0], res.effect - q * res.sd, rtol=1e-10)
    assert_allclose(ci[:, 1], res.effect + q * res.sd, rtol=1e-10)


@pytest.fixture(scope="module")
def binary_outcome():
    rng = np.random.default_rng(12345)
    nobs = 500
    x1 = rng.standard_normal(nobs)
    exog = np.column_stack((np.ones(nobs), x1))
    treatment = (rng.uniform(size=nobs) < 1 / (1 + np.exp(-x1))).astype(int)
    prob = 1 / (1 + np.exp(0.5 - x1 - 0.7 * treatment))
    endog = (rng.uniform(size=nobs) < prob).astype(float)
    res_select = Probit(treatment, exog).fit(disp=0)
    return endog, exog, treatment, res_select


# outcome models whose settings a refit from endog and exog would lose
DROPPED = {
    "family": lambda y, x, w: GLM(y, x, family=families.Binomial()),
    "link": lambda y, x, w: GLM(y, x, family=families.Gaussian(families.links.Log())),
    "offset": lambda y, x, w: GLM(y, x, offset=w),
    "exposure": lambda y, x, w: Poisson(y, x, exposure=w),
    "freq_weights": lambda y, x, w: GLM(y, x, freq_weights=np.ceil(w)),
    "var_weights": lambda y, x, w: GLM(y, x, var_weights=w),
    "weights": lambda y, x, w: WLS(y, x, weights=w),
    "sigma": lambda y, x, w: GLS(y, x, sigma=w),
}


@pytest.mark.parametrize("return_results", [True, False])
@pytest.mark.parametrize("meth", ["ra", "aipw", "aipw_wls", "ipw_ra"])
@pytest.mark.parametrize("case", DROPPED)
def test_outcome_model_settings_not_dropped(binary_outcome, case, meth, return_results):
    endog, exog, treatment, res_select = binary_outcome
    weights = np.linspace(1, 2, len(endog))
    mod = DROPPED[case](endog, exog, weights)
    teff = TreatmentEffect(mod, treatment, results_select=res_select)
    name = "family" if case == "link" else case
    with pytest.raises(ValueError, match=f"drops its {name}"):
        getattr(teff, meth)(return_results=return_results)


def test_ipw_does_not_use_outcome_model(binary_outcome):
    endog, exog, treatment, res_select = binary_outcome
    expected = TreatmentEffect(OLS(endog, exog), treatment, res_select)
    mod = GLM(endog, exog, family=families.Binomial())
    teff = TreatmentEffect(mod, treatment, res_select)
    assert_allclose(teff.ipw(return_results=False), expected.ipw(return_results=False))


@pytest.mark.parametrize("meth", ["ra", "aipw", "aipw_wls", "ipw_ra"])
@pytest.mark.parametrize("model", [GLM, WLS, GLS])
def test_linear_outcome_model(binary_outcome, model, meth):
    # these are the same model as OLS
    endog, exog, treatment, res_select = binary_outcome
    expected = TreatmentEffect(OLS(endog, exog), treatment, res_select)
    teff = TreatmentEffect(model(endog, exog), treatment, res_select)
    assert_allclose(
        getattr(teff, meth)(return_results=False),
        getattr(expected, meth)(return_results=False),
    )
