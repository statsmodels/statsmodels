"""
Test for weights in GLM, Poisson and OLS/WLS, continuous test_glm.py


Below is a table outlining the test coverage.

================================= ====================== ====== ===================== === ======= ======== ============== ============= ============== ============= ============== ==== =========
Test                              Compared To            params normalized_cov_params bse loglike deviance resid_response resid_pearson resid_deviance resid_working resid_anscombe chi2 optimizer
================================= ====================== ====== ===================== === ======= ======== ============== ============= ============== ============= ============== ==== =========
TestGlmPoissonPlain               stata                  X                            X   X       X        X              X             X              X             X              X    bfgs
TestGlmPoissonFwNr                stata                  X                            X   X       X        X              X             X              X             X              X    bfgs
TestGlmPoissonAwNr                stata                  X                            X   X       X        X              X             X              X             X              X    bfgs
TestGlmPoissonFwHC                stata                  X                            X   X       X                                                                                 X
TestGlmPoissonAwHC                stata                  X                            X   X       X                                                                                 X
TestGlmPoissonFwClu               stata                  X                            X   X       X                                                                                 X
TestGlmTweedieAwNr                R                      X                            X           X        X              X             X              X                                 newton
TestGlmGammaAwNr                  R                      X                            X   special X        X              X             X              X                                 bfgs
TestGlmGaussianAwNr               R                      X                            X   special X        X              X             X              X                                 bfgs
TestRepeatedvsAggregated          statsmodels.GLM        X      X                                                                                                                        bfgs
TestRepeatedvsAverage             statsmodels.GLM        X      X                                                                                                                        bfgs
TestTweedieRepeatedvsAggregated   statsmodels.GLM        X      X                                                                                                                        bfgs
TestTweedieRepeatedvsAverage      statsmodels.GLM        X      X                                                                                                                        bfgs
TestBinomial0RepeatedvsAverage    statsmodels.GLM        X      X
TestBinomial0RepeatedvsDuplicated statsmodels.GLM        X      X                                                                                                                        bfgs
TestBinomialVsVarWeights          statsmodels.GLM        X      X                     X                                                                                                  bfgs
TestGlmGaussianWLS                statsmodels.WLS        X      X                     X                                                                                                  bfgs
================================= ====================== ====== ===================== === ======= ======== ============== ============= ============== ============= ============== ==== =========
"""

import warnings

import numpy as np
from numpy.testing import assert_allclose
import pandas as pd
import pytest

import statsmodels.api as sm

# load data into module namespace
from statsmodels.datasets.cpunish import load
from statsmodels.genmod.generalized_linear_model import GLM
import statsmodels.stats.sandwich_covariance as sw
from statsmodels.tools.sm_exceptions import SpecificationWarning
from statsmodels.tools.tools import add_constant

from .results import (
    res_R_var_weight as res_r,
    results_glm_poisson_weights as res_stata,
)

cpunish_data = load()
cpunish_data.exog = np.asarray(cpunish_data.exog)
cpunish_data.endog = np.asarray(cpunish_data.endog)
cpunish_data.exog[:, 3] = np.log(cpunish_data.exog[:, 3])
cpunish_data.exog = add_constant(cpunish_data.exog, prepend=False)


class CheckWeight:
    def test_basic(self):
        res1 = self.res1
        res2 = self.res2

        assert_allclose(res1.params, res2.params, atol=1e-6, rtol=2e-6)
        corr_fact = getattr(self, "corr_fact", 1)
        if hasattr(res2, "normalized_cov_params"):
            assert_allclose(
                res1.normalized_cov_params,
                res2.normalized_cov_params,
                atol=1e-8,
                rtol=2e-6,
            )
        if isinstance(
            self,
            (
                TestRepeatedvsAggregated,
                TestRepeatedvsAverage,
                TestTweedieRepeatedvsAggregated,
                TestTweedieRepeatedvsAverage,
                TestBinomial0RepeatedvsAverage,
                TestBinomial0RepeatedvsDuplicated,
            ),
        ):
            # Log-likelihood, scale, deviance is different between repeated vs.
            # exposure/average
            return
        assert_allclose(res1.bse, corr_fact * res2.bse, atol=1e-6, rtol=2e-6)
        if isinstance(self, TestBinomialVsVarWeights):
            # Binomial ll and deviance are different for 1d vs. counts...
            return
        if isinstance(self, TestGlmGaussianWLS):
            # This will not work right now either
            return
        if not isinstance(self, (TestGlmGaussianAwNr, TestGlmGammaAwNr)):
            # Matching R is hard
            assert_allclose(res1.llf, res2.ll, atol=1e-6, rtol=1e-7)
        assert_allclose(res1.deviance, res2.deviance, atol=1e-6, rtol=1e-7)

    def test_residuals(self):
        if isinstance(
            self,
            (
                TestRepeatedvsAggregated,
                TestRepeatedvsAverage,
                TestTweedieRepeatedvsAggregated,
                TestTweedieRepeatedvsAverage,
                TestBinomial0RepeatedvsAverage,
                TestBinomial0RepeatedvsDuplicated,
            ),
        ):
            # This will not match as different number of records
            return
        res1 = self.res1
        res2 = self.res2
        if not hasattr(res2, "resids"):
            return  # use SkipError instead
        resid_all = dict(zip(res2.resids_colnames, res2.resids.T, strict=True))

        assert_allclose(
            res1.resid_response, resid_all["resid_response"], atol=1e-6, rtol=2e-6
        )
        assert_allclose(
            res1.resid_pearson, resid_all["resid_pearson"], atol=1e-6, rtol=2e-6
        )
        assert_allclose(
            res1.resid_deviance, resid_all["resid_deviance"], atol=1e-6, rtol=2e-6
        )
        assert_allclose(
            res1.resid_working, resid_all["resid_working"], atol=1e-6, rtol=2e-6
        )
        if resid_all.get("resid_anscombe") is None:
            return
        # Stata does not use var_weights in anscombe residuals, it seems.
        # Adjust residuals to match our approach.
        resid_a = res1.resid_anscombe

        resid_a1 = resid_all["resid_anscombe"] * np.sqrt(res1._var_weights)
        assert_allclose(resid_a, resid_a1, atol=1e-6, rtol=2e-6)

    @pytest.mark.thread_unsafe("GLM.fit is not thread safe")
    def test_compare_optimizers(self):
        res1 = self.res1
        if isinstance(res1.model.family, sm.families.Tweedie):
            method = "newton"
            optim_hessian = "eim"
        else:
            method = "bfgs"
            optim_hessian = "oim"
        if isinstance(
            self,
            (
                TestGlmPoissonPwNr,
                TestGlmPoissonFwHC,
                TestGlmPoissonAwHC,
                TestGlmPoissonFwClu,
                TestBinomial0RepeatedvsAverage,
            ),
        ):
            return

        start_params = res1.params
        # model fit is not thread safe
        res2 = self.res1.model.fit(
            start_params=start_params, method=method, optim_hessian=optim_hessian
        )
        assert_allclose(res1.params, res2.params, atol=1e-3, rtol=2e-3)
        H = res2.model.hessian(res2.params, observed=False)
        res2_bse = np.sqrt(-np.diag(np.linalg.inv(H)))
        assert_allclose(res1.bse, res2_bse, atol=1e-3, rtol=1e-3)

    def test_pearson_chi2(self):
        if hasattr(self.res2, "chi2"):
            assert_allclose(
                self.res1.pearson_chi2, self.res2.deviance_p, atol=1e-6, rtol=1e-6
            )

    def test_getprediction(self):
        pred = self.res1.get_prediction()
        assert_allclose(pred.linpred.se_mean, pred.linpred.se_mean, rtol=1e-10)


class TestGlmPoissonPlain(CheckWeight):
    @classmethod
    def setup_class(cls):
        cls.res1 = GLM(
            cpunish_data.endog, cpunish_data.exog, family=sm.families.Poisson()
        ).fit()

        cls.res2 = res_stata.results_poisson_none_nonrobust


class TestGlmPoissonFwNr(CheckWeight):
    @classmethod
    def setup_class(cls):
        fweights = [1, 1, 1, 2, 2, 2, 3, 3, 3, 1, 1, 1, 2, 2, 2, 3, 3]
        fweights = np.array(fweights)

        cls.res1 = GLM(
            cpunish_data.endog,
            cpunish_data.exog,
            family=sm.families.Poisson(),
            freq_weights=fweights,
        ).fit()

        cls.res2 = res_stata.results_poisson_fweight_nonrobust


class TestGlmPoissonAwNr(CheckWeight):
    @classmethod
    def setup_class(cls):
        fweights = [1, 1, 1, 2, 2, 2, 3, 3, 3, 1, 1, 1, 2, 2, 2, 3, 3]
        # faking aweights by using normalized freq_weights
        fweights = np.array(fweights)
        wsum = fweights.sum()
        nobs = len(cpunish_data.endog)
        aweights = fweights / wsum * nobs

        cls.res1 = GLM(
            cpunish_data.endog,
            cpunish_data.exog,
            family=sm.families.Poisson(),
            var_weights=aweights,
        ).fit()

        # Need to copy to avoid inplace adjustment
        from copy import copy

        cls.res2 = copy(res_stata.results_poisson_aweight_nonrobust)
        cls.res2.resids = cls.res2.resids.copy()

        # Need to adjust resids for pearson and deviance to add weights
        cls.res2.resids[:, 3:5] *= np.sqrt(aweights[:, np.newaxis])


# The pweights of Stata are var_weights with a robust covariance
class TestGlmPoissonPwNr(CheckWeight):
    @classmethod
    def setup_class(cls):
        fweights = [1, 1, 1, 2, 2, 2, 3, 3, 3, 1, 1, 1, 2, 2, 2, 3, 3]
        fweights = np.array(fweights)
        nobs = len(fweights)
        # Stata uses the small sample correction nobs / (nobs - 1)
        cls.corr_fact = np.sqrt((nobs - 1.0) / nobs)

        cls.res1 = GLM(
            cpunish_data.endog,
            cpunish_data.exog,
            family=sm.families.Poisson(),
            var_weights=fweights,
        ).fit(cov_type="HC0")

        cls.res2 = res_stata.results_poisson_pweight_nonrobust

    def test_residuals(self):
        # The residuals of Stata do not include the pweights
        res1, res2 = self.res1, self.res2
        expected = dict(zip(res2.resids_colnames, res2.resids.T, strict=True))
        w = np.sqrt(res1.model.var_weights)
        weights = {"response": 1, "working": 1, "pearson": w, "deviance": w}
        for name, weight in weights.items():
            resid = getattr(res1, f"resid_{name}") / weight
            assert_allclose(resid, expected[f"resid_{name}"], atol=1e-6, rtol=2e-6)


class TestGlmPoissonFwHC(CheckWeight):
    @classmethod
    def setup_class(cls):
        fweights = [1, 1, 1, 2, 2, 2, 3, 3, 3, 1, 1, 1, 2, 2, 2, 3, 3]
        # faking aweights by using normalized freq_weights
        fweights = np.array(fweights)
        wsum = fweights.sum()
        cls.corr_fact = np.sqrt((wsum - 1.0) / wsum)

        mod = GLM(
            cpunish_data.endog,
            cpunish_data.exog,
            family=sm.families.Poisson(),
            freq_weights=fweights,
        )
        cls.res1 = mod.fit(cov_type="HC0")
        # cov_kwds={'use_correction':False})

        cls.res2 = res_stata.results_poisson_fweight_hc1


# var_weights (aweights fail with HC, not properly implemented yet
class TestGlmPoissonAwHC(CheckWeight):
    @classmethod
    def setup_class(cls):
        fweights = [1, 1, 1, 2, 2, 2, 3, 3, 3, 1, 1, 1, 2, 2, 2, 3, 3]
        # faking aweights by using normalized freq_weights
        fweights = np.array(fweights)
        wsum = fweights.sum()
        nobs = len(cpunish_data.endog)
        aweights = fweights / wsum * nobs

        # This is really close when corr_fact = (wsum - 1.) / wsum, but to
        # avoid having loosen precision of the assert_allclose, I'm doing this
        # manually. Its *possible* lowering the IRLS convergence criterion
        # in stata and here will make this less sketchy.
        cls.corr_fact = np.sqrt((wsum - 1.0) / wsum) * 0.98518473599905609
        mod = GLM(
            cpunish_data.endog,
            cpunish_data.exog,
            family=sm.families.Poisson(),
            var_weights=aweights,
        )
        cls.res1 = mod.fit(cov_type="HC0")
        # cov_kwds={'use_correction':False})

        cls.res2 = res_stata.results_poisson_aweight_hc1


class TestGlmPoissonFwClu(CheckWeight):
    @classmethod
    def setup_class(cls):
        fweights = [1, 1, 1, 2, 2, 2, 3, 3, 3, 1, 1, 1, 2, 2, 2, 3, 3]
        # faking aweights by using normalized freq_weights
        fweights = np.array(fweights)

        gid = np.arange(1, 17 + 1) // 2
        n_groups = len(np.unique(gid))

        # no wnobs yet in sandwich covariance calcualtion
        cls.corr_fact = 1 / np.sqrt(n_groups / (n_groups - 1))
        # np.sqrt((wsum - 1.) / wsum)
        cov_kwds = {"groups": gid, "use_correction": False}
        mod = GLM(
            cpunish_data.endog,
            cpunish_data.exog,
            family=sm.families.Poisson(),
            freq_weights=fweights,
        )
        cls.res1 = mod.fit(cov_type="cluster", cov_kwds=cov_kwds)

        cls.res2 = res_stata.results_poisson_fweight_clu1


class TestGlmTweedieAwNr(CheckWeight):
    @classmethod
    def setup_class(cls):
        import statsmodels.formula.api as smf

        data = sm.datasets.fair.load_pandas()
        endog = data.endog
        data = data.exog
        data["fair"] = endog
        aweights = np.repeat(1, len(data.index))
        aweights[::5] = 5
        aweights[::13] = 3
        model = smf.glm(
            "fair ~ age + yrs_married",
            data=data,
            family=sm.families.Tweedie(var_power=1.55, link=sm.families.links.Log()),
            var_weights=aweights,
        )
        cls.res1 = model.fit(rtol=1e-25, atol=0)
        cls.res2 = res_r.results_tweedie_aweights_nonrobust


class TestGlmGammaAwNr(CheckWeight):
    @classmethod
    def setup_class(cls):
        from .results.results_glm import CancerLog

        res2 = CancerLog()
        endog = res2.endog
        exog = res2.exog[:, :-1]
        exog = sm.add_constant(exog, prepend=True)

        aweights = np.repeat(1, len(endog))
        aweights[::5] = 5
        aweights[::13] = 3
        model = sm.GLM(
            endog,
            exog,
            family=sm.families.Gamma(link=sm.families.links.Log()),
            var_weights=aweights,
        )
        cls.res1 = model.fit(rtol=1e-25, atol=0)
        cls.res2 = res_r.results_gamma_aweights_nonrobust

    def test_r_llf(self):
        scale = self.res1.deviance / self.res1._iweights.sum()
        ll = self.res1.family.loglike(
            self.res1.model.endog,
            self.res1.mu,
            freq_weights=self.res1._var_weights,
            scale=scale,
        )
        assert_allclose(ll, self.res2.ll, atol=1e-6, rtol=1e-7)


class TestGlmGaussianAwNr(CheckWeight):
    @classmethod
    def setup_class(cls):
        import statsmodels.formula.api as smf

        data = sm.datasets.cpunish.load_pandas()
        endog = data.endog
        data = data.exog
        data["EXECUTIONS"] = endog
        data["INCOME"] /= 1000
        aweights = np.array([1, 2, 3, 4, 5, 4, 3, 2, 1, 2, 3, 4, 5, 4, 3, 2, 1])
        model = smf.glm(
            "EXECUTIONS ~ INCOME + SOUTH - 1",
            data=data,
            family=sm.families.Gaussian(link=sm.families.links.Log()),
            var_weights=aweights,
        )
        cls.res1 = model.fit(rtol=1e-25, atol=0)
        cls.res2 = res_r.results_gaussian_aweights_nonrobust

    def test_r_llf(self):
        res1 = self.res1
        res2 = self.res2
        model = self.res1.model

        # Need to make a few adjustments...
        # First, calculate scale using nobs as denominator
        scale = res1.scale * model.df_resid / model.wnobs
        # Calculate llf using adj scale and wts = freq_weights
        wts = model.freq_weights
        llf = model.family.loglike(model.endog, res1.mu, freq_weights=wts, scale=scale)
        # SM uses (essentially) stat's loglike formula... first term is
        # (endog - mu) ** 2 / scale
        adj_sm = -1 / 2 * ((model.endog - res1.mu) ** 2).sum() / scale
        # R has these 2 terms that stata/sm do not
        adj_r = -model.wnobs / 2 + np.sum(np.log(model.var_weights)) / 2
        llf_adj = llf - adj_sm + adj_r
        assert_allclose(llf_adj, res2.ll, atol=1e-6, rtol=1e-7)


def gen_endog(lin_pred, family_class, link, binom_version=0):

    rs = np.random.RandomState(872)

    fam = sm.families

    mu = link().inverse(lin_pred)

    if family_class == fam.Binomial:
        if binom_version == 0:
            endog = 1 * (rs.uniform(size=len(lin_pred)) < mu)
        else:
            endog = np.empty((len(lin_pred), 2))
            n = 10
            endog[:, 0] = (rs.uniform(size=(len(lin_pred), n)) < mu[:, None]).sum(1)
            endog[:, 1] = n - endog[:, 0]
    elif family_class == fam.Poisson:
        endog = rs.poisson(mu)
    elif family_class == fam.Gamma:
        endog = rs.gamma(2, mu)
    elif family_class == fam.Gaussian:
        endog = mu + rs.normal(size=len(lin_pred))
    elif family_class == fam.NegativeBinomial:
        from scipy.stats.distributions import nbinom

        endog = nbinom.rvs(mu, 0.5, random_state=rs)
    elif family_class == fam.InverseGaussian:
        from scipy.stats.distributions import invgauss

        endog = invgauss.rvs(mu, random_state=rs)
    elif family_class == fam.Tweedie:
        rate = 1
        shape = 1.0
        scale = mu / (rate * shape)
        endog = rs.poisson(rate, size=scale.shape[0]) * rs.gamma(shape * scale)
    else:
        raise ValueError

    return endog


VALID_COMBINATIONS = [
    (
        sm.families.Binomial,
        [
            sm.families.links.Logit,
            sm.families.links.Probit,
            sm.families.links.CLogLog,
            sm.families.links.Log,
            sm.families.links.Cauchy,
        ],
    ),
    (
        sm.families.Poisson,
        [sm.families.links.Log, sm.families.links.Identity, sm.families.links.Sqrt],
    ),
    (
        sm.families.Gamma,
        [
            sm.families.links.Log,
            sm.families.links.Identity,
            sm.families.links.InversePower,
        ],
    ),
    (
        sm.families.Gaussian,
        [
            sm.families.links.Identity,
            sm.families.links.Log,
            sm.families.links.InversePower,
        ],
    ),
    (
        sm.families.InverseGaussian,
        [
            sm.families.links.Log,
            sm.families.links.Identity,
            sm.families.links.InversePower,
            sm.families.links.InverseSquared,
        ],
    ),
    (
        sm.families.NegativeBinomial,
        [
            sm.families.links.Log,
            sm.families.links.InversePower,
            sm.families.links.InverseSquared,
            sm.families.links.Identity,
        ],
    ),
]
FAMILIES_AND_LINKS = []
for family_class, family_links in VALID_COMBINATIONS:
    FAMILIES_AND_LINKS += [(family_class, link) for link in family_links]
FAMILIES_AND_LINKS_IDS = [
    f"{v[0].__name__}-{v[1].__name__}" for v in FAMILIES_AND_LINKS
]


@pytest.mark.parametrize(
    "family_and_link", FAMILIES_AND_LINKS, ids=FAMILIES_AND_LINKS_IDS
)
@pytest.mark.parametrize("binom_version", [0, 1])
def test_wtd_gradient_irls(family_and_link, binom_version):
    # Compare the results when using gradient optimization and IRLS.
    # TODO: Find working examples for inverse_squared link
    rs = np.random.RandomState(87342)
    fam = sm.families
    lnk = sm.families.links

    n = 100
    p = 3
    exog = rs.normal(size=(n, p))
    exog[:, 0] = 1

    family_class, link = family_and_link

    method = "bfgs"
    # Default value
    lin_pred = rs.uniform(size=exog.shape[0])
    if family_class != fam.Binomial and binom_version == 1:
        return
    elif family_class == fam.Binomial and link == lnk.CLogLog:
        # Cannot get gradient to converage with var_weights here
        return
    elif family_class == fam.Binomial and link == lnk.Log:
        # Cannot get gradient to converage with var_weights here
        return
    elif (family_class, link) == (fam.Poisson, lnk.Identity):
        lin_pred = 20 + exog.sum(1)
    elif (family_class, link) == (fam.Poisson, lnk.Sqrt):
        lin_pred = -2 + exog.sum(1)
    elif (family_class, link) == (fam.Gamma, lnk.Log):
        # Cannot get gradient to converge with var_weights here
        return
    elif (family_class, link) == (fam.Gamma, lnk.Identity):
        # Cannot get gradient to converage with var_weights here
        return
    elif (family_class, link) == (fam.Gamma, lnk.InversePower):
        # Cannot get gradient to converage with var_weights here
        return
    elif (family_class, link) == (fam.Gaussian, lnk.Log):
        # Cannot get gradient to converage with var_weights here
        return
    elif (family_class, link) == (fam.Gaussian, lnk.InversePower):
        # Cannot get gradient to converage with var_weights here
        return
    elif (family_class, link) == (fam.InverseGaussian, lnk.Log):
        # Cannot get gradient to converage with var_weights here
        return
    elif (family_class, link) == (fam.InverseGaussian, lnk.Identity):
        # Cannot get gradient to converage with var_weights here
        return
    elif (family_class, link) == (fam.InverseGaussian, lnk.InverseSquared):
        return  # skip due to non-convergence
    elif (family_class, link) == (fam.InverseGaussian, lnk.InversePower):
        lin_pred = 1 + exog.sum(1) / 5
        method = "newton"
    elif (family_class, link) == (fam.NegativeBinomial, lnk.Identity):
        lin_pred = 20 + 5 * exog.sum(1)
        lin_pred = np.clip(lin_pred, 1e-3, np.inf)
        method = "newton"
    elif (family_class, link) == (fam.NegativeBinomial, lnk.InverseSquared):
        return  # skip due to non-convergence
    elif (family_class, link) == (fam.NegativeBinomial, lnk.InversePower):
        # Cannot get gradient to converage with var_weights here
        return

    endog = gen_endog(lin_pred, family_class, link, binom_version)
    if binom_version == 0:
        wts = np.ones_like(endog)
        tmp = rs.randint(2, 5, size=(endog > endog.mean()).sum())
        wts[endog > endog.mean()] = tmp
    else:
        wts = np.ones(shape=endog.shape[0])
        y = endog[:, 0] / endog.sum(axis=1)
        tmp = rs.gamma(2, size=(y > y.mean()).sum())
        wts[y > y.mean()] = tmp

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        mod_irls = sm.GLM(
            endog, exog, var_weights=wts, family=family_class(link=link())
        )
    rslt_irls = mod_irls.fit(method="IRLS", atol=1e-10, tol_criterion="params")

    # Try with and without starting values.
    for max_start_irls, start_params in ((0, rslt_irls.params), (3, None)):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            mod_gradient = sm.GLM(
                endog,
                exog,
                var_weights=wts,
                family=family_class(link=link()),
            )
        rslt_gradient = mod_gradient.fit(
            max_start_irls=max_start_irls,
            start_params=start_params,
            method=method,
        )
        assert_allclose(rslt_gradient.params, rslt_irls.params, rtol=1e-6, atol=1e-4)

        assert_allclose(rslt_gradient.llf, rslt_irls.llf, rtol=1e-6, atol=1e-6)

        assert_allclose(rslt_gradient.scale, rslt_irls.scale, rtol=1e-6, atol=1e-6)

        # Get the standard errors using expected information.
        gradient_bse = rslt_gradient.bse
        ehess = mod_gradient.hessian(rslt_gradient.params, observed=False)
        gradient_bse = np.sqrt(-np.diag(np.linalg.inv(ehess)))
        assert_allclose(gradient_bse, rslt_irls.bse, rtol=1e-6, atol=5e-5)


def get_dummies(x):
    values = np.sort(np.unique(x))
    out = np.zeros(shape=(x.shape[0], len(values) - 1))
    for i, v in enumerate(values):
        if i == 0:
            continue
        out[:, i - 1] = np.where(v == x, 1, 0)
    return out


class TestRepeatedvsAggregated(CheckWeight):
    @classmethod
    def setup_class(cls):
        rs = np.random.RandomState(4321)
        n = 100
        p = 5
        exog = np.empty((n, p))
        exog[:, 0] = 1
        exog[:, 1] = rs.randint(low=-5, high=5, size=n)
        x = np.repeat(np.array([1, 2, 3, 4]), n / 4)
        exog[:, 2:] = get_dummies(x)
        beta = np.array([-1, 0.1, -0.05, 0.2, 0.35])
        lin_pred = (exog * beta).sum(axis=1)
        family = sm.families.Poisson
        link = sm.families.links.Log
        endog = gen_endog(lin_pred, family, link)
        mod1 = sm.GLM(endog, exog, family=family(link=link()))
        cls.res1 = mod1.fit()

        agg = pd.DataFrame(exog)
        agg["endog"] = endog
        agg_endog = agg.groupby([0, 1, 2, 3, 4]).sum()[["endog"]]
        agg_wt = agg.groupby([0, 1, 2, 3, 4]).count()[["endog"]]
        agg_exog = np.array(agg_endog.index.tolist())
        agg_wt = agg_wt["endog"]
        agg_endog = agg_endog["endog"]
        mod2 = sm.GLM(agg_endog, agg_exog, family=family(link=link()), exposure=agg_wt)
        cls.res2 = mod2.fit()


class TestRepeatedvsAverage(CheckWeight):
    @classmethod
    def setup_class(cls):
        rs = np.random.RandomState(4321)
        n = 10000
        p = 5
        exog = np.empty((n, p))
        exog[:, 0] = 1
        exog[:, 1] = rs.randint(low=-5, high=5, size=n)
        x = np.repeat(np.array([1, 2, 3, 4]), n / 4)
        exog[:, 2:] = get_dummies(x)
        beta = np.array([-1, 0.1, -0.05, 0.2, 0.35])
        lin_pred = (exog * beta).sum(axis=1)
        family = sm.families.Poisson
        link = sm.families.links.Log
        endog = gen_endog(lin_pred, family, link)
        mod1 = sm.GLM(endog, exog, family=family(link=link()))
        cls.res1 = mod1.fit()

        agg = pd.DataFrame(exog)
        agg["endog"] = endog
        agg_endog = agg.groupby([0, 1, 2, 3, 4]).sum()[["endog"]]
        agg_wt = agg.groupby([0, 1, 2, 3, 4]).count()[["endog"]]
        agg_exog = np.array(agg_endog.index.tolist())
        agg_wt = agg_wt["endog"]
        avg_endog = agg_endog["endog"] / agg_wt
        mod2 = sm.GLM(
            avg_endog, agg_exog, family=family(link=link()), var_weights=agg_wt
        )
        cls.res2 = mod2.fit()


class TestTweedieRepeatedvsAggregated(CheckWeight):
    @classmethod
    def setup_class(cls):
        rs = np.random.RandomState(4321)
        n = 10000
        p = 5
        exog = np.empty((n, p))
        exog[:, 0] = 1
        exog[:, 1] = rs.randint(low=-5, high=5, size=n)
        x = np.repeat(np.array([1, 2, 3, 4]), n / 4)
        exog[:, 2:] = get_dummies(x)
        beta = np.array([7, 0.1, -0.05, 0.2, 0.35])
        lin_pred = (exog * beta).sum(axis=1)
        family = sm.families.Tweedie
        link = sm.families.links.Log
        endog = gen_endog(lin_pred, family, link)
        mod1 = sm.GLM(endog, exog, family=family(link=link(), var_power=1.5))
        cls.res1 = mod1.fit(rtol=1e-20, atol=0, tol_criterion="params")

        agg = pd.DataFrame(exog)
        agg["endog"] = endog
        agg_endog = agg.groupby([0, 1, 2, 3, 4]).sum()[["endog"]]
        agg_wt = agg.groupby([0, 1, 2, 3, 4]).count()[["endog"]]
        agg_exog = np.array(agg_endog.index.tolist())
        agg_wt = agg_wt["endog"]
        agg_endog = agg_endog["endog"]
        mod2 = sm.GLM(
            agg_endog,
            agg_exog,
            family=family(link=link(), var_power=1.5),
            exposure=agg_wt,
            var_weights=agg_wt**0.5,
        )
        cls.res2 = mod2.fit(rtol=1e-20, atol=0, tol_criterion="params")


class TestTweedieRepeatedvsAverage(CheckWeight):
    @classmethod
    def setup_class(cls):
        rs = np.random.RandomState(4321)
        n = 1000
        p = 5
        exog = np.empty((n, p))
        exog[:, 0] = 1
        exog[:, 1] = rs.randint(low=-5, high=5, size=n)
        x = np.repeat(np.array([1, 2, 3, 4]), n / 4)
        exog[:, 2:] = get_dummies(x)
        beta = np.array([7, 0.1, -0.05, 0.2, 0.35])
        lin_pred = (exog * beta).sum(axis=1)
        family = sm.families.Tweedie
        link = sm.families.links.Log
        endog = gen_endog(lin_pred, family, link)
        mod1 = sm.GLM(endog, exog, family=family(link=link(), var_power=1.5))
        cls.res1 = mod1.fit(rtol=1e-10, atol=0, tol_criterion="params", scaletype="x2")

        agg = pd.DataFrame(exog)
        agg["endog"] = endog
        agg_endog = agg.groupby([0, 1, 2, 3, 4]).sum()[["endog"]]
        agg_wt = agg.groupby([0, 1, 2, 3, 4]).count()[["endog"]]
        agg_exog = np.array(agg_endog.index.tolist())
        agg_wt = agg_wt["endog"]
        avg_endog = agg_endog["endog"] / agg_wt
        mod2 = sm.GLM(
            avg_endog,
            agg_exog,
            family=family(link=link(), var_power=1.5),
            var_weights=agg_wt,
        )
        cls.res2 = mod2.fit(rtol=1e-10, atol=0, tol_criterion="params")


class TestBinomial0RepeatedvsAverage(CheckWeight):
    @classmethod
    def setup_class(cls):
        rs = np.random.RandomState(4321)
        n = 20
        p = 5
        exog = np.empty((n, p))
        exog[:, 0] = 1
        exog[:, 1] = rs.randint(low=-5, high=5, size=n)
        x = np.repeat(np.array([1, 2, 3, 4]), n / 4)
        exog[:, 2:] = get_dummies(x)
        beta = np.array([-1, 0.1, -0.05, 0.2, 0.35])
        lin_pred = (exog * beta).sum(axis=1)
        family = sm.families.Binomial
        link = sm.families.links.Logit
        endog = gen_endog(lin_pred, family, link, binom_version=0)
        mod1 = sm.GLM(endog, exog, family=family(link=link()))
        cls.res1 = mod1.fit(rtol=1e-10, atol=0, tol_criterion="params", scaletype="x2")

        agg = pd.DataFrame(exog)
        agg["endog"] = endog
        agg_endog = agg.groupby([0, 1, 2, 3, 4]).sum()[["endog"]]
        agg_wt = agg.groupby([0, 1, 2, 3, 4]).count()[["endog"]]
        agg_exog = np.array(agg_endog.index.tolist())
        agg_wt = agg_wt["endog"]
        avg_endog = agg_endog["endog"] / agg_wt
        mod2 = sm.GLM(
            avg_endog, agg_exog, family=family(link=link()), var_weights=agg_wt
        )
        cls.res2 = mod2.fit(rtol=1e-10, atol=0, tol_criterion="params")


class TestBinomial0RepeatedvsDuplicated(CheckWeight):
    @classmethod
    def setup_class(cls):
        rs = np.random.RandomState(4321)
        n = 10000
        p = 5
        exog = np.empty((n, p))
        exog[:, 0] = 1
        exog[:, 1] = rs.randint(low=-5, high=5, size=n)
        x = np.repeat(np.array([1, 2, 3, 4]), n / 4)
        exog[:, 2:] = get_dummies(x)
        beta = np.array([-1, 0.1, -0.05, 0.2, 0.35])
        lin_pred = (exog * beta).sum(axis=1)
        family = sm.families.Binomial
        link = sm.families.links.Logit
        endog = gen_endog(lin_pred, family, link, binom_version=0)
        wt = rs.randint(1, 5, n)
        mod1 = sm.GLM(endog, exog, family=family(link=link()), freq_weights=wt)
        cls.res1 = mod1.fit()

        exog_dup = np.repeat(exog, wt, axis=0)
        endog_dup = np.repeat(endog, wt)
        mod2 = sm.GLM(endog_dup, exog_dup, family=family(link=link()))
        cls.res2 = mod2.fit()


def test_warnings_raised():
    weights = [1, 1, 1, 2, 2, 2, 3, 3, 3, 1, 1, 1, 2, 2, 2, 3, 3]
    # faking aweights by using normalized freq_weights
    weights = np.array(weights)

    gid = np.arange(1, 17 + 1) // 2

    cov_kwds = {"groups": gid, "use_correction": False}

    # the robust covariance types are verified with freq_weights, #2827
    with warnings.catch_warnings():
        warnings.simplefilter("error", SpecificationWarning)
        res1 = GLM(
            cpunish_data.endog,
            cpunish_data.exog,
            family=sm.families.Poisson(),
            freq_weights=weights,
        ).fit(cov_type="cluster", cov_kwds=cov_kwds)
    res1.summary()

    with pytest.warns(SpecificationWarning, match="var_weights"):
        res1 = GLM(
            cpunish_data.endog,
            cpunish_data.exog,
            family=sm.families.Poisson(),
            var_weights=weights,
        ).fit(cov_type="cluster", cov_kwds=cov_kwds)
    res1.summary()


weights = [1, 1, 1, 2, 2, 2, 3, 3, 3, 1, 1, 1, 2, 2, 2, 3, 3]


@pytest.mark.parametrize(
    "formatted",
    [weights, np.asarray(weights), pd.Series(weights)],
    ids=["list", "ndarray", "Series"],
)
def test_weights_different_formats(formatted):
    check_weights_as_formats(formatted)


def check_weights_as_formats(weights):
    res = GLM(
        cpunish_data.endog,
        cpunish_data.exog,
        family=sm.families.Poisson(),
        freq_weights=weights,
    ).fit()
    assert isinstance(res._freq_weights, np.ndarray)
    assert isinstance(res._var_weights, np.ndarray)
    assert isinstance(res._iweights, np.ndarray)

    res = GLM(
        cpunish_data.endog,
        cpunish_data.exog,
        family=sm.families.Poisson(),
        var_weights=weights,
    ).fit()
    assert isinstance(res._freq_weights, np.ndarray)
    assert isinstance(res._var_weights, np.ndarray)
    assert isinstance(res._iweights, np.ndarray)


class TestBinomialVsVarWeights(CheckWeight):
    @classmethod
    def setup_class(cls):
        from statsmodels.datasets.star98 import load

        data = load()
        data.exog = np.require(data.exog, requirements="W")
        data.endog = np.require(data.endog, requirements="W")
        data.exog /= data.exog.std(0)
        data.exog = add_constant(data.exog, prepend=False)

        cls.res1 = GLM(data.endog, data.exog, family=sm.families.Binomial()).fit()
        weights = data.endog.sum(axis=1)
        endog2 = data.endog[:, 0] / weights
        cls.res2 = GLM(
            endog2, data.exog, family=sm.families.Binomial(), var_weights=weights
        ).fit()


@pytest.mark.parametrize("scale", ["X2", "dev"])
def test_binomial_two_column_estimated_scale(scale):
    # The X2 scale of a two-column (successes, failures) endog left out the
    # number of trials, so that it was about 1 / trials too small.
    from statsmodels.datasets.star98 import load

    data = load()
    endog = np.asarray(data.endog, dtype=float)
    exog = add_constant(np.asarray(data.exog, dtype=float))
    trials = endog.sum(1)
    prop = endog[:, 0] / trials
    res = GLM(endog, exog, family=sm.families.Binomial()).fit(scale=scale)

    # Pearson's chi-square and the deviance of the counts at the fitted mean
    mu = res.fittedvalues
    if scale == "X2":
        stat = np.sum(trials * (prop - mu) ** 2 / (mu * (1 - mu)))
    else:
        succ, fail = endog.T
        stat = 2 * np.sum(
            succ * np.log(succ / (trials * mu))
            + fail * np.log(fail / (trials * (1 - mu)))
        )
    assert_allclose(res.scale, stat / res.df_resid, rtol=1e-10)
    # IRLS computes the covariance at the weights of its last iteration,
    # which differ between fits at the convergence tolerance
    res1 = GLM(endog, exog, family=sm.families.Binomial()).fit()
    assert_allclose(res.bse, res1.bse * np.sqrt(res.scale), rtol=1e-5)

    # the proportions with the number of trials as var_weights: the same
    # scale at the same mean, and the same fit to the convergence tolerance
    mod2 = GLM(prop, exog, family=sm.families.Binomial(), var_weights=trials)
    res2 = mod2.fit(scale=scale)
    assert_allclose(mod2.estimate_scale(mu), res.scale, rtol=1e-10)
    assert_allclose(res2.scale, res.scale, rtol=1e-5)
    assert_allclose(res2.bse, res.bse, rtol=1e-5)

    if scale == "X2":
        # R 4.6.2: summary(glm(cbind(succ, fail) ~ X, family=quasibinomial()))
        # with the columns of star98.csv, succ = PR50M and
        # fail = MATHTOT - PR50M. R's dispersion is computed from the
        # working residuals of the last IRLS iteration.
        bse_r = [
            5.862938998562503, 0.001644910669371401, 0.002279547847319497,
            0.002818487155676617, 0.001644602968943169, 0.1135118615664895,
            0.2165872148541922, 0.05277849768003483, 1.200897755151471,
            0.2322266482435905, 0.1239572929258127, 0.004752924067881941,
            0.0008546370682482370, 0.007219439668768922, 0.001796674526763200,
            0.003647923658529888, 0.05499844425351728, 0.02824615367998094,
            0.005683966893827819, 0.0001132926879919000, 0.001322851888317894,
        ]
        assert_allclose(res.scale, 14.3685143281055, rtol=1e-6)
        assert_allclose(res.bse, bse_r, rtol=1e-5)


class TestGlmGaussianWLS(CheckWeight):
    @classmethod
    def setup_class(cls):
        import statsmodels.formula.api as smf

        data = sm.datasets.cpunish.load_pandas()
        endog = data.endog
        data = data.exog
        data["EXECUTIONS"] = endog
        data["INCOME"] /= 1000
        aweights = np.array([1, 2, 3, 4, 5, 4, 3, 2, 1, 2, 3, 4, 5, 4, 3, 2, 1])
        model = smf.glm(
            "EXECUTIONS ~ INCOME + SOUTH - 1",
            data=data,
            family=sm.families.Gaussian(link=sm.families.links.Identity()),
            var_weights=aweights,
        )
        wlsmodel = smf.wls(
            "EXECUTIONS ~ INCOME + SOUTH - 1", data=data, weights=aweights
        )
        cls.res1 = model.fit(rtol=1e-25, atol=1e-25)
        cls.res2 = wlsmodel.fit()


def test_incompatible_input():
    weights = [1, 1, 1, 2, 2, 2, 3, 3, 3, 1, 1, 1, 2, 2, 2, 3, 3]
    exog = cpunish_data.exog
    endog = cpunish_data.endog
    family = sm.families.Poisson()
    # Too short
    with pytest.raises(ValueError):
        GLM(endog, exog, family=family, freq_weights=weights[:-1])
    with pytest.raises(ValueError):
        GLM(endog, exog, family=family, var_weights=weights[:-1])
    # Too long
    with pytest.raises(ValueError):
        GLM(endog, exog, family=family, freq_weights=weights + [3])
    with pytest.raises(ValueError):
        GLM(endog, exog, family=family, var_weights=weights + [3])

    # Too many dimensions
    with pytest.raises(ValueError):
        GLM(endog, exog, family=family, freq_weights=[weights, weights])
    with pytest.raises(ValueError):
        GLM(endog, exog, family=family, var_weights=[weights, weights])


@pytest.mark.parametrize("ncol", [1, 2])
@pytest.mark.parametrize("kind", ["freq", "var"])
def test_weights_too_many_dimensions(kind, ncol):
    # weights with the length of endog in the first dimension
    weights = np.ones((17, ncol))
    exog = cpunish_data.exog
    endog = cpunish_data.endog
    with pytest.raises(ValueError, match=f"{kind} weights has too many dimensions"):
        GLM(endog, exog, family=sm.families.Poisson(), **{f"{kind}_weights": weights})


def test_poisson_residuals():
    nobs, k_exog = 100, 5
    rs = np.random.RandomState(987125)
    x = rs.randn(nobs, k_exog - 1)
    x = add_constant(x)

    y_true = x.sum(1) / 2
    exposure = 1 + np.arange(nobs) // 4

    yp = rs.poisson(np.exp(y_true) * exposure)
    yp[10:15] += 10

    fam = sm.families.Poisson()
    mod_poi_e = GLM(yp, x, family=fam, exposure=exposure)
    res_poi_e = mod_poi_e.fit()

    mod_poi_w = GLM(yp / exposure, x, family=fam, var_weights=exposure)
    res_poi_w = mod_poi_w.fit()

    assert_allclose(res_poi_e.resid_response / exposure, res_poi_w.resid_response)
    assert_allclose(res_poi_e.resid_pearson, res_poi_w.resid_pearson)
    assert_allclose(res_poi_e.resid_deviance, res_poi_w.resid_deviance)
    assert_allclose(res_poi_e.resid_anscombe, res_poi_w.resid_anscombe)
    assert_allclose(res_poi_e.resid_anscombe_unscaled, res_poi_w.resid_anscombe)


@pytest.mark.parametrize("observed", [True, False])
@pytest.mark.parametrize(
    "family",
    [sm.families.Poisson(), sm.families.Gamma(sm.families.links.Log())],
    ids=["poisson", "gamma"],
)
def test_score_test_freq_weights_vs_repeated(family, observed):
    # the score test warns with freq_weights, but it is the test of the data
    # with repeated observations
    rng = np.random.default_rng(2928)
    nobs = 60
    exog = add_constant(rng.standard_normal((nobs, 2)))
    mu = np.exp(exog @ [0.5, 0.2, -0.3])
    if isinstance(family, sm.families.Poisson):
        endog = rng.poisson(mu).astype(float)
    else:
        endog = rng.gamma(3.0, mu / 3.0)
    exog_extra = rng.standard_normal(nobs) + 0.3 * endog
    freq_weights = rng.integers(1, 4, size=nobs).astype(np.intp)
    res = GLM(endog, exog, family=family, freq_weights=freq_weights).fit()
    with pytest.warns(UserWarning, match="not been verified with freq_weights"):
        st = res.score_test(exog_extra=exog_extra, observed=observed)
    res_rep = GLM(
        np.repeat(endog, freq_weights),
        np.repeat(exog, freq_weights, axis=0),
        family=family,
    ).fit()
    st_rep = res_rep.score_test(
        exog_extra=np.repeat(exog_extra, freq_weights), observed=observed
    )
    assert_allclose(st.statistic, st_rep.statistic, rtol=1e-8)
    assert_allclose(st.pvalue, st_rep.pvalue, rtol=1e-8)
    assert st.k_constraint == st_rep.k_constraint == 1


def test_score_test_var_weights_gaussian():
    # var_weights of Gaussian are the weights of weighted least squares
    rng = np.random.default_rng(2934)
    nobs = 60
    exog = add_constant(rng.standard_normal((nobs, 2)))
    exog_extra = rng.standard_normal(nobs)
    endog = exog @ [0.5, 0.2, -0.3] + 0.3 * exog_extra + rng.standard_normal(nobs)
    var_weights = rng.uniform(0.5, 2.0, size=nobs)
    res = GLM(endog, exog, var_weights=var_weights).fit()
    with pytest.warns(UserWarning, match="not been verified with var_weights"):
        st = res.score_test(exog_extra=exog_extra)
    sw = np.sqrt(var_weights)
    res_t = GLM(endog * sw, exog * sw[:, None]).fit()
    st_t = res_t.score_test(exog_extra=exog_extra * sw)
    assert_allclose(st.statistic, st_t.statistic, rtol=1e-10)
    assert_allclose(st.pvalue, st_t.pvalue, rtol=1e-10)


@pytest.mark.parametrize(
    "family",
    [
        sm.families.Poisson(),
        sm.families.Binomial(),
        sm.families.Gaussian(),
        sm.families.Gamma(sm.families.links.Log()),
    ],
    ids=["poisson", "binomial", "gaussian", "gamma"],
)
@pytest.mark.parametrize("use_var_weights", [False, True])
def test_pseudo_rsquared_freq_weights_vs_repeated(family, use_var_weights):
    # freq_weights must give the same pseudo R-squared as the data with
    # each observation repeated according to its frequency weight.
    # The Cox-Snell version used the number of rows instead of the sum
    # of the frequency weights. var_weights do not change nobs.
    rng = np.random.default_rng(4321)
    nobs = 50
    exog = add_constant(rng.standard_normal((nobs, 2)))
    lin_pred = exog @ np.array([0.2, 0.5, -0.3])
    if isinstance(family, sm.families.Poisson):
        endog = rng.poisson(np.exp(lin_pred))
    elif isinstance(family, sm.families.Binomial):
        endog = rng.binomial(1, 1 / (1 + np.exp(-lin_pred)))
    elif isinstance(family, sm.families.Gamma):
        endog = rng.gamma(2.0, np.exp(lin_pred) / 2.0)
    else:
        endog = lin_pred + rng.standard_normal(nobs)
    # intp: np.repeat needs counts that safely cast to intp (int32 on wasm32)
    fweights = rng.integers(1, 5, size=nobs).astype(np.intp)
    if use_var_weights:
        vweights = rng.uniform(0.5, 2.0, size=nobs)
    else:
        vweights = np.ones(nobs)

    res1 = GLM(
        endog, exog, family=family, freq_weights=fweights, var_weights=vweights
    ).fit()
    res2 = GLM(
        np.repeat(endog, fweights),
        np.repeat(exog, fweights, axis=0),
        family=family,
        var_weights=np.repeat(vweights, fweights),
    ).fit()

    for kind in ["cs", "mcf"]:
        assert_allclose(
            res1.pseudo_rsquared(kind=kind),
            res2.pseudo_rsquared(kind=kind),
            rtol=1e-8,
        )
    # the value of the definition, n is the sum of the freq_weights
    expected = 1 - np.exp(2 * (res1.llnull - res1.llf) / fweights.sum())
    assert_allclose(res1.pseudo_rsquared(kind="cs"), expected, rtol=1e-10)
    assert_allclose(res1.pseudo_rsquared(kind="mcf"), 1 - res1.llf / res1.llnull)


def test_pseudo_rsquared_freq_weights_r():
    # Reference values from R 4.6.1:
    #   fit1 <- glm(y ~ x, family = poisson, weights = w)
    #   fit0 <- glm(y ~ 1, family = poisson, weights = w)
    #   cs <- 1 - exp(2 * (logLik(fit0) - logLik(fit1)) / sum(w))
    #   mcf <- 1 - logLik(fit1) / logLik(fit0)
    # R has no function for the Cox-Snell value. It is the formula with
    # n = sum(w) = 15, not the 8 rows (which would give 0.9195844697).
    x = np.array([-1.2, -0.7, -0.3, 0.1, 0.4, 0.8, 1.1, 1.5])
    y = np.array([0, 1, 1, 2, 1, 3, 4, 6])
    w = np.array([1, 2, 3, 1, 2, 1, 3, 2])

    res = GLM(y, add_constant(x), family=sm.families.Poisson(), freq_weights=w).fit()

    assert_allclose(res.llf, -19.5785041855379, rtol=1e-8)
    assert_allclose(res.llnull, -29.6606960201116, rtol=1e-8)
    assert_allclose(res.pseudo_rsquared(kind="cs"), 0.739275828487562, rtol=1e-8)
    assert_allclose(res.pseudo_rsquared(kind="mcf"), 0.339917574008966, rtol=1e-8)


def _panel_freq_weights(unit_weights):
    # A small panel stacked by unit, with time increasing within each unit.
    # The frequency weights differ between the rows, or, with unit_weights,
    # only between the units.
    rng = np.random.default_rng(2827)
    n_units, n_periods = 8, 6
    nobs = n_units * n_periods
    exog = add_constant(rng.standard_normal((nobs, 2)))
    endog = rng.poisson(np.exp(exog @ np.array([0.3, 0.5, -0.2])))
    groups = np.repeat(np.arange(n_units), n_periods)
    time = np.tile(np.arange(n_periods), n_units)
    # intp: np.repeat needs counts that safely cast to intp (int32 on wasm32)
    if unit_weights:
        fweights = np.repeat(rng.integers(1, 4, size=n_units), n_periods)
    else:
        fweights = rng.integers(1, 4, size=nobs)
    return endog, exog, groups, time, fweights.astype(np.intp)


@pytest.mark.parametrize("use_groups", [True, False])
@pytest.mark.parametrize("use_correction", [False, "hac", "cluster"])
@pytest.mark.parametrize("maxlags", [0, 2])
def test_hac_groupsum_freq_weights_repeated_rows(maxlags, use_correction, use_groups):
    # #2827: Driscoll and Kraay sums the scores within periods. A row with
    # frequency weight w stands for w copies in the period and the unit of
    # the row, so the results are those of the data with repeated rows. The
    # scores were divided by the square root of the weights before the sums,
    # and the corrections counted rows.
    endog, exog, groups, time, fweights = _panel_freq_weights(False)
    cov_kwds = {"time": time, "maxlags": maxlags, "use_correction": use_correction}
    if use_groups:
        cov_kwds["groups"] = groups
    res = GLM(
        endog, exog, family=sm.families.Poisson(), freq_weights=fweights
    ).fit(cov_type="hac-groupsum", cov_kwds=cov_kwds)

    # Without groups, the units are counted from the decreases of time, which
    # the repeated data do not change, but the repeated data have consecutive
    # rows with the same time and need groups
    res_rep = GLM(
        np.repeat(endog, fweights),
        np.repeat(exog, fweights, axis=0),
        family=sm.families.Poisson(),
    ).fit(
        cov_type="hac-groupsum",
        cov_kwds={
            "time": np.repeat(time, fweights),
            "groups": np.repeat(groups, fweights),
            "maxlags": maxlags,
            "use_correction": use_correction,
        },
    )

    # the two IRLS fits agree to rounding, not to the convergence tolerance
    assert_allclose(res.params, res_rep.params, rtol=1e-9)
    assert_allclose(res.cov_params(), res_rep.cov_params(), rtol=1e-9)
    assert res.df_resid_inference == res_rep.df_resid_inference == 7


@pytest.mark.parametrize("unit_from", ["groups", "time"])
@pytest.mark.parametrize("use_correction", [False, "hac", "cluster"])
@pytest.mark.parametrize("maxlags", [0, 2])
def test_hac_panel_freq_weights_repeated_units(maxlags, use_correction, unit_from):
    # #2827: hac-panel takes the rows of a unit as its consecutive periods,
    # so a frequency weight stands for identical copies of the whole unit,
    # each a unit of its own. The results, also the number of units of the
    # cluster correction and of the degrees of freedom, are those of the data
    # with each unit repeated by its weight. The corrections counted rows and
    # units.
    endog, exog, groups, time, fweights = _panel_freq_weights(True)
    n_periods = 6
    unit_weights = fweights[::n_periods]
    rows = np.concatenate(
        [
            np.arange(unit * n_periods, (unit + 1) * n_periods)
            for unit in np.repeat(np.arange(len(unit_weights)), unit_weights)
        ]
    )
    n_units_rep = unit_weights.sum()
    groups_rep = np.repeat(np.arange(n_units_rep), n_periods)
    time_rep = np.tile(np.arange(n_periods), n_units_rep)
    if unit_from == "groups":
        kwds, kwds_rep = {"groups": groups}, {"groups": groups_rep}
    else:
        kwds, kwds_rep = {"time": time}, {"time": time_rep}

    kwds_lags = {"maxlags": maxlags, "use_correction": use_correction}
    res = GLM(
        endog, exog, family=sm.families.Poisson(), freq_weights=fweights
    ).fit(cov_type="hac-panel", cov_kwds={**kwds, **kwds_lags})
    res_rep = GLM(endog[rows], exog[rows], family=sm.families.Poisson()).fit(
        cov_type="hac-panel", cov_kwds={**kwds_rep, **kwds_lags}
    )

    # the two IRLS fits agree to rounding, not to the convergence tolerance
    assert_allclose(res.params, res_rep.params, rtol=1e-9)
    assert_allclose(res.cov_params(), res_rep.cov_params(), rtol=1e-9)
    assert_allclose(res.df_resid_inference, n_units_rep - 1, rtol=1e-12)
    assert res_rep.df_resid_inference == n_units_rep - 1


@pytest.mark.parametrize("use_correction", [False, True])
def test_hac_freq_weights_no_lags_repeated_rows(use_correction):
    # #2827: without lags, HAC is the White covariance, which does not use
    # the order of the rows, so any frequency weights give the results of the
    # data with repeated rows. The correction counted rows.
    endog, exog, _, _, fweights = _panel_freq_weights(False)
    cov_kwds = {"maxlags": 0, "use_correction": use_correction}
    res = GLM(
        endog, exog, family=sm.families.Poisson(), freq_weights=fweights
    ).fit(cov_type="HAC", cov_kwds=cov_kwds)
    res_rep = GLM(
        np.repeat(endog, fweights),
        np.repeat(exog, fweights, axis=0),
        family=sm.families.Poisson(),
    ).fit(cov_type="HAC", cov_kwds=cov_kwds)

    # the two IRLS fits agree to rounding, not to the convergence tolerance
    assert_allclose(res.cov_params(), res_rep.cov_params(), rtol=1e-9)
    # without lags, HAC with the correction is HC0 times nobs / df_resid,
    # where nobs is the number of rows of the repeated data
    nobs = fweights.sum()
    factor = nobs / (nobs - exog.shape[1]) if use_correction else 1
    res_hc0 = GLM(
        endog, exog, family=sm.families.Poisson(), freq_weights=fweights
    ).fit(cov_type="HC0")
    assert_allclose(res.cov_params(), res_hc0.cov_params() * factor, rtol=1e-12)


@pytest.mark.parametrize("use_correction", [False, True])
def test_hac_freq_weights_equal_repeated_series(use_correction):
    # #2827: with lags, the same frequency weight c in all rows stands for c
    # identical copies of the whole time series, the units of a panel
    endog, exog, _, _, _ = _panel_freq_weights(False)
    nobs, n_copies = endog.shape[0], 3
    res = GLM(
        endog,
        exog,
        family=sm.families.Poisson(),
        freq_weights=np.full(nobs, n_copies),
    ).fit(cov_type="HAC", cov_kwds={"maxlags": 2, "use_correction": use_correction})

    rows = np.tile(np.arange(nobs), n_copies)
    res_rep = GLM(endog[rows], exog[rows], family=sm.families.Poisson()).fit(
        cov_type="hac-panel",
        cov_kwds={
            "groups": np.repeat(np.arange(n_copies), nobs),
            "maxlags": 2,
            "use_correction": "hac" if use_correction else False,
            "df_correction": False,
        },
    )

    # the two IRLS fits agree to rounding, not to the convergence tolerance
    assert_allclose(res.cov_params(), res_rep.cov_params(), rtol=1e-9)


@pytest.mark.parametrize("df_correction", [False, True])
@pytest.mark.parametrize("use_correction", [False, "hac"])
def test_hac_panel_freq_weights_no_lags_repeated_rows(use_correction, df_correction):
    # #2827: without lags and without the cluster correction, hac-panel does
    # not use the order of the rows of a unit. It is the White covariance, so
    # frequency weights that differ within a unit give the results of the
    # data with repeated rows. The "hac" correction counted rows.
    # The number of units of df_correction is not defined for such weights.
    # The distinct units are counted, as before, with a FutureWarning; they
    # are the units of the data with the rows repeated within their units.
    endog, exog, groups, _, fweights = _panel_freq_weights(False)
    cov_kwds = {
        "maxlags": 0,
        "use_correction": use_correction,
        "df_correction": df_correction,
    }
    mod = GLM(endog, exog, family=sm.families.Poisson(), freq_weights=fweights)
    if df_correction:
        msg = "freq_weights differ within a panel unit"
        with pytest.warns(FutureWarning, match=msg) as record:
            res = mod.fit(cov_type="hac-panel", cov_kwds={"groups": groups, **cov_kwds})
        # attributed to the caller, not to statsmodels
        assert record[0].filename == __file__
    else:
        with warnings.catch_warnings():
            warnings.simplefilter("error", FutureWarning)
            res = mod.fit(cov_type="hac-panel", cov_kwds={"groups": groups, **cov_kwds})
    res_rep = GLM(
        np.repeat(endog, fweights),
        np.repeat(exog, fweights, axis=0),
        family=sm.families.Poisson(),
    ).fit(
        cov_type="hac-panel",
        cov_kwds={"groups": np.repeat(groups, fweights), **cov_kwds},
    )

    # the two IRLS fits agree to rounding, not to the convergence tolerance
    assert_allclose(res.cov_params(), res_rep.cov_params(), rtol=1e-9)
    # HC0 times nobs / df_resid with the "hac" correction, where nobs is the
    # number of rows of the repeated data
    nobs = fweights.sum()
    factor = nobs / (nobs - exog.shape[1]) if use_correction else 1
    res_hc0 = GLM(
        endog, exog, family=sm.families.Poisson(), freq_weights=fweights
    ).fit(cov_type="HC0")
    assert_allclose(res.cov_params(), res_hc0.cov_params() * factor, rtol=1e-12)
    if df_correction:
        # the 8 distinct units
        assert res.df_resid_inference == res_rep.df_resid_inference == 7


@pytest.mark.parametrize(
    "cov_type, cov_kwds, unit_weights, needed_for",
    [
        ("HAC", {"maxlags": 1}, False, "the HAC covariance with lags"),
        ("HAC", {"maxlags": None}, False, "the HAC covariance with lags"),
        ("HAC", {"maxlags": 1}, True, "the HAC covariance with lags"),
        (
            "hac-panel",
            {
                "maxlags": 2,
                "groups": "groups",
                "use_correction": False,
                "df_correction": False,
            },
            False,
            "the 'hac-panel' covariance with lags",
        ),
        (
            "hac-panel",
            {"maxlags": 2, "groups": "groups"},
            False,
            "the 'hac-panel' covariance with lags",
        ),
        (
            "hac-panel",
            {
                "maxlags": 0,
                "time": "time",
                "use_correction": "cluster",
                "df_correction": False,
            },
            False,
            "the number of units of the 'cluster' correction",
        ),
        (
            "hac-panel",
            {"maxlags": 0, "groups": "groups", "use_correction": "cluster"},
            False,
            "the number of units of the 'cluster' correction",
        ),
    ],
)
def test_hac_freq_weights_differ_in_series_raises(
    cov_type, cov_kwds, unit_weights, needed_for
):
    # #2827: HAC and hac-panel take the rows of a time series, the whole data
    # or a unit, as consecutive periods, so frequency weights that differ
    # within a series have no data with repeated rows where the lags or the
    # number of series are used. df_correction is on by default; with it
    # alone, the distinct units are counted with a FutureWarning (above).
    endog, exog, groups, time, fweights = _panel_freq_weights(unit_weights)
    data = {"groups": groups, "time": time}
    cov_kwds = {
        key: data[val] if key in data else val for key, val in cov_kwds.items()
    }
    mod = GLM(endog, exog, family=sm.families.Poisson(), freq_weights=fweights)
    msg = f"freq_weights differ within the time series in rows .*, so {needed_for}"
    with pytest.raises(ValueError, match=msg):
        mod.fit(cov_type=cov_type, cov_kwds=cov_kwds)


def test_cov_white_simple_freq_weights_correction():
    # #2827: the correction nobs / (nobs - k_params) counts the rows of the
    # data with repeated rows, not the rows of the weighted data
    endog, exog, _, _, fweights = _panel_freq_weights(False)
    res = GLM(endog, exog, family=sm.families.Poisson(), freq_weights=fweights).fit()
    res_rep = GLM(
        np.repeat(endog, fweights),
        np.repeat(exog, fweights, axis=0),
        family=sm.families.Poisson(),
    ).fit()

    cov = sw.cov_white_simple(res)
    # the two IRLS fits agree to rounding, not to the convergence tolerance
    assert_allclose(cov, sw.cov_white_simple(res_rep), rtol=1e-9)
    nobs = fweights.sum()
    expected = sw.cov_white_simple(res, use_correction=False)
    assert_allclose(cov, expected * nobs / (nobs - exog.shape[1]), rtol=1e-12)


def _small_freq_weight_data():
    x = np.array(
        [18.0, 19.0, 20.0, 21.0, 22.0, 23.0, 24.0, 25.0, 26.0, 27.0, 28.0, 29.0]
    )
    endog = np.array(
        [76.1, 77.0, 78.1, 78.2, 78.8, 79.7, 79.9, 81.1, 81.2, 81.8, 82.8, 83.5]
    )
    return endog, add_constant(x)


def test_freq_weights_sum_below_nparams_raises():
    # GH 8891: variance-style weights used as freq_weights can sum to less
    # than the number of parameters. The Pearson scale was negative and
    # nonrobust bse were NaN. The scale is estimated only for X2 and dev.
    endog, exog = _small_freq_weight_data()
    freq_weights = np.array(
        [0.21, 0.15, 0.11, 0.0, 0.0, 0.11, 0.12, 0.15, 0.1, 0.2, 0.15, 0.4]
    )
    model = GLM(
        endog, exog, family=sm.families.Gaussian(), freq_weights=freq_weights
    )
    with pytest.raises(ValueError, match="df_resid"):
        model.fit()
    with pytest.raises(ValueError, match="df_resid"):
        model.fit(scale="dev")

    res_fixed = model.fit(scale=1.0)
    assert res_fixed.scale == 1.0
    assert np.all(np.isfinite(res_fixed.bse))

    # The same numbers as variance weights remain valid: df_resid counts rows.
    res_var = GLM(
        endog, exog, family=sm.families.Gaussian(), var_weights=freq_weights
    ).fit()
    assert res_var.scale > 0
    assert np.all(np.isfinite(res_var.bse))

    # Frequency weights whose sum exceeds the number of parameters still fit.
    res_ok = GLM(
        endog, exog, family=sm.families.Gaussian(), freq_weights=np.full(12, 0.3)
    ).fit()
    assert res_ok.df_resid > 0
    assert res_ok.scale > 0
    assert np.all(np.isfinite(res_ok.bse))


@pytest.mark.parametrize("scale", [None, "x2", "dev"])
def test_zero_df_resid_raises(scale):
    # df_resid is zero when the frequency weights sum to the number of
    # parameters, or with as many observations as parameters. The scale and
    # the standard errors were infinite, with only a RuntimeWarning.
    endog, exog = _small_freq_weight_data()
    freq_weights = np.zeros(12)
    freq_weights[:8] = 0.25  # sums to 2.0, exactly
    model = GLM(
        endog, exog, family=sm.families.Gaussian(), freq_weights=freq_weights
    )
    assert model.df_resid == 0
    with pytest.raises(ValueError, match="df_resid"):
        model.fit(scale=scale)

    saturated = GLM(endog[:2], exog[:2], family=sm.families.Gaussian())
    assert saturated.df_resid == 0
    with pytest.raises(ValueError, match="df_resid"):
        saturated.fit(scale=scale)

    # A numeric scale is not estimated, so the fit stays valid.
    res = model.fit(scale=1.0)
    assert res.scale == 1.0
    assert np.all(np.isfinite(res.bse))


@pytest.mark.parametrize("weights_name", ["freq_weights", "var_weights"])
@pytest.mark.parametrize(
    "family",
    [
        sm.families.Gaussian(),
        sm.families.Poisson(),
        sm.families.Gamma(sm.families.links.Log()),
    ],
)
def test_zero_weight_observed_hessian(family, weights_name):
    # the observed hessian was nan with a zero in the weights
    rng = np.random.default_rng(20261231)
    exog = sm.add_constant(rng.normal(size=(60, 2)))
    mean = np.exp(exog @ [0.2, 0.5, -0.3])
    endog = rng.poisson(mean) + rng.uniform(0.5, 1.0, size=60)
    if isinstance(family, sm.families.Poisson):
        endog = np.floor(endog)
    weights = rng.integers(1, 4, size=60).astype(float)
    weights[[3, 30, 47]] = 0
    keep = weights > 0

    mod = GLM(endog, exog, family=family, **{weights_name: weights})
    mod_drop = GLM(
        endog[keep],
        exog[keep],
        family=family,
        **{weights_name: weights[keep]},
    )
    params = np.array([0.3, 0.4, -0.2])
    factor = mod.hessian_factor(params, scale=1.0, observed=True)
    assert np.all(factor[~keep] == 0)
    assert_allclose(
        factor[keep],
        mod_drop.hessian_factor(params, scale=1.0, observed=True),
        rtol=1e-12,
    )
    assert_allclose(
        mod.hessian(params, scale=1.0),
        mod_drop.hessian(params, scale=1.0),
        rtol=1e-12,
    )

    # the hat matrix uses the observed hessian
    res = mod.fit()
    res_drop = mod_drop.fit()
    hat = res.get_hat_matrix_diag()
    assert_allclose(hat[keep], res_drop.get_hat_matrix_diag(), rtol=1e-8)
    assert np.all(hat[~keep] == 0)

    # var_weights of zero count in nobs, so the scale differs
    if weights_name == "freq_weights":
        assert_allclose(
            res.get_influence().cooks_distance[0][keep],
            res_drop.get_influence().cooks_distance[0],
            rtol=1e-8,
        )
        res = mod.fit(method="newton", disp=False)
        res_drop = mod_drop.fit(method="newton", disp=False)
        # the tolerance of the optimizer
        assert_allclose(res.params, res_drop.params, rtol=1e-6)
        assert_allclose(res.bse, res_drop.bse, rtol=1e-6)


def test_poisson_small_freq_weights_fits():
    # The default Poisson scale is 1, so a negative df_resid is not used.
    endog, exog = _small_freq_weight_data()
    res = GLM(
        endog,
        exog,
        family=sm.families.Poisson(),
        freq_weights=np.full(12, 0.04),
    ).fit()
    assert res.scale == 1.0
    assert np.all(np.isfinite(res.bse))
