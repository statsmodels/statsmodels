"""
Created on Fri May 30 16:22:29 2014

Author: Josef Perktold
License: BSD-3

"""

from io import StringIO
import re

import numpy as np
from numpy.testing import assert_allclose, assert_equal
import pandas as pd
import pytest

from statsmodels import datasets
from statsmodels._options import option_context
from statsmodels.base._constraints import fit_constrained
from statsmodels.discrete.discrete_model import Logit, Poisson, Probit
from statsmodels.formula._manager import FormulaManager
from statsmodels.genmod import families
from statsmodels.genmod.generalized_linear_model import GLM
from statsmodels.tools.tools import add_constant

from .results import (
    results_glm_logit_constrained as reslogit,
    results_poisson_constrained as results,
)
from .results.results_r import load_results_r

spector_data = datasets.spector.load()
spector_data.endog = np.asarray(spector_data.endog)
spector_data.exog = np.asarray(spector_data.exog)
spector_data.exog = add_constant(spector_data.exog, prepend=False)

ss = """\
agecat	smokes	deaths	pyears
1	1	32	52407
2	1	104	43248
3	1	206	28612
4	1	186	12663
5	1	102	5317
1	0	2	18790
2	0	12	10673
3	0	28	5710
4	0	28	2585
5	0	31	1462"""

data = pd.read_csv(StringIO(ss), delimiter="\t")
data = data.astype(int)
data["logpyears"] = np.log(data["pyears"])


class CheckPoissonConstrainedMixin:

    def test_basic(self):
        res1 = self.res1
        res2 = self.res2
        assert_allclose(res1[0], res2.params[self.idx], rtol=1e-6)
        # see below Stata has nan, we have zero
        bse1 = np.sqrt(np.diag(res1[1]))
        mask = (bse1 == 0) & np.isnan(res2.bse[self.idx])
        assert_allclose(bse1[~mask], res2.bse[self.idx][~mask], rtol=1e-6)

    def test_basic_method(self):
        res1 = (
            self.res1m
            if not hasattr(self.res1m, "_results")
            else self.res1m._results
        )
        res2 = self.res2
        assert_allclose(res1.params, res2.params[self.idx], rtol=1e-6)

        # when a parameter is fixed, the Stata has bse=nan, we have bse=0
        mask = (res1.bse == 0) & np.isnan(res2.bse[self.idx])
        assert_allclose(res1.bse[~mask], res2.bse[self.idx][~mask], rtol=1e-6)

        tvalues = res2.params_table[self.idx, 2]
        # when a parameter is fixed, the Stata has tvalue=nan,
        #  we have tvalue=inf
        mask = np.isinf(res1.tvalues) & np.isnan(tvalues)
        assert_allclose(res1.tvalues[~mask], tvalues[~mask], rtol=1e-6)
        pvalues = res2.params_table[self.idx, 3]
        # note most pvalues are very small
        # examples so far agree at 8 or more decimal, but rtol is stricter
        # see above
        mask = (res1.pvalues == 0) & np.isnan(pvalues)
        assert_allclose(res1.pvalues[~mask], pvalues[~mask], rtol=5e-5)

        ci_low = res2.params_table[self.idx, 4]
        ci_upp = res2.params_table[self.idx, 5]
        ci = np.column_stack((ci_low, ci_upp))
        # note most pvalues are very small
        # examples so far agree at 8 or more decimal, but rtol is stricter
        # see above: nan versus value
        assert_allclose(
            res1.conf_int()[~np.isnan(ci)], ci[~np.isnan(ci)], rtol=5e-5
        )

        # other
        assert_allclose(res1.llf, res2.ll, rtol=1e-6)
        assert_equal(res1.df_model, res2.df_m)
        # Stata does not have df_resid
        df_r = res2.N - res2.df_m - 1
        assert_equal(res1.df_resid, df_r)

    def test_other(self):
        # some results may not be valid or available for all models
        res1 = self.res1m
        res2 = self.res2

        if hasattr(res2, "ll_0"):
            assert_allclose(res1.llnull, res2.ll_0, rtol=1e-6)


class TestPoissonConstrained1a(CheckPoissonConstrainedMixin):

    @classmethod
    def setup_class(cls):

        cls.res2 = results.results_noexposure_constraint
        # 2 is dropped baseline for categorical
        cls.idx = [7, 3, 4, 5, 6, 0, 1]

        # example without offset
        formula = "deaths ~ logpyears + smokes + C(agecat)"
        mod = Poisson.from_formula(formula, data=data)
        # get start_params, example fails to converge on one CI run
        k_vars = len(mod.exog_names)
        start_params = np.zeros(k_vars)
        start_params[0] = np.log(mod.endog.mean())
        # if we need it, this is desired params
        #  p = np.array([-3.93478643,  1.37276214,  2.33077032,  2.71338891,
        #                2.71338891, 0.57966535,  0.97254074])

        constr = "C(agecat)[T.4] = C(agecat)[T.5]"
        mgr = FormulaManager()
        lc = mgr.get_linear_constraints(constr, mod.exog_names)

        cls.res1 = fit_constrained(
            mod,
            lc.constraint_matrix,
            lc.constraint_values,
            start_params=start_params,
            fit_kwds={"method": "bfgs", "disp": 0},
        )
        # TODO: Newton fails

        # test method of Poisson, not monkey patched
        cls.res1m = mod.fit_constrained(
            constr, start_params=start_params, method="bfgs", disp=0
        )

    @pytest.mark.smoke
    def test_summary(self):
        # trailing text in summary, assumes it's the first extra string
        # NOTE: see comment about convergence in llnull for self.res1m
        summ = self.res1m.summary()
        assert ("linear equality constraints" in summ.extra_txt)

    @pytest.mark.smoke
    def test_summary2(self):
        # trailing text in summary, assumes it's the first extra string
        # NOTE: see comment about convergence in llnull for self.res1m
        summ = self.res1m.summary2()
        assert ("linear equality constraints" in summ.extra_txt[0])


class TestPoissonConstrained1b(CheckPoissonConstrainedMixin):

    @classmethod
    def setup_class(cls):

        cls.res2 = results.results_exposure_constraint
        cls.idx = [6, 2, 3, 4, 5, 0]  # 2 is dropped baseline for categorical

        # example without offset
        formula = "deaths ~ smokes + C(agecat)"
        mod = Poisson.from_formula(formula, data=data, exposure=data["pyears"].values)
        constr = "C(agecat)[T.4] = C(agecat)[T.5]"
        mgr = FormulaManager()
        lc = mgr.get_linear_constraints(constr, mod.exog_names)
        cls.res1 = fit_constrained(
            mod,
            lc.constraint_matrix,
            lc.constraint_values,
            fit_kwds={"method": "newton", "disp": 0},
        )
        cls.constraints = lc
        # TODO: bfgs fails
        # test method of Poisson, not monkey patched
        cls.res1m = mod.fit_constrained(constr, method="newton", disp=0)


class TestPoissonConstrained1c(CheckPoissonConstrainedMixin):

    @classmethod
    def setup_class(cls):

        cls.res2 = results.results_exposure_constraint
        cls.idx = [6, 2, 3, 4, 5, 0]  # 2 is dropped baseline for categorical

        # example without offset
        formula = "deaths ~ smokes + C(agecat)"
        mod = Poisson.from_formula(
            formula, data=data, offset=np.log(data["pyears"].values)
        )
        constr = "C(agecat)[T.4] = C(agecat)[T.5]"
        mgr = FormulaManager()
        lc = mgr.get_linear_constraints(constr, mod.exog_names)
        cls.res1 = fit_constrained(
            mod,
            lc.constraint_matrix,
            lc.constraint_values,
            fit_kwds={"method": "newton", "disp": 0},
        )
        cls.constraints = lc
        # TODO: bfgs fails

        # test method of Poisson, not monkey patched
        cls.res1m = mod.fit_constrained(constr, method="newton", disp=0)


@pytest.mark.parametrize("cov_type", ["nonrobust", "HC0", "cluster"])
def test_poisson_fit_constrained_cov_type(cov_type):
    # The constraint x1 = x2 is the same as a model with the sum of x1 and
    # x2 as one regressor. The covariance of the parameters is the covariance
    # of the restricted model, mapped to the original parameters.
    rng = np.random.default_rng(20261212)
    nobs = 200
    x = rng.normal(size=(nobs, 3))
    exog = add_constant(x)
    exposure = rng.uniform(1, 2, size=nobs)
    mu = exposure * np.exp(0.2 + 0.3 * x[:, 0] + 0.3 * x[:, 1] - 0.2 * x[:, 2])
    endog = rng.poisson(mu)
    kwds = {}
    if cov_type == "cluster":
        kwds["cov_kwds"] = {"groups": np.repeat(np.arange(40), 5)}

    mod = Poisson(endog, exog, exposure=exposure)
    res = mod.fit_constrained("x1 = x2", cov_type=cov_type, disp=0, **kwds)

    exog_r = np.column_stack((exog[:, 0], exog[:, 1] + exog[:, 2], exog[:, 3]))
    mod_r = Poisson(endog, exog_r, exposure=exposure)
    res_r = mod_r.fit(cov_type=cov_type, disp=0, **kwds)
    # parameters of the model = transformation of those of the restricted model
    transf = np.array([[1, 0, 0], [0, 1, 0], [0, 1, 0], [0, 0, 1]])
    assert_allclose(res.params, transf @ res_r.params, rtol=1e-6)
    assert_allclose(
        res.cov_params(), transf @ res_r.cov_params() @ transf.T, rtol=1e-5, atol=1e-12
    )
    assert_allclose(res.llf, res_r.llf, rtol=1e-10)
    # the covariance type changes the standard errors
    res_nr = mod.fit_constrained("x1 = x2", disp=0)
    if cov_type == "nonrobust":
        assert_allclose(res.bse, res_nr.bse, rtol=1e-12)
    else:
        assert np.abs(res.bse / res_nr.bse - 1).max() > 0.01


class TestPoissonNoConstrained(CheckPoissonConstrainedMixin):

    @classmethod
    def setup_class(cls):

        cls.res2 = results.results_exposure_noconstraint
        cls.idx = [6, 2, 3, 4, 5, 0]  # 1 is dropped baseline for categorical

        # example without offset
        formula = "deaths ~ smokes + C(agecat)"
        mod = Poisson.from_formula(
            formula, data=data, offset=np.log(data["pyears"].values)
        )
        res1 = mod.fit(disp=0)._results
        # res1 is duplicate check, so we can follow the same pattern
        cls.res1 = (res1.params, res1.cov_params())
        cls.res1m = res1


class TestPoissonConstrained2a(CheckPoissonConstrainedMixin):

    @classmethod
    def setup_class(cls):

        cls.res2 = results.results_noexposure_constraint2
        # 2 is dropped baseline for categorical
        cls.idx = [7, 3, 4, 5, 6, 0, 1]

        # example without offset
        formula = "deaths ~ logpyears + smokes + C(agecat)"
        mod = Poisson.from_formula(formula, data=data)

        # get start_params, example fails to converge on one CI run
        k_vars = len(mod.exog_names)
        start_params = np.zeros(k_vars)
        start_params[0] = np.log(mod.endog.mean())
        # if we need it, this is desired params
        #  p = np.array([-9.43762015,  1.52762442,  2.74155711,  3.58730007,
        #                4.08730007,  1.15987869,  0.12111539])

        constr = "C(agecat)[T.5] - C(agecat)[T.4] = 0.5"
        mgr = FormulaManager()
        lc = mgr.get_linear_constraints(constr, mod.exog_names)
        cls.res1 = fit_constrained(
            mod,
            lc.constraint_matrix,
            lc.constraint_values,
            start_params=start_params,
            fit_kwds={"method": "bfgs", "disp": 0},
        )
        # TODO: Newton fails

        # test method of Poisson, not monkey patched
        cls.res1m = mod.fit_constrained(
            constr, start_params=start_params, method="bfgs", disp=0
        )


class TestPoissonConstrained2b(CheckPoissonConstrainedMixin):

    @classmethod
    def setup_class(cls):

        cls.res2 = results.results_exposure_constraint2
        cls.idx = [6, 2, 3, 4, 5, 0]  # 2 is dropped baseline for categorical

        # example without offset
        formula = "deaths ~ smokes + C(agecat)"
        mod = Poisson.from_formula(formula, data=data, exposure=data["pyears"].values)
        constr = "C(agecat)[T.5] - C(agecat)[T.4] = 0.5"
        mgr = FormulaManager()
        lc = mgr.get_linear_constraints(constr, mod.exog_names)
        cls.res1 = fit_constrained(
            mod,
            lc.constraint_matrix,
            lc.constraint_values,
            fit_kwds={"method": "newton", "disp": 0},
        )
        cls.constraints = lc
        # TODO: bfgs fails to converge. overflow somewhere?

        # test method of Poisson, not monkey patched
        cls.res1m = mod.fit_constrained(
            constr, method="bfgs", disp=0, start_params=cls.res1[0]
        )


class TestPoissonConstrained2c(CheckPoissonConstrainedMixin):

    @classmethod
    def setup_class(cls):

        cls.res2 = results.results_exposure_constraint2
        cls.idx = [6, 2, 3, 4, 5, 0]  # 2 is dropped baseline for categorical

        # example without offset
        formula = "deaths ~ smokes + C(agecat)"
        mod = Poisson.from_formula(
            formula, data=data, offset=np.log(data["pyears"].values)
        )

        constr = "C(agecat)[T.5] - C(agecat)[T.4] = 0.5"
        mgr = FormulaManager()
        lc = mgr.get_linear_constraints(constr, mod.exog_names)
        cls.res1 = fit_constrained(
            mod,
            lc.constraint_matrix,
            lc.constraint_values,
            fit_kwds={"method": "newton", "disp": 0},
        )
        cls.constraints = lc
        # TODO: bfgs fails

        # test method of Poisson, not monkey patched
        cls.res1m = mod.fit_constrained(
            constr, method="bfgs", disp=0, start_params=cls.res1[0]
        )


@pytest.mark.parametrize("cov_type", ["nonrobust", "HC0", "cluster"])
def test_poisson_fit_constrained_cov_type_attributes(cov_type):
    # The results of fit_constrained have the cov_type of the fit, the
    # summary and cov_kwds were those of a nonrobust covariance
    rng = np.random.default_rng(20261212)
    nobs = 100
    x = rng.normal(size=(nobs, 2))
    exog = add_constant(x)
    endog = rng.poisson(np.exp(0.2 + 0.3 * x[:, 0] + 0.3 * x[:, 1]))
    groups = np.repeat(np.arange(20), 5)
    kwds = {}
    if cov_type == "cluster":
        kwds["cov_kwds"] = {"groups": groups}

    mod = Poisson(endog, exog)
    res = mod.fit_constrained("x1 = x2", cov_type=cov_type, disp=0, **kwds)
    res_r = res.results_constrained
    assert res.cov_type == cov_type
    assert res.cov_kwds["description"] == res_r.cov_kwds["description"]
    assert re.search(rf"Covariance Type:\s+{cov_type}\b", str(res.summary()))
    if cov_type == "cluster":
        assert_equal(res.cov_kwds["groups"], groups)
    else:
        assert "groups" not in res.cov_kwds
    # the constrained parameters have the same standard error
    assert_allclose(res.bse[1], res.bse[2], rtol=1e-12)
    # the reported covariance is the one of the cov_type
    res_nr = mod.fit_constrained("x1 = x2", disp=0)
    assert_allclose(res.params, res_nr.params, rtol=1e-8)
    if cov_type != "nonrobust":
        assert np.abs(res.bse / res_nr.bse - 1).max() > 0.01


class TestGLMPoissonConstrained1a(CheckPoissonConstrainedMixin):

    @classmethod
    def setup_class(cls):
        from statsmodels.base._constraints import fit_constrained

        cls.res2 = results.results_noexposure_constraint
        # 2 is dropped baseline for categorical
        cls.idx = [7, 3, 4, 5, 6, 0, 1]

        # example without offset
        formula = "deaths ~ logpyears + smokes + C(agecat)"
        mod = GLM.from_formula(formula, data=data, family=families.Poisson())

        constr = "C(agecat)[T.4] = C(agecat)[T.5]"
        mgr = FormulaManager()
        lc = mgr.get_linear_constraints(constr, mod.exog_names)
        cls.res1 = fit_constrained(
            mod, lc.constraint_matrix, lc.constraint_values, fit_kwds={"atol": 1e-10}
        )
        cls.constraints = lc
        cls.res1m = mod.fit_constrained(constr, atol=1e-10)


class TestGLMPoissonConstrained1b(CheckPoissonConstrainedMixin):

    @classmethod
    def setup_class(cls):
        from statsmodels.base._constraints import fit_constrained
        from statsmodels.genmod import families
        from statsmodels.genmod.generalized_linear_model import GLM

        cls.res2 = results.results_exposure_constraint
        cls.idx = [6, 2, 3, 4, 5, 0]  # 2 is dropped baseline for categorical

        # example with offset
        formula = "deaths ~ smokes + C(agecat)"
        mod = GLM.from_formula(
            formula,
            data=data,
            family=families.Poisson(),
            offset=np.log(data["pyears"].values),
        )

        constr = "C(agecat)[T.4] = C(agecat)[T.5]"
        mgr = FormulaManager()
        lc = mgr.get_linear_constraints(constr, mod.exog_names)

        cls.res1 = fit_constrained(
            mod, lc.constraint_matrix, lc.constraint_values, fit_kwds={"atol": 1e-10}
        )
        cls.constraints = lc
        cls.res1m = mod.fit_constrained(constr, atol=1e-10)._results

    @option_context("future.pandas_predict", True)
    def test_compare_glm_poisson(self):
        res1 = self.res1m
        res2 = self.res2

        formula = "deaths ~ smokes + C(agecat)"
        mod = Poisson.from_formula(formula, data=data, exposure=data["pyears"].values)

        constr = "C(agecat)[T.4] = C(agecat)[T.5]"
        res2 = mod.fit_constrained(
            constr,
            start_params=self.res1m.params,
            method="newton",
            warn_convergence=False,
            disp=0,
        )

        # we get high precision because we use the params as start_params

        # basic, just as check that we have the same model
        assert_allclose(res1.params, res2.params, rtol=1e-12)
        assert_allclose(res1.bse, res2.bse, rtol=1e-11)

        # check predict, fitted, ...

        predicted = res1.predict()
        assert_allclose(predicted, res2.predict(), rtol=1e-10)
        assert_allclose(res1.mu, predicted, rtol=1e-10)
        assert_allclose(res1.fittedvalues, predicted, rtol=1e-10)
        assert_allclose(
            res2.predict(which="linear"), res2.predict(which="linear"), rtol=1e-10
        )


class CheckGLMConstrainedMixin(CheckPoissonConstrainedMixin):
    # add tests for some GLM specific attributes

    def test_glm(self):
        res2 = self.res2  # reference results
        res1 = self.res1m

        # assert_allclose(res1.aic, res2.aic, rtol=1e-10)  # far away
        # Stata aic in ereturn and in estat ic are very different
        # we have the same as estat ic
        # see issue GH#1733
        assert_allclose(res1.aic, res2.infocrit[4], rtol=1e-10)

        # bic is deviance based
        assert_allclose(res1.bic_deviance, res2.bic, rtol=1e-10)
        #  assert_allclose(res1.bic, res2.infocrit[5], rtol=1e-10)
        assert_allclose(res1.deviance, res2.deviance, rtol=1e-10)
        # deviance_p is Stata's Pearson chi2, res2.chi2 is its Wald model test.
        # Pearson chi2 is not stationary at the optimum, so it agrees less well
        # than the deviance does.
        assert_allclose(res1.pearson_chi2, res2.deviance_p, rtol=1e-6)


class TestGLMLogitConstrained1(CheckGLMConstrainedMixin):

    @classmethod
    def setup_class(cls):
        cls.idx = slice(None)
        # params sequence same as Stata, but Stata reports param = nan
        # and we have param = value = 0

        cls.res2 = reslogit.results_constraint1

        mod1 = GLM(spector_data.endog, spector_data.exog, family=families.Binomial())

        constr = "x1 = 2.8"
        cls.res1m = mod1.fit_constrained(constr)

        R, q = cls.res1m.constraints
        cls.res1 = fit_constrained(mod1, R, q)


class TestLogitConstrained1(CheckPoissonConstrainedMixin):

    @classmethod
    def setup_class(cls):
        cls.idx = slice(None)
        # params sequence same as Stata, but Stata reports param = nan
        # and we have param = value = 0

        # res1ul = Logit(data.endog, data.exog).fit(method="newton", disp=0)
        cls.res2 = reslogit.results_constraint1

        mod1 = Logit(spector_data.endog, spector_data.exog)

        constr = "x1 = 2.8"
        # newton doesn't work, raises hessian singular
        cls.res1m = mod1.fit_constrained(constr, method="bfgs")

        R, q = cls.res1m.constraints.coefs, cls.res1m.constraints.constants
        cls.res1 = fit_constrained(mod1, R, q, fit_kwds={"method": "bfgs"})


class TestGLMLogitConstrained2(CheckGLMConstrainedMixin):

    @classmethod
    def setup_class(cls):
        cls.idx = slice(None)  # params sequence same as Stata
        cls.res2 = reslogit.results_constraint2

        mod1 = GLM(spector_data.endog, spector_data.exog, family=families.Binomial())

        constr = "x1 - x3 = 0"
        cls.res1m = mod1.fit_constrained(constr, atol=1e-10)

        # patsy compatible constraints
        R, q = cls.res1m.constraints.coefs, cls.res1m.constraints.constants
        cls.res1 = fit_constrained(mod1, R, q, fit_kwds={"atol": 1e-10})
        cls.constraints_rq = (R, q)

    def test_predict(self):
        # results only available for this case
        res2 = self.res2  # reference results
        res1 = self.res1m

        predicted = res1.predict()
        assert_allclose(predicted, res2.predict_mu, atol=1e-7)
        assert_allclose(res1.mu, predicted, rtol=1e-10)
        assert_allclose(res1.fittedvalues, predicted, rtol=1e-10)

    @pytest.mark.smoke
    def test_summary(self):
        # trailing text in summary, assumes it's the first extra string
        summ = self.res1m.summary()
        assert ("linear equality constraints" in summ.extra_txt)

        lc_string = str(self.res1m.constraints)
        assert lc_string.startswith("x1 - x3 = 0")

    @pytest.mark.smoke
    def test_summary2(self):
        # trailing text in summary, assumes it's the first extra string
        import warnings

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", FutureWarning)
            # FutureWarning for BIC changes
            summ = self.res1m.summary2()

        assert ("linear equality constraints" in summ.extra_txt[0])

    def test_fit_constrained_wrap(self):
        # minimal test
        res2 = self.res2  # reference results

        from statsmodels.base._constraints import fit_constrained_wrap

        res_wrap = fit_constrained_wrap(self.res1m.model, self.constraints_rq)
        assert_allclose(res_wrap.params, res2.params, rtol=1e-6)
        assert_allclose(res_wrap.params, res2.params, rtol=1e-6)


@pytest.mark.parametrize("model_class", [Logit, Probit])
@pytest.mark.parametrize("cov_type", ["nonrobust", "HC0", "cluster"])
def test_binary_fit_constrained_cov_type_attributes(model_class, cov_type):
    # The results of fit_constrained have the cov_type of the fit, the
    # summary and cov_kwds were those of a nonrobust covariance
    rng = np.random.default_rng(20261213)
    nobs = 200
    x = rng.normal(size=(nobs, 2))
    exog = add_constant(x)
    prob = 1 / (1 + np.exp(-(0.2 + 0.4 * x[:, 0] + 0.4 * x[:, 1])))
    endog = (rng.uniform(size=nobs) < prob).astype(int)
    groups = np.repeat(np.arange(40), 5)
    kwds = {}
    if cov_type == "cluster":
        kwds["cov_kwds"] = {"groups": groups}

    mod = model_class(endog, exog)
    res = mod.fit_constrained(
        "x1 = x2", cov_type=cov_type, disp=0, **kwds
    )
    res_r = res.results_constrained
    assert res.cov_type == cov_type
    assert res.cov_kwds["description"] == res_r.cov_kwds["description"]
    assert re.search(rf"Covariance Type:\s+{cov_type}\b", str(res.summary()))
    if cov_type == "cluster":
        assert_equal(res.cov_kwds["groups"], groups)
    else:
        assert "groups" not in res.cov_kwds
    # the constrained parameters have the same standard error
    assert_allclose(res.bse[1], res.bse[2], rtol=1e-12)
    # the reported covariance is the robust one, which is close to the
    # nonrobust one in a correctly specified model
    res_nr = mod.fit_constrained("x1 = x2", disp=0)
    assert_allclose(res.params, res_nr.params, rtol=1e-8)
    if cov_type != "nonrobust":
        assert np.abs(res.bse / res_nr.bse - 1).max() > 1e-3


class TestGLMLogitConstrained2HC(CheckGLMConstrainedMixin):

    @classmethod
    def setup_class(cls):
        cls.idx = slice(None)  # params sequence same as Stata
        cls.res2 = reslogit.results_constraint2_robust

        mod1 = GLM(spector_data.endog, spector_data.exog, family=families.Binomial())

        # not used to match Stata for HC
        # nobs, k_params = mod1.exog.shape
        # k_params -= 1   # one constraint
        cov_type = "HC0"
        cov_kwds = {"scaling_factor": 32 / 31}
        # looks like nobs / (nobs - 1) and not (nobs - 1.) / (nobs - k_params)}
        constr = "x1 - x3 = 0"
        cls.res1m = mod1.fit_constrained(
            constr, cov_type=cov_type, cov_kwds=cov_kwds, atol=1e-10
        )

        R, q = cls.res1m.constraints
        cls.res1 = fit_constrained(
            mod1,
            R,
            q,
            fit_kwds={"atol": 1e-10, "cov_type": cov_type, "cov_kwds": cov_kwds},
        )
        cls.constraints_rq = (R, q)


class TestLogitConstrained2HC(CheckPoissonConstrainedMixin):

    @classmethod
    def setup_class(cls):
        cls.idx = slice(None)  # params sequence same as Stata
        # res1ul = Logit(data.endog, data.exog).fit(method="newton", disp=0)
        cls.res2 = reslogit.results_constraint2_robust

        mod1 = Logit(spector_data.endog, spector_data.exog)

        # not used to match Stata for HC
        # nobs, k_params = mod1.exog.shape
        # k_params -= 1   # one constraint
        cov_type = "HC0"
        cov_kwds = {"scaling_factor": 32 / 31}
        # looks like nobs / (nobs - 1) and not (nobs - 1.) / (nobs - k_params)}
        constr = "x1 - x3 = 0"
        cls.res1m = mod1.fit_constrained(
            constr,
            cov_type=cov_type,
            cov_kwds=cov_kwds,
            tol=1e-10,
        )

        R, q = cls.res1m.constraints.coefs, cls.res1m.constraints.constants
        cls.res1 = fit_constrained(
            mod1,
            R,
            q,
            fit_kwds={"tol": 1e-10, "cov_type": cov_type, "cov_kwds": cov_kwds},
        )
        cls.constraints_rq = (R, q)


def test_poisson_constrained_interaction():
    """Check a shared smoking effect in a Poisson model with person-years as exposure.

    Age groups 3 and 4 share a smoking rate ratio. The constrained fit is
    compared with an unconstrained fit of an equivalent design that has a
    single smoking column for age groups 3 and 4. The shared coefficient
    depends on the exposure, so the comparison fails if the exposure is
    dropped or changed in either fit.
    """
    model = Poisson.from_formula(
        "deaths ~ C(agecat) + smokes:C(agecat)", data=data, exposure=data["pyears"]
    )
    effect3 = "smokes:C(agecat)[3]"
    effect4 = "smokes:C(agecat)[4]"
    names = list(model.exog_names)
    R = np.zeros((1, len(names)))
    R[0, names.index(effect3)] = 1
    R[0, names.index(effect4)] = -1
    result = model.fit_constrained((R, np.zeros(1)), disp=False)
    assert_allclose(result.params[effect3], result.params[effect4], rtol=1e-10)

    agecat = data["agecat"]
    smokes = data["smokes"].astype(float)
    exog = pd.DataFrame({f"age{a}": (agecat == a).astype(float) for a in range(1, 6)})
    for a in (1, 2, 5):
        exog[f"smokes_age{a}"] = smokes * (agecat == a)
    exog["smokes_age34"] = smokes * agecat.isin([3, 4])
    result_pooled = Poisson(data["deaths"], exog, exposure=data["pyears"]).fit(
        disp=False
    )
    assert_allclose(
        result.params[effect3], result_pooled.params["smokes_age34"], rtol=1e-8
    )


@pytest.mark.parametrize("model_class", [Logit, Probit])
def test_binary_fit_constrained_r(model_class):
    # x1 + x2 = 0.2, x3 = 0.1. R has the constraints substituted into the
    # model, see results/generate_results_discrete.R
    data, results_r = load_results_r("discrete")
    ref = results_r["constrained"][model_class.__name__.lower()]
    model = model_class(data["y_bin"], add_constant(data[["x1", "x2", "x3"]]))
    res = model.fit_constrained(
        "x1 + x2 = 0.2, x3 = 0.1", method="newton", tol=1e-10, disp=0
    )
    # the optimizer of glmmTMB limits the precision, llf is at the optimum
    assert_allclose(res.params, ref["params"], rtol=2e-6)
    # x3 has zero variance up to rounding
    assert_allclose(res.cov_params(), ref["cov"], rtol=1e-6, atol=1e-14)
    assert_allclose(res.llf, ref["llf"], rtol=1e-10)
