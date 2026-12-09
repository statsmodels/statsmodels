"""
Test  for ordinal models
"""

import warnings

import numpy as np
from numpy.testing import assert_allclose, assert_equal
import pandas as pd
import pytest
from scipy import stats

from statsmodels.discrete.discrete_model import Logit
from statsmodels.iolib.summary import Summary
from statsmodels.miscmodels.ordinal_model import OrderedModel
from statsmodels.tools.sm_exceptions import (
    HessianInversionWarning,
    SpecificationWarning,
)
from statsmodels.tools.tools import add_constant

from .results.results_ordinal_model import data_store as ds, res_ord_clm


class CheckOrdinalModelMixin:

    def test_basic(self):
        # checks basic results againt R MASS package
        n_cat = ds.n_ordinal_cat
        res1 = self.res1
        res2 = self.res2
        # coefficients values, standard errors, t & p values
        assert_allclose(res1.params[: -n_cat + 1], res2.coefficients_val, atol=2e-4)
        assert_allclose(
            res1.bse[: -n_cat + 1], res2.coefficients_stdE, rtol=0.003, atol=1e-5
        )
        assert_allclose(
            res1.tvalues[: -n_cat + 1], res2.coefficients_tval, rtol=0.003, atol=7e-4
        )
        assert_allclose(
            res1.pvalues[: -n_cat + 1], res2.coefficients_pval, rtol=0.009, atol=1e-5
        )
        # thresholds are given with exponentiated increments
        # from the first threshold
        assert_allclose(
            res1.model.transform_threshold_params(res1.params)[1:-1],
            res2.thresholds,
            atol=4e-4,
        )

        # probabilities
        assert_allclose(res1.predict()[:7, :], res2.prob_pred, atol=5e-5)

    def test_pandas(self):
        # makes sure that the Pandas ecosystem is supported
        res1 = self.res1
        resp = self.resp
        # converges slightly differently why?
        assert_allclose(res1.params, resp.params, atol=1e-10)
        assert_allclose(res1.bse, resp.bse, atol=1e-10)

        assert_allclose(res1.model.endog, resp.model.endog, rtol=1e-10)
        assert_allclose(res1.model.exog, resp.model.exog, rtol=1e-10)

    def test_formula(self):
        # makes sure the "R-way" of writing models is supported
        res1 = self.res1
        resf = self.resf
        # converges slightly differently why? yet e-5 is ok
        assert_allclose(res1.params, resf.params, atol=5e-5)
        assert_allclose(res1.bse, resf.bse, atol=5e-5)

        assert_allclose(res1.model.endog, resf.model.endog, rtol=1e-10)
        assert_allclose(res1.model.exog, resf.model.exog, rtol=1e-10)

    def test_unordered(self):
        # makes sure that ordered = True is optional for the endog Serie
        # et categories have to be set in the right order
        res1 = self.res1
        resf = self.resu
        # converges slightly differently why?
        assert_allclose(res1.params, resf.params, atol=1e-10)
        assert_allclose(res1.bse, resf.bse, atol=1e-10)

        assert_allclose(res1.model.endog, resf.model.endog, rtol=1e-10)
        assert_allclose(res1.model.exog, resf.model.exog, rtol=1e-10)

    def test_results_other(self):

        res1 = self.res1  # numpy
        resp = self.resp  # pandas

        param_names_np = ["x1", "x2", "x3", "0/1", "1/2"]
        param_names_pd = [
            "pared",
            "public",
            "gpa",
            "unlikely/somewhat likely",
            "somewhat likely/very likely",
        ]

        assert res1.model.data.param_names == param_names_np
        assert self.resp.model.data.param_names == param_names_pd
        assert self.resp.model.endog_names == "apply"

        # results
        if hasattr(self, "pred_table"):
            table = res1.pred_table()
            assert_equal(table.values, self.pred_table)

        # smoke test
        res1.summary()

        # inherited
        tt = res1.t_test(np.eye(len(res1.params)))
        assert_allclose(tt.pvalue, res1.pvalues, rtol=1e-13)

        tt = resp.t_test(["pared", "public", "gpa"])  # pandas names
        assert_allclose(tt.pvalue, res1.pvalues[:3], rtol=1e-13)

        pred = res1.predict(exog=res1.model.exog[-5:])
        fitted = res1.predict()
        assert_allclose(pred, fitted[-5:], rtol=1e-13)

        pred = resp.predict(exog=resp.model.data.orig_exog.iloc[-5:])
        fitted = resp.predict()
        assert_allclose(pred, fitted[-5:], rtol=1e-13)

        dataf = self.resf.model.data.frame  # is a dict
        dataf_df = pd.DataFrame.from_dict(dataf)
        pred = self.resf.predict(exog=dataf_df.iloc[-5:])
        fitted = self.resf.predict()
        assert_allclose(pred, fitted[-5:], rtol=1e-13)

        n, k = res1.model.exog.shape
        assert_equal(self.resf.df_resid, n - (k + 2))

        # check wrapper
        assert resp.params.index.tolist() == resp.model.exog_names
        assert resp.bse.index.tolist() == resp.model.exog_names


class TestLogitModel(CheckOrdinalModelMixin):

    @classmethod
    def setup_class(cls):
        data = ds.df
        data_unordered = ds.df_unordered

        # standard fit
        mod = OrderedModel(
            data["apply"].values.codes,
            np.asarray(data[["pared", "public", "gpa"]], float),
            distr="logit",
        )
        res = mod.fit(method="bfgs", disp=False)
        # standard fit with pandas input
        modp = OrderedModel(
            data["apply"], data[["pared", "public", "gpa"]], distr="logit"
        )
        resp = modp.fit(method="bfgs", disp=False)
        # fit with formula
        with pytest.warns(DeprecationWarning, match="Using"):
            modf = OrderedModel.from_formula(
                "apply ~ pared + public + gpa - 1",
                data={
                    "apply": data["apply"].values.codes,
                    "pared": data["pared"],
                    "public": data["public"],
                    "gpa": data["gpa"],
                },
                distr="logit",
            )
        resf = modf.fit(method="bfgs", disp=False)
        # fit on data with ordered=False
        modu = OrderedModel(
            data_unordered["apply"].values.codes,
            np.asarray(data_unordered[["pared", "public", "gpa"]], float),
            distr="logit",
        )
        resu = modu.fit(method="bfgs", disp=False)

        from .results.results_ordinal_model import res_ord_logit as res2

        cls.res2 = res2
        cls.res1 = res
        cls.resp = resp
        cls.resf = resf
        cls.resu = resu

    def test_postestimation(self):
        res1 = self.res1
        res2 = self.res2
        resid_prob = res1.resid_prob

        assert_allclose(resid_prob[: len(res2.resid_prob)], res2.resid_prob, atol=1e-4)
        stats_prob = [
            resid_prob.mean(),
            resid_prob.min(),
            resid_prob.max(),
            resid_prob.var(ddof=1),
        ]
        assert_allclose(stats_prob, res2.resid_prob_stats, atol=1e-5)

        # from R generalhoslem
        # > logitgof(ologit_ucla$apply2, fitted(r_logit), g = 10, ord = TRUE)
        chi2 = 20.958760713111
        df = 17
        p_value = 0.2281403796588
        # values in Stata using ologitgof are a bit different,
        # I guess different sort algorithm and because of ties, see #7095

        import statsmodels.stats.diagnostic_gen as dia

        # TODO: add more properties or methods to Results class
        fitted = res1.predict()
        y_dummy = (res1.model.endog[:, None] == np.arange(3)).astype(int)
        sv = (fitted * np.arange(1, 3 + 1)).sum(1)
        dt = dia.test_chisquare_binning(
            y_dummy,
            fitted,
            sort_var=sv,
            bins=10,
            df=None,
            ordered=True,
            sort_method="stable",
        )
        assert_allclose(dt.statistic, chi2, rtol=5e-5)
        assert_allclose(dt.pvalue, p_value, rtol=1e-4)
        assert_equal(dt.df, df)

    def test_unordered_categorical_warns(self):
        # pandas Categorical endog with ordered=False, but with the
        # categories in the correct order: same model as the ordered one
        data = ds.df_unordered
        with pytest.warns(SpecificationWarning, match="ordered == False"):
            mod = OrderedModel(
                data["apply"], data[["pared", "public", "gpa"]], distr="logit"
            )
        assert list(mod.labels) == ["unlikely", "somewhat likely", "very likely"]
        res = mod.fit(method="bfgs", disp=False)
        assert_allclose(res.params, self.resp.params, rtol=1e-10)
        assert_allclose(res.bse, self.resp.bse, rtol=1e-10)


class TestProbitModel(CheckOrdinalModelMixin):

    @classmethod
    def setup_class(cls):
        data = ds.df
        data_unordered = ds.df_unordered

        mod = OrderedModel(
            data["apply"].values.codes,
            np.asarray(data[["pared", "public", "gpa"]], float),
            distr="probit",
        )
        res = mod.fit(method="bfgs", disp=False)

        modp = OrderedModel(
            data["apply"], data[["pared", "public", "gpa"]], distr="probit"
        )
        resp = modp.fit(method="bfgs", disp=False)

        with pytest.warns(DeprecationWarning, match="Using"):
            modf = OrderedModel.from_formula(
                "apply ~ pared + public + gpa - 1",
                data={
                    "apply": data["apply"].values.codes,
                    "pared": data["pared"],
                    "public": data["public"],
                    "gpa": data["gpa"],
                },
                distr="probit",
            )
        resf = modf.fit(method="bfgs", disp=False)

        modu = OrderedModel(
            data_unordered["apply"].values.codes,
            np.asarray(data_unordered[["pared", "public", "gpa"]], float),
            distr="probit",
        )
        resu = modu.fit(method="bfgs", disp=False)

        from .results.results_ordinal_model import res_ord_probit as res2

        cls.res2 = res2
        cls.res1 = res
        cls.resp = resp
        cls.resf = resf
        cls.resu = resu

        # regression numbers
        cls.pred_table = np.array(
            [
                [202, 18, 0, 220],
                [112, 28, 0, 140],
                [27, 13, 0, 40],
                [341, 59, 0, 400],
            ],
            dtype=np.int64,
        )

    def test_loglikerelated(self):

        res1 = self.res1
        # res2 = self.res2

        mod = res1.model
        fact = 1.1  # evaluate away from optimum
        score1 = mod.score(res1.params * fact)
        score_obs_numdiff = mod.score_obs(res1.params * fact)
        score_obs_exog = mod.score_obs_(res1.params * fact)
        # Relax atol due to small failures on OSX
        assert_allclose(score_obs_numdiff.sum(0), score1, atol=1e-6)
        assert_allclose(score_obs_exog.sum(0), score1[: mod.k_vars], atol=1e-6)

        # null model
        mod_null = OrderedModel(
            mod.endog, None, offset=np.zeros(mod.nobs), distr=mod.distr
        )
        null_params = mod.start_params
        res_null = mod_null.fit(method="bfgs", disp=False)
        assert_allclose(res_null.params, null_params[mod.k_vars :], rtol=1e-8)
        assert_allclose(res1.llnull, res_null.llf, rtol=1e-8)

    def test_formula_categorical(self):

        resp = self.resp
        data = ds.df

        formula = "apply ~ pared + public + gpa - 1"
        modf2 = OrderedModel.from_formula(formula, data, distr="probit")
        resf2 = modf2.fit(method="bfgs", disp=False)
        assert_allclose(resf2.params, resp.params, atol=1e-8)
        assert modf2.exog_names == resp.model.exog_names
        assert modf2.data.ynames == resp.model.data.ynames
        assert hasattr(modf2.data, "frame")
        assert not hasattr(modf2, "frame")

        with pytest.raises(ValueError, match="Only ordered pandas Categorical"):
            # only ordered categorical or numerical endog are allowed
            # string endog raises ValueError

            with pytest.warns(DeprecationWarning, match="Using"):
                OrderedModel.from_formula(
                    "apply ~ pared + public + gpa - 1",
                    data={
                        "apply": np.asarray(data["apply"]),
                        "pared": data["pared"],
                        "public": data["public"],
                        "gpa": data["gpa"],
                    },
                    distr="probit",
                )

    def test_formula_eval_env(self):
        def times_two(x):
            return 2 * x

        resp = self.resp
        data = ds.df

        formula = "apply ~ times_two(pared) + public + gpa - 1"
        modf2 = OrderedModel.from_formula(formula, data, distr="probit")
        resf2 = modf2.fit(method="bfgs", disp=False)

        # Transform original params to reflext rescale
        trans_params = resp.params.copy()
        trans_params["pared"] = trans_params["pared"] / 2
        # Loose check that transformation worked
        assert_allclose(resf2.params, trans_params, atol=1e-2)
        assert "times_two(pared)" in resf2.model.exog_names

    def test_fit_retall(self):
        # retall is passed to the solver, which then returns the solutions
        # at each iteration
        data = ds.df
        mod = OrderedModel(
            data["apply"], data[["pared", "public", "gpa"]], distr="probit"
        )
        res = mod.fit(method="bfgs", disp=False)
        assert not res.mle_settings["retall"]
        assert "allvecs" not in res.mle_retvals

        res = mod.fit(method="bfgs", disp=False, retall=True)
        assert res.mle_settings["retall"]
        allvecs = res.mle_retvals["allvecs"]
        # the iterations start at start_params and end at the estimate
        assert len(allvecs) > 2
        assert_allclose(allvecs[0], mod.start_params, rtol=1e-15)
        assert_allclose(allvecs[-1], res.params, rtol=1e-15)

    def test_offset(self):

        resp = self.resp
        data = ds.df
        offset = np.ones(len(data))

        formula = "apply ~ pared + public + gpa - 1"
        modf2 = OrderedModel.from_formula(formula, data, offset=offset, distr="probit")
        resf2 = modf2.fit(method="bfgs", disp=False)

        resf2_params = np.asarray(resf2.params)
        resp_params = np.asarray(resp.params)
        assert_allclose(resf2_params[:3], resp_params[:3], atol=2e-4)
        assert_allclose(resf2_params[3], resp_params[3] + 1, atol=2e-4)

        fitted = resp.predict()
        fitted2 = resf2.predict()
        assert_allclose(fitted2, fitted, atol=2e-4)

        pred_ones = resf2.predict(data[:6], offset=np.ones(6))
        assert_allclose(pred_ones, fitted[:6], atol=2e-4)

        # check default is 0. if exog provided
        pred_zero1 = resf2.predict(data[:6])
        pred_zero2 = resf2.predict(data[:6], offset=0)
        assert_allclose(pred_zero1, pred_zero2, atol=2e-4)

        # compare with equivalent results frp, no-offset model
        pred_zero = resp.predict(
            data[["pared", "public", "gpa"]].iloc[:6], offset=-np.ones(6)
        )
        assert_allclose(pred_zero1, pred_zero, atol=2e-4)

        params_adj = resp.params.copy()
        params_adj.iloc[3] += 1
        fitted_zero = resp.model.predict(params_adj)
        assert_allclose(pred_zero1, fitted_zero[:6], atol=2e-4)


class TestLogitModelFormula:

    @classmethod
    def setup_class(cls):
        data = ds.df
        nobs = len(data)
        data["dummy"] = (np.arange(nobs) < (nobs / 2)).astype(float)
        # alias to correspond to patsy name
        data["C(dummy)[T.1.0]"] = data["dummy"]
        cls.data = data

        columns = ["C(dummy)[T.1.0]", "pared", "public", "gpa"]
        # standard fit
        mod = OrderedModel(
            data["apply"].values.codes, np.asarray(data[columns], float), distr="logit"
        )
        cls.res = mod.fit(method="bfgs", disp=False)
        # standard fit with pandas input
        modp = OrderedModel(data["apply"], data[columns], distr="logit")
        cls.resp = modp.fit(method="bfgs", disp=False)

    def test_setup(self):
        data = self.data
        resp = self.resp
        fittedvalues = resp.predict()

        formulas = [
            "apply ~ 1 + pared + public + gpa + C(dummy)",
            "apply ~ pared + public + gpa + C(dummy)",
        ]
        for formula in formulas:
            modf1 = OrderedModel.from_formula(formula, data, distr="logit")
            resf1 = modf1.fit(method="bfgs")
            summf1 = resf1.summary()
            summf1_str = str(summf1)
            assert resf1.model.exog_names == resp.model.exog_names
            assert resf1.model.data.param_names == resp.model.exog_names
            assert all(name in summf1_str for name in resp.model.data.param_names)
            assert_allclose(resf1.predict(data[:5]), fittedvalues[:5])

        # test over parameterized model with implicit constant
        formula = "apply ~ 0 + pared + public + gpa + C(dummy)"

        with pytest.raises(ValueError, match="not be a constant"):
            OrderedModel.from_formula(formula, data, distr="logit")

        # ignore constant, so we get results without exception
        modf2 = OrderedModel.from_formula(formula, data, distr="logit", hasconst=False)
        # we get a warning in some environments
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", HessianInversionWarning)
            resf2 = modf2.fit(method="bfgs")

        assert_allclose(resf2.predict(data[:5]), fittedvalues[:5], rtol=1e-4)


class TestCLogLogModel(CheckOrdinalModelMixin):

    @classmethod
    def setup_class(cls):
        data = ds.df
        data_unordered = ds.df_unordered

        # a Scipy distribution defined minimally
        class CLogLog(stats.rv_continuous):
            def _ppf(self, q):
                return np.log(-np.log(1 - q))

            def _cdf(self, x):
                return 1 - np.exp(-np.exp(x))

        cloglog = CLogLog()

        mod = OrderedModel(
            data["apply"].values.codes,
            np.asarray(data[["pared", "public", "gpa"]], float),
            distr=cloglog,
        )
        res = mod.fit(method="bfgs", disp=False)

        modp = OrderedModel(
            data["apply"], data[["pared", "public", "gpa"]], distr=cloglog
        )
        resp = modp.fit(method="bfgs", disp=False)
        with pytest.warns(DeprecationWarning, match="Using"):
            modf = OrderedModel.from_formula(
                "apply ~ pared + public + gpa - 1",
                data={
                    "apply": data["apply"].values.codes,
                    "pared": data["pared"],
                    "public": data["public"],
                    "gpa": data["gpa"],
                },
                distr=cloglog,
            )
        resf = modf.fit(method="bfgs", disp=False)

        modu = OrderedModel(
            data_unordered["apply"].values.codes,
            np.asarray(data_unordered[["pared", "public", "gpa"]], float),
            distr=cloglog,
        )
        resu = modu.fit(method="bfgs", disp=False)

        from .results.results_ordinal_model import res_ord_cloglog as res2

        cls.res2 = res2
        cls.res1 = res
        cls.resp = resp
        cls.resf = resf
        cls.resu = resu


# gumbel_l has the cdf 1 - exp(-exp(x)) of the complementary log-log link
@pytest.mark.parametrize(
    "link, distr",
    [("logit", "logit"), ("probit", "probit"), ("cloglog", stats.gumbel_l)],
)
def test_compare_clm(link, distr):
    # reference values from cumulative link models, see the results module
    res2 = res_ord_clm[link]
    data = ds.df
    mod = OrderedModel(data["apply"], data[["pared", "public", "gpa"]], distr=distr)

    # log-likelihood and probabilities at the reference estimates
    thresh = res2.thresholds
    params2 = np.r_[res2.coefficients, thresh[0], np.log(thresh[1] - thresh[0])]
    assert_allclose(mod.loglike(params2), res2.llf, rtol=1e-10)
    assert_allclose(mod.predict(params2)[-3:], res2.prob_last3, rtol=1e-9)

    # the default gtol of BFGS stops about 1e-3 (relative) from the optimum
    res = mod.fit(method="bfgs", gtol=1e-8, disp=False)
    params = np.asarray(res.params)
    # agreement limited by the convergence tolerances of both optimizers
    assert_allclose(params[:3], res2.coefficients, rtol=1e-5)
    assert_allclose(mod.transform_threshold_params(params)[1:-1], thresh, rtol=1e-5)
    assert_allclose(res.llf, res2.llf, rtol=1e-10)

    # standard errors from a numerical Hessian; the first threshold is a
    # parameter, the second is params[3] + exp(params[4]) (delta method)
    bse = np.asarray(res.bse)
    assert_allclose(bse[:3], res2.bse_coefficients, rtol=1e-4)
    assert_allclose(bse[3], res2.bse_thresholds[0], rtol=1e-4)
    grad = np.array([1.0, np.exp(params[4])])
    cov_thresh = np.asarray(res.cov_params())[3:, 3:]
    assert_allclose(np.sqrt(grad @ cov_thresh @ grad), res2.bse_thresholds[1], rtol=1e-4)

    # the model without exog reproduces the observed frequencies
    n_k = np.bincount(mod.endog)
    llnull = (n_k * np.log(n_k / n_k.sum())).sum()
    assert_allclose(res.llnull, llnull, rtol=1e-12)
    assert_allclose(res.llnull, res2.llnull, rtol=1e-10)
    llr = 2 * (res2.llf - res2.llnull)
    assert_allclose(res.llr, llr, rtol=1e-7)
    assert_allclose(res.llr_pvalue, stats.chi2.sf(llr, 3), rtol=1e-6)
    assert_allclose(res.prsquared, 1 - res2.llf / res2.llnull, rtol=1e-9)

    # observed in rows, predicted in columns, margins in the last row/column
    table = res.pred_table()
    assert_equal(table.values[:3, :3], res2.pred_table)
    assert_equal(table.values[:3, 3], res2.pred_table.sum(1))
    assert_equal(table.values[3], np.r_[res2.pred_table.sum(0), ds.nobs])


class _LogisticNotScipy:
    # has the methods that OrderedModel uses, but is not a scipy distribution
    name = "logistic_not_scipy"

    def cdf(self, x):
        return stats.logistic.cdf(x)

    def pdf(self, x):
        return stats.logistic.pdf(x)

    def ppf(self, q):
        return stats.logistic.ppf(q)


def test_distr_not_scipy():
    data = ds.df
    exog = data[["pared", "public", "gpa"]]
    with pytest.warns(RuntimeWarning, match="logistic_not_scipy is not a scipy"):
        mod = OrderedModel(data["apply"], exog, distr=_LogisticNotScipy())
    res = mod.fit(method="bfgs", disp=False)
    mod_logit = OrderedModel(data["apply"], exog, distr="logit")
    res_logit = mod_logit.fit(method="bfgs", disp=False)
    assert_allclose(res.params, res_logit.params, rtol=1e-10)
    assert_allclose(res.bse, res_logit.bse, rtol=1e-8)


class TestLogitBinary:
    # compare OrderedModel with discrete Logit for binary case
    def test_attributes(self):
        data = ds.df

        mask_drop = data["apply"] == "somewhat likely"
        data2 = data.loc[~mask_drop, :].copy()
        # we need to remove the category also from the Categorical Index
        data2["apply"] = data2["apply"].cat.remove_categories("somewhat likely")

        # standard fit with pandas input
        modp = OrderedModel(
            data2["apply"], data2[["pared", "public", "gpa"]], distr="logit"
        )
        resp = modp.fit(method="bfgs", disp=False)

        exog = add_constant(data2[["pared", "public", "gpa"]], prepend=False)
        mod_logit = Logit(data2["apply"].cat.codes, exog)
        res_logit = mod_logit.fit()

        attributes = "bse df_resid llf aic bic llnull".split()
        attributes += "llnull llr llr_pvalue prsquared".split()
        params = np.asarray(resp.params)
        logit_params = np.asarray(res_logit.params)
        assert_allclose(params[:3], logit_params[:3], rtol=1e-5)
        assert_allclose(params[3], -logit_params[3], rtol=1e-5)
        for attr in attributes:
            assert_allclose(getattr(resp, attr), getattr(res_logit, attr), rtol=1e-4)

        resp = modp.fit(
            method="bfgs", disp=False, cov_type="hac", cov_kwds={"maxlags": 2}
        )
        res_logit = mod_logit.fit(
            method="bfgs", disp=False, cov_type="hac", cov_kwds={"maxlags": 2}
        )
        for attr in attributes:
            assert_allclose(getattr(resp, attr), getattr(res_logit, attr), rtol=1e-4)

        resp = modp.fit(method="bfgs", disp=False, cov_type="hc0")
        res_logit = mod_logit.fit(method="bfgs", disp=False, cov_type="hc0")
        for attr in attributes:
            assert_allclose(getattr(resp, attr), getattr(res_logit, attr), rtol=1e-4)


def test_transform_threshold_params():
    data = ds.df
    mod = OrderedModel(data["apply"], data[["pared", "public", "gpa"]], distr="logit")
    # first threshold, then the log of the increment to the second one
    params = [0.5, -0.2, 0.3, -1.0, np.log(1.5)]
    thresh = mod.transform_threshold_params(params)
    assert_allclose(thresh, [-np.inf, -1.0, 0.5, np.inf], rtol=1e-12)
    # inverse transformation, the last (infinite) threshold is ignored
    assert_allclose(
        mod.transform_reverse_threshold_params(thresh[1:]), params[3:], rtol=1e-12
    )


def test_predict_offset_model_exog():
    # offset given without exog: the model exog is used with the new offset
    data = ds.df
    endog = data["apply"].values.codes
    exog = np.asarray(data[["pared", "public", "gpa"]], float)
    params = np.array([1.0, -0.1, 0.6, 2.2, -0.3])
    offset = np.linspace(0.5, 1.5, len(endog))

    mod = OrderedModel(endog, exog, distr="logit")
    linpred = mod.predict(params, offset=offset, which="linpred")
    assert_allclose(linpred, exog @ params[:3] + offset, rtol=1e-12)
    mod_offset = OrderedModel(endog, exog, offset=offset, distr="logit")
    assert_allclose(
        mod.predict(params, offset=offset), mod_offset.predict(params), rtol=1e-12
    )
    # an offset given to predict replaces the offset of the model
    linpred = mod_offset.predict(params, offset=-offset, which="linpred")
    assert_allclose(linpred, exog @ params[:3] - offset, rtol=1e-12)


@pytest.mark.parametrize("kind", ["list", "tuple", "series", "column", "float"])
def test_endog_array_like(kind):
    data = ds.df
    codes = np.asarray(data["apply"].values.codes, dtype=np.intp)
    exog = np.asarray(data[["pared", "public", "gpa"]], float)
    endog = {
        "list": codes.tolist(),
        "tuple": tuple(codes.tolist()),
        "series": pd.Series(codes),
        "column": codes[:, None],
        "float": codes.astype(float),
    }[kind]
    mod = OrderedModel(endog, exog, distr="logit")
    mod_codes = OrderedModel(codes, exog, distr="logit")
    assert_equal(mod.endog, codes)
    assert mod.k_levels == 3
    params = np.array([1.0, -0.1, 0.6, 2.2, -0.3])
    assert_allclose(mod.loglike(params), mod_codes.loglike(params), rtol=1e-13)


def test_endog_2d_raises():
    nobs = 15
    endog = np.repeat(np.arange(3), nobs // 3)
    exog = np.arange(nobs, dtype=float)[:, None]
    with pytest.raises(ValueError, match="2-dim endog not supported"):
        OrderedModel(np.column_stack((endog, endog)), exog)


def test_nan_endog_exceptions():
    nobs = 15
    y = np.repeat(np.arange(3), nobs // 3)
    x = np.column_stack((np.ones(nobs), np.arange(nobs)))
    with pytest.raises(ValueError, match="not be a constant"):
        OrderedModel(y, x, distr="logit")

    y_nan = y.astype(float)
    y_nan[0] = np.nan
    with pytest.raises(ValueError, match="NaN in dependent variable"):
        OrderedModel(y_nan, x[:, 1:], distr="logit")

    if hasattr(pd, "CategoricalDtype"):
        cats = pd.Series(y, dtype=pd.CategoricalDtype([0, 1, 2], ordered=True))
        cats.loc[cats == 0] = np.nan
        df = pd.DataFrame({"endog": cats, "exog": x[:, 1]})

        msg = "missing values in categorical endog"
        with pytest.raises(ValueError, match=msg):
            OrderedModel(df["endog"], df[["exog"]])


def test_summary_after_remove_data():
    # summary() must still work after remove_data() has been called
    data = ds.df
    mod = OrderedModel(
        data["apply"].values.codes,
        np.asarray(data[["pared", "public", "gpa"]], float),
        distr="logit",
    )
    res = mod.fit(method="bfgs", disp=False)

    assert isinstance(res.summary(), Summary)
    res.remove_data()
    assert isinstance(res.summary(), Summary)


def test_predict_which():
    data = ds.df
    mod = OrderedModel(
        data["apply"].values.codes,
        np.asarray(data[["pared", "public", "gpa"]], float),
        distr="logit",
    )
    res = mod.fit(method="bfgs", disp=False)

    prob = res.predict(which="prob")
    cum = res.predict(which="cum")
    cumprob = res.predict(which="cumprob")
    linpred = res.predict(which="linpred")

    assert_allclose(cum, cumprob)
    assert_allclose(np.cumsum(prob, axis=1), cumprob, atol=1e-10)
    assert linpred.ndim == 1

    with pytest.raises(ValueError, match="which"):
        res.predict(which="not-a-real-option")


class TestBrantTest:

    @classmethod
    def setup_class(cls):
        data = ds.df
        cls.mod = OrderedModel(
            data["apply"], data[["pared", "public", "gpa"]], distr="logit"
        )
        cls.res = cls.mod.fit(method="bfgs", disp=False)

    def test_brant_basic(self):
        # Reference values from R brant package and Stata ologit, brant
        # Omnibus: chi2 = 4.3443, df = 3, p = 0.2266
        # pared: chi2 = 0.1323, df = 1, p = 0.7160
        # public: chi2 = 3.4433, df = 1, p = 0.0635
        # gpa: chi2 = 0.1791, df = 1, p = 0.6721
        from statsmodels.discrete.diagnostic import brant_test

        br = brant_test(self.res)
        expected_chi2 = [4.344259, 0.132341, 3.443346, 0.179122]
        expected_p = [0.226610, 0.716017, 0.063507, 0.672129]
        expected_df = [3, 1, 1, 1]

        assert_allclose(br.statistic.values, expected_chi2, rtol=1e-4)
        assert_allclose(br.pvalues.values, expected_p, rtol=1e-4)
        assert_equal(br.df.values, expected_df)
        assert list(br.statistic.index) == ["Omnibus", "pared", "public", "gpa"]

        # Also test res.brant_test() method
        br_method = self.res.brant_test()
        assert_allclose(br_method.statistic.values, br.statistic.values)

        # Check scalar attributes
        assert_allclose(br.chi2_omnibus, 4.344259, rtol=1e-4)
        assert_allclose(br.pvalue_omnibus, 0.226610, rtol=1e-4)
        assert br.df_omnibus == 3

    def test_brant_by_var_false(self):
        br = self.res.brant_test(by_var=False)
        assert_allclose(br.statistic.values, [4.344259], rtol=1e-4)
        assert_allclose(br.pvalues.values, [0.226610], rtol=1e-4)
        assert_equal(br.df.values, [3])
        assert list(br.statistic.index) == ["Omnibus"]

    def test_brant_numpy(self):
        data = ds.df
        mod_np = OrderedModel(
            data["apply"].values.codes,
            np.asarray(data[["pared", "public", "gpa"]], float),
            distr="logit",
        )
        res_np = mod_np.fit(method="bfgs", disp=False)
        br = res_np.brant_test()
        expected_chi2 = [4.344259, 0.132341, 3.443346, 0.179122]
        assert_allclose(br.statistic.values, expected_chi2, rtol=1e-4)
        assert list(br.statistic.index) == ["Omnibus", "x1", "x2", "x3"]

    def test_brant_summary(self):
        br = self.res.brant_test()
        frame = br.summary_frame()
        assert list(frame.columns) == ["chi2", "df", "p_value"]
        assert list(frame.index) == ["Omnibus", "pared", "public", "gpa"]

        table = br.summary()
        text = str(table)
        assert "Brant Test" in text
        assert "Omnibus" in text
        assert "pared" in text
        assert "public" in text
        assert "gpa" in text
        assert "0.2266" in text or "0.227" in text

    def test_brant_invalid_distr(self):
        data = ds.df
        mod_probit = OrderedModel(
            data["apply"], data[["pared", "public", "gpa"]], distr="probit"
        )
        res_probit = mod_probit.fit(method="bfgs", disp=False)
        with pytest.raises(ValueError, match="only valid for OrderedModel with distr='logit'"):
            res_probit.brant_test()

    def test_brant_few_categories(self):
        from statsmodels.discrete._diagnostics_ordered import brant_test
        y_bin = (ds.df["apply"].values.codes > 0).astype(int)
        mod_bin = OrderedModel(
            y_bin, np.asarray(ds.df[["pared", "public", "gpa"]], float), distr="logit"
        )
        res_bin = mod_bin.fit(method="bfgs", disp=False)
        with pytest.raises(ValueError, match="at least 3 categories"):
            brant_test(res_bin)

