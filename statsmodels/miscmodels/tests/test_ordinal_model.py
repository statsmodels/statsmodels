"""
Test  for ordinal models
"""

from pathlib import Path
import warnings

import numpy as np
from numpy.testing import assert_allclose, assert_equal
import pandas as pd
import pytest
from scipy import stats

from statsmodels._options import option_context
from statsmodels.base.model import LikelihoodModelResults
from statsmodels.datasets import anes96, macrodata
from statsmodels.discrete.discrete_model import Logit
from statsmodels.iolib.summary import Summary
from statsmodels.miscmodels.ordinal_model import OrderedModel, OrderedResults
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

    @option_context("future.pandas_predict", True)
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

    def test_frozen_distr(self):
        # frozen scipy distributions are accepted without a warning
        data = ds.df
        endog = data["apply"]
        exog = data[["pared", "public", "gpa"]]
        params = np.asarray(self.resp.params)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            mod_norm = OrderedModel(endog, exog, distr=stats.norm())
            mod_logistic = OrderedModel(endog, exog, distr=stats.logistic())
            mod_t = OrderedModel(endog, exog, distr=stats.t(4))
        assert_allclose(mod_norm.loglike(params), self.resp.llf, rtol=1e-12)
        mod_logit = OrderedModel(endog, exog, distr="logit")
        assert_allclose(
            mod_logistic.loglike(params), mod_logit.loglike(params), rtol=1e-12
        )

        # latent errors with a t distribution
        xb = np.asarray(exog, float) @ params[:3]
        thresh = np.r_[-np.inf, params[3], params[3] + np.exp(params[4]), np.inf]
        codes = np.asarray(endog.cat.codes)
        prob = stats.t.cdf(thresh[codes + 1] - xb, 4) - stats.t.cdf(
            thresh[codes] - xb, 4
        )
        assert_allclose(mod_t.loglike(params), np.log(prob).sum(), rtol=1e-12)

        # distribution with cdf, pdf and ppf but without a name
        class Logistic:
            cdf = staticmethod(stats.logistic.cdf)
            pdf = staticmethod(stats.logistic.pdf)
            ppf = staticmethod(stats.logistic.ppf)

        with pytest.warns(RuntimeWarning, match="Logistic is not a scipy"):
            mod_custom = OrderedModel(endog, exog, distr=Logistic())
        assert_allclose(
            mod_custom.loglike(params), mod_logit.loglike(params), rtol=1e-12
        )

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

    @option_context("future.pandas_predict", True)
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

    def test_offset_missing(self):
        # rows with missing values are also dropped from the offset
        data = ds.df.copy()
        rng = np.random.default_rng(3125)
        offset = rng.normal(size=len(data))
        data.loc[data.index[[3, 10, 50]], "gpa"] = np.nan
        keep = data["gpa"].notna().to_numpy()
        exog_names = ["pared", "public", "gpa"]

        # complete case model
        mod_cc = OrderedModel(
            data["apply"][keep],
            data.loc[keep, exog_names],
            offset=offset[keep],
            distr="probit",
        )
        res_cc = mod_cc.fit(method="bfgs", disp=False)

        formula = "apply ~ pared + public + gpa - 1"
        mod_formula = OrderedModel.from_formula(
            formula, data, offset=offset, distr="probit"
        )
        mod_drop = OrderedModel(
            data["apply"],
            data[exog_names],
            offset=offset,
            distr="probit",
            missing="drop",
        )
        for mod in [mod_formula, mod_drop]:
            assert mod.nobs == keep.sum()
            assert_allclose(mod.offset, offset[keep], rtol=1e-15)
            assert_allclose(mod.loglike(res_cc.params), res_cc.llf, rtol=1e-12)
            res = mod.fit(method="bfgs", disp=False)
            assert_allclose(res.params, res_cc.params, rtol=1e-6)

    @pytest.mark.parametrize("how", ["ndarray", "DataFrame", "formula"])
    def test_offset_column(self, how):
        # an offset with a single column is converted to 1-dim
        data = ds.df
        exog_names = ["pared", "public", "gpa"]
        rng = np.random.default_rng(2731)
        offset = rng.normal(size=len(data))
        params = np.array([0.5, 0.1, 0.6, 2.0, 0.7])
        mod_1d = OrderedModel(
            data["apply"], data[exog_names], offset=offset, distr="probit"
        )
        if how == "ndarray":
            offset_col = offset[:, None]
        else:
            offset_col = pd.DataFrame({"offset": offset}, index=data.index)
        if how == "formula":
            formula = "apply ~ pared + public + gpa - 1"
            mod = OrderedModel.from_formula(
                formula, data, offset=offset_col, distr="probit"
            )
            exog_new = data.iloc[:4]
        else:
            mod = OrderedModel(
                data["apply"], data[exog_names], offset=offset_col, distr="probit"
            )
            exog_new = data[exog_names].iloc[:4]
        assert mod.offset.shape == (len(data),)
        assert_allclose(mod.offset, offset, rtol=1e-15)
        assert_allclose(mod.loglike(params), mod_1d.loglike(params), rtol=1e-13)

        exog_4 = data[exog_names].iloc[:4]
        pred = mod_1d.predict(params, exog=exog_4, offset=offset[:4])
        pred_col = mod.predict(params, exog=exog_4, offset=offset_col[:4])
        assert_allclose(pred_col, pred, rtol=1e-13)
        res = mod.fit(method="bfgs", disp=False)
        pred = mod_1d.predict(res.params, exog=exog_4, offset=offset[:4])
        assert_allclose(res.predict(exog_new, offset=offset_col[:4]), pred, rtol=1e-13)

    def test_offset_scalar(self):
        # a scalar offset stays a scalar and is not treated as an array of
        # observations by the missing value handling
        data = ds.df.copy()
        data.loc[data.index[[3, 10]], "gpa"] = np.nan
        keep = data["gpa"].notna().to_numpy()
        exog_names = ["pared", "public", "gpa"]
        params = np.array([0.5, 0.1, 0.6, 2.0, 0.7])
        mod = OrderedModel(
            data["apply"],
            data[exog_names],
            offset=0.5,
            distr="probit",
            missing="drop",
        )
        mod_cc = OrderedModel(
            data["apply"][keep],
            data.loc[keep, exog_names],
            offset=np.full(keep.sum(), 0.5),
            distr="probit",
        )
        assert mod.nobs == keep.sum()
        assert_allclose(mod.loglike(params), mod_cc.loglike(params), rtol=1e-13)

        offset = np.ones((len(data), 2))
        with pytest.raises(ValueError, match="offset is required to have ndim 1"):
            OrderedModel(ds.df["apply"], ds.df[exog_names], offset=offset)
        with pytest.raises(ValueError, match="offset is required to have ndim 1"):
            mod.predict(params, exog=data[exog_names].iloc[:4], offset=offset[:4])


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

    @option_context("future.pandas_predict", True)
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


@pytest.mark.parametrize("distr", ["logit", stats.gumbel_l])
def test_bootstrap_distr(distr):
    # the bootstrap refits use the distribution of the model
    columns = ["pared", "public", "gpa"]
    data = ds.df
    mod = OrderedModel(data["apply"], data[columns], distr=distr)
    res = mod.fit(method="bfgs", disp=False)
    nrep = 3
    seed = 9876
    _, _, params_boot = res.bootstrap(
        nrep=nrep, method="bfgs", rng=np.random.default_rng(seed)
    )

    # refit the same bootstrap samples
    rng = np.random.default_rng(seed)
    endog = np.asarray(mod.endog)
    exog = np.asarray(data[columns], float)
    nobs = len(endog)
    for i in range(nrep):
        idx = rng.integers(nobs, size=nobs)
        mod_i = OrderedModel(endog[idx], exog[idx], distr=distr)
        res_i = mod_i.fit(method="bfgs", disp=False)
        assert_allclose(params_boot[i], res_i.params, rtol=1e-8)


@pytest.mark.parametrize("nrep", [1, 5])
def test_bootstrap_missing_level(nrep):
    # a bootstrap sample without the observations of a rare level raises
    columns = ["pared", "public", "gpa"]
    data = ds.df
    codes = data["apply"].cat.codes.to_numpy().copy()
    # keep two observations in the highest level
    codes[np.flatnonzero(codes == 2)[2:]] = 1
    categories = data["apply"].cat.categories
    endog = pd.Series(
        pd.Categorical.from_codes(codes, categories, ordered=True), index=data.index
    )
    mod = OrderedModel(endog, data[columns], distr="logit")
    res = mod.fit(method="bfgs", disp=False)
    # the first bootstrap sample of this seed has no observation in the
    # highest level
    seed = 0
    rng = np.random.default_rng(seed)
    idx = rng.integers(len(codes), size=len(codes))
    assert_equal(np.unique(codes[idx]), [0, 1])

    msg = "A bootstrap sample has 2 of the 3 levels of endog"
    with pytest.raises(ValueError, match=msg):
        res.bootstrap(nrep=nrep, method="bfgs", rng=np.random.default_rng(seed))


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


@pytest.mark.parametrize(
    "link, distr",
    [("logit", "logit"), ("probit", "probit"), ("cloglog", stats.gumbel_l)],
)
def test_compare_r_robust(link, distr):
    # three levels: robust covariances from R sandwich for ordinal::clm,
    # residuals from PResiduals, see results/generate_results_ordinal.R
    path = Path(__file__).resolve().parent / "results" / "results_ordinal_robust.csv"
    table = pd.read_csv(path)
    res2 = table[table["link"] == link].groupby("stat")["value"].apply(np.asarray)
    data = ds.df
    exog = data[["pared", "public", "gpa"]]
    kwds = {"method": "bfgs", "gtol": 1e-8, "disp": False}
    mod = OrderedModel(data["apply"], exog, distr=distr)

    nobs = len(exog)
    cov_types = {
        "nonrobust": ("nonrobust", None),
        "HC0": ("HC0", None),
        "HC0_scaled": ("HC0", {"scaling_factor": nobs / (nobs - 1)}),
        # both use the correction G / (G - 1) * (n - 1) / (n - k)
        "cluster": ("cluster", {"groups": np.arange(nobs) // 10}),
        "HAC": ("HAC", {"maxlags": 3}),
    }
    for name, (cov_type, cov_kwds) in cov_types.items():
        res = mod.fit(cov_type=cov_type, cov_kwds=cov_kwds, **kwds)
        # limited by the optimizer and the numerical Hessian
        assert_allclose(res.params, res2["params"], rtol=2e-6)
        assert_allclose(res.bse, res2[name], rtol=1e-4, err_msg=name)

    assert_allclose(res.aic, res2["aic"], rtol=1e-10)
    assert_allclose(res.bic, res2["bic"], rtol=1e-10)

    resid = np.asarray(res.resid_prob)
    # rtol for the values, some residuals are close to 0
    assert_allclose(resid[:20], res2["resid_prob"], rtol=1e-5, atol=1e-7)
    stats_prob = [resid.mean(), resid.min(), resid.max(), resid.var(ddof=1)]
    # the mean is about 1e-6
    assert_allclose(stats_prob, res2["resid_prob_stats"], rtol=1e-6, atol=1e-7)

    # the offset is added to the linear predictor as in clm
    mod = OrderedModel(
        data["apply"], exog[["pared", "public"]], offset=0.5 * exog["gpa"], distr=distr
    )
    res = mod.fit(**kwds)
    assert_allclose(res.params, res2["params_offset"], rtol=5e-6)
    assert_allclose(res.bse, res2["bse_offset"], rtol=2e-5)
    assert_allclose(res.llf, res2["llf_offset"], rtol=1e-10)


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


def test_string_endog():
    # string labels are sorted lexicographically by numpy.unique
    data = ds.df
    exog = data[["pared", "public", "gpa"]]
    labels = np.array(["a_unlikely", "b_somewhat", "c_very"])
    endog = labels[data["apply"].cat.codes.to_numpy()]
    mod_cat = OrderedModel(data["apply"], exog, distr="logit")
    params = np.asarray(mod_cat.fit(method="bfgs", disp=False).params)
    for y in [endog, list(endog)]:
        mod = OrderedModel(y, exog, distr="logit")
        assert_equal(mod.labels, labels)
        assert mod.exog_names[3:] == ["a_unlikely/b_somewhat", "b_somewhat/c_very"]
        assert_allclose(mod.loglike(params), mod_cat.loglike(params), rtol=1e-12)


@pytest.mark.parametrize("dtype", [object, "string"])
@pytest.mark.parametrize("exog_type", ["DataFrame", "ndarray"])
def test_string_series_endog(dtype, exog_type):
    # a Series of string labels is sorted lexicographically by numpy.unique
    # as an array of strings
    data = ds.df
    exog = data[["pared", "public", "gpa"]]
    mod_cat = OrderedModel(data["apply"], exog, distr="logit")
    params = np.asarray(mod_cat.fit(method="bfgs", disp=False).params)
    labels = np.array(["a_unlikely", "b_somewhat", "c_very"])
    codes = data["apply"].cat.codes.to_numpy()
    # an index that is not the default one, which endog has to keep
    index = pd.Index(np.arange(5, 5 + 2 * len(data), 2))
    endog = pd.Series(labels[codes], index=index, name="apply", dtype=dtype)
    exog_arg = exog.set_index(index) if exog_type == "DataFrame" else exog.to_numpy()

    mod = OrderedModel(endog, exog_arg, distr="logit")
    assert_equal(np.asarray(mod.labels, dtype=str), labels)
    assert mod.endog_names == "apply"
    assert_equal(mod.endog, codes)
    assert mod.exog_names[-2:] == ["a_unlikely/b_somewhat", "b_somewhat/c_very"]
    assert_allclose(mod.loglike(params), mod_cat.loglike(params), rtol=1e-12)
    res = mod.fit(method="bfgs", disp=False)
    # agreement limited by the convergence tolerance of the optimizer
    assert_allclose(res.params, params, rtol=1e-6)

    endog_nan = endog.copy()
    endog_nan.iloc[3] = None
    with pytest.raises(ValueError, match="NaN in dependent variable"):
        OrderedModel(endog_nan, exog_arg, distr="logit")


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


@pytest.mark.parametrize(
    ("distr", "llf_r", "llnull_r"),
    [
        ("logit", -239.908461556, -249.818740228),
        ("probit", -248.416510522, -262.090710417),
    ],
)
def test_llnull_offset(distr, llf_r, llnull_r):
    # The null model keeps the offset. llnull was the loglikelihood at the
    # thresholds of the observed frequencies, which is not the maximum with
    # an offset. R 4.5.2, MASS 7.3, with the data written to a csv file with
    # 17 digits:
    #   f1 <- polr(y ~ x + offset(off), data = d, method = "logistic")
    #   f0 <- polr(y ~ offset(off), data = d, method = "logistic")
    #   logLik(f1); logLik(f0)  # and method = "probit"
    rng = np.random.default_rng(20261207)
    nobs = 200
    x = rng.normal(size=nobs)
    offset = rng.normal(size=nobs)
    y = np.digitize(0.5 * x + offset + rng.logistic(size=nobs), [-1.5, 0, 1.5])

    mod = OrderedModel(y, x[:, None], offset=offset, distr=distr)
    res = mod.fit(method="bfgs", disp=False)
    assert_allclose(res.llf, llf_r, rtol=1e-8)
    assert_allclose(res.llnull, llnull_r, rtol=1e-8)
    assert_allclose(res.llr, 2 * (llf_r - llnull_r), rtol=1e-6)
    assert_allclose(res.prsquared, 1 - llf_r / llnull_r, rtol=1e-6)

    mod_null = OrderedModel(y, None, offset=offset, distr=distr)
    res_null = mod_null.fit(method="bfgs", disp=False)
    assert_allclose(res.llnull, res_null.llf, rtol=1e-8)


def _ordered_results_at(model, params, cov):
    # results of the model at the given params and covariance
    mlefit = LikelihoodModelResults(model, params, normalized_cov_params=cov)
    return OrderedResults(model, mlefit)


_UCLA_LEVELS = ["unlikely", "somewhat likely", "very likely"]
_UCLA_VARS = ["pared", "public", "gpa"]
# The links of the marginal effects tests. The density of cloglog, unlike
# those of logit and probit, is not symmetric, so that f(t - x b) differs
# from f(x b - t).
_MARGEFF_DISTR = {"logit": "logit", "probit": "probit", "cloglog": stats.gumbel_l}
_MARGEFF_DISTR_PARAMS = [
    pytest.param(distr, id=name) for name, distr in _MARGEFF_DISTR.items()
]


def _ucla_results_polr(distr):
    # OrderedModel at the estimates and the covariance of R's polr, see
    # ordered_margeff_ucla.R. OrderedModel has the thresholds t_0 and
    # log(t_j - t_{j-1}), and the covariance of polr, whose thresholds are
    # t, is transformed by the delta method, which is exact for the delta
    # method standard errors of the marginal effects.
    path = Path(__file__).parent / "results" / "ordered_margeff_ucla_params.csv"
    ref = pd.read_csv(path)
    ref = ref.loc[ref["distr"] == distr]
    coefs = ref["param"].to_numpy()
    cov = ref[[f"cov{i}" for i in range(1, 6)]].to_numpy()
    thresh = coefs[3:]
    jac = np.eye(5)
    jac[4, 3:] = [-1, 1] / np.diff(thresh)
    data = pd.read_csv(Path(__file__).parent / "results" / "ologit_ucla.csv")
    endog = pd.Categorical(data["apply"], categories=_UCLA_LEVELS, ordered=True)
    model = OrderedModel(
        pd.Series(endog, name="apply"), data[_UCLA_VARS], distr=_MARGEFF_DISTR[distr]
    )
    params = np.r_[coefs[:3], thresh[0], np.log(np.diff(thresh))]
    return _ordered_results_at(model, params, jac @ cov @ jac.T)


def _ucla_cases():
    path = Path(__file__).parent / "results" / "ordered_margeff_ucla.csv"
    ref = pd.read_csv(path)
    keys = ["distr", "at", "method", "dummy"]
    return [
        pytest.param(
            dict(zip(keys, key, strict=True)), group, id="-".join(map(str, key))
        )
        for key, group in ref.groupby(keys, sort=False)
    ]


@pytest.mark.parametrize("case, ref", _ucla_cases())
def test_margeff_polr(case, ref):
    # The marginal effects of marginaleffects in R, see ordered_margeff_ucla.R
    res = _ucla_results_polr(case["distr"])
    marg = res.get_margeff(at=case["at"], method=case["method"], dummy=case["dummy"])
    assert marg.margeff.shape == (3, 3)
    rows = [_UCLA_VARS.index(term) for term in ref["term"]]
    cols = ref["level"].to_numpy()
    # rtol: R differentiates gpa by central differences with step 1e-4,
    # and the effects with respect to the parameters by Richardson
    # extrapolation. The changes of the dummies and their standard errors
    # are exact up to that extrapolation. The standard errors of gpa nest
    # the two differences, and agree with those of central differences of
    # the analytic effects here to about 1e-7.
    se_rtol = 1e-8 if case["dummy"] else 5e-6
    assert_allclose(marg.margeff[rows, cols], ref["estimate"], rtol=1e-8)
    assert_allclose(marg.margeff_se[rows, cols], ref["std_error"], rtol=se_rtol)
    if case["method"] == "dydx":
        # the probabilities sum to one, so that the effects sum to zero.
        # atol: zero up to rounding, the effects are about 0.1.
        assert_allclose(marg.margeff.sum(1), 0, atol=1e-12)


@pytest.fixture(scope="module")
def binary_logit():
    # A binary OrderedModel with the logit link is Logit with the constant
    # minus the threshold, P(y = 1) = F(x b - t). The OrderedModel results
    # are at the estimates and covariance of Logit. The regressors are two
    # continuous, a dummy and a count variable.
    rng = np.random.default_rng(7831)
    nobs = 300
    exog = np.column_stack(
        [
            rng.uniform(0.5, 2, size=(nobs, 2)),
            rng.integers(0, 2, size=nobs),
            rng.integers(0, 5, size=nobs),
        ]
    ).astype(float)
    linpred = exog @ [0.4, -0.3, 0.5, 0.1] - 0.3
    endog = (rng.uniform(size=nobs) < 1 / (1 + np.exp(-linpred))).astype(float)
    res_logit = Logit(endog, add_constant(exog, prepend=False)).fit(disp=0, tol=1e-12)
    sign = np.r_[np.ones(4), -1]
    params = np.asarray(res_logit.params) * sign
    cov = np.asarray(res_logit.cov_params()) * np.outer(sign, sign)
    model = OrderedModel(endog, exog, distr="logit")
    return _ordered_results_at(model, params, cov), res_logit


@pytest.mark.parametrize(
    "kwargs",
    [{"at": at} for at in ["overall", "mean", "median", "zero"]]
    + [{"method": method} for method in ["eyex", "dyex", "eydx"]]
    + [{"dummy": True, "count": True}, {"atexog": {0: 1.0}}],
)
def test_margeff_binary_logit(binary_logit, kwargs):
    # The effects on P(y = 1) are those of Logit, those on P(y = 0) have the
    # opposite sign, except for the elasticities
    res, res_logit = binary_logit
    marg = res.get_margeff(**kwargs)
    marg_logit = res_logit.get_margeff(**kwargs)
    assert marg.margeff.shape == (4, 2)
    # rtol: Logit differentiates its analytic effects with complex steps,
    # OrderedModel with finite differences
    assert_allclose(marg.margeff[:, 1], marg_logit.margeff, rtol=1e-10)
    assert_allclose(marg.margeff_se[:, 1], marg_logit.margeff_se, rtol=1e-6)
    if "ey" not in kwargs.get("method", "dydx"):
        assert_allclose(marg.margeff[:, 0], -marg_logit.margeff, rtol=1e-10)
        assert_allclose(marg.margeff_se[:, 0], marg_logit.margeff_se, rtol=1e-6)


@pytest.fixture(scope="module")
def four_levels():
    # four levels, regressors: a continuous, a dummy and a count variable
    rng = np.random.default_rng(8443)
    nobs = 400
    exog = np.column_stack(
        [
            rng.standard_normal(nobs),
            rng.integers(0, 2, size=nobs),
            rng.integers(0, 5, size=nobs),
        ]
    ).astype(float)
    latent = exog @ [0.8, -0.6, 0.3] + rng.logistic(size=nobs)
    endog = np.digitize(latent, [-0.5, 0.8, 2.0])
    return endog, exog


@pytest.mark.parametrize("distr", _MARGEFF_DISTR_PARAMS)
def test_derivative_predict(four_levels, distr):
    # the analytic derivative of the probabilities with respect to params
    from statsmodels.tools.numdiff import approx_fprime

    endog, exog = four_levels
    model = OrderedModel(endog, exog, distr=distr)
    # at the estimates, where no probability is zero up to rounding, which
    # some are for cloglog at other params, so that their log is -inf
    params = np.asarray(model.fit(method="bfgs", disp=0).params)
    for transform in ["dydx", "eydx"]:
        deriv = model._derivative_predict(params, exog, transform)
        assert deriv.shape == (len(endog), 4, 6)

        def func(params, transform=transform):
            prob = model.predict(params, exog)
            return (np.log(prob) if transform == "eydx" else prob).ravel()

        expected = approx_fprime(params, func, centered=True)
        # rtol: central differences. atol: derivatives close to zero have
        # an absolute error of about 1e-10, the largest is about 0.5.
        assert_allclose(deriv.reshape(-1, 6), expected, rtol=1e-6, atol=1e-9)


def _effects_by_differences(model, params, exog, method="dydx", discrete=True):
    # The effects at each row of exog, (nobs, k_vars, k_levels), by central
    # differences of predict, or for discrete=True by the changes of the
    # dummy in column 1 from 0 to 1 and of the count in column 2 from x - 1
    # to x + 1. For method "eydx" the differences are those of log predict.
    h = 1e-6
    out = []
    for col in range(exog.shape[1]):
        lo, hi = exog.copy(), exog.copy()
        if discrete and col == 1:
            lo[:, col], hi[:, col], step = 0, 1, 1
        elif discrete and col == 2:
            lo[:, col] -= 1
            hi[:, col] += 1
            step = 2
        else:
            lo[:, col] -= h
            hi[:, col] += h
            step = 2 * h
        prob_lo, prob_hi = model.predict(params, lo), model.predict(params, hi)
        if method == "eydx":
            prob_lo, prob_hi = np.log(prob_lo), np.log(prob_hi)
        out.append((prob_hi - prob_lo) / step)
    return np.stack(out, axis=1)


@pytest.mark.parametrize(
    "at, method, discrete, atexog",
    [
        ("overall", "dydx", False, False),
        ("overall", "dydx", True, False),
        ("all", "dydx", True, False),
        ("all", "eydx", True, False),
        ("mean", "eydx", True, False),
        ("overall", "dydx", True, True),
        ("overall", "eydx", True, True),
    ],
)
@pytest.mark.parametrize("distr", _MARGEFF_DISTR_PARAMS)
def test_margeff_numerical(four_levels, distr, at, method, discrete, atexog):
    # The effects are the derivatives of the probabilities, or their changes
    # for the dummy and count variables, at each observation, at the mean or
    # averaged over the rows of exog or of a 2-d atexog. Their covariance is
    # J V J' with J the derivative of the effects with respect to params.
    # Both are checked against numerical differences of predict.
    from statsmodels.tools.numdiff import approx_fprime

    endog, exog = four_levels
    res = OrderedModel(endog, exog, distr=distr).fit(method="bfgs", disp=0)
    params = np.asarray(res.params)
    kwargs = {}
    if atexog:
        rng = np.random.default_rng(1234)
        nobs = 50
        exog = np.column_stack(
            [
                rng.standard_normal(nobs),
                rng.integers(0, 2, size=nobs),
                rng.integers(0, 5, size=nobs),
            ]
        ).astype(float)
        kwargs["atexog"] = exog
    elif at == "mean":
        exog = exog.mean(0, keepdims=True)

    def effects(params):
        eff = _effects_by_differences(res.model, params, exog, method, discrete)
        return eff if at == "all" else eff.mean(0)

    marg = res.get_margeff(
        at=at, method=method, dummy=discrete, count=discrete, **kwargs
    )
    # rtol: central differences. atol: the effects at single observations
    # close to zero have a rounding error of about 1e-10, the largest are
    # about 0.3.
    assert_allclose(marg.margeff, effects(params), rtol=1e-7, atol=1e-9)
    if at != "all":
        # epsilon: the effects are themselves differences with step 1e-6,
        # whose rounding error dominates with the default step of about 6e-6
        jac = approx_fprime(
            params, lambda p: effects(p).ravel("F"), epsilon=1e-3, centered=True
        )
        cov = jac @ np.asarray(res.cov_params()) @ jac.T
        # rtol: nested numerical differences. atol: covariances close to
        # zero have an absolute error of about 1e-9, the largest is about
        # 1e-3.
        atol = 1e-5 * np.abs(cov).max()
        assert_allclose(marg.margeff_cov, cov, rtol=1e-4, atol=atol)
        se = np.sqrt(np.diag(cov)).reshape(3, 4, order="F")
        assert_allclose(marg.margeff_se, se, rtol=1e-5)


def test_margeff_summary():
    res = _ucla_results_polr("logit")
    marg = res.get_margeff()
    ynames = [f"apply={level}" for level in _UCLA_LEVELS]
    frame = marg.summary_frame(alpha=0.1)
    assert list(frame.index.get_level_values("endog")) == list(np.repeat(ynames, 3))
    assert list(frame.index.get_level_values("exog")) == _UCLA_VARS * 3
    # the columns of each level are those of its column of the results
    ci_frame = marg.conf_int(0.1)
    expected = np.column_stack(
        [
            a.ravel("F")
            for a in [
                marg.margeff,
                marg.margeff_se,
                marg.tvalues,
                marg.pvalues,
                ci_frame[:, 0],
                ci_frame[:, 1],
            ]
        ]
    )
    assert_allclose(frame.to_numpy(), expected, rtol=1e-12)

    assert_allclose(marg.tvalues, marg.margeff / marg.margeff_se, rtol=1e-12)
    assert_allclose(marg.pvalues, 2 * stats.norm.sf(np.abs(marg.tvalues)), rtol=1e-12)
    ci = marg.conf_int()
    assert ci.shape == (3, 2, 3)
    q = stats.norm.ppf(0.975)
    assert_allclose(ci[:, 0], marg.margeff - q * marg.margeff_se, rtol=1e-12)
    assert_allclose(ci[:, 1], marg.margeff + q * marg.margeff_se, rtol=1e-12)

    # One table per level: a header with the name of the level in its first
    # cell, then one row per variable. The effect is printed with 4 decimals
    # and the other columns with 3, so each is compared with the value
    # rounded to half a unit of the last digit.
    table = marg.summary(alpha=0.1).tables[1].data
    block = len(_UCLA_VARS) + 1
    assert len(table) == len(ynames) * block
    for eq, yname in enumerate(ynames):
        header, *rows = table[eq * block : (eq + 1) * block]
        assert [cell.strip() for cell in header] == [
            yname,
            "dy/dx",
            "std err",
            "z",
            "P>|z|",
            "[0.05",
            "0.95]",
        ]
        assert [row[0].strip() for row in rows] == _UCLA_VARS
        cells = np.asarray([row[1:] for row in rows], dtype=float)
        assert_allclose(cells[:, 0], marg.margeff[:, eq], rtol=0, atol=5e-5)
        assert_allclose(cells[:, 1], marg.margeff_se[:, eq], rtol=0, atol=5e-4)
        assert_allclose(cells[:, 2], marg.tvalues[:, eq], rtol=0, atol=5e-4)
        assert_allclose(cells[:, 3], marg.pvalues[:, eq], rtol=0, atol=5e-4)
        assert_allclose(cells[:, 4:], ci_frame[:, :, eq], rtol=0, atol=5e-4)


def test_margeff_raises():
    data = ds.df
    exog = data[_UCLA_VARS]
    offset = np.linspace(-0.2, 0.2, len(data))
    mod = OrderedModel(data["apply"], exog, offset=offset, distr="logit")
    res = mod.fit(method="bfgs", disp=0)
    with pytest.raises(NotImplementedError, match="Margins with offset"):
        res.get_margeff()
    res = OrderedModel(data["apply"], None, distr="logit").fit(method="bfgs", disp=0)
    with pytest.raises(ValueError, match="without explanatory variables"):
        res.get_margeff()
    marg = _ucla_results_polr("logit").get_margeff(at="all")
    with pytest.raises(ValueError, match="Only margeff are available"):
        marg.summary_frame()


# R 4.6.2, ordinal 2026.7.26, clm(y ~ gdp + unemp) with gradTol=1e-10, where
# y is findInterval(infl, c(2, 5)) and gdp is realgdp of macrodata in millions.
# margeff_se is from marginaleffects 1.0.0, avg_slopes(type="prob"), with gdp
# in trillions and divided by 1e6 for gdp, because its numerical derivatives
# are less accurate in millions.
CLM_LARGE_EXOG = {
    "logit": {
        "params": [-1.069746629e-07, 1.432577953e-01],
        "bse": [4.394523692e-08, 9.285165369e-02],
        "llf": -198.816357823,
        "margeff_se": [
            [6.766042022e-09, 2.858579825e-09, 8.039721842e-09],
            [1.461798471e-02, 4.081504367e-03, 1.682782634e-02],
        ],
    },
    "probit": {
        "params": [-5.861687060e-08, 8.379530772e-02],
        "bse": [2.472441757e-08, 5.448752369e-02],
        "llf": -199.021134328,
        "margeff_se": [
            [6.801056618e-09, 2.116945617e-09, 7.526659962e-09],
            [1.510943883e-02, 3.233286936e-03, 1.665170893e-02],
        ],
    },
}


@pytest.mark.filterwarnings("ignore:Maximum Likelihood optimization failed")
@pytest.mark.parametrize("method", ["newton", "bfgs"])
@pytest.mark.parametrize("distr", ["logit", "probit"])
def test_bse_regressor_large_values(distr, method):
    # The numerical derivatives used steps that did not depend on the units of
    # exog, and the standard errors of GDP in millions were wrong
    data = macrodata.load_pandas().data
    y = np.digitize(data["infl"], [2, 5])
    x = data[["realgdp", "unemp"]] * [1000, 1]
    res = OrderedModel(y, x, distr=distr).fit(method=method, disp=False)
    ref = CLM_LARGE_EXOG[distr]
    assert_allclose(res.llf, ref["llf"], rtol=1e-8)
    assert_allclose(res.params.iloc[:2], ref["params"], rtol=1e-4)
    assert_allclose(res.bse.iloc[:2], ref["bse"], rtol=1e-4)
    # the margins of R are computed with numerical derivatives
    assert_allclose(res.get_margeff().margeff_se, ref["margeff_se"], rtol=2e-4)


@pytest.mark.parametrize("distr", ["probit", "logit"])
def test_rank_deficient_predictors(distr):
    # GH 8730: only the sum of the slopes on identical columns is identified.
    x = np.arange(12.0)
    y = np.array([0, 1, 2, 0, 2, 1, 0, 2, 1, 1, 2, 0])
    with pytest.warns(SpecificationWarning, match="rank deficient"):
        model = OrderedModel(y, np.column_stack((x, x)), distr=distr)
    assert model.df_model == 2
    assert model.df_resid == len(y) - 4
    with pytest.warns(SpecificationWarning, match="rank deficient"):
        OrderedModel(y, pd.DataFrame({"x": x, "duplicate": x}), distr=distr)
    with pytest.warns(SpecificationWarning, match="rank deficient"):
        OrderedModel(y, np.column_stack((x, x)), distr=distr, hasconst=False)

    with warnings.catch_warnings():
        warnings.simplefilter("error", SpecificationWarning)
        OrderedModel(y, np.column_stack((x, x**2)), distr=distr)
        OrderedModel(y, None, offset=x, distr=distr)


def test_rank_deficient_formula_warning_location():
    x = np.arange(12.0)
    data = pd.DataFrame({"y": np.arange(12) % 3, "x": x, "duplicate": x})
    with pytest.warns(SpecificationWarning, match="rank deficient") as caught:
        OrderedModel.from_formula("y ~ x + duplicate", data)
    assert Path(caught[0].filename).resolve() == Path(__file__).resolve()


@pytest.mark.parametrize("weighted", [False, True])
def test_average_prediction_r(weighted):
    # average probabilities by the delta method, avg_predictions of
    # marginaleffects for ordinal::clm, see
    # othermod/tests/results/generate_results_betareg_inference.R
    path = Path(__file__).parent / "results"
    data = pd.read_csv(path / "ologit_ucla.csv")
    ref = pd.read_csv(path / "results_ordinal_prediction.csv")
    ref = ref.loc[ref["case"] == ("weighted" if weighted else "average"), "value"]
    predicted, se, lower, upper = ref.to_numpy().reshape(4, 3)
    endog = pd.Categorical(data["apply"], categories=_UCLA_LEVELS, ordered=True)
    model = OrderedModel(pd.Series(endog), data[_UCLA_VARS], distr="logit")
    res = model.fit(method="bfgs", disp=0, gtol=1e-8)
    # agg_weights are not normalized, those of marginaleffects are
    weights = (data["gpa"] / data["gpa"].mean()).to_numpy() if weighted else None
    pred = res.get_prediction(which="prob", average=True, agg_weights=weights)
    assert_allclose(pred.predicted, predicted, rtol=1e-6)
    # rtol: numerical derivatives of marginaleffects
    assert_allclose(pred.se, se, rtol=1e-5)
    assert_allclose(pred.conf_int(), np.column_stack((lower, upper)), rtol=1e-5)


# The thresholds of MASS::polr with Hess=TRUE, and qnorm for the p-values and
# the 95% confidence intervals, for anes96. R 4.6.2, MASS 7.3-66:
#   d$y <- factor(d$PID, ordered = TRUE)
#   polr(y ~ selfLR + age + educ, data = d, method = "logistic", Hess = TRUE,
#        control = list(reltol = 1e-15, maxit = 2000, ndeps = rep(1e-5, 9)))
# and method = "probit". The columns are coef, std err, z, P>|z|, lower, upper.
POLR_THRESHOLDS = {
    "logit": [
        [3.483690, 0.3473086, 10.03053, 1.119133e-23, 2.802978, 4.164403],
        [4.700468, 0.3573367, 13.15417, 1.610354e-39, 4.000101, 5.400835],
        [5.383048, 0.3682372, 14.61842, 2.143070e-48, 4.661316, 6.104779],
        [5.633172, 0.3731601, 15.09586, 1.724311e-51, 4.901792, 6.364552],
        [6.274032, 0.3853430, 16.28168, 1.331648e-59, 5.518773, 7.029290],
        [7.433074, 0.4054812, 18.33149, 4.640286e-75, 6.638345, 8.227802],
    ],
    "probit": [
        [1.955778, 0.1991852, 9.818893, 9.336349e-23, 1.565382, 2.346174],
        [2.652618, 0.2022512, 13.115459, 2.685524e-39, 2.256213, 3.049023],
        [3.047810, 0.2063795, 14.767989, 2.356405e-49, 2.643313, 3.452306],
        [3.191477, 0.2083511, 15.317788, 5.816299e-53, 2.783117, 3.599838],
        [3.561513, 0.2132758, 16.699098, 1.330603e-62, 3.143500, 3.979526],
        [4.229910, 0.2218416, 19.067255, 4.724670e-81, 3.795109, 4.664712],
    ],
}


def _anes96_model(distr):
    data = anes96.load_pandas().data
    return OrderedModel(data["PID"], data[["selfLR", "age", "educ"]], distr=distr)


@pytest.mark.parametrize("distr", ["logit", "probit"])
def test_threshold_table_polr(distr):
    res = _anes96_model(distr).fit(method="bfgs", disp=False)
    table = res.threshold_table()

    names = ["0.0/1.0", "1.0/2.0", "2.0/3.0", "3.0/4.0", "4.0/5.0", "5.0/6.0"]
    assert table.index.tolist() == names
    columns = ["coef", "std err", "z", "P>|z|", "Conf. Int. Low", "Conf. Int. Upp."]
    assert table.columns.tolist() == columns
    ref = np.array(POLR_THRESHOLDS[distr])
    # rtol: the optimizers and the numerical Hessians
    assert_allclose(table[["coef", "std err", "z"]], ref[:, :3], rtol=1e-5)
    assert_allclose(table[["Conf. Int. Low", "Conf. Int. Upp."]], ref[:, 4:], rtol=1e-5)
    # the relative error of a small p-value is about z**2 times that of z
    assert_allclose(table["P>|z|"], ref[:, 3], rtol=1e-3)

    # only the intervals depend on alpha
    table10 = res.threshold_table(alpha=0.1)
    half = stats.norm.ppf(0.95) * table["std err"]
    assert_allclose(table10["Conf. Int. Low"], table["coef"] - half)
    assert_allclose(table10["Conf. Int. Upp."], table["coef"] + half)


def test_threshold_table_no_exog():
    # Without explanatory variables the model is saturated: the thresholds are
    # the logits of the cumulative frequencies F, with variances
    # 1 / (nobs F (1 - F))
    y = np.repeat([0, 1, 2, 3], [20, 50, 80, 50])
    res = OrderedModel(y, None, distr="logit").fit(method="bfgs", disp=False, gtol=1e-8)
    table = res.threshold_table()

    freq = np.array([20, 70, 150]) / 200
    assert table.index.tolist() == ["0/1", "1/2", "2/3"]
    assert_allclose(table["coef"], np.log(freq / (1 - freq)), rtol=1e-6)
    assert_allclose(table["std err"], 1 / np.sqrt(200 * freq * (1 - freq)), rtol=1e-6)


def test_threshold_table_cov_type_use_t():
    res = _anes96_model("logit").fit(
        method="bfgs", disp=False, cov_type="HC0", use_t=True
    )
    table = res.threshold_table()

    columns = ["coef", "std err", "t", "P>|t|", "Conf. Int. Low", "Conf. Int. Upp."]
    assert table.columns.tolist() == columns
    # the first threshold is a parameter, its row agrees with the summary
    first = res.model.k_vars
    assert_allclose(table["coef"].iloc[0], res.params.iloc[first])
    assert_allclose(table["std err"].iloc[0], res.bse.iloc[first])
    assert_allclose(table["P>|t|"].iloc[0], res.pvalues.iloc[first])
    assert_allclose(table.iloc[0, 4:], res.conf_int().iloc[first])


@pytest.mark.parametrize("alpha", [0, 1, 5])
def test_threshold_table_alpha_raises(alpha):
    res = OrderedModel(np.arange(9) % 3, None).fit(disp=False)
    with pytest.raises(ValueError, match="alpha must be between 0 and 1"):
        res.threshold_table(alpha=alpha)
