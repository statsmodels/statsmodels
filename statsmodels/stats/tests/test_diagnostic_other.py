"""Unit tests for generic score/LM tests and conditional moment tests

Created on Mon Nov 17 08:44:06 2014

Author: Josef Perktold
License: BSD-3

"""

from pathlib import Path

import numpy as np
from numpy.testing import assert_allclose
import pandas as pd
import pytest
from scipy import stats

from statsmodels.discrete.discrete_model import Logit, Poisson
from statsmodels.genmod import families
from statsmodels.genmod.generalized_linear_model import GLM
import statsmodels.genmod.tests.results as genmod_results
from statsmodels.regression.linear_model import OLS, WLS
import statsmodels.stats._diagnostic_other as diao
from statsmodels.stats._diagnostic_other import CMTNewey, CMTTauchen


@pytest.mark.parametrize(
    "case",
    [
        "1d",
        "list-1d",
        "series",
        "dataframe",
        "mean_deriv-1d",
        "mean_deriv-list",
        "mean_deriv-series",
        "both-1d",
    ],
)
def test_lm_test_glm_exog_extra_1d(case):
    # A 1-dim exog_extra is one variable, as a 2-dim column. It was broadcast
    # against the derivative of the mean to an (nobs, nobs) array and gave a
    # wrong statistic, and a Series raised ValueError. A 1-dim or list
    # mean_deriv without exog_extra raised IndexError or AttributeError.
    import pandas as pd

    from statsmodels.genmod import families
    from statsmodels.genmod.generalized_linear_model import GLM

    rng = np.random.default_rng(702163)
    nobs = 100
    exog = np.column_stack((np.ones(nobs), rng.standard_normal(nobs)))
    z = rng.standard_normal((nobs, 2))
    endog = rng.poisson(np.exp(0.2 + 0.3 * exog[:, 1]))
    res = GLM(endog, exog, family=families.Poisson()).fit()
    # derivative of the mean exp(linpred + z0 * b) with respect to b at b = 0
    mean_deriv = res.fittedvalues * z[:, 0]
    exog_extra, deriv = {
        "1d": (z[:, 0], None),
        "list-1d": (z[:, 0].tolist(), None),
        "series": (pd.Series(z[:, 0]), None),
        "dataframe": (pd.DataFrame({"z0": z[:, 0]}), None),
        "mean_deriv-1d": (None, mean_deriv),
        "mean_deriv-list": (None, mean_deriv.tolist()),
        "mean_deriv-series": (None, pd.Series(mean_deriv)),
        "both-1d": (z[:, 1], mean_deriv),
    }[case]
    # the same variables as 2-dim exog_extra, in the order in which they are
    # stacked
    columns = [1, 0] if case == "both-1d" else [0]
    k_extra = len(columns)
    tres = diao.lm_test_glm(res, exog_extra, mean_deriv=deriv)
    tres_column = diao.lm_test_glm(res, z[:, columns])
    attrs = ["c1", "pval1", "c2", "pval2", "c3", "pval3"]
    actual = [getattr(tres, attr) for attr in attrs]
    expected = [getattr(tres_column, attr) for attr in attrs]
    assert_allclose(actual, expected, rtol=1e-10)
    # the nonrobust version is the score test of the Poisson model
    score_test = res.score_test(exog_extra=z[:, :k_extra])
    assert_allclose(tres.c1, score_test.statistic, rtol=1e-10)
    assert_allclose(tres.pval1, score_test.pvalue, rtol=1e-10)


class CheckCMT:

    def test_score(self):
        expected = self.results_score
        for msg, actual in self.res_score():
            # not all cases provide all 3 elements,
            # TODO: fix API, returns of functions
            assert_allclose(
                actual, expected[: np.size(actual)], rtol=1e-13, err_msg=msg
            )

    def test_scorehc0(self):
        expected = self.results_hc0
        for msg, actual in self.res_hc0():
            assert_allclose(
                actual, expected[: np.size(actual)], rtol=1e-13, err_msg=msg
            )

    def test_cmt_generic_pvalues(self):
        # pvalues of conditional_moment_test_generic are the two-sided
        # p-values of the z-tests of the tested moments. They were
        # norm.sf(abs(tvalues)), half of the two-sided p-value.
        moms_obs, cov_moms = self.moms_obs, self.cov_moms
        k = moms_obs.shape[1] - 2
        tres = diao.conditional_moment_test_generic(
            moms_obs[:, k:], cov_moms[k:, :k], moms_obs[:, :k], cov_moms[:k, :k]
        )
        _, pval_newey = CMTNewey(
            self.moms, self.covm, self.moms_deriv, self.weights, self.L
        ).ztest()
        assert_allclose(tres.pvalues, pval_newey, rtol=1e-12)
        for j in range(2):
            # with one tested moment, the z-test is the chisquare test
            tres_j = diao.conditional_moment_test_generic(
                moms_obs[:, k + j : k + j + 1],
                cov_moms[k + j : k + j + 1, :k],
                moms_obs[:, :k],
                cov_moms[:k, :k],
            )
            assert_allclose(tres_j.tvalues**2, tres_j.stat_cmt, rtol=1e-12)
            assert_allclose(tres_j.pvalues, tres_j.pval_cmt, rtol=1e-12)
            assert_allclose(tres.pvalues[j], tres_j.pval_cmt, rtol=1e-12)

    def test_scoreopg(self):
        expected = self.results_opg
        for msg, actual in self.res_opg():
            assert_allclose(
                actual, expected[: np.size(actual)], rtol=1e-13, err_msg=msg
            )


@pytest.mark.parametrize("data", ["pandas", "formula"])
def test_lm_test_glm_pandas_results(data):
    # Results of a model with pandas data return the residuals as a Series,
    # which raised ValueError (multi-dimensional indexing). The test is the
    # same as for the model with the data as ndarrays.
    import pandas as pd

    from statsmodels.formula.api import glm
    from statsmodels.genmod import families
    from statsmodels.genmod.generalized_linear_model import GLM

    rng = np.random.default_rng(613207)
    nobs = 100
    df = pd.DataFrame(
        rng.standard_normal((nobs, 2)),
        columns=["x1", "x2"],
        index=pd.RangeIndex(1000, 1000 + nobs),
    )
    df["y"] = rng.poisson(np.exp(0.2 + 0.3 * df["x1"]))
    exog_extra = rng.standard_normal((nobs, 2))
    family = families.Poisson()
    exog = np.column_stack((np.ones(nobs), df[["x1", "x2"]]))
    res_np = GLM(df["y"].to_numpy(), exog, family=family).fit()
    if data == "pandas":
        exog_df = df[["x1", "x2"]].assign(const=1.0)[["const", "x1", "x2"]]
        res = GLM(df["y"], exog_df, family=family).fit()
    else:
        res = glm("y ~ x1 + x2", data=df, family=family).fit()

    tres = diao.lm_test_glm(res, exog_extra)
    tres_np = diao.lm_test_glm(res_np, exog_extra)
    attrs = ["c1", "pval1", "c2", "pval2", "c3", "pval3"]
    actual = [getattr(tres, attr) for attr in attrs]
    expected = [getattr(tres_np, attr) for attr in attrs]
    assert_allclose(actual, expected, rtol=1e-10)
    # the nonrobust version is the score test of the Poisson model
    score_test = res_np.score_test(exog_extra=exog_extra)
    assert_allclose(tres.c1, score_test.statistic, rtol=1e-10)
    assert_allclose(tres.pval1, score_test.pvalue, rtol=1e-10)


class TestCMTOLS(CheckCMT):

    @classmethod
    def setup_class(cls):

        rs = np.random.RandomState(864259)

        nobs, k_vars = 100, 4
        sig_e = 1
        x0 = rs.randn(nobs, k_vars)
        x0[:, 0] = 1
        y_true = x0.sum(1)
        y = y_true + sig_e * rs.randn(nobs)

        x1 = rs.randn(nobs, 2)
        x = np.column_stack((x0, x1))

        cls.exog_full = x
        cls.exog_add = x1
        cls.res_ols = OLS(y, x0).fit()

        cls.attach_moment_conditions()

        # results from initial run, not reference package (drooped 2 digits)
        cls.results_score = (1.6857659627548, 0.43046770240535, 2)
        cls.results_hc0 = (1.6385932313952, 0.4407415561953, 2)
        cls.results_opg = (1.72226002418488, 0.422684174119544, 2.0)

    @pytest.mark.parametrize("convert", ["list", "series", "column"])
    def test_cm_test_robust_weights_array_like(self, convert):
        # A Series of weights raised ValueError (multi-dimensional indexing),
        # and (nobs, 1) weights an error in the auxiliary regression
        import pandas as pd

        res_ols = self.res_ols
        x0 = res_ols.model.exog
        x1 = self.exog_add
        weights = np.random.default_rng(380154).uniform(0.5, 2, x0.shape[0])
        arg = {
            "list": weights.tolist(),
            "series": pd.Series(weights),
            "column": weights[:, None],
        }[convert]
        tres = diao.cm_test_robust(res_ols.resid, x0, x1, weights=arg)
        # the weighted test is the test of the data transformed by the square
        # root of the weights
        w_sqrt = np.sqrt(weights)
        tres_transformed = diao.cm_test_robust(
            res_ols.resid * w_sqrt, x0 * w_sqrt[:, None], x1 * w_sqrt[:, None]
        )
        assert_allclose(tres, tres_transformed, rtol=1e-10)

    @classmethod
    def attach_moment_conditions(cls):
        # TODO: a better structure ?
        res_ols = cls.res_ols
        # assumes x = column_stack([x0, x1])
        x = cls.exog_full
        # x0 = cls.res_ols.model.exog  # not used here
        x1 = cls.exog_add

        nobs, k_constraints = x1.shape

        # TODO: cleanup after initial copy past
        moms_obs = res_ols.resid[:, None] * x
        moms = moms_obs.sum(0)
        cov_moms = res_ols.mse_resid * x.T.dot(x)  # np.linalg.inv(x.T.dot(x))
        cov_moms *= res_ols.df_resid / nobs

        # weights used for GMM to replicate OLS
        weights = np.linalg.inv(cov_moms)
        # we do not use last two variables
        weights[:, -k_constraints:] = 0
        weights[-k_constraints:, :] = 0

        k_moms = moms.shape[0]
        # TODO: Newey has different versions that all produce the same result
        #       in example
        L = np.eye(k_moms)[-k_constraints:]  # .dot(np.linalg.inv(cov_moms))

        moms_deriv = cov_moms[:, :-k_constraints]

        covm = moms_obs.T.dot(moms_obs)

        # attach
        cls.nobs = nobs
        cls.moms = moms
        cls.moms_obs = moms_obs
        cls.cov_moms = cov_moms
        cls.covm = covm
        cls.moms_deriv = moms_deriv
        cls.weights = weights
        cls.L = L

    def test_ztest(self):
        # z_j**2 is the chisquare statistic of the j-th tested moment alone,
        # and the two-sided p-value is the chisquare p-value with df = 1
        moms, covm, cov_moms = self.moms, self.covm, self.cov_moms
        newey = CMTNewey(moms, covm, self.moms_deriv, self.weights, self.L)
        tauchen = CMTTauchen(
            moms[:-2], cov_moms[:-2, :-2], moms[-2:], cov_moms[-2:, :-2], covm
        )
        stat_newey, pval_newey = newey.ztest()
        stat_tauchen, pval_tauchen = tauchen.ztest()
        for j in range(2):
            newey_j = CMTNewey(
                moms, covm, self.moms_deriv, self.weights, self.L[j : j + 1]
            ).chisquare
            idx = [0, 1, 2, 3, 4 + j]
            tauchen_j = CMTTauchen(
                moms[:-2],
                cov_moms[:-2, :-2],
                moms[4 + j : 5 + j],
                cov_moms[4 + j : 5 + j, :-2],
                covm[np.ix_(idx, idx)],
            ).chisquare
            assert newey_j[2] == 1
            assert tauchen_j[2] == 1
            assert_allclose(stat_newey[j] ** 2, newey_j[0], rtol=1e-12)
            assert_allclose(pval_newey[j], newey_j[1], rtol=1e-12)
            assert_allclose(stat_tauchen[j] ** 2, tauchen_j[0], rtol=1e-12)
            assert_allclose(pval_tauchen[j], tauchen_j[1], rtol=1e-12)
        # both are the z-statistics of the generic conditional moment test
        tres = diao.conditional_moment_test_generic(
            self.moms_obs[:, -2:],
            cov_moms[-2:, :-2],
            self.moms_obs[:, :-2],
            cov_moms[:-2, :-2],
        )
        assert_allclose(stat_newey, tres.tvalues, rtol=1e-12)
        assert_allclose(stat_tauchen, tres.tvalues, rtol=1e-12)

    def test_lm_robust_subset_score_deriv(self):
        # score_deriv is the Hessian, cov_moms for OLS, and with the outer
        # product covm as cov_score the test is the HC0 score test. The
        # deprecated name score_deriv_inv gives the same result.
        moms, covm, cov_moms = self.moms, self.covm, self.cov_moms
        expected = self.results_hc0[:2]
        res = diao.lm_robust_subset(moms[-2:], 2, score_deriv=cov_moms, cov_score=covm)
        assert_allclose(res, expected, rtol=1e-13)
        msg = "score_deriv_inv is deprecated and will be removed in statsmodels 0.18"
        with pytest.warns(FutureWarning, match=msg):
            res = diao.lm_robust_subset(
                moms[-2:], 2, score_deriv_inv=cov_moms, cov_score=covm
            )
        assert_allclose(res, expected, rtol=1e-13)

    @pytest.mark.parametrize("case", ["both", "no score_deriv", "no cov_score"])
    def test_lm_robust_subset_arguments_raise(self, case):
        moms, covm, cov_moms = self.moms, self.covm, self.cov_moms
        kwds, msg = {
            "both": (
                {"score_deriv": cov_moms, "score_deriv_inv": cov_moms, "cov_score": covm},
                "Pass only score_deriv",
            ),
            "no score_deriv": ({"cov_score": covm}, "argument: 'score_deriv'"),
            "no cov_score": ({"score_deriv": cov_moms}, "argument: 'cov_score'"),
        }[case]
        with pytest.raises(TypeError, match=msg):
            diao.lm_robust_subset(moms[-2:], 2, **kwds)

    def res_score(self):
        res_ols = self.res_ols
        nobs = self.nobs
        moms = self.moms
        cov_moms = self.cov_moms
        weights = self.weights
        L = self.L
        x = self.exog_full  # for auxiliary regression only

        res_all = []

        # auxiliary regression
        stat = nobs * OLS(res_ols.resid, x).fit().rsquared
        res_all.append(("ols R2", stat))

        stat = moms.dot(np.linalg.solve(cov_moms, moms))
        res_all.append(("score simple", stat))

        tres = diao.lm_robust(
            moms, np.eye(moms.shape[0])[-2:], np.linalg.inv(cov_moms), cov_moms
        )
        res_all.append(("score mle", tres))

        tres = CMTNewey(moms, cov_moms, cov_moms[:, :-2], weights, L).chisquare
        res_all.append(("Newey", tres))

        tres = CMTTauchen(
            moms[:-2], cov_moms[:-2, :-2], moms[-2:], cov_moms[-2:, :-2], cov_moms
        ).chisquare
        res_all.append(("Tauchen", tres))

        # only the inverse Hessian given: information matrix identity
        tres = diao.lm_robust(
            moms, np.eye(moms.shape[0])[-2:], np.linalg.inv(cov_moms), None
        )
        res_all.append(("score mle Ainv only", tres))

        return res_all

    def res_opg(self):
        res_ols = self.res_ols
        nobs = self.nobs
        moms = self.moms
        moms_obs = self.moms_obs
        covm = self.covm
        weights = self.weights
        L = self.L
        x = self.exog_full

        res_ols2_hc0 = OLS(res_ols.model.endog, x).fit(cov_type="HC0")

        res_all = []

        # auxiliary regression
        ones = np.ones(nobs)
        stat = nobs * OLS(ones, moms_obs).fit().rsquared
        res_all.append(("ols R2", stat))

        tres = res_ols2_hc0.compare_lm_test(res_ols, demean=False)
        res_all.append(("comp_lm uc", tres))

        tres = CMTNewey(moms, covm, covm[:, :-2], weights, L).chisquare
        res_all.append(("Newey", tres))

        tres = CMTTauchen(
            moms[:-2], covm[:-2, :-2], moms[-2:], covm[-2:, :-2], covm
        ).chisquare
        res_all.append(("Tauchen", tres))

        tres = diao.lm_robust_subset(moms[-2:], 2, covm, covm)
        res_all.append(("score subset QMLE", tres))

        tres = diao.lm_robust(
            moms, np.eye(moms.shape[0])[-2:], np.linalg.inv(covm), covm, cov_params=None
        )
        res_all.append(("scoreB QMLE", tres))

        tres = diao.lm_robust(
            moms,
            np.eye(moms.shape[0])[-2:],
            np.linalg.inv(covm),
            None,
            cov_params=np.linalg.inv(covm),
        )
        res_all.append(("scoreV QMLE", tres))

        moms_test, moms_incl = moms_obs[:, -2:], moms_obs[:, :-2]
        # deprecated, the result is unchanged
        with pytest.warns(FutureWarning, match="conditional_moment_test_regression"):
            tres = diao.conditional_moment_test_regression(
                moms_test, mom_incl=moms_incl
            )
        res_all.append(("cmt regression OPG", tres))

        # OPG estimates of the derivatives of the moment conditions
        tres = diao.conditional_moment_test_generic(
            moms_test,
            moms_test.T.dot(moms_incl),
            moms_incl,
            moms_incl.T.dot(moms_incl),
        )
        res_all.append(("cmt OPG", (tres.stat_cmt, tres.pval_cmt)))

        return res_all

    def res_hc0(self):
        res_ols = self.res_ols
        moms = self.moms
        moms_obs = self.moms_obs
        cov_moms = self.cov_moms  # Hessian with scale
        covm = self.covm
        moms_deriv = self.moms_deriv
        weights = self.weights
        L = self.L

        x0 = res_ols.model.exog
        x1 = self.exog_add

        res_all = []

        tres = diao.cm_test_robust(
            resid=res_ols.resid, resid_deriv=x0, instruments=x1, weights=1
        )
        # TODO: extra return and no df in cm_test_robust Wooldridge
        res_all.append(("Wooldridge", tres[:2]))

        tres = CMTNewey(moms, covm, moms_deriv, weights, L).chisquare
        res_all.append(("Newey", tres))

        tres = CMTTauchen(
            moms[:-2], cov_moms[:-2, :-2], moms[-2:], cov_moms[-2:, :-2], covm
        ).chisquare
        res_all.append(("Tauchen", tres))

        tres = diao.lm_robust_subset(moms[-2:], 2, cov_moms, covm)
        res_all.append(("score subset QMLE", tres))

        tres = diao.lm_robust(
            moms, np.eye(moms.shape[0])[-2:], np.linalg.inv(cov_moms), covm
        )
        res_all.append(("scoreB QMLE", tres))

        # need sandwich cov_params V
        Ainv = np.linalg.inv(cov_moms)
        vv = Ainv.dot(covm).dot(Ainv)
        tres = diao.lm_robust(
            moms,
            np.eye(moms.shape[0])[-2:],
            np.linalg.inv(cov_moms),
            None,
            cov_params=vv,
        )
        res_all.append(("scoreV QMLE", tres))

        tres = diao.conditional_moment_test_generic(
            moms_obs[:, -2:], cov_moms[-2:, :-2], moms_obs[:, :-2], cov_moms[:-2, :-2]
        )
        tres_ = (tres.stat_cmt, tres.pval_cmt)
        res_all.append(("cmt", tres_))

        # using unscaled hessian instead of scaled
        x = self.exog_full
        hess_unscaled = x.T.dot(x)
        tres = diao.conditional_moment_test_generic(
            moms_obs[:, -2:],
            hess_unscaled[-2:, :-2],
            moms_obs[:, :-2],
            hess_unscaled[:-2, :-2],
        )  # , covm)
        tres_ = (tres.stat_cmt, tres.pval_cmt)
        res_all.append(("cmt", tres_))

        score_deriv_uu = cov_moms[:-2, :-2]
        score_deriv_cu = cov_moms[-2:, :-2]
        cov_score_cc = covm[-2:, -2:]
        cov_score_cu = covm[-2:, :-2]
        cov_score_uu = covm[:-2, :-2]
        tres = diao.lm_robust_subset_parts(
            moms[-2:],
            2,
            score_deriv_uu,
            score_deriv_cu,
            cov_score_cc,
            cov_score_cu,
            cov_score_uu,
        )

        res_all.append(("score subset_parts QMLE", tres))

        params_deriv = np.eye(x.shape[1], x.shape[1] - 2)
        # params_deriv[[-2, -1], [-2, -1]] = 0
        score = moms
        score_deriv = cov_moms
        cov_score = covm

        tres = diao.lm_robust_reparameterized(
            score, params_deriv, score_deriv, cov_score
        )

        res_all.append(("score reparam QMLE", tres))

        # the default joint variance of the moments given explicitly, with the
        # tested moments first
        idx = [4, 5, 0, 1, 2, 3]
        tres = diao.conditional_moment_test_generic(
            moms_obs[:, -2:],
            cov_moms[-2:, :-2],
            moms_obs[:, :-2],
            cov_moms[:-2, :-2],
            var_mom_all=covm[np.ix_(idx, idx)],
        )
        res_all.append(("cmt var_mom_all", (tres.stat_cmt, tres.pval_cmt)))

        return res_all


def test_cm_test_robust_weights():
    # With WLS weights, the test is the unweighted test of the regression
    # transformed by the square root of the weights. Reference: Boos' robust
    # score test for the last two parameters, computed from the score and
    # the Hessian of the transformed regression.
    rng = np.random.default_rng(204718)
    nobs = 100
    x0 = np.column_stack((np.ones(nobs), rng.standard_normal((nobs, 2))))
    x1 = rng.standard_normal((nobs, 2))
    weights = rng.uniform(0.5, 2, nobs)
    endog = x0.sum(1) + rng.standard_normal(nobs) / np.sqrt(weights)
    resid = WLS(endog, x0, weights=weights).fit().resid

    w_sqrt = np.sqrt(weights)
    exog = np.column_stack((x0, x1)) * w_sqrt[:, None]
    score_obs = (resid * w_sqrt)[:, None] * exog
    hess = exog.T @ exog
    proj = np.column_stack(
        (-hess[-2:, :-2] @ np.linalg.inv(hess[:-2, :-2]), np.eye(2))
    )
    score = proj @ score_obs.sum(0)
    cov_score = proj @ score_obs.T @ score_obs @ proj.T
    stat_ref = score @ np.linalg.solve(cov_score, score)

    stat, pval, stat2 = diao.cm_test_robust(resid, x0, x1, weights=weights)
    assert_allclose(stat, stat_ref, rtol=1e-10)
    assert_allclose(pval, stats.chi2.sf(stat_ref, 2), rtol=1e-10)
    assert_allclose(stat2, stat_ref, rtol=1e-10)

    # a constant weight does not change the test
    res_const = diao.cm_test_robust(resid, x0, x1, weights=3.0)
    res_one = diao.cm_test_robust(resid, x0, x1)
    assert_allclose(res_const, res_one, rtol=1e-12)


def test_conditional_moment_test_generic_no_mom_incl():
    # Without mom_incl, there is no correction for the estimation of the
    # parameters: the variance of the tested moments is their outer product
    # or var_mom_all, and the statistic is mom_sum' var^{-1} mom_sum.
    rng = np.random.default_rng(518302)
    nobs = 50
    mom_test = rng.standard_normal((nobs, 2)) + [0.3, 0.0]
    mom_sum = mom_test.sum(0)

    res = diao.conditional_moment_test_generic(mom_test, None, None, None)
    # OPG: explained sum of squares of the regression of ones on the moments
    fitted = mom_test @ np.linalg.lstsq(mom_test, np.ones(nobs), rcond=None)[0]
    ess = fitted @ fitted
    assert_allclose(res.var_cm, mom_test.T @ mom_test, rtol=1e-13)
    assert_allclose(res.stat_cmt, ess, rtol=1e-10)
    assert_allclose(res.pval_cmt, stats.chi2.sf(ess, 2), rtol=1e-10)
    se = np.sqrt([mom_test[:, 0] @ mom_test[:, 0], mom_test[:, 1] @ mom_test[:, 1]])
    assert_allclose(res.tvalues, mom_sum / se, rtol=1e-12)

    var = nobs * np.array([[2.0, 0.5], [0.5, 1.0]])
    res = diao.conditional_moment_test_generic(
        mom_test, None, None, None, var_mom_all=var
    )
    stat = mom_sum @ np.linalg.solve(var, mom_sum)
    assert_allclose(res.var_cm, var, rtol=1e-13)
    assert_allclose(res.stat_cmt, stat, rtol=1e-12)
    assert_allclose(res.pval_cmt, stats.chi2.sf(stat, 2), rtol=1e-12)
    assert_allclose(
        res.tvalues, mom_sum / np.sqrt(nobs * np.array([2.0, 1.0])), rtol=1e-12
    )


@pytest.mark.parametrize("cov_type", ["OPG", "HC0"])
def test_conditional_moment_test_regression_no_mom_incl(cov_type):
    rng = np.random.default_rng(518302)
    nobs = 50
    mom_test = rng.standard_normal((nobs, 2)) + [0.3, 0.0]
    ones = np.ones(nobs)
    params = np.linalg.lstsq(mom_test, ones, rcond=None)[0]
    fitted = mom_test @ params
    if cov_type == "OPG":
        # nobs times the uncentered R-squared of regressing ones on moments
        stat = fitted @ fitted
    else:
        # Wald test that all parameters of this regression are zero with the
        # HC0 covariance of the parameters
        resid = ones - fitted
        xtx_inv = np.linalg.inv(mom_test.T @ mom_test)
        cov = xtx_inv @ (mom_test.T * resid**2) @ mom_test @ xtx_inv
        stat = params @ np.linalg.solve(cov, params)
    # deprecated, the result is unchanged
    msg = "conditional_moment_test_regression is deprecated and will be removed"
    with pytest.warns(FutureWarning, match=msg):
        res = diao.conditional_moment_test_regression(mom_test, cov_type=cov_type)
    assert_allclose(res[0], stat, rtol=1e-10)
    assert_allclose(res[1], stats.chi2.sf(stat, 2), rtol=1e-10)


class TestLMTestGLM:
    # Reference: the score test in terms of the quasi-score and the expected
    # information of the GLM for exog extended by exog_extra, with
    # dmu = dmu / dlinpred and v the variance function at the fitted mean
    #   score_i = dmu_i / v_i * (y_i - mu_i) * [x_i, z_i]
    #   hess = sum_i dmu_i**2 / v_i * [x_i, z_i]' [x_i, z_i]
    #   c1 = score' hess^{-1} score
    #   c2 = c1 / (pearson_chi2 / nobs)
    #   c3 = Boos' robust score test with the outer product of score_i

    @classmethod
    def setup_class(cls):
        rng = np.random.default_rng(97531)
        nobs = 200
        x = np.column_stack((np.ones(nobs), rng.standard_normal((nobs, 2))))
        z = rng.standard_normal((nobs, 2))
        linpred = 0.2 + 0.3 * x[:, 1] - 0.2 * x[:, 2] + 0.15 * z[:, 0]
        y_count = rng.poisson(np.exp(linpred))
        y_binary = (rng.uniform(size=nobs) < stats.norm.cdf(linpred)).astype(float)
        probit = families.Binomial(families.links.Probit())
        cls.exog_extra = z
        cls.results = {
            "glm-poisson": GLM(y_count, x, family=families.Poisson()).fit(),
            "glm-probit": GLM(y_binary, x, family=probit).fit(),
            "discrete-poisson": Poisson(y_count, x).fit(disp=0),
            "discrete-logit": Logit(y_binary, x).fit(disp=0),
        }

    @staticmethod
    def score_test_reference(res, exog_extra):
        model = res.model
        family = model.family
        linpred = model.exog @ np.asarray(res.params)
        mu = family.link.inverse(linpred)
        dmu = family.link.inverse_deriv(linpred)
        var = family.variance(mu)
        exog = np.column_stack((model.exog, exog_extra))
        nobs, k_extra = exog_extra.shape
        score_obs = (dmu / var * (model.endog - mu))[:, None] * exog
        hess = (exog.T * (dmu**2 / var)) @ exog
        score = score_obs.sum(0)
        c1 = score @ np.linalg.solve(hess, score)
        pearson_chi2 = ((model.endog - mu) ** 2 / var).sum()
        c2 = c1 / (pearson_chi2 / nobs)
        proj = np.column_stack(
            (
                -hess[-k_extra:, :-k_extra] @ np.linalg.inv(hess[:-k_extra, :-k_extra]),
                np.eye(k_extra),
            )
        )
        score_c = proj @ score
        cov_score_c = proj @ score_obs.T @ score_obs @ proj.T
        c3 = score_c @ np.linalg.solve(cov_score_c, score_c)
        return np.array([c1, c2, c3]), dmu

    @staticmethod
    def check(tres, ref, k_extra):
        assert isinstance(tres, diao.TestResults)
        assert_allclose([tres.c1, tres.c2, tres.c3], ref, rtol=1e-10)
        pvals = [tres.pval1, tres.pval2, tres.pval3]
        assert_allclose(pvals, stats.chi2.sf(ref, k_extra), rtol=1e-10)

    @pytest.mark.parametrize(
        "case", ["glm-poisson", "glm-probit", "discrete-poisson", "discrete-logit"]
    )
    def test_exog_extra(self, case):
        res = self.results[case]
        ref, _ = self.score_test_reference(res, self.exog_extra)
        self.check(diao.lm_test_glm(res, self.exog_extra), ref, 2)

    @pytest.mark.parametrize("case", ["glm-poisson", "glm-probit"])
    def test_mean_deriv(self, case):
        # the derivative of the mean with respect to the parameters of
        # exog_extra is dmu * exog_extra, so mean_deriv=dmu * exog_extra is
        # the same test as exog_extra
        res = self.results[case]
        z = self.exog_extra
        ref, dmu = self.score_test_reference(res, z)
        tres = diao.lm_test_glm(res, None, mean_deriv=dmu[:, None] * z)
        self.check(tres, ref, 2)
        # exog_extra and mean_deriv together are stacked
        tres = diao.lm_test_glm(res, z[:, :1], mean_deriv=dmu[:, None] * z[:, 1:])
        self.check(tres, ref, 2)

    def test_no_extra_raises(self):
        with pytest.raises(ValueError, match="either exog_extra or mean_deriv"):
            diao.lm_test_glm(self.results["glm-poisson"], None)

    @pytest.mark.parametrize("weights", ["freq_weights", "var_weights"])
    def test_weights_raise(self, weights):
        # The auxiliary regressions ignored the weights, e.g. frequency weights
        # gave other statistics than the data with each observation repeated
        # as often as its weight.
        model = self.results["glm-poisson"].model
        w = np.random.default_rng(80531).integers(1, 4, model.endog.shape[0])
        kwds = {weights: w}
        res = GLM(model.endog, model.exog, family=families.Poisson(), **kwds).fit()
        with pytest.raises(NotImplementedError, match=f"models with {weights}"):
            diao.lm_test_glm(res, self.exog_extra)

    def test_summary(self):
        # nothing independent exists for the text, the rows show the attributes
        tres = diao.lm_test_glm(self.results["glm-poisson"], self.exog_extra)
        summ = tres.summary()
        rows = [
            ("nonrobust", tres.c1, tres.pval1),
            ("dispersed", tres.c2, tres.pval2),
            ("HC", tres.c3, tres.pval3),
        ]
        for name, stat, pval in rows:
            assert f"{name:<12}  statistic = {stat:6.4f}  pvalue = {pval:6.5f}" in summ
        assert summ.startswith("Specification Test (LM, score)\n")
        assert summ.endswith("test is not robust to correlation across observations")


def test_conditional_moment_test_generic_invalid_cov_type_raises():
    mom_test = np.eye(2)
    mom_test_deriv = np.eye(2)
    with pytest.raises(ValueError, match="cov_type"):
        diao.conditional_moment_test_generic(
            mom_test, mom_test_deriv, None, None, cov_type="not-a-cov-type"
        )


# Reference values from results/generate_results_score_moment_tests.R (R 4.6.2)
# for adding ptl, ht and ui to age, lwt and smoke in the birth weight data.
# "rao" and "rao_dispersion" are anova(test="Rao"), "robust" and "robust_single"
# (each variable alone) are mmmgee::mmmgee.test with one observation per cluster.
RESULTS_LBW_SCORE = {
    "poisson": {
        "rao": (2.80705839903555, 0.422339296601772),
        "rao_dispersion": (2.11593743684491, 0.54869524647044),
        "robust": (2.33117644362523, 0.506574652519414),
        "robust_single": [0.427062203830637, 1.53467400076847, 0.229286206022825],
    },
    "probit": {
        "rao": (15.3910692454542, 0.00151119136912003),
        "rao_dispersion": (15.6151476441517, 0.00135974491562763),
        "robust": (10.9486423943901, 0.012006851921916),
        "robust_single": [4.28241234469411, 4.43704898729238, 2.52677459440446],
    },
}


@pytest.fixture(scope="module", params=["poisson", "probit"])
def lbw_moments(request):
    """Restricted GLM with the moments of included and omitted variables"""
    path = Path(genmod_results.__file__).parent / "stata_lbw_glm.csv"
    data = pd.read_csv(path)
    if request.param == "poisson":
        endog, family = data["ftv"], families.Poisson()
    else:
        endog, family = data["low"], families.Binomial(families.links.Probit())
    exog = np.column_stack((np.ones(len(data)), data[["age", "lwt", "smoke"]]))
    extra = data[["ptl", "ht", "ui"]].to_numpy(dtype=float)
    res = GLM(endog.to_numpy(dtype=float), exog, family=family).fit(tol=1e-14)
    dmu = family.link.inverse_deriv(res.predict(which="linear"))[:, None]
    weights = 1 / family.variance(res.fittedvalues)
    return RESULTS_LBW_SCORE[request.param], res, extra, dmu, weights


def test_lm_test_glm_r(lbw_moments):
    expected, res, extra, _, _ = lbw_moments
    tres = diao.lm_test_glm(res, extra)
    # rtol: glm in R uses the weights of the iteration before the last
    assert_allclose((tres.c1, tres.pval1), expected["rao"], rtol=5e-7)
    assert_allclose((tres.c2, tres.pval2), expected["rao_dispersion"], rtol=5e-7)
    assert_allclose((tres.c3, tres.pval3), expected["robust"], rtol=1e-9)


def test_cm_test_robust_r(lbw_moments):
    expected, res, extra, dmu, weights = lbw_moments
    resid = res.resid_response
    exog = res.model.exog
    stat, pval, stat2 = diao.cm_test_robust(
        resid, dmu * exog, dmu * extra, weights=weights
    )
    assert_allclose((stat, pval), expected["robust"], rtol=1e-9)
    assert_allclose(stat2, expected["robust"][0], rtol=1e-9)
    for j, stat_j in enumerate(expected["robust_single"]):
        res_j = diao.cm_test_robust(
            resid, dmu * exog, dmu * extra[:, [j]], weights=weights
        )
        assert_allclose(res_j[0], stat_j, rtol=1e-9)


def _moment_tests(mom_incl, mom_test, incl_deriv, test_deriv):
    """Joint chisquare tests and z-tests of the three implementations"""
    k_incl, k_test = mom_incl.shape[1], mom_test.shape[1]
    moms_obs = np.column_stack((mom_incl, mom_test))
    moms = moms_obs.sum(0)
    cov_moms = moms_obs.T @ moms_obs
    generic = diao.conditional_moment_test_generic(
        mom_test, test_deriv, mom_incl, incl_deriv
    )
    # exactly identified GMM, the moments under test have weight zero
    weights = np.zeros((k_incl + k_test, k_incl + k_test))
    weights[:k_incl, :k_incl] = np.linalg.inv(incl_deriv)
    newey = CMTNewey(
        moms,
        cov_moms,
        np.vstack((incl_deriv, test_deriv)),
        weights,
        np.eye(k_incl + k_test)[k_incl:],
    )
    tauchen = CMTTauchen(
        moms[:k_incl], incl_deriv, moms[k_incl:], test_deriv, cov_moms
    )
    return {
        "generic": (
            (generic.stat_cmt, generic.pval_cmt),
            (generic.tvalues, generic.pvalues),
        ),
        "newey": (newey.chisquare[:2], newey.ztest()),
        "tauchen": (tauchen.chisquare[:2], tauchen.ztest()),
    }


@pytest.mark.parametrize("method", ["generic", "newey", "tauchen"])
def test_moment_test_omitted_variables_r(lbw_moments, method):
    # the score of the omitted variables is the tested moment, the derivatives
    # are the expected information and the covariance is the outer product
    expected, res, extra, dmu, weights = lbw_moments
    mom_incl = (res.resid_response * weights)[:, None] * dmu * res.model.exog
    mom_test = (res.resid_response * weights)[:, None] * dmu * extra
    dmu_exog = dmu * weights[:, None] * dmu * res.model.exog
    chi2, ztest = _moment_tests(
        mom_incl, mom_test, res.model.exog.T @ dmu_exog, extra.T @ dmu_exog
    )[method]
    assert_allclose(chi2, expected["robust"], rtol=1e-8)
    chi2_single = np.array(expected["robust_single"])
    assert_allclose(ztest[0] ** 2, chi2_single, rtol=1e-8)
    assert_allclose(ztest[1], stats.chi2.sf(chi2_single, 1), rtol=1e-8)


@pytest.mark.parametrize("lbw_moments", ["probit"], indirect=True)
@pytest.mark.parametrize("method", ["generic", "newey", "tauchen"])
def test_moment_test_probit_normality_gretl(lbw_moments, method):
    # Normality test after probit in gretl, modtest --normality, see
    # results/generate_results_probit_normality.inp. The tested moments are
    # the generalized residual times the square and the cube of the linear
    # predictor. In the OPG version, all derivatives are outer products.
    _, res, _, dmu, weights = lbw_moments
    linpred = res.predict(which="linear")
    gen_resid = (res.resid_response * weights)[:, None] * dmu
    mom_incl = gen_resid * res.model.exog
    mom_test = gen_resid * np.column_stack((linpred**2, linpred**3))
    chi2, _ = _moment_tests(
        mom_incl, mom_test, mom_incl.T @ mom_incl, mom_test.T @ mom_incl
    )[method]
    assert_allclose(chi2, (2.45679428086796, 0.292761457308785), rtol=1e-7)
