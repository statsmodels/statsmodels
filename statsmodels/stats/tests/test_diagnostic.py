"""Tests for Regression Diagnostics and Specification Tests

Created on Thu Feb 09 13:19:47 2012

Author: Josef Perktold
License: BSD-3

currently all tests are against R

"""

import json
from pathlib import Path
import warnings

import numpy as np
from numpy.testing import (
    assert_,
    assert_allclose,
    assert_almost_equal,
    assert_array_equal,
    assert_equal,
)
import pandas as pd
from pandas.testing import assert_frame_equal
import pytest
from scipy import stats

from statsmodels.datasets import longley, macrodata, randhie, sunspots
from statsmodels.discrete.count_model import ZeroInflatedPoisson
from statsmodels.discrete.discrete_model import (
    Logit,
    NegativeBinomial,
    Poisson,
    Probit,
)
from statsmodels.regression.linear_model import GLS, GLSAR, OLS, WLS
import statsmodels.stats.diagnostic as smsdia
import statsmodels.stats.outliers_influence as oi
import statsmodels.stats.sandwich_covariance as sw
from statsmodels.stats.tests.results.results_diagnostics import r_values
from statsmodels.tools.sm_exceptions import SingularMatrixWarning, ValueWarning
from statsmodels.tools.tools import Bunch, add_constant
from statsmodels.tsa.ar_model import AutoReg
from statsmodels.tsa.ardl import ARDL
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.stattools import acf

cur_dir = Path(__file__).parent.resolve()


@pytest.fixture(scope="module")
def diagnostic_data():
    rs = np.random.RandomState(93674328)
    e = rs.standard_normal(500)
    x = rs.standard_normal((500, 3))
    y = x.sum(1) + e
    c = np.ones_like(y)
    data = pd.DataFrame(np.c_[y, c, x], columns=["y", "c", "x1", "x2", "x3"])

    return data


def compare_to_reference(sp, sp_dict, decimal=(12, 12)):
    assert_allclose(
        sp[0],
        sp_dict["statistic"],
        atol=10 ** -decimal[0],
        rtol=10 ** -decimal[0],
    )
    assert_allclose(
        sp[1],
        sp_dict["pvalue"],
        atol=10 ** -decimal[1],
        rtol=10 ** -decimal[0],
    )


def _pt_reference(actual, predicted):
    # Independent re-derivation of the Pesaran-Timmermann (1992) statistic.
    #
    # p_hat_y and p_hat_z are independent sample proportions, so the exact
    # variance of the product p_hat_y * p_hat_z (needed for Var(p_hat_star))
    # is, for independent A, B:
    #   Var(A * B) = Var(A) Var(B) + Var(A) E[B]^2 + Var(B) E[A]^2
    # Expanding p_hat_star = p_hat_y * p_hat_z + (1 - p_hat_y)(1 - p_hat_z)
    # in terms of this identity gives the delta-method terms (as used for
    # v_hat) plus an exact O(1/nobs**2) cross term of
    # 4 * Var(p_hat_y) * Var(p_hat_z) that the delta method alone omits.
    actual = np.asarray(actual)
    predicted = np.asarray(predicted)
    realized_pos = (actual > 0).astype(float)
    predicted_pos = (predicted > 0).astype(float)
    nobs = actual.shape[0]
    p_y = realized_pos.mean()
    p_z = predicted_pos.mean()
    p_hat = np.mean(realized_pos == predicted_pos)
    p_ind = p_y * p_z + (1 - p_y) * (1 - p_z)
    v_hat = p_ind * (1 - p_ind) / nobs
    w_hat = (
        ((2 * p_y - 1) ** 2) * p_z * (1 - p_z) + ((2 * p_z - 1) ** 2) * p_y * (1 - p_y)
    ) / nobs
    #     w_hat = (
    #         ((2 * p_y - 1) ** 2) * var_p_z
    #         + ((2 * p_z - 1) ** 2) * var_p_y
    #         + 4 * var_p_y * var_p_z
    #     )
    variance = v_hat - w_hat
    stat = (p_hat - p_ind) / np.sqrt(variance)
    return stat, 2 * stats.norm.sf(np.abs(stat))


def test_gq():
    d = macrodata.load().data

    realinv = d["realinv"]
    realgdp = d["realgdp"]
    realint = d["realint"]
    endog = realinv
    exog = add_constant(np.c_[realgdp, realint])

    # goldfeld-quandt
    het_gq_greater = dict(
        statistic=13.20512768685082,
        df1=99,
        df2=98,
        pvalue=1.246141976112324e-30,
        distr="f",
    )

    gq = smsdia.het_goldfeldquandt(endog, exog, split=0.5, result_object=False)
    compare_to_reference(gq, het_gq_greater, decimal=(12, 12))
    assert_equal(gq[-1], "increasing")


class TestDiagnosticG:
    @classmethod
    def setup_class(cls):
        d = macrodata.load_pandas().data
        # growth rates
        gs_l_realinv = 400 * np.diff(np.log(d["realinv"].values))
        gs_l_realgdp = 400 * np.diff(np.log(d["realgdp"].values))
        lint = d["realint"][:-1].values
        tbilrate = d["tbilrate"][:-1].values

        endogg = gs_l_realinv
        exogg = add_constant(np.c_[gs_l_realgdp, lint])
        exogg2 = add_constant(np.c_[gs_l_realgdp, tbilrate])
        exogg3 = add_constant(np.c_[gs_l_realgdp])

        res_ols = OLS(endogg, exogg).fit()
        res_ols2 = OLS(endogg, exogg2).fit()

        res_ols3 = OLS(endogg, exogg3).fit()

        cls.res = res_ols
        cls.res2 = res_ols2
        cls.res3 = res_ols3
        cls.endog = cls.res.model.endog
        cls.exog = cls.res.model.exog

    def test_basic(self):
        # mainly to check I got the right regression
        # > mkarray(fm$coefficients, "params")
        params = np.array([-9.48167277465485, 4.3742216647032, -0.613996969478989])

        assert_almost_equal(self.res.params, params, decimal=12)

    def test_hac(self):
        res = self.res
        # > nw = NeweyWest(fm, lag = 4, prewhite = FALSE, verbose=TRUE)
        # > nw2 = NeweyWest(fm, lag=10, prewhite = FALSE, verbose=TRUE)

        # > mkarray(nw, "cov_hac_4")
        cov_hac_4 = np.array(
            [
                1.385551290884014,
                -0.3133096102522685,
                -0.0597207976835705,
                -0.3133096102522685,
                0.1081011690351306,
                0.000389440793564336,
                -0.0597207976835705,
                0.000389440793564339,
                0.0862118527405036,
            ]
        ).reshape((3, 3), order="F")

        # > mkarray(nw2, "cov_hac_10")
        cov_hac_10 = np.array(
            [
                1.257386180080192,
                -0.2871560199899846,
                -0.03958300024627573,
                -0.2871560199899845,
                0.1049107028987101,
                0.0003896205316866944,
                -0.03958300024627578,
                0.0003896205316866961,
                0.0985539340694839,
            ]
        ).reshape((3, 3), order="F")

        cov = sw.cov_hac_simple(res, nlags=4, use_correction=False)
        bse_hac = sw.se_cov(cov)
        assert_almost_equal(cov, cov_hac_4, decimal=12)
        assert_almost_equal(bse_hac, np.sqrt(np.diag(cov)), decimal=12)

        cov = sw.cov_hac_simple(res, nlags=10, use_correction=False)
        bse_hac = sw.se_cov(cov)
        assert_almost_equal(cov, cov_hac_10, decimal=12)
        assert_almost_equal(bse_hac, np.sqrt(np.diag(cov)), decimal=12)

    def test_het_goldfeldquandt(self):
        # TODO: test options missing

        # > gq = gqtest(fm, alternative='greater')
        # > mkhtest_f(gq, 'het_gq_greater', 'f')
        het_gq_greater = dict(
            statistic=0.5313259064778423,
            pvalue=0.9990217851193723,
            parameters=(98, 98),
            distr="f",
        )

        # > gq = gqtest(fm, alternative='less')
        # > mkhtest_f(gq, 'het_gq_less', 'f')
        het_gq_less = dict(
            statistic=0.5313259064778423,
            pvalue=0.000978214880627621,
            parameters=(98, 98),
            distr="f",
        )

        # > gq = gqtest(fm, alternative='two.sided')
        # > mkhtest_f(gq, 'het_gq_two_sided', 'f')
        het_gq_two_sided = dict(
            statistic=0.5313259064778423,
            pvalue=0.001956429761255241,
            parameters=(98, 98),
            distr="f",
        )

        # > gq = gqtest(fm, fraction=0.1, alternative='two.sided')
        # > mkhtest_f(gq, 'het_gq_two_sided_01', 'f')
        het_gq_two_sided_01 = dict(
            statistic=0.5006976835928314,
            pvalue=0.001387126702579789,
            parameters=(88, 87),
            distr="f",
        )

        endogg, exogg = self.endog, self.exog
        # tests
        gq = smsdia.het_goldfeldquandt(endogg, exogg, split=0.5, result_object=False)
        compare_to_reference(gq, het_gq_greater, decimal=(12, 12))
        assert_equal(gq[-1], "increasing")

        gq = smsdia.het_goldfeldquandt(
            endogg, exogg, split=0.5, alternative="decreasing", result_object=False
        )
        compare_to_reference(gq, het_gq_less, decimal=(12, 12))
        assert_equal(gq[-1], "decreasing")

        gq = smsdia.het_goldfeldquandt(
            endogg, exogg, split=0.5, alternative="two-sided", result_object=False
        )
        compare_to_reference(gq, het_gq_two_sided, decimal=(12, 12))
        assert_equal(gq[-1], "two-sided")

        # TODO: forcing the same split as R 202-90-90-1=21
        gq = smsdia.het_goldfeldquandt(
            endogg,
            exogg,
            split=90,
            drop=21,
            alternative="two-sided",
            result_object=False,
        )
        compare_to_reference(gq, het_gq_two_sided_01, decimal=(12, 12))
        assert_equal(gq[-1], "two-sided")
        # TODO other options ???

    def test_het_goldfeldquandt_unequal_df(self):
        # > gq = gqtest(fm, point=80, alternative='greater')  # df1 = 119, df2 = 77
        # > gq = gqtest(fm, point=80, alternative='less')
        res = smsdia.het_goldfeldquandt(
            self.endog, self.exog, split=80, result_object=True
        )
        assert_allclose(res.fval, 0.65566048877998839, rtol=1e-10)
        assert_allclose(res.pval, 0.98095490518697237, rtol=1e-10)
        res = smsdia.het_goldfeldquandt(
            self.endog,
            self.exog,
            split=80,
            alternative="decreasing",
            result_object=True,
        )
        assert_allclose(res.pval, 0.019045094813027602, rtol=1e-10)
        # > gq = gqtest(fm, point=80, alternative='two.sided')
        res = smsdia.het_goldfeldquandt(
            self.endog,
            self.exog,
            split=80,
            alternative="two-sided",
            result_object=True,
        )
        assert_allclose(res.pval, 0.038090189626055204, rtol=1e-10)

    @pytest.mark.parametrize("split", [30, 80, 101, 140])
    def test_het_goldfeldquandt_alternatives(self, split):
        # The one-sided p-values add to one and the two-sided p-value is twice
        # the smaller one, also if the subsamples have different degrees of
        # freedom.
        pval = {
            alt: smsdia.het_goldfeldquandt(
                self.endog,
                self.exog,
                split=split,
                alternative=alt,
                result_object=True,
            ).pval
            for alt in ("increasing", "decreasing", "two-sided")
        }
        assert_allclose(pval["increasing"] + pval["decreasing"], 1.0, rtol=1e-12)
        smaller = min(pval["increasing"], pval["decreasing"])
        assert_allclose(pval["two-sided"], 2 * smaller, rtol=1e-12)

    @pytest.mark.parametrize(
        "alternative, r_pvalue",
        [
            ("increasing", 0.77672571648176514),
            ("decreasing", 0.22327428351823492),
            ("two-sided", 0.44654856703646983),
        ],
    )
    def test_het_goldfeldquandt_idx(self, alternative, r_pvalue):
        # The observations are sorted by the second column of exog (ggdp,
        # which has no ties) before the sample is split.
        # > fm = lm(ginv ~ ggdp + lint)
        # > gq = gqtest(fm, order.by = ~ggdp, alternative = "greater")
        # > gq = gqtest(fm, order.by = ~ggdp, alternative = "less")
        # > gq = gqtest(fm, order.by = ~ggdp, alternative = "two.sided")
        res = smsdia.het_goldfeldquandt(
            self.endog, self.exog, idx=1, alternative=alternative, result_object=True
        )
        assert_allclose(res.fval, 0.85705697758771349, rtol=1e-12)
        assert_allclose(res.pval, r_pvalue, rtol=1e-12)
        # > gq = gqtest(fm, point = 0.4, order.by = ~ggdp)  # df = (119, 77)
        res = smsdia.het_goldfeldquandt(
            self.endog, self.exog, idx=1, split=0.4, result_object=True
        )
        assert_allclose(res.fval, 0.76690645006333436, rtol=1e-12)
        assert_allclose(res.pval, 0.90404468917656544, rtol=1e-12)

    def test_het_breusch_pagan(self):
        res = self.res

        bptest = dict(
            statistic=0.709924388395087,
            pvalue=0.701199952134347,
            parameters=(2,),
            distr="f",
        )

        bp = smsdia.het_breuschpagan(res.resid, res.model.exog)
        compare_to_reference(bp, bptest, decimal=(12, 12))

    def test_het_breusch_pagan_1d_err(self):
        res = self.res
        x = np.asarray(res.model.exog)[:, -1]
        with pytest.raises(ValueError, match="The Breusch-Pagan"):
            smsdia.het_breuschpagan(res.resid, x)
        x = np.ones_like(x)
        with pytest.raises(ValueError, match="The Breusch-Pagan"):
            smsdia.het_breuschpagan(res.resid, x)
        x = np.asarray(res.model.exog).copy()
        x[:, 0] = 0
        with pytest.raises(ValueError, match="The Breusch-Pagan"):
            smsdia.het_breuschpagan(res.resid, x)

    def test_het_breusch_pagan_nonrobust(self):
        res = self.res

        bptest = dict(
            statistic=1.302014063483341,
            pvalue=0.5215203247110649,
            parameters=(2,),
            distr="f",
        )

        bp = smsdia.het_breuschpagan(res.resid, res.model.exog, robust=False)
        compare_to_reference(bp, bptest, decimal=(12, 12))

    def test_het_white(self):
        res = self.res

        # Reference values from Eviews
        hw = smsdia.het_white(res.resid, res.model.exog)
        hw_values = (
            33.503722896538441,
            2.9887960597830259e-06,
            7.7945101228430946,
            1.0354575277704231e-06,
        )
        assert_almost_equal(hw, hw_values)

    def test_het_white_no_interaction_terms(self):
        res = self.res

        hw = smsdia.het_white(res.resid, res.model.exog, interaction_terms=False)
        hw_values = (
            13.25091965953952,
            0.001326170478134868,
            6.985287047470471,
            0.001169716842511783,
        )
        assert_almost_equal(hw, hw_values)

    def test_het_white_error(self):
        res = self.res

        with pytest.raises(ValueError, match="White's heteroskedasticity"):
            smsdia.het_white(res.resid, res.model.exog[:, :1])

    def test_het_arch(self):
        # test het_arch and indirectly het_lm against R
        # > library(FinTS)
        # > at = ArchTest(residuals(fm), lags=4)
        # > mkhtest(at, 'archtest_4', 'chi2')
        archtest_4 = dict(
            statistic=3.43473400836259,
            pvalue=0.487871315392619,
            parameters=(4,),
            distr="chi2",
        )

        # > at = ArchTest(residuals(fm), lags=12)
        # > mkhtest(at, 'archtest_12', 'chi2')
        archtest_12 = dict(
            statistic=8.648320999014171,
            pvalue=0.732638635007718,
            parameters=(12,),
            distr="chi2",
        )

        at4 = smsdia.het_arch(self.res.resid, nlags=4, result_object=False)
        at12 = smsdia.het_arch(self.res.resid, nlags=12, result_object=False)
        compare_to_reference(at4[:2], archtest_4, decimal=(12, 13))
        compare_to_reference(at12[:2], archtest_12, decimal=(12, 13))

    def test_het_arch2(self):
        # test autolag options, this also test het_lm
        # unfortunately optimal lag=1 for this data
        resid = self.res.resid

        res1 = smsdia.het_arch(resid, nlags=5, store=True, result_object=False)
        rs1 = res1[-1]
        res2 = smsdia.het_arch(resid, nlags=5, store=True, result_object=False)
        rs2 = res2[-1]

        assert_almost_equal(rs2.resols.params, rs1.resols.params, decimal=12)
        assert_almost_equal(res2[:4], res1[:4], decimal=12)

        # test that smallest lag, nlags=1 works
        res3 = smsdia.het_arch(resid, nlags=5, result_object=False)
        assert_almost_equal(res3[:4], res1[:4], decimal=12)

    @pytest.mark.parametrize("kind", ["list", "tuple", "Series", "column"])
    def test_het_arch_array_like(self, kind):
        # A list or a tuple failed at resid ** 2. The reference is R's
        # ArchTest(residuals(fm), lags=4) of test_het_arch.
        resid = np.asarray(self.res.resid)
        resid = {
            "list": resid.tolist(),
            "tuple": tuple(resid),
            "Series": pd.Series(resid),
            "column": resid[:, None],
        }[kind]
        at4 = smsdia.het_arch(resid, nlags=4, result_object=True)
        assert_allclose(at4.lm, 3.43473400836259, rtol=1e-11)
        assert_allclose(at4.lmpval, 0.487871315392619, rtol=1e-11)

    def test_acorr_breusch_godfrey(self):
        res = self.res

        # bgf = bgtest(fm, order = 4, type="F")
        breuschgodfrey_f = dict(
            statistic=1.179280833676792,
            pvalue=0.321197487261203,
            parameters=(
                4,
                195,
            ),
            distr="f",
        )

        # > bgc = bgtest(fm, order = 4, type="Chisq")
        # > mkhtest(bgc, "breuschpagan_c", "chi2")
        breuschgodfrey_c = dict(
            statistic=4.771042651230007,
            pvalue=0.3116067133066697,
            parameters=(4,),
            distr="chi2",
        )

        bg = smsdia.acorr_breusch_godfrey(res, nlags=4, result_object=False)
        bg_r = [
            breuschgodfrey_c["statistic"],
            breuschgodfrey_c["pvalue"],
            breuschgodfrey_f["statistic"],
            breuschgodfrey_f["pvalue"],
        ]
        assert_almost_equal(bg, bg_r, decimal=11)

        # check that lag choice works
        bg2 = smsdia.acorr_breusch_godfrey(res, nlags=None, result_object=False)
        bg3 = smsdia.acorr_breusch_godfrey(res, nlags=10, result_object=False)
        assert_almost_equal(bg2, bg3, decimal=12)

    def test_acorr_breusch_godfrey_multidim(self):
        res = Bunch(resid=np.empty((100, 2)))
        with pytest.raises(ValueError, match="Model resid must be a 1d array"):
            smsdia.acorr_breusch_godfrey(res)

    def test_acorr_breusch_godfrey_exogs(self):
        data = sunspots.load_pandas().data["SUNACTIVITY"]
        res = ARIMA(data, order=(1, 0, 0), trend="n").fit()
        smsdia.acorr_breusch_godfrey(res, nlags=1, result_object=False)

    def test_acorr_breusch_godfrey_nlags_validation(self):
        data = sunspots.load_pandas().data["SUNACTIVITY"].to_numpy()[:40]
        res = OLS(data, np.ones(40)).fit()
        # a negative nlags used to leak "negative dimensions are not allowed"
        # from numpy, and nlags >= nobs used to fail deep inside f_test
        with pytest.raises(ValueError, match="non-negative"):
            smsdia.acorr_breusch_godfrey(res, nlags=-3)
        with pytest.raises(ValueError, match="smaller than the number of observations"):
            smsdia.acorr_breusch_godfrey(res, nlags=40)

    def test_acorr_ljung_box(self):

        # unit-test which may be useful later
        # ddof correction for fitted parameters in ARMA(p,q) fitdf=p+q
        # bt = Box.test(residuals(fm), lag=4, type = "Ljung-Box", fitdf=2)
        # mkhtest(bt, "ljung_box_4df2", "chi2")
        # ljung_box_4df2 = dict(statistic=5.23587172795227,
        #                       pvalue=0.0729532930400377,
        #                       parameters=(2,), distr='chi2')

        # bt = Box.test(residuals(fm), lag=4, type = "Box-Pierce", fitdf=2)
        # mkhtest(bt, "ljung_box_bp_4df2", "chi2")
        # ljung_box_bp_4df2 = dict(statistic=5.12462932741681,
        #                          pvalue=0.0771260128929921,
        #                          parameters=(2,), distr='chi2')

        res = self.res
        # general test
        # bt = Box.test(residuals(fm), lag=4, type = "Ljung-Box")
        # mkhtest(bt, "ljung_box_4", "chi2")
        ljung_box_4 = dict(
            statistic=5.23587172795227,
            pvalue=0.263940335284713,
            parameters=(4,),
            distr="chi2",
        )

        # bt = Box.test(residuals(fm), lag=4, type = "Box-Pierce")
        # mkhtest(bt, "ljung_box_bp_4", "chi2")
        ljung_box_bp_4 = dict(
            statistic=5.12462932741681,
            pvalue=0.2747471266820692,
            parameters=(4,),
            distr="chi2",
        )

        df = smsdia.acorr_ljungbox(res.resid, 4, boxpierce=True)
        compare_to_reference(
            [df.loc[4, "lb_stat"], df.loc[4, "lb_pvalue"]],
            ljung_box_4,
            decimal=(12, 12),
        )
        compare_to_reference(
            [df.loc[4, "bp_stat"], df.loc[4, "bp_pvalue"]],
            ljung_box_bp_4,
            decimal=(12, 12),
        )

    def test_acorr_ljung_box_big_default(self):
        res = self.res
        # R test with big dataset and default lag
        # bt = Box.test(residuals(fm), type = "Ljung-Box")
        # mkhtest(bt, "ljung_box_none", "chi2")
        ljung_box_none = dict(
            statistic=51.03724531797195, pvalue=0.11334744923390, distr="chi2"
        )

        # bt = Box.test(residuals(fm), type = "Box-Pierce")
        # mkhtest(bt, "ljung_box_bp_none", "chi2")
        ljung_box_bp_none = dict(
            statistic=45.12238537034000, pvalue=0.26638168491464, distr="chi2"
        )
        lags = min(40, res.resid.shape[0] // 2 - 2)
        df = smsdia.acorr_ljungbox(res.resid, boxpierce=True, lags=lags)
        idx = df.index.max()
        compare_to_reference(
            [df.loc[idx, "lb_stat"], df.loc[idx, "lb_pvalue"]],
            ljung_box_none,
            decimal=(12, 12),
        )
        compare_to_reference(
            [df.loc[idx, "bp_stat"], df.loc[idx, "bp_pvalue"]],
            ljung_box_bp_none,
            decimal=(12, 12),
        )

    def test_acorr_ljung_box_small_default(self):
        res = self.res
        # R test with small dataset and default lag
        # bt = Box.test(residuals(fm), type = "Ljung-Box")
        # mkhtest(bt, "ljung_box_small", "chi2")
        ljung_box_small = dict(
            statistic=9.61503968281915,
            pvalue=0.72507000996945,
            parameters=(0,),
            distr="chi2",
        )

        # bt = Box.test(residuals(fm), type = "Box-Pierce")
        # mkhtest(bt, "ljung_box_bp_small", "chi2")
        ljung_box_bp_small = dict(
            statistic=7.41692150864936,
            pvalue=0.87940785887006,
            parameters=(0,),
            distr="chi2",
        )
        if isinstance(res.resid, np.ndarray):
            resid = res.resid[:30]
        else:
            resid = res.resid.iloc[:30]
        df = smsdia.acorr_ljungbox(resid, boxpierce=True, lags=13)
        idx = df.index.max()
        compare_to_reference(
            [df.loc[idx, "lb_stat"], df.loc[idx, "lb_pvalue"]],
            ljung_box_small,
            decimal=(12, 12),
        )
        compare_to_reference(
            [df.loc[idx, "bp_stat"], df.loc[idx, "bp_pvalue"]],
            ljung_box_bp_small,
            decimal=(12, 12),
        )

    def test_acorr_ljung_box_against_r(self):
        rs = np.random.RandomState(9876543)
        y1 = rs.standard_normal(100)
        e = rs.standard_normal(201)
        y2 = np.zeros_like(e)
        y2[0] = e[0]
        for i in range(1, 201):
            y2[i] = 0.5 * y2[i - 1] - 0.4 * e[i - 1] + e[i]
        y2 = y2[-100:]

        r_results_y1_lb = [
            [0.15685, 1, 0.6921],
            [5.4737, 5, 0.3608],
            [10.508, 10, 0.3971],
        ]

        r_results_y2_lb = [
            [2.8764, 1, 0.08989],
            [3.8104, 5, 0.577],
            [8.4779, 10, 0.5823],
        ]
        res_y1 = smsdia.acorr_ljungbox(y1, 10)
        res_y2 = smsdia.acorr_ljungbox(y2, 10)
        for i, loc in enumerate((1, 5, 10)):
            row = res_y1.loc[loc]
            assert_allclose(r_results_y1_lb[i][0], row.loc["lb_stat"], rtol=1e-3)
            assert_allclose(r_results_y1_lb[i][2], row.loc["lb_pvalue"], rtol=1e-3)

            row = res_y2.loc[loc]
            assert_allclose(r_results_y2_lb[i][0], row.loc["lb_stat"], rtol=1e-3)
            assert_allclose(r_results_y2_lb[i][2], row.loc["lb_pvalue"], rtol=1e-3)

        res = smsdia.acorr_ljungbox(y2, 10, boxpierce=True)
        assert_allclose(res.loc[10, "bp_stat"], 7.8935, rtol=1e-3)
        assert_allclose(res.loc[10, "bp_pvalue"], 0.639, rtol=1e-3)

        res = smsdia.acorr_ljungbox(y2, 10, boxpierce=True, model_df=1)
        assert_allclose(res.loc[10, "bp_pvalue"], 0.5449, rtol=1e-3)

    def test_harvey_collier(self):
        # > hc = harvtest(fm, order.by = NULL, data = list())
        # > mkhtest_f(hc, 'harvey_collier', 't')
        harvey_collier = dict(
            statistic=0.494432160939874,
            pvalue=0.6215491310408242,
            parameters=198,
            distr="t",
        )

        hc = smsdia.linear_harvey_collier(self.res)
        compare_to_reference(hc, harvey_collier, decimal=(12, 12))
        hc_skip = smsdia.linear_harvey_collier(self.res, skip=20)
        assert not np.allclose(hc[0], hc_skip[0])

    def test_rainbow(self):
        # rainbow test
        # > rt = raintest(fm)
        # > mkhtest_f(rt, 'raintest', 'f')
        raintest = dict(
            statistic=0.6809600116739604,
            pvalue=0.971832843583418,
            parameters=(101, 98),
            distr="f",
        )

        # > rt = raintest(fm, fraction=0.4)
        # > mkhtest_f(rt, 'raintest_fraction_04', 'f')
        raintest_fraction_04 = dict(
            statistic=0.565551237772662,
            pvalue=0.997592305968473,
            parameters=(122, 77),
            distr="f",
        )

        rb = smsdia.linear_rainbow(self.res)
        compare_to_reference(rb, raintest, decimal=(12, 12))
        rb = smsdia.linear_rainbow(self.res, frac=0.4)
        compare_to_reference(rb, raintest_fraction_04, decimal=(12, 12))

    def test_compare_lr(self):
        res = self.res
        res3 = self.res3  # nested within res
        # lrtest
        # lrt = lrtest(fm, fm2)
        # Model 1: ginv ~ ggdp + lint
        # Model 2: ginv ~ ggdp

        lrtest = dict(
            loglike1=-763.9752181602237,
            loglike2=-766.3091902020184,
            chi2value=4.66794408358942,
            pvalue=0.03073069384028677,
            df=(4, 3, 1),
        )
        lrt = res.compare_lr_test(res3)
        assert_almost_equal(lrt[0], lrtest["chi2value"], decimal=11)
        assert_almost_equal(lrt[1], lrtest["pvalue"], decimal=11)

        waldtest = dict(
            fvalue=4.65216373312492,
            pvalue=0.03221346195239025,
            df=(199, 200, 1),
        )

        wt = res.compare_f_test(res3)
        assert_almost_equal(wt[0], waldtest["fvalue"], decimal=11)
        assert_almost_equal(wt[1], waldtest["pvalue"], decimal=11)

    def test_compare_j(self):
        res = self.res
        res2 = self.res2
        # jt = jtest(fm, lm(ginv ~ ggdp + tbilrate))
        # Estimate         Std. Error  t value Pr(>|t|)
        jtest = [
            (
                "M1 + fitted(M2)",
                1.591505670785873,
                0.7384552861695823,
                2.155182176352370,
                0.032354572525314450,
                "*",
            ),
            (
                "M2 + fitted(M1)",
                1.305687653016899,
                0.4808385176653064,
                2.715438978051544,
                0.007203854534057954,
                "**",
            ),
        ]

        jt1 = smsdia.compare_j(res2, res, result_object=False)
        assert_almost_equal(jt1, jtest[0][3:5], decimal=12)

        jt2 = smsdia.compare_j(res, res2, result_object=False)
        assert_almost_equal(jt2, jtest[1][3:5], decimal=12)

    def test_compare_j_store(self):
        # The stored auxiliary regression is "M2 + fitted(M1)" of R's jtest,
        # see test_compare_j.
        jt = smsdia.compare_j(self.res, self.res2, store=True)
        assert isinstance(jt, smsdia.NonNestedTestResult)
        assert_allclose(jt.statistic, 2.715438978051544, rtol=1e-12)
        assert_allclose(jt.pvalue, 0.007203854534057954, rtol=1e-10)
        store = jt.res_store
        res_zx = store.res_zx
        assert_allclose(res_zx.params[0], 1.305687653016899, rtol=1e-12)
        assert_allclose(res_zx.bse[0], 0.4808385176653064, rtol=1e-12)
        assert_allclose(store.teststat, 2.715438978051544, rtol=1e-12)
        assert_allclose(store.pvalue, 0.007203854534057954, rtol=1e-10)
        # the reference distribution is the t distribution with the residual
        # degrees of freedom of the auxiliary regression, 202 - 4
        assert_allclose(
            2 * store.dist.sf(abs(jt.statistic)),
            2 * stats.t.sf(2.715438978051544, 198),
            rtol=1e-10,
        )

    @pytest.mark.parametrize("cov_type", ["HC0", "HC1"])
    def test_compare_j_cov_type(self, cov_type):
        jt = smsdia.compare_j(self.res, self.res2, store=True, cov_type=cov_type)

        # sandwich t statistic of the fitted values of res in the second model
        y = self.res.model.endog
        x = np.column_stack((self.res.fittedvalues, self.res2.model.exog))
        nobs, k_vars = x.shape
        xtxi = np.linalg.inv(x.T @ x)
        params = xtxi @ x.T @ y
        resid = y - x @ params
        cov = xtxi @ (x.T * resid**2) @ x @ xtxi
        if cov_type == "HC1":
            cov *= nobs / (nobs - k_vars)
        tstat = params[0] / np.sqrt(cov[0, 0])

        # inv of the normal equations loses some digits of precision
        assert_allclose(jt.statistic, tstat, rtol=1e-8)
        assert_allclose(jt.pvalue, 2 * stats.norm.sf(abs(tstat)), rtol=1e-8)
        assert_allclose(2 * jt.res_store.dist.sf(abs(tstat)), jt.pvalue, rtol=1e-8)

    def test_compare_j_cov_kwds(self):
        cov_kwds = {"maxlags": 4}
        jt = smsdia.compare_j(
            self.res,
            self.res2,
            cov_type="HAC",
            cov_kwds=cov_kwds,
            result_object=True,
        )
        exog = np.column_stack((self.res.fittedvalues, self.res2.model.exog))
        res_aux = OLS(self.res.model.endog, exog).fit(
            cov_type="HAC", cov_kwds=cov_kwds
        )
        assert_allclose(jt.statistic, res_aux.tvalues[0], rtol=1e-13)
        assert_allclose(jt.pvalue, res_aux.pvalues[0], rtol=1e-13)

    @pytest.mark.parametrize("comp", [smsdia.compare_cox, smsdia.compare_j])
    def test_compare_error(self, comp, diagnostic_data):
        data = diagnostic_data
        res1 = OLS(data.y, data[["c", "x1"]]).fit()
        res2 = OLS(data.x3, data[["c", "x2"]]).fit()
        with pytest.raises(ValueError, match="endogenous variables"):
            comp(res1, res2)

    @pytest.mark.parametrize("comp", [smsdia.compare_cox, smsdia.compare_j])
    def test_compare_nested(self, comp, diagnostic_data):
        data = diagnostic_data
        res1 = OLS(data.y, data[["c", "x1"]]).fit()
        res2 = OLS(data.y, data[["c", "x1", "x2"]]).fit()
        with pytest.raises(ValueError, match="The exog in results_x"):
            comp(res1, res2)
        with pytest.raises(ValueError, match="The exog in results_x"):
            comp(res2, res1)

    def test_compare_cox(self):
        res = self.res
        res2 = self.res2
        # Estimate        Std. Error  z value   Pr(>|z|)
        coxtest = [
            (
                "fitted(M1) ~ M2",
                -0.782030488930356,
                0.599696502782265,
                -1.304043770977755,
                1.922186587840554e-01,
                " ",
            ),
            (
                "fitted(M2) ~ M1",
                -2.248817107408537,
                0.392656854330139,
                -5.727181590258883,
                1.021128495098556e-08,
                "***",
            ),
        ]

        ct1 = smsdia.compare_cox(res, res2, result_object=False)
        assert_almost_equal(ct1, coxtest[0][3:5], decimal=12)

        ct2 = smsdia.compare_cox(res2, res, result_object=False)
        assert_almost_equal(ct2, coxtest[1][3:5], decimal=12)

        _, _, store = smsdia.compare_cox(res, res2, store=True, result_object=False)
        assert isinstance(store, smsdia.ResultsStore)

    def test_pesaran_timmermann_reference(self):
        actual = np.r_[np.ones(50), -np.ones(50)]
        predicted = actual.copy()

        pt = smsdia.pesaran_timmermann(actual, predicted)
        assert isinstance(pt, smsdia.PesaranTimmermannResult)
        assert pt.res_store is not None
        expected = _pt_reference(actual, predicted)
        assert_allclose((pt.statistic, pt.pvalue), expected, rtol=1e-12)

    def test_pesaran_timmermann_manual_formula(self):
        actual = np.array([1.2, -0.4, 0.0, 0.9, -1.1, 0.5, -0.2, 0.3])
        predicted = np.array([0.6, -0.2, -0.1, 1.0, 0.7, 0.2, -0.4, -0.6])

        pt = smsdia.pesaran_timmermann(actual, predicted)
        expected = _pt_reference(actual, predicted)
        assert_allclose((pt.statistic, pt.pvalue), expected, rtol=1e-12)

        pt_larger = smsdia.pesaran_timmermann(actual, predicted, alternative="larger")
        pt_smaller = smsdia.pesaran_timmermann(actual, predicted, alternative="smaller")
        assert_allclose(pt_larger.statistic, expected[0], rtol=1e-12)
        assert_allclose(pt_smaller.statistic, expected[0], rtol=1e-12)
        assert_allclose(pt_larger.pvalue, stats.norm.sf(expected[0]), rtol=1e-12)
        assert_allclose(pt_smaller.pvalue, stats.norm.cdf(expected[0]), rtol=1e-12)

    def test_pesaran_timmermann_store(self):
        actual = np.r_[np.ones(10), -np.ones(10)]
        predicted = actual.copy()

        pt = smsdia.pesaran_timmermann(actual, predicted)
        assert isinstance(pt, smsdia.PesaranTimmermannResult)
        store = pt.res_store
        assert isinstance(store, smsdia.ResultsStore)
        assert store.nobs == actual.shape[0]
        assert_allclose(store.p_hat, 1.0, rtol=1e-12)
        assert_allclose(store.p_ind, 0.5, rtol=1e-12)

    @pytest.mark.parametrize(
        ("actual", "predicted", "kwargs", "message"),
        [
            ([1, -1], [1], {}, "same length"),
            ([1], [1], {}, "at least 2 values"),
            ([1, np.nan], [1, -1], {}, "finite"),
            ([1, 1, 1], [1, 1, 1], {}, "variance is non-positive"),
            ([1, -1], [1, -1], {"alternative": "bad"}, "alternative"),
        ],
    )
    def test_pesaran_timmermann_invalid(self, actual, predicted, kwargs, message):
        with pytest.raises(ValueError, match=message):
            smsdia.pesaran_timmermann(actual, predicted, **kwargs)

    def test_cusum_ols(self):
        # R library(strucchange)
        # > sc = sctest(ginv ~ ggdp + lint, type="OLS-CUSUM")
        # > mkhtest(sc, 'cusum_ols', 'BB')
        cusum_ols = dict(
            statistic=1.055750610401214,
            pvalue=0.2149567397376543,
            parameters=(),
            distr="BB",
        )  # Brownian Bridge

        k_vars = 3
        cs_ols = smsdia.breaks_cusumolsresid(self.res.resid, ddof=k_vars)
        compare_to_reference(cs_ols, cusum_ols, decimal=(12, 12))

    def test_breaks_hansen(self):
        # > sc = sctest(ginv ~ ggdp + lint, type="Nyblom-Hansen")
        # > mkhtest(sc, 'breaks_nyblom_hansen', 'BB')
        breaks_nyblom_hansen = dict(
            statistic=1.0300792740544484,
            pvalue=0.1136087530212015,
            parameters=(),
            distr="BB",
        )

        bh = smsdia.breaks_hansen(self.res)
        assert_almost_equal(bh[0], breaks_nyblom_hansen["statistic"], decimal=12)
        # TODO: breaks_hansen does not return pvalues

    def test_recursive_residuals(self):

        reccumres_standardize = np.array(
            [
                -2.151,
                -3.748,
                -3.114,
                -3.096,
                -1.865,
                -2.230,
                -1.194,
                -3.500,
                -3.638,
                -4.447,
                -4.602,
                -4.631,
                -3.999,
                -4.830,
                -5.429,
                -5.435,
                -6.554,
                -8.093,
                -8.567,
                -7.532,
                -7.079,
                -8.468,
                -9.320,
                -12.256,
                -11.932,
                -11.454,
                -11.690,
                -11.318,
                -12.665,
                -12.842,
                -11.693,
                -10.803,
                -12.113,
                -12.109,
                -13.002,
                -11.897,
                -10.787,
                -10.159,
                -9.038,
                -9.007,
                -8.634,
                -7.552,
                -7.153,
                -6.447,
                -5.183,
                -3.794,
                -3.511,
                -3.979,
                -3.236,
                -3.793,
                -3.699,
                -5.056,
                -5.724,
                -4.888,
                -4.309,
                -3.688,
                -3.918,
                -3.735,
                -3.452,
                -2.086,
                -6.520,
                -7.959,
                -6.760,
                -6.855,
                -6.032,
                -4.405,
                -4.123,
                -4.075,
                -3.235,
                -3.115,
                -3.131,
                -2.986,
                -1.813,
                -4.824,
                -4.424,
                -4.796,
                -4.000,
                -3.390,
                -4.485,
                -4.669,
                -4.560,
                -3.834,
                -5.507,
                -3.792,
                -2.427,
                -1.756,
                -0.354,
                1.150,
                0.586,
                0.643,
                1.773,
                -0.830,
                -0.388,
                0.517,
                0.819,
                2.240,
                3.791,
                3.187,
                3.409,
                2.431,
                0.668,
                0.957,
                -0.928,
                0.327,
                -0.285,
                -0.625,
                -2.316,
                -1.986,
                -0.744,
                -1.396,
                -1.728,
                -0.646,
                -2.602,
                -2.741,
                -2.289,
                -2.897,
                -1.934,
                -2.532,
                -3.175,
                -2.806,
                -3.099,
                -2.658,
                -2.487,
                -2.515,
                -2.224,
                -2.416,
                -1.141,
                0.650,
                -0.947,
                0.725,
                0.439,
                0.885,
                2.419,
                2.642,
                2.745,
                3.506,
                4.491,
                5.377,
                4.624,
                5.523,
                6.488,
                6.097,
                5.390,
                6.299,
                6.656,
                6.735,
                8.151,
                7.260,
                7.846,
                8.771,
                8.400,
                8.717,
                9.916,
                9.008,
                8.910,
                8.294,
                8.982,
                8.540,
                8.395,
                7.782,
                7.794,
                8.142,
                8.362,
                8.400,
                7.850,
                7.643,
                8.228,
                6.408,
                7.218,
                7.699,
                7.895,
                8.725,
                8.938,
                8.781,
                8.350,
                9.136,
                9.056,
                10.365,
                10.495,
                10.704,
                10.784,
                10.275,
                10.389,
                11.586,
                11.033,
                11.335,
                11.661,
                10.522,
                10.392,
                10.521,
                10.126,
                9.428,
                9.734,
                8.954,
                9.949,
                10.595,
                8.016,
                6.636,
                6.975,
            ]
        )

        rr = smsdia.recursive_olsresiduals(self.res, skip=3, alpha=0.95)
        assert_equal(
            np.round(rr[5][1:], 3), reccumres_standardize
        )  # extra zero in front
        # assert_equal(np.round(rr[3][4:], 3), np.diff(reccumres_standardize))
        assert_almost_equal(rr[3][4:], np.diff(reccumres_standardize), 3)
        assert_almost_equal(rr[4][3:].std(ddof=1), 10.7242, decimal=4)
        order = np.arange(self.res.model.endog.shape[0])
        rr_order = smsdia.recursive_olsresiduals(
            self.res, skip=3, alpha=0.95, order_by=order
        )
        assert_allclose(rr[0], rr_order[0], atol=1e-6)

        # regression number, visually checked with graph from gretl
        ub0 = np.array(
            [13.37318571, 13.50758959, 13.64199346, 13.77639734, 13.91080121]
        )
        ub1 = np.array([39.44753774, 39.58194162, 39.7163455, 39.85074937, 39.98515325])
        lb, ub = rr[6]
        assert_almost_equal(ub[:5], ub0, decimal=7)
        assert_almost_equal(lb[:5], -ub0, decimal=7)
        assert_almost_equal(ub[-5:], ub1, decimal=7)
        assert_almost_equal(lb[-5:], -ub1, decimal=7)

        # test a few values with explicit OLS
        endog = self.res.model.endog
        exog = self.res.model.exog
        params = []
        ypred = []
        for i in range(3, 10):
            resi = OLS(endog[:i], exog[:i]).fit()
            ypred.append(resi.model.predict(resi.params, exog[i]))
            params.append(resi.params)
        assert_almost_equal(rr[2][3:10], ypred, decimal=12)
        assert_almost_equal(rr[0][3:10], endog[3:10] - ypred, decimal=12)
        assert_almost_equal(rr[1][2:9], params, decimal=12)

    def test_normality(self):
        res = self.res

        # > library(nortest) # Lilliefors (Kolmogorov-Smirnov) normality test
        # > lt = lillie.test(residuals(fm))
        # > mkhtest(lt, "lilliefors", "-")
        lilliefors1 = dict(
            statistic=0.0723390908786589,
            pvalue=0.01204113540102896,
            parameters=(),
            distr="-",
        )

        # > lt = lillie.test(residuals(fm)**2)
        # > mkhtest(lt, "lilliefors", "-")
        lilliefors2 = dict(
            statistic=0.301311621898024,
            pvalue=1.004305736618051e-51,
            parameters=(),
            distr="-",
        )

        # > lt = lillie.test(residuals(fm)[1:20])
        # > mkhtest(lt, "lilliefors", "-")
        lilliefors3 = dict(
            statistic=0.1333956004203103,
            pvalue=0.455683,
            parameters=(),
            distr="-",
        )

        lf1 = smsdia.lilliefors(res.resid, pvalmethod="approx")
        lf2 = smsdia.lilliefors(res.resid**2, pvalmethod="approx")
        if isinstance(res.resid, np.ndarray):
            resid = res.resid[:20]
        else:
            resid = res.resid.iloc[:20]
        lf3 = smsdia.lilliefors(resid, pvalmethod="approx")

        compare_to_reference(lf1, lilliefors1, decimal=(12, 12))
        compare_to_reference(lf2, lilliefors2, decimal=(12, 12))  # pvalue very small
        assert_allclose(lf2[1], lilliefors2["pvalue"], rtol=1e-10)
        compare_to_reference(lf3, lilliefors3, decimal=(12, 1))
        # R uses different approximation for pvalue in last case

        # > ad = ad.test(residuals(fm))
        # > mkhtest(ad, "ad3", "-")
        adr1 = dict(
            statistic=1.602209621518313,
            pvalue=0.0003937979149362316,
            parameters=(),
            distr="-",
        )

        # > ad = ad.test(residuals(fm)**2)
        # > mkhtest(ad, "ad3", "-")

        # > ad = ad.test(residuals(fm)[1:20])
        # > mkhtest(ad, "ad3", "-")
        adr3 = dict(
            statistic=0.3017073732210775,
            pvalue=0.5443499281265933,
            parameters=(),
            distr="-",
        )

        ad1 = smsdia.normal_ad(res.resid)
        compare_to_reference(ad1, adr1, decimal=(11, 13))
        ad2 = smsdia.normal_ad(res.resid**2)
        assert_(np.isinf(ad2[0]))
        ad3 = smsdia.normal_ad(resid)
        compare_to_reference(ad3, adr3, decimal=(11, 12))

    def test_influence(self):
        res = self.res

        # this test is slow
        infl = oi.OLSInfluence(res)

        path = Path(cur_dir).joinpath("results", "influence_lsdiag_R.json")
        with Path(path).open(encoding="utf-8") as fp:
            lsdiag = json.load(fp)

        # basic
        assert_almost_equal(
            np.array(lsdiag["cov.scaled"]).reshape(3, 3),
            res.cov_params(),
            decimal=12,
        )
        assert_almost_equal(
            np.array(lsdiag["cov.unscaled"]).reshape(3, 3),
            res.normalized_cov_params,
            decimal=12,
        )

        c0, c1 = infl.cooks_distance  # TODO: what's c1

        assert_almost_equal(c0, lsdiag["cooks"], decimal=12)
        assert_almost_equal(infl.hat_matrix_diag, lsdiag["hat"], decimal=12)
        assert_almost_equal(
            infl.resid_studentized_internal, lsdiag["std.res"], decimal=12
        )

        # slow:
        # infl._get_all_obs()  # slow, nobs estimation loop, called implicitly
        dffits, dffth = infl.dffits
        assert_almost_equal(dffits, lsdiag["dfits"], decimal=12)
        assert_almost_equal(
            infl.resid_studentized_external, lsdiag["stud.res"], decimal=12
        )

        fn = Path(cur_dir).joinpath("results/influence_measures_R.csv")
        infl_r = pd.read_csv(fn, index_col=0)
        # not used yet:
        # infl_bool_r  = pandas.read_csv(fn, index_col=0,
        #                                converters=dict(zip(lrange(7),[conv]*7)))
        infl_r2 = np.asarray(infl_r)
        assert_almost_equal(infl.dfbetas, infl_r2[:, :3], decimal=12)
        assert_almost_equal(infl.cov_ratio, infl_r2[:, 4], decimal=12)
        # duplicates
        assert_almost_equal(dffits, infl_r2[:, 3], decimal=12)
        assert_almost_equal(c0, infl_r2[:, 5], decimal=12)
        assert_almost_equal(infl.hat_matrix_diag, infl_r2[:, 6], decimal=12)

        # TODO: finish and check thresholds and pvalues
        # Note: for dffits, R uses a threshold around 0.36,
        #        mine: dffits[1]=0.24373
        # R has
        # >>> np.nonzero(np.asarray(infl_bool_r["dffit"]))[0]
        # array([  6,  26,  63,  76,  90, 199])
        # >>> np.nonzero(np.asarray(infl_bool_r["cov.r"]))[0]
        # array([  4,  26,  59,  61,  63,  72,  76,  84,  91,  92,  94,  95,
        #        108, 197, 198])
        # >>> np.nonzero(np.asarray(infl_bool_r["hat"]))[0]
        # array([ 62,  76,  84,  90,  91,  92,  95, 108, 197, 199])


class TestDiagnosticGPandas(TestDiagnosticG):
    @classmethod
    def setup_class(cls):
        d = macrodata.load_pandas().data
        # growth rates
        d["gs_l_realinv"] = 400 * np.log(d["realinv"]).diff()
        d["gs_l_realgdp"] = 400 * np.log(d["realgdp"]).diff()
        d["lint"] = d["realint"].shift(1)
        d["tbilrate"] = d["tbilrate"].shift(1)

        d = d.dropna()
        cls.d = d
        endogg = d["gs_l_realinv"]
        exogg = add_constant(d[["gs_l_realgdp", "lint"]])
        exogg2 = add_constant(d[["gs_l_realgdp", "tbilrate"]])
        exogg3 = add_constant(d[["gs_l_realgdp"]])

        res_ols = OLS(endogg, exogg).fit()
        res_ols2 = OLS(endogg, exogg2).fit()

        res_ols3 = OLS(endogg, exogg3).fit()

        cls.res = res_ols
        cls.res2 = res_ols2
        cls.res3 = res_ols3
        cls.endog = cls.res.model.endog
        cls.exog = cls.res.model.exog


@pytest.mark.parametrize("const_pos", [0, 1, -1])
def test_spec_white(const_pos):
    resdir = Path(cur_dir).joinpath("results")
    wsfiles = ["wspec1.csv", "wspec2.csv", "wspec3.csv", "wspec4.csv"]
    for file in wsfiles:
        mdlfile = Path(resdir).joinpath(file)
        mdl = np.asarray(pd.read_csv(mdlfile))
        # DV is in last column
        lastcol = mdl.shape[1] - 1
        dv = mdl[:, lastcol]
        # create design matrix
        exog = np.delete(mdl, lastcol, 1)
        # the constant can be in any column
        design = np.insert(exog, const_pos % (exog.shape[1] + 1), 1.0, axis=1)
        # perform OLS and generate residuals
        resids = dv - np.dot(design, np.linalg.lstsq(design, dv, rcond=-1)[0])
        # perform White spec test. wspec3/wspec4 contain dummies.
        wsres = smsdia.spec_white(resids, design)
        # compare results to SAS 9.3 output
        if file == "wspec1.csv":
            assert_almost_equal(wsres, [3.251, 0.661, 5], decimal=3)
        elif file == "wspec2.csv":
            assert_almost_equal(wsres, [6.070, 0.733, 9], decimal=3)
        elif file == "wspec3.csv":
            assert_almost_equal(wsres, [6.767, 0.454, 7], decimal=3)
        else:
            assert_almost_equal(wsres, [8.462, 0.671, 11], decimal=3)


def test_spec_white_error():
    rs = np.random.RandomState(38342003)
    with pytest.raises(ValueError, match="White's specification test "):
        smsdia.spec_white(rs.standard_normal(100), rs.standard_normal((100, 1)))
    with pytest.raises(ValueError, match="White's specification test "):
        smsdia.spec_white(rs.standard_normal(100), rs.standard_normal((100, 2)))


def test_het_white_badly_scaled_regressors():
    # The auxiliary regression of het_white includes the squares of the
    # regressors. With GDP in dollars its rank was decided on the unscaled
    # design, which was treated as rank-deficient, and het_white returned a
    # negative LM statistic with a nan p-value. GH 9465
    rng = np.random.default_rng(20261222)
    nobs = 1000
    gdp = np.exp(rng.uniform(np.log(1e9), np.log(2e13), nobs))
    rate = rng.uniform(0.0, 0.15, nobs)
    exog = np.column_stack([np.ones(nobs), gdp, rate])
    endog = 2.0 + 3e-13 * gdp - 4.0 * rate
    endog += rng.standard_normal(nobs) * (1 + 5 * rate)
    scale = np.linalg.norm(exog, axis=0)
    resid = endog - exog @ (
        np.linalg.lstsq(exog / scale, endog, rcond=None)[0] / scale
    )
    lm, lm_pvalue, fval, f_pvalue = smsdia.het_white(resid, exog)
    # n R^2 of the squared residuals on the scaled White regressors
    white = np.column_stack(
        [np.ones(nobs), gdp, rate, gdp**2, gdp * rate, rate**2]
    )
    white /= np.linalg.norm(white, axis=0)
    e2 = resid**2
    fitted = white @ np.linalg.lstsq(white, e2, rcond=None)[0]
    rsquared = 1 - np.sum((e2 - fitted) ** 2) / np.sum((e2 - e2.mean()) ** 2)
    df_model, df_resid = 5, nobs - 6
    fval_expected = rsquared / df_model / ((1 - rsquared) / df_resid)
    assert_allclose(lm, nobs * rsquared, rtol=1e-8)
    assert_allclose(lm_pvalue, stats.chi2.sf(nobs * rsquared, df_model), rtol=1e-6)
    assert_allclose(fval, fval_expected, rtol=1e-8)
    assert_allclose(f_pvalue, stats.f.sf(fval_expected, df_model, df_resid), rtol=1e-6)


def test_linear_lm_direct():
    rs = np.random.RandomState(38342002)
    endog = rs.standard_normal(500)
    exog = add_constant(rs.standard_normal((500, 3)))
    res = OLS(endog, exog).fit()
    lm_res = smsdia.linear_lm(res.resid, exog)
    aug = np.hstack([exog, exog[:, 1:] ** 2])
    res_aug = OLS(res.resid, aug).fit()
    stat = res_aug.rsquared * aug.shape[0]
    assert_allclose(lm_res[0], stat)


def test_linear_lm_func():
    # A user supplied transformation replaces the squares of the non-constant
    # columns in the auxiliary regression.
    rs = np.random.default_rng(38342002)
    nobs = 200
    exog = add_constant(rs.uniform(1, 3, size=(nobs, 2)))
    endog = exog.sum(1) + np.log(exog[:, 1]) + 0.1 * rs.standard_normal(nobs)
    res = OLS(endog, exog).fit()
    lm, lm_pval, ftest = smsdia.linear_lm(res.resid, exog, func=np.log)

    aug = np.column_stack([exog, np.log(exog[:, 1:])])
    resid_aug = res.resid - aug @ np.linalg.lstsq(aug, res.resid, rcond=None)[0]
    # the residuals have mean zero, so the R-squared is 1 - SSR / sum(e ** 2)
    rsquared = 1 - resid_aug @ resid_aug / (res.resid @ res.resid)
    assert_allclose(lm, nobs * rsquared, rtol=1e-10)
    assert_allclose(lm_pval, stats.chi2.sf(nobs * rsquared, 2), rtol=1e-10)
    # F test of the two added columns
    fval = (res.ssr - resid_aug @ resid_aug) / 2 / (resid_aug @ resid_aug / (nobs - 5))
    assert_allclose(ftest.fvalue, fval, rtol=1e-10)
    assert_allclose(ftest.pvalue, stats.f.sf(fval, 2, nobs - 5), rtol=1e-10)


@pytest.mark.parametrize("const_pos", [0, 1, 2, None])
def test_linear_lm_constant_position(const_pos):
    # The first column was taken to be the constant, wherever the constant was
    rng = np.random.default_rng(20261225)
    nobs = 200
    x = rng.standard_normal((nobs, 2))
    endog = 1 + x @ [1, 0.5] + 0.4 * x[:, 0] ** 2 + rng.standard_normal(nobs)
    exog = x if const_pos is None else np.insert(x, const_pos, 1.0, axis=1)
    resid = OLS(endog, exog).fit().resid
    lm, lm_pval, ftest = smsdia.linear_lm(resid, exog)

    # both regressors are squared, the constant is not
    aug = np.column_stack([exog, x**2])
    resid_aug = resid - aug @ np.linalg.lstsq(aug, resid, rcond=None)[0]
    ssr, ssr_aug = resid @ resid, resid_aug @ resid_aug
    # uncentered R-squared, the same as centered if exog has a constant
    stat = nobs * (1 - ssr_aug / ssr)
    assert_allclose(lm, stat, rtol=1e-10)
    assert_allclose(lm_pval, stats.chi2.sf(stat, 2), rtol=1e-10)
    fval = (ssr - ssr_aug) / 2 / (ssr_aug / (nobs - aug.shape[1]))
    assert_allclose(ftest.fvalue, fval, rtol=1e-10)
    assert ftest.df_num == 2


def test_linear_lm_dummy():
    # the square of a dummy variable is the dummy, it adds no restriction
    rng = np.random.default_rng(20270102)
    nobs = 100
    x = rng.standard_normal(nobs)
    dummy = np.arange(nobs) % 2
    exog = np.column_stack([np.ones(nobs), x, dummy])
    endog = exog.sum(1) + 0.3 * x**2 + rng.standard_normal(nobs)
    res = OLS(endog, exog).fit()
    lm, lm_pval, ftest = smsdia.linear_lm(res.resid, exog)

    aug = OLS(res.resid, np.column_stack([exog, x**2])).fit()
    stat = nobs * aug.rsquared
    assert_allclose(lm, stat, rtol=1e-10)
    assert_allclose(lm_pval, stats.chi2.sf(stat, 1), rtol=1e-10)
    assert ftest.df_num == 1
    assert_allclose(ftest.fvalue, aug.tvalues[3] ** 2, rtol=1e-10)


@pytest.mark.parametrize(
    "func, k_restr",
    [
        (lambda x: np.column_stack([x**2, x**3]), 4),
        (lambda x: x[:, 0] * x[:, 1], 1),
    ],
    ids=["squares and cubes", "one product"],
)
def test_linear_lm_func_columns(func, k_restr):
    # func may return any number of columns
    rng = np.random.default_rng(20270102)
    nobs = 100
    x = rng.standard_normal((nobs, 2))
    exog = add_constant(x)
    endog = exog.sum(1) + 0.3 * x[:, 0] * x[:, 1] + rng.standard_normal(nobs)
    res = OLS(endog, exog).fit()
    lm, lm_pval, ftest = smsdia.linear_lm(res.resid, exog, func=func)

    aug = OLS(res.resid, np.column_stack([exog, func(x)])).fit()
    stat = nobs * aug.rsquared
    assert_allclose(lm, stat, rtol=1e-10)
    assert_allclose(lm_pval, stats.chi2.sf(stat, k_restr), rtol=1e-10)
    assert ftest.df_num == k_restr
    assert_allclose(ftest.fvalue, aug.compare_f_test(res)[0], rtol=1e-8)


def test_het_white_dummy_does_not_warn():
    # the auxiliary regression of het_white has the redundant square of the
    # dummy, the user cannot do anything about a warning
    rng = np.random.default_rng(20270102)
    nobs = 100
    x = rng.standard_normal(nobs)
    dummy = np.arange(nobs) % 2
    exog = np.column_stack([np.ones(nobs), x, dummy])
    resid = rng.standard_normal(nobs) * np.exp(x / 3)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        result = smsdia.het_white(resid, exog)

    # the linearly independent squares and cross products
    aux = np.column_stack([exog, x**2, x * dummy])
    res = OLS(resid**2, aux).fit()
    lm = nobs * res.rsquared
    expected = (lm, stats.chi2.sf(lm, 4), res.fvalue, res.f_pvalue)
    assert_allclose(result, expected, rtol=1e-10)


@pytest.mark.smoke
def test_outlier_influence_funcs():
    rs = np.random.RandomState(38342002)
    x = add_constant(rs.randn(10, 2))
    y = x.sum(1) + rs.randn(10)
    res = OLS(y, x).fit()
    out_05 = oi.summary_table(res)
    # GH3344 : Check alpha has an effect
    out_01 = oi.summary_table(res, alpha=0.01)
    assert_(np.all(out_01[1][:, 6] <= out_05[1][:, 6]))
    assert_(np.all(out_01[1][:, 7] >= out_05[1][:, 7]))

    res2 = OLS(y, x[:, 0]).fit()
    oi.summary_table(res2, alpha=0.05)
    infl = res2.get_influence()
    infl.summary_table()


def test_influence_wrapped():
    from pandas import DataFrame

    d = macrodata.load_pandas().data
    # growth rates
    gs_l_realinv = 400 * np.log(d["realinv"]).diff().dropna()
    gs_l_realgdp = 400 * np.log(d["realgdp"]).diff().dropna()
    lint = d["realint"][:-1]

    # re-index these because they will not conform to lint
    gs_l_realgdp.index = lint.index
    gs_l_realinv.index = lint.index

    data = dict(const=np.ones_like(lint), lint=lint, lrealgdp=gs_l_realgdp)
    # order is important
    exog = DataFrame(data, columns=["const", "lrealgdp", "lint"])

    res = OLS(gs_l_realinv, exog).fit()

    # basic
    # already tested
    # assert_almost_equal(lsdiag['cov.scaled'],
    #                    res.cov_params().values.ravel(), decimal=12)
    # assert_almost_equal(lsdiag['cov.unscaled'],
    #                    res.normalized_cov_params.values.ravel(), decimal=12)

    infl = oi.OLSInfluence(res)

    # smoke test just to make sure it works, results separately tested
    df = infl.summary_frame()
    assert_(isinstance(df, DataFrame))

    # this test is slow
    path = Path(cur_dir).joinpath("results", "influence_lsdiag_R.json")
    with Path(path).open(encoding="utf-8") as fp:
        lsdiag = json.load(fp)

    c0, c1 = infl.cooks_distance  # TODO: what's c1, it's pvalues? -ss

    # NOTE: we get a hard-cored 5 decimals with pandas testing
    assert_almost_equal(c0, lsdiag["cooks"], 12)
    assert_almost_equal(infl.hat_matrix_diag, (lsdiag["hat"]), 12)
    assert_almost_equal(infl.resid_studentized_internal, lsdiag["std.res"], 12)

    # slow:
    dffits, dffth = infl.dffits
    assert_almost_equal(dffits, lsdiag["dfits"], 12)
    assert_almost_equal(infl.resid_studentized_external, lsdiag["stud.res"], 12)

    fn = Path(cur_dir).joinpath("results/influence_measures_R.csv")
    infl_r = pd.read_csv(fn, index_col=0)
    # not used yet:
    # infl_bool_r  = pandas.read_csv(fn, index_col=0,
    #                                converters=dict(zip(lrange(7),[conv]*7)))
    infl_r2 = np.asarray(infl_r)
    # TODO: finish wrapping this stuff
    assert_almost_equal(infl.dfbetas, infl_r2[:, :3], decimal=12)
    assert_almost_equal(infl.cov_ratio, infl_r2[:, 4], decimal=12)


def test_influence_dtype():
    # see #2148  bug when endog is integer
    y = np.ones(20)
    rs = np.random.RandomState(123)
    x = rs.randn(20, 3)
    res1 = OLS(y, x).fit()

    res2 = OLS(y * 1.0, x).fit()
    cr1 = res1.get_influence().cov_ratio
    cr2 = res2.get_influence().cov_ratio
    assert_allclose(cr1, cr2, rtol=1e-14)
    # regression test for values
    cr3 = np.array(
        [
            1.22239215,
            1.31551021,
            1.52671069,
            1.05003921,
            0.89099323,
            1.57405066,
            1.03230092,
            0.95844196,
            1.15531836,
            1.21963623,
            0.87699564,
            1.16707748,
            1.10481391,
            0.98839447,
            1.08999334,
            1.35680102,
            1.46227715,
            1.45966708,
            1.13659521,
            1.22799038,
        ]
    )
    assert_almost_equal(cr1, cr3, decimal=8)


def get_duncan_data():
    # results from R with NA -> 1. Just testing interface here because
    # outlier_test is just a wrapper
    labels = [
        "accountant",
        "pilot",
        "architect",
        "author",
        "chemist",
        "minister",
        "professor",
        "dentist",
        "reporter",
        "engineer",
        "undertaker",
        "lawyer",
        "physician",
        "welfare.worker",
        "teacher",
        "conductor",
        "contractor",
        "factory.owner",
        "store.manager",
        "banker",
        "bookkeeper",
        "mail.carrier",
        "insurance.agent",
        "store.clerk",
        "carpenter",
        "electrician",
        "RR.engineer",
        "machinist",
        "auto.repairman",
        "plumber",
        "gas.stn.attendant",
        "coal.miner",
        "streetcar.motorman",
        "taxi.driver",
        "truck.driver",
        "machine.operator",
        "barber",
        "bartender",
        "shoe.shiner",
        "cook",
        "soda.clerk",
        "watchman",
        "janitor",
        "policeman",
        "waiter",
    ]
    # Duncan's prestige data from car
    exog = [
        [1.0, 62.0, 86.0],
        [1.0, 72.0, 76.0],
        [1.0, 75.0, 92.0],
        [1.0, 55.0, 90.0],
        [1.0, 64.0, 86.0],
        [1.0, 21.0, 84.0],
        [1.0, 64.0, 93.0],
        [1.0, 80.0, 100.0],
        [1.0, 67.0, 87.0],
        [1.0, 72.0, 86.0],
        [1.0, 42.0, 74.0],
        [1.0, 76.0, 98.0],
        [1.0, 76.0, 97.0],
        [1.0, 41.0, 84.0],
        [1.0, 48.0, 91.0],
        [1.0, 76.0, 34.0],
        [1.0, 53.0, 45.0],
        [1.0, 60.0, 56.0],
        [1.0, 42.0, 44.0],
        [1.0, 78.0, 82.0],
        [1.0, 29.0, 72.0],
        [1.0, 48.0, 55.0],
        [1.0, 55.0, 71.0],
        [1.0, 29.0, 50.0],
        [1.0, 21.0, 23.0],
        [1.0, 47.0, 39.0],
        [1.0, 81.0, 28.0],
        [1.0, 36.0, 32.0],
        [1.0, 22.0, 22.0],
        [1.0, 44.0, 25.0],
        [1.0, 15.0, 29.0],
        [1.0, 7.0, 7.0],
        [1.0, 42.0, 26.0],
        [1.0, 9.0, 19.0],
        [1.0, 21.0, 15.0],
        [1.0, 21.0, 20.0],
        [1.0, 16.0, 26.0],
        [1.0, 16.0, 28.0],
        [1.0, 9.0, 17.0],
        [1.0, 14.0, 22.0],
        [1.0, 12.0, 30.0],
        [1.0, 17.0, 25.0],
        [1.0, 7.0, 20.0],
        [1.0, 34.0, 47.0],
        [1.0, 8.0, 32.0],
    ]
    endog = [
        82.0,
        83.0,
        90.0,
        76.0,
        90.0,
        87.0,
        93.0,
        90.0,
        52.0,
        88.0,
        57.0,
        89.0,
        97.0,
        59.0,
        73.0,
        38.0,
        76.0,
        81.0,
        45.0,
        92.0,
        39.0,
        34.0,
        41.0,
        16.0,
        33.0,
        53.0,
        67.0,
        57.0,
        26.0,
        29.0,
        10.0,
        15.0,
        19.0,
        10.0,
        13.0,
        24.0,
        20.0,
        7.0,
        3.0,
        16.0,
        6.0,
        11.0,
        8.0,
        41.0,
        10.0,
    ]

    return endog, exog, labels


def test_outlier_test():
    endog, exog, labels = get_duncan_data()
    ndarray_mod = OLS(endog, exog).fit()
    rstudent = [
        3.1345185839,
        -2.3970223990,
        2.0438046359,
        -1.9309187757,
        1.8870465798,
        -1.7604905300,
        -1.7040324156,
        1.6024285876,
        -1.4332485037,
        -1.1044851583,
        1.0688582315,
        1.0185271840,
        -0.9024219332,
        -0.9023876471,
        -0.8830953936,
        0.8265782334,
        0.8089220547,
        0.7682770197,
        0.7319491074,
        -0.6665962829,
        0.5227352794,
        -0.5135016547,
        0.5083881518,
        0.4999224372,
        -0.4980818221,
        -0.4759717075,
        -0.4293565820,
        -0.4114056499,
        -0.3779540862,
        0.3556874030,
        0.3409200462,
        0.3062248646,
        0.3038999429,
        -0.3030815773,
        -0.1873387893,
        0.1738050251,
        0.1424246593,
        -0.1292266025,
        0.1272066463,
        -0.0798902878,
        0.0788467222,
        0.0722556991,
        0.0505098280,
        0.0233215136,
        0.0007112055,
    ]
    unadj_p = [
        0.003177202,
        0.021170298,
        0.047432955,
        0.060427645,
        0.066248120,
        0.085783008,
        0.095943909,
        0.116738318,
        0.159368890,
        0.275822623,
        0.291386358,
        0.314400295,
        0.372104049,
        0.372122040,
        0.382333561,
        0.413260793,
        0.423229432,
        0.446725370,
        0.468363101,
        0.508764039,
        0.603971990,
        0.610356737,
        0.613905871,
        0.619802317,
        0.621087703,
        0.636621083,
        0.669911674,
        0.682917818,
        0.707414459,
        0.723898263,
        0.734904667,
        0.760983108,
        0.762741124,
        0.763360242,
        0.852319039,
        0.862874018,
        0.887442197,
        0.897810225,
        0.899398691,
        0.936713197,
        0.937538115,
        0.942749758,
        0.959961394,
        0.981506948,
        0.999435989,
    ]
    bonf_p = [
        0.1429741,
        0.9526634,
        2.1344830,
        2.7192440,
        2.9811654,
        3.8602354,
        4.3174759,
        5.2532243,
        7.1716001,
        12.4120180,
        13.1123861,
        14.1480133,
        16.7446822,
        16.7454918,
        17.2050103,
        18.5967357,
        19.0453245,
        20.1026416,
        21.0763395,
        22.8943818,
        27.1787396,
        27.4660532,
        27.6257642,
        27.8911043,
        27.9489466,
        28.6479487,
        30.1460253,
        30.7313018,
        31.8336506,
        32.5754218,
        33.0707100,
        34.2442399,
        34.3233506,
        34.3512109,
        38.3543568,
        38.8293308,
        39.9348989,
        40.4014601,
        40.4729411,
        42.1520939,
        42.1892152,
        42.4237391,
        43.1982627,
        44.1678127,
        44.9746195,
    ]
    bonf_p = np.array(bonf_p)
    bonf_p[bonf_p > 1] = 1
    sorted_labels = [
        "minister",
        "reporter",
        "contractor",
        "insurance.agent",
        "machinist",
        "store.clerk",
        "conductor",
        "factory.owner",
        "mail.carrier",
        "streetcar.motorman",
        "carpenter",
        "coal.miner",
        "bartender",
        "bookkeeper",
        "soda.clerk",
        "chemist",
        "RR.engineer",
        "professor",
        "electrician",
        "gas.stn.attendant",
        "auto.repairman",
        "watchman",
        "banker",
        "machine.operator",
        "dentist",
        "waiter",
        "shoe.shiner",
        "welfare.worker",
        "plumber",
        "physician",
        "pilot",
        "engineer",
        "accountant",
        "lawyer",
        "undertaker",
        "barber",
        "store.manager",
        "truck.driver",
        "cook",
        "janitor",
        "policeman",
        "architect",
        "teacher",
        "taxi.driver",
        "author",
    ]

    res2 = np.c_[rstudent, unadj_p, bonf_p]
    res = oi.outlier_test(ndarray_mod, method="b", labels=labels, order=True)
    np.testing.assert_almost_equal(res.values, res2, 7)
    np.testing.assert_equal(res.index.tolist(), sorted_labels)  # pylint: disable-msg=E1103

    data = pd.DataFrame(
        np.column_stack((endog, exog)),
        columns=["y", "const", "var1", "var2"],
        index=labels,
    )

    # check `order` with pandas bug in #3971
    res_pd = OLS.from_formula("y ~ 0 + const + var1 + var2", data).fit()

    res_outl2 = oi.outlier_test(res_pd, method="b", order=True)
    assert_almost_equal(res_outl2.values, res2, 7)
    assert_equal(res_outl2.index.tolist(), sorted_labels)

    res_outl1 = res_pd.outlier_test(method="b")
    res_outl1 = res_outl1.sort_values(["unadj_p"], ascending=True)
    assert_almost_equal(res_outl1.values, res2, 7)
    assert_equal(res_outl1.index.tolist(), sorted_labels)
    assert_array_equal(res_outl2.index, res_outl1.index)

    # additional keywords in method
    res_outl3 = res_pd.outlier_test(method="b", order=True)
    assert_equal(res_outl3.index.tolist(), sorted_labels)
    res_outl4 = res_pd.outlier_test(method="b", order=True, cutoff=0.15)
    assert_equal(res_outl4.index.tolist(), sorted_labels[:1])


def test_ljungbox_dof_adj():
    data = sunspots.load_pandas().data["SUNACTIVITY"]
    res = AutoReg(data, 4).fit()
    resid = res.resid
    res1 = smsdia.acorr_ljungbox(resid, lags=10)
    res2 = smsdia.acorr_ljungbox(resid, lags=10, model_df=4)
    assert_allclose(res1.iloc[:, 0], res2.iloc[:, 0])
    assert np.all(np.isnan(res2.iloc[:4, 1]))
    assert np.all(res2.iloc[4:, 1] <= res1.iloc[4:, 1])


def test_ljungbox_auto_lag_selection():
    data = sunspots.load_pandas().data["SUNACTIVITY"]
    res = AutoReg(data, 4).fit()
    resid = res.resid
    res1 = smsdia.acorr_ljungbox(resid, auto_lag=True)
    res2 = smsdia.acorr_ljungbox(resid, model_df=4, auto_lag=True)
    assert_allclose(res1.iloc[:, 0], res2.iloc[:, 0])
    # TODO: compare selected lags with Stata/ R to confirm
    # that corect auto_lag is selected
    assert res1.shape[0] >= 1
    assert res2.shape[0] >= 1
    assert np.all(np.isnan(res2.iloc[:4, 1]))
    assert np.all(res2.iloc[4:, 1] <= res1.iloc[4:, 1])


def test_ljungbox_auto_lag_whitenoise():
    rs = np.random.RandomState(38342003)
    data = rs.randn(1000)  # white noise process
    res = smsdia.acorr_ljungbox(data, auto_lag=True)
    # TODO: compare selected lags with Stata/ R to confirm
    # that correct auto_lag is selected
    assert res.shape[0] >= 1  # auto lag selected must be at least 1


def test_ljungbox_auto_lag_selects_the_lag_not_the_index():
    # q_sacf[j] is the penalised criterion for lag j + 1, so the index of the
    # maximum must be converted to a lag. On an MA(7) the only autocorrelation
    # is at lag 7, so the automatic rule has to select 7.
    rs = np.random.RandomState(20090151)
    e = rs.standard_normal(307)
    y = e[7:] + 0.6 * e[:-7]
    res = smsdia.acorr_ljungbox(y, auto_lag=True)
    assert res.shape[0] == 7
    assert res["lb_pvalue"].iloc[-1] < 1e-6
    # the same series scored at the lag one below is not significant at 5%,
    # so the off-by-one changed the conclusion of the test, not just the lag
    assert smsdia.acorr_ljungbox(y, lags=[6])["lb_pvalue"].iloc[0] > 0.05


def test_ljungbox_auto_lag_threshold_excludes_lag_zero():
    # The threshold metric maximises |rho_j| over j >= 1. sacf[0] is identically
    # 1, so including it pinned the metric at sqrt(nobs) and the comparison
    # became nobs <= 2.4 * log(nobs), which is false for every nobs. The first
    # penalty branch was therefore unreachable and the rule always used 2 * p.
    rs = np.random.RandomState(21)
    data = rs.standard_normal(500)

    sacf = acf(data, nlags=len(data) - 1, fft=False)
    assert np.abs(sacf).max() == sacf[0] == 1.0
    threshold = np.sqrt(2.4 * np.log(len(data)))
    assert np.abs(sacf[1:]).max() * np.sqrt(len(data)) <= threshold
    assert np.abs(sacf).max() * np.sqrt(len(data)) > threshold

    # This is white noise, so the heavier penalty applies and the rule should
    # collapse to a single lag. Under the 2 * p penalty it selected ten.
    assert smsdia.acorr_ljungbox(data, auto_lag=True).shape[0] == 1


def _escanciano_lobato_data(name):
    if name == "sunspots":
        return np.diff(sunspots.load_pandas().data["SUNACTIVITY"])
    elif name == "ma7":
        e = np.random.RandomState(20090151).standard_normal(307)
        return e[7:] + 0.6 * e[:-7]
    data = macrodata.load_pandas().data
    if name == "gdp":
        return 400 * np.diff(np.log(data["realgdp"]))
    return np.diff(data["infl"])


@pytest.mark.parametrize(
    "name, maxlag, statistic, pvalue",
    [
        ("gdp", 5, 21.8304043299, 2.97842845604e-06),
        ("gdp", 10, 21.8304043299, 2.97842845604e-06),
        ("gdp", 20, 21.8304043299, 2.97842845604e-06),
        ("infl", 5, 12.5747624016, 0.000390990949014),
        ("infl", 10, 12.5747624016, 0.000390990949014),
        ("infl", 20, 12.5747624016, 0.000390990949014),
        ("ma7", 5, 3.45849850248, 0.0629274335071),
        ("ma7", 10, 43.2851938037, 4.73150322679e-11),
        ("ma7", 20, 43.2851938037, 4.73150322679e-11),
        ("sunspots", 5, 172.28816569, 2.34113973666e-39),
        ("sunspots", 10, 321.694803526, 6.19069400764e-72),
        ("sunspots", 20, 544.167867255, 2.33737379344e-120),
    ],
)
def test_escanciano_lobato_r(name, maxlag, statistic, pvalue):
    # Auto.Q(x, lags=maxlag) of the R package vrtest 1.0, and
    # pchisq(Stat, 1, lower.tail=FALSE)
    x = _escanciano_lobato_data(name)
    res = smsdia.acorr_escanciano_lobato(x, maxlag=maxlag)
    assert_allclose(res.statistic, statistic, rtol=1e-9)
    assert_allclose(res.pvalue, pvalue, rtol=1e-9)
    if maxlag == 10:
        assert smsdia.acorr_escanciano_lobato(x) == res
        assert smsdia.acorr_escanciano_lobato(pd.Series(x)) == res
    # Auto.Q does not return the number of lags. The autocorrelation of the
    # MA(7) is at lag 7.
    if name == "ma7":
        assert res.lags == (1 if maxlag == 5 else 7)


def test_escanciano_lobato_size_arch():
    # No autocorrelation, but ARCH effects. The Ljung-Box test with an automatic
    # lag rejects more than 20% of the samples at the 5% level. 1000 samples
    # give a standard error of 0.7%.
    rng = np.random.default_rng(20270101)
    e = rng.standard_normal((350, 1000))
    x = np.zeros_like(e)
    x[0] = e[0]
    for t in range(1, 350):
        x[t] = np.sqrt(0.5 + 0.5 * x[t - 1] ** 2) * e[t]
    pvalues = [smsdia.acorr_escanciano_lobato(col).pvalue for col in x[50:].T]
    assert 0.03 < np.mean(np.array(pvalues) < 0.05) < 0.085


@pytest.mark.parametrize("maxlag", [0, -1, 50])
def test_escanciano_lobato_invalid_maxlag(maxlag):
    x = np.random.default_rng(0).standard_normal(50)
    with pytest.raises(ValueError, match="maxlag must be at least 1"):
        smsdia.acorr_escanciano_lobato(x, maxlag=maxlag)


def test_ljungbox_auto_lag_boxpierce():
    # With boxpierce=True the automatic lag maximises the penalised Box-Pierce
    # statistic n * sum(rho_j ** 2) of Escanciano and Lobato (2009) instead of
    # the Ljung-Box statistic. On this short MA(3) series the two choose
    # different lags.
    rs = np.random.default_rng(41)
    e = rs.standard_normal(43)
    y = e[3:] + 0.5 * e[:-3]
    nobs = y.shape[0]
    lags = np.arange(1, nobs)
    rho = acf(y, nlags=nobs - 1, fft=False)[1:]
    if np.abs(rho).max() * np.sqrt(nobs) <= np.sqrt(2.4 * np.log(nobs)):
        penalty = lags * np.log(nobs)
    else:
        penalty = 2 * lags
    bp_lag = np.argmax(nobs * np.cumsum(rho**2) - penalty) + 1
    q_lb = nobs * (nobs + 2) * np.cumsum(rho**2 / (nobs - lags))
    lb_lag = np.argmax(q_lb - penalty) + 1
    assert (bp_lag, lb_lag) == (3, 11)

    res = smsdia.acorr_ljungbox(y, auto_lag=True, boxpierce=True)
    assert_equal(res.index.to_numpy(), np.arange(1, bp_lag + 1))
    assert_allclose(res["bp_stat"], nobs * np.cumsum(rho**2)[:bp_lag], rtol=1e-10)
    assert_allclose(res["lb_stat"], q_lb[:bp_lag], rtol=1e-10)
    res_lb = smsdia.acorr_ljungbox(y, auto_lag=True)
    assert_equal(res_lb.index.to_numpy(), np.arange(1, lb_lag + 1))


@pytest.mark.parametrize(
    "lags, msg",
    [
        (0, r"got 0 \(nobs=50\)"),
        (-3, r"got -3 \(nobs=50\)"),
        ([0], r"got a smallest lag of 0 \(nobs=50\)"),
        ([0, 1], r"got a smallest lag of 0 \(nobs=50\)"),
        ([0, 2], r"got a smallest lag of 0 \(nobs=50\)"),
        ([-1, 2], r"got a smallest lag of -1 \(nobs=50\)"),
        ([-1, -2], r"got a smallest lag of -2 \(nobs=50\)"),
        ([], r"got an empty lags \(nobs=50\)"),
    ],
)
def test_ljungbox_rejects_lag_zero(lags, msg):
    # Lag 0 indexed the cumulative sum at -1, so it silently returned the
    # statistic for the largest lag. An empty lag list failed with a reduction
    # error instead of a message about the lags.
    data = np.random.default_rng(7).standard_normal(50)
    with pytest.raises(ValueError, match="lags must be positive integers, " + msg):
        smsdia.acorr_ljungbox(data, lags=lags)


@pytest.mark.parametrize("period", [None, 4])
def test_ljungbox_default_lags_short_series(period):
    # nobs // 5 is 0, so the default number of lags is empty
    data = np.random.default_rng(7).standard_normal(3)
    with pytest.raises(ValueError, match="default number of lags is below 1"):
        smsdia.acorr_ljungbox(data, period=period)
    # explicit lags still work
    res = smsdia.acorr_ljungbox(data, lags=[1])
    assert res.shape[0] == 1


def test_ljungbox_valid_lags_match_single_lag():
    data = np.random.default_rng(7).standard_normal(50)
    # Valid lags give the same values as each lag computed on its own.
    both = smsdia.acorr_ljungbox(data, lags=[1, 2])
    lag1 = smsdia.acorr_ljungbox(data, lags=[1])
    lag2 = smsdia.acorr_ljungbox(data, lags=[2])
    assert both.shape[0] == 2
    assert_allclose(both["lb_stat"].to_numpy()[0], lag1["lb_stat"].to_numpy()[0])
    assert_allclose(both["lb_stat"].to_numpy()[1], lag2["lb_stat"].to_numpy()[0])


@pytest.mark.parametrize(
    "lags",
    [[1.5, 3], (1.5, 3.0), np.array([1.5, 3.0]), pd.Series([1.5, 3.0])],
    ids=["list", "tuple", "ndarray", "Series"],
)
def test_ljungbox_non_integer_lags_deprecated(lags):
    # Non-integer lags were truncated silently, so [1.5, 3] reported lags 1
    # and 3. They warn now and will raise a ValueError in 0.18.0.
    data = np.random.default_rng(7).standard_normal(50)
    expected = smsdia.acorr_ljungbox(data, lags=[1, 3])
    msg = r"lags must be integers, but contains \[1.5\].*ValueError in statsmodels 0.18"
    with pytest.warns(FutureWarning, match=msg) as record:
        res = smsdia.acorr_ljungbox(data, lags=lags)
    # the warning points at the caller
    assert record[0].filename == __file__
    assert_frame_equal(res, expected)


@pytest.mark.parametrize(
    "lags",
    [[1, 3], [1.0, 3.0], np.array([1, 3], dtype=np.int32), pd.Series([1.0, 3.0])],
    ids=["list", "float-list", "int32", "float-Series"],
)
def test_ljungbox_integer_lags_no_warning(lags):
    # integers, also stored as floats, are the lags reported
    data = np.random.default_rng(7).standard_normal(50)
    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        res = smsdia.acorr_ljungbox(data, lags=lags, boxpierce=True)
    assert_equal(res.index.to_numpy(), [1, 3])
    # the Box-Pierce statistic is nobs times the sum of squared
    # autocorrelations up to the lag
    demeaned = data - data.mean()
    rho = [demeaned[k:] @ demeaned[:-k] / (demeaned @ demeaned) for k in (1, 2, 3)]
    bp = 50 * np.cumsum(np.square(rho))[[0, 2]]
    assert_allclose(res["bp_stat"], bp, rtol=1e-10)


def test_ljungbox_non_integer_lag_rejected_without_warning():
    # a non-integer lag that is truncated to 0 already raises, so it does not
    # warn about a change in 0.18.0
    data = np.random.default_rng(7).standard_normal(50)
    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        with pytest.raises(ValueError, match="got a smallest lag of 0"):
            smsdia.acorr_ljungbox(data, lags=[0.5, 3])


def test_ljungbox_errors_warnings():
    data = sunspots.load_pandas().data["SUNACTIVITY"]
    with pytest.raises(ValueError, match="model_df must"):
        smsdia.acorr_ljungbox(data, model_df=-1)
    with pytest.raises(ValueError, match="period must"):
        smsdia.acorr_ljungbox(data, model_df=-1, period=1)
    with pytest.raises(ValueError, match="period must"):
        smsdia.acorr_ljungbox(data, model_df=-1, period=-2)
    smsdia.acorr_ljungbox(data)
    ret = smsdia.acorr_ljungbox(data, lags=10)
    assert isinstance(ret, pd.DataFrame)


@pytest.mark.parametrize("return_df", [True, False])
def test_ljungbox_return_df_deprecated(return_df):
    data = sunspots.load_pandas().data["SUNACTIVITY"]
    expected = smsdia.acorr_ljungbox(data, lags=10)
    with pytest.warns(FutureWarning, match="return_df is unused") as record:
        res = smsdia.acorr_ljungbox(data, lags=10, return_df=return_df)
    # the warning points at the caller
    assert record[0].filename == __file__
    assert isinstance(res, pd.DataFrame)
    pd.testing.assert_frame_equal(res, expected)


@pytest.mark.filterwarnings("error:return_df is unused:FutureWarning")
def test_ljungbox_return_df_not_passed_no_warning():
    data = sunspots.load_pandas().data["SUNACTIVITY"]
    smsdia.acorr_ljungbox(data, lags=10)
    smsdia.acorr_ljungbox(data, lags=10, return_df=None)


def test_ljungbox_period():
    data = sunspots.load_pandas().data["SUNACTIVITY"]
    ar_res = AutoReg(data, 4).fit()
    res = smsdia.acorr_ljungbox(ar_res.resid, period=13)
    res2 = smsdia.acorr_ljungbox(ar_res.resid, lags=26)
    assert_frame_equal(res, res2)


@pytest.mark.parametrize("cov_type", ["nonrobust", "HC0"])
def test_encompasing_direct(cov_type):
    rs = np.random.RandomState(38342002)
    x = rs.standard_normal((500, 2))
    e = rs.standard_normal((500, 1))
    x_extra = rs.standard_normal((500, 2))
    z_extra = rs.standard_normal((500, 3))
    y = x @ np.ones((2, 1)) + e
    x1 = np.hstack([x[:, :1], x_extra])
    z1 = np.hstack([x, z_extra])
    res1 = OLS(y, x1).fit()
    res2 = OLS(y, z1).fit()
    df = smsdia.compare_encompassing(res1, res2, cov_type=cov_type)

    direct1 = OLS(y, np.hstack([x1, x[:, 1:], z_extra])).fit(cov_type=cov_type)
    r1 = np.zeros((4, 3 + 1 + 3))
    r1[:, -4:] = np.eye(4)
    direct_test_1 = direct1.wald_test(r1, use_f=True, scalar=True)
    expected = (
        float(np.squeeze(direct_test_1.statistic)),
        float(np.squeeze(direct_test_1.pvalue)),
        int(direct_test_1.df_num),
        int(direct_test_1.df_denom),
    )
    assert_allclose(np.asarray(df.loc["x"]), expected, atol=1e-8)

    direct2 = OLS(y, np.hstack([z1, x_extra])).fit(cov_type=cov_type)
    r2 = np.zeros((2, 2 + 3 + 2))
    r2[:, -2:] = np.eye(2)
    direct_test_2 = direct2.wald_test(r2, use_f=True, scalar=True)
    expected = (
        float(np.squeeze(direct_test_2.statistic)),
        float(np.squeeze(direct_test_2.pvalue)),
        int(direct_test_2.df_num),
        int(direct_test_2.df_denom),
    )
    assert_allclose(np.asarray(df.loc["z"]), expected, atol=1e-8)


def test_encompasing_error():
    rs = np.random.RandomState(38342001)
    x = rs.standard_normal((500, 2))
    e = rs.standard_normal((500, 1))
    z_extra = rs.standard_normal((500, 3))
    y = x @ np.ones((2, 1)) + e
    z = np.hstack([x, z_extra])
    res1 = OLS(y, x).fit()
    res2 = OLS(y, z).fit()
    with pytest.raises(ValueError, match="The exog in results_x"):
        smsdia.compare_encompassing(res1, res2)
    with pytest.raises(TypeError, match="results_z must come from a linear"):
        smsdia.compare_encompassing(res1, 2)
    with pytest.raises(TypeError, match="results_x must come from a linear"):
        smsdia.compare_encompassing(4, 2)


@pytest.mark.parametrize("model_class", [WLS, GLS])
@pytest.mark.parametrize("cov_type", ["nonrobust", "HC0"])
@pytest.mark.parametrize("use_f", [False, True])
def test_reset_preserves_weighting(model_class, cov_type, use_f):
    # The auxiliary regression must use the same whitening as the original fit.
    rng = np.random.default_rng(8675309)
    nobs = 100
    x = rng.standard_normal((nobs, 2))
    exog = add_constant(x)
    y = 1 + 2 * x[:, 0] - x[:, 1] + x[:, 0] ** 2 + rng.standard_normal(nobs)
    weights = np.exp(rng.standard_normal(nobs))
    weights_before = weights.copy()
    if model_class is WLS:
        model_kwds = {"weights": weights}
    else:
        model_kwds = {"sigma": 1 / weights}

    res = model_class(y, exog, **model_kwds).fit()
    actual = smsdia.linear_reset(res, power=2, use_f=use_f, cov_type=cov_type)

    aug_exog = np.column_stack([exog, res.fittedvalues**2])
    aux_res = model_class(y, aug_exog, **model_kwds).fit(cov_type=cov_type)
    r_matrix = np.eye(1, aug_exog.shape[1], k=aug_exog.shape[1] - 1)
    expected = aux_res.wald_test(r_matrix, use_f=use_f, scalar=True)

    assert_allclose(actual.statistic, expected.statistic, rtol=1e-12)
    assert_allclose(actual.pvalue, expected.pvalue, rtol=1e-12)
    assert actual.distribution == expected.distribution
    assert_allclose(actual.dist_args, expected.dist_args, rtol=0, atol=0)
    assert_array_equal(weights, weights_before)


def test_reset_preserves_dense_gls_covariance():
    rng = np.random.default_rng(8675310)
    nobs = 80
    x = rng.standard_normal((nobs, 2))
    exog = add_constant(x)
    y = 1 + 2 * x[:, 0] - x[:, 1] + x[:, 0] ** 2 + rng.standard_normal(nobs)
    distances = np.abs(np.subtract.outer(np.arange(nobs), np.arange(nobs)))
    sigma = 0.5**distances
    sigma_before = sigma.copy()

    res = GLS(y, exog, sigma=sigma).fit()
    actual = smsdia.linear_reset(res, power=2, use_f=True, cov_type="HC0")

    aug_exog = np.column_stack([exog, res.fittedvalues**2])
    aux_res = GLS(y, aug_exog, sigma=sigma).fit(cov_type="HC0")
    r_matrix = np.eye(1, aug_exog.shape[1], k=aug_exog.shape[1] - 1)
    expected = aux_res.wald_test(r_matrix, use_f=True, scalar=True)

    assert_allclose(actual.statistic, expected.statistic, rtol=1e-12)
    assert_allclose(actual.pvalue, expected.pvalue, rtol=1e-12)
    assert actual.distribution == expected.distribution
    assert_allclose(actual.dist_args, expected.dist_args, rtol=0, atol=0)
    assert_array_equal(sigma, sigma_before)


# Reference values from R 4.6.2 with car 3.1.5 and sandwich 3.1.3. The data are
# generated as in the two tests above (seeds 8675309 and 8675310) and written
# to csv with 17 digits. The auxiliary regression uses the same weights or
# covariance as the original fit and adds the squared fitted values of that fit.
# WLS, weights w, fv the fitted values of the original fit:
#   m <- lm(y ~ x1 + x2, data = d, weights = w); d$fv <- fitted(m)
#   m2 <- lm(y ~ x1 + x2 + I(fv^2), data = d, weights = w)
#   linearHypothesis(m2, "I(fv^2) = 0")  # F and Pr(>F)
#   linearHypothesis(m2, "I(fv^2) = 0", vcov = vcovHC(m2, type = "HC0"),
#                    test = "F")
# GLS with sigma = 0.5^|i - j|: S = L L' (L <- t(chol(S))) and y, the columns
# of X and of cbind(X, fv^2) are premultiplied by the inverse of L
# (forwardsolve(L, v)); fv is the fitted value of the whitened fit mapped back
# by X %*% coef. The same two linearHypothesis calls are applied to the lm of
# the whitened data on the whitened augmented design (formula without
# intercept).
@pytest.mark.parametrize(
    "case, cov_type, f_stat, f_pvalue",
    [
        ("wls", "nonrobust", 41.7185783659091, 4.33224613429945e-09),
        ("wls", "HC0", 29.2203495781763, 4.70725866822008e-07),
        ("gls", "nonrobust", 23.9739675431011, 5.36064830884372e-06),
        ("gls", "HC0", 14.8033403650459, 0.000246604653954206),
    ],
    ids=["wls-nonrobust", "wls-HC0", "gls-dense-nonrobust", "gls-dense-HC0"],
)
def test_reset_weighting_r_reference(case, cov_type, f_stat, f_pvalue):
    if case == "wls":
        rng = np.random.default_rng(8675309)
        nobs = 100
    else:
        rng = np.random.default_rng(8675310)
        nobs = 80
    x = rng.standard_normal((nobs, 2))
    exog = add_constant(x)
    y = 1 + 2 * x[:, 0] - x[:, 1] + x[:, 0] ** 2 + rng.standard_normal(nobs)
    if case == "wls":
        res = WLS(y, exog, weights=np.exp(rng.standard_normal(nobs))).fit()
    else:
        distances = np.abs(np.subtract.outer(np.arange(nobs), np.arange(nobs)))
        res = GLS(y, exog, sigma=0.5**distances).fit()

    actual = smsdia.linear_reset(res, power=2, use_f=True, cov_type=cov_type)

    # rtol: R prints 15 significant digits and a tail p-value amplifies the
    # rounding of the statistic, the observed differences are below 1e-13
    assert_allclose(actual.statistic, f_stat, rtol=1e-10)
    assert_allclose(actual.pvalue, f_pvalue, rtol=1e-10)


def test_reset_ols_does_not_pass_weights():
    rng = np.random.default_rng(8675309)
    x = add_constant(rng.standard_normal((100, 2)))
    y = rng.standard_normal(100)
    res = OLS(y, x).fit()
    with warnings.catch_warnings():
        warnings.simplefilter("error", ValueWarning)
        smsdia.linear_reset(res, power=2)


@pytest.mark.smoke
@pytest.mark.parametrize("power", [2, 3])
@pytest.mark.parametrize("test_type", ["fitted", "exog", "princomp"])
@pytest.mark.parametrize("use_f", [True, False])
@pytest.mark.parametrize(
    "cov",
    [
        dict(cov_type="nonrobust", cov_kwds={}),
        dict(cov_type="HC0", cov_kwds={}),
    ],
)
def test_reset_smoke(power, test_type, use_f, cov):
    rs = np.random.RandomState(32320967 + power + int(use_f))
    x = add_constant(rs.standard_normal((1000, 3)))
    e = rs.standard_normal((1000, 1))
    x = np.hstack([x, x[:, 1:] ** 2])
    y = x @ np.ones((7, 1)) + e
    res = OLS(y, x[:, :4]).fit()
    smsdia.linear_reset(res, power=power, test_type=test_type, use_f=use_f, **cov)


@pytest.mark.parametrize(
    "power",
    [3, np.int64(3), np.int32(3), 3.0],
    ids=["int", "int64", "int32", "float"],
)
def test_reset_int_like_power(power):
    # A NumPy integer or an integral float is the maximum power. The list of
    # powers, which takes the other branch, is the reference.
    rng = np.random.default_rng(20261126)
    x = add_constant(rng.standard_normal((200, 2)))
    y = x @ np.ones(3) + x[:, 1] ** 2 + rng.standard_normal(200)
    res = OLS(y, x).fit()
    expected = smsdia.linear_reset(res, power=[2, 3])
    actual = smsdia.linear_reset(res, power=power)
    assert_allclose(actual.statistic, expected.statistic, rtol=1e-12)
    assert_allclose(actual.pvalue, expected.pvalue, rtol=1e-12)


@pytest.mark.parametrize(
    "power, used",
    [
        ([2.5, 3], [2, 3]),
        (np.array([2.0, 3.7]), [2, 3]),
        ([2, 4.5], [2, 4]),
    ],
    ids=["list", "ndarray", "last"],
)
def test_reset_non_integer_power_deprecated(power, used):
    # Non-integer powers in a list were truncated silently. They warn now and
    # will raise a ValueError in 0.18.0.
    rng = np.random.default_rng(20261129)
    x = add_constant(rng.standard_normal((200, 2)))
    y = x @ np.ones(3) + x[:, 1] ** 2 + rng.standard_normal(200)
    res = OLS(y, x).fit()
    with pytest.warns(FutureWarning, match="power must be integers") as record:
        actual = smsdia.linear_reset(res, power=power)
    assert record[0].filename == __file__
    assert "ValueError in statsmodels 0.18.0" in str(record[0].message)
    # The Wald test of the powers of the fitted values that are used
    fitted = res.fittedvalues
    aug = OLS(y, np.column_stack([x] + [fitted**p for p in used])).fit()
    expected = aug.wald_test(np.eye(2, 5, k=3), use_f=False, scalar=True)
    assert_allclose(actual.statistic, expected.statistic, rtol=1e-10)
    assert_allclose(actual.pvalue, expected.pvalue, rtol=1e-10)
    # integer powers, also stored as floats, do not warn
    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        for integral in (used, np.asarray(used, dtype=float)):
            res_int = smsdia.linear_reset(res, power=integral)
            assert_allclose(res_int.statistic, expected.statistic, rtol=1e-10)


@pytest.mark.parametrize("power", [[1.5, 3], [2.5, 2.7], 2.5])
def test_reset_invalid_non_integer_power_no_warning(power):
    # non-integer powers that are invalid once truncated already raise, so
    # they do not warn about a change in 0.18.0
    rng = np.random.default_rng(20261129)
    x = add_constant(rng.standard_normal((200, 2)))
    y = x @ np.ones(3) + rng.standard_normal(200)
    res = OLS(y, x).fit()
    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        with pytest.raises(ValueError, match="distinct integers all >= 2"):
            smsdia.linear_reset(res, power=power)


@pytest.mark.parametrize("power", [True, np.True_], ids=["True", "np.True_"])
def test_reset_bool_power(power):
    # A bool is not a power: True was rejected as a maximum power below 2,
    # and is now rejected as a list of powers
    rng = np.random.default_rng(20261126)
    x = add_constant(rng.standard_normal((200, 2)))
    y = x @ np.ones(3) + rng.standard_normal(200)
    res = OLS(y, x).fit()
    with pytest.raises(ValueError, match="distinct integers all >= 2"):
        smsdia.linear_reset(res, power=power)


def test_reset_errors():
    rng = np.random.default_rng(20261127)
    x = add_constant(rng.standard_normal((50, 2)))
    y = x @ np.ones(3) + rng.standard_normal(50)
    res = OLS(y, x).fit()
    with pytest.raises(TypeError, match="result must come from a linear"):
        smsdia.linear_reset(y)
    with pytest.raises(ValueError, match="exog contains only a constant"):
        smsdia.linear_reset(OLS(y, np.ones(50)).fit())
    with pytest.raises(ValueError, match="power must be >= 2"):
        smsdia.linear_reset(res, power=1)
    with pytest.raises(ValueError, match="power must be an integer or list"):
        smsdia.linear_reset(res, power="two")
    binary = np.column_stack([np.ones(50), np.arange(50) % 2])
    res_binary = OLS(y, binary).fit()
    with pytest.raises(ValueError, match="only constant or binary"):
        smsdia.linear_reset(res_binary, test_type="exog")


@pytest.mark.parametrize("units", [1, 1e6, 1e9])
@pytest.mark.parametrize(
    "test_type, cov_type, f_stat",
    [
        ("fitted", "nonrobust", 188.382328923234),
        ("fitted", "HC1", 153.246589854338),
        ("exog", "nonrobust", 71.1997965062916),
        ("exog", "HC1", 60.814011049962),
    ],
)
def test_reset_large_units_r_reference(units, test_type, cov_type, f_stat):
    # R 4.6.2, lmtest 0.9.40 and sandwich 3.1.3: resettest(f, 2:3, type) with
    # type "fitted" or "regressor", and vcov = vcovHC(x, "HC1") for HC1, on
    # data divided by 1000, the statistic does not depend on the units
    data = macrodata.load_pandas().data
    columns = ["realcons", "realgdp", "realdpi"]
    data[columns] = data[columns] * units
    exog = add_constant(data[["realgdp", "realdpi", "tbilrate"]])
    res = OLS(data["realcons"], exog).fit()
    with warnings.catch_warnings():
        warnings.simplefilter("error", ValueWarning)
        actual = smsdia.linear_reset(
            res, test_type=test_type, use_f=True, cov_type=cov_type
        )
    assert actual.df_num == (2 if test_type == "fitted" else 6)
    # rtol: the references differ from each other by up to 1e-10
    assert_allclose(actual.statistic, f_stat, rtol=1e-8)


@pytest.mark.parametrize(
    "test_type, f_stat, df_num",
    [("fitted", 18.0295230281512, 3), ("exog", 24.310393426216, 6)],
)
def test_reset_years_r_reference(test_type, f_stat, df_num):
    # R 4.6.2, lmtest 0.9.40: resettest(infl ~ I(year - 1984) + unemp, 2:4)
    # with type "fitted" or "regressor". The powers of years that are not
    # centred are numerically collinear, also in resettest with "regressor"
    data = macrodata.load_pandas().data
    res = OLS(data["infl"], add_constant(data[["year", "unemp"]])).fit()
    actual = smsdia.linear_reset(res, power=4, test_type=test_type, use_f=True)
    assert actual.df_num == df_num
    assert_allclose(actual.statistic, f_stat, rtol=1e-8)


@pytest.mark.parametrize(
    "k_constant, power", [(1, [2, 4]), (1, [3]), (0, 3), (0, [2, 4])]
)
def test_reset_not_centred(k_constant, power):
    # with gaps in the powers, or without a constant, centring would change
    # the hypothesis, the powers are only scaled
    rng = np.random.default_rng(20261231)
    x = rng.standard_normal((200, 2)) + 1
    exog = add_constant(x)[:, 1 - k_constant :]
    endog = x @ [1.0, 1.0] + 0.2 * x[:, 0] ** 2 + rng.standard_normal(200)
    res = OLS(endog, exog).fit()
    actual = smsdia.linear_reset(res, power=power, use_f=True)

    used = [2, 3] if power == 3 else power
    fitted = res.fittedvalues[:, None]
    aug_exog = np.column_stack([exog] + [fitted**p for p in used])
    r_matrix = np.eye(len(used), aug_exog.shape[1], k=exog.shape[1])
    expected = OLS(endog, aug_exog).fit().wald_test(r_matrix, use_f=True)
    assert_allclose(actual.statistic, expected.statistic, rtol=1e-8)


def test_reset_collinear_exog_large_units():
    # a duplicated column does not change the fitted values or their powers
    data = macrodata.load_pandas().data
    data[["realcons", "realgdp"]] = data[["realcons", "realgdp"]] * 1e6
    exog = add_constant(data[["realgdp", "tbilrate"]]).to_numpy()
    endog = data["realcons"].to_numpy()
    expected = smsdia.linear_reset(OLS(endog, exog).fit(), use_f=True)
    with pytest.warns(SingularMatrixWarning):
        res = OLS(endog, np.column_stack([exog, exog[:, 2]])).fit()
    with pytest.warns(SingularMatrixWarning):
        actual = smsdia.linear_reset(res, use_f=True)
    assert actual.df_num == expected.df_num == 2
    assert_allclose(actual.statistic, expected.statistic, rtol=1e-8)


def _three_value_data():
    rng = np.random.default_rng(12345)
    x = rng.standard_normal(200)
    count = rng.integers(0, 3, 200).astype(float)
    exog = np.column_stack([np.ones(200), x, count])
    endog = 1 + x + count + 0.3 * x**2 + rng.standard_normal(200)
    return endog, exog


@pytest.mark.filterwarnings(
    "ignore::statsmodels.tools.sm_exceptions.SingularMatrixWarning"
)
@pytest.mark.parametrize("units", [1, 1000, 0.001])
@pytest.mark.parametrize("cov_type", ["nonrobust", "HC1", "HC3"])
def test_reset_redundant_powers(units, cov_type):
    # the cube of a regressor with 3 values is redundant and is not tested
    endog, exog = _three_value_data()
    res = OLS(endog, exog * [1, 1, units]).fit()
    with warnings.catch_warnings():
        warnings.simplefilter("error", ValueWarning)
        actual = smsdia.linear_reset(
            res, test_type="exog", use_f=True, cov_type=cov_type
        )

    x, count = exog[:, 1], exog[:, 2]
    aug_exog = np.column_stack([exog, x**2, x**3, count**2])
    r_matrix = np.eye(3, 6, k=3)
    aug_res = OLS(endog, aug_exog).fit(cov_type=cov_type)
    expected = aug_res.wald_test(r_matrix, use_f=True, scalar=True)
    assert actual.df_num == 3
    assert actual.df_denom == 194
    assert_allclose(actual.statistic, expected.statistic, rtol=1e-8)


@pytest.mark.parametrize(
    "test_type, implicit",
    [("fitted", False), ("fitted", True), ("princomp", False)],
)
def test_reset_nothing_to_test(test_type, implicit):
    # the powers of the fitted values of a model of group means, and of the
    # principal component of the dummies, are in the span of exog
    endog, exog = _three_value_data()
    dummies = np.column_stack([exog[:, 2] == level for level in range(3)])
    dummies = dummies.astype(float)
    if not implicit:
        dummies[:, 0] = 1.0
    res = OLS(endog, dummies).fit()
    assert res.k_constant == 1
    with pytest.raises(ValueError, match="nothing to test"):
        smsdia.linear_reset(res, test_type=test_type)


def test_reset_princomp_implicit_constant():
    # a dummy for every level of a factor, so there is no constant column
    endog, exog = _three_value_data()
    x, count = exog[:, 1], exog[:, 2]
    design = np.column_stack([count < 1.5, count > 1.5, x]).astype(float)
    res = OLS(endog, design).fit()
    assert res.k_constant == 1
    assert res.model.data.const_idx is None
    actual = smsdia.linear_reset(res, test_type="princomp", use_f=True)

    # the first principal component of the correlation matrix of all columns
    _, vectors = np.linalg.eigh(np.corrcoef(design, rowvar=False))
    standardized = (design - design.mean(axis=0)) / design.std(axis=0)
    pc = standardized @ vectors[:, -1]
    aug_exog = np.column_stack([design, pc**2, pc**3])
    r_matrix = np.eye(2, 5, k=3)
    aug_res = OLS(endog, aug_exog).fit()
    expected = aug_res.wald_test(r_matrix, use_f=True, scalar=True)
    assert actual.df_num == 2
    # rtol: the component comes from the iterative NIPALS algorithm
    assert_allclose(actual.statistic, expected.statistic, rtol=1e-6)


def test_reset_princomp_no_constant():
    # Without a constant the principal component is computed from the raw
    # exog, which is neither demeaned nor standardized, so it is the
    # projection on the first right singular vector of exog. Its scale and
    # sign do not change the test of the coefficients of its powers.
    rng = np.random.default_rng(20261127)
    nobs = 120
    x = 1 + rng.standard_normal((nobs, 3))
    y = x @ np.ones(3) + 0.1 * (x @ np.ones(3)) ** 2 + rng.standard_normal(nobs)
    res = OLS(y, x).fit()
    assert res.k_constant == 0
    actual = smsdia.linear_reset(res, power=3, test_type="princomp")

    pc = x @ np.linalg.svd(x, full_matrices=False)[2][0]
    aug = np.column_stack([x, pc**2, pc**3])
    ssr_aug = np.sum((y - aug @ np.linalg.lstsq(aug, y, rcond=None)[0]) ** 2)
    # Wald chi-square statistic of two restrictions in a nonrobust OLS
    stat = (res.ssr - ssr_aug) / (ssr_aug / (nobs - aug.shape[1]))
    # rtol: the component comes from the iterative NIPALS algorithm, which
    # stops at a tolerance (the difference is about 1e-8 here)
    assert_allclose(actual.statistic, stat, rtol=1e-6)
    assert_allclose(actual.pvalue, stats.chi2.sf(stat, 2), rtol=1e-6)


@pytest.mark.smoke
@pytest.mark.parametrize("store", [True, False])
@pytest.mark.parametrize("ddof", [0, 2])
@pytest.mark.parametrize(
    "cov",
    [
        dict(cov_type="nonrobust", cov_kwds={}),
        dict(cov_type="HC0", cov_kwds={}),
    ],
)
def test_acorr_lm_smoke(store, ddof, cov):
    rs = np.random.RandomState(38342099)
    e = rs.standard_normal(250)
    smsdia.acorr_lm(e, nlags=6, store=store, ddof=ddof, result_object=False, **cov)

    smsdia.acorr_lm(
        e, nlags=None, store=store, period=12, ddof=ddof, result_object=False, **cov
    )


def test_acorr_lm_smoke_no_autolag():
    rs = np.random.RandomState(38342098)
    e = rs.standard_normal(250)
    smsdia.acorr_lm(e, nlags=6, store=False, ddof=0, result_object=False)


RS = np.random.RandomState(38342431)
RANDOM_ARRAY = RS.choice(500, size=500, replace=False)


@pytest.mark.parametrize("frac", [0.25, 0.5, 0.75])
@pytest.mark.parametrize(
    "order_by",
    [
        None,
        np.arange(500),
        RANDOM_ARRAY,
        "x0",
        ["x0", "x2"],
    ],
)
def test_rainbow_smoke_order_by(frac, order_by):
    rs = np.random.RandomState(38342097)
    e = pd.DataFrame(rs.standard_normal((500, 1)))
    x = pd.DataFrame(
        rs.standard_normal((500, 3)),
        columns=[f"x{i}" for i in range(3)],
    )
    y = x @ np.ones((3, 1)) + e
    res = OLS(y, x).fit()
    smsdia.linear_rainbow(res, frac=frac, order_by=order_by)


@pytest.mark.parametrize("name", ["x2", "__index__"])
def test_rainbow_order_by_column_named_index(name):
    # The sort keeps the row positions in a helper column, whose name must not
    # clash with a column of exog. Ordering by a column name agrees with the
    # positions that sort that column, and with the F test of the central
    # subset computed directly.
    rs = np.random.default_rng(38342097)
    nobs = 200
    x = pd.DataFrame(
        rs.standard_normal((nobs, 3)), columns=["__index__", "__index___", "x2"]
    )
    y = x.sum(axis=1) + 0.5 * x["x2"] ** 2 + rs.standard_normal(nobs)
    res = OLS(y, x).fit()
    order = np.argsort(x[name].to_numpy())
    actual = smsdia.linear_rainbow(res, order_by=name)
    expected = smsdia.linear_rainbow(res, order_by=order)
    assert_allclose(actual, expected, rtol=1e-12)

    # the central half of the ordered observations, 200 - 100 left out
    mid = order[50:150]
    res_mid = OLS(y.iloc[mid], x.iloc[mid]).fit()
    fstat = (res.ssr - res_mid.ssr) / 100 / (res_mid.ssr / 97)
    assert_allclose(actual[0], fstat, rtol=1e-10)
    assert_allclose(actual[1], stats.f.sf(fstat, 100, 97), rtol=1e-10)


@pytest.mark.parametrize("closest", [False, True])
@pytest.mark.parametrize("add_const", [False, True])
def test_rainbow_use_distance_order_invariant(add_const, closest):
    # GH#9103: with use_distance=True the observations are ordered by their
    # Mahalanobis distance to the exog centroid (the multivariate mean), so
    # the statistic must not depend on the order of the rows of the data.
    # Prior to the fix the center was an arbitrary middle-indexed observation
    # (exog[nobs // 2]), which made the result order dependent (and raised a
    # LinAlgError when exog contained a constant column).
    rs = np.random.RandomState(38342096)
    nobs = 500
    x = rs.standard_normal((nobs, 3))
    if add_const:
        x = add_constant(x)
    y = x @ np.ones(x.shape[1]) + 0.5 * x[:, -1] ** 2 + rs.standard_normal(nobs)
    res = OLS(y, x).fit()
    ref = smsdia.linear_rainbow(res, use_distance=True, closest=closest)

    for seed in (0, 1, 2):
        perm = np.random.RandomState(seed).permutation(nobs)
        res_perm = OLS(y[perm], x[perm]).fit()
        stat = smsdia.linear_rainbow(res_perm, use_distance=True, closest=closest)
        assert_allclose(stat, ref)


@pytest.mark.parametrize("closest", [False, True])
def test_rainbow_use_distance_order_invariant_discrete(closest):
    # GH#9103: with discrete / duplicated regressors many Mahalanobis
    # distances tie. The non-stable argsort previously used to order the
    # observations made which of the tied rows landed in the central subset
    # depend on the input row order, so the statistic was still order
    # dependent. The deterministic exog-based tie-break makes it invariant.
    # Every exog row on this integer lattice is distinct, so there is no
    # identical-exog / different-endog boundary residual.
    vals = np.arange(-2, 3)
    grid = np.array([(a, b, c) for a in vals for b in vals for c in vals], dtype=float)
    nobs = grid.shape[0]
    rs = np.random.RandomState(7)
    y = grid @ np.ones(3) + rs.standard_normal(nobs)
    res = OLS(y, grid).fit()
    ref = smsdia.linear_rainbow(res, use_distance=True, closest=closest)

    for seed in range(10):
        perm = np.random.RandomState(1000 + seed).permutation(nobs)
        res_perm = OLS(y[perm], grid[perm]).fit()
        stat = smsdia.linear_rainbow(res_perm, use_distance=True, closest=closest)
        assert_allclose(stat, ref)


def test_rainbow_use_distance_matches_manual_ordering():
    # GH#9103: use_distance=True with closest=False must be equivalent to
    # ordering the data by the Mahalanobis distance to the exog centroid and
    # running the standard order_by path. The centroid and covariance are recomputed here via an
    # independent route (np.cov + einsum) as a reference.
    rs = np.random.RandomState(11223344)
    nobs = 400
    x = rs.standard_normal((nobs, 3))
    y = x @ np.ones(3) + rs.standard_normal(nobs)
    res = OLS(y, x).fit()

    exog = res.model.exog
    centroid = exog.mean(0)
    vi = np.linalg.pinv(np.cov(exog, rowvar=False, bias=True))
    diff = exog - centroid
    d2 = np.einsum("ij,jk,ik->i", diff, vi, diff)
    order = np.argsort(d2)

    manual = smsdia.linear_rainbow(res, order_by=order)
    dist = smsdia.linear_rainbow(res, use_distance=True, closest=False)
    assert_allclose(dist, manual)


def test_rainbow_closest_default_deprecated(macro_growth):
    # closest=False until statsmodels 0.18
    ginv, ggdp, lint = macro_growth
    res = OLS(ginv, add_constant(np.column_stack([ggdp, lint]))).fit()
    with pytest.warns(FutureWarning, match="closest=True to use them now") as record:
        default = smsdia.linear_rainbow(res, use_distance=True)
    assert len(record) == 1
    assert record[0].filename == __file__
    assert default == smsdia.linear_rainbow(res, use_distance=True, closest=False)
    assert default != smsdia.linear_rainbow(res, use_distance=True, closest=True)


@pytest.mark.parametrize("center", [0.33, 300])
def test_rainbow_center_deprecated(center):
    # GH#9103: the center keyword no longer has any effect and is deprecated.
    rs = np.random.RandomState(38342096)
    x = rs.standard_normal((500, 3))
    y = x @ np.ones(3) + rs.standard_normal(500)
    res = OLS(y, x).fit()

    ref = smsdia.linear_rainbow(res, use_distance=True, closest=True)
    with pytest.warns(FutureWarning, match="The center parameter is deprecated"):
        stat = smsdia.linear_rainbow(res, 0.5, None, True, center, closest=True)
    assert_allclose(stat, ref)


def test_rainbow_exception():
    rs = np.random.RandomState(38342095)
    e = pd.DataFrame(rs.standard_normal((500, 1)))
    x = pd.DataFrame(
        rs.standard_normal((500, 3)),
        columns=[f"x{i}" for i in range(3)],
    )
    y = x @ np.ones((3, 1)) + e
    res = OLS(y, x).fit()
    with pytest.raises(TypeError, match="order_by must contain"):
        smsdia.linear_rainbow(res, order_by="x5")
    res = OLS(np.asarray(y), np.asarray(x)).fit()
    with pytest.raises(TypeError, match="order_by must contain"):
        smsdia.linear_rainbow(res, order_by=("x0",))
    with pytest.raises(ValueError, match="frac is too small to perform t"):
        smsdia.linear_rainbow(res, frac=0.001)
    with pytest.raises(TypeError, match="res must be a results instance"):
        smsdia.linear_rainbow(x)
    with pytest.raises(ValueError, match="order_by and use_distance"):
        smsdia.linear_rainbow(res, use_distance=True, order_by=["x0"])
    with pytest.raises(ValueError, match="closest can only be set if"):
        smsdia.linear_rainbow(res, closest=True)
    with pytest.raises(TypeError, match="closest must be a bool"):
        smsdia.linear_rainbow(res, use_distance=True, closest="yes")


def _rainbow_data(seed, nobs=60):
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((nobs, 2))
    weights = np.exp(rng.standard_normal(nobs))
    y = 1 + x[:, 0] - x[:, 1] + rng.standard_normal(nobs) / np.sqrt(weights)
    return y, x, weights


@pytest.mark.parametrize("frac", [0.3, 0.5, 0.8])
@pytest.mark.parametrize("order", ["none", "array", "column", "distance", "closest"])
@pytest.mark.parametrize(
    "model", ["ols", "wls", "gls-none", "gls-diagonal", "gls-dense"]
)
def test_rainbow_weighted_dummy_regression(model, order, frac):
    # The rainbow test is the F test of the model against the same model with
    # a dummy variable for each observation outside of the central subset
    y, x, weights = _rainbow_data(20261129)
    nobs = y.shape[0]
    exog = add_constant(x)
    distances = np.abs(np.subtract.outer(np.arange(nobs), np.arange(nobs)))
    mod_class, kwds = {
        "ols": (OLS, {}),
        "wls": (WLS, {"weights": weights}),
        "gls-none": (GLS, {}),
        "gls-diagonal": (GLS, {"sigma": 1 / weights}),
        "gls-dense": (
            GLS,
            {"sigma": 0.5**distances / np.sqrt(np.outer(weights, weights))},
        ),
    }[model]

    rainbow_kwds = {"frac": frac}
    sort_order = np.arange(nobs)
    exog_model = exog
    if order == "array":
        sort_order = np.random.default_rng(0).permutation(nobs)
        rainbow_kwds["order_by"] = sort_order
    elif order == "column":
        exog_model = pd.DataFrame(exog, columns=["const", "x1", "x2"])
        sort_order = np.argsort(x[:, 0])
        rainbow_kwds["order_by"] = "x1"
    elif order in ("distance", "closest"):
        diff = exog - exog.mean(0)
        vi = np.linalg.pinv(np.cov(exog, rowvar=False, bias=True))
        sort_order = np.argsort(np.einsum("ij,jk,ik->i", diff, vi, diff))
        rainbow_kwds["use_distance"] = True
        rainbow_kwds["closest"] = order == "closest"
    res = mod_class(y, exog_model, **kwds).fit()
    fstat, pvalue = smsdia.linear_rainbow(res, **rainbow_kwds)

    lowidx = 0 if order == "closest" else int(np.ceil(0.5 * (1 - frac) * nobs))
    uppidx = int(np.floor(lowidx + frac * nobs))
    outside = sort_order[np.r_[0:lowidx, uppidx:nobs]]
    dummies = (np.arange(nobs)[:, None] == outside).astype(float)
    res_dummies = mod_class(y, np.column_stack([exog, dummies]), **kwds).fit()
    df_num = outside.shape[0]
    df_denom = res_dummies.df_resid
    expected = (res.ssr - res_dummies.ssr) / df_num / (res_dummies.ssr / df_denom)
    assert_allclose(fstat, expected, rtol=1e-10)
    assert_allclose(pvalue, stats.f.sf(expected, df_num, df_denom), rtol=1e-10)


@pytest.mark.parametrize(
    "case",
    ["glsar", "gls-scalar", "wls-missing-drop", "gls-diagonal-missing-drop"],
)
def test_rainbow_weighted_branches(case):
    # GLSAR results use the OLS subset model, a scalar sigma does not change
    # the test and missing="drop" removes the same rows from the weights and
    # from sigma as from the data
    rng = np.random.default_rng(20261130)
    nobs = 60
    x = rng.standard_normal((nobs, 2))
    exog = add_constant(x)
    weights = np.exp(rng.standard_normal(nobs))
    # AR(1) errors with coefficient 0.6
    innov = rng.standard_normal(nobs)
    errors = np.zeros(nobs)
    errors[0] = innov[0]
    for i in range(1, nobs):
        errors[i] = 0.6 * errors[i - 1] + innov[i]
    y = 1 + x[:, 0] - x[:, 1] + errors

    if case == "glsar":
        res = GLSAR(y, exog, rho=1).iterative_fit(3)
        fstat, pvalue = smsdia.linear_rainbow(res)
        # Values of the OLS subset model, which is what a GLSAR result has
        # always used (they are the values before the weights and sigma of
        # the model were used). They pin that these results do not change.
        assert_allclose(fstat, 0.5071896289662811, rtol=1e-10)
        assert_allclose(pvalue, 0.962638900132765, rtol=1e-10)
        return

    keep = np.ones(nobs, dtype=bool)
    if case == "gls-scalar":
        mod_class, kwds = GLS, {"sigma": 2.5}
        res = GLS(y, exog, sigma=2.5).fit()
        fstat, pvalue = smsdia.linear_rainbow(res)
    else:
        y_missing = y.copy()
        y_missing[[3, 17, 40, 41]] = np.nan
        keep = ~np.isnan(y_missing)
        if case == "wls-missing-drop":
            mod_class, kwds = WLS, {"weights": weights[keep]}
            res = WLS(y_missing, exog, weights=weights, missing="drop").fit()
        else:
            mod_class, kwds = GLS, {"sigma": 1 / weights[keep]}
            res = GLS(y_missing, exog, sigma=1 / weights, missing="drop").fit()
        fstat, pvalue = smsdia.linear_rainbow(res)

    # F test against the model with a dummy variable for each observation
    # outside the central subset of the observations that were not dropped
    y_used = y[keep]
    exog_used = exog[keep]
    nobs_used = y_used.shape[0]
    lowidx = int(np.ceil(0.25 * nobs_used))
    uppidx = int(np.floor(lowidx + 0.5 * nobs_used))
    outside = np.r_[0:lowidx, uppidx:nobs_used]
    dummies = (np.arange(nobs_used)[:, None] == outside).astype(float)
    res_full = mod_class(y_used, exog_used, **kwds).fit()
    res_dummies = mod_class(y_used, np.column_stack([exog_used, dummies]), **kwds).fit()
    df_num = outside.shape[0]
    df_denom = res_dummies.df_resid
    expected = (res_full.ssr - res_dummies.ssr) / df_num / (res_dummies.ssr / df_denom)
    assert_allclose(fstat, expected, rtol=1e-10)
    assert_allclose(pvalue, stats.f.sf(expected, df_num, df_denom), rtol=1e-10)
    if case == "gls-scalar":
        # a scalar sigma scales the model and does not change the test
        ols_res = OLS(y, exog).fit()
        assert_allclose(fstat, smsdia.linear_rainbow(ols_res)[0], rtol=1e-10)


# Reference values from R 4.5.3. The data are generated by _rainbow_data
# (seeds 20261127 for WLS and 20261128 for GLS) and written to csv with 17
# digits. The rainbow test with frac=0.5 is the F test against the model with
# dummy variables for the 30 observations outside of the central subset,
# out <- ord[c(1:15, 46:60)] with ord <- 1:60 or ord <- order(d$x1):
#   X <- cbind(1, d$x1, d$x2); D <- outer(1:60, out, "==") * 1
# WLS:
#   anova(lm(d$y ~ 0 + X, weights = d$w), lm(d$y ~ 0 + X + D, weights = d$w))
# GLS with sigma = 0.5^|i - j|: L <- t(chol(S)), and y, X and D are
# premultiplied by the inverse of L (forwardsolve(L, v)), then
#   anova(lm(yw ~ 0 + Xw), lm(yw ~ 0 + Xw + Dw))
@pytest.mark.parametrize(
    "case, sort, f_stat, f_pvalue",
    [
        ("wls", False, 0.558488078842846, 0.938573659675564),
        ("wls", True, 2.44036996259286, 0.0108235118599266),
        ("gls", False, 0.325396457145955, 0.998293612717802),
        ("gls", True, 1.28487753632541, 0.256745873238776),
    ],
    ids=["wls", "wls-order_by", "gls-dense", "gls-dense-order_by"],
)
def test_rainbow_weighted_r_reference(case, sort, f_stat, f_pvalue):
    seed = 20261127 if case == "wls" else 20261128
    y, x, weights = _rainbow_data(seed)
    nobs = y.shape[0]
    exog = add_constant(x)
    if case == "wls":
        res = WLS(y, exog, weights=weights).fit()
    else:
        distances = np.abs(np.subtract.outer(np.arange(nobs), np.arange(nobs)))
        res = GLS(y, exog, sigma=0.5**distances).fit()
    order_by = np.argsort(x[:, 0]) if sort else None

    fstat, pvalue = smsdia.linear_rainbow(res, order_by=order_by)

    # rtol: R prints 15 significant digits
    assert_allclose(fstat, f_stat, rtol=1e-12)
    assert_allclose(pvalue, f_pvalue, rtol=1e-12)


ORDER_BY_TESTS = {
    "rainbow": lambda res, order_by: smsdia.linear_rainbow(res, order_by=order_by),
    "recursive": lambda res, order_by: smsdia.recursive_olsresiduals(
        res, order_by=order_by
    )[0],
    "harvey_collier": lambda res, order_by: smsdia.linear_harvey_collier(
        res, order_by=order_by
    ),
}


@pytest.mark.parametrize("test", list(ORDER_BY_TESTS))
@pytest.mark.parametrize("kind", ["values", "repeated", "short", "float"])
def test_order_by_not_a_permutation(test, kind):
    # An order_by array is used to index the observations. Values of a
    # regressor (as raintest and harvtest of R take them) were truncated to
    # integers, and repeated positions repeated observations, both without an
    # error.
    rs = np.random.default_rng(38342095)
    nobs = 60
    x = add_constant(rs.standard_normal((nobs, 2)))
    y = x.sum(1) + 0.3 * x[:, 1] ** 2 + rs.standard_normal(nobs)
    res = OLS(y, x).fit()
    order = np.argsort(x[:, 1])
    invalid = {
        "values": 3 * x[:, 1],
        "repeated": np.r_[order[:-1], order[0]],
        "short": order[:-1],
        "float": order + 0.5,
    }
    func = ORDER_BY_TESTS[test]
    with pytest.raises(ValueError, match="order_by must contain each position"):
        func(res, invalid[kind])

    # a permutation, also as floats, is the same as reordering the data
    res_sorted = OLS(y[order], x[order]).fit()
    expected = func(res_sorted, None)
    for order_by in [order, order.astype(float)]:
        assert_allclose(func(res, order_by), expected, rtol=1e-12)


@pytest.mark.parametrize("pandas", [False, True], ids=["ndarray", "DataFrame"])
@pytest.mark.parametrize("kind", ["list", "Series", "Series-index"])
def test_rainbow_order_by_list_or_series(kind, pandas):
    # A list or a Series of positions was read as column names, which raised
    # an IndexError or a TypeError. It holds positions, as an ndarray does,
    # also when exog is a DataFrame with integer column labels.
    rs = np.random.default_rng(38342096)
    nobs = 60
    x = add_constant(rs.standard_normal((nobs, 2)))
    y = x.sum(1) + 0.3 * x[:, 1] ** 2 + rs.standard_normal(nobs)
    order = np.argsort(x[:, 1])
    # the reordered data in its own order is the reference
    expected = smsdia.linear_rainbow(OLS(y[order], x[order]).fit())
    res = OLS(y, pd.DataFrame(x) if pandas else x).fit()
    repeated = np.r_[order[:-1], order[0]]
    convert = {
        "list": lambda a: a.tolist(),
        "Series": pd.Series,
        # the values are the positions, the index is not used
        "Series-index": lambda a: pd.Series(a, index=rs.permutation(nobs)),
    }[kind]
    actual = smsdia.linear_rainbow(res, order_by=convert(order))
    assert_allclose(actual, expected, rtol=1e-12)
    # positions that are not a permutation raise, as in an ndarray
    with pytest.raises(ValueError, match="order_by must contain each position"):
        smsdia.linear_rainbow(res, order_by=convert(repeated))


def test_rainbow_order_by_integer_column_labels():
    # a list of integers with fewer elements than observations holds column
    # labels, as before
    rs = np.random.default_rng(38342096)
    nobs = 60
    x = add_constant(rs.standard_normal((nobs, 2)))
    y = x.sum(1) + 0.3 * x[:, 1] ** 2 + rs.standard_normal(nobs)
    order = np.argsort(x[:, 1])
    expected = smsdia.linear_rainbow(OLS(y[order], x[order]).fit())
    res = OLS(y, pd.DataFrame(x)).fit()
    assert_allclose(smsdia.linear_rainbow(res, order_by=[1]), expected, rtol=1e-12)


def _recursive_residuals_reference(y, x, skip):
    """
    Reference transcription of the recursion in recursive_olsresiduals.

    Starts from the pseudo-inverse of the initial-window crossprod (the
    minimum-norm least-squares estimate of the initial window, i.e. what
    ``OLS`` itself computes when exog is rank deficient), then applies the
    same rank-one updates. See #8446.
    """
    nobs, nvars = x.shape
    xtxi = np.linalg.pinv(x[:skip].T @ x[:skip])
    beta = xtxi @ (x[:skip].T @ y[:skip])
    rparams = np.full((nobs, nvars), np.nan)
    rresid = np.full(nobs, np.nan)
    rvarraw = np.full(nobs, np.nan)
    rresid[skip - 1] = y[skip - 1] - x[skip - 1] @ beta
    rvarraw[skip - 1] = 1 + x[skip - 1] @ xtxi @ x[skip - 1]
    rparams[skip - 1] = beta
    for i in range(skip, nobs):
        xi = x[i : i + 1]
        residi = y[i] - xi @ beta
        tmp = xtxi @ xi.T
        ft = 1 + xi @ tmp
        xtxi = xtxi - tmp @ tmp.T / ft
        beta = beta + (tmp * residi / ft).ravel()
        rresid[i] = np.squeeze(residi)
        rvarraw[i] = np.squeeze(ft)
        rparams[i] = beta
    rresid_scaled = rresid / np.sqrt(rvarraw)
    sigma2 = rresid_scaled[skip:].var(ddof=1)
    return rresid, rparams, rresid_scaled, rresid_scaled / np.sqrt(sigma2)


def test_small_skip():
    # GH#8446: a rank-deficient initial window used to raise ValueError.
    # With skip = nvars a single duplicated row (e.g. discrete regressors)
    # already loses rank even though OLS itself fits the model fine, so the
    # recursion now starts from the pseudo-inverse of the initial crossprod.
    rs = np.random.RandomState(38342094)
    y = rs.standard_normal(10)
    x = rs.standard_normal((10, 3))
    x[:3] = x[:1]

    res = OLS(y, x).fit()
    rresid, rparams, _, rresid_std, rresid_scaled, _, _ = smsdia.recursive_olsresiduals(
        res
    )

    skip = 3
    assert np.isnan(rresid[: skip - 1]).all()
    ref_resid, ref_params, ref_scaled, ref_std = _recursive_residuals_reference(
        y, x, skip
    )
    assert_allclose(rresid, ref_resid, rtol=1e-13, atol=1e-13)
    assert_allclose(rparams, ref_params, rtol=1e-13, atol=1e-13)
    assert_allclose(rresid_scaled, ref_scaled, rtol=1e-13, atol=1e-13)
    assert_allclose(rresid_std, ref_std, rtol=1e-13, atol=1e-13)
    assert np.isfinite(rresid[skip - 1 :]).all()
    assert np.isfinite(rparams[skip - 1 :]).all()

    # the initial estimate is the minimum-norm least-squares fit of the
    # initial window, matching what OLS.fit() computes for rank-deficient exog
    beta0_ref = np.linalg.pinv(x[:skip]) @ y[:skip]
    assert_allclose(rparams[skip - 1], beta0_ref, rtol=1e-12, atol=1e-12)

    # linear_harvey_collier works on such samples and t-tests the
    # standardized recursive residuals from ``skip`` onward
    hc = smsdia.linear_harvey_collier(res)
    assert_allclose(hc, stats.ttest_1samp(ref_std[skip:], 0), rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("alpha", [0.90, 0.95, 0.99])
def test_recursive_olsresiduals_cusum_bounds(alpha):
    # The CUSUM bounds are the lines through +-a sqrt(n - k) and
    # +-3 a sqrt(n - k) of Brown, Durbin and Evans (1975). a is chosen so
    # that a Brownian motion crosses one of them with probability 1 - alpha,
    # 2 * (1 - Phi(3 a) + exp(-4 a ** 2) Phi(a)) = 1 - alpha. The constants are
    # given to three decimals.
    rs = np.random.default_rng(20261127)
    nobs, skip = 60, 3
    x = add_constant(rs.standard_normal((nobs, 2)))
    y = x.sum(1) + rs.standard_normal(nobs)
    res = OLS(y, x).fit()
    lower, upper = smsdia.recursive_olsresiduals(res, alpha=alpha)[6]
    nrr = nobs - skip
    a = upper[0] / np.sqrt(nrr)
    size = 2 * (stats.norm.sf(3 * a) + np.exp(-4 * a**2) * stats.norm.cdf(a))
    assert_allclose(size, 1 - alpha, rtol=2e-3)
    # straight lines that reach +-3 a sqrt(n - k) at observation n
    assert upper.shape == (nrr,)
    assert_allclose(np.diff(upper), 2 * a / np.sqrt(nrr), rtol=1e-12)
    assert_allclose(upper[-1] + 2 * a / np.sqrt(nrr), 3 * a * np.sqrt(nrr), rtol=1e-12)
    assert_allclose(lower, -upper, rtol=1e-15)


def test_recursive_olsresiduals_errors():
    rs = np.random.default_rng(20261127)
    x = add_constant(rs.standard_normal((30, 2)))
    y = x.sum(1) + rs.standard_normal(30)
    res = OLS(y, x).fit()
    with pytest.raises(ValueError, match=r"alpha can only be 0\.9, 0\.95 or 0\.99"):
        smsdia.recursive_olsresiduals(res, alpha=0.8)
    with pytest.raises(TypeError, match="res a regression results instance"):
        smsdia.recursive_olsresiduals(y)


# R code used in testing
# J test
#
# Model 1: ginv ~ ggdp + lint
# Model 2: ginv ~ ggdp + tbilrate
#                          Estimate         Std. Error t value  Pr(>|t|)
# M1 + fitted(M2) 1.591505670785873 0.7384552861695823 2.15518 0.0323546 *
# M2 + fitted(M1) 1.305687653016899 0.4808385176653064 2.71544 0.0072039 **
# ---
# Signif. codes:  0`***` 0.001`**` 0.01`*` 0.05`.` 0.1` ` 1
#
#
#  = lm(ginv ~ ggdp + tbilrate)
# > ct = coxtest(fm, fm3)
# > ct
# Cox test
#
# Model 1: ginv ~ ggdp + lint
# Model 2: ginv ~ ggdp + tbilrate
#                           Estimate        Std. Error  z value   Pr(>|z|)
# fitted(M1) ~ M2 -0.782030488930356 0.599696502782265 -1.30404    0.19222
# fitted(M2) ~ M1 -2.248817107408537 0.392656854330139 -5.72718 1.0211e-08 ***
# ---
# Signif. codes:  0`***` 0.001`**` 0.01`*` 0.05`.` 0.1` ` 1
#
#
#
# > et = encomptest(fm, fm3)
# > et
# Encompassing test
#
# Model 1: ginv ~ ggdp + lint
# Model 2: ginv ~ ggdp + tbilrate
# Model E: ginv ~ ggdp + lint + tbilrate
#           Res.Df Df       F    Pr(>F)
# M1 vs. ME    198 -1 4.64481 0.0323546 *
# M2 vs. ME    198 -1 7.37361 0.0072039 **
# ---
# Signif. codes:  0`***` 0.001`**` 0.01`*` 0.05`.` 0.1` ` 1
#
#
# > fm4 = lm(realinv ~ realgdp + realint, data=d)
# > fm5 = lm(log(realinv) ~ realgdp + realint, data=d)
# > pet = petest(fm4, fm5)
# > pet
# PE test
#
# Model 1: realinv ~ realgdp + realint
# Model 2: log(realinv) ~ realgdp + realint
#                                       Estimate          Std. Error  t value
# M1 + log(fit(M1))-fit(M2) -229.281878354594596 44.5087822087058598 -5.15139
# M2 + fit(M1)-exp(fit(M2))    0.000634664704814  0.0000462387010349 13.72583
#                             Pr(>|t|)
# M1 + log(fit(M1))-fit(M2) 6.2013e-07 ***
# M2 + fit(M1)-exp(fit(M2)) < 2.22e-16 ***
# ---
# Signif. codes:  0`***` 0.001`**` 0.01`*` 0.05`.` 0.1` ` 1


@pytest.mark.smoke
def test_diagnostics_pandas():
    # GH 8879
    n = 100
    rs = np.random.RandomState(38342093)
    df = pd.DataFrame({"y": rs.rand(n), "x": rs.rand(n), "z": rs.rand(n)})
    y, x = df["y"], add_constant(df["x"])

    res = OLS(df["y"], add_constant(df[["x"]])).fit()
    res_large = OLS(df["y"], add_constant(df[["x", "z"]])).fit()
    res_other = OLS(df["y"], add_constant(df[["z"]])).fit()
    smsdia.linear_reset(res_large)
    smsdia.linear_reset(res_large, test_type="fitted")
    smsdia.linear_reset(res_large, test_type="exog")
    smsdia.linear_reset(res_large, test_type="princomp")
    smsdia.het_goldfeldquandt(y, x, result_object=False)
    smsdia.het_breuschpagan(res.resid, x)
    smsdia.het_white(res.resid, x)
    smsdia.het_arch(res.resid, result_object=False)
    smsdia.acorr_breusch_godfrey(res, result_object=False)
    smsdia.acorr_ljungbox(y)
    smsdia.linear_rainbow(res)
    smsdia.linear_lm(res.resid, x)
    smsdia.linear_harvey_collier(res)
    smsdia.acorr_lm(res.resid, result_object=False)
    smsdia.breaks_cusumolsresid(res.resid)
    smsdia.breaks_hansen(res)
    smsdia.compare_cox(res, res_other, result_object=False)
    smsdia.compare_encompassing(res, res_other)
    smsdia.compare_j(res, res_other, result_object=False)
    smsdia.recursive_olsresiduals(res)
    smsdia.recursive_olsresiduals(res, order_by=np.arange(y.shape[0] - 1, 0 - 1, -1))
    smsdia.spec_white(res.resid, x)


@pytest.mark.parametrize("k_vars, skip", [(2, None), (5, None), (3, 20)])
def test_harvey_collier_skip(k_vars, skip):
    # GH 8446, the t-test must use the recursive residuals from index skip
    rng = np.random.default_rng(8446)
    nobs = 60
    exog = add_constant(rng.standard_normal((nobs, k_vars - 1)))
    endog = exog.sum(1) + rng.standard_normal(nobs)
    res = OLS(endog, exog).fit()
    hc = smsdia.linear_harvey_collier(res, skip=skip)

    start = k_vars if skip is None else skip
    rresid = []
    for t in range(start, nobs):
        x0 = exog[:t]
        xtxi = np.linalg.inv(x0.T @ x0)
        params = xtxi @ x0.T @ endog[:t]
        err = endog[t] - exog[t] @ params
        rresid.append(err / np.sqrt(1 + exog[t] @ xtxi @ exog[t]))
    expected = stats.ttest_1samp(rresid, 0)

    assert_allclose(hc.statistic, expected.statistic, rtol=1e-10)
    assert_allclose(hc.pvalue, expected.pvalue, rtol=1e-10)
    if hasattr(hc, "df"):
        assert hc.df == nobs - start - 1


@pytest.mark.parametrize(
    "k, stat, pvalue",
    [
        (2, 0.586754425722491, 0.56093192209442),
        (3, 0.850420410993682, 0.400712322767811),
        (4, 1.00449923572035, 0.32203254246206),
        (5, 1.32123229253236, 0.195246914186222),
        (6, 0.374761500404456, 0.710235559230007),
    ],
)
def test_harvey_collier_lmtest(k, stat, pvalue):
    # R 4.6.1, lmtest 0.9-40: harvtest(y ~ x1 + ... + x_{k-1}) with the
    # deterministic data below. harvtest reports the absolute value of the
    # statistic, the mean of the recursive residuals is negative for
    # k = 2, ..., 5. The p-value is two-sided.
    n = 40
    i = np.arange(1, n + 1)
    x = np.column_stack(
        [np.sin(i), np.cos(2 * i), np.sin(3 * i + 1), np.cos(i / 2), np.sin(i / 3)]
    )
    y = 1 + x[:, 0] + 0.6 * x[:, 0] ** 2 + 0.5 * x[:, 1:].sum(1)
    y = y + 0.3 * np.sin(5 * i + 0.5)
    res = OLS(y, add_constant(x[:, : k - 1])).fit()
    hc = smsdia.linear_harvey_collier(res)
    assert_allclose(abs(hc[0]), stat, rtol=1e-9)
    assert_allclose(hc[1], pvalue, rtol=1e-9)
    if hasattr(hc, "df"):
        assert hc.df == n - k - 1


def test_diagnostics_hac():
    rs = np.random.RandomState(38342091)
    x = rs.randn(100)
    y = 2 * x + rs.randn(100)
    result = OLS(y, add_constant(x)).fit(cov_type="HAC", cov_kwds={"maxlags": 2})
    reset_test = smsdia.linear_reset(
        result,
        power=2,
        test_type="fitted",
        cov_type="HAC",
        cov_kwds={"maxlags": 2},
    )
    assert reset_test.statistic > 0
    assert 0 <= reset_test.pvalue <= 1


@pytest.fixture(scope="module")
def diagnostic_namedtuple_data():
    rs = np.random.RandomState(93674328)
    e = rs.standard_normal(200)
    x1 = rs.standard_normal(200)
    x2 = rs.standard_normal(200)
    y = 1 + x1 + e
    exog = add_constant(np.column_stack([x1, x2]))
    res = OLS(y, exog[:, :2]).fit()
    res_other = OLS(y, add_constant(x2)).fit()
    return Bunch(res=res, res_other=res_other)


def test_compare_result_object_default_warns(diagnostic_namedtuple_data):
    res = diagnostic_namedtuple_data.res
    res_other = diagnostic_namedtuple_data.res_other
    with pytest.warns(FutureWarning, match="result_object"):
        result = smsdia.compare_cox(res, res_other)
    assert not isinstance(result, smsdia.NonNestedTestResult)
    with pytest.warns(FutureWarning, match="result_object"):
        result = smsdia.compare_j(res, res_other)
    assert not isinstance(result, smsdia.NonNestedTestResult)


def test_compare_result_object_true(diagnostic_namedtuple_data):
    res = diagnostic_namedtuple_data.res
    res_other = diagnostic_namedtuple_data.res_other
    with warnings.catch_warnings():
        warnings.filterwarnings("error", category=FutureWarning)
        result = smsdia.compare_cox(res, res_other, result_object=True)
    assert isinstance(result, smsdia.NonNestedTestResult)
    assert result.res_store is None
    assert result[0] == result.statistic
    assert result[1] == result.pvalue

    with warnings.catch_warnings():
        warnings.filterwarnings("error", category=FutureWarning)
        result = smsdia.compare_cox(res, res_other, store=True, result_object=True)
    assert isinstance(result, smsdia.NonNestedTestResult)
    assert isinstance(result.res_store, smsdia.ResultsStore)

    with warnings.catch_warnings():
        warnings.filterwarnings("error", category=FutureWarning)
        result = smsdia.compare_j(res, res_other, result_object=True)
    assert isinstance(result, smsdia.NonNestedTestResult)
    assert result.res_store is None


@pytest.mark.parametrize("func", ["acorr_lm", "acorr_breusch_godfrey", "het_arch"])
def test_lm_test_result_object(func, diagnostic_namedtuple_data):
    res = diagnostic_namedtuple_data.res
    # acorr_breusch_godfrey takes the results instance directly; the other
    # two take the residuals array.
    first_arg = res if func == "acorr_breusch_godfrey" else res.resid

    def call(**kwargs):
        return getattr(smsdia, func)(first_arg, nlags=4, **kwargs)

    with pytest.warns(FutureWarning, match="result_object"):
        legacy = call()
    assert not isinstance(legacy, smsdia.LMTestResult)

    with warnings.catch_warnings():
        warnings.filterwarnings("error", category=FutureWarning)
        result = call(result_object=True)
    assert isinstance(result, smsdia.LMTestResult)
    assert result.res_store is None
    assert result[0] == result.lm
    assert result[1] == result.lmpval
    assert result[2] == result.fval
    assert result[3] == result.fpval

    with warnings.catch_warnings():
        warnings.filterwarnings("error", category=FutureWarning)
        result = call(store=True, result_object=True)
    assert isinstance(result, smsdia.LMTestResult)
    assert isinstance(result.res_store, smsdia.ResultsStore)


def test_het_goldfeldquandt_result_object(diagnostic_namedtuple_data):
    res = diagnostic_namedtuple_data.res
    y = res.model.endog
    x = res.model.exog

    with pytest.warns(FutureWarning, match="result_object"):
        legacy = smsdia.het_goldfeldquandt(y, x)
    assert not isinstance(legacy, smsdia.GoldfeldQuandtResult)

    with warnings.catch_warnings():
        warnings.filterwarnings("error", category=FutureWarning)
        result = smsdia.het_goldfeldquandt(y, x, result_object=True)
    assert isinstance(result, smsdia.GoldfeldQuandtResult)
    assert result.res_store is None
    assert result[0] == result.fval
    assert result[1] == result.pval
    assert result[2] == result.ordering

    with warnings.catch_warnings():
        warnings.filterwarnings("error", category=FutureWarning)
        result = smsdia.het_goldfeldquandt(y, x, store=True, result_object=True)
    assert isinstance(result, smsdia.GoldfeldQuandtResult)
    assert isinstance(result.res_store, smsdia.ResultsStore)


@pytest.mark.parametrize(
    "alias,canonical", [("i", "increasing"), ("d", "decreasing"), ("2", "two-sided")]
)
def test_het_goldfeldquandt_alternative_deprecated_alias(
    diagnostic_namedtuple_data, alias, canonical
):
    # undocumented short forms still work but warn, and are equivalent to
    # spelling out the documented alternative
    res = diagnostic_namedtuple_data.res
    y = res.model.endog
    x = res.model.exog

    with pytest.warns(FutureWarning, match="is a deprecated alias"):
        alias_result = smsdia.het_goldfeldquandt(
            y, x, alternative=alias, result_object=True
        )
    with warnings.catch_warnings():
        warnings.filterwarnings("error", category=FutureWarning)
        canonical_result = smsdia.het_goldfeldquandt(
            y, x, alternative=canonical, result_object=True
        )
    assert_allclose(alias_result.fval, canonical_result.fval)

    with pytest.raises(ValueError, match="alternative must be one of"):
        smsdia.het_goldfeldquandt(y, x, alternative="bogus", result_object=True)


@pytest.mark.parametrize(
    "kwds, name",
    [
        ({"split": 1}, "first"),
        ({"split": 3}, "first"),
        ({"split": 57}, "second"),
        ({"split": 59}, "second"),
        ({"split": 30, "drop": 27}, "second"),
        ({"split": 30, "drop": 0.45}, "second"),
    ],
)
def test_het_goldfeldquandt_small_subsample(kwds, name):
    # A subsample with at most as many observations as regressors has no
    # residual degrees of freedom, the statistic and p-value were nan.
    rng = np.random.default_rng(8446)
    x = np.column_stack([np.ones(60), rng.standard_normal((60, 2))])
    y = rng.standard_normal(60)
    with pytest.raises(ValueError, match=f"the {name} subsample has"):
        smsdia.het_goldfeldquandt(y, x, result_object=False, **kwds)


@pytest.mark.parametrize("kwds", [{"split": 30, "drop": 30}, {"split": 30, "drop": 0.5}])
def test_het_goldfeldquandt_empty_second_subsample(kwds):
    # the error was a numpy "zero-size array" ValueError
    rng = np.random.default_rng(8446)
    x = np.column_stack([np.ones(60), rng.standard_normal((60, 2))])
    y = rng.standard_normal(60)
    with pytest.raises(ValueError, match=r"split \+ drop must be smaller"):
        smsdia.het_goldfeldquandt(y, x, result_object=False, **kwds)


@pytest.mark.parametrize("ndim", [0, 1, 3])
def test_het_goldfeldquandt_x_not_2d(ndim):
    # a 1-d x failed with "not enough values to unpack"
    rng = np.random.default_rng(8446)
    x = rng.standard_normal(60)
    y = rng.standard_normal(60)
    x_bad = {0: x[0], 1: x, 3: x[:, None, None]}[ndim]
    with pytest.raises(ValueError, match=f"x must be a 2-d array.*has ndim {ndim}"):
        smsdia.het_goldfeldquandt(y, x_bad, result_object=True)
    # a single regressor as a column is a regression without a constant
    res = smsdia.het_goldfeldquandt(y, x[:, None], result_object=True)
    ssr1 = np.sum((y[:30] - x[:30] * (x[:30] @ y[:30]) / (x[:30] @ x[:30])) ** 2)
    ssr2 = np.sum((y[30:] - x[30:] * (x[30:] @ y[30:]) / (x[30:] @ x[30:])) ** 2)
    assert_allclose(res.fval, (ssr2 / 29) / (ssr1 / 29), rtol=1e-12)
    assert_allclose(res.pval, stats.f.sf(res.fval, 29, 29), rtol=1e-12)


@pytest.mark.parametrize("split", [4, 56])
def test_het_goldfeldquandt_smallest_subsample(split):
    # one residual degree of freedom in one of the subsamples is valid
    rng = np.random.default_rng(8446)
    x = np.column_stack([np.ones(60), rng.standard_normal((60, 2))])
    y = rng.standard_normal(60)
    fval, pval, _ = smsdia.het_goldfeldquandt(y, x, split=split, result_object=False)
    res1 = OLS(y[:split], x[:split]).fit()
    res2 = OLS(y[split:], x[split:]).fit()
    assert_allclose(fval, (res2.ssr / res2.df_resid) / (res1.ssr / res1.df_resid))
    assert_allclose(pval, stats.f.sf(fval, res2.df_resid, res1.df_resid))
    assert np.isfinite(fval)


def test_het_goldfeldquandt_rank_deficient_subsample():
    # the residual degrees of freedom depend on the rank of the regressors in
    # the subsample, the dummy is constant (zero) in the first 3 observations
    rng = np.random.default_rng(8446)
    dummy = np.r_[np.zeros(3), np.arange(57) % 2]
    x = np.column_stack([np.ones(60), rng.standard_normal(60), dummy])
    y = rng.standard_normal(60)
    with pytest.warns(SingularMatrixWarning, match="rank-deficient"):
        fval, pval, _ = smsdia.het_goldfeldquandt(y, x, split=3, result_object=False)
    with pytest.warns(SingularMatrixWarning, match="rank-deficient"):
        res1 = OLS(y[:3], x[:3]).fit()
    res2 = OLS(y[3:], x[3:]).fit()
    assert res1.df_resid == 1
    assert_allclose(fval, (res2.ssr / res2.df_resid) / (res1.ssr / res1.df_resid))
    assert_allclose(pval, stats.f.sf(fval, res2.df_resid, res1.df_resid))


def test_acorr_ljungbox_lags_exceed_nobs():
    # requesting a lag at or beyond the sample size used to crash inside
    # acf with a broadcast error
    x = np.arange(5.0)
    with pytest.raises(ValueError, match=r"maximum lag \(20\)"):
        smsdia.acorr_ljungbox(x, lags=[20])
    with pytest.raises(ValueError, match=r"maximum lag \(5\)"):
        smsdia.acorr_ljungbox(x, lags=5)
    # the boundary case, lag == nobs - 1, still works
    res = smsdia.acorr_ljungbox(x, lags=4)
    assert np.isfinite(res["lb_pvalue"].iloc[0])


@pytest.mark.parametrize("v", [101.37, 123.456])
def test_acorr_ljungbox_constant(v):
    # GH10647: A constant series carries no autocorrelation information.
    x = np.full(100, v)
    res = smsdia.acorr_ljungbox(x)
    assert np.all(np.isnan(res["lb_stat"]))
    assert np.all(np.isnan(res["lb_pvalue"]))


def test_compare_cox_j_mismatched_nobs():
    # comparing models fit on different sample sizes used to leak a bare
    # numpy broadcast error
    rs = np.random.RandomState(12345)
    y = rs.standard_normal(60)
    x = np.column_stack([np.ones(60), rs.standard_normal((60, 2))])
    res_full = OLS(y, x).fit()
    res_short = OLS(y[:30], x[:30]).fit()
    with pytest.raises(ValueError, match="same number of observations"):
        smsdia.compare_cox(res_full, res_short)
    with pytest.raises(ValueError, match="same number of observations"):
        smsdia.compare_j(res_full, res_short)

    # a missing value in a variable of only one model drops an observation
    # from that model only
    data = pd.DataFrame({"y": y, "x1": x[:, 1], "x2": x[:, 2]})
    data.loc[3, "x2"] = np.nan
    res_x1 = OLS.from_formula("y ~ x1", data).fit()
    res_x1_x2 = OLS.from_formula("y ~ x1 + x2", data).fit()
    msg = "same number of observations; got 60 and 59.*missing values"
    with pytest.raises(ValueError, match=msg):
        smsdia.compare_cox(res_x1, res_x1_x2)
    with pytest.raises(ValueError, match=msg):
        smsdia.compare_j(res_x1, res_x1_x2)


def _cox_data(seed, case, nobs=60):
    # model x with x1 and x2 is the true model, model z has x3 instead of x2
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((nobs, 3))
    weights = np.exp(rng.standard_normal(nobs))
    if case == "wls":
        u = rng.standard_normal(nobs) / np.sqrt(weights)
    else:
        # AR(1) errors with correlation 0.5 ** |i - j| and unit variance
        e = rng.standard_normal(nobs)
        u = e.copy()
        for t in range(1, nobs):
            u[t] = 0.5 * u[t - 1] + np.sqrt(0.75) * e[t]
    y = 1 + x[:, 0] + 0.3 * x[:, 1] + u
    return y, add_constant(x[:, :2]), add_constant(x[:, [0, 2]]), weights


def _nonnested_test(func, res_x, res_z):
    # the statistic and the p-value, for compare_encompassing of both models
    # and with the degrees of freedom
    if func is smsdia.compare_encompassing:
        return func(res_x, res_z).to_numpy()
    return np.array(func(res_x, res_z, result_object=True)[:2])


NONNESTED_TESTS = [
    smsdia.compare_cox,
    smsdia.compare_j,
    smsdia.compare_encompassing,
]


@pytest.mark.parametrize("func", NONNESTED_TESTS)
@pytest.mark.parametrize("model", ["wls", "gls-diagonal", "gls-dense", "glsar"])
def test_nonnested_whitened(model, func):
    # The tests of WLS, GLS and GLSAR results are the tests of OLS on the
    # whitened data, whose sums of squared residuals are those of the results
    y, exog_x, exog_z, weights = _cox_data(20261131, "wls")
    nobs = y.shape[0]
    distances = np.abs(np.subtract.outer(np.arange(nobs), np.arange(nobs)))
    sigma_dense = 0.5**distances / np.sqrt(np.outer(weights, weights))
    mod_class, kwds = {
        "wls": (WLS, {"weights": weights}),
        "gls-diagonal": (GLS, {"sigma": 1 / weights}),
        "gls-dense": (GLS, {"sigma": sigma_dense}),
        "glsar": (GLSAR, {"rho": np.array([0.5])}),
    }[model]
    res_x = mod_class(y, exog_x, **kwds).fit()
    res_z = mod_class(y, exog_z, **kwds).fit()
    ols_x = OLS(res_x.model.wendog, res_x.model.wexog).fit()
    ols_z = OLS(res_z.model.wendog, res_z.model.wexog).fit()

    for res_a, res_b, ols_a, ols_b in [
        (res_x, res_z, ols_x, ols_z),
        (res_z, res_x, ols_z, ols_x),
    ]:
        result = _nonnested_test(func, res_a, res_b)
        expected = _nonnested_test(func, ols_a, ols_b)
        # rtol: the whitened data of the OLS fits are rounded differently
        assert_allclose(result, expected, rtol=1e-10)


# Reference values from R 4.5.3 with lmtest 0.9.40. The data are generated by
# _cox_data (seed 20261189 with "wls" for WLS and GLSAR, seed 20261284 with
# "gls" for GLS) and written to csv with 17 digits. coxtest ignores the
# weights of a weighted lm, so it is applied to the whitened data, with
# X <- cbind(1, d$x1, d$x2) and Z <- cbind(1, d$x1, d$x3):
# WLS:
#   yw <- sqrt(d$w) * d$y; Xw <- sqrt(d$w) * X; Zw <- sqrt(d$w) * Z
# GLS with sigma = 0.5^|i - j|: L <- t(chol(S)), and y, X and Z are
# premultiplied by the inverse of L (forwardsolve(L, v))
# GLSAR with rho = 0.5: v[t] - 0.5 * v[t - 1] without the first row, e.g.
#   yw <- d$y[-1] - 0.5 * d$y[-n]; Xw <- X[-1, ] - 0.5 * X[-n, ]
# then
#   coxtest(lm(yw ~ 0 + Xw), lm(yw ~ 0 + Zw))
@pytest.mark.parametrize(
    "case, reverse, statistic, pvalue",
    [
        ("wls", False, -1.42857208346791, 0.153127262674327),
        ("wls", True, -3.01385994713348, 0.00257946852172484),
        ("gls", False, -1.40685225939901, 0.159471202456321),
        ("gls", True, -3.33816786455551, 0.000843327846380985),
        ("glsar", False, 0.218784197958513, 0.826818156884931),
    ],
    ids=["wls", "wls-reverse", "gls-dense", "gls-dense-reverse", "glsar"],
)
def test_compare_cox_weighted_r_reference(case, reverse, statistic, pvalue):
    if case == "gls":
        y, exog_x, exog_z, weights = _cox_data(20261284, "gls")
    else:
        y, exog_x, exog_z, weights = _cox_data(20261189, "wls")
    if case == "wls":
        kwds = {"weights": weights}
        mod_class = WLS
    elif case == "glsar":
        kwds = {"rho": 0.5}
        mod_class = GLSAR
    else:
        nobs = y.shape[0]
        distances = np.abs(np.subtract.outer(np.arange(nobs), np.arange(nobs)))
        kwds = {"sigma": 0.5**distances}
        mod_class = GLS
    res_x = mod_class(y, exog_x, **kwds).fit()
    res_z = mod_class(y, exog_z, **kwds).fit()
    if reverse:
        res_x, res_z = res_z, res_x

    result = smsdia.compare_cox(res_x, res_z, result_object=True)

    # rtol: R prints 15 significant digits
    assert_allclose(result.statistic, statistic, rtol=1e-12)
    assert_allclose(result.pvalue, pvalue, rtol=1e-12)


# Reference values from R 4.5.3 with lmtest 0.9.40, from the data and the
# whitening of test_compare_cox_weighted_r_reference, where e holds the
# whitened variables: yw, the columns c, a and b of Xw, and z of Zw:
#   fm1 <- lm(yw ~ 0 + c + a + b, data = e)
#   fm2 <- lm(yw ~ 0 + c + a + z, data = e)
#   encomptest(fm1, fm2); jtest(fm1, fm2)
# encomptest(lm(y ~ x1 + x2, d, weights = w), lm(y ~ x1 + x3, d, weights = w))
# gives the values of "wls" too; jtest ignores the weights of a weighted lm.
# The rows are "M1 vs. ME" and "M2 vs. ME" of encomptest, and
# "M1 + fitted(M2)" and "M2 + fitted(M1)" of jtest.
@pytest.mark.parametrize(
    "case, encompassing, jtest",
    [
        (
            "wls",
            [
                [0.876806779797885, 0.35309851439873, 1, 56],
                [2.30090372479487, 0.134923967484783, 1, 56],
            ],
            [
                [0.936379613083223, 0.35309851439873],
                [1.51687300878975, 0.134923967484783],
            ],
        ),
        (
            "gls",
            [
                [0.370904901816821, 0.544974276220276, 1, 56],
                [0.867611336453899, 0.355615858026157, 1, 56],
            ],
            [
                [0.609019623507169, 0.544974276220281],
                [0.931456567132305, 0.355615858026158],
            ],
        ),
        (
            "glsar",
            [
                [1.05299099400641, 0.309311298565846, 1, 55],
                [9.05692330211589, 0.00394439151659648, 1, 55],
            ],
            [
                [1.02615349436933, 0.30931129856585],
                [3.00947226305807, 0.00394439151659651],
            ],
        ),
    ],
    ids=["wls", "gls-dense", "glsar"],
)
def test_compare_encompassing_j_weighted_r_reference(case, encompassing, jtest):
    seed, data = (20261284, "gls") if case == "gls" else (20261189, "wls")
    y, exog_x, exog_z, weights = _cox_data(seed, data)
    obs = np.arange(y.shape[0])
    mod_class, kwds = {
        "wls": (WLS, {"weights": weights}),
        "gls": (GLS, {"sigma": 0.5 ** np.abs(np.subtract.outer(obs, obs))}),
        "glsar": (GLSAR, {"rho": 0.5}),
    }[case]
    res_x = mod_class(y, exog_x, **kwds).fit()
    res_z = mod_class(y, exog_z, **kwds).fit()

    # rtol: the p-values differ by up to 1.3e-12 between platforms
    result = smsdia.compare_encompassing(res_x, res_z)
    assert_allclose(result, encompassing, rtol=1e-10)
    result = [
        smsdia.compare_j(res_z, res_x, result_object=True)[:2],
        smsdia.compare_j(res_x, res_z, result_object=True)[:2],
    ]
    assert_allclose(result, jtest, rtol=1e-10)


@pytest.mark.parametrize("cov_type", ["nonrobust", "HC0", "HC3"])
def test_compare_encompassing_wls_direct(cov_type):
    # the test of a WLS result is the Wald test in the WLS model with the
    # same weights that nests the two models
    y, exog_x, exog_z, weights = _cox_data(20261131, "wls")
    exog = np.column_stack([exog_x, exog_z[:, 2]])
    res = WLS(y, exog, weights=weights).fit(cov_type=cov_type)
    # x is tested by the coefficient of x3, z by the coefficient of x2
    expected = []
    for idx in (3, 2):
        test = res.wald_test(np.eye(4)[[idx]], use_f=True, scalar=True)
        expected.append([test.statistic, test.pvalue, test.df_num, test.df_denom])

    res_x = WLS(y, exog_x, weights=weights).fit()
    res_z = WLS(y, exog_z, weights=weights).fit()
    result = smsdia.compare_encompassing(res_x, res_z, cov_type=cov_type)
    assert_allclose(result, expected, rtol=1e-10)


@pytest.mark.parametrize("func", NONNESTED_TESTS)
@pytest.mark.parametrize("case", ["wls-weights", "ols-wls", "glsar-rho", "glsar-order"])
def test_nonnested_different_whitening(case, func):
    # the tests need both models to whiten the data in the same way
    y, exog_x, exog_z, weights = _cox_data(20261131, "wls")
    rho = np.array([0.5])
    res_x, res_z = {
        "wls-weights": (
            WLS(y, exog_x, weights=weights),
            WLS(y, exog_z, weights=weights**2),
        ),
        "ols-wls": (OLS(y, exog_x), WLS(y, exog_z, weights=weights)),
        "glsar-rho": (GLSAR(y, exog_x, rho=rho), GLSAR(y, exog_z, rho=0.6 * rho)),
        "glsar-order": (
            GLSAR(y, exog_x, rho=rho),
            GLSAR(y, exog_z, rho=np.array([0.5, 0.2])),
        ),
    }[case]
    res_x = res_x.fit()
    res_z = res_z.fit()
    msg = "the two models must whiten the data in the same way"
    with pytest.raises(ValueError, match=msg):
        func(res_x, res_z)
    with pytest.raises(ValueError, match=msg):
        func(res_z, res_x)


@pytest.mark.parametrize("func", NONNESTED_TESTS)
def test_nonnested_glsar_iterative_fit(func):
    # GLSAR results of iterative_fit estimate rho for each model, so two of
    # them whiten the data in different ways; the second model fit with the
    # rho of the first whitens the data in the same way
    y, exog_x, exog_z, _ = _cox_data(20261284, "gls")
    res_x = GLSAR(y, exog_x, rho=1).iterative_fit(maxiter=10)
    res_z_own_rho = GLSAR(y, exog_z, rho=1).iterative_fit(maxiter=10)
    with pytest.raises(ValueError, match=r"rho=res_x\.model\.rho"):
        func(res_x, res_z_own_rho)

    res_z = GLSAR(y, exog_z, rho=res_x.model.rho).fit()
    ols_x = OLS(res_x.model.wendog, res_x.model.wexog).fit()
    ols_z = OLS(res_z.model.wendog, res_z.model.wexog).fit()
    for res_a, res_b, ols_a, ols_b in [
        (res_x, res_z, ols_x, ols_z),
        (res_z, res_x, ols_z, ols_x),
    ]:
        result = _nonnested_test(func, res_a, res_b)
        expected = _nonnested_test(func, ols_a, ols_b)
        # rtol: the whitened data of the OLS fits are rounded differently
        assert_allclose(result, expected, rtol=1e-10)


def test_compare_cox_whitening_rounding():
    # rho that differs only by rounding whitens the data in the same way,
    # including the whitened values close to zero
    y, exog_x, exog_z, _ = _cox_data(20261131, "gls")
    res_x = GLSAR(y, exog_x, rho=0.5).fit()
    res_z = GLSAR(y, exog_z, rho=0.5 + 1e-12).fit()
    res_z_same = GLSAR(y, exog_z, rho=0.5).fit()

    result = smsdia.compare_cox(res_x, res_z, result_object=True)
    expected = smsdia.compare_cox(res_x, res_z_same, result_object=True)
    # rtol: rho differs by 1e-12
    assert_allclose(result.statistic, expected.statistic, rtol=1e-8)
    assert_allclose(result.pvalue, expected.pvalue, rtol=1e-8)


def test_goldfeldquandt_split_validation():
    # a negative or oversized split used to silently return nan test results
    # from empty subsample regressions
    rs = np.random.RandomState(12345)
    y = rs.standard_normal(60)
    x = np.column_stack([np.ones(60), rs.standard_normal((60, 2))])
    with pytest.raises(ValueError, match="split must be between 0 and"):
        smsdia.het_goldfeldquandt(y, x, split=-60)
    with pytest.raises(ValueError, match="split must be between 0 and"):
        smsdia.het_goldfeldquandt(y, x, split=-61)
    # counted from the end, -1 leaves one observation in the second subsample
    with pytest.raises(ValueError, match="the second subsample has 1"):
        smsdia.het_goldfeldquandt(y, x, split=-1)
    with pytest.raises(ValueError, match=r"\(60\), got 60$"):
        smsdia.het_goldfeldquandt(y, x, split=60)
    # a fraction that is rounded to 0 reports the value that was given
    with pytest.raises(ValueError, match=r"got 0.001, which is 0 observations"):
        smsdia.het_goldfeldquandt(y, x, split=0.001)
    # the fraction form and the default stay valid
    smsdia.het_goldfeldquandt(y, x, split=0.5, result_object=False)
    smsdia.het_goldfeldquandt(y, x, result_object=False)


# R 4.5.3, lmtest 0.9.40, with infl and realint from macrodata in macro.csv
# library(lmtest)
# d <- read.csv("macro.csv")
# L <- function(v, k) c(rep(NA, k), head(v, -k))
# y <- d$infl; x <- d$realint
# df <- data.frame(y=y, y1=L(y,1), y2=L(y,2), x=x, x1=L(x,1), x2=L(x,2))[-(1:2),]
# fm <- lm(y ~ y1 + y2, data=df)
# fm <- lm(y ~ y1 + y2 + x, data=df)
# fm <- lm(y ~ y1 + y2 + x + x1 + x2, data=df)
# fm <- lm(y ~ x + x1 + x2, data=df)
# c(bgtest(fm, order=4)[c("statistic", "p.value")],
#   bgtest(fm, order=4, type="F")[c("statistic", "p.value")])
@pytest.mark.parametrize(
    "model, kwargs, r_values",
    [
        (
            AutoReg,
            {"lags": 2},
            [18.3926662584388, 0.0010340160604162, 4.88504100715236, 0.00089502087431],
        ),
        (
            AutoReg,
            {"lags": 2, "exog": True},
            [151.425270595411, 1.00759773393592e-31, 147.378904413188, 1.590989e-57],
        ),
        (
            ARDL,
            {"lags": 2, "exog": True, "order": 2},
            [22.1339505394649, 0.000188482976583515, 5.90886946654817, 0.00016691999],
        ),
        # gh-9090
        (
            ARDL,
            {"lags": 0, "exog": True, "order": 2, "causal": False},
            [182.32820946617, 2.35773057553784e-38, 471.156533745566, 2.281101e-98],
        ),
        # Without a constant in the model, a constant is added to the auxiliary
        # regression, which bgtest does not do, so only compare with OLS
        (AutoReg, {"lags": 2, "trend": "n"}, None),
    ],
)
def test_acorr_breusch_godfrey_autoreg(model, kwargs, r_values):
    data = macrodata.load_pandas().data
    kwargs = dict(kwargs)
    if kwargs.pop("exog", False):
        kwargs["exog"] = data[["realint"]]
    res = model(data["infl"], **kwargs).fit()
    bg = smsdia.acorr_breusch_godfrey(res, nlags=4, result_object=True)
    if r_values is not None:
        assert_allclose(bg[:4], r_values, rtol=1e-6)
    # The auxiliary regression must include the lags and deterministic terms,
    # so the test matches the test of the OLS fit on the same design matrix
    res_ols = OLS(res.model._y, res.model._x).fit()
    expected = smsdia.acorr_breusch_godfrey(res_ols, nlags=4, result_object=True)
    assert_allclose(bg[:4], expected[:4], rtol=1e-10)


@pytest.fixture(scope="module")
def vuong_models():
    # Reference values are from R package pscl 1.5.9, function vuong, using
    # the first 600 observations of the RAND health insurance data
    # (statsmodels.datasets.randhie). R code:
    #
    # library(pscl); library(MASS)
    # d <- read.csv("randhie.csv")[1:600, ]
    # d$any <- as.integer(d$mdvis > 0)
    # f <- mdvis ~ lncoins + idp + lpi + fmde + physlm + disea +
    #      hlthg + hlthf + hlthp
    # fm_pois <- glm(f, data = d, family = poisson)
    # fm_nb   <- glm.nb(f, data = d)
    # fm_zip  <- zeroinfl(f | 1, data = d, dist = "poisson")
    # g <- any ~ lncoins + idp + lpi + fmde + physlm + disea +
    #      hlthg + hlthf + hlthp
    # fm_logit  <- glm(g, data = d, family = binomial(link = "logit"))
    # fm_probit <- glm(g, data = d, family = binomial(link = "probit"))
    # vuong(fm_nb, fm_zip); vuong(fm_pois, fm_zip)
    # vuong(fm_logit, fm_probit)
    #
    # R reports one-sided p-values for the preferred model, which is half of
    # the two-sided p-value.
    df =randhie.load_pandas().data.iloc[:600]
    exog = add_constant(df.drop(columns="mdvis"), prepend=True)
    endog = df["mdvis"]
    any_visit = (endog > 0).astype(float)
    res = Bunch()
    res.pois = Poisson(endog, exog).fit(disp=False, maxiter=200)
    res.nb = NegativeBinomial(endog, exog).fit(disp=False, method="bfgs", maxiter=2000)
    res.zip = ZeroInflatedPoisson(endog, exog, exog_infl=np.ones((len(endog), 1))).fit(
        disp=False, maxiter=500, method="bfgs"
    )
    res.logit = Logit(any_visit, exog).fit(
        disp=False, method="bfgs", maxiter=5000, gtol=1e-8
    )
    res.probit = Probit(any_visit, exog).fit(
        disp=False, method="bfgs", maxiter=5000, gtol=1e-8
    )
    return res


@pytest.mark.parametrize(
    "first, second, correction, statistic, pvalue_one_sided",
    [
        ("nb", "zip", "none", 5.39914240647, 3.348010402e-08),
        # Both models have 11 parameters in statsmodels, including the
        # dispersion parameter alpha, so the corrections have no effect.
        # R's vuong does not count the dispersion parameter of glm.nb, so
        # R's corrected values for this pair are not comparable.
        ("nb", "zip", "aic", 5.39914240647, 3.348010402e-08),
        ("nb", "zip", "bic", 5.39914240647, 3.348010402e-08),
        ("pois", "zip", "none", -5.80352801939, 3.246694792e-09),
        ("pois", "zip", "aic", -5.77880320452, 3.761693164e-09),
        ("pois", "zip", "bic", -5.72444656867, 5.188572992e-09),
        ("logit", "probit", "none", 1.33866944779, 0.09033915332),
        ("logit", "probit", "aic", 1.33866944779, 0.09033915332),
        ("logit", "probit", "bic", 1.33866944779, 0.09033915332),
    ],
)
def test_compare_vuong_r(
    vuong_models, first, second, correction, statistic, pvalue_one_sided
):
    res = smsdia.compare_vuong(
        vuong_models[first], vuong_models[second], correction=correction
    )
    assert isinstance(res, smsdia.VuongTestResult)
    stat, pval = res
    assert_allclose(stat, statistic, rtol=1e-4)
    assert_allclose(pval, 2 * pvalue_one_sided, rtol=1e-3)

    # one-sided alternatives, R reports the p-value of the preferred model
    larger = smsdia.compare_vuong(
        vuong_models[first],
        vuong_models[second],
        correction=correction,
        alternative="larger",
    )
    smaller = smsdia.compare_vuong(
        vuong_models[first],
        vuong_models[second],
        correction=correction,
        alternative="smaller",
    )
    preferred = larger if statistic > 0 else smaller
    assert_allclose(preferred.pvalue, pvalue_one_sided, rtol=1e-3)
    assert_allclose(larger.pvalue + smaller.pvalue, 1, rtol=1e-12)


@pytest.mark.parametrize(
    "first, second, positive",
    [("nb", "zip", True), ("pois", "zip", False)],
)
def test_compare_vuong_alternative(vuong_models, first, second, positive):
    res1, res2 = vuong_models[first], vuong_models[second]
    two_sided = smsdia.compare_vuong(res1, res2)
    larger = smsdia.compare_vuong(res1, res2, alternative="larger")
    smaller = smsdia.compare_vuong(res1, res2, alternative="smaller")
    assert (two_sided.statistic > 0) == positive
    assert_allclose(larger.statistic, two_sided.statistic, rtol=1e-12)
    assert_allclose(smaller.statistic, two_sided.statistic, rtol=1e-12)
    assert_allclose(larger.pvalue, stats.norm.sf(two_sided.statistic), rtol=1e-12)
    assert_allclose(smaller.pvalue, stats.norm.cdf(two_sided.statistic), rtol=1e-12)
    assert_allclose(
        two_sided.pvalue, 2 * stats.norm.sf(abs(two_sided.statistic)), rtol=1e-12
    )


def test_compare_vuong_swap(vuong_models):
    res12 = smsdia.compare_vuong(
        vuong_models["nb"], vuong_models["zip"], correction="bic"
    )
    res21 = smsdia.compare_vuong(
        vuong_models["zip"], vuong_models["nb"], correction="bic"
    )
    assert_allclose(res12.statistic, -res21.statistic, rtol=1e-12)
    assert_allclose(res12.pvalue, res21.pvalue, rtol=1e-12)


def test_compare_vuong_identical(vuong_models):
    res = smsdia.compare_vuong(vuong_models["logit"], vuong_models["logit"])
    assert np.isnan(res.statistic)
    assert np.isnan(res.pvalue)


def test_compare_vuong_errors(vuong_models):
    pois, logit = vuong_models["pois"], vuong_models["logit"]
    with pytest.raises(ValueError, match="same dependent variable"):
        smsdia.compare_vuong(pois, logit)
    with pytest.raises(ValueError, match="correction"):
        smsdia.compare_vuong(pois, pois, correction="hqic")
    with pytest.raises(ValueError, match="alternative"):
        smsdia.compare_vuong(pois, pois, alternative="greater")

    # OLS does not provide the log-likelihood of each observation
    rng = np.random.default_rng(0)
    x = add_constant(rng.standard_normal((30, 2)))
    y = x.sum(1) + rng.standard_normal(30)
    res_ols = OLS(y, x).fit()
    with pytest.raises(ValueError, match="loglikeobs"):
        smsdia.compare_vuong(res_ols, res_ols)

    # different number of observations
    cnt = rng.poisson(3, size=30)
    res_a = Poisson(cnt, x).fit(disp=False)
    res_b = Poisson(cnt[:20], x[:20]).fit(disp=False)
    with pytest.raises(ValueError, match="number of observations"):
        smsdia.compare_vuong(res_a, res_b)


def test_compare_vuong_inconsistent_llf(vuong_models):
    class FakeResults:
        def __init__(self, res):
            self.model = res.model
            self.params = res.params
            self.llf = res.llf + 10

    with pytest.raises(ValueError, match="does not add up"):
        smsdia.compare_vuong(FakeResults(vuong_models["logit"]), vuong_models["probit"])


@pytest.mark.parametrize("int_type", [np.int8, np.uint8, np.int64])
@pytest.mark.parametrize(
    "func", [smsdia.acorr_lm, smsdia.het_arch], ids=["acorr_lm", "het_arch"]
)
def test_ddof_numpy_int_scalar(func, int_type):
    # A NumPy integer ddof kept its dtype when it was subtracted from the
    # number of observations. With 300 observations int8 and uint8 overflowed
    resid = np.random.default_rng(13).standard_normal(300)
    expected = func(resid, nlags=3, ddof=2, result_object=True)
    res = func(resid, nlags=3, ddof=int_type(2), result_object=True)
    assert_allclose(res.lm, expected.lm, rtol=1e-12)
    assert_allclose(res.lmpval, expected.lmpval, rtol=1e-12)


@pytest.mark.parametrize("sort", [False, True])
@pytest.mark.parametrize("kind", ["WLS", "GLS", "GLSAR"])
def test_recursive_residuals_whitened(kind, sort):
    # The recursive residuals used endog and exog before whitening, so
    # weights, sigma and rho were ignored. The test is that of OLS on the
    # data transformed by hand
    rs = np.random.default_rng(20261224)
    nobs = 60
    x = add_constant(rs.standard_normal((nobs, 2)))
    y = x.sum(1) + rs.standard_normal(nobs)
    order = np.argsort(x[:, 1]) if sort else np.arange(nobs)
    if kind == "WLS":
        weights = rs.uniform(0.1, 5, nobs)
        res = WLS(y, x, weights=weights).fit()
        root = np.sqrt(weights)
        yw, xw, order_w = y * root, x * root[:, None], order
    elif kind == "GLS":
        sigma = 0.5 ** np.abs(np.subtract.outer(np.arange(nobs), np.arange(nobs)))
        res = GLS(y, x, sigma=sigma).fit()
        # the inverse of the lower triangular Cholesky factor of sigma
        root = np.linalg.inv(np.linalg.cholesky(sigma))
        yw, xw, order_w = root @ y, root @ x, order
    else:
        res = GLSAR(y, x, rho=np.array([0.5, 0.2])).fit()
        yw = y[2:] - 0.5 * y[1:-1] - 0.2 * y[:-2]
        xw = x[2:] - 0.5 * x[1:-1] - 0.2 * x[:-2]
        order_w = order[order >= 2] - 2
    ref = OLS(yw[order_w], xw[order_w]).fit()
    order_by = order if sort else None

    result = smsdia.recursive_olsresiduals(res, order_by=order_by)
    expected = smsdia.recursive_olsresiduals(ref)
    for actual, desired in zip(result, expected, strict=True):
        assert_allclose(actual, desired, rtol=1e-8, atol=1e-10)
    if not sort:
        # the last recursive estimate is that of the full sample
        assert_allclose(result[1][-1], res.params, rtol=1e-8)
    hc = smsdia.linear_harvey_collier(res, order_by=order_by)
    assert_allclose(hc, smsdia.linear_harvey_collier(ref), rtol=1e-7)


@pytest.mark.parametrize(
    "columns, stat, df",
    [
        (["GNP", "ARMED", "YEAR"], -1.3587432119975165, 11),
        (["GNPDEFL", "GNP", "UNEMP", "ARMED", "POP", "YEAR"], -0.6429816053084888, 8),
    ],
)
def test_harvey_collier_longley(columns, stat, df):
    # The t statistic of the recursive residuals of the Longley data,
    # computed with exact rational arithmetic. It was -0.567 for the first
    # model
    data = longley.load_pandas().data
    res = OLS(data["TOTEMP"], add_constant(data[columns])).fit()
    hc = smsdia.linear_harvey_collier(res)
    assert_allclose(hc[0], stat, rtol=1e-9)
    assert_allclose(hc[1], 2 * stats.t.sf(abs(stat), df), rtol=1e-9)


@pytest.mark.parametrize("lamda", [0.0, 1.0])
def test_recursive_olsresiduals_large_units(lamda):
    # The recursive estimates and residuals are those of (ridge) least squares
    # on the expanding sample, computed here with columns scaled to unit norm
    data = macrodata.load_pandas().data
    exog = add_constant(data[["year", "realgdp", "tbilrate"]]).to_numpy()
    endog = data["realcons"].to_numpy()
    res = OLS(endog, exog).fit()
    result = smsdia.recursive_olsresiduals(res, skip=8, lamda=lamda)

    scale = np.linalg.norm(exog, axis=0)
    ridge = np.sqrt(lamda) * np.eye(4) / scale
    params, resid = [], []
    for t in range(8, len(endog) + 1):
        x = np.vstack([exog[:t] / scale, ridge])
        q, r = np.linalg.qr(x)
        beta = np.linalg.solve(r, q.T @ np.r_[endog[:t], np.zeros(4)]) / scale
        params.append(beta)
        if t < len(endog):
            v = np.linalg.solve(r.T, exog[t] / scale)
            resid.append((endog[t] - exog[t] @ beta) / np.sqrt(1 + v @ v))

    assert_allclose(result[1][7:], params, rtol=1e-7)
    assert_allclose(result[4][8:], resid, rtol=1e-7)


def test_recursive_olsresiduals_units():
    # The units of the regressors only change those of the estimates
    data = macrodata.load_pandas().data
    exog = add_constant(data[["realgdp", "realdpi", "tbilrate"]])
    units = np.array([1, 1e9, 1, 1e-6])
    res = smsdia.recursive_olsresiduals(OLS(data["realcons"], exog).fit())
    res_units = smsdia.recursive_olsresiduals(OLS(data["realcons"], exog * units).fit())
    assert_allclose(res_units[1][3:] * units, res[1][3:], rtol=1e-8)
    for i in [0, 2, 3, 4]:
        assert_allclose(res_units[i][4:], res[i][4:], rtol=1e-8)


def test_goldfeldquandt_perfect_fit_first_subsample():
    x = np.arange(20.0)[:, None]
    y = np.zeros(20)
    y[10:] = np.random.default_rng(0).normal(size=10)
    with np.errstate(divide="ignore", invalid="ignore"):
        fval, pval, _ = smsdia.het_goldfeldquandt(y, x)
    assert fval == np.inf
    assert pval == 0


@pytest.fixture(scope="module")
def macro_growth():
    # ginv, ggdp and lint in results/generate_results_diagnostics.R
    d = macrodata.load_pandas().data
    ginv = 400 * np.diff(np.log(d["realinv"].to_numpy()))
    ggdp = 400 * np.diff(np.log(d["realgdp"].to_numpy()))
    return ginv, ggdp, d["realint"].to_numpy()[:-1]


COV_KWDS = {"HAC": {"maxlags": 4, "use_correction": False}}
COV_TYPES = ["nonrobust", "HC0", "HC1", "HC2", "HC3", "HAC"]


@pytest.mark.parametrize("use_f", [False, True])
@pytest.mark.parametrize("cov_type", COV_TYPES)
@pytest.mark.parametrize("test_type", ["fitted", "exog", "princomp"])
def test_reset_r(macro_growth, test_type, cov_type, use_f):
    # R lmtest::resettest with a sandwich covariance, power 2 and 3
    ginv, ggdp, lint = macro_growth
    res = OLS(ginv, add_constant(np.column_stack([ggdp, lint]))).fit()
    cov_kwds = COV_KWDS.get(cov_type)
    actual = smsdia.linear_reset(
        res, test_type=test_type, use_f=use_f, cov_type=cov_type, cov_kwds=cov_kwds
    )
    expected = r_values("linear_reset")[
        f"{test_type} {cov_type} {'F' if use_f else 'Chisq'}"
    ]
    # R does not standardize the regressors before the principal component is
    # computed. It has standardized data here, which span the same regression.
    # The NIPALS algorithm of statsmodels stops at a tolerance, so that the
    # component and the statistic have only about 6 digits
    rtol = 1e-5 if test_type == "princomp" else 1e-10
    assert_allclose((actual.statistic, actual.pvalue), expected, rtol=rtol)


@pytest.mark.parametrize("cov_type", COV_TYPES)
def test_acorr_lm_r(macro_growth, cov_type):
    # R: regression on embed(residuals, 5), lmtest::waldtest of the four lags,
    # n R^2 for the nonrobust LM statistic
    ginv, ggdp, lint = macro_growth
    resid = OLS(ginv, add_constant(np.column_stack([ggdp, lint]))).fit().resid
    kwargs = {"cov_type": cov_type, "cov_kwds": COV_KWDS.get(cov_type)}
    actual = smsdia.acorr_lm(resid, nlags=4, result_object=True, **kwargs)
    expected = r_values("acorr_lm")
    assert_allclose(actual[:2], expected[f"{cov_type} Chisq"], rtol=1e-10)
    assert_allclose(actual[2:4], expected[f"{cov_type} F"], rtol=1e-10)
    # period=2 sets the default number of lags to 2 * period
    period = smsdia.acorr_lm(resid, period=2, result_object=True, **kwargs)
    assert_allclose(period[:4], actual[:4], rtol=1e-12)


def test_ljungbox_period_r(macro_growth):
    # R stats::Box.test for the default lags 1, ..., 2 * period
    actual = smsdia.acorr_ljungbox(macro_growth[0], period=4, boxpierce=True)
    assert_array_equal(actual.index, np.arange(1, 9))
    ref = r_values("acorr_ljungbox")
    for name, prefix in (("Ljung-Box", "lb"), ("Box-Pierce", "bp")):
        expected = [ref[f"{name} {lag}"] for lag in actual.index]
        cols = [f"{prefix}_stat", f"{prefix}_pvalue"]
        assert_allclose(actual[cols], expected, rtol=1e-10)


@pytest.mark.parametrize("frac", [0.5, 0.4])
def test_rainbow_closest_subset_r(macro_growth, frac):
    # R lmtest::raintest(order.by="mahalanobis") uses the observations closest
    # to the mean of the regressors, as closest=True. order_by gives the same
    # test if these are put in the middle of the order.
    ginv, ggdp, lint = macro_growth
    exog = add_constant(np.column_stack([ggdp, lint]))
    nobs = len(ginv)
    dev = exog[:, 1:] - exog[:, 1:].mean(0)
    dist = np.einsum("ij,jk,ik->i", dev, np.linalg.inv(dev.T @ dev), dev)
    order = np.argsort(dist)
    n_sub = int(frac * nobs)
    low = int(np.ceil(0.5 * (1 - frac) * nobs))
    closest, others = order[:n_sub], order[n_sub:]
    order_by = np.concatenate([others[:low], closest, others[low:]])
    res = OLS(ginv, exog).fit()
    expected = r_values("linear_rainbow")[f"closest {frac}"]
    actual = smsdia.linear_rainbow(res, frac, order_by=order_by)
    assert_allclose(actual, expected, rtol=1e-10)
    actual = smsdia.linear_rainbow(res, frac, use_distance=True, closest=True)
    assert_allclose(actual, expected, rtol=1e-10)


@pytest.mark.parametrize("case", ["small", "macro"])
def test_pesaran_timmermann_r(macro_growth, case):
    if case == "small":
        actual = np.array([1.2, -0.4, 0.0, 0.9, -1.1, 0.5, -0.2, 0.3])
        predicted = np.array([0.6, -0.2, -0.1, 1.0, 0.7, 0.2, -0.4, -0.6])
    else:
        ginv, ggdp, _ = macro_growth
        actual, predicted = ginv[1:], (ggdp - ggdp.mean())[:-1]
    ref = r_values("pesaran_timmermann")
    res = smsdia.pesaran_timmermann(actual, predicted, alternative="larger")
    # The variance of P* in R rugarch::DACTest and tstests::dac_test has the
    # additional term 4 py (1 - py) pz (1 - pz) / n^2. The variance of the
    # statistic is then 4 py (1 - py) pz (1 - pz) (1 / n - 1 / n^2), that is
    # (n - 1) / n times the one used here
    nobs = len(actual)
    stat_r = res.statistic * np.sqrt(nobs / (nobs - 1))
    for package in ("rugarch", "tstests"):
        expected = ref[f"{case} {package}"]
        assert_allclose((stat_r, stats.norm.sf(stat_r)), expected, rtol=1e-10)
    # Without the term the square is Pearson's chi-square statistic of
    # independence of the signs, R chisq.test(correct=FALSE)
    res2 = smsdia.pesaran_timmermann(actual, predicted)
    chi2 = (res2.statistic**2, res2.pvalue)
    assert_allclose(chi2, ref[f"{case} chisq.test"], rtol=1e-10)


def test_breaks_hansen_critical_values(macro_growth):
    # The critical values are those in Table 1 of Hansen (1992) for m + 1
    # degrees of freedom, m coefficients and the variance. The first field of
    # the array is m, although its name is nobs.
    ginv, ggdp, lint = macro_growth
    res = OLS(ginv, add_constant(np.column_stack([ggdp, lint]))).fit()
    crit = smsdia.breaks_hansen(res)[1]
    ref = r_values("breaks_hansen")
    expected = [ref[f"crit {m}"][0] for m in crit["nobs"]]
    # rtol: Hansen simulated the table and gives 2 decimals, the values from R
    # are the quantiles of the limiting distribution
    assert_allclose(crit["crit"], expected, rtol=0.011)


@pytest.mark.parametrize("drop", [None, 5, 0.2])
@pytest.mark.parametrize("split", [-25, np.int8(-25)])
def test_goldfeldquandt_negative_split_warns(split, drop):
    rs = np.random.default_rng(38342097)
    x = add_constant(rs.standard_normal((60, 2)))
    y = x.sum(1) + rs.standard_normal(60)
    expected = smsdia.het_goldfeldquandt(
        y, x, split=35, drop=drop, result_object=True
    )
    with pytest.warns(FutureWarning, match="will raise a ValueError"):
        res = smsdia.het_goldfeldquandt(
            y, x, split=split, drop=drop, result_object=True
        )
    assert_allclose(res.fval, expected.fval)
    assert_allclose(res.pval, expected.pval)


@pytest.mark.parametrize(
    "drop, match",
    [
        # the second subsample would overlap the first one
        (25, "split \\+ drop must be smaller"),
        (30, "split \\+ drop must be smaller"),
        (-5, "split must be between 0 and"),
    ],
)
def test_goldfeldquandt_negative_split_drop_raises(drop, match):
    rs = np.random.default_rng(38342097)
    x = add_constant(rs.standard_normal((60, 2)))
    y = x.sum(1) + rs.standard_normal(60)
    with pytest.raises(ValueError, match=match):
        smsdia.het_goldfeldquandt(y, x, split=-25, drop=drop)


@pytest.mark.parametrize("test", list(ORDER_BY_TESTS))
def test_order_by_negative_positions_warns(test):
    rs = np.random.default_rng(38342098)
    nobs = 60
    x = add_constant(rs.standard_normal((nobs, 2)))
    y = x.sum(1) + 0.3 * x[:, 1] ** 2 + rs.standard_normal(nobs)
    res = OLS(y, x).fit()
    order = np.argsort(x[:, 1])
    func = ORDER_BY_TESTS[test]
    expected = func(res, order)
    with pytest.warns(FutureWarning, match="will raise a ValueError"):
        actual = func(res, order - nobs)
    assert_allclose(actual, expected, rtol=1e-12)


@pytest.mark.parametrize("test", list(ORDER_BY_TESTS))
def test_order_by_centered_values_raises(test):
    # centered values of a regressor, such as a time trend, are not positions
    rs = np.random.default_rng(38342099)
    x = add_constant(rs.standard_normal((60, 2)))
    res = OLS(x.sum(1) + rs.standard_normal(60), x).fit()
    with pytest.raises(ValueError, match="order_by must contain each position"):
        ORDER_BY_TESTS[test](res, rs.permutation(60) - 30)
