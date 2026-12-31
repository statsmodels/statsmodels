"""
Tests of GLSAR and diagnostics against Gretl

Created on Thu Feb 02 21:15:47 2012

Author: Josef Perktold
License: BSD-3

"""
from pathlib import Path

import numpy as np
from numpy.testing import (
    assert_allclose,
    assert_almost_equal,
    assert_array_less,
    assert_equal,
)
import pandas as pd

from statsmodels.datasets import macrodata
from statsmodels.regression.linear_model import GLSAR, OLS
import statsmodels.stats.diagnostic as smsdia
import statsmodels.stats.outliers_influence as oi
import statsmodels.stats.sandwich_covariance as sw
from statsmodels.stats.stattools import durbin_watson
from statsmodels.tools.eval_measures import hqic
from statsmodels.tools.tools import add_constant


def compare_ftest(contrast_res, other, decimal=(5, 4)):
    assert_almost_equal(contrast_res.fvalue, other[0], decimal=decimal[0])
    assert_almost_equal(contrast_res.pvalue, other[1], decimal=decimal[1])
    assert_equal(contrast_res.df_num, other[2])
    assert_equal(contrast_res.df_denom, other[3])
    assert_equal("f", other[4])


class TestGLSARGretl:

    def test_all(self):

        d = macrodata.load_pandas().data
        # import datasetswsm.greene as g
        # d = g.load('5-1')

        # growth rates
        gs_l_realinv = 400 * np.diff(np.log(d["realinv"].values))
        gs_l_realgdp = 400 * np.diff(np.log(d["realgdp"].values))

        endogg = gs_l_realinv
        exogg = add_constant(np.c_[gs_l_realgdp, d["realint"][:-1].values])

        res_ols = OLS(endogg, exogg).fit()
        # print res_ols.params

        mod_g1 = GLSAR(endogg, exogg, rho=-0.108136)
        res_g1 = mod_g1.fit()

        mod_g2 = GLSAR(endogg, exogg, rho=-0.108136)   # -0.1335859) from R
        res_g2 = mod_g2.iterative_fit(maxiter=5)

        rho = -0.108136

        #                 coefficient   std. error   t-ratio    p-value 95% CONFIDENCE INTERVAL
        partable = np.array([
            [-9.50990,  0.990456, -9.602, 3.65e-018, -11.4631, -7.55670],
            [+4.37040,  0.208146, 21.00,  2.93e-052,  3.95993, 4.78086],
            [-0.579253, 0.268009, -2.161, 0.0319, -1.10777, -0.0507346]
        ])

        # Statistics based on the rho-differenced data:

        result_gretl_g1 = dict(
            endog_mean=("Mean dependent var", 3.113973),
            endog_std=("S.D. dependent var", 18.67447),
            ssr=("Sum squared resid", 22530.90),
            mse_resid_sqrt=("S.E. of regression", 10.66735),
            rsquared=("R-squared", 0.676973),
            rsquared_adj=("Adjusted R-squared", 0.673710),
            fvalue=("F(2, 198)", 221.0475),
            f_pvalue=("P-value(F)", 3.56e-51),
            resid_acf1=("rho", -0.003481),
            dw=("Durbin-Watson", 1.993858)
        )

        # fstatistic, p-value, df1, df2
        reset_2_3 = [5.219019, 0.00619, 2, 197, "f"]
        reset_2 = [7.268492, 0.00762, 1, 198, "f"]
        # LM-statistic, p-value, df
        arch_4 = [7.30776, 0.120491, 4, "chi2"]

        # multicollinearity

        # Chi-square(2): test-statistic, pvalue, df

        # tests
        res = res_g1  # with rho from Gretl

        # basic

        assert_almost_equal(res.params, partable[:, 0], 4)
        assert_almost_equal(res.bse, partable[:, 1], 6)
        assert_almost_equal(res.tvalues, partable[:, 2], 2)

        assert_almost_equal(res.ssr, result_gretl_g1["ssr"][1], decimal=2)
        # assert_almost_equal(res.llf, result_gretl_g1['llf'][1], decimal=7) # not in gretl
        # assert_almost_equal(res.rsquared, result_gretl_g1['rsquared'][1], decimal=7) # FAIL
        # assert_almost_equal(res.rsquared_adj, result_gretl_g1['rsquared_adj'][1], decimal=7) # FAIL
        assert_almost_equal(np.sqrt(res.mse_resid), result_gretl_g1["mse_resid_sqrt"][1], decimal=5)
        assert_almost_equal(res.fvalue, result_gretl_g1["fvalue"][1], decimal=4)
        assert_allclose(res.f_pvalue,
                        result_gretl_g1["f_pvalue"][1],
                        rtol=1e-2)
        assert_allclose(
            durbin_watson(res.wresid), result_gretl_g1["dw"][1], rtol=1e-6
        )

        # arch
        # sm_arch = smsdia.acorr_lm(res.wresid**2, maxlag=4, autolag=None)
        sm_arch = smsdia.het_arch(res.wresid, nlags=4, result_object=False)
        assert_almost_equal(sm_arch[0], arch_4[0], decimal=4)
        assert_almost_equal(sm_arch[1], arch_4[1], decimal=6)

        # tests
        res = res_g2  # with estimated rho

        # estimated lag coefficient
        assert_almost_equal(res.model.rho, rho, decimal=3)

        # basic
        assert_almost_equal(res.params, partable[:, 0], 4)
        assert_almost_equal(res.bse, partable[:, 1], 3)
        assert_almost_equal(res.tvalues, partable[:, 2], 2)

        assert_almost_equal(res.ssr, result_gretl_g1["ssr"][1], decimal=2)
        # assert_almost_equal(res.llf, result_gretl_g1['llf'][1], decimal=7) # not in gretl
        # assert_almost_equal(res.rsquared, result_gretl_g1['rsquared'][1], decimal=7) # FAIL
        # assert_almost_equal(res.rsquared_adj, result_gretl_g1['rsquared_adj'][1], decimal=7) # FAIL
        assert_almost_equal(np.sqrt(res.mse_resid), result_gretl_g1["mse_resid_sqrt"][1], decimal=5)
        assert_almost_equal(res.fvalue, result_gretl_g1["fvalue"][1], decimal=0)
        assert_almost_equal(res.f_pvalue, result_gretl_g1["f_pvalue"][1], decimal=6)
        # the estimated rho is not exactly the rho that Gretl uses
        assert_allclose(
            durbin_watson(res.wresid), result_gretl_g1["dw"][1], rtol=5e-3
        )

        c = oi.reset_ramsey(res, degree=2)
        compare_ftest(c, reset_2, decimal=(2, 4))
        c = oi.reset_ramsey(res, degree=3)
        compare_ftest(c, reset_2_3, decimal=(2, 4))

        # arch
        # sm_arch = smsdia.acorr_lm(res.wresid**2, maxlag=4, autolag=None)
        sm_arch = smsdia.het_arch(res.wresid, nlags=4, result_object=False)
        assert_almost_equal(sm_arch[0], arch_4[0], decimal=1)
        assert_almost_equal(sm_arch[1], arch_4[1], decimal=2)

        """
        Performing iterative calculation of rho...

                         ITER       RHO        ESS
                           1     -0.10734   22530.9
                           2     -0.10814   22530.9

        Model 4: Cochrane-Orcutt, using observations 1959:3-2009:3 (T = 201)
        Dependent variable: ds_l_realinv
        rho = -0.108136

                         coefficient   std. error   t-ratio    p-value
          -------------------------------------------------------------
          const           -9.50990      0.990456    -9.602    3.65e-018 ***
          ds_l_realgdp     4.37040      0.208146    21.00     2.93e-052 ***
          realint_1       -0.579253     0.268009    -2.161    0.0319    **

        Statistics based on the rho-differenced data:

        Mean dependent var   3.113973   S.D. dependent var   18.67447
        Sum squared resid    22530.90   S.E. of regression   10.66735
        R-squared            0.676973   Adjusted R-squared   0.673710
        F(2, 198)            221.0475   P-value(F)           3.56e-51
        rho                 -0.003481   Durbin-Watson        1.993858
        """

        """
        RESET test for specification (squares and cubes)
        Test statistic: F = 5.219019,
        with p-value = P(F(2,197) > 5.21902) = 0.00619

        RESET test for specification (squares only)
        Test statistic: F = 7.268492,
        with p-value = P(F(1,198) > 7.26849) = 0.00762

        RESET test for specification (cubes only)
        Test statistic: F = 5.248951,
        with p-value = P(F(1,198) > 5.24895) = 0.023:
        """

        """
        Test for ARCH of order 4

                     coefficient   std. error   t-ratio   p-value
          --------------------------------------------------------
          alpha(0)   97.0386       20.3234       4.775    3.56e-06 ***
          alpha(1)    0.176114      0.0714698    2.464    0.0146   **
          alpha(2)   -0.0488339     0.0724981   -0.6736   0.5014
          alpha(3)   -0.0705413     0.0737058   -0.9571   0.3397
          alpha(4)    0.0384531     0.0725763    0.5298   0.5968

          Null hypothesis: no ARCH effect is present
          Test statistic: LM = 7.30776
          with p-value = P(Chi-square(4) > 7.30776) = 0.120491:
        """

        """
        Variance Inflation Factors

        Minimum possible value = 1.0
        Values > 10.0 may indicate a collinearity problem

           ds_l_realgdp    1.002
              realint_1    1.002

        VIF(j) = 1/(1 - R(j)^2), where R(j) is the multiple correlation coefficient
        between variable j and the other independent variables

        Properties of matrix X'X:

         1-norm = 6862.0664
         Determinant = 1.0296049e+009
         Reciprocal condition number = 0.013819244
        """
        """
        Test for ARCH of order 4 -
          Null hypothesis: no ARCH effect is present
          Test statistic: LM = 7.30776
          with p-value = P(Chi-square(4) > 7.30776) = 0.120491

        Test of common factor restriction -
          Null hypothesis: restriction is acceptable
          Test statistic: F(2, 195) = 0.426391
          with p-value = P(F(2, 195) > 0.426391) = 0.653468

        Test for normality of residual -
          Null hypothesis: error is normally distributed
          Test statistic: Chi-square(2) = 20.2792
          with p-value = 3.94837e-005:
        """

        # no idea what this is
        """
        Augmented regression for common factor test
        OLS, using observations 1959:3-2009:3 (T = 201)
        Dependent variable: ds_l_realinv

                           coefficient   std. error   t-ratio    p-value
          ---------------------------------------------------------------
          const            -10.9481      1.35807      -8.062    7.44e-014 ***
          ds_l_realgdp       4.28893     0.229459     18.69     2.40e-045 ***
          realint_1         -0.662644    0.334872     -1.979    0.0492    **
          ds_l_realinv_1    -0.108892    0.0715042    -1.523    0.1294
          ds_l_realgdp_1     0.660443    0.390372      1.692    0.0923    *
          realint_2          0.0769695   0.341527      0.2254   0.8219

          Sum of squared residuals = 22432.8

        Test of common factor restriction

          Test statistic: F(2, 195) = 0.426391, with p-value = 0.653468
        """

        # with OLS, HAC errors

        # Model 5: OLS, using observations 1959:2-2009:3 (T = 202)
        # Dependent variable: ds_l_realinv
        # HAC standard errors, bandwidth 4 (Bartlett kernel)

        # coefficient   std. error   t-ratio    p-value 95% CONFIDENCE INTERVAL
        # for confidence interval t(199, 0.025) = 1.972

        partable = np.array([
            [-9.48167,      1.17709,     -8.055,    7.17e-014, -11.8029, -7.16049],
            [4.37422,      0.328787,    13.30,     2.62e-029, 3.72587, 5.02258],
            [-0.613997,     0.293619,    -2.091,    0.0378, -1.19300, -0.0349939]]
        )

        result_gretl_g1 = dict(
                    endog_mean=("Mean dependent var", 3.257395),
                    endog_std=("S.D. dependent var", 18.73915),
                    ssr=("Sum squared resid", 22799.68),
                    mse_resid_sqrt=("S.E. of regression", 10.70380),
                    rsquared=("R-squared", 0.676978),
                    rsquared_adj=("Adjusted R-squared", 0.673731),
                    fvalue=("F(2, 199)", 90.79971),
                    f_pvalue=("P-value(F)", 9.53e-29),
                    llf=("Log-likelihood", -763.9752),
                    aic=("Akaike criterion", 1533.950),
                    bic=("Schwarz criterion", 1543.875),
                    hqic=("Hannan-Quinn", 1537.966),
                    resid_acf1=("rho", -0.107341),
                    dw=("Durbin-Watson", 2.213805)
        )

        # for logs: dropping 70 nan or incomplete observations, T=133
        # (res_ols.model.exog <=0).any(1).sum() = 69  ?not 70
        linear_squares = [7.52477, 0.0232283, 2, "chi2"]

        # Autocorrelation, Breusch-Godfrey test for autocorrelation up to order 4

        # break
        # see cusum results in files

        arch_4 = [3.43473, 0.487871, 4, "chi2"]

        het_white = [33.503723, 0.000003, 5, "chi2"]
        het_breusch_pagan_konker = [0.709924, 0.701200, 2, "chi2"]

        reset_2_3 = [5.219019, 0.00619, 2, 197, "f"]
        reset_2 = [7.268492, 0.00762, 1, 198, "f"]

        names = "date   residual        leverage       influence        DFFITS".split()
        cur_dir = Path(__file__).parent.resolve()
        fpath = Path(cur_dir).joinpath("results/leverage_influence_ols_nostars.txt")
        lev = pd.read_csv(
            fpath, skiprows=3, skipfooter=3, sep=r"\s+", header=None, engine="python"
        )
        lev.columns = names

        res = res_ols  # for easier copying

        cov_hac = sw.cov_hac_simple(res, nlags=4, use_correction=False)
        bse_hac = sw.se_cov(cov_hac)

        assert_almost_equal(res.params, partable[:, 0], 5)
        assert_almost_equal(bse_hac, partable[:, 1], 5)
        # TODO

        assert_almost_equal(res.ssr, result_gretl_g1["ssr"][1], decimal=2)
        assert_almost_equal(res.llf, result_gretl_g1["llf"][1], decimal=4)  # not in gretl
        assert_almost_equal(
            hqic(res.llf, res.nobs, 3), result_gretl_g1["hqic"][1], decimal=3
        )
        assert_almost_equal(res.rsquared, result_gretl_g1["rsquared"][1], decimal=6)  # FAIL
        assert_almost_equal(res.rsquared_adj, result_gretl_g1["rsquared_adj"][1], decimal=6)  # FAIL
        assert_almost_equal(np.sqrt(res.mse_resid), result_gretl_g1["mse_resid_sqrt"][1], decimal=5)
        # the F statistic of Gretl uses the HAC covariance
        res_hac = res.get_robustcov_results(
            "HAC", maxlags=4, use_correction=False
        )
        assert_allclose(res_hac.fvalue, result_gretl_g1["fvalue"][1], rtol=1e-6)
        # Gretl prints three digits of the p-value
        assert_allclose(res_hac.f_pvalue, result_gretl_g1["f_pvalue"][1], rtol=5e-3)
        assert_allclose(
            durbin_watson(res.wresid), result_gretl_g1["dw"][1], rtol=1e-6
        )

        c = oi.reset_ramsey(res, degree=2)
        compare_ftest(c, reset_2, decimal=(6, 5))
        c = oi.reset_ramsey(res, degree=3)
        compare_ftest(c, reset_2_3, decimal=(6, 5))

        linear_sq = smsdia.linear_lm(res.resid, res.model.exog)
        assert_almost_equal(linear_sq[0], linear_squares[0], decimal=6)
        assert_almost_equal(linear_sq[1], linear_squares[1], decimal=7)

        hbpk = smsdia.het_breuschpagan(res.resid, res.model.exog)
        assert_almost_equal(hbpk[0], het_breusch_pagan_konker[0], decimal=6)
        assert_almost_equal(hbpk[1], het_breusch_pagan_konker[1], decimal=6)

        hw = smsdia.het_white(res.resid, res.model.exog)
        assert_almost_equal(hw[:2], het_white[:2], 6)

        # arch
        # sm_arch = smsdia.acorr_lm(res.resid**2, maxlag=4, autolag=None)
        sm_arch = smsdia.het_arch(res.resid, nlags=4, result_object=False)
        assert_almost_equal(sm_arch[0], arch_4[0], decimal=5)
        assert_almost_equal(sm_arch[1], arch_4[1], decimal=6)

        [oi.variance_inflation_factor(res.model.exog, k) for k in [1, 2]]

        infl = oi.OLSInfluence(res_ols)
        # print np.max(np.abs(lev['DFFITS'] - infl.dffits[0]))
        # print np.max(np.abs(lev['leverage'] - infl.hat_matrix_diag))
        # print np.max(np.abs(lev['influence'] - infl.influence))  # just added this based on Gretl

        # just rough test, low decimal in Gretl output,
        assert_almost_equal(lev["residual"], res.resid, decimal=3)
        assert_almost_equal(lev["DFFITS"], infl.dffits[0], decimal=3)
        assert_almost_equal(lev["leverage"], infl.hat_matrix_diag, decimal=3)
        assert_almost_equal(lev["influence"], infl.influence, decimal=4)


def test_GLSARlag():
    # test that results for lag>1 is close to lag=1, and smaller ssr

    from statsmodels.datasets import macrodata
    d2 = macrodata.load_pandas().data
    g_gdp = 400*np.diff(np.log(d2["realgdp"].values))
    g_inv = 400*np.diff(np.log(d2["realinv"].values))
    exogg = add_constant(np.c_[g_gdp, d2["realint"][:-1].values], prepend=False)

    mod1 = GLSAR(g_inv, exogg, 1)
    res1 = mod1.iterative_fit(5)

    mod4 = GLSAR(g_inv, exogg, 4)
    res4 = mod4.iterative_fit(10)

    assert_array_less(np.abs(res1.params / res4.params - 1), 0.03)
    assert_array_less(res4.ssr, res1.ssr)
    assert_array_less(np.abs(res4.bse / res1.bse) - 1, 0.015)
    assert_array_less(np.abs((res4.fittedvalues / res1.fittedvalues - 1).mean()),
                      0.015)
    assert_equal(len(mod4.rho), 4)


def test_glsar_ar2_gretl():
    # gretl: ar 1 2 ; infl 0 unemp tbilrate, see results/glsar_ar2_gretl.inp.
    # gretl estimates rho by OLS on lagged residuals and iterative_fit by the
    # Yule-Walker equations, so the estimates are compared at the rho of gretl
    data = macrodata.load_pandas().data
    exog = add_constant(data[["unemp", "tbilrate"]])
    rho = [0.354124160676063, 0.265261371450863]
    res = GLSAR(data["infl"], exog, rho=rho).fit()
    params = [1.00326223201939, -0.175839274685569, 0.764106400856462]
    bse = [1.53927556494807, 0.225497380943819, 0.114666001345162]
    assert res.wresid.shape[0] == 201
    assert_allclose(res.params, params, rtol=1e-9)
    assert_allclose(res.bse, bse, rtol=1e-9)
    assert_allclose(res.ssr, 936.187675294051, rtol=1e-11)
    assert_allclose(np.sqrt(res.scale), 2.17444719004468, rtol=1e-11)


def test_glsar_ar2_iterative_fit_r():
    # lm on the transformed data and Yule-Walker from acf, iterated to the
    # fixed point, see results/generate_results_gls_glsar.R
    data = macrodata.load_pandas().data
    exog = add_constant(data[["unemp", "tbilrate"]])
    model = GLSAR(data["infl"], exog, 2)
    res = model.iterative_fit(50, rtol=1e-13)
    assert res.converged
    params = [1.005972717800471, -0.175352103171665, 0.762575425057240]
    bse = [1.507101672908630, 0.221803711719300, 0.112937654475765]
    assert_allclose(model.rho, [0.349146203170279, 0.259585505756064], rtol=1e-10)
    assert_allclose(res.params, params, rtol=1e-10)
    assert_allclose(res.bse, bse, rtol=1e-10)
    # the likelihood of the 201 transformed observations, as with lm
    assert_allclose(res.llf, -439.83833391761, rtol=1e-11)
