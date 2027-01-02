"""
Test functions for models.regression
"""
from statsmodels.compat.python import PYTHON_IMPL_WASM, lrange

# TODO: Test for LM
from statsmodels.compat.scipy import SP_LT_116

import contextlib
from pathlib import Path
import pickle
from types import SimpleNamespace
import warnings

import numpy as np
from numpy.testing import (
    assert_,
    assert_allclose,
    assert_almost_equal,
    assert_equal,
)
import pandas as pd
from pandas.testing import assert_frame_equal
import pytest
from scipy.linalg import toeplitz
from scipy.signal import lfilter
from scipy.stats import chi2, laplace, t as student_t

from statsmodels.datasets import longley, sunspots
from statsmodels.formula._manager import FormulaManager
from statsmodels.iolib.summary import Summary
from statsmodels.regression.linear_model import (
    GLS,
    GLSAR,
    OLS,
    WLS,
    CompareLRTestResult,
    ELTestResult,
    RegressionModel,
    YuleWalkerResult,
    burg,
    yule_walker,
)
from statsmodels.regression.quantile_regression import QuantReg
from statsmodels.tools._testing import is_python_float
from statsmodels.tools.numdiff import approx_hess
from statsmodels.tools.sm_exceptions import (
    InvalidTestWarning,
    MissingDataError,
    SingularMatrixWarning,
    ValueWarning,
)
from statsmodels.tools.testing import warns_or_none
from statsmodels.tools.tools import add_constant

DECIMAL_4 = 4
DECIMAL_3 = 3
DECIMAL_2 = 2
DECIMAL_1 = 1
DECIMAL_7 = 7
DECIMAL_0 = 0

try:
    import cvxopt  # noqa:F401

    has_cvxopt = True
except ImportError:
    has_cvxopt = False


class CheckRegressionResults:
    """
    res2 contains results from Rmodelwrap or were obtained from a statistical
    packages such as R, Stata, or SAS and were written to model_results
    """

    decimal_params = DECIMAL_4

    def test_params(self):
        assert_almost_equal(self.res1.params, self.res2.params, self.decimal_params)

    decimal_standarderrors = DECIMAL_4

    def test_standarderrors(self):
        assert_allclose(self.res1.bse, self.res2.bse, self.decimal_standarderrors)

    decimal_confidenceintervals = DECIMAL_4

    def test_confidenceintervals(self):
        # NOTE: stata rounds residuals (at least) to sig digits so approx_equal
        conf1 = self.res1.conf_int()
        conf2 = self.res2.conf_int()
        for i in range(len(conf1)):
            assert_allclose(
                conf1[i][0],
                conf2[i][0],
                rtol=10**-self.decimal_confidenceintervals,
            )
            assert_allclose(
                conf1[i][1],
                conf2[i][1],
                rtol=10**-self.decimal_confidenceintervals,
            )

    decimal_scale = DECIMAL_4

    def test_scale(self):
        assert_almost_equal(self.res1.scale, self.res2.scale, self.decimal_scale)

    decimal_rsquared = DECIMAL_4

    def test_rsquared(self):
        assert_almost_equal(
            self.res1.rsquared, self.res2.rsquared, self.decimal_rsquared
        )

    decimal_rsquared_adj = DECIMAL_4

    def test_rsquared_adj(self):
        assert_almost_equal(
            self.res1.rsquared_adj,
            self.res2.rsquared_adj,
            self.decimal_rsquared_adj,
        )

    def test_degrees(self):
        assert_equal(self.res1.model.df_model, self.res2.df_model)
        assert_equal(self.res1.model.df_resid, self.res2.df_resid)

    decimal_ess = DECIMAL_4

    def test_ess(self):
        # Explained Sum of Squares
        assert_almost_equal(self.res1.ess, self.res2.ess, self.decimal_ess)

    decimal_ssr = DECIMAL_4

    def test_sumof_squaredresids(self):
        assert_almost_equal(self.res1.ssr, self.res2.ssr, self.decimal_ssr)

    decimal_mse_resid = DECIMAL_4

    def test_mse_resid(self):
        # Mean squared error of residuals
        assert_almost_equal(
            self.res1.mse_model, self.res2.mse_model, self.decimal_mse_resid
        )

    decimal_mse_model = DECIMAL_4

    def test_mse_model(self):
        assert_almost_equal(
            self.res1.mse_resid, self.res2.mse_resid, self.decimal_mse_model
        )

    decimal_mse_total = DECIMAL_4

    def test_mse_total(self):
        assert_almost_equal(
            self.res1.mse_total,
            self.res2.mse_total,
            self.decimal_mse_total,
            err_msg=f"Test class {self}",
        )

    decimal_fvalue = DECIMAL_4

    def test_fvalue(self):
        # did not change this, not sure it should complain -inf not equal -inf
        # if not (np.isinf(self.res1.fvalue) and np.isinf(self.res2.fvalue)):
        assert_almost_equal(self.res1.fvalue, self.res2.fvalue, self.decimal_fvalue)

    decimal_loglike = DECIMAL_4

    def test_loglike(self):
        assert_almost_equal(self.res1.llf, self.res2.llf, self.decimal_loglike)

    decimal_aic = DECIMAL_4

    def test_aic(self):
        assert_almost_equal(self.res1.aic, self.res2.aic, self.decimal_aic)
        # the following just checks the definition
        aicc1 = self.res1.info_criteria("aicc")
        k = self.res1.df_model + self.res1.model.k_constant
        nobs = self.res1.model.nobs
        aicc2 = self.res1.aic + 2 * (k**2 + k) / (nobs - k - 1)
        assert_allclose(aicc1, aicc2, rtol=1e-10)
        hqic1 = self.res1.info_criteria("hqic")
        hqic2 = (self.res1.aic - 2 * k) + 2 * np.log(np.log(nobs)) * k
        assert_allclose(hqic1, hqic2, rtol=1e-10)
        assert_allclose(self.res1.info_criteria("aic"), self.res1.aic, rtol=1e-10)
        assert_allclose(self.res1.info_criteria("AIC"), self.res1.aic, rtol=1e-10)
        assert_allclose(self.res1.info_criteria("bic"), self.res1.bic, rtol=1e-10)
        with pytest.raises(ValueError, match="crit"):
            self.res1.info_criteria("not-a-real-criterion")

    decimal_bic = DECIMAL_4

    def test_bic(self):
        assert_almost_equal(self.res1.bic, self.res2.bic, self.decimal_bic)

    decimal_pvalues = DECIMAL_4

    def test_pvalues(self):
        assert_almost_equal(self.res1.pvalues, self.res2.pvalues, self.decimal_pvalues)

    decimal_wresid = DECIMAL_4

    def test_wresid(self):
        assert_almost_equal(self.res1.wresid, self.res2.wresid, self.decimal_wresid)

    decimal_resids = DECIMAL_4

    def test_resids(self):
        assert_almost_equal(self.res1.resid, self.res2.resid, self.decimal_resids)

    decimal_norm_resids = DECIMAL_4

    def test_norm_resids(self):
        assert_almost_equal(
            self.res1.resid_pearson,
            self.res2.resid_pearson,
            self.decimal_norm_resids,
        )


# TODO: test fittedvalues and what else?


class TestOLS(CheckRegressionResults):
    @classmethod
    def setup_class(cls):
        from .results.results_regression import Longley

        data = longley.load()
        endog = np.asarray(data.endog)
        exog = np.asarray(data.exog)
        exog = add_constant(exog, prepend=False)
        res1 = OLS(endog, exog).fit()
        res2 = Longley()
        res2.wresid = res2.resid  # OLS: the whitened residuals are resid
        cls.res1 = res1
        cls.res2 = res2

        res_qr = OLS(endog, exog).fit(method="qr")

        model_qr = OLS(endog, exog)
        Q, R = np.linalg.qr(exog)
        model_qr.exog_Q, model_qr.exog_R = Q, R
        model_qr.normalized_cov_params = np.linalg.inv(np.dot(R.T, R))
        model_qr.rank = np.linalg.matrix_rank(R)
        res_qr2 = model_qr.fit(method="qr")

        cls.res_qr = res_qr
        cls.res_qr_manual = res_qr2

    def test_eigenvalues(self):
        eigenval_perc_diff = self.res_qr.eigenvals - self.res_qr_manual.eigenvals
        eigenval_perc_diff /= self.res_qr.eigenvals
        zeros = np.zeros_like(eigenval_perc_diff)
        assert_almost_equal(eigenval_perc_diff, zeros, DECIMAL_7)

    # Robust error tests.  Compare values computed with SAS
    def test_HC0_errors(self):
        # They are split up because the copied results do not have any
        # DECIMAL_4 places for the last place.
        assert_almost_equal(self.res1.HC0_se[:-1], self.res2.HC0_se[:-1], DECIMAL_4)
        assert_allclose(np.round(self.res1.HC0_se[-1]), self.res2.HC0_se[-1])

    def test_HC1_errors(self):
        assert_almost_equal(self.res1.HC1_se[:-1], self.res2.HC1_se[:-1], DECIMAL_4)
        # Note: tolerance is tight; rtol=3e-7 fails while 4e-7 passes
        assert_allclose(self.res1.HC1_se[-1], self.res2.HC1_se[-1], rtol=4e-7)

    def test_HC2_errors(self):
        assert_almost_equal(self.res1.HC2_se[:-1], self.res2.HC2_se[:-1], DECIMAL_4)
        # Note: tolerance is tight; rtol=4e-7 fails while 5e-7 passes
        assert_allclose(self.res1.HC2_se[-1], self.res2.HC2_se[-1], rtol=5e-7)

    def test_HC3_errors(self):
        assert_almost_equal(self.res1.HC3_se[:-1], self.res2.HC3_se[:-1], DECIMAL_4)
        # Note: tolerance is tight; rtol=1e-7 fails while 1.5e-7 passes
        assert_allclose(self.res1.HC3_se[-1], self.res2.HC3_se[-1], rtol=1.5e-7)

    def test_qr_params(self):
        assert_almost_equal(self.res1.params, self.res_qr.params, 6)

    def test_qr_normalized_cov_params(self):
        # todo: need assert_close
        assert_almost_equal(
            np.ones_like(self.res1.normalized_cov_params),
            self.res1.normalized_cov_params / self.res_qr.normalized_cov_params,
            5,
        )

    def test_missing(self):
        data = longley.load()
        data.exog = add_constant(data.exog, prepend=False)
        data.endog[[3, 7, 14]] = np.nan
        mod = OLS(data.endog, data.exog, missing="drop")
        assert_equal(mod.endog.shape[0], 13)
        assert_equal(mod.exog.shape[0], 13)

    def test_rsquared_adj_overfit(self):
        # Test that if df_resid = 0, rsquared_adj = 0.
        # This is a regression test for user issue:
        # https://github.com/statsmodels/statsmodels/issues/868
        rs = np.random.RandomState(323212)
        with warnings.catch_warnings(record=True):
            x = rs.randn(5)
            y = rs.randn(5, 6)
            with pytest.warns(SingularMatrixWarning, match="The design matrix is rank"):
                # Intentional to get a nan rsquared_adj
                results = OLS(x, y).fit()
            rsquared_adj = results.rsquared_adj
            assert_equal(rsquared_adj, np.nan)

    def test_qr_alternatives(self):
        assert_allclose(self.res_qr.params, self.res_qr_manual.params, rtol=5e-12)

    def test_norm_resid(self):
        resid = self.res1.wresid
        norm_resid = resid / np.sqrt(np.sum(resid**2.0) / self.res1.df_resid)
        model_norm_resid = self.res1.resid_pearson
        assert_almost_equal(model_norm_resid, norm_resid, DECIMAL_7)

    def test_summary_slim(self):
        # check that slim summary is smaller, does not verify content
        # SciPy 1.8-1.15 warns that kurtosistest needs 20 observations
        with warns_or_none(UserWarning, match="`?kurtosistest"):
            summ = self.res1.summary(slim=True)
        assert len(summ.tables) == 2
        assert len(str(summ)) < 6700

    def test_norm_resid_zero_variance(self):
        with warnings.catch_warnings(record=True):
            y = self.res1.model.endog
            res = OLS(y, y).fit()
            assert_allclose(res.scale, 0, atol=1e-20)
            assert_allclose(res.wresid, res.resid_pearson, atol=5e-11)


class TestRTO(CheckRegressionResults):
    @classmethod
    def setup_class(cls):
        from .results.results_regression import LongleyRTO

        data = longley.load()
        endog = np.asarray(data.endog)
        exog = np.asarray(data.exog)
        res1 = OLS(endog, exog).fit()
        res2 = LongleyRTO()
        res2.wresid = res2.resid  # OLS: the whitened residuals are resid
        cls.res1 = res1
        cls.res2 = res2

        res_qr = OLS(endog, exog).fit(method="qr")
        cls.res_qr = res_qr


class TestFtest:
    """
    Tests f_test vs. RegressionResults
    """

    @classmethod
    def setup_class(cls):
        data = longley.load()
        data.exog = add_constant(data.exog, prepend=False)
        cls.res1 = OLS(data.endog, data.exog).fit()
        R = np.identity(7)[:-1, :]
        cls.Ftest = cls.res1.f_test(R)

    def test_F(self):
        assert_almost_equal(self.Ftest.fvalue, self.res1.fvalue, DECIMAL_4)

    def test_p(self):
        assert_almost_equal(self.Ftest.pvalue, self.res1.f_pvalue, DECIMAL_4)

    def test_Df_denom(self):
        assert_equal(self.Ftest.df_denom, self.res1.model.df_resid)

    def test_Df_num(self):
        assert_equal(self.Ftest.df_num, 6)


class TestFTest2:
    """
    A joint test that the coefficient on
    GNP = the coefficient on UNEMP  and that the coefficient on
    POP = the coefficient on YEAR for the Longley dataset.

    Ftest1 is from statsmodels.  Results are from Rpy using R's car library.
    """

    @classmethod
    def setup_class(cls):
        data = longley.load()
        columns = [f"x{i}" for i in range(1, data.exog.shape[1] + 1)]
        data.exog.columns = columns
        data.exog = add_constant(data.exog, prepend=False)
        res1 = OLS(data.endog, data.exog).fit()
        R2 = [[0, 1, -1, 0, 0, 0, 0], [0, 0, 0, 0, 1, -1, 0]]
        cls.Ftest1 = res1.f_test(R2)
        hyp = "x2 = x3, x5 = x6"
        cls.NewFtest1 = res1.f_test(hyp)

    def test_new_ftest(self):
        assert_equal(self.NewFtest1.fvalue, self.Ftest1.fvalue)

    def test_fvalue(self):
        assert_almost_equal(self.Ftest1.fvalue, 9.7404618732968196, DECIMAL_4)

    def test_pvalue(self):
        assert_almost_equal(self.Ftest1.pvalue, 0.0056052885317493459, DECIMAL_4)

    def test_df_denom(self):
        assert_equal(self.Ftest1.df_denom, 9)

    def test_df_num(self):
        assert_equal(self.Ftest1.df_num, 2)


class TestFtestQ:
    """
    A joint hypothesis test that Rb = q.  Coefficient tests are essentially
    made up.  Test values taken from Stata.
    """

    @classmethod
    def setup_class(cls):
        data = longley.load()
        data.exog = add_constant(data.exog, prepend=False)
        res1 = OLS(data.endog, data.exog).fit()
        R = np.array(
            [
                [0, 1, 1, 0, 0, 0, 0],
                [0, 1, 0, 1, 0, 0, 0],
                [0, 1, 0, 0, 0, 0, 0],
                [0, 0, 0, 0, 1, 0, 0],
                [0, 0, 0, 0, 0, 1, 0],
            ]
        )
        q = np.array([0, 0, 0, 1, 0])
        cls.Ftest1 = res1.f_test((R, q))

    def test_fvalue(self):
        assert_almost_equal(self.Ftest1.fvalue, 70.115557, 5)

    def test_pvalue(self):
        assert_almost_equal(self.Ftest1.pvalue, 6.229e-07, 10)

    def test_df_denom(self):
        assert_equal(self.Ftest1.df_denom, 9)

    def test_df_num(self):
        assert_equal(self.Ftest1.df_num, 5)


class TestTtest:
    """
    Test individual t-tests.  Ie., are the coefficients significantly
    different than zero.
    """

    @classmethod
    def setup_class(cls):
        data = longley.load()
        columns = [f"x{i}" for i in range(1, data.exog.shape[1] + 1)]
        data.exog.columns = columns
        data.exog = add_constant(data.exog, prepend=False)
        cls.res1 = OLS(data.endog, data.exog).fit()
        R = np.identity(7)
        cls.Ttest = cls.res1.t_test(R)
        hyp = "x1 = 0, x2 = 0, x3 = 0, x4 = 0, x5 = 0, x6 = 0, const = 0"
        cls.NewTTest = cls.res1.t_test(hyp)

    def test_new_tvalue(self):
        assert_equal(self.NewTTest.tvalue, self.Ttest.tvalue)

    def test_tvalue(self):
        assert_almost_equal(self.Ttest.tvalue, self.res1.tvalues, DECIMAL_4)

    def test_sd(self):
        assert_almost_equal(self.Ttest.sd, self.res1.bse, DECIMAL_4)

    def test_pvalue(self):
        assert_almost_equal(
            self.Ttest.pvalue,
            student_t.sf(np.abs(self.res1.tvalues), self.res1.model.df_resid) * 2,
            DECIMAL_4,
        )

    def test_df_denom(self):
        assert_equal(self.Ttest.df_denom, self.res1.model.df_resid)

    def test_effect(self):
        assert_almost_equal(self.Ttest.effect, self.res1.params)


class TestTtest2:
    """
    Tests the hypothesis that the coefficients on POP and YEAR
    are equal.

    Results from RPy using 'car' package.
    """

    @classmethod
    def setup_class(cls):
        R = np.zeros(7)
        R[4:6] = [1, -1]
        data = longley.load()
        data.exog = add_constant(data.exog, prepend=False)
        res1 = OLS(data.endog, data.exog).fit()
        cls.Ttest1 = res1.t_test(R, future_shape=True)

    def test_tvalue(self):
        assert_almost_equal(self.Ttest1.tvalue, -4.0167754636397284, DECIMAL_4)

    def test_sd(self):
        assert_almost_equal(self.Ttest1.sd, 455.39079425195314, DECIMAL_4)

    def test_pvalue(self):
        assert_almost_equal(self.Ttest1.pvalue, 2 * 0.0015163772380932246, DECIMAL_4)

    def test_df_denom(self):
        assert_equal(self.Ttest1.df_denom, 9)

    def test_effect(self):
        assert_almost_equal(self.Ttest1.effect, -1829.2025687186533, DECIMAL_4)


class TestGLS:
    """
    These test results were obtained by replication with R.
    """

    @classmethod
    def setup_class(cls):
        from .results.results_regression import LongleyGls

        data = longley.load()
        exog = add_constant(
            np.column_stack((data.exog.iloc[:, 1], data.exog.iloc[:, 4])),
            prepend=False,
        )
        tmp_results = OLS(data.endog, exog).fit()
        rho = np.corrcoef(tmp_results.resid[1:], tmp_results.resid[:-1])[0][
            1
        ]  # by assumption
        order = toeplitz(np.arange(16))
        sigma = rho**order
        GLS_results = GLS(data.endog, exog, sigma=sigma).fit()
        cls.res1 = GLS_results
        cls.res2 = LongleyGls()
        # attach for test_missing
        cls.sigma = sigma
        cls.exog = exog
        cls.endog = data.endog

    def test_aic(self):
        # Note: tolerance is tight; rtol=3e-3 fails while 4e-3 passes
        assert_allclose(self.res1.aic + 2, self.res2.aic, rtol=4e-3)

    def test_bic(self):
        # Note: tolerance is tight; rtol=1e-2 fails while 1.5e-2 passes
        assert_allclose(self.res1.bic, self.res2.bic, rtol=1.5e-2)

    def test_loglike(self):
        assert_almost_equal(self.res1.llf, self.res2.llf, DECIMAL_0)

    def test_params(self):
        assert_almost_equal(self.res1.params, self.res2.params, DECIMAL_1)

    def test_resid(self):
        assert_almost_equal(self.res1.resid, self.res2.resid, DECIMAL_4)

    def test_scale(self):
        assert_almost_equal(self.res1.scale, self.res2.scale, DECIMAL_4)

    def test_tvalues(self):
        assert_almost_equal(self.res1.tvalues, self.res2.tvalues, DECIMAL_4)

    def test_standarderrors(self):
        assert_almost_equal(self.res1.bse, self.res2.bse, DECIMAL_4)

    def test_fittedvalues(self):
        assert_almost_equal(self.res1.fittedvalues, self.res2.fittedvalues, DECIMAL_4)

    def test_pvalues(self):
        assert_almost_equal(self.res1.pvalues, self.res2.pvalues, DECIMAL_4)

    def test_missing(self):
        endog = self.endog.copy()  # copy or changes endog for other methods
        endog[[4, 7, 14]] = np.nan
        mod = GLS(endog, self.exog, sigma=self.sigma, missing="drop")
        assert_equal(mod.endog.shape[0], 13)
        assert_equal(mod.exog.shape[0], 13)
        assert_equal(mod.sigma.shape, (13, 13))


@pytest.mark.parametrize(
    "sigma_kind, params, bse, llf, aic, bic",
    [
        (
            "ar1",
            [1.01031059737609e05, 7.15454851461066e-02, -5.39838309654831e-01],
            [1.41310890275482e04, 1.06237548304706e-02, 1.53865050889808e-01],
            -121.413660247304,
            250.827320494608,
            253.917675383567,
        ),
        (
            "1d",
            [8.52121242257305e04, 5.99403685975307e-02, -3.67334714148446e-01],
            [1.40746301070652e04, 1.05559240754690e-02, 1.54304191552973e-01],
            -122.183331497612,
            252.366662995223,
            255.457017884182,
        ),
        (
            "ar1_het",
            [9.92141852443313e04, 6.92496249848245e-02, -5.16786767400717e-01],
            [1.43046285982320e04, 1.03906571991124e-02, 1.54668691802491e-01],
            -121.468766130410,
            250.937532260820,
            254.027887149779,
        ),
    ],
)
def test_gls_matches_nlme_ml(sigma_kind, params, bse, llf, aic, bic):
    # gls(TOTEMP ~ GNP + POP, method="ML") of nlme with corAR1(0.6, fixed=TRUE)
    # and varFixed(~GNP), see results/generate_results_gls_glsar.R
    data = longley.load_pandas()
    exog = add_constant(data.exog[["GNP", "POP"]])
    variance = data.exog["GNP"].to_numpy() / 1000
    corr = 0.6 ** toeplitz(np.arange(16))
    sigma = {
        "ar1": corr,
        "1d": variance,
        "ar1_het": corr * np.sqrt(np.outer(variance, variance)),
    }[sigma_kind]
    model = GLS(data.endog, exog, sigma=sigma)
    res = model.fit()
    assert_allclose(res.params, params, rtol=1e-9)
    assert_allclose(res.bse, bse, rtol=1e-9)
    assert_allclose(res.llf, llf, rtol=1e-12)
    assert_allclose(model.loglike(res.params), llf, rtol=1e-12)
    # nlme counts the scale as a parameter, statsmodels does not
    assert_allclose(res.aic + 2, aic, rtol=1e-12)
    assert_allclose(res.bic + np.log(16), bic, rtol=1e-12)


def _gls_missing_data(sigma_kind, seed):
    rng = np.random.default_rng(seed)
    nobs = 30
    exog = add_constant(rng.standard_normal(nobs))
    variances = rng.uniform(0.5, 2.0, nobs)
    if sigma_kind == "ar1":
        sd = np.sqrt(variances)
        sigma = 0.7 ** toeplitz(np.arange(nobs)) * np.outer(sd, sd)
    elif sigma_kind == "diag":
        sigma = np.diag(variances)
    elif sigma_kind == "1d":
        sigma = variances
    else:
        sigma = 2.0
    cov = sigma if np.ndim(sigma) == 2 else np.diag(np.broadcast_to(sigma, nobs))
    endog = exog @ [1.0, 0.5] + np.linalg.cholesky(cov) @ rng.standard_normal(nobs)
    endog[[4, 11, 20]] = np.nan
    return endog, exog, sigma, cov


def _gls_closed_form(endog, exog, cov):
    # GLS estimate, standard errors and log-likelihood of the complete rows
    keep = ~np.isnan(endog)
    endog, exog = endog[keep], exog[keep]
    cov = cov[np.ix_(keep, keep)]
    cov_inv = np.linalg.inv(cov)
    xtx_inv = np.linalg.inv(exog.T @ cov_inv @ exog)
    params = xtx_inv @ exog.T @ cov_inv @ endog
    resid = endog - exog @ params
    ssr = resid @ cov_inv @ resid
    nobs, k_vars = exog.shape
    bse = np.sqrt(np.diag(xtx_inv) * ssr / (nobs - k_vars))
    llf = (
        -nobs / 2 * np.log(2 * np.pi * ssr / nobs)
        - nobs / 2
        - np.linalg.slogdet(cov)[1] / 2
    )
    return params, bse, llf


@pytest.mark.parametrize("sigma_kind", ["ar1", "diag", "1d"])
def test_gls_sigma_missing_drop(sigma_kind):
    # With missing="drop" GLS is estimated on the complete rows with the
    # rows and columns of sigma that remain. For a correlated sigma the
    # whitening matrix was the remaining block of the inverse Cholesky
    # factor of the full sigma, which is wrong.
    endog, exog, sigma, cov = _gls_missing_data(sigma_kind, 20261128)
    res = GLS(endog, exog, sigma=sigma, missing="drop").fit()
    params, bse, llf = _gls_closed_form(endog, exog, cov)
    assert res.nobs == 27
    assert_allclose(res.params, params, rtol=1e-10)
    assert_allclose(res.bse, bse, rtol=1e-10)
    assert_allclose(res.llf, llf, rtol=1e-10)


@pytest.mark.parametrize("sigma_kind", ["ar1", "diag", "1d", "scalar"])
def test_gls_formula_sigma_missing(sigma_kind):
    # The formula interface drops the rows with missing values before the
    # model is created, and sigma refers to all rows of the data. This
    # raised a ValueError (for a 2-d sigma in the missing value handling of
    # statsmodels.base.data).
    endog, exog, sigma, cov = _gls_missing_data(sigma_kind, 20261129)
    data = pd.DataFrame({"y": endog, "x": exog[:, 1]})
    res = GLS.from_formula("y ~ x", data, sigma=sigma).fit()
    params, bse, llf = _gls_closed_form(endog, exog, cov)
    assert res.nobs == 27
    assert_allclose(res.params, params, rtol=1e-10)
    assert_allclose(res.bse, bse, rtol=1e-10)
    assert_allclose(res.llf, llf, rtol=1e-10)


@pytest.mark.parametrize(
    "sigma_kind, nan_diag_only",
    [("ar1", False), ("ar1", True), ("diag", False), ("1d", False)],
)
@pytest.mark.parametrize("formula", [False, True])
@pytest.mark.parametrize("use_pandas", [False, True])
def test_gls_sigma_nan_missing_drop(sigma_kind, nan_diag_only, formula, use_pandas):
    # nan in sigma drops the observation with missing="drop": nan in a 1-d
    # sigma, or the row and column of the observation in a 2-d sigma (a 2-d
    # sigma with nan raised MissingDataError). Rows 4, 11 and 20 have nan in
    # endog, rows 7 and 15 in sigma.
    endog, exog, sigma, cov = _gls_missing_data(sigma_kind, 20261130)
    sigma = np.array(sigma, dtype=float)
    for i in (7, 15):
        if nan_diag_only:
            sigma[i, i] = np.nan
        elif sigma.ndim == 2:
            sigma[i, :] = sigma[:, i] = np.nan
        else:
            sigma[i] = np.nan
    if use_pandas:
        sigma = pd.DataFrame(sigma) if sigma.ndim == 2 else pd.Series(sigma)
    if formula:
        data = pd.DataFrame({"y": endog, "x": exog[:, 1]})
        model = GLS.from_formula("y ~ x", data, sigma=sigma, missing="drop")
    else:
        model = GLS(endog, exog, sigma=sigma, missing="drop")
    res = model.fit()
    keep = np.ones(30, dtype=bool)
    keep[[7, 15]] = False
    params, bse, llf = _gls_closed_form(
        endog[keep], exog[keep], cov[np.ix_(keep, keep)]
    )
    assert res.nobs == 25
    assert_allclose(res.params, params, rtol=1e-10)
    assert_allclose(res.bse, bse, rtol=1e-10)
    assert_allclose(res.llf, llf, rtol=1e-10)
    if sigma_kind != "1d":
        assert model.sigma.shape == (25, 25)
        assert np.isfinite(model.sigma).all()


def test_gls_sigma_2d_offdiagonal_nan_raises():
    # only an observation with a nan variance can be dropped
    endog, exog, sigma, _ = _gls_missing_data("ar1", 20261131)
    sigma[2, 5] = sigma[5, 2] = np.nan
    with pytest.raises(MissingDataError, match="sigma contains nan in the rows"):
        GLS(endog, exog, sigma=sigma, missing="drop")
    with pytest.raises(MissingDataError, match="sigma contains inf or nans"):
        GLS(endog, exog, sigma=sigma, missing="raise")


class TestGLS_alt_sigma(CheckRegressionResults):
    """
    Test that GLS with no argument is equivalent to OLS.
    """

    @classmethod
    def setup_class(cls):
        data = longley.load()
        endog = np.asarray(data.endog)
        exog = np.asarray(data.exog)
        exog = add_constant(exog, prepend=False)
        ols_res = OLS(endog, exog).fit()
        gls_res = GLS(endog, exog).fit()
        gls_res_scalar = GLS(endog, exog, sigma=1)
        cls.endog = endog
        cls.exog = exog
        cls.res1 = gls_res
        cls.res2 = ols_res
        cls.res3 = gls_res_scalar

    #        self.res2.conf_int = self.res2.conf_int()

    def test_wrong_size_sigma_1d(self):
        n = len(self.endog)
        with pytest.raises(ValueError):
            GLS(self.endog, self.exog, sigma=np.ones(n - 1))

    def test_wrong_size_sigma_2d(self):
        n = len(self.endog)
        with pytest.raises(ValueError):
            GLS(
                self.endog,
                self.exog,
                sigma=np.ones((n - 1, n - 1)),
            )

    def test_singular_sigma(self):
        # A sigma that is singular only up to rounding error does not raise
        n = len(self.endog)
        with pytest.raises(np.linalg.LinAlgError):
            GLS(self.endog, self.exog, sigma=np.ones((n, n)))


class TestLM:
    @classmethod
    def setup_class(cls):
        # TODO: Test HAC method
        rs = np.random.RandomState(1234)
        x = rs.randn(100, 3)
        b = np.ones((3, 1))
        e = rs.randn(100, 1)
        y = np.dot(x, b) + e
        # Cases?
        # Homoskedastic
        # HC0
        cls.res1_full = OLS(y, x).fit()
        cls.res1_restricted = OLS(y, x[:, 0]).fit()

        cls.res2_full = cls.res1_full.get_robustcov_results("HC0")
        cls.res2_restricted = cls.res1_restricted.get_robustcov_results("HC0")

        cls.x = x
        cls.Y = y

    @pytest.mark.parametrize("scale", [1.0, 1e-3])
    def test_LM_nested_check_scale_free_longley(self, scale):
        # GH-1787: the nesting check had an absolute tolerance, so Longley
        # (values up to 1e5) was reported as not nested
        data = longley.load()
        exog = add_constant(np.asarray(data.exog)) * scale
        endog = np.asarray(data.endog) * scale
        res_full = OLS(endog, exog).fit()
        res_restr = OLS(endog, exog[:, :3]).fit()
        lm, pval, df_diff = res_full.compare_lm_test(res_restr)
        # nonrobust LM = n times the uncentered R2 of the restricted residuals
        # regressed on the full regressors
        e = res_restr.resid
        fitted = exog @ np.linalg.lstsq(exog, e, rcond=None)[0]
        expected = len(e) * (fitted @ fitted) / (e @ e)
        assert_allclose(lm, expected, rtol=1e-6)
        assert df_diff == 4
        assert_allclose(pval, chi2.sf(lm, 4), rtol=1e-10)

    @pytest.mark.parametrize("sign", [1.0, -1.0])
    def test_LM_nonnested_small_scale(self, sign):
        # non-nested models with small values passed the absolute check
        rng = np.random.default_rng(4321)
        # the sign changes the sign of the inner product with the residuals
        z = sign * rng.standard_normal(100)
        y = self.Y[:, 0] * 1e-6
        res_full = OLS(y, self.x * 1e-6).fit()
        res_other = OLS(y, np.column_stack([self.x[:, 0], z]) * 1e-6).fit()
        with pytest.raises(ValueError, match="not nested"):
            res_full.compare_lm_test(res_other)

    def test_LM_homoskedastic(self):
        resid = self.res1_restricted.wresid
        n = resid.shape[0]
        x = self.x
        S = np.dot(resid, resid) / n * np.dot(x.T, x) / n
        Sinv = np.linalg.inv(S)
        s = np.mean(x * resid[:, None], 0)
        LMstat = n * np.dot(np.dot(s, Sinv), s.T)
        LMstat_OLS = self.res1_full.compare_lm_test(self.res1_restricted)
        LMstat2 = LMstat_OLS[0]
        assert_almost_equal(LMstat, LMstat2, DECIMAL_7)

    def test_LM_heteroskedastic_nodemean(self):
        resid = self.res1_restricted.wresid
        n = resid.shape[0]
        x = self.x
        scores = x * resid[:, None]
        S = np.dot(scores.T, scores) / n
        Sinv = np.linalg.inv(S)
        s = np.mean(scores, 0)
        LMstat = n * np.dot(np.dot(s, Sinv), s.T)
        LMstat_OLS = self.res2_full.compare_lm_test(self.res2_restricted, demean=False)
        LMstat2 = LMstat_OLS[0]
        assert_almost_equal(LMstat, LMstat2, DECIMAL_7)

    def test_LM_heteroskedastic_demean(self):
        resid = self.res1_restricted.wresid
        n = resid.shape[0]
        x = self.x
        scores = x * resid[:, None]
        scores_demean = scores - scores.mean(0)
        S = np.dot(scores_demean.T, scores_demean) / n
        Sinv = np.linalg.inv(S)
        s = np.mean(scores, 0)
        LMstat = n * np.dot(np.dot(s, Sinv), s.T)
        LMstat_OLS = self.res2_full.compare_lm_test(self.res2_restricted)
        LMstat2 = LMstat_OLS[0]
        assert_almost_equal(LMstat, LMstat2, DECIMAL_7)

    def test_LM_heteroskedastic_LRversion(self):
        resid = self.res1_restricted.wresid
        resid_full = self.res1_full.wresid
        n = resid.shape[0]
        x = self.x
        scores = x * resid[:, None]
        s = np.mean(scores, 0)
        scores = x * resid_full[:, None]
        S = np.dot(scores.T, scores) / n
        Sinv = np.linalg.inv(S)
        LMstat = n * np.dot(np.dot(s, Sinv), s.T)
        LMstat_OLS = self.res2_full.compare_lm_test(self.res2_restricted, use_lr=True)
        LMstat2 = LMstat_OLS[0]
        assert_almost_equal(LMstat, LMstat2, DECIMAL_7)

    @pytest.mark.parametrize("pandas_full", [True, False])
    @pytest.mark.parametrize("use_lr", [False, True])
    def test_LM_pandas(self, pandas_full, use_lr):
        # a restricted model fit with pandas data used to raise because its
        # wresid is a Series
        y = pd.Series(self.Y[:, 0], name="y")
        x = pd.DataFrame(self.x, columns=["a", "b", "c"])
        res_restr = OLS(y, x[["a"]]).fit(cov_type="HC0")
        res_full = OLS(y, x) if pandas_full else OLS(self.Y, self.x)
        res_full = res_full.fit(cov_type="HC0")
        lm = res_full.compare_lm_test(res_restr, use_lr=use_lr)
        expected = self.res2_full.compare_lm_test(self.res2_restricted, use_lr=use_lr)
        assert_allclose(lm, expected, rtol=1e-10)
        if use_lr:
            lr = res_full.compare_lr_test(res_restr, large_sample=True)
            assert_allclose(lr, expected, rtol=1e-10)

    def test_LM_cluster_nodemean(self):
        # GH-10284, LM = (sum_i s_i)' (sum_g S_g S_g')^-1 (sum_i s_i)
        resid = self.res1_restricted.wresid
        groups = np.repeat(np.arange(20), 5)
        scores = self.x * resid[:, None]
        group_sums = np.array([scores[groups == g].sum(0) for g in range(20)])
        total = scores.sum(0)
        LMstat = total @ np.linalg.solve(group_sums.T @ group_sums, total)
        res_full = self.res1_full.get_robustcov_results("cluster", groups=groups)
        LMstat_OLS = res_full.compare_lm_test(self.res1_restricted, demean=False)
        assert_almost_equal(LMstat, LMstat_OLS[0], DECIMAL_7)

    @pytest.mark.parametrize("demean", [True, False])
    @pytest.mark.parametrize("form", ["array", "list", "frame"])
    def test_LM_cluster_two_way(self, demean, form):
        # two-way clustering raised "object too deep for desired array".
        # S = S_1 + S_2 - S_12 from the group sums of the scores (Cameron,
        # Gelbach and Miller, 2011), written out
        resid = self.res1_restricted.wresid
        n = resid.shape[0]
        # 10 groups of 10 crossed with 5 groups: the intersections are pairs
        g1 = np.repeat(np.arange(10), 10)
        g2 = np.tile(np.repeat(np.arange(5), 2), 10)
        g12 = 5 * g1 + g2
        scores = self.x * resid[:, None]
        s = scores.mean(0)
        sc = scores - s if demean else scores

        def s_one_way(groups):
            sums = np.array([sc[groups == g].sum(0) for g in np.unique(groups)])
            return sums.T @ sums

        S = s_one_way(g1) + s_one_way(g2) - s_one_way(g12)
        LMstat = n * s @ np.linalg.solve(S / n, s)
        groups = {
            "array": np.column_stack([g1, g2]),
            "list": [g1, g2],
            "frame": pd.DataFrame({"g1": g1, "g2": g2}),
        }[form]
        res_full = self.res1_full.get_robustcov_results("cluster", groups=groups)
        # S has a negative eigenvalue here; fix_psd=False keeps S as it is
        LMstat_OLS = res_full.compare_lm_test(
            self.res1_restricted, demean=demean, fix_psd=False
        )
        assert_allclose(LMstat_OLS[0], LMstat, rtol=1e-10)
        assert_allclose(LMstat_OLS[1], chi2.sf(LMstat, 2), rtol=1e-10)
        assert LMstat_OLS[2] == 2

    @pytest.mark.parametrize("kernel", ["bartlett", "uniform"])
    def test_LM_hac_kernel(self, kernel):
        # the LM test used the Bartlett kernel whatever the kernel of the
        # HAC results was
        nlags = 3
        resid = self.res1_restricted.wresid
        scores = self.x * resid[:, None]
        n = scores.shape[0]
        s = scores.mean(0)
        sc = scores - s
        if kernel == "bartlett":
            weights = 1 - np.arange(nlags + 1) / (nlags + 1)
        else:
            weights = np.ones(nlags + 1)
        S = sc.T @ sc
        for j in range(1, nlags + 1):
            gamma = sc[j:].T @ sc[:-j]
            S += weights[j] * (gamma + gamma.T)
        LMstat = n * s @ np.linalg.solve(S / n, s)
        res_full = self.res1_full.get_robustcov_results(
            "HAC", maxlags=nlags, kernel=kernel
        )
        LMstat_OLS = res_full.compare_lm_test(self.res1_restricted)
        assert_allclose(LMstat_OLS[0], LMstat, rtol=1e-10)
        assert_allclose(LMstat_OLS[1], chi2.sf(LMstat, 2), rtol=1e-10)

    def test_LM_nonnested(self):
        with pytest.raises(ValueError):
            self.res2_restricted.compare_lm_test(self.res2_full)


@pytest.fixture(scope="module")
def nested_ols():
    rng = np.random.default_rng(20261129)
    nobs = 80
    x = add_constant(rng.standard_normal((nobs, 2)))
    y = x @ [1.0, 0.5, 0.3] + rng.standard_normal(nobs)
    return OLS(y, x).fit(), OLS(y, x[:, :2]).fit()


def _hac_bartlett(scores, nlags):
    # Newey-West long-run covariance, Bartlett weights 1 - j / (nlags + 1)
    s_mat = scores.T @ scores
    for j in range(1, nlags + 1):
        gamma = scores[j:].T @ scores[:-j]
        s_mat += (1 - j / (nlags + 1)) * (gamma + gamma.T)
    return s_mat / scores.shape[0]


def test_compare_lm_test_hac(nested_ols):
    full, restr = nested_ols
    nlags = 3
    full_hac = full.get_robustcov_results("HAC", maxlags=nlags)
    scores = full.model.wexog * restr.wresid[:, None]
    nobs = scores.shape[0]
    s = scores.mean(0)
    # demean=True (the default) centers the scores before the HAC sum
    expected = nobs * s @ np.linalg.solve(_hac_bartlett(scores - s, nlags), s)
    lm, pval, df_diff = full_hac.compare_lm_test(restr)
    assert_allclose(lm, expected, rtol=1e-10)
    assert_allclose(pval, chi2.sf(expected, 1), rtol=1e-10)
    assert df_diff == 1


def _two_way_cluster_ols(k_exog, scale=1.0):
    # 8 x 5 crossed clusters. The two-way cluster covariance S(g) + S(t) -
    # S(g and t) of the demeaned scores of the restricted model, and that of
    # the scores of the full model (use_lr), have negative eigenvalues, one
    # for k_exog=3 and two for k_exog=5, and the statistic with this S is
    # negative. For k_exog=3, S of the scores not demeaned is positive
    # definite. scale changes the units of the first regressor.
    nobs = 40
    groups = np.column_stack([np.repeat(np.arange(8), 5), np.arange(nobs) % 5])
    if k_exog == 3:
        rng = np.random.default_rng(0)
        x = np.column_stack(
            [rng.integers(0, 10, (nobs, 2)).astype(float), np.ones(nobs)]
        )
        y = rng.integers(0, 10, nobs).astype(float)
        cols = [2, 0]
    else:
        rng = np.random.default_rng(3)
        x = np.column_stack([rng.standard_normal((nobs, 4)), np.ones(nobs)])
        y = x[:, :2] @ [0.5, -0.5] + rng.standard_normal(nobs)
        cols = [4, 0, 1]
    x[:, 0] *= scale
    full = OLS(y, x).fit(cov_type="cluster", cov_kwds={"groups": groups})
    restricted = OLS(y, x[:, cols]).fit()
    return full, restricted, groups


def _cluster_score_cov(full, restricted, groups, demean, use_lr=False):
    # mean score of the restricted model, and cluster covariance of the
    # scores (those of the full model with use_lr) from their group sums,
    # written out; two-way: S(g) + S(t) - S(g and t) (Cameron, Gelbach and
    # Miller, 2011), and the diagonal of S(g) + S(t) + S(g and t)
    s = (full.model.wexog * restricted.wresid[:, None]).mean(0)
    resid = full.wresid if use_lr else restricted.wresid
    scores = full.model.wexog * resid[:, None]
    if demean:
        scores = scores - scores.mean(0)

    def one_way(codes):
        sums = np.array([scores[codes == c].sum(0) for c in np.unique(codes)])
        return sums.T @ sums

    if groups.ndim == 1:
        return s, one_way(groups), None
    both = groups[:, 0] * (groups[:, 1].max() + 1) + groups[:, 1]
    parts = [one_way(groups[:, 0]), one_way(groups[:, 1]), one_way(both)]
    s_mat = parts[0] + parts[1] - parts[2]
    return s, s_mat, np.diag(parts[0] + parts[1] + parts[2])


def _lm_positive_part(s, s_mat, diag, nobs):
    # n^2 t' R_+^+ t, with R = S / sqrt(d d') and t = s / sqrt(d) scaled by
    # the diagonal d of S(g) + S(t) + S(g and t), and R_+ the positive part
    # of R, from the SVD R = U diag(sv) V': the singular vectors u_j and v_j
    # of a positive eigenvalue are equal, those of a negative one have
    # opposite signs
    scale = np.sqrt(diag)
    u, sv, vt = np.linalg.svd(s_mat / np.outer(scale, scale))
    positive = np.sum(u * vt.T, axis=0) > 0
    return nobs**2 * np.sum((vt[positive] @ (s / scale)) ** 2 / sv[positive])


@pytest.mark.thread_unsafe(reason="Checks warnings")
@pytest.mark.parametrize("fix_psd", ["default", True, False])
@pytest.mark.parametrize("use_lr", [False, True], ids=["lm", "lr"])
@pytest.mark.parametrize("k_exog", [3, 5])
def test_compare_lm_test_two_way_not_psd(k_exog, use_lr, fix_psd):
    # S has negative eigenvalues. By default and with fix_psd=True the
    # negative eigenvalues of S scaled to R = S / sqrt(d d') are set to zero
    # (Cameron, Gelbach and Miller, 2011) and the pseudo-inverse is used, so
    # the statistic is that of the scaled mean score projected on the space
    # of the positive eigenvalues of R; fix_psd=False uses S as it is.
    # compare_lr_test(large_sample=True) is compare_lm_test(use_lr=True).
    full, restricted, groups = _two_way_cluster_ols(k_exog)
    s, s_mat, diag = _cluster_score_cov(
        full, restricted, groups, demean=not use_lr, use_lr=use_lr
    )
    eigval = np.linalg.eigvalsh(s_mat)
    assert eigval.min() < -1e-6 * eigval.max()
    nobs = full.nobs
    as_is = nobs * s @ np.linalg.solve(s_mat / nobs, s)
    assert as_is < 0
    if fix_psd is False:
        expected = as_is
    else:
        expected = _lm_positive_part(s, s_mat, diag, nobs)
    kwargs = {} if fix_psd == "default" else {"fix_psd": fix_psd}
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        if use_lr:
            res = full.compare_lr_test(restricted, large_sample=True, **kwargs)
        else:
            res = full.compare_lm_test(restricted, **kwargs)
    df_diff = k_exog - restricted.model.exog.shape[1]
    assert_allclose(res[0], expected, rtol=1e-10)
    assert_allclose(res[1], chi2.sf(expected, df_diff), rtol=1e-10)
    assert res[2] == df_diff


@pytest.mark.parametrize("fix_psd", [True, False])
@pytest.mark.parametrize("demean", [True, False])
def test_compare_lm_test_two_way_units(demean, fix_psd):
    # The first regressor in units 1e6 times larger gives the same statistic,
    # whether S is not positive semi-definite (demeaned scores) or positive
    # definite. The smallest eigenvalue of S is then 3e-16 times the
    # largest, at the level of rounding error, but that of the scaled S is
    # not, so a positive definite S is used as it is.
    # rtol: S is computed in other units and inverted with cond(S) = 3e15
    full, restricted, _ = _two_way_cluster_ols(3)
    expected = full.compare_lm_test(restricted, demean=demean, fix_psd=fix_psd)
    full, restricted, _ = _two_way_cluster_ols(3, scale=1e6)
    res = full.compare_lm_test(restricted, demean=demean, fix_psd=fix_psd)
    assert_allclose(res, expected, rtol=1e-8)
    assert (res[0] >= 0) == (fix_psd or not demean)


def test_compare_lm_test_two_way_collinear_pd():
    # A firm-by-year panel with year and year**2. The smallest eigenvalue of
    # S is at the level of rounding error of the largest, but S scaled by
    # the diagonal of S(g) + S(t) + S(g and t) is positive definite with a
    # smallest eigenvalue well above its rounding error, so fix_psd=True
    # uses S as it is.
    rng = np.random.default_rng(2)
    nobs = 20 * 31
    year = np.tile(np.arange(1990, 2021), 20).astype(float)
    x = np.column_stack([np.ones(nobs), year, year**2, rng.standard_normal(nobs)])
    y = rng.standard_normal(nobs)
    groups = np.column_stack([np.repeat(np.arange(20), 31), np.arange(nobs) % 31])
    full = OLS(y, x).fit(cov_type="cluster", cov_kwds={"groups": groups})
    restricted = OLS(y, x[:, :3]).fit()
    _, s_mat, diag = _cluster_score_cov(full, restricted, groups, demean=True)
    eigval = np.linalg.eigvalsh(s_mat)
    assert abs(eigval[0]) < 1e-13 * eigval[-1]
    scale = np.sqrt(diag)
    eigval = np.linalg.eigvalsh(s_mat / np.outer(scale, scale))
    assert 1e-13 < eigval[0] < 1e-10
    res = full.compare_lm_test(restricted)
    assert_equal(res, full.compare_lm_test(restricted, fix_psd=False))


@pytest.mark.thread_unsafe(reason="Checks warnings")
@pytest.mark.parametrize("use_lr", [False, True], ids=["lm", "lr"])
def test_compare_lm_test_two_way_singular(use_lr):
    # The clusters of the second grouping are nested in the three of the
    # first, so that S(g) + S(t) - S(g and t) = S(g), positive semi-definite
    # with rank 2 < 6 regressors, since the scores add to zero. The
    # eigenvalues of the scaled S that are zero up to rounding are set to
    # zero, and the statistic is n^2 t' R^+ t, with R = S(g) / sqrt(d d')
    # and t = s / sqrt(d), d the diagonal of S(g) + 2 S(t), here from the
    # SVD of the scaled group sums. It was inf, a huge number or a
    # LinAlgError.
    rng = np.random.default_rng(3)
    nobs = 60
    x = np.column_stack([rng.standard_normal((nobs, 5)), np.ones(nobs)])
    y = x[:, :2] @ [0.5, -0.3] + rng.standard_normal(nobs)
    groups = np.column_stack([np.repeat(np.arange(3), 20), np.repeat(np.arange(12), 5)])
    full = OLS(y, x).fit(cov_type="cluster", cov_kwds={"groups": groups})
    restricted = OLS(y, x[:, [5, 0, 1]]).fit()
    s = x.T @ restricted.wresid / nobs
    scores = x * (full.wresid if use_lr else restricted.wresid)[:, None]
    if not use_lr:
        scores = scores - s
    sums_g = np.array([scores[groups[:, 0] == c].sum(0) for c in range(3)])
    sums_t = np.array([scores[groups[:, 1] == c].sum(0) for c in range(12)])
    scale = np.sqrt((sums_g**2).sum(0) + 2 * (sums_t**2).sum(0))
    _, sv, vt = np.linalg.svd(sums_g / scale, full_matrices=False)
    assert sv[2] < 1e-12 * sv[0]
    expected = nobs**2 * np.sum((vt[:2] @ (s / scale)) ** 2 / sv[:2] ** 2)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        if use_lr:
            res = full.compare_lr_test(restricted, large_sample=True)
        else:
            res = full.compare_lm_test(restricted)
    assert_allclose(res[0], expected, rtol=1e-10)
    assert_allclose(res[1], chi2.sf(expected, 3), rtol=1e-10)
    assert res[2] == 3


@pytest.mark.thread_unsafe(reason="Checks warnings")
@pytest.mark.parametrize("fix_psd", [False, True])
@pytest.mark.parametrize("two_way", [True, False])
def test_compare_lm_test_cluster_psd_fix_psd(fix_psd, two_way):
    # fix_psd changes nothing when the two-way covariance is positive
    # definite (scores not demeaned) and with one-way clustering
    full, restricted, groups = _two_way_cluster_ols(3)
    demean = not two_way
    if not two_way:
        groups = groups[:, 0]
        full = full.model.fit(cov_type="cluster", cov_kwds={"groups": groups})
    s, s_mat, _ = _cluster_score_cov(full, restricted, groups, demean=demean)
    assert np.linalg.eigvalsh(s_mat).min() > 0
    nobs = full.nobs
    expected = nobs * s @ np.linalg.solve(s_mat / nobs, s)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        default = full.compare_lm_test(restricted, demean=demean)
        lm = full.compare_lm_test(restricted, demean=demean, fix_psd=fix_psd)
    assert_allclose(default[0], expected, rtol=1e-10)
    assert_allclose(default[1], chi2.sf(expected, 1), rtol=1e-10)
    assert_equal(lm, default)


@pytest.mark.thread_unsafe(reason="Issues and checks warnings")
@pytest.mark.parametrize("fix_psd", [False, True])
def test_compare_lr_test_small_sample_ignores_fix_psd(fix_psd):
    # the exact LR test does not use the covariance of the scores
    full, restricted, _ = _two_way_cluster_ols(3)
    with pytest.warns(InvalidTestWarning, match="robust covariance"):
        expected = full.compare_lr_test(restricted)
    with pytest.warns(InvalidTestWarning, match="robust covariance") as record:
        lr = full.compare_lr_test(restricted, fix_psd=fix_psd)
    assert all(issubclass(w.category, InvalidTestWarning) for w in record)
    assert_equal(tuple(lr), tuple(expected))


@pytest.mark.parametrize("labels", ["year", "both", "object_array"])
@pytest.mark.parametrize("use_lr", [False, True], ids=["lm", "lr"])
def test_compare_lm_test_two_way_object_labels(labels, use_lr):
    # Groups with strings raised a TypeError in combine_indices, "Cannot
    # change data-type for array of references". The integer codes of the
    # labels, in sorted order, give the same statistic.
    full, restricted, groups = _two_way_cluster_ols(3)
    firms = np.array([f"f{i}" for i in range(8)])[groups[:, 0]]
    years = np.array(list("vwxyz"))[groups[:, 1]]
    frame = pd.DataFrame({"firm": groups[:, 0], "year": years})
    if labels == "both":
        frame["firm"] = firms
    elif labels == "object_array":
        frame = frame.to_numpy()
        assert frame.dtype == object
    full_labels = full.model.fit(cov_type="cluster", cov_kwds={"groups": frame})
    if use_lr:
        expected = full.compare_lr_test(restricted, large_sample=True)
        res = full_labels.compare_lr_test(restricted, large_sample=True)
    else:
        expected = full.compare_lm_test(restricted)
        res = full_labels.compare_lm_test(restricted)
    assert_equal(tuple(res), tuple(expected))
    assert_equal(full_labels.cov_params(), full.cov_params())


@pytest.mark.parametrize("fix_psd", ["junk", 1, None])
@pytest.mark.parametrize("method", ["lm", "lr-large-sample", "lr"])
def test_compare_lm_lr_test_fix_psd_not_bool(method, fix_psd):
    full, restricted, _ = _two_way_cluster_ols(3)
    with pytest.raises(TypeError, match="fix_psd must be a bool"):
        if method == "lm":
            full.compare_lm_test(restricted, fix_psd=fix_psd)
        else:
            large_sample = method == "lr-large-sample"
            full.compare_lr_test(restricted, large_sample=large_sample, fix_psd=fix_psd)


@pytest.mark.parametrize(
    "cov_type, cov_kwds",
    [
        ("fixed scale", {"scale": 2.0}),
        ("hac-panel", {"groups": np.repeat(np.arange(8), 10), "maxlags": 1}),
    ],
)
def test_compare_lm_test_unsupported_cov_type(nested_ols, cov_type, cov_kwds):
    full, restr = nested_ols
    full_robust = full.get_robustcov_results(cov_type, **cov_kwds)
    with pytest.raises(ValueError, match="Only nonrobust, HC, HAC and cluster"):
        full_robust.compare_lm_test(restr)


def test_compare_lm_test_different_nobs_not_nested(nested_ols):
    full, restr = nested_ols
    shorter = OLS(restr.model.endog[:-1], restr.model.exog[:-1]).fit()
    with pytest.raises(ValueError, match="not nested"):
        full.compare_lm_test(shorter)


@pytest.mark.parametrize("case", ["different outcome", "different sample", "blocks"])
def test_compare_non_nested_models(case):
    # Three treatments in two blocks. The block means happen to agree, so
    # the block indicator is orthogonal to the full residuals but is not a
    # linear combination of the treatment indicators.
    treatment = np.tile(np.eye(3), (2, 1))
    y = np.array([4.0, 8.0, 9.0, 6.0, 7.0, 8.0])
    full = OLS(y, treatment).fit()
    if case == "different outcome":
        restricted = OLS(np.log(y), np.ones(len(y))).fit()
    elif case == "different sample":
        restricted = OLS(y[:-1], np.ones(len(y) - 1)).fit()
    else:
        restricted = OLS(y, add_constant(np.repeat([0.0, 1.0], 3))).fit()

    for compare in (full.compare_f_test, full.compare_lr_test):
        with pytest.warns(InvalidTestWarning, match="not nested"):
            _, _, df_diff = compare(restricted)
        assert df_diff == restricted.df_resid - full.df_resid
    with pytest.raises(ValueError, match="not nested"):
        full.compare_lm_test(restricted)
    with pytest.raises(ValueError, match="not nested"):
        full.compare_lr_test(restricted, large_sample=True)


@pytest.mark.parametrize("method", ["pinv", "qr"])
@pytest.mark.parametrize("scale", [1.0, 1e-6])
def test_compare_nesting_matches_ols_rank(nested_ols, method, scale):
    # The small independent component is below 1e-8 but well above the
    # OLS rank cutoff. Changing units must not hide that extra direction.
    y = nested_ols[0].model.endog
    x = nested_ols[0].model.exog
    design = x[:, :2]
    z = scale * (x[:, 1] + 1e-10 * x[:, 2])
    full = OLS(y, design).fit(method=method)
    restricted = OLS(y, z).fit(method=method)

    # OLS on the combined design finds the extra direction, and the nesting
    # check decides the rank of the combined design by the same rule.
    combined = np.column_stack(
        (design / np.linalg.norm(design), z / np.linalg.norm(z))
    )
    augmented = OLS(y, combined).fit(method=method)
    assert augmented.model.rank == full.model.rank + 1

    with pytest.warns(InvalidTestWarning, match="not nested"):
        full.compare_f_test(restricted)
    with pytest.raises(ValueError, match="not nested"):
        full.compare_lm_test(restricted)


def test_compare_nested_zero_rank(nested_ols):
    full = nested_ols[0]
    y = full.model.endog
    with pytest.warns(SingularMatrixWarning, match="rank-deficient"):
        restricted = OLS(y, np.zeros_like(y)).fit()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _, _, df_diff = full.compare_f_test(restricted)
    assert df_diff == full.model.rank


@pytest.mark.parametrize("model_class", [OLS, WLS])
def test_compare_nested_linear_combination(nested_ols, model_class):
    y = nested_ols[0].model.endog
    x = nested_ols[0].model.exog
    kwds = {"weights": np.linspace(1, 2, len(y))} if model_class is WLS else {}
    full = model_class(y, x, **kwds).fit()
    # The restriction beta1 = beta2 yields a sum, not a column subset.
    small = add_constant(1e-6 * (x[:, 1] + x[:, 2]))
    restricted = model_class(y, small, **kwds).fit()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        fval, _, _ = full.compare_f_test(restricted)
        lr, _, _ = full.compare_lr_test(restricted)
        lm, _, _ = full.compare_lm_test(restricted)
    expected = float(full.f_test([0, 1, -1]).fvalue)
    assert_allclose(fval, expected, rtol=1e-10)
    assert_allclose(lr, len(y) * np.log1p(expected / full.df_resid), rtol=1e-10)
    assert_allclose(lm, len(y) * expected / (expected + full.df_resid), rtol=1e-10)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_compare_nested_redundant_column(nested_ols, dtype):
    y = nested_ols[0].model.endog
    x = nested_ols[0].model.exog.astype(dtype)
    full = OLS(y, x).fit()
    with pytest.warns(SingularMatrixWarning, match="rank-deficient"):
        restricted = OLS(y, x[:, [0, 1, 1]]).fit()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _, _, df_diff = full.compare_f_test(restricted)
    assert df_diff == 1


def test_compare_summary_only(nested_ols):
    full, restricted = nested_ols
    summary = SimpleNamespace(
        ssr=restricted.ssr, llf=restricted.llf, df_resid=restricted.df_resid
    )
    stripped = OLS(restricted.model.endog, restricted.model.exog).fit()
    _ = stripped.ssr, stripped.llf
    stripped.remove_data()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for compare in (full.compare_f_test, full.compare_lr_test):
            assert_allclose(compare(summary), compare(restricted), rtol=1e-12)
            assert_allclose(compare(stripped), compare(restricted), rtol=1e-12)


@pytest.mark.parametrize("k_restr", [2, 1])
def test_compare_f_test_closed_form(nested_ols, k_restr):
    from scipy.stats import f as f_dist

    full = nested_ols[0]
    restr = OLS(full.model.endog, full.model.exog[:, :k_restr]).fit()
    nobs, k_full = full.model.exog.shape
    q = k_full - k_restr
    ssr_full = np.sum(full.resid**2)
    ssr_restr = np.sum(restr.resid**2)
    expected = (ssr_restr - ssr_full) / q / (ssr_full / (nobs - k_full))
    with warnings.catch_warnings():
        # no InvalidTestWarning for two nonrobust results
        warnings.simplefilter("error")
        fval, pval, df_diff = full.compare_f_test(restr)
    assert_allclose(fval, expected, rtol=1e-10)
    assert_allclose(pval, f_dist.sf(expected, q, nobs - k_full), rtol=1e-10)
    assert df_diff == q
    # For OLS, LR = n log(ssr_restr / ssr_full), so F = (n - k) / q expm1(LR / n)
    lr = full.compare_lr_test(restr).statistic
    assert_allclose(fval, (nobs - k_full) / q * np.expm1(lr / nobs), rtol=1e-10)


class TestOLS_GLS_WLS_equivalence:
    @classmethod
    def setup_class(cls):
        data = longley.load()
        data.exog = add_constant(data.exog, prepend=False)
        y = data.endog
        x = data.exog
        n = y.shape[0]
        w = np.ones(n)
        cls.results = []
        cls.results.append(OLS(y, x).fit())
        cls.results.append(WLS(y, x, w).fit())
        # scaling weights does not change main results (except scale)
        cls.results.append(GLS(y, x, 100 * w).fit())
        cls.results.append(GLS(y, x, np.diag(0.1 * w)).fit())

    def test_ll(self):
        llf = np.array([r.llf for r in self.results])
        llf_1 = np.ones_like(llf) * self.results[0].llf
        assert_almost_equal(llf, llf_1, DECIMAL_7)

        ic = np.array([r.aic for r in self.results])
        ic_1 = np.ones_like(ic) * self.results[0].aic
        assert_almost_equal(ic, ic_1, DECIMAL_7)

        ic = np.array([r.bic for r in self.results])
        ic_1 = np.ones_like(ic) * self.results[0].bic
        assert_almost_equal(ic, ic_1, DECIMAL_7)

    def test_params(self):
        params = np.array([r.params for r in self.results])
        params_1 = np.array([self.results[0].params] * len(self.results))
        assert_allclose(params, params_1)

    def test_bse(self):
        bse = np.array([r.bse for r in self.results])
        bse_1 = np.array([self.results[0].bse] * len(self.results))
        assert_allclose(bse, bse_1)

    def test_rsquared(self):
        rsquared = np.array([r.rsquared for r in self.results])
        rsquared_1 = np.array([self.results[0].rsquared] * len(self.results))
        assert_almost_equal(rsquared, rsquared_1, DECIMAL_7)


class TestGLS_WLS_equivalence(TestOLS_GLS_WLS_equivalence):
    # reuse test methods

    @classmethod
    def setup_class(cls):
        data = longley.load()
        data.exog = add_constant(data.exog, prepend=False)
        y = data.endog
        x = data.exog
        n = y.shape[0]
        rs = np.random.RandomState(5)
        w = rs.uniform(0.5, 1, n)
        w_inv = 1.0 / w
        cls.results = []
        cls.results.append(WLS(y, x, w).fit())
        # scaling weights does not change main results (except scale)
        cls.results.append(WLS(y, x, 0.01 * w).fit())
        cls.results.append(GLS(y, x, 100 * w_inv).fit())
        cls.results.append(GLS(y, x, np.diag(0.1 * w_inv)).fit())


class TestNonFit:
    @classmethod
    def setup_class(cls):
        data = longley.load()
        data.exog = add_constant(data.exog, prepend=False)
        cls.endog = data.endog
        cls.exog = data.exog
        cls.ols_model = OLS(data.endog, data.exog)

    def test_df_resid(self):
        df_resid = self.endog.shape[0] - self.exog.shape[1]
        assert_equal(self.ols_model.df_resid, df_resid)


class TestWLS_CornerCases:
    @classmethod
    def setup_class(cls):
        cls.exog = np.ones((1,))
        cls.endog = np.ones((1,))
        weights = 1
        cls.wls_res = WLS(cls.endog, cls.exog, weights=weights).fit()

    def test_wrong_size_weights(self):
        weights = np.ones((10, 10))
        with pytest.raises(ValueError):
            WLS(self.endog, self.exog, weights=weights)

    def test_whiten_wrong_ndim(self):
        mod = WLS(self.endog, self.exog, weights=1)
        with pytest.raises(ValueError):
            mod.whiten(np.ones((2, 2, 2)))

    def test_rank_deficient_warning(self):
        x = np.array(
            [
                [1.0, 2.0],
                [2.0, 4.0],
                [3.0, 6.0],
            ]
        )
        y = np.array([1.0, 2.0, 3.0])

        with pytest.warns(SingularMatrixWarning, match="rank-deficient"):
            result = WLS(y, x).fit()

        assert_allclose(result.fittedvalues, y)


class TestWLSExogWeights(CheckRegressionResults):
    # Test WLS with Greene's credit card data
    # reg avgexp age income incomesq ownrent [aw=1/incomesq]
    @classmethod
    def setup_class(cls):
        from statsmodels.datasets.ccard import load

        from .results.results_regression import CCardWLS

        dta = load()
        endog = np.asarray(dta.endog)
        exog = np.asarray(dta.exog)
        exog = add_constant(exog, prepend=False)
        nobs = 72.0

        weights = 1 / exog[:, 2]
        # for comparison with stata analytic weights
        scaled_weights = (weights * nobs) / weights.sum()

        cls.res1 = WLS(endog, exog, weights=scaled_weights).fit()
        cls.res2 = CCardWLS()
        cls.res2.wresid = scaled_weights**0.5 * cls.res2.resid

        # correction because we use different definition for loglike/llf
        corr_ic = 2 * (cls.res1.llf - cls.res2.llf)
        cls.res2.aic -= corr_ic
        cls.res2.bic -= corr_ic
        cls.res2.llf += 0.5 * np.sum(np.log(cls.res1.model.weights))


def test_wls_example():
    # example from the docstring, there was a note about a bug, should
    # be fixed now
    Y = [1, 3, 4, 5, 2, 3, 4]
    x = lrange(1, 8)
    x = add_constant(x, prepend=False)
    wls_model = WLS(Y, x, weights=lrange(1, 8)).fit()
    # taken from R lm.summary
    assert_almost_equal(wls_model.fvalue, 0.127337843215, 6)
    assert_almost_equal(wls_model.scale, 2.44608530786**2, 6)


def test_wls_tss():
    y = np.array([22, 22, 22, 23, 23, 23])
    x = [[1, 0], [1, 0], [1, 1], [0, 1], [0, 1], [0, 1]]

    ols_mod = OLS(y, add_constant(x, prepend=False)).fit()

    yw = np.array([22, 22, 23.0])
    Xw = [[1, 0], [1, 1], [0, 1]]
    w = np.array([2, 1, 3.0])

    wls_mod = WLS(yw, add_constant(Xw, prepend=False), weights=w).fit()
    assert_equal(ols_mod.centered_tss, wls_mod.centered_tss)


class TestWLSScalarVsArray(CheckRegressionResults):
    @classmethod
    def setup_class(cls):
        from statsmodels.datasets.longley import load

        dta = load()
        endog = np.asarray(dta.endog)
        exog = np.asarray(dta.exog)
        exog = add_constant(exog, prepend=True)
        wls_scalar = WLS(endog, exog, weights=1.0 / 3).fit()
        weights = [1 / 3.0] * len(endog)
        wls_array = WLS(endog, exog, weights=weights).fit()
        cls.res1 = wls_scalar
        cls.res2 = wls_array


class TestWLS_GLS(CheckRegressionResults):
    @classmethod
    def setup_class(cls):
        from statsmodels.datasets.ccard import load

        data = load()
        endog = np.asarray(data.endog)
        exog = np.asarray(data.exog)
        sigma = exog[:, 2]
        cls.res1 = WLS(endog, exog, weights=1 / sigma).fit()
        cls.res2 = GLS(endog, exog, sigma=sigma).fit()


def test_wls_missing():
    from statsmodels.datasets.ccard import load

    data = load()
    endog = data.endog
    endog[[10, 25]] = np.nan
    mod = WLS(data.endog, data.exog, weights=1 / data.exog.iloc[:, 2], missing="drop")
    assert_equal(mod.endog.shape[0], 70)
    assert_equal(mod.exog.shape[0], 70)
    assert_equal(mod.weights.shape[0], 70)


class TestWLS_OLS(CheckRegressionResults):
    @classmethod
    def setup_class(cls):
        data = longley.load()
        endog = np.asarray(data.endog)
        exog = np.asarray(data.exog)
        exog = add_constant(exog, prepend=False)
        cls.res1 = OLS(endog, exog).fit()
        cls.res2 = WLS(endog, exog).fit()


class TestGLS_OLS(CheckRegressionResults):
    @classmethod
    def setup_class(cls):
        data = longley.load()
        endog = np.asarray(data.endog)
        exog = np.asarray(data.exog)
        exog = add_constant(exog, prepend=False)
        cls.res1 = GLS(endog, exog).fit()
        cls.res2 = OLS(endog, exog).fit()


class TestYuleWalker:
    @classmethod
    def setup_class(cls):
        from statsmodels.datasets.sunspots import load

        data = load()
        cls.rho, cls.sigma = yule_walker(
            data.endog, order=4, method="mle", result_object=False
        )
        cls.R_params = [
            1.2831003105694765,
            -0.45240924374091945,
            -0.20770298557575195,
            0.047943648089542337,
        ]

    def test_params(self):
        assert_almost_equal(self.rho, self.R_params, DECIMAL_4)


def test_yule_walker_result_object_default_warns():
    from statsmodels.datasets.sunspots import load

    data = load()
    with pytest.warns(FutureWarning, match="result_object"):
        res = yule_walker(data.endog, order=2)
    assert not isinstance(res, YuleWalkerResult)


def test_yule_walker_result_object_true():
    from statsmodels.datasets.sunspots import load

    data = load()
    with warnings.catch_warnings():
        warnings.filterwarnings("error", category=FutureWarning)
        res = yule_walker(data.endog, order=2, result_object=True)
    assert isinstance(res, YuleWalkerResult)
    assert res.Rinv is None
    assert res[0] is res.rho
    assert res[1] == res.sigma

    with warnings.catch_warnings():
        warnings.filterwarnings("error", category=FutureWarning)
        res = yule_walker(data.endog, order=2, inv=True, result_object=True)
    assert isinstance(res, YuleWalkerResult)
    assert res.Rinv is not None


class TestCompareAndElTestNamedTuple:
    @classmethod
    def setup_class(cls):
        rs = np.random.RandomState(12345)
        nobs = 200
        x = rs.standard_normal((nobs, 2))
        y = 1 + x[:, 0] + rs.standard_normal(nobs)
        exog_full = add_constant(x)
        cls.res_full = OLS(y, exog_full).fit()
        cls.res_restr = OLS(y, add_constant(x[:, 0])).fit()

    def test_compare_lr_test_returns_namedtuple(self):
        # compare_lr_test always returns three values, so it returns the
        # NamedTuple unconditionally with no deprecation cycle.
        with warnings.catch_warnings():
            warnings.filterwarnings("error", category=FutureWarning)
            res = self.res_full.compare_lr_test(self.res_restr)
        assert isinstance(res, CompareLRTestResult)
        assert res[0] == res.statistic
        assert res[1] == res.pvalue
        assert res[2] == res.df_diff

        with warnings.catch_warnings():
            warnings.filterwarnings("error", category=FutureWarning)
            res_large = self.res_full.compare_lr_test(
                self.res_restr, large_sample=True
            )
        assert isinstance(res_large, CompareLRTestResult)

    def test_el_test_invalid_method_raises(self):
        # An unsupported `method` used to fall through both `if` branches
        # with no `else`, leaving `llr` unassigned and raising
        # UnboundLocalError instead of a clear ValueError.
        with pytest.raises(ValueError):
            self.res_full.el_test(
                np.array([0.0]), np.array([1]), method="unknown"
            )

    def test_el_test_result_object_default_warns(self):
        with pytest.warns(FutureWarning, match="result_object"):
            res = self.res_full.el_test(np.array([0.0]), np.array([1]))
        assert not isinstance(res, ELTestResult)

    def test_el_test_result_object_true_full(self):
        # len(param_nums) == len(params): no nuisance parameters
        with warnings.catch_warnings():
            warnings.filterwarnings("error", category=FutureWarning)
            res = self.res_restr.el_test(
                np.array([0.0, 0.0]), np.array([0, 1]), result_object=True
            )
        assert isinstance(res, ELTestResult)
        assert res.weights is None
        assert res.nuisance_params is None
        assert res[0] == res.statistic
        assert res[1] == res.pvalue

        with warnings.catch_warnings():
            warnings.filterwarnings("error", category=FutureWarning)
            res = self.res_restr.el_test(
                np.array([0.0, 0.0]),
                np.array([0, 1]),
                return_weights=True,
                result_object=True,
            )
        assert res.weights is not None
        assert res.nuisance_params is None

    def test_el_test_result_object_true_nuisance(self):
        # len(param_nums) < len(params): nuisance parameters present
        with warnings.catch_warnings():
            warnings.filterwarnings("error", category=FutureWarning)
            res = self.res_full.el_test(
                np.array([0.0]), np.array([1]), result_object=True
            )
        assert isinstance(res, ELTestResult)
        assert res.weights is None
        assert res.nuisance_params is None

        with warnings.catch_warnings():
            warnings.filterwarnings("error", category=FutureWarning)
            res = self.res_full.el_test(
                np.array([0.0]),
                np.array([1]),
                ret_params=True,
                result_object=True,
            )
        assert res.weights is not None
        assert res.nuisance_params is not None


@pytest.fixture(scope="module")
def el_ols():
    rng = np.random.default_rng(34)
    x = add_constant(rng.standard_normal((30, 2)))
    y = x @ [1.0, 0.5, 0.2] + rng.standard_normal(30)
    return OLS(y, x).fit()


def test_el_test_weights_identities(el_ols):
    # Without nuisance parameters the EL weights solve the estimating
    # equations at b0: sum(w) = 1, sum_i w_i x_i (y_i - x_i b0) = 0, and the
    # statistic is -2 sum log(n w_i).
    res = el_ols
    x, y = res.model.exog, res.model.endog
    nobs = x.shape[0]
    b0 = [0.9, 0.4, 0.3]
    out = res.el_test(b0, [0, 1, 2], return_weights=True, result_object=True)
    w = out.weights
    assert_allclose(w.sum(), 1.0, rtol=1e-10)
    moments = (w[:, None] * x * (y - x @ b0)[:, None]).sum(0)
    # atol: moments are zero, compare at the scale of the unweighted moments
    scale = np.abs(x * (y - x @ b0)[:, None]).mean(0)
    assert_allclose(moments, 0.0, atol=1e-8 * scale.max())
    assert_allclose(out.statistic, -2 * np.sum(np.log(nobs * w)), rtol=1e-8)
    assert_allclose(out.pvalue, chi2.sf(out.statistic, 3), rtol=1e-10)


def test_el_test_legacy_tuple_with_weights(el_ols):
    res = el_ols
    out = res.el_test([0.3], [1], return_weights=True, result_object=False)
    assert isinstance(out, tuple)
    assert not isinstance(out, ELTestResult)
    assert len(out) == 3
    llr, pval, weights = out
    assert_allclose(weights.sum(), 1.0, rtol=1e-8)
    assert_allclose(pval, chi2.sf(llr, 1), rtol=1e-10)
    # the statistic is -2 sum log(n w_i) at the optimal nuisance parameters
    assert_allclose(llr, -2 * np.sum(np.log(len(weights) * weights)), rtol=1e-6)


def test_el_test_powell_matches_nelder_mead(el_ols):
    res = el_ols
    nm = res.el_test([0.3], [1], result_object=True)
    powell = res.el_test([0.3], [1], method="powell", result_object=True)
    # two optimizers minimize the same profile function: agree to their
    # tolerance, not to rounding
    assert_allclose(powell.statistic, nm.statistic, rtol=1e-4)
    assert_allclose(powell.pvalue, nm.pvalue, rtol=1e-4)


def test_conf_int_el_explicit_bounds(el_ols):
    # The bounds only bracket the roots; the interval is the same
    res = el_ols
    default = res.conf_int_el(1)
    lower_default = res.conf_int(0.01)[1, 0]
    upper_default = res.conf_int(0.01)[1, 1]
    wide = res.conf_int_el(
        1, upper_bound=upper_default + 1.0, lower_bound=lower_default - 1.0
    )
    assert_allclose(wide, default, rtol=1e-6)
    crit = chi2.ppf(0.95, 1)
    for bound in wide:
        llr = res.el_test([bound], [1], result_object=True).statistic
        assert_allclose(llr, crit, rtol=1e-4)


class TestDataDimensions(CheckRegressionResults):
    @classmethod
    def setup_class(cls):
        rs = np.random.RandomState(54321)
        cls.endog_n_ = rs.uniform(0, 20, size=30)
        cls.endog_n_one = cls.endog_n_[:, None]
        cls.exog_n_ = rs.uniform(0, 20, size=30)
        cls.exog_n_one = cls.exog_n_[:, None]
        cls.degen_exog = cls.exog_n_one[:-1]
        cls.mod1 = OLS(cls.endog_n_one, cls.exog_n_one)
        cls.mod1.df_model += 1
        cls.res1 = cls.mod1.fit()
        # Note that these are created for every subclass..
        # A little extra overhead probably
        cls.mod2 = OLS(cls.endog_n_one, cls.exog_n_one)
        cls.mod2.df_model += 1
        cls.res2 = cls.mod2.fit()


class TestGLS_large_data(TestDataDimensions):
    @classmethod
    def setup_class(cls):
        super().setup_class()
        nobs = 1000
        rs = np.random.RandomState(3232122)
        y = rs.randn(nobs, 1)
        x = rs.randn(nobs, 20)
        sigma = np.ones_like(y)
        cls.gls_res = GLS(y, x, sigma=sigma).fit()
        cls.gls_res_scalar = GLS(y, x, sigma=1).fit()
        cls.gls_res_none = GLS(y, x).fit()
        cls.ols_res = OLS(y, x).fit()

    def test_large_equal_params(self):
        assert_almost_equal(self.ols_res.params, self.gls_res.params, DECIMAL_7)

    def test_large_equal_loglike(self):
        assert_almost_equal(self.ols_res.llf, self.gls_res.llf, DECIMAL_7)

    def test_large_equal_params_none(self):
        assert_almost_equal(self.gls_res.params, self.gls_res_none.params, DECIMAL_7)


class TestNxNx(TestDataDimensions):
    @classmethod
    def setup_class(cls):
        super().setup_class()
        cls.mod2 = OLS(cls.endog_n_, cls.exog_n_)
        cls.mod2.df_model += 1
        cls.res2 = cls.mod2.fit()


class TestNxOneNx(TestDataDimensions):
    @classmethod
    def setup_class(cls):
        super().setup_class()
        cls.mod2 = OLS(cls.endog_n_one, cls.exog_n_)
        cls.mod2.df_model += 1
        cls.res2 = cls.mod2.fit()


class TestNxNxOne(TestDataDimensions):
    @classmethod
    def setup_class(cls):
        super().setup_class()
        cls.mod2 = OLS(cls.endog_n_, cls.exog_n_one)
        cls.mod2.df_model += 1
        cls.res2 = cls.mod2.fit()


def test_bad_size():
    rs = np.random.RandomState(54321)
    data = rs.uniform(0, 20, 31)
    with pytest.raises(ValueError):
        OLS(data, data[1:])


def test_const_indicator():
    rs = np.random.RandomState(12345)
    x = rs.randint(0, 3, size=30)
    x = pd.get_dummies(pd.Series(x, dtype="category"), drop_first=False, dtype=float)
    y = np.dot(x, [1.0, 2.0, 3.0]) + rs.normal(size=30)
    resc = OLS(y, add_constant(x.iloc[:, 1:], prepend=True)).fit()
    res = OLS(y, x, hasconst=True).fit()
    assert_almost_equal(resc.rsquared, res.rsquared, 12)
    assert res.model.data.k_constant == 1
    assert resc.model.data.k_constant == 1


def test_fvalue_const_only():
    rs = np.random.RandomState(12345)
    x = rs.randint(0, 3, size=30)
    x = pd.get_dummies(pd.Series(x, dtype="category"), drop_first=False, dtype=float)
    x[x.columns[0]] = 1
    y = np.dot(x, [1.0, 2.0, 3.0]) + rs.normal(size=30)
    res = OLS(y, x, hasconst=True).fit(cov_type="HC1")
    assert not np.isnan(res.fvalue)
    assert isinstance(res.fvalue, float)
    assert isinstance(res.f_pvalue, float)


def test_conf_int_single_regressor():
    # GH#706 single-regressor model (i.e., no intercept) with 1D exog
    # should get passed to DataFrame for conf_int
    rs = np.random.RandomState(3232121)
    y = pd.Series(rs.randn(10))
    x = pd.Series(np.ones(10))
    res = OLS(y, x).fit()
    conf_int = res.conf_int()
    np.testing.assert_equal(conf_int.shape, (1, 2))
    assert isinstance(conf_int, pd.DataFrame)


def test_summary_as_latex():
    # GH#734
    import re

    dta = longley.load_pandas()
    x = dta.exog
    x["constant"] = 1
    y = dta.endog
    res = OLS(y, x).fit()
    if SP_LT_116:
        with pytest.warns(UserWarning, match=r".*kurtosistest.*"):
            table = res.summary().as_latex()
    else:
        table = res.summary().as_latex()
    # replace the date and time
    table = re.sub(
        "(?<=\n\\\\textbf\\{Date:\\}             &).+?&",
        " Sun, 07 Apr 2013 &",
        table,
    )
    table = re.sub(
        "(?<=\n\\\\textbf\\{Time:\\}             &).+?&",
        "     13:46:07     &",
        table,
    )

    expected = """\\begin{center}
\\begin{tabular}{lclc}
\\toprule
\\textbf{Dep. Variable:}    &      TOTEMP      & \\textbf{  R-squared:         } &     0.995   \\\\
\\textbf{Model:}            &       OLS        & \\textbf{  Adj. R-squared:    } &     0.992   \\\\
\\textbf{Method:}           &  Least Squares   & \\textbf{  F-statistic:       } &     330.3   \\\\
\\textbf{Date:}             & Sun, 07 Apr 2013 & \\textbf{  Prob (F-statistic):} &  4.98e-10   \\\\
\\textbf{Time:}             &     13:46:07     & \\textbf{  Log-Likelihood:    } &   -109.62   \\\\
\\textbf{No. Observations:} &          16      & \\textbf{  AIC:               } &     233.2   \\\\
\\textbf{Df Residuals:}     &           9      & \\textbf{  BIC:               } &     238.6   \\\\
\\textbf{Df Model:}         &           6      & \\textbf{                     } &             \\\\
\\textbf{Covariance Type:}  &    nonrobust     & \\textbf{                     } &             \\\\
\\bottomrule
\\end{tabular}
\\begin{tabular}{lcccccc}
                  & \\textbf{coef} & \\textbf{std err} & \\textbf{t} & \\textbf{P$> |$t$|$} & \\textbf{[0.025} & \\textbf{0.975]}  \\\\
\\midrule
\\textbf{GNPDEFL}  &      15.0619  &       84.915     &     0.177  &         0.863        &     -177.029    &      207.153     \\\\
\\textbf{GNP}      &      -0.0358  &        0.033     &    -1.070  &         0.313        &       -0.112    &        0.040     \\\\
\\textbf{UNEMP}    &      -2.0202  &        0.488     &    -4.136  &         0.003        &       -3.125    &       -0.915     \\\\
\\textbf{ARMED}    &      -1.0332  &        0.214     &    -4.822  &         0.001        &       -1.518    &       -0.549     \\\\
\\textbf{POP}      &      -0.0511  &        0.226     &    -0.226  &         0.826        &       -0.563    &        0.460     \\\\
\\textbf{YEAR}     &    1829.1515  &      455.478     &     4.016  &         0.003        &      798.788    &     2859.515     \\\\
\\textbf{constant} &   -3.482e+06  &      8.9e+05     &    -3.911  &         0.004        &     -5.5e+06    &    -1.47e+06     \\\\
\\bottomrule
\\end{tabular}
\\begin{tabular}{lclc}
\\textbf{Omnibus:}       &  0.749 & \\textbf{  Durbin-Watson:     } &    2.559  \\\\
\\textbf{Prob(Omnibus):} &  0.688 & \\textbf{  Jarque-Bera (JB):  } &    0.684  \\\\
\\textbf{Skew:}          &  0.420 & \\textbf{  Prob(JB):          } &    0.710  \\\\
\\textbf{Kurtosis:}      &  2.434 & \\textbf{  Cond. No.          } & 4.86e+09  \\\\
\\bottomrule
\\end{tabular}
%\\caption{OLS Regression Results}
\\end{center}

Notes: \\newline
 [1] Standard Errors assume that the covariance matrix of the errors is correctly specified. \\newline
 [2] The condition number is large, 4.86e+09. This might indicate that there are \\newline
 strong multicollinearity or other numerical problems."""
    assert_equal(table, expected)


class TestRegularizedFit:

    def test_invalid_method_raises(self):
        from statsmodels.base.elastic_net import fit_elasticnet

        rs = np.random.RandomState(742)
        n = 100
        endog = rs.normal(size=n)
        exog = rs.normal(size=(n, 3))
        model = OLS(endog, exog)

        # OLS.fit_regularized only exposes "elastic_net"/"sqrt_lasso"
        with pytest.raises(ValueError, match="method"):
            model.fit_regularized(method="not-a-method")

        # fit_elasticnet itself also accepts "coord_descent"/"l1_slsqp"
        with pytest.raises(ValueError, match="method"):
            fit_elasticnet(model, method="not-a-method")

        with pytest.raises(ValueError, match="trim_mode"):
            fit_elasticnet(
                model, method="l1_slsqp", L1_wt=1.0, trim_mode="not-a-trim-mode"
            )

    # Make sure there are no problems when no variables are selected.
    def test_empty_model(self):

        rs = np.random.RandomState(742)
        n = 100
        endog = rs.normal(size=n)
        exog = rs.normal(size=(n, 3))

        for cls in OLS, WLS, GLS:
            model = cls(endog, exog)
            result = model.fit_regularized(alpha=1000)
            assert_equal(result.params, 0.0)

    def test_regularized(self):

        from .results import glmnet_r_results

        cur_dir = Path(__file__).resolve().parent
        data = np.loadtxt(
            Path(cur_dir).joinpath("results", "lasso_data.csv"), delimiter=","
        )

        tests = [x for x in dir(glmnet_r_results) if x.startswith("rslt_")]

        for test in tests:

            vec = getattr(glmnet_r_results, test)

            n = vec[0]
            p = vec[1]
            L1_wt = float(vec[2])
            lam = float(vec[3])
            params = vec[4:].astype(np.float64)

            endog = data[0 : int(n), 0]
            exog = data[0 : int(n), 1 : (int(p) + 1)]

            endog = endog - endog.mean()
            endog /= endog.std(ddof=1)
            exog = exog - exog.mean(0)
            exog /= exog.std(0, ddof=1)

            for cls in OLS, WLS, GLS:
                mod = cls(endog, exog)
                rslt = mod.fit_regularized(L1_wt=L1_wt, alpha=lam)
                assert_almost_equal(rslt.params, params, decimal=3)

                # Smoke test for profile likelihood
                mod.fit_regularized(L1_wt=L1_wt, alpha=lam, profile_scale=True)

    def test_regularized_weights(self):

        rs = np.random.RandomState(1432)
        exog1 = rs.normal(size=(100, 3))
        endog1 = exog1[:, 0] + exog1[:, 1] + rs.normal(size=100)
        exog2 = rs.normal(size=(100, 3))
        endog2 = exog2[:, 0] + exog2[:, 1] + rs.normal(size=100)

        exog_a = np.vstack((exog1, exog1, exog2))
        endog_a = np.concatenate((endog1, endog1, endog2))

        # Should be equivalent to exog_a, endog_a.
        exog_b = np.vstack((exog1, exog2))
        endog_b = np.concatenate((endog1, endog2))
        wgts = np.ones(200)
        wgts[0:100] = 2
        sigma = np.diag(1 / wgts)

        for L1_wt in 0, 0.5, 1:
            for alpha in 0, 1:
                mod1 = OLS(endog_a, exog_a)
                rslt1 = mod1.fit_regularized(L1_wt=L1_wt, alpha=alpha)

                mod2 = WLS(endog_b, exog_b, weights=wgts)
                rslt2 = mod2.fit_regularized(L1_wt=L1_wt, alpha=alpha)

                mod3 = GLS(endog_b, exog_b, sigma=sigma)
                rslt3 = mod3.fit_regularized(L1_wt=L1_wt, alpha=alpha)

                assert_almost_equal(rslt1.params, rslt2.params, decimal=3)
                assert_almost_equal(rslt1.params, rslt3.params, decimal=3)

    def test_regularized_weights_list(self):

        rs = np.random.RandomState(132)
        exog1 = rs.normal(size=(100, 3))
        endog1 = exog1[:, 0] + exog1[:, 1] + rs.normal(size=100)
        exog2 = rs.normal(size=(100, 3))
        endog2 = exog2[:, 0] + exog2[:, 1] + rs.normal(size=100)

        exog_a = np.vstack((exog1, exog1, exog2))
        endog_a = np.concatenate((endog1, endog1, endog2))

        # Should be equivalent to exog_a, endog_a.
        exog_b = np.vstack((exog1, exog2))
        endog_b = np.concatenate((endog1, endog2))
        wgts = np.ones(200)
        wgts[0:100] = 2
        sigma = np.diag(1 / wgts)

        for L1_wt in 0, 0.5, 1:
            for alpha_element in 0, 1:
                alpha = [
                    alpha_element,
                ] * 3

                mod1 = OLS(endog_a, exog_a)
                rslt1 = mod1.fit_regularized(L1_wt=L1_wt, alpha=alpha)

                mod2 = WLS(endog_b, exog_b, weights=wgts)
                rslt2 = mod2.fit_regularized(L1_wt=L1_wt, alpha=alpha)

                mod3 = GLS(endog_b, exog_b, sigma=sigma)
                rslt3 = mod3.fit_regularized(L1_wt=L1_wt, alpha=alpha)

                assert_almost_equal(rslt1.params, rslt2.params, decimal=3)
                assert_almost_equal(rslt1.params, rslt3.params, decimal=3)


@pytest.mark.parametrize(
    "family, seed, L1_wt",
    [("ols", 124, 1.0), ("ols", 124, 0.5), ("binomial", 112, 1.0)],
)
def test_regularized_revisits_zero_coefficients(family, seed, L1_wt):
    # The coordinate descent of the elastic net skips the coefficients that
    # are zero. It did not update them again, so that the fit could stop,
    # with converged true and no warning, at estimates that do not minimize
    # the objective. With an unpenalized constant and regressors whose mean
    # is not zero, a coefficient that is zero in the first two sweeps can be
    # nonzero at the minimum. Before, these fits violated the optimality
    # conditions by 0.017, 0.067 and 0.014.
    from scipy import optimize

    from statsmodels.genmod.families import Binomial
    from statsmodels.genmod.generalized_linear_model import GLM

    rng = np.random.default_rng(seed)
    nobs = 100
    means = np.array([0.5, 1.0, 2.0])
    beta = np.array([0.4, -0.3, 0.2])
    x = rng.normal(means, 1.0, size=(nobs, 3))
    exog = add_constant(x)
    if family == "ols":
        endog = 1.0 + x @ beta + rng.standard_normal(nobs)
        model = OLS(endog, exog)
    else:
        prob = 1 / (1 + np.exp(-(x - means) @ beta))
        endog = (rng.uniform(size=nobs) < prob).astype(float)
        model = GLM(endog, exog, family=Binomial())
    # the constant is not penalized
    alpha = 0.1 * np.array([0.0, 1.0, 1.0, 1.0])
    res = model.fit_regularized(alpha=alpha, L1_wt=L1_wt, maxiter=300)
    params = np.asarray(res.params)
    assert res.converged

    # The objective is -loglike / nobs, with scale 1, plus the penalty
    # sum(l2 * params**2 / 2 + l1 * abs(params))
    l1 = alpha * L1_wt
    l2 = alpha * (1 - L1_wt)

    def grad(b):
        # gradient of the smooth part of the objective
        return -model.score(b, scale=1) / nobs + l2 * b

    # Optimality conditions. atol: the fit stops when a sweep changes no
    # coefficient by more than cnvrg_tol=1e-10, which leaves a gradient of
    # about 1e-10 (7e-11 and 2e-11 here).
    g = grad(params)
    nonzero = params != 0
    assert_allclose(g[nonzero], -l1[nonzero] * np.sign(params[nonzero]), atol=1e-8)
    assert np.all(np.abs(g[~nonzero]) <= l1[~nonzero] + 1e-8)

    # Independent reference: params = u - v with u, v >= 0 makes the
    # objective smooth, -loglike / nobs + sum(l2 * params**2 / 2 + l1 * (u + v))
    k = exog.shape[1]

    def objective(z):
        b = z[:k] - z[k:]
        value = -model.loglike(b, scale=1) / nobs + l2 @ b**2 / 2 + l1 @ (z[:k] + z[k:])
        gb = grad(b)
        return value, np.r_[gb + l1, -gb + l1]

    opt = optimize.minimize(
        objective,
        np.zeros(2 * k),
        jac=True,
        method="L-BFGS-B",
        bounds=[(0, None)] * (2 * k),
        options={"ftol": 1e-15, "gtol": 1e-12, "maxiter": 10000},
    )
    expected = opt.x[:k] - opt.x[k:]
    # atol: L-BFGS-B reaches the zero coefficients only up to its tolerance,
    # about 1e-9 here
    assert_allclose(params, expected, rtol=1e-6, atol=1e-7)


def test_formula_missing_cat():
    # gh-805

    import statsmodels.api as sm
    from statsmodels.formula.api import ols

    dta = sm.datasets.grunfeld.load_pandas().data
    dta.loc[dta.index[0], "firm"] = np.nan

    mod = ols(formula="value ~ invest + capital + firm + year", data=dta.dropna())
    res = mod.fit()

    mgr = FormulaManager()
    mod2 = ols(formula="value ~ invest + capital + firm + year", data=dta)
    res2 = mod2.fit()

    assert_almost_equal(res.params.values, res2.params.values)
    if mgr.engine == "patsy":
        error = mgr.factor_evaluation_error
    else:
        error = ValueError

    with pytest.raises(error):
        ols("value ~ invest + capital + firm + year", data=dta, missing="raise")


def test_missing_formula_predict():
    # see 2171
    nsample = 30

    data = np.linspace(0, 10, nsample)
    null = np.array([np.nan])
    data = pd.DataFrame({"x": np.concatenate((data, null))})
    beta = np.array([1, 0.1])
    rs = np.random.RandomState(3232123)
    e = rs.normal(size=nsample + 1)
    data["y"] = beta[0] + beta[1] * data["x"] + e
    model = OLS.from_formula("y ~ x", data=data)
    fit = model.fit()
    fit.predict(exog=data[:-1])


@pytest.mark.parametrize(
    "cov_type, cov_kwds",
    [
        ("HC0", None),
        ("HC1", None),
        ("HC3", None),
        ("HAC", {"maxlags": 2}),
        # the small sample correction counts the columns, not the rank
        ("cluster", {"groups": np.arange(120) // 6, "use_correction": False}),
    ],
)
@pytest.mark.parametrize("model", [OLS, WLS, GLS])
@pytest.mark.parametrize("two_way", [False, True], ids=["one_way", "two_way"])
def test_fvalue_implicit_constant(cov_type, cov_kwds, model, two_way):
    # With a robust cov_type, the F-test of a design with an implicit constant
    # is that of the same model with an explicit constant, see #3723. With two
    # full sets of dummies the design is also rank deficient.
    rng = np.random.default_rng(20261225)
    nobs = 120
    group = np.eye(3)[np.arange(nobs) % 3]
    second = np.eye(2)[np.arange(nobs) // 7 % 2]
    x = rng.standard_normal(nobs)
    y = group @ [1.0, 2.0, 0.5] + 0.3 * x + rng.standard_normal(nobs)
    # other units of a column do not change the test
    implicit = [group, 1e7 * x]
    explicit = [np.ones(nobs), group[:, 1:], x]
    if two_way:
        implicit.insert(1, second)
        explicit.insert(2, second[:, 1:])
    kwargs = {}
    if model is WLS:
        kwargs["weights"] = 1 + rng.uniform(size=nobs)
    elif model is GLS:
        kwargs["sigma"] = 1 + rng.uniform(size=nobs)

    fit_kwds = {"cov_type": cov_type, "cov_kwds": cov_kwds}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", SingularMatrixWarning)
        res = model(y, np.column_stack(implicit), **kwargs).fit(**fit_kwds)
    expected = model(y, np.column_stack(explicit), **kwargs).fit(**fit_kwds)

    assert res.model.data.const_idx is None
    assert_allclose(res.fvalue, expected.fvalue, rtol=1e-8)
    assert_allclose(res.f_pvalue, expected.f_pvalue, rtol=1e-8)


def test_fvalue_hasconst_without_constant():
    # hasconst=True is not checked: without a constant in the column space of
    # exog there is no restriction for constant fitted values
    rng = np.random.default_rng(20261225)
    x = rng.standard_normal((50, 2))
    y = x.sum(1) + rng.standard_normal(50)
    res = OLS(y, x, hasconst=True).fit(cov_type="HC1")
    assert_(np.isnan(res.fvalue))
    assert_(np.isnan(res.f_pvalue))


def test_fvalue_only_constant():
    # if only constant in model, return nan see #3642
    nobs = 20
    rs = np.random.RandomState(2)
    x = np.ones(nobs)
    y = rs.randn(nobs)

    from statsmodels.regression.linear_model import OLS, WLS

    res = OLS(y, x).fit(cov_type="hac", cov_kwds={"maxlags": 3})
    assert_(np.isnan(res.fvalue))
    assert_(np.isnan(res.f_pvalue))
    res.summary()

    res = WLS(y, x).fit(cov_type="HC1")
    assert_(np.isnan(res.fvalue))
    assert_(np.isnan(res.f_pvalue))
    res.summary()


def test_mse_no_residual_df():
    # n == k: no residual degrees of freedom, so mse_resid is nan, while
    # mse_total is the centered TSS over n - 1 (model with a constant)
    rng = np.random.default_rng(31)
    x = add_constant(rng.standard_normal((3, 2)))
    y = rng.standard_normal(3)
    res = OLS(y, x).fit()
    assert res.df_resid == 0
    assert np.isnan(res.mse_resid)
    assert_allclose(res.mse_total, np.var(y, ddof=1), rtol=1e-12)
    # a single observation and a constant: n - 1 == 0 as well
    res = OLS(y[:1], np.ones((1, 1))).fit()
    assert res.df_resid + res.df_model == 0
    assert np.isnan(res.mse_total)
    assert np.isnan(res.mse_resid)


def test_mse_total_no_constant():
    # without a constant the uncentered TSS is divided by n
    rng = np.random.default_rng(32)
    x = rng.standard_normal((20, 2))
    y = 1 + rng.standard_normal(20)
    res = OLS(y, x).fit()
    assert res.k_constant == 0
    assert_allclose(res.mse_total, y @ y / 20, rtol=1e-12)
    assert_allclose(res.mse_resid, np.sum(res.resid**2) / 18, rtol=1e-12)
    assert_allclose(res.mse_model, (y @ y - np.sum(res.resid**2)) / 2, rtol=1e-12)


@pytest.mark.parametrize("use_t", [None, False, True])
def test_use_t_in_cov_kwds(use_t):
    # use_t in cov_kwds is a fallback for the use_t argument
    from scipy.stats import norm

    rng = np.random.default_rng(33)
    x = add_constant(rng.standard_normal((40, 2)))
    y = x @ [1.0, 0.5, 0.2] + rng.standard_normal(40)
    res = OLS(y, x).fit(cov_type="HC1", cov_kwds={"use_t": True}, use_t=use_t)
    expected_use_t = True if use_t is None else use_t
    assert res.use_t is expected_use_t
    dist = student_t(res.df_resid) if expected_use_t else norm
    tstat = res.params / res.bse
    assert_allclose(res.pvalues, 2 * dist.sf(np.abs(tstat)), rtol=1e-10)


@pytest.mark.parametrize(
    "use_t, expected", [(1, True), (0, False), ("yes", True), ("", False), (1.0, True)]
)
@pytest.mark.parametrize("how", ["fit", "fit_cov", "cov_kwds", "robustcov"])
def test_use_t_not_bool_warns(use_t, expected, how):
    # non-bool use_t was converted with bool() silently; it warns now and
    # raises after statsmodels 0.18 is released
    from scipy.stats import norm

    rng = np.random.default_rng(34)
    x = add_constant(rng.standard_normal((40, 2)))
    y = x @ [1.0, 0.5, 0.2] + rng.standard_normal(40)
    mod = OLS(y, x)
    res_nonrobust = mod.fit()
    make = {
        "fit": lambda: mod.fit(use_t=use_t),
        "fit_cov": lambda: mod.fit(cov_type="HC1", use_t=use_t),
        "cov_kwds": lambda: mod.fit(cov_type="HC1", cov_kwds={"use_t": use_t}),
        "robustcov": lambda: res_nonrobust.get_robustcov_results("HC1", use_t=use_t),
    }[how]
    with pytest.warns(FutureWarning, match="raised after statsmodels 0.18") as rec:
        res = make()
    # the warning points to the caller of fit or get_robustcov_results
    assert [w.filename for w in rec] == [__file__]
    assert res.use_t is expected
    dist = student_t(res.df_resid) if expected else norm
    tstat = res.params / res.bse
    assert_allclose(res.pvalues, 2 * dist.sf(np.abs(tstat)), rtol=1e-10)


@pytest.mark.parametrize("use_t", [None, True, False, np.True_, np.array(False)])
def test_use_t_bool_no_warning(use_t):
    rng = np.random.default_rng(35)
    x = add_constant(rng.standard_normal((40, 2)))
    y = x @ [1.0, 0.5, 0.2] + rng.standard_normal(40)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        res = OLS(y, x).fit(use_t=use_t)
        res_hc = res.get_robustcov_results("HC1", use_t=use_t)
    expected = True if use_t is None else bool(use_t)
    assert res.use_t is expected
    # None keeps the use_t of the results
    assert res_hc.use_t is expected


def test_fit_invalid_method_raises():
    rs = np.random.RandomState(89432)
    exog = add_constant(rs.normal(size=(50, 2)))
    endog = exog @ [1.0, 0.5, -0.5] + rs.normal(size=50)
    with pytest.raises(ValueError, match="method"):
        OLS(endog, exog).fit(method="not-a-method")


@pytest.mark.parametrize("model_class", [OLS, WLS, GLS, GLSAR])
def test_fit_unknown_kwargs_future_warning(model_class):
    # GH#8758: unknown keywords were ignored (OLS) or stored as attributes
    # of the results (WLS, GLS, GLSAR) without a warning
    rng = np.random.default_rng(20261206)
    exog = add_constant(rng.standard_normal((30, 2)))
    endog = exog @ [1.0, 0.5, -0.5] + rng.standard_normal(30)
    model = model_class(endog, exog)
    res_ref = model.fit(cov_type="HC1", use_t=False, method="qr", cov_kwds=None)
    msg = "Unknown keyword arguments passed to fit are deprecated"
    with pytest.warns(FutureWarning, match=msg) as record:
        res = model.fit(cov_type="HC1", use_t=False, method="qr", extra=1, abc=2)
    assert len(record) == 1
    assert "released: 'abc', 'extra'." in str(record[0].message)
    assert_allclose(res.params, res_ref.params, rtol=1e-12)
    assert_allclose(res.bse, res_ref.bse, rtol=1e-12)

    # the keywords of LikelihoodModel.fit are accepted without a warning
    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        res = model.fit(start_params=np.zeros(3), maxiter=0, disp=0,
                        skip_hessian=True)
    assert_allclose(res.params, model.fit().params, rtol=1e-12)


def test_glsar_iterative_fit_history_no_warning():
    # GLSAR.iterative_fit passes history to fit internally
    rng = np.random.default_rng(20261207)
    exog = add_constant(rng.standard_normal(40))
    endog = exog @ [1.0, 0.5] + rng.standard_normal(40)
    model = GLSAR(endog, exog, rho=1)
    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        res = model.iterative_fit(maxiter=4)
    assert len(res.history["rho"]) == len(res.history["params"])
    assert_allclose(res.history["params"][-1], res.params, rtol=1e-12)
    # the unknown keywords of iterative_fit are those of fit
    with pytest.warns(FutureWarning, match="released: 'extra'"):
        GLSAR(endog, exog, rho=1).iterative_fit(maxiter=2, extra=1)


def test_elastic_net_refit_none_selected_no_warning():
    # the refit with no selected variable called OLS.fit(maxiter=0)
    rng = np.random.default_rng(20261208)
    exog = rng.standard_normal((40, 2))
    endog = rng.standard_normal(40)
    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        res = OLS(endog, exog).fit_regularized(alpha=100.0, refit=True)
    assert_equal(res.params, np.zeros(2))
    assert_equal(res.bse, np.zeros(2))


@pytest.mark.parametrize("model_class", [OLS, GLS])
def test_get_distribution_homoskedastic(model_class):
    # With homoskedastic errors the predictive distribution of observation i
    # has mean x_i'params and variance scale
    rng = np.random.default_rng(20261128)
    nobs = 25
    exog = add_constant(rng.standard_normal((nobs, 2)))
    endog = exog @ [1.0, 0.5, -0.5] + rng.standard_normal(nobs)
    model = model_class(endog, exog)
    res = model.fit()
    params, scale = np.asarray(res.params), res.scale

    dist = model.get_distribution(params, scale)
    assert_allclose(dist.mean(), exog @ params, rtol=1e-12)
    assert_allclose(dist.var(), np.full(nobs, scale), rtol=1e-12)
    assert dist.rvs(random_state=rng).shape == (nobs,)
    assert dist.rvs(size=(3, nobs), random_state=rng).shape == (3, nobs)
    with pytest.raises(ValueError):
        dist.rvs(size=nobs - 1, random_state=rng)

    exog_new = exog[:4] + 1.0
    dist_new = model.get_distribution(params, scale, exog=exog_new)
    assert_allclose(dist_new.mean(), exog_new @ params, rtol=1e-12)
    assert_allclose(dist_new.var(), np.full(4, scale), rtol=1e-12)

    # the Laplace distribution with scale b has variance 2 * b**2
    dist_laplace = model.get_distribution(params, scale, dist_class=laplace)
    assert_allclose(dist_laplace.mean(), exog @ params, rtol=1e-12)
    assert_allclose(dist_laplace.var(), np.full(nobs, 2 * scale), rtol=1e-12)


@pytest.mark.parametrize("case", ["wls", "gls_scalar", "gls_1d", "gls_2d"])
def test_get_distribution_weights_sigma(case):
    # GH#8781: in sample the variance of observation i is scale / w_i for WLS
    # and scale * Sigma_ii for GLS
    rng = np.random.default_rng(20261203)
    nobs = 12
    exog = add_constant(rng.standard_normal((nobs, 2)))
    endog = exog @ [1.0, 0.5, -0.5] + rng.standard_normal(nobs)
    var_rel = rng.uniform(0.5, 3.0, nobs)
    if case == "wls":
        model = WLS(endog, exog, weights=1 / var_rel)
    elif case == "gls_scalar":
        var_rel = np.full(nobs, 2.5)
        model = GLS(endog, exog, sigma=2.5)
    elif case == "gls_1d":
        model = GLS(endog, exog, sigma=var_rel)
    else:
        # AR(1) correlation with heteroskedastic variances var_rel
        corr = 0.4 ** np.abs(np.subtract.outer(np.arange(nobs), np.arange(nobs)))
        sd = np.sqrt(var_rel)
        model = GLS(endog, exog, sigma=sd[:, None] * corr * sd[None, :])
    res = model.fit()
    params, scale = np.asarray(res.params), res.scale

    dist = model.get_distribution(params, scale)
    assert_allclose(dist.mean(), exog @ params, rtol=1e-12)
    assert_allclose(dist.var(), scale * var_rel, rtol=1e-12)

    # the Laplace distribution with scale b has variance 2 * b**2
    dist_laplace = model.get_distribution(params, scale, dist_class=laplace)
    assert_allclose(dist_laplace.var(), 2 * scale * var_rel, rtol=1e-12)

    # new exog: weight 1 unless weights are given
    exog_new = exog[:3] + 1.0
    dist_new = model.get_distribution(params, scale, exog=exog_new)
    assert_allclose(dist_new.mean(), exog_new @ params, rtol=1e-12)
    assert_allclose(dist_new.var(), np.full(3, scale), rtol=1e-12)
    weights_new = np.array([0.5, 1.0, 4.0])
    dist_new = model.get_distribution(
        params, scale, exog=exog_new, weights=weights_new
    )
    assert_allclose(dist_new.var(), scale / weights_new, rtol=1e-12)
    dist_new = model.get_distribution(params, scale, exog=exog_new, weights=2)
    assert_allclose(dist_new.var(), np.full(3, scale / 2), rtol=1e-12)

    # weights given in sample replace those of the model
    dist_w = model.get_distribution(params, scale, weights=np.full(nobs, 4.0))
    assert_allclose(dist_w.var(), np.full(nobs, scale / 4), rtol=1e-12)

    with pytest.raises(ValueError, match="weights must be a scalar"):
        model.get_distribution(params, scale, exog=exog_new, weights=[1, 2])
    with pytest.raises(ValueError, match="weights must be a scalar"):
        model.get_distribution(params, scale, weights=np.ones((nobs, 1)))


@pytest.mark.parametrize("model_class", [OLS, WLS])
def test_get_distribution_params_columns(model_class):
    # one column of predicted values for each column of params
    rng = np.random.default_rng(20261205)
    exog = add_constant(rng.standard_normal((12, 2)))
    endog = exog @ [1.0, 0.5, -0.5] + rng.standard_normal(12)
    endog = np.column_stack([endog, 2 * endog])
    kwds = {"weights": np.arange(1.0, 13)} if model_class is WLS else {}
    model = model_class(endog, exog, **kwds)
    params = np.array([[1.0, 2.0], [0.5, 1.0], [-0.5, -1.0]])
    dist = model.get_distribution(params, 2.0)
    for i in range(2):
        expected = model_class(endog[:, i], exog, **kwds)
        expected = expected.get_distribution(params[:, i], 2.0)
        assert_allclose(dist.mean()[:, i], expected.mean(), rtol=1e-12)
        assert_allclose(
            np.broadcast_to(dist.std(), dist.mean().shape)[:, i],
            expected.std(),
            rtol=1e-12,
        )
    # a (k, 1) params gives a column
    column = model_class(endog[:, 0], exog, **kwds)
    dist_column = column.get_distribution(params[:, :1], 2.0)
    assert dist_column.mean().shape == (12, 1)
    assert_allclose(dist_column.std()[:, 0], dist.std()[:, 0], rtol=1e-12)


def test_get_distribution_weights_missing_drop():
    # the weights of the rows that remain after missing="drop" are used
    rng = np.random.default_rng(20261204)
    nobs = 10
    exog = add_constant(rng.standard_normal(nobs))
    endog = exog @ [1.0, 0.5] + rng.standard_normal(nobs)
    endog[3] = np.nan
    weights = rng.uniform(0.5, 3.0, nobs)
    model = WLS(endog, exog, weights=weights, missing="drop")
    keep = np.arange(nobs) != 3
    dist = model.get_distribution(np.array([1.0, 0.5]), 2.0)
    assert_allclose(dist.var(), 2.0 / weights[keep], rtol=1e-12)
    assert_allclose(dist.mean(), exog[keep] @ [1.0, 0.5], rtol=1e-12)


def test_ridge():
    n = 100
    p = 5
    rs = np.random.RandomState(3132)
    xmat = rs.normal(size=(n, p))
    yvec = xmat.sum(1) + rs.normal(size=n)

    v = np.ones(p)
    v[0] = 0

    for a in (0, 1, 10):
        for alpha in (a, a * np.ones(p), a * v):
            model1 = OLS(yvec, xmat)
            result1 = model1._fit_ridge(alpha=alpha)
            model2 = OLS(yvec, xmat)
            result2 = model2.fit_regularized(alpha=alpha, L1_wt=0)
            assert_allclose(result1.params, result2.params)
            model3 = OLS(yvec, xmat)
            result3 = model3.fit_regularized(alpha=alpha, L1_wt=1e-10)
            assert_allclose(result1.params, result3.params)

    fv1 = result1.fittedvalues
    fv2 = np.dot(xmat, result1.params)
    assert_allclose(fv1, fv2)


def test_ridge_pandas():
    # GH 4724, L1_wt=0 uses the ridge code path, results were not wrapped
    n = 100
    p = 5
    rs = np.random.RandomState(3132)
    xmat = pd.DataFrame(rs.normal(size=(n, p)), columns=list("abcde"))
    yvec = pd.Series(xmat.sum(axis=1) + rs.normal(size=n), name="y")

    model = OLS(yvec, xmat)
    result_ridge = model.fit_regularized(alpha=1.0, L1_wt=0)
    result_enet = model.fit_regularized(alpha=1.0, L1_wt=1e-10)
    assert isinstance(result_ridge.params, pd.Series)
    assert isinstance(result_ridge.fittedvalues, pd.Series)
    pd.testing.assert_index_equal(result_ridge.params.index, xmat.columns)
    pd.testing.assert_index_equal(result_ridge.fittedvalues.index, xmat.index)
    pd.testing.assert_series_equal(result_ridge.params, result_enet.params)


@pytest.mark.parametrize("model_name", ["OLS", "WLS", "GLSAR"])
@pytest.mark.parametrize("use_pandas", [True, False])
def test_resid_pearson_cov_hc_wrapped(model_name, use_pandas):
    # resid_pearson and cov_HC0-cov_HC3 were ndarrays for pandas models
    rng = np.random.default_rng(20261203)
    n = 40
    index = pd.date_range("2000-01-01", periods=n, freq="D")
    x = pd.DataFrame(
        {"const": 1.0, "a": rng.standard_normal(n), "b": rng.standard_normal(n)},
        index=index,
    )
    y = pd.Series(x @ [1.0, 0.5, -0.2] + rng.standard_normal(n), index=index)
    w = rng.uniform(0.5, 2.0, n)
    data = (y, x) if use_pandas else (y.to_numpy(), x.to_numpy())
    if model_name == "OLS":
        res = OLS(*data).fit()
    elif model_name == "WLS":
        res = WLS(*data, weights=w).fit()
    else:
        res = GLSAR(*data, rho=[0.4]).fit()
    # by hand from the whitened data
    if model_name == "OLS":
        wx, wy = x.to_numpy(), y.to_numpy()
    elif model_name == "WLS":
        wx = np.sqrt(w)[:, None] * x.to_numpy()
        wy = np.sqrt(w) * y.to_numpy()
    else:
        wx = x.to_numpy()[1:] - 0.4 * x.to_numpy()[:-1]
        wy = y.to_numpy()[1:] - 0.4 * y.to_numpy()[:-1]
    nobs, k = wx.shape
    beta = np.linalg.lstsq(wx, wy, rcond=None)[0]
    e = wy - wx @ beta
    xpxi = np.linalg.inv(wx.T @ wx)
    h = np.einsum("ij,jk,ik->i", wx, xpxi, wx)
    scales = {
        "cov_HC0": e**2,
        "cov_HC1": e**2 * nobs / (nobs - k),
        "cov_HC2": e**2 / (1 - h),
        "cov_HC3": e**2 / (1 - h) ** 2,
    }
    resid_pearson = e / np.sqrt(e @ e / (nobs - k))
    assert_allclose(np.asarray(res.resid_pearson), resid_pearson, rtol=1e-10)
    for name, scale in scales.items():
        expected = xpxi @ (wx.T * scale) @ wx @ xpxi
        assert_allclose(np.asarray(getattr(res, name)), expected, rtol=1e-10)
    if use_pandas:
        # GLSAR drops the first observation
        pd.testing.assert_index_equal(res.resid_pearson.index, index[n - nobs :])
        for name in scales:
            cov = getattr(res, name)
            assert isinstance(cov, pd.DataFrame)
            pd.testing.assert_index_equal(cov.index, x.columns)
            pd.testing.assert_index_equal(cov.columns, x.columns)
    else:
        assert isinstance(res.resid_pearson, np.ndarray)
        assert all(isinstance(getattr(res, name), np.ndarray) for name in scales)


def test_resid_pearson_wrapping_not_inherited():
    # The wrappers of other results classes derive from
    # RegressionResultsWrapper. Their resid_pearson is wrapped only where they
    # ask for it. It is 2-d for multinomial models.
    from statsmodels.discrete.discrete_model import (
        BinaryResultsWrapper,
        MultinomialResultsWrapper,
        PoissonResultsWrapper,
    )
    from statsmodels.gam.generalized_additive_model import GLMGamResultsWrapper
    from statsmodels.genmod.generalized_linear_model import GLMResultsWrapper
    from statsmodels.regression.linear_model import RegressionResultsWrapper
    from statsmodels.robust.robust_linear_model import RLMResultsWrapper

    assert RegressionResultsWrapper._wrap_attrs["resid_pearson"] == "rows"
    for wrapper in (
        BinaryResultsWrapper,
        GLMResultsWrapper,
        GLMGamResultsWrapper,
        PoissonResultsWrapper,
    ):
        assert wrapper._wrap_attrs["resid_pearson"] == "rows"
    assert MultinomialResultsWrapper._wrap_attrs["resid_pearson"] == "categories"
    assert "resid_pearson" not in RLMResultsWrapper._wrap_attrs
    for wrapper in (MultinomialResultsWrapper, PoissonResultsWrapper):
        # the other new names are inherited; these results do not have them
        assert wrapper._wrap_attrs["cov_HC0"] == "cov"


@pytest.mark.parametrize("cov_type", ["HC0", "HC3"])
def test_cov_params_default_labels(cov_type):
    index = [f"r{i}" for i in range(30)]
    rng = np.random.default_rng(0)
    exog = pd.DataFrame({"const": 1.0, "x": rng.normal(size=30)}, index=index)
    endog = pd.Series(rng.normal(size=30), index=index)
    res = OLS(endog, exog).fit(cov_type=cov_type)
    assert_frame_equal(res.cov_params_default, res.cov_params())
    res = OLS(endog.to_numpy(), exog.to_numpy()).fit(cov_type=cov_type)
    assert type(res.cov_params_default) is np.ndarray


@pytest.mark.parametrize("model_name", ["wls", "gls_1d", "gls_2d"])
def test_regularized_ridge_weighted_closed_form(model_name):
    # For WLS and GLS the elastic net minimizes
    # 0.5 * RSS_w / s + alpha * penalty, where RSS_w is the residual sum of
    # squares of the whitened data and s is the sum of the weights, or of
    # 1 / diag(sigma). With L1_wt=0 the minimizer is
    # (X' S^-1 X + alpha * s * I)^-1 X' S^-1 y.
    rng = np.random.default_rng(31415)
    nobs = 30
    exog = add_constant(rng.standard_normal((nobs, 2)))
    endog = exog @ [1.0, 0.5, -0.5] + rng.standard_normal(nobs)
    weights = rng.uniform(0.5, 2.0, nobs)
    alpha = 0.3
    if model_name == "wls":
        model = WLS(endog, exog, weights=weights)
        sigma = np.diag(1 / weights)
    elif model_name == "gls_1d":
        model = GLS(endog, exog, sigma=1 / weights)
        sigma = np.diag(1 / weights)
    else:
        sd = np.sqrt(1 / weights)
        sigma = 0.5 ** toeplitz(np.arange(nobs)) * np.outer(sd, sd)
        model = GLS(endog, exog, sigma=sigma)
    sigma_inv = np.linalg.inv(sigma)
    total = np.sum(1 / np.diag(sigma))
    expected = np.linalg.solve(
        exog.T @ sigma_inv @ exog + alpha * total * np.eye(3),
        exog.T @ sigma_inv @ endog,
    )
    res = model.fit_regularized(alpha=alpha, L1_wt=0)
    assert_allclose(res.params, expected, rtol=1e-10)


def test_regularized_refit():
    n = 100
    p = 5
    rs = np.random.RandomState(3132)
    xmat = rs.normal(size=(n, p))
    # covariates 0 and 2 matter
    yvec = xmat[:, 0] + xmat[:, 2] + rs.normal(size=n)
    model1 = OLS(yvec, xmat)
    result1 = model1.fit_regularized(alpha=2.0, L1_wt=0.5, refit=True)
    model2 = OLS(yvec, xmat[:, [0, 2]])
    result2 = model2.fit()
    ii = [0, 2]
    assert_allclose(result1.params[ii], result2.params)
    assert_allclose(result1.bse[ii], result2.bse)


def test_regularized_refit_pandas_and_list_start():
    # the refit results were not wrapped, so that the names of the pandas
    # data were lost, and a list start_params raised TypeError
    n = 100
    p = 5
    rs = np.random.RandomState(3132)
    names = [f"x{i}" for i in range(p)]
    xmat = pd.DataFrame(rs.normal(size=(n, p)), columns=names)
    # covariates 0 and 2 matter
    yvec = pd.Series(xmat["x0"] + xmat["x2"] + rs.normal(size=n), name="y")
    model = OLS(yvec, xmat)
    result = model.fit_regularized(alpha=2.0, L1_wt=0.5, refit=True)
    expected = OLS(yvec, xmat[["x0", "x2"]]).fit()
    assert isinstance(result.params, pd.Series)
    assert list(result.params.index) == names
    assert list(result.bse.index) == names
    assert_equal(np.flatnonzero(result.params), [0, 2])
    assert_allclose(result.params[["x0", "x2"]], expected.params, rtol=1e-10)
    assert_allclose(result.bse[["x0", "x2"]], expected.bse, rtol=1e-10)
    assert list(result.resid.index) == list(yvec.index)
    assert_allclose(result.resid, yvec - xmat @ result.params, rtol=1e-12)

    expected = model.fit_regularized(alpha=0.5, L1_wt=0.5)
    result = model.fit_regularized(alpha=0.5, L1_wt=0.5, start_params=[0] * p)
    assert_allclose(result.params, expected.params, rtol=1e-12)


def test_regularized_predict():
    # this also compares WLS with GLS
    n = 100
    p = 5
    rs = np.random.RandomState(3132)
    xmat = rs.normal(size=(n, p))
    yvec = xmat.sum(1) + rs.normal(size=n)
    wgt = rs.uniform(1, 2, n)
    model_wls = WLS(yvec, xmat, weights=wgt)
    # TODO: params is not the same in GLS if sigma=1 / wgt, i.e 1-dim, #7755
    model_gls1 = GLS(yvec, xmat, sigma=np.diag(1 / wgt))
    model_gls2 = GLS(yvec, xmat, sigma=1 / wgt)
    res = []
    for model1 in [model_wls, model_gls1, model_gls2]:
        result1 = model1.fit_regularized(alpha=20.0, L1_wt=0.5, refit=True)
        res.append(result1)
        params = result1.params
        fittedvalues = np.dot(xmat, params)
        pr = model1.predict(result1.params)
        assert_allclose(fittedvalues, pr)
        assert_allclose(result1.fittedvalues, pr)

        pr = result1.predict()
        assert_allclose(fittedvalues, pr)

    assert_allclose(res[0].model.wendog, res[1].model.wendog, rtol=1e-10)
    assert_allclose(res[0].model.wexog, res[1].model.wexog, rtol=1e-10)
    assert_allclose(res[0].fittedvalues, res[1].fittedvalues, rtol=1e-10)
    assert_allclose(res[0].params, res[1].params, rtol=1e-10)

    assert_allclose(res[0].model.wendog, res[2].model.wendog, rtol=1e-10)
    assert_allclose(res[0].model.wexog, res[2].model.wexog, rtol=1e-10)
    assert_allclose(res[0].fittedvalues, res[2].fittedvalues, rtol=1e-10)
    assert_allclose(res[0].params, res[2].params, rtol=1e-10)


def test_regularized_options():
    n = 100
    p = 5
    rs = np.random.RandomState(3132)
    xmat = rs.normal(size=(n, p))
    yvec = xmat.sum(1) + rs.normal(size=n)
    model1 = OLS(yvec - 1, xmat)
    result1 = model1.fit_regularized(alpha=1.0, L1_wt=0.5)
    model2 = OLS(yvec, xmat, offset=1)
    result2 = model2.fit_regularized(alpha=1.0, L1_wt=0.5, start_params=np.zeros(5))
    assert_allclose(result1.params, result2.params)


# Written by results/generate_results_regularized.R with glmnet. The rows
# "profile", for profile_scale=True, are not compared: the fits do not
# minimize the penalized profile likelihood
REGULARIZED_R = pd.read_csv(
    Path(__file__).parent / "results" / "regularized_r.csv",
    index_col=["name", "weighted", "offset", "L1_wt", "alpha"],
).drop("profile")


@pytest.mark.parametrize("case", list(REGULARIZED_R.index))
def test_fit_regularized_matches_glmnet(case):
    name, weighted, use_offset, L1_wt, alpha = case
    cur_dir = Path(__file__).resolve().parent
    data = np.loadtxt(cur_dir / "results" / "lasso_data.csv", delimiter=",")[:100]
    i = np.arange(1, 101)
    exog = data[:, 1:] / 100
    weights = 1.0 + (i - 1) % 4 if weighted else np.ones(100)
    offset = (i % 5 - 2) / 4 * use_offset
    # glmnet divides the L2 penalty by the scale of endog, which is one here
    endog = data[:, 0] / 200
    scale = np.sqrt(weights @ (endog - offset) ** 2 / weights.sum())
    endog = offset + (endog - offset) / scale
    if weighted:
        model = WLS(endog, exog, weights=weights)
    else:
        model = OLS(endog, exog, offset=offset if use_offset else None)

    expected = REGULARIZED_R.loc[case].to_numpy()
    if name == "sqrt_lasso":
        pytest.importorskip("cvxopt")
        res = model.fit_regularized(method="sqrt_lasso", alpha=alpha)
        # the conic solver stops at a tolerance of about 1e-7 for the objective
        assert_allclose(res.params, expected, atol=5e-5)
        return
    if name == "vector":
        alpha = alpha * np.array([0.5, 1, 0, 2, 1.5])
    kwds = {"maxiter": 500, "cnvrg_tol": 1e-13} if L1_wt > 0 else {}
    res = model.fit_regularized(alpha=alpha, L1_wt=L1_wt, **kwds)
    assert_allclose(res.params, expected, atol=1e-10)


def test_burg():
    rnd = np.random.RandomState(12345)
    e = rnd.randn(10001)
    y = e[1:] + 0.5 * e[:-1]
    # R, ar.burg
    expected = [
        [0.3909931],
        [0.4602607, -0.1771582],
        [0.47473245, -0.21475602, 0.08168813],
        [0.4787017, -0.2251910, 0.1047554, -0.0485900],
        [0.47975462, -0.22746106, 0.10963527, -0.05896347, 0.02167001],
    ]

    for i in range(1, 6):
        ar, _ = burg(y, i)
        assert_allclose(ar, expected[i - 1], atol=1e-6)
        as_nodemean, _ = burg(1 + y, i, False)
        assert np.all(ar != as_nodemean)


def test_burg_errors():
    with pytest.raises(ValueError):
        burg(np.ones((100, 2)))
    rs = np.random.RandomState(323211)
    with pytest.raises(ValueError):
        burg(rs.randn(100), 0)
    with pytest.raises(ValueError):
        burg(rs.randn(100), "apple")


@pytest.mark.parametrize(
    "order, expected",
    [
        (2.5, 2),
        (np.float64(3.7), 3),
        ("2", 2),
        pytest.param(b"2", 2, id="bytes"),
        (True, 1),
        (np.True_, 1),
    ],
)
def test_burg_order_not_integer_warns(order, expected):
    # int() truncated these silently; they warn now and raise after 0.18
    y = np.random.default_rng(31415).standard_normal(200)
    with pytest.warns(FutureWarning, match="TypeError after statsmodels 0.18"):
        ar, sigma2 = burg(y, order)
    assert len(ar) == expected
    # the same estimates as the truncated integer order
    ar_int, sigma2_int = burg(y, expected)
    assert_allclose(ar, ar_int, rtol=1e-12)
    assert_allclose(sigma2, sigma2_int, rtol=1e-12)


@pytest.mark.parametrize("order", [2.0, np.int64(2), np.float32(2.0)])
def test_burg_order_integer_like(order):
    y = np.random.default_rng(27182).standard_normal(200)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        ar, _ = burg(y, order)
    assert_allclose(ar, burg(y, 2)[0], rtol=1e-12)


@pytest.mark.parametrize("order", ["apple", "2.5"])
def test_burg_order_bad_str(order):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with pytest.raises(ValueError, match="order must be an integer"):
            burg(np.arange(10.0), order)


@pytest.mark.parametrize("order", [[2], None])
def test_burg_order_type_error(order):
    with pytest.raises(TypeError, match="order"):
        burg(np.arange(10.0), order)


@pytest.mark.skipif(not has_cvxopt, reason="sqrt_lasso requires cvxopt")
def test_sqrt_lasso():

    rs = np.random.RandomState(234923)

    # Based on the example in the Belloni paper
    n = 100
    p = 500
    ii = np.arange(p)
    cx = 0.5 ** np.abs(np.subtract.outer(ii, ii))
    cxr = np.linalg.cholesky(cx)

    x = np.dot(rs.normal(size=(n, p)), cxr.T)
    b = np.zeros(p)
    b[0:5] = [1, 1, 1, 1, 1]

    from scipy.stats.distributions import norm

    alpha = 1.1 * np.sqrt(n) * norm.ppf(1 - 0.05 / (2 * p))

    # Use very low noise level for a unit test
    y = np.dot(x, b) + 0.25 * rs.normal(size=n)

    # At low noise levels, the sqrt lasso should be around a
    # factor of 3 from the oracle without refit, and should
    # almost equal the oracle with refit.
    expected_oracle = {False: 3, True: 1}

    # Used for regression testing
    expected_params = {
        False: np.r_[0.87397122, 0.96051874, 0.9905915, 0.93868953, 0.90771773],
        True: np.r_[0.95114241, 1.0302987, 1.01723074, 0.97587343, 0.99846403],
    }

    for refit in False, True:

        rslt = OLS(y, x).fit_regularized(method="sqrt_lasso", alpha=alpha, refit=refit)
        err = rslt.params - b
        numer = np.sqrt(np.dot(err, np.dot(cx, err)))

        oracle = OLS(y, x[:, 0:5]).fit()
        oracle_err = np.zeros(p)
        oracle_err[0:5] = oracle.params - b[0:5]
        denom = np.sqrt(np.dot(oracle_err, np.dot(cx, oracle_err)))

        # Check performance relative to oracle, should be around
        assert_allclose(numer / denom, expected_oracle[refit], rtol=0.5, atol=0.1)

        # Regression test the parameters
        assert_allclose(rslt.params[0:5], expected_params[refit], rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("refit", [False, True])
def test_sqrt_lasso_optimality(refit):
    # The square root lasso minimizes ||y - X b|| / sqrt(n) + alpha / n * |b|_1.
    # At the minimum, g = sqrt(n) * X'r / (alpha * ||r||) with r = y - X b
    # equals sign(b_j) for the nonzero coefficients and is at most one in
    # absolute value for the others (subgradient optimality condition).
    pytest.importorskip("cvxopt")
    from scipy.stats import norm

    rng = np.random.default_rng(20261128)
    nobs, k_vars = 100, 8
    exog = rng.standard_normal((nobs, k_vars))
    beta = np.zeros(k_vars)
    beta[:3] = [2.0, -1.5, 1.0]
    endog = exog @ beta + 0.5 * rng.standard_normal(nobs)
    alpha = 1.1 * np.sqrt(nobs) * norm.ppf(1 - 0.05 / (2 * k_vars))

    res = OLS(endog, exog).fit_regularized(
        method="sqrt_lasso", alpha=alpha, refit=refit
    )
    params = np.asarray(res.params)
    if refit:
        # zero_tol keeps the coefficients of the true support, and the
        # refit is OLS on them
        selected = params != 0
        assert np.all(selected[beta != 0])
        expected = np.linalg.lstsq(exog[:, selected], endog, rcond=None)[0]
        assert_allclose(params[selected], expected, rtol=1e-10)
    else:
        # the conic solver stops at a tolerance of about 1e-7, so the
        # coefficients outside the support are small but not zero
        active = np.abs(params) > 1e-6
        assert_equal(active, beta != 0)
        resid = endog - exog @ params
        g = np.sqrt(nobs) * exog.T @ resid / (alpha * np.linalg.norm(resid))
        # atol: g is computed from parameters with the solver's tolerance
        assert_allclose(g[active], np.sign(params[active]), atol=1e-4)
        assert np.all(np.abs(g[~active]) < 1)


def _sqrt_lasso_data(seed):
    rng = np.random.default_rng(seed)
    nobs, k_vars = 100, 6
    exog = rng.standard_normal((nobs, k_vars))
    beta = np.array([2.0, -1.5, 1.0, 0.0, 0.0, 0.0])
    endog = exog @ beta + 0.5 * rng.standard_normal(nobs)
    return endog, exog, beta


@pytest.mark.parametrize("model", ["wls", "gls_1d", "gls_2d"])
def test_sqrt_lasso_weights_scale_invariant(model):
    # The weighted square root lasso minimizes
    # sqrt(sum(w r**2) / sum(w)) + alpha / n * |b|_1, so constant weights
    # give the OLS fit whatever their value. alpha was scaled by mean(w), as
    # for the elastic net, so a weight of 4 changed the fit.
    pytest.importorskip("cvxopt")
    endog, exog, _ = _sqrt_lasso_data(20261210)
    nobs = endog.shape[0]
    alpha = 20.0
    res_ols = OLS(endog, exog).fit_regularized(method="sqrt_lasso", alpha=alpha)
    if model == "wls":
        mod = WLS(endog, exog, weights=4.0)
    elif model == "gls_1d":
        mod = GLS(endog, exog, sigma=np.full(nobs, 0.25))
    else:
        mod = GLS(endog, exog, sigma=0.25 * np.eye(nobs))
    res = mod.fit_regularized(method="sqrt_lasso", alpha=alpha)
    # The fits agree to the accuracy of the conic solver (about 2e-5 relative
    # on Linux), the old scaling of alpha changed them by about 10%. atol for
    # the coefficients that are zero up to the solver's tolerance
    assert_allclose(res.params, res_ols.params, rtol=1e-3, atol=1e-5)


def test_sqrt_lasso_wls_optimality():
    # At the minimum of sqrt(sum(w r**2) / sum(w)) + alpha / n * |b|_1,
    # g = n X'Wr / (alpha sqrt(sum(w)) ||W^(1/2) r||) is sign(b_j) for the
    # nonzero coefficients and at most one in absolute value otherwise
    pytest.importorskip("cvxopt")
    endog, exog, beta = _sqrt_lasso_data(20261211)
    nobs = endog.shape[0]
    rng = np.random.default_rng(20261212)
    weights = rng.uniform(0.5, 4.0, nobs)
    alpha = 15.0
    res = WLS(endog, exog, weights=weights).fit_regularized(
        method="sqrt_lasso", alpha=alpha
    )
    params = np.asarray(res.params)
    active = np.abs(params) > 1e-6
    assert_equal(active, beta != 0)
    resid = endog - exog @ params
    g = nobs * exog.T @ (weights * resid)
    g /= alpha * np.sqrt(weights.sum()) * np.sqrt(weights @ resid**2)
    # atol: g is computed from parameters with the solver's tolerance (off by
    # about 2e-4 on Linux); with the old scaling of alpha g was about 1.5
    assert_allclose(g[active], np.sign(params[active]), atol=1e-3)
    assert np.all(np.abs(g[~active]) < 1)


def test_sqrt_lasso_vector_alpha():
    # With a penalty weight alpha_j for each coefficient, the minimum of
    # ||r|| / sqrt(n) + sum_j alpha_j |b_j| / n has
    # h = sqrt(n) X'r / ||r|| equal to alpha_j sign(b_j) for the nonzero
    # coefficients and at most alpha_j in absolute value for the others. A
    # coefficient with alpha_j = 0 is not penalized. A vector alpha raised.
    pytest.importorskip("cvxopt")
    endog, exog, beta = _sqrt_lasso_data(20261213)
    nobs = endog.shape[0]
    alpha = np.array([0.0, 20.0, 20.0, 20.0, 20.0, 1000.0])
    res = OLS(endog, exog).fit_regularized(method="sqrt_lasso", alpha=alpha)
    params = np.asarray(res.params)
    active = np.abs(params) > 1e-6
    assert_equal(active, beta != 0)
    resid = endog - exog @ params
    h = np.sqrt(nobs) * exog.T @ resid / np.linalg.norm(resid)
    # atol: h is computed from parameters with the solver's tolerance
    assert_allclose(h[active], alpha[active] * np.sign(params[active]), atol=1e-3)
    assert np.all(np.abs(h[~active]) < alpha[~active])
    # a scalar alpha is the vector with equal elements
    res_scalar = OLS(endog, exog).fit_regularized(method="sqrt_lasso", alpha=20.0)
    res_vector = OLS(endog, exog).fit_regularized(
        method="sqrt_lasso", alpha=np.full(6, 20.0)
    )
    assert_allclose(res_vector.params, res_scalar.params, rtol=1e-8, atol=1e-10)


@pytest.mark.skipif(has_cvxopt, reason="checks the error raised without cvxopt")
def test_sqrt_lasso_requires_cvxopt():
    rng = np.random.default_rng(20261129)
    exog = rng.standard_normal((20, 2))
    endog = exog.sum(1) + rng.standard_normal(20)
    with pytest.raises(ValueError, match="requires the cvxopt module"):
        OLS(endog, exog).fit_regularized(method="sqrt_lasso", alpha=1.0)


def test_bool_regressor():
    rs = np.random.RandomState(3232127)
    exog = rs.randint(0, 2, size=(100, 2)).astype(bool)
    endog = rs.standard_normal(100)
    bool_res = OLS(endog, exog).fit()
    res = OLS(endog, exog.astype(np.double)).fit()
    assert_allclose(bool_res.params, res.params)


def test_ols_constant():
    rs = np.random.RandomState(323219)
    y = rs.standard_normal(200)
    x = np.ones((200, 1))
    res = OLS(y, x).fit()
    with warnings.catch_warnings(record=True) as recording:
        assert np.isnan(res.fvalue)
        assert np.isnan(res.f_pvalue)
    assert len(recording) == 0


@pytest.mark.parametrize("missing", ["none", "drop"])
def test_ols_weights_raises(missing):
    # OLS warned since 0.13.0 that weights are ignored and that an exception
    # would be raised; WLS is the model for weighted least squares
    rng = np.random.default_rng(20261128)
    nobs = 30
    exog = add_constant(rng.standard_normal((nobs, 2)))
    endog = exog @ [1.0, 0.5, -0.5] + rng.standard_normal(nobs)
    weights = rng.uniform(0.2, 5.0, nobs)
    if missing == "drop":
        weights[3] = np.nan
    with pytest.raises(ValueError, match="Weights are not supported in OLS"):
        OLS(endog, exog, weights=weights, missing=missing)
    data = pd.DataFrame({"y": endog, "x": exog[:, 1]})
    with pytest.raises(ValueError, match="Weights are not supported in OLS"):
        OLS.from_formula("y ~ x", data, weights=weights, missing=missing)

    # without weights, OLS has unit weights that are not an init keyword
    model = OLS(endog, exog, missing=missing)
    assert_allclose(model.weights, np.ones(nobs))
    assert "weights" not in model._get_init_kwds()
    res_wls = WLS(endog, exog, weights=np.ones(nobs)).fit()
    assert_allclose(model.fit().params, res_wls.params, rtol=1e-12)


def test_summary_no_constant():
    rs = np.random.RandomState(0)
    x = rs.standard_normal((100, 2))
    y = rs.standard_normal(100)
    summary = OLS(y, x).fit().summary()
    assert "R² is computed " in summary.as_text()


def test_condition_number():
    rs = np.random.RandomState(323218)
    y = rs.standard_normal(100)
    x = rs.standard_normal((100, 1))
    x = x + rs.standard_normal((100, 5))
    res = OLS(y, x).fit()
    assert_allclose(res.condition_number, np.sqrt(np.linalg.cond(x.T @ x)))
    assert_allclose(res.condition_number, np.linalg.cond(x))


@pytest.mark.parametrize("method", ["pinv", "qr"])
@pytest.mark.parametrize("weighted", [False, True])
def test_eigenvals_fewer_obs_than_params(method, weighted):
    # X'X of an n x k design with n < k has k - n zero eigenvalues; the thin
    # SVD only gave the n nonzero ones, so condition_number was finite
    rng = np.random.default_rng(20261203)
    nobs, k = 6, 9
    x = rng.standard_normal((nobs, k))
    y = rng.standard_normal(nobs)
    w = rng.uniform(0.5, 2.0, nobs) if weighted else np.ones(nobs)
    with pytest.warns(SingularMatrixWarning):
        res = WLS(y, x, weights=w).fit(method=method)
    wx = np.sqrt(w)[:, None] * x
    expected = np.sort(np.linalg.eigvalsh(wx.T @ wx))[::-1]
    assert res.eigenvals.shape == (k,)
    assert_allclose(res.eigenvals[:nobs], expected[:nobs], rtol=1e-10)
    # the remaining ones are exactly zero; eigvalsh gives rounding noise
    assert_equal(res.eigenvals[nobs:], np.zeros(k - nobs))
    assert_allclose(expected[nobs:], 0, atol=1e-12 * expected[0])
    assert res.condition_number == np.inf


def test_condition_number_nonpositive_eigval():
    # GH 9653
    rs = np.random.RandomState(323218)
    y = rs.standard_normal(100)
    x = rs.standard_normal((100, 1))
    x = x + rs.standard_normal((100, 5))
    res = OLS(y, x).fit()
    for smallest_eigval in (0.0, -1e-12):
        eigvals = res.eigenvals.copy()
        eigvals[-1] = smallest_eigval
        res._cache["eigenvals"] = eigvals
        assert res.condition_number == np.inf
        del res._cache["condition_number"]
    del res._cache["eigenvals"]


def test_slim_summary():
    rs = np.random.RandomState(323217)
    y = rs.standard_normal(100)
    x = rs.standard_normal((100, 1))
    x = x + rs.standard_normal((100, 5))
    res = OLS(y, x).fit()
    import copy

    summ = copy.deepcopy(res.summary())
    slim_summ = copy.deepcopy(res.summary(slim=True))
    assert len(summ.tables) == 3
    assert len(slim_summ.tables) == 2
    assert summ.tables[0].as_text() != slim_summ.tables[0].as_text()
    assert slim_summ.tables[1].as_text() == summ.tables[1].as_text()


def _summary_notes_case(case):
    rng = np.random.default_rng(35)
    if case == "rank_deficient":
        # fewer observations than regressors (20 for scipy's kurtosistest)
        x = add_constant(rng.standard_normal((20, 21)))
        y = rng.standard_normal(20)
        with pytest.warns(SingularMatrixWarning):
            return OLS(y, x).fit()
    elif case == "collinear":
        # a duplicated column: X'X is singular
        x = add_constant(rng.standard_normal((30, 2)))
        x = np.column_stack([x, x[:, 1]])
        y = x[:, :3] @ [1.0, 0.5, 0.2] + rng.standard_normal(30)
        with pytest.warns(SingularMatrixWarning):
            return OLS(y, x).fit()
    else:
        x = add_constant(rng.standard_normal((30, 2)))
        y = x @ [1.0, 0.5, 0.2] + rng.standard_normal(30)
        if case == "no_constant":
            x = x[:, 1:]
        elif case == "ill_conditioned":
            x[:, 1] *= 1e4
    return OLS(y, x).fit()


_SUMMARY_NOTES = {
    "no_constant": ["R² is computed without centering"],
    "rank_deficient": [
        "The input rank is higher than the number of observations.",
        "The smallest eigenvalue is",
    ],
    "collinear": ["The smallest eigenvalue is"],
    "ill_conditioned": ["The condition number is large"],
    "plain": [],
}
_ALL_NOTES = sorted({n for notes in _SUMMARY_NOTES.values() for n in notes})


@pytest.mark.parametrize("case", list(_SUMMARY_NOTES))
@pytest.mark.parametrize("method", ["summary", "summary2"])
def test_summary_notes(case, method):
    res = _summary_notes_case(case)
    if case == "rank_deficient":
        # df_resid == 0: rsquared_adj divides by zero (and multiplies inf by 0).
        # WASM has no floating-point exceptions, so it does not warn there.
        warns = (
            contextlib.nullcontext()
            if PYTHON_IMPL_WASM
            else pytest.warns(RuntimeWarning)
        )
        with warns:
            smry = getattr(res, method)()
    else:
        smry = getattr(res, method)()
    extra_txt = smry.extra_txt
    if method == "summary2":
        # summary2 keeps a list of lines, summary a single string
        extra_txt = " ".join(extra_txt)
    notes = " ".join(extra_txt.split())
    assert "Standard Errors assume that the covariance matrix" in notes
    for note in _ALL_NOTES:
        assert (note in notes) is (note in _SUMMARY_NOTES[case])
    if case == "collinear":
        # the smallest eigenvalue of X'X is numerically zero
        assert np.linalg.eigvalsh(res.model.exog.T @ res.model.exog)[0] < 1e-10
    if case == "ill_conditioned":
        assert np.linalg.cond(res.model.exog) > 1000


def test_summary_title():
    res = _summary_notes_case("plain")
    smry = res.summary(title="My Title")
    assert smry.tables[0].title == "My Title"
    assert res.summary().tables[0].title == "OLS Regression Results"


@pytest.mark.parametrize("case", ["no_constant", "collinear", "ill_conditioned"])
def test_summary2_notes_no_space_runs(case):
    # backslash continuations left runs of 16 spaces inside the notes
    res = _summary_notes_case(case)
    notes = res.summary2().extra_txt
    assert notes[0] == "Notes:"
    assert len(notes) == 3
    for line in notes:
        assert "  " not in line
    # the same notes as summary, which wraps them over two lines
    text = " ".join(res.summary().extra_txt.split())
    assert " ".join(notes) == text


@pytest.mark.parametrize("use_const", [True, False])
def test_summary2_values(use_const):
    from scipy import stats

    rng = np.random.default_rng(36)
    x = add_constant(rng.standard_normal((50, 2)))
    y = x @ [1.0, 0.5, 0.2] + rng.standard_normal(50)
    if not use_const:
        x = x[:, 1:]
    res = OLS(y, x).fit()
    xname = ["c", "a", "b"][-x.shape[1]:]
    smry = res.summary2(
        yname="yy", xname=xname, title="Title", alpha=0.1, float_format="%.6f"
    )
    assert smry.title == "Title"
    params = smry.tables[1]
    assert list(params.index) == xname
    beta = np.linalg.lstsq(x, y, rcond=None)[0]
    assert_allclose(params["Coef."].to_numpy(dtype=float), beta, rtol=1e-10)
    # 90% interval for alpha=0.1
    half = student_t.ppf(0.95, res.df_resid) * res.bse
    assert_allclose(params["[0.05"].to_numpy(dtype=float), beta - half, rtol=1e-10)
    assert_allclose(params["0.95]"].to_numpy(dtype=float), beta + half, rtol=1e-10)

    diag = smry.tables[2].to_numpy()
    values = dict(zip(diag[:, 0], diag[:, 1], strict=True))
    values.update(zip(diag[:, 2], diag[:, 3], strict=True))
    resid = y - x @ beta
    jb = stats.jarque_bera(resid)
    omni = stats.normaltest(resid)
    expected = {
        "Omnibus:": f"{omni.statistic:.3f}",
        "Prob(Omnibus):": f"{omni.pvalue:.3f}",
        "Skew:": f"{stats.skew(resid):.3f}",
        "Kurtosis:": f"{stats.kurtosis(resid, fisher=False):.3f}",
        "Durbin-Watson:": f"{np.sum(np.diff(resid) ** 2) / (resid @ resid):.3f}",
        "Jarque-Bera (JB):": f"{jb.statistic:.3f}",
        "Prob(JB):": f"{jb.pvalue:.3f}",
        "Condition No.:": f"{np.linalg.cond(x):.0f}",
    }
    for key, value in expected.items():
        assert values[key] == value


def _outlier_test_data(use_pandas):
    rng = np.random.default_rng(37)
    nobs = 30
    x = add_constant(rng.standard_normal((nobs, 2)))
    y = x @ [1.0, 0.5, 0.2] + rng.standard_normal(nobs)
    y[3] += 6.0
    if use_pandas:
        index = pd.Index([f"r{i}" for i in range(nobs)])
        x = pd.DataFrame(x, index=index, columns=["const", "a", "b"])
        y = pd.Series(y, index=index, name="y")
    return OLS(y, x).fit()


def _external_studentized(res):
    # closed form: t_i = e_i / sqrt(s_(i)^2 (1 - h_i)) with the leave-one-out
    # variance s_(i)^2 = (ssr - e_i^2 / (1 - h_i)) / (n - k - 1)
    x = np.asarray(res.model.exog)
    e = np.asarray(res.model.endog) - x @ np.linalg.lstsq(x, res.model.endog)[0]
    nobs, k = x.shape
    h = np.einsum("ij,ji->i", x, np.linalg.solve(x.T @ x, x.T))
    s2_i = (e @ e - e**2 / (1 - h)) / (nobs - k - 1)
    return e / np.sqrt(s2_i * (1 - h)), h, e


@pytest.mark.parametrize("use_pandas", [False, True])
def test_outlier_test_closed_form(use_pandas):
    res = _outlier_test_data(use_pandas)
    tstat, _, _ = _external_studentized(res)
    nobs = tstat.shape[0]
    df = res.df_resid - 1
    unadj = 2 * student_t.sf(np.abs(tstat), df)
    bonf = np.minimum(nobs * unadj, 1)
    out = res.outlier_test()
    if use_pandas:
        assert isinstance(out, pd.DataFrame)
        assert list(out.columns) == ["student_resid", "unadj_p", "bonf(p)"]
        assert list(out.index) == [f"r{i}" for i in range(nobs)]
        out = out.to_numpy()
    else:
        assert isinstance(out, np.ndarray)
    assert_allclose(out, np.column_stack([tstat, unadj, bonf]), rtol=1e-10)

    # Holm step-down: p_(j) * (n - j + 1), cumulative maximum, capped at 1
    order = np.argsort(unadj)
    adj = np.minimum(np.maximum.accumulate(unadj[order] * (nobs - np.arange(nobs))), 1)
    holm = np.empty(nobs)
    holm[order] = adj
    out = res.outlier_test(method="holm", labels=np.arange(nobs), order=True)
    expected_order = np.argsort(-np.abs(tstat))
    assert_equal(out.index.to_numpy(), expected_order)
    assert_allclose(out.iloc[:, 2], holm[expected_order], rtol=1e-10)

    out = res.outlier_test(cutoff=0.05)
    assert len(out) == 1
    assert_allclose(np.asarray(out)[0, 0], tstat[3], rtol=1e-10)


def test_get_influence_closed_form():
    res = _outlier_test_data(False)
    tstat, h, e = _external_studentized(res)
    nobs, k = res.model.exog.shape
    s2 = e @ e / (nobs - k)
    infl = res.get_influence()
    assert_allclose(infl.hat_matrix_diag, h, rtol=1e-10)
    assert_allclose(infl.resid_studentized_external, tstat, rtol=1e-10)
    cooks = e**2 / (k * s2) * h / (1 - h) ** 2
    assert_allclose(infl.cooks_distance[0], cooks, rtol=1e-10)


@pytest.mark.parametrize("method", ["pinv", "qr"])
def test_fit_attributes_reset_on_initialize(method):
    # GH#9880
    data = longley.load()
    exog = add_constant(np.asarray(data.exog), prepend=False)
    endog = np.asarray(data.endog)
    rs = np.random.RandomState(12345)
    w1, w2 = rs.uniform(0.5, 2.0, size=(2, endog.shape[0]))
    fit_attrs = [
        "pinv_wexog", "normalized_cov_params", "rank",
        "wexog_singular_values", "effects",
    ]

    mod = WLS(endog, exog, weights=w1)
    assert all(getattr(mod, attr) is None for attr in fit_attrs)
    mod.fit(method=method)
    assert mod.pinv_wexog is not None
    assert mod.normalized_cov_params is not None
    assert (mod.effects is None) == (method == "pinv")

    mod.weights = w2
    mod.initialize()
    assert all(getattr(mod, attr) is None for attr in fit_attrs)
    res = mod.fit(method=method)
    expected = WLS(endog, exog, weights=w2).fit(method=method)
    assert_allclose(res.params, expected.params)
    assert_allclose(res.bse, expected.bse)


@pytest.mark.parametrize("model_class", [OLS, WLS, GLS, GLSAR])
@pytest.mark.parametrize("use_pandas", [False, True])
def test_multicolumn_endog_future_warning(model_class, use_pandas):
    rng = np.random.default_rng(20261209)
    exog = add_constant(rng.standard_normal(25))
    endog = exog @ np.array([[1.0, -1.0], [0.5, 2.0]]) + rng.standard_normal(
        (25, 2)
    )
    if use_pandas:
        endog = pd.DataFrame(endog, columns=["y1", "y2"])
    msg = "endog with more than one column is deprecated"
    with pytest.warns(FutureWarning, match=msg) as record:
        model = model_class(endog, exog)
    # the warning points to the caller
    assert record[0].filename == __file__
    if model_class is not GLSAR:
        # the parameters are those of one regression per column
        params = np.asarray(model.fit().params)
        for j in range(2):
            expected = np.linalg.lstsq(exog, np.asarray(endog)[:, j], rcond=None)[0]
            assert_allclose(params[:, j], expected, rtol=1e-10)

    # a single column is a 1-d endog, without a warning
    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        model = model_class(np.asarray(endog)[:, :1], exog)
    assert model.endog.shape == (25,)


def test_ols_offset_and_score_cache():
    # GH#9880
    data = longley.load()
    exog = add_constant(np.asarray(data.exog), prepend=False)
    endog = np.asarray(data.endog)

    assert OLS(endog, exog).offset is None
    offset = np.ones_like(endog)
    mod = OLS(endog, exog, offset=offset)
    assert_allclose(mod.offset, offset)

    assert mod._wexog_xprod is None
    mod.score(np.zeros(exog.shape[1]))
    assert mod._wexog_xprod is not None
    mod.initialize()
    assert mod._wexog_xprod is None


@pytest.mark.parametrize("scalar_offset", [False, True])
def test_ols_offset_fit_predict(scalar_offset):
    # The model with an offset is endog = offset + exog @ params + error, as
    # in GLM: every result equals that of the regression of endog - offset,
    # with the offset added to the fitted values and in-sample predictions
    rng = np.random.default_rng(5)
    nobs = 40
    exog = add_constant(rng.standard_normal(nobs))
    offset = 1.5 if scalar_offset else rng.standard_normal(nobs)
    endog = exog @ [0.7, 0.3] + offset + rng.standard_normal(nobs)
    model = OLS(endog, exog, offset=offset)
    res = model.fit()
    res_ref = OLS(endog - offset, exog).fit()
    offset_vec = np.broadcast_to(offset, (nobs,))
    glm_params = np.linalg.lstsq(exog, endog - offset_vec, rcond=None)[0]

    assert_allclose(res.params, glm_params, rtol=1e-12)
    assert_allclose(res.bse, res_ref.bse, rtol=1e-12)
    assert_allclose(res.resid, endog - offset_vec - exog @ glm_params, rtol=1e-12)
    assert_allclose(res.fittedvalues, exog @ glm_params + offset_vec, rtol=1e-12)
    assert_allclose(res.resid + res.fittedvalues, endog, rtol=1e-12)
    assert_allclose(res.ssr, res_ref.ssr, rtol=1e-12)
    for name in ("centered_tss", "uncentered_tss", "ess", "rsquared", "fvalue"):
        assert_allclose(getattr(res, name), getattr(res_ref, name), rtol=1e-12)
    # llf from loglike, score and Hessian agree with the fit
    assert_allclose(res.llf, res_ref.llf, rtol=1e-12)
    assert_allclose(model.loglike(res.params), res.llf, rtol=1e-12)
    assert_allclose(model.score(res.params), np.zeros(2), atol=1e-8)
    assert_allclose(
        model.hessian(res.params), res_ref.model.hessian(res.params), rtol=1e-12
    )

    # predict adds the offset of the model only without exog
    assert_allclose(model.predict(res.params), res.fittedvalues, rtol=1e-12)
    assert_allclose(res.predict(), res.fittedvalues, rtol=1e-12)
    exog_new = exog[:3] + 1
    assert_allclose(model.predict(res.params, exog_new), exog_new @ glm_params,
                    rtol=1e-12)
    offset_new = np.array([1.0, -1.0, 2.0])
    assert_allclose(model.predict(res.params, exog_new, offset=offset_new),
                    exog_new @ glm_params + offset_new, rtol=1e-12)
    pred = res.get_prediction()
    assert_allclose(pred.predicted_mean, res.fittedvalues, rtol=1e-12)
    assert_allclose(pred.se_obs, res_ref.get_prediction().se_obs, rtol=1e-12)
    pred = res.get_prediction(exog_new, pred_kwds={"offset": offset_new})
    assert_allclose(pred.predicted_mean, exog_new @ glm_params + offset_new,
                    rtol=1e-12)

    # ridge, scalar and vector penalty, and the elastic net
    for alpha in (0.1, np.array([0.0, 0.2])):
        res_ridge = model.fit_regularized(alpha=alpha, L1_wt=0)
        ref_ridge = OLS(endog - offset, exog).fit_regularized(alpha=alpha, L1_wt=0)
        assert_allclose(res_ridge.params, ref_ridge.params, rtol=1e-12)
    # with alpha = 0 the elastic net is the least squares fit
    res_enet = model.fit_regularized(alpha=0.0, L1_wt=0.5)
    assert_allclose(res_enet.params, glm_params, rtol=1e-6)


def test_ols_offset_missing_and_shape():
    rng = np.random.default_rng(6)
    nobs = 20
    exog = add_constant(rng.standard_normal(nobs))
    offset = rng.standard_normal(nobs)
    endog = exog @ [0.7, 0.3] + offset + rng.standard_normal(nobs)
    endog[4] = np.nan
    res = OLS(endog, exog, offset=offset, missing="drop").fit()
    keep = ~np.isnan(endog)
    res_ref = OLS(endog[keep] - offset[keep], exog[keep]).fit()
    assert_allclose(res.params, res_ref.params, rtol=1e-12)
    assert_allclose(res.fittedvalues, res_ref.fittedvalues + offset[keep],
                    rtol=1e-12)
    with pytest.raises(ValueError, match="offset must be a scalar or 1-d"):
        OLS(endog[keep], exog[keep], offset=np.ones((keep.sum(), 2)))


@pytest.mark.parametrize("refit", [False, True])
def test_ols_offset_sqrt_lasso(refit):
    # the square root lasso is fit on endog - offset
    pytest.importorskip("cvxopt")
    rng = np.random.default_rng(7)
    nobs = 60
    exog = rng.standard_normal((nobs, 4))
    offset = 2.0 + rng.standard_normal(nobs)
    endog = exog @ [1.0, -1.0, 0.0, 0.0] + offset + 0.3 * rng.standard_normal(nobs)
    res = OLS(endog, exog, offset=offset).fit_regularized(
        method="sqrt_lasso", alpha=10.0, refit=refit
    )
    res_ref = OLS(endog - offset, exog).fit_regularized(
        method="sqrt_lasso", alpha=10.0, refit=refit
    )
    assert_allclose(res.params, res_ref.params, rtol=1e-8, atol=1e-10)
    assert np.all(np.asarray(res.params)[:2] != 0)


def test_ols_subclass_extra_kwargs():
    # OLS warns about keyword arguments it does not use, a subclass may use
    # them: they are stored as attributes of the model without a warning
    class OLSWithExtra(OLS):
        pass

    data = longley.load()
    exog = add_constant(np.asarray(data.exog), prepend=False)
    endog = np.asarray(data.endog)
    extra = np.arange(endog.shape[0], dtype=float)
    with pytest.warns(ValueWarning, match=r"unknown kwargs \['extra'\]"):
        OLS(endog, exog, extra=extra)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        mod = OLSWithExtra(endog, exog, extra=extra)
    assert_equal(mod.extra, extra)
    assert_allclose(mod.fit().params, OLS(endog, exog).fit().params, rtol=1e-12)


def _make_old_pickle_models():
    rng = np.random.default_rng(20261025)
    nobs = 40
    exog = add_constant(rng.standard_normal((nobs, 2)))
    endog = exog @ [1.0, 0.5, -0.3] + rng.standard_normal(nobs)
    weights = rng.uniform(0.5, 2.0, nobs)
    sigma = 0.4 ** np.abs(np.subtract.outer(np.arange(nobs), np.arange(nobs)))
    return {
        "OLS": lambda: OLS(endog, exog),
        "WLS": lambda: WLS(endog, exog, weights=weights),
        "GLS": lambda: GLS(endog, exog, sigma=sigma),
        "GLSAR": lambda: GLSAR(endog, exog, rho=1),
    }


def _summary_cells(res):
    """Cells of the tables of summary, without the date and time of the call"""
    rows = []
    for table in res.summary().tables:
        for row in table.data:
            cells = [str(cell) for cell in row]
            if cells[0].strip() in ("Date:", "Time:"):
                cells[1] = ""
            rows.append(cells)
    return rows


@pytest.mark.parametrize("name", ["OLS", "WLS", "GLS", "GLSAR"])
@pytest.mark.parametrize("pickle_results", [True, False])
def test_unpickle_without_default_attributes(name, pickle_results):
    # GH#9880 releases before the attributes were initialized in __init__ did
    # not store them, and unpickling never goes through __init__. Mimic these
    # pickles by dropping the attributes that were not set at the time.
    make = _make_old_pickle_models()[name]
    new_attrs = [
        "weights", "sigma", "offset", "_wendog_xprod", "_wexog_xprod",
        "_wexog_x_wendog",
    ]
    mod = make()
    res = mod.fit()
    for attr in new_attrs:
        # only drop attributes that are unset, WLS needs its weights
        if attr in vars(mod) and vars(mod)[attr] is None:
            del vars(mod)[attr]
    assert any(attr not in vars(mod) for attr in new_attrs)

    obj = pickle.loads(pickle.dumps(res if pickle_results else mod))
    old_res = obj if pickle_results else obj.fit()
    old_mod = old_res.model

    expected = make().fit()
    params = expected.params
    for attr in ["rsquared", "rsquared_adj", "fvalue", "f_pvalue",
                 "centered_tss", "llf", "aic", "bic"]:
        assert_allclose(getattr(old_res, attr), getattr(expected, attr))
    # The header of the summary holds the date and time of the call, and the
    # two models are created at different times, so compare all other cells.
    assert _summary_cells(old_res) == _summary_cells(expected)

    exp_mod = expected.model
    assert_allclose(old_mod.loglike(params), exp_mod.loglike(params))
    if name == "OLS":
        assert_allclose(old_mod.score(params), exp_mod.score(params))
        assert_allclose(old_mod.hessian(params), exp_mod.hessian(params))


def test_iterative_fit_repeated_call_glsar():
    # GH#9880 repeated calls start from the current rho. Without a
    # convergence stop, 2 + 2 iterations are the same as 3 iterations.
    rng = np.random.default_rng(3293829)
    nobs = 80
    exog = add_constant(rng.standard_normal((nobs, 2)))
    u = np.zeros(nobs)
    e = rng.standard_normal(nobs)
    for i in range(1, nobs):
        u[i] = 0.6 * u[i - 1] + e[i]
    endog = exog @ [1.0, 0.5, -0.3] + u

    mod = GLSAR(endog, exog, rho=1)
    res_a = mod.iterative_fit(2, rtol=0)
    res_b = mod.iterative_fit(2, rtol=0)
    expected = GLSAR(endog, exog, rho=1).iterative_fit(3, rtol=0)
    assert not np.allclose(res_a.params, res_b.params, rtol=1e-10, atol=0)
    assert_allclose(res_b.params, expected.params)
    assert_allclose(res_b.bse, expected.bse)
    assert_allclose(mod.pinv_wexog, np.linalg.pinv(mod.wexog))


def test_iterative_fit_repeated_call_glshet():
    # GH#9880 repeated calls start from the current weights, so 2 + 2
    # iterations are the same as 3 iterations on a fresh model.
    from statsmodels.regression.feasible_gls import GLSHet

    rng = np.random.default_rng(12345)
    nobs = 200
    x = rng.uniform(0.5, 3, nobs)
    exog = add_constant(x)
    exog_var = add_constant(x**2)
    endog = exog @ [1.0, 2.0] + np.sqrt(0.2 + x**2) * rng.standard_normal(nobs)

    def make():
        with pytest.warns(FutureWarning, match="GLSHet is deprecated"):
            return GLSHet(endog, exog, exog_var=exog_var)

    mod = make()
    res_a = mod.iterative_fit(2)
    res_b = mod.iterative_fit(2)
    expected = make().iterative_fit(3)
    assert not np.allclose(res_a.params, res_b.params, rtol=1e-10, atol=0)
    assert_allclose(res_b.params, expected.params)
    assert_allclose(res_b.bse, expected.bse)
    assert_allclose(mod.pinv_wexog, np.linalg.pinv(mod.wexog))
    # a single iteration is WLS with the given (unit) weights
    res_wls = WLS(endog, exog, weights=np.ones(nobs)).fit()
    assert_allclose(make().iterative_fit(1).params, res_wls.params)


def _lstsq_weighted(endog, exog, weights):
    sqrt_w = np.sqrt(weights)
    return np.linalg.lstsq(exog * sqrt_w[:, None], endog * sqrt_w, rcond=None)[0]


@pytest.mark.parametrize("use_link", [False, True])
def test_glshet_weights_and_link(use_link):
    # Two steps of GLSHet.iterative_fit written out: WLS with the given
    # weights, OLS of link(resid**2) on exog_var, then WLS with the weights
    # 1 / link.inverse(fitted values), divided by their maximum and clipped
    from statsmodels.genmod.families import links
    from statsmodels.regression.feasible_gls import GLSHet

    rng = np.random.default_rng(271828)
    nobs = 150
    x = rng.uniform(0.5, 3, nobs)
    exog = add_constant(x)
    exog_var = add_constant(x**2)
    endog = exog @ [1.0, 2.0] + np.sqrt(0.2 + x**2) * rng.standard_normal(nobs)
    weights = rng.uniform(0.5, 2.0, nobs)
    if use_link:
        link, transform, inverse = links.Log(), np.log, np.exp
    else:
        link = None

        def transform(value):
            return value

        inverse = transform
    with pytest.warns(FutureWarning, match="GLSHet is deprecated"):
        mod = GLSHet(endog, exog, exog_var=exog_var, weights=weights, link=link)
    res = mod.iterative_fit(2)

    params_first = _lstsq_weighted(endog, exog, weights)
    resid2 = (endog - exog @ params_first) ** 2
    gamma = np.linalg.lstsq(exog_var, transform(resid2), rcond=None)[0]
    new_weights = 1 / inverse(exog_var @ gamma)
    new_weights = np.maximum(new_weights / new_weights.max(), 1e-14)
    assert_allclose(mod.history["self_params"][0], params_first, rtol=1e-10)
    assert_allclose(res.results_residual_regression.params, gamma, rtol=1e-10)
    assert_allclose(res.model.weights, new_weights, rtol=1e-10)
    assert_allclose(
        res.params, _lstsq_weighted(endog, exog, new_weights), rtol=1e-10
    )


@pytest.mark.thread_unsafe(reason="Issues and checks warnings")
@pytest.mark.parametrize("use_link", [False, True])
@pytest.mark.parametrize("pandas_data", ["endog", "all"])
def test_glshet_iterative_fit_pandas(use_link, pandas_data):
    # with a pandas endog the updated weights were a Series, and whitening
    # them raised "Multi-dimensional indexing ... is no longer supported"
    from statsmodels.genmod.families import links
    from statsmodels.regression.feasible_gls import GLSHet

    rng = np.random.default_rng(0)
    nobs = 100
    z = rng.uniform(1, 3, nobs)
    exog = add_constant(rng.standard_normal(nobs))
    exog_var = add_constant(z)
    endog = exog @ [1.0, 0.5] + rng.standard_normal(nobs) * z
    link = links.Log() if use_link else None
    with pytest.warns(FutureWarning, match="GLSHet is deprecated"):
        expected = GLSHet(endog, exog, exog_var=exog_var, link=link)
    expected = expected.iterative_fit(maxiter=3)

    index = pd.RangeIndex(10, 10 + nobs)
    endog = pd.Series(endog, index=index, name="y")
    if pandas_data == "all":
        exog = pd.DataFrame(exog, index=index, columns=["const", "x"])
        exog_var = pd.DataFrame(exog_var, index=index, columns=["const", "z"])
    with pytest.warns(FutureWarning, match="GLSHet is deprecated"):
        mod = GLSHet(endog, exog, exog_var=exog_var, link=link)
    res = mod.iterative_fit(maxiter=3)
    assert isinstance(res.model.weights, np.ndarray)
    assert_allclose(res.model.weights, expected.model.weights, rtol=1e-10)
    assert_allclose(np.asarray(res.params), expected.params, rtol=1e-10)
    assert_allclose(np.asarray(res.bse), expected.bse, rtol=1e-10)


@pytest.mark.parametrize("use_sigma", [False, True])
def test_glshet2_fit(use_sigma):
    # GLSHet2.fit written out: GLS with sigma, OLS of the squared GLS
    # residuals on exog_var, then WLS with the inverse fitted variances
    from statsmodels.regression.feasible_gls import GLSHet2

    rng = np.random.default_rng(161803)
    nobs = 150
    x = rng.uniform(0.5, 3, nobs)
    exog = add_constant(x)
    endog = exog @ [1.0, 2.0] + np.sqrt(0.2 + x**2) * rng.standard_normal(nobs)
    sigma = rng.uniform(0.5, 2.0, nobs) if use_sigma else None
    # a 1-d exog_var is a single column, here without a constant
    with pytest.warns(FutureWarning, match="GLSHet2 is deprecated"):
        mod = GLSHet2(endog, exog, x**2, sigma=sigma)
    res = mod.fit()

    weights_first = np.ones(nobs) if sigma is None else 1 / sigma
    params_first = _lstsq_weighted(endog, exog, weights_first)
    resid2 = (endog - exog @ params_first) ** 2
    exog_var = (x**2)[:, None]
    gamma = np.linalg.lstsq(exog_var, resid2, rcond=None)[0]
    weights = 1 / (exog_var @ gamma)
    assert_allclose(res.results_residual_regression.params, gamma, rtol=1e-10)
    assert_allclose(res.model.weights, weights, rtol=1e-10)
    assert_allclose(res.params, _lstsq_weighted(endog, exog, weights), rtol=1e-10)


@pytest.mark.parametrize(
    "form",
    ["list", "tuple", np.int8, np.uint8, np.intp, np.float32, "series", "frame"],
)
@pytest.mark.parametrize("cls_name", ["GLSHet", "GLSHet2"])
def test_glshet_exog_var_forms(cls_name, form):
    # exog_var is converted to an array, a 1-d exog_var is a single column
    from statsmodels.regression import feasible_gls

    rng = np.random.default_rng(141421)
    nobs = 120
    x = rng.uniform(0.5, 3, nobs)
    exog = add_constant(x)
    endog = exog @ [1.0, 2.0] + np.sqrt(0.2 + x**2) * rng.standard_normal(nobs)
    # integer values, so that every dtype holds them exactly
    z = np.round(4 * x**2)
    if form == "list":
        exog_var = z.tolist()
    elif form == "tuple":
        exog_var = tuple(z.tolist())
    elif form == "series":
        exog_var = pd.Series(z, index=np.arange(10, 10 + nobs), name="z")
    elif form == "frame":
        exog_var = pd.DataFrame({"z": z})
    else:
        exog_var = z.astype(form)

    def fit(value):
        cls = getattr(feasible_gls, cls_name)
        with pytest.warns(FutureWarning, match=f"{cls_name} is deprecated"):
            mod = cls(endog, exog, value)
        res = mod.iterative_fit(2) if cls_name == "GLSHet" else mod.fit()
        return mod, res

    mod, res = fit(exog_var)
    _, expected = fit(z[:, None])
    assert isinstance(mod.exog_var, np.ndarray)
    assert mod.exog_var.shape == (nobs, 1)
    # the variance regression of the second step, written out
    params_first = _lstsq_weighted(endog, exog, np.ones(nobs))
    resid2 = (endog - exog @ params_first) ** 2
    gamma = np.linalg.lstsq(z[:, None], resid2, rcond=None)[0]
    # the dtype of exog_var is kept, so the variance regression on a float32
    # exog_var is in single precision
    rtol = 1e-6 if form is np.float32 else 1e-10
    assert_allclose(res.results_residual_regression.params, gamma, rtol=rtol)
    assert_allclose(res.params, expected.params, rtol=rtol)
    assert_allclose(res.bse, expected.bse, rtol=rtol)


def test_glshet_without_exog_var():
    # without exog_var a single iteration is the WLS fit with the given
    # weights; updating the weights needs exog_var
    from statsmodels.regression.feasible_gls import GLSHet

    rng = np.random.default_rng(173205)
    nobs = 80
    exog = add_constant(rng.standard_normal(nobs))
    endog = exog @ [1.0, 0.5] + rng.standard_normal(nobs)
    weights = rng.uniform(0.5, 2.0, nobs)
    with pytest.warns(FutureWarning, match="GLSHet is deprecated"):
        mod = GLSHet(endog, exog, weights=weights)
    assert mod.exog_var is None
    res = mod.iterative_fit(1)
    assert_allclose(res.params, _lstsq_weighted(endog, exog, weights), rtol=1e-10)
    with pytest.raises(ValueError, match="exog_var is required"):
        mod.iterative_fit(2)


@pytest.mark.parametrize(
    "value, expected",
    [
        ([1.0, 2.0], [[1.0], [2.0]]),
        ((1, 2), [[1], [2]]),
        ([[1, 2], [3, 4]], [[1, 2], [3, 4]]),
        (2.0, [[2.0]]),
        (np.asarray(2.0), [[2.0]]),
        (pd.Series([1.0, 2.0], index=[3, 4]), [[1.0], [2.0]]),
    ],
)
def test_atleast_2dcols(value, expected):
    from statsmodels.regression.feasible_gls import atleast_2dcols

    with pytest.warns(FutureWarning, match="atleast_2dcols is deprecated") as record:
        res = atleast_2dcols(value)
    # the warning points at the caller
    assert record[0].filename == __file__
    expected = np.asarray(expected)
    assert isinstance(res, np.ndarray)
    assert res.shape == expected.shape
    assert res.dtype == expected.dtype
    assert_equal(res, expected)


def test_atleast_2dcols_none_raises():
    from statsmodels.regression.feasible_gls import atleast_2dcols

    with (
        pytest.warns(FutureWarning, match="atleast_2dcols is deprecated"),
        pytest.raises(TypeError, match="x must be array_like, not None"),
    ):
        atleast_2dcols(None)


def test_ols_wls_fixed_scale():
    rs = np.random.RandomState(3293829)
    X = add_constant(rs.uniform(size=(50, 2)))
    y = np.dot(X, [1, 2, 3]) + rs.standard_normal(50)
    expected_scale = 5.0

    res1 = OLS(y, X).fit(cov_type="fixed scale", cov_kwds={"scale": expected_scale})
    assert_allclose(res1.scale, expected_scale)
    assert_allclose(res1.resid_pearson, res1.resid / np.sqrt(expected_scale))

    weights = rs.uniform(0.5, 2.0, 50)
    res2 = WLS(y, X, weights=weights).fit(
        cov_type="fixed_scale", cov_kwds={"scale": expected_scale}
    )
    assert_allclose(res2.scale, expected_scale)
    assert_allclose(res2.resid_pearson, res2.wresid / np.sqrt(expected_scale))

    res3 = OLS(y, X).fit()
    res3_robust = res3.get_robustcov_results(
        cov_type="fixed scale", scale=expected_scale
    )
    assert_allclose(res3_robust.scale, expected_scale)
    assert_allclose(
        res3_robust.resid_pearson, res3_robust.wresid / np.sqrt(expected_scale)
    )


def test_slim_summary_skips_diagnostics(monkeypatch):
    # GH#9054 the slim summary omits the normality/residual diagnostics, so it
    # must not compute them. Make omni_normtest raise to prove the slim summary
    # never calls it, while the full summary still does.
    from statsmodels.stats import stattools

    def _boom(*args, **kwargs):
        raise RuntimeError("diagnostics should not be computed for slim summary")

    monkeypatch.setattr(stattools, "omni_normtest", _boom)

    rs = np.random.RandomState(323216)
    y = rs.standard_normal(50)
    x = add_constant(rs.standard_normal((50, 2)))
    res = OLS(y, x).fit()

    slim_summ = res.summary(slim=True)
    assert len(slim_summ.tables) == 2
    # diagn must still exist after a slim summary, populated only with the
    # always-computed condition-number diagnostics.
    assert set(res.diagn) == {"condno", "mineigval"}

    # the full summary does compute the normality diagnostics
    with pytest.raises(RuntimeError):
        res.summary()


def _fit_ols_for_summary():
    data = longley.load()
    endog = np.asarray(data.endog)
    exog = np.asarray(data.exog)
    exog = add_constant(exog, prepend=False)
    return OLS(endog, exog).fit()


def _fit_gls_for_summary():
    data = longley.load()
    exog = add_constant(
        np.column_stack((data.exog.iloc[:, 1], data.exog.iloc[:, 4])),
        prepend=False,
    )
    tmp_results = OLS(data.endog, exog).fit()
    rho = np.corrcoef(tmp_results.resid[1:], tmp_results.resid[:-1])[0][1]
    order = toeplitz(np.arange(16))
    sigma = rho**order
    return GLS(data.endog, exog, sigma=sigma).fit()


@pytest.mark.parametrize(
    "fit_func",
    [_fit_ols_for_summary, _fit_gls_for_summary],
    ids=["OLS", "GLS"],
)
def test_summary_after_remove_data(fit_func):
    # summary() must still work after remove_data() has been called
    res = fit_func()
    # SciPy 1.8-1.15 warns that kurtosistest needs 20 observations (16 here),
    # with "kurtosistest only valid" up to 1.12 and "`kurtosistest` p-value
    # may be inaccurate" in 1.15
    with warns_or_none(UserWarning, match="`?kurtosistest"):
        assert isinstance(res.summary(), Summary)
    res.remove_data()
    assert isinstance(res.summary(), Summary)


@pytest.mark.parametrize("scale", [None, 3.5])
@pytest.mark.parametrize("use_offset", [False, True])
@pytest.mark.parametrize("n_columns", [1, 2])
@pytest.mark.parametrize("at_fit", [False, True])
def test_ols_hessian_numerical_derivative(scale, use_offset, n_columns, at_fit):
    x = add_constant(np.arange(-1.0, 4.0))[:, :n_columns]
    y = np.array([1.0, -1.5, 3.0, -0.5, 3.0])
    offset = np.array([0.1, 0.3, -0.2, 0.4, 0.2]) if use_offset else 0.0
    model = OLS(y, x, **({"offset": offset} if use_offset else {}))
    # Fitting y - offset avoids relying on OLS.fit's treatment of offset.
    if at_fit:
        params = OLS(y - offset, x).fit().params
    else:
        params = np.array([0.7, 0.2])[:n_columns]
    numeric_hessian = approx_hess(params, lambda p: model.loglike(p, scale=scale))
    assert_allclose(model.hessian(params, scale=scale), numeric_hessian,
                    rtol=1e-5, atol=1e-6)


def test_ols_hessian_at_fit():
    x = add_constant(np.arange(-2.0, 3.0))
    y = np.array([1.0, -1.5, 3.0, -0.5, 3.0])
    result = OLS(y, x).fit()
    # At the optimum the profile likelihood curvature is the negative
    # inverse covariance using the ML variance SSR / n (not SSR / df_resid).
    ml_scale = result.ssr / result.nobs
    covariance = result.normalized_cov_params * ml_scale
    assert_allclose(result.model.hessian(result.params), -np.linalg.inv(covariance),
                    atol=1e-12)
    assert_allclose(result.model.hessian(result.params, scale=ml_scale),
                    -np.linalg.inv(covariance), atol=1e-12)


def test_ols_regularized_profile_scale():
    x = np.array([-1.0, -1.0, 1.0, 1.0])
    y = 0.3 * x + np.array([-1.0, 1.0, -1.0, 1.0])
    alpha = 0.02
    # The objective, up to a constant, is
    # log(1 + (params - 0.3)**2) / 2 + alpha * abs(params).
    # Its unique minimum is positive and solves
    # (params - 0.3) / (1 + (params - 0.3)**2) + alpha = 0.
    expected = 0.3 - 2 * alpha / (1 + np.sqrt(1 - 4 * alpha**2))
    result = OLS(y, x).fit_regularized(
        alpha=alpha, L1_wt=1, profile_scale=True, cnvrg_tol=1e-12
    )
    assert result.converged
    assert_allclose(result.params, [expected], rtol=1e-10, atol=1e-12)


@pytest.mark.parametrize(
    "slope, alpha, is_zero",
    [
        # zero is a local minimum, the minimum is near the slope
        (10.0, 0.1, False),
        # zero is the minimum, there is a local minimum near the slope
        (3.0, 0.45, True),
    ],
)
def test_ols_regularized_profile_scale_two_minima(slope, alpha, is_zero):
    x = np.array([-1.0, -1.0, 1.0, 1.0])
    y = slope * x + np.array([-1.0, 1.0, -1.0, 1.0])
    # log(1 + (params - slope)**2) / 2 + alpha * abs(params), as above
    local = slope - 2 * alpha / (1 + np.sqrt(1 - 4 * alpha**2))
    expected = 0.0 if is_zero else local

    result = OLS(y, x).fit_regularized(
        alpha=alpha, L1_wt=1, profile_scale=True, cnvrg_tol=1e-12
    )
    assert result.converged
    assert_allclose(result.params, [expected], rtol=1e-10, atol=1e-12)


@pytest.mark.parametrize(
    "weighted, expected",
    [
        # R glmnet 5.0, iterated to lambda = alpha * (weighted) RSS / n, which
        # are the first order conditions of the profile likelihood
        (False, [0, -0.490425269209, 0.483447100231, 0, 0.489894585901]),
        (True, [0, -0.498361247668, 0.483352363882, 0, 0.483840073755]),
    ],
)
def test_fit_regularized_profile_scale_glmnet(weighted, expected):
    cur_dir = Path(__file__).resolve().parent
    data = np.loadtxt(cur_dir / "results" / "lasso_data.csv", delimiter=",")[:100]
    exog = data[:, 1:] / 100
    endog = data[:, 0] / 200
    weights = 1.0 + np.arange(100) % 4 if weighted else np.ones(100)
    endog = endog / np.sqrt(weights @ endog**2 / weights.sum())
    model = WLS(endog, exog, weights=weights) if weighted else OLS(endog, exog)

    result = model.fit_regularized(
        alpha=0.1, profile_scale=True, maxiter=500, cnvrg_tol=1e-13
    )
    assert_allclose(result.params, expected, rtol=1e-9, atol=1e-10)


@pytest.mark.parametrize("L1_wt", [0.5, 1.0])
@pytest.mark.parametrize("model_class", [WLS, GLS])
def test_fit_regularized_profile_scale_replicated(model_class, L1_wt):
    rng = np.random.default_rng(92374)
    exog = rng.standard_normal((100, 3))
    endog = exog @ [1.0, -1.0, 0.0] + 3 * rng.standard_normal(100)
    weights = np.repeat([1, 3], 50)
    rows = np.repeat(np.arange(100), weights)
    kwds = {
        "alpha": 0.05,
        "L1_wt": L1_wt,
        "profile_scale": True,
        "maxiter": 500,
        "cnvrg_tol": 1e-13,
    }
    if model_class is WLS:
        model = WLS(endog, exog, weights=weights)
    else:
        model = GLS(endog, exog, sigma=1 / weights)

    result = model.fit_regularized(**kwds)
    replicated = OLS(endog[rows], exog[rows]).fit_regularized(**kwds)
    # atol for the coefficients that are zero
    assert_allclose(result.params, replicated.params, rtol=1e-9, atol=1e-10)


@pytest.mark.parametrize("scale", [None, 0.83, 2.0])
@pytest.mark.parametrize("observed", [True, False])
def test_hessian_factor_unscaled(scale, observed):
    # For fixed Gaussian error variance s, the coefficient Hessian is
    # -wexog.T @ wexog / s. The factor supplies only the observation weights;
    # scale and observed do not change them (GH#8653).
    rng = np.random.default_rng(348203)
    n, k = 40, 3
    exog = np.column_stack([np.ones(n), rng.standard_normal((n, k - 1))])
    beta = np.array([1.0, 0.5, -0.5])
    endog = exog @ beta + rng.standard_normal(n) * 0.5
    params = beta + 0.05 * rng.standard_normal(k)
    fixed_scale = 0.83

    def numeric_hessian(mod):
        # WLS and GLS have no log-likelihood or Hessian for a fixed scale, so
        # this is the Gaussian log-likelihood of the whitened data, written
        # out here, differentiated numerically.
        def ll_fixed_scale(p):
            resid = mod.wendog - mod.wexog.dot(p)
            ssr = np.sum(resid**2)
            return (
                -0.5 * n * np.log(2 * np.pi * fixed_scale)
                - 0.5 / fixed_scale * ssr
            )

        return approx_hess(params, ll_fixed_scale)

    def check(mod):
        hf = mod.hessian_factor(params, scale=scale, observed=observed)
        assert hf.shape == (n,)
        reassembled = (mod.exog.T * hf).dot(mod.exog)
        assert_allclose(
            -reassembled / fixed_scale, numeric_hessian(mod), rtol=1e-4, atol=1e-6
        )

    check(OLS(endog, exog))

    # OLS does have a Hessian for a fixed scale, which ties the factor to
    # the library code.
    ols = OLS(endog, exog)
    hf = ols.hessian_factor(params, scale=scale, observed=observed)
    assert_allclose(
        -(ols.exog.T * hf).dot(ols.exog) / fixed_scale,
        ols.hessian(params, scale=fixed_scale),
        rtol=1e-12,
    )

    # WLS with heteroskedastic weights.
    weights = rng.uniform(0.5, 3.0, size=n)
    check(WLS(endog, exog, weights=weights))

    # GLS with no sigma is equivalent to OLS: hessian_factor is all ones.
    mod_nosigma = GLS(endog, exog)
    check(mod_nosigma)
    assert_allclose(mod_nosigma.hessian_factor(params), np.ones(n))

    check(GLS(endog, exog, sigma=2.0))

    # GLS with a 1d (heteroskedastic diagonal) sigma.
    sigma = rng.uniform(0.3, 4.0, size=n)
    check(GLS(endog, exog, sigma=sigma))


@pytest.mark.parametrize("diagonal", [True, False])
def test_hessian_factor_gls_full_sigma_raises(diagonal):
    # Per-observation factors are only implemented for scalar or 1d sigma.
    # fit() itself also supports 2d sigma, including diagonal matrices.
    rng = np.random.default_rng(9284)
    n, k = 12, 2
    exog = np.column_stack([np.ones(n), rng.standard_normal((n, k - 1))])
    endog = exog.dot([1.0, -0.5]) + rng.standard_normal(n) * 0.5
    a = rng.standard_normal((n, n))
    sigma = a.dot(a.T) + n * np.eye(n)
    if diagonal:
        sigma = np.diag(np.diag(sigma))

    mod = GLS(endog, exog, sigma=sigma)
    with pytest.raises(NotImplementedError, match="hessian_factor"):
        mod.hessian_factor(np.array([1.0, -0.5]))

    # fit() itself is unaffected -- it whitens with the full cholsigmainv
    # matrix, never going through hessian_factor.
    res = mod.fit()
    assert np.isfinite(res.params).all()


@pytest.mark.parametrize("order", [1, 2])
def test_hessian_factor_glsar_raises(order):
    # The whitened design of GLSAR has nobs - order rows, each of which mixes
    # neighboring observations, so there is no vector of weights for the
    # nobs observations that reproduces wexog.T @ wexog.
    rng = np.random.default_rng(5419)
    n = 30
    exog = np.column_stack([np.ones(n), rng.standard_normal((n, 2))])
    endog = exog.dot([1.0, 0.5, -0.5]) + rng.standard_normal(n) * 0.5

    mod = GLSAR(endog, exog, rho=order)
    assert mod.wexog.shape[0] == n - order
    with pytest.raises(NotImplementedError, match="GLSAR"):
        mod.hessian_factor(np.array([1.0, 0.5, -0.5]))

    # fit() whitens with the AR coefficients and is unaffected.
    res = mod.iterative_fit(maxiter=3)
    assert np.isfinite(res.params).all()


@pytest.mark.parametrize(
    "design, hasconst, k_constant",
    [
        ("constant", False, 0),
        ("no constant", True, 1),
        ("constant", None, 1),
        ("no constant", None, 0),
        ("none", False, 0),
        ("none", None, 1),
    ],
)
def test_glsar_hasconst(design, hasconst, k_constant):
    # hasconst was ignored, the constant was always detected from the data.
    # The results of GLSAR are those of OLS on the whitened data, and OLS
    # uses hasconst.
    rng = np.random.default_rng(20261130)
    nobs = 40
    x = rng.standard_normal((nobs, 2))
    endog = x @ [0.5, -0.5] + 1.0 + rng.standard_normal(nobs)
    exog = {"constant": add_constant(x), "no constant": x, "none": None}[design]
    model = GLSAR(endog, exog, rho=[0.3], hasconst=hasconst)
    assert model.k_constant == k_constant
    res = model.fit()
    expected = OLS(model.wendog, model.wexog, hasconst=hasconst).fit()
    assert expected.model.k_constant == k_constant
    # atol: without exog the model has only a constant, and its R-squared is
    # zero up to rounding, with a sign that differs between platforms
    for attr in ("rsquared", "rsquared_adj", "fvalue", "df_model", "df_resid"):
        assert_allclose(
            getattr(res, attr), getattr(expected, attr), rtol=1e-10, atol=1e-12
        )


@pytest.mark.parametrize("container", [list, tuple, np.asarray, pd.Series])
def test_glsar_exog_none_array_like(container):
    # Without exog GLSAR is a regression on a constant. endog is array_like,
    # but a list or tuple raised an AttributeError (no shape).
    rng = np.random.default_rng(20261201)
    values = 2.0 + rng.standard_normal(30)
    rho = 0.4
    res = GLSAR(container(values), rho=[rho]).fit()
    # the whitened constant is 1 - rho
    expected = np.mean(values[1:] - rho * values[:-1]) / (1 - rho)
    assert_allclose(np.asarray(res.params), [expected], rtol=1e-12)


@pytest.mark.parametrize(
    "rho, order, coefs",
    [
        (2, 2, [0.0, 0.0]),
        (np.int64(2), 2, [0.0, 0.0]),
        (np.int32(2), 2, [0.0, 0.0]),
        (np.array(2), 2, [0.0, 0.0]),
        (2.0, 1, [2.0]),
    ],
    ids=["int", "int64", "int32", "0d-array", "float"],
)
def test_glsar_rho_order_or_coefficient(rho, order, coefs):
    # An integer, including a 0-d integer array, is the AR order with zero
    # coefficients. A float is a coefficient (rho is strict).
    rng = np.random.default_rng(20261126)
    n = 30
    exog = np.column_stack([np.ones(n), rng.standard_normal(n)])
    endog = exog @ np.array([1.0, 0.5]) + rng.standard_normal(n)
    mod = GLSAR(endog, exog, rho=rho)
    assert mod.order == order
    assert_allclose(np.asarray(mod.rho, dtype=float), coefs, rtol=1e-12)
    # Closed form of the whitening: e_t = y_t - sum_i rho_i y_{t-i-1}
    expected = endog[order:].copy()
    for i, coef in enumerate(coefs):
        expected -= coef * endog[order - i - 1 : n - i - 1]
    assert_allclose(mod.wendog, expected, rtol=1e-12)


def test_glsar_exog_none_constant_regression():
    # Without exog GLSAR is a regression on a constant. The whitened constant
    # is 1 - rho and the whitened endog is y_t - rho * y_{t-1}.
    rng = np.random.default_rng(20261127)
    nobs = 80
    innov = rng.standard_normal(nobs)
    endog = np.empty(nobs)
    endog[0] = innov[0]
    for t in range(1, nobs):
        endog[t] = 0.5 * endog[t - 1] + innov[t]
    endog += 2.0
    rho = 0.4
    res = GLSAR(endog, rho=[rho]).fit()
    expected = np.mean(endog[1:] - rho * endog[:-1]) / (1 - rho)
    assert_allclose(res.params, [expected], rtol=1e-12)
    assert res.model.k_constant == 1
    # The first iteration of iterative_fit estimates rho from the residuals of
    # the OLS regression on the constant: Yule-Walker on the demeaned endog
    model = GLSAR(endog, rho=1)
    model.iterative_fit(maxiter=2, rtol=0)
    rho_yw, _ = yule_walker(endog, order=1, result_object=False)
    assert_allclose(model.rho, rho_yw, rtol=1e-12)



@pytest.mark.parametrize(
    "rho",
    [np.True_, np.array(False), [True, False]],
    ids=["np.True_", "0d-bool", "bool-list"],
)
def test_glsar_rho_bool_raises(rho):
    # a bool is neither an AR order nor a coefficient: True was an order of 1
    exog = np.column_stack([np.ones(10), np.arange(10.0)])
    with pytest.raises(TypeError, match="rho must be an int"):
        GLSAR(np.arange(10.0), exog, rho=rho)


@pytest.mark.parametrize(
    "rho, valid, match",
    [
        (True, 1, "A bool rho"),
        (False, 0, "A bool rho"),
        (np.array(-1), -1.0, "negative 0-d integer array"),
        (np.array(-2), -2.0, "negative 0-d integer array"),
    ],
)
def test_glsar_rho_deprecated(rho, valid, match):
    rng = np.random.default_rng(20261206)
    exog = add_constant(rng.standard_normal(20))
    endog = exog @ [1.0, 0.5] + rng.standard_normal(20)
    with pytest.warns(FutureWarning, match=match) as record:
        model = GLSAR(endog, exog, rho=rho)
    assert record[0].filename == __file__
    expected = GLSAR(endog, exog, rho=valid)
    assert model.order == expected.order
    assert_allclose(model.rho, expected.rho, rtol=1e-12)
    res, res_expected = model.fit(), expected.fit()
    assert_allclose(res.params, res_expected.params, rtol=1e-12)
    assert_allclose(res.bse, res_expected.bse, rtol=1e-12)


def test_glsar_rho_2d_raises():
    exog = np.column_stack([np.ones(10), np.arange(10.0)])
    with pytest.raises(ValueError, match="AR parameters must be a scalar or"):
        GLSAR(np.arange(10.0), exog, rho=np.full((2, 2), 0.1))


@pytest.mark.parametrize("rho", [-1, np.int64(-3)])
def test_glsar_negative_order_raises(rho):
    # a negative order raised NumPy's "negative dimensions" error
    exog = np.column_stack([np.ones(10), np.arange(10.0)])
    with pytest.raises(ValueError, match="rho must be a non-negative AR order"):
        GLSAR(np.arange(10.0), exog, rho=rho)


def test_glsar_order_zero_is_gls():
    # order 0 has no AR coefficients: nothing is whitened, as OLS
    rng = np.random.default_rng(20261203)
    exog = add_constant(rng.standard_normal(20))
    endog = exog @ [1.0, 0.5] + rng.standard_normal(20)
    res = GLSAR(endog, exog, rho=0).fit()
    expected = np.linalg.lstsq(exog, endog, rcond=None)[0]
    assert_allclose(res.params, expected, rtol=1e-12)

def test_conf_int_el_matches_own_critical_value_and_shrinks():
    # OLSResults.conf_int_el had no test coverage in the standard (non-slow)
    # suite: the only existing calls, in emplike/tests/test_regression.py,
    # are all marked slow (Matlab-cross-checked reference values there).
    #
    # conf_int_el's own docstring describes what it computes: "this function
    # uses brentq to find the value of beta where test_beta([beta],
    # param_num)[1] is equal to the critical value... For alpha=.05, the
    # value is 3.841459" -- i.e. at the returned endpoints, el_test's LR
    # statistic must equal chi2.ppf(1 - sig, 1). That is an independent,
    # documented property to check against, not a tautological re-run of
    # conf_int_el itself.
    rng = np.random.default_rng(89123)
    n = 40
    x = rng.standard_normal(n)
    y = 1.0 + 0.5 * x + rng.standard_normal(n) * 0.5
    res = OLS(y, add_constant(x)).fit()

    param_num = 1
    point_estimate = res.params[param_num]

    sig = 0.05
    lower, upper = res.conf_int_el(param_num, sig=sig)
    assert lower < point_estimate < upper

    r0 = chi2.ppf(1 - sig, 1)
    llr_lower = res.el_test(
        np.array([lower]), np.array([param_num]), result_object=False
    )[0]
    llr_upper = res.el_test(
        np.array([upper]), np.array([param_num]), result_object=False
    )[0]
    assert_allclose(llr_lower, r0, rtol=1e-3)
    assert_allclose(llr_upper, r0, rtol=1e-3)

    # A smaller significance level (higher confidence) gives a wider
    # interval.
    lower_wide, upper_wide = res.conf_int_el(param_num, sig=0.01)
    lower_narrow, upper_narrow = res.conf_int_el(param_num, sig=0.2)
    assert (upper_wide - lower_wide) > (upper_narrow - lower_narrow)


class TestBetaCoefficients:

    @classmethod
    def setup_class(cls):
        from scipy import stats

        np.random.seed(42)
        n = 100
        x1 = np.random.randn(n) * 2 + 5
        x2 = np.random.randn(n) * 0.5 - 1
        x3 = np.random.randn(n) * 3 + 2
        y = 1.5 + 2.0 * x1 - 3.0 * x2 + 0.5 * x3 + np.random.randn(n)

        cls.df = pd.DataFrame({"y": y, "x1": x1, "x2": x2, "x3": x3})
        X = add_constant(cls.df[["x1", "x2", "x3"]])
        cls.res = OLS(cls.df["y"], X).fit()

        # Direct z-score refit
        df_z = cls.df.apply(stats.zscore)
        cls.res_z = OLS(df_z["y"], df_z[["x1", "x2", "x3"]]).fit()

    def test_beta_matches_zscore_fit(self):
        beta_res = self.res.get_beta_coefficients()
        assert_allclose(beta_res.params.values, self.res_z.params.values, atol=1e-12)
        assert list(beta_res.params.index) == ["x1", "x2", "x3"]

        # Also test alias
        beta_alias = self.res.beta_coefficients()
        assert_allclose(beta_alias.params.values, beta_res.params.values)

    def test_beta_attributes(self):
        beta_res = self.res.get_beta_coefficients()
        assert isinstance(beta_res.params, pd.Series)
        assert isinstance(beta_res.bse, pd.Series)
        assert isinstance(beta_res.tvalues, pd.Series)
        assert isinstance(beta_res.pvalues, pd.Series)
        assert_allclose(
            beta_res.tvalues.values, self.res.tvalues.iloc[1:].values, atol=1e-12
        )
        assert_allclose(
            beta_res.pvalues.values, self.res.pvalues.iloc[1:].values, atol=1e-12
        )

    def test_beta_include_constant(self):
        beta_res = self.res.get_beta_coefficients(include_constant=True)
        assert list(beta_res.params.index) == ["const", "x1", "x2", "x3"]
        assert beta_res.params["const"] == 0.0
        assert_allclose(
            beta_res.params.iloc[1:].values, self.res_z.params.values, atol=1e-12
        )

    def test_beta_semi_standardized(self):
        beta_res = self.res.get_beta_coefficients(standardize_endog=False)
        std_x = np.std(self.df[["x1", "x2", "x3"]].values, axis=0, ddof=1)
        expected = self.res.params.iloc[1:].values * std_x
        assert_allclose(beta_res.params.values, expected, atol=1e-12)

    def test_beta_numpy_inputs(self):
        X_np = np.asarray(add_constant(self.df[["x1", "x2", "x3"]]))
        y_np = np.asarray(self.df["y"])
        res_np = OLS(y_np, X_np).fit()
        beta_np = res_np.get_beta_coefficients()
        assert isinstance(beta_np.params, np.ndarray)
        assert_allclose(beta_np.params, self.res_z.params.values, atol=1e-12)

    def test_beta_summary_and_frame(self):
        beta_res = self.res.get_beta_coefficients()
        sf = beta_res.summary_frame()
        assert list(sf.columns) == [
            "beta",
            "std err",
            "t",
            "P>|t|",
            "Conf. Int. Low",
            "Conf. Int. Upp.",
        ]
        assert list(sf.index) == ["x1", "x2", "x3"]

        st = beta_res.summary()
        text = str(st)
        assert "Standardized Coefficients" in text
        assert "x1" in text

        ci = beta_res.conf_int()
        assert list(ci.columns) == ["lower", "upper"]
        assert list(ci.index) == ["x1", "x2", "x3"]

    def test_beta_robust_cov(self):
        res_hc3 = self.res.get_robustcov_results(cov_type="HC3")
        beta_hc3 = res_hc3.get_beta_coefficients()
        assert_allclose(beta_hc3.params.values, self.res_z.params.values, atol=1e-12)
        assert_allclose(
            beta_hc3.tvalues.values, res_hc3.tvalues[1:], atol=1e-12
        )

    def test_beta_no_constant_model(self):
        res_no_const = OLS(self.df["y"], self.df[["x1", "x2"]]).fit()
        beta_res = res_no_const.get_beta_coefficients()
        assert list(beta_res.params.index) == ["x1", "x2"]

    def test_beta_errors(self):
        res_const = OLS(self.df["y"], np.ones((len(self.df), 1))).fit()
        with pytest.raises(ValueError, match="No slope variables found"):
            res_const.get_beta_coefficients()

        res_zero_y = OLS(
            np.ones(len(self.df)), add_constant(self.df[["x1", "x2"]])
        ).fit()
        with pytest.raises(ValueError, match="zero variance"):
            res_zero_y.get_beta_coefficients()


def test_yule_walker_order_validation():
    # a negative order used to leak a bare IndexError from the
    # autocovariance loop; order 0 stays valid (AR(0) = white noise) and
    # returns empty AR parameters. Orders >= nobs keep main's degenerate
    # behavior (pinned by test_pacf_1_obs / test_invalid_xfail upstream).
    rs = np.random.RandomState(12345)
    x = rs.standard_normal(30)
    with pytest.raises(ValueError, match="order must be a non-negative integer"):
        yule_walker(x, order=-1)
    rho0, sigma0 = yule_walker(x, order=0, result_object=False)
    assert rho0.shape == (0,)
    rho, sigma = yule_walker(x, order=4, result_object=False)
    assert rho.shape == (4,)


def test_yule_walker_order_bool_deprecated():
    x = np.random.default_rng(12345).standard_normal(30)
    with pytest.warns(FutureWarning, match="Passing order of type bool") as record:
        rho, sigma = yule_walker(x, order=True, result_object=False)
    assert record[0].filename == __file__
    rho_one, sigma_one = yule_walker(x, order=1, result_object=False)
    assert_allclose(rho, rho_one, rtol=1e-12)
    assert_allclose(sigma, sigma_one, rtol=1e-12)


@pytest.mark.parametrize("demean", [True, False])
@pytest.mark.parametrize("method", ["adjusted", "mle"])
def test_yule_walker_equations(demean, method):
    # The Yule-Walker equations of an AR(2) written out, with the
    # autocovariances of x, or of x - mean(x), with the divisor n - k
    # ("adjusted") or n ("mle"). The mean of 3 makes demeaning matter.
    rng = np.random.default_rng(1729)
    x = 3.0 + rng.standard_normal(60)
    nobs = x.shape[0]
    xc = x - x.mean() if demean else x
    adj = 1 if method == "adjusted" else 0
    r0 = xc @ xc / nobs
    r1 = xc[:-1] @ xc[1:] / (nobs - adj)
    r2 = xc[:-2] @ xc[2:] / (nobs - 2 * adj)
    rho = np.linalg.solve([[r0, r1], [r1, r0]], [r1, r2])
    sigma = np.sqrt(r0 - rho @ [r1, r2])
    res = yule_walker(x, order=2, method=method, demean=demean, result_object=True)
    assert_allclose(res.rho, rho, rtol=1e-10)
    assert_allclose(res.sigma, sigma, rtol=1e-10)
    # a single column is the same as a vector, more columns are rejected
    res_col = yule_walker(
        x[:, None], order=2, method=method, demean=demean, result_object=True
    )
    assert_allclose(res_col.rho, rho, rtol=1e-10)
    assert_allclose(res_col.sigma, sigma, rtol=1e-10)
    with pytest.raises(ValueError, match="expecting a vector"):
        yule_walker(np.column_stack([x, x]), order=2, result_object=True)


@pytest.mark.parametrize("method", ["adjusted", "mle"])
def test_yule_walker_df(method):
    # df replaces nobs in the divisors of the autocovariances
    rng = np.random.default_rng(1730)
    x = rng.standard_normal(60)
    xc = x - x.mean()
    df = 50
    adj = 1 if method == "adjusted" else 0
    r0 = xc @ xc / df
    r1 = xc[:-1] @ xc[1:] / (df - adj)
    res = yule_walker(x, order=1, method=method, df=df, result_object=True)
    assert_allclose(res.rho, [r1 / r0], rtol=1e-10)
    assert_allclose(res.sigma, np.sqrt(r0 - r1**2 / r0), rtol=1e-10)


@pytest.mark.parametrize(
    "kwds, rho, sigma, rinv",
    [
        (
            {},
            [1.3017408739899670, -0.4670410509910711]
            + [-0.2131321795518536, 0.0560804025106837],
            16.4135103816667,
            [0.003700232711207590, -0.004787573965216956]
            + [0.001830834510641133, 0.000520149587569704],
        ),
        (
            {"df": 300},
            [1.3023201761237551, -0.4675001136371905]
            + [-0.2132992544765065, 0.0563365597305873],
            16.6455793927234,
            [0.003597672344372366, -0.004656869695373312]
            + [0.001782322126777823, 0.000505028811154411],
        ),
        (
            {"df": 300, "method": "mle"},
            [1.2831003105694763, -0.4524092437409213]
            + [-0.2077029855757481, 0.0479436480895399],
            17.0582800115087,
            [0.003428704886362684, -0.004375286131879152]
            + [0.001629291986275238, 0.000502385062957824],
        ),
        (
            {"demean": False},
            [1.577287432089603, -0.632423919645114]
            + [-0.301238720916148, 0.293129160578098],
            16.8766753909057,
            [0.00320928419300322, -0.00522777270790165]
            + [0.00287128563720934, -0.00056565196020361],
        ),
    ],
)
def test_yule_walker_matches_r_acf(kwds, rho, sigma, rinv):
    # The autocovariances of acf in R with the divisor changed from n to n - k
    # or df - k, solve and toeplitz, see results/generate_results_gls_glsar.R.
    # With the divisor n the script gives the estimates of ar.yw.
    endog = sunspots.load_pandas().data["SUNACTIVITY"]
    res = yule_walker(endog, order=4, inv=True, **kwds)
    assert_allclose(res.rho, rho, rtol=1e-10)
    assert_allclose(res.sigma, sigma, rtol=1e-12)
    # the first row of the inverse
    assert_allclose(res.Rinv[0], rinv, rtol=1e-9)


@pytest.mark.parametrize("df", [0, -5, np.nan])
def test_yule_walker_df_not_positive_raises(df):
    # df=0 was treated as None (nobs)
    x = np.random.default_rng(1731).standard_normal(30)
    with pytest.raises(ValueError, match="df must be positive"):
        yule_walker(x, order=1, df=df, result_object=True)


@pytest.mark.skipif(
    PYTHON_IMPL_WASM,
    reason="np.linalg.solve does not raise for a singular matrix on WASM",
)
def test_yule_walker_singular():
    # A constant series has autocovariances that are exactly zero, so the
    # Yule-Walker equations are singular. pinv gives AR coefficients that are
    # exactly zero, the innovation variance is zero and its square root is
    # reported as nan.
    with pytest.warns(SingularMatrixWarning, match="Matrix is singular"):
        res = yule_walker(np.full(20, 2.0), order=2, result_object=True)
    assert_equal(res.rho, np.zeros(2))
    assert np.isnan(res.sigma)


def _finite_check_data(use_pandas, nobs=100):
    rng = np.random.default_rng(20180823)
    endog = rng.standard_normal(nobs)
    exog = rng.standard_normal((nobs, 2))
    if use_pandas:
        return pd.Series(endog), pd.DataFrame(exog)
    return endog, exog


def _set_value(arr, idx, value):
    if isinstance(arr, (pd.Series, pd.DataFrame)):
        arr.iloc[idx] = value
    else:
        arr[idx] = value


def _glsar_inf_warns(model, name, bad_value, hasconst=None):
    # GLSAR whitens the data with the initial rho of 0 before the check of the
    # data, and 0 * inf is invalid. exog is checked before the whitening when
    # the constant is detected, which hasconst=False skips.
    exog_whitened = name == "exog" and hasconst is False
    if model is GLSAR and (name == "endog" or exog_whitened) and np.isinf(bad_value):
        return warns_or_none(RuntimeWarning, match="invalid value encountered in mul")
    return contextlib.nullcontext()


@pytest.mark.parametrize("model", [OLS, WLS, GLS, GLSAR, QuantReg])
@pytest.mark.parametrize("bad_value", [np.nan, np.inf, -np.inf])
@pytest.mark.parametrize("use_pandas", [True, False])
@pytest.mark.parametrize("name", ["endog", "exog"])
@pytest.mark.parametrize("hasconst", [None, False, True])
def test_nonfinite_data_raises(model, bad_value, use_pandas, name, hasconst):
    endog, exog = _finite_check_data(use_pandas)
    data = {"endog": endog, "exog": exog}
    _set_value(data[name], 50 if name == "endog" else (3, 1), bad_value)
    with _glsar_inf_warns(model, name, bad_value, hasconst):
        with pytest.raises(MissingDataError, match=f"{name} contains inf or nans"):
            model(data["endog"], data["exog"], hasconst=hasconst)


@pytest.mark.parametrize("model", [OLS, WLS, GLS, GLSAR])
@pytest.mark.parametrize("name", ["endog", "exog"])
@pytest.mark.parametrize("use_pandas", [True, False])
def test_nonfinite_data_missing_drop(model, name, use_pandas):
    # nan is removed by missing="drop", inf is not
    endog, exog = _finite_check_data(use_pandas)
    data = {"endog": endog, "exog": exog}
    _set_value(data[name], 50 if name == "endog" else (3, 1), np.nan)
    res = model(data["endog"], data["exog"], missing="drop").fit()
    assert res.model.exog.shape[0] == 99
    assert np.all(np.isfinite(np.asarray(res.params)))

    endog, exog = _finite_check_data(use_pandas)
    data = {"endog": endog, "exog": exog}
    _set_value(data[name], 50 if name == "endog" else (3, 1), np.inf)
    with _glsar_inf_warns(model, name, np.inf):
        with pytest.raises(MissingDataError, match=f"{name} contains inf or nans"):
            model(data["endog"], data["exog"], missing="drop")


@pytest.mark.parametrize("bad_value", [np.nan, np.inf, -np.inf])
@pytest.mark.parametrize("use_pandas", [True, False])
def test_nonfinite_weights_raises(bad_value, use_pandas):
    endog, exog = _finite_check_data(use_pandas)
    weights = np.ones(100)
    weights[-2:] = bad_value
    if use_pandas:
        weights = pd.Series(weights)
    # WLS whitens with sqrt(weights) before the check, and sqrt(-inf) is invalid
    def sqrt_warns():
        if bad_value == -np.inf:
            return warns_or_none(RuntimeWarning, match="invalid value encountered in")
        return contextlib.nullcontext()

    with sqrt_warns(), pytest.raises(MissingDataError, match="weights contains"):
        WLS(endog, exog, weights=weights)
    # also for a scalar
    with sqrt_warns(), pytest.raises(MissingDataError, match="weights contains"):
        WLS(endog, exog, weights=bad_value)


# sqrt(sigma) is computed for the Cholesky factor before the check of sigma
@pytest.mark.filterwarnings("ignore:invalid value encountered in sqrt:RuntimeWarning")
@pytest.mark.parametrize("bad_value", [np.nan, np.inf, -np.inf])
@pytest.mark.parametrize("use_pandas", [True, False])
def test_nonfinite_sigma_raises(bad_value, use_pandas):
    endog, exog = _finite_check_data(use_pandas)
    sigma = np.ones(100)
    sigma[-2:] = bad_value
    if use_pandas:
        sigma = pd.Series(sigma)
    with pytest.raises(MissingDataError, match="sigma contains inf or nans"):
        GLS(endog, exog, sigma=sigma)
    with pytest.raises(MissingDataError, match="sigma contains inf or nans"):
        GLS(endog, exog, sigma=bad_value)


@pytest.mark.parametrize(
    "bad_value, missing",
    [
        (np.nan, "none"),
        (np.inf, "none"),
        (-np.inf, "none"),
        # with missing="drop" a nan variance drops the observation
        (np.inf, "drop"),
        (-np.inf, "drop"),
    ],
)
@pytest.mark.parametrize("use_pandas", [True, False])
def test_nonfinite_sigma_2d_raises(bad_value, missing, use_pandas):
    # A 2-d sigma raised the ValueError of the Cholesky factorization
    endog, exog = _finite_check_data(use_pandas)
    sigma = 0.5 ** toeplitz(np.arange(100))
    sigma[3, 3] = bad_value
    if use_pandas:
        sigma = pd.DataFrame(sigma)
    with pytest.raises(MissingDataError, match="sigma contains inf or nans"):
        GLS(endog, exog, sigma=sigma, missing=missing)


@pytest.mark.parametrize("use_pandas", [True, False])
def test_nonfinite_weights_sigma_missing_drop(use_pandas):
    endog, exog = _finite_check_data(use_pandas)
    weights = np.ones(100)
    weights[-2:] = np.nan
    if use_pandas:
        weights = pd.Series(weights)
    res = WLS(endog, exog, weights=weights, missing="drop").fit()
    assert res.nobs == 98
    assert np.all(np.isfinite(np.asarray(res.params)))

    sigma = np.ones(100)
    sigma[-2:] = np.nan
    if use_pandas:
        sigma = pd.Series(sigma)
    res = GLS(endog, exog, sigma=sigma, missing="drop").fit()
    assert res.nobs == 98
    assert np.all(np.isfinite(np.asarray(res.params)))


def test_nonfinite_formula():
    data = pd.DataFrame(
        {"y": np.linspace(0, 1, 20) ** 2, "x": np.linspace(0, 1, 20)}
    )
    data.loc[4, "y"] = np.inf
    with pytest.raises(MissingDataError, match="endog contains inf or nans"):
        OLS.from_formula("y ~ x", data)
    data.loc[4, "y"] = np.nan
    res = OLS.from_formula("y ~ x", data).fit()
    assert res.nobs == 19


def test_finite_data_unchanged():
    # large but finite values and the default options are not affected
    endog, exog = _finite_check_data(False)
    res = OLS(1e150 * endog, exog).fit()
    assert np.all(np.isfinite(res.params))
    res = WLS(endog, exog, weights=np.linspace(1e-10, 1e10, 100)).fit()
    assert np.all(np.isfinite(res.params))
    res = GLS(endog, exog, sigma=np.linspace(1e-10, 1e10, 100)).fit()
    assert np.all(np.isfinite(res.params))


@pytest.mark.parametrize("cov_type", ["HC2", "HC3"])
@pytest.mark.parametrize(
    "n_dummies, scale, weighted",
    [(1, 1.0, False), (2, 1.0, False), (1, 1e6, False), (1, 1.0, True)],
)
def test_hc_leverage_one(cov_type, n_dummies, scale, weighted):
    # GH#10659: observations with leverage one gave arbitrary or inf HC2/HC3
    # standard errors. They do not affect the other parameters, so those
    # parameters must have the robust covariance of the regression without
    # these observations and dummies, and the dummies get nan.
    rng = np.random.default_rng(10659)
    nobs = 50
    x = rng.standard_normal(nobs)
    rows = np.arange(7, 7 + 5 * n_dummies, 5)
    dummies = np.zeros((nobs, n_dummies))
    dummies[rows, np.arange(n_dummies)] = scale
    endog = 1 + 2 * x + rng.standard_normal(nobs) * (1 + abs(x))
    exog = np.column_stack([np.ones(nobs), x, dummies])
    weights = np.linspace(0.5, 2, nobs) if weighted else np.ones(nobs)
    keep = np.ones(nobs, dtype=bool)
    keep[rows] = False

    with pytest.warns(ValueWarning, match="leverage one"):
        res = WLS(endog, exog, weights=weights).fit(cov_type=cov_type)
    res_drop = WLS(endog[keep], exog[keep, :2], weights=weights[keep]).fit(
        cov_type=cov_type
    )

    cov = res.cov_params()
    assert_allclose(cov[:2, :2], res_drop.cov_params(), rtol=1e-8)
    assert np.all(np.isnan(cov[2:, :]))
    assert np.all(np.isnan(cov[:, 2:]))
    # nan of the dummies does not propagate to tests that do not use them
    tt = res.t_test(np.eye(exog.shape[1])[1], future_shape=True)
    assert_allclose(tt.sd, res_drop.bse[1:2], rtol=1e-8)
    assert np.isnan(res.fvalue)
    res.summary()


@pytest.mark.parametrize("cov_type", ["HC2", "HC3"])
def test_hc_leverage_below_one_unchanged(cov_type):
    # No leverage-one observation: no warning and the textbook formula
    rng = np.random.default_rng(10659)
    exog = add_constant(rng.standard_normal((100, 3)))
    endog = exog.sum(1) + rng.standard_normal(100)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        res = OLS(endog, exog).fit()
        cov = getattr(res, "cov_" + cov_type)
    h = res.get_influence().hat_matrix_diag
    power = 1 if cov_type == "HC2" else 2
    pinv_x = np.linalg.pinv(exog)
    expected = pinv_x @ np.diag(res.resid**2 / (1 - h) ** power) @ pinv_x.T
    assert_allclose(cov, expected, rtol=1e-12)


def _issue_10659_data(seed):
    # Example of GH#10659: a dummy for a single observation has leverage one
    rng = np.random.default_rng(seed)
    nobs = 50
    x = rng.normal(size=nobs)
    d = np.zeros(nobs)
    d[7] = 1.0
    y = 1 + 2 * x + 3 * d + rng.normal(size=nobs)
    return y, add_constant(np.column_stack([x, d]))


@pytest.mark.parametrize("cov_type", ["HC2", "HC3"])
@pytest.mark.parametrize("seed", range(6))
def test_hc_leverage_one_issue(seed, cov_type):
    # GH#10659: the result depended on rounding (finite, inf, or a negative
    # 1 - h). It must be nan for the dummy for every seed, and the other
    # parameters must have the robust covariance without observation 7.
    y, exog = _issue_10659_data(seed)
    keep = np.arange(len(y)) != 7
    res = OLS(y, exog).fit()
    with pytest.warns(ValueWarning, match=r"Observations \[7\] have leverage one"):
        res_rob = res.get_robustcov_results(cov_type)
    res_drop = OLS(y[keep], exog[keep, :2]).fit(cov_type=cov_type)

    assert np.isnan(res_rob.bse[2])
    assert_allclose(res_rob.bse[:2], res_drop.bse, rtol=1e-10)
    assert_allclose(res_rob.cov_params()[:2, :2], res_drop.cov_params(), rtol=1e-10)


@pytest.mark.parametrize("cov_type", ["HC2", "HC3"])
def test_hc_leverage_one_warning_location(cov_type):
    # The warning points at the caller, not into statsmodels
    y, exog = _issue_10659_data(1)
    res = OLS(y, exog).fit()
    with pytest.warns(ValueWarning, match="leverage one") as record:
        res.get_robustcov_results(cov_type)
    assert all(w.filename == __file__ for w in record)


@pytest.mark.parametrize("cov_type", ["HC2", "HC3"])
@pytest.mark.parametrize("seed", range(10))
def test_hc_leverage_one_ill_conditioned(seed, cov_type):
    # Constant, calendar year and year**2 make the design ill-conditioned, so
    # that x_i (X'X)^{-1} x_i' of the dummy can be 1e-7 away from one. The
    # leverage-one observation must still be found for every seed.
    rng = np.random.default_rng(seed)
    nobs = 40
    year = np.arange(1980.0, 1980.0 + nobs)
    d = np.zeros(nobs)
    idx = rng.integers(nobs)
    d[idx] = 1.0
    exog = np.column_stack([np.ones(nobs), year, year**2, d])
    y = rng.standard_normal(nobs)
    keep = np.arange(nobs) != idx
    res = OLS(y, exog).fit()
    with pytest.warns(ValueWarning, match="leverage one"):
        res_rob = res.get_robustcov_results(cov_type)
    res_drop = OLS(y[keep], exog[keep, :3]).fit(cov_type=cov_type)

    assert np.isnan(res_rob.bse[3])
    assert_allclose(res_rob.bse[:3], res_drop.bse, rtol=1e-6)


@pytest.mark.parametrize("cov_type", ["HC2", "HC3"])
@pytest.mark.parametrize("seed", range(6))
@pytest.mark.parametrize("design", ["duplicated", "complement"])
def test_hc_leverage_one_rank_deficient(design, seed, cov_type):
    # The leverage only uses the first rank columns of the pivoted Q
    y, exog = _issue_10659_data(seed)
    const, x, d = exog.T
    if design == "duplicated":
        exog = np.column_stack([const, x, x, d])
        affected = np.array([False, False, False, True])
    else:
        # the minimum norm estimates of the constant and of both dummies
        # depend on observation 7
        exog = np.column_stack([const, x, d, 1 - d])
        affected = np.array([True, False, True, True])
    keep = d == 0
    with pytest.warns(SingularMatrixWarning, match="rank-deficient"):
        res = OLS(y, exog).fit()
    assert res.model.rank == 3
    with pytest.warns(ValueWarning, match=r"Observations \[7\] have leverage one"):
        res_rob = res.get_robustcov_results(cov_type)
    res_drop = OLS(y[keep], np.column_stack([const, x])[keep]).fit(cov_type=cov_type)

    assert_equal(np.isnan(res_rob.bse), affected)
    # a duplicated x shares its coefficient equally between both columns
    if design == "duplicated":
        expected = res_drop.bse[[0, 1, 1]] / [1, 2, 2]
    else:
        expected = res_drop.bse[[1]]
    assert_allclose(res_rob.bse[~affected], expected, rtol=1e-10)


@pytest.mark.parametrize("cov_type", ["HC2", "HC3"])
def test_hc_high_leverage_below_one_finite(cov_type):
    # A legitimate high-leverage observation with 1 - h of about 1e-6 is not
    # leverage one. It keeps its HC2/HC3 weight and all variances are finite.
    rng = np.random.default_rng(10659)
    nobs = 50
    x = rng.standard_normal(nobs)
    x[7] = 7000.0
    exog = add_constant(x)
    y = 1 + 2 * x + rng.standard_normal(nobs)
    q, _ = np.linalg.qr(exog)
    h = (q**2).sum(1)
    assert 1e-7 < 1 - h[7] < 1e-5

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        res_rob = OLS(y, exog).fit().get_robustcov_results(cov_type)
    resid = res_rob.resid
    power = 1 if cov_type == "HC2" else 2
    pinv_x = np.linalg.pinv(exog)
    expected = pinv_x @ np.diag(resid**2 / (1 - h) ** power) @ pinv_x.T
    assert np.all(np.isfinite(res_rob.bse))
    assert_allclose(res_rob.cov_params(), expected, rtol=1e-6)


def test_hc_leverage_one_cov_params_r_matrix():
    # nan of the dummy only propagates to restrictions that use it, and
    # 1-D r_matrix and other give the same shapes as without nan
    y, exog = _issue_10659_data(0)
    with pytest.warns(ValueWarning, match="leverage one"):
        res = OLS(y, exog).fit(cov_type="HC3")
    cov = res.cov_params()

    c1 = res.cov_params(r_matrix=[0, 1, 0])
    assert np.ndim(c1) == 0
    assert_allclose(c1, cov[1, 1], rtol=1e-12)
    assert np.isnan(res.cov_params(r_matrix=[0, 0, 1]))

    c2 = res.cov_params(r_matrix=[[1, 0, 0], [0, 1, 0]], other=[0, 1, 0])
    assert c2.shape == (2,)
    assert_allclose(c2, cov[:2, 1], rtol=1e-12)
    c3 = res.cov_params(r_matrix=[0, 1, 0], other=[[1, 0, 0], [0, 0, 1]])
    assert c3.shape == (2,)
    assert_allclose(c3[0], cov[1, 0], rtol=1e-12)
    assert np.isnan(c3[1])


@pytest.mark.parametrize("cov_type", ["HC2", "HC3"])
def test_hc_leverage_one_sandwich_covariance(cov_type):
    # The functions in sandwich_covariance use the same leverage-one rule
    import statsmodels.stats.sandwich_covariance as sw

    y, exog = _issue_10659_data(1)
    res = OLS(y, exog).fit()
    func = sw.cov_hc2 if cov_type == "HC2" else sw.cov_hc3
    with pytest.warns(ValueWarning, match="leverage one"):
        cov = func(res)
    with pytest.warns(ValueWarning, match="leverage one"):
        expected = res.get_robustcov_results(cov_type).cov_params()
    assert np.all(np.isnan(cov[2, :]))
    assert np.all(np.isnan(cov[:, 2]))
    assert_allclose(cov[:2, :2], expected[:2, :2], rtol=1e-12)


def _chol_fit_data(nobs=400, k_vars=5, seed=20240724):
    # columns with very different scales, a constant and a correlated pair
    rng = np.random.default_rng(seed)
    exog = rng.standard_normal((nobs, k_vars - 1))
    exog[:, 1] = 0.7 * exog[:, 0] + 0.3 * exog[:, 1]
    exog[:, 2] *= 1e3
    exog[:, 3] *= 1e-2
    exog = add_constant(exog, prepend=True)
    beta = np.linspace(1.0, -1.0, k_vars)
    endog = exog @ beta + 0.5 * rng.standard_normal(nobs)
    weights = rng.uniform(0.5, 3.0, nobs)
    sigma = toeplitz(0.6 ** np.arange(nobs))
    return endog, exog, weights, sigma


def _chol_fit_models(model_name, nobs=400):
    endog, exog, weights, sigma = _chol_fit_data(nobs=nobs)
    if model_name == "ols":
        return lambda: OLS(endog, exog)
    elif model_name == "wls":
        return lambda: WLS(endog, exog, weights=weights)
    else:
        return lambda: GLS(endog, exog, sigma=sigma)


@pytest.mark.parametrize("model_name", ["ols", "wls", "gls"])
@pytest.mark.parametrize("reference", ["pinv", "qr"])
def test_fit_chol_matches_pinv_and_qr(model_name, reference):
    # GH#9317: solving the normal equations gives the same results as the
    # pseudoinverse and the QR factorization on a well conditioned design
    make_model = _chol_fit_models(model_name)
    res_chol = make_model().fit(method="chol")
    res_ref = make_model().fit(method=reference)

    for attr in (
        "params",
        "bse",
        "tvalues",
        "normalized_cov_params",
        "fittedvalues",
        "ssr",
        "llf",
        "rsquared",
        "centered_tss",
    ):
        assert_allclose(getattr(res_chol, attr), getattr(res_ref, attr), rtol=1e-9)
    scale = np.sqrt(res_ref.scale)
    assert_allclose(res_chol.resid, res_ref.resid, rtol=1e-9, atol=1e-9 * scale)
    assert_allclose(res_chol.wresid, res_ref.wresid, rtol=1e-9, atol=1e-9 * scale)
    assert_allclose(res_chol.cov_params(), res_ref.cov_params(), rtol=1e-9)
    assert res_chol.model.rank == res_ref.model.rank == res_chol.model.exog.shape[1]
    assert res_chol.df_model == res_ref.df_model
    assert res_chol.df_resid == res_ref.df_resid
    # the singular values are computed from X'X, which loses about half of
    # the digits of the small ones
    assert_allclose(
        res_chol.model.wexog_singular_values,
        res_ref.model.wexog_singular_values,
        rtol=1e-6,
    )
    assert_allclose(res_chol.condition_number, res_ref.condition_number, rtol=1e-6)


@pytest.mark.parametrize("model_name", ["ols", "wls", "gls"])
def test_fit_chol_pinv_wexog_lazy(model_name):
    # the pseudoinverse is not computed by fit, but is available on demand
    # and the covariance estimators that use it give the same results
    make_model = _chol_fit_models(model_name)
    model = make_model()
    res_chol = model.fit(method="chol")
    assert model.__dict__["_pinv_wexog"] is None
    pinv_wexog = model.pinv_wexog
    assert pinv_wexog.shape == model.wexog.T.shape
    assert model.__dict__["_pinv_wexog"] is pinv_wexog
    assert_allclose(pinv_wexog, np.linalg.pinv(model.wexog), rtol=1e-9, atol=1e-14)

    res_pinv = make_model().fit()
    for cov_type in ("HC0", "HC1", "HC2", "HC3"):
        assert_allclose(
            getattr(res_chol, cov_type + "_se"),
            getattr(res_pinv, cov_type + "_se"),
            rtol=1e-9,
        )
    groups = np.arange(model.nobs) % 20
    res_chol_cl = make_model().fit(method="chol", cov_type="cluster",
                                   cov_kwds={"groups": groups})
    res_pinv_cl = make_model().fit(cov_type="cluster", cov_kwds={"groups": groups})
    assert_allclose(res_chol_cl.bse, res_pinv_cl.bse, rtol=1e-9)
    if model_name != "gls":
        from statsmodels.stats.outliers_influence import OLSInfluence

        infl_chol = OLSInfluence(res_chol)
        infl_pinv = OLSInfluence(res_pinv)
        assert_allclose(
            infl_chol.hat_matrix_diag, infl_pinv.hat_matrix_diag, rtol=1e-9
        )
        assert_allclose(
            infl_chol.cooks_distance[0], infl_pinv.cooks_distance[0], rtol=1e-8
        )


@pytest.mark.parametrize("method", ["pinv", "qr", "chol"])
def test_pinv_wexog_delete(method):
    # Deleting pinv_wexog drops the stored pseudoinverse. After a chol fit it
    # is computed again from the Cholesky factor when it is used next.
    endog, exog, _, _ = _chol_fit_data(nobs=60)
    model = OLS(endog, exog)
    model.fit(method=method)
    # atol for the entries of the pseudoinverse that are close to zero
    assert_allclose(model.pinv_wexog, np.linalg.pinv(model.wexog), rtol=1e-9,
                    atol=1e-14)
    del model.pinv_wexog
    if method == "chol":
        assert_allclose(model.pinv_wexog, np.linalg.pinv(model.wexog),
                        rtol=1e-9, atol=1e-14)
    else:
        assert model.pinv_wexog is None


def test_fit_chol_refit_resets_state():
    # the model state after fit does not depend on the method of an earlier fit
    endog, exog, _, _ = _chol_fit_data()
    model = OLS(endog, exog)
    res_pinv = model.fit()
    pinv_wexog = model.pinv_wexog
    res_chol = model.fit(method="chol")
    assert model.__dict__["_pinv_wexog"] is None
    assert_allclose(res_chol.params, res_pinv.params, rtol=1e-9)
    res_qr = model.fit(method="qr")
    assert model.__dict__["_pinv_wexog"] is not None
    assert not model._pinv_wexog_lazy
    assert_allclose(model.pinv_wexog, pinv_wexog, rtol=1e-9, atol=1e-14)
    assert_allclose(res_qr.params, res_pinv.params, rtol=1e-9)


def test_fit_chol_summary_pickle_remove_data():
    endog, exog, _, _ = _chol_fit_data()
    res = OLS(endog, exog).fit(method="chol")
    assert isinstance(res.summary(), Summary)
    res_unpickled = pickle.loads(pickle.dumps(res))
    assert_allclose(res_unpickled.params, res.params)
    assert_allclose(res_unpickled.HC0_se, res.HC0_se)
    res.remove_data()
    assert res.model.pinv_wexog is None
    assert isinstance(res.summary(), Summary)


def test_fit_chol_remove_data_does_not_compute_pinv_wexog(monkeypatch):
    # remove_data must not compute the k x n pseudoinverse that a chol fit
    # did not need, only to delete it again
    endog, exog, _, _ = _chol_fit_data()
    model = OLS(endog, exog)
    res = model.fit(method="chol")
    params = np.asarray(res.params).copy()
    bse = np.asarray(res.bse).copy()
    # summary needs data, so it has to be computed before remove_data
    assert isinstance(res.summary(), Summary)

    computed = []
    pinv_wexog = RegressionModel.pinv_wexog

    def getter(self):
        computed.append(True)
        return pinv_wexog.fget(self)

    monkeypatch.setattr(
        RegressionModel,
        "pinv_wexog",
        property(getter, pinv_wexog.fset, pinv_wexog.fdel),
    )
    res.remove_data()
    assert not computed
    assert model.__dict__["_pinv_wexog"] is None
    assert model.wexog is None
    monkeypatch.undo()

    assert model.pinv_wexog is None
    assert_allclose(res.params, params)
    assert_allclose(res.bse, bse)
    assert_allclose(res.predict(exog[:3]), exog[:3] @ params)
    assert isinstance(res.summary(), Summary)


@pytest.mark.parametrize("perturbation", [0.0, 1e-9])
def test_fit_chol_collinear_uses_pinv(perturbation):
    # a column that is (nearly) a linear combination of other columns
    endog, exog, _, _ = _chol_fit_data()
    rng = np.random.default_rng(5)
    extra = exog[:, 1] - 2 * exog[:, 3] + perturbation * rng.standard_normal(len(endog))
    exog = np.column_stack((exog, extra))
    with pytest.warns(SingularMatrixWarning) as record:
        res_chol = OLS(endog, exog).fit(method="chol")
    assert any("Using pinv" in str(w.message) for w in record)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", SingularMatrixWarning)
        res_pinv = OLS(endog, exog).fit()
    assert_allclose(res_chol.params, res_pinv.params, rtol=1e-12, atol=1e-12)
    assert_allclose(res_chol.bse, res_pinv.bse, rtol=1e-12)
    assert res_chol.model.rank == res_pinv.model.rank
    assert not res_chol.model._pinv_wexog_lazy
    assert res_chol.model.__dict__["_pinv_wexog"] is not None
    assert res_chol.df_resid == res_pinv.df_resid


def test_fit_chol_zero_column_uses_pinv():
    endog, exog, _, _ = _chol_fit_data()
    exog = np.column_stack((exog, np.zeros(len(endog))))
    with pytest.warns(SingularMatrixWarning) as record:
        res_chol = OLS(endog, exog).fit(method="chol")
    assert any("Using pinv" in str(w.message) for w in record)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", SingularMatrixWarning)
        res_pinv = OLS(endog, exog).fit()
    assert_allclose(res_chol.params, res_pinv.params, rtol=1e-12, atol=1e-12)
    assert res_chol.model.rank == res_pinv.model.rank == exog.shape[1] - 1


def test_fit_chol_longley():
    # ill conditioned, but not collinear by the tolerance of R's lm; the
    # normal equations lose about half of the digits of the pseudoinverse
    data = longley.load()
    endog = np.asarray(data.endog)
    exog = add_constant(np.asarray(data.exog), prepend=False)
    with warnings.catch_warnings():
        warnings.simplefilter("error", SingularMatrixWarning)
        res_chol = OLS(endog, exog).fit(method="chol")
    res_pinv = OLS(endog, exog).fit()
    assert res_chol.model.rank == exog.shape[1]
    assert_allclose(res_chol.params, res_pinv.params, rtol=1e-6)
    assert_allclose(res_chol.bse, res_pinv.bse, rtol=1e-6)
    assert_allclose(res_chol.ssr, res_pinv.ssr, rtol=1e-8)


@pytest.mark.parametrize(
    "dtypes",
    [("float32", "float32"), ("float32", "float64"), ("float64", "float32")],
    ids=["float32", "float32-endog", "float32-exog"],
)
def test_fit_chol_float32(dtypes):
    # float32 data are not converted: the normal equations are formed in
    # single precision and the results agree with those of pinv to the
    # precision of float32 on a well conditioned design
    endog, exog, _, _ = _chol_fit_data()
    endog = endog.astype(dtypes[0])
    exog = exog.astype(dtypes[1])
    res_chol = OLS(endog, exog).fit(method="chol")
    res_pinv = OLS(endog, exog).fit()
    # float32 has a relative precision of 1.2e-7 and the design has a
    # condition number of about 5 after scaling its columns to unit norm. The
    # differences between the two methods in float32 are up to 4e-3 standard
    # errors, so the parameters are compared in units of the standard errors
    # (one coefficient is close to zero, which rules out rtol) with a margin
    se = np.asarray(res_pinv.bse)
    assert_allclose(res_chol.params / se, res_pinv.params / se, atol=2e-2)
    assert_allclose(res_chol.bse, res_pinv.bse, rtol=1e-4)
    assert_allclose(
        res_chol.normalized_cov_params, res_pinv.normalized_cov_params, rtol=1e-4
    )
    assert res_chol.model.rank == exog.shape[1]


def test_fit_chol_glsar_iterative_fit():
    # iterative_fit passes method to the last fit, the iterations use pinv
    rng = np.random.default_rng(20241119)
    nobs = 300
    exog = add_constant(rng.standard_normal((nobs, 3)))
    errors = lfilter([1.0], [1.0, -0.5], rng.standard_normal(nobs))
    endog = exog @ np.array([1.0, 2.0, -1.0, 0.5]) + errors

    model_pinv = GLSAR(endog, exog, rho=1)
    res_pinv = model_pinv.iterative_fit(maxiter=3)
    model_chol = GLSAR(endog, exog, rho=1)
    res_chol = model_chol.iterative_fit(maxiter=3, method="chol")

    assert model_chol._pinv_wexog_lazy
    assert model_chol.__dict__["_pinv_wexog"] is None
    assert not model_pinv._pinv_wexog_lazy
    assert_allclose(model_chol.rho, model_pinv.rho, rtol=1e-9)
    assert_allclose(res_chol.params, res_pinv.params, rtol=1e-9)
    assert_allclose(res_chol.bse, res_pinv.bse, rtol=1e-9)
    assert_allclose(res_chol.history["params"][-1], res_pinv.history["params"][-1],
                    rtol=1e-9)
    assert res_chol.iter == res_pinv.iter == 3
    assert res_chol.converged == res_pinv.converged


def test_fit_chol_memory():
    # fit does not allocate an array of the size of the design matrix
    import tracemalloc

    nobs, k_vars = 50000, 8
    rng = np.random.default_rng(99)
    exog = add_constant(rng.standard_normal((nobs, k_vars - 1)))
    endog = exog.sum(1) + rng.standard_normal(nobs)
    model = OLS(endog, exog)

    def peak_memory(**kwargs):
        # tracing may already be on, for example with PYTHONTRACEMALLOC=1, so
        # measure the peak relative to the memory traced before the fit
        tracemalloc.reset_peak()
        baseline = tracemalloc.get_traced_memory()[0]
        model.fit(**kwargs)
        return tracemalloc.get_traced_memory()[1] - baseline

    was_tracing = tracemalloc.is_tracing()
    if not was_tracing:
        tracemalloc.start()
    try:
        peak_chol = peak_memory(method="chol")
        peak_pinv = peak_memory()
    finally:
        if not was_tracing:
            tracemalloc.stop()
    assert peak_chol < 0.5 * exog.nbytes
    assert peak_pinv > 2 * exog.nbytes


def _duplicated_constant_data(nobs, seed):
    rng = np.random.default_rng(seed)
    exog = np.column_stack(
        [np.ones(nobs), np.ones(nobs), rng.standard_normal((nobs, 3))]
    )
    endog = exog @ np.array([1.0, 2.0, 0.5, -1.0, 2.0]) + rng.standard_normal(nobs)
    return endog, exog


@pytest.mark.parametrize("method", ["pinv", "qr"])
@pytest.mark.parametrize("nobs", [100, 1000, 6000])
def test_rank_deficient_exog_detected(method, nobs):
    # The smallest singular value of an exactly rank deficient design is a
    # few eps times the largest and does not depend on nobs. A rank cutoff that
    # does not grow with nobs missed the duplicated constant from about 1000
    # observations and returned parameters of the order of 1e12.
    endog, exog = _duplicated_constant_data(nobs, 20261108 + nobs)
    mod = OLS(endog, exog)
    with pytest.warns(SingularMatrixWarning):
        res = mod.fit(method=method)
    assert mod.rank == 4
    assert res.df_resid == nobs - 4
    # minimum-norm solution
    expected = np.linalg.lstsq(exog, endog, rcond=None)[0]
    assert_allclose(res.params, expected, atol=1e-8)
    assert_allclose(res.params[0], res.params[1])
    assert np.all(np.asarray(res.bse) < 1)


@pytest.mark.parametrize("nobs", [100, 6000])
def test_qr_matches_pinv_rank_deficient(nobs):
    endog, exog = _duplicated_constant_data(nobs, 77 + nobs)
    with pytest.warns(SingularMatrixWarning):
        res_pinv = OLS(endog, exog).fit()
    with pytest.warns(SingularMatrixWarning):
        res_qr = OLS(endog, exog).fit(method="qr")
    assert res_qr.model.rank == res_pinv.model.rank
    assert_allclose(res_qr.params, res_pinv.params, atol=1e-8)
    assert_allclose(res_qr.bse, res_pinv.bse, rtol=1e-6)
    assert_allclose(
        res_qr.model.pinv_wexog, res_pinv.model.pinv_wexog, rtol=1e-6, atol=1e-8
    )
    assert_allclose(
        res_qr.model.wexog_singular_values,
        res_pinv.model.wexog_singular_values,
        rtol=1e-8,
    )


@pytest.mark.parametrize("level", [1e3, 1e4])
def test_qr_covariance_ill_conditioned(level):
    # The covariance was computed as inv(R'R), which squares the condition
    # number of the design and lost about twice as many digits as pinv.
    rng = np.random.default_rng(31)
    nobs, k = 200, 5
    exog = np.column_stack(
        [np.ones(nobs)] + [level + rng.standard_normal(nobs) for _ in range(k - 1)]
    )
    endog = exog @ np.arange(1.0, k + 1) + rng.standard_normal(nobs)
    res_pinv = OLS(endog, exog).fit()
    res_qr = OLS(endog, exog).fit(method="qr")
    assert_allclose(res_qr.bse, res_pinv.bse, rtol=1e-10)
    assert_allclose(res_qr.params, res_pinv.params, rtol=1e-8)
    assert_allclose(
        res_qr.model.normalized_cov_params,
        res_pinv.model.normalized_cov_params,
        rtol=1e-8,
        atol=1e-12 * np.max(np.abs(res_pinv.model.normalized_cov_params)),
    )


@pytest.mark.parametrize("method", ["pinv", "qr"])
def test_ill_conditioned_full_rank_not_flagged(method):
    # condition number about 4e8, far below 1 / (nobs * eps)
    rng = np.random.default_rng(32)
    nobs, k = 100000, 5
    exog = np.column_stack(
        [np.ones(nobs)] + [1e4 + rng.standard_normal(nobs) for _ in range(k - 1)]
    )
    endog = exog @ np.arange(1.0, k + 1) + rng.standard_normal(nobs)
    mod = OLS(endog, exog)
    with warnings.catch_warnings():
        warnings.simplefilter("error", SingularMatrixWarning)
        mod.fit(method=method)
    assert mod.rank == k


def _gdp_in_dollars_data(nobs, seed):
    # A cross-country regression with GDP in current US dollars next to a
    # constant and a rate. The column norms differ by about 1e13, and so do
    # the singular values of the design, but the design is far from
    # rank-deficient once its columns are scaled to unit norm.
    rng = np.random.default_rng(seed)
    gdp = np.exp(rng.uniform(np.log(1e9), np.log(2e13), nobs))
    rate = rng.uniform(0.0, 0.15, nobs)
    exog = np.column_stack([np.ones(nobs), gdp, rate])
    endog = 2.0 + 3e-13 * gdp - 4.0 * rate + rng.standard_normal(nobs)
    return endog, exog


def _scaled_lstsq(exog, endog):
    # least squares from the design with columns scaled to unit norm, which
    # is well conditioned in these tests
    scale = np.linalg.norm(exog, axis=0)
    return np.linalg.lstsq(exog / scale, endog, rcond=None)[0] / scale


@pytest.mark.parametrize("method", ["pinv", "qr"])
def test_rank_of_badly_scaled_design(method):
    # The rank was decided on the singular values of the unscaled design. With
    # GDP in dollars the smallest is about 1e-14 times the largest, below the
    # cutoff max(nobs, k) * eps, and the design was treated as having rank 1
    # with all parameters wrong. GH 9465
    nobs = 1000
    endog, exog = _gdp_in_dollars_data(nobs, 20261222)
    mod = OLS(endog, exog)
    with warnings.catch_warnings():
        warnings.simplefilter("error", SingularMatrixWarning)
        res = mod.fit(method=method)
    assert mod.rank == 3
    assert res.df_model == 2
    assert res.df_resid == nobs - 3
    assert_allclose(res.params, _scaled_lstsq(exog, endog), rtol=1e-10)
    scale = np.linalg.norm(exog, axis=0)
    scaled = exog / scale
    cov = np.linalg.inv(scaled.T @ scaled) / np.outer(scale, scale)
    assert_allclose(res.normalized_cov_params, cov, rtol=1e-10)
    # a change of units only rescales the parameters and standard errors
    units = np.array([1.0, 1e-9, 100.0])
    res_units = OLS(endog, exog * units).fit(method=method)
    assert res_units.model.rank == 3
    assert_allclose(res_units.params, res.params / units, rtol=1e-10)
    assert_allclose(res_units.bse, res.bse / units, rtol=1e-10)


@pytest.mark.parametrize("method", ["pinv", "qr"])
def test_rank_deficient_badly_scaled_design_min_norm(method):
    # The constant equals the sum of the two group dummies, GDP in dollars is
    # not collinear with them. The rank is 3, and the parameters are the
    # minimum-norm solution of the unscaled design: the group means and the
    # slope are identified, and the constant is a third of the sum of the two
    # group means.
    nobs = 1000
    rng = np.random.default_rng(20261223)
    group = rng.integers(0, 2, nobs).astype(float)
    gdp = np.exp(rng.uniform(np.log(1e9), np.log(2e13), nobs))
    exog = np.column_stack([np.ones(nobs), group, 1 - group, gdp])
    endog = 1.0 + 0.5 * group + 3e-13 * gdp + rng.standard_normal(nobs)
    mod = OLS(endog, exog)
    with pytest.warns(SingularMatrixWarning):
        res = mod.fit(method=method)
    assert mod.rank == 3
    assert res.df_resid == nobs - 3
    mean1, mean2, slope = _scaled_lstsq(exog[:, 1:], endog)
    const = (mean1 + mean2) / 3
    expected = np.array([const, mean1 - const, mean2 - const, slope])
    assert_allclose(res.params, expected, rtol=1e-10)


def test_df_before_fit_uses_rank_of_fit():
    # The degrees of freedom read before fit used the rank of the unscaled
    # and unweighted exog, and fit then kept them. GH 9465
    nobs = 1000
    endog, exog = _gdp_in_dollars_data(nobs, 20261224)
    mod = OLS(endog, exog)
    assert mod.df_model == 2
    assert mod.df_resid == nobs - 3
    res = mod.fit()
    assert (res.df_model, res.df_resid) == (2, nobs - 3)
    # A group that has weight zero has a dummy that is zero in the whitened
    # design, which fit treats as rank-deficient
    rng = np.random.default_rng(20261225)
    group = (np.arange(nobs) % 4 == 0).astype(float)
    exog = np.column_stack([np.ones(nobs), rng.standard_normal(nobs), group])
    endog = exog @ [1.0, 2.0, 3.0] + rng.standard_normal(nobs)
    mod = WLS(endog, exog, weights=1.0 - group)
    df_before = (mod.df_model, mod.df_resid)
    with pytest.warns(SingularMatrixWarning):
        res = mod.fit()
    assert mod.rank == 2
    assert df_before == (1, nobs - 2)
    assert (res.df_model, res.df_resid) == df_before


def test_compare_nested_badly_scaled_regressors():
    # The nesting check decided the rank of the combined design of the two
    # models on its unscaled columns, and with GDP in dollars it warned that
    # nested models were not nested
    nobs = 1000
    endog, exog = _gdp_in_dollars_data(nobs, 20261226)
    full = OLS(endog, exog).fit()
    restricted = OLS(endog, exog[:, :2]).fit()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        fval, _, df_diff = full.compare_f_test(restricted)
        lr, _, _ = full.compare_lr_test(restricted)
    assert df_diff == 1
    ssr_full = np.sum((endog - exog @ _scaled_lstsq(exog, endog)) ** 2)
    ssr_restr = np.sum((endog - exog[:, :2] @ _scaled_lstsq(exog[:, :2], endog)) ** 2)
    assert_allclose(fval, (ssr_restr - ssr_full) / (ssr_full / (nobs - 3)), rtol=1e-8)
    assert_allclose(lr, nobs * np.log(ssr_restr / ssr_full), rtol=1e-8)


@pytest.mark.parametrize("value", [0.0, 101.37, 123.456])
@pytest.mark.parametrize("use_series", [False, True])
@pytest.mark.parametrize("model", [OLS, WLS])
def test_rsquared_constant_endog(value, use_series, model):
    # GH#10647: a constant dependent variable should not produce a large
    # negative or infinite R-squared when a constant is in the model.
    # This includes values whose mean is not exactly representable.
    nobs = 250
    y = np.full(nobs, value)
    if use_series:
        y = pd.Series(y, name="y")
    x = add_constant(np.arange(nobs, dtype=float))
    res = model(y, x).fit()
    assert np.isnan(res.rsquared)
    assert np.isnan(res.rsquared_adj)


def test_rsquared_nonconstant_endog():
    nobs = 250
    y = np.arange(nobs, dtype=float)
    x = add_constant(y)
    res = OLS(y, x).fit()
    assert np.isfinite(res.rsquared)
    assert res.rsquared > 0.99


@pytest.mark.parametrize("value", [0.0, 101.37, 123.456])
@pytest.mark.parametrize("cov_type", ["nonrobust", "HC0"])
@pytest.mark.parametrize("model", [OLS, WLS])
def test_fvalue_constant_endog(value, cov_type, model):
    # As rsquared in GH#10647: with a constant dependent variable, the F
    # statistic was a number made of rounding noise: -239.6 with a p-value of
    # 1 for 123.456, and 7.6 with a p-value of 0.006 with HC0. For 0 it was
    # nan with a RuntimeWarning.
    nobs = 250
    y = np.full(nobs, value)
    x = add_constant(np.arange(nobs, dtype=float))
    res = model(y, x).fit(cov_type=cov_type)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert np.isnan(res.fvalue)
        assert np.isnan(res.f_pvalue)
    assert np.isnan(res.rsquared)
    # the summary reports the nan; the log likelihood of an exact fit is -inf.
    # The residuals are rounding errors, whose skewness and kurtosis can lose
    # precision, depending on the platform (Pyodide)
    with (
        np.errstate(divide="ignore", invalid="ignore"),
        warns_or_none(RuntimeWarning, match="Precision loss occurred in moment"),
    ):
        assert "nan" in str(res.summary())


@pytest.mark.parametrize("value", [0.0, 101.37, 123.456])
def test_constant_endog_zero_weights(value):
    # Observations with weight 0 do not enter the fit: the dependent variable
    # is constant if it is constant over the others. Before, rsquared was -inf.
    nobs = 250
    rng = np.random.default_rng(10647)
    y = np.full(nobs, value)
    y[:50] = rng.standard_normal(50)
    weights = np.ones(nobs)
    weights[:50] = 0.0
    x = add_constant(np.arange(nobs, dtype=float))
    res = WLS(y, x, weights=weights).fit()
    assert np.isnan(res.rsquared)
    assert np.isnan(res.rsquared_adj)
    assert np.isnan(res.fvalue)
    assert np.isnan(res.f_pvalue)


@pytest.mark.parametrize("value", [0.0, 123.456])
def test_constant_endog_one_different_weighted(value):
    # one observation that differs, and has a weight, makes y not constant
    nobs = 250
    y = np.full(nobs, value)
    y[10] = value + 1.0
    x = add_constant(np.arange(nobs, dtype=float))
    for res in (OLS(y, x).fit(), WLS(y, x, weights=np.ones(nobs)).fit()):
        assert np.isfinite(res.rsquared)
        assert np.isfinite(res.fvalue)
        assert np.isfinite(res.f_pvalue)
    # the same observation with weight 0 is not used, y is constant
    weights = np.ones(nobs)
    weights[10] = 0.0
    res = WLS(y, x, weights=weights).fit()
    assert np.isnan(res.rsquared)
    assert np.isnan(res.fvalue)


@pytest.mark.parametrize("model", [OLS, WLS])
def test_constant_endog_no_constant_in_model(model):
    # without a constant in the model the sums of squares are not centered, and
    # a constant y is fine
    nobs = 250
    y = np.full(nobs, 123.456)
    x = np.arange(nobs, dtype=float)[:, None] % 7
    res = model(y, x).fit()
    assert np.isfinite(res.rsquared)
    assert np.isfinite(res.fvalue)
    assert np.isfinite(res.f_pvalue)


@pytest.mark.parametrize("cov_type", ["nonrobust", "HC1"])
@pytest.mark.parametrize("k_vars", [1, 2])
def test_scalar_statistics_are_float(k_vars, cov_type):
    x = np.random.default_rng(0).normal(size=(20, 3))
    exog = np.column_stack((np.ones(20), x[:, 1:]))[:, :k_vars]
    res = OLS(x[:, 0], exog).fit(cov_type=cov_type)
    names = ["aic", "bic", "llf", "ssr", "ess", "scale", "rsquared", "rsquared_adj"]
    names += ["centered_tss", "uncentered_tss", "mse_model", "mse_resid", "mse_total"]
    names += ["fvalue", "f_pvalue", "condition_number"]
    for name in names:
        assert is_python_float(getattr(res, name)), name


def test_fvalue_zero_mse_resid():
    # the fit and the residuals are exactly 0
    res = OLS(np.zeros(8), np.arange(8.0)).fit()
    assert res.mse_resid == 0
    with np.errstate(divide="ignore", invalid="ignore"):
        assert np.isnan(res.fvalue)
        assert np.isnan(res.f_pvalue)


def test_compare_f_test_same_model():
    x = np.random.default_rng(0).normal(size=(20, 2))
    res = OLS(x[:, 0], x[:, 1]).fit()
    with np.errstate(divide="ignore", invalid="ignore"):
        f_value, p_value, df_diff = res.compare_f_test(res)
    assert np.isnan(f_value)
    assert np.isnan(p_value)
    assert df_diff == 0
