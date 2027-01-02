import pickle
import warnings

import numpy as np
import numpy.testing as npt
import pandas as pd
import pytest
from scipy import stats

from statsmodels import option_context
import statsmodels.api as sm
from statsmodels.nonparametric import kernel_regression
from statsmodels.nonparametric.kernel_regression import KernelReg
from statsmodels.nonparametric.tests.results.r_results import NONPARAMETRIC, NP
from statsmodels.tools.sm_exceptions import LabelMatchingWarning
from statsmodels.tools.testing import warns_or_none

nparam = sm.nonparametric

# The start of the bandwidth searches of 'cv_ls' and 'aic' changes after
# statsmodels 0.18 is released, see test_kernelreg_search_start_warns
pytestmark = pytest.mark.filterwarnings(
    "ignore:The bandwidth search of bw=:FutureWarning"
)


class KernelRegressionTestBase:
    @classmethod
    def setup_class(cls):
        nobs = 60
        rs = np.random.RandomState(123456)
        cls.o = rs.binomial(2, 0.7, size=(nobs, 1))
        cls.o2 = rs.binomial(3, 0.7, size=(nobs, 1))
        cls.c1 = rs.normal(size=(nobs, 1))
        cls.c2 = rs.normal(10, 1, size=(nobs, 1))
        cls.c3 = rs.normal(10, 2, size=(nobs, 1))
        cls.noise = rs.normal(size=(nobs, 1))
        b0 = 0.3
        b1 = 1.2
        b2 = 3.7  # regression coefficients
        cls.y = b0 + b1 * cls.c1 + b2 * cls.c2 + cls.noise
        cls.y2 = b0 + b1 * cls.c1 + b2 * cls.c2 + cls.o + cls.noise
        # Italy data from R's np package (the first 50 obs) R>> data (Italy)

        cls.Italy_gdp = [
            8.556,
            12.262,
            9.587,
            8.119,
            5.537,
            6.796,
            8.638,
            6.483,
            6.212,
            5.111,
            6.001,
            7.027,
            4.616,
            3.922,
            4.688,
            3.957,
            3.159,
            3.763,
            3.829,
            5.242,
            6.275,
            8.518,
            11.542,
            9.348,
            8.02,
            5.527,
            6.865,
            8.666,
            6.672,
            6.289,
            5.286,
            6.271,
            7.94,
            4.72,
            4.357,
            4.672,
            3.883,
            3.065,
            3.489,
            3.635,
            5.443,
            6.302,
            9.054,
            12.485,
            9.896,
            8.33,
            6.161,
            7.055,
            8.717,
            6.95,
        ]

        cls.Italy_year = [
            1951,
            1951,
            1951,
            1951,
            1951,
            1951,
            1951,
            1951,
            1951,
            1951,
            1951,
            1951,
            1951,
            1951,
            1951,
            1951,
            1951,
            1951,
            1951,
            1951,
            1951,
            1952,
            1952,
            1952,
            1952,
            1952,
            1952,
            1952,
            1952,
            1952,
            1952,
            1952,
            1952,
            1952,
            1952,
            1952,
            1952,
            1952,
            1952,
            1952,
            1952,
            1952,
            1953,
            1953,
            1953,
            1953,
            1953,
            1953,
            1953,
            1953,
        ]

        # OECD panel data from NP  R>> data(oecdpanel)
        cls.growth = [
            -0.0017584,
            0.00740688,
            0.03424461,
            0.03848719,
            0.02932506,
            0.03769199,
            0.0466038,
            0.00199456,
            0.03679607,
            0.01917304,
            -0.00221,
            0.00787269,
            0.03441118,
            -0.0109228,
            0.02043064,
            -0.0307962,
            0.02008947,
            0.00580313,
            0.00344502,
            0.04706358,
            0.03585851,
            0.01464953,
            0.04525762,
            0.04109222,
            -0.0087903,
            0.04087915,
            0.04551403,
            0.036916,
            0.00369293,
            0.0718669,
            0.02577732,
            -0.0130759,
            -0.01656641,
            0.00676429,
            0.08833017,
            0.05092105,
            0.02005877,
            0.00183858,
            0.03903173,
            0.05832116,
            0.0494571,
            0.02078484,
            0.09213897,
            0.0070534,
            0.08677202,
            0.06830603,
            -0.00041,
            0.0002856,
            0.03421225,
            -0.0036825,
        ]

        cls.oecd = [
            0,
            0,
            1,
            1,
            0,
            0,
            1,
            0,
            0,
            0,
            0,
            0,
            1,
            0,
            0,
            0,
            0,
            0,
            0,
            1,
            0,
            0,
            0,
            0,
            0,
            1,
            1,
            1,
            0,
            1,
            0,
            0,
            0,
            0,
            0,
            1,
            0,
            0,
            1,
            0,
            1,
            0,
            1,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
        ]


# the tests of the class pass the variables as a list, read with one
# column per observation until the deprecation ends
@pytest.mark.filterwarnings("ignore:(data|endog|exog) of shape:FutureWarning")
class TestKernelReg(KernelRegressionTestBase):
    def test_ordered_lc_cvls(self):
        model = nparam.KernelReg(
            endog=[self.Italy_gdp],
            exog=[self.Italy_year],
            reg_type="lc",
            var_type="o",
            bw="cv_ls",
        )
        sm_bw = model.bw
        R_bw = 0.1390096

        sm_mean, sm_mfx = model.fit()
        sm_mean = sm_mean[0:5]
        sm_mfx = sm_mfx[0:5]
        R_mean = 6.190486

        sm_R2 = model.r_squared()
        R_R2 = 0.1435323

        # CODE TO REPRODUCE IN R
        # library(np)
        # data(Italy)
        # attach(Italy)
        # bw <- npregbw(formula=gdp[1:50]~ordered(year[1:50]))
        npt.assert_allclose(sm_bw, R_bw, atol=1e-2)
        npt.assert_allclose(sm_mean, R_mean, atol=1e-2)
        npt.assert_allclose(sm_R2, R_R2, atol=1e-2)

    def test_continuousdata_lc_cvls(self):
        # cv_ls can visit bandwidths where the kernel weights underflow to 0
        with warns_or_none(RuntimeWarning, match="invalid value encountered in"):
            model = nparam.KernelReg(
                endog=[self.y],
                exog=[self.c1, self.c2],
                reg_type="lc",
                var_type="cc",
                bw="cv_ls",
            )
        # Bandwidth
        sm_bw = model.bw
        R_bw = [0.6163835, 0.1649656]
        # Conditional Mean
        sm_mean, sm_mfx = model.fit()
        sm_mean = sm_mean[0:5]
        sm_mfx = sm_mfx[0:5]
        R_mean = [31.49157, 37.29536, 43.72332, 40.58997, 36.80711]
        # R-Squared
        sm_R2 = model.r_squared()
        R_R2 = 0.956381720885

        npt.assert_allclose(sm_bw, R_bw, atol=1e-2)
        npt.assert_allclose(sm_mean, R_mean, atol=1e-2)
        npt.assert_allclose(sm_R2, R_R2, atol=1e-2)

    def test_continuousdata_ll_cvls(self):
        model = nparam.KernelReg(
            endog=[self.y],
            exog=[self.c1, self.c2],
            reg_type="ll",
            var_type="cc",
            bw="cv_ls",
        )

        sm_bw = model.bw
        R_bw = [1.717891, 2.449415]
        sm_mean, sm_mfx = model.fit()
        sm_mean = sm_mean[0:5]
        sm_mfx = sm_mfx[0:5]
        R_mean = [31.16003, 37.30323, 44.49870, 40.73704, 36.19083]

        sm_R2 = model.r_squared()
        R_R2 = 0.9336019

        npt.assert_allclose(sm_bw, R_bw, atol=1e-2)
        npt.assert_allclose(sm_mean, R_mean, atol=1e-2)
        npt.assert_allclose(sm_R2, R_R2, atol=1e-2)

    def test_continuous_mfx_ll_cvls(self):
        nobs = 200
        rs = np.random.RandomState(1234)
        C1 = rs.normal(size=(nobs,))
        C2 = rs.normal(2, 1, size=(nobs,))
        C3 = rs.beta(0.5, 0.2, size=(nobs,))
        noise = rs.normal(size=(nobs,))
        b0 = 3
        b1 = 1.2
        b2 = 3.7  # regression coefficients
        b3 = 2.3
        Y = b0 + b1 * C1 + b2 * C2 + b3 * C3 + noise
        bw_cv_ls = np.array([0.96075, 0.5682, 0.29835])
        model = nparam.KernelReg(
            endog=[Y], exog=[C1, C2, C3], reg_type="ll", var_type="ccc", bw=bw_cv_ls
        )
        sm_mean, sm_mfx = model.fit()
        sm_mean = sm_mean[0:5]
        npt.assert_allclose(sm_mfx[0, :], [b1, b2, b3], rtol=2e-1)

    def test_mixed_mfx_ll_cvls(self):
        nobs = 200
        rs = np.random.RandomState(1234)
        ovals = rs.binomial(2, 0.5, size=(nobs,))
        C1 = rs.normal(size=(nobs,))
        C2 = rs.normal(2, 1, size=(nobs,))
        noise = rs.normal(size=(nobs,))
        b0 = 3
        b1 = 1.2
        b2 = 3.7  # regression coefficients
        b3 = 2.3
        Y = b0 + b1 * C1 + b2 * C2 + b3 * ovals + noise
        bw_cv_ls = np.array([1.04726, 1.67485, 0.39852])
        model = nparam.KernelReg(
            endog=[Y],
            exog=[C1, C2, ovals],
            reg_type="ll",
            var_type="cco",
            bw=bw_cv_ls,
        )
        sm_mean, sm_mfx = model.fit()
        # TODO: add expected result
        sm_R2 = model.r_squared()  # noqa: F841
        npt.assert_allclose(sm_mfx[0, :2], [b1, b2], rtol=2e-1)
        # the estimator is not linear in the discrete variable
        assert np.isnan(sm_mfx[:, 2]).all()

    @pytest.mark.slow
    def test_mfx_nonlinear_ll_cvls(self):
        nobs = 200
        rs = np.random.RandomState(1234)
        C1 = rs.normal(size=(nobs,))
        C2 = rs.normal(2, 1, size=(nobs,))
        C3 = rs.beta(0.5, 0.2, size=(nobs,))
        noise = rs.normal(size=(nobs,))
        b0 = 3
        b1 = 1.2
        b3 = 2.3
        mean = b0 + b1 * C1 * C2 + b3 * C3
        model = nparam.KernelReg(
            endog=mean + noise,
            exog=np.column_stack([C1, C2, C3]),
            reg_type="ll",
            var_type="ccc",
            bw="cv_ls",
        )
        sm_mean, sm_mfx = model.fit()
        # The estimates follow the noiseless mean and the marginal effects
        assert np.corrcoef(sm_mean, mean)[0, 1] > 0.98
        assert np.corrcoef(sm_mfx[:, 0], b1 * C2)[0, 1] > 0.9
        assert np.corrcoef(sm_mfx[:, 1], b1 * C1)[0, 1] > 0.9

    @pytest.mark.joblib
    @pytest.mark.slow
    def test_continuous_cvls_efficient(self):
        nobs = 500
        rs = np.random.RandomState(12345)
        C1 = rs.normal(size=(nobs,))
        C2 = rs.normal(2, 1, size=(nobs,))
        b0 = 3
        b1 = 1.2
        b2 = 3.7  # regression coefficients
        Y = b0 + b1 * C1 + b2 * C2

        model_efficient = nparam.KernelReg(
            endog=[Y],
            exog=[C1],
            reg_type="lc",
            var_type="c",
            bw="cv_ls",
            defaults=nparam.EstimatorSettings(efficient=True, n_sub=100, n_jobs=2),
            rng=20260111,
        )
        model = nparam.KernelReg(
            endog=[Y], exog=[C1], reg_type="ll", var_type="c", bw="cv_ls"
        )
        npt.assert_allclose(model.bw, model_efficient.bw, atol=5e-2, rtol=1e-1)

    @pytest.mark.slow
    def test_censored_ll_cvls(self):
        nobs = 200
        rs = np.random.RandomState(1234)
        C1 = rs.normal(size=(nobs,))
        C2 = rs.normal(2, 1, size=(nobs,))
        noise = rs.normal(size=(nobs,))
        Y = 0.3 + 1.2 * C1 - 0.9 * C2 + noise
        Y[Y > 0] = 0  # censor the data
        model = nparam.KernelCensoredReg(
            endog=[Y],
            exog=[C1, C2],
            reg_type="ll",
            var_type="cc",
            bw="cv_ls",
            censor_val=0,
        )
        sm_mean, sm_mfx = model.fit()
        # the marginal effects at the smallest Y, far from the censoring
        npt.assert_allclose(sm_mfx[np.argmin(Y), :], [1.2, -0.9], rtol=2e-1)

    @pytest.mark.slow
    def test_continuous_lc_aic(self):
        nobs = 200
        rs = np.random.RandomState(1234)
        C1 = rs.normal(size=(nobs,))
        C2 = rs.normal(2, 1, size=(nobs,))
        noise = rs.normal(size=(nobs,))
        Y = 0.3 + 1.2 * C1 - 0.9 * C2 + noise

        # CODE TO PRODUCE BANDWIDTH ESTIMATION IN R, with Y, C1, C2 in RegData.csv
        # library(np)
        # data <- read.csv('RegData.csv', header=FALSE)
        # bw <- npregbw(formula=data$V1 ~ data$V2 + data$V3,
        #                bwmethod='cv.aic', regtype='lc')
        model = nparam.KernelReg(
            endog=[Y], exog=[C1, C2], reg_type="lc", var_type="cc", bw="aic"
        )
        # np 0.70.5 with nmulti = 5.  The value noted here before,
        # [0.4017893, 0.4943397], has a larger criterion.
        bw_expected = [0.398807058142, 0.509335269415]
        npt.assert_allclose(model.bw, bw_expected, rtol=1e-3)

    @pytest.mark.slow
    def test_significance_continuous(self):
        nobs = 250
        rs = np.random.RandomState(12345)
        C1 = rs.normal(size=(nobs,))
        C2 = rs.normal(2, 1, size=(nobs,))
        C3 = rs.beta(0.5, 0.2, size=(nobs,))
        noise = rs.normal(size=(nobs,))
        b1 = 1.2
        b2 = 3.7  # regression coefficients
        Y = b1 * C1 + b2 * C2 + noise

        # This is the cv_ls bandwidth estimated earlier
        bw = [11108137.1087194, 1333821.85150218]
        model = nparam.KernelReg(
            endog=[Y], exog=[C1, C3], reg_type="ll", var_type="cc", bw=bw, rng=20260111
        )
        nboot = 45  # Number of bootstrap samples
        sig_var12 = model.sig_test([0, 1], nboot=nboot)  # H0: b1 = 0 and b2 = 0
        assert sig_var12 == "Not Significant"
        sig_var1 = model.sig_test([0], nboot=nboot)  # H0: b1 = 0
        assert sig_var1 != "Not Significant"
        sig_var2 = model.sig_test([1], nboot=nboot)  # H0: b2 = 0
        assert sig_var2 == "Not Significant"

    @pytest.mark.singleton_randomstate
    @pytest.mark.thread_unsafe("Intentionally relies on global random state")
    @pytest.mark.slow
    def test_significance_seed_legacy(self):
        nobs = 250

        rs = np.random.RandomState(1234561)
        C1 = rs.normal(size=(nobs,))
        C2 = rs.normal(2, 1, size=(nobs,))
        C3 = rs.beta(0.5, 0.2, size=(nobs,))
        noise = rs.normal(size=(nobs,))
        b1 = 1.2
        b2 = 3.7  # regression coefficients
        Y = b1 * C1 + b2 * C2 + noise

        # This is the cv_ls bandwidth estimated earlier
        bw = [11108137.1087194, 1333821.85150218]
        rng = 1234561
        np.random.seed(1234561)
        model_0 = nparam.KernelReg(
            endog=[Y], exog=[C1, C3], reg_type="ll", var_type="cc", bw=bw
        )
        model_1 = nparam.KernelReg(
            endog=[Y],
            exog=[C1, C3],
            reg_type="ll",
            var_type="cc",
            bw=bw,
            rng=np.random.RandomState(rng),
        )

        nboot = 45  # Number of bootstrap samples
        # Test no longer the same since singleton random state has been removed
        with pytest.warns(FutureWarning, match="After 0.18"):
            sig_var12_0 = model_0.sig_test([0, 1], nboot=nboot)  # H0: b1 = 0 and b2 = 0

        sig_var12_1 = model_1.sig_test([0, 1], nboot=nboot)  # H0: b1 = 0 and b2 = 0
        assert sig_var12_0 == sig_var12_1

    @pytest.mark.slow
    def test_significance_seed(self):
        nobs = 250
        rs = np.random.RandomState(1234561)
        C1 = rs.normal(size=(nobs,))
        C2 = rs.normal(2, 1, size=(nobs,))
        C3 = rs.beta(0.5, 0.2, size=(nobs,))
        noise = rs.normal(size=(nobs,))
        b1 = 1.2
        b2 = 3.7  # regression coefficients
        Y = b1 * C1 + b2 * C2 + noise

        # This is the cv_ls bandwidth estimated earlier
        bw = [11108137.1087194, 1333821.85150218]
        rng = 1234561
        model_1 = nparam.KernelReg(
            endog=[Y],
            exog=[C1, C3],
            reg_type="ll",
            var_type="cc",
            bw=bw,
            rng=np.random.RandomState(rng),
        )
        model_2 = nparam.KernelReg(
            endog=[Y], exog=[C1, C3], reg_type="ll", var_type="cc", bw=bw, rng=rng
        )
        model_3 = nparam.KernelReg(
            endog=[Y],
            exog=[C1, C3],
            reg_type="ll",
            var_type="cc",
            bw=bw,
            rng=np.random.default_rng(rng),
        )

        nboot = 45  # Number of bootstrap samples
        # Test no longer the same since singleton random state has been removed
        sig_var12_1 = model_1.sig_test([0, 1], nboot=nboot)  # H0: b1 = 0 and b2 = 0
        assert sig_var12_1 in ("Not Significant", "*", "**")

        sig_var12_2 = model_2.sig_test([0, 1], nboot=nboot)  # H0: b1 = 0 and b2 = 0
        sig_var12_3 = model_3.sig_test([0, 1], nboot=nboot)  # H0: b1 = 0 and b2 = 0
        assert sig_var12_2 == sig_var12_3

        with pytest.raises(TypeError, match="must either be an integer"):
            nparam.KernelReg(
                endog=[Y], exog=[C1, C3], reg_type="ll", var_type="cc", bw=bw, rng="a"
            )

    @pytest.mark.slow
    def test_significance_seed_thread_safe(self):
        nobs = 250
        rs = np.random.RandomState(12345)
        C1 = rs.normal(size=(nobs,))
        C2 = rs.normal(2, 1, size=(nobs,))
        C3 = rs.beta(0.5, 0.2, size=(nobs,))
        noise = rs.normal(size=(nobs,))
        b1 = 1.2
        b2 = 3.7  # regression coefficients
        Y = b1 * C1 + b2 * C2 + noise

        # This is the cv_ls bandwidth estimated earlier
        bw = [11108137.1087194, 1333821.85150218]
        rng = 12345
        model_0 = nparam.KernelReg(
            endog=[Y], exog=[C1, C3], reg_type="ll", var_type="cc", bw=bw, rng=rng
        )
        model_1 = nparam.KernelReg(
            endog=[Y],
            exog=[C1, C3],
            reg_type="ll",
            var_type="cc",
            bw=bw,
            rng=np.random.default_rng(rng),
        )

        nboot = 45  # Number of bootstrap samples
        sig_var12_0 = model_0.sig_test([0, 1], nboot=nboot)  # H0: b1 = 0 and b2 = 0
        sig_var12_1 = model_1.sig_test([0, 1], nboot=nboot)  # H0: b1 = 0 and b2 = 0
        assert sig_var12_0 == sig_var12_1

    @pytest.mark.slow
    def test_significance_discrete(self):
        nobs = 200
        rs = np.random.RandomState(12345)
        ovals = rs.binomial(2, 0.5, size=(nobs,))
        C2 = rs.normal(2, 1, size=(nobs,))
        C3 = rs.beta(0.5, 0.2, size=(nobs,))
        noise = rs.normal(size=(nobs,))
        b1 = 1.2
        b2 = 3.7  # regression coefficients
        Y = b1 * ovals + b2 * C2 + noise

        bw = [3.63473198e00, 1.21404803e06]
        # This is the cv_ls bandwidth estimated earlier
        # The cv_ls bandwidth was estimated earlier to save time
        rng = 8329321
        model = nparam.KernelReg(
            endog=[Y],
            exog=[ovals, C3],
            reg_type="ll",
            var_type="oc",
            bw=bw,
            rng=np.random.RandomState(rng),
        )
        # This was also tested with local constant estimator
        nboot = 45  # Number of bootstrap samples
        sig_var1 = model.sig_test([0], nboot=nboot)  # H0: b1 = 0
        npt.assert_equal(sig_var1 == "Not Significant", False)
        sig_var2 = model.sig_test([1], nboot=nboot)  # H0: b2 = 0
        npt.assert_equal(sig_var2 == "Not Significant", True)

    def test_user_specified_kernel(self):
        model = nparam.KernelReg(
            endog=[self.y],
            exog=[self.c1, self.c2],
            reg_type="ll",
            var_type="cc",
            bw="cv_ls",
            ckertype="tricube",
        )
        # R's np package has no tricube kernel, so these are statsmodels
        # results. Updated in GH#10541, when the kernel stopped returning its
        # peak value outside [-1, 1]; the means agree with a direct local
        # linear WLS fit with product tricube weights at this bandwidth.
        # Updated when the criterion stopped using 0 for a leave-one-out
        # estimate without observations: the normal reference start has
        # such estimates, and the search starts from twice that bandwidth.
        # The criterion, computed directly, is 1.250 at this bandwidth and
        # was 28.86 at the previous one, [1.095908, 1.112216], at which a
        # leave-one-out fit has a single observation.
        # Bandwidth
        sm_bw = model.bw
        res_bw = [4.235864, 4.377665]
        # Conditional Mean
        sm_mean, sm_mfx = model.fit()
        sm_mean = sm_mean[0:5]
        sm_mfx = sm_mfx[0:5]
        res_mean = [31.193033, 37.320563, 44.404082, 40.755243, 36.210945]
        # R-Squared
        sm_R2 = model.r_squared()
        res_R2 = 0.933500

        npt.assert_allclose(sm_bw, res_bw, atol=1e-2)
        npt.assert_allclose(sm_mean, res_mean, atol=1e-2)
        npt.assert_allclose(sm_R2, res_R2, atol=1e-2)

    def test_censored_user_specified_kernel(self):
        model = nparam.KernelCensoredReg(
            endog=[self.y],
            exog=[self.c1, self.c2],
            reg_type="ll",
            var_type="cc",
            bw="cv_ls",
            censor_val=0,
            ckertype="tricube",
        )
        # statsmodels results, see test_user_specified_kernel (GH#10541)
        # Bandwidth
        sm_bw = model.bw
        res_bw = [4.235864, 4.377665]
        # Conditional Mean
        # at the observations sorted by y: fit() returned the means in this
        # order before it kept the order of the observations
        sm_mean, sm_mfx = model.fit(model.exog[np.argsort(model.endog)])
        sm_mean = sm_mean[0:5]
        sm_mfx = sm_mfx[0:5]
        res_mean = [28.569317, 29.523178, 31.840140, 31.938275, 31.193033]
        # R-Squared
        sm_R2 = model.r_squared()
        res_R2 = 0.933500

        npt.assert_allclose(sm_bw, res_bw, atol=1e-2)
        npt.assert_allclose(sm_mean, res_mean, atol=1e-2)
        npt.assert_allclose(sm_R2, res_R2, atol=1e-2)

    def test_efficient_user_specificed_bw(self):

        bw_user = [0.23, 434697.22]
        model = nparam.KernelReg(
            endog=[self.y],
            exog=[self.c1, self.c2],
            reg_type="lc",
            var_type="cc",
            bw=bw_user,
            defaults=nparam.EstimatorSettings(efficient=True),
        )
        # Bandwidth
        npt.assert_equal(model.bw, bw_user)

    def test_censored_efficient_user_specificed_bw(self):
        nobs = 200
        rs = np.random.RandomState(1234)
        C1 = rs.normal(size=(nobs,))
        C2 = rs.normal(2, 1, size=(nobs,))
        noise = rs.normal(size=(nobs,))
        Y = 0.3 + 1.2 * C1 - 0.9 * C2 + noise
        Y[Y > 0] = 0  # censor the data

        bw_user = [0.23, 434697.22]
        model = nparam.KernelCensoredReg(
            endog=[Y],
            exog=[C1, C2],
            reg_type="ll",
            var_type="cc",
            bw=bw_user,
            censor_val=0,
            defaults=nparam.EstimatorSettings(efficient=True),
        )
        # Bandwidth
        npt.assert_equal(model.bw, bw_user)


# The restricted local linear fit at the mean of exog[:, 1] has singular local
# designs, whose estimate changes after statsmodels 0.18
@pytest.mark.filterwarnings("ignore:The local linear estimate at a point:FutureWarning")
@pytest.mark.parametrize("reg_type", ["lc", "ll"])
def test_sig_test_continuous_uses_model_kernel(reg_type):
    # The significance tests refit the model with the default kernels instead
    # of the kernels of the model.
    rng = np.random.default_rng(20261223)
    nobs = 40
    exog = rng.standard_normal((nobs, 2))
    endog = np.sin(exog[:, 0]) + 0.3 * rng.standard_normal(nobs)
    bw = [1.2, 1.5]
    model = KernelReg(
        endog, exog, "cc", reg_type=reg_type, bw=bw, ckertype="tricube", rng=0
    )
    test = kernel_regression.TestRegCoefC(model, [1], nboot=3, rng=0)
    npt.assert_allclose(test.test_stat, np.mean(model.fit()[1][:, 1] ** 2), rtol=1e-10)
    # bootstrap samples around the fit with exog[:, 1] at its mean
    restricted = exog.copy()
    restricted[:, 1] = exog[:, 1].mean()
    fitted = KernelReg(
        endog, restricted, "cc", reg_type=reg_type, bw=bw, ckertype="tricube", rng=0
    ).fit()[0]
    resid = endog - fitted
    resid -= resid.mean()
    draws = np.random.default_rng(0)
    t_dist = []
    for _ in range(3):
        endog_boot = fitted + resid[draws.integers(0, nobs, size=(nobs, 1))[:, 0]]
        mfx = KernelReg(
            endog_boot, exog, "cc", reg_type=reg_type, bw=bw, ckertype="tricube", rng=0
        ).fit()[1]
        t_dist.append(np.mean(mfx[:, 1] ** 2))
    npt.assert_allclose(test.t_dist, t_dist, rtol=1e-10)


def test_sig_test_discrete_uses_model_kernel():
    rng = np.random.default_rng(20261224)
    nobs = 40
    exog = np.column_stack([rng.standard_normal(nobs), rng.integers(0, 3, nobs)])
    endog = np.sin(exog[:, 0]) + 0.5 * (exog[:, 1] == 1)
    endog += 0.3 * rng.standard_normal(nobs)
    model = KernelReg(
        endog,
        exog,
        "cu",
        reg_type="lc",
        bw=[0.5, 0.3],
        ukertype="aitchison_aitken_reg",
        rng=0,
    )
    fits = []
    for level in range(3):
        data_predict = exog.copy()
        data_predict[:, 1] = level
        fits.append(model.fit(data_predict)[0])
    expected = np.mean((fits[1] - fits[0]) ** 2 + (fits[2] - fits[0]) ** 2)
    test = kernel_regression.TestRegCoefD(model, [1], nboot=3, rng=0)
    npt.assert_allclose(test.test_stat, expected, rtol=1e-10)


def test_invalid_bw():
    # GH4873
    x = np.arange(400)
    y = x**2
    with pytest.raises(ValueError):
        nparam.KernelReg(x, y, "c", bw=[12.5, 1.0])


@pytest.mark.parametrize("efficient", [False, True])
def test_scalar_bw_single_variable(efficient):
    # GH4747 a scalar user-specified bandwidth is promoted to 1-D, so that
    # it behaves the same as the equivalent length-one sequence.
    x = np.arange(50.0)
    y = x**2

    model_scalar = nparam.KernelReg(
        y,
        x,
        "c",
        bw=0.5,
        defaults=nparam.EstimatorSettings(efficient=efficient),
        rng=12345,
    )
    model_seq = nparam.KernelReg(
        y,
        x,
        "c",
        bw=[0.5],
        defaults=nparam.EstimatorSettings(efficient=efficient),
        rng=12345,
    )

    npt.assert_equal(model_scalar.bw, np.array([0.5]))
    npt.assert_allclose(model_scalar.fit(x)[0], model_seq.fit(x)[0])


def test_scalar_bw_dimension_mismatch():
    # GH4747 a scalar bandwidth for a multivariate model is a dimension
    # error, not an opaque TypeError from len() on a 0-d array.
    x = np.arange(50.0)
    y = x**2
    with pytest.raises(ValueError, match="same dimension"):
        nparam.KernelReg(y, np.column_stack([x, x]), "cc", bw=0.5, rng=12345)


@pytest.mark.filterwarnings("error:(data|endog|exog) of shape:FutureWarning")
@pytest.mark.parametrize(
    "form",
    ["list", "tuple", "series", "dataframe", "column", "list of columns", "transposed"],
)
def test_kernelreg_endog_exog_forms(form):
    # endog and exog are array_like: lists, pandas objects and a column for a
    # single variable give the fit of the arrays.  GH 608: one row per
    # variable, also a sequence of the variables, is deprecated, and is read
    # with one column per observation until then
    rng = np.random.default_rng(20261212)
    x = rng.standard_normal((40, 2))
    y = np.sin(x[:, 0]) + x[:, 1] + 0.2 * rng.standard_normal(40)
    warned = []
    if form == "list":
        endog, exog = list(y), x.tolist()
    elif form == "list of columns":
        endog, exog, warned = list(y), [list(x[:, 0]), list(x[:, 1])], ["exog"]
    elif form == "tuple":
        endog, exog = tuple(y), tuple(map(tuple, x))
    elif form == "series":
        index = pd.date_range("2000-01-01", periods=40, freq="D")
        endog, exog = pd.Series(y, index=index), pd.DataFrame(x, index=index)
    elif form == "dataframe":
        endog, exog = pd.DataFrame({"y": y}), pd.DataFrame(x, columns=["a", "b"])
    elif form == "column":
        endog, exog = y[:, None], x
    else:
        endog, exog, warned = y[None, :], x.T, ["endog", "exog"]
    bw = [0.6, 0.8]
    for reg_type in ("ll", "lc"):
        if warned:
            with pytest.warns(FutureWarning, match="(endog|exog) of shape") as rec:
                model = KernelReg(endog, exog, "cc", reg_type=reg_type, bw=bw, rng=0)
            assert sorted(str(w.message).split()[0] for w in rec) == warned
            assert all(w.filename == __file__ for w in rec)
        else:
            model = KernelReg(endog, exog, "cc", reg_type=reg_type, bw=bw, rng=0)
        expected = KernelReg(y, x, "cc", reg_type=reg_type, bw=bw, rng=0).fit()
        mean, mfx = model.fit()
        assert mean.shape == (40,)
        assert mfx.shape == (40, 2)
        npt.assert_allclose(mean, expected[0], rtol=1e-12)
        npt.assert_allclose(mfx, expected[1], rtol=1e-12)
    # data_predict is array_like too, a single point is a 1-D sequence
    mean, mfx = model.fit(pd.DataFrame(x[:3]))
    npt.assert_allclose(mean, expected[0][:3], rtol=1e-12)
    mean, mfx = model.fit(list(x[3]))
    assert mfx.shape == (1, 2)
    npt.assert_allclose(mean, expected[0][3:4], rtol=1e-12)


@pytest.mark.filterwarnings("error:(data|endog|exog) of shape:FutureWarning")
@pytest.mark.parametrize(
    "form",
    ["ndarray", "column", "pandas", "list of rows", "list of columns", "transposed"],
)
def test_censored_reg_endog_exog_forms(form):
    # GH 608: the forms of endog and exog of KernelCensoredReg, which sorts
    # the observations by endog.  The fitted and predicted means are 1-D.
    rng = np.random.default_rng(6081)
    x = rng.standard_normal((40, 2))
    y = np.minimum(x[:, 0] + 0.5 * x[:, 1] + 0.3 * rng.standard_normal(40), 0.8)
    assert 5 < (y == 0.8).sum() < 15
    forms = {
        "ndarray": (y, x, []),
        "column": (y[:, None], x, []),
        "pandas": (pd.Series(y), pd.DataFrame(x, columns=["a", "b"]), []),
        "list of rows": (y.tolist(), x.tolist(), []),
        "list of columns": (y, [x[:, 0], x[:, 1]], ["exog"]),
        "transposed": (y[None, :], x.T, ["endog", "exog"]),
    }
    endog, exog, warned = forms[form]
    kwargs = dict(reg_type="ll", bw=[0.6, 0.8], censor_val=0.8, rng=0)
    expected = nparam.KernelCensoredReg(y, x, "cc", **kwargs)
    if warned:
        with pytest.warns(FutureWarning, match="(endog|exog) of shape") as record:
            model = nparam.KernelCensoredReg(endog, exog, "cc", **kwargs)
        assert sorted(str(w.message).split()[0] for w in record) == warned
        assert all(w.filename == __file__ for w in record)
    else:
        model = nparam.KernelCensoredReg(endog, exog, "cc", **kwargs)
    assert model.exog.shape == (40, 2)
    mean, mfx = model.fit()
    assert mean.shape == (40,)
    assert mfx.shape == (40, 2)
    expected_mean, expected_mfx = expected.fit()
    npt.assert_allclose(mean, expected_mean, rtol=1e-12)
    npt.assert_allclose(mfx, expected_mfx, rtol=1e-12)
    mean, mfx = model.fit(x[:5])
    assert mean.shape == (5,)
    assert mfx.shape == (5, 2)
    npt.assert_allclose(mean, expected.fit(x[:5])[0], rtol=1e-12)
    mean, mfx = model.fit(x[7])
    assert mean.shape == (1,)
    assert mfx.shape == (1, 2)
    npt.assert_allclose(mean, expected.fit(x[7:8])[0], rtol=1e-12)


def test_kernelreg_data_predict_rows_are_points():
    # GH 608: a 2-D data_predict has one row per point and one column per
    # variable, also with as many points as variables.
    rng = np.random.default_rng(608)
    exog = rng.standard_normal((50, 2))
    endog = np.sin(exog[:, 0]) + exog[:, 1] + 0.2 * rng.standard_normal(50)
    bw = np.array([0.5, 0.4])
    model = KernelReg(endog, exog, "cc", reg_type="lc", bw=bw, rng=0)
    points = rng.standard_normal((2, 2))
    # the local constant mean is the kernel weighted mean of endog
    weights = stats.norm.pdf((points[:, None, :] - exog) / bw).prod(-1)
    expected = (weights * endog).sum(1) / weights.sum(1)
    npt.assert_allclose(model.fit(points)[0], expected, rtol=1e-12)
    censored = nparam.KernelCensoredReg(
        endog, exog, "cc", reg_type="ll", bw=bw, censor_val=10.0, rng=0
    )
    for fitted in (model, censored):
        with pytest.raises(ValueError, match="data_predict must have one row per"):
            fitted.fit(rng.standard_normal((3, 5)))
        # one column per point is read as before, with a FutureWarning
        points = rng.standard_normal((3, 2))
        expected_mean, expected_mfx = fitted.fit(points)
        match = r"data_predict of shape \(2, 3\) is read as 3 points"
        with pytest.warns(FutureWarning, match=match) as record:
            mean, mfx = fitted.fit(points.T)
        assert record[0].filename == __file__
        npt.assert_allclose(mean, expected_mean, rtol=1e-12)
        npt.assert_allclose(mfx, expected_mfx, rtol=1e-12)


@pytest.mark.parametrize("reg_type", ["lc", "ll", "censored"])
def test_kernelreg_pickle_round_trip(reg_type):
    # GH 603: KernelReg and KernelCensoredReg pickle, and give the same fit
    # after unpickling.  Their estimators are bound methods in a dict.
    rng = np.random.default_rng(603)
    exog = np.column_stack((rng.standard_normal(40), rng.integers(0, 3, 40)))
    endog = exog[:, 0] + 0.5 * exog[:, 1] + 0.3 * rng.standard_normal(40)
    if reg_type == "censored":
        endog = np.minimum(endog, 1.0)
        model = nparam.KernelCensoredReg(
            endog, exog, "co", "ll", bw="cv_ls", censor_val=1.0, rng=0
        )
    else:
        model = KernelReg(endog, exog, "co", reg_type=reg_type, bw="cv_ls", rng=0)
    restored = pickle.loads(pickle.dumps(model))
    assert type(restored) is type(model)
    npt.assert_allclose(restored.bw, model.bw, rtol=1e-15)
    points = [[0.1, 1], [-0.5, 2]]
    for value, expected in zip(restored.fit(points), model.fit(points), strict=True):
        npt.assert_allclose(value, expected, rtol=1e-15)
    npt.assert_allclose(restored.r_squared(), model.r_squared(), rtol=1e-15)


@pytest.mark.parametrize("efficient", [False, True])
def test_2d_bw_raises(efficient):
    # GH4747 the bandwidth is limited to a 1-D array
    x = np.arange(50.0)
    y = x**2
    with pytest.raises(ValueError, match="ndim"):
        nparam.KernelReg(
            y,
            x,
            "c",
            bw=np.full((2, 2), 0.5),
            defaults=nparam.EstimatorSettings(efficient=efficient),
            rng=12345,
        )


@pytest.mark.parametrize("bw", [[0.5], "cv_ls"])
def test_censored_reg_one_regressor(bw):
    # KernelCensoredReg failed with a single regressor, sorting the
    # observations made exog 1-D.  With the censoring value at the top, the
    # fit is the local linear fit of the uncensored observations.
    rng = np.random.default_rng(20261221)
    x = rng.standard_normal(40)
    y = np.minimum(1 + x + 0.3 * rng.standard_normal(40), 1.5)
    keep = y < 1.5
    model = nparam.KernelCensoredReg(y, x, "c", "ll", bw=bw, censor_val=1.5, rng=0)
    assert model.bw.shape == (1,)
    assert model.bw[0] > 0
    data_predict = np.linspace(-1.5, 1.5, 7)
    mean, mfx = model.fit(data_predict)
    assert mfx.shape == (7, 1)
    for point, mean_i, mfx_i in zip(data_predict, mean, mfx[:, 0], strict=True):
        weights = np.exp(-0.5 * ((x[keep] - point) / model.bw[0]) ** 2)
        design = np.column_stack([np.ones(keep.sum()), x[keep] - point])
        params = np.linalg.solve(
            design.T @ (weights[:, None] * design), design.T @ (weights * y[keep])
        )
        npt.assert_allclose([mean_i, mfx_i], params, rtol=1e-10)
    assert model.fit()[0].shape == (40,)


def test_invalid_kernel():
    x = np.arange(400)
    y = x**2
    # silverman kernel is not currently in statsmodels kernel library
    with pytest.raises(ValueError):
        nparam.KernelReg(
            x, y, reg_type="ll", var_type="cc", bw="cv_ls", ckertype="silverman"
        )

    with pytest.raises(ValueError):
        nparam.KernelCensoredReg(
            x,
            y,
            reg_type="ll",
            var_type="cc",
            bw="cv_ls",
            censor_val=0,
            ckertype="silverman",
        )


@pytest.mark.parametrize(
    "kernels, name",
    [
        ({"ckertype": "wangryzin"}, "ckertype"),
        ({"ckertype": "aitchison_aitken_reg"}, "ckertype"),
        ({"ckertype": "gaussian_cdf"}, "ckertype"),
        ({"okertype": "gaussian"}, "okertype"),
        ({"okertype": "aitchisonaitken"}, "okertype"),
        ({"ukertype": "wangryzin_reg"}, "ukertype"),
        ({"ukertype": "tricube"}, "ukertype"),
    ],
)
def test_kernel_of_another_variable_type_deprecated(kernels, name):
    # Any kernel in the kernel library was accepted for any variable type,
    # for example a discrete kernel for the continuous variables.
    y = np.linspace(-1.0, 1.0, 30)
    x = np.column_stack(
        [np.linspace(-2.0, 2.0, 30), np.arange(30) % 3, np.arange(30) % 4]
    )
    match = f"{name}=.* is not a kernel for .* variables and will raise"
    with pytest.warns(FutureWarning, match=match) as record:
        KernelReg(y, x, "cou", bw=[0.5, 0.3, 0.3], rng=0, **kernels)
    # the warning points at the caller
    assert record[0].filename == __file__
    with pytest.warns(FutureWarning, match=match) as record:
        nparam.KernelCensoredReg(
            y, x, "cou", "ll", bw=[0.5, 0.3, 0.3], censor_val=None, rng=0, **kernels
        )
    assert record[0].filename == __file__


@pytest.mark.filterwarnings("error")
@pytest.mark.parametrize(
    "kernels",
    [
        {},
        {"ckertype": "tricube"},
        {"okertype": "wangryzin_reg", "ukertype": "aitchison_aitken_reg"},
    ],
)
def test_kernel_of_its_variable_type_does_not_warn(kernels):
    y = np.linspace(-1.0, 1.0, 30)
    x = np.column_stack(
        [np.linspace(-2.0, 2.0, 30), np.arange(30) % 3, np.arange(30) % 4]
    )
    KernelReg(y, x, "cou", bw=[1.5, 0.3, 0.3], rng=0, **kernels)
    nparam.KernelCensoredReg(
        y, x, "cou", "ll", bw=[1.5, 0.3, 0.3], censor_val=None, rng=0, **kernels
    )


def _product_weights(exog, point, var_type, bw, ckertype="gaussian"):
    # product kernel weights of the observations at point, with the default
    # kernels of KernelReg for the discrete variables, without the constants
    # of the continuous kernels, which cancel in the estimators
    weights = np.ones(exog.shape[0])
    for j, vtype in enumerate(var_type):
        diff = exog[:, j] - point[j]
        if vtype == "c" and ckertype == "gaussian":
            weights *= np.exp(-0.5 * (diff / bw[j]) ** 2)
        elif vtype == "c":
            weights *= np.clip(1 - np.abs(diff / bw[j]) ** 3, 0, None) ** 3
        elif vtype == "o":
            weights *= np.where(
                diff == 0, 1 - bw[j], 0.5 * (1 - bw[j]) * bw[j] ** np.abs(diff)
            )
        else:
            n_levels = len(np.unique(exog[:, j]))
            weights *= np.where(diff == 0, 1 - bw[j], bw[j] / (n_levels - 1))
    return weights


def _local_linear(endog, exog, point, weights):
    # weighted least squares of endog on a constant and exog - point, the
    # intercept is the local linear mean and the slopes are the marginal effects
    design = np.column_stack([np.ones(exog.shape[0]), exog - point])
    wdesign = design * weights[:, None]
    params = np.linalg.solve(design.T @ wdesign, wdesign.T @ endog)
    return params[0], params[1:]


def test_censored_reg_without_censoring_is_kernelreg():
    # censor_val=None gives every observation the same weight, the estimator
    # is the local linear estimator of KernelReg
    rng = np.random.default_rng(20261213)
    x = rng.standard_normal((50, 2))
    y = x[:, 0] - 0.5 * x[:, 1] ** 2 + 0.3 * rng.standard_normal(50)
    bw = [0.7, 0.9]
    model = nparam.KernelCensoredReg(y, x, "cc", "ll", bw=bw, censor_val=None, rng=0)
    expected = KernelReg(y, x, "cc", reg_type="ll", bw=bw, rng=0)
    for data_predict in (None, x[:7] + 0.1):
        mean, mfx = model.fit(data_predict)
        expected_mean, expected_mfx = expected.fit(data_predict)
        npt.assert_allclose(mean, expected_mean, rtol=1e-10)
        npt.assert_allclose(mfx, expected_mfx, rtol=1e-10)


# The local linear designs of the first observations have fewer observations
# than coefficients, see test_kernelreg_ll_single_neighbour_warns
@pytest.mark.filterwarnings("ignore:The local linear estimate:FutureWarning")
def test_censored_reg_cv_loo_without_neighbour():
    # The other observations within the tricube kernel of the first one are
    # censored at the largest value, and their weight is zero.  The leave-one-
    # out estimate of the first observation is not defined, it was 0.
    x = np.r_[-3.0, -2.9, -2.8, np.linspace(0.0, 1.0, 11)]
    y = np.r_[-0.5, 0.8, 0.8, 0.5 * np.linspace(0.0, 1.0, 11)]
    # a constant second regressor, a single one failed (#11835)
    exog = np.column_stack([x, np.zeros_like(x)])
    bw = np.array([0.5, 1.0])
    model = nparam.KernelCensoredReg(
        y, exog, "cc", "ll", bw=bw, ckertype="tricube", censor_val=0.8, rng=0
    )
    assert model.cv_loo(bw, model.est["ll"]) == np.finfo(np.float64).max
    # every leave-one-out estimate is defined if the censored observations
    # are not censored
    model = nparam.KernelCensoredReg(
        y, exog, "cc", "ll", bw=bw, ckertype="tricube", censor_val=None, rng=0
    )
    assert model.cv_loo(bw, model.est["ll"]) < 1
    # a censored observation with uncensored neighbours has an estimate
    y = np.r_[-0.5, -0.4, -0.3, 0.5 * np.linspace(0.0, 1.0, 11)]
    model = nparam.KernelCensoredReg(
        y, exog, "cc", "ll", bw=bw, ckertype="tricube", censor_val=0.5, rng=0
    )
    assert model.W_in[-1, 0] == 0
    assert model.cv_loo(bw, model.est["ll"]) < 1


def test_censored_reg_is_local_linear_of_uncensored():
    # y = min(y*, L) is censored from above at L.  The observations are
    # weighted with the jumps of the Kaplan-Meier estimate of the distribution
    # of y, which are 1/n for the uncensored observations and 0 for those
    # censored at the largest value L, so that the fit and the leave-one-out
    # criterion are those of the local linear estimator on the uncensored
    # observations.
    rng = np.random.default_rng(20261214)
    nobs = 40
    exog = rng.standard_normal((nobs, 2))
    y_star = exog[:, 0] + 0.5 * exog[:, 1] + 0.3 * rng.standard_normal(nobs)
    censor_val = 0.8
    y = np.minimum(y_star, censor_val)
    keep = y < censor_val
    assert 5 < (~keep).sum() < 15
    bw = np.array([0.7, 0.9])
    model = nparam.KernelCensoredReg(
        y, exog, "cc", "ll", bw=bw, censor_val=censor_val, rng=0
    )

    data_predict = exog[:8] + 0.05
    mean, mfx = model.fit(data_predict)
    for i, point in enumerate(data_predict):
        weights = _product_weights(exog[keep], point, "cc", bw)
        expected_mean, expected_mfx = _local_linear(y[keep], exog[keep], point, weights)
        npt.assert_allclose(mean[i], expected_mean, rtol=1e-10)
        npt.assert_allclose(mfx[i], expected_mfx, rtol=1e-8)

    loo = np.empty(nobs)
    for i in range(nobs):
        others = keep & (np.arange(nobs) != i)
        weights = _product_weights(exog[others], exog[i], "cc", bw)
        loo[i] = _local_linear(y[others], exog[others], exog[i], weights)[0]
    cv = model.cv_loo(bw, model.est["ll"])
    npt.assert_allclose(cv, np.mean((y - loo) ** 2), rtol=1e-10)


def test_censored_reg_in_order_of_observations():
    # The censoring weights are the jumps of the Kaplan-Meier estimate at the
    # sorted y, but endog, exog, the weights and the fit at exog are in the
    # order of the observations.  The model sorted endog and exog by y, and
    # fit() returned the mean and the marginal effects in that order.  Some
    # observations above the censoring value are not censored, so that the
    # weights of the uncensored observations differ.
    rng = np.random.default_rng(20261248)
    nobs = 30
    exog = rng.standard_normal((nobs, 2))
    y_star = exog[:, 0] + 0.5 * exog[:, 1] + 0.3 * rng.standard_normal(nobs)
    censor_val = 0.5
    y = np.where((y_star > censor_val) & (rng.random(nobs) < 0.6), censor_val, y_star)
    bw = np.array([0.7, 0.9])
    model = nparam.KernelCensoredReg(
        y, exog, "cc", "ll", bw=bw, censor_val=censor_val, rng=0
    )
    npt.assert_equal(model.endog, y)
    npt.assert_equal(model.exog, exog)

    order = np.argsort(y)
    uncensored = (y[order] != censor_val).astype(float)
    survival = np.cumprod(1 - uncensored / (nobs - np.arange(nobs)))
    weights = np.empty(nobs)
    weights[order] = -np.diff(survival, prepend=1.0)
    assert 3 < (weights == 0).sum() < 15
    assert np.ptp(weights[weights > 0]) > 0.5 / nobs
    npt.assert_allclose(model.W_in[:, 0], weights, rtol=1e-12)

    mean, mfx = model.fit()
    for i in range(nobs):
        kernel = weights * _product_weights(exog, exog[i], "cc", bw)
        expected_mean, expected_mfx = _local_linear(y, exog, exog[i], kernel)
        npt.assert_allclose(mean[i], expected_mean, rtol=1e-10)
        npt.assert_allclose(mfx[i], expected_mfx, rtol=1e-8)
    npt.assert_equal(model.fit(exog), (mean, mfx))

    # the leave-one-out estimates keep the weights of the other observations
    loo = np.empty(nobs)
    for i in range(nobs):
        others = np.arange(nobs) != i
        kernel = weights[others] * _product_weights(exog[others], exog[i], "cc", bw)
        loo[i] = _local_linear(y[others], exog[others], exog[i], kernel)[0]
    cv = model.cv_loo(bw, model.est["ll"])
    npt.assert_allclose(cv, np.mean((y - loo) ** 2), rtol=1e-10)

    # r_squared compares each observation with its fit, so that it does not
    # depend on the order of the observations
    perm = rng.permutation(nobs)
    permuted = nparam.KernelCensoredReg(
        y[perm], exog[perm], "cc", "ll", bw=bw, censor_val=censor_val, rng=0
    )
    npt.assert_allclose(permuted.fit()[0], mean[perm], rtol=1e-10)
    npt.assert_allclose(permuted.r_squared(), model.r_squared(), rtol=1e-10)

    # without censored observations, the weights are equal and the fit is the
    # fit of KernelReg
    assert y_star.max() < 5
    uncensored = nparam.KernelCensoredReg(
        y_star, exog, "cc", "ll", bw=bw, censor_val=5.0, rng=0
    )
    expected = KernelReg(y_star, exog, "cc", reg_type="ll", bw=bw, rng=0)
    npt.assert_allclose(uncensored.fit()[0], expected.fit()[0], rtol=1e-10)
    npt.assert_allclose(uncensored.fit()[1], expected.fit()[1], rtol=1e-8)
    npt.assert_allclose(uncensored.r_squared(), expected.r_squared(), rtol=1e-10)


def test_aic_hurvich_matches_hand_computed_trace():
    # aic_hurvich = log(sigma) + (1 + tr(H)/n) / (1 - (tr(H)+2)/n), where
    # sigma is the local-constant residual variance and H is the
    # Nadaraya-Watson smoother (hat) matrix -- see KernelReg.aic_hurvich.
    rng = np.random.default_rng(20250101)
    nobs = 40
    X = rng.normal(size=nobs)
    Y = 1.0 + 2.0 * X + rng.normal(scale=0.5, size=nobs)

    h = 0.6
    model = nparam.KernelReg(
        endog=Y, exog=X, reg_type="lc", var_type="c", bw=[h], rng=0
    )
    aic = model.aic_hurvich(model.bw)

    # ground truth for the fitted values / residual variance: the model's
    # own, separately-tested fit() method
    Yhat, _ = model.fit()
    Yhat = np.asarray(Yhat).reshape(-1)
    sigma = np.mean((Y - Yhat) ** 2)

    # independently derived trace of the local-constant smoother matrix,
    # using the plain Gaussian kernel k(u) = (1/sqrt(2 pi)) exp(-u^2 / 2)
    # (statsmodels.nonparametric.kernels.gaussian). H[i, i] is the
    # row-normalized weight observation i places on itself; since the
    # un-normalized kernel matrix's diagonal is the constant k(0) for every
    # i, tr(H) reduces to a sum of k(0) / (row sum) terms.
    diffs = (X[:, None] - X[None, :]) / h
    K = stats.norm.pdf(diffs)
    denom = K.sum(axis=1)
    diag_val = stats.norm.pdf(0.0)
    trace_h = np.sum(diag_val / denom)

    frac = (1 + trace_h / nobs) / (1 - (trace_h + 2) / nobs)
    aic_expected = np.log(sigma) + frac

    npt.assert_allclose(aic, aic_expected, rtol=1e-8)


def _aic_reference_data():
    i = np.arange(1, 41)
    x1 = 2 * np.sin(1.7 * i)
    x2 = np.cos(0.9 * i)
    u = (5 * i) % 3
    y = np.sin(2 * x1) + 0.4 * x2 + 0.3 * (u == 1) + 0.3 * np.cos(2.3 * i)
    return y, np.column_stack([x1, x2, u]).astype(float)


@pytest.mark.parametrize(
    "reg_type, var_type, cols, bw, aic",
    [
        # np 0.70.5, with the hat matrix of the estimator
        # i <- 1:40; x1 <- 2 * sin(1.7 * i); x2 <- cos(0.9 * i)
        # u <- (5 * i) %% 3
        # y <- sin(2 * x1) + 0.4 * x2 + 0.3 * (u == 1) + 0.3 * cos(2.3 * i)
        # bw <- npregbw(xdat = X, ydat = y, bws = bws,
        #               bandwidth.compute = FALSE, regtype = reg_type)
        # H <- npreghat(bws = bw, txdat = X); trH <- sum(diag(H))
        # log(mean((y - H %*% y)^2)) + (1 + trH / n) / (1 - (trH + 2) / n)
        ("ll", "c", [0], [0.3], -0.541575364938),
        ("lc", "c", [0], [0.3], -0.371247173466),
        ("ll", "cc", [0, 1], [0.6, 0.5], -0.350768054885),
        ("lc", "cc", [0, 1], [0.6, 0.5], -0.047728357035),
        ("lc", "cu", [0, 2], [0.6, 0.3], 0.065946305781),
    ],
)
def test_aic_hurvich_np(reg_type, var_type, cols, bw, aic):
    # The criterion used the trace of the local constant hat matrix also for
    # the local linear estimator.
    y, exog = _aic_reference_data()
    model = KernelReg(y, exog[:, cols], var_type, reg_type=reg_type, bw=bw, rng=0)
    npt.assert_allclose(model.aic_hurvich(model.bw), aic, rtol=1e-9)


def test_aic_hurvich_ll_tricube():
    # The criterion uses the kernel of the model; it used the default kernel
    # for the fitted values.
    y, exog = _aic_reference_data()
    x = exog[:, 0]
    bw = 0.9
    model = KernelReg(y, x, "c", reg_type="ll", bw=[bw], ckertype="tricube", rng=0)
    nobs = len(y)
    hat = np.empty((nobs, nobs))
    for i in range(nobs):
        u = np.abs(x - x[i]) / bw
        weights = np.where(u < 1, 70 / 81 * (1 - u**3) ** 3, 0)
        design = np.column_stack([np.ones(nobs), x - x[i]])
        hat[i] = np.linalg.solve(design.T @ (weights[:, None] * design), design.T)[0]
        hat[i] *= weights
    trace = np.trace(hat)
    sigma = np.mean((y - hat @ y) ** 2)
    expected = np.log(sigma) + (1 + trace / nobs) / (1 - (trace + 2) / nobs)
    npt.assert_allclose(model.aic_hurvich(model.bw), expected, rtol=1e-10)


def test_aic_hurvich_func_deprecated():
    # func is not used by the criterion
    y, exog = _aic_reference_data()
    model = KernelReg(y, exog[:, 0], "c", reg_type="ll", bw=[0.3], rng=0)
    expected = model.aic_hurvich(model.bw)
    with pytest.warns(FutureWarning, match="func is not used") as record:
        aic = model.aic_hurvich(model.bw, model.est["ll"])
    assert record[0].filename == __file__
    npt.assert_allclose(aic, expected, rtol=1e-15)


@pytest.mark.filterwarnings("error::FutureWarning")
@pytest.mark.parametrize("reg_type", ["lc", "ll"])
def test_kernelreg_aic_bw_does_not_pass_func(reg_type):
    # the bandwidth search called the criterion with the estimator as func
    y, exog = _aic_reference_data()
    KernelReg(y[:30], exog[:30, 0], "c", reg_type=reg_type, bw="aic", rng=0)


def test_kernelreg_aic_bw_ll():
    # np 0.70.5: the criterion of test_aic_hurvich_np on a grid of step
    # 0.0005 is smallest at 0.3265.  The tolerance allows for the step and
    # the tolerance of the search.  The search previously warned that rng
    # was not given, although it was.
    y, exog = _aic_reference_data()
    model = KernelReg(y, exog[:, 0], "c", reg_type="ll", bw="aic", rng=0)
    npt.assert_allclose(model.bw, [0.3265], rtol=2e-3)


@pytest.mark.filterwarnings("ignore::FutureWarning")
def test_kernelreg_invalid_bw_raises():
    # an unknown string method previously silently fell back to 'aic',
    # producing an absurd bandwidth (~9.7e6)
    y = np.linspace(-1.0, 1.0, 50)
    x = np.linspace(-2.0, 2.0, 50)[:, None]
    with pytest.raises(ValueError, match="bw must be one of: 'cv_ls'"):
        KernelReg(y, x, "c", bw="bogus")
    # negative and nan bandwidths were accepted and produced a nan fit
    x2 = np.column_stack((x, x))
    for bad_bw in ([0.5, np.nan], [-0.5, np.nan], [0.5, -np.inf]):
        with pytest.raises(ValueError, match="bw must be non-negative"):
            KernelReg(y, x2, "cc", bw=bad_bw)
    mean, mfx = KernelReg(y, x, "c", bw=[0.5], rng=12345).fit()
    assert np.isfinite(mean).all()


def _fit_both(censored, y, x, var_type, **kwargs):
    if censored:
        model = nparam.KernelCensoredReg(y, x, var_type, "ll", rng=0, **kwargs)
    else:
        model = KernelReg(y, x, var_type, rng=0, **kwargs)
    return model.bw, model.fit(x[:5])


@pytest.mark.filterwarnings("ignore:The bandwidth of:FutureWarning")
@pytest.mark.parametrize("censored", [False, True])
@pytest.mark.parametrize(
    "var_type, bw",
    [
        ("cc", [-0.5, 0.6]),
        ("cc", [-0.5, -0.6]),
        ("cu", [-0.5, 0.3]),
        ("co", [-0.5, 0.3]),
    ],
)
def test_kernelreg_negative_continuous_bw_deprecated(censored, var_type, bw):
    x_c = np.linspace(-2.0, 2.0, 40)
    second = np.cos(np.arange(40)) if var_type == "cc" else np.arange(40) % 3
    x = np.column_stack([x_c, second])
    y = np.sin(x_c) + 0.1 * second + 0.1 * np.cos(3 * np.arange(40))
    with pytest.warns(FutureWarning, match="A negative bw of a continuous"):
        res_bw, res = _fit_both(censored, y, x, var_type, bw=bw)
    expected_bw, expected = _fit_both(censored, y, x, var_type, bw=np.abs(bw))
    npt.assert_allclose(res_bw, expected_bw, rtol=1e-14)
    npt.assert_allclose(res[0], expected[0], rtol=1e-12)
    npt.assert_allclose(res[1], expected[1], rtol=1e-12)
    assert np.all(np.isfinite(res[0]))


@pytest.mark.parametrize("censored", [False, True])
@pytest.mark.parametrize("var_type", ["cu", "co"])
def test_kernelreg_negative_discrete_bw_raises(censored, var_type):
    x = np.column_stack([np.linspace(-2.0, 2.0, 30), np.arange(30) % 3])
    y = np.sin(x[:, 0])
    with pytest.raises(ValueError, match="bw must be non-negative"):
        _fit_both(censored, y, x, var_type, bw=[0.5, -0.3])


@pytest.mark.filterwarnings("ignore:The bandwidth of:FutureWarning")
@pytest.mark.parametrize("censored", [False, True])
@pytest.mark.parametrize("bw", ["AIC", "Aic"])
def test_kernelreg_aic_other_case_deprecated(censored, bw):
    x = np.linspace(-2.0, 2.0, 40)[:, None]
    y = np.sin(x[:, 0]) + 0.3 * np.cos(3 * np.arange(40))
    with pytest.warns(FutureWarning, match=f"bw='{bw}' is deprecated"):
        res_bw, res = _fit_both(censored, y, x, "c", bw=bw)
    expected_bw, expected = _fit_both(censored, y, x, "c", bw="aic")
    npt.assert_allclose(res_bw, expected_bw, rtol=1e-14)
    npt.assert_allclose(res[0], expected[0], rtol=1e-14)


@pytest.mark.parametrize("censored", [False, True])
@pytest.mark.parametrize("bw", ["CV_LS", "cv_ml", "Normal_Reference"])
def test_kernelreg_other_bw_string_raises(censored, bw):
    # These ran the AIC selection, which is not what was asked for
    x = np.linspace(-2.0, 2.0, 30)[:, None]
    with pytest.raises(ValueError, match="bw must be one of"):
        _fit_both(censored, np.sin(x[:, 0]), x, "c", bw=bw)


@pytest.mark.parametrize("bw", ["cv_ls", [0.5, 0.5]])
@pytest.mark.parametrize("reg_type", ["foo", "LL", "lc "])
def test_kernelreg_invalid_reg_type_raises(reg_type, bw):
    # An unknown reg_type raised a KeyError, at construction with a bandwidth
    # selection method and in fit with a user-specified bandwidth
    y = np.linspace(-1.0, 1.0, 30)
    x = np.column_stack([np.linspace(-2.0, 2.0, 30), np.cos(np.arange(30))])
    with pytest.raises(ValueError, match="reg_type must be one of: 'll', 'lc'"):
        KernelReg(y, x, "cc", reg_type=reg_type, bw=bw, rng=0)
    with pytest.raises(ValueError, match="reg_type must be one of: 'll', 'lc'"):
        nparam.KernelCensoredReg(y, x, "cc", reg_type, bw=bw, rng=0)


@pytest.mark.parametrize("var_type", ["cx", "cC", "c "])
def test_kernelreg_invalid_var_type_raises(var_type):
    # An unknown variable type raised a KeyError
    y = np.linspace(-1.0, 1.0, 30)
    x = np.column_stack([np.linspace(-2.0, 2.0, 30), np.arange(30) % 3])
    match = "var_type must contain only 'c' .continuous., 'o' .ordered. and"
    with pytest.raises(ValueError, match=match):
        KernelReg(y, x, var_type, bw=[0.5, 0.5], rng=0)
    with pytest.raises(ValueError, match=match):
        nparam.KernelCensoredReg(y, x, var_type, "ll", bw=[0.5, 0.5], rng=0)


def test_censored_reg_local_constant_deprecated():
    # Only the local linear estimator takes the censoring weights: with
    # reg_type="lc", fit, r_squared and the cv_ls bandwidth raise a TypeError
    y = np.minimum(np.linspace(-1.0, 1.0, 30), 0.5)
    x = np.column_stack([np.linspace(-2.0, 2.0, 30), np.cos(np.arange(30))])
    match = 'reg_type="lc" is deprecated and will raise a ValueError'
    with pytest.warns(FutureWarning, match=match) as record:
        model = nparam.KernelCensoredReg(
            y, x, "cc", "lc", bw=[0.5, 0.5], censor_val=0.5, rng=0
        )
    assert len(record) == 1
    assert record[0].filename == __file__
    assert model.reg_type == "lc"


@pytest.mark.filterwarnings("error::FutureWarning")
def test_censored_reg_local_linear_does_not_warn():
    y = np.minimum(np.linspace(-1.0, 1.0, 30), 0.5)
    x = np.column_stack([np.linspace(-2.0, 2.0, 30), np.cos(np.arange(30))])
    model = nparam.KernelCensoredReg(
        y, x, "cc", "ll", bw=[0.5, 0.5], censor_val=0.5, rng=0
    )
    assert model.reg_type == "ll"


@pytest.mark.filterwarnings("ignore::FutureWarning")
def test_kernelreg_zero_bw_for_discrete_variable():
    # zero is a valid bandwidth for a discrete variable, the kernel is an
    # indicator of an exact match on the variable, so zero must not raise
    rng = np.random.default_rng(12345)
    y = rng.standard_normal(50)
    x = np.column_stack((np.arange(50) % 2, rng.standard_normal(50)))
    model = KernelReg(y, x, "uc", bw=[0.0, 0.5], rng=12345)
    assert model.bw[0] == 0.0
    mean, mfx = model.fit()
    assert np.isfinite(mean).all()


@pytest.mark.parametrize(
    "reg_type, var_type, r2",
    [
        # np 0.70.5, with the data of the test computed in R
        # i <- 1:30; x1 <- 2 * sin(1.3 * i); x2 <- cos(0.7 * i)
        # o <- i %% 3; u <- (7 * i) %% 4
        # y <- sin(x1) + 0.5 * x2 + 0.4 * o - 0.3 * (u == 2) + 0.2 * sin(2.9 * i)
        # X <- data.frame(x1, x2, o = ordered(o), u = factor(u))
        # npreg(npregbw(xdat = X[, 1:k], ydat = y,
        #               bws = c(0.6, 0.5, 0.3, 0.4)[1:k],
        #               bandwidth.compute = FALSE, regtype = reg_type,
        #               ckertype = "gaussian", okertype = "wangvanryzin",
        #               ukertype = "aitchisonaitken"))$R2
        ("lc", "cc", 0.9054443409),
        ("ll", "cc", 0.9422738702),
        ("lc", "ccou", 0.9939692994),
    ],
)
def test_kernelreg_r_squared(reg_type, var_type, r2):
    # The R-squared measures the deviations from the mean of endog.  It used
    # the mean of the fitted values, which differs from the mean of endog.
    i = np.arange(1, 31)
    x1 = 2 * np.sin(1.3 * i)
    x2 = np.cos(0.7 * i)
    y = np.sin(x1) + 0.5 * x2 + 0.4 * (i % 3) - 0.3 * ((7 * i) % 4 == 2)
    y += 0.2 * np.sin(2.9 * i)
    exog = np.column_stack([x1, x2, i % 3, (7 * i) % 4]).astype(float)
    k_vars = len(var_type)
    bw = [0.6, 0.5, 0.3, 0.4][:k_vars]
    model = KernelReg(y, exog[:, :k_vars], var_type, reg_type=reg_type, bw=bw, rng=0)
    fitted = model.fit()[0]
    assert abs(fitted.mean() - y.mean()) > 1e-3
    dev, dev_fitted = y - y.mean(), fitted - y.mean()
    expected = (dev @ dev_fitted) ** 2 / ((dev @ dev) * (dev_fitted @ dev_fitted))
    npt.assert_allclose(model.r_squared(), expected, rtol=1e-12)
    npt.assert_allclose(model.r_squared(), r2, rtol=1e-8)


@pytest.mark.filterwarnings("ignore::FutureWarning")
def test_kernelreg_normal_reference_bw():
    # 'normal_reference' is the rule of thumb bandwidth of the continuous
    # variables, 1.06 * min(std, IQR / 1.349) * nobs ** (-1 / (4 + q)) with
    # the number q of continuous variables.  For evenly spaced values, the
    # standard deviation, 0.29 times the range, is the smaller.
    y = np.linspace(-1.0, 1.0, 200)
    x = np.linspace(-2.0, 2.0, 200)[:, None]
    model = KernelReg(y, x, "c", bw="normal_reference", rng=12345)
    expected = 1.06 * np.std(x, axis=0) * 200 ** (-1.0 / (4 + 1))
    npt.assert_allclose(model.bw, expected, rtol=1e-12)
    mean, mfx = model.fit()
    assert np.isfinite(mean).all()

    # The discrete variables are not smoothed, their bandwidth is 0 as in the
    # normal reference rule of the np package.  No bandwidth was returned for
    # them, and fit failed.
    x2 = np.column_stack((x[:, 0], np.arange(200) % 3))
    y2 = y + 0.5 * (x2[:, 1] == 1)
    for var_type in ("cu", "co"):
        model2 = KernelReg(y2, x2, var_type, bw="normal_reference", rng=12345)
        h = 1.06 * np.std(x2[:, 0], axis=0) * 200 ** (-1.0 / (4 + 1))
        npt.assert_allclose(model2.bw, [h, 0.0], rtol=1e-12)
        # the local linear fit of the observations at the same level
        points = np.array([[-1.0, 0.0], [0.5, 1.0], [1.5, 2.0]])
        mean2 = model2.fit(points)[0]
        for point, mean_i in zip(points, mean2, strict=True):
            level = x2[:, 1] == point[1]
            xc = x2[level, 0] - point[0]
            weights = np.exp(-0.5 * (xc / h) ** 2)
            design = np.column_stack([np.ones(level.sum()), xc])
            params = np.linalg.solve(
                design.T @ (weights[:, None] * design), design.T @ (weights * y2[level])
            )
            npt.assert_allclose(mean_i, params[0], rtol=1e-10)


def test_kernelreg_normal_reference_bw_of_tailed_variable():
    # The quartiles of the continuous variable are -1 and 1 for any
    # interpolation between order statistics, so that IQR / 1.349 = 2 / 1.349,
    # which is smaller than its standard deviation, 2.5
    x = np.r_[[-12.0] * 6, [-1.0] * 94, [0.0] * 100, [1.0] * 94, [12.0] * 6]
    exog = np.column_stack((x, np.arange(300) % 3))
    y = np.sin(x / 4) + (exog[:, 1] == 1) + 0.1 * np.cos(np.arange(300))
    h = 1.06 * 2 / 1.349 * 300 ** (-1.0 / (4 + 1))
    for var_type in ("cu", "co"):
        model = KernelReg(y, exog, var_type, bw="normal_reference", rng=0)
        npt.assert_allclose(model.bw, [h, 0.0], rtol=1e-12)
    model = KernelReg(y, x, "c", bw="normal_reference", rng=0)
    npt.assert_allclose(model.bw, h, rtol=1e-12)


def _tailed_and_discrete(nobs):
    # a continuous variable with heavy tails, whose IQR / 1.349 is smaller
    # than its standard deviation, and a discrete variable
    rng = np.random.default_rng(20261212)
    x = rng.standard_t(2, nobs)
    xd = rng.integers(0, 3, nobs)
    y = np.sin(x) + (xd == 1) + 0.3 * rng.standard_normal(nobs)
    q25, q75 = np.percentile(x, [25, 75])
    assert (q75 - q25) / 1.349 < 0.9 * np.std(x)
    return y, np.column_stack((x, xd))


# aic_hurvich constructs models without rng
@pytest.mark.filterwarnings("ignore:After 0.18 or January 2028:FutureWarning")
@pytest.mark.parametrize("bw", ["cv_ls", "aic"])
@pytest.mark.parametrize("var_type", ["c", "cu"])
def test_kernelreg_search_start_warns(bw, var_type):
    # The searches start at 1.06 * std * nobs ** (-1 / (4 + k_vars)), which
    # differs from the rule of thumb of the continuous variable, with the
    # interquartile range and with q = 1 continuous variable
    y, exog = _tailed_and_discrete(40)
    exog = exog[:, : len(var_type)]
    match = f"The bandwidth search of bw='{bw}' starts at"
    with pytest.warns(FutureWarning, match=match) as record:
        KernelReg(y, exog, var_type, reg_type="lc", bw=bw, rng=0)
    ours = [w for w in record if "bandwidth search" in str(w.message)]
    assert len(ours) == 1
    assert ours[0].filename == __file__


@pytest.mark.joblib
def test_kernelreg_search_start_does_not_warn(recwarn):
    # For evenly spaced values, the standard deviation is smaller than
    # IQR / 1.349, and with one variable q = k_vars.  The rule of thumb
    # itself does not search.  recwarn records the warning, which the
    # module ignores.
    x = np.linspace(-2.0, 2.0, 40)
    y = np.sin(x) + 0.3 * np.random.default_rng(5).standard_normal(40)
    y2, exog = _tailed_and_discrete(40)
    defaults = nparam.EstimatorSettings(
        efficient=True, randomize=False, n_sub=20, n_jobs=1
    )
    KernelReg(y, x, "c", reg_type="lc", bw="cv_ls", rng=0)
    KernelReg(y2, exog, "cu", bw="normal_reference", defaults=defaults, rng=0)
    assert not [w for w in recwarn if "bandwidth search" in str(w.message)]


@pytest.mark.joblib
def test_kernelreg_search_start_warns_once_efficient():
    # The models of the sub-samples do not warn, the model warns once for the
    # full sample
    y, exog = _tailed_and_discrete(80)
    defaults = nparam.EstimatorSettings(
        efficient=True, randomize=False, n_sub=40, n_jobs=1
    )
    match = "The bandwidth search of bw='cv_ls' starts at"
    with pytest.warns(FutureWarning, match=match) as record:
        KernelReg(y, exog, "cu", reg_type="lc", bw="cv_ls", defaults=defaults, rng=0)
    ours = [w for w in record if "bandwidth search" in str(w.message)]
    assert len(ours) == 1
    assert ours[0].filename == __file__


def test_censored_reg_search_start_warns():
    y, exog = _tailed_and_discrete(40)
    y = np.minimum(y, 1.0)
    match = "The bandwidth search of bw='cv_ls' starts at"
    with pytest.warns(FutureWarning, match=match) as record:
        nparam.KernelCensoredReg(y, exog, "cu", "ll", bw="cv_ls", censor_val=1.0, rng=0)
    ours = [w for w in record if "bandwidth search" in str(w.message)]
    assert len(ours) == 1
    assert ours[0].filename == __file__


@pytest.mark.parametrize("scale", [1, 1000])
def test_kernelreg_cv_ls_bw_of_unordered_variable_in_range(scale):
    # GH 3790: The bandwidth of an unordered variable is the smoothing
    # probability of the Aitchison-Aitken kernel, which is a valid kernel for
    # bw <= (levels - 1) / levels.  The dependent variable is independent of
    # the regressor, so the best bandwidth is the largest valid one.  The
    # search was not bounded and the bandwidth was 1e13 for these codes.
    rng = np.random.default_rng(3790)
    y = rng.standard_normal(60)
    x = scale * rng.integers(0, 3, 60)
    model = KernelReg(y, x, "u", reg_type="ll", bw="cv_ls", rng=0)
    npt.assert_allclose(model.bw, 2 / 3, rtol=1e-3)
    mean, mfx = model.fit()
    assert np.isfinite(mean).all()


@pytest.mark.parametrize(
    "reg_type, var_type", [("lc", "cc"), ("lc", "co"), ("ll", "cc")]
)
def test_kernelreg_cv_loo(reg_type, var_type):
    # The least-squares cross-validation criterion minimized by bw="cv_ls" is
    # the mean squared error of the leave-one-out estimates, computed directly
    # as Nadaraya-Watson means and local linear weighted least squares fits
    rng = np.random.default_rng(20261215)
    nobs = 15
    exog = np.column_stack([rng.standard_normal(nobs), rng.integers(0, 3, nobs)])
    if var_type == "cc":
        exog[:, 1] = rng.standard_normal(nobs)
    endog = np.sin(exog[:, 0]) + 0.3 * exog[:, 1] + 0.2 * rng.standard_normal(nobs)
    bw = np.array([0.6, 0.4])
    model = KernelReg(endog, exog, var_type, reg_type=reg_type, bw=bw, rng=0)
    loo = np.empty(nobs)
    for i in range(nobs):
        others = np.arange(nobs) != i
        weights = _product_weights(exog[others], exog[i], var_type, bw)
        if reg_type == "lc":
            loo[i] = weights @ endog[others] / weights.sum()
        else:
            loo[i] = _local_linear(endog[others], exog[others], exog[i], weights)[0]
    cv = model.cv_loo(bw, model.est[reg_type])
    npt.assert_allclose(cv, np.mean((endog - loo) ** 2), rtol=1e-10)


@pytest.mark.filterwarnings("error::RuntimeWarning")
@pytest.mark.parametrize("reg_type", ["lc", "ll"])
@pytest.mark.parametrize("ckertype, width", [("tricube", 0.5), ("gaussian", 0.002)])
def test_kernelreg_cv_loo_without_neighbour(reg_type, ckertype, width):
    # The first observation has no other observation within the support of
    # the tricube kernel, and the Gaussian kernel underflows to zero at the
    # other observations.  Its leave-one-out estimate is not defined: the
    # local constant criterion was nan, with a warning, and the local linear
    # estimate was 0.  The criterion is the largest float, as in np 0.70.5.
    x = np.r_[-3.0, np.linspace(0.0, 1.0, 11)]
    y = np.sin(x)
    bw = np.array([width])
    model = KernelReg(y, x, "c", reg_type=reg_type, bw=bw, ckertype=ckertype, rng=0)
    largest = np.finfo(np.float64).max
    assert model.cv_loo(bw, model.est[reg_type]) == largest
    assert model._cv_loo_lc(bw) == largest


# The leave-one-out design of the first observation has a single observation
# at the selected bandwidth, see test_kernelreg_ll_selected_bw_warns
@pytest.mark.filterwarnings("ignore:The local linear estimate:FutureWarning")
@pytest.mark.filterwarnings("ignore:The bandwidth selected by:FutureWarning")
@pytest.mark.filterwarnings("error::RuntimeWarning")
def test_kernelreg_cv_ls_bw_without_neighbour():
    # The first observation has no other observation within the tricube
    # kernel for bandwidths below gap.  The local linear criterion used 0 as
    # its leave-one-out estimate, and the search ended at 0.19.  The
    # criterion is the largest float at these bandwidths, and the smallest
    # criterion on a grid above gap is at gap.
    rng = np.random.default_rng(34)
    x = np.r_[-1.3, rng.uniform(-1.0, 1.0, 29)]
    y = np.sin(6 * x) + 0.1 * rng.standard_normal(30)
    gap = np.min(np.abs(x[1:] - x[0]))
    model = KernelReg(y, x, "c", reg_type="ll", bw="cv_ls", ckertype="tricube", rng=0)
    assert model.bw[0] >= gap
    npt.assert_allclose(model.bw, gap, rtol=1e-3)
    assert model.cv_loo(model.bw, model.est["ll"]) < np.finfo(np.float64).max


@pytest.mark.filterwarnings("error::RuntimeWarning")
@pytest.mark.parametrize("reg_type", ["lc", "ll"])
def test_kernelreg_cv_ls_bw_start_without_neighbour(reg_type):
    # The first observation has no other observation within the tricube
    # kernel at the normal reference start, 0.316, so the search ended there.
    # The local constant search took 1000 evaluations of a nan criterion.
    # The search starts from twice the normal reference bandwidth.
    rng = np.random.default_rng(1)
    x = np.r_[-1.3, rng.uniform(-1.0, 1.0, 29)]
    y = np.sin(6 * x) + 0.1 * rng.standard_normal(30)
    gap = np.min(np.abs(x[1:] - x[0]))
    model = KernelReg(
        y, x, "c", reg_type=reg_type, bw="cv_ls", ckertype="tricube", rng=0
    )
    assert model.bw[0] >= gap
    assert model.cv_loo(model.bw, model.est[reg_type]) < 1


def _loo_data(var_type, nobs=25):
    rng = np.random.default_rng(20261229)
    columns = {
        "c": lambda: rng.standard_normal(nobs),
        "o": lambda: rng.integers(0, 4, nobs).astype(float),
        "u": lambda: rng.integers(0, 3, nobs).astype(float),
    }
    exog = np.column_stack([columns[vtype]() for vtype in var_type])
    endog = np.sin(exog.sum(1)) + 0.2 * rng.standard_normal(nobs)
    return endog, exog


@pytest.mark.filterwarnings("error::RuntimeWarning")
@pytest.mark.parametrize(
    "var_type, kernels",
    [
        ("c", {}),
        ("cc", {}),
        ("ccc", {}),
        ("c", {"ckertype": "tricube"}),
        ("cc", {"ckertype": "tricube"}),
        ("cu", {}),
        ("cu", {"ukertype": "aitchison_aitken_reg"}),
        ("co", {}),
        ("co", {"okertype": "wangryzin_reg"}),
        ("cou", {}),
        (
            "cou",
            {
                "ckertype": "tricube",
                "okertype": "wangryzin_reg",
                "ukertype": "aitchison_aitken_reg",
            },
        ),
        ("u", {}),
        ("o", {}),
        ("ou", {"okertype": "wangryzin_reg"}),
    ],
)
def test_kernelreg_vectorized_lc_cv_loo(var_type, kernels):
    # The bandwidth search of the local constant estimator uses a vectorized
    # leave-one-out criterion, which is the criterion of cv_loo
    endog, exog = _loo_data(var_type)
    # the tricube kernel is zero beyond the bandwidth
    width = 3.0 if kernels.get("ckertype") == "tricube" else 0.8
    bw = np.array([{"c": width, "o": 0.4, "u": 0.3}[vtype] for vtype in var_type])
    model = KernelReg(endog, exog, var_type, reg_type="lc", bw=bw, rng=0, **kernels)
    expected = model.cv_loo(bw, model.est["lc"])
    # every leave-one-out estimate is defined at this bandwidth
    assert expected < 1
    npt.assert_allclose(model._cv_loo_lc(bw), expected, rtol=1e-12)
    # the criterion of the local constant estimator also on a local linear model
    model = KernelReg(endog, exog, var_type, reg_type="ll", bw=bw, rng=0, **kernels)
    npt.assert_allclose(model._cv_loo_lc(bw), expected, rtol=1e-12)


@pytest.mark.parametrize(
    "var_type, kernels",
    [
        ("cc", {}),
        ("cc", {"ckertype": "tricube"}),
        ("cou", {}),
        (
            "cou",
            {
                "ckertype": "tricube",
                "okertype": "wangryzin_reg",
                "ukertype": "aitchison_aitken_reg",
            },
        ),
        ("ou", {}),
    ],
)
def test_pairwise_product_kernel(var_type, kernels):
    # column i of the pairwise kernel is the product kernel at observation i
    from statsmodels.nonparametric._kernel_base import gpke, pairwise_product_kernel

    _, exog = _loo_data(var_type, nobs=20)
    bw = [{"c": 0.9, "o": 0.4, "u": 0.3}[vtype] for vtype in var_type]
    pairwise = pairwise_product_kernel(bw, exog, var_type, **kernels)
    for i in range(exog.shape[0]):
        expected = gpke(np.array(bw), exog, exog[i], var_type, tosum=False, **kernels)
        npt.assert_allclose(pairwise[:, i], expected, rtol=1e-13)


@pytest.mark.filterwarnings("error::RuntimeWarning")
@pytest.mark.parametrize(
    "var_type, kernels",
    [("c", {}), ("cc", {}), ("cu", {}), ("co", {"okertype": "wangryzin_reg"})],
)
def test_kernelreg_lc_cv_ls_bw_with_vectorized_criterion(
    var_type, kernels, monkeypatch
):
    # The vectorized criterion does not change the bandwidth of the search.
    # The criteria agree to rounding, which can change the last steps of the
    # search.
    endog, exog = _loo_data(var_type, nobs=40)
    model = KernelReg(
        endog, exog, var_type, reg_type="lc", bw="cv_ls", rng=0, **kernels
    )
    monkeypatch.setattr(KernelReg, "_cv_loo_lc", KernelReg.cv_loo)
    expected = KernelReg(
        endog, exog, var_type, reg_type="lc", bw="cv_ls", rng=0, **kernels
    )
    npt.assert_allclose(model.bw, expected.bw, rtol=1e-6)
    assert model.cv_loo(model.bw, model.est["lc"]) < 1


def test_kernelreg_cv_ls_bw_of_ordered_variable_below_one():
    # The Wang-Ryzin kernel is zero for bw = 1.  A local linear fit of codes
    # on a large scale ended with an unbounded bandwidth and failed with a
    # LinAlgError.
    rng = np.random.default_rng(3790)
    x = 1000 * rng.integers(0, 6, 60)
    y = x / 1000 + rng.standard_normal(60)
    model = KernelReg(y, x, "o", reg_type="ll", bw="cv_ls", rng=0)
    assert 0 < model.bw[0] < 1
    mean, mfx = model.fit()
    assert np.isfinite(mean).all()


@pytest.mark.parametrize(
    "kernels, expected",
    [
        # np 0.70.5, with okertype = "wangvanryzin" and
        # ukertype = "aitchisonaitken", and with "liracine" for both
        # i <- 1:30; x1 <- 2 * sin(1.3 * i); x2 <- cos(0.7 * i)
        # o <- i %% 3; u <- (7 * i) %% 4
        # y <- sin(x1) + 0.5 * x2 + 0.4 * o - 0.3 * (u == 2) + 0.2 * sin(2.9 * i)
        # X <- data.frame(x1, x2, o = ordered(o), u = factor(u))
        # bw <- npregbw(xdat = X, ydat = y, bws = c(0.6, 0.5, 0.3, 0.4),
        #               bandwidth.compute = FALSE, regtype = "ll",
        #               ckertype = "gaussian", okertype = ..., ukertype = ...)
        # f <- npreg(bws = bw, gradients = TRUE)
        # fitted(f)[1:6]; gradients(f)[1:6, 1:2]
        # and the same with exdat at the two new points
        (
            {},
            {
                "mean": [
                    1.771000586,
                    1.383675954,
                    -1.062036311,
                    -1.162057776,
                    0.9152093112,
                    0.2200371736,
                ],
                "grad1": [
                    0.4271241377,
                    0.5988841371,
                    0.4239655165,
                    0.2233498053,
                    0.6765594517,
                    -0.5512449208,
                ],
                "grad2": [
                    0.4160088638,
                    0.388245094,
                    0.2401155314,
                    0.4583132541,
                    0.2307379058,
                    1.39336765,
                ],
                "new_mean": [0.2491803241, 1.365231467],
                "new_grad1": [0.951447031, 0.5265021393],
                "new_grad2": [0.3122878107, 0.6096809971],
            },
        ),
        (
            {"okertype": "wangryzin_reg", "ukertype": "aitchison_aitken_reg"},
            {
                "mean": [
                    1.783936981,
                    1.381879788,
                    -1.022840319,
                    -1.115080203,
                    0.8794331489,
                    0.2433391383,
                ],
                "grad1": [
                    0.3671899418,
                    0.5447009093,
                    0.381578277,
                    0.1835190147,
                    0.7763002858,
                    -0.4908989098,
                ],
                "grad2": [
                    0.4004391852,
                    0.3797203492,
                    0.1911728961,
                    0.3116430911,
                    0.1487998656,
                    1.55201469,
                ],
                "new_mean": [0.2218127083, 1.186974339],
                "new_grad1": [0.9702546706, 0.3603124865],
                "new_grad2": [0.4081031501, 0.7850438141],
            },
        ),
    ],
)
def test_kernelreg_ll_discrete_variables_np(kernels, expected):
    # The local linear estimator is linear in the continuous variables only.
    # It was also linear in the codes of the discrete variables, so that the
    # fit changed when the levels of an unordered variable were relabeled.
    i = np.arange(1, 31)
    x1 = 2 * np.sin(1.3 * i)
    x2 = np.cos(0.7 * i)
    o = i % 3
    u = (7 * i) % 4
    y = np.sin(x1) + 0.5 * x2 + 0.4 * o - 0.3 * (u == 2) + 0.2 * np.sin(2.9 * i)
    exog = np.column_stack([x1, x2, o, u]).astype(float)
    bw = [0.6, 0.5, 0.3, 0.4]
    model = KernelReg(y, exog, "ccou", reg_type="ll", bw=bw, rng=0, **kernels)
    mean, mfx = model.fit()
    npt.assert_allclose(mean[:6], expected["mean"], rtol=1e-8)
    npt.assert_allclose(mfx[:6, 0], expected["grad1"], rtol=1e-8)
    npt.assert_allclose(mfx[:6, 1], expected["grad2"], rtol=1e-8)
    assert np.isnan(mfx[:, 2:]).all()
    new = np.array([[-0.5, 0.3, 1, 3], [1.2, -0.4, 2, 0]])
    new_mean, new_mfx = model.fit(new)
    npt.assert_allclose(new_mean, expected["new_mean"], rtol=1e-8)
    npt.assert_allclose(new_mfx[:, 0], expected["new_grad1"], rtol=1e-8)
    npt.assert_allclose(new_mfx[:, 1], expected["new_grad2"], rtol=1e-8)

    # relabeling the levels of the unordered variable does not change the fit
    relabel = np.array([7.0, -2.0, 30.0, 1.0])
    exog_relabel = exog.copy()
    exog_relabel[:, 3] = relabel[u]
    model_relabel = KernelReg(
        y, exog_relabel, "ccou", reg_type="ll", bw=bw, rng=0, **kernels
    )
    npt.assert_allclose(model_relabel.fit()[0], mean, rtol=1e-10)

    # the same estimator in KernelCensoredReg without censoring
    censored_kernels = {"okertype": "wangryzin", "ukertype": "aitchisonaitken"}
    censored_kernels.update(kernels)
    for data in (exog, exog_relabel):
        censored = nparam.KernelCensoredReg(
            y, data, "ccou", "ll", bw=bw, censor_val=None, rng=0, **censored_kernels
        )
        censored_mean, censored_mfx = censored.fit(data[:6])
        npt.assert_allclose(censored_mean, expected["mean"], rtol=1e-8)
        npt.assert_allclose(censored_mfx[:, 0], expected["grad1"], rtol=1e-8)
        assert np.isnan(censored_mfx[:, 2:]).all()


@pytest.mark.filterwarnings("ignore::FutureWarning")
def test_kernelreg_aic_bw_of_unordered_variable_in_range():
    # The search of the AIC evaluated the criterion at negative bandwidths,
    # which are rejected as user-specified bandwidths
    rng = np.random.default_rng(3790)
    x = rng.integers(0, 3, 80)
    y = (x == 1) + 0.5 * rng.standard_normal(80)
    model = KernelReg(y, x, "u", reg_type="lc", bw="aic", rng=0)
    assert 0 < model.bw[0] <= 2 / 3


# the search of cv_ls visits bandwidths for which the local constant
# leave-one-out fit of an observation has no weight
@pytest.mark.filterwarnings("ignore:invalid value encountered in divide")
# the local linear cv_ls bandwidths warn that they can change after 0.18
@pytest.mark.filterwarnings("ignore:The bandwidth selected by bw='cv_ls':FutureWarning")
@pytest.mark.parametrize(
    "reg_type, var_type, kernels",
    [
        ("ll", "c", {"ckertype": "tricube"}),
        ("lc", "cu", {"ukertype": "aitchison_aitken_reg"}),
        ("lc", "co", {"okertype": "wangryzin_reg"}),
    ],
)
@pytest.mark.joblib
def test_kernelreg_efficient_bw_uses_model_kernels(reg_type, var_type, kernels):
    # The bandwidths of the sub-samples were selected with the default
    # kernels instead of the kernels of the model.
    rng = np.random.default_rng(20261225)
    nobs = 150
    exog = np.column_stack([rng.standard_normal(nobs), rng.integers(0, 3, nobs)])
    exog = exog[:, : len(var_type)]
    endog = np.sin(2 * exog[:, 0]) + 0.3 * rng.standard_normal(nobs)
    if len(var_type) == 2:
        endog += 0.5 * (exog[:, 1] == 1)
    settings = nparam.EstimatorSettings(
        efficient=True, n_sub=50, randomize=False, return_only_bw=True, n_jobs=1
    )
    model = KernelReg(
        endog,
        exog,
        var_type,
        reg_type=reg_type,
        bw="cv_ls",
        defaults=settings,
        rng=0,
        **kernels,
    )
    # with return_only_bw, the median of the bandwidths of the blocks
    bw_sub = [
        KernelReg(
            endog[start : start + 50],
            exog[start : start + 50],
            var_type,
            reg_type=reg_type,
            bw="cv_ls",
            rng=0,
            **kernels,
        ).bw
        for start in (0, 50, 100)
    ]
    npt.assert_allclose(model.bw, np.median(bw_sub, axis=0), rtol=1e-12)


@pytest.mark.filterwarnings("ignore:invalid value encountered in divide")
@pytest.mark.joblib
def test_kernelreg_efficient_cv_ls_bw_of_unordered_variable_in_range():
    # The efficient estimation scales the bandwidths of sub samples up to the
    # full sample
    rng = np.random.default_rng(3790)
    xc = rng.standard_normal(150)
    xu = rng.integers(0, 3, 150)
    y = np.sin(xc) + (xu == 1) + 0.3 * rng.standard_normal(150)
    model = KernelReg(
        y,
        np.column_stack((xc, 1000 * xu)),
        "cu",
        reg_type="lc",
        bw="cv_ls",
        defaults=nparam.EstimatorSettings(efficient=True, n_sub=50, n_jobs=1),
        rng=0,
    )
    assert model.bw[0] > 0
    assert 0 < model.bw[1] <= 2 / 3


def _plotting_position_quantile(x, prob):
    # quantile with the plotting positions (k - 0.4) / (n + 0.2), the default
    # of scipy.stats.mstats.mquantiles (alphap = betap = 0.4)
    x = np.sort(np.asarray(x, dtype=float), axis=0)
    n = x.shape[0]
    aleph = n * prob + 0.4 + 0.2 * prob
    k = int(np.floor(np.clip(aleph, 1, n - 1)))
    gamma = np.clip(aleph - k, 0, 1)
    return (1 - gamma) * x[k - 1] + gamma * x[k]


def _dispersion(x):
    # the minimum of the standard deviation and the interquartile range / 1.349
    iqr = _plotting_position_quantile(x, 0.75) - _plotting_position_quantile(x, 0.25)
    return np.minimum(np.std(x, axis=0), iqr / 1.349)


@pytest.mark.parametrize(
    "nobs, randomize, return_median, return_only_bw",
    [
        (150, False, True, False),
        (150, False, False, False),
        (120, True, True, False),
        (200, False, True, True),
    ],
)
@pytest.mark.joblib
def test_kernelreg_efficient_normal_reference(
    nobs, randomize, return_median, return_only_bw
):
    # The efficient bandwidth scales the bandwidths of sub-samples of size
    # n_sub to the full sample: bw = c * dispersion * nobs ** (-1 / (4 + k)),
    # c the median or mean over the sub-samples of
    # bw_sub / (dispersion_sub * n_sub ** (-1 / (4 + k))).  With the normal
    # reference rule, bw_sub = 1.06 * dispersion_sub * n_sub ** (-1 / (4 + q))
    # with q = k continuous variables, so that c = 1.06 and bw is the normal
    # reference bandwidth of the full sample.  The sub-samples are
    # consecutive blocks of n_sub observations, nobs is a multiple of n_sub,
    # or the first n_sub observations of n_res random permutations.
    # return_only_bw=True gives the median of bw_sub.
    rng = np.random.default_rng(20261216)
    exog = np.column_stack([rng.standard_normal(nobs), rng.exponential(size=nobs)])
    endog = exog[:, 0] + np.log1p(exog[:, 1]) + 0.3 * rng.standard_normal(nobs)
    n_sub, n_res = 50, 4
    settings = nparam.EstimatorSettings(
        efficient=True,
        randomize=randomize,
        n_sub=n_sub,
        n_res=n_res,
        return_median=return_median,
        return_only_bw=return_only_bw,
        n_jobs=1,
    )
    model = KernelReg(
        endog, exog, "cc", bw="normal_reference", defaults=settings, rng=12345
    )

    if randomize:
        generator = np.random.default_rng(12345)
        data = np.column_stack([endog, exog])
        subsamples = []
        for _ in range(n_res):
            generator.shuffle(data)
            subsamples.append(data[:n_sub, 1:].copy())
    else:
        subsamples = [exog[i : i + n_sub] for i in range(0, nobs, n_sub)]
    bw_sub = np.array(
        [1.06 * _dispersion(sub) * n_sub ** (-1 / 6) for sub in subsamples]
    )
    if return_only_bw:
        expected = np.median(bw_sub, axis=0)
    else:
        expected = 1.06 * _dispersion(exog) * nobs ** (-1 / 6)
    npt.assert_allclose(model.bw, expected, rtol=1e-10)


@pytest.mark.parametrize(
    "okertype, ukertype, upper",
    [
        ("wangryzin", "aitchisonaitken", [1 - 1e-10, 2 / 3]),
        ("wangryzin_reg", "aitchison_aitken_reg", [1.0, 1.0]),
    ],
)
def test_kernelreg_bw_bounds_of_discrete_kernels(okertype, ukertype, upper):
    # The regression versions of the kernels are weights that are one for
    # the same value, so a bandwidth of one is valid for them
    rng = np.random.default_rng(3790)
    x = np.column_stack((rng.integers(0, 4, 40), rng.integers(0, 3, 40)))
    model = KernelReg(
        rng.standard_normal(40),
        x,
        "ou",
        bw=[0.5, 0.5],
        okertype=okertype,
        ukertype=ukertype,
        rng=0,
    )
    lower, bound = model._get_bw_bounds()
    npt.assert_allclose(lower, 1e-10)
    npt.assert_allclose(bound, upper)


def _np_reference_data():
    # data that R computes from the same expressions, for the reference
    # values of the np package (version 0.70.5) below
    # i <- 1:30; x1 <- 2 * sin(1.3 * i); x2 <- cos(0.7 * i)
    # o <- i %% 3; u <- (7 * i) %% 4
    # y <- sin(x1) + 0.5 * x2 + 0.4 * o - 0.3 * (u == 2) + 0.2 * sin(2.9 * i)
    # X <- data.frame(x1, x2, o = ordered(o), u = factor(u))
    i = np.arange(1, 31)
    x1 = 2 * np.sin(1.3 * i)
    x2 = np.cos(0.7 * i)
    o = i % 3
    u = (7 * i) % 4
    y = np.sin(x1) + 0.5 * x2 + 0.4 * o - 0.3 * (u == 2) + 0.2 * np.sin(2.9 * i)
    return y, np.column_stack([x1, x2, o, u]).astype(float)


NP_LC_MIXED = {
    # bw <- npregbw(xdat = X, ydat = y, bws = c(0.6, 0.5, 0.3, 0.4),
    #               bandwidth.compute = FALSE, regtype = "lc",
    #               ckertype = "gaussian", okertype = okertype,
    #               ukertype = ukertype)
    # fit <- npreg(bws = bw, gradients = TRUE)
    # fitted(fit)[1:6]; gradients(fit)[1:6, 1:2]
    # the same at exdat = data.frame(x1 = c(-0.5, 1.2), x2 = c(0.3, -0.4),
    #   o = ordered(c(1, 2), levels = 0:2), u = factor(c(3, 0), levels = 0:3))
    # The regression kernels of statsmodels are the "liracine" kernels of np
    ("wangryzin", "aitchisonaitken"): {  # "wangvanryzin", "aitchisonaitken"
        "mean": [
            1.635255747,
            1.507565963,
            -1.040928315,
            -1.148077915,
            0.9195230635,
            0.2537698793,
        ],
        "grad1": [
            0.07342510668,
            0.2371280674,
            0.1067740321,
            0.0421066411,
            0.09382981797,
            -0.06819318096,
        ],
        "grad2": [
            0.1564384294,
            0.1952090663,
            0.06632224564,
            0.02834881181,
            0.05025591714,
            0.07076053467,
        ],
        "new_mean": [0.4117465797, 1.732723917],
        "new_grad": [[0.9967582079, -0.05473373047], [0.4187865485, 0.3925096614]],
    },
    ("wangryzin_reg", "aitchison_aitken_reg"): {  # "liracine", "liracine"
        "mean": [
            1.630787685,
            1.498140982,
            -1.005223805,
            -1.095552818,
            0.8714891517,
            0.3290435719,
        ],
        "grad1": [
            0.08726516844,
            0.3005386216,
            0.1646748692,
            0.05549525622,
            0.2249823119,
            -0.102680347,
        ],
        "grad2": [
            0.1559749104,
            0.1743235958,
            0.09204614703,
            0.02925698583,
            0.07128311798,
            0.1962863651,
        ],
        "new_mean": [0.3836638383, 1.558919841],
        "new_grad": [[0.9683331227, 0.01698046991], [0.4399043706, 0.5357050573]],
    },
}


@pytest.mark.parametrize("okertype, ukertype", list(NP_LC_MIXED))
def test_kernelreg_lc_mixed_np(okertype, ukertype):
    # local constant estimate and its derivatives with continuous, ordered and
    # unordered variables at fixed bandwidths, compared with the np package
    expected = NP_LC_MIXED[okertype, ukertype]
    y, exog = _np_reference_data()
    model = KernelReg(
        y,
        exog,
        "ccou",
        reg_type="lc",
        bw=[0.6, 0.5, 0.3, 0.4],
        okertype=okertype,
        ukertype=ukertype,
        rng=0,
    )
    mean, mfx = model.fit()
    npt.assert_allclose(mean[:6], expected["mean"], rtol=1e-8)
    npt.assert_allclose(mfx[:6, 0], expected["grad1"], rtol=1e-8)
    npt.assert_allclose(mfx[:6, 1], expected["grad2"], rtol=1e-8)
    assert np.isnan(mfx[:, 2:]).all()

    mean, mfx = model.fit([[-0.5, 0.3, 1, 3], [1.2, -0.4, 2, 0]])
    npt.assert_allclose(mean, expected["new_mean"], rtol=1e-8)
    npt.assert_allclose(mfx[:, :2], expected["new_grad"], rtol=1e-8)


NP_CONTINUOUS = {
    # bw <- npregbw(xdat = X[, 1:2], ydat = y, bws = c(0.6, 0.5),
    #               bandwidth.compute = FALSE, regtype = reg_type,
    #               ckertype = "gaussian")
    # fit <- npreg(bws = bw, gradients = TRUE)
    # fitted(fit)[1:6]; gradients(fit)[1:6, ]
    # npsigtest(bws = bw, pivot = FALSE, boot.num = 9)$In
    "lc": {
        "mean": [
            1.660568487,
            1.306537564,
            -0.9004527029,
            -0.9688682481,
            0.3917227013,
            0.8042760489,
        ],
        "grad1": [
            0.07372990647,
            0.3265311016,
            0.2331824772,
            0.02498502196,
            0.7147260254,
            -0.1123637125,
        ],
        "grad2": [
            0.1855491745,
            0.5108264113,
            0.2118332998,
            -0.0002340695396,
            0.0480628564,
            0.8839181652,
        ],
        "In": [0.2009060599, 0.2142386413],
    },
    "ll": {
        "mean": [
            1.88500381,
            1.24962828,
            -0.8322596783,
            -0.9740968336,
            0.4881809355,
            0.3477636141,
        ],
        "grad1": [
            0.2870843724,
            0.3954611502,
            0.2700852049,
            0.07352148588,
            0.7117819671,
            -0.2988074472,
        ],
        "grad2": [
            0.4454272286,
            0.8462898511,
            0.3139368899,
            -0.05838754649,
            -0.1938084915,
            1.7720061,
        ],
        "In": [0.1980307462, 0.6649355584],
    },
}


@pytest.mark.parametrize("reg_type", ["lc", "ll"])
def test_kernelreg_continuous_np(reg_type):
    # mean and marginal effects with continuous variables at fixed bandwidths,
    # and the statistic of the significance test of each variable, the mean of
    # the squared marginal effects, compared with the np package
    expected = NP_CONTINUOUS[reg_type]
    y, exog = _np_reference_data()
    model = KernelReg(y, exog[:, :2], "cc", reg_type=reg_type, bw=[0.6, 0.5], rng=0)
    mean, mfx = model.fit()
    npt.assert_allclose(mean[:6], expected["mean"], rtol=1e-8)
    npt.assert_allclose(mfx[:6, 0], expected["grad1"], rtol=1e-8)
    npt.assert_allclose(mfx[:6, 1], expected["grad2"], rtol=1e-8)
    for j in range(2):
        test = kernel_regression.TestRegCoefC(model, [j], nboot=1, rng=0)
        npt.assert_allclose(test.test_stat, expected["In"][j], rtol=1e-8)


def test_kernelreg_flat_kernels():
    # With a huge bandwidth the Gaussian weights differ from 1 by at most
    # 1e-11, so that the local linear estimator is the OLS fit.  With the
    # upper bound 1 of the bandwidths of the regression kernels of the
    # discrete variables all weights are 1 and the local constant estimator
    # is the mean.
    y, exog = _np_reference_data()
    ols = sm.OLS(y, sm.add_constant(exog[:, :2])).fit()
    data_predict = np.vstack([exog[:5], [[0.2, -0.3, 1.5, 2.5]]])
    model = KernelReg(y, exog[:, :2], "cc", reg_type="ll", bw=[1e6, 1e6], rng=0)
    mean, mfx = model.fit(data_predict[:, :2])
    expected = ols.predict(sm.add_constant(data_predict[:, :2]))
    npt.assert_allclose(mean, expected, rtol=1e-8)
    npt.assert_allclose(mfx, np.tile(ols.params[1:], (6, 1)), rtol=1e-7)

    model = KernelReg(
        y,
        exog,
        "ccou",
        reg_type="lc",
        bw=[1e6, 1e6, 1.0, 1.0],
        okertype="wangryzin_reg",
        ukertype="aitchison_aitken_reg",
        rng=0,
    )
    npt.assert_allclose(model.fit(data_predict)[0], y.mean(), rtol=1e-10)


def test_kernelreg_ll_tricube():
    # local linear estimator with the tricube kernel, a weighted least squares
    # fit with the product tricube weights, which are 0 outside the bandwidth
    y, exog = _np_reference_data()
    exog = exog[:, :2]
    bw = np.array([1.5, 1.2])
    model = KernelReg(y, exog, "cc", reg_type="ll", bw=bw, ckertype="tricube", rng=0)
    data_predict = exog[:6].copy()
    data_predict[:, 0] += 0.1
    mean, mfx = model.fit(data_predict)
    for i, point in enumerate(data_predict):
        weights = _product_weights(exog, point, "cc", bw, ckertype="tricube")
        assert 0 < (weights == 0).sum() < 25
        expected_mean, expected_mfx = _local_linear(y, exog, point, weights)
        npt.assert_allclose(mean[i], expected_mean, rtol=1e-10)
        npt.assert_allclose(mfx[i], expected_mfx, rtol=1e-8)


def _hours_with_gap():
    # hours of the day without an observation between 9 and 11
    rng = np.random.default_rng(12)
    x = np.r_[rng.uniform(0, 9, 30), rng.uniform(11, 24, 40)]
    y = np.sin(x / 4) + 0.1 * rng.standard_normal(x.size)
    return y, x


@pytest.mark.filterwarnings("error::RuntimeWarning")
@pytest.mark.parametrize("scale", [1.0, 60.0])
def test_kernelreg_ll_without_neighbour_is_nan(scale):
    # No observation is within the tricube bandwidth of 9.6 and 10.0, so that
    # the local linear estimate is not defined.  It was 0, the local constant
    # estimate is nan.  scale=60 measures the hours in minutes.
    y, x = _hours_with_gap()
    x = scale * x[:, None]
    bw = [scale]
    data_predict = scale * np.array([[8.5], [9.6], [10.0], [12.0]])
    model = KernelReg(y, x, "c", reg_type="ll", bw=bw, ckertype="tricube", rng=0)
    mean, mfx = model.fit(data_predict)
    assert np.isnan(mean[1:3]).all()
    assert np.isnan(mfx[1:3]).all()
    for i in (0, 3):
        weights = _product_weights(x, data_predict[i], "c", bw, ckertype="tricube")
        expected_mean, expected_mfx = _local_linear(y, x, data_predict[i], weights)
        npt.assert_allclose(mean[i], expected_mean, rtol=1e-10)
        npt.assert_allclose(mfx[i], expected_mfx, rtol=1e-8)


@pytest.mark.parametrize("scale", [1.0, 60.0])
def test_kernelreg_ll_single_neighbour_warns(scale):
    # A single observation is within the bandwidth of 10.4.  The minimum norm
    # solution of b0 + d * b1 = y_1 depends on the units of x, the ridge
    # solution after statsmodels 0.18 is the local constant estimate y_1.
    y, x = _hours_with_gap()
    model = KernelReg(
        y, scale * x, "c", reg_type="ll", bw=[scale], ckertype="tricube", rng=0
    )
    match = "The local linear estimate at a point whose observations"
    with pytest.warns(FutureWarning, match=match) as record:
        mean, mfx = model.fit([10.4 * scale])
    assert len(record) == 1
    assert record[0].filename == __file__
    (neighbour,) = np.flatnonzero(np.abs(x - 10.4) < 1)
    d = scale * (x[neighbour] - 10.4)
    npt.assert_allclose(mean, y[neighbour] / (1 + d**2), rtol=1e-10)
    npt.assert_allclose(mfx[:, 0], y[neighbour] * d / (1 + d**2), rtol=1e-10)


@pytest.mark.filterwarnings("error:The local linear estimate:FutureWarning")
def test_kernelreg_ll_ties_at_point_do_not_warn():
    # Hours recorded as whole hours: within the bandwidth 0.5 of a whole hour
    # all observations are at the point, so that the slope is not determined.
    # The minimum norm and the ridge solutions are the mean of endog at the
    # point with slope 0.
    rng = np.random.default_rng(13)
    x = rng.integers(0, 24, 120).astype(float)
    y = np.sin(x / 4) + 0.1 * rng.standard_normal(120)
    model = KernelReg(y, x, "c", reg_type="ll", bw=[0.5], ckertype="tricube", rng=0)
    points = np.array([3.0, 12.0, 20.0])
    mean, mfx = model.fit(points)
    expected = [y[x == point].mean() for point in points]
    npt.assert_allclose(mean, expected, rtol=1e-10)
    # the slopes are 0, atol as rtol does not apply at 0
    npt.assert_allclose(mfx, 0, atol=1e-12)


def test_kernelreg_ll_collinear_neighbours_warn():
    # Two regressors measured in the same way: the three observations within
    # the bandwidth of the point lie on the diagonal, so that the local plane
    # is not determined, although there are as many observations as
    # coefficients.  The minimum norm solution is the local linear fit along
    # the diagonal.
    rng = np.random.default_rng(14)
    near = np.array([[0.0, 0.0], [0.1, 0.1], [0.2, 0.2]])
    exog = np.vstack([near, rng.uniform(2, 5, (30, 2))])
    y = exog.sum(1) ** 2 + 0.1 * rng.standard_normal(33)
    bw = [0.3, 0.3]
    model = KernelReg(y, exog, "cc", reg_type="ll", bw=bw, ckertype="tricube", rng=0)
    point = np.array([0.1, 0.1])
    match = "The local linear estimate at a point whose observations"
    with pytest.warns(FutureWarning, match=match):
        mean, mfx = model.fit(point)
    weights = _product_weights(exog, point, "cc", bw, ckertype="tricube")
    assert (weights > 0).sum() == 3
    expected_mean, expected_slope = _local_linear(y, exog[:, :1], point[:1], weights)
    npt.assert_allclose(mean, expected_mean, rtol=1e-10)
    npt.assert_allclose(mfx[0], expected_slope.repeat(2) / 2, rtol=1e-8)


@pytest.mark.parametrize("n_near", [1, 2])
def test_kernelreg_local_linear_ridge(n_near):
    # The ridge solution of a singular local design, which local linear
    # estimates will be after statsmodels 0.18 is released, minimizes the
    # weighted sum of squared residuals plus r * ((b_0 - m) ** 2 + |b_s| ** 2)
    # with r = max(diag(M)) / nobs and the local constant estimate m, computed
    # here as an augmented least squares problem.  With one observation, it is
    # its value with slopes 0.
    rng = np.random.default_rng(15)
    nobs = 30
    dx = rng.uniform(-1, 1, (n_near, 2))
    y = rng.standard_normal(n_near)
    weights = rng.uniform(0.2, 1, n_near)
    design = np.column_stack([np.ones(n_near), dx])
    M = design.T @ (weights[:, None] * design)
    V = design.T @ (weights * y)
    coef = KernelReg._local_linear_ridge(M, V[:, None], nobs)
    ridge = np.diag(M).max() / nobs
    local_constant = weights @ y / weights.sum()
    augmented = np.vstack(
        [np.sqrt(weights)[:, None] * design, np.sqrt(ridge) * np.eye(3)]
    )
    target = np.r_[np.sqrt(weights) * y, np.sqrt(ridge) * local_constant, 0, 0]
    expected = np.linalg.lstsq(augmented, target, rcond=None)[0]
    # atol for the slopes of a single observation, which are 0 up to rounding:
    # the condition number of 47 times eps is 1e-14
    npt.assert_allclose(coef[:, 0], expected, rtol=1e-10, atol=1e-12)
    if n_near == 1:
        npt.assert_allclose(coef[0, 0], y[0], rtol=1e-12)
        # the slopes are 0, atol as rtol does not apply at 0
        npt.assert_allclose(coef[1:, 0], 0, atol=1e-12)


@pytest.mark.filterwarnings("error:The local linear estimate:FutureWarning")
def test_kernelreg_local_linear_negative_weights():
    # Negative weights, of an ordered variable with a bandwidth above 1, give
    # an indefinite design matrix.  Its rank is checked on the singular values
    # of the matrix scaled to a unit absolute diagonal, and a nonsingular one
    # is solved.
    rng = np.random.default_rng(18)
    exog = rng.standard_normal((10, 2))
    y = rng.standard_normal(10)
    model = KernelReg(y, exog, "cc", reg_type="ll", bw=[1.0, 1.0], rng=0)
    design = np.column_stack([np.ones(10), exog])
    weights = rng.uniform(-1, -0.2, 10)
    M = design.T @ (weights[:, None] * design)
    V = design.T @ (weights * y)
    coef = model._local_linear_coef(M, V[:, None], weights, 10)
    npt.assert_allclose(coef[:, 0], np.linalg.solve(M, V), rtol=1e-10)


@pytest.mark.filterwarnings("error:The local linear estimate:FutureWarning")
def test_kernelreg_ll_units_of_variable():
    # x in units of 1e-9: the condition number of the local design is above
    # 1e18, and its pseudo-inverse discarded the direction of the constant, so
    # that the mean was 0.  The estimates do not depend on the units.
    rng = np.random.default_rng(19)
    x = rng.uniform(0, 1, (60, 1))
    y = np.sin(3 * x[:, 0]) + 0.1 * rng.standard_normal(60)
    points = np.array([[0.25], [0.5]])
    model = KernelReg(y, 1e9 * x, "c", reg_type="ll", bw=[0.2e9], rng=0)
    mean, mfx = model.fit(1e9 * points)
    for i, point in enumerate(points):
        weights = _product_weights(x, point, "c", [0.2])
        expected_mean, expected_mfx = _local_linear(y, x, point, weights)
        npt.assert_allclose(mean[i], expected_mean, rtol=1e-8)
        npt.assert_allclose(1e9 * mfx[i], expected_mfx, rtol=1e-6)


def _cluster_and_pair():
    # 60 observations in the unit square and two observations far from them,
    # whose local linear fits without the other one are not determined
    rng = np.random.default_rng(16)
    exog = np.vstack([rng.uniform(0, 1, (60, 2)), [[5.0, 5.0], [5.05, 5.02]]])
    y = np.sin(3 * exog[:, 0]) + exog[:, 1] + 0.1 * rng.standard_normal(62)
    return y, exog


# on main, aic_hurvich constructs models without rng
@pytest.mark.filterwarnings("ignore:After 0.18 or January 2028:FutureWarning")
@pytest.mark.parametrize("bw", ["cv_ls", "aic"])
def test_kernelreg_ll_selected_bw_warns(bw):
    # The searches do not warn, the criterion at the selected bandwidth does
    y, exog = _cluster_and_pair()
    match = f"The bandwidth selected by bw='{bw}' can change"
    with pytest.warns(FutureWarning, match=match) as record:
        KernelReg(y, exog, "cc", reg_type="ll", bw=bw, ckertype="tricube", rng=0)
    ours = [w for w in record if "local linear" in str(w.message)]
    assert len(ours) == 1
    assert ours[0].filename == __file__


@pytest.mark.filterwarnings("error:The local linear estimate:FutureWarning")
@pytest.mark.filterwarnings("error:The bandwidth selected by:FutureWarning")
@pytest.mark.joblib
def test_kernelreg_ll_selected_bw_does_not_warn():
    # The Gaussian weights of the observations in the unit square do not
    # underflow.  The local constant estimates do not change.  The efficient
    # estimation selects the bandwidths on blocks of the sample and is not
    # checked.
    y, exog = _cluster_and_pair()
    KernelReg(y[:60], exog[:60], "cc", reg_type="ll", bw="cv_ls", rng=0)
    KernelReg(y, exog, "cc", reg_type="lc", bw="cv_ls", ckertype="tricube", rng=0)
    defaults = nparam.EstimatorSettings(
        efficient=True, randomize=False, n_sub=62, n_jobs=1
    )
    KernelReg(
        y,
        exog,
        "cc",
        reg_type="ll",
        bw="cv_ls",
        ckertype="tricube",
        defaults=defaults,
        rng=0,
    )


def test_censored_reg_ll_without_neighbour_is_nan():
    # As KernelReg: nan at a point without an observation within the bandwidth
    rng = np.random.default_rng(17)
    exog = rng.uniform(0, 1, (40, 2))
    y = np.minimum(exog.sum(1) + 0.1 * rng.standard_normal(40), 1.5)
    model = nparam.KernelCensoredReg(
        y, exog, "cc", "ll", bw=[0.4, 0.4], ckertype="tricube", censor_val=1.5, rng=0
    )
    mean, mfx = model.fit(np.array([[3.0, 3.0], [0.5, 0.5]]))
    assert np.isnan(mean[0])
    assert np.isnan(mfx[0]).all()
    assert np.isfinite(mean[1])
    assert np.isfinite(mfx[1]).all()


def _nadaraya_watson(endog, exog, var_type, bw, point, ckertype):
    # local constant estimate with the Gaussian or tricube kernel for
    # continuous variables and the default kernels of KernelReg, Wang-Ryzin
    # for ordered and Aitchison-Aitken for unordered variables
    weights = np.ones(exog.shape[0])
    for j, vtype in enumerate(var_type):
        diff = exog[:, j] - point[j]
        if vtype == "c" and ckertype == "gaussian":
            weights *= np.exp(-0.5 * (diff / bw[j]) ** 2)
        elif vtype == "c":
            weights *= np.clip(1 - np.abs(diff / bw[j]) ** 3, 0, None) ** 3
        elif vtype == "o":
            weights *= np.where(
                diff == 0, 1 - bw[j], 0.5 * (1 - bw[j]) * bw[j] ** np.abs(diff)
            )
        else:
            n_levels = len(np.unique(exog[:, j]))
            weights *= np.where(diff == 0, 1 - bw[j], bw[j] / (n_levels - 1))
    return weights @ endog / weights.sum()


LC_MFX_CASES = [
    ("c", "gaussian", [0.4]),
    ("cc", "gaussian", [0.4, 0.6]),
    ("oc", "gaussian", [0.4, 0.6]),
    ("cu", "gaussian", [0.4, 0.6]),
    ("c", "tricube", [1.0]),
    ("cc", "tricube", [1.0, 1.2]),
    ("cu", "tricube", [1.0, 0.6]),
]


@pytest.mark.parametrize("point", range(5))
@pytest.mark.parametrize(
    "var_type, ckertype, bw, col",
    [
        (var_type, ckertype, bw, col)
        for var_type, ckertype, bw in LC_MFX_CASES
        for col in range(len(var_type))
    ],
)
def test_kernelreg_lc_mfx(var_type, ckertype, bw, col, point):
    # The marginal effects of the local constant estimator are the partial
    # derivatives of the mean with respect to the continuous variables and
    # nan for the discrete variables. They were 2 / nobs times the
    # derivative of the Gaussian kernel estimate with one continuous
    # variable, and all columns had the same value with several variables.
    rng = np.random.default_rng(20261209)
    nobs = 50
    exog = np.column_stack(
        [
            rng.standard_normal(nobs) if vtype == "c" else rng.integers(0, 3, nobs)
            for vtype in var_type
        ]
    ).astype(float)
    endog = np.sin(exog).sum(1) + 0.2 * rng.standard_normal(nobs)
    bw = np.array(bw)
    model = KernelReg(
        endog, exog, var_type, reg_type="lc", bw=bw, ckertype=ckertype, rng=0
    )
    x0 = exog[point]
    mean, mfx = model.fit(x0[None, :])
    assert mfx.shape == (1, len(var_type))

    expected = _nadaraya_watson(endog, exog, var_type, bw, x0, ckertype)
    npt.assert_allclose(mean[0], expected, rtol=1e-10)
    if var_type[col] != "c":
        assert np.isnan(mfx[0, col])
        return
    step = 1e-5
    shift = np.zeros(len(var_type))
    shift[col] = step
    upper = model.fit((x0 + shift)[None, :])[0][0]
    lower = model.fit((x0 - shift)[None, :])[0][0]
    npt.assert_allclose(mfx[0, col], (upper - lower) / (2 * step), rtol=1e-6)


@pytest.mark.parametrize("var_type", ["cu", "co"])
def test_kernelreg_sig_test_discrete_levels_from_one(var_type):
    # The statistic of the test of a discrete variable compares the fits at
    # its levels with the fit at the first level.  It compared them with the
    # fit at the value 0, so that the statistic changed when the levels were
    # coded from 1 instead of 0, although the fits are the same.
    rng = np.random.default_rng(20261222)
    nobs = 50
    xc = rng.standard_normal(nobs)
    z = rng.integers(0, 3, nobs)
    y = np.sin(xc) + 0.8 * (z == 0) + 0.3 * rng.standard_normal(nobs)
    stat, sig = [], []
    for first in (0, 1):
        exog = np.column_stack([xc, z + first])
        model = KernelReg(y, exog, var_type, reg_type="lc", bw=[0.5, 0.3], rng=0)
        fits = []
        for level in first + np.arange(3):
            data_predict = exog.copy()
            data_predict[:, 1] = level
            fits.append(model.fit(data_predict)[0])
        expected = np.mean((fits[1] - fits[0]) ** 2 + (fits[2] - fits[0]) ** 2)
        test = kernel_regression.TestRegCoefD(model, [1], nboot=9, rng=0)
        npt.assert_allclose(test.test_stat, expected, rtol=1e-10)
        stat.append(test.test_stat)
        sig.append(model.sig_test([1], nboot=9))
    npt.assert_allclose(stat[1], stat[0], rtol=1e-10)
    assert sig[1] == sig[0]


def test_kernelreg_lc_sig_test_statistic():
    # sig_test uses the marginal effects through the test statistic, the
    # mean of the squared marginal effects of the tested variables. They were
    # the same for all columns, so that a relevant and an irrelevant
    # variable had the same statistic.
    rng = np.random.default_rng(20261211)
    nobs = 100
    exog = rng.standard_normal((nobs, 2))
    endog = 2 * np.sin(exog[:, 0]) + 0.2 * rng.standard_normal(nobs)
    model = KernelReg(endog, exog, "cc", reg_type="lc", bw=[0.5, 0.5], rng=0)
    stat = [
        kernel_regression.TestRegCoefC(model, [j], nboot=2, rng=0).test_stat
        for j in range(2)
    ]
    assert stat[0] > 10 * stat[1]


def _significance(stat, dist):
    # the significance levels of sig_test from the bootstrap distribution
    sig = "Not Significant"
    for prob, level in ((0.9, "*"), (0.95, "**"), (0.99, "***")):
        if stat > _plotting_position_quantile(dist, prob):
            sig = level
    return sig


def test_kernelreg_sig_test_mixed_variables_raises():
    rng = np.random.default_rng(20261217)
    exog = np.column_stack([rng.standard_normal(30), rng.integers(0, 3, 30)])
    model = KernelReg(exog.sum(1), exog, "co", bw=[0.5, 0.3], rng=0)
    with pytest.raises(ValueError, match="Discrete variable in hypothesis"):
        model.sig_test([0, 1], nboot=2)


def _three_variable_model():
    rng = np.random.default_rng(20261212)
    exog = np.column_stack(
        [rng.standard_normal(30), rng.integers(0, 3, 30), rng.integers(0, 2, 30)]
    )
    return KernelReg(exog.sum(1), exog, "cou", bw=[0.5, 0.3, 0.3], rng=0)


def test_kernelreg_sig_test_several_discrete_deprecated():
    # TestRegCoefD sets all tested variables to the same level, which is not a
    # joint test of several discrete variables
    model = _three_variable_model()
    match = "Testing several discrete variables together is deprecated"
    with pytest.warns(FutureWarning, match=match) as record:
        model.sig_test([1, 2], nboot=2)
    assert record[0].filename == __file__


@pytest.mark.filterwarnings("error")
@pytest.mark.parametrize("var_pos", [[1], [2], np.array([1])])
def test_kernelreg_sig_test_one_discrete_does_not_warn(var_pos):
    _three_variable_model().sig_test(var_pos, nboot=2)


def _mfx_stat(endog, exog, reg_type, bw, cols):
    # sum over the tested variables of the mean squared marginal effect
    model = KernelReg(endog, exog, "cc", reg_type=reg_type, bw=bw, rng=0)
    return (model.fit()[1][:, cols] ** 2).mean(0).sum()


# The restricted fit sets the tested variable to its mean, so that its column
# of the local linear design is 0, the design is singular, and the estimates
# change after statsmodels 0.18 is released
@pytest.mark.filterwarnings("ignore:The local linear estimate:FutureWarning")
@pytest.mark.parametrize("reg_type", ["lc", "ll"])
def test_kernelreg_sig_test_continuous_bootstrap(reg_type):
    # TestRegCoefC computes the bootstrap distribution of the statistic from
    # the restricted mean, the fit with the tested variables at their means,
    # plus residuals that are recentered and resampled with replacement
    rng = np.random.default_rng(20261218)
    nobs, nboot = 30, 6
    exog = rng.standard_normal((nobs, 2))
    endog = np.sin(exog[:, 0]) + 0.1 * exog[:, 1] + 0.3 * rng.standard_normal(nobs)
    bw = [0.7, 0.8]
    model = KernelReg(endog, exog, "cc", reg_type=reg_type, bw=bw, rng=0)
    test = kernel_regression.TestRegCoefC(model, [1], nboot=nboot, rng=1234)
    npt.assert_allclose(test.test_stat, _mfx_stat(endog, exog, reg_type, bw, [1]))

    restricted = exog.copy()
    restricted[:, 1] = exog[:, 1].mean()
    mean = KernelReg(endog, restricted, "cc", reg_type=reg_type, bw=bw, rng=0).fit()[0]
    resid = endog - mean
    resid -= resid.mean()
    generator = np.random.default_rng(1234)
    dist = []
    for _ in range(nboot):
        index = generator.integers(0, nobs, size=(nobs, 1))[:, 0]
        dist.append(_mfx_stat(mean + resid[index], exog, reg_type, bw, [1]))
    npt.assert_allclose(test.t_dist, dist, rtol=1e-10)
    assert test.sig == _significance(test.test_stat, dist)


def test_kernelreg_sig_test_pivot():
    # The pivotal statistic divides the statistic by its standard deviation
    # over nested_res resamples of the observations with replacement, which
    # are the first draws of the generator.  sig_test uses the rng of the model.
    rng = np.random.default_rng(20261219)
    nobs, nres = 25, 5
    exog = rng.standard_normal((nobs, 2))
    endog = np.sin(exog[:, 0]) + 0.3 * rng.standard_normal(nobs)
    bw = [0.7, 0.8]
    model = KernelReg(endog, exog, "cc", reg_type="lc", bw=bw, rng=4321)
    test = kernel_regression.TestRegCoefC(
        model, [0, 1], nboot=3, nested_res=nres, pivot=True, rng=4321
    )
    generator = np.random.default_rng(4321)
    nested = []
    for _ in range(nres):
        index = generator.integers(0, nobs, size=(nobs, 1))[:, 0]
        nested.append(_mfx_stat(endog[index], exog[index], "lc", bw, [0, 1]))
    stat = _mfx_stat(endog, exog, "lc", bw, [0, 1])
    npt.assert_allclose(test.test_stat, stat / np.std(nested), rtol=1e-10)
    assert test.t_dist.shape == (3,)
    assert test.sig == _significance(test.test_stat, test.t_dist)
    sig = model.sig_test([0, 1], nboot=3, nested_res=nres, pivot=True)
    assert sig == test.sig


def _level_stat(endog, exog, bw, col, levels):
    # mean over the observations of the sum over the levels of the squared
    # differences between the fits at the level and at the first level
    model = KernelReg(endog, exog, "cu", reg_type="lc", bw=bw, rng=0)
    fits = []
    for level in levels:
        data_predict = exog.copy()
        data_predict[:, col] = level
        fits.append(model.fit(data_predict)[0])
    return sum((fit - fits[0]) ** 2 for fit in fits[1:]).mean()


@pytest.mark.parametrize("effect", [0.0, 1.0])
def test_kernelreg_sig_test_discrete_bootstrap(effect):
    # TestRegCoefD compares the fits at the levels of the tested variable with
    # the fit at its first level.  The bootstrap samples are the mean over the
    # levels plus the recentered residuals times a two-point wild bootstrap
    # weight, (1 - sqrt(5)) / 2 with probability (1 + sqrt(5)) / (2 sqrt(5))
    # and (1 + sqrt(5)) / 2 otherwise.
    rng = np.random.default_rng(20261220)
    nobs, nboot = 40, 9
    exog = np.column_stack([rng.standard_normal(nobs), rng.integers(0, 3, nobs)])
    endog = np.sin(exog[:, 0]) + effect * (exog[:, 1] == 1)
    endog += 0.3 * rng.standard_normal(nobs)
    bw = [0.6, 0.3]
    levels = [0.0, 1.0, 2.0]
    model = KernelReg(endog, exog, "cu", reg_type="lc", bw=bw, rng=0)
    test = kernel_regression.TestRegCoefD(model, [1], nboot=nboot, rng=5678)
    expected = _level_stat(endog, exog, bw, 1, levels)
    npt.assert_allclose(test.test_stat, expected, rtol=1e-10)

    mean = 0
    for level in levels:
        data_predict = exog.copy()
        data_predict[:, 1] = level
        mean += model.fit(data_predict)[0] / len(levels)
    resid = endog - mean
    resid -= resid.mean()
    generator = np.random.default_rng(5678)
    sqrt5 = np.sqrt(5)
    dist = []
    for _ in range(nboot):
        low = generator.uniform(0, 1, size=(nobs, 1))[:, 0] < (1 + sqrt5) / (2 * sqrt5)
        mult = np.where(low, (1 - sqrt5) / 2, (1 + sqrt5) / 2)
        dist.append(_level_stat(mean + mult * resid, exog, bw, 1, levels))
    expected_sig = _significance(test.test_stat, dist)
    assert test.sig == expected_sig
    assert (expected_sig == "Not Significant") == (effect == 0)


def _km_weights(endog, censor_val):
    # the jumps of the Kaplan-Meier estimate of the distribution of endog at
    # the sorted endog, zero at the observations censored at censor_val, in
    # the order of endog
    order = np.argsort(endog)
    uncensored = (endog[order] != censor_val).astype(float)
    at_risk = endog.shape[0] - np.arange(endog.shape[0])
    survival = np.cumprod(1 - uncensored / at_risk)
    weights = np.empty(endog.shape[0])
    weights[order] = -np.diff(survival, prepend=1.0)
    return weights


def _randomly_censored(nobs, effect, discrete, rng, prob=0.6):
    # y* = x0 + effect * x1 + e is censored at 0.8 with probability prob if it
    # is larger, so that the weights of the censored observations go to the
    # uncensored observations above 0.8.  With prob=1, the censored
    # observations are the largest, and the weights sum to less than one.
    second = rng.integers(0, 3, nobs) if discrete else rng.standard_normal(nobs)
    exog = np.column_stack([rng.standard_normal(nobs), second])
    y_star = exog[:, 0] + effect * exog[:, 1] + 0.3 * rng.standard_normal(nobs)
    censored = (y_star > 0.8) & (rng.random(nobs) < prob)
    return np.where(censored, 0.8, y_star), exog


def _censored_fit(endog, exog, weights, var_type, bw, data_predict):
    # the local linear fit with the product kernel times the censoring weights,
    # without the columns of exog that are constant
    cols = np.ptp(exog, axis=0) > 0
    fits = []
    for point in data_predict:
        kernel = weights * _product_weights(exog, point, var_type, bw)
        fits.append(_local_linear(endog, exog[:, cols], point[cols], kernel))
    return np.array([fit[0] for fit in fits]), np.array([fit[1] for fit in fits])


@pytest.mark.parametrize("cols, prob", [([1], 0.6), ([0, 1], 0.6), ([1], 1.0)])
def test_censored_reg_sig_test_continuous(cols, prob):
    # The statistic is the mean of the squared marginal effects of the
    # censored fit, the local linear fit with the censoring weights.  The
    # bootstrap samples are the censored fit with the tested variables at
    # their means plus its residuals, recentered with the censoring weights,
    # times the wild bootstrap weights of TestRegCoefD, and their statistic
    # uses the same weights.  The test used the fit of KernelReg, and
    # sig_test raised an AttributeError, the model had no rng attribute.
    nobs, nboot, bw = 30, 5, np.array([0.7, 0.9])
    rng = np.random.default_rng(20261231)
    y, exog = _randomly_censored(nobs, 0.5, False, rng, prob)
    model = nparam.KernelCensoredReg(y, exog, "cc", "ll", bw=bw, censor_val=0.8, rng=0)
    # the observations in the order of the model
    y, exog = model.endog, model.exog
    weights = _km_weights(y, 0.8)
    npt.assert_allclose(model.W_in[:, 0], weights, rtol=1e-12)
    positive = weights[weights > 0]
    assert positive.size < nobs
    if prob < 1:
        assert np.ptp(positive) > 0.2 / nobs
    else:
        npt.assert_allclose(positive, 1 / nobs, rtol=1e-12)

    def stat(endog, exog, weights):
        mfx = _censored_fit(endog, exog, weights, "cc", bw, exog)[1]
        return (mfx[:, cols] ** 2).mean(0).sum()

    test = kernel_regression.TestRegCoefC(model, cols, nboot=nboot, rng=1234)
    npt.assert_allclose(test.test_stat, stat(y, exog, weights), rtol=1e-8)

    restricted = exog.copy()
    restricted[:, cols] = exog[:, cols].mean(0)
    mean = _censored_fit(y, restricted, weights, "cc", bw, restricted)[0]
    resid = y - mean
    resid -= np.sum(weights * resid) / np.sum(weights)
    generator = np.random.default_rng(1234)
    sqrt5 = np.sqrt(5)
    dist = []
    for _ in range(nboot):
        low = generator.uniform(0, 1, size=(nobs, 1))[:, 0] < (1 + sqrt5) / (2 * sqrt5)
        mult = np.where(low, (1 - sqrt5) / 2, (1 + sqrt5) / 2)
        dist.append(stat(mean + mult * resid, exog, weights))
    npt.assert_allclose(test.t_dist, dist, rtol=1e-8)
    assert test.sig == _significance(test.test_stat, dist)
    assert model.sig_test(cols, nboot=nboot) == (
        kernel_regression.TestRegCoefC(model, cols, nboot=nboot, rng=0).sig
    )

    # the nested resamples of the pivotal statistic keep the weights of the
    # observations
    test = kernel_regression.TestRegCoefC(
        model, cols, nboot=2, nested_res=4, pivot=True, rng=4321
    )
    generator = np.random.default_rng(4321)
    nested = []
    for _ in range(4):
        index = generator.integers(0, nobs, size=(nobs, 1))[:, 0]
        nested.append(stat(y[index], exog[index], weights[index]))
    expected = stat(y, exog, weights) / np.std(nested)
    npt.assert_allclose(test.test_stat, expected, rtol=1e-8)


def test_censored_reg_sig_test_discrete():
    # The statistic compares the censored fits at the levels of the tested
    # variable.  With the largest values censored, the censored fit is the
    # local linear fit of KernelReg on the uncensored observations.  The
    # bootstrap samples are the mean of these fits plus its residuals,
    # recentered with the censoring weights, so over the uncensored
    # observations, times the wild bootstrap weights.  The statistic used the
    # fit of KernelReg on all observations and the mean the censored fit.
    # The bootstrap distribution t_dist was not stored.
    nobs, nboot, bw = 40, 9, [0.6, 0.3]
    rng = np.random.default_rng(20261232)
    y, exog = _randomly_censored(nobs, 0.5, True, rng, prob=1.0)
    kernels = {"ukertype": "aitchisonaitken", "okertype": "wangryzin"}
    model = nparam.KernelCensoredReg(
        y, exog, "cu", "ll", bw=bw, censor_val=0.8, rng=5678, **kernels
    )
    y, exog = model.endog, model.exog
    keep = y < 0.8
    assert 5 < (~keep).sum() < 15
    levels = [0.0, 1.0, 2.0]
    # the kernel of the tested variable counts the levels of the observations
    npt.assert_equal(np.unique(exog[keep, 1]), levels)

    def fits(endog):
        uncensored = KernelReg(
            endog[keep], exog[keep], "cu", reg_type="ll", bw=bw, rng=0, **kernels
        )
        out = []
        for level in levels:
            data_predict = exog.copy()
            data_predict[:, 1] = level
            out.append(uncensored.fit(data_predict)[0])
        return out

    def stat(endog):
        level_fits = fits(endog)
        return sum((fit - level_fits[0]) ** 2 for fit in level_fits[1:]).mean()

    test = kernel_regression.TestRegCoefD(model, [1], nboot=nboot, rng=5678)
    npt.assert_allclose(test.test_stat, stat(y), rtol=1e-8)

    mean = sum(fits(y)) / len(levels)
    resid = y - mean
    resid -= resid[keep].mean()
    generator = np.random.default_rng(5678)
    sqrt5 = np.sqrt(5)
    dist = []
    for _ in range(nboot):
        low = generator.uniform(0, 1, size=(nobs, 1))[:, 0] < (1 + sqrt5) / (2 * sqrt5)
        mult = np.where(low, (1 - sqrt5) / 2, (1 + sqrt5) / 2)
        dist.append(stat(mean + mult * resid))
    npt.assert_allclose(test.t_dist, dist, rtol=1e-8)
    assert test.sig == _significance(test.test_stat, dist)
    assert model.sig_test([1], nboot=nboot) == test.sig


@pytest.mark.parametrize("censor_val", [None, 5.0])
@pytest.mark.parametrize("discrete", [False, True])
def test_censored_reg_sig_test_without_censoring(censor_val, discrete):
    # Without censored observations the censoring weights are equal, and the
    # test is the test of KernelReg on the observations in the order of the
    # model
    rng = np.random.default_rng(20261233)
    y, exog = _randomly_censored(30, 0.5, discrete, rng)
    y = np.where(y == 0.8, 0.9, y)
    assert y.max() < 5
    var_type = "cu" if discrete else "cc"
    bw = [0.7, 0.3 if discrete else 0.9]
    kernels = {"ukertype": "aitchisonaitken", "okertype": "wangryzin"}
    model = nparam.KernelCensoredReg(
        y, exog, var_type, "ll", bw=bw, censor_val=censor_val, rng=99, **kernels
    )
    expected = KernelReg(
        model.endog, model.exog, var_type, reg_type="ll", bw=bw, rng=99, **kernels
    )
    if discrete:
        tests = [
            kernel_regression.TestRegCoefD(m, [1], nboot=5, rng=7)
            for m in (model, expected)
        ]
    else:
        tests = [
            kernel_regression.TestRegCoefC(
                m, [0, 1], nboot=5, nested_res=3, pivot=True, rng=7
            )
            for m in (model, expected)
        ]
        npt.assert_allclose(tests[0].t_dist, tests[1].t_dist, rtol=1e-10)
    npt.assert_allclose(tests[0].test_stat, tests[1].test_stat, rtol=1e-10)
    assert tests[0].sig == tests[1].sig
    assert model.sig_test([1], nboot=5) == expected.sig_test([1], nboot=5)


@pytest.mark.parametrize("discrete", [False, True])
def test_censored_reg_sig_test_size(discrete):
    # A small Monte Carlo under the null hypothesis: x1 does not affect y*,
    # which is censored at random.  With 9 bootstrap samples, the test at the
    # 10% level rejects with probability about 0.13 if the bootstrap
    # distribution is exact, the statistic is above a quantile between the
    # two largest of the 9 bootstrap statistics.  The test is somewhat
    # oversized with random censoring: 320 samples with these settings gave
    # 0.14 (continuous) and 0.18 (discrete).  15 or more rejections in 40
    # samples have probability below 0.005 at 0.18.
    rng = np.random.default_rng(20261234)
    var_type = "cu" if discrete else "cc"
    bw = [1.0, 0.3 if discrete else 1.0]
    rejections = 0
    for _ in range(40):
        y, exog = _randomly_censored(30, 0.0, discrete, rng)
        model = nparam.KernelCensoredReg(
            y, exog, var_type, "ll", bw=bw, censor_val=0.8, rng=rng
        )
        rejections += model.sig_test([1], nboot=9) != "Not Significant"
    assert 1 <= rejections <= 14


def test_kernelreg_lc_mfx_other_kernel():
    # the derivatives of the continuous kernels are only available for the
    # Gaussian and tricube kernels, the marginal effects are nan for others
    rng = np.random.default_rng(20261209)
    x = rng.standard_normal(30)
    y = np.sin(x) + 0.2 * rng.standard_normal(30)
    # the other kernels are deprecated for the continuous variables
    with pytest.warns(FutureWarning, match="is not a kernel for continuous"):
        model = KernelReg(
            y, x, "c", reg_type="lc", bw=[0.5], ckertype="gauss_convolution", rng=0
        )
    mean, mfx = model.fit()
    assert np.isfinite(mean).all()
    assert np.isnan(mfx).all()


@pytest.mark.parametrize("shape", [(30,), (30, 1)])
def test_endog_is_1d(shape):
    # GH 608: endog was stored as a column, so that every computation with
    # it had to keep or remove the second dimension
    rng = np.random.default_rng(608)
    exog = rng.standard_normal((30, 2))
    y = exog[:, 0] + 0.5 * rng.standard_normal(30)
    model = KernelReg(y.reshape(shape), exog, "cc", bw=[0.6, 0.8], rng=0)
    assert model.endog.shape == (30,)
    npt.assert_equal(model.endog, y)
    censored = nparam.KernelCensoredReg(
        np.maximum(y, 0.0).reshape(shape), exog, "cc", "ll", bw=[0.6, 0.8], rng=0
    )
    assert censored.endog.shape == (30,)
    assert censored.d.shape == (30,)
    mean, mfx = censored.fit()
    assert mean.shape == (30,)
    assert mfx.shape == (30, 2)


# Labelled inputs. exog is paired with endog by position, with a
# LabelMatchingWarning where matching its index to the index of endog changes
# the result, and matched with the option future.match_labels on.
LABEL_INDEX = pd.Index([f"r{i}" for i in range(30)])
LABEL_PERM = np.random.default_rng(1221).permutation(30)


def _kernel_label_fit(model, endog, exog):
    if model == "KernelReg":
        mod = KernelReg(endog, exog, "cc", bw=[0.6, 0.6])
    else:
        mod = kernel_regression.KernelCensoredReg(
            endog, exog, "cc", "ll", bw=[0.6, 0.6], censor_val=-0.5
        )
    return mod.fit()[0]


def _kernel_label_data():
    rng = np.random.default_rng(20261221)
    exog = rng.standard_normal((30, 2))
    endog = np.maximum(np.sin(exog[:, 0]) + 0.3 * exog[:, 1], -0.5)
    return endog, exog


@pytest.mark.parametrize("default", [False, True], ids=["labels", "default index"])
@pytest.mark.parametrize("model", ["KernelReg", "KernelCensoredReg"])
def test_labels_reordered(model, default):
    endog, exog = _kernel_label_data()
    index = None if default else LABEL_INDEX
    s_endog = pd.Series(endog, index=index)
    df_exog = pd.DataFrame(exog, index=index).iloc[LABEL_PERM]
    positional = _kernel_label_fit(model, endog, exog[LABEL_PERM])
    with pytest.warns(LabelMatchingWarning, match=f"{model} pairs") as rec:
        actual = _kernel_label_fit(model, s_endog, df_exog)
    found = [w for w in rec if issubclass(w.category, LabelMatchingWarning)]
    assert [w.filename for w in found] == [__file__]
    npt.assert_allclose(actual, positional, rtol=1e-12)
    expected = _kernel_label_fit(model, endog, exog)
    with option_context("future.match_labels", True):
        actual = _kernel_label_fit(model, s_endog, df_exog)
    npt.assert_allclose(actual, expected, rtol=1e-12)
    assert not np.allclose(positional, expected)


@pytest.mark.parametrize("model", ["KernelReg", "KernelCensoredReg"])
def test_labels_different(model):
    endog, exog = _kernel_label_data()
    s_endog = pd.Series(endog, index=LABEL_INDEX)
    df_exog = pd.DataFrame(exog, index=[f"s{i}" for i in range(30)])
    with pytest.warns(LabelMatchingWarning, match="different labels"):
        actual = _kernel_label_fit(model, s_endog, df_exog)
    npt.assert_allclose(actual, _kernel_label_fit(model, endog, exog), rtol=1e-12)
    with option_context("future.match_labels", True):
        with pytest.raises(ValueError, match="different labels"):
            _kernel_label_fit(model, s_endog, df_exog)


@pytest.mark.parametrize("option", [False, True])
@pytest.mark.parametrize("case", ["identical", "default index", "array"])
def test_labels_unchanged(case, option):
    endog, exog = _kernel_label_data()
    s_endog = pd.Series(endog, index=LABEL_INDEX)
    new = {
        "identical": pd.DataFrame(exog, index=LABEL_INDEX),
        "default index": pd.DataFrame(exog),
        "array": exog,
    }[case]
    with option_context("future.match_labels", option), warnings.catch_warnings():
        warnings.simplefilter("error", LabelMatchingWarning)
        actual = _kernel_label_fit("KernelReg", s_endog, new)
    expected = _kernel_label_fit("KernelReg", endog, exog)
    npt.assert_allclose(actual, expected, rtol=1e-12)


_NP_REG_CASES = {"cc": [0, 1], "cu": [0, 3], "ccou": [0, 1, 2, 3]}


@pytest.mark.parametrize(
    "key, reg_type",
    [("cc", "lc"), ("cc", "ll"), ("cu", "lc"), ("cu", "ll"), ("ccou", "lc")],
)
def test_kernelreg_bw_criteria_np(key, reg_type):
    # the criteria of npregbw at the bandwidths that it selects with
    # bwmethod="cv.ls" and "cv.aic", see results/generate_results_np.R.
    y, exog = _np_reference_data()
    for method in ("cv.ls", "cv.aic"):
        value, *bw = NP[f"reg {method} {reg_type} {key}"]
        model = KernelReg(
            y,
            exog[:, _NP_REG_CASES[key]],
            key,
            reg_type=reg_type,
            bw=bw,
            okertype="wangryzin_reg",
            ukertype="aitchison_aitken_reg",
            rng=0,
        )
        if method == "cv.ls":
            result = model.cv_loo(model.bw, model.est[reg_type])
        else:
            result = model.aic_hurvich(model.bw)
        npt.assert_allclose(result, value, rtol=1e-11)


def test_kernelreg_normal_reference_np():
    # npudensbw(bwmethod = "normal-reference") has the constant 1.059224,
    # (4 / 3)**0.2 rounded, in place of 1.06 and the standard deviation with
    # ddof=1
    y, exog = _np_reference_data()
    model = KernelReg(y, exog, "ccou", bw="normal_reference", rng=0)
    factor = 1.059224 / 1.06 * np.sqrt(30 / 29)
    npt.assert_allclose(factor * model.bw[:2], NP["normal-reference"], rtol=1e-10)
    npt.assert_equal(model.bw[2:], 0)


def test_kernelreg_ll_tricube_locfit():
    # locfit with kern = "tcub", also with the product of two tricube kernels
    y, exog = _np_reference_data()
    model = KernelReg(
        y, exog[:, 0], "c", reg_type="ll", bw=[1.5], ckertype="tricube", rng=0
    )
    mean, mfx = model.fit()
    npt.assert_allclose(mean, NONPARAMETRIC["tricube mean"], rtol=1e-9)
    npt.assert_allclose(mfx[:, 0], NONPARAMETRIC["tricube slope"], rtol=1e-9)
    model = KernelReg(
        y, exog[:, :2], "cc", reg_type="ll", bw=[1.5, 1.5], ckertype="tricube", rng=0
    )
    # rtol: locfit agrees with weighted least squares to about 1e-8 here
    npt.assert_allclose(model.fit()[0], NONPARAMETRIC["tricube mean cc"], rtol=1e-7)


class _SigTestDraws(np.random.RandomState):
    # the bootstrap draws of generate_results_np.R in place of random ones
    def __init__(self):
        super().__init__(0)
        self.count = 0

    def randint(self, low, high, size):
        self.count += 1
        i, b = np.arange(1, high + 1), self.count
        return ((i**2 + 3 * b * i + b) % high).reshape(size)

    def uniform(self, low, high, size):
        self.count += 1
        i = np.arange(1, size[0] + 1)
        return ((i * (7 * self.count + 3)) % 31 / 31).reshape(size)


@pytest.mark.parametrize("reg_type", ["lc", "ll"])
@pytest.mark.parametrize(
    "var_pos, key", [([0], "c"), ([0, 1], "c"), ([2], "o"), ([3], "u")]
)
def test_kernelreg_sig_test_np(reg_type, var_pos, key):
    # The statistic and its bootstrap distribution, with all fits from npreg
    # and the same draws.  The restricted fit leaves out the continuous
    # variables that are tested.  The P-values of npsigtest differ, since its
    # bootstrap samples use the unrestricted fit at the median of the variable
    # and residuals rescaled to the variance of the unrestricted residuals.
    y, exog = _np_reference_data()
    model = KernelReg(
        y, exog, "ccou", reg_type=reg_type, bw=[0.6, 0.5, 0.3, 0.4], rng=0
    )
    cls = kernel_regression.TestRegCoefC
    name = f"sig c {reg_type} {len(var_pos)}"
    if key != "c":
        cls = kernel_regression.TestRegCoefD
        name = f"sig {key} {reg_type}"
    stat, *dist = NP[name]
    test = cls(model, var_pos, nboot=len(dist), rng=_SigTestDraws())
    npt.assert_allclose(test.test_stat, stat, rtol=1e-10)
    npt.assert_allclose(test.t_dist, dist, rtol=1e-10)
    assert test.sig == _significance(stat, dist)
    if len(var_pos) == 2:
        # npsigtest(joint = TRUE) gives the mean over the tested variables
        joint = NP[f"sig In joint {reg_type}"][0]
        npt.assert_allclose(test.test_stat / 2, joint, rtol=1e-10)


def test_kernelreg_sig_test_pivot_np():
    # pivot=True divides the statistic by its bootstrap standard deviation
    # (Racine 1997), while npsigtest(pivot = TRUE) divides each gradient by its
    # asymptotic standard error.  All fits are from npreg.
    y, exog = _np_reference_data()
    model = KernelReg(y, exog[:, :2], "cc", reg_type="lc", bw=[0.6, 0.5], rng=0)
    stat, *dist = NP["sig pivot"]
    test = kernel_regression.TestRegCoefC(
        model, [0], nboot=len(dist), nested_res=3, pivot=True, rng=_SigTestDraws()
    )
    npt.assert_allclose(test.test_stat, stat, rtol=1e-10)
    npt.assert_allclose(test.t_dist, dist, rtol=1e-10)


@pytest.mark.parametrize(
    "key, cols, bw", [("cc", [0, 1], [0.8, 0.6]), ("cu", [0, 3], [0.8, 0.4])]
)
def test_censored_reg_r(key, cols, bw):
    # Local linear fit with lm() in R, with the kernel times the jumps of the
    # Kaplan-Meier estimate of survival::survfit as weights, and the
    # leave-one-out criterion, which keeps the weights of the full sample.
    # See results/generate_results_nonparametric.R.
    y, exog = _np_reference_data()
    i = np.arange(1, 31)
    y = np.where((y > 0.5) & (i % 2 == 1), 0.5, y)
    model = nparam.KernelCensoredReg(
        y, exog[:, cols], key, "ll", bw=bw, censor_val=0.5, rng=0
    )
    weights = NONPARAMETRIC["censored weights"]
    # atol: the weights of the censored observations are 0
    npt.assert_allclose(model.W_in[:, 0], weights, rtol=1e-12, atol=1e-15)
    mean, mfx = model.fit()
    expected = NONPARAMETRIC[f"censored fit {key}"].reshape(-1, 30)
    n_cont = key.count("c")
    npt.assert_allclose(mean, expected[0], rtol=1e-9)
    npt.assert_allclose(mfx[:, :n_cont], expected[1:].T, rtol=1e-9)
    cv = model.cv_loo(model.bw, model.est["ll"])
    npt.assert_allclose(cv, NONPARAMETRIC[f"censored cv {key}"][0], rtol=1e-9)
    # the statistic of the significance test, the mean squared slope of x1
    test = kernel_regression.TestRegCoefC(model, [0], nboot=1, rng=0)
    npt.assert_allclose(test.test_stat, np.mean(expected[1] ** 2), rtol=1e-9)
