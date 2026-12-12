from pathlib import Path

import numpy as np
import numpy.testing as npt
import pytest
from scipy import stats

import statsmodels.api as sm
from statsmodels.nonparametric import kernel_regression
from statsmodels.nonparametric.kernel_regression import KernelReg
from statsmodels.tools.testing import warns_or_none

nparam = sm.nonparametric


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

    def write2file(self, file_name, data):  # pragma: no cover
        """Write some data to a csv file.  Only use for debugging!"""
        import csv

        data_file = csv.writer(Path(file_name).open("w", encoding="utf-8"))
        data = np.column_stack(data)
        nobs = max(np.shape(data))
        K = min(np.shape(data))
        data = np.reshape(data, (nobs, K))
        for i in range(nobs):
            data_file.writerow(list(data[i, :]))


class TestKernelReg(KernelRegressionTestBase):
    def test_ordered_lc_cvls(self):
        with pytest.warns(FutureWarning, match="After 0.18"):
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
        with pytest.warns(FutureWarning, match="After 0.18"):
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
        with pytest.warns(FutureWarning, match="After 0.18"):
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
        with pytest.warns(FutureWarning, match="After 0.18"):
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
        with pytest.warns(FutureWarning, match="After 0.18"):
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
    @pytest.mark.xfail(
        reason="Test does not make much sense - always passes with very small bw."
    )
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
        Y = b0 + b1 * C1 * C2 + b3 * C3 + noise
        with pytest.warns(FutureWarning, match="After 0.18"):
            model = nparam.KernelReg(
                endog=[Y], exog=[C1, C2, C3], reg_type="ll", var_type="ccc", bw="cv_ls"
            )
        # Smoke test
        assert isinstance(model.bw, float)
        sm_mean, sm_mfx = model.fit()
        sm_R2 = model.r_squared()
        assert isinstance(sm_R2, float)
        # Theoretical marginal effects
        mfx1 = b1 * C2
        mfx2 = b1 * C1
        npt.assert_allclose(sm_mean, Y, rtol=2e-1)

        npt.assert_allclose(sm_mfx[:, 0], mfx1, rtol=2e-1)
        npt.assert_allclose(sm_mfx[0:10, 1], mfx2[0:10], rtol=2e-1)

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
        with pytest.warns(FutureWarning, match="After 0.18"):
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
        with pytest.warns(FutureWarning, match="After 0.18"):
            model = nparam.KernelCensoredReg(
                endog=[Y],
                exog=[C1, C2],
                reg_type="ll",
                var_type="cc",
                bw="cv_ls",
                censor_val=0,
            )
        sm_mean, sm_mfx = model.fit()
        npt.assert_allclose(sm_mfx[0, :], [1.2, -0.9], rtol=2e-1)

    @pytest.mark.slow
    def test_continuous_lc_aic(self):
        nobs = 200
        rs = np.random.RandomState(1234)
        C1 = rs.normal(size=(nobs,))
        C2 = rs.normal(2, 1, size=(nobs,))
        noise = rs.normal(size=(nobs,))
        Y = 0.3 + 1.2 * C1 - 0.9 * C2 + noise
        # self.write2file('RegData.csv', (Y, C1, C2))

        # CODE TO PRODUCE BANDWIDTH ESTIMATION IN R
        # library(np)
        # data <- read.csv('RegData.csv', header=FALSE)
        # bw <- npregbw(formula=data$V1 ~ data$V2 + data$V3,
        #                bwmethod='cv.aic', regtype='lc')
        with pytest.warns(FutureWarning, match="After 0.18"):
            model = nparam.KernelReg(
                endog=[Y], exog=[C1, C2], reg_type="lc", var_type="cc", bw="aic"
            )
        # R_bw = [0.4017893, 0.4943397]  # Bandwidth obtained in R
        bw_expected = [0.3987821, 0.50933458]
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
        with pytest.warns(FutureWarning, match="After 0.18"):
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
        with pytest.warns(FutureWarning, match="After 0.18"):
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
        # linear WLS fit with product tricube weights at this bandwidth
        # Bandwidth
        sm_bw = model.bw
        res_bw = [1.095908, 1.112216]
        # Conditional Mean
        sm_mean, sm_mfx = model.fit()
        sm_mean = sm_mean[0:5]
        sm_mfx = sm_mfx[0:5]
        res_mean = [31.237709, 37.283983, 43.742738, 40.854785, 36.581391]
        # R-Squared
        sm_R2 = model.r_squared()
        res_R2 = 0.949078

        npt.assert_allclose(sm_bw, res_bw, atol=1e-2)
        npt.assert_allclose(sm_mean, res_mean, atol=1e-2)
        npt.assert_allclose(sm_R2, res_R2, atol=1e-2)

    def test_censored_user_specified_kernel(self):
        with pytest.warns(FutureWarning, match="After 0.18"):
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
        res_bw = [1.095908, 1.112216]
        # Conditional Mean
        sm_mean, sm_mfx = model.fit()
        sm_mean = sm_mean[0:5]
        sm_mfx = sm_mfx[0:5]
        res_mean = [28.982763, 29.242381, 30.927732, 31.341278, 31.237709]
        # R-Squared
        sm_R2 = model.r_squared()
        res_R2 = 0.949078

        npt.assert_allclose(sm_bw, res_bw, atol=1e-2)
        npt.assert_allclose(sm_mean, res_mean, atol=1e-2)
        npt.assert_allclose(sm_R2, res_R2, atol=1e-2)

    def test_efficient_user_specificed_bw(self):

        bw_user = [0.23, 434697.22]
        with pytest.warns(FutureWarning, match="After 0.18"):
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
        with pytest.warns(FutureWarning, match="After 0.18"):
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


def test_invalid_bw():
    # GH4873
    x = np.arange(400)
    y = x**2
    with pytest.raises(ValueError):
        with pytest.warns(FutureWarning, match="After 0.18"):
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
        nparam.KernelReg(y, [x, x], "cc", bw=0.5, rng=12345)


@pytest.mark.parametrize("efficient", [False, True])
def test_2d_bw_raises(efficient):
    # GH4747 the bandwidth is limited to a 1-D array
    x = np.arange(50.0)
    y = x**2
    with pytest.raises(ValueError, match="ndim"):
        nparam.KernelReg(
            y,
            [x],
            "c",
            bw=np.full((2, 2), 0.5),
            defaults=nparam.EstimatorSettings(efficient=efficient),
            rng=12345,
        )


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
        endog=[Y], exog=[X], reg_type="lc", var_type="c", bw=[h], rng=0
    )
    # aic_hurvich internally builds a fresh KernelReg without forwarding
    # `rng`, which triggers the same singleton-RandomState deprecation
    # warning as passing bw="aic" (see test_continuous_lc_aic above).
    with pytest.warns(FutureWarning, match="After 0.18"):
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
@pytest.mark.filterwarnings("ignore::FutureWarning")
def test_kernelreg_invalid_bw_raises():
    # an unknown string method previously silently fell back to 'aic',
    # producing an absurd bandwidth (~9.7e6)
    y = np.linspace(-1.0, 1.0, 50)
    x = np.linspace(-2.0, 2.0, 50)[:, None]
    with pytest.raises(ValueError, match="bw must be one of"):
        KernelReg(y, x, "c", bw="bogus")
    # negative and nan bandwidths were accepted and produced a nan fit
    x2 = np.column_stack((x, x))
    for bad_bw in ([0.5, -0.5], [0.5, np.nan], [-0.5, np.nan]):
        with pytest.raises(ValueError, match="bw must be non-negative"):
            KernelReg(y, x2, "cc", bw=bad_bw)
    mean, mfx = KernelReg(y, x, "c", bw=[0.5], rng=12345).fit()
    assert np.isfinite(mean).all()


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


@pytest.mark.filterwarnings("ignore::FutureWarning")
def test_kernelreg_normal_reference_bw():
    # 'normal_reference' is the rule of thumb bandwidth of the continuous
    # variables, the same expression that supplies the starting values of
    # 'cv_ls' and 'aic'
    y = np.linspace(-1.0, 1.0, 200)
    x = np.linspace(-2.0, 2.0, 200)[:, None]
    model = KernelReg(y, x, "c", bw="normal_reference", rng=12345)
    expected = 1.06 * np.std(x, axis=0) * 200 ** (-1.0 / (4 + 1))
    npt.assert_allclose(model.bw, expected, rtol=1e-12)
    mean, mfx = model.fit()
    assert np.isfinite(mean).all()

    # the discrete variable is not scaled and its bandwidth stays a starting
    # value of the numerical selection methods, no bandwidth is returned in
    # its place
    x2 = np.column_stack((x[:, 0], np.arange(200) % 3))
    model2 = KernelReg(y, x2, "cu", bw="normal_reference", rng=12345)
    assert model2.bw.shape == (1,)
    npt.assert_allclose(
        model2.bw, 1.06 * np.std(x2[:, 0], axis=0) * 200 ** (-1.0 / (4 + 2)), rtol=1e-12
    )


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


@pytest.mark.filterwarnings("ignore:invalid value encountered in divide")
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


def test_kernelreg_lc_mfx_other_kernel():
    # the derivatives of the continuous kernels are only available for the
    # Gaussian and tricube kernels, the marginal effects are nan for others
    rng = np.random.default_rng(20261209)
    x = rng.standard_normal(30)
    y = np.sin(x) + 0.2 * rng.standard_normal(30)
    model = KernelReg(
        y, x, "c", reg_type="lc", bw=[0.5], ckertype="gauss_convolution", rng=0
    )
    mean, mfx = model.fit()
    assert np.isfinite(mean).all()
    assert np.isnan(mfx).all()
