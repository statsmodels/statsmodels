import numpy as np
import numpy.testing as npt
from numpy.testing import assert_allclose, assert_equal
import pandas as pd
import pytest
from scipy import stats

import statsmodels.api as sm
from statsmodels.nonparametric._kernel_base import gpke
from statsmodels.nonparametric.kernel_density import KDEMultivariate

nparam = sm.nonparametric


class KDETestBase:
    def setup_method(self):
        nobs = 60
        rs = np.random.RandomState(123456)
        self.o = rs.binomial(2, 0.7, size=(nobs, 1))
        self.o2 = rs.binomial(3, 0.7, size=(nobs, 1))
        self.c1 = rs.normal(size=(nobs, 1))
        self.c2 = rs.normal(10, 1, size=(nobs, 1))
        self.c3 = rs.normal(10, 2, size=(nobs, 1))
        self.noise = rs.normal(size=(nobs, 1))
        b0 = 0.3
        b1 = 1.2
        b2 = 3.7  # regression coefficients
        self.y = b0 + b1 * self.c1 + b2 * self.c2 + self.noise
        self.y2 = b0 + b1 * self.c1 + b2 * self.c2 + self.o + self.noise
        # Italy data from R's np package (the first 50 obs) R>> data (Italy)

        self.Italy_gdp = [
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

        self.Italy_year = [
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
        self.growth = [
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

        self.oecd = [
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

        self.weights = rs.random(nobs)
        self.weights_orig = self.weights.copy()


class TestKDEUnivariate(KDETestBase):

    def test_pdf_non_fft(self):

        kde = nparam.KDEUnivariate(self.noise)
        kde.fit(fft=False, bw="scott")

        grid = kde.support
        testx = [grid[10 * i] for i in range(6)]

        # Test against values from R 'ks' package
        kde_expected = [
            0.00016808277984236013,
            0.030759614592368954,
            0.14123404934759243,
            0.28807147408162409,
            0.25594519303876273,
            0.056593973915651047,
        ]

        kde_vals0 = kde.density[10 * np.arange(6)]
        kde_vals = kde.evaluate(testx)

        npt.assert_allclose(kde_vals, kde_expected, atol=1e-6)
        npt.assert_allclose(kde_vals0, kde_expected, atol=1e-6)

    def test_weighted_pdf_non_fft(self):

        kde = nparam.KDEUnivariate(self.noise)
        weights = self.weights_orig.copy()
        kde.fit(weights=weights, fft=False, bw="scott")
        npt.assert_allclose(weights, self.weights_orig)

        grid = kde.support
        testx = np.array([grid[10 * i] for i in range(6)])

        # Test against values from R 'ks' package
        kde_expected = [
            9.1998858033950757e-05,
            0.018761981151370496,
            0.14425925509365087,
            0.30307631742267443,
            0.2405445849994125,
            0.06433170684797665,
        ]

        kde_vals0 = kde.density[10 * np.arange(6)]
        kde_vals = kde.evaluate(testx)

        npt.assert_allclose(kde_vals, kde_expected, atol=1e-6)
        npt.assert_allclose(kde_vals0, kde_expected, atol=1e-6)

    def test_all_samples_same_location_bw(self):
        x = np.ones(100)
        kde = nparam.KDEUnivariate(x)
        with pytest.raises(RuntimeError, match="Selected KDE bandwidth is 0"):
            kde.fit()

    def test_int(self):
        rs = np.random.RandomState(3321839021)
        x = rs.randint(0, 100, size=1000)
        kde = nparam.KDEUnivariate(x)
        kde.fit()

        kde_double = nparam.KDEUnivariate(x.astype("double"))
        kde_double.fit()

        assert_allclose(kde.bw, kde_double.bw)


class TestKDEMultivariate(KDETestBase):
    @pytest.mark.slow
    def test_pdf_mixeddata_CV_LS(self):
        with pytest.warns(FutureWarning, match="After 0.18"):
            dens_u = nparam.KDEMultivariate(
                data=[self.c1, self.o, self.o2], var_type="coo", bw="cv_ls"
            )
        npt.assert_allclose(dens_u.bw, [0.70949395, 0.08765272, 0.09211527], atol=1e-6)

        # Matches R to 3 decimals; results seem more stable than with R.
        # Can be checked with following code:
        # import rpy2.robjects as robjects
        # from rpy2.robjects.packages import importr
        # NP = importr('np')
        # r = robjects.r
        # D = {"S1": robjects.FloatVector(c1), "S2":robjects.FloatVector(c2),
        #      "S3":robjects.FloatVector(c3), "S4":robjects.FactorVector(o),
        #      "S5":robjects.FactorVector(o2)}
        # df = robjects.DataFrame(D)
        # formula = r('~S1+ordered(S4)+ordered(S5)')
        # r_bw = NP.npudensbw(formula, data=df, bwmethod='cv.ls')

    @pytest.mark.slow
    def test_pdf_mixeddata_LS_vs_ML(self):
        with pytest.warns(FutureWarning, match="After 0.18"):
            dens_ls = nparam.KDEMultivariate(
                data=[self.c1, self.o, self.o2], var_type="coo", bw="cv_ls"
            )
        with pytest.warns(FutureWarning, match="After 0.18"):
            dens_ml = nparam.KDEMultivariate(
                data=[self.c1, self.o, self.o2], var_type="coo", bw="cv_ml"
            )
        npt.assert_allclose(dens_ls.bw, dens_ml.bw, atol=0, rtol=0.5)

    def test_pdf_mixeddata_CV_ML(self):
        # Test ML cross-validation
        with pytest.warns(FutureWarning, match="After 0.18"):
            dens_ml = nparam.KDEMultivariate(
                data=[self.c1, self.o, self.c2], var_type="coc", bw="cv_ml"
            )
        R_bw = [1.021563, 2.806409e-14, 0.5142077]
        npt.assert_allclose(dens_ml.bw, R_bw, atol=0.1, rtol=0.1)

    @pytest.mark.slow
    def test_pdf_continuous(self):
        # Test for only continuous data
        with pytest.warns(FutureWarning, match="After 0.18"):
            dens = nparam.KDEMultivariate(
                data=[self.growth, self.Italy_gdp], var_type="cc", bw="cv_ls"
            )
        # take the first data points from the training set
        sm_result = np.squeeze(dens.pdf()[0:5])
        R_result = [1.6202284, 0.7914245, 1.6084174, 2.4987204, 1.3705258]

        # CODE TO REPRODUCE THE RESULTS IN R
        # library(np)
        # data(oecdpanel)
        # data (Italy)
        # bw <-npudensbw(formula = ~oecdpanel$growth[1:50] + Italy$gdp[1:50],
        # bwmethod ='cv.ls')
        # fhat <- fitted(npudens(bws=bw))
        # fhat[1:5]
        npt.assert_allclose(sm_result, R_result, atol=1e-3)

    def test_pdf_ordered(self):
        # Test for only ordered data
        with pytest.warns(FutureWarning, match="After 0.18"):
            dens = nparam.KDEMultivariate(data=[self.oecd], var_type="o", bw="cv_ls")
        sm_result = np.squeeze(dens.pdf()[0:5])
        R_result = [0.7236395, 0.7236395, 0.2763605, 0.2763605, 0.7236395]
        # lower tol here. only 2nd decimal
        npt.assert_allclose(sm_result, R_result, atol=1e-1)

    @pytest.mark.slow
    def test_unordered_CV_LS(self):
        with pytest.warns(FutureWarning, match="After 0.18"):
            dens = nparam.KDEMultivariate(
                data=[self.growth, self.oecd], var_type="cu", bw="cv_ls"
            )
        R_result = [0.0052051, 0.05835941]
        npt.assert_allclose(dens.bw, R_result, atol=1e-2)

    def test_continuous_cdf(self):
        with pytest.warns(FutureWarning, match="After 0.18"):
            dens = nparam.KDEMultivariate(
                data=[self.Italy_gdp, self.growth], var_type="cc", bw="cv_ml"
            )
        sm_result = dens.cdf()[0:5]
        R_result = [0.192180770, 0.299505196, 0.557303666, 0.513387712, 0.210985350]
        npt.assert_allclose(sm_result, R_result, atol=1e-3)

    def test_mixeddata_cdf(self):
        with pytest.warns(FutureWarning, match="After 0.18"):
            dens = nparam.KDEMultivariate(
                data=[self.Italy_gdp, self.oecd], var_type="cu", bw="cv_ml"
            )
        sm_result = dens.cdf()[0:5]
        R_result = [0.54700010, 0.65907039, 0.89676865, 0.74132941, 0.25291361]
        npt.assert_allclose(sm_result, R_result, atol=1e-3)

    def test_pdf_mixeddata_fixed_bw(self):
        # Reference values from np 0.70.5 (R 4.6.2) at the same bandwidths, so
        # that no bandwidth selection is compared:
        #   tdat <- data.frame(c = growth, o = ordered(year), u = factor(oecd))
        #   bw <- npudensbw(dat = tdat, bws = c(0.01, 0.3, 0.2),
        #                   bandwidth.compute = FALSE, ckertype = "gaussian",
        #                   okertype = "wangvanryzin", ukertype = "aitchisonaitken")
        #   npudens(bws = bw, tdat = tdat, edat = edat)$dens
        # edat holds the first 5 observations and two new points.
        data = np.column_stack((self.growth, self.Italy_year, self.oecd))
        dens = nparam.KDEMultivariate(
            data=data, var_type="cou", bw=[0.01, 0.3, 0.2], rng=0
        )
        points = np.vstack((data[:5], [[0.02, 1952, 1], [0.05, 1953, 0]]))
        expected = [
            3.425000257655817,
            3.873393257835099,
            2.567236354047440,
            2.732820110594077,
            3.084111067374826,
            0.976838267035100,
            0.491361017166831,
        ]
        assert_allclose(dens.pdf(points), expected, rtol=1e-12)
        assert_allclose(dens.pdf()[:5], expected[:5], rtol=1e-12)

    def test_cdf_fixed_bw(self):
        # Reference values from np 0.70.5 (R 4.6.2) at the same bandwidths:
        #   tdat <- data.frame(g = growth, gdp = gdp)
        #   bw <- npudistbw(dat = tdat, bws = c(0.01, 1.0),
        #                   bandwidth.compute = FALSE, ckertype = "gaussian")
        #   npudist(bws = bw, tdat = tdat, edat = edat)$dist
        # np's normal cdf agrees with pnorm to about 3e-11 relative, which
        # limits rtol.
        data = np.column_stack((self.growth, self.Italy_gdp))
        dens = nparam.KDEMultivariate(data=data, var_type="cc", bw=[0.01, 1.0], rng=0)
        points = np.vstack((data[:5], [[0.02, 6.0], [0.05, 9.0]]))
        expected = [
            0.160248418154972,
            0.290206719816959,
            0.555727830603711,
            0.525525398018649,
            0.224086910120769,
            0.209567479741106,
            0.691438140991598,
        ]
        assert_allclose(dens.cdf(points), expected, rtol=1e-9)
        # the product kernel cdf of continuous variables is the mean of the
        # products of the normal cdfs
        z = (points[:, None, :] - data[None, :, :]) / np.array([0.01, 1.0])
        assert_allclose(
            dens.cdf(points), stats.norm.cdf(z).prod(axis=2).mean(axis=1), rtol=1e-12
        )

    @pytest.mark.joblib
    @pytest.mark.slow
    def test_continuous_cvls_efficient(self):
        nobs = 400
        rs = np.random.RandomState(12345)
        C1 = rs.normal(size=(nobs,))
        C2 = rs.normal(2, 1, size=(nobs,))
        Y = 0.3 + 1.2 * C1 - 0.9 * C2
        with pytest.warns(FutureWarning, match="After 0.18"):
            dens_efficient = nparam.KDEMultivariate(
                data=[Y, C1],
                var_type="cc",
                bw="cv_ls",
                defaults=nparam.EstimatorSettings(efficient=True, n_sub=100, n_jobs=2),
            )
        # dens = nparam.KDEMultivariate(data=[Y, C1], var_type='cc', bw='cv_ls',
        #                  defaults=nparam.EstimatorSettings(efficient=False))
        # bw = dens.bw
        bw = np.array([0.3404, 0.1666])
        npt.assert_allclose(bw, dens_efficient.bw, atol=0.1, rtol=0.2)

    @pytest.mark.joblib
    @pytest.mark.slow
    def test_continuous_cvml_efficient(self):
        nobs = 400
        rs = np.random.RandomState(12345)
        C1 = rs.normal(size=(nobs,))
        C2 = rs.normal(2, 1, size=(nobs,))
        Y = 0.3 + 1.2 * C1 - 0.9 * C2

        with pytest.warns(FutureWarning, match="After 0.18"):
            dens_efficient = nparam.KDEMultivariate(
                data=[Y, C1],
                var_type="cc",
                bw="cv_ml",
                defaults=nparam.EstimatorSettings(efficient=True, n_sub=100, n_jobs=2),
            )
        # dens = nparam.KDEMultivariate(data=[Y, C1], var_type='cc', bw='cv_ml',
        #                  defaults=nparam.EstimatorSettings(efficient=False))
        # bw = dens.bw
        bw = np.array([0.4471, 0.2861])
        npt.assert_allclose(bw, dens_efficient.bw, atol=0.1, rtol=0.2)

    @pytest.mark.joblib
    @pytest.mark.slow
    def test_efficient_notrandom(self):
        nobs = 400
        rs = np.random.RandomState(12345)
        C1 = rs.normal(size=(nobs,))
        C2 = rs.normal(2, 1, size=(nobs,))
        Y = 0.3 + 1.2 * C1 - 0.9 * C2

        with pytest.warns(FutureWarning, match="After 0.18"):
            dens_efficient = nparam.KDEMultivariate(
                data=[Y, C1],
                var_type="cc",
                bw="cv_ml",
                defaults=nparam.EstimatorSettings(
                    efficient=True, randomize=False, n_sub=100, n_jobs=2
                ),
            )
        with pytest.warns(FutureWarning, match="After 0.18"):
            dens = nparam.KDEMultivariate(data=[Y, C1], var_type="cc", bw="cv_ml")
        npt.assert_allclose(dens.bw, dens_efficient.bw, atol=0.1, rtol=0.2)

    def test_efficient_user_specified_bw(self):
        nobs = 400
        rs = np.random.RandomState(12345)
        C1 = rs.normal(size=(nobs,))
        C2 = rs.normal(2, 1, size=(nobs,))
        bw_user = [0.23, 434697.22]

        with pytest.warns(FutureWarning, match="After 0.18"):
            dens = nparam.KDEMultivariate(
                data=[C1, C2],
                var_type="cc",
                bw=bw_user,
                defaults=nparam.EstimatorSettings(
                    efficient=True, randomize=False, n_sub=100
                ),
            )
        npt.assert_equal(dens.bw, bw_user)

    @pytest.mark.parametrize("bw", ["normal_reference", "cv_ml"])
    @pytest.mark.parametrize("var_type", ["cc", "co"])
    def test_efficient_rescales_block_bandwidth(self, var_type, bw):
        # The efficient bandwidth is the one of the sub-samples, rescaled from
        # n_sub to nobs with the rate n ** (-1 / (4 + q)) of a continuous and
        # n ** (-2 / (4 + q)) of a discrete variable, q the number of
        # continuous variables.  The blocks of the tiled data are the same
        # sample, so all blocks have the same scale factor, and the dispersion
        # of a block and of the full data is the standard deviation.
        rng = np.random.default_rng(5547)
        n_sub = 40
        cols = [rng.permutation(np.linspace(-1.0, 1.0, n_sub))]
        if var_type == "cc":
            cols.append(rng.permutation(np.linspace(0.0, 3.0, n_sub)))
        else:
            cols.append(np.arange(n_sub) % 4)
        block = np.column_stack(cols)
        cont = block[:, 0] if var_type == "co" else block
        iqr = np.subtract(*np.percentile(cont, [75, 25], axis=0))
        assert np.all(np.std(cont, axis=0) < iqr / 1.349)
        data = np.tile(block, (5, 1))
        settings = nparam.EstimatorSettings(efficient=True, n_sub=n_sub, n_jobs=1)
        dens = KDEMultivariate(data, var_type, bw=bw, defaults=settings, rng=0)
        bw_block = KDEMultivariate(block, var_type, bw=bw, rng=0).bw
        q = var_type.count("c")
        rate = np.array([-1.0 if t == "c" else -2.0 for t in var_type]) / (4 + q)
        assert_allclose(dens.bw, bw_block * (data.shape[0] / n_sub) ** rate, rtol=1e-12)

    @pytest.mark.parametrize("return_median", [True, False])
    def test_efficient_aggregates_block_scale_factors(self, return_median):
        # The scale factor of a block is its bandwidth divided by
        # std * n_sub ** (-1 / 5), the efficient bandwidth is the median or
        # the mean of the scale factors times std * nobs ** (-1 / 5).  The
        # blocks have different shapes, so that their cv_ml scale factors
        # differ, and in each block and in the full data the standard
        # deviation is the smaller dispersion measure.
        rng = np.random.default_rng(612)
        grid = np.linspace(-1.0, 1.0, 30)
        blocks = [
            grid,
            np.r_[np.linspace(-1.0, -0.5, 15), np.linspace(0.5, 1.0, 15)],
            np.sign(grid) * np.sqrt(np.abs(grid)),
        ]
        blocks = [rng.permutation(b) for b in blocks]
        x = np.concatenate(blocks)
        for b in blocks + [x]:
            iqr = np.subtract(*np.percentile(b, [75, 25]))
            assert np.std(b) < 0.9 * iqr / 1.349
        settings = nparam.EstimatorSettings(
            efficient=True, n_sub=30, return_median=return_median, n_jobs=1
        )
        dens = KDEMultivariate(x, "c", bw="cv_ml", defaults=settings, rng=0)
        scales = [
            KDEMultivariate(b, "c", bw="cv_ml", rng=0).bw[0]
            / (np.std(b) * 30 ** (-1 / 5))
            for b in blocks
        ]
        assert np.ptp(scales) > 0.1
        agg = np.median if return_median else np.mean
        expected = agg(scales) * np.std(x) * 90 ** (-1 / 5)
        assert_allclose(dens.bw, expected, rtol=1e-12)

    def test_efficient_randomize_return_only_bw(self):
        # With return_only_bw the bandwidth is the median of the bandwidths
        # of the sub-samples.  With randomize the n_res sub-samples are the
        # first n_sub rows of the data after each of n_res shuffles with the
        # random generator.
        x = np.random.default_rng(3145).standard_normal((120, 1))
        settings = nparam.EstimatorSettings(
            efficient=True,
            randomize=True,
            n_res=7,
            n_sub=40,
            return_only_bw=True,
            n_jobs=1,
        )
        dens = KDEMultivariate(
            x, "c", defaults=settings, rng=np.random.default_rng(603)
        )
        gen = np.random.default_rng(603)
        data = x.copy()
        bw_sub = []
        for _ in range(7):
            gen.shuffle(data)
            bw_sub.append(1.06 * np.std(data[:40]) * 40 ** (-1 / 5))
        assert_allclose(dens.bw, np.median(bw_sub), rtol=1e-12)
        # the shuffles give different sub-samples
        assert np.ptp(bw_sub) > 0.01

    def test_efficient_return_only_bw_of_blocks(self):
        # Without randomize the sub-samples are consecutive blocks of n_sub
        # rows
        x = np.random.default_rng(608).standard_normal(150)
        settings = nparam.EstimatorSettings(
            efficient=True, n_sub=50, return_only_bw=True, n_jobs=1
        )
        dens = KDEMultivariate(x, "c", defaults=settings, rng=0)
        bw_blocks = 1.06 * x.reshape(3, 50).std(axis=1) * 50 ** (-1 / 5)
        assert_allclose(dens.bw, np.median(bw_blocks), rtol=1e-12)

    @pytest.mark.parametrize("efficient", [False, True])
    def test_scalar_user_specified_bw(self, efficient):
        # GH4747 a scalar user-specified bandwidth is promoted to 1-D, so
        # that it behaves the same as the equivalent length-one sequence.
        rs = np.random.RandomState(12345)
        c1 = rs.normal(size=(60,))

        dens_scalar = nparam.KDEMultivariate(
            data=[c1],
            var_type="c",
            bw=0.5,
            defaults=nparam.EstimatorSettings(efficient=efficient),
            rng=12345,
        )
        dens_seq = nparam.KDEMultivariate(
            data=[c1],
            var_type="c",
            bw=[0.5],
            defaults=nparam.EstimatorSettings(efficient=efficient),
            rng=12345,
        )

        npt.assert_equal(dens_scalar.bw, np.array([0.5]))
        npt.assert_allclose(dens_scalar.pdf(), dens_seq.pdf())

    @pytest.mark.parametrize("efficient", [False, True])
    def test_2d_user_specified_bw_raises(self, efficient):
        # GH4747 the bandwidth is limited to a 1-D array
        rs = np.random.RandomState(12345)
        c1 = rs.normal(size=(60,))
        with pytest.raises(ValueError, match="ndim"):
            nparam.KDEMultivariate(
                data=[c1],
                var_type="c",
                bw=np.full((2, 2), 0.5),
                defaults=nparam.EstimatorSettings(efficient=efficient),
                rng=12345,
            )


class TestKDEMultivariateConditional(KDETestBase):
    @pytest.mark.slow
    def test_mixeddata_CV_LS(self):
        with pytest.warns(FutureWarning, match="After 0.18"):
            dens_ls = nparam.KDEMultivariateConditional(
                endog=[self.Italy_gdp],
                exog=[self.Italy_year],
                dep_type="c",
                indep_type="o",
                bw="cv_ls",
            )
        # R result: [1.6448, 0.2317373]
        R_bw = [1.6448, 0.2317373]
        npt.assert_allclose(dens_ls.bw, R_bw, atol=1e-3)

    def test_continuous_CV_ML(self):
        with pytest.warns(FutureWarning, match="After 0.18"):
            dens_ml = nparam.KDEMultivariateConditional(
                endog=[self.Italy_gdp],
                exog=[self.growth],
                dep_type="c",
                indep_type="c",
                bw="cv_ml",
            )
        # Results from R
        npt.assert_allclose(dens_ml.bw, [0.5341164, 0.04510836], atol=1e-3)

    @pytest.mark.slow
    def test_unordered_CV_LS(self):
        with pytest.warns(FutureWarning, match="After 0.18"):
            nparam.KDEMultivariateConditional(
                endog=[self.oecd],
                exog=[self.growth],
                dep_type="u",
                indep_type="c",
                bw="cv_ls",
            )
        # TODO: assert missing

    def test_pdf_continuous(self):
        # Hardcode here the bw that will be calculated is we had used
        # ``bw='cv_ml'``.  That calculation is slow, and tested in other tests.
        bw_cv_ml = np.array([0.010043, 12095254.7])  # TODO: odd numbers (?!)
        with pytest.warns(FutureWarning, match="After 0.18"):
            dens = nparam.KDEMultivariateConditional(
                endog=[self.growth],
                exog=[self.Italy_gdp],
                dep_type="c",
                indep_type="c",
                bw=bw_cv_ml,
            )
        sm_result = np.squeeze(dens.pdf()[0:5])
        R_result = [11.97964, 12.73290, 13.23037, 13.46438, 12.22779]
        npt.assert_allclose(sm_result, R_result, atol=1e-3)

    @pytest.mark.slow
    def test_pdf_mixeddata(self):
        with pytest.warns(FutureWarning, match="After 0.18"):
            dens = nparam.KDEMultivariateConditional(
                endog=[self.Italy_gdp],
                exog=[self.Italy_year],
                dep_type="c",
                indep_type="o",
                bw="cv_ls",
            )
        sm_result = np.squeeze(dens.pdf()[0:5])
        expected = [0.08469226, 0.01737731, 0.05679909, 0.09744726, 0.15086674]

        # CODE TO REPRODUCE IN R
        # library(np)
        # data (Italy)
        # bw <- npcdensbw(formula =
        # Italy$gdp[1:50]~ordered(Italy$year[1:50]),bwmethod='cv.ls')
        # fhat <- fitted(npcdens(bws=bw))
        # fhat[1:5]
        npt.assert_allclose(sm_result, expected, atol=1e-3)

    def test_continuous_normal_ref(self):
        # test for normal reference rule of thumb with continuous data
        with pytest.warns(FutureWarning, match="After 0.18"):
            dens_nm = nparam.KDEMultivariateConditional(
                endog=[self.Italy_gdp],
                exog=[self.growth],
                dep_type="c",
                indep_type="c",
                bw="normal_reference",
            )
        sm_result = dens_nm.bw
        R_result = [1.283532, 0.01535401]
        # TODO: here we need a smaller tolerance.check!
        npt.assert_allclose(sm_result, R_result, atol=1e-1)

        # test default bandwidth method, should be normal_reference
        with pytest.warns(FutureWarning, match="After 0.18"):
            dens_nm2 = nparam.KDEMultivariateConditional(
                endog=[self.Italy_gdp],
                exog=[self.growth],
                dep_type="c",
                indep_type="c",
                bw=None,
            )

        assert_allclose(dens_nm2.bw, dens_nm.bw, rtol=1e-10)
        assert_equal(dens_nm2._bw_method, "normal_reference")
        # check repr works #3125
        repr(dens_nm2)

    def test_continuous_cdf(self):
        with pytest.warns(FutureWarning, match="After 0.18"):

            dens_nm = nparam.KDEMultivariateConditional(
                endog=[self.Italy_gdp],
                exog=[self.growth],
                dep_type="c",
                indep_type="c",
                bw="normal_reference",
            )
        sm_result = dens_nm.cdf()[0:5]
        R_result = [0.81304920, 0.95046942, 0.86878727, 0.71961748, 0.38685423]
        npt.assert_allclose(sm_result, R_result, atol=1e-3)

    def test_pdf_two_exog_fixed_bw(self):
        # GH 7074: several exog variables, one type character for each.
        # Reference values from np 0.70.5 (R 4.6.2) at the same bandwidths:
        #   bw <- npcdensbw(xdat = data.frame(g = growth, gdp = gdp),
        #                   ydat = data.frame(y = ordered(year)),
        #                   bws = c(0.3, 0.02, 1.5), bandwidth.compute = FALSE,
        #                   cxkertype = "gaussian", oykertype = "wangvanryzin")
        #   npcdens(bws = bw, txdat = ..., tydat = ..., exdat = ...,
        #           eydat = ...)$condens
        # The evaluation points are the first 5 observations and two new
        # points.
        exog = np.column_stack((self.growth, self.Italy_gdp))
        endog = np.asarray(self.Italy_year)
        bw = np.array([0.3, 0.02, 1.5])
        dens = nparam.KDEMultivariateConditional(
            endog=endog, exog=exog, dep_type="o", indep_type="cc", bw=bw, rng=0
        )
        endog_predict = np.r_[endog[:5], 1952, 1953]
        exog_predict = np.vstack((exog[:5], [[0.02, 6.0], [0.05, 9.0]]))
        expected = [
            0.298756023613236,
            0.354160029541875,
            0.340931261789625,
            0.375883627894978,
            0.420114525208497,
            0.330200408132098,
            0.201652544498839,
        ]
        pdf = dens.pdf(endog_predict, exog_predict)
        assert_allclose(pdf, expected, rtol=1e-12)
        # the conditional density is the joint density divided by the
        # marginal density of exog, at the same bandwidths
        joint = KDEMultivariate(np.column_stack((endog, exog)), "occ", bw=bw, rng=0)
        marginal = KDEMultivariate(exog, "cc", bw=bw[1:], rng=0)
        expected = joint.pdf(np.column_stack((endog_predict, exog_predict)))
        expected /= marginal.pdf(exog_predict)
        assert_allclose(pdf, expected, rtol=1e-12)

    def test_cdf_fixed_bw(self):
        # Reference values from np 0.70.5 (R 4.6.2) at the same bandwidths:
        #   bw <- npcdistbw(xdat = data.frame(o = ordered(year), g = growth),
        #                   ydat = data.frame(y = gdp), bws = c(1.2, 0.25, 0.015),
        #                   bandwidth.compute = FALSE, cxkertype = "gaussian",
        #                   cykertype = "gaussian", oxkertype = "wangvanryzin")
        #   npcdist(bws = bw, txdat = ..., tydat = ..., exdat = ...,
        #           eydat = ...)$condist
        # np's normal cdf agrees with pnorm to about 3e-11 relative, which
        # limits rtol.
        exog = np.column_stack((self.Italy_year, self.growth))
        dens = nparam.KDEMultivariateConditional(
            endog=self.Italy_gdp,
            exog=exog,
            dep_type="c",
            indep_type="oc",
            bw=[1.2, 0.25, 0.015],
            rng=0,
        )
        endog_predict = np.r_[self.Italy_gdp[:5], 6.0, 9.0]
        exog_predict = np.vstack((exog[:5], [[1952, 0.02], [1953, 0.05]]))
        expected = [
            0.828824240795444,
            0.954835355927224,
            0.904496282174666,
            0.763659642630675,
            0.411569023031103,
            0.505833968370701,
            0.720588291251830,
        ]
        cdf = dens.cdf(endog_predict, exog_predict)
        assert_allclose(cdf, expected, rtol=1e-9)
        assert_allclose(dens.cdf()[:5], expected[:5], rtol=1e-9)

    @pytest.mark.slow
    def test_mixeddata_cdf(self):
        with pytest.warns(FutureWarning, match="After 0.18"):
            dens = nparam.KDEMultivariateConditional(
                endog=[self.Italy_gdp],
                exog=[self.Italy_year],
                dep_type="c",
                indep_type="o",
                bw="cv_ls",
            )
        sm_result = dens.cdf()[0:5]
        expected = [0.8118257, 0.9724863, 0.8843773, 0.7720359, 0.4361867]
        npt.assert_allclose(sm_result, expected, atol=1e-3)

    @pytest.mark.joblib
    @pytest.mark.slow
    def test_continuous_cvml_efficient(self):
        nobs = 500
        rs = np.random.RandomState(12345)
        ovals = rs.binomial(2, 0.5, size=(nobs,))
        C1 = rs.normal(size=(nobs,))
        noise = rs.normal(size=(nobs,))
        b0 = 3
        b1 = 1.2
        b2 = 3.7  # regression coefficients
        Y = b0 + b1 * C1 + b2 * ovals + noise

        dens_efficient = nparam.KDEMultivariateConditional(
            endog=[Y],
            exog=[C1],
            dep_type="c",
            indep_type="c",
            bw="cv_ml",
            defaults=nparam.EstimatorSettings(efficient=True, n_sub=50, n_jobs=2),
            rng=12345,
        )

        # dens = nparam.KDEMultivariateConditional(endog=[Y], exog=[C1],
        #                   dep_type='c', indep_type='c', bw='cv_ml')
        # bw = dens.bw
        bw_expected = np.array([0.73387, 0.43715])
        npt.assert_allclose(dens_efficient.bw, bw_expected, atol=0, rtol=1e-3)

    @pytest.mark.parametrize("bw", ["normal_reference", "cv_ml"])
    def test_efficient_rescales_block_bandwidth(self, bw):
        # As for KDEMultivariate: all blocks of the tiled data are the same
        # sample, so the efficient bandwidth is the bandwidth of a block
        # rescaled from n_sub to nobs, with the rate n ** (-1 / (4 + q)) of
        # the continuous and n ** (-2 / (4 + q)) of the ordered variable, q = 2
        # the number of continuous variables
        rng = np.random.default_rng(3933)
        n_sub = 40
        endog = rng.permutation(np.linspace(0.0, 2.0, n_sub))
        exog = np.column_stack(
            (rng.permutation(np.linspace(-1.0, 1.0, n_sub)), np.arange(n_sub) % 4)
        )
        settings = nparam.EstimatorSettings(efficient=True, n_sub=n_sub, n_jobs=1)
        dens = nparam.KDEMultivariateConditional(
            endog=np.tile(endog, 5),
            exog=np.tile(exog, (5, 1)),
            dep_type="c",
            indep_type="co",
            bw=bw,
            defaults=settings,
            rng=0,
        )
        dens_block = nparam.KDEMultivariateConditional(
            endog=endog, exog=exog, dep_type="c", indep_type="co", bw=bw, rng=0
        )
        expected = dens_block.bw * 5.0 ** (np.array([-1.0, -1.0, -2.0]) / 6)
        assert_allclose(dens.bw, expected, rtol=1e-12)

    def test_efficient_user_specified_bw(self):
        nobs = 400
        rs = np.random.RandomState(12345)
        C1 = rs.normal(size=(nobs,))
        C2 = rs.normal(2, 1, size=(nobs,))
        bw_user = [0.23, 434697.22]
        with pytest.warns(FutureWarning, match="After 0.18"):
            dens = nparam.KDEMultivariate(
                data=[C1, C2],
                var_type="cc",
                bw=bw_user,
                defaults=nparam.EstimatorSettings(
                    efficient=True, randomize=False, n_sub=100
                ),
            )
        npt.assert_equal(dens.bw, bw_user)


@pytest.mark.parametrize(
    "dep_type, indep_type", [("c", "co"), ("c", "cu"), ("o", "c"), ("cu", "cou")]
)
def test_conditional_cdf_formula(dep_type, indep_type):
    # GH 6076: cdf is sum(G * W) / sum(W) with the product kernel cdf G of
    # endog and the product kernel W of exog
    rng = np.random.default_rng(6076)
    nobs = 50

    def draw(var_type):
        # a separate column for every variable
        draws = {
            "c": lambda: rng.normal(size=nobs),
            "o": lambda: rng.integers(0, 4, nobs),
            "u": lambda: rng.integers(0, 3, nobs),
        }
        return np.column_stack([draws[t]() for t in var_type])

    endog = draw(dep_type)
    exog = draw(indep_type)
    bw = np.full(len(dep_type) + len(indep_type), 0.4)
    dens = nparam.KDEMultivariateConditional(
        endog=endog,
        exog=exog,
        dep_type=dep_type,
        indep_type=indep_type,
        bw=bw,
        rng=0,
    )
    k_dep = len(dep_type)
    expected = np.empty(nobs)
    for i in range(nobs):
        G = gpke(
            bw[:k_dep],
            data=endog,
            data_predict=endog[i],
            var_type=dep_type,
            ckertype="gaussian_cdf",
            ukertype="aitchisonaitken_cdf",
            okertype="wangryzin_cdf",
            tosum=False,
        )
        W = gpke(
            bw[k_dep:],
            data=exog,
            data_predict=exog[i],
            var_type=indep_type,
            tosum=False,
        )
        mu_x = gpke(bw[k_dep:], data=exog, data_predict=exog[i], var_type=indep_type)
        expected[i] = (G * W).sum() / mu_x
    assert_allclose(dens.cdf(), expected, rtol=1e-12)


def test_normal_reference_bw_of_unordered_variable_in_range():
    # GH 3790: the normal reference rule of thumb is defined for continuous
    # variables, so applying it to an unordered variable makes the bandwidth
    # scale with the arbitrary numeric codes.  The bandwidth of an unordered
    # variable is the smoothing probability of the Aitchison-Aitken kernel
    # (see kernels.aitchison_aitken), for which the estimate is a probability
    # density only if 0 <= bw <= (levels - 1) / levels.  Larger values put
    # less weight on the observed levels than on the unobserved ones, which
    # made the density negative for codes on a large scale.
    codes = 1000 * np.array([0, 0, 0, 0, 1])
    dens = nparam.KDEMultivariate(data=codes, var_type="u", rng=0)
    # two levels, so the largest valid bandwidth is 1 / 2
    npt.assert_allclose(dens.bw, [0.5])
    pdf = dens.pdf([0, 1000])
    assert np.all(np.isfinite(pdf))
    assert np.all(pdf >= 0)
    # the bandwidth is at its bound, so the kernel is the uniform one
    npt.assert_allclose(pdf, [0.5, 0.5])
    npt.assert_allclose(pdf.sum(), 1.0)

    # codes that give a bandwidth inside the valid range are unchanged
    dens_small = nparam.KDEMultivariate(data=[0, 0, 0, 0, 1], var_type="u", rng=0)
    npt.assert_allclose(dens_small.bw, [0.30730658])
    npt.assert_allclose(dens_small.pdf([0, 1]), [0.61561605, 0.38438395], rtol=1e-6)


def test_normal_reference_bw_of_unordered_variable_mixed_data():
    # The bound is applied to the unordered variables only, the continuous
    # bandwidth is still the normal reference rule of thumb.
    codes = 1000 * np.array([0, 0, 0, 0, 1])
    cont = np.array([0.1, 0.2, 0.3, 0.4, 0.5])
    dens = nparam.KDEMultivariate(
        data=np.column_stack((codes, cont)), var_type="uc", rng=0
    )
    npt.assert_allclose(dens.bw[0], 0.5)
    npt.assert_allclose(dens.bw[1], 1.06 * np.std(cont) * 5 ** (-1.0 / (4 + 2)))
    pdf = dens.pdf([[0, 0.1], [1000, 0.5]])
    assert np.all(np.isfinite(pdf))
    assert np.all(pdf > 0)


def test_normal_reference_bw_of_unordered_dependent_variable():
    # KDEMultivariateConditional selects its bandwidths with the same rule
    codes = 1000 * np.array([0, 0, 0, 0, 1])
    cont = np.array([0.1, 0.2, 0.3, 0.4, 0.5])
    dens = nparam.KDEMultivariateConditional(
        endog=codes,
        exog=cont,
        dep_type="u",
        indep_type="c",
        bw="normal_reference",
        rng=0,
    )
    npt.assert_allclose(dens.bw[0], 0.5)
    pdf = dens.pdf(endog_predict=[0, 1000], exog_predict=[0.1, 0.5])
    assert np.all(np.isfinite(pdf))
    assert np.all(pdf > 0)


@pytest.mark.parametrize("scale", [1, 100])
def test_normal_reference_bw_of_ordered_variable_below_one(scale):
    # The Wang-Ryzin kernel contains the factor 1 - bw, so that the density
    # is identically zero at bw = 1.  The rule of thumb 1.06 * std * nobs ** -0.2
    # is 1.3 for these codes and larger for the scaled codes, so the bandwidth
    # has to be bounded strictly below 1.
    codes = np.repeat(np.arange(11), 10) * scale
    dens = KDEMultivariate(data=codes, var_type="o", rng=0)
    assert 0 < dens.bw[0] < 1
    pdf = dens.pdf(np.unique(codes))
    assert np.all(np.isfinite(pdf))
    assert np.all(pdf > 0)


@pytest.mark.parametrize("bw", ["cv_ml", "cv_ls"])
@pytest.mark.parametrize(
    "levels, r_bw", [(3, 0.66000057), (4, 0.74250011), (5, 0.79200058), (6, 0.8250008)]
)
def test_cv_bw_of_unordered_variable_at_bound(levels, r_bw, bw):
    # The leave-one-out likelihood of balanced data increases with the
    # bandwidth up to the fully smoothed, uniform kernel, which is the bound
    # (levels - 1) / levels.  The cross-validation returned the invalid
    # bandwidth 1 because the search was not bounded.
    # Reference value of the cv_ml bandwidth, np 0.70.5 with R 4.6.1,
    # np backs off by 1% from its bound:
    #   library(np)
    #   x <- factor(rep(0:(levels - 1), each = 20))
    #   npudensbw(dat = data.frame(x = x), bwmethod = "cv.ml",
    #             ukertype = "aitchisonaitken")$bw
    x = np.repeat(np.arange(levels), 20)
    bound = (levels - 1) / levels
    dens = KDEMultivariate(data=x, var_type="u", bw=bw, rng=0)
    assert 0.99 * bound < dens.bw[0] <= bound
    if bw == "cv_ml":
        assert_allclose(dens.bw, r_bw, rtol=0.02)

    # A different set of numeric category labels must not change the
    # optimizer's starting point or the selected estimate (GH 3790).
    labels = np.arange(levels)[::-1] ** 2 * 1000 - 7
    relabeled = KDEMultivariate(data=labels[x], var_type="u", bw=bw, rng=0)
    assert_allclose(relabeled.bw, dens.bw, rtol=1e-14)
    assert_allclose(relabeled.pdf(labels), dens.pdf(np.arange(levels)), rtol=1e-14)


def test_cv_initial_bandwidth_preserves_ordered_distances():
    continuous = np.linspace(-2, 2, 30)
    ordered = np.tile([0, 1, 2], 10)
    unordered = np.tile([0, 1], 15)
    data = np.column_stack((continuous, ordered, unordered))
    density = KDEMultivariate(data, "cou", bw=[1.0, 0.5, 0.25], rng=0)
    initial = density._cv_initial_bw()
    reference = 1.06 * data.std(axis=0) * len(data) ** (-1 / 7)
    expected = density._set_bw_bounds(reference)
    assert_allclose(initial[:2], expected[:2], rtol=1e-14)
    # the middle of the range [0, 1 / 2] of an unordered variable with two
    # levels
    assert_allclose(initial[2], 0.25, rtol=1e-15)
    # Only unordered codes are arbitrary; changing them must not alter
    # the starting point of the optimization.
    data[:, 2] *= 1000
    relabeled = KDEMultivariate(data, "cou", bw=[1.0, 0.5, 0.25], rng=0)
    assert_allclose(relabeled._cv_initial_bw(), initial, rtol=1e-14)


@pytest.mark.parametrize("bw", ["cv_ml", "cv_ls"])
def test_cv_bw_invariant_to_unordered_labels(bw):
    # GH 3790: the cross-validation started at the normal reference bandwidth
    # of the numeric codes of an unordered variable, so that relabeling its
    # levels changed the selected bandwidths
    rng = np.random.default_rng(10740)
    x = rng.integers(0, 4, 60)
    cont = rng.standard_normal(60) + x
    res = []
    for labels in ([0, 1, 2, 3], [-7, 993, 8993, 24993]):
        data = np.column_stack((cont, np.asarray(labels)[x]))
        res.append(KDEMultivariate(data, "cu", bw=bw, rng=0).bw)
    assert_allclose(res[1], res[0], rtol=1e-14)


def test_cv_ml_bw_of_ordered_variable_matches_r():
    # The search started at the rule of thumb 1.31, outside of the kernel's
    # range, and ended in the bandwidth 1, where the density is zero and the
    # leave-one-out likelihood is infinite.
    # Reference value, np 0.70.5 with R 4.6.1:
    #   library(np)
    #   x <- ordered(rep(0:10, each = 10), levels = 0:10)
    #   npudensbw(dat = data.frame(x = x), bwmethod = "cv.ml",
    #             okertype = "wangvanryzin")$bw
    x = np.repeat(np.arange(11), 10)
    dens = KDEMultivariate(data=x, var_type="o", bw="cv_ml", rng=0)
    assert_allclose(dens.bw, 0.038873737, atol=1e-3)
    assert np.isfinite(dens.loo_likelihood(dens.bw, np.log))


def test_cv_ml_bw_is_constrained_optimum():
    # With the unordered bandwidth at its bound (2 / 3), the best continuous
    # bandwidth is not the one of the unconstrained search clipped to the
    # bound: the leave-one-out log likelihood is 0.86 lower at that bandwidth.
    rng = np.random.default_rng(26)
    data = np.column_stack((rng.integers(0, 3, 40), rng.standard_normal(40)))
    dens = KDEMultivariate(data=data, var_type="uc", bw="cv_ml", rng=0)
    assert dens.bw[0] <= 2 / 3
    grid = [
        dens.loo_likelihood(np.array([u, c]), np.log)
        for u in np.linspace(0.05, 2 / 3, 14)
        for c in np.linspace(0.05, 1.0, 20)
    ]
    assert dens.loo_likelihood(dens.bw, np.log) < min(grid) + 1e-3


@pytest.mark.parametrize("var_type, upper", [("u", 0.75), ("o", 1.0)])
def test_efficient_normal_reference_bw_of_discrete_variable_in_range(var_type, upper):
    # The codes are on a large scale, so the bandwidths of the sub samples,
    # which the efficient estimation scales up to the full sample, are far
    # outside of the range of the kernel if they are not bounded.
    rng = np.random.default_rng(3790)
    data = np.column_stack((rng.standard_normal(300), 1000 * rng.integers(0, 4, 300)))
    dens = KDEMultivariate(
        data=data,
        var_type="c" + var_type,
        defaults=nparam.EstimatorSettings(efficient=True, n_sub=50, n_jobs=1),
        rng=0,
    )
    assert 0 < dens.bw[1] <= upper
    if var_type == "o":
        assert dens.bw[1] < 1
    assert np.all(np.isfinite(dens.pdf(data[:5])))


@pytest.mark.parametrize("bw", ["cv_ml", "cv_ls"])
def test_efficient_cv_bw_of_unordered_variable_scales_bound(bw):
    # The balanced sub samples of 60 observations have the bandwidth 3 / 4,
    # the bound of 4 levels, and the full sample of 300 observations has the
    # bandwidth 3 / 4 * (60 / 300) ** (2 / 4)
    dens = KDEMultivariate(
        data=np.tile(np.arange(4), 75),
        var_type="u",
        bw=bw,
        defaults=nparam.EstimatorSettings(efficient=True, n_sub=60, n_jobs=1),
        rng=0,
    )
    assert_allclose(dens.bw, 0.75 * (60 / 300) ** 0.5, rtol=1e-2)


@pytest.mark.parametrize("bw", ["cv_ml", "cv_ls"])
def test_cv_bw_of_unordered_dependent_variable_in_range(bw):
    # KDEMultivariateConditional: the dependent variable is independent of
    # the continuous one, so the best bandwidth of the unordered variable is
    # the largest valid one.
    rng = np.random.default_rng(3790)
    endog = 1000 * np.repeat(np.arange(3), 20)
    exog = rng.standard_normal(60)
    dens = nparam.KDEMultivariateConditional(
        endog=endog, exog=exog, dep_type="u", indep_type="c", bw=bw, rng=0
    )
    assert 0 < dens.bw[0] <= 2 / 3


@pytest.mark.filterwarnings("ignore:divide by zero encountered in divide")
@pytest.mark.parametrize("bw", ["normal_reference", "cv_ml", "cv_ls"])
def test_bw_of_single_level_unordered_variable(bw):
    # The upper bound (levels - 1) / levels is 0 for one level, there the
    # bandwidth is bounded by 1 only
    rng = np.random.default_rng(3790)
    data = np.column_stack((np.zeros(30), rng.standard_normal(30)))
    dens = KDEMultivariate(data=data, var_type="uc", bw=bw, rng=0)
    assert np.all(np.isfinite(dens.bw))
    assert 0 <= dens.bw[0] <= 1


def test_conditional_imse_matches_hand_computed_cv():
    # KDEMultivariateConditional.imse implements the leave-one-out CV(h)
    # objective documented in its docstring; recompute it from scratch with
    # plain nested loops (rather than the vectorized kron-based
    # implementation used internally) for a tiny dataset, using the same
    # elementary kernel definitions
    # (statsmodels.nonparametric.kernels.gaussian and .gaussian_convolution).
    rng = np.random.default_rng(20250202)
    nobs = 6
    X = rng.normal(size=nobs)
    Y = 0.5 * X + rng.normal(scale=0.3, size=nobs)

    bw = np.array([0.7, 0.9])  # [h_y, h_x]
    dens = nparam.KDEMultivariateConditional(
        endog=[Y], exog=[X], dep_type="c", indep_type="c", bw=bw, rng=0
    )
    cv = dens.imse(dens.bw)

    def gaussian_k(h, a, b):
        # matches statsmodels.nonparametric.kernels.gaussian(h, Xi, x)
        return 1.0 / np.sqrt(2 * np.pi) * np.exp(-((a - b) ** 2) / (2 * h**2))

    def gaussian_conv_k(h, a, b):
        # matches kernels.gaussian_convolution(h, Xi, x)
        return 1.0 / np.sqrt(4 * np.pi) * np.exp(-((a - b) ** 2) / (4 * h**2))

    # gpke additionally divides by the product of bandwidths over the
    # continuous dimensions used in a given call (see
    # _kernel_base.gpke: ``dens = Kval.prod(axis=1)/np.prod(bw[iscontinuous])``)
    hy, hx = bw
    n = nobs
    CV = 0.0
    for ll in range(n):
        others = [i for i in range(n) if i != ll]
        Gl = 0.0
        for i in others:
            for j in others:
                Gl += (
                    (gaussian_k(hx, X[i], X[ll]) / hx)
                    * (gaussian_k(hx, X[j], X[ll]) / hx)
                    * (gaussian_conv_k(hy, Y[i], Y[j]) / hy)
                )
        Gl /= n**2

        mu_l = sum((gaussian_k(hx, X[i], X[ll]) / hx) for i in others) / n
        f_l = (
            sum(
                (gaussian_k(hy, Y[i], Y[ll]) / hy) * (gaussian_k(hx, X[i], X[ll]) / hx)
                for i in others
            )
            / n
        )
        CV += (Gl / mu_l**2) - 2 * (f_l / mu_l)
    CV /= n

    npt.assert_allclose(cv, CV, rtol=1e-8)


def _elementary_kernel(var_type, h, a, b, levels, convolution=False):
    # Kernel of a single variable at the scalar values a and b, written out
    # from the definitions in statsmodels.nonparametric.kernels. `levels` are
    # the full training support for unordered variables and the observed
    # leave-one-out support for ordered variables.
    if var_type == "c":
        scale = 4 if convolution else 2
        return np.exp(-((a - b) ** 2) / (scale * h**2)) / np.sqrt(scale * np.pi)

    def kernel(a, b):
        if var_type == "o":
            return 1 - h if a == b else 0.5 * (1 - h) * h ** abs(a - b)
        if len(levels) == 1:
            return float(a == b)
        return 1 - h if a == b else h / (len(levels) - 1)

    if convolution:
        return sum(kernel(a, x) * kernel(b, x) for x in levels)
    return kernel(a, b)


@pytest.mark.parametrize(
    "dep_type, indep_type", [("c", "cc"), ("c", "cu"), ("o", "co"), ("cu", "cou")]
)
def test_conditional_imse_brute_force(dep_type, indep_type):
    # GH 6076: imse evaluates the kernel of the exog once for each
    # leave-one-out sample and expands it to all pairs (i, j); compare with
    # explicit loops over the pairs for several and for discrete exog
    rng = np.random.default_rng(10626)
    nobs = 7
    k_dep = len(dep_type)
    var_type = dep_type + indep_type

    def draw(var_type):
        draws = {
            "c": lambda: rng.normal(size=nobs),
            "o": lambda: rng.integers(0, 3, nobs),
            "u": lambda: rng.integers(0, 3, nobs),
        }
        return np.column_stack([draws[t]() for t in var_type])

    endog = draw(dep_type)
    exog = draw(indep_type)
    data = np.column_stack([endog, exog])
    # different bandwidths so that a mix-up of the variables changes the value
    bw = np.array(
        [0.5 + 0.1 * k if t == "c" else 0.1 + 0.05 * k for k, t in enumerate(var_type)]
    )
    dens = nparam.KDEMultivariateConditional(
        endog=endog,
        exog=exog,
        dep_type=dep_type,
        indep_type=indep_type,
        bw=bw,
        rng=0,
    )

    def product_kernel(cols, a, b, levels, convolution=False):
        # product kernel over the variables `cols`, divided by the product of
        # the bandwidths of the continuous variables
        value = 1.0
        for k in cols:
            value *= _elementary_kernel(
                var_type[k], bw[k], a[k], b[k], levels[k], convolution
            )
        return value / np.prod([bw[k] for k in cols if var_type[k] == "c"])

    dep_cols = range(k_dep)
    indep_cols = range(k_dep, len(var_type))
    all_cols = range(len(var_type))
    full_levels = [np.unique(data[:, k]) for k in all_cols]
    cv = 0.0
    for ll in range(nobs):
        others = [i for i in range(nobs) if i != ll]
        levels = [
            full_levels[k] if var_type[k] == "u" else np.unique(data[others, k])
            for k in all_cols
        ]
        G = 0.0
        for i in others:
            for j in others:
                G += (
                    product_kernel(indep_cols, data[i], data[ll], levels)
                    * product_kernel(indep_cols, data[j], data[ll], levels)
                    * product_kernel(dep_cols, data[i], data[j], levels, True)
                )
        G /= nobs**2
        m_x = (
            sum(product_kernel(indep_cols, data[i], data[ll], levels) for i in others)
            / nobs
        )
        f_x_y = (
            sum(product_kernel(all_cols, data[i], data[ll], levels) for i in others)
            / nobs
        )
        cv += G / m_x**2 - 2 * f_x_y / m_x
    cv /= nobs

    assert_allclose(dens.imse(bw), cv, rtol=1e-10)


@pytest.mark.parametrize("levels", [[0, 1], [42, -7]])
def test_unordered_cv_retains_singleton_category(levels):
    # Original GH 3790 observations. Removing the rare observation changes
    # the sample, not the two-level support of the Aitchison-Aitken kernel.
    data = np.asarray(levels)[[0, 0, 0, 0, 1]]
    bw = np.array([0.2])
    model = KDEMultivariate(data, "u", bw=bw, rng=0)
    with np.errstate(divide="raise", invalid="raise"):
        loo = np.array(
            [
                gpke(
                    bw,
                    np.delete(data, i)[:, None],
                    np.array([data[i]]),
                    "u",
                    num_levels=[2],
                )
                / 4
                for i in range(5)
            ]
        )
        assert_allclose(loo, [0.65, 0.65, 0.65, 0.65, 0.2])
        # The existing unconditional likelihood uses unnormalized kernel
        # sums; normalization changes its log score by 5 * log(4) only.
        assert_allclose(model.loo_likelihood(bw, np.log), -np.log(4 * loo).sum())
        # Integrate the fitted PMF squared and subtract twice the mean LOO
        # probability: CV(h) = (18 h**2 - 8 h - 13) / 25.
        assert_allclose(model.imse(bw), -0.5552, rtol=1e-14)


@pytest.mark.parametrize("method, optimum", [("cv_ml", 0.3), ("cv_ls", 2 / 9)])
def test_unordered_singleton_category_cv_optimum(method, optimum):
    # Exact optima for the original GH 3790 five observations, derived from
    # log L(h)=4 log((3-2h)/4)+log(h) and CV(h)=(18h**2-8h-13)/25.
    data = np.array([0, 0, 0, 0, 1])
    model = KDEMultivariate(data, "u", bw=[optimum], rng=0)
    bandwidths = np.array([0.1, 0.2, 0.4, 0.5, optimum])
    with np.errstate(divide="raise", invalid="raise"):
        if method == "cv_ml":
            actual = [model.loo_likelihood(np.array([h]), np.log) for h in bandwidths]
            # The implementation sums raw kernel weights, adding the fixed
            # normalization constant -5 * log(4) to the negative log score.
            expected = -4 * np.log(3 - 2 * bandwidths) - np.log(4 * bandwidths)
        else:
            actual = [model.imse(np.array([h])) for h in bandwidths]
            expected = (18 * bandwidths**2 - 8 * bandwidths - 13) / 25
    assert_allclose(actual, expected, rtol=1e-13, atol=0)
    assert actual[-1] < min(actual[:-1])


@pytest.mark.parametrize("dep_type, indep_type", [("u", "u"), ("u", "c"), ("c", "u")])
def test_conditional_cv_retains_full_unordered_support(dep_type, indep_type):
    # Reuse GH 3790's observations and GH 10641's continuous companion.
    # Enumerate the full discrete outcome support in the reference rather
    # than invoking the implementation's convolution kernels.
    codes = np.array([0, 0, 0, 0, 1])
    continuous = np.array([0.1, 0.2, 0.3, 0.4, 0.5])
    endog = codes if dep_type == "u" else continuous
    exog = codes if indep_type == "u" else continuous
    bw = np.array([0.2, 0.3])
    model = nparam.KDEMultivariateConditional(
        endog, exog, dep_type, indep_type, bw=bw, rng=0
    )

    def kernel(data, point, bandwidth, var_type):
        if var_type == "u":
            return np.where(data == point, 1 - bandwidth, bandwidth)
        return np.exp(-0.5 * ((data - point) / bandwidth) ** 2) / (
            bandwidth * np.sqrt(2 * np.pi)
        )

    likelihood = 0.0
    cv = 0.0
    for i in range(5):
        y = np.delete(endog, i)
        x = np.delete(exog, i)
        weights = kernel(x, exog[i], bw[1], indep_type)
        weights /= weights.sum()
        probability = weights @ kernel(y, endog[i], bw[0], dep_type)
        likelihood -= np.log(probability)
        if dep_type == "u":
            pmf = [weights @ kernel(y, level, bw[0], "u") for level in [0, 1]]
            assert_allclose(sum(pmf), 1.0)
            integral = np.square(pmf).sum()
        else:
            differences = y[:, None] - y[None, :]
            overlap = np.exp(-(differences**2) / (4 * bw[0] ** 2)) / (
                2 * np.sqrt(np.pi) * bw[0]
            )
            integral = weights @ overlap @ weights
        cv += integral - 2 * probability

    with np.errstate(divide="raise", invalid="raise"):
        assert_allclose(model.loo_likelihood(bw, np.log), likelihood, rtol=1e-13)
        assert_allclose(model.imse(bw), cv / 5, rtol=1e-13)
    if dep_type == indep_type == "u":
        assert_allclose(cv / 5, -623 / 1000, rtol=1e-14)


@pytest.mark.parametrize("bw", [[0.2], "cv_ml", "cv_ls"])
def test_unordered_single_training_level_is_point_mass(bw):
    # A true one-level domain differs from a LOO sample missing one of two
    # training levels. There is no other category over which to smooth.
    data = np.array([0, 0, 0, 0])  # observed majority category from GH 3790
    with np.errstate(divide="raise", invalid="raise"):
        model = KDEMultivariate(data, "u", bw=bw, rng=0)
        assert_allclose(model.pdf([0, 1]), [1, 0])
        assert_allclose(model.loo_likelihood(model.bw, np.log), -4 * np.log(3))
        assert_allclose(model.imse(model.bw), -1)


def test_gpke_level_counts_preserve_regression_kernel_contract():
    data = np.array([0, 0, 0, 0, 1])[:, None]
    # The regression kernel uses weights 1 and h, independent of the number
    # of levels. The optional density support must not change its call.
    value = gpke(
        np.array([0.2]),
        data,
        np.array([1]),
        "u",
        ukertype="aitchison_aitken_reg",
        num_levels=[2],
    )
    assert_allclose(value, 1.8)


@pytest.mark.parametrize(
    "columns, bandwidth, log_reference, ls_reference",
    [
        (["occupation"], [0.2], -46886.23275392202, -0.2979655689931496),
        (
            ["occupation", "occupation_husb"],
            [0.2, 0.3],
            -36835.21405579813,
            -0.06885191010097953,
        ),
    ],
)
def test_unordered_cv_fair_category_counts(
    columns, bandwidth, log_reference, ls_reference
):
    # All 6,366 observed Fair rows. These nominal occupation variables have
    # six marginal levels and 6/36 joint groups. References enumerate the
    # categorical PMF with rational weights, then integrate its square and
    # evaluate held-out probabilities; no KDE kernels enter the reference.
    from statsmodels.datasets import fair

    data = fair.load_pandas().data[columns].to_numpy()
    bw = np.array(bandwidth)
    model = KDEMultivariate(data, "u" * len(columns), bw=bw, rng=0)
    assert_allclose(model.loo_likelihood(bw, np.log), log_reference, rtol=5e-14)
    assert_allclose(model.imse(bw), ls_reference, rtol=5e-14)


def test_unordered_cv_singleton_tiny_bandwidth():
    # GH 3790: the singleton's LOO sum is 4h. Adding that contribution to
    # its self-kernel and subtracting afterwards would round it down to zero.
    bw = np.array([1e-20])
    model = KDEMultivariate([0, 0, 0, 0, 1], "u", bw=bw, rng=0)
    reference = -4 * np.log(3 - 2 * bw[0]) - np.log(4 * bw[0])
    with np.errstate(divide="raise", invalid="raise"):
        assert_allclose(model.loo_likelihood(bw, np.log), reference, rtol=1e-14)


def test_unordered_cv_custom_callable_observation_order():
    # A reordered copy of GH 3790. A caller can observe each scalar call and
    # return an array; multiplying one call per group would change this API.
    bw = np.array([0.2])
    model = KDEMultivariate([1, 0, 0, 0, 0], "u", bw=bw, rng=0)
    calls = []

    def transform(value):
        calls.append(value)
        return np.array([value, len(calls) - 1])

    result = model.loo_likelihood(bw, transform)
    assert_allclose(calls, [0.8, 2.6, 2.6, 2.6, 2.6], rtol=1e-14)
    assert_allclose(result, [-11.2, -10], rtol=1e-14)


def test_unordered_cv_recounts_changed_observations():
    bw = np.array([0.2])
    model = KDEMultivariate([0, 0, 0, 0, 1], "u", bw=bw, rng=0)
    assert_allclose(model.imse(bw), -0.5552, rtol=1e-14)
    # Keep the same category domain while changing its observed frequencies.
    # Group multiplicities must not remain cached from the preceding call.
    model.data[0, 0] = 1
    assert_allclose(
        model.loo_likelihood(bw, np.log),
        -3 * np.log(2) - 2 * np.log(1.4),
        rtol=1e-14,
    )
    assert_allclose(model.imse(bw), -0.3728, rtol=1e-14)


@pytest.mark.parametrize(
    "data", [np.array([42, -7]), np.array([0, 0, 0, 0, 1], dtype=object)]
)
def test_unordered_cv_unaggregated_inputs(data):
    bw = np.array([0.2])
    model = KDEMultivariate(data, "u", bw=bw, rng=0)
    if len(data) == 2:
        # Both retained levels occur only once: each held-out kernel is h.
        expected_log, expected_ls = -2 * np.log(0.2), 0.1
    else:
        expected_log = -4 * np.log(2.6) - np.log(0.8)
        expected_ls = -0.5552
    assert_allclose(model.loo_likelihood(bw, np.log), expected_log, rtol=1e-14)
    assert_allclose(model.imse(bw), expected_ls, rtol=1e-14)


@pytest.mark.parametrize("var_type", ["u", "uu"])
def test_unordered_cv_groups_match_observation_order(var_type, monkeypatch):
    # With only unordered variables, the criteria are sums over the distinct
    # observations weighted by their counts, which must equal the sums over
    # the observations
    rng = np.random.default_rng(10740)
    data = rng.integers(0, 3, size=(40, len(var_type)))
    data[0] = 7  # a level with a single observation
    bw = np.array([0.3, 0.4])[: len(var_type)]
    model = KDEMultivariate(data, var_type, bw=bw, rng=0)
    grouped = [model.loo_likelihood(bw, np.log), model.imse(bw)]
    monkeypatch.setattr(model, "_unordered_groups", lambda: None)
    by_observation = [model.loo_likelihood(bw, np.log), model.imse(bw)]
    assert_allclose(grouped, by_observation, rtol=1e-13)


@pytest.mark.parametrize("bw, np_bw", [("cv_ls", 0.1481481), ("cv_ml", 0.1224492)])
def test_unordered_cv_bw_with_single_observation_level_matches_np(bw, np_bw):
    # np::npudensbw(dat = data.frame(u = factor(u)), bwmethod = "cv.ls" or
    # "cv.ml") in R 4.6.2. The leave-one-out sample without the observation
    # of level 2 has two levels, but the kernel keeps the three levels of
    # the data; with two levels cv_ls selected 0.234.
    u = np.array([0] * 10 + [1] * 10 + [2])
    dens = KDEMultivariate(u, "u", bw=bw, rng=0)
    # rtol for the tolerance xtol=1e-3 of the optimizer
    assert_allclose(dens.bw, np_bw, rtol=3e-3)


def _draw_mixed(rng, var_type, nobs):
    # one column per variable, every discrete level is observed at least twice
    # so that the levels of a leave-one-out sample are the levels of the data
    draws = {
        "c": lambda: rng.normal(size=nobs),
        "o": lambda: rng.permutation(np.arange(nobs) % 3),
        "u": lambda: rng.permutation(np.arange(nobs) % 4),
    }
    return np.column_stack([draws[t]() for t in var_type]).astype(float)


@pytest.mark.parametrize("var_type", ["c", "cc", "cou", "uo"])
def test_imse_brute_force(var_type):
    # KDEMultivariate.imse is the least squares cross-validation criterion
    # n**-2 sum_i sum_j Kbar(X_i, X_j) - 2 / (n (n - 1)) sum_i sum_{j != i}
    # K(X_i, X_j), Kbar the product convolution kernel, computed here with
    # explicit loops over the pairs
    rng = np.random.default_rng(3145)
    nobs = 8
    data = _draw_mixed(rng, var_type, nobs)
    bw = np.array(
        [0.4 + 0.2 * k if t == "c" else 0.15 + 0.1 * k for k, t in enumerate(var_type)]
    )
    dens = KDEMultivariate(data, var_type, bw=bw, rng=0)
    levels = [np.unique(data[:, k]) for k in range(len(var_type))]
    cont_bw = np.prod(bw[[t == "c" for t in var_type]])

    def kernel(a, b, convolution=False):
        value = 1.0
        for k, t in enumerate(var_type):
            value *= _elementary_kernel(t, bw[k], a[k], b[k], levels[k], convolution)
        return value / cont_bw

    conv = sum(kernel(data[i], data[j], True) for i in range(nobs) for j in range(nobs))
    loo = sum(
        kernel(data[i], data[j]) for i in range(nobs) for j in range(nobs) if i != j
    )
    expected = conv / nobs**2 - 2 * loo / (nobs * (nobs - 1))
    assert_allclose(dens.imse(bw), expected, rtol=1e-12)


@pytest.mark.parametrize("func", [None, np.log])
@pytest.mark.parametrize("var_type", ["c", "cou"])
def test_loo_likelihood_brute_force(var_type, func):
    # loo_likelihood returns the negative of sum_i func(f_i), where f_i is
    # sum_{j != i} K_h(X_i, X_j) divided by the product of the continuous
    # bandwidths, that is (n - 1) times the leave-one-out density at X_i.
    # Cross-validation minimizes it.
    rng = np.random.default_rng(3790)
    nobs = 9
    data = _draw_mixed(rng, var_type, nobs)
    bw = np.array([0.5 if t == "c" else 0.3 for t in var_type])
    dens = KDEMultivariate(data, var_type, bw=bw, rng=0)
    levels = [np.unique(data[:, k]) for k in range(len(var_type))]
    cont_bw = np.prod(bw[[t == "c" for t in var_type]])
    f = np.array(
        [
            sum(
                np.prod(
                    [
                        _elementary_kernel(t, bw[k], data[i, k], data[j, k], levels[k])
                        for k, t in enumerate(var_type)
                    ]
                )
                / cont_bw
                for j in range(nobs)
                if j != i
            )
            for i in range(nobs)
        ]
    )
    transform = (lambda x: x) if func is None else func
    expected = -np.sum(transform(f))
    if func is None:
        assert_allclose(dens.loo_likelihood(bw), expected, rtol=1e-12)
    else:
        assert_allclose(dens.loo_likelihood(bw, func), expected, rtol=1e-12)


@pytest.mark.parametrize("func", [None, np.log])
@pytest.mark.parametrize("dep_type, indep_type", [("c", "c"), ("u", "co"), ("co", "c")])
def test_conditional_loo_likelihood_brute_force(dep_type, indep_type, func):
    # KDEMultivariateConditional.loo_likelihood returns the negative of
    # sum_i func(f_{-i}(y_i | x_i)), the leave-one-out conditional density
    # f_{-i}(y | x) = sum_{j != i} K(z_j, z) / sum_{j != i} K(x_j, x)
    rng = np.random.default_rng(7074)
    nobs = 9
    var_type = dep_type + indep_type
    k_dep = len(dep_type)
    data = _draw_mixed(rng, var_type, nobs)
    bw = np.array([0.5 if t == "c" else 0.3 for t in var_type])
    dens = nparam.KDEMultivariateConditional(
        endog=data[:, :k_dep],
        exog=data[:, k_dep:],
        dep_type=dep_type,
        indep_type=indep_type,
        bw=bw,
        rng=0,
    )
    levels = [np.unique(data[:, k]) for k in range(len(var_type))]

    def kernel(cols, a, b):
        value = np.prod(
            [
                _elementary_kernel(var_type[k], bw[k], a[k], b[k], levels[k])
                for k in cols
            ]
        )
        return value / np.prod([bw[k] for k in cols if var_type[k] == "c"])

    all_cols = range(len(var_type))
    indep_cols = range(k_dep, len(var_type))
    f = np.array(
        [
            sum(kernel(all_cols, data[j], data[i]) for j in range(nobs) if j != i)
            / sum(kernel(indep_cols, data[j], data[i]) for j in range(nobs) if j != i)
            for i in range(nobs)
        ]
    )
    if func is None:
        assert_allclose(dens.loo_likelihood(bw), -f.sum(), rtol=1e-12)
    else:
        assert_allclose(dens.loo_likelihood(bw, func), -np.log(f).sum(), rtol=1e-12)


def test_kdemultivariate_continuous_equals_kdeunivariate():
    # With one continuous variable the product kernel estimator is the
    # Gaussian kernel density estimator of KDEUnivariate, evaluated directly
    rng = np.random.default_rng(10641)
    x = rng.standard_normal(40)
    points = np.array([-2.0, -0.3, 0.0, 0.7, 2.5])
    kde = nparam.KDEUnivariate(x)
    kde.fit(kernel="gau", fft=False, bw=0.4)
    dens = KDEMultivariate(x, "c", bw=[0.4], rng=0)
    assert_allclose(dens.pdf(points), kde.evaluate(points), rtol=1e-12)
    # the cdf is the mean of the normal cdfs
    expected = stats.norm.cdf((points[:, None] - x) / 0.4).mean(axis=1)
    assert_allclose(dens.cdf(points), expected, rtol=1e-12)


@pytest.mark.parametrize("var_type, bw", [("u", 0.3), ("u", 0.75), ("o", 0.4)])
def test_kdemultivariate_pmf_sums_to_one(var_type, bw):
    # The Aitchison-Aitken kernel distributes the probability bw evenly over
    # the other levels, so that the probabilities of the levels sum to one.
    # The Wang-Ryzin kernel has the integers as support.
    rng = np.random.default_rng(3933)
    x = rng.integers(0, 4, 50)
    x[:4] = np.arange(4)
    dens = KDEMultivariate(x, var_type, bw=[bw], rng=0)
    support = np.arange(4) if var_type == "u" else np.arange(-60, 64)
    pmf = dens.pdf(support)
    assert_allclose(pmf.sum(), 1.0, rtol=1e-12)
    if var_type == "u":
        # the kernel mixes the relative frequencies with the uniform
        # distribution on the levels
        freq = np.bincount(x) / x.size
        assert_allclose(pmf, (1 - bw * 4 / 3) * freq + bw / 3, rtol=1e-12)


@pytest.mark.parametrize(
    "form",
    ["ndarray", "transposed", "list of columns", "list of rows", "dataframe"],
)
def test_kdemultivariate_data_forms(form):
    # data is a 2-D array of shape (nobs, k_vars), a sequence of the
    # variables or of the observations, or a DataFrame
    rng = np.random.default_rng(608)
    c = rng.standard_normal(30)
    o = rng.integers(0, 3, 30)
    data = np.column_stack((c, o))
    forms = {
        "ndarray": data,
        "transposed": data.T,
        "list of columns": [c, o],
        "list of rows": data.tolist(),
        "dataframe": pd.DataFrame({"c": c, "o": o}),
    }
    expected = KDEMultivariate(data, "co", bw=[0.5, 0.2], rng=0)
    dens = KDEMultivariate(forms[form], "co", bw=[0.5, 0.2], rng=0)
    assert_allclose(dens.data, data, rtol=1e-15)
    assert_allclose(dens.pdf(), expected.pdf(), rtol=1e-15)
    assert_allclose(dens.cdf(data[:3]), expected.cdf(data[:3]), rtol=1e-15)


@pytest.mark.parametrize("form", ["1-D", "column", "list", "series"])
def test_kdemultivariate_univariate_data_forms(form):
    x = np.random.default_rng(612).standard_normal(30)
    forms = {
        "1-D": x,
        "column": x[:, None],
        "list": x.tolist(),
        "series": pd.Series(x),
    }
    dens = KDEMultivariate(forms[form], "c", rng=0)
    expected = KDEMultivariate(x, "c", rng=0)
    assert_allclose(dens.bw, 1.06 * x.std() * 30 ** (-1 / 5), rtol=1e-12)
    assert_allclose(dens.pdf([0.1, 1.0]), expected.pdf([0.1, 1.0]), rtol=1e-15)


def test_kdemultivariate_nobs_not_larger_than_k_vars_raises():
    with pytest.raises(ValueError, match="number of observations must be larger"):
        KDEMultivariate([[0.1, 0.4], [0.2, 0.3]], "cc", bw=[0.5, 0.5], rng=0)


@pytest.mark.parametrize("kernel", ["biw", "cos", "epa", "gau", "tri", "triw", "uni"])
def test_all_kernels(kernel):
    # The test fitted the Gaussian kernel for every parameter.  The density
    # is the mean of K((x - x_i) / h) / h with the textbook kernels.
    shapes = {
        "biw": lambda u: 15 / 16 * (1 - u**2) ** 2,
        "cos": lambda u: np.pi / 4 * np.cos(np.pi * u / 2),
        "epa": lambda u: 3 / 4 * (1 - u**2),
        "tri": lambda u: 1 - np.abs(u),
        "triw": lambda u: 35 / 32 * (1 - u**2) ** 3,
        "uni": lambda u: np.full_like(u, 1 / 2),
    }
    rs = np.random.RandomState(32989053)
    data = rs.normal(size=200)
    x_grid = np.linspace(min(data), max(data), 200)
    density = sm.nonparametric.KDEUnivariate(data)
    density.fit(kernel=kernel, bw=0.5, fft=False)
    values = density.evaluate(x_grid)
    assert isinstance(values, np.ndarray)
    u = (x_grid[:, None] - data[None, :]) / 0.5
    if kernel == "gau":
        k = np.exp(-(u**2) / 2) / np.sqrt(2 * np.pi)
    else:
        k = np.where(np.abs(u) <= 1, shapes[kernel](u), 0.0)
    assert_allclose(values, k.mean(axis=1) / 0.5, rtol=1e-12)


@pytest.mark.filterwarnings("ignore::FutureWarning")
def test_kdemultivariate_invalid_bw_raises():
    # negative entries previously produced negative densities, and unknown
    # string methods silently fell back to cv_ls
    data = np.tile(np.linspace(-2.0, 2.0, 50)[:, None], (1, 2))
    with pytest.raises(ValueError, match="bw must be positive"):
        KDEMultivariate(data, var_type="cc", bw=[-0.5, 0.5])
    with pytest.raises(ValueError, match="bw must be one of"):
        KDEMultivariate(data, var_type="cc", bw="bogus")
    dens = KDEMultivariate(data, var_type="cc", bw=[0.5, 0.5]).pdf([0, 0])
    assert dens > 0


def _kernel_reg(**kwargs):
    x = np.linspace(-2.0, 2.0, 20)
    return nparam.KernelReg(x**2, x, "c", reg_type="lc", bw=[0.5], **kwargs)


def _test_reg_coef_c():
    # imported here, so that pytest does not collect it as a test class
    from statsmodels.nonparametric.kernel_regression import TestRegCoefC

    return TestRegCoefC(_kernel_reg(rng=0), [0], nboot=2)


@pytest.mark.parametrize(
    "construct",
    [
        pytest.param(lambda: KDEMultivariate(np.arange(10.0), "c", bw=[0.5]), id="kde"),
        pytest.param(
            lambda: nparam.KDEMultivariateConditional(
                np.arange(10.0), np.arange(10.0) ** 2, "c", "c", bw=[0.5, 0.5]
            ),
            id="conditional",
        ),
        pytest.param(_kernel_reg, id="kernelreg"),
        pytest.param(
            lambda: nparam.KernelCensoredReg(
                np.arange(10.0), np.arange(10.0) ** 2, "c", "lc", bw=[0.5]
            ),
            id="censored",
        ),
        pytest.param(
            _test_reg_coef_c,
            id="testregcoefc",
            marks=pytest.mark.singleton_randomstate,
        ),
    ],
)
def test_rng_warning_points_at_caller(construct):
    # The constructors are wrapped by deprecate_kwarg, so that the warning
    # without rng pointed at the wrapper in pandas instead of the caller
    with pytest.warns(FutureWarning, match="After 0.18 or January 2028") as rec:
        construct()
    assert len(rec) == 1
    assert rec[0].filename == __file__
    # the line that constructs the estimator, not the call of construct
    lines = [line for _, _, line in construct.__code__.co_lines() if line]
    assert min(lines) <= rec[0].lineno <= max(lines)
