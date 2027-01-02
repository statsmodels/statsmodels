from itertools import pairwise
from pathlib import Path
import warnings

import numpy as np
import numpy.testing as npt
import pandas as pd
import pytest
from scipy import integrate, stats
from scipy.integrate import IntegrationWarning

from statsmodels import option_context
from statsmodels.distributions.mixture_rvs import mixture_rvs
from statsmodels.nonparametric import bandwidths, kde_kernels as kernels
from statsmodels.nonparametric.kde import (
    _GAUSSIAN_D7,
    _KERNEL_SLOPE,
    KDEResult,
    KDEUnivariate as KDE,
    kdensity,
    kdensityfft,
    kernel_switch,
)
from statsmodels.nonparametric.linbin import fast_linbin
from statsmodels.tools.sm_exceptions import LabelMatchingWarning
from statsmodels.tools.testing import warns_or_none

# get results from Stata

curdir = Path(__file__).resolve().parent
rfname = Path(curdir).joinpath("results", "results_kde.csv")
# print rfname
KDEResults = pd.read_csv(rfname, dtype=float)

rfname = Path(curdir).joinpath("results", "results_kde_univ_weights.csv")
KDEWResults = pd.read_csv(rfname)

# get results from R
curdir = Path(__file__).resolve().parent
rfname = Path(curdir).joinpath("results", "results_kcde.csv")
# print rfname
KCDEResults = pd.read_csv(rfname, dtype=float)

# setup test data

RANDOM_STATE = np.random.RandomState(12345)
Xi = mixture_rvs(
    [0.25, 0.75],
    size=200,
    dist=[stats.norm, stats.norm],
    kwargs=(dict(loc=-1, scale=0.5), dict(loc=1, scale=0.5)),
    rng=RANDOM_STATE,
)


class TestKDEExceptions:

    @classmethod
    def setup_class(cls):
        cls.kde = KDE(Xi)
        cls.weights_200 = np.linspace(1, 100, 200)
        cls.weights_100 = np.linspace(1, 100, 100)

    def test_check_is_fit_exception(self):
        with pytest.raises(ValueError):
            self.kde.evaluate(0)

    def test_non_weighted_fft_exception(self):
        with pytest.raises(NotImplementedError):
            self.kde.fit(
                kernel="gau",
                gridsize=50,
                weights=self.weights_200,
                fft=True,
                bw="silverman",
            )

    def test_wrong_weight_length_exception(self):
        with pytest.raises(ValueError):
            self.kde.fit(
                kernel="gau",
                gridsize=50,
                weights=self.weights_100,
                fft=False,
                bw="silverman",
            )

    def test_non_gaussian_fft_exception(self):
        with pytest.raises(NotImplementedError):
            self.kde.fit(kernel="epa", gridsize=50, fft=True, bw="silverman")

    @pytest.mark.parametrize("fft", [True, False])
    def test_unknown_bandwidth_exception(self, fft):
        with pytest.raises(ValueError, match="bw must be one of"):
            self.kde.fit(bw="bogus", fft=fft)


class CheckKDE:
    decimal_density = 7

    def test_density(self):
        npt.assert_almost_equal(
            self.res1.density, self.res_density, self.decimal_density
        )

    def test_evaluate(self):
        # disable test
        # fails for Epan, Triangular and Biweight, only Gaussian is correct
        # added it as test method to TestKDEGauss below
        # inDomain is not vectorized
        # kde_vals = self.res1.evaluate(self.res1.support)
        kde_vals = [np.squeeze(self.res1.evaluate(xi)) for xi in self.res1.support]
        kde_vals = np.squeeze(kde_vals)  # kde_vals is a "column_list"
        npt.assert_almost_equal(kde_vals, self.res_density, self.decimal_density)


class TestKDEGauss(CheckKDE):
    @classmethod
    def setup_class(cls):
        cls.res1 = cls.result_factory()
        cls.res_density = KDEResults["gau_d"]

    @classmethod
    def result_factory(cls):
        return KDE(Xi).fit(kernel="gau", fft=False, bw="silverman")

    def test_evaluate(self):
        # kde_vals = self.res1.evaluate(self.res1.support)
        kde_vals = [self.res1.evaluate(xi) for xi in self.res1.support]
        kde_vals = np.squeeze(kde_vals)  # kde_vals is a "column_list"
        npt.assert_almost_equal(kde_vals, self.res_density, self.decimal_density)

    # The following tests are regression tests
    # Values have been checked to be very close to R 'ks' package (Dec 2013)
    def test_support_gridded(self):
        kde = self.res1
        support = KCDEResults["gau_support"]
        npt.assert_allclose(support, kde.support)

    def test_cdf_gridded(self):
        kde = self.res1
        cdf = KCDEResults["gau_cdf"]
        npt.assert_allclose(cdf, kde.cdf)

    def test_sf_gridded(self):
        kde = self.res1
        sf = KCDEResults["gau_sf"]
        npt.assert_allclose(sf, kde.sf)

    def test_icdf_gridded(self):
        # icdf is cached and warns only when it is computed, so the model is
        # fit here: res1 is shared with the other tests and the threads of
        # pytest-run-parallel, and the first of them to read icdf would see
        # the only warning
        kde = self.result_factory()
        icdf = KCDEResults["gau_icdf"]
        with pytest.warns(FutureWarning, match="icdf returns the sample quantiles"):
            npt.assert_allclose(icdf, kde.icdf)


class TestKDEGaussPandas(TestKDEGauss):
    @classmethod
    def setup_class(cls):
        cls.res1 = cls.result_factory()
        cls.res_density = KDEResults["gau_d"]

    @classmethod
    def result_factory(cls):
        return KDE(pd.Series(Xi)).fit(kernel="gau", fft=False, bw="silverman")


class TestKDEEpanechnikov(CheckKDE):
    @classmethod
    def setup_class(cls):
        cls.res1 = cls.result_factory()
        cls.res_density = KDEResults["epa2_d"]

    @classmethod
    def result_factory(cls):
        return KDE(Xi).fit(kernel="epa", fft=False, bw="silverman")


class TestKDETriangular(CheckKDE):
    @classmethod
    def setup_class(cls):
        cls.res1 = cls.result_factory()
        cls.res_density = KDEResults["tri_d"]

    @classmethod
    def result_factory(cls):
        return KDE(Xi).fit(kernel="tri", fft=False, bw="silverman")


class TestKDEBiweight(CheckKDE):
    @classmethod
    def setup_class(cls):
        cls.res1 = cls.result_factory()
        cls.res_density = KDEResults["biw_d"]

    @classmethod
    def result_factory(cls):
        return KDE(Xi).fit(kernel="biw", fft=False, bw="silverman")


# Kernel density estimates at the grid points of
# KDE(KEDD_X).fit(kernel=..., bw=0.6, fft=False, gridsize=9), from kedd 2.0.1
# in R 4.6.2:
#   library(kedd)
#   h <- 0.6
#   grid <- seq(min(x) - 3 * h, max(x) + 3 * h, length.out = 9)
#   dkde(x = grid, data = x, h = h, kernel = kernel)@y
# for kernel = "gaussian", "epanechnikov", "uniform", "triangular", "biweight",
# "triweight", "cosine" and "tricube". kedd scales its kernels as here: the
# bandwidth is the standard deviation of the gaussian kernel and the
# half-width of the support of the others. kedd has no Cosine2 kernel.
KEDD_X = np.array(
    [-2.31, -1.87, -1.62, -1.45, -1.12, -0.98, 0.41, 0.77, 0.93, 1.08, 1.26]
    + [1.44, 1.71, 1.95, 2.38]
)
KEDD_DENSITY = {
    "gau": [
        0.000544821499258477,
        0.0294548850995535,
        0.168016654464896,
        0.170733485125641,
        0.112175229971864,
        0.274169443860458,
        0.179817836585924,
        0.0296872755038832,
        0.000547783948635208,
    ],
    "epa": [0, 0, 0.189403935185185, 0.200016276041667, 0.05078125]
    + [0.351300274884259, 0.190493344907407, 0, 0],
    "uni": [0, 0, 0.222222222222222, 0.166666666666667, 0.0555555555555556]
    + [0.277777777777778, 0.166666666666667, 0, 0],
    "tri": [0, 0, 0.176851851851852, 0.224305555555555, 0.0416666666666667]
    + [0.36875, 0.180092592592593, 0, 0],
    "biw": [0, 0, 0.182081604883014, 0.220294980467102, 0.0386810302734375]
    + [0.380238208356708, 0.18872638225163, 0, 0],
    "triw": [0, 0, 0.172729575722467, 0.239265914147667, 0.027499794960022]
    + [0.392899825538293, 0.180335798027363, 0, 0],
    "cos": [0, 0, 0.187976685390595, 0.20387368693686, 0.0484826489613209]
    + [0.356605965558538, 0.1900649952566, 0, 0],
    "tric": [0, 0, 0.189392413504402, 0.208708629035425, 0.0414661318063736]
    + [0.383118770937979, 0.196645063086546, 0, 0],
}


@pytest.mark.parametrize("kernel", list(KEDD_DENSITY))
def test_density_kedd(kernel):
    expected = KEDD_DENSITY[kernel]
    kde = KDE(KEDD_X).fit(kernel=kernel, bw=0.6, fft=False, gridsize=9)
    grid = np.linspace(KEDD_X.min() - 1.8, KEDD_X.max() + 1.8, 9)
    npt.assert_allclose(kde.support, grid, rtol=1e-13)
    # the bounded kernels are exactly zero at the ends of the grid
    npt.assert_allclose(kde.density, expected, rtol=1e-10)
    npt.assert_allclose(kde.evaluate(grid), expected, rtol=1e-10)
    # kdensity takes a column as well
    res = kdensity(KEDD_X[:, None], kernel=kernel, bw=0.6, gridsize=9)
    npt.assert_allclose(res.grid, grid, rtol=1e-13)
    npt.assert_allclose(res.density, expected, rtol=1e-10)


def test_density_cos2_closed_form():
    # Cosine2 is the kernel 1 + cos(2 * pi * u) on [-1/2, 1/2]
    kde = KDE(KEDD_X).fit(kernel="cos2", bw=0.6, fft=False, gridsize=9)
    u = (kde.support[:, None] - KEDD_X[None, :]) / 0.6
    kern = np.where(np.abs(u) <= 0.5, 1 + np.cos(2 * np.pi * u), 0.0)
    expected = kern.sum(1) / (len(KEDD_X) * 0.6)
    # the density at the two ends of the grid is zero
    npt.assert_allclose(kde.density, expected, rtol=1e-12)
    npt.assert_allclose(kde.evaluate(kde.support), expected, rtol=1e-12)


# weighted estimates taken from matlab so we can allow len(weights) != gridsize
class TestKdeWeights(CheckKDE):

    @classmethod
    def setup_class(cls):
        cls.res1 = cls.result_factory()
        fname = Path(curdir).joinpath("results", "results_kde_weights.csv")
        cls.res_density = pd.read_csv(fname, skiprows=1, header=None).values.squeeze()
        cls.res_density2 = np.genfromtxt(fname, skip_header=1)

    @classmethod
    def result_factory(cls):
        weights = np.linspace(1, 100, 200)
        # the reference values use the bandwidth rule without the weights
        with pytest.warns(FutureWarning, match="rule 'silverman' ignores the"):
            return KDE(Xi).fit(
                kernel="gau", gridsize=50, weights=weights, fft=False, bw="silverman"
            )

    def test_evaluate(self):
        # kde_vals = self.res1.evaluate(self.res1.support)
        kde_vals = [self.res1.evaluate(xi) for xi in self.res1.support]
        kde_vals = np.squeeze(kde_vals)  # kde_vals is a "column_list"
        npt.assert_almost_equal(kde_vals, self.res_density, self.decimal_density)


class TestKDEGaussFFT(CheckKDE):
    @classmethod
    def setup_class(cls):
        cls.decimal_density = 2  # low accuracy because binning is different
        cls.res1 = cls.result_factory()
        rfname2 = Path(curdir).joinpath("results", "results_kde_fft.csv")
        cls.res_density = pd.read_csv(rfname2, header=None).values.squeeze()

    @classmethod
    def result_factory(cls):
        return KDE(Xi).fit(kernel="gau", fft=True, bw="silverman")


class CheckKDEWeights:
    kernel_name = "dummy_kernel"

    @classmethod
    def setup_class(cls):
        cls.x = KDEWResults["x"]
        cls.res1 = cls.result_factory()
        cls.res_density = KDEWResults[cls.res_kernel_name]

    @classmethod
    def result_factory(cls):
        weights = KDEWResults["weights"]
        # default kernel was scott when reference values computed, with the
        # bandwidth rule without the weights
        with pytest.warns(FutureWarning, match="rule 'scott' ignores the weights"):
            return KDE(cls.x).fit(
                kernel=cls.kernel_name, weights=weights, fft=False, bw="scott"
            )

    decimal_density = 7

    def test_evaluate(self):
        # The reference density is at x, not on the grid of density
        kde_vals = [self.res1.evaluate(xi) for xi in self.x]
        kde_vals = np.squeeze(kde_vals)  # kde_vals is a "column_list"
        npt.assert_almost_equal(kde_vals, self.res_density, self.decimal_density)

    def test_compare(self):
        xx = self.res1.support
        kde_vals = [np.squeeze(self.res1.evaluate(xi)) for xi in xx]
        kde_vals = np.squeeze(kde_vals)  # kde_vals is a "column_list"
        npt.assert_almost_equal(self.res1.density, kde_vals, self.decimal_density)

        # regression test, not compared to another package
        nobs = len(self.res1.endog)
        kern = self.res1.kernel
        v = kern.density_var(kde_vals, nobs)
        v_direct = kde_vals * kern.L2Norm / kern.h / nobs
        npt.assert_allclose(v, v_direct, rtol=1e-10)

        ci = kern.density_confint(kde_vals, nobs)
        crit = 1.9599639845400545  # stats.norm.isf(0.05 / 2)
        hw = kde_vals - ci[:, 0]
        npt.assert_allclose(hw, crit * np.sqrt(v), rtol=1e-10)
        hw = ci[:, 1] - kde_vals
        npt.assert_allclose(hw, crit * np.sqrt(v), rtol=1e-10)

    def test_kernel_constants(self):
        # Copy the kernel since attributes are set in the test
        kern = self.result_factory().kernel

        nc = kern.norm_const
        # trigger numerical integration
        kern._norm_const = None
        nc2 = kern.norm_const
        npt.assert_allclose(nc, nc2, rtol=1e-10)

        l2n = kern.L2Norm
        # trigger numerical integration
        kern._L2Norm = None
        l2n2 = kern.L2Norm
        npt.assert_allclose(l2n, l2n2, rtol=1e-10)

        v = kern.kernel_var
        # trigger numerical integration
        kern._kernel_var = None
        v2 = kern.kernel_var
        npt.assert_allclose(v, v2, rtol=1e-10)


class TestKDEWGauss(CheckKDEWeights):
    kernel_name = "gau"
    res_kernel_name = "x_gau_wd"


class TestKDEWEpa(CheckKDEWeights):
    kernel_name = "epa"
    res_kernel_name = "x_epan2_wd"


class TestKDEWTri(CheckKDEWeights):
    kernel_name = "tri"
    res_kernel_name = "x_" + kernel_name + "_wd"


class TestKDEWBiw(CheckKDEWeights):
    kernel_name = "biw"
    res_kernel_name = "x_bi_wd"


class TestKDEWCos(CheckKDEWeights):
    kernel_name = "cos"
    # The cosine kernel of Stata is "cos2"
    res_kernel_name = "x_cos_wd"

    def test_evaluate(self):
        # closed form, the kernel is pi / 4 * cos(pi * u / 2) on [-1, 1]
        x = np.asarray(self.x)
        weights = np.asarray(KDEWResults["weights"])
        u = (x[:, None] - x) / self.res1.bw
        kern = np.where(np.abs(u) <= 1, np.pi / 4 * np.cos(np.pi * u / 2), 0)
        expected = kern @ weights / (weights.sum() * self.res1.bw)
        kde_vals = np.squeeze([self.res1.evaluate(xi) for xi in x])
        npt.assert_allclose(kde_vals, expected, rtol=1e-10)


class TestKDEWCos2(CheckKDEWeights):
    kernel_name = "cos2"
    res_kernel_name = "x_cos_wd"


ALL_KERNELS = ["gau", "epa", "uni", "tri", "biw", "triw", "cos", "cos2", "tric"]


@pytest.mark.parametrize("kernel", ALL_KERNELS)
def test_weights_expanded_sample(kernel):
    # integer weights give the estimate of the sample that repeats each
    # observation as often as its weight
    weights = np.array([1, 3, 2, 1, 4, 1, 2, 2, 1, 3, 1, 1, 2, 5, 1])
    expanded = np.repeat(KEDD_X, weights.astype(np.intp))
    pts = np.linspace(-3.0, 3.0, 13)
    for weights_type in (list, pd.Series):
        kde = KDE(KEDD_X).fit(
            kernel=kernel,
            bw=0.6,
            fft=False,
            gridsize=40,
            weights=weights_type(weights),
        )
        res = KDE(expanded).fit(kernel=kernel, bw=0.6, fft=False, gridsize=40)
        npt.assert_allclose(kde.support, res.support, rtol=1e-13)
        npt.assert_allclose(kde.density, res.density, rtol=1e-12)
        npt.assert_allclose(kde.evaluate(pts), res.evaluate(pts), rtol=1e-12)
        npt.assert_allclose(kde.kernel.weights, weights / weights.sum(), rtol=1e-13)


@pytest.mark.parametrize("kernel", ["gau", "epa"])
def test_kdensity_clip_weights(kernel):
    # clip drops the observations outside the open interval, also those at
    # its bounds, and their weights
    weights = np.linspace(1.0, 3.0, 15)
    clip = (-1.12, 1.95)
    keep = (KEDD_X > clip[0]) & (KEDD_X < clip[1])
    assert keep.sum() == 8
    res = kdensity(
        KEDD_X, kernel=kernel, bw=0.6, weights=weights, clip=clip, gridsize=9
    )
    x, w = KEDD_X[keep], weights[keep] / weights[keep].sum()
    grid = np.linspace(x.min() - 1.8, x.max() + 1.8, 9)
    npt.assert_allclose(res.grid, grid, rtol=1e-13)
    u = (grid[:, None] - x[None, :]) / 0.6
    if kernel == "gau":
        kern = stats.norm.pdf(u)
    else:
        kern = np.where(np.abs(u) <= 1, 0.75 * (1 - u**2), 0.0)
    npt.assert_allclose(res.density, kern @ w / 0.6, rtol=1e-12)


@pytest.mark.parametrize("rule", ["scott", "silverman", "normal_reference"])
def test_bandwidth_rule_with_weights_warns(rule):
    # The bandwidth rules ignore the weights. After statsmodels 0.18 they
    # will use the weighted spread and the effective number of observations.
    rng = np.random.default_rng(10744)
    x = rng.standard_normal(60)
    weights = rng.uniform(0.5, 2.0, size=60)
    kern = kernels.Epanechnikov()
    current = bandwidths.select_bandwidth(x, rule, kern)
    match = f"rule '{rule}' ignores the weights"
    with pytest.warns(FutureWarning, match=match) as record:
        model = KDE(x).fit(kernel="epa", bw=rule, fft=False, weights=weights)
    # the warning points at the caller of fit
    assert record[0].filename == __file__
    npt.assert_allclose(model.bw, current, rtol=1e-15)
    with pytest.warns(FutureWarning, match=match) as record:
        res = kdensity(x, kernel="epa", bw=rule, weights=weights)
    assert record[0].filename == __file__
    npt.assert_allclose(res.bw, current, rtol=1e-15)

    weighted = bandwidths.select_bandwidth(x, rule, kern, weights=weights)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        # the weighted bandwidth passed explicitly
        model = KDE(x).fit(kernel="epa", bw=weighted, fft=False, weights=weights)
        npt.assert_allclose(model.bw, weighted, rtol=1e-15)
        # equal weights give exactly the bandwidth without weights
        for value in [1.0, 3.7]:
            model = KDE(x).fit(
                kernel="epa", bw=rule, fft=False, weights=np.full(60, value)
            )
            npt.assert_equal(model.bw, current)
        # the weights of the observations outside clip do not count
        weights = np.ones(60)
        weights[np.argmax(x)] = 5.0
        KDE(x).fit(
            kernel="epa", bw=rule, fft=False, weights=weights, clip=(-10, x.max())
        )


class TestKdeRefit:
    rs = np.random.RandomState(12345)
    data1 = rs.randn(100) * 100
    pdf = KDE(data1)
    pdf.fit()

    data2 = rs.randn(100) * 100
    pdf2 = KDE(data2)
    pdf2.fit()

    with pytest.warns(FutureWarning, match="icdf returns the sample quantiles"):
        icdf = pdf.icdf
    with pytest.warns(FutureWarning, match="icdf returns the sample quantiles"):
        icdf2 = pdf2.icdf
    assert not np.allclose(icdf[:10], icdf2[:10])
    for attr in ["cdf", "sf"]:
        assert not np.allclose(getattr(pdf, attr)[:10], getattr(pdf2, attr)[:10])


class TestNormConstant:
    def test_norm_constant_calculation(self):
        custom_gauss = kernels.CustomKernel(lambda x: np.exp(-(x**2) / 2.0))
        gauss_true_const = 0.3989422804014327
        npt.assert_almost_equal(gauss_true_const, custom_gauss.norm_const)


def test_kde_bw_positive():
    # GH 6679
    x = np.array(
        [
            4.59511985,
            4.59511985,
            4.59511985,
            4.59511985,
            4.59511985,
            4.59511985,
            4.59511985,
            4.59511985,
            4.59511985,
            4.59511985,
            5.67332327,
            6.19847872,
            7.43189192,
        ]
    )
    kde = KDE(x)
    kde.fit()
    assert kde.bw > 0


def test_fast_linbin_boundary_observations():
    # GH 9556: an observation at the upper grid boundary (li == M - 1) was
    # split onto gcnts[M], one past the end of the array, and observations
    # in the first two bins were dropped, so the counts did not sum to nobs.
    x = np.array([0.0, 0.3, 1.0])
    counts = fast_linbin(x, 0.0, 1.0, 5)
    npt.assert_allclose(counts, [1.0, 0.8, 0.2, 0.0, 1.0])

    rs = np.random.RandomState(12345)
    x = rs.standard_normal(200)
    counts = fast_linbin(x, x.min(), x.max(), 512)
    assert counts.shape == (512,)
    npt.assert_allclose(counts.sum(), 200)
    # linear binning preserves the first moment
    grid = np.linspace(x.min(), x.max(), 512)
    npt.assert_allclose(counts @ grid, x.sum())

    # observations outside [a, b] are dropped, or moved to the end points
    x = np.array([-1.0, 0.5, 2.0])
    npt.assert_allclose(fast_linbin(x, 0.0, 1.0, 5), [0.0, 0.0, 1.0, 0.0, 0.0])
    npt.assert_allclose(
        fast_linbin(x, 0.0, 1.0, 5, trunc=0), [1.0, 0.0, 1.0, 0.0, 1.0]
    )


def _fft_error_bound(support, bw):
    # kdensityfft bins the data linearly on max(gridsize, 512) points that
    # extend 4 bandwidths past both ends of the support, and interpolates
    # the density linearly onto the support. Each step errs by at most
    # delta**2 / 8 * max|f''| <= delta**2 / 8 * phi(0) / bw**3 for the
    # gaussian kernel, where delta is the spacing of the binning grid.
    nbin = max(len(support), 512)
    delta = (support[-1] - support[0] + 8 * bw) / (nbin - 1)
    return 2 * delta**2 / 8 * stats.norm.pdf(0) / bw**3


def test_kde_fft_cut_zero():
    # GH 9556: with cut=0 the largest observation sat exactly on the last
    # grid point; the FFT path wrote past the end of the bin counts and
    # dropped the smallest observation. With cut=0 the grid covers only the
    # range of the data, so the density integrates to the kernel mass of the
    # observations inside that range, not to 1.
    x = np.array([24.0, 43.0, 27.0, 15.0, 37.0, 8.82])
    kde = KDE(x)
    kde.fit(fft=True, cut=0)
    density, support = kde.density, kde.support
    npt.assert_allclose(support[[0, -1]], [x.min(), x.max()], rtol=1e-13)
    atol = _fft_error_bound(support, kde.bw)
    npt.assert_allclose(density, kde.evaluate(support), rtol=0, atol=atol)
    z = (x[:, None] - x) / kde.bw
    mass = np.mean(stats.norm.cdf(z.max(0)) - stats.norm.cdf(z.min(0)))
    # rtol for the trapezoidal rule, atol for the integral of the FFT error
    npt.assert_allclose(
        np.trapezoid(density, support),
        mass,
        rtol=1e-5,
        atol=atol * (support[-1] - support[0]),
    )


@pytest.mark.parametrize("gridsize", [64, 512, 4096])
@pytest.mark.parametrize("cut", [3, 1, 0])
def test_kdensityfft_direct_sum(cut, gridsize):
    # GH 2152: the FFT density differed from the kernel density estimate by
    # more than the binning error. It used the range of the grid as the
    # period of the transform, which made the bandwidth too large by
    # gridsize / (gridsize - 1), and it added the kernel mass past one end of
    # the grid at the other end, a large error for cut=1 and cut=0.
    rng = np.random.default_rng(2152)
    x = np.r_[rng.standard_normal(150), 4 + 0.5 * rng.standard_normal(50)]
    bw = 0.6
    kde = KDE(x).fit(bw=bw, gridsize=gridsize, cut=cut)
    support = kde.support
    assert len(support) == gridsize
    ends = [x.min() - cut * bw, x.max() + cut * bw]
    npt.assert_allclose(support[[0, -1]], ends, rtol=1e-13)
    exact = stats.norm.pdf((support[:, None] - x) / bw).mean(1) / bw
    npt.assert_allclose(kde.evaluate(support), exact, rtol=1e-13)
    atol = _fft_error_bound(support, bw)
    npt.assert_allclose(kde.density, exact, rtol=0, atol=atol)


def test_kdensityfft_nonnegative():
    # Between two clusters 100 bandwidths apart the density underflows to 0,
    # and the FFT leaves rounding errors of either sign there
    x = np.array([0.0, 0.5, 1.0, 100.0, 100.5, 101.0])
    res = kdensityfft(x, bw=0.5, gridsize=512)
    assert res.density.min() >= 0
    exact = stats.norm.pdf((res.grid[:, None] - x) / 0.5).mean(1) / 0.5
    atol = _fft_error_bound(res.grid, 0.5)
    npt.assert_allclose(res.density, exact, rtol=0, atol=atol)


# density(R_DENSITY_X, bw = 0.5, kernel = "gaussian", n = gridsize,
# cut = cut)$y in R 4.6.2, which bins and interpolates the same way. R's bw
# is the standard deviation of the kernel, which for the gaussian kernel is
# the bw of kdensityfft, and R's grid runs from min - cut * bw to
# max + cut * bw like kdensityfft's for a gridsize that is a power of 2.
# For gridsize 1024 the values are at the 0-based indices 0, 128, ..., 896,
# 1023.
R_DENSITY_X = np.array([-1.73, -1.21, -0.86, -0.52, -0.31, -0.07, 0.14, 0.38])
R_DENSITY_X = np.r_[R_DENSITY_X, [0.55, 0.92, 1.37, 2.08, 2.64, 3.15, 3.71]]
R_DENSITY = {
    (3, 16): np.array(
        """
        0.00060867171520544475 0.010034159572708997 0.053763716208466192
        0.12327940626154353 0.18971869046913697 0.25194177116272942
        0.2718311341824986 0.21888915366605513 0.14509117440440752
        0.11090941422915804 0.11677516176130556 0.12174925423283571
        0.10193990097121859 0.05028255289518304 0.0098070897891023197
        0.00060380272662537431
        """.split(),
        dtype=float,
    ),
    (0, 16): np.array(
        """
        0.099931449412915804 0.14419344903725537 0.18673192722700099
        0.22896835269884233 0.26287814068880738 0.27331684681524249
        0.25111872143793829 0.20497619879595647 0.15639004912207091
        0.12249597795096311 0.110255794171614 0.11397698344593325
        0.12064634213313467 0.12152356302758147 0.11180774691644604
        0.087245343798425523
        """.split(),
        dtype=float,
    ),
    (1, 1024): np.array(
        """
        0.040342196817099003 0.1374585471835964 0.23157219209462299
        0.27030897647492047 0.1792492735228142 0.11149769876659661
        0.12041600177598358 0.10867726386775764 0.038276241614887838
        """.split(),
        dtype=float,
    ),
}


@pytest.mark.parametrize("cut, gridsize", list(R_DENSITY))
def test_kdensityfft_r_density(cut, gridsize):
    res = kdensityfft(R_DENSITY_X, bw=0.5, gridsize=gridsize, cut=cut)
    ends = [R_DENSITY_X.min() - cut * 0.5, R_DENSITY_X.max() + cut * 0.5]
    npt.assert_allclose(res.grid[[0, -1]], ends, rtol=1e-13)
    idx = np.arange(gridsize) if gridsize == 16 else np.r_[0:1024:128, 1023]
    npt.assert_allclose(res.density[idx], R_DENSITY[cut, gridsize], rtol=1e-12)


def test_fit_self():
    rs = np.random.RandomState(38923801)
    x = rs.standard_normal(100)
    kde = KDE(x)
    assert isinstance(kde, KDE)
    assert isinstance(kde.fit(), KDE)


@pytest.mark.parametrize(
    "endog",
    [
        list(KEDD_X),
        tuple(KEDD_X),
        KEDD_X[:, None],
        pd.Series(KEDD_X, index=pd.date_range("2000-01-01", periods=15)),
        pd.DataFrame({"x": KEDD_X}),
    ],
    ids=["list", "tuple", "column", "series", "dataframe"],
)
@pytest.mark.parametrize("fft", [True, False])
def test_endog_types(endog, fft):
    expected = KDE(KEDD_X).fit(bw=0.6, fft=fft)
    kde = KDE(endog).fit(bw=0.6, fft=fft)
    assert isinstance(kde.endog, np.ndarray)
    assert kde.endog.shape == (15,)
    npt.assert_allclose(kde.support, expected.support, rtol=1e-13)
    npt.assert_allclose(kde.density, expected.density, rtol=1e-13)


def test_endog_integer():
    # integer data are converted to float
    x = np.array([3, 1, 4, 1, 5, 9, 2, 6, 5, 3, 5])
    kde = KDE(x).fit(bw=1.5, fft=False, gridsize=7)
    assert kde.endog.dtype == np.float64
    expected = stats.norm.pdf((kde.support[:, None] - x) / 1.5).mean(1) / 1.5
    npt.assert_allclose(kde.density, expected, rtol=1e-13)


class TestKDECustomBandwidth:
    decimal_density = 7

    @classmethod
    def setup_class(cls):
        cls.kde = KDE(Xi)
        cls.weights_200 = np.linspace(1, 100, 200)
        cls.weights_100 = np.linspace(1, 100, 100)

    def test_check_is_fit_ok_with_custom_bandwidth(self):
        def custom_bw(X, kern):
            return np.std(X) * len(X)

        kde = self.kde.fit(bw=custom_bw)
        assert isinstance(kde, KDE)

    def test_check_is_fit_ok_with_standard_custom_bandwidth(self):
        # Note, we are passing the function, not the string - this is intended
        kde = self.kde.fit(bw=bandwidths.bw_silverman)
        s1 = kde.support.copy()
        d1 = kde.density.copy()

        kde = self.kde.fit(bw="silverman")

        npt.assert_almost_equal(s1, kde.support, self.decimal_density)
        npt.assert_almost_equal(d1, kde.density, self.decimal_density)

    @pytest.mark.parametrize("fft", [True, False])
    def test_check_is_fit_ok_with_float_bandwidth(self, fft):
        # Note, we are passing the function, not the string - this is intended
        kde = self.kde.fit(bw=bandwidths.bw_silverman, fft=fft)
        s1 = kde.support.copy()
        d1 = kde.density.copy()

        kde = self.kde.fit(bw=kde.bw, fft=fft)

        npt.assert_almost_equal(s1, kde.support, self.decimal_density)
        npt.assert_almost_equal(d1, kde.density, self.decimal_density)


# bw.nrd0(KEDD_X) in R 4.6.2. It is Silverman's rule here, because the
# standard deviation of KEDD_X is smaller than both IQR / 1.34 (R) and
# IQR / 1.349 (statsmodels).
KEDD_BW_NRD0 = 0.81812054151717739


@pytest.mark.parametrize("fft", [True, False])
def test_bw_adjust_cut_gridsize(fft):
    kde = KDE(KEDD_X).fit(bw="Silverman", adjust=2, cut=1.5, fft=fft)
    assert kde.bw_method == "Silverman"
    bw = 2 * KEDD_BW_NRD0
    npt.assert_allclose(kde.bw, bw, rtol=1e-13)
    npt.assert_allclose(kde.kernel.h, kde.bw, rtol=1e-15)
    ends = [KEDD_X.min() - 1.5 * bw, KEDD_X.max() + 1.5 * bw]
    npt.assert_allclose(kde.support[[0, -1]], ends, rtol=1e-13)
    # default gridsize: max(nobs, 512) rounded up to a power of 2 with FFT,
    # max(nobs, 50) without
    assert len(kde.support) == (512 if fft else 50)
    delta = (ends[1] - ends[0]) / (len(kde.support) - 1)
    npt.assert_allclose(np.diff(kde.support), delta, rtol=1e-10)
    kde = KDE(Xi).fit(bw=0.3, fft=fft, gridsize=100)
    assert len(kde.support) == (128 if fft else 100)
    kde = KDE(np.r_[Xi, Xi, Xi]).fit(bw=0.3, fft=fft)
    assert len(kde.support) == (1024 if fft else 600)


@pytest.mark.parametrize("kernel", ["gau", "epa"])
def test_bw_callable(kernel):
    # the callable is given the data without the clipped observations and
    # the kernel instance
    seen = []

    def bw_func(x, kern):
        seen.append((x, kern))
        return 0.6

    clip = (-2.0, 2.0)
    kde = KDE(KEDD_X).fit(kernel=kernel, bw=bw_func, clip=clip, fft=kernel == "gau")
    keep = (KEDD_X > clip[0]) & (KEDD_X < clip[1])
    ((x, kern),) = seen
    npt.assert_allclose(np.sort(np.ravel(x)), KEDD_X[keep], rtol=1e-13)
    assert isinstance(kern, type(kde.kernel))
    assert kde.bw_method == "user-given"
    npt.assert_allclose(kde.bw, 0.6, rtol=1e-15)
    # the estimate is that of the kept observations
    expected = KDE(KEDD_X[keep]).fit(kernel=kernel, bw=0.6, fft=kernel == "gau")
    npt.assert_allclose(kde.support, expected.support, rtol=1e-13)
    npt.assert_allclose(kde.density, expected.density, rtol=1e-13)


@pytest.mark.parametrize("kernel", ALL_KERNELS)
def test_bw_normal_reference_kernel(kernel):
    # the normal reference bandwidth uses the constant of the kernel
    kde = KDE(KEDD_X).fit(kernel=kernel, fft=False)
    kern = kde.kernel
    const = 2 * (np.sqrt(np.pi) * kern.L2Norm / (12 * kern.kernel_var**2)) ** 0.2
    npt.assert_allclose(kde.bw, const * KEDD_BW_NRD0 / 0.9, rtol=1e-13)
    assert kde.bw_method == "normal_reference"


def test_gaussian_seventh_derivative():
    # The bound of the seventh derivative of the normal density in the error
    # bound of the interpolation in ppf is its largest absolute value,
    # rounded up
    z = np.linspace(0, 1, 1_000_001)
    he7 = z**7 - 21 * z**5 + 105 * z**3 - 105 * z
    largest = np.abs(he7 * stats.norm.pdf(z)).max()
    assert largest <= _GAUSSIAN_D7 <= 1.001 * largest


@pytest.mark.parametrize(
    "kernel, slope",
    list(_KERNEL_SLOPE.items()),
    ids=[kernel.__name__ for kernel in _KERNEL_SLOPE],
)
def test_kernel_slope(kernel, slope):
    # The bound of the slope of each kernel in the error bound of a Newton
    # step in ppf is its largest absolute value, rounded up
    kern = kernel()
    if kernel is kernels.Uniform:
        # exact: the density of the uniform kernel jumps
        npt.assert_equal(slope, np.inf)
        return
    half = 8.0 if kern.domain is None else kern.domain[1]
    grid = np.linspace(-half, half, 2_000_001)
    largest = np.abs(np.diff(kern(grid)) / np.diff(grid)).max()
    assert largest <= slope <= 1.001 * largest


@pytest.mark.parametrize("kernel", ["epa", "tri", "uni", "cos", "biw", "triw"])
def test_entropy_finite_domain_kernel(kernel):
    # Kernels with a bounded domain used to read the integration limits off
    # the KDE instead of the kernel, which has no such attribute. GH#9917
    kde = KDE(Xi).fit(kernel=kernel, fft=False, bw="silverman")

    # quad hits the subdivision limit at the kinks of the kernel, scipy dependent
    with warns_or_none(IntegrationWarning, match="The maximum number of subdivisions"):
        entropy = kde.entropy

    assert np.isfinite(entropy)


def test_entropy_infinite_domain_kernel():
    kde = KDE(Xi).fit(kernel="gau", fft=False, bw="silverman")

    assert np.isfinite(kde.entropy)


@pytest.mark.parametrize("location", [-1000.0, 0.0, 1000.0])
@pytest.mark.parametrize("bw", [1e-4, 2.0, 25.0])
@pytest.mark.parametrize("fft", [False, True])
def test_entropy_gaussian_closed_form(location, bw, fft):
    # Identical observations produce exactly N(location, bw**2), independently
    # of the grid used for fitting. Its entropy is (1 + log(2*pi*bw**2)) / 2.
    kde = KDE(np.full(10, location)).fit(kernel="gau", bw=bw, fft=fft)
    expected = (1 + np.log(2 * np.pi * bw**2)) / 2
    npt.assert_allclose(kde.entropy, expected, rtol=1e-8, atol=1e-8)


@pytest.mark.parametrize("weights", [None, [0.1, 0.2, 0.3, 0.4]])
def test_entropy_location_invariant(weights):
    sample = np.array([-1.0, -0.2, 0.7, 1.3])
    centered = KDE(sample).fit(kernel="gau", bw=0.4, fft=False, weights=weights)
    shifted = KDE(sample + 1000).fit(
        kernel="gau", bw=0.4, fft=False, weights=weights
    )
    # Integrate the explicit Gaussian mixture over a known interval containing
    # all but negligible normal tails, independently of the KDE integrand.
    def reference_integrand(x):
        density = np.average(stats.norm.pdf(x, loc=sample, scale=0.4), weights=weights)
        return -density * np.log(density)

    reference = integrate.quad(reference_integrand, sample.min() - 4, sample.max() + 4)[0]
    npt.assert_allclose(shifted.entropy, reference, rtol=1e-10, atol=1e-10)
    npt.assert_allclose(shifted.entropy, centered.entropy, rtol=1e-10, atol=1e-10)


@pytest.mark.parametrize("fft", [False, True])
@pytest.mark.parametrize("bw", [1e-4, 0.01])
def test_entropy_separated_gaussians(bw, fft):
    # With means 200 bandwidths apart (or more), overlap is negligible.
    # Entropy is the component entropy plus the binary mixing entropy.
    kde = KDE(np.array([-1.0, 1.0])).fit(bw=bw, fft=fft)
    expected = (1 + np.log(2 * np.pi * bw**2)) / 2 + np.log(2)
    npt.assert_allclose(kde.entropy, expected, rtol=1e-8, atol=1e-8)


@pytest.mark.parametrize("weights", [[1.0, 0.0], [0.2, 0.8]])
def test_entropy_separated_weighted_gaussians(weights):
    kde = KDE(np.array([0.0, 1000.0])).fit(bw=1.0, fft=False, weights=weights)
    positive = np.array(weights)[np.array(weights) > 0]
    expected = (1 + np.log(2 * np.pi)) / 2 - positive @ np.log(positive)
    npt.assert_allclose(kde.entropy, expected, rtol=1e-8, atol=1e-8)


@pytest.mark.parametrize("fft", [True, False])
def test_entropy_infinite_domain_kernel_does_not_depend_on_location(fft):
    # quad over (-inf, inf) missed a density far from 0 and returned ~0
    # GH#1313
    x = np.random.default_rng(0).normal(0, 7, size=5000)
    centred = KDE(x).fit(kernel="gau", fft=fft).entropy
    shifted = KDE(x + 100).fit(kernel="gau", fft=fft).entropy

    npt.assert_allclose(shifted, centred, rtol=1e-6)
    npt.assert_allclose(centred, 0.5 * np.log(2 * np.pi * np.e * 49), rtol=1e-2)


@pytest.mark.parametrize("fft", [True, False])
def test_entropy_infinite_domain_kernel_includes_the_tails(fft):
    # with a wide bandwidth most of the mass lies outside [min, max]; the
    # middle piece alone gives 0.266
    dens = KDE([0.0, 1.0]).fit(kernel="gau", bw=3.0, fft=fft)
    npt.assert_allclose(dens.entropy, 2.53125, rtol=1e-4)


@pytest.mark.parametrize("kernel", ["epa", "tri", "uni"])
def test_evaluate_outside_support(kernel):
    # GH 7195: for bounded-support kernels, evaluate() returned nan when an
    # evaluation point had no observation inside the kernel's support, and
    # a scalar nan for the *whole* array of points in that case instead of
    # per-point estimates. The density is zero where the kernel contributes
    # nothing, not nan.
    rng = np.random.RandomState(9876)
    x = rng.normal(size=100)
    dens = KDE(x).fit(kernel=kernel, bw="silverman", fft=False)
    h = dens.kernel.h

    outside = x.min() - 2.0 * h  # beyond the support of every observation
    inside = x.min() - 0.5 * h  # closest observation is within its support

    d_out = dens.evaluate(outside)
    assert not np.isnan(d_out).any()
    assert d_out[0] == 0.0

    pts = np.array([outside, inside, x.mean()])
    vals = dens.evaluate(pts)
    assert vals.shape == (3,)
    assert not np.isnan(vals).any()
    assert vals[0] == 0.0
    assert vals[2] > 0.0
    # vectorized evaluation must match point-by-point evaluation, which
    # already worked for individual in-support points
    loop_vals = np.array([dens.evaluate(pt)[0] for pt in pts])
    npt.assert_allclose(vals, loop_vals)


@pytest.mark.parametrize(
    "kernel, fft, weighted",
    [("gau", True, False), ("gau", False, True), ("epa", False, False)]
    + [("epa", False, True)],
)
def test_clip_methods(kernel, fft, weighted):
    # the methods used all observations and weights, also those that clip
    # dropped from the density, so evaluate did not match the density. A fit
    # with clip is the fit of the observations inside clip.
    rng = np.random.default_rng(7195)
    x = rng.standard_normal(40)
    weights = rng.uniform(1, 2, 40) if weighted else None
    # the bounds are observations, which clip drops
    clip = (np.sort(x)[5], np.sort(x)[-8])
    keep = (x > clip[0]) & (x < clip[1])
    assert keep.sum() == 26
    kwargs = {"kernel": kernel, "bw": 0.4, "fft": fft, "gridsize": 64}
    res = KDE(x).fit(weights=weights, clip=clip, **kwargs)
    kept_weights = None if weights is None else weights[keep]
    expected = KDE(x[keep]).fit(weights=kept_weights, **kwargs)
    npt.assert_allclose(res.endog, x, rtol=1e-13)
    npt.assert_allclose(res.support, expected.support, rtol=1e-13)
    npt.assert_allclose(res.density, expected.density, rtol=1e-13)
    points = np.linspace(-3, 3, 13)
    npt.assert_allclose(res.evaluate(points), expected.evaluate(points), rtol=1e-12)
    with pytest.warns(FutureWarning, match="icdf returns the sample quantiles"):
        res_icdf = res.icdf
    with pytest.warns(FutureWarning, match="icdf returns the sample quantiles"):
        expected_icdf = expected.icdf
    npt.assert_allclose(res_icdf, expected_icdf, rtol=1e-13)
    prob = np.linspace(0, 1, 11)
    npt.assert_allclose(res.ppf(prob), expected.ppf(prob), rtol=1e-12)
    # rtol for the adaptive quadrature in cdf and entropy; atol for sf, which
    # is close to 0 at the end of the grid
    npt.assert_allclose(res.cdf, expected.cdf, rtol=1e-10)
    npt.assert_allclose(res.sf, expected.sf, rtol=1e-10, atol=1e-12)
    if kernel == "gau":
        # the entropy of a bounded kernel hits the subdivision limit of quad
        npt.assert_allclose(res.entropy, expected.entropy, rtol=1e-10)


BOUNDED_KERNELS = ["epa", "tri", "uni", "biw", "triw", "tric", "cos", "cos2"]


@pytest.mark.parametrize("weighted", [False, True])
@pytest.mark.parametrize("kernel", BOUNDED_KERNELS)
def test_evaluate_bounded_kernels(kernel, weighted):
    # GH 7195: all kernels with a bounded support, with and without weights
    rng = np.random.default_rng(9876)
    x = rng.normal(size=50)
    weights = rng.uniform(0.5, 2.0, size=50) if weighted else None
    bw = bandwidths.bw_silverman(x)
    dens = KDE(x).fit(kernel=kernel, bw=bw, fft=False, weights=weights)
    h = dens.kernel.h
    lo, hi = dens.kernel.domain

    pts = np.array(
        [
            x.min() + lo * h - 2.0 * h,  # outside, left
            x.min() + 0.5 * lo * h,  # inside the support of the smallest obs
            x.mean(),
            x.max() + hi * h + 2.0 * h,  # outside, right
        ]
    )
    vals = dens.evaluate(pts)
    assert vals.shape == (4,)
    assert not np.isnan(vals).any()
    assert vals[0] == 0.0
    assert vals[3] == 0.0
    assert vals[1] > 0.0
    assert vals[2] > 0.0

    # brute force sum of the kernel over the observations in the support
    w = np.full(50, 1 / 50) if weights is None else weights / weights.sum()
    u = (x[:, None] - pts[None, :]) / h
    in_support = (u >= lo) & (u <= hi)
    shape = dens.kernel(np.clip(u, lo, hi))
    expected = (np.where(in_support, shape, 0.0) * w[:, None]).sum(axis=0) / h
    npt.assert_allclose(vals, expected, rtol=1e-12)

    # list input, and a length 1 array, keep one density per point
    npt.assert_allclose(dens.evaluate(list(pts)), vals)
    assert dens.evaluate(pts[:1]).shape == (1,)
    assert dens.evaluate(float(pts[0])).shape == (1,)


def test_kernel_density_list_weights():
    # weights set directly on a KDE kernel can be a list
    x = np.array([-0.3, 0.1, 0.8])
    pts = np.array([-5.0, 0.0, 0.5])
    weights = [0.2, 0.3, 0.5]
    kern = kernels.Epanechnikov(h=0.7)
    kern.weights = np.array(weights)
    expected = kern.density(x, pts)
    kern.weights = weights
    npt.assert_allclose(kern.density(x, pts), expected)
    npt.assert_allclose(kern.density(x, 0.5), expected[2:])


@pytest.mark.parametrize("shape", ["column", "DataFrame"])
def test_weights_single_column(shape):
    # weights in one column gave a (gridsize, 1) density, and evaluate
    # returned an (nobs, npoints) array of wrong values
    rng = np.random.default_rng(11)
    x = rng.standard_normal(30)
    w = rng.uniform(1, 2, 30)
    wcol = w[:, None] if shape == "column" else pd.DataFrame({"w": w})
    points = np.linspace(-2, 2, 5)
    expected = KDE(x).fit(weights=w, fft=False, bw=0.5, gridsize=20)
    res = KDE(x).fit(weights=wcol, fft=False, bw=0.5, gridsize=20)
    assert res.density.shape == (20,)
    npt.assert_allclose(res.density, expected.density, rtol=1e-13)
    npt.assert_allclose(res.evaluate(points), expected.evaluate(points), rtol=1e-13)
    npt.assert_allclose(res.cdf, expected.cdf, rtol=1e-13)
    density, grid, _ = kdensity(x, weights=wcol, bw=0.5, gridsize=20)
    assert density.shape == (20,)
    npt.assert_allclose(density, expected.density, rtol=1e-13)
    npt.assert_allclose(grid, expected.support, rtol=1e-13)


def test_weights_two_columns():
    x = np.random.default_rng(11).standard_normal(30)
    w = np.ones((30, 2))
    with pytest.raises(ValueError, match="weights"):
        KDE(x).fit(weights=w, fft=False)
    with pytest.raises(ValueError, match="weights"):
        kdensity(x, weights=w)


@pytest.mark.parametrize("weighted", [False, True])
@pytest.mark.parametrize("location", [0.0, 100.0])
@pytest.mark.parametrize("kernel", BOUNDED_KERNELS)
def test_cdf_entropy_bounded_kernels(kernel, location, weighted):
    # cdf and entropy integrate the density over the kernel domain in the units
    # of the data, not of the kernel
    rng = np.random.default_rng(1234)
    nobs = 15
    x = rng.normal(size=nobs) + location
    weights = rng.uniform(0.5, 2.0, size=nobs) if weighted else None
    w = np.full(nobs, 1 / nobs) if weights is None else weights / weights.sum()
    bw = bandwidths.bw_silverman(x)
    dens = KDE(x).fit(kernel=kernel, bw=bw, fft=False, weights=weights, gridsize=64)
    kern = dens.kernel
    h = kern.h
    lo, hi = kern.domain

    cdf = dens.cdf
    assert np.all(np.isfinite(cdf))
    assert np.all(np.diff(cdf) >= -1e-10)
    npt.assert_allclose(cdf[0], 0.0, atol=1e-10)
    npt.assert_allclose(cdf[-1], 1.0, atol=1e-6)
    npt.assert_allclose(dens.sf, 1 - cdf)

    # the cdf of the mixture of the integrated kernel shapes
    def kernel_cdf(u):
        u = min(max(u, lo), hi)
        return integrate.quad(lambda t: kern(np.asarray(t)), lo, u)[0]

    for j in range(0, 64, 9):
        u = (dens.support[j] - x) / h
        expected = np.dot(w, [kernel_cdf(ui) for ui in u])
        npt.assert_allclose(cdf[j], expected, atol=1e-6)

    # integrate smooth pieces between the kinks of the density
    breaks = np.unique(np.r_[x + lo * h, x, x + hi * h])

    def entr(t):
        pdf = dens.evaluate(t)[0]
        return pdf * np.log(pdf + 1e-12)

    expected = -sum(
        integrate.quad(entr, a, b)[0] for a, b in pairwise(breaks)
    )
    # quad hits the subdivision limit at the kinks of the kernel, scipy dependent
    with warns_or_none(IntegrationWarning, match="The maximum number of subdivisions"):
        entropy = dens.entropy
    assert np.isfinite(entropy)
    npt.assert_allclose(entropy, expected, rtol=1e-3)


@pytest.mark.parametrize(
    "fft, weighted", [(True, False), (False, False), (False, True)]
)
def test_cdf_sf_cumhazard_gaussian(fft, weighted):
    # closed form: the cdf of the gaussian kernel estimate is the (weighted)
    # mean of the normal cdfs centred at the observations, also with fft
    rng = np.random.default_rng(3400)
    weights = rng.uniform(0.5, 2.0, size=15) if weighted else None
    kde = KDE(KEDD_X).fit(bw=0.6, fft=fft, weights=weights, gridsize=64)
    w = np.full(15, 1 / 15) if weights is None else weights / weights.sum()
    z = (kde.support[:, None] - KEDD_X[None, :]) / 0.6
    cdf = stats.norm.cdf(z) @ w
    sf = stats.norm.sf(z) @ w
    # quad integrates the density between grid points to an absolute error
    # below 1.5e-8 (its default epsabs); the cdf is a cumulative sum of them
    npt.assert_allclose(kde.cdf, cdf, rtol=1e-7, atol=1e-8)
    npt.assert_allclose(kde.sf, sf, rtol=1e-7, atol=1e-8)
    # the cumulative hazard is -log(sf), so the absolute error of sf, divided
    # by sf, is the absolute error of the cumulative hazard
    npt.assert_allclose(kde.cumhazard, -np.log(sf), rtol=1e-7, atol=1e-8 / sf.min())
    npt.assert_allclose(kde.cumhazard, -np.log(kde.sf), rtol=1e-13)


def test_kdensityfft_big_endian_input():
    # https://github.com/statsmodels/statsmodels/issues/10770
    x = np.array([-1.5, -0.5, 0.0, 0.5, 1.5], dtype=">f8")
    native = kdensityfft(x.astype(np.float64), result_object=True)
    big_endian = kdensityfft(x, result_object=True)
    npt.assert_allclose(big_endian.density, native.density)
    assert big_endian.bw == native.bw


@pytest.mark.parametrize("func", [kdensity, kdensityfft])
def test_kdensity_result_object_default(func):
    # retgrid=True (the default) yields a KDEResult with the same length and
    # contents as the legacy (density, grid, bw) tuple, so it is adopted
    # without a warning.
    with warnings.catch_warnings():
        warnings.filterwarnings("error", category=FutureWarning)
        res = func(Xi)
    assert isinstance(res, KDEResult)
    assert len(res) == 3

    # retgrid=False does change shape, so that path still warns.
    with pytest.warns(FutureWarning, match="result_object"):
        res = func(Xi, retgrid=False)
    assert not isinstance(res, KDEResult)
    assert len(res) == 2


@pytest.mark.parametrize("func", [kdensity, kdensityfft])
def test_kdensity_result_object_true(func):
    with warnings.catch_warnings():
        warnings.filterwarnings("error", category=FutureWarning)
        res = func(Xi, result_object=True)
    assert isinstance(res, KDEResult)
    assert res.grid is not None
    assert res[0] is res.density
    assert res[1] is res.grid
    assert res[2] == res.bw

    with warnings.catch_warnings():
        warnings.filterwarnings("error", category=FutureWarning)
        res = func(Xi, retgrid=False, result_object=True)
    assert isinstance(res, KDEResult)
    # The grid is computed regardless of retgrid, so it is reported rather
    # than None-filled.
    assert res.grid is not None


def test_kde_univariate_negative_bw_raises():
    # a negative bandwidth was previously accepted silently and produced
    # negative densities from evaluate()
    rng = np.random.RandomState(0)
    x = rng.normal(size=50)
    with pytest.raises(ValueError, match="bw must be positive"):
        KDE(x).fit(bw=-0.5)
    with pytest.raises(ValueError, match="bw must be positive"):
        KDE(x).fit(bw=0)
    dens = KDE(x).fit(bw=0.3).evaluate([0.0])
    assert dens[0] > 0


@pytest.mark.parametrize(
    "kernel", ["biw", "cos", "cos2", "epa", "tri", "tric", "triw", "uni"]
)
def test_kdensityfft_kernel_deprecated(kernel):
    # The kernel only selects the bandwidth; the density stays gaussian
    kern = kernel_switch[kernel]()
    bw = bandwidths.select_bandwidth(Xi, "normal_reference", kern)
    expected = kdensityfft(Xi, bw=bw)
    with pytest.warns(FutureWarning, match="only implements the Gaussian"):
        res = kdensityfft(Xi, kernel=kernel)
    npt.assert_allclose(res.bw, bw, rtol=1e-15)
    npt.assert_allclose(res.grid, expected.grid, rtol=1e-15)
    npt.assert_allclose(res.density, expected.density, rtol=1e-15)


@pytest.mark.parametrize("weights", [np.ones(len(Xi)), np.linspace(1, 2, 3)])
def test_kdensityfft_weights_deprecated(weights):
    # weights are ignored, also when their length does not match x
    expected = kdensityfft(Xi)
    with pytest.warns(FutureWarning, match="does not implement weights"):
        res = kdensityfft(Xi, weights=weights)
    npt.assert_allclose(res.bw, expected.bw, rtol=1e-15)
    npt.assert_allclose(res.density, expected.density, rtol=1e-15)


def test_kdensityfft_kernel_validation():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        kdensityfft(Xi, kernel="gau")
    with pytest.raises(TypeError, match="kernel must be a str"):
        kdensityfft(Xi, kernel=None)
    with pytest.raises(KeyError):
        kdensityfft(Xi, kernel="GAU")


@pytest.mark.parametrize("dtype", [np.int64, np.float32, ">f8", "<f8"])
def test_kdensityfft_dtype(dtype):
    # GH 10770: fast_linbin only takes native float64
    x = np.random.default_rng(10770).integers(-5, 6, 100).astype(dtype)
    density, grid, bw = kdensityfft(x)
    expected = kdensityfft(x.astype(np.float64))
    npt.assert_allclose(density, expected[0], rtol=1e-12)
    npt.assert_allclose(grid, expected[1], rtol=1e-12)
    assert bw == expected[2]


@pytest.mark.parametrize("gridsize", [20, 32, 33, 100.0])
def test_kdensityfft_gridsize(gridsize):
    # the gridsize is rounded up to the next power of 2
    m = int(2 ** np.ceil(np.log2(gridsize)))
    res = kdensityfft(KEDD_X, bw=0.6, gridsize=gridsize, cut=2)
    expected = kdensityfft(KEDD_X, bw=0.6, gridsize=m, cut=2)
    grid = np.linspace(KEDD_X.min() - 1.2, KEDD_X.max() + 1.2, m)
    npt.assert_allclose(res.grid, grid, rtol=1e-13)
    npt.assert_allclose(expected.grid, grid, rtol=1e-13)
    npt.assert_allclose(res.density, expected.density, rtol=1e-13)
    npt.assert_allclose(res.bw, 0.6, rtol=1e-15)


@pytest.mark.filterwarnings("ignore:the matrix subclass:PendingDeprecationWarning")
@pytest.mark.parametrize("shape", ["row", "column"])
def test_kdensityfft_matrix(shape):
    # np.matrix input worked before the conversion in #10795 kept subclasses
    x = np.random.default_rng(10770).standard_normal(100)
    xm = np.matrix(x) if shape == "row" else np.matrix(x).T
    density, grid, bw = kdensityfft(xm)
    expected = kdensityfft(x)
    npt.assert_allclose(density, expected[0], rtol=1e-12)
    npt.assert_allclose(grid, expected[1], rtol=1e-12)
    assert bw == expected[2]


# Labelled weights. The weights of fit are paired with the observations of
# endog by position, with a LabelMatchingWarning where matching their index
# to the index of endog changes the result, and matched with the option
# future.match_labels on.
LABEL_INDEX = pd.Index([f"r{i}" for i in range(30)])
LABEL_PERM = np.random.default_rng(1221).permutation(30)


def _kde_label_density(endog, weights):
    kde = KDE(endog).fit(weights=weights, fft=False, bw=0.5, gridsize=40)
    return np.r_[kde.density, kde.evaluate([-1.0, 0.0, 1.5])]


def _kde_label_data():
    rng = np.random.default_rng(20261221)
    return rng.standard_normal(30), rng.uniform(0.2, 2.0, 30)


@pytest.mark.parametrize("default", [False, True], ids=["labels", "default index"])
def test_weights_labels_reordered(default):
    endog, weights = _kde_label_data()
    index = None if default else LABEL_INDEX
    s_endog = pd.Series(endog, index=index)
    s_weights = pd.Series(weights, index=index).iloc[LABEL_PERM]
    positional = _kde_label_density(endog, weights[LABEL_PERM])
    with pytest.warns(LabelMatchingWarning, match="KDEUnivariate.fit pairs") as rec:
        actual = _kde_label_density(s_endog, s_weights)
    found = [w for w in rec if issubclass(w.category, LabelMatchingWarning)]
    assert [w.filename for w in found] == [__file__]
    npt.assert_allclose(actual, positional, rtol=1e-12)
    expected = _kde_label_density(endog, weights)
    with option_context("future.match_labels", True):
        actual = _kde_label_density(s_endog, s_weights)
    npt.assert_allclose(actual, expected, rtol=1e-12)
    assert not np.allclose(positional, expected)


def test_weights_labels_different():
    endog, weights = _kde_label_data()
    s_endog = pd.Series(endog, index=LABEL_INDEX)
    s_weights = pd.Series(weights, index=[f"s{i}" for i in range(30)])
    with pytest.warns(LabelMatchingWarning, match="different labels"):
        actual = _kde_label_density(s_endog, s_weights)
    npt.assert_allclose(actual, _kde_label_density(endog, weights), rtol=1e-12)
    with option_context("future.match_labels", True):
        with pytest.raises(ValueError, match="different labels"):
            _kde_label_density(s_endog, s_weights)


@pytest.mark.parametrize("option", [False, True])
@pytest.mark.parametrize(
    "case", ["identical", "default index", "array", "endog array"]
)
def test_weights_labels_unchanged(case, option):
    endog, weights = _kde_label_data()
    s_endog = pd.Series(endog, index=LABEL_INDEX)
    s_weights = pd.Series(weights, index=LABEL_INDEX)
    if case == "default index":
        s_weights = pd.Series(weights)
    elif case == "array":
        s_weights = weights
    elif case == "endog array":
        s_endog, s_weights = endog, s_weights.iloc[LABEL_PERM]
        weights = weights[LABEL_PERM]
    with option_context("future.match_labels", option), warnings.catch_warnings():
        warnings.simplefilter("error", LabelMatchingWarning)
        actual = _kde_label_density(s_endog, s_weights)
    npt.assert_allclose(actual, _kde_label_density(endog, weights), rtol=1e-12)


@pytest.mark.parametrize("fft", [False, True])
def test_clip_column_deprecated(fft):
    expected = KDE(KEDD_X).fit(bw=0.6, fft=fft, clip=(-1.12, 1.95))
    with pytest.warns(FutureWarning, match="A column of two bounds as clip"):
        res = KDE(KEDD_X).fit(bw=0.6, fft=fft, clip=np.array([[-1.12], [1.95]]))
    npt.assert_allclose(res.density, expected.density, rtol=1e-12)
    npt.assert_allclose(res.support, expected.support, rtol=1e-12)
    npt.assert_allclose(res.evaluate(0.3), expected.evaluate(0.3), rtol=1e-12)


@pytest.mark.parametrize("clip", [(-1, 1, 5), [[-1, 1]], [1.0]])
def test_clip_not_a_pair(clip):
    # 0.15.0 read only the first two of more bounds, which is not what was asked
    with pytest.raises(ValueError, match="clip"):
        KDE(KEDD_X).fit(clip=clip)
