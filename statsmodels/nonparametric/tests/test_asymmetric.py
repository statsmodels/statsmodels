"""
Created on Mon Mar  8 16:18:21 2021

Author: Josef Perktold
License: BSD-3

"""

from decimal import Decimal
import warnings

import numpy as np
from numpy.testing import assert_allclose, assert_array_less, assert_equal
import pandas as pd
import pytest
from scipy import integrate, special, stats

import statsmodels.nonparametric.kernels_asymmetric as kern
from statsmodels.nonparametric.tests.results.r_results import NONPARAMETRIC

kernels_rplus = [
    ("gamma", 0.1),
    ("gamma2", 0.1),
    ("invgamma", 0.02),
    ("invgauss", 0.01),
    ("recipinvgauss", 0.1),
    ("bs", 0.1),
    ("lognorm", 0.01),
    ("weibull", 0.1),
]

kernels_unit = [
    ("beta", 0.005),
    ("beta2", 0.005),
]


class CheckKernels:

    def test_kernels(self, case):
        name, bw = case

        rvs = self.rvs
        x_plot = self.x_plot

        kde = []
        kce = []
        for xi in x_plot:
            kde.append(kern.pdf_kernel_asym(xi, rvs, bw, name))
            kce.append(kern.cdf_kernel_asym(xi, rvs, bw, name))

        kde = np.asarray(kde)
        kce = np.asarray(kce)

        # average mean squared error
        amse = ((kde - self.pdf_dgp) ** 2).mean()
        assert_array_less(amse, self.amse_pdf)
        amse = ((kce - self.cdf_dgp) ** 2).mean()
        assert_array_less(amse, self.amse_cdf)

    def test_kernels_vectorized(self, case):
        name, bw = case

        rvs = self.rvs
        x_plot = self.x_plot

        kde = []
        kce = []
        for xi in x_plot:
            kde.append(kern.pdf_kernel_asym(xi, rvs, bw, name))
            kce.append(kern.cdf_kernel_asym(xi, rvs, bw, name))

        kde = np.asarray(kde)
        kce = np.asarray(kce)

        kde1 = kern.pdf_kernel_asym(x_plot, rvs, bw, name)
        kce1 = kern.cdf_kernel_asym(x_plot, rvs, bw, name)

        assert_allclose(kde1, kde, rtol=1e-12)
        assert_allclose(kce1, kce, rtol=1e-12)

    def test_kernels_weights(self, case):
        name, bw = case
        rvs = self.rvs
        x = self.x_plot

        kde2 = kern.pdf_kernel_asym(x, rvs, bw, name)
        kce2 = kern.cdf_kernel_asym(x, rvs, bw, name)

        n = len(rvs)
        w = np.ones(n) / n
        kde1 = kern.pdf_kernel_asym(x, rvs, bw, name, weights=w)
        kce1 = kern.cdf_kernel_asym(x, rvs, bw, name, weights=w)

        assert_allclose(kde1, kde2, rtol=1e-12)
        assert_allclose(kce1, kce2, rtol=1e-12)

        # weights that do not add to 1 are valid, but do not produce pdf, cdf
        # they will be normalized after statsmodels 0.18 is released
        n = len(rvs)
        w = np.ones(n) / n * 2
        with pytest.warns(FutureWarning, match="divided by their sum"):
            kde1 = kern.pdf_kernel_asym(x, rvs, bw, name, weights=w)
        with pytest.warns(FutureWarning, match="divided by their sum"):
            kce1 = kern.cdf_kernel_asym(x, rvs, bw, name, weights=w)

        assert_allclose(kde1, kde2 * 2, rtol=1e-12)
        assert_allclose(kce1, kce2 * 2, rtol=1e-12)


class TestKernelsRplus(CheckKernels):

    @classmethod
    def setup_class(cls):
        b = 2
        scale = 1.5
        rs = np.random.RandomState(1)
        nobs = 1000
        distr0 = stats.gamma(b, scale=scale)
        rvs = distr0.rvs(size=nobs, random_state=rs)
        x_plot = np.linspace(0.5, 16, 51) + 1e-13

        cls.rvs = rvs
        cls.x_plot = x_plot
        cls.pdf_dgp = distr0.pdf(x_plot)
        cls.cdf_dgp = distr0.cdf(x_plot)
        cls.amse_pdf = 1e-4  # tol for average mean squared error
        cls.amse_cdf = 5e-4

    @pytest.mark.parametrize("case", kernels_rplus)
    def test_kernels(self, case):
        super().test_kernels(case)

    @pytest.mark.parametrize("case", kernels_rplus)
    def test_kernels_vectorized(self, case):
        super().test_kernels_vectorized(case)

    @pytest.mark.parametrize("case", kernels_rplus)
    def test_kernels_weights(self, case):
        super().test_kernels_weights(case)


class TestKernelsUnit(CheckKernels):

    @classmethod
    def setup_class(cls):
        rs = np.random.RandomState(43784319)
        nobs = 1000
        distr0 = stats.beta(2, 3)
        rvs = distr0.rvs(size=nobs, random_state=rs)
        # Runtime warning if x_plot includes 0
        x_plot = np.linspace(1e-10, 1, 51)

        cls.rvs = rvs
        cls.x_plot = x_plot
        cls.pdf_dgp = distr0.pdf(x_plot)
        cls.cdf_dgp = distr0.cdf(x_plot)
        cls.amse_pdf = 0.02
        cls.amse_cdf = 5e-3

    @pytest.mark.parametrize("case", kernels_unit)
    def test_kernels(self, case):
        super().test_kernels(case)

    @pytest.mark.parametrize("case", kernels_unit)
    def test_kernels_vectorized(self, case):
        super().test_kernels_vectorized(case)

    @pytest.mark.parametrize("case", kernels_unit)
    def test_kernels_weights(self, case):
        super().test_kernels_weights(case)


# Closed forms of the kernels, written from the formulas in the references
# with numpy and scipy.special, independently of the scipy.stats
# distributions that kernels_asymmetric uses. Each returns the kernel density
# and the kernel survival function at the sample points t, for the
# evaluation point x and the bandwidth b.


def _rho_beta(z, b):
    # boundary shape of the modified beta kernel of Chen (1999)
    return 2 * b**2 + 2.5 - np.sqrt(4 * b**4 + 6 * b**2 + 2.25 - z**2 - z / b)


def _beta_parts(p, q, t):
    log_pdf = (p - 1) * np.log(t) + (q - 1) * np.log1p(-t) - special.betaln(p, q)
    return np.exp(log_pdf), special.betaincc(p, q, t)


def _gamma_parts(a, scale, t):
    log_pdf = (a - 1) * np.log(t) - t / scale - a * np.log(scale) - special.gammaln(a)
    return np.exp(log_pdf), special.gammaincc(a, t / scale)


def _invgauss_cdf_sf(t, m, lam):
    # cdf and sf of the inverse Gaussian distribution with mean m and shape lam
    r = np.sqrt(lam / t)
    second = np.exp(2 * lam / m + special.log_ndtr(-r * (t / m + 1)))
    cdf = special.ndtr(r * (t / m - 1)) + second
    sf = special.ndtr(-r * (t / m - 1)) - second
    return cdf, sf


def _ref_beta(x, t, b):
    # Chen (1999): Beta(x / b + 1, (1 - x) / b + 1)
    return _beta_parts(x / b + 1, (1 - x) / b + 1, t)


def _ref_beta2(x, t, b):
    # Chen (1999), modified kernel: Beta(x / b, (1 - x) / b) in the interior
    if x < 2 * b:
        return _beta_parts(_rho_beta(x, b), (1 - x) / b, t)
    elif x > 1 - 2 * b:
        return _beta_parts(x / b, _rho_beta(1 - x, b), t)
    return _beta_parts(x / b, (1 - x) / b, t)


def _ref_gamma(x, t, b):
    # Chen (2000): Gamma(x / b + 1, scale=b)
    return _gamma_parts(x / b + 1, b, t)


def _ref_gamma2(x, t, b):
    # Chen (2000), modified kernel, for x >= 2 b: Gamma(x / b, scale=b)
    return _gamma_parts(x / b, b, t)


def _ref_invgamma(x, t, b):
    # Micheaux and Ouimet (2020): inverse gamma with shape 1 / b + 1 and
    # scale x / b, whose mean is x
    a, theta = 1 / b + 1, x / b
    log_pdf = a * np.log(theta) - special.gammaln(a) - (a + 1) * np.log(t) - theta / t
    return np.exp(log_pdf), special.gammainc(a, theta / t)


def _ref_invgauss(x, t, b):
    # Scaillet (2004): IG(x, 1 / b), mean x and shape 1 / b
    pdf = np.exp(-(t / x - 2 + x / t) / (2 * b * x)) / np.sqrt(2 * np.pi * b * t**3)
    return pdf, _invgauss_cdf_sf(t, x, 1 / b)[1]


def _ref_recipinvgauss(x, t, b):
    # Scaillet (2004): RIG(1 / (x - b), 1 / b), the distribution of 1 / Y for
    # Y inverse Gaussian with mean 1 / (x - b) and shape 1 / b
    c = x - b
    pdf = np.exp(-c / (2 * b) * (t / c - 2 + c / t)) / np.sqrt(2 * np.pi * b * t)
    return pdf, _invgauss_cdf_sf(1 / t, 1 / c, 1 / b)[0]


def _ref_bs(x, t, b):
    # Birnbaum-Saunders with shape b and scale x, as in Mombeni et al. (2019);
    # Jin and Kawczak (2003) write the shape as the square root of their b
    z = (np.sqrt(t / x) - np.sqrt(x / t)) / b
    pdf = (
        (np.sqrt(1 / (x * t)) + np.sqrt(x / t**3))
        / (2 * b * np.sqrt(2 * np.pi))
        * np.exp(-(z**2) / 2)
    )
    return pdf, special.ndtr(-z)


def _ref_lognorm(x, t, b):
    # Jin and Kawczak (2003): lognormal, log t has mean log x and variance
    # 4 log(1 + b)
    sigma = np.sqrt(4 * np.log1p(b))
    z = (np.log(t) - np.log(x)) / sigma
    return np.exp(-(z**2) / 2) / (t * sigma * np.sqrt(2 * np.pi)), special.ndtr(-z)


def _ref_weibull(x, t, b):
    # Mombeni et al. (2019): Weibull with shape 1 / b and scale
    # x / Gamma(1 + b), whose mean is x
    k, lam = 1 / b, x / special.gamma(1 + b)
    u = (t / lam) ** k
    return k / lam * (t / lam) ** (k - 1) * np.exp(-u), np.exp(-u)


_REF_KERNELS = {
    "beta": _ref_beta,
    "beta2": _ref_beta2,
    "bs": _ref_bs,
    "gamma": _ref_gamma,
    "gamma2": _ref_gamma2,
    "invgamma": _ref_invgamma,
    "invgauss": _ref_invgauss,
    "lognorm": _ref_lognorm,
    "recipinvgauss": _ref_recipinvgauss,
    "weibull": _ref_weibull,
}


def test_kernel_names():
    # the kernel names documented in pdf_kernel_asym and cdf_kernel_asym
    assert sorted(kern.kernel_dict_pdf) == sorted(_REF_KERNELS)
    assert sorted(kern.kernel_dict_cdf) == sorted(_REF_KERNELS)


@pytest.mark.parametrize("kind", ["pdf", "cdf"])
@pytest.mark.parametrize("bw_size", ["small", "large"])
@pytest.mark.parametrize("kernel", sorted(_REF_KERNELS))
def test_kernel_closed_form(kind, kernel, bw_size):
    # the pdf estimate is the mean of the kernel density at the sample points,
    # the cdf estimate the mean of the kernel survival function
    rng = np.random.default_rng(20261212)
    if kernel.startswith("beta"):
        sample = rng.beta(2, 5, size=50)
        bw = {"small": 0.05, "large": 0.2}[bw_size]
        # the endpoints, both boundary regions of beta2 and the interior
        x = np.array([0.0, 0.03, 0.08, 0.3, 0.5, 0.75, 0.95, 1.0])
    else:
        sample = rng.gamma(2.0, scale=1.5, size=50)
        bw = {"small": 0.1, "large": 0.4}[bw_size]
        x = np.array([0.5, 1.0, 2.5, 6.0])
        if kernel == "gamma":
            # Chen's first gamma kernel is defined at and near 0
            x = np.r_[0.0, 0.05, 0.15, x]
        elif kernel == "gamma2":
            # the region x >= 2 * bw of the modified gamma kernel
            x = x[x >= 2 * bw]
    column = 0 if kind == "pdf" else 1
    ref = _REF_KERNELS[kernel]
    expected = np.array([ref(xi, sample, bw)[column].mean() for xi in x])
    result = _asym_estimate(kind, x, sample, bw, kernel)
    assert result.dtype == np.float64
    assert_allclose(result, expected, rtol=1e-11)
    # scalar x, which the kernels with boundary regions handle separately
    for xi, expected_i in zip(x, expected, strict=True):
        result = _asym_estimate(kind, xi, sample, bw, kernel)
        assert np.ndim(result) == 0
        assert_allclose(result, expected_i, rtol=1e-11)


# Density estimates at x with the sample below, from R (Ake 1.0.2 and
# bde 1.0.1.1), the kernel averaged over the sample:
#   su <- c(0.05, 0.12, 0.2, 0.27, 0.33, 0.41, 0.5, 0.58, 0.71, 0.9)
#   sr <- c(0.3, 0.7, 1.1, 1.6, 2.2, 2.9, 3.5, 4.4, 5.8, 8.1)
# beta: bde::density(chen99Kernel(su, b = 0.05, dataPointsCache = x), x)
#   (sapply(x, function(x) mean(Ake::kef(x, su, 0.05, "continuous", "BE")))
#   agrees to 1e-14)
# beta2: the same with chen99Kernel(..., modified = TRUE)
# gamma: sapply(x, function(x) mean(Ake::kef(x, sr, 0.1, "continuous", "GA")))
# gamma2, x >= 2 * 0.1: Ake's gamma kernel at x - 0.1 is Gamma(x / 0.1, 0.1)
# lognorm: Ake's "LN" kernel is the lognormal with meanlog log(x') + h^2 and
#   sdlog h; with h = sqrt(4 * log(1.1)) and x' = x * exp(-h^2) it is the
#   lognormal kernel with bw = 0.1, meanlog log(x) and variance 4 * log(1.1)
# recipinvgauss: Ake's "RIG" kernel has sqrt(x'^2 + x' h) where Scaillet's
#   kernel has x - b; x' = (sqrt(b^2 + 4 * (x - b)^2) - b) / 2 and h = b = 0.1
_R_SAMPLE_UNIT = np.array([0.05, 0.12, 0.2, 0.27, 0.33, 0.41, 0.5, 0.58, 0.71, 0.9])
_R_SAMPLE_RPLUS = np.array([0.3, 0.7, 1.1, 1.6, 2.2, 2.9, 3.5, 4.4, 5.8, 8.1])
_R_PDF_REFERENCE = {
    "beta": (
        0.05,
        [0.0, 0.02, 0.1, 0.35, 0.6, 0.97, 1.0],
        [
            0.94454696812364136,
            1.2113516203745665,
            1.3976127092608919,
            1.3258155940087979,
            0.95033457849425318,
            0.47320774880773325,
            0.25757727828964833,
        ],
    ),
    "beta2": (
        0.05,
        [0.0, 0.02, 0.1, 0.35, 0.6, 0.97, 1.0],
        [
            0.96595385194406735,
            1.076029451312037,
            1.3943431191322906,
            1.3385327612462563,
            0.92723697152657691,
            0.36025996179583031,
            0.27322320563014324,
        ],
    ),
    "gamma": (
        0.1,
        [0.0, 0.05, 0.15, 0.5, 1.0, 2.5, 6.0],
        [
            0.050715764848585254,
            0.10008970282522418,
            0.2077767634351399,
            0.25194606621236332,
            0.22734081816458271,
            0.15108575805233626,
            0.056102819659892646,
        ],
    ),
    "gamma2": (
        0.1,
        [0.5, 1.0, 2.5, 6.0],
        [
            0.26975630705802545,
            0.23488008223575493,
            0.15220526761237085,
            0.058549110658724521,
        ],
    ),
    "lognorm": (
        0.1,
        [0.05, 0.15, 0.5, 1.0, 2.5, 6.0],
        [
            0.0032061817767269673,
            0.11915020820876222,
            0.2675605217544651,
            0.21999772279167765,
            0.14864392706196314,
            0.068400191980993244,
        ],
    ),
    "recipinvgauss": (
        0.1,
        [0.15, 0.5, 1.0, 2.5, 6.0],
        [
            0.089508216809023586,
            0.28838408055135545,
            0.23764676693017117,
            0.15197070405029384,
            0.05885052119628871,
        ],
    ),
}


@pytest.mark.parametrize("kernel", sorted(_R_PDF_REFERENCE))
def test_kernel_pdf_r_reference(kernel):
    bw, x, expected = _R_PDF_REFERENCE[kernel]
    sample = _R_SAMPLE_UNIT if kernel.startswith("beta") else _R_SAMPLE_RPLUS
    result = kern.pdf_kernel_asym(np.array(x), sample, bw, kernel)
    assert_allclose(result, expected, rtol=1e-11)


@pytest.mark.parametrize(
    "kernel, bw",
    [
        ("beta", 0.01),
        ("beta2", 0.01),
        ("bs", 0.2),
        ("gamma", 0.1),
        ("gamma2", 0.1),
        ("invgamma", 0.05),
        ("lognorm", 0.05),
        ("recipinvgauss", 0.1),
        ("weibull", 0.1),
    ],
)
def test_kernel_density_mass(kernel, bw):
    # Asymmetric kernels integrate to 1 over the sample variable, the
    # estimates integrate to 1 + O(bw) over x. The mass of each kernel over x
    # at a sample point t, for t away from the boundary:
    # - beta: (1 + b) times a continuous binomial mass, which is 1 up to
    #   terms that are exponentially small in min(t, 1 - t) / b; beta2 in the
    #   interior: 1 - b
    # - gamma, gamma2: 1 up to terms of order exp(-t / b)
    # - inverse gamma, shape a = 1 / b + 1 and scale x / b: b * a = 1 + b
    # - lognormal: E[exp(Z)] = exp(s2 / 2) = (1 + b)^2 for Z ~ N(0, s2),
    #   s2 = 4 * log(1 + b)
    # - Birnbaum-Saunders, scale x: E[1 / S] = E[S] = 1 + b^2 / 2 for S with
    #   shape b and scale 1
    # - Weibull, scale x / Gamma(1 + b): Gamma(1 + b) * E[1 / S] =
    #   Gamma(1 + b) * Gamma(1 - b) for S with shape 1 / b and scale 1
    # - reciprocal inverse Gaussian: as a function of x the kernel is the
    #   normal density with mean t + b and variance b t, so its mass on
    #   x >= 0 is Phi((t + b) / sqrt(b t)).
    # The estimate with the inverse Gaussian kernel is not integrable: for
    # large x the kernel tends to a Levy density in t, which is positive.
    rng = np.random.default_rng(1212)
    if kernel.startswith("beta"):
        sample = rng.beta(6, 6, size=50)
        lower, upper = 0, 1
    else:
        sample = rng.gamma(20.0, scale=0.2, size=50)
        lower, upper = 0, np.inf
    mass = {
        "beta": 1 + bw,
        "beta2": 1 - bw,
        "bs": 1 + bw**2 / 2,
        "gamma": 1,
        "gamma2": 1,
        "invgamma": 1 + bw,
        "lognorm": (1 + bw) ** 2,
        "recipinvgauss": special.ndtr((sample + bw) / np.sqrt(bw * sample)).mean(),
        "weibull": special.gamma(1 + bw) * special.gamma(1 - bw),
    }[kernel]
    result = integrate.quad(
        lambda x: kern.pdf_kernel_asym(x, sample, bw, kernel), lower, upper, limit=200
    )[0]
    # quad's default relative tolerance is 1.5e-8
    assert_allclose(result, mass, rtol=1e-7)


@pytest.mark.parametrize("kind", ["pdf", "cdf"])
@pytest.mark.parametrize("kernel", ["bs", "invgamma", "invgauss", "lognorm", "weibull"])
def test_kernel_limit_at_zero(kind, kernel):
    # At x = 0 the scale or the mean of these kernels is 0, and the kernel
    # values were nan. As x decreases to 0 the kernel distribution converges
    # to a point mass at 0: its density at the sample points converges to 0,
    # and the probability that it exceeds a sample point to 1 for sample
    # points that are at most 0 and to 0 for positive sample points.
    bw = 0.1
    sample = np.array([0.0, 0.3, 1.1, 2.9, -0.5])
    limit = np.zeros(5) if kind == "pdf" else np.array([1.0, 0, 0, 0, 1])
    kernel_func = getattr(kern, f"kernel_{kind}_{kernel}")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert_equal(kernel_func(0.0, sample, bw), limit)
        assert_equal(kernel_func(0, sample, bw), limit)
        x = np.array([[0.0], [0.5], [2.0]])
        values = kernel_func(x, sample, bw)
    assert_equal(values[0], limit)
    for xi, row in zip(x[1:, 0], values[1:], strict=True):
        assert_allclose(row, kernel_func(xi, sample, bw), rtol=1e-15)
    # the kernel values converge to the limit: for this sample they differ
    # from it by less than 1e-17 at x = 1e-3
    assert_allclose(kernel_func(1e-3, sample, bw), limit, rtol=0, atol=1e-17)

    # estimates, with one call and in the batch loop
    sample = _asym_data(kernel, 50)
    x = np.array([0.0, 0.5, 2.0])
    for batch_size in (10, 0.05):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            result = _asym_estimate(kind, x, sample, bw, kernel, batch_size=batch_size)
            scalar = _asym_estimate(kind, 0.0, sample, bw, kernel)
        assert_equal(result[0], 0.0)
        assert_equal(scalar, 0.0)
        expected = [kernel_func(xi, sample, bw).mean() for xi in x[1:]]
        assert_allclose(result[1:], expected, rtol=1e-12)


def _scaillet_rig(u, x, b):
    # reciprocal inverse Gaussian kernel of Scaillet (2004) at the sample
    # point u, as written there; for x = b the exponent is -u / (2 b)
    c = x - b
    if c == 0:
        exponent = -u / (2 * b)
    else:
        exponent = -c / (2 * b) * (u / c - 2 + c / u)
    return np.exp(exponent) / np.sqrt(2 * np.pi * b * u)


@pytest.mark.parametrize("kind", ["pdf", "cdf"])
def test_recipinvgauss_kernel_below_bw(kind):
    # Scaillet's formula defines the kernel for 0 <= x <= b as well, where the
    # values were nan, and a float x = b raised ZeroDivisionError. For x < b
    # the kernel has total mass exp(-2 (b - x) / b) < 1. The kernel values
    # are compared with a direct evaluation of the formula, the cdf kernel
    # with its integral above the sample point.
    bw = 0.1
    sample = np.array([0.02, 0.1, 0.3, 1.1, 2.9])
    x = np.array([0.0, 0.03, 0.07, 0.1, 0.2, 1.0])
    if kind == "pdf":
        expected = np.array([[_scaillet_rig(u, xi, bw) for u in sample] for xi in x])
        # as a function of x the kernel is the normal density with mean u + b
        # and variance b u
        normal = stats.norm.pdf(x[:, None], sample + bw, np.sqrt(bw * sample))
        assert_allclose(expected, normal, rtol=1e-12)
        rtol = 1e-12
    else:
        expected = np.array(
            [
                [
                    integrate.quad(
                        _scaillet_rig, u, np.inf, args=(xi, bw), epsabs=0, epsrel=1e-11
                    )[0]
                    for u in sample
                ]
                for xi in x
            ]
        )
        # quad with relative tolerance 1e-11
        rtol = 1e-9
    kernel_func = getattr(kern, f"kernel_{kind}_recipinvgauss")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        result = kernel_func(x[:, None], sample, bw)
        scalar = [kernel_func(xi, sample, bw) for xi in x]
    assert_allclose(result, expected, rtol=rtol)
    assert_allclose(scalar, expected, rtol=rtol)

    # total mass of the kernel, the cdf kernel at the sample point 0
    mass = kern.kernel_cdf_recipinvgauss(x[:, None], np.array([0.0]), bw)[:, 0]
    assert_allclose(mass, np.exp(-2 * np.maximum(bw - x, 0) / bw), rtol=1e-14)
    # outside the support
    assert np.isnan(kernel_func(-0.05, sample, bw)).all()
    assert np.isnan(kernel_func(np.array([[-0.05], [0.5]]), sample, bw)[0]).all()

    # estimates, with one call and in the batch loop
    sample = _asym_data("recipinvgauss", 50)
    if kind == "pdf":
        normal = stats.norm.pdf(x[:, None], sample + bw, np.sqrt(bw * sample))
        expected = normal.mean(1)
    else:
        expected = [kernel_func(xi, sample, bw).mean() for xi in x]
    for batch_size in (10, 0.05):
        result = _asym_estimate(
            kind, x, sample, bw, "recipinvgauss", batch_size=batch_size
        )
        assert_allclose(result, expected, rtol=1e-12)


@pytest.mark.parametrize("kind", ["pdf", "cdf"])
@pytest.mark.parametrize("kernel", sorted(_REF_KERNELS))
def test_kernel_frequency_weights(kind, kernel):
    # Frequency weights divided by their sum give the estimate of the expanded
    # sample. Weights are used as given, without normalizing them.
    rng = np.random.default_rng(31)
    freq = np.array([1, 3, 2, 1, 4, 2, 1, 1, 5, 2], dtype=np.intp)
    if kernel.startswith("beta"):
        sample, bw = rng.beta(2, 5, size=10), 0.05
        x = np.array([0.0, 0.05, 0.3, 0.6, 0.97])
    else:
        sample, bw = rng.gamma(2.0, scale=1.5, size=10), 0.1
        x = np.array([0.3, 1.0, 2.5, 6.0])
    expected = _asym_estimate(kind, x, np.repeat(sample, freq), bw, kernel)
    weights = list(freq / freq.sum())
    result = _asym_estimate(kind, x, sample, bw, kernel, weights=weights)
    assert_allclose(result, expected, rtol=1e-12)
    with pytest.warns(FutureWarning, match="divided by their sum"):
        result = _asym_estimate(kind, x, sample, bw, kernel, weights=freq)
    assert_allclose(result, freq.sum() * expected, rtol=1e-12)


@pytest.mark.parametrize("batch_size", [10, 0.001], ids=["one-call", "batch-loop"])
@pytest.mark.parametrize("kind", ["pdf", "cdf"])
def test_weights_not_summing_to_one_warn(kind, batch_size):
    # Weights are used as given; weights that do not sum to one warn that they
    # will be divided by their sum after statsmodels 0.18 is released.
    rng = np.random.default_rng(4)
    sample = rng.gamma(2.0, scale=1.5, size=20)
    x = np.array([0.5, 1.0, 2.5])
    values = getattr(kern, f"kernel_{kind}_gamma")(x[:, None], sample, 0.1)
    freq = rng.integers(1, 5, size=20)
    weights_2d = np.column_stack([freq / freq.sum(), freq])
    cases = [
        freq,
        list(freq / freq.sum() * (1 + 2e-6)),
        pd.Series(freq / freq.sum() * (1 - 2e-6)),
        weights_2d,
        np.full(20, np.nan),
    ]
    estimate = getattr(kern, f"{kind}_kernel_asym")
    for weights in cases:
        with pytest.warns(FutureWarning, match="0.18 is released") as record:
            result = estimate(x, sample, 0.1, "gamma", weights, batch_size)
        # the warning points at the caller
        assert record[0].filename == __file__
        # results are unchanged: the weights are not normalized
        assert_allclose(result, values @ np.asarray(weights), rtol=1e-12)


@pytest.mark.parametrize("batch_size", [10, 0.001], ids=["one-call", "batch-loop"])
@pytest.mark.parametrize("kind", ["pdf", "cdf"])
def test_weights_summing_to_one_no_warning(kind, batch_size):
    # sums within 1e-6 of one count as one, so weights that were divided by
    # their sum do not warn, also in float32
    rng = np.random.default_rng(5)
    sample = rng.gamma(2.0, scale=1.5, size=20)
    x = np.array([0.5, 1.0, 2.5])
    values = getattr(kern, f"kernel_{kind}_gamma")(x[:, None], sample, 0.1)
    freq = rng.integers(1, 5, size=20)
    weights = freq / freq.sum()
    cases = [
        weights,
        list(weights),
        pd.Series(weights),
        (weights * (1 + 5e-7)),
        (weights * (1 - 5e-7)),
        (freq / np.float32(freq.sum())).astype(np.float32),
        np.column_stack([weights, np.full(20, 1 / 20)]),
    ]
    for case in cases:
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            result = _asym_estimate(
                kind, x, sample, 0.1, "gamma", weights=case, batch_size=batch_size
            )
        assert_allclose(result, values @ np.asarray(case), rtol=1e-12)


@pytest.mark.parametrize("kind", ["pdf", "cdf"])
@pytest.mark.parametrize("kernel", ["beta2", "gamma"])
def test_x_and_sample_containers(kind, kernel):
    # x and sample are array_like; the estimate is a float64 array with one
    # entry for each point in x
    rng = np.random.default_rng(7)
    if kernel == "beta2":
        sample, bw = rng.beta(2, 5, size=40), 0.05
        x = np.array([0.02, 0.5, 0.97])
    else:
        sample, bw = rng.gamma(2.0, scale=1.5, size=40), 0.1
        x = np.array([0.1, 1.0, 4.0])
    column = 0 if kind == "pdf" else 1
    expected = [_REF_KERNELS[kernel](xi, sample, bw)[column].mean() for xi in x]
    x_forms = (list(x), tuple(x), pd.Series(x, index=[4, 1, 9]))
    sample_forms = (
        list(sample),
        tuple(sample),
        pd.Series(sample, index=3 * np.arange(40)),
    )
    for x_form in x_forms:
        for sample_form in sample_forms:
            result = _asym_estimate(kind, x_form, sample_form, bw, kernel)
            assert isinstance(result, np.ndarray)
            assert result.dtype == np.float64
            assert result.shape == (3,)
            assert_allclose(result, expected, rtol=1e-11)


def _asym_estimate(kind, x, sample, bw, kernel, **kwargs):
    return getattr(kern, f"{kind}_kernel_asym")(x, sample, bw, kernel, **kwargs)


def _asym_data(kernel, nobs, seed=0):
    rng = np.random.default_rng(seed)
    if kernel in ("beta", "beta2"):
        sample = rng.beta(2, 5, size=nobs)
    else:
        sample = rng.gamma(2.0, scale=1.5, size=nobs)
    return sample


@pytest.mark.parametrize("kind", ["pdf", "cdf"])
@pytest.mark.parametrize("kernel, bw", [("beta", 0.05), ("gamma", 0.1)])
def test_batch_loop_sample_larger_than_batch_limit(kind, kernel, bw):
    # The default batch_size=10 allows 10_000 elements per kernel array.
    # With 10_001 sample points the old loop computed k = 10_000 // 10_001 = 0.
    sample = _asym_data(kernel, 10001)
    x = np.array([0.1, 0.4, 0.8]) if kernel == "beta" else np.array([0.5, 2.0, 4.0])
    expected = _asym_estimate(kind, x, sample, bw, kernel, batch_size=1000)
    result = _asym_estimate(kind, x, sample, bw, kernel)
    assert_allclose(result, expected, rtol=1e-12)

    # scalar, 0-dim and length-1 inputs also failed in the batch loop
    for x_scalar in (x[0], np.float64(x[0]), np.array(x[0]), np.array([x[0]])):
        expected = _asym_estimate(
            kind, x_scalar, sample, bw, kernel, batch_size=1000
        )
        result = _asym_estimate(kind, x_scalar, sample, bw, kernel)
        assert np.ndim(result) == 0
        assert_allclose(result, expected, rtol=1e-12)


@pytest.mark.parametrize("kind", ["pdf", "cdf"])
@pytest.mark.parametrize("kernel, bw", [("beta", 0.05), ("gamma", 0.1)])
def test_batch_loop_batch_size_smaller_than_sample(kind, kernel, bw):
    # Asking for a smaller batch must not require a sample smaller than the
    # batch limit; the sample itself is split into blocks as well.
    sample = _asym_data(kernel, 2000)
    x = np.array([0.1, 0.4, 0.8]) if kernel == "beta" else np.array([0.5, 2.0, 4.0])
    expected = _asym_estimate(kind, x, sample, bw, kernel, batch_size=100)
    result = _asym_estimate(kind, x, sample, bw, kernel, batch_size=1)
    assert_allclose(result, expected, rtol=1e-12)


@pytest.mark.parametrize("kind", ["pdf", "cdf"])
def test_batch_loop_partial_last_block(kind):
    # 300 sample points and a 1000 element limit: three evaluation points per
    # block, with a final block containing a single point.
    sample = _asym_data("beta", 300)
    x = np.linspace(0.1, 0.9, 10)
    expected = _asym_estimate(kind, x, sample, 0.05, "beta", batch_size=100)
    result = _asym_estimate(kind, x, sample, 0.05, "beta", batch_size=1)
    assert_allclose(result, expected, rtol=1e-12)


@pytest.mark.parametrize("kind", ["pdf", "cdf"])
def test_batch_loop_weights(kind):
    sample = _asym_data("beta", 2000)
    x = np.array([0.2, 0.5, 0.8])
    weights = np.linspace(0.5, 1.5, len(sample))
    weights /= weights.sum()
    expected = _asym_estimate(
        kind, x, sample, 0.05, "beta", weights=weights, batch_size=100
    )
    result = _asym_estimate(
        kind, x, sample, 0.05, "beta", weights=weights, batch_size=1
    )
    assert_allclose(result, expected, rtol=1e-12)
    # weights are summed, not normalized, also in the batch loop
    with pytest.warns(FutureWarning, match="divided by their sum"):
        doubled = _asym_estimate(
            kind, x, sample, 0.05, "beta", weights=2 * weights, batch_size=1
        )
    assert_allclose(doubled, 2 * result, rtol=1e-12)


@pytest.mark.parametrize("kind", ["pdf", "cdf"])
@pytest.mark.parametrize("case", kernels_unit + kernels_rplus)
def test_batch_loop_all_kernels(kind, case):
    kernel, bw = case
    sample = _asym_data(kernel, 1200)
    if kernel in ("beta", "beta2"):
        x = np.array([0.1, 0.4, 0.8])
    else:
        x = np.array([0.5, 2.0, 4.0])
    expected = _asym_estimate(kind, x, sample, bw, kernel, batch_size=100)
    result = _asym_estimate(kind, x, sample, bw, kernel, batch_size=1)
    assert_allclose(result, expected, rtol=1e-12)


@pytest.mark.parametrize("kind", ["pdf", "cdf"])
def test_batch_loop_intermediate_array_size(kind):
    # Documented bound: batch_size * 1000 elements per kernel array.
    shapes = []
    kernel_func = getattr(kern, f"kernel_{kind}_beta")
    estimate = getattr(kern, f"{kind}_kernel_asym")

    def recording_kernel(x, sample, bw):
        shapes.append((np.size(x), np.size(sample)))
        return kernel_func(x, sample, bw)

    sample = _asym_data("beta", 300)
    x = np.linspace(0.1, 0.9, 25)
    estimate(x, sample, 0.05, recording_kernel, batch_size=1)
    assert max(rows * cols for rows, cols in shapes) <= 1000
    # the sample is only split when it alone exceeds the limit
    assert {cols for _, cols in shapes} == {300}

    # More sample points than the limit: the sample must be split as well.
    sample = _asym_data("beta", 2500)
    shapes.clear()
    estimate(np.array([0.5]), sample, 0.05, recording_kernel, batch_size=1)
    assert max(rows * cols for rows, cols in shapes) <= 1000
    assert {rows for rows, _ in shapes} == {1}


@pytest.mark.parametrize("kind", ["pdf", "cdf"])
def test_batch_loop_scipy_reference(kind):
    sample = _asym_data("beta", 10001, seed=2024)
    x = np.array([0.1, 0.5, 0.9])
    result = _asym_estimate(kind, x, sample, 0.05, "beta")
    a = x / 0.05 + 1
    b = (1 - x) / 0.05 + 1
    values = (stats.beta.pdf if kind == "pdf" else stats.beta.sf)(
        sample[None, :], a[:, None], b[:, None]
    )
    assert_allclose(result, values.mean(-1), rtol=1e-13)


# R, Ake 1.0.2: Ake's "RIG" kernel has sqrt(x'^2 + x' h) where the reciprocal
# inverse Gaussian kernel of Scaillet (2004) has x - b, so with
# x' = (sqrt(b^2 + 4 * (x - b)^2) - b) / 2 and h = b = 0.1
#   sr <- c(0.3, 0.7, 1.1, 1.6, 2.2, 2.9, 3.5, 4.4, 5.8, 8.1)
#   sapply(x', function(x) mean(Ake::kef(x, sr, 0.1, "continuous", "RIG")))
@pytest.mark.parametrize(
    "x, expected",
    [
        (0.15, 0.089508216809023586),
        (0.5, 0.28838408055135545),
        (1.0, 0.23764676693017117),
        (2.5, 0.15197070405029384),
        (6.0, 0.05885052119628871),
    ],
)
def test_kernel_pdf_recipinvgauss_explicit_formula(x, expected):
    sample = np.array([0.3, 0.7, 1.1, 1.6, 2.2, 2.9, 3.5, 4.4, 5.8, 8.1])
    bw = 0.1
    match = "kernel_pdf_recipinvgauss_ is not used"
    with pytest.warns(FutureWarning, match=match) as record:
        result = kern.kernel_pdf_recipinvgauss_(x, sample, bw)
    # the warning points at the caller
    assert record[0].filename == __file__
    assert_allclose(result.mean(), expected, rtol=1e-11)
    # the distribution of 1 / Y for Y inverse Gaussian with mean 1 / (x - bw)
    # and shape 1 / bw
    values = stats.recipinvgauss.pdf(sample, bw / (x - bw), scale=bw)
    assert_allclose(result, values, rtol=1e-12)


@pytest.mark.parametrize("kernel", ["invgauss", "lognorm"])
def test_kernel_pdf_explicit_formula_deprecated(kernel):
    # kernel_pdf_invgauss_ and kernel_pdf_lognorm_ return the density estimate,
    # the mean over the sample of the kernel of Scaillet (2004), mean x and
    # shape 1 / bw, and of Jin and Kawczak (2003), log mean log(x) and log
    # variance 4 log(1 + bw)
    rng = np.random.default_rng(1212)
    sample = rng.gamma(2.0, scale=1.5, size=50)
    bw = 0.2
    x = np.array([0.5, 1.0, 2.5, 6.0])
    if kernel == "invgauss":
        lam = 1 / bw
        distr = stats.invgauss(x[:, None] / lam, scale=lam)
    else:
        distr = stats.lognorm(2 * np.sqrt(np.log(1 + bw)), scale=x[:, None])
    expected = distr.pdf(sample).mean(1)
    func = getattr(kern, f"kernel_pdf_{kernel}_")
    match = f"kernel_pdf_{kernel}_ is not used"
    with pytest.warns(FutureWarning, match=match) as record:
        result = func(x[:, None], sample, bw)
    assert record[0].filename == __file__
    assert_allclose(result, expected, rtol=1e-12)
    for xi, expected_i in zip(x, expected, strict=True):
        with pytest.warns(FutureWarning, match=match):
            result = func(xi, sample, bw)
        assert_allclose(result, expected_i, rtol=1e-12)
    # the same estimate as the replacement named in the warning
    replacement = kern.pdf_kernel_asym(x, sample, bw, kernel)
    assert_allclose(replacement, expected, rtol=1e-12)


@pytest.mark.parametrize("kind", ["pdf", "cdf"])
@pytest.mark.parametrize("nobs", [9999, 10000, 10001])
def test_batch_loop_threshold(kind, nobs):
    sample = _asym_data("beta", nobs, seed=11)
    for x in (0.5, np.array([0.5]), np.array([0.2, 0.5, 0.8])):
        expected = _asym_estimate(
            kind, x, sample, 0.05, "beta", batch_size=1000
        )
        result = _asym_estimate(kind, x, sample, 0.05, "beta")
        assert np.shape(result) == np.shape(expected)
        assert_allclose(result, expected, rtol=1e-12)


@pytest.mark.parametrize("kind", ["pdf", "cdf"])
def test_batch_loop_one_element_list(kind):
    sample = _asym_data("beta", 100)
    expected = _asym_estimate(kind, np.array([0.5]), sample, 0.05, "beta")
    result = _asym_estimate(kind, [0.5], sample, 0.05, "beta")
    assert np.shape(result) == np.shape(expected)
    assert_allclose(result, expected, rtol=1e-12)


@pytest.mark.parametrize("kind", ["pdf", "cdf"])
@pytest.mark.parametrize(
    "kernel, bw, x",
    [
        ("beta", 0.05, [0.0, 1e-8, 0.05, 0.5, 1 - 1e-8, 1.0]),
        ("beta2", 0.05, [0.0, 1e-8, 0.05, 0.5, 1 - 1e-8, 1.0]),
        ("gamma", 0.1, [0.0, 1e-8, 0.1, 1.0, 3.0]),
        ("gamma2", 0.1, [0.0, 1e-8, 0.1, 1.0, 3.0]),
    ],
)
def test_batch_loop_support_endpoints(kind, kernel, bw, x):
    # endpoints and points inside the boundary-corrected region (x < 2*bw)
    sample = _asym_data(kernel, 10001, seed=5)
    x = np.array(x)
    kernel_func = getattr(kern, f"kernel_dict_{kind}")[kernel]
    expected = kernel_func(x[:, None], sample, bw).mean(-1)
    result = _asym_estimate(kind, x, sample, bw, kernel)
    assert_allclose(result, expected, rtol=1e-12)


@pytest.mark.parametrize("kind", ["pdf", "cdf"])
def test_gamma2_boundary_region(kind):
    # The modified gamma kernel of Chen (2000) is Gamma(rho(x), scale=bw) with
    # rho(x) = x / bw for x >= 2 bw and rho(x) = (x / bw)**2 / 4 + 1 for
    # x < 2 bw, continuous at x = 2 bw. The shape was (x / bw)**2 + 1 for
    # x < 2 bw, 5 instead of 2 just below 2 bw.
    rng = np.random.default_rng(1212)
    sample = rng.gamma(2.0, scale=1.5, size=200)
    bw = 0.1
    x = np.array([0.0, 0.02, 0.05, 0.1, 0.15, 0.19, 0.2, 0.3, 1.0])
    rho = np.where(x < 2 * bw, (x / bw) ** 2 / 4 + 1, x / bw)
    distr = stats.gamma(rho[:, None], scale=bw)
    expected = (distr.pdf if kind == "pdf" else distr.sf)(sample).mean(1)
    result = _asym_estimate(kind, x, sample, bw, "gamma2")
    assert_allclose(result, expected, rtol=1e-12)
    result = [_asym_estimate(kind, xi, sample, bw, "gamma2") for xi in x]
    assert_allclose(result, expected, rtol=1e-12)
    # continuous at x = 2 * bw = 0.2
    below = _asym_estimate(kind, 0.2 * (1 - 1e-9), sample, bw, "gamma2")
    assert_allclose(below, expected[6], rtol=1e-6)

    if kind == "pdf":
        # R, Ake 1.0.2: Ake's gamma kernel at x' is Gamma(x' / h + 1, scale=h),
        # the modified kernel at x for x' = x^2 / (4 h) if x < 2 h and
        # x' = x - h otherwise:
        #   sr <- c(0.3, 0.7, 1.1, 1.6, 2.2, 2.9, 3.5, 4.4, 5.8, 8.1)
        #   x <- c(0, 0.05, 0.15, 0.5, 1, 2.5, 6)
        #   xg <- ifelse(x >= 0.2, x - 0.1, x^2 / 0.4)
        #   sapply(xg, function(x) mean(Ake::kef(x, sr, 0.1, "continuous", "GA")))
        sample = np.array([0.3, 0.7, 1.1, 1.6, 2.2, 2.9, 3.5, 4.4, 5.8, 8.1])
        x = np.array([0.0, 0.05, 0.15, 0.5, 1.0, 2.5, 6.0])
        expected = [
            0.050715764848585254,
            0.056196956406876095,
            0.10693144374696728,
            0.26975630705802545,
            0.23488008223575493,
            0.15220526761237085,
            0.058549110658724521,
        ]
        result = kern.pdf_kernel_asym(x, sample, 0.1, "gamma2")
        assert_allclose(result, expected, rtol=1e-11)


@pytest.mark.parametrize("kind", ["pdf", "cdf"])
def test_batch_loop_invalid_batch_size(kind):
    sample = _asym_data("beta", 100)
    with pytest.raises(ValueError, match="batch_size"):
        _asym_estimate(
            kind, np.array([0.5]), sample, 0.05, "beta", batch_size=0
        )


@pytest.mark.parametrize("bw", [0, 0.0, -0.1, float("nan"), -np.inf])
@pytest.mark.parametrize("kernel", sorted(_REF_KERNELS))
@pytest.mark.parametrize("kind", ["pdf", "cdf"])
def test_invalid_bw(kind, kernel, bw):
    # bw <= 0 or nan gave nan estimates or raised ZeroDivisionError
    sample = _asym_data(kernel, 20)
    x = np.array([0.3, 0.6])
    with pytest.raises(ValueError, match="bw must be positive"):
        _asym_estimate(kind, x, sample, bw, kernel)
    with pytest.raises(ValueError, match="bw must be positive"):
        _asym_estimate(kind, 0.3, sample, bw, kernel)
    # also in the batch loop and in the kernel functions
    with pytest.raises(ValueError, match="bw must be positive"):
        _asym_estimate(kind, x, sample, bw, kernel, batch_size=0.001)
    kernel_func = getattr(kern, f"kernel_dict_{kind}")[kernel]
    with pytest.raises(ValueError, match="bw must be positive"):
        kernel_func(0.3, sample, bw)


@pytest.mark.parametrize("kind", ["pdf", "cdf"])
def test_callable_kernel_bw_validated(kind):
    # a callable kernel receives bw as a float and is not called for bw <= 0
    sample = _asym_data("gamma", 20)
    received = []

    def kernel(x, sample, bw):
        received.append(bw)
        return np.ones_like(np.asarray(sample) * x)

    _asym_estimate(kind, 0.3, sample, np.float32(0.25), kernel)
    assert received == [0.25]
    assert type(received[0]) is float
    with pytest.raises(ValueError, match="bw must be positive"):
        _asym_estimate(kind, 0.3, sample, 0.0, kernel)
    assert len(received) == 1


@pytest.mark.parametrize("bw", [None, "0.1", np.array([0.1, 0.2])])
@pytest.mark.parametrize("kind", ["pdf", "cdf"])
def test_bw_not_a_number(kind, bw):
    sample = _asym_data("gamma", 20)
    with pytest.raises(TypeError, match="bw"):
        _asym_estimate(kind, 0.3, sample, bw, "gamma")
    kernel_func = getattr(kern, f"kernel_{kind}_gamma")
    with pytest.raises(TypeError, match="bw"):
        kernel_func(0.3, sample, bw)


@pytest.mark.parametrize("bw", [True, np.bool_(True)])
@pytest.mark.parametrize("kind", ["pdf", "cdf"])
def test_bw_bool_deprecated(kind, bw):
    # a bool bw ran as 1.0 before 0.16.0; it warns until it raises a TypeError
    sample = _asym_data("gamma", 20)
    x = np.array([0.3, 0.6])
    expected = _asym_estimate(kind, x, sample, 1.0, "gamma")
    with pytest.warns(FutureWarning, match="bool as bw") as record:
        result = _asym_estimate(kind, x, sample, bw, "gamma")
    assert len(record) == 1
    assert record[0].filename == __file__
    assert_allclose(result, expected, rtol=1e-15)
    kernel_func = getattr(kern, f"kernel_{kind}_gamma")
    with pytest.warns(FutureWarning, match="bool as bw") as record:
        result = kernel_func(x[:, None], sample, bw)
    assert record[0].filename == __file__
    assert_allclose(result, kernel_func(x[:, None], sample, 1.0), rtol=1e-15)
    with pytest.warns(FutureWarning, match="bool as bw"):
        with pytest.raises(ValueError, match="bw must be positive"):
            _asym_estimate(kind, x, sample, False, "gamma")


@pytest.mark.parametrize("kind", ["pdf", "cdf"])
def test_bw_number_types(kind):
    # int and numpy scalar bandwidths give the same estimate as a float
    sample = _asym_data("gamma", 20)
    x = np.array([0.3, 0.6])
    expected = _asym_estimate(kind, x, sample, 1.0, "gamma")
    for bw in (1, np.int64(1), np.float32(1.0), np.float64(1.0)):
        result = _asym_estimate(kind, x, sample, bw, "gamma")
        assert_allclose(result, expected, rtol=1e-15)


def _per_obs_mean(kind, x, sample, bw, kernel):
    # the estimate with one bandwidth per point is the mean of the estimates
    # that use one sample point and its bandwidth
    return np.mean(
        [
            _asym_estimate(kind, x, sample[i : i + 1], float(bw[i]), kernel)
            for i in range(len(sample))
        ],
        axis=0,
    )


@pytest.mark.parametrize("batch_size", [10, 0.001])
@pytest.mark.parametrize("kernel", sorted(set(_REF_KERNELS) - {"beta2", "gamma2"}))
@pytest.mark.parametrize("kind", ["pdf", "cdf"])
def test_bw_per_observation_deprecated(kind, kernel, batch_size):
    # batch_size=0.001 takes the batch loop with a sample larger than a batch
    sample = _asym_data(kernel, 20)
    bw = np.linspace(0.05, 0.2, 20)
    x = np.array([0.0, 0.3, 0.6])
    expected = _per_obs_mean(kind, x, sample, bw, kernel)
    with pytest.warns(FutureWarning, match="one bandwidth for each point") as rec:
        result = _asym_estimate(kind, x, sample, bw, kernel, batch_size=batch_size)
    assert rec[0].filename == __file__
    assert_allclose(result, expected, rtol=1e-12)
    with pytest.warns(FutureWarning, match="one bandwidth for each point"):
        result = _asym_estimate(
            kind, 0.3, sample, list(bw), kernel, batch_size=batch_size
        )
    assert_allclose(result, expected[1], rtol=1e-12)


@pytest.mark.parametrize("kind", ["pdf", "cdf"])
def test_bw_per_observation_gamma2(kind):
    # the gamma2 kernel only broadcasts an array bw for an array x
    sample = _asym_data("gamma2", 20)
    bw = np.linspace(0.05, 0.2, 20)
    x = np.array([0.0, 0.3, 0.6])
    expected = _per_obs_mean(kind, x, sample, bw, "gamma2")
    with pytest.warns(FutureWarning, match="one bandwidth for each point"):
        result = _asym_estimate(kind, x, sample, bw, "gamma2")
    assert_allclose(result, expected, rtol=1e-12)
    kernel_func = getattr(kern, f"kernel_{kind}_gamma2")
    with pytest.warns(FutureWarning, match="one bandwidth for each point"):
        result = kernel_func(x[:, None], sample, bw)
    assert_allclose(result.mean(-1), expected, rtol=1e-12)


@pytest.mark.parametrize(
    "bw",
    [
        np.r_[0.0, np.full(19, 0.1)],
        np.r_[-0.1, np.full(19, 0.1)],
        np.r_[np.nan, np.full(19, 0.1)],
        np.ones(20, dtype=bool),
        np.full(19, 0.1),
        np.full((20, 1), 0.1),
    ],
    ids=["zero", "negative", "nan", "bool", "length", "column"],
)
@pytest.mark.parametrize("kind", ["pdf", "cdf"])
def test_bw_array_rejected(kind, bw):
    sample = _asym_data("gamma", 20)
    with pytest.raises(TypeError, match="bw must be float_like"):
        _asym_estimate(kind, 0.3, sample, bw, "gamma")


@pytest.mark.parametrize(
    "bw",
    [(0.25, 2.0), None, "0.25", np.full(20, 0.25)],
    ids=["tuple", "None", "str", "array"],
)
@pytest.mark.parametrize("batch_size", [10, 0.001])
@pytest.mark.parametrize("kind", ["pdf", "cdf"])
def test_callable_kernel_bw_deprecated(kind, bw, batch_size):
    # a callable kernel received any bw unchanged, and with the whole sample
    sample = _asym_data("gamma", 20)
    received = []

    def kernel(x, sample, bw):
        received.append(bw)
        assert len(sample) == 20
        return np.ones_like(np.asarray(sample) * x)

    match = "not a number is deprecated for a callable"
    with pytest.warns(FutureWarning, match=match) as rec:
        result = _asym_estimate(
            kind, 0.3, sample, bw, kernel, batch_size=batch_size
        )
    assert rec[0].filename == __file__
    assert all(value is bw for value in received)
    assert_allclose(result, 1.0, rtol=1e-15)


@pytest.mark.parametrize("batch_size", [True, Decimal(10)])
@pytest.mark.parametrize("kind", ["pdf", "cdf"])
def test_batch_size_deprecated(kind, batch_size):
    sample = _asym_data("gamma", 20)
    x = np.array([0.3, 0.6])
    expected = _asym_estimate(kind, x, sample, 0.1, "gamma")
    with pytest.warns(FutureWarning, match="batch_size"):
        result = _asym_estimate(
            kind, x, sample, 0.1, "gamma", batch_size=batch_size
        )
    assert_allclose(result, expected, rtol=1e-15)


@pytest.mark.parametrize("batch_size", [Decimal("NaN"), "10", None])
@pytest.mark.parametrize("kind", ["pdf", "cdf"])
def test_batch_size_rejected(kind, batch_size):
    sample = _asym_data("gamma", 20)
    with pytest.raises(TypeError, match="batch_size must be float_like"):
        _asym_estimate(kind, 0.3, sample, 0.1, "gamma", batch_size=batch_size)


@pytest.mark.parametrize("kernel_type", ["Beta", "normal", "", None, 1, ["beta"]])
@pytest.mark.parametrize("kind", ["pdf", "cdf"])
def test_unknown_kernel_type(kind, kernel_type):
    # an unknown name raised a bare KeyError
    sample = _asym_data("beta", 20)
    with pytest.raises(ValueError, match="kernel_type must be") as excinfo:
        _asym_estimate(kind, 0.3, sample, 0.1, kernel_type)
    message = str(excinfo.value)
    for name in _REF_KERNELS:
        assert f'"{name}"' in message
    assert f"Got {kernel_type!r}." in message


@pytest.mark.parametrize("kind", ["pdf", "cdf"])
def test_batch_loop_non_integer_batch_size(kind):
    # numeric values that are not Python ints were accepted before and must
    # keep working instead of raising inside the block loop
    sample = _asym_data("beta", 5000)
    x = np.array([0.2, 0.5, 0.8])
    expected = _asym_estimate(kind, x, sample, 0.05, "beta", batch_size=10)
    for batch_size in (10.0, np.float64(10.0), np.int64(10), float("inf")):
        result = _asym_estimate(
            kind, x, sample, 0.05, "beta", batch_size=batch_size
        )
        assert_allclose(result, expected, rtol=1e-12)


@pytest.mark.parametrize("kind", ["pdf", "cdf"])
def test_batch_loop_weights_length_mismatch(kind):
    # splitting the sample must not silently drop weights beyond len(sample)
    sample = _asym_data("beta", 2000)
    weights = np.ones(len(sample) + 1) / (len(sample) + 1)
    with pytest.raises(ValueError, match="weights"):
        _asym_estimate(
            kind,
            np.array([0.5]),
            sample,
            0.05,
            "beta",
            weights=weights,
            batch_size=1,
        )


@pytest.mark.parametrize("kind", ["pdf", "cdf"])
def test_callable_kernel_receives_scalar_x(kind):
    # A callable may rely on x staying a Python/NumPy scalar, as it did before
    # the batching fix; converting it to a 0-d array broke that contract.
    def scalar_kernel(x, sample, bw):
        assert np.isscalar(x)
        return np.ones(len(sample))

    estimate = getattr(kern, f"{kind}_kernel_asym")
    sample = np.linspace(0.1, 0.9, 100)
    for x in (0.5, np.float64(0.5)):
        result = estimate(x, sample, 0.05, scalar_kernel)
        assert np.ndim(result) == 0
        assert_allclose(result, 1.0)


@pytest.mark.parametrize("kind", ["pdf", "cdf"])
def test_callable_kernel_receives_sample_container(kind):
    # The batched path used to materialize the sample before calling the
    # kernel; a callable that relies on the caller's container must still see it.

    def series_kernel(x, sample, bw):
        assert isinstance(sample, pd.Series)
        return np.ones((len(x), len(sample)))

    estimate = getattr(kern, f"{kind}_kernel_asym")
    for index in (None, np.arange(1000) * 7 + 3):
        sample = pd.Series(np.linspace(0.1, 0.9, 1000), index=index)
        for m in (3, 20):  # unbatched and batched evaluation
            x = np.linspace(0.1, 0.9, m)
            result = estimate(x, sample, 0.05, series_kernel)
            assert_allclose(result, 1.0)


@pytest.mark.parametrize("kind", ["pdf", "cdf"])
def test_series_sample_matches_array(kind):
    estimate = getattr(kern, f"{kind}_kernel_asym")
    sample = np.random.default_rng(3).beta(2, 5, size=5000)
    x = np.array([0.2, 0.5, 0.8])
    expected = estimate(x, sample, 0.05, "beta")
    assert_allclose(
        estimate(x, pd.Series(sample), 0.05, "beta"), expected, rtol=1e-12
    )
    indexed = pd.Series(sample, index=np.arange(5000) * 3)
    assert_allclose(estimate(x, indexed, 0.05, "beta"), expected, rtol=1e-12)


@pytest.mark.parametrize(
    "batch_size, outcome",
    [
        pytest.param(0, "ValueError", id="zero"),
        pytest.param(-5, "ValueError", id="negative"),
        pytest.param(0.0001, "ValueError", id="budget-below-one"),
        pytest.param(0.5, "ok", id="half"),
        pytest.param(1, "ok", id="one"),
        pytest.param(2.5, "ok", id="two-point-five"),
        pytest.param(10.0, "ok", id="float"),
        pytest.param(np.float64(10.0), "ok", id="numpy-float"),
        pytest.param(np.int64(10), "ok", id="numpy-int"),
        pytest.param(float("inf"), "ok", id="inf"),
        pytest.param(float("nan"), "ValueError", id="nan"),
        pytest.param(None, "TypeError", id="none"),
        pytest.param("10", "TypeError", id="string"),
    ],
)
@pytest.mark.parametrize("kind", ["pdf", "cdf"])
def test_batch_size_budget_semantics(kind, batch_size, outcome):
    # the effective budget is batch_size * 1000 elements; it can be any number
    # and must allow at least one element
    sample = np.linspace(0.02, 0.98, 5000)
    x = np.array([0.2, 0.5, 0.8])
    if outcome == "ok":
        expected = _asym_estimate(kind, x, sample, 0.05, "beta", batch_size=10)
        result = _asym_estimate(
            kind, x, sample, 0.05, "beta", batch_size=batch_size
        )
        assert_allclose(result, expected, rtol=1e-12)
    else:
        error = {"ValueError": ValueError, "TypeError": TypeError}[outcome]
        with pytest.raises(error, match="batch_size"):
            _asym_estimate(kind, x, sample, 0.05, "beta", batch_size=batch_size)


@pytest.mark.parametrize("kind", ["pdf", "cdf"])
@pytest.mark.parametrize("kernel", ["beta", "beta2", "gamma", "gamma2"])
@pytest.mark.parametrize("batch_size", [10, 0.01], ids=["whole", "batched"])
def test_one_element_x_containers(kind, kernel, batch_size):
    # A single-element x in any container returns a scalar. A one-element
    # Series used to fail in the kernels that branch on x, if not batched.
    sample = _asym_data(kernel, 100)
    bw = 0.1
    x0 = 0.3 if kernel.startswith("beta") else 1.5
    expected = _asym_estimate(kind, x0, sample, bw, kernel)
    for x in ([x0], (x0,), np.array([x0]), pd.Series([x0])):
        result = _asym_estimate(
            kind, x, sample, bw, kernel, batch_size=batch_size
        )
        assert np.ndim(result) == 0
        assert_allclose(result, expected, rtol=1e-12)

    # two elements are not reduced to a scalar
    x2 = pd.Series([x0, 1.1 * x0], index=[3, 7])
    expected = np.array(
        [_asym_estimate(kind, v, sample, bw, kernel) for v in x2]
    )
    result = _asym_estimate(kind, x2, sample, bw, kernel, batch_size=batch_size)
    assert result.shape == (2,)
    assert_allclose(result, expected, rtol=1e-12)


@pytest.mark.parametrize("kind", ["pdf", "cdf"])
def test_callable_kernel_receives_zero_dim_array(kind):
    # A 0-d array is not a scalar; main passed it through as an array, so a
    # callable can rely on receiving a non-scalar 0-d value.
    def array_kernel(x, sample, bw):
        assert not np.isscalar(x)
        assert np.ndim(x) == 0
        return np.ones(len(sample))

    estimate = getattr(kern, f"{kind}_kernel_asym")
    sample = np.linspace(0.1, 0.9, 100)
    result = estimate(np.array(0.5), sample, 0.05, array_kernel)
    assert np.ndim(result) == 0
    assert_allclose(result, 1.0)


@pytest.mark.parametrize("kind", ["pdf", "cdf"])
def test_callable_kernel_receives_list_sample(kind):
    # A list sample must reach the kernel as a list when the sample is not split.
    def list_kernel(x, sample, bw):
        assert isinstance(sample, list)
        return np.ones((len(x), len(sample)))

    estimate = getattr(kern, f"{kind}_kernel_asym")
    sample = list(np.linspace(0.1, 0.9, 1000))
    x = np.linspace(0.1, 0.9, 20)  # 2 * 10**4 >= 10**4 -> batched, n <= budget
    result = estimate(x, sample, 0.05, list_kernel)
    assert_allclose(result, 1.0)


@pytest.mark.parametrize("kind", ["pdf", "cdf"])
def test_batch_loop_two_column_weights(kind):
    # main accepted (n, 2) weights and returned (m, 2); the batched path keeps it.
    estimate = getattr(kern, f"{kind}_kernel_asym")
    sample = np.linspace(0.02, 0.98, 5000)
    x = np.array([0.2, 0.5, 0.8])
    weights = np.column_stack(
        [np.linspace(0.5, 1.5, 5000), np.linspace(1.5, 0.5, 5000)]
    )
    weights /= weights.sum(0)
    result = estimate(x, sample, 0.05, "beta", weights=weights)
    a = x[:, None] / 0.05 + 1
    b = (1 - x[:, None]) / 0.05 + 1
    values = (stats.beta.pdf if kind == "pdf" else stats.beta.sf)(
        sample[None, :], a, b
    )
    assert result.shape == (3, 2)
    assert_allclose(result, values @ weights, rtol=1e-12)


@pytest.mark.parametrize("kind", ["pdf", "cdf"])
@pytest.mark.parametrize("weighted", [False, True], ids=["unweighted", "weights"])
# 100 elements per kernel array split the evaluation points only, 10 elements
# split the sample into several blocks as well
@pytest.mark.parametrize("batch_size", [0.1, 0.01], ids=["split-x", "split-sample"])
@pytest.mark.parametrize("kernel", sorted(kern.kernel_dict_pdf))
def test_batch_loop_per_point_reference(kind, kernel, batch_size, weighted):
    # Independent reference: one call of the kernel function for each point
    # with scalar x, summed in extended precision, without any batching.
    kernel_func = getattr(kern, f"kernel_dict_{kind}")[kernel]
    bw = 0.05 if kernel.startswith("beta") else dict(kernels_rplus)[kernel]
    nobs = 30
    sample = _asym_data(kernel, nobs, seed=17)
    if kernel.startswith("beta"):
        # includes points inside the boundary region x < 2 * bw
        x = np.array([0.02, 0.08, 0.3, 0.5, 0.7, 0.93, 0.99])
    else:
        x = np.array([0.05, 0.2, 0.5, 1.0, 2.0, 4.0, 6.0])

    rng = np.random.default_rng(23)
    weights = rng.uniform(0.5, 1.5, size=nobs) if weighted else None
    if weighted:
        weights /= weights.sum()
    w = weights if weighted else np.full(nobs, 1 / nobs)
    w = w.astype(np.longdouble)

    expected = np.array(
        [
            np.sum(np.asarray(kernel_func(xi, sample, bw), np.longdouble) * w)
            for xi in x
        ],
        dtype=float,
    )
    result = _asym_estimate(
        kind, x, sample, bw, kernel, weights=weights, batch_size=batch_size
    )
    assert result.shape == x.shape
    assert_allclose(result, expected, rtol=1e-12)


@pytest.mark.parametrize("kernel", ["beta", "beta2"])
def test_beta_kernel_pdf_near_one_no_warning(kernel):
    # Near x = 1 the beta pdf underflows to 0 at sample points far from 1, and
    # scipy 1.8 warned "divide by zero"
    rng = np.random.default_rng(20261124)
    sample = rng.beta(2, 3, size=200)
    bw = 0.005
    # All in the boundary region of beta2, x > 1 - 2 * bw
    x = np.array([0.995, 0.999, 1.0])
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        pdf = kern.pdf_kernel_asym(x, sample, bw, kernel)
        pdf_scalar = [kern.pdf_kernel_asym(xi, sample, bw, kernel) for xi in x]
    # The kernels of Chen (1999): Beta(x / b + 1, (1 - x) / b + 1), and, in the
    # boundary region, Beta(x / b, rho(1 - x)) with
    # rho(z) = 2 b^2 + 2.5 - sqrt(4 b^4 + 6 b^2 + 2.25 - z^2 - z / b)
    if kernel == "beta":
        a, b = x / bw + 1, (1 - x) / bw + 1
    else:
        z = 1 - x
        a = x / bw
        b = 2 * bw**2 + 2.5 - np.sqrt(4 * bw**4 + 6 * bw**2 + 2.25 - z**2 - z / bw)
    log_pdf = (
        (a[:, None] - 1) * np.log(sample)
        + (b[:, None] - 1) * np.log1p(-sample)
        - special.betaln(a, b)[:, None]
    )
    expected = np.exp(log_pdf).mean(1)
    assert_allclose(pdf, expected, rtol=1e-10)
    assert_allclose(pdf_scalar, expected, rtol=1e-10)


@pytest.mark.parametrize("weighted", [False, True])
@pytest.mark.parametrize("kernel", sorted(_REF_KERNELS))
def test_kernel_distributions_r(kernel, weighted):
    # The density and the upper tail probability of the kernel distributions
    # at the sample points, averaged over the sample.  From stats, extraDistr
    # (bs, invgamma) and statmod (invgauss, recipinvgauss), see
    # results/generate_results_nonparametric.R.
    if kernel.startswith("beta"):
        sample, bw = _R_SAMPLE_UNIT, 0.05
        x = np.array([0.02, 0.1, 0.35, 0.6, 0.97])
    else:
        sample, bw = _R_SAMPLE_RPLUS, 0.1
        x = np.array([0.15, 0.5, 1.0, 2.5, 6.0])
    weights = np.arange(1, 11) / 55 if weighted else None
    prefix = "asym weights" if weighted else "asym"
    pdf = kern.pdf_kernel_asym(x, sample, bw, kernel, weights=weights)
    assert_allclose(pdf, NONPARAMETRIC[f"{prefix} d {kernel}"], rtol=1e-9)
    cdf = kern.cdf_kernel_asym(x, sample, bw, kernel, weights=weights)
    expected = NONPARAMETRIC[f"{prefix} p {kernel}"]
    # atol: pfatigue has an absolute error of about 1e-16 in the upper tail
    assert_allclose(cdf, expected, rtol=1e-9, atol=1e-15)
