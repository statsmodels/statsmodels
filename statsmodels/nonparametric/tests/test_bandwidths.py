"""

Tests for bandwidth selection and calculation.

Author: Padarn Wilson
"""

import numpy as np
from numpy.testing import assert_allclose
import pytest
from scipy import stats

from statsmodels.distributions.mixture_rvs import mixture_rvs
from statsmodels.nonparametric import _kde_kernels as kernels
from statsmodels.nonparametric.bandwidths import (
    _select_sigma,
    bw_normal_reference,
    select_bandwidth,
)

# setup test data
RANDOM_STATE = np.random.RandomState(12345)
Xi = mixture_rvs(
    [0.25, 0.75],
    size=200,
    dist=[stats.norm, stats.norm],
    kwargs=(dict(loc=-1, scale=0.5), dict(loc=1, scale=0.5)),
    rng=RANDOM_STATE,
)


class TestBandwidthCalculation:

    def test_calculate_bandwidth_gaussian(self):

        bw_expected = [0.29774853596742024, 0.25304408155871411, 0.29781147113698891]

        kern = kernels.Gaussian()

        bw_calc = [0, 0, 0]
        for ii, bw in enumerate(["scott", "silverman", "normal_reference"]):
            bw_calc[ii] = select_bandwidth(Xi, bw, kern)

        assert_allclose(bw_expected, bw_calc)

    def test_calculate_normal_reference_bandwidth(self):
        # Should be the same as the Gaussian Kernel
        bw_expected = 0.29781147113698891
        bw = bw_normal_reference(Xi)
        assert_allclose(bw, bw_expected)


@pytest.mark.parametrize("percentile", [40, 45])
def test_select_sigma_percentile(percentile):
    # the inter-percentile range must be normalized by the same range of the
    # standard normal, otherwise a non-default percentile badly understates
    # the dispersion of normal data
    rs = np.random.RandomState(12345)
    x = rs.standard_normal(50000)
    assert_allclose(
        _select_sigma(x, percentile=percentile), np.std(x, ddof=1), rtol=0.02
    )


def test_select_sigma_default_normalization():
    # the default keeps Silverman's rounded constant, so bandwidths that
    # depend on it are unchanged
    rs = np.random.RandomState(12345)
    x = rs.standard_normal(500)
    iqr = stats.scoreatpercentile(x, 75) - stats.scoreatpercentile(x, 25)
    expected = np.minimum(np.std(x, ddof=1), iqr / 1.349)
    assert_allclose(_select_sigma(x), expected, rtol=0, atol=0)


# sigma = min(sd(x), IQR(x) / 1.349) and bw.nrd0(x) from R 4.6.2. R's IQR
# interpolates the quartiles linearly, as here. bw.nrd0 is
# 0.9 * min(sd(x), IQR(x) / 1.34) * n ** (-1/5), with sd(x) if the IQR is
# zero, so it is Silverman's rule here up to the factor 1.34 / 1.349 when the
# IQR is the smaller of the two.
R_RULES_OF_THUMB = {
    # bimodal, sd(x) < IQR(x) / 1.349
    "sd": (
        [-2.31, -1.87, -1.62, -1.45, -1.12, -0.98, 0.41, 0.77, 0.93, 1.08]
        + [1.26, 1.44, 1.71, 1.95, 2.38],
        1.5624029112693234,
        0.81812054151717739,
    ),
    # heavy tails, IQR(x) / 1.34 < sd(x)
    "iqr": (
        [-6.2, -1.9, -0.71, -0.42, -0.28, -0.15, -0.04, 0.03, 0.12, 0.25]
        + [0.37, 0.58, 0.86, 2.1, 7.4],
        0.6115641215715345,
        0.32238394676930654 * 1.34 / 1.349,
    ),
    # more than half of the observations are tied, IQR(x) = 0
    "iqr0": (
        [4.6] * 10 + [5.67, 6.2, 7.43],
        0.88444318279341372,
        0.47656679319236483,
    ),
}


@pytest.mark.parametrize("case", list(R_RULES_OF_THUMB))
def test_rules_of_thumb_r(case):
    x, sigma, bw_nrd0 = R_RULES_OF_THUMB[case]
    n = len(x)
    kern = kernels.Gaussian()
    assert_allclose(select_bandwidth(x, "silverman", kern), bw_nrd0, rtol=1e-13)
    assert_allclose(
        select_bandwidth(np.array(x), "Silverman", None),
        0.9 * sigma * n ** (-0.2),
        rtol=1e-13,
    )
    assert_allclose(
        select_bandwidth(x, "scott", kern), 1.059 * sigma * n ** (-0.2), rtol=1e-13
    )
    # the gaussian kernel's constant is 2 * (1 / 24) ** (1 / 5) = 1.0592
    expected = 2 * (1 / 24) ** 0.2 * sigma * n ** (-0.2)
    assert_allclose(bw_normal_reference(x), expected, rtol=1e-13)
    assert_allclose(select_bandwidth(x, "normal_reference", kern), expected, rtol=1e-13)


def test_select_bandwidth_unknown():
    with pytest.raises(ValueError, match="Bandwidth bogus not understood"):
        select_bandwidth(Xi, "bogus", kernels.Gaussian())


class CheckNormalReferenceConstant:

    def test_calculate_normal_reference_constant(self):
        const = self.constant
        kern = self.kern
        assert_allclose(const, kern.normal_reference_constant, 1e-2)


class TestEpanechnikov(CheckNormalReferenceConstant):

    kern = kernels.Epanechnikov()
    constant = 2.34


class TestGaussian(CheckNormalReferenceConstant):

    kern = kernels.Gaussian()
    constant = 1.06


class TestBiweight(CheckNormalReferenceConstant):

    kern = kernels.Biweight()
    constant = 2.78


class TestTriweight(CheckNormalReferenceConstant):

    kern = kernels.Triweight()
    constant = 3.15


# Rule of thumb constants of Hansen (2009), Table 1, to two decimals
HANSEN_CONSTANTS = {
    "Gaussian": 1.06,
    "Uniform": 1.84,
    "Epanechnikov": 2.34,
    "Biweight": 2.78,
    "Triweight": 3.15,
}


@pytest.mark.parametrize(
    "name",
    [
        "Gaussian",
        "Uniform",
        "Triangular",
        "Epanechnikov",
        "Biweight",
        "Triweight",
        "Cosine",
        "Cosine2",
        "Tricube",
    ],
)
def test_normal_reference_constant_closed_form(name):
    # C = 2 * (sqrt(pi) * R(k) / (12 * kappa(k) ** 2)) ** (1 / 5) for a
    # second order kernel k with roughness R(k), the integral of k ** 2, and
    # second moment kappa(k), both integrated here with the trapezoidal rule
    kern = getattr(kernels, name)()
    lo, hi = (-10.0, 10.0) if kern.domain is None else kern.domain
    u = np.linspace(lo, hi, 400001)
    k = kern(u)
    assert_allclose(np.trapezoid(k, u), 1, rtol=1e-9)
    roughness = np.trapezoid(k**2, u)
    kappa = np.trapezoid(u**2 * k, u)
    const = 2 * (np.sqrt(np.pi) * roughness / (12 * kappa**2)) ** 0.2
    assert_allclose(kern.normal_reference_constant, const, rtol=1e-9)
    if name in HANSEN_CONSTANTS:
        # the published constants are rounded to two decimals
        assert_allclose(const, HANSEN_CONSTANTS[name], atol=0.005)
    # the second use of the constant reads its cached value
    x, sigma, _ = R_RULES_OF_THUMB["iqr"]
    assert_allclose(
        bw_normal_reference(x, kern), const * sigma * len(x) ** (-0.2), rtol=1e-9
    )


class BandwidthZero:

    def test_bandwidth_zero(self):

        kern = kernels.Gaussian()
        for bw in ["scott", "silverman", "normal_reference"]:
            with pytest.raises(RuntimeError, match="Selected KDE bandwidth is 0"):
                select_bandwidth(self.xx, bw, kern)


class TestAllBandwidthZero(BandwidthZero):

    xx = np.ones((100, 3))


class TestAnyBandwidthZero(BandwidthZero):
    rs = np.random.RandomState(328193821)
    xx = rs.normal(size=(100, 3))
    xx[:, 0] = 1.0
