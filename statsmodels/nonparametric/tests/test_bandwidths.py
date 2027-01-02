"""

Tests for bandwidth selection and calculation.

Author: Padarn Wilson
"""

from pathlib import Path

import numpy as np
from numpy.testing import assert_allclose
import pandas as pd
import pytest
from scipy import optimize, stats

from statsmodels.datasets import engel, nile, sunspots
from statsmodels.distributions.mixture_rvs import mixture_rvs
from statsmodels.nonparametric import kde_kernels as kernels
from statsmodels.nonparametric.bandwidths import (
    _bw_isj,
    _isj_fixed_point,
    _select_sigma,
    bw_isj,
    bw_normal_reference,
    select_bandwidth,
)
from statsmodels.nonparametric.kde import KDEUnivariate
from statsmodels.nonparametric.tests.results.r_results import NONPARAMETRIC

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


@pytest.mark.parametrize("rule", ["scott", "silverman", "normal_reference"])
def test_rules_of_thumb_2d(rule):
    # each column of a 2-d x gets the bandwidth of the column alone. The IQR
    # was computed from all values together, which gave the second column,
    # whose spread is 10 times larger, a bandwidth that was much too small.
    # More than half of the values of the third column are tied, so that its
    # IQR is 0 and its std is used.
    rng = np.random.default_rng(12267)
    x = np.column_stack(
        [
            rng.standard_normal(50),
            10 * rng.standard_normal(50),
            np.r_[np.zeros(30), rng.standard_normal(20)],
        ]
    )
    kern = kernels.Epanechnikov()
    expected = [select_bandwidth(x[:, j], rule, kern) for j in range(3)]
    for data in [x, pd.DataFrame(x)]:
        bw = select_bandwidth(data, rule, kern)
        assert isinstance(bw, np.ndarray)
        assert_allclose(bw, expected, rtol=1e-13)


@pytest.mark.parametrize("rule", ["scott", "silverman", "normal_reference"])
def test_rules_of_thumb_missing(rule, nullable_dtype):
    # pandas input with a missing value gives NaN for its column, as NaN in
    # an ndarray does. The std of a Series skipped the NaN, so that the
    # bandwidth was finite and wrong, and pd.NA in a DataFrame raised.
    rng = np.random.default_rng(12268)
    x = pd.DataFrame(rng.integers(0, 10, size=(40, 2)).astype(float))
    x.iloc[3, 0] = np.nan
    kern = kernels.Gaussian()
    expected = select_bandwidth(x.to_numpy(), rule, kern)
    assert np.isnan(expected[0])
    assert_allclose(
        expected[1], select_bandwidth(x[1].to_numpy(), rule, kern), rtol=1e-13
    )
    for data in [x, x.astype(nullable_dtype)]:
        assert_allclose(select_bandwidth(data, rule, kern), expected, rtol=1e-13)
        assert np.isnan(select_bandwidth(data[0], rule, kern))


def test_select_bandwidth_unknown():
    with pytest.raises(ValueError, match="bw must be one of"):
        select_bandwidth(Xi, "bogus", kernels.Gaussian())


@pytest.mark.parametrize("bw", [None, 1.5, b"scott"])
def test_select_bandwidth_not_a_string(bw):
    with pytest.raises(TypeError, match="bw must be a string"):
        select_bandwidth(Xi, bw, kernels.Gaussian())


def test_weighted_quantiles_hand_computed():
    from statsmodels.nonparametric.bandwidths import (
        _effective_nobs,
        _weighted_quantiles,
    )

    # x = 1, 2, 3 with weights 1, 1, 2: normalized weights 1/4, 1/4, 1/2,
    # n = 1 / (1/16 + 1/16 + 1/4) = 8/3 and cumulative weights
    # t = 0, 1/4, 1/2, 1. For p = 1/2, h = (n - 1) * p + 1 = 11/6, and
    # F(t) = clip(n * t - h + 1, 0, 1) is 0, 0, 1/2, 1, so that the quantile
    # is (2 + 3) / 2. p = 1/4 and 3/4 give 11/6 and 35/12 in the same way.
    x = np.array([3.0, 1.0, 2.0])
    weights = np.array([2.0, 1.0, 1.0])
    assert_allclose(_effective_nobs(weights), 8 / 3, rtol=1e-14)
    assert_allclose(
        _weighted_quantiles(x, weights, [0.25, 0.5, 0.75]),
        [11 / 6, 5 / 2, 35 / 12],
        rtol=1e-14,
    )


@pytest.mark.parametrize("value", [1.0, 3.7])
def test_weighted_quantiles_equal_and_zero_weights(value):
    from statsmodels.nonparametric.bandwidths import (
        _effective_nobs,
        _weighted_quantiles,
    )

    rng = np.random.default_rng(10741)
    x = rng.standard_normal(57)
    probs = [0.05, 0.25, 0.5, 0.75, 0.95]
    # equal weights give the linear interpolation of np.quantile, and the
    # effective number of observations is the number of observations. atol
    # for the median close to 0: the interpolation weights are computed from
    # cumulative weights, with rounding errors of 1e-15 times the data.
    weights = np.full(57, value)
    assert_allclose(
        _weighted_quantiles(x, weights, probs),
        np.quantile(x, probs),
        rtol=1e-13,
        atol=1e-14,
    )
    assert_allclose(_effective_nobs(weights), 57, rtol=1e-14)
    # observations with weight zero have no effect
    weights[::3] = 0
    keep = weights > 0
    assert_allclose(
        _weighted_quantiles(x, weights, probs),
        np.quantile(x[keep], probs),
        rtol=1e-13,
        atol=1e-14,
    )
    assert_allclose(_effective_nobs(weights), keep.sum(), rtol=1e-14)


def test_weighted_select_sigma():
    from statsmodels.nonparametric.bandwidths import _weighted_select_sigma

    rng = np.random.default_rng(10742)
    # uniform data, whose std is smaller than the normalized IQR
    x = rng.uniform(size=80)
    weights = rng.uniform(0.5, 2.0, size=80)
    mean = np.sum(weights * x) / weights.sum()
    denom = weights.sum() - np.sum(weights**2) / weights.sum()
    std = np.sqrt(np.sum(weights * (x - mean) ** 2) / denom)
    assert_allclose(_weighted_select_sigma(x, weights), std, rtol=1e-13)
    # the variance of reliability weights of np.cov
    assert_allclose(std**2, np.cov(x, aweights=weights), rtol=1e-13)
    # Cauchy data, whose normalized IQR is smaller than the std, with equal
    # weights and with weight zero for every fourth observation
    x = rng.standard_cauchy(size=80)
    assert _select_sigma(x) < np.std(x, ddof=1)
    assert_allclose(
        _weighted_select_sigma(x, np.full(80, 2.5)), _select_sigma(x), rtol=1e-13
    )
    weights = np.ones(80)
    weights[::4] = 0
    keep = weights > 0
    assert _select_sigma(x[keep]) < np.std(x[keep], ddof=1)
    assert_allclose(
        _weighted_select_sigma(x, weights), _select_sigma(x[keep]), rtol=1e-13
    )
    # 20 of the total weight 23 on one value: the weighted IQR is 0 and the
    # std is used, as without weights
    x = np.array([4.6] * 10 + [5.67, 6.2, 7.43])
    weights = np.array([2.0] * 10 + [1.0, 1.0, 1.0])
    assert_allclose(
        _weighted_select_sigma(x, weights),
        np.sqrt(np.cov(x, aweights=weights)),
        rtol=1e-13,
    )
    # the percentile is validated as without weights
    for percentile in [0, 50]:
        with pytest.raises(ValueError, match="between 0 and 50"):
            _weighted_select_sigma(x, weights, percentile=percentile)


@pytest.mark.parametrize("rule", ["scott", "silverman", "normal_reference"])
def test_select_bandwidth_weights(rule):
    from statsmodels.nonparametric.bandwidths import _weighted_quantiles

    rng = np.random.default_rng(10743)
    x = rng.standard_normal(70)
    weights = rng.uniform(0.5, 2.0, size=70)
    kern = kernels.Epanechnikov()
    constant = {"scott": 1.059, "silverman": 0.9}.get(
        rule, kern.normal_reference_constant
    )
    nobs = weights.sum() ** 2 / np.sum(weights**2)
    std = np.sqrt(np.cov(x, aweights=weights))
    lower, upper = _weighted_quantiles(x, weights, [0.25, 0.75])
    expected = constant * min(std, (upper - lower) / 1.349) * nobs ** (-0.2)
    actual = select_bandwidth(x, rule, kern, weights=weights)
    assert_allclose(actual, expected, rtol=1e-13)
    # only the relative weights matter
    assert_allclose(select_bandwidth(x, rule, kern, weights=7 * weights), actual)
    # equal weights give exactly the bandwidth without weights, since they
    # use the rule without weights; the weighted formulas differ in the last
    # digits
    unweighted = select_bandwidth(x, rule, kern)
    for value in [1.0, 3.7]:
        equal = np.full(70, value)
        np.testing.assert_equal(
            select_bandwidth(x, rule, kern, weights=equal), unweighted
        )
    # observations with weight zero have no effect
    weights = np.ones(70)
    weights[:10] = 0
    assert_allclose(
        select_bandwidth(x, rule, kern, weights=weights),
        select_bandwidth(x[10:], rule, kern),
        rtol=1e-13,
    )
    if rule == "normal_reference":
        # the Gaussian kernel is the default
        assert_allclose(
            select_bandwidth(x, rule, None, weights=weights),
            select_bandwidth(x[10:], rule, kernels.Gaussian()),
            rtol=1e-13,
        )


@pytest.mark.parametrize(
    "weights, match",
    [
        ([1.0, 2.0, -1.0, 1.0, 1.0], "finite and non-negative"),
        ([1.0, np.nan, 1.0, 1.0, 1.0], "finite and non-negative"),
        ([0.0] * 5, "positive sum"),
        ([1.0, 2.0, 3.0], "shape"),
    ],
)
def test_select_bandwidth_weights_invalid(weights, match):
    with pytest.raises(ValueError, match=match):
        select_bandwidth(Xi[:5], "scott", None, weights=weights)


def test_select_bandwidth_weights_unsupported_rule(monkeypatch):
    from statsmodels.nonparametric import bandwidths

    monkeypatch.setitem(bandwidths.bandwidth_funcs, "custom", lambda x, kern: 1.0)
    weights = np.linspace(1.0, 2.0, 5)
    with pytest.raises(ValueError, match="Bandwidth custom does not support"):
        select_bandwidth(Xi[:5], "custom", None, weights=weights)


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


def _isj_data(name):
    if name == "xi":
        fname = Path(__file__).parent / "Xi_test_data.csv"
        return np.loadtxt(fname, delimiter=",")[:, 0]
    if name == "nile":
        return nile.load_pandas().data["volume"].to_numpy(dtype=float)
    if name == "sunspots":
        return sunspots.load_pandas().data["SUNACTIVITY"].to_numpy(dtype=float)
    return engel.load_pandas().data[name].to_numpy(dtype=float)


# Reference values are from botev() in the R package provenance 4.4, which
# uses 512 bins. All data except for xi have ties.
#
# library(provenance)
# xi <- read.csv("nonparametric/tests/Xi_test_data.csv", header=FALSE)[, 1]
# nile <- read.csv("datasets/nile/nile.csv")$volume
# engel <- read.csv("datasets/engel/engel.csv")
# sunspots <- read.csv("datasets/sunspots/sunspots.csv")$SUNACTIVITY
# for (x in list(xi, nile, engel$income, engel$foodexp, sunspots)) {
#     cat(sprintf("%.15g", botev(x)), "\n")
# }
ISJ_R = {
    "xi": 0.212842429629364,
    "nile": 78.2881681228895,
    "income": 97.2809635698703,
    "foodexp": 78.1933644270126,
    "sunspots": 4.91338904146496,
}


class TestBandwidthISJ:
    @pytest.mark.parametrize("name", list(ISJ_R))
    def test_r_provenance(self, name):
        x = _isj_data(name)
        assert_allclose(_bw_isj(x, gridsize=512), ISJ_R[name], rtol=1e-10)

    @pytest.mark.parametrize("name", list(ISJ_R))
    def test_unbinned(self, name):
        # the default grid is fine enough to agree with the solution that
        # uses the cosine series coefficients of the data without binning
        x = _isj_data(name)
        grid_range = 1.2 * np.ptp(x)
        u = (x - x.min()) / grid_range + 1 / 12
        k = np.arange(1, 2**12)
        a2 = np.cos(np.pi * np.outer(k, u)).mean(1) ** 2
        args = (len(np.unique(x)), k.astype(float) ** 2, a2)
        t_star = optimize.brentq(_isj_fixed_point, 0, 0.1, args=args, xtol=1e-200)
        assert_allclose(bw_isj(x), np.sqrt(t_star) * grid_range, rtol=5e-4)
        # 512 bins are too coarse for the skewed income data
        if name == "income":
            assert abs(ISJ_R[name] / bw_isj(x) - 1) > 0.03

    def test_equivariance(self):
        x = _isj_data("xi")
        bw = bw_isj(x)
        assert_allclose(bw_isj(10 * x + 3), 10 * bw, rtol=1e-10)
        assert_allclose(bw_isj(-0.25 * x), 0.25 * bw, rtol=1e-10)

    def test_select_bandwidth(self):
        x = _isj_data("xi")
        bw = bw_isj(x)
        kern = kernels.Gaussian()
        assert_allclose(bw_isj(x, kern), bw, rtol=1e-13)
        assert_allclose(select_bandwidth(x, "isj", kern), bw, rtol=1e-13)
        assert_allclose(select_bandwidth(x[:, None], "ISJ", kern), bw, rtol=1e-13)
        # bimodal data, the normal reference bandwidth is larger
        assert bw < 0.8 * select_bandwidth(x, "normal_reference", kern)

    @pytest.mark.parametrize("fft", [True, False])
    def test_kde_univariate(self, fft):
        x = _isj_data("xi")
        bw = bw_isj(x)
        kde = KDEUnivariate(x).fit(bw="isj", fft=fft)
        assert kde.bw_method == "isj"
        assert_allclose(kde.bw, bw, rtol=1e-13)
        kde2 = KDEUnivariate(x).fit(bw=bw, fft=fft)
        assert_allclose(kde.density, kde2.density, rtol=1e-13)
        kde3 = KDEUnivariate(x).fit(bw="isj", fft=fft, adjust=2)
        assert_allclose(kde3.bw, 2 * bw, rtol=1e-13)

    @pytest.mark.parametrize(
        "kern", [kernels.Epanechnikov(), kernels.Biweight(), kernels.Uniform()]
    )
    def test_kernel_not_gaussian(self, kern):
        x = _isj_data("xi")
        with pytest.raises(ValueError, match="only available for the Gaussian"):
            bw_isj(x, kern)
        with pytest.raises(ValueError, match="only available for the Gaussian"):
            select_bandwidth(x, "isj", kern)

    def test_kde_univariate_kernel_not_gaussian(self):
        x = _isj_data("xi")
        with pytest.raises(ValueError, match="only available for the Gaussian"):
            KDEUnivariate(x).fit(kernel="epa", bw="isj", fft=False)

    @pytest.mark.parametrize(
        "x",
        [
            np.array([1.0, 2.0]),
            np.arange(10.0),
            np.linspace(0, 1, 50),
            np.repeat([1.0, 2.0, 3.0, 4.0], 30),
        ],
    )
    def test_no_solution(self, x):
        with pytest.raises(RuntimeError, match="fixed point equation has no"):
            bw_isj(x)
        with pytest.raises(RuntimeError, match="fixed point equation has no"):
            KDEUnivariate(x).fit(bw="isj")

    def test_root_bracket(self):
        # The root is searched for in (0, 0.1] on the squared bandwidth scale
        # relative to the grid. For these samples it is between 0.05 and 0.1,
        # and the second one has no root in (0, 0.1] but has one below 0.2.
        x = np.array([-1.14, -1.07, -0.76, 0.77, -1.04, -1.03, -0.39, 1.39])
        grid_range = 1.2 * (x.max() - x.min())
        t_star = (bw_isj(x) / grid_range) ** 2
        assert 0.05 < t_star < 0.1
        x = np.array([0.35, 0.82, 0.33, -1.3, 0.91, 0.45, -0.54, 0.58])
        with pytest.raises(RuntimeError, match="fixed point equation has no"):
            bw_isj(x)

    def test_failed_refit_keeps_bw_method(self):
        x = _isj_data("xi")
        kde = KDEUnivariate(x).fit(bw="scott")
        bw = kde.bw
        kde.endog = np.arange(10.0)
        with pytest.raises(RuntimeError, match="fixed point equation has no"):
            kde.fit(bw="isj")
        assert kde.bw_method == "scott"
        assert kde.bw == bw

    @pytest.mark.parametrize("x", [np.ones(1), np.ones(20)])
    def test_bandwidth_zero(self, x):
        assert bw_isj(x) == 0
        with pytest.raises(RuntimeError, match="Selected KDE bandwidth is 0"):
            select_bandwidth(x, "isj", kernels.Gaussian())

    def test_2d(self):
        x = _isj_data("xi")
        with pytest.raises(ValueError, match="x is required to have ndim 1"):
            bw_isj(np.column_stack((x, x)))


@pytest.mark.parametrize("key", ["z", "z3"])
def test_scott_and_weighted_rules_r(key):
    # stats::bw.nrd, and with weights cov.wt and the weighted type 7 quantiles
    # (Akinshin 2023) of cNORM, but with Kish's effective number of
    # observations, see results/generate_results_nonparametric.R.  The spread
    # of z is the standard deviation, that of z3 the interquartile range.
    i = np.arange(1, 31)
    x = 2 * np.sin(1.3 * i) + 0.05 * i
    if key == "z3":
        x = x**3
    # bw.nrd has the constant 1.06 and IQR / 1.34, statsmodels has 1.059 and
    # IQR / 1.349
    nrd, sd, iqr = NONPARAMETRIC[f"bw.nrd {key}"]
    assert (iqr / 1.34 < sd) == (key == "z3")
    factor = 1.059 / 1.06 * (1.34 / 1.349 if key == "z3" else 1)
    assert_allclose(select_bandwidth(x, "scott", None), factor * nrd, rtol=1e-12)

    weights = 1.0 + i % 4
    sd, iqr, nobs = NONPARAMETRIC[f"bw weights {key}"]
    assert (iqr / 1.349 < sd) == (key == "z3")
    spread = min(sd, iqr / 1.349)
    for rule, constant in [("scott", 1.059), ("silverman", 0.9)]:
        result = select_bandwidth(x, rule, None, weights=weights)
        assert_allclose(result, constant * spread * nobs ** (-0.2), rtol=1e-12)


@pytest.mark.parametrize("key", ["gau", "epa", "biw", "triw", "uni", "cos", "tric"])
def test_normal_reference_constant_r(key):
    # the constant of the rule from the roughness and variance of the kernels
    # of evmix, see results/generate_results_nonparametric.R
    i = np.arange(1, 31)
    x = 2 * np.sin(1.3 * i) + 0.05 * i
    roughness, variance = NONPARAMETRIC[f"kernel {key}"][:2]
    constant = 2 * (np.sqrt(np.pi) * roughness / (12 * variance**2)) ** 0.2
    kernel = {
        "gau": kernels.Gaussian,
        "epa": kernels.Epanechnikov,
        "biw": kernels.Biweight,
        "triw": kernels.Triweight,
        "uni": kernels.Uniform,
        "cos": kernels.Cosine,
        "tric": kernels.Tricube,
    }[key]()
    sd = NONPARAMETRIC["bw.nrd z"][1]
    result = select_bandwidth(x, "normal_reference", kernel)
    assert_allclose(result, constant * sd * 30 ** (-0.2), rtol=1e-6)
