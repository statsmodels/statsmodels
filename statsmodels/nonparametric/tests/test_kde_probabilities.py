"""Independent mixture integrals for KDE probabilities."""

import math
import warnings

import numpy as np
from numpy.testing import assert_allclose
import pytest
from scipy import integrate, optimize, stats

from statsmodels.nonparametric import kde
from statsmodels.nonparametric.kde import (
    _GAUSSIAN_D7,
    _KERNEL_SLOPE,
    KDEUnivariate,
    _kernel_cdf,
    kernel_switch,
)

KERNELS = tuple(kernel_switch)


@pytest.mark.parametrize("kernel", KERNELS)
@pytest.mark.parametrize("weighted", [False, True])
def test_probabilities_against_integrated_kernel(kernel, weighted):
    # Integrate each original kernel separately, not the mixture algorithm.
    data = np.array([-2.0, -0.2, 0.4, 1.8])
    weights = np.array([0.0, 1.0, 3.0, 2.0]) if weighted else None
    model = KDEUnivariate(data).fit(
        kernel=kernel, bw=0.65, fft=False, weights=weights, gridsize=37, cut=1.5
    )
    kern = kernel_switch[kernel]()
    lower, upper = (-np.inf, np.inf) if kern.domain is None else kern.domain
    normalized = (
        np.ones(len(data)) / len(data) if weights is None else weights / weights.sum()
    )

    def integral(a, b):
        points = [0.0] if np.isfinite(a) and np.isfinite(b) and a < 0 < b else None
        return integrate.quad(
            lambda value: float(kern(np.asarray(value))),
            a,
            b,
            epsabs=2e-13,
            epsrel=2e-13,
            points=points,
        )[0]

    cdf, sf = [], []
    for point in model.support:
        z = (point - data) / model.bw
        left, right = [], []
        for value in z:
            cut = min(max(value, lower), upper)
            left.append(integral(lower, cut))
            right.append(integral(cut, upper))
        cdf.append(np.dot(normalized, left))
        sf.append(np.dot(normalized, right))
    # Quadrature's absolute error controls probabilities near zero.
    assert_allclose(model.cdf, cdf, rtol=2e-11, atol=2e-13)
    assert_allclose(model.sf, sf, rtol=2e-11, atol=2e-13)
    assert_allclose(model.cdf + model.sf, 1.0, rtol=0, atol=4e-15)
    assert np.all(np.diff(model.cdf) >= -4e-15)


# The cdf of each kernel with bandwidth 1 at z = -1, -0.75, ..., 1 and at
# z = -1 + 2**-20, -1 + 2**-10, 1 - 2**-10, 1 - 2**-20, all times the half
# width of its support (0.5 for cos2, 1 for the others), integrated from the
# lower end of the support with Rmpfr::integrateR at 256 bits (Romberg,
# split at 0, rel.tol = 1e-40) in R 4.6.2
KERNEL_CDF = {
    "uni": """
        0.0 0.125 0.25 0.375 0.5 0.625 0.75 0.875 1.0 4.76837158203125e-07
        0.00048828125 0.99951171875 0.9999995231628418
    """,
    "tri": """
        0.0 0.03125 0.125 0.28125 0.5 0.71875 0.875 0.96875 1.0
        4.547473508864641e-13 4.76837158203125e-07 0.9999995231628418
        0.9999999999995453
    """,
    "epa": """
        0.0 0.04296875 0.15625 0.31640625 0.5 0.68359375 0.84375 0.95703125
        1.0 6.821208094892617e-13 7.150229066610336e-07 0.9999992849770933
        0.9999999999993179
    """,
    "biw": """
        0.0 0.01605224609375 0.103515625 0.27520751953125 0.5
        0.72479248046875 0.896484375 0.98394775390625 1.0
        1.084201397003828e-18 1.1633007335198897e-09 0.9999999988366992 1.0
    """,
    "triw": """
        0.0 0.0062389373779296875 0.070556640625 0.24302101135253906 0.5
        0.7569789886474609 0.929443359375 0.9937610626220703 1.0
        1.8094555192006947e-24 1.9871891403211197e-12 0.9999999999980128 1.0
    """,
    "cos": """
        0.0 0.038060233744356624 0.14644660940672624 0.30865828381745514 0.5
        0.6913417161825449 0.8535533905932737 0.9619397662556434 1.0
        5.610220569614917e-13 5.882741490450354e-07 0.9999994117258509
        0.999999999999439
    """,
    "cos2": """
        0.0 0.012460460480361741 0.09084505690810467 0.26246046048036176 0.5
        0.7375395395196382 0.9091549430918954 0.9875395395196382 1.0
        7.13376435548585e-19 7.659817546189285e-10 0.9999999992340183 1.0
    """,
    "tric": """
        0.0 0.012358100325972945 0.10560136959876543 0.28645992279052734 0.5
        0.7135400772094727 0.8943986304012346 0.987641899674027 1.0
        4.825209195851691e-24 5.292964746292868e-12 0.999999999994707 1.0
    """,
}


def _kernel_cdf_reference(kernel):
    values = np.array(KERNEL_CDF[kernel].split(), dtype=float)
    return values[:9], values[9:]


@pytest.mark.parametrize("kernel", list(KERNEL_CDF))
def test_kernel_cdf_against_high_precision_integrals(kernel):
    half = 0.5 if kernel == "cos2" else 1.0
    on_grid, in_tails = _kernel_cdf_reference(kernel)
    # one observation at 0 with bandwidth 1: the cdf of the estimate is the
    # cdf of the kernel, on a grid from -half to half
    model = KDEUnivariate([0.0]).fit(
        kernel=kernel, bw=1.0, fft=False, gridsize=9, cut=half
    )
    # atol for the grid point at 0
    assert_allclose(model.support, np.linspace(-half, half, 9), atol=1e-16)
    assert_allclose(model.cdf, on_grid, rtol=2e-15)
    # the kernels are symmetric, so sf(z) = cdf(-z)
    assert_allclose(model.sf, on_grid[::-1], rtol=2e-15)
    # close to the ends of the support only the tail is computed, not
    # 1 minus the rest
    z = half * np.array([-1 + 2.0**-20, -1 + 2.0**-10, 1 - 2.0**-10, 1 - 2.0**-20])
    kern = kernel_switch[kernel]()
    assert_allclose(_kernel_cdf(kern, z), in_tails, rtol=2e-15)
    assert_allclose(_kernel_cdf(kern, -z), in_tails[::-1], rtol=2e-15)
    # the two halves meet at 0 without a step down, although the tail of
    # the cosine kernel at 0, sin(pi / 4)**2, rounds to 0.5 + 2**-53
    center = _kernel_cdf(kern, np.array([-1e-300, 0.0, 1e-300]))
    assert np.all(np.diff(center) >= 0)
    assert center[1] <= 0.5


@pytest.mark.parametrize("kernel", KERNELS)
@pytest.mark.parametrize("weighted", [False, True])
def test_cdf_in_unit_interval_and_cumhazard(kernel, weighted):
    # GH 3400: the numerical integration gave a cdf above 1 for the bounded
    # kernels, so that cumhazard = -log(1 - cdf) was nan in the right tail
    rng = np.random.default_rng(3400)
    x = rng.standard_normal(300)
    weights = rng.uniform(0.5, 2.0, 300) if weighted else None
    model = KDEUnivariate(x).fit(kernel=kernel, weights=weights, fft=False)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        cdf, sf, cumhazard = model.cdf, model.sf, model.cumhazard
    assert cdf.min() >= 0
    assert cdf.max() <= 1
    assert np.all(np.diff(cdf) >= 0)
    # atol for the rounding errors of the two sums
    assert_allclose(cdf + sf, 1.0, rtol=0, atol=1e-15)
    # sf is 0 and cumhazard inf past the support of the kernel of the largest
    # observation
    kern = kernel_switch[kernel]()
    upper = np.inf if kern.domain is None else x.max() + kern.domain[1] * model.bw
    past = model.support >= upper
    assert np.all(np.isinf(cumhazard[past]))
    assert np.all(np.isfinite(cumhazard[~past]))
    assert_allclose(np.exp(-cumhazard), sf, rtol=1e-14)


@pytest.mark.parametrize("kernel", KERNELS)
def test_weighted_probabilities_not_above_one(kernel):
    # The weights normalized by 0.3 + 0.3 + 0.3 + 0.1 = 1 - 2**-53 sum to
    # 1 + 2**-52, so the sums of the weighted probabilities exceed 1 by a
    # rounding error at the ends of the support. cut=10 so that the
    # Gaussian kernel is also 1 there in double precision.
    model = KDEUnivariate([0.0, 1.0, 2.0, 3.0]).fit(
        kernel=kernel, weights=[0.3, 0.3, 0.3, 0.1], bw=0.5, cut=10, fft=False
    )
    assert model.cdf.max() <= 1
    assert model.sf.max() <= 1
    assert_allclose([model.cdf[-1], model.sf[0]], 1.0, rtol=1e-15)


def test_weighted_probabilities_reach_one():
    # 49 equal weights, normalized, sum to 1 - 2**-53. The cdf and the sf are
    # relative to the total mass, so that they are 1 beyond the reach of the
    # observations.
    data = np.linspace(-1.0, 1.0, 49)
    model = KDEUnivariate(data).fit(
        kernel="epa", bw=0.5, weights=np.ones(49), fft=False, gridsize=20, cut=2
    )
    assert math.fsum(model.kernel.weights) < 1
    # exact: every observation is below or above the ends of the support by
    # more than the half width of the kernel
    np.testing.assert_equal([model.cdf[-1], model.sf[0]], [1.0, 1.0])
    np.testing.assert_equal([model.cdf[0], model.sf[-1]], [0.0, 0.0])


@pytest.mark.parametrize("kernel", KERNELS)
@pytest.mark.parametrize("weighted", [False, True])
def test_ppf_inverts_cdf(kernel, weighted):
    rng = np.random.default_rng(11867)
    x = np.r_[rng.standard_normal(150), 6.0 + rng.standard_normal(50)]
    weights = rng.uniform(0.5, 2.0, x.size) if weighted else None
    model = KDEUnivariate(x).fit(
        kernel=kernel, bw=0.4, weights=weights, fft=False, gridsize=64
    )
    prob = np.r_[1e-12, 1e-6, np.sort(rng.uniform(size=40)), 1 - 1e-6, 1 - 1e-12]
    quantiles = model.ppf(prob)
    assert np.all(np.diff(quantiles) > 0)
    mass = np.full(x.size, 1 / x.size) if weights is None else weights / weights.sum()
    # _kernel_cdf is checked against the integrals of the kernels above
    z = (quantiles[:, None] - x) / model.bw
    cdf = _kernel_cdf(kernel_switch[kernel](), z) @ mass
    # atol: brentq stops within 1e-12 bandwidths of the root, where the
    # density is at most of the order of 1 / bw
    assert_allclose(cdf, prob, rtol=0, atol=1e-10)


@pytest.mark.parametrize("gridsize", [5, 9])
@pytest.mark.parametrize("kernel", ["gau", "uni", "tri"])
def test_ppf_one_observation(kernel, gridsize):
    # The estimate from one observation is the kernel, with closed-form
    # quantiles. The interpolation of the grid cdf needs 8 points.
    model = KDEUnivariate([2.0]).fit(
        kernel=kernel, bw=0.5, fft=False, gridsize=gridsize
    )
    prob = np.array([1e-10, 0.01, 0.3, 0.5, 0.8, 0.9999])
    if kernel == "gau":
        z = stats.norm.ppf(prob)
    elif kernel == "uni":
        z = 2 * prob - 1
    else:
        z = np.where(prob <= 0.5, np.sqrt(2 * prob) - 1, 1 - np.sqrt(2 * (1 - prob)))
    # atol: brentq stops within 1e-12 bandwidths of the root
    assert_allclose(model.ppf(prob), 2.0 + 0.5 * z, rtol=0, atol=2e-12)


@pytest.mark.parametrize("kernel", KERNELS)
@pytest.mark.parametrize("weighted", [False, True])
def test_ppf_ends_of_the_support(kernel, weighted):
    x = np.array([-3.0, -1.0, 0.0, 0.5, 2.0, 4.0])
    # zero weights on the extreme observations, which then do not bound the
    # support
    weights = np.array([0.0, 1.0, 2.0, 1.0, 1.0, 0.0]) if weighted else None
    model = KDEUnivariate(x).fit(
        kernel=kernel, bw=0.5, weights=weights, fft=False, gridsize=33
    )
    ends = model.ppf([0.0, 1.0])
    kern = kernel_switch[kernel]()
    if kern.domain is None:
        np.testing.assert_equal(ends, [-np.inf, np.inf])
    else:
        low, high = (-1.0, 2.0) if weighted else (-3.0, 4.0)
        expected = [low + 0.5 * kern.domain[0], high + 0.5 * kern.domain[1]]
        assert_allclose(ends, expected, rtol=1e-15)
        mass = np.full(6, 1 / 6) if weights is None else weights / weights.sum()
        cdf = _kernel_cdf(kern, (ends[:, None] - x) / 0.5) @ mass
        # atol for the rounding error of the sum of the masses
        assert_allclose(cdf, [0.0, 1.0], rtol=0, atol=1e-15)
    # the quantiles are in the support, also within the tolerance of brentq
    # of the ends
    near = model.ppf([1e-14, 1 - 1e-14])
    assert ends[0] <= near[0] < near[1] <= ends[1]
    inside = model.ppf([1e-6, 1 - 1e-6])
    assert ends[0] < inside[0] < inside[1] < ends[1]
    # the shape of q
    assert isinstance(model.ppf(0.5), float)
    assert model.ppf(np.full((2, 3), 0.5)).shape == (2, 3)


@pytest.mark.parametrize("kernel", KERNELS)
def test_ppf_extreme_probabilities(kernel):
    # Far from 0, x - bw rounds to a point inside the kernel of x, where the
    # cdf is positive (5.8e-11 for the uniform kernel). cut=0.5 starts the
    # grid inside the support, so that no grid point is below the quantiles
    # of the smallest probabilities.
    x = 1e6 + np.array([0.1, 2.1])
    model = KDEUnivariate(x).fit(kernel=kernel, bw=0.1, fft=False, gridsize=16, cut=0.5)
    prob = np.array([0.0, 5e-324, 1e-12, 0.5, 1 - 1e-12, 1.0])
    quantiles = model.ppf(prob)
    assert np.all(np.diff(quantiles) >= 0)
    assert np.all(np.isfinite(quantiles[1:-1]))
    z = (quantiles[2:5, None] - x) / model.bw
    cdf = _kernel_cdf(kernel_switch[kernel](), z).mean(axis=1)
    # atol: as in test_ppf_inverts_cdf, and the cdf at the rounded end of
    # the support
    assert_allclose(cdf, prob[2:5], rtol=0, atol=1e-10)


def test_ppf_constant_cdf_between_groups():
    # The cdf is 1/2 between the supports of the kernels of the two groups
    x = np.array([0.0, 0.0, 0.0, 10.0, 10.0, 10.0])
    model = KDEUnivariate(x).fit(kernel="epa", bw=1.0, fft=False, gridsize=11)
    median = model.ppf(0.5)
    # Within 1e-8 of the interval, the cdf differs from 1/2 by less than
    # 3 / 8 * 1e-16, the integral of the kernel beyond 1 - 1e-8, so that
    # it is 1/2 in double precision
    assert 1.0 - 1e-7 <= median <= 9.0 + 1e-7
    z = (median - x) / model.bw
    assert_allclose(_kernel_cdf(kernel_switch["epa"](), z).mean(), 0.5, rtol=1e-15)
    # atol: brentq stops within 1e-12 bandwidths of the root
    assert_allclose(model.ppf([0.25, 0.75]), [0.0, 10.0], rtol=0, atol=1e-12)


def test_ppf_grid_cdf_selects_bracket():
    # The cdf on the grid only selects a bracket. A grid cdf that differs
    # from the closed form, here at every point, widens the bracket.
    x = np.array([-1.0, 0.0, 0.3, 2.0])
    prob = np.array([1e-6, 0.2, 0.5, 0.9, 1 - 1e-6])
    expected = KDEUnivariate(x).fit(kernel="epa", bw=0.5, fft=False).ppf(prob)
    for grid_cdf in [np.zeros(128), np.ones(128)]:
        model = KDEUnivariate(x).fit(kernel="epa", bw=0.5, fft=False, gridsize=128)
        model._cache["cdf"] = grid_cdf
        # atol: the roots from two brackets, each within the xtol of brentq
        # (5e-13 here) plus the rounding error of the cdf over a density
        # above 1e-3
        assert_allclose(model.ppf(prob), expected, rtol=0, atol=2e-12)


@pytest.mark.parametrize("kernel", ["gau", "epa", "uni"])
def test_cdf_and_density_at_points(kernel):
    # The sums over the kernels that reach each point, in blocks of at most
    # 2**18 kernel evaluations, against the sums over all observations
    rng = np.random.default_rng(1313)
    x = rng.standard_normal(3000)
    weights = rng.uniform(0.0, 2.0, 3000)
    model = KDEUnivariate(x).fit(kernel=kernel, bw=0.3, weights=weights, fft=False)
    # points outside the reach of every kernel, at the ends of the data and
    # between them
    points = np.r_[-50.0, x.min(), np.linspace(-3, 3, 200), x.max(), 50.0]
    cdf, density = model._cdf_and_density(points)
    kern = kernel_switch[kernel]()
    z = (points[:, None] - x) / 0.3
    mass = weights / weights.sum()
    # atol for the rounding error of the cumulative masses
    assert_allclose(cdf, _kernel_cdf(kern, z) @ mass, rtol=1e-13, atol=1e-14)
    inside = np.ones_like(z, dtype=bool) if kern.domain is None else np.abs(z) <= 1
    expected = np.where(inside, kern(z), 0.0) @ mass / 0.3
    assert_allclose(density, expected, rtol=1e-13, atol=1e-14)


def test_cdf_and_density_reach():
    # The Gaussian kernel reaches 40 bandwidths, beyond which its cdf is 0 or
    # 1 in double precision. At 37 bandwidths, the cdf and the density are
    # still positive.
    model = KDEUnivariate([0.0]).fit(bw=1.0, fft=False)
    cdf, density = model._cdf_and_density(np.array([-37.0, 37.0]))
    assert_allclose(cdf, stats.norm.cdf([-37.0, 37.0]), rtol=1e-13)
    assert_allclose(density, stats.norm.pdf([-37.0, 37.0]), rtol=1e-13)


@pytest.mark.parametrize("weighted", [False, True])
def test_cumulative_mass(weighted):
    # The cumulative masses are the correctly rounded partial sums, up to a
    # rounding error, also where the errors of cumsum add up
    rng = np.random.default_rng(1315)
    x = rng.standard_normal(2000)
    weights = rng.uniform(0.0, 2.0, 2000) if weighted else None
    model = KDEUnivariate(x).fit(kernel="epa", weights=weights, fft=False)
    endog, mass, cumulative = model._sorted_cdf_sample
    expected = [math.fsum(mass[:k]) for k in range(2001)]
    # atol: the cumulative mass is 0 at first
    assert_allclose(cumulative, expected, rtol=4 * np.finfo(float).eps, atol=0)


def test_gaussian_seventh_derivative():
    # The bound of the seventh derivative of the normal density in the error
    # bound of the interpolation is its largest absolute value, rounded up
    z = np.linspace(0, 1, 1_000_001)
    he7 = z**7 - 21 * z**5 + 105 * z**3 - 105 * z
    largest = np.abs(he7 * stats.norm.pdf(z)).max()
    assert largest <= _GAUSSIAN_D7 <= 1.001 * largest


@pytest.mark.parametrize("name", KERNELS)
def test_kernel_slope(name):
    # The bound of the slope of each kernel in the error bound of a Newton
    # step is its largest absolute value, rounded up
    kern = kernel_switch[name]()
    if name == "uni":
        # exact: the density of the uniform kernel jumps
        np.testing.assert_equal(_KERNEL_SLOPE[type(kern)], np.inf)
        return
    half = 8.0 if kern.domain is None else kern.domain[1]
    grid = np.linspace(-half, half, 2_000_001)
    slope = np.abs(np.diff(kern(grid)) / np.diff(grid)).max()
    assert slope <= _KERNEL_SLOPE[type(kern)] <= 1.001 * slope


@pytest.mark.parametrize(
    "kernel, fft, low, high",
    [("gau", True, 0, 0), ("epa", False, 400, 480), ("uni", False, 720, 1200)],
)
def test_ppf_evaluations(monkeypatch, kernel, fft, low, high):
    # The interpolation of the Gaussian cdf on a fine grid needs no further
    # evaluation of the cdf. Newton steps from the interpolation need about
    # one evaluation per quantile for kernels with a continuous density, and
    # two for the uniform kernel, whose density jumps. None needs brentq.
    counts = {"points": 0}
    evaluate = KDEUnivariate._cdf_and_density

    def counting_evaluate(self, points):
        counts["points"] += len(points)
        return evaluate(self, points)

    monkeypatch.setattr(KDEUnivariate, "_cdf_and_density", counting_evaluate)
    # a call of brentq would raise a TypeError
    monkeypatch.setattr(optimize, "brentq", None)
    rng = np.random.default_rng(1314)
    x = rng.standard_normal(2000)
    prob = np.linspace(0.001, 0.999, 400)
    model = KDEUnivariate(x).fit(kernel=kernel, fft=fft)
    quantiles = model.ppf(prob)
    assert low <= counts["points"] <= high
    kern = kernel_switch[kernel]()
    z = (quantiles[:, None] - x) / model.bw
    cdf = _kernel_cdf(kern, z).mean(axis=1)
    inside = np.ones_like(z, dtype=bool) if kern.domain is None else np.abs(z) <= 1
    density = np.where(inside, kern(z), 0.0).mean(axis=1) / model.bw
    # the tolerance of ppf, plus rounding errors of the sums
    tolerance = 1e-12 * model.bw * density + 16 * np.finfo(float).eps
    np.testing.assert_array_less(np.abs(cdf - prob), tolerance)


@pytest.mark.parametrize("gridsize, evaluations", [(100, 1), (140, 0)])
def test_ppf_gaussian_interpolation_bound(monkeypatch, gridsize, evaluations):
    # The interpolation of degree 7 of the cdf of a Gaussian kernel is least
    # accurate near 0.54 bandwidths, where the seventh derivative of the
    # normal density is largest. With 100 points of support, the bound of
    # its error, about 8 times the tolerance, is close to the error, so that
    # the quantile needs a Newton step. With 140 points, about half the
    # tolerance, the interpolation is the quantile.
    counts = []
    evaluate = KDEUnivariate._cdf_and_density

    def counting_evaluate(self, points):
        counts.append(len(points))
        return evaluate(self, points)

    monkeypatch.setattr(KDEUnivariate, "_cdf_and_density", counting_evaluate)
    model = KDEUnivariate([0.0]).fit(bw=1.0, fft=False, gridsize=gridsize, cut=3)
    support = model.support
    i = np.searchsorted(support, 0.54) - 1
    point = (support[i] + support[i + 1]) / 2
    prob = stats.norm.cdf(point)
    quantile = model.ppf(prob)
    assert sum(counts) == evaluations
    # atol: the tolerance of ppf, plus rounding errors of the cdf
    tolerance = 1e-12 * stats.norm.pdf(point) + 16 * np.finfo(float).eps
    assert_allclose(stats.norm.cdf(quantile), prob, rtol=0, atol=tolerance)


@pytest.mark.parametrize("fft", [False, True])
def test_ppf_interpolation_far_from_zero(fft):
    # Near 1000, the difference of two points of support is the step of the
    # grid only up to about 1e-13, 1e-11 steps. The interpolated quantiles
    # are placed from the nearest points of support, so that this error does
    # not add up over the grid.
    model = KDEUnivariate([1000.0]).fit(bw=1.0, fft=fft, gridsize=512, cut=3)
    z = np.linspace(-2, 2, 9)
    quantiles = model.ppf(stats.norm.cdf(z))
    # atol: the tolerance of ppf, 1e-12 bandwidths, plus the spacing of
    # doubles near 1000, 1.1e-13
    assert_allclose(quantiles - 1000, z, rtol=0, atol=2e-12)


@pytest.mark.parametrize("gridsize", [9, 16])
def test_ppf_newton_bound(gridsize):
    # Near the ends of the Epanechnikov kernel, the slope of the density is
    # close to its largest value, 1.5 / h**2, which bounds the error of the
    # cdf after a Newton step. The quantiles of one observation are within
    # the tolerance of ppf of the closed-form cdf.
    bw = 0.01
    model = KDEUnivariate([0.0]).fit(kernel="epa", bw=bw, fft=False, gridsize=gridsize)
    tail = np.geomspace(1e-6, 0.5, 300)
    prob = np.r_[tail, 1 - tail]
    z = model.ppf(prob) / bw
    cdf = 0.25 * (2 + 3 * z - z**3)
    # the tolerance of ppf, plus rounding errors of the cdf
    tolerance = 1e-12 * 0.75 * (1 - z**2) + 16 * np.finfo(float).eps
    np.testing.assert_array_less(np.abs(cdf - prob), tolerance)


def test_ppf_short_grid():
    # With fewer than 8 points of support, there is no interpolation of
    # degree 7, also where the grid is fine relative to the bandwidth
    model = KDEUnivariate([0.0]).fit(bw=1.0, fft=False, gridsize=5, cut=0.01)
    expected = np.linspace(-0.009, 0.009, 7)
    quantiles = model.ppf(stats.norm.cdf(expected))
    # atol: the tolerance of ppf, 1e-12 bandwidths, plus rounding errors
    assert_allclose(quantiles, expected, rtol=0, atol=2e-12)


def test_ppf_relative_to_total_mass():
    # The normalized weights can sum to slightly less than 1, so that
    # cdf = q has no root for a q close to 1. The quantiles solve
    # cdf = q times the total mass. Halving the masses shows it.
    x = np.array([-1.0, 0.0, 0.3, 2.0])
    prob = np.array([0.2, 0.5, 0.9, 1 - 1e-6])
    model = KDEUnivariate(x).fit(kernel="epa", bw=0.5, fft=False)
    expected = model.ppf(prob)
    model = KDEUnivariate(x).fit(kernel="epa", bw=0.5, fft=False)
    model._cache["_cdf_sample"] = (x, np.full(4, 0.125))
    # atol: the xtol of brentq, 5e-13 here, for each of the two roots
    assert_allclose(model.ppf(prob), expected, rtol=0, atol=1e-12)


def test_ppf_invalid():
    from statsmodels.sandbox.nonparametric.kernels import Epanechnikov

    class EpanechnikovSubclass(Epanechnikov):
        pass

    model = KDEUnivariate(np.array([-1.0, 0.0, 2.0]))
    with pytest.raises(ValueError, match="Call fit"):
        model.ppf(0.5)
    model.fit(kernel="epa", bw=0.5, fft=False, gridsize=8)
    for q in [-0.1, 1.1, np.nan]:
        with pytest.raises(ValueError, match="q must be between 0 and 1"):
            model.ppf([0.5, q])
    model.kernel = EpanechnikovSubclass(h=model.bw)
    with pytest.raises(NotImplementedError, match="built-in kernels"):
        model.ppf(0.5)


def test_icdf_sample_quantiles_warns():
    rng = np.random.default_rng(1313)
    x = rng.standard_normal(40)
    model = KDEUnivariate(x).fit(kernel="epa", bw=0.3, fft=False, gridsize=11)
    with pytest.warns(FutureWarning, match="icdf returns the sample quantiles") as rec:
        icdf = model.icdf
    assert rec[0].filename == __file__
    # Hyndman and Fan (1996) plotting positions with alpha = beta = 0.4:
    # interpolate the order statistics at n p + 0.4 + 0.2 p
    prob = np.linspace(0, 1, 11)
    position = x.size * prob + 0.4 + 0.2 * prob
    k = np.clip(np.floor(position).astype(int), 1, x.size - 1)
    gamma = np.clip(position - k, 0.0, 1.0)
    xs = np.sort(x)
    expected = (1 - gamma) * xs[k - 1] + gamma * xs[k]
    assert_allclose(icdf, expected, rtol=1e-14)
    # the quantiles of the estimate are not the sample quantiles
    assert not np.allclose(model.ppf(prob[1:-1]), icdf[1:-1])


def test_gaussian_upper_tail_and_shifted_grid():
    # Closed-form single-component normal probabilities at >8 sigma.
    for location in [0.0, 1e6]:
        model = KDEUnivariate([location, location]).fit(
            bw=0.25, fft=False, gridsize=9, cut=12
        )
        z = (model.support - location) / model.bw
        assert_allclose(model.cdf, stats.norm.cdf(z), rtol=3e-15, atol=0)
        assert_allclose(model.sf, stats.norm.sf(z), rtol=3e-15, atol=0)
        assert model.sf[-1] > 0
        assert_allclose(model.cumhazard, -stats.norm.logsf(z), rtol=3e-15, atol=2e-16)


def test_refit_and_fft_use_current_fit():
    data = np.array([-20.0, -1.0, 0.0, 0.5, 1.5, 30.0])
    model = KDEUnivariate(data).fit(bw=0.6, fft=True, gridsize=64)
    old_cdf = model.cdf.copy()
    model.fit(bw=0.3, fft=True, gridsize=64)
    expected = KDEUnivariate(data).fit(bw=0.3, fft=True, gridsize=64)
    assert not np.array_equal(old_cdf, model.cdf)
    assert_allclose(model.cdf, expected.cdf, rtol=2e-14, atol=0)
    assert_allclose(model.sf, expected.sf, rtol=2e-14, atol=0)
    assert_allclose(model.entropy, expected.entropy, rtol=2e-14, atol=0)


def test_repeated_observations_preserve_probability_mass():
    data = np.repeat([-1.5, 0.3, 2.0], [90000, 100000, 90003])
    model = KDEUnivariate(data).fit(bw=0.7, fft=True, gridsize=16)
    weights = np.array([90000, 100000, 90003]) / len(data)
    expected = (
        stats.norm.cdf((model.support[:, None] - [-1.5, 0.3, 2.0]) / 0.7) @ weights
    )
    expected_sf = (
        stats.norm.sf((model.support[:, None] - [-1.5, 0.3, 2.0]) / 0.7) @ weights
    )
    assert_allclose(model.cdf, expected, rtol=4e-14, atol=0)
    assert_allclose(model.sf, expected_sf, rtol=4e-14, atol=0)


def test_probability_blocks_cover_large_distinct_observation_axis():
    # Distinct observations retain the blocked path after duplicate aggregation.
    data = np.linspace(-2.0, 2.0, 270003)
    model = KDEUnivariate(data).fit(bw=0.7, fft=True, gridsize=16)
    expected = [stats.norm.cdf((point - data) / 0.7).mean() for point in model.support]
    expected_sf = [
        stats.norm.sf((point - data) / 0.7).mean() for point in model.support
    ]
    assert_allclose(model.cdf, expected, rtol=4e-14, atol=0)
    assert_allclose(model.sf, expected_sf, rtol=4e-14, atol=0)


@pytest.mark.parametrize("kernel", ["gau", "epa", "uni", "cos2"])
@pytest.mark.parametrize("weighted", [False, True])
def test_kernel_sums_against_full_sums(kernel, weighted):
    # The sums over the observations within reach of blocks of points, in
    # increasing order, against the sums over all observations, at points
    # in any order, beyond the reach of every kernel and in blocks
    rng = np.random.default_rng(10740)
    x = rng.standard_normal(3000)
    weights = rng.uniform(0.0, 2.0, 3000) if weighted else None
    model = KDEUnivariate(x).fit(kernel=kernel, bw=0.3, weights=weights, fft=False)
    points = rng.permutation(np.r_[-50.0, x[:50], np.linspace(-4, 4, 400), 50.0])
    mass = model.kernel.weights if weighted else np.full(3000, 1 / 3000)
    kern = kernel_switch[kernel]()
    z = (points[:, None] - x) / 0.3
    half_width = np.inf if kern.domain is None else kern.domain[1]
    density = np.where(np.abs(z) < half_width, kern(z), 0.0) @ mass / 0.3
    cdf, density_at = model._kernel_sums(points, density=True)
    assert_allclose(cdf, _kernel_cdf(kern, z) @ mass, rtol=1e-13, atol=0)
    assert_allclose(density_at, density, rtol=1e-13, atol=0)
    sf = model._kernel_sums(points, survival=True)
    assert_allclose(sf, _kernel_cdf(kern, -z) @ mass, rtol=1e-13, atol=0)


def test_kernel_sums_gaussian_reach():
    # The Gaussian kernel reaches 40 bandwidths, beyond which its cdf is 0 or
    # 1 in double precision. At 37 bandwidths, the cdf, the sf and the
    # density are still positive.
    model = KDEUnivariate([0.0]).fit(bw=1.0, fft=False)
    points = np.array([-37.0, 37.0])
    cdf, density = model._kernel_sums(points, density=True)
    assert_allclose(cdf, stats.norm.cdf(points), rtol=1e-13)
    assert_allclose(model._kernel_sums(points, survival=True), stats.norm.sf(points))
    assert_allclose(density, stats.norm.pdf(points), rtol=1e-13)
    # exact: 0 and 1 beyond the reach, as for the sum over all observations
    beyond = np.array([-40.5, 40.5])
    np.testing.assert_equal(model._kernel_sums(beyond), [0.0, 1.0])
    np.testing.assert_equal(model._kernel_sums(beyond, survival=True), [1.0, 0.0])


@pytest.mark.parametrize("weighted", [False, True])
def test_probability_sample_masses_below_and_above(weighted):
    # The masses below and above each observation are the correctly rounded
    # sums, up to a rounding error, also where the errors of cumsum add up
    rng = np.random.default_rng(10741)
    x = rng.standard_normal(2000)
    weights = rng.uniform(0.0, 2.0, 2000) if weighted else None
    model = KDEUnivariate(x).fit(kernel="epa", bw=0.3, weights=weights, fft=False)
    endog, mass, below, above = model._probability_sample
    assert np.all(np.diff(endog) >= 0)
    expected = [math.fsum(mass[:k]) for k in range(2001)]
    assert_allclose(below, expected, rtol=4 * np.finfo(float).eps, atol=0)
    expected = [math.fsum(mass[k:]) for k in range(2001)]
    assert_allclose(above, expected, rtol=4 * np.finfo(float).eps, atol=0)


def test_compensated_cumsum():
    # 2000 equal masses: cumsum is off by about 1e-13 at the end
    values = np.full(2000, 1 / 2000)
    expected = [math.fsum(values[:k]) for k in range(2001)]
    assert_allclose(kde._compensated_cumsum(values), expected, rtol=2.3e-16, atol=0)
    assert np.abs(np.cumsum(values) - expected[1:]).max() > 1e-14


def test_kernel_sums_evaluate_observations_within_reach(monkeypatch):
    # A bounded kernel is evaluated only for the observations within a
    # bandwidth of a block of points of support, at most about 1.25 times as
    # many as within a bandwidth of each point, not for every observation at
    # every point
    evaluated = []

    def counting_kernel_cdf(kernel, z):
        evaluated.append(np.size(z))
        return _kernel_cdf(kernel, z)

    monkeypatch.setattr(kde, "_kernel_cdf", counting_kernel_cdf)
    rng = np.random.default_rng(10742)
    x = rng.standard_normal(3000)
    model = KDEUnivariate(x).fit(kernel="epa", bw=0.1, fft=False, gridsize=1000)
    cdf = model.cdf
    # exact: the support reaches 3 bandwidths beyond the data
    np.testing.assert_equal(cdf[[0, -1]], [0.0, 1.0])
    within = (np.abs(model.support[:, None] - x) < 0.1).sum()
    assert within <= sum(evaluated) <= 1.5 * within
    assert sum(evaluated) < 0.1 * 1000 * 3000


@pytest.mark.parametrize("nobs, gridsize", [(3000, 1000), (270003, 4)])
def test_kernel_sums_bounded_blocks(monkeypatch, nobs, gridsize):
    # The Gaussian kernel reaches every observation at every point here, so
    # that each is evaluated once per point, in blocks of at most 2**18
    # evaluations, also where one point has more observations than that. A
    # block of points sums over all its observations at once, a pairwise
    # sum, where they fit.
    shapes = []

    def counting_kernel_cdf(kernel, z):
        shapes.append(np.shape(z))
        return _kernel_cdf(kernel, z)

    monkeypatch.setattr(kde, "_kernel_cdf", counting_kernel_cdf)
    x = np.linspace(-2.0, 2.0, nobs)
    model = KDEUnivariate(x).fit(bw=0.7, fft=False, gridsize=gridsize)
    cdf = model.cdf
    expected = [stats.norm.cdf((point - x) / 0.7).mean() for point in model.support]
    assert_allclose(cdf, expected, rtol=4e-14, atol=0)
    evaluated = [np.prod(shape) for shape in shapes]
    assert max(evaluated) <= 1 << 18
    assert sum(evaluated) == nobs * gridsize
    if nobs <= 1 << 18:
        assert all(shape[1] == nobs for shape in shapes if len(shape) == 2)


def test_numeric_object_weights():
    data = [-1.0, 0.0, 2.0]
    weights = np.array([1.0, 2.0, 3.0])
    plain = KDEUnivariate(data).fit(weights=weights, fft=False, bw=0.5, gridsize=8)
    objects = KDEUnivariate(data).fit(
        weights=weights.astype(object), fft=False, bw=0.5, gridsize=8
    )
    assert_allclose(objects.cdf, plain.cdf, rtol=2e-14, atol=0)
    assert_allclose(objects.sf, plain.sf, rtol=2e-14, atol=0)


@pytest.mark.parametrize("kernel", KERNELS)
@pytest.mark.parametrize("weighted", [False, True])
def test_repeated_sample_matches_explicit_three_component_mixture(kernel, weighted):
    data = np.tile([-0.4, 0.2, 0.2, 1.0, -0.4, 0.2, 1.0, 1.0], 64)
    weights = None
    if weighted:
        weights = np.tile(
            np.array([1.0, 3.0, 0.0, 5.0, 2.0, 0.5, 0.25, 4.0], dtype=object), 64
        )
    fit_kw = dict(kernel=kernel, bw=0.55, fft=False, gridsize=31)
    actual = KDEUnivariate(data).fit(weights=weights, **fit_kw)
    # Explicit masses of the three values in the 8 rows.
    masses = [3.0, 3.5, 9.25] if weighted else [2.0, 3.0, 3.0]
    reference = KDEUnivariate([-0.4, 0.2, 1.0]).fit(weights=masses, **fit_kw)
    assert_allclose(actual.cdf, reference.cdf, rtol=3e-15, atol=0)
    assert_allclose(actual.sf, reference.sf, rtol=3e-15, atol=0)


@pytest.mark.parametrize("repeated_prefix", [False, True])
@pytest.mark.parametrize("weighted", [False, True])
def test_aggregation_matches_sum_over_observations(repeated_prefix, weighted):
    # Exactly repeated values are combined when the first values and values
    # spread over the sample are mostly repeats. A sample that only starts
    # with repeats is not combined. Either way the probabilities are the
    # weighted sums of the integrated kernels over the observations.
    rng = np.random.default_rng(10740)
    if repeated_prefix:
        data = np.r_[np.zeros(256), rng.standard_normal(1000)]
    else:
        data = rng.integers(0, 20, 1256) / 4.0
    weights = rng.uniform(0.5, 2.0, data.size) if weighted else None
    model = KDEUnivariate(data).fit(
        kernel="epa", weights=weights, fft=False, gridsize=40
    )
    values, _ = model._cdf_sample
    assert values.size == (data.size if repeated_prefix else 20)
    mass = np.full(data.size, 1.0 / data.size)
    if weighted:
        mass = weights / weights.sum()
    z = (model.support[:, None] - data) / model.bw
    kern = kernel_switch["epa"]()
    # atol for the cancellation in the sums of the probabilities close to 0
    # and 1, where single terms are of order 1
    assert_allclose(model.cdf, _kernel_cdf(kern, z) @ mass, rtol=1e-13, atol=1e-15)
    assert_allclose(model.sf, _kernel_cdf(kern, -z) @ mass, rtol=1e-13, atol=1e-15)


def test_aggregated_weights_preserve_small_tail_mass():
    model = KDEUnivariate(np.zeros(100000)).fit(
        weights=np.ones(100000), bw=1.0, fft=False, gridsize=3, cut=12
    )
    assert_allclose(model.cdf, stats.norm.cdf(model.support), rtol=3e-15, atol=0)
    assert_allclose(model.sf, stats.norm.sf(model.support), rtol=3e-15, atol=0)


def test_custom_kernel_fallback():
    from statsmodels.sandbox.nonparametric.kernels import Gaussian

    class GaussianSubclass(Gaussian):
        pass

    data = np.array([-1.0, 0.0, 2.0])
    model = KDEUnivariate(data).fit(fft=False, bw=0.5, gridsize=8)
    model.kernel = GaussianSubclass(h=model.bw)
    z = (model.support[:, None] - data) / model.bw
    assert_allclose(model.cdf, stats.norm.cdf(z).mean(axis=1), rtol=2e-12, atol=2e-14)
    assert_allclose(model.sf, stats.norm.sf(z).mean(axis=1), rtol=2e-12, atol=2e-14)


def test_custom_bounded_kernel_fallback():
    # Kernels without a closed-form cdf integrate the density numerically
    # from the lowest point with a positive density
    from statsmodels.sandbox.nonparametric.kernels import Epanechnikov

    class EpanechnikovSubclass(Epanechnikov):
        pass

    data = np.array([-1.0, 0.0, 2.0])
    model = KDEUnivariate(data).fit(kernel="epa", fft=False, bw=0.5, gridsize=8)
    model.kernel = EpanechnikovSubclass(h=model.bw)
    z = (model.support[:, None] - data) / model.bw
    expected = _kernel_cdf(kernel_switch["epa"](), z).mean(axis=1)
    # rtol for the error of the numerical integration
    assert_allclose(model.cdf, expected, rtol=1e-7)
    # sf is 1 - cdf here, atol for its rounding error where the cdf is 1
    assert_allclose(model.sf, 1 - expected, rtol=1e-7, atol=1e-15)
