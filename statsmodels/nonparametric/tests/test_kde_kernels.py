"""
Tests corresponding to statsmodels.nonparametric.kde_kernels
"""

import numpy as np
from numpy.testing import assert_allclose
import pandas as pd
import pytest
import scipy.integrate
import scipy.stats

from statsmodels.nonparametric.kde import KDEUnivariate
from statsmodels.nonparametric.kde_kernels import (
    Biweight,
    Cosine,
    Cosine2,
    CustomKernel,
    Epanechnikov,
    Gaussian,
    Triangular,
    Tricube,
    Triweight,
    Uniform,
)
from statsmodels.nonparametric.tests.results.r_results import NONPARAMETRIC, NP


def test_customkernel_requires_callable_shape():
    with pytest.raises(TypeError, match="shape must be a callable"):
        CustomKernel(shape="not callable")


def test_customkernel_h_property():
    k = Gaussian(h=2.0)
    assert k.h == 2.0
    k.h = 3.0
    assert k.h == 3.0


def test_call_is_alias_for_shape():
    k = Gaussian()
    assert_allclose(k(0.5), k._shape(0.5))


def test_weight_is_normconst_times_shape():
    k = Epanechnikov()
    assert_allclose(k.weight(0.3), k.norm_const * k._shape(0.3))


# Uniform's shape lambda is `0.5 * np.ones(x.shape)`, which requires x to
# be array-like (it needs `.shape`). scipy.integrate.quad always calls the
# integrand with a plain scalar float, so Uniform can't go through the
# quad-based L2Norm/kernel_var/norm_const computation at all -- this is
# presumably exactly *why* Uniform's __init__ hardcodes _L2Norm,
# _kernel_var, and norm=1.0 rather than relying on the lazy properties.
# It's excluded from the numerical cross-check below and given its own
# closed-form check instead.
_QUAD_COMPATIBLE_KERNELS = [
    Gaussian,
    Epanechnikov,
    Triangular,
    Biweight,
    Triweight,
    Cosine,
    Cosine2,
    Tricube,
]


@pytest.mark.parametrize("Kernel", _QUAD_COMPATIBLE_KERNELS)
def test_l2norm_shortcut_matches_numerical_integration(Kernel):
    # each bounded kernel hardcodes _L2Norm as a shortcut; verify it
    # against direct numerical integration of (norm_const * shape(x))**2
    k = Kernel()
    bounds = (-np.inf, np.inf) if k.domain is None else tuple(k.domain)

    def integrand(x):
        return (k.norm_const * k._shape(x)) ** 2

    expected, _ = scipy.integrate.quad(integrand, *bounds)
    assert_allclose(k.L2Norm, expected, rtol=1e-6)


@pytest.mark.parametrize("Kernel", _QUAD_COMPATIBLE_KERNELS)
def test_kernel_var_shortcut_matches_numerical_integration(Kernel):
    k = Kernel()
    bounds = (-np.inf, np.inf) if k.domain is None else tuple(k.domain)

    def integrand(x):
        return x**2 * k.norm_const * k._shape(x)

    expected, _ = scipy.integrate.quad(integrand, *bounds)
    assert_allclose(k.kernel_var, expected, rtol=1e-6)


def test_uniform_hardcoded_constants_match_closed_form():
    # Uniform density 0.5 on [-1, 1]:
    # L2Norm = int_{-1}^{1} 0.5**2 dx = 0.5
    # kernel_var = int_{-1}^{1} x**2 * 0.5 dx = 1/3
    k = Uniform()
    assert_allclose(k.L2Norm, 0.5)
    assert_allclose(k.kernel_var, 1.0 / 3)


def test_norm_const_finite_domain():
    # the shape 1 - x**2 on [-1, 1] integrates to 4 / 3; normalized it is the
    # Epanechnikov kernel, with roughness 3 / 5 and variance 1 / 5
    k = CustomKernel(lambda x: 1 - x * x, domain=[-1.0, 1.0])
    assert_allclose(k.norm_const, 0.75, rtol=1e-12)
    assert_allclose(k.weight(0.5), 0.75 * 0.75, rtol=1e-12)
    assert_allclose(k.L2Norm, 0.6, rtol=1e-12)
    assert_allclose(k.kernel_var, 0.2, rtol=1e-12)


@pytest.mark.xfail(
    reason=(
        "BUG: Uniform's shape lambda `lambda x: 0.5 * np.ones(x.shape)` "
        "requires x to be array-like (it calls x.shape), so it raises "
        "AttributeError for a plain scalar float input -- exactly what "
        "scipy.integrate.quad (used internally by the lazy L2Norm/"
        "kernel_var/norm_const properties) always passes. This is "
        "normally masked because Uniform.__init__ hardcodes _L2Norm, "
        "_kernel_var, and norm=1.0, so those lazy properties are never "
        "actually computed in practice -- but calling _shape directly "
        "with a scalar, as any generic CustomKernel-consuming code might "
        "reasonably do, fails."
    ),
    raises=AttributeError,
    strict=True,
)
def test_uniform_shape_does_not_accept_scalar_input():
    k = Uniform()
    k._shape(0.5)


def test_moments():
    k = Gaussian()
    assert k.moments(1) == 0
    assert_allclose(k.moments(2), k.kernel_var)
    with pytest.raises(NotImplementedError):
        k.moments(3)


def test_normal_reference_constant_requires_second_order():
    k = Gaussian()
    k._order = 4
    with pytest.raises(NotImplementedError, match="second order"):
        _ = k.normal_reference_constant


def test_density_var_and_confint():
    k = Gaussian()
    density = np.array([0.1, 0.2, 0.3])
    nobs = 100
    var = k.density_var(density, nobs)
    assert_allclose(var, density * k.L2Norm / k.h / nobs)

    conf = k.density_confint(density, nobs, alpha=0.05)
    from scipy import stats

    crit = stats.norm.isf(0.025)
    half_width = crit * np.sqrt(var)
    assert_allclose(conf[:, 0], density - half_width)
    assert_allclose(conf[:, 1], density + half_width)


# The kernels of KDEUnivariate.fit(kernel=...), written out from their
# textbook definitions, with their support
KDE_KERNELS = {
    "gau": (lambda u: np.exp(-(u**2) / 2) / np.sqrt(2 * np.pi), (-np.inf, np.inf)),
    "epa": (lambda u: 3 / 4 * (1 - u**2), (-1, 1)),
    "uni": (lambda u: 1 / 2 + 0 * u, (-1, 1)),
    "tri": (lambda u: 1 - np.abs(u), (-1, 1)),
    "biw": (lambda u: 15 / 16 * (1 - u**2) ** 2, (-1, 1)),
    "triw": (lambda u: 35 / 32 * (1 - u**2) ** 3, (-1, 1)),
    "cos": (lambda u: np.pi / 4 * np.cos(np.pi * u / 2), (-1, 1)),
    "cos2": (lambda u: 1 + np.cos(2 * np.pi * u), (-1 / 2, 1 / 2)),
    "tric": (lambda u: 70 / 81 * (1 - np.abs(u) ** 3) ** 3, (-1, 1)),
}


@pytest.mark.parametrize("weighted", [False, True])
@pytest.mark.parametrize("kernel", list(KDE_KERNELS))
def test_density_var_exact_for_uniform_data(kernel, weighted):
    # For observations from the uniform distribution on [-1, 1], f = 1 / 2,
    # and a point x whose kernel window lies inside [-1, 1], the moments of
    # a kernel term K_h(x - X) = K((x - X) / h) / h are exactly
    # E[K_h] = f and E[K_h ** 2] = f * R(K) / h. The variance of the
    # estimate sum(w_i * K_h(x - X_i)) with weights summing to one is
    # sum(w_i ** 2) * (E[K_h ** 2] - E[K_h] ** 2), so f * R(K) / (nobs * h)
    # with nobs = 1 / sum(w_i ** 2) is the exact variance plus f ** 2 / nobs.
    h = 0.05
    nobs = 50
    weights = np.linspace(1, 3, nobs) if weighted else np.ones(nobs)
    weights = weights / weights.sum()
    rng = np.random.default_rng(1729)
    endog = rng.uniform(-1, 1, size=nobs)
    kde = KDEUnivariate(endog).fit(
        kernel=kernel, bw=h, fft=False, weights=weights if weighted else None
    )
    kern = kde.kernel

    func, (lower, upper) = KDE_KERNELS[kernel]
    f = 1 / 2
    x = 0.3
    # moments of K_h(x - X), integrated over u = (x - t) / h; the window
    # of the gaussian kernel is cut at -1 and 1, where it is below 1e-40
    lower, upper = max(lower, (x - 1) / h), min(upper, (x + 1) / h)
    mean = f * scipy.integrate.quad(func, lower, upper)[0]
    second = f / h * scipy.integrate.quad(lambda u: func(u) ** 2, lower, upper)[0]
    assert_allclose(mean, f, rtol=1e-10)
    nobs_eff = 1 / np.sum(weights**2)
    var_exact = (second - mean**2) / nobs_eff
    assert_allclose(
        kern.density_var(f, nobs_eff), var_exact + f**2 / nobs_eff, rtol=1e-8
    )
    # the same for several points and array_like density values
    res = kern.density_var([f, f / 2], nobs_eff)
    assert_allclose(res, [second / nobs_eff, second / (2 * nobs_eff)], rtol=1e-8)


@pytest.mark.parametrize("alpha", [0.01, 0.05, 0.1])
@pytest.mark.parametrize("kernel", list(KDE_KERNELS))
def test_density_confint_normal_interval(kernel, alpha):
    # the interval is the normal interval with the variance
    # density * R(K) / (nobs * h) around the density estimate
    rng = np.random.default_rng(3141)
    endog = rng.standard_normal(80)
    kde = KDEUnivariate(endog).fit(kernel=kernel, bw=0.4, fft=False)
    points = np.linspace(-1, 1, 7)
    density = kde.evaluate(points)
    func, (lower, upper) = KDE_KERNELS[kernel]
    roughness = scipy.integrate.quad(lambda u: func(u) ** 2, lower, upper)[0]
    scale = np.sqrt(density * roughness / (80 * 0.4))
    expected = np.column_stack(
        scipy.stats.norm.interval(1 - alpha, loc=density, scale=scale)
    )
    res = kde.kernel.density_confint(density, 80, alpha=alpha)
    assert res.shape == (7, 2)
    assert_allclose(res, expected, rtol=1e-10)
    # the default is a 95% interval
    if alpha == 0.05:
        assert_allclose(kde.kernel.density_confint(density, 80), expected, rtol=1e-10)


@pytest.mark.parametrize("kernel", list(KDE_KERNELS))
def test_density_closed_form(kernel):
    # the estimate at x is the mean of K((x - x_i) / h) / h, also for list
    # and Series observations; a scalar x gives an array of one value
    rng = np.random.default_rng(2718)
    endog = rng.standard_normal(30)
    h = 0.6
    kern = KDEUnivariate(endog).fit(kernel=kernel, bw=h, fft=False).kernel
    func, (lower, upper) = KDE_KERNELS[kernel]
    points = np.array([-1.0, 0.0, 0.25, 1.5])
    u = (endog[:, None] - points) / h
    inside = (u >= lower) & (u <= upper)
    expected = np.where(inside, func(np.where(inside, u, 0.0)), 0.0).mean(0) / h
    for obs in (endog, list(endog), pd.Series(endog)):
        assert_allclose(kern.density(obs, points), expected, rtol=1e-10)
        assert_allclose(kern.density(obs, list(points)), expected, rtol=1e-10)
    res = kern.density(endog, 0.25)
    assert res.shape == (1,)
    assert_allclose(res, expected[2:3], rtol=1e-10)


def test_cosine2_matches_stata_definition_at_zero():
    # K(0) = 1 + cos(0) = 2, normalized by norm_const
    k = Cosine2()
    assert_allclose(k.weight(0.0), k.norm_const * 2.0)


def test_tricube():
    # > library(kedd)
    # > xx = c(-1., -0.75, -0.5, -0.25, 0., 0.25, 0.5, 0.75, 1.)
    # > res = kernel.fun(x = xx, kernel="tricube",deriv.order=0)
    # > res$kx

    res_kx = [
        0.0000000000000000,
        0.1669853116259163,
        0.5789448302469136,
        0.8243179321289062,
        0.8641975308641975,
        0.8243179321289062,
        0.5789448302469136,
        0.1669853116259163,
        0.0000000000000000,
    ]
    xx = np.linspace(-1, 1, 9)
    kx = Tricube()(xx)
    # tight enough to reject the constant truncated to 0.864197530864, which
    # is 70 / 81 * (1 - 5e-14)
    assert_allclose(kx, res_kx, rtol=1e-14)
    assert Tricube()(0.0) == 70 / 81


@pytest.mark.parametrize(
    "key, kernel",
    [
        ("gau", Gaussian),
        ("uni", Uniform),
        ("tri", Triangular),
        ("epa", Epanechnikov),
        ("biw", Biweight),
        ("triw", Triweight),
        ("cos", Cosine),
        ("cos2", Cosine2),
        ("tric", Tricube),
    ],
)
def test_kernel_constants_r(key, kernel):
    # roughness, variance and the values at 0 and 0.3 of the kernels of the R
    # package evmix, see results/generate_results_nonparametric.R
    kern = kernel()
    values = kern.norm_const * kern(np.array([0.0, 0.3]))
    result = [kern.L2Norm, kern.kernel_var, *values]
    assert_allclose(result, NONPARAMETRIC[f"kernel {key}"], rtol=1e-10)


@pytest.mark.parametrize(
    "kernel, name, scale",
    [
        (Gaussian, "gaussian", 1.0),
        # np scales this kernel to unit variance, support +-sqrt(5) bandwidths
        (Epanechnikov, "epanechnikov", np.sqrt(5)),
        (Uniform, "uniform", 1.0),
    ],
)
def test_density_var_confint_np(kernel, name, scale):
    # the density and its asymptotic standard error from npudens, see
    # results/generate_results_np.R
    sample = 2 * np.sin(1.3 * np.arange(1, 31))
    points = np.array([-1.5, -0.2, 0.9])
    kern = kernel(h=0.4 * scale)
    density = np.array([kern.density(sample, x).item() for x in points])
    dens, derr = NP[f"se dens {name}"], NP[f"se derr {name}"]
    assert_allclose(density, dens, rtol=1e-9)
    assert_allclose(np.sqrt(kern.density_var(density, 30)), derr, rtol=1e-9)
    crit = scipy.stats.norm.ppf(0.95)
    expected = np.column_stack([dens - crit * derr, dens + crit * derr])
    result = kern.density_confint(density, 30, alpha=0.1)
    assert_allclose(result, expected, rtol=1e-8)


@pytest.mark.parametrize(
    "make",
    [
        lambda h: Gaussian(h=h),
        lambda h: CustomKernel(scipy.stats.norm.pdf, h=h),
    ],
    ids=["gaussian", "custom"],
)
def test_several_bandwidths_deprecated(make):
    xs = np.random.default_rng(4219).standard_normal(50)
    expected = [make(h).density(xs, 0.2) for h in (0.5, 1.0)]
    with pytest.warns(FutureWarning, match="An array h of several bandwidths"):
        kernel = make(np.array([0.5, 1.0]))
    assert_allclose(kernel.density(xs, 0.2), np.squeeze(expected), rtol=1e-12)


@pytest.mark.parametrize(
    "kernel, h",
    [
        # the density of a bounded kernel was wrong for several bandwidths
        (Epanechnikov, np.array([0.5, 1.0])),
        (Gaussian, np.array([0.5, -1.0])),
        (Gaussian, np.array([[0.5, 1.0]])),
        (Gaussian, np.array([1, 2])),
        (Gaussian, [0.5, 1.0]),
    ],
)
def test_several_bandwidths_invalid(kernel, h):
    with pytest.raises(TypeError, match="h must be float_like"):
        kernel(h=h)


_ALL_KERNELS = [*_QUAD_COMPATIBLE_KERNELS, Uniform]


def _smoothing_data():
    rng = np.random.default_rng(8821)
    xs = rng.uniform(-2, 2, 60)
    ys = xs**2 + rng.standard_normal(60)
    return xs, ys


def _local_mean(kernel, xs, ys, x):
    u = (xs - x) / kernel.h
    if kernel.domain is not None:
        keep = (u >= kernel.domain[0]) & (u <= kernel.domain[1])
        u, ys = u[keep], ys[keep]
    weights = kernel(u)
    return np.sum(weights * ys) / np.sum(weights)


@pytest.mark.parametrize("Kernel", _ALL_KERNELS)
def test_smooth_deprecated(Kernel):
    xs, ys = _smoothing_data()
    kernel = Kernel(h=0.8)
    match = f"{Kernel.__name__}.smooth is deprecated"
    with pytest.warns(FutureWarning, match=match) as rec:
        value = kernel.smooth(xs, ys, np.float64(0.25))
    assert rec[0].filename == __file__
    assert_allclose(value, _local_mean(kernel, xs, ys, 0.25), rtol=1e-12)


@pytest.mark.parametrize("Kernel", [Gaussian, Epanechnikov])
def test_in_domain_deprecated(Kernel):
    xs, ys = _smoothing_data()
    kernel = Kernel(h=0.8)
    with pytest.warns(FutureWarning, match="in_domain is deprecated"):
        xin, yin = kernel.in_domain(xs, ys, 0.25)
    keep = np.ones(xs.shape, dtype=bool)
    if kernel.domain is not None:
        keep = np.abs(xs - 0.25) <= 0.8
    assert_allclose(xin, xs[keep])
    assert_allclose(yin, ys[keep])


def test_smoothvar_gaussian_deprecated():
    xs, ys = _smoothing_data()

    class MyKernel(Gaussian):
        pass

    for kernel in (Gaussian(h=0.8), MyKernel(h=0.8)):
        resid = ys - [_local_mean(kernel, xs, ys, x) for x in xs]
        with pytest.warns(FutureWarning, match="smoothvar is deprecated"):
            value = kernel.smoothvar(xs, ys, 0.25)
        expected = _local_mean(kernel, xs, resid**2, 0.25)
        assert_allclose(value, expected, rtol=1e-12)


@pytest.mark.parametrize(
    "Kernel, name",
    [
        (Gaussian, "smoothconf"),
        (Epanechnikov, "smoothvar"),
        (Biweight, "smoothvar"),
        (Biweight, "smoothconf_"),
        (Gaussian, "_smooth"),
    ],
)
def test_smoothing_methods_not_available(Kernel, name):
    # these were wrong, or private
    assert not hasattr(Kernel(), name)
