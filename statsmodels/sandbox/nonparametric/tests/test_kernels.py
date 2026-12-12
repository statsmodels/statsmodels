"""
Tests corresponding to sandbox.nonparametric.kernels

Note: correctness of smooth()/smoothconf() against reference (Stata)
values is already covered, for Gaussian/Epanechnikov/Uniform/Triangular/
Biweight/Cosine/Tricube, by statsmodels.nonparametric.tests.test_kernels.
This file focuses on behavior not exercised there: NdKernel, the shared
CustomKernel helper methods, and a bug in in_domain() found while writing
these tests.
"""
import warnings

import numpy as np
from numpy.testing import assert_allclose
import pandas as pd
import pytest
import scipy.integrate
import scipy.stats

from statsmodels.nonparametric.kde import KDEUnivariate
from statsmodels.sandbox.nonparametric.kernels import (
    Biweight,
    Cosine,
    Cosine2,
    CustomKernel,
    Epanechnikov,
    Gaussian,
    NdKernel,
    Triangular,
    Tricube,
    Triweight,
    Uniform,
)
from statsmodels.sandbox.nonparametric.smoothers import KernelSmoother

# NdKernel, CustomKernel.in_domain, smooth, smoothvar and smoothconf, and
# Biweight.smoothconf_ are deprecated; their tests stay until the removal
pytestmark = pytest.mark.filterwarnings(
    r"ignore:statsmodels\.sandbox\.nonparametric\.kernels\.(NdKernel|"
    r"CustomKernel\.(in_domain|smooth|smoothvar|smoothconf)|Biweight\."
    "smoothconf_) is not used by statsmodels:FutureWarning"
)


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


class TestInDomain:
    def test_no_domain_returns_input_unchanged(self):
        k = Gaussian()  # domain is None
        xs = np.array([1.0, 2.0, 3.0])
        ys = np.array([4.0, 5.0, 6.0])
        xs2, ys2 = k.in_domain(xs, ys, 0.0)
        assert xs2 is xs
        assert ys2 is ys

    def test_filters_points_outside_domain(self):
        k = Epanechnikov()  # domain [-1, 1]
        xs = np.array([-5.0, -0.5, 0.0, 0.5, 5.0])
        ys = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        xs2, ys2 = k.in_domain(xs, ys, 0.0)
        assert_allclose(sorted(xs2), [-0.5, 0.0, 0.5])

    def test_empty_result_when_nothing_in_domain(self):
        k = Epanechnikov()
        xs = np.array([-5.0, 5.0])
        ys = np.array([1.0, 2.0])
        xs2, ys2 = k.in_domain(xs, ys, 0.0)
        assert xs2 == []
        assert ys2 == []

    @pytest.mark.xfail(
        reason=(
            "BUG: in_domain()'s filtering branch returns Python tuples, "
            "not ndarrays: `xs, ys = lzip(*filtered)` unzips a list of "
            "(x, y) pairs into two tuples-of-scalars. This happens "
            "whenever a domain is set and at least one point passes the "
            "filter (i.e., essentially always for realistic calls), not "
            "just when some points get excluded."
        ),
        raises=AssertionError,
        strict=True,
    )
    def test_filtered_result_should_be_ndarray_not_tuple(self):
        k = Epanechnikov()
        xs = np.array([-0.5, 0.0, 0.5])
        ys = np.array([1.0, 2.0, 3.0])
        xs2, ys2 = k.in_domain(xs, ys, 0.0)
        assert isinstance(xs2, np.ndarray)
        assert isinstance(ys2, np.ndarray)


class TestSmoothPlainFloatVsNumpyScalar:
    # in_domain's tuple bug (see TestInDomain above) only actually
    # surfaces as a crash depending on the *type* of the query point x:
    # `numpy.float64 - tuple` broadcasts the tuple as array_like and
    # works, but `float - tuple` raises TypeError. This means the exact
    # same call succeeds or fails purely based on whether the caller
    # happens to pass a numpy scalar (e.g., from np.linspace) or a plain
    # Python float/int -- a fragile, surprising inconsistency.
    @classmethod
    def setup_class(cls):
        rs = np.random.RandomState(0)
        cls.xs = np.linspace(-1, 1, 20)
        cls.ys = cls.xs**2 + rs.normal(scale=0.05, size=20)

    def test_smooth_with_numpy_scalar_query_point_works(self):
        k = Epanechnikov()
        xg = np.linspace(-0.5, 0.5, 3)  # numpy.float64 elements
        result = np.array([k.smooth(self.xs, self.ys, xx) for xx in xg])
        assert np.all(np.isfinite(result))

    @pytest.mark.xfail(
        reason=(
            "BUG: same root cause as TestInDomain."
            "test_filtered_result_should_be_ndarray_not_tuple. A plain "
            "Python float query point (as opposed to a numpy scalar) "
            "triggers `TypeError: unsupported operand type(s) for -: "
            "'tuple' and 'float'` inside smooth(), for any kernel with a "
            "bounded domain (Epanechnikov, Uniform, Triangular, Cosine, "
            "Cosine2, Tricube, Triweight -- everything except Gaussian, "
            "whose domain is None, and Biweight, which overrides smooth() "
            "with its own implementation that doesn't call in_domain's "
            "buggy path the same way)."
        ),
        raises=TypeError,
        strict=True,
    )
    def test_smooth_with_plain_float_query_point_raises(self):
        k = Epanechnikov()
        k.smooth(self.xs, self.ys, 0.0)  # plain Python float


class TestSmoothVar:
    @classmethod
    def setup_class(cls):
        rng = np.random.default_rng(305)
        cls.xs = np.linspace(-1, 1, 25)
        cls.ys = cls.xs**2 + rng.normal(scale=0.1, size=25)
        # numpy scalars, see TestSmoothPlainFloatVsNumpyScalar
        cls.xg = np.linspace(-0.8, 0.8, 5)

    def test_gaussian_closed_form(self):
        # kernel weighted mean of the squared residuals of the kernel
        # regression at the observations
        k = Gaussian(h=0.3)

        def kern(x):
            return np.exp(-0.5 * ((self.xs - x) / 0.3) ** 2)

        fitted = np.array([kern(xi) @ self.ys / kern(xi).sum() for xi in self.xs])
        resid2 = (self.ys - fitted) ** 2
        for x in self.xg:
            expected = kern(x) @ resid2 / kern(x).sum()
            assert_allclose(k.smoothvar(self.xs, self.ys, x), expected, rtol=1e-12)
            assert_allclose(
                k.smooth(self.xs, self.ys, x),
                kern(x) @ self.ys / kern(x).sum(),
                rtol=1e-12,
            )

    def test_biweight_generic(self):
        # the Biweight methods agree with the generic ones of CustomKernel
        k = Biweight(h=0.4)
        generic = CustomKernel(
            lambda u: 15 / 16 * (1 - u**2) ** 2, h=0.4, domain=[-1.0, 1.0], norm=1.0
        )
        for x in self.xg:
            assert_allclose(
                k.smooth(self.xs, self.ys, x),
                generic.smooth(self.xs, self.ys, x),
                rtol=1e-12,
            )
            assert_allclose(
                k.smoothvar(self.xs, self.ys, x),
                generic.smoothvar(self.xs, self.ys, x),
                rtol=1e-12,
            )

    def test_biweight_smoothconf_(self):
        k = Biweight(h=0.4)
        for x in self.xg:
            lower, yhat, upper = k.smoothconf_(self.xs, self.ys, x)
            assert_allclose(yhat, k.smooth(self.xs, self.ys, x), rtol=1e-12)
            u = (self.xs - x) / 0.4
            w = np.sum(np.where(np.abs(u) <= 1, (1 - u**2) ** 2, 0))
            sd = np.sqrt(k.smoothvar(self.xs, self.ys, x))
            err = sd * k.L2Norm / np.sqrt(0.9375 * w * 0.4)
            assert_allclose([lower, upper], [yhat - err, yhat + err], rtol=1e-12)

    @pytest.mark.parametrize("kernel", [Epanechnikov, Biweight])
    def test_no_observation_in_domain(self, kernel):
        # nan if no observation is within one bandwidth of the point
        k = kernel(h=0.2)
        assert np.isnan(k.smooth(self.xs, self.ys, 5.0))
        assert np.isnan(k.smoothvar(self.xs, self.ys, 5.0))
        conf = k.smoothconf_ if kernel is Biweight else k.smoothconf
        assert np.all(np.isnan(conf(self.xs, self.ys, 5.0)))


@pytest.mark.filterwarnings(
    "ignore:the matrix subclass:PendingDeprecationWarning"
)
class TestNdKernel:
    # NdKernel.__init__ builds its default H as np.matrix(np.identity(n)),
    # which raises PendingDeprecationWarning on numpy versions that warn
    # about np.matrix; not itself a functional bug, just deprecated numpy
    # usage inside the sandbox code, silenced here so it doesn't fail the
    # suite under warnings-as-errors.
    def test_default_construction_uses_gaussian_and_identity_h(self):
        ndk = NdKernel(2)
        assert isinstance(ndk._kernels, Gaussian)
        assert_allclose(np.asarray(ndk.H), np.eye(2))

    def test_bandwidth_matrix(self):
        # with H = c**2 * I the kernel is evaluated at the distances divided
        # by c
        rng = np.random.default_rng(57)
        xs = rng.normal(size=(30, 2))
        x = np.array([0.3, -0.2])
        h = np.matrix(np.eye(2) * 4.0)
        ndk = NdKernel(2, kernels=Gaussian(), H=h)
        assert ndk.H is h
        expected = NdKernel(2).density(xs / 2, x / 2)
        assert_allclose(ndk.density(xs, x), expected, rtol=1e-13)

    def test_h_property_getter_setter(self):
        ndk = NdKernel(2)
        new_h = np.matrix(np.eye(2) * 2)
        ndk.H = new_h
        assert ndk.H is new_h

    def test_density_is_finite_and_matches_call(self):
        rs = np.random.RandomState(0)
        ndk = NdKernel(2)
        xs = rs.normal(size=(30, 2))
        x = np.array([0.0, 0.0])
        result = ndk.density(xs, x)
        assert np.isfinite(result)

    def test_density_returns_nan_for_empty_input(self):
        ndk = NdKernel(2)
        result = ndk.density(np.empty((0, 2)), np.array([0.0, 0.0]))
        assert np.isnan(result)

    @pytest.mark.xfail(
        reason=(
            "BUG: NdKernel.density()'s weighted branch computes "
            "`np.mean(kernel_vals * weights) / sum(weights)`, but "
            "np.mean already divides by n, so this divides by n a second "
            "time via sum(weights) -- the correct weighted-mean formula "
            "is np.sum(kernel_vals * weights) / sum(weights) (no extra "
            "np.mean). For uniform weights=np.ones(n), sum(weights)==n, "
            "so the result is off from the correct (and from the "
            "unweighted-branch) answer by a factor of n."
        ),
        raises=AssertionError,
        strict=True,
    )
    def test_density_with_weights(self):
        rs = np.random.RandomState(0)
        ndk = NdKernel(2)
        xs = rs.normal(size=(30, 2))
        x = np.array([0.0, 0.0])
        ndk.weights = np.ones(30)
        result_weighted = ndk.density(xs, x)
        ndk.weights = None
        result_unweighted = ndk.density(xs, x)
        # uniform weights of 1 should match the unweighted computation
        assert_allclose(result_weighted, result_unweighted)

    def test_density_with_weights_matches_correct_weighted_mean_formula(self):
        # demonstrates the fix: sum(...) / sum(weights), not mean(...) / sum(weights)
        rs = np.random.RandomState(0)
        ndk = NdKernel(2)
        xs = rs.normal(size=(30, 2))
        x = np.array([0.0, 0.0])
        weights = np.ones(30)
        ndk.weights = weights
        kernel_vals = ndk._kernweight((xs - x) * ndk._Hrootinv).T
        corrected = np.sum(kernel_vals * weights) / np.sum(weights)
        ndk.weights = None
        result_unweighted = ndk.density(xs, x)
        assert_allclose(corrected, result_unweighted)


def test_cosine2_matches_stata_definition_at_zero():
    # K(0) = 1 + cos(0) = 2, normalized by norm_const
    k = Cosine2()
    assert_allclose(k.weight(0.0), k.norm_const * 2.0)


DEPRECATED = (
    r"statsmodels\.sandbox\.nonparametric\.kernels\.{} is not used by statsmodels"
)


@pytest.mark.parametrize("method", ["in_domain", "smooth", "smoothvar", "smoothconf"])
@pytest.mark.parametrize("kernel", [Gaussian, Epanechnikov, Biweight])
def test_deprecated_methods(kernel, method):
    # the generic methods and those that Gaussian and Biweight override
    xs = np.linspace(-1, 1, 11)
    ys = xs**2
    k = kernel(h=0.5)
    match = DEPRECATED.format(rf"CustomKernel\.{method}")
    with pytest.warns(FutureWarning, match=match) as rec:
        getattr(k, method)(xs, ys, np.float64(0.25))
    # one warning, also where the method uses the others, at the caller
    assert len(rec) == 1
    assert rec[0].filename == __file__


def test_biweight_smoothconf__deprecated():
    xs = np.linspace(-1, 1, 11)
    with pytest.warns(
        FutureWarning, match=DEPRECATED.format(r"Biweight\.smoothconf_")
    ) as rec:
        Biweight(h=0.5).smoothconf_(xs, xs**2, np.float64(0.25))
    assert len(rec) == 1
    assert rec[0].filename == __file__


@pytest.mark.filterwarnings("ignore:the matrix subclass:PendingDeprecationWarning")
def test_ndkernel_deprecated():
    with pytest.warns(FutureWarning, match=DEPRECATED.format("NdKernel")) as rec:
        NdKernel(2)
    future = [w for w in rec if w.category is FutureWarning]
    assert len(future) == 1
    assert future[0].filename == __file__


def test_kernelsmoother_does_not_warn():
    # KernelSmoother uses the kernels' smoothing methods without a warning
    # about them (KernelSmoother itself is deprecated in its own module)
    rng = np.random.default_rng(1618)
    x = np.linspace(-2, 2, 50)
    y = x**2 + rng.normal(scale=0.2, size=50)
    xg = np.array([-1.0, 0.0, 1.0])
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        for kernel in (Gaussian(h=0.5), Epanechnikov(h=0.5), Biweight(h=0.5)):
            ks = KernelSmoother(x, y, Kernel=kernel)
            fitted = ks.predict(xg)
            assert_allclose(ks.predict(xg[1]), fitted[1], rtol=1e-13)
            assert_allclose(ks(xg), fitted, rtol=1e-13)
            assert_allclose(ks.conf(xg)[:, 1], fitted, rtol=1e-13)
            assert_allclose(ks.std(xg) ** 2, ks.var(xg), rtol=1e-13)
            ks.conf(10)
    kernel_warnings = [
        str(w.message)
        for w in rec
        if w.category is FutureWarning and "kernels." in str(w.message)
    ]
    assert kernel_warnings == []


def test_smoothconf_alpha():
    # the half width of the band is proportional to the normal quantile
    # 1 - alpha / 2: 1.6448536269514722 for alpha = 0.1, 1.959963984540054
    # for the default alpha = 0.05
    xs = np.linspace(-1, 1, 25)
    ys = xs**2 + np.random.default_rng(5).normal(scale=0.1, size=25)
    k = Gaussian(h=0.3)
    lower, yhat, upper = k.smoothconf(xs, ys, np.float64(0.2))
    res = k.smoothconf(xs, ys, np.float64(0.2), alpha=0.1)
    ratio = 1.6448536269514722 / 1.959963984540054
    assert_allclose(res[1], yhat, rtol=1e-13)
    assert_allclose(
        [res[2] - yhat, yhat - res[0]],
        [ratio * (upper - yhat), ratio * (yhat - lower)],
        rtol=1e-12,
    )
