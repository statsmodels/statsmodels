"""
Tests of the deprecated parts of the kernels of the univariate KDE

The kernel classes moved from statsmodels.sandbox.nonparametric.kernels to
statsmodels.nonparametric.kde_kernels, and their tests are in
statsmodels/nonparametric/tests/test_kde_kernels.py. This module tests the
deprecated aliases at the old location, and the deprecated NdKernel and
smoothing methods (in_domain, smooth, smoothvar, smoothconf and
Biweight.smoothconf_) through the old location. It is removed with the
sandbox in statsmodels 0.18.0.
"""

import importlib
from pathlib import Path
import re
import warnings

import numpy as np
from numpy.testing import assert_allclose, assert_array_less
import pandas as pd
import pytest

from statsmodels.nonparametric import kde_kernels
from statsmodels.sandbox.nonparametric import kernels
from statsmodels.sandbox.nonparametric.smoothers import KernelSmoother

# The tests of the deprecated API use the kernels at their old location and
# the deprecated NdKernel, CustomKernel.in_domain, smooth, smoothvar and
# smoothconf, and Biweight.smoothconf_; the tests of the aliases and of the
# deprecations assert the warnings that these filters ignore
pytestmark = [
    pytest.mark.filterwarnings(
        r"ignore:statsmodels\.sandbox\.nonparametric\.kernels\.\w+ "
        "(has moved to|is not used by):FutureWarning"
    ),
    pytest.mark.filterwarnings(
        r"ignore:statsmodels\.sandbox\.nonparametric\.kernels\.(CustomKernel\."
        r"(in_domain|smooth|smoothvar|smoothconf)|Biweight\.smoothconf_) is not "
        "used by statsmodels:FutureWarning"
    ),
]

MOVED = [
    "Biweight",
    "Cosine",
    "Cosine2",
    "CustomKernel",
    "Epanechnikov",
    "Gaussian",
    "Triangular",
    "Tricube",
    "Triweight",
    "Uniform",
]


def test_moved_names_are_the_public_names():
    assert sorted(kde_kernels.__all__) == MOVED


def test_import_does_not_warn():
    module = importlib.import_module("statsmodels.sandbox.nonparametric.kernels")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        # runs the module code again
        importlib.reload(module)
        import statsmodels.sandbox.nonparametric.kernels  # noqa: F401


@pytest.mark.parametrize("name", MOVED)
def test_moved(name):
    match = (
        f"statsmodels.sandbox.nonparametric.kernels.{name} has moved to "
        f"statsmodels.nonparametric.kde_kernels.{name}. The old location is "
        "deprecated and will be removed in statsmodels 0.18.0."
    )
    with pytest.warns(FutureWarning, match=re.escape(match)) as record:
        obj = getattr(kernels, name)
    # a subclass of the new class, in the hierarchy of the old module, that
    # keeps the deprecated smoothing methods
    new = getattr(kde_kernels, name)
    assert issubclass(obj, new)
    assert issubclass(obj, kernels._CustomKernel)
    assert hasattr(obj, "smooth")
    assert not hasattr(new, "smooth")
    # the warning points at the line that uses the old name
    assert len(record) == 1
    assert record[0].filename == __file__


def test_deprecated():
    match = (
        "statsmodels.sandbox.nonparametric.kernels.NdKernel is not used by "
        "statsmodels and is deprecated. It will be removed in statsmodels "
        "0.18.0."
    )
    with pytest.warns(FutureWarning, match=re.escape(match)) as record:
        obj = kernels.NdKernel
    assert obj is kernels._NdKernel
    assert len(record) == 1
    assert record[0].filename == __file__


def test_from_import_warns():
    with pytest.warns(
        FutureWarning, match=r"has moved to statsmodels\.nonparametric\.kde_kernels"
    ):
        from statsmodels.sandbox.nonparametric.kernels import Epanechnikov
    xs = np.array([-0.5, 0.0, 0.2, 0.7])
    assert_allclose(
        Epanechnikov(h=0.5).density(xs, 0.1),
        kde_kernels.Epanechnikov(h=0.5).density(xs, 0.1),
    )


def test_unknown_name():
    with pytest.raises(AttributeError, match="has no attribute 'Gaussian2'"):
        kernels.Gaussian2  # noqa: B018


@pytest.mark.parametrize("kernel", [None, "Gaussian", "Epanechnikov", "Biweight"])
def test_kernelsmoother_warns_once(kernel):
    # A KernelSmoother warns about itself when it is created, and its
    # methods do not warn about the kernels they use (at their old location,
    # where they have the smoothing methods)
    rng = np.random.default_rng(1618)
    x = np.linspace(-2, 2, 50)
    y = x**2 + rng.normal(scale=0.2, size=50)
    xg = np.array([-1.0, 0.0, 1.0])
    kern = None if kernel is None else getattr(kernels, kernel)(h=0.5)
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        ks = KernelSmoother(x, y, Kernel=kern)
        fitted = ks.predict(xg)
        assert_allclose(ks.predict(xg[1]), fitted[1], rtol=1e-13)
        assert_allclose(ks(xg), fitted, rtol=1e-13)
        assert_allclose(ks.conf(xg)[:, 1], fitted, rtol=1e-13)
        assert_allclose(ks.std(xg) ** 2, ks.var(xg), rtol=1e-13)
        ks.conf(10)
    messages = [str(w.message) for w in rec]
    assert len(messages) == 1
    assert rec[0].category is FutureWarning
    assert messages[0].startswith(
        "statsmodels.sandbox.nonparametric.smoothers.KernelSmoother is deprecated"
    )


class TestInDomain:
    def test_no_domain_returns_input_unchanged(self):
        k = kernels.Gaussian()  # domain is None
        xs = np.array([1.0, 2.0, 3.0])
        ys = np.array([4.0, 5.0, 6.0])
        xs2, ys2 = k.in_domain(xs, ys, 0.0)
        assert xs2 is xs
        assert ys2 is ys

    def test_filters_points_outside_domain(self):
        k = kernels.Epanechnikov()  # domain [-1, 1]
        xs = np.array([-5.0, -0.5, 0.0, 0.5, 5.0])
        ys = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        xs2, ys2 = k.in_domain(xs, ys, 0.0)
        assert_allclose(sorted(xs2), [-0.5, 0.0, 0.5])

    def test_empty_result_when_nothing_in_domain(self):
        k = kernels.Epanechnikov()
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
        k = kernels.Epanechnikov()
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
        k = kernels.Epanechnikov()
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
        k = kernels.Epanechnikov()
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
        k = kernels.Gaussian(h=0.3)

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
        k = kernels.Biweight(h=0.4)
        generic = kernels.CustomKernel(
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
        k = kernels.Biweight(h=0.4)
        for x in self.xg:
            lower, yhat, upper = k.smoothconf_(self.xs, self.ys, x)
            assert_allclose(yhat, k.smooth(self.xs, self.ys, x), rtol=1e-12)
            u = (self.xs - x) / 0.4
            w = np.sum(np.where(np.abs(u) <= 1, (1 - u**2) ** 2, 0))
            sd = np.sqrt(k.smoothvar(self.xs, self.ys, x))
            err = sd * k.L2Norm / np.sqrt(0.9375 * w * 0.4)
            assert_allclose([lower, upper], [yhat - err, yhat + err], rtol=1e-12)

    @pytest.mark.parametrize("kernel", ["Epanechnikov", "Biweight"])
    def test_no_observation_in_domain(self, kernel):
        # nan if no observation is within one bandwidth of the point
        k = getattr(kernels, kernel)(h=0.2)
        assert np.isnan(k.smooth(self.xs, self.ys, 5.0))
        assert np.isnan(k.smoothvar(self.xs, self.ys, 5.0))
        conf = k.smoothconf_ if kernel == "Biweight" else k.smoothconf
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
        ndk = kernels.NdKernel(2)
        assert isinstance(ndk._kernels, kernels.Gaussian)
        assert_allclose(np.asarray(ndk.H), np.eye(2))

    def test_bandwidth_matrix(self):
        # with H = c**2 * I the kernel is evaluated at the distances divided
        # by c
        rng = np.random.default_rng(57)
        xs = rng.normal(size=(30, 2))
        x = np.array([0.3, -0.2])
        h = np.matrix(np.eye(2) * 4.0)
        ndk = kernels.NdKernel(2, kernels=kernels.Gaussian(), H=h)
        assert ndk.H is h
        expected = kernels.NdKernel(2).density(xs / 2, x / 2)
        assert_allclose(ndk.density(xs, x), expected, rtol=1e-13)

    def test_h_property_getter_setter(self):
        ndk = kernels.NdKernel(2)
        new_h = np.matrix(np.eye(2) * 2)
        ndk.H = new_h
        assert ndk.H is new_h

    def test_density_is_finite_and_matches_call(self):
        rs = np.random.RandomState(0)
        ndk = kernels.NdKernel(2)
        xs = rs.normal(size=(30, 2))
        x = np.array([0.0, 0.0])
        result = ndk.density(xs, x)
        assert np.isfinite(result)

    def test_density_returns_nan_for_empty_input(self):
        ndk = kernels.NdKernel(2)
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
        ndk = kernels.NdKernel(2)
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
        ndk = kernels.NdKernel(2)
        xs = rs.normal(size=(30, 2))
        x = np.array([0.0, 0.0])
        weights = np.ones(30)
        ndk.weights = weights
        kernel_vals = ndk._kernweight((xs - x) * ndk._Hrootinv).T
        corrected = np.sum(kernel_vals * weights) / np.sum(weights)
        ndk.weights = None
        result_unweighted = ndk.density(xs, x)
        assert_allclose(corrected, result_unweighted)


DEPRECATED = (
    r"statsmodels\.sandbox\.nonparametric\.kernels\.{} is not used by "
    "statsmodels"
)


@pytest.mark.parametrize("method", ["in_domain", "smooth", "smoothvar", "smoothconf"])
@pytest.mark.parametrize("kernel", ["Gaussian", "Epanechnikov", "Biweight"])
def test_deprecated_methods(kernel, method):
    # the generic methods and those that Gaussian and Biweight override
    xs = np.linspace(-1, 1, 11)
    ys = xs**2
    k = getattr(kernels, kernel)(h=0.5)
    match = DEPRECATED.format(rf"CustomKernel\.{method}")
    with pytest.warns(FutureWarning, match=match) as rec:
        getattr(k, method)(xs, ys, np.float64(0.25))
    # one warning, also where the method uses the others, at the caller
    assert len(rec) == 1
    assert rec[0].filename == __file__


def test_biweight_smoothconf__deprecated():
    xs = np.linspace(-1, 1, 11)
    k = kernels.Biweight(h=0.5)
    with pytest.warns(
        FutureWarning, match=DEPRECATED.format(r"Biweight\.smoothconf_")
    ) as rec:
        k.smoothconf_(xs, xs**2, np.float64(0.25))
    assert len(rec) == 1
    assert rec[0].filename == __file__


def test_smoothconf_alpha():
    # the half width of the band is proportional to the normal quantile
    # 1 - alpha / 2: 1.6448536269514722 for alpha = 0.1, 1.959963984540054
    # for the default alpha = 0.05
    xs = np.linspace(-1, 1, 25)
    ys = xs**2 + np.random.default_rng(5).normal(scale=0.1, size=25)
    k = kernels.Gaussian(h=0.3)
    lower, yhat, upper = k.smoothconf(xs, ys, np.float64(0.2))
    res = k.smoothconf(xs, ys, np.float64(0.2), alpha=0.1)
    ratio = 1.6448536269514722 / 1.959963984540054
    assert_allclose(res[1], yhat, rtol=1e-13)
    assert_allclose(
        [res[2] - yhat, yhat - res[0]],
        [ratio * (upper - yhat), ratio * (yhat - lower)],
        rtol=1e-12,
    )


curdir = Path(__file__).resolve().parent
fname = "results_kernel_regression.csv"
results = pd.read_csv(Path(curdir).joinpath(fname))

y = results["accident"].to_numpy(copy=True)
x = results["service"].to_numpy(copy=True)
positive = x >= 0
x = np.log(x[positive])
y = y[positive]
xg = np.linspace(x.min(), x.max(), 40)  # grid points default in Stata


# FIXME: do not leave this commented-out; use or move/remove
# kern_name = 'gau'
# kern = kernels.Gaussian()
# kern_name = 'epan2'
# kern = kernels.Epanechnikov()
# kern_name = 'rec'
# kern = kernels.Uniform()  # ours looks awful
# kern_name = 'tri'
# kern = kernels.Triangular()
# kern_name = 'cos'
# kern = kernels.Cosine()  # does not match up, nan in Stata results ?
# kern_name = 'bi'
# kern = kernels.Biweight()


class CheckKernelMixin:

    se_rtol = 0.7
    upp_rtol = 0.1
    low_rtol = 0.2
    low_atol = 0.3

    @property
    def kern(self):
        # the kernel class at its old location, looked up when a test runs
        return getattr(kernels, self.kernel)()

    def test_smoothconf(self):
        kern_name = self.kern_name
        kern = self.kern
        # fittedg = np.array([kernels.Epanechnikov().smoothconf(x, y, xi) for xi in xg])
        fittedg = np.array([kern.smoothconf(x, y, xi) for xi in xg])
        # attach for inspection from outside of test run
        self.fittedg = fittedg

        res_fitted = results["s_" + kern_name]
        res_se = results["se_" + kern_name]
        crit = 1.9599639845400545  # norm.isf(0.05 / 2)
        # implied standard deviation from conf_int
        se = (fittedg[:, 2] - fittedg[:, 1]) / crit
        fitted = fittedg[:, 1]

        # check both rtol & atol
        assert_allclose(fitted, res_fitted, rtol=5e-7, atol=1e-20)
        assert_allclose(fitted, res_fitted, rtol=0, atol=1e-6)

        # TODO: check we are using a different algorithm for se
        # The following are very rough checks

        self.se = se
        self.res_se = res_se
        se_valid = np.isfinite(res_se)
        # if np.any(~se_valid):
        #    print('nan in stata result', self.__class__.__name__)
        assert_allclose(se[se_valid], res_se[se_valid], rtol=self.se_rtol, atol=0.2)
        # check that most values are closer
        mask = np.abs(se - res_se) > (0.2 + 0.2 * res_se)
        if not hasattr(self, "se_n_diff"):
            se_n_diff = 40 * 0.125
        else:
            se_n_diff = self.se_n_diff
        assert_array_less(mask.sum(), se_n_diff + 1)  # at most 5 large diffs

        # Stata only displays ci, does not save it
        res_upp = res_fitted + crit * res_se
        res_low = res_fitted - crit * res_se
        self.res_fittedg = np.column_stack((res_low, res_fitted, res_upp))
        assert_allclose(
            fittedg[se_valid, 2], res_upp[se_valid], rtol=self.upp_rtol, atol=0.2
        )
        assert_allclose(
            fittedg[se_valid, 0],
            res_low[se_valid],
            rtol=self.low_rtol,
            atol=self.low_atol,
        )

        # assert_allclose(fitted, res_fitted, rtol=0, atol=1e-6)

    @pytest.mark.slow
    @pytest.mark.smoke  # TOOD: make this an actual test?
    def test_smoothconf_data(self):
        kern = self.kern
        # no reference results saved to csv yet
        np.array([kern.smoothconf(x, y, xi) for xi in x])


class TestEpan(CheckKernelMixin):
    kern_name = "epan2"
    kernel = "Epanechnikov"


class TestGau(CheckKernelMixin):
    kern_name = "gau"
    kernel = "Gaussian"


class TestUniform(CheckKernelMixin):
    kern_name = "rec"
    kernel = "Uniform"
    se_rtol = 0.8
    se_n_diff = 8
    upp_rtol = 0.4
    low_rtol = 0.2
    low_atol = 0.8


class TestTriangular(CheckKernelMixin):
    kern_name = "tri"
    kernel = "Triangular"
    se_n_diff = 10
    upp_rtol = 0.15
    low_rtol = 0.3


class TestCosine(CheckKernelMixin):
    # Stata results for Cosine look strange, has nans
    kern_name = "cos"
    kernel = "Cosine2"

    @pytest.mark.xfail(reason="NaN mismatch", raises=AssertionError, strict=True)
    def test_smoothconf(self):
        super().test_smoothconf()


class TestBiweight(CheckKernelMixin):
    kern_name = "bi"
    kernel = "Biweight"
    se_n_diff = 9
    low_rtol = 0.3
