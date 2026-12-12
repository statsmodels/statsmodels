"""
Tests of the deprecated module statsmodels.sandbox.nonparametric.kernels

The code and its tests are in statsmodels.nonparametric._kde_kernels.
"""

import importlib
import re
import warnings

import numpy as np
from numpy.testing import assert_allclose
import pytest

from statsmodels.nonparametric import _kde_kernels
from statsmodels.sandbox.nonparametric.smoothers import KernelSmoother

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
    assert sorted(_kde_kernels.__all__) == MOVED


def test_import_does_not_warn():
    module = importlib.import_module("statsmodels.sandbox.nonparametric.kernels")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        # runs the module code again
        importlib.reload(module)
        import statsmodels.sandbox.nonparametric.kernels  # noqa: F401


@pytest.mark.parametrize("name", MOVED)
def test_moved(name):
    from statsmodels.sandbox.nonparametric import kernels

    match = (
        f"statsmodels.sandbox.nonparametric.kernels.{name} has been moved to the "
        "private module statsmodels.nonparametric._kde_kernels. The sandbox "
        "location is deprecated and will be removed after statsmodels 0.18 is "
        "released. Use the kernel argument of "
        "statsmodels.nonparametric.kde.KDEUnivariate.fit to select a kernel "
        "instead."
    )
    with pytest.warns(FutureWarning, match=re.escape(match)) as record:
        obj = getattr(kernels, name)
    assert obj is getattr(_kde_kernels, name)
    # the warning points at the line that uses the old name
    assert len(record) == 1
    assert record[0].filename == __file__


def test_deprecated():
    from statsmodels.sandbox.nonparametric import kernels

    match = (
        "statsmodels.sandbox.nonparametric.kernels.NdKernel is not used by "
        "statsmodels and is deprecated. It will be removed after statsmodels "
        "0.18 is released."
    )
    with pytest.warns(FutureWarning, match=re.escape(match)) as record:
        obj = kernels.NdKernel
    assert obj is _kde_kernels._NdKernel
    assert len(record) == 1
    assert record[0].filename == __file__


def test_from_import_warns():
    with pytest.warns(FutureWarning, match="moved to the private module"):
        from statsmodels.sandbox.nonparametric.kernels import Epanechnikov
    xs = np.array([-0.5, 0.0, 0.2, 0.7])
    assert_allclose(
        Epanechnikov(h=0.5).density(xs, 0.1),
        _kde_kernels.Epanechnikov(h=0.5).density(xs, 0.1),
    )


def test_unknown_name():
    from statsmodels.sandbox.nonparametric import kernels

    with pytest.raises(AttributeError, match="has no attribute 'Gaussian2'"):
        kernels.Gaussian2  # noqa: B018


@pytest.mark.parametrize("kernel", [None, "Gaussian", "Epanechnikov", "Biweight"])
def test_kernelsmoother_warns_once(kernel):
    # A KernelSmoother warns about itself when it is created, and its
    # methods do not warn about the kernels they use
    rng = np.random.default_rng(1618)
    x = np.linspace(-2, 2, 50)
    y = x**2 + rng.normal(scale=0.2, size=50)
    xg = np.array([-1.0, 0.0, 1.0])
    kern = None if kernel is None else getattr(_kde_kernels, kernel)(h=0.5)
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
