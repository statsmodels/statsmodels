"""
Deprecated location of the kernels of the univariate kernel density estimator

The kernel classes have moved to the private module
statsmodels.nonparametric._kde_kernels; KDEUnivariate selects them with the
kernel argument of its fit method. NdKernel is deprecated. All of these names
warn when they are accessed here, and will be removed from this module after
statsmodels 0.18 is released.
"""

import warnings

from statsmodels.nonparametric import _kde_kernels as _kernels

_MOVED = (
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
)

_DEPRECATED = {"NdKernel": _kernels._NdKernel}


def __getattr__(name):
    if name in _MOVED:
        obj = getattr(_kernels, name)
        msg = (
            f"statsmodels.sandbox.nonparametric.kernels.{name} has been moved to "
            "the private module statsmodels.nonparametric._kde_kernels. The "
            "sandbox location is deprecated and will be removed after "
            "statsmodels 0.18 is released. Use the kernel argument of "
            "statsmodels.nonparametric.kde.KDEUnivariate.fit to select a kernel "
            "instead."
        )
    elif name in _DEPRECATED:
        obj = _DEPRECATED[name]
        msg = (
            f"statsmodels.sandbox.nonparametric.kernels.{name} is not used by "
            "statsmodels and is deprecated. It will be removed after "
            "statsmodels 0.18 is released."
        )
    else:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    warnings.warn(msg, FutureWarning, stacklevel=2)
    return obj
