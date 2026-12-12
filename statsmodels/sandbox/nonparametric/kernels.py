"""
Deprecated location of the kernels of the univariate kernel density estimator

The kernel classes Biweight, Cosine, Cosine2, CustomKernel, Epanechnikov,
Gaussian, Triangular, Tricube, Triweight and Uniform have moved to
statsmodels.nonparametric.kde_kernels. Importing them from this module is
deprecated and stops working in statsmodels 0.18.0. NdKernel is not used by
statsmodels and is deprecated. Every name warns when it is accessed here.
"""

import warnings

from statsmodels.nonparametric import kde_kernels as _kernels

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
            f"statsmodels.sandbox.nonparametric.kernels.{name} has moved to "
            f"statsmodels.nonparametric.kde_kernels.{name}. The old location is "
            "deprecated and will be removed in statsmodels 0.18.0."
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
