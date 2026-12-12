"""
Deprecated location of the Generalized Method of Moments (GMM) classes

GMM and GMMResults have moved to statsmodels.base.gmm, and IVGMM, IVGMMResults
and NonlinearIVGMM to statsmodels.regression.gmm. Importing these names from
statsmodels.sandbox.regression.gmm is deprecated and stops working in
statsmodels 0.18.0.

The other names of this module, IV2SLS, IVRegressionResults, LinearIVGMM,
spec_hausman, DistQuantilesGMM, maxabs and results_class_dict, are deprecated
and will be removed after statsmodels 0.18 is released.
"""

import warnings

from statsmodels.base import gmm as _base_gmm
from statsmodels.regression import gmm as _regression_gmm
from statsmodels.regression.gmm import (  # noqa: F401  deprecated, warn when used
    _IV2SLS as IV2SLS,
    _DistQuantilesGMM as DistQuantilesGMM,
    _IVRegressionResults as IVRegressionResults,
    _LinearIVGMM as LinearIVGMM,
    _spec_hausman as spec_hausman,
)

_MOVED = {
    "GMM": _base_gmm,
    "GMMResults": _base_gmm,
    "IVGMM": _regression_gmm,
    "IVGMMResults": _regression_gmm,
    "NonlinearIVGMM": _regression_gmm,
}


def maxabs(x):
    """
    Maximum of the absolute values of x

    .. deprecated:: 0.16.0

       statsmodels.sandbox.regression.gmm.maxabs is deprecated and will be
       removed after statsmodels 0.18 is released. Use
       numpy.max(numpy.abs(x)) instead.
    """
    warnings.warn(
        "statsmodels.sandbox.regression.gmm.maxabs is deprecated and will be "
        "removed after statsmodels 0.18 is released. Use "
        "numpy.max(numpy.abs(x)) instead.",
        FutureWarning,
        stacklevel=2,
    )
    return _base_gmm._maxabs(x)


def __getattr__(name):
    if name in _MOVED:
        new_path = _MOVED[name].__name__
        warnings.warn(
            f"statsmodels.sandbox.regression.gmm.{name} has moved to "
            f"{new_path}.{name}. The old location is deprecated and will be "
            "removed in statsmodels 0.18.0.",
            FutureWarning,
            stacklevel=2,
        )
        return getattr(_MOVED[name], name)
    if name == "results_class_dict":
        warnings.warn(
            "statsmodels.sandbox.regression.gmm.results_class_dict is not used "
            "by statsmodels and is deprecated. It will be removed after "
            "statsmodels 0.18 is released.",
            FutureWarning,
            stacklevel=2,
        )
        return _base_gmm._results_class_dict
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
