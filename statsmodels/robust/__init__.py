"""Robust statistical models"""
__all__ = [
    "CovDetMCD",
    "CovDetMM",
    "CovDetS",
    "CovM",
    "Huber",
    "HuberScale",
    "MScale",
    "RLMDetS",
    "RLMDetSMM",
    "covariance",
    "mad",
    "norms",
    "resistant_linear_model",
    "test",
]
import warnings

from statsmodels.tools._test_runner import PytestTester
from statsmodels.tools.sm_exceptions import _stacklevel_outside_statsmodels

from . import covariance, norms, resistant_linear_model
from .covariance import CovDetMCD, CovDetMM, CovDetS, CovM
from .resistant_linear_model import RLMDetS, RLMDetSMM
from .scale import Huber, HuberScale, MScale, _hubers_scale, mad

test = PytestTester()

# Names that nothing in statsmodels uses. They are deprecated and kept
# until statsmodels 0.18 is released.
_DEPRECATED = {
    "hubers_scale": _hubers_scale,
}


def __getattr__(name):
    if name in _DEPRECATED:
        warnings.warn(
            f"statsmodels.robust.{name} is not used by statsmodels and is "
            "deprecated. It will be removed after statsmodels 0.18 is "
            "released. Use HuberScale() instead.",
            FutureWarning,
            stacklevel=_stacklevel_outside_statsmodels(),
        )
        return _DEPRECATED[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
