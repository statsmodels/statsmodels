"""
Holt-Winters exponential smoothing

.. deprecated:: 0.16.0

   ``PY_SMOOTHERS`` is not used by ``ExponentialSmoothing``, is deprecated and
   will be removed after statsmodels 0.18 is released. ``ExponentialSmoothing``
   uses the smoothers in ``SMOOTHERS``.
"""

import warnings

from statsmodels.tools.sm_exceptions import _stacklevel_outside_statsmodels
from statsmodels.tsa.holtwinters._smoothers import PY_SMOOTHERS as _PY_SMOOTHERS
from statsmodels.tsa.holtwinters.model import (
    SMOOTHERS,
    ExponentialSmoothing,
    Holt,
    SimpleExpSmoothing,
)
from statsmodels.tsa.holtwinters.results import HoltWintersResults

__all__ = [
    "SMOOTHERS",
    "ExponentialSmoothing",
    "Holt",
    "HoltWintersResults",
    "SimpleExpSmoothing",
]

# Names that ExponentialSmoothing does not use. They are deprecated and kept
# until statsmodels 0.18 is released. PY_SMOOTHERS is the pure-Python twin of
# SMOOTHERS, kept in _smoothers as the reference for testing the Cython
# smoothers.
_DEPRECATED = {
    "PY_SMOOTHERS": _PY_SMOOTHERS,
}


def __getattr__(name):
    if name in _DEPRECATED:
        warnings.warn(
            f"statsmodels.tsa.holtwinters.{name} is not used by "
            "ExponentialSmoothing and is deprecated. It will be removed after "
            "statsmodels 0.18 is released. ExponentialSmoothing uses the "
            "smoothers in SMOOTHERS.",
            FutureWarning,
            stacklevel=_stacklevel_outside_statsmodels(),
        )
        return _DEPRECATED[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
