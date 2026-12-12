"""Time series analysis in the sandbox

``movmean``, ``movmoment``, ``movorder`` and ``movvar`` from
``statsmodels.sandbox.tsa.movstat`` are re-exported here. They are
deprecated and will be removed after statsmodels 0.18 is released.
"""

from .movstat import movmean, movmoment, movorder, movvar  # noqa:F401
