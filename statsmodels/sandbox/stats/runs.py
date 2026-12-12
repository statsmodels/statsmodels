"""
Deprecated location of the runs tests

Runs, runstest_1samp and runstest_2samp have moved to statsmodels.stats.runs.
TotalRunsProb, RunsProb and median_test_ksample are deprecated. All of these
names warn when they are accessed here, and will be removed from this module
after statsmodels 0.18 is released.
"""

import warnings

from statsmodels.stats import runs as _runs

_MOVED = ("Runs", "runstest_1samp", "runstest_2samp")

# name: (object, replacement); no replacement for the unused names
_DEPRECATED = {
    "TotalRunsProb": (_runs._TotalRunsProb, None),
    "RunsProb": (_runs._RunsProb, None),
    "median_test_ksample": (
        _runs._median_test_ksample,
        "scipy.stats.median_test(..., correction=False)",
    ),
}


def __getattr__(name):
    if name in _MOVED:
        obj = getattr(_runs, name)
        msg = (
            f"statsmodels.sandbox.stats.runs.{name} has been moved to "
            f"statsmodels.stats.runs. The sandbox location is deprecated and "
            f"will be removed after statsmodels 0.18 is released. Use "
            f"statsmodels.stats.runs.{name} instead."
        )
    elif name in _DEPRECATED:
        obj, replacement = _DEPRECATED[name]
        if replacement is None:
            msg = (
                f"statsmodels.sandbox.stats.runs.{name} is not used by "
                "statsmodels and is deprecated. It will be removed after "
                "statsmodels 0.18 is released."
            )
        else:
            msg = (
                f"statsmodels.sandbox.stats.runs.{name} is deprecated and will "
                "be removed after statsmodels 0.18 is released. Use "
                f"{replacement} instead."
            )
    else:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    warnings.warn(msg, FutureWarning, stacklevel=2)
    return obj
