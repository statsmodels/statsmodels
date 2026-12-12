"""
Tests of the deprecated module statsmodels.sandbox.stats.runs

The code and its tests are in statsmodels.stats.runs.
"""

import importlib
import warnings

import numpy as np
from numpy.testing import assert_allclose
import pytest

from statsmodels.stats import runs

MOVED = ["Runs", "runstest_1samp", "runstest_2samp"]
DEPRECATED = {
    "TotalRunsProb": runs._TotalRunsProb,
    "RunsProb": runs._RunsProb,
    "median_test_ksample": runs._median_test_ksample,
}


def test_moved_names_are_the_public_names():
    assert sorted(runs.__all__) == MOVED


def test_import_does_not_warn():
    module = importlib.import_module("statsmodels.sandbox.stats.runs")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        # runs the module code again
        importlib.reload(module)
        import statsmodels.sandbox.stats.runs  # noqa: F401


@pytest.mark.parametrize("name", MOVED)
def test_moved(name):
    from statsmodels.sandbox.stats import runs as sandbox_runs

    match = (
        f"statsmodels.sandbox.stats.runs.{name} has been moved to "
        "statsmodels.stats.runs. The sandbox location is deprecated and will be "
        "removed after statsmodels 0.18 is released. Use "
        f"statsmodels.stats.runs.{name} instead."
    )
    with pytest.warns(FutureWarning, match=match) as record:
        obj = getattr(sandbox_runs, name)
    assert obj is getattr(runs, name)
    # the warning points at the line that uses the old name
    assert record[0].filename == __file__


@pytest.mark.parametrize(
    "name, text",
    [
        ("TotalRunsProb", "is not used by statsmodels and is deprecated. It will"),
        ("RunsProb", "is not used by statsmodels and is deprecated. It will"),
        (
            "median_test_ksample",
            (
                "is deprecated and will be removed after statsmodels 0.18 is "
                "released. Use scipy.stats.median_test(..., correction=False) "
                "instead."
            ),
        ),
    ],
)
def test_deprecated(name, text):
    from statsmodels.sandbox.stats import runs as sandbox_runs

    match = f"statsmodels.sandbox.stats.runs.{name} is"
    with pytest.warns(FutureWarning, match=match) as record:
        obj = getattr(sandbox_runs, name)
    assert obj is DEPRECATED[name]
    message = str(record[0].message)
    assert text in message
    assert "removed after statsmodels 0.18 is released" in message
    assert record[0].filename == __file__


def test_from_import_warns():
    with pytest.warns(FutureWarning, match="moved to statsmodels.stats.runs"):
        from statsmodels.sandbox.stats.runs import runstest_1samp
    x = np.array([1.0, 3, 2, 5, 4, 6, 8, 7, 9, 10])
    assert_allclose(runstest_1samp(x), runs.runstest_1samp(x))


def test_unknown_name():
    from statsmodels.sandbox.stats import runs as sandbox_runs

    with pytest.raises(AttributeError, match="has no attribute 'runs_test'"):
        sandbox_runs.runs_test  # noqa: B018
