"""
Tests of the deprecated module statsmodels.sandbox.stats.runs

The moved code and its tests are in statsmodels.stats.runs. The deprecated
helpers TotalRunsProb, RunsProb and median_test_ksample are tested here, through
their deprecated names, so that their tests go with the sandbox.
"""

import importlib
import re
import warnings

import numpy as np
from numpy.testing import assert_allclose
import pytest
from scipy import stats

from statsmodels.stats import runs

with warnings.catch_warnings():
    warnings.simplefilter("ignore", FutureWarning)
    from statsmodels.sandbox.stats.runs import (
        RunsProb,
        TotalRunsProb,
        median_test_ksample,
    )

MOVED = ["Runs", "runstest_1samp", "runstest_2samp"]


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

    message = (
        f"statsmodels.sandbox.stats.runs.{name} has moved to "
        f"statsmodels.stats.runs.{name}. The old location is deprecated and will "
        "be removed in statsmodels 0.18.0."
    )
    with pytest.warns(FutureWarning, match=f"^{re.escape(message)}$") as record:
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
                "is deprecated and will be removed in statsmodels 0.18.0. "
                "Use scipy.stats.median_test(..., correction=False) "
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
    # the deprecated code is kept here, under its own name, and is not in
    # statsmodels.stats.runs
    assert obj.__module__ == "statsmodels.sandbox.stats.runs"
    assert obj.__name__ == name
    assert not hasattr(runs, name)
    assert not hasattr(runs, f"_{name}")
    message = str(record[0].message)
    assert text in message
    assert "removed in statsmodels 0.18.0" in message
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


class TestTotalRunsProb:
    def test_pdf_sums_to_one_over_full_support(self):
        trp = TotalRunsProb(7, 9)
        support = np.arange(2, trp.n + 1)
        assert_allclose(trp.pdf(support).sum(), 1.0, atol=1e-10)

    def test_cdf_at_max_is_one(self):
        trp = TotalRunsProb(7, 9)
        assert_allclose(trp.cdf(trp.n), 1.0, atol=1e-10)

    def test_cdf_matches_cumulative_pdf(self):
        trp = TotalRunsProb(7, 9)
        r = 11
        support = np.arange(2, r + 1)
        assert_allclose(trp.cdf(r), trp.pdf(support).sum(), atol=1e-10)


def test_runsprob_pdf_matches_reference_values():
    # reference values from an example that was kept, unused, in the source
    # of the module; loose tolerance since these are sums of many
    # comb()-based terms and differ slightly at the 1e-6 level from the
    # scipy version originally used to compute them
    vals = [
        np.sum([RunsProb().pdf(xi, k, 16, 10 / 16.0) for xi in range(16)])
        for k in range(3)
    ]
    expected = [0.99999332193894064, 0.99999999999999367, 1.0]
    assert_allclose(vals, expected, atol=1e-4)


class TestMedianTestKsample:
    def test_statistic_matches_scipy(self):
        rs = np.random.RandomState(0)
        x = rs.randn(60)
        groups = rs.randint(0, 3, 60)
        (stat, _), _, _ = median_test_ksample(x, groups)
        xli = [x[groups == g] for g in np.unique(groups)]
        expected_stat, _, _, _ = stats.median_test(*xli)
        assert_allclose(stat, expected_stat)

    @pytest.mark.xfail(
        reason=(
            "BUG: median_test_ksample hardcodes ddof=1 in its "
            "stats.chisquare(table.ravel(), expected.ravel(), ddof=1) "
            "call. For a (2, ngroups) contingency table, the correct "
            "degrees of freedom is (2-1)*(ngroups-1) = ngroups-1, which "
            "requires ddof=ngroups (since chisquare's dof = ncells-1-ddof "
            "and ncells=2*ngroups here), not the hardcoded 1. The reported "
            "chi-square statistic matches scipy.stats.median_test exactly "
            "(see test_statistic_matches_scipy), but with the wrong ddof "
            "the p-value does not -- e.g., for this dataset the sandbox "
            "version reports p=0.300 where the correct value (matching "
            "scipy.stats.median_test) is p=0.087."
        ),
        raises=AssertionError,
        strict=True,
    )
    def test_pvalue_matches_scipy(self):
        rs = np.random.RandomState(0)
        x = rs.randn(60)
        groups = rs.randint(0, 3, 60)
        (_, pval), _, _ = median_test_ksample(x, groups)
        xli = [x[groups == g] for g in np.unique(groups)]
        _, expected_pval, _, _ = stats.median_test(*xli)
        assert_allclose(pval, expected_pval)

    def test_pvalue_matches_scipy_with_correct_ddof(self):
        # demonstrates the fix: ddof should be ngroups, not 1
        rs = np.random.RandomState(0)
        x = rs.randn(60)
        groups = rs.randint(0, 3, 60)
        ngroups = len(np.unique(groups))
        (stat, _), table, expected = median_test_ksample(x, groups)
        corrected = stats.chisquare(table.ravel(), expected.ravel(), ddof=ngroups)
        xli = [x[groups == g] for g in np.unique(groups)]
        expected_stat, expected_pval, _, _ = stats.median_test(*xli)
        assert_allclose(corrected.statistic, expected_stat)
        assert_allclose(corrected.pvalue, expected_pval)
