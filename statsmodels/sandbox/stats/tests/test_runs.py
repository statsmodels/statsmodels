"""
Tests corresponding to sandbox.stats.runs
"""

import numpy as np
from numpy.testing import assert_allclose, assert_almost_equal, assert_array_equal
import pandas as pd
import pytest
from scipy import stats

from statsmodels.sandbox.stats.runs import (
    Runs,
    RunsProb,
    TotalRunsProb,
    median_test_ksample,
    runstest_1samp,
    runstest_2samp,
)


def test_mean_cutoff():
    x = [1] * 5 + [2] * 6 + [3] * 8
    cutoff = "mean"
    expected = (-4.007095978613213, 6.146988816717466e-05)
    results = runstest_1samp(x, cutoff=cutoff, correction=False)
    assert_almost_equal(expected, results)


def test_median_cutoff():
    x = [1] * 5 + [2] * 6 + [3] * 8
    cutoff = "median"
    expected = (-3.944254410803499, 8.004864125547193e-05)
    results = runstest_1samp(x, cutoff=cutoff, correction=False)
    assert_almost_equal(expected, results)


def test_numeric_cutoff():
    x = [1] * 5 + [2] * 6 + [3] * 8
    cutoff = 2
    expected = (-3.944254410803499, 8.004864125547193e-05)
    results = runstest_1samp(x, cutoff=cutoff, correction=False)
    assert_almost_equal(expected, results)


def test_invalid_string_cutoff_raises():
    x = [1] * 5 + [2] * 6 + [3] * 8
    with pytest.raises(ValueError, match="cutoff"):
        runstest_1samp(x, cutoff="not-a-cutoff")


def test_single_run():
    x = [1] * 10
    expected = (-2.8856349, 0.0039062)
    results = runstest_1samp(x)
    assert_almost_equal(expected, results)


class TestRunsClass:
    def test_basic_attributes(self):
        x1 = np.array([1, 1, 1, 0, 0, 1, 0, 1, 0, 1, 1, 1, 0, 1, 0, 1])
        r = Runs(x1)
        assert r.n_runs == 11
        assert r.n_pos == (x1 == 1).sum()
        assert_array_equal(r.runs, [3, 2, 1, 1, 1, 1, 3, 1, 1, 1, 1])
        # every run length is accounted for as either pos or neg
        assert r.runs_pos.sum() + r.runs_neg.sum() == len(x1)

    def test_all_same_value_is_single_run(self):
        r = Runs(np.ones(6))
        assert r.n_runs == 1
        assert_array_equal(r.runs, [6])

    def test_runs_test_matches_runstest_1samp(self):
        x1 = np.array([1, 1, 1, 0, 0, 1, 0, 1, 0, 1, 1, 1, 0, 1, 0, 1])
        z, p = Runs(x1).runs_test()
        z2, p2 = runstest_1samp(x1, cutoff=0.5)
        assert_allclose((z, p), (z2, p2))


def test_runstest_2samp_no_ties():
    rs = np.random.RandomState(0)
    x = rs.normal(size=20)
    y = rs.normal(loc=3, size=20)
    z, p = runstest_2samp(x, y)
    # very separated samples should show up as far too few runs (large
    # negative z, small p-value)
    assert z < 0
    assert p < 0.01


def test_runstest_2samp_with_groups_argument():
    rs = np.random.RandomState(0)
    x = rs.normal(size=15)
    y = rs.normal(size=15)
    combined = np.concatenate([x, y])
    groups = np.concatenate([np.zeros(15), np.ones(15)])
    z1, p1 = runstest_2samp(combined, groups=groups)
    z2, p2 = runstest_2samp(x, y)
    assert_allclose((z1, p1), (z2, p2))


# Reference values below were derived independently by oracle/B_oracle.py,
# which counts runs and computes the Wald-Wolfowitz mean/variance and p-value
# without calling runstest_2samp or Runs.
_EXPECTED_LABEL_CASE = (0.7637626158259734, 0.445008718746736)


def test_runstest_2samp_non_binary_numeric_labels():
    # Arbitrary (including negative) labels must decode to the same 0/1
    # partition as the canonical labels.
    x = np.arange(1, 9)
    g01 = np.array([0, 1, 0, 0, 1, 1, 0, 1])
    assert_allclose(
        runstest_2samp(x, groups=g01, correction=False), _EXPECTED_LABEL_CASE
    )
    for labels in (np.where(g01 == 0, 10, 20), np.where(g01 == 0, -1, -5)):
        assert_allclose(
            runstest_2samp(x, groups=labels, correction=False), _EXPECTED_LABEL_CASE
        )


def test_runstest_2samp_swapped_labels_are_equivalent():
    x = np.arange(1, 9)
    g01 = np.array([0, 1, 0, 0, 1, 1, 0, 1])
    g_hi = np.where(g01 == 0, 10, 20)
    g_swap = np.where(g01 == 0, 20, 10)
    res_hi = runstest_2samp(x, groups=g_hi, correction=False)
    res_swap = runstest_2samp(x, groups=g_swap, correction=False)
    assert_allclose(res_hi, _EXPECTED_LABEL_CASE)
    assert_allclose(res_swap, _EXPECTED_LABEL_CASE)
    assert_allclose(res_hi, res_swap)


def test_runstest_2samp_string_labels():
    x = np.arange(1, 9)
    g01 = np.array([0, 1, 0, 0, 1, 1, 0, 1])
    gstr = np.where(g01 == 0, "alpha", "beta")
    assert_allclose(
        runstest_2samp(x, groups=gstr, correction=False), _EXPECTED_LABEL_CASE
    )


def test_runstest_2samp_python_list_labels():
    x = np.arange(1, 9)
    for labels in ([0, 1, 0, 0, 1, 1, 0, 1], [10, 20, 10, 10, 20, 20, 10, 20]):
        assert_allclose(
            runstest_2samp(x, groups=labels, correction=False), _EXPECTED_LABEL_CASE
        )


def test_runstest_2samp_ndarray_labels_match_two_sample_form():
    x = np.arange(1, 9)
    g01 = np.array([0, 1, 0, 0, 1, 1, 0, 1])
    expected = runstest_2samp(x[g01 == 0], x[g01 == 1], correction=False)
    assert_allclose(runstest_2samp(x, groups=g01.copy(), correction=False), expected)
    assert_allclose(
        runstest_2samp(x, groups=np.where(g01 == 0, 10, 20), correction=False),
        expected,
    )


def test_runstest_2samp_ties_non_binary_labels():
    # Same root cause on the tie-breaking branch: labels must be normalized
    # before Runs sees them.
    x = np.array([1.0, 2.0, 2.0, 3.0, 3.0, 4.0, 4.0, 5.0])
    g01 = np.array([0, 1, 0, 1, 0, 1, 0, 1])
    for labels in (g01, np.where(g01 == 0, 10, 20), [0, 1, 0, 1, 0, 1, 0, 1]):
        assert_allclose(
            runstest_2samp(x, groups=labels, correction=False), _EXPECTED_LABEL_CASE
        )


def test_runstest_2samp_requires_y_or_groups():
    with pytest.raises(ValueError, match="either y or groups"):
        runstest_2samp(np.arange(10))


def test_runstest_2samp_wrong_number_of_groups_raises():
    with pytest.raises(ValueError, match="not exactly two groups"):
        runstest_2samp(
            np.arange(9), groups=np.array([0, 0, 0, 1, 1, 1, 2, 2, 2])
        )


def test_runstest_2samp_with_ties(capsys):
    # forces the tie-breaking branch (adds/subtracts a small eps and takes
    # the max-p-value result of the two perturbations)
    x = np.array([1, 2, 2, 3, 3, 4], dtype=float)
    y = np.array([2, 3, 3, 4, 5, 5], dtype=float)
    z, p = runstest_2samp(x, y)
    assert np.isfinite(z)
    assert 0 <= p <= 1
    captured = capsys.readouterr()
    assert "ties detected" in captured.out


def test_runstest_2samp_with_ties_integer_input():
    # integer data with ties, the case where the tie-breaking noise is added
    # to a copy of x, must give the result of the same data as floats
    x = np.array([1, 2, 2, 3, 3, 4])
    y = np.array([2, 3, 3, 4, 5, 5])
    res = runstest_2samp(x, y)
    res_float = runstest_2samp(x.astype(float), y.astype(float))
    assert_allclose(res, res_float, rtol=1e-12)


def _runs_2samp_args(**kwargs):
    rng = np.random.default_rng(11301)
    args = {"x": rng.standard_normal(20), "groups": np.repeat([0, 1], 10)}
    args.update(kwargs)
    return args


@pytest.mark.parametrize(
    "kwargs, exc, match",
    [
        ({"x": np.ones((10, 2))}, ValueError, "x is required to have ndim 1"),
        (
            {"y": np.ones((10, 2)), "groups": None},
            ValueError,
            "y is required to have ndim 1",
        ),
        (
            {"groups": np.repeat([0, 1], 10).reshape(10, 2)},
            ValueError,
            "groups is required to have ndim 1",
        ),
        ({"groups": np.repeat([0, 1], 11)}, ValueError, "same length as x"),
        ({"groups": np.repeat([0, 1], 7)}, ValueError, "same length as x"),
        (
            {"groups": np.r_[np.zeros(19), np.nan]},
            ValueError,
            "groups must not contain missing",
        ),
        (
            {"groups": np.r_[np.zeros(9), np.ones(10), np.nan]},
            ValueError,
            "groups must not contain missing",
        ),
        (
            {"groups": [0] * 9 + [1] * 10 + [None]},
            ValueError,
            "groups must not contain missing",
        ),
        ({"x": np.r_[np.arange(19.0), np.nan]}, ValueError, "x and y must not"),
        (
            {"y": np.r_[np.arange(9.0), np.nan], "x": np.arange(10.0), "groups": None},
            ValueError,
            "x and y must not",
        ),
        ({"x": np.arange(10.0), "y": [], "groups": None}, ValueError, "empty"),
        ({"x": [], "y": np.arange(10.0), "groups": None}, ValueError, "empty"),
        ({"x": ["a"] * 20}, ValueError, "could not convert"),
        ({"correction": np.array([True, False])}, TypeError, "correction"),
    ],
)
def test_runstest_2samp_invalid_arguments(kwargs, exc, match):
    args = _runs_2samp_args(**kwargs)
    with pytest.raises(exc, match=match):
        runstest_2samp(**args)


@pytest.mark.parametrize("correction", ["no", None, 2.0])
def test_runstest_2samp_correction_not_bool_warns(correction):
    expected = runstest_2samp(**_runs_2samp_args(correction=bool(correction)))
    with pytest.warns(FutureWarning, match="correction"):
        res = runstest_2samp(**_runs_2samp_args(correction=correction))
    assert_allclose(res, expected, rtol=1e-12)


@pytest.mark.parametrize("correction", [True, False, 1, 0, np.True_, np.False_])
def test_runstest_2samp_correction_values(correction):
    # bools, NumPy bools and the integers 0 and 1 are accepted without warning
    res = runstest_2samp(**_runs_2samp_args(correction=correction))
    expected = runstest_2samp(**_runs_2samp_args(correction=bool(correction)))
    assert_allclose(res, expected, rtol=1e-12)
    # the correction (0.5 for fewer than 50 observations) matters here
    res_other = runstest_2samp(**_runs_2samp_args(correction=not correction))
    assert not np.allclose(res, res_other, rtol=1e-6)


@pytest.mark.parametrize("kind", ["list", "series", "frame_column"])
def test_runstest_2samp_array_like_inputs(kind):
    args = _runs_2samp_args()
    expected = runstest_2samp(**args)

    def conv(v):
        return {
            "list": list(v),
            "series": pd.Series(v, index=np.arange(len(v))[::-1]),
            "frame_column": pd.DataFrame({"a": v}),
        }[kind]

    res = runstest_2samp(x=conv(args["x"]), groups=conv(args["groups"]))
    assert_allclose(res, expected, rtol=1e-12)
    # the two-sample form
    xs, ys = args["x"][:10], args["x"][10:]
    assert_allclose(
        runstest_2samp(conv(xs), conv(ys)), runstest_2samp(xs, ys), rtol=1e-12
    )


class TestTotalRunsProb:
    def test_pdf_sums_to_one_over_full_support(self):
        with pytest.warns(FutureWarning, match="TotalRunsProb is not used"):
            trp = TotalRunsProb(7, 9)
        support = np.arange(2, trp.n + 1)
        assert_allclose(trp.pdf(support).sum(), 1.0, atol=1e-10)

    def test_cdf_at_max_is_one(self):
        with pytest.warns(FutureWarning, match="TotalRunsProb is not used"):
            trp = TotalRunsProb(7, 9)
        assert_allclose(trp.cdf(trp.n), 1.0, atol=1e-10)

    def test_cdf_matches_cumulative_pdf(self):
        with pytest.warns(FutureWarning, match="TotalRunsProb is not used"):
            trp = TotalRunsProb(7, 9)
        r = 11
        support = np.arange(2, r + 1)
        assert_allclose(trp.cdf(r), trp.pdf(support).sum(), atol=1e-10)


def test_runsprob_pdf_matches_reference_values():
    # reference values from an example that was kept, unused, in the source
    # of the module; loose tolerance since these are sums of many
    # comb()-based terms and differ slightly at the 1e-6 level from the
    # scipy version originally used to compute them
    with pytest.warns(FutureWarning, match="RunsProb is not used"):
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
        with pytest.warns(FutureWarning, match="median_test_ksample is deprecated"):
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
        with pytest.warns(FutureWarning, match="median_test_ksample is deprecated"):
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
        with pytest.warns(FutureWarning, match="median_test_ksample is deprecated"):
            (stat, _), table, expected = median_test_ksample(x, groups)
        corrected = stats.chisquare(table.ravel(), expected.ravel(), ddof=ngroups)
        xli = [x[groups == g] for g in np.unique(groups)]
        expected_stat, expected_pval, _, _ = stats.median_test(*xli)
        assert_allclose(corrected.statistic, expected_stat)
        assert_allclose(corrected.pvalue, expected_pval)


@pytest.mark.parametrize(
    "name, call, text",
    [
        (
            "TotalRunsProb",
            lambda: TotalRunsProb(4, 5),
            "is not used by statsmodels and is deprecated",
        ),
        ("RunsProb", RunsProb, "is not used by statsmodels and is deprecated"),
        (
            "median_test_ksample",
            lambda: median_test_ksample(np.arange(30.0), np.repeat([0, 1, 2], 10)),
            "Use scipy.stats.median_test(..., correction=False) instead.",
        ),
    ],
)
def test_deprecated(name, call, text):
    match = f"statsmodels.sandbox.stats.runs.{name} is"
    with pytest.warns(FutureWarning, match=match) as record:
        call()
    message = str(record[0].message)
    assert text in message
    assert "removed after statsmodels 0.18 is released" in message
    # the warning points at the line that uses the deprecated name
    assert record[0].filename == __file__
