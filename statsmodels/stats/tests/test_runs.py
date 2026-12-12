"""
Tests of statsmodels.stats.runs
"""

import itertools
import warnings

import numpy as np
from numpy.testing import assert_allclose, assert_almost_equal, assert_array_equal
import pandas as pd
import pytest
from scipy import stats

from statsmodels.datasets import macrodata
from statsmodels.stats.runs import (
    Runs,
    _median_test_ksample,
    _RunsProb,
    _TotalRunsProb,
    runstest_1samp,
    runstest_2samp,
)
from statsmodels.tools.sm_exceptions import HypothesisTestWarning


def test_mean_cutoff():
    # the expected values here and in the next two tests agree to 1e-15 with
    # DescTools::RunsTest(as.integer(x >= cutoff), exact=FALSE, correct=FALSE)
    # in R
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


# |R - mu| < 0.5: with the continuity correction z is 0 and the p-value 1.
# DescTools::RunsTest(x, exact=FALSE, correct=TRUE) in R gives z = 0, p = 1
# for both sequences, and correct=FALSE the uncorrected values below.
@pytest.mark.parametrize(
    "x, uncorrected",
    [
        # R - mu = 6 - 5.8 = 0.2
        ([0, 0, 1, 0, 1, 1, 0, 1, 1, 1], (0.14048787173725422, 0.88827453440913118)),
        # R - mu = 7 - 7.4615 = -0.4615
        (
            [0, 1, 1, 1, 0, 1, 1, 1, 0, 0, 0, 1, 0],
            (-0.26913678240975403, 0.78782442606844583),
        ),
    ],
)
def test_runs_test_correction_small_difference(x, uncorrected):
    assert_allclose(Runs(x).runs_test(correction=False), uncorrected, rtol=1e-12)
    # z is 0 by the rule, not by rounding
    assert_allclose(Runs(x).runs_test(), (0.0, 1.0), rtol=1e-12, atol=0)
    assert_allclose(runstest_1samp(x, cutoff=0.5), (0.0, 1.0), rtol=1e-12, atol=0)


@pytest.mark.parametrize("n0, n1", [(2, 3), (4, 4), (3, 7), (6, 5), (5, 7)])
def test_runs_test_correction_all_arrangements(n0, n1):
    # the corrected z of every possible number of runs, against the rule
    # z = sign(d) * max(|d| - 0.5, 0) / sigma with d = R - mu
    n = n0 + n1
    mu = 1 + 2 * n0 * n1 / n
    sigma = np.sqrt(2 * n0 * n1 * (2 * n0 * n1 - n) / (n**2 * (n - 1)))
    for ones in itertools.combinations(range(n), n1):
        seq = np.zeros(n)
        seq[list(ones)] = 1
        d = 1 + np.sum(seq[1:] != seq[:-1]) - mu
        expected = np.sign(d) * max(abs(d) - 0.5, 0) / sigma
        z, p = Runs(seq).runs_test()
        # atol: expected is 0 for |d| <= 0.5, where rounding in mu matters
        assert_allclose(z, expected, rtol=1e-12, atol=1e-15)
        assert_allclose(p, 2 * stats.norm.sf(abs(expected)), rtol=1e-12)


def test_runstest_1samp_correction_small_difference():
    # quarterly growth of real GDP, 1959Q2 to 1965Q1: 13 runs above and below
    # the median, equal to the mean number of runs. The uncorrected statistic
    # is 0; the correction must not move it away from 0. DescTools::RunsTest
    # in R gives z = 0, p = 1 with and without the correction.
    data = macrodata.load_pandas().data
    growth = np.diff(np.log(data["realgdp"].to_numpy()))[:24]
    for correction in (True, False):
        res = runstest_1samp(growth, cutoff="median", correction=correction)
        assert_allclose(res, (0.0, 1.0), rtol=1e-12, atol=0)


@pytest.mark.parametrize("correction", [True, False])
def test_runstest_2samp_correction_small_difference(correction):
    # sorted labels 0,1,1,1,0,1,1,1,0,0,0,1,0: R - mu = 7 - 7.4615 = -0.4615.
    # DescTools::RunsTest(x, y, exact=FALSE) in R gives z = 0, p = 1, and
    # DescTools::RunsTest(labels, exact=FALSE, correct=FALSE) the uncorrected
    # values.
    x = [21.3, 30.1, 35.5, 36.0, 36.7, 39.2]
    y = [24.8, 27.6, 30.0, 31.8, 32.8, 34.5, 37.4]
    expected = (0.0, 1.0) if correction else (-0.26913678240975403, 0.7878244260684458)
    res = runstest_2samp(x, y, correction=correction)
    assert_allclose(res, expected, rtol=1e-12, atol=0)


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


_X01 = np.array([1, 1, 1, 0, 0, 1, 0, 1, 0, 1, 1, 1, 0, 1, 0, 1])
# DescTools::RunsTest(x, exact=FALSE, correct=TRUE) in R 4.6.2, DescTools
# 0.99.60; R - mu = 2.5 > 0.5, so the continuity correction applies
_X01_CORRECTED = (1.1094003924504583, 0.26725749315438785)


@pytest.mark.parametrize(
    "kind", ["list", "tuple", "bool", "series", "frame_column", "column"]
)
def test_runs_array_like(kind):
    index = pd.date_range("2000-01-01", periods=_X01.shape[0], freq="D")
    x = {
        "list": _X01.tolist(),
        "tuple": tuple(_X01.tolist()),
        "bool": _X01.astype(bool),
        "series": pd.Series(_X01, index=index),
        "frame_column": pd.DataFrame({"a": _X01}, index=index),
        "column": _X01[:, None],
    }[kind]
    res = Runs(x)
    assert res.n_runs == 11
    assert_allclose(res.runs_test(), _X01_CORRECTED, rtol=1e-12)


@pytest.mark.parametrize(
    "x, match",
    [
        ([], "x must not be empty"),
        (2 * _X01 - 1, "only the values 0 and 1"),
        (_X01 + 1, "only the values 0 and 1"),
        (np.r_[_X01, 2], "only the values 0 and 1"),
        (np.r_[_X01, np.nan], "only the values 0 and 1"),
        (np.column_stack([_X01, _X01]), "x is required to have ndim 1"),
    ],
)
def test_runs_invalid(x, match):
    with pytest.raises(ValueError, match=match):
        Runs(x)


@pytest.mark.parametrize("correction", ["no", None, 2.0])
def test_runs_test_correction_not_bool_warns(correction):
    expected = Runs(_X01).runs_test(correction=bool(correction))
    with pytest.warns(FutureWarning, match="correction"):
        res = Runs(_X01).runs_test(correction=correction)
    assert_allclose(res, expected, rtol=1e-12)
    with pytest.warns(FutureWarning, match="correction"):
        res = runstest_1samp(_X01, cutoff=0.5, correction=correction)
    assert_allclose(res, expected, rtol=1e-12)


# An autocorrelated series; DescTools::RunsTest(as.integer(y >= c),
# exact=FALSE, correct=...) in R with c = mean(y), median(y) and 0
_Y1 = np.array(
    [-0.65, -0.57, 1.32, 1.45, -0.77, -0.47, -0.90, -0.39, -1.84, -0.86, -0.28, 1.41]
    + [1.16, 1.21, -0.77, 1.79, -0.84, 0.60, 0.03, -0.86, -1.17, -1.38, -0.45, -0.38]
)
_Y1_REF = {
    ("mean", True): (-1.0233007361239039, 0.30616567581517862),
    ("mean", False): (-1.2594470598448049, 0.20786890065200181),
    ("median", True): (-0.20871177748418049, 0.83467324551459332),
    ("median", False): (-0.41742355496836098, 0.67636862872446146),
    (0, True): (-1.0233007361239039, 0.30616567581517862),
    (0, False): (-1.2594470598448049, 0.20786890065200181),
}


@pytest.mark.parametrize("cutoff, correction", list(_Y1_REF))
def test_runstest_1samp_reference(cutoff, correction):
    res = runstest_1samp(_Y1, cutoff=cutoff, correction=correction)
    assert_allclose(res, _Y1_REF[cutoff, correction], rtol=1e-10)


@pytest.mark.parametrize(
    "kind", ["ndarray", "list", "series", "frame_column", "column"]
)
def test_runstest_1samp_array_like(kind):
    index = pd.date_range("2000-01-01", periods=_Y1.shape[0], freq="MS")
    x = {
        "ndarray": _Y1,
        "list": _Y1.tolist(),
        "series": pd.Series(_Y1, index=index),
        "frame_column": pd.DataFrame({"y": _Y1}, index=index),
        "column": _Y1[:, None],
    }[kind]
    assert_allclose(runstest_1samp(x), _Y1_REF["mean", True], rtol=1e-10)
    for cutoff in (0, 0.0, np.float64(0.0), np.array(0.0)):
        assert_allclose(runstest_1samp(x, cutoff=cutoff), _Y1_REF[0, True], rtol=1e-10)


@pytest.mark.parametrize(
    "kwargs, exc, match",
    [
        ({"x": []}, ValueError, "x must not be empty"),
        ({"x": np.r_[_Y1, np.nan]}, ValueError, "x must not contain missing"),
        ({"x": np.column_stack([_Y1, _Y1])}, ValueError, "ndim 1"),
        ({"cutoff": True}, TypeError, "cutoff must be float_like"),
        ({"cutoff": None}, TypeError, "cutoff must be float_like"),
        ({"cutoff": "mode"}, ValueError, "cutoff must be one of"),
        ({"correction": np.array([True, False])}, TypeError, "correction"),
    ],
)
def test_runstest_1samp_invalid(kwargs, exc, match):
    args = {"x": _Y1}
    args.update(kwargs)
    # the error comes before any computation that warns (mean of empty x)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with pytest.raises(exc, match=match):
            runstest_1samp(**args)


def test_runs_attributes():
    x = np.array([0, 0, 1, 1, 1, 0, 1, 0, 0, 0, 0, 1, 1])
    # runs counted with itertools.groupby, independently of Runs
    groups = [(key, len(list(grp))) for key, grp in itertools.groupby(x)]
    lengths = np.array([length for _, length in groups])
    signs = np.array([key for key, _ in groups])
    res = Runs(x)
    assert res.n_runs == len(groups)
    assert res.n_pos == 6
    assert_array_equal(res.runs, lengths)
    assert_array_equal(res.runs_sign, signs)
    assert_array_equal(res.runs_pos, lengths[signs == 1])
    assert_array_equal(res.runs_neg, lengths[signs == 0])
    assert_array_equal(res.runstart, np.r_[0, np.cumsum(lengths)])
    assert_array_equal(res.runs_freqs, [0, 2, 2, 1, 1])
    assert_array_equal(res.x, x)
    res.runs_test()
    assert res.npo == 6
    assert res.nne == 7


@pytest.mark.parametrize("n0, n1", [(1, 4), (2, 3), (4, 4), (3, 7), (6, 5)])
def test_runs_test_exact_moments(n0, n1):
    # Under the null hypothesis all arrangements of n0 zeros and n1 ones are
    # equally likely. The mean and standard deviation of the number of runs
    # over all arrangements standardize the statistic without correction.
    n = n0 + n1
    seqs = []
    for ones in itertools.combinations(range(n), n1):
        seq = np.zeros(n)
        seq[list(ones)] = 1
        seqs.append(seq)
    n_runs = np.array([1 + np.sum(seq[1:] != seq[:-1]) for seq in seqs])
    mean = n_runs.mean()
    std = n_runs.std()
    res = np.array([Runs(seq).runs_test(correction=False) for seq in seqs])
    # z * std + mean recovers the number of runs of each arrangement
    assert_allclose(res[:, 0] * std + mean, n_runs, rtol=1e-12)
    assert_allclose(res[:, 1], 2 * stats.norm.cdf(-np.abs(res[:, 0])), rtol=1e-12)


# DescTools::RunsTest(x, exact=FALSE, correct=...) in R 4.6.2, DescTools
# 0.99.60; the uncorrected values agree with tseries::runs.test
_SEQ_FEW = [0, 0, 0, 0, 1, 1, 1, 1, 1, 0, 0, 0, 1, 1, 1, 1, 0, 0, 0, 0]
_SEQ_MANY = [0, 1, 0, 1, 0, 1, 1, 0, 1, 0, 1, 0, 0, 1, 0, 1, 0, 1, 0, 1]
_SEQ_REF = [
    # R - mu = -5.9
    (_SEQ_FEW, True, (-2.5075982592157908, 0.012155478020652335)),
    (_SEQ_FEW, False, (-2.7397832832172533, 0.0061479707870939751)),
    # R - mu = 7
    (_SEQ_MANY, True, (2.9865438962862147, 0.0028215032814356)),
    (_SEQ_MANY, False, (3.2162780421543853, 0.0012986494615703226)),
    # R - mu = 2.5
    (_X01, True, _X01_CORRECTED),
    (_X01, False, (1.386750490563073, 0.16551785869746993)),
]


@pytest.mark.parametrize("x, correction, expected", _SEQ_REF)
def test_runs_test_reference(x, correction, expected):
    assert_allclose(Runs(x).runs_test(correction=correction), expected, rtol=1e-12)
    res = runstest_1samp(x, cutoff=0.5, correction=correction)
    assert_allclose(res, expected, rtol=1e-12)


@pytest.mark.parametrize("correction", [True, False])
def test_runs_test_no_correction_from_50_observations(correction):
    # 60 observations: the continuity correction is not used even if
    # correction is True. DescTools::RunsTest(x, exact=FALSE, correct=FALSE);
    # with correct=TRUE DescTools gives z = -0.31570981143850846.
    x = np.r_[
        np.tile([0, 0, 0, 1, 1, 1, 1, 0, 0, 1], 3),
        np.tile([1, 0, 1, 1, 0, 0, 0, 1, 0, 0], 3),
    ]
    expected = (-0.44725556620455376, 0.65469054530909687)
    res = Runs(x).runs_test(correction=correction)
    assert_allclose(res, expected, rtol=1e-12)


# Two samples without ties. DescTools::RunsTest(x, y, exact=FALSE), which
# always uses the continuity correction, and DescTools::RunsTest(labels,
# exact=FALSE, correct=FALSE) on the group labels sorted by value.
_TWO_SAMPLES = {
    "overlap": (
        [31.8, 32.8, 39.2, 36, 30, 34.5, 37.4],
        [35.5, 27.6, 21.3, 24.8, 36.7, 30 + 1e-6],
        # R - mu = 0.538
        (0.022428065200812749, 0.98210649318649201),
        (0.31399291281137953, 0.75352642152124649),
    ),
    "separated": (
        [0.12, -0.53, 0.88, -1.21, 0.35, -0.07, 0.64, -0.92, 1.05, -0.31],
        [2.91, 3.42, 2.18, 3.77, 2.66, 3.05, 1.89, 3.58, 2.47, 3.21],
        # R - mu = -9
        (-3.905480479758896, 9.4038349588794121e-05),
        (-4.1352146256270661, 3.5462304914688415e-05),
    ),
}


@pytest.mark.parametrize("case", list(_TWO_SAMPLES))
@pytest.mark.parametrize("correction", [True, False])
def test_runstest_2samp_reference(case, correction):
    x, y, corrected, uncorrected = _TWO_SAMPLES[case]
    expected = corrected if correction else uncorrected
    res = runstest_2samp(x, y, correction=correction)
    assert_allclose(res, expected, rtol=1e-12)
    groups = np.repeat([0, 1], [len(x), len(y)])
    res = runstest_2samp(np.r_[x, y], groups=groups, correction=correction)
    assert_allclose(res, expected, rtol=1e-12)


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
        with pytest.warns(HypothesisTestWarning, match="ties detected"):
            res = runstest_2samp(x, groups=labels, correction=False)
        assert_allclose(res, _EXPECTED_LABEL_CASE)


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
    with pytest.warns(HypothesisTestWarning, match="ties detected") as record:
        z, p = runstest_2samp(x, y)
    # the warning points at the caller
    assert record[0].filename == __file__
    assert capsys.readouterr().out == ""
    # The tied observations of x sorted after those of y give the labels
    # 0,1,0,0,1,1,0,0,1,0,1,1 (8 runs), sorted before them
    # 0,0,0,1,0,0,1,1,0,1,1,1 (6 runs); the mean is 7, so both have the same
    # p-value. DescTools::RunsTest(labels, exact=FALSE) in R gives
    # z = 0.30276503540974914 and -0.30276503540974914, p = 0.762068931198003.
    assert_allclose([abs(z), p], [0.30276503540974914, 0.762068931198003], rtol=1e-12)


def test_runstest_2samp_with_ties_integer_input():
    # integer data with ties, the case where the tie-breaking noise is added
    # to a copy of x, must give the result of the same data as floats
    x = np.array([1, 2, 2, 3, 3, 4])
    y = np.array([2, 3, 3, 4, 5, 5])
    with pytest.warns(HypothesisTestWarning, match="ties detected"):
        res = runstest_2samp(x, y)
    with pytest.warns(HypothesisTestWarning, match="ties detected"):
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


# The private objects below are deprecated as
# statsmodels.sandbox.stats.runs.TotalRunsProb, RunsProb and
# median_test_ksample; the warnings are tested in
# statsmodels/sandbox/stats/tests/test_runs.py.


def test_runstest():
    # comparison numbers from R, tseries, runs.test
    # currently only 2-sided used
    x = np.array([1, 1, 1, 0, 0, 1, 0, 1, 0, 1, 1, 1, 0, 1, 0, 1])

    z_twosided = 1.386750
    pvalue_twosided = 0.1655179

    # print Runs(x).runs_test(correction=False)
    assert_almost_equal(
        np.array(Runs(x).runs_test(correction=False)),
        [z_twosided, pvalue_twosided],
        decimal=6,
    )

    # compare with runstest_1samp which should have same indicator
    assert_almost_equal(
        runstest_1samp(x, correction=False), [z_twosided, pvalue_twosided], decimal=6
    )
    rs = np.random.RandomState(89038274)
    x2 = x - 0.5 + rs.uniform(-0.1, 0.1, size=len(x))
    assert_almost_equal(
        runstest_1samp(x2, cutoff=0, correction=False),
        [z_twosided, pvalue_twosided],
        decimal=6,
    )

    assert_almost_equal(
        runstest_1samp(x2, cutoff="mean", correction=False),
        [z_twosided, pvalue_twosided],
        decimal=6,
    )
    assert_almost_equal(
        runstest_1samp(x2, cutoff=x2.mean(), correction=False),
        [z_twosided, pvalue_twosided],
        decimal=6,
    )

    # check median
    assert_almost_equal(
        runstest_1samp(x2, cutoff="median", correction=False),
        runstest_1samp(x2, cutoff=np.median(x2), correction=False),
        decimal=6,
    )


def test_runstest_2sample():
    # regression test, checked with MonteCarlo and looks reasonable

    x = [31.8, 32.8, 39.2, 36, 30, 34.5, 37.4]
    y = [35.5, 27.6, 21.3, 24.8, 36.7, 30]
    y[-1] += 1e-6  # avoid tie that creates warning

    res = runstest_2samp(x, y)
    # R - mu = 8 - 7.4615 = 0.538; DescTools::RunsTest(x, y, exact=FALSE) in R
    # gives (0.022428065200812749, 0.98210649318649201)
    res1 = (0.022428065200812752, 0.98210649318649212)
    assert_allclose(res, res1, rtol=1e-6)

    # check as stacked array
    res2 = runstest_2samp(x, y)
    assert_allclose(res2, res, rtol=1e-6)

    xy = np.concatenate((x, y))
    # The pooled sample has R - mu = 7 - 7.4615 = -0.4615 runs above and below
    # its mean, so the continuity correction gives z = 0 and p = 1, as does
    # DescTools::RunsTest(as.integer(xy >= mean(xy)), exact=FALSE) in R.
    # Before 0.16.0 the correction added 0.5 to R - mu and this returned
    # (0.0224, 0.982), the two-sample value above.
    res_1s = runstest_1samp(xy)
    assert_allclose(res_1s, (0.0, 1.0), rtol=1e-12, atol=0)
    # DescTools::RunsTest(as.integer(xy >= mean(xy)), exact=FALSE,
    # correct=FALSE)
    res_1s_uncorrected = runstest_1samp(xy, correction=False)
    assert_allclose(
        res_1s_uncorrected, (-0.26913678240975403, 0.78782442606844583), rtol=1e-12
    )
    # check cutoff
    res2_1s = runstest_1samp(xy, xy.mean())
    assert_allclose(res2_1s, res_1s, rtol=1e-6)


class TestTotalRunsProb:
    def test_pdf_sums_to_one_over_full_support(self):
        trp = _TotalRunsProb(7, 9)
        support = np.arange(2, trp.n + 1)
        assert_allclose(trp.pdf(support).sum(), 1.0, atol=1e-10)

    def test_cdf_at_max_is_one(self):
        trp = _TotalRunsProb(7, 9)
        assert_allclose(trp.cdf(trp.n), 1.0, atol=1e-10)

    def test_cdf_matches_cumulative_pdf(self):
        trp = _TotalRunsProb(7, 9)
        r = 11
        support = np.arange(2, r + 1)
        assert_allclose(trp.cdf(r), trp.pdf(support).sum(), atol=1e-10)


def test_runsprob_pdf_matches_reference_values():
    # reference values from an example that was kept, unused, in the source
    # of the module; loose tolerance since these are sums of many
    # comb()-based terms and differ slightly at the 1e-6 level from the
    # scipy version originally used to compute them
    vals = [
        np.sum([_RunsProb().pdf(xi, k, 16, 10 / 16.0) for xi in range(16)])
        for k in range(3)
    ]
    expected = [0.99999332193894064, 0.99999999999999367, 1.0]
    assert_allclose(vals, expected, atol=1e-4)


class TestMedianTestKsample:
    def test_statistic_matches_scipy(self):
        rs = np.random.RandomState(0)
        x = rs.randn(60)
        groups = rs.randint(0, 3, 60)
        (stat, _), _, _ = _median_test_ksample(x, groups)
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
        (_, pval), _, _ = _median_test_ksample(x, groups)
        xli = [x[groups == g] for g in np.unique(groups)]
        _, expected_pval, _, _ = stats.median_test(*xli)
        assert_allclose(pval, expected_pval)

    def test_pvalue_matches_scipy_with_correct_ddof(self):
        # demonstrates the fix: ddof should be ngroups, not 1
        rs = np.random.RandomState(0)
        x = rs.randn(60)
        groups = rs.randint(0, 3, 60)
        ngroups = len(np.unique(groups))
        (stat, _), table, expected = _median_test_ksample(x, groups)
        corrected = stats.chisquare(table.ravel(), expected.ravel(), ddof=ngroups)
        xli = [x[groups == g] for g in np.unique(groups)]
        expected_stat, expected_pval, _, _ = stats.median_test(*xli)
        assert_allclose(corrected.statistic, expected_stat)
        assert_allclose(corrected.pvalue, expected_pval)
