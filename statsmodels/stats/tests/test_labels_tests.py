"""
Labelled inputs of the oneway, multiple comparison, runs, nonparametric,
goodness-of-fit and distance dependence functions

See docs/source/labelled_inputs.rst. Inputs that are paired by position warn
with the option future.match_labels off where matching by label would
differ, and are matched by label with the option on. The groups of the
oneway Anova functions in long format are always matched by label.
"""

import warnings

import numpy as np
from numpy.testing import assert_allclose
import pandas as pd
import pytest

from statsmodels import option_context
from statsmodels.stats import dist_dependence_measures as ddm, gof, oneway
from statsmodels.stats.multicomp import MultiComparison, pairwise_tukeyhsd
from statsmodels.stats.nonparametric import rank_compare_2ordinal
from statsmodels.stats.runs import runstest_2samp
from statsmodels.tools.sm_exceptions import LabelMatchingWarning

OPTION = "future.match_labels"
LABELS = ["s3", "s1", "s5", "s2", "s6", "s4", "s8", "s7"]
OTHER = ["u", "v", "w", "x", "y", "z", "t", "q"]
PERM = np.array([2, 0, 5, 1, 7, 4, 3, 6])
VALUES = np.array([1.2, 0.4, 2.5, 1.9, 0.7, 1.4, 3.1, 0.2])
GROUPS = np.array([0, 0, 1, 1, 1, 2, 2, 2])


def _flat(res):
    if isinstance(res, tuple):
        return np.hstack([_flat(r) for r in res])
    return np.ravel(np.asarray(res, dtype=float))


def _cases(a, b, data_reference):
    # x, y, values (a, b) paired by position, values paired by label (None:
    # raises), and whether the option off warns. With data_reference, the
    # labels of the first input are the reference; otherwise the first labels
    # that are not a default index.
    x = pd.Series(a, index=LABELS)
    y = pd.Series(b, index=LABELS)
    shuffled = (a, b) if data_reference else (a[PERM], b[PERM])
    return {
        "identical": (x, y, (a, b), (a, b), False),
        "reordered": (x, y.iloc[PERM], (a, b[PERM]), (a, b), True),
        "different": (x, y.set_axis(OTHER), (a, b), None, True),
        "default index": (x, y.reset_index(drop=True), (a, b), (a, b), False),
        "default first": (x.reset_index(drop=True), y, (a, b), (a, b), False),
        "shuffled default": (
            pd.Series(a),
            pd.Series(b[PERM], index=PERM),
            (a, b[PERM]),
            shuffled,
            True,
        ),
        "ndarray": (x, b, (a, b), (a, b), False),
        "arrays": (a, b, (a, b), (a, b), False),
    }


COUNTS = np.array([3.0, 7.0, 12.0, 6.0, 2.0, 9.0, 4.0, 5.0])
PROBS = np.array([0.1, 0.2, 0.05, 0.15, 0.2, 0.1, 0.12, 0.08])
NOBS = np.array([10.0, 20.0, 15.0, 30.0, 12.0, 25.0, 18.0, 22.0])
VARS = np.array([1.0, 2.0, 0.5, 1.5, 3.0, 0.8, 1.2, 2.2])


def _icc(x, y):
    res = oneway.icc_oneway(x, groups=y)
    return res.icc, res.statistic


def _rank_compare(x, y):
    res = rank_compare_2ordinal(x, y)
    return res.prob1, res.statistic


# name: (function of the two paired inputs, first values, second values,
# whether the first input is the reference)
SITES = {
    "effectsize_oneway": (
        lambda x, y: oneway.effectsize_oneway(x, VARS, y),
        VALUES,
        NOBS,
        False,
    ),
    "effectsize_oneway vars_": (
        lambda x, y: oneway.effectsize_oneway(x, y, NOBS, use_var="bf"),
        VALUES,
        VARS,
        False,
    ),
    "anova_generic": (
        lambda x, y: oneway.anova_generic(x, y, NOBS)[:2],
        VALUES,
        VARS,
        False,
    ),
    "icc_oneway": (
        _icc,
        VALUES,
        GROUPS,
        True,
    ),
    "simulate_power_equivalence_oneway": (
        lambda x, y: (
            oneway.simulate_power_equivalence_oneway(x, y, 0.5, k_mc=3, rng=0).pvalue
        ),
        VALUES,
        np.array([5, 6, 7, 8, 9, 10, 11, 12]),
        False,
    ),
    "MultiComparison": (
        lambda x, y: [d.mean() for d in MultiComparison(x, y).datali],
        VALUES,
        GROUPS,
        True,
    ),
    "pairwise_tukeyhsd": (
        lambda x, y: pairwise_tukeyhsd(x, y).meandiffs,
        VALUES,
        GROUPS,
        True,
    ),
    "runstest_2samp": (
        lambda x, y: runstest_2samp(x, groups=y),
        VALUES,
        np.array([0, 0, 1, 1, 0, 1, 1, 0]),
        True,
    ),
    "rank_compare_2ordinal": (
        _rank_compare,
        COUNTS,
        COUNTS[::-1] + 1,
        False,
    ),
    "chisquare": (
        gof.chisquare,
        COUNTS,
        COUNTS.sum() * PROBS,
        False,
    ),
    "powerdiscrepancy": (
        lambda x, y: gof.powerdiscrepancy(x, y, lambd="freeman_tukey"),
        COUNTS,
        PROBS,
        False,
    ),
    "chisquare_effectsize": (
        gof.chisquare_effectsize,
        COUNTS / COUNTS.sum(),
        PROBS,
        False,
    ),
    "distance_covariance_test": (
        lambda x, y: ddm.distance_covariance_test(x, y, method="asym")[:2],
        VALUES,
        VARS,
        False,
    ),
    "distance_statistics": (
        lambda x, y: ddm.distance_statistics(x, y)[:4],
        VALUES,
        VARS,
        False,
    ),
    "distance_covariance": (ddm.distance_covariance, VALUES, VARS, False),
    "distance_correlation": (ddm.distance_correlation, VALUES, VARS, False),
}
CASES = list(_cases(VALUES, VALUES, True))


@pytest.mark.parametrize("case", CASES)
@pytest.mark.parametrize("site", list(SITES))
def test_option_off(site, case):
    # paired by position as before, with a warning where matching by label
    # would change the result
    func, a, b, data_reference = SITES[site]
    x, y, by_position, _, warns = _cases(a, b, data_reference)[case]
    expected = _flat(func(*by_position))
    if warns:
        with pytest.warns(LabelMatchingWarning, match="pairs labelled") as record:
            result = func(x, y)
        assert all(r.filename == __file__ for r in record)
        assert len(record) == 1
    else:
        with warnings.catch_warnings():
            warnings.simplefilter("error", LabelMatchingWarning)
            result = func(x, y)
    assert_allclose(_flat(result), expected, rtol=1e-13)


@pytest.mark.parametrize("case", CASES)
@pytest.mark.parametrize("site", list(SITES))
def test_option_on(site, case):
    func, a, b, data_reference = SITES[site]
    x, y, _, by_label, _ = _cases(a, b, data_reference)[case]
    with option_context(OPTION, True):
        if by_label is None:
            with pytest.raises(ValueError, match="different labels"):
                func(x, y)
            return
        with warnings.catch_warnings():
            warnings.simplefilter("error", LabelMatchingWarning)
            result = func(x, y)
    assert_allclose(_flat(result), _flat(func(*by_label)), rtol=1e-13)


@pytest.mark.parametrize("site", ["effectsize_oneway", "anova_generic"])
def test_length_one_broadcasts(site):
    # a length-1 Series broadcasts as a scalar, so its label is not matched
    means = pd.Series(VALUES, index=LABELS)
    one = pd.Series([1.5], index=["pooled"])
    with warnings.catch_warnings():
        warnings.simplefilter("error", LabelMatchingWarning)
        if site == "effectsize_oneway":
            result = oneway.effectsize_oneway(means, one, NOBS, use_var="equal")
            expected = oneway.effectsize_oneway(VALUES, 1.5, NOBS, use_var="equal")
        else:
            result = oneway.anova_generic(means, one, NOBS, use_var="equal")[:2]
            expected = oneway.anova_generic(VALUES, 1.5, NOBS, use_var="equal")[:2]
    assert_allclose(_flat(result), _flat(expected), rtol=1e-13)


@pytest.mark.parametrize("match_labels", [False, True])
@pytest.mark.parametrize(
    "columns, index, expected",
    [
        (["p", "q"], LABELS[:4], (0, 1)),
        (["q", "p"], LABELS[:4], (1, 0)),
        (["p", "q"], LABELS[3::-1], None),
        (["p", "r"], LABELS[:4], "raises"),
    ],
)
def test_frames_both_axes(columns, index, expected, match_labels):
    # two DataFrames are paired by their index and by their columns
    f_obs = pd.DataFrame({"p": COUNTS[:4], "q": COUNTS[4:]}, index=LABELS[:4])
    values = np.column_stack([COUNTS[4:][::-1], COUNTS[:4] + 1])
    f_exp = pd.DataFrame(values, index=index, columns=columns)
    if expected == "raises":
        with option_context(OPTION, True):
            with pytest.raises(ValueError, match="different labels"):
                gof.chisquare(f_obs, f_exp)
        return
    if expected is None:
        # the rows are reordered
        order = list(range(4))[::-1]
        desired = values[order] if match_labels else values
        warns = True
    else:
        desired = values[:, list(expected)] if match_labels else values
        warns = expected != (0, 1)
    with option_context(OPTION, match_labels):
        if warns and not match_labels:
            with pytest.warns(LabelMatchingWarning, match="chisquare pairs"):
                result = gof.chisquare(f_obs, f_exp, ddof=-1)
        else:
            with warnings.catch_warnings():
                warnings.simplefilter("error", LabelMatchingWarning)
                result = gof.chisquare(f_obs, f_exp, ddof=-1)
    # the totals of f_obs and f_exp differ, which needs a negative ddof
    assert_allclose(
        _flat(result),
        _flat(gof.chisquare(f_obs.to_numpy(), desired, ddof=-1)),
        rtol=1e-13,
    )


@pytest.mark.parametrize("axis", [0, 1])
def test_powerdiscrepancy_frame_and_series(axis):
    # a 1-d expected is paired with the bins of a 2-d observed
    values = np.column_stack([COUNTS[:4], COUNTS[4:]])
    probs = PROBS[:4] / PROBS[:4].sum()
    if axis == 1:
        values = values.T
    observed = pd.DataFrame(values)
    if axis == 0:
        observed.index = LABELS[:4]
    else:
        observed.columns = LABELS[:4]
    expected = pd.Series(probs, index=LABELS[:4]).iloc[[2, 0, 3, 1]]
    with pytest.warns(LabelMatchingWarning, match="powerdiscrepancy pairs"):
        result = gof.powerdiscrepancy(observed, expected, axis=axis)
    desired = gof.powerdiscrepancy(values, probs[[2, 0, 3, 1]], axis=axis)
    assert_allclose(_flat(result), _flat(desired), rtol=1e-13)
    with option_context(OPTION, True):
        result = gof.powerdiscrepancy(observed, expected, axis=axis)
    desired = gof.powerdiscrepancy(values, probs, axis=axis)
    assert_allclose(_flat(result), _flat(desired), rtol=1e-13)


# The groups of data in long format are always matched by label. pandas
# aligned the boolean Series that selects each group with the data, which
# gave the same result for labels in another order and raised an
# IndexingError for other labels and for a default index next to labels.
LONG_DATA = np.array([1.2, 0.4, 2.5, 1.9, 0.7, 1.4, 3.1, 0.2, 2.2, 1.0])
LONG_GROUPS = np.array([0, 1, 1, 0, 2, 2, 0, 1, 2, 2])
LONG_LABELS = [f"r{i}" for i in (3, 1, 7, 0, 9, 2, 5, 8, 4, 6)]
LONG_PERM = np.array([4, 0, 9, 2, 7, 1, 5, 8, 3, 6])


def _long_cases():
    # data, groups, groups paired with the data by label (None: raises)
    data = pd.Series(LONG_DATA, index=LONG_LABELS)
    groups = pd.Series(LONG_GROUPS, index=LONG_LABELS)
    return {
        "identical": (data, groups, LONG_GROUPS),
        "reordered": (data, groups.iloc[LONG_PERM], LONG_GROUPS),
        "different": (data, groups.set_axis(list("abcdefghij")), None),
        "default index": (data, groups.reset_index(drop=True), LONG_GROUPS),
        "default data": (data.reset_index(drop=True), groups, LONG_GROUPS),
        "shuffled default": (
            pd.Series(LONG_DATA),
            pd.Series(LONG_GROUPS[LONG_PERM], index=LONG_PERM),
            LONG_GROUPS,
        ),
        "frame": (data.to_frame(), groups.iloc[LONG_PERM], LONG_GROUPS),
        "ndarray groups": (data, LONG_GROUPS, LONG_GROUPS),
        "ndarray data": (LONG_DATA, groups, LONG_GROUPS),
    }


LONG_CASES = _long_cases()
LONG_SITES = {
    "anova_oneway": lambda d, g: oneway.anova_oneway(d, groups=g)[:2],
    "equivalence_oneway": lambda d, g: oneway.equivalence_oneway(d, 0.5, groups=g)[:2],
    "test_scale_oneway": lambda d, g: oneway.test_scale_oneway(d, groups=g)[:2],
    "equivalence_scale_oneway": lambda d, g: oneway.equivalence_scale_oneway(
        d, 0.5, groups=g
    )[:2],
}


@pytest.mark.parametrize("match_labels", [False, True])
@pytest.mark.parametrize("case", list(LONG_CASES))
@pytest.mark.parametrize("site", list(LONG_SITES))
def test_oneway_groups(site, case, match_labels):
    func = LONG_SITES[site]
    data, groups, matched = LONG_CASES[case]
    with option_context(OPTION, match_labels):
        with warnings.catch_warnings():
            warnings.simplefilter("error", LabelMatchingWarning)
            if matched is None:
                msg = f"{site}: groups.index and data.index have different labels"
                with pytest.raises(ValueError, match=msg):
                    func(data, groups)
                return
            result = func(data, groups)
    assert_allclose(_flat(result), _flat(func(LONG_DATA, matched)), rtol=1e-13)
    # the samples of the groups, computed separately
    if site == "anova_oneway":
        samples = [LONG_DATA[matched == g] for g in range(3)]
        assert_allclose(
            _flat(result), _flat(oneway.anova_oneway(samples)[:2]), rtol=1e-13
        )


@pytest.mark.parametrize("kind", ["ndarray", "Series", "labels"])
@pytest.mark.parametrize("site", list(LONG_SITES))
def test_oneway_groups_length(site, kind):
    # groups of another length raised an IndexError from the selection of the
    # data of each group, or a ValueError about different labels
    groups = LONG_GROUPS[:-1]
    data = pd.Series(LONG_DATA, index=LONG_LABELS) if kind == "labels" else LONG_DATA
    if kind != "ndarray":
        groups = pd.Series(groups, index=LONG_LABELS[:-1] if kind == "labels" else None)
    with pytest.raises(ValueError, match="data has 10 elements and groups has 9"):
        LONG_SITES[site](data, groups)
