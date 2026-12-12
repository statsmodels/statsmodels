"""
Tests corresponding to sandbox.stats.multicomp
"""
from statsmodels.compat.scipy import SP_LT_2, SP_LT_116

import inspect
import warnings

import numpy as np
from numpy.testing import assert_allclose, assert_almost_equal, assert_equal
import pandas as pd
import pytest
from scipy import stats

from statsmodels.sandbox.stats import multicomp as mc
from statsmodels.sandbox.stats.multicomp import (
    MultiComparison,
    get_tukeyQcrit,
    tiecorrect,
    tukey_pvalues,
    tukeyhsd,
)
from statsmodels.stats.multicomp import pairwise_tukeyhsd
from statsmodels.stats.multitest import fdrcorrection
from statsmodels.tools.sm_exceptions import ValueWarning


@pytest.mark.skipif(not SP_LT_116, reason="mvndst removed in SciPy 1.16")
def test_tukey_pvalues():
    # TODO: testcase with 3 is not good because all pairs
    #  has also 3*(3-1)/2=3 elements
    with pytest.warns(FutureWarning, match="tukey_pvalues"):
        res = tukey_pvalues(3.649, 3, 16)
    assert_almost_equal(0.05, res[0], 3)
    assert_almost_equal(0.05 * np.ones(3), res[1], 3)


def test_get_tukeyqcrit_matches_published_table():
    # reference values from the standard Tukey HSD critical value table
    # (k=8 treatments, df=8 error degrees of freedom)
    with pytest.warns(FutureWarning, match="get_tukeyQcrit"):
        assert_almost_equal(get_tukeyQcrit(8, 8, alpha=0.05), 5.60, decimal=2)
    with pytest.warns(FutureWarning, match="get_tukeyQcrit"):
        assert_almost_equal(get_tukeyQcrit(8, 8, alpha=0.01), 7.47, decimal=2)


def test_get_tukeyqcrit_invalid_alpha_raises():
    with pytest.warns(FutureWarning, match="get_tukeyQcrit"):
        with pytest.raises(ValueError, match="only implemented"):
            get_tukeyQcrit(8, 8, alpha=0.1)


def test_tiecorrect_matches_scipy():
    xranks = stats.rankdata([7.68, 7.69, 7.70, 7.70, 7.72, 7.73, 7.73, 7.76])
    if SP_LT_2:
        expected_result = stats.tiecorrect(xranks)
    else:
        # Saved from SciPy's stats.tiecorrect before deprecation
        expected_result = 0.9761904761904762
    with pytest.warns(FutureWarning, match="tiecorrect"):
        assert_almost_equal(tiecorrect(xranks), expected_result, decimal=8)


# Calls of the deprecated names, each warns once at the line of the call
X2 = np.column_stack([[2.5, 1.0, 7.0, 4.0, 3.5, 9.0], [0, 0, 0, 1, 1, 1]])
DEPRECATED_CALLS = {
    "qcrit": lambda: mc.qcrit,
    "ccols": lambda: mc.ccols,
    "crows": lambda: mc.crows,
    "cv005": lambda: mc.cv005,
    "cv001": lambda: mc.cv001,
    "get_tukeyQcrit": lambda: mc.get_tukeyQcrit(3, 20),
    "Tukeythreegene": lambda: mc.Tukeythreegene([1.0, 2, 3], [2.0, 3, 4], [5.0, 6, 8]),
    "catstack": lambda: mc.catstack([[1.0, 2], [3.0]]),
    "maxzero": lambda: mc.maxzero([-1.0, 1, -1, 1]),
    "maxzerodown": lambda: mc.maxzerodown([1.0, -1, 1, -1]),
    "rejectionline": lambda: mc.rejectionline(5),
    "fdrcorrection_bak": lambda: mc.fdrcorrection_bak([0.01, 0.2, 0.03]),
    "mcfdr": lambda: mc.mcfdr(nrepl=1, nobs=5, ntests=3, ntrue=2),
    "randmvn": lambda: mc.randmvn(0.5, size=(3, 2)),
    "tiecorrect": lambda: mc.tiecorrect([1.0, 2.5, 2.5, 4]),
    "GroupsStats": lambda: mc.GroupsStats(X2),
    "MultiComparison.getranks": lambda: mc.MultiComparison(*X2.T).getranks(),
    "MultiComparison.kruskal": lambda: mc.MultiComparison(*X2.T).kruskal(),
    "rankdata": lambda: mc.rankdata(X2),
    "compare_ordered": lambda: mc.compare_ordered([1.0, 2, 3], 0.05),
    "varcorrection_unbalanced": lambda: mc.varcorrection_unbalanced([5, 8]),
    "varcorrection_unequal": lambda: mc.varcorrection_unequal([1, 2], [5, 8], [4, 7]),
    "simultaneous_ci": lambda: mc.simultaneous_ci(3.5, 1.0, np.array([5, 6, 7])),
    "distance_st_range": lambda: mc.distance_st_range([1.0, 2, 3], 5, 1.0),
    "contrast_allpairs": lambda: mc.contrast_allpairs(3),
    "contrast_all_one": lambda: mc.contrast_all_one(3),
    "contrast_diff_mean": lambda: mc.contrast_diff_mean(3),
    "tukey_pvalues": lambda: mc.tukey_pvalues(3.649, 3, None),
    "multicontrast_pvalues": lambda: mc.multicontrast_pvalues([1.0, 2.0], np.eye(2)),
    "StepDown": lambda: mc.StepDown([1.0, 2, 3], 5, 1.0, df=12).run(0.05),
    "homogeneous_subsets": lambda: mc.homogeneous_subsets([0.0, 2, 2.5, 3], 2),
    "set_partition": lambda: mc.set_partition([(0, 1), (1, 2, 3)]),
    "set_remove_subs": lambda: mc.set_remove_subs([(0, 1), (0,)]),
}
# without df, the multivariate t p-values raise before the integration
RAISES = {"tukey_pvalues": ValueError, "multicontrast_pvalues": ValueError}
UNUSED = {
    "mcfdr",
    "compare_ordered",
    "distance_st_range",
    "contrast_allpairs",
    "contrast_all_one",
    "contrast_diff_mean",
    "tukey_pvalues",
    "multicontrast_pvalues",
    "StepDown",
    "homogeneous_subsets",
    "set_partition",
    "set_remove_subs",
}


def _call_deprecated(name):
    # mcfdr and randmvn draw from the global numpy random state
    state = np.random.get_state()
    try:
        if name in RAISES:
            with pytest.raises(RAISES[name]):
                DEPRECATED_CALLS[name]()
        else:
            DEPRECATED_CALLS[name]()
    finally:
        np.random.set_state(state)


@pytest.mark.parametrize("name", sorted(DEPRECATED_CALLS))
def test_deprecated(name):
    module = "statsmodels.sandbox.stats.multicomp"
    if name.startswith("MultiComparison."):
        module = "statsmodels.stats.multicomp"
    if name in UNUSED:
        match = rf"^{module}\.{name} is not used by statsmodels and is deprecated"
    else:
        match = rf"^{module}\.{name} is deprecated and will be removed after "
        match += r"statsmodels 0\.18 is released\. Use .+ instead\.$"
    with pytest.warns(FutureWarning, match=match) as record:
        _call_deprecated(name)
    assert len(record) == 1
    assert record[0].filename == __file__


@pytest.mark.parametrize("name", ["qcrit", "ccols", "crows", "cv005", "cv001"])
def test_deprecated_table(name):
    with pytest.warns(FutureWarning, match=name):
        value = getattr(mc, name)
    assert value is mc._DEPRECATED_TABLE[name]


@pytest.mark.parametrize("name", ["res", "c", "Tukeythreegene2", "not_a_name"])
def test_removed(name):
    with pytest.raises(AttributeError, match=name):
        getattr(mc, name)


def test_groupsstats_private_no_warning():
    # the promoted code uses the private copy, the results are the same
    with pytest.warns(FutureWarning, match="GroupsStats"):
        gs = mc.GroupsStats(X2, useranks=True)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        gs2 = mc._GroupsStats(X2, useranks=True)
    assert_allclose(gs.xx, stats.rankdata(X2[:, 0]), rtol=1e-15)
    assert_allclose(gs2.xx, gs.xx, rtol=1e-15)
    # mean ranks of the groups, ranks 2, 1, 5 and 4, 3, 6
    assert_allclose(gs2.groupmean, [8 / 3, 13 / 3], rtol=1e-15)


@pytest.mark.filterwarnings(
    "ignore:statsmodels.sandbox.stats.multicomp.*deprecated:FutureWarning"
)
def test_deprecated_values():
    # the deprecated names return what the private functions return
    assert_equal(mc.contrast_allpairs(3), [[1, -1, 0], [1, 0, -1], [0, 1, -1]])
    pvals = np.array([0.01, 0.2, 0.03, 0.04])
    assert_equal(mc.fdrcorrection_bak(pvals), fdrcorrection(pvals)[0])
    means = np.array([1.0, 2, 4])
    st_range = mc.distance_st_range(means, 5, 1.0)[0]
    assert_allclose(st_range, np.abs(means - means[:, None]) / np.sqrt(0.2), rtol=1e-13)
    nobs = np.array([5, 6, 7])
    assert_allclose(
        mc.simultaneous_ci(3.5, 1.0, nobs),
        mc._simultaneous_ci(3.5, 1.0, nobs),
        rtol=1e-15,
    )
    state = np.random.get_state()
    try:
        assert mc.randmvn(0.5, size=(3, 2)).shape == (3, 2)
    finally:
        np.random.set_state(state)


def test_tukeyhsd_alpha_range():
    # an out-of-range alpha used to flow into the reject decision silently
    rs = np.random.RandomState(12345)
    endog = rs.standard_normal(30)
    groups = np.repeat(list("abc"), 10)
    for alpha in (-0.5, 0, 1, 1.5):
        with pytest.raises(ValueError, match="alpha must be in the range"):
            MultiComparison(endog, groups).tukeyhsd(alpha=alpha)
        with pytest.raises(ValueError, match="alpha must be in the range"):
            pairwise_tukeyhsd(endog, groups, alpha=alpha)
    # alphas inside the range are accepted, a smaller alpha gives wider
    # confidence intervals
    widths = []
    for alpha in (0.01, np.float32(0.1), 0.5):
        res = MultiComparison(endog, groups).tukeyhsd(alpha=alpha)
        assert res.reject.shape == (3,)
        widths.append(np.diff(res.confint, axis=1))
    assert np.all(widths[0] > widths[1])
    assert np.all(widths[1] > widths[2])


# Four groups with unequal sizes and unequal variances
Y4 = np.array(
    [
        10.3, 10.1, 9.5, 10.1, 9.8, 10.6, 10.2, 10.9,
        12.4, 10.0, 10.2, 9.9, 10.6, 12.3, 8.4, 9.6, 10.1, 12.7, 12.5, 10.6,
        12.2, 11.7, 12.9, 13.3, 11.9, 12.4, 11.9, 12.0, 11.8, 11.3, 12.2, 11.8,
        11.4, 12.4, 11.5,
        9.0, 9.3, 8.7, 13.9, 12.1, 11.6, 10.0, 10.5, 11.4, 6.5,
    ]
)  # fmt: skip
NOBS4 = np.array([8, 12, 15, 10])
G4 = np.repeat(["A", "B", "C", "D"], NOBS4)
PAIRS4 = [("A", "B"), ("A", "C"), ("A", "D"), ("B", "C"), ("B", "D"), ("C", "D")]

# R 4.6.2, y and g as Y4 and G4, g a factor
# m <- tapply(y, g, mean); v <- tapply(y, g, var); n <- tapply(y, g, length)
# mse <- sum((n - 1) * v) / sum(n - 1)
MEANS4_R = np.array([10.1875, 10.775, 12.0466666666667, 10.3])
VAR4_R = np.array(
    [0.189821428571429, 1.89840909090909, 0.296952380952381, 4.32444444444444]
)
MSE4_R = 1.59240447154472

# R 4.6.2, TukeyHSD(aov(y ~ g), conf.level = 1 - alpha)$g: diff, lwr, upr,
# p adj
TUKEY4_R = {
    0.05: [
        (0.587499999999999, -0.954750651739265, 2.12975065173926, 0.738762140827866),
        (1.85916666666667, 0.379891808174516, 3.33844152515881, 0.00871828815111619),
        (0.112499999999997, -1.49025389209117, 1.71525389209117, 0.997606328903242),
        (1.27166666666667, -0.0369764062943805, 2.58030973962771, 0.0595370062994772),
        (-0.475000000000001, -1.92175935250316, 0.971759352503158, 0.815616732747715),
        (-1.74666666666667, -3.12609758491961, -0.367235748413729, 0.00813871358769569),
    ],
    0.01: [
        (0.587499999999999, -1.32167835454301, 2.49667835454301, 0.738762140827866),
        (1.85916666666667, 0.0279471193979277, 3.6903862139354, 0.00871828815111619),
        (0.112499999999997, -1.87157634646755, 2.09657634646754, 0.997606328903242),
        (1.27166666666667, -0.34832488652366, 2.89165821985699, 0.0595370062994772),
        (-0.475000000000001, -2.26596804849246, 1.31596804849246, 0.815616732747715),
        (-1.74666666666667, -3.45428769943842, -0.0390456338949197, 0.00813871358769569),
    ],
}

# R 4.6.2, Games-Howell from its definition, m, v, n as above, k = 4
# for (i in 1:3) for (j in (i + 1):4) {
#   d <- m[j] - m[i]; se <- sqrt(v[i] / n[i] + v[j] / n[j])
#   df <- se^4 / ((v[i] / n[i])^2 / (n[i] - 1) + (v[j] / n[j])^2 / (n[j] - 1))
#   p <- ptukey(abs(d) / se * sqrt(2), k, df, lower.tail = FALSE)
#   crit <- qtukey(1 - alpha, k, df) / sqrt(2)
#   c(d, d - crit * se, d + crit * se, p, df)
# }
# The p-values agree with PMCMRplus 1.9.12, gamesHowellTest(y, g), to 3e-9.
GAMES_HOWELL4_R = {
    0.05: [
        (0.5875, -0.651676122635887, 1.82667612263589, 0.532508677230724, 14.0504294857807),
        (1.85916666666667, 1.2677915579072, 2.45054177542613, 3.65046815220538e-07, 17.4721714535671),
        (0.112500000000001, -1.95470081770549, 2.17970081770549, 0.99824276368791, 9.97611740086216),
        (1.27166666666667, 0.0426316023785533, 2.50070173095478, 0.0415624195837292, 13.7560237841422),
        (-0.475, -2.68774661586136, 1.73774661586136, 0.924726952702968, 15.1324306163426),
        (-1.74666666666667, -3.81052223085307, 0.317188897519741, 0.10442057781758, 9.82963844516328),
    ],
    0.01: [
        (0.5875, -1.01633742658998, 2.19133742658998, 0.532508677230724, 14.0504294857807),
        (1.85916666666667, 1.10421827660957, 2.61411505672376, 3.65046815220538e-07, 17.4721714535671),
        (0.112500000000001, -2.64437823487626, 2.86937823487626, 0.99824276368791, 9.97611740086216),
        (1.27166666666667, -0.32147690465271, 2.86481023798604, 0.0415624195837292, 13.7560237841422),
        (-0.475, -3.32442925995778, 2.37442925995779, 0.924726952702968, 15.1324306163426),
        (-1.74666666666667, -4.5034472243492, 1.01011389101586, 0.10442057781758, 9.82963844516328),
    ],
}  # fmt: skip


def _assert_confint_r(confint, expected):
    # the centers of the intervals are the mean differences; the half
    # widths use R's qtukey, which is accurate to about 1e-7
    expected = np.asarray(expected)
    assert_allclose(confint.mean(1), expected[:, 0], rtol=1e-12)
    halfwidths = (expected[:, 2] - expected[:, 1]) / 2
    assert_allclose(np.diff(confint, axis=1)[:, 0] / 2, halfwidths, rtol=1e-7)


@pytest.mark.parametrize("alpha", [0.05, 0.01])
def test_tukeyhsd_r(alpha):
    # Tukey-Kramer for unequal group sizes
    res = MultiComparison(Y4, G4).tukeyhsd(alpha=alpha)
    expected = np.array(TUKEY4_R[alpha])
    assert_allclose(res.meandiffs, expected[:, 0], rtol=1e-12)
    _assert_confint_r(res.confint, expected)
    assert_allclose(res.pvalues, expected[:, 3], rtol=1e-6)
    assert_equal(res.reject, expected[:, 3] < alpha)
    assert_equal(res.reject2, res.reject)
    assert_allclose(res.variance, MSE4_R, rtol=1e-12)
    assert_equal(res.df_total, 41)
    assert_equal(res.df_total_hsd, 41)
    i, j = np.triu_indices(4, 1)
    se = np.sqrt(MSE4_R * (1 / NOBS4[i] + 1 / NOBS4[j]))
    # std_pairs is on the scale of the studentized range
    assert_allclose(res.std_pairs, se / np.sqrt(2), rtol=1e-12)
    q_crit = stats.studentized_range.ppf(1 - alpha, 4, 41)
    assert_allclose(res.q_crit, q_crit, rtol=1e-12)
    assert_equal(res.alpha, alpha)
    assert_equal(res.group_c, [p[0] for p in PAIRS4])
    assert_equal(res.group_t, [p[1] for p in PAIRS4])

    frame = res.summary_frame()
    assert_equal(frame["group_c"].to_list(), [p[0] for p in PAIRS4])
    assert_equal(frame["group_t"].to_list(), [p[1] for p in PAIRS4])
    assert_allclose(frame["meandiff"], expected[:, 0], rtol=1e-12)
    assert_allclose(frame["p-adj"], expected[:, 3], rtol=1e-6)
    _assert_confint_r(frame[["lower", "upper"]].to_numpy(), expected)
    assert_equal(frame["reject"].to_numpy(), expected[:, 3] < alpha)


def test_tukeyhsd_scipy():
    samples = [Y4[G4 == g] for g in "ABCD"]
    res = MultiComparison(Y4, G4).tukeyhsd()
    ref = stats.tukey_hsd(*samples)
    ci = ref.confidence_interval(0.95)
    i, j = np.triu_indices(4, 1)
    # scipy's statistic[j, i] is the mean of group j minus the mean of group i
    assert_allclose(res.meandiffs, ref.statistic[j, i], rtol=1e-12)
    assert_allclose(res.pvalues, ref.pvalue[i, j], rtol=1e-10)
    assert_allclose(res.confint[:, 0], ci.low[j, i], rtol=1e-10)
    assert_allclose(res.confint[:, 1], ci.high[j, i], rtol=1e-10)


@pytest.mark.parametrize("alpha", [0.05, 0.01])
def test_games_howell_r(alpha):
    res = MultiComparison(Y4, G4).tukeyhsd(alpha=alpha, use_var="unequal")
    expected = np.array(GAMES_HOWELL4_R[alpha])
    assert_allclose(res.meandiffs, expected[:, 0], rtol=1e-12)
    _assert_confint_r(res.confint, expected)
    # R's ptukey has an absolute error of about 1e-11 in the far tail
    assert_allclose(res.pvalues, expected[:, 3], rtol=1e-6, atol=1e-10)
    assert_equal(res.reject, expected[:, 3] < alpha)
    assert_allclose(res.df_total, expected[:, 4], rtol=1e-12)
    assert_allclose(res.variance, VAR4_R, rtol=1e-12)
    i, j = np.triu_indices(4, 1)
    se = np.sqrt(VAR4_R[i] / NOBS4[i] + VAR4_R[j] / NOBS4[j])
    assert_allclose(res.std_pairs, se / np.sqrt(2), rtol=1e-12)
    # the critical value of each pair uses the degrees of freedom of the pair
    q_crit = (expected[:, 2] - expected[:, 0]) / (se / np.sqrt(2))
    assert_allclose(res.q_crit, q_crit, rtol=1e-7)


@pytest.mark.skipif(
    "equal_var" not in inspect.signature(stats.tukey_hsd).parameters,
    reason="Games-Howell in scipy.stats.tukey_hsd is newer than the minimum SciPy",
)
def test_games_howell_scipy():
    samples = [Y4[G4 == g] for g in "ABCD"]
    res = MultiComparison(Y4, G4).tukeyhsd(use_var="unequal")
    ref = stats.tukey_hsd(*samples, equal_var=False)
    ci = ref.confidence_interval(0.95)
    i, j = np.triu_indices(4, 1)
    assert_allclose(res.pvalues, ref.pvalue[i, j], rtol=1e-8)
    assert_allclose(res.confint[:, 0], ci.low[j, i], rtol=1e-8)
    assert_allclose(res.confint[:, 1], ci.high[j, i], rtol=1e-8)


@pytest.mark.parametrize("form", ["list", "series", "categorical", "integer"])
def test_multicomparison_input_forms(form):
    index = pd.date_range("2000-01-01", periods=Y4.shape[0], freq="D")
    labels = ["A", "B", "C", "D"]
    if form == "list":
        data, groups = Y4.tolist(), G4.tolist()
    elif form == "series":
        data, groups = pd.Series(Y4, index=index), pd.Series(G4, index=index)
    elif form == "categorical":
        # the groups are sorted by their labels, not by the categories
        data = Y4
        groups = pd.Categorical(G4, categories=["D", "C", "B", "A"])
    else:
        labels = [1, 2, 3, 4]
        data, groups = Y4, np.repeat(labels, NOBS4)
    mc = MultiComparison(data, groups)
    assert_equal(mc.groupsunique, labels)
    assert_equal(mc.nobs, 45)
    assert_equal(mc.ngroups, 4)
    for k in range(4):
        assert_allclose(mc.datali[k], Y4[G4 == "ABCD"[k]], rtol=1e-15)
    res = mc.tukeyhsd()
    expected = np.array(TUKEY4_R[0.05])
    assert_allclose(res.meandiffs, expected[:, 0], rtol=1e-12)
    _assert_confint_r(res.confint, expected)
    assert_allclose(res.pvalues, expected[:, 3], rtol=1e-6)


def test_group_order():
    order = ["C", "A", "D", "B"]
    mc = MultiComparison(Y4, G4, group_order=order)
    assert_equal(mc.groupsunique, order)
    res = mc.tukeyhsd()
    expected = np.array(TUKEY4_R[0.05])
    means = dict(zip("ABCD", MEANS4_R, strict=True))
    for k, (c, t) in enumerate(zip(res.group_c, res.group_t, strict=True)):
        # the pairs follow group_order
        i, j = np.triu_indices(4, 1)
        assert_equal((c, t), (order[i[k]], order[j[k]]))
        row = expected[PAIRS4.index(tuple(sorted((c, t))))]
        assert_allclose(res.meandiffs[k], means[t] - means[c], rtol=1e-12)
        assert_allclose(res.pvalues[k], row[3], rtol=1e-6)
        # the half width of the interval does not depend on the order
        assert_allclose(np.diff(res.confint[k]), row[2] - row[1], rtol=1e-7)


def test_group_order_errors():
    with pytest.raises(ValueError, match="group_order value 'E' not found"):
        MultiComparison(Y4, G4, group_order=["A", "E", "B"])
    # observations of groups not in group_order are dropped
    with pytest.warns(ValueWarning, match="dropping observations"):
        mc = MultiComparison(Y4, G4, group_order=["D", "B", "C"])
    assert_equal(mc.nobs, 37)
    samples = [Y4[G4 == g] for g in "DBC"]
    ref = stats.tukey_hsd(*samples)
    res = mc.tukeyhsd()
    i, j = np.triu_indices(3, 1)
    assert_allclose(res.pvalues, ref.pvalue[i, j], rtol=1e-10)
    assert_allclose(res.meandiffs, ref.statistic[j, i], rtol=1e-12)


# R 4.6.2, four groups of six observations, mean square error 1.3
# m <- c(10.2, 11.0, 12.1, 10.5); se <- sqrt(1.3 / 6); df <- 4 * (6 - 1)
# for (i in 1:3) for (j in (i + 1):4) {
#   d <- m[j] - m[i]; crit <- qtukey(0.95, 4, df)
#   c(d, d - crit * se, d + crit * se,
#     ptukey(abs(d) / se, 4, df, lower.tail = FALSE))
# }
BALANCED_R = np.array(
    [
        (0.800000000000001, -1.04248533531248, 2.64248533531248, 0.624671154999092),
        (1.9, 0.0575146646875229, 3.74248533531248, 0.0417699455288324),
        (0.300000000000001, -1.54248533531248, 2.14248533531248, 0.967726102527492),
        (1.1, -0.742485335312478, 2.94248533531248, 0.36416889887408),
        (-0.5, -2.34248533531248, 1.34248533531248, 0.871513985977548),
        (-1.6, -3.44248533531248, 0.242485335312478, 0.103288767315453),
    ]
)
# qtukey(0.95, 4, 20)
QCRIT_BALANCED_R = 3.95829346145039


@pytest.mark.parametrize("nobs", [6, np.array([6, 6, 6, 6])])
def test_tukeyhsd_function_balanced(nobs):
    means = [10.2, 11.0, 12.1, 10.5]
    res = tukeyhsd(means, nobs, 1.3)
    pairs, reject, meandiffs, std_pairs, confint, q_crit, df_total, reject2, pvalues = res
    assert_equal(pairs[0], [0, 0, 0, 1, 1, 2])
    assert_equal(pairs[1], [1, 2, 3, 2, 3, 3])
    assert_allclose(meandiffs, BALANCED_R[:, 0], rtol=1e-12)
    _assert_confint_r(confint, BALANCED_R)
    assert_allclose(pvalues, BALANCED_R[:, 3], rtol=1e-6)
    assert_allclose(q_crit, QCRIT_BALANCED_R, rtol=1e-7)
    assert_allclose(std_pairs, np.sqrt(1.3 / 6), rtol=1e-12)
    assert_equal(df_total, 20)
    assert_equal(reject, BALANCED_R[:, 3] < 0.05)
    assert_equal(reject2, reject)

    # a given critical value is used for the decisions and the intervals
    res = tukeyhsd(means, nobs, 1.3, q_crit=3.0)
    halfwidth = 3.0 * np.sqrt(1.3 / 6)
    assert_allclose(res[4][:, 0], BALANCED_R[:, 0] - halfwidth, rtol=1e-12)
    assert_allclose(res[4][:, 1], BALANCED_R[:, 0] + halfwidth, rtol=1e-12)
    assert_equal(res[1], np.abs(BALANCED_R[:, 0]) > halfwidth)
    assert_allclose(res[8], BALANCED_R[:, 3], rtol=1e-6)


@pytest.mark.parametrize("alpha", [0.05, 0.01])
def test_tukeyhsd_function_summary_statistics(alpha):
    # unequal group sizes and the pooled variance: Tukey-Kramer
    res = tukeyhsd(MEANS4_R, NOBS4, MSE4_R, alpha=alpha)
    expected = np.array(TUKEY4_R[alpha])
    assert_allclose(res[2], expected[:, 0], rtol=1e-12)
    _assert_confint_r(res[4], expected)
    assert_allclose(res[8], expected[:, 3], rtol=1e-6)
    assert_equal(res[1], expected[:, 3] < alpha)
    assert_equal(res[6], 41)
    # the degrees of freedom of each group can be given
    res_df = tukeyhsd(MEANS4_R, NOBS4, MSE4_R, df=NOBS4 - 1, alpha=alpha)
    assert_allclose(res_df[4], res[4], rtol=1e-13)

    # group variances: Games-Howell
    res = tukeyhsd(MEANS4_R, NOBS4, VAR4_R, alpha=alpha)
    expected = np.array(GAMES_HOWELL4_R[alpha])
    assert_allclose(res[2], expected[:, 0], rtol=1e-12)
    _assert_confint_r(res[4], expected)
    # R's ptukey has an absolute error of about 1e-11 in the far tail
    assert_allclose(res[8], expected[:, 3], rtol=1e-6, atol=1e-10)
    assert_allclose(res[6], expected[:, 4], rtol=1e-12)
    assert_equal(res[1], expected[:, 3] < alpha)


def _bonferroni(pvals):
    return np.minimum(pvals * len(pvals), 1)


def _sidak(pvals):
    with np.errstate(divide="ignore"):  # a p-value of 1
        return -np.expm1(len(pvals) * np.log1p(-pvals))


def _holm(pvals):
    n = len(pvals)
    order = np.argsort(pvals)
    adj = np.maximum.accumulate(pvals[order] * np.arange(n, 0, -1))
    out = np.empty(n)
    out[order] = np.minimum(adj, 1)
    return out


def _fdr_bh(pvals):
    n = len(pvals)
    order = np.argsort(pvals)
    adj = pvals[order] * n / np.arange(1, n + 1)
    adj = np.minimum.accumulate(adj[::-1])[::-1]
    out = np.empty(n)
    out[order] = np.minimum(adj, 1)
    return out


def welch_ttest(x1, x2):
    return stats.ttest_ind(x1, x2, equal_var=False)


@pytest.mark.parametrize(
    "method, correction",
    [("bonf", _bonferroni), ("holm", _holm), ("sidak", _sidak), ("fdr_bh", _fdr_bh)],
)
@pytest.mark.parametrize(
    "testfunc", [stats.ttest_ind, welch_ttest, stats.mannwhitneyu]
)
def test_allpairtest(testfunc, method, correction):
    alpha = 0.1
    mc = MultiComparison(Y4, G4)
    table, results, resarr = mc.allpairtest(testfunc, alpha=alpha, method=method)
    res, reject, pvals_corrected, alpha_sidak, alpha_bonf = results
    expected = np.array(
        [tuple(testfunc(Y4[G4 == a], Y4[G4 == b])) for a, b in PAIRS4]
    )
    assert_allclose(res, expected, rtol=1e-13)
    pvals_expected = correction(expected[:, 1])
    assert_allclose(pvals_corrected, pvals_expected, rtol=1e-12)
    if method == "sidak":
        assert_equal(reject, expected[:, 1] <= alpha_sidak)
    else:
        assert_equal(reject, pvals_expected <= alpha)
    assert_allclose(alpha_sidak, 1 - (1 - alpha) ** (1 / 6), rtol=1e-12)
    assert_allclose(alpha_bonf, alpha / 6, rtol=1e-12)

    assert_equal(resarr.dtype.names, table.data[0])
    assert_equal(resarr["group1"], [p[0] for p in PAIRS4])
    assert_equal(resarr["group2"], [p[1] for p in PAIRS4])
    # the array and the table are rounded to four decimals
    assert_allclose(resarr["stat"], expected[:, 0], atol=5e-5)
    assert_allclose(resarr["pval"], expected[:, 1], atol=5e-5)
    assert_allclose(resarr["pval_corr"], pvals_expected, atol=5e-5)
    assert_equal(resarr["reject"], reject)
    for row, rec in zip(table.data[1:], resarr, strict=True):
        assert_equal(tuple(row), tuple(rec))
    assert testfunc.__name__ in table.title


def test_tukeyhsd_summary():
    res = MultiComparison(Y4, G4).tukeyhsd()
    table = res.summary()
    assert str(res) == str(table)
    expected = np.array(TUKEY4_R[0.05])
    rows = table.data[1:]
    assert_equal([r[0] for r in rows], [p[0] for p in PAIRS4])
    assert_equal([r[1] for r in rows], [p[1] for p in PAIRS4])
    values = np.array([r[2:6] for r in rows], dtype=float)
    # meandiff, p-adj, lower and upper rounded to four decimals
    assert_allclose(values[:, 0], expected[:, 0], atol=5e-5)
    assert_allclose(values[:, 1], expected[:, 3], atol=5e-5)
    assert_allclose(values[:, 2:], expected[:, 1:3], atol=5e-5)
    assert_equal([bool(r[6]) for r in rows], expected[:, 3] < 0.05)


# Three groups of six observations
Y3 = np.array(
    [
        9.5, 11.5, 8.8, 10.9, 10.5, 10.9,
        13.4, 13.0, 10.4, 9.8, 12.3, 10.5,
        13.0, 13.8, 11.4, 10.9, 13.3, 13.0,
    ]
)  # fmt: skip
G3 = np.repeat(["A", "B", "C"], 6)
# R 4.6.2, TukeyHSD(aov(y ~ g))$g[, "p adj"] for B-A, C-A, C-B:
# 0.239813968346003, 0.019419068293365, 0.369676764028357
MEANS3_R = np.array([10.35, 11.5666666666667, 12.5666666666667])
VAR3_R = np.array([1.015, 2.31466666666667, 1.31466666666667])
MSE3_R = 1.54811111111111
# qtukey(0.95, 3, 15)
QCRIT3_R = 3.67337762497445


def _errorbars(ax):
    # positions, x values, half widths and color of the error bars of a plot
    out = []
    for container in ax.containers:
        line, _, (bars,) = container.lines
        segments = np.array(bars.get_segments())
        halfwidths = (segments[:, 1, 0] - segments[:, 0, 0]) / 2
        pos = np.asarray(line.get_ydata(), dtype=float)
        xvalues = np.asarray(line.get_xdata(), dtype=float)
        out.append((pos, xvalues, halfwidths, line.get_color()))
    return out


@pytest.mark.matplotlib
def test_plot_simultaneous(close_figures):
    import matplotlib.pyplot as plt

    res = MultiComparison(Y3, G3).tukeyhsd()
    fig, ax = plt.subplots(figsize=(4.0, 3.0))
    out = res.plot_simultaneous(ax=ax, figsize=None, xlabel="mean", ylabel="group")
    assert out is fig
    # the size of the figure is not changed without figsize
    assert_allclose(fig.get_size_inches(), [4.0, 3.0])
    # with equal group sizes, the half widths are half of the Tukey HSD
    hsd = QCRIT3_R * np.sqrt(MSE3_R / 6)
    assert_allclose(res.halfwidths, np.full(3, hsd / 2), rtol=1e-7)
    ((pos, xvalues, halfwidths, _),) = _errorbars(ax)
    assert_allclose(pos, [0, 1, 2])
    assert_allclose(xvalues, MEANS3_R, rtol=1e-12)
    assert_allclose(halfwidths, hsd / 2, rtol=1e-7)
    assert_equal([t.get_text() for t in ax.get_yticklabels()], ["", "A", "B", "C", ""])
    assert_allclose(ax.get_ylim(), [-1, 3])
    assert_equal((ax.get_xlabel(), ax.get_ylabel()), ("mean", "group"))

    fig = res.plot_simultaneous()
    assert_allclose(fig.get_size_inches(), [10, 6])


@pytest.mark.matplotlib
@pytest.mark.parametrize(
    "name, significant",
    [("A", ["C"]), ("B", []), ("C", ["A"])],
)
def test_plot_simultaneous_comparison_name(name, significant, close_figures):
    from matplotlib.colors import to_rgba

    res = MultiComparison(Y3, G3).tukeyhsd()
    fig = res.plot_simultaneous(comparison_name=name)
    ax = fig.axes[0]
    # with equal group sizes, two intervals do not overlap if the pair is
    # significant in the Tukey HSD test, the groups that differ from name
    # are red, the other groups gray and name itself blue
    colors = {}
    for pos, xvalues, halfwidths, color in _errorbars(ax):
        assert_allclose(halfwidths, QCRIT3_R * np.sqrt(MSE3_R / 6) / 2, rtol=1e-7)
        for p, x in zip(pos, xvalues, strict=True):
            group = "ABC"[int(p)]
            assert_allclose(x, MEANS3_R[int(p)], rtol=1e-12)
            colors[group] = to_rgba(color)
    assert_equal(sorted(colors), ["A", "B", "C"])
    for group in "ABC":
        if group == name:
            expected = to_rgba("b")
        elif group in significant:
            expected = to_rgba("r")
        else:
            expected = to_rgba("0.5")
        assert_allclose(colors[group], expected)
    # dashed lines at the interval of name
    k = "ABC".index(name)
    hsd = QCRIT3_R * np.sqrt(MSE3_R / 6)
    dashed = [line.get_xdata()[0] for line in ax.lines if line.get_linestyle() == "--"]
    assert_allclose(dashed, MEANS3_R[k] + np.array([-1, 1]) * hsd / 2, rtol=1e-7)


@pytest.mark.matplotlib
def test_plot_simultaneous_unequal_var(close_figures):
    res = MultiComparison(Y3, G3).tukeyhsd(use_var="unequal")
    res.plot_simultaneous()
    # Hochberg and Tamhane's intervals with the group variances and the
    # critical value of the Tukey HSD test; for three groups the weight of
    # group i is (d_ij + d_ik - d_jk) / 2
    d = np.sqrt((VAR3_R[:, None] + VAR3_R) / 6)
    w = np.array(
        [
            (d[0, 1] + d[0, 2] - d[1, 2]) / 2,
            (d[0, 1] + d[1, 2] - d[0, 2]) / 2,
            (d[0, 2] + d[1, 2] - d[0, 1]) / 2,
        ]
    )
    assert_allclose(res.halfwidths, QCRIT3_R / np.sqrt(2) * w, rtol=1e-7)


@pytest.mark.matplotlib
def test_plot_simultaneous_invalid_comparison_name(close_figures):
    res = MultiComparison(Y3, G3).tukeyhsd()
    with pytest.raises(ValueError, match="comparison_name not found"):
        res.plot_simultaneous(comparison_name="D")
