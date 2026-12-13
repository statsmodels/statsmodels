"""
Tests of the deprecated names of sandbox.stats.multicomp and of the shim

MultiComparison, TukeyHSDResults and tukeyhsd moved to
statsmodels.stats.multicomp, their tests are in
statsmodels/stats/tests/test_multicomp.py.
"""
from statsmodels.compat.scipy import SP_LT_2, SP_LT_116

import importlib
import re
import warnings

import numpy as np
from numpy.testing import assert_allclose, assert_almost_equal, assert_equal
import pytest
from scipy import stats

from statsmodels.sandbox.stats import multicomp as mc
from statsmodels.sandbox.stats.multicomp import (
    get_tukeyQcrit,
    tiecorrect,
    tukey_pvalues,
)
from statsmodels.stats import _multicomp, multicomp
from statsmodels.stats.multitest import fdrcorrection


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


def test_tiecorrect_replacement():
    # the replacement named in the deprecation message
    xranks = stats.rankdata([7.68, 7.69, 7.70, 7.70, 7.72, 7.73, 7.73, 7.76])
    t = np.unique(xranks, return_counts=True)[1]
    n = len(xranks)
    with pytest.warns(FutureWarning, match=r"Use the tie correction 1 - \(t"):
        expected = tiecorrect(xranks)
    assert_allclose(1 - (t**3 - t).sum() / (n**3 - n), expected, rtol=1e-15)


def test_kruskal_without_scipy_tiecorrect(monkeypatch):
    # SciPy 2.0 deprecates scipy.stats.tiecorrect, so kruskal computes the
    # tie correction itself and warns only once
    def tiecorrect_called(*args, **kwargs):
        raise AssertionError("scipy.stats.tiecorrect was called")

    monkeypatch.setattr(stats, "tiecorrect", tiecorrect_called, raising=False)
    with pytest.warns(FutureWarning, match="kruskal") as record:
        pvalue = multicomp.MultiComparison(*X2.T).kruskal()
    # pytest.warns records every warning, so this also fails on any
    # DeprecationWarning from SciPy
    assert len(record) == 1
    # mean ranks 8 / 3 and 13 / 3 of the two groups of three; the tie
    # correction of the six mean ranks is 1 - 2 * (3**3 - 3) / (6**3 - 6),
    # 27 / 35, so Q = (5 / 3) / sqrt(6 * 7 / 12 * 35 / 27 * 2 / 3)
    assert_allclose(pvalue, 2 * stats.norm.sf(15 / np.sqrt(245)), rtol=1e-12)


# Calls of the deprecated names, each warns once at the line of the call
X2 = np.column_stack([[2.5, 1.0, 7.0, 4.0, 3.5, 9.0], [0, 0, 0, 1, 1, 1]])
DEPRECATED_CALLS = {
    "qcrit": lambda: mc.qcrit,
    "ccols": lambda: mc.ccols,
    "crows": lambda: mc.crows,
    "cv005": lambda: mc.cv005,
    "cv001": lambda: mc.cv001,
    "get_tukeyQcrit": lambda: mc.get_tukeyQcrit(3, 20),
    "get_tukeyQcrit2": lambda: mc.get_tukeyQcrit2(3, 20),
    "get_tukey_pvalue": lambda: mc.get_tukey_pvalue(3, 20, 3.5),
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
    "MultiComparison.getranks": lambda: multicomp.MultiComparison(*X2.T).getranks(),
    "MultiComparison.kruskal": lambda: multicomp.MultiComparison(*X2.T).kruskal(),
    "rankdata": lambda: mc.rankdata(X2),
    "compare_ordered": lambda: mc.compare_ordered([1.0, 2, 3], 0.05),
    "varcorrection_unbalanced": lambda: mc.varcorrection_unbalanced([5, 8]),
    "varcorrection_pairs_unbalanced": lambda: mc.varcorrection_pairs_unbalanced([5, 8]),
    "varcorrection_unequal": lambda: mc.varcorrection_unequal([1, 2], [5, 8], [4, 7]),
    "varcorrection_pairs_unequal": lambda: mc.varcorrection_pairs_unequal(
        np.array([1, 2]), np.array([5, 8]), np.array([4, 7])
    ),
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
TABLE = ["qcrit", "ccols", "crows", "cv005", "cv001"]
# deprecated functions and classes, defined in the sandbox module
SANDBOX_DEFINED = sorted(
    name for name in DEPRECATED_CALLS if name not in TABLE and "." not in name
)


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
        match = rf"^{module}\.{name} is deprecated and will be removed in "
        match += r"statsmodels 0\.18\.0\. Use .+ instead\.$"
    with pytest.warns(FutureWarning, match=match) as record:
        _call_deprecated(name)
    assert len(record) == 1
    assert record[0].filename == __file__


@pytest.mark.parametrize("name", TABLE)
def test_deprecated_table(name):
    with pytest.warns(FutureWarning, match=name):
        value = getattr(mc, name)
    assert value is mc._DEPRECATED_TABLE[name]
    assert not hasattr(_multicomp, f"_{name}")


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
        gs2 = _multicomp._GroupsStats(X2, useranks=True)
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
        _multicomp._simultaneous_ci(3.5, 1.0, nobs),
        rtol=1e-15,
    )
    state = np.random.get_state()
    try:
        assert mc.randmvn(0.5, size=(3, 2)).shape == (3, 2)
    finally:
        np.random.set_state(state)
    # the helpers of tukeyhsd
    assert_allclose(
        mc.get_tukeyQcrit2(3, 20, alpha=0.01),
        stats.studentized_range.ppf(0.99, 3, 20),
        rtol=1e-15,
    )
    assert_allclose(
        mc.get_tukey_pvalue(3, 20, 3.5),
        stats.studentized_range.sf(3.5, 3, 20),
        rtol=1e-15,
    )
    assert_allclose(
        mc.varcorrection_pairs_unbalanced(np.array([5, 8]), srange=True),
        [[0.2, 0.1625], [0.1625, 0.125]],
        rtol=1e-15,
    )
    var, df = mc.varcorrection_pairs_unequal(
        np.array([1, 2]), np.array([5, 8]), np.array([4, 7])
    )
    # Welch-Satterthwaite of the pair: 0.45**2 / (0.2**2 / 4 + 0.25**2 / 7)
    assert_allclose(var[0, 1], 0.45, rtol=1e-15)
    assert_allclose(df[0, 1], 0.45**2 / (0.2**2 / 4 + 0.25**2 / 7), rtol=1e-14)


@pytest.mark.parametrize("var_all", [1.5, np.array([1.0, 2.0, 1.5])])
def test_distance_st_range_unbalanced(var_all):
    # unequal group sizes with a pooled variance and with group variances,
    # the private helpers do not warn
    means = np.array([1.0, 2, 4])
    nobs = np.array([5, 6, 7])
    with pytest.warns(FutureWarning, match="distance_st_range") as record:
        st_range = mc.distance_st_range(means, nobs, var_all)[0]
    assert len(record) == 1
    var_means = np.broadcast_to(var_all, 3) / nobs
    var_pairs = (var_means[:, None] + var_means) / 2
    expected = np.abs(means - means[:, None]) / np.sqrt(var_pairs)
    assert_allclose(st_range, expected, rtol=1e-13)


@pytest.mark.parametrize("name", ["MultiComparison", "TukeyHSDResults", "tukeyhsd"])
def test_moved(name):
    message = (
        f"statsmodels.sandbox.stats.multicomp.{name} has moved to "
        f"statsmodels.stats.multicomp.{name}. The old location is deprecated "
        "and will be removed in statsmodels 0.18.0."
    )
    with pytest.warns(FutureWarning, match=f"^{re.escape(message)}$") as record:
        obj = getattr(mc, name)
    assert len(record) == 1
    assert record[0].filename == __file__
    assert obj is getattr(multicomp, name)


def test_moved_import():
    with pytest.warns(FutureWarning, match="MultiComparison has moved to"):
        from statsmodels.sandbox.stats.multicomp import MultiComparison
    assert MultiComparison is multicomp.MultiComparison


@pytest.mark.parametrize("name", SANDBOX_DEFINED)
def test_shim_same_object(name):
    # the deprecated functions and classes warn when they are used, not on
    # access
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        obj = getattr(mc, name)
    assert obj.__module__ == mc.__name__
    assert not hasattr(_multicomp, name)


def test_import_does_not_warn():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        importlib.reload(mc)
