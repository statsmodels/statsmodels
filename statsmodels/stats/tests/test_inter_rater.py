"""

Created on Mon Dec 10 09:18:14 2012

Author: Josef Perktold
"""

import warnings

import numpy as np
from numpy.testing import assert_allclose, assert_almost_equal, assert_equal
import pandas as pd
import pytest

from statsmodels.stats.inter_rater import (
    FleissKappaResults,
    KrippendorffAlphaBootstrapResult,
    aggregate_raters,
    cohens_kappa,
    fleiss_kappa,
    krippendorff_alpha,
    krippendorff_alpha_bootstrap,
    to_table,
)
from statsmodels.tools.testing import Holder

table0 = np.asarray(
    """\
1 	0 	0 	0 	0 	14 	1.000
2 	0 	2 	6 	4 	2 	0.253
3 	0 	0 	3 	5 	6 	0.308
4 	0 	3 	9 	2 	0 	0.440
5 	2 	2 	8 	1 	1 	0.330
6 	7 	7 	0 	0 	0 	0.462
7 	3 	2 	6 	3 	0 	0.242
8 	2 	5 	3 	2 	2 	0.176
9 	6 	5 	2 	1 	0 	0.286
10 	0 	2 	2 	3 	7 	0.286""".split(),
    float,
).reshape(10, -1)

table1 = table0[:, 1:-1]

table10 = [[0, 4, 1], [0, 8, 0], [0, 1, 5]]

# Fleiss 1971, Fleiss has only the transformed table
diagnoses = np.array(
    [
        [4, 4, 4, 4, 4, 4],
        [2, 2, 2, 5, 5, 5],
        [2, 3, 3, 3, 3, 5],
        [5, 5, 5, 5, 5, 5],
        [2, 2, 2, 4, 4, 4],
        [1, 1, 3, 3, 3, 3],
        [3, 3, 3, 3, 5, 5],
        [1, 1, 3, 3, 3, 4],
        [1, 1, 4, 4, 4, 4],
        [5, 5, 5, 5, 5, 5],
        [1, 4, 4, 4, 4, 4],
        [1, 2, 4, 4, 4, 4],
        [2, 2, 2, 3, 3, 3],
        [1, 4, 4, 4, 4, 4],
        [2, 2, 4, 4, 4, 5],
        [3, 3, 3, 3, 3, 5],
        [1, 1, 1, 4, 5, 5],
        [1, 1, 1, 1, 1, 2],
        [2, 2, 4, 4, 4, 4],
        [1, 3, 3, 5, 5, 5],
        [5, 5, 5, 5, 5, 5],
        [2, 4, 4, 4, 4, 4],
        [2, 2, 4, 5, 5, 5],
        [1, 1, 4, 4, 4, 4],
        [1, 4, 4, 4, 4, 5],
        [2, 2, 2, 2, 2, 4],
        [1, 1, 1, 1, 5, 5],
        [2, 2, 4, 4, 4, 4],
        [1, 3, 3, 3, 3, 3],
        [5, 5, 5, 5, 5, 5],
    ]
)
diagnoses_rownames = [
    "1",
    "2",
    "3",
    "4",
    "5",
    "6",
    "7",
    "8",
    "9",
    "10",
    "11",
    "12",
    "13",
    "14",
    "15",
    "16",
    "17",
    "18",
    "19",
    "20",
    "21",
    "22",
    "23",
    "24",
    "25",
    "26",
    "27",
    "28",
    "29",
    "30",
]
diagnoses_colnames = [
    "rater1",
    "rater2",
    "rater3",
    "rater4",
    "rater5",
    "rater6",
]


def test_fleiss_kappa():
    # currently only example from Wikipedia page
    kappa_wp = 0.210
    assert_almost_equal(fleiss_kappa(table1), kappa_wp, decimal=3)


def test_fleiss_kappa_results():
    table = aggregate_raters(diagnoses)[0]
    res = fleiss_kappa(table, return_results=True)
    assert isinstance(res, FleissKappaResults)
    # Reference z from R package irr, kappam.fleiss(diagnoses),
    # published example data in irr (kappam.fleiss).
    assert_allclose(res.zvalue, 17.651830582991369, rtol=1e-12)
    assert_allclose(res.kappa, fleiss_kappa(table), rtol=1e-12)
    assert_allclose(res.var_null, res.std_error_null**2, rtol=1e-12)
    assert_allclose(res.pvalue_two_sided, 9.8511e-70, rtol=1e-4)
    # Computed here as 2 * norm.sf(z) for the z above, not taken
    # from irr; one sided is half of it here because z is positive.
    assert_allclose(
        res.pvalue_one_sided, res.pvalue_two_sided / 2, rtol=1e-12
    )
    assert_equal(res.n_subjects, 30)
    assert_equal(res.n_raters, 6)


def test_fleiss_kappa_results_negative():
    # Every subject is split evenly, so kappa is negative and the
    # one-sided p value for kappa > 0 is near one.
    table = np.array([[1, 1], [1, 1], [1, 1], [1, 1]], float)
    res = fleiss_kappa(table, return_results=True)
    assert res.statistic < 0
    assert res.zvalue < 0
    assert res.pvalue_one_sided > 0.5
    assert_allclose(
        res.pvalue_two_sided, 2 * (1 - res.pvalue_one_sided), rtol=1e-12
    )


def test_fleiss_kappa_results_errors():
    with pytest.raises(ValueError, match="only supported"):
        fleiss_kappa(table1, method="randolph", return_results=True)
    with pytest.raises(ValueError, match="one category"):
        fleiss_kappa([[2, 0], [2, 0]], return_results=True)
    with pytest.raises(ValueError, match="at least two"):
        fleiss_kappa([[1, 0], [0, 1]], return_results=True)
    with pytest.raises(ValueError, match="same number of ratings if return_"):
        fleiss_kappa([[2, 0], [1, 0]], return_results=True)
    with pytest.raises(ValueError, match="same number of ratings if return_"):
        fleiss_kappa([[3, 1], [2, 1]], return_results=True)
    with pytest.raises(ValueError, match="or at least two ratings"):
        fleiss_kappa([[2, 0], [1, 0]])
    with pytest.raises(ValueError, match="at least one subject"):
        fleiss_kappa(np.empty((0, 2)), return_results=True)
    with pytest.raises(ValueError, match="at least one rating"):
        fleiss_kappa([[0, 0], [0, 0]], return_results=True)
    # The default return is unchanged: a plain float, no results object.
    default = fleiss_kappa(table1)
    assert isinstance(default, float)
    assert_allclose(
        default, fleiss_kappa(table1, return_results=True).statistic,
        rtol=1e-12,
    )


def test_fleis_randolph():
    # reference numbers from online calculator
    # http://justusrandolph.net/kappa/#dInfo
    table = [[7, 0], [7, 0]]
    assert_equal(fleiss_kappa(table, method="uniform"), 1)

    table = [[6.99, 0.01], [6.99, 0.01]]
    # % Overall Agreement 0.996671
    # Fixed Marginal Kappa: -0.166667
    # Free Marginal Kappa: 0.993343
    assert_allclose(fleiss_kappa(table), -0.166667, atol=6e-6)
    assert_allclose(fleiss_kappa(table, method="uniform"), 0.993343, atol=6e-6)

    table = [[7, 1], [3, 5]]
    # % Overall Agreement 0.607143
    # Fixed Marginal Kappa: 0.161905
    # Free Marginal Kappa: 0.214286
    assert_allclose(fleiss_kappa(table, method="fleiss"), 0.161905, atol=6e-6)
    assert_allclose(fleiss_kappa(table, method="randolph"), 0.214286, atol=6e-6)

    table = [[7, 0], [0, 7]]
    # % Overall Agreement 1.000000
    # Fixed Marginal Kappa: 1.000000
    # Free Marginal Kappa: 1.000000
    assert_allclose(fleiss_kappa(table), 1)
    assert_allclose(fleiss_kappa(table, method="uniform"), 1)

    table = [[6, 1, 0], [0, 7, 0]]
    # % Overall Agreement 0.857143
    # Fixed Marginal Kappa: 0.708333
    # Free Marginal Kappa: 0.785714
    assert_allclose(fleiss_kappa(table), 0.708333, atol=6e-6)
    assert_allclose(fleiss_kappa(table, method="randolph"), 0.785714, atol=6e-6)


@pytest.mark.parametrize("method", ["foo", "", "flei"])
def test_fleiss_kappa_invalid_method(method):
    with pytest.raises(ValueError, match="method must be"):
        fleiss_kappa(table1, method=method)


@pytest.mark.parametrize("method", [None, 1])
def test_fleiss_kappa_method_not_string(method):
    with pytest.raises(TypeError, match="method must be a string"):
        fleiss_kappa(table1, method=method)


def test_fleiss_kappa_method_case_insensitive():
    assert_equal(fleiss_kappa(table1, method="Fleiss"), fleiss_kappa(table1))
    assert_equal(
        fleiss_kappa(table1, method="Uniform"),
        fleiss_kappa(table1, method="uniform"),
    )


@pytest.mark.parametrize(
    "method",
    ["fleiss", "Fleiss", "randolph", "Randolph", "RANDOLPH", "uniform", "Uniform"],
)
def test_fleiss_kappa_full_method_no_warning(method):
    # the full name, in any case, does not warn
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        fleiss_kappa(table1, method=method)


@pytest.mark.parametrize(
    "method, full",
    [
        ("rand", "randolph"),
        ("Rand", "randolph"),
        ("randol", "randolph"),
        ("randolphs", "randolph"),
        ("unif", "uniform"),
        ("UNIF", "uniform"),
        ("unifo", "uniform"),
        ("uniformly", "uniform"),
    ],
)
def test_fleiss_kappa_abbreviated_method_warns(method, full):
    # matching on the first 4 letters still works, but warns and names the
    # full name that will be required
    expected = fleiss_kappa(table1, method=full)
    with pytest.warns(FutureWarning, match=f"Use method='{full}'") as record:
        res = fleiss_kappa(table1, method=method)
    assert_equal(res, expected)
    assert len(record) == 1
    # the warning points at the caller, not at inter_rater.py
    assert record[0].filename == __file__


class CheckCohens:

    def test_results(self):
        res = self.res
        res2 = self.res2

        res_ = [
            res.kappa,
            res.std_kappa,
            res.kappa_low,
            res.kappa_upp,
            res.std_kappa0,
            res.z_value,
            res.pvalue_one_sided,
            res.pvalue_two_sided,
        ]

        assert_almost_equal(res_, res2, decimal=4)
        assert_equal(str(res), self.res_string)


class TestUnweightedCohens(CheckCohens):
    # comparison to printout of a SAS example
    @classmethod
    def setup_class(cls):
        # temporary: res instance is at last position
        cls.res = cohens_kappa(table10)
        res10_sas = [0.4842, 0.1380, 0.2137, 0.7547]
        res10_sash0 = [0.1484, 3.2626, 0.0006, 0.0011]  # for test H0:kappa=0
        cls.res2 = res10_sas + res10_sash0  # concatenate

        cls.res_string = """\
                  Simple Kappa Coefficient
              --------------------------------
              Kappa                     0.4842
              ASE                       0.1380
              95% Lower Conf Limit      0.2137
              95% Upper Conf Limit      0.7547

                 Test of H0: Simple Kappa = 0

              ASE under H0              0.1484
              Z                         3.2626
              One-sided Pr >  Z         0.0006
              Two-sided Pr > |Z|        0.0011""" + "\n"

    def test_option(self):
        kappa = cohens_kappa(table10, return_results=False)
        assert_almost_equal(kappa, self.res2[0], decimal=4)


class TestWeightedCohens(CheckCohens):
    # comparison to printout of a SAS example
    @classmethod
    def setup_class(cls):
        # temporary: res instance is at last position
        cls.res = cohens_kappa(table10, weights=[0, 1, 2])
        res10w_sas = [0.4701, 0.1457, 0.1845, 0.7558]
        res10w_sash0 = [0.1426, 3.2971, 0.0005, 0.0010]  # for test H0:kappa=0
        cls.res2 = res10w_sas + res10w_sash0  # concatenate

        cls.res_string = """\
                  Weighted Kappa Coefficient
              --------------------------------
              Kappa                     0.4701
              ASE                       0.1457
              95% Lower Conf Limit      0.1845
              95% Upper Conf Limit      0.7558

                 Test of H0: Weighted Kappa = 0

              ASE under H0              0.1426
              Z                         3.2971
              One-sided Pr >  Z         0.0005
              Two-sided Pr > |Z|        0.0010""" + "\n"

    def test_option(self):
        kappa = cohens_kappa(table10, weights=[0, 1, 2], return_results=False)
        assert_almost_equal(kappa, self.res2[0], decimal=4)


def test_results_bunch():
    from statsmodels.stats.inter_rater import ResultsBunch

    # a dict with attribute access, printed with its template "%r"
    res = ResultsBunch(a=1, b="x")
    assert_equal((res.a, res["b"]), (1, "x"))
    assert_equal(str(res), "{'a': 1, 'b': 'x'}")


def test_cohenskappa_weights():
    # some tests for equivalent results with different options
    rs = np.random.RandomState(9743678)
    table = rs.randint(0, 10, size=(5, 5)) + 5 * np.eye(5)

    # example aggregation, 2 groups of levels
    mat = np.array([[1, 1, 1, 0, 0], [0, 0, 0, 1, 1]])
    table_agg = np.dot(np.dot(mat, table), mat.T)
    res1 = cohens_kappa(table, weights=np.arange(5) > 2, wt="linear")
    res2 = cohens_kappa(table_agg, weights=np.arange(2), wt="linear")
    assert_almost_equal(res1.kappa, res2.kappa, decimal=14)
    assert_almost_equal(res1.var_kappa, res2.var_kappa, decimal=14)

    # equivalence toeplitz with linear for special cases
    res1 = cohens_kappa(table, weights=2 * np.arange(5), wt="linear")
    res2 = cohens_kappa(table, weights=2 * np.arange(5), wt="toeplitz")
    res3 = cohens_kappa(table, weights=res1.weights[0], wt="toeplitz")
    # 2-Dim weights
    res4 = cohens_kappa(table, weights=res1.weights)

    assert_almost_equal(res1.kappa, res2.kappa, decimal=14)
    assert_almost_equal(res1.var_kappa, res2.var_kappa, decimal=14)

    assert_almost_equal(res1.kappa, res3.kappa, decimal=14)
    assert_almost_equal(res1.var_kappa, res3.var_kappa, decimal=14)

    assert_almost_equal(res1.kappa, res4.kappa, decimal=14)
    assert_almost_equal(res1.var_kappa, res4.var_kappa, decimal=14)

    # equivalence toeplitz with quadratic for special cases
    res1 = cohens_kappa(table, weights=5 * np.arange(5) ** 2, wt="toeplitz")
    res2 = cohens_kappa(table, weights=5 * np.arange(5), wt="quadratic")
    assert_almost_equal(res1.kappa, res2.kappa, decimal=14)
    assert_almost_equal(res1.var_kappa, res2.var_kappa, decimal=14)


anxiety = np.array(
    [
        3,
        3,
        3,
        4,
        5,
        5,
        2,
        3,
        5,
        2,
        2,
        6,
        1,
        5,
        2,
        2,
        1,
        2,
        4,
        3,
        3,
        6,
        4,
        6,
        2,
        4,
        2,
        4,
        3,
        3,
        2,
        3,
        3,
        3,
        2,
        2,
        1,
        3,
        3,
        4,
        2,
        1,
        4,
        4,
        3,
        2,
        1,
        6,
        1,
        1,
        1,
        2,
        3,
        3,
        1,
        1,
        3,
        3,
        2,
        2,
    ]
).reshape(20, 3, order="F")
anxiety_rownames = [
    "1",
    "2",
    "3",
    "4",
    "5",
    "6",
    "7",
    "8",
    "9",
    "10",
    "11",
    "12",
    "13",
    "14",
    "15",
    "16",
    "17",
    "18",
    "19",
    "20",
]
anxiety_colnames = [
    "rater1",
    "rater2",
    "rater3",
]


def test_cohens_kappa_irr():

    ck_w3 = Holder()
    ck_w4 = Holder()

    # >r = kappa2(anxiety[,1:2], c(0,0,0,1,1,1))
    # > cat_items(r, pref="ck_w3.")
    ck_w3.method = "Cohen's Kappa for 2 Raters (Weights: 0,0,0,1,1,1)"
    ck_w3.irr_name = "Kappa"
    ck_w3.value = 0.1891892
    ck_w3.stat_name = "z"
    ck_w3.statistic = 0.5079002
    ck_w3.p_value = 0.6115233

    # > r = kappa2(anxiety[,1:2], c(0,0,1,1,2,2))
    # > cat_items(r, pref="ck_w4.")
    ck_w4.method = "Cohen's Kappa for 2 Raters (Weights: 0,0,1,1,2,2)"
    ck_w4.irr_name = "Kappa"
    ck_w4.value = 0.2820513
    ck_w4.stat_name = "z"
    ck_w4.statistic = 1.257410
    ck_w4.p_value = 0.2086053

    ck_w1 = Holder()
    ck_w2 = Holder()
    ck_w3 = Holder()
    ck_w4 = Holder()
    # > r = kappa2(anxiety[,2:3])
    # > cat_items(r, pref="ck_w1.")
    ck_w1.method = "Cohen's Kappa for 2 Raters (Weights: unweighted)"
    ck_w1.irr_name = "Kappa"
    ck_w1.value = -0.006289308
    ck_w1.stat_name = "z"
    ck_w1.statistic = -0.0604067
    ck_w1.p_value = 0.9518317

    # > r = kappa2(anxiety[,2:3], "equal")
    # > cat_items(r, pref="ck_w2.")
    ck_w2.method = "Cohen's Kappa for 2 Raters (Weights: equal)"
    ck_w2.irr_name = "Kappa"
    ck_w2.value = 0.1459075
    ck_w2.stat_name = "z"
    ck_w2.statistic = 1.282472
    ck_w2.p_value = 0.1996772

    # > r = kappa2(anxiety[,2:3], "squared")
    # > cat_items(r, pref="ck_w3.")
    ck_w3.method = "Cohen's Kappa for 2 Raters (Weights: squared)"
    ck_w3.irr_name = "Kappa"
    ck_w3.value = 0.2520325
    ck_w3.stat_name = "z"
    ck_w3.statistic = 1.437451
    ck_w3.p_value = 0.1505898

    # > r = kappa2(anxiety[,2:3], c(0,0,1,1,2))
    # > cat_items(r, pref="ck_w4.")
    ck_w4.method = "Cohen's Kappa for 2 Raters (Weights: 0,0,1,1,2)"
    ck_w4.irr_name = "Kappa"
    ck_w4.value = 0.2391304
    ck_w4.stat_name = "z"
    ck_w4.statistic = 1.223734
    ck_w4.p_value = 0.2210526

    all_cases = [
        (ck_w1, None, None),
        (ck_w2, None, "linear"),
        (ck_w2, np.arange(5), None),
        (ck_w2, np.arange(5), "toeplitz"),
        (ck_w3, None, "quadratic"),
        (ck_w3, np.arange(5) ** 2, "toeplitz"),
        (ck_w3, 4 * np.arange(5) ** 2, "toeplitz"),
        (ck_w4, [0, 0, 1, 1, 2], "toeplitz"),
    ]

    # Note R:irr drops the missing category level 4 and uses the reduced matrix
    r = np.histogramdd(anxiety[:, 1:], ([1, 2, 3, 4, 6, 7], [1, 2, 3, 4, 6, 7]))

    for res2, w, wt in all_cases:
        msg = repr(w) + repr(wt)
        res1 = cohens_kappa(r[0], weights=w, wt=wt)
        assert_almost_equal(res1.kappa, res2.value, decimal=6, err_msg=msg)
        assert_almost_equal(res1.z_value, res2.statistic, decimal=5, err_msg=msg)
        assert_almost_equal(res1.pvalue_two_sided, res2.p_value, decimal=6, err_msg=msg)


def test_fleiss_kappa_irr():
    fleiss = Holder()
    # > r = kappam.fleiss(diagnoses)
    # > cat_items(r, pref="fleiss.")
    fleiss.method = "Fleiss' Kappa for m Raters"
    fleiss.irr_name = "Kappa"
    fleiss.value = 0.4302445
    fleiss.stat_name = "z"
    fleiss.statistic = 17.65183
    fleiss.p_value = 0
    data_, _ = aggregate_raters(diagnoses)
    res1_kappa = fleiss_kappa(data_)
    assert_almost_equal(res1_kappa, fleiss.value, decimal=7)


def test_to_table():
    data = diagnoses
    res1 = to_table(data[:, :2] - 1, 5)
    res0 = np.asarray(
        [[(data[:, :2] - 1 == [i, j]).all(1).sum() for j in range(5)] for i in range(5)]
    )
    assert_equal(res1[0], res0)

    res2 = to_table(data[:, :2])
    assert_equal(res2[0], res0)

    bins = [0.5, 1.5, 2.5, 3.5, 4.5, 5.5]
    res3 = to_table(data[:, :2], bins)
    assert_equal(res3[0], res0)

    # more than 2 columns
    res4 = to_table(data[:, :3] - 1, bins=[-0.5, 0.5, 1.5, 2.5, 3.5, 4.5])
    res5 = to_table(data[:, :3] - 1, bins=5)
    assert_equal(res4[0].sum(-1), res0)
    assert_equal(res5[0].sum(-1), res0)


@pytest.mark.parametrize(
    "bins",
    [
        None,
        3,
        [-0.5, 0.5, 1.5, 2.5],
        (-0.5, 0.5, 1.5, 2.5),
        np.array([[-0.5, 0.5, 1.5, 2.5], [-0.5, 0.5, 1.5, 2.5]]),
        (
            np.array([-0.5, 0.5, 1.5]),
            np.array([-0.5, 0.5, 1.5, 2.5]),
        ),
    ],
    ids=["none", "integer", "shared-list", "shared-tuple", "array", "per-rater"],
)
def test_to_table_bins(bins):
    data = [[0, 0], [0, 2], [1, 1], [1, 2]]
    expected = np.array([[1, 0, 1], [0, 1, 1], [0, 0, 0]])
    if bins is not None and not np.isscalar(bins) and np.ndim(bins[0]) > 0:
        if len(bins[0]) == 3:
            expected = expected[:2]

    table, returned_bins = to_table(data, bins)

    assert_equal(table, expected)
    assert table.sum() == len(data)
    if bins is None or np.isscalar(bins):
        assert isinstance(returned_bins, np.ndarray)
        assert_equal(returned_bins, np.arange(4) - 0.5)
    else:
        # Preserve the existing API: return the original bins object.
        assert returned_bins is bins


def test_to_table_shared_bins_series_custom_index():
    data = [[0, 0], [0, 2], [1, 1], [1, 2]]
    bins = pd.Series([-0.5, 0.5, 1.5, 2.5], index=[10, 20, 30, 40])
    expected = np.array([[1, 0, 1], [0, 1, 1], [0, 0, 0]])

    table, returned_bins = to_table(data, bins)

    assert_equal(table, expected)
    assert returned_bins is bins


def test_to_table_per_rater_bins_three_raters():
    data = [[0, 0, 0], [0, 1, 2], [1, 2, 2], [1, 2, 1]]
    bins = (
        np.array([-0.5, 0.5, 1.5]),
        np.array([-0.5, 0.5, 1.5, 2.5]),
        np.array([-0.5, 0.5, 1.5, 2.5]),
    )
    # The first rater has two categories and the others three. Each subject
    # adds a count to the cell of its categories (rater 1, rater 2, rater 3).
    expected = np.zeros((2, 3, 3), dtype=int)
    expected[0, 0, 0] = 1
    expected[0, 1, 2] = 1
    expected[1, 2, 2] = 1
    expected[1, 2, 1] = 1

    table, returned_bins = to_table(data, bins)

    assert table.shape == (2, 3, 3)
    assert_equal(table, expected)
    assert returned_bins is bins


def test_to_table_bins_wrong_number_of_raters():
    data = [[0, 0], [0, 2], [1, 1], [1, 2]]
    edges = np.array([-0.5, 0.5, 1.5, 2.5])
    with pytest.raises(ValueError):
        to_table(data, (edges,))
    with pytest.raises(ValueError):
        to_table(data, (edges, edges, edges))


def test_aggregate_raters():
    data = diagnoses
    data_, categories = aggregate_raters(data)
    colsum = np.array([26, 26, 30, 55, 43])
    assert_equal(data_.sum(0), colsum)
    assert_equal(np.unique(diagnoses), categories)


def test_aggregate_raters_n_cat():
    # with n_cat the data are the category codes 0, ..., n_cat - 1 and unused
    # categories have a column of zeros; counts by hand
    data = [[0, 0, 1], [1, 1, 1], [0, 2, 2]]
    expected = np.array([[2, 1, 0, 0], [0, 3, 0, 0], [1, 0, 2, 0]])
    counts, categories = aggregate_raters(data, n_cat=4)
    assert_equal(counts, expected)
    assert_equal(categories, np.arange(4))
    # without n_cat only the categories in the data are used
    counts, categories = aggregate_raters(data)
    assert_equal(counts, expected[:, :3])
    assert_equal(categories, [0, 1, 2])


_RATINGS_NAN = [[1, 2, np.nan], [1, np.nan, np.nan]]


@pytest.mark.parametrize(
    "data",
    [
        _RATINGS_NAN,
        np.array(_RATINGS_NAN, dtype=np.float32),
        pd.DataFrame(_RATINGS_NAN),
    ],
    ids=["list", "float32", "dataframe"],
)
def test_aggregate_raters_nan_deprecated(data):
    # the table is unchanged, nan is one more category
    with pytest.warns(FutureWarning, match="nan in data is deprecated") as record:
        counts, categories = aggregate_raters(data)
    assert record[0].filename == __file__
    assert_equal(counts, [[1, 1, 1], [1, 0, 2]])
    assert_equal(categories, [1, 2, np.nan])


def test_aggregate_raters_nan_object():
    # np.unique does not merge the nan of an object array and, depending on the
    # NumPy version, splits the rating 1 that a nan separates
    data = np.array(_RATINGS_NAN, dtype=object)
    if np.sum(np.unique(data.ravel()) == 1) > 1:
        with pytest.raises(ValueError, match="split into several categories"):
            aggregate_raters(data)
        return
    with pytest.warns(FutureWarning, match="nan in data is deprecated"):
        counts, categories = aggregate_raters(data)
    assert_equal(counts.sum(1), [3, 3])
    assert_equal(counts[:, categories == 1], [[1], [1]])
    assert_equal(counts[:, categories == 2], [[1], [0]])


@pytest.mark.parametrize(
    "data",
    [[["a", "nan"], ["b", "b"]], [[1.0, 2.0], [2.0, -1.0]]],
    ids=["str", "float"],
)
def test_aggregate_raters_no_warning_without_nan(data):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        aggregate_raters(data)


@pytest.mark.parametrize(
    "data",
    [
        [[0, 0], [0, 1], [1, 1], [1, 1]],
        np.array([[0, 0], [0, 1], [1, 1], [1, 1]]),
        pd.DataFrame([[0, 0], [0, 1], [1, 1], [1, 1]]),
        [["a", "a"], ["a", "b"], ["b", "b"], ["b", "b"]],
    ],
    ids=["list", "ndarray", "dataframe", "str"],
)
def test_to_table_array_like(data):
    # counts of the (rater 1, rater 2) pairs, counted by hand
    table, bins = to_table(data)
    assert_equal(table, [[1, 1], [0, 2]])
    assert_equal(bins, [-0.5, 0.5, 1.5])


@pytest.mark.parametrize(
    "data",
    [np.array([1, 2, 3]), np.ones((3, 2, 2)), 1],
    ids=["1d", "3d", "scalar"],
)
def test_to_table_rejects_non_2d(data):
    # 1-d data used to crash with a bare "not enough values to unpack"
    with pytest.raises(ValueError, match="data must have"):
        to_table(data)


_RATINGS_MISSING = [[1, 2], [1, np.nan], [2, 2], [np.nan, 1], [1, 1]]


@pytest.mark.parametrize(
    "data",
    [
        _RATINGS_MISSING,
        np.array(_RATINGS_MISSING, dtype=np.float32),
        pd.DataFrame(_RATINGS_MISSING),
    ],
    ids=["list", "float32", "dataframe"],
)
def test_to_table_nan_deprecated(data):
    # the table is unchanged, nan is one more category. Counted by hand
    with pytest.warns(FutureWarning, match="nan in data is deprecated") as record:
        table, _ = to_table(data)
    assert record[0].filename == __file__
    assert_equal(table, [[1, 1, 1], [0, 1, 0], [1, 0, 0]])


def test_to_table_nan_object():
    # np.unique cannot sort an object array with nan. NumPy 2.0 also splits
    # ratings that a nan separates, which gave a wrong table
    data = np.array(_RATINGS_MISSING, dtype=object)
    if np.sum(np.unique(data.ravel()) == 1) > 1:
        with pytest.raises(ValueError, match="split into several categories"):
            to_table(data)
        return
    with pytest.warns(FutureWarning, match="nan in data is deprecated"):
        to_table(data)


def test_to_table_without_nan_no_warning():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        to_table([[1, 2], [2, 2]])
        to_table([["a", "b"], ["b", "b"]])
        to_table(_RATINGS_MISSING, bins=[0.5, 1.5, 2.5])


@pytest.mark.parametrize("convert", [list, np.asarray, pd.DataFrame])
def test_cohens_kappa_array_like(convert):
    # observed agreement 0.82 and chance agreement 0.5 give kappa 0.64
    table = convert([[4100, 900], [900, 4100]])
    assert_allclose(cohens_kappa(table, return_results=False), 0.64, rtol=1e-13)


def test_cohens_kappa_return_results_not_bool_deprecated():
    table = [[10, 2], [3, 12]]
    with pytest.warns(FutureWarning, match="return_results"):
        res = cohens_kappa(table, return_results="False")
    # converted as before, the string is True
    assert_allclose(res.kappa, cohens_kappa(table).kappa, rtol=1e-13)


@pytest.mark.parametrize(
    "table",
    [np.array([1, 2, 3]), np.ones((2, 2, 2)), np.ones((2, 2, 1)), 5.0],
    ids=["1d", "3d", "2x2x1", "scalar"],
)
def test_cohens_kappa_rejects_non_2d_table(table):
    # a 1-d table used to crash with a raw AxisError from np.diag
    with pytest.raises(ValueError, match="table must have"):
        cohens_kappa(table)


def test_cohens_kappa_rejects_non_square_table():
    with pytest.raises(ValueError, match="square 2-d array"):
        cohens_kappa(np.ones((2, 3)))


@pytest.mark.parametrize(
    "table, message",
    [
        ([[0, 0], [0, 0]], "positive number of observations"),
        ([[0]], "positive number of observations"),
        ([[1, np.nan], [2, 3]], "finite counts"),
        ([[1, np.inf], [2, 3]], "finite counts"),
        ([[1, -np.inf], [2, 3]], "finite counts"),
    ],
    ids=["zeros", "zero-1x1", "nan", "inf", "neg-inf"],
)
@pytest.mark.parametrize("wt", [None, "linear"])
def test_cohens_kappa_rejects_invalid_counts(table, message, wt):
    # an all-zero table and non-finite counts used to warn about invalid
    # divisions and then fail with an AssertionError without a message
    with warnings.catch_warnings():
        # the ValueError has to be raised before any value is divided
        warnings.simplefilter("error")
        with pytest.raises(ValueError, match=message):
            cohens_kappa(table, wt=wt)


@pytest.mark.parametrize(
    "weights", [[1], [0, 1], [0, 1, 2, 3]], ids=["len1", "len2", "len4"]
)
@pytest.mark.parametrize("wt", [None, "linear", "quadratic", "toeplitz"])
def test_cohens_kappa_rejects_1d_weights_of_wrong_length(weights, wt):
    # weights of length 1 were broadcast and gave nan (0 / 0), or a kappa of
    # zero up to rounding with toeplitz; other lengths failed with a numpy
    # broadcast error
    table = [[10, 2, 1], [3, 12, 2], [1, 2, 9]]
    with warnings.catch_warnings():
        # the ValueError has to be raised before any value is divided
        warnings.simplefilter("error")
        with pytest.raises(ValueError, match="1-d weights must have length 3"):
            cohens_kappa(table, weights=weights, wt=wt)


@pytest.mark.parametrize("weights", [[5, 5, 5], [-1.5, -1.5, -1.5]])
@pytest.mark.parametrize("wt", [None, "linear", "ca", "quadratic", "fc"])
def test_cohens_kappa_rejects_equal_scores(weights, wt):
    # the score differences are divided by the range of the scores, which is
    # 0, and gave nan with a RuntimeWarning
    table = [[10, 2, 1], [3, 12, 2], [1, 2, 9]]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with pytest.raises(ValueError, match="1-d weights must not all be equal"):
            cohens_kappa(table, weights=weights, wt=wt)


@pytest.mark.parametrize(
    "scores",
    [[0, 1, 0], [0, 3, 1], [3, 2, 0], [2.0, -1.0, 0.5]],
    ids=["equal-ends", "not-monotone", "decreasing", "mixed-sign"],
)
@pytest.mark.parametrize("wt", ["linear", "ca", None, "quadratic", "fc"])
def test_cohens_kappa_scores_scaled_by_range(scores, wt):
    # The score differences were divided by the last minus the first score:
    # nan (then a ValueError) for [0, 1, 0], weights up to 3 for [0, 3, 1],
    # and negative linear weights for [3, 2, 0]. The reference is the 2-d
    # weight matrix built from the scores and divided by their range.
    table = np.array([[10, 2, 1], [3, 12, 2], [1, 2, 9]])
    s = np.asarray(scores, float)
    diff = np.abs(s[:, None] - s) / (s.max() - s.min())
    expected_w = diff**2 if wt in ("quadratic", "fc") else diff
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        res = cohens_kappa(table, weights=scores, wt=wt)
    ref = cohens_kappa(table, weights=expected_w)
    assert_allclose(res.weights, expected_w, rtol=1e-14, atol=1e-15)
    assert res.weights.min() == 0
    assert_allclose(res.weights.max(), 1.0, rtol=1e-14)
    for name in ["kappa", "var_kappa", "var_kappa0"]:
        assert_allclose(res[name], ref[name], rtol=1e-12, err_msg=name)


@pytest.mark.parametrize("wt", ["linear", "quadratic"])
def test_cohens_kappa_decreasing_scores_match_increasing(wt):
    # Reversing the order of increasing scores keeps every score difference,
    # so the weights and all results are the same. Linear weights had the
    # opposite sign.
    table = np.array([[10, 2, 1, 0], [3, 12, 2, 1], [1, 2, 9, 3], [0, 1, 2, 8]])
    res_inc = cohens_kappa(table, weights=[0, 1, 2, 3], wt=wt)
    res_dec = cohens_kappa(table, weights=[3, 2, 1, 0], wt=wt)
    assert_allclose(res_dec.weights, res_inc.weights, rtol=1e-14)
    for name in ["kappa", "var_kappa", "var_kappa0", "z_value"]:
        assert_allclose(res_dec[name], res_inc[name], rtol=1e-12, err_msg=name)


@pytest.mark.parametrize("wt", ["linear", "quadratic"])
def test_cohens_kappa_equal_end_scores(wt):
    # The scores [0, 1, 0] put the first and last categories at distance 0
    # and the middle one at distance 1 from both, so with linear or
    # quadratic weights they are the toeplitz weights [0, 1, 0]. Weighted
    # kappa is 1 - sum(w * observed) / sum(w * expected). The first and last
    # scores were subtracted to scale the weights, which gave nan with a
    # RuntimeWarning and then raised a ValueError.
    table = np.array([[10, 2, 1], [3, 12, 2], [1, 2, 9]])
    w = np.array([[0, 1, 0], [1, 0, 1], [0, 1, 0]])
    observed = table / table.sum()
    expected = np.outer(observed.sum(1), observed.sum(0))
    kappa = 1 - (w * observed).sum() / (w * expected).sum()
    res = cohens_kappa(table, weights=[0, 1, 0], wt=wt)
    ref = cohens_kappa(table, weights=[0, 1, 0], wt="toeplitz")
    assert_allclose(res.kappa, kappa, rtol=1e-13)
    assert_allclose(res.weights, w, rtol=1e-14)
    for name in ["var_kappa", "var_kappa0"]:
        assert_allclose(res[name], ref[name], rtol=1e-12, err_msg=name)


@pytest.mark.parametrize("scale", [0.1, 3.0, -1.0])
def test_cohens_kappa_invariant_to_weight_scale(scale):
    # The docstring said that the variance assumes weights of at most 1.
    # Kappa and its variances do not depend on the scale of the weights.
    table = np.array([[10, 2, 1], [3, 12, 2], [1, 2, 9]])
    w = np.abs(np.subtract.outer(np.arange(3), np.arange(3))) / 2
    res = cohens_kappa(table, weights=w)
    res_scaled = cohens_kappa(table, weights=scale * w)
    for name in ["kappa", "var_kappa", "var_kappa0"]:
        assert_allclose(res_scaled[name], res[name], rtol=1e-12, err_msg=name)


@pytest.mark.parametrize(
    "weights, wt",
    [
        ([0, np.nan, 2], None),
        ([0, 1, np.inf], "linear"),
        ([0, np.nan, 2], "quadratic"),
        ([0, 1, np.nan], "toeplitz"),
        ([[0, 1, np.nan], [1, 0, 1], [1, 1, 0]], None),
        ([[0, 1, 1], [1, 0, -np.inf], [1, 1, 0]], None),
    ],
    ids=["1d-nan", "1d-inf", "quadratic-nan", "toeplitz-nan", "2d-nan", "2d-inf"],
)
def test_cohens_kappa_rejects_non_finite_weights(weights, wt):
    # Weights that are not finite gave a kappa of nan
    table = [[10, 2, 1], [3, 12, 2], [1, 2, 9]]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with pytest.raises(ValueError, match="weights must be finite"):
            cohens_kappa(table, weights=weights, wt=wt)


@pytest.mark.parametrize("weights", [None, [0, 1, 3]])
def test_cohens_kappa_unknown_wt(weights):
    table = [[10, 2, 1], [3, 12, 2], [1, 2, 9]]
    with pytest.raises(ValueError, match="wt option is not known"):
        cohens_kappa(table, weights=weights, wt="cubic")


def test_cohens_kappa_toeplitz_equal_first_and_last_weights():
    # toeplitz weights are not scaled, so they can start and end with the
    # same value. Weighted kappa is 1 - sum(w * observed) / sum(w * expected)
    table = np.array([[10, 2, 1], [3, 12, 2], [1, 2, 9]])
    w = np.array([[0, 1, 0], [1, 0, 1], [0, 1, 0]])
    observed = table / table.sum()
    expected = np.outer(observed.sum(1), observed.sum(0))
    kappa = 1 - (w * observed).sum() / (w * expected).sum()
    res = cohens_kappa(table, weights=[0, 1, 0], wt="toeplitz")
    assert_allclose(res.kappa, kappa, rtol=1e-13)
    assert_allclose(res.kappa, cohens_kappa(table, weights=w).kappa, rtol=1e-13)


@pytest.mark.parametrize(
    "weights",
    [np.ones((2, 2)), np.ones((3, 4)), np.ones((3, 3, 1)), 1.0],
    ids=["2x2", "3x4", "3x3x1", "scalar"],
)
def test_cohens_kappa_rejects_weights_of_wrong_shape(weights):
    # the message was "weights are not square", also for square weights
    table = [[10, 2, 1], [3, 12, 2], [1, 2, 9]]
    with pytest.raises(ValueError, match=r"have the shape of table, \(3, 3\)"):
        cohens_kappa(table, weights=weights)


@pytest.mark.filterwarnings("ignore:overflow encountered")  # the sum overflows
def test_cohens_kappa_rejects_overflowing_sum():
    with pytest.raises(ValueError, match="sum of the table must be finite"):
        cohens_kappa([[1e308, 1e308], [0, 0]])


def test_fleiss_kappa_rejects_1d_table():
    # a 1-d table used to crash with a bare "not enough values to unpack"
    with pytest.raises(ValueError, match="2-d array"):
        fleiss_kappa(np.array([5, 5, 5]))


def _diagnoses_with_missing():
    # subject i = 1, ..., 30 lost its last i % 5 ratings, so that the
    # subjects have between 2 and 6 ratings
    ratings = diagnoses.astype(float)
    n_missing = np.arange(1, len(ratings) + 1) % 5
    ratings[np.arange(6) >= 6 - n_missing[:, None]] = np.nan
    return ratings


def _counts_with_missing():
    # aggregate_raters has no code for a missing rating
    ratings = _diagnoses_with_missing()
    table, categories = aggregate_raters(np.where(np.isnan(ratings), -1, ratings))
    return table[:, categories != -1]


# Reference values from R package irrCAC 1.4:
#   fleiss.kappa.dist(counts) for "fleiss", the same value as
#   fleiss.kappa.raw(ratings) with NA for the missing ratings, and
#   bp.coeff.dist(counts) for "randolph"
@pytest.mark.parametrize(
    "table, method, expected",
    [
        (_counts_with_missing(), "fleiss", 0.5515475114390419),
        (_counts_with_missing(), "randolph", 0.5555555555555555),
        ([[3, 1], [2, 1], [0, 4]], "fleiss", 0.2198142414860682),
        ([[3, 1], [2, 1], [0, 4]], "randolph", 0.2222222222222221),
    ],
    ids=["diagnoses", "diagnoses-randolph", "small", "small-randolph"],
)
def test_fleiss_kappa_unequal_number_of_ratings(table, method, expected):
    # GH 7781, this raised
    res = fleiss_kappa(table, method=method)
    assert isinstance(res, float)
    assert_allclose(res, expected, rtol=1e-13)


def test_fleiss_kappa_unequal_counts_of_missing_ratings():
    counts = _counts_with_missing()
    n_ratings = counts.sum(1)
    assert_equal(n_ratings, (~np.isnan(_diagnoses_with_missing())).sum(1))
    assert_equal([n_ratings.min(), n_ratings.max()], [2, 6])


@pytest.mark.parametrize(
    "dtype", [bool, np.int8, np.uint8, np.intp, np.float32, np.float64]
)
def test_fleiss_kappa_unequal_dtypes(dtype):
    table = np.array([[1, 1, 0], [1, 1, 1], [0, 1, 1], [1, 0, 1]])
    expected = fleiss_kappa(table.astype(float))
    rtol = 1e-6 if dtype is np.float32 else 1e-13
    assert_allclose(fleiss_kappa(table.astype(dtype)), expected, rtol=rtol)


def test_fleiss_kappa_unequal_nullable(nullable_dtype):
    table = pd.DataFrame([[3, 1], [2, 1], [0, 4]])
    result = fleiss_kappa(table.astype(nullable_dtype))
    assert_allclose(result, fleiss_kappa(table.to_numpy()), rtol=1e-13)


@pytest.mark.parametrize("method", ["fleiss", "randolph"])
@pytest.mark.parametrize("row", [[1, 0], [0, 0], [np.nan, 2]])
def test_fleiss_kappa_unequal_too_few_ratings(method, row):
    table = [[3, 1], row, [0, 4]]
    with pytest.raises(ValueError, match="or at least two ratings, got between"):
        fleiss_kappa(table, method=method)


# GH 5530, tables in which one rater uses a single category
one_category_tables = [
    [[60, 29], [0, 0]],
    [[7, 3], [0, 0]],
    [[1, 5], [0, 0]],
    [[1, 4], [0, 0]],
    [[60, 0], [29, 0]],
    [[7, 0], [3, 0]],
    [[1, 0], [5, 0]],
    [[0, 10], [0, 0]],
    [[20, 10, 5], [0, 0, 0], [0, 0, 0]],
    [[20, 0, 0], [10, 0, 0], [5, 0, 0]],
    [[0, 0, 0], [6, 0, 2], [0, 0, 0]],
]


@pytest.mark.parametrize("wt", [None, "linear", "quadratic"])
@pytest.mark.parametrize("table", one_category_tables)
def test_cohens_kappa_one_category(table, wt):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        res = cohens_kappa(table, wt=wt)
        str(res)
        kappa = cohens_kappa(table, wt=wt, return_results=False)
    assert_equal(kappa, 0)
    names = ["kappa", "var_kappa", "std_kappa", "var_kappa0", "std_kappa0"]
    for name in names + ["kappa_low", "kappa_upp", "kappa_max"]:
        assert_equal(res[name], 0, err_msg=name)
    for name in ["z_value", "pvalue_one_sided", "pvalue_two_sided"]:
        assert np.isnan(res[name]), name


# GH 5530, tables in which both raters use the same single category
same_category_tables = [
    [[10, 0], [0, 0]],
    [[0, 0], [0, 7]],
    [[0, 0, 0], [0, 5, 0], [0, 0, 0]],
]


@pytest.mark.parametrize("wt", [None, "linear", "quadratic"])
@pytest.mark.parametrize("table", same_category_tables)
def test_cohens_kappa_same_single_category(table, wt):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        res = cohens_kappa(table, wt=wt)
        str(res)
        kappa = cohens_kappa(table, wt=wt, return_results=False)
    assert np.isnan(kappa)
    names = ["kappa", "var_kappa", "std_kappa", "var_kappa0", "std_kappa0"]
    names += ["kappa_low", "kappa_upp", "kappa_max", "z_value"]
    for name in names + ["pvalue_one_sided", "pvalue_two_sided"]:
        assert np.isnan(res[name]), name


# the first row is the only one used; the first table gives exact zeros also
# without the one category rule, the others gave rounding noise or nan in
# the standard errors with user weights
user_weights = {
    "weights-1d": {"weights": [0, 1, 2]},
    "toeplitz": {"weights": [0, 1, 4], "wt": "toeplitz"},
    "weights-2d": {"weights": np.array([[0, 1, 2], [1, 0, 1], [2, 1, 0]])},
}


@pytest.mark.parametrize(
    "kwds", list(user_weights.values()), ids=list(user_weights)
)
@pytest.mark.parametrize(
    "first_row",
    [[1, 5, 2], [1, 1, 3], [1, 2, 2], [1, 1, 1], [1, 1, 8]],
    ids=lambda row: "-".join(map(str, row)),
)
def test_cohens_kappa_one_category_user_weights(first_row, kwds):
    # user weights give the same exact result as the built-in weights
    table = [first_row, [0, 0, 0], [0, 0, 0]]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        res = cohens_kappa(table, **kwds)
        str(res)
    names = ["kappa", "var_kappa", "std_kappa", "var_kappa0", "std_kappa0"]
    for name in names + ["kappa_low", "kappa_upp", "kappa_max"]:
        assert_equal(res[name], 0, err_msg=name)
    for name in ["z_value", "pvalue_one_sided", "pvalue_two_sided"]:
        assert np.isnan(res[name]), name


@pytest.mark.parametrize("wt", [None, "linear"])
def test_cohens_kappa_one_category_proportions(wt):
    # a table of proportions: the standard error was 5e-9 instead of 0
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        res = cohens_kappa([[0.3, 0.7], [0, 0]], wt=wt)
    names = ["kappa", "var_kappa", "std_kappa", "var_kappa0", "std_kappa0"]
    for name in names + ["kappa_low", "kappa_upp", "kappa_max"]:
        assert_equal(res[name], 0, err_msg=name)
    for name in ["z_value", "pvalue_one_sided", "pvalue_two_sided"]:
        assert np.isnan(res[name]), name


@pytest.mark.parametrize(
    "kwds",
    [
        {},
        {"weights": [0], "wt": "toeplitz"},
        {"weights": np.zeros((1, 1))},
        {"wt": "linear"},
        {"weights": [3], "wt": "quadratic"},
    ],
    ids=["simple", "toeplitz", "weights-2d", "linear", "quadratic"],
)
def test_cohens_kappa_single_cell_table(kwds):
    # a 1 x 1 table is the same single category for both raters. Linear and
    # quadratic weights divided by the score range, 0, and warned
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        res = cohens_kappa([[5]], **kwds)
        str(res)
    names = ["kappa", "var_kappa", "std_kappa", "var_kappa0", "std_kappa0"]
    names += ["kappa_low", "kappa_upp", "kappa_max", "z_value"]
    for name in names + ["pvalue_one_sided", "pvalue_two_sided"]:
        assert np.isnan(res[name]), name


@pytest.mark.parametrize(
    "wt, kappa, ase",
    [
        (None, 0.2666666666666667, 0.0913617149738498),
        ("linear", 0.347826086956522, 0.111651276225669),
    ],
)
def test_cohens_kappa_empty_category(wt, kappa, ase):
    # both raters use several categories, one category is not used
    # R 4.5.3, vcd 1.4.14, Kappa(t), the weighted kappa with the default
    # equal spacing weights, which are the linear weights
    table = [[20, 10, 5], [0, 0, 0], [3, 4, 8]]
    res = cohens_kappa(table, wt=wt)
    assert_allclose(res.kappa, kappa, rtol=1e-13)
    assert_allclose(res.std_kappa, ase, rtol=1e-13)


@pytest.mark.parametrize(
    "wt, kappa, kappa_max",
    [
        (None, 0.75, 0.75),
        ("linear", 14 / 17, 14 / 17),
        ("quadratic", 8 / 9, 8 / 9),
    ],
)
def test_cohens_kappa_max_weighted(wt, kappa, kappa_max):
    # GH 12661: kappa_max used the unweighted formula for weighted kappa,
    # giving 0.75, below the weighted kappa of this table. The table itself
    # attains the maximum for its margins (row sums 2, 1, 3; column sums
    # 2, 2, 2), verified by enumerating all tables with these margins.
    table = [[2, 0, 0], [0, 1, 0], [0, 1, 2]]
    res = cohens_kappa(table, wt=wt)
    assert_allclose(res.kappa, kappa, rtol=1e-13)
    assert_allclose(res.kappa_max, kappa_max, rtol=1e-13)


@pytest.mark.parametrize(
    "wt, kappa_max",
    [
        ("linear", 0.9252336448598131),
        ("quadratic", 0.948051948051948),
    ],
)
def test_cohens_kappa_max_weighted_below_one(wt, kappa_max):
    # Margins differ, so even the best table with these margins has
    # kappa_max below 1; values verified by enumerating all integer
    # tables with the same margins.
    table = [[10, 2, 0], [3, 8, 1], [0, 2, 6]]
    res = cohens_kappa(table, wt=wt)
    assert_allclose(res.kappa_max, kappa_max, rtol=1e-13)
    assert res.kappa < res.kappa_max


def test_cohens_kappa_max_asymmetric_weights():
    # Asymmetric weights and differing row/column margins (rows 12, 12, 8;
    # columns 13, 12, 7), so transposing the weights or swapping the
    # margins in the LP gives a different value (0.962). Enumerating all
    # integer tables with these margins, the smallest weighted
    # disagreement is 5, attained by [[12, 0, 0], [0, 12, 0], [1, 0, 7]],
    # and the expected disagreement under independence is 421 / 256, so
    # kappa_max = 1 - (5 / 32) / (421 / 256) = 381 / 421.
    table = [[10, 2, 0], [3, 8, 1], [0, 2, 6]]
    weights = [[0, 1, 4], [2, 0, 1], [5, 3, 0]]
    res = cohens_kappa(table, weights=weights)
    assert_allclose(res.kappa_max, 381 / 421, rtol=1e-13)
    assert res.kappa < res.kappa_max


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
def test_cohens_kappa_max_zero_weights():
    # All-zero weights give an expected disagreement of zero, so both
    # kappa and kappa_max are nan.
    table = [[10, 2, 0], [3, 8, 1], [0, 2, 6]]
    res = cohens_kappa(table, weights=np.zeros((3, 3)))
    assert np.isnan(res.kappa)
    assert np.isnan(res.kappa_max)


@pytest.mark.parametrize("alpha, label", [(0.05, " 90%"), (0.0125, "97.5%")])
def test_kappa_results_alpha(alpha, label):
    # KappaResults uses a given one-sided alpha for the interval, but only
    # set the coverage printed by str for the default alpha, so str raised a
    # KeyError
    from scipy import stats

    from statsmodels.stats.inter_rater import KappaResults

    res = cohens_kappa(table10)
    names = ["kind", "kappa", "kappa_max", "weights", "var_kappa", "var_kappa0"]
    res_alpha = KappaResults(alpha=alpha, **{name: res[name] for name in names})
    half_width = stats.norm.isf(alpha) * np.sqrt(res.var_kappa)
    assert_allclose(res_alpha.kappa_low, res.kappa - half_width, rtol=1e-13)
    assert_allclose(res_alpha.kappa_upp, res.kappa + half_width, rtol=1e-13)
    text = str(res_alpha)
    assert f"{label} Lower Conf Limit      {res_alpha.kappa_low:6.4f}" in text
    assert f"{label} Upper Conf Limit      {res_alpha.kappa_upp:6.4f}" in text


# Krippendorff (2011), "Computing Krippendorff's Alpha-Reliability", section C:
# 12 units (rows) rated by 4 observers (columns), 7 ratings missing.
# https://repository.upenn.edu/asc_papers/43
kripp_data = np.array(
    [
        [1, 1, np.nan, 1],
        [2, 2, 3, 2],
        [3, 3, 3, 3],
        [3, 3, 3, 3],
        [2, 2, 2, 2],
        [1, 2, 3, 4],
        [4, 4, 4, 4],
        [1, 1, 2, 1],
        [2, 2, 2, 2],
        [np.nan, 5, 5, 5],
        [np.nan, np.nan, 1, 1],
        [np.nan, 3, np.nan, np.nan],
    ]
)


def _alpha_from_pairs(data, level):
    # Alpha from its definition, 1 - D_o / D_e, enumerating the ordered pairs
    # of ratings (Krippendorff 2011, section E) instead of building the
    # coincidence matrix.
    units = [row[~np.isnan(row)] for row in np.asarray(data, dtype=float)]
    units = [u for u in units if len(u) >= 2]
    values = np.concatenate(units)
    freq = {v: np.sum(values == v) for v in np.unique(values)}

    def delta2(c, k):
        if level == "nominal":
            return float(c != k)
        if level == "ordinal":
            lo, hi = min(c, k), max(c, k)
            between = sum(f for v, f in freq.items() if lo <= v <= hi)
            return (between - (freq[c] + freq[k]) / 2) ** 2
        if level == "interval":
            return (c - k) ** 2
        return 0.0 if c + k == 0 else ((c - k) / (c + k)) ** 2

    n = len(values)
    # within subjects, each pair is weighted by 1 / (m_u - 1)
    within = sum(
        delta2(u[i], u[j]) / (len(u) - 1)
        for u in units
        for i in range(len(u))
        for j in range(len(u))
        if i != j
    )
    # all pairs of pairable ratings, regardless of subject
    between = sum(
        delta2(values[i], values[j]) for i in range(n) for j in range(n) if i != j
    )
    d_o = within / n
    d_e = between / (n * (n - 1))
    return 1 - d_o / d_e


@pytest.mark.parametrize(
    "level, expected",
    [("nominal", 0.743), ("ordinal", 0.815), ("interval", 0.849), ("ratio", 0.797)],
)
def test_krippendorff_alpha_published(level, expected):
    alpha = krippendorff_alpha(kripp_data, level=level)
    # the published values are rounded to three decimals
    assert_allclose(alpha, expected, atol=5e-4)
    assert_allclose(alpha, _alpha_from_pairs(kripp_data, level), rtol=1e-12)


@pytest.mark.parametrize(
    "level, expected",
    [
        ("nominal", 0.743421052631579),
        ("ordinal", 0.815387503754881),
        ("interval", 0.849107142857143),
        ("ratio", 0.797402774711612),
    ],
)
def test_krippendorff_alpha_irr(level, expected):
    # R 4.5.3, irr 0.85; kripp.alpha expects raters in rows
    # > nmm <- matrix(c(1, 2, 3, 3, 2, 1, 4, 1, 2, NA, NA, NA,
    # +                 1, 2, 3, 3, 2, 2, 4, 1, 2, 5, NA, 3,
    # +                 NA, 3, 3, 3, 2, 3, 4, 2, 2, 5, 1, NA,
    # +                 1, 2, 3, 3, 2, 4, 4, 1, 2, 5, 1, NA), nrow = 4, byrow = TRUE)
    # > format(kripp.alpha(nmm, "nominal")$value, digits = 15)
    alpha = krippendorff_alpha(kripp_data, level=level)
    assert_allclose(alpha, expected, rtol=1e-13)


@pytest.mark.parametrize(
    "level, expected",
    [
        ("nominal", 0.43340982828202856),
        ("ordinal", 0.33585752217398357),
        ("interval", 0.28804962598066008),
        ("ratio", 0.2400102941476886),
    ],
)
def test_krippendorff_alpha_irr_complete(level, expected):
    # irr 0.85 kripp.alpha weights every pair by 1 instead of 1 / (m_u - 1)
    # when the data has no missing value, which is wrong for 3 or more
    # raters. The reference values are computed with one extra subject that
    # has a single rating, which makes irr use 1 / (m_u - 1) and does not
    # change alpha, since that subject has no pair of ratings.
    # R 4.5.3, irr 0.85; the category codes are the leading digits of the
    # labels in irr's diagnoses, which gives the `diagnoses` array above
    # > x <- sapply(diagnoses, function(v) as.integer(substr(as.character(v), 1, 1)))
    # > x <- rbind(x, c(1, NA, NA, NA, NA, NA))
    # > format(kripp.alpha(t(x), "nominal")$value, digits = 17)
    alpha = krippendorff_alpha(diagnoses, level=level)
    assert_allclose(alpha, expected, rtol=1e-13)


def test_krippendorff_alpha_published_fractions():
    # Exact values from the coincidence matrix printed in Krippendorff (2011),
    # section C: the off-diagonal coincidences o_ck (c < k) are
    # o_12 = o_23 = 4/3 and o_13 = o_14 = o_24 = o_34 = 1/3, the margins are
    # n_c = (9, 13, 10, 5, 3) and n = 40.
    # nominal: sum o_ck = 4 and sum n_c n_k = 608
    assert_allclose(krippendorff_alpha(kripp_data), 1 - 39 * 4 / 608, rtol=1e-13)
    # interval: sum o_ck (c - k)**2 = 26 / 3 and sum n_c n_k (c - k)**2 = 2240
    assert_allclose(
        krippendorff_alpha(kripp_data, level="interval"),
        1 - 39 * (26 / 3) / 2240,
        rtol=1e-13,
    )


def _random_ratings(kind, seed):
    # Subjects rated by 2 to 4 raters, about 20% of the ratings missing. The
    # ratings of a subject agree with a common value with probability 0.6.
    rng = np.random.default_rng(seed)
    n_sub, n_rat = rng.integers(5, 15), rng.integers(2, 5)
    if kind == "continuous":
        data = rng.uniform(0, 10, (n_sub, 1)) + rng.uniform(0, 2, (n_sub, n_rat))
    else:
        # zeros are included on purpose, they exercise c + k = 0 for "ratio"
        codes = {
            "consecutive": [0, 1, 2, 3],
            "nonconsecutive": [3, 4, 9, 12],
            "negative": [-5, -2, -1, 4],
        }[kind]
        base = rng.choice(codes, n_sub)
        noise = rng.choice(codes, (n_sub, n_rat))
        data = np.where(rng.random((n_sub, n_rat)) < 0.6, base[:, None], noise)
    data = data.astype(float)
    data[rng.random(data.shape) < 0.2] = np.nan
    return data


_levels = ["nominal", "ordinal", "interval", "ratio"]
_random_cases = (
    [("consecutive", level, seed) for level in _levels for seed in range(5)]
    # codes that are not consecutive integers, so that a difference of the
    # ranks of the codes is not the difference of the codes
    + [("nonconsecutive", level, seed) for level in _levels for seed in range(2)]
    # negative codes are not allowed for the ratio level
    + [("negative", level, seed) for level in _levels[:3] for seed in range(2)]
    # float ratings, almost all of them distinct
    + [("continuous", level, seed) for level in _levels for seed in range(2)]
)


@pytest.mark.parametrize(
    "kind, level, seed",
    _random_cases,
    ids=[f"{kind}-{level}-{seed}" for kind, level, seed in _random_cases],
)
def test_krippendorff_alpha_random_vs_pairs(kind, level, seed):
    data = _random_ratings(kind, seed)
    expected = _alpha_from_pairs(data, level)
    # alpha is undefined without two different pairable ratings, see
    # test_krippendorff_alpha_undefined; the seeds are chosen to avoid it
    assert np.isfinite(expected)
    assert_allclose(krippendorff_alpha(data, level=level), expected, rtol=1e-12)


def test_krippendorff_alpha_fleiss_kappa():
    # Without missing ratings, nominal alpha is a function of Fleiss' kappa,
    # alpha = 1 - (1 - kappa) * (n - 1) / n with n the number of ratings.
    kappa = fleiss_kappa(aggregate_raters(diagnoses)[0])
    n = diagnoses.size
    assert_allclose(
        krippendorff_alpha(diagnoses), 1 - (1 - kappa) * (n - 1) / n, rtol=1e-13
    )


def test_krippendorff_alpha_scotts_pi():
    # two raters: Scott's pi with pooled category proportions
    data = np.array([[0, 0], [0, 1], [1, 1], [2, 2], [2, 1], [1, 1], [0, 0]])
    p_observed = np.mean(data[:, 0] == data[:, 1])
    p_cat = np.bincount(data.ravel()) / data.size
    pi = (p_observed - (p_cat**2).sum()) / (1 - (p_cat**2).sum())
    n = data.size
    assert_allclose(krippendorff_alpha(data), 1 - (1 - pi) * (n - 1) / n, rtol=1e-13)


@pytest.mark.parametrize(
    "level, transform",
    [
        ("nominal", lambda x: 10 - 3 * x),
        ("ordinal", np.exp),
        ("interval", lambda x: 2.5 * x - 7),
        ("ratio", lambda x: 0.4 * x),
    ],
)
def test_krippendorff_alpha_invariance(level, transform):
    # nominal: any relabeling; ordinal: increasing transform; interval:
    # affine transform; ratio: change of unit
    alpha = krippendorff_alpha(kripp_data, level=level)
    assert_allclose(krippendorff_alpha(transform(kripp_data), level=level), alpha)
    # order of subjects and raters does not matter
    shuffled = kripp_data[::-1][:, [2, 0, 3, 1]]
    assert_allclose(krippendorff_alpha(shuffled, level=level), alpha)


def test_krippendorff_alpha_unpairable_subjects_ignored():
    # subjects with fewer than two ratings do not contribute
    extra = np.array([[np.nan, 7, np.nan, np.nan], [np.nan] * 4])
    data = np.vstack([kripp_data, extra])
    assert_allclose(krippendorff_alpha(data), krippendorff_alpha(kripp_data))


def test_krippendorff_alpha_input_types():
    data = [list(row) for row in kripp_data]
    df = pd.DataFrame(kripp_data, columns=list("ABCD"))
    alpha = krippendorff_alpha(kripp_data, level="ordinal")
    assert_allclose(krippendorff_alpha(data, level="ordinal"), alpha)
    assert_allclose(krippendorff_alpha(df, level="ordinal"), alpha)
    assert isinstance(alpha, float)


def test_krippendorff_alpha_perfect_agreement():
    data = np.array([[1, 1, np.nan], [2, 2, 2], [3, np.nan, 3]])
    for level in ["nominal", "ordinal", "interval", "ratio"]:
        assert_equal(krippendorff_alpha(data, level=level), 1.0)


@pytest.mark.parametrize("level", ["nominal", "interval"])
@pytest.mark.parametrize(
    "data",
    [
        # no subject has two ratings
        [[1, np.nan], [np.nan, 2], [3, np.nan]],
        # no rating at all
        [[np.nan, np.nan], [np.nan, np.nan]],
        # all pairable ratings are equal; the single rating 2 is not pairable
        [[1, 1], [1, 1], [2, np.nan]],
    ],
    ids=["no-pairs", "all-missing", "one-value"],
)
def test_krippendorff_alpha_undefined(data, level):
    # alpha is 0 / 0 in the last case, which must not be computed: it would
    # return nan as well, but with a RuntimeWarning
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        alpha = krippendorff_alpha(np.array(data), level=level)
    assert np.isnan(alpha)


def test_krippendorff_alpha_raises():
    with pytest.raises(ValueError, match="2-d array"):
        krippendorff_alpha(np.array([1, 2, 3]))
    # the message comes from array_like, so it is not matched
    with pytest.raises(ValueError):
        krippendorff_alpha(np.ones((2, 2, 2)))
    with pytest.raises(ValueError, match="level"):
        krippendorff_alpha(kripp_data, level="circular")
    with pytest.raises(ValueError, match="inf"):
        krippendorff_alpha(np.array([[1, np.inf], [1, 2]]))
    with pytest.raises(ValueError, match="nonnegative"):
        krippendorff_alpha(np.array([[1, -1], [1, 2]]), level="ratio")


@pytest.mark.parametrize("level", ["nominal", "ordinal", "interval", "ratio"])
def test_krippendorff_alpha_bootstrap_samples(level):
    # each bootstrap value is alpha of the subjects drawn with the same
    # random numbers; the last subject has a single rating and is not drawn
    pairable = kripp_data[:-1]
    res = krippendorff_alpha_bootstrap(kripp_data, level=level, nboot=50, rng=1)
    rng = np.random.default_rng(1)
    expected = [
        krippendorff_alpha(pairable[rng.integers(11, size=11)], level=level)
        for _ in range(50)
    ]
    assert_allclose(res.bootstrap, expected, rtol=1e-12)
    assert_allclose(res.statistic, krippendorff_alpha(kripp_data, level=level))


@pytest.mark.parametrize(
    "level, expected",
    [
        ("nominal", [0.32992540230020334, 0.5340275274974193]),
        ("ordinal", [0.10801219278883319, 0.5650516167388648]),
    ],
)
def test_krippendorff_alpha_bootstrap_scipy(level, expected):
    # reference: scipy.stats.bootstrap 1.18.1 on the row indices of the Fleiss
    # diagnoses data with the statistic krippendorff_alpha(diagnoses[idx]),
    # method="percentile", n_resamples=500 and rng=np.random.default_rng(0),
    # which draws the same rows
    res = krippendorff_alpha_bootstrap(diagnoses, level=level, nboot=500, rng=0)
    assert_allclose([res.ci_low, res.ci_upp], expected, rtol=1e-12)


def test_krippendorff_alpha_bootstrap_interval():
    res = krippendorff_alpha_bootstrap(kripp_data, nboot=500, rng=0)
    assert isinstance(res, KrippendorffAlphaBootstrapResult)
    valid = res.bootstrap[~np.isnan(res.bootstrap)]
    assert res.nboot_valid == valid.size
    assert_allclose(
        [res.ci_low, res.ci_upp], np.quantile(valid, [0.025, 0.975]), rtol=1e-12
    )
    statistic, ci_low, ci_upp = res
    assert ci_low < statistic < ci_upp
    narrow = krippendorff_alpha_bootstrap(kripp_data, nboot=500, alpha=0.5, rng=0)
    assert ci_low <= narrow.ci_low <= narrow.ci_upp <= ci_upp


def test_krippendorff_alpha_bootstrap_reproducible():
    res1 = krippendorff_alpha_bootstrap(kripp_data, nboot=20, rng=3)
    res2 = krippendorff_alpha_bootstrap(
        kripp_data, nboot=20, rng=np.random.default_rng(3)
    )
    assert_equal(res1.bootstrap, res2.bootstrap)


def test_krippendorff_alpha_bootstrap_random_state():
    res = krippendorff_alpha_bootstrap(
        kripp_data, nboot=20, rng=np.random.RandomState(3)
    )
    rs = np.random.RandomState(3)
    expected = [
        krippendorff_alpha(kripp_data[:-1][rs.randint(11, size=11)])
        for _ in range(20)
    ]
    assert_allclose(res.bootstrap, expected, rtol=1e-12)


def test_krippendorff_alpha_bootstrap_undefined_samples():
    # two subjects: a sample of the first subject twice has the single
    # value 1, where alpha is 0 / 0
    data = np.array([[1, 1], [1, 2]])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        res = krippendorff_alpha_bootstrap(data, nboot=200, rng=0)
    undefined = np.isnan(res.bootstrap)
    assert 0 < undefined.sum() < 200
    assert res.nboot_valid == 200 - undefined.sum()
    assert np.isfinite([res.ci_low, res.ci_upp]).all()


@pytest.mark.parametrize(
    "data",
    [[[1, np.nan], [np.nan, 2]], [[1, 1], [1, 1]]],
    ids=["no-pairs", "one-value"],
)
def test_krippendorff_alpha_bootstrap_undefined(data):
    res = krippendorff_alpha_bootstrap(np.array(data), nboot=10, rng=0)
    assert np.isnan([res.statistic, res.ci_low, res.ci_upp]).all()
    assert res.nboot_valid == 0
    assert np.isnan(res.bootstrap).all()


def test_krippendorff_alpha_bootstrap_raises():
    with pytest.raises(ValueError, match="nboot"):
        krippendorff_alpha_bootstrap(kripp_data, nboot=0)
    with pytest.raises(TypeError, match="nboot"):
        krippendorff_alpha_bootstrap(kripp_data, nboot=2.5)
    for alpha in (0, 1, 1.5):
        with pytest.raises(ValueError, match="alpha"):
            krippendorff_alpha_bootstrap(kripp_data, alpha=alpha)
    with pytest.raises(TypeError, match="alpha"):
        krippendorff_alpha_bootstrap(kripp_data, alpha="0.05")
    with pytest.raises(ValueError, match="level"):
        krippendorff_alpha_bootstrap(kripp_data, level="circular")
    with pytest.raises(ValueError, match="nonnegative"):
        krippendorff_alpha_bootstrap(np.array([[1, -1], [1, 2]]), level="ratio")


class _FirstSubjectOnly(np.random.RandomState):
    # draws the first subject every time
    def randint(self, low, size=None):
        return np.zeros(size, dtype=np.int64)


def test_krippendorff_alpha_bootstrap_no_valid_sample():
    # alpha of the two subjects is 1, but every sample consists of the first
    # subject only and has the single value 1
    res = krippendorff_alpha_bootstrap(
        np.array([[1, 1], [2, 2]]), nboot=5, rng=_FirstSubjectOnly(0)
    )
    assert_allclose(res.statistic, 1.0)
    assert res.nboot_valid == 0
    assert np.isnan([res.ci_low, res.ci_upp]).all()


@pytest.mark.parametrize(
    "table",
    [
        np.array([[10.0], [3], [1]]),
        np.array([[10, 3, 1]]),
        [[0], [3], [1]],
        pd.crosstab(pd.Series(list("aaabbbccc")), pd.Series(list("bbbbbbbbb"))),
    ],
    ids=["column", "row", "list", "crosstab"],
)
def test_cohens_kappa_single_row_or_column_warns(table):
    with pytest.warns(FutureWarning, match="single row or column"):
        kappa = cohens_kappa(table, return_results=False)
    assert kappa == 0
    # the square table with the unused category of the constant rater
    counts = np.asarray(table)
    counts = counts.ravel()
    square = np.zeros((3, 3))
    square[:, 1] = counts
    assert_allclose(cohens_kappa(square, return_results=False), kappa, atol=1e-15)


@pytest.mark.parametrize(
    "table, kwds",
    [
        ([[10], [3]], {}),
        ([[10], [3]], {"return_results": False, "wt": "linear"}),
        ([[10], [3]], {"return_results": False, "weights": [0, 1]}),
        # both raters used only one category, kappa may be 0 / 0
        ([[10], [0]], {"return_results": False}),
        ([[10], [-3]], {"return_results": False}),
        ([[10], [np.nan]], {"return_results": False}),
        ([[10, 3], [3, 2], [1, 1]], {"return_results": False}),
    ],
)
def test_cohens_kappa_single_column_still_raises(table, kwds):
    with pytest.raises(ValueError, match="square 2-d array"):
        cohens_kappa(table, **kwds)
