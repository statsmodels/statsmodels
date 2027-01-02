"""
Tests for contingency table analyses.
"""
from statsmodels.compat.python import PYTHON_IMPL_WASM

from contextlib import contextmanager, nullcontext
from math import erfc, sqrt
import os
from pathlib import Path
import subprocess
import sys
import warnings

import numpy as np
from numpy.testing import assert_allclose, assert_equal
import pandas as pd
import pytest
from scipy import stats

import statsmodels.api as sm
import statsmodels.stats.contingency_tables as ctab
from statsmodels.tools._testing import is_python_float
from statsmodels.tools.sm_exceptions import SingularMatrixWarning
from statsmodels.tools.testing import warns_or_none

cur_dir = Path(__file__).resolve().parent
fname = "contingency_table_r_results.csv"
fpath = Path(cur_dir).joinpath("results", fname)
r_results = pd.read_csv(fpath)


tables = [None, None, None]

tables[0] = np.asarray([[23, 15], [19, 31]])

tables[1] = np.asarray(
    [[144, 33, 84, 126], [2, 4, 14, 29], [0, 2, 6, 25], [0, 0, 1, 5]]
)

tables[2] = np.asarray([[20, 10, 5], [3, 30, 15], [0, 5, 40]])


def test_homogeneity():

    for k, table in enumerate(tables):
        st = sm.stats.SquareTable(table, shift_zeros=False)
        hm = st.homogeneity()
        assert_allclose(hm.statistic, r_results.loc[k, "homog_stat"])
        assert_allclose(hm.df, r_results.loc[k, "homog_df"])

        # Test Bhapkar via its relationship to Stuart_Maxwell.
        hmb = st.homogeneity(method="bhapkar")
        assert_allclose(hmb.statistic, hm.statistic / (1 - hm.statistic / table.sum()))


@pytest.mark.parametrize("method", ["stuart_maxwell", "bhapkar"])
def test_homogeneity_one_category(method):
    # the margins of a 1 x 1 table are equal, nothing can be tested
    hm = ctab.SquareTable(np.array([[5]])).homogeneity(method)
    assert_equal((hm.statistic, hm.pvalue, hm.df), (0, 1, 0))


@pytest.mark.skipif(PYTHON_IMPL_WASM, reason="no LinAlgError for singular matrices")
@pytest.mark.parametrize("method", ["stuart_maxwell", "bhapkar"])
def test_homogeneity_singular(method):
    # without off-diagonal counts the covariance matrix of the differences
    # between the margins is zero
    st = ctab.SquareTable(np.diag([5, 6, 7]), shift_zeros=False)
    with pytest.warns(SingularMatrixWarning, match="Unable to invert"):
        hm = st.homogeneity(method)
    assert np.isnan(hm.statistic)
    assert np.isnan(hm.pvalue)
    assert_equal(hm.df, 2)


def test_SquareTable_from_data():

    rs = np.random.RandomState(434)
    df = pd.DataFrame(index=range(100), columns=["v1", "v2"])
    df["v1"] = rs.randint(0, 5, 100)
    df["v2"] = rs.randint(0, 5, 100)
    table = pd.crosstab(df["v1"], df["v2"])

    rslt1 = ctab.SquareTable(table)
    rslt2 = ctab.SquareTable.from_data(df)
    rslt3 = ctab.SquareTable(np.asarray(table))

    assert_equal(rslt1.summary().as_text(), rslt2.summary().as_text())

    assert_equal(rslt2.summary().as_text(), rslt3.summary().as_text())

    s = str(rslt1)
    assert_equal(s.startswith("A 5x5 contingency table with counts:"), True)
    assert_equal(rslt1.table[0, 0], 8.0)


def test_SquareTable_nonsquare():

    tab = [[1, 0, 3], [2, 1, 4], [3, 0, 5]]
    df = pd.DataFrame(tab, index=[0, 1, 3], columns=[0, 2, 3])

    df2 = ctab.SquareTable(df, shift_zeros=False)

    e = np.asarray(
        [[1, 0, 0, 3], [2, 0, 1, 4], [0, 0, 0, 0], [3, 0, 0, 5]], dtype=np.float64
    )

    assert_equal(e, df2.table)


def test_SquareTable_nonsquare_ndarray():
    # only a DataFrame is made square, the categories of an ndarray are unknown
    with pytest.raises(ValueError, match="table must be square"):
        ctab.SquareTable(np.ones((2, 3)))


def test_SquareTable_nonsquare_sorted_labels():
    # labels that can be sorted are sorted
    df = pd.DataFrame([[1, 2], [3, 4]], index=["c", "a"], columns=["b", "a"])
    tab = ctab.SquareTable(df, shift_zeros=False)
    assert list(tab.table_orig.index) == ["a", "b", "c"]
    assert list(tab.table_orig.columns) == ["a", "b", "c"]
    assert_equal(tab.table, [[4, 3, 0], [0, 0, 0], [2, 1, 0]])


def test_SquareTable_unsortable_labels():
    # the union of string and integer labels could not be sorted and raised
    # a TypeError, with a message that depended on the hash seed
    tab = ctab.SquareTable(pd.DataFrame(np.eye(3), index=list("abc")), False)
    labels = ["a", "b", "c", 0, 1, 2]
    assert list(tab.table_orig.index) == labels
    assert list(tab.table_orig.columns) == labels
    expected = np.zeros((6, 6))
    expected[[0, 1, 2], [3, 4, 5]] = 1
    assert_equal(tab.table, expected)
    # the row labels, then the column labels that are not row labels
    df = pd.DataFrame(np.ones((2, 3)), index=["b", 1], columns=[2, "b", "a"])
    tab = ctab.SquareTable(df, shift_zeros=False)
    assert list(tab.table_orig.index) == ["b", 1, 2, "a"]
    assert list(tab.table_orig.columns) == ["b", 1, 2, "a"]


def test_Table2x2_mcnemar_unsortable_labels():
    # the columns are put in the order of the row labels
    df = pd.DataFrame([[5, 3], [2, 7]], index=["a", 1], columns=[1, "a"])
    table = np.array([[3, 5], [7, 2]])
    assert_allclose(
        ctab.Table2x2(df).oddsratio, ctab.Table2x2(table).oddsratio, rtol=1e-14
    )
    res, expected = ctab.mcnemar(df), ctab.mcnemar(table)
    assert_allclose(
        [res.statistic, res.pvalue], [expected.statistic, expected.pvalue], rtol=1e-14
    )


UNSORTABLE_LABELS = """
import numpy as np
import pandas as pd
import statsmodels.stats.contingency_tables as ctab

df = pd.DataFrame(np.eye(3), index=list("abc"), columns=[0, "b", 2])
print(list(ctab.SquareTable(df).table_orig.index))
"""


@pytest.mark.skipif(PYTHON_IMPL_WASM, reason="no subprocesses in Pyodide")
def test_SquareTable_unsortable_labels_hash_seed():
    # the order of the labels does not depend on the hashes of strings
    printed = []
    for seed in ["0", "1"]:
        proc = subprocess.run(
            [sys.executable, "-c", UNSORTABLE_LABELS],
            env={**os.environ, "PYTHONHASHSEED": seed},
            capture_output=True,
            timeout=300,
            check=False,
        )
        assert proc.returncode == 0, proc.stderr.decode()
        printed.append(proc.stdout.decode().strip().splitlines()[-1])
    assert printed == ["['a', 'b', 'c', 0, 2]"] * 2


def test_cumulative_odds():

    table = [[1, 2, 3], [4, 5, 6], [7, 8, 9]]
    table = np.asarray(table)
    tbl_obj = ctab.Table(table)

    cum_odds = tbl_obj.cumulative_oddsratios
    assert_allclose(cum_odds[0, 0], 28 / float(5 * 11))
    assert_allclose(cum_odds[0, 1], (3 * 15) / float(3 * 24), atol=1e-5, rtol=1e-5)
    assert_allclose(
        np.log(cum_odds), tbl_obj.cumulative_log_oddsratios, atol=1e-5, rtol=1e-5
    )


def test_local_odds():

    table = [[1, 2, 3], [4, 5, 6], [7, 8, 9]]
    table = np.asarray(table)
    tbl_obj = ctab.Table(table)

    loc_odds = tbl_obj.local_oddsratios
    assert_allclose(loc_odds[0, 0], 5 / 8.0)
    assert_allclose(loc_odds[0, 1], 12 / float(15), atol=1e-5, rtol=1e-5)
    assert_allclose(
        np.log(loc_odds), tbl_obj.local_log_oddsratios, atol=1e-5, rtol=1e-5
    )


def test_table_dataframe_labels():
    # The estimates of a DataFrame table keep its labels. Closed forms:
    # local log odds ratio log(a d / (b c)) of the 2x2 table of adjacent
    # cells, cumulative log odds ratio of the table collapsed below and to the
    # right of a cell
    table = np.array([[1, 2, 3], [4, 5, 6], [7, 8, 10]])
    index, columns = ["a", "b", "c"], ["x", "y", "z"]
    tab = ctab.Table(pd.DataFrame(table, index=index, columns=columns))
    n = table.sum()

    row, col = tab.marginal_probabilities
    assert_allclose(row, table.sum(1) / n, rtol=1e-14)
    assert_allclose(col, table.sum(0) / n, rtol=1e-14)
    assert_equal(list(row.index), index)
    assert_equal(list(col.index), columns)

    probs = tab.independence_probabilities
    expected = np.outer(table.sum(1), table.sum(0)) / n**2
    assert_allclose(probs, expected, rtol=1e-14)
    assert_equal(list(probs.index), index)
    assert_equal(list(probs.columns), columns)

    for name, value in [
        ("local_log_oddsratios", np.log(1 * 5 / (2 * 4))),
        ("cumulative_log_oddsratios", np.log(1 * 29 / ((2 + 3) * (4 + 7)))),
    ]:
        lor = getattr(tab, name)
        assert isinstance(lor, pd.DataFrame)
        assert_equal(list(lor.index), index)
        assert_equal(list(lor.columns), columns)
        assert_allclose(lor.loc["a", "x"], value, rtol=1e-14)
        # odds ratios are only defined for the cells that are not in the last
        # row or column
        assert lor.iloc[-1].isna().all()
        assert lor.iloc[:, -1].isna().all()


def test_shifting():

    t = np.zeros((3, 4), dtype=np.float64)
    result = np.full((3, 4), 0.5)
    assert_equal(ctab.Table(t, shift_zeros=False).table, t)
    assert_equal(ctab.Table(t, shift_zeros=True).table, result)

    t = np.asarray([[0, 1, 2], [3, 0, 4], [5, 6, 0]], dtype=np.float64)
    r = np.asarray([[0.5, 1, 2], [3, 0.5, 4], [5, 6, 0.5]], dtype=np.float64)
    original = t.copy()
    assert_equal(ctab.Table(t).table, r)
    assert_equal(ctab.Table(t, shift_zeros=True).table, r)
    assert_equal(t, original)


@pytest.mark.parametrize("cls", [ctab.Table, ctab.SquareTable, ctab.Table2x2])
@pytest.mark.parametrize("kind", ["ndarray", "readonly", "dataframe"])
def test_shifting_does_not_change_input(cls, kind):
    values = np.array([[0.0, 3.0], [5.0, 7.0]])
    shifted = np.array([[0.5, 3.0], [5.0, 7.0]])
    if kind == "dataframe":
        # The same labels for the rows and columns, which SquareTable needs
        table = pd.DataFrame(values.copy(), index=["a", "b"], columns=["a", "b"])
        original = table.copy()
    else:
        table = values.copy()
        # A read-only array must not be written to either
        table.flags.writeable = kind != "readonly"
        original = table.copy()
    assert_equal(cls(table, shift_zeros=True).table, shifted)
    if kind == "dataframe":
        pd.testing.assert_frame_equal(table, original)
    else:
        assert_equal(table, original)
    # A table without a zero cell is not changed
    assert_equal(cls(shifted, shift_zeros=True).table, shifted)


def test_stratified_table_cube():
    # Test that we can pass a rank 3 ndarray or a list of rank 2
    # ndarrays to StratifiedTable and get the same results.

    tab1 = [[[8, 9], [6, 7]], [[4, 9], [5, 5]], [[8, 8], [9, 11]]]
    tab2 = np.asarray(tab1).T

    ct1 = ctab.StratifiedTable(tab1)
    ct2 = ctab.StratifiedTable(tab2)

    assert_allclose(ct1.oddsratio_pooled, ct2.oddsratio_pooled)
    assert_allclose(ct1.logodds_pooled, ct2.logodds_pooled)


@pytest.mark.parametrize(
    "tables, match",
    [
        (np.ones((2, 3, 4)), "If an ndarray, argument must be 2x2xn"),
        (np.ones((2, 2)), "If an ndarray, argument must be 2x2xn"),
        ([np.ones((2, 2)), np.ones((2, 3))], "all of its elements should be 2x2"),
    ],
)
def test_stratified_table_not_2x2(tables, match):
    with pytest.raises(ValueError, match=match):
        ctab.StratifiedTable(tables)


def test_resids():

    # CHD x serum data
    table = [[12, 8, 31, 41], [307, 246, 439, 245]]

    # These results come from SAS
    fit = [[22.083, 17.583, 32.536, 19.798], [296.92, 236.42, 437.46, 266.2]]
    c2 = [[4.6037, 5.223, 0.0725, 22.704], [0.3424, 0.3885, 0.0054, 1.6886]]

    # These are regression tests
    pr = np.array(
        [
            [-2.14562121, -2.28538719, -0.26923882, 4.76491690],
            [+0.58514314, 0.62325942, 0.07342547, -1.29946443],
        ]
    )
    sr = np.array(
        [
            [-2.55112945, -2.6338782, -0.34712127, 5.57510830],
            [+2.55112945, 2.6338782, 0.34712127, -5.57510830],
        ]
    )

    tab = ctab.Table(table)
    assert_allclose(tab.fittedvalues, fit, atol=1e-4, rtol=1e-4)
    assert_allclose(tab.chi2_contribs, c2, atol=1e-4, rtol=1e-4)
    assert_allclose(tab.resid_pearson, pr, atol=1e-4, rtol=1e-4)
    assert_allclose(tab.standardized_resids, sr, atol=1e-4, rtol=1e-4)


def test_ordinal_association():

    for k, table in enumerate(tables):

        row_scores = 1 + np.arange(table.shape[0])
        col_scores = 1 + np.arange(table.shape[1])

        # First set of scores
        rslt = ctab.Table(table, shift_zeros=False).test_ordinal_association(
            row_scores, col_scores
        )
        assert_allclose(rslt.statistic, r_results.loc[k, "lbl_stat"])
        assert_allclose(rslt.null_mean, r_results.loc[k, "lbl_expval"])
        assert_allclose(rslt.null_sd**2, r_results.loc[k, "lbl_var"])
        assert_allclose(
            rslt.zscore**2, r_results.loc[k, "lbl_chi2"], rtol=1e-5, atol=1e-5
        )
        assert_allclose(
            rslt.pvalue, r_results.loc[k, "lbl_pvalue"], rtol=1e-5, atol=1e-5
        )

        # Second set of scores
        rslt = ctab.Table(table, shift_zeros=False).test_ordinal_association(
            row_scores, col_scores**2
        )
        assert_allclose(rslt.statistic, r_results.loc[k, "lbl2_stat"])
        assert_allclose(rslt.null_mean, r_results.loc[k, "lbl2_expval"])
        assert_allclose(rslt.null_sd**2, r_results.loc[k, "lbl2_var"])
        assert_allclose(rslt.zscore**2, r_results.loc[k, "lbl2_chi2"])
        assert_allclose(
            rslt.pvalue, r_results.loc[k, "lbl2_pvalue"], rtol=1e-5, atol=1e-5
        )


def test_ordinal_association_default_scores():
    # The default scores are 0, 1, 2, ... The squared z-score of the linear by
    # linear test is (n - 1) r**2, where r is the correlation between the row
    # and the column scores of the n observations (Agresti). In R, with the
    # observations expanded from the table,
    # (n - 1) * cor(row_score, col_score)^2 = 60.206171406894512
    tab = ctab.Table(tables[2], shift_zeros=False)
    rslt = tab.test_ordinal_association()
    assert_allclose(rslt.zscore**2, 60.206171406894512, rtol=1e-12)
    assert rslt.zscore > 0
    rslt1 = tab.test_ordinal_association(np.arange(3), np.arange(3))
    assert_allclose(rslt.statistic, rslt1.statistic, rtol=1e-14)
    assert_allclose(rslt.pvalue, rslt1.pvalue, rtol=1e-12)


@pytest.mark.parametrize(
    "kwds, name",
    [({"row_scores": np.arange(2)}, "row_scores"), ({"col_scores": np.arange(4)}, "col_scores")],
)
def test_ordinal_association_scores_length(kwds, name):
    tab = ctab.Table(tables[2])
    with pytest.raises(ValueError, match=f"The length of `{name}` must match"):
        tab.test_ordinal_association(**kwds)


def test_chi2_association():

    rs = np.random.RandomState(8743)

    table = rs.randint(10, 30, size=(4, 4))

    from scipy.stats import chi2_contingency

    rslt_scipy = chi2_contingency(table)

    b = ctab.Table(table).test_nominal_association()

    assert_allclose(b.statistic, rslt_scipy[0])
    assert_allclose(b.pvalue, rslt_scipy[1])


def test_bunch_str():
    # one line per result, sorted by name, the names padded to the longest
    b = ctab.Table(tables[2]).test_nominal_association()
    assert_equal(
        str(b).split("\n"),
        [
            f"df          {b.df}",
            f"pvalue      {b.pvalue}",
            f"statistic   {b.statistic}",
        ],
    )
    assert_equal(repr(b), "<bunch containing results, print to see contents>")


def test_symmetry():

    for k, table in enumerate(tables):
        st = sm.stats.SquareTable(table, shift_zeros=False)
        b = st.symmetry()
        assert_allclose(b.statistic, r_results.loc[k, "bowker_stat"])
        assert_equal(b.df, r_results.loc[k, "bowker_df"])
        assert_allclose(b.pvalue, r_results.loc[k, "bowker_pvalue"])


def test_symmetry_invalid_method():
    with pytest.raises(ValueError, match="must be 'bowker'"):
        ctab.SquareTable(tables[2]).symmetry(method="mcnemar")


def test_mcnemar():

    # Use chi^2 without continuity correction
    b1 = ctab.mcnemar(tables[0], exact=False, correction=False)

    st = sm.stats.SquareTable(tables[0])
    b2 = st.homogeneity()
    assert_allclose(b1.statistic, b2.statistic)
    assert_equal(b2.df, 1)

    # Use chi^2 with continuity correction
    b3 = ctab.mcnemar(tables[0], exact=False, correction=True)
    assert_allclose(b3.pvalue, r_results.loc[0, "homog_cont_p"])

    # Use binomial reference distribution
    b4 = ctab.mcnemar(tables[0], exact=True)
    assert_allclose(b4.pvalue, r_results.loc[0, "homog_binom_p"])


@pytest.mark.parametrize("correction", [True, False])
@pytest.mark.parametrize("n_discordant", [1, 4])
def test_mcnemar_correction_equal_counts(n_discordant, correction):
    # The continuity correction made the statistic 1 / (n1 + n2) for equal
    # off-diagonal counts. R's mcnemar.test does not correct them:
    # mcnemar.test(matrix(c(5, b, b, 5), 2)) gives a statistic of 0 and a
    # p-value of 1 for b = 1 and b = 4, with and without correct = FALSE.
    table = np.array([[5, n_discordant], [n_discordant, 5]])
    res = ctab.mcnemar(table, exact=False, correction=correction)
    assert_equal(res.statistic, 0)
    assert_equal(res.pvalue, 1)


@pytest.mark.parametrize("correction", [True, False])
def test_mcnemar_no_discordant_pairs(correction):
    # mcnemar.test(matrix(c(5, 0, 0, 5), 2)) gives NaN for the statistic and
    # the p-value, 0 / 0, with and without correct = FALSE.
    table = np.array([[5, 0], [0, 5]])
    with np.errstate(invalid="ignore"):
        res = ctab.mcnemar(table, exact=False, correction=correction)
    assert np.isnan(res.statistic)
    assert np.isnan(res.pvalue)
    # The exact test has nothing to reject
    res = ctab.mcnemar(table, exact=True)
    assert_equal(res.statistic, 0)
    assert_equal(res.pvalue, 1)


def test_mcnemar_correction_unequal_counts():
    # The correction is still used if the counts differ,
    # mcnemar.test(matrix(c(5, 1, 4, 5), 2)) gives a statistic of 0.8 and a
    # p-value of 0.37109336952269761
    table = np.array([[5, 4], [1, 5]])
    res = ctab.mcnemar(table, exact=False)
    assert_allclose(res.statistic, 0.8, rtol=1e-14)
    assert_allclose(res.pvalue, 0.37109336952269761, rtol=1e-12)
    res = ctab.mcnemar(table, exact=False, correction=False)
    assert_allclose(res.statistic, 9 / 5, rtol=1e-14)


def test_mcnemar_exact_non_integer():
    table = np.array([[5, 2.5], [3, 5]])
    with pytest.raises(ValueError, match="exact can only be used with tables"):
        ctab.mcnemar(table)
    # the chi-square test does not need integers, (3 - 2.5)**2 / (3 + 2.5)
    res = ctab.mcnemar(table, exact=False, correction=False)
    assert_allclose(res.statistic, 0.25 / 5.5, rtol=1e-14)


def test_mcnemar_non_2x2():
    # GH#9485: mcnemar only uses the [0, 1] and [1, 0] cells, so a table
    # that is not 2x2 must raise instead of silently ignoring the rest.
    table = np.asarray([[10, 5, 1], [3, 12, 2], [4, 6, 20]])
    with pytest.raises(ValueError, match="2x2"):
        ctab.mcnemar(table)
    with pytest.raises(ValueError, match="2x2"):
        ctab.mcnemar(table, exact=False)

    table_3d = np.ones((2, 2, 2))
    with pytest.raises(ValueError, match="table must have"):
        ctab.mcnemar(table_3d)

    # A genuine 2x2 table must still work.
    b = ctab.mcnemar(tables[0], exact=False, correction=False)
    assert np.isfinite(b.statistic)


@pytest.mark.parametrize(
    "positions",
    [(0, 1, 2), (1, 0, 2), (2, 0, 1), (0, 2, 1), (3, 1, 0), (1, 3, 2)],
    ids=lambda p: "-".join(map(str, p)),
)
@pytest.mark.parametrize("convert", [np.asarray, list, pd.DataFrame])
def test_from_data_stratified_column_positions(positions, convert):
    # The tables of the stratified data of test_from_data_stratified must not
    # depend on the columns that hold the variables. With an ndarray, only
    # the positions 0, 1, 2 worked. (1, 0, 2) gave the transposed tables
    # without an error, others raised or used the wrong columns.
    var1 = [1, 1, 1, 0, 1, 0, 1, 0]
    var2 = [0, 1, 0, 1, 0, 1, 0, 0]
    strata = [0, 0, 0, 0, 1, 1, 1, 1]
    e = np.asarray([[[0, 1], [1, 1]], [[2, 2], [1, 0]]])
    data = np.full((8, 4), 7)  # the column that is not used is constant
    for pos, values in zip(positions, [var1, var2, strata], strict=True):
        data[:, pos] = values
    data = convert(data.tolist() if convert is list else data)
    tab = ctab.StratifiedTable.from_data(*positions, data)
    assert_equal(tab.table, e)


def test_from_data_stratified():

    df = pd.DataFrame(
        [[1, 1, 1, 0, 1, 0, 1, 0], [0, 1, 0, 1, 0, 1, 0, 0], [0, 0, 0, 0, 1, 1, 1, 1]]
    ).T
    e = np.asarray([[[0, 1], [1, 1]], [[2, 2], [1, 0]]])

    # Test pandas
    tab1 = ctab.StratifiedTable.from_data(0, 1, 2, df)
    assert_equal(tab1.table, e)

    # Test ndarray
    tab1 = ctab.StratifiedTable.from_data(0, 1, 2, np.asarray(df))
    assert_equal(tab1.table, e)


def test_from_data_stratified_invalid_stratum():
    # a takes a single value in the second stratum
    df = pd.DataFrame(
        {"a": [0, 1, 0, 1, 0, 0], "b": [0, 0, 1, 1, 0, 1], "s": [0, 0, 0, 0, 1, 1]}
    )
    with pytest.raises(ValueError, match="Invalid table dimensions"):
        ctab.StratifiedTable.from_data("a", "b", "s", df)


def test_from_data_2x2():

    df = pd.DataFrame([[1, 1, 1, 0, 1, 0, 1, 0], [0, 1, 0, 1, 0, 1, 0, 0]]).T
    e = np.asarray([[1, 2], [4, 1]])

    # Test pandas
    tab1 = ctab.Table2x2.from_data(df, shift_zeros=False)
    assert_equal(tab1.table, e)

    # Test ndarray
    tab1 = ctab.Table2x2.from_data(np.asarray(df), shift_zeros=False)
    assert_equal(tab1.table, e)


@pytest.mark.parametrize("as_frame", [False, True])
def test_from_data_table(as_frame):
    # counts of the pairs of values in the first two columns, by hand
    data = np.array([[0, 0, 9], [0, 1, 9], [1, 0, 9], [1, 1, 9], [1, 1, 9], [2, 1, 9]])
    data = pd.DataFrame(data) if as_frame else data
    tab = ctab.Table.from_data(data, shift_zeros=False)
    assert_equal(tab.table, [[1, 1], [1, 2], [0, 1]])


@pytest.mark.parametrize("table", [np.ones((3, 3)), np.ones(4), np.ones((2, 2, 2))])
def test_table2x2_not_2x2(table):
    with pytest.raises(ValueError, match="Table2x2 takes a 2x2 table"):
        ctab.Table2x2(table)


def test_cochranq():
    # library(CVST)
    # table1 = matrix(c(1, 0, 1, 1,
    #                   0, 1, 1, 1,
    #                   1, 1, 1, 0,
    #                   0, 1, 0, 0,
    #                   0, 1, 0, 0,
    #                   1, 0, 1, 0,
    #                   0, 1, 0, 0,
    #                   1, 1, 1, 1,
    #                   0, 1, 0, 0), ncol=4, byrow=TRUE)
    # rslt1 = cochranq.test(table1)
    # table2 = matrix(c(0, 0, 1, 1, 0,
    #                   0, 1, 0, 1, 0,
    #                   0, 1, 1, 0, 1,
    #                   1, 0, 0, 0, 1,
    #                   1, 1, 0, 0, 0,
    #                   1, 0, 1, 0, 0,
    #                   0, 1, 0, 0, 0,
    #                   0, 0, 1, 1, 0,
    #                   0, 0, 0, 0, 0), ncol=5, byrow=TRUE)
    # rslt2 = cochranq.test(table2)

    table = [
        [1, 0, 1, 1],
        [0, 1, 1, 1],
        [1, 1, 1, 0],
        [0, 1, 0, 0],
        [0, 1, 0, 0],
        [1, 0, 1, 0],
        [0, 1, 0, 0],
        [1, 1, 1, 1],
        [0, 1, 0, 0],
    ]
    table = np.asarray(table)

    stat, pvalue, df = ctab.cochrans_q(table)
    assert_allclose(stat, 4.2)
    assert_allclose(df, 3)

    table = [
        [0, 0, 1, 1, 0],
        [0, 1, 0, 1, 0],
        [0, 1, 1, 0, 1],
        [1, 0, 0, 0, 1],
        [1, 1, 0, 0, 0],
        [1, 0, 1, 0, 0],
        [0, 1, 0, 0, 0],
        [0, 0, 1, 1, 0],
        [0, 0, 0, 0, 0],
    ]
    table = np.asarray(table)

    stat, pvalue, df = ctab.cochrans_q(table)
    assert_allclose(stat, 1.2174, rtol=1e-4)
    assert_allclose(df, 4)

    # Cochran's q and Mcnemar are equivalent for 2x2 tables
    data = table[:, 0:2]
    xtab = np.asarray(pd.crosstab(data[:, 0], data[:, 1]))
    b1 = ctab.cochrans_q(data)
    b2 = ctab.mcnemar(xtab, exact=False, correction=False)
    assert_allclose(b1.statistic, b2.statistic)
    assert_allclose(b1.pvalue, b2.pvalue)

    # The single result supports both attribute access and unpacking
    assert isinstance(b1, ctab.CochransQResult)
    assert_equal(len(b1), 3)
    assert_allclose(tuple(b1), (b1.statistic, b1.pvalue, b1.df))
    assert_equal(b1.df, 1)


@pytest.mark.parametrize(
    "data",
    [[[1], [0], [1], [1]], np.ones((4, 1)), np.empty((4, 0))],
    ids=["list-1-column", "1-column", "0-columns"],
)
def test_cochrans_q_fewer_than_two_columns_raises(data):
    # The test compares k >= 2 proportions. One column gave a statistic of
    # 0 / 0 = nan with a RuntimeWarning, no column an IndexError.
    with pytest.raises(ValueError, match=r"at least 2 columns, got [01]"):
        ctab.cochrans_q(data)


def test_cochrans_q_return_object_deprecated():
    # return_object no longer changes the result, but still warns
    rs = np.random.RandomState(12345)
    data = rs.randint(0, 2, size=(30, 4))

    expected = ctab.cochrans_q(data)
    for value in (True, False):
        with pytest.warns(FutureWarning, match="return_object"):
            res = ctab.cochrans_q(data, return_object=value)
        assert_equal(res, expected)


@contextmanager
def expect_breslow_day_warnings(expected):
    # The Breslow-Day statistic of a table with zero cells divides by zero.
    if not expected:
        yield
        return
    with (
        warns_or_none(RuntimeWarning, match="divide by zero encountered in divide"),
        warns_or_none(RuntimeWarning, match="invalid value encountered in add"),
        warns_or_none(RuntimeWarning, match="invalid value encountered in divide"),
    ):
        yield


class CheckStratifiedMixin:
    # True if the tables have zero cells so that summary() warns
    zero_cells = False

    @classmethod
    def initialize(cls, tables, use_arr=False):
        tables1 = tables if not use_arr else np.dstack(tables)
        cls.rslt = ctab.StratifiedTable(tables1)
        cls.rslt_0 = ctab.StratifiedTable(tables, shift_zeros=True)
        tables_pandas = [pd.DataFrame(x) for x in tables]
        cls.rslt_pandas = ctab.StratifiedTable(tables_pandas)

    def test_oddsratio_pooled(self):
        if not hasattr(self, "oddsratio_pooled"):
            pytest.skip("Not applicable to this test case")
        assert_allclose(
            self.rslt.oddsratio_pooled, self.oddsratio_pooled, rtol=1e-4
        )

    def test_logodds_pooled(self):
        if not hasattr(self, "logodds_pooled"):
            pytest.skip("Not applicable to this test case")
        assert_allclose(
            self.rslt.logodds_pooled, self.logodds_pooled, rtol=1e-4
        )

    def test_null_odds(self):
        if not hasattr(self, "mh_stat"):
            pytest.skip("Not applicable to this test case")
        correction = getattr(self, "mh_correction", True)
        rslt = self.rslt.test_null_odds(correction=correction)
        assert_allclose(rslt.statistic, self.mh_stat, rtol=1e-4)
        assert_allclose(rslt.pvalue, self.mh_pvalue, rtol=1e-4)

    def test_oddsratio_pooled_confint(self):
        if not hasattr(self, "or_lcb"):
            pytest.skip("Not applicable to this test case")
        lcb, ucb = self.rslt.oddsratio_pooled_confint()
        assert_allclose(lcb, self.or_lcb, rtol=1e-4)
        assert_allclose(ucb, self.or_ucb, rtol=1e-4)

    def test_logodds_pooled_confint(self):
        if not hasattr(self, "or_lcb"):
            pytest.skip("Not applicable to this test case")
        lcb, ucb = self.rslt.logodds_pooled_confint()
        assert_allclose(lcb, np.log(self.or_lcb), rtol=1e-4)
        assert_allclose(ucb, np.log(self.or_ucb), rtol=1e-4)

    def test_equal_odds(self):
        if not hasattr(self, "or_homog"):
            pytest.skip("Not applicable to this test case")
        rslt = self.rslt.test_equal_odds(adjust=False)
        assert_allclose(rslt.statistic, self.or_homog, rtol=1e-4)
        assert_allclose(rslt.pvalue, self.or_homog_p, rtol=1e-4)

    def test_equal_odds_adj(self):
        if not hasattr(self, "or_homog_adj"):
            pytest.skip("Not applicable to this test case")
        rslt = self.rslt.test_equal_odds(adjust=True)
        assert_allclose(rslt.statistic, self.or_homog_adj, rtol=1e-4)
        assert_allclose(rslt.pvalue, self.or_homog_adj_p, rtol=1e-4)

    def test_riskratio_pooled(self):
        if not hasattr(self, "riskratio_pooled"):
            pytest.skip("Not applicable to this test case")
        assert_allclose(
            self.rslt.riskratio_pooled, self.riskratio_pooled, rtol=1e-4
        )

    def test_logriskratio_pooled(self):
        if not hasattr(self, "logriskratio_pooled"):
            pytest.skip("Not applicable to this test case")
        assert_allclose(
            self.rslt.logriskratio_pooled, self.logriskratio_pooled, rtol=1e-4
        )

    def test_riskratio_pooled_confint(self):
        if not hasattr(self, "rr_lcb"):
            pytest.skip("Not applicable to this test case")
        lcb, ucb = self.rslt.riskratio_pooled_confint()
        assert_allclose(lcb, self.rr_lcb, rtol=1e-4)
        assert_allclose(ucb, self.rr_ucb, rtol=1e-4)

    def test_logriskratio_pooled_confint(self):
        if not hasattr(self, "rr_lcb"):
            pytest.skip("Not applicable to this test case")
        lcb, ucb = self.rslt.logriskratio_pooled_confint()
        assert_allclose(lcb, np.log(self.rr_lcb), rtol=1e-4)
        assert_allclose(ucb, np.log(self.rr_ucb), rtol=1e-4)

    def test_riskdiff_pooled(self):
        if not hasattr(self, "riskdiff_pooled"):
            pytest.skip("Not applicable to this test case")
        assert_allclose(
            self.rslt.riskdiff_pooled, self.riskdiff_pooled, rtol=1e-4
        )

    def test_riskdiff_pooled_se(self):
        if not hasattr(self, "riskdiff_pooled_se"):
            pytest.skip("Not applicable to this test case")
        assert_allclose(
            self.rslt.riskdiff_pooled_se, self.riskdiff_pooled_se, rtol=1e-4
        )

    def test_riskdiff_pooled_confint(self):
        if not hasattr(self, "rd_lcb"):
            pytest.skip("Not applicable to this test case")
        lcb, ucb = self.rslt.riskdiff_pooled_confint()
        assert_allclose(lcb, self.rd_lcb, rtol=1e-4)
        assert_allclose(ucb, self.rd_ucb, rtol=1e-4)

    def test_null_riskdiff_pooled(self):
        if not hasattr(self, "rd_stat"):
            pytest.skip("Not applicable to this test case")
        rslt = self.rslt.test_riskdiff_pooled()
        assert_allclose(rslt.statistic, self.rd_stat, rtol=1e-4)
        assert_allclose(rslt.pvalue, self.rd_pvalue, rtol=1e-4)

    @pytest.mark.parametrize(
        "method",
        [
            "logodds_pooled_confint",
            "logriskratio_pooled_confint",
            "riskdiff_pooled_confint",
        ],
    )
    @pytest.mark.parametrize(
        "alpha, error",
        [
            (-0.1, ValueError),
            (1.5, ValueError),
            ("x", TypeError),
        ],
    )
    def test_confint_invalid_alpha(self, method, alpha, error):
        with pytest.raises(error, match="alpha"):
            getattr(self.rslt, method)(alpha=alpha)

    @pytest.mark.parametrize(
        "method", ["logriskratio_pooled_confint", "riskdiff_pooled_confint"]
    )
    @pytest.mark.parametrize("alpha", [0, 1])
    def test_confint_alpha_end_points_raise(self, method, alpha):
        # these intervals are new, the end points never worked
        with pytest.raises(ValueError, match="alpha"):
            getattr(self.rslt, method)(alpha=alpha)

    @pytest.mark.parametrize("alpha", [0, 1])
    def test_odds_confint_alpha_end_points_warn(self, alpha):
        lor = np.log(self.rslt.oddsratio_pooled)
        expected = (-np.inf, np.inf) if alpha == 0 else (lor, lor)
        match = "will raise a ValueError"
        with pytest.warns(FutureWarning, match=match):
            res = self.rslt.logodds_pooled_confint(alpha=alpha)
        assert_allclose(res, expected)
        with pytest.warns(FutureWarning, match=match):
            res = self.rslt.oddsratio_pooled_confint(alpha=alpha)
        assert_allclose(res, np.exp(expected))

    @pytest.mark.parametrize(
        "method", ["logodds_pooled_confint", "oddsratio_pooled_confint"]
    )
    @pytest.mark.parametrize("convert", [np.asarray, pd.Series])
    def test_odds_confint_alpha_array_warns(self, method, convert):
        confint = getattr(self.rslt, method)
        expected = np.array([confint(alpha=0.05), confint(alpha=0.1)]).T
        with pytest.warns(FutureWarning, match="will raise a TypeError"):
            res = confint(alpha=convert([0.05, 0.1]))
        assert_allclose(res, expected)

    @pytest.mark.parametrize("alpha", [[0.05, 1.5], [0.05, 0.0], [0.05, np.nan]])
    def test_odds_confint_alpha_array_invalid(self, alpha):
        with pytest.raises(TypeError, match="alpha must be float_like"):
            self.rslt.oddsratio_pooled_confint(alpha=np.array(alpha))

    def test_pandas(self):
        with expect_breslow_day_warnings(self.zero_cells):
            self.rslt_pandas.summary().as_text()
        with expect_breslow_day_warnings(self.zero_cells):
            self.rslt.summary().as_text()
        with expect_breslow_day_warnings(self.zero_cells):
            text = self.rslt.summary().as_text()
        with expect_breslow_day_warnings(self.zero_cells):
            text_pandas = self.rslt_pandas.summary().as_text()
        assert_equal(text, text_pandas)

    def test_from_data(self):

        rs = np.random.RandomState(241)
        df = pd.DataFrame(index=range(100), columns=("v1", "v2", "strat"))
        df["v1"] = rs.randint(0, 2, 100)
        df["v2"] = rs.randint(0, 2, 100)
        df["strat"] = np.kron(np.arange(10), np.ones(10))

        tables = []
        for k in range(10):
            ii = np.arange(10 * k, 10 * (k + 1))
            tables.append(pd.crosstab(df.loc[ii, "v1"], df.loc[ii, "v2"]))

        rslt1 = ctab.StratifiedTable(tables)
        rslt2 = ctab.StratifiedTable.from_data("v1", "v2", "strat", df)

        assert_equal(rslt1.summary().as_text(), rslt2.summary().as_text())


class TestStratified1(CheckStratifiedMixin):
    """
    data = array(c(0, 0, 6, 5,
                   3, 0, 3, 6,
                   6, 2, 0, 4,
                   5, 6, 1, 0,
                   2, 5, 0, 0),
                   dim=c(2, 2, 5))
    rslt = mantelhaen.test(data)
    """

    zero_cells = True

    @classmethod
    def setup_class(cls):
        tables = [None] * 5
        tables[0] = np.array([[0, 0], [6, 5]])
        tables[1] = np.array([[3, 0], [3, 6]])
        tables[2] = np.array([[6, 2], [0, 4]])
        tables[3] = np.array([[5, 6], [1, 0]])
        tables[4] = np.array([[2, 5], [0, 0]])

        cls.initialize(tables)

        cls.oddsratio_pooled = 7
        cls.logodds_pooled = np.log(7)
        cls.mh_stat = 3.9286
        cls.mh_pvalue = 0.04747
        cls.or_lcb = 1.026713
        cls.or_ucb = 47.725133


class TestStratified2(CheckStratifiedMixin):
    """
    library(DescTools)
    data = array(c(20, 14, 10, 24,
                   15, 12, 3, 15,
                   3, 2, 3, 2,
                   12, 3, 7, 5,
                   1, 0, 3, 2),
                   dim=c(2, 2, 5))
    rslt = mantelhaen.test(data)
    bd1 = BreslowDayTest(data, correct=FALSE)
    bd2 = BreslowDayTest(data, correct=TRUE)
    """

    @classmethod
    def setup_class(cls):
        tables = [None] * 5
        tables[0] = np.array([[20, 14], [10, 24]])
        tables[1] = np.array([[15, 12], [3, 15]])
        tables[2] = np.array([[3, 2], [3, 2]])
        tables[3] = np.array([[12, 3], [7, 5]])
        tables[4] = np.array([[1, 0], [3, 2]])

        # check array of int
        cls.initialize(tables, use_arr=True)

        cls.oddsratio_pooled = 3.5912
        cls.logodds_pooled = np.log(3.5912)

        cls.mh_stat = 11.8852
        cls.mh_pvalue = 0.0005658

        cls.or_lcb = 1.781135
        cls.or_ucb = 7.240633

        # Breslow Day test without Tarone adjustment
        cls.or_homog = 1.8438
        cls.or_homog_p = 0.7645

        # Breslow Day test with Tarone adjustment
        cls.or_homog_adj = 1.8436
        cls.or_homog_adj_p = 0.7645


class TestStratified3(CheckStratifiedMixin):
    """
    library(DescTools)
    data = array(c(313, 512, 19, 89,
                   207, 353, 8, 17,
                   205, 120, 391, 202,
                   278, 139, 244, 131,
                   138, 53, 299, 94,
                   351, 22, 317, 24),
                   dim=c(2, 2, 6))
    rslt = mantelhaen.test(data)
    bd1 = BreslowDayTest(data, correct=FALSE)
    bd2 = BreslowDayTest(data, correct=TRUE)
    """

    @classmethod
    def setup_class(cls):
        tables = [None] * 6
        tables[0] = np.array([[313, 512], [19, 89]])
        tables[1] = np.array([[207, 353], [8, 17]])
        tables[2] = np.array([[205, 120], [391, 202]])
        tables[3] = np.array([[278, 139], [244, 131]])
        tables[4] = np.array([[138, 53], [299, 94]])
        tables[5] = np.array([[351, 22], [317, 24]])

        cls.initialize(tables)

        cls.oddsratio_pooled = 1.101879
        cls.logodds_pooled = np.log(1.101879)

        cls.mh_stat = 1.3368
        cls.mh_pvalue = 0.2476

        cls.or_lcb = 0.9402012
        cls.or_ucb = 1.2913602

        # Breslow Day test without Tarone adjustment
        cls.or_homog = 18.83297
        cls.or_homog_p = 0.002064786

        # Breslow Day test with Tarone adjustment
        cls.or_homog_adj = 18.83297
        cls.or_homog_adj_p = 0.002064786

class TestStratified4(CheckStratifiedMixin):
    """
    The data were taken from:
    "Base SAS Procedures Guide: Statistical Procedures. The FREQ Procedure"
    "Example 3.7 Cochran-Mantel-Haenszel Statistics"
    https://documentation.sas.com/doc/pl/pgmsascdc/9.4_3.5/procstat/procstat_freq_examples07.htm

    Reference values were calculated independently using R's metafor::rma.mh
    and agree with the corresponding results reported by SAS, where applicable.
    See: "results/StratifiedTable_tests_4-5.R" for details.
    """

    @classmethod
    def setup_class(cls):
        tables = [
            np.array([[16, 11], [5, 20]]),
            np.array([[12, 16], [7, 19]]),
        ]

        cls.initialize(tables)

        cls.oddsratio_pooled = 3.313168
        cls.logodds_pooled = 1.197905
        cls.or_lcb = 1.445613
        cls.or_ucb = 7.593375

        # SAS reports the Mantel-Haenszel statistic without continuity correction.
        # The reference value was obtained with metafor::rma.mh(..., correct=FALSE).
        cls.mh_correction = False
        cls.mh_stat = 8.305169
        cls.mh_pvalue = 0.003953

        # Breslow Day test with Tarone adjustment
        cls.or_homog_adj = 1.490537
        cls.or_homog_adj_p = 0.222133

        cls.riskratio_pooled = 2.163597
        cls.logriskratio_pooled = 0.771772
        cls.rr_lcb = 1.233568
        cls.rr_ucb = 3.794806

        cls.riskdiff_pooled = 0.27376
        cls.riskdiff_pooled_se = 0.090439
        cls.rd_lcb = 0.096503
        cls.rd_ucb = 0.451017
        cls.rd_stat = 3.027014
        cls.rd_pvalue = 0.00247


class TestStratified5(CheckStratifiedMixin):
    """
    The data were taken from:
    Allison, P. (2018), "SAS/STAT 14.3 Round-Up: Modern Methods for the Modern Statistician".
    https://support.sas.com/resources/papers/proceedings18/1844-2018.pdf

    Reference values were calculated independently using R's metafor::rma.mh
    and agree with the corresponding results reported by SAS, where applicable.
    See: "results/StratifiedTable_tests_4-5.R" for details.
    """

    @classmethod
    def setup_class(cls):
        tables = [None] * 4
        tables[0] = np.array([[185, 33], [189, 26]])
        tables[1] = np.array([[169, 49], [165, 57]])
        tables[2] = np.array([[156, 48], [104, 58]])
        tables[3] = np.array([[130, 80], [123, 118]])

        cls.initialize(tables)

        cls.oddsratio_pooled = 1.344385
        cls.logodds_pooled = 0.295936
        cls.or_lcb = 1.078573
        cls.or_ucb = 1.675705

        # SAS reports the Mantel-Haenszel statistic without continuity correction.
        # The reference value was obtained with metafor::rma.mh(..., correct=FALSE).
        cls.mh_correction = False
        cls.mh_stat = 6.967744
        cls.mh_pvalue = 0.008299

        # Breslow Day test with Tarone adjustment
        cls.or_homog_adj = 6.494707
        cls.or_homog_adj_p = 0.089871

        cls.riskratio_pooled = 1.080438
        cls.logriskratio_pooled = 0.077367
        cls.rr_lcb = 1.019767
        cls.rr_ucb = 1.144719

        cls.riskdiff_pooled = 0.055852
        cls.riskdiff_pooled_se = 0.021181
        cls.rd_lcb = 0.014338
        cls.rd_ucb = 0.097366
        cls.rd_stat = 2.636904
        cls.rd_pvalue = 0.008367


# Test for special case of Stratified Table
# when events are absent from any group across all strata
@pytest.mark.parametrize(
    "table, expected",
    [
        (  # No events in the compared group
            [[0, 10], [2, 8]],
            {
                "oddsratio_pooled": 0,
                "logodds_pooled": -np.inf,
                "logodds_pooled_se": np.nan,
                "logodds_pooled_confint": [np.nan, np.nan],
                "oddsratio_pooled_confint": [np.nan, np.nan],
                "riskratio_pooled": 0,
                "logriskratio_pooled": -np.inf,
                "logriskratio_pooled_se": np.inf,
                "logriskratio_pooled_confint": [-np.inf, np.nan],
                "riskratio_pooled_confint": [0, np.nan],
            },
        ),
        ( # No events in the reference group
            [[2, 8], [0, 10]],
            {
                "oddsratio_pooled": np.inf,
                "logodds_pooled": np.inf,
                "logodds_pooled_se": np.nan,
                "logodds_pooled_confint": [np.nan, np.nan],
                "oddsratio_pooled_confint": [np.nan, np.nan],
                "riskratio_pooled": np.inf,
                "logriskratio_pooled": np.inf,
                "logriskratio_pooled_se": np.inf,
                "logriskratio_pooled_confint": [np.nan, np.inf],
                "riskratio_pooled_confint": [np.nan, np.inf],
            },
        ),
        ( # No events in either group
            [[0, 10], [0, 10]],
            {
                "oddsratio_pooled": np.nan,
                "logodds_pooled": np.nan,
                "logodds_pooled_se": np.nan,
                "logodds_pooled_confint": [np.nan, np.nan],
                "oddsratio_pooled_confint": [np.nan, np.nan],
                "riskratio_pooled": np.nan,
                "logriskratio_pooled": np.nan,
                "logriskratio_pooled_se": np.nan,
                "logriskratio_pooled_confint": [np.nan, np.nan],
                "riskratio_pooled_confint": [np.nan, np.nan],
            },
        ),
    ],
)
def test_stratified_zero_event_cases(table, expected):
    # Duplicate the table to create two identical strata.
    tables = [table, table]
    rslt = ctab.StratifiedTable(tables, shift_zeros=False)

    with warns_or_none(RuntimeWarning):
        actual = {
            "oddsratio_pooled": rslt.oddsratio_pooled,
            "logodds_pooled": rslt.logodds_pooled,
            "logodds_pooled_se": rslt.logodds_pooled_se,
            "logodds_pooled_confint": rslt.logodds_pooled_confint(),
            "oddsratio_pooled_confint": rslt.oddsratio_pooled_confint(),
            "riskratio_pooled": rslt.riskratio_pooled,
            "logriskratio_pooled": rslt.logriskratio_pooled,
            "logriskratio_pooled_se": rslt.logriskratio_pooled_se,
            "logriskratio_pooled_confint": rslt.logriskratio_pooled_confint(),
            "riskratio_pooled_confint": rslt.riskratio_pooled_confint(),
        }

    for name, value in expected.items():
        assert_allclose(actual[name], value, equal_nan=True)


# R reference for the tests with a pooled (Mantel-Haenszel) odds ratio of 1.
# DescTools 0.99.60 (R 4.6.1), a, b, c, d being the cells of each 2x2 table
# [[a, b], [c, d]] and K the number of tables:
#     x <- array(0, c(2, 2, K))
#     for (k in 1:K) x[, , k] <- matrix(c(a[k], c[k], b[k], d[k]), 2, 2)
#     BreslowDayTest(x, correct=FALSE); BreslowDayTest(x, correct=TRUE)
# mantelhaen.test(x)$estimate is exactly 1 in all cases and the statistics
# with and without correct (Tarone) are identical:
#     (10, 20, 20, 10), (20, 10, 10, 20):
#         13.333333333333334, p 0.000260729632855283
#     (20, 10, 5, 15), (10, 20, 15, 5):
#         16.666666666666668, p 4.45570906040249e-05
#     (20, 10, 5, 15), (10, 20, 15, 5), (30, 12, 8, 25), (12, 30, 25, 8):
#         49.589575905365379, p 9.7701846613063e-11 (3 df)
@pytest.mark.parametrize("adjust", [False, True])
@pytest.mark.parametrize("as_array", [False, True])
def test_equal_odds_unit_pooled_or(adjust, as_array):
    # With common OR=1, all fitted counts are 15. The Breslow-Day
    # asymptotic variance is 1 / (4 / 15), so chi2 = 2 * 25 / (15 / 4).
    # The Tarone correction is zero because the deviations sum to zero.
    tables = [[[10, 20], [20, 10]], [[20, 10], [10, 20]]]
    if as_array:
        tables = np.dstack(tables)
    result = ctab.StratifiedTable(tables).test_equal_odds(adjust=adjust)
    assert_allclose(result.statistic, 40 / 3, rtol=1e-13)
    # For one degree of freedom, chi2 survival is erfc(sqrt(x / 2)).
    assert_allclose(result.pvalue, erfc(sqrt(20 / 3)), rtol=1e-13)


@pytest.mark.parametrize("adjust", [False, True])
@pytest.mark.parametrize(
    "tables, expected, pvalue",
    [
        (
            [[[20, 10], [5, 15]], [[10, 20], [15, 5]]],
            16.666666666666668,
            4.45570906040249e-05,
        ),
        (
            [
                [[20, 10], [5, 15]],
                [[10, 20], [15, 5]],
                [[30, 12], [8, 25]],
                [[12, 30], [25, 8]],
            ],
            49.589575905365379,
            9.7701846613063e-11,
        ),
    ],
)
def test_equal_odds_unit_pooled_or_r(adjust, tables, expected, pvalue):
    # DescTools::BreslowDayTest, see the R reference above
    result = ctab.StratifiedTable(tables).test_equal_odds(adjust=adjust)
    assert_allclose(result.statistic, expected, rtol=1e-13)
    # R computes the p-value as 1 - pchisq, which loses digits for small values
    assert_allclose(result.pvalue, pvalue, rtol=1e-6)


@pytest.mark.parametrize("adjust", [False, True])
@pytest.mark.parametrize("delta", [-1, 1])
def test_equal_odds_near_unit_pooled_or(adjust, delta):
    # Identical strata have fitted counts equal to the observed counts,
    # giving statistic=0 and pvalue=1, even with an OR very close to 1.
    n = 10**8
    table = [[n, n], [n, n + delta]]
    result = ctab.StratifiedTable([table, table]).test_equal_odds(adjust=adjust)
    assert_allclose(result.statistic, 0, atol=1e-18)
    assert_allclose(result.pvalue, 1, rtol=1e-10)


@pytest.mark.parametrize("adjust", [False, True])
def test_equal_odds_mixed_margins(adjust):
    # Independent 80-digit Decimal bisection of the monotone cell-odds
    # equation e * (N-R-C+e) / ((R-e)*(C-e)) = OR_MH gives these values.
    # This case exercises both signs of the quadratic's linear term.
    tables = [[[100, 100], [100, 1]], [[1, 40], [50, 100]]]
    expected = 1.3064617383935995 if adjust else 1.3503676201849462
    result = ctab.StratifiedTable(tables).test_equal_odds(adjust=adjust)
    assert_allclose(result.statistic, expected, rtol=1e-12)
    assert_allclose(result.pvalue, erfc(sqrt(expected / 2)), rtol=1e-12)


@pytest.mark.parametrize("adjust", [False, True])
@pytest.mark.parametrize("transform", range(8))
def test_equal_odds_small_cells(adjust, transform):
    # Independent 120-digit Decimal monotone cell-odds bisection.
    # Tiny fitted off-diagonal cells must not be obtained by subtracting
    # two approximately 1e14 diagonal counts. Symmetries preserve Q.
    tables = np.dstack([
        [[17592186044416, 4], [3, 35184372088832]],
        [[35184372088832, 7], [5, 105553116266496]],
    ])
    if transform & 1:
        tables = tables[::-1, :, :]
    if transform & 2:
        tables = tables[:, ::-1, :]
    if transform & 4:
        tables = tables.transpose(1, 0, 2)[:, :, ::-1]
    expected = 0.5555352755861875 if adjust else 0.5647268822325966
    result = ctab.StratifiedTable(tables).test_equal_odds(adjust=adjust)
    assert_allclose(result.statistic, expected, rtol=2e-13, atol=0)
    assert_allclose(result.pvalue, erfc(sqrt(expected / 2)), rtol=2e-13)
    assert is_python_float(result.statistic)
    assert is_python_float(result.pvalue)
    assert set(vars(result)) == {"statistic", "pvalue"}


@pytest.mark.parametrize("adjust", [False, True])
def test_equal_odds_near_homogeneous_absolute_tolerance(adjust):
    # Counts near 1e15 limit recoverable residual precision. The statistic is
    # of order 1e-17 with a large relative error, so this only checks that it
    # is finite and tiny, not that it is accurate.
    tables = [[[3 * k * 10**14, 6 * k * 10**14],
               [k * 10**14, 2 * k * 10**14]]
              for k in [1, 2, 3] * 3]
    tables[-1][0][1] += 1
    result = ctab.StratifiedTable(tables).test_equal_odds(adjust=adjust)
    assert np.isfinite(result.statistic)
    assert 0 <= result.statistic < 1e-15
    assert_allclose(result.pvalue, 1, atol=1e-14, rtol=0)


@pytest.mark.parametrize("adjust", [False, True])
@pytest.mark.parametrize("shift_zeros", [False, True])
def test_equal_odds_observed_zeros(adjust, shift_zeros):
    # Positive margins and finite positive common OR, even without shifting.
    # Independent 120-digit monotone cell-odds bisection, before/after shift.
    tables = [[[0, 7], [5, 20]], [[11, 3], [9, 4]], [[6, 8], [5, 7]]]
    expected = {False: {False: 2.000284881564185, True: 2.000214395536559}, True: {False: 1.251899415048697, True: 1.2518903428029755}}[shift_zeros][adjust]
    st = ctab.StratifiedTable(tables, shift_zeros=shift_zeros)
    result = st.test_equal_odds(adjust=adjust)
    assert_allclose(result.statistic, expected, rtol=2e-13)
    # Chi-square(2) survival is exp(-Q/2), independently of scipy's path.
    assert_allclose(result.pvalue, np.exp(-expected / 2), rtol=2e-13)
    shifted = np.dstack(tables).astype(float)
    if shift_zeros:
        shifted[:, :, 0] += 0.5
    assert_equal(st.table, shifted)


@pytest.mark.parametrize("table", [[[10, 20], [30, 25]], [[3, 7], [12, 9]]])
def test_single_stratum_pooled_risk_measures(table):
    # With one stratum the pooled estimators are the estimators of the table
    (a, b), (c, d) = table
    n1, n2 = a + b, c + d
    st = ctab.StratifiedTable([table])
    tab = ctab.Table2x2(np.asarray(table, dtype=float), shift_zeros=False)
    assert_allclose(st.oddsratio_pooled, tab.oddsratio, rtol=1e-12)
    assert_allclose(st.riskratio_pooled, tab.riskratio, rtol=1e-12)
    assert_allclose(st.logriskratio_pooled, tab.log_riskratio, rtol=1e-12)
    assert_allclose(st.logriskratio_pooled_se, tab.log_riskratio_se, rtol=1e-12)
    assert_allclose(st.riskdiff_pooled, a / n1 - c / n2, rtol=1e-12)
    # The variance of the difference of two independent proportions
    variance = a * b / n1**3 + c * d / n2**3
    assert_allclose(st.riskdiff_pooled_se, np.sqrt(variance), rtol=1e-12)


def test_shift_zeros_pooled_risk_measures():
    # Only the stratum with a zero cell is shifted, by 0.5 in every cell. The
    # pooled estimates are the Mantel-Haenszel sums over the shifted tables.
    tables = [np.asarray(t, dtype=float) for t in
              ([[0, 7], [5, 20]], [[11, 3], [9, 4]], [[6, 8], [5, 7]])]
    shifted = np.dstack([tables[0] + 0.5] + tables[1:])
    a, b, c, d = shifted[0, 0], shifted[0, 1], shifted[1, 0], shifted[1, 1]
    n1, n2, n = a + b, c + d, a + b + c + d
    riskratio = np.sum(a * n2 / n) / np.sum(c * n1 / n)
    riskdiff = np.sum((a * d - b * c) / n) / np.sum(n1 * n2 / n)
    st = ctab.StratifiedTable(tables, shift_zeros=True)
    assert_allclose(st.riskratio_pooled, riskratio, rtol=1e-12)
    assert_allclose(st.logriskratio_pooled, np.log(riskratio), rtol=1e-12)
    assert_allclose(st.riskdiff_pooled, riskdiff, rtol=1e-12)


class Check2x2Mixin:
    @classmethod
    def initialize(cls):
        cls.tbl_obj = ctab.Table2x2(cls.table)
        cls.tbl_data_obj = ctab.Table2x2.from_data(cls.data)

    def test_oddsratio(self):
        assert_allclose(self.tbl_obj.oddsratio, self.oddsratio)

    def test_log_oddsratio(self):
        assert_allclose(self.tbl_obj.log_oddsratio, self.log_oddsratio)

    def test_log_oddsratio_se(self):
        assert_allclose(self.tbl_obj.log_oddsratio_se, self.log_oddsratio_se)

    def test_oddsratio_pvalue(self):
        assert_allclose(self.tbl_obj.oddsratio_pvalue(), self.oddsratio_pvalue)

    def test_oddsratio_confint(self):
        lcb1, ucb1 = self.tbl_obj.oddsratio_confint(0.05)
        lcb2, ucb2 = self.oddsratio_confint
        assert_allclose(lcb1, lcb2)
        assert_allclose(ucb1, ucb2)

    def test_riskratio(self):
        assert_allclose(self.tbl_obj.riskratio, self.riskratio)

    def test_log_riskratio(self):
        assert_allclose(self.tbl_obj.log_riskratio, self.log_riskratio)

    def test_log_riskratio_se(self):
        assert_allclose(self.tbl_obj.log_riskratio_se, self.log_riskratio_se)

    def test_riskratio_pvalue(self):
        assert_allclose(self.tbl_obj.riskratio_pvalue(), self.riskratio_pvalue)

    def test_riskratio_confint(self):
        lcb1, ucb1 = self.tbl_obj.riskratio_confint(0.05)
        lcb2, ucb2 = self.riskratio_confint
        assert_allclose(lcb1, lcb2)
        assert_allclose(ucb1, ucb2)

    def test_log_riskratio_confint(self):
        lcb1, ucb1 = self.tbl_obj.log_riskratio_confint(0.05)
        lcb2, ucb2 = self.log_riskratio_confint
        assert_allclose(lcb1, lcb2)
        assert_allclose(ucb1, ucb2)

    def test_from_data(self):
        assert_equal(
            self.tbl_obj.summary().as_text(), self.tbl_data_obj.summary().as_text()
        )

    def test_summary(self):

        assert_equal(self.tbl_obj.summary().as_text(), self.summary_string)


class Test2x2_1(Check2x2Mixin):

    @classmethod
    def setup_class(cls):
        data = np.zeros((8, 2))
        data[:, 0] = [0, 0, 1, 1, 0, 0, 1, 1]
        data[:, 1] = [0, 1, 0, 1, 0, 1, 0, 1]
        cls.data = np.asarray(data)
        cls.table = np.asarray([[2, 2], [2, 2]])

        cls.oddsratio = 1.0
        cls.log_oddsratio = 0.0
        cls.log_oddsratio_se = np.sqrt(2)
        cls.oddsratio_confint = [0.062548836166112329, 15.987507702689751]
        cls.oddsratio_pvalue = 1.0
        cls.riskratio = 1.0
        cls.log_riskratio = 0.0
        cls.log_riskratio_se = 1 / np.sqrt(2)
        cls.riskratio_pvalue = 1.0
        cls.riskratio_confint = [0.25009765325990629, 3.9984381579173824]
        cls.log_riskratio_confint = [-1.3859038243496782, 1.3859038243496782]
        ss = [
            "               Estimate   SE   LCB    UCB   p-value",
            "---------------------------------------------------",
            "Odds ratio        1.000        0.063 15.988   1.000",
            "Log odds ratio    0.000 1.414 -2.772  2.772   1.000",
            "Risk ratio        1.000        0.250  3.998   1.000",
            "Log risk ratio    0.000 0.707 -1.386  1.386   1.000",
            "---------------------------------------------------",
        ]
        cls.summary_string = "\n".join(ss)
        cls.initialize()


@pytest.mark.parametrize(
    "table, shift_zeros",
    [
        ([[40, 1], [1, 40]], False),
        ([[30, 1], [1, 30]], False),
    ],
)
def test_nominal_association_small_pvalue(table, shift_zeros):
    """p-value must not be lost to cancellation in the far upper tail.

    GH#10274. The p-value was formed as ``1 - chi2.cdf(...)``. At a large
    statistic the CDF rounds to exactly 1.0 and the subtraction cancels the
    whole tail, returning 0.0 for a probability that is representable.
    """
    from scipy import stats

    rslt = ctab.Table(np.asarray(table, dtype=float),
                      shift_zeros=shift_zeros).test_nominal_association()

    expected = stats.chi2.sf(rslt.statistic, rslt.df)

    assert rslt.pvalue > 0
    assert_allclose(rslt.pvalue, expected, rtol=1e-12)


def test_homogeneity_small_pvalue():
    """Stuart-Maxwell p-value must survive the far upper tail. GH#10274."""
    from scipy import stats

    table = np.asarray(
        [[18, 36, 36], [1, 18, 36], [1, 1, 18]], dtype=float
    )
    rslt = ctab.SquareTable(table, shift_zeros=False).homogeneity()

    expected = stats.chi2.sf(rslt.statistic, rslt.df)

    assert rslt.pvalue > 0
    assert_allclose(rslt.pvalue, expected, rtol=1e-12)


def test_stratified_test_null_odds_small_pvalue():
    """StratifiedTable.test_null_odds p-value must not cancel. GH#10274."""
    from scipy import stats

    table = np.asarray(
        [[[60, 60], [1, 1]], [[1, 1], [60, 60]]], dtype=float
    )
    rslt = ctab.StratifiedTable(table).test_null_odds()

    expected = stats.chi2.sf(rslt.statistic, 1)

    assert rslt.pvalue > 0
    assert_allclose(rslt.pvalue, expected, rtol=1e-12)


def test_negative_counts_rejected():
    # negative counts used to flow through every statistic silently,
    # producing e.g. a negative odds ratio
    with pytest.raises(ValueError, match="non-negative"):
        ctab.Table2x2([[2, 2], [2, -1]])
    with pytest.raises(ValueError, match="non-negative"):
        ctab.SquareTable(np.asarray([[1, 2], [3, -0.5]]))
    with pytest.raises(ValueError, match="non-negative"):
        ctab.Table([[1, -2], [3, 4]])


def test_stratified_negative_counts_rejected():
    # companion to the base-Table check: StratifiedTable keeps its own
    # constructor, and negative counts used to flow through every statistic
    with pytest.raises(ValueError, match="non-negative"):
        ctab.StratifiedTable(np.asarray([[[2, 2], [2, -1]], [[3, 1], [1, 3]]], dtype=float))
    with pytest.raises(ValueError, match="non-negative"):
        ctab.StratifiedTable([[[2, 2], [2, 2]], [[3, 1], [1, -2]]])


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_nonfinite_counts_rejected(bad):
    # NaN is not negative and inf passed the check for negative counts, so that
    # every statistic was nan or inf without an error
    table = np.array([[2.0, 2.0], [2.0, bad]])
    for cls in (ctab.Table, ctab.SquareTable, ctab.Table2x2):
        with pytest.raises(ValueError, match="must be finite"):
            cls(table)
        with pytest.raises(ValueError, match="must be finite"):
            cls(table, shift_zeros=False)
    with pytest.raises(ValueError, match="must be finite"):
        ctab.Table(pd.DataFrame(table))
    with pytest.raises(ValueError, match="must be finite"):
        ctab.Table([[1, 2, 3], [4, bad, 6]])
    with pytest.raises(ValueError, match="must be finite"):
        ctab.StratifiedTable([table, [[3, 1], [1, 3]]])
    with pytest.raises(ValueError, match="must be finite"):
        ctab.StratifiedTable(np.stack([table, [[3.0, 1], [1, 3]]], axis=2))


@pytest.mark.parametrize(
    "bad, position",
    [
        (np.nan, (0, 1)),
        (np.nan, (1, 0)),
        *[
            (bad, position)
            for bad in [np.inf, -np.inf]
            for position in [(0, 0), (0, 1), (1, 0), (1, 1)]
        ],
    ],
)
@pytest.mark.parametrize("exact", [True, False])
def test_mcnemar_nonfinite_counts_rejected(bad, position, exact):
    # for exact=True this was an obscure error of int() for NaN and inf, and
    # for a diagonal cell the invalid count was not used
    table = np.array([[5.0, 3.0], [2.0, 6.0]])
    table[position] = bad
    with pytest.raises(ValueError, match="must be finite"):
        ctab.mcnemar(table, exact=exact)
    with pytest.raises(ValueError, match="must be finite"):
        ctab.mcnemar(pd.DataFrame(table), exact=exact)


@pytest.mark.parametrize("exact", [True, False])
def test_mcnemar_negative_counts_rejected(exact):
    # the counts were used without a check, the statistic for a negative
    # off-diagonal count is meaningless
    for table in ([[5, -1], [2, 6]], [[5, 1], [-2, 6]], [[-5, 1], [2, 6]]):
        with pytest.raises(ValueError, match="non-negative"):
            ctab.mcnemar(np.asarray(table), exact=exact)


def test_table2x2_confint_invalid_alpha_raises():
    # alpha outside (0, 1) previously returned (inf, 0.0) silently
    t2 = ctab.Table2x2(np.array([[10.0, 5.0], [8.0, 12.0]]))
    for confint in (
        t2.oddsratio_confint,
        t2.log_oddsratio_confint,
        t2.riskratio_confint,
        t2.log_riskratio_confint,
    ):
        with pytest.raises(ValueError, match="alpha must be in the range"):
            confint(alpha=2)
        with pytest.raises(ValueError, match="alpha must be in the range"):
            confint(alpha=-0.05)
    lo, hi = t2.oddsratio_confint()
    assert np.isfinite([lo, hi]).all()
    assert 0 < lo < hi


@pytest.mark.parametrize("convert", [list, tuple, np.asarray])
def test_table2x2_confint_alpha_array_like(convert):
    # alpha is float or array_like; a list or tuple raised a TypeError.
    # Closed forms: log estimate +- z(alpha / 2) * se
    t2 = ctab.Table2x2(np.array([[10.0, 5.0], [8.0, 12.0]]))
    alpha = np.array([0.05, 0.1])
    z = stats.norm.isf(alpha / 2)
    log_or = np.log(10 * 12 / (5 * 8))
    se_or = np.sqrt(1 / 10 + 1 / 5 + 1 / 8 + 1 / 12)
    p = np.array([10 / 15, 8 / 20])
    log_rr = np.log(p[0] / p[1])
    se_rr = np.sqrt(np.sum((1 - p) / (np.array([15, 20]) * p)))
    expected = {
        "log_oddsratio_confint": (log_or - z * se_or, log_or + z * se_or),
        "log_riskratio_confint": (log_rr - z * se_rr, log_rr + z * se_rr),
    }
    expected["oddsratio_confint"] = np.exp(expected["log_oddsratio_confint"])
    expected["riskratio_confint"] = np.exp(expected["log_riskratio_confint"])
    for name, (low, upp) in expected.items():
        lcb, ucb = getattr(t2, name)(alpha=convert(alpha.tolist()))
        assert_allclose(lcb, low, rtol=1e-13, err_msg=name)
        assert_allclose(ucb, upp, rtol=1e-13, err_msg=name)


@pytest.mark.parametrize("adjust", [False, True])
def test_equal_odds_reciprocal_overflow_legacy(adjust):
    # This unsupported scaling must retain the old NaN/warning behavior,
    # rather than introducing an OverflowError from accurate accumulation.
    tables = [[[1e-308, 1e-308], [1, 1]], [[1e-308, 1e-308], [1, 1]]]
    # WASM has no floating-point exception support; keep the numerical checks.
    warning_context = (
        nullcontext() if PYTHON_IMPL_WASM else
        pytest.warns(RuntimeWarning, match="invalid value encountered in divide")
    )
    with warning_context:
        result = ctab.StratifiedTable(tables).test_equal_odds(adjust=adjust)
    assert np.isnan(result.statistic)
    assert np.isnan(result.pvalue)


@pytest.mark.parametrize("adjust", [False, True])
def test_equal_odds_overflow_preserves_legacy_warnings(adjust):
    warning_context = (
        nullcontext() if PYTHON_IMPL_WASM else pytest.warns(RuntimeWarning)
    )
    with warning_context:
        table = ctab.StratifiedTable(np.full((2, 2, 2), 1e308))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = table.test_equal_odds(adjust=adjust)
    expected = ["invalid value encountered in divide"] * 2
    if adjust:
        expected.append("overflow encountered in reduce")
    if not PYTHON_IMPL_WASM:
        assert [str(warning.message) for warning in caught] == expected
    assert all(warning.category is RuntimeWarning for warning in caught)
    assert np.isnan(result.statistic)
    assert np.isnan(result.pvalue)


@pytest.mark.parametrize("adjust", [False, True])
def test_breslow_day_empty_fallback(adjust):
    # The internal helper must leave empty inputs to the existing public
    # validation, not reshape/reduce them or divide by an empty variance sum.
    assert ctab._breslow_day_statistic(np.empty((2, 2, 0)), 1.0, adjust) is None


@pytest.mark.parametrize("adjust", [False, True])
def test_breslow_day_margin_overflow_fallback(adjust):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        result = ctab._breslow_day_statistic(
            np.full((2, 2, 2), 1e308), 1.0, adjust
        )
    assert result is None


@pytest.mark.parametrize("adjust", [False, True])
@pytest.mark.parametrize("exponent", [510, 511])
def test_equal_odds_unrepresentable_fitted_legacy(adjust, exponent):
    # The true fitted counts equal the observations, but the discriminant
    # overflows. At exponent 510 the helper computes zero fitted cells;
    # at 511 its numerator also overflows, giving inf / inf. Both must
    # fall back silently rather than broaden the supported scaling range.
    table = ctab.StratifiedTable(np.full((2, 2, 2), 2.0**exponent))
    assert table.oddsratio_pooled == 1.0
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert ctab._breslow_day_statistic(
            table.table, table.oddsratio_pooled, adjust
        ) is None
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = table.test_equal_odds(adjust=adjust)
    if exponent == 510:
        # Legacy e11=inf and v11=inf leave inf / inf in the statistic.
        expected = ["overflow encountered in square",
                    "divide by zero encountered in divide",
                    "invalid value encountered in divide"]
        if adjust:
            expected.append("invalid value encountered in scalar divide")
    else:
        # Legacy c=-inf, b**2=inf, and (1-OR)*c = 0*(-inf) is NaN.
        expected = ["overflow encountered in multiply",
                    "overflow encountered in square",
                    "invalid value encountered in multiply"]
    messages = [str(warning.message) for warning in caught]
    if not PYTHON_IMPL_WASM:
        assert messages == expected
    assert all(warning.category is RuntimeWarning for warning in caught)
    assert np.isnan(result.statistic)
    assert np.isnan(result.pvalue)


@pytest.mark.parametrize("adjust", [False, True])
def test_equal_odds_unrepresentable_reciprocal_legacy(adjust):
    # With OR=1, the fitted first row is 2**-1030. Its reciprocal is
    # already infinite, so fsum returns inf (does not raise OverflowError)
    # and the variance becomes zero. Legacy 0 / 0 for e11 stays NaN.
    tables = [[[2.0**-1030, 2.0**-1030], [1, 1]]] * 2
    table = ctab.StratifiedTable(tables)
    assert table.oddsratio_pooled == 1.0
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert ctab._breslow_day_statistic(
            table.table, table.oddsratio_pooled, adjust
        ) is None
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = table.test_equal_odds(adjust=adjust)
    if not PYTHON_IMPL_WASM:
        assert [str(warning.message) for warning in caught] == [
            "invalid value encountered in divide"
        ]
    assert all(warning.category is RuntimeWarning for warning in caught)
    assert np.isnan(result.statistic)
    assert np.isnan(result.pvalue)


@pytest.mark.parametrize("adjust", [False, True])
def test_equal_odds_statistic_sum_overflow_legacy(adjust):
    # Exact binary scales give pooled OR=2**-512. In each of the first
    # two strata, fitted a and variance round to 2**-1023 and delta to 1.
    # Each chi-square term is finite (2**1023), but their sum overflows
    # math.fsum, with or without Tarone centering. No arithmetic is mocked.
    scale = 2.0**511
    tables = [[[1, 0], [0, scale]]] * 2
    tables += [[[0, scale], [scale, 0]]] * 8
    table = ctab.StratifiedTable(tables)
    assert table.oddsratio_pooled == 2.0**-512
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert ctab._breslow_day_statistic(
            table.table, table.oddsratio_pooled, adjust
        ) is None
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = table.test_equal_odds(adjust=adjust)
    # The legacy root subtraction rounds e11 to zero in the first two
    # strata, making v11=0 and Q=inf. The Tarone correction is finite.
    if not PYTHON_IMPL_WASM:
        assert [str(warning.message) for warning in caught] == [
            "divide by zero encountered in divide"
        ] * 2
    assert all(warning.category is RuntimeWarning for warning in caught)
    assert_equal(result.statistic, np.inf)
    assert_equal(result.pvalue, 0.0)


def test_null_odds_correction_no_overshoot():
    # The continuity correction is only applied if |sum(a - E(a))| >= 0.5,
    # as in R's mantelhaen.test; otherwise it would enlarge the statistic.
    # Single rare event: sum(a - E(a)) = -0.01, R: X2 = 0.0101, p = 0.92
    st = ctab.StratifiedTable([np.array([[0, 1], [1, 98]])])
    r0 = st.test_null_odds(correction=False)
    r1 = st.test_null_odds(correction=True)
    assert_allclose(r0.statistic, 0.0001 / 0.0099, rtol=1e-10)
    assert_allclose(r1.statistic, r0.statistic, rtol=1e-12)
    assert r1.pvalue > 0.9
    # sum(a - E(a)) = 0 exactly: statistic is 0 with or without correction
    tables = [np.array([[3, 2], [2, 3]]), np.array([[2, 3], [3, 2]])]
    r1 = ctab.StratifiedTable(tables).test_null_odds(correction=True)
    assert_allclose(r1.statistic, 0, atol=1e-14)
    assert_allclose(r1.pvalue, 1, atol=1e-14)
    # |sum(a - E(a))| >= 0.5: correction applied as before
    tables = [np.array([[10, 5], [5, 10]]), np.array([[8, 4], [6, 9]])]
    st = ctab.StratifiedTable(tables)
    delta = np.sum(st.table[0, 0, :] - st._apb * st._apc / st._n)
    denom = np.sum(st._apb * st._apc * st._bpd * st._cpd / (st._n**2 * (st._n - 1)))
    assert_allclose(
        st.test_null_odds(correction=True).statistic,
        (abs(delta) - 0.5) ** 2 / denom,
        rtol=1e-12,
    )


# Reference values from R 4.6.1, stats::mantelhaen.test(x, correct=TRUE) and
# correct=FALSE, where x is an array of dim c(2, 2, K) with
# x[, , k] <- matrix(c(a, c, b, d), 2, 2), i.e. the stratum [[a, b], [c, d]].
# The single stratum was padded in R with a stratum [[0, 0], [1, 1]] that
# contributes nothing to either sum.
# Columns: strata, sum(a - E(a)), corrected statistic and p-value,
# uncorrected statistic and p-value
mh_r_reference = [
    # |sum(a - E(a))| < 0.5: R does not apply the correction
    (
        [[[4, 3], [3, 1]], [[5, 0], [5, 2]]],
        0.378787878787879,
        (0.131651008973333, 0.716726320820142),
        (0.131651008973333, 0.716726320820142),
    ),
    # |sum(a - E(a))| > 0.5
    (
        [[[10, 10], [10, 10]], [[12, 8], [9, 11]]],
        1.5,
        (0.195244055068836, 0.658587409353435),
        (0.439299123904881, 0.507460932504393),
    ),
    # |sum(a - E(a))| = 0.5 exactly, the correction removes everything
    (
        [[[3, 0], [3, 0]], [[4, 0], [3, 1]]],
        0.5,
        (0.0, 1.0),
        (1.0, 0.317310507862914),
    ),
    # Each stratum has |a - E(a)| = 0.4 but the sum is 0.8
    (
        [[[1, 0], [2, 2]], [[4, 11], [2, 8]]],
        0.8,
        (0.0652173913043478, 0.798431964808643),
        (0.463768115942029, 0.495868184540851),
    ),
    # A single stratum
    (
        [[[98, 1], [1, 1]]],
        0.960396039603964,
        (5.51538108356299, 0.0188499660989098),
        (24.0001020304052, 9.63305959467338e-07),
    ),
]


@pytest.mark.parametrize("tables, delta, corrected, uncorrected", mh_r_reference)
def test_null_odds_correction_r(tables, delta, corrected, uncorrected):
    st = ctab.StratifiedTable([np.asarray(t, dtype=float) for t in tables])
    actual = np.sum(st.table[0, 0, :] - st._apb * st._apc / st._n)
    assert_allclose(actual, delta, rtol=1e-10)

    for correction, expected in ((True, corrected), (False, uncorrected)):
        res = st.test_null_odds(correction=correction)
        assert_allclose(res.statistic, expected[0], rtol=1e-10, atol=1e-14)
        assert_allclose(res.pvalue, expected[1], rtol=1e-10)


@pytest.mark.parametrize(
    "tables",
    [
        [[[2, 0], [0, 0]]],
        [[[2, 0], [0, 0]], [[3, 0], [0, 0]]],
    ],
)
@pytest.mark.parametrize("correction", [True, False])
def test_null_odds_zero_variance(tables, correction):
    # The statistic is 0 / 0; R's mantelhaen.test returns NaN as well. With
    # the correction the statistic used to be inf and the p-value 0.
    st = ctab.StratifiedTable([np.asarray(t, dtype=float) for t in tables])
    # There are no floating point exceptions, and so no warning, in WASM
    if PYTHON_IMPL_WASM:
        warns = nullcontext()
    else:
        warns = pytest.warns(RuntimeWarning, match="invalid value")
    with warns:
        res = st.test_null_odds(correction=correction)
    assert np.isnan(res.statistic)
    assert np.isnan(res.pvalue)


@pytest.mark.parametrize("convert", [list, np.asarray, pd.DataFrame])
def test_mcnemar_array_like(convert):
    table = convert([[10, 5], [2, 20]])
    res = ctab.mcnemar(table, exact=False, correction=False)
    # (n12 - n21)**2 / (n12 + n21), and the chi2(1) survival function is
    # erfc(sqrt(x / 2))
    assert_allclose(res.statistic, 9 / 7, rtol=1e-14)
    assert_allclose(res.pvalue, erfc(sqrt(9 / 14)), rtol=1e-12)


def _nested(convert, rows):
    return convert([convert(row) for row in rows])


@pytest.mark.parametrize("convert", [list, tuple, np.asarray])
def test_tables_array_like(convert):
    # Tables and raw data are array_like. A list or tuple raised an error in
    # SquareTable, a tuple in Table2x2, and both in from_data.
    t3 = [[10, 5, 3], [4, 12, 6], [2, 5, 15]]
    st = ctab.SquareTable(_nested(convert, t3))
    assert_equal(st.table, t3)
    # Bowker: sum over i < j of (n_ij - n_ji)**2 / (n_ij + n_ji)
    bowker = (5 - 4) ** 2 / 9 + (3 - 2) ** 2 / 5 + (6 - 5) ** 2 / 11
    assert_allclose(st.symmetry().statistic, bowker, rtol=1e-12)

    t2 = ctab.Table2x2(_nested(convert, [[10, 5], [4, 12]]))
    assert_allclose(t2.oddsratio, 10 * 12 / (5 * 4), rtol=1e-14)

    # counts of the pairs of values in the two columns, by hand
    data = _nested(convert, [[0, 0], [0, 1], [1, 0], [1, 1], [1, 1]])
    for cls in [ctab.Table, ctab.SquareTable, ctab.Table2x2]:
        tab = cls.from_data(data, shift_zeros=False)
        assert_equal(tab.table, [[1, 1], [1, 2]])


@pytest.mark.parametrize("convert", [list, tuple, np.asarray, pd.Series])
def test_ordinal_association_scores_array_like(convert):
    # Scores are array_like, lists and tuples raised a TypeError. The squared
    # z-score is (n - 1) r**2, where r is the correlation between the row and
    # the column scores of the n observations.
    table = np.array([[10, 5, 3], [4, 12, 6], [2, 5, 15]])
    row_scores = np.array([0.0, 1.0, 3.0])
    col_scores = np.array([1.0, 2.0, 2.5])
    n = table.sum()
    u = row_scores - table.sum(1) @ row_scores / n
    v = col_scores - table.sum(0) @ col_scores / n
    r = (u @ table @ v) / np.sqrt((table.sum(1) @ u**2) * (table.sum(0) @ v**2))
    tab = ctab.Table(table)
    res = tab.test_ordinal_association(
        convert(row_scores.tolist()), convert(col_scores.tolist())
    )
    assert_allclose(res.zscore, np.sqrt(n - 1) * r, rtol=1e-12)


@pytest.mark.parametrize(
    "table",
    [[10, 5, 2, 20], np.ones((2, 2, 1)), 5.0],
    ids=["1d", "3d", "scalar"],
)
def test_mcnemar_rejects_non_2d(table):
    with pytest.raises(ValueError, match="table must have"):
        ctab.mcnemar(table)


def test_riskratio_pvalue_zero_se():
    # nobody is in the second column, so the standard error is 0
    table = ctab.Table2x2(np.array([[10, 0], [12, 0]]), shift_zeros=False)
    assert table.log_riskratio_se == 0
    with np.errstate(divide="ignore", invalid="ignore"):
        assert np.isnan(table.log_riskratio_pvalue())


def test_scalar_statistics_are_float():
    table = ctab.Table2x2(np.array([[10, 4], [12, 7]]))
    for name in ("oddsratio", "log_oddsratio", "log_oddsratio_se", "riskratio"):
        assert is_python_float(getattr(table, name)), name


# R values from results/generate_results_proportion_tests.R
@pytest.mark.parametrize(
    "ratio, null, pvalue_r",
    [
        ("oddsratio", 1, 0.009089947696295486),
        ("oddsratio", 1.5, 0.1259520345789816),
        ("riskratio", 1, 0.008372923517568723),
        ("riskratio", 1.5, 0.280365182084034),
    ],
)
def test_2x2_pvalue_r(ratio, null, pvalue_r):
    # Wald tests of R glm with a binomial logit and log link, the null is an
    # offset
    table = ctab.Table2x2([[56, 14], [48, 32]])
    pvalue = getattr(table, f"{ratio}_pvalue")(null)
    assert_allclose(pvalue, pvalue_r, rtol=1e-11)
    pvalue = getattr(table, f"log_{ratio}_pvalue")(np.log(null))
    assert_allclose(pvalue, pvalue_r, rtol=1e-11)


def test_2x2_estimates_r():
    # R epitools oddsratio.wald and riskratio.wald with rev="both", standard
    # errors from glm as in test_2x2_pvalue_r
    table = ctab.Table2x2([[56, 14], [48, 32]])
    assert_allclose(table.oddsratio, 2.666666666666667, rtol=1e-12)
    assert_allclose(table.log_oddsratio_se, 0.375990754698899, rtol=1e-12)
    ci_r = (1.276217870536434, 5.572019696074378)
    assert_allclose(table.oddsratio_confint(), ci_r, rtol=1e-12)
    assert_allclose(table.log_oddsratio_confint(), np.log(ci_r), rtol=1e-12)
    assert_allclose(table.riskratio, 1.333333333333333, rtol=1e-12)
    assert_allclose(table.log_riskratio_se, 0.1091089451179962, rtol=1e-12)
    ci_r = (1.076626422763193, 1.651248511266387)
    assert_allclose(table.riskratio_confint(), ci_r, rtol=1e-12)
    ci_r = (1.114285985838695, 1.595441206630351)
    assert_allclose(table.riskratio_confint(alpha=0.1), ci_r, rtol=1e-12)


@pytest.mark.parametrize(
    "k, bhapkar, pvalue_bhapkar, pvalue_stuart",
    [
        (0, 0.4731182795698924, 0.4915561011416406, 0.4927166772270877),
        (1, 636.0276563121997, 1.558506237436136e-137, 1.184636633066431e-58),
        (2, 15.42327497425335, 0.0004475879572153735, 0.001025727726558075),
    ],
)
def test_homogeneity_r(k, bhapkar, pvalue_bhapkar, pvalue_stuart):
    # R irr bhapkar and contingencytables Bhapkar_test_paired_cxc and
    # Stuart_test_paired_cxc, from results/generate_results_proportion_tests.R
    table = ctab.SquareTable(tables[k], shift_zeros=False)
    res = table.homogeneity(method="bhapkar")
    assert_allclose(res.statistic, bhapkar, rtol=1e-11)
    assert_allclose(res.pvalue, pvalue_bhapkar, rtol=1e-9)
    assert_allclose(table.homogeneity().pvalue, pvalue_stuart, rtol=1e-9)


@pytest.mark.parametrize("alpha", [0, 1])
@pytest.mark.parametrize(
    "name, attr, transform",
    [
        ("oddsratio_confint", "log_oddsratio", np.exp),
        ("log_oddsratio_confint", "log_oddsratio", np.asarray),
        ("riskratio_confint", "log_riskratio", np.exp),
        ("log_riskratio_confint", "log_riskratio", np.asarray),
    ],
)
def test_table2x2_confint_alpha_end_points_warn(name, attr, transform, alpha):
    t2 = ctab.Table2x2(np.array([[10.0, 5.0], [8.0, 12.0]]))
    estimate = getattr(t2, attr)
    expected = (-np.inf, np.inf) if alpha == 0 else (estimate, estimate)
    with pytest.warns(FutureWarning, match="will raise a ValueError"):
        res = getattr(t2, name)(alpha=alpha)
    assert_allclose(res, transform(expected))


def test_table2x2_confint_alpha_end_points_degenerate_raises():
    # all events in both rows: the log risk ratio has no variance, the limits
    # would be nan
    t2 = ctab.Table2x2(np.array([[10.0, 0.0], [8.0, 0.0]]), shift_zeros=False)
    with pytest.raises(ValueError, match="alpha must be in the range"):
        t2.riskratio_confint(alpha=0)


@pytest.mark.parametrize("alpha", [True, False])
def test_table2x2_confint_alpha_bool_raises(alpha):
    t2 = ctab.Table2x2(np.array([[10.0, 5.0], [8.0, 12.0]]))
    with pytest.raises(ValueError, match="alpha must be in the range"):
        t2.oddsratio_confint(alpha=alpha)


@pytest.mark.parametrize("exact", [True, False])
@pytest.mark.parametrize("diagonal", [(0,), (1,), (0, 1)])
def test_mcnemar_nan_diagonal_warns(diagonal, exact):
    # the test does not use the diagonal
    table = np.array([[5.0, 3.0], [9.0, 6.0]])
    expected = ctab.mcnemar(table, exact=exact)
    table[diagonal, diagonal] = np.nan
    with pytest.warns(FutureWarning, match="will raise a ValueError"):
        res = ctab.mcnemar(table, exact=exact)
    assert_allclose(res.statistic, expected.statistic)
    assert_allclose(res.pvalue, expected.pvalue)


@pytest.mark.parametrize(
    "index, columns",
    [
        (["exposed", "unexposed"], ["disease", "healthy"]),
        (["a", "b"], ["b", "c"]),
        (["0", "1"], [0, 1]),
    ],
)
def test_Table2x2_different_labels(index, columns):
    # different row and column labels were combined into a larger table
    df = pd.DataFrame([[20, 80], [5, 95]], index=index, columns=columns)
    tab = ctab.Table2x2(df)

    assert_equal(tab.table, [[20, 80], [5, 95]])
    assert list(tab.table_orig.index) == index
    assert list(tab.table_orig.columns) == columns
    # closed forms
    assert_allclose(tab.oddsratio, (20 * 95) / (80 * 5))
    assert_allclose(tab.riskratio, (20 / 100) / (5 / 100))
    se = sqrt(1 / 20 + 1 / 80 + 1 / 5 + 1 / 95)
    z = stats.norm.ppf(0.975)
    assert_allclose(
        tab.oddsratio_confint(),
        (4.75 * np.exp(-z * se), 4.75 * np.exp(z * se)),
    )
    # summary raised a ValueError
    tab.summary()


def test_Table2x2_from_data_different_labels():
    data = pd.DataFrame(
        {
            "exposure": ["exposed"] * 100 + ["unexposed"] * 100,
            "outcome": ["disease"] * 20
            + ["healthy"] * 80
            + ["disease"] * 5
            + ["healthy"] * 95,
        }
    )
    tab = ctab.Table2x2.from_data(data)

    assert_equal(tab.table, [[20, 80], [5, 95]])
    assert_allclose(tab.oddsratio, 4.75)
    assert_allclose(tab.riskratio, 4)
