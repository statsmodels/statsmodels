import numpy as np
from numpy.testing import assert_allclose, assert_equal
import pandas as pd
import pytest

from statsmodels.stats.base import AllPairsResults, HolderTuple


def test_holdertuple():
    with pytest.warns(FutureWarning, match="HolderTuple is deprecated"):
        ht = HolderTuple(statistic=5, pvalue=0.1, text="just something",
                         extra=[1, 2, 4])
    assert_equal(len(ht), 2)
    assert_equal(ht[:], [5, 0.1])
    p, v = ht
    assert_equal([p, v], [5, 0.1])
    p, v = ht[0], ht[1]
    assert_equal([p, v], [5, 0.1])
    assert_equal(list(ht), [5, 0.1])
    assert_equal(np.asarray(ht), [5, 0.1])
    assert_equal(np.asarray(ht).dtype, np.float64)
    x = np.zeros((2, 2))
    x[0] = ht
    assert_equal(x, [[5, 0.1], [0, 0]])

    assert_equal(pd.Series(ht).values, [5, 0.1])
    assert_equal(pd.DataFrame([ht, ht]).values, [[5, 0.1], [5, 0.1]])

    assert_equal(ht.statistic, 5)
    assert_equal(ht.pvalue, 0.1)
    assert_equal(ht.extra, [1, 2, 4])
    assert_equal(ht.text, "just something")


@pytest.mark.parametrize(
    "method, name",
    [
        ("bonf", "Bonferroni"),
        ("Bonferroni", "Bonferroni"),
        ("holm", "Holm"),
        ("HS", "Holm-Sidak"),
        ("holm-sidak", "Holm-Sidak"),
        ("fdr_i", "FDR Benjamini-Hochberg"),
    ],
)
def test_allpairsresults_summary_method_alias(method, name):
    # The summary raised a KeyError for the aliases of the methods that
    # multipletests accepts
    pvals_raw = np.array([0.01, 0.2, 0.03])
    all_pairs = [(0, 1), (0, 2), (1, 2)]
    res = AllPairsResults(pvals_raw, all_pairs, multitest_method=method)
    text = res.summary()
    assert text.startswith(f"Corrected p-values using {name} p-value correction")
    assert str(res) == text
    for p in res.pval_corrected():
        assert f"{p:6.4g}" in text
    if name == "Bonferroni":
        # three comparisons, p * 3
        expected = ["(0, 1)    0.03", "(0, 2)     0.6", "(1, 2)    0.09"]
        assert text.splitlines()[-3:] == expected


def test_allpairsresults_summary_unknown_method():
    res = AllPairsResults([0.01, 0.2], [(0, 1), (0, 2)], multitest_method="bogus")
    with pytest.raises(ValueError, match="method must be one of"):
        res.summary()


def test_allpairsresults_summary_pval_table():
    pvals_raw = np.array([0.01, 0.2, 0.03])
    all_pairs = [(0, 1), (0, 2), (1, 2)]
    levels = ["a", "b", "c"]
    res = AllPairsResults(pvals_raw, all_pairs, levels=levels)

    import statsmodels.stats.multitest as smt
    expected_corrected = smt.multipletests(pvals_raw, method="hs")[1]
    assert_equal(res.pval_corrected(), expected_corrected)

    table = res.pval_table()
    assert table.shape == (3, 3)
    for (i, j), p in zip(all_pairs, expected_corrected, strict=True):
        assert_equal(table[i, j], p)
    # entries with no corresponding pair stay at the default fill value
    assert table[1, 0] == 0

    text = res.summary()
    assert str(res) == text
    for name, p in zip(res.all_pairs_names, expected_corrected, strict=True):
        assert name in text
        assert f"{p:6.4g}" in text
    assert res.all_pairs_names == ["a-b", "a-c", "b-c"]


def test_allpairsresults_n_levels_and_method():
    # comparisons of two treatments with a control, level 0
    pvals_raw = [0.01, 0.2]
    all_pairs = [(0, 1), (0, 2)]
    res = AllPairsResults(pvals_raw, all_pairs, multitest_method="b")
    assert res.n_levels == 3
    assert res.all_pairs_names == ["(0, 1)", "(0, 2)"]
    # Bonferroni multiplies by the number of comparisons
    assert_allclose(res.pval_corrected(), [0.02, 0.4], rtol=1e-12)
    # a method given as argument replaces the default of the instance
    holm = res.pval_corrected(method="holm")
    assert_allclose(holm, [0.02, 0.2], rtol=1e-12)
    sidak = res.pval_corrected(method="s")
    assert_allclose(sidak, 1 - (1 - np.array(pvals_raw)) ** 2, rtol=1e-12)

    # the number of levels can be larger than the levels in the pairs
    res5 = AllPairsResults(pvals_raw, all_pairs, multitest_method="b", n_levels=5)
    assert res5.n_levels == 5
    table = res5.pval_table()
    assert table.shape == (5, 5)
    expected = np.zeros((5, 5))
    expected[0, 1:3] = [0.02, 0.4]
    assert_allclose(table, expected, rtol=1e-12)


def test_results_store_str():
    # ResultsStore is the container of the intermediate results of the
    # diagnostic tests
    import statsmodels.api as sm
    from statsmodels.stats import diagnostic

    rng = np.random.default_rng(20261131)
    x = sm.add_constant(rng.standard_normal((40, 2)))
    y = x @ [1.0, 0.5, 0.0] + rng.standard_normal(40) * np.linspace(0.5, 2, 40)
    res_x = sm.OLS(y, x[:, :2]).fit()
    res_z = sm.OLS(y, x[:, [0, 2]]).fit()
    store = diagnostic.compare_j(res_x, res_z, store=True).res_store
    assert isinstance(store, diagnostic.ResultsStore)
    # the class name is the default text
    assert str(store) == "ResultsStore"

    gq = diagnostic.het_goldfeldquandt(y, x, store=True)
    store = gq.res_store
    resols1, resols2 = store.resols1, store.resols2
    fval = (resols2.ssr / resols2.df_resid) / (resols1.ssr / resols1.df_resid)
    assert_allclose(store.fval, fval, rtol=1e-12)
    text = str(store)
    assert text.startswith("The Goldfeld-Quandt test")
    assert f"F-statistic ={fval:8.4f}" in text


def test_holdertuple2():
    with pytest.warns(FutureWarning, match="HolderTuple is deprecated"):
        ht = HolderTuple(tuple_=("statistic", "extra"), statistic=5, pvalue=0.1,
                         text="just something", extra=[1, 2, 4])
    assert_equal(len(ht), 2)
    assert_equal(ht[:], [5, [1, 2, 4]])
    p, v = ht
    assert_equal([p, v], [5, [1, 2, 4]])
    p, v = ht[0], ht[1]
    assert_equal([p, v], [5, [1, 2, 4]])
    assert_equal(list(ht), [5, [1, 2, 4]])

    x = np.asarray(ht, dtype=object)
    assert_equal(x, np.asarray([5, [1, 2, 4]], dtype=object))
    assert_equal(x.dtype, np.dtype("O"))
    # assert_equal(pd.Series(ht).values, [5, [1, 2, 4]])
    # assert_equal(pd.Series(ht).dtype, np.dtype('O'))

    assert_equal(ht.statistic, 5)
    assert_equal(ht.pvalue, 0.1)
    assert_equal(ht.extra, [1, 2, 4])
    assert_equal(ht.text, "just something")
