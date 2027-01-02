from statsmodels.compat.pandas import assert_frame_equal

from pathlib import Path

from numpy.testing import (
    assert_array_almost_equal,
    assert_equal,
)
import pandas as pd
import pytest

import statsmodels.formula
from statsmodels.formula._manager import HAVE_FORMULAIC, HAVE_PATSY
from statsmodels.stats.anova import AnovaRM
from statsmodels.tools.sm_exceptions import SingularMatrixWarning

CURRENT_PATH = Path(__file__).resolve().parent
ANOVA_RM_DATA = Path(CURRENT_PATH).joinpath("results", "anova-rm-test-data.csv")

data = pd.read_csv(ANOVA_RM_DATA)
data["DV"] = data["DV"].astype("int")


def test_single_factor_repeated_measures_anova():
    """
    Testing single factor repeated measures anova
    Results reproduces R `ezANOVA` function from library ez
    """
    df = AnovaRM(data.iloc[:16, :], "DV", "id", within=["B"]).fit()
    a = [[1, 7, 22.4, 0.002125452]]
    assert_array_almost_equal(df.anova_table.iloc[:, [1, 2, 0, 3]].values, a, decimal=5)

    text = df.summary().as_text()
    assert str(df) == text
    for col in df.anova_table.columns:
        assert col in text
    for term in df.anova_table.index:
        assert str(term) in text


def test_two_factors_repeated_measures_anova():
    """
    Testing two factors repeated measures anova
    Results reproduces R `ezANOVA` function from library ez
    """
    df = AnovaRM(data.iloc[:48, :], "DV", "id", within=["A", "B"]).fit()
    a = [
        [1, 7, 40.14159, 3.905263e-04],
        [2, 14, 29.21739, 1.007549e-05],
        [2, 14, 17.10545, 1.741322e-04],
    ]
    assert_array_almost_equal(df.anova_table.iloc[:, [1, 2, 0, 3]].values, a, decimal=5)


def test_three_factors_repeated_measures_anova():
    """
    Testing three factors repeated measures anova
    Results reproduces R `ezANOVA` function from library ez
    """
    df = AnovaRM(data, "DV", "id", within=["A", "B", "D"]).fit()
    a = [
        [1, 7, 8.7650709, 0.021087505],
        [2, 14, 8.4985785, 0.003833921],
        [1, 7, 20.5076546, 0.002704428],
        [2, 14, 0.8457797, 0.450021759],
        [1, 7, 21.7593382, 0.002301792],
        [2, 14, 6.2416695, 0.011536846],
        [2, 14, 5.4253359, 0.018010647],
    ]
    assert_array_almost_equal(df.anova_table.iloc[:, [1, 2, 0, 3]].values, a, decimal=5)


def test_repeated_measures_invalid_factor_name():
    """
    Test with a factor name of 'C', which conflicts with patsy.
    """
    with pytest.raises(ValueError):
        AnovaRM(data.iloc[:16, :], "DV", "id", within=["C"])


@pytest.mark.parametrize("within", [None, [], ()], ids=["None", "list", "tuple"])
def test_repeated_measures_no_within_factor(within):
    # None raised TypeError from the check for the factor name "C", and an
    # empty list the misleading error about more than one observation per
    # subject and cell
    match = "within must be a list of the within-subject factors"
    with pytest.raises(ValueError, match=match):
        AnovaRM(data.iloc[:16, :], "DV", "id", within=within)
    with pytest.raises(ValueError, match=match):
        AnovaRM(data.iloc[:16, :], "DV", "id")


def test_repeated_measures_collinearity():
    data1 = data.iloc[:48, :].copy()
    data1["E"] = data1["A"]
    with pytest.raises(ValueError):
        AnovaRM(data1, "DV", "id", within=["A", "E"])


def test_repeated_measures_unbalanced_data():
    with pytest.raises(ValueError):
        AnovaRM(data.iloc[1:48, :], "DV", "id", within=["A", "B"])


def test_repeated_measures_missing_cell():
    # Every subject lacks the same cell, so all observed cells have the same
    # count, but one combination of the levels of A and B has no data
    sub = data.iloc[:48, :]
    keep = ~((sub["A"] == sub["A"].iloc[0]) & (sub["B"] == sub["B"].iloc[0]))
    sub = sub.loc[keep]
    sub = sub.loc[~sub.duplicated(subset=["id", "A", "B"])]
    with pytest.raises(ValueError, match="Data is unbalanced"):
        AnovaRM(sub, "DV", "id", within=["A", "B"])


@pytest.mark.parametrize("aggregate_func", [None, "mean"])
def test_repeated_measures_incomplete_subjects(aggregate_func):
    # Subject 1 has no observation at level b and subject 2 none at level a,
    # so both levels have 5 observations of 6 subjects
    df = pd.DataFrame(
        {
            "id": [1, 2, 3, 3, 4, 4, 5, 5, 6, 6],
            "A": ["a", "b"] * 5,
            "DV": [4.1, -3.34, 1.48, 1.9, -1.98, -1.37, -2.41, -0.75, -0.16, 0.11],
        }
    )
    model = AnovaRM(df, "DV", "id", within=["A"], aggregate_func=aggregate_func)
    with pytest.raises(ValueError, match="Every subject needs one observation"):
        model.fit()
    # without the two incomplete subjects the F statistic is the squared
    # statistic of the paired t test, 5.537839 in R t.test(..., paired=TRUE)
    table = AnovaRM(df.iloc[2:], "DV", "id", within=["A"]).fit().anova_table
    assert table.loc["A", "F Value"] == pytest.approx(5.537839, rel=1e-6)
    assert table.loc["A", "Den DF"] == pytest.approx(3)


def test_repeated_measures_between_subject_factor_collinear():
    # Each subject is observed at only one level of A, so A is a between
    # subject factor and the subject dummies span its column. The design has
    # 5 columns (intercept, A and 3 subject columns) and rank 4.
    df = pd.DataFrame(
        {
            "id": [1, 2, 3, 4],
            "A": ["a1", "a1", "a2", "a2"],
            "DV": [1.0, 2.0, 4.0, 3.5],
        }
    )
    model = AnovaRM(df, "DV", "id", within=["A"])
    with pytest.warns(SingularMatrixWarning):
        with pytest.raises(ValueError, match="Independent variables are collinear"):
            model.fit()


def test_repeated_measures_aggregation():
    df1 = AnovaRM(data, "DV", "id", within=["A", "B", "D"]).fit()
    double_data = pd.concat([data, data], axis=0)
    df2 = AnovaRM(
        double_data, "DV", "id", within=["A", "B", "D"], aggregate_func=pd.Series.mean
    ).fit()

    assert_frame_equal(df1.anova_table, df2.anova_table)


def test_repeated_measures_aggregation_one_subject_duplicated():
    df1 = AnovaRM(data, "DV", "id", within=["A", "B", "D"]).fit()
    data2 = pd.concat([data, data.loc[data["id"] == "1", :]], axis=0)
    data2 = data2.reset_index()
    df2 = AnovaRM(
        data2, "DV", "id", within=["A", "B", "D"], aggregate_func=pd.Series.mean
    ).fit()

    assert_frame_equal(df1.anova_table, df2.anova_table)


def test_repeated_measures_aggregate_func():
    double_data = pd.concat([data, data], axis=0)
    with pytest.raises(ValueError):
        AnovaRM(double_data, "DV", "id", within=["A", "B", "D"])

    m1 = AnovaRM(
        double_data, "DV", "id", within=["A", "B", "D"], aggregate_func=pd.Series.mean
    )
    m2 = AnovaRM(
        double_data, "DV", "id", within=["A", "B", "D"], aggregate_func=pd.Series.median
    )

    with pytest.raises(AssertionError):
        assert_equal(m1.aggregate_func, m2.aggregate_func)
    assert_frame_equal(m1.fit().anova_table, m2.fit().anova_table)


def test_repeated_measures_aggregate_func_mean():
    double_data = pd.concat([data, data], axis=0)
    m1 = AnovaRM(
        double_data, "DV", "id", within=["A", "B", "D"], aggregate_func=pd.Series.mean
    )

    m2 = AnovaRM(double_data, "DV", "id", within=["A", "B", "D"], aggregate_func="mean")

    assert_equal(m1.aggregate_func, m2.aggregate_func)


def test_repeated_measures_aggregate_compare_with_ezANOVA():
    # Results should reproduces those from R's `ezANOVA` (library ez).
    ez = pd.DataFrame(
        {
            "F Value": [
                8.7650709,
                8.4985785,
                20.5076546,
                0.8457797,
                21.7593382,
                6.2416695,
                5.4253359,
            ],
            "Num DF": [1, 2, 1, 2, 1, 2, 2],
            "Den DF": [7, 14, 7, 14, 7, 14, 14],
            "Pr > F": [
                0.021087505,
                0.003833921,
                0.002704428,
                0.450021759,
                0.002301792,
                0.011536846,
                0.018010647,
            ],
        },
        index=pd.Index(["A", "B", "D", "A:B", "A:D", "B:D", "A:B:D"]),
    )
    ez = ez[["F Value", "Num DF", "Den DF", "Pr > F"]]

    double_data = pd.concat([data, data], axis=0)
    df = (
        AnovaRM(
            double_data,
            "DV",
            "id",
            within=["A", "B", "D"],
            aggregate_func=pd.Series.mean,
        )
        .fit()
        .anova_table
    )

    assert_frame_equal(ez, df, check_dtype=False)


@pytest.mark.parametrize(("subject", "factor"), [("id", "Aid"), ("S", "A")])
def test_subject_name_is_part_of_a_term(subject, factor):
    # The terms are strings such as "C(side, Sum)". Factors were left out of
    # the table if the name of the subject column occurred anywhere in them.
    expected = AnovaRM(data, "DV", "id", within=["A", "B", "D"]).fit().anova_table
    df = data.rename(columns={"id": subject, "A": factor})
    res = AnovaRM(df, "DV", subject, within=[factor, "B", "D"]).fit()
    expected.index = expected.index.str.replace("A", factor)
    assert_frame_equal(res.anova_table, expected)


ENGINES = (["patsy"] if HAVE_PATSY else []) + (["formulaic"] if HAVE_FORMULAIC else [])


@pytest.fixture(params=ENGINES)
def engine(request, monkeypatch):
    monkeypatch.setattr(statsmodels.formula.options, "formula_engine", request.param)
    return request.param


@pytest.mark.thread_unsafe(reason="changes the global formula engine")
@pytest.mark.parametrize("within", [["D", "B", "A"], ["B", "D", "A"], ["B", "A", "D"]])
def test_within_factors_not_in_sorted_order(engine, within):
    # formulaic keys the terms by objects that a string finds only if the
    # factors of the interaction are in sorted order: a KeyError otherwise.
    expected = AnovaRM(data, "DV", "id", within=["A", "B", "D"]).fit().anova_table
    res = AnovaRM(data, "DV", "id", within=within).fit().anova_table
    # the rows list the factors in the order of within, as with patsy
    pos = {name: i for i, name in enumerate(within)}
    expected.index = [
        ":".join(sorted(label.split(":"), key=pos.get)) for label in expected.index
    ]
    assert_frame_equal(res.loc[expected.index], expected)
    assert len(res) == len(expected)
