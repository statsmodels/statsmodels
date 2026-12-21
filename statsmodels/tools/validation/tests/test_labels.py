import linecache
import warnings

import numpy as np
from numpy.testing import assert_allclose
import pandas as pd
from pandas.testing import assert_frame_equal, assert_index_equal, assert_series_equal
import pytest

from statsmodels import option_context
from statsmodels.tools.sm_exceptions import LabelMatchingWarning
from statsmodels.tools.validation import LabelMatch, is_default_index, match_by_labels

OPTION = "future.match_labels"
ABC = ["a", "b", "c"]
HOW = (
    "To keep pairing by position, pass arrays (for example with .to_numpy()); "
    "to match by label now, call "
    'statsmodels.set_option("future.match_labels", True).'
)


def difference(x, y, **kwargs):
    # A function that pairs two inputs as the converted functions will: it
    # computes with arrays and labels its result only if the inputs were
    # matched by label
    m = match_by_labels(x, y, names=["x", "y"], func="difference", **kwargs)
    first, second = m.arrays
    result = np.asarray(first, dtype=float) - np.asarray(second, dtype=float)
    return m.wrap(result) if m.matched else result


def by_position(x, y):
    return np.asarray(x, dtype=float) - np.asarray(y, dtype=float)


def by_label(x, y):
    # pandas selection by label, independent of match_by_labels
    y = y.loc[x.index] if isinstance(y, pd.Series) else y
    return pd.Series(by_position(x, y), index=x.index, name=x.name)


@pytest.mark.parametrize(
    "index, expected",
    [
        (pd.RangeIndex(3), True),
        (pd.RangeIndex(0), True),
        (pd.RangeIndex(3, name="obs"), True),
        (pd.RangeIndex(0, 1, 2), True),
        (pd.Index([0, 1, 2], dtype=np.int64), True),
        (pd.Index([0, 1, 2], dtype=np.uint8), True),
        (pd.Index([0, 1, 2], dtype="Int64"), True),
        (pd.RangeIndex(1, 4), False),
        (pd.RangeIndex(0, 6, 2), False),
        (pd.RangeIndex(2, -1, -1), False),
        (pd.Index([2, 0, 1]), False),
        (pd.Index([0, 1, 1]), False),
        (pd.Index([0, 1, None], dtype="Int64"), False),
        (pd.Index([0.0, 1.0, 2.0]), False),
        (pd.Index(["0", "1", "2"]), False),
        (pd.Index([False, True]), False),
        (pd.MultiIndex.from_tuples([(0, 0), (1, 1)]), False),
        ([0, 1, 2], False),
        (np.arange(3), False),
        (None, False),
    ],
)
def test_is_default_index(index, expected):
    assert is_default_index(index) is expected


X = pd.Series([1.0, 2.0, 3.0], index=ABC, name="v")
# Inputs paired with X whose result is the same by label and by position
SAME = {
    "equal labels": pd.Series([10.0, 20.0, 30.0], index=ABC),
    "default index": pd.Series([10.0, 20.0, 30.0]),
    "materialized default index": pd.Series([10.0, 20.0, 30.0], index=[0, 1, 2]),
    "ndarray": np.array([10.0, 20.0, 30.0]),
    "list": [10.0, 20.0, 30.0],
    "scalar": 5.0,
}


@pytest.mark.parametrize("option", [False, True])
@pytest.mark.parametrize("case", list(SAME))
def test_same_result_no_warning(case, option):
    y = SAME[case]
    with option_context(OPTION, option), warnings.catch_warnings():
        warnings.simplefilter("error")
        m = match_by_labels(X, y, names=["x", "y"], func="difference")
        result = difference(X, y)
    assert m.arrays[0] is X
    assert m.arrays[1] is y
    assert m.matched is option
    assert_index_equal(m.labels, X.index)
    expected = by_position(X, y)
    if option:
        # The Series name is kept only if all Series inputs have it
        name = None if isinstance(y, pd.Series) else X.name
        assert_series_equal(result, pd.Series(expected, index=X.index, name=name))
    else:
        assert isinstance(result, np.ndarray)
        assert_allclose(result, expected, rtol=1e-15)


def test_reordered_labels_option_off():
    y = pd.Series([30.0, 10.0, 20.0], index=["c", "a", "b"])
    with option_context(OPTION, False):
        with pytest.warns(LabelMatchingWarning) as record:
            result = difference(X, y)
    assert len(record) == 1
    assert str(record[0].message) == (
        "difference pairs labelled inputs by position. After statsmodels 0.18 "
        "is released it will match them by label, and here the result changes: "
        "y.index has the labels of x.index in another order and will be "
        f"reordered. {HOW}"
    )
    # The warning points at the call of the function that uses the helper
    assert record[0].filename == __file__
    source = linecache.getline(__file__, record[0].lineno).strip()
    assert source == "result = difference(X, y)"
    assert isinstance(result, np.ndarray)
    assert_allclose(result, [-29.0, -8.0, -17.0], rtol=1e-15)
    assert_allclose(result, by_position(X, y), rtol=1e-15)


@pytest.mark.parametrize("always", [False, True])
def test_reordered_labels_matched(always):
    y = pd.Series([30.0, 10.0, 20.0], index=["c", "a", "b"], name="w")
    with option_context(OPTION, not always), warnings.catch_warnings():
        warnings.simplefilter("error")
        m = match_by_labels(X, y, names=["x", "y"], func="difference", always=always)
        result = difference(X, y, always=always)
    assert m.matched
    assert m.arrays[0] is X
    assert_series_equal(m.arrays[1], y.loc[ABC])
    assert_index_equal(m.labels, X.index)
    expected = by_label(X, y)
    assert_allclose(expected, [-9.0, -18.0, -27.0], rtol=1e-15)
    # The names of the Series differ, so the result has none
    assert_series_equal(result, expected.rename(None))


def test_different_labels_option_off():
    y = pd.Series([10.0, 20.0, 30.0], index=["a", "b", "d"])
    with option_context(OPTION, False), pytest.warns(LabelMatchingWarning) as record:
        result = difference(X, y)
    assert str(record[0].message) == (
        "difference pairs labelled inputs by position. After statsmodels 0.18 "
        "is released it will match them by label, and here the result changes: "
        "y.index and x.index have different labels ('d' only in y.index; 'c' "
        f"only in x.index), which will raise a ValueError. {HOW}"
    )
    assert_allclose(result, by_position(X, y), rtol=1e-15)


@pytest.mark.parametrize("option, always", [(True, False), (False, True)])
def test_different_labels_raise(option, always):
    y = pd.Series([10.0, 20.0, 30.0], index=["a", "b", "d"])
    expected = (
        "difference: y.index and x.index have different labels ('d' only in "
        "y.index; 'c' only in x.index). Inputs with labels are matched by "
        "label; to pair them by position, pass arrays (for example with "
        ".to_numpy())."
    )
    with option_context(OPTION, option):
        with pytest.raises(ValueError) as excinfo:
            difference(X, y, always=always)
    assert str(excinfo.value) == expected


@pytest.mark.parametrize(
    "y_index, shown",
    [
        (["a", "b"], "'c' only in x.index"),
        (["a", "b", "c", "d"], "'d' only in y.index"),
        (list("vwxyz"), "'v', 'w', 'x', ... only in y.index; 'a', 'b', 'c' only in"),
    ],
)
def test_different_labels_shown(y_index, shown):
    y = pd.Series(np.arange(len(y_index), dtype=float), index=y_index)
    with option_context(OPTION, True), pytest.raises(ValueError, match=shown):
        match_by_labels(X, y, names=["x", "y"], func="difference")


def test_default_index_with_same_labels_is_matched():
    # A default index next to the labels 0, 1, 2 in another order, for
    # example after DataFrame.sample, is matched by label
    x = pd.Series([1.0, 2.0, 3.0], index=[2, 0, 1])
    y = pd.Series([10.0, 20.0, 30.0])
    with option_context(OPTION, False):
        with pytest.warns(LabelMatchingWarning, match=r"y\.index has the labels of x"):
            off = difference(x, y)
    assert_allclose(off, [-9.0, -18.0, -27.0], rtol=1e-15)
    with option_context(OPTION, True):
        on = difference(x, y)
    assert_series_equal(on, by_label(x, y))
    assert_allclose(on, [-29.0, -8.0, -17.0], rtol=1e-15)
    # The first labels that are not a default index are the reference, also
    # if a default index comes first
    with option_context(OPTION, True):
        m = match_by_labels(y, x, names=["y", "x"], func="difference")
    assert_index_equal(m.labels, x.index)
    assert_series_equal(m.arrays[0], y.loc[[2, 0, 1]])
    assert m.arrays[1] is x


MI = pd.MultiIndex.from_tuples([(1, "a"), (1, "b"), (2, "a")])
DATES = pd.date_range("2020-01-01", periods=3)


@pytest.mark.parametrize(
    "x_index, y_index, reordered",
    [
        (MI, MI[[2, 0, 1]], True),
        (MI, pd.Index(["x", "y", "z"]), False),
        (pd.Index(["x", "y", "z"]), MI, False),
        (DATES, DATES[[1, 2, 0]], True),
        (DATES, DATES.tz_localize("UTC"), False),
        (pd.Index([1, 2, 3]), pd.Index([3.0, 1.0, 2.0]), True),
    ],
    ids=["multi", "multi-flat", "flat-multi", "dates", "tz", "int-float"],
)
def test_index_types(x_index, y_index, reordered):
    x = pd.Series([1.0, 2.0, 3.0], index=x_index)
    y = pd.Series([10.0, 20.0, 30.0], index=y_index)
    with option_context(OPTION, False), pytest.warns(LabelMatchingWarning) as record:
        m = match_by_labels(x, y, names=["x", "y"], func="f")
    assert m.arrays[1] is y
    if reordered:
        text = "y.index has the labels of x.index in another order and will be"
    else:
        text = "y.index and x.index have different labels"
    assert text in str(record[0].message)
    with option_context(OPTION, True):
        if reordered:
            m = match_by_labels(x, y, names=["x", "y"], func="f")
            assert_series_equal(m.arrays[1], y.loc[x_index])
        else:
            with pytest.raises(ValueError, match=r"f: y\.index and x\.index have diff"):
                match_by_labels(x, y, names=["x", "y"], func="f")


@pytest.mark.parametrize("option", [False, True])
def test_identical_duplicate_labels(option):
    x = pd.Series([1.0, 2.0, 3.0], index=["a", "a", "b"])
    y = pd.Series([10.0, 20.0, 30.0], index=["a", "a", "b"])
    with option_context(OPTION, option), warnings.catch_warnings():
        warnings.simplefilter("error")
        result = difference(x, y)
    assert_allclose(result, [-9.0, -18.0, -27.0], rtol=1e-15)


@pytest.mark.parametrize(
    "x_index, y_index",
    [
        (["a", "a", "b"], ["a", "b", "a"]),
        (["a", "a", "b"], ["a", "b", "b"]),
        (["a", "b"], ["a", "b", "a"]),
    ],
)
def test_duplicate_labels_cannot_be_matched(x_index, y_index):
    x = pd.Series(np.ones(len(x_index)), index=x_index)
    y = pd.Series(np.ones(len(y_index)), index=y_index)
    with option_context(OPTION, False), pytest.warns(LabelMatchingWarning) as record:
        m = match_by_labels(x, y, names=["x", "y"], func="difference")
    assert m.arrays[1] is y
    assert (
        "y.index has the labels of x.index in another order with duplicate "
        "labels, which will raise a ValueError" in str(record[0].message)
    )
    with option_context(OPTION, True), pytest.raises(ValueError) as excinfo:
        match_by_labels(x, y, names=["x", "y"], func="difference")
    assert str(excinfo.value) == (
        "difference: y.index has the labels of x.index in another order, but "
        "they cannot be matched because the labels are not unique. To pair "
        "them by position, pass arrays (for example with .to_numpy())."
    )


def test_duplicate_labels_different_set():
    x = pd.Series([1.0, 2.0, 3.0], index=["a", "a", "b"])
    y = pd.Series([1.0, 2.0, 3.0], index=["a", "a", "c"])
    with option_context(OPTION, True), pytest.raises(ValueError, match="'c' only"):
        match_by_labels(x, y, names=["x", "y"], func="difference")


def test_three_inputs_one_warning():
    y = pd.Series([1.0, 2.0, 3.0], index=["b", "c", "a"])
    z = pd.Series([1.0, 2.0, 3.0], index=["a", "b", "z"])
    names = ["x", "y", "z"]
    with option_context(OPTION, False), pytest.warns(LabelMatchingWarning) as record:
        m = match_by_labels(X, y, z, names=names, func="three")
    assert len(record) == 1
    message = str(record[0].message)
    assert message.startswith("three pairs labelled inputs by position.")
    assert (
        "y.index has the labels of x.index in another order and will be "
        "reordered; z.index and x.index have different labels" in message
    )
    assert all(out is obj for out, obj in zip(m.arrays, (X, y, z), strict=True))
    with option_context(OPTION, True), pytest.raises(ValueError, match="three: z"):
        match_by_labels(X, y, z, names=names, func="three")
    z = pd.Series([1.0, 2.0, 3.0], index=["c", "b", "a"])
    with option_context(OPTION, True):
        m = match_by_labels(X, y, z, names=names, func="three")
    assert_series_equal(m.arrays[1], y.loc[ABC])
    assert_series_equal(m.arrays[2], z.loc[ABC])


def test_columns_axis_1():
    x = pd.DataFrame([[1.0, 2.0], [3.0, 4.0]], columns=["u", "v"], index=["r", "s"])
    # The row labels are not checked on axis 1
    y = pd.DataFrame([[20.0, 10.0], [40.0, 30.0]], columns=["v", "u"], index=["p", "q"])
    with option_context(OPTION, False), pytest.warns(LabelMatchingWarning) as record:
        m = match_by_labels(x, y, names=["x", "y"], func="f", axis=1)
    assert "y.columns has the labels of x.columns in another order" in str(
        record[0].message
    )
    assert m.arrays[1] is y
    with option_context(OPTION, True):
        m = match_by_labels(x, y, names=["x", "y"], func="f", axis=1)
    assert m.arrays[0] is x
    assert_frame_equal(m.arrays[1], y[["u", "v"]])
    assert_allclose(m.arrays[1], [[10.0, 20.0], [30.0, 40.0]], rtol=1e-15)
    assert_index_equal(m.labels, x.columns)


@pytest.mark.parametrize("option", [False, True])
def test_series_has_no_columns(option):
    x = pd.DataFrame([[1.0, 2.0]], columns=["u", "v"])
    y = pd.Series([2.0, 1.0], index=["v", "u"])
    with option_context(OPTION, option), warnings.catch_warnings():
        warnings.simplefilter("error")
        m = match_by_labels(x, y, names=["x", "y"], func="f", axis=1)
    assert m.arrays[1] is y


def test_square_with_reference():
    values = np.array([[3.0, 1.0, 2.0], [1.0, 4.0, 0.5], [2.0, 0.5, 5.0]])
    cov = pd.DataFrame(values, index=["c", "a", "b"], columns=["c", "a", "b"])
    kwargs = {
        "names": ["cov"],
        "func": "f",
        "reference": ABC,
        "reference_name": "the variable names",
        "axis": (0, 1),
    }
    with option_context(OPTION, False), pytest.warns(LabelMatchingWarning) as record:
        m = match_by_labels(cov, **kwargs)
    assert (
        "cov.index has the labels of the variable names in another order and "
        "will be reordered; cov.columns has the labels of the variable names in "
        "another order and will be reordered" in str(record[0].message)
    )
    assert m.arrays[0] is cov
    with option_context(OPTION, True):
        m = match_by_labels(cov, **kwargs)
    assert_frame_equal(m.arrays[0], cov.loc[ABC, ABC])
    assert_index_equal(m.labels, pd.Index(ABC))
    # Square: a 2-d result has the reference labels on both axes
    wrapped = m.wrap(np.eye(3))
    assert_frame_equal(wrapped, pd.DataFrame(np.eye(3), index=ABC, columns=ABC))


def test_square_reference_from_series():
    var = pd.Series([1.0, 2.0, 3.0], index=ABC)
    cov = pd.DataFrame(np.diag([3.0, 1.0, 2.0]), index=list("cab"), columns=list("bca"))
    with option_context(OPTION, True):
        m = match_by_labels(var, cov, names=["var", "cov"], func="f", axis=(0, 1))
    assert m.arrays[0] is var
    assert_frame_equal(m.arrays[1], cov.loc[ABC, ABC])
    expected = [[0.0, 0.0, 1.0], [2.0, 0.0, 0.0], [0.0, 3.0, 0.0]]
    assert_frame_equal(m.arrays[1], pd.DataFrame(expected, index=ABC, columns=ABC))


def test_axis_per_array_with_reference():
    params = pd.Series([1.0, 2.0], index=["const", "x1"])
    exog = pd.DataFrame({"x1": [1.0, 2.0, 3.0], "const": [1.0, 1.0, 1.0]})
    kwargs = {
        "names": ["params", "exog"],
        "func": "predict",
        "reference": ["const", "x1"],
        "reference_name": "the parameter names",
        "axis": [0, 1],
    }
    with option_context(OPTION, False), pytest.warns(LabelMatchingWarning) as record:
        m = match_by_labels(params, exog, **kwargs)
    assert "exog.columns has the labels of the parameter names in another order" in str(
        record[0].message
    )
    off = np.asarray(m.arrays[1]) @ np.asarray(m.arrays[0])
    assert_allclose(off, [3.0, 4.0, 5.0], rtol=1e-15)
    with option_context(OPTION, True):
        m = match_by_labels(params, exog, **kwargs)
    assert m.arrays[0] is params
    assert_frame_equal(m.arrays[1], exog[["const", "x1"]])
    on = np.asarray(m.arrays[1]) @ np.asarray(m.arrays[0])
    assert_allclose(on, exog["const"] + 2 * exog["x1"], rtol=1e-15)


@pytest.mark.parametrize("as_index", [False, True])
def test_reference_reorders(as_index):
    reference = pd.Index(ABC, name="var") if as_index else ABC
    x = pd.Series([3.0, 1.0, 2.0], index=["c", "a", "b"])
    with option_context(OPTION, True):
        m = match_by_labels(x, names=["x"], func="f", reference=reference)
    assert_series_equal(m.arrays[0], x.loc[ABC])
    assert_index_equal(m.labels, pd.Index(reference))
    assert_series_equal(
        m.wrap(np.array([1.0, 2.0, 3.0])),
        pd.Series([1.0, 2.0, 3.0], index=pd.Index(reference)),
    )


@pytest.mark.parametrize(
    "reference_name, shown", [(None, "the reference labels"), ("names", "names")]
)
def test_reference_different(reference_name, shown):
    x = pd.Series([1.0, 2.0, 3.0], index=["a", "b", "d"])
    kwargs = {
        "names": ["x"],
        "func": "f",
        "reference": ABC,
        "reference_name": reference_name,
    }
    with option_context(OPTION, False), pytest.warns(LabelMatchingWarning) as record:
        match_by_labels(x, **kwargs)
    assert (
        f"x.index and {shown} have different labels ('d' only in x.index; 'c' "
        f"only in {shown}), which will raise a ValueError"
    ) in str(record[0].message)
    with option_context(OPTION, True), pytest.raises(ValueError) as excinfo:
        match_by_labels(x, **kwargs)
    assert str(excinfo.value).startswith(
        f"f: x.index and {shown} have different labels ('d' only in x.index; 'c' "
        f"only in {shown})."
    )


@pytest.mark.parametrize("option", [False, True])
def test_default_reference_is_paired_by_position(option):
    # A model whose data have a default index, and an input with labels
    x = pd.Series([1.0, 2.0, 3.0], index=ABC)
    with option_context(OPTION, option), warnings.catch_warnings():
        warnings.simplefilter("error")
        m = match_by_labels(x, names=["x"], func="f", reference=pd.RangeIndex(3))
    assert m.arrays[0] is x
    assert_index_equal(m.labels, x.index)


def test_default_reference_with_same_labels():
    x = pd.Series([3.0, 1.0, 2.0], index=[2, 0, 1])
    kwargs = {"names": ["x"], "func": "f", "reference": pd.RangeIndex(3)}
    with option_context(OPTION, False):
        with pytest.warns(LabelMatchingWarning, match=r"x\.index has the labels"):
            match_by_labels(x, **kwargs)
    with option_context(OPTION, True):
        m = match_by_labels(x, **kwargs)
    assert_series_equal(m.arrays[0], x.loc[[0, 1, 2]])
    assert_allclose(m.arrays[0], [1.0, 2.0, 3.0], rtol=1e-15)
    assert_index_equal(m.labels, pd.RangeIndex(3))
    # Other labels then differ from the reference
    y = pd.Series([1.0, 2.0, 3.0], index=ABC)
    with option_context(OPTION, True), pytest.raises(ValueError, match=r"f: y\.index"):
        match_by_labels(x, y, names=["x", "y"], func="f", reference=pd.RangeIndex(3))


def test_reference_without_pandas_inputs():
    with option_context(OPTION, True):
        m = match_by_labels(np.ones(3), names=["x"], func="f", reference=ABC)
    assert_series_equal(m.wrap(np.ones(3)), pd.Series(np.ones(3), index=ABC))


@pytest.mark.parametrize("option", [False, True])
@pytest.mark.parametrize("nobs", [2, 3])
def test_only_default_indexes(option, nobs):
    x = pd.Series([1.0, 2.0, 3.0])
    y = pd.Series(np.arange(nobs, dtype=float))
    with option_context(OPTION, option), warnings.catch_warnings():
        warnings.simplefilter("error")
        m = match_by_labels(x, y, names=["x", "y"], func="f")
    assert m.arrays[0] is x
    assert m.arrays[1] is y
    assert_index_equal(m.labels, pd.RangeIndex(3))


def test_nothing_labelled():
    x, y = np.ones(3), [1.0, 2.0, 3.0]
    m = match_by_labels(x, y, names=["x", "y"], func="f")
    assert isinstance(m, LabelMatch)
    assert m.arrays[0] is x
    assert m.arrays[1] is y
    assert m.labels is None
    result = np.arange(3.0)
    assert m.wrap(result) is result


def test_no_inputs():
    m = match_by_labels(names=[], func="f")
    assert m.arrays == ()
    assert m.labels is None


def test_dataframe_keeps_type():
    x = pd.DataFrame({"u": [1.0, 2.0], "v": [3.0, 4.0]}, index=["a", "b"])
    y = pd.DataFrame({"u": [5.0, 6.0], "v": [7.0, 8.0]}, index=["b", "a"])
    with option_context(OPTION, True):
        m = match_by_labels(x, y, names=["x", "y"], func="f")
    assert_frame_equal(m.arrays[1], y.loc[["a", "b"]])
    wrapped = m.wrap(np.asarray(x) - np.asarray(m.arrays[1]))
    expected = x - y  # pandas aligns these, as the labels are the same set
    assert_frame_equal(wrapped, expected)
    assert_allclose(wrapped, [[-5.0, -5.0], [-3.0, -3.0]], rtol=1e-15)


@pytest.mark.parametrize(
    "names, expected",
    [(["v", "v"], "v"), (["v", "w"], None), (["v", None], None), ([None, None], None)],
)
def test_wrap_series_name(names, expected):
    x = pd.Series([1.0, 2.0], index=["a", "b"], name=names[0])
    y = pd.Series([3.0, 4.0], index=["a", "b"], name=names[1])
    m = match_by_labels(x, y, names=["x", "y"], func="f")
    assert m.wrap(np.zeros(2)).name == expected


def test_wrap_name_of_only_series():
    x = pd.DataFrame({"u": [1.0, 2.0]}, index=["a", "b"])
    y = pd.Series([3.0, 4.0], index=["a", "b"], name="w")
    m = match_by_labels(x, y, names=["x", "y"], func="f")
    assert m.wrap(np.zeros(2)).name == "w"
    m = match_by_labels(x, names=["x"], func="f")
    assert m.wrap(np.zeros(2)).name is None


def test_wrap_results():
    x = pd.Series([1.0, 2.0, 3.0], index=ABC, name="v")
    m = match_by_labels(x, np.ones(3), names=["x", "y"], func="f")
    expected = pd.Series([1.0, 2.0, 3.0], index=ABC, name="v")
    low, scalar = m.wrap((np.array([1.0, 2.0, 3.0]), 2.5))
    assert_series_equal(low, expected)
    assert scalar == 2.5
    nested = m.wrap(((np.array([1.0, 2.0, 3.0]),),))
    assert_series_equal(nested[0][0], expected)
    assert_series_equal(m.wrap([1.0, 2.0, 3.0]), expected)
    for unchanged in (
        np.float64(2.5),
        np.array(2.5),
        np.ones(2),
        np.ones((2, 3)),
        np.ones((3, 3, 3)),
        x,
        x.to_frame(),
        "text",
        None,
    ):
        assert m.wrap(unchanged) is unchanged
    assert_frame_equal(
        m.wrap(np.ones((3, 2))), pd.DataFrame(np.ones((3, 2)), index=ABC)
    )


@pytest.mark.parametrize(
    "y_columns, width, expected",
    [
        (["u", "v"], 2, ["u", "v"]),
        (["u", "w"], 2, None),
        (["u", "v"], 3, None),
    ],
)
def test_wrap_columns(y_columns, width, expected):
    x = pd.DataFrame(np.ones((2, 2)), index=["a", "b"], columns=["u", "v"])
    y = pd.DataFrame(np.ones((2, 2)), index=["a", "b"], columns=y_columns)
    m = match_by_labels(x, y, names=["x", "y"], func="f")
    wrapped = m.wrap(np.zeros((2, width)))
    assert_frame_equal(
        wrapped, pd.DataFrame(np.zeros((2, width)), index=["a", "b"], columns=expected)
    )


def test_wrap_columns_ignores_axis_1_inputs():
    x = pd.DataFrame(np.ones((2, 2)), index=["r", "s"], columns=["u", "v"])
    m = match_by_labels(x, names=["x"], func="f", axis=1)
    assert_index_equal(m.labels, x.columns)
    wrapped = m.wrap(np.zeros((2, 2)))
    assert_frame_equal(wrapped, pd.DataFrame(np.zeros((2, 2)), index=["u", "v"]))


def test_warning_class():
    assert issubclass(LabelMatchingWarning, FutureWarning)


def test_warning_is_an_error_in_the_test_suite():
    # pyproject.toml turns the warning into an error, so that a test that
    # pairs labelled inputs by position without expecting it fails
    y = pd.Series([30.0, 10.0, 20.0], index=["c", "a", "b"])
    with option_context(OPTION, False), pytest.raises(LabelMatchingWarning):
        difference(X, y)


def test_stacklevel():
    y = pd.Series([30.0, 10.0, 20.0], index=["c", "a", "b"])

    def inner(x, y):
        return match_by_labels(x, y, names=["x", "y"], func="f", stacklevel=3)

    def outer(x, y):
        return inner(x, y)

    with option_context(OPTION, False), pytest.warns(LabelMatchingWarning) as record:
        outer(X, y)
    assert record[0].filename == __file__
    assert linecache.getline(__file__, record[0].lineno).strip() == "outer(X, y)"


@pytest.mark.parametrize(
    "kwargs, error, match",
    [
        ({"names": ["x"]}, ValueError, "names must be a sequence with one name"),
        ({"names": "xy"}, ValueError, "names must be a sequence with one name"),
        ({"names": ["x", 1]}, TypeError, "names must be a string"),
        ({"func": 1}, TypeError, "func must be a string"),
        ({"reference_name": 1}, TypeError, "reference_name must be a string"),
        ({"always": "yes"}, TypeError, "always must be a bool"),
        ({"stacklevel": 1.0}, TypeError, "stacklevel must be integer_like"),
        ({"stacklevel": 0}, ValueError, "stacklevel must be 1 or larger"),
        ({"axis": 2}, ValueError, r"axis must be 0, 1, \(0, 1\).*got 2"),
        ({"axis": "0"}, ValueError, "axis must be"),
        ({"axis": True}, ValueError, "axis must be"),
        ({"axis": (1, 0)}, ValueError, "axis must be"),
        ({"axis": (0, 1, 1)}, ValueError, "axis must be"),
        ({"axis": (0.0, 1.0)}, ValueError, "axis must be"),
        ({"axis": [0]}, ValueError, "the list has 1 entries for 2 arrays"),
        ({"axis": [0, 2]}, ValueError, "got 2"),
    ],
)
def test_invalid_arguments(kwargs, error, match):
    arguments = {"names": ["x", "y"], "func": "f", **kwargs}
    with pytest.raises(error, match=match):
        match_by_labels(X, X, **arguments)
