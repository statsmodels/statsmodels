from statsmodels.compat.pandas import deprecate_kwarg

import builtins
import dataclasses
import linecache
import types
from typing import Any
import warnings

import numpy as np
from numpy.testing import assert_allclose
import pandas as pd
from pandas.testing import assert_frame_equal, assert_index_equal, assert_series_equal
import pytest

from statsmodels import option_context
from statsmodels.tools._validation import LabelMatch, is_default_index, match_by_labels
from statsmodels.tools._validation.labels import (
    _inputs_paired,
    _match_elementwise,
    _match_to_first,
    _wrap_results,
)
from statsmodels.tools.sm_exceptions import (
    LabelMatchingWarning,
    _public_entry,
    _stacklevel_outside_statsmodels,
)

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


# _match_elementwise, the helper for functions that compute elementwise

Y = pd.Series([30.0, 10.0, 20.0], index=["c", "a", "b"])
FRAME = pd.DataFrame(
    [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]], index=ABC, columns=["u", "v"]
)


def elementwise(*arrays, **kwargs):
    names = [f"x{i}" for i in range(len(arrays))]
    return _match_elementwise(*arrays, names=names, func="f", **kwargs)


@pytest.mark.parametrize("option", [False, True])
def test_elementwise_without_pandas(option):
    x, y = np.array([1.0, 2.0]), [3.0, 4.0]
    with option_context(OPTION, option):
        m = elementwise(x, y, 2.0)
        assert _wrap_results(m, x) is x
    assert m.arrays[0] is x
    assert m.arrays[1] is y
    assert m.arrays[2] == 2.0
    assert m.labels is None
    assert m.matched is option
    assert m.wrap(x) is x


@pytest.mark.parametrize(
    "other, warns",
    [
        (Y, True),
        (pd.Series([1.0, 2.0, 3.0], index=["x", "y", "z"]), True),
        (pd.Series([1.0, 2.0, 3.0]), False),
        (pd.Series([1.0, 2.0]), False),
        (pd.Series([5.0], index=["z"]), False),
        (np.array([1.0, 2.0, 3.0]), False),
        (FRAME.iloc[::-1], True),
    ],
    ids=["reordered", "other", "default", "length", "single", "array", "frame"],
)
def test_elementwise_option_off_returns_inputs(other, warns):
    # The same objects as given, also where the warning is issued
    with option_context(OPTION, False), warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        m = elementwise(X, other)
    assert not m.matched
    assert m.arrays[0] is X
    assert m.arrays[1] is other
    assert bool(record) is warns
    assert all(issubclass(w.category, LabelMatchingWarning) for w in record)


@pytest.mark.parametrize(
    "single, expected",
    [
        (pd.Series([5], index=["z"]), np.int64(5)),
        (pd.Series([0.5], index=["a"], name="s"), np.float64(0.5)),
        (pd.Series([pd.NA], dtype="Int64"), np.float64(np.nan)),
        (pd.Series([True], dtype="boolean"), np.float64(1.0)),
        (pd.DataFrame({"w": [2]}, dtype="Int64"), np.float64(2.0)),
        (pd.DataFrame([[0.5]], index=["z"], columns=["w"]), np.float64(0.5)),
    ],
)
@pytest.mark.parametrize("option", [False, True])
def test_elementwise_single_value(single, expected, option):
    # A single value next to larger inputs is a scalar, whatever its label,
    # with or without the option; numpy dtypes are kept, nullable ones are
    # float with nan for pd.NA
    with option_context(OPTION, option), warnings.catch_warnings():
        warnings.simplefilter("error", LabelMatchingWarning)
        m = elementwise(X, single, always=not option)
    value = m.arrays[1]
    assert np.ndim(value) == 0
    assert type(value) is type(expected)
    assert_allclose(value, expected)
    assert_series_equal(m.arrays[0], X)


def test_elementwise_scalars():
    # With scalars=True a single value is a scalar also with the option off,
    # and the other inputs are as given
    single = pd.Series([0.5], index=["z"])
    with option_context(OPTION, False), warnings.catch_warnings():
        warnings.simplefilter("error", LabelMatchingWarning)
        m = elementwise(X, single, scalars=True)
        assert elementwise(X, single).arrays[1] is single
    assert not m.matched
    assert m.arrays[0] is X
    assert m.arrays[1] == 0.5
    assert np.ndim(m.arrays[1]) == 0


def test_elementwise_single_values():
    # Inputs that all have one value are matched as any others
    a = pd.Series([1.0], index=["a"])
    with pytest.raises(ValueError, match=r"x1\.index and x0\.index have different"):
        elementwise(a, pd.Series([2.0], index=["b"]), always=True)
    m = elementwise(a, pd.Series([2.0]), always=True)
    assert_series_equal(m.arrays[1], pd.Series([2.0], index=["a"]))


def test_elementwise_dataframes():
    # The columns are matched first, then the rows
    other = FRAME.iloc[[2, 0, 1], [1, 0]] * 10
    with option_context(OPTION, True):
        m = elementwise(FRAME, other)
    assert m.matched
    assert_frame_equal(m.arrays[1], FRAME * 10)
    assert_index_equal(m.labels, FRAME.index)
    expected = pd.DataFrame(np.ones((3, 2)), index=ABC, columns=["u", "v"])
    assert_frame_equal(m.wrap(np.ones((3, 2))), expected)
    # one-dimensional results of two-dimensional inputs are not labelled
    assert m.wrap(np.ones(3)).shape == (3,)
    with option_context(OPTION, False), pytest.warns(LabelMatchingWarning) as record:
        m = elementwise(FRAME, other)
    assert m.arrays[1] is other
    messages = [str(w.message) for w in record]
    assert len(messages) == 2
    assert "x1.columns has the labels of x0.columns in another order" in messages[0]
    assert "x1.index has the labels of x0.index in another order" in messages[1]


@pytest.mark.parametrize("option", [False, True])
def test_elementwise_series_with_dataframe(option):
    # A Series next to a DataFrame broadcasts against its columns, as in NumPy
    # and pandas arithmetic, and is paired with them; it becomes an array
    # after matching, as pandas cannot apply a ufunc to a DataFrame and a
    # Series together
    series = pd.Series([0.2, 0.1], index=["v", "u"])
    with option_context(OPTION, option), warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        m = elementwise(FRAME, series)
    if not option:
        assert m.arrays[1] is series
        assert len(w) == 1
        message = str(w[0].message)
        assert "x1.index has the labels of x0.columns in another order" in message
        return
    assert not w
    assert m.arrays[0] is FRAME
    assert isinstance(m.arrays[1], np.ndarray)
    assert_allclose(m.arrays[1], [0.1, 0.2])
    assert_frame_equal(m.arrays[0] * m.arrays[1], FRAME * [0.1, 0.2])
    expected = pd.DataFrame(np.ones((3, 2)), index=ABC, columns=["u", "v"])
    assert_frame_equal(m.wrap(np.ones((3, 2))), expected)
    # a Series with the labels of the rows is not paired with the rows
    match = r"x1\.index and x0\.columns have different labels"
    with option_context(OPTION, option), pytest.raises(ValueError, match=match):
        elementwise(FRAME, X)


def test_elementwise_series_with_2d_array():
    # The index of the Series is on the columns of the result
    m = elementwise(np.ones((2, 3)), X, always=True)
    assert isinstance(m.arrays[1], np.ndarray)
    assert m.labels is None
    wrapped = m.wrap(np.zeros((2, 3)))
    assert_frame_equal(wrapped, pd.DataFrame(np.zeros((2, 3)), columns=ABC))


@pytest.mark.parametrize("option", [False, True])
def test_elementwise_broadcast_axis(option):
    # An axis of length one broadcasts, whatever its label: its labels are
    # not matched, and the input becomes an array after matching
    column = pd.DataFrame({"w": [3.0, 1.0, 2.0]}, index=["c", "a", "b"])
    row = pd.DataFrame([[2.0, 1.0]], index=["z"], columns=["v", "u"])
    with option_context(OPTION, option), warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        m = elementwise(FRAME, column, row)
    if not option:
        assert m.arrays[1] is column
        assert m.arrays[2] is row
        messages = [str(item.message) for item in w]
        assert len(messages) == 2
        assert "x2.columns has the labels of x0.columns" in messages[0]
        assert "x1.index has the labels of x0.index" in messages[1]
        return
    assert not w
    assert_allclose(m.arrays[1], [[1.0], [2.0], [3.0]])
    assert_allclose(m.arrays[2], [[1.0, 2.0]])
    values = [[1.0, 2.0], [2.0, 4.0], [3.0, 6.0]]
    expected = pd.DataFrame(values, index=ABC, columns=["u", "v"])
    assert_frame_equal(m.arrays[0] * 0 + m.arrays[1] * m.arrays[2], expected)


@pytest.mark.parametrize("option", [False, True])
def test_elementwise_paired_by_position(option):
    # A default index next to labels is paired by position and gets the
    # labels, so that pandas arithmetic pairs it by position too
    series = pd.Series([4.0, 5.0, 6.0], name="v")
    with option_context(OPTION, option), warnings.catch_warnings():
        warnings.simplefilter("error", LabelMatchingWarning)
        m = elementwise(X, series, always=not option)
    assert m.matched
    assert m.arrays[0] is X
    expected = pd.Series([4.0, 5.0, 6.0], index=ABC, name="v")
    assert_series_equal(m.arrays[1], expected)
    total = pd.Series([5.0, 7.0, 9.0], index=ABC, name="v")
    assert_series_equal(m.arrays[0] + m.arrays[1], total)
    # the results have the labels and the name
    zeros = pd.Series(np.zeros(3), index=ABC, name="v")
    assert_series_equal(m.wrap(np.zeros(3)), zeros)


@pytest.mark.parametrize("option", [False, True])
def test_elementwise_dataframe_paired_by_position(option):
    frame = pd.DataFrame([[3.0, 4.0]] * 3)
    with option_context(OPTION, option), warnings.catch_warnings():
        warnings.simplefilter("error", LabelMatchingWarning)
        m = elementwise(FRAME, frame, always=not option)
    expected = pd.DataFrame([[3.0, 4.0]] * 3, index=ABC, columns=["u", "v"])
    assert_frame_equal(m.arrays[1], expected)
    zeros = pd.DataFrame(np.zeros((3, 2)), index=ABC, columns=["u", "v"])
    assert_frame_equal(m.wrap(np.zeros((3, 2))), zeros)


def test_elementwise_length_differs():
    # An input paired by position whose length differs becomes an array, so
    # that NumPy raises where pandas would align
    m = elementwise(X, pd.Series([4.0, 5.0]), always=True)
    assert isinstance(m.arrays[1], np.ndarray)
    assert_allclose(m.arrays[1], [4.0, 5.0])
    with pytest.raises(ValueError):
        m.arrays[0] + m.arrays[1]
    frame = pd.DataFrame([[3.0, 4.0, 5.0]] * 3, index=ABC)
    m = elementwise(FRAME, frame, always=True)
    assert isinstance(m.arrays[1], np.ndarray)
    assert m.arrays[1].shape == (3, 3)


def test_elementwise_wrap():
    m = elementwise(FRAME, FRAME, always=True)
    low, upp = m.wrap((np.zeros((3, 2)), np.ones((3, 2))))
    expected = pd.DataFrame(np.ones((3, 2)), index=ABC, columns=["u", "v"])
    assert_frame_equal(upp, expected)
    other = np.zeros((4, 5))
    assert m.wrap(other) is other
    # with three dimensions the labels are matched, and results are not
    # labelled
    m = elementwise(np.ones((2, 3, 2)), FRAME.iloc[::-1], FRAME, always=True)
    assert m.labels is None
    # the rows of the second DataFrame in the order of the first
    assert_allclose(m.arrays[2], FRAME.iloc[::-1].to_numpy())
    assert m.wrap(other) is other


def test_elementwise_reference():
    reference = pd.Index(ABC)
    m = elementwise(
        np.zeros(3), Y, reference=reference, reference_name="the data", always=True
    )
    assert_series_equal(m.arrays[1], Y.loc[ABC])
    assert_index_equal(m.labels, reference)
    with pytest.raises(ValueError, match=r"x1\.index and the data have different"):
        elementwise(
            np.zeros(3),
            Y,
            reference=["a", "b", "d"],
            reference_name="the data",
            always=True,
        )


def test_elementwise_inputs_paired():
    # Inside the context the inputs are used as given, without a warning
    with option_context(OPTION, True), _inputs_paired():
        m = elementwise(X, Y, always=True)
    assert not m.matched
    assert m.arrays[1] is Y
    assert m.labels is None
    with option_context(OPTION, True), _inputs_paired(False):
        assert elementwise(X, Y).matched
    with option_context(OPTION, False), pytest.warns(LabelMatchingWarning):
        elementwise(X, Y)


def _inner(x, y):
    return _match_elementwise(x, y, names=["x", "y"], func="inner")


def _nested(x, y):
    return _inner(x, y)


def _public(x, y):
    return match_by_labels(x, y, names=["x", "y"], func="f", stacklevel=None)


def _nested_public(x, y):
    return _public(x, y)


def _library():
    # The functions above as if they were statsmodels code, which the warning
    # skips to point at the first caller outside statsmodels
    namespace = {
        "__name__": "statsmodels.tools._validation._library",
        "_match_elementwise": _match_elementwise,
        "match_by_labels": match_by_labels,
    }
    for func in (_inner, _nested, _public, _nested_public):
        namespace[func.__name__] = types.FunctionType(
            func.__code__, namespace, func.__name__
        )
    return namespace


@pytest.mark.parametrize("name", ["_inner", "_nested", "_public", "_nested_public"])
def test_elementwise_warning_points_at_user_code(name):
    call = _library()[name]
    with option_context(OPTION, False), pytest.warns(LabelMatchingWarning) as record:
        call(X, Y)
    assert len(record) == 1
    assert record[0].filename == __file__
    assert linecache.getline(__file__, record[0].lineno).strip() == "call(X, Y)"


@dataclasses.dataclass(frozen=True)
class _Result:
    statistic: Any
    pvalue: Any
    method: str


@pytest.mark.parametrize("always", [False, True])
@pytest.mark.parametrize("option", [False, True])
def test_wrap_results_elementwise(option, always):
    # Results are labelled only with the option on, also with always=True
    values = np.array([1.0, 2.0, 3.0])
    expected = pd.Series(values, index=ABC)
    with option_context(OPTION, option), warnings.catch_warnings():
        warnings.simplefilter("ignore", LabelMatchingWarning)
        m = elementwise(X, Y, always=always)
        single = _wrap_results(m, values)
        pair = _wrap_results(m, (values, 2.0))
        res = _wrap_results(m, _Result(values, values, "t"), fields=["statistic"])
    if not option:
        assert single is values
        assert pair[0] is values
        assert res.statistic is values
        return
    assert_series_equal(single, expected)
    assert_series_equal(pair[0], expected)
    assert pair[1] == 2.0
    assert_series_equal(res.statistic, expected)
    assert res.pvalue is values
    assert res.method == "t"


def _warn():
    warnings.warn("here", UserWarning, stacklevel=_stacklevel_outside_statsmodels())


def _entry():
    return _public_entry()


def _init(self, new=None):
    self.entry = _entry()


def _method(self, new=None):
    _warn()
    return _entry()


def _nested_method(self):
    return self.method()


def _pair(self, x, y):
    return match_by_labels(x, y, names=["x", "y"], stacklevel=None)


def _pair_elementwise(self, x, y):
    return _match_elementwise(x, y, names=["x", "y"])


def _pair_to_first(self, x, y):
    return _match_to_first(x, y, names=["x", "y"])


def _function():
    return _entry()


def _decorated():
    # The functions above as statsmodels code, with methods wrapped by the
    # deprecate_kwarg of pandas, as KernelReg and the simulate methods of the
    # state space models are
    namespace = {
        "__name__": "statsmodels.tools._validation._decorated",
        "__builtins__": builtins,
        "warnings": warnings,
        "_stacklevel_outside_statsmodels": _stacklevel_outside_statsmodels,
        "_public_entry": _public_entry,
        "match_by_labels": match_by_labels,
        "_match_elementwise": _match_elementwise,
        "_match_to_first": _match_to_first,
    }

    def rebuild(func, name):
        code = func.__code__.replace(co_name=name)
        namespace[name] = types.FunctionType(code, namespace, name, func.__defaults__)
        return namespace[name]

    rebuild(_warn, "_warn")
    rebuild(_entry, "_entry")
    function = rebuild(_function, "function")
    deprecated = deprecate_kwarg("old", "new")
    methods = {
        "__init__": deprecated(rebuild(_init, "__init__")),
        "method": deprecated(rebuild(_method, "method")),
        "nested": rebuild(_nested_method, "nested"),
        "pair": rebuild(_pair, "pair"),
        "pair_elementwise": rebuild(_pair_elementwise, "pair_elementwise"),
        "pair_to_first": rebuild(_pair_to_first, "pair_to_first"),
    }
    return type("Model", (), methods), function



def test_stacklevel_skips_pandas_decorators():
    # The frames of the decorator of pandas are skipped like statsmodels code
    model = _decorated()[0]()
    with pytest.warns(UserWarning, match="here") as record:
        model.method()
    assert record[0].filename == __file__
    with pytest.warns(UserWarning, match="here") as record:
        model.nested()
    assert record[0].filename == __file__
    assert _stacklevel_outside_statsmodels() == 1


def test_public_entry():
    model_class, function = _decorated()
    model = model_class()
    # The method called, also through another method and the decorator; the
    # stack level counts the frames from the function that asks
    with pytest.warns(UserWarning, match="here"):
        name, level = model.method()
    assert name == "Model.method"
    assert level == 4
    with pytest.warns(UserWarning, match="here"):
        assert model.nested()[0] == "Model.nested"
    assert model.entry[0] == "Model"
    assert function() == ("function", 3)
    assert _public_entry() == ("test_public_entry", 1)


@pytest.mark.parametrize("option", [False, True])
@pytest.mark.parametrize("call", ["pair", "pair_elementwise", "pair_to_first"])
def test_func_none_names_the_public_function(call, option):
    model = _decorated()[0]()
    other = pd.Series([1.0, 2.0, 3.0], index=["x", "y", "z"])
    with option_context(OPTION, option), warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        try:
            getattr(model, call)(X, Y)
        except ValueError:
            pytest.fail("Reordered labels raised")
        with pytest.raises(ValueError, match=rf"^Model\.{call}: y\.index and"):
            with option_context(OPTION, True):
                getattr(model, call)(X, other)
    if not option:
        assert len(rec) == 1
        assert str(rec[0].message).startswith(f"Model.{call} pairs labelled")
        assert rec[0].filename == __file__
    else:
        assert not rec


def test_match_by_labels_func_type():
    with pytest.raises(TypeError, match="func"):
        match_by_labels(X, Y, names=["x", "y"], func=1)


@pytest.mark.parametrize("option", [False, True])
def test_match_to_first(option):
    # The others are matched to the index of the first input
    z = pd.DataFrame({"u": [3.0, 1.0, 2.0]}, index=["c", "a", "b"])
    with option_context(OPTION, option), warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        m = _match_to_first(X, Y, None, z, names=["x", "y", "w", "z"], func="g")
    assert m.matched is option
    assert_index_equal(m.labels, X.index)
    assert m.arrays[1] is None
    if option:
        assert not rec
        assert_series_equal(m.arrays[0], Y.loc[ABC])
        assert_frame_equal(m.arrays[2], z.loc[ABC])
    else:
        assert m.arrays[0] is Y
        assert m.arrays[2] is z
        assert len(rec) == 1
        assert rec[0].filename == __file__
        message = str(rec[0].message)
        assert message.startswith("g pairs labelled inputs")
        assert "y.index has the labels of x.index in another order" in message
        assert "z.index has the labels of x.index in another order" in message


def test_match_to_first_without_index():
    # Without an index of the first input, the others are matched to each
    # other; the reference name is that of the first input
    z = pd.Series([3.0, 1.0, 2.0], index=["c", "a", "b"])
    with option_context(OPTION, True):
        m = _match_to_first(np.zeros(3), X, z, names=["x", "y", "z"], func="g")
        assert_series_equal(m.arrays[1], z.loc[ABC])
        with pytest.raises(ValueError, match=r"g: y\.index and x\.index have"):
            other = pd.Series([1.0, 2.0, 3.0], index=list("pqr"))
            _match_to_first(X, other, names=["x", "y"], func="g")


def test_match_to_first_axis_always():
    cov = pd.DataFrame(np.eye(3), index=["c", "a", "b"], columns=["b", "c", "a"])
    with option_context(OPTION, False), warnings.catch_warnings():
        warnings.simplefilter("error", LabelMatchingWarning)
        m = _match_to_first(
            X, cov, names=["x", "cov"], func="g", axis=(0, 1), always=True
        )
    assert m.matched
    assert_frame_equal(m.arrays[0], cov.loc[ABC, ABC])


def test_match_to_first_stacklevel():
    with option_context(OPTION, False), pytest.warns(LabelMatchingWarning) as rec:
        _match_to_first(X, Y, names=["x", "y"], func="g", stacklevel=1)
    assert rec[0].filename == __file__
    with pytest.raises(ValueError, match="names must be a sequence"):
        _match_to_first(X, Y, names=["x"], func="g")
    with pytest.raises(TypeError, match="stacklevel"):
        _match_to_first(X, Y, names=["x", "y"], func="g", stacklevel=1.5)


SAME_SHAPE_UNPAIRED = {
    "Series and DataFrame": (FRAME.iloc[:, 0], FRAME.T.set_axis(["b", "a"])),
    "other lengths": (X, Y.iloc[:2]),
    "single value": (X, Y.iloc[:1]),
    "scalar": (X, 2.0),
    "first scalar": (2.0, Y),
}


@pytest.mark.parametrize("option", [False, True])
@pytest.mark.parametrize("case", list(SAME_SHAPE_UNPAIRED))
def test_elementwise_same_shape_unpaired(case, option):
    # Inputs of different dimensions or lengths are paired by position
    # without a warning and returned as given
    arrays = SAME_SHAPE_UNPAIRED[case]
    with option_context(OPTION, option), warnings.catch_warnings():
        warnings.simplefilter("error", LabelMatchingWarning)
        m = elementwise(*arrays, same_shape=True)
    assert m.matched is option
    assert all(a is b for a, b in zip(m.arrays, arrays, strict=True))
    assert m.labels is None


@pytest.mark.parametrize("option", [False, True])
def test_elementwise_same_shape_dataframes(option):
    # The columns of DataFrames of the same width, and then the rows, are
    # matched; for other widths only the rows
    other = FRAME.loc[["c", "a", "b"], ["v", "u"]]
    with option_context(OPTION, option), warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        m = elementwise(FRAME, other, same_shape=True)
    if option:
        assert not rec
        assert_frame_equal(m.arrays[1], FRAME)
    else:
        assert [str(w.message).count("x1.") for w in rec] == [1, 1]
        assert "x1.columns" in str(rec[0].message)
        assert "x1.index" in str(rec[1].message)
    wide = pd.DataFrame(np.ones((3, 3)), index=["c", "a", "b"], columns=list("pqr"))
    with option_context(OPTION, option), warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        m = elementwise(FRAME, wide, same_shape=True)
    if option:
        assert not rec
        assert_frame_equal(m.arrays[1], wide.loc[ABC])
    else:
        assert len(rec) == 1
        assert "x1.index has the labels of x0.index" in str(rec[0].message)
    # Without same_shape the columns of other widths are compared
    with option_context(OPTION, True):
        with pytest.raises(ValueError, match=r"x1\.columns and x0\.columns"):
            elementwise(FRAME, wide)


def test_elementwise_same_shape_type():
    with pytest.raises(TypeError, match="same_shape"):
        elementwise(X, Y, same_shape=1)
