from statsmodels.compat.pandas import assert_frame_equal, assert_series_equal
from statsmodels.compat.scipy import csr_array

import numpy as np
from numpy.testing import assert_allclose, assert_equal
import pandas as pd
import pytest
from scipy import sparse

from statsmodels.datasets import anes96, grunfeld
from statsmodels.tools.grouputils import (
    Group,
    Grouping,
    GroupSorted,
    combine_indices,
    dummy_sparse,
    group_sums,
    group_sums_dummy,
)


class CheckGrouping:

    @pytest.mark.thread_unsafe(reason="Modifies self.grouping in-place")
    def test_reindex(self):
        # The same index and names give the same grouping
        index = self.grouping.index
        with pytest.warns(FutureWarning, match="reindex is deprecated") as record:
            self.grouping.reindex(index)
        # the warning points at the caller
        assert record[0].filename == __file__
        assert self.grouping.index.equals(index)
        assert list(self.grouping.group_names) == list(index.names)

    def test_count_categories(self):
        self.grouping.count_categories(level=0)
        np.testing.assert_equal(self.grouping.counts, self.expected_counts)

    def test_levels(self):
        levels = self.grouping.levels
        if hasattr(self.grouping.index, "levels"):
            assert levels is self.grouping.index.levels
        else:
            assert_equal(
                np.asarray(levels),
                np.asarray(pd.Categorical(self.grouping.index).categories),
            )

    def test_check_index(self):
        # GH: check_index used `if not index:`, which raises for a
        # multi-element pandas Index/MultiIndex, and called the long-removed
        # DataFrame.sort() instead of sort_index().
        self.grouping.check_index(is_sorted=False, unique=False)
        self.grouping.check_index(
            is_sorted=False, unique=False, index=self.grouping.index
        )

    def test_sort(self):
        # data frame
        sorted_data, index = self.grouping.sort(self.data)
        expected_sorted_data = self.data.sort_index()

        assert_frame_equal(sorted_data, expected_sorted_data)
        assert isinstance(sorted_data, pd.DataFrame)
        assert not index.equals(self.grouping.index)

        # make sure it copied
        if hasattr(sorted_data, "equals"):  # newer pandas
            assert not sorted_data.equals(self.data)

        # 2d arrays
        sorted_data, index = self.grouping.sort(self.data.values)
        np.testing.assert_array_equal(sorted_data, expected_sorted_data.values)
        assert isinstance(sorted_data, np.ndarray)

        # 1d series
        series = self.data[self.data.columns[0]]
        sorted_data, index = self.grouping.sort(series)

        expected_sorted_data = series.sort_index()
        assert_series_equal(sorted_data, expected_sorted_data)
        assert isinstance(sorted_data, pd.Series)
        if hasattr(sorted_data, "equals"):
            assert not sorted_data.equals(series)

        # 1d array
        array = series.values
        sorted_data, index = self.grouping.sort(array)

        expected_sorted_data = series.sort_index().values
        np.testing.assert_array_equal(sorted_data, expected_sorted_data)
        assert isinstance(sorted_data, np.ndarray)

    def test_transform_dataframe(self):
        names = self.data.index.names
        transformed_dataframe = self.grouping.transform_dataframe(
            self.data, lambda x: x.mean(), level=0
        )
        cols = [names[0]] + list(self.data.columns)
        df = self.data.reset_index()[cols].set_index(names[0])
        grouped = df[self.data.columns].groupby(level=0)
        expected = grouped.apply(lambda x: x.mean())
        np.testing.assert_allclose(transformed_dataframe, expected.values)

        if len(names) > 1:
            transformed_dataframe = self.grouping.transform_dataframe(
                self.data, lambda x: x.mean(), level=1
            )
            cols = [names[1]] + list(self.data.columns)
            df = self.data.reset_index()[cols].set_index(names[1])
            grouped = df.groupby(level=0)
            expected = grouped.apply(lambda x: x.mean())[self.data.columns]
            np.testing.assert_allclose(transformed_dataframe, expected.values)

    def test_transform_array(self):
        names = self.data.index.names
        transformed_array = self.grouping.transform_array(
            self.data.values, lambda x: x.mean(), level=0
        )
        cols = [names[0]] + list(self.data.columns)
        df = self.data.reset_index()[cols].set_index(names[0])
        grouped = df[self.data.columns].groupby(level=0)
        expected = grouped.apply(lambda x: x.mean())
        np.testing.assert_allclose(transformed_array, expected.values)

        if len(names) > 1:
            transformed_array = self.grouping.transform_array(
                self.data.values, lambda x: x.mean(), level=1
            )
            cols = [names[1]] + list(self.data.columns)
            df = self.data.reset_index()[cols].set_index(names[1])
            grouped = df[self.data.columns].groupby(level=0)
            expected = grouped.apply(lambda x: x.mean())[self.data.columns]
            np.testing.assert_allclose(transformed_array, expected.values)

    def test_transform_slices(self):
        names = self.data.index.names
        transformed_slices = self.grouping.transform_slices(
            self.data.values, lambda x, idx: x.mean(0), level=0
        )
        expected = self.data.reset_index().groupby(names[0])[self.data.columns].mean()
        np.testing.assert_allclose(
            transformed_slices, expected.values, rtol=1e-12, atol=1e-25
        )

        if len(names) > 1:
            transformed_slices = self.grouping.transform_slices(
                self.data.values, lambda x, idx: x.mean(0), level=1
            )
            expected = (
                self.data.reset_index().groupby(names[1])[self.data.columns].mean()
            )
            np.testing.assert_allclose(
                transformed_slices, expected.values, rtol=1e-12, atol=1e-25
            )

    @pytest.mark.smoke
    def test_dummies_groups(self):
        # calls dummy_sparse under the hood
        self.grouping.dummies_groups()

        if len(self.grouping.group_names) > 1:
            self.grouping.dummies_groups(level=1)

    @pytest.mark.thread_unsafe(reason="Modifies self.grouping in-place")
    def test_dummy_sparse(self):
        data = self.data
        self.grouping.dummy_sparse()
        values = data.index.get_level_values(0).values
        expected = pd.get_dummies(pd.Series(values, dtype="category"), drop_first=False)
        np.testing.assert_equal(self.grouping._dummies.toarray(), expected)

        if len(self.grouping.group_names) > 1:
            self.grouping.dummy_sparse(level=1)
            values = data.index.get_level_values(1).values
            expected = pd.get_dummies(
                pd.Series(values, dtype="category"), drop_first=False
            )
            np.testing.assert_equal(self.grouping._dummies.toarray(), expected)

            # dummies_time() is a thin convenience wrapper: dummy_sparse(1)
            # then return _dummies
            np.testing.assert_equal(
                self.grouping.dummies_time().toarray(), expected
            )


class TestMultiIndexGrouping(CheckGrouping):
    @classmethod
    def setup_class(cls):
        grun_data = grunfeld.load_pandas().data
        multi_index_data = grun_data.set_index(["firm", "year"])
        multi_index_panel = multi_index_data.index
        cls.grouping = Grouping(multi_index_panel)
        cls.data = multi_index_data

        cls.expected_counts = [20] * 11


@pytest.mark.parametrize("ordered", [False, True])
def test_grouping_categorical_index(ordered):
    # A CategoricalIndex has codes too, which labels returned as a 1d array
    # instead of one array per level, so that count_categories and
    # dummy_sparse raised. The codes follow the order of the categories,
    # which is not the sorted order here.
    categories = ["c", "a", "b"]
    index = pd.CategoricalIndex(
        ["b", "a", "b", "c", "a", "b"], categories=categories, ordered=ordered
    )
    grouping = Grouping(index)
    assert list(grouping.levels) == categories
    assert_equal(grouping.labels, [[2, 1, 2, 0, 1, 2]])
    series = pd.Series(index)
    grouping.count_categories(level=0)
    assert_equal(grouping.counts, series.value_counts(sort=False).to_numpy())
    expected = pd.get_dummies(series).to_numpy(dtype=np.int8)
    assert_equal(grouping.dummies_groups(level=0).toarray(), expected)


class TestIndexGrouping(CheckGrouping):
    @classmethod
    def setup_class(cls):
        grun_data = grunfeld.load_pandas().data
        index_data = grun_data.set_index(["firm"])
        index_group = index_data.index
        cls.grouping = Grouping(index_group)
        cls.data = index_data

        cls.expected_counts = [20] * 11


@pytest.mark.parametrize("kind", ["index", "list", "multi"])
def test_grouping_reindex(kind):
    # reindex built a new Grouping and discarded it, so the index did not
    # change
    if kind == "multi":
        names = ["a", "b"]
        grouping = Grouping(pd.MultiIndex.from_tuples([(1, 1), (1, 2)], names=names))
        new = pd.MultiIndex.from_tuples([(5, 1), (5, 2), (5, 3), (7, 1)])
        new_values = new.tolist()
    else:
        grouping = Grouping(pd.Index([1, 1, 2], name="g"))
        new_values = [5, 5, 5, 7]
        new = pd.Index(new_values) if kind == "index" else new_values
        names = ["g"]
    grouping.count_categories()
    with pytest.warns(FutureWarning, match="reindex is deprecated"):
        grouping.reindex(new)
    # The names are kept and the cached counts are reset
    assert grouping.index.tolist() == new_values
    assert list(grouping.group_names) == names
    assert grouping.nobs == 4
    assert grouping.counts is None
    grouping.count_categories()
    assert_equal(grouping.counts, [3, 1])

    # New names, and the current index when none is given
    new_names = ["c", "d"] if kind == "multi" else "h"
    with pytest.warns(FutureWarning, match="reindex is deprecated"):
        grouping.reindex(names=new_names)
    assert grouping.index.tolist() == new_values
    assert list(grouping.group_names) == list(new_names)


def test_group_sorted_subclass_no_infinite_recursion():
    # GH: GroupSorted.__init__ used super(self.__class__, self), which
    # recurses infinitely for any subclass that doesn't override __init__,
    # since self.__class__ always resolves to the most-derived runtime type.
    class MyGroupSorted(GroupSorted):
        pass

    g = MyGroupSorted(np.array([0, 0, 1, 1, 2]))
    assert isinstance(g, MyGroupSorted)
    assert g.groupidx == [(0, 2), (2, 4), (4, 5)]


@pytest.mark.parametrize(
    "group",
    [[3, 3, 5, 7, 7, 7], ["a", "a", "b", "c", "c", "c"], [False, False, True]],
    ids=["int", "str", "bool"],
)
def test_group_sorted_group_iter(group):
    # Each slice selects the positions of one group. Strings raised a
    # TypeError, since the starts of the groups came from np.diff.
    labels = np.array(group)
    positions = np.arange(labels.shape[0])
    slices = list(GroupSorted(group).group_iter())
    expected = [np.flatnonzero(labels == g) for g in np.unique(labels)]
    for idx, exp in zip(slices, expected, strict=True):
        assert isinstance(idx, slice)
        assert_equal(positions[idx], exp)


@pytest.mark.parametrize(
    "sizes, lag",
    [
        ([6, 3, 4], 1),
        ([6, 3, 4], 2),
        ([6, 3, 4], 3),
        ([1, 4, 3], 2),
        ([3, 3, 3], 2),
        ([6, 2, 5], 3),
    ],
)
def test_group_sorted_lag_indices(sizes, lag):
    # The position of the lag-th last observation of each group. A group
    # with fewer than lag observations is left out (the first group of
    # [1, 4, 3] for lag=2). lag was compared with the position in the whole
    # array, which dropped the first group of [3, 3, 3] for lag=2 and kept
    # the second group of [6, 2, 5] for lag=3 with position 5 of group 0.
    group = np.repeat(np.arange(len(sizes)), sizes)
    expected = []
    for g in range(len(sizes)):
        positions = np.flatnonzero(group == g)
        if positions.shape[0] >= lag:
            expected.append(positions[-lag])
    with pytest.warns(FutureWarning, match="lag_indices is deprecated") as record:
        result = GroupSorted(group).lag_indices(lag)
    # the warning points at the caller
    assert record[0].filename == __file__
    assert_equal(result, expected)


def test_check_index_sorted_detection():
    # GH: check_index used to raise AttributeError (DataFrame has no
    # attribute "sort") on any call with the default is_sorted=True, and
    # separately raised ValueError ("truth value ... is ambiguous") when an
    # explicit multi-element index was passed, instead of correctly
    # detecting whether the index is sorted.
    sorted_grouping = Grouping(pd.Index([1, 1, 2, 2, 3]))
    sorted_grouping.check_index(unique=False)  # default index=None
    sorted_grouping.check_index(unique=False, index=pd.Index([1, 1, 2, 2, 3]))

    unsorted_grouping = Grouping(pd.Index([2, 1, 3]))
    # A bare Exception was raised before 0.16.0
    with pytest.raises(ValueError, match="not be sorted"):
        unsorted_grouping.check_index(unique=False)
    with pytest.raises(ValueError, match="not be sorted"):
        unsorted_grouping.check_index(unique=False, index=pd.Index([2, 1, 3]))


@pytest.mark.parametrize(
    "index",
    [
        pd.Index([1, 2, 3]),
        pd.Index([1, 2, 2]),
        pd.MultiIndex.from_tuples([(1, 1), (1, 2), (2, 1)]),
        pd.MultiIndex.from_tuples([(1, 1), (1, 1), (2, 1)]),
    ],
    ids=["unique", "duplicated", "multi-unique", "multi-duplicated"],
)
@pytest.mark.parametrize("as_list", [False, True])
def test_check_index_unique(index, as_list):
    # The indexes are sorted, so only the duplicate check can raise. An
    # index given as a list raised an AttributeError in the duplicate check.
    grouping = Grouping(index)
    arg = index.tolist() if as_list else None
    if index.is_unique:
        grouping.check_index(index=arg)
    else:
        with pytest.raises(ValueError, match="Duplicate index entries"):
            grouping.check_index(index=arg)


@pytest.mark.parametrize("ndim", [1, 2])
def test_sort_array_with_index(ndim):
    # An explicit index sets the order instead of the grouping's index
    rng = np.random.default_rng(20261127)
    grouping = Grouping(pd.Index([1, 1, 2, 2, 3]))
    index = pd.Index([4, 0, 3, 1, 2])
    data = rng.standard_normal((5, 2))
    if ndim == 1:
        data = data[:, 0]
    out, out_index = grouping.sort(data, index=index)
    assert isinstance(out, np.ndarray)
    # The rows are moved, not computed, so they compare exactly
    assert_equal(out, data[np.argsort(index.to_numpy())])
    assert out_index.tolist() == [0, 1, 2, 3, 4]


def test_sort_invalid_data():
    grouping = Grouping(pd.Index([2, 1, 3]))
    with pytest.raises(ValueError, match="Numpy array or a Pandas"):
        grouping.sort([3.0, 1.0, 2.0])


def test_transform_slices_1d():
    # Group sums of a 1d array: 1 + 2, 3 + 4 and 5 + 6
    grouping = Grouping(pd.Index([1, 1, 2, 2, 3, 3]))
    out = grouping.transform_slices(np.arange(1.0, 7.0), lambda x, idx: x.sum())
    assert_allclose(out.ravel(), [3.0, 7.0, 11.0], rtol=1e-12)


@pytest.mark.parametrize(
    "shape, match",
    [
        ((), "1d or 2d"),
        ((6, 2, 2), "1d or 2d"),
        ((5,), "nobs=6 rows"),
        ((5, 2), "nobs=6 rows"),
    ],
    ids=["0d", "3d", "1d-rows", "2d-rows"],
)
def test_transform_slices_invalid_shape(shape, match):
    # A 3d array raised an UnboundLocalError, a 0d array an IndexError and
    # a row count other than nobs a bare Exception
    grouping = Grouping(pd.Index([1, 1, 2, 2, 3, 3]))
    with pytest.raises(ValueError, match=match):
        grouping.transform_slices(np.ones(shape), lambda x, idx: x.sum(0))


@pytest.mark.parametrize(
    "method, kind",
    [
        ("transform_dataframe", "frame"),
        ("transform_array", "array"),
        ("transform_array", "list"),
        ("transform_array", "frame"),
    ],
    ids=["dataframe", "array", "array-list", "array-frame"],
)
def test_transform_one_column(method, kind):
    # Group sums of one column are returned as a 1d array; kwargs are passed
    # on to the function. transform_array raised an AttributeError for a
    # list, and aligned a DataFrame with another index to the grouping's
    # index by label instead of using its rows in order.
    rng = np.random.default_rng(20261127)
    labels = np.array([2, 1, 2, 3, 1, 2])
    grouping = Grouping(pd.Index(labels))
    values = rng.standard_normal((6, 1))
    data = values
    if kind == "list":
        data = values.tolist()
    elif kind == "frame":
        index = grouping.index if method == "transform_dataframe" else None
        data = pd.DataFrame(values, index=index)
    out = getattr(grouping, method)(data, lambda x, scale: scale * x.sum(), scale=2.0)
    expected = [2.0 * values[labels == g, 0].sum() for g in (1, 2, 3)]
    assert out.shape == (3,)
    assert_allclose(out, expected, rtol=1e-12)


@pytest.mark.parametrize("method", ["transform_dataframe", "transform_array"])
def test_transform_rows_mismatch(method):
    grouping = Grouping(pd.Index([1, 1, 2, 2, 3, 3]))
    data = np.ones((5, 2))
    if method == "transform_dataframe":
        data = pd.DataFrame(data)
    # A bare Exception was raised before 0.16.0
    with pytest.raises(ValueError, match="does not have the same shape as index"):
        getattr(grouping, method)(data, lambda x: x.sum())


@pytest.mark.parametrize("names", [None, ["a", "b"]])
def test_grouping_2d_array(names):
    # The rows of a 2d array are the groups, as the tuples of a list are.
    # MultiIndex.from_tuples raised a ValueError for the array.
    rows = [(1, 0), (1, 1), (2, 0)]
    grouping = Grouping(np.array(rows), names=names)
    assert grouping.index.tolist() == rows
    assert list(grouping.group_names) == (names or ["group0", "group1"])
    assert grouping.index_shape == (2, 2)


def test_init_api():
    # make a multi-index panel
    grun_data = grunfeld.load_pandas().data
    multi_index_panel = grun_data.set_index(["firm", "year"]).index
    grouping = Grouping(multi_index_panel)
    # check group_names
    np.testing.assert_array_equal(grouping.group_names, ["firm", "year"])
    # check shape
    np.testing.assert_array_equal(grouping.index_shape, (11, 20))
    # check index_int
    np.testing.assert_array_equal(
        grouping.labels,
        [
            [
                5,
                5,
                5,
                5,
                5,
                5,
                5,
                5,
                5,
                5,
                5,
                5,
                5,
                5,
                5,
                5,
                5,
                5,
                5,
                5,
                8,
                8,
                8,
                8,
                8,
                8,
                8,
                8,
                8,
                8,
                8,
                8,
                8,
                8,
                8,
                8,
                8,
                8,
                8,
                8,
                4,
                4,
                4,
                4,
                4,
                4,
                4,
                4,
                4,
                4,
                4,
                4,
                4,
                4,
                4,
                4,
                4,
                4,
                4,
                4,
                2,
                2,
                2,
                2,
                2,
                2,
                2,
                2,
                2,
                2,
                2,
                2,
                2,
                2,
                2,
                2,
                2,
                2,
                2,
                2,
                1,
                1,
                1,
                1,
                1,
                1,
                1,
                1,
                1,
                1,
                1,
                1,
                1,
                1,
                1,
                1,
                1,
                1,
                1,
                1,
                7,
                7,
                7,
                7,
                7,
                7,
                7,
                7,
                7,
                7,
                7,
                7,
                7,
                7,
                7,
                7,
                7,
                7,
                7,
                7,
                9,
                9,
                9,
                9,
                9,
                9,
                9,
                9,
                9,
                9,
                9,
                9,
                9,
                9,
                9,
                9,
                9,
                9,
                9,
                9,
                10,
                10,
                10,
                10,
                10,
                10,
                10,
                10,
                10,
                10,
                10,
                10,
                10,
                10,
                10,
                10,
                10,
                10,
                10,
                10,
                6,
                6,
                6,
                6,
                6,
                6,
                6,
                6,
                6,
                6,
                6,
                6,
                6,
                6,
                6,
                6,
                6,
                6,
                6,
                6,
                3,
                3,
                3,
                3,
                3,
                3,
                3,
                3,
                3,
                3,
                3,
                3,
                3,
                3,
                3,
                3,
                3,
                3,
                3,
                3,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
            ],
            [
                0,
                1,
                2,
                3,
                4,
                5,
                6,
                7,
                8,
                9,
                10,
                11,
                12,
                13,
                14,
                15,
                16,
                17,
                18,
                19,
                0,
                1,
                2,
                3,
                4,
                5,
                6,
                7,
                8,
                9,
                10,
                11,
                12,
                13,
                14,
                15,
                16,
                17,
                18,
                19,
                0,
                1,
                2,
                3,
                4,
                5,
                6,
                7,
                8,
                9,
                10,
                11,
                12,
                13,
                14,
                15,
                16,
                17,
                18,
                19,
                0,
                1,
                2,
                3,
                4,
                5,
                6,
                7,
                8,
                9,
                10,
                11,
                12,
                13,
                14,
                15,
                16,
                17,
                18,
                19,
                0,
                1,
                2,
                3,
                4,
                5,
                6,
                7,
                8,
                9,
                10,
                11,
                12,
                13,
                14,
                15,
                16,
                17,
                18,
                19,
                0,
                1,
                2,
                3,
                4,
                5,
                6,
                7,
                8,
                9,
                10,
                11,
                12,
                13,
                14,
                15,
                16,
                17,
                18,
                19,
                0,
                1,
                2,
                3,
                4,
                5,
                6,
                7,
                8,
                9,
                10,
                11,
                12,
                13,
                14,
                15,
                16,
                17,
                18,
                19,
                0,
                1,
                2,
                3,
                4,
                5,
                6,
                7,
                8,
                9,
                10,
                11,
                12,
                13,
                14,
                15,
                16,
                17,
                18,
                19,
                0,
                1,
                2,
                3,
                4,
                5,
                6,
                7,
                8,
                9,
                10,
                11,
                12,
                13,
                14,
                15,
                16,
                17,
                18,
                19,
                0,
                1,
                2,
                3,
                4,
                5,
                6,
                7,
                8,
                9,
                10,
                11,
                12,
                13,
                14,
                15,
                16,
                17,
                18,
                19,
                0,
                1,
                2,
                3,
                4,
                5,
                6,
                7,
                8,
                9,
                10,
                11,
                12,
                13,
                14,
                15,
                16,
                17,
                18,
                19,
            ],
        ],
    )
    grouping = Grouping(multi_index_panel, names=["firms", "year"])
    np.testing.assert_array_equal(grouping.group_names, ["firms", "year"])

    # make a multi-index grouping
    anes_data = anes96.load_pandas().data
    multi_index_groups = anes_data.set_index(["educ", "income", "TVnews"]).index
    grouping = Grouping(multi_index_groups)
    np.testing.assert_array_equal(grouping.group_names, ["educ", "income", "TVnews"])
    np.testing.assert_array_equal(grouping.index_shape, (7, 24, 8))

    # make a list multi-index panel
    list_panel = multi_index_panel.tolist()
    grouping = Grouping(list_panel, names=["firms", "year"])
    np.testing.assert_array_equal(grouping.group_names, ["firms", "year"])
    np.testing.assert_array_equal(grouping.index_shape, (11, 20))

    # make a list multi-index grouping
    list_groups = multi_index_groups.tolist()
    grouping = Grouping(list_groups, names=["educ", "income", "TVnews"])
    np.testing.assert_array_equal(grouping.group_names, ["educ", "income", "TVnews"])
    np.testing.assert_array_equal(grouping.index_shape, (7, 24, 8))

    # single-variable index grouping
    index_group = multi_index_panel.get_level_values(0)
    grouping = Grouping(index_group)
    # No more inplace operations
    np.testing.assert_array_equal(grouping.group_names, ["firm"])
    np.testing.assert_array_equal(grouping.index_shape, (220,))

    # single variable list grouping
    list_group = multi_index_panel.get_level_values(0).tolist()
    grouping = Grouping(list_group)
    np.testing.assert_array_equal(grouping.group_names, ["group0"])
    np.testing.assert_array_equal(grouping.index_shape, 11 * 20)

    # test generic group names
    grouping = Grouping(list_groups)
    np.testing.assert_array_equal(grouping.group_names, ["group0", "group1", "group2"])


@pytest.mark.parametrize(
    "index", [None, ["x", "y", "z"], [10, 11, 12]], ids=["range", "str", "int"]
)
@pytest.mark.parametrize("hierarchical", [False, True])
def test_grouping_from_series(index, hierarchical):
    # The first value was looked up as the label 0, which raised a KeyError
    # (and with pandas 2 warned for an index of strings) for an index
    # without that label
    values = [(3, 1), (1, 1), (3, 2)] if hierarchical else [3, 1, 3]
    grouping = Grouping(pd.Series(values, index=index))
    assert grouping.index.tolist() == values
    assert grouping.nlevels == (2 if hierarchical else 1)
    grouping.count_categories()
    assert_equal(grouping.counts, [1, 2])


def test_combine_indices():
    # Moved from grouputils __main__ section
    rs = np.random.RandomState(985367)
    groups = rs.randint(0, 2, size=(10, 2))
    # smoke tests
    _ = combine_indices(groups, return_labels=True)
    _ = combine_indices(groups, prefix="g1,g2=", sep=",", return_labels=True)

    group0 = np.array(["sector0", "sector1"])[groups[:, 0]]
    group1 = np.array(["region0", "region1"])[groups[:, 1]]
    # smoke test
    _ = combine_indices(
        (group0, group1), prefix="sector,region=", sep=",", return_labels=True
    )
    uv, ux, u, label = combine_indices(
        (group0, group1), prefix="", sep=".", return_labels=True
    )
    group_joint = np.array(label)[uv.squeeze()]
    group_joint_expected = np.array(
        [
            "sector1.region0",
            "sector0.region1",
            "sector0.region0",
            "sector0.region1",
            "sector1.region1",
            "sector0.region0",
            "sector1.region0",
            "sector1.region0",
            "sector0.region1",
            "sector0.region0",
        ],
        dtype="|U15",
    )
    assert_equal(group_joint, group_joint_expected)


@pytest.mark.parametrize("layout", ["C", "F", "strided"])
def test_combine_indices_2d_layout(layout):
    # A 2d array that is not C-contiguous is copied before the rows are
    # viewed as records
    rng = np.random.default_rng(20261127)
    groups = rng.integers(0, 3, size=(12, 2))
    if layout == "F":
        arg = np.asfortranarray(groups)
    elif layout == "strided":
        wide = np.zeros((12, 4), dtype=groups.dtype)
        wide[:, ::2] = groups
        arg = wide[:, ::2]
    else:
        arg = groups
    assert arg.flags.c_contiguous == (layout == "C")

    uni_inv, uni_idx, uni = combine_indices(arg)
    rows = [tuple(row) for row in groups.tolist()]
    expected_uni = sorted(set(rows))
    assert_equal(uni, np.array(expected_uni))
    # uni_inv had shape (12, 1) with numpy 2
    assert uni_inv.shape == (12,)
    assert_equal(uni_inv, [expected_uni.index(row) for row in rows])
    assert_equal(uni_idx, [rows.index(row) for row in expected_uni])
    assert_equal(uni[uni_inv], groups)


@pytest.mark.parametrize(
    "groups, expected",
    [
        ([3, 1, 3, 2], ["g=1", "g=2", "g=3"]),
        (["aa", "bb", "aa"], ["g=aa", "g=bb"]),
        (["red", "blue", "red"], ["g=blue", "g=red"]),
    ],
    ids=["int", "str-equal-length", "str"],
)
def test_combine_indices_labels_1d(groups, expected):
    # Labels of 1d groups raised a TypeError or, for strings of equal
    # length, were the characters joined by sep ("g=a.a")
    uni_inv, uni_idx, uni, label = combine_indices(
        groups, prefix="g=", return_labels=True
    )
    assert label == expected
    assert_equal(np.asarray(groups), uni[uni_inv])


@pytest.mark.smoke
def test_group_sums():
    # Moved from grouputils __main__ section

    g = np.array([0, 0, 1, 2, 1, 1, 2, 0])

    assert isinstance(
        group_sums(
            np.arange(len(g) * 3 * 2).reshape(len(g), 3, 2), g, use_bincount=False
        ),
        np.ndarray,
    )
    assert isinstance(
        group_sums(np.arange(len(g) * 3 * 2).reshape(len(g), 3, 2)[:, :, 0], g),
        np.ndarray,
    )
    assert isinstance(
        group_sums(np.arange(len(g) * 3 * 2).reshape(len(g), 3, 2)[:, :, 1], g),
        np.ndarray,
    )


def test_group_sums_orientation_consistent():
    """Both use_bincount paths return (n_groups, n_features) (GH9921)."""
    g = np.array([0, 0, 1, 2, 1, 1, 2, 0])
    x = np.arange(len(g) * 3).reshape(len(g), 3, order="F")
    a = group_sums(x, g, use_bincount=True)
    b = group_sums(x, g, use_bincount=False)
    assert a.shape == b.shape == (3, 3)  # 3 groups (0,1,2), 3 features
    assert_allclose(a, b)


@pytest.mark.parametrize(
    "shape, use_bincount",
    [((9,), True), ((9,), False), ((9, 2), True), ((9, 2), False), ((9, 2, 3), False)],
)
def test_group_sums_values(shape, use_bincount):
    # Integer-valued data, so that the sums are exact in any order
    rng = np.random.default_rng(20261127)
    group = np.array([2, 0, 1, 1, 0, 2, 2, 0, 1])
    x = rng.integers(-5, 6, size=shape).astype(float)
    result = group_sums(x, group, use_bincount=use_bincount)
    # 1d x is one feature; higher dimensions are kept after the group axis
    flat = pd.DataFrame(x.reshape(shape[0], -1)).groupby(group).sum().to_numpy()
    expected = flat.reshape((3, *shape[1:])) if len(shape) > 1 else flat
    assert result.shape == expected.shape
    assert_allclose(result, expected, rtol=1e-12)


@pytest.mark.parametrize(
    "group",
    [[100, 100, 300, 300, 300, 700], [700, 100, 300, 100, 300, 300]],
    ids=["sorted", "unsorted"],
)
@pytest.mark.parametrize("use_bincount", [True, False])
def test_group_sums_large_labels(use_bincount, group):
    # max(group) > 2 * nobs, so the bincount path relabels the groups instead
    # of returning 701 rows. The rows follow the sorted labels; the bincount
    # path put them in the order in which the labels first occur.
    group = np.array(group)
    x = np.arange(1.0, 13.0).reshape(6, 2)
    result = group_sums(x, group, use_bincount=use_bincount)
    expected = pd.DataFrame(x).groupby(group).sum().to_numpy()
    assert result.shape == (3, 2)
    assert_allclose(result, expected, rtol=1e-12)


def test_group_sums_3d_bincount():
    with pytest.raises(ValueError, match="not implemented"):
        group_sums(np.ones((4, 2, 2)), np.array([0, 0, 1, 1]))


@pytest.mark.parametrize("as_list", [False, True])
@pytest.mark.parametrize(
    "group", [[2, 0, 1, 1, 0, 2, 2, 0, 1], [2, 0, 1]], ids=["nobs9", "nobs3"]
)
@pytest.mark.parametrize(
    "to_dummy",
    [np.asarray, csr_array, sparse.csr_array, "dummy_sparse"],
    ids=["ndarray", "compat_csr_array", "csr_array", "dummy_sparse"],
)
def test_group_sums_dummy(to_dummy, group, as_list):
    # A scipy sparse array raised a ValueError. With three observations, x
    # has as many columns as there are observations and groups, so that an
    # element-wise product was returned instead of the sums.
    rng = np.random.default_rng(20261127)
    group = np.array(group)
    x = rng.integers(-5, 6, size=(group.shape[0], 3)).astype(float)
    if isinstance(to_dummy, str):
        dummy = dummy_sparse(group)
    else:
        dummy = to_dummy(pd.get_dummies(group).to_numpy(dtype=float))
    with pytest.warns(FutureWarning, match="group_sums_dummy is deprecated") as record:
        result = group_sums_dummy(x.tolist() if as_list else x, dummy)
    # the warning points at the caller
    assert record[0].filename == __file__
    expected = pd.DataFrame(x).groupby(group).sum().to_numpy().T
    assert isinstance(result, np.ndarray)
    assert_allclose(result, expected, rtol=1e-12)


def test_group_demean_default():
    """group_demean works with default use_bincount and demeans by group size (GH9921)."""
    g = np.array([0, 0, 1, 1, 1, 2, 2, 2])
    x = np.array([1.0, 3.0, 1.0, 2.0, 3.0, 10.0, 20.0, 30.0])
    demeaned, means = Group(g).group_demean(x)
    # group means: 0->2, 1->2, 2->20
    expected = x - np.array([2, 2, 2, 2, 2, 20, 20, 20])
    assert_allclose(demeaned, expected)
    assert_allclose(means, [2.0, 2.0, 20.0])


@pytest.mark.parametrize("use_bincount", [True, False])
@pytest.mark.parametrize("ndim", [1, 2])
def test_group_demean_values(ndim, use_bincount):
    rng = np.random.default_rng(20261127)
    group = np.array(["b", "a", "c", "a", "b", "b", "c"])
    x = rng.standard_normal((7, 3))
    if ndim == 1:
        x = x[:, 0]
    demeaned, means = Group(group).group_demean(x, use_bincount=use_bincount)
    frame = pd.DataFrame(x)
    expected_means = frame.groupby(group).mean().to_numpy()
    expected = (frame - frame.groupby(group).transform("mean")).to_numpy()
    if ndim == 1:
        expected_means = expected_means[:, 0]
        expected = expected[:, 0]
    assert means.shape == expected_means.shape
    assert demeaned.shape == x.shape
    assert_allclose(means, expected_means, rtol=1e-12)
    assert_allclose(demeaned, expected, rtol=1e-10)


def test_group_counts_and_labels():
    group = np.array(["b", "a", "c", "a", "b", "b"])
    assert_equal(Group(group).counts(), [2, 3, 1])
    assert Group(group).labels() == ["a", "b", "c"]
    # A name becomes the prefix of the labels
    assert Group(group, name="g").labels() == ["g=a", "g=b", "g=c"]


@pytest.mark.parametrize("as_tuple", [True, False])
def test_group_labels_2d(as_tuple):
    # The unique pairs are (1, 1), (2, 0) and (2, 1)
    first = np.array([2, 1, 2, 1, 2])
    second = np.array([0, 1, 1, 1, 0])
    group = (first, second) if as_tuple else np.column_stack((first, second))
    grp = Group(group, name="ab")
    assert grp.n_groups == 3
    assert grp.labels() == ["ab=1.1", "ab=2.0", "ab=2.1"]
    # separator and prefix can be changed before the labels are built
    grp.separator = "-"
    grp.prefix = ""
    assert grp.labels() == ["1-1", "2-0", "2-1"]


@pytest.mark.parametrize("as_tuple", [True, False])
def test_group_2d_counts_and_demean(as_tuple):
    # group_int had shape (nobs, 1) with numpy 2, so that counts,
    # group_demean and the sparse dummy raised a ValueError
    first = np.array([2, 1, 2, 1, 2, 1])
    second = np.array([0, 1, 1, 1, 0, 0])
    group = (first, second) if as_tuple else pd.DataFrame({"a": first, "b": second})
    grp = Group(group)
    rng = np.random.default_rng(20261127)
    x = pd.Series(rng.standard_normal(6))
    grouped = x.groupby([first, second])
    codes = grouped.ngroup().to_numpy()
    assert_equal(grp.group_int, codes)
    assert_equal(grp.counts(), grouped.size().to_numpy())
    demeaned, means = grp.group_demean(x.to_numpy())
    assert_allclose(means, grouped.mean().to_numpy(), rtol=1e-12)
    expected = (x - grouped.transform("mean")).to_numpy()
    assert_allclose(demeaned, expected, rtol=1e-10)
    expected_dummy = (codes[:, None] == np.arange(4)).astype(np.int8)
    assert_equal(grp.dummy(sparse=True).toarray(), expected_dummy)


@pytest.mark.parametrize("kind", ["1d", "2d", "tuple"])
@pytest.mark.parametrize(
    "drop_idx, is_sparse, dtype",
    [(None, False, int), (None, False, float), (1, False, int), (None, True, np.int8)],
    ids=["dense", "dense-float", "drop", "sparse"],
)
def test_group_dummy(drop_idx, is_sparse, dtype, kind):
    # The dense dummy of a tuple of groups raised a ValueError, and that of a
    # 2d array was a 3d array of element-wise comparisons
    first = np.array(["b", "a", "c", "a", "b", "b"])
    second = np.array([1, 0, 0, 0, 1, 0])
    if kind == "1d":
        group = first
        labels = first
    else:
        group = (first, second) if kind == "tuple" else np.column_stack((first, second))
        # The unique pairs sort as these strings: a.0, b.0, b.1, c.0
        labels = [f"{a}.{b}" for a, b in zip(first, second, strict=True)]
    expected = pd.get_dummies(pd.Series(labels)).to_numpy(dtype=dtype)
    if drop_idx is not None:
        expected = np.delete(expected, drop_idx, axis=1)
    grp = Group(group)
    if kind != "1d":
        # One row per observation; a tuple was stored as (2, nobs)
        assert grp.group.shape == (6, 2)
        assert_equal(grp.group[:, 0], first)
    result = grp.dummy(drop_idx=drop_idx, sparse=is_sparse, dtype=dtype)
    if is_sparse:
        assert sparse.issparse(result)
        result = result.toarray()
    assert result.dtype == np.dtype(dtype)
    assert_equal(result, expected)


def test_group_dummy_nan():
    # np.unique gives NaN one group. The dense dummy compared the values, and
    # since NaN != NaN, the column of that group was all zeros.
    grp = Group(np.array([1.0, np.nan, 2.0, np.nan]))
    expected = np.array([[1, 0, 0], [0, 0, 1], [0, 1, 0], [0, 0, 1]])
    assert_equal(grp.counts(), [1, 1, 2])
    assert_equal(grp.dummy(), expected)
    assert_equal(grp.dummy(sparse=True).toarray(), expected)


@pytest.mark.parametrize("other_is_group", [False, True])
def test_group_interaction(other_is_group):
    # interaction passed the Group itself to combine_indices and raised a
    # ValueError
    first = np.array(["b", "a", "c", "a", "b", "b"])
    second = np.array([1, 0, 0, 0, 1, 0])
    third = np.array([0, 0, 0, 1, 1, 1])
    zeros = pd.Series(np.zeros(6))
    other = Group(second) if other_is_group else second
    with pytest.warns(FutureWarning, match="interaction is deprecated") as record:
        pair = Group(first).interaction(other)
    # the warning points at the caller
    assert record[0].filename == __file__
    assert isinstance(pair, Group)
    assert_equal(pair.group_int, zeros.groupby([first, second]).ngroup().to_numpy())
    assert pair.labels() == ["a.0", "b.0", "b.1", "c.0"]
    # The interaction with a third grouping adds a column
    other = Group(third) if other_is_group else third
    with pytest.warns(FutureWarning, match="interaction is deprecated"):
        triple = pair.interaction(other)
    expected = zeros.groupby([first, second, third]).ngroup().to_numpy()
    assert triple.n_groups == 6
    assert_equal(triple.group_int, expected)


@pytest.mark.smoke
def test_group_class():
    # Moved from grouputils __main__ section
    g = np.array([0, 0, 1, 2, 1, 1, 2, 0])

    x = np.arange(len(g) * 3).reshape(len(g), 3, order="F")
    mygroup = Group(g)

    assert isinstance(mygroup.group_int, np.ndarray)
    assert isinstance(mygroup.group_sums(x), np.ndarray)
    lbls = mygroup.labels()
    assert isinstance(lbls, list)
    assert all(isinstance(lbl, str) for lbl in lbls)


def test_dummy_sparse():
    # See GH#5687

    g = np.array([0, 0, 2, 1, 1, 2, 0])
    indi = dummy_sparse(g)
    assert isinstance(indi, sparse.csr_array)
    result = indi.toarray()
    expected = np.array(
        [[1, 0, 0], [1, 0, 0], [0, 0, 1], [0, 1, 0], [0, 1, 0], [0, 0, 1], [1, 0, 0]],
        dtype=np.int8,
    )
    assert_equal(result, expected)

    # current behavior with missing groups
    g = np.array([0, 0, 2, 0, 2, 0])
    indi = dummy_sparse(g)
    result = indi.toarray()
    expected = np.array(
        [[1, 0, 0], [1, 0, 0], [0, 0, 1], [1, 0, 0], [0, 0, 1], [1, 0, 0]],
        dtype=np.int8,
    )
    assert_equal(result, expected)


@pytest.mark.parametrize(
    "labels",
    [
        [1, 1, 2, 2, 3],  # sorted, the last group has one member
        [3, 1, 2],  # unique, every group has one member
        [2, 1, 2, 3, 1],  # unsorted, the group 3 has one member
    ],
)
def test_grouping_slices_group_with_one_member(labels):
    # Index.get_loc returns an int for a value that occurs once, so the
    # group's row of a 2d array was passed to the function as a 1d array
    labels = np.array(labels)
    grouping = Grouping(pd.Index(labels))
    groups, counts = np.unique(labels, return_counts=True)

    grouping.get_slices()
    positions = np.arange(labels.shape[0])
    for group, idx in zip(groups, grouping.slices, strict=True):
        assert positions[idx].tolist() == np.flatnonzero(labels == group).tolist()

    rng = np.random.default_rng(20261126)
    data = rng.standard_normal((labels.shape[0], 2))
    result = grouping.transform_slices(data, lambda x, idx: x.sum(0))
    expected = pd.DataFrame(data).groupby(labels).sum().to_numpy()
    assert_allclose(result, expected, rtol=1e-12)

    # The number of rows of each group, from a 2d and a 1d array
    for values in (data, data[:, 0]):
        result = grouping.transform_slices(values, lambda x, idx: [len(x)])
        assert_equal(result, counts[:, None])
