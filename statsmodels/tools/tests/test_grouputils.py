from statsmodels.compat.pandas import assert_frame_equal, assert_series_equal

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
    with pytest.raises(Exception, match="not be sorted"):
        unsorted_grouping.check_index(unique=False)
    with pytest.raises(Exception, match="not be sorted"):
        unsorted_grouping.check_index(unique=False, index=pd.Index([2, 1, 3]))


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


def test_group_demean_default():
    """group_demean works with default use_bincount and demeans by group size (GH9921)."""
    g = np.array([0, 0, 1, 1, 1, 2, 2, 2])
    x = np.array([1.0, 3.0, 1.0, 2.0, 3.0, 10.0, 20.0, 30.0])
    demeaned, means = Group(g).group_demean(x)
    # group means: 0->2, 1->2, 2->20
    expected = x - np.array([2, 2, 2, 2, 2, 20, 20, 20])
    assert_allclose(demeaned, expected)
    assert_allclose(means, [2.0, 2.0, 20.0])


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
