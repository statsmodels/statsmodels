from statsmodels.compat.python import lrange

from io import BytesIO
from itertools import product
import warnings

import numpy as np
from numpy.testing import assert_, assert_allclose
import pandas as pd
import pytest

from statsmodels.api import datasets

# utilities for the tests

try:
    import matplotlib.pyplot as plt
except ImportError:
    pass

# other functions to be tested for accuracy
# the main drawing function
from statsmodels.graphics.mosaicplot import (
    _hierarchical_split,
    _key_splitting,
    _normalize_split,
    _reduce_dict,
    _split_rect,
    mosaic,
)


@pytest.mark.thread_unsafe(reason="Uses matplotlib")
@pytest.mark.matplotlib
def test_data_conversion(close_figures):
    # It will not reorder the elements
    # so the dictionary will look odd
    # as it key order has the c and b
    # keys swapped

    _, ax = plt.subplots(4, 4)
    data = {"ax": 1, "bx": 2, "cx": 3}
    mosaic(data, ax=ax[0, 0], title="basic dict", axes_label=False)
    data = pd.Series(data)
    mosaic(data, ax=ax[0, 1], title="basic series", axes_label=False)
    data = [1, 2, 3]
    mosaic(data, ax=ax[0, 2], title="basic list", axes_label=False)
    data = np.asarray(data)
    mosaic(data, ax=ax[0, 3], title="basic array", axes_label=False)
    plt.close("all")

    data = {("ax", "cx"): 1, ("bx", "cx"): 2, ("ax", "dx"): 3, ("bx", "dx"): 4}
    mosaic(data, ax=ax[1, 0], title="compound dict", axes_label=False)
    mosaic(
        data, ax=ax[2, 0], title="inverted keys dict", index=[1, 0], axes_label=False
    )
    data = pd.Series(data)
    mosaic(data, ax=ax[1, 1], title="compound series", axes_label=False)
    mosaic(data, ax=ax[2, 1], title="inverted keys series", index=[1, 0])
    data = [[1, 2], [3, 4]]
    mosaic(data, ax=ax[1, 2], title="compound list", axes_label=False)
    mosaic(data, ax=ax[2, 2], title="inverted keys list", index=[1, 0])
    data = np.array([[1, 2], [3, 4]])
    mosaic(data, ax=ax[1, 3], title="compound array", axes_label=False)
    mosaic(
        data, ax=ax[2, 3], title="inverted keys array", index=[1, 0], axes_label=False
    )
    plt.close("all")

    gender = ["male", "male", "male", "female", "female", "female"]
    pet = ["cat", "dog", "dog", "cat", "dog", "cat"]
    data = pd.DataFrame({"gender": gender, "pet": pet})
    mosaic(data, ["gender"], ax=ax[3, 0], title="dataframe by key 1", axes_label=False)
    mosaic(data, ["pet"], ax=ax[3, 1], title="dataframe by key 2", axes_label=False)
    mosaic(data, ["gender", "pet"], ax=ax[3, 2], title="both keys", axes_label=False)
    mosaic(
        data, ["pet", "gender"], ax=ax[3, 3], title="keys inverted", axes_label=False
    )
    plt.close("all")
    plt.suptitle("testing data conversion (plot 1 of 4)")


@pytest.mark.thread_unsafe(reason="Uses matplotlib")
@pytest.mark.matplotlib
def test_mosaic_simple(close_figures):
    # display a simple plot of 4 categories of data, splitted in four
    # levels with increasing size for each group
    # creation of the levels
    key_set = (
        ["male", "female"],
        ["old", "adult", "young"],
        ["worker", "unemployed"],
        ["healty", "ill"],
    )
    # the cartesian product of all the categories is
    # the complete set of categories
    keys = list(product(*key_set))
    data = dict(zip(keys, range(1, 1 + len(keys)), strict=True))
    # which colours should I use for the various categories?
    # put it into a dict
    props = {}
    # males and females in blue and red
    props[("male",)] = {"color": "b"}
    props[("female",)] = {"color": "r"}
    # all the groups corresponding to ill groups have a different color
    for key in keys:
        if "ill" in key:
            if "male" in key:
                props[key] = {"color": "BlueViolet", "hatch": "+"}
            else:
                props[key] = {"color": "Crimson", "hatch": "+"}
    # mosaic of the data, with given gaps and colors
    mosaic(data, gap=0.05, properties=props, axes_label=False)
    plt.suptitle("syntetic data, 4 categories (plot 2 of 4)")


@pytest.mark.thread_unsafe(reason="Uses matplotlib")
@pytest.mark.matplotlib
@pytest.mark.parametrize("dtype", ["uint8", "int8"])
@pytest.mark.parametrize("statistic", [False, True])
def test_mosaic_integer_counts(dtype, statistic, close_figures):
    # the margins of a table of small integer counts wrapped around, which
    # gave wrong tiles and colors, or raised for int8
    counts = np.random.default_rng(1218).integers(1, 20, size=(2, 8, 8))

    def tiles(table):
        fig, rects = mosaic(table, statistic=statistic, labelizer=lambda k: "")
        colors = [patch.get_facecolor() for patch in fig.axes[0].patches]
        plt.close(fig)
        return rects, colors

    expected, expected_colors = tiles(counts.astype(float))
    actual, actual_colors = tiles(counts.astype(dtype))
    assert actual.keys() == expected.keys()
    for key in expected:
        assert_allclose(actual[key], expected[key], rtol=1e-12)
    assert_allclose(actual_colors, expected_colors, rtol=1e-12)


@pytest.mark.thread_unsafe(reason="Uses matplotlib")
@pytest.mark.matplotlib
def test_mosaic(close_figures):
    # make the same analysis on a known dataset

    # load the data and clean it a bit
    affairs = datasets.fair.load_pandas()
    datas = affairs.exog
    # any time greater than 0 is cheating
    datas["cheated"] = affairs.endog > 0
    # sort by the marriage quality and give meaningful name
    # [rate_marriage, age, yrs_married, children,
    # religious, educ, occupation, occupation_husb]
    datas = datas.sort_values(["rate_marriage", "religious"])

    num_to_desc = {1: "awful", 2: "bad", 3: "intermediate", 4: "good", 5: "wonderful"}
    datas["rate_marriage"] = datas["rate_marriage"].map(num_to_desc)
    num_to_faith = {
        1: "non religious",
        2: "poorly religious",
        3: "religious",
        4: "very religious",
    }
    datas["religious"] = datas["religious"].map(num_to_faith)
    num_to_cheat = {False: "faithful", True: "cheated"}
    datas["cheated"] = datas["cheated"].map(num_to_cheat)
    # finished cleaning
    _, ax = plt.subplots(2, 2)
    mosaic(
        datas, ["rate_marriage", "cheated"], ax=ax[0, 0], title="by marriage happiness"
    )
    mosaic(datas, ["religious", "cheated"], ax=ax[0, 1], title="by religiosity")
    mosaic(
        datas,
        ["rate_marriage", "religious", "cheated"],
        ax=ax[1, 0],
        title="by both",
        labelizer=lambda k: "",
    )
    ax[1, 0].set_xlabel("marriage rating")
    ax[1, 0].set_ylabel("religion status")
    mosaic(
        datas,
        ["religious", "rate_marriage"],
        ax=ax[1, 1],
        title="inter-dependence",
        axes_label=False,
    )
    plt.suptitle("extramarital affairs (plot 3 of 4)")


@pytest.mark.thread_unsafe(reason="Uses matplotlib")
@pytest.mark.matplotlib
def test_mosaic_very_complex(close_figures):
    # make a scattermatrix of mosaic plots to show the correlations between
    # each pair of variable in a dataset. Could be easily converted into a
    # new function that does this automatically based on the type of data
    key_name = ["gender", "age", "health", "work"]
    key_base = (
        ["male", "female"],
        ["old", "young"],
        ["healty", "ill"],
        ["work", "unemployed"],
    )
    keys = list(product(*key_base))
    data = dict(zip(keys, range(1, 1 + len(keys)), strict=True))
    props = {}
    props[("male", "old")] = {"color": "r"}
    props[("female",)] = {"color": "pink"}
    L = len(key_base)
    _, axes = plt.subplots(L, L)
    for i in range(L):
        for j in range(L):
            m = set(range(L)).difference({i, j})
            if i == j:
                axes[i, i].text(0.5, 0.5, key_name[i], ha="center", va="center")
                axes[i, i].set_xticks([])
                axes[i, i].set_xticklabels([])
                axes[i, i].set_yticks([])
                axes[i, i].set_yticklabels([])
            else:
                ji = max(i, j)
                ij = min(i, j)
                temp_data = {
                    (k[ij], k[ji]) + tuple(k[r] for r in m): v for k, v in data.items()
                }

                keys = list(temp_data.keys())
                for k in keys:
                    value = _reduce_dict(temp_data, k[:2])
                    temp_data[k[:2]] = value
                    del temp_data[k]
                mosaic(
                    temp_data,
                    ax=axes[i, j],
                    axes_label=False,
                    properties=props,
                    gap=0.05,
                    horizontal=i > j,
                )
    plt.suptitle("old males should look bright red,  (plot 4 of 4)")


@pytest.mark.thread_unsafe(reason="Uses matplotlib")
@pytest.mark.matplotlib
def test_axes_labeling(close_figures):
    rs = np.random.RandomState(8389231)

    key_set = (
        ["male", "female"],
        ["old", "adult", "young"],
        ["worker", "unemployed"],
        ["yes", "no"],
    )
    # the cartesian product of all the categories is
    # the complete set of categories
    keys = list(product(*key_set))
    data = dict(zip(keys, rs.rand(len(keys)), strict=True))

    def labelizer(k):
        return "".join(s[0] for s in k)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 8))
    mosaic(data, ax=ax1, labelizer=labelizer, horizontal=True, label_rotation=45)
    mosaic(
        data,
        ax=ax2,
        labelizer=labelizer,
        horizontal=False,
        label_rotation=[0, 45, 90, 0],
    )
    fig.suptitle("correct alignment of the axes labels")


# counts of a 3 x 2 table (rows are the first level, columns the second level)
TABLE_3X2 = np.array([[12.0, 4.0], [3.0, 9.0], [0.0, 10.0]])


def _tiles_two_levels(table, gap0, gap1, horizontal, labels=None):
    # Closed form of the documented tiling of a two level table: the first
    # level splits the unit square into pieces whose sizes are proportional
    # to the row totals, the second splits each piece in proportion to its
    # cells.  Splitting n pieces with gap g leaves n - 1 gaps of g, so every
    # piece shrinks by the factor 1 / (1 + g * (n - 1)).
    n_rows, n_cols = table.shape
    row_totals = table.sum(axis=1)
    ext0 = 1 + gap0 * (n_rows - 1)
    ext1 = 1 + gap1 * (n_cols - 1)
    row_labels, col_labels = labels or (
        [str(i) for i in range(n_rows)],
        [str(j) for j in range(n_cols)],
    )
    tiles = {}
    for i in range(n_rows):
        start0 = (row_totals[:i].sum() / table.sum() + gap0 * i) / ext0
        size0 = row_totals[i] / table.sum() / ext0
        for j in range(n_cols):
            start1 = (table[i, :j].sum() / row_totals[i] + gap1 * j) / ext1
            size1 = table[i, j] / row_totals[i] / ext1
            if horizontal:
                tile = (start0, start1, size0, size1)
            else:
                tile = (start1, start0, size1, size0)
            tiles[(row_labels[i], col_labels[j])] = tile
    return tiles


@pytest.mark.thread_unsafe(reason="Uses matplotlib")
@pytest.mark.matplotlib
@pytest.mark.parametrize("horizontal", [True, False])
@pytest.mark.parametrize(
    "gap, gaps",
    [
        (0.0, (0.0, 0.0)),
        (0.05, (0.05, 0.05 / 1.5)),
        ([0.1, 0.02], (0.1, 0.02)),
        ([0.1], (0.1, 0.1 / 1.5)),
    ],
)
def test_mosaic_tile_geometry(close_figures, gap, gaps, horizontal):
    fig, rects = mosaic(TABLE_3X2, gap=gap, horizontal=horizontal)
    ax = fig.axes[0]
    expected = _tiles_two_levels(TABLE_3X2, *gaps, horizontal)

    assert list(rects) == list(expected)
    for key, tile in expected.items():
        assert_allclose(rects[key], tile, atol=1e-12)
    # the tile area is proportional to the count, with the same factor for
    # all the tiles (an empty cell has no area)
    areas = np.array([w * h for _, _, w, h in rects.values()])
    ext = (1 + gaps[0] * 2) * (1 + gaps[1])
    assert_allclose(areas, TABLE_3X2.ravel() / TABLE_3X2.sum() / ext, atol=1e-15)

    # the rectangles that are drawn are the rectangles that are returned,
    # labelled with the key of the tile, and the label is at their center
    assert len(ax.patches) == len(rects)
    assert len(ax.texts) == len(rects)
    for patch, text, (key, (x, y, w, h)) in zip(
        ax.patches, ax.texts, rects.items(), strict=True
    ):
        assert patch.get_label() == "\n".join(key)
        assert text.get_text() == "\n".join(key)
        assert_allclose(
            [patch.get_x(), patch.get_y(), patch.get_width(), patch.get_height()],
            [x, y, w, h],
            atol=1e-15,
        )
        assert_allclose(text.get_position(), (x + w / 2, y + h / 2), atol=1e-15)


@pytest.mark.thread_unsafe(reason="Uses matplotlib")
@pytest.mark.matplotlib
@pytest.mark.parametrize(
    "form",
    ["array", "list", "dict", "series", "dataframe", "array_index"],
)
def test_mosaic_input_forms(close_figures, form):
    # the same contingency table in all the forms that mosaic accepts gives
    # the same tiles
    rows = ["r0", "r1", "r2"]
    cols = ["c0", "c1"]
    gap = 0.01
    labels = (rows, cols)
    table = TABLE_3X2
    if form == "array":
        data, kwargs, labels = table, {}, None
    elif form == "list":
        data, kwargs, labels = table.tolist(), {}, None
    elif form == "array_index":
        # swapping the order of the categories transposes the table
        data, kwargs, labels = table, {"index": [1, 0]}, None
        table = table.T
    else:
        counts = {
            (r, c): table[i, j]
            for i, r in enumerate(rows)
            for j, c in enumerate(cols)
        }
        if form == "dict":
            data, kwargs = counts, {}
        elif form == "series":
            data, kwargs = pd.Series(counts), {}
        else:
            # one row per observation
            obs = [k for k, n in counts.items() for _ in range(int(n))]
            data = pd.DataFrame(obs, columns=["row", "col"])
            kwargs = {"index": ["row", "col"]}
            # every row label occurs, an empty cell is filled with zero
            assert set(data["row"]) == set(rows)

    _, rects = mosaic(data, gap=gap, **kwargs)
    expected = _tiles_two_levels(table, gap, gap / 1.5, True, labels)
    assert list(rects) == list(expected)
    for key, tile in expected.items():
        assert_allclose(rects[key], tile, atol=1e-12)


def _counts_with_missing():
    index = pd.MultiIndex.from_product([["a", "b"], ["x", "y"]])
    return pd.Series([1.0, np.nan, 3.0, 4.0], index=index)


@pytest.mark.thread_unsafe(reason="Uses matplotlib")
@pytest.mark.matplotlib
@pytest.mark.parametrize("form", ["array", "dict", "series"])
def test_mosaic_missing_count(close_figures, form):
    # a missing count raises, as a negative count does, instead of giving
    # every tile nan coordinates
    counts = _counts_with_missing()
    data = {
        "array": counts.to_numpy().reshape(2, 2),
        "dict": counts.to_dict(),
        "series": counts,
    }[form]
    with pytest.raises(ValueError, match="counts must not be missing"):
        mosaic(data)


@pytest.mark.thread_unsafe(reason="Uses matplotlib")
@pytest.mark.matplotlib
def test_mosaic_missing_count_nullable(close_figures, nullable_dtype):
    # NA raises the error of nan
    counts = _counts_with_missing().astype(nullable_dtype)
    with pytest.raises(ValueError, match="counts must not be missing"):
        mosaic(counts)


@pytest.mark.thread_unsafe(reason="Uses matplotlib")
@pytest.mark.matplotlib
@pytest.mark.parametrize("horizontal", [True, False])
def test_mosaic_axes_tick_positions(close_figures, horizontal):
    # Four levels of categories, one per side of the plot. The tick of a
    # value is at the center of the tile of that value, in the first (or
    # last) tile of the preceding levels, as laid out by the closed form
    # of the split of the unit square into pieces proportional to counts.
    counts = (np.arange(24.0).reshape(3, 2, 2, 2) % 7) + 1.0
    total = counts.sum()
    fig, _ = mosaic(counts, gap=0.0, horizontal=horizontal)
    fig.canvas.draw()
    ax, ax_right, ax_top = fig.axes
    assert ax_right.yaxis.get_ticks_position() == "right"
    assert ax_top.xaxis.get_ticks_position() == "top"

    def centers(n, start=0.0, size=1.0):
        # centers of pieces with sizes n inside the interval [start, start +
        # size]
        edges = np.cumsum(np.r_[0.0, n]) / np.sum(n)
        return start + size * (edges[:-1] + edges[1:]) / 2

    n0 = counts.sum(axis=(1, 2, 3))
    if horizontal:
        # the first level splits along x, the second along y, ...
        x_bottom = centers(n0)
        y_left = centers(counts[0].sum(axis=(1, 2)))
        # tile (0, last): the whole height of the column of 0
        x_top = centers(counts[0, -1].sum(axis=-1), 0.0, n0[0] / total)
        # tile (last, last, last): y extent of the tile (last, last)
        row = counts[-1].sum(axis=(1, 2))
        y_right = centers(
            counts[-1, -1, -1], row[:-1].sum() / row.sum(), row[-1] / row.sum()
        )
        expected = {
            "ax_x": (x_bottom, ["0", "1", "2"]),
            "ax_y": (y_left, ["0", "1"]),
            "top": (x_top, ["0", "1"]),
            "right": (y_right, ["0", "1"]),
        }
    else:
        # the first level splits along y, the second along x, ...
        y_left = centers(n0)
        x_top = centers(counts[-1].sum(axis=(1, 2)))
        y_right = centers(
            counts[-1, -1].sum(axis=-1), n0[:-1].sum() / total, n0[-1] / total
        )
        # tile (0, last, 0): x extent of the tile (0, last)
        col = counts[0].sum(axis=(1, 2))
        x_bottom = centers(
            counts[0, -1, 0], col[:-1].sum() / col.sum(), col[-1] / col.sum()
        )
        expected = {
            "ax_x": (x_bottom, ["0", "1"]),
            "ax_y": (y_left, ["0", "1", "2"]),
            "top": (x_top, ["0", "1"]),
            "right": (y_right, ["0", "1"]),
        }
    ticks = {
        "ax_x": ax.xaxis,
        "ax_y": ax.yaxis,
        "top": ax_top.xaxis,
        "right": ax_right.yaxis,
    }
    for name, (positions, labels) in expected.items():
        axis = ticks[name]
        assert_allclose(axis.get_ticklocs(), positions)
        assert [t.get_text() for t in axis.get_ticklabels()] == labels


@pytest.mark.thread_unsafe(reason="Uses matplotlib")
@pytest.mark.matplotlib
@pytest.mark.parametrize(
    "label_rotation, rotations",
    [(30, [30, 30, 30, 30]), ([10, 20, 30, 40], [10, 20, 30, 40])],
)
def test_mosaic_label_rotation(close_figures, label_rotation, rotations):
    # the labels of the four sides are rotated, in the order bottom, left,
    # top and right for a plot that starts with a horizontal split
    counts = np.ones((2, 2, 2, 2))
    fig, _ = mosaic(counts, label_rotation=label_rotation)
    ax, ax_right, ax_top = fig.axes
    sides = [ax.xaxis, ax.yaxis, ax_top.xaxis, ax_right.yaxis]
    for axis, rotation in zip(sides, rotations, strict=True):
        labels = axis.get_ticklabels()
        assert len(labels) == 2
        assert_allclose([t.get_rotation() for t in labels], rotation)


@pytest.mark.smoke
@pytest.mark.thread_unsafe(reason="Uses matplotlib")
@pytest.mark.matplotlib
def test_mosaic_empty_cells(close_figures):
    # GH#2286
    import pandas as pd

    mydata = pd.DataFrame(
        {
            "id2": {
                64: "Angelica",
                65: "DXW_UID",
                66: "casuid01",
                67: "casuid01",
                68: "EC93_uid",
                69: "EC93_uid",
                70: "EC93_uid",
                60: "DXW_UID",
                61: "AtmosFox",
                62: "DXW_UID",
                63: "DXW_UID",
            },
            "id1": {
                64: "TGP",
                65: "Retention01",
                66: "default",
                67: "default",
                68: "Musa_EC_9_3",
                69: "Musa_EC_9_3",
                70: "Musa_EC_9_3",
                60: "default",
                61: "default",
                62: "default",
                63: "default",
            },
        }
    )

    ct = pd.crosstab(mydata.id1, mydata.id2)
    _, vals = mosaic(ct.T.unstack())
    _, vals = mosaic(mydata, ["id1", "id2"])


def eq(x, y):
    return assert_(np.allclose(x, y))


def test_recursive_split():
    keys = list(product("mf"))
    data = dict(zip(keys, [1] * len(keys), strict=True))
    res = _hierarchical_split(data, gap=0)
    assert_(list(res.keys()) == keys)
    res[("m",)] = (0.0, 0.0, 0.5, 1.0)
    res[("f",)] = (0.5, 0.0, 0.5, 1.0)
    keys = list(product("mf", "yao"))
    data = dict(zip(keys, [1] * len(keys), strict=True))
    res = _hierarchical_split(data, gap=0)
    assert_(list(res.keys()) == keys)
    res[("m", "y")] = (0.0, 0.0, 0.5, 1 / 3)
    res[("m", "a")] = (0.0, 1 / 3, 0.5, 1 / 3)
    res[("m", "o")] = (0.0, 2 / 3, 0.5, 1 / 3)
    res[("f", "y")] = (0.5, 0.0, 0.5, 1 / 3)
    res[("f", "a")] = (0.5, 1 / 3, 0.5, 1 / 3)
    res[("f", "o")] = (0.5, 2 / 3, 0.5, 1 / 3)


def test_recursive_split_short_gap_sequence():
    # a gap sequence shorter than the number of levels is extended with
    # exponentially decreasing gaps rather than raising
    keys = list(product("mf", "yao"))
    data = dict(zip(keys, [1] * len(keys), strict=True))

    res = _hierarchical_split(data, gap=[0.05])
    assert_(list(res.keys()) == keys)

    # extending continues the decay of the last supplied gap, which makes
    # the one-element sequence equivalent to the equivalent scalar
    assert_(res == _hierarchical_split(data, gap=[0.05, 0.05 / 1.5]))
    assert_(res == _hierarchical_split(data, gap=0.05))

    # a gap sequence longer than the number of levels is still trimmed
    assert_(res == _hierarchical_split(data, gap=[0.05, 0.05 / 1.5, 1.0]))


def test__reduce_dict():
    data = dict(zip(list(product("mf", "oy", "wn")), [1] * 8, strict=True))
    eq(_reduce_dict(data, ("m",)), 4)
    eq(_reduce_dict(data, ("m", "o")), 2)
    eq(_reduce_dict(data, ("m", "o", "w")), 1)
    data = dict(zip(list(product("mf", "oy", "wn")), lrange(8), strict=True))
    eq(_reduce_dict(data, ("m",)), 6)
    eq(_reduce_dict(data, ("m", "o")), 1)
    eq(_reduce_dict(data, ("m", "o", "w")), 0)


def test__key_splitting():
    # subdivide starting with an empty tuple
    base_rect = {tuple(): (0, 0, 1, 1)}
    res = _key_splitting(base_rect, ["a", "b"], [1, 1], tuple(), True, 0)
    assert_(list(res.keys()) == [("a",), ("b",)])
    eq(res[("a",)], (0, 0, 0.5, 1))
    eq(res[("b",)], (0.5, 0, 0.5, 1))
    # subdivide a in two sublevel
    res_bis = _key_splitting(res, ["c", "d"], [1, 1], ("a",), False, 0)
    assert_(list(res_bis.keys()) == [("a", "c"), ("a", "d"), ("b",)])
    eq(res_bis[("a", "c")], (0.0, 0.0, 0.5, 0.5))
    eq(res_bis[("a", "d")], (0.0, 0.5, 0.5, 0.5))
    eq(res_bis[("b",)], (0.5, 0, 0.5, 1))
    # starting with a non empty tuple and uneven distribution
    base_rect = {("total",): (0, 0, 1, 1)}
    res = _key_splitting(base_rect, ["a", "b"], [1, 2], ("total",), True, 0)
    assert_(list(res.keys()) == [("total",) + (e,) for e in ["a", "b"]])
    eq(res[("total", "a")], (0, 0, 1 / 3, 1))
    eq(res[("total", "b")], (1 / 3, 0, 2 / 3, 1))


def test_proportion_normalization():
    # extremes should give the whole set, as well
    # as if 0 is inserted
    eq(_normalize_split(0.0), [0.0, 0.0, 1.0])
    eq(_normalize_split(1.0), [0.0, 1.0, 1.0])
    eq(_normalize_split(2.0), [0.0, 1.0, 1.0])
    # negative values should raise ValueError
    with pytest.raises(ValueError):
        _normalize_split(-1)
    with pytest.raises(ValueError):
        _normalize_split([1.0, -1])
    with pytest.raises(ValueError):
        _normalize_split([1.0, -1, 0.0])
    # if everything is zero it will complain
    with pytest.raises(ValueError):
        _normalize_split([0.0])
    with pytest.raises(ValueError):
        _normalize_split([0.0, 0.0])
    # one-element array should return the whole interval
    eq(_normalize_split([0.5]), [0.0, 1.0])
    eq(_normalize_split([1.0]), [0.0, 1.0])
    eq(_normalize_split([2.0]), [0.0, 1.0])
    # simple division should give two pieces
    for x in [0.3, 0.5, 0.9]:
        eq(_normalize_split(x), [0.0, x, 1.0])
    # multiple division should split as the sum of the components
    for x, y in [(0.25, 0.5), (0.1, 0.8), (10.0, 30.0)]:
        eq(_normalize_split([x, y]), [0.0, x / (x + y), 1.0])
    for x, y, z in [(1.0, 1.0, 1.0), (0.1, 0.5, 0.7), (10.0, 30.0, 40)]:
        eq(
            _normalize_split([x, y, z]),
            [0.0, x / (x + y + z), (x + y) / (x + y + z), 1.0],
        )


def test_false_split():
    # if you ask it to be divided in only one piece, just return the original
    # one
    pure_square = [0.0, 0.0, 1.0, 1.0]
    conf_h = dict(proportion=[1], gap=0.0, horizontal=True)
    conf_v = dict(proportion=[1], gap=0.0, horizontal=False)
    eq(_split_rect(*pure_square, **conf_h), pure_square)
    eq(_split_rect(*pure_square, **conf_v), pure_square)
    conf_h = dict(proportion=[1], gap=0.5, horizontal=True)
    conf_v = dict(proportion=[1], gap=0.5, horizontal=False)
    eq(_split_rect(*pure_square, **conf_h), pure_square)
    eq(_split_rect(*pure_square, **conf_v), pure_square)

    # identity on a void rectangle should not give anything strange
    null_square = [0.0, 0.0, 0.0, 0.0]
    conf = dict(proportion=[1], gap=0.0, horizontal=True)
    eq(_split_rect(*null_square, **conf), null_square)
    conf = dict(proportion=[1], gap=1.0, horizontal=True)
    eq(_split_rect(*null_square, **conf), null_square)

    # splitting a negative rectangle should raise error
    neg_square = [0.0, 0.0, -1.0, 0.0]
    conf = dict(proportion=[1], gap=0.0, horizontal=True)
    with pytest.raises(ValueError):
        _split_rect(*neg_square, **conf)
    conf = dict(proportion=[1, 1], gap=0.0, horizontal=True)
    with pytest.raises(ValueError):
        _split_rect(*neg_square, **conf)
    conf = dict(proportion=[1], gap=0.5, horizontal=True)
    with pytest.raises(ValueError):
        _split_rect(*neg_square, **conf)
    conf = dict(proportion=[1, 1], gap=0.5, horizontal=True)
    with pytest.raises(ValueError):
        _split_rect(*neg_square, **conf)


def test_rect_pure_split():
    pure_square = [0.0, 0.0, 1.0, 1.0]
    # division in two equal pieces from the perfect square
    h_2split = [(0.0, 0.0, 0.5, 1.0), (0.5, 0.0, 0.5, 1.0)]
    conf_h = dict(proportion=[1, 1], gap=0.0, horizontal=True)
    eq(_split_rect(*pure_square, **conf_h), h_2split)

    v_2split = [(0.0, 0.0, 1.0, 0.5), (0.0, 0.5, 1.0, 0.5)]
    conf_v = dict(proportion=[1, 1], gap=0.0, horizontal=False)
    eq(_split_rect(*pure_square, **conf_v), v_2split)

    # division in two non-equal pieces from the perfect square
    h_2split = [(0.0, 0.0, 1 / 3, 1.0), (1 / 3, 0.0, 2 / 3, 1.0)]
    conf_h = dict(proportion=[1, 2], gap=0.0, horizontal=True)
    eq(_split_rect(*pure_square, **conf_h), h_2split)

    v_2split = [(0.0, 0.0, 1.0, 1 / 3), (0.0, 1 / 3, 1.0, 2 / 3)]
    conf_v = dict(proportion=[1, 2], gap=0.0, horizontal=False)
    eq(_split_rect(*pure_square, **conf_v), v_2split)

    # division in three equal pieces from the perfect square
    h_2split = [
        (0.0, 0.0, 1 / 3, 1.0),
        (1 / 3, 0.0, 1 / 3, 1.0),
        (2 / 3, 0.0, 1 / 3, 1.0),
    ]
    conf_h = dict(proportion=[1, 1, 1], gap=0.0, horizontal=True)
    eq(_split_rect(*pure_square, **conf_h), h_2split)

    v_2split = [
        (0.0, 0.0, 1.0, 1 / 3),
        (0.0, 1 / 3, 1.0, 1 / 3),
        (0.0, 2 / 3, 1.0, 1 / 3),
    ]
    conf_v = dict(proportion=[1, 1, 1], gap=0.0, horizontal=False)
    eq(_split_rect(*pure_square, **conf_v), v_2split)

    # division in three non-equal pieces from the perfect square
    h_2split = [
        (0.0, 0.0, 1 / 4, 1.0),
        (1 / 4, 0.0, 1 / 2, 1.0),
        (3 / 4, 0.0, 1 / 4, 1.0),
    ]
    conf_h = dict(proportion=[1, 2, 1], gap=0.0, horizontal=True)
    eq(_split_rect(*pure_square, **conf_h), h_2split)

    v_2split = [
        (0.0, 0.0, 1.0, 1 / 4),
        (0.0, 1 / 4, 1.0, 1 / 2),
        (0.0, 3 / 4, 1.0, 1 / 4),
    ]
    conf_v = dict(proportion=[1, 2, 1], gap=0.0, horizontal=False)
    eq(_split_rect(*pure_square, **conf_v), v_2split)

    # splitting on a void rectangle should give multiple void
    null_square = [0.0, 0.0, 0.0, 0.0]
    conf = dict(proportion=[1, 1], gap=0.0, horizontal=True)
    eq(_split_rect(*null_square, **conf), [null_square, null_square])
    conf = dict(proportion=[1, 2], gap=1.0, horizontal=True)
    eq(_split_rect(*null_square, **conf), [null_square, null_square])


def test_rect_deformed_split():
    non_pure_square = [1.0, -1.0, 1.0, 0.5]
    # division in two equal pieces from the perfect square
    h_2split = [(1.0, -1.0, 0.5, 0.5), (1.5, -1.0, 0.5, 0.5)]
    conf_h = dict(proportion=[1, 1], gap=0.0, horizontal=True)
    eq(_split_rect(*non_pure_square, **conf_h), h_2split)

    v_2split = [(1.0, -1.0, 1.0, 0.25), (1.0, -0.75, 1.0, 0.25)]
    conf_v = dict(proportion=[1, 1], gap=0.0, horizontal=False)
    eq(_split_rect(*non_pure_square, **conf_v), v_2split)

    # division in two non-equal pieces from the perfect square
    h_2split = [(1.0, -1.0, 1 / 3, 0.5), (1 + 1 / 3, -1.0, 2 / 3, 0.5)]
    conf_h = dict(proportion=[1, 2], gap=0.0, horizontal=True)
    eq(_split_rect(*non_pure_square, **conf_h), h_2split)

    v_2split = [(1.0, -1.0, 1.0, 1 / 6), (1.0, 1 / 6 - 1, 1.0, 2 / 6)]
    conf_v = dict(proportion=[1, 2], gap=0.0, horizontal=False)
    eq(_split_rect(*non_pure_square, **conf_v), v_2split)


def test_gap_split():
    pure_square = [0.0, 0.0, 1.0, 1.0]

    # null split
    conf_h = dict(proportion=[1], gap=1.0, horizontal=True)
    eq(_split_rect(*pure_square, **conf_h), pure_square)

    # equal split
    h_2split = [(0.0, 0.0, 0.25, 1.0), (0.75, 0.0, 0.25, 1.0)]
    conf_h = dict(proportion=[1, 1], gap=1.0, horizontal=True)
    eq(_split_rect(*pure_square, **conf_h), h_2split)

    # disequal split
    h_2split = [(0.0, 0.0, 1 / 6, 1.0), (0.5 + 1 / 6, 0.0, 1 / 3, 1.0)]
    conf_h = dict(proportion=[1, 2], gap=1.0, horizontal=True)
    eq(_split_rect(*pure_square, **conf_h), h_2split)


@pytest.mark.thread_unsafe(reason="Uses matplotlib")
@pytest.mark.matplotlib
def test_default_arg_index(close_figures):
    # 2116
    df = pd.DataFrame(
        {
            "size": ["small", "large", "large", "small", "large", "small"],
            "length": ["long", "short", "short", "long", "long", "short"],
        }
    )
    with pytest.raises(ValueError):
        mosaic(data=df, title="foobar")


def _independence_deviations(counts):
    # Deviation of each count from the count expected under independence of
    # the categories, in standard deviations of a binomial variable with the
    # probability of the cell under independence.
    total = counts.sum()
    prob = np.ones(counts.shape)
    for axis in range(counts.ndim):
        other = tuple(a for a in range(counts.ndim) if a != axis)
        shape = [1] * counts.ndim
        shape[axis] = -1
        prob = prob * (counts.sum(axis=other) / total).reshape(shape)
    return (counts - total * prob) / np.sqrt(total * prob * (1 - prob))


@pytest.mark.thread_unsafe(reason="Uses matplotlib")
@pytest.mark.matplotlib
@pytest.mark.parametrize(
    "counts, hatches",
    [
        # deviations of 3.4, -2.6, -2.9 and 2.4: all beyond two standard
        # deviations
        (np.array([[20.0, 10.0], [5.0, 40.0]]), ["x", "o", "o", "x"]),
        # deviations of +-1.5 (no hatch) and a cell at its expected count
        (np.array([[14.0, 26.0, 20.0], [26.0, 14.0, 20.0]]), [""] * 6),
        # independent categories
        (np.array([[10.0, 20.0], [20.0, 40.0]]), [""] * 4),
        # deviations of 5.3, -2.0, -2.3, -0.7, -2.5, -0.8, -0.2 and 3.3
        (
            np.array([[[30.0, 5.0], [7.0, 12.0]], [[4.0, 9.0], [15.0, 26.0]]]),
            ["x", "o", "o", "", "o", "", "", "x"],
        ),
        # a single category always has its expected count
        (np.array([10.0, 15.0, 16.0]), [""] * 3),
    ],
    ids=["strong", "mild", "independent", "three_levels", "one_level"],
)
def test_mosaic_statistic(close_figures, counts, hatches):
    fig, rects = mosaic(counts, statistic=True)
    ax = fig.axes[0]
    dev = _independence_deviations(counts)
    assert len(ax.patches) == counts.size
    for patch, key, hatch in zip(ax.patches, rects, hatches, strict=True):
        d = dev[tuple(int(i) for i in key)]
        # the color goes from green (no deviation) to red (above the
        # expectation) or to blue (below it)
        red = d / (1 + d) if d > 0 else 0.0
        blue = -d / (1 - d) if d < 0 else 0.0
        green = (1 - red - blue) / 2
        assert_allclose(patch.get_facecolor(), (red, green, blue, 1.0), atol=1e-12)
        # green is half of what the red or the blue leave
        assert_allclose(green, 0.5 / (1 + abs(d)))
        # the hatch marks deviations beyond two standard deviations
        assert (patch.get_hatch() or "") == hatch
        assert hatch == ("x" if d > 2 else "o" if d < -2 else "")


@pytest.mark.thread_unsafe(reason="Uses matplotlib")
@pytest.mark.matplotlib
def test_mosaic_statistic_properties_override(close_figures):
    # the properties of a tile override the statistical coloring of that
    # tile only
    counts = np.array([[20.0, 10.0], [5.0, 40.0]])
    props = {("0", "1"): {"color": "k"}}
    fig, rects = mosaic(counts, statistic=True, properties=props)
    plain_fig, _ = mosaic(counts, statistic=True)
    for patch, plain, key in zip(
        fig.axes[0].patches, plain_fig.axes[0].patches, rects, strict=True
    ):
        if key == ("0", "1"):
            assert_allclose(patch.get_facecolor(), (0.0, 0.0, 0.0, 1.0))
            assert not patch.get_hatch()
        else:
            assert_allclose(patch.get_facecolor(), plain.get_facecolor())
            assert patch.get_hatch() == plain.get_hatch()


@pytest.mark.thread_unsafe(reason="Uses matplotlib")
@pytest.mark.matplotlib
def test_mosaic_too_many_levels(close_figures):
    # the labels of the axes support up to four levels of categories; the
    # statistical coloring (or properties for every tile) is needed to get
    # that far, since there are no default properties for a fifth level
    data = np.arange(1.0, 33.0).reshape((2,) * 5)
    with pytest.raises(ValueError, match="maximum of 4 level"):
        mosaic(data, statistic=True)
    # without labels there is no limit
    fig, rects = mosaic(data, statistic=True, axes_label=False)
    assert len(rects) == 32
    assert len(fig.axes[0].patches) == 32


@pytest.mark.thread_unsafe(reason="Uses matplotlib")
@pytest.mark.matplotlib
def test_missing_category(close_figures):
    # GH5639
    animal = ["dog", "dog", "dog", "cat", "dog", "cat", "cat", "dog", "dog", "cat"]
    size = [
        "medium",
        "large",
        "medium",
        "medium",
        "medium",
        "medium",
        "large",
        "large",
        "large",
        "small",
    ]
    testdata = pd.DataFrame({"animal": animal, "size": size})
    testdata["size"] = pd.Categorical(
        testdata["size"], categories=["small", "medium", "large"]
    )
    testdata = testdata.sort_values("size")
    fig, _ = mosaic(testdata, ["animal", "size"])
    bio = BytesIO()
    fig.savefig(bio, format="png")


@pytest.mark.thread_unsafe(reason="Uses matplotlib")
@pytest.mark.matplotlib
@pytest.mark.parametrize("horizontal", [True, False])
@pytest.mark.parametrize("statistic", [False, True])
def test_mosaic_unused_first_category(close_figures, statistic, horizontal):
    # A categorical column that keeps a category without observations, as
    # left over by filtering, in the first column of the table: the tile of
    # the category has no size and sits at the end of the plot.
    animal = pd.Categorical(
        ["dog", "dog", "dog", "dog", "cat", "cat"],
        categories=["dog", "cat", "fish"],
    )
    size = ["large", "large", "large", "small", "large", "large"]
    data = pd.DataFrame({"animal": animal, "size": size})
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        fig, rects = mosaic(
            data,
            ["animal", "size"],
            gap=0.0,
            statistic=statistic,
            horizontal=horizontal,
        )
    ax = fig.axes[0]
    fig.canvas.draw()

    # dog: 4 of 6 observations, 3 of them large; cat: 2 of 6, all large
    assert list(rects) == [
        ("dog", "large"),
        ("dog", "small"),
        ("cat", "large"),
        ("cat", "small"),
        ("fish", "large"),
        ("fish", "small"),
    ]
    # the first column is split along x, or along y if it starts vertically
    def tile(x, y, w, h):
        return (x, y, w, h) if horizontal else (y, x, h, w)

    expected = {
        ("dog", "large"): tile(0, 0, 4 / 6, 3 / 4),
        ("dog", "small"): tile(0, 3 / 4, 4 / 6, 1 / 4),
        ("cat", "large"): tile(4 / 6, 0, 2 / 6, 1),
        ("cat", "small"): tile(4 / 6, 1, 2 / 6, 0),
    }
    for key, value in expected.items():
        np.testing.assert_allclose(rects[key], value, atol=1e-15)
    for size_label in ("large", "small"):
        # no area, at the end of the first split
        x, y, w, h = rects[("fish", size_label)]
        extent = (x, w) if horizontal else (y, h)
        np.testing.assert_allclose(extent, [1.0, 0.0])
    # the tick of the empty category is at its tile, inside the plot
    axis = ax.xaxis if horizontal else ax.yaxis
    np.testing.assert_allclose(axis.get_ticklocs(), [2 / 6, 5 / 6, 1.0])
    assert [t.get_text() for t in axis.get_ticklabels()] == ["dog", "cat", "fish"]
    limits = ax.get_xlim() if horizontal else ax.get_ylim()
    assert limits[1] < 1.1
    if statistic:
        # an empty category deviates by nothing from its expected count
        fish = ax.patches[-1].get_facecolor()
        np.testing.assert_allclose(fish, (0.0, 0.5, 0.0, 1.0))


@pytest.mark.thread_unsafe(reason="Uses matplotlib")
@pytest.mark.matplotlib
@pytest.mark.parametrize("statistic", [False, True])
def test_mosaic_empty_combination_of_categories(close_figures, statistic):
    # In a table with three levels, a combination of the first two levels
    # without observations (an empty cell of the two-way table) also has
    # tiles without size.
    counts = {
        ("a", "x", "u"): 0,
        ("a", "x", "v"): 0,
        ("a", "y", "u"): 2,
        ("a", "y", "v"): 1,
        ("b", "x", "u"): 3,
        ("b", "x", "v"): 1,
        ("b", "y", "u"): 2,
        ("b", "y", "v"): 2,
    }
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        fig, rects = mosaic(counts, gap=0.0, statistic=statistic)
    ax = fig.axes[0]
    fig.canvas.draw()
    # 11 observations; a has 3, split into x (none) and y (all), then by
    # the second split along x; b has 8 and is split by y into halves
    expected = {
        ("a", "y", "u"): (0, 0, 2 / 11, 1),
        ("a", "y", "v"): (2 / 11, 0, 1 / 11, 1),
        ("b", "x", "u"): (3 / 11, 0, 6 / 11, 1 / 2),
        ("b", "x", "v"): (9 / 11, 0, 2 / 11, 1 / 2),
        ("b", "y", "u"): (3 / 11, 1 / 2, 4 / 11, 1 / 2),
        ("b", "y", "v"): (7 / 11, 1 / 2, 4 / 11, 1 / 2),
    }
    assert list(rects) == list(counts)
    for key, value in expected.items():
        np.testing.assert_allclose(rects[key], value, atol=1e-15)
    for key in [("a", "x", "u"), ("a", "x", "v")]:
        # no area, on the lower edge and inside the column of a
        x, y, w, h = rects[key]
        np.testing.assert_allclose([y, h], [0.0, 0.0], atol=1e-15)
        assert 0 <= x <= 3 / 11 + 1e-15
        assert w <= 3 / 11 + 1e-15
    # the ticks of the empty combination are at its tiles, inside the plot
    ax_top = fig.axes[2]
    np.testing.assert_allclose(ax.get_xticks(), [3 / 22, 7 / 11])
    np.testing.assert_allclose(ax.get_yticks(), [0.0, 1 / 2])
    np.testing.assert_allclose(ax_top.get_xticks(), [1 / 11, 5 / 22])
    assert [t.get_text() for t in ax.get_yticklabels()] == ["x", "y"]


@pytest.mark.thread_unsafe(reason="Uses matplotlib")
@pytest.mark.matplotlib
def test_mosaic_statistic_empty_category_warning(close_figures):
    # the category "x" of the second level has no observations: its
    # expected count is zero, as is its deviation, and nothing is computed
    # as 0 / 0
    counts = {("a", "x"): 0, ("a", "y"): 4, ("b", "x"): 0, ("b", "y"): 7}
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        fig, rects = mosaic(counts, statistic=True)
    patches = dict(zip(rects, fig.axes[0].patches, strict=True))
    for key in [("a", "x"), ("b", "x")]:
        np.testing.assert_allclose(
            patches[key].get_facecolor(), (0.0, 0.5, 0.0, 1.0)
        )
        assert not patches[key].get_hatch()
    # "y" holds all the observations of its row, as expected
    for key in [("a", "y"), ("b", "y")]:
        np.testing.assert_allclose(
            patches[key].get_facecolor(), (0.0, 0.5, 0.0, 1.0)
        )
