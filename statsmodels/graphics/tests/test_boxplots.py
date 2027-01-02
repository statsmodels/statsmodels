import warnings

import numpy as np
from numpy.testing import assert_allclose
import pandas as pd
import pytest

from statsmodels.datasets import anes96
from statsmodels.graphics.boxplots import adjusted_boxplot, beanplot, violinplot

try:
    from matplotlib.axes import Axes
    from matplotlib.collections import LineCollection, PolyCollection
    from matplotlib.colors import to_rgba
    import matplotlib.pyplot as plt
except ImportError:
    pass

# Options of beanplot that set the colours, markers and line widths; the
# defaults are the ones documented in the docstring.
BEAN_STYLE_DEFAULT = {
    "bean_color": "k",
    "bean_mean_color": "b",
    "bean_median_color": "r",
    "bean_median_marker": "+",
    "bean_lw": 0.5,
    "bean_mean_lw": 2.0,
}
BEAN_STYLE_CUSTOM = {
    "bean_color": "tab:green",
    "bean_mean_color": "tab:red",
    "bean_median_color": "tab:purple",
    "bean_median_marker": "x",
    "bean_lw": 0.75,
    "bean_mean_lw": 3.0,
}


def _kde_pdf(data, grid, factor=None):
    # Gaussian kernel density estimate with bandwidth h = factor * std(data),
    # std with ddof=1. Scott's rule for one variable is factor = n ** (-1/5).
    n = data.size
    if factor is None:
        factor = n ** (-0.2)
    h = factor * data.std(ddof=1)
    z = (grid[:, None] - data[None, :]) / h
    return np.exp(-0.5 * z**2).sum(axis=1) / (n * h * np.sqrt(2 * np.pi))


def _violin_envelope(data, plot_opts, width):
    # The 100 ordinates of a violin and its half width at each of them,
    # from the documented plot_opts.
    if plot_opts.get("cutoff", False):
        pad = 0.0
    elif plot_opts.get("cutoff_type", "std") == "std":
        pad = plot_opts.get("cutoff_val", 1.5) * data.std()
    else:
        pad = plot_opts.get("cutoff_val", 1.5)
    grid = np.linspace(data.min() - pad, data.max() + pad, 100)
    dens = _kde_pdf(data, grid, plot_opts.get("bw_factor"))
    return grid, width * dens / dens.max()


def _line_collections(ax, color):
    rgba = to_rgba(color)
    return [
        lc
        for lc in ax.collections
        if isinstance(lc, LineCollection) and np.allclose(lc.get_colors()[0], rgba)
    ]


@pytest.fixture(scope="module")
def groups():
    rng = np.random.default_rng(20261206)
    return [
        rng.normal(size=40),
        rng.normal(1.5, 2.0, size=55),
        rng.exponential(size=30),
    ]


@pytest.fixture(scope="module")
def age_and_labels():
    # Test violinplot and beanplot with the same dataset.
    data = anes96.load_pandas()
    party_ID = np.arange(7)
    labels = [
        "Strong Democrat",
        "Weak Democrat",
        "Independent-Democrat",
        "Independent-Independent",
        "Independent-Republican",
        "Weak Republican",
        "Strong Republican",
    ]
    age = [data.exog["age"][data.endog == id] for id in party_ID]
    age = np.array(age, dtype="object")
    return age, labels


# TODO: Remove once SciPy 1.5.0 is the minimum


@pytest.mark.thread_unsafe(reason="Uses matplotlib")
@pytest.mark.matplotlib
def test_violinplot(age_and_labels, close_figures):
    age, labels = age_and_labels

    fig, ax = plt.subplots(1, 1)
    violinplot(
        age,
        ax=ax,
        labels=labels,
        plot_opts={
            "cutoff_val": 5,
            "cutoff_type": "abs",
            "label_fontsize": "small",
            "label_rotation": 30,
        },
    )


@pytest.mark.thread_unsafe(reason="Uses matplotlib")
@pytest.mark.matplotlib
def test_violinplot_bw_factor(age_and_labels, close_figures):
    age, labels = age_and_labels

    fig, ax = plt.subplots(1, 1)
    violinplot(
        age,
        ax=ax,
        labels=labels,
        plot_opts={
            "cutoff_val": 5,
            "cutoff_type": "abs",
            "label_fontsize": "small",
            "label_rotation": 30,
            "bw_factor": 0.2,
        },
    )


# (positions, plot_opts, half width of the widest violin). The width is
# min(0.15 * max(range of positions, 1), violin_width / 2) with violin_width
# 0.8 by default: three equidistant violins span 2, so 0.3 < 0.4.
VIOLIN_CASES = [
    pytest.param(None, {}, 0.3, id="default"),
    pytest.param(None, {"cutoff": True}, 0.3, id="cutoff"),
    pytest.param(None, {"cutoff_val": 5, "cutoff_type": "abs"}, 0.3, id="abs5"),
    pytest.param(None, {"cutoff_val": 2.0}, 0.3, id="std2"),
    pytest.param(
        None,
        {"cutoff": True, "cutoff_val": 5, "cutoff_type": "abs"},
        0.3,
        id="cutoff-ignores-val",
    ),
    pytest.param(None, {"bw_factor": 0.3}, 0.3, id="bw_factor"),
    pytest.param([0.0, 0.5, 1.0], {}, 0.15, id="close-positions"),
    pytest.param([2, 6, 10], {}, 0.4, id="far-positions"),
    pytest.param([2, 6, 10], {"violin_width": 0.2}, 0.1, id="violin_width"),
]


@pytest.mark.thread_unsafe(reason="Uses matplotlib")
@pytest.mark.matplotlib
@pytest.mark.parametrize("side", ["both", "left", "right"])
@pytest.mark.parametrize("positions, plot_opts, width", VIOLIN_CASES)
def test_violinplot_outline(groups, side, positions, plot_opts, width, close_figures):
    fig, ax = plt.subplots()
    out = violinplot(
        groups,
        ax=ax,
        positions=positions,
        side=side,
        show_boxplot=False,
        plot_opts=plot_opts,
    )
    assert out is fig
    centers = np.arange(1, len(groups) + 1) if positions is None else positions

    polys = [c for c in ax.collections if isinstance(c, PolyCollection)]
    assert len(polys) == len(groups)
    for poly, data, pos in zip(polys, groups, centers, strict=True):
        grid, half = _violin_envelope(data, plot_opts, width)
        verts = poly.get_paths()[0].vertices
        # Each vertex is on the left or the right outline at one of the 100
        # ordinates, and every ordinate is used.
        idx = np.abs(verts[:, 1][:, None] - grid[None, :]).argmin(axis=1)
        assert_allclose(verts[:, 1], grid[idx], rtol=1e-12)
        assert set(idx) == set(range(100))
        left = np.full(idx.size, float(pos)) if side == "right" else pos - half[idx]
        right = np.full(idx.size, float(pos)) if side == "left" else pos + half[idx]
        dist = np.minimum(np.abs(verts[:, 0] - left), np.abs(verts[:, 0] - right))
        # Distance to the nearest outline; positions are O(1), so the
        # rounding error is far below atol.
        assert_allclose(dist, 0, atol=1e-12)
        # The densest ordinate reaches the full width.
        assert_allclose(
            verts[:, 0].max(), pos + (0.0 if side == "left" else width), rtol=1e-12
        )
        assert_allclose(
            verts[:, 0].min(), pos - (0.0 if side == "right" else width), rtol=1e-12
        )


@pytest.mark.thread_unsafe(reason="Uses matplotlib")
@pytest.mark.matplotlib
@pytest.mark.parametrize("dtype", ["uint8", "int8", "float16", "object"])
@pytest.mark.parametrize("plot", [violinplot, beanplot], ids=["violin", "bean"])
def test_violin_bean_data_dtypes(plot, dtype, close_figures):
    # cutoff_type="abs" subtracts cutoff_val from the minimum of the data,
    # which wrapped around for small unsigned data. Half precision data were
    # used in half precision, and object arrays raised.
    rng = np.random.default_rng(1218)
    data = [np.r_[1, rng.integers(1, 90, 49)] for _ in range(3)]
    plot_opts = {"cutoff_val": 5, "cutoff_type": "abs"}

    def outlines(groups):
        fig, ax = plt.subplots()
        plot(groups, ax=ax, plot_opts=plot_opts)
        polys = [c for c in ax.collections if isinstance(c, PolyCollection)]
        verts = [poly.get_paths()[0].vertices for poly in polys]
        plt.close(fig)
        return verts

    expected = outlines([values.astype(float) for values in data])
    actual = outlines([values.astype(dtype) for values in data])
    assert len(actual) == len(expected) == 3
    for act, exp in zip(actual, expected, strict=True):
        assert_allclose(act, exp, rtol=1e-12)


@pytest.mark.thread_unsafe(reason="Uses matplotlib")
@pytest.mark.matplotlib
def test_violinplot_style(groups, close_figures):
    fig, ax = plt.subplots()
    violinplot(
        groups,
        ax=ax,
        show_boxplot=False,
        plot_opts={
            "violin_fc": "tab:orange",
            "violin_ec": "tab:blue",
            "violin_lw": 2.5,
            "violin_alpha": 0.25,
        },
    )
    polys = [c for c in ax.collections if isinstance(c, PolyCollection)]
    assert len(polys) == len(groups)
    for poly in polys:
        assert_allclose(poly.get_facecolor()[0], to_rgba("tab:orange", 0.25))
        assert_allclose(poly.get_edgecolor()[0], to_rgba("tab:blue", 0.25))
        assert_allclose(poly.get_linewidth(), 2.5)

    fig, ax = plt.subplots()
    violinplot(groups, ax=ax, show_boxplot=False)
    for poly in ax.collections:
        # Documented defaults: edge colour black, line width 1, alpha 0.5.
        assert_allclose(poly.get_edgecolor()[0], to_rgba("k", 0.5))
        assert_allclose(poly.get_linewidth(), 1.0)
        assert_allclose(poly.get_facecolor()[0][3], 0.5)


@pytest.mark.thread_unsafe(reason="Uses matplotlib")
@pytest.mark.matplotlib
@pytest.mark.parametrize("show_boxplot", [True, False])
def test_violinplot_boxplot_overlay(groups, show_boxplot, close_figures):
    positions = [1, 3, 4]
    fig, ax = plt.subplots()
    violinplot(groups, ax=ax, positions=positions, show_boxplot=show_boxplot)

    def has_median_line(pos, median):
        # A notched box plot draws the median as a horizontal segment
        # centred on the position of the box.
        for line in ax.lines:
            x, y = line.get_xdata(), line.get_ydata()
            if (
                len(y) == 2
                and np.allclose(y, median, rtol=1e-12, atol=0)
                and np.isclose(np.mean(x), pos, rtol=1e-12)
            ):
                return True
        return False

    found = [
        has_median_line(pos, np.median(data))
        for pos, data in zip(positions, groups, strict=True)
    ]
    assert found == [show_boxplot] * len(groups)
    if not show_boxplot:
        assert len(ax.lines) == 0


@pytest.mark.thread_unsafe(reason="Uses matplotlib")
@pytest.mark.matplotlib
def test_violinplot_boxplot_without_orientation(groups, monkeypatch, close_figures):
    # Matplotlib before 3.10 has `vert` and no `orientation` in `boxplot`;
    # emulate its signature.
    calls = []
    original = Axes.boxplot

    def boxplot(self, x, notch=None, positions=None, vert=None):
        calls.append(vert)
        try:
            return original(
                self, x, notch=notch, positions=positions, orientation="vertical"
            )
        except TypeError:
            # Matplotlib before 3.10 is the real thing
            return original(self, x, notch=notch, positions=positions, vert=True)

    monkeypatch.setattr(Axes, "boxplot", boxplot)
    fig, ax = plt.subplots()
    violinplot(groups, ax=ax, positions=[1, 3, 4])
    assert calls == [1]
    # The boxes are drawn: the median of each group is a segment on its box
    for pos, data in zip([1, 3, 4], groups, strict=True):
        assert any(
            len(ln.get_ydata()) == 2
            and np.allclose(ln.get_ydata(), np.median(data), rtol=1e-12, atol=0)
            and np.isclose(np.mean(ln.get_xdata()), pos, rtol=1e-12)
            for ln in ax.lines
        )


@pytest.mark.thread_unsafe(reason="Uses matplotlib")
@pytest.mark.matplotlib
@pytest.mark.parametrize("func", [violinplot, beanplot])
@pytest.mark.parametrize("positions", [None, [0.0, 2.0, 5.0]])
def test_labels_and_ticks(groups, func, positions, close_figures):
    labels = ("first", "second", "third")
    fig, ax = plt.subplots()
    func(
        groups,
        ax=ax,
        labels=labels,
        positions=positions,
        plot_opts={"label_fontsize": 7, "label_rotation": 30},
    )
    fig.canvas.draw()
    expected = [1, 2, 3] if positions is None else positions
    assert_allclose(ax.get_xticks(), expected)
    assert [t.get_text() for t in ax.get_xticklabels()] == list(labels)
    for tick_label in ax.get_xticklabels():
        assert_allclose(tick_label.get_fontsize(), 7)
        assert_allclose(tick_label.get_rotation(), 30)
    assert_allclose(ax.get_xlim(), (min(expected) - 0.5, max(expected) + 0.5))


@pytest.mark.thread_unsafe(reason="Uses matplotlib")
@pytest.mark.matplotlib
@pytest.mark.parametrize("func", [violinplot, beanplot])
def test_ticks_without_labels(groups, func, close_figures):
    fig, ax = plt.subplots()
    func(groups, ax=ax, positions=[4, 5, 9])
    assert_allclose(ax.get_xticks(), [4, 5, 9])
    assert_allclose(ax.get_xlim(), (3.5, 9.5))
    fig.canvas.draw()
    # Without `labels` the ticks keep Matplotlib's numeric labels
    assert [t.get_text() for t in ax.get_xticklabels()] == ["4", "5", "9"]


@pytest.mark.thread_unsafe(reason="Uses matplotlib")
@pytest.mark.matplotlib
@pytest.mark.parametrize("func", [violinplot, beanplot])
def test_labels_wrong_length_raises(groups, func, close_figures):
    with pytest.raises(ValueError, match="Length of `labels`"):
        func(groups, labels=["a", "b"])


@pytest.mark.thread_unsafe(reason="Uses matplotlib")
@pytest.mark.matplotlib
def test_violinplot_empty_data_raises(close_figures):
    with pytest.raises(ValueError, match="No Data"):
        violinplot([[], np.array([])])


@pytest.mark.thread_unsafe(reason="Uses matplotlib")
@pytest.mark.matplotlib
def test_beanplot(age_and_labels, close_figures):
    age, labels = age_and_labels

    fig, ax = plt.subplots(1, 1)
    beanplot(
        age,
        ax=ax,
        labels=labels,
        plot_opts={
            "cutoff_val": 5,
            "cutoff_type": "abs",
            "label_fontsize": "small",
            "label_rotation": 30,
        },
    )


@pytest.mark.thread_unsafe(reason="Uses matplotlib")
@pytest.mark.matplotlib
def test_beanplot_jitter(age_and_labels, close_figures):
    rs = np.random.RandomState(2383013)
    age, labels = age_and_labels

    fig, ax = plt.subplots(1, 1)
    beanplot(
        age,
        ax=ax,
        labels=labels,
        jitter=True,
        plot_opts={
            "cutoff_val": 5,
            "cutoff_type": "abs",
            "label_fontsize": "small",
            "label_rotation": 30,
        },
        rng=rs,
    )


@pytest.mark.thread_unsafe(reason="Uses matplotlib")
@pytest.mark.matplotlib
def test_beanplot_side_right(age_and_labels, close_figures):
    rs = np.random.RandomState(2383015)
    age, labels = age_and_labels

    fig, ax = plt.subplots(1, 1)
    beanplot(
        age,
        ax=ax,
        labels=labels,
        jitter=True,
        side="right",
        plot_opts={
            "cutoff_val": 5,
            "cutoff_type": "abs",
            "label_fontsize": "small",
            "label_rotation": 30,
        },
        rng=rs,
    )


@pytest.mark.thread_unsafe(reason="Uses matplotlib")
@pytest.mark.matplotlib
def test_beanplot_side_left(age_and_labels, close_figures):
    rs = np.random.RandomState(2383013)
    age, labels = age_and_labels

    fig, ax = plt.subplots(1, 1)
    beanplot(
        age,
        ax=ax,
        labels=labels,
        jitter=True,
        side="left",
        plot_opts={
            "cutoff_val": 5,
            "cutoff_type": "abs",
            "label_fontsize": "small",
            "label_rotation": 30,
        },
        rng=rs,
    )


# (positions, plot_opts, half length of the data lines, half length of the
# mean line). The length is min(0.15 * max(range of positions, 1), size / 2)
# with size 0.5 by default.
BEAN_CASES = [
    pytest.param(None, {}, 0.25, 0.25, id="default"),
    pytest.param([0.0, 0.5, 1.0], {}, 0.15, 0.15, id="close-positions"),
    pytest.param(
        [2, 6, 10], {"bean_size": 0.2, "bean_mean_size": 0.6}, 0.1, 0.3, id="sizes"
    ),
]


@pytest.mark.thread_unsafe(reason="Uses matplotlib")
@pytest.mark.matplotlib
@pytest.mark.parametrize("custom_style", [False, True], ids=["default", "custom"])
@pytest.mark.parametrize("positions, plot_opts, bean_width, mean_width", BEAN_CASES)
def test_beanplot_lines(
    groups, positions, plot_opts, bean_width, mean_width, custom_style, close_figures
):
    style = BEAN_STYLE_CUSTOM if custom_style else BEAN_STYLE_DEFAULT
    opts = dict(plot_opts, **(style if custom_style else {}))
    fig, ax = plt.subplots()
    out = beanplot(groups, ax=ax, positions=positions, plot_opts=opts)
    assert out is fig
    centers = np.arange(1, len(groups) + 1) if positions is None else positions

    beans = _line_collections(ax, style["bean_color"])
    means = _line_collections(ax, style["bean_mean_color"])
    medians = [
        line
        for line in ax.lines
        if line.get_marker() == style["bean_median_marker"]
        and to_rgba(line.get_color()) == to_rgba(style["bean_median_color"])
    ]
    assert len(beans) == len(means) == len(medians) == len(groups)
    for bean, mean, median, data, pos in zip(
        beans, means, medians, groups, centers, strict=True
    ):
        # One horizontal segment at every observation
        segs = np.array(bean.get_segments())
        order = np.argsort(segs[:, 0, 1])
        assert_allclose(segs[order, 0, 1], np.sort(data), rtol=1e-12)
        assert_allclose(segs[:, 1, 1], segs[:, 0, 1], rtol=1e-12)
        assert_allclose(segs[:, 0, 0], pos - bean_width, rtol=1e-12, atol=1e-15)
        assert_allclose(segs[:, 1, 0], pos + bean_width, rtol=1e-12, atol=1e-15)
        assert_allclose(bean.get_linewidth(), style["bean_lw"])
        # One segment at the mean
        segs = np.array(mean.get_segments())
        assert segs.shape == (1, 2, 2)
        assert_allclose(segs[0, :, 1], np.mean(data), rtol=1e-12)
        assert_allclose(segs[0, :, 0], [pos - mean_width, pos + mean_width], atol=1e-15)
        assert_allclose(mean.get_linewidth(), style["bean_mean_lw"])
        # One marker at the median
        assert_allclose(median.get_xydata(), [[pos, np.median(data)]], rtol=1e-12)


@pytest.mark.thread_unsafe(reason="Uses matplotlib")
@pytest.mark.matplotlib
def test_beanplot_violin_width(groups, close_figures):
    # The violins of a bean plot are as wide as those of a violin plot:
    # half of `violin_width` when the positions leave room for it.
    positions = [2, 6, 10]
    fig, ax = plt.subplots()
    beanplot(groups, ax=ax, positions=positions, plot_opts={"violin_width": 0.2})
    polys = [c for c in ax.collections if isinstance(c, PolyCollection)]
    assert len(polys) == len(groups)
    for poly, pos in zip(polys, positions, strict=True):
        x = poly.get_paths()[0].vertices[:, 0]
        assert_allclose([x.min(), x.max()], [pos - 0.1, pos + 0.1], rtol=1e-12)


@pytest.mark.thread_unsafe(reason="Uses matplotlib")
@pytest.mark.matplotlib
@pytest.mark.parametrize(
    "show_mean, show_median", [(False, True), (True, False), (False, False)]
)
def test_beanplot_hide_mean_median(groups, show_mean, show_median, close_figures):
    fig, ax = plt.subplots()
    beanplot(
        groups,
        ax=ax,
        plot_opts={
            "bean_show_mean": show_mean,
            "bean_show_median": show_median,
            "bean_mean_color": "tab:red",
        },
    )
    n = len(groups)
    assert len(_line_collections(ax, "tab:red")) == (n if show_mean else 0)
    assert len([ln for ln in ax.lines if ln.get_marker() == "+"]) == (
        n if show_median else 0
    )
    # The data lines are drawn in any case
    assert len(_line_collections(ax, "k")) == n


@pytest.mark.thread_unsafe(reason="Uses matplotlib")
@pytest.mark.matplotlib
@pytest.mark.parametrize("side", ["both", "left", "right"])
@pytest.mark.parametrize("seed", [2383013, [3, 14]], ids=["int", "array"])
def test_beanplot_jitter_positions(groups, side, seed, close_figures):
    fig, ax = plt.subplots()
    beanplot(groups, ax=ax, jitter=True, side=side, rng=seed)
    points = [ln for ln in ax.lines if ln.get_marker() == "o"]
    assert len(points) == len(groups)
    low, high = {"both": (-1.0, 1.0), "left": (-1.0, 0.0), "right": (0.0, 1.0)}[side]
    gen = np.random.default_rng(seed)
    for i, (line, data) in enumerate(zip(points, groups, strict=True)):
        pos = i + 1
        xy = line.get_xydata()
        assert_allclose(xy[:, 1], data, rtol=1e-12)
        # Markers stay inside the violin outline at their value ...
        grid, half = _violin_envelope(data, {}, 0.3)
        bound = np.interp(data, grid, half)
        dx = xy[:, 0] - pos
        assert np.all(np.abs(dx) <= bound * (1 + 1e-12))
        if side == "right":
            assert np.all(dx >= 0)
        elif side == "left":
            assert np.all(dx <= 0)
        # ... at the envelope times a uniform draw on [low, high]; the
        # draws of the groups come one after the other from one generator.
        # atol: dx is a difference of numbers of order 1.
        expected = bound * gen.uniform(low, high, size=data.size)
        assert_allclose(dx, expected, rtol=1e-10, atol=1e-12)


@pytest.mark.thread_unsafe(reason="Uses matplotlib")
@pytest.mark.matplotlib
@pytest.mark.parametrize("custom_style", [False, True], ids=["default", "custom"])
def test_beanplot_jitter_style(groups, custom_style, close_figures):
    opts = {}
    expected = {"marker": "o", "ms": 4, "mfc": "none", "mec": "k"}
    if custom_style:
        opts = {
            "jitter_marker": "s",
            "jitter_marker_size": 6,
            "jitter_fc": "tab:orange",
            "bean_color": "tab:green",
        }
        expected = {"marker": "s", "ms": 6, "mfc": "tab:orange", "mec": "tab:green"}
    fig, ax = plt.subplots()
    beanplot(groups, ax=ax, jitter=True, rng=0, plot_opts=opts)
    points = [ln for ln in ax.lines if ln.get_marker() == expected["marker"]]
    assert len(points) == len(groups)
    for line in points:
        assert line.get_linestyle() == "None"
        assert_allclose(line.get_markersize(), expected["ms"])
        for actual, wanted in (
            (line.get_markerfacecolor(), expected["mfc"]),
            (line.get_markeredgecolor(), expected["mec"]),
        ):
            if wanted == "none":
                assert actual == "none"
            else:
                assert_allclose(to_rgba(actual), to_rgba(wanted))


def test_violinplot_invalid_side_raises(age_and_labels):
    age, labels = age_and_labels
    with pytest.raises(ValueError, match="side"):
        violinplot(age, labels=labels, side="not-a-side")


def test_beanplot_invalid_side_raises(age_and_labels):
    age, labels = age_and_labels
    with pytest.raises(ValueError, match="side"):
        beanplot(age, labels=labels, side="not-a-side")


@pytest.mark.thread_unsafe(reason="Uses matplotlib")
@pytest.mark.matplotlib
@pytest.mark.parametrize("jitter", [False, True])
def test_beanplot_legend_entries(groups, jitter, close_figures):
    fig, ax = plt.subplots()
    beanplot(
        groups,
        ax=ax,
        jitter=jitter,
        rng=0,
        plot_opts={"bean_legend_text": "Observations"},
    )
    # One entry for all groups
    assert [t.get_text() for t in ax.get_legend().get_texts()] == ["Observations"]

    fig, ax = plt.subplots()
    beanplot(groups, ax=ax, jitter=jitter, rng=0)
    assert ax.get_legend() is None


@pytest.mark.thread_unsafe(reason="Uses matplotlib")
@pytest.mark.matplotlib
def test_beanplot_legend_text(age_and_labels, close_figures):
    rs = np.random.RandomState(2383013)
    age, labels = age_and_labels

    fig, ax = plt.subplots(1, 1)
    beanplot(age, ax=ax, labels=labels, plot_opts={"bean_legend_text": "text"}, rng=rs)


# Data with the values that adjboxStats of the R package robustbase 0.99-7
# gives for them (R 4.6.2): lower whisker, lower hinge, median, upper hinge,
# upper whisker and the outliers. The first two samples have observations just
# inside and just outside of each fence, which is 0.923157 and 38.390753 for
# the first one. They have medcouples 0.54 and -0.54.
ADJ_RIGHT = [-1.6, 0.92, 0.93, 1.3, 1.4, 1.6, 1.7, 1.8, 2.0, 2.2, 2.3, 2.5,
             2.8, 3.1, 3.5, 4.0, 4.6, 5.3, 6.5, 8.0, 9.5, 12, 38.3, 38.5]
ADJ_CASES = [
    pytest.param(
        ADJ_RIGHT,
        [0.93, 1.65, 2.65, 5.9, 38.3],
        [-1.6, 0.92, 38.5],
        id="right-skewed",
    ),
    pytest.param(
        [-v for v in ADJ_RIGHT],
        [-38.3, -5.9, -2.65, -1.65, -0.93],
        [-38.5, -0.92, 1.6],
        id="left-skewed",
    ),
    pytest.param(
        [1.2, 0.4, 7.1, 2.2, 3.0, 0.9, 15.0, 1.7, 2.6, 0.5, 4.8],
        [0.4, 1.05, 2.2, 3.9, 7.1],
        [15.0],
        id="odd-size",
    ),
    pytest.param(
        [0, 2, 2, 2, 2, 2, 3, 3, 4, 7, 12, 20],
        [2.0, 2.0, 2.5, 5.5, 20.0],
        [0.0],
        id="ties",
    ),
    pytest.param([1, 2, 2, 3, 30], [2.0, 2.0, 2.0, 3.0, 3.0], [1.0, 30.0], id="small"),
]


def _drawn_boxes(ax):
    # Axes.bxp adds seven lines for each box
    assert len(ax.lines) % 7 == 0
    boxes = []
    for i in range(0, len(ax.lines), 7):
        box, low, high, low_cap, high_cap, median, fliers = ax.lines[i : i + 7]
        q1, q3 = box.get_ydata().min(), box.get_ydata().max()
        whislo, whishi = low.get_ydata()[1], high.get_ydata()[1]
        assert_allclose(low.get_ydata()[0], q1, rtol=1e-12)
        assert_allclose(high.get_ydata()[0], q3, rtol=1e-12)
        assert_allclose(low_cap.get_ydata(), whislo, rtol=1e-12)
        assert_allclose(high_cap.get_ydata(), whishi, rtol=1e-12)
        med = median.get_ydata()
        assert_allclose(med[0], med[1], rtol=1e-12)
        stats = [whislo, q1, med[0], q3, whishi]
        position = np.mean(median.get_xdata())
        boxes.append((position, stats, np.sort(fliers.get_ydata())))
    return boxes


@pytest.mark.thread_unsafe(reason="Uses matplotlib")
@pytest.mark.matplotlib
@pytest.mark.parametrize("data, stats, outliers", ADJ_CASES)
def test_adjusted_boxplot_reference(data, stats, outliers, close_figures):
    # The order of the observations does not matter
    data = np.random.default_rng(5362).permutation(data)
    fig = adjusted_boxplot([data])
    ((position, drawn, fliers),) = _drawn_boxes(fig.axes[0])
    assert_allclose(position, 1)
    assert_allclose(drawn, stats, rtol=1e-12)
    assert_allclose(fliers, outliers, rtol=1e-12)


@pytest.mark.thread_unsafe(reason="Uses matplotlib")
@pytest.mark.matplotlib
@pytest.mark.parametrize("positions", [None, [0.0, 2.0, 5.0]])
def test_adjusted_boxplot_ax_labels_positions(positions, close_figures):
    data = [ADJ_RIGHT, [-v for v in ADJ_RIGHT], [1, 2, 2, 3, 30]]
    fig, ax = plt.subplots()
    out = adjusted_boxplot(data, ax=ax, labels=["a", "b", "c"], positions=positions)
    assert out is fig
    expected = [1, 2, 3] if positions is None else positions
    boxes = _drawn_boxes(ax)
    assert_allclose([box[0] for box in boxes], expected)
    # One box for each dataset
    assert_allclose([box[1][2] for box in boxes], [2.65, -2.65, 2.0], rtol=1e-12)
    assert_allclose(ax.get_xticks(), expected)
    fig.canvas.draw()
    assert [t.get_text() for t in ax.get_xticklabels()] == ["a", "b", "c"]
    assert_allclose(ax.get_xlim(), (min(expected) - 0.5, max(expected) + 0.5))


@pytest.mark.thread_unsafe(reason="Uses matplotlib")
@pytest.mark.matplotlib
def test_adjusted_boxplot_small_groups(close_figures):
    # No warning of medcouple, which is undefined below three observations
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        fig = adjusted_boxplot([[3.0], [1.0, 5.0], [1.0, 2.0, 7.0]])
    boxes = _drawn_boxes(fig.axes[0])
    assert_allclose(boxes[0][1], [3, 3, 3, 3, 3])
    assert_allclose(boxes[1][1], [1, 1, 3, 5, 5])
    assert_allclose(boxes[2][1], [1, 1.5, 2, 4.5, 7])
    assert all(box[2].size == 0 for box in boxes)


@pytest.mark.thread_unsafe(reason="Uses matplotlib")
@pytest.mark.matplotlib
@pytest.mark.parametrize(
    "dtype", ["bool", "int8", "uint8", np.intp, "float32", "float64", "complex128"]
)
def test_adjusted_boxplot_dtypes(dtype, close_figures):
    rng = np.random.default_rng(1)
    data = [rng.integers(0, 2, 31), (rng.random(40) < 0.2).astype(int)]

    def boxes(groups):
        fig = adjusted_boxplot(groups)
        return _drawn_boxes(fig.axes[0])

    expected = boxes([values.astype(float) for values in data])
    actual = boxes([values.astype(dtype) for values in data])
    for act, exp in zip(actual, expected, strict=True):
        # float32 is compared at single precision
        assert_allclose(act[1], exp[1], rtol=1e-6)
        assert_allclose(act[2], exp[2], rtol=1e-6)


@pytest.mark.thread_unsafe(reason="Uses matplotlib")
@pytest.mark.matplotlib
def test_adjusted_boxplot_nullable(nullable_dtype, close_figures):
    data = pd.Series([1, 2, 2, 3, 30]).astype(nullable_dtype)
    fig = adjusted_boxplot([data])
    ((_, stats, fliers),) = _drawn_boxes(fig.axes[0])
    assert_allclose(stats, [2, 2, 2, 3, 3])
    assert_allclose(fliers, [1, 30])
    data.iloc[0] = pd.NA
    with pytest.raises(ValueError, match="missing or infinite"):
        adjusted_boxplot([data])


@pytest.mark.parametrize(
    "data",
    [
        [[1.0, np.nan, 2.0]],
        [[1.0, np.inf, 2.0]],
        [[1.0, 2.0], []],
        # one dataset that is not in a sequence
        np.arange(10.0),
        [np.ones((5, 2))],
    ],
    ids=["nan", "inf", "empty", "not-a-sequence", "2d"],
)
def test_adjusted_boxplot_invalid_data_raises(data):
    with pytest.raises(ValueError, match="sequence of non-empty 1-d arrays"):
        adjusted_boxplot(data)
