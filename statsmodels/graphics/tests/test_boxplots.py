import numpy as np
from numpy.testing import assert_allclose
import pytest

from statsmodels.datasets import anes96
from statsmodels.graphics.boxplots import beanplot, violinplot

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
