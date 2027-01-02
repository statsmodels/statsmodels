import numpy as np
from numpy.testing import assert_allclose
import pandas as pd
import pytest

from statsmodels.graphics.dotplots import dot_plot

try:
    from matplotlib.colors import to_rgba
    import matplotlib.pyplot as plt
except ImportError:
    pass


def _axes_size(fig, ax):
    # Size of the axes in inches, which sets the margins of the dotplot.
    box = ax.get_position()
    return box.width * fig.get_figwidth(), box.height * fig.get_figheight()


def _markers(ax):
    # The lines that draw the points (the intervals and guidelines are solid)
    return [ln for ln in ax.lines if ln.get_linestyle() == "None"]


def _row_positions(nrows, horizontal):
    # Positions of equally spaced rows in axes coordinates: the first row is
    # at the top of a horizontal and at the left of a vertical dotplot.
    centers = (np.arange(nrows) + 0.5) / nrows
    return 1 - centers if horizontal else centers


@pytest.mark.thread_unsafe(reason="Uses matplotlib")
@pytest.mark.matplotlib
def test_all(close_figures):
    rs = np.random.RandomState(49814031)
    # Basic dotplot with points only

    plt.clf()
    points = range(20)
    ax = plt.axes()
    fig = dot_plot(points, ax=ax)
    ax.set_title("Basic horizontal dotplot")
    plt.close(fig)

    # Basic vertical dotplot

    plt.clf()
    points = range(20)
    ax = plt.axes()
    fig = dot_plot(points, ax=ax, horizontal=False)
    ax.set_title("Basic vertical dotplot")
    plt.close(fig)

    # Tall and skinny

    plt.figure(figsize=(4, 12))
    ax = plt.axes()
    fig = dot_plot(points, ax=ax)
    ax.set_title("Tall and skinny dotplot")
    ax.set_xlabel("x axis label")
    plt.close(fig)

    # Short and wide

    plt.figure(figsize=(12, 4))
    ax = plt.axes()
    fig = dot_plot(points, ax=ax, horizontal=False)
    ax.set_title("Short and wide dotplot")
    ax.set_ylabel("y axis label")
    plt.close(fig)

    # Tall and skinny striped dotplot

    plt.figure(figsize=(4, 12))
    ax = plt.axes()
    points = np.arange(40)
    fig = dot_plot(points, ax=ax, striped=True)
    ax.set_title("Tall and skinny striped dotplot")
    ax.set_xlim(-10, 50)
    plt.close(fig)

    # Short and wide striped

    plt.figure(figsize=(12, 4))
    ax = plt.axes()
    points = np.arange(40)
    fig = dot_plot(points, ax=ax, striped=True, horizontal=False)
    ax.set_title("Short and wide striped dotplot")
    ax.set_ylim(-10, 50)
    plt.close(fig)

    # Basic dotplot with few points

    plt.figure()
    ax = plt.axes()
    points = np.arange(4)
    fig = dot_plot(points, ax=ax)
    ax.set_title("Basic horizontal dotplot with few lines")
    plt.close(fig)

    # Basic dotplot with few points

    plt.figure()
    ax = plt.axes()
    points = np.arange(4)
    fig = dot_plot(points, ax=ax, horizontal=False)
    ax.set_title("Basic vertical dotplot with few lines")
    plt.close(fig)

    # Manually set the x axis limits

    plt.figure()
    ax = plt.axes()
    points = np.arange(20)
    fig = dot_plot(points, ax=ax)
    ax.set_xlim(-10, 30)
    ax.set_title("Dotplot with adjusted horizontal range")
    plt.close(fig)

    # Left row labels

    plt.clf()
    ax = plt.axes()
    lines = ["ABCDEFGH"[rs.randint(0, 8)] for k in range(20)]
    points = rs.normal(size=20)
    fig = dot_plot(points, lines=lines, ax=ax)
    ax.set_title("Dotplot with user-supplied labels in the left margin")
    plt.close(fig)

    # Left and right row labels

    plt.clf()
    ax = plt.axes()
    points = rs.normal(size=20)
    lines = ["ABCDEFGH"[rs.randint(0, 8)] + "::" + str(k + 1) for k in range(20)]
    fig = dot_plot(points, lines=lines, ax=ax, split_names="::")
    ax.set_title("Dotplot with user-supplied labels in both margins")
    plt.close(fig)

    # Both sides row labels

    plt.clf()
    ax = plt.axes([0.1, 0.1, 0.88, 0.8])
    points = rs.normal(size=20)
    lines = ["ABCDEFGH"[rs.randint(0, 8)] + "::" + str(k + 1) for k in range(20)]
    fig = dot_plot(points, lines=lines, ax=ax, split_names="::", horizontal=False)
    txt = ax.set_title("Vertical dotplot with user-supplied labels in both margins")
    txt.set_position((0.5, 1.06))
    plt.close(fig)

    # Custom colors and symbols

    plt.clf()
    ax = plt.axes([0.1, 0.07, 0.78, 0.85])
    points = rs.normal(size=20)
    lines = np.kron(range(5), np.ones(4)).astype(np.int32)
    styles = np.kron(np.ones(5), range(4)).astype(np.int32)
    marker_props = {
        k: {"color": "rgbc"[k], "marker": "osvp"[k], "ms": 7, "alpha": 0.6}
        for k in range(4)
    }
    fig = dot_plot(points, lines=lines, styles=styles, ax=ax, marker_props=marker_props)
    ax.set_title("Dotplot with custom colors and symbols")
    plt.close(fig)

    # Basic dotplot with symmetric intervals

    plt.clf()
    ax = plt.axes()
    points = range(20)
    fig = dot_plot(points, intervals=np.ones(20), ax=ax)
    ax.set_title("Dotplot with symmetric intervals")
    plt.close(fig)

    # Basic dotplot with symmetric intervals, pandas inputs.

    plt.clf()
    ax = plt.axes()
    points = pd.Series(range(20))
    intervals = pd.Series(np.ones(20))
    fig = dot_plot(points, intervals=intervals, ax=ax)
    ax.set_title("Dotplot with symmetric intervals (Pandas inputs)")
    plt.close(fig)

    # Basic dotplot with nonsymmetric intervals

    plt.clf()
    ax = plt.axes()
    points = np.arange(20)
    intervals = [(1, 3) for i in range(20)]
    fig = dot_plot(points, intervals=intervals, ax=ax)
    ax.set_title("Dotplot with nonsymmetric intervals")
    plt.close(fig)

    # Vertical dotplot with nonsymmetric intervals

    plt.clf()
    ax = plt.axes()
    points = np.arange(20)
    intervals = [(1, 3) for i in range(20)]
    fig = dot_plot(points, intervals=intervals, ax=ax, horizontal=False)
    ax.set_title("Vertical dotplot with nonsymmetric intervals")
    plt.close(fig)

    # Dotplot with nonsymmetric intervals, adjust line properties

    plt.clf()
    ax = plt.axes()
    points = np.arange(20)
    intervals = [(1, 3) for x in range(20)]
    line_props = {0: {"color": "lightgrey", "solid_capstyle": "round"}}
    fig = dot_plot(points, intervals=intervals, line_props=line_props, ax=ax)
    ax.set_title("Dotplot with custom line properties")
    plt.close(fig)

    # Dotplot with two points per line and a legend

    plt.clf()
    ax = plt.axes([0.1, 0.1, 0.75, 0.8])
    points = 5 * rs.normal(size=40)
    lines = np.kron(range(20), (1, 1))
    intervals = [(1, 3) for k in range(40)]
    styles = np.kron(np.ones(20), (0, 1)).astype(np.int32)
    styles = [["Cat", "Dog"][i] for i in styles]
    fig = dot_plot(
        points, intervals=intervals, lines=lines, styles=styles, ax=ax, stacked=True
    )
    handles, labels = ax.get_legend_handles_labels()
    leg = plt.figlegend(
        handles, labels, loc="center right", numpoints=1, handletextpad=0.0001
    )
    leg.draw_frame(False)
    ax.set_title("Dotplot with two points per line")
    plt.close(fig)

    # Dotplot with two points per line and a legend

    plt.clf()
    ax = plt.axes([0.1, 0.1, 0.75, 0.8])
    fig = dot_plot(
        points,
        intervals=intervals,
        lines=lines,
        styles=styles,
        ax=ax,
        stacked=True,
        styles_order=["Dog", "Cat"],
    )
    handles, labels = ax.get_legend_handles_labels()
    leg = plt.figlegend(
        handles, labels, loc="center right", numpoints=1, handletextpad=0.0001
    )
    leg.draw_frame(False)
    ax.set_title("Dotplot with two points per line (reverse order)")
    plt.close(fig)

    # Vertical dotplot with two points per line and a legend

    plt.clf()
    ax = plt.axes([0.1, 0.1, 0.75, 0.8])
    points = 5 * rs.normal(size=40)
    lines = np.kron(range(20), (1, 1))
    intervals = [(1, 3) for k in range(40)]
    styles = np.kron(np.ones(20), (0, 1)).astype(np.int32)
    styles = [["Cat", "Dog"][i] for i in styles]
    fig = dot_plot(
        points,
        intervals=intervals,
        lines=lines,
        styles=styles,
        ax=ax,
        stacked=True,
        horizontal=False,
    )
    handles, labels = ax.get_legend_handles_labels()
    leg = plt.figlegend(
        handles, labels, loc="center right", numpoints=1, handletextpad=0.0001
    )
    leg.draw_frame(False)
    ax.set_title("Vertical dotplot with two points per line")
    plt.close(fig)

    # Vertical dotplot with two points per line and a legend

    plt.clf()
    ax = plt.axes([0.1, 0.1, 0.75, 0.8])
    styles_order = ["Dog", "Cat"]
    fig = dot_plot(
        points,
        intervals=intervals,
        lines=lines,
        styles=styles,
        ax=ax,
        stacked=True,
        horizontal=False,
        styles_order=styles_order,
    )
    handles, labels = ax.get_legend_handles_labels()
    lh = dict(zip(labels, handles, strict=True))
    handles = [lh[idx] for idx in styles_order]
    leg = plt.figlegend(
        handles, styles_order, loc="center right", numpoints=1, handletextpad=0.0001
    )
    leg.draw_frame(False)
    ax.set_title("Vertical dotplot with two points per line (reverse order)")
    plt.close(fig)

    # Vertical dotplot with two points per line and a legend

    plt.clf()
    ax = plt.axes([0.1, 0.1, 0.75, 0.8])
    points = 5 * rs.normal(size=40)
    lines = np.kron(range(20), (1, 1))
    intervals = [(1, 3) for k in range(40)]
    styles = np.kron(np.ones(20), (0, 1)).astype(np.int32)
    styles = [["Cat", "Dog"][i] for i in styles]
    fig = dot_plot(
        points,
        intervals=intervals,
        lines=lines,
        styles=styles,
        ax=ax,
        stacked=True,
        striped=True,
        horizontal=False,
    )
    handles, labels = ax.get_legend_handles_labels()
    leg = plt.figlegend(
        handles, labels, loc="center right", numpoints=1, handletextpad=0.0001
    )
    leg.draw_frame(False)
    plt.ylim(-20, 20)
    ax.set_title("Vertical dotplot with two points per line")
    plt.close(fig)

    # Dotplot with color-matched points and intervals

    plt.clf()
    ax = plt.axes([0.1, 0.1, 0.75, 0.8])
    points = 5 * rs.normal(size=40)
    lines = np.kron(range(20), (1, 1))
    intervals = [(1, 3) for k in range(40)]
    styles = np.kron(np.ones(20), (0, 1)).astype(np.int32)
    styles = [["Cat", "Dog"][i] for i in styles]
    marker_props = {"Cat": {"color": "orange"}, "Dog": {"color": "purple"}}
    line_props = {"Cat": {"color": "orange"}, "Dog": {"color": "purple"}}
    fig = dot_plot(
        points,
        intervals=intervals,
        lines=lines,
        styles=styles,
        ax=ax,
        stacked=True,
        marker_props=marker_props,
        line_props=line_props,
    )
    handles, labels = ax.get_legend_handles_labels()
    leg = plt.figlegend(
        handles, labels, loc="center right", numpoints=1, handletextpad=0.0001
    )
    leg.draw_frame(False)
    ax.set_title("Dotplot with color-matched points and intervals")
    plt.close(fig)

    # Dotplot with color-matched points and intervals

    plt.clf()
    ax = plt.axes([0.1, 0.1, 0.75, 0.8])
    points = 5 * rs.normal(size=40)
    lines = np.kron(range(20), (1, 1))
    intervals = [(1, 3) for k in range(40)]
    styles = np.kron(np.ones(20), (0, 1)).astype(np.int32)
    styles = [["Cat", "Dog"][i] for i in styles]
    marker_props = {"Cat": {"color": "orange"}, "Dog": {"color": "purple"}}
    line_props = {"Cat": {"color": "orange"}, "Dog": {"color": "purple"}}
    fig = dot_plot(
        points,
        intervals=intervals,
        lines=lines,
        styles=styles,
        ax=ax,
        stacked=True,
        marker_props=marker_props,
        line_props=line_props,
        horizontal=False,
    )
    handles, labels = ax.get_legend_handles_labels()
    leg = plt.figlegend(
        handles, labels, loc="center right", numpoints=1, handletextpad=0.0001
    )
    leg.draw_frame(False)
    ax.set_title("Dotplot with color-matched points and intervals")
    plt.close(fig)

    # Dotplot with sections

    plt.clf()
    ax = plt.axes()
    points = range(30)
    lines = np.kron(range(15), (1, 1)).astype(np.int32)
    styles = np.kron(np.ones(15), (0, 1)).astype(np.int32)
    sections = np.kron((0, 1, 2), np.ones(10)).astype(np.int32)
    sections = [["Axx", "Byy", "Czz"][k] for k in sections]
    fig = dot_plot(points, lines=lines, styles=styles, sections=sections, ax=ax)
    ax.set_title("Dotplot with sections")
    plt.close(fig)

    # Vertical dotplot with sections

    plt.clf()
    ax = plt.axes([0.1, 0.1, 0.9, 0.75])
    points = range(30)
    lines = np.kron(range(15), (1, 1)).astype(np.int32)
    styles = np.kron(np.ones(15), (0, 1)).astype(np.int32)
    sections = np.kron((0, 1, 2), np.ones(10)).astype(np.int32)
    sections = [["Axx", "Byy", "Czz"][k] for k in sections]
    fig = dot_plot(
        points, lines=lines, styles=styles, sections=sections, ax=ax, horizontal=False
    )
    txt = ax.set_title("Vertical dotplot with sections")
    txt.set_position((0.5, 1.08))
    plt.close(fig)

    # Reorder sections

    plt.clf()
    ax = plt.axes()
    points = range(30)
    lines = np.kron(range(15), (1, 1)).astype(np.int32)
    styles = np.kron(np.ones(15), (0, 1)).astype(np.int32)
    sections = np.kron((0, 1, 2), np.ones(10)).astype(np.int32)
    sections = [["Axx", "Byy", "Czz"][k] for k in sections]
    fig = dot_plot(
        points,
        lines=lines,
        styles=styles,
        sections=sections,
        ax=ax,
        section_order=["Byy", "Axx", "Czz"],
    )
    ax.set_title("Dotplot with sections in specified order")
    plt.close(fig)

    # Reorder the lines.

    plt.figure()
    ax = plt.axes()
    points = np.arange(4)
    lines = ["A", "B", "C", "D"]
    line_order = ["B", "C", "A", "D"]
    fig = dot_plot(points, lines=lines, line_order=line_order, ax=ax)
    ax.set_title("Dotplot with reordered lines")
    plt.close(fig)

    # Format labels

    plt.clf()
    points = range(20)
    lines = [f"{i:d}::{100 + i:d}" for i in range(20)]

    def fmt_left(x):
        return "lft_" + x

    def fmt_right(x):
        return "rgt_" + x

    ax = plt.axes()
    fig = dot_plot(
        points,
        lines=lines,
        ax=ax,
        split_names="::",
        fmt_left_name=fmt_left,
        fmt_right_name=fmt_right,
    )
    ax.set_title("Horizontal dotplot with name formatting")
    plt.close(fig)

    # Right names only

    plt.clf()
    points = range(20)
    lines = [f"{i:d}::{100 + i:d}" for i in range(20)]
    ax = plt.axes()
    fig = dot_plot(points, lines=lines, ax=ax, split_names="::", show_names="right")
    ax.set_title("Show right names only")
    plt.close(fig)

    # Dotplot with different numbers of points per line

    plt.clf()
    ax = plt.axes([0.1, 0.1, 0.75, 0.8])
    points = 5 * rs.normal(size=40)
    lines = []
    ii = 0
    while len(lines) < 40:
        for _ in range(rs.randint(1, 4)):
            lines.append(ii)
        ii += 1
    styles = np.kron(np.ones(20), (0, 1)).astype(np.int32)
    styles = [["Cat", "Dog"][i] for i in styles]
    fig = dot_plot(points, lines=lines, styles=styles, ax=ax, stacked=True)
    handles, labels = ax.get_legend_handles_labels()
    leg = plt.figlegend(
        handles, labels, loc="center right", numpoints=1, handletextpad=0.0001
    )
    leg.draw_frame(False)
    ax.set_title("Dotplot with different numbers of points per line")
    plt.close(fig)


def _order(kind, values):
    # The orders are documented as array_like
    return {
        "list": list(values),
        "tuple": tuple(values),
        "ndarray": np.array(values),
        "series": pd.Series(values),
        "index": pd.Index(values),
    }[kind]


ORDER_KINDS = ["list", "tuple", "ndarray", "series", "index"]


def _marker_xy(ax):
    return np.array([m.get_xydata()[0] for m in ax.lines if m.get_linestyle() == "None"])


def _dict_order(kind, values):
    mapping = dict(zip(values, range(len(values)), strict=True))
    return {
        "dict": mapping,
        "keys": mapping.keys(),
        "values": dict(enumerate(values)).values(),
    }[kind]


@pytest.mark.thread_unsafe(reason="Uses matplotlib")
@pytest.mark.matplotlib
@pytest.mark.parametrize("kind", ["dict", "keys", "values"])
def test_line_order_dict_deprecated(kind, close_figures):
    fig, ax = plt.subplots()
    with pytest.warns(FutureWarning, match="a view of a dict as line_order"):
        dot_plot(
            np.array([1.0, 2.0, 3.0, 4.0]),
            lines=["A", "B", "C", "D"],
            line_order=_dict_order(kind, ["C", "A"]),
            ax=ax,
        )
    xy = _marker_xy(ax)
    assert_allclose(xy[:, 0], [3, 1])
    assert_allclose(xy[:, 1], [0.75, 0.25])


@pytest.mark.thread_unsafe(reason="Uses matplotlib")
@pytest.mark.matplotlib
@pytest.mark.parametrize("kind", ["dict", "keys", "values"])
def test_section_order_dict_deprecated(kind, close_figures):
    fig, ax = plt.subplots()
    with pytest.warns(FutureWarning, match="a view of a dict as section_order"):
        dot_plot(
            np.array([1.0, 2.0, 3.0, 4.0]),
            sections=["S1", "S1", "S2", "S2"],
            section_order=_dict_order(kind, ["S2", "S1"]),
            ax=ax,
        )
    xy = _marker_xy(ax)
    assert_allclose(xy[:, 0], [3, 4, 1, 2])
    assert np.all(np.diff(xy[:, 1]) < 0)


@pytest.mark.thread_unsafe(reason="Uses matplotlib")
@pytest.mark.matplotlib
@pytest.mark.parametrize("name", ["section_order", "line_order"])
def test_order_set_raises(name, close_figures):
    # a set has no order, 0.15.0 drew it in the order of the hashes
    with pytest.raises(TypeError, match="unhashable type: 'set'"):
        dot_plot(np.array([1.0, 2.0]), **{name: {"A", "B"}})


@pytest.mark.thread_unsafe(reason="Uses matplotlib")
@pytest.mark.matplotlib
@pytest.mark.parametrize("dtype", ["uint8", "int8"])
def test_dot_plot_integer_points(dtype, close_figures):
    # point - interval wrapped around for small unsigned counts, and
    # point + interval for int8 near the end of its range
    points = np.array([3, 10, 7, 120])
    symmetric = np.array([5, 2, 9, 20])
    asymmetric = np.array([[4, 1], [2, 8], [9, 3], [10, 7]])

    def interval_lines(points, intervals):
        fig, ax = plt.subplots()
        dot_plot(points, intervals=intervals, ax=ax)
        lines = [line.get_xydata() for line in ax.lines]
        plt.close(fig)
        return lines

    for intervals in (symmetric, asymmetric):
        expected = interval_lines(points.astype(float), intervals.astype(float))
        actual = interval_lines(points.astype(dtype), intervals.astype(dtype))
        assert len(actual) == len(expected) > 0
        for act, exp in zip(actual, expected, strict=True):
            assert_allclose(act, exp, rtol=1e-12)


@pytest.mark.thread_unsafe(reason="Uses matplotlib")
@pytest.mark.matplotlib
@pytest.mark.parametrize("kind", ORDER_KINDS)
def test_section_order_array_like(kind, close_figures):
    fig, ax = plt.subplots()
    dot_plot(
        np.array([1.0, 2.0, 3.0, 4.0]),
        sections=["S1", "S1", "S2", "S2"],
        section_order=_order(kind, ["S2", "S1"]),
        ax=ax,
    )
    # The points of S2 are above those of S1 and all of them are drawn
    xy = _marker_xy(ax)
    assert_allclose(xy[:, 0], [3, 4, 1, 2])
    assert np.all(np.diff(xy[:, 1]) < 0)


@pytest.mark.thread_unsafe(reason="Uses matplotlib")
@pytest.mark.matplotlib
@pytest.mark.parametrize("kind", ORDER_KINDS)
def test_line_order_array_like(kind, close_figures):
    fig, ax = plt.subplots()
    dot_plot(
        np.array([1.0, 2.0, 3.0, 4.0]),
        lines=["A", "B", "C", "D"],
        line_order=_order(kind, ["C", "A"]),
        ax=ax,
    )
    # C above A; B and D are not in the order and are not drawn
    xy = _marker_xy(ax)
    assert_allclose(xy[:, 0], [3, 1])
    assert_allclose(xy[:, 1], [0.75, 0.25])


@pytest.mark.thread_unsafe(reason="Uses matplotlib")
@pytest.mark.matplotlib
@pytest.mark.parametrize("kind", ORDER_KINDS)
@pytest.mark.parametrize("horizontal", [True, False])
def test_styles_order_array_like(kind, horizontal, close_figures):
    fig, ax = plt.subplots()
    dot_plot(
        np.array([1.0, 2.0, 3.0, 4.0]),
        lines=[0, 0, 1, 1],
        styles=["u", "v", "u", "v"],
        stacked=True,
        styles_order=_order(kind, ["v", "u"]),
        horizontal=horizontal,
        ax=ax,
    )
    # With the order v, u the v points are above (left of) the u points
    xy = _marker_xy(ax)
    assert_allclose(xy[:, 0] if horizontal else xy[:, 1], [1, 2, 3, 4])
    along = xy[:, 1] if horizontal else xy[:, 0]
    u, v = along[[0, 2]], along[[1, 3]]
    assert np.all(v > u) if horizontal else np.all(v < u)
    # The gap between the styles is a fifth of the spacing of the lines (0.5)
    assert_allclose(np.abs(v - u), 0.5 / 2.5)


@pytest.mark.thread_unsafe(reason="Uses matplotlib")
@pytest.mark.matplotlib
@pytest.mark.parametrize("horizontal", [True, False])
def test_dot_plot_positions(horizontal, close_figures):
    points = np.array([3.0, 1.0, 4.0, 1.5, 9.0, 2.0])
    lines = ["b", "a", "c", "a", "b", "c"]
    fig, ax = plt.subplots()
    out = dot_plot(points, lines=lines, ax=ax, horizontal=horizontal)
    assert out is fig
    awidth, aheight = _axes_size(fig, ax)

    # One row per label, in the sorted order of the labels; the points of a
    # label share a row and are drawn in the order of the data.
    pos = _row_positions(3, horizontal)
    row = {"a": 0, "b": 1, "c": 2}
    order = sorted(range(len(points)), key=lambda i: (lines[i], i))
    markers = _markers(ax)
    assert len(markers) == len(points)
    for marker, i in zip(markers, order, strict=True):
        along = pos[row[lines[i]]]
        expected = [points[i], along] if horizontal else [along, points[i]]
        assert_allclose(marker.get_xydata(), [expected], rtol=1e-12)

    # The ticks of the axis of the rows are at the rows
    ticks = ax.get_yticks() if horizontal else ax.get_xticks()
    assert_allclose(np.sort(ticks), np.sort(pos), rtol=1e-12)
    limits = ax.get_ylim() if horizontal else ax.get_xlim()
    assert_allclose(limits, (0, 1))

    # The labels are in the left margin (the bottom margin of a vertical plot)
    labels = {t.get_text(): t for t in ax.texts}
    assert sorted(labels) == ["a", "b", "c"]
    for name, text in labels.items():
        if horizontal:
            expected = (-0.1 / awidth, pos[row[name]])
            assert text.get_ha() == "right"
            assert text.get_va() == "center"
        else:
            expected = (pos[row[name]], -0.1 / aheight)
            assert text.get_ha() == "center"
            assert text.get_va() == "top"
        assert_allclose(text.get_position(), expected, rtol=1e-12)


@pytest.mark.thread_unsafe(reason="Uses matplotlib")
@pytest.mark.matplotlib
@pytest.mark.parametrize("horizontal", [True, False])
@pytest.mark.parametrize(
    "show_names, left, right",
    [("both", True, True), ("left", True, False), ("right", False, True)],
)
def test_dot_plot_names(horizontal, show_names, left, right, close_figures):
    # The last label has no separator: it is only drawn in the left margin
    lines = ["A::x1", "B::x2", "C"]
    fig, ax = plt.subplots()
    dot_plot(
        [1.0, 2.0, 3.0],
        lines=lines,
        split_names="::",
        show_names=show_names,
        fmt_left_name=lambda s: "<" + s,
        ax=ax,
        horizontal=horizontal,
    )
    awidth, aheight = _axes_size(fig, ax)
    pos = _row_positions(3, horizontal)

    expected = {}
    left_names, right_names = ["<A", "<B", "<C"], ["x1", "x2", None]
    for k, (name, label) in enumerate(zip(left_names, right_names, strict=True)):
        if left:
            expected[name] = (
                (-0.1 / awidth, pos[k]) if horizontal else (pos[k], -0.1 / aheight)
            )
        if right and label is not None:
            expected[label] = (
                (1 + 0.1 / awidth, pos[k])
                if horizontal
                else (pos[k], 1 + 0.1 / aheight)
            )
    actual = {t.get_text(): t.get_position() for t in ax.texts}
    assert sorted(actual) == sorted(expected)
    for key, value in expected.items():
        assert_allclose(actual[key], value, rtol=1e-12)


@pytest.mark.thread_unsafe(reason="Uses matplotlib")
@pytest.mark.matplotlib
def test_dot_plot_format_names(close_figures):
    fig, ax = plt.subplots()
    dot_plot(
        [1.0, 2.0],
        lines=["A::x1", "B::x2"],
        split_names="::",
        fmt_left_name=lambda s: "<" + s,
        fmt_right_name=lambda s: s.upper(),
        ax=ax,
    )
    assert sorted(t.get_text() for t in ax.texts) == ["<A", "<B", "X1", "X2"]


@pytest.mark.thread_unsafe(reason="Uses matplotlib")
@pytest.mark.matplotlib
@pytest.mark.parametrize("horizontal", [True, False])
@pytest.mark.parametrize(
    "intervals",
    [
        pytest.param(np.array([0.5, 1.0, 2.0]), id="symmetric"),
        pytest.param([(0.5, 1.5), (1.0, 0.25), (2.0, 3.0)], id="asymmetric"),
    ],
)
def test_dot_plot_intervals(horizontal, intervals, close_figures):
    points = np.array([1.0, 4.0, 7.0])
    # A line width that only the intervals have
    line_props = {0: {"color": "m", "linewidth": 7}}
    fig, ax = plt.subplots()
    dot_plot(
        points, intervals=intervals, line_props=line_props, ax=ax, horizontal=horizontal
    )
    # A scalar is the half width on both sides, a pair the left and right
    # half widths.
    half = np.asarray(intervals, dtype=float)
    if half.ndim == 1:
        half = np.column_stack([half, half])
    pos = _row_positions(3, horizontal)

    segments = [ln for ln in ax.lines if ln.get_linewidth() == 7]
    assert len(segments) == 3
    for seg, pt, (lo, hi), along in zip(segments, points, half, pos, strict=True):
        data = [pt - lo, pt + hi]
        expected = [data, [along, along]] if horizontal else [[along, along], data]
        assert_allclose(seg.get_xydata().T, expected, rtol=1e-12)
        assert to_rgba(seg.get_color()) == to_rgba("m")
    for marker, pt, along in zip(_markers(ax), points, pos, strict=True):
        expected = [pt, along] if horizontal else [along, pt]
        assert_allclose(marker.get_xydata(), [expected], rtol=1e-12)


@pytest.mark.thread_unsafe(reason="Uses matplotlib")
@pytest.mark.matplotlib
@pytest.mark.parametrize("horizontal", [True, False])
@pytest.mark.parametrize("styles_order", [None, ["v", "u"]], ids=["lexical", "vu"])
def test_dot_plot_stacked(horizontal, styles_order, close_figures):
    points = np.arange(1.0, 7.0)
    lines = [0, 0, 1, 1, 2, 2]
    styles = ["u", "v"] * 3
    marker_props = {
        "u": {"color": "tab:red", "marker": "s", "ms": 7},
        "v": {"color": "tab:blue"},
    }
    fig, ax = plt.subplots()
    dot_plot(
        points,
        lines=lines,
        styles=styles,
        stacked=True,
        styles_order=styles_order,
        marker_props=marker_props,
        ax=ax,
        horizontal=horizontal,
    )
    # The styles are drawn from top to bottom (left to right in a vertical
    # dotplot) in `styles_order`, by default in lexical order. With the row
    # spacing d, two styles are d / 2.5 apart: the first is d / 5 above (left
    # of) the guideline and the second d / 5 below (right of) it.
    d = 1 / 3
    order = ["u", "v"] if styles_order is None else styles_order
    rank = {style: order.index(style) for style in order}
    pos = _row_positions(3, horizontal)
    markers = _markers(ax)
    assert len(markers) == len(points)
    for k, marker in enumerate(markers):
        r = rank[styles[k]]
        offset = d / 5 - r * d / 2.5 if horizontal else -d / 5 + r * d / 2.5
        along = pos[k // 2] + offset
        expected = [points[k], along] if horizontal else [along, points[k]]
        assert_allclose(marker.get_xydata(), [expected], rtol=1e-12)
        if styles[k] == "u":
            assert marker.get_marker() == "s"
            assert_allclose(marker.get_markersize(), 7)
            assert to_rgba(marker.get_color()) == to_rgba("tab:red")
        else:
            # Defaults for the keys that are not given: circle, size 6
            assert marker.get_marker() == "o"
            assert_allclose(marker.get_markersize(), 6)
            assert to_rgba(marker.get_color()) == to_rgba("tab:blue")
    # One legend entry per style, labelled at its first point
    assert ax.get_legend_handles_labels()[1] == ["u", "v"]


@pytest.mark.thread_unsafe(reason="Uses matplotlib")
@pytest.mark.matplotlib
@pytest.mark.parametrize("stacked", [False, True])
def test_dot_plot_default_sizes(stacked, close_figures):
    # With one style and with stacked styles the markers and the interval
    # lines have different default sizes.
    styles = ["u", "v"] if stacked else None
    fig, ax = plt.subplots()
    dot_plot(
        [1.0, 2.0],
        intervals=[0.5, 0.5],
        lines=[0, 0],
        styles=styles,
        stacked=stacked,
        ax=ax,
    )
    markers = _markers(ax)
    assert len(markers) == 2
    intervals = [
        ln for ln in ax.lines if ln.get_linestyle() == "-" and ln not in markers
    ]
    # guideline (width 1.5) and one interval per point
    widths = sorted(ln.get_linewidth() for ln in intervals)
    expected_width = 2.0 if stacked else 8.0
    assert_allclose(widths, [1.5] + [expected_width] * 2)
    for marker in markers:
        assert_allclose(marker.get_markersize(), 6 if stacked else 10)
        assert marker.get_marker() == "o"
    for ln in intervals:
        assert to_rgba(ln.get_color()) == to_rgba("grey")


@pytest.mark.thread_unsafe(reason="Uses matplotlib")
@pytest.mark.matplotlib
@pytest.mark.parametrize("horizontal", [True, False])
@pytest.mark.parametrize(
    "sections, show_titles, titles",
    [
        pytest.param(["S1", "S1", "S2", "S2"], None, ["S1", "S2"], id="two-default"),
        pytest.param(["S1", "S1", "S2", "S2"], False, [], id="two-never"),
        pytest.param(["S1", "S1", "S2", "S2"], True, ["S1", "S2"], id="two-always"),
        pytest.param(["S1"] * 4, None, [], id="one-default"),
        pytest.param(["S1"] * 4, True, ["S1"], id="one-always"),
    ],
)
def test_dot_plot_section_titles(
    horizontal, sections, show_titles, titles, close_figures
):
    fig, ax = plt.subplots()
    dot_plot(
        np.arange(4.0),
        sections=sections,
        show_section_titles=show_titles,
        ax=ax,
        horizontal=horizontal,
    )
    bold = [t for t in ax.texts if t.get_fontweight() in ("bold", 700)]
    assert [t.get_text() for t in bold] == titles
    ticks = np.sort(ax.get_yticks() if horizontal else ax.get_xticks())

    if not horizontal:
        # The rows are equally spaced and a title is centred over its rows
        assert_allclose(ticks, _row_positions(4, False), rtol=1e-12)
        for k, text in enumerate(bold):
            rows = ticks[2 * k : 2 * k + 2] if len(bold) == 2 else ticks
            assert_allclose(text.get_position(), (np.mean(rows), 1.02), rtol=1e-12)
        return

    # Horizontal: a title takes 0.5 inch of the height of the axes. The first
    # row is at the top when there are several sections, otherwise half a row
    # below the top.
    gap = 0.5 / _axes_size(fig, ax)[1]
    if sections[0] != sections[-1] and show_titles is False:
        expected = 1 - np.arange(4) / 4
    elif sections[0] != sections[-1]:
        d = (1 - 2 * gap) / 4
        expected = [1 - gap, 1 - gap - d, 1 - 2 * gap - 2 * d, 1 - 2 * gap - 3 * d]
    elif show_titles:
        d = (1 - gap) / 4
        expected = 1 - d / 2 - gap - np.arange(4) * d
    else:
        expected = 1 - (np.arange(4) + 0.5) / 4
    assert_allclose(ticks, np.sort(expected), rtol=1e-12)
    ys = [t.get_position()[1] for t in bold]
    assert ys == sorted(ys, reverse=True)


@pytest.mark.thread_unsafe(reason="Uses matplotlib")
@pytest.mark.matplotlib
@pytest.mark.parametrize("horizontal", [True, False])
def test_dot_plot_section_order(horizontal, close_figures):
    points = np.array([1.0, 2.0, 3.0, 4.0])
    sections = ["S1", "S1", "S2", "S2"]
    for section_order, expected in [(["S2", "S1"], [3, 4, 1, 2]), (["S2"], [3, 4])]:
        fig, ax = plt.subplots()
        dot_plot(
            points,
            sections=sections,
            section_order=section_order,
            ax=ax,
            horizontal=horizontal,
        )
        # Sections are drawn in the given order and points of a section that
        # is not given are not drawn.
        xy = np.array([m.get_xydata()[0] for m in _markers(ax)])
        values, along = (xy[:, 0], xy[:, 1]) if horizontal else (xy[:, 1], xy[:, 0])
        assert_allclose(values, expected)
        assert np.all(np.diff(along) < 0 if horizontal else np.diff(along) > 0)
        if len(section_order) == 1:
            # The rows of the sections that are not drawn take no space
            assert_allclose(along, _row_positions(2, horizontal), rtol=1e-12)
        titles = [t.get_text() for t in ax.texts if t.get_fontweight() == "bold"]
        assert titles == (section_order if len(section_order) > 1 else [])


@pytest.mark.thread_unsafe(reason="Uses matplotlib")
@pytest.mark.matplotlib
@pytest.mark.parametrize("horizontal", [True, False])
def test_dot_plot_line_order(horizontal, close_figures):
    fig, ax = plt.subplots()
    dot_plot(
        np.array([1.0, 2.0, 3.0, 4.0]),
        lines=["A", "B", "C", "D"],
        line_order=["C", "A"],
        ax=ax,
        horizontal=horizontal,
    )
    # Only the lines in `line_order` are drawn, in that order: C at the top
    # (left) and A below (right) with the two rows filling the axes.
    pos = _row_positions(2, horizontal)
    markers = _markers(ax)
    assert len(markers) == 2
    for marker, value, along in zip(markers, [3.0, 1.0], pos, strict=True):
        expected = [value, along] if horizontal else [along, value]
        assert_allclose(marker.get_xydata(), [expected], rtol=1e-12)
    assert sorted(t.get_text() for t in ax.texts) == ["A", "C"]


@pytest.mark.thread_unsafe(reason="Uses matplotlib")
@pytest.mark.matplotlib
@pytest.mark.parametrize("striped", [False, True])
@pytest.mark.parametrize("horizontal", [True, False])
def test_dot_plot_striped(horizontal, striped, close_figures):
    nrows = 5
    fig, ax = plt.subplots()
    dot_plot(np.arange(nrows), striped=striped, ax=ax, horizontal=horizontal)
    stripes = [
        c
        for c in ax.collections
        if np.allclose(c.get_facecolor()[0], to_rgba("lightgrey"))
    ]
    if not striped:
        assert stripes == []
        return
    # Every other row, starting with the first, is shaded over the full
    # width of the axes and the height of its row.
    pos = _row_positions(nrows, horizontal)
    assert len(stripes) == 3
    axis = 1 if horizontal else 0
    for stripe, k in zip(stripes, [0, 2, 4], strict=True):
        verts = stripe.get_paths()[0].vertices
        # atol: the lower edge of the last row of a horizontal plot is 0
        assert_allclose(
            [verts[:, axis].min(), verts[:, axis].max()],
            [pos[k] - 0.1, pos[k] + 0.1],
            rtol=1e-12,
            atol=1e-15,
        )
        assert_allclose(
            [verts[:, 1 - axis].min(), verts[:, 1 - axis].max()], [0, 1], atol=1e-15
        )


@pytest.mark.thread_unsafe(reason="Uses matplotlib")
@pytest.mark.matplotlib
def test_invalid_show_names_raises(close_figures):
    points = range(5)
    with pytest.raises(ValueError, match="show_names"):
        dot_plot(points, show_names="not-a-side")
