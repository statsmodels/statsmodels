import numpy as np
from numpy.testing import assert_allclose
import pandas as pd
import pytest

from statsmodels.graphics.dotplots import dot_plot

try:
    import matplotlib.pyplot as plt
except ImportError:
    pass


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
def test_invalid_show_names_raises(close_figures):
    points = range(5)
    with pytest.raises(ValueError, match="show_names"):
        dot_plot(points, show_names="not-a-side")
