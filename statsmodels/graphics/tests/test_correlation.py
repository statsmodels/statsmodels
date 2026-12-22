import warnings

import numpy as np
from numpy.testing import assert_allclose
import pytest

from statsmodels.datasets import randhie
from statsmodels.graphics.correlation import plot_corr, plot_corr_grid

try:
    import matplotlib.pyplot as plt
except ImportError:
    pass

NAMES = ["a", "b", "c", "d"]


def _corr(seed, nvars=4, nobs=60):
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((nobs, nvars))
    # make the variables dependent so that the matrix is not the identity
    x[:, 1:] += 0.7 * x[:, :-1]
    return np.corrcoef(x.T)


def _tick_labels(ax, axis):
    ax.figure.canvas.draw()
    labels = ax.get_xticklabels() if axis == "x" else ax.get_yticklabels()
    return [t.get_text() for t in labels]


@pytest.mark.thread_unsafe(reason="Uses matplotlib")
@pytest.mark.matplotlib
def test_plot_corr(close_figures):
    hie_data = randhie.load_pandas()
    corr_matrix = np.corrcoef(hie_data.data.values.T)

    plot_corr(corr_matrix, xnames=hie_data.names)

    plot_corr(corr_matrix, xnames=[], ynames=hie_data.names)

    plot_corr(corr_matrix, normcolor=True, title="", cmap="jet")


@pytest.mark.thread_unsafe(reason="Uses matplotlib")
@pytest.mark.matplotlib
def test_plot_corr_image(close_figures):
    corr = _corr(0)
    fig = plot_corr(corr)

    # the image and the colorbar
    assert len(fig.axes) == 2
    ax = fig.axes[0]
    assert len(ax.images) == 1
    image = ax.images[0]
    assert_allclose(np.asarray(image.get_array()), corr)
    assert_allclose(image.get_extent(), (0, 4, 0, 4))
    assert ax.get_title() == "Correlation Matrix"
    assert image.get_cmap().name == "RdYlBu_r"


@pytest.mark.thread_unsafe(reason="Uses matplotlib")
@pytest.mark.matplotlib
@pytest.mark.parametrize(
    "normcolor, expected",
    [
        (False, None),
        (True, (-1.0, 1.0)),
        ((-0.5, 0.75), (-0.5, 0.75)),
        ((0.0, 2.0), (0.0, 2.0)),
    ],
    ids=["False", "True", "tuple", "tuple_above_one"],
)
def test_plot_corr_normcolor(close_figures, normcolor, expected):
    corr = _corr(1)
    fig = plot_corr(corr, normcolor=normcolor)
    image = fig.axes[0].images[0]
    if expected is None:
        # the colour range is the range of the matrix
        expected = (corr.min(), corr.max())
    assert_allclose(image.get_clim(), expected)
    # the colorbar axes show the same range
    assert_allclose(fig.axes[1].get_ylim(), expected)


@pytest.mark.thread_unsafe(reason="Uses matplotlib")
@pytest.mark.matplotlib
@pytest.mark.parametrize("cmap", ["jet", "RdYlBu"])
def test_plot_corr_cmap(close_figures, cmap):
    fig = plot_corr(_corr(2), cmap=cmap)
    assert fig.axes[0].images[0].get_cmap().name == cmap


@pytest.mark.thread_unsafe(reason="Uses matplotlib")
@pytest.mark.matplotlib
@pytest.mark.parametrize(
    "xnames, ynames, expected_x, expected_y",
    [
        (NAMES, None, NAMES, NAMES[::-1]),
        (NAMES, list("wxyz"), NAMES, list("zyxw")),
        ([], NAMES, [], NAMES[::-1]),
        (NAMES, [], NAMES, []),
        ([], [], [], []),
    ],
    ids=["ynames_from_xnames", "both", "no_xnames", "no_ynames", "none"],
)
def test_plot_corr_names(close_figures, xnames, ynames, expected_x, expected_y):
    fig = plot_corr(_corr(3), xnames=xnames, ynames=ynames)
    ax = fig.axes[0]
    assert _tick_labels(ax, "x") == expected_x
    # the first row of the matrix is at the top of the plot
    assert _tick_labels(ax, "y") == expected_y
    if expected_x:
        # one label at the centre of each cell
        assert_allclose(ax.get_xticks(), np.arange(4) + 0.5)
        # the minor ticks are at the cell boundaries (grid lines)
        assert_allclose(ax.get_xticks(minor=True), [1.0, 2.0, 3.0])
    else:
        assert len(ax.get_xticks()) == 0
    if expected_y:
        assert_allclose(ax.get_yticks(), np.arange(4) + 0.5)
        assert_allclose(ax.get_yticks(minor=True), [1.0, 2.0, 3.0])
    else:
        assert len(ax.get_yticks()) == 0


@pytest.mark.thread_unsafe(reason="Uses matplotlib")
@pytest.mark.matplotlib
@pytest.mark.parametrize(
    "title, expected",
    [(None, "Correlation Matrix"), ("", ""), ("My correlations", "My correlations")],
    ids=["default", "empty", "custom"],
)
def test_plot_corr_title(close_figures, title, expected):
    fig = plot_corr(_corr(4), title=title)
    assert fig.axes[0].get_title() == expected


@pytest.mark.thread_unsafe(reason="Uses matplotlib")
@pytest.mark.matplotlib
def test_plot_corr_existing_axes(close_figures):
    # With an axes the plot is drawn there and no colorbar is created
    corr = _corr(5)
    fig0, ax = plt.subplots()
    fig = plot_corr(corr, ax=ax, xnames=NAMES)
    assert fig is fig0
    assert len(fig.axes) == 1
    assert_allclose(np.asarray(ax.images[0].get_array()), corr)
    assert _tick_labels(ax, "x") == NAMES


@pytest.mark.thread_unsafe(reason="Uses matplotlib")
@pytest.mark.matplotlib
@pytest.mark.filterwarnings(
    "ignore:This figure includes Axes that are not compatible:UserWarning"
)
def test_plot_corr_imagegrid_axes(close_figures):
    # Axes of an ImageGrid are not plain subplots
    from mpl_toolkits.axes_grid1 import ImageGrid

    corr = _corr(6)
    fig = plt.figure()
    grid = ImageGrid(fig, 111, nrows_ncols=(1, 2))
    plot_corr(corr, ax=grid[0], xnames=NAMES)
    ax = grid[0]
    assert_allclose(np.asarray(ax.images[0].get_array()), corr)
    # white grid lines on the cell boundaries
    ticks = ax.xaxis.get_minor_ticks()
    assert_allclose(ax.get_xticks(minor=True), [1.0, 2.0, 3.0])
    assert all(t.gridline.get_visible() for t in ticks[:3])


@pytest.mark.thread_unsafe(reason="Uses matplotlib")
@pytest.mark.matplotlib
@pytest.mark.parametrize(
    "nplots, ncols, geometry",
    [
        (1, None, (1, 1)),
        (2, None, (1, 2)),
        (3, None, (1, 3)),
        (4, None, (2, 2)),
        (5, None, (2, 3)),
        (8, None, (2, 4)),
        (9, None, (3, 3)),
        (5, 2, (3, 2)),
        (6, 4, (2, 4)),
        (4, 1, (4, 1)),
    ],
)
def test_plot_corr_grid_layout(close_figures, nplots, ncols, geometry):
    corrs = [_corr(10 + i) for i in range(nplots)]
    fig = plot_corr_grid(corrs, ncols=ncols, normcolor=True)

    # The panels, then the colorbar
    assert len(fig.axes) == nplots + 1
    for ax, corr in zip(fig.axes[:-1], corrs, strict=True):
        gridspec = ax.get_subplotspec().get_gridspec()
        assert gridspec.get_geometry() == geometry
        assert_allclose(np.asarray(ax.images[0].get_array()), corr)
    # panels are filled row by row
    positions = [
        (ax.get_subplotspec().rowspan.start, ax.get_subplotspec().colspan.start)
        for ax in fig.axes[:-1]
    ]
    assert positions == [divmod(i, geometry[1]) for i in range(nplots)]


@pytest.mark.thread_unsafe(reason="Uses matplotlib")
@pytest.mark.matplotlib
@pytest.mark.parametrize("titles", [None, "", ["t0", "t1", "t2", "t3", "t4", "t5"]])
def test_plot_corr_grid_titles_and_labels(close_figures, titles):
    nplots = 6
    corrs = [_corr(20 + i) for i in range(nplots)]
    fig = plot_corr_grid(
        corrs, titles=titles, ncols=3, xnames=NAMES, normcolor=True
    )

    for i, ax in enumerate(fig.axes[:-1]):
        expected_title = "" if not titles else titles[i]
        assert ax.get_title() == expected_title
        row, col = divmod(i, 3)
        # names only on the bottom row and the left column, and the y names
        # default to the x names
        assert _tick_labels(ax, "x") == (NAMES if row == 1 else [])
        assert _tick_labels(ax, "y") == (NAMES[::-1] if col == 0 else [])


@pytest.mark.thread_unsafe(reason="Uses matplotlib")
@pytest.mark.matplotlib
def test_plot_corr_grid_ynames(close_figures):
    corrs = [_corr(30 + i) for i in range(4)]
    fig = plot_corr_grid(
        corrs, xnames=NAMES, ynames=list("wxyz"), normcolor=True
    )
    # 2 x 2 grid
    assert _tick_labels(fig.axes[0], "y") == list("zyxw")
    assert _tick_labels(fig.axes[1], "y") == []
    assert _tick_labels(fig.axes[2], "x") == NAMES
    assert _tick_labels(fig.axes[2], "y") == list("zyxw")
    assert _tick_labels(fig.axes[3], "x") == NAMES


@pytest.mark.thread_unsafe(reason="Uses matplotlib")
@pytest.mark.matplotlib
@pytest.mark.parametrize(
    "normcolor, expected",
    [(True, (-1.0, 1.0)), ((-0.5, 0.75), (-0.5, 0.75))],
    ids=["True", "tuple"],
)
def test_plot_corr_grid_normcolor(close_figures, normcolor, expected):
    corrs = [_corr(40 + i) for i in range(3)]
    fig = plot_corr_grid(corrs, normcolor=normcolor, cmap="jet")
    for ax in fig.axes[:-1]:
        assert_allclose(ax.images[0].get_clim(), expected)
        assert ax.images[0].get_cmap().name == "jet"
    # the colorbar
    assert_allclose(fig.axes[-1].get_ylim(), expected)


@pytest.mark.thread_unsafe(reason="Uses matplotlib")
@pytest.mark.matplotlib
def test_plot_corr_grid_existing_figure(close_figures):
    fig0 = plt.figure()
    fig = plot_corr_grid([_corr(50), _corr(51)], fig=fig0, normcolor=True)
    assert fig is fig0
    assert len(fig.axes) == 3


@pytest.mark.thread_unsafe(reason="Uses matplotlib")
@pytest.mark.matplotlib
def test_plot_corr_grid(close_figures):
    hie_data = randhie.load_pandas()
    corr_matrix = np.corrcoef(hie_data.data.values.T)

    plot_corr_grid([corr_matrix] * 2, xnames=hie_data.names)

    plot_corr_grid([corr_matrix] * 5, xnames=[], ynames=hie_data.names)

    plot_corr_grid([corr_matrix] * 3, normcolor=True, titles="", cmap="jet")


@pytest.mark.thread_unsafe(reason="Uses matplotlib")
@pytest.mark.matplotlib
@pytest.mark.parametrize(
    "nplots, ncols",
    [(1, None), (1, 1), (3, 1), (4, 2), (6, 3), (2, 2)],
)
def test_plot_corr_grid_names_left_column(close_figures, nplots, ncols):
    # The names of the variables are on the vertical axis of every panel in
    # the left column, also if there is only one column, and on the
    # horizontal axis of the bottom panels
    names = ["a", "b", "c", "d"]
    rng = np.random.default_rng(0)
    corrs = [np.corrcoef(rng.standard_normal((50, 4)).T) for _ in range(nplots)]
    fig = plot_corr_grid(corrs, ncols=ncols, xnames=names, normcolor=True)

    panels = fig.axes[:-1]
    geometry = panels[0].get_subplotspec().get_gridspec().get_geometry()
    nrows, ncolumns = geometry
    assert len(panels) == nplots
    fig.canvas.draw()
    for i, ax in enumerate(panels):
        row, col = divmod(i, ncolumns)
        ylabels = [t.get_text() for t in ax.get_yticklabels()]
        assert ylabels == (names[::-1] if col == 0 else [])
        xlabels = [t.get_text() for t in ax.get_xticklabels()]
        assert xlabels == (names if row == nrows - 1 else [])


@pytest.mark.thread_unsafe(reason="Uses matplotlib")
@pytest.mark.matplotlib
@pytest.mark.parametrize(
    "nplots, ncols", [(5, None), (7, 3), (8, 3), (5, 4), (2, 3)]
)
def test_plot_corr_grid_names_bottom_panels(close_figures, nplots, ncols):
    # The names of the variables are on the horizontal axis of every panel
    # that has no panel below it, also if the last row is not full
    names = ["a", "b", "c", "d"]
    rng = np.random.default_rng(1)
    corrs = [np.corrcoef(rng.standard_normal((50, 4)).T) for _ in range(nplots)]
    fig = plot_corr_grid(corrs, ncols=ncols, xnames=names, normcolor=True)

    panels = fig.axes[:-1]
    assert len(panels) == nplots
    positions = [
        (ax.get_subplotspec().rowspan.start, ax.get_subplotspec().colspan.start)
        for ax in panels
    ]
    fig.canvas.draw()
    for ax, (row, col) in zip(panels, positions, strict=True):
        has_panel_below = (row + 1, col) in positions
        xlabels = [t.get_text() for t in ax.get_xticklabels()]
        assert xlabels == ([] if has_panel_below else names)


@pytest.mark.thread_unsafe(reason="Uses matplotlib")
@pytest.mark.matplotlib
@pytest.mark.parametrize("kind", ["generator", "tuple", "dict_values", "array"])
def test_plot_corr_grid_iterable(close_figures, kind):
    # dcorrs is documented as a list or iterable of arrays
    from numpy.testing import assert_allclose

    rng = np.random.default_rng(2)
    corrs = [np.corrcoef(rng.standard_normal((50, 3)).T) for _ in range(5)]
    if kind == "generator":
        arg = (c for c in corrs)
    elif kind == "tuple":
        arg = tuple(corrs)
    elif kind == "dict_values":
        arg = dict(enumerate(corrs)).values()
    else:
        arg = np.array(corrs)
    fig = plot_corr_grid(arg, titles=list("ABCDE"), normcolor=True)

    panels = fig.axes[:-1]
    assert len(panels) == 5
    for ax, corr, title in zip(panels, corrs, "ABCDE", strict=True):
        assert_allclose(np.asarray(ax.images[0].get_array()), corr)
        assert ax.get_title() == title


@pytest.mark.thread_unsafe(reason="Uses matplotlib")
@pytest.mark.matplotlib
@pytest.mark.parametrize("kind", ["scaled", "diagonal"])
def test_plot_corr_grid_different_ranges_warns(close_figures, kind):
    # The colorbar is that of the first panel, so it is wrong for the other
    # panels if the matrices have different ranges
    from numpy.testing import assert_allclose

    rng = np.random.default_rng(3)
    x = rng.standard_normal((50, 4))
    x[:, 1:] += 0.7 * x[:, :-1]
    corr0 = np.corrcoef(x.T)
    if kind == "scaled":
        # a different smallest value (and the same largest value)
        corr1 = 0.3 * corr0 + 0.7 * np.eye(4)
    else:
        # the same smallest value and a different largest value
        corr1 = corr0.copy()
        np.fill_diagonal(corr1, 0.9)
    corrs = [corr0, corr1]
    lower = float(min(c.min() for c in corrs))
    upper = float(max(c.max() for c in corrs))
    # the ranges of the panels differ from each other
    assert (corr0.min(), corr0.max()) != (corr1.min(), corr1.max())

    with pytest.warns(FutureWarning, match="normcolor=False") as record:
        fig = plot_corr_grid(corrs)
    assert record[0].filename == __file__
    message = str(record[0].message)
    assert "after statsmodels 0.18 is released" in message.lower()
    assert f"normcolor=({lower}, {upper})" in message
    # the output is unchanged: each panel has the range of its own matrix
    for ax, corr in zip(fig.axes[:2], corrs, strict=True):
        assert_allclose(ax.images[0].get_clim(), (corr.min(), corr.max()))

    # with the limits of the message all panels and the colorbar agree
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        fig = plot_corr_grid(corrs, normcolor=(lower, upper))
    for ax in fig.axes[:2]:
        assert_allclose(ax.images[0].get_clim(), (lower, upper))
    assert_allclose(fig.axes[-1].get_ylim(), (lower, upper))


@pytest.mark.thread_unsafe(reason="Uses matplotlib")
@pytest.mark.matplotlib
@pytest.mark.parametrize(
    "case", ["identical", "same_range", "single", "true", "tuple"]
)
def test_plot_corr_grid_same_range_no_warning(close_figures, case):
    rng = np.random.default_rng(4)
    x = rng.standard_normal((50, 4))
    x[:, 1:] += 0.7 * x[:, :-1]
    corr = np.corrcoef(x.T)
    # a different matrix with the same smallest and largest value
    perm = np.array([1, 0, 2, 3])
    other = corr[np.ix_(perm, perm)]
    kwds = {}
    if case == "identical":
        corrs = [corr, corr]
    elif case == "same_range":
        corrs = [corr, other]
    elif case == "single":
        corrs = [corr]
    else:
        corrs = [corr, 0.3 * corr + 0.7 * np.eye(4)]
        kwds = {"normcolor": True if case == "true" else (-1.0, 1.0)}
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        plot_corr_grid(corrs, **kwds)
