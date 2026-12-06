import numpy as np
import pytest

from statsmodels.datasets import randhie
from statsmodels.graphics.correlation import plot_corr, plot_corr_grid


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
    fig = plot_corr_grid(corrs, ncols=ncols, xnames=names)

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
    fig = plot_corr_grid(corrs, ncols=ncols, xnames=names)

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
    fig = plot_corr_grid(arg, titles=list("ABCDE"))

    panels = fig.axes[:-1]
    assert len(panels) == 5
    for ax, corr, title in zip(panels, corrs, "ABCDE", strict=True):
        assert_allclose(np.asarray(ax.images[0].get_array()), corr)
        assert ax.get_title() == title
