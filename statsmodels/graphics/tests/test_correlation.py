import warnings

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
