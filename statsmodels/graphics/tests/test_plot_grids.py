import numpy as np
from numpy.testing import assert_allclose
import pandas as pd
import pytest
from scipy import stats

from statsmodels.graphics.plot_grids import scatter_ellipse

try:
    import matplotlib.colors as mcolors
except ImportError:
    pass


def _data(seed, nobs=200, nvars=3):
    # correlated, with different means and scales
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((nobs, nvars))
    x[:, 1] += 0.8 * x[:, 0]
    x[:, 2] -= 0.5 * x[:, 1]
    return x * np.array([1.0, 2.0, 0.5])[:nvars] + np.array([1.0, -2.0, 3.0])[:nvars]


def _pairs(nvars):
    # the order in which scatter_ellipse creates the panels
    return [(i, j) for i in range(1, nvars) for j in range(i)]


@pytest.mark.thread_unsafe(reason="Uses matplotlib")
@pytest.mark.matplotlib
def test_scatter_ellipse_matches_covariance(close_figures):
    from matplotlib.patches import Ellipse

    rng = np.random.default_rng(0)
    nobs = 300
    x1 = rng.normal(size=nobs)
    x2 = 0.7 * x1 + rng.normal(scale=0.6, size=nobs)
    data = np.column_stack([x1, x2])

    level = 0.9
    fig = scatter_ellipse(data, level=level)
    assert len(fig.axes) == 1
    ax = fig.axes[0]

    ellipses = ax.findobj(Ellipse)
    assert len(ellipses) == 1
    ell = ellipses[0]

    # independently recompute the confidence ellipse from the data's own
    # mean/covariance: eigen-decomposition of the covariance matrix, scaled
    # by the chi-squared quantile -- the textbook definition of a confidence
    # ellipse also used internally by plot_grids._make_ellipse.
    mean = data.mean(0)
    cov = np.cov(data, rowvar=0)
    v, w = np.linalg.eigh(cov)
    u = w[0] / np.linalg.norm(w[0])
    angle = 180 * np.arctan(u[1] / u[0]) / np.pi
    width_height = 2 * np.sqrt(v * stats.chi2.ppf(level, 2))

    assert_allclose(ell.center, mean[:2])
    assert_allclose(ell.width, width_height[0])
    assert_allclose(ell.height, width_height[1])
    assert_allclose(ell.angle, 180 + angle)


@pytest.mark.thread_unsafe(reason="Uses matplotlib")
@pytest.mark.matplotlib
@pytest.mark.parametrize("rho", [0.8, -0.8, 0.0])
@pytest.mark.parametrize("level", [0.5, 0.9, 0.99])
def test_scatter_ellipse_geometry(close_figures, rho, level):
    # The ellipse is the set {z: (z - m)' C^{-1} (z - m) = chi2_ppf(level, 2)}
    # with the sample mean m and covariance C. Its axes are the eigenvectors
    # of C, and the squared half-lengths are the eigenvalues times chi2_ppf.
    from matplotlib.patches import Ellipse

    rng = np.random.default_rng(12)
    nobs = 400
    x1 = 2.0 * rng.standard_normal(nobs) + 1.0
    x2 = 3.0 + rho * x1 + rng.standard_normal(nobs)
    data = np.column_stack([x1, x2])

    fig = scatter_ellipse(data, level=level)
    ell = fig.axes[0].findobj(Ellipse)[0]

    mean = data.mean(0)
    cov = np.cov(data.T)
    quantile = stats.chi2.ppf(level, 2)
    assert_allclose(ell.center, mean)

    theta = np.deg2rad(ell.angle)
    for length, direction in (
        (ell.width, [np.cos(theta), np.sin(theta)]),
        (ell.height, [-np.sin(theta), np.cos(theta)]),
    ):
        direction = np.array(direction)
        eigenvalue = (length / 2) ** 2 / quantile
        # direction is an eigenvector of the covariance with this eigenvalue
        assert_allclose(
            cov @ direction, eigenvalue * direction, rtol=1e-6, atol=1e-10
        )


@pytest.mark.thread_unsafe(reason="Uses matplotlib")
@pytest.mark.matplotlib
def test_scatter_ellipse_data_and_labels(close_figures):
    from matplotlib.patches import Ellipse

    data = _data(2)
    levels = [0.5, 0.9]
    fig = scatter_ellipse(data, level=levels, varnames=["u", "v", "w"])
    pairs = _pairs(3)
    assert len(fig.axes) == len(pairs)

    mean = data.mean(0)
    cov = np.cov(data.T)
    corr = np.corrcoef(data.T)
    for ax, (i, j) in zip(fig.axes, pairs, strict=True):
        # the scatter shows variable j on the x axis and i on the y axis
        line = ax.lines[0]
        assert_allclose(line.get_xydata(), data[:, [j, i]])
        # one ellipse per level, centred at the means of the pair; width and
        # height scale with the square root of the chi-squared quantile
        ellipses = ax.findobj(Ellipse)
        assert len(ellipses) == len(levels)
        idx = [j, i]
        eigenvalues = np.linalg.eigvalsh(cov[np.ix_(idx, idx)])
        for ell, level in zip(ellipses, levels, strict=True):
            assert_allclose(ell.center, mean[idx])
            expected = 2 * np.sqrt(eigenvalues * stats.chi2.ppf(level, 2))
            assert_allclose([ell.width, ell.height], expected)
        # the correlation is written in the panel
        assert len(ax.texts) == 1
        assert ax.texts[0].get_text() == f"$\\rho={corr[i, j]:0.2f}$"

    # y labels only in the first column, x labels only in the last row
    names = ["u", "v", "w"]
    assert fig.axes[0].get_ylabel() == "v"
    assert fig.axes[1].get_ylabel() == "w"
    assert fig.axes[2].get_ylabel() == ""
    assert fig.axes[0].get_xlabel() == ""
    assert fig.axes[1].get_xlabel() == names[0]
    assert fig.axes[2].get_xlabel() == names[1]


@pytest.mark.thread_unsafe(reason="Uses matplotlib")
@pytest.mark.matplotlib
def test_scatter_ellipse_default_names_and_titles(close_figures):
    fig = scatter_ellipse(_data(3), add_titles=True)
    assert [ax.get_title() for ax in fig.axes] == [
        "var1-var0",
        "var2-var0",
        "var2-var1",
    ]
    assert fig.axes[0].get_ylabel() == "var1"
    assert fig.axes[1].get_ylabel() == "var2"
    assert fig.axes[1].get_xlabel() == "var0"
    assert fig.axes[2].get_xlabel() == "var1"
    # no titles by default
    fig = scatter_ellipse(_data(3))
    assert all(ax.get_title() == "" for ax in fig.axes)


@pytest.mark.thread_unsafe(reason="Uses matplotlib")
@pytest.mark.matplotlib
@pytest.mark.parametrize("kind", ["list", "dataframe"])
def test_scatter_ellipse_input_types(close_figures, kind):
    data = _data(4)
    if kind == "list":
        inp = data.tolist()
        names = None
    else:
        inp = pd.DataFrame(data, columns=["p", "q", "r"])
        names = inp.columns
    fig = scatter_ellipse(inp, varnames=names)
    for ax, (i, j) in zip(fig.axes, _pairs(3), strict=True):
        assert_allclose(ax.lines[0].get_xydata(), data[:, [j, i]])
    if kind == "dataframe":
        assert fig.axes[0].get_ylabel() == "q"
        assert fig.axes[2].get_xlabel() == "q"


@pytest.mark.thread_unsafe(reason="Uses matplotlib")
@pytest.mark.matplotlib
@pytest.mark.parametrize("keep_ticks", [False, True])
def test_scatter_ellipse_ticks(close_figures, keep_ticks):
    fig = scatter_ellipse(_data(5), keep_ticks=keep_ticks)
    # layout (rows x columns):  (1, 0)   -
    #                           (2, 0)  (2, 1)
    ax10, ax20, ax21 = fig.axes
    fig.canvas.draw()

    # last row: x ticks in all cases, formatted with one decimal
    for ax in (ax20, ax21):
        ticks = ax.get_xticks()
        assert 1 < len(ticks) <= 5
        labels = [t.get_text() for t in ax.get_xticklabels()]
        assert labels == [f"{t: 3.1f}" for t in ticks]
    # first column: y ticks in all cases
    for ax in (ax10, ax20):
        assert 1 < len(ax.get_yticks()) <= 5
    if keep_ticks:
        assert 1 < len(ax10.get_xticks()) <= 5
        assert 1 < len(ax21.get_yticks()) <= 5
        labels = [t.get_text() for t in ax21.get_yticklabels()]
        assert labels == [f"{t: 3.1f}" for t in ax21.get_yticks()]
    else:
        # not in the last row: no x ticks; not in the first column: no y ticks
        assert len(ax10.get_xticks()) == 0
        assert len(ax21.get_yticks()) == 0


@pytest.mark.thread_unsafe(reason="Uses matplotlib")
@pytest.mark.matplotlib
@pytest.mark.parametrize(
    "plot_kwds, expected",
    [
        (None, dict(marker=".", color="k", alpha=0.5)),
        (
            dict(marker="x", color="r", alpha=0.25),
            dict(marker="x", color="r", alpha=0.25),
        ),
        (dict(color="b"), dict(marker=".", color="b", alpha=0.5)),
    ],
    ids=["default", "all", "color"],
)
def test_scatter_ellipse_plot_kwds(close_figures, plot_kwds, expected):
    fig = scatter_ellipse(_data(6), plot_kwds=plot_kwds)
    for ax in fig.axes:
        line = ax.lines[0]
        assert line.get_marker() == expected["marker"]
        assert line.get_linestyle() == "None"
        assert_allclose(
            mcolors.to_rgb(line.get_color()), mcolors.to_rgb(expected["color"])
        )
        assert_allclose(line.get_alpha(), expected["alpha"])


@pytest.mark.thread_unsafe(reason="Uses matplotlib")
@pytest.mark.matplotlib
@pytest.mark.parametrize("color", [None, "r"], ids=["default", "red"])
def test_scatter_ellipse_ell_kwds_color(close_figures, color):
    from matplotlib.patches import Ellipse

    ell_kwds = None if color is None else dict(color=color)
    fig = scatter_ellipse(_data(7), ell_kwds=ell_kwds)
    expected = mcolors.to_rgba("k" if color is None else color, alpha=0.5)
    for ax in fig.axes:
        for ell in ax.findobj(Ellipse):
            # the edge only, the ellipse is not filled; drawn with alpha 0.5
            assert_allclose(ell.get_edgecolor(), expected)
            assert ell.get_facecolor()[3] == 0.0


@pytest.mark.thread_unsafe(reason="Uses matplotlib")
@pytest.mark.matplotlib
@pytest.mark.parametrize(
    "case",
    [
        "positive",
        "negative",
        "moderate_negative_low_mean",
        "mild_negative_low_mean",
        "moderate_positive_high_mean",
        "weak_high_mean",
        "weak_low_mean",
    ],
)
def test_scatter_ellipse_rho_text_position(close_figures, case):
    # The correlation is written in the lower left corner when the points
    # run from the upper left to the lower right or are uncorrelated and
    # centred above 40% of the y range, otherwise below the top.
    rng = np.random.default_rng(8)
    nobs = 300
    x = rng.standard_normal(nobs)
    if case == "positive":
        y = 0.9 * x + 0.3 * rng.standard_normal(nobs)
        low = False
    elif case == "negative":
        y = -0.9 * x + 0.3 * rng.standard_normal(nobs)
        low = True
    elif case == "moderate_negative_low_mean":
        # right skewed, so that the mean is in the lower part of the range,
        # with a correlation between -0.5 and -0.25
        y = rng.exponential(size=nobs) ** 2 - 1.5 * x
        low = True
    elif case == "mild_negative_low_mean":
        # right skewed, with a correlation between -0.25 and -0.1
        y = rng.exponential(size=nobs) ** 2 - 0.8 * x
        low = False
    elif case == "moderate_positive_high_mean":
        # a correlation between 0.25 and 0.5
        y = 0.4 * x + rng.standard_normal(nobs)
        low = False
    elif case == "weak_high_mean":
        y = rng.standard_normal(nobs)
        low = True
    else:
        # right skewed: the mean is in the lower part of the range
        y = rng.exponential(size=nobs) ** 2
        x = rng.standard_normal(nobs)
        low = False
    data = np.column_stack([x, y])
    fig = scatter_ellipse(data)
    ax = fig.axes[0]
    rho = np.corrcoef(data.T)[0, 1]
    if case.startswith("weak"):
        assert abs(rho) < 0.25
    if case.startswith("moderate_negative"):
        assert -0.5 < rho < -0.25
    if case.startswith("mild"):
        assert -0.25 < rho < -0.1
    if case.startswith("moderate_positive"):
        assert 0.25 < rho < 0.5
    text = ax.texts[0]
    assert text.get_text() == f"$\\rho={rho:0.2f}$"
    xlim = ax.get_xlim()
    ylim = ax.get_ylim()
    if case.endswith("low_mean"):
        # the mean of y is below 40% of the range of the y axis
        assert (y.mean() - ylim[0]) / (ylim[1] - ylim[0]) < 0.4
    if case.endswith("high_mean"):
        assert (y.mean() - ylim[0]) / (ylim[1] - ylim[0]) > 0.4
    xpos, ypos = text.get_position()
    assert_allclose((xpos - xlim[0]) / (xlim[1] - xlim[0]), 0.1)
    frac = (ypos - ylim[0]) / (ylim[1] - ylim[0])
    assert_allclose(frac, 0.1 if low else 0.8)


@pytest.mark.thread_unsafe(reason="Uses matplotlib")
@pytest.mark.matplotlib
def test_scatter_ellipse_multiple_variables_and_levels(close_figures):
    from matplotlib.patches import Ellipse

    rng = np.random.default_rng(1)
    nobs = 100
    data = rng.normal(size=(nobs, 3))
    varnames = ["a", "b", "c"]

    fig = scatter_ellipse(
        data,
        level=[0.5, 0.9],
        varnames=varnames,
        add_titles=True,
        keep_ticks=True,
    )
    # nvars=3 -> only the (nvars - 1) * nvars / 2 = 3 lower-triangular
    # variable pairs are plotted: (b,a), (c,a), (c,b)
    assert len(fig.axes) == 3
    # subplots are added in row-major order over (i, j) with j < i, so the
    # first one is for the (b, a) pair
    assert fig.axes[0].get_title() == "b-a"

    for ax in fig.axes:
        # two confidence levels were requested, so each pair gets 2 ellipses
        ellipses = ax.findobj(Ellipse)
        assert len(ellipses) == 2


STYLE_NAMES = {"-": ("-", "solid"), "--": ("--", "dashed"), ":": (":", "dotted")}


@pytest.mark.thread_unsafe(reason="Uses matplotlib")
@pytest.mark.matplotlib
@pytest.mark.parametrize(
    "ell_kwds, linewidth, linestyle, edge, face",
    [
        (dict(linewidth=3), 3.0, "-", ("k", 0.5), None),
        (dict(lw=3, ls="--"), 3.0, "--", ("k", 0.5), None),
        (dict(color="r", ls=":"), 1.5, ":", ("r", 0.5), None),
        (dict(alpha=0.25), 1.5, "-", ("k", 0.25), None),
        (dict(ec="r"), 1.5, "-", ("r", 0.5), None),
        (dict(edgecolor="g", fc="b"), 1.5, "-", ("g", 0.5), ("b", 0.5)),
    ],
    ids=["linewidth", "lw_ls", "color_ls", "alpha", "ec_alias", "face"],
)
def test_scatter_ellipse_ell_kwds(
    close_figures, ell_kwds, linewidth, linestyle, edge, face
):
    # Any property of the ellipse patch can be set with ell_kwds
    import matplotlib.colors as mcolors
    from matplotlib.patches import Ellipse

    rng = np.random.default_rng(3)
    data = rng.standard_normal((100, 3))
    fig = scatter_ellipse(data, ell_kwds=ell_kwds)
    for ax in fig.axes:
        ellipses = ax.findobj(Ellipse)
        assert len(ellipses) == 1
        ell = ellipses[0]
        assert_allclose(ell.get_linewidth(), linewidth)
        # matplotlib stores a style under its short or its long name
        assert ell.get_linestyle() in STYLE_NAMES[linestyle]
        assert_allclose(ell.get_edgecolor(), mcolors.to_rgba(*edge))
        if face is None:
            # not filled
            assert ell.get_facecolor()[3] == 0.0
        else:
            assert_allclose(ell.get_facecolor(), mcolors.to_rgba(*face))
