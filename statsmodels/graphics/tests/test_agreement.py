import warnings

import numpy as np
from numpy.testing import assert_allclose
import pandas as pd
import pytest

from statsmodels import option_context
from statsmodels.graphics.agreement import mean_diff_plot
from statsmodels.tools.sm_exceptions import LabelMatchingWarning


@pytest.mark.thread_unsafe(reason="Uses matplotlib")
@pytest.mark.matplotlib
def test_mean_diff_plot(close_figures):
    import matplotlib.pyplot as plt

    # Seed the random number generator.
    # This ensures that the results below are reproducible.
    rs = np.random.RandomState(11111)
    m1 = rs.random(20)
    m2 = rs.random(20)
    fig = plt.figure()
    ax = fig.add_subplot(111)

    # basic test.
    mean_diff_plot(m1, m2, ax=ax)

    # Test with pandas Series.
    p1 = pd.Series(m1)
    p2 = pd.Series(m2)
    mean_diff_plot(p1, p2)

    # Test plotting on assigned axis.
    fig, ax = plt.subplots(2)
    mean_diff_plot(m1, m2, ax=ax[0])

    # Test the setting of limits of agreement.
    mean_diff_plot(m1, m2, sd_limit=0)

    # Test asethetic controls.
    mean_diff_plot(m1, m2, scatter_kwds={"color": "green", "s": 10})

    mean_diff_plot(m1, m2, mean_line_kwds={"color": "green", "lw": 5})

    mean_diff_plot(m1, m2, limit_lines_kwds={"color": "green", "lw": 5, "ls": "dotted"})


@pytest.fixture
def measurements():
    rng = np.random.default_rng(20261211)
    m1 = rng.normal(10.0, 2.0, size=30)
    m2 = m1 + rng.normal(0.5, 1.0, size=30)
    return m1, m2


@pytest.mark.thread_unsafe(reason="Uses matplotlib")
@pytest.mark.matplotlib
@pytest.mark.parametrize("use_series", [False, True])
@pytest.mark.parametrize("sd_limit", [1.96, 1, 2.5, 0])
def test_mean_diff_plot_values(close_figures, measurements, sd_limit, use_series):
    import matplotlib.pyplot as plt

    m1, m2 = measurements
    diffs = m1 - m2
    mean_diff = diffs.mean()
    std_diff = diffs.std()
    if use_series:
        fig = mean_diff_plot(pd.Series(m1), pd.Series(m2), sd_limit=sd_limit)
    else:
        fig = mean_diff_plot(m1, m2, sd_limit=sd_limit)
    ax = fig.axes[0]
    # Tukey mean-difference plot: the mean of the two measures against
    # their difference
    offsets = ax.collections[0].get_offsets()
    assert_allclose(offsets[:, 0], (m1 + m2) / 2, rtol=1e-12)
    assert_allclose(offsets[:, 1], diffs, rtol=1e-12)
    # the first horizontal line is the mean difference
    assert_allclose(ax.lines[0].get_ydata(), [mean_diff] * 2, rtol=1e-12)
    texts = [t.get_text() for t in ax.texts]
    assert texts[0] == f"mean diff:\n{mean_diff:0.3g}"
    if sd_limit > 0:
        lower = mean_diff - sd_limit * std_diff
        upper = mean_diff + sd_limit * std_diff
        assert len(ax.lines) == 3
        assert_allclose(ax.lines[1].get_ydata(), [lower] * 2, rtol=1e-12)
        assert_allclose(ax.lines[2].get_ydata(), [upper] * 2, rtol=1e-12)
        assert texts[1:] == [
            f"-{sd_limit} SD: {lower:0.2g}",
            f"+{sd_limit} SD: {upper:0.2g}",
        ]
        half = 1.5 * sd_limit * std_diff
    else:
        # no limits of agreement, the y limits are 3 standard deviations
        assert len(ax.lines) == 1
        assert len(texts) == 1
        half = 3 * std_diff
    assert_allclose(ax.get_ylim(), [mean_diff - half, mean_diff + half], rtol=1e-12)
    assert ax.get_xlabel() == "Means"
    assert ax.get_ylabel() == "Difference"
    assert fig is ax.figure
    plt.close(fig)


@pytest.mark.thread_unsafe(reason="Uses matplotlib")
@pytest.mark.matplotlib
@pytest.mark.parametrize(
    "sd_limit, lower, upper",
    [
        (1.96, -78.09730161109400, 73.86200749344692),
        (2, -79.64790680603829, 75.41261268839122),
    ],
)
def test_mean_diff_plot_r(close_figures, sd_limit, lower, upper):
    # Peak expiratory flow rates of Bland and Altman (1986), first readings of
    # the two meters. R BlandAltmanLeh::bland.altman.stats, blandr has the same,
    # see results/generate_results_functional.R
    # fmt: off
    large = [494, 395, 516, 434, 476, 557, 413, 442, 650, 433, 417, 656, 267,
             478, 178, 423, 427]
    mini = [512, 430, 520, 428, 500, 600, 364, 380, 658, 445, 432, 626, 260,
            477, 259, 350, 451]
    # fmt: on
    mean = -2.11764705882353
    ax = mean_diff_plot(large, mini, sd_limit=sd_limit).axes[0]
    # R divides the variance of the differences by n - 1, mean_diff_plot by n
    ratio = np.sqrt((len(large) - 1) / len(large))
    expected = [mean, mean + ratio * (lower - mean), mean + ratio * (upper - mean)]
    assert_allclose([line.get_ydata()[0] for line in ax.lines], expected, rtol=1e-12)


@pytest.mark.thread_unsafe(reason="Uses matplotlib")
@pytest.mark.matplotlib
def test_mean_diff_plot_ax(close_figures, measurements):
    import matplotlib.pyplot as plt

    m1, m2 = measurements
    fig, axes = plt.subplots(2)
    out = mean_diff_plot(m1, m2, ax=axes[1])
    assert out is fig
    assert len(axes[1].collections) == 1
    assert len(axes[0].collections) == 0


@pytest.mark.thread_unsafe(reason="Uses matplotlib")
@pytest.mark.matplotlib
@pytest.mark.parametrize("shorter", ["m1", "m2"])
def test_mean_diff_plot_length_mismatch(close_figures, measurements, shorter):
    m1, m2 = measurements
    if shorter == "m1":
        m1 = m1[:-1]
    else:
        m2 = m2[:-1]
    with pytest.raises(ValueError, match="m1 does not have the same length as m2"):
        mean_diff_plot(m1, m2)


@pytest.mark.thread_unsafe(reason="Uses matplotlib")
@pytest.mark.matplotlib
def test_mean_diff_plot_negative_sd_limit(close_figures, measurements):
    m1, m2 = measurements
    with pytest.raises(ValueError, match=r"sd_limit \(-1\.5\) is less than 0"):
        mean_diff_plot(m1, m2, sd_limit=-1.5)


@pytest.mark.thread_unsafe(reason="Uses matplotlib")
@pytest.mark.matplotlib
def test_mean_diff_plot_styles(close_figures, measurements):
    from matplotlib.colors import to_rgba

    m1, m2 = measurements
    # defaults: gray lines of width 1 and scatter points of size 20
    fig = mean_diff_plot(m1, m2)
    ax = fig.axes[0]
    for line in ax.lines:
        assert to_rgba(line.get_color()) == to_rgba("gray")
        assert line.get_linewidth() == 1
    assert_allclose(ax.collections[0].get_sizes(), [20])

    # each supplied keyword is used for its own lines, the others keep the
    # defaults
    fig = mean_diff_plot(
        m1,
        m2,
        scatter_kwds={"s": 45},
        mean_line_kwds={"linewidth": 4},
        limit_lines_kwds={"color": "green"},
    )
    ax = fig.axes[0]
    mean_line, lower, upper = ax.lines
    assert to_rgba(mean_line.get_color()) == to_rgba("gray")
    assert mean_line.get_linewidth() == 4
    assert mean_line.get_linestyle() == "--"
    for line in (lower, upper):
        assert to_rgba(line.get_color()) == to_rgba("green")
        assert line.get_linewidth() == 1
        assert line.get_linestyle() == ":"
    assert_allclose(ax.collections[0].get_sizes(), [45])

    fig = mean_diff_plot(
        m1,
        m2,
        mean_line_kwds={"color": "red"},
        limit_lines_kwds={"linewidth": 2.5},
    )
    mean_line, lower, upper = fig.axes[0].lines
    assert to_rgba(mean_line.get_color()) == to_rgba("red")
    assert mean_line.get_linewidth() == 1
    assert lower.get_linewidth() == upper.get_linewidth() == 2.5
    assert to_rgba(lower.get_color()) == to_rgba("gray")


@pytest.mark.thread_unsafe(reason="Uses matplotlib")
@pytest.mark.matplotlib
@pytest.mark.parametrize(
    "to_input",
    [
        pytest.param(list, id="list"),
        pytest.param(pd.Series, id="series"),
        pytest.param(lambda x: x[:, None], id="column-array"),
        pytest.param(pd.DataFrame, id="column-frame"),
    ],
)
def test_mean_diff_plot_array_like(close_figures, to_input):
    rs = np.random.RandomState(11111)
    m1 = rs.random(20)
    m2 = rs.random(20)
    fig = mean_diff_plot(to_input(m1), to_input(m2))
    offsets = fig.axes[0].collections[0].get_offsets()
    assert_allclose(offsets[:, 0], (m1 + m2) / 2, rtol=1e-12)
    assert_allclose(offsets[:, 1], m1 - m2, rtol=1e-12)


@pytest.mark.thread_unsafe(reason="Uses matplotlib")
@pytest.mark.matplotlib
def test_mean_diff_plot_series_position(close_figures):
    # The two measurements of an observation are matched by position, as
    # for arrays, also if the indices of the Series are different, with a
    # warning where they will be matched by label
    m1 = pd.Series([1.0, 2.0, 3.0, 4.0], index=list("abcd"))
    m2 = pd.Series([2.0, 3.0, 5.0, 4.5], index=list("dcba"))
    with pytest.warns(LabelMatchingWarning, match="mean_diff_plot pairs"):
        fig = mean_diff_plot(m1, m2)
    offsets = fig.axes[0].collections[0].get_offsets()
    assert_allclose(offsets[:, 0], [1.5, 2.5, 4.0, 4.25], rtol=1e-12)
    assert_allclose(offsets[:, 1], [-1.0, -1.0, -2.0, -0.5], rtol=1e-12)


@pytest.mark.thread_unsafe(reason="Uses matplotlib")
@pytest.mark.matplotlib
def test_mean_diff_plot_ndim(close_figures):
    m = np.arange(12.0).reshape(6, 2)
    with pytest.raises(ValueError, match="m1 is required to have ndim 1"):
        mean_diff_plot(m, m)
    with pytest.raises(ValueError, match="m2 is required to have ndim 1"):
        mean_diff_plot(m[:, 0], m)


@pytest.mark.thread_unsafe(reason="Uses matplotlib")
@pytest.mark.matplotlib
def test_mean_diff_plot_linestyles(close_figures):
    import matplotlib.pyplot as plt

    rs = np.random.RandomState(11111)
    m1 = rs.random(20)
    m2 = rs.random(20)

    # The mean line defaults to dashed and the limit lines to dotted
    fig, ax = plt.subplots()
    mean_diff_plot(m1, m2, ax=ax)
    mean_line, lower, upper = ax.lines
    assert mean_line.get_linestyle() == "--"
    assert lower.get_linestyle() == ":"
    assert upper.get_linestyle() == ":"

    # An explicit linestyle is used for the line it was supplied for
    fig, ax = plt.subplots()
    mean_diff_plot(
        m1,
        m2,
        ax=ax,
        mean_line_kwds={"linestyle": "-."},
        limit_lines_kwds={"linestyle": "-"},
    )
    mean_line, lower, upper = ax.lines
    assert mean_line.get_linestyle() == "-."
    assert lower.get_linestyle() == "-"
    assert upper.get_linestyle() == "-"


# Labelled inputs. m2 is paired with m1 by position, with a
# LabelMatchingWarning where matching its index to the index of m1 changes
# the plot, and matched with the option future.match_labels on.
LABEL_INDEX = pd.Index([f"r{i}" for i in range(20)])
LABEL_PERM = np.random.default_rng(1221).permutation(20)


def _plotted(m1, m2):
    fig = mean_diff_plot(m1, m2)
    return np.asarray(fig.axes[0].collections[0].get_offsets())


def _mean_diff_data():
    rng = np.random.default_rng(20261221)
    m1 = rng.uniform(size=20)
    return m1, m1 + 0.1 * rng.standard_normal(20)


@pytest.mark.thread_unsafe(reason="Uses matplotlib")
@pytest.mark.matplotlib
@pytest.mark.parametrize("default", [False, True], ids=["labels", "default index"])
def test_mean_diff_plot_labels_reordered(close_figures, default):
    m1, m2 = _mean_diff_data()
    index = None if default else LABEL_INDEX
    s1 = pd.Series(m1, index=index)
    s2 = pd.Series(m2, index=index).iloc[LABEL_PERM]
    positional = _plotted(m1, m2[LABEL_PERM])
    with pytest.warns(LabelMatchingWarning, match="mean_diff_plot pairs") as rec:
        actual = _plotted(s1, s2)
    found = [w for w in rec if issubclass(w.category, LabelMatchingWarning)]
    assert [w.filename for w in found] == [__file__]
    assert_allclose(actual, positional, rtol=1e-12)
    with option_context("future.match_labels", True):
        actual = _plotted(s1, s2)
    assert_allclose(actual, _plotted(m1, m2), rtol=1e-12)
    assert not np.allclose(positional, actual)


@pytest.mark.thread_unsafe(reason="Uses matplotlib")
@pytest.mark.matplotlib
def test_mean_diff_plot_labels_different(close_figures):
    m1, m2 = _mean_diff_data()
    s1 = pd.Series(m1, index=LABEL_INDEX)
    s2 = pd.Series(m2, index=[f"s{i}" for i in range(20)])
    with pytest.warns(LabelMatchingWarning, match="different labels"):
        actual = _plotted(s1, s2)
    assert_allclose(actual, _plotted(m1, m2), rtol=1e-12)
    with option_context("future.match_labels", True):
        with pytest.raises(ValueError, match="different labels"):
            mean_diff_plot(s1, s2)


@pytest.mark.thread_unsafe(reason="Uses matplotlib")
@pytest.mark.matplotlib
@pytest.mark.parametrize("option", [False, True])
@pytest.mark.parametrize("case", ["identical", "default index", "array"])
def test_mean_diff_plot_labels_unchanged(close_figures, case, option):
    m1, m2 = _mean_diff_data()
    s1 = pd.Series(m1, index=LABEL_INDEX)
    s2 = {
        "identical": pd.Series(m2, index=LABEL_INDEX),
        "default index": pd.Series(m2),
        "array": m2,
    }[case]
    with option_context("future.match_labels", option), warnings.catch_warnings():
        warnings.simplefilter("error", LabelMatchingWarning)
        actual = _plotted(s1, s2)
    assert_allclose(actual, _plotted(m1, m2), rtol=1e-12)
