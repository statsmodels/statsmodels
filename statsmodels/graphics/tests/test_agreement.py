import numpy as np
from numpy.testing import assert_allclose
import pandas as pd
import pytest

from statsmodels.graphics.agreement import mean_diff_plot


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
    # for arrays, also if the indices of the Series are different
    m1 = pd.Series([1.0, 2.0, 3.0, 4.0], index=list("abcd"))
    m2 = pd.Series([2.0, 3.0, 5.0, 4.5], index=list("dcba"))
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
