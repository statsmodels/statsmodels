import colorsys

import numpy as np
from numpy.testing import assert_allclose
import pytest

from statsmodels.graphics.api import interaction_plot
from statsmodels.graphics.plottools import rainbow


@pytest.mark.matplotlib
@pytest.mark.parametrize("n", [2, 3, 7, 12])
def test_rainbow(n):
    # n colours at equal hue steps from red (0) up to, excluding, red again
    # (1), full saturation and value
    colors = rainbow(n)
    expected = [colorsys.hsv_to_rgb(i / n, 1.0, 1.0) for i in range(n)]
    assert colors.shape == (n, 3)
    # atol: some channels are exactly 0 in the reference
    assert_allclose(colors, expected, atol=1e-12)


@pytest.mark.matplotlib
def test_rainbow_primary_colors():
    # hues 0, 1/3 and 2/3 are red, green and blue
    # atol: the zero channels are 0 up to rounding
    assert_allclose(rainbow(3), np.eye(3), atol=1e-12)


@pytest.mark.matplotlib
def test_rainbow_single_color():
    # one row of RGB values, red, not a vector
    colors = rainbow(1)
    assert colors.shape == (1, 3)
    assert_allclose(colors, [[1.0, 0.0, 0.0]], atol=1e-12)


@pytest.mark.matplotlib
def test_rainbow_no_colors():
    assert rainbow(0).shape == (0, 3)


@pytest.mark.thread_unsafe(reason="Uses matplotlib")
@pytest.mark.matplotlib
def test_interaction_plot_single_trace_level(close_figures):
    # The default colors of interaction_plot are rainbow(number of levels of
    # trace): a trace with one level is drawn in red
    import matplotlib.colors as mcolors

    rng = np.random.default_rng(0)
    x = np.tile(np.arange(4), 5)
    trace = np.zeros(20, dtype=int)
    response = rng.standard_normal(20)
    fig = interaction_plot(x, trace, response)
    ax = fig.axes[0]
    assert len(ax.lines) == 1
    line = ax.lines[0]
    expected = [response[x == level].mean() for level in range(4)]
    assert_allclose(line.get_xydata(), np.column_stack([np.arange(4), expected]))
    assert_allclose(mcolors.to_rgb(line.get_color()), (1.0, 0.0, 0.0), atol=1e-12)
