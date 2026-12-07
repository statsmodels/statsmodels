import colorsys

import numpy as np
from numpy.testing import assert_allclose
import pytest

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
