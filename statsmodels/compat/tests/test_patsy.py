from statsmodels.compat.patsy import get_all_sorted_knots

import numpy as np
from numpy.testing import assert_allclose
import pytest


@pytest.mark.parametrize(
    "n_inner_knots, expected",
    [
        (1, [0.0, 5.0, 10.0]),
        (3, [0.0, 2.5, 5.0, 7.5, 10.0]),
        (4, [0.0, 2.0, 4.0, 6.0, 8.0, 10.0]),
    ],
)
def test_get_all_sorted_knots(n_inner_knots, expected):
    # The minimum, the maximum and equally spaced percentiles in between
    x = np.array([7.0, 3.0, 10.0, 0.0, 1.0, 9.0, 4.0, 6.0, 2.0, 8.0, 5.0])
    knots = get_all_sorted_knots(x, n_inner_knots)
    assert_allclose(knots, expected, rtol=1e-15)


def test_get_all_sorted_knots_ties():
    # The percentiles are those of the distinct values: the median of x is 0
    x = np.repeat([0.0, 1.0, 2.0, 3.0, 4.0], [10, 1, 1, 1, 1])
    assert_allclose(get_all_sorted_knots(x, 1), [0.0, 2.0, 4.0], rtol=1e-15)
    expected = [0.0, 1.0, 2.0, 3.0, 4.0]
    assert_allclose(get_all_sorted_knots(x, 3), expected, rtol=1e-15)


def test_get_all_sorted_knots_nan():
    # CyclicCubicSplines reaches this with NaN in x when formulas use
    # formulaic, which drops the row with NaN from the basis but not from x
    x = np.array([0.0, 1.0, np.nan, 2.0, 3.0])
    with pytest.raises(ValueError, match="No data values between"):
        get_all_sorted_knots(x, 2)


@pytest.mark.parametrize("n_inner_knots", [1, 2, 3, 5, 9])
def test_get_all_sorted_knots_patsy(n_inner_knots):
    # The function is vendored from patsy
    mgcv_cubic_splines = pytest.importorskip("patsy.mgcv_cubic_splines")
    rng = np.random.default_rng(n_inner_knots)
    x = np.round(rng.uniform(-3.0, 7.0, size=60), 1)
    expected = mgcv_cubic_splines._get_all_sorted_knots(
        x, n_inner_knots=n_inner_knots
    )
    knots = get_all_sorted_knots(x, n_inner_knots)
    assert_allclose(knots, expected, rtol=1e-15)
