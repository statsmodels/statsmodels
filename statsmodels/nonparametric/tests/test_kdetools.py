import numpy as np
from numpy.testing import assert_allclose
import pytest

from statsmodels.nonparametric.kdetools import kdesum


def _pairwise_sum(x, axis):
    # sum over j of x[..., i, ...] - x[..., j, ...] along axis, element by
    # element from the explicit matrix of differences
    if axis is None:
        flat = x.ravel()
        return (flat[:, None] - flat[None, :]).sum(1).reshape(x.shape)
    xm = np.moveaxis(x, axis, -1)
    diffs = xm[..., :, None] - xm[..., None, :]
    return np.moveaxis(diffs.sum(-1), -1, axis)


@pytest.mark.parametrize("axis", [0, 1, 2, -1, -2, -3, None])
def test_kdesum_axis(axis):
    # an axis other than 0 used to sum the differences between the rows over
    # that axis, and axis=None returned one sum per row
    x = np.random.default_rng(11012).standard_normal((4, 5, 6))
    res = kdesum(x, axis)
    assert res.shape == x.shape
    # the sums are O(1) to O(10), atol guards those near zero
    assert_allclose(res, _pairwise_sum(x, axis), rtol=1e-12, atol=1e-12)


def test_kdesum_1d_list():
    x = [0.5, -1.0, 2.0, 3.5]
    expected = [sum(xi - xj for xj in x) for xi in x]
    assert_allclose(kdesum(x), expected, rtol=1e-12)
    assert_allclose(kdesum(x, axis=-1), expected, rtol=1e-12)
    assert_allclose(kdesum(x, axis=None), expected, rtol=1e-12)


@pytest.mark.parametrize("axis", [1, -2])
def test_kdesum_axis_out_of_range(axis):
    with pytest.raises(np.exceptions.AxisError):
        kdesum(np.arange(4.0), axis)
