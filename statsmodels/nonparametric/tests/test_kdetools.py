import numpy as np
from numpy.testing import assert_allclose
import pytest

from statsmodels.nonparametric.kdetools import counts, forrt, kdesum, revrt


@pytest.mark.parametrize("m", [None, 8, 16])
def test_forrt_revrt(m):
    # forrt is the discrete Fourier transform of x, zero padded to the even
    # length m, divided by m: the real parts of the coefficients 0, ..., m / 2
    # followed by the imaginary parts of the coefficients 1, ..., m / 2 - 1
    x = np.array([0.5, -1.0, 2.0, 3.5, 0.25, -0.75])
    n = len(x) if m is None else m
    padded = np.r_[x, np.zeros(n - len(x))]
    j = np.arange(n)
    coef = np.exp(-2j * np.pi * np.outer(j, j) / n) @ padded / n
    expected = np.r_[coef[: n // 2 + 1].real, coef[1 : n // 2].imag]
    res = forrt(x, m)
    # the values are of order 1, atol guards those near zero
    assert_allclose(res, expected, rtol=1e-12, atol=1e-15)
    # revrt inverts forrt; atol for the zero padding, recovered up to rounding
    assert_allclose(revrt(res, m), padded, rtol=1e-12, atol=1e-15)


def test_counts():
    # the number of observations below v[0] and in each [v[k - 1], v[k])
    x = np.array([-2.5, -1.0, -0.2, 0.0, 0.3, 0.3, 1.7, 2.9, -3.1])
    v = np.array([-2.0, -1.0, 0.0, 1.0, 3.0])
    expected = [np.sum(x < v[0])] + [
        np.sum((x >= v[k - 1]) & (x < v[k])) for k in range(1, len(v))
    ]
    assert expected == [2, 0, 2, 3, 2]
    with pytest.warns(FutureWarning, match="counts is not used"):
        res = counts(x, v)
    assert_allclose(res, expected)
    with pytest.warns(FutureWarning, match="counts is not used"):
        res = counts(list(x), list(v))
    assert_allclose(res, expected)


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
    with pytest.warns(FutureWarning, match="kdesum is not used"):
        res = kdesum(x, axis)
    assert res.shape == x.shape
    # the sums are O(1) to O(10), atol guards those near zero
    assert_allclose(res, _pairwise_sum(x, axis), rtol=1e-12, atol=1e-12)


def test_kdesum_1d_list():
    x = [0.5, -1.0, 2.0, 3.5]
    expected = [sum(xi - xj for xj in x) for xi in x]
    for axis in [0, -1, None]:
        with pytest.warns(FutureWarning, match="kdesum is not used"):
            res = kdesum(x, axis=axis)
        assert_allclose(res, expected, rtol=1e-12)


@pytest.mark.parametrize("axis", [1, -2])
def test_kdesum_axis_out_of_range(axis):
    with pytest.warns(FutureWarning, match="kdesum is not used"):
        with pytest.raises(np.exceptions.AxisError):
            kdesum(np.arange(4.0), axis)
