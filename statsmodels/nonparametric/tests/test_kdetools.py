import numpy as np
from numpy.testing import assert_allclose
import pytest

from statsmodels.nonparametric.kdetools import (
    counts,
    forrt,
    kdesum,
    revrt,
    silverman_transform,
)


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
    with pytest.warns(FutureWarning, match="forrt is not used") as rec:
        res = forrt(x, m)
    assert rec[0].filename == __file__
    # the values are of order 1, atol guards those near zero
    assert_allclose(res, expected, rtol=1e-12, atol=1e-15)
    # revrt inverts forrt; atol for the zero padding, recovered up to rounding
    with pytest.warns(FutureWarning, match="revrt is not used") as rec:
        inverse = revrt(res, m)
    assert rec[0].filename == __file__
    assert_allclose(inverse, padded, rtol=1e-12, atol=1e-15)
    # the replacements named in the warnings; atol as above
    y = np.fft.rfft(x, n) / n
    assert_allclose(np.r_[y.real, y[1:-1].imag], res, rtol=1e-12, atol=1e-15)
    k = n // 2 + 1
    replacement = np.fft.irfft(res[:k] + 1j * np.r_[0, res[k:], 0]) * n
    assert_allclose(replacement, padded, rtol=1e-12, atol=1e-15)


@pytest.mark.parametrize("grid", [(16, 5.0, 0.4), (64, 12.0, 1.3)])
def test_silverman_transform(grid):
    m, grid_range, bw = grid
    # the Fourier transform of the Gaussian kernel with standard deviation
    # bw at the frequencies j / range, exp(-(2 pi bw j / range)**2 / 2),
    # divided by the correction 1 - (pi j / m)**2 / 3 for linear binning,
    # for j = 0, ..., m / 2 followed by j = 1, ..., m / 2 - 1
    j = np.arange(m // 2 + 1)
    gauss = np.exp(-((2 * np.pi * bw * j / grid_range) ** 2) / 2)
    fac = gauss / (1 - (np.pi * j / m) ** 2 / 3)
    expected = np.r_[fac, fac[1:-1]]
    with pytest.warns(FutureWarning, match="silverman_transform is not used") as rec:
        res = silverman_transform(bw, m, grid_range)
    assert rec[0].filename == __file__
    assert res.shape == (m,)
    # the exponent is at most 237, so that nothing underflows
    assert_allclose(res, expected, rtol=1e-13)
    # the replacement named in the warning
    assert_allclose(np.exp(-2 * (np.pi * bw * j / grid_range) ** 2), gauss, rtol=1e-13)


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
