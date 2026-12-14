"""
Created on Fri Feb 12 10:42:00 2021

Author: Josef Perktold
License: BSD-3

"""

import itertools

import numpy as np
from numpy.testing import assert_allclose, assert_equal
import pandas as pd
import pytest
from scipy import stats

from statsmodels.distributions.copula.api import (
    FrankCopula,
    GaussianCopula,
    IndependenceCopula,
)
import statsmodels.distributions.tools as dt
from statsmodels.tools.sm_exceptions import ConvergenceWarning


def _dep(func, *args, **kwargs):
    """Call a deprecated function, check the warning and return the result"""
    msg = f"{func.__name__} is deprecated and will be removed after statsmodels 0.18 is"
    with pytest.warns(FutureWarning, match=msg) as rec:
        res = func(*args, **kwargs)
    assert rec[0].filename == __file__
    return res


def _corner_average(values):
    """Average over the 2 ** k_dim corners of each cell of a grid"""
    k_dim = values.ndim
    shape = tuple(i - 1 for i in values.shape)
    total = np.zeros(shape)
    for corner in itertools.product([0, 1], repeat=k_dim):
        sl = tuple(slice(c, c + n) for c, n in zip(corner, shape, strict=True))
        total += values[sl]
    return total / 2**k_dim


def _ipf(mat, n_iter=3000):
    """Iterative proportional fitting to uniform margins, one axis at a time"""
    p = np.array(mat, dtype=float)
    p /= p.sum()
    for _ in range(n_iter):
        for ax in range(p.ndim):
            other = tuple(i for i in range(p.ndim) if i != ax)
            p = p / p.sum(axis=other, keepdims=True) / p.shape[ax]
    return p


def test_grid():
    # test bivariate independent beta
    k1, k2 = 3, 5
    xg1 = np.arange(k1) / (k1 - 1)
    xg2 = np.arange(k2) / (k2 - 1)

    # histogram values for distribution
    distr1 = stats.beta(2, 5)
    distr2 = stats.beta(4, 3)
    cdf1 = distr1.cdf(xg1)
    cdf2 = distr2.cdf(xg2)
    prob1 = np.diff(cdf1, prepend=0)
    prob2 = np.diff(cdf2, prepend=0)
    cd2d = cdf1[:, None] * cdf2
    pd2d = prob1[:, None] * prob2

    probs = dt.cdf2prob_grid(cd2d)
    cdfs = dt.prob2cdf_grid(pd2d)

    assert_allclose(cdfs, cd2d, atol=1e-12)
    assert_allclose(probs, pd2d, atol=1e-12)

    # check random sample
    nobs = 1000
    rs = np.random.RandomState(789123)
    rvs = np.column_stack(
        [distr1.rvs(size=nobs, random_state=rs), distr2.rvs(size=nobs, random_state=rs)]
    )
    hist = np.histogramdd(rvs, [xg1, xg2])
    assert_allclose(probs[1:, 1:], hist[0] / len(rvs), atol=0.02)


def test_prob2cdf_cdf2prob_hand():
    # 1-dim
    probs = np.array([0.2, 0.3, 0.5])
    cdf = np.array([0.2, 0.5, 1.0])
    assert_allclose(dt.prob2cdf_grid(probs), cdf, rtol=1e-14)
    assert_allclose(dt.cdf2prob_grid(cdf), probs, rtol=1e-14)
    assert_allclose(dt.cdf2prob_grid(cdf, prepend=None), probs[1:], rtol=1e-14)

    # 2 x 2
    probs = np.array([[0.1, 0.2], [0.3, 0.4]])
    cdf = np.array([[0.1, 0.3], [0.4, 1.0]])
    assert_allclose(dt.prob2cdf_grid(probs), cdf, rtol=1e-14)
    assert_allclose(dt.cdf2prob_grid(cdf), probs, rtol=1e-14)
    # without prepend the cells on the lower boundaries are dropped
    assert_allclose(dt.cdf2prob_grid(cdf, prepend=None), [[0.4]], rtol=1e-14)

    # 3 x 3, cumulative sums computed by hand, probs sum to 45 / 45
    probs = np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9]]) / 45
    cdf = np.array([[1, 3, 6], [5, 12, 21], [12, 27, 45]]) / 45
    assert_allclose(dt.prob2cdf_grid(probs), cdf, rtol=1e-14)
    assert_allclose(dt.cdf2prob_grid(cdf), probs, rtol=1e-13)
    assert_allclose(dt.cdf2prob_grid(cdf, prepend=None), probs[1:, 1:], rtol=1e-13)

    # array_like input, input is not changed
    probs_in = probs.copy()
    assert_allclose(dt.prob2cdf_grid(probs.tolist()), cdf, rtol=1e-14)
    assert_allclose(dt.prob2cdf_grid(pd.DataFrame(probs)), cdf, rtol=1e-14)
    assert_allclose(dt.cdf2prob_grid(pd.DataFrame(cdf)), probs, rtol=1e-13)
    assert_allclose(probs, probs_in, rtol=1e-15)


def test_prob2cdf_cdf2prob_3d():
    probs = np.random.default_rng(5509).uniform(size=(3, 4, 2))
    probs /= probs.sum()
    cdf = dt.prob2cdf_grid(probs)
    expected = np.empty(probs.shape)
    for i, j, k in np.ndindex(*probs.shape):
        expected[i, j, k] = probs[: i + 1, : j + 1, : k + 1].sum()
    assert_allclose(cdf, expected, rtol=1e-13)
    assert_allclose(cdf[-1, -1, -1], 1.0, rtol=1e-13)
    assert_allclose(dt.cdf2prob_grid(cdf), probs, rtol=1e-10)
    assert_allclose(dt.cdf2prob_grid(cdf, prepend=None), probs[1:, 1:, 1:], rtol=1e-10)


def test_average_grid():
    x1 = np.arange(1, 4)
    x2 = np.arange(4)
    y = x1[:, None] * x2

    res1 = np.array([[0.75, 2.25, 3.75], [1.25, 3.75, 6.25]])

    res0 = _dep(dt.average_grid, y, coords=[x1, x2])
    assert_allclose(res0, res1, rtol=1e-13)
    res0 = _dep(dt.average_grid, y, coords=[x1, x2], _method="slicing")
    assert_allclose(res0, res1, rtol=1e-13)
    res0 = _dep(dt.average_grid, y, coords=[x1, x2], _method="convolve")
    assert_allclose(res0, res1, rtol=1e-13)

    res0 = _dep(dt.average_grid, y, coords=[x1 / x1.max(), x2 / x2.max()])
    assert_allclose(res0, res1 / x1.max() / x2.max(), rtol=1e-13)
    res0 = _dep(
        dt.average_grid, y, coords=[x1 / x1.max(), x2 / x2.max()], _method="convolve"
    )
    assert_allclose(res0, res1 / x1.max() / x2.max(), rtol=1e-13)

    with pytest.raises(ValueError, match="_method"):
        _dep(dt.average_grid, y, coords=[x1, x2], _method="not-a-method")


@pytest.mark.parametrize("method", ["slicing", "convolve"])
@pytest.mark.parametrize("shape", [(5,), (3, 4), (3, 2, 4)])
def test_average_grid_direct(shape, method):
    # average of the 2 ** k_dim corners of each cell
    rng = np.random.default_rng(2891)
    values = rng.uniform(size=shape)
    expected = np.empty(tuple(i - 1 for i in shape))
    for idx in np.ndindex(*expected.shape):
        corners = [
            values[tuple(np.array(idx) + np.array(c))]
            for c in itertools.product([0, 1], repeat=len(shape))
        ]
        expected[idx] = np.mean(corners)
    res = _dep(dt.average_grid, values, _method=method)
    assert res.shape == expected.shape
    assert_allclose(res, expected, rtol=1e-12)

    # with coordinates, the average is multiplied by the volume of the cell
    coords = [np.sort(rng.uniform(size=n)) for n in shape]
    volume = np.ones(())
    for c in coords:
        volume = np.multiply.outer(volume, np.diff(c))
    res = _dep(dt.average_grid, values, coords=coords, _method=method)
    assert_allclose(res, expected * volume, rtol=1e-12)


def test_nearest_matrix_margins_2x2():
    # In a 2 x 2 table with uniform margins, the odds ratio of the original
    # matrix is preserved. With the margins 1/2, the diagonal cells are x and
    # the off-diagonal cells are 1/2 - x, so that
    # x ** 2 / (1/2 - x) ** 2 = (1 * 4) / (2 * 3).
    s = np.sqrt(4 / 6)
    x = 0.5 * s / (1 + s)
    expected = np.array([[x, 0.5 - x], [0.5 - x, x]])
    mat = np.array([[1.0, 2.0], [3.0, 4.0]])
    mat_in = mat.copy()
    res = _dep(dt.nearest_matrix_margins, mat)
    assert_allclose(res, expected, rtol=1e-6)
    assert_allclose(mat, mat_in, rtol=1e-15)
    # list input
    res = _dep(dt.nearest_matrix_margins, mat.tolist())
    assert_allclose(res, expected, rtol=1e-6)


@pytest.mark.parametrize("shape", [(4, 4), (3, 5), (3, 4, 2)])
def test_nearest_matrix_margins_ipf(shape):
    mat = np.random.default_rng(6112).uniform(0.1, 1.0, size=shape)
    res = _dep(dt.nearest_matrix_margins, mat, maxiter=1000, tol=1e-10)
    # uniform margins in each dimension, and probabilities sum to one
    assert_allclose(res.sum(), 1.0, rtol=1e-12)
    for ax, n in enumerate(shape):
        other = tuple(i for i in range(len(shape)) if i != ax)
        assert_allclose(res.sum(axis=other), np.full(n, 1 / n), rtol=1e-8)
    # result is the fixed point of iterative proportional fitting, it
    # is the unique matrix with uniform margins that rescales rows, columns
    assert_allclose(res, _ipf(mat), rtol=1e-7)


def test_nearest_matrix_margins_converged():
    # a matrix with uniform margins is a fixed point
    mat = np.array([[0.1, 0.15], [0.4, 0.35]])
    mat = mat / mat.sum()
    res = _dep(dt.nearest_matrix_margins, _ipf(mat))
    assert_allclose(res, _ipf(mat), rtol=1e-7)


def test_nearest_matrix_margins_maxiter():
    mat = np.array([[1.0, 2.0], [3.0, 4.0]])
    # one iteration divides by the product of the margins and normalizes
    one = mat / np.outer(mat.sum(1), mat.sum(0))
    one /= one.sum()
    with pytest.warns(ConvergenceWarning, match="did not converge"):
        res = _dep(dt.nearest_matrix_margins, mat, maxiter=1)
    assert_allclose(res, one, rtol=1e-12)

    # needs more than the default 100 iterations
    mat = np.array([[100.0, 1, 1], [1, 0.01, 100], [1, 100, 0.01]])
    with pytest.warns(ConvergenceWarning, match="did not converge"):
        _dep(dt.nearest_matrix_margins, mat)
    res = _dep(dt.nearest_matrix_margins, mat, maxiter=5000)
    assert_allclose(res.sum(0), np.full(3, 1 / 3), rtol=1e-6)
    assert_allclose(res.sum(1), np.full(3, 1 / 3), rtol=1e-6)
    assert_allclose(res, _ipf(mat, n_iter=20000), rtol=1e-5)


@pytest.mark.parametrize("use_pdf", [False, True])
def test_deprecated_grid_tools_one_warning(use_pdf):
    # approx_copula_pdf uses the other deprecated tools internally and
    # warns only once, with the name of the function that was called
    cop = IndependenceCopula()
    with pytest.warns(FutureWarning) as rec:
        dt.approx_copula_pdf(cop, k_bins=3, use_pdf=use_pdf)
    assert len(rec) == 1
    assert "approx_copula_pdf is deprecated" in str(rec[0].message)
    assert "removed after statsmodels 0.18 is released" in str(rec[0].message)
    assert "Nothing in statsmodels uses it" in str(rec[0].message)
    assert rec[0].filename == __file__


def test_frequencies_fromdata_hand():
    # ranks are (1, 3), (2, 2), (3, 1) divided by nobs + 1 = 4, the bins are
    # [0, 1/2) and [1/2, 1], the point (1/2, 1/2) is in the upper bin
    data = np.array([[10.0, 3.0], [20.0, 2.0], [30.0, 1.0]])
    freq = _dep(dt.frequencies_fromdata, data, 2)
    assert_equal(freq, [[0, 1], [1, 1]])
    assert_equal(_dep(dt.frequencies_fromdata, data.tolist(), 2), [[0, 1], [1, 1]])

    # data in the unit square, 1 is in the last bin, 0 in the first
    data = np.array([[0.1, 0.9], [0.5, 0.5], [1.0, 0.0]])
    freq = _dep(dt.frequencies_fromdata, data, 2, use_ranks=False)
    assert_equal(freq, [[0, 1], [1, 1]])
    # bins are not equal to the ones of the ranks
    freq = _dep(dt.frequencies_fromdata, data, 3, use_ranks=False)
    assert_equal(freq, [[0, 0, 1], [0, 1, 0], [1, 0, 0]])


@pytest.mark.parametrize("k_dim", [2, 3])
def test_frequencies_fromdata_ranks(k_dim):
    # nobs + 1 = 31 and k_bins = 5 are coprime: no rank is on a bin edge
    nobs, k_bins = 30, 5
    data = np.random.default_rng(8801).standard_normal((nobs, k_dim))
    freq = _dep(dt.frequencies_fromdata, data, k_bins)
    assert freq.shape == (k_bins,) * k_dim
    expected = np.histogramdd(
        stats.rankdata(data, axis=0) / (nobs + 1),
        bins=[np.linspace(0, 1, k_bins + 1)] * k_dim,
    )[0]
    assert_equal(freq, expected)
    assert_allclose(freq.sum(), nobs, rtol=1e-14)
    # ranks i / 31 for i = 1, ..., 30: each bin [j / 5, (j + 1) / 5) has
    # 6 of the ranks, those with 31 * j / 5 <= i < 31 * (j + 1) / 5
    for ax in range(k_dim):
        other = tuple(i for i in range(k_dim) if i != ax)
        assert_equal(freq.sum(axis=other), [6, 6, 6, 6, 6])


def _frank_cdf(u, v, theta):
    return (
        -np.log1p(np.expm1(-theta * u) * np.expm1(-theta * v) / np.expm1(-theta))
        / theta
    )


def _frank_pdf(u, v, theta):
    emt = 1 - np.exp(-theta)
    den = emt - (1 - np.exp(-theta * u)) * (1 - np.exp(-theta * v))
    return theta * emt * np.exp(-theta * (u + v)) / den**2


@pytest.mark.parametrize("force_uniform", [True, False])
def test_approx_copula_pdf_cdf(force_uniform):
    # cell probabilities are the differences of the cdf on the grid, the
    # grid is clipped to [1e-6, 1 - 1e-6], then normalized to sum to one.
    # force_uniform is only used for use_pdf=True.
    theta, k_bins = 3.0, 5
    cop = FrankCopula(theta)
    x = np.clip(np.linspace(0, 1, k_bins + 1), 1e-6, 1 - 1e-6)
    cdf = _frank_cdf(x[:, None], x[None, :], theta)
    expected = cdf[1:, 1:] - cdf[:-1, 1:] - cdf[1:, :-1] + cdf[:-1, :-1]
    expected /= expected.sum()
    res = _dep(dt.approx_copula_pdf, cop, k_bins=k_bins, force_uniform=force_uniform)
    assert res.shape == (k_bins, k_bins)
    assert_allclose(res.sum(), 1.0, rtol=1e-13)
    assert_allclose(res, expected, rtol=1e-8)
    # the margins of the Frank copula are uniform up to the clipping
    assert_allclose(res.sum(0), np.full(k_bins, 1 / k_bins), rtol=1e-4)


@pytest.mark.parametrize("force_uniform", [True, False])
def test_approx_copula_pdf_pdf(force_uniform):
    # cell probabilities are the average of the pdf at the 4 corners of the
    # cell, the grid is clipped to [0.1 / k_bins, 1 - 0.1 / k_bins]
    theta, k_bins = 3.0, 5
    cop = FrankCopula(theta)
    x = np.clip(np.linspace(0, 1, k_bins + 1), 0.1 / k_bins, 1 - 0.1 / k_bins)
    expected = _corner_average(_frank_pdf(x[:, None], x[None, :], theta))
    expected /= expected.sum()
    if force_uniform:
        expected = _ipf(expected)
    res = _dep(
        dt.approx_copula_pdf,
        cop,
        k_bins=k_bins,
        force_uniform=force_uniform,
        use_pdf=True,
    )
    assert res.shape == (k_bins, k_bins)
    assert_allclose(res.sum(), 1.0, rtol=1e-13)
    assert_allclose(res, expected, rtol=1e-6)
    if force_uniform:
        assert_allclose(res.sum(0), np.full(k_bins, 1 / k_bins), rtol=1e-7)
        assert_allclose(res.sum(1), np.full(k_bins, 1 / k_bins), rtol=1e-7)
    else:
        # the margins are only approximately uniform
        assert np.max(np.abs(res.sum(0) * k_bins - 1)) > 1e-4


@pytest.mark.parametrize("k_dim", [2, 3])
@pytest.mark.parametrize("use_pdf", [False, True])
def test_approx_copula_pdf_independence(k_dim, use_pdf):
    # the independence copula has a uniform density, all cells are equal
    k_bins = 4
    cop = IndependenceCopula(k_dim=k_dim)
    res = _dep(dt.approx_copula_pdf, cop, k_bins=k_bins, use_pdf=use_pdf)
    assert res.shape == (k_bins,) * k_dim
    # the cdf is clipped to [1e-6, 1 - 1e-6], which makes the cells at the
    # boundary smaller by 4e-6 in relative terms for each dimension
    rtol = 1e-12 if use_pdf else 2e-5
    assert_allclose(res, np.full(res.shape, k_bins**-k_dim), rtol=rtol)


@pytest.mark.parametrize("use_pdf", [False, True])
def test_approx_copula_pdf_gaussian(use_pdf):
    # Gaussian copula, with and without the cdf of the multivariate normal
    # that uses random numbers
    k_bins = 4
    corr = np.array([[1.0, 0.5, 0.2], [0.5, 1.0, 0.3], [0.2, 0.3, 1.0]])
    cop = GaussianCopula(corr, k_dim=3)
    grid = np.linspace(0, 1, k_bins + 1)
    if use_pdf:
        eps = 0.1 / k_bins
        xg = np.clip(grid, eps, 1 - eps)
    else:
        eps = 1e-6
        xg = np.clip(grid, eps, 1 - eps)
    pts = np.array(list(itertools.product(xg, repeat=3)))
    z = stats.norm.ppf(pts)
    if use_pdf:
        values = stats.multivariate_normal(np.zeros(3), corr).pdf(z)
        values /= stats.norm.pdf(z).prod(1)
        values = _corner_average(values.reshape((k_bins + 1,) * 3))
        expected = _ipf(values / values.sum())
        res = _dep(dt.approx_copula_pdf, cop, k_bins=k_bins, use_pdf=True)
        assert_allclose(res, expected, rtol=1e-6)
    else:
        rng_seed = 20231
        cdf = cop.cdf(pts, rng=np.random.default_rng(rng_seed))
        cdf = cdf.reshape((k_bins + 1,) * 3)
        # third order difference of the cdf, sum over the cell corners
        expected = np.zeros((k_bins,) * 3)
        for corner in itertools.product([0, 1], repeat=3):
            sl = tuple(slice(c, c + k_bins) for c in corner)
            expected += (-1) ** (3 - sum(corner)) * cdf[sl]
        expected /= expected.sum()
        # The cdf of the copula is a quasi-Monte Carlo integral of the
        # multivariate normal with the default absolute error 1e-5. It is
        # only seeded if scipy accepts an rng (scipy >= 1.16), before that
        # two evaluations differ by that order. A cell probability sums 8 cdf
        # values and each of the two evaluations has an error of up to 1e-5
        # in each, so the tolerance is 2 * 8 * 1e-5.
        atol = 2 * 8 * 1e-5
        res = _dep(dt.approx_copula_pdf, cop, k_bins=k_bins, rng=rng_seed)
        assert_allclose(res, expected, rtol=0, atol=atol)
        res2 = _dep(
            dt.approx_copula_pdf,
            cop,
            k_bins=k_bins,
            rng=np.random.default_rng(rng_seed),
        )
        assert_allclose(res2, expected, rtol=0, atol=atol)
    assert res.shape == (k_bins,) * 3
    assert_allclose(res.sum(), 1.0, rtol=1e-12)


class _RngRecorder:
    """Copula with independent margins, records the rng that cdf gets"""

    k_dim = 2

    def __init__(self):
        self.rng = None

    def cdf(self, u, rng=None):
        self.rng = rng
        return np.prod(u, axis=-1)


def test_approx_copula_pdf_rng():
    # The random number generator is passed on to the cdf of the copula,
    # a Generator is passed on as it is and an int is made a Generator.
    # This does not depend on the scipy version.
    cop = _RngRecorder()
    gen = np.random.default_rng(3322)
    _dep(dt.approx_copula_pdf, cop, k_bins=3, rng=gen)
    assert cop.rng is gen
    _dep(dt.approx_copula_pdf, cop, k_bins=3, rng=3322)
    assert isinstance(cop.rng, np.random.Generator)
    # int and the Generator with the same seed give the same stream
    assert_allclose(cop.rng.uniform(), np.random.default_rng(3322).uniform())


def test_grid_class():

    res = {
        "k_grid": [3, 5],
        "x_marginal": [
            np.array([0.0, 0.5, 1.0]),
            np.array([0.0, 0.25, 0.5, 0.75, 1.0]),
        ],
        "idx_flat.T": np.array(
            [
                [
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    1.0,
                    1.0,
                    1.0,
                    1.0,
                    1.0,
                    2.0,
                    2.0,
                    2.0,
                    2.0,
                    2.0,
                ],
                [
                    0.0,
                    1.0,
                    2.0,
                    3.0,
                    4.0,
                    0.0,
                    1.0,
                    2.0,
                    3.0,
                    4.0,
                    0.0,
                    1.0,
                    2.0,
                    3.0,
                    4.0,
                ],
            ]
        ),
    }
    gg = dt._Grid([3, 5])
    assert_equal(gg.k_grid, res["k_grid"])
    assert gg.x_marginal, res["x_marginal"]
    assert_allclose(gg.idx_flat, res["idx_flat.T"].T, atol=1e-12)
    assert_allclose(gg.x_flat, res["idx_flat.T"].T / [2, 4], atol=1e-12)

    gg = dt._Grid([3, 5], eps=0.001)
    assert_allclose(gg.x_flat.min(), 0.001, atol=1e-12)
    assert_allclose(gg.x_flat.max(), 0.999, atol=1e-12)
    xmf = np.concatenate(gg.x_marginal)
    assert_allclose(xmf.min(), 0.001, atol=1e-12)
    assert_allclose(xmf.max(), 0.999, atol=1e-12)

    # 1-dim
    gg = dt._Grid([5], eps=0.001)
    res = {
        "k_grid": [5],
        "x_marginal": [np.array([0.001, 0.25, 0.5, 0.75, 0.999])],
        "idx_flat.T": np.array([[0.0, 1.0, 2.0, 3.0, 4.0]]),
    }
    assert_equal(gg.k_grid, res["k_grid"])
    assert gg.x_marginal, res["x_marginal"]
    assert_allclose(gg.idx_flat, res["idx_flat.T"].T, atol=1e-12)
    # x_flat is 2-dim even if grid is 1-dim, TODO: maybe change
    assert_allclose(gg.x_flat, res["x_marginal"][0][:, None], atol=1e-12)

    # 3-dim
    gg = dt._Grid([3, 3, 2], eps=0.0)
    res = {
        "k_grid": [3, 3, 2],
        "x_marginal": [
            np.array([0.0, 0.5, 1.0]),
            np.array([0.0, 0.5, 1.0]),
            np.array([0.0, 1.0]),
        ],
        "idx_flat.T": np.array(
            [
                [
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    1.0,
                    1.0,
                    1.0,
                    1.0,
                    1.0,
                    1.0,
                    2.0,
                    2.0,
                    2.0,
                    2.0,
                    2.0,
                    2.0,
                ],
                [
                    0.0,
                    0.0,
                    1.0,
                    1.0,
                    2.0,
                    2.0,
                    0.0,
                    0.0,
                    1.0,
                    1.0,
                    2.0,
                    2.0,
                    0.0,
                    0.0,
                    1.0,
                    1.0,
                    2.0,
                    2.0,
                ],
                [
                    0.0,
                    1.0,
                    0.0,
                    1.0,
                    0.0,
                    1.0,
                    0.0,
                    1.0,
                    0.0,
                    1.0,
                    0.0,
                    1.0,
                    0.0,
                    1.0,
                    0.0,
                    1.0,
                    0.0,
                    1.0,
                ],
            ]
        ),
    }
    assert_equal(gg.k_grid, res["k_grid"])
    assert gg.x_marginal, res["x_marginal"]
    assert_allclose(gg.idx_flat, res["idx_flat.T"].T, atol=1e-12)
    assert_allclose(gg.x_flat, res["idx_flat.T"].T / [2, 2, 1], atol=1e-12)


def test_bernstein_1d():
    k = 5
    xg1 = np.arange(k) / (k - 1)
    xg2 = np.arange(2 * k) / (2 * k - 1)
    # verify linear coefficients are mapped to themselves
    res_bp = dt._eval_bernstein_1d(xg2, xg1)
    assert_allclose(res_bp, xg2, atol=1e-12)

    res_bp = dt._eval_bernstein_1d(xg2, xg1, method="beta")
    assert_allclose(res_bp, xg2, atol=1e-12)

    res_bp = dt._eval_bernstein_1d(xg2, xg1, method="bpoly")
    assert_allclose(res_bp, xg2, atol=1e-12)

    with pytest.raises(ValueError, match="method"):
        dt._eval_bernstein_1d(xg2, xg1, method="not-a-method")


def test_bernstein_2d():
    k = 5
    xg1 = np.arange(k) / (k - 1)
    cd2d = xg1[:, None] * xg1
    # verify linear coefficients are mapped to themselves
    for evalbp in (dt._eval_bernstein_2d, dt._eval_bernstein_dd):
        k_x = 2 * k
        # create flattened grid of bivariate values
        x2d = np.column_stack(
            np.unravel_index(np.arange(k_x * k_x), (k_x, k_x))
        ).astype(float)
        x2d /= x2d.max(0)

        res_bp = evalbp(x2d, cd2d)
        assert_allclose(res_bp, np.prod(x2d, axis=1), atol=1e-12)

        # check univariate margins
        x2d = np.column_stack((np.arange(k_x) / (k_x - 1), np.ones(k_x)))
        res_bp = evalbp(x2d, cd2d)
        assert_allclose(res_bp, x2d[:, 0], atol=1e-12)

        # check univariate margins
        x2d = np.column_stack((np.ones(k_x), np.arange(k_x) / (k_x - 1)))
        res_bp = evalbp(x2d, cd2d)
        assert_allclose(res_bp, x2d[:, 1], atol=1e-12)
