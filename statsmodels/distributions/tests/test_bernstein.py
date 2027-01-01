"""
Created on Wed Feb 17 23:44:18 2021

Author: Josef Perktold
License: BSD-3

"""

import itertools
import json
from pathlib import Path

import numpy as np
from numpy.testing import assert_allclose, assert_array_less
import pandas as pd
import pytest
from scipy import stats

from statsmodels.datasets import macrodata
from statsmodels.distributions.bernstein import (
    BernsteinDistribution,
    BernsteinDistributionBV,
    BernsteinDistributionUV,
)
from statsmodels.distributions.copula.api import (
    ArchimedeanCopula,
    CopulaDistribution,
    transforms as tra,
)
import statsmodels.distributions.tools as dt

# see results/generate_results_distributions.R
RESULTS_R = json.loads(
    (Path(__file__).parent / "results" / "results_distributions_r.json").read_text()
)


def _cell_probs(shape, seed):
    """Random cell probabilities of a grid with `shape` cells, sum to one"""
    p = np.random.default_rng(seed).uniform(0.1, 1.0, size=shape)
    return p / p.sum()


def _cdf_from_cells(probs):
    """cdf on the grid of cell edges, built without the tools under test

    The cdf is zero on the lower edges of the unit hypercube, the grid has
    one more point than there are cells in each dimension.
    """
    inner = probs
    for ax in range(probs.ndim):
        inner = inner.cumsum(axis=ax)
    cdf = np.zeros(tuple(i + 1 for i in probs.shape))
    cdf[(slice(1, None),) * probs.ndim] = inner
    return cdf


def _binom_weights(x, k_terms):
    """Bernstein basis, binomial pmf of ``k_terms - 1`` trials, per column

    Returns a list with one array of shape (nobs, k_terms[j]) for each column
    j of x.
    """
    return [
        stats.binom.pmf(np.arange(k)[None, :], k - 1, x[:, j][:, None])
        for j, k in enumerate(k_terms)
    ]


def _bernstein_ref(x, coefs):
    """Bernstein polynomial of `coefs` at rows of `x` as a sum of products"""
    weights = _binom_weights(x, coefs.shape)
    letters = "abc"[: coefs.ndim]
    subs = ",".join(["n" + ch for ch in letters])
    return np.einsum(f"{letters},{subs}->n", coefs, *weights)


# k_dim 1, 2 and 3, number of cells in each dimension
grid_cells = [(7,), (4, 5), (3, 4, 3)]


def test_bernstein_distribution_1d():
    grid = dt._Grid([501])
    loc = grid.x_flat == 0
    grid.x_flat[loc] = grid.x_flat[~loc].min() / 2
    grid.x_flat[grid.x_flat == 1] = 1 - grid.x_flat.min()

    distr = stats.beta(3, 5)
    cdf_g = distr.cdf(np.squeeze(grid.x_flat))
    bpd = BernsteinDistribution(cdf_g)

    cdf_bp = bpd.cdf(grid.x_flat)
    assert_allclose(cdf_bp, cdf_g, atol=0.005)
    assert_array_less(np.median(np.abs(cdf_bp - cdf_g)), 0.001)

    pdfv = distr.pdf(np.squeeze(grid.x_flat))
    pdf_bp = bpd.pdf(grid.x_flat)
    assert_allclose(pdf_bp, pdfv, atol=0.02)
    assert_array_less(np.median(np.abs(pdf_bp - pdfv)), 0.01)

    # compare with UV class
    xf = np.squeeze(grid.x_flat)  # UV returns column if x is column
    bpd1 = BernsteinDistributionUV(cdf_g)
    cdf_bp1 = bpd1.cdf(xf)
    assert_allclose(cdf_bp1, cdf_bp, atol=1e-13)
    pdf_bp1 = bpd1.pdf(xf)
    assert_allclose(pdf_bp1, pdf_bp, atol=1e-13)

    cdf_bp1 = bpd1.cdf(xf, method="beta")
    assert_allclose(cdf_bp1, cdf_bp, atol=1e-13)
    pdf_bp1 = bpd1.pdf(xf, method="beta")
    assert_allclose(pdf_bp1, pdf_bp, atol=1e-13)

    cdf_bp1 = bpd1.cdf(xf, method="bpoly")
    assert_allclose(cdf_bp1, cdf_bp, atol=1e-13)
    pdf_bp1 = bpd1.pdf(xf, method="bpoly")
    assert_allclose(pdf_bp1, pdf_bp, atol=1e-13)

    # check rvs
    # currently smoke test
    rs = np.random.RandomState(3382910)
    rvs = bpd.rvs(100, rng=rs)
    assert len(rvs) == 100

    with pytest.warns(FutureWarning):
        bpd.rvs(100, random_state=rs)


def test_bernstein_rvs_distribution_1d():
    # The draws are from the distribution with the Bernstein polynomial cdf.
    # Cell probabilities are 0.1, 0.3, 0.15, 0.45, hand computed differences
    # of the cdf grid. With nobs draws, the standard error of the empirical
    # cdf is at most 0.5 / sqrt(nobs) = 0.0011, the largest difference over
    # 19 points and 40 other seeds was 0.0034, a tolerance of 0.01 is more
    # than 8 standard errors. The cdf of the draws before the fix differs
    # by up to 0.03.
    cdf_g = np.array([0, 0.1, 0.4, 0.55, 1.0])
    bpd = BernsteinDistributionUV(cdf_g)
    rvs = bpd.rvs(200000, rng=np.random.default_rng(7365))
    assert rvs.shape == (200000, 1)
    x = np.linspace(0.05, 0.95, 19)
    emp_cdf = (rvs <= x).mean(0)
    assert_allclose(emp_cdf, bpd.cdf(x), atol=0.01)
    # mean of the mixture of Beta(i + 1, 4 - i) with the cell probabilities
    mean = (1 * 0.1 + 2 * 0.3 + 3 * 0.15 + 4 * 0.45) / 5
    assert_allclose(rvs.mean(), mean, atol=0.005)


def test_bernstein_rvs_distribution_2d():
    # 3 x 4 cells, the largest difference of the empirical cdf was 0.0036
    # over 40 other seeds, tolerance 0.01, 100000 draws. Before the fix the
    # difference is up to 0.056.
    probs = np.array([[1, 2, 1, 3], [2, 1, 3, 1], [1, 3, 2, 2]]) / 22
    cdf_g = np.zeros((4, 5))
    cdf_g[1:, 1:] = probs.cumsum(0).cumsum(1)
    bpd = BernsteinDistributionBV(cdf_g)
    rvs = bpd.rvs(100000, rng=np.random.default_rng(1186))
    assert rvs.shape == (100000, 2)
    pts = np.array([[a, b] for a in (0.2, 0.5, 0.8) for b in (0.2, 0.5, 0.8)])
    emp_cdf = [np.mean((rvs[:, 0] <= a) & (rvs[:, 1] <= b)) for a, b in pts]
    assert_allclose(emp_cdf, bpd.cdf(pts), atol=0.01)

def test_bernstein_distribution_2d():
    grid = dt._Grid([51, 51])

    cop_tr = tra.TransfFrank
    args = (2,)
    ca = ArchimedeanCopula(cop_tr())
    distr1 = stats.uniform
    distr2 = stats.uniform
    cad = CopulaDistribution(ca, [distr1, distr2], cop_args=args)
    cdfv = cad.cdf(grid.x_flat, args)
    cdf_g = cdfv.reshape(grid.k_grid)

    bpd = BernsteinDistribution(cdf_g)

    cdf_bp = bpd.cdf(grid.x_flat)
    assert_allclose(cdf_bp, cdfv, atol=0.005)
    assert_array_less(np.median(np.abs(cdf_bp - cdfv)), 0.001)

    grid_eps = dt._Grid([51, 51], eps=1e-8)
    pdfv = cad.pdf(grid_eps.x_flat)
    pdf_bp = bpd.pdf(grid_eps.x_flat)
    assert_allclose(pdf_bp, pdfv, atol=0.01, rtol=0.04)
    assert_array_less(np.median(np.abs(pdf_bp - pdfv)), 0.05)

    # a single point is a 1-dim x, the result has one element
    cdf_pt = bpd.cdf([0.3, 0.7])
    assert cdf_pt.shape == (1,)
    assert_allclose(cdf_pt, bpd.cdf([[0.3, 0.7]]), rtol=1e-13)
    pdf_pt = bpd.pdf([0.3, 0.7])
    assert pdf_pt.shape == (1,)
    assert_allclose(pdf_pt, bpd.pdf([[0.3, 0.7]]), rtol=1e-13)
    # uniform distribution in the unit cube, with 3 random variables
    g1, g2 = np.linspace(0, 1, 4), np.linspace(0, 1, 5)
    cube = g1[:, None, None] * g1[None, :, None] * g2[None, None, :]
    cdf_pt = BernsteinDistribution(cube).cdf([0.3, 0.7, 0.6])
    assert cdf_pt.shape == (1,)
    assert_allclose(cdf_pt, 0.3 * 0.7 * 0.6, rtol=1e-12)
    pdf_pt = BernsteinDistribution(cube).pdf([0.3, 0.7, 0.6])
    assert pdf_pt.shape == (1,)
    assert_allclose(pdf_pt, 1.0, rtol=1e-12)

    # check marginal cdfs
    # get marginal cdf
    xx = np.column_stack((np.linspace(0, 1, 5), np.ones(5)))
    cdf_m1 = bpd.cdf(xx)
    assert_allclose(cdf_m1, xx[:, 0], atol=1e-13)
    xx = np.column_stack((np.ones(5), np.linspace(0, 1, 5)))
    cdf_m2 = bpd.cdf(xx)
    assert_allclose(cdf_m2, xx[:, 1], atol=1e-13)

    xx_ = np.linspace(0, 1, 5)
    xx = xx_[:, None]  # currently requires 2-dim
    bpd_m1 = bpd.get_marginal(0)
    cdf_m1 = bpd_m1.cdf(xx)
    assert_allclose(cdf_m1, xx_, atol=1e-13)
    pdf_m1 = bpd_m1.pdf(xx)
    assert_allclose(pdf_m1, np.ones(len(xx)), atol=1e-13)

    bpd_m = bpd.get_marginal(1)
    cdf_m = bpd_m.cdf(xx)
    assert_allclose(cdf_m, xx_, atol=1e-13)
    pdf_m = bpd_m.pdf(xx)
    assert_allclose(pdf_m, np.ones(len(xx)), atol=1e-13)


@pytest.mark.parametrize("cells", grid_cells)
def test_bernstein_exact_polynomial(cells):
    # cdf and pdf are the Bernstein polynomials built from the binomial pmf
    probs = _cell_probs(cells, 5821)
    cdf_grid = _cdf_from_cells(probs)
    k_dim = len(cells)
    bpd = BernsteinDistribution(cdf_grid)
    assert bpd.k_dim == k_dim
    assert bpd.k_grid == cdf_grid.shape
    assert bpd.k_grid_product == np.prod(cells)
    assert_allclose(bpd.prob_grid, probs, rtol=1e-10)

    x = np.random.default_rng(7421).uniform(size=(25, k_dim))
    x[0] = 0  # lower corner
    x[1] = 1  # upper corner
    x[2, 0] = 1  # on the boundary of the first variable only
    cdf_ref = _bernstein_ref(x, cdf_grid)
    pdf_ref = np.prod(cells) * _bernstein_ref(x, probs)
    assert_allclose(bpd.cdf(x), cdf_ref, rtol=1e-10)
    assert_allclose(bpd.pdf(x), pdf_ref, rtol=1e-10)

    # The pdf is the mixed partial derivative of the cdf, which is a
    # polynomial. Central differences are only accurate to the order of
    # h ** 2 and lose digits to rounding in higher dimensions, so this is
    # checked to a relative precision of 2e-3, enough for a wrong scale or sign.
    h = {1: 1e-5, 2: 1e-4, 3: 2e-3}[k_dim]
    x_in = np.random.default_rng(1217).uniform(0.05, 0.95, size=(10, k_dim))
    mixed = np.zeros(len(x_in))
    for signs in itertools.product([-1.0, 1.0], repeat=k_dim):
        signs = np.array(signs)
        mixed += np.prod(signs) * bpd.cdf(x_in + h * signs)
    mixed /= (2 * h) ** k_dim
    assert_allclose(mixed, bpd.pdf(x_in), rtol=2e-3)


@pytest.mark.parametrize("method", ["binom", "beta", "bpoly"])
@pytest.mark.parametrize(
    "x",
    [0.3, [0.0, 0.2, 0.7, 1.0], np.linspace(0, 1, 7), np.array([[0.1], [0.9]])],
    ids=["scalar", "list", "1d", "column"],
)
def test_bernstein_uv_exact(method, x):
    probs = _cell_probs((7,), 5821)
    cdf_grid = _cdf_from_cells(probs)
    bpd = BernsteinDistributionUV(cdf_grid)
    xa = np.asarray(x, dtype=float)
    cdf_ref = _bernstein_ref(xa.reshape(-1, 1), cdf_grid).reshape(xa.shape)
    pdf_ref = 7 * _bernstein_ref(xa.reshape(-1, 1), probs).reshape(xa.shape)
    cdf = bpd.cdf(x, method=method)
    pdf = bpd.pdf(x, method=method)
    assert np.shape(cdf) == xa.shape
    assert np.shape(pdf) == xa.shape
    # the cdf is exactly zero at 0 in the reference, a method can give
    # rounding errors of the size of the machine epsilon there
    assert_allclose(cdf, cdf_ref, rtol=1e-10, atol=1e-14)
    assert_allclose(pdf, pdf_ref, rtol=1e-10)


def test_bernstein_uv_method_invalid():
    bpd = BernsteinDistributionUV(np.array([0.0, 0.3, 1.0]))
    with pytest.raises(ValueError, match="method"):
        bpd.cdf(0.5, method="not-a-method")
    with pytest.raises(ValueError, match="method"):
        bpd.pdf(0.5, method="not-a-method")


def test_bernstein_bv_exact():
    probs = _cell_probs((4, 5), 5821)
    cdf_grid = _cdf_from_cells(probs)
    x = np.random.default_rng(7421).uniform(size=(25, 2))
    x[0] = 0
    x[1] = 1
    cdf_ref = _bernstein_ref(x, cdf_grid)
    pdf_ref = 20 * _bernstein_ref(x, probs)
    for bpd in (
        BernsteinDistributionBV(cdf_grid),
        BernsteinDistribution(cdf_grid),
    ):
        assert_allclose(bpd.cdf(x), cdf_ref, rtol=1e-10)
        assert_allclose(bpd.pdf(x), pdf_ref, rtol=1e-10)
        # DataFrame with observations in rows
        assert_allclose(bpd.cdf(pd.DataFrame(x)), cdf_ref, rtol=1e-10)
        assert_allclose(bpd.pdf(pd.DataFrame(x)), pdf_ref, rtol=1e-10)

    # a single point is a 1-dim x with two elements
    bpd = BernsteinDistributionBV(cdf_grid)
    cdf_1 = bpd.cdf([0.3, 0.7])
    assert cdf_1.shape == (1,)
    assert_allclose(cdf_1, _bernstein_ref(np.array([[0.3, 0.7]]), cdf_grid))
    pdf_1 = bpd.pdf([0.3, 0.7])
    assert pdf_1.shape == (1,)
    assert_allclose(
        pdf_1, 20 * _bernstein_ref(np.array([[0.3, 0.7]]), probs), rtol=1e-10
    )


def test_bernstein_1d_points():
    # in the univariate case a 1-dim x is interpreted as different points
    probs = _cell_probs((7,), 5821)
    cdf_grid = _cdf_from_cells(probs)
    bpd = BernsteinDistribution(cdf_grid)
    x = np.linspace(0, 1, 9)
    cdf = bpd.cdf(x)
    pdf = bpd.pdf(x)
    assert cdf.shape == (9,)
    assert pdf.shape == (9,)
    assert_allclose(cdf, _bernstein_ref(x[:, None], cdf_grid), rtol=1e-10)
    assert_allclose(pdf, 7 * _bernstein_ref(x[:, None], probs), rtol=1e-10)


@pytest.mark.parametrize(
    "cells, cls",
    [
        ((6,), BernsteinDistribution),
        ((6,), BernsteinDistributionUV),
        ((4, 5), BernsteinDistribution),
        ((4, 5), BernsteinDistributionBV),
        ((3, 4, 3), BernsteinDistribution),
    ],
)
def test_bernstein_uniform(cells, cls):
    # uniform margins and independence, the cdf is the product of the
    # arguments and the pdf is one
    cdf_grid = np.ones(())
    for c in cells:
        cdf_grid = np.multiply.outer(cdf_grid, np.linspace(0, 1, c + 1))
    bpd = cls(cdf_grid)
    x = np.random.default_rng(3315).uniform(0.01, 0.99, size=(15, len(cells)))
    # the univariate class returns a column for a column x
    assert_allclose(np.ravel(bpd.cdf(x)), x.prod(1), rtol=1e-12)
    assert_allclose(np.ravel(bpd.pdf(x)), np.ones(len(x)), rtol=1e-12)
    assert_allclose(bpd.prob_grid, np.full(cells, 1 / np.prod(cells)), rtol=1e-12)


def test_bernstein_prob_grid_hand():
    # cell probabilities of a 2 x 3 grid, cdf computed by hand
    cdf_grid = np.array(
        [[0.0, 0.0, 0.0, 0.0], [0.0, 0.1, 0.3, 0.4], [0.0, 0.3, 0.7, 1.0]]
    )
    bpd = BernsteinDistribution(cdf_grid)
    assert_allclose(
        bpd.prob_grid, np.array([[0.1, 0.2, 0.1], [0.2, 0.2, 0.2]]), rtol=1e-12
    )
    assert bpd.k_grid_product == 6


def test_bernstein_from_data_hand_1d():
    # 6 observations, 4 bins [0, 1/4), [1/4, 1/2), [1/2, 3/4), [3/4, 1] with
    # counts 1, 1, 2, 2. A grid point with data on it counts the data in the
    # bin to its right.
    data = [0.0, 0.25, 0.5, 0.75, 1.0, 0.5]
    bpd = BernsteinDistribution.from_data(data, 4)
    assert bpd.k_dim == 1
    assert_allclose(bpd.cdf_grid, np.array([0, 1, 2, 4, 6]) / 6, rtol=1e-14)
    assert_allclose(bpd.prob_grid, np.array([1, 1, 2, 2]) / 6, rtol=1e-12)

    # 5 observations in 2 bins [0, 1/2) and [1/2, 1], counts 3 and 2
    data = np.array([0.1, 0.4, 0.4, 0.9, 1.0])
    for k_bins in (2, np.int64(2)):
        bpd = BernsteinDistribution.from_data(data, k_bins)
        assert_allclose(bpd.cdf_grid, [0, 0.6, 1.0], rtol=1e-14)

    # column of data
    bpd = BernsteinDistribution.from_data(data[:, None], 2)
    assert_allclose(bpd.cdf_grid, [0, 0.6, 1.0], rtol=1e-14)

    # the class that is used is the one of the classmethod
    bpd = BernsteinDistributionUV.from_data(data, 2)
    assert isinstance(bpd, BernsteinDistributionUV)
    assert_allclose(bpd.cdf(np.array([0.0, 1.0])), [0.0, 1.0], atol=1e-14)


@pytest.mark.parametrize("k_bins", [[2, 4], (2, 4), np.array([2, 4])])
def test_bernstein_from_data_hand_2d(k_bins):
    # bins are [0, 1/2), [1/2, 1] for the first and [0, 1/4), [1/4, 1/2),
    # [1/2, 3/4), [3/4, 1] for the second variable, cell index in bracket
    data = np.array(
        [
            [0.25, 0.0],  # (0, 0)
            [0.25, 0.3],  # (0, 1)
            [0.5, 0.3],  # (1, 1)
            [0.75, 0.6],  # (1, 2)
            [1.0, 1.0],  # (1, 3)
            [0.0, 0.9],  # (0, 3)
        ]
    )
    counts = np.array([[1, 1, 0, 1], [0, 1, 1, 1]])
    cdf_grid = np.zeros((3, 5))
    cdf_grid[1:, 1:] = counts.cumsum(0).cumsum(1) / 6

    bpd = BernsteinDistribution.from_data(data, k_bins)
    assert bpd.k_dim == 2
    assert bpd.cdf_grid.shape == (3, 5)
    assert_allclose(bpd.cdf_grid, cdf_grid, rtol=1e-14)
    assert_allclose(bpd.prob_grid, counts / 6, rtol=1e-12)


@pytest.mark.parametrize("k_bins", [5, 6, 9, 11, 13, 18, 30])
def test_bernstein_from_data_k_bins(k_bins):
    # For these numbers of bins, the second edge of
    # np.linspace(-1 / k_bins, 1, k_bins + 2) is not exactly 0 and from_data
    # raised an AssertionError.
    rng = np.random.default_rng(4113)
    data = np.concatenate([[0.0, 1.0], rng.uniform(size=198)])
    bpd = BernsteinDistribution.from_data(data, k_bins)
    # fraction of observations below the grid points, the last bin is closed
    grid = np.arange(k_bins + 1) / k_bins
    expected = np.array([np.mean(data < g) for g in grid])
    expected[-1] = 1.0
    assert bpd.cdf_grid.shape == (k_bins + 1,)
    assert_allclose(bpd.cdf_grid, expected, rtol=1e-12)


@pytest.mark.parametrize(
    "k_bins",
    [[3], (3,), np.array([3]), 3.0, np.float64(3), np.int32(3)],
    ids=["list", "tuple", "array", "float", "np_float64", "np_int32"],
)
def test_bernstein_from_data_k_bins_forms(k_bins):
    # a scalar or a sequence with one element is used for all variables,
    # 4 observations in [0, 1/3), [1/3, 2/3), [2/3, 1]: 1, 2 and 1
    data = np.array([0.25, 0.4, 0.5, 0.8])
    bpd = BernsteinDistribution.from_data(data, k_bins)
    assert_allclose(bpd.cdf_grid, [0, 0.25, 0.75, 1.0], rtol=1e-14)
    # the same bins in two variables, counts in the cells (0, 0), (1, 1),
    # (1, 0) and (2, 2)
    data2 = np.column_stack((data, data[[0, 1, 2, 3]] * [1, 1, 0.5, 1]))
    bpd = BernsteinDistribution.from_data(data2, k_bins)
    counts = np.zeros((3, 3))
    counts[0, 0] = counts[1, 1] = counts[1, 0] = counts[2, 2] = 1
    cdf_grid = np.zeros((4, 4))
    cdf_grid[1:, 1:] = counts.cumsum(0).cumsum(1) / 4
    assert_allclose(bpd.cdf_grid, cdf_grid, rtol=1e-14)


def test_bernstein_from_data_input():
    # integer data and DataFrame, data are converted to float, 0 is in the
    # first bin and 1 in the last one
    expected = [0, 0.5, 1.0]
    bpd = BernsteinDistribution.from_data([0, 1, 0, 1], 2)
    assert_allclose(bpd.cdf_grid, expected, rtol=1e-14)
    bpd = BernsteinDistribution.from_data(pd.Series([0, 1, 0, 1]), 2)
    assert_allclose(bpd.cdf_grid, expected, rtol=1e-14)
    frame = pd.DataFrame({"a": [0.1, 0.9], "b": [0.1, 0.4]})
    bpd = BernsteinDistribution.from_data(frame, [2, 2])
    # cells (0, 0) and (1, 0)
    assert_allclose(bpd.cdf_grid, [[0, 0, 0], [0, 0.5, 0.5], [0, 1.0, 1.0]], rtol=1e-14)

    with pytest.raises(ValueError, match="data must have ndim"):
        BernsteinDistribution.from_data(np.full((3, 2, 2), 0.5), 2)
    with pytest.raises(ValueError, match="k_bins needs to have 1 or 2"):
        BernsteinDistribution.from_data(np.full((3, 2), 0.5), [2, 3, 4])
    with pytest.raises(TypeError, match="k_bins"):
        BernsteinDistribution.from_data([0.5, 0.2], 2.5)
    with pytest.raises(TypeError, match="k_bins"):
        BernsteinDistribution.from_data([0.5, 0.2], "2")


@pytest.mark.parametrize("k_bins", [True, np.True_])
def test_bernstein_from_data_k_bins_true_deprecated(k_bins):
    data = np.array([0.25, 0.4, 0.5, 0.8])
    with pytest.warns(FutureWarning, match="k_bins of type bool is deprecated"):
        bpd = BernsteinDistribution.from_data(data, k_bins)
    # one bin, the uniform distribution
    assert_allclose(bpd.cdf_grid, [0, 1.0], rtol=1e-14)


@pytest.mark.parametrize(
    "k_bins", [False, np.False_, [False, False], np.array([2, False], dtype=object)]
)
def test_bernstein_from_data_k_bins_false(k_bins):
    # no bins, there is no distribution to return
    data = np.full((3, 2), 0.5)
    with pytest.raises(TypeError, match="positive integer, not False"):
        BernsteinDistribution.from_data(data, k_bins)


def test_bernstein_from_data_3d():
    # cdf on the grid is the fraction of observations below the grid point,
    # except that the upper end 1 includes the observations on it
    k_bins = [2, 3, 4]
    data = np.random.default_rng(8213).uniform(size=(60, 3))
    bpd = BernsteinDistribution.from_data(data, k_bins)
    assert bpd.cdf_grid.shape == (3, 4, 5)
    expected = np.empty((3, 4, 5))
    for idx in np.ndindex(*expected.shape):
        mask = np.ones(len(data), dtype=bool)
        for d, (i, m) in enumerate(zip(idx, k_bins, strict=True)):
            if i < m:
                mask &= data[:, d] < i / m
        expected[idx] = mask.mean()
    assert_allclose(bpd.cdf_grid, expected, rtol=1e-12, atol=1e-15)
    # a scalar k_bins is used for all variables
    bpd3 = BernsteinDistribution.from_data(data, 4)
    assert bpd3.cdf_grid.shape == (5, 5, 5)
    assert_allclose(bpd3.cdf_grid[-1, -1, -1], 1.0, rtol=1e-14)


@pytest.mark.parametrize("bad", [-0.01, 1.01])
def test_bernstein_from_data_outside_unit_interval(bad):
    with pytest.raises(ValueError, match="data needs to be in"):
        BernsteinDistribution.from_data([0.2, 0.4, bad], 2)


def test_bernstein_get_marginal():
    probs = _cell_probs((4, 5), 6034)
    cdf_grid = _cdf_from_cells(probs)
    bpd = BernsteinDistributionBV(cdf_grid)
    x = np.linspace(0, 1, 11)
    # the marginal cdf grids are the last column and the last row
    uv = [
        BernsteinDistributionUV(cdf_grid[:, -1]),
        BernsteinDistributionUV(cdf_grid[-1]),
    ]
    for idx in range(2):
        marg = bpd.get_marginal(idx)
        assert marg.k_dim == 1
        assert_allclose(marg.cdf_grid, uv[idx].cdf_grid, rtol=1e-12)
        assert_allclose(marg.cdf(x), uv[idx].cdf(x), rtol=1e-12, atol=1e-15)
        assert_allclose(marg.pdf(x), uv[idx].pdf(x), rtol=1e-12)
    # the margin of the cdf is the sum of the cell probabilities
    assert_allclose(bpd.get_marginal(0).prob_grid, probs.sum(1), rtol=1e-10)
    assert_allclose(bpd.get_marginal(1).prob_grid, probs.sum(0), rtol=1e-10)


def test_bernstein_get_marginal_3d():
    probs = _cell_probs((3, 4, 5), 9137)
    cdf_grid = _cdf_from_cells(probs)
    bpd = BernsteinDistribution(cdf_grid)
    # one index as int or in a list, several indices as list or tuple
    expected = {
        0: probs.sum((1, 2)),
        1: probs.sum((0, 2)),
        2: probs.sum((0, 1)),
        (0, 2): probs.sum(1),
        (1, 2): probs.sum(0),
        (0, 1): probs.sum(2),
    }
    for idx, prob in expected.items():
        for idx_in in (idx, list(idx) if isinstance(idx, tuple) else [idx]):
            marg = bpd.get_marginal(idx_in)
            assert marg.k_dim == np.ndim(prob)
            assert_allclose(marg.prob_grid, prob, rtol=1e-10)
    # the marginal cdf at points is the cdf of the full distribution with
    # 1 for the variables that are integrated out
    rng = np.random.default_rng(1129)
    x = rng.uniform(size=(8, 2))
    marg = bpd.get_marginal([0, 2])
    x3 = np.column_stack((x[:, 0], np.ones(8), x[:, 1]))
    assert_allclose(marg.cdf(x), bpd.cdf(x3), rtol=1e-10)


def test_bernstein_get_marginal_univariate():
    bpd = BernsteinDistribution(np.array([0, 0.2, 0.5, 1.0]))
    assert bpd.get_marginal(0) is bpd


def test_bernstein_bv_errors():
    # the bivariate class needs a 2-dim grid and bivariate x
    bpd = BernsteinDistributionBV(_cdf_from_cells(_cell_probs((3, 3), 1)))
    with pytest.raises(ValueError, match="x needs to be bivariate"):
        bpd.cdf(np.full((4, 3), 0.5))
    with pytest.raises(ValueError, match="x needs to be bivariate"):
        bpd.pdf([0.2, 0.5, 0.7])

    bpd3 = BernsteinDistributionBV(_cdf_from_cells(_cell_probs((3, 3, 3), 1)))
    with pytest.raises(ValueError, match="2-dimensional"):
        bpd3.cdf(np.full((4, 2), 0.5))
    with pytest.raises(ValueError, match="2-dimensional"):
        bpd3.pdf(np.full((4, 2), 0.5))


@pytest.mark.parametrize("cells", grid_cells)
def test_bernstein_rvs_shape(cells):
    # all the probability is in the last cell, the draws are in the unit
    # hypercube and concentrate in the corner at 1
    probs = np.full(cells, 1e-12)
    probs[(-1,) * len(cells)] = 1.0
    probs /= probs.sum()
    bpd = BernsteinDistribution(_cdf_from_cells(probs))
    rvs = bpd.rvs(500, rng=np.random.default_rng(12345))
    assert rvs.shape == (500, len(cells))
    assert np.all((rvs >= 0) & (rvs <= 1))
    # Beta(m, 1) with m <= 7 cells, P(x < 0.3) <= 0.3 ** 3
    assert np.mean(rvs > 0.3) > 0.9

    # same seed, same draws
    rvs2 = bpd.rvs(500, rng=np.random.default_rng(12345))
    assert_allclose(rvs2, rvs, rtol=1e-14)


class TestBernsteinBeta2d:

    @classmethod
    def setup_class(cls):
        grid = dt._Grid([91, 101])

        cop_tr = tra.TransfFrank
        args = (2,)
        ca = ArchimedeanCopula(cop_tr())
        distr1 = stats.beta(4, 3)
        distr2 = stats.beta(4, 4)  # (5, 2)
        cad = CopulaDistribution(ca, [distr1, distr2], cop_args=args)
        cdfv = cad.cdf(grid.x_flat, args)
        cdf_g = cdfv.reshape(grid.k_grid)

        cls.grid = grid
        cls.cdfv = cdfv
        cls.distr = cad
        cls.bpd = BernsteinDistributionBV(cdf_g)

    @pytest.mark.high_memory
    def test_basic(self):
        bpd = self.bpd
        distr = self.distr

        grid_eps = dt._Grid([51, 51], eps=1e-2)
        cdfv = distr.cdf(grid_eps.x_flat)
        cdf_bp = bpd.cdf(grid_eps.x_flat)
        assert_allclose(cdf_bp, cdfv, atol=0.01, rtol=0.01)
        assert_array_less(np.median(np.abs(cdf_bp - cdfv)), 0.05)

        pdfv = distr.pdf(grid_eps.x_flat)
        pdf_bp = bpd.pdf(grid_eps.x_flat)
        assert_allclose(pdf_bp, pdfv, atol=0.06, rtol=0.1)
        assert_array_less(np.median(np.abs(pdf_bp - pdfv)), 0.05)

    def test_rvs(self):
        rs = np.random.RandomState(3283271)
        rvs = self.bpd.rvs(100, rng=rs)
        assert len(rvs) == 100

        # the draws are in random order: the average of the first and of the
        # second half of the draws are the same. The largest difference of
        # the averages with 40000 draws and 30 other seeds was 0.0044, the
        # tolerance is 0.015. Without a shuffle
        # the difference of the means was 0.29 for the first variable.
        rvs = self.bpd.rvs(40000, rng=rs)
        assert_allclose(rvs[:20000].mean(0), rvs[20000:].mean(0), atol=0.015)

        # the two variables of an observation stay together. Correlation of
        # the cdf of the distribution (Hoeffding's formula on a midpoint
        # grid) against the correlation of the draws. The largest deviation
        # over 30 other seeds was 0.014, the tolerance is 0.03.
        m = 40
        x = (np.arange(m) + 0.5) / m
        xx, yy = np.meshgrid(x, x, indexing="ij")
        cdf = self.bpd.cdf(np.column_stack((xx.ravel(), yy.ravel())))
        cdf = cdf.reshape(m, m)
        cdf_1 = self.bpd.cdf(np.column_stack((x, np.ones(m))))
        cdf_2 = self.bpd.cdf(np.column_stack((np.ones(m), x)))
        cov = (cdf - np.outer(cdf_1, cdf_2)).mean()
        var = [
            (2 * x * (1 - c)).mean() - (1 - c).mean() ** 2 for c in (cdf_1, cdf_2)
        ]
        corr = cov / np.sqrt(var[0] * var[1])
        assert_allclose(np.corrcoef(rvs.T)[0, 1], corr, atol=0.03)


class TestBernsteinBeta2dd(TestBernsteinBeta2d):

    @classmethod
    def setup_class(cls):
        grid = dt._Grid([91, 101])

        cop_tr = tra.TransfFrank
        args = (2,)
        ca = ArchimedeanCopula(cop_tr())
        distr1 = stats.beta(4, 3)
        distr2 = stats.beta(4, 4)  # (5, 2)
        cad = CopulaDistribution(ca, [distr1, distr2], cop_args=args)
        cdfv = cad.cdf(grid.x_flat, args)
        cdf_g = cdfv.reshape(grid.k_grid)

        cls.grid = grid
        cls.cdfv = cdfv
        cls.distr = cad
        cls.bpd = BernsteinDistribution(cdf_g)


def test_bernstein_from_data_r():
    # R bde: vitale. The bins are (k / m, (k + 1) / m] there and
    # [k / m, (k + 1) / m) here, there are no data on the edges
    res = RESULTS_R["bernstein_1d"]
    data = macrodata.load_pandas().data["unemp"].to_numpy() / 12
    bpd = BernsteinDistribution.from_data(data, res["k_bins"])
    assert_allclose(bpd.pdf(res["x"]), res["pdf"], rtol=1e-12)
    assert_allclose(bpd.cdf(res["x"]), res["cdf"], rtol=1e-10)


@pytest.mark.parametrize("name, nobs", [("bernstein_2d", 200), ("bernstein_3d", 30)])
def test_bernstein_copula_from_data_r(name, nobs):
    # 2 variables: R subcopem2D, Bcopula. 3 variables: R copula, the empirical
    # beta copula is the Bernstein copula with nobs bins
    res = RESULTS_R[name]
    x = np.array(res["x"])
    data = macrodata.load_pandas().data[["realcons", "realinv", "realgdp"]]
    data = np.diff(np.log(data.to_numpy()), axis=0)[:nobs, : x.shape[1]]
    # the empirical copula counts ranks / nobs <= u, from_data counts data < u
    u = (stats.rankdata(data, axis=0) - 0.5) / nobs
    bpd = BernsteinDistribution.from_data(u, res["k_bins"])
    assert_allclose(bpd.pdf(x), res["pdf"], rtol=1e-11)
    assert_allclose(bpd.cdf(x), res["cdf"], rtol=1e-11)
