import numpy as np
from numpy.testing import assert_allclose
import pandas as pd
import pytest
from scipy.linalg import null_space, toeplitz

from statsmodels.tools import linalg


@pytest.mark.parametrize("check_symm", [False, True])
def test_logdet_symm(check_symm):
    rng = np.random.default_rng(20261127)
    a = rng.standard_normal((6, 6))
    m = a @ a.T + np.eye(6)
    # make it exactly symmetric, a @ a.T can differ in the last bit
    m = (m + m.T) / 2
    sign, expected = np.linalg.slogdet(m)
    assert sign == 1
    assert_allclose(linalg.logdet_symm(m, check_symm=check_symm), expected, rtol=1e-12)


@pytest.mark.parametrize("check_symm", [False, True])
@pytest.mark.parametrize(
    "convert",
    [lambda m: m.tolist(), lambda m: tuple(map(tuple, m)), pd.DataFrame],
    ids=["list", "tuple", "DataFrame"],
)
def test_logdet_symm_array_like(convert, check_symm):
    m = np.array([[4.0, 1.0, 0.5], [1.0, 3.0, 0.2], [0.5, 0.2, 2.0]])
    expected = linalg.logdet_symm(m, check_symm=check_symm)
    actual = linalg.logdet_symm(convert(m), check_symm=check_symm)
    assert_allclose(actual, expected, rtol=1e-15)
    assert_allclose(expected, np.linalg.slogdet(m)[1], rtol=1e-13)


def test_logdet_symm_diagonal():
    m = np.diag([0.5, 2.0, 3.0])
    assert_allclose(linalg.logdet_symm(m), np.log(3.0), rtol=1e-13)


def test_logdet_symm_not_symmetric():
    m = np.array([[2.0, 0.5], [0.4, 2.0]])
    with pytest.raises(ValueError, match="m is not symmetric"):
        linalg.logdet_symm(m, check_symm=True)


def test_stationary_solve_1d():
    rs = np.random.RandomState(283821)
    b = rs.uniform(size=10)
    r = rs.uniform(size=9)
    t = np.concatenate((np.r_[1], r))
    tmat = toeplitz(t)
    soln = np.linalg.solve(tmat, b)
    soln1 = linalg.stationary_solve(r, b)
    assert_allclose(soln, soln1, rtol=1e-5, atol=1e-5)


def test_stationary_solve_2d():
    rs = np.random.RandomState(283822)
    b = rs.uniform(size=(10, 2))
    r = rs.uniform(size=9)
    t = np.concatenate((np.r_[1], r))
    tmat = toeplitz(t)
    soln = np.linalg.solve(tmat, b)
    soln1 = linalg.stationary_solve(r, b)
    assert_allclose(soln, soln1, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("ncols", [None, 3])
@pytest.mark.parametrize("extra", [0, 1], ids=["exact_r", "long_r"])
def test_stationary_solve_ar1(ncols, extra):
    # The correlation matrix of an AR(1) with coefficient phi has a
    # tridiagonal inverse: (1 - phi**2) * inv(T) has 1 at both ends of the
    # diagonal, 1 + phi**2 inside, and -phi next to the diagonal. GEE passes
    # an r with one more element than needed, which is ignored.
    rng = np.random.default_rng(1127)
    nobs, phi = 8, 0.6
    shape = (nobs,) if ncols is None else (nobs, ncols)
    b = rng.standard_normal(shape)
    r = phi ** np.arange(1, nobs + extra)
    diag = np.full(nobs, 1 + phi**2)
    diag[[0, -1]] = 1
    tinv = (np.diag(diag) - phi * np.eye(nobs, k=1) - phi * np.eye(nobs, k=-1)) / (
        1 - phi**2
    )
    x = linalg.stationary_solve(r, b)
    assert x.shape == shape
    assert_allclose(x, tinv @ b, rtol=1e-10)


@pytest.mark.parametrize(
    "convert",
    [list, tuple, lambda r: pd.Series(r, index=np.arange(10, 10 + len(r)))],
    ids=["list", "tuple", "Series"],
)
def test_stationary_solve_array_like(convert):
    rng = np.random.default_rng(1128)
    r = 0.6 ** np.arange(1, 6)
    b = rng.standard_normal(6)
    expected = linalg.stationary_solve(r, b)
    assert_allclose(linalg.stationary_solve(convert(r), b), expected, rtol=1e-15)
    assert_allclose(expected, np.linalg.solve(toeplitz(np.r_[1, r]), b), rtol=1e-10)


@pytest.mark.parametrize("b", [np.array([2.5]), np.array([[2.5, -1.0]])])
def test_stationary_solve_single_observation(b):
    # A 1 x 1 correlation matrix is 1, so the solution is b itself
    x = linalg.stationary_solve(np.array([0.3]), b)
    assert x.shape == b.shape
    assert_allclose(x, b, rtol=1e-15)


@pytest.mark.parametrize(
    "constraints",
    [
        np.full((1, 5), 0.2),
        np.array([[1.0, 1.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 1.0, 1.0]]),
    ],
    ids=["center", "two_rows"],
)
def test_transf_constraints(constraints):
    m, k = constraints.shape
    transf = linalg.transf_constraints(constraints)
    assert transf.shape == (k, k - m)
    # the columns are orthonormal, satisfy the constraints and span the null
    # space of the constraints; the target is exactly zero, so atol is used
    assert_allclose(transf.T @ transf, np.eye(k - m), rtol=1e-12, atol=1e-14)
    assert_allclose(constraints @ transf, 0, atol=1e-14)
    basis = null_space(constraints)
    assert_allclose(transf @ transf.T, basis @ basis.T, rtol=1e-12, atol=1e-14)


def _psd_matrix(rank):
    # S = Q diag(d) Q' with known eigenvectors and eigenvalues
    rng = np.random.default_rng(2026)
    q, _ = np.linalg.qr(rng.standard_normal((5, 5)))
    d = np.array([4.0, 2.0, 1.0, 0.5, 0.25])
    d[rank:] = 0
    return q, d, (q * d) @ q.T


@pytest.mark.parametrize("full", [False, True])
@pytest.mark.parametrize("rank", [5, 3], ids=["full_rank", "singular"])
def test_matrix_sqrt(rank, full):
    q, d, s = _psd_matrix(rank)
    # the zero eigenvalues of the singular matrix are rounding noise in the SVD
    threshold = 1e-10 if rank < 5 else 1e-15
    msqrt = linalg.matrix_sqrt(s, full=full, threshold=threshold)
    assert msqrt.shape == ((5, 5) if full else (rank, 5))
    assert_allclose(msqrt.T @ msqrt, s, rtol=1e-12, atol=1e-14)
    if full:
        # the symmetric square root Q diag(sqrt(d)) Q'
        assert_allclose(msqrt, (q * np.sqrt(d)) @ q.T, rtol=1e-12, atol=1e-14)


@pytest.mark.parametrize("full", [False, True])
@pytest.mark.parametrize("rank", [5, 3], ids=["full_rank", "singular"])
def test_matrix_sqrt_inverse(rank, full):
    q, d, s = _psd_matrix(rank)
    threshold = 1e-10 if rank < 5 else 1e-15
    msqrt = linalg.matrix_sqrt(s, inverse=True, full=full, threshold=threshold)
    assert msqrt.shape == ((5, 5) if full else (rank, 5))
    # pinv(S) = Q diag(1 / d) Q' over the nonzero eigenvalues
    dinv = np.zeros_like(d)
    dinv[:rank] = 1 / d[:rank]
    assert_allclose(msqrt.T @ msqrt, (q * dinv) @ q.T, rtol=1e-12, atol=1e-13)
    if full:
        expected = (q * np.sqrt(dinv)) @ q.T
        assert_allclose(msqrt, expected, rtol=1e-12, atol=1e-13)


@pytest.mark.parametrize("full", [False, True])
def test_matrix_sqrt_nullspace(full):
    q, _, s = _psd_matrix(3)
    msqrt = linalg.matrix_sqrt(s, full=full, nullspace=True, threshold=1e-10)
    # one row for each of the two zero eigenvalues, and the rows are in the
    # null space, orthogonal to the eigenvectors of the nonzero eigenvalues
    assert msqrt.shape == ((5, 5) if full else (2, 5))
    assert_allclose(msqrt @ q[:, :3], 0, atol=1e-12)


def test_matrix_sqrt_array_like():
    _, _, s = _psd_matrix(5)
    assert_allclose(linalg.matrix_sqrt(s.tolist()), linalg.matrix_sqrt(s), rtol=1e-15)
