import warnings

import numpy as np
from numpy.testing import assert_allclose
import pandas as pd
import pytest
from scipy.linalg import null_space, toeplitz

from statsmodels.gam.api import BSplines, CyclicCubicSplines
from statsmodels.tools import linalg
from statsmodels.tools.sm_exceptions import SingularMatrixWarning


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


@pytest.mark.parametrize(
    "m",
    [2.0, np.float64(2), np.array(2.0), [2.0], 2],
    ids=["float", "float64", "0-d", "list", "int"],
)
def test_logdet_symm_1x1_deprecated(m):
    # a scalar or a 1-d m with one element is a 1 by 1 matrix
    with pytest.warns(FutureWarning, match="A scalar or 1-d m") as record:
        result = linalg.logdet_symm(m)
    assert record[0].filename == __file__
    assert_allclose(result, np.log(2.0), rtol=1e-15)


@pytest.mark.parametrize(
    "m",
    [np.ones((2, 2, 2)), np.array([1.0, 2.0]), np.empty(0), "2", 2 + 1j, None],
    ids=["3d", "1d", "empty", "str", "complex", "None"],
)
def test_logdet_symm_not_2d_raises(m):
    with pytest.raises((TypeError, ValueError), match="m "):
        linalg.logdet_symm(m)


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
    "r", [np.array([[0.3]]), np.array([[0.3, 0.2]]), np.array([[0.3], [0.2]])]
)
def test_stationary_solve_2d_r_single_observation_deprecated(r):
    # r is not used in a 1 by 1 system
    b = np.array([3.0])
    with pytest.warns(FutureWarning, match="A 2-d r is deprecated") as record:
        x = linalg.stationary_solve(r, b)
    assert record[0].filename == __file__
    assert_allclose(x, b, rtol=1e-15)


@pytest.mark.parametrize("b", [np.empty(0), np.empty((0, 2))])
def test_stationary_solve_empty_deprecated(b):
    with pytest.warns(FutureWarning, match="An empty b is deprecated") as record:
        x = linalg.stationary_solve(np.array([0.3]), b)
    assert record[0].filename == __file__
    assert x.shape == b.shape


@pytest.mark.parametrize(
    "dtype", ["bool", "int8", "uint8", "intp", "float32", "float64"]
)
def test_stationary_solve_dtype(dtype):
    b = np.array([1, 0, 1, 1])
    r = np.array([0.5, 0.25, 0.0])
    expected = np.linalg.solve(toeplitz(np.r_[1, r]), b)
    # A nonzero bool r, a correlation of 1, always gives a singular matrix
    r_int = np.array([0, 0, 0] if dtype == "bool" else [2, 0, 1])
    expected_int = np.linalg.solve(toeplitz(np.r_[1, r_int]), b)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        x = linalg.stationary_solve(r, b.astype(dtype))
        x_int = linalg.stationary_solve(r_int.astype(dtype), b)
    assert x.dtype == x_int.dtype == np.float64
    assert_allclose(x, expected, rtol=1e-12, atol=1e-14)
    assert_allclose(x_int, expected_int, rtol=1e-12, atol=1e-14)


def test_stationary_solve_indefinite():
    # Moment estimates of the correlations need not give a positive definite
    # matrix, the solution is still that of the linear system
    rng = np.random.default_rng(1129)
    r = np.array([0.9, 0.1, 0.0, 0.0, 0.0])
    b = rng.standard_normal((6, 2))
    tmat = toeplitz(np.r_[1, r])
    assert np.linalg.eigvalsh(tmat)[0] < -0.1
    assert_allclose(linalg.stationary_solve(r, b), np.linalg.solve(tmat, b), rtol=1e-10)


def test_stationary_solve_complex():
    # The matrix is symmetric and not Hermitian if r is complex
    rng = np.random.default_rng(1130)
    r = np.array([0.4 + 0.1j, 0.2 - 0.3j, 0.1j])
    b = rng.standard_normal((4, 2)) + 1j * rng.standard_normal((4, 2))
    c = np.r_[1, r]
    expected = np.linalg.solve(toeplitz(c, c), b)
    assert_allclose(linalg.stationary_solve(r, b), expected, rtol=1e-10)


@pytest.mark.parametrize("ncols", [None, 2])
@pytest.mark.parametrize("r1", [1.0, -1.0])
def test_stationary_solve_singular(r1, ncols):
    shape = (4,) if ncols is None else (4, ncols)
    b = np.random.default_rng(1131).standard_normal(shape)
    with pytest.warns(SingularMatrixWarning, match="is singular"):
        x = linalg.stationary_solve(r1 ** np.arange(1, 4), b)
    assert x.shape == shape
    assert np.isnan(x).all()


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


@pytest.mark.filterwarnings("ignore:The nullspace keyword of matrix_sqrt:FutureWarning")
@pytest.mark.parametrize("full", [False, True])
@pytest.mark.parametrize("rank", [3, 5], ids=["singular", "full_rank"])
def test_matrix_sqrt_nullspace(rank, full):
    q, _, s = _psd_matrix(rank)
    msqrt = linalg.matrix_sqrt(s, full=full, nullspace=True, threshold=1e-10)
    # the eigenvectors of the zero eigenvalues span the null space; atol for
    # the elements that are zero, which are rounding noise in the SVD
    proj = q[:, rank:] @ q[:, rank:].T
    if full:
        # the orthogonal projection onto the null space
        assert msqrt.shape == (5, 5)
        assert_allclose(msqrt, proj, rtol=1e-12, atol=1e-13)
    else:
        # an orthonormal basis, one row for each zero eigenvalue
        assert msqrt.shape == (5 - rank, 5)
        assert_allclose(msqrt @ msqrt.T, np.eye(5 - rank), rtol=1e-12, atol=1e-13)
        assert_allclose(msqrt.T @ msqrt, proj, rtol=1e-12, atol=1e-13)


@pytest.mark.filterwarnings("ignore:The nullspace keyword of matrix_sqrt:FutureWarning")
@pytest.mark.parametrize("threshold", [0.0, 2.0])
def test_matrix_sqrt_nullspace_threshold(threshold):
    # A singular value that is not larger than the threshold, also one equal
    # to it, is dropped from the square root and kept in the null space, so
    # that every singular value is in one of them
    d = np.array([4.0, 1.0, 0.0])
    kept = d > threshold
    msqrt = linalg.matrix_sqrt(np.diag(d), threshold=threshold)
    basis = linalg.matrix_sqrt(np.diag(d), nullspace=True, threshold=threshold)
    assert msqrt.shape == (kept.sum(), 3)
    assert basis.shape == ((~kept).sum(), 3)
    # atol for the elements that are exactly zero
    assert_allclose(msqrt.T @ msqrt, np.diag(d * kept), rtol=1e-15, atol=1e-15)
    assert_allclose(basis.T @ basis, np.diag(~kept * 1.0), rtol=1e-15, atol=1e-15)


@pytest.mark.filterwarnings("ignore:The nullspace keyword of matrix_sqrt:FutureWarning")
@pytest.mark.parametrize("full", [False, True])
def test_matrix_sqrt_nullspace_inverse(full):
    # the null space has no inverse square root
    _, _, s = _psd_matrix(3)
    with pytest.raises(ValueError, match="inverse cannot be True if nullspace"):
        linalg.matrix_sqrt(s, inverse=True, full=full, nullspace=True)


@pytest.mark.filterwarnings("ignore:The nullspace keyword of matrix_sqrt:FutureWarning")
@pytest.mark.parametrize("full", [False, True])
def test_matrix_sqrt_nullspace_inverse_full_rank_deprecated(full):
    # the null space of a full rank matrix is empty, with or without inverse
    _, _, s = _psd_matrix(5)
    expected = linalg.matrix_sqrt(s, full=full, nullspace=True)
    assert expected.shape == ((5, 5) if full else (0, 5))
    assert_allclose(expected, np.zeros(expected.shape), atol=0)
    with pytest.warns(FutureWarning, match="inverse=True with nullspace") as record:
        result = linalg.matrix_sqrt(s, inverse=True, full=full, nullspace=True)
    assert record[-1].filename == __file__
    assert_allclose(result, expected, atol=0)


def test_matrix_sqrt_nullspace_deprecated():
    _, d, s = _psd_matrix(3)
    with pytest.warns(
        FutureWarning, match="The nullspace keyword of matrix_sqrt is deprecated"
    ) as record:
        basis = linalg.matrix_sqrt(s, nullspace=True, threshold=1e-10)
    # the warning points at the caller
    assert record[0].filename == __file__
    # scipy's null_space returns the basis as columns, and its threshold is
    # relative to the largest singular value; atol for the elements that are
    # zero, which are rounding noise
    expected = null_space(s, rcond=1e-10 / d.max())
    assert_allclose(basis.T @ basis, expected @ expected.T, rtol=1e-12, atol=1e-13)


def test_matrix_sqrt_array_like():
    _, _, s = _psd_matrix(5)
    assert_allclose(linalg.matrix_sqrt(s.tolist()), linalg.matrix_sqrt(s), rtol=1e-15)


@pytest.mark.parametrize(
    "mat",
    [np.diag([1.0, -1.0]), np.array([[1.0, 2.0], [2.0, 1.0]])],
    ids=["diagonal", "full"],
)
def test_matrix_sqrt_indefinite(mat):
    with pytest.warns(SingularMatrixWarning, match="negative eigenvalues"):
        msqrt = linalg.matrix_sqrt(mat)
    # the square root is that of |S|, which has the absolute eigenvalues of S;
    # atol because |S| of the diagonal matrix has exact zeros
    eigvals, eigvecs = np.linalg.eigh(mat)
    abs_mat = (eigvecs * np.abs(eigvals)) @ eigvecs.T
    assert_allclose(msqrt.T @ msqrt, abs_mat, rtol=1e-12, atol=1e-14)


@pytest.mark.parametrize(
    "smoother, kwds",
    [(BSplines, {"degree": [3, 3]}), (CyclicCubicSplines, {})],
    ids=["BSplines", "CyclicCubicSplines"],
)
def test_matrix_sqrt_gam_penalty_no_warning(smoother, kwds):
    # The penalty matrices of GAM smoothers are singular, and the rounding
    # errors of their zero eigenvalues can be negative, down to -2e-13 for
    # these, which is far below -threshold. They are positive semi-definite
    # and must not warn.
    rng = np.random.default_rng(0)
    x = rng.uniform(-1, 1, (200, 2))
    for penalty in smoother(x, df=[10, 8], **kwds).penalty_matrices:
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            msqrt = linalg.matrix_sqrt(penalty)
        # atol relative to the largest element for the near-zero elements
        atol = 1e-10 * np.abs(penalty).max()
        assert_allclose(msqrt.T @ msqrt, penalty, rtol=1e-10, atol=atol)


@pytest.mark.parametrize("scale", [1e-20, 1.0, 1e20])
@pytest.mark.parametrize("rank", [5, 3, 1])
def test_matrix_sqrt_default_threshold(rank, scale):
    # The default threshold is relative to the largest singular value, so the
    # number of rows is the rank that numpy.linalg.matrix_rank and OLS report
    # whatever the scale. The threshold of 1e-15 dropped every singular value
    # of the small matrix and kept the rounding errors of the zero singular
    # values of the others, which inverse amplified
    q, d, s = _psd_matrix(rank)
    mat = scale * s
    msqrt = linalg.matrix_sqrt(mat)
    assert msqrt.shape == (rank, 5)
    assert np.linalg.matrix_rank(mat) == rank
    # atol for the elements that are zero, which are rounding noise
    assert_allclose(msqrt.T @ msqrt, mat, rtol=1e-12, atol=1e-14 * scale)
    inv = linalg.matrix_sqrt(mat, inverse=True)
    assert inv.shape == (rank, 5)
    qr = q[:, :rank]
    expected = (qr / (scale * d[:rank])) @ qr.T
    assert_allclose(inv.T @ inv, expected, rtol=1e-12, atol=1e-12 / scale)


@pytest.mark.parametrize("scale", [1e-20, 1.0, 1e20])
def test_matrix_sqrt_nullspace_default_threshold(scale):
    # The default threshold is that of scipy.linalg.null_space
    _, _, s = _psd_matrix(3)
    mat = scale * s
    with pytest.warns(FutureWarning, match="nullspace keyword"):
        basis = linalg.matrix_sqrt(mat, nullspace=True)
    expected = null_space(mat)
    assert basis.shape == (2, 5)
    assert_allclose(basis.T @ basis, expected @ expected.T, rtol=1e-12, atol=1e-13)
