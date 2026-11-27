"""Linear algebra solvers and other helpers."""

import numpy as np

__all__ = ["logdet_symm", "matrix_sqrt", "stationary_solve", "transf_constraints"]

from statsmodels.tools.sm_exceptions import SingularMatrixWarning
from statsmodels.tools.validation import array_like


def logdet_symm(m, check_symm=False):
    """
    Return log(det(m)) asserting positive definiteness of m

    Parameters
    ----------
    m : array_like
        2d array that is positive-definite (and symmetric)

        .. versionchanged:: 0.16.0

           A list or another array_like is converted to an array. It raised
           an AttributeError.
    check_symm : bool, optional
        If True, check that `m` is symmetric before factorizing.

    Returns
    -------
    logdet : float
        The log-determinant of m.

    """
    from scipy import linalg

    m = array_like(m, "m", dtype=None, shape=(None, None), writeable=False)
    if check_symm:
        if not np.all(m == m.T):  # would be nice to short-circuit check
            raise ValueError("m is not symmetric.")
    c, _ = linalg.cho_factor(m, lower=True)
    return 2 * np.sum(np.log(c.diagonal()))


def stationary_solve(r, b):
    """
    Solve a linear system for a Toeplitz correlation matrix

    A Toeplitz correlation matrix represents the covariance of a
    stationary series with unit variance.

    Parameters
    ----------
    r : array_like
        A vector describing the coefficient matrix.  r[0] is the first
        band next to the diagonal, r[1] is the second band, etc.

        .. versionchanged:: 0.16.0

           A list or another 1-d array_like is converted to an array. A list
           or tuple raised a TypeError, and a Series with an index other
           than 0, 1, ... raised a KeyError.
    b : ndarray
        The right-hand side for which we are solving, i.e., we solve
        Tx = b and return x, where T is the Toeplitz coefficient matrix.

    Returns
    -------
    x : ndarray
        The solution to the linear system.

    """
    r = array_like(r, "r", dtype=None, shape=(None,), writeable=False)
    db = r[0:1]

    dim = b.ndim
    if b.ndim == 1:
        b = b[:, None]
    x = b[0:1, :]

    for j in range(1, len(b)):
        rf = r[0:j][::-1]
        a = (b[j, :] - np.dot(rf, x)) / (1 - np.dot(rf, db[::-1]))
        z = x - np.outer(db[::-1], a)
        x = np.concatenate((z, a[None, :]), axis=0)

        if j == len(b) - 1:
            break

        rn = r[j]
        a = (rn - np.dot(rf, db)) / (1 - np.dot(rf, db[::-1]))
        z = db - a * db[::-1]
        db = np.concatenate((z, np.r_[a]))

    if dim == 1:
        x = x[:, 0]

    return x


def transf_constraints(constraints):
    """
    Use QR to get transformation matrix to impose constraint

    Parameters
    ----------
    constraints : ndarray
        2-d restriction matrix with shape (m, k), one constraint per row. It
        needs to have full row rank.

    Returns
    -------
    transf : ndarray
        transformation matrix to reparameterize so that constraint is
        imposed. It has shape (k, k - m) and orthonormal columns that span
        the null space of `constraints`.

    Notes
    -----
    This is currently an internal helper function for GAM.
    API not stable and will most likely change.

    The code for this function was taken from patsy spline handling, and
    corresponds to the reparameterization used by Wood in R's mgcv package.

    See Also
    --------
    statsmodels.base._constraints.TransformRestriction : class to impose
        constraints by reparameterization used by `_fit_constrained`.

    """
    from scipy import linalg

    m = constraints.shape[0]
    q, _ = linalg.qr(np.transpose(constraints))
    transf = q[:, m:]
    return transf


def matrix_sqrt(mat, inverse=False, full=False, nullspace=False, threshold=1e-15):
    """
    Matrix square root for symmetric matrices

    Usage is for decomposing a covariance function S into a square root R
    such that

        R' R = S if inverse is False, or
        R' R = pinv(S) if inverse is True

    Parameters
    ----------
    mat : array_like, 2-d square
        symmetric square matrix for which square root or inverse square
        root is computed.
        There is no checking for whether the matrix is symmetric.
        A warning is issued if some singular values are negative, i.e.
        below the negative of the threshold.
    inverse : bool, optional
        If False (default), then the matrix square root is returned.
        If inverse is True, then the matrix square root of the inverse
        matrix is returned.
    full : bool, optional
        If full is False (default), then the square root has one row for
        each singular value that is kept, so it has fewer rows than columns
        if the matrix is singular. If full is True, then the square root is
        the square matrix ``U diag(sqrt(s)) V``, or ``U diag(1 / sqrt(s)) V``
        if inverse is True, from the singular value decomposition
        ``mat = U diag(s) V``, which is symmetric if `mat` is positive
        semi-definite.
    nullspace : bool, optional
        If nullspace is true, then the matrix square root of the null space
        of the matrix is returned.
    threshold : float, optional
        Singular values that are not larger than the threshold are treated as
        zero and dropped. If nullspace is true, then only the singular values
        below the threshold are kept.

    Returns
    -------
    msqrt : ndarray
        matrix square root or square root of inverse matrix. It has shape
        (r, n) if full is False, where n is the size of `mat` and r is the
        number of singular values kept, and (n, n) if full is True.

    """
    # see also scipy.linalg null_space
    u, s, v = np.linalg.svd(mat)
    if np.any(s < -threshold):
        import warnings

        warnings.warn(
            "some singular values are negative", SingularMatrixWarning, stacklevel=2
        )

    if not nullspace:
        mask = s > threshold
        s[s < threshold] = 0
    else:
        mask = s < threshold
        s[s > threshold] = 0

    sqrt_s = np.sqrt(s[mask])
    if inverse:
        sqrt_s = 1 / np.sqrt(s[mask])

    if full:
        b = np.dot(u[:, mask], np.dot(np.diag(sqrt_s), v[mask]))
    else:
        b = np.dot(np.diag(sqrt_s), v[mask])
    return b
