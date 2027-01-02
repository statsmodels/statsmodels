"""Linear algebra solvers and other helpers."""

import warnings

import numpy as np

__all__ = ["logdet_symm", "matrix_sqrt", "stationary_solve", "transf_constraints"]

from statsmodels.tools._decorators import _returns_python_scalars
from statsmodels.tools._lstsq import default_rcond
from statsmodels.tools._validation import array_like
from statsmodels.tools.sm_exceptions import (
    SingularMatrixWarning,
    _stacklevel_outside_statsmodels,
)


@_returns_python_scalars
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

        .. deprecated:: 0.16.0

           A scalar or a 1-d array with one element is used as a 1 by 1 matrix
           and gives a ``FutureWarning``. It will raise a ``ValueError`` in
           statsmodels 0.18.
    check_symm : bool, optional
        If True, check that `m` is symmetric before factorizing.

    Returns
    -------
    logdet : float
        The log-determinant of m.

    """
    from scipy import linalg

    value = np.asarray(m)
    if value.ndim < 2 and value.size == 1 and value.dtype.kind in "biuf":
        warnings.warn(
            "A scalar or 1-d m with one element is deprecated and will raise a "
            "ValueError in statsmodels 0.18. It is used as a 1 by 1 matrix. "
            "Pass np.atleast_2d(m) instead.",
            FutureWarning,
            stacklevel=_stacklevel_outside_statsmodels(),
        )
        m = np.atleast_2d(value)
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

        .. deprecated:: 0.16.0

           A 2-d `r` for a system with one equation, which does not use `r`,
           gives a ``FutureWarning``. It will raise a ``ValueError`` in
           statsmodels 0.18.
    b : ndarray
        The right-hand side for which we are solving, i.e., we solve
        Tx = b and return x, where T is the Toeplitz coefficient matrix.

        .. deprecated:: 0.16.0

           An empty `b` gives an empty solution and a ``FutureWarning``. It
           will raise a ``ValueError`` in statsmodels 0.18.

    Returns
    -------
    x : ndarray
        The solution to the linear system. It is NaN, with a
        SingularMatrixWarning, if T or one of its leading submatrices is
        singular.

        .. versionchanged:: 0.16.0

           The solution is float64 if `r` and `b` are float32. It was float32.

    Notes
    -----
    The system is solved by Levinson recursion, see
    `scipy.linalg.solve_toeplitz`.
    """
    from scipy import linalg

    b = array_like(b, "b", dtype=np.floating, writeable=False)
    if len(b) == 1 and np.ndim(r) == 2:
        warnings.warn(
            "A 2-d r is deprecated and will raise a ValueError in statsmodels "
            "0.18. A system with one equation does not use r. Pass a 1-d r "
            "instead.",
            FutureWarning,
            stacklevel=_stacklevel_outside_statsmodels(),
        )
        r = np.ravel(r)
    r = array_like(r, "r", dtype=None, shape=(None,), writeable=False)
    if len(b) == 0:
        warnings.warn(
            "An empty b is deprecated and will raise a ValueError in "
            "statsmodels 0.18. The solution is empty. Do not call "
            "stationary_solve for a system without equations.",
            FutureWarning,
            stacklevel=_stacklevel_outside_statsmodels(),
        )
        return np.zeros(b.shape)
    # Elements of r beyond the dimension of the matrix are ignored
    c = np.r_[1.0, r[: len(b) - 1]]
    try:
        # c is also passed as the first row, since the default is its conjugate
        return linalg.solve_toeplitz((c, c), b, check_finite=False)
    except np.linalg.LinAlgError:
        warnings.warn(
            "The Toeplitz correlation matrix or one of its leading submatrices "
            "is singular, the solution is NaN.",
            SingularMatrixWarning,
            stacklevel=_stacklevel_outside_statsmodels(),
        )
        return np.full(b.shape, np.nan)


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
    corresponds to the reparameterization used by Wood (2006).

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


def matrix_sqrt(mat, inverse=False, full=False, nullspace=False, threshold=None):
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
        A warning is issued if some eigenvalues are negative, i.e. below
        the negative of the larger of the threshold and ``n * eps * max(s)``,
        where n is the size of `mat` and s are its singular values. The
        singular values of a symmetric matrix are the absolute values of its
        eigenvalues, so the result is then that of the absolute value
        ``|S|`` of the matrix, which has the absolute eigenvalues of S:
        ``R' R = |S|``, or ``R' R = pinv(|S|)`` if inverse is True.

        .. versionchanged:: 0.16.0

           The warning is issued. The check compared the singular values,
           which are never negative, with the threshold, so it never warned.
           The eigenvalues need a square `mat`, and one that is not square
           raises a ``LinAlgError``.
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
        If nullspace is True, then an orthonormal basis of the null space of
        the matrix is returned instead of a square root. Its rows are the
        right singular vectors of the singular values that are treated as
        zero, which are the eigenvectors of the eigenvalues treated as zero
        if `mat` is symmetric. The basis R has ``R R' = I``, and ``R' R`` is
        the orthogonal projection onto the null space. If full is True, then
        the projection ``R' R`` is returned. inverse must be False.

        .. deprecated:: 0.16.0

           inverse True is ignored, with a ``FutureWarning``, if the null
           space is empty. It will raise a ``ValueError`` in statsmodels 0.18.

        .. versionchanged:: 0.16.0

           The basis is returned. Its rows were multiplied by the square
           roots of the singular values, which are close to zero, so the
           result was close to zero, or by their inverses if inverse was
           True, which amplified rounding errors. A singular value equal to
           the threshold is now in the null space. nullspace and inverse
           both True raise a ``ValueError``.

        .. deprecated:: 0.16.0

           nullspace will be removed after statsmodels 0.18 is released. Use
           :func:`scipy.linalg.null_space` instead, which returns the basis
           as columns and takes a threshold relative to the largest singular
           value.
    threshold : float, optional
        Singular values that are not larger than the threshold are treated as
        zero and dropped. If nullspace is True, then only the singular values
        that are not larger than the threshold are kept. If None (default),
        the threshold is ``n * eps * max(s)``, where n is the size of `mat`,
        eps is the machine precision and s are the singular values. This is
        the rule that OLS uses for the rank of the design matrix, and the
        default of :func:`numpy.linalg.matrix_rank` and
        :func:`scipy.linalg.null_space`.

        .. versionchanged:: 0.16.0

           The default is relative to the largest singular value. It was
           1e-15, so the result depended on the scale of `mat`. The rounding
           errors of the zero singular values of a singular matrix with large
           values were kept, and inverse amplified them. The singular values
           of a matrix with small values were dropped.

    Returns
    -------
    msqrt : ndarray
        matrix square root or square root of inverse matrix, or the basis of
        the null space if nullspace is True. It has shape (r, n) if full is
        False, where n is the size of `mat` and r is the number of singular
        values kept, and (n, n) if full is True.

    """
    if nullspace:
        warnings.warn(
            "The nullspace keyword of matrix_sqrt is deprecated and will be "
            "removed after statsmodels 0.18 is released. Use "
            "scipy.linalg.null_space instead.",
            FutureWarning,
            stacklevel=_stacklevel_outside_statsmodels(),
        )
    # see also scipy.linalg null_space
    u, s, v = np.linalg.svd(mat)
    # The zero singular values of a singular matrix have rounding errors of
    # the order of eps * max(s). Those at or below rcond * max(s) are zero, as
    # in OLS (see tools._lstsq)
    floor = default_rcond(*np.shape(mat)) * s.max(initial=0.0)
    if threshold is None:
        threshold = floor
    # The singular values are the absolute values of the eigenvalues, so a
    # negative eigenvalue only shows in the eigenvalues. The zero eigenvalues
    # can be slightly negative.
    eigvals = np.linalg.eigvalsh(mat)
    tol = max(threshold, floor)
    if np.any(eigvals < -tol):
        warnings.warn(
            "mat has negative eigenvalues. The square root is computed from "
            "its absolute value.",
            SingularMatrixWarning,
            stacklevel=_stacklevel_outside_statsmodels(),
        )

    if nullspace:
        # the rows of v of the singular values treated as zero, which are
        # dropped below, are an orthonormal basis of the null space
        basis = v[s <= threshold]
        if inverse:
            # an empty basis does not depend on inverse
            if basis.size:
                raise ValueError("inverse cannot be True if nullspace is True.")
            warnings.warn(
                "inverse=True with nullspace=True is deprecated and will raise "
                "a ValueError in statsmodels 0.18. The null space is empty and "
                "inverse is ignored. Pass inverse=False instead.",
                FutureWarning,
                stacklevel=_stacklevel_outside_statsmodels(),
            )
        if full:
            return basis.T @ basis
        return basis

    mask = s > threshold
    sqrt_s = np.sqrt(s[mask])
    if inverse:
        sqrt_s = 1 / np.sqrt(s[mask])

    if full:
        b = np.dot(u[:, mask], np.dot(np.diag(sqrt_s), v[mask]))
    else:
        b = np.dot(np.diag(sqrt_s), v[mask])
    return b
