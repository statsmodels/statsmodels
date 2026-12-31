"""
Least squares engine and rank rule shared by the regression code.

Internal least squares problems should use the objects in this module so
that

* the numerical rank is decided by a single rule, `default_rcond`, and
* the parameter covariance is computed from the factorization of the design
  matrix and never from the cross-product ``x.T @ x``, which squares the
  condition number.

The engine is a thin QR factorization of the design matrix followed by the
singular value decomposition of the small triangular factor. It returns the
same minimum-norm solution as the pseudoinverse, including when the design
is rank deficient. Unlike a direct SVD of the design, the factorization is
cheap to reuse for several right-hand sides.

The rank of a design matrix is decided by `ScaledLstsq` and
`column_scaled_rank` on the design with its columns scaled to unit norm, so
that it does not depend on the units of the regressors.
"""

from __future__ import annotations

import numpy as np

from statsmodels.tools._validation import array_like, string_like

__all__ = [
    "QRSVD",
    "ScaledLstsq",
    "column_scaled_rank",
    "default_rcond",
    "numerical_rank",
]


def default_rcond(nobs: int, ncols: int) -> float:
    """
    Relative cutoff below which singular values are treated as zero.

    Parameters
    ----------
    nobs : int
        The number of rows of the design matrix.
    ncols : int
        The number of columns of the design matrix.

    Returns
    -------
    float
        ``max(nobs, ncols) * eps``, the rule used by
        ``numpy.linalg.matrix_rank`` and by ``numpy.linalg.lstsq`` when
        ``rcond`` is None.

    Notes
    -----
    This is the only place that decides when a singular value is zero. The
    singular value of an exactly rank deficient design that should be zero is
    returned by the SVD as a small multiple of ``eps`` times the largest
    singular value. A cutoff that does not grow with the number of
    observations can fall below that floor and miss the deficiency.
    """
    return float(max(nobs, ncols) * np.finfo(float).eps)


def numerical_rank(singular_values, shape, rcond=None) -> int:
    """
    Numerical rank implied by the singular values of a matrix.

    Parameters
    ----------
    singular_values : array_like
        The singular values of the matrix.
    shape : tuple of int
        The shape of the matrix.
    rcond : float, optional
        Relative cutoff. Singular values less than or equal to
        ``rcond * max(singular_values)`` are treated as zero. If None,
        `default_rcond` is used.

    Returns
    -------
    int
        The number of singular values above the cutoff.
    """
    s = np.asarray(singular_values, dtype=float)
    if s.size == 0:
        return 0
    if rcond is None:
        rcond = default_rcond(*shape)
    return int(np.count_nonzero(s > rcond * s.max()))


def _column_scale(x):
    # Euclidean norms of the columns, 1 for a column of zeros, which stays
    # zero after scaling and is then not in the column space
    scale = np.linalg.norm(x, axis=0)
    return np.where(scale > 0, scale, 1.0)


def column_scaled_rank(x, rcond=None) -> int:
    """
    Numerical rank of a matrix after its columns are scaled to unit norm.

    Parameters
    ----------
    x : array_like
        The 2-d matrix, usually the (whitened) design matrix.
    rcond : float, optional
        Relative cutoff for the singular values of the scaled matrix. If
        None, `default_rcond` is used.

    Returns
    -------
    int
        The numerical rank. It is the rank used by `ScaledLstsq` and does
        not change if a column is multiplied by a nonzero constant.
    """
    x = array_like(x, "x", shape=(None, None))
    s = np.linalg.svd(x / _column_scale(x), compute_uv=False)
    return numerical_rank(s, x.shape, rcond)


class QRSVD:
    """
    Thin QR factorization of a matrix followed by an SVD of the R factor.

    With ``x = Q @ R`` and ``R = U @ diag(s) @ Vt`` the singular values of
    ``x`` are ``s`` and its pseudoinverse is ``V @ diag(1 / s) @ U.T @ Q.T``.
    Singular values at or below the cutoff are treated as zero, so the
    solutions are the minimum-norm least squares solutions.

    Parameters
    ----------
    x : array_like
        The 2-d matrix to factor, usually the (whitened) design matrix.

    Attributes
    ----------
    shape : tuple of int
        The shape of ``x``.
    singular_values : ndarray
        The singular values of ``x`` in decreasing order.

    Notes
    -----
    The rank and every quantity derived from it take the ``rcond`` argument.
    If it is None the rule in `default_rcond` applies.
    """

    def __init__(self, x):
        x = array_like(x, "x", shape=(None, None))
        self.shape = x.shape
        self._q, r = np.linalg.qr(x)
        self._u, self.singular_values, self._vt = np.linalg.svd(r, full_matrices=False)

    def rank(self, rcond=None) -> int:
        """
        Numerical rank of the factored matrix.

        Parameters
        ----------
        rcond : float, optional
            Relative cutoff for the singular values.

        Returns
        -------
        int
            The numerical rank.
        """
        return numerical_rank(self.singular_values, self.shape, rcond)

    def _inverse_singular_values(self, rcond):
        s = self.singular_values
        sinv = np.zeros_like(s)
        if s.size:
            if rcond is None:
                rcond = default_rcond(*self.shape)
            keep = s > rcond * s.max()
            sinv[keep] = 1.0 / s[keep]
        return sinv

    def effects(self, y):
        """
        Project the data on the orthonormal basis of the column space.

        Parameters
        ----------
        y : array_like
            The data, 1-d or 2-d with ``nobs`` rows.

        Returns
        -------
        ndarray
            ``Q.T @ y``, with one row for each column of the thin ``Q``.
        """
        return self._q.T @ np.asarray(y, dtype=float)

    def solve(self, y, rcond=None):
        """
        Minimum-norm least squares solution.

        Parameters
        ----------
        y : array_like
            The data, 1-d or 2-d with ``nobs`` rows.
        rcond : float, optional
            Relative cutoff for the singular values.

        Returns
        -------
        ndarray
            The coefficients, with one row for each column of the matrix.
        """
        sinv = self._inverse_singular_values(rcond)
        return (self._vt.T * sinv) @ (self._u.T @ self.effects(y))

    def pinv(self, rcond=None):
        """
        Pseudoinverse of the factored matrix.

        Parameters
        ----------
        rcond : float, optional
            Relative cutoff for the singular values.

        Returns
        -------
        ndarray
            The pseudoinverse, with shape ``(ncols, nobs)``.
        """
        sinv = self._inverse_singular_values(rcond)
        return (self._vt.T * sinv) @ (self._q @ self._u).T

    def cov_unscaled(self, rcond=None):
        """
        Pseudoinverse of the cross-product, ``pinv(x.T @ x)``.

        Parameters
        ----------
        rcond : float, optional
            Relative cutoff for the singular values.

        Returns
        -------
        ndarray
            ``V @ diag(1 / s**2) @ V.T``, the unscaled covariance of the
            least squares coefficients, with shape ``(ncols, ncols)``.

        Notes
        -----
        The cross-product is never formed, so the accuracy depends on the
        condition number of ``x`` and not on its square.
        """
        sinv = self._inverse_singular_values(rcond)
        return (self._vt.T * sinv**2) @ self._vt


class ScaledLstsq:
    """
    Least squares engine that decides the rank on the column-scaled matrix.

    The columns of ``x`` are divided by their Euclidean norms before the
    factorization, so the numerical rank does not change if a column is
    multiplied by a nonzero constant, for example by a change of units. The
    solution, the pseudoinverse and the covariance are those of ``x``. If
    ``x`` has full column rank they are unique, otherwise they are the
    minimum-norm quantities of ``x``, as returned by ``numpy.linalg.pinv``
    with the rank decided on the scaled matrix.

    Parameters
    ----------
    x : array_like
        The 2-d matrix to factor, usually the (whitened) design matrix.
    method : {"svd", "qr"}, optional
        "svd", the default, factors the scaled matrix with the singular value
        decomposition. "qr" uses a thin QR factorization followed by the SVD
        of the R factor, and also provides `effects`.

    Attributes
    ----------
    shape : tuple of int
        The shape of ``x``.
    scale : ndarray
        The Euclidean norms of the columns of ``x``, with 1 for a column of
        zeros.
    scaled_singular_values : ndarray
        The singular values of ``x / scale`` in decreasing order. The rank is
        decided from these.
    singular_values : ndarray
        The singular values of ``x`` in decreasing order.

    Notes
    -----
    With ``x / scale = U @ diag(s) @ Vt`` and rank ``r``, the matrix
    ``G = diag(1 / scale) @ V[:, :r] @ diag(1 / s[:r]) @ U[:, :r].T`` gives a
    least squares solution ``G @ y``. The null space of ``x`` is
    ``diag(1 / scale)`` times the null space of the scaled matrix, and the
    pseudoinverse of ``x`` is ``G`` with its component in the null space
    removed. If the rank equals the number of columns the null space is empty
    and ``G`` is the pseudoinverse.

    A singular value of ``x`` itself can be very small relative to the
    largest only because the columns have very different norms, such as a
    constant next to the product of two counts in the thousands. Such a
    matrix is far from rank deficient once its columns are scaled, and the
    solution computed from the scaled matrix is also more accurate.
    """

    def __init__(self, x, method="svd"):
        x = array_like(x, "x", shape=(None, None))
        method = string_like(method, "method", options=("svd", "qr"), lower=False)
        self.shape = x.shape
        self.scale = _column_scale(x)
        xs = x / self.scale
        if method == "qr":
            self._q, r = np.linalg.qr(xs)
            self._u, s, self._vt = np.linalg.svd(r, full_matrices=False)
        else:
            self._q = None
            self._u, s, self._vt = np.linalg.svd(xs, full_matrices=False)
        self.scaled_singular_values = s
        # x = U @ diag(s) @ Vt @ diag(scale) and U has orthonormal columns
        self.singular_values = np.linalg.svd(
            s[:, None] * self._vt * self.scale, compute_uv=False
        )

    def rank(self, rcond=None) -> int:
        """
        Numerical rank of the factored matrix.

        Parameters
        ----------
        rcond : float, optional
            Relative cutoff for the singular values of the scaled matrix. If
            None, `default_rcond` is used.

        Returns
        -------
        int
            The numerical rank.
        """
        return numerical_rank(self.scaled_singular_values, self.shape, rcond)

    def _basis(self):
        # The left singular vectors of the scaled matrix, an orthonormal
        # basis of the column space of x
        if self._q is None:
            return self._u
        return self._q @ self._u

    def _inverse_map(self, rcond):
        # The rank r and the (ncols, r) matrix a with pinv(x) = a @ U[:, :r].T
        rank = self.rank(rcond)
        v = self._vt[:rank].T
        a = v / self.scale[:, None] / self.scaled_singular_values[:rank]
        if rank < self.shape[1]:
            # a @ U[:, :r].T is a generalized inverse of x. The pseudoinverse
            # is its projection on the orthogonal complement of the null space
            # of x, which is diag(1 / scale) times the null space of the
            # scaled matrix. Projecting out the null space, and not projecting
            # on diag(scale) @ v, keeps the accuracy when the scales differ by
            # many orders of magnitude.
            complete, _ = np.linalg.qr(v, mode="complete")
            null, _ = np.linalg.qr(complete[:, rank:] / self.scale[:, None])
            a = a - null @ (null.T @ a)
        return rank, a

    def orthonormal_basis(self, rcond=None):
        """
        Orthonormal basis of the column space, with the map to coefficients.

        Estimators that solve a sequence of weighted problems can work in
        this basis, where the cross-products are well conditioned whatever
        the units of the columns of ``x``.

        Parameters
        ----------
        rcond : float, optional
            Relative cutoff for the singular values of the scaled matrix.

        Returns
        -------
        basis : ndarray
            Orthonormal columns that span the column space of ``x``, with
            shape ``(nobs, rank)``.
        to_coef : ndarray
            The matrix with shape ``(ncols, rank)`` for which
            ``pinv(x) = to_coef @ basis.T``. ``to_coef @ b`` is the
            minimum-norm coefficient vector of ``basis @ b``.
        """
        rank, a = self._inverse_map(rcond)
        return self._basis()[:, :rank], a

    def solve(self, y, rcond=None):
        """
        Minimum-norm least squares solution.

        Parameters
        ----------
        y : array_like
            The data, 1-d or 2-d with ``nobs`` rows.
        rcond : float, optional
            Relative cutoff for the singular values of the scaled matrix.

        Returns
        -------
        ndarray
            The coefficients, with one row for each column of the matrix.
        """
        rank, a = self._inverse_map(rcond)
        y = np.asarray(y, dtype=float)
        if self._q is None:
            coords = self._u[:, :rank].T @ y
        else:
            coords = self._u[:, :rank].T @ (self._q.T @ y)
        return a @ coords

    def pinv(self, rcond=None):
        """
        Pseudoinverse of the factored matrix.

        Parameters
        ----------
        rcond : float, optional
            Relative cutoff for the singular values of the scaled matrix.

        Returns
        -------
        ndarray
            The pseudoinverse, with shape ``(ncols, nobs)``.
        """
        rank, a = self._inverse_map(rcond)
        return a @ self._basis()[:, :rank].T

    def cov_unscaled(self, rcond=None):
        """
        Pseudoinverse of the cross-product, ``pinv(x.T @ x)``.

        Parameters
        ----------
        rcond : float, optional
            Relative cutoff for the singular values of the scaled matrix.

        Returns
        -------
        ndarray
            ``pinv(x) @ pinv(x).T``, the unscaled covariance of the least
            squares coefficients, with shape ``(ncols, ncols)``.
        """
        _, a = self._inverse_map(rcond)
        return a @ a.T

    def effects(self, y):
        """
        Project the data on the orthonormal basis of the QR factorization.

        Only available with ``method="qr"``.

        Parameters
        ----------
        y : array_like
            The data, 1-d or 2-d with ``nobs`` rows.

        Returns
        -------
        ndarray
            ``Q.T @ y``, with one row for each column of the thin ``Q``. The
            columns of ``Q`` do not depend on the scale of the columns of the
            matrix, so these are the effects of the unscaled matrix.
        """
        return self._q.T @ np.asarray(y, dtype=float)
