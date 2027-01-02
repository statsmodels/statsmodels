"""
Created on Fri Aug 17 13:10:52 2012

Author: Josef Perktold
License: BSD-3
"""

from statsmodels.compat.scipy import RANDOM_STATE_RNG

from typing import NamedTuple
import warnings

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.sparse.linalg import svds

from statsmodels.tools._decorators import _returns_python_scalars
from statsmodels.tools._validation import (
    array_like,
    bool_like,
    match_by_labels,
    string_like,
)
from statsmodels.tools._validation.validation import _check_complex, _to_float
from statsmodels.tools.rng_qrng import check_random_state
from statsmodels.tools.sm_exceptions import (
    IterationLimitWarning,
    SpecificationWarning,
    _stacklevel_outside_statsmodels,
    iteration_limit_doc,
)
from statsmodels.tools.tools import Bunch


@_returns_python_scalars
def clip_evals(x, value=0):  # threshold=0, value=0):
    evals, evecs = np.linalg.eigh(x)
    clipped = np.any(evals < value)
    x_new = np.dot(evecs * np.maximum(evals, value), evecs.T)
    return x_new, clipped


def corr_nearest(corr, threshold=1e-15, n_fact=100):
    """
    Find the nearest correlation matrix that is positive semi-definite

    The function iteratively adjust the correlation matrix by clipping the
    eigenvalues of a difference matrix. The diagonal elements are set to one.

    Parameters
    ----------
    corr : ndarray, (k, k)
        initial correlation matrix
    threshold : float, optional
        clipping threshold for smallest eigenvalue, see Notes
    n_fact : int or float, optional
        factor to determine the maximum number of iterations. The maximum
        number of iterations is the integer part of the number of columns in
        the correlation matrix times n_fact.

    Returns
    -------
    corr_new : ndarray
        corrected correlation matrix

    See Also
    --------
    corr_clipped
    cov_nearest

    Notes
    -----
    The smallest eigenvalue of the corrected correlation matrix is
    approximately equal to the ``threshold``.
    If the threshold=0, then the smallest eigenvalue of the correlation matrix
    might be negative, but zero within a numerical error, for example in the
    range of -1e-16.

    Assumes input correlation matrix is symmetric.

    Stops after the first step if correlation matrix is already positive
    semi-definite or positive definite, so that smallest eigenvalue is above
    threshold. In this case, the returned array is not the original, but
    is equal to it within numerical precision.

    Otherwise the iterations stop when the largest absolute change of the
    iterate, which has a unit diagonal, is below 1e-12. Its eigenvalues are
    then clipped at the ``threshold`` and it is rescaled to a unit diagonal,
    as in ``corr_clipped``, which changes it by about 1e-12. An
    ``IterationLimitWarning`` is issued, and the last iterate is returned,
    if the maximum number of iterations is reached first.

    .. versionchanged:: 0.16.0

       The iterations stopped only when no eigenvalue was clipped, which
       rounding prevents for most matrices with 10 or more columns. All
       iterations ran and an ``IterationLimitWarning`` was issued although
       the iterations had converged. Results change by 1e-12 or less.

       Complex ``corr`` with a nonzero imaginary part is deprecated and gives a
       ``FutureWarning``. It will raise a ``TypeError`` after statsmodels 0.18 is
       released.
    """
    corr = array_like(corr, "corr", dtype=np.floating, allow_complex=False)
    k_vars = corr.shape[0]
    if k_vars != corr.shape[1]:
        raise ValueError("matrix is not square")

    diff = np.zeros(corr.shape)
    x_new = corr.copy()
    diag_idx = np.arange(k_vars)
    # Rounding leaves eigenvalues slightly below the threshold after the
    # diagonal is reset, so that the iterations also stop when the iterate
    # no longer changes
    tol = 1e-12

    for _ in range(int(len(corr) * n_fact)):
        x_adj = x_new - diff
        x_psd, clipped = clip_evals(x_adj, value=threshold)
        if not clipped:
            x_new = x_psd
            break
        diff = x_psd - x_adj
        x_old = x_new
        x_new = x_psd.copy()
        x_new[diag_idx, diag_idx] = 1
        if np.max(np.abs(x_new - x_old)) < tol:
            # raise the smallest eigenvalues to the threshold, keeping a unit
            # diagonal
            x_new = corr_clipped(x_new, threshold=threshold)
            break
    else:
        warnings.warn(
            iteration_limit_doc,
            IterationLimitWarning,
            stacklevel=_stacklevel_outside_statsmodels(),
        )

    return x_new


def corr_clipped(corr, threshold=1e-15):
    """
    Find a near correlation matrix that is positive semi-definite

    This function clips the eigenvalues, replacing eigenvalues smaller than
    the threshold by the threshold. The new matrix is normalized, so that the
    diagonal elements are one.
    Compared to corr_nearest, the distance between the original correlation
    matrix and the positive definite correlation matrix is larger, however,
    it is much faster since it only computes eigenvalues once.

    Parameters
    ----------
    corr : ndarray, (k, k)
        initial correlation matrix
    threshold : float, optional
        clipping threshold for smallest eigenvalue, see Notes

    Returns
    -------
    corr_new : ndarray
        corrected correlation matrix

    See Also
    --------
    corr_nearest
    cov_nearest

    Notes
    -----
    The smallest eigenvalue of the corrected correlation matrix is
    approximately equal to the ``threshold``. In examples, the
    smallest eigenvalue can be by a factor of 10 smaller than the threshold,
    e.g., threshold 1e-8 can result in smallest eigenvalue in the range
    between 1e-9 and 1e-8.
    If the threshold=0, then the smallest eigenvalue of the correlation matrix
    might be negative, but zero within a numerical error, for example in the
    range of -1e-16.

    Assumes input correlation matrix is symmetric. The diagonal elements of
    returned correlation matrix is set to ones.

    If the correlation matrix is already positive semi-definite given the
    threshold, then the original correlation matrix is returned.

    ``cov_clipped`` is 40 or more times faster than ``cov_nearest`` in simple
    example, but has a slightly larger approximation error.

    .. versionchanged:: 0.16.0

       Complex ``corr`` with a nonzero imaginary part is deprecated and gives a
       ``FutureWarning``. It will raise a ``TypeError`` after statsmodels 0.18 is
       released.
    """
    corr = _to_float(_check_complex(corr, "corr"))
    x_new, clipped = clip_evals(corr, value=threshold)
    if not clipped:
        return corr

    # cov2corr
    x_std = np.sqrt(np.diag(x_new))
    x_new = x_new / x_std / x_std[:, None]
    return x_new


class CovNearestResult(NamedTuple):
    """
    Result of :func:`cov_nearest` when the intermediate results are
    returned.

    Parameters
    ----------
    cov : ndarray
        Corrected covariance matrix.
    corr : ndarray
        Corrected correlation matrix.
    std : ndarray
        Standard deviation taken from the diagonal of the input covariance
        matrix.
    """

    cov: np.ndarray
    corr: np.ndarray
    std: np.ndarray


def cov_nearest(
    cov,
    method="clipped",
    threshold=1e-15,
    n_fact=100,
    return_all=False,
    *,
    min_diag=None,
    result_object: bool | None = None,
):
    """
    Find the nearest covariance matrix that is positive (semi-) definite

    This leaves the diagonal, i.e., the variance, unchanged, unless ``min_diag``
    is used to enforce a strictly positive diagonal (see below).

    Parameters
    ----------
    cov : array_like, (k,k)
        initial covariance matrix
    method : {"clipped", "nearest"}, optional
        if "clipped", then the faster but less accurate ``corr_clipped`` is
        used. If "nearest", then ``corr_nearest`` is used
    threshold : float, optional
        clipping threshold for smallest eigen value, see Notes
    n_fact : int or float, optional
        factor to determine the maximum number of iterations in
        ``corr_nearest``. See its doc string
    return_all : bool, optional
        if False (default), then only the covariance matrix is returned.
        If True, then correlation matrix and standard deviation are
        additionally returned.
    min_diag : None or float, optional
        If None (default), the diagonal of ``cov`` is left unchanged. This
        function converts the covariance matrix to a correlation matrix, which
        is not defined if a diagonal element (variance) is zero or negative and
        results in a matrix that contains ``nan``. If ``min_diag`` is a positive
        float, then diagonal elements that are smaller than ``min_diag`` are
        raised to ``min_diag`` before the conversion, and a ``SpecificationWarning``
        is issued. This makes it possible to correct matrices with a zero or
        negative diagonal, at the cost of changing those variances.
    result_object : bool, optional
        Flag controlling whether a ``CovNearestResult`` NamedTuple is
        returned. When ``return_all=True`` a ``CovNearestResult`` is always
        returned; it holds the same three elements as the legacy tuple, so
        it unpacks and indexes identically. When ``return_all=False`` a bare
        covariance matrix is returned unless ``result_object=True``, which
        yields a ``CovNearestResult`` carrying the correlation matrix and
        standard deviations too.

    Returns
    -------
    CovNearestResult or ndarray
        When ``return_all=True`` (or ``result_object=True``), a NamedTuple
        with fields:

        cov : ndarray
            corrected covariance matrix
        corr : ndarray
            corrected correlation matrix
        std : ndarray
            standard deviation

        ``CovNearestResult`` has the same length and contents as the plain
        ``(cov_, corr_, std_)`` tuple it replaces, so it unpacks and indexes
        identically. See
        :class:`~statsmodels.stats.correlation_tools.CovNearestResult`.

        When ``return_all=False`` a bare corrected covariance matrix is
        returned instead.

    See Also
    --------
    corr_nearest
    corr_clipped

    Notes
    -----
    This converts the covariance matrix to a correlation matrix. Then, finds
    the nearest correlation matrix that is positive semidefinite and converts
    it back to a covariance matrix using the initial standard deviation.

    The smallest eigenvalue of the intermediate correlation matrix is
    approximately equal to the ``threshold``.
    If the threshold=0, then the smallest eigenvalue of the correlation matrix
    might be negative, but zero within a numerical error, for example in the
    range of -1e-16.

    Assumes input covariance matrix is symmetric.

    .. versionchanged:: 0.16.0

       Complex ``cov`` with a nonzero imaginary part is deprecated and gives a
       ``FutureWarning``. It will raise a ``TypeError`` after statsmodels 0.18 is
       released.
    """

    from statsmodels.stats.moment_helpers import corr2cov, cov2corr

    method = string_like(method, "method", options=("clipped", "nearest"))
    result_object = bool_like(result_object, "result_object", optional=True)
    cov = array_like(cov, "cov", dtype=np.floating)
    if min_diag is not None:
        diag = np.diag(cov)
        if np.any(diag < min_diag):
            warnings.warn(
                f"Diagonal elements below min_diag={min_diag!r} have been "
                "raised to min_diag; the corresponding variances are changed.",
                SpecificationWarning,
                stacklevel=_stacklevel_outside_statsmodels(),
            )
            cov = cov.copy()
            k = cov.shape[0]
            cov[np.arange(k), np.arange(k)] = np.maximum(diag, min_diag)

    cov_, std_ = cov2corr(cov, return_std=True, result_object=True)
    if method == "clipped":
        corr_ = corr_clipped(cov_, threshold=threshold)
    else:  # method == 'nearest'
        corr_ = corr_nearest(cov_, threshold=threshold, n_fact=n_fact)

    cov_ = corr2cov(corr_, std_)

    # CovNearestResult has exactly the same length and contents as the legacy
    # (cov_, corr_, std_) tuple, so it unpacks and indexes identically and is
    # always used when return_all is True.  When return_all is False a bare
    # covariance matrix is returned, as before; pass result_object=True to
    # always get a CovNearestResult.  The correlation matrix and standard
    # deviations are computed either way, so nothing is None-filled.
    if result_object or return_all:
        return CovNearestResult(cov_, corr_, std_)
    return cov_


def _nmono_linesearch(
    obj, grad, x, d, obj_hist, M=10, sig1=0.1, sig2=0.9, gam=1e-4, maxiter=100
):
    """
    Implements the non-monotone line search of Grippo et al. (1986),
    as described in Birgin, Martinez and Raydan (2013).

    Parameters
    ----------
    obj : real-valued function
        The objective function, to be minimized
    grad : vector-valued function
        The gradient of the objective function
    x : array_like
        The starting point for the line search
    d : array_like
        The search direction
    obj_hist : array_like
        Objective function history (must contain at least one value)
    M : positive int, optional
        Number of previous function points to consider (see references
        for details).
    sig1 : real, optional
        Tuning parameter, see references for details.
    sig2 : real, optional
        Tuning parameter, see references for details.
    gam : real, optional
        Tuning parameter, see references for details.
    maxiter : int, optional
        The maximum number of iterations; returns None for all outputs
        if convergence does not occur by this point

    Returns
    -------
    alpha : real
        The step value
    x : array_like
        The function argument at the final step
    obval : real
        The function value at the final step
    g : array_like
        The gradient at the final step

    Notes
    -----
    The basic idea is to take a big step in the direction of the
    gradient, even if the function value is not decreased (but there
    is a maximum allowed increase in terms of the recent history of
    the iterates).

    References
    ----------
    Grippo L, Lampariello F, Lucidi S (1986). A Nonmonotone Line
    Search Technique for Newton's Method. SIAM Journal on Numerical
    Analysis, 23, 707-716.

    E. Birgin, J.M. Martinez, and M. Raydan. Spectral projected
    gradient methods: Review and perspectives. Journal of Statistical
    Software (preprint).
    """

    alpha = 1.0
    last_obval = obj(x)
    obj_max = max(obj_hist[-M:])

    for _ in range(maxiter):

        obval = obj(x + alpha * d)
        g = grad(x)
        gtd = (g * d).sum()

        if obval <= obj_max + gam * alpha * gtd:
            x_new = x + alpha * d
            return alpha, x_new, obval, grad(x_new)

        a1 = -0.5 * alpha**2 * gtd / (obval - last_obval - alpha * gtd)

        if sig1 <= a1 <= sig2 * alpha:
            alpha = a1
        else:
            alpha /= 2.0

        last_obval = obval

    return None, None, None, None


def _spg_optim(
    func,
    grad,
    start,
    project,
    maxiter=1e4,
    M=10,
    ctol=1e-3,
    maxiter_nmls=200,
    lam_min=1e-30,
    lam_max=1e30,
    sig1=0.1,
    sig2=0.9,
    gam=1e-4,
):
    """
    Implements the spectral projected gradient method for minimizing a
    differentiable function on a convex domain.

    Parameters
    ----------
    func : real valued function
        The objective function to be minimized.
    grad : real array-valued function
        The gradient of the objective function
    start : array_like
        The starting point
    project : callable
        In-place projection of the argument to the domain
        of func.
    maxiter : scalar, optional
        The maximum number of iterations.
    M : positive int, optional
        Number of previous function values to consider in the
        nonmonotone line search (passed to `_nmono_linesearch`).
    ctol : positive real, optional
        Convergence tolerance for the projected gradient.
    maxiter_nmls : int, optional
        The maximum number of iterations allowed in the nonmonotone
        line search.
    lam_min : real, optional
        The smallest allowed spectral step length.
    lam_max : real, optional
        The largest allowed spectral step length.
    sig1 : real, optional
        Tuning parameter for the nonmonotone line search, see
        references for details.
    sig2 : real, optional
        Tuning parameter for the nonmonotone line search, see
        references for details.
    gam : real, optional
        Tuning parameter for the nonmonotone line search, see
        references for details.

    Returns
    -------
    rslt : Bunch
        rslt.params is the final iterate, other fields describe
        convergence status.

    Notes
    -----
    This can be an effective heuristic algorithm for problems where no
    guaranteed algorithm for computing a global minimizer is known.

    There are a number of tuning parameters, but these generally
    should not be changed except for `maxiter` (positive integer) and
    `ctol` (small positive real).  See the Birgin et al reference for
    more information about the tuning parameters.

    References
    ----------
    E. Birgin, J.M. Martinez, and M. Raydan. Spectral projected
    gradient methods: Review and perspectives. Journal of Statistical
    Software (preprint).  Available at:
    http://www.ime.usp.br/~egbirgin/publications/bmr5.pdf
    """

    lam = min(10 * lam_min, lam_max)

    params = start.copy()
    gval = grad(params)

    obj_hist = [
        func(params),
    ]

    for _ in range(int(maxiter)):

        # Check convergence
        df = params - gval
        project(df)
        df -= params
        if np.max(np.abs(df)) < ctol:
            return Bunch(
                Converged=True,
                params=params,
                objective_values=obj_hist,
                Message="Converged successfully",
            )

        # The line search direction
        d = params - lam * gval
        project(d)
        d -= params

        # Carry out the nonmonotone line search
        alpha, params1, fval, gval1 = _nmono_linesearch(
            func,
            grad,
            params,
            d,
            obj_hist,
            M=M,
            sig1=sig1,
            sig2=sig2,
            gam=gam,
            maxiter=maxiter_nmls,
        )

        if alpha is None:
            return Bunch(
                Converged=False,
                params=params,
                objective_values=obj_hist,
                Message="Failed in nmono_linesearch",
            )

        obj_hist.append(fval)
        s = params1 - params
        y = gval1 - gval

        sy = (s * y).sum()
        if sy <= 0:
            lam = lam_max
        else:
            ss = (s * s).sum()
            lam = max(lam_min, min(ss / sy, lam_max))

        params = params1
        gval = gval1

    return Bunch(
        Converged=False,
        params=params,
        objective_values=obj_hist,
        Message="spg_optim did not converge",
    )


def _project_correlation_factors(X):
    """
    Project a matrix into the domain of matrices whose row-wise sums
    of squares are less than or equal to 1.

    The input matrix is modified in-place.

    Parameters
    ----------
    X : array_like
        The matrix to be projected in-place.
    """
    nm = np.sqrt((X * X).sum(1))
    ii = np.flatnonzero(nm > 1)
    if len(ii) > 0:
        X[ii, :] /= nm[ii][:, None]


class FactoredPSDMatrix:
    """
    Representation of a positive semidefinite matrix in factored form

    The representation is constructed based on a vector `diag` and
    rectangular matrix `root`, such that the PSD matrix represented by
    the class instance is Diag + root * root', where Diag is the
    square diagonal matrix with `diag` on its main diagonal.

    Parameters
    ----------
    diag : 1d array_like
        See above. A single value is used for every row.

        .. versionchanged:: 0.16.0

           With a single value, ``to_matrix`` added it to every element and
           ``logdet`` counted it once.
    root : 2d array_like
        See above. A 1d `root` is used as a single column.

        .. versionchanged:: 0.16.0

           A 1d `root` gave wrong results instead of being used as a
           single column.

       Complex ``diag`` and ``root`` with a nonzero imaginary part are deprecated and
       give a ``FutureWarning``. They will raise a ``TypeError`` after statsmodels 0.18
       is released.

    Notes
    -----
    The matrix is represented internally in the form Diag^{1/2}(I +
    factor * scales * factor')Diag^{1/2}, where `Diag` and `scales`
    are diagonal matrices, and `factor` is an orthogonal matrix.

    .. versionchanged:: 0.16.0

       Integer and boolean `diag` and `root` are converted to double. int8 and uint8
       values raised a TypeError, and products of other small integer roots overflowed.
    """

    def __init__(self, diag, root):
        self.diag = array_like(
            diag, "diag", dtype=np.floating, ndim=1, allow_complex=False
        )
        self.root = array_like(
            root, "root", dtype=np.floating, ndim=2, allow_complex=False
        )
        if len(self.diag) == 1:
            self.diag = np.full(len(self.root), self.diag[0])
        root = self.root / np.sqrt(self.diag)[:, None]
        u, s, vt = np.linalg.svd(root, 0)
        self.factor = u
        self.scales = s**2

    def to_matrix(self):
        """
        Returns the PSD matrix represented by this instance as a full
        (square) matrix.
        """
        return np.diag(self.diag) + np.dot(self.root, self.root.T)

    def decorrelate(self, rhs):
        """
        Decorrelate the columns of `rhs`

        Parameters
        ----------
        rhs : array_like
            A 1 or 2 dimensional array with the same number of rows as the
            PSD matrix represented by the class instance.

            .. versionchanged:: 0.16.0

               A 1 dimensional `rhs` is a vector. It gave a square matrix.

        Returns
        -------
        ndarray or DataFrame
            C^{-1/2} * rhs, where C is the covariance matrix represented
            by this class instance. A DataFrame if `rhs` is a DataFrame.

        Notes
        -----
        The returned matrix has the identity matrix as its row-wise
        population covariance matrix.

        This function exploits the factor structure for efficiency.
        """

        # I + factor * qval * factor' is the inverse square root of
        # the covariance matrix in the homogeneous case where diag =
        # 1.
        qval = -1 + 1 / np.sqrt(1 + self.scales)

        # Decorrelate in the general case.
        if np.ndim(rhs) == 1:
            return self.decorrelate(np.asarray(rhs)[:, None])[:, 0]
        rhs = rhs / np.sqrt(self.diag)[:, None]
        rhs1 = np.dot(self.factor.T, rhs)
        rhs1 *= qval[:, None]
        rhs1 = np.dot(self.factor, rhs1)
        rhs += rhs1

        return rhs

    def solve(self, rhs):
        """
        Solve a linear system of equations with factor-structured
        coefficients.

        Parameters
        ----------
        rhs : array_like
            A 1 or 2 dimensional array with the same number of rows as the
            PSD matrix represented by the class instance.

            .. versionchanged:: 0.16.0

               A 1 dimensional `rhs` is a vector. It gave a square matrix.

        Returns
        -------
        ndarray or DataFrame
            C^{-1} * rhs, where C is the covariance matrix represented
            by this class instance. A DataFrame if `rhs` is a DataFrame.

        Notes
        -----
        This function exploits the factor structure for efficiency.
        """

        if np.ndim(rhs) == 1:
            return self.solve(np.asarray(rhs)[:, None])[:, 0]
        qval = -self.scales / (1 + self.scales)
        dr = np.sqrt(self.diag)
        rhs = rhs / dr[:, None]
        mat = qval[:, None] * np.dot(self.factor.T, rhs)
        rhs = rhs + np.dot(self.factor, mat)
        return rhs / dr[:, None]

    @_returns_python_scalars
    def logdet(self):
        """
        Returns the logarithm of the determinant of a
        factor-structured matrix.
        """

        logdet = np.sum(np.log(self.diag))
        logdet += np.sum(np.log(self.scales))
        logdet += np.sum(np.log(1 + 1 / self.scales))

        return logdet


@_returns_python_scalars
def corr_nearest_factor(
    corr, rank, ctol=1e-6, lam_min=1e-30, lam_max=1e30, maxiter=1000, *, rng=None
):
    """
    Find the nearest correlation matrix with factor structure to a
    given square matrix.

    Parameters
    ----------
    corr : ndarray or sparse matrix
        The target matrix (to which the nearest correlation matrix is
        sought).  Must be square, but need not be positive
        semidefinite.
    rank : int
        The rank of the factor structure of the solution, i.e., the
        number of linearly independent columns of X.
    ctol : positive real, optional
        Convergence criterion.
    lam_min : float, optional
        Tuning parameter for spectral projected gradient optimization
        (smallest allowed step in the search direction).
    lam_max : float, optional
        Tuning parameter for spectral projected gradient optimization
        (largest allowed step in the search direction).
    maxiter : int, optional
        Maximum number of iterations in spectral projected gradient
        optimization.
    rng : int, array_like of int, numpy.random.Generator, numpy.random.RandomState, optional
        If `rng` is None, a new ``Generator`` is created using fresh
        entropy from the operating system. If `rng` is an int or array
        of ints, a new ``Generator`` is created, seeded with `rng`. If
        `rng` is already a ``Generator`` or ``RandomState`` instance,
        that instance is used.

    Returns
    -------
    rslt : Bunch
        rslt.corr is a FactoredPSDMatrix defining the estimated
        correlation structure.  Other fields of `rslt` contain
        returned values from spg_optim.

    Notes
    -----
    A correlation matrix has factor structure if it can be written in
    the form I + XX' - diag(XX'), where X is n x k with linearly
    independent columns, and with each row having sum of squares at
    most equal to 1.  The approximation is made in terms of the
    Frobenius norm.

    The diagonal of the returned FactoredPSDMatrix, 1 minus the sum of
    squares of each row of X, is at least machine epsilon. It would be zero
    for rows with a sum of squares of 1, e.g. for a target with
    correlations of +1 or -1, and the FactoredPSDMatrix is not defined for
    a zero diagonal.

    .. versionchanged:: 0.16.0

       A zero diagonal produced infinite or nan values or raised a
       ``LinAlgError``.

       The optimizer used the gradient of the previous iterate, and the
       starting values scaled every row of X to unit norm. Fits could be
       far from the target while ``Converged`` was True, for example for a
       target with an exact one-factor structure, or stop at ``maxiter``.
       Results change; exact factor structures are now recovered.

       Complex ``corr`` with a nonzero imaginary part is deprecated and gives a
       ``FutureWarning``. It will raise a ``TypeError`` after statsmodels 0.18 is
       released.

    This routine is useful when one has an approximate correlation
    matrix that is not positive semidefinite, and there is need to
    estimate the inverse, square root, or inverse square root of the
    population correlation matrix.  The factor structure allows these
    tasks to be done without constructing any n x n matrices.

    This is a non-convex problem with no known guaranteed globally
    convergent algorithm for computing the solution.  Borsdorf, Higham
    and Raydan (2010) compared several methods for this problem and
    found the spectral projected gradient (SPG) method (used here) to
    perform best.

    The input matrix `corr` can be a dense numpy array or any scipy
    sparse matrix.  The latter is useful if the input matrix is
    obtained by thresholding a very large sample correlation matrix.
    If `corr` is sparse, the calculations are optimized to save
    memory, so no working matrix with more than 10^6 elements is
    constructed.

    References
    ----------
    .. [1] R Borsdorf, N Higham, M Raydan (2010).  Computing a nearest
       correlation matrix with factor structure. SIAM J Matrix Anal Appl,
       31:5, 2603-2622.
       http://eprints.ma.man.ac.uk/1523/01/covered/MIMS_ep2009_87.pdf

    Examples
    --------
    Hard thresholding a correlation matrix may result in a matrix that
    is not positive semidefinite.  We can approximate a hard
    thresholded correlation matrix with a PSD matrix as follows, where
    `corr` is the input correlation matrix.

    >>> import numpy as np
    >>> from statsmodels.stats.correlation_tools import corr_nearest_factor
    >>> rng = np.random.default_rng(12345)
    >>> b = 1.5 - rng.random((10, 1))
    >>> x = rng.standard_normal((100, 1)).dot(b.T) + rng.standard_normal((100, 10))
    >>> corr = np.corrcoef(x.T)
    >>> corr = corr * (np.abs(corr) >= 0.3)
    >>> rslt = corr_nearest_factor(corr, 3, rng=rng)
    """

    corr = _check_complex(corr, "corr")
    p, _ = corr.shape

    # Starting values (following the PCA method in BHR).
    rng = check_random_state(rng)
    u, s, vt = svds(corr, rank, **{RANDOM_STATE_RNG: rng})
    X = u * np.sqrt(s)
    # Only rows with a sum of squares above 1 are scaled to unit norm. From
    # rows that are all scaled to unit norm, a rank 1 fit can stop at the
    # stationary point X = 0.
    _project_correlation_factors(X)

    # Zero the diagonal
    corr1 = corr.copy()
    if type(corr1) is np.ndarray:
        np.fill_diagonal(corr1, 0)
    elif sparse.issparse(corr1):
        corr1.setdiag(np.zeros(corr1.shape[0]))
        corr1.eliminate_zeros()
        corr1.sort_indices()
    else:
        raise ValueError("Matrix type not supported")

    # The gradient, from lemma 4.1 of BHR.
    def grad(X):
        gr = np.dot(X, np.dot(X.T, X))
        if type(corr1) is np.ndarray:
            gr -= np.dot(corr1, X)
        else:
            gr -= corr1.dot(X)
        gr -= (X * X).sum(1)[:, None] * X
        return 4 * gr

    # The objective function (sum of squared deviations between fitted
    # and observed arrays).
    def func(X):
        if type(corr1) is np.ndarray:
            M = np.dot(X, X.T)
            np.fill_diagonal(M, 0)
            M -= corr1
            fval = (M * M).sum()
            return fval
        else:
            fval = 0.0
            # Control the size of intermediates
            max_ws = 1e6
            bs = int(max_ws / X.shape[0])
            ir = 0
            while ir < X.shape[0]:
                ir2 = min(ir + bs, X.shape[0])
                u = np.dot(X[ir:ir2, :], X.T)
                ii = np.arange(u.shape[0])
                u[ii, ir + ii] = 0
                u -= np.asarray(corr1[ir:ir2, :].todense())
                fval += (u * u).sum()
                ir += bs
            return fval

    rslt = _spg_optim(
        func,
        grad,
        X,
        _project_correlation_factors,
        ctol=ctol,
        lam_min=lam_min,
        lam_max=lam_max,
        maxiter=maxiter,
    )
    root = rslt.params
    diag = 1 - (root**2).sum(1)
    # rows of root with unit norm give a zero diagonal, within rounding
    diag = np.maximum(diag, np.finfo(np.float64).eps)
    soln = FactoredPSDMatrix(diag, root)
    rslt.corr = soln
    del rslt.params
    return rslt


def cov_nearest_factor_homog(cov, rank, *, rng=None):
    """
    Approximate an arbitrary square matrix with a factor-structured
    matrix of the form k*I + XX'.

    Parameters
    ----------
    cov : ndarray or sparse matrix
        The input array, must be square but need not be positive
        semidefinite
    rank : int
        The rank of the fitted factor structure
    rng : int, array_like of int, numpy.random.Generator, numpy.random.RandomState, optional
        If `rng` is None, a new ``Generator`` is created using fresh
        entropy from the operating system. If `rng` is an int or array
        of ints, a new ``Generator`` is created, seeded with `rng`. If
        `rng` is already a ``Generator`` or ``RandomState`` instance,
        that instance is used.

    Returns
    -------
    FactoredPSDMatrix
        A FactoredPSDMatrix instance containing the fitted matrix.

    Notes
    -----
    This routine is useful if one has an estimated covariance matrix
    that is not SPD, and the ultimate goal is to estimate the inverse,
    square root, or inverse square root of the true covariance
    matrix. The factor structure allows these tasks to be performed
    without constructing any n x n matrices.

    The calculations use the fact that if k is known, then X can be
    determined from the eigen-decomposition of cov - k*I, which can
    in turn be easily obtained from the eigen-decomposition of `cov`.
    The squared Frobenius distance to `cov` is then a quadratic function of
    k, so that no search and no repeated eigen-decompositions are needed. The
    optimal k is ``(trace(cov) - trace(Q' cov Q)) / (m - rank)``, where Q
    holds the `rank` leading singular vectors and m is the number of rows,
    restricted to be at most the smallest leading singular value and
    positive, so that the result is positive definite. For a positive
    semidefinite `cov` it is the mean of the discarded eigenvalues, as in
    probabilistic PCA (Tipping and Bishop 1999).

    If the input matrix is sparse, then cov - k*I is also sparse, so
    the eigen-decomposition can be done efficiently using sparse
    routines.

    .. versionchanged:: 0.16.0

       k is computed in closed form. It was searched in [0, 1e5] with an
       absolute tolerance, so that the result depended on the units of the
       data and was wrong for k above 1e5 or very small k.

    .. versionchanged:: 0.16.0

       Complex ``cov`` with a nonzero imaginary part is deprecated and gives a
       ``FutureWarning``. It will raise a ``TypeError`` after statsmodels 0.18 is
       released.

    Examples
    --------
    Hard thresholding a covariance matrix may result in a matrix that
    is not positive semidefinite.  We can approximate a hard
    thresholded covariance matrix with a PSD matrix as follows:

    >>> import numpy as np
    >>> from statsmodels.stats.correlation_tools import cov_nearest_factor_homog
    >>> rng = np.random.default_rng(12345)
    >>> b = 1.5 - rng.random((10, 1))
    >>> x = rng.standard_normal((100, 1)).dot(b.T) + rng.standard_normal((100, 10))
    >>> cov = np.cov(x)
    >>> cov = cov * (np.abs(cov) >= 0.3)
    >>> rslt = cov_nearest_factor_homog(cov, 3, rng=rng)
    """

    cov = _check_complex(cov, "cov")
    m, n = cov.shape
    rng = check_random_state(rng)
    Q, Lambda, _ = svds(cov, rank, **{RANDOM_STATE_RNG: rng})

    if sparse.issparse(cov):
        QSQ = np.dot(Q.T, cov.dot(Q))
        ts = cov.diagonal().sum()
    else:
        QSQ = np.dot(Q.T, np.dot(cov, Q))
        ts = np.trace(cov)

    # The squared distance to cov is quadratic in k with leading coefficient
    # m - rank. k cannot be larger than a leading singular value, and it has
    # to be positive for FactoredPSDMatrix.
    k_opt = np.minimum((ts - np.trace(QSQ)) / (m - rank), Lambda.min())
    k_opt = np.maximum(k_opt, np.finfo(np.float64).eps * Lambda.max())
    Lambda_opt = np.maximum(Lambda - k_opt, 0)
    fac_opt = Q * np.sqrt(Lambda_opt)

    diag = k_opt * np.ones(m, dtype=np.float64)  # - (fac_opt**2).sum(1)
    return FactoredPSDMatrix(diag, fac_opt)


def corr_thresholded(data, minabs=None, max_elt=1e7):
    r"""
    Construct a sparse matrix containing the thresholded row-wise
    correlation matrix from a data array.

    Parameters
    ----------
    data : ndarray
        The data from which the row-wise thresholded correlation
        matrix is to be computed.
    minabs : non-negative real, optional
        The threshold value; correlation coefficients smaller in
        magnitude than minabs are set to zero.  If None, defaults
        to 1 / n, where n is the number of columns of `data` (the
        observations), see Notes for more information.

        .. versionchanged:: 0.16.0

           The default of 1 / n is a mistake for 1 / sqrt(n), the default
           that the documentation described. It will change to
           1 / sqrt(n) in statsmodels 0.18.0. Until then a FutureWarning
           is issued if `minabs` is not given.
    max_elt : scalar, optional
        The maximum number of data values that can be processed in one
        pass; used to control memory use for very tall data matrices.

    Returns
    -------
    cormat : sparse.coo_matrix
        The thresholded correlation matrix, in COO format.

    Notes
    -----
    This is an alternative to C = np.corrcoef(data); C \*= (np.abs(C)
    >= absmin), suitable for very tall data matrices.

    If the data are jointly Gaussian, the marginal sampling
    distributions of the elements of the sample correlation matrix are
    approximately Gaussian with standard deviation 1 / sqrt(n).  A
    ``minabs`` of 1 / sqrt(n), the default from statsmodels 0.18.0, is
    thus equal to 1 standard error, which will set to zero approximately
    68% of the estimated correlation coefficients for which the population
    value is zero.

    No intermediate matrix with more than ``max_elt`` values will be
    constructed.  However memory use could still be high if a large
    number of correlation values exceed `minabs` in magnitude.

    The thresholded matrix is returned in COO format, which can easily
    be converted to other sparse formats.

    .. versionchanged:: 0.16.0

       Complex ``data`` with a nonzero imaginary part is deprecated and gives a
       ``FutureWarning``. It will raise a ``TypeError`` after statsmodels 0.18 is
       released.

    Examples
    --------
    Here X is a tall data matrix (e.g., with 100,000 rows and 50
    columns).  The row-wise correlation matrix of X is calculated
    and stored in sparse form, with all entries smaller than 0.3
    treated as 0.

    >>> import numpy as np
    >>> from statsmodels.stats.correlation_tools import corr_thresholded
    >>> rng = np.random.default_rng(12345)
    >>> b = 1.5 - rng.random((10, 1))
    >>> x = rng.standard_normal((100, 1)).dot(b.T) + rng.standard_normal((100, 10))
    >>> cmat = corr_thresholded(x, 0.3)
    """

    data = array_like(data, "data", dtype=np.floating, allow_complex=False).copy()
    nrow, ncol = data.shape

    if minabs is None:
        warnings.warn(
            "The default value of minabs will change from 1 / n to "
            "1 / sqrt(n) in statsmodels 0.18.0, where n = data.shape[1] is "
            "the number of observations. Pass minabs=1 / np.sqrt(n) to use "
            "the future default, or minabs=1 / n to keep the current one, "
            "and silence this warning.",
            FutureWarning,
            stacklevel=_stacklevel_outside_statsmodels(),
        )
        minabs = 1.0 / float(ncol)

    # Row-standardize the data
    data -= data.mean(1)[:, None]
    sd = data.std(1, ddof=1)
    ii = np.flatnonzero(sd > 1e-5)
    data[ii, :] /= sd[ii][:, None]
    ii = np.flatnonzero(sd <= 1e-5)
    data[ii, :] = 0

    # Number of rows to process in one pass
    bs = int(np.floor(max_elt / nrow))

    ipos_all, jpos_all, cor_values = [], [], []

    ir = 0
    while ir < nrow:
        ir2 = min(data.shape[0], ir + bs)
        cm = np.dot(data[ir:ir2, :], data.T) / (ncol - 1)
        cma = np.abs(cm)
        ipos, jpos = np.nonzero(cma >= minabs)
        ipos_all.append(ipos + ir)
        jpos_all.append(jpos)
        cor_values.append(cm[ipos, jpos])
        ir += bs

    ipos = np.concatenate(ipos_all)
    jpos = np.concatenate(jpos_all)
    cor_values = np.concatenate(cor_values)
    cmat = sparse.coo_array((cor_values, (ipos, jpos)), (nrow, nrow))

    return cmat


class MultivariateKernel:
    """
    Base class for multivariate kernels

    An instance of MultivariateKernel implements a `call` method having
    signature `call(x, loc)`, returning the kernel weights comparing `x`
    (a 1d ndarray) to each row of `loc` (a 2d ndarray).
    """

    def __init__(self):
        # Populated by `set_bandwidth`/`set_default_bw`; declared here so
        # they exist (as None) even before either has been called.
        self.bw = None
        self.bwk = None
        self.bw2 = None

    def call(self, x, loc):
        """
        Kernel weights of `x` relative to each row of `loc`

        Subclasses implement this method; the base class raises
        ``NotImplementedError``.

        Parameters
        ----------
        x : float or ndarray
            A point in the domain, a scalar or a 1d array with one value
            per column of `loc`.
        loc : ndarray
            A 2d array whose rows are points in the domain.

        Returns
        -------
        ndarray
            The kernel weight for each row of `loc`.
        """
        raise NotImplementedError

    def set_bandwidth(self, bw):
        """
        Set the bandwidth to the given vector

        Parameters
        ----------
        bw : array_like
            A vector of non-negative bandwidth values.

        Notes
        -----
        .. versionchanged:: 0.16.0

           Integer and boolean `bw` are converted to double. The squares of small
           integer bandwidths, such as int8, overflowed.
        """

        self.bw = array_like(bw, "bw", dtype=np.floating)
        self._setup()

    def _setup(self):

        # Precompute the squared bandwidth values.
        self.bwk = np.prod(self.bw)
        self.bw2 = self.bw * self.bw

    def set_default_bw(self, loc, bwm=None):
        """
        Set default bandwidths based on domain values

        Parameters
        ----------
        loc : array_like
            Values from the domain to which the kernel will
            be applied.

            .. deprecated:: 0.16.0

               The standard deviation of a DataFrame or Series uses
               ``ddof=1``, as pandas does, but that of an ndarray or a list
               ``ddof=0``. In statsmodels 0.18.0 pandas input will use
               ``ddof=0`` too. A FutureWarning is issued if this changes the
               bandwidth; pass ``np.asarray(loc)`` to get the future
               bandwidth now.
        bwm : scalar, optional
            A non-negative scalar that is used to multiply
            the default bandwidth.

        Notes
        -----
        The default bandwidth of each column of `loc` is
        ``0.9 * min(sd, iqr / 1.349) / nobs**0.2``, where ``sd`` is the
        standard deviation and ``iqr`` the interquartile range of the
        column.
        """
        loc_arr = array_like(loc, "loc")
        sd = loc_arr.std(0)
        q25, q75 = np.percentile(loc_arr, [25, 75], axis=0)
        iqr = (q75 - q25) / 1.349
        bw = np.where(iqr < sd, iqr, sd)
        if isinstance(loc, (pd.Series, pd.DataFrame)):
            # pandas computes the standard deviation with ddof=1
            sd_pandas = np.asarray(loc.std(axis=0))
            bw_pandas = np.where(iqr < sd_pandas, iqr, sd_pandas)
            if not np.array_equal(bw, bw_pandas, equal_nan=True):
                warnings.warn(
                    "set_default_bw uses the standard deviation with ddof=1 "
                    "for a DataFrame or Series loc but with ddof=0 for an "
                    "ndarray. In statsmodels 0.18.0 pandas input will use "
                    "ddof=0 too, which changes the bandwidth here. Pass "
                    "np.asarray(loc) to use the future bandwidth now and "
                    "silence this warning.",
                    FutureWarning,
                    stacklevel=_stacklevel_outside_statsmodels(),
                )
                bw = bw_pandas
        bw *= 0.9 / loc_arr.shape[0] ** 0.2

        if bwm is not None:
            bw *= bwm

        # The final bandwidths
        self.bw = np.asarray(bw, dtype=np.float64)

        self._setup()


class GaussianMultivariateKernel(MultivariateKernel):
    """The Gaussian (squared exponential) multivariate kernel"""

    def call(self, x, loc):
        """
        Gaussian kernel weights of `x` relative to each row of `loc`

        Parameters
        ----------
        x : float or ndarray
            A point in the domain, a scalar or a 1d array with one value
            per column of `loc`.
        loc : ndarray
            A 2d array whose rows are points in the domain.

        Returns
        -------
        ndarray
            The kernel weight for each row of `loc`.

        Notes
        -----
        The weight is the product of the univariate Gaussian kernels,
        ``exp(-sum_j (x_j - loc_ij)**2 / (2 * bw_j**2)) / prod_j bw_j``.

        .. versionchanged:: 0.16.0

           The univariate kernels were summed instead of multiplied, which
           gave wrong weights if `loc` has more than one column.

           Complex ``x`` and ``loc`` with a nonzero imaginary part are deprecated and
           give a ``FutureWarning``. They will raise a ``TypeError`` after statsmodels
           0.18 is released.

        .. versionchanged:: 0.16.0

           Integer and boolean `loc` are converted to double. The squared distances of
           small integer points and locations, such as int8, overflowed.
        """
        x = _check_complex(x, "x")
        loc = array_like(loc, "loc", dtype=np.floating, mindim=0, allow_complex=False)
        return np.exp(-(((x - loc) ** 2) / (2 * self.bw2)).sum(1)) / self.bwk


def kernel_covariance(exog, loc, groups, kernel=None, bw=None):
    """
    Use kernel averaging to estimate a multivariate covariance function

    The goal is to estimate a covariance function C(x, y) =
    cov(Z(x), Z(y)) where x, y are vectors in R^p (e.g., representing
    locations in time or space), and Z(.) represents a multivariate
    process on R^p.

    The data used for estimation can be observed at arbitrary values of the
    position vector, and there can be multiple independent observations
    from the process.

    .. versionchanged:: 0.16.0

       The default kernel, `GaussianMultivariateKernel`, summed the
       univariate kernels instead of multiplying them, which gave wrong
       estimates if `loc` has more than one column.

    Parameters
    ----------
    exog : array_like
        The rows of exog are realizations of the process obtained at
        specified points.
    loc : array_like
        The rows of loc are the locations (e.g., in space or time) at
        which the rows of exog are observed.
    groups : array_like
        The values of groups are labels for distinct independent copies
        of the process.
    kernel : MultivariateKernel instance, optional
        An instance of MultivariateKernel, defaults to
        GaussianMultivariateKernel.
    bw : array_like or scalar, optional
        A bandwidth vector, or bandwidth multiplier.  If a 1d array, it
        contains kernel bandwidths for each component of the process, and
        must have length equal to the number of columns of exog.  If a scalar,
        bw is a bandwidth multiplier used to adjust the default bandwidth; if
        None, a default bandwidth is used.

    Returns
    -------
    callable
        A real-valued function C(x, y) that returns an estimate of the
        covariance between values of the process located at x and y.

    Notes
    -----
    .. versionchanged:: 0.16.0

       Integer and boolean `loc` and `bw` are converted to double. The kernel weights of
       small integer locations and bandwidths, such as int8, overflowed.

    .. deprecated:: 0.16.0

       A `kernel` that needs `loc` as integers or strings, for example to use
       them as indices, gives a ``FutureWarning``. In statsmodels 0.18 `loc`
       must be numeric and the kernel receives it as float64.

    References
    ----------
    .. [1] Genton M, W Kleiber (2015).  Cross covariance functions for
        multivariate geostatics.  Statistical Science 30(2).
        https://arxiv.org/pdf/1507.08017.pdf
    """

    m = match_by_labels(
        exog, loc, groups, names=["exog", "loc", "groups"], func="kernel_covariance"
    )
    exog, loc, groups = m.arrays
    exog = array_like(exog, "exog", dtype=np.floating)
    # a user kernel may need the ids in loc as integers or strings
    ids = None
    raw_loc = np.asarray(loc)
    if kernel is not None and raw_loc.dtype.kind in "iuOSU":
        ids = raw_loc[:, None] if raw_loc.ndim == 1 else raw_loc

    def warn_ids():
        warnings.warn(
            "A kernel that needs integer or string loc is deprecated. In "
            "statsmodels 0.18 loc must be numeric, and the float64 values "
            "that the kernel receives will raise a TypeError or ValueError "
            "where it needs ids. The values of loc are passed as given. "
            "Convert them in the kernel.",
            FutureWarning,
            stacklevel=_stacklevel_outside_statsmodels(),
        )

    # 1-d loc is a single coordinate, a column
    try:
        loc = array_like(loc, "loc", dtype=np.floating, mindim=2)
    except ValueError:
        if ids is None or ids.dtype.kind not in "OSU":
            raise
        warn_ids()
        loc, ids = ids, None
    groups = np.asarray(groups)

    v = [exog.shape[0], loc.shape[0], len(groups)]
    if min(v) != max(v):
        msg = "exog, loc, and groups must have the same number of rows"
        raise ValueError(msg)

    # Map from group labels to the row indices in each group.
    ix = {}
    for i, g in enumerate(groups):
        if g not in ix:
            ix[g] = []
        ix[g].append(i)
    for g, group_lbls in ix.items():
        ix[g] = np.sort(group_lbls)

    if kernel is None:
        kernel = GaussianMultivariateKernel()

    if bw is None:
        kernel.set_default_bw(loc)
    elif np.isscalar(bw):
        kernel.set_default_bw(loc, bwm=bw)
    else:
        kernel.set_bandwidth(bw)

    def weights(x):
        try:
            return kernel.call(x, loc)
        except (IndexError, TypeError):
            if ids is None:
                raise
            w = kernel.call(x, ids)
            warn_ids()
            return w

    def cov(x, y):

        kx = weights(x)
        ky = weights(y)

        cm, cw = 0.0, 0.0

        for ii in ix.values():

            m = len(ii)
            j1, j2 = np.indices((m, m))
            j1 = ii[j1.flat]
            j2 = ii[j2.flat]
            w = kx[j1] * ky[j2]

            # TODO: some other form of broadcasting may be faster than
            # einsum here
            cm += np.einsum("ij,ik,i->jk", exog[j1, :], exog[j2, :], w)
            cw += w.sum()

        if cw < 1e-10:
            msg = (
                "Effective sample size is 0.  The bandwidth may be too "
                "small, or you are outside the range of your data."
            )
            warnings.warn(
                msg, SpecificationWarning, stacklevel=_stacklevel_outside_statsmodels()
            )
            return np.nan * np.ones_like(cm)

        return cm / cw

    return cov
