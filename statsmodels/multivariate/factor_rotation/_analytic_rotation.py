"""
This file contains analytic implementations of rotation methods.
"""

import numpy as np
import scipy as sp

from statsmodels.tools._validation import array_like, float_like
from statsmodels.tools._validation.validation import _check_complex


def target_rotation(A, H, full_rank=False):
    r"""
    Analytically performs orthogonal rotations towards a target matrix,
    i.e., we minimize:

    .. math::
        \phi(L) =\frac{1}{2}\|AT-H\|^2.

    where :math:`T` is an orthogonal matrix. This problem is also known as
    an orthogonal Procrustes problem.

    Under the assumption that :math:`A^*H` has full rank, the analytical
    solution :math:`T` is given by:

    .. math::
        T = (A^*HH^*A)^{-\frac{1}{2}}A^*H,

    see Green (1952). In other cases the solution is given by :math:`T = UV`,
    where :math:`U` and :math:`V` result from the singular value decomposition
    of :math:`A^*H`:

    .. math::
        A^*H = U\Sigma V,

    see Schonemann (1966).

    Parameters
    ----------
    A : ndarray
        Non-rotated factors.
    H : array_like
        Target matrix.
    full_rank : bool, optional
        If set to True full rank is assumed. Default is False.

    Returns
    -------
    ndarray
        The rotation matrix :math:`T`.

    Notes
    -----
    .. versionchanged:: 0.16.0

       Complex ``A`` and ``H`` with a nonzero imaginary part are deprecated and give a
       ``FutureWarning``. They will raise a ``TypeError`` after statsmodels 0.18 is
       released.

    References
    ----------
    [1] Green (1952, Psychometrika) - The orthogonal approximation of an
    oblique structure in factor analysis

    [2] Schonemann (1966) - A generalized solution of the orthogonal
    procrustes problem

    [3] Gower, Dijksterhuis (2004) - Procrustes problems
    """
    A = _check_complex(A, "A")
    H = _check_complex(H, "H")
    ATH = A.T.dot(H)
    if full_rank or np.linalg.matrix_rank(ATH) == A.shape[1]:
        T = sp.linalg.fractional_matrix_power(ATH.dot(ATH.T), -1/2).dot(ATH)
    else:
        U, D, V = np.linalg.svd(ATH, full_matrices=False)
        T = U.dot(V)
    return T


def procrustes(A, H):
    r"""
    Analytically solves the following Procrustes problem:

    .. math::
        \phi(L) =\frac{1}{2}\|AT-H\|^2.

    (With no further conditions on :math:`T`)

    Under the assumption that :math:`A` has full column rank, the
    analytical solution :math:`T` is the least squares solution

    .. math::
        T = (A^*A)^{-1}A^*H,

    see Navarra, Simoncini (2010).

    Parameters
    ----------
    A : ndarray
        Non-rotated factors.
    H : array_like
        Target matrix.

    Returns
    -------
    ndarray
        The rotation matrix :math:`T`.

    Notes
    -----
    .. versionchanged:: 0.16.0

       Complex ``A`` and ``H`` with a nonzero imaginary part are deprecated and give a
       ``FutureWarning``. They will raise a ``TypeError`` after statsmodels 0.18 is
       released.

    References
    ----------
    [1] Navarra, Simoncini (2010) - A guide to empirical orthogonal functions
    for climate data analysis
    """
    A = _check_complex(A, "A")
    H = _check_complex(H, "H")
    return np.linalg.inv(A.T.dot(A)).dot(A.T).dot(H)


def promax(A, k=4):
    r"""
    Performs promax rotation of the matrix :math:`A`.

    Promax rotation (Hendrickson and White, 1964) is performed in the
    following steps:

    * Determine varimax rotated patterns :math:`V`.

    * Construct a rotation target matrix :math:`H` by raising the varimax
      loadings to the power :math:`k` while keeping their sign,
      :math:`H_{ij} = V_{ij}|V_{ij}|^{k-1}`.

    * Perform procrustes rotation towards the target to obtain T

    * Determine the patterns

    First, varimax rotation a target matrix :math:`H` is determined with
    orthogonal varimax rotation.
    Then, oblique target rotation is performed towards the target.

    Parameters
    ----------
    A : array_like
        Non-rotated factors.
    k : float, optional
        Power parameter, should be positive. The default is 4.

        .. versionchanged:: 0.16.0

           The target is :math:`V_{ij}|V_{ij}|^{k-1}`, the loadings raised
           to the power :math:`k`. Before, it was :math:`|V_{ij}|^k/V_{ij}`,
           the power :math:`k-1`, so that the previous default ``k=2`` gave
           the varimax rotation. The default is now 4.

    Returns
    -------
    ndarray
        The rotated factors (the pattern matrix) :math:`L = A(T^*)^{-1}`, as
        for the oblique methods of `rotate_factors`.

        .. versionchanged:: 0.16.0

           The structure matrix :math:`AT = LT^*T` was returned before.
    ndarray
        The rotation matrix :math:`T`. Its columns have unit length, so that
        :math:`T^*T` is the correlation matrix of the rotated factors.

    References
    ----------
    [1] Browne (2001) - An overview of analytic rotation in exploratory
    factor analysis

    [2] Navarra, Simoncini (2010) - A guide to empirical orthogonal functions
    for climate data analysis

    [3] Hendrickson, White (1964) - Promax: a quick method for rotation to
    oblique simple structure
    """
    A = array_like(A, "A", ndim=2)
    k = float_like(k, "k")
    if not k > 0:
        raise ValueError("k must be positive")
    # define rotation target using varimax rotation:
    from ._wrappers import rotate_factors
    V, T = rotate_factors(A, "varimax")
    H = V * np.abs(V) ** (k - 1)
    # solve procrustes problem
    S = procrustes(A, H)  # np.linalg.inv(A.T.dot(A)).dot(A.T).dot(H);
    # normalize
    d = np.sqrt(np.diag(np.linalg.inv(S.T.dot(S))))
    D = np.diag(d)
    T = np.linalg.inv(S.dot(D)).T
    # the pattern matrix L = A inv(T)' = A S D
    return A.dot(S.dot(D)), T
