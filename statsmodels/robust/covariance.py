r"""
Robust location, scatter and covariance estimators

Author: Josef Perktold
License: BSD-3

Created on Tue Nov 18 11:53:19 2014

cov tyler based on iteration in equ. (14) in Soloveychik and Wiesel

Soloveychik, I., and A. Wiesel. 2014. Tyler's Covariance Matrix Estimator in
Elliptical Models With Convex Structure.
IEEE Transactions on Signal Processing 62 (20): 5251-59.
doi:10.1109/TSP.2014.2348951.

see also related articles by Frahm (which are not easy to read,
too little explanation, too many strange font letters)

shrinkage version is based on article

Chen, Yilun, A. Wiesel, and A.O. Hero. 2011. Robust Shrinkage Estimation of
High-Dimensional Covariance Matrices.
IEEE Transactions on Signal Processing 59 (9): 4097-4107.
doi:10.1109/TSP.2011.2138698.

"""

from typing import NamedTuple
import warnings

import numpy as np
from scipy import linalg, sparse, stats
from scipy.linalg.lapack import get_lapack_funcs

import statsmodels.robust.norms as rnorms
import statsmodels.robust.scale as rscale
import statsmodels.robust.tools as rtools
from statsmodels.stats.covariance import corr_normal_scores, corr_rank
from statsmodels.tools._decorators import _returns_python_scalars
from statsmodels.tools._validation import (
    array_like,
    bool_like,
    dict_like,
    float_like,
    int_like,
    string_like,
)
from statsmodels.tools._validation.validation import _check_complex, _to_float
from statsmodels.tools.sm_exceptions import _stacklevel_outside_statsmodels

from .scale import mad


@_returns_python_scalars
def mad0(x):
    """
    Median absolute deviation around zero

    Parameters
    ----------
    x : array_like
        Data with observations in rows.

    Returns
    -------
    float or ndarray
        Normalized MAD of each column around zero, see
        :func:`statsmodels.robust.scale.mad` with ``center=0``.
    """
    return mad(x, center=0)


@_returns_python_scalars
def median(x):
    """
    Median of each column

    Parameters
    ----------
    x : array_like
        Data with observations in rows.

    Returns
    -------
    float or ndarray
        Median over axis 0.

    Notes
    -----
    .. versionchanged:: 0.16.0

       Complex ``x`` with a nonzero imaginary part is deprecated and gives a
       ``FutureWarning``. It will raise a ``TypeError`` after statsmodels 0.18 is
       released.
    """
    return np.median(array_like(x, "x", dtype=np.floating, allow_complex=False), axis=0)


def _check_standardizing_scale(scale):
    """
    Raise if any coordinate of the columnwise standardizing scale is zero.

    A zero MAD (or other scale) for a column means more than half of the
    observations share one value in that column, so they lie on a hyperplane.
    Dividing by that scale produces non-finite standardized data and leads to
    uninformative LinAlgError or empty-subset failures downstream.
    """
    zeros = np.flatnonzero(np.asarray(scale) == 0)
    if zeros.size == 0:
        return
    cols = ", ".join(str(int(i)) for i in zeros)
    raise ValueError(
        f"standardizing scale is zero for column(s) {cols}; "
        "more than half of the observations share one value and lie "
        "on a hyperplane"
    )


def _det_root(cov):
    """
    k-th root of the determinant of a square matrix without overflow.

    Parameters
    ----------
    cov : ndarray, 2-D
        Square matrix with shape (k, k), e.g. a covariance or scatter matrix.

    Returns
    -------
    root : float
        ``det(cov) ** (1 / k)``.

    Notes
    -----
    ``det`` overflows to ``inf`` or underflows to ``0`` for large ``k``, so the
    k-th root is computed from ``slogdet`` when the determinant is positive.
    Otherwise the plain expression is kept, so ``0`` and ``nan`` still result
    for singular and indefinite matrices.
    """
    k = cov.shape[0]
    sign, logdet = np.linalg.slogdet(cov)
    if sign > 0:
        return np.exp(logdet / k)
    return np.linalg.det(cov) ** (1 / k)


class _NaiveLedoitWolfResult(NamedTuple):
    """
    Result of :func:`_naive_ledoit_wolf_shrinkage`.

    .. deprecated:: 0.16.0

       The public name ``statsmodels.robust.covariance.NaiveLedoitWolfResult`` is deprecated
       and will be removed after statsmodels 0.18 is released. It has no
       replacement.

    Parameters
    ----------
    cov : ndarray
        Shrinkage estimate of the covariance matrix.
    method : str
        Name of the estimation method, "naive ledoit wolf".
    """

    cov: np.ndarray
    method: str


# from scikit-learn
# https://github.com/scikit-learn/scikit-learn/blob/6a7eae5a97b6eba270abaaf17bc82ad56db4290e/sklearn/covariance/tests/test_covariance.py#L190
# Note: this is only intended for internal use
def _naive_ledoit_wolf_shrinkage(x, center):
    # A simple implementation of the formulas from Ledoit & Wolf

    # The computation below achieves the following computations of the
    # "O. Ledoit and M. Wolf, A Well-Conditioned Estimator for
    # Large-Dimensional Covariance Matrices"
    # beta and delta are given in the beginning of section 3.2
    n_samples, n_features = x.shape
    xdm = x - center
    emp_cov = xdm.T.dot(xdm) / n_samples
    if n_features == 1:
        # the shrinkage target is the empirical covariance, so that
        # shrinkage = 0 / 0 and the result does not depend on the shrinkage
        return _NaiveLedoitWolfResult(cov=emp_cov, method="naive ledoit wolf")
    mu = np.trace(emp_cov) / n_features
    delta_ = emp_cov.copy()
    delta_.flat[:: n_features + 1] -= mu
    delta = (delta_**2).sum() / n_features
    x2 = xdm**2
    beta_ = (
        1.0
        / (n_features * n_samples)
        * np.sum(np.dot(x2.T, x2) / n_samples - emp_cov**2)
    )

    beta = min(beta_, delta)
    # delta is 0 if the empirical covariance is mu * I, as it is for a single
    # variable. It is the shrinkage target then, so the shrinkage is arbitrary.
    shrinkage = 0.0 if delta == 0 else beta / delta
    # shrink towards the scaled identity matrix, mu * I
    cov = (1.0 - shrinkage) * emp_cov
    cov.flat[:: n_features + 1] += shrinkage * mu
    return _NaiveLedoitWolfResult(cov=cov, method="naive ledoit wolf")


@_returns_python_scalars
def coef_normalize_cov_truncated(frac, k_vars):
    """
    Factor for consistency of truncated cov at normal distribution

    This is usually denoted by `b`. Here, it is calculated as `1 / b`.
    Trimming threshold is based on chisquare distribution.

    Parameters
    ----------
    frac : float in (0, 1)
        Fraction (probability) of observations that are not trimmed.
    k_vars : int
        Number of variables, i.e., dimension of multivariate random variable.

    Returns
    -------
    fac : float
        Factor to multiply the raw trimmed covariance.

    Notes
    -----
    TODO: it might be better to use alpha = 1 - frac as argument instead.
    Uses explicit formula from Riani, Cerioli and Torti (2014) equation (3)
    which is also in Rocke and Woodroff (1996) Outliers equation (5).

    References
    ----------
    .. [1] Riani, Marco, Andrea Cerioli, and Francesca Torti. “On Consistency
       Factors and Efficiency of Robust S-Estimators.” TEST 23, no. 2 (February
       4, 2014): 356-87. https://doi.org/10.1007/s11749-014-0357-7.

    .. [2] Rocke, David M., and David L. Woodruff. “Identification of Outliers
       in Multivariate Data.” Journal of the American Statistical
       Association 91, no. 435 (1996): 1047-61.
       https://doi.org/10.2307/2291724.
    """
    # todo: use isf(alpha, k_vars) instead?
    fac = 1 / (stats.chi2.cdf(stats.chi2.ppf(frac, k_vars), k_vars + 2) / frac)
    return fac


# reweight adapted from OGK reweight step
def _reweight(x, loc, cov, trim_frac=0.975, ddof=1):
    """
    Reweighting step, trims data and computes Pearson covariance

    Parameters
    ----------
    x : ndarray
        Multivariate data with observation in rows.
    loc : ndarray
        Location, mean or center of the data.
    cov : ndarray
        Covariance for computing Mahalanobis distance.
    trim_frac : float in (0, 1), optional
        This is the coverage, (1 - trim_frac) is tail probability for chi2
        distribution. (todo: change name)
    ddof : int or float, optional
        Delta degrees of freedom used for trimmed Pearson covariance
        computed with `np.cov`.

    Returns
    -------
    cov : ndarray
        Covariance matrix of trimmed data, not rescaled to account for
        trimming.
    loc : ndarray
        Mean of trimmed data.

    See Also
    --------
    coef_normalize_cov_truncated

    Notes
    -----
    This reweighting step is used in OGK and in literature also for MCD.
    Trimming is metric with cutoff computed under the assumption that the
    Mahalanobis distances are chi-square distributed.
    """
    beta = trim_frac
    nobs, k_vars = x.shape
    # d = (((z - loc_z) / scale_z)**2).sum(1) # for orthogonal
    d = mahalanobis(x - loc, cov)
    # only hard thresholding right now
    dmed = np.median(d)
    cutoff = dmed * stats.chi2.isf(1 - beta, k_vars) / stats.chi2.ppf(0.5, k_vars)
    mask = d <= cutoff
    sample = x[mask]
    loc = sample.mean(0)
    cov = np.atleast_2d(np.cov(sample.T, ddof=ddof))
    return cov, loc


def _rescale(x, loc, cov):
    """
    Rescale covariance to be consistent with normal distribution

    This matches median of mahalanobis distance with the chi-square
    distribution. This assumes that the data is normally distributed.

    Parameters
    ----------
    x : array_like
        Sample data, 2-dim with observation in rows.
    loc : ndarray
        Mean or center of data.
    cov : ndarray
        Covariance estimate.

    Returns
    -------
    ndarray
        Rescaled covariance.

    Notes
    -----
    This rescaling is used in several functions to compute rescaled
    Mahalanobis distances for trimming.
    """
    x = np.asarray(x)
    k_vars = x.shape[1]
    d = mahalanobis(x - loc, cov)
    dmed = np.median(d)
    fac = dmed / stats.chi2.ppf(0.5, k_vars)
    return cov * fac


# # GK and OGK ###


def _is_singular(cov):
    """
    Check if a covariance matrix is numerically singular

    Parameters
    ----------
    cov : ndarray
        Square covariance matrix.

    Returns
    -------
    bool
        True if a variable has a variance of zero, or if the rank of the
        correlation matrix is below its dimension. The rank is computed with
        the default tolerance of `numpy.linalg.matrix_rank`.

    Notes
    -----
    LAPACK only reports a singular matrix if a pivot of the LU factorization
    is exactly zero. A matrix that is singular but has rounding errors, for
    example the covariance of fewer observations than variables, can have
    pivots that are not exactly zero, depending on the platform, and
    ``numpy.linalg.solve`` returns huge values without an error.

    The rank is that of the correlation matrix so that it does not depend on
    the scales of the variables. The rank of the covariance matrix itself is
    too low if the ratio of the variances is above about 1e15, even if the
    correlation matrix is well conditioned.
    """
    var = np.diag(cov)
    if not np.all(var > 0):
        return True
    sd = np.sqrt(var)
    return bool(np.linalg.matrix_rank(cov / np.outer(sd, sd)) < len(cov))


def mahalanobis(data, cov=None, cov_inv=None, sqrt=False):
    """
    Mahalanobis distance squared

    Parameters
    ----------
    data : array_like
        Multivariate data with observation in rows. Data is assumed to be
        already centered.
    cov : array_like, optional
        Covariance matrix used in computing distance.
        This is only used if cov_inv is None.
    cov_inv : array_like, optional
        Inverse covariance matrix used in computing distance.
        One of cov and cov_inv needs to be provided.

        .. deprecated:: 0.16.0

           A SciPy sparse `cov_inv` warns and is converted to a dense array.
           It will raise a ``ValueError`` in statsmodels 0.18.
    sqrt : bool, optional
        If False, then the squared distance is returned.
        If True, then the square root is returned.

    Returns
    -------
    ndarray
        Mahalanobis distances or squared distance.

    Notes
    -----
    If `cov` is numerically singular, then the Moore-Penrose pseudo-inverse of
    `cov` is used. This is the case if a variable has a variance of zero, or
    if the rank of the correlation matrix is below its dimension, using the
    default tolerance of `numpy.linalg.matrix_rank`.

    .. versionchanged:: 0.16.0

       Integer and boolean `cov` is converted to double. An int8 or uint8 `cov` raised a
       TypeError, as did a half precision `cov`, an object array of numbers and a
       DataFrame with pandas nullable dtypes, which are also converted to double.

       A DataFrame `cov_inv` is used as an ndarray, so that the distances are an
       ndarray. Before, they were a Series, with an object dtype for pandas
       nullable dtypes.
    """
    # another option would be to allow also cov^{-0.5) as keyword
    x = array_like(data, "data", dtype=np.floating, mindim=0)
    if cov_inv is not None:
        if sparse.issparse(cov_inv):
            warnings.warn(
                "A sparse cov_inv is deprecated and will raise a ValueError in "
                "statsmodels 0.18. It is converted to a dense array. Pass "
                "cov_inv.toarray() instead.",
                FutureWarning,
                stacklevel=_stacklevel_outside_statsmodels(),
            )
            cov_inv = cov_inv.toarray()
        cov_inv = array_like(cov_inv, "cov_inv", dtype=np.floating, mindim=0)
        # einsum might be a bit faster
        d = (x * cov_inv.dot(x.T).T).sum(1)
    elif cov is not None:
        cov = array_like(cov, "cov", dtype=np.floating, mindim=0)
        if cov.ndim == 2 and cov.shape[0] == cov.shape[1] and _is_singular(cov):
            # A singular covariance, for example a starting covariance, must
            # not abort the candidate.
            sol = np.linalg.pinv(cov).dot(x.T)
        else:
            # raises LinAlgError if cov is not square
            sol = np.linalg.solve(cov, x.T)
        d = (x * sol.T).sum(1)
    else:
        raise ValueError("either cov or cov_inv needs to be given")

    if sqrt:
        d = np.sqrt(d)

    return d


@_returns_python_scalars
def cov_gk1(x, y, scale_func=mad):
    """
    Gnanadesikan and Kettenring covariance between two variables

    Parameters
    ----------
    x : ndarray
        Data array.
    y : ndarray
        Data array.
    scale_func : callable, optional
        Scale function used in computing covariance.
        Default is median absolute deviation, MAD.

    Returns
    -------
    float or ndarray
        GK covariance between x and y. If x and y are 2-D, then the array
        of the covariances between their columns.

    Notes
    -----
    .. versionchanged:: 0.16.0

       Integer and boolean `x` and `y` are converted to double. Their sum and difference
       wrapped around for small integer data, such as int8.
    """
    x, y = _to_float(x), _to_float(y)
    s1 = scale_func(x + y)
    s2 = scale_func(x - y)
    return (s1**2 - s2**2) / 4


def cov_gk(data, scale_func=mad):
    """
    Gnanadesikan and Kettenring covariance matrix estimator

    Parameters
    ----------
    data : array_like
        Multivariate data array with observations in rows.
    scale_func : callable, optional
        Scale function used in computing covariance.
        Default is median absolute deviation, MAD.

    Returns
    -------
    ndarray
        GK covariance matrix of the data.

    Notes
    -----
    This uses a loop over pairs of variables with cov_gk1 to avoid large
    intermediate arrays.

    """
    x = array_like(data, "data", dtype=None, shape=(None, None))
    nobs, k_vars = x.shape
    cov = np.diag(scale_func(x) ** 2)
    for i in range(k_vars):
        for j in range(i):
            cij = cov_gk1(x[:, i], x[:, j], scale_func=scale_func)
            cov[i, j] = cov[j, i] = cij
    return cov


class CovOGKResult(NamedTuple):
    """
    Result of :func:`cov_ogk`.

    Parameters
    ----------
    cov : ndarray
        Estimated covariance, either raw OGK or reweighted OGK.
    mean : ndarray
        Estimated location, either from raw OGK or reweighted OGK.
    mask : ndarray or None
        Boolean mask of observations kept in the reweighting step, or None
        if `reweight` was None.
    mahalanobis_raw : ndarray or None
        Squared robust distances of the raw OGK estimate used for
        reweighting, or None if neither `reweight` nor `rescale_raw` was
        used.
    cov_raw : ndarray
        OGK covariance without reweighting, optionally rescaled.
    loc_raw : ndarray
        Location or center of OGK without reweighting.
    transf0 : ndarray
        Orthogonal transformation matrix accumulated over `maxiter` steps.
    scale_factor : float
        Rescaling factor applied to the reweighted covariance. Equal to 1.0
        if `reweight` was None or `rescale` was False.
    scale_factor_raw : float
        Rescaling factor of the raw covariance, applied to `cov_raw` only if
        `rescale_raw` was True. It also scales the trimming cutoff of the
        reweighting step. Equal to 1.0 if neither `reweight` nor
        `rescale_raw` was used.
    n_trunc : int
        Number of observations trimmed in the reweighting step. Zero if
        `reweight` was None.
    method : str
        Name of the estimation method, "ogk".
    """

    cov: np.ndarray
    mean: np.ndarray
    mask: np.ndarray | None
    mahalanobis_raw: np.ndarray | None
    cov_raw: np.ndarray
    loc_raw: np.ndarray
    transf0: np.ndarray
    scale_factor: float
    scale_factor_raw: float
    n_trunc: int
    method: str


@_returns_python_scalars
def cov_ogk(
    data,
    maxiter=2,
    scale_func=mad,
    cov_func=cov_gk,
    loc_func=lambda x: np.median(x, axis=0),
    reweight=0.9,
    rescale=True,
    rescale_raw=True,
    ddof=1,
):
    """
    Orthogonalized Gnanadesikan and Kettenring covariance estimator

    Based on Maronna and Zamar 2002

    Parameters
    ----------
    data : array_like
        Multivariate data set with observation in rows and variables in
        columns.
    maxiter : int, optional
        Number of iteration steps. According to Maronna and Zamar the
        estimate doesn't improve much after the second iteration and the
        iterations do not converge.
    scale_func : callable, optional
        Scale function over axis=0 used in computing covariance.
        Default is median absolute deviation, MAD.
    cov_func : callable, optional
        Bivariate covariance function. Default is GK.
    loc_func : callable, optional
        Function to compute mean or center over axis=0.
    reweight : float in (0, 1), None or False, optional
        API for this will change.
        If reweight is None or False, then the reweighting step is skipped.
        Otherwise, reweight is the chisquare probability beta for the
        trimming based on estimated robust distances.
        Hard-rejection is currently the only weight function.
    rescale : bool, optional
        If rescale is true, then reweighted covariance is rescaled to be
        consistent at normal distribution.
        This only applies if reweight is not None.
    rescale_raw : bool, optional
        If rescale_raw is true, then the raw, non-reweighted covariance is
        rescaled to be consistent at normal distribution.
    ddof : int, optional
        Degrees of freedom correction for the reweighted sample
        covariance.

    Returns
    -------
    CovOGKResult
        Named tuple with `cov`, `mean`, `cov_raw`, `loc_raw`, and extra
        attributes from intermediate results. See :class:`CovOGKResult` for
        details.

    Notes
    -----
    Compared to R: In robustbase covOGK the default scale and location are
    given by tau_scale with normalization but ddof=0.
    CovOGK of R package rrcov does not agree with this in the default options.

    .. versionchanged:: 0.16.0

       Complex ``data`` with a nonzero imaginary part is deprecated and gives a
       ``FutureWarning``. It will raise a ``TypeError`` after statsmodels 0.18 is
       released.

    References
    ----------
    .. [1] Maronna, Ricardo A, and Ruben H Zamar. “Robust Estimates of Location
       and Dispersion for High-Dimensional Datasets.” Technometrics 44, no. 4
       (November 1, 2002): 307-17. https://doi.org/10.1198/004017002188618509.
    """
    if reweight is False:
        # treat false the same as None
        reweight = None
    if reweight is not None:
        beta = reweight  # alias, need more reweighting options
    else:
        beta = 0.9
    x = array_like(data, "data", dtype=None, shape=(None, None), allow_complex=False)
    nobs, k_vars = x.shape
    z = x
    transf0 = np.eye(k_vars)
    for _ in range(maxiter):
        scale = scale_func(z)
        zs = z / scale
        corr = cov_func(zs, scale_func=scale_func)
        # Maronna, Zamar set diagonal to 1, otherwise small difference to 1
        corr[np.arange(k_vars), np.arange(k_vars)] = 1
        evals, evecs = np.linalg.eigh(corr)
        transf = evecs * scale[:, None]  # A matrix in Maronna, Zamar
        # z = np.linalg.solve(transf, z.T).T
        z = zs.dot(evecs)
        transf0 = transf0.dot(transf)

    scale_z = scale_func(z)
    cov = (transf0 * scale_z**2).dot(transf0.T)

    loc_z = loc_func(z)
    loc = transf0.dot(loc_z)
    # prepare for results
    cov_raw = cov
    loc_raw = loc

    # reweighting or rescaling
    # extra results are None if reweight is None
    mask = None
    d = None
    scale_factor_raw = 1.0
    scale_factor = 1.0
    n_trunc = 0
    if (reweight is not None) or rescale_raw:
        # compute scale_factor_raw and cutoff if needed
        d = (((z - loc_z) / scale_z) ** 2).sum(1)
        # d = mahalanobis(x - loc, cov)
        # only hard thresholding right now
        dmed = np.median(d)
        scale_factor_raw = dmed / stats.chi2.ppf(0.5, k_vars)
        cutoff = scale_factor_raw * stats.chi2.isf(1 - beta, k_vars)

    if reweight is not None:
        mask = d <= cutoff
        n_trunc = nobs - sum(mask)
        sample = x[mask]
        loc = sample.mean(0)
        cov = np.atleast_2d(np.cov(sample.T, ddof=ddof))
        # do we use empirical or theoretical frac, inlier/nobs or 1-beta?
        frac = beta  # n_inlier / nobs
        scale_factor = coef_normalize_cov_truncated(frac, k_vars)
        if rescale:
            cov *= scale_factor

    if rescale_raw:
        cov_raw *= scale_factor_raw

    res = CovOGKResult(
        cov=cov,
        mean=loc,
        mask=mask,
        mahalanobis_raw=d,
        cov_raw=cov_raw,
        loc_raw=loc_raw,
        transf0=transf0,
        scale_factor=scale_factor,
        scale_factor_raw=scale_factor_raw,
        n_trunc=n_trunc,
        method="ogk",
    )

    return res


# # Tyler ###


class CovTylerResult(NamedTuple):
    """
    Result of :func:`cov_tyler`.

    Parameters
    ----------
    cov : ndarray
        Estimate of the scatter matrix.
    n_iter : int
        Number of iterations used in finding a solution. If n_iter is less
        than maxiter, then the iteration converged.
    method : str
        Name of the estimation method, "tyler".
    """

    cov: np.ndarray
    n_iter: int
    method: str


def cov_tyler(data, start_cov=None, normalize=False, maxiter=100, eps=1e-13):
    """
    Tyler's M-estimator for normalized covariance (scatter)

    The underlying (population) mean of the data is assumed to be zero.

    Parameters
    ----------
    data : array_like
        Data array with observations in rows and variables in columns.
    start_cov : array_like, optional
        Starting covariance for iterative solution.
    normalize : {False, "trace", "det", "normal", "weights"}, optional
        If normalize is False (default), then the unscaled tyler scatter matrix
        is returned.

        Four types of normalization, i.e., rescaling are available by defining
        string option:

        - "trace" :
          The scatter matrix is normalized to have trace equal to the number
          of columns in the data.
        - "det" :
          The scatter matrix is normalized to have determinant equal to 1.
        - "normal" :
          The scatter matrix is rescaled to be consistent when data is normally
          distributed. Rescaling is based on median of the mahalanobis
          distances and assuming chisquare distribution of the distances.
        - "weights" :
          The scatter matrix is the shape matrix with trace equal to the
          number of columns times Tyler's weights-based estimate of scale,
          the inverse of the mean of the weights
          ``k_vars / (x_i' shape^{-1} x_i)``. See Ollila et al 2023.

    maxiter : int, optional
        Maximum number of iterations to find the solution. If it is 0, then
        the normalized starting matrix is returned.

        .. deprecated:: 0.16.0

           A negative `maxiter` warns and is treated as 0. It will raise a
           ``ValueError`` after statsmodels 0.18 is released.
    eps : float, optional
        Convergence criterion. The maximum absolute distance needs to be
        smaller than eps for convergence.

    Returns
    -------
    CovTylerResult
        Named tuple with `cov`, `n_iter`, and `method`. See
        :class:`CovTylerResult` for details.

    Raises
    ------
    ValueError
        If a row of `data` is zero. Tyler's weights
        ``k_vars / (x_i' shape^{-1} x_i)`` are not defined for an
        observation at the origin, the assumed center of the data.

        .. deprecated:: 0.16.0

           With ``maxiter=0``, which does not use the weights, rows of zeros
           warn and the normalized starting matrix is returned, except for
           ``normalize="normal"`` or ``"weights"``. This will raise a
           ``ValueError`` in statsmodels 0.18.

    Notes
    -----
    .. versionchanged:: 0.16.0

       ``normalize="normal"`` returns the rescaled scatter matrix. Before,
       the rescaled matrix was computed and discarded, so that the
       unnormalized scatter matrix was returned.

    .. versionchanged:: 0.16.0

       ``normalize="weights"`` is scale equivariant. Before, the result was
       multiplied by the extra factor ``trace(c) / k_vars`` of the
       unnormalized scatter matrix ``c``, which depends on the scale of the
       data and on the starting matrix.

    .. versionchanged:: 0.16.0

       A row of zeros in `data` raises a ``ValueError``. Before, the
       estimate was nan or the iterations raised an error from the
       Cholesky decomposition. ``maxiter=0`` with ``normalize="weights"``
       returns the starting matrix normalized with its own weights; before,
       it raised ``UnboundLocalError``. With ``maxiter=0``, `start_cov` is
       no longer modified in place.

    References
    ----------
    .. [1] Tyler, David E. “A Distribution-Free M-Estimator of Multivariate
       Scatter.” The Annals of Statistics 15, no. 1 (March 1, 1987): 234-51.
    .. [2] Soloveychik, I., and A. Wiesel. 2014. Tyler's Covariance Matrix
       Estimator in Elliptical Models With Convex Structure.
       IEEE Transactions on Signal Processing 62 (20): 5251-59.
       doi:10.1109/TSP.2014.2348951.
    .. [3] Ollila, Esa, Daniel P. Palomar, and Frederic Pascal.
       “Affine Equivariant Tyler's M-Estimator Applied to Tail Parameter
       Learning of Elliptical Distributions.” arXiv, May 7, 2023.
       https://doi.org/10.48550/arXiv.2305.04330.
    """
    x = array_like(data, "data", shape=(None, None))
    nobs, k_vars = x.shape
    start_cov = array_like(
        start_cov, "start_cov", optional=True, shape=(k_vars, k_vars)
    )
    if normalize is not False and normalize is not None:
        normalize = string_like(
            normalize,
            "normalize",
            options=("trace", "det", "normal", "weights"),
            lower=False,
        )
    maxiter = int_like(maxiter, "maxiter", bool_deprecated=True)
    if maxiter < 0:
        warnings.warn(
            f"maxiter must be non-negative, got {maxiter}. A negative maxiter "
            "is treated as 0, no iteration, and will raise a ValueError after "
            "statsmodels 0.18 is released. Use maxiter=0 instead.",
            FutureWarning,
            stacklevel=_stacklevel_outside_statsmodels(),
        )
    eps = float_like(eps, "eps")
    zero_rows = np.flatnonzero(~np.any(x, axis=1))
    if zero_rows.size > 0:
        # without iterations the weights are not used, unless the
        # normalization needs the distances; a start from the data is
        # singular if the mad of a variable is zero
        if (
            maxiter <= 0
            and normalize not in ("normal", "weights")
            and (start_cov is not None or np.all(mad(x, center=0) > 0))
        ):
            warnings.warn(
                "Rows of zeros in data with maxiter=0 are deprecated and will "
                "raise a ValueError in statsmodels 0.18. The normalized "
                "starting matrix is returned, which does not use Tyler's "
                "weights. Remove the rows of zeros from data.",
                FutureWarning,
                stacklevel=_stacklevel_outside_statsmodels(),
            )
        else:
            raise ValueError(
                f"data has {zero_rows.size} row(s) of zeros, the first at index "
                f"{zero_rows[0]}. Tyler's weights are not defined for an "
                "observation at the origin, the assumed center of the data."
            )
    # kn = k_vars * 1. / nobs
    if start_cov is not None:
        # a copy, the normalizations below work in place
        c = start_cov.copy()
    else:
        c = np.diag(mad(x, center=0) ** 2)

    dtrtri = get_lapack_funcs("trtri", dtype=np.float64, ilp64="preferred")
    # Tyler's M-estimator of shape (scatter) matrix
    n_iter = 0
    for _ in range(maxiter):
        # this is old code, slower than new version, but more literal
        # c_inv = np.linalg.pinv(c)
        # c_old = c
        # c = kn * sum(np.outer(xi, xi) / np.inner(xi, c_inv.dot(xi))
        #              for xi in x)
        n_iter += 1
        c_old = c
        ichol, _ = dtrtri(linalg.cholesky(c, lower=False), lower=0)
        v = x @ ichol
        dist_mahal_2 = np.einsum("ij,ji->i", v, v.T)
        weights = k_vars / dist_mahal_2[:, None]
        xw = np.sqrt(weights) * x
        c = xw.T @ xw / nobs

        diff = np.max(np.abs(c - c_old))
        if diff < eps:
            break

    if normalize is False or normalize is None:
        pass
    elif normalize == "trace":
        c /= np.trace(c) / k_vars
    elif normalize == "det":
        c /= _det_root(c)
    elif normalize == "normal":
        c = _rescale(x, np.zeros(k_vars), c)
    elif normalize == "weights":
        # Tyler's weights-based estimate of scale, eq. (6) in Ollila et al.
        # (2023), is 1 / mean(w_i) for the weights w_i = k / (x_i' V^-1 x_i)
        # of the shape matrix V = c k / trace(c). The weights of c are
        # trace(c) / k times those of V, so V / mean(w_i) = c / mean(weights).
        if n_iter == 0:
            # no iteration, the weights of the starting matrix
            weights = k_vars / mahalanobis(x, cov=c)[:, None]
        c /= weights.mean()

    return CovTylerResult(cov=c, n_iter=n_iter, method="tyler")


class CovTylerRegularizedResult(NamedTuple):
    """
    Result of :func:`cov_tyler_regularized` and
    :func:`cov_tyler_pairs_regularized`.

    Parameters
    ----------
    cov : ndarray
        Estimate of the scatter matrix.
    n_iter : int
        Number of iterations used in finding a solution. If n_iter is less
        than maxiter, then the iteration converged.
    shrinkage_factor : float
        Shrinkage factor that was used in the estimation. This will be the
        same as the function argument if it was not None.
    corr : ndarray or None
        Correlation matrix used in the plugin shrinkage factor estimation,
        or None if shrinkage_factor was given.
    """

    cov: np.ndarray
    n_iter: int
    shrinkage_factor: float
    corr: np.ndarray | None


def cov_tyler_regularized(
    data, start_cov=None, normalize=None, shrinkage_factor=None, maxiter=100, eps=1e-13
):
    """
    Regularized Tyler's M-estimator for normalized covariance (shape)

    The underlying (population) mean of the data is assumed to be zero.

    Parameters
    ----------
    data : array_like
        Data array with observations in rows and variables in columns.
    start_cov : array_like, optional
        Starting covariance for iterative solution.
    normalize : bool, optional
        Not used. The scatter matrix always has trace equal to the number of
        columns in the data.

        .. deprecated:: 0.16.0

           normalize has no effect and will be removed after statsmodels
           0.18 is released.
    shrinkage_factor : float in [0, 1], optional
        Shrinkage for the scatter estimate. If it is zero, then no shrinkage
        is performed. If it is None, then the shrinkage factor will be
        determined by a plugin estimator.

        .. deprecated:: 0.16.0

           A bool warns and is used as 0 or 1. It will raise a ``TypeError``
           in statsmodels 0.18.
    maxiter : int, optional
        Maximum number of iterations to find the solution.
    eps : float, optional
        Convergence criterion. The maximum absolute distance needs to be
        smaller than eps for convergence.

    Returns
    -------
    CovTylerRegularizedResult
        Named tuple with `cov`, `n_iter`, `shrinkage_factor`, and `corr`.
        See :class:`CovTylerRegularizedResult` for details.

    Notes
    -----
    If the shrinkage factor is None, then a plugin is used as described in
    Chen and Wiesel 2011. The required trace for a pilot scatter estimate is
    obtained by the covariance rescaled by MAD estimate for the variance.
    The plugin is not defined for a single variable, the shrinkage factor is
    set to zero in that case. The normalized scatter of a single variable is
    always 1.

    References
    ----------
    .. [1] Chen, Yilun, A. Wiesel, and A.O. Hero. “Robust Shrinkage
       Estimation of High-Dimensional Covariance Matrices.” IEEE Transactions
       on Signal Processing 59, no. 9 (September 2011): 4097-4107.
       https://doi.org/10.1109/TSP.2011.2138698.
    """
    if normalize is not None:
        warnings.warn(
            "normalize has no effect, the scatter matrix always has trace "
            "equal to the number of columns. It is deprecated and will be "
            "removed after statsmodels 0.18 is released.",
            FutureWarning,
            stacklevel=_stacklevel_outside_statsmodels(),
        )
    x = array_like(data, "data", shape=(None, None))
    nobs, k_vars = x.shape
    start_cov = array_like(
        start_cov, "start_cov", optional=True, shape=(k_vars, k_vars)
    )
    shrinkage_factor = float_like(shrinkage_factor, "shrinkage_factor", optional=True)
    maxiter = int_like(maxiter, "maxiter", bool_deprecated=True)
    eps = float_like(eps, "eps")
    kn = k_vars * 1.0 / nobs

    # calculate MAD only once if needed
    if start_cov is None or shrinkage_factor is None:
        scale_mad = mad(x, center=0)

    if shrinkage_factor is None:
        # maybe some things here are redundant
        xd = x / x.std(0)  # scale_mad
        corr = xd.T.dot(xd)
        corr *= np.outer(scale_mad, scale_mad)
        corr *= k_vars / np.trace(corr)
        tr = np.trace(corr.dot(corr))

        n, k = nobs, k_vars
        if k == 1:
            # The plugin is 0 / 0 for a single variable. The normalized
            # scatter is 1 for any shrinkage factor.
            sf = 0.0
        else:
            # Chen and Wiesel 2011 equation (13)
            sf = k * k + (1 - 2.0 / k) * tr
            sf /= (k * k - n * k - 2 * n) + (n + 1 + 2.0 * (n - 1.0) / k) * tr
        shrinkage_factor = sf
    else:
        corr = None

    if start_cov is not None:
        c = start_cov
    else:
        c = np.diag(scale_mad**2)

    identity = np.eye(k_vars)

    n_iter = 0
    for _ in range(maxiter):
        n_iter += 1
        c_inv = np.linalg.pinv(c)
        c_old = c
        dist_mahal_2 = np.einsum("ij,ij->i", x @ c_inv, x)
        xw = x / np.sqrt(dist_mahal_2)[:, None]
        c0 = kn * xw.T @ xw
        if shrinkage_factor != 0:
            c = (1 - shrinkage_factor) * c0 + shrinkage_factor * identity
        else:
            c = c0

        c *= k_vars / np.trace(c)

        diff = np.max(np.abs(c - c_old))
        if diff < eps:
            break

    res = CovTylerRegularizedResult(
        cov=c, n_iter=n_iter, shrinkage_factor=shrinkage_factor, corr=corr
    )
    return res


def cov_tyler_pairs_regularized(
    data_iterator,
    start_cov=None,
    normalize=False,
    shrinkage_factor=None,
    nobs=None,
    k_vars=None,
    maxiter=100,
    eps=1e-13,
):
    """
    Tyler's M-estimator for normalized covariance (scatter)

    .. deprecated:: 0.16.0

       cov_tyler_pairs_regularized is deprecated and will be removed after
       statsmodels 0.18 is released. It is experimental, its default start
       covariance and shrinkage factor do not work, and nothing in
       statsmodels uses it. :func:`cov_tyler_regularized` is the regularized
       Tyler estimator for a data array.

    The underlying (population) mean of the data is assumed to be zero.

    This is experimental, calculation of start_cov and shrinkage factor
    doesn't work. This is intended for cluster robust and HAC covariance
    matrices that need to iterate over pairs of observations that are
    correlated.

    Parameters
    ----------
    data_iterator : restartable iterator
        Needs to provide two elements xi and xj per iteration.
    start_cov : ndarray, optional
        Starting covariance for iterative solution.
    normalize : bool, optional
        If True, then the scatter matrix is normalized to have trace equal
        to the number of columns in the data.
    shrinkage_factor : float in [0, 1], optional
        Shrinkage for the scatter estimate. If it is zero, then no shrinkage
        is performed. If it is None, then the shrinkage factor will be
        determined by a plugin estimator.
    nobs : int, optional
        Number of observations, needed because data_iterator does not
        provide its length.
    k_vars : int, optional
        Number of variables, needed because data_iterator does not provide
        the dimension of the data.
    maxiter : int, optional
        Maximum number of iterations to find the solution.
    eps : float, optional
        Convergence criterion. The maximum absolute distance needs to be
        smaller than eps for convergence.

    Returns
    -------
    CovTylerRegularizedResult
        Named tuple with `cov`, `n_iter`, `shrinkage_factor`, and `corr`.
        See :class:`CovTylerRegularizedResult` for details.

    Notes
    -----
    If the shrinkage factor is None, then a plugin is used as described in
    Chen and Wiesel 2011. The required trace for a pilot scatter estimate is
    obtained by the covariance rescaled by MAD estimate for the variance.

    References
    ----------
    .. [1] Chen, Yilun, A. Wiesel, and A.O. Hero. “Robust Shrinkage Estimation
       of High-Dimensional Covariance Matrices.” IEEE Transactions on Signal
       Processing 59, no. 9 (September 2011): 4097-4107.
       https://doi.org/10.1109/TSP.2011.2138698.
    """
    warnings.warn(
        "cov_tyler_pairs_regularized is deprecated and will be removed after "
        "statsmodels 0.18 is released. Use cov_tyler_regularized for a data "
        "array.",
        FutureWarning,
        stacklevel=_stacklevel_outside_statsmodels(),
    )
    x = data_iterator
    # x = np.asarray(data)
    # nobs, k_vars = x.shape

    # calculate MAD only once if needed
    if start_cov is None or shrinkage_factor is None:
        scale_mad = mad(x, center=0)

    if shrinkage_factor is None:
        # maybe some things here are redundant
        xd = x / x.std(0)  # scale_mad
        corr = xd.T.dot(xd)
        corr *= np.outer(scale_mad, scale_mad)
        corr *= k_vars / np.trace(corr)
        tr = np.trace(corr.dot(corr))

        n, k = nobs, k_vars
        # Chen and Wiesel 2011 equation (13)
        sf = k * k + (1 - 2.0 / k) * tr
        sf /= (k * k - n * k - 2 * n) + (n + 1 + 2.0 * (n - 1.0) / k) * tr
        shrinkage_factor = sf
    else:
        corr = None

    if start_cov is not None:
        c = start_cov
    else:
        c = np.diag(scale_mad**2)

    identity = np.eye(k_vars)
    kn = k_vars * 1.0 / nobs
    n_iter = 0
    for _ in range(maxiter):
        n_iter += 1
        c_inv = np.linalg.pinv(c)
        c_old = c
        # this could be vectorized but could use a lot of memory
        # TODO:  try to work in vectorized batches
        # weights is a problem if iterator should be ndarray
        # c0 = kn * sum(np.outer(xi, xj) / np.inner(xi, c_inv.dot(xj))
        #               for xi, xj in x)
        c0 = kn * sum(
            np.outer(xij[0], xij[1]) / np.inner(xij[0], c_inv.dot(xij[1])) for xij in x
        )
        if shrinkage_factor != 0:
            c = (1 - shrinkage_factor) * c0 + shrinkage_factor * identity
        else:
            c = c0

        c *= k_vars / np.trace(c)

        diff = np.max(np.abs(c - c_old))
        if diff < eps:
            break

    res = CovTylerRegularizedResult(
        cov=c, n_iter=n_iter, shrinkage_factor=shrinkage_factor, corr=corr
    )
    return res


# # iterative, M-estimators and related


def cov_weighted(
    data, weights, center=None, weights_cov=None, weights_cov_denom=None, ddof=1
):
    """
    Weighted mean and covariance (for M-estimators)

    wmean = sum (weights * data) / sum(weights)
    wcov = sum (weights_cov * data_i data_i') / weights_cov_denom

    The options for weights_cov_denom are described in Parameters.
    By default both mean and cov are averages based on the same
    weights.

    Parameters
    ----------
    data : array_like, 2-D
        Observations in rows, variables in columns.
        No missing value handling.
    weights : ndarray, 1-D
        Weights array with length equal to the number of observations.
    center : ndarray, optional
        If None, then the weighted mean is subtracted from the data.
        If center is provided, then it is used instead of the
        weighted mean.
    weights_cov : ndarray, optional
        Weights for the covariance, 1-D with length equal to the number of
        observations. If None, then the same weights as for the mean are
        used.
    weights_cov_denom : float or "det", optional
        Specifies the denominator for the weighted covariance.
        If None, then the sum of weights - ddof are used and the covariance is
        an average cross product.
        If "det", then the weighted covariance is normalized such that
        det(wcov) is 1.
        If weights_cov_denom is 1, then the weighted cross product is returned
        without averaging or scaling (sum of squares).
        Otherwise it is used directly as denominator after subtracting
        ddof.
    ddof : int or float, optional
        Covariance degrees of freedom correction, only used if
        weights_cov_denom is None or a float.

    Returns
    -------
    wcov : ndarray
        Weighted covariance.
    wmean : ndarray
        Weighted mean.

    Raises
    ------
    numpy.linalg.LinAlgError
        If ``weights_cov_denom="det"`` and the root of the determinant of the
        weighted covariance is not finite and positive, for example if the
        weighted covariance is singular.

    Notes
    -----
    The extra options are available to cover the general M-estimator
    for location and scatter with estimating equations (using data x):

    sum (weights * (x - m)) = 0
    sum (weights_cov * (x_i - m) * (x_i - m)') - weights_cov_denom * cov = 0

    where the weights are functions of the mahalanobis distance of the
    residuals, and m is the mean.

    In the default case
    wmean = ave (w_i x_i)
    wcov = ave (w_i (x_i - m) (x_i - m)')

    .. versionchanged:: 0.16.0

       Integer and boolean `data` and `weights` are converted to double. Weighted sums
       and cross products of small integer data, such as int8, overflowed.

       Complex ``data`` with a nonzero imaginary part is deprecated and gives a
       ``FutureWarning``. It will raise a ``TypeError`` after statsmodels 0.18 is
       released.

    References
    ----------
    .. [1] Rocke, D. M., and D. L. Woodruff. 1993. Computation of Robust
       Estimates of Multivariate Location and Shape.
       Statistica Neerlandica 47 (1): 27-42.
       doi:10.1111/j.1467-9574.1993.tb01404.x.
    """

    data = _check_complex(data, "data")
    data, weights = _to_float(data), _to_float(weights)
    wsum = weights.sum()
    if weights_cov is None:
        weights_cov = weights
        wsum_cov = wsum
    else:
        wsum_cov = None  # calculate below only if needed

    if center is None:
        wmean = weights.dot(data) / wsum
    else:
        wmean = center

    xdm = data - wmean
    wcov = (weights_cov * xdm.T).dot(xdm)
    if weights_cov_denom is None:
        if wsum_cov is None:
            wsum_cov = weights_cov.sum()
        wcov /= wsum_cov - ddof  # * np.sum(weights_cov**2) / wsum_cov)
    elif weights_cov_denom == "det":
        scale = _det_root(wcov)
        if not np.isfinite(scale) or scale <= 0:
            # a singular or indefinite scatter cannot be normalized
            raise np.linalg.LinAlgError(
                "weighted covariance determinant must be positive and finite,"
                f" got root {scale!r}"
            )
        wcov /= scale
    elif weights_cov_denom == 1:
        pass
    else:
        wcov /= weights_cov_denom - ddof

    return wcov, wmean


def weights_mvt(distance, df, k_vars):
    """
    Weight function based on multivariate t distribution

    .. deprecated:: 0.16.0

       weights_mvt is deprecated and will be removed after statsmodels 0.18
       is released. Nothing in statsmodels uses it. The weights are
       ``(df + k_vars) / (df + distance)``.

    Parameters
    ----------
    distance : ndarray
        Squared Mahalanobis distance.
    df : int or float
        Degrees of freedom of the t distribution.
    k_vars : int
        Number of variables in the multivariate sample.

    Returns
    -------
    weights : ndarray
        Weights calculated for the given distances.

    References
    ----------
    .. [1] Finegold, Michael A., and Mathias Drton. 2014. Robust Graphical
       Modeling with T-Distributions. arXiv:1408.2033 [Cs, Stat], August.
       http://arxiv.org/abs/1408.2033.

    .. [2] Finegold, Michael, and Mathias Drton. 2011. Robust graphical
       modeling of gene networks using classical and alternative
       t-distributions. The Annals of Applied Statistics 5 (2A): 1057-80.
    """
    warnings.warn(
        "weights_mvt is deprecated and will be removed after statsmodels 0.18 "
        "is released. Use (df + k_vars) / (df + distance) instead.",
        FutureWarning,
        stacklevel=_stacklevel_outside_statsmodels(),
    )
    w = (df + k_vars) / (df + distance)
    return w


def weights_quantile(distance, frac=0.5, rescale=None):
    """
    Weight function for cutoff weights

    The weight function is an indicator function for distances smaller than
    the frac quantile.

    Parameters
    ----------
    distance : array_like
        Mahalanobis distance or other measure of outlyingness.
    frac : float in (0, 1), optional
        Quantile of distance used as the cutoff for the indicator weights.
    rescale : bool, optional
        Not used.

        .. deprecated:: 0.16.0

           rescale has no effect and will be removed after statsmodels 0.18
           is released.

    Returns
    -------
    ndarray
        Indicator weights, 1 if distance is below the cutoff, 0 otherwise.
    """
    if rescale is not None:
        warnings.warn(
            "rescale has no effect. It is deprecated and will be removed after "
            "statsmodels 0.18 is released.",
            FutureWarning,
            stacklevel=_stacklevel_outside_statsmodels(),
        )
    distance = array_like(distance, "distance")
    frac = float_like(frac, "frac")
    cutoff = np.percentile(distance, frac * 100)
    w = (distance < cutoff).astype(int)
    return w


class _CovIterResult(NamedTuple):
    """
    Result of :func:`_cov_iter`.

    .. deprecated:: 0.16.0

       The public name ``statsmodels.robust.covariance.CovIterResult`` is deprecated
       and will be removed after statsmodels 0.18 is released. It has no
       replacement.

    Parameters
    ----------
    cov : ndarray
        Estimated covariance, rescaled to be approximately consistent at
        the normal distribution.
    mean : ndarray
        Weighted mean from the final iteration.
    weights : ndarray
        Weights from the final iteration.
    mahalanobis : ndarray
        Mahalanobis distances computed at the final covariance estimate.
    scale_factor : float
        Rescaling factor applied to `cov`.
    n_iter : int
        Number of iterations used in finding a solution.
    converged : bool
        Whether the iteration converged before `maxiter` was reached.
    method : str
        Name of the estimation method, "m-estimator".
    weights_func : callable
        The `weights_func` argument that was used.
    """

    cov: np.ndarray
    mean: np.ndarray
    weights: np.ndarray
    mahalanobis: np.ndarray
    scale_factor: float
    n_iter: int
    converged: bool
    method: str
    weights_func: object


def _cov_iter(
    data,
    weights_func,
    weights_args=None,
    cov_init=None,
    rescale="med",
    maxiter=3,
    atol=1e-14,
    rtol=1e-6,
):
    """
    Iterative robust covariance estimation using weights

    This is in the style of M-estimators for given weight function.

    Note: whether this is normalized to be consistent with the
    multivariate normal case depends on the weight function.

    TODO: options for rescale instead of just median

    Parameters
    ----------
    data : array_like
        Multivariate data with observations in rows.
    weights_func : callable
        Function to calculate weights from the distances and weights_args.
    weights_args : tuple, optional
        Extra arguments for the weights_func.
    cov_init : ndarray, square 2-D, optional
        Initial covariance matrix. If None, then the sample covariance of
        `data` is used.
    rescale : {"med"}, optional
        If "med" then the resulting covariance matrix is normalized so it is
        approximately consistent with the normal distribution. Rescaling is
        based on the median of the distances and of the chisquare distribution.
        Other options are not yet available.
    maxiter : int, optional
        Maximum number of iterations.
    atol : float, optional
        Absolute convergence tolerance for `numpy.allclose` comparison of
        the covariance in successive iterations.
    rtol : float, optional
        Relative convergence tolerance for `numpy.allclose` comparison of
        the covariance in successive iterations.

    Returns
    -------
    _CovIterResult
        Named tuple with `cov`, `mean`, `weights`, `mahalanobis`,
        `scale_factor`, `n_iter`, `converged`, `method`, and
        `weights_func`. See :class:`_CovIterResult` for details.

    Notes
    -----
    This iterates over calculating the mahalanobis distance and weighted
    covariance. See Feingold and Drton 2014 for the motivation using weights
    based on the multivariate t distribution. Note that this does not calculate
    their alternative t distribution which requires numerical or Monte Carlo
    integration.

    References
    ----------
    .. [1] Finegold, Michael, and Mathias Drton. 2011. Robust graphical
       modeling of gene networks using classical and alternative
       t-distributions. Annals of Applied Statistics 5 (2A): 1057-80.
    """
    data = np.asarray(data)
    nobs, k_vars = data.shape

    if cov_init is None:
        cov_init = np.atleast_2d(np.cov(data.T))

    converged = False
    cov = cov_init
    n_iter = 0
    for _ in range(maxiter):
        n_iter += 1
        cov_old = cov
        dist = mahalanobis(data, cov=cov)
        w = weights_func(dist, *weights_args)
        cov, mean = cov_weighted(data, w)
        if np.allclose(cov, cov_old, atol=atol, rtol=rtol):
            converged = True
            break

    # recompute maha distance at final estimate
    dist = mahalanobis(data, cov=cov)

    string_like(rescale, "rescale", options=("med",), lower=False)
    s = np.median(dist) / stats.chi2.ppf(0.5, k_vars)
    cov *= s

    res = _CovIterResult(
        cov=cov,
        mean=mean,
        weights=w,
        mahalanobis=dist,
        scale_factor=s,
        n_iter=n_iter,
        converged=converged,
        method="m-estimator",
        weights_func=weights_func,
    )
    return res


class _CovStartingResult(NamedTuple):
    """
    One robust starting covariance estimate from :func:`_cov_starting`.

    .. deprecated:: 0.16.0

       The public name ``statsmodels.robust.covariance.CovStartingResult`` is deprecated
       and will be removed after statsmodels 0.18 is released. It has no
       replacement.

    Parameters
    ----------
    cov : ndarray
        Estimate of the covariance or correlation matrix.
    mean : ndarray
        Estimate of the mean or center.
    method : str
        Name identifying the estimation method used for this starting
        covariance.
    """

    cov: np.ndarray
    mean: np.ndarray
    method: str


def _cov_starting(data, standardize=False, quantile=0.5, retransform=False):
    """
    Compute some robust starting covariances

    The returned covariance matrices are intended as starting values
    for further processing. The main purpose is for algorithms with high
    breakdown point.
    The quality as standalone covariance matrices varies and might not
    be very good.

    Preliminary version. This will still be changed. Options and defaults can
    change, additional covariance methods will be added and return extended.

    Parameters
    ----------
    data : array_like
        Multivariate data with observations in rows (axis=0).
    standardize : bool, optional
        If False, then the data is only centered (by median).
        If True, then the data is standardized using median and mad-scale.
        This scaling is only intermediate, the returned covariance compensates
        for the initial scaling.
    quantile : float in [0.5, 1], optional
        Parameter used for `_cov_iter` estimation.
    retransform : bool, optional
        If standardize and retransform are both True, then the returned
        covariances are transformed back to compensate for the initial
        standardization, and the result is a list of ndarrays instead of a
        list of named tuples.

    Returns
    -------
    list of _CovStartingResult and _CovIterResult and CovOGKResult
        Each entry has at least `cov` and `method` attributes. See
        :class:`_CovStartingResult` for the common shape.
    """
    x = np.asarray(data)
    nobs, k_vars = x.shape
    if standardize:
        # there should be a helper function/class
        center = np.median(data, axis=0)
        xs = x - center
        std = mad0(data)
        _check_standardizing_scale(std)
        xs /= std
    else:
        center = np.median(data, axis=0)
        xs = x - center
        std = 1

    cov_all = []
    d = mahalanobis(xs, cov=None, cov_inv=np.eye(k_vars))
    # Clamp the first cutoff to a valid percentile; np.percentile rejects
    # values above 100. A clamped cutoff uses the full sample; this only
    # happens when nobs < 2 * k_vars + 4.
    first_frac = (k_vars + 2) / nobs * 2
    first_percentile = min((k_vars + 2) / nobs * 100 * 2, 100)
    percentiles = [first_percentile, 25, 50, 85]
    cutoffs = np.percentile(d, percentiles)
    for p, cutoff in zip(percentiles, cutoffs, strict=True):
        # `d <= cutoff` only for a clamped percentile, i.e. strictly below
        # nobs == 2 * k_vars + 4, so the boundary keeps the base behavior.
        xsp = xs[d <= cutoff] if first_frac > 1 and p == 100 else xs[d < cutoff]
        c = np.atleast_2d(np.cov(xsp.T))
        corr_factor = coef_normalize_cov_truncated(p / 100, k_vars)
        c0 = _CovStartingResult(
            cov=c * corr_factor,
            mean=xsp.mean(0) * std + center,
            method="pearson truncated",
        )
        c01 = _cov_iter(
            xs,
            weights_quantile,
            weights_args=(quantile,),
            rescale="med",
            cov_init=c0.cov,
            maxiter=100,
        )

        c02 = _CovStartingResult(
            cov=_naive_ledoit_wolf_shrinkage(xsp, 0).cov * corr_factor,
            mean=xsp.mean(0) * std + center,
            method="ledoit_wolf",
        )
        c03 = _cov_iter(
            xs,
            weights_quantile,
            weights_args=(quantile,),
            rescale="med",
            cov_init=c02.cov,
            maxiter=100,
        )

        if not standardize or not retransform:
            cov_all.extend([c0, c01, c02, c03])
        else:
            # compensate for initial rescaling
            # TODO: this does not return list of named tuples anymore
            s = np.outer(std, std)
            cov_all.extend([r.cov * s for r in [c0, c01, c02, c03]])

    c2 = cov_ogk(xs)
    cov_all.append(c2)

    c2raw = _CovStartingResult(
        cov=c2.cov_raw,
        mean=c2.loc_raw * std + center,
        method="ogk_raw",
    )
    cov_all.append(c2raw)

    z_tanh = np.tanh(xs)
    c_th = _CovStartingResult(
        cov=np.atleast_2d(np.corrcoef(z_tanh.T)),  # not consistently scaled
        mean=center,  # TODO: do we add inverted mean z_tanh ?
        method="tanh",
    )
    cov_all.append(c_th)

    # the spatial sign of the zero vector is zero, a row of xs is zero for the
    # median of a single variable if nobs is odd
    norm = np.sqrt(np.sum(xs**2, axis=1))
    x_spatial = xs / np.where(norm > 0, norm, 1)[:, None]
    c_th = _CovStartingResult(
        cov=np.atleast_2d(np.cov(x_spatial.T)),
        mean=center,
        method="spatial",
    )
    cov_all.append(c_th)

    c_th = _CovStartingResult(
        # not consistently scaled for cov
        # cov=stats.spearmanr(xs)[0], # not correct shape if k=1 or 2
        cov=corr_rank(xs),  # always returns matrix, np.corrcoef result
        mean=center,
        method="spearman",
    )
    cov_all.append(c_th)

    c_ns = _CovStartingResult(
        cov=corr_normal_scores(xs),  # not consistently scaled for cov
        mean=center,  # TODO: do we add inverted mean z_tanh ?
        method="normal-scores",
    )
    cov_all.append(c_ns)

    # TODO: rescale back to original space using center and std
    return cov_all


# ####### Det, CovDet and helper functions, might be moved to separate module


def _orthogonalize_det(x, corr, loc_func, scale_func):
    """
    Orthogonalize

    This is a simplified version of the OGK method.
    Version from DetMCD works on zscored data
    (does not return mean and cov of original data)
    so we drop the compensation for scaling in zscoring.

    Parameters
    ----------
    x : ndarray
        Data, zscored with robust estimators, e.g., median and Qn in DetMCD.
    corr : ndarray
        Correlation matrix used to obtain the orthogonalizing eigenvectors.
    loc_func : callable
        Function to compute location over axis=0.
    scale_func : callable
        Function to compute scale over axis=0.

    Returns
    -------
    loc : ndarray
        Estimated location.
    cov : ndarray
        Estimated covariance.
    """
    evals, evecs = np.linalg.eigh(corr)
    z = x.dot(evecs)
    transf0 = evecs

    scale_z = scale_func(z)  # scale of principal components
    cov = (transf0 * scale_z**2).dot(transf0.T)
    # extra step in DetMCD, sphering data with new cov to compute center
    # I think this is equivalent to scaling z
    # loc_z = loc_func(z / scale_z) * scale_z  # center of principal components
    # loc = (transf0 * scale_z).dot(loc_z)
    transf1 = (transf0 * scale_z).dot(transf0.T)
    # transf1inv = (transf0 * scale_z**(-1)).dot(transf0.T)

    # loc = loc_func(x @ transf1inv) @ transf1
    loc = loc_func((z / scale_z).dot(transf0.T)) @ transf1

    return loc, cov


def _get_detcov_startidx(z, h, options_start=None, methods_cov="all"):
    """
    Starting sets for deterministic robust covariance estimators

    These are intended as starting sets for DetMCD, DetS and DetMM.

    Parameters
    ----------
    z : array_like
        Multivariate data with observations in rows.
    h : int
        Size of the subsets used for the starting index sets.
    options_start : dict, optional
        Options for the location and scale function used to standardize
        the data before computing the starting sets. Supported keys are
        "loc_func" and "scale_func". Default is median and mad.
    methods_cov : {"all"}, optional
        Currently unused, only the default of using all available starting
        covariance methods is implemented.

    Returns
    -------
    list of tuples
        Each tuple contains an array of indices for a starting subset and
        a string label identifying the method used to obtain it.
    """

    _ = string_like(
        methods_cov, "methods_cov", options=("all",), lower=False
    )

    if options_start is None:
        options_start = {}

    loc_func = options_start.get("loc_func", median)
    scale_func = options_start.get("scale_func", mad)
    z = (z - loc_func(z)) / scale_func(z)

    if np.squeeze(z).ndim == 1:
        # only one random variable
        z = np.squeeze(z)
        nobs = z.shape[0]
        idx_sel = np.argpartition(np.abs(z), h)[:h]
        idx_all = [(idx_sel, "abs-resid")]
        # next uses symmetric equal-tail trimming
        idx_sorted = np.argsort(z)
        h_tail = (nobs - h) // 2
        idx_all.append((idx_sorted[h_tail : h_tail + h], "trimmed-tail"))
        return idx_all

    # continue if more than 1 random variable
    cov_all = _cov_starting(z, standardize=False, quantile=0.5)

    # orthogonalization step
    idx_all = []
    for c in cov_all:
        method = c.method
        mean, cov = _orthogonalize_det(z, c.cov, loc_func, scale_func)
        d = mahalanobis(z - mean, cov)
        idx_sel = np.argpartition(d, h)[:h]
        idx_all.append((idx_sel, method))

    return idx_all


class CovMResult(NamedTuple):
    """
    Result of :meth:`CovM.fit`, also used and extended by
    :meth:`CovDetS.fit`.

    Parameters
    ----------
    mean : ndarray
        Estimated mean.
    shape : ndarray
        Estimated shape matrix, i.e., scatter matrix normalized to
        det(shape) = 1.
    scale : float
        Estimated scale.
    cov : ndarray
        Estimated covariance, ``shape * scale**2``.
    converged : bool
        Whether the iteration converged before `maxiter` was reached.
    n_iter : int
        Number of iterations used.
    mahalanobis : ndarray
        Mahalanobis distances (not squared) of the observations at the final
        mean and covariance, ``sqrt((x - mean)' cov^{-1} (x - mean))``.

        .. versionchanged:: 0.16.0

           The distances use the covariance ``shape * scale**2``. Before, they
           were computed with ``shape / scale`` and were too large by the
           factor ``scale**1.5``.
    method : str or None
        Label of the starting set that produced this fit. Only set by
        :meth:`CovDetS.fit`.
    scale_all : ndarray or None
        Scale estimates of all starting sets. Only set on the final result
        returned by :meth:`CovDetS.fit`.
    idx_best : int or None
        Index of the best starting set in `scale_all`. Only set on the
        final result returned by :meth:`CovDetS.fit`.
    tmean : ndarray or None
        Location estimate used to standardize the data before computing
        starting sets. Only set on the final result returned by
        :meth:`CovDetS.fit`.
    tscale : ndarray or None
        Scale estimate used to standardize the data before computing
        starting sets. Only set on the final result returned by
        :meth:`CovDetS.fit`.
    """

    mean: np.ndarray
    shape: np.ndarray
    scale: float
    cov: np.ndarray
    converged: bool
    n_iter: int
    mahalanobis: np.ndarray
    method: str | None = None
    scale_all: np.ndarray | None = None
    idx_best: int | None = None
    tmean: np.ndarray | None = None
    tscale: np.ndarray | None = None


class CovM:
    """
    M-estimator for multivariate Mean and Scatter

    Interface incomplete and experimental.

    Parameters
    ----------
    data : array_like
        Multivariate data set with observation in rows and variables in
        columns.
    norm_mean : norm instance, optional
        If None, then TukeyBiweight norm is used.
        (Currently no other norms are supported for calling the initial
        S-estimator)
    norm_scatter : norm instance, optional
        If norm_scatter is None, then the norm_mean will be used.
    scale_bias : float, optional
        The expected value of rho of `norm_scatter` at the multivariate normal
        distribution, used in the M-scale. If None and `fit` updates the
        scale, then it is computed.

        .. versionchanged:: 0.16.0

           It is computed if it is None and `norm_mean` is given. Before,
           `fit` raised a ``TypeError``.
    method : str, optional
        Only "S", the S-estimator, is implemented (case-insensitive). Other
        values raise a ValueError. Currently only the S-estimator has
        automatic selection of the scale function.

    Notes
    -----
    .. versionchanged:: 0.16.0

       Complex ``data`` with a nonzero imaginary part is deprecated and gives a
       ``FutureWarning``. It will raise a ``TypeError`` after statsmodels 0.18 is
       released.
    """

    def __init__(
        self, data, norm_mean=None, norm_scatter=None, scale_bias=None, method="S"
    ):
        # todo: method defines how norm_mean and norm_scatter are linked
        #       currently I try for S-estimator

        if method.lower() != "s":
            msg = f"method {method} option not recognize or implemented"
            raise ValueError(msg)

        self.data = array_like(data, "data", dtype=np.floating, allow_complex=False)
        self.k_vars = k_vars = self.data.shape[1]

        self.scale_bias = scale_bias
        if norm_mean is None:
            norm_mean = rnorms.TukeyBiweight()
            c = rtools.tuning_s_cov(norm_mean, k_vars, breakdown_point=0.5)
            norm_mean._set_tuning_param(c, inplace=True)
            self.scale_bias = rtools.scale_bias_cov_biw(c, k_vars)[0]

        self.norm_mean = norm_mean
        if norm_scatter is None:
            self.norm_scatter = self.norm_mean
        else:
            self.norm_scatter = norm_scatter

        self.weights_mean = self.norm_mean.weights
        self.weights_scatter = self.weights_mean
        # self.weights_scatter = lambda d: self.norm_mean.rho(d) / d**2
        # this is for S-estimator, M-scale
        self.rho = self.norm_scatter.rho

    def _fit_mean_shape(self, mean, shape, scale):
        """
        Estimate mean and shape in iteration step

        This does only one step.

        Parameters
        ----------
        mean : ndarray
            Starting value for mean.
        shape : ndarray
            Starting value for shape matrix.
        scale : float
            Starting value for scale.

        Returns
        -------
        shape : ndarray
            Updated estimate of the shape matrix.
        mean : ndarray
            Updated estimate of the mean.
        """
        d = mahalanobis(self.data - mean, shape, sqrt=True) / scale
        weights_mean = self.weights_mean(d)
        weights_cov = self.weights_scatter(d)

        res = cov_weighted(
            self.data,
            weights=weights_mean,
            center=None,
            weights_cov=weights_cov,
            weights_cov_denom="det",
            ddof=1,
        )
        return res

    def _fit_scale(self, maha, start_scale, maxiter=100, rtol=1e-5, atol=1e-5):
        """
        Estimate iterated M-scale

        Parameters
        ----------
        maha : ndarray
            Mahalanobis distances used to estimate the scale.
        start_scale : float
            Starting scale.
        maxiter : int, optional
            Maximum iterations to compute M-scale.
        rtol, atol : float, optional
            Relative and absolute convergence criteria for scale used with
            allclose.

        Returns
        -------
        scale : float
            Scale estimate.
        """
        scale = rscale._scale_iter(
            maha,
            scale0=start_scale,
            maxiter=maxiter,
            rtol=rtol,
            atol=atol,
            meef_scale=self.rho,
            scale_bias=self.scale_bias,
        )
        return scale

    @_returns_python_scalars
    def fit(
        self,
        start_mean=None,
        start_shape=None,
        start_scale=None,
        maxiter=100,
        update_scale=True,
    ):
        """
        Estimate mean, shape and scale parameters with MM-estimator

        Parameters
        ----------
        start_mean : array_like, optional
            Starting value for mean, center, 1-D with length k_vars.
            If None, then median is used.

            .. deprecated:: 0.16.0

               With more than one variable, a finite real scalar, used for
               every variable, or a single row of shape (1, k_vars) warns. It
               will raise a ``ValueError`` in statsmodels 0.18.
        start_shape : array_like, optional
            Starting value of shape matrix, i.e., scatter matrix normalized
            to det(scatter) = 1, 2-D with shape (k_vars, k_vars).
            If None, then scaled covariance matrix of data is used.
        start_scale : float, optional
            Starting value of scale. If None and `start_shape` is None, then
            the scale of the sample covariance matrix, the square root of
            the k-th root of its determinant, is used, so that the starting
            covariance is the sample covariance matrix. If None and
            `start_shape` is given, then the scale is chosen so that the
            median of the squared Mahalanobis distances at the starting mean
            and covariance, ``start_shape * scale**2``, is the median of the
            chi-square distribution with k_vars degrees of freedom.
        maxiter : int, optional
            Maximum number of iterations. If it is 0, then the starting
            values are returned.
        update_scale : bool, optional
            If update_scale is False, then the scale is fixed at start_scale,
            which is then required, and only mean and shape are updated in
            each iteration.

        Returns
        -------
        CovMResult
            Named tuple with `mean`, `shape`, `scale`, `cov`, `converged`,
            `n_iter`, and `mahalanobis`. See :class:`CovMResult` for
            details.

        Raises
        ------
        ValueError
            If `maxiter` is negative, or if `update_scale` is False and
            `start_scale` is None.

        Notes
        -----
        If start_scale is provided and update_scale is False, then this is
        an M-estimator with a predetermined scale as used in the second
        stage of an MM-estimator.

        .. versionchanged:: 0.16.0

           Without start values, the starting scale is the scale of the
           sample covariance matrix. Before, it was 1, so that all starting
           weights could be zero and the fit failed for data in large units,
           and a `start_scale` given without `start_shape` was replaced by
           the k-th root of the determinant of the sample covariance matrix.

        .. versionchanged:: 0.16.0

           With `start_shape` and without `start_scale`, the starting scale
           is computed from the data. Before, it was 1, so that the fit
           failed for data in large units. ``maxiter=0`` returns the starting
           values. ``update_scale=False`` without `start_scale` and a
           negative `maxiter` raise a ``ValueError``; before, they raised
           other errors.
        """
        k_vars = self.k_vars
        mean = np.asarray(start_mean)
        # statsmodels 0.15 broadcast a scalar or one row with the data, which
        # are already valid for one variable
        if (
            k_vars > 1
            and mean.shape in ((), (1, k_vars))
            and mean.dtype.kind in "biuf"
            and np.isfinite(mean).all()
        ):
            warnings.warn(
                f"start_mean with shape {mean.shape} is deprecated and will "
                "raise a ValueError in statsmodels 0.18. It is broadcast to one "
                f"value for each variable. Pass a 1-d array with {k_vars} values.",
                FutureWarning,
                stacklevel=_stacklevel_outside_statsmodels(),
            )
            start_mean = np.broadcast_to(mean, (1, k_vars))[0]
        start_mean = array_like(
            start_mean, "start_mean", optional=True, ndim=1, shape=(k_vars,)
        )
        start_shape = array_like(
            start_shape,
            "start_shape",
            optional=True,
            ndim=2,
            shape=(k_vars, k_vars),
        )
        start_scale = float_like(start_scale, "start_scale", optional=True)
        # only True worked in statsmodels 0.15, False and np.bool_ raised
        maxiter = int_like(maxiter, "maxiter", bool_deprecated=maxiter is True)
        update_scale = bool_like(update_scale, "update_scale")
        if maxiter < 0:
            raise ValueError(f"maxiter must be non-negative, got {maxiter}")
        if not update_scale and start_scale is None:
            raise ValueError(
                "start_scale is required if update_scale is False, the scale "
                "is fixed at start_scale"
            )

        if update_scale and self.scale_bias is None:
            self.scale_bias = rtools.scale_bias_cov(self.norm_scatter, k_vars)[0]

        converged = False

        if start_scale is not None:
            scale_old = start_scale
        if start_mean is not None:
            mean_old = start_mean
        else:
            mean_old = np.median(self.data, axis=0)
        if start_shape is not None:
            shape_old = start_shape
            if start_scale is None:
                # the squared Mahalanobis distances at the starting
                # cov = shape * scale**2 have the median of the chi-square
                # distribution
                d2 = mahalanobis(self.data - mean_old, shape_old)
                scale_old = np.sqrt(np.median(d2) / stats.chi2.ppf(0.5, k_vars))
        else:
            shape_old = np.atleast_2d(np.cov(self.data.T))
            scale = _det_root(shape_old)
            shape_old /= scale
            if start_scale is None:
                # the sample covariance is shape_old * scale_old**2
                scale_old = np.sqrt(scale)

        # the starting values, returned if maxiter is 0; the scale stays
        # fixed at start_scale if update_scale is False
        mean, shape, scale = mean_old, shape_old, scale_old
        n_iter = 0
        for _ in range(maxiter):
            n_iter += 1
            shape, mean = self._fit_mean_shape(mean_old, shape_old, scale_old)
            d = mahalanobis(self.data - mean, shape, sqrt=True)
            if update_scale:
                scale = self._fit_scale(d, start_scale=scale_old, maxiter=10)

            if (
                np.allclose(scale, scale_old, rtol=1e-5)
                and np.allclose(mean, mean_old, rtol=1e-5)
                and np.allclose(shape, shape_old, rtol=1e-5)
            ):
                converged = True
                break
            scale_old = scale
            mean_old = mean
            shape_old = shape

        # distance at cov = shape * scale**2
        maha = mahalanobis(self.data - mean, shape, sqrt=True) / scale

        res = CovMResult(
            mean=mean,
            shape=shape,
            scale=scale,
            cov=shape * scale**2,
            converged=converged,
            n_iter=n_iter,
            mahalanobis=maha,
        )
        return res


class CovDetMCDResult(NamedTuple):
    """
    Result of :meth:`CovDetMCD.fit`.

    Also used internally for the per-starting-set candidates and, via
    `results_raw`, for the non-reweighted result nested inside the final
    reweighted result.

    Parameters
    ----------
    mean : ndarray
        Estimated mean.
    cov : ndarray
        Estimated covariance.
    method : str
        Label of the starting set that produced this candidate, or of the
        best candidate if this is the final (possibly reweighted) result.
    det_subset : float or None
        Determinant of the covariance of the evaluation subset. Only set
        for the non-reweighted (raw) result.
    converged : bool or None
        Whether the final c-step iteration converged. Only set if the best
        candidate was refit to convergence, i.e., if ``maxiter_step <
        maxiter`` in :meth:`CovDetMCD.fit`.
    det_all : ndarray or None
        Determinants of the covariance of the evaluation subset for all
        starting sets. Only set on the non-reweighted (raw) result.
    idx_best : int or None
        Index of the starting set with the smallest covariance
        determinant. The selection is computed in log space and is
        therefore unaffected by determinant overflow, so it equals
        ``argmin(det_all)`` only while the determinants are finite and
        positive. Only set on the non-reweighted (raw) result.
    tmean : ndarray or None
        Location estimate used to standardize the data before computing
        starting sets. Only set on the non-reweighted (raw) result.
    tscale : ndarray or None
        Scale estimate used to standardize the data before computing
        starting sets. Only set on the non-reweighted (raw) result.
    results_raw : CovDetMCDResult or None
        The non-reweighted (raw) result. Only set if ``reweight=True`` in
        :meth:`CovDetMCD.fit`.
    """

    mean: np.ndarray
    cov: np.ndarray
    method: str
    det_subset: float | None = None
    converged: bool | None = None
    det_all: np.ndarray | None = None
    idx_best: int | None = None
    tmean: np.ndarray | None = None
    tscale: np.ndarray | None = None
    results_raw: "CovDetMCDResult | None" = None


class CovDetMCD:
    """
    Minimum covariance determinant estimator with deterministic starts

    Preliminary version.

    Parameters
    ----------
    data : array_like
        Multivariate data set with observation in rows and variables in
        columns.

    Notes
    -----
    If the covariance of the selected subset of ``h`` observations is
    numerically singular, for example in an exact fit where at least ``h``
    observations lie on a hyperplane, then :meth:`fit` raises a ValueError.

    .. versionchanged:: 0.16.0

       Exact-fit data raise a ValueError. Before, the fit returned a result
       with a singular covariance.

    Reproducibility: this uses deterministic starting sets and there is no
    randomness in the estimator. However, this will not be reproducible
    across statsmodels versions when the methods for starting sets or
    tuning parameters for the optimization change.

    The reweighting step keeps the observations whose squared Mahalanobis
    distance ``d`` from the raw estimate is at most
    ``median(d) * chi2.ppf(trim_frac, k_vars) / chi2.ppf(0.5, k_vars)``. The
    correction to the scale to take account of this trimming is based on the
    chisquare tail probability ``1 - trim_frac``. ``covMcd`` of the R package
    robustbase and ``MinCovDet`` of scikit-learn use the cutoff
    ``chi2.ppf(0.975, k_vars)``, without the medians, so that they can keep
    other observations than the default ``trim_frac`` does.

    .. versionchanged:: 0.16.0

       Complex ``data`` with a nonzero imaginary part is deprecated and gives a
       ``FutureWarning``. It will raise a ``TypeError`` after statsmodels 0.18 is
       released.

    References
    ----------
    .. [1] Hubert, Mia, Peter Rousseeuw, Dina Vanpaemel, and Tim Verdonck. 2015.
       “The DetS and DetMM Estimators for Multivariate Location and Scatter.”
       Computational Statistics & Data Analysis 81 (January): 64-75.
       https://doi.org/10.1016/j.csda.2014.07.013.
    .. [2] Hubert, Mia, Peter J. Rousseeuw, and Tim Verdonck. 2012. “A
       Deterministic Algorithm for Robust Location and Scatter.” Journal of
       Computational and Graphical Statistics 21 (3): 618-37.
       https://doi.org/10.1080/10618600.2012.672100.
    """

    def __init__(self, data):
        # no options yet, methods were written as functions
        self.data = array_like(data, "data", dtype=np.floating, allow_complex=False)

    def _cstep(self, x, mean, cov, h, maxiter=2, tol=1e-8):
        """
        C-step for mcd iteration

        Requires starting mean and cov.

        Parameters
        ----------
        x : ndarray
            Data.
        mean : ndarray
            Starting value for mean.
        cov : ndarray
            Starting value for covariance.
        h : int
            Number of observations in the subset used to update mean and
            covariance at each step. This corresponds to percentile
            h / nobs; using `np.argpartition` avoids the need for an
            explicit percentile.
        maxiter : int, optional
            Maximum number of c-steps.
        tol : float, optional
            Convergence tolerance for the change in covariance between
            steps.

        Returns
        -------
        mean : ndarray
            Estimated mean.
        cov : ndarray
            Estimated covariance.
        converged : bool
            Whether the iteration converged before maxiter was reached.
        """

        converged = False

        for _ in range(maxiter):
            d = mahalanobis(x - mean, cov)
            idx_sel = np.argpartition(d, h)[:h]
            x_sel = x[idx_sel]
            mean = x_sel.mean(0)
            cov_new = np.atleast_2d(np.cov(x_sel.T, ddof=1))
            if _is_singular(cov_new):
                raise ValueError(
                    "the covariance of the h-subset is singular: at least h "
                    "of the observations lie on a hyperplane (or the data are "
                    "numerically rank deficient)"
                )

            if ((cov - cov_new) ** 2).mean() < tol:
                cov = cov_new
                converged = True
                break

            cov = cov_new

        return mean, cov, converged

    def _fit_one(self, x, idx, h, maxiter=2, mean=None, cov=None):
        """
        Compute mcd for one starting set of observations

        Parameters
        ----------
        x : ndarray
            Data.
        idx : ndarray
            Indices or mask of observation in starting set, used as ``x[idx]``.
        h : int
            Number of observations in evaluation set for cov.
        maxiter : int, optional
            Maximum number of c-steps.
        mean : ndarray, optional
            Starting value for mean. If None, the mean of ``x[idx]`` is used.
        cov : ndarray, optional
            Starting value for covariance. If None, the covariance of
            ``x[idx]`` is used.

        Returns
        -------
        mean : ndarray
            Estimated mean.
        cov : ndarray
            Estimated covariance.
        det : float
            Determinant of estimated covariance matrix.
        converged : bool
            Whether the c-step iteration converged before maxiter was
            reached.

        Notes
        -----
        This does not do any preprocessing of the data and returns the
        empirical mean and covariance of evaluation set of the data ``x``.
        """
        if idx is not None:
            x_sel = x[idx]
        else:
            x_sel = x
        if mean is None:
            mean = x_sel.mean(0)
        if cov is None:
            cov = np.atleast_2d(np.cov(x_sel.T, ddof=1))

        # updated with c-step
        mean, cov, conv = self._cstep(x, mean, cov, h, maxiter=maxiter)
        # det can overflow to inf; it is kept as the public det_subset, while
        # starting-set ranking uses slogdet and does not depend on it
        with np.errstate(over="ignore"):
            det = np.linalg.det(cov)

        return mean, cov, det, conv

    @_returns_python_scalars
    def fit(
        self,
        h,
        *,
        h_start=None,
        mean_func=None,
        scale_func=None,
        maxiter=100,
        options_start=None,
        reweight=True,
        trim_frac=0.975,
        maxiter_step=100,
    ):
        """
        Compute minimum covariance determinant estimate of mean and covariance

        Parameters
        ----------
        h : int or None
            Number of observations in evaluation set for minimizing
            determinant. If None, then ``(nobs + k_vars + 1) // 2`` is used.
        h_start : int, optional
            Number of observations used in starting mean and covariance.
            Default is ``max(nobs // 2 + 1, k_vars + 1)``.
        mean_func, scale_func : callable, optional
            Mean and scale function over axis 0 for the initial
            standardization. Current defaults, if they are None, are median
            and mad, but default scale_func will likely change.
        maxiter : int, optional
            Maximum number of iterations for the c-step of the best
            candidate solution. The best candidate is iterated further only
            if `maxiter_step` is smaller than `maxiter`.
        options_start : dict, optional
            Options for the starting sets, computed from the standardized
            data. The keys "loc_func" and "scale_func" set the location and
            scale functions over axis 0 that standardize the data again and
            that are used in the orthogonalization of the starting
            estimators. Defaults are median and mad.
        reweight : bool, optional
            If reweight is true, then a reweighted estimator is returned. The
            reweighting is based on a chisquare trimming of Mahalanobis
            distances. The raw results are in the ``results_raw`` attribute.
        trim_frac : float in (0, 1), optional
            Trim fraction used if reweight is true. Used to compute quantile
            of chisquare distribution with tail probability 1 - trim_frac.
        maxiter_step : int, optional
            Number of iteration in the c-step.
            In the current implementation a small maxiter in the c-step does
            not find the optimal solution.

        Returns
        -------
        CovDetMCDResult
            Named tuple with `mean`, `cov`, `method` and extra attributes
            depending on `reweight`. See :class:`CovDetMCDResult` for
            details.

        Raises
        ------
        ValueError
            If ``h`` is not larger than the number of variables.
        ValueError
            If the covariance of the selected h-subset is numerically
            singular, for example if at least ``h`` observations lie on a
            hyperplane.
        """

        x = self.data
        nobs, k_vars = x.shape

        if h is None:
            h = (nobs + k_vars + 1) // 2  # check with literature
        if h < k_vars + 1:
            raise ValueError(
                f"h must be larger than the number of variables, got h={h} "
                f"with {k_vars} variables"
            )
        if mean_func is None:
            def mean_func(x):
                return np.median(x, axis=0)
        if scale_func is None:
            scale_func = mad
        if options_start is None:
            options_start = {}
        if h_start is None:
            nobs, k_vars = x.shape
            h_start = max(nobs // 2 + 1, k_vars + 1)

        m = mean_func(x)
        s = scale_func(x)
        _check_standardizing_scale(s)
        z = (x - m) / s
        # get initial mean, cov of standardized data, we only need ranking
        # of obs
        starts = _get_detcov_startidx(z, h_start, options_start)

        fac_trunc = coef_normalize_cov_truncated(h / nobs, k_vars)

        res = {}
        logdet_all = []
        for ii, ini in enumerate(starts):
            idx_sel, method = ini
            mean, cov, det, _ = self._fit_one(x, idx_sel, h, maxiter=maxiter_step)
            # rank by log-determinant because det overflows to inf for
            # moderately large k_vars; candidates with a zero or negative
            # determinant (sign <= 0) are ranked last
            sign, logdet = np.linalg.slogdet(cov)
            logdet_all.append(logdet if sign > 0 else np.inf)
            res[ii] = CovDetMCDResult(
                mean=mean,
                cov=cov * fac_trunc,
                method=method,
                det_subset=det,
            )

        det_all = np.array([i.det_subset for i in res.values()])
        idx_best = np.argmin(logdet_all)
        best = res[idx_best]
        # mean = best.mean
        # cov = best.cov

        # need to c-step to convergence for best,
        # is with best 2 in original DetMCD
        if maxiter_step < maxiter:
            mean, cov, det, conv = self._fit_one(
                x, None, h, maxiter=maxiter, mean=best.mean, cov=best.cov
            )
            best = best._replace(
                mean=mean, cov=cov * fac_trunc, det_subset=det, converged=conv
            )

        # include extra info in the returned CovDetMCDResult
        best = best._replace(
            det_all=det_all, idx_best=idx_best, tmean=m, tscale=s
        )

        if reweight:
            cov, mean = _reweight(x, best.mean, best.cov, trim_frac=trim_frac, ddof=1)
            fac_trunc = coef_normalize_cov_truncated(trim_frac, k_vars)
            best_w = CovDetMCDResult(
                mean=mean,
                cov=cov * fac_trunc,
                method=best.method,
                results_raw=best,
            )

            return best_w
        else:
            return best


def _tuning_s_biweight(k_vars, breakdown_point):
    """
    Validate breakdown point and compute biweight tuning parameter for S

    Parameters
    ----------
    k_vars : int
        Number of variables in the multivariate data.
    breakdown_point : float
        Breakdown point of the S-estimator. Needs to be in (0, 0.5].

    Returns
    -------
    float
        Tuning parameter of the Tukey biweight norm for which the expected
        rho at the multivariate normal distribution is ``breakdown_point``
        times the maximum of rho.

    Raises
    ------
    ValueError
        If ``breakdown_point`` is not in (0, 0.5] or if the tuning parameter
        cannot be found for the combination of ``breakdown_point`` and
        ``k_vars``.
    """
    bp = float_like(breakdown_point, "breakdown_point")
    if not 0 < bp <= 0.5:
        raise ValueError(f"breakdown_point must be in (0, 0.5], got {bp}.")
    # The tuning parameter increases when the breakdown point decreases and
    # it is approximately sqrt(3 * k_vars / breakdown_point) for a small
    # breakdown point. The default upper limit of tuning_s_cov is too small
    # for a small breakdown point in higher dimension.
    upper = max(30.0, 2 * np.sqrt(3 * k_vars / bp))
    try:
        return rtools.tuning_s_cov(
            rnorms.TukeyBiweight(), k_vars, breakdown_point=bp, limits=(0.5, upper)
        )
    except ValueError as exc:
        raise ValueError(
            "Cannot find the tuning parameter of the S-estimator for "
            f"breakdown_point={bp} and k_vars={k_vars}. Use a larger "
            "breakdown_point or fewer variables."
        ) from exc


def _default_breakdown_point(breakdown_point):
    # statsmodels 0.15 ignored the argument, so that None gave the default
    if breakdown_point is None:
        warnings.warn(
            "breakdown_point=None is deprecated and will raise a TypeError in "
            "statsmodels 0.18. The default, 0.5, is used. Omit breakdown_point "
            "or pass 0.5.",
            FutureWarning,
            stacklevel=_stacklevel_outside_statsmodels(),
        )
        return 0.5
    return breakdown_point


class CovDetS:
    """
    S-estimator for mean and covariance with deterministic starts

    .. versionchanged:: 0.16.0

       The ``breakdown_point`` argument is now used to compute the tuning
       parameter of the S-estimator. Before, the tuning parameter for a
       breakdown point of 0.5 was always used.

    Parameters
    ----------
    data : array_like
        Multivariate data set with observation in rows and variables in
        columns.
    norm : norm instance, optional
        If None, then TukeyBiweight norm is used.
        (Currently no other norms are supported for calling the initial
        S-estimator)
    breakdown_point : float, optional
        Breakdown point for first stage S-estimator. Must be in the interval
        (0, 0.5]. The tuning parameter of the norm is chosen such that the
        expected rho under the multivariate normal model equals
        ``breakdown_point`` times the maximum of rho.

        .. deprecated:: 0.16.0

           None warns and gives the default, 0.5. It will raise a
           ``TypeError`` in statsmodels 0.18.

    Raises
    ------
    ValueError
        If ``breakdown_point`` is not in (0, 0.5], or if the tuning parameter
        cannot be computed for the combination of ``breakdown_point`` and the
        number of variables.

    Notes
    -----
    Reproducibility: this uses deterministic starting sets and there is no
    randomness in the estimator.
    However, the estimates may not be reproducible across statsmodels versions
    when the methods for starting sets or default tuning parameters for the
    optimization change. With different starting sets, the estimate can
    converge to a different local optimum.

    .. versionchanged:: 0.16.0

       Complex ``data`` with a nonzero imaginary part is deprecated and gives a
       ``FutureWarning``. It will raise a ``TypeError`` after statsmodels 0.18 is
       released.

    References
    ----------
    .. [1] Hubert, Mia, Peter Rousseeuw, Dina Vanpaemel, and Tim Verdonck. 2015.
       “The DetS and DetMM Estimators for Multivariate Location and Scatter.”
       Computational Statistics & Data Analysis 81 (January): 64-75.
       https://doi.org/10.1016/j.csda.2014.07.013.
    .. [2] Hubert, Mia, Peter J. Rousseeuw, and Tim Verdonck. 2012. “A
       Deterministic Algorithm for Robust Location and Scatter.” Journal of
       Computational and Graphical Statistics 21 (3): 618-37.
       https://doi.org/10.1080/10618600.2012.672100.
    """

    def __init__(self, data, norm=None, breakdown_point=0.5):
        # no options yet, methods were written as functions
        self.data = array_like(data, "data", dtype=np.floating, allow_complex=False)
        self.nobs, k_vars = self.data.shape
        self.k_vars = k_vars

        breakdown_point = _default_breakdown_point(breakdown_point)
        # self.scale_bias = scale_bias
        if norm is None:
            norm = rnorms.TukeyBiweight()
            c = _tuning_s_biweight(k_vars, breakdown_point)
            norm._set_tuning_param(c, inplace=True)
            self.scale_bias = rtools.scale_bias_cov_biw(c, k_vars)[0]
        else:
            raise NotImplementedError("only Biweight norm is supported")

        self.norm = norm

        self.mod = CovM(
            data,
            norm_mean=norm,
            norm_scatter=norm,
            scale_bias=self.scale_bias,
            method="S",
        )

    def _get_start_params(self, idx):
        """
        Starting parameters from a subsample given by index

        Parameters
        ----------
        idx : ndarray
            Index used to select observations from the data. The index is used
            for numpy arrays, so it can be either a boolean mask or integers.

        Returns
        -------
        mean : ndarray
            Mean of subsample.
        shape : ndarray
            The shape matrix of the subsample which is the covariance
            normalized so that determinant of shape is one.
        scale : float
            Scale of subsample, computed so that cov = shape * scale**2.
        """
        x_sel = self.data[idx]

        mean = x_sel.mean(0)
        cov = np.atleast_2d(np.cov(x_sel.T))

        scale2 = _det_root(cov)
        shape = cov / scale2
        scale = np.sqrt(scale2)
        return mean, shape, scale

    def _fit_one(self, mean=None, shape=None, scale=None, maxiter=100):
        """
        Compute local M-estimator for one starting set of observations

        Parameters
        ----------
        mean : ndarray, optional
            Starting value for mean.
        shape : ndarray, optional
            Starting value for shape matrix.
        scale : float, optional
            Starting value for scale.
        maxiter : int, optional
            Maximum number of iterations.

        Returns
        -------
        CovMResult
            Named tuple with `mean`, `shape`, `scale`, `cov`, `converged`,
            `n_iter`, and `mahalanobis`. See :class:`CovMResult` for
            details.

        Notes
        -----
        This uses CovM to solve for the local optimum for given starting
        values.
        """

        res = self.mod.fit(
            start_mean=mean,
            start_shape=shape,
            start_scale=scale,
            maxiter=maxiter,
            update_scale=True,
        )

        return res

    @_returns_python_scalars
    def fit(
        self,
        *,
        h_start=None,
        mean_func=None,
        scale_func=None,
        maxiter=100,
        options_start=None,
        maxiter_step=5,
    ):
        """
        Compute S-estimator of mean and covariance

        Parameters
        ----------
        h_start : int, optional
            Number of observations used in starting mean and covariance.
            Default is ``max(nobs // 2 + 1, k_vars + 1)``.
        mean_func, scale_func : callable, optional
            Mean and scale function over axis 0 for the initial
            standardization. Current defaults, if they are None, are median
            and mad, but default scale_func will likely change.
        maxiter : int, optional
            Maximum number of iterations for the best candidate solution. The
            best candidate is iterated further only if `maxiter_step` is
            smaller than `maxiter`.
        options_start : dict, optional
            Options for the starting sets, computed from the standardized
            data. The keys "loc_func" and "scale_func" set the location and
            scale functions over axis 0 that standardize the data again and
            that are used in the orthogonalization of the starting
            estimators. Defaults are median and mad.
        maxiter_step : int, optional
            Number of iterations used for each starting candidate before
            selecting the best one for further iteration.

        Returns
        -------
        CovMResult
            Named tuple with `mean`, `shape`, `scale`, `cov` and extra
            attributes `scale_all`, `idx_best`, `tmean`, `tscale` from the
            starting-set search. See :class:`CovMResult` for details.
        """

        x = self.data
        nobs, k_vars = x.shape

        if mean_func is None:

            def mean_func(x):
                return np.median(x, axis=0)
        if scale_func is None:
            scale_func = mad
        if options_start is None:
            options_start = {}
        if h_start is None:
            nobs, k_vars = x.shape
            h_start = max(nobs // 2 + 1, k_vars + 1)

        m = mean_func(x)
        s = scale_func(x)
        _check_standardizing_scale(s)
        z = (x - m) / s
        # get initial mean, cov of standardized data, we only need ranking
        # of obs
        starts = _get_detcov_startidx(z, h_start, options_start)

        res = {}
        for ii, ini in enumerate(starts):
            idx_sel, method = ini
            mean0, shape0, scale0 = self._get_start_params(idx_sel)
            res_i = self._fit_one(
                mean=mean0,
                shape=shape0,
                scale=scale0,
                maxiter=maxiter_step,
            )

            res[ii] = res_i._replace(method=method)

        scale_all = np.array([i.scale for i in res.values()])
        idx_best = np.argmin(scale_all)
        best = res[idx_best]
        # mean = best.mean
        # cov = best.cov

        # need to c-step to convergence for best,
        # is with best 2 in original DetMCD
        if maxiter_step < maxiter:
            best = self._fit_one(
                mean=best.mean,
                shape=best.shape,
                scale=best.scale,
                maxiter=maxiter,
            )._replace(method=best.method)

        # include extra info in the returned CovMResult
        best = best._replace(
            scale_all=scale_all, idx_best=idx_best, tmean=m, tscale=s
        )

        return best


class CovDetMM:
    """
    MM estimator using DetS as first stage estimator

    Note: The tuning parameter for second stage M estimator is currently only
    available for a small number of variables and only three values of
    efficiency. For other cases, the user has to provide the norm instance
    with desired tuning parameter.

    .. versionchanged:: 0.16.0

       The ``breakdown_point`` argument is now used to compute the tuning
       parameter of the first stage S-estimator. Before, the tuning parameter
       for a breakdown point of 0.5 was always used.

    Parameters
    ----------
    data : array_like
        Multivariate data set with observation in rows and variables in
        columns.
    norm : norm instance, optional
        If None, then TukeyBiweight norm is used.
        (Currently no other norms are supported for calling the initial
        S-estimator)
        If ``norm`` is an instance of TukeyBiweight, then it will be used in
        the second stage M-estimation. The ``efficiency`` argument is ignored
        and the tuning parameter of the user provided instance is not changed.
    breakdown_point : float, optional
        Breakdown point for first stage S-estimator. Must be in the interval
        (0, 0.5]. The tuning parameter of the norm of the first stage is
        chosen such that the expected rho under the multivariate normal model
        equals ``breakdown_point`` times the maximum of rho.

        .. deprecated:: 0.16.0

           None warns and gives the default, 0.5. It will raise a
           ``TypeError`` in statsmodels 0.18.
    efficiency : float, optional
        Asymptotic efficiency of second stage M estimator.

    Raises
    ------
    ValueError
        If ``breakdown_point`` is not in (0, 0.5], or if the tuning parameter
        of the first stage cannot be computed for the combination of
        ``breakdown_point`` and the number of variables.

    Notes
    -----
    Current limitation is that only TukeyBiweight is supported.

    The tuning parameter for second stage M estimator uses a table of values
    for number of variables up to 15 and efficiency in
    [0.75, 0.8, 0.85, 0.9, 0.95, 0.975, 0.99]. The tuning parameter for other
    cases needs to be computed by numerical integration and rootfinding.
    Alternatively, the user can provide a norm instance with desired tuning
    parameter.

    .. versionchanged:: 0.16.0

       Complex ``data`` with a nonzero imaginary part is deprecated and gives a
       ``FutureWarning``. It will raise a ``TypeError`` after statsmodels 0.18 is
       released.

    References
    ----------
    .. [1] Hubert, Mia, Peter Rousseeuw, Dina Vanpaemel, and Tim Verdonck. 2015.
       “The DetS and DetMM Estimators for Multivariate Location and Scatter.”
       Computational Statistics & Data Analysis 81 (January): 64-75.
       https://doi.org/10.1016/j.csda.2014.07.013.
    .. [2] Hubert, Mia, Peter J. Rousseeuw, and Tim Verdonck. 2012. “A
       Deterministic Algorithm for Robust Location and Scatter.” Journal of
       Computational and Graphical Statistics 21 (3): 618-37.
       https://doi.org/10.1080/10618600.2012.672100.
    .. [3] Lopuhaä, Hendrik P. 1989. “On the Relation between S-Estimators and
       M-Estimators of Multivariate Location and Covariance.” The Annals of
       Statistics 17 (4): 1662-83.
    .. [4] Salibián-Barrera, Matías, Stefan Van Aelst, and Gert Willems. 2006.
       “Principal Components Analysis Based on Multivariate MM Estimators with
       Fast and Robust Bootstrap.” Journal of the American Statistical
       Association 101 (475): 1198-1211.
    .. [5] Tatsuoka, Kay S., and David E. Tyler. 2000. “On the Uniqueness of
       S-Functionals and M-Functionals under Nonelliptical Distributions.” The
       Annals of Statistics 28 (4): 1219-43.
    """

    def __init__(self, data, norm=None, breakdown_point=0.5, efficiency=0.95):
        self.data = array_like(data, "data", dtype=np.floating, allow_complex=False)
        self.nobs, k_vars = self.data.shape
        self.k_vars = k_vars
        breakdown_point = _default_breakdown_point(breakdown_point)
        self.breakdown_point = breakdown_point
        # fail early, the first stage is only created in fit
        _tuning_s_biweight(k_vars, breakdown_point)

        # self.scale_bias = scale_bias
        if norm is None:
            norm = rnorms.TukeyBiweight()
            c = rtools.tukeybiweight_mvmean_eff(k_vars, efficiency)
            norm._set_tuning_param(c, inplace=True)
            # scale_bias is not used for second stage MM norm
            # self.scale_bias = rtools.scale_bias_cov_biw(c, k_vars)[0]
        elif not isinstance(norm, rnorms.TukeyBiweight):
            raise NotImplementedError("only Biweight norm is supported")
        # We allow tukeybiweight norm instance with user provided c

        self.norm = norm
        # model for second stage M-estimator
        self.mod = CovM(
            data, norm_mean=norm, norm_scatter=norm, scale_bias=None, method="S"
        )

    def fit(self, maxiter=100, options_s=None):
        """
        Estimate model parameters

        Parameters
        ----------
        maxiter : int, optional
            Maximum number of iterations in the second stage M-estimation.
        options_s : dict, optional
            Keyword arguments of :meth:`CovDetS.fit` for the first stage
            S-estimation, for example ``h_start`` or ``maxiter``.

            .. versionadded:: 0.16.0

        Returns
        -------
        CovMResult
            Named tuple with `mean`, `shape`, `scale`, `cov`, `converged`,
            `n_iter`, and `mahalanobis`. See :class:`CovMResult` for
            details.

        Notes
        -----
        This uses CovDetS for the first stage estimation and CovM with fixed
        scale in the second stage MM-estimation.
        """
        options_s = dict_like(options_s, "options_s", optional=True)
        # first stage estimate
        mod_s = CovDetS(self.data, norm=None, breakdown_point=self.breakdown_point)
        res_s = mod_s.fit(**(options_s or {}))

        res = self.mod.fit(
            start_mean=res_s.mean,
            start_shape=res_s.shape,
            start_scale=res_s.scale,
            maxiter=maxiter,
            update_scale=False,
        )

        return res


# The results of private functions. They are public names in statsmodels
# 0.15, but nothing outside this module returns them. They are deprecated
# and kept until statsmodels 0.18 is released.
_DEPRECATED = {
    "CovIterResult": _CovIterResult,
    "CovStartingResult": _CovStartingResult,
    "NaiveLedoitWolfResult": _NaiveLedoitWolfResult,
}


def __getattr__(name):
    if name in _DEPRECATED:
        warnings.warn(
            f"statsmodels.robust.covariance.{name} is deprecated and will be "
            "removed after statsmodels 0.18 is released. Only private "
            "functions of statsmodels return it. It has no replacement.",
            FutureWarning,
            stacklevel=_stacklevel_outside_statsmodels(),
        )
        return _DEPRECATED[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
