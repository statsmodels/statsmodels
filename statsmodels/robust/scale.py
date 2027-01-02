"""
Support and standalone functions for Robust Linear Models

References
----------
PJ Huber.  'Robust Statistics' John Wiley and Sons, Inc., New York, 1981.

R Venables, B Ripley. 'Modern Applied Statistics in S'
    Springer, New York, 2002.

C Croux, PJ Rousseeuw, 'Time-efficient algorithms for two highly robust
estimators of scale' Computational statistics. Physica, Heidelberg, 1992.
"""

from typing import NamedTuple
import warnings

import numpy as np
from scipy import stats
from scipy.stats import norm as Gaussian

from statsmodels.tools import tools
from statsmodels.tools._decorators import _returns_python_scalars
from statsmodels.tools._validation import (
    array_like,
    float_like,
    int_like,
    is_int_like,
    string_like,
)
from statsmodels.tools.sm_exceptions import _stacklevel_outside_statsmodels

from . import norms
from ._qn import _qn

GAUSSIAN_3_4 = Gaussian.ppf(3 / 4.0)
GAUSSIAN_IQR = GAUSSIAN_3_4 - Gaussian.ppf(1 / 4)
ONE_OVER_SQRT2_GAUSSIAN_5_8 = 1 / (np.sqrt(2) * Gaussian.ppf(5 / 8))


def _nan_reduction(a, axis):
    # The result for an empty array: nan with the shape that reducing ``a``
    # over ``axis`` gives. ``np.sum`` finds the shape and checks ``axis``.
    shape = np.sum(a, axis=axis).shape
    return np.full(shape, np.nan) if shape else np.nan


@_returns_python_scalars
def mad(a, c=GAUSSIAN_3_4, axis=0, center=np.median):
    # c \approx .6745
    """
    The Median Absolute Deviation along given axis of an array

    Parameters
    ----------
    a : array_like
        Input array.
    c : float, optional
        The normalization constant.  Defined as scipy.stats.norm.ppf(3/4.),
        which is approximately 0.6745.
    axis : int, optional
        The default is 0. Can also be None.
    center : callable or float, optional
        If a callable is provided, such as the default `np.median` then it
        is expected to be called center(a). The axis argument will be applied
        via np.apply_over_axes. Otherwise, provide a float.

    Returns
    -------
    float or ndarray
        `mad` = median(abs(`a` - center))/`c`

    Notes
    -----
    With the default `c`, the result estimates the standard deviation of
    normally distributed data, not the variance.

    .. versionchanged:: 0.16.0
       An empty `a` with more than one dimension returns nan for each
       element of the reduced shape. It used to return an uninitialized
       array, whose values were arbitrary.
    """
    a = array_like(a, "a", mindim=None)
    c = float_like(c, "c")
    if not c > 0:
        raise ValueError(f"c must be positive, got {c}")
    if not a.size:
        center_val = 0.0
    elif callable(center):
        if axis is not None:
            center_val = np.apply_over_axes(center, a, axis)
        else:
            center_val = center(a.ravel())
    else:
        center_val = float_like(center, "center")
    err = (np.abs(a - center_val)) / c
    if not err.size:
        return _nan_reduction(err, axis)
    return np.median(err, axis=axis)


@_returns_python_scalars
def iqr(a, c=GAUSSIAN_IQR, axis=0):
    """
    The normalized interquartile range along given axis of an array

    Parameters
    ----------
    a : array_like
        Input array.
    c : float, optional
        The normalization constant, used to get consistent estimates of the
        standard deviation at the normal distribution.  Defined as
        scipy.stats.norm.ppf(3/4.) - scipy.stats.norm.ppf(1/4.), which is
        approximately 1.349.
    axis : int, tuple of int or None, optional
        The default is 0. Can also be None, which uses the flattened array, or
        a tuple of ints, which uses all of these axes.

        .. deprecated:: 0.16.0

           A bool axis warns and is used as 0 or 1. It will raise a
           ``TypeError`` in statsmodels 0.18.

    Returns
    -------
    float or ndarray
        The normalized interquartile range.

    Raises
    ------
    TypeError
        If ``axis`` is not an int, a tuple of ints or None.

    Notes
    -----
    With the default `c`, the result estimates the standard deviation of
    normally distributed data, not the variance.

    .. versionchanged:: 0.16.0
       Singleton dimensions that are not reduced are preserved. An empty
       `a` with more than one dimension returns nan for each element of
       the reduced shape, not a single nan.

    .. versionchanged:: 0.16.0
       An ``axis`` that is not an int, a sequence of ints or None raises a
       ``TypeError`` that names ``axis``.
    """
    a = array_like(a, "a", mindim=None)
    c = float_like(c, "c")
    if axis is not None:
        if is_int_like(axis, strict=True):
            axis = int_like(axis, "axis", strict=True, bool_deprecated=True)
        else:
            axis = tuple(
                int_like(ax, "axis", strict=True, bool_deprecated=True)
                for ax in np.atleast_1d(axis)
            )

    if a.ndim == 0:
        raise ValueError("a should have at least one dimension")
    elif a.size == 0:
        return _nan_reduction(a, axis)
    else:
        if not c > 0:
            raise ValueError(f"c must be positive, got {c}")
        quantiles = np.quantile(a, [0.25, 0.75], axis=axis)
        return np.squeeze(np.diff(quantiles, axis=0) / c, axis=0)


def _qn_finite(a, c):
    # _qn needs finite values. The order of the differences is not defined for
    # NaN and the counts of the algorithm are wrong for infinite values, the
    # result was a finite value for NaN in most cases, and a wrong value or a
    # RuntimeError for infinite values.
    if not np.isfinite(a).all():
        return np.nan
    return _qn(a, c)


def qn_scale(a, c=ONE_OVER_SQRT2_GAUSSIAN_5_8, axis=0):
    """
    Computes the Qn robust estimator of scale

    The Qn scale estimator is a more efficient alternative to the MAD.
    The Qn scale estimator of an array a of length n is defined as
    c * {abs(a[i] - a[j]): i<j}_(k), for k equal to [n/2] + 1 choose 2. Thus,
    the Qn estimator is the k-th order statistic of the absolute differences
    of the array. The optional constant is used to normalize the estimate
    as explained below. The implementation follows the algorithm described
    in Croux and Rousseeuw (1992).

    Parameters
    ----------
    a : array_like
        Input array.
    c : float, optional
        The normalization constant. The default value is used to get consistent
        estimates of the standard deviation at the normal distribution.
    axis : int, optional
        The default is 0.

    Returns
    -------
    float or ndarray
        The Qn robust estimator of scale.

    Notes
    -----
    The estimator is not defined if the data contains a value that is not
    finite, and the result is NaN for the data along the axis with such a
    value.

    .. versionchanged:: 0.16.0
       An empty `a` with more than one dimension returns nan for each
       element of the reduced shape, not a single nan.
    """
    a = array_like(a, "a", mindim=None, dtype=np.float64, contiguous=True, order="C")
    c = float_like(c, "c")
    if a.ndim == 0:
        raise ValueError("a should have at least one dimension")
    elif a.size == 0:
        return _nan_reduction(a, axis)
    else:
        out = np.apply_along_axis(_qn_finite, axis=axis, arr=a, c=c)
        if out.ndim == 0:
            return float(out)
        return out


def _qn_naive(a, c=ONE_OVER_SQRT2_GAUSSIAN_5_8):
    """
    A naive implementation of the Qn robust estimator of scale, used solely
    to test the faster, more involved one

    Parameters
    ----------
    a : array_like
        Input array.
    c : float, optional
        The normalization constant, used to get consistent estimates of the
        standard deviation at the normal distribution.  Defined as
        1/(np.sqrt(2) * scipy.stats.norm.ppf(5/8)), which is 2.219144.

    Returns
    -------
    float
        The Qn robust estimator of scale.
    """
    a = np.squeeze(a)
    n = a.shape[0]
    if a.size == 0:
        return np.nan
    else:
        h = int(n // 2 + 1)
        k = int(h * (h - 1) / 2)
        idx = np.triu_indices(n, k=1)
        diffs = np.abs(a[idx[0]] - a[idx[1]])
        output = np.partition(diffs, kth=k - 1)[k - 1]
        output = c * output
        return output


def _unsqueeze_or_broadcast(data, axis, shape):
    # tools.unsqueeze, but a single value is used for every slice along axis
    data = np.asarray(data)
    if data.size == 1:
        newshape = list(shape)
        newshape[axis] = 1
        return np.broadcast_to(data.reshape(()), newshape)
    return tools.unsqueeze(data, axis, shape)


class Huber:
    """
    Huber's proposal 2 for estimating location and scale jointly

    Parameters
    ----------
    c : float, optional
        Threshold used in threshold for chi=psi**2.  Default value is 1.5.
    tol : float, optional
        Tolerance for convergence.  Default value is 1e-08.
    maxiter : int, optional
        Maximum number of iterations.  Default value is 1000. The joint
        iteration converges linearly and can need a few hundred iterations
        when a large share of the observations is clipped.

        .. versionchanged:: 0.16.0

           The default was 30.
    norm : statsmodels.robust.norms.RobustNorm, optional
        A robust norm used in M estimator of location. If None,
        the location estimator defaults to a one-step
        fixed point version of the M-estimator using Huber's T.

    Methods
    -------
    call
        Return joint estimates of Huber's scale and location.

    Examples
    --------
    >>> import numpy as np
    >>> import statsmodels.api as sm
    >>> chem_data = np.array([2.20, 2.20, 2.4, 2.4, 2.5, 2.7, 2.8, 2.9, 3.03,
    ...        3.03, 3.10, 3.37, 3.4, 3.4, 3.4, 3.5, 3.6, 3.7, 3.7, 3.7, 3.7,
    ...        3.77, 5.28, 28.95])
    >>> sm.robust.scale.huber(chem_data)
    (3.20549808, 0.6736526)
    """

    def __init__(self, c=1.5, tol=1.0e-08, maxiter=1000, norm=None):
        self.c = c
        self.maxiter = maxiter
        self.tol = tol
        self.norm = norm
        tmp = 2 * Gaussian.cdf(c) - 1
        self.gamma = tmp + c**2 * (1 - tmp) - 2 * c * Gaussian.pdf(c)

    @_returns_python_scalars
    def __call__(self, a, mu=None, initscale=None, axis=0):
        """
        Compute Huber's proposal 2 estimate of scale

        Uses an optional initial value of scale and an optional estimate
        of mu. If mu is supplied, it is not reestimated.

        Parameters
        ----------
        a : array_like
            1d array
        mu : float, array_like or None, optional
            If the location mu is supplied then it is not reestimated.
            Default is None, which means that it is estimated. A scalar is
            used for every slice along `axis`.

            .. versionchanged:: 0.16.0

               A scalar is accepted for data of any dimension. It raised a
               ValueError before.
        initscale : float, array_like or None, optional
            A first guess on scale.  If initscale is None then the standardized
            median absolute deviation of a is used. A scalar is used for every
            slice along `axis`.

            .. versionchanged:: 0.16.0

               A scalar is accepted for data of any dimension. It raised a
               ValueError before.
        axis : int, optional
            Axis along which to estimate location and scale. Default is 0.

        Returns
        -------
        mu : float or ndarray
            The estimated location, a float for 1d data.
        scale : float or ndarray
            The estimated scale, a float for 1d data.

            .. versionchanged:: 0.16.0

               `mu` and `scale` are floats for 1d data. They were
               0-dimensional arrays.

        Notes
        -----
        `Huber` minimizes the function

        sum(psi((a[i]-mu)/scale)**2)

        as a function of (mu, scale), where

        psi(x) = np.clip(x, -self.c, self.c)
        """
        a = array_like(a, "a", dtype=np.floating, mindim=None)
        if mu is None:
            n = a.shape[axis] - 1
            mu = np.median(a, axis=axis)
            est_mu = True
        else:
            n = a.shape[axis]
            mu = array_like(mu, "mu", mindim=None)
            est_mu = False

        if initscale is None:
            scale = mad(a, axis=axis)
        else:
            scale = array_like(initscale, "initscale", mindim=None)
        scale = _unsqueeze_or_broadcast(scale, axis, a.shape)
        mu = _unsqueeze_or_broadcast(mu, axis, a.shape)
        return self._estimate_both(a, scale, mu, axis, est_mu, n)

    def _estimate_both(self, a, scale, mu, axis, est_mu, n):
        """
        Estimate scale and location simultaneously

        Parameters
        ----------
        a : ndarray
            1d array.
        scale : ndarray
            Initial estimate of scale, broadcastable to the shape of `a`.
        mu : ndarray
            Initial estimate of location, broadcastable to the shape of `a`.
        axis : int
            Axis along which to estimate location and scale.
        est_mu : bool
            Whether to reestimate mu at each iteration. If False, mu is
            held fixed at its initial value.
        n : int
            Effective number of observations used in the scale update.

        Returns
        -------
        mu : ndarray
            The estimated location.
        scale : ndarray
            The estimated scale.

        Notes
        -----
        Uses the following pseudo loop::

            while not_converged:
                mu, scale = estimate_location(a, scale, mu), \
estimate_scale(a, scale, mu)

        where estimate_location is an M-estimator and estimate_scale
        implements the check used in Section 5.5 of Venables & Ripley.
        """
        for _ in range(self.maxiter):
            # Estimate the mean along a given axis
            if est_mu:
                if self.norm is None:
                    # This is a one-step fixed-point estimator
                    # if self.norm == norms.HuberT
                    # It should be faster than using norms.HuberT
                    nmu = (
                        np.clip(a, mu - self.c * scale, mu + self.c * scale).sum(axis)
                        / a.shape[axis]
                    )
                else:
                    nmu = norms.estimate_location(
                        a, scale, self.norm, axis, mu, self.maxiter, self.tol
                    )
            else:
                # Effectively, do nothing
                nmu = mu.squeeze()
            nmu = tools.unsqueeze(nmu, axis, a.shape)

            subset = np.less_equal(np.abs((a - mu) / scale), self.c)

            scale_num = np.sum(
                subset * (a - nmu) ** 2 + (1 - subset) * (scale * self.c) ** 2, axis
            )
            scale_denom = n * self.gamma
            nscale = np.sqrt(scale_num / scale_denom)
            nscale = tools.unsqueeze(nscale, axis, a.shape)

            test1 = np.all(np.less_equal(np.abs(scale - nscale), nscale * self.tol))
            test2 = np.all(np.less_equal(np.abs(mu - nmu), nscale * self.tol))
            if not (test1 and test2):
                mu = nmu
                scale = nscale
            else:
                return nmu.squeeze(), nscale.squeeze()
        raise ValueError(
            "joint estimation of location and scale failed "
            f"to converge in {self.maxiter:d} iterations"
        )


huber = Huber()


class HuberScale:
    r"""
    Huber's scaling for fitting robust linear models

    Huber's scale is intended to be used as the scale estimate in the
    IRLS algorithm and is slightly different than the `Huber` class.

    Parameters
    ----------
    d : float, optional
        d is the tuning constant for Huber's scale.  Default is 2.5
    tol : float, optional
        The convergence tolerance.  Default is 1e-08.
    maxiter : int, optional
        The maximum number of iterations.  The default is 30.

    Methods
    -------
    call
        Returns Huber's scale computed as below

    Notes
    -----
    Huber's scale is the iterative solution to

    scale_(i+1)**2 = 1/(n*h)*sum(chi(r/scale_i))*scale_i**2

    where the Huber function is

    chi(x) = (x**2)/2       for \|x\| < d
    chi(x) = (d**2)/2       for \|x\| >= d

    and the Huber constant h = (n-p)/n*(d**2 + (1-d**2)*
    scipy.stats.norm.cdf(d) - .5 - d/sqrt(2*pi)*exp(-0.5*d**2))

    The iteration starts at the normalized median absolute deviation of the
    residuals, :func:`mad`.

    .. versionchanged:: 0.16.0

       `d` is stored as a float. With a uint8 `d` the scale was wrong.
    """

    def __init__(self, d=2.5, tol=1e-08, maxiter=30):
        # small integer types wrap around in the Huber constant
        self.d = float_like(d, "d")
        self.tol = tol
        self.maxiter = maxiter

    def __repr__(self):
        return f"{self.__class__.__name__}(d={self.d})"

    @_returns_python_scalars
    def __call__(self, df_resid, nobs, resid):
        """
        Compute Huber's scale for the given residuals

        Parameters
        ----------
        df_resid : float
            The number of residual degrees of freedom in the model.
        nobs : float
            The number of observations.
        resid : array_like
            The residuals from which the scale is estimated, 1-D.

        Returns
        -------
        float
            The estimated Huber's scale.
        """
        h = (
            df_resid
            / nobs
            * (
                self.d**2
                + (1 - self.d**2) * Gaussian.cdf(self.d)
                - 0.5
                - self.d / (np.sqrt(2 * np.pi)) * np.exp(-0.5 * self.d**2)
            )
        )
        s = mad(resid)

        def subset(x):
            return np.less(np.abs(resid / x), self.d)

        def chi(s):
            return subset(s) * (resid / s) ** 2 / 2 + (1 - subset(s)) * (self.d**2 / 2)

        scalehist = [np.inf, s]
        niter = 1
        while (
            np.abs(scalehist[niter - 1] - scalehist[niter]) > self.tol
            and niter < self.maxiter
        ):
            nscale = np.sqrt(
                1 / (nobs * h) * np.sum(chi(scalehist[-1])) * scalehist[-1] ** 2
            )
            scalehist.append(nscale)
            niter += 1
            # TODO: raise on convergence failure?
        return scalehist[-1]


# A HuberScale instance with the default constants. Nothing in statsmodels
# has used it since 2013; it is deprecated and kept until statsmodels 0.18
# is released.
_hubers_scale = HuberScale()

_DEPRECATED = {
    "hubers_scale": _hubers_scale,
}


def __getattr__(name):
    if name in _DEPRECATED:
        warnings.warn(
            f"statsmodels.robust.scale.{name} is not used by statsmodels and "
            "is deprecated. It will be removed after statsmodels 0.18 is "
            "released. Use HuberScale() instead.",
            FutureWarning,
            stacklevel=_stacklevel_outside_statsmodels(),
        )
        return _DEPRECATED[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


class MScale:
    """
    M-scale estimation

    Parameters
    ----------
    chi_func : callable
        The rho or chi function for the moment condition for estimating scale.
    scale_bias : float
        Factor in moment condition to obtain fisher consistency of the scale
        estimate at the normal distribution.

    Notes
    -----
    Experimental interface, arguments and options will still change.
    """

    def __init__(self, chi_func, scale_bias):
        self.chi_func = chi_func
        self.scale_bias = scale_bias

    def __repr__(self):
        return repr(self.chi_func)

    def __call__(self, data, **kwds):
        return self.fit(data, **kwds)

    @_returns_python_scalars
    def fit(self, data, start_scale="mad", maxiter=100, rtol=1e-6, atol=1e-8):
        """
        Estimate M-scale using iteration

        Parameters
        ----------
        data : array_like
            Data, currently assumed to be 1-dimensional.
        start_scale : {"mad"} or float, optional
            Starting value of scale or method to compute the starting value.
            Default is "mad", the median absolute deviation around zero; no
            other string options are available.
        maxiter : int, optional
            Maximum number of iterations.
        rtol : float, optional
            Relative convergence tolerance.
        atol : float, optional
            Absolute convergence tolerance.

        Returns
        -------
        float
            Scale estimate. The estimated variance is scale squared.

        Notes
        -----
        TODO: switch to Holder instance with more information.
        """

        scale = _scale_iter(
            data,
            scale0=start_scale,
            maxiter=maxiter,
            rtol=rtol,
            atol=atol,
            meef_scale=self.chi_func,
            scale_bias=self.scale_bias,
        )

        return scale


class ScaleTrimmedResult(NamedTuple):
    """
    Result of :func:`scale_trimmed`.

    Parameters
    ----------
    scale : float or ndarray
        Estimated scale based on the symmetrically trimmed sample.
    center : float or ndarray
        Center used to compute the scale, either estimated from the data
        or the user-provided value. An estimated center of data with more
        than one dimension keeps `axis` as a dimension of length 1.
    center_type : str
        How `center` was obtained, one of ``"median"``, ``"mean"``,
        ``"tmean"`` or ``"user"``.
    trim_idx : int
        Number of observations trimmed from each tail.
    nobs : int
        Number of observations along `axis`.
    distr : scipy.stats distribution or "raw"
        Reference distribution used to normalize the scale, or ``"raw"``
        if the scale was not normalized.
    scale_correction : float
        Correction factor applied to normalize the scale to the reference
        distribution, ``1 / c_inv``.
    """

    scale: np.ndarray
    center: np.ndarray
    center_type: str
    trim_idx: int
    nobs: int
    distr: object
    scale_correction: float


@_returns_python_scalars
def scale_trimmed(data, alpha, center="median", axis=0, distr=None, distargs=None):
    """
    Scale estimate based on symmetrically trimmed sample

    The scale estimate is robust to a fraction alpha of outliers on each
    tail.
    The scale is normalized to correspond to a reference distribution, which
    is the normal distribution by default.

    Parameters
    ----------
    data : array_like
        dataset, by default (axis=0) observations are assumed to be in rows
        and variables in columns.
    alpha : float
        Trimming fraction in each tail, in the interval [0, 0.5). The
        floor(nobs * alpha) smallest observations are trimmed, and the same
        number of the largest observations are trimmed. The scale estimate is
        based on a fraction (1 - 2 * alpha) of observations.
    center : {"median", "med", "mean", "tmean"} or array_like, optional
        `center` defines how the trimmed sample is centered. 'median' (or
        the alias 'med') and 'mean' are calculated on the full sample.
        `tmean` is the trimmed mean, calculated with the trimmed sample.
        If `center` is array_like then it needs to be scalar or correspond
        to the shape of the data reduced by axis. Default is 'median'.
    axis : int or None, optional
        Axis along which scale is estimated. The default is 0. If None,
        the scale of the flattened data is estimated.
    distr : {"raw"} or scipy.stats distribution, optional
        The reference distribution to normalize the scale. The default is
        the normal distribution `scipy.stats.norm`.
        Note: This cannot be a frozen instance, since it does not have an
        `expect` method.
        If distr is 'raw', then the scale is not normalized.
    distargs : tuple, optional
        Arguments for the distribution.

    Returns
    -------
    ScaleTrimmedResult
        See :class:`ScaleTrimmedResult` for a description of the
        attributes.

    Notes
    -----
    .. versionchanged:: 0.16.0
       If ``nobs * alpha < 1``, no observation is trimmed and the scale is
       that of the full sample. The trimmed sample used to be empty and the
       scale 0.

       Complex ``data`` with a nonzero imaginary part is deprecated and gives a
       ``FutureWarning``. It will raise a ``TypeError`` after statsmodels 0.18 is
       released.

    Examples
    --------
    for normal distribution

    >>> import numpy as np
    >>> from scipy import stats
    >>> from statsmodels.robust.scale import scale_trimmed
    >>> rng = np.random.default_rng(12345)
    >>> x = 2 * rng.standard_normal(100)
    >>> scale_trimmed(x, 0.1).scale
    2.0117

    for t distribution

    >>> alpha = 0.1
    >>> xt = stats.t.rvs(3, size=1000, scale=2, random_state=rng)
    >>> print(scale_trimmed(xt, alpha, distr=stats.t, distargs=(3,)).scale)
    1.9894

    compare to standard deviation of sample

    >>> xt.std()
    np.float64(3.4174)

    """

    if distr is None:
        distr = stats.norm
    if distargs is None:
        distargs = ()

    # make copy for inplace sort
    x = array_like(data, "data", dtype=np.floating, allow_complex=False).copy()
    if axis is None:
        x = x.ravel()
        axis = 0

    # TODO: latest numpy has partial sort
    x.sort(axis)
    nobs = x.shape[axis]

    if distr == "raw":
        c_inv = 1
    else:
        bound = distr.ppf(1 - alpha, *distargs)
        c_inv = distr.expect(lambda x: x * x, lb=-bound, ub=bound, args=distargs)

    cut_idx = np.floor(nobs * alpha).astype(int)
    sl = [slice(None, None, None)] * x.ndim
    # the stop is nobs - cut_idx, not -cut_idx, which is 0 if nothing is cut
    sl[axis] = slice(cut_idx, nobs - cut_idx)
    # x_trimmed = x[cut_idx:nobs - cut_idx]
    # cut in axis
    x_trimmed = x[tuple(sl)]

    center_type = center
    if isinstance(center, str):
        center = string_like(
            center,
            "center",
            options=("med", "median", "mean", "tmean"),
            lower=False,
        )
    if center in ["med", "median"]:
        center = np.median(x, axis=axis)
    elif center == "mean":
        center = np.mean(x, axis=axis)
    elif center == "tmean":
        center = np.mean(x_trimmed, axis=axis)
    else:
        # assume number
        center_type = "user"

    center_ndim = np.ndim(center)
    if (center_ndim > 0) and (center_ndim < x.ndim):
        center = np.expand_dims(center, axis)

    s_raw = ((x_trimmed - center) ** 2).sum(axis)
    scale = np.sqrt(s_raw / nobs / c_inv)

    res = ScaleTrimmedResult(
        scale=scale,
        center=center,
        center_type=center_type,
        trim_idx=cut_idx,
        nobs=nobs,
        distr=distr,
        scale_correction=1.0 / c_inv,
    )
    return res


def _weight_mean(x, c):
    """
    Tukey-biweight, bisquare weights used in tau scale

    Parameters
    ----------
    x : array_like
        Data
    c : float
        Parameter for bisquare weights

    Returns
    -------
    ndarray
        Weights.
    """
    x = np.asarray(x)
    w = (1 - (x / c) ** 2) ** 2 * (np.abs(x) <= c)
    return w


def _winsor(x, c):
    """
    Winsorized squared data used in tau scale

    Parameters
    ----------
    x : ndarray
        Data
    c : float
        threshold

    Returns
    -------
    ndarray
        Winsorized squared data, ``np.minimum(x**2, c**2)``.
    """
    return np.minimum(x**2, c**2)


@_returns_python_scalars
def scale_tau(
    data,
    cm=4.5,
    cs=3,
    weight_mean=_weight_mean,
    weight_scale=_winsor,
    normalize=True,
    ddof=0,
):
    """
    Tau estimator of univariate scale

    Experimental, API will change

    Parameters
    ----------
    data : array_like
        1-D or 2-D data. If data is 2-D, then the location and scale
        estimates are calculated for each column.
    cm : float, optional
        constant used in call to weight_mean
    cs : float, optional
        constant used in call to weight_scale
    weight_mean : callable, optional
        function to calculate weights for weighted mean
    weight_scale : callable, optional
        function to calculate scale, "rho" function
    normalize : bool, optional
        rescale the scale estimate so it is consistent when the data is
        normally distributed. The computation assumes winsorized (truncated)
        variance.
    ddof : int, optional
        Degrees of freedom used in the denominator of the variance
        computation. Default is 0.

    Returns
    -------
    mean : float or ndarray
        robust mean
    std : float or ndarray
        robust estimate of scale (standard deviation)

    Notes
    -----
    Uses definition of Maronna and Zamar 2002, with weighted mean and
    trimmed variance.
    The normalization has been added to match R robustbase.
    R robustbase uses by default ddof=0, with option to set it to 2.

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

    x = array_like(data, "data", dtype=np.floating, mindim=None, allow_complex=False)
    nobs = x.shape[0]

    med_x = np.median(x, 0)
    xdm = x - med_x
    mad_x = np.median(np.abs(xdm), 0)
    wm = weight_mean(xdm / mad_x, cm)
    mean = (wm * x).sum(0) / wm.sum(0)
    var = mad_x**2 * weight_scale((x - mean) / mad_x, cs).sum(0) / (nobs - ddof)

    cf = 1
    if normalize:
        c = cs * stats.norm.ppf(0.75)
        cf = 2 * ((1 - c**2) * stats.norm.cdf(c) - c * stats.norm.pdf(c) + c**2) - 1
    # return Holder(loc=mean, scale=np.sqrt(var / cf))
    return mean, np.sqrt(var / cf)


def _scale_iter(
    data,
    scale0="mad",
    maxiter=100,
    rtol=1e-6,
    atol=1e-8,
    meef_scale=None,
    scale_bias=None,
    ddof=0,
):
    """
    Iterative scale estimate based on a "rho" function

    Parameters
    ----------
    data : array_like
        Data, currently assumed to be 1-dimensional.
    scale0 : {"mad", float}, optional
        Starting value of scale or method to compute the starting value.
        Default is using 'mad', no other string options are available.
    maxiter : int, optional
        Maximum number of iterations.
    rtol : float, optional
        Relative convergence tolerance.
    atol : float, optional
        Absolute convergence tolerance.
    meef_scale : callable, optional
        Function that computes the moment condition (rho or weight
        function) used for estimating scale.
    scale_bias : float, optional
        Factor in moment condition to obtain fisher consistency of the
        scale estimate at the normal distribution.
    ddof : int, optional
        Degrees of freedom used in the denominator of the variance
        computation. Default is 0.

    Returns
    -------
    float
        The estimated scale.
    """
    x = np.asarray(data)
    nobs = x.shape[0]
    if scale0 == "mad":
        scale0 = mad(x, center=0)

    for _ in range(maxiter):
        scale = scale0 * np.sqrt(
            np.sum(meef_scale(x / scale0)) / scale_bias / (nobs - ddof)
        )
        if np.allclose(scale, scale0, atol=atol, rtol=rtol):
            break
        scale0 = scale

    return scale
