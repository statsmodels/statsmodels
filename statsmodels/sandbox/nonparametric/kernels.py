"""
Deprecated location of the kernels of the univariate kernel density estimator

.. deprecated:: 0.16.0

   The kernel classes Biweight, Cosine, Cosine2, CustomKernel, Epanechnikov,
   Gaussian, Triangular, Tricube, Triweight and Uniform have moved to
   statsmodels.nonparametric.kde_kernels. Importing them from this module is
   deprecated and stops working in statsmodels 0.18.0. NdKernel is not used by
   statsmodels and is deprecated. Every name warns when it is accessed here.

   The kernel classes of this module are subclasses of the classes in
   statsmodels.nonparametric.kde_kernels, not the same classes. They add the
   deprecated smoothing methods in_domain, smooth, smoothvar, smoothconf and
   Biweight.smoothconf_, which are not used by statsmodels, warn when they are
   called and are removed with this module. The classes in
   statsmodels.nonparametric.kde_kernels do not have these methods.
"""

from statsmodels.compat.python import lzip

import warnings

import numpy as np
from numpy import divide, exp, multiply, square, subtract

from statsmodels.nonparametric import kde_kernels
from statsmodels.tools.sm_exceptions import _stacklevel_outside_statsmodels


def _warn_deprecated(name):
    """Warn that name is not used by statsmodels, at the caller's caller"""
    warnings.warn(
        f"{__name__}.{name} is not used by statsmodels and is deprecated. It "
        "will be removed in statsmodels 0.18.0. It has no replacement.",
        FutureWarning,
        stacklevel=_stacklevel_outside_statsmodels(),
    )


class _NdKernel:
    """Generic N-dimensional kernel

    Private. Served, with a deprecation warning, as
    statsmodels.sandbox.nonparametric.kernels.NdKernel, which is not used by
    statsmodels and will be removed in statsmodels 0.18.0. It
    is known to divide the weighted density by the number of observations
    twice.

    Can be constructed from either
    a) a list of n kernels which will be treated as
    independent marginals on a gaussian copula (specified by H)
    or b) a single univariate kernel which will be applied radially to the
    mahalanobis distance defined by H.

    In the case of the Gaussian these are both equivalent, and the second construction
    is preferred.

    Parameters
    ----------
    n : int
        The number of series for kernel estimates
    kernels : list
        kernels
    H : ndarray, optional
        Kernel bandwidth matrix. If None, defaults to the (n, n) identity
        matrix.
    """

    def __init__(self, n, kernels=None, H=None):
        if kernels is None:
            kernels = _Gaussian()

        self._kernels = kernels
        self.weights = None

        if H is None:
            H = np.matrix(np.identity(n))

        self._H = H
        self._Hrootinv = np.linalg.cholesky(H.I)

    def getH(self):
        """Getter for kernel bandwidth, H"""
        return self._H

    def setH(self, value):
        """Setter for kernel bandwidth, H"""
        self._H = value

    H = property(getH, setH, doc="Kernel bandwidth matrix")

    def density(self, xs, x):

        len(xs)
        # xs = self.in_domain( xs, xs, x )[0]

        if len(xs) > 0:  # Need to do product of marginal distributions
            # w = np.sum([self(self._Hrootinv * (xx-x).T ) for xx in xs])/n
            # vectorized does not work:
            if self.weights is not None:
                w = np.mean(self((xs - x) * self._Hrootinv).T * self.weights) / sum(
                    self.weights
                )
            else:
                w = np.mean(self((xs - x) * self._Hrootinv))  # transposed
            # w = np.mean([self(xd) for xd in ((xs-x) * self._Hrootinv)] ) # transposed
            return w
        else:
            return np.nan

    def _kernweight(self, x):
        """returns the kernel weight for the independent multivariate kernel"""
        if isinstance(self._kernels, kde_kernels.CustomKernel):
            # Radial case
            # d = x.T * x
            # x is matrix, 2d, element wise sqrt looks wrong
            # d = np.sqrt( x.T * x )
            x = np.asarray(x)
            # d = np.sqrt( (x * x).sum(-1) )
            d = (x * x).sum(-1)
            return self._kernels(np.asarray(d))

    def __call__(self, x):
        """
        This simply returns the value of the kernel function at x

        Does the same as weight if the function is normalised
        """
        return self._kernweight(x)


class _SmoothingMixin:
    """The deprecated smoothing methods of the kernel classes of this module"""

    def in_domain(self, xs, ys, x):
        """
        Returns the filtered (xs, ys) based on the Kernel domain centred on x

        .. deprecated:: 0.16.0

           statsmodels.sandbox.nonparametric.kernels.CustomKernel.in_domain is
           not used by statsmodels and is deprecated. It will be removed in
           statsmodels 0.18.0. It is known to return tuples, not
           arrays, for a kernel with a bounded support.
        """
        _warn_deprecated("CustomKernel.in_domain")
        return self._in_domain(xs, ys, x)

    def _in_domain(self, xs, ys, x):
        # Disable black-list functions: filter used for speed instead of
        # list-comprehension
        # pylint: disable-msg=W0141
        def isInDomain(xy):
            """Used for filter to check if point is in the domain"""
            u = (xy[0] - x) / self.h
            return np.all((u >= self.domain[0]) & (u <= self.domain[1]))

        if self.domain is None:
            return (xs, ys)
        else:
            filtered = filter(isInDomain, lzip(xs, ys))
            filtered = list(filtered)
            if len(filtered) > 0:
                xs, ys = lzip(*filtered)
                return (xs, ys)
            else:
                return ([], [])

    def smooth(self, xs, ys, x):
        """Returns the kernel smoothing estimate for point x based on x-values
        xs and y-values ys.
        Not expected to be called by the user.

        .. deprecated:: 0.16.0

           statsmodels.sandbox.nonparametric.kernels.CustomKernel.smooth is
           not used by statsmodels and is deprecated. It will be removed in
           statsmodels 0.18.0. It is known to raise a TypeError for
           the kernels with a bounded support other than Biweight if x is a
           Python float.
        """
        _warn_deprecated("CustomKernel.smooth")
        return self._smooth(xs, ys, x)

    def _smooth(self, xs, ys, x):
        xs, ys = self._in_domain(xs, ys, x)

        if len(xs) > 0:
            w = np.sum(self((xs - x) / self.h))
            # TODO: change the below to broadcasting when shape is sorted
            v = np.sum([yy * self((xx - x) / self.h) for xx, yy in zip(xs, ys, strict=True)])
            return v / w
        else:
            return np.nan

    def smoothvar(self, xs, ys, x):
        """Returns the kernel smoothing estimate of the variance at point x.

        .. deprecated:: 0.16.0

           statsmodels.sandbox.nonparametric.kernels.CustomKernel.smoothvar is
           not used by statsmodels and is deprecated. It will be removed in
           statsmodels 0.18.0. It is known to raise a TypeError for
           the kernels with a bounded support other than Biweight if x is a
           Python float.
        """
        _warn_deprecated("CustomKernel.smoothvar")
        return self._smoothvar(xs, ys, x)

    def _smoothvar(self, xs, ys, x):
        xs, ys = self._in_domain(xs, ys, x)

        if len(xs) > 0:
            fittedvals = np.array([self._smooth(xs, ys, xx) for xx in xs])
            sqresid = square(subtract(ys, fittedvals))
            w = np.sum(self((xs - x) / self.h))
            v = np.sum([rr * self((xx - x) / self.h) for xx, rr in zip(xs, sqresid, strict=True)])
            return v / w
        else:
            return np.nan

    def smoothconf(self, xs, ys, x, alpha=0.05):
        """Returns the kernel smoothing estimate with confidence 1sigma bounds

        .. deprecated:: 0.16.0

           statsmodels.sandbox.nonparametric.kernels.CustomKernel.smoothconf is
           not used by statsmodels and is deprecated. It will be removed in
           statsmodels 0.18.0. It is known to give a 1 - alpha
           band that is too wide by the factor 1 / sqrt(h) for a bandwidth h
           other than 1, and to raise a TypeError for the kernels with a
           bounded support other than Biweight if x is a Python float.

        References
        ----------
        Pointwise Kernel Confidence Bounds,
        http://fedc.wiwi.hu-berlin.de/xplore/ebooks/html/anr/anrhtmlframe62.html
        """
        _warn_deprecated("CustomKernel.smoothconf")
        return self._smoothconf(xs, ys, x, alpha=alpha)

    def _smoothconf(self, xs, ys, x, alpha=0.05):
        xs, ys = self._in_domain(xs, ys, x)

        if len(xs) > 0:
            fittedvals = np.array([self._smooth(xs, ys, xx) for xx in xs])
            # fittedvals = self.smooth(xs, ys, x) # x or xs in Haerdle
            sqresid = square(subtract(ys, fittedvals))
            w = np.sum(self((xs - x) / self.h))
            # var = sqresid.sum() / (len(sqresid) - 0)  # nonlocal var ? JP just trying
            v = np.sum([rr * self((xx - x) / self.h) for xx, rr in zip(xs, sqresid, strict=True)])
            var = v / w
            sd = np.sqrt(var)
            K = self.L2Norm
            yhat = self._smooth(xs, ys, x)
            from scipy import stats

            crit = stats.norm.isf(alpha / 2)
            err = crit * sd * np.sqrt(K) / np.sqrt(w * self.h * self.norm_const)
            return (yhat - err, yhat, yhat + err)
        else:
            return (np.nan, np.nan, np.nan)


class _CustomKernel(_SmoothingMixin, kde_kernels.CustomKernel):
    """CustomKernel with the deprecated smoothing methods"""


class _Uniform(_CustomKernel, kde_kernels.Uniform):
    """Uniform with the deprecated smoothing methods"""


class _Triangular(_CustomKernel, kde_kernels.Triangular):
    """Triangular with the deprecated smoothing methods"""


class _Epanechnikov(_CustomKernel, kde_kernels.Epanechnikov):
    """Epanechnikov with the deprecated smoothing methods"""


class _Biweight(_CustomKernel, kde_kernels.Biweight):
    """Biweight with the deprecated smoothing methods"""

    def _smooth(self, xs, ys, x):
        """Returns the kernel smoothing estimate for point x based on x-values
        xs and y-values ys.
        Not expected to be called by the user.

        Special implementation optimized for Biweight.
        """
        xs, ys = self._in_domain(xs, ys, x)

        if len(xs) > 0:
            w = np.sum(square(subtract(1, square(divide(subtract(xs, x), self.h)))))
            v = np.sum(
                multiply(
                    ys, square(subtract(1, square(divide(subtract(xs, x), self.h))))
                )
            )
            return v / w
        else:
            return np.nan

    def _smoothvar(self, xs, ys, x):
        """
        Returns the kernel smoothing estimate of the variance at point x.
        """
        xs, ys = self._in_domain(xs, ys, x)

        if len(xs) > 0:
            fittedvals = np.array([self._smooth(xs, ys, xx) for xx in xs])
            rs = square(subtract(ys, fittedvals))
            w = np.sum(square(subtract(1.0, square(divide(subtract(xs, x), self.h)))))
            v = np.sum(
                multiply(
                    rs, square(subtract(1, square(divide(subtract(xs, x), self.h))))
                )
            )
            return v / w
        else:
            return np.nan

    def smoothconf_(self, xs, ys, x):
        """Returns the kernel smoothing estimate with confidence 1sigma bounds

        .. deprecated:: 0.16.0

           statsmodels.sandbox.nonparametric.kernels.Biweight.smoothconf_ is
           not used by statsmodels and is deprecated. It will be removed in
           statsmodels 0.18.0. It is known to give bounds that
           differ from the 1 sigma bounds by the factor sqrt(L2Norm / h).
        """
        _warn_deprecated("Biweight.smoothconf_")
        xs, ys = self._in_domain(xs, ys, x)

        if len(xs) > 0:
            fittedvals = np.array([self._smooth(xs, ys, xx) for xx in xs])
            rs = square(subtract(ys, fittedvals))
            w = np.sum(square(subtract(1.0, square(divide(subtract(xs, x), self.h)))))
            v = np.sum(
                multiply(
                    rs, square(subtract(1, square(divide(subtract(xs, x), self.h))))
                )
            )
            var = v / w
            sd = np.sqrt(var)
            K = self.L2Norm
            yhat = self._smooth(xs, ys, x)
            err = sd * K / np.sqrt(0.9375 * w * self.h)
            return (yhat - err, yhat, yhat + err)
        else:
            return (np.nan, np.nan, np.nan)


class _Triweight(_CustomKernel, kde_kernels.Triweight):
    """Triweight with the deprecated smoothing methods"""


class _Gaussian(_CustomKernel, kde_kernels.Gaussian):
    """Gaussian with the deprecated smoothing methods"""

    def _smooth(self, xs, ys, x):
        """Returns the kernel smoothing estimate for point x based on x-values
        xs and y-values ys.
        Not expected to be called by the user.

        Special implementation optimized for Gaussian.
        """
        w = np.sum(exp(multiply(square(divide(subtract(xs, x), self.h)), -0.5)))
        v = np.sum(
            multiply(ys, exp(multiply(square(divide(subtract(xs, x), self.h)), -0.5)))
        )
        return v / w


class _Cosine(_CustomKernel, kde_kernels.Cosine):
    """Cosine with the deprecated smoothing methods"""


class _Cosine2(_CustomKernel, kde_kernels.Cosine2):
    """Cosine2 with the deprecated smoothing methods"""


class _Tricube(_CustomKernel, kde_kernels.Tricube):
    """Tricube with the deprecated smoothing methods"""


_MOVED = {
    "Biweight": _Biweight,
    "Cosine": _Cosine,
    "Cosine2": _Cosine2,
    "CustomKernel": _CustomKernel,
    "Epanechnikov": _Epanechnikov,
    "Gaussian": _Gaussian,
    "Triangular": _Triangular,
    "Tricube": _Tricube,
    "Triweight": _Triweight,
    "Uniform": _Uniform,
}

_DEPRECATED = {"NdKernel": _NdKernel}


def __getattr__(name):
    if name in _MOVED:
        obj = _MOVED[name]
        msg = (
            f"statsmodels.sandbox.nonparametric.kernels.{name} has moved to "
            f"statsmodels.nonparametric.kde_kernels.{name}. The old location is "
            "deprecated and will be removed in statsmodels 0.18.0."
        )
    elif name in _DEPRECATED:
        obj = _DEPRECATED[name]
        msg = (
            f"statsmodels.sandbox.nonparametric.kernels.{name} is not used by "
            "statsmodels and is deprecated. It will be removed in "
            "statsmodels 0.18.0. It has no replacement."
        )
    else:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    warnings.warn(msg, FutureWarning, stacklevel=_stacklevel_outside_statsmodels())
    return obj
