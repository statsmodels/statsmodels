"""
Kernels of the univariate kernel density estimator

The classes in this module are the kernels of
:class:`statsmodels.nonparametric.kde.KDEUnivariate`. ``KDEUnivariate.fit``
selects one with its ``kernel`` argument and stores the instance, with the
bandwidth and the weights of the fit, as ``KDEUnivariate.kernel``. Besides
the kernel function, a kernel provides the density estimate at given points,
the approximate pointwise variance and confidence interval of the estimate,
and the constants that the bandwidth selectors use.

==========  ==============  ===============
``kernel``  Class           Support
==========  ==============  ===============
``"biw"``   `Biweight`      [-1, 1]
``"cos"``   `Cosine`        [-1, 1]
``"cos2"``  `Cosine2`       [-1/2, 1/2]
``"epa"``   `Epanechnikov`  [-1, 1]
``"gau"``   `Gaussian`      the real line
``"tri"``   `Triangular`    [-1, 1]
``"tric"``  `Tricube`       [-1, 1]
``"triw"``  `Triweight`     [-1, 1]
``"uni"``   `Uniform`       [-1, 1]
==========  ==============  ===============

`CustomKernel`, the base class of these kernels, builds a kernel from a
kernel function. The kernels were in statsmodels.sandbox.nonparametric.kernels
before statsmodels 0.16.0.
"""

from statsmodels.compat.python import lzip

# pylint: disable-msg=C0103
# pylint: disable-msg=W0142
# pylint: disable-msg=E1101
# pylint: disable-msg=E0611
import warnings

import numpy as np
from numpy import divide, exp, inf, multiply, square, subtract
import scipy.integrate
from scipy.special import factorial

__all__ = [
    "Biweight",
    "Cosine",
    "Cosine2",
    "CustomKernel",
    "Epanechnikov",
    "Gaussian",
    "Triangular",
    "Tricube",
    "Triweight",
    "Uniform",
]


def _warn_deprecated(name):
    """Warn that name is not used by statsmodels, at the caller's caller"""
    warnings.warn(
        f"{__name__}.{name} is not used by statsmodels and is deprecated. It "
        "will be removed after statsmodels 0.18 is released.",
        FutureWarning,
        stacklevel=3,
    )


class _NdKernel:
    """Generic N-dimensional kernel

    Private. Served, with a deprecation warning, as
    statsmodels.sandbox.nonparametric.kernels.NdKernel, which is not used by
    statsmodels and will be removed after statsmodels 0.18 is released. It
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
            kernels = Gaussian()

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
        if isinstance(self._kernels, CustomKernel):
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


class CustomKernel:
    """
    Generic univariate kernel of the univariate kernel density estimator

    The kernels ``Uniform``, ``Triangular``, ``Epanechnikov``, ``Biweight``,
    ``Triweight``, ``Gaussian``, ``Cosine``, ``Cosine2`` and ``Tricube`` are
    subclasses. ``KDEUnivariate.fit`` selects one of them with its ``kernel``
    argument and stores the instance, with the bandwidth of the fit, as
    ``KDEUnivariate.kernel``.

    Parameters
    ----------
    shape : callable
        The kernel function of the scaled distance ``u = (x - x_i) / h``. It
        takes an ndarray and returns an ndarray of the same shape. Its values
        should not be negative.
    h : float, optional
        The bandwidth. The default is 1.
    domain : list of float, optional
        The support of the kernel, ``[lower, upper]``, in units of the scaled
        distance. The kernel is zero outside of it. If None, the default,
        the support is the real line.
    norm : float, optional
        The normalizing constant, the reciprocal of the integral of `shape`
        over the support. If None, the default, it is computed by numerical
        integration when it is first needed. Use 1.0 if `shape` integrates
        to one.

    Attributes
    ----------
    domain : list of float or None
        The support of the kernel, as given.
    weights : ndarray or None
        The weights of the observations in `density`, which must sum to one,
        or None for equal weights. ``KDEUnivariate.fit`` sets them to its
        normalized weights.

    Notes
    -----
    `L2Norm`, `kernel_var`, `normal_reference_constant` and `weight` use the
    kernel scaled by `norm_const`. `__call__` and `density` use `shape` as
    given, so `shape` must integrate to one for `density` to be a density
    estimate. All kernels of ``KDEUnivariate`` are normalized.
    """

    # MC: Not sure how this will look in the end - or even still exist.
    # Main purpose of this is to allow custom kernels and to allow speed up
    # from finite support.

    def __init__(self, shape, h=1.0, domain=None, norm=None):
        self._normconst = norm  # a value or None, if None, then calculate
        self.domain = domain
        self.weights = None
        if callable(shape):
            self._shape = shape
        else:
            raise TypeError("shape must be a callable object/function")
        self._h = h
        self._L2Norm = None
        self._kernel_var = None
        self._normal_reference_constant = None
        self._order = None

    def geth(self):
        """Getter for kernel bandwidth, h"""
        return self._h

    def seth(self, value):
        """Setter for kernel bandwidth, h"""
        self._h = value

    h = property(geth, seth, doc="Kernel Bandwidth")

    def in_domain(self, xs, ys, x):
        """
        Returns the filtered (xs, ys) based on the Kernel domain centred on x

        .. deprecated:: 0.16.0

           statsmodels.nonparametric.kde_kernels.CustomKernel.in_domain is
           not used by statsmodels and is deprecated. It will be removed after
           statsmodels 0.18 is released. It is known to return tuples, not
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

    def density(self, xs, x):
        """
        Kernel density estimate at x from the observations xs

        Parameters
        ----------
        xs : array_like
            The observations, a 1-d array.
        x : float or array_like
            The point or 1-d array of points at which the density is
            estimated.

        Returns
        -------
        ndarray
            The density estimate at each point of `x`, a 1-d array, also for
            a scalar `x`. The observations are weighted with `weights` if it
            is not None.

        Notes
        -----
        The estimate is computed separately for each point of `x`. For a
        kernel with a finite domain, the estimate is zero - not nan - at any
        point that has no observation inside the kernel's support, since the
        kernel contributes zero there.
        """
        xs = np.asarray(xs, dtype=float)
        n = len(xs)  # before domain filter?
        x = np.atleast_1d(np.asarray(x, dtype=float))
        u = (xs[:, None] - x[None, :]) / self.h
        if self.domain is None:
            kernel_vals = self(u)
        else:
            # Only evaluate the shape function for scaled distances inside
            # the domain, where it is defined; contributions outside the
            # support are zero. Filtering data points once for all
            # evaluation points (as in_domain does) is only valid for a
            # single scalar x.
            kernel_vals = np.zeros_like(u)
            in_support = (u >= self.domain[0]) & (u <= self.domain[1])
            if np.any(in_support):
                kernel_vals[in_support] = self(u[in_support])
        if self.weights is not None:
            weights = np.asarray(self.weights, dtype=float)
            return 1.0 / self.h * np.sum(kernel_vals * weights[:, None], axis=0)
        return 1.0 / (self.h * n) * np.sum(kernel_vals, axis=0)

    def density_var(self, density, nobs):
        """
        Approximate pointwise variance of the kernel density estimate

        Parameters
        ----------
        density : array_like
            The density estimate at the points of interest, for example
            ``KDEUnivariate.density``.
        nobs : float
            The number of observations used in the estimate.

        Returns
        -------
        ndarray or float
            The estimated variance of the density estimate at each point, with
            the shape of `density`.

        Notes
        -----
        The variance is ``density * R(K) / (nobs * h)``, with the roughness
        ``R(K) = L2Norm`` of the kernel and the bandwidth ``h``. This is the
        leading term of the variance of the density estimate for a small
        bandwidth, with the estimate in place of the true density. For a
        weighted estimate, use the effective number of observations,
        ``1 / sum(w ** 2)`` for the normalized weights w, as `nobs`.
        """
        return np.asarray(density) * self.L2Norm / self.h / nobs

    def density_confint(self, density, nobs, alpha=0.05):
        """
        Approximate pointwise confidence interval of the kernel density

        The confidence interval is centered at the estimated density and
        ignores the bias of the density estimate.

        Parameters
        ----------
        density : array_like
            The density estimate at the points of interest, for example
            ``KDEUnivariate.density``.
        nobs : float
            The number of observations used in the estimate.
        alpha : float, optional
            The significance level. The default, 0.05, gives a 95% confidence
            interval.

        Returns
        -------
        ndarray
            The confidence interval at each point, an array with two columns,
            the lower and the upper bound.

        See Also
        --------
        density_var
            The variance used for the interval.

        Notes
        -----
        This uses the asymptotic normal approximation to the distribution of
        the density estimate, with the variance of `density_var`. The lower
        bound can be negative for density values close to zero.
        """
        from scipy import stats

        crit = stats.norm.isf(alpha / 2.0)
        density = np.asarray(density)
        half_width = crit * np.sqrt(self.density_var(density, nobs))
        conf_int = np.column_stack((density - half_width, density + half_width))
        return conf_int

    def smooth(self, xs, ys, x):
        """Returns the kernel smoothing estimate for point x based on x-values
        xs and y-values ys.
        Not expected to be called by the user.

        .. deprecated:: 0.16.0

           statsmodels.nonparametric.kde_kernels.CustomKernel.smooth is
           not used by statsmodels and is deprecated. It will be removed after
           statsmodels 0.18 is released. It is known to raise a TypeError for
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

           statsmodels.nonparametric.kde_kernels.CustomKernel.smoothvar is
           not used by statsmodels and is deprecated. It will be removed after
           statsmodels 0.18 is released. It is known to raise a TypeError for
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

           statsmodels.nonparametric.kde_kernels.CustomKernel.smoothconf is
           not used by statsmodels and is deprecated. It will be removed after
           statsmodels 0.18 is released. It is known to give a 1 - alpha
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

    @property
    def L2Norm(self):
        """
        The roughness of the kernel, the integral of its square

        It is the square of the L2 norm of the normalized kernel. It is
        computed by numerical integration over the domain, unless the kernel
        class sets it.
        """
        if self._L2Norm is None:

            def L2Func(x):
                return (self.norm_const * self._shape(x)) ** 2

            if self.domain is None:
                self._L2Norm = scipy.integrate.quad(L2Func, -inf, inf)[0]
            else:
                self._L2Norm = scipy.integrate.quad(
                    L2Func, self.domain[0], self.domain[1]
                )[0]
        return self._L2Norm

    @property
    def norm_const(self):
        """
        The normalizing constant of the kernel

        It is the reciprocal of the integral of the shape function over the
        domain, computed by numerical integration unless it was given as
        ``norm``.
        """
        if self._normconst is None:
            if self.domain is None:
                quadres = scipy.integrate.quad(self._shape, -inf, inf)
            else:
                quadres = scipy.integrate.quad(
                    self._shape, self.domain[0], self.domain[1]
                )
            self._normconst = 1.0 / (quadres[0])
        return self._normconst

    @property
    def kernel_var(self):
        """
        The second moment of the normalized kernel

        It is computed by numerical integration over the domain, unless the
        kernel class sets it.
        """
        if self._kernel_var is None:

            def func(x):
                return x**2 * self.norm_const * self._shape(x)

            if self.domain is None:
                self._kernel_var = scipy.integrate.quad(func, -inf, inf)[0]
            else:
                self._kernel_var = scipy.integrate.quad(
                    func, self.domain[0], self.domain[1]
                )[0]
        return self._kernel_var

    def moments(self, n):
        """
        Moment of the normalized kernel

        Parameters
        ----------
        n : int
            The order of the moment, 1 or 2.

        Returns
        -------
        float
            The moment. The first moment is 0, the kernel is assumed to be
            symmetric. The second moment is `kernel_var`.

        Raises
        ------
        NotImplementedError
            If `n` is larger than 2.
        """
        if n > 2:
            msg = "Only first and second moment currently implemented"
            raise NotImplementedError(msg)

        if n == 1:
            return 0

        if n == 2:
            return self.kernel_var

    @property
    def normal_reference_constant(self):
        """
        Constant of the normal reference (rule of thumb) bandwidth

        The normal reference bandwidth is ``C * A * nobs ** (-1 / 5)`` for a
        second order kernel, where A is the smaller of the standard deviation
        and the normalized interquartile range of the data, and

        ``C = 2 * (pi ** (1 / 2) * (nu!) ** 3 * R(k)
        / (2 * nu * (2 * nu)! * kappa_nu(k) ** 2)) ** (1 / (2 * nu + 1))``,

        where nu = 2 is the order of the kernel, kappa_nu its nu-th moment and
        R its roughness, `L2Norm`.

        Raises
        ------
        NotImplementedError
            If the kernel is not of second order. A ``CustomKernel``
            constructed directly has no order.
        """
        nu = self._order

        if not nu == 2:
            msg = "Only implemented for second order kernels"
            raise NotImplementedError(msg)

        if self._normal_reference_constant is None:
            C = np.pi ** (0.5) * factorial(nu) ** 3 * self.L2Norm
            C /= 2 * nu * factorial(2 * nu) * self.moments(nu) ** 2
            C = 2 * C ** (1.0 / (2 * nu + 1))
            self._normal_reference_constant = C

        return self._normal_reference_constant

    def weight(self, x):
        """
        Value of the normalized kernel

        Parameters
        ----------
        x : ndarray
            The scaled distances. Points outside of the domain are not set to
            zero.

        Returns
        -------
        ndarray
            ``norm_const`` times the shape function at `x`.
        """
        return self.norm_const * self._shape(x)

    def __call__(self, x):
        """
        Value of the shape function of the kernel

        Parameters
        ----------
        x : ndarray
            The scaled distances. Points outside of the domain are not set to
            zero.

        Returns
        -------
        ndarray
            The shape function at `x`, the same as `weight` for a normalized
            kernel.
        """
        return self._shape(x)


class Uniform(CustomKernel):
    """
    Uniform kernel

    K(u) = 1 / 2 between -1.0 and 1.0

    Parameters
    ----------
    h : float, optional
        The bandwidth. The default is 1.
    """

    def __init__(self, h=1.0):
        CustomKernel.__init__(
            self,
            shape=lambda x: 0.5 * np.ones(x.shape),
            h=h,
            domain=[-1.0, 1.0],
            norm=1.0,
        )
        self._L2Norm = 0.5
        self._kernel_var = 1.0 / 3
        self._order = 2


class Triangular(CustomKernel):
    """
    Triangular kernel

    K(u) = 1 - abs(u) between -1.0 and 1.0

    Parameters
    ----------
    h : float, optional
        The bandwidth. The default is 1.
    """

    def __init__(self, h=1.0):
        CustomKernel.__init__(
            self, shape=lambda x: 1 - abs(x), h=h, domain=[-1.0, 1.0], norm=1.0
        )
        self._L2Norm = 2.0 / 3.0
        self._kernel_var = 1.0 / 6
        self._order = 2


class Epanechnikov(CustomKernel):
    """
    Epanechnikov kernel

    K(u) = 3 / 4 * (1 - u**2) between -1.0 and 1.0

    Parameters
    ----------
    h : float, optional
        The bandwidth. The default is 1.
    """

    def __init__(self, h=1.0):
        CustomKernel.__init__(
            self, shape=lambda x: 0.75 * (1 - x * x), h=h, domain=[-1.0, 1.0], norm=1.0
        )
        self._L2Norm = 0.6
        self._kernel_var = 0.2
        self._order = 2


class Biweight(CustomKernel):
    """
    Biweight (quartic) kernel

    K(u) = 15 / 16 * (1 - u**2)**2 between -1.0 and 1.0

    Parameters
    ----------
    h : float, optional
        The bandwidth. The default is 1.
    """

    def __init__(self, h=1.0):
        CustomKernel.__init__(
            self,
            shape=lambda x: 0.9375 * (1 - x * x) ** 2,
            h=h,
            domain=[-1.0, 1.0],
            norm=1.0,
        )
        self._L2Norm = 5.0 / 7.0
        self._kernel_var = 1.0 / 7
        self._order = 2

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

           statsmodels.nonparametric.kde_kernels.Biweight.smoothconf_ is
           not used by statsmodels and is deprecated. It will be removed after
           statsmodels 0.18 is released. It is known to give bounds that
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


class Triweight(CustomKernel):
    """
    Triweight kernel

    K(u) = 35 / 32 * (1 - u**2)**3 between -1.0 and 1.0

    Parameters
    ----------
    h : float, optional
        The bandwidth. The default is 1.
    """

    def __init__(self, h=1.0):
        CustomKernel.__init__(
            self,
            shape=lambda x: 1.09375 * (1 - x * x) ** 3,
            h=h,
            domain=[-1.0, 1.0],
            norm=1.0,
        )
        self._L2Norm = 350.0 / 429.0
        self._kernel_var = 1.0 / 9
        self._order = 2


class Gaussian(CustomKernel):
    """
    Gaussian (Normal) Kernel

    K(u) = 1 / (sqrt(2*pi)) exp(-0.5 u**2)

    Parameters
    ----------
    h : float, optional
        The bandwidth. The default is 1.
    """

    def __init__(self, h=1.0):
        CustomKernel.__init__(
            self,
            shape=lambda x: 0.3989422804014327 * np.exp(-(x**2) / 2.0),
            h=h,
            domain=None,
            norm=1.0,
        )
        self._L2Norm = 1.0 / (2.0 * np.sqrt(np.pi))
        self._kernel_var = 1.0
        self._order = 2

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


class Cosine(CustomKernel):
    """
    Cosine Kernel

    K(u) = pi/4 cos(0.5 * pi * u) between -1.0 and 1.0

    Parameters
    ----------
    h : float, optional
        The bandwidth. The default is 1.
    """

    def __init__(self, h=1.0):
        CustomKernel.__init__(
            self,
            shape=lambda x: 0.78539816339744828 * np.cos(np.pi / 2.0 * x),
            h=h,
            domain=[-1.0, 1.0],
            norm=1.0,
        )
        self._L2Norm = np.pi**2 / 16.0
        self._kernel_var = 0.1894305308612978  # = 1 - 8 / np.pi**2
        self._order = 2


class Cosine2(CustomKernel):
    """
    Cosine2 Kernel

    K(u) = 1 + cos(2 * pi * u) between -0.5 and 0.5

    This is the cosine kernel of Stata.

    Parameters
    ----------
    h : float, optional
        The bandwidth. The default is 1.
    """

    def __init__(self, h=1.0):
        CustomKernel.__init__(
            self,
            shape=lambda x: 1 + np.cos(2.0 * np.pi * x),
            h=h,
            domain=[-0.5, 0.5],
            norm=1.0,
        )
        self._L2Norm = 1.5
        self._kernel_var = 0.03267274151216444  # = 1/12. - 0.5 / np.pi**2
        self._order = 2


class Tricube(CustomKernel):
    """
    Tricube Kernel

    K(u) = 0.864197530864 * (1 - abs(x)**3)**3 between -1.0 and 1.0

    Parameters
    ----------
    h : float, optional
        The bandwidth. The default is 1.
    """

    def __init__(self, h=1.0):
        CustomKernel.__init__(
            self,
            shape=lambda x: 0.864197530864 * (1 - abs(x) ** 3) ** 3,
            h=h,
            domain=[-1.0, 1.0],
            norm=1.0,
        )
        self._L2Norm = 175.0 / 247.0
        self._kernel_var = 35.0 / 243.0
        self._order = 2
