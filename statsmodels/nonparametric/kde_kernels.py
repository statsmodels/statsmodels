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
kernel function.
"""

# pylint: disable-msg=C0103
# pylint: disable-msg=W0142
# pylint: disable-msg=E1101
# pylint: disable-msg=E0611

import warnings

import numpy as np
from numpy import inf
import scipy.integrate
from scipy.special import factorial

from statsmodels.tools._validation import array_like, float_like
from statsmodels.tools.sm_exceptions import _stacklevel_outside_statsmodels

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

        .. deprecated:: 0.16.0

           A 1-d array of several positive floats, for a kernel whose
           `domain` is the real line, gives a ``FutureWarning`` and `density`
           returns one estimate for each bandwidth. It will raise a
           ``TypeError`` in statsmodels 0.18.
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

    .. versionchanged:: 0.16.0

       The bandwidth `h` is stored as a float. With an int8 `h` the density
       could be wrong.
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
        self.h = h
        self._L2Norm = None
        self._kernel_var = None
        self._normal_reference_constant = None
        self._order = None

    def geth(self):
        """Getter for kernel bandwidth, h"""
        return self._h

    def seth(self, value):
        """Setter for kernel bandwidth, h"""
        # With several bandwidths, 0.15.0 gave the right density only for a
        # support that is the real line
        if (
            self.domain is None
            and isinstance(value, np.ndarray)
            and value.ndim == 1
            and value.size > 1
            and value.dtype.kind == "f"
            and np.all(value > 0)
        ):
            warnings.warn(
                "An array h of several bandwidths is deprecated and will raise "
                "a TypeError in statsmodels 0.18. density returns one estimate "
                "for each bandwidth. Use one kernel for each bandwidth.",
                FutureWarning,
                stacklevel=_stacklevel_outside_statsmodels(),
            )
            self._h = value.astype(float)
            return
        # small integer types overflow in the density
        self._h = float_like(value, "h")

    h = property(geth, seth, doc="Kernel Bandwidth")

    def __getattr__(self, name):
        """
        The deprecated smoothing methods that the kernels had in 0.15.0

        in_domain, smooth and, for a support that is the real line,
        smoothvar. The bounds of smoothconf and smoothvar of the other
        kernels were wrong, so that these are not available.

        Parameters
        ----------
        name : str
            The name of an attribute that the kernel does not have.

        Returns
        -------
        method
            The deprecated method, after a FutureWarning. Other names raise
            an AttributeError.
        """
        if name in ("in_domain", "smooth") or (
            name == "smoothvar" and self.domain is None
        ):
            # imported here, as the sandbox module imports this one
            from statsmodels.sandbox.nonparametric import kernels as sandbox

            # the class of this module, also for a subclass of a user
            base = next(
                klass for klass in type(self).__mro__ if klass.__module__ == __name__
            )
            cls = getattr(sandbox, f"_{base.__name__}", None)
            if cls is not None:
                warnings.warn(
                    f"{type(self).__name__}.{name} is deprecated and will "
                    "raise an AttributeError in statsmodels 0.18. Use KernelReg"
                    ' with reg_type="lc" to smooth data.',
                    FutureWarning,
                    stacklevel=_stacklevel_outside_statsmodels(),
                )
                # the same kernel, as the class that has the method
                kernel = cls.__new__(cls)
                kernel.__dict__ = self.__dict__
                return getattr(kernel, f"_{name}")
        raise AttributeError(
            f"{type(self).__name__!r} object has no attribute {name!r}"
        )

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

        .. versionchanged:: 0.16.0

           Complex ``xs`` and ``x`` with a nonzero imaginary part are deprecated and
           give a ``FutureWarning``. They will raise a ``TypeError`` after statsmodels
           0.18 is released.
        """
        xs = array_like(xs, "xs")
        n = len(xs)  # before domain filter?
        x = array_like(x, "x")
        u = (xs[:, None] - x[None, :]) / self.h
        if self.domain is None:
            kernel_vals = self(u)
        else:
            # Only evaluate the shape function for scaled distances inside
            # the domain, where it is defined; contributions outside the
            # support are zero. Filtering data points once for all
            # evaluation points is only valid for a single scalar x.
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

    K(u) = 70 / 81 * (1 - abs(u)**3)**3 between -1.0 and 1.0

    Parameters
    ----------
    h : float, optional
        The bandwidth. The default is 1.
    """

    def __init__(self, h=1.0):
        CustomKernel.__init__(
            self,
            shape=lambda x: (70.0 / 81.0) * (1 - abs(x) ** 3) ** 3,
            h=h,
            domain=[-1.0, 1.0],
            norm=1.0,
        )
        self._L2Norm = 175.0 / 247.0
        self._kernel_var = 35.0 / 243.0
        self._order = 2
