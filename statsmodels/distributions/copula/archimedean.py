"""
Created on Fri Jan 29 19:19:45 2021

Author: Josef Perktold
License: BSD-3

"""

from statsmodels.compat.pandas import deprecate_kwarg

import sys

import numpy as np
from scipy import integrate, optimize, stats

from statsmodels.tools.rng_qrng import check_random_state
from statsmodels.tools.validation import array_like
from statsmodels.tools.validation.validation import _to_float

from . import transforms
from ._special import polylog_vec, sterling1s, sterling2
from .copulas import Copula


def _debye(alpha):
    # EPSILON = np.finfo(np.float32).eps
    EPSILON = np.finfo(np.float64).eps * 100

    def integrand(t):
        return np.squeeze(t / (np.exp(t) - 1))

    _alpha = np.squeeze(alpha)
    # The integral from 50 to infinity is less than 1e-20.
    upper = min(_alpha, 50)
    debye_value = integrate.quad(integrand, EPSILON, upper)[0] / _alpha
    return debye_value


def _debyem1_expansion(x):
    """Debye function minus 1, Taylor series approximation around zero

    function is not used
    """
    x = np.asarray(x)
    # Expansion derived using Wolfram alpha
    dm1 = (
        -x / 4
        + x**2 / 36
        - x**4 / 3600
        + x**6 / 211680
        - x**8 / 10886400
        + x**10 / 526901760
        - x**12 * 691 / 16999766784000
    )
    return dm1


def tau_frank(theta):
    """Kendall's tau for Frank Copula

    This uses a Taylor series for abs(theta) <= 1.

    Parameters
    ----------
    theta : float
        Parameter of the Frank copula. (not vectorized)

    Returns
    -------
    tau : float
        Kendall's tau for given theta.

    Notes
    -----
    .. versionchanged:: 0.16.0

       An integer `theta` is converted to double. An int8 or uint8 `theta` between -1
       and 1 raised an OverflowError, larger int8 and uint8 values were computed in
       half precision, and larger int16 values in single precision.
    """

    # an integer theta overflows in the expansion, and np.fabs of an int8
    # is a float16
    theta = _to_float(theta)
    if -1 <= theta <= 1:
        return _tau_frank_expansion(theta)

    # D_1(-x) = D_1(x) + x/2, so Kendall's tau is odd in theta.
    magnitude = np.fabs(theta)
    debye_value = _debye(magnitude)
    tau = 1 + 4 * (debye_value - 1) / magnitude
    return np.copysign(tau, theta)


def _tau_frank_expansion(x):
    x = np.asarray(x)
    # expansion derived using wolfram alpha
    # agrees better with R copula for x<=1, maybe even for larger theta
    tau = (
        x / 9
        - x**3 / 900
        + x**5 / 52920
        - x**7 / 2721600
        + x**9 / 131725440
        - x**11 * 691 / 4249941696000
    )
    return tau


class ArchimedeanCopula(Copula):
    """Base class for Archimedean copulas

    Parameters
    ----------
    transform : instance of transformation class
        Archimedean generator with required methods including first and second
        derivatives
    args : tuple, optional
        Copula parameters. Copula parameters can be either provided
        when creating the instance or as arguments when calling methods.
    k_dim : int, optional
        Dimension, number of components in the multivariate random variable.
        Currently only bivariate copulas are verified. Support for more than
        2 dimension is incomplete.

    Notes
    -----
    .. versionchanged:: 0.16.0

       Integer parameters in `args` are converted to double. With small integer
       types, such as int8, uint8 or int16, the results could be wrong.
    """

    def __init__(self, transform, args=(), k_dim=2):
        super().__init__(k_dim=k_dim)
        self.args = args
        self.transform = transform
        self.k_args = 1

    def _handle_args(self, args):
        # TODO: how to we handle non-tuple args? two we allow single values?
        # Model fit might give an args that can be empty
        if isinstance(args, np.ndarray):
            args = tuple(args)  # handles empty arrays, unpacks otherwise
        if not isinstance(args, tuple):
            # could still be a scalar or numpy scalar
            args = (args,)
        if len(args) == 0 or args == (None,):
            # second condition because we converted None to tuple
            args = self.args
        # small integer types overflow or wrap around in the generators
        return tuple(_to_float(arg) for arg in args)

    def _handle_u(self, u):
        u = array_like(u, "u", dtype=np.floating)
        if u.shape[-1] != self.k_dim:
            import warnings

            warnings.warn(
                "u has different dimension than k_dim. "
                "This will raise exception in future versions",
                FutureWarning,
                stacklevel=2,
            )

        return u

    def cdf(self, u, args=()):
        """Evaluate cdf of Archimedean copula.

        Parameters
        ----------
        u : array_like
            Values of random bivariate random variable, each defined on
            [0, 1], for which cdf is computed. The second (or last)
            dimension should be the same as the dimension of the random
            variable, e.g., 2 for bivariate copula.
        args : tuple, optional
            Copula parameters. If empty, then the copula parameters will be
            taken from the ``args`` attribute created when initializing the
            instance.

        Returns
        -------
        ndarray
            Copula cdf evaluated at points ``u``.
        """
        args = self._handle_args(args)
        u = self._handle_u(u)
        axis = -1
        phi = self.transform.evaluate
        phi_inv = self.transform.inverse
        cdfv = phi_inv(phi(u, *args).sum(axis), *args)
        # clip numerical noise
        out = cdfv if isinstance(cdfv, np.ndarray) else None
        cdfv = np.clip(cdfv, 0.0, 1.0, out=out)  # inplace if possible
        return cdfv

    def pdf(self, u, args=()):
        """Evaluate pdf of Archimedean copula.

        Parameters
        ----------
        u : array_like
            Values of random bivariate random variable, each defined on
            [0, 1], for which pdf is computed. The second (or last)
            dimension should be the same as the dimension of the random
            variable, e.g., 2 for bivariate copula.
        args : tuple, optional
            Copula parameters. If empty, then the copula parameters will be
            taken from the ``args`` attribute created when initializing the
            instance.

        Returns
        -------
        ndarray
            Copula pdf evaluated at points ``u``.
        """
        u = self._handle_u(u)
        args = self._handle_args(args)
        axis = -1

        phi_d1 = self.transform.deriv
        if u.shape[-1] == 2:
            psi_d = self.transform.deriv2_inverse
        elif u.shape[-1] == 3:
            psi_d = self.transform.deriv3_inverse
        elif u.shape[-1] == 4:
            psi_d = self.transform.deriv4_inverse
        else:
            # will raise NotImplementedError if not available
            k = u.shape[-1]

            def psi_d(*args):
                return self.transform.derivk_inverse(k, *args)

        psi = self.transform.evaluate(u, *args).sum(axis)

        pdfv = np.prod(phi_d1(u, *args), axis)
        pdfv *= psi_d(psi, *args)

        # use abs, I'm not sure yet about where to add signs
        return np.abs(pdfv)

    def logpdf(self, u, args=()):
        """Evaluate log pdf of multivariate Archimedean copula.

        Parameters
        ----------
        u : array_like
            Values of random bivariate random variable, each defined on
            [0, 1], for which log-pdf is computed. The second (or last)
            dimension should be the same as the dimension of the random
            variable, e.g., 2 for bivariate copula.
        args : tuple, optional
            Copula parameters. If empty, then the copula parameters will be
            taken from the ``args`` attribute created when initializing the
            instance.

        Returns
        -------
        ndarray
            Copula log-pdf evaluated at points ``u``.
        """

        u = self._handle_u(u)
        args = self._handle_args(args)
        axis = -1

        phi_d1 = self.transform.deriv
        if u.shape[-1] == 2:
            psi_d = self.transform.deriv2_inverse
        elif u.shape[-1] == 3:
            psi_d = self.transform.deriv3_inverse
        elif u.shape[-1] == 4:
            psi_d = self.transform.deriv4_inverse
        else:
            # will raise NotImplementedError if not available
            k = u.shape[-1]

            def psi_d(*args):
                return self.transform.derivk_inverse(k, *args)

        psi = self.transform.evaluate(u, *args).sum(axis)

        # I need np.abs because derivatives are negative,
        # is this correct for mv?
        logpdfv = np.sum(np.log(np.abs(phi_d1(u, *args))), axis)
        logpdfv += np.log(np.abs(psi_d(psi, *args)))

        return logpdfv

    def _arg_from_tau(self, tau):
        # for generic compat
        return self.theta_from_tau(tau)


class ClaytonCopula(ArchimedeanCopula):
    r"""Clayton copula.

    Dependence is greater in the negative tail than in the positive.

    .. math::

        C_\theta(u,v) = \left[ \max\left\{ u^{-\theta} + v^{-\theta} -1 ;
        0 \right\} \right]^{-1/\theta}

    with :math:`\theta\in[-1,\infty)\backslash\{0\}`.

    Parameters
    ----------
    theta : float, optional
        Parameter of the copula, must be > -1 and != 0. If not provided,
        then the copula parameter must be provided as ``args`` when calling
        methods.
    k_dim : int, optional
        Dimension, number of components in the multivariate random
        variable.

    Notes
    -----
    The method ``rvs`` requires ``theta > 0``.

    .. versionchanged:: 0.16.0

       An integer `theta`, and integer parameters in `args`, are converted to
       double. With an int8, uint8 or int16 `theta` the results could be wrong.
    """

    def __init__(self, theta=None, k_dim=2):
        if theta is not None:
            args = (theta,)
        else:
            args = ()
        super().__init__(transforms.TransfClayton(), args=args, k_dim=k_dim)

        if theta is not None:
            if theta <= -1 or theta == 0:
                raise ValueError("Theta must be > -1 and !=0")
        self.theta = theta

    @deprecate_kwarg("random_state", "rng")
    def rvs(self, nobs=1, args=(), rng=None):
        """Generate random variates from the copula.

        Parameters
        ----------
        nobs : int, optional
            Number of samples to generate from the copula. Default is 1.
        args : tuple, optional
            Arguments for copula parameters. The number of arguments depends
            on the copula.
        rng : int, array_like of int, numpy.random.Generator, or numpy.random.RandomState, optional
            If `rng` is None, a new ``Generator`` is created using fresh
            entropy from the operating system. If `rng` is an int or array
            of ints, a new ``Generator`` is created, seeded with `rng`. If
            `rng` is already a ``Generator`` or ``RandomState`` instance,
            that instance is used.
        random_state : int, array_like of int, numpy.random.Generator, or numpy.random.RandomState, optional
            .. deprecated:: 0.15

               random_state has been deprecated. In-line with SPEC-007, use
               rng for passing a random number generator or seed.

        Returns
        -------
        sample : ndarray of shape (nobs, k_dim)
            Sample from the copula.
        """
        rng = check_random_state(rng)
        (th,) = self._handle_args(args)
        x = rng.random((nobs, self.k_dim))
        v = stats.gamma(1.0 / th).rvs(size=(nobs, 1), random_state=rng)
        if self.k_dim != 2:
            rv = (1 - np.log(x) / v) ** (-1.0 / th)
        else:
            rv = self.transform.inverse(-np.log(x) / v, th)
        return rv

    def pdf(self, u, args=()):
        """Evaluate pdf of the Clayton copula.

        Parameters
        ----------
        u : array_like
            Values of random bivariate random variable, each defined on
            [0, 1], for which pdf is computed. Bivariate case uses a
            closed-form expression; for higher dimensions the generic
            Archimedean pdf is used.
        args : tuple, optional
            Copula parameters. If empty, then the copula parameters will be
            taken from the ``args`` attribute created when initializing the
            instance.

        Returns
        -------
        ndarray
            Copula pdf evaluated at points ``u``.

        Notes
        -----
        .. versionchanged:: 0.16.0
           The bivariate pdf is zero where the cdf is zero, which is the
           case for negative ``theta``. Previously it returned incorrect
           values or nan there.
        """
        u = self._handle_u(u)
        (th,) = self._handle_args(args)
        if u.shape[-1] == 2:
            a = (th + 1) * np.prod(u, axis=-1) ** -(th + 1)
            b = np.sum(u**-th, axis=-1) - 1
            c = -(2 * th + 1) / th
            # for theta < 0 the support is the region where b > 0
            inside = b > 0
            pdf = np.where(inside, a * np.where(inside, b, 1.0) ** c, 0.0)
            return pdf[()]
        else:
            return super().pdf(u, args)

    def logpdf(self, u, args=()):
        """Evaluate log-pdf of the Clayton copula.

        Parameters
        ----------
        u : array_like
            Values of random bivariate random variable, each defined on
            [0, 1], for which log-pdf is computed.
        args : tuple, optional
            Copula parameters. If empty, then the copula parameters will be
            taken from the ``args`` attribute created when initializing the
            instance.

        Returns
        -------
        ndarray
            Copula log-pdf evaluated at points ``u``.

        Notes
        -----
        .. versionchanged:: 0.16.0
           The bivariate log-pdf is ``-inf`` where the pdf is zero, which is
           the case for negative ``theta``. Previously it returned
           incorrect values or nan there.
        """
        u = self._handle_u(u)
        (th,) = self._handle_args(args)
        if u.shape[-1] == 2:
            b = np.sum(u**-th, axis=-1) - 1
            # for theta < 0 the support is the region where b > 0
            inside = b > 0
            logb = np.log(np.where(inside, b, 1.0))
            logpdf = (
                np.log(th + 1)
                - (th + 1) * np.sum(np.log(u), axis=-1)
                - (2 + 1 / th) * logb
            )
            return np.where(inside, logpdf, -np.inf)[()]
        else:
            return super().logpdf(u, args=args)

    def cdf(self, u, args=()):
        """Evaluate cdf of the Clayton copula.

        Parameters
        ----------
        u : array_like
            Values of random bivariate random variable, each defined on
            [0, 1], for which cdf is computed.
        args : tuple, optional
            Copula parameters. If empty, then the copula parameters will be
            taken from the ``args`` attribute created when initializing the
            instance.

        Returns
        -------
        ndarray
            Copula cdf evaluated at points ``u``.

        Notes
        -----
        .. versionchanged:: 0.16.0
           The cdf is zero where ``sum(u**(-theta)) - d + 1`` is negative,
           which is possible for negative ``theta``. Previously it returned
           incorrect values or nan there.
        """
        u = self._handle_u(u)
        (th,) = self._handle_args(args)
        d = u.shape[-1]  # self.k_dim
        base = np.sum(u ** (-th), axis=-1) - d + 1
        return np.maximum(base, 0.0) ** (-1.0 / th)

    def tau(self, theta=None):
        """Kendall's tau as a function of the copula parameter theta.

        Joe (2014), p. 168.

        Parameters
        ----------
        theta : float, optional
            Copula parameter. If not given, then ``self.theta`` is used.

        Returns
        -------
        float
            Kendall's tau corresponding to `theta`.
        """
        # Joe 2014 p. 168
        if theta is None:
            theta = self.theta

        return theta / (theta + 2)

    def theta_from_tau(self, tau):
        """Compute the copula parameter theta from Kendall's tau.

        Parameters
        ----------
        tau : float
            Kendall's tau.

        Returns
        -------
        float
            Copula parameter theta corresponding to `tau`.
        """
        return 2 * tau / (1 - tau)


class FrankCopula(ArchimedeanCopula):
    r"""Frank copula.

    Dependence is symmetric.

    .. math::

        C_\theta(\mathbf{u}) = -\frac{1}{\theta} \log \left[ 1-
        \frac{ \prod_j (1-\exp(- \theta u_j)) }{ (1 - \exp(-\theta))^{d -
        1} } \right]

    with :math:`\theta\in \mathbb{R}\backslash\{0\}, \mathbf{u} \in [0, 1]^d`.

    Parameters
    ----------
    theta : float, optional
        Parameter of the copula, must be != 0. If not provided, then the
        copula parameter must be provided as ``args`` when calling methods.
    k_dim : int, optional
        Dimension, number of components in the multivariate random
        variable.

    Notes
    -----
    The method ``rvs`` requires ``theta > 0``.

    .. versionchanged:: 0.16.0

       An integer `theta`, and integer parameters in `args`, are converted to
       double. With an int8, uint8 or int16 `theta` the results could be wrong.
    """

    def __init__(self, theta=None, k_dim=2):
        if theta is not None:
            args = (theta,)
        else:
            args = ()
        super().__init__(transforms.TransfFrank(), args=args, k_dim=k_dim)

        if theta is not None:
            if theta == 0:
                raise ValueError("Theta must be !=0")
        self.theta = theta

    @deprecate_kwarg("random_state", "rng")
    def rvs(self, nobs=1, args=(), rng=None):
        """Generate random variates from the copula.

        Parameters
        ----------
        nobs : int, optional
            Number of samples to generate from the copula. Default is 1.
        args : tuple, optional
            Arguments for copula parameters. The number of arguments depends
            on the copula.
        rng : int, array_like of int, numpy.random.Generator, or numpy.random.RandomState, optional
            If `rng` is None, a new ``Generator`` is created using fresh
            entropy from the operating system. If `rng` is an int or array
            of ints, a new ``Generator`` is created, seeded with `rng`. If
            `rng` is already a ``Generator`` or ``RandomState`` instance,
            that instance is used.
        random_state : int, array_like of int, numpy.random.Generator, or numpy.random.RandomState, optional
            .. deprecated:: 0.15

               random_state has been deprecated. In-line with SPEC-007, use
               rng for passing a random number generator or seed.

        Returns
        -------
        sample : ndarray of shape (nobs, k_dim)
            Sample from the copula.
        """
        rng = check_random_state(rng)
        (th,) = self._handle_args(args)
        x = rng.random((nobs, self.k_dim))
        v = stats.logser.rvs(1.0 - np.exp(-th), size=(nobs, 1), random_state=rng)

        return -1.0 / th * np.log(1.0 + np.exp(-(-np.log(x) / v)) * (np.exp(-th) - 1.0))

    def cdf(self, u, args=()):
        """Evaluate cdf of the Frank copula.

        Parameters
        ----------
        u : array_like
            Values of random bivariate random variable, each defined on
            [0, 1], for which cdf is computed.
        args : tuple, optional
            Copula parameters. If empty, then the copula parameters will be
            taken from the ``args`` attribute created when initializing the
            instance.

        Returns
        -------
        ndarray
            Copula cdf evaluated at points ``u``.
        """
        u = self._handle_u(u)
        (th,) = self._handle_args(args)
        dim = u.shape[-1]

        num = np.prod(1 - np.exp(-th * u), axis=-1)
        den = (1 - np.exp(-th)) ** (dim - 1)

        return -1.0 / th * np.log(1 - num / den)


    def pdf(self, u, args=()):
        """Evaluate pdf of the Frank copula.

        Parameters
        ----------
        u : array_like
            Values of random variable, each defined on [0, 1], for which pdf
            is computed. A closed-form expression is used in every
            dimension.
        args : tuple, optional
            Copula parameters. If empty, then the copula parameters will be
            taken from the ``args`` attribute created when initializing the
            instance.

        Returns
        -------
        ndarray
            Copula pdf evaluated at points ``u``.
        """
        u = self._handle_u(u)
        th, = self._handle_args(args)
        dim = u.shape[-1]

        # multivariate density from https://arxiv.org/abs/1207.1708
        a = (th / -np.expm1(-th)) ** (dim - 1)
        b = np.exp(-th * np.sum(u, axis=-1))
        hf = (-np.expm1(-th)) ** (1 - dim) * np.prod(-np.expm1(-th * u),
                                                     axis=-1)
        return a * b * polylog_vec(1 - dim, hf) / hf

    def logpdf(self, u, args=()):
        """Evaluate log-pdf of the Frank copula.

        Parameters
        ----------
        u : array_like
            Values of random variable, each defined on [0, 1], for which
            log-pdf is computed. A closed-form expression is used in every
            dimension.
        args : tuple, optional
            Copula parameters. If empty, then the copula parameters will be
            taken from the ``args`` attribute created when initializing the
            instance.

        Returns
        -------
        ndarray
            Copula log-pdf evaluated at points ``u``.
        """
        u = self._handle_u(u)
        th, = self._handle_args(args)
        dim = u.shape[-1]

        a = (dim - 1) * (np.log(th) - np.log1p(-np.exp(-th)))
        b = -th * np.sum(u, axis=-1)
        hf = (-np.expm1(-th)) ** (1 - dim) * np.prod(-np.expm1(-th * u),
                                                     axis=-1)
        return a + b + np.log(polylog_vec(1 - dim, hf)) - np.log(hf)

    def cdfcond_2g1(self, u, args=()):
        """Conditional cdf of second component given the value of first.

        Parameters
        ----------
        u : array_like
            Values of bivariate random variable, each defined on [0, 1],
            at which the conditional cdf is evaluated.
        args : tuple, optional
            Copula parameters. If empty, then the copula parameters will be
            taken from the ``args`` attribute created when initializing the
            instance.

        Returns
        -------
        ndarray
            Conditional cdf of the second component given the first,
            evaluated at ``u``.
        """
        u = self._handle_u(u)
        (th,) = self._handle_args(args)
        if u.shape[-1] == 2:
            # bivariate case
            u1, u2 = u[..., 0], u[..., 1]
            cdfc = np.exp(-th * u1)
            cdfc /= np.expm1(-th) / np.expm1(-th * u2) + np.expm1(-th * u1)
            return cdfc
        else:
            raise NotImplementedError("u needs to be bivariate (2 columns)")

    def ppfcond_2g1(self, q, u1, args=()):
        """Conditional ppf (quantile) of second component given first.

        Parameters
        ----------
        q : array_like
            Values of the conditional cdf, in [0, 1], for which the
            conditional ppf (quantile) is computed.
        u1 : array_like
            Values of the first component on which the second component is
            conditioned. The last dimension must have length 1, i.e. ``u1``
            is a column.
        args : tuple, optional
            Copula parameters. If empty, then the copula parameters will be
            taken from the ``args`` attribute created when initializing the
            instance.

        Returns
        -------
        ndarray
            Conditional ppf of the second component given the first,
            evaluated at ``q``.
        """
        q = array_like(q, "q", mindim=0)
        u1 = np.asarray(u1)
        (th,) = self._handle_args(args)
        if u1.shape[-1] == 1:
            # bivariate case, conditional on value of first variable
            ppfc = (
                -np.log(1 + np.expm1(-th) / ((1 / q - 1) * np.exp(-th * u1) + 1)) / th
            )

            return ppfc
        else:
            raise NotImplementedError("u needs to be bivariate (2 columns)")

    def tau(self, theta=None):
        """Kendall's tau as a function of the copula parameter theta.

        Joe (2014), p. 166.

        .. versionchanged:: 0.16.0
           Corrected the evaluation for negative parameters below -1 and
           avoided overflow for large-magnitude parameters.

        Parameters
        ----------
        theta : float, optional
            Copula parameter. If not given, then ``self.theta`` is used.

        Returns
        -------
        float
            Kendall's tau corresponding to `theta`.
        """
        # Joe 2014 p. 166
        if theta is None:
            theta = self.theta

        return tau_frank(theta)

    def theta_from_tau(self, tau):
        """Compute the copula parameter theta from Kendall's tau.

        Parameters
        ----------
        tau : float
            Kendall's tau.

        Returns
        -------
        float
            Copula parameter theta corresponding to `tau`, found
            numerically by least squares.
        """
        MIN_FLOAT_LOG = np.log(sys.float_info.min)
        MAX_FLOAT_LOG = np.log(sys.float_info.max)

        def _theta_from_tau(alpha):
            return self.tau(theta=alpha) - tau

        # avoid start=1, because break in tau approximation method
        start = 0.5 if tau < 0.11 else 2

        result = optimize.least_squares(
            _theta_from_tau, start, bounds=(MIN_FLOAT_LOG, MAX_FLOAT_LOG)
        )
        theta = result.x[0]
        return theta


class GumbelCopula(ArchimedeanCopula):
    r"""Gumbel copula.

    Dependence is greater in the positive tail than in the negative.

    .. math::

        C_\theta(u,v) = \exp\!\left[ -\left( (-\log(u))^\theta +
        (-\log(v))^\theta \right)^{1/\theta} \right]

    with :math:`\theta\in[1,\infty)`.

    Parameters
    ----------
    theta : float, optional
        Parameter of the copula, must be > 1. If not provided, then the
        copula parameter must be provided as ``args`` when calling methods.
        The Gumbel copula with ``theta = 1`` is the independence copula,
        use :class:`IndependenceCopula` for it.
    k_dim : int, optional
        Dimension, number of components in the multivariate random
        variable.

    Notes
    -----
    .. versionchanged:: 0.16.0

       An integer `theta`, and integer parameters in `args`, are converted to
       double. With a uint8 `theta` the results could be wrong.
    """

    def __init__(self, theta=None, k_dim=2):
        if theta is not None:
            args = (theta,)
        else:
            args = ()
        super().__init__(transforms.TransfGumbel(), args=args, k_dim=k_dim)

        if theta is not None:
            if theta <= 1:
                raise ValueError("Theta must be > 1")
        self.theta = theta

    @deprecate_kwarg("random_state", "rng")
    def rvs(self, nobs=1, args=(), rng=None):
        """Generate random variates from the copula.

        Parameters
        ----------
        nobs : int, optional
            Number of samples to generate from the copula. Default is 1.
        args : tuple, optional
            Arguments for copula parameters. The number of arguments depends
            on the copula.
        rng : int, array_like of int, numpy.random.Generator, or numpy.random.RandomState, optional
            If `rng` is None, a new ``Generator`` is created using fresh
            entropy from the operating system. If `rng` is an int or array
            of ints, a new ``Generator`` is created, seeded with `rng`. If
            `rng` is already a ``Generator`` or ``RandomState`` instance,
            that instance is used.
        random_state : int, array_like of int, numpy.random.Generator, or numpy.random.RandomState, optional
            .. deprecated:: 0.15

               random_state has been deprecated. In-line with SPEC-007, use
               rng for passing a random number generator or seed.

        Returns
        -------
        sample : ndarray of shape (nobs, k_dim)
            Sample from the copula.
        """
        rng = check_random_state(rng)
        (th,) = self._handle_args(args)
        x = rng.random((nobs, self.k_dim))
        v = stats.levy_stable.rvs(
            1.0 / th,
            1.0,
            0,
            np.cos(np.pi / (2 * th)) ** th,
            size=(nobs, 1),
            random_state=rng,
        )

        if self.k_dim != 2:
            rv = np.exp(-((-np.log(x) / v) ** (1.0 / th)))
        else:
            rv = self.transform.inverse(-np.log(x) / v, th)
        return rv

    def cdf(self, u, args=()):
        """Evaluate cdf of the Gumbel copula.

        Parameters
        ----------
        u : array_like
            Values of random bivariate random variable, each defined on
            [0, 1], for which cdf is computed.
        args : tuple, optional
            Copula parameters. If empty, then the copula parameters will be
            taken from the ``args`` attribute created when initializing the
            instance.

        Returns
        -------
        ndarray
            Copula cdf evaluated at points ``u``.
        """
        u = self._handle_u(u)
        (th,) = self._handle_args(args)
        h = np.sum((-np.log(u)) ** th, axis=-1)
        cdf = np.exp(-(h ** (1.0 / th)))
        return cdf


    def pdf(self, u, args=()):
        """Evaluate pdf of the Gumbel copula.

        Parameters
        ----------
        u : array_like
            Values of random variable, each defined on [0, 1], for which pdf
            is computed. A closed-form expression is used in every
            dimension.
        args : tuple, optional
            Copula parameters. If empty, then the copula parameters will be
            taken from the ``args`` attribute created when initializing the
            instance.

        Returns
        -------
        ndarray
            Copula pdf evaluated at points ``u``.
        """
        u = self._handle_u(u)
        th, = self._handle_args(args)
        dim = u.shape[-1]

        # multivariate density from https://arxiv.org/abs/1207.1708
        mlnui = -np.log(u)
        psiinv = mlnui ** th
        t = np.sum(psiinv, axis=-1)
        ta = t ** (1 / th)

        a = th ** dim
        b = np.exp(-ta)
        c = np.prod(mlnui ** (th - 1), axis=-1)
        d = np.prod(u, axis=-1) ** (-1)
        e = t ** (-dim)

        thj = (1 / th) ** np.arange(dim + 1)  # precalculation
        adk = lambda k: (-1) ** (dim - k) * sum(
            thj[j] * sterling1s(dim, j) * sterling2(j, k)
            for j in range(k, dim + 1))
        # be careful with np.arange because it returns int32 which can lead
        # to overflow in sterling
        kr = range(1, dim + 1)
        pda = np.sum([adk(k) for k in kr] * np.power(
            (np.ones([dim, *ta.shape]) * ta).T, kr), axis=-1)

        return a * b * c * d * e * pda

    def logpdf(self, u, args=()):
        """Evaluate log-pdf of the Gumbel copula.

        Parameters
        ----------
        u : array_like
            Values of random variable, each defined on [0, 1], for which
            log-pdf is computed. A closed-form expression is used in every
            dimension.
        args : tuple, optional
            Copula parameters. If empty, then the copula parameters will be
            taken from the ``args`` attribute created when initializing the
            instance.

        Returns
        -------
        ndarray
            Copula log-pdf evaluated at points ``u``.
        """
        u = self._handle_u(u)
        th, = self._handle_args(args)
        dim = u.shape[-1]

        mlnui = -np.log(u)
        psiinv = mlnui ** th
        t = np.sum(psiinv, axis=-1)
        ta = t ** (1 / th)

        a = dim * np.log(th)
        b = -ta
        c = (th - 1) * np.sum(np.log(mlnui), axis=-1)
        d = -dim * np.log(t)
        e = np.sum(mlnui, axis=-1)

        thj = (1 / th) ** np.arange(dim + 1)  # precalculation
        adk = lambda k: (-1) ** (dim - k) * sum(
            thj[j] * sterling1s(dim, j) * sterling2(j, k)
            for j in range(k, dim + 1))
        kr = range(1, dim + 1)
        pda = np.sum([adk(k) for k in kr] * np.power(
            (np.ones([dim, *ta.shape]) * ta).T, kr), axis=-1)

        return a + b + c + d + e + np.log(pda)

    def tau(self, theta=None):
        """Kendall's tau as a function of the copula parameter theta.

        Joe (2014), p. 172.

        Parameters
        ----------
        theta : float, optional
            Copula parameter. If not given, then ``self.theta`` is used.

        Returns
        -------
        float
            Kendall's tau corresponding to `theta`.
        """
        # Joe 2014 p. 172
        if theta is None:
            theta = self.theta

        return (theta - 1) / theta

    def theta_from_tau(self, tau):
        """Compute the copula parameter theta from Kendall's tau.

        Parameters
        ----------
        tau : float
            Kendall's tau.

        Returns
        -------
        float
            Copula parameter theta corresponding to `tau`.
        """
        return 1 / (1 - tau)
