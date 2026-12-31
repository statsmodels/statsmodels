"""
Created on Fri Jan 29 19:19:45 2021

Author: Josef Perktold
License: BSD-3

"""

from statsmodels.compat.pandas import deprecate_kwarg

import numpy as np
from scipy import integrate, optimize, stats

from statsmodels.tools._validation import array_like
from statsmodels.tools._validation.validation import _to_float
from statsmodels.tools.rng_qrng import check_random_state
from statsmodels.tools.sm_exceptions import _stacklevel_outside_statsmodels

from . import transforms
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


def _theta_frank_approx(tau):
    """Explicit approximation to Frank theta from Kendall's tau.

    Rational formula of Barak (2026), maximum relative error
    1.2e-7 for tau in (-1, 1). Used only as a starting value /
    bracket centre for the exact numerical inversion in
    ``FrankCopula.theta_from_tau``; it is not returned directly.

    References
    ----------
    Barak, M. (2026). An explicit formula for the Frank copula
    parameter from Kendall's tau. Zenodo.
    https://doi.org/10.5281/zenodo.25583682
    """
    t = abs(tau)
    # Horner evaluation of degree-6 numerator/denominator in t.
    num = 0.0
    for coeff in (
        -0.135418091774,
        1.215609274651,
        -2.118187901964,
        0.754406924282,
        2.138698230576,
        -2.649317936182,
        1.0,
    ):
        num = num * t + coeff
    den = 0.0
    for coeff in (
        0.622722506298,
        -0.294655628559,
        -1.475389574027,
        2.580288962152,
        -0.320619705607,
        -1.649317936182,
        1.0,
    ):
        den = den * t + coeff
    theta = 9.0 * t / (1.0 - t) * num / den
    return float(np.copysign(theta, tau))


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
                stacklevel=_stacklevel_outside_statsmodels(),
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
    The method ``rvs`` with ``theta < 0`` is only available in the
    bivariate case.

    .. versionchanged:: 0.16.0

       The bivariate ``rvs`` supports ``theta < 0``. It raised a
       ``ValueError``.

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
        if self.k_dim == 2 and -1 < th < 0:
            # there is no gamma frailty, invert the conditional cdf
            u, p = x[:, 0], x[:, 1]
            v = (u**-th * (p ** (-th / (th + 1)) - 1) + 1) ** (-1.0 / th)
            return np.column_stack((u, v))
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
    The method ``rvs`` with ``theta < 0`` is only available in the
    bivariate case.

    .. versionchanged:: 0.16.0

       The bivariate ``rvs`` supports ``theta < 0``. It raised a
       ``ValueError``.

    .. versionchanged:: 0.16.0

       An integer `theta`, and integer parameters in `args`, are converted to
       double. With an int8, uint8 or int16 `theta` the results could be wrong.

       The bivariate ``pdf``, ``logpdf``, ``cdfcond_2g1`` and ``ppfcond_2g1``
       and the ``cdf`` are accurate for large `theta`, where they lost
       precision and could be 0, infinite or NaN. ``logpdf`` is no longer NaN
       for negative `theta`.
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
        if self.k_dim == 2 and th < 0:
            # there is no logarithmic series frailty, invert the conditional cdf
            u, p = x[:, :1], x[:, 1:]
            return np.column_stack((u, self.ppfcond_2g1(p, u, args=(th,))))
        v = stats.logser.rvs(1.0 - np.exp(-th), size=(nobs, 1), random_state=rng)

        return -1.0 / th * np.log(1.0 + np.exp(-(-np.log(x) / v)) * (np.exp(-th) - 1.0))

    # explicit BV formulas, Joe 1997 p. 141

    @staticmethod
    def _bv_denom(u1, u2, th):
        # (1 - exp(-th)) - (1 - exp(-th * u1)) * (1 - exp(-th * u2)), written as
        # a sum of two terms with the sign of theta, so that nothing cancels
        return -np.exp(-th * u1) * np.expm1(-th * u2) - np.exp(-th * u2) * np.expm1(
            -th * (1 - u2)
        )

    @staticmethod
    def _log_ratio(x, ratio):
        # log(ratio) for ratio = 1 + x. log1p(x) is accurate for x close to 0 and
        # log(ratio) for x close to -1
        return np.where(ratio < 0.5, np.log(ratio), np.log1p(np.maximum(x, -0.5)))[()]

    def pdf(self, u, args=()):
        """Evaluate pdf of the Frank copula.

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
        """
        u = self._handle_u(u)
        (th,) = self._handle_args(args)
        if u.shape[-1] != 2:
            return super().pdf(u, th)

        return np.exp(self.logpdf(u, args))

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

        # Archimedean copulas are associative, C(u1, u2, u3) = C(C(u1, u2), u3)
        cdf = u[..., 0]
        for i in range(1, u.shape[-1]):
            g1 = np.expm1(-th)
            x = np.expm1(-th * cdf) * np.expm1(-th * u[..., i]) / g1
            ratio = self._bv_denom(cdf, u[..., i], th) / -g1
            cdf = -self._log_ratio(x, ratio) / th
        return cdf

    def logpdf(self, u, args=()):
        """Evaluate log-pdf of the Frank copula.

        Parameters
        ----------
        u : array_like
            Values of random bivariate random variable, each defined on
            [0, 1], for which log-pdf is computed. Bivariate case uses a
            closed-form expression; for higher dimensions the generic
            Copula log-pdf, ``log(self.pdf(...))``, is used.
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
        (th,) = self._handle_args(args)
        if u.shape[-1] == 2:
            # bivariate case
            u1, u2 = u[..., 0], u[..., 1]
            denom = self._bv_denom(u1, u2, th)
            return (
                np.log(-th * np.expm1(-th)) - th * (u1 + u2) - 2 * np.log(np.abs(denom))
            )
        else:
            # for now use generic from base Copula class, log(self.pdf(...))
            # we skip Archimedean logpdf, that uses numdiff
            return super().logpdf(u, args)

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
            num = -np.exp(-th * u1) * np.expm1(-th * u2)
            return num / self._bv_denom(u1, u2, th)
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
            aux = (1 - q) * np.exp(-th * u1)
            x = q * np.expm1(-th) / (aux + q)
            ratio = (aux + q * np.exp(-th)) / (aux + q)
            return -self._log_ratio(x, ratio) / th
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
            numerically by Brent's method on ``tau(theta) - tau``,
            bracketed around the explicit approximation of
            Barak (2026); see ``_theta_frank_approx``.

        Notes
        -----
        .. versionchanged:: 0.16.0

           Replaced ``least_squares`` (whose bounds were the logs of
           the float extremes, capping |theta| near 709 and giving
           wrong results for |tau| >~ 0.994) with a bracketed Brent
           solve seeded by an explicit approximation. Results for
           extreme tau are now correct, and typical calls are
           several times faster.
        """
        tau = _to_float(tau)
        if tau == 0.0:
            return 0.0
        if not -1.0 < tau < 1.0:
            raise ValueError("tau must be in (-1, 1)")

        seed = _theta_frank_approx(tau)
        # The approximation's relative error is below 1.25e-7, so a
        # relative bracket of 1e-6 around it contains the root;
        # expand defensively if it does not.
        lo, hi = sorted((seed * (1.0 - 1e-6), seed * (1.0 + 1e-6)))
        f_lo = self.tau(theta=lo) - tau
        f_hi = self.tau(theta=hi) - tau
        while f_lo * f_hi > 0:
            width = hi - lo
            lo -= width
            hi += width
            f_lo = self.tau(theta=lo) - tau
            f_hi = self.tau(theta=hi) - tau

        return optimize.brentq(
            lambda theta: self.tau(theta=theta) - tau,
            lo,
            hi,
            xtol=abs(seed) * 1e-14,
            rtol=1e-14,
        )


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

    def pdf(self, u, args=()):
        """Evaluate pdf of the Gumbel copula.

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
        """
        u = self._handle_u(u)
        (th,) = self._handle_args(args)
        if u.shape[-1] == 2:
            xy = -np.log(u)
            xy_theta = xy**th

            sum_xy_theta = np.sum(xy_theta, axis=-1)
            sum_xy_theta_theta = sum_xy_theta ** (1.0 / th)

            a = np.exp(-sum_xy_theta_theta)
            b = sum_xy_theta_theta + th - 1.0
            c = sum_xy_theta ** (1.0 / th - 2)
            d = np.prod(xy, axis=-1) ** (th - 1.0)
            e = np.prod(u, axis=-1) ** (-1.0)

            return a * b * c * d * e
        else:
            return super().pdf(u, args)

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

    def logpdf(self, u, args=()):
        """Evaluate log-pdf of the Gumbel copula.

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
        """
        # we skip Archimedean logpdf, that uses numdiff
        return super().logpdf(u, args=args)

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
