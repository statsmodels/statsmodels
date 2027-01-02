"""
Defines the link functions to be used with GLM and GEE families.
"""

import warnings

import numpy as np
import scipy.stats

from statsmodels.tools._validation import array_like
from statsmodels.tools._validation.validation import _to_float
from statsmodels.tools.sm_exceptions import _stacklevel_outside_statsmodels

FLOAT_EPS = np.finfo(float).eps


def _warn_extra_ignored(extra, name):
    """Warn that the keyword arguments of a link call are ignored."""
    if extra:
        warnings.warn(
            f"Keyword arguments are ignored by {name}.__call__. Passing them "
            "is deprecated and will raise a TypeError after statsmodels 0.18 "
            "is released.",
            FutureWarning,
            stacklevel=_stacklevel_outside_statsmodels(),
        )


class Link:
    """
    A generic link function for one-parameter exponential family.

    `Link` does nothing, but lays out the methods expected of any subclass.

    Notes
    -----
    .. versionchanged:: 0.16.0

       Integer and boolean arguments of the link methods are converted to double where
       the integer dtype changed the result. When the methods were called directly with
       small integer arrays, such as int8, exp and log in ``inverse`` and its
       derivatives were half precision, integer powers overflowed in ``Power`` and in
       the derivatives of ``NegativeBinomial``, and negatives of unsigned values wrapped
       around. Fits of GLM and GEE are not affected.
    """

    def __call__(self, p):
        """
        Return the value of the link function.  This is just a placeholder.

        Parameters
        ----------
        p : array_like
            Probabilities

        Returns
        -------
        g(p) : array_like
            The value of the link function g(p) = z
        """
        return NotImplementedError

    def inverse(self, z):
        """
        Inverse of the link function.  Just a placeholder.

        Parameters
        ----------
        z : array_like
            `z` is usually the linear predictor of the transformed variable
            in the IRLS algorithm for GLM.

        Returns
        -------
        g^(-1)(z) : ndarray
            The value of the inverse of the link function g^(-1)(z) = p
        """
        return NotImplementedError

    def deriv(self, p):
        """
        Derivative of the link function g'(p).  Just a placeholder.

        Parameters
        ----------
        p : array_like
            Probabilities

        Returns
        -------
        g'(p) : ndarray
            The value of the derivative of the link function g'(p)
        """
        return NotImplementedError

    def deriv2(self, p):
        """
        Second derivative of the link function g''(p).

        Parameters
        ----------
        p : array_like
            Mean parameters

        Returns
        -------
        g''(p) : ndarray
            The value of the second derivative of the link function g''(p)

        Notes
        -----
        This reference implementation uses complex-step numerical
        differentiation of `deriv`. Subclasses can override it with a closed
        form.
        """
        from statsmodels.tools.numdiff import _approx_fprime_cs_scalar

        return _approx_fprime_cs_scalar(p, self.deriv)

    def inverse_deriv(self, z):
        """
        Derivative of the inverse link function g^(-1)(z).

        Parameters
        ----------
        z : array_like
            `z` is usually the linear predictor for a GLM or GEE model.

        Returns
        -------
        g^(-1)'(z) : ndarray
            The value of the derivative of the inverse of the link function

        Notes
        -----
        This reference implementation gives the correct result but is
        inefficient, so it can be overridden in subclasses.
        """
        return 1 / self.deriv(self.inverse(z))

    def inverse_deriv2(self, z):
        """
        Second derivative of the inverse link function g^(-1)(z).

        Parameters
        ----------
        z : array_like
            `z` is usually the linear predictor for a GLM or GEE model.

        Returns
        -------
        g^(-1)''(z) : ndarray
            The value of the second derivative of the inverse of the link
            function

        Notes
        -----
        This reference implementation gives the correct result but is
        inefficient, so it can be overridden in subclasses.
        """
        iz = self.inverse(z)
        return -self.deriv2(iz) / self.deriv(iz) ** 3


class Logit(Link):
    """
    The logit transform

    Notes
    -----
    call and derivative use a private method _clean to trim p by
    machine epsilon so that p is in (0,1)

    .. versionchanged:: 0.16.0

       Integer and boolean arguments of ``inverse`` and ``inverse_deriv`` are converted
       to double. Small integer arrays, such as int8 or uint8, gave results in half
       precision, or with values that overflowed or wrapped around. Fits of GLM and GEE
       are not affected. ``inverse_deriv`` no longer overflows for large positive ``z``.
       It returned 0 with a ``RuntimeWarning`` above about 354.9 and nan above about
       709.78, and returns ``exp(-z)`` now, which underflows to 0 above about 745.
    """

    def _clean(self, p):
        """
        Clip logistic values to range (eps, 1-eps)

        Parameters
        ----------
        p : array_like
            Probabilities

        Returns
        -------
        pclip : ndarray
            Clipped probabilities
        """
        return np.clip(p, FLOAT_EPS, 1.0 - FLOAT_EPS)

    def __call__(self, p):
        """
        The logit transform

        Parameters
        ----------
        p : array_like
            Probabilities

        Returns
        -------
        z : ndarray
            Logit transform of `p`

        Notes
        -----
        g(p) = log(p / (1 - p))
        """
        p = self._clean(p)
        return np.log(p / (1.0 - p))

    def inverse(self, z):
        """
        Inverse of the logit transform

        Parameters
        ----------
        z : array_like
            The value of the logit transform at `p`

        Returns
        -------
        p : ndarray
            Probabilities

        Notes
        -----
        g^(-1)(z) = exp(z)/(1+exp(z))
        """
        z = array_like(z, "z", dtype=np.floating, mindim=0)
        t = np.exp(-z)
        return 1.0 / (1.0 + t)

    def deriv(self, p):
        """
        Derivative of the logit transform

        Parameters
        ----------
        p : array_like
            Probabilities

        Returns
        -------
        g'(p) : ndarray
            Value of the derivative of logit transform at `p`

        Notes
        -----
        g'(p) = 1 / (p * (1 - p))
        """
        p = self._clean(p)
        return 1.0 / (p * (1 - p))

    def inverse_deriv(self, z):
        """
        Derivative of the inverse of the logit transform

        Parameters
        ----------
        z : array_like
            `z` is usually the linear predictor for a GLM or GEE model.

        Returns
        -------
        g^(-1)'(z) : ndarray
            The value of the derivative of the inverse of the logit function
        """
        z = np.asarray(_to_float(z))
        t = np.exp(np.where(np.real(z) > 0, -z, z))
        return t / (1 + t) ** 2

    def deriv2(self, p):
        """
        Second derivative of the logit function.

        Parameters
        ----------
        p : array_like
            probabilities

        Returns
        -------
        g''(z) : ndarray
            The value of the second derivative of the logit function

        Notes
        -----
        .. versionchanged:: 0.16.0

           `p` is clipped to (eps, 1 - eps), as in ``deriv``. A `p` of 0 or 1
           gave an infinite value, and the observed Hessian of a ``GLM`` with
           such a fitted probability was nan.
        """
        p = self._clean(p)
        v = p * (1 - p)
        return (2 * p - 1) / v**2


class Power(Link):
    """
    The power transform

    Parameters
    ----------
    power : float, optional
        The exponent of the power transform

    Notes
    -----
    Aliases of Power:
    InversePower = Power(power=-1)
    Sqrt = Power(power=.5)
    InverseSquared = Power(power=-2.)
    Identity = Power(power=1.)

    .. versionchanged:: 0.16.0

       Integer and boolean arguments of the link function are converted to double. Small
       integer arrays, such as int8 or uint8, gave results in half precision, or with
       values that overflowed or wrapped around. Fits of GLM and GEE are not affected.
    """

    def __init__(self, power=1.0):
        self.power = power

    def __call__(self, p):
        """
        Power transform link function

        Parameters
        ----------
        p : array_like
            Mean parameters

        Returns
        -------
        z : array_like
            Power transform of `p`

        Notes
        -----
        g(p) = p**power
        """
        p = _to_float(p)
        if self.power == 1:
            return p
        else:
            return np.power(p, self.power)

    def inverse(self, z):
        """
        Inverse of the power transform link function

        Parameters
        ----------
        z : array_like
            Value of the transformed mean parameters at `p`

        Returns
        -------
        p : ndarray
            Mean parameters

        Notes
        -----
        g^(-1)(z) = `z`**(1/`power`)
        """
        if self.power == 1:
            return z
        else:
            return np.power(z, 1.0 / self.power)

    def deriv(self, p):
        """
        Derivative of the power transform

        Parameters
        ----------
        p : array_like
            Mean parameters

        Returns
        -------
        g'(p) : ndarray
            Derivative of power transform of `p`

        Notes
        -----
        g'(`p`) = `power` * `p`**(`power` - 1)
        """
        if self.power == 1:
            return np.ones_like(p)[()]
        else:
            return self.power * np.power(p, self.power - 1)

    def deriv2(self, p):
        """
        Second derivative of the power transform

        Parameters
        ----------
        p : array_like
            Mean parameters

        Returns
        -------
        g''(p) : ndarray
            Second derivative of the power transform of `p`

        Notes
        -----
        g''(`p`) = `power` * (`power` - 1) * `p`**(`power` - 2)
        """
        if self.power == 1:
            return np.zeros_like(p)[()]
        else:
            return self.power * (self.power - 1) * np.power(p, self.power - 2)

    def inverse_deriv(self, z):
        """
        Derivative of the inverse of the power transform

        Parameters
        ----------
        z : array_like
            `z` is usually the linear predictor for a GLM or GEE model.

        Returns
        -------
        g^(-1)'(z) : ndarray
            The value of the derivative of the inverse of the power transform
            function
        """
        if self.power == 1:
            return np.ones_like(z)[()]
        else:
            return np.power(z, (1 - self.power) / self.power) / self.power

    def inverse_deriv2(self, z):
        """
        Second derivative of the inverse of the power transform

        Parameters
        ----------
        z : array_like
            `z` is usually the linear predictor for a GLM or GEE model.

        Returns
        -------
        g^(-1)''(z) : ndarray
            The value of the second derivative of the inverse of the power
            transform function
        """
        if self.power == 1:
            return np.zeros_like(z)[()]
        else:
            return (
                (1 - self.power)
                * np.power(z, (1 - 2 * self.power) / self.power)
                / self.power**2
            )


class InversePower(Power):
    """
    The inverse transform

    Notes
    -----
    g(p) = 1/p

    Alias of statsmodels.genmod.families.links.Power(power=-1.)
    """

    def __init__(self):
        super().__init__(power=-1.0)


class Sqrt(Power):
    """
    The square-root transform

    Notes
    -----
    g(`p`) = sqrt(`p`)

    Alias of statsmodels.genmod.families.links.Power(power=.5)
    """

    def __init__(self):
        super().__init__(power=0.5)


class InverseSquared(Power):
    r"""
    The inverse squared transform

    Notes
    -----
    g(`p`) = 1/(`p`\*\*2)

    Alias of statsmodels.genmod.families.links.Power(power=-2.)
    """

    def __init__(self):
        super().__init__(power=-2.0)


class Identity(Power):
    """
    The identity transform

    Notes
    -----
    g(`p`) = `p`

    Alias of statsmodels.genmod.families.links.Power(power=1.)
    """

    def __init__(self):
        super().__init__(power=1.0)


class Log(Link):
    """
    The log transform

    Notes
    -----
    call and derivatives call a private method _clean to trim the data by
    machine epsilon so that p is in (eps, inf).

    .. versionchanged:: 0.16.0

       Integer and boolean arguments of ``__call__``, ``deriv2``, ``inverse`` and
       ``inverse_deriv`` are converted to double. Small integer arrays, such as int8
       or uint8, gave results in half precision, or with values that overflowed or
       wrapped around. Fits of GLM and GEE are not affected.
    """

    def _clean(self, x):
        # np.clip of an integer Series keeps a small integer dtype
        return np.clip(_to_float(x), FLOAT_EPS, np.inf)

    def __call__(self, p, **extra):
        """
        Log transform link function

        Parameters
        ----------
        p : array_like
            Mean parameters
        **extra
            Ignored.

            .. deprecated:: 0.16.0

               Additional keyword arguments are ignored. Passing any is
               deprecated and will raise a TypeError after statsmodels 0.18
               is released.

        Returns
        -------
        z : ndarray
            log(p)

        Notes
        -----
        g(p) = log(p)
        """
        _warn_extra_ignored(extra, "Log")
        x = self._clean(p)
        return np.log(x)

    def inverse(self, z):
        """
        Inverse of log transform link function

        Parameters
        ----------
        z : array_like
            `z` is usually the linear predictor for a GLM or GEE model.

        Returns
        -------
        p : ndarray
            The mean, the value of the inverse link function at `z`

        Notes
        -----
        g^{-1}(z) = exp(z)
        """
        z = _to_float(z)
        return np.exp(z)

    def deriv(self, p):
        """
        Derivative of log transform link function

        Parameters
        ----------
        p : array_like
            Mean parameters

        Returns
        -------
        g'(p) : ndarray
            derivative of log transform of `p`

        Notes
        -----
        g'(p) = 1/p
        """
        p = self._clean(p)
        return 1.0 / p

    def deriv2(self, p):
        """
        Second derivative of the log transform link function

        Parameters
        ----------
        p : array_like
            Mean parameters

        Returns
        -------
        g''(p) : ndarray
            Second derivative of log transform of `p`

        Notes
        -----
        g''(p) = -1/p^2
        """
        p = self._clean(p)
        return -1.0 / p**2

    def inverse_deriv(self, z):
        """
        Derivative of the inverse of the log transform link function

        Parameters
        ----------
        z : array_like
            `z` is usually the linear predictor for a GLM or GEE model.

        Returns
        -------
        g^(-1)'(z) : ndarray
            The value of the derivative of the inverse of the log function,
            the exponential function
        """
        z = _to_float(z)
        return np.exp(z)


class LogC(Link):
    """
    The log-complement transform

    Notes
    -----
    call and derivatives call a private method _clean to trim the data by
    machine epsilon so that p is in (eps, 1 - eps).

    .. versionchanged:: 0.16.0

       Integer and boolean arguments of ``inverse`` and its derivatives are converted to
       double. Small integer arrays, such as int8 or uint8, gave results in half
       precision, or with values that overflowed or wrapped around. Fits of GLM and GEE
       are not affected.
    """

    def _clean(self, x):
        return np.clip(x, FLOAT_EPS, 1.0 - FLOAT_EPS)

    def __call__(self, p, **extra):
        """
        Log-complement transform link function

        Parameters
        ----------
        p : array_like
            Mean parameters
        **extra
            Ignored.

            .. deprecated:: 0.16.0

               Additional keyword arguments are ignored. Passing any is
               deprecated and will raise a TypeError after statsmodels 0.18
               is released.

        Returns
        -------
        z : ndarray
            log(1 - p)

        Notes
        -----
        g(p) = log(1-p)
        """
        _warn_extra_ignored(extra, "LogC")
        x = self._clean(p)
        return np.log(1 - x)

    def inverse(self, z):
        """
        Inverse of log-complement transform link function

        Parameters
        ----------
        z : array_like
            `z` is usually the linear predictor for a GLM or GEE model.

        Returns
        -------
        p : ndarray
            The mean, the value of the inverse link function at `z`

        Notes
        -----
        g^{-1}(z) = 1 - exp(z)
        """
        z = _to_float(z)
        return -np.expm1(z)

    def deriv(self, p):
        """
        Derivative of log-complement transform link function

        Parameters
        ----------
        p : array_like
            Mean parameters

        Returns
        -------
        g'(p) : ndarray
            derivative of log-complement transform of `p`

        Notes
        -----
        g'(p) = -1/(1 - p)
        """
        p = self._clean(p)
        return -1.0 / (1.0 - p)

    def deriv2(self, p):
        """
        Second derivative of the log-complement transform link function

        Parameters
        ----------
        p : array_like
            Mean parameters

        Returns
        -------
        g''(p) : ndarray
            Second derivative of log-complement transform of `p`

        Notes
        -----
        g''(p) = -1/(1 - p)^2
        """
        p = self._clean(p)
        return -1 * np.power(-1.0 / (1.0 - p), 2)

    def inverse_deriv(self, z):
        """
        Derivative of the inverse of the log-complement transform link
        function

        Parameters
        ----------
        z : array_like
            `z` is usually the linear predictor for a GLM or GEE model.

        Returns
        -------
        g^(-1)'(z) : ndarray
            The value of the derivative of the inverse of the log-complement
            function.
        """
        z = _to_float(z)
        return -np.exp(z)

    def inverse_deriv2(self, z):
        """
        Second derivative of the inverse link function g^(-1)(z).

        Parameters
        ----------
        z : array_like
            `z` is usually the linear predictor for a GLM or GEE model.

        Returns
        -------
        g^(-1)''(z) : ndarray
            The value of the second derivative of the inverse of the
            log-complement function.
        """
        z = _to_float(z)
        return -np.exp(z)


class CDFLink(Logit):
    """
    The link given by the inverse CDF of a scipy.stats distribution

    CDFLink is a subclass of logit in order to use its _clean method
    for the link and its derivative.

    Parameters
    ----------
    dbn : scipy.stats distribution, optional
        A continuous distribution with ``ppf``, ``cdf`` and ``pdf`` methods.
        Default is dbn=scipy.stats.norm
    """

    def __init__(self, dbn=scipy.stats.norm):
        self.dbn = dbn

    def __call__(self, p):
        """
        CDF link function

        Parameters
        ----------
        p : array_like
            Mean parameters

        Returns
        -------
        z : ndarray
            (ppf) inverse of CDF transform of p

        Notes
        -----
        g(`p`) = `dbn`.ppf(`p`)
        """
        p = self._clean(p)
        return self.dbn.ppf(p)

    def inverse(self, z):
        """
        The inverse of the CDF link

        Parameters
        ----------
        z : array_like
            `z` is usually the linear predictor for a GLM or GEE model.

        Returns
        -------
        p : ndarray
            Mean probabilities.  The value of the inverse of the CDF link at
            `z`

        Notes
        -----
        g^(-1)(`z`) = `dbn`.cdf(`z`)
        """
        return self.dbn.cdf(z)

    def deriv(self, p):
        """
        Derivative of CDF link

        Parameters
        ----------
        p : array_like
            mean parameters

        Returns
        -------
        g'(p) : ndarray
            The derivative of CDF transform at `p`

        Notes
        -----
        g'(`p`) = 1./ `dbn`.pdf(`dbn`.ppf(`p`))
        """
        p = self._clean(p)
        return 1.0 / self.dbn.pdf(self.dbn.ppf(p))

    def deriv2(self, p):
        """
        Second derivative of the link function g''(p)

        Parameters
        ----------
        p : array_like
            Mean parameters

        Returns
        -------
        g''(p) : ndarray
            The value of the second derivative of the CDF link function

        Notes
        -----
        g''(p) = -g^(-1)''(z) / g^(-1)'(z)^3 with z = g(p). It is exact if
        `inverse_deriv2` has a closed form; otherwise it uses the numerical
        `inverse_deriv2` of CDFLink.
        """
        p = self._clean(p)
        linpred = self.dbn.ppf(p)
        return -self.inverse_deriv2(linpred) / self.dbn.pdf(linpred) ** 3

    def deriv2_numdiff(self, p):
        """
        Second derivative of the link function g''(p)

        .. deprecated:: 0.16.0

           ``deriv2_numdiff`` is deprecated and will be removed after
           statsmodels 0.18 is released. Use ``deriv2``.

        Implemented through numerical differentiation of `deriv`.

        Parameters
        ----------
        p : array_like
            Mean parameters

        Returns
        -------
        g''(p) : ndarray
            The value of the second derivative of the CDF link function, at
            least 1d
        """
        from statsmodels.tools.numdiff import _approx_fprime_scalar

        warnings.warn(
            "deriv2_numdiff is deprecated and will be removed after "
            "statsmodels 0.18 is released. Use deriv2.",
            FutureWarning,
            stacklevel=_stacklevel_outside_statsmodels(),
        )
        p = np.atleast_1d(p)
        # Note: special function for norm.ppf does not support complex
        return _approx_fprime_scalar(p, self.deriv, centered=True)

    def inverse_deriv(self, z):
        """
        Derivative of the inverse link function

        Parameters
        ----------
        z : array_like
            `z` is usually the linear predictor for a GLM or GEE model.

        Returns
        -------
        g^(-1)'(z) : ndarray
            The value of the derivative of the inverse of the CDF link
            function. This is the pdf of `dbn` at `z`.
        """
        return self.dbn.pdf(z)

    def inverse_deriv2(self, z):
        """
        Second derivative of the inverse link function g^(-1)(z).

        Parameters
        ----------
        z : array_like
            `z` is usually the linear predictor for a GLM or GEE model.

        Returns
        -------
        g^(-1)''(z) : ndarray
            The value of the second derivative of the inverse of the link
            function

        Notes
        -----
        This method is implemented through numerical differentiation of
        `inverse_deriv`. Subclasses can override it with a closed form.
        """
        from statsmodels.tools.numdiff import _approx_fprime_scalar

        shape = np.shape(z)
        z = np.atleast_1d(z)

        # Note: special function for norm.ppf does not support complex
        deriv2 = _approx_fprime_scalar(z, self.inverse_deriv, centered=True)
        return deriv2.reshape(shape)[()]


class Probit(CDFLink):
    """
    The probit (standard normal CDF) transform

    Notes
    -----
    g(p) = scipy.stats.norm.ppf(p)

    Probit is CDFLink with the default dbn=scipy.stats.norm.

    .. versionchanged:: 0.16.0

       Integer and boolean arguments of ``inverse_deriv2`` are converted to double.
       Small integer arrays, such as int8 or uint8, gave results in half precision, or
       with values that overflowed or wrapped around. Fits of GLM and GEE are not
       affected.
    """

    def inverse_deriv2(self, z):
        """
        Second derivative of the inverse link function

        .. versionchanged:: 0.16.0

           `z` is converted to an array, a list works and a Series gives an
           ndarray.

        Parameters
        ----------
        z : array_like
            `z` is usually the linear predictor for a GLM or GEE model.

        Returns
        -------
        g^(-1)''(z) : ndarray
            The value of the second derivative of the inverse of the
            probit link function

        Notes
        -----
        This is the derivative of the pdf in a CDFLink
        """
        z = array_like(z, "z", dtype=np.floating, mindim=0)
        return -z * self.dbn.pdf(z)

    def deriv2(self, p):
        """
        Second derivative of the link function g''(p)

        Parameters
        ----------
        p : array_like
            Probabilities

        Returns
        -------
        g''(p) : ndarray
            The value of the second derivative of the probit link
            function
        """
        p = self._clean(p)
        linpred = self.dbn.ppf(p)
        return linpred / self.dbn.pdf(linpred) ** 2


class Cauchy(CDFLink):
    """
    The Cauchy (standard Cauchy CDF) transform

    Notes
    -----
    g(p) = scipy.stats.cauchy.ppf(p)

    Cauchy is CDFLink with dbn=scipy.stats.cauchy.

    .. versionchanged:: 0.16.0

       Integer and boolean arguments of ``inverse_deriv2`` are converted to double.
       Small integer arrays, such as int8 or uint8, gave results in half precision, or
       with values that overflowed or wrapped around. Fits of GLM and GEE are not
       affected.
    """

    def __init__(self):
        super().__init__(dbn=scipy.stats.cauchy)

    def deriv2(self, p):
        """
        Second derivative of the Cauchy link function.

        Parameters
        ----------
        p : array_like
            Probabilities

        Returns
        -------
        g''(p) : ndarray
            Value of the second derivative of Cauchy link function at `p`
        """
        p = self._clean(p)
        a = np.pi * (p - 0.5)
        d2 = 2 * np.pi**2 * np.sin(a) / np.cos(a) ** 3
        return d2

    def inverse_deriv2(self, z):
        """
        Second derivative of the inverse of the Cauchy transform

        .. versionchanged:: 0.16.0

           `z` is converted to an array, a list works and a Series gives an
           ndarray.

        Parameters
        ----------
        z : array_like
            `z` is usually the linear predictor for a GLM or GEE model.

        Returns
        -------
        g^(-1)''(z) : ndarray
            The value of the second derivative of the inverse of the
            Cauchy link function
        """
        z = array_like(z, "z", dtype=np.floating, mindim=0)
        return -2 * z / (np.pi * (z**2 + 1) ** 2)


class CLogLog(Logit):
    """
    The complementary log-log transform

    CLogLog inherits from Logit in order to have access to its _clean method
    for the link and its derivative.

    Notes
    -----
    .. versionchanged:: 0.16.0
        Improved numerical accuracy for small probabilities using ``log1p``
        and ``expm1``.

    .. versionchanged:: 0.16.0

       Integer and boolean arguments of ``inverse`` and ``inverse_deriv`` are converted
       to double. Small integer arrays, such as int8 or uint8, gave results in half
       precision, or with values that overflowed or wrapped around. Fits of GLM and GEE
       are not affected.
    """

    def __call__(self, p):
        """
        C-Log-Log transform link function

        Parameters
        ----------
        p : array_like
            Mean parameters

        Returns
        -------
        z : ndarray
            The CLogLog transform of `p`

        Notes
        -----
        g(p) = log(-log(1-p))
        """
        p = self._clean(p)
        return np.log(-np.log1p(-p))

    def inverse(self, z):
        """
        Inverse of C-Log-Log transform link function


        Parameters
        ----------
        z : array_like
            `z` is usually the linear predictor for a GLM or GEE model.

        Returns
        -------
        p : ndarray
            Mean parameters

        Notes
        -----
        g^(-1)(`z`) = 1-exp(-exp(`z`))
        """
        z = _to_float(z)
        return -np.expm1(-np.exp(z))

    def deriv(self, p):
        """
        Derivative of C-Log-Log transform link function

        Parameters
        ----------
        p : array_like
            Mean parameters

        Returns
        -------
        g'(p) : ndarray
            The derivative of the CLogLog transform link function

        Notes
        -----
        g'(p) = - 1 / ((p-1)*log(1-p))
        """
        p = self._clean(p)
        return 1.0 / ((p - 1) * (np.log1p(-p)))

    def deriv2(self, p):
        """
        Second derivative of the C-Log-Log link function

        Parameters
        ----------
        p : array_like
            Mean parameters

        Returns
        -------
        g''(p) : ndarray
            The second derivative of the CLogLog link function
        """
        p = self._clean(p)
        fl = np.log1p(-p)
        d2 = -1 / ((1 - p) ** 2 * fl)
        d2 *= 1 + 1 / fl
        return d2

    def inverse_deriv(self, z):
        """
        Derivative of the inverse of the C-Log-Log transform link function

        Parameters
        ----------
        z : array_like
            `z` is usually the linear predictor for a GLM or GEE model.

        Returns
        -------
        g^(-1)'(z) : ndarray
            The derivative of the inverse of the CLogLog link function
        """
        z = _to_float(z)
        return np.exp(z - np.exp(z))


class LogLog(Logit):
    """
    The log-log transform

    LogLog inherits from Logit in order to have access to its _clean method
    for the link and its derivative.

    Notes
    -----
    .. versionchanged:: 0.16.0

       Integer and boolean arguments of ``inverse`` and its derivatives are converted to
       double. Small integer arrays, such as int8 or uint8, gave results in half
       precision, or with values that overflowed or wrapped around. Fits of GLM and GEE
       are not affected.
    """

    def __call__(self, p):
        """
        Log-Log transform link function

        Parameters
        ----------
        p : array_like
            Mean parameters

        Returns
        -------
        z : ndarray
            The LogLog transform of `p`

        Notes
        -----
        g(p) = -log(-log(p))
        """
        p = self._clean(p)
        return -np.log(-np.log(p))

    def inverse(self, z):
        """
        Inverse of Log-Log transform link function

        .. versionchanged:: 0.16.0

           `z` is converted to an array, a list works and a Series gives an
           ndarray.


        Parameters
        ----------
        z : array_like
            `z` is usually the linear predictor for a GLM or GEE model.

        Returns
        -------
        p : ndarray
            Mean parameters

        Notes
        -----
        g^(-1)(`z`) = exp(-exp(-`z`))
        """
        z = array_like(z, "z", dtype=np.floating, mindim=0)
        return np.exp(-np.exp(-z))

    def deriv(self, p):
        """
        Derivative of Log-Log transform link function

        Parameters
        ----------
        p : array_like
            Mean parameters

        Returns
        -------
        g'(p) : ndarray
            The derivative of the LogLog transform link function

        Notes
        -----
        g'(p) = - 1 /(p * log(p))
        """
        p = self._clean(p)
        return -1.0 / (p * (np.log(p)))

    def deriv2(self, p):
        """
        Second derivative of the Log-Log link function

        Parameters
        ----------
        p : array_like
            Mean parameters

        Returns
        -------
        g''(p) : ndarray
            The second derivative of the LogLog link function
        """
        p = self._clean(p)
        d2 = (1 + np.log(p)) / (p * (np.log(p))) ** 2
        return d2

    def inverse_deriv(self, z):
        """
        Derivative of the inverse of the Log-Log transform link function

        .. versionchanged:: 0.16.0

           `z` is converted to an array, a list works and a Series gives an
           ndarray.

        Parameters
        ----------
        z : array_like
            `z` is usually the linear predictor for a GLM or GEE model.

        Returns
        -------
        g^(-1)'(z) : ndarray
            The derivative of the inverse of the LogLog link function
        """
        z = array_like(z, "z", dtype=np.floating, mindim=0)
        return np.exp(-np.exp(-z) - z)

    def inverse_deriv2(self, z):
        """
        Second derivative of the inverse of the Log-Log transform link function

        .. versionchanged:: 0.16.0

           `z` is converted to an array, a list works and a Series gives an
           ndarray.

        Parameters
        ----------
        z : array_like
            `z` is usually the linear predictor for a GLM or GEE model.

        Returns
        -------
        g^(-1)''(z) : ndarray
            The second derivative of the inverse of the LogLog link function
        """
        z = array_like(z, "z", dtype=np.floating, mindim=0)
        return self.inverse_deriv(z) * (np.exp(-z) - 1)


class NegativeBinomial(Link):
    """
    The negative binomial link function

    Parameters
    ----------
    alpha : float, optional
        Alpha is the ancillary parameter of the Negative Binomial link
        function. It is assumed to be nonstochastic.  The default value is 1.
        Permissible values are usually assumed to be in (.01, 2).

    Notes
    -----
    .. versionchanged:: 0.16.0

       Integer and boolean arguments of the link function, ``inverse`` and the
       derivatives are converted to double. Small integer arrays, such as int8 or uint8,
       gave results in half precision, or with values that overflowed or wrapped around.
       Fits of GLM and GEE are not affected.
    """

    def __init__(self, alpha=1.0):
        if np.any(np.asarray(alpha) <= 0):
            raise ValueError(f"alpha must be positive, got {alpha}")
        self.alpha = alpha

    def _clean(self, x):
        return np.clip(x, FLOAT_EPS, np.inf)

    def __call__(self, p):
        """
        Negative Binomial transform link function

        Parameters
        ----------
        p : array_like
            Mean parameters

        Returns
        -------
        z : ndarray
            The negative binomial transform of `p`

        Notes
        -----
        g(p) = log(p/(p + 1/alpha))
        """
        p = self._clean(p)
        return np.log(p / (p + 1 / self.alpha))

    def inverse(self, z):
        """
        Inverse of the negative binomial transform

        .. versionchanged:: 0.16.0

           `z` is converted to an array, a list works and a Series gives an
           ndarray.

        Parameters
        ----------
        z : array_like
            `z` is usually the linear predictor for a GLM or GEE model.

        Returns
        -------
        p : ndarray
            Mean parameters

        Notes
        -----
        g^(-1)(z) = exp(z)/(alpha*(1-exp(z)))
        """
        z = array_like(z, "z", dtype=np.floating, mindim=0)
        return 1 / (self.alpha * np.expm1(-z))

    def deriv(self, p):
        """
        Derivative of the negative binomial transform

        .. versionchanged:: 0.16.0

           `p` is converted to an array, a list works and a Series gives an
           ndarray.

        Parameters
        ----------
        p : array_like
            Mean parameters

        Returns
        -------
        g'(p) : ndarray
            The derivative of the negative binomial transform link function

        Notes
        -----
        g'(p) = 1/(p+alpha*p^2)
        """
        p = array_like(p, "p", dtype=np.floating, mindim=0)
        return 1 / (p + self.alpha * p**2)

    def deriv2(self, p):
        """
        Second derivative of the negative binomial link function.

        .. versionchanged:: 0.16.0

           `p` is converted to an array, a list works and a Series gives an
           ndarray.

        Parameters
        ----------
        p : array_like
            Mean parameters

        Returns
        -------
        g''(p) : ndarray
            The second derivative of the negative binomial transform link
            function

        Notes
        -----
        g''(p) = -(1+2*alpha*p)/(p+alpha*p^2)^2
        """
        p = array_like(p, "p", dtype=np.floating, mindim=0)
        numer = -(1 + 2 * self.alpha * p)
        denom = (p + self.alpha * p**2) ** 2
        return numer / denom

    def inverse_deriv(self, z):
        """
        Derivative of the inverse of the negative binomial transform

        Parameters
        ----------
        z : array_like
            Usually the linear predictor for a GLM or GEE model

        Returns
        -------
        g^(-1)'(z) : ndarray
            The value of the derivative of the inverse of the negative
            binomial link
        """
        z = _to_float(z)
        return np.exp(z) / (self.alpha * np.expm1(z) ** 2)
