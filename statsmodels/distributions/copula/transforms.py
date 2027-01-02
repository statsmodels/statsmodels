""" Transformation Classes as generators for Archimedean copulas


Created on Wed Jan 27 14:33:40 2021

Author: Josef Perktold
License: BSD-3

"""
import warnings

import numpy as np
from scipy.special import expm1, gamma

from statsmodels.tools._validation import array_like
from statsmodels.tools._validation.validation import _to_float
from statsmodels.tools.sm_exceptions import _stacklevel_outside_statsmodels


class Transforms:
    """Base class for transformation (generator) functions of Archimedean
    copulas.

    Subclasses implement ``evaluate`` (the generator function) and
    ``inverse`` (its inverse), and may override ``deriv``, ``deriv2`` and
    the higher order derivatives of the inverse with closed-form
    expressions.
    """

    def __init__(self):
        pass

    def deriv2_inverse(self, phi, args):
        """Second derivative of the inverse transformation function.

        Generic implementation based on the derivatives of the direct
        transformation function evaluated at the inverse.

        Parameters
        ----------
        phi : array_like
            Value(s) at which the derivative is evaluated.
        args : float
            Copula parameter, passed through as the second argument of
            `inverse`, `deriv` and `deriv2`.

        Returns
        -------
        ndarray or float
            Value(s) of the second derivative of the inverse transformation
            function.
        """
        t = self.inverse(phi, args)
        phi_d1 = self.deriv(t, args)
        phi_d2 = self.deriv2(t, args)
        return np.abs(phi_d2 / phi_d1**3)

    def derivk_inverse(self, k, phi, theta):
        """k-th derivative of the inverse transformation function.

        Not implemented in the base class.

        Parameters
        ----------
        k : int
            Order of the derivative.
        phi : array_like
            Value(s) at which the derivative is evaluated.
        theta : array_like
            Copula parameter.
        """
        raise NotImplementedError("not yet implemented")


class TransfFrank(Transforms):
    """Transformation (generator) function of the Frank copula.

    Notes
    -----
    .. versionchanged:: 0.16.0

       An integer `theta` is converted to double. With an int8, uint8 or int16
       `theta` the results could be wrong.
    """

    def evaluate(self, t, theta):
        """Evaluate the Frank copula generator function.

        Parameters
        ----------
        t : array_like
            Value(s) in [0, 1] at which the generator function is
            evaluated.
        theta : float
            Copula dependence parameter.

        Returns
        -------
        ndarray
            Value(s) of the generator function at `t`.
        """
        theta = _to_float(theta)
        t = np.asarray(t)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            val = -np.log(expm1(-theta*t) / expm1(-theta))
        return val

    def inverse(self, phi, theta):
        """Evaluate the inverse of the Frank copula generator function.

        Parameters
        ----------
        phi : array_like
            Value(s) at which the inverse generator function is evaluated.
        theta : float
            Copula dependence parameter.

        Returns
        -------
        ndarray
            Value(s) of the inverse generator function at `phi`.
        """
        theta = _to_float(theta)
        phi = array_like(phi, "phi", dtype=np.floating, mindim=0)
        return -np.log1p(np.exp(-phi) * expm1(-theta)) / theta

    def deriv(self, t, theta):
        t = np.asarray(t)
        tmp = np.exp(-t*theta)
        return theta * tmp/(tmp - 1)

    def deriv2(self, t, theta):
        t = np.asarray(t)
        tmp = np.exp(theta * t)
        d2 = theta**2 * tmp / (tmp - 1)**2
        return d2

    def deriv2_inverse(self, phi, theta):

        theta = _to_float(theta)
        et = np.exp(theta)
        ept = np.exp(phi + theta)
        d2 = (et - 1) * ept / (theta * (ept - et + 1)**2)
        return d2

    def deriv3_inverse(self, phi, theta):
        theta = _to_float(theta)
        et = np.exp(theta)
        ept = np.exp(phi + theta)
        d3 = -(((et - 1) * ept * (ept + et - 1)) /
               (theta * (ept - et + 1)**3))
        return d3

    def deriv4_inverse(self, phi, theta):
        theta = _to_float(theta)
        et = np.exp(theta)
        ept = np.exp(phi + theta)
        p = phi
        b = theta
        d4 = ((et - 1) * ept *
              (-4 * ept + np.exp(2 * (p + b)) + 4 * np.exp(p + 2 * b) -
               2 * et + np.exp(2 * b) + 1)
              ) / (b * (ept - et + 1)**4)

        return d4

    def is_completly_monotonic(self, theta):
        """Check if the Frank generator is completely monotonic.

        .. deprecated:: 0.16.0
           `is_completly_monotonic` is not used by statsmodels and will be
           removed in statsmodels 0.18.0. It has no replacement.

        Parameters
        ----------
        theta : float
            Copula dependence parameter.

        Returns
        -------
        bool
            Whether the generator is completely monotonic for `theta`, which
            is required for Archimedean copulas with more than two
            variables.
        """
        warnings.warn(
            "is_completly_monotonic is deprecated and will be removed in "
            "statsmodels 0.18.0. It has no replacement.",
            FutureWarning,
            stacklevel=_stacklevel_outside_statsmodels(),
        )
        # range of theta for which it is copula for d>2 (more than 2 rvs)
        return theta > 0 & theta < 1


class TransfClayton(Transforms):
    """Transformation (generator) function of the Clayton copula.

    Notes
    -----
    .. versionchanged:: 0.16.0

       An integer `theta` is converted to double. With a uint8 `theta` the
       results could be wrong.
    """

    def evaluate(self, t, theta):
        """Evaluate the Clayton copula generator function.

        Parameters
        ----------
        t : array_like
            Value(s) in [0, 1] at which the generator function is
            evaluated.
        theta : float
            Copula dependence parameter, restricted to > 0.

        Returns
        -------
        ndarray
            Value(s) of the generator function at `t`.
        """
        theta = _to_float(theta)
        return np.power(t, -theta) - 1.

    def inverse(self, phi, theta):
        """Evaluate the inverse of the Clayton copula generator function.

        Parameters
        ----------
        phi : array_like
            Value(s) at which the inverse generator function is evaluated.
        theta : float
            Copula dependence parameter, restricted to > 0.

        Returns
        -------
        ndarray
            Value(s) of the inverse generator function at `phi`.
        """
        phi = array_like(phi, "phi", dtype=None, mindim=0)
        return np.power(1 + phi, -1/theta)

    def deriv(self, t, theta):
        """First derivative of the Clayton generator function.

        Parameters
        ----------
        t : array_like
            Value(s) in (0, 1] at which the derivative is evaluated.
        theta : float
            Copula dependence parameter, restricted to > 0.

        Returns
        -------
        ndarray
            Value(s) of the derivative.
        """
        theta = _to_float(theta)
        return -theta * np.power(t, -theta-1)

    def deriv2(self, t, theta):
        """Second derivative of the Clayton generator function.

        Parameters
        ----------
        t : array_like
            Value(s) in (0, 1] at which the derivative is evaluated.
        theta : float
            Copula dependence parameter, restricted to > 0.

        Returns
        -------
        ndarray
            Value(s) of the derivative.
        """
        theta = _to_float(theta)
        return theta * (theta + 1) * np.power(t, -theta-2)

    def deriv_inverse(self, phi, theta):
        """First derivative of the inverse Clayton generator function.

        Parameters
        ----------
        phi : array_like
            Value(s) at which the derivative is evaluated.
        theta : float
            Copula dependence parameter, restricted to > 0.

        Returns
        -------
        ndarray
            Value(s) of the derivative.
        """
        theta = _to_float(theta)
        return -(1 + phi)**(-(theta + 1) / theta) / theta

    def deriv2_inverse(self, phi, theta):
        """Second derivative of the inverse Clayton generator function.

        Parameters
        ----------
        phi : array_like
            Value(s) at which the derivative is evaluated.
        theta : float
            Copula dependence parameter, restricted to > 0.

        Returns
        -------
        ndarray
            Value(s) of the derivative.
        """
        return ((theta + 1) * (1 + phi)**(-1 / theta - 2)) / theta**2

    def deriv3_inverse(self, phi, theta):
        """Third derivative of the inverse Clayton generator function.

        Parameters
        ----------
        phi : array_like
            Value(s) at which the derivative is evaluated.
        theta : float
            Copula dependence parameter, restricted to > 0.

        Returns
        -------
        ndarray
            Value(s) of the derivative.
        """
        th = theta  # shorthand
        d3 = -((1 + th) * (1 + 2 * th) / th**3 * (1 + phi)**(-1 / th - 3))
        return d3

    def deriv4_inverse(self, phi, theta):
        """Fourth derivative of the inverse Clayton generator function.

        Parameters
        ----------
        phi : array_like
            Value(s) at which the derivative is evaluated.
        theta : float
            Copula dependence parameter, restricted to > 0.

        Returns
        -------
        ndarray
            Value(s) of the derivative.
        """
        th = theta  # shorthand
        d4 = ((1 + th) * (1 + 2 * th) * (1 + 3 * th) / th**4
              ) * (1 + phi)**(-1 / th - 4)
        return d4

    def derivk_inverse(self, k, phi, theta):
        """k-th derivative of the inverse Clayton generator function.

        Parameters
        ----------
        k : int
            Order of the derivative, k >= 0.
        phi : array_like
            Value(s) at which the derivative is evaluated.
        theta : float
            Copula dependence parameter, restricted to > 0.

        Returns
        -------
        ndarray
            Value(s) of the k-th derivative.
        """
        thi = 1 / theta  # shorthand
        d4 = (-1)**k * gamma(k + thi) / gamma(thi) * (1 + phi)**(-(k + thi))
        return d4

    def is_completly_monotonic(self, theta):
        """Check if the Clayton generator is completely monotonic.

        .. deprecated:: 0.16.0
           `is_completly_monotonic` is not used by statsmodels and will be
           removed in statsmodels 0.18.0. It has no replacement.

        Parameters
        ----------
        theta : float
            Copula dependence parameter.

        Returns
        -------
        bool
            Whether the generator is completely monotonic for `theta`, which
            is required for Archimedean copulas with more than two
            variables.
        """
        warnings.warn(
            "is_completly_monotonic is deprecated and will be removed in "
            "statsmodels 0.18.0. It has no replacement.",
            FutureWarning,
            stacklevel=_stacklevel_outside_statsmodels(),
        )
        return theta > 0


class TransfGumbel(Transforms):
    """Transformation (generator) function of the Gumbel copula.

    Requires theta >= 1.

    Notes
    -----
    .. versionchanged:: 0.16.0

       An integer `theta` is converted to double. With a uint8 `theta` the
       results could be wrong.
    """

    def evaluate(self, t, theta):
        """Evaluate the Gumbel copula generator function.

        Parameters
        ----------
        t : array_like
            Value(s) in [0, 1] at which the generator function is
            evaluated.
        theta : float
            Copula dependence parameter, restricted to >= 1.

        Returns
        -------
        ndarray
            Value(s) of the generator function at `t`.
        """
        return np.power(-np.log(t), theta)

    def inverse(self, phi, theta):
        """Evaluate the inverse of the Gumbel copula generator function.

        Parameters
        ----------
        phi : array_like
            Value(s) at which the inverse generator function is evaluated.
        theta : float
            Copula dependence parameter, restricted to >= 1.

        Returns
        -------
        ndarray
            Value(s) of the inverse generator function at `phi`.
        """
        return np.exp(-np.power(phi, 1. / theta))

    def deriv(self, t, theta):
        theta = _to_float(theta)
        return - theta * (-np.log(t))**(theta - 1) / t

    def deriv2(self, t, theta):
        tmp1 = -np.log(t)
        d2 = theta * tmp1**(theta - 2) * (theta - 1 + tmp1) / t**2

        return d2

    def deriv2_inverse(self, phi, theta):
        th = theta  # shorthand
        d2 = (phi**(2 / th) + (th - 1) * phi**(1 / th)) / (phi**2 * th**2)
        d2 *= np.exp(-phi**(1 / th))
        return d2

    def deriv3_inverse(self, phi, theta):
        theta = _to_float(theta)
        p = phi  # shorthand
        b = theta
        d3 = (-p**(3 / b) + (3 - 3 * b) * p**(2 / b) +
              ((3 - 2 * b) * b - 1) * p**(1 / b)
              ) / (p * b)**3
        d3 *= np.exp(-p**(1 / b))
        return d3

    def deriv4_inverse(self, phi, theta):
        p = phi  # shorthand
        b = theta
        d4 = ((6 * b**3 - 11 * b**2 + 6. * b - 1) * p**(1 / b) +
              (11 * b**2 - 18 * b + 7) * p**(2 / b) +
              (6 * (b - 1)) * p**(3 / b) +
              p**(4 / b)
              ) / (p * b)**4

        d4 *= np.exp(-p**(1 / b))
        return d4

    def is_completly_monotonic(self, theta):
        """Check if the Gumbel generator is completely monotonic.

        .. deprecated:: 0.16.0
           `is_completly_monotonic` is not used by statsmodels and will be
           removed in statsmodels 0.18.0. It has no replacement.

        Parameters
        ----------
        theta : float
            Copula dependence parameter.

        Returns
        -------
        bool
            Whether the generator is completely monotonic for `theta`, which
            is required for Archimedean copulas with more than two
            variables.
        """
        warnings.warn(
            "is_completly_monotonic is deprecated and will be removed in "
            "statsmodels 0.18.0. It has no replacement.",
            FutureWarning,
            stacklevel=_stacklevel_outside_statsmodels(),
        )
        return theta > 1


class TransfIndep(Transforms):
    """Transformation (generator) function of the independence copula.
    """

    def evaluate(self, t, *args):
        """Evaluate the independence copula generator function.

        Parameters
        ----------
        t : array_like
            Value(s) in [0, 1] at which the generator function is
            evaluated.
        *args
            Not used. Present for a consistent interface across
            transforms.

        Returns
        -------
        ndarray
            Value(s) of the generator function at `t`.
        """
        t = np.asarray(t)
        return -np.log(t)

    def inverse(self, phi, *args):
        """Evaluate the inverse of the independence copula generator
        function.

        Parameters
        ----------
        phi : array_like
            Value(s) at which the inverse generator function is evaluated.
        *args
            Not used. Present for a consistent interface across
            transforms.

        Returns
        -------
        ndarray
            Value(s) of the inverse generator function at `phi`.
        """
        phi = array_like(phi, "phi", dtype=np.floating, mindim=0)
        return np.exp(-phi)

    def deriv(self, t, *args):
        t = np.asarray(t)
        return - 1./t

    def deriv2(self, t, *args):
        t = np.asarray(t)
        return 1. / t**2

    def deriv2_inverse(self, phi, *args):
        phi = array_like(phi, "phi", dtype=np.floating, mindim=0)
        return np.exp(-phi)

    def deriv3_inverse(self, phi, *args):
        phi = array_like(phi, "phi", dtype=np.floating, mindim=0)
        return -np.exp(-phi)

    def deriv4_inverse(self, phi, *args):
        phi = array_like(phi, "phi", dtype=np.floating, mindim=0)
        return np.exp(-phi)
