import warnings

import numpy as np

from statsmodels.tools._validation import (
    array_like,
    float_like,
    int_like,
    is_float_like,
)
from statsmodels.tools.sm_exceptions import _stacklevel_outside_statsmodels

from . import _tables


def _use_single_element(value, name):
    """
    The number in an array with one element, with a FutureWarning

    statsmodels 0.15 used such an array as its number for constants that have
    to be a scalar. Other values are returned unchanged.
    """
    if not (
        isinstance(value, np.ndarray)
        and value.ndim > 0
        and value.size == 1
        and value.dtype.kind in "iuf"
    ):
        return value
    warnings.warn(
        f"An array with one element as {name} is deprecated and will raise a "
        f"TypeError in statsmodels 0.18. Its element is used. Pass {name} as "
        "a float.",
        FutureWarning,
        stacklevel=_stacklevel_outside_statsmodels(),
    )
    return value.item()


def _check_positive(value, name, scalar=False):
    """
    Check that a tuning constant is a positive real number

    Array valued tuning constants are allowed unless `scalar` is True, and
    every element has to be positive. ``nan`` is rejected, ``inf`` is
    allowed.

    Parameters
    ----------
    value : float or array_like
        The tuning constant to check.
    name : str
        Name of the constant, used in the error messages.
    scalar : bool, optional
        If True, then only a scalar is accepted.

    Returns
    -------
    float or ndarray
        The constant as a float, or as an array. An integer array is
        converted to double, a floating point array is returned unchanged.

    Raises
    ------
    TypeError
        If `value` is not a real number, or not an array of real numbers
        (for example None, a string, a bool or a complex number), or if an
        array is given and `scalar` is True.
    ValueError
        If `value` is not positive, or is nan, or is an empty array. The
        message names the offending elements of an array.
    """
    if scalar or not (isinstance(value, np.ndarray) or np.ndim(value) > 0):
        out = float_like(value, name, strict=True)
        if not out > 0:
            raise ValueError(f"{name} must be positive, got {value}")
        return out

    arr = array_like(value, name, dtype=None)
    dtype = arr.dtype
    # statsmodels 0.15 used bool and object arrays of numbers as numbers
    if isinstance(value, np.ndarray) and (
        dtype.kind == "b" or (dtype.kind == "O" and all(map(is_float_like, arr.flat)))
    ):
        arr = arr.astype(np.double)
    if arr.dtype.kind not in "iuf":
        raise TypeError(
            f"{name} must be array_like of real numbers, got dtype {dtype}"
        )
    if arr.size == 0:
        raise ValueError(f"{name} must not be empty")
    bad = ~(arr > 0)
    if bad.any():
        idx = np.argwhere(bad)
        shown = ", ".join(
            f"{name}[{', '.join(str(i) for i in ix)}]={arr[tuple(ix)]}"
            for ix in idx[:5]
        )
        more = ", ..." if len(idx) > 5 else ""
        raise ValueError(
            f"{name} must be positive, got non-positive or nan elements: "
            f"{shown}{more}"
        )
    if dtype.kind in "bO":
        warnings.warn(
            f"An array of dtype {dtype} as {name} is deprecated and will raise "
            "a TypeError in statsmodels 0.18. It is converted to double. Pass "
            "an array of floats.",
            FutureWarning,
            stacklevel=_stacklevel_outside_statsmodels(),
        )
    # small integer types overflow or wrap around in the norms
    return arr if arr.dtype.kind == "f" else arr.astype(np.double)


def _check_positive_even_int(value, name):
    """
    Check that a constant is a positive, even integer

    Parameters
    ----------
    value : int
        The constant to check. It is not converted or modified.
    name : str
        Name of the constant, used in the error messages.

    Raises
    ------
    TypeError
        If `value` is not integer valued, for example None, a string, a bool
        or a non-integer float.
    ValueError
        If `value` is not positive or is odd.
    """
    k = int_like(value, name)
    if k <= 0 or k % 2 != 0:
        raise ValueError(f"{name} must be a positive even integer, got {value}")


def _check_unit_interval(value, name):
    """
    Check that a scalar is strictly between zero and one

    Parameters
    ----------
    value : float
        The constant to check. It is not converted or modified.
    name : str
        Name of the constant, used in the error messages.

    Raises
    ------
    TypeError
        If `value` is not a real scalar, for example None, a string, a bool
        or a complex number.
    ValueError
        If `value` is not in the open interval (0, 1), or is nan.
    """
    if not 0 < float_like(value, name, strict=True) < 1:
        raise ValueError(f"{name} must be between 0 and 1, got {value}")


def _use_positive_c(c):
    """
    Replace a negative `c` of `StudentT` by -c, with a FutureWarning

    StudentT depends on `c` only through ``c**2``. Other values are returned
    unchanged.
    """
    if not (is_float_like(c) and -np.inf < c < 0):
        return c
    positive = -float(c)
    warnings.warn(
        "A negative c is deprecated and will raise a ValueError in statsmodels "
        f"0.18. StudentT depends on c only through c**2 and c={positive} is "
        f"used. Pass c={positive} instead.",
        FutureWarning,
        stacklevel=_stacklevel_outside_statsmodels(),
    )
    return positive


def _check_hampel(a, b, c):
    """
    Check the tuning constants of `Hampel`

    The constants have to be scalars with ``0 < a <= b <= c``. Ties are
    allowed. ``inf`` is allowed.

    Parameters
    ----------
    a, b, c : float
        The tuning constants of :class:`Hampel`.

    Returns
    -------
    tuple of float
        The constants `a`, `b` and `c` as float.

    Raises
    ------
    TypeError
        If a constant is not a real scalar, for example None, a string, a
        bool, a complex number or an array.
    ValueError
        If the constants are not ordered or not positive, or one is nan.
    """
    a, b, c = map(_use_single_element, (a, b, c), "abc")
    a_ = float_like(a, "a", strict=True)
    b_ = float_like(b, "b", strict=True)
    c_ = float_like(c, "c", strict=True)
    if not 0 < a_ <= b_ <= c_:
        raise ValueError(
            f"tuning constants must satisfy 0 < a <= b <= c, "
            f"got a={a}, b={b}, c={c}"
        )
    return a_, b_, c_


class RobustNorm:
    """
    The parent class for the norms used for robust regression

    Lays out the methods expected of the robust norms to be used
    by statsmodels.RLM.

    See Also
    --------
    statsmodels.robust.robust_linear_model.RLM

    Notes
    -----
    Currently only M-estimators are available.

    References
    ----------
    PJ Huber.  'Robust Statistics' John Wiley and Sons, Inc., New York, 1981.

    DC Montgomery, EA Peck. 'Introduction to Linear Regression Analysis',
        John Wiley and Sons, Inc., New York, 2001.

    R Venables, B Ripley. 'Modern Applied Statistics in S'
        Springer, New York, 2002.
    """

    continuous = 1

    def __repr__(self):
        return self.__class__.__name__

    def rho(self, z):
        """
        The robust criterion estimator function

        Abstract method:

        -2 loglike used in M-estimator

        Parameters
        ----------
        z : array_like
            1d array

        Returns
        -------
        ndarray
            The value of the robust criterion function.
        """
        raise NotImplementedError

    def psi(self, z):
        """
        Derivative of rho.  Sometimes referred to as the influence function

        Abstract method:

        psi = rho'

        Parameters
        ----------
        z : array_like
            1d array

        Returns
        -------
        ndarray
            The value of the psi function.
        """
        raise NotImplementedError

    def weights(self, z):
        """
        Return the value of psi(z) / z

        Abstract method:

        psi(z) / z

        Parameters
        ----------
        z : array_like
            1d array

        Returns
        -------
        ndarray
            The value of the weighting function.
        """
        raise NotImplementedError

    def psi_deriv(self, z):
        """
        Derivative of psi.  Used to obtain robust covariance matrix

        See statsmodels.robust.robust_linear_model.RLM for more information.

        Abstract method:

        psi_derive = psi'

        Parameters
        ----------
        z : array_like
            1d array

        Returns
        -------
        ndarray
            The value of the derivative of the psi function.
        """
        raise NotImplementedError

    def __call__(self, z):
        """
        Return the value of estimator rho applied to an input

        Parameters
        ----------
        z : array_like
            1d array

        Returns
        -------
        ndarray
            The value of the robust criterion function.
        """
        return self.rho(z)


class LeastSquares(RobustNorm):
    """
    Least squares rho for M-estimation and its derived functions

    See Also
    --------
    statsmodels.robust.norms.RobustNorm
    """

    continuous = 2
    redescending = "not"

    def max_rho(self):
        """
        The maximum of the rho function

        Returns
        -------
        float
            ``np.inf``, the rho function is unbounded.
        """
        return np.inf

    def rho(self, z):
        r"""
        The robust criterion function for the least squares estimator

        Parameters
        ----------
        z : array_like
            1d array

        Returns
        -------
        rho : ndarray
            The value of the robust criterion function.

            .. math::

                \rho(z) = \frac{z^2}{2}
        """
        z = array_like(z, "z", dtype=np.floating, mindim=0)
        return z**2 * 0.5

    def psi(self, z):
        r"""
        The psi function for the least squares estimator

        The analytic derivative of rho.

        Parameters
        ----------
        z : array_like
            1d array

        Returns
        -------
        psi : ndarray
            The value of the psi function.

            .. math::

                \psi(z) = z
        """

        return np.asarray(z)[()]

    def weights(self, z):
        r"""
        The least squares estimator weighting function for the IRLS algorithm

        The psi function scaled by the input z.

        Parameters
        ----------
        z : array_like
            1d array

        Returns
        -------
        weights : ndarray
            The value of the weighting function.

            .. math::

                w(z) = 1
        """

        z = np.asarray(z)
        return np.ones(z.shape, np.float64)[()]

    def psi_deriv(self, z):
        r"""
        The derivative of the least squares psi function

        Parameters
        ----------
        z : array_like
            1d array

        Returns
        -------
        psi_deriv : ndarray
            The value of the derivative of the psi function.

            .. math::

                \psi'(z) = 1

        Notes
        -----
        Used to estimate the robust covariance matrix.
        """
        z = np.asarray(z)
        return np.ones(z.shape, np.float64)[()]


class HuberT(RobustNorm):
    """
    Huber's T for M estimation

    Parameters
    ----------
    t : float or array_like, optional
        The tuning constant for Huber's t function. It has to be positive.
        An array is used element-wise, broadcast with the argument of the
        methods. The default value is 1.345.

    Raises
    ------
    TypeError
        If `t` is not a real number or an array of real numbers.
    ValueError
        If `t` or any element of `t` is not positive, or is nan.

    See Also
    --------
    statsmodels.robust.norms.RobustNorm

    Notes
    -----
    .. versionchanged:: 0.16.0

       The tuning constant is validated. Zero, negative and nan values raise
       a ``ValueError`` instead of creating a degenerate norm.

       The tuning constant is stored as a float, and an integer array as a
       double array, so that a NumPy integer constant gives the results of the
       same float constant.

    .. deprecated:: 0.16.0

       A bool, or a bool or object array of numbers, as `t` warns and
       is converted to float. It will raise a ``TypeError`` in statsmodels 0.18.

    The tuning constant is validated when the norm is created and in
    ``_set_tuning_param``. Plain attribute assignment after construction,
    ``norm.t = value``, is not validated.
    """

    continuous = 1
    redescending = "not"

    def __init__(self, t=1.345):
        self.t = _check_positive(t, "t")

    def _set_tuning_param(self, c, inplace=False):
        """
        Set and change the tuning parameter of the Norm

        Parameters
        ----------
        c : float
            The new value for the tuning parameter `t`.
        inplace : bool, optional
            If True, modify this instance in place and return it. If
            False, return a new instance with the new tuning parameter.
            The default is False.

        Returns
        -------
        RobustNorm
            The norm instance with the new tuning parameter.

        Warnings
        --------
        This needs to wipe cached attributes that depend on the parameter.
        """
        if inplace:
            self.t = _check_positive(c, "t")
            return self
        else:
            return self.__class__(t=c)

    def max_rho(self):
        """
        The maximum of the rho function

        Returns
        -------
        float
            ``np.inf``, the rho function is unbounded.
        """
        return np.inf

    def _subset(self, z):
        """
        Huber's T is defined piecewise over the range of z

        Parameters
        ----------
        z : array_like
            1d array

        Returns
        -------
        ndarray
            Boolean array indicating which elements of `z` fall in the
            quadratic (rather than linear) region of rho.
        """
        z = np.asarray(z)
        return np.less_equal(np.abs(z), self.t)

    def rho(self, z):
        r"""
        The robust criterion function for Huber's t estimator

        Parameters
        ----------
        z : array_like
            1d array

        Returns
        -------
        rho : ndarray
            The value of the robust criterion function.

            .. math::

                \rho(z) = \begin{cases}
                              \frac{z^2}{2} & \text{if } \lvert z \rvert \le t \\
                              \lvert z \rvert t - \frac{t^2}{2} & \text{if } \lvert z \rvert > t
                          \end{cases}
        """
        z = np.asarray(z)
        test = self._subset(z)
        return (test * 0.5 * z**2 +
                (1 - test) * (np.abs(z) * self.t - 0.5 * self.t**2))

    def psi(self, z):
        r"""
        The psi function for Huber's t estimator

        The analytic derivative of rho.

        Parameters
        ----------
        z : array_like
            1d array

        Returns
        -------
        psi : ndarray
            The value of the psi function.

            .. math::

                \psi(z) = \begin{cases}
                              z & \text{if } \lvert z \rvert \le t \\
                              \text{sign}(z) \cdot t & \text{if } \lvert z \rvert > t
                          \end{cases}
        """
        z = np.asarray(z)
        test = self._subset(z)
        return test * z + (1 - test) * self.t * np.sign(z)

    def weights(self, z):
        r"""
        Huber's t weighting function for the IRLS algorithm

        The psi function scaled by z.

        Parameters
        ----------
        z : array_like
            1d array

        Returns
        -------
        weights : ndarray
            The value of the weighting function.

            .. math::

                \text{weights}(z) = \begin{cases}
                                        1 & \text{if } \lvert z \rvert \le t \\
                                        \frac{t}{\lvert z \rvert} & \text{if } \lvert z \rvert > t
                                    \end{cases}
        """
        z_isscalar = np.isscalar(z)
        z = np.atleast_1d(z)

        test = self._subset(z)
        absz = np.abs(z)
        absz[test] = 1.0
        v = test + (1 - test) * self.t / absz

        if z_isscalar:
            v = v[0]
        return v

    def psi_deriv(self, z):
        """
        Derivative of the Huber T psi function.

        Parameters
        ----------
        z : array_like
            Input residual values.

        Returns
        -------
        ndarray
            The value of the derivative of the psi function. Indicator values
            equal to 1 when ``|z| <= t`` and 0 otherwise.

        Notes
        -----
        Used when computing the robust covariance matrix in robust linear models.

        .. versionchanged:: 0.16.0

           `z` is converted to an array, a list works and a Series gives an
           ndarray.
        """
        z = array_like(z, "z", dtype=None, mindim=0)
        return np.less_equal(np.abs(z), self.t).astype(float)


class RamsayE(RobustNorm):
    """
    Ramsay's Ea for M estimation

    Parameters
    ----------
    a : float, optional
        The tuning constant for Ramsay's Ea function. It has to be positive.
        The default value is 0.3.

    Raises
    ------
    TypeError
        If `a` is not a real number.
    ValueError
        If `a` is not positive, or is nan.

    See Also
    --------
    statsmodels.robust.norms.RobustNorm

    Notes
    -----
    .. versionchanged:: 0.16.0

       The tuning constant is validated. Zero, negative and nan values raise
       a ``ValueError`` instead of creating a degenerate norm.

       The tuning constant is stored as a float, and an integer array as a
       double array, so that a NumPy integer constant gives the results of the
       same float constant. With a uint8 `a`, the results were wrong.

    .. deprecated:: 0.16.0

       A bool, or a bool or object array of numbers, as `a` warns and
       is converted to float. It will raise a ``TypeError`` in statsmodels 0.18.

    The tuning constant is validated when the norm is created and in
    ``_set_tuning_param``. Plain attribute assignment after construction,
    ``norm.a = value``, is not validated.
    """

    continuous = 2
    redescending = "soft"

    def __init__(self, a=.3):
        self.a = _check_positive(a, "a")

    def _set_tuning_param(self, c, inplace=False):
        """
        Set and change the tuning parameter of the Norm

        Parameters
        ----------
        c : float
            The new value for the tuning parameter `a`.
        inplace : bool, optional
            If True, modify this instance in place and return it. If
            False, return a new instance with the new tuning parameter.
            The default is False.

        Returns
        -------
        RobustNorm
            The norm instance with the new tuning parameter.

        Warnings
        --------
        This needs to wipe cached attributes that depend on the parameter.
        """
        if inplace:
            self.a = _check_positive(c, "a")
            return self
        else:
            return self.__class__(a=c)

    def max_rho(self):
        """
        The maximum of the rho function

        Returns
        -------
        float
            ``np.inf``, the rho function is unbounded.
        """
        return np.inf

    def rho(self, z):
        r"""
        The robust criterion function for Ramsay's Ea

        Parameters
        ----------
        z : array_like
            1d array

        Returns
        -------
        rho : ndarray
            The value of the robust criterion function.

            .. math::

                \rho(z) = a^{-2} \cdot (1 - \exp(-a \lvert z \rvert ) \cdot (1 + a \lvert z \rvert))
        """
        z = np.asarray(z)
        return (1 - np.exp(-self.a * np.abs(z)) *
                (1 + self.a * np.abs(z))) / self.a**2

    def psi(self, z):
        r"""
        The psi function for Ramsay's Ea estimator

        The analytic derivative of rho.

        Parameters
        ----------
        z : array_like
            1d array

        Returns
        -------
        psi : ndarray
            The value of the psi function.

            .. math::

                \psi(z) = z \cdot \exp(-a \cdot \lvert z \rvert)
        """
        z = np.asarray(z)
        return z * np.exp(-self.a * np.abs(z))

    def weights(self, z):
        r"""
        Ramsay's Ea weighting function for the IRLS algorithm

        The psi function scaled by z.

        Parameters
        ----------
        z : array_like
            1d array

        Returns
        -------
        weights : ndarray
            The value of the weighting function.

            .. math::

                \text{weights}(z) = \exp(-a \cdot \lvert z \rvert)
        """

        z = np.asarray(z)
        return np.exp(-self.a * np.abs(z))

    def psi_deriv(self, z):
        """
        The derivative of Ramsay's Ea psi function

        Parameters
        ----------
        z : array_like
            1d array

        Returns
        -------
        ndarray
            The value of the derivative of the psi function.

        Notes
        -----
        Used to estimate the robust covariance matrix.

        .. versionchanged:: 0.16.0

           `z` is converted to an array, a list works and a Series gives an
           ndarray.
        """
        z = array_like(z, "z", dtype=None, mindim=0)
        a = self.a
        x = np.exp(-a * np.abs(z))
        dx = -a * x * np.sign(z)
        y = z
        dy = 1
        return x * dy + y * dx


class AndrewWave(RobustNorm):
    """
    Andrew's wave for M estimation

    Parameters
    ----------
    a : float or array_like, optional
        The tuning constant for Andrew's Wave function. It has to be
        positive. An array is used element-wise, broadcast with the argument
        of the methods. The default value is 1.339.

    Raises
    ------
    TypeError
        If `a` is not a real number or an array of real numbers.
    ValueError
        If `a` or any element of `a` is not positive, or is nan.

    See Also
    --------
    statsmodels.robust.norms.RobustNorm

    Notes
    -----
    .. versionchanged:: 0.16.0

       The tuning constant is validated. Zero, negative and nan values raise
       a ``ValueError`` instead of creating a degenerate norm.

       The tuning constant is stored as a float, and an integer array as a
       double array, so that a NumPy integer constant gives the results of the
       same float constant.

    .. deprecated:: 0.16.0

       A bool, or a bool or object array of numbers, as `a` warns and
       is converted to float. It will raise a ``TypeError`` in statsmodels 0.18.

    The tuning constant is validated when the norm is created and in
    ``_set_tuning_param``. Plain attribute assignment after construction,
    ``norm.a = value``, is not validated.
    """

    continuous = 1
    redescending = "hard"

    def __init__(self, a=1.339):
        self.a = _check_positive(a, "a")

    def _set_tuning_param(self, c, inplace=False):
        """
        Set and change the tuning parameter of the Norm

        Parameters
        ----------
        c : float
            The new value for the tuning parameter `a`.
        inplace : bool, optional
            If True, modify this instance in place and return it. If
            False, return a new instance with the new tuning parameter.
            The default is False.

        Returns
        -------
        RobustNorm
            The norm instance with the new tuning parameter.

        Warnings
        --------
        This needs to wipe cached attributes that depend on the parameter.
        """
        if inplace:
            self.a = _check_positive(c, "a")
            return self
        else:
            return self.__class__(a=c)

    def max_rho(self):
        """
        The maximum of the rho function

        Returns
        -------
        float or ndarray
            ``2 * a**2``, the value of rho for ``|z| > a * pi``. An array if
            the tuning constant `a` is an array.
        """
        return 2 * self.a**2

    def _subset(self, z):
        """
        Andrew's wave is defined piecewise over the range of z

        Parameters
        ----------
        z : array_like
            1d array

        Returns
        -------
        ndarray
            Boolean array indicating which elements of `z` fall in the
            nonzero region of psi.
        """
        z = np.asarray(z)
        return np.less_equal(np.abs(z), self.a * np.pi)

    def rho(self, z):
        r"""
        The robust criterion function for Andrew's wave

        Parameters
        ----------
        z : array_like
            1d array

        Returns
        -------
        rho : ndarray
            The value of the robust criterion function.

            .. math::

                \rho(z) = \begin{cases}
                              a^2 \cdot (1 - \cos(\frac{z}{a})) & \text{if } \lvert z \rvert \le a\pi \\
                              2a^2 & \text{if } \lvert z \rvert > a\pi
                          \end{cases}
        """

        a = self.a
        z = np.asarray(z)
        test = self._subset(z)
        return (test * a**2 * (1 - np.cos(z / a)) +
                (1 - test) * a**2 * 2)

    def psi(self, z):
        r"""
        The psi function for Andrew's wave

        The analytic derivative of rho.

        Parameters
        ----------
        z : array_like
            1d array

        Returns
        -------
        psi : ndarray
            The value of the psi function.

            .. math::

                \psi(z) = \begin{cases}
                              a \cdot \sin(\frac{z}{a}) & \text{if } \lvert z \rvert \le a\pi \\
                              0 & \text{if } \lvert z \rvert > a\pi
                          \end{cases}
        """

        a = self.a
        z = np.asarray(z)
        test = self._subset(z)
        return test * a * np.sin(z / a)

    def weights(self, z):
        r"""
        Andrew's wave weighting function for the IRLS algorithm

        The psi function scaled by z.

        Parameters
        ----------
        z : array_like
            1d array

        Returns
        -------
        weights : ndarray
            The value of the weighting function.

            .. math::

                \text{weights}(z) = \begin{cases}
                                        \frac{a}{z} \cdot \sin(\frac{z}{a}) & \text{if } \lvert z \rvert \le a\pi \\
                                        0 & \text{if } \lvert z \rvert > a\pi
                                    \end{cases}
        """
        a = self.a
        z = np.asarray(z)
        test = self._subset(z)
        ratio = z / a
        small = np.abs(ratio) < np.finfo(np.double).eps
        if np.any(small):
            weights = np.ones_like(ratio)
            large = ~small
            ratio = ratio[large]
            weights[large] = test[large] * np.sin(ratio) / ratio
        else:
            weights = test * np.sin(ratio) / ratio
        return weights

    def psi_deriv(self, z):
        """
        The derivative of Andrew's wave psi function

        Parameters
        ----------
        z : array_like
            1d array

        Returns
        -------
        ndarray
            The value of the derivative of the psi function.

        Notes
        -----
        Used to estimate the robust covariance matrix.

        .. versionchanged:: 0.16.0

           `z` is converted to an array, a list works and a Series gives an
           ndarray.
        """
        z = array_like(z, "z", dtype=None, mindim=0)
        test = self._subset(z)
        return test * np.cos(z / self.a)


class TrimmedMean(RobustNorm):
    """
    Trimmed mean function for M-estimation

    Parameters
    ----------
    c : float, optional
        The tuning constant for the trimmed mean function. It has to be
        positive. The default value is 2.0.

    Raises
    ------
    TypeError
        If `c` is not a real number.
    ValueError
        If `c` is not positive, or is nan.

    See Also
    --------
    statsmodels.robust.norms.RobustNorm

    Notes
    -----
    .. versionchanged:: 0.16.0

       The tuning constant is validated. Zero, negative and nan values raise
       a ``ValueError`` instead of creating a degenerate norm.

       The tuning constant is stored as a float, and an integer array as a
       double array, so that a NumPy integer constant gives the results of the
       same float constant.

    .. deprecated:: 0.16.0

       A bool, or a bool or object array of numbers, as `c` warns and
       is converted to float. It will raise a ``TypeError`` in statsmodels 0.18.

    The tuning constant is validated when the norm is created and in
    ``_set_tuning_param``. Plain attribute assignment after construction,
    ``norm.c = value``, is not validated.
    """

    continuous = 0
    redescending = "hard"

    def __init__(self, c=2.):
        self.c = _check_positive(c, "c")

    def _set_tuning_param(self, c, inplace=False):
        """
        Set and change the tuning parameter of the Norm

        Parameters
        ----------
        c : float
            The new value for the tuning parameter `c`.
        inplace : bool, optional
            If True, modify this instance in place and return it. If
            False, return a new instance with the new tuning parameter.
            The default is False.

        Returns
        -------
        RobustNorm
            The norm instance with the new tuning parameter.

        Warnings
        --------
        This needs to wipe cached attributes that depend on the parameter.
        """
        if inplace:
            self.c = _check_positive(c, "c")
            return self
        else:
            return self.__class__(c=c)

    def max_rho(self):
        """
        The maximum of the rho function

        Returns
        -------
        float
            The value of rho at the tuning constant `c`, which rho keeps for
            ``|z| > c``.
        """
        return self.rho(self.c)

    def _subset(self, z):
        """
        Least trimmed mean is defined piecewise over the range of z

        Parameters
        ----------
        z : array_like
            1d array

        Returns
        -------
        ndarray
            Boolean array indicating which elements of `z` fall in the
            quadratic (rather than constant) region of rho.
        """

        z = np.asarray(z)
        return np.less_equal(np.abs(z), self.c)

    def rho(self, z):
        r"""
        The robust criterion function for least trimmed mean

        Parameters
        ----------
        z : array_like
            1d array

        Returns
        -------
        rho : ndarray
            The value of the robust criterion function.

            .. math::

                \rho(z) = \begin{cases}
                              \frac{z^2}{2} & \text{if } \lvert z \rvert \le c \\
                              \frac{c^2}{2} & \text{if } \lvert z \rvert > c
                          \end{cases}
        """

        z = np.asarray(z)
        test = self._subset(z)
        return test * z**2 * 0.5 + (1 - test) * self.c**2 * 0.5

    def psi(self, z):
        r"""
        The psi function for least trimmed mean

        The analytic derivative of rho.

        Parameters
        ----------
        z : array_like
            1d array

        Returns
        -------
        psi : ndarray
            The value of the psi function.

            .. math::

                \psi(z) = \begin{cases}
                              z & \text{if } \lvert z \rvert \le c \\
                              0 & \text{if } \lvert z \rvert > c
                          \end{cases}
        """
        z = np.asarray(z)
        test = self._subset(z)
        return test * z

    def weights(self, z):
        r"""
        Least trimmed mean weighting function for the IRLS algorithm

        The psi function scaled by z.

        Parameters
        ----------
        z : array_like
            1d array

        Returns
        -------
        weights : ndarray
            The value of the weighting function, as a boolean array.

            .. math::

                \text{weights}(z) = \begin{cases}
                                        1 & \text{if } \lvert z \rvert \le c \\
                                        0 & \text{if } \lvert z \rvert > c
                                    \end{cases}
        """
        z = np.asarray(z)
        test = self._subset(z)
        return test

    def psi_deriv(self, z):
        """
        The derivative of least trimmed mean psi function

        Parameters
        ----------
        z : array_like
            1d array

        Returns
        -------
        ndarray
            The value of the derivative of the psi function, as a boolean
            array. The jumps of psi at -c and c are not included.

        Notes
        -----
        Used to estimate the robust covariance matrix. ``RLMResults`` adds a
        term for the two jumps of psi to it.
        """
        test = self._subset(z)
        return test


class Hampel(RobustNorm):
    """
    Hampel function for M-estimation

    Parameters
    ----------
    a, b, c : float, optional
        The tuning constants for Hampel's function. They have to be scalars
        that satisfy ``0 < a <= b <= c``, equal values are allowed. The
        default values are a, b, c = 2, 4, 8.

    Raises
    ------
    TypeError
        If `a`, `b` or `c` is not a real scalar. Arrays are not accepted.
    ValueError
        If the constants do not satisfy ``0 < a <= b <= c``, or if one of
        them is nan.

    See Also
    --------
    statsmodels.robust.norms.RobustNorm

    Notes
    -----
    .. versionchanged:: 0.16.0

       The tuning constants are validated. Constants that are not positive
       or not ordered, and nan values, raise a ``ValueError`` instead of
       creating a degenerate norm. Array valued constants raise a
       ``TypeError``, they never worked in the methods of the norm.

       The tuning constants are stored as float, so that NumPy integer
       constants give the results of the same float constants.

    .. deprecated:: 0.16.0

       An array with one element warns and its element is used. It will raise
       a ``TypeError`` in statsmodels 0.18.

    The tuning constants are validated when the norm is created and in
    ``_set_tuning_param``. Plain attribute assignment after construction,
    for example ``norm.c = value``, is not validated.
    """

    continuous = 1
    redescending = "hard"

    def __init__(self, a=2., b=4., c=8.):
        self.a, self.b, self.c = _check_hampel(a, b, c)

    def _set_tuning_param(self, c, inplace=False):
        """
        Set and change the tuning parameter of the Norm

        The tuning constants `a` and `b` are re-derived from `c` as
        ``a = c / 4`` and ``b = c / 2``.

        Parameters
        ----------
        c : float
            The new value for the tuning parameter `c`.
        inplace : bool, optional
            If True, modify this instance in place and return it. If
            False, return a new instance with the new tuning parameters.
            The default is False.

        Returns
        -------
        RobustNorm
            The norm instance with the new tuning parameters.

        Warnings
        --------
        This needs to wipe cached attributes that depend on the parameter.
        """
        # check c first, so that the error refers to the value that was passed
        c = _check_positive(_use_single_element(c, "c"), "c", scalar=True)
        a = c / 4
        b = c / 2
        if inplace:
            self.c = c
            self.a = a
            self.b = b
            return self
        else:
            return self.__class__(a=a, b=b, c=c)

    def max_rho(self):
        """
        The maximum of the rho function

        Returns
        -------
        float
            The value of rho at the tuning constant `c`, which rho keeps for
            ``|z| > c``.
        """
        return self.rho(self.c)

    def _subset(self, z):
        """
        Hampel's function is defined piecewise over the range of z

        Parameters
        ----------
        z : array_like
            1d array

        Returns
        -------
        tuple of ndarray
            Three boolean arrays, ``t1``, ``t2`` and ``t3``, indicating
            which elements of `z` fall in each of the piecewise regions of
            rho.
        """
        z = np.abs(np.asarray(z))
        t1 = np.less_equal(z, self.a)
        t2 = np.less_equal(z, self.b) * np.greater(z, self.a)
        t3 = np.less_equal(z, self.c) * np.greater(z, self.b)
        return t1, t2, t3

    def rho(self, z):
        r"""
        The robust criterion function for Hampel's estimator

        Parameters
        ----------
        z : array_like
            1d array

        Returns
        -------
        rho : ndarray
            The value of the robust criterion function.

            .. math::

                \rho(z) = \begin{cases}
                              \frac{z^2}{2} & \text{if } \lvert z \rvert \le a \\
                              a \lvert z \rvert - \frac{a^2}{2} & \text{if } a < \lvert z \rvert \le b \\
                              \frac{a}{2}(b + c - a) - \frac{a}{2(c - b)}(c - \lvert z \rvert)^2  & \text{if } b < \lvert z \rvert \le c \\
                              \frac{a}{2} \cdot (b + c - a) & \text{if } \lvert z \rvert > c
                          \end{cases}
        """
        a, b, c = self.a, self.b, self.c

        z_isscalar = np.isscalar(z)
        z = np.atleast_1d(z)

        t1, t2, t3 = self._subset(z)
        t34 = ~(t1 | t2)
        dt = np.promote_types(z.dtype, "float")
        v = np.zeros(z.shape, dtype=dt)
        z = np.abs(z)
        v[t1] = z[t1]**2 * 0.5
        # v[t2] = (a * (z[t2] - a) + a**2 * 0.5)
        v[t2] = (a * z[t2] - a**2 * 0.5)
        v[t3] = a * (c - z[t3])**2 / (c - b) * (-0.5)
        v[t34] += a * (b + c - a) * 0.5

        if z_isscalar:
            v = v[0]

        return v

    def psi(self, z):
        r"""
        The psi function for Hampel's estimator

        The analytic derivative of rho.

        Parameters
        ----------
        z : array_like
            1d array

        Returns
        -------
        psi : ndarray
            The value of the psi function.

            .. math::

                \psi(z) = \begin{cases}
                              z & \text{if } \lvert z \rvert \le a \\
                              a \cdot \text{sign}(z) & \text{if } a < \lvert z \rvert \le b \\
                              \frac{a}{c - b} \cdot \text{sign}(z) \cdot (c - \lvert z \rvert) & \text{if } b < \lvert z \rvert \le c \\
                              0 & \text{if } \lvert z \rvert > c \\
                          \end{cases}
        """
        a, b, c = self.a, self.b, self.c

        z_isscalar = np.isscalar(z)
        z = np.atleast_1d(z)

        t1, t2, t3 = self._subset(z)
        dt = np.promote_types(z.dtype, "float")
        v = np.zeros(z.shape, dtype=dt)
        s = np.sign(z)
        za = np.abs(z)

        v[t1] = z[t1]
        v[t2] = a * s[t2]
        v[t3] = a * s[t3] * (c - za[t3]) / (c - b)

        if z_isscalar:
            v = v[0]
        return v

    def weights(self, z):
        r"""
        Hampel weighting function for the IRLS algorithm

        The psi function scaled by z.

        Parameters
        ----------
        z : array_like
            1d array

        Returns
        -------
        weights : ndarray
            The value of the weighting function.

            .. math::

                \text{weights}(z) = \begin{cases}
                                        1 & \text{if } \lvert z \rvert \le a \\
                                        \frac{a}{\lvert z \rvert} & \text{if } a < \lvert z \rvert \le b \\
                                        \frac{a}{\lvert z \rvert (c - b)} \cdot (c - \lvert z \rvert) & \text{if } b < \lvert z \rvert \le c \\
                                        0 & \text{if } \lvert z \rvert > c \\
                                    \end{cases}
        """
        a, b, c = self.a, self.b, self.c

        z_isscalar = np.isscalar(z)
        z = np.atleast_1d(z)

        t1, t2, t3 = self._subset(z)

        dt = np.promote_types(z.dtype, "float")
        v = np.zeros(z.shape, dtype=dt)
        v[t1] = 1.0
        abs_z = np.abs(z)
        v[t2] = a / abs_z[t2]
        abs_zt3 = abs_z[t3]
        v[t3] = a * (c - abs_zt3) / (abs_zt3 * (c - b))

        if z_isscalar:
            v = v[0]
        return v

    def psi_deriv(self, z):
        """
        Derivative of psi function, second derivative of rho function

        Parameters
        ----------
        z : array_like
            1d array

        Returns
        -------
        ndarray
            The value of the derivative of the psi function.

        Notes
        -----
        Used to estimate the robust covariance matrix.
        """
        a, b, c = self.a, self.b, self.c

        z_isscalar = np.isscalar(z)
        z = np.atleast_1d(z)

        t1, _, t3 = self._subset(z)

        dt = np.promote_types(z.dtype, "float")
        d = np.zeros(z.shape, dtype=dt)
        d[t1] = 1.0
        zt3 = z[t3]
        d[t3] = -(a * np.sign(zt3) * zt3) / (np.abs(zt3) * (c - b))

        if z_isscalar:
            d = d[0]
        return d


class TukeyBiweight(RobustNorm):
    """
    Tukey's biweight function for M-estimation

    Parameters
    ----------
    c : float or array_like, optional
        The tuning constant for Tukey's Biweight. It has to be positive. An
        array is used element-wise, broadcast with the argument of the
        methods. The default value is c = 4.685.

    Raises
    ------
    TypeError
        If `c` is not a real number or an array of real numbers.
    ValueError
        If `c` or any element of `c` is not positive, or is nan.

    Notes
    -----
    Tukey's biweight is sometimes called bisquare.

    .. versionchanged:: 0.16.0

       The tuning constant is validated. Zero, negative and nan values raise
       a ``ValueError`` instead of creating a degenerate norm.

       The tuning constant is stored as a float, and an integer array as a
       double array, so that a NumPy integer constant gives the results of the
       same float constant.

    .. deprecated:: 0.16.0

       A bool, or a bool or object array of numbers, as `c` warns and
       is converted to float. It will raise a ``TypeError`` in statsmodels 0.18.

    The tuning constant is validated when the norm is created and in
    ``_set_tuning_param``. Plain attribute assignment after construction,
    ``norm.c = value``, is not validated.
    """

    continuous = 2
    redescending = "hard"

    def __init__(self, c=4.685):
        self.c = _check_positive(c, "c")

    def __repr__(self):
        return f"{self.__class__.__name__}(c={self.c})"

    @classmethod
    def get_tuning(cls, bp=None, eff=None):
        """
        Tuning parameter for given breakdown point or efficiency

        This currently only returns values from a table.

        Parameters
        ----------
        bp : {0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5}, optional
            Required breakdown point
            Either bp or eff has to be specified, but not both.
        eff : {0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 0.97, 0.98, 0.99}, optional
            Required asymptotic relative efficiency at the normal
            distribution.
            Either bp or eff has to be specified, but not both.

        Returns
        -------
        tuple of float
            The output depends on whether using bp or eff. If using bp, returns
            (tuning parameter, efficiency, scale bias) where c is the tuning.
            If using eff, (tuning parameter, breakdown point).

        Raises
        ------
        ValueError
            If neither or both of `bp` and `eff` are given.
        KeyError
            If the value of `bp` or `eff` is not in the table.
        """
        if ((bp is None and eff is None) or
                (bp is not None and eff is not None)):
            raise ValueError("exactly one of bp and eff needs to be provided")

        if bp is not None:
            return _tables.tukeybiweight_bp[bp]
        else:
            return _tables.tukeybiweight_eff[eff]

    def _set_tuning_param(self, c, inplace=False):
        """
        Set and change the tuning parameter of the Norm

        Parameters
        ----------
        c : float
            The new value for the tuning parameter `c`.
        inplace : bool, optional
            If True, modify this instance in place and return it. If
            False, return a new instance with the new tuning parameter.
            The default is False.

        Returns
        -------
        RobustNorm
            The norm instance with the new tuning parameter.

        Warnings
        --------
        This needs to wipe cached attributes that depend on the parameter.
        """
        if inplace:
            self.c = _check_positive(c, "c")
            return self
        else:
            return self.__class__(c=c)

    def max_rho(self):
        """
        The maximum of the rho function

        Returns
        -------
        float or ndarray
            The value of rho at the tuning constant `c`, which rho keeps for
            ``|z| > c``. An array if the tuning constant `c` is an array.
        """
        return self.rho(self.c)

    def _subset(self, z):
        """
        Tukey's biweight is defined piecewise over the range of z

        Parameters
        ----------
        z : array_like
            1d array

        Returns
        -------
        ndarray
            Boolean array indicating which elements of `z` fall in the
            nonzero region of psi.
        """
        z = np.abs(np.asarray(z))
        return np.less_equal(z, self.c)

    def rho(self, z):
        r"""
        The robust criterion function for Tukey's biweight estimator

        Parameters
        ----------
        z : array_like
            1d array

        Returns
        -------
        rho : ndarray
            The value of the robust criterion function.

            .. math::

                \rho(z) = \begin{cases}
                              \frac{c^2}{6}\left(1 - \left(1 - (\frac{z}{c})^2\right)^3\right) & \text{if } \lvert z \rvert \le c \\
                              \frac{c^2}{6} & \text{if } \lvert z \rvert > c
                          \end{cases}

        Notes
        -----
        .. versionchanged:: 0.16.0

           `z` is converted to an array, a list works and a Series gives an
           ndarray.
        """
        z = array_like(z, "z", dtype=None, mindim=0)
        subset = self._subset(z)
        factor = self.c**2 / 6.
        return -(1 - (z / self.c)**2)**3 * subset * factor + factor

    def psi(self, z):
        r"""
        The psi function for Tukey's biweight estimator

        The analytic derivative of rho.

        Parameters
        ----------
        z : array_like
            1d array

        Returns
        -------
        psi : ndarray
            The value of the psi function.

            .. math::

                \psi(z) = \begin{cases}
                              z \cdot (1 - (\frac{z}{c})^2)^2 & \text{if } \lvert z \rvert \le c \\
                              0 & \text{if } \lvert z \rvert > c
                          \end{cases}
        """

        z = np.asarray(z)
        subset = self._subset(z)
        return z * (1 - (z / self.c)**2)**2 * subset

    def weights(self, z):
        r"""
        Tukey's biweight weighting function for the IRLS algorithm

        The psi function scaled by z.

        Parameters
        ----------
        z : array_like
            1d array

        Returns
        -------
        weights : ndarray
            The value of the weighting function.

            .. math::

                \text{weights}(z) = \begin{cases}
                                        (1 - (\frac{z}{c})^2)^2 & \text{if } \lvert z \rvert \le c \\
                                        0 & \text{if } \lvert z \rvert > c
                                    \end{cases}
        """
        z = np.asarray(z)
        subset = self._subset(z)
        return (1 - (z / self.c)**2)**2 * subset

    def psi_deriv(self, z):
        """
        The derivative of Tukey's biweight psi function

        Parameters
        ----------
        z : array_like
            1d array

        Returns
        -------
        ndarray
            The value of the derivative of the psi function.

        Notes
        -----
        Used to estimate the robust covariance matrix.

        .. versionchanged:: 0.16.0

           `z` is converted to an array, a list works and a Series gives an
           ndarray.
        """
        z = array_like(z, "z", dtype=None, mindim=0)
        subset = self._subset(z)
        return subset * ((1 - (z/self.c)**2)**2
                         - (4*z**2/self.c**2) * (1-(z/self.c)**2))


class TukeyQuartic(RobustNorm):
    """
    Variant of Tukey's biweight function with power 4 for M-estimation

    Parameters
    ----------
    c : float, optional
        The tuning constant for Tukey's Biweight. It has to be positive. The
        default value is c = 3.61752.
    k : int, optional
        The power used in the inner term in place of the power 2 used by
        Tukey's biweight. It has to be a positive, even integer, because
        psi is an odd function only for even powers. The default value is 4.

    Raises
    ------
    TypeError
        If `c` is not a real number, or `k` is not an integer.
    ValueError
        If `c` is not positive or is nan, or if `k` is not positive and
        even.

    Notes
    -----
    This is a variation of Tukey's biweight (bisquare) function where
    the weight function has power 4 instead of power 2 in the inner term.

    The default value of `c` is only valid for ``k = 4``, it needs to be
    changed for other powers.

    .. versionchanged:: 0.16.0

       The tuning constant `c` and the power `k` are validated. Invalid
       values raise a ``TypeError`` or ``ValueError`` instead of creating a
       degenerate norm.

       The tuning constant `c` is stored as a float, and an integer array as a
       double array, so that a NumPy integer `c` gives the results of the same
       float constant.

    .. deprecated:: 0.16.0

       A bool, or a bool or object array of numbers, as `c` warns and
       is converted to float. It will raise a ``TypeError`` in statsmodels 0.18.

    The constants are validated when the norm is created and in
    ``_set_tuning_param``. Plain attribute assignment after construction,
    for example ``norm.c = value``, is not validated.
    """

    continuous = 2
    redescending = "hard"

    def __init__(self, c=3.61752, k=4):
        # TODO: c needs to be changed if k != 4
        c = _check_positive(c, "c")
        _check_positive_even_int(k, "k")
        self.c = c
        self.k = k

    def _set_tuning_param(self, c, inplace=False):
        """
        Set and change the tuning parameter of the Norm

        Parameters
        ----------
        c : float
            The new value for the tuning parameter `c`.
        inplace : bool, optional
            If True, modify this instance in place and return it. If
            False, return a new instance with the new tuning parameter.
            The default is False.

        Returns
        -------
        RobustNorm
            The norm instance with the new tuning parameter.

        Warnings
        --------
        This needs to wipe cached attributes that depend on the parameter.
        """
        if inplace:
            self.c = _check_positive(c, "c")
            return self
        else:
            return self.__class__(c=c, k=self.k)

    def max_rho(self):
        """
        The maximum of the rho function

        Returns
        -------
        float
            The value of rho at the tuning constant `c`, which rho keeps for
            ``|z| > c``.
        """
        return self.rho(self.c)

    def _subset(self, z):
        """
        TukeyQuartic is defined piecewise over the range of z

        Parameters
        ----------
        z : array_like
            1d array

        Returns
        -------
        ndarray
            Boolean array indicating which elements of `z` fall in the
            nonzero region of psi.
        """
        z = np.abs(np.asarray(z))
        return np.less_equal(z, self.c)

    def rho(self, z):
        r"""
        The robust criterion function for TukeyQuartic norm

        Parameters
        ----------
        z : array_like
            1d array

        Returns
        -------
        rho : ndarray
            The value of the robust criterion function.

            .. math::

                \rho(z) = \begin{cases}
                              \frac{1}{2} z^2 \left(1 - \frac{4}{k + 2} x^k + \frac{1}{k + 1} x^{2k}\right) & \text{if } \lvert z \rvert \le c \\
                              \rho(c) & \text{if } \lvert z \rvert > c
                          \end{cases}

            where :math:`x = z / c`.

        Notes
        -----
        .. versionchanged:: 0.16.0

           `z` is converted to an array, a list works and a Series gives an
           ndarray.
        """
        z = array_like(z, "z", dtype=None, mindim=0)
        c = self.c
        k = self.k
        subset = self._subset(z)
        x = z / c
        rhoc = 1 / 2 * c**2 * (1 - 4 / (k + 2) + 1 / (k + 1))
        # integral x (1 - x^k)^2 dx =
        #     1/2 x^2 (x^(2 k)/(k + 1) - (4 x^k)/(k + 2) + 1) + constant
        # integral x (1 - (x/c)^k)^2 dx =
        #     1/2 x^2 (-(4 (x/c)^k)/(k + 2) + (x/c)^(2 k)/(k + 1) + 1) +
        #     constant
        rh = (
            subset
            * 1
            / 2
            * z**2
            * (1 - 4 / (k + 2) * x**k + 1 / (k + 1) * x ** (2 * k))
            + (1 - subset) * rhoc
        )
        return rh

    def psi(self, z):
        r"""
        The psi function of TukeyQuartic norm

        The analytic derivative of rho.

        Parameters
        ----------
        z : array_like
            1d array

        Returns
        -------
        psi : ndarray
            psi(z) = z*(1 - (z/c)**k)**2        for \|z\| <= c

            psi(z) = 0                          for \|z\| > c
        """
        k = self.k
        z = np.asarray(z)
        subset = self._subset(z)
        return z * (1 - (z / self.c)**k)**2 * subset

    def weights(self, z):
        r"""
        TukeyQuartic weighting function for the IRLS algorithm

        The psi function scaled by z.

        Parameters
        ----------
        z : array_like
            1d array

        Returns
        -------
        weights : ndarray
            weights(z) = (1 - (z/c)**k)**2          for \|z\| <= c

            weights(z) = 0                          for \|z\| > c
        """
        k = self.k
        z = np.asarray(z)
        subset = self._subset(z)
        return (1 - (z / self.c)**k)**2 * subset

    def psi_deriv(self, z):
        """
        The derivative of the TukeyQuartic psi function

        Parameters
        ----------
        z : array_like
            1d array

        Returns
        -------
        ndarray
            The value of the derivative of the psi function.

        Notes
        -----
        Used to estimate the robust covariance matrix.

        .. versionchanged:: 0.16.0

           `z` is converted to an array, a list works and a Series gives an
           ndarray.
        """
        z = array_like(z, "z", dtype=None, mindim=0)
        c = self.c
        k = self.k
        subset = self._subset(z)
        x = z / c

        # d/dx(x (1 - (x/c)^k)^2) = -(1 - (x/c)^k) (2 k (x/c)^k + (x/c)^k - 1)
        return subset * (1 - x**k) * (1 - (2 * k + 1) * x**k)


class StudentT(RobustNorm):
    """
    Robust norm based on t distribution

    Rho is a rescaled version of the t-loglikelihood function after dropping
    constant terms.
    The norms are rescaled so that the largest weights are 1 and
    the second derivative of the rho function at zero is equal to 1.

    The maximum likelihood estimator based on the loglikelihood
    function of the t-distribution is available in
    ``statsmodels.miscmodels``, which can be used to also
    estimate scale and degrees of freedom by MLE.

    Parameters
    ----------
    c : float, optional
        The tuning constant for the StudentT norm. It has to be positive. If
        it is not given, then 2.3849 is used.

        .. deprecated:: 0.16.0

           The default of `c` changes after statsmodels 0.18 is released,
           from 2.3849 for every `df` to ``2.3849 / sqrt(df)``, the constant
           for 95% efficiency, which is 1.19245 for the default ``df=4``. For
           ``df=1`` the default stays 2.3849. Until then a ``FutureWarning``
           is raised if `c` is not given and `df` is not 1. Pass
           ``c=2.3849`` to keep the current norm, or
           ``c=2.3849 / np.sqrt(df)`` to use the future default now.
    df : float, optional
        The degrees of freedom of the t distribution used to derive the
        norm. It has to be positive. The default value is 4.

    Raises
    ------
    TypeError
        If `c` or `df` is not a real number.
    ValueError
        If `c` or `df` is not positive, or is nan.

    Notes
    -----
    .. versionchanged:: 0.16.0

       The constants `c` and `df` are validated. Zero, negative and nan
       values raise a ``ValueError`` instead of creating a degenerate norm.

       The constants `c` and `df` are stored as float, and an integer array `c`
       as a double array. With an int8 `df` the results were wrong, with an
       int16 `df` they lost precision, and a uint8 `df` raised an
       ``OverflowError``.

    .. deprecated:: 0.16.0

       These inputs warn and will raise in statsmodels 0.18: a negative
       number `c`, which is used as ``-c``; a bool, or a bool or object array
       of numbers, as `c`, which is converted to float; and an array with one
       element as `df`, whose element is used.

    The constants are validated when the norm is created and in
    ``_set_tuning_param``. Plain attribute assignment after construction,
    for example ``norm.c = value``, is not validated.

    The rho, psi and weights functions depend on `c` and `df` only through
    ``c**2 * df``. 2.3849 is the constant for which an M-estimator of
    location or regression has an asymptotic relative efficiency of 95% at
    the normal distribution with ``df=1`` (the Cauchy norm). Hence
    ``c=2.3849 / sqrt(df)`` gives 95% efficiency for every `df`, for
    example ``c=1.19245`` for ``df=4``, and all these norms are the same.
    The current default, ``c=2.3849`` with ``df=4``, gives an efficiency
    of 99.3%.

    The tuning constant for another efficiency, given `df`, is returned by
    ``statsmodels.robust.tools.tuning_m_cov_eff`` with ``k_vars=1``, which
    does not use the `c` of the norm passed to it. For example,
    ``tuning_m_cov_eff(StudentT(c=1.0, df=4), 1, efficiency=0.95)``
    returns 1.1925.
    """

    continuous = 2
    redescending = "soft"

    def __init__(self, c=None, df=4):
        if c is not None:
            c = _check_positive(_use_positive_c(c), "c")
        # the warning below shows df as given
        df = _use_single_element(df, "df")
        df_ = _check_positive(df, "df", scalar=True)
        if c is None:
            c = 2.3849
            # the default changes to 2.3849 / sqrt(df), the same for df=1
            if df != 1:
                warnings.warn(
                    f"StudentT(df={df}) without c uses c=2.3849. After "
                    "statsmodels 0.18 is released, the default is "
                    "c = 2.3849 / sqrt(df), the constant for 95% efficiency at "
                    f"the normal distribution, {2.3849 / np.sqrt(df):.6g} for "
                    f"df={df}. Pass c=2.3849 to keep the current norm, or "
                    "c=2.3849 / np.sqrt(df) for the future default, to silence "
                    "this warning.",
                    FutureWarning,
                    stacklevel=_stacklevel_outside_statsmodels(),
                )
        self.c = c
        self.df = df_

    def _set_tuning_param(self, c, inplace=False):
        """
        Set and change the tuning parameter of the Norm

        Parameters
        ----------
        c : float
            The new value for the tuning parameter `c`.
        inplace : bool, optional
            If True, modify this instance in place and return it. If
            False, return a new instance with the new tuning parameter.
            The default is False.

        Returns
        -------
        RobustNorm
            The norm instance with the new tuning parameter.

        Warnings
        --------
        This needs to wipe cached attributes that depend on the parameter.
        """
        # checked here, None would give the default of the constructor
        c = _check_positive(_use_positive_c(c), "c")
        if inplace:
            self.c = c
            return self
        else:
            return self.__class__(c=c, df=self.df)

    def max_rho(self):
        """
        The maximum of the rho function

        Returns
        -------
        float
            ``np.inf``, the rho function is unbounded.
        """
        return np.inf

    def rho(self, z):
        """
        The rho function of the StudentT norm

        Parameters
        ----------
        z : array_like
            1d array

        Returns
        -------
        rho : ndarray
            rho(z) = (c**2 * df / 2.) * log(df + (z / c)**2) - const
            The ``const`` shifts the rho function so that rho(0) = 0.
        """
        c = self.c
        df = self.df
        z = np.asarray(z)
        const = (c**2 * df / 2.) * np.log(df) if df != 0 else 0
        return (c**2 * df / 2.) * np.log(df + (z / c)**2) - const

    def psi(self, z):
        """
        The psi function of the StudentT norm

        The analytic derivative of rho.

        Parameters
        ----------
        z : array_like
            1d array

        Returns
        -------
        psi : ndarray
            psi(z) = z * df / (df + (z / c)**2)
        """

        c = self.c
        df = self.df
        z = np.asarray(z)
        return z * df / (df + (z / c)**2)

    def weights(self, z):
        """
        The weighting function for the IRLS algorithm of the StudentT norm

        The psi function scaled by the input z

        Parameters
        ----------
        z : array_like
            1d array

        Returns
        -------
        weights : ndarray
            weights(z) = df / (df + (z / c)**2)
        """

        c = self.c
        df = self.df
        z = np.asarray(z)
        return df / (df + (z / c)**2)

    def psi_deriv(self, z):
        """
        The derivative of the psi function of the StudentT norm

        Parameters
        ----------
        z : array_like
            1d array

        Returns
        -------
        psi_deriv : ndarray
            psi_deriv(z) = -2 * df * x**2 / (df + x**2)**2 + df / (df + x**2)
            where ``x = z / c``.

        Notes
        -----
        Used to estimate the robust covariance matrix.
        """
        c = self.c
        df = self.df
        x = np.asarray(z) / c
        return - 2 * df * x**2 / (df + x**2)**2 + df / (df + x**2)


class MQuantileNorm(RobustNorm):
    """
    M-quantiles objective function based on a base norm

    This norm has the same asymmetric structure as the objective function
    in QuantileRegression but replaces the L1 absolute value by a chosen
    base norm.

        rho_q(u) = abs(q - I(u < 0)) * rho_base(u)

    or, equivalently,

        rho_q(u) = q * rho_base(u)  if u >= 0
        rho_q(u) = (1 - q) * rho_base(u)  if u < 0


    Parameters
    ----------
    q : float
        M-quantile, must be between 0 and 1, excluding the end points.
    base_norm : RobustNorm
        Basic norm that is transformed into an asymmetric M-quantile norm

    Raises
    ------
    TypeError
        If `q` is not a real number.
    ValueError
        If `q` is not in the open interval (0, 1), or is nan.

    Notes
    -----
    .. versionchanged:: 0.16.0

       The M-quantile `q` is validated.

    The constant `q` is validated when the norm is created. Plain attribute
    assignment after construction, ``norm.q = value``, is not validated.

    .. deprecated:: 0.16.0

       An array with one element as `q` warns and its element is used. It will
       raise a ``TypeError`` in statsmodels 0.18.

    This is mainly for base norms that are not redescending, like HuberT or
    LeastSquares. (See Jones for the relationship of M-quantiles to quantiles
    in the case of non-redescending Norms.) See [BianchiEtAl2015]_,
    [BrecklingChambers1988]_, [Jones1994]_, and [NeweyPowell1987]_ for more
    information.

    Expectiles are M-quantiles with the LeastSquares as base norm.

    References
    ----------
    .. [BianchiEtAl2015] Bianchi, Annamaria, and Nicola Salvati. 2015. “Asymptotic
       Properties and Variance Estimators of the M-Quantile Regression Coefficients
       Estimators.” Communications in Statistics - Theory and Methods 44 (11):
       2416-29. doi:10.1080/03610926.2013.791375.

    .. [BrecklingChambers1988] Breckling, Jens, and Ray Chambers. 1988. “M-Quantiles.”
       Biometrika 75 (4): 761-71. doi:10.2307/2336317.

    .. [Jones1994] Jones, M. C. 1994. “Expectiles and M-Quantiles Are Quantiles.”
       Statistics & Probability Letters 20 (2): 149-53.
       doi:10.1016/0167-7152(94)90031-0.

    .. [NeweyPowell1987] Newey, Whitney K., and James L. Powell. 1987. “Asymmetric
       Least Squares Estimation and Testing.” Econometrica 55 (4): 819-47.
       doi:10.2307/1911031.
    """

    continuous = 1

    def __init__(self, q, base_norm):
        q = _use_single_element(q, "q")
        _check_unit_interval(q, "q")
        self.q = q
        self.base_norm = base_norm

    def _get_q(self, z):

        nobs = len(z)
        mask_neg = (z < 0)  # if self.q < 0.5 else (z <= 0)  # maybe symmetric
        qq = np.empty(nobs)
        qq[mask_neg] = 1 - self.q
        qq[~mask_neg] = self.q
        return qq

    def rho(self, z):
        """
        The robust criterion function for MQuantileNorm

        Parameters
        ----------
        z : array_like
            1d array

        Returns
        -------
        rho : ndarray
            The value of the robust criterion function.
        """
        z = np.asarray(z)
        qq = self._get_q(z)
        return qq * self.base_norm.rho(z)

    def psi(self, z):
        """
        The psi function for MQuantileNorm estimator

        The analytic derivative of rho

        Parameters
        ----------
        z : array_like
            1d array

        Returns
        -------
        psi : ndarray
            The value of the psi function.
        """
        z = np.asarray(z)
        qq = self._get_q(z)
        return qq * self.base_norm.psi(z)

    def weights(self, z):
        """
        MQuantileNorm weighting function for the IRLS algorithm

        The psi function scaled by z, psi(z) / z

        Parameters
        ----------
        z : array_like
            1d array

        Returns
        -------
        weights : ndarray
            The value of the weighting function.
        """
        z = np.asarray(z)
        qq = self._get_q(z)
        return qq * self.base_norm.weights(z)

    def psi_deriv(self, z):
        """
        The derivative of MQuantileNorm function

        Parameters
        ----------
        z : array_like
            1d array

        Returns
        -------
        psi_deriv : ndarray
            The value of the derivative of the psi function.

        Notes
        -----
        Used to estimate the robust covariance matrix.
        """
        z = np.asarray(z)
        qq = self._get_q(z)
        return qq * self.base_norm.psi_deriv(z)

    def __call__(self, z):
        """
        Return the value of estimator rho applied to an input

        Parameters
        ----------
        z : array_like
            1d array

        Returns
        -------
        ndarray
            The value of the robust criterion function.
        """
        return self.rho(z)


def estimate_location(a, scale, norm=None, axis=0, initial=None,
                      maxiter=30, tol=1.0e-06):
    """
    Estimate a robust location parameter using an M-estimator.

    This function iteratively computes the location parameter that satisfies:
            sum(psi((a-mu)/scale))=0

    where 'psi' is the influence function defined by the selected robust norm.

    Parameters
    ----------
    a : array_like
        Array over which the location parameter is to be estimated
    scale : float or array_like
        Scale parameter to be used in M-estimator. It is either a scalar, or
        has the shape of `a` reduced over `axis`, with or without that axis
        kept as a singleton dimension.
    norm : RobustNorm, optional
        Robust norm used in the M-estimator.  The default is HuberT().
    axis : int or None, optional
        Axis along which to estimate the location parameter.  The default is 0.
        If None, the location of all elements of `a` is estimated.
    initial : float or array_like, optional
        Initial condition for the location parameter, in a shape that
        `scale` may have.  Default is None, which uses the median of a.
    maxiter : int, optional
        Maximum number of iterations.  The default is 30.
    tol : float, optional
        Toleration for convergence.  The default is 1e-06.

    Returns
    -------
    mu : float or ndarray
        Estimate of location. A scalar if `a` is 1-d or `axis` is None,
        otherwise an array with the shape of `a` reduced over `axis`.

    Raises
    ------
    ValueError
        If the estimate has not converged after `maxiter` iterations.

    Notes
    -----
    .. versionchanged:: 0.16.0
       An `axis` other than the first works. It used to raise an error, or,
       if the shapes happened to broadcast, return a wrong estimate.

       Complex ``a`` with a nonzero imaginary part is deprecated and gives a
       ``FutureWarning``. It will raise a ``TypeError`` after statsmodels 0.18 is
       released.

    If the weights of all observations of a location are zero, which can
    happen with a redescending norm when no observation is within the
    rejection point of the current location, the iterations stop and the
    current locations are returned.
    """
    a = array_like(a, "a", dtype=np.floating, mindim=0, allow_complex=False)
    if norm is None:
        norm = HuberT()

    def _keepdims(value):
        # A value of the reduced shape only broadcasts against ``a`` along
        # the trailing axes, so put the reduced axis back.
        value = np.asarray(value)
        if axis is not None and a.ndim > 1 and value.ndim == a.ndim - 1:
            value = np.expand_dims(value, axis)
        return value

    def _reduced(value):
        if value.ndim == a.ndim:
            value = np.squeeze(value, axis=axis)
        return value[()]

    scale = _keepdims(scale)
    if initial is None:
        mu = np.median(a, axis=axis, keepdims=True)
    else:
        mu = _keepdims(initial)

    for _ in range(maxiter):
        W = norm.weights((a-mu)/scale)
        denom = np.sum(W, axis=axis, keepdims=True)
        if np.any(denom <= 0):
            return _reduced(mu)
        nmu = np.sum(W * a, axis=axis, keepdims=True) / denom
        if np.all(np.less(np.abs(mu - nmu), scale * tol)):
            return _reduced(nmu)
        else:
            mu = nmu
    raise ValueError(f"location estimator failed to converge in {maxiter:d} iterations")
