""" Extreme Value Copulas
Created on Fri Jan 29 19:19:45 2021

Author: Josef Perktold
License: BSD-3

"""

import numpy as np

from statsmodels.tools._validation import array_like

from .copulas import Copula


def copula_bv_ev(u, transform, args=()):
    r"""
    Evaluate the cdf of a bivariate extreme value copula.

    Parameters
    ----------
    u : sequence of float or ndarray
        The values ``(u, v)``, each in [0, 1], at which the cdf is
        evaluated: two floats, two arrays of the same shape, or an array of
        shape (2, n) with ``u`` in the first row and ``v`` in the second.
    transform : callable
        The Pickands dependence function A, called as
        ``transform(t, *args)``, for example an instance of one of the
        classes in :mod:`statsmodels.distributions.copula.depfunc_ev`.
    args : tuple, optional
        The parameters of the dependence function, passed to `transform`.

    Returns
    -------
    float or ndarray
        The values of the cdf.

    See Also
    --------
    ExtremeValueCopula
        The extreme value copula. Its ``cdf`` method takes ``u`` and ``v``
        in the columns of an array.

    Notes
    -----
    The cdf of the bivariate extreme value copula with the Pickands
    dependence function A is

    .. math::

       C(u, v) = \exp\left(\log(u v) \,
                 A\left(\frac{\log(u)}{\log(u v)}\right)\right)

    .. versionadded:: 0.16.0

       Available from ``statsmodels.distributions.copula.api``.

    Examples
    --------
    >>> from statsmodels.distributions.copula.api import copula_bv_ev, depfunc_ev
    >>> cdf = copula_bv_ev((0.3, 0.6), depfunc_ev.HR(), args=(2.0,))
    >>> print(f"{cdf:.6f}")
    0.186426
    """
    u, v = u
    return np.exp(np.log(u * v) * (transform(np.log(u)/np.log(u*v), *args)))


class ExtremeValueCopula(Copula):
    """Extreme value copula constructed from Pickand's dependence function.

    Currently only bivariate copulas are available.

    Parameters
    ----------
    transform : instance of transformation class
        Pickand's dependence function with required methods including first
        and second derivatives
    args : tuple, optional
        Optional copula parameters. Copula parameters can be either provided
        when creating the instance or as arguments when calling methods.
    k_dim : int, optional
        Currently only bivariate extreme value copulas are supported.

    Notes
    -----
    currently the following dependence function and copulas are available

    - AsymLogistic
    - AsymNegLogistic
    - AsymMixed
    - HR
    - TEV, using numerical derivatives of the dependence function

    AsymBiLogistic currently does not have the required derivatives for pdf.

    See Also
    --------
    statsmodels.distributions.copula.depfunc_ev
        Pickands dependence functions.

    """

    def __init__(self, transform, args=(), k_dim=2):
        super().__init__(k_dim=k_dim)
        self.transform = transform
        self.k_args = transform.k_args
        self.args = args
        if k_dim != 2:
            raise ValueError("Only bivariate EV copulas are available.")

    def _handle_args(self, args):
        # TODO: how to we handle non-tuple args? two we allow single values?
        # Model fit might give an args that can be empty
        if isinstance(args, np.ndarray):
            args = tuple(args)  # handles empty arrays, unpacks otherwise
        if args == () or args is None:
            args = self.args
        if not isinstance(args, tuple):
            args = (args,)

        return args

    def cdf(self, u, args=()):
        """Evaluate cdf of bivariate extreme value copula.

        Parameters
        ----------
        u : array_like
            Values of the bivariate random variable, each defined on [0, 1],
            for which cdf is computed.
            Can be two dimensional with multivariate components in columns and
            observation in rows.
        args : tuple, optional
            Required parameters for the copula. The meaning and number of
            parameters in the tuple depends on the specific copula.

        Returns
        -------
        ndarray
            CDF values at evaluation points.
        """
        # currently only Bivariate
        u, v = array_like(u, "u", dtype=np.floating).T
        args = self._handle_args(args)
        cdfv = np.exp(np.log(u * v) *
                      self.transform(np.log(u)/np.log(u*v), *args))
        return cdfv

    def pdf(self, u, args=()):
        """Evaluate pdf of bivariate extreme value copula.

        Parameters
        ----------
        u : array_like
            Values of the bivariate random variable, each defined on [0, 1],
            for which pdf is computed.
            Can be two dimensional with multivariate components in columns and
            observation in rows.
        args : tuple, optional
            Required parameters for the copula. The meaning and number of
            parameters in the tuple depends on the specific copula.

        Returns
        -------
        ndarray
            PDF values at evaluation points.
        """
        tr = self.transform
        u1, u2 = array_like(u, "u", dtype=np.floating).T
        args = self._handle_args(args)

        log_u12 = np.log(u1 * u2)
        t = np.log(u1) / log_u12
        cdf = self.cdf(u, args)
        dep = tr(t, *args)
        d1 = tr.deriv(t, *args)
        d2 = tr.deriv2(t, *args)
        pdf_ = cdf / (u1 * u2) * ((dep + (1 - t) * d1) * (dep - t * d1) -
                                  d2 * (1 - t) * t / log_u12)

        return pdf_

    def logpdf(self, u, args=()):
        """Evaluate log-pdf of bivariate extreme value copula.

        Parameters
        ----------
        u : array_like
            Values of the bivariate random variable, each defined on [0, 1],
            for which log-pdf is computed.
            Can be two dimensional with multivariate components in columns and
            observation in rows.
        args : tuple, optional
            Required parameters for the copula. The meaning and number of
            parameters in the tuple depends on the specific copula.

        Returns
        -------
        ndarray
            Log-pdf values at evaluation points.
        """
        return np.log(self.pdf(u, args=args))

    def conditional_2g1(self, u, args=()):
        """Conditional distribution of the second variable given the first.

        Not yet implemented.

        The conditional distribution is

        C2|1(u2|u1) := ∂C(u1, u2) / ∂u1
                     = C(u1, u2) / u1 * (A(t) + (1 - t) A'(t))

        where t = log(u1) / log(u1 u2) and A is the Pickands dependence
        function.

        Parameters
        ----------
        u : array_like
            Values of the bivariate random variable.
        args : tuple, optional
            Required parameters for the copula.

        Raises
        ------
        NotImplementedError
            Always.
        """
        raise NotImplementedError

    def fit_corr_param(self, data):
        """Estimate the copula parameters from data.

        Not yet implemented.

        Parameters
        ----------
        data : array_like
            Observations of the bivariate random variable.

        Raises
        ------
        NotImplementedError
            Always.
        """
        raise NotImplementedError
