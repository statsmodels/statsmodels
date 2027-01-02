"""
The one parameter exponential family distributions used by GLM.
"""

# TODO: quasi, quasibinomial, quasipoisson
# see
# http://www.biostat.jhsph.edu/~qli/biostatistics_r_doc/library/stats/html/family.html
# for comparison to R, and McCullagh and Nelder
from statsmodels.compat.platform import PLATFORM_32
from statsmodels.compat.scipy import SP_LT_115

import inspect
import warnings

import numpy as np
from scipy import special, stats

from statsmodels._deprecated_names import VERSION_FLAG, deprecated_getattr
from statsmodels.tools._validation import array_like
from statsmodels.tools.sm_exceptions import (
    ValueWarning,
    _stacklevel_outside_statsmodels,
)

from . import links as L, varfuncs as V

FLOAT_EPS = np.finfo(float).eps


class _DeprecatedClassAttribute:
    """
    Class attribute that gives a FutureWarning when it is read.

    The warning is given when the attribute is read from the class and from
    an instance.
    """

    def __init__(self, value):
        self._value = value

    def __set_name__(self, owner, name):
        self._name = name

    def __get__(self, obj, objtype=None):
        warnings.warn(
            f"{objtype.__name__}.{self._name} is not used. It is deprecated "
            "and will be removed after statsmodels 0.18 is released.",
            FutureWarning,
            stacklevel=_stacklevel_outside_statsmodels(),
        )
        return self._value


class Family:
    """
    The parent class for one-parameter exponential families.

    .. versionchanged:: 0.16.0

       ``loglike_obs``, ``loglike`` and ``resid_anscombe`` convert integer and
       boolean ``endog`` and ``var_weights`` to double. The log-likelihoods of
       integer ``endog`` were half or single precision in the Poisson,
       NegativeBinomial and Gamma families and overflowed in InverseGaussian,
       uint8 ``var_weights`` wrapped around in the Gaussian and InverseGaussian
       log-likelihoods, and ``resid_anscombe`` took a half-precision square root
       of int8 and uint8 ``var_weights``.

    Parameters
    ----------
    link : Link
        An instance of a link function, the transformation of the mean
        that is linear in the parameters. A link class instead of an instance
        raises a TypeError. See the individual families for available links.
    variance : callable
        An instance of a variance function from
        statsmodels.genmod.families.varfuncs, which gives the variance as a
        function of the mean and has a ``deriv`` method.
        See the individual families for the default variance function.
    check_link : bool, optional
        If True (default), then an exception is raised if the link is invalid
        for the family.
        If False, then the link is not checked.

    Attributes
    ----------
    valid : list of float
        Not used.

        .. deprecated:: 0.16.0

           ``valid`` is deprecated and will be removed after statsmodels
           0.18 is released.

    See Also
    --------
    :ref:`links` : Further details on links.
    """

    valid = _DeprecatedClassAttribute([-np.inf, np.inf])
    links = []

    def _setlink(self, link):
        """
        Helper method to set the link for a family.

        Raises a ``ValueError`` exception if the link is not available. Note
        that  the error message might not be that informative because it tells
        you that the link should be in the base class for the link function.

        See statsmodels.genmod.generalized_linear_model.GLM for a list of
        appropriate links for each family but note that not all of these are
        currently available.
        """
        self._link = link
        if self._check_link:
            if not isinstance(link, L.Link):
                raise TypeError("The input should be a valid Link object.")
            if not any(isinstance(link, _) for _ in self.links):
                msg = "Invalid link for family, should be in %s. (got %s)"
                raise ValueError(msg % (repr(self.links), link))

    def _getlink(self):
        """
        Helper method to get the link for a family.
        """
        return self._link

    # link property for each family is a pointer to link instance
    link = property(_getlink, _setlink, doc="Link function for family")

    def __init__(self, link, variance, check_link=True):
        self._check_link = check_link
        if inspect.isclass(link):
            warnmssg = (
                "Calling Family(..) with a link class is not allowed. Use an "
                "instance of a link class instead."
            )
            raise TypeError(warnmssg)

        self.link = link
        self.variance = variance

    def starting_mu(self, y):
        r"""
        Starting value for mu in the IRLS algorithm.

        .. versionchanged:: 0.16.0

           `y` is converted to an array, so a list works and a Series gives
           an ndarray.

        Parameters
        ----------
        y : array_like
            The untransformed response variable.

        Returns
        -------
        mu_0 : ndarray
            The first guess of the mean of the response variable.

        Notes
        -----
        .. math::

           \mu_0 = (Y + \overline{Y})/2

        Only the Binomial family takes a different initial value.
        """
        y = array_like(y, "y", dtype=None, mindim=0)
        return (y + y.mean()) / 2.0

    def weights(self, mu):
        r"""
        Weights for IRLS steps

        .. versionchanged:: 0.16.0

           `mu` is converted to an array, so a Series gives an ndarray.

        .. deprecated:: 0.16.0

           `mu` of None, for the identity link and a constant variance, gives
           the weight 1 with a ``FutureWarning``. It will raise a
           ``TypeError`` after statsmodels 0.18 is released.

        Parameters
        ----------
        mu : array_like
            The mean response variable in the exponential family

        Returns
        -------
        w : ndarray
            The weights for the IRLS steps

        Notes
        -----
        .. math::

           w = 1 / (g'(\mu)^2  * Var(\mu))

        For the log link, the mean of both factors is at least machine
        epsilon.

        .. versionchanged:: 0.16.0

           The variance of the log link uses the same mean as the derivative.
           Before, the weights of means below machine epsilon were huge.
        """
        # the weights do not depend on mu
        if (
            mu is None
            and isinstance(self.link, L.Identity)
            and self.variance is V.constant
        ):
            warnings.warn(
                "Passing mu=None to weights is deprecated and will raise a "
                "TypeError in statsmodels 0.18. The weight, which does not "
                "depend on mu, is 1. Pass the mean as mu.",
                FutureWarning,
                stacklevel=_stacklevel_outside_statsmodels(),
            )
            return np.float64(1.0)
        mu = array_like(mu, "mu", dtype=None, mindim=0)
        var = self.variance(self._link_mean(mu))
        return 1.0 / (self.link.deriv(mu) ** 2 * var)

    def _link_mean(self, mu):
        """
        The mean at which the derivatives of the link are evaluated

        ``Log.deriv`` and ``Log.deriv2`` clip the mean at machine epsilon. A
        variance that is combined with them must be that of the same mean.
        Otherwise an observation with a mean of 1e-70 has the weight 5e38
        instead of at most machine epsilon in the Poisson family.
        """
        if isinstance(self.link, L.Log):
            return np.maximum(mu, FLOAT_EPS)
        return mu

    def deviance(self, endog, mu, var_weights=1.0, freq_weights=1.0, scale=1.0):
        r"""
        The deviance function evaluated at (endog, mu, var_weights,
        freq_weights, scale) for the distribution.

        Deviance is usually defined as twice the log-likelihood ratio.

        .. versionchanged:: 0.16.0

           `endog`, `mu` and `var_weights` are converted to arrays, so lists
           work.

        Parameters
        ----------
        endog : array_like
            The endogenous response variable
        mu : array_like
            The inverse of the link function at the linear predicted values.
        var_weights : array_like, optional
            1d array of variance (analytic) weights. The default is 1.
        freq_weights : array_like, optional
            1d array of frequency weights. The default is 1.
        scale : float, optional
            An optional scale argument. The default is 1.

        Returns
        -------
        Deviance : float
            The value of deviance function defined below.

        Notes
        -----
        Deviance is defined

        .. math::

           D = 2\sum_i (freq\_weights_i * var\_weights *
           (llf(endog_i, endog_i) - llf(endog_i, \mu_i)))

        where y is the endogenous variable. The deviance functions are
        analytically defined for each family.

        Internally, we calculate deviance as:

        .. math::
           D = \sum_i freq\_weights_i * var\_weights * resid\_dev_i  / scale
        """
        endog = array_like(endog, "endog", dtype=None, mindim=0)
        mu = array_like(mu, "mu", dtype=None, mindim=0)
        var_weights = array_like(var_weights, "var_weights", dtype=None, mindim=0)
        resid_dev = self._resid_dev(endog, mu)
        return np.sum(resid_dev * freq_weights * var_weights / scale)

    def resid_dev(self, endog, mu, var_weights=1.0, scale=1.0):
        r"""
        The deviance residuals

        .. versionchanged:: 0.16.0

           `endog`, `mu` and `var_weights` are converted to arrays, so lists
           work and Series give an ndarray.

        Parameters
        ----------
        endog : array_like
            The endogenous response variable
        mu : array_like
            The inverse of the link function at the linear predicted values.
        var_weights : array_like, optional
            1d array of variance (analytic) weights. The default is 1.
        scale : float, optional
            An optional scale argument. The default is 1.

        Returns
        -------
        resid_dev : ndarray
            Deviance residuals as defined below.

        Notes
        -----
        The deviance residuals are defined by the contribution D_i of
        observation i to the deviance as

        .. math::
           resid\_dev_i = sign(y_i-\mu_i) \sqrt{D_i}

        D_i is calculated from the _resid_dev method in each family.
        Distribution-specific documentation of the calculation is available
        there.
        """
        endog = array_like(endog, "endog", dtype=None, mindim=0)
        mu = array_like(mu, "mu", dtype=None, mindim=0)
        var_weights = array_like(var_weights, "var_weights", dtype=None, mindim=0)
        resid_dev = self._resid_dev(endog, mu)
        resid_dev *= var_weights / scale
        return np.sign(endog - mu) * np.sqrt(np.clip(resid_dev, 0.0, np.inf))

    def fitted(self, lin_pred):
        r"""
        Fitted values based on linear predictors lin_pred.

        .. versionchanged:: 0.16.0

           `lin_pred` is converted to an array, so a list gives an ndarray
           also for the identity link, and a Series gives an ndarray.

        Parameters
        ----------
        lin_pred : array_like
            Values of the linear predictor of the model.
            :math:`X \cdot \beta` in a classical linear model.

        Returns
        -------
        mu : ndarray
            The mean response variables given by the inverse of the link
            function. For the log link, a mean that underflows is the smallest
            positive normal number and not 0, unless `lin_pred` is -inf.
        """
        lin_pred = array_like(lin_pred, "lin_pred", dtype=None, mindim=0)
        fits = self.link.inverse(lin_pred[()])
        if isinstance(self.link, L.Log):
            # the deviance and the log-likelihood are nan at an exact zero.
            # -inf, an exposure of 0, keeps its mean of 0.
            floor = np.where(lin_pred > -np.inf, np.finfo(float).tiny, 0.0)
            fits = np.maximum(fits, floor[()])
        return fits

    def predict(self, mu):
        """
        Linear predictors based on given mu values.

        .. versionchanged:: 0.16.0

           `mu` is converted to an array, so a list gives an ndarray also for
           the identity link, and a Series gives an ndarray.

        Parameters
        ----------
        mu : array_like
            The mean response variables

        Returns
        -------
        lin_pred : ndarray
            Linear predictors based on the mean response variables.  The value
            of the link function at the given mu.
        """
        mu = array_like(mu, "mu", dtype=None, mindim=0)
        return self.link(mu[()])

    def loglike_obs(self, endog, mu, var_weights=1.0, scale=1.0):
        r"""
        The log-likelihood function for each observation in terms of the fitted
        mean response for the distribution.

        Parameters
        ----------
        endog : array_like
            Usually the endogenous response variable.
        mu : array_like
            Usually but not always the fitted mean response variable.
        var_weights : array_like, optional
            1d array of variance (analytic) weights. The default is 1.
        scale : float, optional
            The scale parameter. The default is 1.

        Returns
        -------
        ll_i : ndarray
            The value of the log-likelihood evaluated at
            (endog, mu, var_weights, scale) as defined below.

        Notes
        -----
        This is defined for each family. endog and mu are not restricted to
        ``endog`` and ``mu`` respectively.  For instance, you could call
        both ``loglike(endog, endog)`` and ``loglike(endog, mu)`` to get the
        log-likelihood ratio.
        """
        raise NotImplementedError

    def loglike(self, endog, mu, var_weights=1.0, freq_weights=1.0, scale=1.0):
        r"""
        The log-likelihood function in terms of the fitted mean response.

        .. versionchanged:: 0.16.0

           `endog`, `mu` and `var_weights` are converted to arrays by
           ``loglike_obs``, so lists work.

        Parameters
        ----------
        endog : array_like
            Usually the endogenous response variable.
        mu : array_like
            Usually but not always the fitted mean response variable.
        var_weights : array_like, optional
            1d array of variance (analytic) weights. The default is 1.
        freq_weights : array_like, optional
            1d array of frequency weights. The default is 1.
        scale : float, optional
            The scale parameter. The default is 1.

        Returns
        -------
        ll : float
            The value of the log-likelihood evaluated at
            (endog, mu, var_weights, freq_weights, scale) as defined below.

        Notes
        -----
        Where :math:`ll_i` is the by-observation log-likelihood:

        .. math::
           ll = \sum(ll_i * freq\_weights_i)

        ``ll_i`` is defined for each family. endog and mu are not restricted
        to ``endog`` and ``mu`` respectively.  For instance, you could call
        both ``loglike(endog, endog)`` and ``loglike(endog, mu)`` to get the
        log-likelihood ratio.
        """
        ll_obs = self.loglike_obs(endog, mu, var_weights, scale)
        return np.sum(ll_obs * freq_weights)

    def resid_anscombe(self, endog, mu, var_weights=1.0, scale=1.0):
        r"""
        The Anscombe residuals

        Parameters
        ----------
        endog : array_like
            The endogenous response variable
        mu : array_like
            The inverse of the link function at the linear predicted values.
        var_weights : array_like, optional
            1d array of variance (analytic) weights. The default is 1.
        scale : float, optional
            An optional argument to divide the residuals by sqrt(scale).
            The default is 1.

        Returns
        -------
        resid_anscombe : ndarray
            The Anscombe residuals as defined below.

        See Also
        --------
        statsmodels.genmod.families.family.Family : `resid_anscombe` for the
          individual families for more information

        Notes
        -----
        Anscombe residuals are defined by

        .. math::
           resid\_anscombe_i = \frac{A(y)-A(\mu)}{A'(\mu)\sqrt{Var[\mu]}} *
           \sqrt(var\_weights)

        where :math:`A'(y)=v(y)^{-\frac{1}{3}}` and :math:`v(\mu)` is the
        variance function :math:`Var[y]=\frac{\phi}{w}v(mu)`.
        The transformation :math:`A(y)` makes the residuals more normal
        distributed.
        """
        raise NotImplementedError

    def _clean(self, x):
        """
        Helper function to trim the data so that it is in (0,inf)

        Notes
        -----
        The need for this function was discovered through usage and its
        possible that other families might need a check for validity of the
        domain.
        """
        return np.clip(x, FLOAT_EPS, np.inf)


class Poisson(Family):
    """
    Poisson exponential family.

    Parameters
    ----------
    link : Link, optional
        The default link for the Poisson family is the log link. Available
        links are log, identity, and sqrt. See statsmodels.genmod.families.links for
        more information.
    check_link : bool, optional
        If True (default), then an exception is raised if the link is invalid
        for the family.
        If False, then the link is not checked.

    Attributes
    ----------
    link : Link
        The link function of the Poisson instance.
    variance : varfuncs.Power
        ``variance`` is an instance of
        statsmodels.genmod.families.varfuncs.mu
    valid : list of float
        Not used.

        .. deprecated:: 0.16.0

           ``valid`` is deprecated and will be removed after statsmodels
           0.18 is released.

    See Also
    --------
    statsmodels.genmod.families.family.Family : Parent class for all families.
    :ref:`links` : Further details on links.
    """

    links = [L.Log, L.Identity, L.Sqrt]
    variance = V.mu
    valid = _DeprecatedClassAttribute([0, np.inf])
    safe_links = [
        L.Log,
    ]

    def __init__(self, link=None, check_link=True):
        if link is None:
            link = L.Log()
        super().__init__(link=link, variance=Poisson.variance, check_link=check_link)

    def _resid_dev(self, endog, mu):
        r"""
        Poisson deviance residuals

        Parameters
        ----------
        endog : ndarray
            The endogenous response variable.
        mu : ndarray
            The inverse of the link function at the linear predicted values.

        Returns
        -------
        resid_dev : ndarray
            Deviance residuals as defined below.

        Notes
        -----
        .. math::

           resid\_dev_i = 2 * (endog_i * \ln(endog_i / \mu_i) -
           (endog_i - \mu_i))
        """
        endog_mu = self._clean(endog / mu)
        resid_dev = endog * np.log(endog_mu) - (endog - mu)
        return 2 * resid_dev

    def loglike_obs(self, endog, mu, var_weights=1.0, scale=1.0):
        r"""
        The log-likelihood function for each observation in terms of the fitted
        mean response for the Poisson distribution.

        .. versionchanged:: 0.16.0

           `endog`, `mu` and `var_weights` are converted to arrays, so lists
           work and Series give an ndarray.

        Parameters
        ----------
        endog : array_like
            Usually the endogenous response variable.
        mu : array_like
            Usually but not always the fitted mean response variable.
        var_weights : array_like, optional
            1d array of variance (analytic) weights. The default is 1.
        scale : float, optional
            The scale parameter. The default is 1.

        Returns
        -------
        ll_i : ndarray
            The value of the log-likelihood evaluated at
            (endog, mu, var_weights, scale) as defined below.

        Notes
        -----
        .. math::
            ll_i = var\_weights_i / scale * (endog_i * \ln(\mu_i) - \mu_i -
            \ln \Gamma(endog_i + 1))
        """
        endog = array_like(endog, "endog", dtype=np.floating, mindim=0)
        mu = array_like(mu, "mu", dtype=None, mindim=0)
        var_weights = array_like(var_weights, "var_weights", dtype=None, mindim=0)
        return (
            var_weights / scale * (endog * np.log(mu) - mu - special.gammaln(endog + 1))
        )

    def resid_anscombe(self, endog, mu, var_weights=1.0, scale=1.0):
        r"""
        The Anscombe residuals

        .. versionchanged:: 0.16.0

           `endog`, `mu` and `var_weights` are converted to arrays, so lists
           work and Series give an ndarray.

        Parameters
        ----------
        endog : array_like
            The endogenous response variable
        mu : array_like
            The inverse of the link function at the linear predicted values.
        var_weights : array_like, optional
            1d array of variance (analytic) weights. The default is 1.
        scale : float, optional
            An optional argument to divide the residuals by sqrt(scale).
            The default is 1.

        Returns
        -------
        resid_anscombe : ndarray
            The Anscombe residuals for the Poisson family defined below

        Notes
        -----
        .. math::

           resid\_anscombe_i = (3/2) * (endog_i^{2/3} - \mu_i^{2/3}) /
           \mu_i^{1/6} * \sqrt(var\_weights)
        """
        endog = array_like(endog, "endog", dtype=None, mindim=0)
        mu = array_like(mu, "mu", dtype=None, mindim=0)
        var_weights = array_like(
            var_weights, "var_weights", dtype=np.floating, mindim=0
        )
        resid = (
            (3 / 2.0)
            * (endog ** (2 / 3.0) - mu ** (2 / 3.0))
            / (mu ** (1 / 6.0) * scale**0.5)
        )
        resid *= np.sqrt(var_weights)
        return resid

    def get_distribution(self, mu, scale=1.0, var_weights=1.0):
        r"""
        Frozen Poisson distribution instance for given parameters

        Parameters
        ----------
        mu : array_like
            Usually but not always the fitted mean response variable.
        scale : float, optional
            The scale parameter is ignored.
        var_weights : array_like, optional
            1d array of variance (analytic) weights. The default is 1.
            var_weights are ignored for Poisson.

        Returns
        -------
        dist : scipy.stats distribution
            A frozen scipy.stats.poisson distribution with mean `mu`.
        """

        return stats.poisson(mu)


class Gaussian(Family):
    """
    Gaussian exponential family distribution.

    Parameters
    ----------
    link : Link, optional
        The default link for the Gaussian family is the identity link.
        Available links are log, identity, and inverse.
        See statsmodels.genmod.families.links for more information.
    check_link : bool, optional
        If True (default), then an exception is raised if the link is invalid
        for the family.
        If False, then the link is not checked.

    Attributes
    ----------
    link : Link
        The link function of the Gaussian instance
    variance : varfuncs.VarianceFunction
        ``variance`` is an instance of
        statsmodels.genmod.families.varfuncs.constant

    See Also
    --------
    statsmodels.genmod.families.family.Family : Parent class for all families.
    :ref:`links` : Further details on links.
    """

    links = [L.Log, L.Identity, L.InversePower]
    variance = V.constant
    safe_links = links

    def __init__(self, link=None, check_link=True):
        if link is None:
            link = L.Identity()
        super().__init__(link=link, variance=Gaussian.variance, check_link=check_link)

    def _resid_dev(self, endog, mu):
        r"""
        Gaussian deviance residuals

        Parameters
        ----------
        endog : ndarray
            The endogenous response variable.
        mu : ndarray
            The inverse of the link function at the linear predicted values.

        Returns
        -------
        resid_dev : ndarray
            Deviance residuals as defined below.

        Notes
        -----
        .. math::

           resid\_dev_i = (endog_i - \mu_i) ** 2
        """
        return (endog - mu) ** 2

    def loglike_obs(self, endog, mu, var_weights=1.0, scale=1.0):
        r"""
        The log-likelihood function for each observation in terms of the fitted
        mean response for the Gaussian distribution.

        .. versionchanged:: 0.16.0

           `endog`, `mu` and `var_weights` are converted to arrays, so lists
           work and Series give an ndarray.

        Parameters
        ----------
        endog : array_like
            Usually the endogenous response variable.
        mu : array_like
            Usually but not always the fitted mean response variable.
        var_weights : array_like, optional
            1d array of variance (analytic) weights. The default is 1.
        scale : float, optional
            The scale parameter. The default is 1.

        Returns
        -------
        ll_i : ndarray
            The value of the log-likelihood evaluated at
            (endog, mu, var_weights, scale) as defined below.

        Notes
        -----
        The log-likelihood of observation i is

        .. math::

           ll_i = -1 / 2 * (var\_weights_i * (Y_i - \mu_i)^2 / scale +
                  \log(2 * \pi * scale / var\_weights_i))

        for any link. With the identity link, no weights and the maximum
        likelihood estimate of the scale, :math:`scale = SSR / nobs`, the sum
        is the log-likelihood of the classical OLS model

        .. math::

           llf = -nobs / 2 * (\log(SSR) + (1 + \log(2 \pi / nobs)))

        where

        .. math::

           SSR = \sum_i (Y_i - \mu_i)^2
        """
        endog = array_like(endog, "endog", dtype=None, mindim=0)
        mu = array_like(mu, "mu", dtype=None, mindim=0)
        var_weights = array_like(
            var_weights, "var_weights", dtype=np.floating, mindim=0
        )
        ll_obs = -var_weights * (endog - mu) ** 2 / scale
        ll_obs += -np.log(scale / var_weights) - np.log(2 * np.pi)
        ll_obs /= 2
        return ll_obs

    def resid_anscombe(self, endog, mu, var_weights=1.0, scale=1.0):
        r"""
        The Anscombe residuals

        .. versionchanged:: 0.16.0

           `endog`, `mu` and `var_weights` are converted to arrays, so lists
           work and Series give an ndarray.

        Parameters
        ----------
        endog : array_like
            The endogenous response variable
        mu : array_like
            The inverse of the link function at the linear predicted values.
        var_weights : array_like, optional
            1d array of variance (analytic) weights. The default is 1.
        scale : float, optional
            An optional argument to divide the residuals by sqrt(scale).
            The default is 1.

        Returns
        -------
        resid_anscombe : ndarray
            The Anscombe residuals for the Gaussian family defined below

        Notes
        -----
        For the Gaussian distribution, Anscombe residuals are the same as
        deviance residuals.

        .. math::

           resid\_anscombe_i = (Y_i - \mu_i) / \sqrt{scale} *
           \sqrt(var\_weights)
        """
        endog = array_like(endog, "endog", dtype=None, mindim=0)
        mu = array_like(mu, "mu", dtype=None, mindim=0)
        var_weights = array_like(
            var_weights, "var_weights", dtype=np.floating, mindim=0
        )
        resid = (endog - mu) / scale**0.5
        resid *= np.sqrt(var_weights)
        return resid

    def get_distribution(self, mu, scale, var_weights=1.0):
        r"""
        Frozen Gaussian distribution instance for given parameters

        .. versionchanged:: 0.16.0

           `var_weights` is converted to an array, so lists work for `mu`
           and `var_weights`.

        Parameters
        ----------
        mu : array_like
            Usually but not always the fitted mean response variable.
        scale : float
            The scale parameter is required argument for get_distribution.
        var_weights : array_like, optional
            1d array of variance (analytic) weights. The default is 1.

        Returns
        -------
        dist : scipy.stats distribution
            A frozen scipy.stats.norm distribution with mean `mu` and variance
            ``scale / var_weights``.
        """

        var_weights = array_like(var_weights, "var_weights", dtype=None, mindim=0)
        scale_n = scale / var_weights
        return stats.norm(loc=mu, scale=np.sqrt(scale_n))


class Gamma(Family):
    """
    Gamma exponential family distribution.

    Parameters
    ----------
    link : Link, optional
        The default link for the Gamma family is the inverse link.
        Available links are log, identity, and inverse.
        See statsmodels.genmod.families.links for more information.
    check_link : bool, optional
        If True (default), then an exception is raised if the link is invalid
        for the family.
        If False, then the link is not checked.

    Attributes
    ----------
    link : Link
        The link function of the Gamma instance
    variance : varfuncs.Power
        ``variance`` is an instance of
        statsmodels.genmod.families.varfuncs.mu_squared

    See Also
    --------
    statsmodels.genmod.families.family.Family : Parent class for all families.
    :ref:`links` : Further details on links.
    """

    links = [L.Log, L.Identity, L.InversePower]
    variance = V.mu_squared
    safe_links = [
        L.Log,
    ]

    def __init__(self, link=None, check_link=True):
        if link is None:
            link = L.InversePower()
        super().__init__(link=link, variance=Gamma.variance, check_link=check_link)

    def _resid_dev(self, endog, mu):
        r"""
        Gamma deviance residuals

        Parameters
        ----------
        endog : ndarray
            The endogenous response variable.
        mu : ndarray
            The inverse of the link function at the linear predicted values.

        Returns
        -------
        resid_dev : ndarray
            Deviance residuals as defined below.

        Notes
        -----
        .. math::

           resid\_dev_i = 2 * ((endog_i - \mu_i) / \mu_i -
           \log(endog_i / \mu_i))
        """
        endog_mu = self._clean(endog / mu)
        resid_dev = -np.log(endog_mu) + (endog - mu) / mu
        return 2 * resid_dev

    def loglike_obs(self, endog, mu, var_weights=1.0, scale=1.0):
        r"""
        The log-likelihood function for each observation in terms of the fitted
        mean response for the Gamma distribution.

        .. versionchanged:: 0.16.0

           `endog`, `mu` and `var_weights` are converted to arrays, so lists
           work and Series give an ndarray.

        Parameters
        ----------
        endog : array_like
            Usually the endogenous response variable.
        mu : array_like
            Usually but not always the fitted mean response variable.
        var_weights : array_like, optional
            1d array of variance (analytic) weights. The default is 1.
        scale : float, optional
            The scale parameter. The default is 1.

        Returns
        -------
        ll_i : ndarray
            The value of the log-likelihood evaluated at
            (endog, mu, var_weights, scale) as defined below.

        Notes
        -----
        .. math::

            ll_i = var\_weights_i / scale * (\ln(var\_weights_i * endog_i /
            (scale * \mu_i)) - endog_i / \mu_i) -
            \ln \Gamma(var\_weights_i / scale) - \ln(endog_i)

        **Note on weights parameterization**

        statsmodels follows the SPSS/SAS definition for variance weights:
        Var(endog_i) = scale * mu_i² / var_weights_i — i.e., the effective
        dispersion is scale / var_weights_i.

        McCullagh & Nelder (1989) treat var_weights_i as a pure multiplier
        on the log-likelihood with Var(endog_i) = scale * mu_i². This leads
        to a log-likelihood that differs only by a constant in
        (endog_i, var_weights_i, scale), not mu_i. So estimates of β and
        deviance are identical, but absolute log-likelihood values (e.g., AIC)
        will differ by a constant.

        References
        ----------
        McCullagh, P., and Nelder, J.A. (1989). *Generalized Linear Models*,
        2nd Edition. Chapman & Hall/CRC.
        """
        endog = array_like(endog, "endog", dtype=np.floating, mindim=0)
        mu = array_like(mu, "mu", dtype=None, mindim=0)
        var_weights = array_like(var_weights, "var_weights", dtype=None, mindim=0)
        endog_mu = self._clean(endog / mu)
        weight_scale = var_weights / scale
        ll_obs = weight_scale * np.log(weight_scale * endog_mu)
        ll_obs -= weight_scale * endog_mu
        ll_obs -= special.gammaln(weight_scale) + np.log(endog)
        return ll_obs

        # in Stata scale is set to equal 1 for reporting llf
        # in R it's the dispersion, though there is a loss of precision vs.
        # our results due to an assumed difference in implementation

    def resid_anscombe(self, endog, mu, var_weights=1.0, scale=1.0):
        r"""
        The Anscombe residuals

        .. versionchanged:: 0.16.0

           `endog`, `mu` and `var_weights` are converted to arrays, so lists
           work and Series give an ndarray.

        Parameters
        ----------
        endog : array_like
            The endogenous response variable
        mu : array_like
            The inverse of the link function at the linear predicted values.
        var_weights : array_like, optional
            1d array of variance (analytic) weights. The default is 1.
        scale : float, optional
            An optional argument to divide the residuals by sqrt(scale).
            The default is 1.

        Returns
        -------
        resid_anscombe : ndarray
            The Anscombe residuals for the Gamma family defined below

        Notes
        -----
        .. math::

           resid\_anscombe_i = 3 * (endog_i^{1/3} - \mu_i^{1/3}) / \mu_i^{1/3}
           / \sqrt{scale} * \sqrt(var\_weights)
        """
        endog = array_like(endog, "endog", dtype=None, mindim=0)
        mu = array_like(mu, "mu", dtype=None, mindim=0)
        var_weights = array_like(
            var_weights, "var_weights", dtype=np.floating, mindim=0
        )
        resid = (
            3 * (endog ** (1 / 3.0) - mu ** (1 / 3.0)) / mu ** (1 / 3.0) / scale**0.5
        )
        resid *= np.sqrt(var_weights)
        return resid

    def get_distribution(self, mu, scale, var_weights=1.0):
        r"""
        Frozen Gamma distribution instance for given parameters

        .. versionchanged:: 0.16.0

           `var_weights` is converted to an array, so lists work for `mu`
           and `var_weights`.

        Parameters
        ----------
        mu : array_like
            Usually but not always the fitted mean response variable.
        scale : float
            The scale parameter is required argument for get_distribution.
        var_weights : array_like, optional
            1d array of variance (analytic) weights. The default is 1.

        Returns
        -------
        dist : scipy.stats distribution
            A frozen scipy.stats.gamma distribution with mean `mu` and variance
            ``scale / var_weights * mu**2``.
        """
        var_weights = array_like(var_weights, "var_weights", dtype=None, mindim=0)
        # combine var_weights with scale
        scale_ = scale / var_weights
        shape = 1 / scale_
        scale_g = mu * scale_
        return stats.gamma(shape, scale=scale_g)


class Binomial(Family):
    """
    Binomial exponential family distribution.

    Parameters
    ----------
    link : Link, optional
        The default link for the Binomial family is the logit link.
        Available links are logit, probit, cauchy, log, logc, cloglog, loglog
        and identity, and CDFLink and the other subclasses of Logit.
        See statsmodels.genmod.families.links for more information.
    check_link : bool, optional
        If True (default), then an exception is raised if the link is invalid
        for the family.
        If False, then the link is not checked.

    Attributes
    ----------
    link : Link
        The link function of the Binomial instance
    variance : varfuncs.Binomial
        ``variance`` is an instance of
        statsmodels.genmod.families.varfuncs.binary

    See Also
    --------
    statsmodels.genmod.families.family.Family : Parent class for all families.
    :ref:`links` : Further details on links.

    Notes
    -----
    endog for Binomial can be specified in one of three ways:
    A 1d array of 0 or 1 values, indicating failure or success
    respectively.
    A 2d array, with two columns. The first column represents the
    success count and the second column represents the failure
    count.
    A 1d array of proportions, indicating the proportion of
    successes, with parameter `var_weights` containing the
    number of trials for each row.
    """

    links = [
        L.Logit,
        L.Probit,
        L.Cauchy,
        L.Log,
        L.LogC,
        L.CLogLog,
        L.LogLog,
        L.Identity,
    ]
    variance = V.binary  # this is not used below in an effort to include n

    # Other safe links, e.g., cloglog and probit are subclasses
    safe_links = [L.Logit, L.CDFLink]

    def __init__(self, link=None, check_link=True):  # , n=1.):
        if link is None:
            link = L.Logit()
        # TODO: it *should* work for a constant n>1 actually, if freq_weights
        # is equal to n
        self.n = 1
        # overwritten by initialize if needed but always used to initialize
        # variance since endog is assumed/forced to be (0,1)
        super().__init__(
            link=link, variance=V.Binomial(n=self.n), check_link=check_link
        )

    def starting_mu(self, y):
        r"""
        The starting values for the IRLS algorithm for the Binomial family.

        .. versionchanged:: 0.16.0

           `y` is converted to an array, so a list works and a Series gives
           an ndarray.

        Parameters
        ----------
        y : array_like
            The untransformed response variable, the proportion of successes.

        Returns
        -------
        mu_0 : ndarray
            The first guess of the mean of the response variable.

        Notes
        -----
        A good choice for the binomial family is :math:`\mu_0 = (Y_i + 0.5)/2`
        """
        y = array_like(y, "y", dtype=None, mindim=0)
        return (y + 0.5) / 2

    def initialize(self, endog, freq_weights):
        """
        Initialize the response variable.

        .. versionchanged:: 0.16.0

           `endog` is converted to an array, so a list works.

        Parameters
        ----------
        endog : array_like
            Endogenous response variable, 1d or 2d with two columns
        freq_weights : ndarray
            1d array of frequency weights. It is not used.

        Returns
        -------
        endog : ndarray
            If `endog` is 1d, `endog` unchanged. If `endog` is a 2d array, the
            input is assumed to be in the format (successes, failures) and
            successes / (successes + failures) is returned.
        n_trials : ndarray
            The number of trials of each observation, ones if `endog` is 1d
            and successes + failures if it is 2d. `n` is set to it in the
            2d case.

        Raises
        ------
        ValueError
            If `endog` has more than two columns.
        """
        endog = array_like(endog, "endog", dtype=None)
        # if not np.all(np.asarray(freq_weights) == 1):
        #     self.variance = V.Binomial(n=freq_weights)
        if endog.ndim > 1 and endog.shape[1] > 2:
            raise ValueError(
                "endog has more than 2 columns. The Binomial "
                "link supports either a single response variable "
                "or a paired response variable."
            )
        elif endog.ndim > 1 and endog.shape[1] > 1:
            y = endog[:, 0]
            # overwrite self.freq_weights for deviance below
            self.n = endog.sum(1)
            return y * 1.0 / self.n, self.n
        else:
            return endog, np.ones(endog.shape[0])

    def _resid_dev(self, endog, mu):
        r"""
        Binomial deviance residuals

        Parameters
        ----------
        endog : ndarray
            The endogenous response variable.
        mu : ndarray
            The inverse of the link function at the linear predicted values.

        Returns
        -------
        resid_dev : ndarray
            Deviance residuals as defined below.

        Notes
        -----
        .. math::

           resid\_dev_i = 2 * n * (endog_i * \ln(endog_i /\mu_i) +
           (1 - endog_i) * \ln((1 - endog_i) / (1 - \mu_i)))
        """
        endog_mu = self._clean(endog / (mu + 1e-20))
        n_endog_mu = self._clean((1.0 - endog) / (1.0 - mu + 1e-20))
        resid_dev = endog * np.log(endog_mu) + (1 - endog) * np.log(n_endog_mu)
        return 2 * self.n * resid_dev

    def loglike_obs(self, endog, mu, var_weights=1.0, scale=1.0):
        r"""
        The log-likelihood function for each observation in terms of the fitted
        mean response for the Binomial distribution.

        .. versionchanged:: 0.16.0

           The log-likelihood is divided by `scale`, as for the Poisson and
           negative binomial families. Before, `scale` was ignored.

        .. versionchanged:: 0.16.0

           `endog`, `mu` and `var_weights` are converted to arrays, so lists
           work and Series give an ndarray.

        Parameters
        ----------
        endog : array_like
            Usually the endogenous response variable.
        mu : array_like
            Usually but not always the fitted mean response variable.
        var_weights : array_like, optional
            1d array of variance (analytic) weights. The default is 1.
        scale : float, optional
            The scale parameter. The default is 1.

        Returns
        -------
        ll_i : ndarray
            The value of the log-likelihood evaluated at
            (endog, mu, var_weights, scale) as defined below.

        Notes
        -----
        If the endogenous variable is binary:

        .. math::

         ll_i = var\_weights_i / scale * (y_i * \log(\mu_i/(1-\mu_i)) +
               \log(1-\mu_i))

        If the endogenous variable is binomial:

        .. math::

           ll_i = var\_weights_i / scale * (\ln \Gamma(n+1) -
                  \ln \Gamma(y_i + 1) - \ln \Gamma(n_i - y_i +1) + y_i *
                  \log(\mu_i / (n_i - \mu_i)) + n * \log(1 - \mu_i/n_i))

        where :math:`y_i = Y_i * n_i` with :math:`Y_i` and :math:`n_i` as
        defined in Binomial initialize.  This simply makes :math:`y_i` the
        original number of successes.
        """
        endog = array_like(endog, "endog", dtype=None, mindim=0)
        mu = array_like(mu, "mu", dtype=None, mindim=0)
        var_weights = array_like(var_weights, "var_weights", dtype=None, mindim=0)
        n = self.n  # Number of trials
        y = endog * n  # Number of successes

        # note that mu is still in (0,1), i.e., not converted back
        return (
            special.gammaln(n + 1)
            - special.gammaln(y + 1)
            - special.gammaln(n - y + 1)
            + y * np.log((mu + 1e-20) / (1 - mu + 1e-20))
            + n * np.log(1 - mu + 1e-20)
        ) * (var_weights / scale)

    def resid_anscombe(self, endog, mu, var_weights=1.0, scale=1.0):
        r"""
        The Anscombe residuals

        .. versionchanged:: 0.16.0

           `endog`, `mu` and `var_weights` are converted to arrays, so lists
           work and Series give an ndarray.

        Parameters
        ----------
        endog : array_like
            The endogenous response variable
        mu : array_like
            The inverse of the link function at the linear predicted values.
        var_weights : array_like, optional
            1d array of variance (analytic) weights. The default is 1.
        scale : float, optional
            An optional argument to divide the residuals by sqrt(scale).
            The default is 1.

        Returns
        -------
        resid_anscombe : ndarray
            The Anscombe residuals as defined below.

        Notes
        -----
        .. math::

            n^{2/3}*(cox\_snell(endog)-cox\_snell(mu)) /
            (mu*(1-mu/n)*scale^3)^{1/6} * \sqrt(var\_weights)

        where cox_snell is defined as
        cox_snell(x) = betainc(2/3., 2/3., x)*betainc(2/3.,2/3.)
        where betainc is the incomplete beta function as defined in scipy,
        which uses a regularized version (with the unregularized version, one
        would just have :math:`cox_snell(x) = Betainc(2/3., 2/3., x)`).

        The name 'cox_snell' is idiosyncratic and is simply used for
        convenience following the approach suggested in Cox and Snell (1968).
        Further note that
        :math:`cox\_snell(x) = \frac{3}{2}*x^{2/3} *
        hyp2f1(2/3.,1/3.,5/3.,x)`
        where hyp2f1 is the hypergeometric 2f1 function.  The Anscombe
        residuals are sometimes defined in the literature using the
        hyp2f1 formulation.  Both betainc and hyp2f1 can be found in scipy.

        References
        ----------
        Anscombe, FJ. (1953) "Contribution to the discussion of H. Hotelling's
            paper." Journal of the Royal Statistical Society B. 15, 229-30.

        Cox, DR and Snell, EJ. (1968) "A General Definition of Residuals."
            Journal of the Royal Statistical Society B. 30, 248-75.
        """
        endog = array_like(endog, "endog", dtype=None, mindim=0)
        mu = array_like(mu, "mu", dtype=None, mindim=0)
        var_weights = array_like(
            var_weights, "var_weights", dtype=np.floating, mindim=0
        )
        endog = endog * self.n  # convert back to successes
        mu = mu * self.n  # convert back to successes

        def cox_snell(x):
            return special.betainc(2 / 3.0, 2 / 3.0, x) * special.beta(2 / 3.0, 2 / 3.0)

        resid = (
            self.n ** (2 / 3.0)
            * (cox_snell(endog * 1.0 / self.n) - cox_snell(mu * 1.0 / self.n))
            / (mu * (1 - mu * 1.0 / self.n) * scale**3) ** (1 / 6.0)
        )
        resid *= np.sqrt(var_weights)
        return resid

    def get_distribution(self, mu, scale=1.0, var_weights=1.0, n_trials=1):
        r"""
        Frozen Binomial distribution instance for given parameters

        Parameters
        ----------
        mu : array_like
            Usually but not always the fitted mean response variable.
        scale : float, optional
            The scale parameter is ignored.
        var_weights : array_like, optional
            1d array of variance (analytic) weights. The default is 1.
            var_weights are ignored for Binomial.
        n_trials : int or array_like, optional
            Number of trials for the binomial distribution, a scalar or one
            per observation. The default is 1 which corresponds to a Bernoulli
            random variable.

        Returns
        -------
        dist : scipy.stats distribution
            A frozen scipy.stats.binom distribution with `n_trials` trials and
            success probability `mu`.
        """

        return stats.binom(n=n_trials, p=mu)


class InverseGaussian(Family):
    """
    InverseGaussian exponential family.

    Parameters
    ----------
    link : Link, optional
        The default link for the inverse Gaussian family is the
        inverse squared link.
        Available links are InverseSquared, Inverse, Log, and Identity.
        See statsmodels.genmod.families.links for more information.
    check_link : bool, optional
        If True (default), then an exception is raised if the link is invalid
        for the family.
        If False, then the link is not checked.

    Attributes
    ----------
    link : Link
        The link function of the inverse Gaussian instance
    variance : varfuncs.Power
        ``variance`` is an instance of
        statsmodels.genmod.families.varfuncs.mu_cubed

    See Also
    --------
    statsmodels.genmod.families.family.Family : Parent class for all families.
    :ref:`links` : Further details on links.

    Notes
    -----
    The inverse Gaussian distribution is sometimes referred to in the
    literature as the Wald distribution.
    """

    links = [L.InverseSquared, L.InversePower, L.Identity, L.Log]
    variance = V.mu_cubed
    safe_links = [
        L.InverseSquared,
        L.Log,
    ]

    def __init__(self, link=None, check_link=True):
        if link is None:
            link = L.InverseSquared()
        super().__init__(
            link=link, variance=InverseGaussian.variance, check_link=check_link
        )

    def _resid_dev(self, endog, mu):
        r"""
        Inverse Gaussian deviance residuals

        Parameters
        ----------
        endog : ndarray
            The endogenous response variable.
        mu : ndarray
            The inverse of the link function at the linear predicted values.

        Returns
        -------
        resid_dev : ndarray
            Deviance residuals as defined below.

        Notes
        -----
        .. math::

           resid\_dev_i = 1 / (endog_i * \mu_i^2) * (endog_i - \mu_i)^2
        """
        return 1.0 / (endog * mu**2) * (endog - mu) ** 2

    def loglike_obs(self, endog, mu, var_weights=1.0, scale=1.0):
        r"""
        The log-likelihood function for each observation in terms of the fitted
        mean response for the Inverse Gaussian distribution.

        .. versionchanged:: 0.16.0

           `endog`, `mu` and `var_weights` are converted to arrays, so lists
           work and Series give an ndarray.

        Parameters
        ----------
        endog : array_like
            Usually the endogenous response variable.
        mu : array_like
            Usually but not always the fitted mean response variable.
        var_weights : array_like, optional
            1d array of variance (analytic) weights. The default is 1.
        scale : float, optional
            The scale parameter. The default is 1.

        Returns
        -------
        ll_i : ndarray
            The value of the log-likelihood evaluated at
            (endog, mu, var_weights, scale) as defined below.

        Notes
        -----
        .. math::

           ll_i = -1/2 * (var\_weights_i * (endog_i - \mu_i)^2 /
           (scale * endog_i * \mu_i^2) + \ln(scale * endog_i^3 /
           var\_weights_i) + \ln(2 * \pi))
        """
        endog = array_like(endog, "endog", dtype=np.floating, mindim=0)
        mu = array_like(mu, "mu", dtype=None, mindim=0)
        var_weights = array_like(
            var_weights, "var_weights", dtype=np.floating, mindim=0
        )
        ll_obs = -var_weights * (endog - mu) ** 2 / (scale * endog * mu**2)
        ll_obs += -np.log(scale * endog**3 / var_weights) - np.log(2 * np.pi)
        ll_obs /= 2
        return ll_obs

    def resid_anscombe(self, endog, mu, var_weights=1.0, scale=1.0):
        r"""
        The Anscombe residuals

        .. versionchanged:: 0.16.0

           `endog`, `mu` and `var_weights` are converted to arrays, so lists
           work and Series give an ndarray.

        Parameters
        ----------
        endog : array_like
            The endogenous response variable
        mu : array_like
            The inverse of the link function at the linear predicted values.
        var_weights : array_like, optional
            1d array of variance (analytic) weights. The default is 1.
        scale : float, optional
            An optional argument to divide the residuals by sqrt(scale).
            The default is 1.

        Returns
        -------
        resid_anscombe : ndarray
            The Anscombe residuals for the inverse Gaussian distribution  as
            defined below

        Notes
        -----
        .. math::

           resid\_anscombe_i = \log(Y_i / \mu_i) / \sqrt{\mu_i * scale} *
           \sqrt(var\_weights)
        """
        endog = array_like(endog, "endog", dtype=None, mindim=0)
        mu = array_like(mu, "mu", dtype=None, mindim=0)
        var_weights = array_like(
            var_weights, "var_weights", dtype=np.floating, mindim=0
        )
        resid = np.log(endog / mu) / np.sqrt(mu * scale)
        resid *= np.sqrt(var_weights)
        return resid

    def get_distribution(self, mu, scale, var_weights=1.0):
        r"""
        Frozen Inverse Gaussian distribution instance for given parameters

        .. versionchanged:: 0.16.0

           `var_weights` is converted to an array, so lists work for `mu`
           and `var_weights`.

        Parameters
        ----------
        mu : array_like
            Usually but not always the fitted mean response variable.
        scale : float
            The scale parameter is required argument for get_distribution.
        var_weights : array_like, optional
            1d array of variance (analytic) weights. The default is 1.

        Returns
        -------
        dist : scipy.stats distribution
            A frozen scipy.stats.invgauss distribution with mean `mu` and
            variance ``scale / var_weights * mu**3``.
        """
        var_weights = array_like(var_weights, "var_weights", dtype=None, mindim=0)
        # combine var_weights with scale
        scale_ = scale / var_weights
        mu_ig = mu * scale_
        return stats.invgauss(mu_ig, scale=1 / scale_)


class NegativeBinomial(Family):
    r"""
    Negative Binomial exponential family (corresponds to NB2).

    Parameters
    ----------
    link : Link, optional
        The default link for the negative binomial family is the log link.
        Available links are log, cloglog, identity, nbinom and power.
        See statsmodels.genmod.families.links for more information.
    alpha : float, optional
        The ancillary parameter for the negative binomial distribution.
        For now ``alpha`` is assumed to be nonstochastic.  If it is not
        given, the value 1 is used and a ValueWarning is issued.
        Permissible values are usually assumed to be between .01 and 2.
    check_link : bool, optional
        If True (default), then an exception is raised if the link is invalid
        for the family.
        If False, then the link is not checked.

    Attributes
    ----------
    link : Link
        The link function of the negative binomial instance
    variance : varfuncs.NegativeBinomial
        ``variance`` is an instance of
        statsmodels.genmod.families.varfuncs.NegativeBinomial with the
        ``alpha`` of the family.
    alpha : float
        The ancillary parameter.

    See Also
    --------
    statsmodels.genmod.families.family.Family : Parent class for all families.
    :ref:`links` : Further details on links.

    Notes
    -----
    Parameterization for :math:`y=0, 1, 2, \ldots` is

    .. math::

       f(y) = \frac{\Gamma(y+\frac{1}{\alpha})}{y!\Gamma(\frac{1}{\alpha})}
              \left(\frac{1}{1+\alpha\mu}\right)^{\frac{1}{\alpha}}
              \left(\frac{\alpha\mu}{1+\alpha\mu}\right)^y

    with :math:`E[Y]=\mu\,` and :math:`Var[Y]=\mu+\alpha\mu^2`.
    """

    links = [L.Log, L.CLogLog, L.Identity, L.NegativeBinomial, L.Power]
    variance = V.nbinom
    safe_links = [
        L.Log,
    ]

    def __init__(self, link=None, alpha=None, check_link=True):
        if alpha is None:
            alpha = 1.0
            warnings.warn(
                "Negative binomial dispersion parameter alpha not "
                f"set. Using default value alpha={alpha}.",
                ValueWarning,
                stacklevel=_stacklevel_outside_statsmodels(),
            )
        self.alpha = 1.0 * alpha  # make it at least float
        if link is None:
            link = L.Log()
        super().__init__(
            link=link,
            variance=V.NegativeBinomial(alpha=self.alpha),
            check_link=check_link,
        )

    def _resid_dev(self, endog, mu):
        r"""
        Negative Binomial deviance residuals

        Parameters
        ----------
        endog : ndarray
            The endogenous response variable.
        mu : ndarray
            The inverse of the link function at the linear predicted values.

        Returns
        -------
        resid_dev : ndarray
            Deviance residuals as defined below.

        Notes
        -----
        .. math::

            resid_dev_i = 2 * (endog_i * \ln(endog_i /
            \mu_i) - (endog_i + 1 / \alpha) * \ln((endog_i + 1 / \alpha) /
            (\mu_i + 1 / \alpha)))
        """
        endog_mu = self._clean(endog / mu)
        endog_alpha = endog + 1 / self.alpha
        mu_alpha = mu + 1 / self.alpha
        resid_dev = endog * np.log(endog_mu)
        resid_dev -= endog_alpha * np.log(endog_alpha / mu_alpha)
        return 2 * resid_dev

    def loglike_obs(self, endog, mu, var_weights=1.0, scale=1.0):
        r"""
        The log-likelihood function for each observation in terms of the fitted
        mean response for the Negative Binomial distribution.

        .. versionchanged:: 0.16.0

           `endog`, `mu` and `var_weights` are converted to arrays, so lists
           work and Series give an ndarray.

        Parameters
        ----------
        endog : array_like
            Usually the endogenous response variable.
        mu : array_like
            Usually but not always the fitted mean response variable.
        var_weights : array_like, optional
            1d array of variance (analytic) weights. The default is 1.
        scale : float, optional
            The scale parameter. The default is 1.

        Returns
        -------
        ll_i : ndarray
            The value of the log-likelihood evaluated at
            (endog, mu, var_weights, scale) as defined below.

        Notes
        -----
        Defined as:

        .. math::

           ll_i = var\_weights_i / scale * (Y_i * \log{(\alpha * \mu_i /
                  (1 + \alpha * \mu_i))} - \log{(1 + \alpha * \mu_i)}/
                  \alpha + Constant)

        where :math:`Constant` is defined as:

        .. math::

           Constant = \ln \Gamma{(Y_i + 1/ \alpha )} - \ln \Gamma(Y_i + 1) -
                      \ln \Gamma{(1/ \alpha )}
        """
        endog = array_like(endog, "endog", dtype=np.floating, mindim=0)
        mu = array_like(mu, "mu", dtype=None, mindim=0)
        var_weights = array_like(var_weights, "var_weights", dtype=None, mindim=0)
        ll_obs = endog * np.log(self.alpha * mu)
        ll_obs -= (endog + 1 / self.alpha) * np.log(1 + self.alpha * mu)
        ll_obs += special.gammaln(endog + 1 / self.alpha)
        ll_obs -= special.gammaln(1 / self.alpha)
        ll_obs -= special.gammaln(endog + 1)
        return var_weights / scale * ll_obs

    def resid_anscombe(self, endog, mu, var_weights=1.0, scale=1.0):
        r"""
        The Anscombe residuals

        .. versionchanged:: 0.16.0

           `endog`, `mu` and `var_weights` are converted to arrays, so lists
           work and Series give an ndarray.

        Parameters
        ----------
        endog : array_like
            The endogenous response variable
        mu : array_like
            The inverse of the link function at the linear predicted values.
        var_weights : array_like, optional
            1d array of variance (analytic) weights. The default is 1.
        scale : float, optional
            An optional argument to divide the residuals by sqrt(scale).
            The default is 1.

        Returns
        -------
        resid_anscombe : ndarray
            The Anscombe residuals as defined below.

        Notes
        -----
        Anscombe residuals for Negative Binomial are the same as for Binomial
        upon setting :math:`n=-\frac{1}{\alpha}`. Due to the negative value of
        :math:`-\alpha*Y` the representation with the hypergeometric function
        :math:`H2F1(x) =  hyp2f1(2/3.,1/3.,5/3.,x)` is advantageous

        .. math::

            resid\_anscombe_i = \frac{3}{2} *
            (Y_i^(2/3)*H2F1(-\alpha*Y_i) - \mu_i^(2/3)*H2F1(-\alpha*\mu_i))
            / (\mu_i * (1+\alpha*\mu_i) * scale^3)^(1/6) * \sqrt(var\_weights)

        Note that for the (unregularized) Beta function, one has
        :math:`Beta(z,a,b) = z^a/a * H2F1(a,1-b,a+1,z)`
        """
        endog = array_like(endog, "endog", dtype=None, mindim=0)
        mu = array_like(mu, "mu", dtype=None, mindim=0)
        var_weights = array_like(
            var_weights, "var_weights", dtype=np.floating, mindim=0
        )

        def hyp2f1(x):
            return special.hyp2f1(2 / 3.0, 1 / 3.0, 5 / 3.0, x)

        resid = (
            3
            / 2.0
            * (
                endog ** (2 / 3.0) * hyp2f1(-self.alpha * endog)
                - mu ** (2 / 3.0) * hyp2f1(-self.alpha * mu)
            )
            / (mu * (1 + self.alpha * mu) * scale**3) ** (1 / 6.0)
        )
        resid *= np.sqrt(var_weights)
        return resid

    def get_distribution(self, mu, scale=1.0, var_weights=1.0):
        r"""
        Frozen NegativeBinomial distribution instance for given parameters

        .. versionchanged:: 0.16.0

           `mu` is converted to an array, so a list works.

        Parameters
        ----------
        mu : array_like
            Usually but not always the fitted mean response variable.
        scale : float, optional
            The scale parameter is ignored.
        var_weights : array_like, optional
            1d array of variance (analytic) weights. The default is 1.
            var_weights are ignored for NegativeBinomial.

        Returns
        -------
        dist : scipy.stats distribution
            A frozen scipy.stats.nbinom distribution with mean `mu` and
            variance ``mu + alpha * mu**2``.
        """
        mu = array_like(mu, "mu", dtype=None, mindim=0)
        size = 1.0 / self.alpha
        prob = size / (size + mu)
        return stats.nbinom(size, prob)


class Tweedie(Family):
    """
    Tweedie family.

    Parameters
    ----------
    link : Link, optional
        The default link for the Tweedie family is the log link.
        Available links are log, Power and any aliases of power.
        See statsmodels.genmod.families.links for more information.
    var_power : float, optional
        The variance power. The default is 1.
    eql : bool, optional
        If True, the Extended Quasi-Likelihood is used, else the
        likelihood is used. The default is False.
        In both cases, for likelihood computations the var_power
        must be between 1 and 2: with eql=True another var_power raises a
        ValueError, with eql=False the log-likelihood is NaN.
    check_link : bool, optional
        If True (default), then an exception is raised if the link is invalid
        for the family.
        If False, then the link is not checked.

    Attributes
    ----------
    link : Link
        The link function of the Tweedie instance
    variance : varfuncs.Power
        ``variance`` is an instance of
        statsmodels.genmod.families.varfuncs.Power
    var_power : float
        The power parameter of the variance function.
    eql : bool
        Whether the Extended Quasi-Likelihood is used.

    See Also
    --------
    statsmodels.genmod.families.family.Family : Parent class for all families.
    :ref:`links` : Further details on links.

    Notes
    -----
    The log-likelihood with eql=False is the Poisson log-likelihood for
    var_power 1, the Gamma log-likelihood for var_power 2, and the compound
    Poisson-gamma log-likelihood, evaluated as a series, for var_power between
    1 and 2. The variance power can be estimated using the
    ``estimate_tweedie_power`` method of the
    statsmodels.genmod.generalized_linear_model.GLM class.

    .. versionchanged:: 0.16.0

       ``loglike_obs`` and ``loglike`` convert integer and boolean `endog` and
       `var_weights` to double. With ``eql=True`` the log of int8 and uint8 `endog` was
       half precision.
    """

    links = [L.Log, L.Power]
    variance = V.Power(power=1.5)
    safe_links = [L.Log, L.Power]

    def __init__(self, link=None, var_power=1.0, eql=False, check_link=True):
        self.var_power = var_power
        self.eql = eql
        if eql and (var_power < 1 or var_power > 2):
            raise ValueError(
                "Tweedie: if EQL=True then var_power must fall between 1 and 2"
            )
        if link is None:
            link = L.Log()
        super().__init__(
            link=link, variance=V.Power(power=var_power * 1.0), check_link=check_link
        )

    def _resid_dev(self, endog, mu):
        r"""
        Tweedie deviance residuals

        Parameters
        ----------
        endog : ndarray
            The endogenous response variable.
        mu : ndarray
            The inverse of the link function at the linear predicted values.

        Returns
        -------
        resid_dev : ndarray
            Deviance residuals as defined below.

        Notes
        -----
        When :math:`p = 1`,

        .. math::

            dev_i = \mu_i

        when :math:`endog_i = 0` and

        .. math::

            dev_i = endog_i * \log(endog_i / \mu_i) + (\mu_i - endog_i)

        otherwise.

        When :math:`p = 2`,

        .. math::

            dev_i =  (endog_i - \mu_i) / \mu_i - \log(endog_i / \mu_i)

        For all other p,

        .. math::

            dev_i = endog_i^{2 - p} / ((1 - p) * (2 - p)) -
                    endog_i * \mu_i^{1 - p} / (1 - p) + \mu_i^{2 - p} /
                    (2 - p)

        The deviance residual is then

        .. math::

            resid\_dev_i = 2 * dev_i
        """
        p = self.var_power
        if p == 1:
            # xlogy is 0 at endog = 0, so the unit deviance is mu there
            dev = special.xlogy(endog, endog / mu) + (mu - endog)
        elif p == 2:
            endog1 = self._clean(endog)
            dev = ((endog - mu) / mu) - np.log(endog1 / mu)
        else:
            dev = (
                endog ** (2 - p) / ((1 - p) * (2 - p))
                - endog * mu ** (1 - p) / (1 - p)
                + mu ** (2 - p) / (2 - p)
            )
        return 2 * dev

    def loglike_obs(self, endog, mu, var_weights=1.0, scale=1.0):
        r"""
        The log-likelihood function for each observation in terms of the fitted
        mean response for the Tweedie distribution.

        .. versionchanged:: 0.16.0

           `mu` and `var_weights` are converted to arrays, as `endog` was, so
           lists work and Series give an ndarray.

        Parameters
        ----------
        endog : array_like
            Usually the endogenous response variable.
        mu : array_like
            Usually but not always the fitted mean response variable.
        var_weights : array_like, optional
            1d array of variance (analytic) weights. The default is 1.
        scale : float, optional
            The scale parameter. The default is 1.

        Returns
        -------
        ll_i : ndarray
            The value of the log-likelihood evaluated at
            (endog, mu, var_weights, scale) as defined below.

        Notes
        -----
        For var_power 1 and 2 the Poisson and the Gamma log-likelihoods are
        returned, also if eql is True. Otherwise, if eql is True, the Extended
        Quasi-Likelihood is used. If eql is False, the full log-likelihood is
        used for var_power between 1 and 2, the log of the compound
        Poisson-gamma density evaluated as a series (Dunn and Smyth, 2005),
        and NaN is returned for other values of var_power.

        The Extended Quasi-Likelihood of Nelder and Pregibon (1987) is

        .. math::

            -\frac{1}{2} \log(2 \pi \phi V(y)) - \frac{d(y, \mu)}{2 \phi}

        with :math:`V(y) = y^p`. The first term is infinite at :math:`y = 0`.
        For :math:`1 < p < 2` a zero has probability
        :math:`\exp(-\mu^{2 - p} / (\phi (2 - p)))`, and the second term
        is exactly the log of that probability at :math:`y = 0`. Zero
        observations therefore use only the second term, which agrees with
        the full likelihood (``eql=False``) at zeros.

        For :math:`y > 0` the EQL is an approximation to the density, not the
        density itself. The log-likelihood, the AIC and the BIC of a fit with
        ``eql=True`` are therefore not comparable with those of a fit with
        ``eql=False`` or of a model with another family. For example, with
        simulated compound Poisson-gamma data (400 observations, 9% to 43%
        zeros), the EQL log-likelihood of the fitted model is 49 to 114 units
        larger than the one with ``eql=False`` for ``var_power`` between 1.2
        and 1.8.

        References
        ----------
        PK Dunn, GK Smyth (2005).  Series evaluation of Tweedie exponential
        dispersion model densities.  Statistics and Computing 15,
        pp 267-280.

        R Kaas (2005).  Compound Poisson Distributions and GLM's -- Tweedie's
        Distribution.
        https://core.ac.uk/download/pdf/6347266.pdf#page=11

        JA Nelder, D Pregibon (1987).  An extended quasi-likelihood function.
        Biometrika 74:2, pp 221-232.  https://www.jstor.org/stable/2336136
        """
        mu = array_like(mu, "mu", dtype=None, mindim=0)
        var_weights = array_like(
            var_weights, "var_weights", dtype=np.floating, mindim=0
        )
        p = self.var_power
        endog = array_like(endog, "endog", dtype=np.floating, mindim=0)
        if p == 1:
            return Poisson().loglike_obs(
                endog=endog, mu=mu, var_weights=var_weights, scale=scale
            )
        elif p == 2:
            return Gamma().loglike_obs(
                endog=endog, mu=mu, var_weights=var_weights, scale=scale
            )

        if not self.eql:
            if p < 1 or p > 2:
                # We have not yet implemented the actual likelihood
                return np.nan

            # See: Dunn, Smyth (2004) "Series evaluation of Tweedie
            # exponential dispersion model densities"
            # pdf(y, mu, p, phi) = f(y, theta, phi)
            # = c(y, phi) * exp(1/phi (y theta - kappa(theta)))
            # kappa = cumulant function
            # theta = function of expectation mu and power p
            # alpha = (2-p)/(1-p)
            # phi = scale
            # for 1<p<2:
            # c(y, phi) = 1/y * wright_bessel(a, b, x)
            # a = -alpha
            # b = 0
            # x = (p-1)**alpha/(2-p) / y**alpha / phi**(1-alpha)
            scale = scale / var_weights
            theta = mu ** (1 - p) / (1 - p)
            kappa = mu ** (2 - p) / (2 - p)
            alpha = (2 - p) / (1 - p)

            ll_obs = (endog * theta - kappa) / scale
            shape = np.shape(ll_obs)
            endog, ll_obs = np.atleast_1d(endog, ll_obs)
            idx = endog > 0
            if np.any(idx):
                endog = endog[idx]
                if not np.isscalar(scale):
                    scale = scale[idx]
                x = ((p - 1) * scale / endog) ** alpha
                x /= (2 - p) * scale
                if PLATFORM_32 or SP_LT_115:
                    # log_wright_bessel is inaccurate on WASM/32 bit, first
                    # available in SciPy 1.14.0 and wrong for some arguments
                    # in SciPy 1.14 (for example a=1, b=0, x=2)
                    wb = special.wright_bessel(-alpha, 0, x)
                    ll_obs[idx] += np.log(1 / endog * wb)
                else:
                    ll_obs[idx] += np.log(1 / endog) + special.log_wright_bessel(-alpha, 0, x)
            return ll_obs.reshape(shape)[()]
        else:
            # Equations 4 of Kaas
            # The normalizing term is a density term; a zero is a point mass
            # whose exact log probability is the deviance term below.
            is_zero = endog == 0
            llf = np.log(2 * np.pi * scale) + p * np.log(np.where(is_zero, 1, endog))
            llf -= np.log(var_weights)
            llf /= -2
            llf = np.where(is_zero, 0, llf)
            u = (
                endog ** (2 - p)
                - (2 - p) * endog * mu ** (1 - p)
                + (1 - p) * mu ** (2 - p)
            )
            u *= var_weights / (scale * (1 - p) * (2 - p))

        return llf - u

    def resid_anscombe(self, endog, mu, var_weights=1.0, scale=1.0):
        r"""
        The Anscombe residuals

        .. versionchanged:: 0.16.0

           `endog`, `mu` and `var_weights` are converted to arrays, so lists
           work and Series give an ndarray.

        Parameters
        ----------
        endog : array_like
            The endogenous response variable
        mu : array_like
            The inverse of the link function at the linear predicted values.
        var_weights : array_like, optional
            1d array of variance (analytic) weights. The default is 1.
        scale : float, optional
            An optional argument to divide the residuals by sqrt(scale).
            The default is 1.

        Returns
        -------
        resid_anscombe : ndarray
            The Anscombe residuals as defined below.

        Notes
        -----
        When :math:`p = 3`, then

        .. math::

            resid\_anscombe_i = \log(endog_i / \mu_i) / \sqrt{\mu_i * scale} *
            \sqrt(var\_weights)

        Otherwise,

        .. math::

            c = (3 - p) / 3

        .. math::

            resid\_anscombe_i = (1 / c) * (endog_i^c - \mu_i^c) / \mu_i^{p / 6}
            / \sqrt{scale} * \sqrt(var\_weights)
        """
        endog = array_like(endog, "endog", dtype=None, mindim=0)
        mu = array_like(mu, "mu", dtype=None, mindim=0)
        var_weights = array_like(
            var_weights, "var_weights", dtype=np.floating, mindim=0
        )
        if self.var_power == 3:
            resid = np.log(endog / mu) / np.sqrt(mu * scale)
        else:
            c = (3.0 - self.var_power) / 3.0
            resid = (
                (1.0 / c) * (endog**c - mu**c) / mu ** (self.var_power / 6.0)
            ) / scale**0.5
        resid *= np.sqrt(var_weights)
        return resid


# statsmodels 0.15 had these, deprecated until 0.18
__getattr__ = deprecated_getattr(
    __name__,
    {
        "SP_LT_114": (
            "statsmodels.compat.scipy:_SP_LT_114",
            VERSION_FLAG,
        ),
    },
)
