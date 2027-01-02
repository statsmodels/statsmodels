"""Multivariate Normal and t distributions

.. deprecated:: 0.16.0

   Everything in this module is deprecated and will be removed in
   statsmodels 0.18.0. Use ``scipy.stats.multivariate_normal`` and
   ``scipy.stats.multivariate_t`` instead.

Created on Sat May 28 15:38:23 2011

@author: Josef Perktold
"""

from statsmodels.compat.pandas import deprecate_kwarg

import warnings

import numpy as np
from scipy import special

from statsmodels._deprecated_names import deprecated_getattr
from statsmodels.sandbox.distributions.multivariate import (  # noqa: F401
    _mvstdtprob,
    mvstdtprob,
)
from statsmodels.tools.rng_qrng import check_random_state

# mvstdtprob and mvnormcdf were importable from this module
from statsmodels.tools.sm_exceptions import _stacklevel_outside_statsmodels

from .extras import _mvnormcdf, mvnormcdf  # noqa: F401


def _deprecated(name, replacement=None):
    if replacement is None:
        msg = (
            f"statsmodels.sandbox.distributions.mv_normal.{name} is not used by "
            "statsmodels and is deprecated. It will be removed in "
            "statsmodels 0.18.0."
        )
    else:
        msg = (
            f"statsmodels.sandbox.distributions.mv_normal.{name} is deprecated "
            "and will be removed in statsmodels 0.18.0. Use "
            f"{replacement} instead."
        )
    warnings.warn(msg, FutureWarning, stacklevel=_stacklevel_outside_statsmodels())


_MVN = "scipy.stats.multivariate_normal"


def expect_mc(dist, func=lambda x: 1, size=50000):
    """calculate expected value of function by Monte Carlo integration

    .. deprecated:: 0.16.0

       ``expect_mc`` is not used by statsmodels and is deprecated. It will be
       removed in statsmodels 0.18.0.

    Parameters
    ----------
    dist : distribution instance
        needs to have rvs defined as a method for drawing random numbers
    func : callable
        function for which expectation is calculated, this function needs to
        be vectorized, integration is over axis=0
    size : int
        number of random samples to use in the Monte Carlo integration,


    Notes
    -----
    this does not batch

    Returns
    -------
    expected value : ndarray
        return of function func integrated over axis=0 by MonteCarlo, this will
        have the same shape as the return of func without axis=0

    Examples
    --------

    integrate probability that both observations are negative

    >>> import numpy as np
    >>> from scipy import stats
    >>> from statsmodels.sandbox.distributions import mv_normal as mve
    >>> mvn = mve.MVNormal([0, 0], 2.)
    >>> prob = mve.expect_mc(mvn, lambda x: (x < 0).all(-1), size=200000)
    >>> prob.round(2)
    np.float64(0.25)

    get tail probabilities of marginal distribution (should be 0.1)

    >>> c = stats.norm.isf(0.05, scale=np.sqrt(2.))
    >>> mve.expect_mc(mvn, lambda x: np.abs(x) > c, size=100000).round(2)
    array([0.1, 0.1])

    or calling the method

    >>> mvn.expect_mc(lambda x: np.abs(x) > c, size=100000).round(2)
    array([0.1, 0.1])


    """
    _deprecated("expect_mc")
    return _expect_mc(dist, func=func, size=size)


def _expect_mc(dist, func=lambda x: 1, size=50000):
    def fun(x):
        return func(x)  # * dist.pdf(x)

    rvs = dist.rvs(size=size)
    return fun(rvs).mean(0)


def expect_mc_bounds(
    dist,
    func=lambda x: 1,
    size=50000,
    lower=None,
    upper=None,
    conditional=False,
    overfact=1.2,
):
    """calculate expected value of function by Monte Carlo integration

    .. deprecated:: 0.16.0

       ``expect_mc_bounds`` is not used by statsmodels and is deprecated. It
       will be removed in statsmodels 0.18.0.

    .. versionchanged:: 0.16.0

       The unconditional expectation was too small if more than one iteration
       was needed, because more draws were counted than were made.

    Parameters
    ----------
    dist : distribution instance
        needs to have rvs defined as a method for drawing random numbers
    func : callable
        function for which expectation is calculated, this function needs to
        be vectorized, integration is over axis=0
    size : int
        minimum number of random samples to use in the Monte Carlo integration,
        the actual number used can be larger because of oversampling.
    lower : None or array_like
        lower integration bounds, if None, then it is set to -inf
    upper : None or array_like
        upper integration bounds, if None, then it is set to +inf
    conditional : bool
        If true, then the expectation is conditional on being in within
        [lower, upper] bounds, otherwise it is unconditional
    overfact : float
        oversampling factor, the actual number of random variables drawn in
        each attempt are overfact * remaining draws. Extra draws are also
        used in the integration.


    Notes
    -----
    this does not batch

    Returns
    -------
    expected value : ndarray
        return of function func integrated over axis=0 by MonteCarlo, this will
        have the same shape as the return of func without axis=0

    Examples
    --------
    >>> import numpy as np
    >>> from statsmodels.sandbox.distributions import mv_normal as mve
    >>> mvn = mve.MVNormal([0,0],2.)
    >>> prob = mve.expect_mc_bounds(mvn, lambda x: np.ones(x.shape[0]),
    ...                             lower=[-10, -10], upper=[0, 0], size=200000)
    >>> prob.round(2)
    np.float64(0.25)

    get 3 marginal moments with one integration

    >>> mvn = mve.MVNormal([0,0],1.)
    >>> mom = mve.expect_mc_bounds(mvn, lambda x: np.dstack([x, x**2, x**3, x**4]),
    ...                            size=1_000_000)
    >>> mom.round(1) + 0.0
    array([[0., 1., 0., 3.],
           [0., 1., 0., 3.]])
    >>> from scipy import stats
    >>> [stats.norm.moment(i) for i in [1,2,3,4]]
    [np.float64(0.0), np.float64(1.0), np.float64(0.0), np.float64(3.0)]


    """
    _deprecated("expect_mc_bounds")
    # call rvs once to find length of random vector
    rvsdim = dist.rvs(size=1).shape[-1]
    if lower is None:
        lower = -np.inf * np.ones(rvsdim)
    else:
        lower = np.asarray(lower)
    if upper is None:
        upper = np.inf * np.ones(rvsdim)
    else:
        upper = np.asarray(upper)

    def fun(x):
        return func(x)  # * dist.pdf(x)

    rvsli = []
    used = 0  # remain = size  # inplace changes size
    total = 0
    while True:
        remain = size - used  # just a temp variable
        rvs = dist.rvs(size=int(remain * overfact))
        total += rvs.shape[0]

        rvsok = rvs[((rvs >= lower) & (rvs <= upper)).all(-1)]
        rvsok = np.atleast_2d(rvsok)
        used += rvsok.shape[0]

        rvsli.append(rvsok)  # [:remain]) use extras instead
        if used >= size:
            break
    rvs = np.vstack(rvsli)
    assert used == rvs.shape[0]  # saftey check
    mean_conditional = fun(rvs).mean(0)
    if conditional:
        return mean_conditional
    else:
        return mean_conditional * (used * 1.0 / total)


def bivariate_normal(x, mu, cov):
    """
    Bivariate Gaussian distribution for equal shape *X*, *Y*.

    See `bivariate normal
    <http://mathworld.wolfram.com/BivariateNormalDistribution.html>`_
    at mathworld.

    .. deprecated:: 0.16.0

       ``bivariate_normal`` is deprecated and will be removed in
       statsmodels 0.18.0. Use
       ``scipy.stats.multivariate_normal.pdf`` instead.
    """
    _deprecated("bivariate_normal", "scipy.stats.multivariate_normal.pdf")
    return _bivariate_normal(x, mu, cov)


def _bivariate_normal(x, mu, cov):
    X, Y = np.transpose(x)
    mux, muy = mu
    sigmax, sigmaxy, tmp, sigmay = np.ravel(cov)
    sigmax, sigmay = np.sqrt(sigmax), np.sqrt(sigmay)
    Xmu = X - mux
    Ymu = Y - muy

    rho = sigmaxy / (sigmax * sigmay)
    z = (
        Xmu**2 / sigmax**2
        + Ymu**2 / sigmay**2
        - 2 * rho * Xmu * Ymu / (sigmax * sigmay)
    )
    denom = 2 * np.pi * sigmax * sigmay * np.sqrt(1 - rho**2)
    return np.exp(-z / (2 * (1 - rho**2))) / denom


class BivariateNormal:
    """
    Bivariate normal distribution

    .. deprecated:: 0.16.0

       ``BivariateNormal`` is deprecated and will be removed in
       statsmodels 0.18.0. Use ``scipy.stats.multivariate_normal``
       instead. Its ``cdf``, ``expect`` and ``kl`` methods are known to
       raise TypeError with NumPy >= 2.5 and to integrate with the two
       variables swapped.
    """

    # TODO: make integration limits more flexible
    #      or normalize before integration

    def __init__(self, mean, cov):
        _deprecated(type(self).__name__, _MVN)
        self.mean = mean
        self.cov = cov
        self.sigmax, self.sigmaxy, tmp, self.sigmay = np.ravel(cov)
        self.nvars = 2

    def rvs(self, size=1):
        return np.random.multivariate_normal(self.mean, self.cov, size=size)

    def pdf(self, x):
        return _bivariate_normal(x, self.mean, self.cov)

    def logpdf(self, x):
        # TODO: replace this
        return np.log(self.pdf(x))

    def cdf(self, x):
        return self.expect(upper=x)

    def expect(self, func=lambda x: 1, lower=(-10, -10), upper=(10, 10)):
        def fun(x, y):
            x = np.column_stack((x, y))
            return func(x) * self.pdf(x)

        from scipy.integrate import dblquad

        return dblquad(fun, lower[0], upper[0], lambda y: lower[1], lambda y: upper[1])

    def kl(self, other):
        """Kullback-Leibler divergence between this and another distribution

        int f(x) (log f(x) - log g(x)) dx

        where f is the pdf of self, and g is the pdf of other

        uses double integration with scipy.integrate.dblquad

        limits currently hardcoded

        """

        def fun(x):
            return self.logpdf(x) - other.logpdf(x)

        return self.expect(fun)

    def kl_mc(self, other, size=500000):
        def fun(x):
            return self.logpdf(x) - other.logpdf(x)

        rvs = self.rvs(size=size)
        return fun(rvs).mean()


class MVElliptical:
    """Base Class for multivariate elliptical distributions, normal and t

    contains common initialization, and some common methods
    subclass needs to implement at least rvs and logpdf methods

    .. deprecated:: 0.16.0

       ``MVElliptical`` is not used by statsmodels and is deprecated. It will
       be removed in statsmodels 0.18.0. Its ``standardized``
       and ``normalized2`` methods are known to return a distribution with a
       wrong mean.
    """

    # getting common things between normal and t distribution

    def __init__(self, mean, sigma, *args, **kwds):
        """initialize instance

        Parameters
        ----------
        mean : array_like
            parameter mu (might be renamed), for symmetric distributions this
            is the mean
        sigma : array_like, 2d
            dispersion matrix, covariance matrix in normal distribution, but
            only proportional to covariance matrix in t distribution
        args : list
            distribution specific arguments, e.g., df for t distribution
        kwds : dict
            currently not used

        """
        # The methods that return a new distribution pass _warn=False
        if kwds.pop("_warn", True):
            name = type(self).__name__
            _deprecated(name, {"MVNormal": _MVN}.get(name))

        self.extra_args = []
        self.mean = np.asarray(mean)
        self.sigma = sigma = np.asarray(sigma)
        sigma = np.squeeze(sigma)
        self.nvars = nvars = len(mean)

        # in the following sigma is original, self.sigma is full matrix
        if sigma.shape == ():
            # iid
            self.sigma = np.eye(nvars) * sigma
            self.sigmainv = np.eye(nvars) / sigma
            self.cholsigmainv = np.eye(nvars) / np.sqrt(sigma)
        elif (sigma.ndim == 1) and (len(sigma) == nvars):
            # independent heteroskedastic
            self.sigma = np.diag(sigma)
            self.sigmainv = np.diag(1.0 / sigma)
            self.cholsigmainv = np.diag(1.0 / np.sqrt(sigma))
        elif sigma.shape == (nvars, nvars):  # python tuple comparison
            # general
            self.sigmainv = np.linalg.pinv(sigma)
            self.cholsigmainv = np.linalg.cholesky(self.sigmainv).T
        else:
            raise ValueError("sigma has invalid shape")

        # store logdetsigma for logpdf
        self.logdetsigma = np.log(np.linalg.det(self.sigma))

    def rvs(self, size=1):
        """random variable

        Parameters
        ----------
        size : int or tuple
            the number and shape of random variables to draw.

        Returns
        -------
        rvs : ndarray
            the returned random variables with shape given by size and the
            dimension of the multivariate random vector as additional last
            dimension


        """
        raise NotImplementedError

    def logpdf(self, x):
        """logarithm of probability density function

        Parameters
        ----------
        x : array_like
            can be 1d or 2d, if 2d, then each row is taken as independent
            multivariate random vector

        Returns
        -------
        logpdf : float or array
            probability density value of each random vector


        this should be made to work with 2d x,
        with multivariate normal vector in each row and iid across rows
        does not work now because of dot in whiten

        """

        raise NotImplementedError

    def cdf(self, x, **kwds):
        """cumulative distribution function

        Parameters
        ----------
        x : array_like
            can be 1d or 2d, if 2d, then each row is taken as independent
            multivariate random vector
        kwds : dict
            contains options for the numerical calculation of the cdf

        Returns
        -------
        cdf : float or array
            probability density value of each random vector

        """
        raise NotImplementedError

    def affine_transformed(self, shift, scale_matrix):
        """affine transformation define in subclass because of distribution
        specific restrictions"""
        # implemented in subclass at least for now
        raise NotImplementedError

    def whiten(self, x):
        """
        whiten the data by linear transformation

        Parameters
        ----------
        x : array_like, 1d or 2d
            Data to be whitened, if 2d then each row contains an independent
            sample of the multivariate random vector

        Returns
        -------
        np.dot(x, self.cholsigmainv.T)

        Notes
        -----
        This only does rescaling, it does not subtract the mean, use standardize
        for this instead

        See Also
        --------
        standardize : subtract mean and rescale to standardized random variable.
        """
        x = np.asarray(x)
        return np.dot(x, self.cholsigmainv.T)

    def pdf(self, x):
        """probability density function

        Parameters
        ----------
        x : array_like
            can be 1d or 2d, if 2d, then each row is taken as independent
            multivariate random vector

        Returns
        -------
        pdf : float or array
            probability density value of each random vector

        """
        return np.exp(self.logpdf(x))

    def standardize(self, x):
        """standardize the random variable, i.e., subtract mean and whiten

        Parameters
        ----------
        x : array_like, 1d or 2d
            Data to be whitened, if 2d then each row contains an independent
            sample of the multivariate random vector

        Returns
        -------
        np.dot(x - self.mean, self.cholsigmainv.T)

        Notes
        -----


        See Also
        --------
        whiten : rescale random variable, standardize without subtracting mean.


        """
        return self.whiten(x - self.mean)

    def standardized(self):
        """return new standardized MVNormal instance"""
        return self.affine_transformed(-self.mean, self.cholsigmainv)

    def normalize(self, x):
        """normalize the random variable, i.e., subtract mean and rescale

        The distribution will have zero mean and sigma equal to correlation

        Parameters
        ----------
        x : array_like, 1d or 2d
            Data to be whitened, if 2d then each row contains an independent
            sample of the multivariate random vector

        Returns
        -------
        (x - self.mean)/std_sigma

        Notes
        -----


        See Also
        --------
        whiten : rescale random variable, standardize without subtracting mean.


        """
        std_ = np.atleast_2d(self.std_sigma)
        return (x - self.mean) / std_  # /std_.T

    def normalized(self, demeaned=True):
        """return a normalized distribution where sigma=corr

        if demeaned is True, then mean will be set to zero

        """
        if demeaned:
            mean_new = np.zeros_like(self.mean)
        else:
            mean_new = self.mean / self.std_sigma
        sigma_new = self.corr
        args = [getattr(self, ea) for ea in self.extra_args]
        return self.__class__(mean_new, sigma_new, *args, _warn=False)

    def normalized2(self, demeaned=True):
        """return a normalized distribution where sigma=corr



        second implementation for testing affine transformation
        """
        if demeaned:
            shift = -self.mean
        else:
            shift = self.mean * (1.0 / self.std_sigma - 1.0)
        return self.affine_transformed(shift, np.diag(1.0 / self.std_sigma))

    @property
    def std(self):
        """standard deviation, square root of diagonal elements of cov"""
        return np.sqrt(np.diag(self.cov))

    @property
    def std_sigma(self):
        """standard deviation, square root of diagonal elements of sigma"""
        return np.sqrt(np.diag(self.sigma))

    @property
    def corr(self):
        """correlation matrix"""
        return self.cov / np.outer(self.std, self.std)

    expect_mc = _expect_mc

    def marginal(self, indices):
        """return marginal distribution for variables given by indices

        this should be correct for normal and t distribution

        Parameters
        ----------
        indices : array_like, int
            list of indices of variables in the marginal distribution

        Returns
        -------
        mvdist : instance
            new instance of the same multivariate distribution class that
            contains the marginal distribution of the variables given in
            indices

        """
        indices = np.asarray(indices)
        mean_new = self.mean[indices]
        sigma_new = self.sigma[indices[:, None], indices]
        args = [getattr(self, ea) for ea in self.extra_args]
        return self.__class__(mean_new, sigma_new, *args, _warn=False)


# parts taken from linear_model, but heavy adjustments
class MVNormal0:
    """Class for Multivariate Normal Distribution

    original full version, kept for testing, new version inherits from
    MVElliptical

    uses Cholesky decomposition of covariance matrix for the transformation
    of the data

    .. deprecated:: 0.16.0

       ``MVNormal0`` is deprecated and will be removed in statsmodels 0.18.0.
       Use ``scipy.stats.multivariate_normal`` instead.
    """

    def __init__(self, mean, cov):
        _deprecated(type(self).__name__, _MVN)
        self.mean = mean
        self.cov = cov = np.asarray(cov)
        cov = np.squeeze(cov)
        self.nvars = nvars = len(mean)

        # in the following cov is original, self.cov is full matrix
        if cov.shape == ():
            # iid
            self.cov = np.eye(nvars) * cov
            self.covinv = np.eye(nvars) / cov
            self.cholcovinv = np.eye(nvars) / np.sqrt(cov)
        elif (cov.ndim == 1) and (len(cov) == nvars):
            # independent heteroskedastic
            self.cov = np.diag(cov)
            self.covinv = np.diag(1.0 / cov)
            self.cholcovinv = np.diag(1.0 / np.sqrt(cov))
        elif cov.shape == (nvars, nvars):  # python tuple comparison
            # general
            self.covinv = np.linalg.pinv(cov)
            self.cholcovinv = np.linalg.cholesky(self.covinv).T
        else:
            raise ValueError("cov has invalid shape")

        # store logdetcov for logpdf
        self.logdetcov = np.log(np.linalg.det(self.cov))

    def whiten(self, x):
        """
        whiten the data by linear transformation

        Parameters
        ----------
        x : array_like, 1d or 2d
            Data to be whitened, if 2d then each row contains an independent
            sample of the multivariate random vector

        Returns
        -------
        np.dot(x, self.cholcovinv.T)

        Notes
        -----
        This only does rescaling, it does not subtract the mean, use standardize
        for this instead

        See Also
        --------
        standardize : subtract mean and rescale to standardized random variable.
        """
        x = np.asarray(x)
        if np.any(self.cov):
            return np.dot(x, self.cholcovinv.T)
        else:
            return x

    def rvs(self, size=1):
        """random variable

        Parameters
        ----------
        size : int or tuple
            the number and shape of random variables to draw.

        Returns
        -------
        rvs : ndarray
            the returned random variables with shape given by size and the
            dimension of the multivariate random vector as additional last
            dimension

        Notes
        -----
        uses numpy.random.multivariate_normal directly

        """
        return np.random.multivariate_normal(self.mean, self.cov, size=size)

    def pdf(self, x):
        """probability density function

        Parameters
        ----------
        x : array_like
            can be 1d or 2d, if 2d, then each row is taken as independent
            multivariate random vector

        Returns
        -------
        pdf : float or array
            probability density value of each random vector

        """

        return np.exp(self.logpdf(x))

    def logpdf(self, x):
        """logarithm of probability density function

        Parameters
        ----------
        x : array_like
            can be 1d or 2d, if 2d, then each row is taken as independent
            multivariate random vector

        Returns
        -------
        logpdf : float or array
            probability density value of each random vector


        this should be made to work with 2d x,
        with multivariate normal vector in each row and iid across rows
        does not work now because of dot in whiten

        """
        x = np.asarray(x)
        x_whitened = self.whiten(x - self.mean)
        SSR = np.sum(x_whitened**2, -1)
        llf = -SSR
        llf -= self.nvars * np.log(2.0 * np.pi)
        llf -= self.logdetcov
        llf *= 0.5
        return llf

    expect_mc = _expect_mc


class MVNormal(MVElliptical):
    """Class for Multivariate Normal Distribution

    uses Cholesky decomposition of covariance matrix for the transformation
    of the data

    .. deprecated:: 0.16.0

       ``MVNormal`` is deprecated and will be removed in statsmodels 0.18.0.
       Use ``scipy.stats.multivariate_normal`` instead. Its
       ``standardized`` and ``normalized2`` methods are known to return a
       distribution with a wrong mean.
    """

    __name__ = "Multivariate Normal Distribution"

    @deprecate_kwarg("random_state", "rng")
    def rvs(self, size=1, *, rng=None):
        """random variable

        Parameters
        ----------
        size : int or tuple
            the number and shape of random variables to draw.
        rng : int, array_like of int, numpy.random.Generator, numpy.random.RandomState, optional
            If `rng` is None, a new ``Generator`` is created using fresh
            entropy from the operating system. If `rng` is an int or array
            of ints, a new ``Generator`` is created, seeded with `rng`. If
            `rng` is already a ``Generator`` or ``RandomState`` instance,
            that instance is used.
        rng : int, array_like of int, numpy.random.Generator, numpy.random.RandomState, optional
            .. deprecated:: 0.15

               random_state has been deprecated. In-line with SPEC-007, use
               rng for passing a random number generator or seed.

        Returns
        -------
        rvs : ndarray
            the returned random variables with shape given by size and the
            dimension of the multivariate random vector as additional last
            dimension

        Notes
        -----
        uses numpy.random.multivariate_normal directly

        """
        rng = check_random_state(rng)
        return rng.multivariate_normal(self.mean, self.sigma, size=size)

    def logpdf(self, x):
        """logarithm of probability density function

        Parameters
        ----------
        x : array_like
            can be 1d or 2d, if 2d, then each row is taken as independent
            multivariate random vector

        Returns
        -------
        logpdf : float or array
            probability density value of each random vector


        this should be made to work with 2d x,
        with multivariate normal vector in each row and iid across rows
        does not work now because of dot in whiten

        """
        x = np.asarray(x)
        x_whitened = self.whiten(x - self.mean)
        SSR = np.sum(x_whitened**2, -1)
        llf = -SSR
        llf -= self.nvars * np.log(2.0 * np.pi)
        llf -= self.logdetsigma
        llf *= 0.5
        return llf

    def cdf(self, x, **kwds):
        """cumulative distribution function

        Parameters
        ----------
        x : array_like
            can be 1d or 2d, if 2d, then each row is taken as independent
            multivariate random vector
        kwds : dict
            contains options for the numerical calculation of the cdf

        Returns
        -------
        cdf : float or array
            probability density value of each random vector

        """
        return _mvnormcdf(x, self.mean, self.cov, **kwds)

    @property
    def cov(self):
        """covariance matrix"""
        return self.sigma

    def affine_transformed(self, shift, scale_matrix):
        """return distribution of an affine transform

        for full rank scale_matrix only

        Parameters
        ----------
        shift : array_like
            shift of mean
        scale_matrix : array_like
            linear transformation matrix

        Returns
        -------
        mvt : instance of MVNormal
            instance of multivariate normal distribution given by affine
            transformation

        Notes
        -----
        the affine transformation is defined by
        y = a + B x

        where a is shift,
        B is a scale matrix for the linear transformation

        Notes
        -----
        This should also work to select marginal distributions, but not
        tested for this case yet.

        currently only tested because it's called by standardized

        """
        B = scale_matrix  # tmp variable
        mean_new = np.dot(B, self.mean) + shift
        sigma_new = np.dot(np.dot(B, self.sigma), B.T)
        return MVNormal(mean_new, sigma_new, _warn=False)

    def conditional(self, indices, values):
        r"""return conditional distribution

        indices are the variables to keep, the complement is the conditioning
        set
        values are the values of the conditioning variables

        \bar{\mu} = \mu_1 + \Sigma_{12} \Sigma_{22}^{-1} \left( a - \mu_2 \right)

        and covariance matrix

        \overline{\Sigma} = \Sigma_{11} - \Sigma_{12} \Sigma_{22}^{-1} \Sigma_{21}.T

        Parameters
        ----------
        indices : array_like, int
            list of indices of variables in the marginal distribution
        values : array_like
            values of the conditioning variables

        Returns
        -------
        mvn : instance of MVNormal
            new instance of the MVNormal class that contains the conditional
            distribution of the variables given in indices for given
             values of the excluded variables.


        """
        # indices need to be nd arrays for broadcasting
        keep = np.asarray(indices)
        given = np.asarray([i for i in range(self.nvars) if i not in keep])
        sigmakk = self.sigma[keep[:, None], keep]
        sigmagg = self.sigma[given[:, None], given]
        sigmakg = self.sigma[keep[:, None], given]
        sigmagk = self.sigma[given[:, None], keep]

        sigma_new = sigmakk - np.dot(sigmakg, np.linalg.solve(sigmagg, sigmagk))
        mean_new = self.mean[keep] + np.dot(
            sigmakg, np.linalg.solve(sigmagg, values - self.mean[given])
        )

        return MVNormal(mean_new, sigma_new, _warn=False)


class MVT(MVElliptical):
    """Class for Multivariate Student T Distribution

    .. deprecated:: 0.16.0

       ``MVT`` is deprecated and will be removed in statsmodels 0.18.0.
       Use ``scipy.stats.multivariate_t`` instead. Its
       ``standardized`` and ``normalized2`` methods are known to return a
       distribution with a wrong mean, and ``affine_transformed`` to check
       the rank of the scale matrix only when it is not square.
    """

    __name__ = "Multivariate Student T Distribution"

    def __init__(self, mean, sigma, df, **kwds):
        """initialize instance

        Parameters
        ----------
        mean : array_like
            parameter mu (might be renamed), for symmetric distributions this
            is the mean
        sigma : array_like, 2d
            dispersion matrix, covariance matrix in normal distribution, but
            only proportional to covariance matrix in t distribution
        df : int or float
            degrees of freedom of the multivariate t distribution

        """
        # The methods that return a new distribution pass _warn=False
        if kwds.pop("_warn", True):
            _deprecated(type(self).__name__, "scipy.stats.multivariate_t")
        super().__init__(mean, sigma, _warn=False)
        self.extra_args = ["df"]  # overwrites extra_args of super
        self.df = df

    @deprecate_kwarg("random_state", "rng")
    def rvs(self, size=1, rng=None):
        """random variables with Student T distribution

        Parameters
        ----------
        size : int or tuple
            the number and shape of random variables to draw.
        rng : int, array_like of int, numpy.random.Generator, numpy.random.RandomState, optional
            If `rng` is None, a new ``Generator`` is created using fresh
            entropy from the operating system. If `rng` is an int or array
            of ints, a new ``Generator`` is created, seeded with `rng`. If
            `rng` is already a ``Generator`` or ``RandomState`` instance,
            that instance is used.
        rng : int, array_like of int, numpy.random.Generator, numpy.random.RandomState, optional
            .. deprecated:: 0.15

               random_state has been deprecated. In-line with SPEC-007, use
               rng for passing a random number generator or seed.

        Returns
        -------
        rvs : ndarray
            the returned random variables with shape given by size and the
            dimension of the multivariate random vector as additional last
            dimension
            - TODO: Not sure if this works for size tuples with len>1.

        Notes
        -----
        generated as a chi-square mixture of multivariate normal random
        variables.
        does this require df>2 ?


        """
        from .multivariate import _multivariate_t_rvs

        return _multivariate_t_rvs(self.mean, self.sigma, df=self.df, n=size, rng=rng)

    def logpdf(self, x):
        """logarithm of probability density function

        Parameters
        ----------
        x : array_like
            can be 1d or 2d, if 2d, then each row is taken as independent
            multivariate random vector

        Returns
        -------
        logpdf : float or array
            probability density value of each random vector

        """

        x = np.asarray(x)

        df = self.df
        nvars = self.nvars

        x_whitened = self.whiten(x - self.mean)  # should be float

        llf = -nvars * np.log(df * np.pi)
        llf -= self.logdetsigma
        llf -= (df + nvars) * np.log(1 + np.sum(x_whitened**2, -1) / df)
        llf *= 0.5
        llf += special.gammaln((df + nvars) / 2.0) - special.gammaln(df / 2.0)

        return llf

    def cdf(self, x, **kwds):
        """cumulative distribution function

        Parameters
        ----------
        x : array_like
            can be 1d or 2d, if 2d, then each row is taken as independent
            multivariate random vector
        kwds : dict
            contains options for the numerical calculation of the cdf

        Returns
        -------
        cdf : float or array
            probability density value of each random vector

        """
        lower = -np.inf * np.ones_like(x)
        upper = (x - self.mean) / self.std_sigma
        return _mvstdtprob(lower, upper, self.corr, self.df, **kwds)

    @property
    def cov(self):
        """covariance matrix

        The covariance matrix for the t distribution does not exist for df<=2,
        and is equal to sigma * df/(df-2) for df>2

        """
        if self.df <= 2:
            return np.nan * np.ones_like(self.sigma)
        else:
            return self.df / (self.df - 2.0) * self.sigma

    def affine_transformed(self, shift, scale_matrix):
        """return distribution of a full rank affine transform

        for full rank scale_matrix only

        Parameters
        ----------
        shift : array_like
            shift of mean
        scale_matrix : array_like
            linear transformation matrix

        Returns
        -------
        mvt : instance of MVT
            instance of multivariate t distribution given by affine
            transformation


        Notes
        -----

        This checks for eigvals<=0, so there are possible problems for cases
        with positive eigenvalues close to zero.

        see: http://www.statlect.com/mcdstu1.htm

        I'm not sure about general case, non-full rank transformation are not
        multivariate t distributed.

        y = a + B x

        where a is shift,
        B is full rank scale matrix with same dimension as sigma

        """
        # full rank method could also be in elliptical and called with super
        # after the rank check
        B = scale_matrix  # tmp variable as shorthand
        if not B.shape == (self.nvars, self.nvars):
            if (np.linalg.eigvals(B) <= 0).any():
                raise ValueError("affine transform has to be full rank")

        mean_new = np.dot(B, self.mean) + shift
        sigma_new = np.dot(np.dot(B, self.sigma), B.T)
        return MVT(mean_new, sigma_new, self.df, _warn=False)


def quad2d(func=lambda x: 1, lower=(-10, -10), upper=(10, 10)):
    """
    Integrate a function of a 2-d array over a rectangle

    .. deprecated:: 0.16.0

       ``quad2d`` is deprecated and will be removed in statsmodels 0.18.0.
       Use ``scipy.integrate.dblquad`` instead. It is known to
       integrate over the limits of the second variable for the first one
       and the other way around.
    """
    _deprecated("quad2d", "scipy.integrate.dblquad")

    def fun(x, y):
        x = np.column_stack((x, y))
        return func(x)

    from scipy.integrate import dblquad

    return dblquad(fun, lower[0], upper[0], lambda y: lower[1], lambda y: upper[1])


# statsmodels 0.15 had these, deprecated until 0.18
__getattr__ = deprecated_getattr(
    __name__,
    {
        "np_log": "numpy:log",
        "np_pi": "numpy:pi",
        "sps_gamln": "scipy.special:gammaln",
    },
)
