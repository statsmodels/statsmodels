from statsmodels.compat.scipy import apply_where

import numpy as np
from scipy.special import betainc, gammaln
from scipy.stats import nbinom, poisson, rv_discrete

from statsmodels._deprecated_names import deprecated_getattr
from statsmodels.base.model import GenericLikelihoodModel
from statsmodels.tools.rng_qrng import check_random_state


class genpoisson_p_gen(rv_discrete):
    """Generalized Poisson distribution with power p of the mean

    The GP-P distribution is the generalized Poisson distribution of Consul
    parameterized by its mean ``mu``, a dispersion parameter ``alpha`` and a
    power ``p``, where the variance is a multiple of the mean that depends
    on ``mu ** (p - 1)``. ``p=1`` is the GP-1 and ``p=2`` the GP-2 model.

    Parameters
    ----------
    mu : array_like
        Mean of the distribution, ``mu >= 0``.
    alpha : array_like
        Dispersion parameter. The distribution is overdispersed if ``alpha``
        is positive and underdispersed if it is negative.
    p : array_like
        Power of ``mu`` in the dispersion, ``p > 0``.

    Notes
    -----
    Let ``a1 = 1 + alpha * mu ** (p - 1)`` and ``a2 = mu + (a1 - 1) * x``.
    The probability mass function is

        pmf(x) = mu * a2 ** (x - 1) / (a1 ** x * x!) * exp(-a2 / a1)

    for ``x = 0, 1, ...``. This is Consul's generalized Poisson distribution
    with parameters ``theta = mu / a1`` and ``lambda = 1 - 1 / a1``. The mean
    and variance are

        mean = mu
        var = mu * (1 + alpha * mu ** (p - 1)) ** 2

    The dispersion factor, the ratio of the variance to the mean, is
    ``(1 + alpha) ** 2`` for p=1 and ``(1 + alpha * mu) ** 2`` for p=2.

    If ``alpha`` is negative, then the pmf is truncated at the point where
    ``a2`` reaches zero and is not rescaled. The probabilities then sum to
    slightly less than one, which is negligible if that point is not small.

    References
    ----------
    .. [1] Consul, P. C., and G. C. Jain. 1973. "A Generalization of the
       Poisson Distribution." Technometrics 15 (4): 791-799.
    .. [2] Famoye, F. 1993. "Restricted Generalized Poisson Regression
       Model." Communications in Statistics - Theory and Methods 22 (5):
       1335-1354.
    """

    def _argcheck(self, mu, alpha, p):
        return (mu >= 0) & ~np.isnan(alpha) & (p > 0)

    def _logpmf(self, x, mu, alpha, p):
        mu_p = mu ** (p - 1.0)
        a1 = np.maximum(np.nextafter(0, 1), 1 + alpha * mu_p)
        a2 = np.maximum(np.nextafter(0, 1), mu + (a1 - 1.0) * x)
        logpmf_ = np.log(mu) + (x - 1.0) * np.log(a2)
        logpmf_ -= x * np.log(a1) + gammaln(x + 1.0) + a2 / a1
        return logpmf_

    def _ppf(self, q, mu, alpha, p):
        return _ppf_from_pmf(self, q, mu, alpha, p)

    def _pmf(self, x, mu, alpha, p):
        return np.exp(self._logpmf(x, mu, alpha, p))

    def _stats(self, mu, alpha, p):
        dispersion_factor = (1 + alpha * mu ** (p - 1)) ** 2
        return mu, dispersion_factor * mu, None, None


genpoisson_p = genpoisson_p_gen(name="genpoisson_p", longname="Generalized Poisson")


class zipoisson_gen(rv_discrete):
    """Zero Inflated Poisson distribution

    The distribution is a mixture of a point mass at zero with weight ``w``
    and a Poisson distribution with weight ``1 - w``.

    Parameters
    ----------
    mu : array_like
        Mean of the Poisson distribution, ``mu > 0``.
    w : array_like
        Probability of the point mass at zero, the zero inflation,
        ``0 <= w <= 1``.

    Notes
    -----
    The probability mass function is ``w + (1 - w) * f(0)`` at zero and
    ``(1 - w) * f(x)`` for ``x > 0``, where ``f`` is the Poisson pmf. The mean
    and variance are

        mean = (1 - w) * mu
        var = (1 - w) * mu * (1 + w * mu)

    ``w=0`` is the Poisson distribution.

    References
    ----------
    .. [1] Lambert, Diane. 1992. "Zero-Inflated Poisson Regression, with an
       Application to Defects in Manufacturing." Technometrics 34 (1): 1-14.
    """

    def _argcheck(self, mu, w):
        return (mu > 0) & (w >= 0) & (w <= 1)

    def _logpmf(self, x, mu, w):
        return apply_where(
            x != 0,
            (x, mu, w),
            (lambda x, mu, w: np.log(1.0 - w) + x * np.log(mu) - gammaln(x + 1.0) - mu),
            fill_value=np.log(w + (1.0 - w) * np.exp(-mu)),
        )

    def _pmf(self, x, mu, w):
        return np.exp(self._logpmf(x, mu, w))

    def _cdf(self, x, mu, w):
        # construct cdf from standard poisson's cdf and the w inflation of zero
        return w + poisson(mu=mu).cdf(x) * (1 - w)

    def _ppf(self, q, mu, w):
        # we just translated and stretched q to remove zi
        q_mod = (q - w) / (1 - w)
        x = poisson(mu=mu).ppf(q_mod)
        # set to zero if in the zi range
        if isinstance(x, np.ndarray):
            x[q <= w] = 0
        elif np.isscalar(x) and q <= w:
            return 0.0
        return x

    def _stats(self, mu, w):
        mean = (1 - w) * mu
        dispersion_factor = 1 + w * mu
        return mean, dispersion_factor * mean, None, None

    def _munp(self, n, mu, w):
        return (1 - w) * poisson.moment(n, mu)


zipoisson = zipoisson_gen(name="zipoisson", longname="Zero Inflated Poisson")


class zigeneralizedpoisson_gen(rv_discrete):
    """Zero Inflated Generalized Poisson distribution

    The distribution is a mixture of a point mass at zero with weight ``w``
    and a generalized Poisson distribution, `genpoisson_p`, with weight
    ``1 - w``.

    Parameters
    ----------
    mu : array_like
        Mean of the generalized Poisson distribution, ``mu > 0``.
    alpha : array_like
        Dispersion parameter of the generalized Poisson distribution.
    p : array_like
        Power of ``mu`` in the dispersion of the generalized Poisson
        distribution, ``p > 0``.
    w : array_like
        Probability of the point mass at zero, the zero inflation,
        ``0 <= w <= 1``.

    Notes
    -----
    The probability mass function is ``w + (1 - w) * f(0)`` at zero and
    ``(1 - w) * f(x)`` for ``x > 0``, where ``f`` is the pmf of `genpoisson_p`
    with parameters ``mu``, ``alpha`` and ``p``. The mean and variance are

        mean = (1 - w) * mu
        var = (1 - w) * mu * ((1 + alpha * mu ** (p - 1)) ** 2 + w * mu)

    ``w=0`` is the generalized Poisson distribution.

    See Also
    --------
    genpoisson_p
    """

    def _argcheck(self, mu, alpha, p, w):
        return (mu > 0) & (w >= 0) & (w <= 1)

    def _logpmf(self, x, mu, alpha, p, w):
        return apply_where(
            x != 0,
            (x, mu, alpha, p, w),
            (
                lambda x, mu, alpha, p, w: np.log(1.0 - w)
                + genpoisson_p.logpmf(x, mu, alpha, p)
            ),
            fill_value=np.log(w + (1.0 - w) * genpoisson_p.pmf(x, mu, alpha, p)),
        )

    def _ppf(self, q, mu, alpha, p, w):
        return _ppf_from_pmf(self, q, mu, alpha, p, w)

    def _pmf(self, x, mu, alpha, p, w):
        return np.exp(self._logpmf(x, mu, alpha, p, w))

    def _stats(self, mu, alpha, p, w):
        mean = (1 - w) * mu
        dispersion_factor = (1 + alpha * mu ** (p - 1)) ** 2 + w * mu
        return mean, dispersion_factor * mean, None, None


zigenpoisson = zigeneralizedpoisson_gen(
    name="zigenpoisson", longname="Zero Inflated Generalized Poisson"
)


class zinegativebinomial_gen(rv_discrete):
    """Zero Inflated Generalized Negative Binomial distribution

    The distribution is a mixture of a point mass at zero with weight ``w``
    and a negative binomial distribution, NB-P, with weight ``1 - w``.

    Parameters
    ----------
    mu : array_like
        Mean of the negative binomial distribution, ``mu > 0``.
    alpha : array_like
        Dispersion parameter of the negative binomial distribution,
        ``alpha > 0``.
    p : array_like
        Power of ``mu`` in the variance of the negative binomial
        distribution. ``p=1`` is the NB1 and ``p=2`` is the NB2 model.
    w : array_like
        Probability of the point mass at zero, the zero inflation,
        ``0 <= w <= 1``.

    Notes
    -----
    The negative binomial distribution has mean ``mu`` and variance
    ``mu + alpha * mu ** p``. It is the `scipy.stats.nbinom` distribution
    with ``n = mu ** (2 - p) / alpha`` and ``prob = n / (n + mu)``, which is
    returned by the ``convert_params`` method. The probability mass function
    is ``w + (1 - w) * f(0)`` at zero and ``(1 - w) * f(x)`` for ``x > 0``,
    where ``f`` is the negative binomial pmf. The mean and variance are

        mean = (1 - w) * mu
        var = (1 - w) * mu * (1 + alpha * mu ** (p - 1) + w * mu)

    ``w=0`` is the negative binomial distribution.

    References
    ----------
    .. [1] Greene, W. 2008. "Functional forms for the negative binomial
       model for count data." Economics Letters 99 (3): 585-590.
    """

    def _argcheck(self, mu, alpha, p, w):
        return (mu > 0) & (w >= 0) & (w <= 1)

    def _logpmf(self, x, mu, alpha, p, w):
        s, p = self.convert_params(mu, alpha, p)
        return apply_where(
            x != 0,
            (x, s, p, w),
            (lambda x, s, p, w: np.log(1.0 - w) + nbinom.logpmf(x, s, p)),
            fill_value=np.log(w + (1.0 - w) * nbinom.pmf(x, s, p)),
        )

    def _pmf(self, x, mu, alpha, p, w):
        return np.exp(self._logpmf(x, mu, alpha, p, w))

    def _cdf(self, x, mu, alpha, p, w):
        s, p = self.convert_params(mu, alpha, p)
        # construct cdf from standard negative binomial cdf
        # and the w inflation of zero
        return w + nbinom.cdf(x, s, p) * (1 - w)

    def _ppf(self, q, mu, alpha, p, w):
        s, p = self.convert_params(mu, alpha, p)
        # we just translated and stretched q to remove zi
        q_mod = (q - w) / (1 - w)
        x = nbinom.ppf(q_mod, s, p)
        # set to zero if in the zi range
        if isinstance(x, np.ndarray):
            x[q <= w] = 0
        elif np.isscalar(x) and q <= w:
            return 0.0
        return x

    def _stats(self, mu, alpha, p, w):
        mean = (1 - w) * mu
        dispersion_factor = 1 + alpha * mu ** (p - 1) + w * mu
        return mean, dispersion_factor * mean, None, None

    def _munp(self, n, mu, alpha, p, w):
        s, p = self.convert_params(mu, alpha, p)
        return (1 - w) * nbinom.moment(n, s, p)

    def convert_params(self, mu, alpha, p):
        size = 1.0 / alpha * mu ** (2 - p)
        prob = size / (size + mu)
        return (size, prob)


zinegbin = zinegativebinomial_gen(
    name="zinegbin", longname="Zero Inflated Generalized Negative Binomial"
)


class truncatedpoisson_gen(rv_discrete):
    """Truncated Poisson discrete random variable

    The distribution is the Poisson distribution conditional on the value
    being larger than ``truncation``. The support is ``truncation + 1,
    truncation + 2, ...``.

    Parameters
    ----------
    mu : array_like
        Mean of the underlying, untruncated Poisson distribution,
        ``mu >= 0``.
    truncation : int
        Truncation point, ``truncation >= -1``. The pmf is zero for
        ``x <= truncation``. ``truncation=0`` is the zero-truncated Poisson
        distribution.

    Notes
    -----
    The probability mass function is ``f(x) / (1 - F(truncation))`` for
    ``x > truncation`` where ``f`` and ``F`` are the pmf and cdf of the
    Poisson distribution with mean ``mu``. The mean and variance of the
    truncated distribution are not the mean and variance of the Poisson
    distribution, they are computed by summation.
    """

    def _argcheck(self, mu, truncation):
        # this does not work
        # vector bound breaks some generic methods
        # self.a = truncation + 1 # max(truncation + 1, 0)
        return (mu >= 0) & (truncation >= -1)

    def _get_support(self, mu, truncation):
        return truncation + 1, self.b

    def _logpmf(self, x, mu, truncation):
        # the probability of the observable region is P(X > truncation)
        return poisson.logpmf(x, mu) - poisson.logsf(truncation, mu)

    def _pmf(self, x, mu, truncation):
        return np.exp(self._logpmf(x, mu, truncation))

    def _ppf(self, q, mu, truncation):
        return _ppf_from_pmf(self, q, mu, truncation)


truncatedpoisson = truncatedpoisson_gen(
    name="truncatedpoisson", longname="Truncated Poisson"
)


class truncatednegbin_gen(rv_discrete):
    """Truncated Generalized Negative Binomial (NB-P) discrete random variable

    The distribution is the NB-P negative binomial distribution conditional
    on the value being larger than ``truncation``. The support is
    ``truncation + 1, truncation + 2, ...``.

    Parameters
    ----------
    mu : array_like
        Mean of the underlying, untruncated negative binomial distribution,
        ``mu >= 0``.
    alpha : array_like
        Dispersion parameter of the negative binomial distribution,
        ``alpha >= 0``. ``alpha=0`` is the truncated Poisson distribution.

        .. versionchanged:: 0.16.0

           ``alpha=0`` is supported. The pmf was nan.
    p : array_like
        Power of ``mu`` in the variance of the negative binomial
        distribution. ``p=1`` is the NB1 and ``p=2`` is the NB2 model.
    truncation : int
        Truncation point, ``truncation >= -1``. The pmf is zero for
        ``x <= truncation``. ``truncation=0`` is the zero-truncated
        distribution.

    Notes
    -----
    The underlying negative binomial distribution has mean ``mu`` and
    variance ``mu + alpha * mu ** p``. It is the `scipy.stats.nbinom`
    distribution with ``n = mu ** (2 - p) / alpha`` and
    ``prob = n / (n + mu)``, which is returned by the ``convert_params``
    method. The probability mass function is ``f(x) / (1 - F(truncation))``
    for ``x > truncation`` where ``f`` and ``F`` are the pmf and cdf of that
    negative binomial distribution. The mean and variance of the truncated
    distribution are computed by summation.
    """

    def _argcheck(self, mu, alpha, p, truncation):
        return (mu >= 0) & (alpha >= 0) & (truncation >= -1)

    def _get_support(self, mu, alpha, p, truncation):
        return truncation + 1, self.b

    def _logpmf(self, x, mu, alpha, p, truncation):
        poisson_limit = np.equal(alpha, 0)
        size, prob = self.convert_params(mu, np.where(poisson_limit, 1, alpha), p)
        # the probability of the observable region is P(X > truncation)
        with np.errstate(invalid="ignore"):
            # nan if prob rounds to 1, which is replaced
            logpmf = nbinom.logpmf(x, size, prob)
            logpmf = logpmf - nbinom.logsf(truncation, size, prob)
        logpmf = self._logpmf_small_alpha(logpmf, x, mu, alpha, p, truncation)
        if np.any(poisson_limit):
            limit = truncatedpoisson._logpmf(x, mu, truncation)
            logpmf = np.where(poisson_limit, limit, logpmf)
        return logpmf

    def _logpmf_small_alpha(self, logpmf, x, mu, alpha, p, truncation):
        """Replace logpmf close to the Poisson limit, where prob rounds to 1"""
        # avoids a circular import
        from statsmodels.discrete.discrete_model import _nbinom_poisson_expansion

        logpmf, x, mu, alpha, p, truncation = np.broadcast_arrays(
            logpmf, x, mu, alpha, p, truncation
        )
        # alpha=0 is handled by the caller, mu=0 does not need the expansion
        use = (alpha > 0) & (mu > 0) & (x > truncation)
        if not use.any():
            return logpmf
        x, mu, alpha, p, truncation = (
            np.asarray(value[use], dtype=float)
            for value in (x, mu, alpha, p, truncation)
        )
        mask, expansion = _nbinom_poisson_expansion(x, mu, alpha, 2 - p, deriv=0)
        # P(X > truncation) in terms of 1 - prob, without rounding prob
        ratio = alpha[mask] * mu[mask] ** (p[mask] - 1)
        size = mu[mask] / ratio
        observed = truncation[mask] >= 0
        sf = np.ones(mask.sum())
        sf[observed] = betainc(
            truncation[mask][observed] + 1,
            size[observed],
            ratio[observed] / (1 + ratio[observed]),
        )
        values = logpmf[use]
        values[mask] = expansion[0] - np.log(sf)
        logpmf = logpmf.copy()
        logpmf[use] = values
        return logpmf

    def _pmf(self, x, mu, alpha, p, truncation):
        return np.exp(self._logpmf(x, mu, alpha, p, truncation))

    def _ppf(self, q, mu, alpha, p, truncation):
        return _ppf_from_pmf(self, q, mu, alpha, p, truncation)

    def convert_params(self, mu, alpha, p):
        size = 1.0 / alpha * mu ** (2 - p)
        prob = size / (size + mu)
        return (size, prob)


truncatednegbin = truncatednegbin_gen(
    name="truncatednegbin", longname="Truncated Generalized Negative Binomial"
)


def _ppf_from_pmf(dist, q, *args):
    """Quantile function of a count distribution by adding up the pmf.

    Parameters
    ----------
    dist : rv_discrete
        A distribution with a ``_pmf`` and ``_get_support`` method. The pmf
        is added up from the lower end of the support.
    q : array_like
        Probabilities strictly between zero and one.
    *args : array_like
        Shape parameters of `dist`, broadcast against `q`.

    Returns
    -------
    ndarray
        The smallest integer k in the support with cdf(k) >= q.

    Notes
    -----
    The method of scipy's `rv_discrete` that is used if the subclass has no
    ppf raises a RuntimeError for some probabilities if the support starts
    above zero or the quantile is large relative to ``100 * q``.
    """
    q, *args = np.broadcast_arrays(q, *args)
    shape = q.shape
    out = np.empty(q.size)
    q = q.ravel()
    args = np.column_stack([arg.ravel() for arg in args])
    # q is a random sample in rvs and the shape parameters are often all
    # the same, so process each distinct set of shape parameters once
    unique_args, inverse = np.unique(args, axis=0, return_inverse=True)
    inverse = inverse.reshape(-1)
    for i, row in enumerate(unique_args):
        sel = inverse == i
        lower = int(dist._get_support(*row)[0])
        q_max = q[sel].max()
        n = 64
        while True:
            k = np.arange(lower, lower + n)
            pmf = dist._pmf(k, *[np.full(n, value) for value in row])
            cdf = np.cumsum(pmf)
            # stop when the quantile is covered or the pmf has underflowed
            if cdf[-1] >= q_max or pmf[-1] == 0:
                break
            n *= 2
        out[sel] = lower + np.searchsorted(cdf, q[sel], side="left")
    return out.reshape(shape)


class DiscretizedCount(rv_discrete):
    """Count distribution based on discretized distribution

    Parameters
    ----------
    distr : distribution instance
    d_offset : float, optional
        Offset for integer interval, default is zero.
        The discrete random variable is ``y = floor(x + offset)`` where x is
        the continuous random variable.
        Warning: not verified for all methods.

        .. versionchanged:: 0.16.0

           The pmf, cdf and sf used ``floor(x - offset)``, the opposite
           sign of the ppf, isf and rvs. The probabilities did not sum to
           one for a non-zero offset.
    add_scale : bool, optional
        If True (default), then the scale of the base distribution is added
        as parameter for the discrete distribution. The scale parameter is in
        the last position. It is called ``s``, or ``scale`` if the base
        distribution has a shape parameter called ``s``, as ``lognorm``.

        .. versionchanged:: 0.16.0

           The scale parameter is called ``scale`` if the base distribution
           has a shape parameter ``s``. Before, such a distribution raised
           SyntaxError (duplicate argument ``s``).
    kwds : keyword arguments
        The extra keyword arguments are used delegated to the ``__init__`` of
        the super class.
        Their usage has not been checked, e.g., currently the support of the
        distribution is assumed to be all non-negative integers.

    Notes
    -----
    `loc` argument is currently not supported, scale is not available for
    discrete distributions in scipy. The scale parameter of the underlying
    continuous distribution is the last shape parameter in this
    DiscretizedCount distribution if ``add_scale`` is True.

    The implementation was based mainly on [1]_ and [2]_. However, many new
    discrete distributions have been developed based on the approach that we
    use here. Note, that in many cases authors reparameterize the distribution,
    while this class inherits the parameterization from the underlying
    continuous distribution.

    References
    ----------
    .. [1] Chakraborty, Subrata, and Dhrubajyoti Chakravarty. "Discrete gamma
       distributions: Properties and parameter estimations." Communications in
       Statistics-Theory and Methods 41, no. 18 (2012): 3301-3324.

    .. [2] Alzaatreh, Ayman, Carl Lee, and Felix Famoye. 2012. “On the Discrete
       Analogues of Continuous Distributions.” Statistical Methodology 9 (6):
       589-603.


    """

    def __new__(cls, *args, **kwds):
        # rv_discrete.__new__ does not allow `kwds`, skip it
        # only does dispatch to multinomial
        return super(rv_discrete, cls).__new__(cls)

    def __init__(self, distr, d_offset=0, add_scale=True, **kwds):
        # kwds are extras in rv_discrete
        self.distr = distr
        self.d_offset = d_offset
        self._ctor_param = distr._ctor_param
        self.add_scale = add_scale
        if distr.shapes is not None:
            shapes = [name.strip() for name in distr.shapes.split(",")]
            self.k_shapes = len(shapes)
            if add_scale:
                # lognorm and others have a shape parameter called s
                scale = "scale" if "s" in shapes else "s"
                kwds.update({"shapes": f"{distr.shapes}, {scale}"})
                self.k_shapes += 1
            else:
                kwds.update({"shapes": distr.shapes})
        # no shape parameters in underlying distribution
        elif add_scale:
            kwds.update({"shapes": "s"})
            self.k_shapes = 1
        else:
            self.k_shapes = 0

        super().__init__(**kwds)

    def _updated_ctor_param(self):
        dic = super()._updated_ctor_param()
        dic["distr"] = self.distr
        dic["d_offset"] = self.d_offset
        dic["add_scale"] = self.add_scale
        return dic

    def _unpack_args(self, args):
        if self.add_scale:
            scale = args[-1]
            args = args[:-1]
        else:
            scale = 1
        return args, scale

    def _rvs(self, *args, size=None, random_state=None):
        """Generate random variates.

        Parameters
        ----------
        *args
            Shape parameters and scale forwarded to the underlying
            continuous distribution.
        size : int or tuple of ints, optional
            Number of random variates to generate.
        random_state : numpy.random.Generator or numpy.random.RandomState
            The random number generator that is used. This is the argument
            that ``rvs`` of scipy's distributions passes to this method.

        Returns
        -------
        rv : ndarray
            Random variates from the discretized distribution.
        """
        args, scale = self._unpack_args(args)
        random_state = check_random_state(random_state)
        rv = np.trunc(
            self.distr.rvs(*args, scale=scale, size=size, random_state=random_state)
            + self.d_offset
        )
        return rv
    def _pmf(self, x, *args):
        distr = self.distr
        if self.d_offset != 0:
            x = x - self.d_offset

        args, scale = self._unpack_args(args)

        p = distr.sf(x, *args, scale=scale) - distr.sf(x + 1, *args, scale=scale)
        return p

    def _cdf(self, x, *args):
        distr = self.distr
        args, scale = self._unpack_args(args)
        if self.d_offset != 0:
            x = x - self.d_offset
        p = distr.cdf(x + 1, *args, scale=scale)
        return p

    def _sf(self, x, *args):
        distr = self.distr
        args, scale = self._unpack_args(args)
        if self.d_offset != 0:
            x = x - self.d_offset
        p = distr.sf(x + 1, *args, scale=scale)
        return p

    def _ppf(self, p, *args):
        distr = self.distr
        args, scale = self._unpack_args(args)

        qc = distr.ppf(p, *args, scale=scale)
        if self.d_offset != 0:
            qc = qc + self.d_offset
        q = np.floor(qc * (1 - 1e-15))
        return q

    def _isf(self, p, *args):
        distr = self.distr
        args, scale = self._unpack_args(args)

        qc = distr.isf(p, *args, scale=scale)
        if self.d_offset != 0:
            qc = qc + self.d_offset
        q = np.floor(qc * (1 - 1e-15))
        return q


class DiscretizedModel(GenericLikelihoodModel):
    """experimental model to fit discretized distribution

    Count models based on discretized distributions can be used to model
    data that is under- or over-dispersed relative to Poisson or that has
    heavier tails.

    Parameters
    ----------
    endog : array_like, 1-D
        Univariate data for fitting the distribution.
    exog : None
        Explanatory variables are not supported. The ``exog`` argument is
        only included for consistency in the signature across models.
    distr : DiscretizedCount instance
        (required) Instance of a DiscretizedCount distribution.

    See Also
    --------
    DiscretizedCount

    Notes
    -----
    The parameters are the shape parameters of `distr` and have their names,
    ``distr.shapes``.

    .. versionchanged:: 0.16.0

       The parameters are named after the shape parameters of `distr`, for
       example ``a`` and ``s`` for a discretized gamma distribution. They
       were called ``par0``, ``par1``, ..., also in string hypotheses of
       ``t_test`` and ``wald_test``.

    Examples
    --------
    >>> import numpy as np
    >>> from scipy import stats
    >>> from statsmodels.distributions.discrete import (
    ...     DiscretizedCount, DiscretizedModel)

    >>> y = np.repeat(np.arange(5), [46, 76, 24, 9, 1])
    >>> dd = DiscretizedCount(stats.gamma)
    >>> mod = DiscretizedModel(y, distr=dd)
    >>> res = mod.fit(disp=False)
    >>> probs = res.predict(which="probs", k_max=5)

    """

    def __init__(self, endog, exog=None, distr=None):
        if exog is not None:
            raise ValueError("exog is not supported")

        names = None
        if distr.shapes:
            names = [name.strip() for name in distr.shapes.split(",")]
        super().__init__(endog, exog, distr=distr, extra_params_names=names)
        self._init_keys.append("distr")
        self.df_resid = len(endog) - distr.k_shapes
        self.df_model = 0
        self.k_extra = distr.k_shapes  # no constant subtracted
        self.k_constant = 0
        self.nparams = distr.k_shapes  # needed for start_params
        self.start_params = 0.5 * np.ones(self.nparams)

    def loglike(self, params):
        """
        Log-likelihood of the discretized distribution.

        Parameters
        ----------
        params : array_like
            Shape (and scale) parameters of the underlying continuous
            distribution.

        Returns
        -------
        float
            Sum of the log-probabilities of `endog` given `params`.
        """
        # this does not allow exog yet,
        # model `params` are also distribution `args`
        # For regression model this needs to be replaced by a conversion method
        args = params
        ll = np.log(self.distr._pmf(self.endog, *args))
        return ll.sum()

    def predict(self, params, exog=None, which=None, k_max=20):
        """
        Predict values for the discretized distribution.

        Parameters
        ----------
        params : array_like
            Shape (and scale) parameters of the underlying continuous
            distribution.
        exog : None
            Explanatory variables are not supported. The ``exog`` argument
            is only included for consistency in the signature across
            models.
        which : str, optional
            Statistic to predict. The only currently implemented value is
            "probs", which returns the probability mass function evaluated
            at ``0, 1, ..., k_max - 1``. Any other value, including the
            default of None, raises a ``ValueError``.
        k_max : int, optional
            Number of support points, starting at zero, for which
            probabilities are returned.

        Returns
        -------
        ndarray
            Probability mass function evaluated at ``0, 1, ..., k_max - 1``.
        """
        if exog is not None:
            raise ValueError("exog is not supported")

        args = params
        if which == "probs":
            pr = self.distr.pmf(np.arange(k_max), *args)
            return pr
        else:
            raise ValueError('only which="probs" is currently implemented')

    def get_distr(self, params):
        """
        Frozen distribution instance of the discrete distribution.

        Parameters
        ----------
        params : array_like
            Shape (and scale) parameters of the underlying continuous
            distribution.

        Returns
        -------
        rv_discrete_frozen
            Frozen distribution instance of the discretized distribution
            with `params` substituted for the shape parameters.
        """
        args = params
        distr = self.distr(*args)
        return distr


# statsmodels 0.15 had these, deprecated until 0.18
__getattr__ = deprecated_getattr(
    __name__,
    {
        "deprecate_kwarg": "statsmodels.compat.pandas:deprecate_kwarg",
    },
)
