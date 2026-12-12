"""
Skew normal, skew t, Gram-Charlier and transformed distributions

.. deprecated:: 0.16.0

   Everything in this module except ``ACSkewT_gen`` is deprecated and will be
   removed after statsmodels 0.18 is released. Use ``scipy.stats.skewnorm``
   for the skew normal distribution,
   ``statsmodels.distributions.ExpandedNormal`` (the Edgeworth series) for the
   Gram-Charlier expansion, the distributions in ``scipy.stats`` for the
   transformed distributions and ``scipy.stats.multivariate_normal.cdf`` for
   the multivariate normal cdf.
"""

import warnings

import numpy as np
from numpy import exp, poly1d, sqrt
import scipy
from scipy import special, stats
from scipy.stats import distributions

from statsmodels.stats.moment_helpers import mc2mvsk, mvsk2mc

try:
    from scipy.stats._mvn import mvndst
except ImportError:

    def mvndst(*args, **kwargs):
        raise ImportError("mvndst not available. Much use SciPy < 1.16.0")


_EXPANDED_NORMAL = (
    "statsmodels.distributions.ExpandedNormal (the Edgeworth series, which has "
    "the same four moments but a different density)"
)
_MVN_CDF = "scipy.stats.multivariate_normal.cdf"


def _deprecation_message(name, replacement):
    if replacement is None:
        return (
            f"statsmodels.sandbox.distributions.extras.{name} is not used by "
            "statsmodels and is deprecated. It will be removed after "
            "statsmodels 0.18 is released."
        )
    return (
        f"statsmodels.sandbox.distributions.extras.{name} is deprecated and "
        "will be removed after statsmodels 0.18 is released. Use "
        f"{replacement} instead."
    )


def _deprecated(name, replacement=None):
    # stacklevel 3: the caller of the deprecated function or class
    warnings.warn(
        _deprecation_message(name, replacement), FutureWarning, stacklevel=3
    )


class _SkewNorm_gen(distributions.rv_continuous):
    """univariate Skew-Normal distribution of Azzalini

    class follows scipy.stats.distributions pattern
    but with __init__


    """

    def __init__(self):
        distributions.rv_continuous.__init__(
            self,
            name="Skew Normal distribution",
            shapes="alpha",
        )

    def _argcheck(self, alpha):
        return 1  # (alpha >= 0)

    def _rvs(self, alpha, size=None, random_state=None):
        # see http://azzalini.stat.unipd.it/SN/faq.html
        delta = alpha / np.sqrt(1 + alpha**2)
        u0 = stats.norm.rvs(size=size, random_state=random_state)
        u1 = delta * u0 + np.sqrt(1 - delta**2) * stats.norm.rvs(
            size=size, random_state=random_state
        )
        return np.where(u0 > 0, u1, -u1)

    def _munp(self, n, alpha):
        # use pdf integration with _mom0_sc if only _pdf is defined.
        # default stats calculation uses ppf, which is much slower
        return self._mom0_sc(n, alpha)

    def _pdf(self, x, alpha):
        # 2*normpdf(x)*normcdf(alpha*x)
        return (
            2.0 / np.sqrt(2 * np.pi) * np.exp(-(x**2) / 2.0) * special.ndtr(alpha * x)
        )

    def _stats_skip(self, x, alpha, moments="mvsk"):
        # skip for now to force moment integration as check
        pass


class SkewNorm_gen(_SkewNorm_gen):
    """
    Skew normal distribution of Azzalini

    .. deprecated:: 0.16.0

       ``SkewNorm_gen`` is deprecated and will be removed after statsmodels
       0.18 is released. Use ``scipy.stats.skewnorm`` instead.
    """

    def __init__(self):
        _deprecated(type(self).__name__, "scipy.stats.skewnorm")
        super().__init__()


_skewnorm = _SkewNorm_gen()


# generated the same way as distributions in stats.distributions
class _SkewNorm2_gen(distributions.rv_continuous):
    """univariate Skew-Normal distribution of Azzalini

    class follows scipy.stats.distributions pattern

    """

    def _argcheck(self, alpha):
        return 1  # where(alpha>=0, 1, 0)

    def _pdf(self, x, alpha):
        # 2*normpdf(x)*normcdf(alpha*x
        return (
            2.0 / np.sqrt(2 * np.pi) * np.exp(-(x**2) / 2.0) * special.ndtr(alpha * x)
        )


class SkewNorm2_gen(_SkewNorm2_gen):
    """
    Skew normal distribution of Azzalini

    .. deprecated:: 0.16.0

       ``SkewNorm2_gen`` is deprecated and will be removed after statsmodels
       0.18 is released. Use ``scipy.stats.skewnorm`` instead.
    """

    def __init__(self, *args, **kwargs):
        _deprecated(type(self).__name__, "scipy.stats.skewnorm")
        super().__init__(*args, **kwargs)


_skewnorm2 = _SkewNorm2_gen(
    name="Skew Normal distribution",
    shapes="alpha",
)


class ACSkewT_gen(distributions.rv_continuous):
    r"""
    Skew t distribution of Azzalini and Capitanio

    A continuous distribution in the pattern of the distributions in
    ``scipy.stats``. Its methods take the shape parameters ``df`` and
    ``alpha``, followed by ``loc`` and ``scale``, for example
    ``pdf(x, df, alpha, loc=0, scale=1)``.

    Notes
    -----
    The probability density function is

    .. math::

       f(x; \nu, \alpha) = 2 t_\nu(x)
       T_{\nu + 1}\left(\alpha x \sqrt{\frac{\nu + 1}{x^2 + \nu}}\right)

    where :math:`t_\nu` and :math:`T_\nu` are the density and the
    cumulative distribution function of Student's t distribution with
    :math:`\nu` degrees of freedom. The degrees of freedom ``df``
    :math:`= \nu > 0` and the shape ``alpha`` :math:`= \alpha` is real.
    ``alpha = 0`` gives Student's t distribution, ``alpha > 0`` skews the
    distribution to the right and ``alpha < 0`` to the left, and
    :math:`f(x; \nu, -\alpha) = f(-x; \nu, \alpha)`. As ``df`` tends to
    infinity, the distribution tends to the skew normal distribution of
    Azzalini (1985), ``scipy.stats.skewnorm``. Both tails decay like
    :math:`|x|^{-\nu - 1}`.

    A random variable with this distribution is :math:`Z / \sqrt{V / \nu}`
    where :math:`Z` has a skew normal distribution with shape
    :math:`\alpha` and :math:`V` an independent chi-square distribution
    with :math:`\nu` degrees of freedom. Random draws are generated in this
    way. The cdf is computed by numerical integration of the density, and
    the quantiles by inverting it numerically.

    This distribution differs from the skew t distribution of Jones and
    Faddy (``scipy.stats.jf_skew_t``), whose tails decay at different rates
    when it is skewed.

    References
    ----------
    .. [1] Azzalini, A. and Capitanio, A. (2003). Distributions generated by
       perturbation of symmetry with emphasis on a multivariate skew
       t-distribution. Journal of the Royal Statistical Society, Series B,
       65(2), 367-389.
    .. [2] Azzalini, A. (1985). A class of distributions which includes the
       normal ones. Scandinavian Journal of Statistics, 12(2), 171-178.

    Examples
    --------
    >>> import numpy as np
    >>> from statsmodels.sandbox.distributions.extras import ACSkewT_gen
    >>> skewt = ACSkewT_gen()
    >>> skewt.pdf([-1.0, 0.0, 1.0], 5, 3)
    array([0.00527412, 0.37960669, 0.43408548])

    The probability of a negative value is ``1 / 2 - arctan(alpha) / pi``

    >>> float(skewt.cdf(0.0, 5, 3))
    0.10241638234956692
    >>> skewt.rvs(5, 3, size=3, random_state=np.random.default_rng(0))
    array([0.86192578, 0.6149016 , 0.85361492])
    """

    def __init__(self, **kwds):
        # Freezing creates a new instance with the keywords of
        # rv_continuous.__init__
        kwds.setdefault("name", "Skew T distribution")
        super().__init__(**kwds)

    #             extradoc = """
    # Skewed T distribution by Azzalini, A. & Capitanio, A. (2003)_
    #
    # the pdf is given by:
    #  pdf(x) = 2.0 * t.pdf(x, df) * t.cdf(df+1, alpha*x*np.sqrt((1+df)/(x**2+df)))
    #
    # with alpha >=0
    #
    # Note: different from skewed t distribution by Hansen 1999
    # .._
    # Azzalini, A. & Capitanio, A. (2003), Distributions generated by perturbation of
    # symmetry with emphasis on a multivariate skew-t distribution,
    # appears in J.Roy.Statist.Soc, series B, vol.65, pp.367-389
    #
    # """                               )

    def _argcheck(self, df, alpha):
        return ~np.isnan(alpha) * (df > 0)

    #    def _arg_check(self, alpha):
    #        return np.where(alpha>=0, 0, 1)
    #    def _argcheck(self, alpha):
    #        return np.where(alpha>=0, 1, 0)

    def _rvs(self, df, alpha, size=None, random_state=None):
        # see http://azzalini.stat.unipd.it/SN/faq.html
        # delta = alpha/np.sqrt(1+alpha**2)
        V = stats.chi2.rvs(df, size=size, random_state=random_state)
        z = stats.skewnorm.rvs(alpha, size=size, random_state=random_state)
        return z / np.sqrt(V / df)

    def _munp(self, n, df, alpha):
        # Z = X / sqrt(V / df) with X skew normal(alpha) and V chi2(df)
        # independent, so that E[Z**n] = E[X**n] * E[(df / V)**(n / 2)].
        # X = delta * |U0| + sqrt(1 - delta**2) * U1 with U0, U1 independent
        # standard normal, and E|U|**k = 2**(k / 2) * gamma((k + 1) / 2) /
        # sqrt(pi), which is also E[U**k] for even k.
        delta = alpha / np.sqrt(1 + alpha**2)
        mom_x = 0.0
        for j in range(n + 1):
            k = n - j
            if k % 2:
                continue
            mom_x = mom_x + (
                special.comb(n, j)
                * delta**j
                * (1 - delta**2) ** (k / 2)
                * 2 ** (n / 2)
                * special.gamma((j + 1) / 2)
                * special.gamma((k + 1) / 2)
                / np.pi
            )
        # E[(df / V)**(n / 2)] = (df / 2)**(n / 2) * gamma((df - n) / 2)
        # / gamma(df / 2), finite for df > n only
        with np.errstate(divide="ignore", invalid="ignore"):
            mom = mom_x * (df / 2) ** (n / 2) / special.poch((df - n) / 2, n / 2)
        # The n-th moment is infinite for even n and undefined for odd n when
        # df <= n, because both tails decay like |x|**(-df - 1)
        return np.where(df > n, mom, np.nan if n % 2 else np.inf)

    def _stats(self, df, alpha):
        mu, mu2p, mu3p, mu4p = (self._munp(n, df, alpha) for n in range(1, 5))
        with np.errstate(invalid="ignore"):
            mu2 = mu2p - mu**2
            g1 = (mu3p - 3 * mu * mu2 - mu**3) / mu2**1.5
            mu4 = mu4p - 4 * mu * mu3p + 6 * mu**2 * mu2p - 3 * mu**4
            g2 = mu4 / mu2**2 - 3
        # For 2 < df <= 4 the fourth moment is infinite and the variance finite
        g2 = np.where((df > 2) & (df <= 4), np.inf, g2)
        return mu, mu2, g1, g2

    def _pdf(self, x, df, alpha):
        # 2*normpdf(x)*normcdf(alpha*x)
        return (
            2.0
            * distributions.t._pdf(x, df)
            * special.stdtr(df + 1, alpha * x * np.sqrt((1 + df) / (x**2 + df)))
        )


def _hermnorm(N):
    # return the negatively normalized hermite polynomials up to order N-1
    #  (inclusive)
    #  using the recursive relationship
    #  p_n+1 = p_n(x)' - x*p_n(x)
    #   and p_0(x) = 1
    plist = [None] * N
    plist[0] = poly1d(1)
    for n in range(1, N):
        plist[n] = plist[n - 1].deriv() - poly1d([1, 0]) * plist[n - 1]
    return plist


def pdf_moments_st(cnt):
    """Return the Gaussian expanded pdf function given the list of central
    moments (first one is mean).

    version of scipy.stats, any changes ?
    the scipy.stats version has a bug and returns normal distribution

    .. deprecated:: 0.16.0

       ``pdf_moments_st`` is deprecated and will be removed after
       statsmodels 0.18 is released. Use
       ``statsmodels.distributions.ExpandedNormal`` (the Edgeworth series,
       which has the same four moments but a different density) instead. It
       is known to raise TypeError when more than two moments are given.
    """
    _deprecated("pdf_moments_st", _EXPANDED_NORMAL)

    N = len(cnt)
    if N < 2:
        raise ValueError(
            "At least two moments must be given to approximate the pdf."
        )

    totp = poly1d(1)
    sig = sqrt(cnt[1])
    mu = cnt[0]
    if N > 2:
        Dvals = _hermnorm(N + 1)
    for k in range(3, N + 1):
        # Find Ck
        Ck = 0.0
        for n in range((k - 3) / 2):
            m = k - 2 * n
            if m % 2:  # m is odd
                momdiff = cnt[m - 1]
            else:
                momdiff = cnt[m - 1] - sig * sig * scipy.factorial2(m - 1)
            Ck += Dvals[k][m] / sig**m * momdiff
        # Add to totp
        raise SystemError
        print(Dvals)
        print(Ck)
        totp = totp + Ck * Dvals[k]

    def thisfunc(x):
        xn = (x - mu) / sig
        return totp(xn) * exp(-xn * xn / 2.0) / sqrt(2 * np.pi) / sig

    return thisfunc, totp


def pdf_mvsk(mvsk):
    """Return the Gaussian expanded pdf function given the list of 1st, 2nd
    moment and skew and Fisher (excess) kurtosis.

    .. deprecated:: 0.16.0

       ``pdf_mvsk`` is deprecated and will be removed after statsmodels 0.18
       is released. Use ``statsmodels.distributions.ExpandedNormal`` (the
       Edgeworth series, which has the same four moments but a different
       density) instead.

    Parameters
    ----------
    mvsk : list of mu, mc2, skew, kurt
        distribution is matched to these four moments

    Returns
    -------
    pdffunc : function
        function that evaluates the pdf(x), where x is the non-standardized
        random variable.


    Notes
    -----

    Changed so it works only if four arguments are given. Uses explicit
    formula, not loop.

    This implements a Gram-Charlier expansion of the normal distribution
    where the first 2 moments coincide with those of the normal distribution
    but skew and kurtosis can deviate from it.

    In the Gram-Charlier distribution it is possible that the density
    becomes negative. This is the case when the deviation from the
    normal distribution is too large.



    References
    ----------
    https://en.wikipedia.org/wiki/Edgeworth_series
    Johnson N.L., S. Kotz, N. Balakrishnan: Continuous Univariate
    Distributions, Volume 1, 2nd ed., p.30
    """
    _deprecated("pdf_mvsk", _EXPANDED_NORMAL)
    return _pdf_mvsk(mvsk)


def _pdf_mvsk(mvsk):
    N = len(mvsk)
    if N < 4:
        raise ValueError("Four moments must be given to approximate the pdf.")

    mu, mc2, skew, kurt = mvsk

    totp = poly1d(1)
    sig = sqrt(mc2)
    if N > 2:
        Dvals = _hermnorm(N + 1)
        C3 = skew / 6.0
        C4 = kurt / 24.0
        # Note: Hermite polynomial for order 3 in _hermnorm is negative
        # instead of positive
        totp = totp - C3 * Dvals[3] + C4 * Dvals[4]

    def pdffunc(x):
        xn = (x - mu) / sig
        return totp(xn) * np.exp(-xn * xn / 2.0) / np.sqrt(2 * np.pi) / sig

    return pdffunc


def pdf_moments(cnt):
    """Return the Gaussian expanded pdf function given the list of central
    moments (first one is mean).

    Changed so it works only if four arguments are given. Uses explicit
    formula, not loop.

    .. deprecated:: 0.16.0

       ``pdf_moments`` is deprecated and will be removed after statsmodels
       0.18 is released. Use ``statsmodels.distributions.ExpandedNormal``
       (the Edgeworth series, which has the same four moments but a
       different density) instead.

    Notes
    -----

    This implements a Gram-Charlier expansion of the normal distribution
    where the first 2 moments coincide with those of the normal distribution
    but skew and kurtosis can deviate from it.

    In the Gram-Charlier distribution it is possible that the density
    becomes negative. This is the case when the deviation from the
    normal distribution is too large.



    References
    ----------
    https://en.wikipedia.org/wiki/Edgeworth_series
    Johnson N.L., S. Kotz, N. Balakrishnan: Continuous Univariate
    Distributions, Volume 1, 2nd ed., p.30
    """
    _deprecated("pdf_moments", _EXPANDED_NORMAL)
    N = len(cnt)
    if N < 2:
        raise ValueError(
            "At least two moments must be given to approximate the pdf."
        )

    mc, mc2, mc3, mc4 = cnt
    skew = mc3 / mc2**1.5
    kurt = mc4 / mc2**2.0 - 3.0  # Fisher kurtosis, excess kurtosis

    totp = poly1d(1)
    sig = sqrt(cnt[1])
    mu = cnt[0]
    if N > 2:
        Dvals = _hermnorm(N + 1)
        C3 = skew / 6.0
        C4 = kurt / 24.0
        totp = totp - C3 * Dvals[3] + C4 * Dvals[4]

    def thisfunc(x):
        xn = (x - mu) / sig
        return totp(xn) * np.exp(-xn * xn / 2.0) / np.sqrt(2 * np.pi) / sig

    return thisfunc


class NormExpan_gen(distributions.rv_continuous):
    """Gram-Charlier Expansion of Normal distribution

    class follows scipy.stats.distributions pattern
    but with __init__

    .. deprecated:: 0.16.0

       ``NormExpan_gen`` is deprecated and will be removed after statsmodels
       0.18 is released. Use ``statsmodels.distributions.ExpandedNormal``
       (the Edgeworth series, which has the same four moments but a
       different density) instead. It is known to raise TypeError when it
       is frozen.
    """

    def __init__(self, args, **kwds):
        _deprecated(type(self).__name__, _EXPANDED_NORMAL)
        # todo: replace with super call
        distributions.rv_continuous.__init__(
            self,
            name="Normal Expansion distribution",
            shapes=" ",
        )
        mode = kwds.get("mode", "sample")

        if mode == "sample":
            mu, sig, sk, kur = stats.describe(args)[2:]
            self.mvsk = (mu, sig, sk, kur)
            cnt = mvsk2mc((mu, sig, sk, kur))
        elif mode == "mvsk":
            cnt = mvsk2mc(args)
            self.mvsk = args
        elif mode == "centmom":
            cnt = args
            self.mvsk = mc2mvsk(cnt)
        else:
            raise ValueError("mode must be 'mvsk' or centmom")

        self.cnt = cnt
        self._pdf = _pdf_mvsk(self.mvsk)

    def _munp(self, n):
        # use pdf integration with _mom0_sc if only _pdf is defined.
        # default stats calculation uses ppf
        return self._mom0_sc(n)

    def _stats_skip(self):
        # skip for now to force numerical integration of pdf for testing
        return self.mvsk


_TRANSFORMED = (
    "the distribution of the transformed variable in scipy.stats or, with "
    "SciPy >= 1.15, a transformation of scipy.stats.make_distribution"
)


def get_u_argskwargs(**kwargs):
    """
    Split off the keywords with prefix ``u_``

    .. deprecated:: 0.16.0

       ``get_u_argskwargs`` is not used by statsmodels and is deprecated. It
       will be removed after statsmodels 0.18 is released. It is known to
       return the value of ``u_args`` under the key ``"args"`` instead of as
       the first result.
    """
    _deprecated("get_u_argskwargs")
    return _get_u_argskwargs(**kwargs)


def _get_u_argskwargs(**kwargs):
    # Todo: What's this? wrong spacing, used in Transf_gen TransfTwo_gen
    u_kwargs = {
        k.replace("u_", "", 1): v for k, v in kwargs.items() if k.startswith("u_")
    }
    u_args = u_kwargs.pop("u_args", None)
    return u_args, u_kwargs


class _Transf_gen(distributions.rv_continuous):
    """a class for non-linear monotonic transformation of a continuous random variable"""

    def __init__(self, kls, func, funcinv, *args, **kwargs):
        self.func = func
        self.funcinv = funcinv
        # explicit for self.__dict__.update(kwargs)
        # need to set numargs because inspection does not work
        self.numargs = kwargs.pop("numargs", 0)
        name = kwargs.pop("name", "transfdist")
        longname = kwargs.pop("longname", "Non-linear transformed distribution")
        kwargs.pop("extradoc", None)
        a = kwargs.pop("a", -np.inf)
        b = kwargs.pop("b", np.inf)
        self.decr = kwargs.pop("decr", False)
        # defines whether it is a decreasing (True)
        #       or increasing (False) monotonic transformation

        self.u_args, self.u_kwargs = _get_u_argskwargs(**kwargs)
        self.kls = kls  # (self.u_args, self.u_kwargs)
        # possible to freeze the underlying distribution

        super().__init__(a=a, b=b, name=name, longname=longname)

    def _rvs(self, *args, size=None, random_state=None):
        # The variable is func of the underlying one, as in _cdf and _ppf
        return self.func(
            self.kls._rvs(*args, size=size, random_state=random_state)
        )

    def _cdf(self, x, *args, **kwargs):
        if not self.decr:
            return self.kls._cdf(self.funcinv(x), *args, **kwargs)
            # note scipy _cdf only take *args not *kwargs
        else:
            return 1.0 - self.kls._cdf(self.funcinv(x), *args, **kwargs)

    def _ppf(self, q, *args, **kwargs):
        if not self.decr:
            return self.func(self.kls._ppf(q, *args, **kwargs))
        else:
            return self.func(self.kls._ppf(1 - q, *args, **kwargs))


class Transf_gen(_Transf_gen):
    """
    Distribution of a monotonic transformation of a continuous random variable

    .. deprecated:: 0.16.0

       ``Transf_gen`` is deprecated and will be removed after statsmodels
       0.18 is released. Use the distribution of the transformed variable in
       ``scipy.stats`` or, with SciPy >= 1.15, a transformation of
       ``scipy.stats.make_distribution`` instead. It is known to pass no
       shape parameters to the underlying distribution: they are taken as
       loc and scale of the transformed distribution.
    """

    def __init__(self, kls, func, funcinv, *args, **kwargs):
        _deprecated(type(self).__name__, _TRANSFORMED)
        super().__init__(kls, func, funcinv, *args, **kwargs)


def inverse(x):
    """
    Return 1 / x

    .. deprecated:: 0.16.0

       ``inverse`` is not used by statsmodels and is deprecated. It will be
       removed after statsmodels 0.18 is released.
    """
    _deprecated("inverse")
    return np.divide(1.0, x)


_mux, _stdx = 9.0, 1.0


def inversew(x):
    """
    Return 1 / (1 + mux + x * stdx) with mux = 9 and stdx = 1

    .. deprecated:: 0.16.0

       ``inversew`` is not used by statsmodels and is deprecated. It will be
       removed after statsmodels 0.18 is released.
    """
    _deprecated("inversew")
    return _inversew(x)


def _inversew(x):
    return 1.0 / (1 + _mux + x * _stdx)


def inversew_inv(x):
    """
    Return the inverse function of ``inversew``

    .. deprecated:: 0.16.0

       ``inversew_inv`` is not used by statsmodels and is deprecated. It will
       be removed after statsmodels 0.18 is released.
    """
    _deprecated("inversew_inv")
    return _inversew_inv(x)


def _inversew_inv(x):
    return (1.0 / x - 1.0 - _mux) / _stdx  # .np.divide(1.0,x)-10


def identit(x):
    """
    Return x

    .. deprecated:: 0.16.0

       ``identit`` is not used by statsmodels and is deprecated. It will be
       removed after statsmodels 0.18 is released.
    """
    _deprecated("identit")
    return x


_invdnormalg = _Transf_gen(
    stats.norm,
    _inversew,
    _inversew_inv,
    decr=True,
    numargs=0,
    name="discf",
    longname="normal-based discount factor",
    extradoc="\ndistribution of discount factor y=1/(1+x)) with x N(0.05,0.1**2)",
)

_lognormalg = _Transf_gen(
    stats.norm,
    np.exp,
    np.log,
    numargs=2,
    a=0,
    name="lnnorm",
    longname="Exp transformed normal",
)

_loggammaexpg = _Transf_gen(stats.gamma, np.log, np.exp, numargs=1)


class ExpTransf_gen(distributions.rv_continuous):
    """
    Distribution based on log/exp transformation

    the constructor can be called with a distribution class
    and generates the distribution of the transformed random variable

    .. deprecated:: 0.16.0

       ``ExpTransf_gen`` is deprecated and will be removed after statsmodels
       0.18 is released. Use ``scipy.stats.lognorm`` for the exponential of a
       normal variable or, with SciPy >= 1.15, ``scipy.stats.exp`` of
       ``scipy.stats.make_distribution`` instead. It is known to pass no
       shape parameters to the underlying distribution: they are taken as
       loc and scale of the transformed distribution.
    """

    def __init__(self, kls, *args, **kwargs):
        _deprecated(
            type(self).__name__,
            "scipy.stats.lognorm for the exponential of a normal variable or, "
            "with SciPy >= 1.15, scipy.stats.exp of "
            "scipy.stats.make_distribution",
        )
        # explicit for self.__dict__.update(kwargs)
        if "numargs" in kwargs:
            self.numargs = kwargs["numargs"]
        else:
            self.numargs = 1
        if "name" in kwargs:
            name = kwargs["name"]
        else:
            name = "Log transformed distribution"
        super().__init__(a=0, name=name)
        self.kls = kls

    def _cdf(self, x, *args):
        return self.kls.cdf(np.log(x), *args)

    def _ppf(self, q, *args):
        return np.exp(self.kls.ppf(q, *args))


class LogTransf_gen(distributions.rv_continuous):
    """Distribution based on log/exp transformation

    the constructor can be called with a distribution class
    and generates the distribution of the transformed random variable

    .. deprecated:: 0.16.0

       ``LogTransf_gen`` is deprecated and will be removed after statsmodels
       0.18 is released. Use ``scipy.stats.loggamma`` for the logarithm of a
       gamma variable or, with SciPy >= 1.15, ``scipy.stats.log`` of
       ``scipy.stats.make_distribution`` instead. It is known to have a
       default lower bound of 0, where the logarithm can be negative, and to
       pass no shape parameters to the underlying distribution.
    """

    def __init__(self, kls, *args, **kwargs):
        _deprecated(
            type(self).__name__,
            "scipy.stats.loggamma for the logarithm of a gamma variable or, "
            "with SciPy >= 1.15, scipy.stats.log of "
            "scipy.stats.make_distribution",
        )
        # explicit for self.__dict__.update(kwargs)
        if "numargs" in kwargs:
            self.numargs = kwargs["numargs"]
        else:
            self.numargs = 1
        if "name" in kwargs:
            name = kwargs["name"]
        else:
            name = "Log transformed distribution"
        if "a" in kwargs:
            a = kwargs["a"]
        else:
            a = 0

        super().__init__(a=a, name=name)
        self.kls = kls

    def _cdf(self, x, *args):
        return self.kls._cdf(np.exp(x), *args)

    def _ppf(self, q, *args):
        return np.log(self.kls._ppf(q, *args))


class _TransfTwo_gen(distributions.rv_continuous):
    """Distribution based on a non-monotonic (u- or hump-shaped transformation)

    the constructor can be called with a distribution class, and functions
    that define the non-linear transformation.
    and generates the distribution of the transformed random variable

    Note: the transformation, it's inverse and derivatives need to be fully
    specified: func, funcinvplus, funcinvminus, derivplus,  derivminus.
    Currently no numerical derivatives or inverse are calculated

    This can be used to generate distribution instances similar to the
    distributions in scipy.stats.

    """

    # a class for non-linear non-monotonic transformation of a continuous random variable
    def __init__(
        self,
        kls,
        func,
        funcinvplus,
        funcinvminus,
        derivplus,
        derivminus,
        *args,
        **kwargs,
    ):
        self.func = func
        self.funcinvplus = funcinvplus
        self.funcinvminus = funcinvminus
        self.derivplus = derivplus
        self.derivminus = derivminus
        # explicit for self.__dict__.update(kwargs)
        # need to set numargs because inspection does not work
        self.numargs = kwargs.pop("numargs", 0)
        name = kwargs.pop("name", "transfdist")
        longname = kwargs.pop("longname", "Non-linear transformed distribution")
        kwargs.pop("extradoc", None)
        a = kwargs.pop("a", -np.inf)  # attached to self in super
        b = kwargs.pop("b", np.inf)  # self.a, self.b would be overwritten
        self.shape = kwargs.pop("shape", False)
        # defines whether it is a `u` shaped or `hump' shaped
        #       transformation

        self.u_args, self.u_kwargs = _get_u_argskwargs(**kwargs)
        self.kls = kls  # (self.u_args, self.u_kwargs)
        # possible to freeze the underlying distribution

        super().__init__(
            a=a,
            b=b,
            name=name,
            shapes=kls.shapes,
            longname=longname,
        )

        # add enough info for self.freeze() to be able to reconstruct the instance
        self._ctor_param.update(
            dict(
                kls=kls,
                func=func,
                funcinvplus=funcinvplus,
                funcinvminus=funcinvminus,
                derivplus=derivplus,
                derivminus=derivminus,
                shape=self.shape,
            )
        )

    def _rvs(self, *args, size=None, random_state=None):
        return self.func(
            self.kls._rvs(*args, size=size, random_state=random_state)
        )

    def _pdf(self, x, *args, **kwargs):
        if self.shape == "u":
            signpdf = 1
        elif self.shape == "hump":
            signpdf = -1
        else:
            raise ValueError("shape can only be `u` or `hump`")

        return signpdf * (
            self.derivplus(x) * self.kls._pdf(self.funcinvplus(x), *args, **kwargs)
            - self.derivminus(x) * self.kls._pdf(self.funcinvminus(x), *args, **kwargs)
        )
        # note scipy _cdf only take *args not *kwargs

    def _cdf(self, x, *args, **kwargs):
        if self.shape == "u":
            return self.kls._cdf(self.funcinvplus(x), *args, **kwargs) - self.kls._cdf(
                self.funcinvminus(x), *args, **kwargs
            )
            # note scipy _cdf only take *args not *kwargs
        else:
            return 1.0 - self._sf(x, *args, **kwargs)

    def _sf(self, x, *args, **kwargs):
        if self.shape == "hump":
            return self.kls._cdf(self.funcinvplus(x), *args, **kwargs) - self.kls._cdf(
                self.funcinvminus(x), *args, **kwargs
            )
            # note scipy _cdf only take *args not *kwargs
        else:
            return 1.0 - self._cdf(x, *args, **kwargs)

    def _munp(self, n, *args, **kwargs):
        args = [np.squeeze(arg) for arg in args]
        out = np.squeeze(self._mom0_sc(n, *args))
        if np.isscalar(out):
            return float(out)
        return out


class TransfTwo_gen(_TransfTwo_gen):
    """
    Distribution of a u- or hump-shaped transformation of a random variable

    .. deprecated:: 0.16.0

       ``TransfTwo_gen`` is deprecated and will be removed after statsmodels
       0.18 is released. Use ``scipy.stats.chi2``, ``scipy.stats.f``,
       ``scipy.stats.halfnorm`` or ``scipy.stats.foldnorm`` or, with SciPy
       >= 1.15, the absolute value or a power of
       ``scipy.stats.make_distribution`` instead. It is known to raise
       ValueError (pdf) and RecursionError (cdf) when ``shape`` is not given.
    """

    def __init__(
        self,
        kls,
        func,
        funcinvplus,
        funcinvminus,
        derivplus,
        derivminus,
        *args,
        **kwargs,
    ):
        _deprecated(
            type(self).__name__,
            "scipy.stats.chi2, scipy.stats.f, scipy.stats.halfnorm or "
            "scipy.stats.foldnorm or, with SciPy >= 1.15, the absolute value "
            "or a power of scipy.stats.make_distribution",
        )
        super().__init__(
            kls,
            func,
            funcinvplus,
            funcinvminus,
            derivplus,
            derivminus,
            *args,
            **kwargs,
        )


class _SquareFunc:
    """class to hold quadratic function with inverse function and derivative

    using instance methods instead of class methods, if we want extension
    to parametrized function
    """

    def inverseplus(self, x):
        return np.sqrt(x)

    def inverseminus(self, x):
        return 0.0 - np.sqrt(x)

    def derivplus(self, x):
        return 0.5 / np.sqrt(x)

    def derivminus(self, x):
        return 0.0 - 0.5 / np.sqrt(x)

    def squarefunc(self, x):
        return np.power(x, 2)


class SquareFunc(_SquareFunc):
    """
    Square function with its inverse functions and derivatives

    .. deprecated:: 0.16.0

       ``SquareFunc`` is not used by statsmodels and is deprecated. It will
       be removed after statsmodels 0.18 is released.
    """

    def __init__(self):
        _deprecated(type(self).__name__)
        super().__init__()


_sqfunc = _SquareFunc()

_squarenormalg = _TransfTwo_gen(
    stats.norm,
    _sqfunc.squarefunc,
    _sqfunc.inverseplus,
    _sqfunc.inverseminus,
    _sqfunc.derivplus,
    _sqfunc.derivminus,
    shape="u",
    a=0.0,
    b=np.inf,
    numargs=0,
    name="squarenorm",
    longname="squared normal distribution",
)

_squaretg = _TransfTwo_gen(
    stats.t,
    _sqfunc.squarefunc,
    _sqfunc.inverseplus,
    _sqfunc.inverseminus,
    _sqfunc.derivplus,
    _sqfunc.derivminus,
    shape="u",
    a=0.0,
    b=np.inf,
    numargs=1,
    name="squarenorm",
    longname="squared t distribution",
)


def _negsquare_inverseplus(x):
    return np.sqrt(-x)


def _negsquare_inverseminus(x):
    return 0.0 - np.sqrt(-x)


def _negsquare_derivplus(x):
    return 0.0 - 0.5 / np.sqrt(-x)


def _negsquare_derivminus(x):
    return 0.5 / np.sqrt(-x)


def negsquarefunc(x):
    """
    Return -x**2

    .. deprecated:: 0.16.0

       ``negsquarefunc`` is not used by statsmodels and is deprecated. It
       will be removed after statsmodels 0.18 is released.
    """
    _deprecated("negsquarefunc")
    return _negsquarefunc(x)


def _negsquarefunc(x):
    return -np.power(x, 2)


_negsquarenormalg = _TransfTwo_gen(
    stats.norm,
    _negsquarefunc,
    _negsquare_inverseplus,
    _negsquare_inverseminus,
    _negsquare_derivplus,
    _negsquare_derivminus,
    shape="hump",
    a=-np.inf,
    b=0.0,
    numargs=0,
    name="negsquarenorm",
    longname="negative squared normal distribution",
)


def _abs_inverseplus(x):
    return x


def _abs_inverseminus(x):
    return 0.0 - x


def _abs_derivplus(x):
    return 1.0


def _abs_derivminus(x):
    return 0.0 - 1.0


def inverseplus(x):
    """
    Return x, the positive branch of the inverse of abs

    .. deprecated:: 0.16.0

       ``inverseplus`` is not used by statsmodels and is deprecated. It will
       be removed after statsmodels 0.18 is released.
    """
    _deprecated("inverseplus")
    return _abs_inverseplus(x)


def inverseminus(x):
    """
    Return -x, the negative branch of the inverse of abs

    .. deprecated:: 0.16.0

       ``inverseminus`` is not used by statsmodels and is deprecated. It will
       be removed after statsmodels 0.18 is released.
    """
    _deprecated("inverseminus")
    return _abs_inverseminus(x)


def derivplus(x):
    """
    Return 1.0, the derivative of ``inverseplus``

    .. deprecated:: 0.16.0

       ``derivplus`` is not used by statsmodels and is deprecated. It will be
       removed after statsmodels 0.18 is released.
    """
    _deprecated("derivplus")
    return _abs_derivplus(x)


def derivminus(x):
    """
    Return -1.0, the derivative of ``inverseminus``

    .. deprecated:: 0.16.0

       ``derivminus`` is not used by statsmodels and is deprecated. It will be
       removed after statsmodels 0.18 is released.
    """
    _deprecated("derivminus")
    return _abs_derivminus(x)


def absfunc(x):
    """
    Return abs(x)

    .. deprecated:: 0.16.0

       ``absfunc`` is not used by statsmodels and is deprecated. It will be
       removed after statsmodels 0.18 is released.
    """
    _deprecated("absfunc")
    return np.abs(x)


_absnormalg = _TransfTwo_gen(
    stats.norm,
    np.abs,
    _abs_inverseplus,
    _abs_inverseminus,
    _abs_derivplus,
    _abs_derivminus,
    shape="u",
    a=0.0,
    b=np.inf,
    numargs=0,
    name="absnorm",
    longname="absolute of normal distribution",
)

# status messages of mvndst
_informcode = {
    0: "normal completion with ERROR < EPS",
    1: """completion with ERROR > EPS and MAXPTS function values used;
                    increase MAXPTS to decrease ERROR;""",
    2: "N > 500 or N < 1",
}


def mvstdnormcdf(lower, upper, corrcoef, **kwds):
    """standardized multivariate normal cumulative distribution function

    This is a wrapper for scipy.stats._mvn.mvndst which calculates
    a rectangular integral over a standardized multivariate normal
    distribution.

    This function assumes standardized scale, that is the variance in each dimension
    is one, but correlation can be arbitrary, covariance = correlation matrix

    .. deprecated:: 0.16.0

       ``mvstdnormcdf`` is deprecated and will be removed after statsmodels
       0.18 is released. Use ``scipy.stats.multivariate_normal.cdf`` with
       ``lower_limit`` instead. It is known to raise ImportError with SciPy
       >= 1.16.

    Parameters
    ----------
    lower, upper : array_like, 1d
       lower and upper integration limits with length equal to the number
       of dimensions of the multivariate normal distribution. It can contain
       -np.inf or np.inf for open integration intervals
    corrcoef : float or array_like
       specifies correlation matrix in one of three ways, see notes
    optional keyword parameters to influence integration
        * maxpts : int, maximum number of function values allowed. This
             parameter can be used to limit the time. A sensible
             strategy is to start with `maxpts` = 1000*N, and then
             increase `maxpts` if ERROR is too large.
        * abseps : float absolute error tolerance.
        * releps : float relative error tolerance.

    Returns
    -------
    cdfvalue : float
        value of the integral


    Notes
    -----
    The correlation matrix corrcoef can be given in 3 different ways
    If the multivariate normal is two-dimensional than only the
    correlation coefficient needs to be provided.
    For general dimension the correlation matrix can be provided either
    as a one-dimensional array of the upper triangular correlation
    coefficients stacked by rows, or as full square correlation matrix

    See Also
    --------
    mvnormcdf : cdf of multivariate normal distribution without
        standardization

    Examples
    --------

    >>> print(mvstdnormcdf([-np.inf,-np.inf], [0.0,np.inf], 0.5))
    0.5
    >>> corr = [[1.0, 0, 0.5],[0,1,0],[0.5,0,1]]
    >>> print(mvstdnormcdf([-np.inf,-np.inf,-100.0], [0.0,0.0,0.0], corr, abseps=1e-6))
    0.166666399198
    >>> print(mvstdnormcdf([-np.inf,-np.inf,-100.0],[0.0,0.0,0.0],corr, abseps=1e-8))
    something wrong completion with ERROR > EPS and MAXPTS function values used;
                        increase MAXPTS to decrease ERROR; 1.048330348e-006
    0.166666546218
    >>> print(mvstdnormcdf([-np.inf,-np.inf,-100.0],[0.0,0.0,0.0], corr,
    ...     maxpts=100000, abseps=1e-8))
    0.166666588293

    """
    _deprecated("mvstdnormcdf", _MVN_CDF)
    return _mvstdnormcdf(lower, upper, corrcoef, **kwds)


def _mvstdnormcdf(lower, upper, corrcoef, **kwds):
    n = len(lower)
    # do not know if converting to array is necessary,
    # but it makes ndim check possible
    lower = np.array(lower)
    upper = np.array(upper)
    corrcoef = np.array(corrcoef)

    correl = np.zeros(int(n * (n - 1) / 2.0))  # dtype necessary?

    if (lower.ndim != 1) or (upper.ndim != 1):
        raise ValueError("can handle only 1D bounds")
    if len(upper) != n:
        raise ValueError("bounds have different lengths")
    if n == 2 and corrcoef.size == 1:
        correl = corrcoef
    elif corrcoef.ndim == 1 and len(corrcoef) == n * (n - 1) / 2.0:
        correl = corrcoef
    elif corrcoef.shape == (n, n):
        correl = corrcoef[np.tril_indices(n, -1)]
    else:
        raise ValueError("corrcoef has incorrect dimension")

    if "maxpts" not in kwds:
        if n > 2:
            kwds["maxpts"] = 10000 * n

    lowinf = np.isneginf(lower)
    uppinf = np.isposinf(upper)
    infin = 2.0 * np.ones(n)

    np.putmask(infin, lowinf, 0)  # infin.putmask(0,lowinf)
    np.putmask(infin, uppinf, 1)  # infin.putmask(1,uppinf)
    # this has to be last
    np.putmask(infin, lowinf * uppinf, -1)

    error, cdfvalue, inform = mvndst(lower, upper, infin, correl, **kwds)
    if inform:
        print("something wrong", _informcode[inform], error)
    return cdfvalue


def mvnormcdf(upper, mu, cov, lower=None, **kwds):
    """multivariate normal cumulative distribution function

    This is a wrapper for scipy.stats._mvn.mvndst which calculates
    a rectangular integral over a multivariate normal distribution.

    .. deprecated:: 0.16.0

       ``mvnormcdf`` is deprecated and will be removed after statsmodels 0.18
       is released. Use ``scipy.stats.multivariate_normal.cdf`` with
       ``lower_limit`` instead. It is known to raise ImportError with SciPy
       >= 1.16.

    Parameters
    ----------
    lower, upper : array_like, 1d
       lower and upper integration limits with length equal to the number
       of dimensions of the multivariate normal distribution. It can contain
       -np.inf or np.inf for open integration intervals
    mu : array_like, 1d
       list or array of means
    cov : array_like, 2d
       specifies covariance matrix
    optional keyword parameters to influence integration
        * maxpts : int, maximum number of function values allowed. This
             parameter can be used to limit the time. A sensible
             strategy is to start with `maxpts` = 1000*N, and then
             increase `maxpts` if ERROR is too large.
        * abseps : float absolute error tolerance.
        * releps : float relative error tolerance.

    Returns
    -------
    cdfvalue : float
        value of the integral


    Notes
    -----
    This function normalizes the location and scale of the multivariate
    normal distribution and then uses `mvstdnormcdf` to call the integration.

    See Also
    --------
    mvstdnormcdf : location and scale standardized multivariate normal cdf
    """
    _deprecated("mvnormcdf", _MVN_CDF)
    return _mvnormcdf(upper, mu, cov, lower=lower, **kwds)


def _mvnormcdf(upper, mu, cov, lower=None, **kwds):
    upper = np.array(upper)
    if lower is None:
        lower = -np.ones(upper.shape) * np.inf
    else:
        lower = np.array(lower)
    cov = np.array(cov)
    stdev = np.sqrt(np.diag(cov))  # standard deviation vector
    # do I need to make sure stdev is float and not int?
    # is this correct to normalize to corr?
    lower = (lower - mu) / stdev
    upper = (upper - mu) / stdev
    divrow = np.atleast_2d(stdev)
    corr = cov / divrow / divrow.T

    return _mvstdnormcdf(lower, upper, corr, **kwds)


# The module-level objects are served under their old names with a warning
_DEPRECATED = {
    "skewnorm": (_skewnorm, "scipy.stats.skewnorm"),
    "skewnorm2": (_skewnorm2, "scipy.stats.skewnorm"),
    "invdnormalg": (
        _invdnormalg,
        (
            "1 / (10 + scipy.stats.truncate(scipy.stats.Normal(), lb=-10)) "
            "(SciPy >= 1.15)"
        ),
    ),
    "lognormalg": (_lognormalg, "scipy.stats.lognorm(1)"),
    "loggammaexpg": (_loggammaexpg, "scipy.stats.loggamma"),
    "squarenormalg": (_squarenormalg, "scipy.stats.chi2(1)"),
    "squaretg": (_squaretg, "scipy.stats.f(1, df)"),
    "negsquarenormalg": (
        _negsquarenormalg,
        (
            "the reflection of scipy.stats.chi2(1) or, with SciPy >= 1.15, "
            "-(scipy.stats.Normal()**2)"
        ),
    ),
    "absnormalg": (_absnormalg, "scipy.stats.halfnorm"),
    "sqfunc": (_sqfunc, None),
    "mux": (_mux, None),
    "stdx": (_stdx, None),
    "informcode": (_informcode, None),
}


def __getattr__(name):
    if name in _DEPRECATED:
        obj, replacement = _DEPRECATED[name]
        warnings.warn(
            _deprecation_message(name, replacement), FutureWarning, stacklevel=2
        )
        return obj
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
