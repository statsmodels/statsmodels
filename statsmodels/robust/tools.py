"""
Created on Mar. 11, 2024 10:41:37 p.m.

Author: Josef Perktold
License: BSD-3

.. deprecated:: 0.16.0

   The table ``tukeybiweight_mvmean_eff_km`` is deprecated and will be removed
   after statsmodels 0.18 is released. Use ``tukeybiweight_mvmean_eff``.
"""

from typing import NamedTuple
import warnings

import numpy as np
from scipy import integrate, optimize, stats

from statsmodels.tools._decorators import _returns_python_scalars
from statsmodels.tools._validation import float_like
from statsmodels.tools.sm_exceptions import _stacklevel_outside_statsmodels


def _var_normal(norm):
    """
    Variance factor for asymptotic relative efficiency of mean M-estimator

    The reference distribution is the standard normal distribution.
    This assumes that the psi function is continuous.

    Relative efficiency is 1 / var_normal

    Parameters
    ----------
    norm : instance of a RobustNorm subclass.
        Norm for which variance for relative efficiency is computed.

    Returns
    -------
    float
        Variance factor.

    Notes
    -----
    This function does not verify that the assumption on the psi function and
    it's derivative hold.

    S-estimator for mean and regression also have the same variance and
    efficiency computation as M-estimators. Therefore, this function can
    be used also for S-estimators and other estimators that are locally
    equivalent to an M-estimator.

    Examples
    --------
    The following computes the relative efficiency of an M-estimator for the
    mean using HuberT norm. At the default tuning parameter, the relative
    efficiency is 95%.

    >>> from statsmodels.robust import norms
    >>> from statsmodels.robust.tools import _var_normal
    >>> v = _var_normal(norms.HuberT())
    >>> eff = 1 / v
    >>> v, eff
    (np.float64(1.05263129131111), np.float64(0.9500002595917941))

    References
    ----------
    Menenez et al., but it's also in all text books for robust statistics.
    """
    num = stats.norm.expect(lambda x: norm.psi(x) ** 2)
    # E[psi'(x)] = E[x psi(x)] for a continuous psi. The integrand has no jumps,
    # unlike psi_deriv of HuberT and Hampel, which quad does not integrate exactly
    denom = stats.norm.expect(lambda x: x * norm.psi(x)) ** 2
    return num / denom


def _var_normal_jump(norm):
    """
    Variance factor for asymptotic relative efficiency of mean M-estimator

    The reference distribution is the standard normal distribution.
    This allows for the case when the psi function is not continuous, i.e.
    has jumps as in TrimmedMean norm.

    Relative efficiency is 1 / var_normal

    Parameters
    ----------
    norm : instance of a RobustNorm subclass.
        Norm for which variance for relative efficiency is computed.

    Returns
    -------
    float
        Variance factor.

    Notes
    -----
    This function does not verify that the assumption on the psi function and
    it's derivative hold.

    Examples
    --------
    >>> from statsmodels.robust import norms
    >>> from statsmodels.robust.tools import _var_normal_jump
    >>> v = _var_normal_jump(norms.HuberT())
    >>> eff = 1 / v
    >>> v, eff
    (np.float64(1.05263), np.float64(0.95000))

    References
    ----------
    Menenez et al., but it's also in all text books for robust statistics.
    """
    num = stats.norm.expect(lambda x: norm.psi(x)**2)

    def func(x):
        # derivative normal pdf
        # d/dx(exp(-x^2/2)/sqrt(2 π)) = -(e^(-x^2/2) x)/sqrt(2 π)
        return norm.psi(x) * (- x * np.exp(-x**2/2) / np.sqrt(2 * np.pi))

    denom = integrate.quad(func, -np.inf, np.inf)[0]
    return num / denom**2


def _get_tuning_param(norm, eff, kwd="c", kwargs=None, use_jump=False,
                      bracket=None,
                      ):
    """
    Tuning parameter for RLM norms for required relative efficiency

    Parameters
    ----------
    norm : instance of RobustNorm subclass
    eff : float in (0, 1)
        Required asymptotic relative efficiency compared to least squares
        at the normal reference distribution. For example, ``eff=0.95`` for
        95% efficiency.
    kwd : str, optional
        Name of keyword for tuning parameter.
    kwargs : dict or None, optional
        Dict for other keyword parameters.
    use_jump : bool, optional
        If False (default), then use computation that require continuous
        psi function.
        If True, then use computation then the psi function can have jump
        discontinuities.
    bracket : tuple, optional
        Bracket with lower and upper bounds to use for scipy.optimize.brentq.
        If None, than a default bracket, currently [0.1, 10], is used.

    Returns
    -------
    float
        Value of tuning parameter to achieve asymptotic relative
        efficiency.
    """
    if bracket is None:
        bracket = [0.1, 10]

    if not use_jump:
        def func(c):
            # kwds.update({kwd: c})
            # return _var_normal(norm(**kwds)) - 1 / eff
            norm._set_tuning_param(c, inplace=True)
            return _var_normal(norm) - 1 / eff
    else:
        def func(c):
            norm._set_tuning_param(c, inplace=True)
            return _var_normal_jump(norm) - 1 / eff

    res = optimize.brentq(func, *bracket)
    return res


class TuningSEstimatorMeanResult(NamedTuple):
    """
    Result of :func:`tuning_s_estimator_mean`.

    Parameters
    ----------
    breakdown : float or ndarray
        Breakdown point(s), same as the `breakdown` function argument.
    eff : float or ndarray
        Relative efficiency at the given breakdown point(s).
    param : float or ndarray
        Tuning parameter for the norm at the given breakdown point(s).
    scale_bias : float or ndarray
        Correction term for Fisher consistency at the given breakdown
        point(s).
    all : list or ndarray
        The values `breakdown`, `eff`, `param` and `scale_bias`. A list of
        the four values for a single breakdown point, otherwise an array
        with these four rows and one column for each breakdown point.
    """

    breakdown: float | np.ndarray
    eff: float | np.ndarray
    param: float | np.ndarray
    scale_bias: float | np.ndarray
    all: np.ndarray


@_returns_python_scalars
def tuning_s_estimator_mean(norm, breakdown=None):
    """
    Tuning parameter and scale bias correction for S-estimators of mean

    The reference distribution is the normal distribution.
    This requires a (hard) redescending norm, i.e., with finite max rho.

    Parameters
    ----------
    norm : RobustNorm
        Norm with a finite maximum of rho, for example TukeyBiweight.
    breakdown : float or sequence of float, optional
        Desired breakdown point between 0 and 0.5.
        Default if breakdown is None is the list of breakdown points
        0.5, 0.45, ..., 0.05.

    Returns
    -------
    TuningSEstimatorMeanResult
        Named tuple with `breakdown`, `eff`, `param`, and `scale_bias`.
        See :class:`TuningSEstimatorMeanResult` for details.

    Notes
    -----
    .. versionchanged:: 0.16.0

       `norm` is not modified. It used to keep the tuning parameter of the
       last breakdown point.

    Based on Rousseeuw and Leroy (1987). See table 19, p. 142 that can be
    replicated by this function for TukeyBiweight norm.
    Note, the results of this function are based computation without rounding
    to decimal precision, and differ in some cases in the last digit from
    the table by Rousseeuw and Leroy.

    Numerical expectation and root finding based on scipy integrate and
    optimize.

    TODO: more options for details, numeric approximation and root finding.
    There is currently no feasibility check in functions.

    References
    ----------
    Rousseeuw and Leroy book
    """
    if breakdown is None:
        bps = [0.5, 0.45, 0.40, 0.35, 0.30, 0.25, 0.20, 0.15, 0.1, 0.05]
    else:
        # allow for scalar bp
        try:
            _ = iter(breakdown)
            bps = breakdown
        except TypeError:
            bps = [breakdown]

    # the root finding changes the tuning parameter, work on a copy
    norm = norm._set_tuning_param(2.0, inplace=False)

    def func(c):
        norm_ = norm
        norm_._set_tuning_param(c, inplace=True)
        bp = stats.norm.expect(norm_.rho) / norm_.max_rho()
        return bp

    res = []
    for bp in bps:
        c_bp = optimize.brentq(lambda c0, bp: func(c0) - bp, 0.1, 10, args=(bp,))
        norm._set_tuning_param(c_bp, inplace=True)  # inplace modification
        eff = 1 / _var_normal(norm)
        b = stats.norm.expect(norm.rho)
        res.append([bp, eff, c_bp, b])

    if np.size(bps) > 1:
        res = np.asarray(res).T
    else:
        # use one list
        res = res[0]

    res2 = TuningSEstimatorMeanResult(
        breakdown=res[0],
        eff=res[1],
        param=res[2],
        scale_bias=res[3],
        all=res,
        )

    return res2


@_returns_python_scalars
def scale_bias_cov_biw(c, k_vars):
    """
    Multivariate scale bias correction for TukeyBiweight norm

    This uses the chisquare distribution as reference distribution for the
    squared Mahalanobis distance.

    Parameters
    ----------
    c : float
        Tuning parameter for the TukeyBiweight norm.
    k_vars : int
        Number of random variables in the multivariate data.

    Returns
    -------
    b : float
        Scale bias correction term.
    breakdown_point : float
        Breakdown point computed as scale bias divided by max rho.

    Notes
    -----
    .. versionchanged:: 0.16.0

       `c` is converted to float. With an int8 or uint8 `c` the results were
       wrong.
    """
    # small integer types overflow in the powers of c
    c = float_like(c, "c")
    p = k_vars  # alias for formula
    chip, chip2, chip4, chip6 = stats.chi2.cdf(c**2, [p, p + 2, p + 4, p + 6])
    b = p / 2 * chip2 - p * (p + 2) / (2 * c**2) * chip4
    b += p * (p + 2) * (p + 4) / (6 * c**4) * chip6 + c**2 / 6 * (1 - chip)
    return b, b / (c**2 / 6)


@_returns_python_scalars
def scale_bias_cov(norm, k_vars):
    """
    Multivariate scale bias correction

    Parameters
    ----------
    norm : RobustNorm
        The rho function of the norm is used in the moment condition for
        estimating scale.
    k_vars : int
        Number of random variables in the multivariate data.

    Returns
    -------
    scale_bias : float
        Scale bias correction term.
    breakdown_point : float
        Breakdown point computed as scale bias divided by max rho.
    """

    def rho(x):
        return norm.rho(np.sqrt(x))
    scale_bias = stats.chi2.expect(rho, args=(k_vars,))
    return scale_bias, scale_bias / norm.max_rho()


def tuning_s_cov(norm, k_vars, breakdown_point=0.5, limits=()):
    """
    Tuning parameter for multivariate S-estimator given breakdown point

    Parameters
    ----------
    norm : RobustNorm
        The rho function of the norm is used in the moment condition for
        estimating scale. If `norm` is an instance of `TukeyBiweight`, a
        closed form solution is used, otherwise a copy of `norm` is used
        for the root finding.
    k_vars : int
        Number of random variables in the multivariate data.
    breakdown_point : float, optional
        Desired breakdown point in (0, 0.5]. Default is 0.5.
    limits : tuple, optional
        Limits for rootfinding with scipy.optimize.brentq.
        If empty, the default limits (0.5, 30) are used.

    Returns
    -------
    float
        Tuning parameter for the norm to achieve the desired breakdown
        point.
    """
    from .norms import TukeyBiweight  # avoid circular import

    if not limits:
        limits = (0.5, 30)

    if isinstance(norm, TukeyBiweight):
        def func(c):
            return scale_bias_cov_biw(c, k_vars)[1] - breakdown_point
    else:
        norm = norm._set_tuning_param(2., inplace=False)  # create copy

        def func(c):
            norm._set_tuning_param(c, inplace=True)
            return scale_bias_cov(norm, k_vars)[1] - breakdown_point

    p_tune = optimize.brentq(func, limits[0], limits[1])
    return p_tune


@_returns_python_scalars
def eff_mvmean(norm, k_vars):
    """
    Efficiency for M-estimator of multivariate mean at normal distribution

    This also applies to estimators that are locally equivalent to an
    M-estimator such as S- and MM-estimators.

    Parameters
    ----------
    norm : RobustNorm
        Norm of the M-estimator.
    k_vars : int
        Number of variables in multivariate random variable, i.e., dimension.

    Returns
    -------
    eff : float
        Asymptotic relative efficiency of mean at normal distribution.
    alpha : float
        Numerical integral. Efficiency is beta**2 / alpha
    beta : float
        Numerical integral.

    Notes
    -----
    This implements equ. (5.3) p. 1671 in Lopuhaä 1989

    The psi function of the norm has to be continuous. The result is not
    valid for norms whose psi function has jumps, such as TrimmedMean.

    References
    ----------

    .. [1] Lopuhaä, Hendrik P. 1989. “On the Relation between S-Estimators
       and M-Estimators of Multivariate Location and Covariance.”
       The Annals of Statistics 17 (4): 1662-83.

    """
    k = k_vars  # shortcut

    def f_alpha(d):
        return norm.psi(d) ** 2 / k

    def f_beta(d):
        return (1 - 1 / k) * norm.weights(d) + 1 / k * norm.psi_deriv(d)

    alpha = stats.chi(k).expect(f_alpha)
    beta = stats.chi(k).expect(f_beta)
    return beta**2 / alpha, alpha, beta


@_returns_python_scalars
def eff_mvshape(norm, k_vars):
    """
    Efficiency of M-estimator of multivariate shape at normal distribution

    This also applies to estimators that are locally equivalent to an
    M-estimator such as S- and MM-estimators.

    Parameters
    ----------
    norm : RobustNorm
        Norm of the M-estimator.
    k_vars : int
        Number of variables in multivariate random variable, i.e., dimension.

    Returns
    -------
    eff : float
        Asymptotic relative efficiency of shape at normal distribution.
    a : float
        Numerical integral. Efficiency is b**2 / a
    b : float
        Numerical integral.

    Notes
    -----
    This implements sigma_1 in equ. (5.5) p. 1671 in Lopuhaä 1989.
    Efficiency of shape is approximately 1 / sigma1.

    The psi function of the norm has to be continuous. The result is not
    valid for norms whose psi function has jumps, such as TrimmedMean.

    References
    ----------

    .. [1] Lopuhaä, Hendrik P. 1989. “On the Relation between S-Estimators
       and M-Estimators of Multivariate Location and Covariance.”
       The Annals of Statistics 17 (4): 1662-83.

    """

    k = k_vars  # shortcut

    def f_a(d):
        return k * (k + 2) * norm.psi(d) ** 2 * d**2

    def f_b(d):
        return norm.psi_deriv(d) * d**2 + (k + 1) * norm.psi(d) * d

    a = stats.chi(k).expect(f_a)
    b = stats.chi(k).expect(f_b)
    return b**2 / a, a, b


def tuning_m_cov_eff(norm, k_vars, efficiency=0.95, eff_mean=True, limits=()):
    """
    Tuning parameter for multivariate M-estimator given efficiency

    This also applies to estimators that are locally equivalent to an
    M-estimator such as S- and MM-estimators.

    Parameters
    ----------
    norm : RobustNorm
        Norm of the M-estimator. A copy of the norm is used for the root
        finding.
    k_vars : int
        Number of variables in multivariate random variable, i.e., dimension.
    efficiency : float, optional
        Desired asymptotic relative efficiency of mean estimator, smaller
        than one. Default is 0.95.
    eff_mean : bool, optional
        If eff_mean is true (default), then tuning parameter is to achieve
        efficiency of mean estimate.
        If eff_mean is false, then tuning parameter is to achieve efficiency
        of shape estimate.
    limits : tuple, optional
        Limits for rootfinding with scipy.optimize.brentq.
        In some cases the interval limits for rootfinding can be too small
        and not cover the root. Current default limits are (0.5, 30).

    Returns
    -------
    float
        Tuning parameter for the norm to achieve desired efficiency, of the
        mean or of the shape, at the normal distribution.

    Notes
    -----
    This uses numerical integration and rootfinding and will be
    relatively slow.
    """
    if not limits:
        limits = (0.5, 30)

    # make copy of norm
    norm = norm._set_tuning_param(1, inplace=False)

    if eff_mean:
        def func(c):
            norm._set_tuning_param(c, inplace=True)
            return eff_mvmean(norm, k_vars)[0] - efficiency
    else:
        def func(c):
            norm._set_tuning_param(c, inplace=True)
            return eff_mvshape(norm, k_vars)[0] - efficiency

    p_tune = optimize.brentq(func, limits[0], limits[1])
    return p_tune


# relative efficiency for M and MM estimator of multivariate location
# Table 2 from Kudraszow and Maronna JMA 2011
# k in [1, 2, 3, 4, 5, 10], eff in [0.8, 0.9, 0.95
# (4, 0.95): 5.76 -. 5.81 to better match R rrcov and numerical integration
_tukeybiweight_mvmean_eff_km = {
        (1, 0.8): 3.14, (2, 0.8): 3.51, (3, 0.8): 3.82, (4, 0.8): 4.1,
        (5, 0.8): 4.34, (10, 0.8): 5.39,
        (1, 0.9): 3.88, (2, 0.9): 4.28, (3, 0.9): 4.62, (4, 0.9): 4.91,
        (5, 0.9): 5.18, (10, 0.9): 6.38,
        (1, 0.95): 4.68, (2, 0.95): 5.12, (3, 0.95): 5.48, (4, 0.95): 5.81,
        (5, 0.95): 6.1, (10, 0.95): 7.67,
        }

# Names that nothing in statsmodels uses. They are deprecated and kept
# until statsmodels 0.18 is released.
_DEPRECATED = {
    "tukeybiweight_mvmean_eff_km": _tukeybiweight_mvmean_eff_km,
}


def __getattr__(name):
    if name in _DEPRECATED:
        warnings.warn(
            f"statsmodels.robust.tools.{name} is not used by statsmodels and "
            "is deprecated. It will be removed after statsmodels 0.18 is "
            "released. Use tukeybiweight_mvmean_eff for the tuning constant "
            "of the multivariate biweight M-estimator.",
            FutureWarning,
            stacklevel=_stacklevel_outside_statsmodels(),
        )
        return _DEPRECATED[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


_table_biweight_mvmean_eff = np.array([
    [2.89717, 3.13691, 3.44369, 3.88266, 4.68506, 5.59682, 7.04139],
    [3.26396, 3.51006, 3.82643, 4.2821, 5.12299, 6.0869, 7.62344],
    [3.5721, 3.82354, 4.14794, 4.61754, 5.49025, 6.49697, 8.10889],
    [3.84155, 4.09757, 4.42889, 4.91044, 5.81032, 6.85346, 8.52956],
    [4.08323, 4.34327, 4.68065, 5.17267, 6.09627, 7.17117, 8.90335],
    [4.30385, 4.56746, 4.91023, 5.41157, 6.35622, 7.45933, 9.24141],
    [4.50783, 4.77466, 5.12228, 5.63199, 6.59558, 7.72408, 9.5512],
    [4.69828, 4.96802, 5.32006, 5.83738, 6.81817, 7.96977, 9.83797],
    [4.87744, 5.14986, 5.506, 6.03022, 7.02679, 8.19958, 10.10558],
    [5.04704, 5.32191, 5.68171, 6.21243, 7.22354, 8.41594, 10.35696],
    [5.20839, 5.48554, 5.84879, 6.38547, 7.41008, 8.62071, 10.59439],
    [5.36254, 5.64181, 6.00827, 6.55051, 7.58772, 8.81538, 10.81968],
    [5.51034, 5.7916, 6.16106, 6.7085, 7.75752, 9.00118, 11.03428],
    [5.65249, 5.9356, 6.3079, 6.86021, 7.92034, 9.17908, 11.23939],
    ])

_table_biweight_mvshape_eff = np.array([
    [3.57210, 3.82354, 4.14794, 4.61754, 5.49025, 6.49697, 8.10889],
    [3.84155, 4.09757, 4.42889, 4.91044, 5.81032, 6.85346, 8.52956],
    [4.08323, 4.34327, 4.68065, 5.17267, 6.09627, 7.17117, 8.90335],
    [4.30385, 4.56746, 4.91023, 5.41157, 6.35622, 7.45933, 9.24141],
    [4.50783, 4.77466, 5.12228, 5.63199, 6.59558, 7.72408, 9.55120],
    [4.69828, 4.96802, 5.32006, 5.83738, 6.81817, 7.96977, 9.83797],
    [4.87744, 5.14986, 5.50600, 6.03022, 7.02679, 8.19958, 10.10558],
    [5.04704, 5.32191, 5.68171, 6.21243, 7.22354, 8.41594, 10.35696],
    [5.20839, 5.48554, 5.84879, 6.38547, 7.41008, 8.62071, 10.59439],
    [5.36254, 5.64181, 6.00827, 6.55051, 7.58772, 8.81538, 10.81968],
    [5.51034, 5.79160, 6.16106, 6.70849, 7.75752, 9.00118, 11.03428],
    [5.65249, 5.93560, 6.30790, 6.86021, 7.92034, 9.17908, 11.23939],
    [5.78957, 6.07443, 6.44938, 7.00630, 8.07692, 9.34991, 11.43603],
    [5.92206, 6.20858, 6.58604, 7.14731, 8.22785, 9.51437, 11.62502],
    ])


def _convert_to_dict_mvmean_effs(eff_mean=True):
    effs_mvmean = [0.75, 0.8, 0.85, 0.9, 0.95, 0.975, 0.99]
    ks = list(range(1, 15))
    if eff_mean:
        table = _table_biweight_mvmean_eff
    else:
        table = _table_biweight_mvshape_eff
    tp = {}
    for i, k in enumerate(ks):
        for j, eff in enumerate(effs_mvmean):
            tp[(k, eff)] = table[i, j]

    return tp


tukeybiweight_mvmean_eff_d = _convert_to_dict_mvmean_effs(eff_mean=True)
tukeybiweight_mvshape_eff_d = _convert_to_dict_mvmean_effs(eff_mean=False)


@_returns_python_scalars
def tukeybiweight_mvmean_eff(k, eff, eff_mean=True):
    """
    Tuning parameter for biweight norm to achieve efficiency for mv-mean

    Uses values from precomputed table if available, otherwise computes it
    numerically and adds it to the module global dict.

    Parameters
    ----------
    k : int
        Number of variables in multivariate random variable, i.e., dimension.
    eff : float
        Desired asymptotic relative efficiency of mean estimator.
    eff_mean : bool, optional
        If eff_mean is true (default), then tuning parameter is to achieve
        efficiency of mean estimate.
        If eff_mean is false, then tuning parameter is to achieve efficiency
        of shape estimate.

    Returns
    -------
    float
        Tuning parameter for the TukeyBiweight norm to achieve the desired
        efficiency.
    """
    if eff_mean:
        table_dict = tukeybiweight_mvmean_eff_d
    else:
        table_dict = tukeybiweight_mvshape_eff_d

    try:
        tp = table_dict[(k, eff)]
    except KeyError:
        # compute and cache
        from .norms import TukeyBiweight  # avoid circular import
        norm = TukeyBiweight(c=1)
        tp = tuning_m_cov_eff(norm, k, efficiency=eff, eff_mean=eff_mean)
        table_dict[(k, eff)] = tp
    return tp
