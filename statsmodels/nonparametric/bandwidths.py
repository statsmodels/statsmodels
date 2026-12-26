from statsmodels.compat.pandas import Substitution

import numpy as np
from scipy.stats import norm, scoreatpercentile

from statsmodels.nonparametric import kde_kernels as kernels
from statsmodels.tools._decorators import _returns_python_scalars
from statsmodels.tools._validation import array_like, float_like, string_like


def _select_sigma(x, percentile=25):
    """
    Returns the smaller of std(X, ddof=1) or normalized IQR(X) over axis 0

    Parameters
    ----------
    x : array_like
        Array for which to get the dispersion estimate.
    percentile : float, optional
        The lower percentile of the inter-percentile range, in percent. The
        upper percentile is ``100 - percentile``. The range is normalized by
        the same range of the standard normal distribution, so that the
        result estimates the standard deviation when the data are normal.
        The default, 25, gives the interquartile range and uses Silverman's
        rounded normalizing constant of 1.349.  percentile must be strictly
        between 0 and 50.

    Returns
    -------
    float or ndarray
        The smaller of the sample standard deviation and the normalized
        inter-percentile range, for each column if ``x`` is 2-d. The
        standard deviation if the range is 0.

    References
    ----------
    Silverman (1986) p.47
    """
    x = array_like(x, "x", dtype=np.floating, allow_complex=False)
    percentile, normalize = _normal_percentile_range(percentile)
    upper = scoreatpercentile(x, 100 - percentile, axis=0)
    iqr = upper - scoreatpercentile(x, percentile, axis=0)
    IQR = iqr / normalize
    std_dev = np.std(x, axis=0, ddof=1)
    return np.where(IQR > 0, np.minimum(std_dev, IQR), std_dev)


def _normal_percentile_range(percentile):
    """
    The validated percentile and the inter-percentile range of N(0, 1)
    """
    percentile = float_like(percentile, "percentile")
    if not 0 < percentile < 50:
        raise ValueError("percentile must be between 0 and 50")
    if percentile == 25:
        # Silverman (1986) p.47 rounds the normal interquartile range to
        # four digits. The rounded value is retained for the default so
        # that the bandwidths it produces are unchanged.
        return percentile, 1.349
    return percentile, norm.ppf(1 - percentile / 100.0) - norm.ppf(percentile / 100.0)


def _effective_nobs(weights):
    """
    Kish's effective number of observations, (sum w)**2 / sum(w**2)

    n for equal weights. It is the number of observations of an unweighted
    sample whose mean has the variance of the weighted mean.
    """
    w = weights / weights.sum()
    return 1.0 / (w @ w)


def _weighted_quantiles(x, weights, probs):
    """
    Weighted quantiles that generalize type 7 of Hyndman and Fan (1996)

    The quantile of probability p is sum_i W_i x_(i), the weighted sum of
    the sorted observations with W_i = F(t_i) - F(t_(i-1)). t_i is the sum
    of the normalized weights of the i smallest observations, and F is the
    cdf of the uniform distribution on [(h - 1) / n, h / n] with
    h = (n - 1) * p + 1, where n is Kish's effective number of
    observations. Equal weights give the linear interpolation of
    ``np.percentile``, and observations with weight zero have no effect.

    References
    ----------
    Akinshin, A. (2023) "Weighted quantile estimators." arXiv:2304.07265.
    Hyndman, R.J. and Fan, Y. (1996) "Sample quantiles in statistical
        packages." The American Statistician, 50(4), 361-365.
    """
    order = np.argsort(x, kind="stable")
    x = x[order]
    w = weights[order] / weights.sum()
    nobs = 1.0 / (w @ w)
    t = np.r_[0.0, np.cumsum(w)]
    h = (nobs - 1) * np.asarray(probs, dtype=float)[:, None] + 1
    cdf = np.clip(nobs * t - h + 1, 0.0, 1.0)
    return np.diff(cdf, axis=1) @ x


def _weighted_select_sigma(x, weights, percentile=25):
    """
    The smaller of the weighted std and the weighted normalized IQR

    The variance is sum w (x - m)**2 / (sum w - sum w**2 / sum w), where m is
    the weighted mean, the variance of reliability weights that ``np.cov``
    computes with ``aweights``. The quantiles are those of
    `_weighted_quantiles`. Equal weights give the values of `_select_sigma`.
    """
    percentile, normalize = _normal_percentile_range(percentile)
    w = weights / weights.sum()
    mean = w @ x
    std_dev = np.sqrt((w @ (x - mean) ** 2) / (1 - w @ w))
    lower, upper = _weighted_quantiles(
        x, w, [percentile / 100.0, 1 - percentile / 100.0]
    )
    IQR = (upper - lower) / normalize
    if IQR > 0:
        return min(std_dev, IQR)
    return std_dev


# Univariate Rule of Thumb Bandwidths
@_returns_python_scalars
def bw_scott(x, kernel=None):
    """
    Scott's Rule of Thumb

    Parameters
    ----------
    x : array_like
        Array for which to get the bandwidth, 1-d, or 2-d with a variable in
        each column
    kernel : CustomKernel instance, optional
        Unused

    Returns
    -------
    bw : float or ndarray
        The estimate of the bandwidth, one for each column of a 2-d ``x``

    Notes
    -----
    Returns 1.059 * A * n ** (-1/5.) where ::

       A = min(std(x, ddof=1), IQR/1.349)
       IQR = np.subtract.reduce(np.percentile(x, [75,25]))

    If the IQR is 0, A = std(x, ddof=1).

    .. versionchanged:: 0.16.0

       Complex ``x`` with a nonzero imaginary part is deprecated and gives a
       ``FutureWarning``. It will raise a ``TypeError`` after statsmodels 0.18 is
       released.

    .. versionchanged:: 0.16.0

       The IQR of 2-d ``x`` is computed for each column, as the standard
       deviation is, and no longer from all values together. pandas input
       with missing values gives NaN, as an ndarray does, and a DataFrame
       gives an ndarray.

    References
    ----------

    Scott, D.W. (1992) Multivariate Density Estimation: Theory, Practice, and
        Visualization.
    """
    A = _select_sigma(x)
    n = len(x)
    return 1.059 * A * n ** (-0.2)


@_returns_python_scalars
def bw_silverman(x, kernel=None):
    """
    Silverman's Rule of Thumb

    Parameters
    ----------
    x : array_like
        Array for which to get the bandwidth, 1-d, or 2-d with a variable in
        each column
    kernel : CustomKernel instance, optional
        Unused

    Returns
    -------
    bw : float or ndarray
        The estimate of the bandwidth, one for each column of a 2-d ``x``

    Notes
    -----
    Returns .9 * A * n ** (-1/5.) where ::

       A = min(std(x, ddof=1), IQR/1.349)
       IQR = np.subtract.reduce(np.percentile(x, [75,25]))

    If the IQR is 0, A = std(x, ddof=1).

    .. versionchanged:: 0.16.0

       Complex ``x`` with a nonzero imaginary part is deprecated and gives a
       ``FutureWarning``. It will raise a ``TypeError`` after statsmodels 0.18 is
       released.

    .. versionchanged:: 0.16.0

       The IQR of 2-d ``x`` is computed for each column, as the standard
       deviation is, and no longer from all values together. pandas input
       with missing values gives NaN, as an ndarray does, and a DataFrame
       gives an ndarray.

    References
    ----------

    Silverman, B.W. (1986) `Density Estimation.`
    """
    A = _select_sigma(x)
    n = len(x)
    return 0.9 * A * n ** (-0.2)


@_returns_python_scalars
def bw_normal_reference(x, kernel=None):
    """
    Plug-in bandwidth with kernel specific constant based on normal reference

    This bandwidth minimizes the mean integrated square error if the true
    distribution is the normal. This choice is an appropriate bandwidth for
    single peaked distributions that are similar to the normal distribution.

    Parameters
    ----------
    x : array_like
        Array for which to get the bandwidth, 1-d, or 2-d with a variable in
        each column
    kernel : CustomKernel instance, optional
        Used to calculate the constant for the plug-in bandwidth.
        The default is a Gaussian kernel.

    Returns
    -------
    bw : float or ndarray
        The estimate of the bandwidth, one for each column of a 2-d ``x``

    Notes
    -----
    Returns C * A * n ** (-1/5.) where ::

       A = min(std(x, ddof=1), IQR/1.349)
       IQR = np.subtract.reduce(np.percentile(x, [75,25]))
       C = 2 * (sqrt(pi) * R(k) / (12 * kappa2(k) ** 2)) ** (1/5.)

    If the IQR is 0, A = std(x, ddof=1). R(k) is the integral of the squared
    kernel, `kernel.L2Norm`, and kappa2(k) is the variance of the kernel,
    `kernel.kernel_var`. C is the constant in Hansen (2009), for example
    1.06 for the Gaussian and 2.34 for the Epanechnikov kernel.

    When using a Gaussian kernel this is equivalent to the 'scott' bandwidth up
    to two decimal places. This is the accuracy to which the 'scott' constant is
    specified.

    .. versionchanged:: 0.16.0

       Complex ``x`` with a nonzero imaginary part is deprecated and gives a
       ``FutureWarning``. It will raise a ``TypeError`` after statsmodels 0.18 is
       released.

    .. versionchanged:: 0.16.0

       The IQR of 2-d ``x`` is computed for each column, as the standard
       deviation is, and no longer from all values together. pandas input
       with missing values gives NaN, as an ndarray does, and a DataFrame
       gives an ndarray.

    References
    ----------

    Silverman, B.W. (1986) `Density Estimation.`
    Hansen, B.E. (2009) `Lecture Notes on Nonparametrics.`
    """
    if kernel is None:
        kernel = kernels.Gaussian()
    C = kernel.normal_reference_constant
    A = _select_sigma(x)
    n = len(x)
    return C * A * n ** (-0.2)


# Plug-In Methods
# Least Squares Cross-Validation
# Helper Functions


bandwidth_funcs = {
    "scott": bw_scott,
    "silverman": bw_silverman,
    "normal_reference": bw_normal_reference,
}


@Substitution(", ".join(sorted(bandwidth_funcs.keys())))
@_returns_python_scalars
def select_bandwidth(x, bw, kernel, *, weights=None):
    """
    Selects bandwidth for a selection rule bw

    This is a wrapper around existing bandwidth selection rules.

    Parameters
    ----------
    x : array_like
        Array for which to get the bandwidth
    bw : str
        Name of the bandwidth selection rule, currently supported are:
        %s
    kernel : CustomKernel instance
        Passed through to the selected bandwidth rule. Used only by the
        'normal_reference' rule; ignored by 'scott' and 'silverman'.

    Returns
    -------
    bw : float or ndarray
        The estimate of the bandwidth, one for each column of a 2-d ``x``

    Other Parameters
    ----------------
    weights : array_like, optional
        Non-negative weights of the observations, if `x` is 1-d. The rule
        then uses the weighted standard deviation and interquartile range,
        and the effective number of observations
        ``sum(weights)**2 / sum(weights**2)`` in place of the number of
        observations. Equal weights give the bandwidth without weights.

        .. versionadded:: 0.16.0

    Notes
    -----
    With weights, the variance is ``sum(w * (x - m)**2) / (sum(w) -
    sum(w**2) / sum(w))``, where m is the weighted mean, the variance of
    reliability weights that ``numpy.cov`` computes with ``aweights``. The
    quartiles generalize the linear interpolation of ``numpy.percentile``
    to weights as in Akinshin (2023), with the effective number of
    observations of Kish (1965), which is also the number of observations in
    the variance of a weighted kernel density estimate. Observations with
    weight zero have no effect: the bandwidth is the bandwidth of the
    observations with positive weights.

    .. versionchanged:: 0.16.0

       Complex ``x`` with a nonzero imaginary part is deprecated and gives a
       ``FutureWarning``. It will raise a ``TypeError`` after statsmodels 0.18 is
       released.

    .. versionchanged:: 0.16.0

       The IQR of 2-d ``x`` is computed for each column, as the standard
       deviation is, and no longer from all values together. pandas input
       with missing values gives NaN, as an ndarray does, and a DataFrame
       gives an ndarray.

    References
    ----------
    Akinshin, A. (2023) "Weighted quantile estimators." arXiv:2304.07265.
    Kish, L. (1965) Survey Sampling. New York: Wiley.
    """
    bw = string_like(bw, "bw", options=tuple(bandwidth_funcs))
    if weights is None:
        bandwidth = bandwidth_funcs[bw](x, kernel)
    else:
        bandwidth = _weighted_bandwidth(x, bw, kernel, weights)
    if np.any(bandwidth == 0):
        # eventually this can fall back on another selection criterion.
        err = (
            "Selected KDE bandwidth is 0. Cannot estimate density. "
            "Either provide the bandwidth during initialization or use "
            "an alternative method."
        )
        raise RuntimeError(err)
    else:
        return bandwidth


def _weighted_bandwidth(x, bw, kernel, weights):
    """
    The rule of thumb bw with the weighted spread and effective nobs
    """
    from statsmodels.tools._validation import array_like

    x = array_like(x, "x", ndim=1)
    weights = array_like(weights, "weights", ndim=1, shape=x.shape)
    if not (np.all(np.isfinite(weights)) and np.all(weights >= 0)):
        raise ValueError("weights must be finite and non-negative")
    if not weights.sum() > 0:
        raise ValueError("weights must have a positive sum")
    if np.all(weights == weights[0]):
        # the rule without weights, so that the value is exactly the same
        return bandwidth_funcs[bw](x, kernel)
    if bw == "scott":
        constant = 1.059
    elif bw == "silverman":
        constant = 0.9
    elif bw == "normal_reference":
        if kernel is None:
            kernel = kernels.Gaussian()
        constant = kernel.normal_reference_constant
    else:
        raise ValueError(f"Bandwidth {bw} does not support weights")
    sigma = _weighted_select_sigma(x, weights)
    return constant * sigma * _effective_nobs(weights) ** (-0.2)
