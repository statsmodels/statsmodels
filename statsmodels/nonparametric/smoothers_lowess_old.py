"""
Univariate lowess function.

References
----------
Hastie, Tibshirani, Friedman. (2009) The Elements of Statistical Learning: Data Mining, Inference, and Prediction, Second Edition: Chapter 6.

Cleveland, W.S. (1979) "Robust Locally Weighted Regression and Smoothing Scatterplots". Journal of the American Statistical Association 74 (368): 829-836.
"""
from statsmodels.compat.numpy import inplace_reshape

import warnings

import numpy as np
from numpy.linalg import lstsq

from statsmodels.tools.sm_exceptions import _stacklevel_outside_statsmodels


def lowess(endog, exog, frac=2.0 / 3, it=3):
    """
    LOWESS (Locally Weighted Scatterplot Smoothing)

    .. deprecated:: 0.15.0

       This function is deprecated and will be removed after statsmodels 0.17
       is released. Use :func:`~statsmodels.nonparametric.smoothers_lowess.lowess`.

    A lowess function that outputs smoothed estimates of endog
    at the given exog values from points (exog, endog)

    Parameters
    ----------
    endog : ndarray
        The 1-D y-values of the observed points
    exog : ndarray
        The 1-D x-values of the observed points
    frac : float, optional
        Between 0 and 1. The fraction of the data used
        when estimating each y-value.
    it : int, optional
        The number of residual-based reweightings
        to perform.

    Returns
    -------
    out : ndarray
        An array with two columns. The first column
        is the sorted x values and the second column the
        associated estimated y-values.

    Notes
    -----
    This lowess function implements the algorithm given in the
    reference below using local linear estimates.

    Suppose the input data has N points. The algorithm works by
    estimating the true ``y_i`` by taking the frac*N closest points
    to ``(x_i,y_i)`` based on their x values and estimating ``y_i``
    using a weighted linear regression. The weight for ``(x_j,y_j)``
    is `_lowess_tricube` function applied to ``|x_i-x_j|``.

    If ``it > 0``, then further weighted local linear regressions
    are performed, where the weights are the same as above
    times the `_lowess_bisquare` function of the residuals. Each iteration
    takes approximately the same amount of time as the original fit,
    so these iterations are expensive. They are most useful when
    the noise has extremely heavy tails, such as Cauchy noise.
    Noise with less heavy-tails, such as t-distributions with ``df > 2``,
    are less problematic. The weights downgrade the influence of
    points with large residuals. In the extreme case, points whose
    residuals are larger than 6 times the median absolute residual
    are given weight 0. The iterations stop early if 6 times the median
    absolute residual is less than 1e-7 times the mean absolute residual.

    Each local regression uses the ``int(frac * N)`` closest points, but
    at least two and at most N. If none of them has positive weight, the
    fit is the observed y-value. If the weighted standard deviation of their
    x-values is at most 0.001 times the range of `exog`, for example if
    only one has positive weight, the fit is the weighted mean of their
    y-values.

    .. versionchanged:: 0.16.0

       A frac smaller than 2 / N uses two points, where it raised before,
       and the iterations stop early and the fit falls back as in
       `statsmodels.nonparametric.lowess`.

    Some experimentation is likely required to find a good
    choice of frac and it for a particular dataset.

    References
    ----------
    Cleveland, W.S. (1979) "Robust Locally Weighted Regression
    and Smoothing Scatterplots". Journal of the American Statistical
    Association 74 (368): 829-836.

    Examples
    --------
    The below allows a comparison between how different the fits from
    `lowess` for different values of frac can be.

    >>> import numpy as np
    >>> import statsmodels.api as sm
    >>> lowess = sm.nonparametric.lowess
    >>> rng = np.random.default_rng(12345)
    >>> x = rng.uniform(low=-2*np.pi, high=2*np.pi, size=500)
    >>> y = np.sin(x) + rng.normal(size=len(x))
    >>> z = lowess(y, x)
    >>> w = lowess(y, x, frac=1./3)

    This gives a similar comparison for when it is 0 vs not.

    >>> from scipy import stats
    >>> x = rng.uniform(low=-2*np.pi, high=2*np.pi, size=500)
    >>> y = np.sin(x) + stats.cauchy.rvs(size=len(x), random_state=rng)
    >>> z = lowess(y, x, frac= 1./3, it=0)
    >>> w = lowess(y, x, frac=1./3)
    """
    warnings.warn(
        "statsmodels.nonparametric.smoothers_lowess_old.lowess is "
        "deprecated and is not exported from any public statsmodels API; "
        "it has had no test coverage and has been superseded by the "
        "actively maintained "
        "statsmodels.nonparametric.smoothers_lowess.lowess (used in this "
        "very function's own docstring examples). It will be "
        "removed after statsmodels 0.17 is released. If you rely on this "
        "function, please open an issue at "
        "https://github.com/statsmodels/statsmodels/issues.",
        FutureWarning,
        stacklevel=_stacklevel_outside_statsmodels(),
    )
    x = exog

    if exog.ndim != 1:
        raise ValueError("exog must be a vector")
    if endog.ndim != 1:
        raise ValueError("endog must be a vector")
    if endog.shape[0] != x.shape[0]:
        raise ValueError("exog and endog must have same length")

    n = exog.shape[0]
    fitted = np.zeros(n)

    # At least two and at most n neighbours, as in lowess
    k = min(max(int(frac * n + 1e-10), 2), n)

    index_array = np.argsort(exog)
    x_copy = np.array(exog[index_array])  # , dtype ='float32')
    y_copy = endog[index_array]

    fitted, weights = _lowess_initial_fit(x_copy, y_copy, k, n)

    for _ in range(it):
        if not _lowess_robustify_fit(x_copy, y_copy, fitted, weights, k, n):
            break

    out = np.array([x_copy, fitted]).T
    out = inplace_reshape(out, (n, 2))

    return out


def _lowess_initial_fit(x_copy, y_copy, k, n):
    """
    The initial weighted local linear regression for lowess

    Parameters
    ----------
    x_copy : 1-d ndarray
        The x-values/exogenous part of the data being smoothed
    y_copy : 1-d ndarray
        The y-values/ endogenous part of the data being smoothed
    k : int
        The number of data points which affect the linear fit for
        each estimated point
    n : int
        The total number of points

    Returns
    -------
    fitted : 1-d ndarray
        The fitted y-values
    weights : 2-d ndarray
        An n by k array. The contribution to the weights in the
        local linear fit coming from the distances between the
        x-values
    """
    weights = np.zeros((n, k), dtype=x_copy.dtype)
    nn_indices = [0, k]

    X = np.ones((k, 2))
    fitted = np.zeros(n)

    for i in range(n):
        # note: all _lowess functions are inplace, no return

        left_width = x_copy[i] - x_copy[nn_indices[0]]
        right_width = x_copy[nn_indices[1] - 1] - x_copy[i]
        width = max(left_width, right_width)
        _lowess_wt_standardize(
            weights[i, :], x_copy[nn_indices[0] : nn_indices[1]], x_copy[i], width
        )
        _lowess_tricube(weights[i, :])
        weights[i, :] = np.sqrt(weights[i, :])

        fit = _lowess_fit_without_line(
            weights[i, :],
            x_copy[nn_indices[0] : nn_indices[1]],
            y_copy[nn_indices[0] : nn_indices[1]],
            y_copy[i],
            x_copy[-1] - x_copy[0],
        )
        if fit is not None:
            fitted[i] = fit
        else:
            X[:, 1] = x_copy[nn_indices[0] : nn_indices[1]]
            y_i = weights[i, :] * y_copy[nn_indices[0] : nn_indices[1]]

            beta = lstsq(weights[i, :].reshape(k, 1) * X, y_i, rcond=-1)[0]
            fitted[i] = beta[0] + beta[1] * x_copy[i]

        _lowess_update_nn(x_copy, nn_indices, i + 1)
    return fitted, weights


def _lowess_fit_without_line(sqrt_weights, x, y, y_obs, x_range):
    """
    The fit where the local line is not used, as in lowess

    Parameters
    ----------
    sqrt_weights : ndarray
        The square roots of the weights of the k closest points.
    x : ndarray
        The x-values of the k closest points.
    y : ndarray
        The y-values of the k closest points.
    y_obs : float
        The observed y-value of the point being fit.
    x_range : float
        The range of all x-values.

    Returns
    -------
    float or None
        y_obs if no weight is larger than 1e-12, and the weighted mean of y
        if the weighted standard deviation of x is at most
        ``0.001 * x_range``. None if the line is used.
    """
    weights = sqrt_weights**2
    if not np.any(weights > 1e-12):
        return y_obs
    weights = weights / np.sum(weights)
    mean_x = np.sum(weights * x)
    if np.sqrt(np.sum(weights * (x - mean_x) ** 2)) <= 0.001 * x_range:
        return np.sum(weights * y)
    return None


def _lowess_wt_standardize(weights, new_entries, x_copy_i, width):
    """
    The initial phase of creating the weights

    Subtract the current x_i and divide by the width.

    Parameters
    ----------
    weights : ndarray
        The memory where (new_entries - x_copy_i)/width will be placed
    new_entries : ndarray
        The x-values of the k closest points to x[i]
    x_copy_i : float
        x[i], the i'th point in the (sorted) x values
    width : float
        The maximum distance between x[i] and any point in new_entries

    Returns
    -------
    None
        The modifications are made to `weights` in place.
    """
    weights[:] = new_entries
    weights -= x_copy_i
    weights /= width


def _lowess_robustify_fit(x_copy, y_copy, fitted, weights, k, n):
    """
    Additional weighted local linear regressions, performed if it > 0

    They take into account the sizes of the residuals, to eliminate the
    effect of extreme outliers.

    Parameters
    ----------
    x_copy : 1-d ndarray
        The x-values/exogenous part of the data being smoothed
    y_copy : 1-d ndarray
        The y-values/ endogenous part of the data being smoothed
    fitted : 1-d ndarray
        The fitted y-values from the previous iteration
    weights : 2-d ndarray
        An n by k array. The contribution to the weights in the
        local linear fit coming from the distances between the
        x-values
    k : int
        The number of data points which affect the linear fit for
        each estimated point
    n : int
        The total number of points

    Returns
    -------
    bool
        False if 6 times the median absolute residual is less than 1e-7
        times the mean absolute residual, or both are zero. The fit is then
        exact up to rounding for at least half of the points, `fitted` is
        not changed, and the iterations stop. Otherwise True, and the
        modifications are made to `fitted` in place.
    """
    nn_indices = [0, k]
    X = np.ones((k, 2))

    residual_weights = np.copy(y_copy)
    residual_weights = inplace_reshape(residual_weights, (n,))
    residual_weights -= fitted
    residual_weights = np.absolute(residual_weights)  # , out=residual_weights)
    s = np.median(residual_weights)
    if 6 * s <= 1e-7 * np.mean(residual_weights):
        # A median of rounding errors would give most points weight 0
        return False
    residual_weights /= 6 * s
    too_big = residual_weights >= 1
    _lowess_bisquare(residual_weights)
    residual_weights[too_big] = 0

    for i in range(n):
        total_weights = weights[i, :] * np.sqrt(
            residual_weights[nn_indices[0] : nn_indices[1]]
        )

        fit = _lowess_fit_without_line(
            total_weights,
            x_copy[nn_indices[0] : nn_indices[1]],
            y_copy[nn_indices[0] : nn_indices[1]],
            y_copy[i],
            x_copy[-1] - x_copy[0],
        )
        if fit is not None:
            fitted[i] = fit
        else:
            X[:, 1] = x_copy[nn_indices[0] : nn_indices[1]]
            y_i = total_weights * y_copy[nn_indices[0] : nn_indices[1]]
            total_weights = inplace_reshape(total_weights, (k, 1))

            beta = lstsq(total_weights * X, y_i, rcond=-1)[0]

            fitted[i] = beta[0] + beta[1] * x_copy[i]

        _lowess_update_nn(x_copy, nn_indices, i + 1)
    return True


def _lowess_update_nn(x, cur_nn, i):
    """
    Update the endpoints of the nearest neighbors to the ith point

    Parameters
    ----------
    x : ndarray
        The sorted points of x-values
    cur_nn : list of int
        Two-element list giving the current indices between which are the
        k closest points to x[i]. (The actual value of
        k is irrelevant for the algorithm.)
    i : int
        The index of the current value in x for which
        the k closest points are desired.

    Returns
    -------
    None
        The modifications are made to `cur_nn` in place.
    """
    while True:
        if cur_nn[1] < x.size:
            left_dist = x[i] - x[cur_nn[0]]
            new_right_dist = x[cur_nn[1]] - x[i]
            if new_right_dist < left_dist:
                cur_nn[0] = cur_nn[0] + 1
                cur_nn[1] = cur_nn[1] + 1
            else:
                break
        else:
            break


def _lowess_tricube(t):
    """
    The _tricube function applied to a numpy array

    The tricube function is (1-abs(t)**3)**3.

    Parameters
    ----------
    t : ndarray
        Array the tricube function is applied to elementwise and
        in-place.

    Returns
    -------
    None
        The modifications are made to `t` in place.
    """
    # t = (1-np.abs(t)**3)**3
    t[:] = np.absolute(t)  # , out=t) # numpy version?
    _lowess_mycube(t)
    t[:] = np.negative(t)  # , out = t)
    t += 1
    _lowess_mycube(t)


def _lowess_mycube(t):
    """
    Fast matrix cube

    Parameters
    ----------
    t : ndarray
        Array that is cubed, elementwise and in-place

    Returns
    -------
    None
        The modifications are made to `t` in place.
    """
    # t **= 3
    t2 = t * t
    t *= t2


def _lowess_bisquare(t):
    """
    The bisquare function applied to a numpy array

    The bisquare function is (1-t**2)**2.

    Parameters
    ----------
    t : ndarray
        array bisquare function is applied to, element-wise and in-place.

    Returns
    -------
    None
        The modifications are made to `t` in place.
    """
    # t = (1-t**2)**2
    t *= t
    t[:] = np.negative(t)  # , out=t)
    t += 1
    t *= t
