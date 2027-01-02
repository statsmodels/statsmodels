"""
Lowess - wrapper for cythonized extension

Author : Chris Jordan-Squire
Author : Carl Vogel
Author : Josef Perktold

"""

from decimal import Decimal
import warnings

import numpy as np

from statsmodels.tools._validation import (
    array_like,
    bool_like,
    float_like,
    int_like,
    is_bool_like,
    is_float_like,
    string_like,
)
from statsmodels.tools._validation.labels import _match_to_first
from statsmodels.tools.sm_exceptions import _stacklevel_outside_statsmodels

from ._smoothers_lowess import lowess as _lowess


def _number(value, name, validator):
    # A bool ran as 0 or 1 before frac, it and delta were validated
    if is_bool_like(value, strict=True):
        warnings.warn(
            f"{name} must be a number, got {value!r}, which is converted to "
            f"{int(value)} for now. A bool {name} will raise a TypeError "
            "after statsmodels 0.18 is released.",
            FutureWarning,
            stacklevel=_stacklevel_outside_statsmodels(),
        )
        value = int(value)
    elif (
        validator is float_like and isinstance(value, Decimal) and value.is_finite()
    ):
        warnings.warn(
            f"A decimal.Decimal {name} is deprecated and will raise a TypeError "
            f"in statsmodels 0.18. It is converted to a float for now. Pass "
            f"{name}={float(value)} instead.",
            FutureWarning,
            stacklevel=_stacklevel_outside_statsmodels(),
        )
        value = float(value)
    return validator(value, name)


def lowess(
    endog,
    exog,
    frac=2.0 / 3.0,
    it=3,
    delta=0.0,
    xvals=None,
    is_sorted=False,
    missing="drop",
    return_sorted=True,
):
    """
    LOWESS (Locally Weighted Scatterplot Smoothing)

    A lowess function that outputs smoothed estimates of endog
    at the given exog values from points (exog, endog)

    Parameters
    ----------
    endog : array_like
        The 1-D y-values of the observed points.
    exog : array_like
        The 1-D x-values of the observed points. With a single observation,
        the fit is its `endog` at every point.

        .. versionchanged:: 0.16.0

           A ValueError is raised if no observation is left to fit, also
           after dropping missing values. An empty fit was returned with
           warnings before. With a single observation, the fit at `xvals`
           was nan, and warnings were raised.
    frac : float, optional
        Between 0 and 1. The fraction of the data used
        when estimating each y-value. Each local regression uses the
        ``int(frac * N)`` points closest to it, but at least two.
    it : int, optional
        The number of residual-based reweightings
        to perform, at least 0.

        .. versionchanged:: 0.16.0

           A negative `it` raises a ValueError. The fit was uninitialised
           memory before, or the fit with ``it=0`` if `xvals` was given.
    delta : float, optional
        Distance within which to use linear-interpolation
        instead of weighted regression.
    xvals : array_like, optional
        Values of the exogenous variable at which to evaluate the regression.
        If supplied, cannot use delta.

        .. versionchanged:: 0.16.0

           With ``missing="raise"``, an error is raised only if xvals
           contains nan or inf. It was raised for any xvals before.

        .. deprecated:: 0.16.0

           A finite scalar is used as an array with one element and emits a
           ``FutureWarning``. It will raise a ``ValueError`` in statsmodels
           0.18.
    is_sorted : bool, optional
        If False (default), then the data will be sorted by exog before
        calculating lowess. If True, then it is assumed that the data is
        already sorted by exog. If xvals is specified, then it too must be
        sorted if is_sorted is True.
    missing : {"none", "drop", "raise"}, optional
        If "none", no nan checking is done. If "drop" (default), any
        observations with nan or inf in endog or exog are dropped. If "raise",
        an error is raised. With "drop", the fit at a nan or inf in `xvals`
        is nan.

        .. versionchanged:: 0.16.0

           With ``is_sorted=True``, the fits at a nan or inf in `xvals` were
           left out, and the result was shorter than `xvals`.
    return_sorted : bool, optional
        If True (default), then the returned array is sorted by exog and has
        missing (nan or infinite) observations removed.
        If False, then the returned array is in the same length and the same
        sequence of observations as the input array, with nan for the
        observations that were dropped.

    Returns
    -------
    out : ndarray
        The returned array is two-dimensional if return_sorted is True, and
        one dimensional if return_sorted is False.
        If return_sorted is True, then a numpy array with two columns. The
        first column contains the sorted x (exog) values and the second column
        the associated estimated y (endog) values.
        If return_sorted is False, then only the fitted values are returned,
        and the observations will be in the same order as the input arrays.
        If xvals is provided, then return_sorted is ignored and the returned
        array is always one dimensional, containing the y values fitted at
        the x values provided by xvals.

    Notes
    -----
    This lowess function implements the algorithm given in the
    reference below using local linear estimates.

    Suppose the input data has N points. The algorithm works by
    estimating the `smooth` y_i by taking the frac*N closest points
    to (x_i,y_i) based on their x values and estimating y_i
    using a weighted linear regression. The weight for (x_j,y_j)
    is the tricube function ``(1 - d**3)**3`` of ``d = abs(x_i - x_j) / h``,
    where h is the largest distance between x_i and these points.

    If it > 0, then `it` further weighted local linear regressions
    are performed, where the weights are the same as above times the
    bisquare function ``(1 - u**2)**2`` of the residuals r of the previous
    fit, ``u = min(abs(r) / (6 * median(abs(r))), 1)``. Each iteration
    takes approximately the same amount of time as the original fit,
    so these iterations are expensive. They are most useful when
    the noise has extremely heavy tails, such as Cauchy noise.
    Noise with less heavy-tails, such as t-distributions with df>2,
    are less problematic. The weights downgrade the influence of
    points with large residuals. In the extreme case, points whose
    residuals are larger than 6 times the median absolute residual
    are given weight 0. The iterations stop early if 6 times the median
    absolute residual is less than 1e-7 times the mean absolute residual,
    that is, if the fit is exact up to rounding for at least half of the
    points.

    .. versionchanged:: 0.16.0

       The iterations stop early when the median absolute residual is
       effectively zero. Before, all points with a residual larger than
       rounding error got weight 0 then, and further iterations moved the
       fit away from the data.

    `delta` can be used to save computations. For each `x_i`, regressions
    are skipped for points closer than `delta`. The next regression is
    fit for the farthest point within delta of `x_i` and all points in
    between are estimated by linearly interpolating between the two
    regression fits.

    Judicious choice of delta can cut computation time considerably
    for large data (N > 5000). A good choice is ``delta = 0.01 * range(exog)``.

    If all of the closest points have the same x value as the point being
    fit, for example with a discrete exog, the fit is the mean of endog over
    all observations at that x value, weighted by the robustness weights.

    .. versionchanged:: 0.16.0

       The fit was endog of one of these observations, which depended on
       their order, or nan at a point of `xvals`.

    If `xvals` is provided, the regression is then computed at those points
    and the fit values are returned, with the robustness weights of the `it`
    iterations at the points of `exog`. Otherwise, the regression is run
    at points of `exog`. If none of the observations near a point has
    positive weight, the fit is nan at a point of `xvals` and the observed
    `endog` at a point of `exog`. If the weighted standard deviation of
    their x values is at most 0.001 times the range of `exog`, for example
    if only one has positive weight, the slope of the local linear
    regression is not defined or not well determined, and the fit is the
    weighted mean of their `endog`.

    .. versionchanged:: 0.16.0

       With a single observation of positive weight, the fit was nan at a
       point of `xvals` and the observed `endog` at a point of `exog`. With
       several at the same x value, the fit at a point of `xvals` could be
       far from their `endog`. With x values that are close but not the
       same, the fit was the local linear regression.

    Some experimentation is likely required to find a good
    choice of `frac` and `it` for a particular dataset.

    .. deprecated:: 0.16.0

       A bool `frac`, `it` or `delta` emits a ``FutureWarning`` and is used
       as 0 or 1 as before. It will raise a ``TypeError`` after statsmodels
       0.18 is released. A :class:`decimal.Decimal` `frac` or `delta` is
       converted to a float with a ``FutureWarning``, and will raise a
       ``TypeError`` in statsmodels 0.18.

    .. deprecated:: 0.16.0

       A Series `exog` is paired with `endog` by position, with a
       ``LabelMatchingWarning`` where matching it by label would change the
       result. After statsmodels 0.18 is released, its index is matched to
       the index of `endog`, as it is now with the option
       ``future.match_labels`` (see :ref:`labelled_inputs`).

    References
    ----------
    Cleveland, W.S. (1979) "Robust Locally Weighted Regression
    and Smoothing Scatterplots". Journal of the American Statistical
    Association 74 (368): 829-836.

    Examples
    --------
    The below allows a comparison between how different the fits from
    lowess for different values of frac can be.

    >>> import numpy as np
    >>> import statsmodels.api as sm
    >>> lowess = sm.nonparametric.lowess
    >>> rng = np.random.default_rng(12345)
    >>> x = rng.uniform(low=-2*np.pi, high=2*np.pi, size=500)
    >>> y = np.sin(x) + rng.normal(size=len(x))
    >>> z = lowess(y, x)
    >>> w = lowess(y, x, frac=1./3)

    This gives a similar comparison for when it is 0 vs not.

    >>> import numpy as np
    >>> from scipy import stats
    >>> import statsmodels.api as sm
    >>> lowess = sm.nonparametric.lowess
    >>> x = rng.uniform(low=-2*np.pi, high=2*np.pi, size=500)
    >>> y = np.sin(x) + stats.cauchy.rvs(size=len(x), random_state=rng)
    >>> z = lowess(y, x, frac= 1./3, it=0)
    >>> w = lowess(y, x, frac=1./3)

    """

    # The rows of exog are the observations of endog
    (exog,) = _match_to_first(
        endog, exog, names=["endog", "exog"], func="lowess"
    ).arrays
    endog = array_like(endog, "endog", mindim=0, shape=(None,))
    exog = array_like(exog, "exog", mindim=0, shape=(None,))
    # 0.15.0 fitted at a scalar xvals. A nan or inf is not fitted and raises
    if is_float_like(xvals, strict=True) and np.isfinite(xvals):
        warnings.warn(
            "A scalar xvals is deprecated and will raise a ValueError in "
            "statsmodels 0.18. It is used as an array with one element, and "
            f"the result has one element. Pass xvals=[{xvals}] instead.",
            FutureWarning,
            stacklevel=_stacklevel_outside_statsmodels(),
        )
        xvals = [xvals]
    # xvals is converted to float before it is passed to _lowess
    xvals = array_like(xvals, "xvals", mindim=0, shape=(None,), optional=True)
    frac = _number(frac, "frac", float_like)
    it = _number(it, "it", int_like)
    delta = _number(delta, "delta", float_like)
    is_sorted = bool_like(is_sorted, "is_sorted")
    missing = string_like(
        missing, "missing", options=("none", "drop", "raise"), lower=False
    )
    return_sorted = bool_like(return_sorted, "return_sorted")

    # Whether xvals argument was provided

    given_xvals = xvals is not None

    # Inputs should be vectors (1-D arrays) of the
    # same length.

    if endog.shape[0] != exog.shape[0]:
        raise ValueError("exog and endog must have same length")
    if it < 0:
        raise ValueError(f"it must be non-negative, got {it}")
    if missing in ["drop", "raise"]:
        mask_valid = np.isfinite(exog) & np.isfinite(endog)
        all_valid = np.all(mask_valid)
        if all_valid:
            y = endog
            x = exog
        elif missing == "drop":
            x = exog[mask_valid]
            y = endog[mask_valid]
        else:
            raise ValueError("nan or inf found in data")
    else:
        y = endog
        x = exog
        all_valid = True  # we assume it's true if missing='none'
    if not is_sorted:
        # Sort both inputs according to the ascending order of x values

        sort_index = np.argsort(x)
        x = np.array(x[sort_index])
        y = np.array(y[sort_index])
    if x.shape[0] == 0:
        if endog.shape[0] == 0:
            raise ValueError("endog and exog are empty")
        raise ValueError("no observations are left after dropping nan and inf")
    if not given_xvals:
        # If given no explicit x values, we use the x-values in the exog array

        xvals = exog
        xvalues = x

        xvals_all_valid = all_valid
        if missing == "drop":
            xvals_mask_valid = mask_valid
    else:
        if delta != 0.0:
            raise ValueError("Cannot have non-zero 'delta' and 'xvals' values")
            # TODO: allow this again
        xvalues = xvals
        xvals_all_valid = True
        # With explicit xvals, we ignore 'return_sorted' and always
        # use the order provided

        return_sorted = False

        if missing in ["drop", "raise"]:
            xvals_mask_valid = np.isfinite(xvals)
            xvals_all_valid = np.all(xvals_mask_valid)
            if xvals_all_valid:
                xvalues = xvals
            elif missing == "drop":
                xvalues = xvals[xvals_mask_valid]
            else:
                raise ValueError("nan or inf found in xvals")
        if not is_sorted:
            sort_index = np.argsort(xvalues)
            xvalues = np.array(xvalues[sort_index])
    y = np.ascontiguousarray(y)
    x = np.ascontiguousarray(x)
    if x.shape[0] == 1 or xvalues.shape[0] == 0:
        # A single observation is the fit at every point; _lowess would
        # divide by a radius of 0. Without points to fit (xvals empty, or
        # only nan and inf with "drop"), the fit is empty; _lowess would read
        # and write past the end of its arrays.
        res = np.column_stack([xvalues, np.full(xvalues.shape[0], y[0])])
    elif not given_xvals:
        # Run LOWESS on the data points

        res, _ = _lowess(
            y, x, x, np.ones_like(x), frac=frac, it=it, delta=delta, given_xvals=False
        )
    else:
        # First run LOWESS on the data points to get the weights of the data points
        # using it-1 iterations, last iter done next

        if it > 0:
            _, weights = _lowess(
                y,
                x,
                x,
                np.ones_like(x),
                frac=frac,
                it=it - 1,
                delta=delta,
                given_xvals=False,
            )
        else:
            weights = np.ones_like(x)
        xvalues = np.ascontiguousarray(xvalues, dtype=float)
        # Then run once more using those supplied weights at the points provided by xvals
        # No extra iterations are performed here since weights are fixed

        res, _ = _lowess(
            y, x, xvalues, weights, frac=frac, it=0, delta=delta, given_xvals=True
        )
    _, yfitted = res.T

    if return_sorted:
        return res
    else:

        # rebuild yfitted with original indices
        # a bit messy: y might have been selected twice

        if not is_sorted:
            yfitted_ = np.empty_like(xvalues)
            yfitted_.fill(np.nan)
            yfitted_[sort_index] = yfitted
            yfitted = yfitted_
        # else (not needed) yfitted = yfitted
        if not xvals_all_valid:
            yfitted_ = np.empty_like(xvals)
            yfitted_.fill(np.nan)
            yfitted_[xvals_mask_valid] = yfitted
            yfitted = yfitted_
        # we do not need to return exog anymore

        return yfitted
