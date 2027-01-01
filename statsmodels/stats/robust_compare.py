"""
Anova k-sample comparison without and with trimming

Created on Sun Jun 09 23:51:34 2013

Author: Josef Perktold
"""

from decimal import Decimal
import warnings

import numpy as np

from statsmodels.tools._decorators import _python_scalar, _returns_python_scalars
from statsmodels.tools._validation import (
    array_like,
    float_like,
    is_float_like,
    string_like,
)
from statsmodels.tools.sm_exceptions import _stacklevel_outside_statsmodels

# the trimboth and trim_mean are taken from scipy.stats.stats
# and enhanced by axis


def _trim_fraction(value, name):
    """
    Validate a trimming fraction

    A Decimal that is finite and non-negative is deprecated and returned
    unchanged, so that the number of trimmed observations does not change.
    """
    if isinstance(value, Decimal) and value.is_finite() and value >= 0:
        warnings.warn(
            f"A Decimal {name} is deprecated and will raise a TypeError in "
            "statsmodels 0.18. It is used as before. Pass a float.",
            FutureWarning,
            stacklevel=_stacklevel_outside_statsmodels(),
        )
        return value
    return float_like(value, name)


def trimboth(a, proportiontocut, axis=0):
    """
    Slice off a proportion of items from both ends of an array

    Slices off the passed proportion of items from both ends of the passed
    array (i.e., with `proportiontocut` = 0.1, slices leftmost 10% **and**
    rightmost 10% of scores).  You must pre-sort the array if you want
    'proper' trimming.  Slices off less if proportion results in a
    non-integer slice index (i.e., conservatively slices off
    `proportiontocut`).

    Parameters
    ----------
    a : array_like
        Data to trim.
    proportiontocut : float or int
        Proportion of data to trim at each end, non-negative.

        .. versionchanged:: 0.16.0

           A negative ``proportiontocut`` raises a ValueError. It
           returned the largest observations. nan raises a ValueError, a
           value that is not a real number a TypeError, and a size-1 array
           gives a FutureWarning.

        .. deprecated:: 0.16.0

           A ``Decimal`` gives a ``FutureWarning`` and will raise a
           ``TypeError`` in statsmodels 0.18.
    axis : int or None, optional
        Axis along which the observations are trimmed. The default is to trim
        along axis=0. If axis is None then the array will be flattened before
        trimming.

    Returns
    -------
    out : ndarray
        Trimmed version of array `a`.

    Examples
    --------
    >>> import numpy as np
    >>> from statsmodels.stats.robust_compare import trimboth
    >>> a = np.arange(20)
    >>> b = trimboth(a, 0.1)
    >>> b.shape
    (16,)
    """
    a = array_like(a, "a", dtype=None)
    if axis is None:
        a = a.ravel()
        axis = 0
    proportiontocut = _trim_fraction(proportiontocut, "proportiontocut")
    if not proportiontocut >= 0:
        raise ValueError("proportiontocut must be non-negative.")
    nobs = a.shape[axis]
    lowercut = int(proportiontocut * nobs)
    uppercut = nobs - lowercut
    if lowercut >= uppercut:
        raise ValueError("Proportion too big.")

    sl = [slice(None)] * a.ndim
    sl[axis] = slice(lowercut, uppercut)
    return a[tuple(sl)]


@_returns_python_scalars
def trim_mean(a, proportiontocut, axis=0):
    """
    Return mean of array after trimming observations from both tails

    If `proportiontocut` = 0.1, slices off 'leftmost' and 'rightmost' 10% of
    scores. Slices off LESS if proportion results in a non-integer slice
    index (i.e., conservatively slices off `proportiontocut` ).

    Parameters
    ----------
    a : array_like
        Input array.
    proportiontocut : float
        Fraction to cut off at each tail of the sorted observations,
        non-negative.

        .. versionchanged:: 0.16.0

           A negative ``proportiontocut`` raises a ValueError. It
           returned the mean of the largest observations. nan raises a
           ValueError, a value that is not a real number a TypeError, and a
           size-1 array gives a FutureWarning.

        .. deprecated:: 0.16.0

           A ``Decimal`` gives a ``FutureWarning`` and will raise a
           ``TypeError`` in statsmodels 0.18.

       Complex ``a`` with a nonzero imaginary part is deprecated and gives a
       ``FutureWarning``. It will raise a ``TypeError`` after statsmodels 0.18 is
       released.
    axis : int or None, optional
        Axis along which the trimmed means are computed. The default is axis=0.
        If axis is None then the trimmed mean will be computed for the
        flattened array.

    Returns
    -------
    trim_mean : ndarray
        Mean of trimmed array.
    """
    a = array_like(a, "a", dtype=np.floating, allow_complex=False)
    newa = trimboth(np.sort(a, axis), proportiontocut, axis=axis)
    return np.mean(newa, axis=axis)


class TrimmedMean:
    """
    Class for trimmed and winsorized one sample statistics

    axis is None, i.e., ravelling, is not supported.

    Parameters
    ----------
    data : array_like
        The data, observations to analyze.
    fraction : float in [0, 0.5)
        The fraction of observations to trim at each tail.
        The number of observations trimmed at each tail is
        ``int(fraction * nobs)``.

        .. versionchanged:: 0.16.0

           A negative ``fraction`` raises a ValueError instead of an
           IndexError. nan raises a ValueError, a value that is not a real
           number a TypeError, and a size-1 array gives a FutureWarning.

        .. deprecated:: 0.16.0

           A ``Decimal`` gives a ``FutureWarning`` and will raise a
           ``TypeError`` in statsmodels 0.18.

       Complex ``data`` with a nonzero imaginary part is deprecated and gives a
       ``FutureWarning``. It will raise a ``TypeError`` after statsmodels 0.18 is
       released.
    is_sorted : bool, optional
        Indicator if data is already sorted. By default the data is sorted
        along ``axis``.
    axis : int, optional
        The axis of reduce operations. By default axis=0, that is observations
        are along the zero dimension, i.e., rows if 2-dim.
    """

    def __init__(self, data, fraction, is_sorted=False, axis=0):
        self.data = array_like(data, "data", dtype=np.floating, allow_complex=False)
        # TODO: add pandas handling, maybe not if this stays internal

        self.axis = axis
        fraction = _trim_fraction(fraction, "fraction")
        self.fraction = float(fraction)
        if not fraction >= 0:
            raise ValueError("fraction must be non-negative.")
        self.nobs = nobs = self.data.shape[axis]
        self.lowercut = lowercut = int(fraction * nobs)
        self.uppercut = uppercut = nobs - lowercut
        if lowercut >= uppercut:
            raise ValueError("Proportion too big.")
        self.nobs_reduced = nobs - 2 * lowercut

        self.sl = [slice(None)] * self.data.ndim
        self.sl[axis] = slice(self.lowercut, self.uppercut)
        # numpy requires now tuple for indexing, not list
        self.sl = tuple(self.sl)
        if not is_sorted:
            self.data_sorted = np.sort(self.data, axis=axis)
        else:
            self.data_sorted = self.data

        # this only works for axis=0
        self.lowerbound = _python_scalar(
            np.take(self.data_sorted, lowercut, axis=axis)
        )
        self.upperbound = _python_scalar(
            np.take(self.data_sorted, uppercut - 1, axis=axis)
        )
        # self.lowerbound = self.data_sorted[lowercut]
        # self.upperbound = self.data_sorted[uppercut - 1]

    @property
    def data_trimmed(self):
        """numpy array of trimmed and sorted data"""
        # returns a view
        return self.data_sorted[self.sl]

    @property  # cache
    def data_winsorized(self):
        """winsorized data"""
        lb = np.expand_dims(self.lowerbound, self.axis)
        ub = np.expand_dims(self.upperbound, self.axis)
        return np.clip(self.data_sorted, lb, ub)

    @property
    @_returns_python_scalars
    def mean_trimmed(self):
        """mean of trimmed data"""
        return np.mean(self.data_sorted[tuple(self.sl)], self.axis)

    @property
    @_returns_python_scalars
    def mean_winsorized(self):
        """mean of winsorized data"""
        return np.mean(self.data_winsorized, self.axis)

    @property
    @_returns_python_scalars
    def var_winsorized(self):
        """variance of winsorized data"""
        # hardcoded ddof = 1
        return np.var(self.data_winsorized, ddof=1, axis=self.axis)

    @property
    @_returns_python_scalars
    def std_mean_trimmed(self):
        """standard error of trimmed mean"""
        se = np.sqrt(self.var_winsorized / self.nobs_reduced)
        # trimming creates correlation across trimmed observations
        # trimming is based on order statistics of the data
        # wilcox 2012, p.61
        se *= np.sqrt(self.nobs / self.nobs_reduced)
        return se

    @property
    @_returns_python_scalars
    def std_mean_winsorized(self):
        """standard error of winsorized mean"""
        # the following matches Wilcox, WRS2
        std_ = np.sqrt(self.var_winsorized / self.nobs)
        std_ *= (self.nobs - 1) / (self.nobs_reduced - 1)
        # old version
        # tm = self
        # formula from an old SAS manual page, simplified
        # std_ = np.sqrt(tm.var_winsorized / (tm.nobs_reduced - 1) *
        #               (tm.nobs - 1.) / tm.nobs)
        return std_

    @_returns_python_scalars
    def ttest_mean(self, value=0, transform="trimmed", alternative="two-sided"):
        """
        One sample t-test for trimmed or Winsorized mean

        Parameters
        ----------
        value : float, optional
            Value of the mean under the Null hypothesis.
        transform : {'trimmed', 'winsorized'}, optional
            Specified whether the mean test is based on trimmed or winsorized
            data.
        alternative : {'two-sided', 'larger', 'smaller'}, optional
            Defines the alternative hypothesis. The following options are
            available (default is 'two-sided'):

            * 'two-sided' : H1: mean not equal to value
            * 'larger' : H1: mean larger than value
            * 'smaller' : H1: mean smaller than value

        Returns
        -------
        tuple
            The tuple contains statistic, pvalue and degrees of freedom of
            the one sample t-test.

        Notes
        -----
        p-value is based on the approximate t-distribution of the test
        statistic. The approximation is valid if the underlying distribution
        is symmetric.
        """
        import statsmodels.stats.weightstats as smws

        df = self.nobs_reduced - 1
        transform = string_like(
            transform, "transform", options=("trimmed", "winsorized"), lower=False
        )
        if transform == "trimmed":
            mean_ = self.mean_trimmed
            std_ = self.std_mean_trimmed
        else:  # transform == "winsorized"
            mean_ = self.mean_winsorized
            std_ = self.std_mean_winsorized

        res = smws._tstat_generic(
            mean_, 0, std_, df, alternative=alternative, diff=value
        )
        return (*res, df)

    def reset_fraction(self, frac):
        """
        Create a TrimmedMean instance with a new trimming fraction

        This reuses the sorted array from the current instance.

        Parameters
        ----------
        frac : float in (0, 0.5)
            The fraction of observations to trim at each tail.

        Returns
        -------
        TrimmedMean
            Instance of TrimmedMean with the new trimming fraction.
        """
        tm = TrimmedMean(self.data_sorted, frac, is_sorted=True, axis=self.axis)
        tm.data = self.data
        # TODO: this will not work if there is processing of meta-information
        #       in __init__,
        #       for example storing a pandas DataFrame or Series index
        return tm


def scale_transform(data, center="median", transform="abs", trim_frac=0.2, axis=0):
    """
    Transform data for variance comparison for Levene type tests

    Parameters
    ----------
    data : array_like
        Observations for the data.
    center : {'median', 'mean', 'trimmed'} or float, optional
        Statistic used for centering observations. If a float, then this
        value is used to center. Default is median.

        .. deprecated:: 0.16.0

           ``False``, which is used as 0, gives a ``FutureWarning`` and will
           raise a ``ValueError`` in statsmodels 0.18.
    transform : {'abs', 'square', 'identity'} or callable, optional
        The transform for the centered data.
    trim_frac : float in [0, 0.5), optional
        Fraction of observations that are trimmed on each side of the sorted
        observations. This is only used if center is `trimmed`.
    axis : int, optional
        Axis along which the data are transformed when centering.

    Returns
    -------
    res : ndarray
        Transformed data in the same shape as the original data.

    Notes
    -----
    .. versionchanged:: 0.16.0

       Complex ``data`` with a nonzero imaginary part is deprecated and gives a
       ``FutureWarning``. It will raise a ``TypeError`` after statsmodels 0.18 is
       released.
    """
    # x is shorthand from earlier code
    x = array_like(data, "data", dtype=np.floating, allow_complex=False)

    if isinstance(transform, str):
        transform = string_like(
            transform, "transform", options=("abs", "square", "identity"),
            lower=False,
        )
    if transform == "abs":
        tfunc = np.abs
    elif transform == "square":

        def tfunc(x):
            return x * x

    elif transform == "identity":

        def tfunc(x):
            return x

    elif callable(transform):
        tfunc = transform
    else:
        raise ValueError("transform should be abs, square, identity or a callable")

    if isinstance(center, str):
        center = string_like(
            center, "center", options=("median", "mean", "trimmed"), lower=False
        )
    if center == "median":
        res = tfunc(x - np.expand_dims(np.median(x, axis=axis), axis))
    elif center == "mean":
        res = tfunc(x - np.expand_dims(np.mean(x, axis=axis), axis))
    elif center == "trimmed":
        center = trim_mean(x, trim_frac, axis=axis)
        res = tfunc(x - np.expand_dims(center, axis))
    elif is_float_like(center):
        res = tfunc(x - center)
    elif center is False:
        warnings.warn(
            "center=False is deprecated and will raise a ValueError in "
            "statsmodels 0.18. It is used as 0, the data are not centered. "
            "Use center=0.0.",
            FutureWarning,
            stacklevel=_stacklevel_outside_statsmodels(),
        )
        res = tfunc(x)
    else:
        raise ValueError("center should be median, mean or trimmed")

    return res
