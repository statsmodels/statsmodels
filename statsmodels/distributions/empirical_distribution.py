"""
Empirical CDF Functions
"""
import warnings

import numpy as np
from scipy.interpolate import interp1d

from statsmodels.tools._validation import array_like, string_like
from statsmodels.tools._validation.validation import _to_float
from statsmodels.tools.sm_exceptions import _stacklevel_outside_statsmodels


class StepFunction:
    """
    A basic step function.

    Values at the ends are handled in the simplest way possible:
    everything to the left of x[0] is set to ival; everything
    to the right of x[-1] is set to y[-1].

    Parameters
    ----------
    x : array_like
        The x-values of the step function, 1-dimensional.
    y : array_like
        The y-values of the step function, one for each value in `x`,
        1-dimensional.
    ival : float, optional
        ival is the value given to the values to the left of x[0]. Default
        is 0.
    sorted : bool, optional
        Set to True if `x` is already sorted to skip sorting. Default is
        False.
    side : {'left', 'right'}, optional
        Default is 'left'. Defines the shape of the intervals constituting the
        steps. 'right' correspond to [a, b) intervals and 'left' to (a, b].

    Notes
    -----
    .. versionchanged:: 0.16.0
       With ``side="left"``, evaluating the function at negative infinity
       returns ``ival``; it returned the last value of ``y`` before. Repeated
       values of an unsorted ``x`` are sorted stably, so the last of the tied
       ``y`` is used for both values of ``side``; the result depended on the
       sort algorithm before.

       Complex ``x`` with a nonzero imaginary part is deprecated and gives a
       ``FutureWarning``. It will raise a ``TypeError`` after statsmodels 0.18 is
       released. ``y`` can still be complex.

       The case of `side` is ignored, ``"Left"`` was accepted and then raised a
       ``ValueError`` when the function was evaluated. A `side` that is not a
       string raises a ``TypeError``.

    Examples
    --------
    >>> import numpy as np
    >>> from statsmodels.distributions.empirical_distribution import StepFunction
    >>>
    >>> x = np.arange(20)
    >>> y = np.arange(20)
    >>> f = StepFunction(x, y)
    >>>
    >>> print(f(3.2))
    3.0
    >>> print(f([[3.2,4.5],[24,-3.1]]))
    [[ 3.  4.]
     [19.  0.]]
    >>> f2 = StepFunction(x, y, side='right')
    >>>
    >>> print(f(3.0))
    2.0
    >>> print(f2(3.0))
    3.0
    """

    def __init__(self, x, y, ival=0., sorted=False, side="left"):

        self.side = string_like(side, "side", options=("right", "left"))

        _x = array_like(
            x, "x", dtype=None, mindim=0, shape=(None,), allow_complex=False
        )
        _y = array_like(y, "y", dtype=None, mindim=0, shape=(None,))

        if _x.shape != _y.shape:
            msg = "x and y do not have the same shape"
            raise ValueError(msg)

        self.x = np.r_[-np.inf, _x]
        self.y = np.r_[ival, _y]

        if not sorted:
            asort = np.argsort(self.x, kind="stable")
            self.x = np.take(self.x, asort, 0)
            self.y = np.take(self.y, asort, 0)
        self.n = self.x.shape[0]

    def __call__(self, time):

        tind = np.searchsorted(self.x, _to_float(time), self.side) - 1
        tind = np.maximum(tind, 0)
        return self.y[tind]


class ECDF(StepFunction):
    """
    Return the Empirical CDF of an array as a step function.

    Parameters
    ----------
    x : array_like
        Observations, 1-dimensional.
    side : {'left', 'right'}, optional
        Default is 'right'. Defines the shape of the intervals constituting the
        steps. 'right' correspond to [a, b) intervals and 'left' to (a, b].

    Returns
    -------
    Empirical CDF as a step function.

    Notes
    -----
    .. versionchanged:: 0.16.0

       Complex ``x`` with a nonzero imaginary part is deprecated and gives a
       ``FutureWarning``. It will raise a ``TypeError`` after statsmodels 0.18 is
       released.

    Examples
    --------
    >>> import numpy as np
    >>> from statsmodels.distributions.empirical_distribution import ECDF
    >>>
    >>> ecdf = ECDF([3, 3, 1, 4])
    >>>
    >>> ecdf([3, 55, 0.5, 1.5])
    array([0.75, 1.  , 0.  , 0.25])
    """
    def __init__(self, x, side="right"):
        x = np.sort(np.asarray(x))
        nobs = len(x)
        y = np.linspace(1./nobs, 1, nobs)
        super().__init__(x, y, side=side, sorted=True)
        # TODO: make `step` an arg and have a linear interpolation option?
        # This is the path with `step` is True
        # If `step` is False, a previous version of the code read
        #  `return interp1d(x,y,drop_errors=False,fill_values=ival)`
        # which would have raised a NameError if hit, so would need to be
        # fixed.  See GH#5701.


class ECDFDiscrete(StepFunction):
    """
    Return the Empirical Weighted CDF of an array as a step function.

    Parameters
    ----------
    x : array_like
        Data values. If freq_weights is None, then x is treated as observations
        and the ecdf is computed from the frequency counts of unique values
        using nunpy.unique.
        If freq_weights is not None, then x will be taken as the support of the
        mass point distribution with freq_weights as counts for x values.
        The x values can be arbitrary sortable values and need not be integers.
    freq_weights : array_like, optional
        Weights of the observations.  sum(freq_weights) is interpreted as nobs
        for confint.
        If freq_weights is None, then the frequency counts for unique values
        will be computed from the data x.
    side : {'left', 'right'}, optional
        Default is 'right'. Defines the shape of the intervals constituting the
        steps. 'right' correspond to [a, b) intervals and 'left' to (a, b].

    Returns
    -------
    Weighted ECDF as a step function.

    Notes
    -----
    .. versionchanged:: 0.16.0

       Complex ``x`` and ``freq_weights`` with a nonzero imaginary part are deprecated
       and give a ``FutureWarning``. They will raise a ``TypeError`` after statsmodels
       0.18 is released.

    Examples
    --------
    >>> import numpy as np
    >>> from statsmodels.distributions.empirical_distribution import ECDFDiscrete
    >>>
    >>> ewcdf = ECDFDiscrete([3, 3, 1, 4])
    >>> ewcdf([3, 55, 0.5, 1.5])
    array([0.75, 1.  , 0.  , 0.25])
    >>>
    >>> ewcdf = ECDFDiscrete([3, 1, 4], [1.25, 2.5, 5])
    >>>
    >>> ewcdf([3, 55, 0.5, 1.5])
    array([0.42857143, 1.        , 0.        , 0.28571429])
    >>> print('e1 and e2 are equivalent ways of defining the same ECDF')
    e1 and e2 are equivalent ways of defining the same ECDF
    >>> e1 = ECDFDiscrete([3.5, 3.5, 1.5, 1, 4])
    >>> e2 = ECDFDiscrete([3.5, 1.5, 1, 4], freq_weights=[2, 1, 1, 1])
    >>> print(e1.x, e2.x)
    [-inf  1.   1.5  3.5  4. ] [-inf  1.   1.5  3.5  4. ]
    >>> print(e1.y, e2.y)
    [0.  0.2 0.4 0.8 1. ] [0.  0.2 0.4 0.8 1. ]
    """
    def __init__(self, x, freq_weights=None, side="right"):
        if freq_weights is None:
            x, freq_weights = np.unique(x, return_counts=True)
        else:
            x = np.asarray(x)
        assert len(freq_weights) == len(x)
        w = array_like(
            freq_weights, "freq_weights", dtype=np.floating, allow_complex=False
        )
        sw = np.sum(w)
        assert sw > 0
        ax = x.argsort()
        x = x[ax]
        y = np.cumsum(w[ax])
        y = y / sw
        super().__init__(x, y, side=side, sorted=True)


def monotone_fn_inverter(fn, x, vectorized=True, **keywords):
    """
    Given a monotone function fn (no checking is done to verify monotonicity)
    and a set of x values, return an linearly interpolated approximation
    to its inverse from its values on x.

    Parameters
    ----------
    fn : callable
        Monotone function to invert. No check is performed to verify
        monotonicity.
    x : array_like
        Grid of values on which `fn` is evaluated to construct the
        approximate inverse.
    vectorized : bool, optional
        If True, `fn` is called on the whole array `x` at once. If False,
        `fn` is called separately for each element of `x`. Default is
        True.
    **keywords
        Additional keyword arguments passed to `fn`.

    Returns
    -------
    callable
        Linearly interpolated approximation to the inverse of `fn`,
        constructed with `scipy.interpolate.interp1d`.

    Notes
    -----
    .. versionchanged:: 0.16.0

       An integer or boolean grid ``x`` is converted to double before `fn`
       is evaluated. NumPy evaluates functions such as ``np.sqrt`` of int8
       data in half precision, which moved the range of the inverse.

    .. deprecated:: 0.16.0

       A `fn` that raises an ``IndexError`` or ``TypeError`` for the double
       grid of an integer ``x`` is called with the integer grid and gives a
       ``FutureWarning``. The error will be raised in statsmodels 0.18.
    """
    original = np.asarray(x)
    x = array_like(x, "x", dtype=np.floating)

    def evaluate(grid):
        if vectorized:
            return fn(grid, **keywords)
        return np.array([fn(_x, **keywords) for _x in grid])

    try:
        y = evaluate(x)
    except (IndexError, TypeError) as err:
        if original.dtype.kind not in "iu":
            raise
        # int64, sums and products of small integer types overflow
        y = evaluate(original.astype(np.int64))
        warnings.warn(
            "A fn that needs an integer grid x is deprecated and will raise "
            f"a {type(err).__name__} in statsmodels 0.18, where fn always "
            "gets a double grid. fn was called with the integer grid. Convert "
            "the values to int inside fn.",
            FutureWarning,
            stacklevel=_stacklevel_outside_statsmodels(),
        )

    a = np.argsort(y)

    return interp1d(y[a], x[a])
