"""
Holt-Winters exponential smoothing models

Notes
-----
Code written using below textbook as a reference.
Results are checked against the expected outcomes in the text book.

Properties:
Hyndman, Rob J., and George Athanasopoulos. Forecasting: principles and
practice. OTexts, 2014.

Author: Terence L van Zyl
Modified: Kevin Sheppard
"""

from statsmodels.compat.scipy import BASINHOPPING_RNG

from collections.abc import Hashable, Sequence
import contextlib
from typing import Any
import warnings

import numpy as np
import pandas as pd
from scipy.optimize import basinhopping, least_squares, minimize
from scipy.special import inv_boxcox
from scipy.stats import boxcox

from statsmodels._deprecated_names import deprecated_getattr
from statsmodels.base.optimizer import _basinhopping_rng
from statsmodels.tools._decorators import _returns_python_scalars
from statsmodels.tools._validation import (
    array_like,
    bool_like,
    dict_like,
    float_like,
    int_like,
    is_bool_like,
    is_float_like,
    is_int_like,
    string_like,
)
from statsmodels.tools.sm_exceptions import _stacklevel_outside_statsmodels
from statsmodels.tsa.base.tsa_model import TimeSeriesModel
from statsmodels.tsa.exponential_smoothing.ets import (
    _initialization_heuristic,
    _initialization_simple,
)
from statsmodels.tsa.exponential_smoothing.initialization import _data_scale
from statsmodels.tsa.holtwinters import _exponential_smoothers as smoothers
from statsmodels.tsa.holtwinters._exponential_smoothers import HoltWintersArgs
from statsmodels.tsa.holtwinters._smoothers import PY_SMOOTHERS as _PY_SMOOTHERS
from statsmodels.tsa.holtwinters._transform import (
    to_restricted,
    to_unrestricted,
)
from statsmodels.tsa.holtwinters.results import (
    HoltWintersResults,
    HoltWintersResultsWrapper,
)
from statsmodels.tsa.tsatools import freq_to_period

SMOOTHERS = {
    ("mul", "add"): smoothers.holt_win_add_mul_dam,
    ("mul", "mul"): smoothers.holt_win_mul_mul_dam,
    ("mul", None): smoothers.holt_win__mul,
    ("add", "add"): smoothers.holt_win_add_add_dam,
    ("add", "mul"): smoothers.holt_win_mul_add_dam,
    ("add", None): smoothers.holt_win__add,
    (None, "add"): smoothers.holt_add_dam,
    (None, "mul"): smoothers.holt_mul_dam,
    (None, None): smoothers.holt__,
}

# Names that ExponentialSmoothing does not use. They are deprecated and kept
# until statsmodels 0.18 is released. PY_SMOOTHERS is the pure-Python twin of
# SMOOTHERS, kept in _smoothers as the reference for testing the Cython
# smoothers.
_DEPRECATED = {
    "PY_SMOOTHERS": _PY_SMOOTHERS,
}


# Names that statsmodels 0.15 had, deprecated until 0.18
_removed_name = deprecated_getattr(
    __name__,
    {
        "py_smoothers": (
            "statsmodels.tsa.holtwinters._smoothers",
            "It is internal to statsmodels and has no public replacement.",
        ),
    },
)


def __getattr__(name):
    if name in _DEPRECATED:
        warnings.warn(
            f"statsmodels.tsa.holtwinters.model.{name} is not used by "
            "ExponentialSmoothing and is deprecated. It will be removed after "
            "statsmodels 0.18 is released. ExponentialSmoothing uses the "
            "smoothers in SMOOTHERS.",
            FutureWarning,
            stacklevel=_stacklevel_outside_statsmodels(),
        )
        return _DEPRECATED[name]
    return _removed_name(name)


def opt_wrapper(func, upper=None):
    # The sum is inf or nan where the parameters make a multiplicative trend
    # explode. Callers ignore the floating point errors with _ignore_explosion
    # around the whole search: entering np.errstate in every evaluation costs
    # more than the smoother.
    def f(*args, **kwargs):
        # The smoothers return the array of residuals
        err = func(*args, **kwargs)
        value = err.T @ err
        # A comparison with nan is False
        if upper is None or value <= upper:
            return value
        # Increase with the log of the sum above `upper`, since an optimizer
        # can stop at a constant
        largest = np.finfo(float).max
        value = min(largest, value)
        return upper * (1 + np.log(value / upper))

    return f


def _ignore_explosion():
    return np.errstate(over="ignore", invalid="ignore")


class _OptConfig:
    alpha: float
    beta: float
    phi: float
    gamma: float
    level: float
    trend: float
    seasonal: np.ndarray
    y: np.ndarray
    params: np.ndarray
    mask: np.ndarray
    mle_retvals: Any

    def unpack_parameters(self, params) -> "_OptConfig":
        self.alpha = params[0]
        self.beta = params[1]
        self.gamma = params[2]
        self.level = params[3]
        self.trend = params[4]
        self.phi = params[5]
        self.seasonal = params[6:]

        return self


class ExponentialSmoothing(TimeSeriesModel):
    """
    Holt Winters' Exponential Smoothing

    Parameters
    ----------
    endog : array_like
        The time series to model.
    trend : {"add", "mul", "additive", "multiplicative"} or None, optional
        Type of trend component.
    damped_trend : bool, optional
        Should the trend component be damped.
    seasonal : {"add", "mul", "additive", "multiplicative"} or None, optional
        Type of seasonal component.
    seasonal_periods : int, optional
        The number of periods in a complete seasonal cycle, e.g., 4 for
        quarterly data or 7 for daily data with a weekly cycle.
    initialization_method : {"estimated", "heuristic", "legacy-heuristic", "known"}, optional
        Method used to initialize the recursions:

        * "estimated" estimates the initial values together with the other
          parameters, starting from the "heuristic" values, or from simpler
          ones if there are fewer than ``10 + 2 * (seasonal_periods // 2)``
          observations.
        * "heuristic" computes the initial values from the data with a
          heuristic and holds them fixed.
        * "legacy-heuristic" holds them fixed at the values that statsmodels
          0.11 and earlier used.
        * "known" uses `initial_level`, and `initial_trend` and
          `initial_seasonal` if the model has these components. They must
          then be given.

        Default is "estimated".

        .. versionchanged:: 0.16.0

           The "heuristic" values changed. With a seasonal component the level
           is no longer ``seasonal_periods // 2`` periods of the trend off, and
           a multiplicative trend no longer gives a negative level for positive
           data. This changes "heuristic" fits and the start values of
           "estimated" ones.
    initial_level : float, optional
        The initial level component. Required if the initialization method
        is "known"; setting it with any other method raises a ValueError.
        To fix some initial values and estimate the others, use
        ``initialization_method="estimated"`` and :meth:`fix_params`.
    initial_trend : float, optional
        The initial trend component. Required if the initialization method
        is "known" and the model has a trend; setting it with any other
        method raises a ValueError. To fix some initial values and estimate
        the others, use ``initialization_method="estimated"`` and
        :meth:`fix_params`.
    initial_seasonal : array_like, optional
        The initial seasonal component. An array of length
        `seasonal_periods` or length ``seasonal_periods - 1`` (in which case
        the last initial value is computed to make the average effect zero).
        Required if the initialization method is "known" and the model has a
        seasonal component; setting it with any other method raises a
        ValueError. Use ``initialization_method="estimated"`` and
        :meth:`fix_params` to fix some initial values and estimate the other
        parameters.

        .. versionchanged:: 0.16.0

           An array of length ``seasonal_periods - 1`` is completed with the
           value that makes the average effect zero: minus the sum of the
           others for an additive seasonal component, and `seasonal_periods`
           minus their sum, so that the mean is 1, for a multiplicative one.
           It raised before. With ``seasonal_periods=2``, a single value is
           still used for both seasons, with a FutureWarning; after
           statsmodels 0.18 it will be completed too.
    use_boxcox : {True, False, 'log', float}, optional
        Should the Box-Cox transform be applied to the data first? If True,
        lambda is estimated by maximum likelihood. If 'log' then apply the
        log. If float then use the value as lambda. False and None apply no
        transform. An int is used as a bool: 0 applies no transform and any
        other int estimates lambda. Pass a float, such as 1.0, to fix lambda.

        .. versionchanged:: 0.16.0

           With an int `use_boxcox`, the initial values are computed from
           the same transform as the fit. They were computed with the int as
           a fixed lambda, while fitting and forecasting used it as a bool.
    bounds : dict of str to tuple of float, optional
        A dictionary containing bounds for the parameters in the model,
        including the initial values when they are estimated. The keys of
        the dictionary are the variable names, e.g., smoothing_level or
        initial_trend. The initial seasonal variables are labeled
        initial_seasonal.<j> for j=0,...,m-1 where m is the number of
        periods in a full season. The bounds of the smoothing and damping
        parameters must lie in [0, 1]. For the initial values, use None to
        indicate a non-binding constraint, e.g., (0, None) constrains a
        parameter to be non-negative.
    restrict_trend : bool, optional
        Should ``smoothing_trend`` be at most ``smoothing_level``. If True, the
        default, the estimates, the bounds and the values in
        :meth:`fix_params` must satisfy this limit. If False,
        ``smoothing_trend`` can be any value between 0 and 1. See Notes.

        .. versionadded:: 0.16.0

    dates : array_like of datetime, optional
        An array-like object of datetime objects. If a Pandas object is given
        for endog, it is assumed to have a DateIndex.
    freq : str, optional
        The frequency of the time-series. A Pandas offset or 'B', 'D', 'W',
        'M', 'A', or 'Q'. This is optional if dates are given.
    missing : str, optional
        Available options are 'none', 'drop', and 'raise'. If 'none', no nan
        checking is done. If 'drop', any observations with nans are dropped.
        If 'raise', an error is raised. Default is 'none'.

        .. versionchanged:: 0.16.0

           With 'drop', the initial values, the Box-Cox transformation, the
           parameter estimates and ``simulate`` use the data with the nans
           dropped. They previously used the data including the nans, which
           made the estimates wrong, and a model with a multiplicative
           component raised.

    Notes
    -----
    This is a full implementation of the holt winters exponential smoothing as
    per [1]_. This includes all the unstable methods as well as the stable
    methods.

    The recursions use ``smoothing_trend`` itself, for which every value
    between 0 and 1 is valid. The limit that `restrict_trend` imposes is that
    of the trend parameter of an ETS model, which is the product of
    ``smoothing_level`` and ``smoothing_trend``. If the estimates satisfy
    ``smoothing_trend = smoothing_level``, the limit is binding, and a model
    with ``restrict_trend=False`` can have a smaller sum of squared errors.

    See the notebook `Exponential Smoothing
    <../examples/notebooks/generated/exponential_smoothing.html>`__
    for an overview.

    References
    ----------
    .. [1] Hyndman, Rob J., and George Athanasopoulos. Forecasting: principles
        and practice. OTexts, 2014.
    """

    # the value for models pickled by statsmodels 0.15, which lack it
    _restrict_trend = True

    def __init__(
        self,
        endog,
        trend=None,
        damped_trend=False,
        seasonal=None,
        *,
        seasonal_periods=None,
        initialization_method="estimated",
        initial_level=None,
        initial_trend=None,
        initial_seasonal=None,
        use_boxcox=False,
        bounds=None,
        restrict_trend=True,
        dates=None,
        freq=None,
        missing="none",
    ):
        super().__init__(endog, None, dates, freq, missing=missing)
        # self.endog holds the data after missing values are handled
        self._y = self._data = array_like(
            self.endog, "endog", ndim=1, contiguous=True, order="C"
        )
        options = ("add", "mul", "additive", "multiplicative")
        trend = string_like(trend, "trend", options=options, optional=True)
        if trend in ["additive", "multiplicative"]:
            trend = {"additive": "add", "multiplicative": "mul"}[trend]
        self.trend = trend
        self.damped_trend = bool_like(damped_trend, "damped_trend")
        seasonal = string_like(seasonal, "seasonal", options=options, optional=True)
        if seasonal in ["additive", "multiplicative"]:
            seasonal = {"additive": "add", "multiplicative": "mul"}[seasonal]
        self.seasonal = seasonal
        self.has_trend = trend in ["mul", "add"]
        self.has_seasonal = seasonal in ["mul", "add"]
        if (self.trend == "mul" or self.seasonal == "mul") and not np.all(
            self._data > 0.0
        ):
            raise ValueError(
                "endog must be strictly positive when using "
                "multiplicative trend or seasonal components."
            )
        if self.damped_trend and not self.has_trend:
            raise ValueError("Can only dampen the trend component")
        if self.has_seasonal:
            self.seasonal_periods = int_like(
                seasonal_periods, "seasonal_periods", optional=True
            )
            if seasonal_periods is None:
                try:
                    self.seasonal_periods = freq_to_period(self._index_freq)
                except Exception as exc:
                    raise ValueError(
                        "seasonal_periods has not been provided and index "
                        "does not have a known freq. You must provide "
                        "seasonal_periods"
                    ) from exc
            if self.seasonal_periods <= 1:
                raise ValueError("seasonal_periods must be larger than 1.")
            assert self.seasonal_periods is not None
        else:
            self.seasonal_periods = 0
        self.nobs = len(self.endog)
        options = ("known", "estimated", "heuristic", "legacy-heuristic")
        self._initialization_method = string_like(
            initialization_method,
            "initialization_method",
            optional=False,
            options=options,
        )
        self._initial_level = float_like(initial_level, "initial_level", optional=True)
        self._initial_trend = float_like(initial_trend, "initial_trend", optional=True)
        self._initial_seasonal = array_like(
            initial_seasonal, "initial_seasonal", optional=True
        )
        estimated = self._initialization_method == "estimated"
        self._estimate_level = estimated
        self._estimate_trend = estimated and self.trend is not None
        self._estimate_seasonal = estimated and self.seasonal is not None
        self._bounds = self._check_bounds(bounds)
        self._restrict_trend = bool_like(restrict_trend, "restrict_trend", strict=True)
        if is_bool_like(use_boxcox, strict=True):
            use_boxcox = bool(use_boxcox)
        elif is_int_like(use_boxcox, strict=True):
            use_boxcox = int(use_boxcox)
        elif is_float_like(use_boxcox):
            use_boxcox = float(use_boxcox)
        self._use_boxcox = use_boxcox
        self._lambda = np.nan
        self._y = self._boxcox()
        self._initialize()
        self._fixed_parameters = {}

    def _check_bounds(self, bounds):
        bounds = dict_like(bounds, "bounds", optional=True)
        if bounds is None:
            return None
        msg = (
            "bounds must be a dictionary of 2-element tuples of the form"
            " (lb, ub) where lb < ub, lb>=0 and ub<=1"
        )
        variables = self._ordered_names()
        for key in bounds:
            if key not in variables:
                supported = ", ".join(variables[:-1])
                supported += ", and " + variables[-1]
                raise KeyError(
                    f"{key} does not match the list of supported variables "
                    f"names: {supported}."
                )
            bound = bounds[key]
            if not isinstance(bound, tuple):
                raise TypeError(msg)
            lb = bound[0] if bound[0] is not None else -np.inf
            ub = bound[1] if bound[1] is not None else np.inf
            if len(bound) != 2 or lb >= ub:
                raise ValueError(msg)
            if ("smoothing" in key or "damp" in key) and (lb < 0.0 or ub > 1.0):
                raise ValueError(
                    f"{key} must have a lower bound >= 0.0 and an upper bound "
                    f"<= 1.0. None is not a valid bound for {key}."
                )
        return bounds

    def _boxcox(self):
        use_boxcox = self._use_boxcox
        if isinstance(use_boxcox, int) and not isinstance(use_boxcox, bool):
            # fit and _predict use an int as a bool, so the initial values
            # must come from the same transformation
            use_boxcox = bool(use_boxcox)
        if use_boxcox is None or use_boxcox is False:
            self._lambda = np.nan
            return self._y
        if use_boxcox is True:
            y, self._lambda = boxcox(self._y)
        elif use_boxcox == "log":
            self._lambda = 0.0
            y = boxcox(self._y, 0.0)
        elif isinstance(use_boxcox, float):
            self._lambda = float(use_boxcox)
            y = boxcox(self._y, use_boxcox)
        else:
            raise TypeError("use_boxcox must be True, False, 'log' or a float.")
        return y

    @contextlib.contextmanager
    def fix_params(self, values):
        """
        Temporarily fix parameters for estimation

        Parameters
        ----------
        values : dict of str to float
            Values to fix. The key is the parameter name and the value is the
            fixed value. The names are "smoothing_level", and
            "smoothing_trend", "smoothing_seasonal" and "damping_trend" if the
            model has these components. If `initialization_method` is
            "estimated", the initial values "initial_level", and
            "initial_trend" and "initial_seasonal.<j>" for
            j=0,...,m-1, where m is `seasonal_periods`, can be fixed too.

            .. versionchanged:: 0.16.0

               A "smoothing_trend", "smoothing_seasonal" or "damping_trend"
               outside [0, 1] raises a ValueError, as in `fit`.

            .. versionchanged:: 0.16.0

               A fit with a fixed ``initial_seasonal.<j>`` no longer changes
               the initial values stored on the model. It previously did,
               which changed the results of later fits of the same model.

        Yields
        ------
        None
            No value returned.

        Notes
        -----
        .. versionchanged:: 0.16.0

           A fit with ``optimized=False`` uses fixed ``initial_seasonal.<j>``
           values. It previously ignored them.

        .. deprecated:: 0.16.0

           The key ``"initial_seasonal"`` is deprecated and will raise a
           KeyError after statsmodels 0.18 is released. Optimized fits ignore
           it. Use ``"initial_seasonal.<j>"`` to fix the initial seasonal
           values.

        Examples
        --------
        >>> from statsmodels.datasets.macrodata import load_pandas
        >>> data = load_pandas()
        >>> import statsmodels.tsa.api as tsa
        >>> mod = tsa.ExponentialSmoothing(data.data.realcons, trend="add",
        ...                                initialization_method="estimated")
        >>> with mod.fix_params({"smoothing_level": 0.2}):
        ...     res = mod.fit()
        >>> res.params["smoothing_level"]
        0.2
        """
        values = dict_like(values, "values")
        valid_keys = ("smoothing_level",)
        if self.has_trend:
            valid_keys += ("smoothing_trend",)
        if self.has_seasonal:
            valid_keys += ("smoothing_seasonal",)
            m = self.seasonal_periods
            valid_keys += tuple([f"initial_seasonal.{i}" for i in range(m)])
        if self.damped_trend:
            valid_keys += ("damping_trend",)
        if self._initialization_method == "estimated":
            extra_keys = [
                key.replace("smoothing_", "initial_")
                for key in valid_keys
                if "smoothing_" in key
            ]
            valid_keys += tuple(extra_keys)

        for key in values:
            if key not in valid_keys:
                valid = ", ".join(valid_keys[:-1]) + ", and " + valid_keys[-1]
                raise KeyError(
                    f"{key} if not allowed. Only {valid} are supported in "
                    "this specification."
                )
        if "initial_seasonal" in values:
            warnings.warn(
                'The key "initial_seasonal" is deprecated and will raise a '
                "KeyError after statsmodels 0.18 is released. It is ignored "
                "when the parameters are optimized. Use "
                '"initial_seasonal.<j>" for j=0,...,m-1, where m is '
                "seasonal_periods, to fix the initial seasonal values.",
                FutureWarning,
                stacklevel=_stacklevel_outside_statsmodels(),
            )

        if not self._restrict_trend and values.get("smoothing_trend", 0.0) > 1:
            raise ValueError("smoothing_trend must be <= 1")
        if "smoothing_level" in values:
            alpha = values["smoothing_level"]
            if alpha <= 0.0:
                raise ValueError("smoothing_level must be in (0, 1)")
            beta = values.get("smoothing_trend", 0.0)
            if self._restrict_trend and beta > alpha:
                raise ValueError(
                    "smoothing_trend must be <= smoothing_level unless "
                    "restrict_trend=False"
                )
            gamma = values.get("smoothing_seasonal", 0.0)
            if gamma > 1 - alpha:
                raise ValueError("smoothing_seasonal must be <= 1 - smoothing_level")
        for name in ("smoothing_trend", "smoothing_seasonal", "damping_trend"):
            value = values.get(name)
            if value is not None and (value < 0 or value > 1):
                raise ValueError(f"{name} must be in [0, 1], got {value}")

        try:
            self._fixed_parameters = values
            yield
        finally:
            self._fixed_parameters = {}

    def _initialize(self):
        if self._initialization_method == "known":
            return self._initialize_known()
        msg = (
            f"initialization method is {self._initialization_method} but "
            "initial_{0} has been set."
        )
        if self._initial_level is not None:
            raise ValueError(msg.format("level"))
        if self._initial_trend is not None:
            raise ValueError(msg.format("trend"))
        if self._initial_seasonal is not None:
            raise ValueError(msg.format("seasonal"))
        if self._initialization_method == "legacy-heuristic":
            return self._initialize_legacy()
        elif self._initialization_method == "heuristic":
            return self._initialize_heuristic()
        # Otherwise the method is "estimated"
        elif self.nobs < 10 + 2 * (self.seasonal_periods // 2):
            return self._initialize_simple()
        else:
            return self._initialize_heuristic()

    def _initialize_simple(self):
        trend = self.trend if self.has_trend else False
        seasonal = self.seasonal if self.has_seasonal else False
        lvl, trend, seas = _initialization_simple(
            self._y, trend, seasonal, self.seasonal_periods
        )
        self._initial_level = lvl
        self._initial_trend = trend
        self._initial_seasonal = seas

    def _initialize_heuristic(self):
        trend = self.trend if self.has_trend else False
        seasonal = self.seasonal if self.has_seasonal else False
        lvl, trend, seas = _initialization_heuristic(
            self._y, trend, seasonal, self.seasonal_periods
        )
        self._initial_level = lvl
        self._initial_trend = trend
        self._initial_seasonal = seas

    def _initialize_legacy(self):
        lvl, trend, seasonal = self.initial_values(force=True)
        self._initial_level = lvl
        self._initial_trend = trend
        self._initial_seasonal = seasonal

    def _initialize_known(self):
        msg = "initialization is 'known' but initial_{0} not given"
        if self._initial_level is None:
            raise ValueError(msg.format("level"))
        excess = "initial_{0} set but model has no {0} component"
        if self.has_trend and self._initial_trend is None:
            raise ValueError(msg.format("trend"))
        elif not self.has_trend and self._initial_trend is not None:
            raise ValueError(excess.format("trend"))
        if self.has_seasonal and self._initial_seasonal is None:
            raise ValueError(msg.format("seasonal"))
        elif not self.has_seasonal and self._initial_seasonal is not None:
            raise ValueError(excess.format("seasonal"))
        m = self.seasonal_periods
        seasonal = self._initial_seasonal
        if self.has_seasonal and seasonal.ndim == 1 and seasonal.shape[0] == m - 1:
            if m == 2:
                # A single value was broadcast to both seasons before
                warnings.warn(
                    "initial_seasonal has one value and seasonal_periods is "
                    "2, so the value is used for both seasons. After "
                    "statsmodels 0.18, the second value will be computed to "
                    "make the average effect zero, as for longer seasons. "
                    "Pass both values to keep the current result.",
                    FutureWarning,
                    stacklevel=_stacklevel_outside_statsmodels(),
                )
                return
            # The last value makes the average effect zero: the values sum
            # to 0 if additive and to m, a mean of 1, if multiplicative
            total = m if self.seasonal == "mul" else 0.0
            last = total - seasonal.sum()
            if self.seasonal == "mul" and last <= 0:
                raise ValueError(
                    "A multiplicative initial_seasonal with seasonal_periods "
                    "- 1 values must sum to less than seasonal_periods."
                )
            self._initial_seasonal = np.r_[seasonal, last]

    def predict(self, params, start=None, end=None):
        """
        In-sample and out-of-sample prediction

        Parameters
        ----------
        params : dict
            The fitted model parameters.
        start : int, str, or datetime, optional
            Zero-indexed observation number at which to start forecasting, ie.,
            the first forecast is start. Can also be a date string to
            parse or a datetime type.
        end : int, str, or datetime, optional
            Zero-indexed observation number at which to end forecasting, ie.,
            the last forecast is end. Can also be a date string to
            parse or a datetime type.

        Returns
        -------
        ndarray
            The predicted values.
        """
        if start is None:
            freq = getattr(self._index, "freq", 1)
            if is_int_like(freq):
                start = self._index.shape[0]
            else:
                start = self._index[-1] + freq
        start, end, out_of_sample, _ = self._get_prediction_index(start=start, end=end)
        if out_of_sample > 0:
            res = self._predict(h=out_of_sample, **params)
        else:
            res = self._predict(h=0, **params)
        return res.fittedfcast[start : end + out_of_sample + 1]

    def _enforce_bounds(self, p, sel, lb, ub):
        initial_p = p[sel]

        # Ensure strictly inbounds
        loc = initial_p <= lb
        upper = ub[loc].copy()
        upper[~np.isfinite(upper)] = 100.0
        eps = 1e-4
        initial_p[loc] = lb[loc] + eps * (upper - lb[loc])

        loc = initial_p >= ub
        lower = lb[loc].copy()
        lower[~np.isfinite(lower)] = -100.0
        eps = 1e-4
        initial_p[loc] = ub[loc] - eps * (ub[loc] - lower)

        return initial_p

    @staticmethod
    def _check_blocked_keywords(d: dict, keys: Sequence[Hashable], name="kwargs"):
        for key in keys:
            if key in d:
                raise ValueError(f"{name} must not contain '{key}'")

    def _check_bound_feasibility(self, bounds):
        if self._restrict_trend and bounds[1][0] > bounds[0][1]:
            raise ValueError(
                "The bounds for smoothing_trend and smoothing_level are "
                "incompatible since smoothing_trend <= smoothing_level "
                "unless restrict_trend=False."
            )
        if bounds[2][0] > (1 - bounds[0][1]):
            raise ValueError(
                "The bounds for smoothing_seasonal and smoothing_level "
                "are incompatible since smoothing_seasonal <= "
                "1 - smoothing_level."
            )

    def _setup_brute(self, sel, bounds, alpha):
        # More points when fewer parameters
        ns = 87 // sel[:3].sum()

        if not sel[0]:
            # Easy case since no cross-constraints
            nparams = int(sel[1]) + int(sel[2])
            args = []
            for i in range(1, 3):
                if sel[i]:
                    bound = bounds[i]
                    step = bound[1] - bound[0]
                    lb = bound[0] + 0.005 * step
                    if i == 1:
                        b_max = alpha if self._restrict_trend else 1.0
                        ub = min(bound[1], b_max) - 0.005 * step
                    else:
                        ub = min(bound[1], 1 - alpha) - 0.005 * step
                    args.append(np.linspace(lb, ub, ns))
            points = np.stack(np.meshgrid(*args))
            points = points.reshape((nparams, -1)).T
            return np.ascontiguousarray(points)

        bound = bounds[0]
        step = 0.005 * (bound[1] - bound[0])
        points = np.linspace(bound[0] + step, bound[1] - step, ns)
        if not sel[1] and not sel[2]:
            return points[:, None]

        combined = []
        b_bounds = bounds[1]
        g_bounds = bounds[2]
        if sel[1] and sel[2]:
            for a in points:
                b_max = a if self._restrict_trend else 1.0
                b_lb = b_bounds[0]
                b_ub = min(b_bounds[1], b_max)
                g_lb = g_bounds[0]
                g_ub = min(g_bounds[1], 1 - a)
                # g_lb <= g_ub, since _check_bound_feasibility ensures that
                # g_lb <= 1 - a for every a in points
                if b_lb > b_ub:
                    # infeasible point
                    continue
                nb = int(np.ceil(ns * np.sqrt(b_max)))
                ng = int(np.ceil(ns * np.sqrt(1 - a)))
                b = np.linspace(b_lb, b_ub, nb)
                g = np.linspace(g_lb, g_ub, ng)
                both = np.stack(np.meshgrid(b, g)).reshape(2, -1).T
                final = np.empty((both.shape[0], 3))
                final[:, 0] = a
                final[:, 1:] = both
                combined.append(final)
        elif sel[1]:
            for a in points:
                b_max = a if self._restrict_trend else 1.0
                b_lb = b_bounds[0]
                b_ub = min(b_bounds[1], b_max)
                if b_lb > b_ub:
                    # infeasible point
                    continue
                nb = int(np.ceil(ns * np.sqrt(b_max)))
                final = np.empty((nb, 2))
                final[:, 0] = a
                final[:, 1] = np.linspace(b_lb, b_ub, nb)
                combined.append(final)
        else:  # sel[2]
            for a in points:
                g_lb = g_bounds[0]
                g_ub = min(g_bounds[1], 1 - a)
                ng = int(np.ceil(ns * np.sqrt(1 - a)))
                final = np.empty((ng, 2))
                final[:, 1] = np.linspace(g_lb, g_ub, ng)
                final[:, 0] = a
                combined.append(final)

        return np.vstack(combined)

    def _ordered_names(self):
        names = (
            "smoothing_level",
            "smoothing_trend",
            "smoothing_seasonal",
            "initial_level",
            "initial_trend",
            "damping_trend",
        )
        m = self.seasonal_periods
        names += tuple([f"initial_seasonal.{i}" for i in range(m)])
        return names

    def _update_for_fixed(self, sel, alpha, beta, gamma, phi, l0, b0, s0):
        if self._fixed_parameters:
            fixed = self._fixed_parameters
            names = self._ordered_names()
            not_fixed = np.array([name not in fixed for name in names])
            if (~sel[~not_fixed]).any():
                invalid = []
                for name, s, nf in zip(names, sel, not_fixed, strict=True):
                    if not s and not nf:
                        invalid.append(name)
                invalid_names = ", ".join(invalid)
                raise ValueError(
                    "Cannot fix a parameter that is not being "
                    f"estimated: {invalid_names}"
                )

            sel &= not_fixed
            alpha = fixed.get("smoothing_level", alpha)
            beta = fixed.get("smoothing_trend", beta)
            gamma = fixed.get("smoothing_seasonal", gamma)
            phi = fixed.get("damping_trend", phi)
            l0 = fixed.get("initial_level", l0)
            b0 = fixed.get("initial_trend", b0)
            # A new list, since s0 is the array of initial values stored on
            # the model, which must not change
            s0 = [
                fixed.get(f"initial_seasonal.{i}", s0[i])
                for i in range(self.seasonal_periods)
            ]
        return sel, alpha, beta, gamma, phi, l0, b0, s0

    def _construct_bounds(self):
        trend_lb = 0.0 if self.trend == "mul" else None
        season_lb = 0.0 if self.seasonal == "mul" else None
        lvl_lb = None if trend_lb is None and season_lb is None else 0.0
        bounds = [
            (0.0, 1.0),  # alpha
            (0.0, 1.0),  # beta
            (0.0, 1.0),  # gamma
            (lvl_lb, None),  # level
            (trend_lb, None),  # trend
            (0.8, 0.995),  # phi
        ]
        bounds += [(season_lb, None)] * self.seasonal_periods
        if self._bounds is not None:
            assert isinstance(self._bounds, dict)
            for i, name in enumerate(self._ordered_names()):
                bounds[i] = self._bounds.get(name, bounds[i])
        # Update bounds to account for fixed parameters
        fixed = self._fixed_parameters
        if "smoothing_level" in fixed:
            # Update bounds if fixed alpha
            alpha = fixed["smoothing_level"]
            # beta <= alpha
            if self._restrict_trend and bounds[1][1] > alpha:
                bounds[1] = (bounds[1][0], alpha)
            # gamma <= 1 - alpha
            if bounds[2][1] > (1 - alpha):
                bounds[2] = (bounds[2][0], 1 - alpha)
            # gamma <= 1 - alpha
        if self._restrict_trend and "smoothing_trend" in fixed:
            # beta <= alpha
            beta = fixed["smoothing_trend"]
            bounds[0] = (max(beta, bounds[0][0]), bounds[0][1])
        if "smoothing_seasonal" in fixed:
            gamma = fixed["smoothing_seasonal"]
            # gamma <= 1 - alpha => alpha <= 1 - gamma
            bounds[0] = (bounds[0][0], min(1 - gamma, bounds[0][1]))
        # Ensure bounds are feasible
        for i, name in enumerate(self._ordered_names()):
            lb = bounds[i][0] if bounds[i][0] is not None else -np.inf
            ub = bounds[i][1] if bounds[i][1] is not None else np.inf
            if lb >= ub:
                raise ValueError(
                    "After adjusting for user-provided bounds fixed values, "
                    f"the resulting set of bounds for {name}, {bounds[i]}, "
                    "are infeasible."
                )
        self._check_bound_feasibility(bounds)
        return bounds

    def _get_starting_values(
        self,
        params,
        start_params,
        use_brute,
        sel,
        hw_args,
        bounds,
        alpha,
        func,
    ):
        if start_params is None and use_brute and np.any(sel[:3]):
            # Have a quick look in the region for a good starting place for
            # alpha, beta & gamma using fixed values for initial
            m = self.seasonal_periods
            sv_sel = np.array([False] * (6 + m))
            sv_sel[:3] = True
            sv_sel &= sel
            hw_args.xi = sv_sel.astype(np.int64)
            hw_args.transform = False
            # Setup the grid points, respecting constraints
            points = self._setup_brute(sv_sel, bounds, alpha)
            opt = opt_wrapper(func)
            best_val = np.inf
            best_params = points[0]
            with _ignore_explosion():
                for point in points:
                    val = opt(point, hw_args)
                    if val < best_val:
                        best_params = point
                        best_val = val
            params[sv_sel] = best_params
        elif start_params is not None:
            if len(start_params) != sel.sum():
                msg = "start_params must have {0} values but has {1}."
                nxi, nsp = len(sel), len(start_params)
                raise ValueError(msg.format(nxi, nsp))
            params[sel] = start_params
        return params

    def _optimize_parameters(
        self, data: _OptConfig, use_brute, method, kwargs
    ) -> _OptConfig:
        # Prepare starting values
        alpha = data.alpha
        beta = data.beta
        phi = data.phi
        gamma = data.gamma
        y = data.y
        start_params = data.params

        has_seasonal = self.has_seasonal
        has_trend = self.has_trend
        trend = self.trend
        seasonal = self.seasonal
        damped_trend = self.damped_trend

        m = self.seasonal_periods
        params = np.zeros(6 + m)
        l0, b0, s0 = self.initial_values(
            initial_level=data.level, initial_trend=data.trend
        )

        init_alpha = alpha if alpha is not None else 0.5 / max(m, 1)
        init_beta = beta
        if beta is None and has_trend:
            init_beta = 0.1 * init_alpha
        init_gamma = gamma
        if has_seasonal and gamma is None:
            init_gamma = 0.05 * (1 - init_alpha)
        init_phi = phi if phi is not None else 0.99
        # Selection of parameters to optimize
        sel = np.array(
            [
                alpha is None,
                has_trend and beta is None,
                has_seasonal and gamma is None,
                self._estimate_level,
                self._estimate_trend,
                damped_trend and phi is None,
            ]
            + [has_seasonal and self._estimate_seasonal] * m,
        )
        (
            sel,
            init_alpha,
            init_beta,
            init_gamma,
            init_phi,
            l0,
            b0,
            s0,
        ) = self._update_for_fixed(
            sel, init_alpha, init_beta, init_gamma, init_phi, l0, b0, s0
        )

        func = SMOOTHERS[(seasonal, trend)]
        params[:6] = [init_alpha, init_beta, init_gamma, l0, b0, init_phi]
        if m:
            params[-m:] = s0
        if not np.any(sel):
            from statsmodels.tools.sm_exceptions import EstimationWarning

            message = (
                "Model has no free parameters to estimate. Set "
                "optimized=False to suppress this warning"
            )
            warnings.warn(
                message, EstimationWarning, stacklevel=_stacklevel_outside_statsmodels()
            )
            data = data.unpack_parameters(params)
            data.params = params
            data.mask = sel

            return data
        orig_bounds = self._construct_bounds()

        bounds = np.array(orig_bounds[:3], dtype=float)
        # The initial states are in the units of the data, while the smoothing
        # parameters are between 0 and 1. The optimizer sees the data and the
        # states divided by a scale of the data, so that the fit does not
        # depend on the units of the data. The objective is the sum of the
        # squared errors, so a tenth of the scale of the data makes the default
        # tolerances of SciPy tight enough.
        scale = _data_scale(y) / 10
        units = np.ones(6 + m)
        units[3] = scale
        if trend != "mul":
            units[4] = scale
        if seasonal != "mul":
            units[6:] = scale
        scaled = params / units
        hw_args = HoltWintersArgs(
            sel.astype(np.int64),
            scaled,
            bounds,
            y / scale,
            m,
            self.nobs,
            restrict_trend=self._restrict_trend,
        )
        scaled = self._get_starting_values(
            scaled,
            start_params,
            use_brute,
            sel,
            hw_args,
            bounds,
            init_alpha,
            func,
        )
        if start_params is not None:
            scaled[sel] /= units[sel]

        # We always use [0, 1] for a, b and g and handle transform inside
        mod_bounds = [(0, 1)] * 3 + [
            tuple(None if value is None else value / unit for value in bound)
            for bound, unit in zip(orig_bounds[3:], units[3:], strict=True)
        ]
        relevant_bounds = [bnd for bnd, flag in zip(mod_bounds, sel, strict=True) if flag]
        bounds = np.array(relevant_bounds, dtype=float)
        lb, ub = bounds.T
        lb[np.isnan(lb)] = -np.inf
        ub[np.isnan(ub)] = np.inf
        hw_args.xi = sel.astype(np.int64)

        # Ensure strictly inbounds
        initial_p = self._enforce_bounds(scaled, sel, lb, ub)
        # Transform to unrestricted space
        scaled[sel] = initial_p
        scaled[:3] = to_unrestricted(
            scaled, sel, hw_args.bounds, self._restrict_trend
        )
        initial_p = scaled[sel]
        # Ensure parameters are transformed internally
        hw_args.transform = True
        # A multiplicative trend explodes at some trial points. The line search
        # of the optimizer stops at a sum of squares that is nan, and takes a
        # tiny step after a huge one, so use the log of a sum that is a large
        # multiple of that of the start and of the data. SLSQP takes a shorter
        # step after nan itself, and can stop at a limited value
        sum_squares = opt_wrapper(func)
        upper = None
        if str(method).upper() != "SLSQP":
            with _ignore_explosion():
                start = sum_squares(initial_p, hw_args)
            upper = float(hw_args.y @ hw_args.y)
            upper = 1e4 * (max(upper, start) if np.isfinite(start) else upper)
        obj = opt_wrapper(func, upper)
        if method in ("least_squares", "ls"):
            # Least squares uses a different format for bounds
            ls_bounds = lb, ub
            self._check_blocked_keywords(kwargs, ("args", "bounds"))
            res = least_squares(
                func, initial_p, bounds=ls_bounds, args=(hw_args,), **kwargs
            )
            success = res.success
        elif method in ("basinhopping", "bh"):
            # Take a deeper look in the local minimum we are in to find the
            # best solution to parameters, maybe hop around to try escape the
            # local minimum we may be in.
            minimizer_kwargs = {"args": (hw_args,), "bounds": relevant_bounds}
            kwargs = kwargs.copy()
            if "minimizer_kwargs" in kwargs:
                self._check_blocked_keywords(
                    kwargs["minimizer_kwargs"],
                    ("args", "bounds"),
                    name="kwargs['minimizer_kwargs']",
                )
                minimizer_kwargs.update(kwargs["minimizer_kwargs"])
                del kwargs["minimizer_kwargs"]
            default_kwargs = {
                "minimizer_kwargs": minimizer_kwargs,
                "stepsize": 0.01,
            }
            default_kwargs.update(kwargs)
            default_kwargs[BASINHOPPING_RNG] = _basinhopping_rng(
                default_kwargs.pop("seed", None), default_kwargs.pop("rng", None)
            )
            with _ignore_explosion():
                res = basinhopping(obj, initial_p, **default_kwargs)
            success = res.lowest_optimization_result.success
        else:
            self._check_blocked_keywords(kwargs, ("args", "bounds", "method"))
            with _ignore_explosion():
                res = minimize(
                    obj,
                    initial_p,
                    args=(hw_args,),
                    bounds=relevant_bounds,
                    method=method,
                    **kwargs,
                )
            success = res.success
        if method not in ("least_squares", "ls"):
            # The optimizer can report the value of its last trial point
            with _ignore_explosion():
                res.fun = sum_squares(res.x, hw_args)
        # finally transform to restricted space
        scaled[sel] = res.x
        scaled[:3] = to_restricted(scaled, sel, hw_args.bounds, self._restrict_trend)
        params[sel] = scaled[sel] * units[sel]
        res.x = params[sel]
        # The objective in the units of the data
        if method in ("least_squares", "ls"):
            res.fun = res.fun * scale
            res.cost = res.cost * scale**2
        else:
            res.fun = res.fun * scale**2

        if not success:
            from statsmodels.tools.sm_exceptions import ConvergenceWarning

            warnings.warn(
                "Optimization failed to converge. Check mle_retvals.",
                ConvergenceWarning,
                stacklevel=_stacklevel_outside_statsmodels(),
            )
        params[sel] = res.x

        data.unpack_parameters(params)
        data.params = params
        data.mask = sel
        data.mle_retvals = res

        return data

    def fit(
        self,
        smoothing_level=None,
        smoothing_trend=None,
        smoothing_seasonal=None,
        damping_trend=None,
        *,
        optimized=True,
        remove_bias=False,
        start_params=None,
        method=None,
        minimize_kwargs=None,
        use_brute=True,
    ):
        """
        Fit the model

        Parameters
        ----------
        smoothing_level : float, optional
            The alpha value of the simple exponential smoothing, if the value
            is set then this value will be used as the value.

            .. deprecated:: 0.16.0

               For a model without trend and seasonal components, a value
               between 1 and 2 is accepted with a FutureWarning. It will raise
               a ValueError in statsmodels 0.18.
        smoothing_trend : float, optional
            The beta value of the Holt's trend method, if the value is
            set then this value will be used as the value.
        smoothing_seasonal : float, optional
            The gamma value of the holt winters seasonal method, if the value
            is set then this value will be used as the value.
        damping_trend : float, optional
            The phi value of the damped method, if the value is
            set then this value will be used as the value.

            .. deprecated:: 0.16.0

               A `smoothing_trend`, `smoothing_seasonal` or `damping_trend`
               for a component that the model does not have is ignored, with
               a FutureWarning. It will raise a ValueError in 0.18.
        optimized : bool, optional
            Estimate model parameters by maximizing the log-likelihood.

            .. versionchanged:: 0.16.0

               If False, a ValueError is raised unless `smoothing_level`, and
               `smoothing_trend`, `smoothing_seasonal` and `damping_trend` if
               the model has these components, are given or fixed using
               ``fix_params``. A TypeError was raised previously.
        remove_bias : bool, optional
            Remove bias from forecast values and fitted values by enforcing
            that the average residual is equal to zero.
        start_params : array_like, optional
            Starting values to used when optimizing the fit.  If not provided,
            starting values are determined using a combination of grid search
            and reasonable values based on the initial values of the data. See
            the notes for the structure of the model parameters.
        method : str, optional
            The minimizer used. Valid options are "L-BFGS-B" (default),
            "TNC", "SLSQP", "Powell", "trust-constr", "basinhopping" (also
            "bh") and "least_squares" (also "ls"). basinhopping tries multiple
            starting values in an attempt to find a global minimizer in
            non-convex problems, and so is slower than the others.
        minimize_kwargs : dict, optional
            A dictionary of keyword arguments passed to SciPy's minimize
            function if method is one of "L-BFGS-B", "TNC",
            "SLSQP", "Powell", or "trust-constr", or SciPy's basinhopping
            or least_squares functions. The valid keywords are optimizer
            specific. Consult SciPy's documentation for the full set of
            options. basinhopping uses the global ``RandomState`` of NumPy
            unless `rng` or `seed` is given.
        use_brute : bool, optional
            Search for good starting values using a brute force (grid)
            optimizer. If False, a naive set of starting values is used.

        Returns
        -------
        HoltWintersResults
            See statsmodels.tsa.holtwinters.HoltWintersResults.

        Notes
        -----
        This is a full implementation of the holt winters exponential smoothing
        as per [1]_. This includes all the unstable methods as well as the
        stable methods.

        The parameters are ordered

        [alpha, beta, gamma, initial_level, initial_trend, phi]

        which are then followed by m seasonal values if the model contains
        a seasonal smoother. Any parameter not relevant for the model is
        omitted. For example, a model that has a level and a seasonal
        component, but no trend and is not damped, would have starting
        values

        [alpha, gamma, initial_level, s0, s1, ..., s<m-1>]

        where sj is the initial value for seasonal component j.

        The initial level, an additive initial trend and additive initial
        seasonals are in the units of the data, and the smoothing parameters
        are not. The optimizer minimizes the sum of squared errors of the data
        divided by a tenth of its standard deviation around a linear trend, so
        that the fit does not depend on the units of the data. Tolerances in
        `minimize_kwargs` apply to the divided data, as do the gradient and
        similar entries of ``mle_retvals``. `start_params` and the results,
        including ``mle_retvals.x`` and ``mle_retvals.fun``, are in the units
        of the data.

        .. versionchanged:: 0.16.0

           The data are divided by a scale before the optimization. Before,
           the estimates depended on the units of the data, and fits of data
           with large values often stopped far from the minimum.

        .. versionchanged:: 0.16.0

           The optimizer does not stop at parameters for which a multiplicative
           trend or season makes the sum of squared errors nan or huge, and
           ``mle_retvals.fun`` is the sum at the returned parameters.

        References
        ----------
        .. [1] Hyndman, Rob J., and George Athanasopoulos. Forecasting: principles
            and practice. OTexts, 2014.
        """
        # Variable renames to alpha,beta, etc as this helps with following the
        # mathematical notation in general
        alpha = float_like(smoothing_level, "smoothing_level", True)
        beta = float_like(smoothing_trend, "smoothing_trend", True)
        gamma = float_like(smoothing_seasonal, "smoothing_seasonal", True)
        phi = float_like(damping_trend, "damping_trend", True)
        optimized = bool_like(optimized, "optimized")
        remove_bias = bool_like(remove_bias, "remove_bias")
        use_brute = bool_like(use_brute, "use_brute")
        for name, value, used in (
            ("smoothing_trend", beta, self.has_trend),
            ("smoothing_seasonal", gamma, self.has_seasonal),
            ("damping_trend", phi, self.damped_trend),
        ):
            # A damping_trend of 1 does not damp, and so is not ignored
            unused = not (used or value is None or np.isnan(value))
            if unused and not (name == "damping_trend" and value == 1):
                warnings.warn(
                    f"{name} is ignored since the model does not have this "
                    "component. This is deprecated and will raise a ValueError "
                    "in statsmodels 0.18.",
                    FutureWarning,
                    stacklevel=_stacklevel_outside_statsmodels(),
                )
        for name, value in (
            ("smoothing_level", alpha),
            ("smoothing_trend", beta),
            ("smoothing_seasonal", gamma),
            ("damping_trend", phi),
        ):
            # nan is used as a placeholder for an unused component, and
            # zero values (no updating / full damping) are valid, tested
            # choices, so the admissible interval is [0, 1]
            if value is None or np.isnan(value):
                continue
            # Without trend and seasonal components, the recursion is stable
            # for a level below 2
            simple = not (self.has_trend or self.has_seasonal)
            if name == "smoothing_level" and simple and 1 < value < 2:
                warnings.warn(
                    "A smoothing_level above 1 is deprecated and will raise a "
                    "ValueError in statsmodels 0.18. It is used as given. Pass "
                    "a value in [0, 1].",
                    FutureWarning,
                    stacklevel=_stacklevel_outside_statsmodels(),
                )
            elif not 0 <= value <= 1:
                raise ValueError(f"{name} must be in [0, 1], got {value}")
        if not optimized:
            required = (
                ("smoothing_level", alpha, True),
                ("smoothing_trend", beta, self.has_trend),
                ("smoothing_seasonal", gamma, self.has_seasonal),
                ("damping_trend", phi, self.damped_trend),
            )
            missing = [
                name
                for name, value, needed in required
                if needed and value is None and name not in self._fixed_parameters
            ]
            if missing:
                raise ValueError(
                    f"{', '.join(missing)} must be given when optimized is "
                    "False, either as an argument of fit or using fix_params."
                )
        start_params = array_like(start_params, "start_params", optional=True)
        minimize_kwargs = dict_like(minimize_kwargs, "minimize_kwargs", optional=True)
        minimize_kwargs = {} if minimize_kwargs is None else minimize_kwargs
        supported_methods = ("basinhopping", "bh")
        supported_methods += ("least_squares", "ls")
        supported_methods += (
            "L-BFGS-B",
            "TNC",
            "SLSQP",
            "Powell",
            "trust-constr",
        )
        method = string_like(
            method,
            "method",
            options=supported_methods,
            lower=False,
            optional=True,
        )
        use_boxcox = False if self._use_boxcox is None else self._use_boxcox

        data = self._data
        damped = self.damped_trend
        phi = phi if damped else 1.0
        if self._use_boxcox is not None:
            if use_boxcox == "log":
                lamda = 0.0
                y = boxcox(data, lamda)
            elif isinstance(use_boxcox, float):
                lamda = use_boxcox
                y = boxcox(data, lamda)
            elif use_boxcox:
                y, lamda = boxcox(data)
                # use_boxcox = lamda
            else:
                y = data.squeeze()
        else:
            y = self._y

        self._y = y
        res = _OptConfig()
        res.alpha = alpha
        res.beta = beta
        res.phi = phi
        res.gamma = gamma
        res.level = None
        res.trend = None
        res.seasonal = None
        res.y = y
        res.params = start_params
        res.mle_retvals = res.mask = None
        method = "L-BFGS-B" if method is None else method
        if optimized:
            res = self._optimize_parameters(res, use_brute, method, minimize_kwargs)
        else:
            l0, b0, s0 = self.initial_values()
            res.level = l0
            res.trend = b0
            res.seasonal = s0
            if self._fixed_parameters:
                fp = self._fixed_parameters
                res.alpha = fp.get("smoothing_level", res.alpha)
                res.beta = fp.get("smoothing_trend", res.beta)
                res.gamma = fp.get("smoothing_seasonal", res.gamma)
                res.phi = fp.get("damping_trend", res.phi)
                res.level = fp.get("initial_level", res.level)
                res.trend = fp.get("initial_trend", res.trend)
                res.seasonal = fp.get("initial_seasonal", res.seasonal)
                res.seasonal = [
                    fp.get(f"initial_seasonal.{i}", res.seasonal[i])
                    for i in range(self.seasonal_periods)
                ]

        hwfit = self._predict(
            h=0,
            smoothing_level=res.alpha,
            smoothing_trend=res.beta,
            smoothing_seasonal=res.gamma,
            damping_trend=res.phi,
            initial_level=res.level,
            initial_trend=res.trend,
            initial_seasons=res.seasonal,
            use_boxcox=use_boxcox,
            remove_bias=remove_bias,
            is_optimized=res.mask,
        )
        hwfit._results.mle_retvals = res.mle_retvals
        return hwfit

    @_returns_python_scalars
    def initial_values(self, initial_level=None, initial_trend=None, force=False):
        """
        Compute initial values used in the exponential smoothing recursions

        Parameters
        ----------
        initial_level : float, optional
            The initial value used for the level component. Only used if
            `force` is True.
        initial_trend : float, optional
            The initial value used for the trend component. Only used if
            `force` is True.
        force : bool, optional
            Compute the initial values from the data as described in the
            notes, ignoring the initial values of the model. If False, the
            default, the initial values of the model are returned; they are
            the starting values if the initial values are estimated.

        Returns
        -------
        initial_level : float
            The initial value used for the level component.
        initial_trend : float or None
            The initial value used for the trend component, or None if the
            model has no trend.
        initial_seasons : ndarray, list of float or None
            The initial values used for the seasonal components. If `force`
            is True, a list that is empty if the model has no seasonal
            component. Otherwise an ndarray, or None if the model has no
            seasonal component.

        Notes
        -----
        Convenience function the exposes the values used to initialize the
        recursions. When optimizing parameters these are used as starting
        values.

        Method used to compute the initial value depends on when components
        are included in the model.  In a simple exponential smoothing model
        without trend or a seasonal components, the initial value is set to the
        first observation. When a trend is added, the trend is initialized
        either using y[1]/y[0], if multiplicative, or y[1]-y[0]. When the
        seasonal component is added the initialization adapts to account for
        the modified structure.
        """
        force = bool_like(force, "force")
        if not force:
            return (
                self._initial_level,
                self._initial_trend,
                self._initial_seasonal,
            )
        y = self._y
        trend = self.trend
        seasonal = self.seasonal
        has_seasonal = self.has_seasonal
        has_trend = self.has_trend
        m = self.seasonal_periods
        l0 = initial_level
        b0 = initial_trend
        if has_seasonal:
            l0 = y[np.arange(self.nobs) % m == 0].mean() if l0 is None else l0
            if b0 is None and has_trend:
                # TODO: Fix for short m
                lead, lag = y[m : m + m], y[:m]
                if trend == "mul":
                    b0 = np.exp((np.log(lead.mean()) - np.log(lag.mean())) / m)
                else:
                    b0 = ((lead - lag) / m).mean()
            s0 = list(y[:m] / l0) if seasonal == "mul" else list(y[:m] - l0)
        elif has_trend:
            l0 = y[0] if l0 is None else l0
            if b0 is None:
                b0 = y[1] / y[0] if trend == "mul" else y[1] - y[0]
            s0 = []
        else:
            if l0 is None:
                l0 = y[0]
            b0 = None
            s0 = []

        return l0, b0, s0

    def _predict(
        self,
        h=None,
        smoothing_level=None,
        smoothing_trend=None,
        smoothing_seasonal=None,
        initial_level=None,
        initial_trend=None,
        damping_trend=None,
        initial_seasons=None,
        use_boxcox=None,
        lamda=None,
        remove_bias=None,
        is_optimized=None,
    ):
        """
        Helper prediction function

        Parameters
        ----------
        h : int, optional
            The number of time steps to forecast ahead.
        smoothing_level : float, optional
            The alpha value of the simple exponential smoothing.
        smoothing_trend : float, optional
            The beta value of the Holt's trend method.
        smoothing_seasonal : float, optional
            The gamma value of the holt winters seasonal method.
        initial_level : float, optional
            The initial value used for the level component.
        initial_trend : float, optional
            The initial value used for the trend component.
        damping_trend : float, optional
            The phi value of the damped method.
        initial_seasons : array_like, optional
            The initial values used for the seasonal components.
        use_boxcox : {True, False, 'log', float}, optional
            Should the Box-Cox transform be applied to the data first? If
            'log' then apply the log. If float then use the value as lambda.
        lamda : float, optional
            The Box-Cox transformation parameter to use if `use_boxcox` is
            a float.
        remove_bias : bool, optional
            Remove bias from forecast values and fitted values by enforcing
            that the average residual is equal to zero.
        is_optimized : ndarray, optional
            Boolean array indicating which parameters were optimized.
        """
        # Variable renames to alpha, beta, etc as this helps with following the
        # mathematical notation in general
        alpha = smoothing_level
        beta = smoothing_trend
        gamma = smoothing_seasonal
        phi = damping_trend

        # Start in sample and out of sample predictions
        data = self.endog
        damped = self.damped_trend
        has_seasonal = self.has_seasonal
        has_trend = self.has_trend
        trend = self.trend
        seasonal = self.seasonal
        m = self.seasonal_periods
        phi = phi if damped else 1.0
        if use_boxcox == "log":
            lamda = 0.0
            y = boxcox(data, 0.0)
        elif isinstance(use_boxcox, float):
            lamda = use_boxcox
            y = boxcox(data, lamda)
        elif use_boxcox:
            y, lamda = boxcox(data)
        else:
            lamda = None
            y = data.squeeze()
            if np.ndim(y) != 1:
                raise NotImplementedError("Only 1 dimensional data supported")
        y_alpha = np.zeros((self.nobs,))
        y_gamma = np.zeros((self.nobs,))
        alphac = 1 - alpha
        y_alpha[:] = alpha * y
        betac = 1 - beta if beta is not None else 0
        gammac = 1 - gamma if gamma is not None else 0
        if has_seasonal:
            y_gamma[:] = gamma * y
        lvls = np.zeros((self.nobs + h + 1,))
        b = np.zeros((self.nobs + h + 1,))
        s = np.zeros((self.nobs + h + m + 1,))
        lvls[0] = initial_level
        b[0] = initial_trend
        # b[0] is overwritten with its damped value below, so keep b0
        initial_b = b[0]
        s[:m] = initial_seasons
        phi_h = (
            np.cumsum(np.repeat(phi, h + 1) ** np.arange(1, h + 1 + 1))
            if damped
            else np.arange(1, h + 1 + 1)
        )
        trended = {"mul": np.multiply, "add": np.add, None: lambda lvl, b: lvl}[trend]
        detrend = {"mul": np.divide, "add": np.subtract, None: lambda lvl, b: 0}[trend]
        dampen = {"mul": np.power, "add": np.multiply, None: lambda b, phi: 0}[trend]
        nobs = self.nobs
        if seasonal == "mul":
            for i in range(1, nobs + 1):
                lvls[i] = y_alpha[i - 1] / s[i - 1] + (
                    alphac * trended(lvls[i - 1], dampen(b[i - 1], phi))
                )
                if has_trend:
                    b[i] = (beta * detrend(lvls[i], lvls[i - 1])) + (
                        betac * dampen(b[i - 1], phi)
                    )
                s[i + m - 1] = y_gamma[i - 1] / trended(
                    lvls[i - 1], dampen(b[i - 1], phi)
                ) + (gammac * s[i - 1])
            _trend = b[1 : nobs + 1].copy()
            season = s[m : nobs + m].copy()
            lvls[nobs:] = lvls[nobs]
            if has_trend:
                b[:nobs] = dampen(b[:nobs], phi)
                b[nobs:] = dampen(b[nobs], phi_h)
            trend = trended(lvls, b)
            s[nobs + m :] = [s[nobs + j % m] for j in range(h + 1)]
            fitted = trend * s[:-m]
        elif seasonal == "add":
            for i in range(1, nobs + 1):
                lvls[i] = (
                    y_alpha[i - 1]
                    - (alpha * s[i - 1])
                    + (alphac * trended(lvls[i - 1], dampen(b[i - 1], phi)))
                )
                if has_trend:
                    b[i] = (beta * detrend(lvls[i], lvls[i - 1])) + (
                        betac * dampen(b[i - 1], phi)
                    )
                s[i + m - 1] = (
                    y_gamma[i - 1]
                    - (gamma * trended(lvls[i - 1], dampen(b[i - 1], phi)))
                    + (gammac * s[i - 1])
                )
            _trend = b[1 : nobs + 1].copy()
            season = s[m : nobs + m].copy()
            lvls[nobs:] = lvls[nobs]
            if has_trend:
                b[:nobs] = dampen(b[:nobs], phi)
                b[nobs:] = dampen(b[nobs], phi_h)
            trend = trended(lvls, b)
            s[nobs + m :] = [s[nobs + j % m] for j in range(h + 1)]
            fitted = trend + s[:-m]
        else:
            for i in range(1, nobs + 1):
                lvls[i] = y_alpha[i - 1] + (
                    alphac * trended(lvls[i - 1], dampen(b[i - 1], phi))
                )
                if has_trend:
                    b[i] = (beta * detrend(lvls[i], lvls[i - 1])) + (
                        betac * dampen(b[i - 1], phi)
                    )
            _trend = b[1 : nobs + 1].copy()
            season = s[m : nobs + m].copy()
            lvls[nobs:] = lvls[nobs]
            if has_trend:
                b[:nobs] = dampen(b[:nobs], phi)
                b[nobs:] = dampen(b[nobs], phi_h)
            trend = trended(lvls, b)
            fitted = trend
        level = lvls[1 : nobs + 1].copy()
        if use_boxcox or use_boxcox == "log" or isinstance(use_boxcox, float):
            fitted = inv_boxcox(fitted, lamda)
        err = fitted[: -h - 1] - data
        sse = err.T @ err
        # (s0 + gamma) + (b0 + beta) + (l0 + alpha) + phi
        k = m * has_seasonal + 2 * has_trend + 2 + 1 * damped
        aic = self.nobs * np.log(sse / self.nobs) + k * 2
        # The small sample correction also counts the error variance
        dof_eff = self.nobs - k - 2
        if dof_eff > 0:
            aicc_penalty = (2 * (k + 1) * (k + 2)) / dof_eff
        else:
            aicc_penalty = np.inf
        aicc = aic + aicc_penalty
        bic = self.nobs * np.log(sse / self.nobs) + k * np.log(self.nobs)
        resid = data - fitted[: -h - 1]
        if remove_bias:
            fitted += resid.mean()
        params = {
            "smoothing_level": alpha,
            "smoothing_trend": beta,
            "smoothing_seasonal": gamma,
            "damping_trend": phi if damped else np.nan,
            "initial_level": lvls[0],
            "initial_trend": initial_b,
            "initial_seasons": s[:m],
            "use_boxcox": use_boxcox,
            "lamda": lamda,
            "remove_bias": remove_bias,
        }
        self.params = {
            key: value.item() if isinstance(value, np.generic) else value
            for key, value in params.items()
        }

        # Format parameters into a DataFrame
        codes = ["alpha", "beta", "gamma", "l.0", "b.0", "phi"]
        codes += [f"s.{i}" for i in range(m)]
        idx = [
            "smoothing_level",
            "smoothing_trend",
            "smoothing_seasonal",
            "initial_level",
            "initial_trend",
            "damping_trend",
        ]
        idx += [f"initial_seasons.{i}" for i in range(m)]

        formatted = [alpha, beta, gamma, lvls[0], initial_b, phi]
        formatted += s[:m].tolist()
        formatted = [np.nan if v is None else v for v in formatted]
        formatted = np.array(formatted)
        if is_optimized is None:
            optimized = np.zeros(len(codes), dtype=bool)
        else:
            optimized = is_optimized.astype(bool)
        included = [True, has_trend, has_seasonal, True, has_trend, damped]
        included += [True] * m
        formatted = pd.DataFrame(
            [[c, f, o] for c, f, o in zip(codes, formatted, optimized, strict=True)],
            columns=["name", "param", "optimized"],
            index=idx,
        )
        formatted = formatted.loc[included]

        hwfit = HoltWintersResults(
            self,
            self.params,
            fittedfcast=fitted,
            fittedvalues=fitted[: -h - 1],
            fcastvalues=fitted[-h - 1 :],
            sse=float(sse),
            level=level,
            trend=_trend,
            season=season,
            aic=float(aic),
            bic=float(bic),
            aicc=float(aicc),
            resid=resid,
            k=k,
            params_formatted=formatted,
            optimized=optimized,
        )
        return HoltWintersResultsWrapper(hwfit)


class SimpleExpSmoothing(ExponentialSmoothing):
    """
    Simple Exponential Smoothing

    Parameters
    ----------
    endog : array_like
        The time series to model.
    initialization_method : {"estimated", "heuristic", "legacy-heuristic", "known"}, optional
        Method used to initialize the recursions:

        * "estimated" estimates the initial level together with the
          smoothing parameter, starting from the "heuristic" value, or from
          a simpler one if there are fewer than 10 observations.
        * "heuristic" computes the initial level from the data with a
          heuristic and holds it fixed.
        * "legacy-heuristic" holds it fixed at the value that statsmodels
          0.11 and earlier used.
        * "known" uses `initial_level`, which must then be given.

        Default is "estimated".
    initial_level : float, optional
        The initial level component. Required if the initialization method
        is "known"; setting it with any other method raises a ValueError.
        To fix the initial level and estimate the smoothing parameter, use
        ``initialization_method="estimated"`` and :meth:`fix_params`.

    See Also
    --------
    ExponentialSmoothing
        Exponential smoothing with trend and seasonal components.
    Holt
        Exponential smoothing with a trend component.

    Notes
    -----
    This is a full implementation of the simple exponential smoothing as
    per [1]_.  `SimpleExpSmoothing` is a restricted version of
    :class:`ExponentialSmoothing`.

    See the notebook `Exponential Smoothing
    <../examples/notebooks/generated/exponential_smoothing.html>`__
    for an overview.

    References
    ----------
    .. [1] Hyndman, Rob J., and George Athanasopoulos. Forecasting: principles
        and practice. OTexts, 2014.
    """

    def __init__(
        self,
        endog,
        initialization_method="estimated",
        initial_level=None,
    ):
        super().__init__(
            endog,
            initialization_method=initialization_method,
            initial_level=initial_level,
        )

    def fit(
        self,
        smoothing_level=None,
        *,
        optimized=True,
        start_params=None,
        use_brute=True,
        remove_bias=False,
        method=None,
        minimize_kwargs=None,
    ):
        """
        Fit the model

        Parameters
        ----------
        smoothing_level : float, optional
            The smoothing_level value of the simple exponential smoothing, if
            the value is set then this value will be used as the value.

            .. deprecated:: 0.16.0

               A value between 1 and 2 is accepted with a FutureWarning. It
               will raise a ValueError in statsmodels 0.18.
        optimized : bool, optional
            Estimate model parameters by maximizing the log-likelihood.
        start_params : array_like, optional
            Starting values to used when optimizing the fit.  If not provided,
            starting values are determined using a combination of grid search
            and reasonable values based on the initial values of the data.
        use_brute : bool, optional
            Search for good starting values using a brute force (grid)
            optimizer. If False, a naive set of starting values is used.
        remove_bias : bool, optional
            Remove bias from forecast values and fitted values by enforcing
            that the average residual is equal to zero.
        method : str, optional
            The minimizer used. Valid options are "L-BFGS-B" (default), "TNC",
            "SLSQP", "Powell", "trust-constr", "basinhopping" (also "bh") and
            "least_squares" (also "ls"). basinhopping tries multiple starting
            values in an attempt to find a global minimizer in non-convex
            problems, and so is slower than the others.
        minimize_kwargs : dict, optional
            A dictionary of keyword arguments passed to SciPy's minimize
            function if method is one of "L-BFGS-B" (default), "TNC",
            "SLSQP", "Powell", or "trust-constr", or SciPy's basinhopping
            or least_squares. The valid keywords are optimizer specific.
            Consult SciPy's documentation for the full set of options.
            basinhopping uses the global ``RandomState`` of NumPy unless `rng`
            or `seed` is given.

        Returns
        -------
        HoltWintersResults
            See statsmodels.tsa.holtwinters.HoltWintersResults.

        Notes
        -----
        This is a full implementation of the simple exponential smoothing as
        per [1]_.

        References
        ----------
        .. [1] Hyndman, Rob J., and George Athanasopoulos. Forecasting: principles
            and practice. OTexts, 2014.
        """
        return super().fit(
            smoothing_level=smoothing_level,
            optimized=optimized,
            start_params=start_params,
            use_brute=use_brute,
            remove_bias=remove_bias,
            method=method,
            minimize_kwargs=minimize_kwargs,
        )


class Holt(ExponentialSmoothing):
    """
    Holt's Exponential Smoothing

    Parameters
    ----------
    endog : array_like
        The time series to model.
    exponential : bool, optional
        Type of trend component: multiplicative if True, additive if False
        (the default).
    damped_trend : bool, optional
        Should the trend component be damped.
    initialization_method : {"estimated", "heuristic", "legacy-heuristic", "known"}, optional
        Method used to initialize the recursions:

        * "estimated" estimates the initial values together with the other
          parameters, starting from the "heuristic" values, or from simpler
          ones if there are fewer than 10 observations.
        * "heuristic" computes the initial values from the data with a
          heuristic and holds them fixed.
        * "legacy-heuristic" holds them fixed at the values that statsmodels
          0.11 and earlier used.
        * "known" uses `initial_level` and `initial_trend`, which must then
          be given.

        Default is "estimated".

        .. versionchanged:: 0.16.0

           The "heuristic" values of an exponential trend changed, which no
           longer gives a negative level for positive data. This changes
           "heuristic" fits and the start values of "estimated" ones.
    initial_level : float, optional
        The initial level component. Required if the initialization method
        is "known"; setting it with any other method raises a ValueError.
        To fix some initial values and estimate the others, use
        ``initialization_method="estimated"`` and :meth:`fix_params`.
    initial_trend : float, optional
        The initial trend component. Required if the initialization method
        is "known"; setting it with any other method raises a ValueError.
        To fix some initial values and estimate the others, use
        ``initialization_method="estimated"`` and :meth:`fix_params`.
    restrict_trend : bool, optional
        Should ``smoothing_trend`` be at most ``smoothing_level``. If False,
        ``smoothing_trend`` can be any value between 0 and 1. Default is
        True. See the Notes of :class:`ExponentialSmoothing`.

        .. versionadded:: 0.16.0

    See Also
    --------
    ExponentialSmoothing
        Exponential smoothing with trend and seasonal components.
    SimpleExpSmoothing
        Basic exponential smoothing with only a level component.

    Notes
    -----
    This is a full implementation of the Holt's exponential smoothing as
    per [1]_. `Holt` is a restricted version of :class:`ExponentialSmoothing`.

    See the notebook `Exponential Smoothing
    <../examples/notebooks/generated/exponential_smoothing.html>`__
    for an overview.

    References
    ----------
    .. [1] Hyndman, Rob J., and George Athanasopoulos. Forecasting: principles
        and practice. OTexts, 2014.
    """

    def __init__(
        self,
        endog,
        exponential=False,
        damped_trend=False,
        initialization_method="estimated",
        initial_level=None,
        initial_trend=None,
        *,
        restrict_trend=True,
    ):
        trend = "mul" if bool_like(exponential, "exponential") else "add"
        super().__init__(
            endog,
            trend=trend,
            damped_trend=damped_trend,
            initialization_method=initialization_method,
            initial_level=initial_level,
            initial_trend=initial_trend,
            restrict_trend=restrict_trend,
        )

    def fit(
        self,
        smoothing_level=None,
        smoothing_trend=None,
        *,
        damping_trend=None,
        optimized=True,
        start_params=None,
        use_brute=True,
        remove_bias=False,
        method=None,
        minimize_kwargs=None,
    ):
        """
        Fit the model

        Parameters
        ----------
        smoothing_level : float, optional
            The alpha value of the simple exponential smoothing, if the value
            is set then this value will be used as the value.
        smoothing_trend : float, optional
            The beta value of the Holt's trend method, if the value is
            set then this value will be used as the value.
        damping_trend : float, optional
            The phi value of the damped method, if the value is
            set then this value will be used as the value.
        optimized : bool, optional
            Estimate model parameters by maximizing the log-likelihood.
        start_params : array_like, optional
            Starting values to used when optimizing the fit.  If not provided,
            starting values are determined using a combination of grid search
            and reasonable values based on the initial values of the data.
        use_brute : bool, optional
            Search for good starting values using a brute force (grid)
            optimizer. If False, a naive set of starting values is used.
        remove_bias : bool, optional
            Remove bias from forecast values and fitted values by enforcing
            that the average residual is equal to zero.
        method : str, optional
            The minimizer used. Valid options are "L-BFGS-B" (default), "TNC",
            "SLSQP", "Powell", "trust-constr", "basinhopping" (also "bh") and
            "least_squares" (also "ls"). basinhopping tries multiple starting
            values in an attempt to find a global minimizer in non-convex
            problems, and so is slower than the others.
        minimize_kwargs : dict, optional
            A dictionary of keyword arguments passed to SciPy's minimize
            function if method is one of "L-BFGS-B" (default), "TNC",
            "SLSQP", "Powell", or "trust-constr", or SciPy's basinhopping
            or least_squares. The valid keywords are optimizer specific.
            Consult SciPy's documentation for the full set of options.
            basinhopping uses the global ``RandomState`` of NumPy unless `rng`
            or `seed` is given.

        Returns
        -------
        HoltWintersResults
            See statsmodels.tsa.holtwinters.HoltWintersResults.

        Notes
        -----
        This is a full implementation of the Holt's exponential smoothing as
        per [1]_.

        References
        ----------
        .. [1] Hyndman, Rob J., and George Athanasopoulos. Forecasting: principles
            and practice. OTexts, 2014.
        """
        return super().fit(
            smoothing_level=smoothing_level,
            smoothing_trend=smoothing_trend,
            damping_trend=damping_trend,
            optimized=optimized,
            start_params=start_params,
            use_brute=use_brute,
            remove_bias=remove_bias,
            method=method,
            minimize_kwargs=minimize_kwargs,
        )
