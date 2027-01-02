r"""
ETS models for time series analysis

The ETS models are a family of time series models. They can be seen as a
generalization of simple exponential smoothing to time series that contain
trends and seasonalities. Additionally, they have an underlying state space
model.

An ETS model is specified by an error type (E; additive or multiplicative), a
trend type (T; additive or multiplicative, both damped or undamped, or none),
and a seasonality type (S; additive or multiplicative or none).
The following gives a very short summary, a more thorough introduction can be
found in [1]_.

Denote with :math:`\circ_b` the trend operation (addition or
multiplication), with :math:`\circ_d` the operation linking trend and dampening
factor :math:`\phi` (multiplication if trend is additive, power if trend is
multiplicative), and with :math:`\circ_s` the seasonality operation (addition
or multiplication).
Furthermore, let :math:`\ominus` be the respective inverse operation
(subtraction or division).

With this, it is possible to formulate the ETS models as a forecast equation
and 3 smoothing equations. The former is used to forecast observations, the
latter are used to update the internal state.

.. math::

    \hat{y}_{t|t-1} &= (l_{t-1} \circ_b (b_{t-1}\circ_d \phi))\circ_s s_{t-m}\\
    l_{t} &= \alpha (y_{t} \ominus_s s_{t-m})
             + (1 - \alpha) (l_{t-1} \circ_b (b_{t-1} \circ_d \phi))\\
    b_{t} &= \beta/\alpha (l_{t} \ominus_b l_{t-1})
             + (1 - \beta/\alpha) b_{t-1}\\
    s_{t} &= \gamma (y_t \ominus_s (l_{t-1} \circ_b (b_{t-1}\circ_d\phi))
             + (1 - \gamma) s_{t-m}

The notation here follows [1]_; :math:`l_t` denotes the level at time
:math:`t`, `b_t` the trend, and `s_t` the seasonal component. :math:`m` is the
number of seasonal periods, and :math:`\phi` a trend damping factor.
The parameters :math:`\alpha, \beta, \gamma` are the smoothing parameters,
which are called ``smoothing_level``, ``smoothing_trend``, and
``smoothing_seasonal``, respectively.

Note that the formulation above as forecast and smoothing equation does not
distinguish different error models -- it is the same for additive and
multiplicative errors. But the different error models lead to different
likelihood models, and therefore will lead to different fit results.

The error models specify how the true values :math:`y_t` are updated. In the
additive error model,

.. math::

    y_t = \hat{y}_{t|t-1} + e_t,

in the multiplicative error model,

.. math::

    y_t = \hat{y}_{t|t-1}\cdot (1 + e_t).

Using these error models, it is possible to formulate state space equations for
the ETS models:

.. math::

   y_t &= Y_t + \eta \cdot e_t\\
   l_t &= L_t + \alpha \cdot (M_e \cdot L_t + \kappa_l) \cdot e_t\\
   b_t &= B_t + \beta \cdot (M_e \cdot B_t + \kappa_b) \cdot e_t\\
   s_t &= S_t + \gamma \cdot (M_e \cdot S_t+\kappa_s)\cdot e_t\\

with

.. math::

   B_t &= b_{t-1} \circ_d \phi\\
   L_t &= l_{t-1} \circ_b B_t\\
   S_t &= s_{t-m}\\
   Y_t &= L_t \circ_s S_t,

and

.. math::

   \eta &= \begin{cases}
               Y_t\quad\text{if error is multiplicative}\\
               1\quad\text{else}
           \end{cases}\\
   M_e &= \begin{cases}
               1\quad\text{if error is multiplicative}\\
               0\quad\text{else}
           \end{cases}\\

and, when using the additive error model,

.. math::

   \kappa_l &= \begin{cases}
               \frac{1}{S_t}\quad
               \text{if seasonality is multiplicative}\\
               1\quad\text{else}
           \end{cases}\\
   \kappa_b &= \begin{cases}
               \frac{\kappa_l}{l_{t-1}}\quad
               \text{if trend is multiplicative}\\
               \kappa_l\quad\text{else}
           \end{cases}\\
   \kappa_s &= \begin{cases}
               \frac{1}{L_t}\quad\text{if seasonality is multiplicative}\\
               1\quad\text{else}
           \end{cases}

When using the multiplicative error model

.. math::

   \kappa_l &= \begin{cases}
               0\quad
               \text{if seasonality is multiplicative}\\
               S_t\quad\text{else}
           \end{cases}\\
   \kappa_b &= \begin{cases}
               \frac{\kappa_l}{l_{t-1}}\quad
               \text{if trend is multiplicative}\\
               \kappa_l + l_{t-1}\quad\text{else}
           \end{cases}\\
   \kappa_s &= \begin{cases}
               0\quad\text{if seasonality is multiplicative}\\
               L_t\quad\text{else}
           \end{cases}

When fitting an ETS model, the parameters :math:`\alpha, \beta, \gamma, \phi`
and the initial states :math:`l_{-1}, b_{-1}, s_{-1}, \ldots, s_{-m}` are
selected as maximizers of log likelihood.

References
----------
.. [1] Hyndman, R.J., & Athanasopoulos, G. (2019) *Forecasting:
   principles and practice*, 3rd edition, OTexts: Melbourne,
   Australia. OTexts.com/fpp3. Accessed on April 19th 2020.
"""

from statsmodels.compat.pandas import deprecate_kwarg

from collections import OrderedDict
import contextlib
import datetime as dt
import functools
import warnings

import numpy as np
import pandas as pd
from scipy import special
from scipy.stats import norm, rv_continuous, rv_discrete
from scipy.stats.distributions import rv_frozen

from statsmodels.base.covtype import _stacklevel_outside_statsmodels, descriptions
import statsmodels.base.wrapper as wrap
from statsmodels.iolib.summary import forg
from statsmodels.iolib.table import SimpleTable
from statsmodels.iolib.tableformatting import fmt_params
from statsmodels.tools._decorators import cache_readonly
from statsmodels.tools._validation import (
    array_like,
    bool_like,
    int_like,
    is_bool_like,
    is_int_like,
    string_like,
)
from statsmodels.tools.docstring_helpers import Appender
from statsmodels.tools.numdiff import approx_fprime, approx_hess
from statsmodels.tools.rng_qrng import check_random_state
from statsmodels.tools.sm_exceptions import (
    ConvergenceWarning,
    HessianInversionWarning,
)
from statsmodels.tools.tools import Bunch, _pinv_extended_scaled
import statsmodels.tsa.base.tsa_model as tsbase
from statsmodels.tsa.exponential_smoothing import base
import statsmodels.tsa.exponential_smoothing._ets_smooth as smooth
from statsmodels.tsa.exponential_smoothing.initialization import (
    _data_scale,
    _initialization_heuristic,
    _initialization_simple,
    _second_start_heuristic,
)
from statsmodels.tsa.statespace.tools import (
    _COV_NOT_PSD_MESSAGE,
    _cov_params_not_psd,
)
from statsmodels.tsa.tsatools import freq_to_period

# Implementation details:

# * The smoothing equations are implemented only for models having all
#   components (trend, dampening, seasonality). When using other models, the
#   respective parameters (smoothing and initial parameters) are set to values
#   that lead to the reduced model (often zero).
#   The internal model is needed for smoothing (called from fit and loglike),
#   forecasts, and simulations.
# * Somewhat related to above: There are 2 sets of parameters: model/external
#   params, and internal params.
#   - model params are all parameters necessary for a model, and are for
#     example passed as argument to the likelihood function or as start_params
#     to fit
#   - internal params are what is used internally in the smoothing equations
# * Regarding fitting, bounds, fixing parameters, and internal parameters, the
#   overall workflow is the following:
#   - get start parameters in the form of external parameters (includes fixed
#     parameters)
#   - transform external parameters to internal parameters, bounding all that
#     are missing -> now we have some missing parameters, but potentially also
#     some user-specified bounds
#   - set bounds for fixed parameters
#   - make sure that starting parameters are within bounds
#   - set up the constraint bounds and function
# * Since the traditional bounds are nonlinear for beta and gamma, if no bounds
#   are given, we internally use beta_star and gamma_star for fitting
# * When estimating initial level and initial seasonal values, one of them has
#   to be removed in order to have a well posed problem. As in Hyndman et al.
#   (2008) and R's forecast::ets, the initial seasonals are normalized to sum
#   to 0 (additive) or to m (multiplicative) over the first season: the first
#   m - 1 initial seasonals are estimated and the last one (s[-m], the one
#   used for the first observation) is computed from them in every likelihood
#   evaluation. The model parameter vector still contains all m initial
#   seasonals.
#   For multiplicative seasonality, and for additive seasonality with an
#   additive or no trend, this is only an identification: multiplying the
#   level (and an additive trend) by a constant and dividing all seasonals by
#   it, or adding a constant to the level and subtracting it from all
#   additive seasonals, does not change the model. For additive seasonality
#   with a multiplicative trend (forecast l * b + s) a constant cannot be
#   moved between the level and the seasonals, so the sum-zero constraint is
#   a restriction of the model, as it is in R.
#   The heuristic and the simple start values (used for short series)
#   already satisfy this normalization, so they are used as they are. The
#   covariance of the parameters is computed for the m - 1 free initial
#   seasonals and mapped back to all m.


_FIT_METHODS = (
    "lbfgs",
    "newton",
    "nm",
    "bfgs",
    "powell",
    "cg",
    "ncg",
    "basinhopping",
    "minimize",
)


class _BoxTransform:
    """
    Smooth bijection from R^k onto the box defined by the parameter bounds

    The admissible set of the free parameters of an ETS model is a box in the
    coordinates used by `ETSModel.fit` (smoothing parameters, with beta and
    gamma replaced by beta/alpha and gamma/(1-alpha) unless the user bounds
    them, damping parameter and initial states). Solvers other than L-BFGS-B
    do not take bounds, so they optimize over unconstrained values `z` and
    the model is evaluated at ``x = forward(z)``.

    A coordinate with two finite bounds uses a scaled logistic function. A
    coordinate with only a lower (upper) bound uses the bound plus (minus) a
    softplus function, and a coordinate without bounds is not changed.

    Parameters
    ----------
    bounds : sequence of tuple
        The (lower, upper) bounds of each coordinate. A bound is infinite if
        the coordinate has none on that side.
    """

    # z is infinite at a bound, and the logistic function is flat near it, so
    # that a solver cannot move away from a start value close to a bound (the
    # default start values of the smoothing parameters and phi are). The start
    # values of a coordinate with two bounds are moved at least this fraction
    # of the interval from them. The distance from the only bound of the
    # other coordinates is at least ``_margin_one_sided``.
    _margin = 0.1
    _margin_one_sided = 1e-8

    def __init__(self, bounds):
        bounds = np.asarray(bounds, dtype=float).reshape(-1, 2)
        self.lb = bounds[:, 0]
        self.ub = bounds[:, 1]
        finite_lb = np.isfinite(self.lb)
        finite_ub = np.isfinite(self.ub)
        self._both = finite_lb & finite_ub
        self._lower = finite_lb & ~finite_ub
        self._upper = ~finite_lb & finite_ub

    def forward(self, z):
        """Map unconstrained values to the box"""
        z = np.asarray(z, dtype=float)
        x = z.copy()
        both = self._both
        lb, ub = self.lb[both], self.ub[both]
        x[both] = np.clip(lb + (ub - lb) * special.expit(z[both]), lb, ub)
        lower = self._lower
        x[lower] = self.lb[lower] + np.logaddexp(0.0, z[lower])
        upper = self._upper
        x[upper] = self.ub[upper] - np.logaddexp(0.0, z[upper])
        return x

    def inverse(self, x):
        """Map values in the box to unconstrained values"""
        x = np.asarray(x, dtype=float)
        z = x.copy()
        eps = self._margin
        both = self._both
        lb, ub = self.lb[both], self.ub[both]
        u = np.clip((x[both] - lb) / (ub - lb), eps, 1 - eps)
        z[both] = special.logit(u)
        # the inverse of the softplus function, log(exp(d) - 1)
        lower = self._lower
        d = np.maximum(x[lower] - self.lb[lower], self._margin_one_sided)
        z[lower] = d + np.log(-np.expm1(-d))
        upper = self._upper
        d = np.maximum(self.ub[upper] - x[upper], self._margin_one_sided)
        z[upper] = d + np.log(-np.expm1(-d))
        return z


class ETSModel(base.StateSpaceMLEModel):
    r"""
    ETS models

    Parameters
    ----------
    endog : array_like
        The observed time-series process :math:`y`. A single column, an
        (nobs, 1) array or a one-column DataFrame, is used as the series.

        .. versionchanged:: 0.16.0

           A single column is accepted. It used to raise a ValueError.
    error : {"add", "additive", "mul", "multiplicative"}, optional
        The error model. "add" (default) or "mul". "additive" and
        "multiplicative" are accepted as aliases for "add" and "mul".
    trend : {"add", "additive", "mul", "multiplicative"} or None, optional
        The trend component model. "add", "mul", or None (default).
        "additive" and "multiplicative" are accepted as aliases for "add"
        and "mul".
    damped_trend : bool, optional
        Whether or not an included trend component is damped. Default is
        False.
    seasonal : {"add", "additive", "mul", "multiplicative"} or None, optional
        The seasonality model. "add", "mul", or None (default).
        "additive" and "multiplicative" are accepted as aliases for "add"
        and "mul".
    seasonal_periods : int, optional
        The number of periods in a complete seasonal cycle for seasonal
        (Holt-Winters) models. For example, 4 for quarterly data with an
        annual cycle or 7 for daily data with a weekly cycle. Must be larger
        than 1. Only used if `seasonal` is not None. If None, it is inferred
        from the frequency of the date index of `endog`, so it is required
        if `endog` has no date index with a frequency.
    initialization_method : {"estimated", "heuristic", "known"}, optional
        Method for initialization of the state space model. One of:

        * 'estimated' (default)
        * 'heuristic'
        * 'known'

        If 'known' initialization is used, then `initial_level` must be
        passed, as well as `initial_trend` and `initial_seasonal` if
        applicable.
        'heuristic' uses a heuristic based on the data to estimate initial
        level, trend, and seasonal state. 'estimated' uses the same heuristic
        as initial guesses, but then estimates the initial states as part of
        the fitting process.  Default is 'estimated'.

        With 'estimated', the initial seasonal states are normalized to sum
        to 0 (additive seasonality) or to ``seasonal_periods``
        (multiplicative seasonality): the first
        ``seasonal_periods - 1`` initial seasonal states are estimated and
        the last one, ``initial_seasonal.<m-1>``, is computed from them.
        If ``initial_seasonal.<m-1>`` is fixed or bounded, this does not
        apply and all initial seasonal states are free parameters.
        For multiplicative seasonality and for additive seasonality with an
        additive or no trend, this only removes a constant that could be
        moved between the initial level and the initial seasonals. For
        additive seasonality with a multiplicative trend, it is a
        restriction of the model.

        The initial level is the level around which the initial seasonal
        states average 0 (additive seasonality) or 1 (multiplicative
        seasonality). A fixed ``initial_level``, for example with
        ``fix_params``, is therefore a restriction of the model: the
        initial seasonals still add up to 0 or ``seasonal_periods``.
        Versions before 0.16.0 fixed ``initial_seasonal.<m-1>`` to 0 or 1
        instead, so a model with a fixed initial level is a different
        restriction there and gives a different fit.

        .. versionchanged:: 0.16.0

           The heuristic initial states changed. With a seasonal component the
           level is no longer ``seasonal_periods // 2`` periods of the trend
           off, and a multiplicative trend no longer gives a negative level for
           positive data. This changes "heuristic" fits and the start values of
           "estimated" ones.
    initial_level : float, optional
        The initial level component. Only used if initialization is 'known'.
    initial_trend : float, optional
        The initial trend component. Only used if initialization is 'known'.
    initial_seasonal : array_like, optional
        The initial seasonal component. An array of length `seasonal_periods`.
        Only used if initialization is 'known'.

        .. deprecated:: 0.16.0

           A single value, which is used for all initial seasonal states, is
           deprecated and will raise a ValueError after statsmodels 0.18 is
           released. Other lengths raise a ValueError.

        .. versionchanged:: 0.16.0

           A single row or column is used as a 1-d array. A row was used in
           reverse order.
    bounds : dict, optional
        A dictionary with parameter names as keys and the respective bounds
        intervals as values (lists/tuples/arrays).
        The available parameter names are, depending on the model and
        initialization method:

        * "smoothing_level"
        * "smoothing_trend"
        * "smoothing_seasonal"
        * "damping_trend"
        * "initial_level"
        * "initial_trend"
        * "initial_seasonal.0", ..., "initial_seasonal.<m-1>"

        The default option is ``None``, in which case the traditional
        (nonlinear) bounds as described in [1]_ are used.
    dates : array_like of datetime, optional
        The dates of the observations, used as the index if `endog` is not
        a pandas object. Date strings and datetimes can then be used for
        `start`, `end`, `dynamic` and `anchor` in prediction and
        simulation, but the results are still ndarrays.
    freq : str, optional
        The frequency of the time series, a pandas offset alias. Only needed
        if `dates` or the index of `endog` have no frequency of their own.
    missing : {"none", "drop", "raise"}, optional
        How observations with NaN in `endog` are handled. "none" (default)
        does not check for NaN, "drop" drops these observations and "raise"
        raises a MissingDataError.

    Notes
    -----
    The ETS models are a family of time series models. They can be seen as a
    generalization of simple exponential smoothing to time series that contain
    trends and seasonalities. Additionally, they have an underlying state
    space model.

    An ETS model is specified by an error type (E; additive or multiplicative),
    a trend type (T; additive or multiplicative, both damped or undamped, or
    none), and a seasonality type (S; additive or multiplicative or none).
    The following gives a very short summary, a more thorough introduction can
    be found in [1]_.

    Denote with :math:`\circ_b` the trend operation (addition or
    multiplication), with :math:`\circ_d` the operation linking trend and
    dampening factor :math:`\phi` (multiplication if trend is additive, power
    if trend is multiplicative), and with :math:`\circ_s` the seasonality
    operation (addition or multiplication). Furthermore, let :math:`\ominus`
    be the respective inverse operation (subtraction or division).

    With this, it is possible to formulate the ETS models as a forecast
    equation and 3 smoothing equations. The former is used to forecast
    observations, the latter are used to update the internal state.

    .. math::

        \hat{y}_{t|t-1} &= (l_{t-1} \circ_b (b_{t-1}\circ_d \phi))
                           \circ_s s_{t-m}\\
        l_{t} &= \alpha (y_{t} \ominus_s s_{t-m})
                 + (1 - \alpha) (l_{t-1} \circ_b (b_{t-1} \circ_d \phi))\\
        b_{t} &= \beta/\alpha (l_{t} \ominus_b l_{t-1})
                 + (1 - \beta/\alpha) b_{t-1}\\
        s_{t} &= \gamma (y_t \ominus_s (l_{t-1} \circ_b (b_{t-1}\circ_d\phi))
                 + (1 - \gamma) s_{t-m}

    The notation here follows [1]_; :math:`l_t` denotes the level at time
    :math:`t`, `b_t` the trend, and `s_t` the seasonal component. :math:`m`
    is the number of seasonal periods, and :math:`\phi` a trend damping
    factor. The parameters :math:`\alpha, \beta, \gamma` are the smoothing
    parameters, which are called ``smoothing_level``, ``smoothing_trend``, and
    ``smoothing_seasonal``, respectively.

    Note that the formulation above as forecast and smoothing equation does
    not distinguish different error models -- it is the same for additive and
    multiplicative errors. But the different error models lead to different
    likelihood models, and therefore will lead to different fit results.

    The error models specify how the true values :math:`y_t` are
    updated. In the additive error model,

    .. math::

        y_t = \hat{y}_{t|t-1} + e_t,

    in the multiplicative error model,

    .. math::

        y_t = \hat{y}_{t|t-1}\cdot (1 + e_t).

    Using these error models, it is possible to formulate state space
    equations for the ETS models:

    .. math::

       y_t &= Y_t + \eta \cdot e_t\\
       l_t &= L_t + \alpha \cdot (M_e \cdot L_t + \kappa_l) \cdot e_t\\
       b_t &= B_t + \beta \cdot (M_e \cdot B_t + \kappa_b) \cdot e_t\\
       s_t &= S_t + \gamma \cdot (M_e \cdot S_t+\kappa_s)\cdot e_t\\

    with

    .. math::

       B_t &= b_{t-1} \circ_d \phi\\
       L_t &= l_{t-1} \circ_b B_t\\
       S_t &= s_{t-m}\\
       Y_t &= L_t \circ_s S_t,

    and

    .. math::

       \eta &= \begin{cases}
                   Y_t\quad\text{if error is multiplicative}\\
                   1\quad\text{else}
               \end{cases}\\
       M_e &= \begin{cases}
                   1\quad\text{if error is multiplicative}\\
                   0\quad\text{else}
               \end{cases}\\

    and, when using the additive error model,

    .. math::

       \kappa_l &= \begin{cases}
                   \frac{1}{S_t}\quad
                   \text{if seasonality is multiplicative}\\
                   1\quad\text{else}
               \end{cases}\\
       \kappa_b &= \begin{cases}
                   \frac{\kappa_l}{l_{t-1}}\quad
                   \text{if trend is multiplicative}\\
                   \kappa_l\quad\text{else}
               \end{cases}\\
       \kappa_s &= \begin{cases}
                   \frac{1}{L_t}\quad\text{if seasonality is multiplicative}\\
                   1\quad\text{else}
               \end{cases}

    When using the multiplicative error model

    .. math::

       \kappa_l &= \begin{cases}
                   0\quad
                   \text{if seasonality is multiplicative}\\
                   S_t\quad\text{else}
               \end{cases}\\
       \kappa_b &= \begin{cases}
                   \frac{\kappa_l}{l_{t-1}}\quad
                   \text{if trend is multiplicative}\\
                   \kappa_l + l_{t-1}\quad\text{else}
               \end{cases}\\
       \kappa_s &= \begin{cases}
                   0\quad\text{if seasonality is multiplicative}\\
                   L_t\quad\text{else}
               \end{cases}

    When fitting an ETS model, the parameters
    :math:`\alpha, \beta, \gamma, \phi` and the initial states
    :math:`l_{-1}, b_{-1}, s_{-1}, \ldots, s_{-m}` are selected as
    maximizers of log likelihood.

    .. versionchanged:: 0.16.0

       With multiplicative seasonality, the seasonal is updated with the
       predicted level, :math:`l_{t-1} \circ_b (b_{t-1} \circ_d \phi)`, as
       in the equations above. It was updated with :math:`l_t`, which changes
       the states, fitted values, estimates and forecasts of these models.

    References
    ----------
    .. [1] Hyndman, R.J., & Athanasopoulos, G. (2019) *Forecasting:
       principles and practice*, 3rd edition, OTexts: Melbourne,
       Australia. OTexts.com/fpp3. Accessed on April 19th 2020.
    """

    def __init__(
        self,
        endog,
        error="add",
        trend=None,
        damped_trend=False,
        seasonal=None,
        seasonal_periods=None,
        initialization_method="estimated",
        initial_level=None,
        initial_trend=None,
        initial_seasonal=None,
        bounds=None,
        dates=None,
        freq=None,
        missing="none",
    ):

        super().__init__(endog, exog=None, dates=dates, freq=freq, missing=missing)
        if not self.nobs >= 1:
            # The smoothers write the states of the last observation, which
            # would be outside the state array without observations
            raise ValueError("endog must contain at least one observation.")

        # MODEL DEFINITION
        # ================
        options = ("add", "mul", "additive", "multiplicative")
        # take first three letters of option -> either "add" or "mul"
        self.error = string_like(error, "error", options=options)[:3]
        self.trend = string_like(trend, "trend", options=options, optional=True)
        if self.trend is not None:
            self.trend = self.trend[:3]
        self.damped_trend = bool_like(damped_trend, "damped_trend")
        self.seasonal = string_like(
            seasonal, "seasonal", options=options, optional=True
        )
        if self.seasonal is not None:
            self.seasonal = self.seasonal[:3]

        self.has_trend = self.trend is not None
        self.has_seasonal = self.seasonal is not None

        if self.has_seasonal:
            self.seasonal_periods = int_like(
                seasonal_periods, "seasonal_periods", optional=True
            )
            if seasonal_periods is None:
                if self._index_freq is None:
                    raise ValueError(
                        "seasonal_periods must be given for a seasonal model if "
                        "endog has no date index with a frequency."
                    )
                self.seasonal_periods = freq_to_period(self._index_freq)
            if self.seasonal_periods <= 1:
                raise ValueError("seasonal_periods must be larger than 1.")
        else:
            # in case the model has no seasonal component, we internally handle
            # this as if it had an additive seasonal component with
            # seasonal_periods=1, but restrict the smoothing parameter to 0 and
            # set the initial seasonal to 0.
            self.seasonal_periods = 1

        # reject invalid models
        if np.any(self.endog <= 0) and (
            self.error == "mul" or self.trend == "mul" or self.seasonal == "mul"
        ):
            raise ValueError(
                "endog must be strictly positive when using "
                "multiplicative error, trend or seasonal components."
            )
        if self.damped_trend and not self.has_trend:
            raise ValueError("Can only dampen the trend component")

        # INITIALIZATION METHOD
        # =====================
        self.set_initialization_method(
            initialization_method,
            initial_level,
            initial_trend,
            initial_seasonal,
        )

        # BOUNDS
        # ======
        self.set_bounds(bounds)

        # SMOOTHER
        # ========
        if self.trend == "add" or self.trend is None:
            if self.seasonal == "add" or self.seasonal is None:
                self._smoothing_func = smooth._ets_smooth_add_add
            else:
                self._smoothing_func = smooth._ets_smooth_add_mul
        elif self.seasonal == "add" or self.seasonal is None:
            self._smoothing_func = smooth._ets_smooth_mul_add
        else:
            self._smoothing_func = smooth._ets_smooth_mul_mul

    def set_initialization_method(
        self,
        initialization_method,
        initial_level=None,
        initial_trend=None,
        initial_seasonal=None,
    ):
        """
        Sets a new initialization method for the state space model

        Parameters
        ----------
        initialization_method : {"estimated", "heuristic", "known"}
            Method for initialization of the state space model. One of:

            * 'estimated'
            * 'heuristic'
            * 'known'

            If 'known' initialization is used, then `initial_level` must be
            passed, as well as `initial_trend` and `initial_seasonal` if
            applicable.
            'heuristic' uses a heuristic based on the data to estimate initial
            level, trend, and seasonal state. 'estimated' uses the same
            heuristic as initial guesses, but then estimates the initial states
            as part of the fitting process.
        initial_level : float, optional
            The initial level component. Only used if initialization is
            'known'.
        initial_trend : float, optional
            The initial trend component. Only used if initialization is
            'known'.
        initial_seasonal : array_like, optional
            The initial seasonal component. An array of length
            `seasonal_periods`. Only used if initialization is 'known'.

            .. deprecated:: 0.16.0

               A single value, which is used for all initial seasonal states,
               is deprecated and will raise a ValueError after statsmodels
               0.18 is released. Other lengths raise a ValueError.

            .. versionchanged:: 0.16.0

               A single row or column is used as a 1-d array. A row was used
               in reverse order.
        """
        self.initialization_method = string_like(
            initialization_method,
            "initialization_method",
            options=("estimated", "known", "heuristic"),
        )
        if self.initialization_method == "known":
            if initial_level is None:
                raise ValueError(
                    "`initial_level` argument must be provided"
                    ' when initialization method is set to "known".'
                )
            if self.has_trend and initial_trend is None:
                raise ValueError(
                    "`initial_trend` argument must be provided"
                    " for models with a trend component when"
                    ' initialization method is set to "known".'
                )
            if self.has_seasonal and initial_seasonal is None:
                raise ValueError(
                    "`initial_seasonal` argument must be provided"
                    " for models with a seasonal component when"
                    ' initialization method is set to "known".'
                )
            if self.has_seasonal:
                m = self.seasonal_periods
                seasonal = np.asarray(initial_seasonal)
                # A scalar or any array with a single value is broadcast to
                # all seasonal states (a 0-d array raised an IndexError)
                if seasonal.size == 1 and (
                    seasonal.ndim > 0 or np.isscalar(initial_seasonal)
                ):
                    warnings.warn(
                        "initial_seasonal has a single value, which is used "
                        f"for all {m} initial seasonal states. This is "
                        "deprecated and will raise a ValueError after "
                        "statsmodels 0.18 is released. Pass an array of "
                        "length seasonal_periods instead.",
                        FutureWarning,
                        stacklevel=_stacklevel_outside_statsmodels(),
                    )
                elif seasonal.shape in ((1, m), (m, 1)):
                    # A single row or column is used as a 1-d array (a row
                    # was used in reverse order)
                    initial_seasonal = seasonal.ravel()
                elif seasonal.shape != (m,):
                    raise ValueError(
                        "initial_seasonal must have length seasonal_periods "
                        f"({m}), got an array of shape {seasonal.shape}."
                    )
        elif self.initialization_method == "heuristic":
            (
                initial_level,
                initial_trend,
                initial_seasonal,
            ) = _initialization_heuristic(
                self.endog,
                trend=self.trend,
                seasonal=self.seasonal,
                seasonal_periods=self.seasonal_periods,
            )
        # "estimated": the start values of a short series are simple ones
        elif self.nobs < 10 + 2 * (self.seasonal_periods // 2):
            (
                initial_level,
                initial_trend,
                initial_seasonal,
            ) = _initialization_simple(
                self.endog,
                trend=self.trend,
                seasonal=self.seasonal,
                seasonal_periods=self.seasonal_periods,
            )
        else:
            (
                initial_level,
                initial_trend,
                initial_seasonal,
            ) = _initialization_heuristic(
                self.endog,
                trend=self.trend,
                seasonal=self.seasonal,
                seasonal_periods=self.seasonal_periods,
            )
        if not self.has_trend:
            initial_trend = 0
        if not self.has_seasonal:
            initial_seasonal = 0
        self.initial_level = initial_level
        self.initial_trend = initial_trend
        self.initial_seasonal = initial_seasonal

        # we also have to reset the params index dictionaries
        self._internal_params_index = OrderedDict(
            zip(self._internal_param_names, np.arange(self._k_params_internal), strict=True)
        )
        self._params_index = OrderedDict(
            zip(self.param_names, np.arange(self.k_params), strict=True)
        )

    def set_bounds(self, bounds):
        """
        Set bounds for parameter estimation

        Parameters
        ----------
        bounds : dict or None
            A dictionary with parameter names as keys and the respective bounds
            intervals as values (lists/tuples/arrays).
            The available parameter names are in ``self.param_names``.
            If ``None`` or an empty dictionary, the traditional (nonlinear)
            bounds as described in [1]_ are used.

        References
        ----------
        .. [1] Hyndman, R.J., & Athanasopoulos, G. (2019) *Forecasting:
           principles and practice*, 3rd edition, OTexts: Melbourne,
           Australia. OTexts.com/fpp3. Accessed on April 19th 2020.
        """
        if bounds is None:
            self.bounds = {}
        else:
            if not isinstance(bounds, (dict, OrderedDict)):
                raise ValueError("bounds must be a dictionary")
            bounds = dict(bounds)
            for key in bounds:
                if key not in self.param_names:
                    raise ValueError(f"Invalid key: {key} in bounds dictionary")
                bounds[key] = array_like(bounds[key], f"bounds[{key}]", shape=(2,))
            self.bounds = bounds

    @staticmethod
    def prepare_data(data):
        """
        Prepare data for use in the state space representation

        Parameters
        ----------
        data : ModelData
            The data of the model.

        Returns
        -------
        endog : ndarray
            The observations as a writeable, C-contiguous float64 array.
        exog : None
            ETS models have no exogenous variables.
        """
        endog = np.require(data.orig_endog, requirements=["W", "C"])
        if endog.ndim == 2 and endog.shape[1] == 1:
            # a single column: an (nobs, 1) array or a one-column DataFrame
            endog = np.require(endog[:, 0], requirements=["W", "C"])
        if endog.ndim != 1:
            raise ValueError("endog must be 1-dimensional")
        if endog.dtype != np.double:
            endog = np.require(endog, requirements=["W", "C"], dtype=float)
        return endog, None

    @property
    def nobs_effective(self):
        """The number of observations used in the log-likelihood"""
        return self.nobs

    @property
    def k_endog(self):
        """The number of endogenous variables, always 1"""
        return 1

    @property
    def short_name(self):
        """The model as a string such as "AAdA" (error, trend, seasonal)"""
        name = "".join(
            [str(s)[0].upper() for s in [self.error, self.trend, self.seasonal]]
        )
        if self.damped_trend:
            name = name[0:2] + "d" + name[2]
        return name

    @property
    def _param_names(self):
        param_names = ["smoothing_level"]
        if self.has_trend:
            param_names += ["smoothing_trend"]
        if self.has_seasonal:
            param_names += ["smoothing_seasonal"]
        if self.damped_trend:
            param_names += ["damping_trend"]

        # Initialization
        if self.initialization_method == "estimated":
            param_names += ["initial_level"]
            if self.has_trend:
                param_names += ["initial_trend"]
            if self.has_seasonal:
                param_names += [
                    f"initial_seasonal.{i}" for i in range(self.seasonal_periods)
                ]
        return param_names

    @property
    def state_names(self):
        """The names of the states of the model"""
        names = ["level"]
        if self.has_trend:
            names += ["trend"]
        if self.has_seasonal:
            names += ["seasonal"]
        return names

    @property
    def initial_state_names(self):
        """The names of the initial states of the model"""
        names = ["initial_level"]
        if self.has_trend:
            names += ["initial_trend"]
        if self.has_seasonal:
            names += [f"initial_seasonal.{i}" for i in range(self.seasonal_periods)]
        return names

    @property
    def _smoothing_param_names(self):
        return [
            "smoothing_level",
            "smoothing_trend",
            "smoothing_seasonal",
            "damping_trend",
        ]

    @property
    def _internal_initial_state_names(self):
        param_names = [
            "initial_level",
            "initial_trend",
        ]
        param_names += [f"initial_seasonal.{i}" for i in range(self.seasonal_periods)]
        return param_names

    @property
    def _internal_param_names(self):
        return self._smoothing_param_names + self._internal_initial_state_names

    @property
    def _k_states(self):
        return 1 + int(self.has_trend) + int(self.has_seasonal)  # level

    @property
    def _k_states_internal(self):
        return 2 + self.seasonal_periods

    @property
    def _k_smoothing_params(self):
        return self._k_states + int(self.damped_trend)

    @property
    def _k_initial_states(self):
        return 1 + int(self.has_trend) + +int(self.has_seasonal) * self.seasonal_periods

    @property
    def k_params(self):
        k = self._k_smoothing_params
        if self.initialization_method == "estimated":
            k += self._k_initial_states
        return k

    @property
    def _k_params_internal(self):
        return 4 + 2 + self.seasonal_periods

    def _internal_params(self, params):
        """Converts a parameter array passed from outside to the internally used full parameter array"""
        # internal params that are not needed are all set to zero, except phi,
        # which is one. The smoothers take float64 or complex128 (complex step
        # derivatives) in native byte order.
        dtype = np.result_type(np.asarray(params).dtype, np.float64)
        internal = np.zeros(self._k_params_internal, dtype=dtype)
        for i, name in enumerate(self.param_names):
            internal_idx = self._internal_params_index[name]
            internal[internal_idx] = params[i]
        if not self.damped_trend:
            internal[3] = 1  # phi is 4th parameter
        if self.initialization_method != "estimated":
            internal[4] = self.initial_level
            internal[5] = self.initial_trend
            if np.isscalar(self.initial_seasonal):
                internal[6:] = self.initial_seasonal
            else:
                # See GH 7893
                internal[6:] = self.initial_seasonal[::-1]
        return internal

    def _model_params(self, internal):
        """Converts internal parameters to model parameters"""
        params = np.empty(self.k_params)
        for i, name in enumerate(self.param_names):
            internal_idx = self._internal_params_index[name]
            params[i] = internal[internal_idx]
        return params

    @property
    def _seasonal_index(self):
        return 1 + int(self.has_trend)

    def _get_states(self, xhat):
        states = np.empty((self.nobs, self._k_states))
        all_names = ["level", "trend", "seasonal"]
        for i, name in enumerate(self.state_names):
            idx = all_names.index(name)
            states[:, i] = xhat[:, idx]
        return states

    def _get_internal_states(self, states, params):
        """Converts a state matrix/dataframe to the (nobs, 2+m) matrix used internally"""
        internal_params = self._internal_params(params)
        if isinstance(states, (pd.Series, pd.DataFrame)):
            states = states.values
        internal_states = np.zeros((self.nobs, 2 + self.seasonal_periods))
        internal_states[:, 0] = states[:, 0]
        if self.has_trend:
            internal_states[:, 1] = states[:, 1]
        if self.has_seasonal:
            for j in range(self.seasonal_periods):
                internal_states[j:, 2 + j] = states[
                    0 : self.nobs - j, self._seasonal_index
                ]
                internal_states[0:j, 2 + j] = internal_params[6 : 6 + j][::-1]
        return internal_states

    @property
    def _default_start_params(self):
        return {
            "smoothing_level": 0.1,
            "smoothing_trend": 0.01,
            "smoothing_seasonal": 0.01,
            "damping_trend": 0.98,
        }

    @property
    def _start_params(self):
        """
        Default start params in the format of external parameters

        This should not be called directly, but by calling
        ``self.start_params``.
        """
        params = [
            self._default_start_params[p]
            for p in self._smoothing_param_names
            if p in self.param_names
        ]

        if self.initialization_method == "estimated":
            params += [self.initial_level]
            if self.has_trend:
                params += [self.initial_trend]
            if self.has_seasonal:
                # The heuristic and the simple initial seasonals already sum
                # to 0 (additive) or to m (multiplicative) over the first
                # season, as required by the normalization described in the
                # implementation notes above, so they are used as they are.
                # self.initial_seasonal starts with the seasonal of the first
                # observation, s_{-m}, while the parameter vector starts with
                # initial_seasonal.0 = s_{-1}, see `_internal_params`
                initial_seasonal = np.array(self.initial_seasonal, dtype=float)
                params += initial_seasonal[::-1].tolist()

        return np.array(params)

    @property
    def _derive_last_initial_seasonal(self):
        """
        Whether the last initial seasonal state is computed from the others

        With ``initialization_method="estimated"``, the initial seasonals are
        normalized to sum to 0 (additive) or to m (multiplicative) over the
        first season, so that only m - 1 of them are free parameters. The
        last one, ``initial_seasonal.<m-1>``, is computed from the others
        unless the user fixed it or gave bounds for it. A bound cannot be
        imposed on a computed value, so then all m initial seasonals are
        free parameters within the bounds, as before GH 8551.
        """
        if self.initialization_method != "estimated" or not self.has_seasonal:
            return False
        last = self._internal_initial_state_names[-1]
        # user bounds (fit also adds fixed parameters to self.bounds, but
        # ETSResults reads this property for results from `smooth` as well)
        if last in self.bounds:
            return False
        return not (self._has_fixed_params and last in self._fixed_params)

    def _last_initial_seasonal(self, initial_seasonal):
        """
        Computes the last initial seasonal state from the first m - 1

        The initial seasonals sum to 0 for additive seasonality and to m for
        multiplicative seasonality.
        """
        total = self.seasonal_periods if self.seasonal == "mul" else 0
        return total - np.sum(initial_seasonal)

    @property
    def _second_start_params(self):
        """
        Second default start params, or None if there is only one start
        """
        names = [
            name for name in ("initial_level", "initial_trend") if name in self.param_names
        ]
        fixed = self._fixed_params if self._has_fixed_params else {}
        if self.initialization_method != "estimated" or all(n in fixed for n in names):
            return None
        states = _second_start_heuristic(
            self.endog, self.trend, self.seasonal, self.seasonal_periods
        )
        if states is None:
            return None
        params = self.start_params
        for name, value in zip(names, states, strict=False):
            params[self._params_index[name]] = value
        return params

    def _convert_and_bound_start_params(self, params):
        """This converts start params to internal params, sets internal-only parameters as bounded, sets bounds for fixed parameters, and then makes sure that all start parameters are within the specified bounds"""
        internal_params = self._internal_params(params)
        # set bounds for missing and fixed
        for p in self._internal_param_names:
            idx = self._internal_params_index[p]
            if p not in self.param_names:
                # any missing parameters are set to the value they got from the
                # call to _internal_params
                self.bounds[p] = [internal_params[idx]] * 2
            elif self._has_fixed_params and p in self._fixed_params:
                self.bounds[p] = [self._fixed_params[p]] * 2
            # make sure everything is within bounds
            if p in self.bounds:
                internal_params[idx] = np.clip(
                    internal_params[idx] + 1e-3,  # try not to start on boundary
                    *self.bounds[p],
                )
        return internal_params

    def _setup_bounds(self):
        # By default, we are using the traditional constraints for the
        # smoothing parameters if nothing else is specified
        #
        #    0 <     alpha     < 1
        #    0 <   beta/alpha  < 1
        #    0 < gamma + alpha < 1
        #  0.8 <      phi      < 0.98
        #
        # For initial states, no bounds are the default setting.
        #
        # Since the bounds for beta and gamma are not in the simple form of a
        # constant interval, we will use the parameters beta_star=beta/alpha
        # and gamma_star=gamma+alpha during fitting.

        lb = np.zeros(self._k_params_internal) + 1e-4
        ub = np.ones(self._k_params_internal) - 1e-4

        # other bounds for phi and initial states
        lb[3], ub[3] = 0.8, 0.98
        if self.initialization_method == "estimated":
            lb[4:] = -np.inf
            ub[4:] = np.inf
            # The last initial seasonal is not a free parameter: it is
            # computed from the others in every likelihood evaluation, see
            # `_derive_last_initial_seasonal` and `fit`.

        # set lb and ub for parameters with bounds
        for p in self._internal_param_names:
            idx = self._internal_params_index[p]
            if p in self.bounds:
                lb[idx], ub[idx] = self.bounds[p]

        return [(lb[i], ub[i]) for i in range(self._k_params_internal)]

    def fit(
        self,
        start_params=None,
        maxiter=1000,
        full_output=True,
        disp=True,
        callback=None,
        return_params=False,
        param_index=None,
        method="lbfgs",
        **kwargs,
    ):
        r"""
        Fit an ETS model by maximizing log-likelihood

        Log-likelihood is a function of the model parameters
        :math:`\alpha, \beta, \gamma, \phi` (depending on the chosen model),
        and, if `initialization_method` was set to `'estimated'` in the
        constructor, also the initial states
        :math:`l_{-1}, b_{-1}, s_{-1}, \ldots, s_{-m}`.

        By default, the fit is performed using the L-BFGS algorithm, which
        keeps the parameters within their bounds. Other solvers can be chosen
        with `method`.

        .. versionchanged:: 0.16.0

           A fit does not change the bounds of the model. Before, it added
           the values of the fixed parameters, for example from
           ``fix_params``, and of the parameters that are not estimated,
           such as the initial states of a "heuristic" initialization, to
           the bounds. They stayed fixed in later fits of the model, also
           after ``set_initialization_method``, and the dictionary passed
           as ``bounds`` was changed.

        Parameters
        ----------
        start_params : array_like, optional
            Initial values for parameters that will be optimized. If this is
            ``None``, default values will be used. If the initial states are
            estimated, there can be two sets of them, see Notes.
            The length of this depends on the chosen model. This should contain
            the parameters in the following order, skipping parameters that do
            not exist in the chosen model.

            * `smoothing_level` (:math:`\alpha`)
            * `smoothing_trend` (:math:`\beta`)
            * `smoothing_seasonal` (:math:`\gamma`)
            * `damping_trend` (:math:`\phi`)

            If ``initialization_method`` was set to ``'estimated'`` (the
            default), additionally, the parameters

            * `initial_level` (:math:`l_{-1}`)
            * `initial_trend` (:math:`b_{-1}`)
            * `initial_seasonal.0` (:math:`s_{-1}`)
            * ...
            * `initial_seasonal.<m-1>` (:math:`s_{-m}`)

            also have to be specified. The initial seasonal states are
            normalized to sum to 0 (additive seasonality) or to m
            (multiplicative seasonality) during the fit, so that the last
            one, :math:`s_{-m}`, is computed from the others in every
            evaluation of the log-likelihood. Its start value is then
            ignored, and the fit starts from the value that makes the
            initial seasonals add up to 0 or m. If `initial_seasonal.<m-1>`
            is bounded, all m initial seasonals are free parameters, and its
            start value, moved into the bounds, is the starting point. If it
            is fixed, for example with ``fix_params``, the fixed value is
            used and the start value is ignored.
        maxiter : int, optional
            The maximum number of iterations to perform.
        full_output : bool, optional
            Set to True to have all available output in the Results object's
            mle_retvals attribute. The output is dependent on the solver.
            See LikelihoodModelResults notes section for more information.
        disp : bool, optional
            Set to True to print convergence messages.
        callback : callable, optional
            Called after each iteration, as callback(xk), where xk is the
            current parameter vector.
        return_params : bool, optional
            Whether or not to return only the array of maximizing parameters.
            Default is False.
        param_index : {"names", "integer"}, optional
            The index of ``params``, ``bse``, ``tvalues``, ``pvalues``,
            ``conf_int()`` and ``cov_params()`` of the results if the data
            are pandas objects. "names" uses the parameter names,
            ``param_names``; "integer" uses 0, 1, ..., k - 1. If None, uses
            "integer" and warns that the default will change to "names"
            after statsmodels 0.18 is released. Not used for ndarray data,
            whose results are ndarrays, or if `return_params` is True.

            .. versionadded:: 0.16.0

            .. deprecated:: 0.16.0

               The default "integer" index is deprecated and will change to
               "names". Pass "names" to use the future default now.
        method : str, optional
            The solver of the optimization, as in
            :meth:`statsmodels.base.model.LikelihoodModel.fit`: one of
            "lbfgs" (the default), "newton", "nm", "bfgs", "powell", "cg",
            "ncg", "basinhopping" and "minimize". The parameters stay within
            their bounds with each solver, see Notes.

            .. versionadded:: 0.16.0
        **kwargs
            Additional keyword arguments to pass to the optimizer. The
            optional arguments of each solver are listed in the Notes of
            :meth:`statsmodels.base.model.LikelihoodModel.fit`.

        Returns
        -------
        results : ETSResults or ndarray
            The fitted model results, or the array of fitted parameters if
            `return_params` is True.

        See Also
        --------
        statsmodels.base.model.LikelihoodModel.fit : The solvers, their options
            and the optimization output.

        Notes
        -----
        The optimizer is L-BFGS-B with the bounds of the parameters (see
        ``scipy.optimize.fmin_l_bfgs_b``). It approximates the gradient by
        forward differences, with a step of ``epsilon=1e-8``, and it stops when
        every element of the projected gradient of the average negative
        loglikelihood is at most ``pgtol=1e-8``, or when an iteration reduces
        it by a fraction of at most ``factr=10`` times the machine epsilon.
        Each of them can be passed as a keyword argument.

        The smoothing and damping parameters are of order 1, but the initial
        level and trend, and additive initial seasonals, are in the units of
        the data. The optimizer, with any `method`, works with these states
        divided by the standard deviation of the data around a linear trend,
        so that the fit does not depend on the units of the data, and the
        tolerances and steps of the optimizer apply to the divided values.
        `start_params`, bounds, fixed parameters and the results are in the
        units of the data. The fit can still stop short of the maximum of the
        loglikelihood. ``mle_retvals["message"]`` gives the reason why the
        optimizer stopped. A fit that starts from the estimate
        (``start_params`` set to the estimated ``params``) can improve it.

        .. versionchanged:: 0.16.0

           The optimizer works with the initial states divided by a scale of
           the data. It worked with them in the units of the data, so that the
           estimates depended on these units, and fits of data with large
           values often stopped far from the maximum.

        .. versionchanged:: 0.16.0

           The defaults of the optimizer are ``pgtol=1e-8`` and ``factr=10``.
           They were ``pgtol=1e-5`` and ``factr=1e7``, the defaults of
           ``scipy.optimize.fmin_l_bfgs_b``, with which fits stopped short of
           the maximum more often.

        The log-likelihood can have several local maxima. If the initial states
        are estimated and `start_params` is None, a model with a seasonal
        component or a multiplicative trend is therefore fit from two starts,
        and the fit with the higher log-likelihood is returned. They differ in
        the initial level and trend: the "heuristic" values, and those of the
        same line without placing it in time, which were the only start before
        0.16.0. `callback` is called, and messages are printed, in both fits.

        .. versionchanged:: 0.16.0

           Added the second start.

        The other solvers cannot take bounds, so they minimize the negative
        log-likelihood over unconstrained values that are mapped to the
        bounds: a scaled logistic function if a parameter has a lower and an
        upper bound, a softplus function if it has only one of them, and the
        parameter itself if it has none. The estimated parameters are always
        within the bounds, and a parameter that is at a bound with L-BFGS-B
        is only approached. The solvers use central finite difference
        approximations of the gradient and the Hessian of the log-likelihood
        in the unconstrained values. `callback` and ``mle_retvals["allvecs"]``
        (with ``retall=True``) are in the parameters of the model, as with
        L-BFGS-B, but the other entries of ``mle_retvals``, such as the
        gradient, are in the unconstrained values of the divided states. The
        covariance of the
        parameters is computed at the estimated parameters in the same way for
        every solver.

        The logistic function is flat near the bounds, so the start value of a
        parameter that has two bounds is moved to at least a tenth of the
        width of its interval from them, for example the default start value
        of `damping_trend`. The log-likelihood of ETS models can have several
        local maxima, and the other solvers may stop at another one than
        L-BFGS-B, or fail to converge, for example "newton" if the start
        values are not close to the maximum. Check
        ``mle_retvals["converged"]`` and compare the log-likelihood with the
        L-BFGS-B fit.

        .. versionchanged:: 0.16.0

           Added the argument `method`.
        """
        param_index = self._check_param_index(param_index, not return_params)
        method = string_like(method, "method", options=_FIT_METHODS)

        if start_params is None:
            start_params = self.start_params
            second_start_params = self._second_start_params
        else:
            start_params = np.asarray(start_params)
            second_start_params = None

        warn_convergence = kwargs.pop("warn_convergence", True)
        args = (method, maxiter, full_output, disp, callback)
        final_params, mlefit = self._fit_from_start(start_params, *args, **kwargs)
        if second_start_params is not None:
            second = self._fit_from_start(second_start_params, *args, **kwargs)
            llf, second_llf = self.loglike(final_params), self.loglike(second[0])
            # Use the second fit if it is better by more than rounding
            if second_llf > llf + 1e-6 * self.nobs or np.isnan(llf):
                final_params, mlefit = second
        retvals = mlefit.mle_retvals
        if (
            warn_convergence
            and isinstance(retvals, dict)
            and not retvals["converged"]
        ):
            warnings.warn(
                "Maximum Likelihood optimization failed to converge. Check "
                "mle_retvals",
                ConvergenceWarning,
                stacklevel=_stacklevel_outside_statsmodels(),
            )

        if return_params:
            return final_params
        else:
            result = self.smooth(final_params, param_index=param_index)
            result.mlefit = mlefit
            result.mle_retvals = mlefit.mle_retvals
            result.mle_settings = mlefit.mle_settings
            return result

    def _fit_from_start(
        self, start_params, method, maxiter, full_output, disp, callback, **kwargs
    ):
        """
        Optimize from `start_params` and return the parameters and the fit

        It does not warn if the optimizer did not converge.
        """
        if self._has_fixed_params and len(self._free_params_index) == 0:
            final_params = np.asarray(list(self._fixed_params.values()))
            mlefit = Bunch(params=start_params, mle_retvals=None, mle_settings=None)
        else:
            # The bounds of the fixed parameters and of the parameters that
            # are not in the model are added to a copy of the bounds, as they
            # only apply to this fit
            with self._use_copy_of_bounds():
                internal_start_params = self._convert_and_bound_start_params(
                    start_params
                )
                bounds = self._setup_bounds()

                # check if we need to use the starred parameters
                use_beta_star = "smoothing_trend" not in self.bounds
                if use_beta_star:
                    internal_start_params[1] /= internal_start_params[0]
                use_gamma_star = "smoothing_seasonal" not in self.bounds
                if use_gamma_star:
                    internal_start_params[2] /= 1 - internal_start_params[0]

                # check if we have fixed parameters and remove them from the
                # parameter vector. The last initial seasonal is removed as
                # well if it is computed from the other initial seasonals (see
                # the implementation notes above); its value in
                # `fixed_values` is updated in every call of
                # `_loglike_internal`.
                derive_last_seasonal = self._derive_last_initial_seasonal
            is_fixed = np.zeros(self._k_params_internal, dtype=np.int64)
            fixed_values = np.empty_like(internal_start_params)
            params_without_fixed = []
            free_bounds = []
            for i in range(self._k_params_internal):
                if bounds[i][0] == bounds[i][1]:
                    is_fixed[i] = True
                    fixed_values[i] = bounds[i][0]
                elif derive_last_seasonal and i == self._k_params_internal - 1:
                    is_fixed[i] = True
                    fixed_values[i] = self._last_initial_seasonal(
                        internal_start_params[6:-1]
                    )
                else:
                    params_without_fixed.append(internal_start_params[i])
                    free_bounds.append(bounds[i])
            params_without_fixed = np.asarray(params_without_fixed)

            # The initial states are in the units of the data, while the
            # smoothing parameters are between 0 and 1. The optimizer sees the
            # states divided by a scale of the data, so that the fit does not
            # depend on the units of the data.
            units = np.ones(self._k_params_internal)
            units[4] = _data_scale(self.endog)
            if self.trend == "add":
                units[5] = units[4]
            if self.seasonal == "add":
                units[6:] = units[4]
            units = units[is_fixed == 0]
            free_bounds = [
                (lower / unit, upper / unit)
                for (lower, upper), unit in zip(free_bounds, units, strict=True)
            ]

            # pre-allocate memory for smoothing results
            yhat = np.zeros(self.nobs)
            xhat = np.zeros((self.nobs, self._k_states_internal))

            if method == "lbfgs":
                transform = None
                kwargs["bounds"] = free_bounds
                kwargs["approx_grad"] = True
                # Tighter than the defaults of SciPy (see the Notes)
                kwargs.setdefault("pgtol", 1e-8)
                kwargs.setdefault("factr", 10.0)
                fit_start_params = params_without_fixed / units
            else:
                # The solver cannot take bounds: optimize over unconstrained
                # values that are mapped to the bounds
                transform = _BoxTransform(free_bounds)
                fit_start_params = transform.inverse(params_without_fixed / units)

            def to_internal(z):
                # The internal parameters at the values of the optimizer
                return (z if transform is None else transform.forward(z)) * units

            fit_callback = callback
            if callback is not None:

                def fit_callback(z, *args):
                    return callback(to_internal(z), *args)

            with self.use_internal_loglike(transform=transform, units=units):
                mlefit = super().fit(
                    fit_start_params,
                    fargs=(
                        yhat,
                        xhat,
                        is_fixed,
                        fixed_values,
                        use_beta_star,
                        use_gamma_star,
                        derive_last_seasonal,
                    ),
                    method=method,
                    maxiter=maxiter,
                    full_output=full_output,
                    disp=disp,
                    callback=fit_callback,
                    skip_hessian=True,
                    warn_convergence=False,
                    **kwargs,
                )
            # report the parameters of the model, not the values of the optimizer
            mlefit.params = to_internal(mlefit.params)
            # the start values that were used
            mlefit.mle_settings["start_params"] = to_internal(fit_start_params)
            retvals = mlefit.mle_retvals
            if isinstance(retvals, dict):
                if "allvecs" in retvals:
                    retvals["allvecs"] = [to_internal(z) for z in retvals["allvecs"]]
                if transform is None and "gopt" in retvals:
                    retvals["gopt"] = retvals["gopt"] / units
            # convert params back
            # first, insert fixed params
            fitted_params = np.empty_like(internal_start_params)
            idx_without_fixed = 0
            for i in range(self._k_params_internal):
                if is_fixed[i]:
                    fitted_params[i] = fixed_values[i]
                else:
                    fitted_params[i] = mlefit.params[idx_without_fixed]
                    idx_without_fixed += 1

            if use_beta_star:
                fitted_params[1] *= fitted_params[0]
            if use_gamma_star:
                fitted_params[2] *= 1 - fitted_params[0]
            if derive_last_seasonal:
                # fixed_values[-1] holds the value of the last likelihood
                # evaluation, which is not necessarily at the optimum
                fitted_params[-1] = self._last_initial_seasonal(fitted_params[6:-1])
            final_params = self._model_params(fitted_params)

        return final_params, mlefit

    def _loglike_internal(
        self,
        params,
        yhat,
        xhat,
        is_fixed=None,
        fixed_values=None,
        use_beta_star=False,
        use_gamma_star=False,
        derive_last_seasonal=False,
    ):
        """
        Log-likelihood function to be called from fit to avoid reallocation of
        memory.

        Parameters
        ----------
        params : ndarray of float
            Model parameters: (alpha, beta, gamma, phi, l[-1],
            b[-1], s[-1], ..., s[-m]). If there are no fixed values this must
            be in the format of internal parameters. Otherwise the fixed values
            are skipped.
        yhat : ndarray
            Array of size (n,) where fitted values will be written to.
        xhat : ndarray
            Array of size (n, _k_states_internal) where fitted states will be
            written to.
        is_fixed : ndarray, optional
            Boolean array indicating values which are fixed during fitting.
            This must have the full length of internal parameters.
        fixed_values : ndarray, optional
            Array of fixed values (arbitrary values for non-fixed parameters)
            This must have the full length of internal parameters.
        use_beta_star : bool
            Whether to internally use beta_star as parameter
        use_gamma_star : bool
            Whether to internally use gamma_star as parameter
        derive_last_seasonal : bool
            Whether the last initial seasonal state (the last entry of
            `fixed_values`, which must be marked as fixed in `is_fixed`) is
            computed from the other initial seasonal states, so that the
            initial seasonals sum to 0 (additive seasonality) or to m
            (multiplicative seasonality).
        """
        if np.iscomplexobj(params):
            data = np.asarray(self.endog, dtype=complex)
        else:
            data = self.endog

        if is_fixed is None:
            is_fixed = np.zeros(self._k_params_internal, dtype=np.int64)
            fixed_values = np.empty(self._k_params_internal, dtype=params.dtype)
        else:
            is_fixed = np.ascontiguousarray(is_fixed, dtype=np.int64)

        if derive_last_seasonal:
            full_params = np.array(fixed_values, dtype=params.dtype)
            full_params[is_fixed == 0] = params
            fixed_values[-1] = self._last_initial_seasonal(full_params[6:-1])

        self._smoothing_func(
            params,
            data,
            yhat,
            xhat,
            is_fixed,
            fixed_values,
            use_beta_star,
            use_gamma_star,
        )
        res = self._residuals(yhat, data=data)
        logL = -self.nobs / 2 * (np.log(2 * np.pi * np.mean(res**2)) + 1)
        if self.error == "mul":
            # In some cases, yhat can become negative or zero, so that a
            # multiplicative model is no longer well-defined. Zero values
            # are replaced with 10^-32 (a very small number). For more
            # information on the derivation of the log-likelihood for the
            # multiplicative error models see:
            # https://openforecast.org/adam/ADAMETSEstimationLikelihood.html
            yhat[yhat == 0] = 1e-32
            # log|yhat|, written so that it keeps the imaginary part of a
            # complex step, which np.abs drops
            logL -= np.sum(np.log(yhat * np.sign(yhat.real)))
        return logL

    @contextlib.contextmanager
    def use_internal_loglike(self, transform=None, units=1.0):
        """
        Use the log-likelihood of the internal parameters, for the fit

        Parameters
        ----------
        transform : _BoxTransform, optional
            If given, the parameters are unconstrained values that are
            mapped to the internal parameters by this transformation. The
            score and the Hessian, which the solvers call, are then central
            finite difference derivatives of the log-likelihood with respect
            to them.
        units : float or ndarray, optional
            The parameters, after `transform`, are multiplied by these units
            to get the internal parameters.
        """
        external_loglike = self.loglike

        def loglike(z, *args):
            x = z if transform is None else transform.forward(z)
            return self._loglike_internal(x * units, *args)

        if transform is None:
            self.loglike = loglike
            try:
                yield
            finally:
                self.loglike = external_loglike
            return

        def score(z, *args):
            grad = approx_fprime(z, loglike, args=args, centered=True)
            return np.atleast_1d(grad)

        def hessian(z, *args):
            return np.atleast_2d(approx_hess(z, loglike, args=args))

        self.loglike = loglike
        self.score = score
        self.hessian = hessian
        try:
            yield
        finally:
            self.loglike = external_loglike
            del self.score, self.hessian

    @contextlib.contextmanager
    def _use_copy_of_bounds(self):
        """Work on a copy of the bounds, restoring the bounds on exit"""
        model_bounds = self.bounds
        self.bounds = dict(model_bounds)
        try:
            yield
        finally:
            self.bounds = model_bounds

    def loglike(self, params, **kwargs):
        r"""
        Log-likelihood of model

        Parameters
        ----------
        params : array_like
            Model parameters: (alpha, beta, gamma, phi, l[-1],
            b[-1], s[-1], ..., s[-m])
        **kwargs
            Additional keyword arguments, unused.

        Returns
        -------
        float
            The value of the log-likelihood at `params`, with the variance
            of the errors concentrated out.

        Notes
        -----
        The log-likelihood of a exponential smoothing model is [1]_:

        .. math::

           l(\theta, x_0|y) = - \frac{n}{2}(\log(2\pi s^2) + 1)
                              - \sum\limits_{t=1}^n \log|k_t|

        with

        .. math::

           s^2 = \frac{1}{n}\sum\limits_{t=1}^n
                 \left(\frac{y_t - \hat{y}_t}{k_t}\right)^2

        where :math:`\hat{y}_t` is the one-step-ahead prediction of
        :math:`y_t`, :math:`k_t = 1` for the additive error model and
        :math:`k_t = \hat{y}_t` for the multiplicative error model.

        References
        ----------
        .. [1] J. K. Ord, A. B. Koehler R. D. and Snyder (1997). Estimation and
           Prediction for a Class of Dynamic Nonlinear Statistical Models.
           *Journal of the American Statistical Association*, 92(440),
           1621-1629
        """
        params = self._internal_params(np.asarray(params))
        yhat = np.zeros(self.nobs, dtype=params.dtype)
        xhat = np.zeros((self.nobs, self._k_states_internal), dtype=params.dtype)
        return self._loglike_internal(np.asarray(params), yhat, xhat)

    def _one_step_errors(self, params):
        # The one-step predictions and the (relative) errors at the
        # parameters, which may be complex for complex-step differentiation
        params = self._internal_params(np.asarray(params))
        yhat = np.zeros(self.nobs, dtype=params.dtype)
        xhat = np.zeros((self.nobs, self._k_states_internal), dtype=params.dtype)
        self._loglike_internal(params, yhat, xhat)
        data = np.asarray(self.endog, dtype=yhat.dtype)
        return yhat, self._residuals(yhat, data=data)

    @contextlib.contextmanager
    def _loglikeobs_for_steps(self, params, **kwargs):
        # loglike concentrates out the variance of the errors. With the
        # variance held at its estimate at params, the loglikelihoods of the
        # observations sum to loglike at params, and so do their first
        # derivatives there, as the derivative of loglike with respect to the
        # variance is zero at its estimate.
        _, resid = self._one_step_errors(np.real(np.asarray(params)))
        variance = np.mean(resid**2)

        def loglikeobs(params):
            yhat, resid = self._one_step_errors(params)
            llf_obs = -0.5 * np.log(2 * np.pi * variance) - resid**2 / (2 * variance)
            if self.error == "mul":
                # log|yhat|, keeping the imaginary part of a complex step
                llf_obs = llf_obs - np.log(yhat * np.sign(yhat.real))
            return llf_obs

        yield loglikeobs

    def _residuals(self, yhat, data=None):
        """Calculates residuals of a prediction"""
        if data is None:
            data = self.endog
        if self.error == "mul":
            return (data - yhat) / yhat
        else:
            return data - yhat

    def _smooth(self, params):
        """
        Exponential smoothing with given parameters

        Parameters
        ----------
        params : ndarray
            Model parameters

        Returns
        -------
        yhat : Series or ndarray
            Predicted values from exponential smoothing. If original data was a
            Series, returns a Series, else a ndarray.
        states : DataFrame or ndarray
            States (level, trend, and/or seasonal) of exponential smoothing.
            If original data was a Series, returns a DataFrame,
            else a ndarray.
        """
        internal_params = self._internal_params(params)
        yhat = np.zeros(self.nobs)
        xhat = np.zeros((self.nobs, self._k_states_internal))
        is_fixed = np.zeros(self._k_params_internal, dtype=np.int64)
        fixed_values = np.empty(self._k_params_internal, dtype=internal_params.dtype)
        self._smoothing_func(
            internal_params, self.endog, yhat, xhat, is_fixed, fixed_values
        )

        # remove states that are only internal
        states = self._get_states(xhat)

        if self.use_pandas:
            _, _, _, index = self._get_prediction_index(0, self.nobs - 1)
            yhat = pd.Series(yhat, index=index)
            statenames = ["level"]
            if self.has_trend:
                statenames += ["trend"]
            if self.has_seasonal:
                statenames += ["seasonal"]
            states = pd.DataFrame(states, index=index, columns=statenames)
        return yhat, states

    def smooth(self, params, return_raw=False, param_index=None):
        """
        Exponential smoothing with given parameters

        Parameters
        ----------
        params : array_like
            Model parameters
        return_raw : bool, optional
            Whether to return only the state space results or the full results
            object. Default is ``False``.
        param_index : {"names", "integer"}, optional
            The index of ``params``, ``bse``, ``tvalues``, ``pvalues``,
            ``conf_int()`` and ``cov_params()`` of the results if the data
            are pandas objects. "names" uses the parameter names,
            ``param_names``; "integer" uses 0, 1, ..., k - 1. If None, uses
            "integer" and warns that the default will change to "names"
            after statsmodels 0.18 is released. Not used for ndarray data,
            whose results are ndarrays, or if `return_raw` is True.

            .. versionadded:: 0.16.0

            .. deprecated:: 0.16.0

               The default "integer" index is deprecated and will change to
               "names". Pass "names" to use the future default now.

        Returns
        -------
        result : ETSResultsWrapper or tuple
            If ``return_raw=False``, returns a ETSResultsWrapper
            object. Otherwise a tuple of arrays or pandas objects, depending on
            the format of the endog data.
        """
        param_index = self._check_param_index(param_index, not return_raw)
        params = np.asarray(params)
        results = self._smooth(params)
        results = self._wrap_results(params, results, return_raw)
        if not return_raw:
            # Read by ETSResultsWrapper, which attaches the names
            results._results._named_params = (
                self.use_pandas and param_index == "names"
            )
        return results

    def _check_param_index(self, param_index, warn):
        """
        Validate param_index; if warn, None is "integer" with a FutureWarning
        for pandas data
        """
        param_index = string_like(
            param_index,
            "param_index",
            optional=True,
            options=("names", "integer"),
            lower=False,
        )
        if param_index is None and warn:
            if self.use_pandas:
                warnings.warn(
                    'The default param_index will change from "integer" '
                    "(params, bse and the other results indexed by parameter "
                    'use 0, 1, ...) to "names" (they use the parameter names, '
                    "model.param_names) after statsmodels 0.18 is released. "
                    'Pass param_index="names" to use the future default now, '
                    'or param_index="integer" to keep the current one and '
                    "silence this warning.",
                    FutureWarning,
                    stacklevel=_stacklevel_outside_statsmodels(),
                )
            param_index = "integer"
        return param_index

    @property
    def _res_classes(self):
        return {"fit": (ETSResults, ETSResultsWrapper)}

    def hessian(
        self, params, approx_centered=False, approx_complex_step=True, **kwargs
    ):
        r"""
        Hessian matrix of the likelihood function, evaluated at the given
        parameters

        Parameters
        ----------
        params : array_like
            Array of parameters at which to evaluate the hessian.
        approx_centered : bool, optional
            Whether to use a centered scheme for finite difference
            approximation
        approx_complex_step : bool, optional
            Whether to use complex step differentiation for approximation
        **kwargs
            Additional keyword arguments, including ``method``, which may be
            used to specify the Hessian calculation method.

        Returns
        -------
        hessian : ndarray
            Hessian matrix evaluated at `params`, divided by the number of
            observations (`nobs_effective`).

        Notes
        -----
        This is a numerical approximation. The finite difference
        approximation (``approx_complex_step=False``) warns that it can have
        a large approximation error.

        .. versionchanged:: 0.16.0

           For models with multiplicative errors, the complex-step Hessian
           missed the derivatives of the term ``sum(log|yhat|)`` of the
           loglikelihood, which gave wrong standard errors.

           The step of a parameter below 0.1 in absolute value is that of the
           larger of the parameter and its scale in one observation (the
           inverse of the root mean square of its scores), if that scale is
           below 0.1. Before, it was always that of a parameter of 0.1, which
           is far too large for the initial states of data in small units.
        """
        method = kwargs.get("method", "approx")

        if method == "approx":
            if approx_complex_step:
                hessian = self._hessian_complex_step(params, **kwargs)
            else:
                hessian = self._hessian_finite_difference(
                    params, approx_centered=approx_centered, **kwargs
                )
        else:
            raise NotImplementedError("Invalid Hessian calculation method.")

        return hessian

    def score(self, params, approx_centered=False, approx_complex_step=True, **kwargs):
        r"""
        Score vector of the likelihood function, evaluated at the given
        parameters

        Parameters
        ----------
        params : array_like
            Array of parameters at which to evaluate the score.
        approx_centered : bool, optional
            Whether to use a centered scheme for finite difference
            approximation
        approx_complex_step : bool, optional
            Whether to use complex step differentiation for approximation
        **kwargs
            Additional keyword arguments, including ``method``, which may be
            used to specify the score calculation method.

        Returns
        -------
        score : ndarray
            Score vector evaluated at `params`

        Notes
        -----
        This is a numerical approximation.

        .. versionchanged:: 0.16.0

           For models with multiplicative errors, the complex-step score
           missed the derivatives of the term ``sum(log|yhat|)`` of the
           loglikelihood, which gave wrong standard errors.

           The step of a parameter below 0.1 in absolute value is that of the
           larger of the parameter and its scale in one observation (the
           inverse of the root mean square of its scores), if that scale is
           below 0.1. Before, it was always that of a parameter of 0.1, which
           is far too large for the initial states of data in small units.
        """
        method = kwargs.get("method", "approx")

        if method == "approx":
            if approx_complex_step:
                score = self._score_complex_step(params, **kwargs)
            else:
                score = self._score_finite_difference(
                    params, approx_centered=approx_centered, **kwargs
                )
        else:
            raise NotImplementedError("Invalid score method.")

        return score

    def update(self, params, *args, **kwargs):
        # Dummy method to make methods copied from statespace.MLEModel work
        ...


class ETSResults(base.StateSpaceMLEResults):
    """
    Results from an error, trend, seasonal (ETS) exponential smoothing model

    Parameters
    ----------
    model : ETSModel
        The model instance.
    params : ndarray
        The model parameters, in the order of ``model.param_names``.
    results : tuple
        The fitted values and the states of the model at `params`, as
        returned by ``model.smooth(params, return_raw=True)``.

    Notes
    -----
    The covariance matrix is a pseudo-inverse, and its rank decides whether
    `summary` warns that the covariance matrix is singular. Both are computed
    for the matrices scaled to a unit diagonal, so that they do not depend on
    the units of the parameters.

    .. versionchanged:: 0.16.0

       The pseudo-inverse and the rank were computed for the unscaled
       matrices, which cut off the directions of parameters with much less
       information than others, such as the initial states of data in large
       units: for an ETS model of data scaled by 1e6, the covariance matrix
       could be wrong and `summary` warned that it was singular.

    .. versionchanged:: 0.16.0

       ``df_model`` of a seasonal model with estimated initial states is one
       smaller: the last initial seasonal, which is computed from the others,
       is not counted. It was counted in ``df_resid`` and in the information
       criteria, so AIC was 2 and BIC log(nobs) too large.
    """

    def __init__(self, model, params, results):
        yhat, xhat = results
        self._llf = model.loglike(params)
        self._residuals = model._residuals(yhat)
        self._fittedvalues = yhat
        # scale is concentrated in this model formulation and corresponds to
        # mean squared residuals, see docstring of model.loglike
        scale = float(np.mean(self._residuals**2))
        super().__init__(model, params, scale=scale)

        # get model definition
        model_definition_attrs = [
            "short_name",
            "error",
            "trend",
            "seasonal",
            "damped_trend",
            "has_trend",
            "has_seasonal",
            "seasonal_periods",
            "initialization_method",
        ]
        for attr in model_definition_attrs:
            setattr(self, attr, getattr(model, attr))
        self.param_names = [
            f"{name} (fixed)" if name in self.fixed_params else name
            for name in (self.model.param_names or [])
        ]

        # get fitted states and parameters
        internal_params = self.model._internal_params(params)
        self.states = xhat
        if self.model.use_pandas:
            states = self.states.iloc
        else:
            states = self.states
        self.initial_state = np.zeros(model._k_initial_states)

        self.level = states[:, 0]
        self.initial_level = float(internal_params[4])
        self.initial_state[0] = self.initial_level
        self.alpha = float(self.params[0])
        self.smoothing_level = self.alpha
        if self.has_trend:
            self.slope = states[:, 1]
            self.initial_trend = float(internal_params[5])
            self.initial_state[1] = self.initial_trend
            self.beta = float(self.params[1])
            self.smoothing_trend = self.beta
        if self.has_seasonal:
            self.season = states[:, self.model._seasonal_index]
            # See GH 7893
            self.initial_seasonal = internal_params[6:][::-1]
            self.initial_state[self.model._seasonal_index :] = self.initial_seasonal
            self.gamma = float(self.params[self.model._seasonal_index])
            self.smoothing_seasonal = self.gamma
        if self.damped_trend:
            self.phi = float(internal_params[3])
            self.damping_trend = self.phi

        # Whether the last initial seasonal is computed from the others, see
        # ETSModel._derive_last_initial_seasonal. It is then not a free
        # parameter.
        self._derived_last_seasonal = model._derive_last_initial_seasonal

        # degrees of freedom of model: the free parameters and the variance
        k_free_params = self.k_params - len(self.fixed_params)
        k_free_params -= int(self._derived_last_seasonal)
        self.df_model = k_free_params + 1

        # standardized forecasting error
        self.mean_resid = float(np.mean(self.resid))
        self.scale_resid = float(np.std(self.resid, ddof=1))
        self.standardized_forecasts_error = (
            self.resid - self.mean_resid
        ) / self.scale_resid

        # Setup covariance matrix notes dictionary
        # For now, only support "approx"
        self.cov_kwds = {}
        self.cov_type = "approx"

        # Setup the cache
        self._cache = {}

        # Handle covariance matrix calculation
        self._cov_approx_complex_step = True
        self._cov_approx_centered = False
        approx_type_str = "complex-step"
        try:
            self._rank = None
            self.cov_params_default = self.cov_params_approx
            self.cov_kwds["description"] = descriptions["approx"].format(
                approx_type=approx_type_str
            )
            if _cov_params_not_psd(self):
                warnings.warn(
                    _COV_NOT_PSD_MESSAGE,
                    HessianInversionWarning,
                    stacklevel=_stacklevel_outside_statsmodels(),
                )
        except np.linalg.LinAlgError:
            # As for cov_type="none": no note on the rank in the summary
            self._rank = np.nan
            k_params = len(self.params)
            self.cov_params_default = np.zeros((k_params, k_params)) * np.nan
            self.cov_kwds["description"] = (
                "Covariance matrix could not be calculated: the information"
                " matrix is not finite or is singular."
            )

    def _cov_params_approx(self, approx_complex_step=True, approx_centered=False):
        if not self._derived_last_seasonal:
            return super()._cov_params_approx(
                approx_complex_step=approx_complex_step,
                approx_centered=approx_centered,
            )
        # The last initial seasonal is computed from the others, s[-m] =
        # total - sum(s[-1], ..., s[-m+1]), so the free parameters are all
        # parameters except it. The Hessian of the full parameter vector is
        # singular (for additive seasonality, adding a constant to the level
        # and subtracting it from all seasonals does not change the
        # likelihood), so the covariance is computed for the free parameters
        # and mapped back with the Jacobian of this linear map, which also
        # gives the delta-method variance of the derived seasonal.
        evaluated_hessian = self.nobs_effective * self.model.hessian(
            params=self.params,
            transformed=True,
            includes_fixed=True,
            method="approx",
            approx_complex_step=approx_complex_step,
            approx_centered=approx_centered,
        )
        m = self.seasonal_periods
        params_index = self.model._params_index
        last = params_index[f"initial_seasonal.{m - 1}"]
        others = [params_index[f"initial_seasonal.{i}"] for i in range(m - 1)]
        if len(self.fixed_params) > 0:
            free = list(self._free_params_index)
        else:
            free = list(range(self.k_params))
        reduced = [i for i in free if i != last]
        jac = np.zeros((self.k_params, len(reduced)))
        jac[reduced, np.arange(len(reduced))] = 1
        for j, i in enumerate(reduced):
            if i in others:
                jac[last, j] = -1
        neg_cov_reduced, singular_values = _pinv_extended_scaled(
            jac.T @ evaluated_hessian @ jac
        )
        neg_cov = np.zeros_like(evaluated_hessian) * np.nan
        mask = np.ix_(free, free)
        neg_cov[mask] = (jac @ neg_cov_reduced @ jac.T)[mask]
        # the derived seasonal does not add to the rank deficiency
        self._rank = np.linalg.matrix_rank(np.diag(singular_values)) + 1
        return -neg_cov

    @cache_readonly
    def nobs_effective(self):
        """The number of observations used in the log-likelihood"""
        return self.nobs

    @cache_readonly
    def fittedvalues(self):
        """The one-step-ahead predictions of the observations"""
        return self._fittedvalues

    @cache_readonly
    def resid(self):
        """
        The residuals: the one-step-ahead prediction errors, divided by the
        predictions for multiplicative errors
        """
        return self._residuals

    @cache_readonly
    def llf(self):
        """Log-likelihood function evaluated at the fitted params"""
        return self._llf

    @contextlib.contextmanager
    def _constraint_names(self):
        # The constraint parser of t_test and wald_test reads the parameter
        # names from the model data, which has none since ETS has no exog.
        # They are set only during the test, as the data also labels the
        # results of pandas data.
        data = self.model.data
        cov_names = data._cov_names
        data.cov_names = self.model.param_names
        try:
            yield
        finally:
            data.cov_names = cov_names

    @Appender(base.StateSpaceMLEResults.t_test.__doc__)
    def t_test(self, r_matrix, cov_p=None, use_t=None, *, future_shape=None):
        with self._constraint_names():
            return super().t_test(
                r_matrix, cov_p=cov_p, use_t=use_t, future_shape=future_shape
            )

    @Appender(base.StateSpaceMLEResults.wald_test.__doc__)
    def wald_test(
        self,
        r_matrix,
        cov_p=None,
        invcov=None,
        use_f=None,
        df_constraints=None,
        scalar=True,
        *,
        future_shape=None,
    ):
        with self._constraint_names():
            return super().wald_test(
                r_matrix,
                cov_p=cov_p,
                invcov=invcov,
                use_f=use_f,
                df_constraints=df_constraints,
                scalar=scalar,
                future_shape=future_shape,
            )

    def _get_prediction_params(self, start_idx):
        """Returns internal parameter representation of smoothing parameters and "initial" states for prediction/simulation, that is the states just before the first prediction/simulation step"""
        internal_params = self.model._internal_params(self.params)
        if start_idx == 0:
            return internal_params
        else:
            internal_states = self.model._get_internal_states(self.states, self.params)
            start_state = np.empty(6 + self.seasonal_periods)
            start_state[0:4] = internal_params[0:4]
            start_state[4:] = internal_states[start_idx - 1, :]
            return start_state

    def _relative_forecast_variance(self, steps):
        """
        Compute the relative variance of the `steps`-ahead forecast error

        The result is multiplied by the residual mean squared error to
        obtain the analytical forecast variance used for prediction
        intervals.

        Parameters
        ----------
        steps : ndarray
            The forecast horizons (in periods) at which to evaluate the
            relative forecast error variance.

        Returns
        -------
        ndarray
            The relative variance of the forecast error at each horizon in
            `steps`.

        References
        ----------
        .. [1] Hyndman, R.J., & Athanasopoulos, G. (2019) *Forecasting:
           principles and practice*, 3rd edition, OTexts: Melbourne,
           Australia. OTexts.com/fpp3. Accessed on April 19th 2020.
        """
        h = steps
        alpha = self.smoothing_level
        if self.has_trend:
            beta = self.smoothing_trend
        if self.has_seasonal:
            gamma = self.smoothing_seasonal
            m = self.seasonal_periods
            k = np.asarray((h - 1) / m, dtype=int)
        model = self.model.short_name
        if model == "ANN":
            return 1 + alpha**2 * (h - 1)
        elif model == "AAN":
            return 1 + (h - 1) * (
                alpha**2 + alpha * beta * h + beta**2 * h / 6 * (2 * h - 1)
            )
        elif model == "ANA":
            return 1 + alpha**2 * (h - 1) + gamma * k * (2 * alpha + gamma)
        elif model == "AAA":
            return (
                1
                + (h - 1)
                * (alpha**2 + alpha * beta * h + (beta**2) / 6 * h * (2 * h - 1))
                + gamma * k * (2 * alpha + gamma + beta * m * (k + 1))
            )
        elif model in ("AAdN", "AAdA"):
            # Sum the squared innovation weights (Hyndman et al., 2008,
            # Table 6.2) to avoid cancellation as the damping tends to one.
            h = np.asarray(steps, dtype=np.intp)
            lags = np.arange(1, h.max(initial=1))
            weights = alpha + beta * np.cumsum(self.damping_trend ** lags)
            if model == "AAdA":
                weights[m - 1 :: m] += gamma
            return np.cumsum(np.r_[1.0, weights**2])[h - 1]
        else:
            raise NotImplementedError

    @deprecate_kwarg("random_state", "rng")
    def simulate(
        self,
        nsimulations,
        anchor=None,
        repetitions=1,
        random_errors=None,
        rng=None,
    ):
        r"""
        Random simulations using the state space formulation

        Parameters
        ----------
        nsimulations : int
            The number of simulation steps. Must be at least 1.

            .. versionchanged:: 0.16.0

               ``nsimulations=0`` raises a ``ValueError``. It used to write
               outside of an internal array, which could crash the Python
               process.
        anchor : int, str, or datetime, optional
            First period for simulation. The simulation will be conditional on
            all existing datapoints prior to the `anchor`.  Type depends on the
            index of the given `endog` in the model. Two special cases are the
            strings 'start' and 'end'. `start` refers to beginning the
            simulation at the first period of the sample (i.e., using the
            initial values as simulation anchor), and `end` refers to
            beginning the simulation at the first period after the sample.
            Integer values can run from 0 to `nobs`, or can be negative to
            apply negative indexing. Finally, if a date/time index was provided
            to the model, then this argument can be a date string to parse or a
            datetime type. Default is 'start'.
            Note: `anchor` corresponds to the observation right before the
            `start` observation in the `predict` method.
        repetitions : int, optional
            Number of simulated paths to generate. Default is 1 simulated path.
        random_errors : ndarray, rv_continuous, rv_discrete, rv_frozen, or "bootstrap", optional
            Specifies how the random errors should be obtained. Can be one of
            the following:

            * ``None``: Random normally distributed values with variance
              estimated from the fit errors drawn from numpy's standard
              RNG (can be seeded with the `rng` argument). This is the
              default option.
            * A distribution function from ``scipy.stats``, e.g.
              ``scipy.stats.norm``: Fits the distribution function to the fit
              errors and draws from the fitted distribution.
              Note the difference between ``scipy.stats.norm`` and
              ``scipy.stats.norm()``, the latter one is a frozen distribution
              function.
            * A frozen distribution function from ``scipy.stats``, e.g.
              ``scipy.stats.norm(scale=2)``: Draws from the frozen distribution
              function.
            * A ndarray with shape (`nsimulations`, `repetitions`): Uses
              the given values as random errors.
            * ``"bootstrap"``: Samples the random errors from the fit errors.

        rng : int, array_like of int, numpy.random.Generator, or numpy.random.RandomState, optional
            If `rng` is None, a new ``Generator`` is created using fresh
            entropy from the operating system. If `rng` is an int, a new
            ``RandomState`` instance is created, seeded with `rng`; this
            integer-seeding behavior is deprecated and will change to
            creating a ``Generator`` in a future release. If `rng` is
            already a ``Generator`` or ``RandomState`` instance, that
            instance is used. Only used if `random_errors` is ``None``.

            .. deprecated:: 0.15

               random_state has been deprecated. In-line with SPEC-007, use
               rng for passing a random number generator or seed.

        Returns
        -------
        sim : Series, DataFrame or ndarray
            An ndarray, Series, or DataFrame of simulated values. If the
            original data was a Series or DataFrame, `sim` will be a
            Series if `repetitions` is 1, and a DataFrame of shape
            (`nsimulations`, `repetitions`) else. Otherwise, if `repetitions`
            is 1, a ndarray of shape (`nsimulations`,) is returned, and
            if `repetitions` is not 1 a ndarray of shape
            (`nsimulations`, `repetitions`) is returned.

        Notes
        -----
        The simulation is based on the state space model of the Holt-Winters'
        methods. The state space model assumes that the true value at time
        :math:`t` is randomly distributed around the prediction value.
        If using the additive error model, this means:

        .. math::

            y_t &= \hat{y}_{t|t-1} + e_t\\
            e_t &\sim \mathcal{N}(0, \sigma^2)

        Using the multiplicative error model:

        .. math::

            y_t &= \hat{y}_{t|t-1} \cdot (1 + e_t)\\
            e_t &\sim \mathcal{N}(0, \sigma^2)

        Inserting these equations into the smoothing equation formulation leads
        to the state space equations. The notation used here follows
        [1]_.

        Additionally,

        .. math::

           B_t = b_{t-1} \circ_d \phi\\
           L_t = l_{t-1} \circ_b B_t\\
           S_t = s_{t-m}\\
           Y_t = L_t \circ_s S_t,

        where :math:`\circ_d` is the operation linking trend and damping
        parameter (multiplication if the trend is additive, power if the trend
        is multiplicative), :math:`\circ_b` is the operation linking level and
        trend (addition if the trend is additive, multiplication if the trend
        is multiplicative), and :math:`\circ_s` is the operation linking
        seasonality to the rest.

        The state space equations can then be formulated as

        .. math::

           y_t = Y_t + \eta \cdot e_t\\
           l_t = L_t + \alpha \cdot (M_e \cdot L_t + \kappa_l) \cdot e_t\\
           b_t = B_t + \beta \cdot (M_e \cdot B_t+\kappa_b) \cdot e_t\\
           s_t = S_t + \gamma \cdot (M_e \cdot S_t + \kappa_s) \cdot e_t\\

        with

        .. math::

           \eta &= \begin{cases}
                       Y_t\quad\text{if error is multiplicative}\\
                       1\quad\text{else}
                   \end{cases}\\
           M_e &= \begin{cases}
                       1\quad\text{if error is multiplicative}\\
                       0\quad\text{else}
                   \end{cases}\\

        and, when using the additive error model,

        .. math::

           \kappa_l &= \begin{cases}
                       \frac{1}{S_t}\quad
                       \text{if seasonality is multiplicative}\\
                       1\quad\text{else}
                   \end{cases}\\
           \kappa_b &= \begin{cases}
                       \frac{\kappa_l}{l_{t-1}}\quad
                       \text{if trend is multiplicative}\\
                       \kappa_l\quad\text{else}
                   \end{cases}\\
           \kappa_s &= \begin{cases}
                       \frac{1}{L_t}\quad
                       \text{if seasonality is multiplicative}\\
                       1\quad\text{else}
                   \end{cases}

        When using the multiplicative error model

        .. math::

           \kappa_l &= \begin{cases}
                       0\quad
                       \text{if seasonality is multiplicative}\\
                       S_t\quad\text{else}
                   \end{cases}\\
           \kappa_b &= \begin{cases}
                       \frac{\kappa_l}{l_{t-1}}\quad
                       \text{if trend is multiplicative}\\
                       \kappa_l + l_{t-1}\quad\text{else}
                   \end{cases}\\
           \kappa_s &= \begin{cases}
                       0\quad\text{if seasonality is multiplicative}\\
                       L_t\quad\text{else}
                   \end{cases}

        References
        ----------
        .. [1] Hyndman, R.J., & Athanasopoulos, G. (2018) *Forecasting:
           principles and practice*, 2nd edition, OTexts: Melbourne,
           Australia. OTexts.com/fpp2. Accessed on February 28th 2020.
        """
        # The smoother writes the initial states into the last row of x, so
        # x must have at least one row
        if not nsimulations >= 1:
            raise ValueError(f"nsimulations must be at least 1, got {nsimulations}")
        # Get the starting location
        start_idx = self._get_prediction_start_index(anchor)

        # set initial values and obtain parameters
        start_params = self._get_prediction_params(start_idx)
        x = np.zeros((nsimulations, self.model._k_states_internal))
        # is fixed and fixed values are dummy arguments
        is_fixed = np.zeros(len(start_params), dtype=np.int64)
        fixed_values = np.zeros_like(start_params)
        (
            alpha,
            beta_star,
            gamma_star,
            phi,
            m,
            _,
        ) = smooth._initialize_ets_smooth(start_params, x, is_fixed, fixed_values)
        beta = alpha * beta_star
        gamma = (1 - alpha) * gamma_star
        # make x a 3 dimensional matrix: first dimension is nsimulations
        # (number of steps), next is number of states, innermost is repetitions
        nstates = x.shape[1]
        x = np.tile(np.reshape(x, (nsimulations, nstates, 1)), repetitions)
        y = np.empty((nsimulations, repetitions))

        # get random error eps
        sigma = np.sqrt(self.scale)
        rng = check_random_state(rng, deprecated=True)
        if isinstance(random_errors, np.ndarray):
            if random_errors.shape != (nsimulations, repetitions):
                raise ValueError(
                    "If random is an ndarray, it must have shape "
                    "(nsimulations, repetitions)!"
                )
            eps = random_errors
        elif random_errors == "bootstrap":
            eps = rng.choice(self.resid, size=(nsimulations, repetitions), replace=True)
        elif random_errors is None:
            eps = rng.standard_normal((nsimulations, repetitions)) * sigma
        elif isinstance(random_errors, (rv_continuous, rv_discrete)):
            params = random_errors.fit(self.resid)
            try:
                eps = random_errors.rvs(
                    *params, size=(nsimulations, repetitions), rng=rng
                )
            except TypeError:
                eps = random_errors.rvs(
                    *params, size=(nsimulations, repetitions), random_state=rng
                )
        elif isinstance(random_errors, rv_frozen):
            try:
                eps = random_errors.rvs(size=(nsimulations, repetitions), rng=rng)
            except TypeError:
                eps = random_errors.rvs(
                    size=(nsimulations, repetitions), random_state=rng
                )
        else:
            raise ValueError("Argument random_errors has unexpected value!")

        # get model settings
        mul_seasonal = self.seasonal == "mul"
        mul_trend = self.trend == "mul"
        mul_error = self.error == "mul"

        # define trend, damping and seasonality operations
        if mul_trend:
            op_b = np.multiply
            op_d = np.power
        else:
            op_b = np.add
            op_d = np.multiply
        if mul_seasonal:
            op_s = np.multiply
        else:
            op_s = np.add

        # x translation:
        # - x[t, 0, :] is level[t]
        # - x[t, 1, :] is trend[t]
        # - x[t, 2, :] is seasonal[t]
        # - x[t, 3, :] is seasonal[t-1]
        # - x[t, 2+j, :] is seasonal[t-j]
        # - similarly: x[t-1, 2+m-1, :] is seasonal[t-m]
        for t in range(nsimulations):
            B = op_d(x[t - 1, 1, :], phi)
            L = op_b(x[t - 1, 0, :], B)
            S = x[t - 1, 2 + m - 1, :]
            Y = op_s(L, S)
            if self.error == "add":
                eta = 1
                kappa_l = 1 / S if mul_seasonal else 1
                kappa_b = kappa_l / x[t - 1, 0, :] if mul_trend else kappa_l
                kappa_s = 1 / L if mul_seasonal else 1
            else:
                eta = Y
                kappa_l = 0 if mul_seasonal else S
                kappa_b = (
                    kappa_l / x[t - 1, 0, :] if mul_trend else kappa_l + x[t - 1, 0, :]
                )
                kappa_s = 0 if mul_seasonal else L

            y[t, :] = Y + eta * eps[t, :]
            x[t, 0, :] = L + alpha * (mul_error * L + kappa_l) * eps[t, :]
            x[t, 1, :] = B + beta * (mul_error * B + kappa_b) * eps[t, :]
            x[t, 2, :] = S + gamma * (mul_error * S + kappa_s) * eps[t, :]
            # update seasonals by shifting previous seasonal right
            x[t, 3:, :] = x[t - 1, 2:-1, :]

        # Wrap data / squeeze where appropriate
        if repetitions > 1:
            names = [f"simulation.{num:d}" for num in range(repetitions)]
        else:
            names = "simulation"
        return self.model._wrap_data(
            y, start_idx, start_idx + nsimulations - 1, names=names
        )

    def forecast(self, steps=1):
        """
        Out-of-sample forecasts

        Parameters
        ----------
        steps : int, str, or datetime, optional
            If an integer, the number of steps to forecast from the end of the
            sample. Can also be a date string to parse or a datetime type.
            However, if the dates index does not have a fixed frequency, steps
            must be an integer. Default is 1. An integer must be at least 1.

            .. versionchanged:: 0.16.0

               ``steps=0`` raises a ``ValueError``. It used to write outside
               of an internal array, which could crash the Python process,
               and otherwise returned NaN values.

            .. versionchanged:: 0.16.0

               A float with an integral value, such as 3.0, is a number of
               steps, as an int is. Before, it was used as the index of the
               last forecast, which raised a KeyError. A bool is not a number
               of steps: True was one step.

        Returns
        -------
        forecast : Series or ndarray
            The out of sample forecasts, of shape (steps,). A Series indexed
            by the forecast periods if `endog` is a pandas object, otherwise
            an ndarray.
        """
        if not is_int_like(steps):
            # a date: forecast until it
            return self.predict(start=self.nobs, end=steps)
        return self._forecast(int(steps), "end")

    def _forecast(self, steps, anchor):
        """
        Dynamic prediction/forecasting

        Parameters
        ----------
        steps : int
            The number of steps to forecast.
        anchor : int, str, or datetime
            The anchor point relative to which the forecast is simulated.
        """
        if not steps >= 1:
            raise ValueError(f"steps must be at least 1, got {steps}")
        # forecast is the same as simulation without errors
        return self.simulate(steps, anchor=anchor, random_errors=np.zeros((steps, 1)))

    def _handle_prediction_index(self, start, dynamic, end, index):
        if start is None:
            start = 0

        # Handle start, end, dynamic
        start, end, out_of_sample, _ = self.model._get_prediction_index(
            start, end, index
        )
        # if end was outside of the sample, it is now the last point in the
        # sample (_get_prediction_index raises if end lies before start)

        # Handle `dynamic`
        if is_bool_like(dynamic, strict=True):
            dynamic = bool(dynamic)
        # (False is negative below if start is after the sample)
        check_dynamic = not isinstance(dynamic, bool)
        if isinstance(dynamic, (str, dt.datetime, pd.Timestamp)):
            dynamic, _, _ = self.model._get_index_loc(dynamic)
            # A key that covers several dates gives a slice of locations
            if isinstance(dynamic, slice):
                dynamic = dynamic.start
            # Convert to offset relative to start
            dynamic = dynamic - start
        elif isinstance(dynamic, bool):
            if dynamic:
                dynamic = 0
            else:
                dynamic = end + 1 - start
        if check_dynamic and dynamic < 0:
            # end is the last observation if start is after the sample. The
            # forecasts do not depend on a dynamic that is also after it
            if start + dynamic <= end:
                raise ValueError(
                    "Dynamic prediction cannot begin before start: dynamic must "
                    "be a non-negative offset relative to start, or a date not "
                    "before start."
                )
            warnings.warn(
                "A dynamic before start is deprecated and will raise a "
                "ValueError in statsmodels 0.18. Since it is after the sample, "
                "it does not change the forecasts. Do not pass dynamic.",
                FutureWarning,
                stacklevel=_stacklevel_outside_statsmodels(),
            )
            dynamic = 0

        # start : index of first predicted value
        # dynamic : offset to first dynamically predicted value
        #     -> if dynamic == 0, only dynamic simulations
        if dynamic == 0:
            start_smooth = None
            end_smooth = None
            nsmooth = 0
            # a start after the sample is forecast from the end of the sample
            start_dynamic = min(start, end + 1)
        else:
            # dynamic simulations from start + dynamic
            start_smooth = start
            end_smooth = min(start + dynamic - 1, end)
            nsmooth = max(end_smooth - start_smooth + 1, 0)
            # but not after end + 1: the forecasts after the sample are
            # dynamic anyway, and a later dynamic has no effect
            start_dynamic = min(start + dynamic, end + 1)
        # anchor for simulations is one before start_dynamic
        if start_dynamic == 0:
            anchor_dynamic = "start"
        else:
            anchor_dynamic = start_dynamic - 1
        # end is last point in sample, out_of_sample gives number of
        # simulations out of sample
        end_dynamic = end + out_of_sample
        ndynamic = end_dynamic - start_dynamic + 1
        return (
            start,
            end,
            start_smooth,
            end_smooth,
            anchor_dynamic,
            start_dynamic,
            end_dynamic,
            nsmooth,
            ndynamic,
            index,
        )

    def predict(self, start=None, end=None, dynamic=False, index=None):
        """
        In-sample prediction and out-of-sample forecasting

        Parameters
        ----------
        start : int, str, or datetime, optional
            Zero-indexed observation number at which to start forecasting,
            i.e., the first forecast is start. Can also be a date string to
            parse or a datetime type. Default is the zeroth observation.
        end : int, str, or datetime, optional
            Zero-indexed observation number at which to end forecasting, i.e.,
            the last forecast is end. Can also be a date string to
            parse or a datetime type. However, if the dates index does not
            have a fixed frequency, end must be an integer index if you
            want out of sample prediction. Default is the last observation in
            the sample.
        dynamic : bool, int, str, or datetime, optional
            Integer offset relative to `start` at which to begin dynamic
            prediction. Can also be an absolute date string to parse or a
            datetime type (these are not interpreted as offsets).
            Prior to this observation, true endogenous values will be used for
            prediction; starting with this observation and continuing through
            the end of prediction, forecasted endogenous values will be used
            instead.

            .. versionchanged:: 0.16.0

               A `dynamic` before `start`, a negative offset or an earlier
               date, raises a ValueError that says so. With numpy data, it
               gave more predictions than the periods from `start` to `end`,
               and pandas data raised a ValueError about their number.

            .. deprecated:: 0.16.0

               If `start` and the `dynamic` observation are after the sample,
               so that `dynamic` does not change the forecasts, a `dynamic`
               before `start` is accepted with a FutureWarning. It will raise
               a ValueError in statsmodels 0.18.
        index : pd.Index, optional
            Optionally an index to associate the predicted results to. If None,
            an attempt is made to create an index for the predicted results
            from the model's index or model's row labels.

            .. versionchanged:: 0.16.0

               The predictions are labelled with `index`. It used to be
               checked for its length and then ignored.

        Returns
        -------
        forecast : ndarray or Series
            Array of out of in-sample predictions and / or out-of-sample
            forecasts. An (npredict,) array. If original data was a Series
            or DataFrame, a Series is returned.
        """

        (
            start,
            end,
            start_smooth,
            end_smooth,
            anchor_dynamic,
            _,
            end_dynamic,
            nsmooth,
            ndynamic,
            index,
        ) = self._handle_prediction_index(start, dynamic, end, index)

        y = np.empty(nsmooth + ndynamic)

        # In sample nondynamic prediction: smoothing
        if nsmooth > 0:
            y[0:nsmooth] = self.fittedvalues[start_smooth : end_smooth + 1]

        # Out of sample/dynamic prediction: forecast
        if ndynamic > 0:
            y[nsmooth:] = self._forecast(ndynamic, anchor_dynamic)

        # when we are doing out of sample only prediction, start > end + 1, and
        # we only want to output beginning at start
        if start > end + 1:
            ndiscard = start - (end + 1)
            y = y[ndiscard:]

        # Wrap data / squeeze where appropriate
        return self.model._wrap_data(y, start, end_dynamic, index=index)

    # renamed here too, so that the warning points at the call of this method
    @deprecate_kwarg("random_state", "rng")
    def get_prediction(
        self,
        start=None,
        end=None,
        dynamic=False,
        index=None,
        method=None,
        simulate_repetitions=1000,
        **simulate_kwargs,
    ):
        """
        Calculates mean prediction and prediction intervals

        Parameters
        ----------
        start : int, str, or datetime, optional
            Zero-indexed observation number at which to start forecasting,
            i.e., the first forecast is start. Can also be a date string to
            parse or a datetime type. Default is the zeroth observation.
        end : int, str, or datetime, optional
            Zero-indexed observation number at which to end forecasting, i.e.,
            the last forecast is end. Can also be a date string to
            parse or a datetime type. However, if the dates index does not
            have a fixed frequency, end must be an integer index if you
            want out of sample prediction. Default is the last observation in
            the sample.
        dynamic : bool, int, str, or datetime, optional
            Integer offset relative to `start` at which to begin dynamic
            prediction. Can also be an absolute date string to parse or a
            datetime type (these are not interpreted as offsets).
            Prior to this observation, true endogenous values will be used for
            prediction; starting with this observation and continuing through
            the end of prediction, forecasted endogenous values will be used
            instead.

            .. versionchanged:: 0.16.0

               A `dynamic` before `start`, a negative offset or an earlier
               date, raises a ValueError that says so. With numpy data, it
               gave more predictions than the periods from `start` to `end`,
               and pandas data raised a ValueError about their number.

            .. deprecated:: 0.16.0

               If `start` and the `dynamic` observation are after the sample,
               so that `dynamic` does not change the forecasts, a `dynamic`
               before `start` is accepted with a FutureWarning. It will raise
               a ValueError in statsmodels 0.18.
        index : pd.Index, optional
            Optionally an index to associate the predicted results to. If None,
            an attempt is made to create an index for the predicted results
            from the model's index or model's row labels.

            .. versionchanged:: 0.16.0

               The predicted mean, the prediction intervals and the summary
               frame are labelled with `index`. It used to be checked for
               its length and then ignored.
        method : {"exact", "simulated"} or None, optional
            Method to use for calculating prediction intervals. 'exact'
            (default, if available) or 'simulated'. 'exact' is available
            for the models with additive errors and no multiplicative
            components, "ANN", "AAN", "AAdN", "ANA", "AAA" and "AAdA".

            .. versionchanged:: 0.16.0

               Exact prediction intervals for additive damped trends use a
               stable forecast variance when the damping parameter is near or
               equal to 1.

            .. deprecated:: 0.16.0

               Other values are treated as "exact". This is deprecated and
               they will raise a ValueError after statsmodels 0.18 is
               released.
        simulate_repetitions : int, optional
            Number of simulation repetitions for calculating prediction
            intervals when ``method='simulated'``, at least 2. Default is
            1000.
        **simulate_kwargs
            Additional arguments passed to the ``simulate`` method.

        Returns
        -------
        PredictionResults
            Predicted mean values and prediction intervals
        """
        return PredictionResultsWrapper(
            PredictionResults(
                self,
                start,
                end,
                dynamic,
                index,
                method,
                simulate_repetitions,
                **simulate_kwargs,
            )
        )

    def summary(self, alpha=0.05, start=None):
        """
        Summarize the fitted model

        Parameters
        ----------
        alpha : float, optional
            Significance level for the confidence intervals. Default is 0.05.
        start : int, optional
            Integer of the start observation. Default is 0.

        Returns
        -------
        summary : Summary instance
            This holds the summary table and text, which can be printed or
            converted to various output formats.

        See Also
        --------
        statsmodels.iolib.summary.Summary
        """
        model_name = f"ETS({self.short_name})"

        summary = super().summary(
            alpha=alpha,
            start=start,
            title="ETS Results",
            model_name=model_name,
        )

        if self.model.initialization_method != "estimated":
            params = np.array(self.initial_state)
            names = self.model.initial_state_names
            param_header = [
                f"initialization method: {self.model.initialization_method}"
            ]
            params_stubs = names
            params_data = [[forg(params[i], prec=4)] for i in range(len(params))]

            initial_state_table = SimpleTable(
                params_data, param_header, params_stubs, txt_fmt=fmt_params
            )
            summary.tables.insert(-1, initial_state_table)

        return summary


class ETSResultsWrapper(wrap.ResultsWrapper):
    _attrs = {
        "cov_params_approx": "cov",
        "fittedvalues": "rows",
        "level": "rows",
        "resid": "rows",
        "season": "rows",
        "slope": "rows",
        "zvalues": "columns",
    }
    _wrap_attrs = wrap.union_dicts(tsbase.TimeSeriesResultsWrapper._wrap_attrs, _attrs)
    _methods = {"predict": "dates", "forecast": "dates"}
    _wrap_methods = wrap.union_dicts(
        tsbase.TimeSeriesResultsWrapper._wrap_methods, _methods
    )

    def __getattribute__(self, attr):
        # The base class labels the results with the model data, which all
        # fits of a model share, so the parameter names of a fit with
        # param_index="names" are attached here
        how = _PARAM_INDEXED.get(attr)
        if how is not None:
            results = object.__getattribute__(self, "_results")
            if getattr(results, "_named_params", False):
                names = results.model.param_names
                return _attach_param_names(getattr(results, attr), names, how)
        return super().__getattribute__(attr)


# The results indexed by parameter and how they are labelled
_PARAM_INDEXED = {
    "params": "columns",
    "bse": "columns",
    "tvalues": "columns",
    "zvalues": "columns",
    "pvalues": "columns",
    "conf_int": "columns",
    "cov_params": "cov",
    "cov_params_approx": "cov",
    "cov_params_default": "cov",
}


def _attach_param_names(value, names, how):
    """Label a result or the output of a method with the parameter names"""
    if callable(value):

        @functools.wraps(value)
        def method(*args, **kwargs):
            return _attach_param_names(value(*args, **kwargs), names, how)

        return method
    if how == "cov":
        return pd.DataFrame(value, index=names, columns=names)
    if value.ndim == 1:
        return pd.Series(value, index=names)
    return pd.DataFrame(value, index=names)


wrap.populate_wrapper(ETSResultsWrapper, ETSResults)


class PredictionResults:
    """
    ETS mean prediction and prediction intervals

    Parameters
    ----------
    results : ETSResults
        Model estimation results.
    start : int, str, or datetime, optional
        Zero-indexed observation number at which to start forecasting,
        i.e., the first forecast is start. Can also be a date string to
        parse or a datetime type. Default is the zeroth observation.
    end : int, str, or datetime, optional
        Zero-indexed observation number at which to end forecasting, i.e.,
        the last forecast is end. Can also be a date string to
        parse or a datetime type. However, if the dates index does not
        have a fixed frequency, end must be an integer index if you
        want out of sample prediction. Default is the last observation in
        the sample.
    dynamic : bool, int, str, or datetime, optional
        Integer offset relative to `start` at which to begin dynamic
        prediction. Can also be an absolute date string to parse or a
        datetime type (these are not interpreted as offsets).
        Prior to this observation, true endogenous values will be used for
        prediction; starting with this observation and continuing through
        the end of prediction, forecasted endogenous values will be used
        instead.

        .. versionchanged:: 0.16.0

           The ``endog`` attribute holds the observed values of the
           in-sample periods also when all predictions are dynamic
           (`dynamic` True or 0). They were NaN.
    index : pd.Index, optional
        Optionally an index to associate the predicted results to. If None,
        an attempt is made to create an index for the predicted results
        from the model's index or model's row labels.
    method : {"exact", "simulated"} or None, optional
        Method to use for calculating prediction intervals. 'exact' (default,
        if available) or 'simulated'. 'exact' is available for the models
        with additive errors and no multiplicative components, "ANN", "AAN",
        "AAdN", "ANA", "AAA" and "AAdA".

        .. deprecated:: 0.16.0

           Other values are treated as "exact". This is deprecated and they
           will raise a ValueError after statsmodels 0.18 is released.
    simulate_repetitions : int, optional
        Number of simulation repetitions for calculating prediction intervals
        when ``method='simulated'``, at least 2. Default is 1000.
    **simulate_kwargs
        Additional arguments passed to the ``simulate`` method.
    """

    def __init__(
        self,
        results,
        start=None,
        end=None,
        dynamic=False,
        index=None,
        method=None,
        simulate_repetitions=1000,
        **simulate_kwargs,
    ):
        self.use_pandas = results.model.use_pandas

        if method is None:
            exact_available = ["ANN", "AAN", "AAdN", "ANA", "AAA", "AAdA"]
            if results.model.short_name in exact_available:
                method = "exact"
            else:
                method = "simulated"
        else:
            try:
                string_like(
                    method, "method", options=("exact", "simulated"), lower=False
                )
            except (TypeError, ValueError):
                warnings.warn(
                    'method must be "exact", "simulated" or None, got '
                    f'{method!r}. Other values are treated as "exact". This is '
                    "deprecated and will raise a ValueError after statsmodels "
                    "0.18 is released.",
                    FutureWarning,
                    stacklevel=_stacklevel_outside_statsmodels(),
                )
        self.method = method

        (
            start,
            end,
            start_smooth,
            _,
            anchor_dynamic,
            start_dynamic,
            end_dynamic,
            nsmooth,
            ndynamic,
            index,
        ) = results._handle_prediction_index(start, dynamic, end, index)

        self.predicted_mean = results.predict(
            start=start, end=end_dynamic, dynamic=dynamic, index=index
        )
        # None for numpy data
        self.row_labels = getattr(self.predicted_mean, "index", None)
        # one value per prediction: with a start after the sample, the
        # forecasts before start are not predictions
        self.endog = np.full(end_dynamic - start + 1, np.nan)
        # the observed values of the in-sample periods, also of those that
        # are predicted dynamically
        if start <= end:
            self.endog[0 : (end - start + 1)] = results.data.endog[start : (end + 1)]
        self.model = Bunch(
            data=results.model.data.__class__(
                endog=self.endog, predict_dates=self.row_labels
            )
        )

        if self.method == "simulated":
            # a single path has no variance (ddof=1) and gives no interval
            simulate_repetitions = int_like(
                simulate_repetitions, "simulate_repetitions"
            )
            if not simulate_repetitions >= 2:
                raise ValueError(
                    "simulate_repetitions must be at least 2 for simulated "
                    f"prediction intervals, got {simulate_repetitions}"
                )

            sim_results = []
            # first, perform "non-dynamic" simulations, i.e., simulations of
            # only one step, based on the previous step
            if nsmooth > 0:
                if start_smooth == 0:
                    anchor = "start"
                else:
                    anchor = start_smooth - 1
                for i in range(nsmooth):
                    sim_results.append(
                        results.simulate(
                            1,
                            anchor=anchor,
                            repetitions=simulate_repetitions,
                            **simulate_kwargs,
                        )
                    )
                    # anchor
                    anchor = start_smooth + i
            if ndynamic:
                sim_results.append(
                    results.simulate(
                        ndynamic,
                        anchor=anchor_dynamic,
                        repetitions=simulate_repetitions,
                        **simulate_kwargs,
                    )
                )
            # when we are doing out of sample only prediction, start > end + 1,
            # and we only keep the simulations from start on, as in predict
            ndiscard = max(start - (end + 1), 0)
            if sim_results and isinstance(sim_results[0], pd.DataFrame):
                self.simulation_results = pd.concat(sim_results, axis=0).iloc[ndiscard:]
            else:
                self.simulation_results = np.concatenate(sim_results, axis=0)[ndiscard:]
            # ddof=1 is the default of pandas, but not of numpy. The wrapper
            # attaches the index, which can be given to get_prediction.
            self.forecast_variance = np.asarray(
                self.simulation_results.var(axis=1, ddof=1)
            )
        else:  # method == 'exact'
            steps = np.ones(ndynamic + nsmooth)
            if ndynamic > 0:
                steps[(start_dynamic - min(start_dynamic, start)) :] = range(
                    1, ndynamic + 1
                )
            # when we are doing out of sample only prediction,
            # start > end + 1, and
            # we only want to output beginning at start
            if start > end + 1:
                ndiscard = start - (end + 1)
                steps = steps[ndiscard:]
            self.forecast_variance = results.mse * results._relative_forecast_variance(
                steps
            )

    @property
    def var_pred_mean(self):
        """
        The variance of the predicted mean

        .. versionchanged:: 0.16.0

           This is a Series with the index of ``predicted_mean`` for pandas
           data also if the method is "exact".
        """
        return self.forecast_variance

    def pred_int(self, alpha=0.05):
        """
        Calculates prediction intervals for the forecasted values

        Parameters
        ----------
        alpha : float, optional
            The significance level for the prediction interval. Default is
            0.05, that is, a 95% prediction interval.

        Returns
        -------
        ndarray or DataFrame
            The array or DataFrame of lower and upper prediction intervals,
            with one row per forecast period. Returns a DataFrame with
            columns labeled by `alpha` if the original data was a pandas
            object, otherwise an ndarray.
        """

        if self.method == "simulated":
            simulated_upper_pi = np.quantile(
                self.simulation_results, 1 - alpha / 2, axis=1
            )
            simulated_lower_pi = np.quantile(self.simulation_results, alpha / 2, axis=1)
            pred_int = np.vstack((simulated_lower_pi, simulated_upper_pi)).T
        else:
            q = norm.ppf(1 - alpha / 2)
            half_interval_size = q * np.sqrt(self.forecast_variance)
            pred_int = np.vstack(
                (
                    self.predicted_mean - half_interval_size,
                    self.predicted_mean + half_interval_size,
                )
            ).T

        if self.use_pandas:
            pred_int = pd.DataFrame(pred_int, index=self.row_labels)
            names = [
                f"lower PI (alpha={alpha:f})",
                f"upper PI (alpha={alpha:f})",
            ]
            pred_int.columns = names
        return pred_int

    def summary_frame(self, endog=0, alpha=0.05):
        """
        Summarize the mean prediction and prediction intervals in a DataFrame

        Parameters
        ----------
        endog : int, optional
            Index of the endogenous variable. Unused, since ETS models have
            a single endogenous variable; present for compatibility with the
            state space prediction API. Default is 0.
        alpha : float, optional
            The significance level for the prediction interval. Default is
            0.05, that is, a 95% prediction interval.

        Returns
        -------
        DataFrame
            DataFrame containing the columns `mean`, `pi_lower`, and
            `pi_upper`, and, when ``method='simulated'``, `mean_numerical`
            (the average of the simulated paths).
        """
        pred_int = np.asarray(self.pred_int(alpha=alpha))
        to_include = {}
        to_include["mean"] = self.predicted_mean
        if self.method == "simulated":
            # the simulations are labelled with the model's index, not with
            # an index given to get_prediction
            to_include["mean_numerical"] = np.mean(
                np.asarray(self.simulation_results), axis=1
            )
        to_include["pi_lower"] = pred_int[:, 0]
        to_include["pi_upper"] = pred_int[:, 1]

        res = pd.DataFrame(
            to_include, index=self.row_labels, columns=list(to_include.keys())
        )
        return res


class PredictionResultsWrapper(wrap.ResultsWrapper):
    _attrs = {
        "predicted_mean": "dates",
        "endog": "dates",
        "forecast_variance": "dates",
        "var_pred_mean": "dates",
    }
    _wrap_attrs = wrap.union_dicts(_attrs)

    _methods = {}
    _wrap_methods = wrap.union_dicts(_methods)


wrap.populate_wrapper(PredictionResultsWrapper, PredictionResults)
