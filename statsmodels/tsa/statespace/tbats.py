"""
Trigonometric seasonal, Box-Cox, ARMA errors, trend and seasonal (TBATS) model

Author: Leoyzen Liu
License: Simplified-BSD
"""

import numpy as np
import pandas as pd
from scipy.linalg import block_diag
from scipy.special import expit, logit

from statsmodels.base.data import PandasData
from statsmodels.base.transform import BoxCox
import statsmodels.base.wrapper as wrap
from statsmodels.iolib.summary import forg
from statsmodels.iolib.table import SimpleTable
from statsmodels.iolib.tableformatting import fmt_params
from statsmodels.tools._decorators import cache_readonly
from statsmodels.tools._lstsq import QRSVD
from statsmodels.tools.docstring_helpers import Appender
from statsmodels.tools.validation import (
    array_like,
    bool_like,
    float_like,
    int_like,
    is_int_like,
    string_like,
)
from statsmodels.tsa.statespace.tools import (
    constrain_stationary_univariate,
    unconstrain_stationary_univariate,
)

from .innovations import InnovationsMLEModel
from .kalman_filter import MEMORY_CONSERVE, MEMORY_NO_FORECAST
from .mlemodel import MLEModel, MLEResults, MLEResultsWrapper, _handle_args

# Bounds of the damping parameter
_PHI_BOUNDS = (0.8, 1.0)

_box_cox = BoxCox()


def _constrain_bound(x, lower, upper):
    return expit(x) * (upper - lower) + lower


def _unconstrain_bound(x, lower, upper):
    return logit((x - lower) / (upper - lower))


def _trigonometric_seasonal(periods, harmonics):
    # Design and transition blocks of the trigonometric seasonal states,
    # ordered as s_1, ..., s_k, s*_1, ..., s*_k for each period
    design = []
    transition = []
    for m, k in zip(periods, harmonics, strict=True):
        design.append(np.r_[np.ones(k), np.zeros(k)])
        lmbda = 2 * np.pi * np.arange(1, k + 1) / m
        c = np.diag(np.cos(lmbda))
        s = np.diag(np.sin(lmbda))
        transition.append(np.block([[c, s], [-s, c]]))
    return np.concatenate(design), block_diag(*transition)


def _seed_regressors(w, D, nobs):
    # Rows w' D^t, t = 0, ..., nobs - 1, by repeated doubling
    out = w[None, :]
    power = D
    while out.shape[0] < nobs:
        out = np.concatenate([out, out @ power])
        power = power @ power
    return out[:nobs]


class TBATSModel(InnovationsMLEModel):
    r"""
    Trigonometric seasonal, Box-Cox, ARMA errors, trend and seasonal model

    .. versionadded:: 0.16.0

    Parameters
    ----------
    endog : array_like
        The observed time-series process :math:`y`.
    periods : array_like, optional
        The lengths of the seasonal periods, which need not be integers. Each
        must be larger than 2. The default is a model without seasonality.
    harmonics : array_like of int, optional
        The number of harmonics :math:`k_i` of each seasonal period. Required
        if `periods` is given, with one value for each period, and
        :math:`2 k_i` must be smaller than the period.
    order : tuple of int, optional
        The order (p, q) of the ARMA model of the errors. Default is (0, 0).
    trend : bool, optional
        Whether to include a trend. Default is False.
    damped_trend : bool, optional
        Whether to damp the trend. Requires `trend`. Default is False.
    box_cox : bool, optional
        Whether to estimate a Box-Cox transformation of `endog`, which must
        then be positive. Default is False.
    box_cox_bounds : tuple of float, optional
        The lower and upper bound of the Box-Cox parameter. Default is
        (0, 1).
    initialization_method : {"concentrated", "known"}, optional
        How the initial (seed) states are set. "concentrated" (the default)
        computes them by least squares at each set of parameters, as in
        De Livera, Hyndman and Snyder (2011), so that the likelihood is
        concentrated with respect to them. "known" uses `initial_state`.
    initial_state : array_like, optional
        The initial level, trend and seasonal states, in the order of
        ``state_names``, without the ARMA states, which start at zero.
        Required if `initialization_method` is "known".
    concentrate_scale : bool, optional
        Whether to concentrate the variance of the errors out of the
        likelihood. Default is True.
    enforce_stationarity : bool, optional
        Whether to transform the AR parameters to enforce stationarity of the
        AR component of the errors. Default is True.
    enforce_invertibility : bool, optional
        Whether to transform the MA parameters to enforce invertibility of
        the MA component of the errors. Default is True.
    check_admissible : bool, optional
        Whether the loglikelihood is -inf at parameters for which the model
        is not forecastable, that is, at which an eigenvalue of the discount
        matrix :math:`D = F - g w'` has a modulus of 1.01 or more. Default is
        True.
    period_names : sequence of str, optional
        The names of the seasonal periods, used in the parameter and state
        names. Default is "seasonal" for one period and "seasonal1",
        "seasonal2", ... for more.
    dates : array_like of datetime, optional
        An array-like object of datetime objects. If a pandas object is given
        for `endog`, it is assumed to have a DateIndex.
    freq : str, optional
        The frequency of the time-series. A pandas offset or 'B', 'D', 'W',
        'M', 'A', or 'Q'. This is optional if dates are given.

    See Also
    --------
    statsmodels.tsa.statespace.tbats.TBATSResults
    statsmodels.tsa.statespace.exponential_smoothing.ExponentialSmoothing
    statsmodels.tsa.exponential_smoothing.ets.ETSModel

    Notes
    -----
    The model is (see [1]_)

    .. math::

        y^{(\omega)}_t & = l_{t-1} + \phi b_{t-1}
            + \sum_{i=1}^{T} s^{(i)}_{t-1} + d_t \\
        l_t & = l_{t-1} + \phi b_{t-1} + \alpha d_t \\
        b_t & = \phi b_{t-1} + \beta d_t \\
        s^{(i)}_t & = \sum_{j=1}^{k_i} s^{(i)}_{j,t} \\
        s^{(i)}_{j,t} & = s^{(i)}_{j,t-1} \cos \lambda^{(i)}_j
            + s^{*(i)}_{j,t-1} \sin \lambda^{(i)}_j + \gamma^{(i)}_1 d_t \\
        s^{*(i)}_{j,t} & = -s^{(i)}_{j,t-1} \sin \lambda^{(i)}_j
            + s^{*(i)}_{j,t-1} \cos \lambda^{(i)}_j + \gamma^{(i)}_2 d_t \\
        d_t & = \sum_{i=1}^p \varphi_i d_{t-i}
            + \sum_{i=1}^q \theta_i \varepsilon_{t-i} + \varepsilon_t

    where :math:`y^{(\omega)}_t` is the Box-Cox transformation of
    :math:`y_t` with parameter :math:`\omega`, :math:`l_t` is the level,
    :math:`b_t` the trend, :math:`s^{(i)}_t` the seasonal component of
    period :math:`m_i` with :math:`k_i` harmonics,
    :math:`\lambda^{(i)}_j = 2 \pi j / m_i`, :math:`d_t` an ARMA(p, q)
    process and :math:`\varepsilon_t \sim N(0, \sigma^2)`. Without
    `damped_trend`, :math:`\phi = 1`. The long-run trend of [1]_ is zero.

    The parameters are, in this order, the Box-Cox parameter ``lambda``,
    ``alpha``, ``beta``, ``phi``, ``gamma1.<period name>`` and
    ``gamma2.<period name>`` for each period, ``ar.L<i>``, ``ma.L<i>`` and,
    if the scale is not concentrated, ``sigma2``. The smoothing parameters
    are not restricted to (0, 1); instead, the loglikelihood is -inf when the
    model is not forecastable (see `check_admissible`). ``phi`` is restricted
    to (0.8, 1).

    The model is written in the innovations form of `InnovationsMLEModel`
    and filtered with the Kalman filter. The likelihood includes the Jacobian
    of the Box-Cox transformation, so it is the likelihood of the
    untransformed `endog`. With the concentrated initialization, the
    likelihood is the profile likelihood with respect to the seed states,
    which are counted as parameters in ``df_model`` (and so in the
    information criteria).

    The R function ``forecast::tbats`` [2]_ estimates the same model. With
    the same parameters and seed states, the errors, likelihood and
    forecasts agree. R does not re-estimate the seed states at the final
    parameters, so its seed states and likelihood differ from those of the
    concentrated initialization. ``forecast::tbats`` also selects the number
    of harmonics, the ARMA order and the components of the model; this model
    estimates the given specification.

    References
    ----------
    .. [1] De Livera, A. M., Hyndman, R. J. and Snyder, R. D. (2011).
       Forecasting time series with complex seasonal patterns using
       exponential smoothing. Journal of the American Statistical
       Association, 106(496), 1513-1527.
    .. [2] Hyndman, R. J. et al. forecast: Forecasting functions for time
       series and linear models. R package.

    Examples
    --------
    >>> import statsmodels.api as sm
    >>> from statsmodels.tsa.statespace.tbats import TBATSModel
    >>> data = sm.datasets.elec_equip.load().data
    >>> mod = TBATSModel(data, periods=[12], harmonics=[3], trend=True)
    >>> res = mod.fit(disp=False)
    >>> fcast = res.forecast(12)
    """

    def __init__(
        self,
        endog,
        periods=None,
        harmonics=None,
        order=(0, 0),
        trend=False,
        damped_trend=False,
        box_cox=False,
        box_cox_bounds=(0.0, 1.0),
        initialization_method="concentrated",
        initial_state=None,
        concentrate_scale=True,
        enforce_stationarity=True,
        enforce_invertibility=True,
        check_admissible=True,
        period_names=None,
        dates=None,
        freq=None,
    ):
        # Model options
        self.trend = bool_like(trend, "trend")
        self.damped_trend = bool_like(damped_trend, "damped_trend")
        if self.damped_trend and not self.trend:
            raise ValueError("damped_trend requires trend.")
        self.box_cox = bool_like(box_cox, "box_cox")
        self.concentrate_scale = bool_like(concentrate_scale, "concentrate_scale")
        self.enforce_stationarity = bool_like(
            enforce_stationarity, "enforce_stationarity"
        )
        self.enforce_invertibility = bool_like(
            enforce_invertibility, "enforce_invertibility"
        )
        self.check_admissible = bool_like(check_admissible, "check_admissible")
        self.initialization_method = string_like(
            initialization_method,
            "initialization_method",
            options=("concentrated", "known"),
        )

        bounds = array_like(box_cox_bounds, "box_cox_bounds", ndim=1, shape=(2,))
        lower = float_like(bounds[0], "box_cox_bounds")
        upper = float_like(bounds[1], "box_cox_bounds")
        if not lower < upper:
            raise ValueError(
                "box_cox_bounds must be (lower, upper) with lower < upper."
            )
        self.box_cox_bounds = (lower, upper)

        # ARMA order
        order = array_like(order, "order", ndim=1, shape=(2,), dtype=None)
        p = int_like(order[0], "order", strict=True)
        q = int_like(order[1], "order", strict=True)
        if p < 0 or q < 0:
            raise ValueError("The ARMA orders must be non-negative.")
        self.order = (p, q)

        # Seasonal periods and harmonics
        self.seasonal = periods is not None
        if self.seasonal:
            periods = array_like(periods, "periods", ndim=1)
            if periods.size == 0 or np.any(periods <= 2):
                raise ValueError("Each seasonal period must be larger than 2.")
            if harmonics is None:
                raise ValueError("harmonics is required if periods is given.")
            harmonics = array_like(harmonics, "harmonics", ndim=1, dtype=None)
            if harmonics.shape != periods.shape or not all(
                is_int_like(k) for k in harmonics
            ):
                raise ValueError("harmonics must have one integer for each period.")
            harmonics = harmonics.astype(np.intp)
            if np.any(harmonics < 1) or np.any(2 * harmonics >= periods):
                raise ValueError(
                    "Each number of harmonics k must be at least 1, with 2k "
                    "smaller than its period."
                )
            if period_names is None:
                if periods.size == 1:
                    period_names = ["seasonal"]
                else:
                    period_names = [
                        f"seasonal{i}" for i in range(1, periods.size + 1)
                    ]
            period_names = [str(name) for name in period_names]
            if len(period_names) != periods.size:
                raise ValueError("period_names must have one name for each period.")
        elif harmonics is not None or period_names is not None:
            raise ValueError("harmonics and period_names require periods.")
        else:
            periods = np.empty(0)
            harmonics = np.empty(0, dtype=np.intp)
            period_names = []
        self.periods = periods
        self.harmonics = harmonics
        self.period_names = period_names
        self.k_periods = periods.size
        self.k_harmonics = int(2 * np.sum(harmonics))

        # State layout: level, trend, seasonal, AR and MA states
        self._level_state_offset = 0
        self._trend_state_offset = 1 if self.trend else None
        self._seasonal_state_offset = 1 + self.trend
        self._ar_state_offset = self._seasonal_state_offset + self.k_harmonics
        self._ma_state_offset = self._ar_state_offset + p
        k_states = self._ma_state_offset + q
        # The states with a seed value; the ARMA states start at zero
        self.k_seed_states = self._ar_state_offset

        super().__init__(
            endog,
            k_states,
            initialization="known",
            constant=np.zeros(k_states + 1),
            stationary_cov=np.zeros((k_states + 1, k_states + 1)),
            dates=dates,
            freq=freq,
        )
        if self.k_endog != 1:
            raise ValueError("endog must be univariate.")
        endog = self.endog[:, 0]
        missing_endog = np.isnan(endog)
        if self.box_cox and not np.all(endog[~missing_endog] > 0):
            raise ValueError("box_cox requires positive endog.")
        if self.initialization_method == "concentrated" and np.any(missing_endog):
            raise ValueError(
                "The concentrated initialization does not allow missing values "
                'in endog. Use initialization_method="known".'
            )

        if self.initialization_method == "known":
            if initial_state is None:
                raise ValueError(
                    'initial_state is required if initialization_method is "known".'
                )
            initial_state = array_like(
                initial_state, "initial_state", ndim=1, shape=(self.k_seed_states,)
            )
        elif initial_state is not None:
            raise ValueError('initial_state requires initialization_method="known".')
        self.initial_state = initial_state
        self._seed_states = initial_state

        if self.box_cox:
            self._log_endog = np.where(missing_endog, 0.0, np.log(endog))
            self._box_cox_lambda = None

        if self.concentrate_scale:
            self.ssm.filter_concentrated = True
            self.ssm["state_cov", 0, 0] = 1.0

        self._setup_matrices()

        self._init_keys += [
            "periods",
            "harmonics",
            "order",
            "trend",
            "damped_trend",
            "box_cox",
            "box_cox_bounds",
            "initialization_method",
            "initial_state",
            "concentrate_scale",
            "enforce_stationarity",
            "enforce_invertibility",
            "check_admissible",
            "period_names",
            "dates",
            "freq",
        ]

    def _get_init_kwds(self):
        kwds = super()._get_init_kwds()
        if not self.seasonal:
            kwds["periods"] = None
            kwds["harmonics"] = None
            kwds["period_names"] = None
        return kwds

    @property
    def _res_classes(self):
        return {"fit": (TBATSResults, TBATSResultsWrapper)}

    def clone(self, endog, exog=None, **kwargs):
        """
        Clone the model with new data and optionally a new specification

        Parameters
        ----------
        endog : array_like
            The observed time-series process :math:`y`.
        exog : None
            Not supported; giving `exog` raises NotImplementedError.
        **kwargs
            Keyword arguments to pass to the new model constructor. Those
            that are not specified are copied from the specification of the
            current model.

        Returns
        -------
        TBATSModel
        """
        if exog is not None:
            raise NotImplementedError("TBATSModel does not support exog.")
        return self._clone_from_init_kwds(endog, **kwargs)

    def _setup_matrices(self):
        # The parts of w, F and g that do not depend on the parameters
        level = self._level_state_offset
        self["w", 0, level] = 1.0
        self["F", level, level] = 1.0
        if self.trend:
            i = self._trend_state_offset
            self["w", 0, i] = 1.0
            self["F", i - 1 : i + 1, i] = 1.0
        if self.seasonal:
            design, transition = _trigonometric_seasonal(self.periods, self.harmonics)
            s = slice(self._seasonal_state_offset, self._ar_state_offset)
            self["w", 0, s] = design
            self["F", s, s] = transition
        p, q = self.order
        for offset, n in ((self._ar_state_offset, p), (self._ma_state_offset, q)):
            if n:
                self["g", offset, 0] = 1.0
            for i in range(1, n):
                self["F", offset + i, offset + i - 1] = 1.0

    @property
    def state_names(self):
        """(list of str) The names of the states, with the innovation last."""
        names = ["level"]
        if self.trend:
            names.append("trend")
        for name, k in zip(self.period_names, self.harmonics, strict=True):
            names += [f"{name}.s{j}" for j in range(1, k + 1)]
            names += [f"{name}.s*{j}" for j in range(1, k + 1)]
        p, q = self.order
        names += [f"arma.d.L{i}" for i in range(p)]
        names += [f"arma.e.L{i}" for i in range(q)]
        # The hidden state of the innovations form
        names.append("innovation")
        return names

    @property
    def param_names(self):
        """(list of str) List of human readable parameter names."""
        names = []
        if self.box_cox:
            names.append("lambda")
        names.append("alpha")
        if self.trend:
            names.append("beta")
        if self.damped_trend:
            names.append("phi")
        for name in self.period_names:
            names += [f"gamma1.{name}", f"gamma2.{name}"]
        p, q = self.order
        names += [f"ar.L{i}" for i in range(1, p + 1)]
        names += [f"ma.L{i}" for i in range(1, q + 1)]
        if not self.concentrate_scale:
            names.append("sigma2")
        return names

    @property
    def _param_scale(self):
        # Scale of the parameters in the optimization, so that a step of the
        # optimizer changes each parameter by a sensible amount
        scale = []
        if self.box_cox:
            scale.append(0.001)
        scale.append(0.01)
        if self.trend:
            scale.append(0.01)
        if self.damped_trend:
            scale.append(0.01)
        scale += [1e-5] * 2 * self.k_periods
        scale += [0.1] * sum(self.order)
        if not self.concentrate_scale:
            scale.append(0.01)
        return np.array(scale)

    @property
    def start_params(self):
        """(array) Starting parameters for maximum likelihood estimation."""
        params = []
        endog = self.endog[:, 0]
        if self.box_cox:
            lower, upper = self.box_cox_bounds
            window = int(np.max(self.periods)) if self.seasonal else 4
            _, lmbda = _box_cox.transform_boxcox(
                endog[~np.isnan(endog)], bounds=(lower, upper), window_length=window
            )
            margin = 0.01 * (upper - lower)
            params.append(np.clip(lmbda, lower + margin, upper - margin))
        params.append(0.09)
        if self.trend:
            params.append(0.05)
        if self.damped_trend:
            params.append(0.98)
        params += [0.001] * 2 * self.k_periods
        params += [0.0] * sum(self.order)
        if not self.concentrate_scale:
            params.append(1.0 if self.box_cox else np.nanvar(endog))
        return np.array(params, dtype=float)

    @Appender(MLEModel.transform_params.__doc__)
    def transform_params(self, unconstrained):
        unconstrained = np.array(unconstrained, ndmin=1) * self._param_scale
        constrained = unconstrained.copy()
        i = 0
        if self.box_cox:
            constrained[i] = _constrain_bound(unconstrained[i], *self.box_cox_bounds)
            i += 1
        i += 1 + self.trend
        if self.damped_trend:
            constrained[i] = _constrain_bound(unconstrained[i], *_PHI_BOUNDS)
            i += 1
        i += 2 * self.k_periods
        p, q = self.order
        if p and self.enforce_stationarity:
            constrained[i : i + p] = constrain_stationary_univariate(
                unconstrained[i : i + p]
            )
        i += p
        if q and self.enforce_invertibility:
            constrained[i : i + q] = -constrain_stationary_univariate(
                unconstrained[i : i + q]
            )
        i += q
        if not self.concentrate_scale:
            constrained[i] = unconstrained[i] ** 2
        return constrained

    @Appender(MLEModel.untransform_params.__doc__)
    def untransform_params(self, constrained):
        constrained = np.array(constrained, ndmin=1)
        unconstrained = constrained.copy()
        i = 0
        if self.box_cox:
            unconstrained[i] = _unconstrain_bound(constrained[i], *self.box_cox_bounds)
            i += 1
        i += 1 + self.trend
        if self.damped_trend:
            unconstrained[i] = _unconstrain_bound(constrained[i], *_PHI_BOUNDS)
            i += 1
        i += 2 * self.k_periods
        p, q = self.order
        if p and self.enforce_stationarity:
            unconstrained[i : i + p] = unconstrain_stationary_univariate(
                constrained[i : i + p]
            )
        i += p
        if q and self.enforce_invertibility:
            unconstrained[i : i + q] = unconstrain_stationary_univariate(
                -constrained[i : i + q]
            )
        i += q
        if not self.concentrate_scale:
            unconstrained[i] = constrained[i] ** 0.5
        return unconstrained / self._param_scale

    def _update_matrices(self, params):
        # Put the parameters into w, F, g and the state covariance
        i = 0
        if self.box_cox:
            lmbda = params[i]
            i += 1
            # Bind the transformed endog when lambda changes, also from a
            # complex lambda of complex-step differentiation to a real one
            last = self._box_cox_lambda
            if last is None or lmbda != last or np.iscomplexobj(lmbda) != np.iscomplexobj(last):
                endog, _ = _box_cox.transform_boxcox(self.endog[:, 0], lmbda)
                self.ssm.bind(endog)
                self._box_cox_lambda = lmbda
        alpha = params[i]
        i += 1
        if self.trend:
            beta = params[i]
            i += 1
        if self.damped_trend:
            phi = params[i]
            i += 1
        if self.seasonal:
            gammas = params[i : i + 2 * self.k_periods].reshape(-1, 2)
            i += 2 * self.k_periods
            gamma = np.concatenate(
                [
                    np.repeat(g, k)
                    for pair, k in zip(gammas, self.harmonics, strict=True)
                    for g in pair
                ]
            )
        p, q = self.order
        arma = params[i : i + p + q]
        i += p + q

        # Smoothing and damping parameters
        self["g", self._level_state_offset, 0] = alpha
        if self.trend:
            j = self._trend_state_offset
            self["g", j, 0] = beta
            if self.damped_trend:
                self["w", 0, j] = phi
                self["F", j - 1 : j + 1, j] = phi
        if self.seasonal:
            seasonal = slice(self._seasonal_state_offset, self._ar_state_offset)
            self["g", seasonal, 0] = gamma

        # The ARMA error d_t enters the measurement equation, the AR state and,
        # through the smoothing parameters, the level, trend and seasonal states
        if p + q:
            s = slice(self._ar_state_offset, self._ma_state_offset + q)
            self["w", 0, s] = arma
            self["F", self._level_state_offset, s] = alpha * arma
            if self.trend:
                self["F", self._trend_state_offset, s] = beta * arma
            if self.seasonal:
                self["F", seasonal, s] = gamma[:, None] * arma[None, :]
            if p:
                self["F", self._ar_state_offset, s] = arma

        # The variance of the innovation, the only random part of the
        # initial state
        if not self.concentrate_scale:
            self.ssm["state_cov", 0, 0] = params[i]
        stationary_cov = np.zeros(
            (self.k_states, self.k_states), dtype=self.ssm["state_cov"].dtype
        )
        stationary_cov[-1, -1] = self.ssm["state_cov", 0, 0]
        self.ssm.initialization.stationary_cov = stationary_cov

    def _compute_seed_states(self, complex_step=False):
        # De Livera et al. (2011), Section 3.4: with zero seed states the
        # one-step errors are y_tilde, and the seed states are the least
        # squares coefficients of y_tilde on the rows w' D^(t - 1)
        dtype = self.ssm["transition"].dtype
        self.ssm.initialization.constant = np.zeros(self.k_states, dtype=dtype)
        kfilter = self.ssm._filter(
            conserve_memory=MEMORY_CONSERVE & ~MEMORY_NO_FORECAST,
            complex_step=complex_step,
        )
        y_tilde = np.array(kfilter.forecast_error[0], copy=True)
        w = _seed_regressors(self["w"][0], self.D, self.nobs)
        w = w[:, : self.k_seed_states]
        if np.iscomplexobj(w) or np.iscomplexobj(y_tilde):
            # Solve without conjugation, so that the seed states are analytic
            # in the parameters, as complex-step differentiation requires
            return np.linalg.solve(w.T @ w, w.T @ y_tilde)
        return QRSVD(w).solve(y_tilde)

    @Appender(MLEModel.update.__doc__)
    def update(self, params, transformed=True, includes_fixed=False, complex_step=False):
        params = super().update(
            params, transformed=transformed, includes_fixed=includes_fixed
        )
        self._update_matrices(params)
        if self.initialization_method == "known":
            seeds = self.initial_state
        elif self.check_admissible and not self._check_admissible():
            # The seed states are not defined, and loglike is -inf
            seeds = np.zeros(self.k_seed_states)
        else:
            seeds = self._compute_seed_states(complex_step=complex_step)
        self._seed_states = seeds
        constant = np.zeros(self.k_states, dtype=np.result_type(seeds, params))
        constant[: self.k_seed_states] = seeds
        self.ssm.initialization.constant = constant
        return params

    def _box_cox_jacobian(self, params):
        # The log of the Jacobian of the Box-Cox transformation of each period
        jacobian = (params[0] - 1) * self._log_endog
        jacobian[: self.ssm.loglikelihood_burn] = 0
        return jacobian

    @Appender(MLEModel.loglike.__doc__)
    def loglike(self, params, *args, **kwargs):
        transformed, includes_fixed, complex_step, kwargs = _handle_args(
            MLEModel._loglike_param_names,
            MLEModel._loglike_param_defaults,
            *args,
            **kwargs,
        )
        params = self.handle_params(
            params, transformed=transformed, includes_fixed=includes_fixed
        )
        if self.check_admissible:
            self._update_matrices(params)
            if not self._check_admissible():
                return -np.inf
        llf = super().loglike(
            params,
            transformed=True,
            includes_fixed=True,
            complex_step=complex_step,
            **kwargs,
        )
        if self.box_cox:
            llf = llf + np.sum(self._box_cox_jacobian(params))
        return llf

    @Appender(MLEModel.loglikeobs.__doc__)
    def loglikeobs(
        self,
        params,
        transformed=True,
        includes_fixed=False,
        complex_step=False,
        **kwargs,
    ):
        params = self.handle_params(
            params, transformed=transformed, includes_fixed=includes_fixed
        )
        llf_obs = super().loglikeobs(
            params,
            transformed=True,
            includes_fixed=True,
            complex_step=complex_step,
            **kwargs,
        )
        if self.box_cox:
            llf_obs = llf_obs + self._box_cox_jacobian(params)
        return llf_obs

    def fit(self, start_params=None, method="nm", maxiter=None, **kwargs):
        """
        Fit the model by maximum likelihood

        Parameters
        ----------
        start_params : array_like, optional
            Initial guess of the parameters. Default is `start_params`.
        method : str, optional
            The optimizer, see `MLEModel.fit`. Default is "nm" (Nelder-Mead),
            since the likelihood is -inf at parameters that are not
            admissible.
        maxiter : int, optional
            The maximum number of iterations. Default is 1000 times the
            number of parameters.
        **kwargs
            Passed to `MLEModel.fit`.

        Returns
        -------
        TBATSResults
            The results of the fit.

        See Also
        --------
        statsmodels.tsa.statespace.mlemodel.MLEModel.fit
        """
        if maxiter is None:
            maxiter = 1000 * len(self.param_names)
        return super().fit(
            start_params=start_params, method=method, maxiter=maxiter, **kwargs
        )


class TBATSResults(MLEResults):
    """
    Results from fitting a TBATS model

    .. versionadded:: 0.16.0

    Parameters
    ----------
    model : TBATSModel
        The fitted model instance.
    params : ndarray
        The fitted parameters.
    filter_results : FilterResults or SmootherResults
        The output of the Kalman filter or smoother.
    cov_type : str, optional
        The type of covariance matrix estimator.
    **kwargs
        Passed to `MLEResults`.

    Attributes
    ----------
    initial_state : Series or ndarray
        The seed states at the parameters.
    specification : dict
        The options of the model.

    See Also
    --------
    statsmodels.tsa.statespace.tbats.TBATSModel
    statsmodels.tsa.statespace.mlemodel.MLEResults

    Notes
    -----
    `resid` are the one-step-ahead errors of the Box-Cox transformed
    `endog`. `fittedvalues`, `predict`, `forecast` and `simulate` are on the
    scale of `endog`: the inverse Box-Cox transformation of the values of the
    transformed model, which is the median, not the mean, of the forecast
    distribution. `get_prediction` and `get_forecast` are on the transformed
    scale; transform the bounds of their confidence intervals with the
    inverse Box-Cox transformation to get intervals for `endog`.
    """

    def __init__(self, model, params, filter_results, cov_type=None, **kwargs):
        super().__init__(model, params, filter_results, cov_type, **kwargs)

        seeds = np.real(np.asarray(model._seed_states))
        names = model.state_names[: model.k_seed_states]
        if isinstance(self.data, PandasData):
            self.initial_state = pd.Series(seeds, index=names, name="initial_state")
        else:
            self.initial_state = seeds
        self._box_cox_lambda = float(np.real(params[0])) if model.box_cox else None

        # The seed states are estimated with the concentrated initialization
        if model.initialization_method == "concentrated":
            self.df_model = self.df_model + model.k_seed_states
            self.df_resid = self.nobs_effective - self.df_model

        self.specification = {
            "periods": model.periods,
            "harmonics": model.harmonics,
            "order": model.order,
            "trend": model.trend,
            "damped_trend": model.damped_trend,
            "box_cox": model.box_cox,
            "initialization_method": model.initialization_method,
            "concentrate_scale": model.concentrate_scale,
        }

    def _untransform(self, x):
        if self._box_cox_lambda is None:
            return x
        return _box_cox.untransform_boxcox(x, self._box_cox_lambda)

    @cache_readonly
    def llf_obs(self):
        """
        (ndarray) The value of the log-likelihood function of each period.
        """
        llf_obs = super().llf_obs
        if self.model.box_cox:
            llf_obs = llf_obs + self.model._box_cox_jacobian(self.params)
        return llf_obs

    @cache_readonly
    def llf(self):
        """
        (float) The value of the log-likelihood function evaluated at `params`.
        """
        llf = super().llf
        if self.model.box_cox:
            llf = llf + np.sum(self.model._box_cox_jacobian(self.params))
        return llf

    @cache_readonly
    def fittedvalues(self):
        """
        (array) The one-step-ahead predictions on the scale of `endog`.
        """
        return self._untransform(super().fittedvalues)

    def _component_names(self):
        model = self.model
        names = ["level"]
        if model.trend:
            names.append("trend")
        names += list(model.period_names)
        if sum(model.order):
            names.append("arma_error")
        return names

    @cache_readonly
    def components(self):
        """
        (DataFrame or ndarray) The level, trend, seasonal and ARMA components

        The components of each period after its observation: the level, the
        trend, the sum of the seasonal states :math:`s_j` of each period and
        the ARMA error :math:`d_t`, on the scale of the Box-Cox transformed
        `endog`. Given the seed states, they are determined by the
        observations, so filtered and smoothed values are the same.
        """
        model = self.model
        # x_{t-1} of period t is the predicted state of period t, and x_t
        # that of period t + 1
        states = np.real(self.filter_results.predicted_state[:-1].T)
        current = states[1:]
        out = [current[:, model._level_state_offset]]
        if model.trend:
            out.append(current[:, model._trend_state_offset])
        offset = model._seasonal_state_offset
        for k in model.harmonics:
            out.append(current[:, offset : offset + k].sum(axis=1))
            offset += 2 * k
        p, q = model.order
        if p + q:
            start = (
                model.box_cox + 1 + model.trend + model.damped_trend
                + 2 * model.k_periods
            )
            arma = np.real(self.params[start : start + p + q])
            s = slice(model._ar_state_offset, model._ma_state_offset + q)
            error = np.real(self.filter_results.forecasts_error[0])
            out.append(states[:-1, s] @ arma + error)
        out = np.column_stack(out)
        if isinstance(self.data, PandasData):
            return pd.DataFrame(
                out, index=self.data.row_labels, columns=self._component_names()
            )
        return out

    @Appender(MLEResults.predict.__doc__)
    def predict(
        self,
        start=None,
        end=None,
        dynamic=False,
        information_set="predicted",
        signal_only=False,
        **kwargs,
    ):
        prediction = super().predict(
            start=start,
            end=end,
            dynamic=dynamic,
            information_set=information_set,
            signal_only=signal_only,
            **kwargs,
        )
        return self._untransform(prediction)

    @Appender(MLEResults.simulate.__doc__)
    def simulate(self, nsimulations, *args, **kwargs):
        sim = super().simulate(nsimulations, *args, **kwargs)
        return self._untransform(sim)

    def _model_name(self):
        model = self.model
        lmbda = f"{self._box_cox_lambda:.3f}" if model.box_cox else "1"
        phi = "-"
        if model.damped_trend:
            phi = f"{np.real(self.params[model.param_names.index('phi')]):.3f}"
        p, q = model.order
        name = f"TBATS({lmbda}, {{{p},{q}}}, {phi}"
        if model.seasonal:
            seasons = ", ".join(
                f"<{m:g},{k}>"
                for m, k in zip(model.periods, model.harmonics, strict=True)
            )
            name += f", {{{seasons}}}"
        return name + ")"

    @Appender(MLEResults.summary.__doc__)
    def summary(self, alpha=0.05, start=None):
        summary = super().summary(alpha=alpha, start=start, model_name=self._model_name())
        model = self.model
        names = model.state_names[: model.k_seed_states]
        header = [f"initialization method: {model.initialization_method}"]
        data = [[forg(value, prec=4)] for value in np.asarray(self.initial_state)]
        summary.tables.append(SimpleTable(data, header, names, txt_fmt=fmt_params))
        return summary

    def plot_components(
        self, observed=True, resid=True, figsize=None, legend_loc="upper left"
    ):
        """
        Plot the components of the model

        Parameters
        ----------
        observed : bool, optional
            Whether to plot the observed series and the one-step-ahead
            predictions. Default is True.
        resid : bool, optional
            Whether to plot the residuals. Default is True.
        figsize : tuple of float, optional
            The size of the figure.
        legend_loc : str, optional
            The location of the legends. Default is "upper left".

        Returns
        -------
        Figure
            The figure, with one plot for each component.
        """
        from statsmodels.graphics.utils import _import_mpl

        plt = _import_mpl()
        observed = bool_like(observed, "observed")
        resid = bool_like(resid, "resid")
        names = self._component_names()
        components = np.asarray(self.components)
        if isinstance(self.data, PandasData):
            index = self.data.row_labels
        else:
            index = np.arange(self.nobs)
        k_plots = observed + len(names) + resid
        fig, axes = plt.subplots(
            k_plots, 1, figsize=figsize, sharex=True, squeeze=False
        )
        axes = list(axes[:, 0])
        if observed:
            ax = axes.pop(0)
            ax.plot(index, self.model.endog[:, 0], color="k", label="Observed")
            ax.plot(
                index,
                np.asarray(self.fittedvalues),
                label="One-step-ahead predictions",
            )
            ax.legend(loc=legend_loc)
            ax.set_title("Predicted vs observed")
        for i, name in enumerate(names):
            ax = axes.pop(0)
            ax.plot(index, components[:, i])
            ax.set_title(f"{name} component")
        if resid:
            ax = axes.pop(0)
            ax.vlines(index, 0, np.asarray(self.resid), color="C0", label="Residuals")
            ax.legend(loc=legend_loc)
            ax.set_title("Residuals")
        fig.tight_layout()
        return fig


class TBATSResultsWrapper(MLEResultsWrapper):
    _attrs = {}
    _wrap_attrs = wrap.union_dicts(MLEResultsWrapper._wrap_attrs, _attrs)
    _methods = {}
    _wrap_methods = wrap.union_dicts(MLEResultsWrapper._wrap_methods, _methods)


wrap.populate_wrapper(TBATSResultsWrapper, TBATSResults)
