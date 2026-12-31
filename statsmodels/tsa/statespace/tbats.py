"""
Trigonometric seasonal, Box-Cox, ARMA errors, trend and seasonal (TBATS) model

Author: Leoyzen Liu
License: Simplified-BSD
"""

from contextlib import contextmanager
from copy import copy
import warnings

import numpy as np
import pandas as pd
from scipy.linalg import block_diag
from scipy.stats import norm

from statsmodels.base.data import PandasData
from statsmodels.base.transform import BoxCox
import statsmodels.base.wrapper as wrap
from statsmodels.iolib.summary import forg
from statsmodels.iolib.table import SimpleTable
from statsmodels.iolib.tableformatting import fmt_params
from statsmodels.tools._decorators import cache_readonly
from statsmodels.tools._lstsq import QRSVD, default_rcond
from statsmodels.tools._validation import (
    array_like,
    bool_like,
    dict_like,
    float_like,
    int_like,
    is_int_like,
    match_by_labels,
    string_like,
)
from statsmodels.tools.docstring_helpers import Appender
from statsmodels.tools.parallel import parallel_func
from statsmodels.tools.rng_qrng import check_random_state
from statsmodels.tools.sm_exceptions import (
    ConvergenceWarning,
    EstimationWarning,
    SingularMatrixWarning,
    SpecificationWarning,
    ValueWarning,
    _stacklevel_outside_statsmodels,
)
from statsmodels.tools.tools import Bunch
from statsmodels.tsa.arima.estimators.hannan_rissanen import hannan_rissanen
from statsmodels.tsa.statespace.tools import (
    constrain_stationary_univariate,
    unconstrain_stationary_univariate,
)

from ._tbats import _innovations_errors as _compiled_innovations_errors
from .innovations import _UNIT_CIRCLE_GROWTH, InnovationsMLEModel
from .kalman_filter import (
    MEMORY_CONSERVE,
    MEMORY_NO_FILTERED_COV,
    MEMORY_NO_FORECAST,
    MEMORY_NO_PREDICTED_COV,
    MEMORY_NO_SMOOTHING,
)
from .mlemodel import (
    MLEModel,
    MLEResults,
    MLEResultsWrapper,
    PredictionResults,
    PredictionResultsWrapper,
    _handle_args,
)

# Bounds of the damping parameter
_PHI_BOUNDS = (0.8, 1.0)
# The transformation of the ARMA parameters, x / sqrt(1 + x**2), is flat for
# large x, where an optimizer can drift until x overflows and the parameters
# are nan, so its argument is limited. 1e4 is within 5e-9 of the unit circle.
_ARMA_BOUND = 1e4
# The growth of an eigenvalue of D over the sample above which rounding errors
# dominate the least squares seed states
_MAX_SEED_GROWTH = 1e8
# The factors of the smoothing parameters that move parameters that are not
# admissible inside of the region. At zero, the largest eigenvalue of D is 1.
_SHRINK_FACTORS = (1.0, 1 - 1e-6, 0.999, 0.99, 0.9, *0.5 ** np.arange(1, 11), 0.0)

# The start values of alpha, of which the one with the largest likelihood is
# used, and the ratios of the start values of beta and gamma to it: the trend
# and the seasonal components change more slowly than the level
_START_ALPHA = (0.1, 1.0)
_START_BETA_RATIO = 0.1
_START_GAMMA_RATIO = 0.01
# The values of alpha to start from, with larger values of gamma, for a
# seasonal pattern that changes quickly. The likelihood can have a second
# maximum there.
_START_ALPHA_SEASONAL = (0.1, 0.3, 0.6)
# The tolerance of the parameters, on their scales, of the quick fits of the
# candidate models in the selection
_SCREEN_XTOL = 0.01
# The largest number of harmonics of a period that the selection tries unless
# max_harmonics is given. The AIC of a few years of daily data falls up to more
# than 100 harmonics of the annual period, whose forecasts are not better than
# those of a few, and which take minutes to fit.
_MAX_HARMONICS = 24

_box_cox = BoxCox()


def _constrain_bound(x, lower, upper):
    # A bounded parameter is optimized on its own scale, and is on its bound
    # outside of it, where loglike subtracts a penalty (see
    # TBATS._bound_penalty). A logistic map would make the likelihood
    # flat near the bound, where Nelder-Mead does not converge.
    if np.real(x) < lower:
        return lower
    if np.real(x) > upper:
        return upper
    return x


def _unconstrain_bound(x, lower, upper):
    return np.clip(x, lower, upper)


def _clip_arma(x):
    # Complex values, of complex-step derivatives, are not limited
    if np.iscomplexobj(x):
        return x
    return np.clip(x, -_ARMA_BOUND, _ARMA_BOUND)


def _box_cox_transform(x, lmbda):
    # The Box-Cox transformation as an analytic function of lmbda, also at 0
    # where it is log(x). BoxCox.transform_boxcox returns log(x) for lmbda
    # within 1e-8 of 0, which drops the derivative of complex-step
    # differentiation.
    log_x = np.log(x)
    z = lmbda * log_x
    # The series of expm1(z) / z to z^5, which is exact to double precision
    # for |z| < 0.01, where the derivative of the ratio loses digits
    series = 1 + z / 2 * (1 + z / 3 * (1 + z / 4 * (1 + z / 5 * (1 + z / 6))))
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(np.abs(z) < 0.01, log_x * series, np.expm1(z) / lmbda)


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
    # Rows w' D^t, t = 0, ..., nobs - 1, by repeated doubling: the rows
    # m, ..., 2m - 1 are the rows 0, ..., m - 1 times D^m
    out = np.empty((nobs, w.shape[0]), dtype=np.result_type(w, D))
    out[0] = w
    rows = 1
    power = D
    while rows < nobs:
        n = min(rows, nobs - rows)
        out[rows : rows + n] = out[:n] @ power
        rows += n
        power = power @ power
    return out


def _innovations_errors(y, w, F, g, x0):
    r"""
    One-step errors of an innovations state space model

    Reference implementation of the recursion

    .. math::

        e_t & = y_t - w' x_{t-1} \\
        x_t & = F x_{t-1} + g e_t

    Parameters
    ----------
    y : ndarray
        The observations, without missing values, shape (nobs,).
    w : ndarray
        The measurement vector, shape (k,).
    F : ndarray
        The transition matrix, shape (k, k).
    g : ndarray
        The persistence vector, shape (k,).
    x0 : ndarray
        The initial state, shape (k,).

    Returns
    -------
    ndarray
        The errors e_1, ..., e_n, complex if any input is.

    """
    dtype = np.result_type(y, w, F, g, x0)
    errors = np.empty(y.shape[0], dtype=dtype)
    x = np.array(x0, dtype=dtype)
    for t in range(y.shape[0]):
        e = y[t] - w @ x
        errors[t] = e
        x = F @ x + g * e
    return errors


def _solve_seeds(regressors, y_tilde, rank):
    # The least squares seed states, and half of the log of the determinant of
    # X'X on the space that the regressors X identify, which has dimension
    # rank: the columns of a BATS model are collinear for any parameters
    if not (np.iscomplexobj(regressors) or np.iscomplexobj(y_tilde)):
        solver = QRSVD(regressors)
        with np.errstate(divide="ignore"):
            log_det = np.sum(np.log(solver.singular_values[:rank]))
        return solver.solve(y_tilde), log_det
    # Solve without conjugation, so that the seed states are analytic in the
    # parameters, as complex-step differentiation requires, in a real basis of
    # the directions that the regressors identify
    _, s, vt = np.linalg.svd(np.real(regressors), full_matrices=False)
    keep = s > default_rcond(*regressors.shape) * s[0]
    basis = vt[keep].T / s[keep]
    w = regressors @ basis
    cross = w.T @ w
    log_det = np.sum(np.log(s[keep])) + 0.5 * np.log(np.linalg.det(cross))
    return basis @ np.linalg.solve(cross, w.T @ y_tilde), log_det


def _innovations_loglike(
    model, params, errors=_innovations_errors, update=True, marginal=False
):
    r"""
    Loglikelihood of a TBATS model from the recursion of the errors

    Reference implementation of ``TBATS.loglike`` without the Kalman
    filter, for endog without missing values.

    Parameters
    ----------
    model : TBATS
        The model.
    params : ndarray
        The transformed parameters, including any fixed ones.
    errors : callable, optional
        The recursion of the errors: `_innovations_errors` (default) or the
        compiled `_tbats._innovations_errors`, which takes C-contiguous
        float64 arrays.
    update : bool, optional
        Whether to put the parameters into the matrices of the model and to
        check that it is admissible. False if the caller has done it.
    marginal : bool, optional
        Whether to return the marginal loglikelihood, see the Notes.

    Returns
    -------
    float
        The loglikelihood, without the Jacobian of the Box-Cox
        transformation. -inf if the model is not admissible.

    Notes
    -----
    The errors are linear in the initial state, :math:`e_t = \tilde{y}_t -
    w' D^{t-1} x_0`, where :math:`\tilde{y}_t` are the errors of the
    recursion from :math:`x_0 = 0` and :math:`D = F - g w'`. One pass of the
    recursion gives :math:`\tilde{y}_t`, the concentrated seed states are
    the least squares coefficients of :math:`\\tilde{y}_t` on the rows
    :math:`w' D^{t-1}`, and the errors follow without a second pass.

    With a flat prior of the seed states, the marginal likelihood of a model
    with r seed states and regressors X of these rows is that of n - r
    observations with the same sum of squared errors, times
    :math:`|X'X|^{-1/2}`. It is the restricted likelihood of a regression with
    correlated errors. A variance that is a parameter is not integrated: the
    loglikelihood is lower than its largest value by the same amount as the
    concentrated likelihood, so that the estimate is the concentrated scale.
    """
    if update:
        model._update_matrices(params)
        if model.check_admissible and not model._check_admissible():
            return -np.inf
    y = np.ascontiguousarray(model.ssm.endog[0])
    if np.any(np.isnan(y)):
        raise ValueError("The recursion does not allow missing values in endog.")
    w, F, g = (np.ascontiguousarray(a) for a in model._innovations_matrices())
    k = w.shape[0]
    # The errors of the recursion from a zero initial state
    y_tilde = errors(y, w, F, g, np.zeros(k))
    # The rows w' D^(t-1)
    regressors = _seed_regressors(w, model.D, model.nobs)
    fixed = model._fixed_seeds()
    if fixed is not None:
        x0 = np.asarray(fixed)
        if not np.all(np.isfinite(x0)):
            return -np.inf
        regressors = regressors[:, : x0.shape[0]]
    else:
        regressors = regressors[:, : model.k_seed_states]
        rank = model._seed_rank()
        x0, log_det = _solve_seeds(regressors, y_tilde, rank)
    resid = y_tilde - regressors @ x0

    burn = model.ssm.loglikelihood_burn
    resid = resid[burn:]
    nobs = resid.shape[0]
    sse = np.sum(resid**2)
    concentrated = -0.5 * nobs * (np.log(2 * np.pi) + np.log(sse / nobs) + 1)
    llf = concentrated
    if not model.concentrate_scale:
        scale = params[-1]
        llf = -0.5 * nobs * np.log(2 * np.pi * scale) - 0.5 * sse / scale
    if marginal:
        n = nobs - rank
        llf = llf - concentrated - log_det
        llf = llf - 0.5 * n * (np.log(2 * np.pi) + np.log(sse / n) + 1)
        if np.isnan(llf):
            return -np.inf
    return llf


def _plot_index(index):
    # matplotlib plots dates, not periods
    if isinstance(index, pd.PeriodIndex):
        return index.to_timestamp()
    return index


def _seeds_to_original(seeds, lmbda):
    # The inverse Box-Cox transformation of forecast::InvBoxCox, which keeps
    # the sign of lmbda * x + 1, for the seed states of
    # initialization_method="start"
    if lmbda == 0:
        return np.exp(seeds)
    base = lmbda * seeds + 1
    return np.sign(base) * np.abs(base) ** (1 / lmbda)


def _seeds_from_original(values, lmbda):
    # The Box-Cox transformation of forecast::BoxCox, which keeps the sign of
    # x, as a function of lmbda that complex-step differentiation can use
    with np.errstate(divide="ignore", invalid="ignore"):
        if lmbda == 0:
            return np.log(values)
        out = _box_cox_transform(np.abs(values), lmbda)
        # -|x|^lmbda - 1 = -(|x|^lmbda - 1) - 2 for negative values
        return np.where(values > 0, out, -out - 2 / lmbda)


def _inv_box_cox(x, lmbda):
    # The inverse Box-Cox transformation. A value below the range of the
    # transformation, which the lower bound of a normal interval can be, maps
    # to the limit of the range (0 for lmbda > 0, infinity for lmbda < 0)
    if np.isclose(lmbda, 0.0):
        return np.exp(x)
    base = np.maximum(lmbda * np.asarray(x) + 1, 0.0)
    with np.errstate(divide="ignore"):
        return base ** (1 / lmbda)


def _untransform(x, lmbda):
    # The inverse Box-Cox transformation, which keeps pandas labels. Without a
    # transformation, lmbda is None.
    if lmbda is None:
        return x
    values = _inv_box_cox(np.asarray(x), lmbda)
    if isinstance(x, pd.Series):
        return pd.Series(values, index=x.index, name=x.name)
    if isinstance(x, pd.DataFrame):
        return pd.DataFrame(values, index=x.index, columns=x.columns)
    return values


def _inv_box_cox_mean(mean, var, lmbda):
    # The mean of the inverse Box-Cox transformation of a variable with the
    # given mean and variance, to second order: f(m) + f''(m) var / 2
    if np.isclose(lmbda, 0.0):
        return np.exp(mean) * (1 + var / 2)
    base = np.maximum(lmbda * np.asarray(mean) + 1, 0.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        curvature = (1 - lmbda) / (2 * base**2)
    return _inv_box_cox(mean, lmbda) * (1 + var * curvature)


def _inv_box_cox_derivative(x, lmbda):
    # The derivative of the inverse Box-Cox transformation
    if np.isclose(lmbda, 0.0):
        return np.exp(x)
    base = np.maximum(lmbda * np.asarray(x) + 1, 0.0)
    with np.errstate(divide="ignore"):
        return base ** (1 / lmbda - 1)


class TBATS(InnovationsMLEModel):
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
        :math:`2 k_i` must be smaller than the period. Harmonics of two
        periods with the same frequency, such as the first of 24 and the
        seventh of 168, cannot be told apart and only add parameters.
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
    initialization_method : {"concentrated", "start", "known"}, optional
        How the initial (seed) states are set. "concentrated" (the default)
        computes them by least squares at each set of parameters, as in
        De Livera, Hyndman and Snyder (2011), so that the likelihood is
        concentrated with respect to them, and `fit` maximizes their marginal
        likelihood, see the Notes. "start" computes them by least
        squares once, at `start_params`, and keeps them fixed, as R's
        ``forecast::tbats`` does at its own start values: fits are faster, but
        the likelihood is lower. With the Box-Cox
        transformation, as in R, they are fixed on the scale of `endog` and
        transformed with the Box-Cox parameter of each evaluation. "known"
        uses `initial_state`.
    initial_state : array_like, optional
        The initial states :math:`x_0`, in the order of ``state_names``:
        either the level, trend and seasonal states, with ARMA states that
        start at zero, or all of the states but the innovation. The values of
        a Series are matched to ``state_names`` by its labels, unless it has a
        default index. Required if `initialization_method` is "known".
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
        matrix :math:`D = F - g w'` grows by more than a factor of 10 over
        the sample, :math:`|\lambda|^{n} > 10`. `fit` with the concentrated
        initialization restricts them to the unit circle. Default is True.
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
    statsmodels.tsa.statespace.tbats.tbats_select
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

    With the concentrated initialization, `fit` maximizes the marginal
    likelihood of the parameters, which integrates the seed states with a flat
    prior, over the parameters for which the eigenvalues of :math:`D` are not
    outside of the unit circle. It is the restricted likelihood (REML) of a
    regression on the seed states. The likelihood that is maximized with
    respect to the seed states, as in [1]_, often has no maximum: with
    eigenvalues outside of the circle, the seed states can fit the first
    observations, and it increases up to any limit on the eigenvalues. Its
    estimates of the seasonal smoothing parameters are then too small or
    negative, and its forecast intervals too narrow.

    Estimates can be on the unit circle, for example with a seasonal smoothing
    parameter of zero, which is a seasonal pattern that does not change. Their
    standard errors assume a maximum inside of it and are not reliable.

    The model is written in the innovations form and filtered with the
    Kalman filter. The likelihood includes the Jacobian
    of the Box-Cox transformation, so it is the likelihood of the
    untransformed `endog`. With the concentrated initialization, `loglike`
    and the ``llf`` of the results are the likelihood at the least squares
    seed states, which are counted as parameters in ``df_model`` (and so in the
    information criteria). They can be compared between models with different
    seed states, unlike the marginal likelihood, which the objective in
    ``mle_retvals`` is. Parameters other than the estimates can have a larger
    ``llf``. ``df_model`` counts every seed state, although a constant can move
    between the level and the seasonal states of `BATS`, so that it counts
    one more than the free values for each period there.

    The R function ``forecast::tbats`` [2]_ estimates the same model. With
    the same parameters and seed states, the errors, likelihood and
    forecasts agree. R does not re-estimate the seed states at the final
    parameters, so its seed states and likelihood differ from those of the
    concentrated initialization. ``forecast::tbats`` also selects the number
    of harmonics, the ARMA order and the components of the model; this model
    estimates the given specification, and `tbats_select` selects one.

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
    >>> from statsmodels.tsa.statespace.tbats import TBATS
    >>> data = sm.datasets.elec_equip.load().data
    >>> mod = TBATS(data, periods=[12], harmonics=[3], trend=True)
    >>> res = mod.fit(disp=False)
    >>> fcast = res.forecast(12)
    """

    def __init__(
        self,
        endog,
        periods=None,
        harmonics=None,
        *,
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
        # Whether loglike is the marginal likelihood, see _marginal_likelihood
        self._marginal = False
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
            options=("concentrated", "start", "known"),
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
        periods, harmonics, period_names = self._check_seasonal(
            periods, harmonics, period_names
        )
        self.periods = periods
        self.harmonics = harmonics
        self.period_names = period_names
        self.k_periods = periods.size
        # The design, transition and gamma of each seasonal component
        self._seasonal_blocks = [
            self._seasonal_block(i, period, k)
            for i, (period, k) in enumerate(self._period_specs())
        ]
        # The columns of TBATSResults.components
        names = ["level", "trend", "arma_error", *period_names]
        if len(set(names)) < len(names):
            raise ValueError(
                "period_names must be distinct, and different from the names of "
                'the other components, "level", "trend" and "arma_error".'
            )
        self.k_gamma = self._n_gamma * self.k_periods
        self.k_harmonics = sum(block[0].size for block in self._seasonal_blocks)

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
        if np.any(np.isinf(endog)):
            raise ValueError("endog must not have infinite values.")
        missing_endog = np.isnan(endog)
        self._has_missing = bool(np.any(missing_endog))
        if self.box_cox and not np.all(endog[~missing_endog] > 0):
            raise ValueError("box_cox requires positive endog.")
        if self.initialization_method != "known" and np.any(missing_endog):
            raise ValueError(
                f'initialization_method="{self.initialization_method}" does not '
                'allow missing values in endog. Use initialization_method="known".'
            )

        if self.initialization_method == "known":
            if initial_state is None:
                raise ValueError(
                    'initial_state is required if initialization_method is "known".'
                )
            labelled = initial_state
            initial_state = array_like(labelled, "initial_state", ndim=1)
            if initial_state.shape[0] not in (self.k_seed_states, k_states):
                raise ValueError(
                    f"initial_state must have {self.k_seed_states} elements "
                    f"(the seed states) or {k_states} (all of the states but "
                    f"the innovation), got {initial_state.shape[0]}."
                )
            match = match_by_labels(
                labelled,
                names=["initial_state"],
                reference=self.state_names[: initial_state.shape[0]],
                reference_name="the state names",
                always=True,
            )
            initial_state = array_like(match.arrays[0], "initial_state", ndim=1)
        elif initial_state is not None:
            raise ValueError('initial_state requires initialization_method="known".')
        self.initial_state = initial_state
        self._seed_states = initial_state
        # Whether the seed states count as parameters. Known ones do if they
        # are the estimates of other results, see TBATSResults._apply
        self._seeds_estimated = self.initialization_method != "known"

        if self.box_cox:
            self._log_endog = np.where(missing_endog, 0.0, np.log(endog))
            self._box_cox_lambda = None

        if self.concentrate_scale:
            self.ssm.filter_concentrated = True
            self.ssm["state_cov", 0, 0] = 1.0

        self._setup_matrices()
        # The seed states of initialization_method="start", computed once all
        # of the model is set up, and with Box-Cox, their values on the scale
        # of endog
        self._start_seeds = None
        self._start_values = None
        # Whether an optimizer of fit is running
        self._in_fit = False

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
        if self.initialization_method == "start":
            # The least squares seed states at the start parameters
            self._update_matrices(self.start_params)
            self._start_seeds = np.real(self._compute_seed_states())
            self._seed_states = self._start_seeds
            if self.box_cox:
                lmbda = float(np.real(self._box_cox_lambda))
                self._start_values = _seeds_to_original(self._start_seeds, lmbda)

    def _check_seasonal(self, periods, harmonics, period_names):
        # The periods, harmonics and names of the seasonal components
        if periods is not None:
            periods = array_like(periods, "periods", ndim=1)
            if periods.size == 0 or not np.all((periods > 2) & np.isfinite(periods)):
                raise ValueError("Each seasonal period must be larger than 2.")
            if np.unique(periods).size < periods.size:
                raise ValueError("The seasonal periods must be distinct.")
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
                    period_names = [f"seasonal{i}" for i in range(1, periods.size + 1)]
            period_names = [str(name) for name in period_names]
            if len(period_names) != periods.size:
                raise ValueError("period_names must have one name for each period.")
        elif harmonics is not None or period_names is not None:
            raise ValueError("harmonics and period_names require periods.")
        else:
            periods = np.empty(0)
            harmonics = np.empty(0, dtype=np.intp)
            period_names = []
        return periods, harmonics, period_names

    # The seasonal components, trigonometric in TBATS
    _n_gamma = 2
    _name = "TBATS"
    # The larger start values of gamma
    _start_gamma = (0.02, 0.08)

    def _fast_gamma(self, alpha, gamma):
        # gamma1 changes the seasonal pattern in the current period, and
        # gamma2 only later
        return [gamma, _START_GAMMA_RATIO * alpha] * self.k_periods

    def _period_specs(self):
        # The period and number of harmonics of each seasonal component
        return list(zip(self.periods, self.harmonics, strict=True))

    def _seasonal_block(self, i, period, k):
        # The design and transition of the states of component i, ordered as
        # s_1, ..., s_k, s*_1, ..., s*_k, and the index of their gamma
        design, transition = _trigonometric_seasonal([period], [k])
        index = np.repeat([2 * i, 2 * i + 1], k)
        return design, transition, index

    def _seasonal_state_names(self, name, k):
        return [f"{name}.s{j}" for j in range(1, k + 1)] + [
            f"{name}.s*{j}" for j in range(1, k + 1)
        ]

    def _gamma_names(self, name):
        return [f"gamma1.{name}", f"gamma2.{name}"]

    def _season_names(self):
        # The seasonal part of the name of R
        return [f"<{np.round(m, 2):g},{k}>" for m, k in self._period_specs()]

    def _fixed_seeds(self):
        # The seed states that are not estimated at each set of parameters,
        # or None
        if self.initialization_method == "known":
            return self.initial_state
        if self._start_values is not None:
            # As in forecast::tbats, the seed states are fixed on the scale of
            # endog, and transformed with the current Box-Cox parameter
            return _seeds_from_original(self._start_values, self._box_cox_lambda)
        return self._start_seeds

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

    @Appender(MLEModel.prepare_data.__doc__)
    def prepare_data(self):
        endog, exog = super().prepare_data()
        if np.iscomplexobj(endog):
            raise ValueError("endog must be real.")
        # The recursion of the errors is compiled for double precision only
        return endog.astype(np.float64), exog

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
        TBATS
        """
        if exog is not None:
            raise NotImplementedError("TBATS does not support exog.")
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
            # The index of the gamma of each seasonal state, in the gamma
            # parameters, with -1 for a state without one
            self._gamma_index = np.concatenate(
                [index for _, _, index in self._seasonal_blocks]
            )
            s = slice(self._seasonal_state_offset, self._ar_state_offset)
            self["w", 0, s] = np.concatenate(
                [design for design, _, _ in self._seasonal_blocks]
            )
            self["F", s, s] = block_diag(
                *[transition for _, transition, _ in self._seasonal_blocks]
            )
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
        for name, (_, k) in zip(self.period_names, self._period_specs(), strict=True):
            names += self._seasonal_state_names(name, k)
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
            names += self._gamma_names(name)
        p, q = self.order
        names += [f"ar.L{i}" for i in range(1, p + 1)]
        names += [f"ma.L{i}" for i in range(1, q + 1)]
        if not self.concentrate_scale:
            names.append("sigma2")
        return names

    @property
    def _param_scale(self):
        # Scale of the parameters in the optimization, so that a step of the
        # optimizer changes each parameter by a sensible amount: the smallest
        # start values of the smoothing parameters
        alpha = min(_START_ALPHA)
        scale = []
        if self.box_cox:
            scale.append(0.1)
        scale.append(alpha)
        if self.trend:
            scale.append(_START_BETA_RATIO * alpha)
        if self.damped_trend:
            scale.append(0.01)
        scale += [_START_GAMMA_RATIO * alpha] * self.k_gamma
        scale += [0.1] * sum(self.order)
        if not self.concentrate_scale:
            scale.append(0.01)
        return np.array(scale)

    def _bound_penalty(self, params, includes_fixed):
        # The distance of the bounded unconstrained parameters outside of
        # their bounds, where transform_params puts them on the bound
        params = np.asarray(params)
        if not includes_fixed and self._has_fixed_params:
            full = np.full(len(self.param_names), np.nan)
            full[self._free_params_index] = np.real(params)
            params = full
        penalty = 0.0
        bounds = []
        if self.box_cox:
            bounds.append((0, *self.box_cox_bounds))
        if self.damped_trend:
            bounds.append((self.param_names.index("phi"), *_PHI_BOUNDS))
        for i, lower, upper in bounds:
            # Fixed parameters are NaN here, and are not penalized
            x = np.real(params[i]) * self._param_scale[i]
            if not np.isnan(x):
                penalty += max(lower - x, 0.0) + max(x - upper, 0.0)
        return penalty

    @property
    def start_params(self):
        """(array) Starting parameters for maximum likelihood estimation."""
        params = []
        endog = self.endog[:, 0]
        if self.box_cox:
            lower, upper = self.box_cox_bounds
            window = int(np.max(self.periods)) if self.seasonal else 4
            observed = endog[~np.isnan(endog)]
            if observed.shape[0] < 2 * window:
                # Guerrero's method compares the variation of at least two
                # full periods. Without them, start from no transformation.
                params.append(np.clip(1.0, lower, upper))
            else:
                _, lmbda = _box_cox.transform_boxcox(
                    observed, bounds=(lower, upper), window_length=window
                )
                margin = 0.01 * (upper - lower)
                params.append(np.clip(lmbda, lower + margin, upper - margin))
        starts = [
            (alpha, [_START_GAMMA_RATIO * alpha] * self.k_gamma)
            for alpha in _START_ALPHA
        ]
        if self.seasonal and self.initialization_method == "concentrated":
            starts += [
                (alpha, self._fast_gamma(alpha, gamma))
                for alpha in _START_ALPHA_SEASONAL
                for gamma in self._start_gamma
            ]
        with self._marginal_likelihood():
            return self._best_start(params, starts)

    def _best_start(self, params, starts):
        # The start parameters with the largest likelihood. params are those
        # before alpha, and starts has alpha and the gammas of each trial.
        endog = self.endog[:, 0]
        best, best_llf = None, -np.inf
        for alpha, gamma in starts:
            trial = [*params, alpha]
            if self.trend:
                trial.append(_START_BETA_RATIO * alpha)
            if self.damped_trend:
                # As in ETSModel
                trial.append(0.98)
            trial += gamma
            trial += [0.0] * sum(self.order)
            if not self.concentrate_scale:
                trial.append(1.0 if self.box_cox else np.nanvar(endog))
            trial = np.array(trial, dtype=float)
            fixed = ()
            if self._has_fixed_params:
                trial[self._fixed_params_index] = list(self._fixed_params.values())
                fixed = self._fixed_params
            # The limit on the growth over the sample is tighter for a longer
            # sample, where the start values may not be admissible
            trial = self._shrink_to_admissible(trial, fixed=fixed)
            trials = [trial]
            if any(self.order) and not self._has_fixed_params:
                trials += self._arma_start(trial)
            for trial in trials:
                llf = self.loglike(trial, transformed=True, includes_fixed=True)
                if best is None or llf > best_llf:
                    best, best_llf = trial, llf
        return best

    def _arma_start(self, params):
        # The start parameters params, which have no ARMA errors, with an ARMA
        # model of their residuals, or none if it is not stationary and
        # invertible. The likelihood has several maxima, with different shares
        # of the autocorrelation in the level and in the ARMA errors.
        if not np.isfinite(self.loglike(params)):
            return []
        resid = np.real(np.asarray(self.filter(params, cov_type="none").resid))
        resid = resid.ravel()
        if np.any(np.isnan(resid)):
            return []
        try:
            with warnings.catch_warnings(), np.errstate(all="ignore"):
                # The estimates are only start values
                warnings.simplefilter("ignore", SingularMatrixWarning)
                warnings.simplefilter("ignore", EstimationWarning)
                arma, _ = hannan_rissanen(resid, *self.order, demean=False)
        except (ValueError, np.linalg.LinAlgError):
            # Too few observations
            return []
        if not (arma.is_stationary and arma.is_invertible):
            return []
        params = params.copy()
        first = self.param_names.index(f"{'ar' if self.order[0] else 'ma'}.L1")
        arma_params = np.r_[arma.ar_params, arma.ma_params]
        params[first : first + arma_params.size] = arma_params
        return [self._shrink_to_admissible(params)]

    def _shrink_to_admissible(self, params, fixed=()):
        # The parameters, with the smoothing parameters other than the fixed
        # ones moved toward zero until the model is admissible: those of the
        # seasonal components if that is enough, which leaves the level and
        # trend as they are, and otherwise all of them. The parameters are
        # unchanged if they are admissible, or if this does not make them so.
        params = np.array(params, dtype=float)
        if not self.check_admissible:
            return params
        for prefixes in (("gamma",), ("alpha", "beta", "gamma")):
            shrink = np.array(
                [
                    name.startswith(prefixes) and name not in fixed
                    for name in self.param_names
                ]
            )
            for factor in _SHRINK_FACTORS:
                trial = np.where(shrink, factor * params, params)
                self._update_matrices(trial)
                if self._check_admissible():
                    return trial
        return params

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
        i += self.k_gamma
        p, q = self.order
        if p and self.enforce_stationarity:
            constrained[i : i + p] = constrain_stationary_univariate(
                _clip_arma(unconstrained[i : i + p])
            )
        i += p
        if q and self.enforce_invertibility:
            constrained[i : i + q] = -constrain_stationary_univariate(
                _clip_arma(unconstrained[i : i + q])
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
        i += self.k_gamma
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
        if len(params) != len(self.param_names):
            raise ValueError(
                f"params must have {len(self.param_names)} elements, one for each "
                f"of param_names, got {len(params)}."
            )
        i = 0
        if self.box_cox:
            lmbda = params[i]
            i += 1
            # Bind the transformed endog when lambda changes, also from a
            # complex lambda of complex-step differentiation to a real one
            last = self._box_cox_lambda
            if (
                last is None
                or lmbda != last
                or np.iscomplexobj(lmbda) != np.iscomplexobj(last)
            ):
                self.ssm.bind(_box_cox_transform(self.endog[:, 0], lmbda))
                # The data are real. Only a complex step in lambda makes the
                # transformed endog complex, and the next derivative must not
                # switch to finite differences because of it
                self.ssm._complex_endog = False
                self._box_cox_lambda = lmbda
        beta = phi = gamma = None
        alpha = params[i]
        i += 1
        if self.trend:
            beta = params[i]
            i += 1
        if self.damped_trend:
            phi = params[i]
            i += 1
        if self.seasonal:
            # The gamma of each seasonal state, 0 for a state without one
            gamma = np.append(params[i : i + self.k_gamma], 0)[self._gamma_index]
            i += self.k_gamma
        p, q = self.order
        arma = params[i : i + p + q]
        i += p + q

        # Write into views of the system matrices, in place of model["g", ...]
        # etc., which translate the index on every call
        design, transition = self._system_matrices(np.result_type(params, float))
        w = design[0, :-1]
        F = transition[:-1, :-1]
        g = transition[:-1, -1]

        # Smoothing and damping parameters
        g[self._level_state_offset] = alpha
        if self.trend:
            j = self._trend_state_offset
            g[j] = beta
            if self.damped_trend:
                w[j] = phi
                F[j - 1 : j + 1, j] = phi
        if self.seasonal:
            seasonal = slice(self._seasonal_state_offset, self._ar_state_offset)
            g[seasonal] = gamma

        # The ARMA error d_t enters the measurement equation, the AR state and,
        # through the smoothing parameters, the level, trend and seasonal states
        if p + q:
            s = slice(self._ar_state_offset, self._ma_state_offset + q)
            w[s] = arma
            F[self._level_state_offset, s] = alpha * arma
            if self.trend:
                F[self._trend_state_offset, s] = beta * arma
            if self.seasonal:
                F[seasonal, s] = gamma[:, None] * arma[None, :]
            if p:
                F[self._ar_state_offset, s] = arma

        # The variance of the innovation, the only random part of the
        # initial state
        if not self.concentrate_scale:
            self.ssm["state_cov", 0, 0] = params[i]
        stationary_cov = np.zeros(
            (self.k_states, self.k_states), dtype=self.ssm["state_cov"].dtype
        )
        stationary_cov[-1, -1] = self.ssm["state_cov", 0, 0]
        self.ssm.initialization.stationary_cov = stationary_cov

    def _seed_rank(self):
        # The number of seed states that the data identify. A constant can move
        # between the level and the seasonal states of a period of BATS, and
        # periods can have frequencies in common
        frequencies = {
            round(j / period, 10)
            for period, k in self._period_specs()
            for j in self._seasonal_frequencies(k)
        }
        return 1 + self.trend + self._n_gamma * len(frequencies)

    def _seasonal_frequencies(self, k):
        # The index j of the frequencies j / m of a period, which have two
        # states each
        return range(1, k + 1)

    @contextmanager
    def _marginal_likelihood(self):
        # Within this context, loglike is the objective of fit. For estimated
        # seed states, this is their marginal likelihood. The profile
        # likelihood increases as eigenvalues of D leave the unit circle, as
        # the seed states can then fit the first observations, and has no
        # maximum. The marginal likelihood does not have this property.
        saved = self._marginal
        self._marginal = self.initialization_method == "concentrated"
        try:
            yield
        finally:
            self._marginal = saved

    @contextmanager
    def _hessian_likelihood(self):
        # The covariance of the estimates uses the Hessian of the objective of
        # fit, whose steps can leave the admissible parameters
        saved = self.check_admissible
        self.check_admissible = False
        try:
            with self._marginal_likelihood():
                yield
        finally:
            self.check_admissible = saved

    @property
    def _max_growth(self):
        return _UNIT_CIRCLE_GROWTH if self._marginal else super()._max_growth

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
        w = _seed_regressors(self._innovations_matrices()[0], self.D, self.nobs)
        w = w[:, : self.k_seed_states]
        return _solve_seeds(w, y_tilde, self._seed_rank())[0]

    @Appender(MLEModel.update.__doc__)
    def update(
        self, params, transformed=True, includes_fixed=False, complex_step=False
    ):
        params = super().update(
            params, transformed=transformed, includes_fixed=includes_fixed
        )
        self._update_matrices(params)
        seeds = self._fixed_seeds()
        if seeds is None:
            # loglike is -inf at parameters that are not admissible, but the
            # results at such parameters, for example those of a fit applied
            # to a longer sample, need the seed states too
            if self.check_admissible and not self._check_admissible(
                max_growth=_MAX_SEED_GROWTH
            ):
                seeds = np.full(self.k_seed_states, np.nan)
            else:
                seeds = self._compute_seed_states(complex_step=complex_step)
        self._seed_states = seeds
        constant = np.zeros(self.k_states, dtype=np.result_type(seeds, params))
        constant[: seeds.shape[0]] = seeds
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
        penalty = 0.0
        if not transformed:
            penalty = self.nobs * self._bound_penalty(params, includes_fixed)
            if not np.isfinite(penalty):
                return -np.inf
        params = self.handle_params(
            params, transformed=transformed, includes_fixed=includes_fixed
        )
        if not np.all(np.isfinite(params)):
            return -np.inf
        if self.check_admissible:
            self._update_matrices(params)
            if not self._check_admissible():
                return -np.inf
        is_complex = complex_step or np.iscomplexobj(params)
        if self._marginal:
            if not self.check_admissible:
                self._update_matrices(params)
            errors = _innovations_errors if is_complex else _compiled_innovations_errors
            llf = _innovations_loglike(
                self, params, errors=errors, update=False, marginal=True
            )
        elif not self._has_missing and not kwargs and not is_complex:
            # The recursion of the errors, in one pass, in place of the two
            # passes of the Kalman filter, which is needed for missing values
            # and complex-step differentiation
            if not self.check_admissible:
                self._update_matrices(params)
            llf = _innovations_loglike(
                self, params, errors=_compiled_innovations_errors, update=False
            )
        else:
            llf = super().loglike(
                params,
                transformed=True,
                includes_fixed=True,
                complex_step=complex_step,
                **kwargs,
            )
        if self.box_cox:
            jacobian = np.sum(self._box_cox_jacobian(params))
            if self._marginal:
                # The seed states are on the scale of the transformed endog,
                # so integrating them removes their part of the Jacobian
                nobs = self.nobs - self.ssm.loglikelihood_burn
                jacobian = jacobian * (nobs - self._seed_rank()) / nobs
            llf = llf + jacobian
        return llf - penalty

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

    @Appender(MLEModel.simulate.__doc__)
    def simulate(self, params, nsimulations, *args, **kwargs):
        # TBATSResults.simulate calls this method, so both are on the scale of
        # endog
        sim = super().simulate(params, nsimulations, *args, **kwargs)
        if not self.box_cox:
            return sim
        return _untransform(sim, float(np.real(self._box_cox_lambda)))

    def _conserve_memory_options(self):
        # The output that results with conserve_memory=True do not store
        conserve = MEMORY_NO_FILTERED_COV | MEMORY_NO_SMOOTHING
        if not self._has_missing:
            # The results rebuild them from the last one
            conserve |= MEMORY_NO_PREDICTED_COV
        return self.ssm.conserve_memory | conserve

    def _score_obs_harvey(self, params, *args, **kwargs):
        # Harvey's formula has the derivatives of the errors only
        score = super()._score_obs_harvey(params, *args, **kwargs)
        if self.box_cox:
            # The derivative of _box_cox_jacobian with respect to lambda
            burn = self.ssm.loglikelihood_burn
            score[burn:, 0] += self._log_endog[burn:]
        return score

    @Appender(MLEModel.observed_information_matrix.__doc__)
    def observed_information_matrix(self, params, *args, **kwargs):
        self._check_oim()
        return super().observed_information_matrix(params, *args, **kwargs)

    def _check_oim(self):
        # The information matrix of Harvey (1989) is the expected Hessian if
        # endog does not depend on the parameters
        if self.box_cox:
            raise NotImplementedError(
                "The observed information matrix of Harvey (1989), which "
                'cov_type "oim" and "robust" use, does not allow the Box-Cox '
                "transformation, because the transformed endog depends on "
                'lambda. Use cov_type "opg", "approx" or "robust_approx".'
            )

    def _warn_not_admissible(self):
        # The seed states are estimated at the current parameters, outside of
        # the admissible region
        if (
            self.initialization_method != "concentrated"
            or not self.check_admissible
            or self._check_admissible()
        ):
            return
        warnings.warn(
            "The parameters are not admissible for these "
            f"{self.nobs} observations: the largest modulus of the eigenvalues "
            f"of the discount matrix is {self._largest_modulus():.5g} (see "
            "check_admissible of the model). Estimates on the limit are not "
            "admissible for a longer sample. The seed states are the least "
            "squares estimates, or NaN if the errors grow too much to compute "
            "them.",
            EstimationWarning,
            stacklevel=_stacklevel_outside_statsmodels(),
        )

    def _warn_on_limit(self, params):
        # Estimates on the limit of the admissible region
        if not self.check_admissible:
            return
        self.update(params, transformed=True, includes_fixed=True)
        if not self._check_admissible():
            self._warn_not_admissible()
        elif not self._marginal and self._on_admissible_limit():
            # The limit is a tolerance, unlike the unit circle of the marginal
            # likelihood
            warnings.warn(
                "The estimates are on the limit of the admissible parameters: "
                "the largest modulus of the eigenvalues of the discount matrix "
                f"is {self._largest_modulus():.5g}. They depend on the limit, "
                "and their standard errors, which assume a maximum inside of "
                "it, are not reliable. See check_admissible of the model.",
                EstimationWarning,
                stacklevel=_stacklevel_outside_statsmodels(),
            )

    def fit(
        self,
        start_params=None,
        *,
        method=("lbfgs", "nm"),
        maxiter=None,
        restarts=1,
        method_kwargs=None,
        conserve_memory=True,
        **kwargs,
    ):
        """
        Fit the model by maximum likelihood

        With the concentrated initialization, the estimates maximize the
        marginal likelihood, see the Notes of `TBATS`.

        Parameters
        ----------
        start_params : array_like, optional
            Initial guess of the parameters. Default is `start_params`.
        method : str or sequence of str, optional
            The optimizer, see `MLEModel.fit`, or a sequence of optimizers
            that run in turn, each from the solution of the one before. The
            default, ("lbfgs", "nm"), is L-BFGS followed by Nelder-Mead:
            Nelder-Mead can stall in the narrow valleys of the likelihood of
            models with ARMA errors, and L-BFGS can stop early where the
            likelihood is flat.
        maxiter : int or dict, optional
            The maximum number of iterations of each optimizer, or a dict of
            them keyed by the names in `method`. Default is 1000 times the
            number of parameters.
        restarts : int, optional
            The largest number of times the last optimizer restarts from its
            solution, while the loglikelihood improves. Nelder-Mead can stop
            early when its simplex collapses. Default is 1.
        method_kwargs : dict, optional
            Options of the optimizers in `method`, keyed by their names, for
            example ``{"nm": {"xtol": 1e-6}}``. Optimizers without an entry
            use their default options. With one optimizer, its options can
            also be given in `kwargs`.
        conserve_memory : bool, optional
            Whether the results skip the Kalman smoother and do not store the
            covariances of the states. Given the observations up to period t,
            the state of period t is known exactly: smoothing does not change
            the states, their filtered covariances are zero, and their
            predicted covariances are all the variance of the next innovation
            (unless `endog` has missing values). These (k_states, k_states,
            nobs) arrays need almost all the memory of the results with long
            seasonal periods. The covariances in `states` are then None, also
            after `append` and `extend`, and predictions with
            `information_set` "filtered" or "smoothed" and `news` need
            ``conserve_memory=False``. Default is True.
        **kwargs
            Passed to `MLEModel.fit` for each optimizer. ``return_params=True``
            is not supported. ``optim_complex_step`` is False unless given, so
            that numerical derivatives of the optimizers use finite
            differences of the fast loglikelihood; the covariance of the
            estimates is set by `cov_type` and `cov_kwds`.

        Returns
        -------
        TBATSResults
            The results of the fit. ``mle_retvals`` are those of the last
            optimizer; with more than one optimizer, its "stages" entry has
            the method and returned values of each optimizer before.

        Raises
        ------
        ValueError
            If the loglikelihood is not finite at `start_params`, for example
            because they are not admissible, if `endog` is constant, or if it
            has no more observations than the model has estimated parameters,
            counting the seed states and the scale.
        NotImplementedError
            If `cov_type` is "oim" or "robust" for a model with the Box-Cox
            transformation. Use "approx" or "robust_approx".

        Warns
        -----
        EstimationWarning
            If the estimates with `initialization_method` "start" or "known"
            are on the limit of the admissible parameters, see
            `check_admissible` of `TBATS`.

        See Also
        --------
        statsmodels.tsa.statespace.mlemodel.MLEModel.fit
        """
        methods = (method,) if isinstance(method, str) else tuple(method)
        if not methods or not all(isinstance(m, str) for m in methods):
            raise TypeError("method must be a str or a sequence of str.")
        method_kwargs = dict_like(method_kwargs, "method_kwargs", optional=True)
        method_kwargs = {} if method_kwargs is None else method_kwargs
        unknown = set(method_kwargs) - set(methods)
        if unknown:
            raise ValueError(
                f"method_kwargs has options for {sorted(unknown)}, which are not "
                f"in method {list(methods)}."
            )
        default_maxiter = 1000 * len(self.param_names)
        if isinstance(maxiter, dict):
            unknown = set(maxiter) - set(methods)
            if unknown:
                raise ValueError(
                    f"maxiter has values for {sorted(unknown)}, which are not "
                    f"in method {list(methods)}."
                )
            maxiters = {m: maxiter.get(m, default_maxiter) for m in methods}
        else:
            value = default_maxiter if maxiter is None else maxiter
            maxiters = dict.fromkeys(methods, value)
        if kwargs.get("cov_type") in ("oim", "robust", "robust_oim"):
            # Raise before the optimization and not after it
            self._check_oim()
        restarts = int_like(restarts, "restarts")
        conserve_memory = bool_like(conserve_memory, "conserve_memory")
        if restarts < 0:
            raise ValueError("restarts must be non-negative.")
        if kwargs.get("return_params", False):
            raise ValueError("return_params=True is not supported.")
        kwargs.setdefault("optim_complex_step", False)
        observed = self.endog[~np.isnan(self.endog)]
        if observed.size and np.ptp(observed) == 0:
            raise ValueError(
                "endog is constant, so the variance of the errors is zero and the "
                "parameters cannot be estimated."
            )
        n_estimated = _n_estimated(self)
        if n_estimated >= observed.size:
            raise ValueError(
                f"The model has {n_estimated} estimated parameters, including the "
                f"seed states and the scale, but endog has only {observed.size} "
                "observations."
            )
        default = self.start_params
        if start_params is None:
            # As in MLEModel.fit, the default includes any fixed parameters
            start_params = default
            kwargs.update(transformed=True, includes_fixed=True)
        # The start parameters, transformed and with any fixed parameters,
        # like the estimates of each optimizer
        start_params = self.handle_params(
            start_params,
            transformed=kwargs.get("transformed", True),
            includes_fixed=kwargs.get("includes_fixed", False),
        )
        kwargs.update(transformed=True, includes_fixed=True)

        def objective(params):
            with self._marginal_likelihood():
                return self.loglike(params, transformed=True, includes_fixed=True)

        llf = objective(start_params)
        if not np.isfinite(llf) and np.isfinite(
            self.loglike(start_params, transformed=True, includes_fixed=True)
        ):
            # Parameters that the loglikelihood allows and the objective does
            # not, with eigenvalues of D outside of the unit circle
            with self._marginal_likelihood():
                start_params = self._shrink_to_admissible(
                    start_params, fixed=self._fixed_params or ()
                )
            # With smoothing parameters of different signs, only zeros can be
            # admissible, from which the optimizers do not always move away
            start_params, llf = max(
                ((params, objective(params)) for params in (start_params, default)),
                key=lambda pair: pair[1],
            )
        if not np.isfinite(llf):
            raise ValueError(
                "The loglikelihood is not finite at start_params, which are "
                "not admissible (see check_admissible)."
            )

        def run(name, params, last, **extra):
            options = {**kwargs, **method_kwargs.get(name, {}), **extra}
            if not last:
                # The covariance of the estimates is only needed at the end,
                # and whether an optimizer before the last converged does not
                # matter, since the next one starts from its solution
                options["cov_type"] = "none"
                options["warn_convergence"] = False
            # The loglikelihood is -inf at parameters that are not admissible,
            # where the finite differences of the gradient of SciPy's
            # optimizers are inf - inf; their line searches reject these
            # points
            invalid = "warn" if name in ("nm", "powell") else "ignore"
            # Without smoothing, MLEModel.fit returns the filter results
            saved = self.ssm.conserve_memory
            if conserve_memory:
                self.ssm.set_conserve_memory(self._conserve_memory_options())
            # Only the final estimates are checked, at the end
            self._in_fit = True
            try:
                with np.errstate(invalid=invalid), self._marginal_likelihood():
                    return MLEModel.fit(
                        self,
                        start_params=params,
                        method=name,
                        maxiter=maxiters[name],
                        **options,
                    )
            finally:
                self._in_fit = False
                self.ssm.set_conserve_memory(saved)

        # Each optimizer starts from the best parameters so far: L-BFGS can
        # stop at parameters that are not admissible, after a step of its
        # line search to them
        stages = []
        best, best_llf = start_params, llf
        for name in methods[:-1]:
            new = run(name, best, False)
            stages.append({"method": name, **(new.mle_retvals or {})})
            new_llf = objective(new.params)
            if new_llf > best_llf:
                best, best_llf = new.params, new_llf
        res = run(methods[-1], best, True)
        res_llf = objective(res.params)
        for _ in range(restarts):
            new = run(methods[-1], res.params, True)
            new_llf = objective(new.params)
            # Stop when the restart does not improve the fit
            improved = new_llf > res_llf + 1e-6 * abs(res_llf)
            if new_llf > res_llf:
                res, res_llf = new, new_llf
            if not improved:
                break
        if stages and isinstance(res.mle_retvals, dict):
            res.mle_retvals["stages"] = stages
        with self._marginal_likelihood():
            self._warn_on_limit(np.asarray(res.params))
        return res


class BATS(TBATS):
    r"""
    BATS model: exponential smoothing with Box-Cox transformation, ARMA
    errors, trend and seasonal components

    .. versionadded:: 0.16.0

    Parameters
    ----------
    endog : array_like
        The observed time-series process :math:`y`.
    periods : array_like of int, optional
        The lengths of the seasonal periods, integers larger than 1. Each has
        one seasonal state per season. Default is no seasonality.
    **kwargs
        The options of `TBATS` other than `harmonics`.

    See Also
    --------
    TBATS
        The model with trigonometric seasonal components, which allow periods
        that are not integers and need fewer states for long periods.

    Notes
    -----
    The model of De Livera, Hyndman and Snyder (2011) that `TBATS`
    describes, with the seasonal component of period :math:`m_i`

    .. math::

        s^{(i)}_t = s^{(i)}_{t-m_i} + \gamma_i d_t

    and :math:`s^{(i)}_{t-m_i}` in the measurement equation, as in
    ``forecast::bats``. Its parameters are those of `TBATS` with one
    ``gamma.<period name>`` for each period.

    Examples
    --------
    >>> import statsmodels.api as sm
    >>> from statsmodels.tsa.statespace.tbats import BATS
    >>> data = sm.datasets.elec_equip.load().data
    >>> mod = BATS(data, periods=[12], trend=True)
    >>> res = mod.fit(disp=False)
    >>> fcast = res.forecast(12)
    """

    _n_gamma = 1
    _name = "BATS"
    _start_gamma = (0.2, 0.6)

    @property
    def _res_classes(self):
        return {"fit": (BATSResults, BATSResultsWrapper)}

    def _fast_gamma(self, alpha, gamma):
        return [gamma] * self.k_periods

    def _seasonal_frequencies(self, k):
        # All of the frequencies of the period but zero, that of the level
        return range(1, k)

    def __init__(self, endog, periods=None, **kwargs):
        if kwargs.get("harmonics") is not None:
            raise TypeError("BATS has no harmonics.")
        kwargs.pop("harmonics", None)
        super().__init__(endog, periods, **kwargs)
        self._init_keys.remove("harmonics")

    def _check_seasonal(self, periods, harmonics, period_names):
        if periods is None:
            if period_names is not None:
                raise ValueError("period_names requires periods.")
            return np.empty(0), None, []
        periods = array_like(periods, "periods", ndim=1)
        # nan and inf fail the comparison of the remainder
        with np.errstate(invalid="ignore"):
            valid = (periods >= 2) & (periods % 1 == 0)
        if periods.size == 0 or not np.all(valid):
            raise ValueError("Each seasonal period must be an integer larger than 1.")
        if np.unique(periods).size < periods.size:
            raise ValueError("The seasonal periods must be distinct.")
        if period_names is None:
            period_names = (
                ["seasonal"]
                if periods.size == 1
                else [f"seasonal{i}" for i in range(1, periods.size + 1)]
            )
        period_names = [str(name) for name in period_names]
        if len(period_names) != periods.size:
            raise ValueError("period_names must have one name for each period.")
        return periods, None, period_names

    def _period_specs(self):
        return [(m, int(m)) for m in self.periods]

    def _seasonal_block(self, i, period, k):
        # The states s_{t-1}, ..., s_{t-m}: s_{t-m} enters the measurement,
        # and becomes s_t, with the gamma of the period
        design = np.zeros(k)
        design[-1] = 1.0
        transition = np.zeros((k, k))
        transition[0, -1] = 1.0
        transition[1:, :-1] = np.eye(k - 1)
        index = np.full(k, -1)
        index[0] = i
        return design, transition, index

    def _seasonal_state_names(self, name, k):
        return [f"{name}.L{j}" for j in range(k)]

    def _compute_seed_states(self, complex_step=False):
        # A constant can move between the level and the seasonal states of a
        # period without changing the fit. As in forecast::bats, the seed
        # states of each period sum to zero.
        seeds = np.array(super()._compute_seed_states(complex_step=complex_step))
        offset = self._seasonal_state_offset
        for _, k in self._period_specs():
            mean = seeds[offset : offset + k].mean()
            seeds[offset : offset + k] -= mean
            seeds[self._level_state_offset] += mean
            offset += k
        return seeds

    def _gamma_names(self, name):
        return [f"gamma.{name}"]

    def _season_names(self):
        return [",".join(f"{int(m)}" for m in self.periods)]


class TBATSResults(MLEResults):
    """
    Results from fitting a TBATS model

    .. versionadded:: 0.16.0

    Parameters
    ----------
    model : TBATS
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
    specification : Bunch
        The options of the model.

    See Also
    --------
    statsmodels.tsa.statespace.tbats.TBATS
    statsmodels.tsa.statespace.mlemodel.MLEResults

    Notes
    -----
    `resid` and `components` are on the scale of the Box-Cox transformed
    `endog`. `fittedvalues`, `predict`, `forecast`, `get_prediction`,
    `get_forecast`, `simulate` and `seasonally_adjusted` are on the scale of
    `endog`: the inverse Box-Cox transformation of the values of the
    transformed model. The predictions are the median of the predictive
    distribution, or with ``bias_adjust=True`` its mean. `sse`, `mse` and
    `mae` are those of `resid`, so they cannot be compared between models with
    a different Box-Cox parameter.
    """

    def __init__(self, model, params, filter_results, cov_type=None, **kwargs):
        no_predicted_cov = filter_results.memory_no_predicted_cov
        super().__init__(model, params, filter_results, cov_type, **kwargs)
        if no_predicted_cov:
            # After MLEResults, which copies the covariances of pandas data
            # into the DataFrame `states.predicted_cov`
            self._repeat_predicted_cov(
                filter_results.predicted_state_cov[..., -1:], filter_results.nobs + 1
            )
            filter_results.conserve_memory &= ~MEMORY_NO_PREDICTED_COV
            filter_results.memory_no_predicted_cov = False
            filter_results.memory_no_predicted = filter_results.memory_no_predicted_mean
        if self.smoothed_state is None:
            # Results of the filter, for which `append` and `extend` filter
            self.smoother_results = None

        seeds = np.real(np.asarray(model._seed_states))
        names = model.state_names[: seeds.shape[0]]
        if isinstance(self.data, PandasData):
            self.initial_state = pd.Series(seeds, index=names, name="initial_state")
        else:
            self.initial_state = seeds
        self._box_cox_lambda = float(np.real(params[0])) if model.box_cox else None
        self._llf_jacobian = 0.0
        if model.box_cox:
            self._llf_jacobian = float(np.sum(model._box_cox_jacobian(params)))

        self._seeds_estimated = model._seeds_estimated
        if self._seeds_estimated:
            self.df_model = self.df_model + model.k_seed_states
            self.df_resid = self.nobs_effective - self.df_model

        self.specification = Bunch(
            periods=model.periods,
            harmonics=model.harmonics,
            order=model.order,
            trend=model.trend,
            damped_trend=model.damped_trend,
            box_cox=model.box_cox,
            initialization_method=model.initialization_method,
            concentrate_scale=model.concentrate_scale,
        )
        if not model._in_fit:
            model._warn_not_admissible()

    def _cov_params_approx(self, *args, **kwargs):
        with self.model._hessian_likelihood():
            return super()._cov_params_approx(*args, **kwargs)

    def _cov_params_robust_approx(self, *args, **kwargs):
        with self.model._hessian_likelihood():
            return super()._cov_params_robust_approx(*args, **kwargs)

    def _repeat_predicted_cov(self, last, n):
        # Without missing values, every predicted covariance of the states is
        # the variance of the next innovation, the last one. A read-only view
        # of it serves dynamic prediction, `extend` and `simulate` without
        # storing them all
        cov = np.broadcast_to(last, (*last.shape[:2], n))
        self.predicted_state_cov = cov
        self.filter_results.predicted_state_cov = cov

    def __getstate__(self):
        state = self.__dict__.copy()
        cov = state["predicted_state_cov"]
        if cov is not None and cov.shape[-1] > 1 and cov.strides[-1] == 0:
            # Pickle writes every element of the view of _repeat_predicted_cov
            last = cov[..., :1]
            results = copy(self.filter_results)
            results.predicted_state_cov = last
            state["predicted_state_cov"] = last
            state["filter_results"] = results
            if self.smoother_results is self.filter_results:
                state["smoother_results"] = results
            state["_n_predicted_cov"] = cov.shape[-1]
        return state

    def __setstate__(self, state):
        super().__setstate__(state)
        n = self.__dict__.pop("_n_predicted_cov", None)
        if n is not None:
            self._repeat_predicted_cov(self.predicted_state_cov, n)

    def _untransform(self, x):
        # The inverse Box-Cox transformation, which keeps pandas labels
        return _untransform(x, self._box_cox_lambda)

    def _transformed_endog(self):
        # endog on the scale of the model, Box-Cox transformed if it is
        endog = self.model.endog[:, 0]
        if self._box_cox_lambda is None:
            return endog
        return _box_cox_transform(endog, self._box_cox_lambda)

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
        # The term of the Jacobian does not need the data, which remove_data
        # removes
        return super().llf + self._llf_jacobian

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

        The components of period :math:`t`, on the scale of the Box-Cox
        transformed `endog`: the level :math:`l_t` and the trend :math:`b_t`
        after its observation, the seasonal effect of each seasonal period in
        :math:`y_t`, which is :math:`s^{(i)}_{t-1}` in the notation of
        `TBATS`, and the ARMA error :math:`d_t`. Given the seed states,
        they are determined by the observations, so filtered and smoothed
        values are the same.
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
        for design, _, _ in model._seasonal_blocks:
            # The effect in y_t is that of x_{t-1}. The seasonal states of x_t
            # have been rotated to period t + 1
            out.append(states[:-1, offset : offset + design.size] @ design)
            offset += design.size
        p, q = model.order
        if p + q:
            start = model.box_cox + 1 + model.trend + model.damped_trend + model.k_gamma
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

    @cache_readonly
    def seasonally_adjusted(self):
        """
        (ndarray or Series) `endog` without its seasonal component

        The seasonal component of period :math:`t` is the seasonal part of its
        one-step-ahead prediction, :math:`\\sum_i s^{(i)}_{t-1}`. It is
        removed on the scale of the Box-Cox transformed `endog`, and the
        result is transformed back. Without seasonality, this is `endog`.

        Without the Box-Cox transformation, this is ``seasadj`` of the R
        package forecast. With it, ``seasadj`` subtracts the inverse
        transformation of the seasonal component from `endog`, while the
        seasonal component is removed here on the transformed scale, on which
        it is additive.
        """
        model = self.model
        endog = self._transformed_endog()
        if model.seasonal:
            # x_{t-1} of period t is the predicted state of period t
            states = np.real(self.filter_results.predicted_state[:-1, :-1])
            design = model[
                "w", 0, model._seasonal_state_offset : model._ar_state_offset
            ]
            seasonal = states[model._seasonal_state_offset : model._ar_state_offset]
            endog = endog - np.real(design) @ seasonal
        out = self._untransform(endog)
        if isinstance(self.data, PandasData):
            return pd.Series(out, index=self.data.row_labels, name=self.data.ynames)
        return out

    def predict(
        self,
        start=None,
        end=None,
        dynamic=False,
        information_set="predicted",
        signal_only=False,
        *,
        bias_adjust=False,
        **kwargs,
    ):
        r"""
        In-sample prediction and out-of-sample forecasting

        Parameters
        ----------
        start : int, str, or datetime, optional
            Zero-indexed observation number at which to start forecasting,
            i.e., the first forecast is start. Can also be a date string to
            parse or a datetime type. Default is the zeroth observation.
        end : int, str, or datetime, optional
            Zero-indexed observation number at which to end forecasting,
            i.e., the last forecast is end. Can also be a date string to
            parse or a datetime type. Default is the last observation in the
            sample.
        dynamic : bool, int, str, or datetime, optional
            Integer offset relative to `start` at which to begin dynamic
            prediction, or a date. See `MLEResults.predict`.
        information_set : {"predicted", "filtered", "smoothed"}, optional
            The information set to condition each prediction on. Default is
            "predicted". See `get_prediction`.
        signal_only : bool, optional
            Present for compatibility. The model has no measurement error, so
            the signal is the prediction of `endog`, and this has no effect.
        bias_adjust : bool, optional
            Whether to return the mean of the predictive distribution of
            `endog` instead of its median. They differ only with the Box-Cox
            transformation. Default is False.
        **kwargs
            Passed to `get_prediction`.

        Returns
        -------
        ndarray or Series
            The predictions, on the scale of `endog`.

        See Also
        --------
        get_prediction
            Predictions and prediction intervals.
        """
        prediction = self.get_prediction(
            start=start,
            end=end,
            dynamic=dynamic,
            information_set=information_set,
            signal_only=signal_only,
            bias_adjust=bias_adjust,
            **kwargs,
        )
        return prediction.predicted_mean

    def forecast(self, steps=1, signal_only=False, *, bias_adjust=False, **kwargs):
        r"""
        Out-of-sample forecasts

        Parameters
        ----------
        steps : int, str, or datetime, optional
            If an integer, the number of steps to forecast from the end of the
            sample. Can also be a date string to parse or a datetime type.
            Default is 1.
        signal_only : bool, optional
            Present for compatibility. The model has no measurement error, so
            the signal is the prediction of `endog`, and this has no effect.
        bias_adjust : bool, optional
            Whether to return the mean of the forecast distribution of `endog`
            instead of its median. They differ only with the Box-Cox
            transformation. Default is False.
        **kwargs
            Passed to `get_prediction`.

        Returns
        -------
        ndarray or Series
            The forecasts, on the scale of `endog`.

        See Also
        --------
        get_forecast
            Forecasts and prediction intervals.
        """
        return super().forecast(
            steps, signal_only=signal_only, bias_adjust=bias_adjust, **kwargs
        )

    @property
    def _prediction_classes(self):
        return TBATSPredictionResults, TBATSPredictionResultsWrapper

    def get_prediction(
        self,
        start=None,
        end=None,
        dynamic=False,
        information_set="predicted",
        signal_only=False,
        index=None,
        *,
        method="exact",
        bias_adjust=False,
        simulate_repetitions=1000,
        bootstrap=False,
        rng=None,
        **kwargs,
    ):
        r"""
        In-sample prediction and out-of-sample forecasting with intervals

        Parameters
        ----------
        start : int, str, or datetime, optional
            Zero-indexed observation number at which to start forecasting,
            i.e., the first forecast is start. Can also be a date string to
            parse or a datetime type. Default is the zeroth observation.
        end : int, str, or datetime, optional
            Zero-indexed observation number at which to end forecasting,
            i.e., the last forecast is end. Can also be a date string to
            parse or a datetime type. Default is the last observation in the
            sample.
        dynamic : bool, int, str, or datetime, optional
            Integer offset relative to `start` at which to begin dynamic
            prediction, or a date. See `MLEResults.get_prediction`. Only
            with `method` "exact".
        information_set : {"predicted", "filtered", "smoothed"}, optional
            The information set to condition each prediction on. Default is
            "predicted". Only "predicted" with `method` "simulated", and with
            the results of `fit` with ``conserve_memory=True``.
        signal_only : bool, optional
            Present for compatibility. The model has no measurement error, so
            the signal is the prediction of `endog`, and this has no effect.
        index : array_like, optional
            Optional index to use for the new results object.
        method : {"exact", "simulated"}, optional
            How the prediction intervals are computed. "exact" (the default)
            uses the normal distribution of the predictions of the
            transformed `endog`; "simulated" uses the quantiles of simulated
            values of `endog`.
        bias_adjust : bool, optional
            Whether `predicted_mean` is the mean of the predictive
            distribution of `endog` instead of its median. They differ only
            with the Box-Cox transformation. Default is False.
        simulate_repetitions : int, optional
            The number of simulated values of each period with `method`
            "simulated", at least 2. Default is 1000.
        bootstrap : bool, optional
            Whether the simulations draw the innovations from the residuals
            instead of the normal distribution. Default is False.
        rng : int, array_like of int, Generator, or RandomState, optional
            The random number generator of the simulations. If None, a new
            ``Generator`` is created with fresh entropy from the operating
            system; an int or array of ints seeds a new ``Generator``.
        **kwargs
            Passed to `MLEResults.get_prediction`.

        Returns
        -------
        TBATSPredictionResults
            The predictions and prediction intervals, on the scale of `endog`.

        See Also
        --------
        get_forecast
            Out-of-sample forecasts and prediction intervals.

        Notes
        -----
        With the Box-Cox transformation, the predictions of the transformed
        `endog` are normal. The bounds of the "exact" prediction intervals of
        `endog` are the inverse transformation of the bounds of their
        intervals, so they keep their coverage. The predicted mean is the
        inverse transformation of the predictions, the median of the
        predictive distribution, or with `bias_adjust`, a second-order
        approximation of its mean. The variance and standard error of the
        predicted mean are those of the delta method.

        With `method` "simulated", the in-sample predictions draw one
        innovation for each period, and the forecasts simulate paths from the
        end of the sample. The bounds of the intervals are quantiles of the
        simulated values, and their variance is the variance of the
        predictions. The predicted mean does not change.
        """
        method = string_like(method, "method", options=("exact", "simulated"))
        no_output = {
            "filtered": self.filter_results.memory_no_filtered_cov,
            "smoothed": self.smoothed_state is None,
        }
        if no_output.get(information_set, False):
            raise ValueError(
                f'information_set="{information_set}" requires results that '
                "keep the filtered covariances and the smoother output, from "
                "fit with conserve_memory=False or from smooth."
            )
        bias_adjust = bool_like(bias_adjust, "bias_adjust")
        bootstrap = bool_like(bootstrap, "bootstrap")
        simulated = method == "simulated"
        if simulated:
            simulate_repetitions = int_like(
                simulate_repetitions, "simulate_repetitions"
            )
            if simulate_repetitions < 2:
                raise ValueError("simulate_repetitions must be at least 2.")
            if dynamic is not False or information_set != "predicted":
                raise NotImplementedError(
                    'method="simulated" supports only one-step in-sample '
                    'predictions (dynamic=False, information_set="predicted") '
                    "and forecasts."
                )
        elif bootstrap or rng is not None:
            raise ValueError('bootstrap and rng require method="simulated".')
        prediction = (
            super()
            .get_prediction(
                start=start,
                end=end,
                dynamic=dynamic,
                information_set=information_set,
                signal_only=signal_only,
                index=index,
                **kwargs,
            )
            ._results
        )
        simulations = None
        if simulated:
            simulations = self._simulate_predictions(
                prediction, start, end, index, simulate_repetitions, bootstrap, rng
            )
        results_class, wrapper_class = self._prediction_classes
        return wrapper_class(
            results_class(
                prediction,
                box_cox_lambda=self._box_cox_lambda,
                bias_adjust=bias_adjust,
                simulations=simulations,
            )
        )

    def get_forecast(
        self, steps=1, signal_only=False, *, method="exact", bias_adjust=False, **kwargs
    ):
        r"""
        Out-of-sample forecasts and prediction intervals

        Parameters
        ----------
        steps : int, str, or datetime, optional
            If an integer, the number of steps to forecast from the end of the
            sample. Can also be a date string to parse or a datetime type.
            Default is 1.
        signal_only : bool, optional
            Present for compatibility. The model has no measurement error, so
            the signal is the prediction of `endog`, and this has no effect.
        method : {"exact", "simulated"}, optional
            How the prediction intervals are computed. Default is "exact".
            See `get_prediction`.
        bias_adjust : bool, optional
            Whether `predicted_mean` is the mean of the forecast distribution
            of `endog` instead of its median. Default is False.
        **kwargs
            Passed to `get_prediction`, for example `simulate_repetitions`,
            `bootstrap` and `rng` of simulated intervals.

        Returns
        -------
        TBATSPredictionResults
            The forecasts and prediction intervals, on the scale of `endog`.

        See Also
        --------
        get_prediction
            Predictions, forecasts and prediction intervals.
        """
        return super().get_forecast(
            steps,
            signal_only=signal_only,
            method=method,
            bias_adjust=bias_adjust,
            **kwargs,
        )

    def _simulate_predictions(
        self, prediction, start, end, index, repetitions, bootstrap, rng
    ):
        # Simulated values of the transformed endog of each prediction: the
        # one-step prediction plus an innovation for in-sample periods, and
        # paths from the end of the sample for the forecasts
        model = self.model
        start = 0 if start is None else start
        start, end, out_of_sample, _ = model._get_prediction_index(start, end, index)
        npredictions = prediction._predicted_mean.shape[0]
        n_in_sample = max(end - start + 1, 0)
        n_forecasts = npredictions - n_in_sample
        rng = check_random_state(rng)
        if bootstrap:
            resid = np.real(self.filter_results.forecasts_error[0])
            resid = resid[np.isfinite(resid)]

            def draw(size):
                return rng.choice(resid, size=size)

        else:
            # The variance of the innovation, which includes a concentrated
            # scale
            sigma = np.sqrt(np.real(self.filter_results.state_cov[0, 0, 0]))

            def draw(size):
                return sigma * rng.standard_normal(size)

        out = np.empty((npredictions, repetitions))
        mean = np.real(prediction._predicted_mean)
        out[:n_in_sample] = mean[:n_in_sample, None] + draw((n_in_sample, repetitions))
        if n_forecasts:
            model.update(self.params, transformed=True, includes_fixed=True)
            w = np.real(model["w"])
            F = np.real(model["F"])
            g = np.real(model["g"])
            x = np.real(self.filter_results.predicted_state[:-1, -1])
            x = np.repeat(x[:, None], repetitions, axis=1)
            paths = np.empty((out_of_sample, repetitions))
            for h in range(out_of_sample):
                shock = draw(repetitions)
                paths[h] = w[0] @ x + shock
                x = F @ x + g * shock
            # Forecasts that start after the end of the sample skip the
            # first steps of the paths
            out[n_in_sample:] = paths[out_of_sample - n_forecasts :]
        return self._untransform(out)

    def _apply(self, mod, refit=False, fit_kwargs=None):
        fit_kwargs = {} if fit_kwargs is None else dict(fit_kwargs)
        if mod.initialization_method == "known" and np.array_equal(
            mod.initial_state, np.asarray(self.initial_state)
        ):
            # The seed states of these results count as parameters of the new
            # ones if they do here, so that the information criteria agree
            mod._seeds_estimated = self._seeds_estimated
        if refit:
            # The estimates can be on the limit of the admissible parameters,
            # which is tighter for a longer sample
            start_params = mod._shrink_to_admissible(
                self.params, fixed=self.fixed_params
            )
            fit_kwargs.setdefault("start_params", start_params)
        elif self.filter_results.memory_no_filtered_cov:
            fit_kwargs.setdefault("conserve_memory", mod._conserve_memory_options())
        return super()._apply(mod, refit=refit, fit_kwargs=fit_kwargs)

    def _seed_state_kwargs(self, kwargs):
        # Keyword arguments of a new model that starts from the seed states
        # of these results
        kwargs.setdefault("initialization_method", "known")
        kwargs.setdefault("initial_state", np.asarray(self.initial_state))
        return kwargs

    def get_smoothed_decomposition(
        self, decomposition_of="smoothed_state", state_index=None
    ):
        if self.smoothed_state is None:
            raise ValueError(
                "get_smoothed_decomposition requires results that keep the "
                "smoother output, from fit with conserve_memory=False or from "
                "smooth."
            )
        return super().get_smoothed_decomposition(
            decomposition_of=decomposition_of, state_index=state_index
        )

    get_smoothed_decomposition.__doc__ = MLEResults.get_smoothed_decomposition.__doc__

    def append(
        self,
        endog,
        exog=None,
        refit=False,
        fit_kwargs=None,
        copy_initialization=False,
        **kwargs,
    ):
        """
        Recreate the results object with new data appended to the original data

        Parameters
        ----------
        endog : array_like
            New observations from the modeled time-series process.
        exog : None
            Not supported.
        refit : bool, optional
            Whether to re-fit the parameters, and with the concentrated
            initialization the seed states, using the new dataset. Default is
            False.
        fit_kwargs : dict, optional
            Keyword arguments to pass to `fit` (if `refit=True`) or `filter`
            / `smooth`.
        copy_initialization : bool, optional
            Whether the new model starts from the seed states of these
            results also with `refit`. Default is False.
        **kwargs
            Keyword arguments to pass to the constructor of the new model.

        Returns
        -------
        TBATSResults
            The results of the model with the appended data.

        See Also
        --------
        statsmodels.tsa.statespace.mlemodel.MLEResults.append

        Notes
        -----
        Without `refit`, the seed states, like the parameters, are those of
        these results (``initialization_method="known"``), so the results of
        the original periods do not change. Seed states that were estimated
        still count as parameters in ``df_model`` and the information criteria.
        """
        copy_initialization = bool_like(copy_initialization, "copy_initialization")
        refit = bool_like(refit, "refit")
        if copy_initialization or not refit:
            kwargs = self._seed_state_kwargs(kwargs)
        return super().append(
            endog, exog=exog, refit=refit, fit_kwargs=fit_kwargs, **kwargs
        )

    def apply(
        self,
        endog,
        exog=None,
        refit=False,
        fit_kwargs=None,
        copy_initialization=False,
        **kwargs,
    ):
        """
        Apply the fitted parameters to new data unrelated to the original data

        Parameters
        ----------
        endog : array_like
            The observations of the new dataset.
        exog : None
            Not supported.
        refit : bool, optional
            Whether to re-fit the parameters using the new dataset. Default is
            False.
        fit_kwargs : dict, optional
            Keyword arguments to pass to `fit` (if `refit=True`) or `filter`
            / `smooth`.
        copy_initialization : bool, optional
            Whether the new model starts from the seed states of these
            results. Default is False: the new model has the initialization
            of this model, so with the concentrated initialization, its seed
            states are those of the new data.
        **kwargs
            Keyword arguments to pass to the constructor of the new model.

        Returns
        -------
        TBATSResults
            The results of the model applied to the new data.

        Warns
        -----
        EstimationWarning
            If the seed states are estimated and the parameters are not
            admissible for the new data. Estimates on the limit of the
            admissible parameters are not admissible for a longer sample, see
            the Notes of `TBATS`.

        See Also
        --------
        statsmodels.tsa.statespace.mlemodel.MLEResults.apply
        """
        if bool_like(copy_initialization, "copy_initialization"):
            kwargs = self._seed_state_kwargs(kwargs)
        return super().apply(
            endog, exog=exog, refit=refit, fit_kwargs=fit_kwargs, **kwargs
        )

    def extend(self, endog, exog=None, fit_kwargs=None, **kwargs):
        """
        Recreate the results object for new data that extends the original data

        Parameters
        ----------
        endog : array_like
            New observations from the modeled time-series process.
        exog : None
            Not supported.
        fit_kwargs : dict, optional
            Keyword arguments to pass to `filter` or `smooth`.
        **kwargs
            Keyword arguments to pass to the constructor of the new model.

        Returns
        -------
        TBATSResults
            The results of the new observations, which start from the states
            at the end of the original data.

        See Also
        --------
        statsmodels.tsa.statespace.mlemodel.MLEResults.extend
        """
        # The new model starts from x_n, the states after the last
        # observation, including the ARMA states
        kwargs.setdefault("initialization_method", "known")
        kwargs.setdefault(
            "initial_state", np.real(self.filter_results.predicted_state[:-1, -1])
        )
        return super().extend(endog, exog=exog, fit_kwargs=fit_kwargs, **kwargs)

    def _model_name(self):
        # The name of R's forecast::tbats: Box-Cox parameter, ARMA order,
        # damping parameter (1 for a trend without damping, - for no trend)
        # and the period and harmonics of each seasonal component
        model = self.model
        lmbda = "1"
        if model.box_cox:
            lmbda = f"{np.round(self._box_cox_lambda, 3):g}"
        phi = "-"
        if model.damped_trend:
            value = np.real(self.params[model.param_names.index("phi")])
            phi = f"{np.round(value, 3):g}"
        elif model.trend:
            phi = "1"
        p, q = model.order
        name = f"{model._name}({lmbda}, {{{p},{q}}}, {phi}"
        if model.seasonal:
            name += f", {{{', '.join(model._season_names())}}}"
        return name + ")"

    @Appender(MLEResults.summary.__doc__)
    def summary(self, alpha=0.05, start=None):
        summary = super().summary(
            alpha=alpha, start=start, model_name=self._model_name()
        )
        model = self.model
        names = model.state_names[: np.size(self.initial_state)]
        header = [f"initialization method: {model.initialization_method}"]
        data = [[forg(value, prec=4)] for value in np.asarray(self.initial_state)]
        summary.tables.append(SimpleTable(data, header, names, txt_fmt=fmt_params))
        return summary

    def plot_components(self, *, observed=True, resid=False, figsize=None):
        """
        Plot the decomposition of the model into its components

        Parameters
        ----------
        observed : bool, optional
            Whether to plot the observed series, Box-Cox transformed if the
            model is. Default is True.
        resid : bool, optional
            Whether to plot the residuals. Default is False.
        figsize : tuple of float, optional
            The size of the figure.

        Returns
        -------
        Figure
            The figure, with one plot for the observed series and each
            component in `components`.
        """
        from statsmodels.graphics.utils import _import_mpl

        plt = _import_mpl()
        observed = bool_like(observed, "observed")
        resid = bool_like(resid, "resid")
        names = self._component_names()
        components = np.asarray(self.components)
        if isinstance(self.data, PandasData):
            index = _plot_index(self.data.row_labels)
        else:
            index = np.arange(self.nobs)
        series = []
        if observed:
            name = "observed" if self._box_cox_lambda is None else "transformed"
            series.append((name, self._transformed_endog()))
        series += [(name, components[:, i]) for i, name in enumerate(names)]
        if resid:
            series.append(("residuals", np.real(np.asarray(self.resid))))
        fig, axes = plt.subplots(
            len(series), 1, figsize=figsize, sharex=True, squeeze=False
        )
        for ax, (name, values) in zip(axes[:, 0], series, strict=True):
            ax.plot(index, values, color="k", linewidth=1)
            ax.set_ylabel(name)
        fig.suptitle(f"Decomposition by {self._model_name()} model")
        fig.tight_layout()
        return fig

    def plot_forecast(
        self,
        steps=1,
        *,
        alpha=(0.2, 0.05),
        history=None,
        ax=None,
        figsize=None,
        **kwargs,
    ):
        """
        Plot the forecasts and their prediction intervals

        Parameters
        ----------
        steps : int, str, or datetime, optional
            If an integer, the number of steps to forecast from the end of the
            sample. Can also be a date string to parse or a datetime type.
            Default is 1.
        alpha : float or array_like of float, optional
            The significance level of each prediction interval, shaded from
            the narrowest. Default is (0.2, 0.05), the 80% and 95% intervals.
        history : int, optional
            The number of observations at the end of the sample to plot.
            Default is all of them.
        ax : Axes, optional
            The axes to plot on. Default is a new figure.
        figsize : tuple of float, optional
            The size of a new figure.
        **kwargs
            Passed to `get_forecast`, for example `method` or `bias_adjust`.

        Returns
        -------
        Figure
            The figure of the axes.
        """
        from statsmodels.graphics.utils import create_mpl_ax

        alpha = array_like(alpha, "alpha", ndim=1)
        if np.any((alpha <= 0) | (alpha >= 1)):
            raise ValueError("Each alpha must be between 0 and 1.")
        history = int_like(history, "history", optional=True)
        if history is not None and history < 1:
            raise ValueError("history must be positive.")
        if ax is None and figsize is not None:
            fig, ax = create_mpl_ax()
            fig.set_size_inches(figsize)
        else:
            fig, ax = create_mpl_ax(ax)
        forecast = self.get_forecast(steps, **kwargs)
        mean = forecast.predicted_mean
        endog = self.model.endog[:, 0]
        if isinstance(self.data, PandasData):
            index = _plot_index(self.data.row_labels)
            forecast_index = _plot_index(mean.index)
        else:
            index = np.arange(self.nobs)
            forecast_index = np.arange(self.nobs, self.nobs + len(mean))
        start = 0 if history is None else max(self.nobs - history, 0)
        ax.plot(index[start:], endog[start:], color="k", linewidth=1)
        # The widest interval first and lightest, so that the narrower ones
        # are on top and darker
        for i, level in enumerate(np.sort(alpha)):
            ci = np.asarray(forecast.conf_int(alpha=level))
            shade = 0.85 - 0.3 * i / max(len(alpha) - 1, 1)
            ax.fill_between(
                forecast_index,
                ci[:, 0],
                ci[:, 1],
                color=str(shade),
                label=f"{1 - level:.0%}",
            )
        ax.plot(forecast_index, np.asarray(mean), color="C0", label="forecast")
        ax.legend(loc="upper left")
        ax.set_title(f"Forecasts from {self._model_name()}")
        return fig


class TBATSResultsWrapper(MLEResultsWrapper):
    _attrs = {}
    _wrap_attrs = wrap.union_dicts(MLEResultsWrapper._wrap_attrs, _attrs)
    _methods = {}
    _wrap_methods = wrap.union_dicts(MLEResultsWrapper._wrap_methods, _methods)


wrap.populate_wrapper(TBATSResultsWrapper, TBATSResults)


class BATSResults(TBATSResults):
    """
    Results from fitting a BATS model

    .. versionadded:: 0.16.0

    Parameters
    ----------
    model : BATS
        The fitted model instance.
    params : ndarray
        The fitted parameters.
    filter_results : FilterResults or SmootherResults
        The output of the Kalman filter or smoother.
    cov_type : str, optional
        The type of covariance matrix estimator.
    **kwargs
        Passed to `MLEResults`.

    See Also
    --------
    statsmodels.tsa.statespace.tbats.BATS
    statsmodels.tsa.statespace.tbats.TBATSResults
        The results of a TBATS model, which have the same attributes and
        methods.
    """

    @property
    def _prediction_classes(self):
        return BATSPredictionResults, BATSPredictionResultsWrapper


class BATSResultsWrapper(TBATSResultsWrapper):
    pass


wrap.populate_wrapper(BATSResultsWrapper, BATSResults)


class TBATSPredictionResults(PredictionResults):
    """
    Predictions of a TBATS model on the scale of `endog`

    .. versionadded:: 0.16.0

    Parameters
    ----------
    prediction : PredictionResults
        The predictions of the transformed `endog`, as given by
        `MLEResults.get_prediction`.
    box_cox_lambda : float, optional
        The Box-Cox parameter. Default is no transformation.
    bias_adjust : bool, optional
        Whether `predicted_mean` is the mean of the predictive distribution
        instead of its median. Default is False.
    simulations : ndarray, optional
        Simulated values of `endog` of each prediction, shaped
        (npredictions, repetitions), for simulated prediction intervals.

    Attributes
    ----------
    method : str
        "exact" or "simulated", how the prediction intervals are computed.
    bias_adjust : bool
        Whether `predicted_mean` is the mean of the predictive distribution.
    box_cox_lambda : float or None
        The Box-Cox parameter, None without the transformation.

    See Also
    --------
    statsmodels.tsa.statespace.tbats.TBATSResults.get_prediction

    Notes
    -----
    Without the Box-Cox transformation and simulations, these are the
    predictions of `MLEResults.get_prediction`. See
    `TBATSResults.get_prediction` for the other cases.
    """

    def __init__(
        self, prediction, box_cox_lambda=None, bias_adjust=False, simulations=None
    ):
        # The predictions of the transformed endog, which are changed below
        self.__dict__.update(prediction.__dict__)
        self.box_cox_lambda = box_cox_lambda
        self.bias_adjust = bias_adjust
        self.method = "exact" if simulations is None else "simulated"
        self._simulations = simulations
        mean = self._predicted_mean
        var = self._var_pred_mean
        self._transformed_mean = mean
        self._transformed_var = var
        if box_cox_lambda is not None:
            if bias_adjust:
                self._predicted_mean = _inv_box_cox_mean(mean, var, box_cox_lambda)
            else:
                self._predicted_mean = _inv_box_cox(mean, box_cox_lambda)
            slope = _inv_box_cox_derivative(mean, box_cox_lambda)
            self._var_pred_mean = var * slope**2
        if simulations is not None:
            self._var_pred_mean = simulations.var(axis=1, ddof=1)

    @property
    def transformed_mean(self):
        """(ndarray or Series) The predictions of the transformed `endog`"""
        return self._wrap_pandas(self._transformed_mean, "transformed_mean")

    @property
    def transformed_var(self):
        """(ndarray or Series) The variance of `transformed_mean`"""
        return self._wrap_pandas(self._transformed_var, "transformed_var")

    @property
    def simulations(self):
        """
        (ndarray, DataFrame or None) The simulated values of `endog`

        One row for each prediction and one column for each repetition, or
        None if the prediction intervals are not simulated.
        """
        if self._simulations is None:
            return None
        if self._use_pandas:
            return pd.DataFrame(self._simulations, index=self._row_labels)
        return self._simulations

    def conf_int(self, method="endpoint", alpha=0.05, **kwds):
        """
        Prediction intervals of `endog`

        Parameters
        ----------
        method : str, optional
            Not used. Present for compatibility.
        alpha : float, optional
            The significance level of the intervals. Default is 0.05, the
            95% intervals.
        **kwds
            Not used. Present for compatibility.

        Returns
        -------
        ndarray or DataFrame
            The lower and upper bounds of the interval of each prediction.
        """
        if self.box_cox_lambda is None and self._simulations is None:
            return super().conf_int(method=method, alpha=alpha, **kwds)
        alpha = float_like(alpha, "alpha")
        if not 0 < alpha < 1:
            raise ValueError("alpha must be between 0 and 1.")
        if self._simulations is not None:
            lower = np.quantile(self._simulations, alpha / 2, axis=1)
            upper = np.quantile(self._simulations, 1 - alpha / 2, axis=1)
        else:
            var = np.array(self._transformed_var, dtype=float, copy=True)
            # Rounding can make a zero variance negative
            var[var < 0] = np.nan
            half = norm.ppf(1 - alpha / 2) * np.sqrt(var)
            lower = _inv_box_cox(self._transformed_mean - half, self.box_cox_lambda)
            upper = _inv_box_cox(self._transformed_mean + half, self.box_cox_lambda)
        conf_int = np.column_stack([lower, upper])
        if self._row_labels is not None:
            name = self.model.data.ynames
            conf_int = pd.DataFrame(
                conf_int,
                index=self.row_labels,
                columns=[f"lower {name}", f"upper {name}"],
            )
        return conf_int


class TBATSPredictionResultsWrapper(PredictionResultsWrapper):
    _attrs = {}
    _wrap_attrs = wrap.union_dicts(PredictionResultsWrapper._wrap_attrs, _attrs)
    _methods = {}
    _wrap_methods = wrap.union_dicts(PredictionResultsWrapper._wrap_methods, _methods)


wrap.populate_wrapper(TBATSPredictionResultsWrapper, TBATSPredictionResults)


class BATSPredictionResults(TBATSPredictionResults):
    """
    Predictions of a BATS model on the scale of `endog`

    .. versionadded:: 0.16.0

    See Also
    --------
    statsmodels.tsa.statespace.tbats.BATSResults.get_prediction
    statsmodels.tsa.statespace.tbats.TBATSPredictionResults
        The predictions of a TBATS model, which have the same parameters,
        attributes and methods.
    """


class BATSPredictionResultsWrapper(TBATSPredictionResultsWrapper):
    pass


wrap.populate_wrapper(BATSPredictionResultsWrapper, BATSPredictionResults)


class TBATSSelectionResults:
    """
    The model selected by `tbats_select`

    .. versionadded:: 0.16.0

    Parameters
    ----------
    results : TBATSResults
        The results of the selected model.
    candidates : DataFrame
        The specification and information criterion of each fitted model.
    ic : str
        The information criterion of the selection.

    Attributes
    ----------
    model : TBATS
        The selected model.
    results : TBATSResults
        The results of the selected model.
    candidates : DataFrame
        One row for each fitted model, in the order of the fits, with its
        options ``seasonal``, ``box_cox``, ``trend``, ``damped_trend``,
        ``harmonics`` and ``order``, and its information criterion.
    ic : str
        The information criterion of the selection.

    See Also
    --------
    statsmodels.tsa.statespace.tbats.tbats_select
    """

    def __init__(self, results, candidates, ic):
        self.results = results
        self.model = results.model
        self.candidates = candidates
        self.ic = ic

    def __repr__(self):
        return (
            f"{self.__class__.__name__}(model={self.results._model_name()}, "
            f"{self.ic}={getattr(self.results, self.ic):.4f}, "
            f"candidates={len(self.candidates)})"
        )


class BATSSelectionResults(TBATSSelectionResults):
    """
    The model selected by `bats_select`

    .. versionadded:: 0.16.0

    See Also
    --------
    statsmodels.tsa.statespace.tbats.bats_select
    statsmodels.tsa.statespace.tbats.TBATSSelectionResults
        The model selected by `tbats_select`, which has the same parameters
        and attributes.
    """


def _selection_results(results, candidates, ic):
    bats = isinstance(results.model, BATS)
    results_class = BATSSelectionResults if bats else TBATSSelectionResults
    return results_class(results, candidates, ic)


def tbats_select(
    endog,
    periods=None,
    *,
    box_cox=None,
    trend=None,
    damped_trend=None,
    arma_errors=True,
    max_harmonics=None,
    max_order=(4, 2),
    ic="aic",
    initialization_method="concentrated",
    candidate_initialization=None,
    fast_fit=True,
    n_jobs=1,
    period_names=None,
    fit_kwargs=None,
    dates=None,
    freq=None,
):
    """
    Select the specification of a TBATS model by an information criterion

    .. versionadded:: 0.16.0

    Parameters
    ----------
    endog : array_like
        The observed time-series process :math:`y`, without missing values.
        If it is constant, the selected model is a constant level, as in the
        R package forecast, which is not estimated.
    periods : array_like, optional
        The lengths of the seasonal periods, see `TBATS`. Each must be
        smaller than half the number of observations, and repeated periods
        are dropped with a warning. The default, None, uses the period of the
        frequency of the date index of `endog` (12 for monthly data, 4 for
        quarterly data, 7 for daily data), as the R package forecast does,
        if it is larger than 2 and smaller than half the number of
        observations, and otherwise selects a model without seasonality. An
        empty sequence selects a model without seasonality.
    box_cox : bool, optional
        Whether to use the Box-Cox transformation. The default, None, tries
        models with and without it if `endog` is positive.
    trend : bool, optional
        Whether to include a trend. The default, None, tries models with and
        without it.
    damped_trend : bool, optional
        Whether to damp the trend. The default, None, tries models with and
        without damping if the model has a trend.
    arma_errors : bool, optional
        Whether to try ARMA errors in the selected model. Default is True.
    max_harmonics : int or array_like of int, optional
        The largest number of harmonics of each period, one value for all
        periods or one for each. The number of harmonics :math:`k` of a period
        :math:`m` is also limited by :math:`2k < m`. Default is 24, which is
        enough for the daily pattern of half-hourly data.
    max_order : tuple of int, optional
        The largest orders (p, q) of the ARMA errors. Default is (4, 2).
    ic : {"aic", "aicc", "bic", "hqic"}, optional
        The information criterion that selects the model. Default is "aic".
    initialization_method : {"concentrated", "start"}, optional
        How the seed states of the selected model are set, see `TBATS`.
        Default is "concentrated".
    candidate_initialization : {"concentrated", "start"}, optional
        How the seed states of the candidate models are set. The default,
        None, uses `initialization_method`. "start", as in the R package
        forecast, fixes them at the start parameters of each candidate, and
        the selected model is then refit with `initialization_method` if that
        differs.
    fast_fit : bool, optional
        Whether to fit the candidate models by one Nelder-Mead optimizer with
        a loose tolerance and refit only the selected model with `fit_kwargs`.
        If False, every candidate is fit with `fit_kwargs`, which takes
        several times longer. Default is True.
    n_jobs : int, optional
        The number of processes that select the harmonics of the forms of the
        model (the combinations of seasonality, `box_cox`, `trend` and
        `damped_trend`) in
        parallel with joblib, as ``use.parallel`` does in the R package
        forecast. -1 uses all CPUs. Default is 1, no parallel processes.
        Processes take time to start, so this pays off for long series.
    period_names : sequence of str, optional
        The names of the seasonal periods, see `TBATS`.
    fit_kwargs : dict, optional
        Keyword arguments passed to `TBATS.fit`. ``disp`` is False
        unless given. With `fast_fit`, they apply to the fits of the
        candidates too, except that the optimizer is Nelder-Mead unless
        ``method`` is given.
    dates : array_like of datetime, optional
        An array-like object of datetime objects. If a pandas object is given
        for `endog`, it is assumed to have a DateIndex.
    freq : str, optional
        The frequency of the time-series. A pandas offset or 'B', 'D', 'W',
        'M', 'A', or 'Q'. This is optional if dates are given.

    Returns
    -------
    TBATSSelectionResults
        The selected model, its results and the table of all fitted models.

    See Also
    --------
    statsmodels.tsa.statespace.tbats.TBATS
    statsmodels.tsa.stattools.arma_order_select_ic

    Notes
    -----
    The selection is similar to that of De Livera, Hyndman and Snyder
    (2011) [1]_. The candidates are the combinations of the Box-Cox
    transformation, the trend and its damping, with and without seasonality, so
    that a model without seasonality can be selected if `periods` is given. For
    each of them with seasonality, the number of harmonics of each period is
    chosen in the order of `periods`: the search doubles the number of harmonics, 1, 2, 4,
    ..., up to the largest possible number, until the information criterion
    did not improve twice in a row, and then moves up and down from the best
    of them, one at a time, while the criterion falls. Harmonics whose
    frequency is also that of a harmonic of a shorter period are not used. Of
    these models, the one with the smallest information criterion is kept. With
    `arma_errors`, the ARMA order of its errors is selected by
    `arma_order_select_ic` on its residuals, and the model with ARMA errors
    replaces it if its information criterion is smaller.

    With `ic` "aic", the default, ARMA errors are often selected for series that
    have none, since the best of many orders is compared. In simulations this
    happened in almost half of the series, with little effect on the forecasts.
    "bic" selected none in the same series.

    Each candidate is a maximum likelihood estimation, so the selection can
    take long for long series or many periods. With `fast_fit`, the
    candidates are fit quickly and only the selected model is fit with
    `fit_kwargs`. The information criteria in `candidates` are then those of
    the quick fits, and the one of `results` is that of the final fit. The
    candidates' seed states can also be fixed at their start parameters,
    as in the R package forecast, with ``candidate_initialization="start"``,
    which is faster but can rank the candidates differently from the final
    fit. Candidates with at least as many estimated parameters (counting
    the seed states and the scale) as observations are skipped. Restricting
    `box_cox`, `trend`, `damped_trend` and `max_harmonics` reduces the number
    of candidates.

    References
    ----------
    .. [1] De Livera, A. M., Hyndman, R. J. and Snyder, R. D. (2011).
       Forecasting time series with complex seasonal patterns using
       exponential smoothing. Journal of the American Statistical
       Association, 106(496), 1513-1527.

    Examples
    --------
    >>> import statsmodels.api as sm
    >>> from statsmodels.tsa.statespace.tbats import tbats_select
    >>> data = sm.datasets.elec_equip.load().data
    >>> sel = tbats_select(data, periods=[12], box_cox=False, arma_errors=False)
    >>> candidates = sel.candidates
    >>> fcast = sel.results.forecast(12)
    """
    return _tbats_select(
        endog,
        periods,
        box_cox=box_cox,
        trend=trend,
        damped_trend=damped_trend,
        arma_errors=arma_errors,
        max_harmonics=max_harmonics,
        max_order=max_order,
        ic=ic,
        initialization_method=initialization_method,
        period_names=period_names,
        fit_kwargs=fit_kwargs,
        dates=dates,
        freq=freq,
        candidate_initialization=candidate_initialization,
        fast_fit=fast_fit,
        n_jobs=n_jobs,
    )


def bats_select(
    endog,
    periods=None,
    *,
    box_cox=None,
    trend=None,
    damped_trend=None,
    arma_errors=True,
    max_order=(4, 2),
    ic="aic",
    initialization_method="concentrated",
    candidate_initialization=None,
    fast_fit=True,
    n_jobs=1,
    period_names=None,
    fit_kwargs=None,
    dates=None,
    freq=None,
):
    """
    Select the specification of a BATS model by an information criterion

    .. versionadded:: 0.16.0

    Parameters
    ----------
    endog : array_like
        The observed time-series process :math:`y`, see `tbats_select`.
    periods : array_like of int, optional
        The lengths of the seasonal periods, integers of at least 2, smaller
        than half the number of observations. Default is the period of the
        frequency of a date index of `endog`, if it has one.
    box_cox : bool, optional
        See `tbats_select`.
    trend : bool, optional
        See `tbats_select`.
    damped_trend : bool, optional
        See `tbats_select`.
    arma_errors : bool, optional
        See `tbats_select`.
    max_order : tuple of int, optional
        See `tbats_select`.
    ic : {"aic", "aicc", "bic", "hqic"}, optional
        See `tbats_select`.
    initialization_method : {"concentrated", "start"}, optional
        See `tbats_select`.
    candidate_initialization : {"concentrated", "start"}, optional
        See `tbats_select`.
    fast_fit : bool, optional
        See `tbats_select`.
    n_jobs : int, optional
        See `tbats_select`.
    period_names : list of str, optional
        See `tbats_select`.
    fit_kwargs : dict, optional
        See `tbats_select`.
    dates : array_like of datetime, optional
        See `tbats_select`.
    freq : str, optional
        See `tbats_select`.

    Returns
    -------
    BATSSelectionResults
        The selected `BATS` results and the candidates.

    See Also
    --------
    BATS
        The model.
    tbats_select
        The selection of a model with trigonometric seasonal components.

    Notes
    -----
    The selection is that of `tbats_select`, without the search for the number
    of harmonics: each seasonal period has one state per season. It differs from
    ``forecast::bats`` in R, which chooses the ARMA order of every candidate
    model and estimates the parameters with fixed seed states.

    Examples
    --------
    >>> import statsmodels.api as sm
    >>> from statsmodels.tsa.statespace.tbats import bats_select
    >>> data = sm.datasets.elec_equip.load().data
    >>> sel = bats_select(data, periods=[12], box_cox=False, arma_errors=False)
    >>> fcast = sel.results.forecast(12)
    """
    return _tbats_select(
        endog,
        periods,
        box_cox=box_cox,
        trend=trend,
        damped_trend=damped_trend,
        arma_errors=arma_errors,
        max_harmonics=None,
        max_order=max_order,
        ic=ic,
        initialization_method=initialization_method,
        period_names=period_names,
        fit_kwargs=fit_kwargs,
        dates=dates,
        freq=freq,
        candidate_initialization=candidate_initialization,
        fast_fit=fast_fit,
        n_jobs=n_jobs,
        model_class=BATS,
    )


def _search_harmonics(fit, spec, i, max_k, harmonics, res, value):
    # The number of harmonics of period i. The criterion often has several
    # local minima, so double the number, up to the largest, until it did not
    # improve twice in a row, and then move up and down from the best number
    # while the criterion falls. res and value are those of one harmonic, and
    # the best number fitted is kept.
    start = res.params
    fits = {1: (res, value)}

    def criterion(k):
        if k not in fits:
            trial = list(harmonics)
            trial[i] = k
            # The parameters do not depend on the harmonics
            fits[k] = fit(start_params=start, harmonics=trial, **spec)
        return fits[k][1]

    k, best, misses = 1, value, 0
    while k < max_k and misses < 2:
        k = min(2 * k, max_k)
        misses = 0 if criterion(k) < best else misses + 1
        best = min(best, criterion(k))
    center = min(fits, key=criterion)
    for step in (1, -1):
        k = center
        while 1 <= k + step <= max_k and criterion(k + step) < criterion(k):
            k += step
    k = min(fits, key=criterion)
    out = list(harmonics)
    out[i] = k
    return out, *fits[k]


def _distinct_harmonics(periods, max_k):
    # Harmonic j of period m has the frequency j / m. The harmonics of each
    # period stop before the first whose frequency is that of a harmonic of a
    # shorter period s, l / s with l = j s / m a whole number, as the two
    # seasonal components could not be told apart
    out = []
    for period, k in zip(periods, max_k, strict=True):
        ratios = np.outer(np.arange(1, k + 1), periods[periods < period]) / period
        overlap = np.any(np.isclose(ratios, np.round(ratios), rtol=0, atol=1e-8), 1)
        out.append(int(np.argmax(overlap)) if overlap.any() else int(k))
    return np.array(out, dtype=np.intp)


def _n_estimated(model):
    # The free parameters, estimated seed states and concentrated scale, as in
    # df_model
    n = len(model.param_names) + int(model.ssm.filter_concentrated)
    if model._has_fixed_params:
        n -= len(model._fixed_params)
    if model._seeds_estimated:
        n += model.k_seed_states
    return n


def _selected_spec(model):
    # The options of a candidate model that the selection chooses
    spec = {
        "seasonal": model.seasonal,
        "box_cox": model.box_cox,
        "trend": model.trend,
        "damped_trend": model.damped_trend,
        "order": model.order,
    }
    if model.harmonics is not None and model.seasonal:
        spec["harmonics"] = list(model.harmonics)
    return spec


def _screen_fit_kwargs(fit_kwargs, fast_fit):
    # The arguments of fit for the candidates: with fast_fit, one loose
    # Nelder-Mead optimizer, unless the user chooses an optimizer
    screen_kwargs = dict(fit_kwargs)
    if fast_fit and "method" not in fit_kwargs:
        method_kwargs = dict_like(
            fit_kwargs.get("method_kwargs"), "method_kwargs", optional=True
        )
        nm_kwargs = {} if method_kwargs is None else method_kwargs.get("nm", {})
        screen_kwargs["method"] = "nm"
        screen_kwargs["method_kwargs"] = {"nm": {"xtol": _SCREEN_XTOL, **nm_kwargs}}
        screen_kwargs.setdefault("restarts", 3)
    return screen_kwargs


def _constant_selection(model_class, endog, y, ic, **kwargs):
    # A constant level that is not estimated, for a constant endog
    mod = model_class(
        endog, initialization_method="known", initial_state=y[:1], **kwargs
    )
    # The variance of the errors is zero
    with np.errstate(divide="ignore", invalid="ignore"):
        res = mod.smooth([1.0], cov_type="none")
    columns = ["seasonal", "box_cox", "trend", "damped_trend"]
    columns += ["harmonics", "order", ic]
    return _selection_results(res, pd.DataFrame(columns=columns), ic)


def _valid_periods(periods, trigonometric):
    # TBATS needs periods larger than 2 for one harmonic, BATS integers
    if trigonometric:
        return np.all((periods > 2) & np.isfinite(periods))
    # nan and inf fail the comparison of the remainder
    with np.errstate(invalid="ignore"):
        return np.all((periods >= 2) & (periods % 1 == 0))


def _index_period(data_model, trigonometric):
    # The period of the frequency of the index, as R uses frequency(y)
    if data_model._index_freq is None:
        return None
    from statsmodels.tsa.tsatools import freq_to_period

    try:
        periods = np.array([freq_to_period(data_model._index_freq)], dtype=float)
    except ValueError:
        return None
    if _valid_periods(periods, trigonometric) and periods[0] < data_model.nobs / 2:
        return periods
    return None


def _check_select_periods(periods, period_names, nobs, trigonometric):
    # The distinct periods that are given, or None, and their names
    periods = array_like(periods, "periods", ndim=1)
    if not _valid_periods(periods, trigonometric):
        raise ValueError(
            "Each seasonal period must be larger than 2."
            if trigonometric
            else "Each seasonal period must be an integer of at least 2."
        )
    if np.any(periods >= nobs / 2):
        raise ValueError(
            "Each seasonal period must be smaller than half the number of "
            f"observations, {nobs}."
        )
    keep = np.sort(np.unique(periods, return_index=True)[1])
    if keep.size < periods.size:
        warnings.warn(
            "Repeated seasonal periods are dropped.",
            ValueWarning,
            stacklevel=_stacklevel_outside_statsmodels(),
        )
        periods = periods[keep]
        if period_names is not None:
            period_names = [list(period_names)[i] for i in keep]
    if periods.size == 0:
        return None, period_names
    return np.asarray(periods, dtype=float), period_names


def _largest_harmonics(periods, max_harmonics, trigonometric):
    # The largest number of harmonics of each period, with 2k < m
    if periods is None or not trigonometric:
        if max_harmonics is not None:
            raise ValueError("max_harmonics requires periods.")
        return []
    max_k = _distinct_harmonics(periods, np.ceil(periods / 2).astype(np.intp) - 1)
    if max_harmonics is None:
        limit = _MAX_HARMONICS
    else:
        limit = array_like(max_harmonics, "max_harmonics", ndim=1, dtype=None)
        if limit.size == 1:
            limit = np.repeat(limit, periods.size)
        if limit.shape != periods.shape or not all(
            is_int_like(k) and k >= 1 for k in limit
        ):
            raise ValueError(
                "max_harmonics must be a positive integer, or one for each period."
            )
        limit = limit.astype(np.intp)
    return [int(k) for k in np.minimum(max_k, limit)]


def _candidate_forms(seasonal, box_cox, trend, damped_trend):
    # The combinations of the options that are None, which are not given. A model
    # without seasonality is a candidate as well.
    trends = [(True, False), (True, True)]
    if trend is None and not damped_trend:
        trends = [(False, False), *trends]
    elif trend is False:
        trends = [(False, False)]
    if damped_trend is not None:
        trends = [pair for pair in trends if pair[1] == damped_trend or not pair[0]]
    return [
        {
            "seasonal": use_seasonal,
            "box_cox": use_box_cox,
            "trend": use_trend,
            "damped_trend": use_damped,
        }
        for use_seasonal in ([False, True] if seasonal else [False])
        for use_box_cox in ([False, True] if box_cox is None else [box_cox])
        for use_trend, use_damped in trends
    ]


def _residual_arma(res, max_order, ic):
    # The order of an ARMA model of the residuals, and its parameters
    from statsmodels.tsa.arima.model import ARIMA
    from statsmodels.tsa.stattools import arma_order_select_ic

    # The ARMA orders are limited by the observations left
    free = res.model.nobs - 1 - _n_estimated(res.model)
    max_ar, max_ma = (max(0, min(order, free)) for order in max_order)
    if max(max_ar, max_ma) == 0:
        return (0, 0), None
    resid = np.real(np.asarray(res.resid))
    # The ARMA models of the residuals are auxiliary, and some of their fits do
    # not converge
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        warnings.simplefilter("ignore", EstimationWarning)
        selection = arma_order_select_ic(
            resid, max_ar=max_ar, max_ma=max_ma, ic=ic, trend="n"
        )
        order = tuple(int(o) for o in getattr(selection, f"{ic}_min_order"))
        if order == (0, 0):
            return order, None
        arma = ARIMA(resid, order=(order[0], 0, order[1]), trend="n").fit()
    return order, np.r_[arma.arparams, arma.maparams]


def _arma_start_params(model, params, arma_params):
    # Start from the selected model, with the ARMA model of its residuals or, if
    # that fits worse, without ARMA errors, which is the selected model. The ARMA
    # parameters are the last ones.
    with model._marginal_likelihood():
        # The estimates can be on the boundary of the admissible parameters,
        # where rounding makes them inadmissible in the larger model
        starts = [
            np.r_[params, arma_params],
            model._shrink_to_admissible(np.r_[params, np.zeros(arma_params.size)]),
        ]
        return max(starts, key=model.loglike)


def _tbats_select(
    endog,
    periods,
    *,
    box_cox,
    trend,
    damped_trend,
    arma_errors,
    max_harmonics,
    max_order,
    ic,
    initialization_method,
    period_names,
    fit_kwargs,
    dates,
    freq,
    candidate_initialization,
    fast_fit,
    n_jobs,
    model_class=None,
):
    # The selection of tbats_select and bats_select. candidate_initialization
    # sets the seed states of the candidates, and fast_fit fits them by one
    # loose Nelder-Mead optimizer; either refits the selected model.
    if model_class is None:
        model_class = TBATS
    # Trigonometric seasonal components, with harmonics to select
    trigonometric = model_class is TBATS
    fast_fit = bool_like(fast_fit, "fast_fit")
    n_jobs = int_like(n_jobs, "n_jobs")
    if n_jobs == 0 or n_jobs < -1:
        raise ValueError("n_jobs must be positive or -1.")

    box_cox = bool_like(box_cox, "box_cox", optional=True)
    trend = bool_like(trend, "trend", optional=True)
    damped_trend = bool_like(damped_trend, "damped_trend", optional=True)
    arma_errors = bool_like(arma_errors, "arma_errors")
    ic = string_like(ic, "ic", options=("aic", "aicc", "bic", "hqic"))
    initialization_method = string_like(
        initialization_method,
        "initialization_method",
        options=("concentrated", "start"),
    )
    max_order = array_like(max_order, "max_order", ndim=1, shape=(2,), dtype=None)
    max_order = tuple(int_like(order, "max_order", strict=True) for order in max_order)
    if min(max_order) < 0:
        raise ValueError("max_order must be non-negative.")
    fit_kwargs = dict_like(fit_kwargs, "fit_kwargs", optional=True)
    fit_kwargs = {} if fit_kwargs is None else dict(fit_kwargs)
    fit_kwargs.setdefault("disp", False)
    if damped_trend and trend is False:
        raise ValueError("damped_trend requires trend.")
    screen_initialization = string_like(
        candidate_initialization,
        "candidate_initialization",
        optional=True,
        options=("concentrated", "start"),
    )
    if screen_initialization is None:
        screen_initialization = initialization_method
    screen_kwargs = _screen_fit_kwargs(fit_kwargs, fast_fit)
    refit = (
        screen_kwargs != fit_kwargs or screen_initialization != initialization_method
    )
    if refit:
        # The covariance of the candidates is not used
        screen_kwargs["cov_type"] = "none"

    # The model checks endog, and gives it as an array with its index
    data_model = TBATS(
        endog,
        initialization_method="known",
        initial_state=[0.0],
        dates=dates,
        freq=freq,
    )
    y = np.asarray(data_model.endog).ravel()
    nobs = y.shape[0]
    if np.any(np.isnan(y)):
        raise ValueError(
            "The selection does not allow missing values in endog. TBATS and "
            'BATS do, with initialization_method="known".'
        )
    if nobs and np.ptp(y) == 0:
        # As in the R package forecast, a constant level that is not
        # estimated: its error variance is zero
        warnings.warn(
            "endog is constant. The selected model is a constant level, which "
            "is not estimated.",
            SpecificationWarning,
            stacklevel=_stacklevel_outside_statsmodels(),
        )
        return _constant_selection(model_class, endog, y, ic, dates=dates, freq=freq)

    if periods is None:
        periods = _index_period(data_model, trigonometric)
    else:
        periods, period_names = _check_select_periods(
            periods, period_names, nobs, trigonometric
        )
    max_k = _largest_harmonics(periods, max_harmonics, trigonometric)

    # The model checks the periods and their names
    seasonal = {}
    if trigonometric and periods is not None:
        seasonal["harmonics"] = [1] * len(max_k)
    base = model_class(
        endog,
        periods=periods,
        **seasonal,
        period_names=period_names,
        dates=dates,
        freq=freq,
    )
    candidates = []

    def build(initialization_method, *, seasonal, **spec):
        if seasonal:
            spec.update(periods=periods, period_names=period_names)
        return model_class(
            endog,
            initialization_method=initialization_method,
            dates=dates,
            freq=freq,
            **spec,
        )

    def fit(start_params=None, **spec):
        mod = build(screen_initialization, **spec)
        # The estimated parameters must be fewer than the observations
        if _n_estimated(mod) >= nobs:
            return None, np.inf
        # The parameters of a model with fewer harmonics are not always
        # admissible with more
        if start_params is not None and not np.isfinite(mod.loglike(start_params)):
            start_params = None
        with warnings.catch_warnings():
            # The warning of fit for estimates on the limit of the admissible
            # parameters is only for the selected model
            warnings.simplefilter("ignore", EstimationWarning)
            res = mod.fit(start_params=start_params, **screen_kwargs)
        value = getattr(res, ic)
        harmonics = None
        if trigonometric and mod.seasonal:
            harmonics = tuple(int(k) for k in mod.harmonics)
        candidates.append(
            {
                "seasonal": mod.seasonal,
                "box_cox": mod.box_cox,
                "trend": mod.trend,
                "damped_trend": mod.damped_trend,
                "harmonics": harmonics,
                "order": mod.order,
                ic: value,
            }
        )
        return res, value

    def search_form(spec):
        # The best model of a form (seasonal, box_cox, trend, damped_trend), choosing
        # the harmonics of each period, and the rows of its candidates
        first = len(candidates)
        if not trigonometric or not spec["seasonal"]:
            res, value = fit(**spec)
        else:
            harmonics = [1] * len(max_k)
            res, value = fit(harmonics=harmonics, **spec)
            for i in range(len(max_k) if res is not None else 0):
                harmonics, res, value = _search_harmonics(
                    fit, spec, i, max_k[i], harmonics, res, value
                )
        return res, value, candidates[first:]

    forms = _candidate_forms(
        periods is not None,
        box_cox if box_cox is not None or np.all(base.endog > 0) else False,
        trend,
        damped_trend,
    )
    if n_jobs == 1:
        searched = [search_form(form) for form in forms]
    else:
        # The forms are independent, as with use.parallel in R
        parallel, func, _ = parallel_func(search_form, n_jobs, verbose=0)
        searched = parallel(func(form) for form in forms)
    candidates[:] = [row for *_, rows in searched for row in rows]
    best, best_value = min(
        ((res, value) for res, value, _ in searched), key=lambda pair: pair[1]
    )
    if best is None:
        raise ValueError(
            f"endog has too few observations, {nobs}, for the candidate models."
        )

    if arma_errors:
        order, arma_params = _residual_arma(best, max_order, ic)
        if order != (0, 0):
            spec = {**_selected_spec(best.model), "order": order}
            start_params = _arma_start_params(
                build(screen_initialization, **spec), best.params, arma_params
            )
            res, value = fit(start_params=start_params, **spec)
            best, best_value = min(
                (best, best_value), (res, value), key=lambda pair: pair[1]
            )

    if refit:
        final = build(initialization_method, **_selected_spec(best.model))
        best = final.fit(start_params=best.params, **fit_kwargs)
    else:
        best.model._warn_on_limit(np.asarray(best.params))

    candidates = pd.DataFrame(candidates)
    return _selection_results(best, candidates, ic)
