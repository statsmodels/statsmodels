from __future__ import annotations

from statsmodels.compat.pandas import call_cached_func

from collections.abc import Iterable, Sequence
import datetime as dt
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, Literal, NamedTuple, cast
import warnings

import numpy as np
import pandas as pd
from scipy.stats import gaussian_kde, norm

from statsmodels._deprecated_names import deprecated_getattr
import statsmodels.base.wrapper as wrap
from statsmodels.iolib.summary import Summary
from statsmodels.regression.linear_model import OLS
from statsmodels.tools import eval_measures
from statsmodels.tools._decorators import cache_readonly, cache_writable
from statsmodels.tools._validation import (
    PandasWrapper,
    array_like,
    bool_like,
    int_like,
    is_bool_like,
    is_int_like,
    match_by_labels,
    string_like,
)
from statsmodels.tools._validation.validation import _check_complex, _to_float
from statsmodels.tools.docstring import Docstring, remove_parameters
from statsmodels.tools.docstring_helpers import Appender, Substitution
from statsmodels.tools.sm_exceptions import (
    EstimationWarning,
    SpecificationWarning,
    _stacklevel_outside_statsmodels,
)
from statsmodels.tsa.arima_process import arma2ma
from statsmodels.tsa.base import tsa_model
from statsmodels.tsa.base.prediction import PredictionResults
from statsmodels.tsa.deterministic import (
    DeterministicProcess,
    DeterministicTerm,
    Seasonality,
    TimeTrend,
)
from statsmodels.tsa.tsatools import freq_to_period, lagmat

if TYPE_CHECKING:
    from statsmodels.tools.typing import (
        ArrayLike,
        ArrayLike1D,
        ArrayLike2D,
        Float64Array,
        NDArray,
    )


__all__ = ["AR", "AutoReg", "InformationCriteria"]


class InformationCriteria(NamedTuple):
    """
    Result of order-selection information-criteria computations, shared
    between :func:`ar_select_order` and
    :func:`~statsmodels.tsa.ardl.model.ardl_select_order`.

    Parameters
    ----------
    aic : float
        The Akaike information criterion for the candidate model order.
    bic : float
        The Bayesian (Schwarz) information criterion for the candidate
        model order.
    hqic : float
        The Hannan-Quinn information criterion for the candidate model
        order.
    """

    aic: float
    bic: float
    hqic: float


REPEATED_FIT_ERROR = """
Model has been fit using maxlag={0}, method={1}, ic={2}, trend={3}. These
cannot be changed in subsequent calls to `fit`. Instead, use a new instance of
AR.
"""


def sumofsq(x: np.ndarray, axis: int = 0) -> float | np.ndarray:
    """
    Helper function to calculate sum of squares along first axis

    Notes
    -----
    .. versionchanged:: 0.16.0

       Integer and boolean `x` are converted to double. The squares of small integer
       data, such as int8, overflowed.

       Complex ``x`` with a nonzero imaginary part is deprecated and gives a
       ``FutureWarning``. It will raise a ``TypeError`` after statsmodels 0.18 is
       released.
    """
    x = _check_complex(x, "x")
    x = _to_float(np.asarray(x) if isinstance(x, (list, tuple)) else x)
    return np.sum(x**2, axis=axis)


def _get_period(data: pd.DatetimeIndex | pd.PeriodIndex, index_freq) -> int:
    """Shared helper to get period from frequency or raise"""
    if data.freq:
        return freq_to_period(index_freq)
    raise ValueError(
        "freq cannot be inferred from endog and model includes seasonal "
        "terms.  The number of periods must be explicitly set when the "
        "endog's index does not contain a frequency."
    )


class AutoReg(tsa_model.TimeSeriesModel):
    """
    Autoregressive AR-X(p) model

    Estimate an AR-X model using Conditional Maximum Likelihood (OLS).

    Parameters
    ----------
    endog : array_like
        A 1-d endogenous response variable. The dependent variable.
    lags : int, sequence of int, or None
        The number of lags to include in the model if an integer or the
        list of lag indices to include.  For example, [1, 4] will only
        include lags 1 and 4 while lags=4 will include lags 1, 2, 3, and 4.
        None excludes all AR lags, and behaves identically to 0.

        .. versionchanged:: 0.16.0

           A 0-d array that holds an integer is a number of lags, as an int
           is. It raised a TypeError.
    trend : {'n', 'c', 't', 'ct', 'ctt'}, optional
        The trend to include in the model:

        * 'n' - No trend.
        * 'c' - Constant only.
        * 't' - Time trend only.
        * 'ct' - Constant and linear time trend.
        * 'ctt' - Constant and linear and quadratic time trends.

    seasonal : bool, optional
        Flag indicating whether to include seasonal dummies in the model. If
        seasonal is True and trend includes 'c', then the first period
        is excluded from the seasonal terms.
    exog : array_like, optional
        Exogenous variables to include in the model. Must have the same number
        of observations as endog and should be aligned so that endog[i] is
        regressed on exog[i].
    hold_back : int, optional
        Initial observations to exclude from the estimation sample.  If None,
        then hold_back is equal to the maximum lag in the model.  Set to a
        non-zero value to produce comparable models with different lag
        length.  For example, to compare the fit of a model with lags=3 and
        lags=1, set hold_back=3 which ensures that both models are estimated
        using observations 3,...,nobs. hold_back must be >= the maximum lag in
        the model.
    period : int, optional
        The period of the data. Only used if seasonal is True. This parameter
        can be omitted if using a pandas object for endog that contains a
        recognized frequency.
    missing : str, optional
        Available options are 'none', 'drop', and 'raise'. If 'none', no nan
        checking is done. If 'drop', any observations with nans are dropped.
        If 'raise', an error is raised. Default is 'none'.
    deterministic : DeterministicProcess, optional
        A deterministic process.  If provided, trend and seasonal are ignored.
        A warning is raised if trend is not "n" or seasonal is not False.

    See Also
    --------
    statsmodels.tsa.statespace.sarimax.SARIMAX
        Estimation of SARIMAX models using exact likelihood and the
        Kalman Filter.

    Notes
    -----
    See the notebook `Autoregressions
    <../examples/notebooks/generated/autoregressions.html>`__ for an overview.

    Examples
    --------
    >>> import statsmodels.api as sm
    >>> from statsmodels.tsa.ar_model import AutoReg
    >>> data = sm.datasets.sunspots.load_pandas().data['SUNACTIVITY']
    >>> out = 'AIC: {0:0.3f}, HQIC: {1:0.3f}, BIC: {2:0.3f}'

    Start by fitting an unrestricted Seasonal AR model

    >>> res = AutoReg(data, lags = [1, 11, 12]).fit()
    >>> print(out.format(res.aic, res.hqic, res.bic))
    AIC: 2608.546, HQIC: 2615.940, BIC: 2627.015

    An alternative used seasonal dummies

    >>> res = AutoReg(data, lags=1, seasonal=True, period=11).fit()
    >>> print(out.format(res.aic, res.hqic, res.bic))
    AIC: 2727.393, HQIC: 2746.782, BIC: 2775.885

    Finally, both the seasonal AR structure and dummies can be included

    >>> res = AutoReg(data, lags=[1, 11, 12], seasonal=True, period=11).fit()
    >>> print(out.format(res.aic, res.hqic, res.bic))
    AIC: 2590.408, HQIC: 2612.589, BIC: 2645.814
    """

    _y: Float64Array

    def __init__(
        self,
        endog: ArrayLike1D,
        lags: int | Sequence[int] | None,
        trend: Literal["n", "c", "t", "ct", "ctt"] = "c",
        seasonal: bool = False,
        exog: ArrayLike2D | None = None,
        hold_back: int | None = None,
        period: int | None = None,
        missing: str = "none",
        *,
        deterministic: DeterministicProcess | None = None,
    ):
        super().__init__(endog, exog, None, None, missing=missing)
        self._trend = cast(
            "Literal['n', 'c', 't', 'ct', 'ctt']",
            string_like(
                trend, "trend", options=("n", "c", "t", "ct", "ctt"), optional=False
            ),
        )
        self._seasonal = bool_like(seasonal, "seasonal")
        self._period = int_like(period, "period", optional=True)
        if self._period is None and self._seasonal:
            self._period = _get_period(self.data, self._index_freq)
        terms: list[DeterministicTerm] = [TimeTrend.from_string(self._trend)]
        if seasonal:
            assert isinstance(self._period, int)
            terms.append(Seasonality(self._period))
        if hasattr(self.data.orig_endog, "index"):
            index = self.data.orig_endog.index
        else:
            index = np.arange(self.data.endog.shape[0])
        self._user_deterministic = False
        if deterministic is not None:
            if not isinstance(deterministic, DeterministicProcess):
                raise TypeError("deterministic must be a DeterministicProcess")
            self._deterministics = deterministic
            self._user_deterministic = True
        else:
            self._deterministics = DeterministicProcess(index, additional_terms=terms)
        self._exog_names: list[str] = []
        self._k_ar = 0
        if deterministic is not None and (self._trend != "n" or self._seasonal):
            warnings.warn(
                'When using deterministic, trend must be "n" and '
                "seasonal must be False.",
                SpecificationWarning,
                stacklevel=_stacklevel_outside_statsmodels(),
            )
        self._lags, self._hold_back = self._check_lags(
            lags,
            int_like(
                hold_back, "hold_back", optional=True, bool_deprecated="numpy"
            ),
        )
        self._setup_regressors()
        self.nobs = self._y.shape[0]
        self.data.xnames = self.exog_names

    @property
    def ar_lags(self) -> list[int] | None:
        """The autoregressive lags included in the model"""
        lags = list(self._lags)
        return lags or None

    @property
    def hold_back(self) -> int | None:
        """The number of initial obs. excluded from the estimation sample"""
        return self._hold_back

    @property
    def trend(self) -> Literal["n", "c", "ct", "ctt"]:
        """The trend used in the model"""
        return self._trend

    @property
    def seasonal(self) -> bool:
        """Flag indicating that the model contains a seasonal component"""
        return self._seasonal

    @property
    def deterministic(self) -> DeterministicProcess | None:
        """The deterministic used to construct the model"""
        return self._deterministics if self._user_deterministic else None

    @property
    def period(self) -> int | None:
        """The period of the seasonal component"""
        return self._period

    @property
    def df_model(self) -> int:
        """The model degrees of freedom"""
        return self._x.shape[1]

    @property
    def exog_names(self) -> list[str] | None:
        """Names of exogenous variables included in model"""
        return self._exog_names

    def initialize(self) -> None:
        """Initialize the model (no-op)"""

    def _check_lags(
        self, lags: int | Sequence[int] | None, hold_back: int | None
    ) -> tuple[list[int], int]:
        if lags is None:
            _lags: list[int] = []
            self._maxlag = 0
        # A 0-d array is iterable, but holds a single number of lags
        elif isinstance(lags, Iterable) and getattr(lags, "ndim", 1) > 0:
            _lags = []
            for lag in lags:
                val = int_like(lag, "lags", bool_deprecated="numpy")
                assert isinstance(val, int)
                _lags.append(val)
            _lags_arr: NDArray = np.array(sorted(_lags))
            if (
                np.any(_lags_arr < 1)
                or np.unique(_lags_arr).shape[0] != _lags_arr.shape[0]
            ):
                raise ValueError("All values in lags must be positive and distinct.")
            self._maxlag = np.max(_lags_arr)
            _lags = [int(v) for v in _lags_arr]
        else:
            val = int_like(lags, "lags", bool_deprecated="numpy")
            assert isinstance(val, int)
            self._maxlag = val
            if self._maxlag < 0:
                raise ValueError("lags must be a non-negative scalar.")
            _lags_arr = np.arange(1, self._maxlag + 1)
            _lags = [int(v) for v in _lags_arr]

        if hold_back is None:
            hold_back = self._maxlag
        if hold_back < self._maxlag:
            raise ValueError(
                "hold_back must be >= lags if lags is an int or "
                "max(lags) if lags is array_like."
            )
        return _lags, int(hold_back)

    def _set_k_constant(self) -> None:
        """Set k_constant using the trend and the regressors in _x"""
        if "c" in self._trend:
            self.k_constant = 1
        elif self._x.shape[1]:
            aug_x = np.hstack((self._x, np.ones((self._x.shape[0], 1))))
            rank = np.linalg.matrix_rank(aug_x)
            self.k_constant = int(rank == self._x.shape[1])
        else:
            self.k_constant = 0

    def _setup_regressors(self) -> None:
        maxlag = self._maxlag
        hold_back = self._hold_back
        exog_names = []
        endog_names = self.endog_names
        _lagmat_result = lagmat(self.endog, maxlag, original="sep")
        x, y = _lagmat_result.lags, _lagmat_result.leads
        exog_names.extend([endog_names + f".L{lag}" for lag in self._lags])
        if len(self._lags) < maxlag:
            x = x[:, np.asarray(self._lags) - 1]
        self._k_ar = x.shape[1]
        deterministic = self._deterministics.in_sample()
        if deterministic.shape[1]:
            x = np.c_[deterministic.to_numpy(), x]
            deterministic_names = list(deterministic.columns)
            exog_names = deterministic_names + exog_names
        if self.exog is not None:
            x = np.c_[x, self.exog]
            exog_names.extend(self.data.param_names)
        y = y[hold_back:]
        x = x[hold_back:]
        if y.shape[0] < x.shape[1]:
            reg = x.shape[1]
            period = self._period
            trend = 0 if self._trend == "n" else len(self._trend)
            if self._seasonal:
                assert isinstance(period, int)
                seas = period - int("c" in self._trend)
            else:
                seas = 0
            lags = len(self._lags)
            nobs = y.shape[0]
            raise ValueError(
                "The model specification cannot be estimated. "
                f"The model contains {reg} regressors ({trend} trend, "
                f"{seas} seasonal, {lags} lags) but after adjustment "
                "for hold_back and creation of the lags, there "
                f"are only {nobs} data points available to estimate "
                "parameters."
            )
        self._y, self._x = y, x
        self._set_k_constant()

        self._exog_names = exog_names

    def fit(
        self,
        cov_type: str = "nonrobust",
        cov_kwds: dict[str, Any] | None = None,
        use_t: bool = False,
    ) -> AutoRegResultsWrapper:
        """
        Estimate the model parameters

        Parameters
        ----------
        cov_type : str, optional
            The covariance estimator to use. The most common choices are listed
            below.  Supports all covariance estimators that are available
            in ``OLS.fit``.

            * 'nonrobust' - The class OLS covariance estimator that assumes
              homoskedasticity.
            * 'HC0', 'HC1', 'HC2', 'HC3' - Variants of White's
              (or Eiker-Huber-White) covariance estimator. `HC0` is the
              standard implementation.  The other make corrections to improve
              the finite sample performance of the heteroskedasticity robust
              covariance estimator.
            * 'HAC' - Heteroskedasticity-autocorrelation robust covariance
              estimation. Supports cov_kwds.

              - `maxlags` integer (required) : number of lags to use.
              - `kernel` callable or str (optional) :
                  Available kernels are 'bartlett' (default), 'uniform',
                  and 'quadratic_spectral'.
              - `use_correction` bool (optional) : If true, use small sample
                  correction.
        cov_kwds : dict, optional
            A dictionary of keyword arguments to pass to the covariance
            estimator. `nonrobust` and `HC#` do not support cov_kwds.
        use_t : bool, optional
            A flag indicating that inference should use the Student's t
            distribution that accounts for model degree of freedom.  If False,
            uses the normal distribution. If None, defers the choice to
            the cov_type. It also removes degree of freedom corrections from
            the covariance estimator when cov_type is 'nonrobust'.

        Returns
        -------
        AutoRegResults
            Estimation results.

        See Also
        --------
        statsmodels.regression.linear_model.OLS
            Ordinary Least Squares estimation.
        statsmodels.regression.linear_model.RegressionResults
            See ``get_robustcov_results`` for a detailed list of available
            covariance estimators and options.

        Notes
        -----
        Use ``OLS`` to estimate model parameters and to estimate parameter
        covariance.
        """
        # Special case parameterless model
        if self._x.shape[1] == 0:
            return AutoRegResultsWrapper(
                AutoRegResults(self, np.empty(0), np.empty((0, 0)))
            )

        ols_mod = OLS(self._y, self._x)
        ols_res = ols_mod.fit(cov_type=cov_type, cov_kwds=cov_kwds, use_t=use_t)
        cov_params = ols_res.cov_params()
        use_t = ols_res.use_t
        if cov_type == "nonrobust" and not use_t:
            nobs = self._y.shape[0]
            k = self._x.shape[1]
            if (nobs - k) > 0:
                scale = nobs / (nobs - k)
                cov_params /= scale
            else:
                warnings.warn(
                    f"The adjusted number of observations (nobs - k) is "
                    f"{nobs - k}, which is non-positive, where k is the "
                    f"number of parameters in the model. Covariance matrix "
                    f"has not been adjusted for the sample size.",
                    EstimationWarning,
                    stacklevel=_stacklevel_outside_statsmodels(),
                )
        res = AutoRegResults(
            self,
            ols_res.params,
            cov_params,
            ols_res.normalized_cov_params,
            use_t=use_t,
        )

        return AutoRegResultsWrapper(res)

    def _resid(self, params: ArrayLike) -> np.ndarray:
        params = array_like(params, "params", ndim=2)
        return self._y.squeeze() - (self._x @ params).squeeze()

    def loglike(self, params: ArrayLike) -> float:
        """
        Log-likelihood of model

        Parameters
        ----------
        params : array_like
            The model parameters used to compute the log-likelihood.

        Returns
        -------
        float
            The log-likelihood value.
        """
        nobs = self.nobs
        resid = self._resid(params)
        ssr = resid @ resid
        llf = -(nobs / 2) * (np.log(2 * np.pi) + np.log(ssr / nobs) + 1)
        return llf

    def score(self, params: ArrayLike) -> np.ndarray:
        """
        Score vector of model

        The gradient of logL with respect to each parameter.

        Parameters
        ----------
        params : array_like
            The parameters to use when evaluating the score.

        Returns
        -------
        ndarray
            The score vector evaluated at the parameters.

        Notes
        -----
        This is the gradient of ``loglike``, where the variance of the errors is
        concentrated out, ``x.T @ resid / sigma2`` with
        ``sigma2 = resid @ resid / nobs``.

        .. versionchanged:: 0.16.0

           The score is divided by ``sigma2``. It was ``sigma2`` times too large.
        """
        resid = self._resid(params)
        sigma2 = resid @ resid / self.nobs
        return self._x.T @ resid / sigma2

    def information(self, params: ArrayLike) -> np.ndarray:
        """
        Fisher information matrix of model

        Returns -1 * Hessian of the log-likelihood evaluated at params.

        Parameters
        ----------
        params : array_like
            The model parameters.

        Returns
        -------
        ndarray
            The information matrix.
        """
        resid = self._resid(params)
        sigma2 = resid @ resid / self.nobs
        return (self._x.T @ self._x) * (1 / sigma2)

    def hessian(self, params: ArrayLike) -> np.ndarray:
        """
        The Hessian matrix of the model

        Parameters
        ----------
        params : array_like
            The parameters to use when evaluating the Hessian.

        Returns
        -------
        ndarray
            The hessian evaluated at the parameters.
        """
        return -self.information(params)

    def _setup_oos_forecast(
        self, add_forecasts: int, exog_oos: ArrayLike2D
    ) -> np.ndarray:
        x = np.zeros((add_forecasts, self._x.shape[1]))
        oos_exog = self._deterministics.out_of_sample(steps=add_forecasts)
        n_deterministic = oos_exog.shape[1]
        x[:, :n_deterministic] = oos_exog.to_numpy()
        # skip the AR columns
        loc = n_deterministic + len(self._lags)
        if self.exog is not None:
            exog_oos_a = np.asarray(exog_oos)
            x[:, loc:] = exog_oos_a[:add_forecasts]
        return x

    def _wrap_prediction(
        self, prediction: np.ndarray, start: int, end: int, pad: int
    ) -> pd.Series:
        prediction = np.hstack([np.full(pad, np.nan), prediction])
        n_values = end - start + pad
        if not isinstance(self.data.orig_endog, (pd.Series, pd.DataFrame)):
            return prediction[-n_values:]
        index = self._index
        if end > self.endog.shape[0]:
            freq = getattr(index, "freq", None)
            if freq:
                if isinstance(index, pd.PeriodIndex):
                    index = pd.period_range(index[0], freq=freq, periods=end)
                else:
                    index = pd.date_range(index[0], freq=freq, periods=end)
            elif isinstance(index, pd.RangeIndex):
                # Extend with the start and the step of the index
                stop = index.start + end * index.step
                index = pd.RangeIndex(index.start, stop, index.step)
            else:
                index = pd.RangeIndex(end)
        index = index[start - pad : end]
        prediction = prediction[-n_values:]
        return pd.Series(prediction, index=index)

    def _dynamic_predict(
        self,
        params: ArrayLike,
        start: int,
        end: int,
        dynamic: int,
        num_oos: int,
        exog: Float64Array | None,
        exog_oos: Float64Array | None,
    ) -> pd.Series:
        """
        Dynamic in- and out-of-sample prediction path

        Parameters
        ----------
        params : ndarray
            The model parameters.
        start : int
            Index of first observation.
        end : int
            Index of last in-sample observation.
        dynamic : int
            Offset relative to start at which to begin dynamic prediction.
        num_oos : int
            Number of out-of-sample observations to forecast.
        exog : array_like or None
            Array containing replacement exog values.
        exog_oos : array_like or None
            Array containing out-of-sample exog values.

        Returns
        -------
        ndarray or Series
            The predicted values.
        """
        reg = []
        hold_back = self._hold_back
        requested_start = start
        # Forecasts for the observations between the end of the sample and
        # start are needed by the lags, so the recursion begins no later than
        # the first out-of-sample observation
        start = min(start, self.endog.shape[0])
        dynamic += requested_start - start
        adj = 0
        if start < hold_back:
            # Adjust start and dynamic
            adj = hold_back - start
        start += adj
        # New offset shifts, but must remain non-negative
        dynamic = max(dynamic - adj, 0)
        # Out-of-sample observations have no true values to use before dynamic
        dynamic = min(dynamic, max(end + 1 - start, 0))

        # _x is missing hold_back observations, which is why
        # it is shifted by this amount. start <= nobs + hold_back, so the
        # slice is empty when the prediction starts out of sample.
        is_loc = slice(start - hold_back, end + 1 - hold_back)
        x = self._x[is_loc]
        if exog is not None:
            x = x.copy()
            # Replace final columns
            x[:, -exog.shape[1] :] = exog[start : end + 1]
        reg.append(x)
        if num_oos > 0:
            reg.append(self._setup_oos_forecast(num_oos, exog_oos))
        _reg = np.vstack(reg)
        det_col_idx = self._x.shape[1] - len(self._lags)
        det_col_idx -= 0 if self.exog is None else self.exog.shape[1]
        # Simple 1-step static forecasts for dynamic observations
        forecasts = np.empty(_reg.shape[0])
        forecasts[:dynamic] = _reg[:dynamic] @ params
        for h in range(dynamic, _reg.shape[0]):
            # Fill in regressor matrix
            for j, lag in enumerate(self._lags):
                fcast_loc = h - lag
                if fcast_loc >= dynamic:
                    val = forecasts[fcast_loc]
                else:
                    # If before the start of the forecasts, use actual values
                    val = self.endog[fcast_loc + start]
                _reg[h, det_col_idx + j] = val
            forecasts[h] = np.squeeze(_reg[h : h + 1] @ params)
        return self._wrap_prediction(
            forecasts, requested_start + adj, end + 1 + num_oos, adj
        )

    def _static_oos_predict(
        self, params: ArrayLike, num_oos: int, exog_oos: ArrayLike2D
    ) -> np.ndarray:
        new_x = self._setup_oos_forecast(num_oos, exog_oos)
        if self._maxlag == 0:
            return new_x @ params
        forecasts = np.empty(num_oos)
        nexog = 0 if self.exog is None else self.exog.shape[1]
        ar_offset = self._x.shape[1] - nexog - len(self._lags)
        for i in range(num_oos):
            for j, lag in enumerate(self._lags):
                loc = i - lag
                val = self._y[loc] if loc < 0 else forecasts[loc]
                new_x[i, ar_offset + j] = np.squeeze(val)
            forecasts[i] = np.squeeze(new_x[i : i + 1] @ params)
        return forecasts

    def _static_predict(
        self,
        params: Float64Array,
        start: int,
        end: int,
        num_oos: int,
        exog: Float64Array | None,
        exog_oos: Float64Array | None,
    ) -> pd.Series:
        """
        Path for static predictions

        Parameters
        ----------
        params : ndarray
            The model parameters
        start : int
            Index of first observation
        end : int
            Index of last in-sample observation. Inclusive, so start:end+1
            in slice notation.
        num_oos : int
            Number of out-of-sample observations, so that the returned size is
            num_oos + (end - start + 1).
        exog : array_like or None
            Array containing replacement exog values
        exog_oos : array_like or None
            Containing forecast exog values

        Returns
        -------
        ndarray or Series
            The predicted values.
        """
        hold_back = self._hold_back
        nobs = self.endog.shape[0]

        x = np.empty((0, self._x.shape[1]))

        # Adjust start to reflect observations lost
        adj = max(0, hold_back - start)
        start += adj
        if start <= nobs:
            # Use existing regressors
            is_loc = slice(start - hold_back, end + 1 - hold_back)
            x = self._x[is_loc]
            if exog is not None:
                exog_a = np.asarray(exog)
                x = x.copy()
                # Replace final columns
                x[:, -exog_a.shape[1] :] = exog_a[start : end + 1]
        in_sample = x @ params
        if num_oos == 0:  # No out of sample
            return self._wrap_prediction(in_sample, start, end + 1, adj)

        out_of_sample = self._static_oos_predict(params, num_oos, exog_oos)
        prediction = np.hstack((in_sample, out_of_sample))
        return self._wrap_prediction(prediction, start, end + 1 + num_oos, adj)

    def _prepare_prediction(
        self,
        params: ArrayLike,
        exog: ArrayLike2D,
        exog_oos: ArrayLike2D,
        start: int | str | dt.datetime | pd.Timestamp | None,
        end: int | str | dt.datetime | pd.Timestamp | None,
    ) -> tuple[
        np.ndarray,
        np.ndarray | pd.DataFrame | None,
        np.ndarray | pd.DataFrame | None,
        int,
        int,
        int,
    ]:
        params = array_like(params, "params")
        assert isinstance(params, np.ndarray)
        if isinstance(exog, pd.DataFrame):
            _exog = _to_float(exog)
        else:
            _exog = array_like(exog, "exog", ndim=2, optional=True)
        _exog_oos = self._oos_array(exog_oos)
        start = 0 if start is None else start
        end = self.endog.shape[0] - 1 if end is None else end
        start, end, num_oos, _ = self._get_prediction_index(start, end)
        return params, _exog, _exog_oos, start, end, num_oos

    @staticmethod
    def _oos_array(exog_oos):
        if isinstance(exog_oos, pd.DataFrame):
            return _to_float(exog_oos)
        return array_like(exog_oos, "exog_oos", ndim=2, optional=True)

    def _match_exog_oos(self, exog_oos, converted, num_oos, k_exog=None):
        """
        Match the labels of exog_oos, as passed, to the forecasts

        Called once the checks of exog_oos have passed. Returns `converted`,
        exog_oos as the checks left it, or exog_oos converted again after
        its rows (and columns, if `k_exog` is given) were reordered.
        """
        if num_oos == 0 or not isinstance(exog_oos, (pd.Series, pd.DataFrame)):
            return converted
        # The rows of exog_oos are the periods after the sample
        matched = self._match_new_exog(exog_oos, len(exog_oos), "exog_oos", k_exog)
        if matched is exog_oos:
            return converted
        return self._oos_array(matched)

    def _match_exog_columns(self, exog):
        """
        Match the columns of a replacement or new exog to the exog names
        """
        orig = self.data.orig_exog
        if (
            isinstance(exog, pd.DataFrame)
            and isinstance(orig, pd.DataFrame)
            and exog.shape[1] == orig.shape[1]
        ):
            exog = match_by_labels(
                exog,
                names=["exog"],
                reference=orig.columns,
                reference_name="the exog names of the model",
                axis=1,
                stacklevel=None,
            ).arrays[0]
        return exog

    def _parse_dynamic(self, dynamic, start):
        if isinstance(dynamic, (str, bytes, pd.Timestamp, dt.datetime, pd.Period)):
            dynamic_loc, _, _ = self._get_index_loc(dynamic)
            # A key that covers several dates, e.g. "2001-04" for daily data,
            # gives a slice; dynamic prediction begins at its first date
            if isinstance(dynamic_loc, slice):
                dynamic_loc = dynamic_loc.start
            # Adjust since relative to start
            dynamic_loc -= start
        elif dynamic is True:
            # if True, all forecasts are dynamic
            dynamic_loc = 0
        else:
            dynamic_loc = int(dynamic)
        # At this point dynamic is an offset relative to start
        # and it must be non-negative
        if dynamic_loc < 0:
            raise ValueError(
                "Dynamic prediction cannot begin prior to the "
                "first observation in the sample."
            )
        return dynamic_loc

    def predict(
        self,
        params: ArrayLike,
        start: int | str | dt.datetime | pd.Timestamp | None = None,
        end: int | str | dt.datetime | pd.Timestamp | None = None,
        dynamic: bool | int = False,
        exog: ArrayLike2D | None = None,
        exog_oos: ArrayLike2D | None = None,
    ) -> pd.Series:
        """
        In-sample prediction and out-of-sample forecasting

        Parameters
        ----------
        params : array_like
            The fitted model parameters.
        start : int, str, or datetime, optional
            Zero-indexed observation number at which to start forecasting,
            i.e., the first forecast is start. Can also be a date string to
            parse or a datetime type. Default is the zeroth observation.
            If `start` is after the first out-of-sample observation, the
            forecasts in between are computed, since the later forecasts
            depend on them, but they are not returned.
        end : int, str, or datetime, optional
            Zero-indexed observation number at which to end forecasting, i.e.,
            the last forecast is end. Can also be a date string to
            parse or a datetime type. However, if the dates index does not
            have a fixed frequency, end must be an integer index if you
            want out-of-sample prediction. Default is the last observation in
            the sample. Unlike standard python slices, end is inclusive so
            that all the predictions [start, start+1, ..., end-1, end] are
            returned.

            .. versionchanged:: 0.16.0

               With a RangeIndex that does not start at 0 or has a step
               other than 1, the default is the last observation. It was
               the last label of the index used as a location.
               Out-of-sample predictions extend the RangeIndex with its
               start and step. They were labelled as if it started at 0
               with a step of 1.
        dynamic : bool, int, str, datetime, or Timestamp, optional
            Integer offset relative to `start` at which to begin dynamic
            prediction. Prior to this observation, true endogenous values
            will be used for prediction; starting with this observation and
            continuing through the end of prediction, forecasted endogenous
            values will be used instead. Datetime-like objects are not
            interpreted as offsets. They are instead used to find the index
            location of `dynamic` which is then used to compute the offset.
            Values after the end of the sample are never observed, so an
            offset beyond the end of the sample is the same as an offset at
            the first out-of-sample observation.
        exog : array_like, optional
            A replacement exogenous array.  Must have the same shape as the
            exogenous data array used when the model was created.

            .. deprecated:: 0.16.0

               The columns of a DataFrame are used by position, with a
               ``LabelMatchingWarning`` where matching by label would change
               the predictions. After statsmodels 0.18 is released, they are
               matched to the exog names of the model, as they are now with
               the option ``future.match_labels`` (see
               :ref:`labelled_inputs`).
        exog_oos : array_like, optional
            An array containing out-of-sample values of the exogenous variable.
            Must have the same number of columns as the exog used when the
            model was created, and at least as many rows as the number of
            out-of-sample forecasts.

            .. deprecated:: 0.16.0

               A Series or DataFrame is paired with the periods after the
               sample and with the exog of the model by position, with a
               ``LabelMatchingWarning`` where matching by label would change
               the forecasts. After statsmodels 0.18 is released, its index
               is matched to the index of these periods (if the model has a
               date or range index) and the columns of a DataFrame to the
               exog names of the model, as they are now with the option
               ``future.match_labels`` (see :ref:`labelled_inputs`).

        Returns
        -------
        predictions : ndarray or Series
            Array of out of in-sample predictions and / or out-of-sample
            forecasts.
        """

        exog = self._match_exog_columns(exog)
        exog_oos_in = exog_oos
        params, exog, exog_oos, start, end, num_oos = self._prepare_prediction(
            params, exog, exog_oos, start, end
        )
        if self.exog is None and (exog is not None or exog_oos is not None):
            raise ValueError(
                "exog and exog_oos cannot be used when the model "
                "does not contains exogenous regressors."
            )
        elif self.exog is not None:
            if exog is not None and exog.shape != self.exog.shape:
                msg = (
                    "The shape of exog {0} must match the shape of the "
                    "exog variable used to create the model {1}."
                )
                raise ValueError(msg.format(exog.shape, self.exog.shape))
            if exog_oos is not None and exog_oos.shape[1] != self.exog.shape[1]:
                msg = (
                    "The number of columns in exog_oos ({0}) must match "
                    "the number of columns in the exog variable used to "
                    "create the model ({1})."
                )
                raise ValueError(msg.format(exog_oos.shape[1], self.exog.shape[1]))
            if num_oos > 0 and exog_oos is None:
                raise ValueError(
                    "exog_oos must be provided when producing "
                    "out-of-sample forecasts."
                )
            elif exog_oos is not None and num_oos > exog_oos.shape[0]:
                msg = (
                    "start and end indicate that {0} out-of-sample "
                    "predictions must be computed. exog_oos has {1} rows "
                    "but must have at least {0}."
                )
                raise ValueError(msg.format(num_oos, exog_oos.shape[0]))
            exog_oos = self._match_exog_oos(
                exog_oos_in, exog_oos, num_oos, self.exog.shape[1]
            )

        if is_bool_like(dynamic, strict=True):
            dynamic = bool(dynamic)
        if (isinstance(dynamic, bool) and not dynamic) or self._maxlag == 0:
            # If model has no lags, static and dynamic are identical
            return self._static_predict(params, start, end, num_oos, exog, exog_oos)
        dynamic = self._parse_dynamic(dynamic, start)

        return self._dynamic_predict(
            params, start, end, dynamic, num_oos, exog, exog_oos
        )


class AR:
    """
    The AR class has been removed and replaced with AutoReg

    See Also
    --------
    AutoReg
        The replacement for AR that improved deterministic modeling
    """

    def __init__(self, *args, **kwargs):
        raise NotImplementedError(
            "AR has been removed from statsmodels and replaced with "
            "statsmodels.tsa.ar_model.AutoReg."
        )


class ARResults:
    """
    Removed and replaced by AutoRegResults

    See Also
    --------
    AutoReg
    """

    def __init__(self, *args, **kwargs):
        raise NotImplementedError(
            "AR and ARResults have been removed and replaced by "
            "AutoReg And AutoRegResults."
        )


doc = Docstring(AutoReg.predict.__doc__)
_predict_params = doc.extract_parameters(
    ["start", "end", "dynamic", "exog", "exog_oos"], 8
)


class AutoRegResults(tsa_model.TimeSeriesModelResults):
    """
    Class to hold results from fitting an AutoReg model

    Parameters
    ----------
    model : AutoReg
        Reference to the model that is fit.
    params : ndarray
        The fitted parameters from the AR Model.
    cov_params : ndarray
        The estimated covariance matrix of the model parameters.
    normalized_cov_params : ndarray, optional
        The array inv(dot(x.T,x)) where x contains the regressors in the
        model.
    scale : float, optional
        An estimate of the scale of the model.
    use_t : bool, optional
        Whether use_t was set in fit
    summary_text : str, optional
        Additional text to append to results summary
    """

    _cache: dict[str, Any] = {}  # for scale setter

    def __init__(
        self,
        model,
        params,
        cov_params,
        normalized_cov_params=None,
        scale=1.0,
        use_t=False,
        summary_text="",
    ):
        super().__init__(model, params, normalized_cov_params, scale)
        self._cache = {}
        self._params = params
        self._nobs = model.nobs
        self._n_totobs = model.endog.shape[0]
        self._df_model = model.df_model
        self._ar_lags = model.ar_lags
        self._use_t = use_t
        if self._ar_lags is not None:
            self._max_lag = max(self._ar_lags)
        else:
            self._max_lag = 0
        self._hold_back = self.model.hold_back
        self.cov_params_default = cov_params
        self._summary_text = summary_text

    def initialize(self, model, params, **kwargs):
        """
        Initialize (possibly re-initialize) a Results instance

        Parameters
        ----------
        model : Model
            The model instance.
        params : ndarray
            The model parameters.
        **kwargs
            Any additional keyword arguments required to initialize the model.
        """
        self._params = params
        self.model = model

    @property
    def ar_lags(self):
        """The autoregressive lags included in the model"""
        return self._ar_lags

    @property
    def params(self):
        """The estimated parameters"""
        return self._params

    @property
    def df_model(self):
        """The degrees of freedom consumed by the model"""
        return self._df_model

    @property
    def df_resid(self):
        """The remaining degrees of freedom in the residuals"""
        return self.nobs - self._df_model

    @property
    def nobs(self):
        """The number of observations after adjusting for losses due to lags"""
        return self._nobs

    @cache_writable()
    def sigma2(self):
        return 1.0 / self.nobs * sumofsq(self.resid)

    @cache_writable()  # for compatibility with RegressionResults
    def scale(self):
        return self.sigma2

    @cache_readonly
    def bse(self):  # allow user to specify?
        """
        The standard errors of the estimated parameters

        These are the OLS standard errors of the estimated coefficients,
        computed using the covariance estimator selected in `fit`.
        """
        return np.sqrt(np.diag(self.cov_params()))

    @cache_readonly
    def aic(self):
        r"""
        Akaike Information Criterion

        :math:`-2 llf + 2 (1 + df_{model})`
        """
        # This is based on loglike with dropped constant terms ?
        # Lutkepohl
        # return np.log(self.sigma2) + 1./self.model.nobs * self.k_ar
        # Include constant as estimated free parameter and double the loss
        # Stata defintion
        # nobs = self.nobs
        # return -2 * self.llf/nobs + 2 * (self.k_ar+self.k_trend)/nobs
        return eval_measures.aic(self.llf, self.nobs, self.df_model + 1)

    @cache_readonly
    def hqic(self):
        r"""
        Hannan-Quinn Information Criterion

        :math:`-2 llf + 2 \ln(\ln(nobs)) (1 + df_{model})`
        """
        # Lutkepohl
        # return np.log(self.sigma2)+ 2 * np.log(np.log(nobs))/nobs * self.k_ar
        # R uses all estimated parameters rather than just lags
        # Stata
        # nobs = self.nobs
        # return -2 * self.llf/nobs + 2 * np.log(np.log(nobs))/nobs * \
        #        (self.k_ar + self.k_trend)
        return eval_measures.hqic(self.llf, self.nobs, self.df_model + 1)

    @cache_readonly
    def fpe(self):
        r"""
        Final prediction error using Lütkepohl's definition

        :math:`((nobs+df_{model})/(nobs-df_{model})) \sigma^2`
        """
        nobs = self.nobs
        df_model = self.df_model
        # Lutkepohl
        return self.sigma2 * ((nobs + df_model) / (nobs - df_model))

    @cache_readonly
    def aicc(self):
        r"""
        Akaike Information Criterion with small sample correction

        :math:`-2 llf + 2 (1 + df_{model}) nobs / (nobs - df_{model} - 2)`
        """
        return eval_measures.aicc(self.llf, self.nobs, self.df_model + 1)

    @cache_readonly
    def bic(self):
        r"""
        Bayes Information Criterion

        :math:`-2 llf + \ln(nobs) (1 + df_{model})`
        """
        # Lutkepohl
        # np.log(self.sigma2) + np.log(nobs)/nobs * self.k_ar
        # Include constant as est. free parameter
        # Stata
        # -2 * self.llf/nobs + np.log(nobs)/nobs * (self.k_ar + self.k_trend)
        return eval_measures.bic(self.llf, self.nobs, self.df_model + 1)

    @cache_readonly
    def resid(self):
        """The residuals of the model"""
        endog = self.model.endog.squeeze()
        return endog[self._hold_back :] - self.fittedvalues

    def _lag_repr(self):
        """Returns poly repr of an AR, (1  -phi1 L -phi2 L^2-...)"""
        ar_lags = self._ar_lags if self._ar_lags is not None else []
        k_ar = len(ar_lags)
        ar_params = np.zeros(self._max_lag + 1)
        ar_params[0] = 1
        df_model = self._df_model
        exog = self.model.exog
        k_exog = exog.shape[1] if exog is not None else 0
        params = self._params[df_model - k_ar - k_exog : df_model - k_exog]
        for i, lag in enumerate(ar_lags):
            ar_params[lag] = -params[i]
        return ar_params

    @cache_readonly
    def roots(self):
        """
        The roots of the AR process

        The roots are the solution to
        (1 - arparams[0]*z - arparams[1]*z**2 -...- arparams[p-1]*z**k_ar) = 0.
        Stability requires that the roots in modulus lie outside the unit
        circle.
        """
        # TODO: Specific to AR
        lag_repr = self._lag_repr()
        if lag_repr.shape[0] == 1:
            return np.empty(0)

        return np.roots(lag_repr) ** -1

    @cache_readonly
    def arfreq(self):
        r"""
        Returns the frequency of the AR roots

        This is the solution, x, to z = abs(z)*exp(2j*np.pi*x) where z are the
        roots.
        """
        # TODO: Specific to AR
        z = self.roots
        return np.arctan2(z.imag, z.real) / (2 * np.pi)

    @cache_readonly
    def fittedvalues(self):
        """
        The in-sample predicted values of the fitted AR model

        The `k_ar` initial values are computed via the Kalman Filter if the
        model is fit by `mle`.
        """
        return self.model.predict(self.params)[self._hold_back :]

    @cache_readonly
    def rsquared(self):
        """
        R-squared of the model

        This is defined here as 1 - `ssr`/`centered_tss` if the constant is
        included in the model and 1 - `ssr`/`uncentered_tss` if the constant is
        omitted.
        """
        if self.model.k_constant:
            return 1 - np.divide(self.ssr, self.centered_tss)
        else:
            return 1 - np.divide(self.ssr, self.uncentered_tss)

    @cache_readonly
    def ssr(self):
        """Sum of squared (whitened) residuals"""
        resid = self.resid
        return np.dot(resid, resid)

    @cache_readonly
    def centered_tss(self):
        """The total (weighted) sum of squares centered about the mean"""
        y = np.squeeze(self.model._y)
        centered_y = y - y.mean()
        return float(np.dot(centered_y, centered_y))

    @cache_readonly
    def uncentered_tss(self):
        """
        Uncentered sum of squares

        The sum of the squared values of the (whitened) endogenous response
        variable.
        """
        y = np.squeeze(self.model._y)
        return float(np.dot(y, y))

    @cache_readonly
    def ess(self):
        """
        The explained sum of squares

        If a constant is present, the centered total sum of squares minus the
        sum of squared residuals. If there is no constant, the uncentered total
        sum of squares is used.
        """

        if self.model.k_constant:
            return self.centered_tss - self.ssr
        else:
            return self.uncentered_tss - self.ssr

    def test_serial_correlation(self, lags=None, model_df=None):
        """
        Ljung-Box test for residual serial correlation

        Parameters
        ----------
        lags : int, optional
            The maximum number of lags to use in the test. Jointly tests that
            all autocorrelations up to and including lag j are zero for
            j = 1, 2, ..., lags. If None, uses min(10, nobs // 5).
        model_df : int or {"ar", "regressors"}, optional
            The model degrees of freedom subtracted from the degrees of
            freedom of the test to account for parameter estimation. "ar"
            uses the number of autoregressive lags, the usual correction of
            the Ljung-Box test. "regressors" uses ``df_model``, the number
            of estimated parameters, which includes the deterministic terms
            and any exogenous regressors. If None, uses "regressors" and
            warns that the default will change to "ar" after statsmodels
            0.18 is released.

            .. versionchanged:: 0.16.0

               "ar" and "regressors" are accepted. The default will change
               from "regressors" to "ar"; leaving `model_df` unset issues a
               FutureWarning. Pass "ar" to use the future default now.

        Returns
        -------
        output : DataFrame
            DataFrame containing three columns: the test statistic, the
            p-value of the test, and the degree of freedom used in the test.

            .. versionchanged:: 0.16.0

                The test statistics, p-values and degrees of freedom are
                returned. Since statsmodels 0.14.0 every value was NaN.

        See Also
        --------
        statsmodels.stats.diagnostic.acorr_ljungbox
            Ljung-Box test for serial correlation.

        Notes
        -----
        Null hypothesis is no serial correlation.

        If the test degree-of-freedom is 0 or negative once accounting for
        model_df, then the test statistic's p-value is missing.
        """
        # Deferred to prevent circular import
        from statsmodels.stats.diagnostic import acorr_ljungbox

        lags = int_like(lags, "lags", optional=True)
        if model_df is None:
            warnings.warn(
                'The default model_df will change from "regressors" (df_model, '
                "the number of estimated parameters) to \"ar\" (the number of "
                "autoregressive lags) after statsmodels 0.18 is released. Pass "
                'model_df="ar" to use the future default now, or '
                'model_df="regressors" to keep the current one and silence '
                "this warning.",
                FutureWarning,
                stacklevel=_stacklevel_outside_statsmodels(),
            )
            model_df = "regressors"
        if isinstance(model_df, str):
            model_df = string_like(
                model_df, "model_df", options=("ar", "regressors"), lower=False
            )
            if model_df == "ar":
                model_df = len(self._ar_lags) if self._ar_lags else 0
            else:
                model_df = self.df_model
        model_df = int_like(model_df, "model_df")
        nobs_effective = self.resid.shape[0]
        if lags is None:
            lags = min(nobs_effective // 5, 10)
        test_stats = acorr_ljungbox(
            self.resid,
            lags=lags,
            boxpierce=False,
            model_df=model_df,
        )
        cols = ["Ljung-Box", "LB P-value", "DF"]
        if lags == 1:
            df = max(0, 1 - model_df)
        else:
            df = np.clip(np.arange(1, lags + 1) - model_df, 0, np.inf)
            df = df.astype(int)
        test_stats["df"] = df
        test_stats.columns = cols
        test_stats.index = pd.RangeIndex(1, lags + 1, name="Lag")
        return test_stats

    def test_normality(self):
        """
        Test for normality of standardized residuals

        Returns
        -------
        Series
            Series containing four values, the test statistic and its p-value,
            the skewness and the kurtosis.

        See Also
        --------
        statsmodels.stats.stattools.jarque_bera
            The Jarque-Bera test of normality.

        Notes
        -----
        Null hypothesis is normality.
        """
        # Deferred to prevent circular import
        from statsmodels.stats.stattools import jarque_bera

        index = ["Jarque-Bera", "P-value", "Skewness", "Kurtosis"]
        return pd.Series(jarque_bera(self.resid), index=index)

    def test_heteroskedasticity(self, lags=None):
        """
        ARCH-LM test of residual heteroskedasticity

        Parameters
        ----------
        lags : int, optional
            The maximum number of lags to use in the test. Jointly tests that
            all squared autocorrelations up to and including lag j are zero for
            j = 1, 2, ..., lags. If None, uses lag=12*(nobs/100)^{1/4}.

        Returns
        -------
        Series
            Series containing the test statistic and its p-values.

        See Also
        --------
        statsmodels.stats.diagnostic.het_arch
            ARCH-LM test.
        statsmodels.stats.diagnostic.acorr_lm
            LM test for autocorrelation.
        """
        from statsmodels.stats.diagnostic import het_arch

        lags = int_like(lags, "lags", optional=True, bool_deprecated="numpy")
        nobs_effective = self.resid.shape[0]
        if lags is None:
            lags = min(nobs_effective // 5, 10)
        out = []
        for lag in range(1, lags + 1):
            res = het_arch(self.resid, nlags=lag, result_object=False)
            out.append([res[0], res[1], lag])
        index = pd.RangeIndex(1, lags + 1, name="Lag")
        cols = ["ARCH-LM", "P-value", "DF"]
        return pd.DataFrame(out, columns=cols, index=index)

    def diagnostic_summary(self):
        """
        Returns a summary containing standard model diagnostic tests

        Returns
        -------
        Summary
            A summary instance with panels for serial correlation tests,
            normality tests and heteroskedasticity tests.

            .. versionchanged:: 0.16.0

                The serial correlation panel is shown for the lags with a
                positive test degree of freedom. Since statsmodels 0.14.0 it
                was always missing.

        See Also
        --------
        test_serial_correlation
            Test models residuals for serial correlation.
        test_normality
            Test models residuals for deviations from normality.
        test_heteroskedasticity
            Test models residuals for conditional heteroskedasticity.
        """
        from statsmodels.iolib.table import SimpleTable

        spacer = SimpleTable([""])
        smry = Summary()
        # The current default of test_serial_correlation, without its
        # FutureWarning; use "ar" when that default changes
        sc = self.test_serial_correlation(model_df="regressors")
        sc = sc.loc[sc.DF > 0]
        values = sc.reset_index().values.tolist()
        data_fmts = ("%10d", "%10.3f", "%10.3f", "%10d")
        if sc.shape[0]:
            tab = SimpleTable(
                values,
                headers=["Lag"] + list(sc.columns),
                title="Test of No Serial Correlation",
                header_align="r",
                data_fmts=data_fmts,
            )
            smry.tables.append(tab)
            smry.tables.append(spacer)
        jb = self.test_normality()
        data_fmts = ("%10.3f", "%10.3f", "%10.3f", "%10.3f")
        tab = SimpleTable(
            [jb.values],
            headers=list(jb.index),
            title="Test of Normality",
            header_align="r",
            data_fmts=data_fmts,
        )
        smry.tables.append(tab)
        smry.tables.append(spacer)
        arch_lm = self.test_heteroskedasticity()
        values = [[i + 1] + row for i, row in enumerate(arch_lm.values.tolist())]
        data_fmts = ("%10d", "%10.3f", "%10.3f", "%10d")
        tab = SimpleTable(
            values,
            headers=["Lag"] + list(arch_lm.columns),
            title="Test of Conditional Homoskedasticity",
            header_align="r",
            data_fmts=data_fmts,
        )
        smry.tables.append(tab)
        return smry

    @Appender(remove_parameters(AutoReg.predict.__doc__, "params"))
    def predict(self, start=None, end=None, dynamic=False, exog=None, exog_oos=None):
        return self.model.predict(
            self._params,
            start=start,
            end=end,
            dynamic=dynamic,
            exog=exog,
            exog_oos=exog_oos,
        )

    def get_prediction(
        self, start=None, end=None, dynamic=False, exog=None, exog_oos=None
    ):
        """
        Predictions and prediction intervals

        Parameters
        ----------
        start : int, str, or datetime, optional
            Zero-indexed observation number at which to start forecasting,
            i.e., the first forecast is start. Can also be a date string to
            parse or a datetime type. Default is the zeroth observation.
            If `start` is after the first out-of-sample observation, the
            forecasts in between are computed, since the later forecasts
            depend on them, but they are not returned.
        end : int, str, or datetime, optional
            Zero-indexed observation number at which to end forecasting, i.e.,
            the last forecast is end. Can also be a date string to
            parse or a datetime type. However, if the dates index does not
            have a fixed frequency, end must be an integer index if you
            want out-of-sample prediction. Default is the last observation in
            the sample. Unlike standard python slices, end is inclusive so
            that all the predictions [start, start+1, ..., end-1, end] are
            returned.

            .. versionchanged:: 0.16.0

               With a RangeIndex that does not start at 0 or has a step
               other than 1, the default is the last observation. It was
               the last label of the index used as a location.
        dynamic : bool, int, str, datetime, or Timestamp, optional
            Integer offset relative to `start` at which to begin dynamic
            prediction. Prior to this observation, true endogenous values
            will be used for prediction; starting with this observation and
            continuing through the end of prediction, forecasted endogenous
            values will be used instead. Datetime-like objects are not
            interpreted as offsets. They are instead used to find the index
            location of `dynamic` which is then used to compute the offset.
            Values after the end of the sample are never observed, so an
            offset beyond the end of the sample is the same as an offset at
            the first out-of-sample observation.

            .. versionchanged:: 0.16.0

               Prediction intervals accumulate forecast uncertainty from the
               start of dynamic prediction, including in-sample steps.
        exog : array_like, optional
            A replacement exogenous array.  Must have the same shape as the
            exogenous data array used when the model was created.

            .. deprecated:: 0.16.0

               The columns of a DataFrame are used by position, with a
               ``LabelMatchingWarning`` where matching by label would change
               the predictions. After statsmodels 0.18 is released, they are
               matched to the exog names of the model, as they are now with
               the option ``future.match_labels`` (see
               :ref:`labelled_inputs`).
        exog_oos : array_like, optional
            An array containing out-of-sample values of the exogenous variable.
            Must have the same number of columns as the exog used when the
            model was created, and at least as many rows as the number of
            out-of-sample forecasts.

            .. deprecated:: 0.16.0

               A Series or DataFrame is paired with the periods after the
               sample and with the exog of the model by position, with a
               ``LabelMatchingWarning`` where matching by label would change
               the forecasts. After statsmodels 0.18 is released, its index
               is matched to the index of these periods (if the model has a
               date or range index) and the columns of a DataFrame to the
               exog names of the model, as they are now with the option
               ``future.match_labels`` (see :ref:`labelled_inputs`).

        Returns
        -------
        PredictionResults
            Prediction results with mean and prediction intervals
        """
        mean = self.predict(
            start=start, end=end, dynamic=dynamic, exog=exog, exog_oos=exog_oos
        )
        return self._prediction_results(mean, start, end, dynamic)

    def _prediction_results(self, mean, start, end, dynamic):
        """Compute forecast variances from the first recursively predicted value."""
        start = 0 if start is None else start
        end = self._n_totobs - 1 if end is None else end
        start, end, oos, _ = self.model._get_prediction_index(start, end)
        first_recursive = self._n_totobs
        if is_bool_like(dynamic, strict=True):
            dynamic = bool(dynamic)
        if dynamic is not False and self._max_lag:
            offset = self.model._parse_dynamic(dynamic, start)
            first_recursive = min(first_recursive, max(start + offset, self._hold_back))

        mean_var = np.full_like(mean, self.sigma2)
        steps = end + oos - first_recursive + 1
        if steps > 0:
            ma = arma2ma(self._lag_repr(), np.ones(1), lags=steps)
            variances = self.sigma2 * np.cumsum(ma**2)
            # The requested window can start after the first recursive prediction.
            mean_var[-steps:] = variances[-len(mean_var) :]
        mean_var[np.isnan(mean)] = np.nan
        mean_var = PandasWrapper(mean).wrap(mean_var)
        return PredictionResults(mean, mean_var)

    def forecast(self, steps=1, exog=None):
        """
        Out-of-sample forecasts

        Parameters
        ----------
        steps : int, str, or datetime, optional
            If an integer, the number of steps to forecast from the end of the
            sample. Can also be a date string to parse or a datetime type.
            However, if the dates index does not have a fixed frequency,
            steps must be an integer. The default is 1.

            .. versionchanged:: 0.16.0

               A float with an integral value, such as 3.0, and a 0-d integer
               array are a number of steps, as an int is. Before, they were
               used as the index of the last forecast, which raised or gave
               the wrong number of forecasts. A bool is not a number of
               steps: True was one step.
        exog : array_like, optional
            Exogenous values to use out-of-sample. Must have same number of
            columns as original exog data and at least `steps` rows

            .. deprecated:: 0.16.0

               A Series or DataFrame is paired with the periods after the
               sample and with the exog of the model by position, with a
               ``LabelMatchingWarning`` where matching by label would change
               the forecasts. After statsmodels 0.18 is released, its index
               is matched to the index of these periods (if the model has a
               date or range index) and the columns of a DataFrame to the
               exog names of the model, as they are now with the option
               ``future.match_labels`` (see :ref:`labelled_inputs`).

        Returns
        -------
        ndarray or Series
            Array of out of in-sample predictions and / or out-of-sample
            forecasts.

        See Also
        --------
        AutoRegResults.predict
            In- and out-of-sample predictions
        AutoRegResults.get_prediction
            In- and out-of-sample predictions and confidence intervals
        """
        start = self.model.data.orig_endog.shape[0]
        if is_int_like(steps):
            end = start + int(steps) - 1
        else:
            end = steps
        return self.predict(start=start, end=end, dynamic=False, exog_oos=exog)

    def _plot_predictions(
        self,
        predictions,
        start,
        end,
        alpha,
        in_sample,
        fig,
        figsize,
    ):
        """Shared helper for plotting predictions"""
        from statsmodels.graphics.utils import _import_mpl, create_mpl_fig

        _import_mpl()
        fig = create_mpl_fig(fig, figsize)
        start = 0 if start is None else start
        end = self.model.endog.shape[0] - 1 if end is None else end
        _, _, oos, _ = self.model._get_prediction_index(start, end)

        ax = fig.add_subplot(111)
        mean = predictions.predicted_mean
        if not in_sample and oos:
            if isinstance(mean, pd.Series):
                mean = mean.iloc[-oos:]
        elif not in_sample:
            raise ValueError(
                "in_sample is False but there are no out-of-sample forecasts to plot."
            )
        ax.plot(mean, zorder=2, label="Forecast")

        if oos and alpha is not None:
            ci = np.asarray(predictions.conf_int(alpha))
            lower, upper = ci[-oos:, 0], ci[-oos:, 1]
            label = f"{1 - alpha:.0%} confidence interval"
            x = ax.get_lines()[-1].get_xdata()
            ax.fill_between(
                x[-oos:],
                lower,
                upper,
                color="gray",
                alpha=0.5,
                label=label,
                zorder=1,
            )
        ax.legend(loc="best")

        return fig

    @Substitution(predict_params=_predict_params)
    def plot_predict(
        self,
        start=None,
        end=None,
        dynamic=False,
        exog=None,
        exog_oos=None,
        alpha=0.05,
        in_sample=True,
        fig=None,
        figsize=None,
    ):
        """
        Plot in- and out-of-sample predictions

        Parameters
        ----------\n%(predict_params)s
        alpha : float or None, optional
            The tail probability not covered by the confidence interval. Must
            be in (0, 1). Confidence interval is constructed assuming normally
            distributed shocks. If None, figure will not show the confidence
            interval.
        in_sample : bool, optional
            Flag indicating whether to include the in-sample period in the
            plot.
        fig : Figure, optional
            An existing figure handle. If not provided, a new figure is
            created.
        figsize : tuple of float, optional
            Tuple containing the figure size values.

        Returns
        -------
        Figure
            Figure handle containing the plot.
        """
        predictions = self.get_prediction(
            start=start, end=end, dynamic=dynamic, exog=exog, exog_oos=exog_oos
        )
        return self._plot_predictions(
            predictions, start, end, alpha, in_sample, fig, figsize
        )

    def plot_diagnostics(self, lags=10, fig=None, figsize=None):
        """
        Diagnostic plots for standardized residuals

        Parameters
        ----------
        lags : int, optional
            Number of lags to include in the correlogram. Default is 10.
        fig : Figure, optional
            If given, subplots are created in this figure instead of in a new
            figure. Note that the 2x2 grid will be created in the provided
            figure using `fig.add_subplot()`.
        figsize : tuple, optional
            If a figure is created, this argument allows specifying a size.
            The tuple is (width, height).

        See Also
        --------
        statsmodels.graphics.gofplots.qqplot
        statsmodels.graphics.tsaplots.plot_acf

        Notes
        -----
        Produces a 2x2 plot grid with the following plots (ordered clockwise
        from top left):

        1. Standardized residuals over time
        2. Histogram plus estimated density of standardized residuals, along
           with a Normal(0,1) density plotted for reference.
        3. Normal Q-Q plot, with Normal reference line.
        4. Correlogram
        """
        from statsmodels.graphics.utils import _import_mpl, create_mpl_fig

        _import_mpl()
        fig = create_mpl_fig(fig, figsize)
        # Eliminate residuals associated with burned or diffuse likelihoods
        resid = self.resid

        # Top-left: residuals vs time
        ax = fig.add_subplot(221)
        if hasattr(self.model.data, "dates") and self.data.dates is not None:
            x = self.model.data.dates._mpl_repr()
            x = x[self.model.hold_back :]
        else:
            hold_back = self.model.hold_back
            x = hold_back + np.arange(self.resid.shape[0])
        std_resid = resid / np.sqrt(self.sigma2)
        ax.plot(x, std_resid)
        ax.hlines(0, x[0], x[-1], alpha=0.5)
        ax.set_xlim(x[0], x[-1])
        ax.set_title("Standardized residual")

        # Top-right: histogram, Gaussian kernel density, Normal density
        # Can only do histogram and Gaussian kernel density on the non-null
        # elements
        std_resid_nonmissing = std_resid[~(np.isnan(resid))]
        ax = fig.add_subplot(222)

        ax.hist(std_resid_nonmissing, density=True, label="Hist")

        kde = gaussian_kde(std_resid)
        xlim = (-1.96 * 2, 1.96 * 2)
        x = np.linspace(xlim[0], xlim[1])
        ax.plot(x, kde(x), label="KDE")
        ax.plot(x, norm.pdf(x), label="N(0,1)")
        ax.set_xlim(xlim)
        ax.legend()
        ax.set_title("Histogram plus estimated density")

        # Bottom-left: QQ plot
        ax = fig.add_subplot(223)
        from statsmodels.graphics.gofplots import qqplot

        qqplot(std_resid, line="s", ax=ax)
        ax.set_title("Normal Q-Q")

        # Bottom-right: Correlogram
        ax = fig.add_subplot(224)
        from statsmodels.graphics.tsaplots import plot_acf

        plot_acf(resid, ax=ax, lags=lags)
        ax.set_title("Correlogram")

        ax.set_ylim(-1, 1)

        return fig

    def summary(self, alpha=0.05):
        """
        Summarize the Model

        Parameters
        ----------
        alpha : float, optional
            Significance level for the confidence intervals.

        Returns
        -------
        smry : Summary instance
            This holds the summary table and text, which can be printed or
            converted to various output formats.

        See Also
        --------
        statsmodels.iolib.summary.Summary
        """
        model = self.model

        title = model.__class__.__name__ + " Model Results"
        method = "Conditional MLE"
        # get sample
        start = self._hold_back
        if self.data.dates is not None:
            dates = self.data.dates
            sample = [dates[start].strftime("%m-%d-%Y")]
            sample += ["- " + dates[-1].strftime("%m-%d-%Y")]
        else:
            sample = [str(start), str(self._n_totobs)]
        model = model.__class__.__name__
        if self.model.seasonal:
            model = "Seas. " + model
        if self.ar_lags is not None and len(self.ar_lags) < self._max_lag:
            model = "Restr. " + model
        if self.model.exog is not None:
            model += "-X"

        order = f"({self._max_lag})"
        dep_name = str(self.model.endog_names)
        top_left = [
            ("Dep. Variable:", [dep_name]),
            ("Model:", [model + order]),
            ("Method:", [method]),
            ("Date:", None),
            ("Time:", None),
            ("Sample:", [sample[0]]),
            ("", [sample[1]]),
        ]
        top_right = [
            ("No. Observations:", [str(self._nobs)]),
            ("Log Likelihood", [f"{self.llf:#5.3f}"]),
            ("S.D. of innovations", [f"{self.sigma2**0.5:#5.3f}"]),
            ("AIC", [f"{self.aic:#5.3f}"]),
            ("BIC", [f"{self.bic:#5.3f}"]),
            ("HQIC", [f"{self.hqic:#5.3f}"]),
        ]

        smry = Summary()
        smry.add_table_2cols(self, gleft=top_left, gright=top_right, title=title)
        smry.add_table_params(self, alpha=alpha, use_t=False)

        # Make the roots table
        from statsmodels.iolib.table import SimpleTable

        if self._max_lag:
            arstubs = [f"AR.{i:d}" for i in range(1, self._max_lag + 1)]
            stubs = arstubs
            roots = self.roots
            freq = self.arfreq
            modulus = np.abs(roots)
            data = np.column_stack((roots.real, roots.imag, modulus, freq))
            roots_table = SimpleTable(
                [
                    (
                        f"{row[0]:17.4f}",
                        f"{row[1]:+17.4f}j",
                        f"{row[2]:17.4f}",
                        f"{row[3]:17.4f}",
                    )
                    for row in data
                ],
                headers=[
                    "            Real",
                    "         Imaginary",
                    "         Modulus",
                    "        Frequency",
                ],
                title="Roots",
                stubs=stubs,
            )

            smry.tables.append(roots_table)
        if self._summary_text:
            extra_txt = smry.extra_txt if smry.extra_txt is not None else []
            smry.add_extra_txt(extra_txt + [self._summary_text])
        return smry

    def apply(self, endog, exog=None, refit=False, fit_kwargs=None):
        """
        Apply the fitted parameters to new data unrelated to the original data

        Creates a new result object using the current fitted parameters,
        applied to a completely new dataset that is assumed to be unrelated to
        the model's original data. The new results can then be used for
        analysis or forecasting.

        Parameters
        ----------
        endog : array_like
            New observations from the modeled time-series process.
        exog : array_like, optional
            New observations of exogenous regressors, if applicable.

            .. deprecated:: 0.16.0

               The columns of a DataFrame are used by position, with a
               ``LabelMatchingWarning`` where matching by label would change
               the results. After statsmodels 0.18 is released, they are
               matched to the exog names of the model, as they are now with
               the option ``future.match_labels`` (see
               :ref:`labelled_inputs`).
        refit : bool, optional
            Whether to re-fit the parameters, using the new dataset.
            Default is False (so parameters from the current results object
            are used to create the new results object).
        fit_kwargs : dict, optional
            Keyword arguments to pass to `fit` (if `refit=True`).

        Returns
        -------
        AutoRegResults
            Updated results object containing results for the new dataset.

        See Also
        --------
        AutoRegResults.append
        statsmodels.tsa.statespace.mlemodel.MLEResults.apply

        Notes
        -----
        The `endog` argument to this method should consist of new observations
        that are not necessarily related to the original model's `endog`
        dataset.

        Care is needed when using deterministic processes with cyclical
        components such as seasonal dummies or Fourier series. These
        deterministic components will align to the first observation
        in the data and so it is essential that any new data have the
        same initial period.

        Examples
        --------
        >>> import pandas as pd
        >>> from statsmodels.tsa.ar_model import AutoReg
        >>> index = pd.period_range(start='2000', periods=3, freq='Y')
        >>> original_observations = pd.Series([1.2, 1.5, 1.8], index=index)
        >>> mod = AutoReg(original_observations, lags=1, trend="n")
        >>> res = mod.fit()
        >>> print(res.params)
        y.L1    1.219512
        dtype: float64
        >>> print(res.fittedvalues)
        2001    1.463415
        2002    1.829268
        Freq: Y-DEC, dtype: float64
        >>> print(res.forecast(1))
        2003    2.195122
        Freq: Y-DEC, dtype: float64

        >>> new_index = pd.period_range(start='1980', periods=3, freq='Y')
        >>> new_observations = pd.Series([1.4, 0.3, 1.2], index=new_index)
        >>> new_res = res.apply(new_observations)
        >>> print(new_res.params)
        y.L1    1.219512
        dtype: float64
        >>> print(new_res.fittedvalues)
        1981    1.707317
        1982    0.365854
        Freq: Y-DEC, dtype: float64
        >>> print(new_res.forecast(1))
        1983    1.463415
        Freq: Y-DEC, dtype: float64
        """
        existing = self.model
        exog = existing._match_exog_columns(exog)
        try:
            deterministic = existing.deterministic
            if deterministic is not None:
                if isinstance(endog, (pd.Series, pd.DataFrame)):
                    index = endog.index
                else:
                    index = np.arange(endog.shape[0])
                deterministic = deterministic.apply(index)
            mod = AutoReg(
                endog,
                lags=existing.ar_lags,
                trend=existing.trend,
                seasonal=existing.seasonal,
                exog=exog,
                hold_back=existing.hold_back,
                period=existing.period,
                deterministic=deterministic,
            )
        except Exception as exc:
            error = (
                "An exception occurred during the creation of the cloned "
                "AutoReg instance when applying the existing model "
                "specification to the new data. The original traceback "
                "appears below."
            )
            exc.args = (error,) + exc.args
            raise exc.with_traceback(exc.__traceback__) from exc

        if (mod.exog is None) != (existing.exog is None):
            if existing.exog is not None:
                raise ValueError(
                    "exog must be provided when the original model contained "
                    "exog variables"
                )
            raise ValueError(
                "exog must be None when the original model did not contain "
                "exog variables"
            )
        if existing.exog is not None and existing.exog.shape[1] != mod.exog.shape[1]:
            raise ValueError(
                "The number of exog variables passed must match the original "
                f"number of exog values ({existing.exog.shape[1]})"
            )
        if refit:
            fit_kwargs = {} if fit_kwargs is None else fit_kwargs
            return mod.fit(**fit_kwargs)
        smry_txt = (
            "Parameters and standard errors were estimated using a different "
            "dataset and were then applied to this dataset."
        )
        res = AutoRegResults(
            mod,
            self.params,
            self.cov_params_default,
            self.normalized_cov_params,
            use_t=self.use_t,
            summary_text=smry_txt,
        )

        return AutoRegResultsWrapper(res)

    def append(self, endog, exog=None, refit=False, fit_kwargs=None):
        """
        Append observations to the ones used to fit the model

        Creates a new result object using the current fitted parameters
        where additional observations are appended to the data used
        to fit the model. The new results can then be used for
        analysis or forecasting.

        Parameters
        ----------
        endog : array_like
            New observations from the modeled time-series process.
        exog : array_like, optional
            New observations of exogenous regressors, if applicable.
        refit : bool, optional
            Whether to re-fit the parameters, using the new dataset.
            Default is False (so parameters from the current results object
            are used to create the new results object).
        fit_kwargs : dict, optional
            Keyword arguments to pass to `fit` (if `refit=True`).

        Returns
        -------
        AutoRegResults
            Updated results object containing results for the new dataset.

        See Also
        --------
        AutoRegResults.apply
        statsmodels.tsa.statespace.mlemodel.MLEResults.append

        Notes
        -----
        The endog and exog arguments to this method must be formatted in the
        same way (e.g., Pandas Series versus Numpy array) as were the endog
        and exog arrays passed to the original model.

        The endog argument to this method should consist of new observations
        that occurred directly after the last element of endog. For any other
        kind of dataset, see the apply method.

        Examples
        --------
        >>> import pandas as pd
        >>> from statsmodels.tsa.ar_model import AutoReg
        >>> index = pd.period_range(start='2000', periods=3, freq='Y')
        >>> original_observations = pd.Series([1.2, 1.4, 1.8], index=index)
        >>> mod = AutoReg(original_observations, lags=1, trend="n")
        >>> res = mod.fit()
        >>> print(res.params)
        y.L1    1.235294
        dtype: float64
        >>> print(res.fittedvalues)
        2001    1.482353
        2002    1.729412
        Freq: Y-DEC, dtype: float64
        >>> print(res.forecast(1))
        2003    2.223529
        Freq: Y-DEC, dtype: float64

        >>> new_index = pd.period_range(start='2003', periods=3, freq='Y')
        >>> new_observations = pd.Series([2.1, 2.4, 2.7], index=new_index)
        >>> updated_res = res.append(new_observations)
        >>> print(updated_res.params)
        y.L1    1.235294
        dtype: float64
        >>> print(updated_res.fittedvalues)
        2001    1.482353
        2002    1.729412
        2003    2.223529
        2004    2.594118
        2005    2.964706
        Freq: Y-DEC, dtype: float64
        >>> print(updated_res.forecast(1))
        2006    3.335294
        Freq: Y-DEC, dtype: float64
        """

        def _check(orig, new, name, use_pandas=True):
            from statsmodels.tsa.statespace.mlemodel import _check_index

            typ = type(orig)
            if not isinstance(new, typ):
                raise TypeError(
                    f"{name} must have the same type as the {name} used to "
                    f"originally create the model ({typ.__name__})."
                )
            if not use_pandas:
                return np.concatenate([orig, new])
            start = len(orig)
            end = start + len(new) - 1
            _, _, _, append_ix = self.model._get_prediction_index(start, end)
            _check_index(append_ix, new, title=name)
            return pd.concat([orig, new], axis=0)

        existing = self.model
        no_exog = existing.exog is None
        if no_exog != (exog is None):
            if no_exog:
                err = "Original model does not contain exog data but exog data passed"
            else:
                err = "Original model has exog data but not exog data passed"
            raise ValueError(err)
        if isinstance(existing.data.orig_endog, (pd.Series, pd.DataFrame)):
            endog = _check(existing.data.orig_endog, endog, "endog")
        else:
            endog = _check(existing.endog, np.asarray(endog), "endog", use_pandas=False)
        if isinstance(existing.data.orig_exog, (pd.Series, pd.DataFrame)):
            exog = _check(existing.data.orig_exog, exog, "exog")
        elif exog is not None:
            exog = _check(
                existing.exog,
                array_like(exog, "exog", ndim=2, dtype=np.floating),
                "endog",
                use_pandas=False,
            )
        return self.apply(endog, exog, refit=refit, fit_kwargs=fit_kwargs)


class AutoRegResultsWrapper(wrap.ResultsWrapper):
    _attrs = {}
    _wrap_attrs = wrap.union_dicts(
        tsa_model.TimeSeriesResultsWrapper._wrap_attrs, _attrs
    )
    _methods = {}
    _wrap_methods = wrap.union_dicts(
        tsa_model.TimeSeriesResultsWrapper._wrap_methods, _methods
    )


wrap.populate_wrapper(AutoRegResultsWrapper, AutoRegResults)

doc = Docstring(AutoReg.__doc__)
_auto_reg_params = doc.extract_parameters(
    [
        "trend",
        "seasonal",
        "exog",
        "hold_back",
        "period",
        "missing",
    ],
    4,
)


@Substitution(auto_reg_params=_auto_reg_params)
def ar_select_order(
    endog,
    maxlag,
    ic="bic",
    glob=False,
    trend: Literal["n", "c", "t", "ct", "ctt"] = "c",
    seasonal=False,
    exog=None,
    hold_back=None,
    period=None,
    missing="none",
):
    """
    Autoregressive AR-X(p) model order selection

    Parameters
    ----------
    endog : array_like
        A 1-d endogenous response variable. The dependent variable.
    maxlag : int
        The maximum lag to consider.
    ic : {'aic', 'hqic', 'bic'}, optional
        The information criterion to use in the selection.
    glob : bool, optional
        Flag indicating whether to use a global search across all combinations
        of lags.  In practice, this option is not computationally feasible when
        maxlag is larger than 15 (or perhaps 20) since the global search
        requires fitting 2**maxlag models.\n%(auto_reg_params)s

    Returns
    -------
    AROrderSelectionResults
        A results holder containing the model and the complete set of
        information criteria for all models fit.

    Notes
    -----
    The information criteria of a model are those of ``AutoReg`` with the same
    regressors, estimated on the observations that are common to all models.

    .. versionchanged:: 0.16.0

       The penalty counts the constant. The AIC, BIC and HQIC of models with a
       constant, including those with seasonal dummies, were too small by one
       penalty. The selected lags do not change.

    Examples
    --------
    >>> import statsmodels.api as sm
    >>> from statsmodels.tsa.ar_model import ar_select_order
    >>> data = sm.datasets.sunspots.load_pandas().data['SUNACTIVITY']

    Determine the optimal lag structure

    >>> mod = ar_select_order(data, maxlag=13)
    >>> mod.ar_lags
    [1, 2, 3, 4, 5, 6, 7, 8, 9]

    Determine the optimal lag structure with seasonal terms

    >>> mod = ar_select_order(data, maxlag=13, seasonal=True, period=12)
    >>> mod.ar_lags
    [1, 2, 3, 4, 5, 6, 7, 8, 9]

    Globally determine the optimal lag structure

    >>> mod = ar_select_order(data, maxlag=13, glob=True)
    >>> mod.ar_lags
    [1, 2, 9]
    """
    ic = string_like(ic, "ic", options=("aic", "hqic", "bic"))
    full_mod = AutoReg(
        endog,
        maxlag,
        trend=trend,
        seasonal=seasonal,
        exog=exog,
        hold_back=hold_back,
        period=period,
        missing=missing,
    )
    nexog = full_mod.exog.shape[1] if full_mod.exog is not None else 0
    y, x = full_mod._y, full_mod._x
    base_col = x.shape[1] - nexog - maxlag
    sel = np.ones(x.shape[1], dtype=bool)
    ics: list[tuple[int | tuple[int, ...], InformationCriteria]] = []

    def compute_ics(res, df_model):
        # df_model counts every regressor, the constant included, as in AutoReg
        nobs = res.nobs
        sigma2 = 1.0 / nobs * sumofsq(res.resid)
        llf = -nobs * (np.log(2 * np.pi * sigma2) + 1) / 2
        res = SimpleNamespace(nobs=nobs, df_model=df_model, sigma2=sigma2, llf=llf)

        aic = call_cached_func(AutoRegResults.aic, res)
        bic = call_cached_func(AutoRegResults.bic, res)
        hqic = call_cached_func(AutoRegResults.hqic, res)

        return InformationCriteria(aic, bic, hqic)

    def ic_no_data():
        """Fake results to handle no regressor case"""
        # compute_ics only reads nobs and resid (llf is recomputed from the
        # residuals), and the residual is y when there are no regressors, so
        # there is no need for a stand-in for OLS.loglike.
        res = SimpleNamespace(resid=y, nobs=y.shape[0])

        return compute_ics(res, 0)

    if not glob:
        sel[base_col : base_col + maxlag] = False
        for i in range(maxlag + 1):
            sel[base_col : base_col + i] = True
            if not np.any(sel):
                ics.append((0, ic_no_data()))
                continue
            res = OLS(y, x[:, sel]).fit()
            lags = tuple(j for j in range(1, i + 1))
            lags = lags or 0
            ics.append((lags, compute_ics(res, int(sel.sum()))))
    else:
        bits = np.arange(2**maxlag, dtype=np.int32)[:, None]
        bits = bits.view(np.uint8)
        bits = np.unpackbits(bits).reshape(-1, 32)
        for i in range(4):
            bits[:, 8 * i : 8 * (i + 1)] = bits[:, 8 * i : 8 * (i + 1)][:, ::-1]
        masks = bits[:, :maxlag]
        for mask in masks:
            sel[base_col : base_col + maxlag] = mask
            if not np.any(sel):
                ics.append((0, ic_no_data()))
                continue
            res = OLS(y, x[:, sel]).fit()
            lags = tuple((np.where(mask)[0] + 1).tolist())
            lags = lags or 0
            ics.append((lags, compute_ics(res, int(sel.sum()))))

    ics = sorted(ics, key=lambda x: getattr(x[1], ic))
    selected_model = ics[0][0]
    mod = AutoReg(
        endog,
        selected_model,
        trend=trend,
        seasonal=seasonal,
        exog=exog,
        hold_back=hold_back,
        period=period,
        missing=missing,
    )
    return AROrderSelectionResults(mod, ics, trend, seasonal, period)


class AROrderSelectionResults:
    """
    Results from an AR order selection

    Contains the information criteria for all fitted model orders.

    Parameters
    ----------
    model : AutoReg
        The model selected using the chosen information criterion.
    ics : list of tuple
        The lags of each model fit, an int or a tuple of int, and its
        ``InformationCriteria``.
    trend : {"n", "c", "t", "ct", "ctt"}
        The trend included in the model selection.
    seasonal : bool
        Flag indicating if a seasonal component is included.
    period : int or None
        The period of the seasonal component.
    """

    def __init__(
        self,
        model: AutoReg,
        ics: list[tuple[int | tuple[int, ...], InformationCriteria]],
        trend: Literal["n", "c", "ct", "ctt"],
        seasonal: bool,
        period: int | None,
    ):
        self._model = model
        self._ics = ics
        self._trend = trend
        self._seasonal = seasonal
        self._period = period
        aic = sorted(ics, key=lambda r: r[1].aic)
        self._aic = {key: val.aic for key, val in aic}
        bic = sorted(ics, key=lambda r: r[1].bic)
        self._bic = {key: val.bic for key, val in bic}
        hqic = sorted(ics, key=lambda r: r[1].hqic)
        self._hqic = {key: val.hqic for key, val in hqic}

    @property
    def model(self) -> AutoReg:
        """The model selected using the chosen information criterion"""
        return self._model

    @property
    def seasonal(self) -> bool:
        """Flag indicating if a seasonal component is included"""
        return self._seasonal

    @property
    def trend(self) -> Literal["n", "c", "ct", "ctt"]:
        """The trend included in the model selection"""
        return self._trend

    @property
    def period(self) -> int | None:
        """The period of the seasonal component"""
        return self._period

    @property
    def aic(self) -> dict[int | tuple[int, ...], float]:
        """
        The Akaike information criterion for the models fit

        Returns
        -------
        dict
            Mapping from lag specification to the criterion value.
        """
        return self._aic

    @property
    def bic(self) -> dict[int | tuple[int, ...], float]:
        """
        The Bayesian (Schwarz) information criteria for the models fit

        Returns
        -------
        dict
            Mapping from lag specification to the criterion value.
        """
        return self._bic

    @property
    def hqic(self) -> dict[int | tuple[int, ...], float]:
        """
        The Hannan-Quinn information criteria for the models fit

        Returns
        -------
        dict
            Mapping from lag specification to the criterion value.
        """
        return self._hqic

    @property
    def ar_lags(self) -> list[int] | None:
        """The lags included in the selected model"""
        return self._model.ar_lags


# statsmodels 0.15 had these, deprecated until 0.18
__getattr__ = deprecated_getattr(
    __name__,
    {
        "to_numpy": (
            "statsmodels.compat.pandas:_to_numpy",
            "Use the to_numpy method of the pandas object instead.",
        ),
    },
)
