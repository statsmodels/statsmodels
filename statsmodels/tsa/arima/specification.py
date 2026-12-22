"""
SARIMAX specification class

Author: Chad Fulton
License: BSD-3
"""
import numpy as np
import pandas as pd

from statsmodels.tools.data import _is_using_pandas
from statsmodels.tools.validation import (
    PandasWrapper,
    array_like,
    is_int_like,
    string_like,
)
from statsmodels.tsa.arima.tools import standardize_lag_order, validate_basic
from statsmodels.tsa.base.tsa_model import TimeSeriesModel
from statsmodels.tsa.statespace.tools import (
    constrain_stationary_univariate as constrain,
    is_invertible,
    prepare_exog,
    prepare_trend_data,
    prepare_trend_spec,
    unconstrain_stationary_univariate as unconstrain,
)


class _SpecificationData(TimeSeriesModel):
    """
    The data of a specification

    The model that uses the specification, such as the state space SARIMAX,
    decides whether complex data are supported.
    """

    _allow_complex_data = True


class SARIMAXSpecification:
    """
    SARIMAX specification

    Parameters
    ----------
    endog : array_like, optional
        The observed time-series process :math:`y`.
    exog : array_like, optional
        Array of exogenous regressors.
    order : tuple, optional
        The (p,d,q) order of the model for the autoregressive, differences, and
        moving average components. d is always an integer, while p and q may
        either be integers or lists of integers. May not be used in combination
        with the arguments `ar_order`, `diff`, or `ma_order`.
    seasonal_order : tuple, optional
        The (P,D,Q,s) order of the seasonal component of the model for the
        AR parameters, differences, MA parameters, and periodicity. Default
        is (0, 0, 0, 0). D and s are always integers, while P and Q
        may either be integers or lists of positive integers. May not be used
        in combination with the arguments `seasonal_ar_order`, `seasonal_diff`,
        or `seasonal_ma_order`.
    ar_order : int or list of int, optional
        The autoregressive order of the model. May be an integer, in which case
        all autoregressive lags up to and including it will be included.
        Alternatively, may be a list of integers specifying which lag orders
        are included. May not be used in combination with `order`.
    diff : int, optional
        The order of integration of the model. May not be used in combination
        with `order`.
    ma_order : int or list of int, optional
        The moving average order of the model. May be an integer or
        list of integers. See the documentation for `ar_order` for details.
        May not be used in combination with `order`.
    seasonal_ar_order : int or list of int, optional
        The seasonal autoregressive order of the model. May be an integer or
        list of integers. See the documentation for `ar_order` for examples.
        Note that if `seasonal_periods = 4` and `seasonal_ar_order = 2`, then
        this implies that the overall model will include lags 4 and 8.
        May not be used in combination with `seasonal_order`.
    seasonal_diff : int, optional
        The order of seasonal integration of the model. May not be used in
        combination with `seasonal_order`.
    seasonal_ma_order : int or list of int, optional
        The moving average order of the model. May be an integer or
        list of integers. See the documentation for `ar_order` and
        `seasonal_ar_order` for additional details. May not be used in
        combination with `seasonal_order`.
    seasonal_periods : int, optional
        Number of periods in a season. May not be used in combination with
        `seasonal_order`.
    trend : {'n', 'c', 't', 'ct', 'ctt'} or array_like, optional
        Parameter controlling the deterministic trend polynomial :math:`A(t)`.
        Can be specified as a string where 'n' indicates no trend, 'c'
        indicates a constant (i.e., a degree zero component of the trend
        polynomial), 't' indicates a linear trend with time, 'ct' includes
        both, and 'ctt' includes a constant, linear trend, and squared time
        trend. Can also be specified as an array_like defining the polynomial
        as in `numpy.poly1d`, where `[1,1,0,1]` would denote
        :math:`a + bt + ct^3`. Default is to not include a trend component.
    enforce_stationarity : bool, optional
        Whether or not to require the autoregressive parameters to correspond
        to a stationarity process. This is only possible in estimation by
        numerical maximum likelihood.
    enforce_invertibility : bool, optional
        Whether or not to require the moving average parameters to correspond
        to an invertible process. This is only possible in estimation by
        numerical maximum likelihood.
    concentrate_scale : bool, optional
        Whether or not to concentrate the scale (variance of the error term)
        out of the likelihood. This reduces the number of parameters by one.
        This is only applicable when considering estimation by numerical
        maximum likelihood.
    trend_offset : int, optional
        The offset at which to start time trend values. Default is 1, so that
        if `trend='t'` the trend is equal to 1, 2, ..., nobs. Typically is
        only set when the model created by extending a previous dataset.
    dates : array_like of datetime, optional
        If no index is given by `endog` or `exog`, an array-like object of
        datetime objects can be provided.
    freq : str, optional
        If no index is given by `endog` or `exog`, the frequency of the
        time-series may be specified here as a Pandas offset or offset string.
    missing : str, optional
        Available options are 'none', 'drop', and 'raise'. If 'none', no nan
        checking is done. If 'drop', any observations with nans are dropped.
        If 'raise', an error is raised. Default is 'none'.
    validate_specification : bool, optional
        Whether or not to validate the model specification, e.g., that there
        is no overlap between the given AR and seasonal AR terms, that the
        differencing orders and seasonal periodicity are not invalid, and
        that the trend does not duplicate a constant column already present
        in `exog`. Default is True.
    validate_exog : bool, optional
        Whether or not to check that `exog` does not contain a constant column
        that duplicates a constant trend. Has no effect unless
        `validate_specification` is True. This is separated out so that it can
        be disabled when extending an already-validated model with data that is
        constant only over the extension window. Default is True.

    Attributes
    ----------
    order : tuple
        The (p,d,q) order of the model for the autoregressive, differences, and
        moving average components. d is always an integer, while p and q may
        either be integers or lists of integers.
    seasonal_order : tuple
        The (P,D,Q,s) order of the seasonal component of the model for the
        AR parameters, differences, MA parameters, and periodicity. Default
        is (0, 0, 0, 0). D and s are always integers, while P and Q
        may either be integers or lists of positive integers.
    ar_order : int or list of int
        The autoregressive order of the model. May be an integer, in which case
        all autoregressive lags up to and including it will be included. For
        example, if `ar_order = 3`, then the model will include lags 1, 2,
        and 3. Alternatively, may be a list of integers specifying exactly
        which lag orders are included. For example, if `ar_order = [1, 3]`,
        then the model will include lags 1 and 3 but will exclude lag 2.
    diff : int
        The order of integration of the model.
    ma_order : int or list of int
        The moving average order of the model. May be an integer or
        list of integers. See the documentation for `ar_order` for examples.
    seasonal_ar_order : int or list of int
        The seasonal autoregressive order of the model. May be an integer or
        list of integers. See the documentation for `ar_order` for examples.
        Note that if `seasonal_periods = 4` and `seasonal_ar_order = 2`, then
        this implies that the overall model will include lags 4 and 8.
    seasonal_diff : int
        The order of seasonal integration of the model.
    seasonal_ma_order : int or list of int
        The moving average order of the model. May be an integer or
        list of integers. See the documentation for `ar_order` and
        `seasonal_ar_order` for additional details.
    seasonal_periods : int
        Number of periods in a season.
    trend : {'n', 'c', 't', 'ct', 'ctt'} or array_like
        Parameter controlling the deterministic trend polynomial :math:`A(t)`.
        Can be specified as a string where 'n' indicates no trend, 'c'
        indicates a constant (i.e., a degree zero component of the trend
        polynomial), 't' indicates a linear trend with time, 'ct' includes
        both, and 'ctt' includes a constant, linear trend, and squared time
        trend. Can also be specified as an array_like defining the polynomial
        as in `numpy.poly1d`, where `[1,1,0,1]` would denote
        :math:`a + bt + ct^3`. Default is to not include a trend component.
    ar_lags : list of int
        List of included autoregressive lags. If `ar_order` is a list, then
        `ar_lags == ar_order`. If `ar_lags = [1, 2]`, then the overall model
        will include the 1st and 2nd autoregressive lags.
    ma_lags : list of int
        List of included moving average lags. If `ma_order` is a list, then
        `ma_lags == ma_order`. If `ma_lags = [1, 2]`, then the overall model
        will include the 1st and 2nd moving average lags.
    seasonal_ar_lags : list of int
        List of included seasonal autoregressive lags. If `seasonal_ar_order`
        is a list, then `seasonal_ar_lags == seasonal_ar_order`. If
        `seasonal_periods = 4` and `seasonal_ar_lags = [1, 2]`, then the
        overall model will include the 4th and 8th autoregressive lags.
    seasonal_ma_lags : list of int
        List of included seasonal moving average lags. If `seasonal_ma_order`
        is a list, then `seasonal_ma_lags == seasonal_ma_order`. See the
        documentation to `seasonal_ar_lags` for examples.
    max_ar_order : int
        Largest included autoregressive lag.
    max_ma_order : int
        Largest included moving average lag.
    max_seasonal_ar_order : int
        Largest included seasonal autoregressive lag.
    max_seasonal_ma_order : int
        Largest included seasonal moving average lag.
    max_reduced_ar_order : int
        Largest lag in the reduced autoregressive polynomial. Equal to
        `max_ar_order + max_seasonal_ar_order * seasonal_periods`.
    max_reduced_ma_order : int
        Largest lag in the reduced moving average polynomial. Equal to
        `max_ma_order + max_seasonal_ma_order * seasonal_periods`.
    enforce_stationarity : bool
        Whether or not to transform the AR parameters to enforce stationarity
        in the autoregressive component of the model. This is only possible
        in estimation by numerical maximum likelihood.
    enforce_invertibility : bool
        Whether or not to transform the MA parameters to enforce invertibility
        in the moving average component of the model. This is only possible
        in estimation by numerical maximum likelihood.
    concentrate_scale : bool
        Whether or not to concentrate the variance (scale term) out of the
        log-likelihood function. This is only applicable when considering
        estimation by numerical maximum likelihood.
    is_ar_consecutive
    is_ma_consecutive
    is_integrated
    is_seasonal
    k_exog_params
    k_ar_params
    k_ma_params
    k_seasonal_ar_params
    k_seasonal_ma_params
    k_params
    exog_names
    ar_names
    ma_names
    seasonal_ar_names
    seasonal_ma_names
    param_names

    Examples
    --------
    >>> SARIMAXSpecification(order=(1, 0, 2))
    SARIMAXSpecification(order=(1, 0, 2))

    >>> SARIMAXSpecification(ar_order=1, ma_order=2)
    SARIMAXSpecification(order=(1, 0, 2))

    >>> SARIMAXSpecification(ar_order=1, seasonal_order=(1, 0, 0, 4))
    SARIMAXSpecification(order=(1, 0, 0), seasonal_order=(1, 0, 0, 4))
    """

    def __init__(self, endog=None, exog=None, order=None,
                 seasonal_order=None, ar_order=None, diff=None, ma_order=None,
                 seasonal_ar_order=None, seasonal_diff=None,
                 seasonal_ma_order=None, seasonal_periods=None, trend=None,
                 enforce_stationarity=None, enforce_invertibility=None,
                 concentrate_scale=None, trend_offset=1, dates=None, freq=None,
                 missing="none", validate_specification=True, *,
                 validate_exog=True):

        # Basic parameters
        self.enforce_stationarity = enforce_stationarity
        self.enforce_invertibility = enforce_invertibility
        self.concentrate_scale = concentrate_scale
        # A NumPy integer such as int8 keeps its dtype in the time trend
        # arithmetic and overflows there
        if is_int_like(trend_offset, strict=True):
            trend_offset = int(trend_offset)
        self.trend_offset = trend_offset

        # Validate that we were not given conflicting specifications
        has_order = order is not None
        has_specific_order = (ar_order is not None or diff is not None or
                              ma_order is not None)
        has_seasonal_order = seasonal_order is not None
        has_specific_seasonal_order = (seasonal_ar_order is not None or
                                       seasonal_diff is not None or
                                       seasonal_ma_order is not None or
                                       seasonal_periods is not None)
        if has_order and has_specific_order:
            raise ValueError("Cannot specify both `order` and either of"
                             " `ar_order` or `ma_order`.")
        if has_seasonal_order and has_specific_seasonal_order:
            raise ValueError("Cannot specify both `seasonal_order` and any of"
                             " `seasonal_ar_order`, `seasonal_ma_order`,"
                             " or `seasonal_periods`.")

        # Compute `order`
        if has_specific_order:
            ar_order = 0 if ar_order is None else ar_order
            diff = 0 if diff is None else diff
            ma_order = 0 if ma_order is None else ma_order
            order = (ar_order, diff, ma_order)
        elif not has_order:
            order = (0, 0, 0)

        # Compute `seasonal_order`
        if has_specific_seasonal_order:
            seasonal_ar_order = (
                0 if seasonal_ar_order is None else seasonal_ar_order)
            seasonal_diff = 0 if seasonal_diff is None else seasonal_diff
            seasonal_ma_order = (
                0 if seasonal_ma_order is None else seasonal_ma_order)
            seasonal_periods = (
                0 if seasonal_periods is None else seasonal_periods)
            seasonal_order = (seasonal_ar_order, seasonal_diff,
                              seasonal_ma_order, seasonal_periods)
        elif not has_seasonal_order:
            seasonal_order = (0, 0, 0, 0)

        # Validate shapes of `order`, `seasonal_order`
        if len(order) != 3:
            raise ValueError("`order` argument must be an iterable with three"
                             " elements.")
        if len(seasonal_order) != 4:
            raise ValueError("`seasonal_order` argument must be an iterable"
                             " with four elements.")

        # Validate differencing parameters
        if validate_specification:
            if order[1] < 0:
                raise ValueError("Cannot specify negative differencing.")
            if order[1] != int(order[1]):
                raise ValueError("Cannot specify fractional differencing.")
            if seasonal_order[1] < 0:
                raise ValueError("Cannot specify negative seasonal"
                                 " differencing.")
            if seasonal_order[1] != int(seasonal_order[1]):
                raise ValueError("Cannot specify fractional seasonal"
                                 " differencing.")
            if seasonal_order[3] < 0:
                raise ValueError("Cannot specify negative seasonal"
                                 " periodicity.")

        # Standardize to integers or lists of integers
        order = (
            standardize_lag_order(order[0], "AR"),
            int(order[1]),
            standardize_lag_order(order[2], "MA"))
        seasonal_order = (
            standardize_lag_order(seasonal_order[0], "seasonal AR"),
            int(seasonal_order[1]),
            standardize_lag_order(seasonal_order[2], "seasonal MA"),
            int(seasonal_order[3]))

        # Validate seasonals
        if validate_specification:
            if seasonal_order[3] == 1:
                raise ValueError("Seasonal periodicity must be greater"
                                 " than 1.")
            if ((seasonal_order[0] != 0 or seasonal_order[1] != 0 or
                    seasonal_order[2] != 0) and seasonal_order[3] == 0):
                raise ValueError("Must include nonzero seasonal periodicity if"
                                 " including seasonal AR, MA, or"
                                 " differencing.")

        # Basic order
        self.order = order
        self.ar_order, self.diff, self.ma_order = order

        self.seasonal_order = seasonal_order
        (self.seasonal_ar_order, self.seasonal_diff, self.seasonal_ma_order,
         self.seasonal_periods) = seasonal_order

        # Lists of included lags
        if isinstance(self.ar_order, list):
            self.ar_lags = self.ar_order
        else:
            self.ar_lags = np.arange(1, self.ar_order + 1).tolist()
        if isinstance(self.ma_order, list):
            self.ma_lags = self.ma_order
        else:
            self.ma_lags = np.arange(1, self.ma_order + 1).tolist()

        if isinstance(self.seasonal_ar_order, list):
            self.seasonal_ar_lags = self.seasonal_ar_order
        else:
            self.seasonal_ar_lags = (
                np.arange(1, self.seasonal_ar_order + 1).tolist())
        if isinstance(self.seasonal_ma_order, list):
            self.seasonal_ma_lags = self.seasonal_ma_order
        else:
            self.seasonal_ma_lags = (
                np.arange(1, self.seasonal_ma_order + 1).tolist())

        # Maximum lag orders
        self.max_ar_order = self.ar_lags[-1] if self.ar_lags else 0
        self.max_ma_order = self.ma_lags[-1] if self.ma_lags else 0

        self.max_seasonal_ar_order = (
            self.seasonal_ar_lags[-1] if self.seasonal_ar_lags else 0)
        self.max_seasonal_ma_order = (
            self.seasonal_ma_lags[-1] if self.seasonal_ma_lags else 0)

        self.max_reduced_ar_order = (
            self.max_ar_order +
            self.max_seasonal_ar_order * self.seasonal_periods)
        self.max_reduced_ma_order = (
            self.max_ma_order +
            self.max_seasonal_ma_order * self.seasonal_periods)

        # Check that we don't have duplicate AR or MA lags from the seasonal
        # component
        ar_lags = set(self.ar_lags)
        seasonal_ar_lags = set(np.array(self.seasonal_ar_lags)
                               * self.seasonal_periods)
        duplicate_ar_lags = ar_lags.intersection(seasonal_ar_lags)
        if validate_specification and len(duplicate_ar_lags) > 0:
            raise ValueError(f"Invalid model: autoregressive lag(s) {duplicate_ar_lags} are"
                             " in both the seasonal and non-seasonal"
                             " autoregressive components.")

        ma_lags = set(self.ma_lags)
        seasonal_ma_lags = set(np.array(self.seasonal_ma_lags)
                               * self.seasonal_periods)
        duplicate_ma_lags = ma_lags.intersection(seasonal_ma_lags)
        if validate_specification and len(duplicate_ma_lags) > 0:
            raise ValueError(f"Invalid model: moving average lag(s) {duplicate_ma_lags} are"
                             " in both the seasonal and non-seasonal"
                             " moving average components.")

        # Handle trend
        self.trend = trend
        self.trend_poly, _ = prepare_trend_spec(trend)

        # Check for a constant column in the provided exog
        exog_is_pandas = _is_using_pandas(exog, None)
        if (validate_specification and validate_exog and exog is not None and
                len(self.trend_poly) > 0 and self.trend_poly[0] == 1):
            # Figure out if we have any constant columns
            x = array_like(exog, "exog", dtype=np.floating)
            ptp0 = np.ptp(x, axis=0)
            col_is_const = ptp0 == 0
            nz_const = col_is_const & (x[0] != 0)
            col_const = nz_const

            # If we already have a constant column, raise an error
            if np.any(col_const):
                raise ValueError("A constant trend was included in the model"
                                 " specification, but the `exog` data already"
                                 " contains a column of constants.")

        # This contains the included exponents of the trend polynomial,
        # where e.g., the constant term has exponent 0, a linear trend has
        # exponent 1, etc.
        self.trend_terms = np.where(self.trend_poly == 1)[0]
        # Trend order is either the degree of the trend polynomial, if all
        # exponents are included, or a list of included exponents. Here we need
        # to make a distinction between a degree zero polynomial (i.e., a
        # constant) and the zero polynomial (i.e., not even a constant). The
        # former has `trend_order = 0`, while the latter has
        # `trend_order = None`.
        self.k_trend = len(self.trend_terms)
        if len(self.trend_terms) == 0:
            self.trend_order = None
            self.trend_degree = None
        elif np.all(self.trend_terms == np.arange(len(self.trend_terms))):
            self.trend_order = self.trend_terms[-1]
            self.trend_degree = self.trend_terms[-1]
        else:
            self.trend_order = self.trend_terms
            self.trend_degree = self.trend_terms[-1]

        # Handle endog / exog
        # Standardize exog
        self.k_exog, exog = prepare_exog(exog)

        # Standardize endog (including creating a faux endog if necessary)
        faux_endog = endog is None
        if endog is None:
            endog = [] if exog is None else np.zeros(len(exog)) * np.nan

        # Add trend data into exog, unless there are no observations
        nobs = len(endog) if exog is None else len(exog)
        if self.trend_order is not None and nobs > 0:
            # Add in the data
            trend_data = self.construct_trend_data(nobs, trend_offset)
            if exog is None:
                exog = trend_data
            elif exog_is_pandas:
                trend_data = PandasWrapper(exog).wrap(
                    trend_data, columns=self.construct_trend_names()
                )
                exog = pd.concat([trend_data, exog], axis=1)
            else:
                exog = np.c_[trend_data, exog]

        # Create an underlying time series model, to handle endog / exog,
        # especially validating shapes, retrieving names, and potentially
        # providing us with a time series index
        self._model = _SpecificationData(endog, exog=exog, dates=dates,
                                         freq=freq, missing=missing)
        self.endog = None if faux_endog else self._model.endog
        self.exog = self._model.exog

        # Validate endog shape
        if (validate_specification and not faux_endog and
                self.endog.ndim > 1 and self.endog.shape[1] > 1):
            raise ValueError("SARIMAX models require univariate `endog`. Got"
                             f" shape {self.endog.shape!s}.")

        self._has_missing = (
            None if faux_endog else np.any(np.isnan(self.endog)))

    @property
    def is_ar_consecutive(self):
        """
        (bool) Is autoregressive lag polynomial consecutive

        i.e., does it include all lags up to and including the maximum lag.
        """
        return (self.max_seasonal_ar_order == 0 and
                not isinstance(self.ar_order, list))

    @property
    def is_ma_consecutive(self):
        """
        (bool) Is moving average lag polynomial consecutive

        i.e., does it include all lags up to and including the maximum lag.
        """
        return (self.max_seasonal_ma_order == 0 and
                not isinstance(self.ma_order, list))

    @property
    def is_integrated(self):
        """
        (bool) Is the model integrated

        i.e., does it have a nonzero `diff` or `seasonal_diff`.
        """
        return self.diff > 0 or self.seasonal_diff > 0

    @property
    def is_seasonal(self):
        """(bool) Does the model include a seasonal component"""
        return self.seasonal_periods != 0

    @property
    def k_exog_params(self):
        """(int) Number of parameters associated with exogenous variables"""
        return len(self.exog_names)

    @property
    def k_ar_params(self):
        """(int) Number of autoregressive (non-seasonal) parameters"""
        return len(self.ar_lags)

    @property
    def k_ma_params(self):
        """(int) Number of moving average (non-seasonal) parameters"""
        return len(self.ma_lags)

    @property
    def k_seasonal_ar_params(self):
        """(int) Number of seasonal autoregressive parameters"""
        return len(self.seasonal_ar_lags)

    @property
    def k_seasonal_ma_params(self):
        """(int) Number of seasonal moving average parameters"""
        return len(self.seasonal_ma_lags)

    @property
    def k_params(self):
        """(int) Total number of model parameters"""
        k_params = (self.k_exog_params + self.k_ar_params + self.k_ma_params +
                    self.k_seasonal_ar_params + self.k_seasonal_ma_params)
        if not self.concentrate_scale:
            k_params += 1
        return k_params

    @property
    def exog_names(self):
        """(list of str) Names associated with exogenous parameters"""
        exog_names = self._model.exog_names
        return [] if exog_names is None else exog_names

    @property
    def ar_names(self):
        """(list of str) Names of (non-seasonal) autoregressive parameters"""
        return [f"ar.L{i:d}" for i in self.ar_lags]

    @property
    def ma_names(self):
        """(list of str) Names of (non-seasonal) moving average parameters"""
        return [f"ma.L{i:d}" for i in self.ma_lags]

    @property
    def seasonal_ar_names(self):
        """(list of str) Names of seasonal autoregressive parameters"""
        s = self.seasonal_periods
        return [f"ar.S.L{i * s:d}" for i in self.seasonal_ar_lags]

    @property
    def seasonal_ma_names(self):
        """(list of str) Names of seasonal moving average parameters"""
        s = self.seasonal_periods
        return [f"ma.S.L{i * s:d}" for i in self.seasonal_ma_lags]

    @property
    def param_names(self):
        """(list of str) Names of all model parameters"""
        names = (self.exog_names + self.ar_names + self.ma_names +
                 self.seasonal_ar_names + self.seasonal_ma_names)
        if not self.concentrate_scale:
            names.append("sigma2")
        return names

    @property
    def valid_estimators(self):
        """
        (list of str) Estimators that could be used with specification

        Note: does not consider the presence of `exog` in determining valid
        estimators. If there are exogenous variables, then feasible Generalized
        Least Squares should be used through the `gls` estimator, and the
        `valid_estimators` are the estimators that could be passed as the
        `arma_estimator` argument to `gls`.
        """
        estimators = {"yule_walker", "burg", "innovations",
                      "hannan_rissanen", "innovations_mle", "statespace"}

        # Properties
        has_ma = self.max_ma_order != 0
        has_seasonal = self.seasonal_periods != 0

        # Only state space can handle missing data or concentrated scale
        if self._has_missing:
            estimators.intersection_update(["statespace"])

        # Only numerical MLE estimators can enforce restrictions
        if ((self.enforce_stationarity and self.max_ar_order > 0) or
                (self.enforce_invertibility and self.max_ma_order > 0)):
            estimators.intersection_update(["innovations_mle", "statespace"])

        # Innovations: non-consecutive AR or MA, seasonal
        if (not self.is_ar_consecutive or not self.is_ma_consecutive
                or has_seasonal):
            estimators.discard("innovations")
        # Yule-Walker/Burg: no MA, non-consecutive AR, seasonal
        if has_ma or not self.is_ar_consecutive or has_seasonal:
            estimators.discard("yule_walker")
            estimators.discard("burg")
        # Hannan-Rissanen: no seasonal
        if has_seasonal:
            estimators.discard("hannan_rissanen")
        # Innovations MLE: cannot have enforce_stationary=False or
        # concentratre_scale=True
        if self.enforce_stationarity is False or self.concentrate_scale:
            estimators.discard("innovations_mle")

        return estimators

    def validate_estimator(self, estimator):
        """
        Validate a SARIMA estimator

        Parameters
        ----------
        estimator : str
            Name of the estimator to validate against the current state of
            the specification. Possible values are: 'yule_walker', 'burg',
            'innovations', 'hannan_rissanen', 'innovations_mle', 'statespace'.

        Notes
        -----
        This method will raise a `ValueError` if an invalid method is passed,
        and otherwise will return None.

        This method does not consider the presence of `exog` in determining
        valid estimators. If there are exogenous variables, then feasible
        Generalized Least Squares should be used through the `gls` estimator,
        and a "valid" estimator is one that could be passed as the
        `arma_estimator` argument to `gls`.

        This method only uses the attributes `enforce_stationarity` and
        `concentrate_scale` to determine the validity of numerical maximum
        likelihood estimators. These only include 'innovations_mle' (which
        does not support `enforce_stationarity=False` or
        `concentrate_scale=True`) and 'statespace' (which supports all
        combinations of each).

        Examples
        --------
        >>> spec = SARIMAXSpecification(order=(1, 0, 2))

        >>> spec.validate_estimator('yule_walker')
        ValueError: Yule-Walker estimator does not support moving average
                    components.

        >>> spec.validate_estimator('burg')
        ValueError: Burg estimator does not support moving average components.

        >>> spec.validate_estimator('innovations')      # returns None
        >>> spec.validate_estimator('hannan_rissanen')  # returns None
        >>> spec.validate_estimator('innovations_mle')  # returns None
        >>> spec.validate_estimator('statespace')       # returns None

        >>> spec.validate_estimator('not_an_estimator')
        ValueError: estimator must be one of: 'yule_walker', 'burg', \
'innovations', 'hannan_rissanen', 'innovations_mle', 'statespace'
        """
        estimator = string_like(
            estimator,
            "estimator",
            options=(
                "yule_walker",
                "burg",
                "innovations",
                "hannan_rissanen",
                "innovations_mle",
                "statespace",
            ),
            lower=False,
        )
        has_ma = self.max_ma_order != 0
        has_missing = self._has_missing

        titles = {
            "yule_walker": "Yule-Walker",
            "burg": "Burg",
            "innovations": "Innovations",
            "hannan_rissanen": "Hannan-Rissanen",
            "innovations_mle": "Innovations MLE",
            "statespace": "State space"
        }

        # Only state space form can support missing data
        if estimator != "statespace":
            if has_missing:
                raise ValueError(f"{titles[estimator]} estimator does not support missing"
                                 " values in `endog`.")

        # Only state space and innovations MLE can enforce parameter
        # restrictions
        if estimator not in ["innovations_mle", "statespace"]:
            if self.max_ar_order > 0 and self.enforce_stationarity:
                raise ValueError(f"{titles[estimator]} estimator cannot enforce a stationary"
                                 " autoregressive lag polynomial.")
            if self.max_ma_order > 0 and self.enforce_invertibility:
                raise ValueError(f"{titles[estimator]} estimator cannot enforce an invertible"
                                 " moving average lag polynomial.")

        # Now go through specific disqualifications for each estimator
        has_seasonal_ar_or_ma = (self.max_seasonal_ar_order > 0
                                 or self.max_seasonal_ma_order > 0)

        if estimator in ["yule_walker", "burg"]:
            if has_seasonal_ar_or_ma:
                raise ValueError(f"{titles[estimator]} estimator does not support seasonal"
                                 " AR or MA components.")
            if not self.is_ar_consecutive:
                raise ValueError(f"{titles[estimator]} estimator does not support"
                                 " non-consecutive autoregressive lags.")
            if has_ma:
                raise ValueError(f"{titles[estimator]} estimator does not support moving average"
                                 " components.")
        elif estimator == "innovations":
            if has_seasonal_ar_or_ma:
                raise ValueError("Innovations estimator does not support"
                                 " seasonal AR or MA components.")
            if not self.is_ma_consecutive:
                raise ValueError("Innovations estimator does not support"
                                 " non-consecutive moving average lags.")
            if not self.is_ar_consecutive:
                raise ValueError("Innovations estimator does not support"
                                 " non-consecutive autoregressive lags.")
        elif estimator == "hannan_rissanen":
            if has_seasonal_ar_or_ma:
                raise ValueError("Hannan-Rissanen estimator does not support"
                                 " seasonal AR or MA components.")
        elif estimator == "innovations_mle":
            if self.enforce_stationarity is False:
                raise ValueError("Innovations MLE estimator does not support"
                                 " non-stationary autoregressive components,"
                                 " but `enforce_stationarity` is set to False")
            if self.concentrate_scale:
                raise ValueError("Innovations MLE estimator does not support"
                                 " concentrating the scale out of the"
                                 " log-likelihood function")
        else:  # estimator == "statespace"
            # State space form supports all variations of SARIMAX.
            pass

    def split_params(self, params, allow_infnan=False):
        """
        Split parameter array by type into dictionary

        Parameters
        ----------
        params : array_like
            Array of model parameters.
        allow_infnan : bool, optional
            Whether or not to allow `params` to contain -np.inf, np.inf, and
            np.nan. Default is False.

        Returns
        -------
        split_params : dict
            Dictionary with keys 'exog_params', 'ar_params', 'ma_params',
            'seasonal_ar_params', 'seasonal_ma_params', and (unless
            `concentrate_scale=True`) 'sigma2'. Values are the parameters
            associated with the key, based on the `params` argument.

        Examples
        --------
        >>> spec = SARIMAXSpecification(ar_order=1)
        >>> spec.split_params([0.5, 4])
        {'exog_params': array([], dtype=float64),
         'ar_params': array([0.5]),
         'ma_params': array([], dtype=float64),
         'seasonal_ar_params': array([], dtype=float64),
         'seasonal_ma_params': array([], dtype=float64),
         'sigma2': 4.0}
        """
        params = validate_basic(params, self.k_params,
                                allow_infnan=allow_infnan,
                                title="joint parameters")

        ix = [self.k_exog_params, self.k_ar_params, self.k_ma_params,
              self.k_seasonal_ar_params, self.k_seasonal_ma_params]
        names = ["exog_params", "ar_params", "ma_params",
                 "seasonal_ar_params", "seasonal_ma_params"]
        if not self.concentrate_scale:
            ix.append(1)
            names.append("sigma2")
        ix = np.cumsum(ix)
        # Bug: was creating an extra split, discard the final
        split_params = np.split(params, ix)
        out = dict(zip(names, split_params[:-1], strict=True))
        if "sigma2" in out:
            out["sigma2"] = out["sigma2"].item()

        return out

    def join_params(self, exog_params=None, ar_params=None, ma_params=None,
                    seasonal_ar_params=None, seasonal_ma_params=None,
                    sigma2=None):
        """
        Join parameters into a single vector

        Parameters
        ----------
        exog_params : array_like, optional
            Parameters associated with exogenous regressors. Required if
            `exog` is part of specification.
        ar_params : array_like, optional
            Parameters associated with (non-seasonal) autoregressive component.
            Required if this component is part of the specification.
        ma_params : array_like, optional
            Parameters associated with (non-seasonal) moving average component.
            Required if this component is part of the specification.
        seasonal_ar_params : array_like, optional
            Parameters associated with seasonal autoregressive component.
            Required if this component is part of the specification.
        seasonal_ma_params : array_like, optional
            Parameters associated with seasonal moving average component.
            Required if this component is part of the specification.
        sigma2 : array_like, optional
            Innovation variance parameter. Required unless
            `concentrated_scale=True`.

        Returns
        -------
        params : ndarray
            Array of parameters.

        Examples
        --------
        >>> spec = SARIMAXSpecification(ar_order=1)
        >>> spec.join_params(ar_params=0.5, sigma2=4)
        array([0.5, 4. ])
        """
        definitions = [
            ("exogenous variables", self.k_exog_params, exog_params),
            ("AR terms", self.k_ar_params, ar_params),
            ("MA terms", self.k_ma_params, ma_params),
            ("seasonal AR terms", self.k_seasonal_ar_params,
                seasonal_ar_params),
            ("seasonal MA terms", self.k_seasonal_ma_params,
                seasonal_ma_params),
            ("variance", int(not self.concentrate_scale), sigma2)]

        params_list = []
        for title, k, params in definitions:
            if k > 0:
                # Validate
                if params is None:
                    raise ValueError(f"Specification includes {title}, but no"
                                     " parameters were provided.")
                params_arr = np.atleast_1d(np.squeeze(params))
                if not params_arr.shape == (k,):
                    raise ValueError(f"Specification included {k:d} {title}, but"
                                     f" parameters with shape {params_arr.shape} were provided.")

                # Otherwise add to the list
                params_list.append(params_arr)

        return np.concatenate(params_list)

    def validate_params(self, params):
        """
        Validate parameter vector by raising ValueError on invalid values

        Parameters
        ----------
        params : array_like
            Array of model parameters.

        Notes
        -----
        Primarily checks that the parameters have the right shape and are not
        NaN or infinite. Also checks if parameters are consistent with a
        stationary process if `enforce_stationarity=True` and that they are
        consistent with an invertible process if `enforce_invertibility=True`.
        Finally, checks that the variance term is positive, unless
        `concentrate_scale=True`.

        Examples
        --------
        >>> spec = SARIMAXSpecification(ar_order=1, enforce_stationarity=True)
        >>> spec.validate_params([-0.5, 4.])  # returns None
        >>> spec.validate_params([-0.5, -2])
        ValueError: Non-positive variance term.
        >>> spec.validate_params([-1.5, 4.])
        ValueError: Non-stationary autoregressive polynomial.
        """
        # Note: split_params includes basic validation
        params = self.split_params(params)

        # Specific checks
        if self.enforce_stationarity:
            if self.k_ar_params:
                ar_poly = np.r_[1, -params["ar_params"]]
                if not is_invertible(ar_poly):
                    raise ValueError("Non-stationary autoregressive"
                                     " polynomial.")
            if self.k_seasonal_ar_params:
                seasonal_ar_poly = np.r_[1, -params["seasonal_ar_params"]]
                if not is_invertible(seasonal_ar_poly):
                    raise ValueError("Non-stationary seasonal autoregressive"
                                     " polynomial.")

        if self.enforce_invertibility:
            if self.k_ma_params:
                ma_poly = np.r_[1, params["ma_params"]]
                if not is_invertible(ma_poly):
                    raise ValueError("Non-invertible moving average"
                                     " polynomial.")
            if self.k_seasonal_ma_params:
                seasonal_ma_poly = np.r_[1, params["seasonal_ma_params"]]
                if not is_invertible(seasonal_ma_poly):
                    raise ValueError("Non-invertible seasonal moving average"
                                     " polynomial.")

        if not self.concentrate_scale:
            if params["sigma2"] <= 0:
                raise ValueError("Non-positive variance term.")

    def constrain_params(self, unconstrained):
        """
        Constrain parameter values to be valid through transformations

        Parameters
        ----------
        unconstrained : array_like
            Array of model unconstrained parameters.

        Returns
        -------
        constrained : ndarray
            Array of model parameters transformed to produce a valid model.

        Notes
        -----
        This is usually only used when performing numerical minimization
        of the log-likelihood function. This function is necessary because
        the minimizers consider values over the entire real space, while
        SARIMAX models require parameters in subspaces (for example positive
        variances).

        Examples
        --------
        >>> spec = SARIMAXSpecification(ar_order=1, enforce_stationarity=True)
        >>> spec.constrain_params([10, -2])
        array([-0.99504,  4.     ])
        """
        unconstrained = self.split_params(unconstrained)
        params = {}

        if self.k_exog_params:
            params["exog_params"] = unconstrained["exog_params"]
        if self.k_ar_params:
            if self.enforce_stationarity:
                params["ar_params"] = constrain(unconstrained["ar_params"])
            else:
                params["ar_params"] = unconstrained["ar_params"]
        if self.k_ma_params:
            if self.enforce_invertibility:
                params["ma_params"] = -constrain(unconstrained["ma_params"])
            else:
                params["ma_params"] = unconstrained["ma_params"]
        if self.k_seasonal_ar_params:
            if self.enforce_stationarity:
                params["seasonal_ar_params"] = (
                    constrain(unconstrained["seasonal_ar_params"]))
            else:
                params["seasonal_ar_params"] = (
                    unconstrained["seasonal_ar_params"])
        if self.k_seasonal_ma_params:
            if self.enforce_invertibility:
                params["seasonal_ma_params"] = (
                    -constrain(unconstrained["seasonal_ma_params"]))
            else:
                params["seasonal_ma_params"] = (
                    unconstrained["seasonal_ma_params"])
        if not self.concentrate_scale:
            params["sigma2"] = unconstrained["sigma2"]**2

        return self.join_params(**params)

    def unconstrain_params(self, constrained):
        """
        Reverse transformations used to constrain parameter values to be valid

        Parameters
        ----------
        constrained : array_like
            Array of model parameters.

        Returns
        -------
        unconstrained : ndarray
            Array of parameters with constraining transformations reversed.

        Notes
        -----
        This is usually only used when performing numerical minimization
        of the log-likelihood function. This function is the (approximate)
        inverse of `constrain_params`.

        Examples
        --------
        >>> spec = SARIMAXSpecification(ar_order=1, enforce_stationarity=True)
        >>> spec.unconstrain_params([-0.5, 4.])
        array([0.57735, 2.     ])
        """
        constrained = self.split_params(constrained)
        params = {}

        if self.k_exog_params:
            params["exog_params"] = constrained["exog_params"]
        if self.k_ar_params:
            if self.enforce_stationarity:
                params["ar_params"] = unconstrain(constrained["ar_params"])
            else:
                params["ar_params"] = constrained["ar_params"]
        if self.k_ma_params:
            if self.enforce_invertibility:
                params["ma_params"] = unconstrain(-constrained["ma_params"])
            else:
                params["ma_params"] = constrained["ma_params"]
        if self.k_seasonal_ar_params:
            if self.enforce_stationarity:
                params["seasonal_ar_params"] = (
                    unconstrain(constrained["seasonal_ar_params"]))
            else:
                params["seasonal_ar_params"] = (
                    constrained["seasonal_ar_params"])
        if self.k_seasonal_ma_params:
            if self.enforce_invertibility:
                params["seasonal_ma_params"] = (
                    unconstrain(-constrained["seasonal_ma_params"]))
            else:
                params["seasonal_ma_params"] = (
                    constrained["seasonal_ma_params"])
        if not self.concentrate_scale:
            params["sigma2"] = constrained["sigma2"]**0.5

        return self.join_params(**params)

    def construct_trend_data(self, nobs, offset=1):
        """
        Construct the trend data array implied by the trend specification

        Parameters
        ----------
        nobs : int
            Number of observations for which to construct trend data.
        offset : int, optional
            The offset at which to start time trend values. Default is 1,
            so that if the specification includes a linear trend, the
            trend values are 1, 2, ..., nobs.

        Returns
        -------
        trend_data : ndarray or None
            Array shaped ``(nobs, k_trend)`` containing the trend
            regressors implied by `trend_poly`, or None if the
            specification does not include a trend component.
        """
        if self.trend_order is None:
            trend_data = None
        else:
            trend_data = prepare_trend_data(
                self.trend_poly, int(np.sum(self.trend_poly)), nobs, offset)

        return trend_data

    def construct_trend_names(self):
        """
        Construct names for the trend terms included in the specification

        Returns
        -------
        names : list of str
            Names of the included trend terms, using 'const' for a
            constant term, 'drift' for a linear trend, and 'trend.<i>'
            for a higher order term of degree `i`.
        """
        names = []
        for i in self.trend_terms:
            if i == 0:
                names.append("const")
            elif i == 1:
                names.append("drift")
            else:
                names.append(f"trend.{i:d}")
        return names

    def validate_fixed_params(self, fixed_params, allow_fixed_sigma2=True):
        """
        Validate fixed parameter names and values.

        Parameters
        ----------
        fixed_params : dict
            Dictionary with names of fixed parameters as keys (e.g. 'ar.L1',
            'ma.L2'), which correspond to `SARIMAXSpecification.param_names`.
            Dictionary values are the values of the associated fixed
            parameters.
        allow_fixed_sigma2 : bool, optional
            Whether to allow 'sigma2' as one of the fixed parameters, which
            is valid for select estimation algorithms (e.g. statespace,
            innovation MLE). This parameter only takes effect when `sigma2`
            is indeed a model parameter, and will be superceded when
            `concentrate_scale=True`.

        Raises
        ------
        ValueError
            If `fixed_params` has an unexpected type, or includes invalid param
            names or values.

        Notes
        -----
        Checks that 1) the parameter values are valid (e.g. not NaN or Inf),
        2) the parameter names are a subset of parameters that can be fixed.
        Use `validate_params` for validation on parameter values against
        invertibility and stationarity contraints.

        Examples
        --------
        >>> spec = SARIMAXSpecification(ar_order=1)
        >>> spec.validate_params({"ar.L1": 1})
        # valid
        >>> spec.validate_params({"ar.L2": 1})
        ValueError: Invalid fixed parameter(s): ['ar.L2'].
        >>> spec.validate_params({"sigma2": 1}, allow_fixed_sigma2=True)
        # valid
        >>> spec.validate_params({"sigma2": 1}, allow_fixed_sigma2=False)
        ValueError: Invalid fixed parameter(s): ['sigma2'].
        >>> spec.validate_params({"ar.L1": np.nan})
        ValueError: Parameters vector for fixed parameters includes NaN or
        Inf values.
        """
        # 1. validate type
        if not isinstance(fixed_params, dict):
            raise ValueError(
                'Invalid `fixed_params` argument: must be a dictionary.'
            )

        if len(fixed_params) == 0:
            return

        # 2. validate names
        fixed_param_names = set(fixed_params.keys())
        valid_param_names = set(self.param_names)

        if 'sigma2' not in self.param_names or not allow_fixed_sigma2:
            valid_param_names = valid_param_names - {'sigma2'}

        invalid_param_names = fixed_param_names - valid_param_names

        if len(invalid_param_names) > 0:
            sorted_invalid_param_names = sorted(list(invalid_param_names))
            sorted_valid_param_names = sorted(list(valid_param_names))
            raise ValueError(
                f"Invalid fixed parameter(s): {sorted_invalid_param_names}."
                f" Please select among {sorted_valid_param_names}."
            )

        # 3. validate values
        validate_basic(
            list(fixed_params.values()), len(fixed_params),
            allow_infnan=False, title='fixed parameters'
        )
        if 'sigma2' in fixed_params and fixed_params['sigma2'] < 0:
            raise ValueError(
                "Fixed value for parameter 'sigma2' cannot be negative."
            )

    def split_fixed_params(self, fixed_params):
        """
        Split fixed parameter dictionary by type.

        Parameters
        ----------
        fixed_params : dict
            Dictionary with names of fixed parameters as keys (e.g. 'ar.L1',
            'ma.L2'), which correspond to `SARIMAXSpecification.param_names`.
            Dictionary values are the values of the associated fixed
            parameters.

        Returns
        -------
        split_fixed_params : dict
            Dictionary with keys 'exog_params', 'ar_params', 'ma_params',
            'seasonal_ar_params', 'seasonal_ma_params', and (unless
            `concentrate_scale=True`) 'sigma2'. Values are, excpet for
            'sigma2', arrays of fixed parameters associated with the key,
            based on the `fixed_params` argument. The value associated with
            key 'sigma2', if present, is either a single parameter value or
            None (if not fixed).
        split_is_fixed_param : dict
            Dictionary with keys 'exog_params', 'ar_params', 'ma_params',
            'seasonal_ar_params', and 'seasonal_ma_params', and (unless
            `concentrate_scale=True`) 'sigma2'. Values are, excpet for
            'sigma2', boolean arrays indicating whether the corresponding
            parameters of that type are fixed. The value associated with key
            'sigma2', if present, is a bool. Returned when
            `return_is_fixed_bool=True`.

        Examples
        --------
        >>> spec = SARIMAXSpecification(ar_order=1, ma_order=2)
        >>> spec.split_fixed_params({'ar.L1': 1, 'ma.L2': 1})
        ({'exog_params': array([], dtype=float64),
          'ar_params': array([1.], dtype=float64),
          'ma_params': array([2.], dtype=float64),
          'seasonal_ar_params': array([], dtype=float64),
          'seasonal_ma_params': array([], dtype=float64),
          'sigma2': None},
         {'exog_params': array([], dtype=bool),
          'ar_params': array([True], dtype=bool),
          'ma_params': array([False,  True], dtype=bool),
          'seasonal_ar_params': array([], dtype=bool),
          'seasonal_ma_params': array([], dtype=bool)
          'sigma2': False})
        >>> spec = SARIMAXSpecification(ar_order=3, concentrate_scale=True)
        >>> spec.split_fixed_params({'ar.L1': 1})
        ({'exog_params': array([], dtype=float64),
          'ar_params': array([1.], dtype=float64),
          'ma_params': array([], dtype=float64),
          'seasonal_ar_params': array([], dtype=float64),
          'seasonal_ma_params': array([], dtype=float64)},
         {'exog_params': array([], dtype=bool),
          'ar_params': array([True, False, False], dtype=bool),
          'ma_params': array([], dtype=bool),
          'seasonal_ar_params': array([], dtype=bool),
          'seasonal_ma_params': array([], dtype=bool)})
        """
        # build dictionaries
        is_fixed_param = [
            param_name in fixed_params
            for param_name in self.param_names
        ]
        split_is_fixed_param = {
            name: val.astype(bool)
            for name, val in self.split_params(is_fixed_param).items()
            if name != 'sigma2'
        }

        dense_fixed_params = [
            fixed_params.get(param_name, np.nan)
            for param_name in self.param_names
        ]
        split_dense_fixed_params = {
            name: val for name, val
            in self.split_params(dense_fixed_params, allow_infnan=True).items()
            if name != 'sigma2'
        }

        # keep only the fixed values
        split_fixed_params = {
            name: val[split_is_fixed_param[name]] for name, val
            in split_dense_fixed_params.items()
        }

        # handle sigma2 separately
        if 'sigma2' in self.param_names:
            split_is_fixed_param['sigma2'] = 'sigma2' in fixed_params
            split_fixed_params['sigma2'] = fixed_params.get('sigma2', None)

        return split_fixed_params, split_is_fixed_param

    def __repr__(self):
        """Represent SARIMAXSpecification object as a string"""
        components = []
        if self.endog is not None:
            components.append(f"endog={self._model.endog_names}")
        if self.k_exog_params:
            components.append(f"exog={self.exog_names}")
        components.append(f"order={self.order!s}")
        if self.seasonal_periods > 0:
            components.append(f"seasonal_order={self.seasonal_order!s}")
        if self.enforce_stationarity is not None:
            components.append(f"enforce_stationarity={self.enforce_stationarity}")
        if self.enforce_invertibility is not None:
            components.append(f"enforce_invertibility={self.enforce_invertibility}")
        if self.concentrate_scale is not None:
            components.append(f"concentrate_scale={self.concentrate_scale}")
        return "SARIMAXSpecification({})".format(", ".join(components))
