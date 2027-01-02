"""Initialization methods for states of exponential smoothing models"""

import numpy as np
import pandas as pd


def _initialization_simple(endog, trend=False, seasonal=False,
                           seasonal_periods=None):
    """
    Compute simple initial values for level, trend, and seasonal components

    Parameters
    ----------
    endog : array_like
        The observed time-series process :math:`y`.
    trend : {'add', 'mul'} or None, optional
        The type of trend component. If not 'add' or 'mul', no initial
        trend value is computed. Default is False, which is treated the
        same as None.
    seasonal : {'add', 'mul'} or None, optional
        The type of seasonal component. If not 'add' or 'mul', the
        non-seasonal branch is used and no initial seasonal values are
        computed. Default is False, which is treated the same as None.
    seasonal_periods : int, optional
        The number of periods in a complete seasonal cycle. Required if
        `seasonal` is 'add' or 'mul'.

    Returns
    -------
    initial_level : float
        The initial value for the level component.
    initial_trend : float or None
        The initial value for the trend component, or None if `trend` is
        not 'add' or 'mul'.
    initial_seasonal : ndarray or None
        The initial values for the seasonal component, or None if
        `seasonal` is not 'add' or 'mul'.

    Raises
    ------
    ValueError
        If `seasonal` is 'add' or 'mul' and `endog` does not contain at
        least two full seasonal cycles.

    Notes
    -----
    See Section 7.6 of Hyndman and Athanasopoulos [1]_.

    References
    ----------
    .. [1] Hyndman, R.J., & Athanasopoulos, G. (2019) *Forecasting:
       principles and practice*, 3rd edition, OTexts: Melbourne,
       Australia. OTexts.com/fpp3. Accessed on April 19th 2020.
    """
    # See Section 7.6 of Hyndman and Athanasopoulos
    nobs = len(endog)
    initial_trend = None
    initial_seasonal = None

    # Non-seasonal
    if seasonal is None or not seasonal:
        initial_level = endog[0]
        if trend == "add":
            initial_trend = endog[1] - endog[0]
        elif trend == "mul":
            initial_trend = endog[1] / endog[0]
    # Seasonal
    else:
        if nobs < 2 * seasonal_periods:
            raise ValueError("Cannot compute initial seasonals using"
                             " heuristic method with less than two full"
                             " seasonal cycles in the data.")

        initial_level = np.mean(endog[:seasonal_periods])
        m = seasonal_periods

        if trend in ("add", "mul"):
            initial_trend = (pd.Series(endog).diff(m)[m:2 * m] / m).mean()

        if seasonal == "add":
            initial_seasonal = endog[:m] - initial_level
        else:  # "mul"
            initial_seasonal = endog[:m] / initial_level

    return initial_level, initial_trend, initial_seasonal


def _initialization_heuristic(endog, trend=False, seasonal=False,
                              seasonal_periods=None, intercept=False):
    """
    Compute heuristic initial values for level, trend, and seasonal components

    Parameters
    ----------
    endog : ndarray
        The observed time-series process :math:`y`.
    trend : {'add', 'mul'} or None, optional
        The type of trend component. If not 'add' or 'mul', no initial
        trend value is computed. Default is False, which is treated the
        same as None.
    seasonal : {'add', 'mul'} or None, optional
        The type of seasonal component. If not 'add' or 'mul', the
        non-seasonal branch is used and no initial seasonal values are
        computed. Default is False, which is treated the same as None.
    seasonal_periods : int, optional
        The number of periods in a complete seasonal cycle. Required if
        `seasonal` is 'add' or 'mul'.
    intercept : bool, optional
        If True, the level is the intercept of the line described in the
        notes, one period before its first value, and a multiplicative trend
        is relative to the intercept. Only used for the second start of
        "estimated" fits, see `_second_start_heuristic`. Default is False.

    Returns
    -------
    initial_level : float
        The initial value for the level component.
    initial_trend : float or None
        The initial value for the trend component, or None if `trend` is
        not 'add' or 'mul'.
    initial_seasonal : ndarray or None
        The initial values for the seasonal component, or None if
        `seasonal` is not 'add' or 'mul'.

    Raises
    ------
    ValueError
        If `endog` has fewer than 10 observations, or if `seasonal` is
        'add' or 'mul' and `endog` does not contain enough observations
        to compute the seasonally adjusted level.

    Notes
    -----
    See Section 2.6 of Hyndman et al. [1]_. The level and trend are those of a
    line fitted to the first 10 observations, or, with a seasonal component, to
    the first 10 values of the centered moving average, which starts
    ``seasonal_periods // 2`` periods after the first observation. A
    multiplicative trend is the ratio of the first two values of the line, and
    the level is the first value divided by the trend. If either is not
    positive, the first two values of the data or of the moving average are
    used.

    .. versionchanged:: 0.16.0

       With a seasonal component, the level was
       ``seasonal_periods // 2`` periods of the trend off, since the line was
       not placed where the moving average starts. A multiplicative trend used
       the intercept of the line as the level, which can be negative for
       positive data.

    References
    ----------
    .. [1] Hyndman, R.J., & Athanasopoulos, G. (2019) *Forecasting:
       principles and practice*, 3rd edition, OTexts: Melbourne,
       Australia. OTexts.com/fpp3. Accessed on April 19th 2020.
    """
    # See Section 2.6 of Hyndman et al.
    endog = endog.copy()
    nobs = len(endog)

    if nobs < 10:
        raise ValueError("Cannot use heuristic method with less than 10"
                         " observations.")

    # Seasonal component
    initial_seasonal = None
    if seasonal:
        # Calculate the number of full cycles to use
        if nobs < 2 * seasonal_periods:
            raise ValueError("Cannot compute initial seasonals using"
                             " heuristic method with less than two full"
                             " seasonal cycles in the data.")
        # We need at least 10 periods for the level initialization
        # and we will lose self.seasonal_periods // 2 values at the
        # beginning and end of the sample, so we need at least
        # 10 + 2 * (self.seasonal_periods // 2) values
        min_obs = 10 + 2 * (seasonal_periods // 2)
        if nobs < min_obs:
            raise ValueError("Cannot use heuristic method to compute"
                             " initial seasonal and levels with less"
                             " than 10 + 2 * (seasonal_periods // 2)"
                             " datapoints.")
        # In some datasets we may only have 2 full cycles (but this may
        # still satisfy the above restriction that we will end up with
        # 10 seasonally adjusted observations)
        k_cycles = min(5, nobs // seasonal_periods)
        # In other datasets, 3 full cycles may not be enough to end up
        # with 10 seasonally adjusted observations
        k_cycles = max(k_cycles, int(np.ceil(min_obs / seasonal_periods)))

        # Compute the moving average
        series = pd.Series(endog[:seasonal_periods * k_cycles])
        initial_trend = series.rolling(seasonal_periods, center=True).mean()
        if seasonal_periods % 2 == 0:
            initial_trend = initial_trend.shift(-1).rolling(2).mean()

        # Detrend
        if seasonal == "add":
            detrended = series - initial_trend
        else:  # "mul"
            detrended = series / initial_trend

        # Average seasonal effect
        tmp = np.zeros(k_cycles * seasonal_periods) * np.nan
        tmp[:len(detrended)] = detrended.values
        initial_seasonal = np.nanmean(
            tmp.reshape(k_cycles, seasonal_periods).T, axis=1)

        # Normalize the seasonals
        if seasonal == "add":
            initial_seasonal -= np.mean(initial_seasonal)
        else:  # "mul"
            initial_seasonal /= np.mean(initial_seasonal)

        # Replace the data with the trend
        endog = initial_trend.dropna().values

    # Trend / Level
    # The moving average that replaces seasonal data starts later than the data
    start = seasonal_periods // 2 if seasonal and not intercept else 0
    exog = np.c_[np.ones(10), np.arange(10) + 1 + start]
    endog = np.atleast_2d(endog).T
    beta = np.squeeze(np.linalg.pinv(exog).dot(endog[:10]))
    initial_level = beta[0]

    initial_trend = None
    if trend == "add":
        initial_trend = beta[1]
    elif trend == "mul" and intercept:
        initial_trend = 1 + beta[1] / beta[0]
    elif trend == "mul":
        # Use the first values of the line: its intercept can be negative
        first = beta[0] + beta[1]
        initial_trend = 1 + beta[1] / first
        initial_level = first / initial_trend
        if initial_level <= 0 or initial_trend <= 0:
            initial_trend = endog[1, 0] / endog[0, 0]
            initial_level = endog[0, 0] / initial_trend**start

    return initial_level, initial_trend, initial_seasonal


def _second_start_heuristic(endog, trend=False, seasonal=False,
                            seasonal_periods=None):
    """
    Second start values of the level and trend for "estimated" fits

    Parameters
    ----------
    endog : ndarray
        The observed time-series process :math:`y`.
    trend : {'add', 'mul'} or None, optional
        The type of trend component.
    seasonal : {'add', 'mul'} or None, optional
        The type of seasonal component.
    seasonal_periods : int, optional
        The number of periods in a complete seasonal cycle.

    Returns
    -------
    tuple of (float, float or None) or None
        The level and trend, or None if there is no second start: the values
        are those of `_initialization_heuristic`, or the series is too short
        for the heuristic.

    Notes
    -----
    The sum of squared errors of these models can have several local minima.
    The heuristic values and the intercept of the same line, which statsmodels
    used before 0.16.0, lead to the best one about equally often.
    """
    min_obs = 10 + 2 * (seasonal_periods // 2) if seasonal else 10
    if len(endog) < min_obs or not (seasonal or trend == "mul"):
        return None
    return _initialization_heuristic(
        endog, trend, seasonal, seasonal_periods, intercept=True
    )[:2]


def _data_scale(endog):
    """
    Scale in which the optimizer sees the initial states

    Parameters
    ----------
    endog : ndarray
        The data of the model.

    Returns
    -------
    float
        The standard deviation of the data around a linear trend, which is
        proportional to the units of the data and does not depend on their
        level, or 1 if the data are on a line.
    """
    time = np.arange(len(endog)) - (len(endog) - 1) / 2
    resid = endog - np.mean(endog) - time * (time @ endog / max(time @ time, 1))
    scale = np.std(resid)
    # Residuals that are zero up to rounding give no scale
    if not scale > 1e-8 * np.max(np.abs(endog)):
        return 1.0
    return scale
