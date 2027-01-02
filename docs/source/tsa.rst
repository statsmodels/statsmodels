.. module:: statsmodels.tsa
   :synopsis: Time-series analysis

.. currentmodule:: statsmodels.tsa


.. _tsa:


Time Series analysis :mod:`tsa`
===============================

:mod:`statsmodels.tsa` contains model classes and functions that are useful
for time series analysis. Basic models include univariate autoregressive models (AR),
vector autoregressive models (VAR) and univariate autoregressive moving average models
(ARMA). Non-linear models include Markov switching dynamic regression and
autoregression. It also includes descriptive statistics for time series, for example autocorrelation, partial
autocorrelation function and periodogram, as well as the corresponding theoretical properties
of ARMA or related processes. It also includes methods to work with autoregressive and
moving average lag-polynomials.
Additionally, related statistical tests and some useful helper functions are available.

Estimation is either done by exact Maximum Likelihood (using the Kalman filter or the
innovations algorithm), by conditional Maximum Likelihood or least-squares (using
regressions, for example in AutoReg), or by other regression-based and moment-based
estimators such as Hannan-Rissanen and Yule-Walker.

Most of the main classes and functions can be imported from ``statsmodels.tsa.api``,
which is also available as ``sm.tsa`` after ``import statsmodels.api as sm``. Others
have to be imported from the corresponding module. The module structure within
statsmodels.tsa is

- stattools : empirical properties and tests, acf, pacf, granger-causality,
  adf unit root test, kpss test, bds test, ljung-box test and others.
- ar_model : univariate autoregressive process, estimation with conditional
  maximum likelihood (OLS)
- arima.model : univariate ARIMA process, estimation with alternative methods
- statespace : Comprehensive statespace model specification and estimation. See
  the :ref:`statespace documentation <statespace>`.
- vector_ar, var : vector autoregressive process (VAR) and vector error correction
  models, estimation, impulse response analysis, forecast error variance decompositions,
  and data visualization tools. See the :ref:`vector_ar documentation <var>`.
- arma_process : properties of arma processes with given parameters, this
  includes tools to convert between ARMA, MA and AR representation as well as
  acf, pacf, spectral density, impulse response function and similar
- tsatools : additional helper functions, to create arrays of lagged variables,
  construct regressors for trend, detrend and similar.
- filters : helper function for filtering time series
- regime_switching : Markov switching dynamic regression and autoregression models

Some additional functions that are also useful for time series analysis are in
other parts of statsmodels, for example additional statistical tests.

Some related functions are also available in matplotlib, nitime, and
scikits.talkbox. Those functions are designed more for the use in signal
processing where longer time series are available and work more often in the
frequency domain.


.. currentmodule:: statsmodels.tsa


Descriptive Statistics and Tests
""""""""""""""""""""""""""""""""

.. autosummary::
   :toctree: generated/

   stattools.acovf
   stattools.acf
   stattools.AcfResult
   stattools.pacf
   stattools.PacfResult
   stattools.pacf_yw
   stattools.pacf_ols
   stattools.pacf_burg
   stattools.PacfBurgResult
   stattools.ccovf
   stattools.ccf
   stattools.CcfResult
   stattools.pccf
   stattools.PccfResult
   stattools.adfuller
   stattools.ADFullerResult
   stattools.kpss
   stattools.KPSSResult
   stattools.leybourne
   stattools.log_t_test
   stattools.LogTResult
   stattools.range_unit_root_test
   stattools.RURResult
   stattools.zivot_andrews
   stattools.coint
   stattools.CointResult
   stattools.bds
   stattools.block_jackknife
   stattools.JackknifeResult
   stattools.q_stat
   stattools.QStatResult
   stattools.breakvar_heteroskedasticity_test
   stattools.BreakvarHeteroskedasticityResult
   stattools.grangercausalitytests
   stattools.levinson_durbin
   stattools.LevinsonDurbinResult
   stattools.innovations_algo
   stattools.innovations_filter
   stattools.levinson_durbin_pacf
   stattools.LevinsonDurbinPacfResult
   stattools.arma_order_select_ic
   x13.x13_arima_select_order
   x13.x13_arima_analysis

Estimation
""""""""""

The following are the main estimation classes, which can be accessed through
statsmodels.tsa.api and their result classes

Univariate Autoregressive Processes (AR)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The basic autoregressive model in Statsmodels is:

.. currentmodule:: statsmodels.tsa

.. autosummary::
   :toctree: generated/

   ar_model.AutoReg
   ar_model.AutoRegResults
   ar_model.ar_select_order
   ar_model.InformationCriteria

The `ar_model.AutoReg` model estimates parameters using conditional MLE (OLS),
and supports exogenous regressors (an AR-X model) and seasonal effects.

AR-X and related models can also be fitted with the `arima.ARIMA` class and the
`SARIMAX` class (using full MLE via the Kalman Filter).

See the notebook `Autoregressions
<examples/notebooks/generated/autoregressions.ipynb>`_ for an overview.


Autoregressive Moving-Average Processes (ARMA) and Kalman Filter
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Basic ARIMA model and results classes are as follows:

.. currentmodule:: statsmodels.tsa

.. autosummary::
   :toctree: generated/

   arima.model.ARIMA
   arima.model.ARIMAResults

This model allows estimating parameters by various methods, selected with the
``method`` argument of ``fit``: full MLE via the Kalman filter
(``"statespace"``, the default), full MLE via the innovations algorithm
(``"innovations_mle"``), the regression-based Hannan-Rissanen method
(``"hannan_rissanen"``), and the Yule-Walker (``"yule_walker"``), Burg
(``"burg"``) and innovations algorithm (``"innovations"``) estimators. Not
every method is available for every specification. Regression effects of
exogenous variables are estimated by GLS unless ``method="statespace"``. It is
a special case of the `SARIMAX` model, and it includes a large
number of inherited features from the :ref:`state space <statespace>` models
(including prediction / forecasting, residual diagnostics, simulation and
impulse responses, etc.).

See the notebooks `ARMA: Sunspots Data
<examples/notebooks/generated/tsa_arma_0.ipynb>`_ and
`ARMA: Artificial Data <examples/notebooks/generated/tsa_arma_1.ipynb>`_
for an overview.

The innovations algorithm provides a way to compute the likelihood, score, and
related quantities for a given ARMA process without constructing a full state
space representation; it is used internally by the ``"innovations_mle"``
estimator and by the GLS estimation of regression effects.

.. currentmodule:: statsmodels.tsa.innovations

.. autosummary::
   :toctree: generated/

   arma_innovations.arma_innovations
   arma_innovations.arma_loglike
   arma_innovations.arma_loglikeobs
   arma_innovations.arma_score
   arma_innovations.arma_scoreobs


Exponential Smoothing
~~~~~~~~~~~~~~~~~~~~~

Linear and non-linear exponential smoothing models are available:

.. currentmodule:: statsmodels.tsa.holtwinters

.. autosummary::
   :toctree: generated/

   ExponentialSmoothing
   SimpleExpSmoothing
   Holt
   HoltWintersResults

Separately, linear and non-linear exponential smoothing models have also been
implemented based on the "innovations" state space approach. In addition to the
usual support for parameter fitting, in-sample prediction, and out-of-sample
forecasting, these models also support prediction intervals, simulation, and
more.

.. currentmodule:: statsmodels.tsa

.. autosummary::
   :toctree: generated/

   exponential_smoothing.ets.ETSModel
   exponential_smoothing.ets.ETSResults

Finally, linear exponential smoothing models have also been separately
implemented as a special case of the general state space framework (this is
separate from the "innovations" state space approach described above). Although
this approach does not allow for the non-linear (multiplicative) exponential
smoothing models, it includes all features of :ref:`state space <statespace>`
models (including prediction / forecasting, residual diagnostics, simulation
and impulse responses, etc.).

.. currentmodule:: statsmodels.tsa

.. autosummary::
   :toctree: generated/

   statespace.exponential_smoothing.ExponentialSmoothing
   statespace.exponential_smoothing.ExponentialSmoothingResults

See the notebook `Exponential Smoothing
<examples/notebooks/generated/exponential_smoothing.ipynb>`_
for an overview.

ARMA Process
""""""""""""

The following are tools to work with the theoretical properties of an ARMA
process for given lag-polynomials.

.. autosummary::
   :toctree: generated/

   arima_process.ArmaProcess
   arima_process.ar2arma
   arima_process.arma2ar
   arima_process.arma2ma
   arima_process.arma_acf
   arima_process.arma_acovf
   arima_process.arma_generate_sample
   arima_process.arma_impulse_response
   arima_process.arma_pacf
   arima_process.arma_periodogram
   arima_process.deconvolve
   arima_process.index2lpol
   arima_process.lpol2index
   arima_process.lpol_fiar
   arima_process.lpol_fima
   arima_process.lpol_sdiff

.. currentmodule:: statsmodels.tsa

Autoregressive Distributed Lag (ARDL) Models
""""""""""""""""""""""""""""""""""""""""""""
Autoregressive Distributed Lag models span the space between
autoregressive models (:class:`~statsmodels.tsa.ar_model.AutoReg`)
and vector autoregressive models (:class:`~statsmodels.tsa.vector_ar.VAR`).

.. currentmodule:: statsmodels.tsa

.. autosummary::
   :toctree: generated/

   ardl.ARDL
   ardl.ARDLResults
   ardl.ardl_select_order
   ardl.ARDLOrderSelectionResults

The `ardl.ARDL` model estimates parameters using conditional MLE (OLS)
and allows for both simple deterministic terms (trends and seasonal
dummies) as well as complex deterministics using a
:class:`~statsmodels.tsa.deterministic.DeterministicProcess`.

AR-X and related models can also be fitted with
:class:`~statsmodels.tsa.statespace.sarimax.SARIMAX` class (using full MLE via
the Kalman Filter).

See the notebook `Autoregressive Distributed Lag Models
<examples/notebooks/generated/autoregressive_distributed_lag.ipynb>`_
for an overview.

Error Correction Models (ECM)
"""""""""""""""""""""""""""""
Error correction models are reparameterizations of ARDL models that
regress the difference of the endogenous variable on the lagged levels
of the endogenous and exogenous variables and, optionally, lagged
differences of the endogenous variable and current and lagged differences
of the exogenous variables.

.. currentmodule:: statsmodels.tsa

.. autosummary::
   :toctree: generated/

   ardl.UECM
   ardl.UECMResults
   ardl.BoundsTestResult


Statespace Models
"""""""""""""""""
See the :ref:`statespace documentation <statespace>`.


Vector ARs and Vector Error Correction Models
"""""""""""""""""""""""""""""""""""""""""""""
See the :ref:`vector_ar documentation. <var>`

Regime switching models
"""""""""""""""""""""""

.. currentmodule:: statsmodels.tsa.regime_switching.markov_regression
.. autosummary::
   :toctree: generated/

   MarkovRegression

.. currentmodule:: statsmodels.tsa.regime_switching.markov_autoregression
.. autosummary::
   :toctree: generated/

   MarkovAutoregression

See the notebooks `Markov switching dynamic regression
<examples/notebooks/generated/markov_regression.ipynb>`_ and
`Markov switching autoregression
<examples/notebooks/generated/markov_autoregression.ipynb>`_
for an overview.

Time Series Filters
"""""""""""""""""""

.. currentmodule:: statsmodels.tsa.filters.bk_filter
.. autosummary::
   :toctree: generated/

   bkfilter

.. currentmodule:: statsmodels.tsa.filters.hp_filter
.. autosummary::
   :toctree: generated/

   hpfilter

.. currentmodule:: statsmodels.tsa.filters.cf_filter
.. autosummary::
   :toctree: generated/

   cffilter

.. currentmodule:: statsmodels.tsa.filters.hamilton_filter
.. autosummary::
   :toctree: generated/

   hamilton_filter


.. currentmodule:: statsmodels.tsa.filters.filtertools
.. autosummary::
   :toctree: generated/

   CycleTrendResult
   convolution_filter
   recursive_filter
   miso_lfilter
   fftconvolve3
   fftconvolveinv


.. currentmodule:: statsmodels.tsa.seasonal
.. autosummary::
   :toctree: generated/

   seasonal_decompose
   STL
   MSTL
   DecomposeResult
   
See the notebook `Time Series Filters
<examples/notebooks/generated/tsa_filters.ipynb>`_ for an overview.

TSA Tools
"""""""""

.. currentmodule:: statsmodels.tsa.tsatools

.. autosummary::
   :toctree: generated/

   add_lag
   add_trend
   detrend
   lagmat
   LagmatResult
   lagmat2ds

VARMA Process
"""""""""""""

.. currentmodule:: statsmodels.tsa.varma_process
.. autosummary::
   :toctree: generated/

   VarmaPoly

Interpolation
"""""""""""""

.. currentmodule:: statsmodels.tsa.interp.denton
.. autosummary::
   :toctree: generated/

   dentonm


Deterministic Processes
"""""""""""""""""""""""

Deterministic processes simplify creating deterministic sequences with time
trend or seasonal patterns. They also provide methods to simplify generating
deterministic terms for out-of-sample forecasting. A
:class:`~statsmodels.tsa.deterministic.DeterministicProcess` can be directly
used with :class:`~statsmodels.tsa.ar_model.AutoReg` to construct complex
deterministic dynamics and to forecast without constructing exogenous trends.

.. currentmodule:: statsmodels.tsa.deterministic
.. autosummary::
   :toctree: generated/

   DeterministicProcess
   TimeTrend
   Seasonality
   Fourier
   CalendarTimeTrend
   CalendarSeasonality
   CalendarFourier
   DeterministicTerm
   CalendarDeterministicTerm
   FourierDeterministicTerm
   TimeTrendDeterministicTerm

Users who wish to write custom deterministic terms must use subclass
:class:`~statsmodels.tsa.deterministic.DeterministicTerm`.
   
See the notebook `Deterministic Terms in Time Series Models
<examples/notebooks/generated/deterministics.ipynb>`_ for an overview.

Forecasting Models
""""""""""""""""""
.. module:: statsmodels.tsa.forecasting
   :synopsis: Models designed for forecasting

.. currentmodule:: statsmodels.tsa.forecasting

The Theta Model
~~~~~~~~~~~~~~~
The Theta model is a simple forecasting method that combines a linear time
trend with a Simple Exponential Smoother (Assimakopoulos & Nikolopoulos).
An estimator for the parameters of the Theta model and methods to forecast
are available in:

.. module:: statsmodels.tsa.forecasting.theta
   :synopsis: Models designed for forecasting

.. currentmodule:: statsmodels.tsa.forecasting.theta

.. autosummary::
   :toctree: generated/

   ThetaModel
   ThetaModelResults

Forecasting after STL Decomposition
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
:class:`statsmodels.tsa.seasonal.STL` is commonly used to remove seasonal
components from a time series. The deseasonalized time series can then
be modeled using a any non-seasonal model, and forecasts are constructed
by adding the forecast from the non-seasonal model to the estimates of
the seasonal component from the final full-cycle which are forecast using
a random-walk model.

.. module:: statsmodels.tsa.forecasting.stl
   :synopsis: Models designed for forecasting

.. currentmodule:: statsmodels.tsa.forecasting.stl

.. autosummary::
   :toctree: generated/

   STLForecast
   STLForecastResults

See the notebook `Seasonal Decomposition
<examples/notebooks/generated/stl_decomposition.ipynb>`_ for an overview.

Prediction Results
""""""""""""""""""
Most forecasting methods support a ``get_prediction`` method that return
a ``PredictionResults`` object that contains both the prediction, its
variance and can construct a prediction interval.

Results Class
~~~~~~~~~~~~~

.. module:: statsmodels.tsa.base.prediction
   :synopsis: Shared objects for predictive methods

.. currentmodule:: statsmodels.tsa.base.prediction

.. autosummary::
   :toctree: generated/

   PredictionResults



.. _tsa-prediction-methods:

Which prediction method to use
""""""""""""""""""""""""""""""

The results of most time series models have some of four methods:

=================== ============================== ===========================
Method              Periods                        Returns
=================== ============================== ===========================
``forecast``        after the end of the sample    point forecasts
``predict``         in and after the sample        point predictions
``get_forecast``    after the end of the sample    standard errors, intervals
``get_prediction``  in and after the sample        standard errors, intervals
=================== ============================== ===========================

The state space models (ARIMA, SARIMAX, UnobservedComponents, VARMAX,
DynamicFactor) have all four. AutoReg, ARDL and ETSModel have no
``get_forecast``: use ``get_prediction`` with ``start`` and ``end`` after the
sample. The Holt-Winters :class:`~statsmodels.tsa.holtwinters.ExponentialSmoothing`
results have only ``forecast`` and ``predict``.

Inside the sample, ``predict`` gives one step ahead predictions by default;
``dynamic=`` of the state space models and of AutoReg and ARDL uses earlier
predictions instead of observed values from a given date. The intervals are
conditional on the estimated parameters: the uncertainty of the parameters is
not included. A model with ``exog`` needs the future values of the regressors,
passed as ``exog=``, to predict after the end of the sample.

.. code-block:: python

    import pandas as pd
    import statsmodels.api as sm
    from statsmodels.tsa.statespace.sarimax import SARIMAX

    data = sm.datasets.macrodata.load_pandas().data
    data.index = pd.period_range("1959Q1", "2009Q3", freq="Q")
    res = SARIMAX(data["infl"], order=(2, 0, 0), trend="c").fit(disp=False)

    # point forecasts
    print(res.forecast(2))
    # in-sample and out-of-sample point predictions
    print(res.predict(start="2009Q2", end="2010Q1"))
    # the same with standard errors and intervals
    print(res.get_forecast(2).summary_frame(alpha=0.05))
    print(res.get_prediction(start="2009Q2", end="2010Q1").summary_frame())


.. _tsa-new-data:

Using estimated parameters with new data
""""""""""""""""""""""""""""""""""""""""

Parameters that were estimated on one sample can be used to filter or forecast
a longer or a different sample, without estimating them again. This is also
the way to evaluate a model out of sample, or to update forecasts when new
observations arrive.

============================================= ==================================
Model                                         Method
============================================= ==================================
ARIMA, SARIMAX, UnobservedComponents,         ``res.append``, ``res.extend``,
VARMAX, DynamicFactor                         ``res.apply``
AutoReg, ARDL                                 ``res.append``, ``res.apply``
ETSModel                                      ``smooth`` of a new model
ExponentialSmoothing (Holt-Winters)           a new model with known initial
                                              states and fixed parameters
VAR                                           ``res.forecast`` of the last
                                              ``res.k_ar`` observations
ThetaModel                                    not available
MarkovRegression, MarkovAutoregression        ``smooth`` of a new model, for
                                              in-sample results only
============================================= ==================================

``append`` returns results for the training sample followed by the new
observations, ``extend`` for the new observations only, and ``apply`` for any
other sample. See :ref:`statespace` for the details of the state space models.
Out-of-sample forecasts of the Markov switching models are not implemented.

.. code-block:: python

    import numpy as np
    import pandas as pd
    import statsmodels.api as sm
    from statsmodels.tsa.api import ARIMA, VAR, AutoReg, ExponentialSmoothing
    from statsmodels.tsa.exponential_smoothing.ets import ETSModel

    data = sm.datasets.macrodata.load_pandas().data
    data.index = pd.period_range("1959Q1", "2009Q3", freq="Q")
    infl = data["infl"]
    train, new = infl[:"2004Q4"], infl["2005Q1":]

    # ARIMA, SARIMAX, UnobservedComponents, VARMAX, DynamicFactor
    res = ARIMA(train, order=(2, 0, 0)).fit()
    updated = res.append(new)  # the new values follow the training sample
    print(updated.forecast(2))
    print(updated.predict(start="2005Q1", end="2005Q4"))  # one step ahead
    other = res.apply(infl["1980Q1":"1989Q4"])  # any other sample
    print(other.forecast(2))

    # AutoReg and ARDL
    ar = AutoReg(train, 2).fit()
    print(ar.append(new).forecast(2))
    print(ar.apply(infl["1980Q1":"1989Q4"]).forecast(2))

    # ETSModel: use the estimated parameters in a model of the new data
    ets = ETSModel(train, error="add").fit(disp=False, param_index="names")
    ets_new = ETSModel(infl, error="add").smooth(ets.params, param_index="names")
    print(ets_new.forecast(2))

    # Holt-Winters: fix the parameters and the initial states
    hw = ExponentialSmoothing(
        train, trend="add", initialization_method="estimated"
    ).fit()
    par = hw.params
    hw_new = ExponentialSmoothing(
        infl,
        trend="add",
        initialization_method="known",
        initial_level=par["initial_level"],
        initial_trend=par["initial_trend"],
    ).fit(
        smoothing_level=par["smoothing_level"],
        smoothing_trend=par["smoothing_trend"],
        optimized=False,
    )
    print(hw_new.forecast(2))

    # VAR: forecast from the last k_ar observations
    growth = np.log(data[["realgdp", "realcons"]]).diff().dropna()
    var = VAR(growth[:"2004Q4"]).fit(2)
    latest = growth.to_numpy()[-var.k_ar :]
    print(var.forecast(latest, steps=2))
    point, lower, upper = var.forecast_interval(latest, steps=2)
    print(lower)


.. _tsa-seasonality:

Modeling seasonality
""""""""""""""""""""

Which approach fits depends on the length of the period and on whether the
seasonal pattern changes over time.

- Short periods, such as 4, 7 or 12: seasonal terms in
  :class:`~statsmodels.tsa.statespace.sarimax.SARIMAX` (``seasonal_order``),
  seasonal exponential smoothing, or ``seasonal=True`` in AutoReg.
- Long, non-integer or several periods, for example daily data with weekly and
  yearly patterns: Fourier terms as regressors, built with
  :class:`~statsmodels.tsa.deterministic.DeterministicProcess`, or the
  ``freq_seasonal`` components of
  :class:`~statsmodels.tsa.statespace.structural.UnobservedComponents`.
  A seasonal SARIMA with a long period is impractical: the state vector grows
  with the period (366 states for a period of 365).
- Decomposition: :class:`~statsmodels.tsa.seasonal.STL`, or
  :class:`~statsmodels.tsa.seasonal.MSTL` for several periods, and
  :class:`~statsmodels.tsa.forecasting.stl.STLForecast` to forecast with a
  non-seasonal model of the deseasonalized series.

.. code-block:: python

    import numpy as np
    import pandas as pd
    from statsmodels.tsa.arima.model import ARIMA
    from statsmodels.tsa.deterministic import DeterministicProcess, Fourier
    from statsmodels.tsa.seasonal import MSTL

    rng = np.random.default_rng(0)
    index = pd.date_range("2020-01-01", periods=1460, freq="D")
    t = np.arange(1460)
    y = pd.Series(
        10
        + 3 * np.sin(2 * np.pi * t / 7)
        + 5 * np.sin(2 * np.pi * t / 365.25)
        + rng.normal(size=1460),
        index=index,
    )

    # Fourier terms for both periods, and ARMA errors
    dp = DeterministicProcess(
        index,
        constant=True,
        additional_terms=[Fourier(7, 2), Fourier(365.25, 2)],
        drop=True,
    )
    res = ARIMA(y, exog=dp.in_sample(), order=(1, 0, 0), trend="n").fit()
    print(res.forecast(3, exog=dp.out_of_sample(3)))

    # decomposition into a trend and two seasonal components
    print(MSTL(y, periods=(7, 365)).fit().seasonal.head())
