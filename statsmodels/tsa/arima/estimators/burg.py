"""
Burg's method for estimating AR(p) model parameters

Author: Chad Fulton
License: BSD-3
"""
import numpy as np

from statsmodels.regression import linear_model
from statsmodels.tools._validation.validation import _check_complex
from statsmodels.tools.tools import Bunch
from statsmodels.tsa.arima.estimators._base import ARMAEstimationResult
from statsmodels.tsa.arima.params import SARIMAXParams
from statsmodels.tsa.arima.specification import SARIMAXSpecification


def burg(endog, ar_order=0, demean=True):
    """
    Estimate AR parameters using Burg technique

    Parameters
    ----------
    endog : array_like
        Input time series array, assumed to be stationary.
    ar_order : int, optional
        Autoregressive order. Default is 0.
    demean : bool, optional
        Whether to estimate and remove the mean from the process prior to
        fitting the autoregressive coefficients.

    Returns
    -------
    ARMAEstimationResult
        A result object with fields:

        parameters : SARIMAXParams object
            Contains the parameter estimates from the final iteration.
        other_results : Bunch
            Includes one component, `spec`, which is the
            `SARIMAXSpecification` instance corresponding to the input
            arguments.

    Notes
    -----
    The primary reference is [1]_, section 5.1.2.

    This procedure assumes that the series is stationary.

    This function is a light wrapper around `statsmodels.linear_model.burg`.

    .. versionchanged:: 0.16.0

       Complex ``endog`` with a nonzero imaginary part is deprecated and gives a
       ``FutureWarning``. It will raise a ``TypeError`` after statsmodels 0.18 is
       released.

    References
    ----------
    .. [1] Brockwell, Peter J., and Richard A. Davis. 2016.
       Introduction to Time Series and Forecasting. Springer.
    """
    endog = _check_complex(endog, "endog")
    spec = SARIMAXSpecification(endog, ar_order=ar_order)
    endog = spec.endog

    # Workaround for statsmodels.tsa.stattools.pacf_burg which does not work
    # on integer input
    # TODO: remove when possible
    if np.issubdtype(endog.dtype, np.dtype(int)):
        endog = endog * 1.0

    if not spec.is_ar_consecutive:
        raise ValueError("Burg estimation unavailable for models with"
                         " seasonal or otherwise non-consecutive AR orders.")

    p = SARIMAXParams(spec=spec)

    if ar_order == 0:
        p.sigma2 = np.var(endog)
    else:
        p.ar_params, p.sigma2 = linear_model.burg(endog, order=ar_order,
                                                  demean=demean)

        # Construct other results
    other_results = Bunch({
        "spec": spec,
    })

    return ARMAEstimationResult(p, other_results)
