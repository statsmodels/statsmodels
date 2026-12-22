import numpy as np
from numpy.testing import assert_allclose
import pytest

from statsmodels.tools.tools import add_constant
from statsmodels.tsa.arima.datasets.brockwell_davis_2002 import lake
from statsmodels.tsa.arima.estimators.statespace import statespace
from statsmodels.tsa.statespace import sarimax


def test_basic():
    endog = lake.copy()
    exog = np.arange(1, len(endog) + 1) * 1.0

    # Test default options (include_constant=True, concentrate_scale=False)
    _result = statespace(
        endog,
        exog=exog,
        order=(1, 0, 0),
        include_constant=True,
        concentrate_scale=False,
    )
    p, res = _result.parameters, _result.other_results

    mod_ss = sarimax.SARIMAX(endog, exog=add_constant(exog), order=(1, 0, 0))
    res_ss = mod_ss.filter(p.params)

    assert_allclose(res.statespace_results.llf, res_ss.llf)

    # Test include_constant=False
    _result = statespace(
        endog,
        exog=exog,
        order=(1, 0, 0),
        include_constant=False,
        concentrate_scale=False,
    )
    p, res = _result.parameters, _result.other_results

    mod_ss = sarimax.SARIMAX(endog, exog=exog, order=(1, 0, 0))
    res_ss = mod_ss.filter(p.params)

    assert_allclose(res.statespace_results.llf, res_ss.llf)

    # Test concentrate_scale=True
    _result = statespace(
        endog, exog=exog, order=(1, 0, 0), include_constant=True, concentrate_scale=True
    )
    p, res = _result.parameters, _result.other_results

    mod_ss = sarimax.SARIMAX(
        endog, exog=add_constant(exog), order=(1, 0, 0), concentrate_scale=True
    )
    res_ss = mod_ss.filter(p.params)

    assert_allclose(res.statespace_results.llf, res_ss.llf)


@pytest.mark.smoke
def test_start_params():
    endog = lake.copy()

    # Test for valid use of starting parameters
    p, _ = statespace(endog, order=(1, 0, 0), start_params=[0, 0, 1.0])
    p, _ = statespace(
        endog, order=(1, 0, 0), start_params=[0, 1.0, 1.0], enforce_stationarity=False
    )
    p, _ = statespace(
        endog, order=(0, 0, 1), start_params=[0, 1.0, 1.0], enforce_invertibility=False
    )

    # Test for invalid use of starting parameters
    with pytest.raises(ValueError):
        statespace(endog, order=(1, 0, 0), start_params=[0, 1.0, 1.0])
    with pytest.raises(ValueError):
        statespace(endog, order=(0, 0, 1), start_params=[0, 1.0, 1.0])


def test_fit_kwargs():
    # fit_kwargs are passed to the fit of the state space model
    endog = lake.copy()
    endog = endog - endog.mean()
    p, other = statespace(
        endog, order=(1, 0, 0), include_constant=False, fit_kwargs={"cov_type": "oim"}
    )
    res = other.statespace_results
    assert res.cov_type == "oim"
    expected = sarimax.SARIMAX(endog, order=(1, 0, 0)).smooth(
        p.params, cov_type="oim"
    )
    assert_allclose(res.bse, expected.bse, rtol=1e-8)


def test_fit_kwargs_unchanged():
    # disp=0 was added to the dictionary of the caller
    endog = lake.copy()
    endog = endog - endog.mean()
    fit_kwargs = {"maxiter": 100}
    p, _ = statespace(
        endog, order=(1, 0, 0), include_constant=False, fit_kwargs=fit_kwargs
    )
    assert fit_kwargs == {"maxiter": 100}
    p2, _ = statespace(
        endog, order=(1, 0, 0), include_constant=False, fit_kwargs=fit_kwargs
    )
    assert fit_kwargs == {"maxiter": 100}
    # The two fits are identical on x86-64 Linux. The optimizer stops when
    # the gradient is small, so a difference of one unit in the last place in
    # the data moves the parameters by up to 5e-11, and the two fits differed
    # by 3e-11 on macOS.
    assert_allclose(p2.params, p.params, rtol=1e-8)
