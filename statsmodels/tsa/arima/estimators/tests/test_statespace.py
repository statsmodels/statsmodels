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


@pytest.mark.parametrize(
    "fixed_params",
    [
        {"ar.L1": 0.5},
        {"ma.L1": 0.2},
        {"ar.L1": 0.5, "ma.L1": 0.2},
        {"sigma2": 1.5},
        {"const": 1.0, "ar.L1": 0.5},
        {"x1": 0.01, "sigma2": 1.5},
    ],
    ids=str,
)
@pytest.mark.parametrize("use_start_params", [False, True])
def test_fixed_params(fixed_params, use_start_params):
    endog = lake.copy()
    exog = np.arange(1, len(endog) + 1) * 1.0
    mod = sarimax.SARIMAX(endog, exog=add_constant(exog), order=(1, 0, 1))
    free = mod.fit(disp=0)
    start_params = free.params if use_start_params else None

    _result = statespace(
        endog,
        exog=exog,
        order=(1, 0, 1),
        include_constant=True,
        start_params=start_params,
        fixed_params=fixed_params,
    )
    p, res = _result.parameters, _result.other_results

    # The fixed parameters are in the parameters
    names = res.spec.param_names
    assert names == ["const", "x1", "ar.L1", "ma.L1", "sigma2"]
    for name, value in fixed_params.items():
        assert_allclose(p.params[names.index(name)], value, rtol=1e-12)

    # The free parameters are those of a constrained fit of the state space model
    expected = mod.fit_constrained(fixed_params, disp=0)
    assert_allclose(p.params, expected.params, rtol=1e-3, atol=1e-4)
    assert_allclose(res.statespace_results.llf, expected.llf, rtol=1e-6)
    assert res.statespace_results.llf < free.llf


def test_fixed_params_all():
    endog = lake.copy()
    fixed_params = {"ar.L1": 0.5, "sigma2": 1.5, "const": 10.0}
    p, res = statespace(endog, order=(1, 0, 0), fixed_params=fixed_params)
    assert_allclose(p.params, [10.0, 0.5, 1.5])
    mod = sarimax.SARIMAX(endog, exog=np.ones_like(endog), order=(1, 0, 0))
    assert_allclose(res.statespace_results.llf, mod.loglike(p.params))


def test_fixed_params_none_or_empty():
    # None and {} fit the model without fixed parameters, as when
    # fixed_params is not given
    endog = lake.copy()
    expected, _ = statespace(endog, order=(1, 0, 0))
    for fixed_params in [None, {}]:
        p, res = statespace(endog, order=(1, 0, 0), fixed_params=fixed_params)
        assert len(res.statespace_results.fixed_params) == 0
        # The same fit, but two runs of the optimizer agree only up to its
        # tolerance: on macOS they differed by 3e-11, relative
        assert_allclose(p.params, expected.params, rtol=1e-6)


@pytest.mark.parametrize(
    "fixed_params, kwargs, match",
    [
        ({"ar.L2": 0.5}, {}, "Invalid fixed parameter"),
        ({"sigma2": 1.0}, {"concentrate_scale": True}, "Invalid fixed parameter"),
        ({"ar.L1": np.nan}, {}, "includes NaN or Inf"),
    ],
    ids=str,
)
def test_fixed_params_invalid(fixed_params, kwargs, match):
    endog = lake.copy()
    with pytest.raises(ValueError, match=match):
        statespace(endog, order=(1, 0, 0), fixed_params=fixed_params, **kwargs)


def test_fixed_params_not_a_dict():
    endog = lake.copy()
    with pytest.raises(TypeError, match="fixed_params must be a dict"):
        statespace(endog, order=(1, 0, 0), fixed_params=[("ar.L1", 0.5)])
