"""
Tests of the consistency checks in statsmodels.tools._testing

The tests of many models use these checks, so each check has to pass for
consistent results and to fail when one of the values it compares differs.
"""

import copy

import numpy as np
import pytest

from statsmodels.discrete.discrete_model import Logit
from statsmodels.genmod import families
from statsmodels.genmod.generalized_linear_model import GLM
from statsmodels.regression.linear_model import OLS
from statsmodels.tools import _testing
from statsmodels.tools.tools import add_constant
from statsmodels.tsa.arima.model import ARIMA


class _Altered:
    """Stand-in for a results instance with some attributes replaced"""

    def __init__(self, results, **altered):
        self._original = results
        self.__dict__.update(altered)

    def __getattr__(self, name):
        return getattr(self._original, name)


def _scaled(method):
    """Return a method whose values are 1% larger than those of method"""

    def altered(*args, **kwargs):
        return method(*args, **kwargs) * 1.01

    return altered


@pytest.fixture(scope="module")
def data():
    rng = np.random.default_rng(20261127)
    exog = add_constant(rng.standard_normal((40, 2)))
    endog = exog @ np.array([1.0, 0.5, -0.5]) + rng.standard_normal(40)
    return endog, exog


@pytest.fixture(scope="module")
def ols(data):
    return OLS(*data).fit()


def _binary(data, model):
    endog, exog = data
    binary = (endog > np.median(endog)).astype(float)
    if model == "glm":
        return GLM(binary, exog, family=families.Binomial()).fit()
    return Logit(binary, exog).fit(disp=0)


def test_check_ttest_tvalues(ols):
    _testing.check_ttest_tvalues(ols)


@pytest.mark.parametrize("name", ["params", "bse", "tvalues", "pvalues", "conf_int"])
def test_check_ttest_tvalues_detects_difference(ols, name):
    value = getattr(ols, name)
    altered = _scaled(value) if name == "conf_int" else value * 1.01
    with pytest.raises(AssertionError, match="Not equal to tolerance"):
        _testing.check_ttest_tvalues(_Altered(ols, **{name: altered}))


@pytest.mark.parametrize(
    "fit",
    [
        lambda endog, exog: OLS(endog, exog).fit(),
        lambda endog, exog: OLS(endog, exog).fit(use_t=False),
        # ARIMA results have no summary2
        lambda endog, exog: ARIMA(endog, order=(1, 0, 0)).filter([1.0, 0.5, 1.0]),
    ],
    ids=["t", "z", "no-summary2"],
)
def test_check_ftest_pvalues(data, fit):
    _testing.check_ftest_pvalues(fit(*data))


@pytest.mark.parametrize("use_t", [True, False])
@pytest.mark.parametrize("name", ["pvalues", "summary", "summary2"])
def test_check_ftest_pvalues_detects_difference(data, use_t, name):
    res = OLS(*data).fit(use_t=use_t)
    if name == "pvalues":
        altered = res.pvalues * 1.01
    else:
        # the summary labels the p-values with the other statistic
        label, other = ("P>|t|", "P>|z|") if use_t else ("P>|z|", "P>|t|")
        text = str(getattr(res, name)())
        assert label in text

        def altered():
            return text.replace(label, other)

    with pytest.raises(AssertionError):
        _testing.check_ftest_pvalues(_Altered(res, **{name: altered}))


def test_check_fitted(ols):
    _testing.check_fitted(ols)


@pytest.mark.parametrize("name", ["resid", "predict"])
def test_check_fitted_detects_difference(ols, name):
    # check_fitted unwraps results, so alter the unwrapped instance
    res = ols._results
    value = getattr(res, name)
    altered = _scaled(value) if name == "predict" else value * 1.01
    with pytest.raises(AssertionError, match="Not equal to tolerance"):
        _testing.check_fitted(_Altered(res, **{name: altered}))


@pytest.mark.parametrize("model", ["glm", "logit"])
def test_check_fitted_binary(data, model):
    res = _binary(data, model)._results
    _testing.check_fitted(res)

    # The check depends on the class, so alter the cache of a copy
    altered = copy.copy(res)
    altered._cache = {"resid_response": res.resid_response * 1.01}
    with pytest.raises(AssertionError, match="Not equal to tolerance"):
        _testing.check_fitted(altered)


@pytest.mark.parametrize(
    "fit",
    [
        # one regressor, so that the prediction exog is 1-dim
        lambda data: OLS(data[0], data[1][:, 1:2]).fit(),
        lambda data: OLS(*data).fit(),
        # only checks that predict runs
        lambda data: _binary(data, "glm"),
    ],
    ids=["1-dim", "2-dim", "glm"],
)
def test_check_predict_types(data, fit):
    _testing.check_predict_types(fit(data))


def test_check_predict_types_detects_difference(ols):
    res = ols._results
    altered = _Altered(res, predict=_scaled(res.predict))
    with pytest.raises(AssertionError, match="Not equal to tolerance"):
        _testing.check_predict_types(altered)
