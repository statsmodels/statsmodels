"""
Empirical likelihood inference for linear regression (emplike.elregress)
through OLSResults.el_test and OLSResults.conf_int_el.
"""

import numpy as np
from numpy.testing import assert_allclose
import pytest

from statsmodels.emplike.aft_el import emplikeAFT
from statsmodels.emplike.descriptive import DescStat
from statsmodels.regression.linear_model import OLS


@pytest.fixture
def one_param_data():
    rng = np.random.default_rng(20261214)
    x = rng.uniform(1, 2, 50)
    y = 2 * x + rng.standard_normal(50)
    return y, x


@pytest.mark.parametrize("model", ["intercept", "slope"])
def test_el_test_one_parameter(one_param_data, model):
    # With a single parameter the empirical likelihood test is the test that
    # the estimating function exog * (endog - exog * b0) has mean zero
    y, x = one_param_data
    exog = np.ones_like(x) if model == "intercept" else x
    res = OLS(y, exog).fit()
    b0 = res.params[0] + 0.1
    out = res.el_test([b0], [0], return_weights=True, result_object=True)
    expected = DescStat(exog * (y - exog * b0)).test_mean(0.0, result_object=True)
    assert_allclose(out.statistic, expected.llr, rtol=1e-8)
    assert_allclose(out.pvalue, expected.pvalue, rtol=1e-8)
    assert_allclose(out.weights, expected.weights, rtol=1e-8)


def test_conf_int_el_intercept_only(one_param_data):
    # the interval for the intercept of a constant-only model is the
    # empirical likelihood interval for the mean
    y, _ = one_param_data
    res = OLS(y, np.ones_like(y)).fit()
    assert_allclose(res.conf_int_el(0), DescStat(y).ci_mean(), rtol=1e-8)


def test_aft_one_regressor(one_param_data):
    # without censoring the AFT model is OLS with empirical likelihood
    # inference
    y, x = one_param_data
    res = emplikeAFT(y, x, np.ones_like(y)).fit()
    # without censoring the estimate is the OLS estimate
    b0 = OLS(y, x).fit().params[0] + 0.1
    expected = DescStat(x * (y - x * b0)).test_mean(0.0, result_object=True)
    assert_allclose(res.test_beta([b0], [0]), expected[:2], rtol=1e-8)
