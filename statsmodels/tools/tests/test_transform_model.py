"""
Created on Tue May 27 13:26:01 2014

Author: Josef Perktold
License: BSD-3

"""
import numpy as np
from numpy.testing import assert_allclose, assert_equal
import pytest
from scipy import stats

from statsmodels.regression.linear_model import OLS
from statsmodels.tools.transform_model import StandardizeTransform


@pytest.mark.filterwarnings("ignore:StandardizeTransform is deprecated:FutureWarning")
def test_standardize1():

    rs = np.random.RandomState(123)
    x = 1 + rs.randn(5, 4)

    transf = StandardizeTransform(x)
    xs1 = transf(x)

    assert_allclose(transf.mean, x.mean(0), rtol=1e-13)
    assert_allclose(transf.scale, x.std(0, ddof=1), rtol=1e-13)

    xs2 = stats.zscore(x, ddof=1)
    assert_allclose(xs1, xs2, rtol=1e-13, atol=1e-20)

    # check we use stored transformation
    xs4 = transf(2 * x)
    assert_allclose(xs4, (2 * x - transf.mean) / transf.scale, rtol=1e-13, atol=1e-20)

    # affine transform does not change standardized
    x2 = 2 * x + rs.randn(4)
    transf2 = StandardizeTransform(x2)
    xs3 = transf2(x2)
    assert_allclose(xs3, xs1, rtol=1e-13, atol=1e-20)

    # check constant
    x5 = np.column_stack((np.ones(x.shape[0]), x))
    transf5 = StandardizeTransform(x5)
    xs5 = transf5(x5)

    assert_equal(transf5.const_idx, 0)
    assert_equal(xs5[:, 0], np.ones(x.shape[0]))
    assert_allclose(xs5[:, 1:], xs1, rtol=1e-13, atol=1e-20)


def test_standardize_deprecated():
    rng = np.random.default_rng(1128)
    x = 1 + rng.standard_normal((10, 3))
    with pytest.warns(
        FutureWarning, match="StandardizeTransform is deprecated"
    ) as record:
        transf = StandardizeTransform(x)
    # the warning points at the caller
    assert record[0].filename == __file__
    assert_allclose(transf(x), stats.zscore(x, ddof=1), rtol=1e-13)


@pytest.mark.filterwarnings("ignore:StandardizeTransform is deprecated:FutureWarning")
def test_standardize_const_idx_given():
    # The column given by const_idx is left as it is, also if it varies
    rng = np.random.default_rng(527)
    x = 1 + rng.standard_normal((10, 3))
    transf = StandardizeTransform(x, const_idx=1)
    xs = transf(x)
    assert_equal(transf.const_idx, 1)
    assert_allclose(xs[:, 1], x[:, 1], rtol=1e-15)
    cols = [0, 2]
    assert_allclose(xs[:, cols], stats.zscore(x[:, cols], ddof=1), rtol=1e-13)


@pytest.mark.filterwarnings("ignore:StandardizeTransform is deprecated:FutureWarning")
@pytest.mark.parametrize("const_idx", [None, 0])
@pytest.mark.parametrize("ddof", [1, 5])
def test_standardize_ols(ddof, const_idx):

    rs = np.random.RandomState(123)
    nobs = 20
    x = 1 + rs.randn(nobs, 4)
    exog = np.column_stack((np.ones(nobs), x))
    endog = exog.sum(1) + rs.randn(nobs)

    res2 = OLS(endog, exog).fit()
    transf = StandardizeTransform(exog, ddof=ddof, const_idx=const_idx)
    assert_equal(transf.const_idx, 0)
    exog_st = transf(exog)
    res1 = OLS(endog, exog_st).fit()
    params = transf.transform_params(res1.params)
    assert_allclose(params, res2.params, rtol=1e-13)


@pytest.mark.filterwarnings("ignore:StandardizeTransform is deprecated:FutureWarning")
@pytest.mark.parametrize("const", [False, True])
@pytest.mark.parametrize("ddof", [0, 1])
def test_standardize_no_demean_ols(ddof, const):
    # Without demeaning the data are only rescaled, which reparameterizes a
    # model with or without a constant, and the constant is left as it is
    rng = np.random.default_rng(1127)
    nobs = 20
    exog = 1 + rng.standard_normal((nobs, 3))
    if const:
        exog = np.column_stack((np.ones(nobs), exog))
    endog = exog.sum(1) + rng.standard_normal(nobs)

    transf = StandardizeTransform(exog, ddof=ddof, demean=False)
    assert transf.mean is None
    assert_equal(transf.const_idx, 0 if const else "n")
    exog_st = transf(exog)
    scale = exog.std(0, ddof=ddof)
    if const:
        scale[0] = 1
    assert_allclose(exog_st, exog / scale, rtol=1e-13)

    res2 = OLS(endog, exog).fit()
    res1 = OLS(endog, exog_st).fit()
    params = transf.transform_params(res1.params)
    assert_allclose(params, res2.params, rtol=1e-12)
