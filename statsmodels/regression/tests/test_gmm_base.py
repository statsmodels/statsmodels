"""
Tests of the generic GMM class with user-defined moment conditions
"""

import numpy as np
from numpy.testing import assert_allclose, assert_equal
import pytest

from statsmodels.sandbox.regression import gmm


class GMMMeanVar(gmm.GMM):
    # mean and variance of a normal distribution; the third moment condition
    # (zero skewness) is optional and makes the model overidentified
    def momcond(self, params):
        mu, sigma2 = params
        err = self.endog - mu
        moms = [err, err**2 - sigma2, err**3]
        return np.column_stack(moms[: self.nmoms])


@pytest.fixture(scope="module")
def sample():
    rng = np.random.default_rng(0)
    return rng.normal(1.0, 2.0, size=300)


def test_no_exog_no_instrument(sample):
    # exactly identified: the estimates are the sample mean and variance
    mod = GMMMeanVar(sample, None, None, k_moms=2, k_params=2)
    res = mod.fit(
        np.array([0.5, 3.0]), maxiter=0, optim_args={"gtol": 1e-10, "disp": 0}
    )
    assert_allclose(res.params, [sample.mean(), sample.var()], rtol=1e-7)
    assert_equal(res.model.exog_names, ["p 0", "p 1"])
    assert "p 1" in res.summary().as_text()


def test_no_exog_param_names(sample):
    mod = GMMMeanVar(sample, None, None, k_moms=3, k_params=2)
    mod.set_param_names(["mean", "var"])
    res = mod.fit(np.array([0.5, 3.0]), maxiter=2, optim_args={"disp": 0})
    assert_equal(res.model.exog_names, ["mean", "var"])
    assert_equal(res.jtest()[2], 1)


@pytest.mark.parametrize("shape", [(300, 2), (300,)])
def test_k_params_from_exog(sample, shape):
    # without instrument, the number of parameters is the number of columns
    # of exog, a 1-dim exog is one column
    exog = np.ones(shape)
    mod = GMMMeanVar(sample, exog, None, k_moms=2)
    assert_equal(mod.k_params, 2 if len(shape) == 2 else 1)


def test_no_exog_with_instrument(sample):
    # the number of columns of instrument sets the number of moment conditions
    instrument = np.ones((sample.shape[0], 2))
    mod = GMMMeanVar(sample, None, instrument)
    assert_equal(mod.nmoms, 2)
    assert np.isnan(mod.k_params)
    res = mod.fit(
        np.array([0.5, 3.0]), maxiter=0, optim_args={"gtol": 1e-10, "disp": 0}
    )
    assert_allclose(res.params, [sample.mean(), sample.var()], rtol=1e-7)
