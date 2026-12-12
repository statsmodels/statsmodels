"""
Tests of the generic GMM class with user-defined moment conditions
"""

import numpy as np
from numpy.testing import assert_allclose, assert_equal
import pytest

from statsmodels.base import gmm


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


def test_gmm_basic():
    # this currently tests mainly the param names, exog_names
    # see #4340
    cd = np.array(
        [
            1.5,
            1.5,
            1.7,
            2.2,
            2.0,
            1.8,
            1.8,
            2.2,
            1.9,
            1.6,
            1.8,
            2.2,
            2.0,
            1.5,
            1.1,
            1.5,
            1.4,
            1.7,
            1.42,
            1.9,
        ]
    )
    dcd = np.array(
        [
            0,
            0.2,
            0.5,
            -0.2,
            -0.2,
            0,
            0.4,
            -0.3,
            -0.3,
            0.2,
            0.4,
            -0.2,
            -0.5,
            -0.4,
            0.4,
            -0.1,
            0.3,
            -0.28,
            0.48,
            0.2,
        ]
    )
    inst = np.column_stack((np.ones(len(cd)), cd))

    class GMMbase(gmm.GMM):
        def momcond(self, params):
            p0, p1, p2, p3 = params
            endog = self.endog[:, None]
            exog = self.exog
            inst = self.instrument

            mom0 = (endog - p0 - p1 * exog) * inst
            mom1 = ((endog - p0 - p1 * exog) ** 2 - p2 * (exog ** (2 * p3)) / 12) * inst
            g = np.column_stack((mom0, mom1))
            return g

    beta0 = np.array([0.1, 0.1, 0.01, 1])
    res = GMMbase(endog=dcd, exog=cd, instrument=inst, k_moms=4, k_params=4).fit(
        beta0, optim_args={"disp": 0}
    )
    summ = res.summary()
    assert_equal(len(summ.tables[1]), len(res.params) + 1)
    pnames = [f"p{i:2d}" for i in range(len(res.params))]
    assert_equal(res.model.exog_names, pnames)

    # check set_param_names method
    mod = GMMbase(endog=dcd, exog=cd, instrument=inst, k_moms=4, k_params=4)
    # use arbitrary names
    pnames = ["beta", "gamma", "psi", "phi"]
    mod.set_param_names(pnames)
    res = mod.fit(beta0, optim_args={"disp": 0})
    assert_equal(res.model.exog_names, pnames)
    assert "gamma" in res.summary().as_text()
