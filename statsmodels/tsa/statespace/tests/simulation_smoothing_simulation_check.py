"""
Monte Carlo check of the simulation smoother with missing values

This check is too slow for the test suite, so pytest does not collect this file.
Run it by naming the file::

    pytest statsmodels/tsa/statespace/tests/simulation_smoothing_simulation_check.py
"""

import numpy as np
from numpy.testing import assert_allclose

from statsmodels.tsa.statespace import sarimax


def test_nan():
    # The marginal distribution of the states simulated from the posterior has to
    # agree with the smoother. The simulated states of the missing observations
    # once had a variance of zero.
    mod = sarimax.SARIMAX([1, np.nan, np.nan, 1], order=(1, 0, 0), trend="c")
    res = mod.smooth([0, 0.5, 1.0])

    sim = mod.simulation_smoother(rng=np.random.RandomState(1234))
    n = 100000
    out = np.zeros((n, mod.nobs))
    for i in range(n):
        sim.simulate()
        out[i] = sim.simulated_state[0]

    # the largest standard errors are 0.003 for the mean and 0.004 for the variance
    assert_allclose(out.mean(0), res.smoothed_state[0], atol=0.015)
    assert_allclose(out.var(0), res.smoothed_state_cov[0, 0], atol=0.02)
