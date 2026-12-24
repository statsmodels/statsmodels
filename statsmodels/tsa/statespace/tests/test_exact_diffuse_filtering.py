"""
Tests for exact diffuse initialization

Notes
-----

These tests are against four sources:

- Koopman (1997)
- The R package KFAS (v1.3.1): test_exact_diffuse_filtering.R
- Stata: test_exact_diffuse_filtering_stata.do
- statsmodels state space models using approximate diffuse filtering

Koopman (1997) provides analytic results for a few cases that we can test
against. More comprehensive tests are available against the R package KFAS,
which also uses the Durbin and Koopman (2012) univariate diffuse filtering
method. However, there are apparently some bugs in the KFAS output (see notes
below), so some tests are run against Stata.

KFAS v1.3.1 appears to have the following bugs:

- Incorrect filtered covariance matrix (in their syntax, kf$Ptt). These
  matrices are not even symmetric, so they are clearly wrong.
- Loglikelihood computation appears to be incorrect for the diffuse part of
  the state. See the section with "Note: Apparent loglikelihood discrepancy"
  in the R file. It appears that KFAS does not include the constant term
  (-0.5 * log(2 pi)) for the diffuse observations, whereas the loglikelihood
  function as given in e.g., section 7.2.5 of Durbin and Koopman (2012) shows
  that it should be included. To confirm this, we also check against the
  loglikelihood value computed by Stata.

Stata uses the DeJong diffuse filtering method, which gives almost identical
results but does imply some numerical differences for output at the 6th or 7th
decimal place.

Finally, we have tests against the same model using approximate (rather than
exact) diffuse filtering. These will by definition have some discrepancies in
the diffuse observations.

Author: Chad Fulton
License: Simplified-BSD
"""
from statsmodels.compat.platform import PLATFORM_WIN

from pathlib import Path
import warnings

import numpy as np
from numpy.testing import assert_allclose, assert_equal
import pandas as pd
import pytest

from statsmodels import datasets
from statsmodels.tools.sm_exceptions import ModelWarning, OutputWarning
from statsmodels.tsa.statespace.dynamic_factor import DynamicFactor
from statsmodels.tsa.statespace.initialization import Initialization
from statsmodels.tsa.statespace.kalman_smoother import KalmanSmoother
from statsmodels.tsa.statespace.mlemodel import MLEModel
from statsmodels.tsa.statespace.structural import UnobservedComponents
from statsmodels.tsa.statespace.tests.test_impulse_responses import TVSS
from statsmodels.tsa.statespace.varmax import VARMAX

from . import kfas_helpers

current_path = Path(__file__).resolve().parent
macrodata = datasets.macrodata.load_pandas().data
macrodata.index = pd.period_range(start="1959Q1", end="2009Q3", freq="Q")


# - Model definitions --------------------------------------------------------


def model_local_level(endog=None, params=None, direct=False):
    if endog is None:
        y1 = 10.2394
        endog = np.r_[y1, [1] * 9]
    if params is None:
        params = [1.993, 8.253]
    sigma2_y, sigma2_mu = params

    if direct:
        mod = None
        # Construct the basic representation
        ssm = KalmanSmoother(k_endog=1, k_states=1, k_posdef=1)
        ssm.bind(endog)
        init = Initialization(ssm.k_states, initialization_type="diffuse")
        ssm.initialize(init)
        # ssm.filter_univariate = True  # should not be required

        # Fill in the system matrices for a local level model
        ssm["design", :] = 1
        ssm["obs_cov", :] = sigma2_y
        ssm["transition", :] = 1
        ssm["selection", :] = 1
        ssm["state_cov", :] = sigma2_mu
    else:
        mod = UnobservedComponents(endog, "llevel")
        mod.update(params)
        ssm = mod.ssm
        ssm.initialize(Initialization(ssm.k_states, "diffuse"))

    return mod, ssm


def model_local_linear_trend(endog=None, params=None, direct=False):
    if endog is None:
        y1 = 10.2394
        y2 = 4.2039
        y3 = 6.123123
        endog = np.r_[y1, y2, y3, [1] * 7]
    if params is None:
        params = [1.993, 8.253, 2.334]
    sigma2_y, sigma2_mu, sigma2_beta = params

    if direct:
        mod = None
        # Construct the basic representation
        ssm = KalmanSmoother(k_endog=1, k_states=2, k_posdef=2)
        ssm.bind(endog)
        init = Initialization(ssm.k_states, initialization_type="diffuse")
        ssm.initialize(init)
        # ssm.filter_univariate = True  # should not be required

        # Fill in the system matrices for a local level model
        ssm["design", 0, 0] = 1
        ssm["obs_cov", 0, 0] = sigma2_y
        ssm["transition"] = np.array([[1, 1], [0, 1]])
        ssm["selection"] = np.eye(2)
        ssm["state_cov"] = np.diag([sigma2_mu, sigma2_beta])
    else:
        mod = UnobservedComponents(endog, "lltrend")
        mod.update(params)
        ssm = mod.ssm
        ssm.initialize(Initialization(ssm.k_states, "diffuse"))

    return mod, ssm


def model_common_level(endog=None, params=None, restricted=False):
    if endog is None:
        y11 = 10.2394
        y21 = 8.2304
        endog = np.column_stack([np.r_[y11, [1] * 9], np.r_[y21, [1] * 9]])
    if params is None:
        params = [0.1111, 3.2324]
    theta, sigma2_mu = params
    # sigma2_1 = 1
    # sigma_12 = 0
    # sigma2_2 = 1

    if not restricted:
        # Construct the basic representation
        ssm = KalmanSmoother(k_endog=2, k_states=2, k_posdef=1)
        ssm.bind(endog.T)
        init = Initialization(ssm.k_states, initialization_type="diffuse")
        ssm.initialize(init)
        # ssm.filter_univariate = True  # should not be required

        # Fill in the system matrices for a common trend model
        ssm["design"] = np.array([[1, 0], [theta, 1]])
        ssm["obs_cov"] = np.eye(2)
        ssm["transition"] = np.eye(2)
        ssm["selection", 0, 0] = 1
        ssm["state_cov", 0, 0] = sigma2_mu
    else:
        # Construct the basic representation
        ssm = KalmanSmoother(k_endog=2, k_states=1, k_posdef=1)
        ssm.bind(endog.T)
        init = Initialization(ssm.k_states, initialization_type="diffuse")
        ssm.initialize(init)
        # ssm.filter_univariate = True  # should not be required

        # Fill in the system matrices for a local level model
        ssm["design"] = np.array([[1, theta]]).T
        ssm["obs_cov"] = np.eye(2)
        ssm["transition", :] = 1
        ssm["selection", :] = 1
        ssm["state_cov", :] = sigma2_mu

    return ssm


def model_var1(endog=None, params=None, measurement_error=False, init=None):
    if endog is None:
        levels = macrodata[["realgdp", "realcons"]]
        endog = np.log(levels).iloc[:21].diff().iloc[1:] * 400
    if params is None:
        params = np.r_[0.5, 0.3, 0.2, 0.4, 2**0.5, 0, 3**0.5]
        if measurement_error:
            params = np.r_[params, 4, 5]

    # Model
    mod = VARMAX(endog, order=(1, 0), trend="n", measurement_error=measurement_error)
    mod.update(params)
    ssm = mod.ssm
    if init is None:
        init = Initialization(ssm.k_states, "diffuse")
    ssm.initialize(init)

    return mod, ssm


def model_dfm(endog=None, params=None, factor_order=2):
    if endog is None:
        levels = macrodata[["realgdp", "realcons"]]
        endog = np.log(levels).iloc[:21].diff().iloc[1:] * 400
    if params is None:
        params = np.r_[0.5, 1.0, 1.5, 2.0, 0.9, 0.1]

    # Model
    mod = DynamicFactor(endog, k_factors=1, factor_order=factor_order)
    mod.update(params)
    ssm = mod.ssm
    ssm.filter_univariate = True
    init = Initialization(ssm.k_states, "diffuse")
    ssm.initialize(init)

    return mod, ssm


# - Analytic tests (Koopman, 1997) -------------------------------------------


class TestLocalLevelAnalytic:
    @classmethod
    def setup_class(cls, **kwargs):
        cls.mod, cls.ssm = model_local_level(**kwargs)
        cls.res = cls.ssm.smooth()

    def test_results(self):
        ssm = self.ssm
        res = self.res

        y1 = ssm.endog[0, 0]
        sigma2_y = ssm["obs_cov", 0, 0]
        sigma2_mu = ssm["state_cov", 0, 0]

        # Basic initialization variables
        assert_allclose(res.predicted_state_cov[0, 0, 0], 0)
        assert_allclose(res.predicted_diffuse_state_cov[0, 0, 0], 1)

        # Output of the exact diffuse initialization, see Koopman (1997)
        assert_allclose(res.forecasts_error[0, 0], y1)
        assert_allclose(res.forecasts_error_cov[0, 0, 0], sigma2_y)
        assert_allclose(res.forecasts_error_diffuse_cov[0, 0, 0], 1)
        assert_allclose(res.kalman_gain[0, 0, 0], 1)
        assert_allclose(res.predicted_state[0, 1], y1)
        assert_allclose(res.predicted_state_cov[0, 0, 1], sigma2_y + sigma2_mu)
        assert_allclose(res.predicted_diffuse_state_cov[0, 0, 1], 0)

        # Miscellaneous
        assert_equal(res.nobs_diffuse, 1)


class TestLocalLevelAnalyticDirect(TestLocalLevelAnalytic):
    @classmethod
    def setup_class(cls):
        super().setup_class(direct=True)


class TestLocalLinearTrendAnalytic:
    @classmethod
    def setup_class(cls, **kwargs):
        cls.mod, cls.ssm = model_local_linear_trend(**kwargs)
        cls.res = cls.ssm.smooth()

    def test_results(self):
        ssm = self.ssm
        res = self.res

        y1, y2, y3 = ssm.endog[0, :3]
        sigma2_y = ssm["obs_cov", 0, 0]
        sigma2_mu, sigma2_beta = np.diagonal(ssm["state_cov"])

        # Basic initialization variables
        assert_allclose(res.predicted_state_cov[..., 0], np.zeros((2, 2)))
        assert_allclose(res.predicted_diffuse_state_cov[..., 0], np.eye(2))

        # Output of the exact diffuse initialization, see Koopman (1997)
        q_mu = sigma2_mu / sigma2_y
        q_beta = sigma2_beta / sigma2_y
        assert_allclose(res.forecasts_error[0, 0], y1)
        assert_allclose(res.kalman_gain[:, 0, 0], [1, 0])
        assert_allclose(res.predicted_state[:, 1], [y1, 0])
        P2 = sigma2_y * np.array([[1 + q_mu, 0], [0, q_beta]])
        assert_allclose(res.predicted_state_cov[:, :, 1], P2)
        assert_allclose(res.predicted_diffuse_state_cov[0, 0, 1], np.ones((2, 2)))

        # assert_allclose(res.kalman_gain[:, 0, 1], [2, 1])
        assert_allclose(res.predicted_state[:, 2], [2 * y2 - y1, y2 - y1])
        P3 = sigma2_y * np.array(
            [
                [5 + 2 * q_mu + q_beta, 3 + q_mu + q_beta],
                [3 + q_mu + q_beta, 2 + q_mu + 2 * q_beta],
            ]
        )
        assert_allclose(res.predicted_state_cov[:, :, 2], P3)
        assert_allclose(res.predicted_diffuse_state_cov[:, :, 2], np.zeros((2, 2)))

        # Miscellaneous
        assert_equal(res.nobs_diffuse, 2)


class TestLocalLinearTrendAnalyticDirect(TestLocalLinearTrendAnalytic):
    @classmethod
    def setup_class(cls):
        super().setup_class(direct=True)


class TestLocalLinearTrendAnalyticMissing(TestLocalLinearTrendAnalytic):
    @classmethod
    def setup_class(cls):
        y1 = 10.2394
        y2 = np.nan
        y3 = 6.123123
        endog = np.r_[y1, y2, y3, [1] * 7]
        super().setup_class(endog=endog)

    def test_results(self):
        ssm = self.ssm
        res = self.res

        y1, y2, y3 = ssm.endog[0, :3]
        sigma2_y = ssm["obs_cov", 0, 0]
        sigma2_mu, sigma2_beta = np.diagonal(ssm["state_cov"])

        # Test output
        q_mu = sigma2_mu / sigma2_y
        q_beta = sigma2_beta / sigma2_y
        a4 = [1.5 * y3 - 0.5 * y1, 0.5 * y3 - 0.5 * y1]
        assert_allclose(res.predicted_state[:, 3], a4)
        P4 = sigma2_y * np.array(
            [
                [2.5 + 1.5 * q_mu + 1.25 * q_beta, 1 + 0.5 * q_mu + 1.25 * q_beta],
                [1 + 0.5 * q_mu + 1.25 * q_beta, 0.5 + 0.5 * q_mu + 2.25 * q_beta],
            ]
        )
        assert_allclose(res.predicted_state_cov[:, :, 3], P4)

        # Miscellaneous
        assert_equal(res.nobs_diffuse, 3)


def test_common_level_analytic():
    # Analytic test using results from Koopman (1997), section 5.3
    mod = model_common_level()
    y11, y21 = mod.endog[:, 0]
    theta = mod["design", 1, 0]
    sigma2_mu = mod["state_cov", 0, 0]

    # Perform filtering
    res = mod.smooth()

    # Basic initialization variables
    assert_allclose(res.predicted_state_cov[..., 0], np.zeros((2, 2)))
    assert_allclose(res.predicted_diffuse_state_cov[..., 0], np.eye(2))

    # Output of the exact diffuse initialization, see Koopman (1997)

    # Note: since Koopman (1997) did not apply the univariate method,
    # forecast errors and covariances, and the Kalman gain will not match
    # assert_allclose(res.forecasts_error[:, 0], [y11, y21])
    # assert_allclose(res.forecasts_error_cov[:, :, 0], np.eye(2))
    # F_inf1 = np.array([[1, theta],
    #                    [theta, 1 + theta**2]])
    # assert_allclose(res.forecasts_error_diffuse_cov[:, :, 0], F_inf1)
    # K0 = np.array([[1, 0],
    #                [-theta, 1]])
    # assert_allclose(res.kalman_gain[..., 0], K0)
    assert_allclose(res.predicted_state[:, 1], [y11, y21 - theta * y11])
    P2 = np.array([[1 + sigma2_mu, -theta], [-theta, 1 + theta**2]])
    assert_allclose(res.predicted_state_cov[..., 1], P2)
    assert_allclose(res.predicted_diffuse_state_cov[..., 1], np.zeros((2, 2)))

    # Miscellaneous
    assert_equal(res.nobs_diffuse, 1)


def test_common_level_restricted_analytic():
    # Analytic test using results from Koopman (1997), section 5.3,
    # with the restriction mu_bar = 0
    mod = model_common_level(restricted=True)
    y11, y21 = mod.endog[:, 0]
    theta = mod["design", 1, 0]
    sigma2_mu = mod["state_cov", 0, 0]

    # Perform filtering
    res = mod.smooth()

    # Basic initialization variables
    assert_allclose(res.predicted_state_cov[..., 0], 0)
    assert_allclose(res.predicted_diffuse_state_cov[..., 0], 1)

    # Output of the exact diffuse initialization, see Koopman (1997)
    phi = 1 / (1 + theta**2)
    # Note: since Koopman (1997) did not apply the univariate method,
    # forecast errors and covariances, and the Kalman gain will not match
    # assert_allclose(res.forecasts_error[:, 0], [y11, y21])
    # assert_allclose(res.forecasts_error_cov[0, 0, 0], np.eye(2))
    # F_inf1 = np.array([[1, theta],
    #                    [theta, theta**2]])
    # assert_allclose(res.forecasts_error_diffuse_cov[0, 0, 0], F_inf1)
    # assert_allclose(res.kalman_gain[..., 0], phi * np.array([1, theta]))
    assert_allclose(res.predicted_state[:, 1], phi * (y11 + theta * y21))
    # Note: Koopman (1997) actually has phi + sigma2_mu**0.5, but that appears
    # to be a typo
    assert_allclose(res.predicted_state_cov[..., 1], phi + sigma2_mu)
    assert_allclose(res.predicted_diffuse_state_cov[..., 1], 0)

    # Miscellaneous
    assert_equal(res.nobs_diffuse, 1)


def simulate_without_variation(ssm):
    sim = ssm.simulation_smoother()
    sim.simulate(
        measurement_disturbance_variates=np.zeros(ssm.nobs * ssm.k_endog),
        state_disturbance_variates=np.zeros(ssm.nobs * ssm.k_posdef),
        initial_state_variates=np.zeros(ssm.k_states),
    )
    return sim


class CheckSSMResults:
    atol = 1e-14
    rtol = 1e-07
    atol_diffuse = 1e-7
    rtol_diffuse = None

    def check_object(self, actual, desired, rtol_diffuse):
        # Short-circuit the test if desired is set to None (which allows us to
        # skip testing some objects where appropriate)
        if actual is None or desired is None:
            return
        # Optionally apply a different relative tolerance to the periods in the
        # diffuse observations.
        # This is especially useful when testing against approximate diffuse
        # initialization. By definition, the first few observations will be
        # quite different between the exact and approximate approach for many
        # quantities.
        # Note that the absolute tolerance is also pretty low (1e-7), mostly
        # for comparison against zero values in the approximate case
        d = None
        if rtol_diffuse is None:
            rtol_diffuse = self.rtol_diffuse
        if rtol_diffuse is not None:
            d = self.d
            if rtol_diffuse != np.inf:
                assert_allclose(
                    actual.T[:d],
                    desired.T[:d],
                    rtol=rtol_diffuse,
                    atol=self.atol_diffuse,
                )
        assert_allclose(actual.T[d:], desired.T[d:], rtol=self.rtol, atol=self.atol)

    # - Filtered results tests -----------------------------------------------

    def test_forecasts(self, rtol_diffuse=None):
        actual = self.results_a.forecasts
        desired = self.results_b.forecasts
        self.check_object(actual, desired, rtol_diffuse)

    def test_forecasts_error(self, rtol_diffuse=None):
        actual = self.results_a.forecasts_error
        desired = self.results_b.forecasts_error
        self.check_object(actual, desired, rtol_diffuse)

    def test_forecasts_error_cov(self, rtol_diffuse=None):
        actual = self.results_a.forecasts_error_cov
        desired = self.results_b.forecasts_error_cov
        self.check_object(actual, desired, rtol_diffuse)

    def test_filtered_state(self, rtol_diffuse=1e-5):
        # Note: we do want to check the diffuse values here, with a reduced
        # tolerance. See the note before the smoothed values for additional
        # details.
        actual = self.results_a.filtered_state
        desired = self.results_b.filtered_state
        self.check_object(actual, desired, rtol_diffuse)

    def test_filtered_state_cov(self, rtol_diffuse=None):
        actual = self.results_a.filtered_state_cov
        desired = self.results_b.filtered_state_cov
        self.check_object(actual, desired, rtol_diffuse)

    def test_predicted_state(self, rtol_diffuse=None):
        actual = self.results_a.predicted_state
        desired = self.results_b.predicted_state
        self.check_object(actual, desired, rtol_diffuse)

    def test_predicted_state_cov(self, rtol_diffuse=None):
        actual = self.results_a.predicted_state_cov
        desired = self.results_b.predicted_state_cov
        self.check_object(actual, desired, rtol_diffuse)

    def test_kalman_gain(self, rtol_diffuse=None):
        actual = self.results_a.kalman_gain
        desired = self.results_b.kalman_gain
        self.check_object(actual, desired, rtol_diffuse)

    def test_loglike(self, rtol_diffuse=None):
        if np.isscalar(self.results_b.llf_obs):
            actual = np.sum(self.results_a.llf_obs)
            desired = self.results_b.llf_obs
            assert_allclose(actual, desired)
        else:
            actual = self.results_a.llf_obs
            desired = self.results_b.llf_obs
            self.check_object(actual, desired, rtol_diffuse)

    # - Smoothed output tests ------------------------------------------------
    # Note: for smoothed states, we do want to check some of the diffuse values
    # even in the approximate case, but with reduced precision. Note also that
    # there are cases that demonstrate the numerical error associated with the
    # approximate method, and so some specific tests are overridden in certain
    # cases, since they would not pass.

    def test_smoothed_state(self, rtol_diffuse=1e-5):
        actual = self.results_a.smoothed_state
        desired = self.results_b.smoothed_state
        self.check_object(actual, desired, rtol_diffuse)

    def test_smoothed_state_cov(self, rtol_diffuse=1e-5):
        actual = self.results_a.smoothed_state_cov
        desired = self.results_b.smoothed_state_cov
        self.check_object(actual, desired, rtol_diffuse)

    def test_smoothed_state_autocov(self, rtol_diffuse=None):
        actual = self.results_a.smoothed_state_autocov
        desired = self.results_b.smoothed_state_autocov
        self.check_object(actual, desired, rtol_diffuse)

    def test_smoothed_measurement_disturbance(self, rtol_diffuse=1e-5):
        actual = self.results_a.smoothed_measurement_disturbance
        desired = self.results_b.smoothed_measurement_disturbance
        self.check_object(actual, desired, rtol_diffuse)

    def test_smoothed_measurement_disturbance_cov(self, rtol_diffuse=1e-5):
        actual = self.results_a.smoothed_measurement_disturbance_cov
        desired = self.results_b.smoothed_measurement_disturbance_cov
        self.check_object(actual, desired, rtol_diffuse)

    def test_smoothed_state_disturbance(self, rtol_diffuse=1e-5):
        actual = self.results_a.smoothed_state_disturbance
        desired = self.results_b.smoothed_state_disturbance
        self.check_object(actual, desired, rtol_diffuse)

    def test_smoothed_state_disturbance_cov(self, rtol_diffuse=1e-5):
        actual = self.results_a.smoothed_state_disturbance_cov
        desired = self.results_b.smoothed_state_disturbance_cov
        self.check_object(actual, desired, rtol_diffuse)

    # - Smoothed intermediate tests ------------------------------------------

    def test_scaled_smoothed_estimator(self, rtol_diffuse=1e-5):
        actual = self.results_a.scaled_smoothed_estimator
        desired = self.results_b.scaled_smoothed_estimator
        self.check_object(actual, desired, rtol_diffuse)

    def test_scaled_smoothed_estimator_cov(self, rtol_diffuse=1e-5):
        actual = self.results_a.scaled_smoothed_estimator_cov
        desired = self.results_b.scaled_smoothed_estimator_cov
        self.check_object(actual, desired, rtol_diffuse)

    # - Diffuse objects tests ------------------------------------------------
    # Note: these cannot be checked against the approximate diffuse method.

    def test_forecasts_error_diffuse_cov(self, rtol_diffuse=None):
        actual = self.results_a.forecasts_error_diffuse_cov
        desired = self.results_b.forecasts_error_diffuse_cov
        self.check_object(actual, desired, rtol_diffuse)

    def test_predicted_diffuse_state_cov(self, rtol_diffuse=None):
        actual = self.results_a.predicted_diffuse_state_cov
        desired = self.results_b.predicted_diffuse_state_cov
        self.check_object(actual, desired, rtol_diffuse)

    # TODO: do something with this other than commenting it out?
    # We do not currently store this array
    # def test_kalman_gain_diffuse(self, rtol_diffuse=None):
    #     actual = self.results_a.
    #     desired = self.results_b.
    #     self.check_object(actual, desired, rtol_diffuse)

    def test_scaled_smoothed_diffuse_estimator(self, rtol_diffuse=None):
        actual = self.results_a.scaled_smoothed_diffuse_estimator
        desired = self.results_b.scaled_smoothed_diffuse_estimator
        self.check_object(actual, desired, rtol_diffuse)

    def test_scaled_smoothed_diffuse1_estimator_cov(self, rtol_diffuse=None):
        actual = self.results_a.scaled_smoothed_diffuse1_estimator_cov
        desired = self.results_b.scaled_smoothed_diffuse1_estimator_cov
        self.check_object(actual, desired, rtol_diffuse)

    def test_scaled_smoothed_diffuse2_estimator_cov(self, rtol_diffuse=None):
        actual = self.results_a.scaled_smoothed_diffuse2_estimator_cov
        desired = self.results_b.scaled_smoothed_diffuse2_estimator_cov
        self.check_object(actual, desired, rtol_diffuse)

    # - Simulation smoother results tests ------------------------------------

    # Without random variation, the simulations are the smoothed values

    def test_simulation_smoothed_state(self):
        assert_allclose(
            self.sim_a.simulated_state, self.results_a.smoothed_state, atol=1e-10
        )

    def test_simulation_smoothed_measurement_disturbance(self):
        assert_allclose(
            self.sim_a.simulated_measurement_disturbance,
            self.results_a.smoothed_measurement_disturbance,
            atol=1e-10,
        )

    def test_simulation_smoothed_state_disturbance(self):
        assert_allclose(
            self.sim_a.simulated_state_disturbance,
            self.results_a.smoothed_state_disturbance,
            atol=1e-10,
        )


class CheckApproximateDiffuseMixin:
    """
    Test the exact diffuse initialization against the approximate diffuse
    initialization. By definition, the first few observations will be quite
    different between the exact and approximate approach for many quantities,
    so we do not test them here.
    """

    approximate_diffuse_variance = 1e6

    @classmethod
    def setup_class(cls, *args, **kwargs):
        init_approx = kwargs.pop("init_approx", None)

        super().setup_class(*args, **kwargs)

        # Get the approximate diffuse results
        kappa = cls.approximate_diffuse_variance
        if init_approx is None:
            init_approx = Initialization(
                cls.ssm.k_states,
                "approximate_diffuse",
                approximate_diffuse_variance=kappa,
            )
        cls.ssm.initialize(init_approx)
        cls.results_b = cls.ssm.smooth()

        # Instruct the tests not to test against the first d values
        cls.rtol_diffuse = np.inf

    def test_initialization_approx(self):
        kappa = self.approximate_diffuse_variance
        assert_allclose(
            self.results_b.initial_state_cov, np.eye(self.ssm.k_states) * kappa
        )
        assert_equal(self.results_b.initial_diffuse_state_cov, None)

    def test_smoothing_error(self):
        # This is not computed by KFAS
        actual = self.results_a.smoothing_error
        desired = self.results_b.smoothing_error
        self.check_object(actual, desired, None)


class CheckKFASMixin:
    """
    Test against values from KFAS
    """

    @classmethod
    def setup_class(cls, *args, **kwargs):
        kwargs.setdefault("filter_univariate", True)
        super().setup_class(*args, **kwargs)

        # Get the KFAS results objects
        cls.results_b = kfas_helpers.parse(cls.results_path, cls.ssm)

        # Set some attributes that KFAS does not compute
        cls.results_b.smoothed_state_autocov = None

        # KFAS has the forecasts of the multivariate method, but the errors of
        # the univariate method
        cls.results_b.forecasts = None
        # KFAS sets the errors of missing observations to 0
        cls.results_b.forecasts_error[np.isnan(cls.ssm.endog)] = np.nan

        # Remove the Kalman gain matrix since KFAS computes it using the
        # non-univariate method
        cls.results_b.kalman_gain = None

        # Remove the filtered_state_cov since KFAS v1.3.1 has a bug for these
        # matrices (they are not even symmetric)
        cls.results_b.filtered_state_cov = None

        # KFAS v1.3.1 seems to compute the loglikelihood incorrectly, so we
        # correct for it here
        # (we need to add back in the constant term for all of the non-missing
        # diffuse observations for which Finf is nonsingular)
        Finf = cls.results_b.forecasts_error_diffuse_cov.T
        Finf_nonsingular_obs = np.c_[[np.diag(Finf_t) for Finf_t in Finf]] > 0
        nonmissing = ~np.isnan(cls.ssm.endog).T
        constant = (
            -0.5 * np.log(2 * np.pi) * (Finf_nonsingular_obs * nonmissing).sum(axis=1)
        )
        cls.results_b.llf_obs += constant[: cls.results_a.nobs_diffuse].sum()


# - VAR(1) -------------------------------------------------------------------


class CheckVAR1(CheckSSMResults):
    @classmethod
    def setup_class(cls, **kwargs):
        filter_univariate = kwargs.pop("filter_univariate", False)
        cls.mod, cls.ssm = model_var1(**kwargs)
        if filter_univariate:
            cls.ssm.filter_univariate = True
        cls.results_a = cls.ssm.smooth()
        cls.sim_a = simulate_without_variation(cls.ssm)
        cls.d = cls.results_a.nobs_diffuse

    def test_nobs_diffuse(self):
        assert_allclose(self.d, 1)

    def test_initialization(self):
        assert_allclose(self.results_a.initial_state_cov, 0)
        assert_allclose(self.results_a.initial_diffuse_state_cov, np.eye(2))


class TestVAR1_Approx(CheckApproximateDiffuseMixin, CheckVAR1):
    pass


class TestVAR1_KFAS(CheckKFASMixin, CheckVAR1):
    results_path = Path(current_path).joinpath("results", "results_exact_initial_var1_R.csv")


# - VAR(1) + Measurement error -----------------------------------------------


class CheckVAR1MeasurementError(CheckVAR1):
    @classmethod
    def setup_class(cls, **kwargs):
        kwargs["measurement_error"] = True
        super().setup_class(**kwargs)


class TestVAR1MeasurementError_Approx(
    CheckApproximateDiffuseMixin, CheckVAR1MeasurementError
):
    # Note: somewhat fragile, we need to increase the approximate variance to
    # 1e9 for the tests to pass at the appropriate level of precision, but
    # we cannot increase too much more than this because then we start get
    # numerical errors (e.g., 1e10 is fine but 1e11 does not pass)
    approximate_diffuse_variance = 1e9

    def test_smoothed_measurement_disturbance_cov(self):
        # Note: this test would fail here with most rtol, because
        # this is an example where the numerical errors associated with the
        # approximate method result in noticeable errors
        # term: (x is the exact method, y is the approximate method)
        # x: array([[[3.355072, 0.      ],
        #            [0.      , 4.221227]]])
        # y: array([[[ 3.355072, -0.600856],
        #            [-0.600856,  4.221227]]])
        rtol_diffuse = None
        super().test_smoothed_measurement_disturbance_cov(rtol_diffuse=rtol_diffuse)


class TestVAR1MeasurementError_KFAS(CheckKFASMixin, CheckVAR1MeasurementError):
    results_path = Path(current_path).joinpath("results", "results_exact_initial_var1_measurement_error_R.csv")


# - VAR(1) + Missing data ----------------------------------------------------


class CheckVAR1Missing(CheckVAR1):
    @classmethod
    def setup_class(cls, **kwargs):
        levels = macrodata[["realgdp", "realcons"]]
        endog = np.log(levels).iloc[:21].diff().iloc[1:] * 400
        endog.iloc[0:5, 0] = np.nan
        endog.iloc[8:12, :] = np.nan
        kwargs["endog"] = endog

        super().setup_class(**kwargs)

    def test_nobs_diffuse(self):
        assert_allclose(self.d, 2)


class TestVAR1Missing_Approx(CheckApproximateDiffuseMixin, CheckVAR1Missing):
    # Note: somewhat fragile, we need to increase the approximate variance to
    # 1e10 for the tests to pass at the appropriate level of precision, but
    # we cannot increase it any more than this because then we start get
    # numerical errors (e.g., 1e11 does not pass)
    approximate_diffuse_variance = 1e10

    def test_smoothed_state_cov(self):
        # Note: this test would fail here with essentially any rtol, because
        # this is an example where the numerical errors associated with the
        # approximate method result in extreme errors: here a negative variance
        # term: (x is the exact method, y is the approximate method)
        # x: array([[[ 5.601218e+01,  0.000000e+00],
        #            [ 0.000000e+00,  0.000000e+00]],
        # ...
        # y: array([[[-12.083676,   0.      ],
        #            [  0.      ,   0.      ]],
        rtol_diffuse = None
        super().test_smoothed_state_cov(rtol_diffuse=rtol_diffuse)


class TestVAR1Missing_KFAS(CheckKFASMixin, CheckVAR1Missing):
    results_path = Path(current_path).joinpath("results", "results_exact_initial_var1_missing_R.csv")

    def test_forecasts_error_cov(self):
        # TODO: fails for the general version of forecasts_error_cov because
        # (1) the routines in kalman_filter.py fill in values for all variables
        # regardless of missing status and also it uses the multivariate
        # approach rather than the univariate approach, and (2) KFAS fills in
        # values for all variables regardless of missing status (but does use
        # the univariate method).
        # Here we remove the off-diagonal elements so that the test passes (but
        # note that this is **not** a general solution since it depends on
        # which variables are missing).
        bak = self.results_a.forecasts_error_cov[:]
        self.results_a.forecasts_error_cov[0, 1, :] = 0
        self.results_a.forecasts_error_cov[1, 0, :] = 0
        super().test_forecasts_error_cov()
        self.results_a.forecasts_error_cov = bak


# - VAR(1) + Mixed stationary / diffuse initialization -----------------------


class CheckVAR1Mixed(CheckVAR1):
    @classmethod
    def setup_class(cls, **kwargs):
        k_states = 2

        init = Initialization(k_states)
        init.set(0, "diffuse")
        init.set(1, "stationary")

        if kwargs.pop("approx", False):
            init_approx = Initialization(k_states)
            init_approx.set(0, "approximate_diffuse")
            init_approx.set(1, "stationary")
            kwargs["init_approx"] = init_approx

        super().setup_class(init=init, **kwargs)

    def test_nobs_diffuse(self):
        assert_allclose(self.d, 1)

    def test_initialization(self):
        stationary_init = 3.5714285714285716
        assert_allclose(self.results_a.initial_state_cov, np.diag([0, stationary_init]))
        assert_allclose(self.results_a.initial_diffuse_state_cov, np.diag([1, 0]))


class TestVAR1Mixed_Approx(CheckVAR1Mixed, CheckApproximateDiffuseMixin, CheckVAR1):
    @classmethod
    def setup_class(cls, **kwargs):
        kwargs["approx"] = True
        super().setup_class(**kwargs)

    def test_initialization_approx(self):
        stationary_init = 3.5714285714285716
        kappa = self.approximate_diffuse_variance
        assert_allclose(
            self.results_b.initial_state_cov, np.diag([kappa, stationary_init])
        )
        assert_equal(self.results_b.initial_diffuse_state_cov, None)


class TestVAR1Mixed_KFAS(CheckVAR1Mixed, CheckKFASMixin, CheckVAR1):
    # TODO: fails
    results_path = Path(current_path).joinpath("results", "results_exact_initial_var1_mixed_R.csv")

    # TODO: KFAS disagrees for the diffuse observations for all of these
    # states, but it appears that they have a bug (e.g., since the approximate
    # diffuse case agrees with us), so we should double-check against a third
    # package (RATS?)
    def test_predicted_state(self):
        super().test_predicted_state(rtol_diffuse=np.inf)

    def test_filtered_state(self):
        super().test_filtered_state(rtol_diffuse=np.inf)

    def test_smoothed_state(self):
        super().test_smoothed_state(rtol_diffuse=np.inf)


# - DFM ----------------------------------------------------------------------


class CheckDFM(CheckSSMResults):
    @classmethod
    def setup_class(cls, **kwargs):
        filter_univariate = kwargs.pop("filter_univariate", False)
        cls.mod, cls.ssm = model_dfm(**kwargs)
        if filter_univariate:
            cls.ssm.filter_univariate = True
        cls.results_a = cls.ssm.smooth()
        cls.sim_a = simulate_without_variation(cls.ssm)
        cls.d = cls.results_a.nobs_diffuse

    def test_nobs_diffuse(self):
        assert_allclose(self.d, 2)

    def test_initialization(self):
        assert_allclose(self.results_a.initial_state_cov, 0)
        assert_allclose(self.results_a.initial_diffuse_state_cov, np.eye(2))


class TestDFM_Approx(CheckApproximateDiffuseMixin, CheckDFM):
    # Note: somewhat fragile, we need to increase the approximate variance to
    # 5e10 for the tests to pass at the appropriate level of precision, but
    # we cannot increase it too much more than this because then we start get
    # numerical errors (e.g., 1e11 works but 1e12 does not pass)
    approximate_diffuse_variance = 5e10


class TestDFM_KFAS(CheckKFASMixin, CheckDFM):
    results_path = Path(current_path).joinpath("results", "results_exact_initial_dfm_R.csv")

    # TODO: KFAS disagrees for the diffuse observations for all of these
    # states, but it appears that they have a bug (e.g., since the approximate
    # diffuse case agrees with us), so we should double-check against a third
    # package (RATS?)
    def test_predicted_state(self):
        super().test_predicted_state(rtol_diffuse=np.inf)

    def test_filtered_state(self):
        super().test_filtered_state(rtol_diffuse=np.inf)

    def test_smoothed_state(self):
        super().test_smoothed_state(rtol_diffuse=np.inf)


# - DFM + Collapsed ----------------------------------------------------------


class CheckDFMCollapsed(CheckSSMResults):
    @classmethod
    def setup_class(cls, **kwargs):
        filter_univariate = kwargs.pop("filter_univariate", True)
        cls.mod, cls.ssm = model_dfm(factor_order=1, **kwargs)
        if filter_univariate:
            cls.ssm.filter_univariate = True
        cls.ssm.filter_collapsed = True
        cls.results_a = cls.ssm.smooth()
        cls.sim_a = simulate_without_variation(cls.ssm)
        cls.d = cls.results_a.nobs_diffuse

    def test_nobs_diffuse(self):
        assert_allclose(self.d, 1)

    def test_initialization(self):
        assert_allclose(self.results_a.initial_state_cov, 0)
        assert_allclose(self.results_a.initial_diffuse_state_cov, np.eye(1))


class TestDFMCollapsed_Approx(CheckApproximateDiffuseMixin, CheckDFMCollapsed):
    # Note: somewhat fragile, we need to increase the approximate variance to
    # 1e9 for the tests to pass at the appropriate level of precision, but
    # we cannot increase it too much more than this because then we start get
    # numerical errors (e.g., 1e10 does not pass)
    approximate_diffuse_variance = 1e9


# - TODO: additional tests ---------------------------------------------------
# - Local level model, above
# - Local linear trend model, above
# - Common level model, above
# - multivariate test with non-diagonal observation covariance matrix
# - simulation smoother


@pytest.mark.xfail(
    reason="Exact diffuse initialization of an irrelevant state is not stable",
    raises=AssertionError,
    strict=True,
)
def test_irrelevant_state():
    # This test records a case in which exact diffuse initialization leads to
    # numerical problems, because the existence of an irrelevant state
    # initialized as diffuse means that there is never a transition to the
    # usual Kalman filter.
    endog = macrodata.infl

    spec = {
        "freq_seasonal": [{"period": 8, "harmonics": 6}, {"period": 36, "harmonics": 6}]
    }

    # Approximate diffuse version
    mod = UnobservedComponents(endog, "llevel", **spec)
    mod.ssm.initialization = Initialization(mod.k_states, "approximate_diffuse")
    res = mod.smooth([3.4, 7.2, 0.01, 0.01])

    # Exact diffuse version
    mod2 = UnobservedComponents(endog, "llevel", **spec)
    mod2.ssm.filter_univariate = True
    mod2.ssm.initialization = Initialization(mod2.k_states, "diffuse")
    # The model has a loglikelihood burn and, here, an exact diffuse initialization
    with pytest.warns(ModelWarning, match="Care should be used when applying"):
        res2 = mod2.smooth([3.4, 7.2, 0.01, 0.01])

    # Check that e.g., the filtered state for the level is equal
    assert_allclose(res.filtered_state[0, 25:], res2.filtered_state[0, 25:], atol=1e-5)


def test_nondiagonal_obs_cov():
    # All diffuse handling is done using the univariate filtering approach,
    # even if the usual multivariate filtering method is being used for the
    # other periods. This means that if the observation covariance matrix is
    # not a diagonal matrix during the diffuse periods, we need to transform
    # the observation equation as we would if we were using the univariate
    # filter.

    # The univariate filter diagonalizes the non-diagonal obs_cov of TVSS, both
    # when it is used for the diffuse periods only and for all periods
    msg = "The univariate filtering approach diagonalized"
    mod = TVSS(np.zeros((10, 2)))
    with pytest.warns(OutputWarning, match=msg):
        res1 = mod.smooth([])
    mod.ssm.filter_univariate = True
    with pytest.warns(OutputWarning, match=msg):
        res2 = mod.smooth([])

    atol = 0.002 if PLATFORM_WIN else 1e-5
    rtol = 0.002 if PLATFORM_WIN else 1e-4
    # Here we'll just test a few values
    assert_allclose(res1.llf, res2.llf, rtol=rtol, atol=atol)
    assert_allclose(res1.forecasts[0], res2.forecasts[0], rtol=rtol, atol=atol)
    assert_allclose(res1.filtered_state, res2.filtered_state, rtol=rtol, atol=atol)
    assert_allclose(
        res1.filtered_state_cov, res2.filtered_state_cov, rtol=rtol, atol=atol
    )
    assert_allclose(res1.smoothed_state, res2.smoothed_state, rtol=rtol, atol=atol)
    assert_allclose(
        res1.smoothed_state_cov, res2.smoothed_state_cov, rtol=rtol, atol=atol
    )


def _bivariate_diffuse_model(obs_cov):
    # Two observed series and two states, both states exact diffuse
    rng = np.random.default_rng(86420)
    endog = rng.standard_normal((20, 2))
    mod = KalmanSmoother(np.ascontiguousarray(endog), k_states=2)
    mod["design"] = np.array([[1.0, 0.2], [0.3, 1.0]])
    mod["transition"] = np.array([[0.5, 0.1], [0.0, 0.3]])
    mod["selection"] = np.eye(2)
    mod["state_cov"] = np.eye(2)
    mod["obs_cov"] = obs_cov
    mod.initialize_diffuse()
    return mod


def test_filtered_timing_exact_diffuse_raises():
    mod = _bivariate_diffuse_model(np.eye(2))
    mod.timing_init_filtered = True
    match = 'Cannot use alternate \\("filtered"\\) timing with exact diffuse'
    with pytest.raises(NotImplementedError, match=match):
        mod.filter()


def test_exact_diffuse_negative_forecast_variance_clipped():
    # In the first period P_* = 0, so the non-diffuse forecast variance of the
    # first series is F_* = Z_1 P_* Z_1' + H_11 = -1. It is set to zero, so
    # the update leaves P_* = 0 and the second series has F_* = H_22.
    mod = _bivariate_diffuse_model(np.diag([-1.0, 1.0]))
    res = mod.filter()
    assert res.nobs_diffuse == 1
    # atol: zero by construction; without the clipping it would be -1
    assert_allclose(res.forecasts_error_cov[0, 0, 0], 0.0, atol=1e-12)
    assert_allclose(res.forecasts_error_cov[1, 1, 0], 1.0)


def _exact_diffuse_posterior_cov(mod, diffuse):
    # Joint posterior covariance matrix of the states (stacked by period),
    # with the states written as linear functions of theta = (alpha_1, eta_1,
    # ..., eta_{n-1}); the states in `diffuse` have prior precision zero, the
    # others the inverse of their block of the initial state covariance
    # matrix (a known initialization: constants do not matter here)
    ssm = mod.ssm
    nobs, k_states, k_posdef = mod.nobs, mod.k_states, ssm.k_posdef

    def matrix(name, t):
        value = getattr(ssm, name)
        return value[..., t if value.shape[-1] > 1 else 0]

    n_theta = k_states + (nobs - 1) * k_posdef
    states = np.zeros((nobs, k_states, n_theta))
    states[0, :, :k_states] = np.eye(k_states)
    for t in range(nobs - 1):
        start = k_states + t * k_posdef
        states[t + 1] = matrix("transition", t) @ states[t]
        states[t + 1, :, start : start + k_posdef] += matrix("selection", t)
    precision = np.zeros((n_theta, n_theta))
    known = [i for i in range(k_states) if i not in diffuse]
    init_cov = ssm.initialization(model=ssm)[2]
    precision[np.ix_(known, known)] = np.linalg.inv(init_cov[np.ix_(known, known)])
    for t in range(nobs - 1):
        start = k_states + t * k_posdef
        block = slice(start, start + k_posdef)
        precision[block, block] = np.linalg.inv(matrix("state_cov", t))
    for t in range(nobs):
        observed = ~np.isnan(mod.endog[t])
        design = matrix("design", t)[observed] @ states[t]
        obs_cov = matrix("obs_cov", t)[np.ix_(observed, observed)]
        precision += design.T @ np.linalg.solve(obs_cov, design)
    theta_cov = np.linalg.inv(precision)
    stacked = states.reshape(nobs * k_states, n_theta)
    return stacked @ theta_cov @ stacked.T


def _diffuse_autocov_model(case):
    rng = np.random.default_rng(1825)
    nobs = 12
    if case == "factor-lags":
        # Like a factor in DynamicFactorMQ with more lags in the state than its
        # AR order (quarterly data): a singular transition matrix and fewer
        # shocks than states. The factor and its first lag are diffuse.
        endog = rng.standard_normal((nobs, 3))
        endog[0, 1:] = np.nan
        mod = MLEModel(endog, k_states=3, k_posdef=1)
        mod["design"] = [[1.0, 0.0, 0.0], [0.8, 0.4, 0.0], [0.5, 0.0, 0.3]]
        mod["obs_cov"] = np.diag([0.6, 0.9, 1.2])
        mod["transition"] = [[0.5, 0.3, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]
        mod["selection"] = [[1.0], [0.0], [0.0]]
        mod["state_cov"] = [[1.0]]
        init = Initialization(3)
        init.set((0, 2), "diffuse")
        init.set((2, 3), "known", constant=[0.0], stationary_cov=[[1.0]])
        mod.ssm.initialization = init
        return mod, [0, 1]
    k_endog = 2 if case == "bivariate" else 1
    endog = rng.standard_normal((nobs, k_endog)).cumsum(axis=0)
    if case in ("missing", "time-varying"):
        endog[1] = np.nan
    if case == "bivariate":
        endog[1, 1] = np.nan
    mod = MLEModel(endog, k_states=3, k_posdef=3)
    # With two series, both observations of the first period are diffuse
    mod["design"] = [[1.0, 0.0, 1.0], [0.5, 1.0, 0.0]][:k_endog]
    mod["obs_cov"] = np.diag([0.7, 0.4][:k_endog])
    mod["transition"] = [[1.0, 1.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 0.6]]
    mod["selection"] = np.eye(3)
    state_cov = np.diag([0.5, 0.2, 0.8])
    if case == "time-varying":
        state_cov = state_cov[..., None] * np.linspace(0.5, 1.5, nobs)
    mod["state_cov"] = state_cov
    # A local linear trend (diffuse) and a stationary AR(1) (known), except
    # with two series and in the first case, where all states are diffuse
    init = Initialization(3)
    if case in ("diffuse", "bivariate"):
        init.set(None, "diffuse")
        diffuse = [0, 1, 2]
    else:
        init.set((0, 2), "diffuse")
        init.set((2, 3), "known", constant=[0.5], stationary_cov=[[0.8 / 0.64]])
        diffuse = [0, 1]
    mod.ssm.initialization = init
    return mod, diffuse


@pytest.mark.parametrize(
    "case",
    [
        "diffuse",
        "partly-diffuse",
        "missing",
        "time-varying",
        "bivariate",
        "factor-lags",
    ],
)
def test_smoothed_state_autocov_diffuse_periods(case):
    # The smoothed state autocovariance Cov(alpha_{t+1}, alpha_t) was not
    # computed in the exact diffuse periods: it kept the values of the array
    # from the previous run (zero in a first run). It equals the joint
    # posterior covariance of the states under the exact diffuse prior.
    mod, diffuse = _diffuse_autocov_model(case)
    # Earlier runs with a known initialization (the autocovariance is computed
    # in every period) and with a diffuse initialization of all states (more
    # diffuse periods) fill the arrays
    initialization = mod.ssm.initialization
    mod.ssm.initialize_known(np.zeros(mod.k_states), np.eye(mod.k_states))
    mod.ssm.smooth()
    mod.ssm.initialize_diffuse()
    mod.ssm.smooth()
    mod.ssm.initialization = initialization
    res = mod.ssm.smooth()
    assert res.nobs_diffuse > 1

    k = mod.k_states
    posterior_cov = _exact_diffuse_posterior_cov(mod, diffuse)
    desired = np.array(
        [
            posterior_cov[(t + 1) * k : (t + 2) * k, t * k : (t + 1) * k]
            for t in range(mod.nobs - 1)
        ]
    ).transpose(1, 2, 0)
    # atol: some elements are zero in theory or several orders of magnitude
    # smaller than the largest, and carry its rounding error (about 1e-12)
    atol = 1e-10 * np.abs(desired).max()
    assert_allclose(res.smoothed_state_autocov[..., :-1], desired, rtol=1e-8, atol=atol)
    # The reference also gives the smoothed state covariance matrix
    smoothed_state_cov = np.array(
        [
            posterior_cov[t * k : (t + 1) * k, t * k : (t + 1) * k]
            for t in range(mod.nobs)
        ]
    ).transpose(1, 2, 0)
    assert_allclose(res.smoothed_state_cov, smoothed_state_cov, rtol=1e-8, atol=atol)


@pytest.mark.parametrize(
    "case",
    [
        "diffuse",
        "partly-diffuse",
        "missing",
        "time-varying",
        "bivariate",
        "factor-lags",
    ],
)
def test_diffuse_smoother_resets_diffuse_terms(case):
    # The exact diffuse smoother starts its recursions for the diffuse terms
    # (r^(1), N^(1), N^(2)) in the last diffuse period from the values in its
    # arrays, which it did not reset: values of an earlier run of the same
    # model stayed there. After a run with NaN in the state covariance matrix,
    # the smoothed state covariance matrix (and autocovariance) of later runs
    # with valid values were NaN in the diffuse periods. They equal those of a
    # new model and the exact diffuse posterior.
    mod, diffuse = _diffuse_autocov_model(case)
    initialization = mod.ssm.initialization
    state_cov = mod["state_cov"].copy()
    mod.ssm.initialize_diffuse()
    mod["state_cov"] = state_cov * np.nan
    with warnings.catch_warnings():
        # NaN values in the filter
        warnings.simplefilter("ignore", RuntimeWarning)
        mod.ssm.smooth()
    mod["state_cov"] = state_cov
    mod.ssm.initialization = initialization
    res = mod.ssm.smooth()
    assert res.nobs_diffuse > 1

    desired = _diffuse_autocov_model(case)[0].ssm.smooth()
    assert_allclose(res.smoothed_state, desired.smoothed_state, rtol=1e-12)
    assert_allclose(res.smoothed_state_cov, desired.smoothed_state_cov, rtol=1e-12)
    assert_allclose(
        res.smoothed_state_autocov, desired.smoothed_state_autocov, rtol=1e-12
    )
    k = mod.k_states
    posterior_cov = _exact_diffuse_posterior_cov(mod, diffuse)
    smoothed_state_cov = np.array(
        [
            posterior_cov[t * k : (t + 1) * k, t * k : (t + 1) * k]
            for t in range(mod.nobs)
        ]
    ).transpose(1, 2, 0)
    # atol: as in test_smoothed_state_autocov_diffuse_periods
    atol = 1e-10 * np.abs(smoothed_state_cov).max()
    assert_allclose(res.smoothed_state_cov, smoothed_state_cov, rtol=1e-8, atol=atol)


def test_diffuse_smoother_earlier_run_finite_values():
    # Finite values left in the arrays of the diffuse terms by an earlier run
    # also changed the results when the filtered diffuse state covariance
    # matrix of the last diffuse period is not zero (only the predicted one
    # of the next period is): here the second state is diffuse, never
    # observed and has no effect on the next period. The results equal those
    # of a new model.
    endog = np.random.default_rng(3305).standard_normal(10)

    def build():
        mod = MLEModel(endog, k_states=2, k_posdef=2)
        mod["design"] = [[1.0, 0.0]]
        mod["obs_cov"] = [[0.5]]
        mod["transition"] = [[0.5, 0.0], [0.0, 0.0]]
        mod["selection"] = np.eye(2)
        mod["state_cov"] = np.eye(2)
        mod.ssm.initialize_diffuse()
        return mod

    mod = build()
    # An earlier run in which the second state is observed
    mod["design"] = [[1.0, 0.3]]
    mod.ssm.smooth()
    mod["design"] = [[1.0, 0.0]]
    res = mod.ssm.smooth()
    assert res.nobs_diffuse == 1

    desired = build().ssm.smooth()
    assert_allclose(res.smoothed_state, desired.smoothed_state, rtol=1e-12)
    assert_allclose(res.smoothed_state_cov, desired.smoothed_state_cov, rtol=1e-12)


def _exact_diffuse_posterior_mean(mod, diffuse):
    # Posterior means of the states and of the state disturbances, with the
    # states written as linear functions of theta = (alpha_1, eta_1, ...,
    # eta_{n-1}) as in _exact_diffuse_posterior_cov: the states in `diffuse`
    # have prior precision zero, the others the known initial mean and
    # covariance matrix (no state or observation intercepts)
    ssm = mod.ssm
    nobs, k_states, k_posdef = mod.nobs, mod.k_states, ssm.k_posdef

    def matrix(name, t):
        value = getattr(ssm, name)
        return value[..., t if value.shape[-1] > 1 else 0]

    n_theta = k_states + (nobs - 1) * k_posdef
    states = np.zeros((nobs, k_states, n_theta))
    states[0, :, :k_states] = np.eye(k_states)
    for t in range(nobs - 1):
        start = k_states + t * k_posdef
        states[t + 1] = matrix("transition", t) @ states[t]
        states[t + 1, :, start : start + k_posdef] += matrix("selection", t)
    precision = np.zeros((n_theta, n_theta))
    known = [i for i in range(k_states) if i not in diffuse]
    init_mean, _, init_cov = ssm.initialization(model=ssm)
    prior_precision = np.linalg.inv(init_cov[np.ix_(known, known)])
    precision[np.ix_(known, known)] = prior_precision
    score = np.zeros(n_theta)
    score[known] = prior_precision @ init_mean[known]
    for t in range(nobs - 1):
        start = k_states + t * k_posdef
        block = slice(start, start + k_posdef)
        precision[block, block] = np.linalg.inv(matrix("state_cov", t))
    for t in range(nobs):
        observed = ~np.isnan(mod.endog[t])
        design = matrix("design", t)[observed] @ states[t]
        obs_cov = matrix("obs_cov", t)[np.ix_(observed, observed)]
        precision += design.T @ np.linalg.solve(obs_cov, design)
        score += design.T @ np.linalg.solve(obs_cov, mod.endog[t, observed])
    theta = np.linalg.solve(precision, score)
    smoothed_state = (states @ theta).T
    smoothed_state_disturbance = theta[k_states:].reshape(nobs - 1, k_posdef).T
    return smoothed_state, smoothed_state_disturbance


@pytest.mark.parametrize(
    "case",
    [
        "diffuse",
        "partly-diffuse",
        "missing",
        "time-varying",
        "bivariate",
        "factor-lags",
    ],
)
def test_smoothed_state_diffuse_time_varying_transition(case):
    # The time step of the exact diffuse smoother, r_{t-1} = T_{t-1}' r_t
    # (and likewise for N_t and the diffuse terms), used T_t instead of
    # T_{t-1}, so with a time-varying transition matrix the smoothed state,
    # its covariance matrix and the smoothed disturbances were wrong in every
    # diffuse period but the last. They equal the posterior moments under
    # the exact diffuse prior.
    mod, diffuse = _diffuse_autocov_model(case)
    nobs = mod.nobs
    transition = np.repeat(np.asarray(mod["transition"])[..., None], nobs, axis=2)
    if case == "factor-lags":
        transition[0, 0] = np.linspace(0.2, 0.8, nobs)
    else:
        transition[0, 1] = np.linspace(0.5, 1.5, nobs)
        transition[2, 2] = np.linspace(0.3, 0.9, nobs)
    mod["transition"] = transition
    res = mod.ssm.smooth()
    assert res.nobs_diffuse > 1

    k = mod.k_states
    posterior_cov = _exact_diffuse_posterior_cov(mod, diffuse)
    smoothed_state_cov = np.array(
        [
            posterior_cov[t * k : (t + 1) * k, t * k : (t + 1) * k]
            for t in range(nobs)
        ]
    ).transpose(1, 2, 0)
    autocov = np.array(
        [
            posterior_cov[(t + 1) * k : (t + 2) * k, t * k : (t + 1) * k]
            for t in range(nobs - 1)
        ]
    ).transpose(1, 2, 0)
    smoothed_state, smoothed_state_disturbance = _exact_diffuse_posterior_mean(
        mod, diffuse
    )
    # atol: some elements are zero in theory or several orders of magnitude
    # smaller than the largest, and carry its rounding error (about 1e-12)
    atol = 1e-10 * np.abs(smoothed_state_cov).max()
    assert_allclose(res.smoothed_state_cov, smoothed_state_cov, rtol=1e-8, atol=atol)
    assert_allclose(res.smoothed_state_autocov[..., :-1], autocov, rtol=1e-8, atol=atol)
    atol = 1e-10 * np.abs(smoothed_state).max()
    assert_allclose(res.smoothed_state, smoothed_state, rtol=1e-8, atol=atol)
    assert_allclose(
        res.smoothed_state_disturbance[:, :-1],
        smoothed_state_disturbance,
        rtol=1e-8,
        atol=atol,
    )
