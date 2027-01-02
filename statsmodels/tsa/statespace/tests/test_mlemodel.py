"""
Tests for the generic MLEModel

Author: Chad Fulton
License: Simplified-BSD
"""
from statsmodels.compat.python import PYTHON_IMPL_WASM

import contextlib
import inspect
from pathlib import Path
import re
from types import SimpleNamespace
import warnings

import numpy as np
from numpy.testing import (
    assert_allclose,
    assert_almost_equal,
    assert_equal,
)
import pandas as pd
import pytest
from scipy import stats
from scipy.linalg import solve_discrete_lyapunov

from statsmodels import option_context
from statsmodels.datasets import macrodata, nile
from statsmodels.iolib.summary import Summary
from statsmodels.regression.recursive_ls import RecursiveLS
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.tools.numdiff import approx_fprime, approx_hess3
from statsmodels.tools.sm_exceptions import (
    ConvergenceWarning,
    EstimationWarning,
    HessianInversionWarning,
    LabelMatchingWarning,
    PrecisionWarning,
    ValueWarning,
)
from statsmodels.tools.testing import warns_or_none
from statsmodels.tsa.statespace import (
    dynamic_factor,
    kalman_filter,
    kalman_smoother,
    sarimax,
    structural,
    varmax,
)
from statsmodels.tsa.statespace.initialization import (
    Initialization,
    _StationaryInitializationError,
)
from statsmodels.tsa.statespace.mlemodel import (
    MLEModel,
    MLEResults,
    MLEResultsWrapper,
)
from statsmodels.tsa.statespace.news import NewsResults
from statsmodels.tsa.statespace.tests.results import (
    results_sarimax,
    results_var_misc,
)
from statsmodels.tsa.stattools import acf

current_path = Path(__file__).resolve().parent

# Basic kwargs
kwargs = {
    "k_states": 1,
    "design": [[1]],
    "transition": [[1]],
    "selection": [[1]],
    "state_cov": [[1]],
    "initialization": "approximate_diffuse",
}


def get_dummy_mod(fit=True, pandas=False):
    # This tests time-varying parameters regression when in fact the parameters
    # are not time-varying, and in fact the regression fit is perfect
    endog = np.arange(100) * 1.0
    exog = 2 * endog

    if pandas:
        index = pd.date_range("1960-01-01", periods=100, freq="MS")
        endog = pd.Series(endog, index=index)
        exog = pd.Series(exog, index=index)

    mod = sarimax.SARIMAX(
        endog,
        exog=exog,
        order=(0, 0, 0),
        time_varying_regression=True,
        mle_regression=False,
        use_exact_diffuse=True,
    )

    if fit:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = mod.fit(disp=-1)
    else:
        res = None

    return mod, res


def test_init_matrices_time_invariant():
    # Test setting state space system matrices in __init__, with time-invariant
    # matrices
    k_endog = 2
    k_states = 3
    k_posdef = 1

    endog = np.zeros((10, 2))
    obs_intercept = np.arange(k_endog) * 1.0
    design = np.reshape(np.arange(k_endog * k_states) * 1.0, (k_endog, k_states))
    obs_cov = np.reshape(np.arange(k_endog**2) * 1.0, (k_endog, k_endog))
    state_intercept = np.arange(k_states) * 1.0
    transition = np.reshape(np.arange(k_states**2) * 1.0, (k_states, k_states))
    selection = np.reshape(np.arange(k_states * k_posdef) * 1.0, (k_states, k_posdef))
    state_cov = np.reshape(np.arange(k_posdef**2) * 1.0, (k_posdef, k_posdef))

    mod = MLEModel(
        endog,
        k_states=k_states,
        k_posdef=k_posdef,
        obs_intercept=obs_intercept,
        design=design,
        obs_cov=obs_cov,
        state_intercept=state_intercept,
        transition=transition,
        selection=selection,
        state_cov=state_cov,
    )

    assert_allclose(mod["obs_intercept"], obs_intercept)
    assert_allclose(mod["design"], design)
    assert_allclose(mod["obs_cov"], obs_cov)
    assert_allclose(mod["state_intercept"], state_intercept)
    assert_allclose(mod["transition"], transition)
    assert_allclose(mod["selection"], selection)
    assert_allclose(mod["state_cov"], state_cov)


def test_init_matrices_time_varying():
    # Test setting state space system matrices in __init__, with time-varying
    # matrices
    nobs = 10
    k_endog = 2
    k_states = 3
    k_posdef = 1

    endog = np.zeros((10, 2))
    obs_intercept = np.reshape(np.arange(k_endog * nobs) * 1.0, (k_endog, nobs))
    design = np.reshape(
        np.arange(k_endog * k_states * nobs) * 1.0, (k_endog, k_states, nobs)
    )
    obs_cov = np.reshape(np.arange(k_endog**2 * nobs) * 1.0, (k_endog, k_endog, nobs))
    state_intercept = np.reshape(np.arange(k_states * nobs) * 1.0, (k_states, nobs))
    transition = np.reshape(
        np.arange(k_states**2 * nobs) * 1.0, (k_states, k_states, nobs)
    )
    selection = np.reshape(
        np.arange(k_states * k_posdef * nobs) * 1.0, (k_states, k_posdef, nobs)
    )
    state_cov = np.reshape(
        np.arange(k_posdef**2 * nobs) * 1.0, (k_posdef, k_posdef, nobs)
    )

    mod = MLEModel(
        endog,
        k_states=k_states,
        k_posdef=k_posdef,
        obs_intercept=obs_intercept,
        design=design,
        obs_cov=obs_cov,
        state_intercept=state_intercept,
        transition=transition,
        selection=selection,
        state_cov=state_cov,
    )

    assert_allclose(mod["obs_intercept"], obs_intercept)
    assert_allclose(mod["design"], design)
    assert_allclose(mod["obs_cov"], obs_cov)
    assert_allclose(mod["state_intercept"], state_intercept)
    assert_allclose(mod["transition"], transition)
    assert_allclose(mod["selection"], selection)
    assert_allclose(mod["state_cov"], state_cov)


def test_wrapping():
    # Test the wrapping of various Representation / KalmanFilter /
    # KalmanSmoother methods / attributes
    mod, _ = get_dummy_mod(fit=False)

    # Test that we can get the design matrix
    assert_equal(mod["design", 0, 0], 2.0 * np.arange(100))

    # Test that we can set individual elements of the design matrix
    mod["design", 0, 0, :] = 2
    assert_equal(mod.ssm["design", 0, 0, :], 2)
    assert_equal(mod.ssm["design"].shape, (1, 1, 100))

    # Test that we can set the entire design matrix
    mod["design"] = [[3.0]]
    assert_equal(mod.ssm["design", 0, 0], 3.0)
    # (Now it's no longer time-varying, so only 2-dim)
    assert_equal(mod.ssm["design"].shape, (1, 1))

    # Test that we can change the following properties: loglikelihood_burn,
    # initial_variance, tolerance
    assert_equal(mod.loglikelihood_burn, 0)
    mod.loglikelihood_burn = 1
    assert_equal(mod.ssm.loglikelihood_burn, 1)

    assert_equal(mod.tolerance, mod.ssm.tolerance)
    mod.tolerance = 0.123
    assert_equal(mod.ssm.tolerance, 0.123)

    assert_equal(mod.initial_variance, 1e10)
    mod.initial_variance = 1e12
    assert_equal(mod.ssm.initial_variance, 1e12)

    # Test that we can use the following wrappers: initialization,
    # initialize_known, initialize_stationary, initialize_approximate_diffuse

    # Initialization starts off as none
    assert_equal(isinstance(mod.initialization, object), True)

    # Since the SARIMAX model may be fully stationary or may have diffuse
    # elements, it uses a custom initialization by default, but it can be
    # overridden by users
    mod.initialize_default()  # no-op here

    mod.initialize_approximate_diffuse(1e5)
    assert_equal(mod.initialization.initialization_type, "approximate_diffuse")
    assert_equal(mod.initialization.approximate_diffuse_variance, 1e5)

    mod.initialize_known([5.0], [[40]])
    assert_equal(mod.initialization.initialization_type, "known")
    assert_equal(mod.initialization.constant, [5.0])
    assert_equal(mod.initialization.stationary_cov, [[40]])

    mod.initialize_stationary()
    assert_equal(mod.initialization.initialization_type, "stationary")

    # Test that we can use the following wrapper methods: set_filter_method,
    # set_stability_method, set_conserve_memory, set_smoother_output

    # The defaults are as follows:
    assert_equal(mod.ssm.filter_method, kalman_filter.FILTER_CONVENTIONAL)
    assert_equal(mod.ssm.stability_method, kalman_filter.STABILITY_FORCE_SYMMETRY)
    assert_equal(mod.ssm.conserve_memory, kalman_filter.MEMORY_STORE_ALL)
    assert_equal(mod.ssm.smoother_output, kalman_smoother.SMOOTHER_ALL)

    # Now, create the Cython filter object and assert that they have
    # transferred correctly
    mod.ssm._initialize_filter()
    kf = mod.ssm._kalman_filter
    assert_equal(kf.filter_method, kalman_filter.FILTER_CONVENTIONAL)
    assert_equal(kf.stability_method, kalman_filter.STABILITY_FORCE_SYMMETRY)
    assert_equal(kf.conserve_memory, kalman_filter.MEMORY_STORE_ALL)
    # (the smoother object is so far not in Cython, so there is no
    # transferring)

    # Change the attributes in the model class
    mod.set_filter_method(100)
    mod.set_stability_method(101)
    mod.set_conserve_memory(102)
    mod.set_smoother_output(103)

    # Assert that the changes have occurred in the ssm class
    assert_equal(mod.ssm.filter_method, 100)
    assert_equal(mod.ssm.stability_method, 101)
    assert_equal(mod.ssm.conserve_memory, 102)
    assert_equal(mod.ssm.smoother_output, 103)

    # Assert that the changes have *not yet* occurred in the filter object
    assert_equal(kf.filter_method, kalman_filter.FILTER_CONVENTIONAL)
    assert_equal(kf.stability_method, kalman_filter.STABILITY_FORCE_SYMMETRY)
    assert_equal(kf.conserve_memory, kalman_filter.MEMORY_STORE_ALL)

    # Now, test the setting of the other two methods by resetting the
    # filter method to a valid value
    mod.set_filter_method(1)
    mod.ssm._initialize_filter()
    # Retrieve the new kalman filter object (a new object had to be created
    # due to the changing filter method)
    kf = mod.ssm._kalman_filter

    assert_equal(kf.filter_method, 1)
    assert_equal(kf.stability_method, 101)
    assert_equal(kf.conserve_memory, 102)


def test_fit_misc():
    true = results_sarimax.wpi1_stationary
    endog = np.diff(true["data"])[1:]

    mod = sarimax.SARIMAX(endog, order=(1, 0, 1), trend="c")

    # Test optim_hessian={'opg','oim','approx'}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res1 = mod.fit(
            method="ncg", disp=0, optim_hessian="opg", optim_complex_step=False
        )
        res2 = mod.fit(
            method="ncg", disp=0, optim_hessian="oim", optim_complex_step=False
        )
    # Check that the Hessians broadly result in the same optimum
    assert_allclose(res1.llf, res2.llf, rtol=1e-2)

    # Test return_params=True
    mod, _ = get_dummy_mod(fit=False)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res_params = mod.fit(disp=-1, return_params=True)

    # 5 digits necessary to accommodate 32-bit numpy/scipy with OpenBLAS 0.2.18
    assert_almost_equal(res_params, [0, 0], 5)


def _newton_model(name):
    data = macrodata.load_pandas().data
    if name == "sarimax_lgdp":
        # With the approximate diffuse initialization, the loglikelihood of this
        # model has a rounding error that is large compared with its curvature
        # near the optimum. Newton reaches the optimum but cannot meet its
        # tolerance then, so that the exact diffuse initialization is used.
        endog = np.log(data["realgdp"].to_numpy())
        return sarimax.SARIMAX(endog, order=(1, 1, 0), use_exact_diffuse=True)
    elif name.startswith("sarimax_infl"):
        return sarimax.SARIMAX(data["infl"].to_numpy(), order=(1, 0, 1), trend="c")
    else:  # "uc_infl"
        return structural.UnobservedComponents(data["infl"].to_numpy(), "llevel")


@pytest.mark.parametrize(
    "name, optim_hessian",
    [
        ("sarimax_lgdp", None),
        ("sarimax_infl", None),
        ("sarimax_infl", "oim"),
        ("sarimax_infl", "opg"),
        ("sarimax_infl_fixed", None),
        ("uc_infl", None),
    ],
)
def test_fit_newton_optimum(name, optim_hessian):
    # Newton evaluated the score and the Hessian without the flags of `fit`,
    # that is, as functions of the constrained parameters at the values of the
    # unconstrained ones, and it stopped before the optimum or failed. L-BFGS
    # with the complex-step score, which does not use the Hessian, is the
    # reference. Its default tolerances bound the agreement of the parameters
    # at about 1e-5.
    mod = _newton_model(name)
    fit_kwargs = {"disp": 0}
    start = {}
    if name == "sarimax_infl" and optim_hessian is None:
        # Newton has no line search: at the start values that SARIMAX computes
        # for this series the loglikelihood is not concave, and it cannot take
        # a step
        start = {"start_params": [0.7, 0.85, -0.5, 5.2]}
    if name.endswith("_fixed"):
        res = mod.fit_constrained(
            {"ar.L1": 0.6}, method="newton", optim_hessian=optim_hessian, **fit_kwargs
        )
        desired = mod.fit_constrained(
            {"ar.L1": 0.6}, method="lbfgs", optim_score="approx", **fit_kwargs
        )
    else:
        res = mod.fit(
            method="newton", optim_hessian=optim_hessian, **start, **fit_kwargs
        )
        desired = mod.fit(method="lbfgs", optim_score="approx", **fit_kwargs)
    assert res.mle_retvals["converged"]
    assert desired.mle_retvals["converged"]
    assert_allclose(res.llf, desired.llf, rtol=1e-8)
    assert_allclose(res.params, desired.params, rtol=1e-4)


def test_fit_newton_derivatives_at_start():
    # Newton minimizes -loglike(params, transformed=False) / nobs over the
    # unconstrained parameters. Its score and Hessian at the start are the
    # derivatives of that objective, here computed by finite differences with
    # steps that are far above the rounding error of the loglikelihood.
    mod = _newton_model("sarimax_lgdp")
    start = mod.untransform_params(mod.start_params)
    res = mod.fit(method="newton", maxiter=0, disp=0, warn_convergence=False)
    assert_allclose(res.mle_settings["start_params"], start, rtol=1e-12)

    def objective(params):
        return -mod.loglike(params, transformed=False) / mod.nobs

    score = approx_fprime(start, objective, epsilon=1e-5 * np.abs(start), centered=True)
    hessian = approx_hess3(start, objective, epsilon=1e-3 * np.abs(start))
    assert_allclose(res.mle_retvals["score"], score, rtol=1e-6)
    assert_allclose(res.mle_retvals["Hessian"], hessian, rtol=1e-4)


def _ar2_model():
    # The transformation of the AR(2) parameters has a Jacobian that is not
    # diagonal, and the burned observations make nobs - loglikelihood_burn
    # differ from nobs.
    endog = macrodata.load_pandas().data["infl"].to_numpy()
    return sarimax.SARIMAX(endog, order=(2, 0, 1), trend="c", loglikelihood_burn=3)


@pytest.mark.parametrize("average", [True, False])
def test_hessian_untransformed(average):
    # The Hessian of the loglikelihood with respect to the unconstrained
    # parameters, at the start, where the score is not zero, so that the second
    # derivatives of the transformation matter. The finite differences agree to
    # about 1e-6 here.
    mod = _ar2_model()
    params = mod.untransform_params(mod.start_params)

    def loglike(params):
        return mod.loglike(params, transformed=False)

    epsilon = 1e-4 * np.maximum(np.abs(params), 0.1)
    desired = approx_hess3(params, loglike, epsilon=epsilon)
    if average:
        desired /= mod.nobs - mod.loglikelihood_burn
    actual = mod.hessian(params, transformed=False, average=average)
    assert_allclose(actual, desired, rtol=1e-5)


def test_hessian_untransformed_opg():
    # The outer product of the scores with respect to the unconstrained
    # parameters, which are here computed by differentiating loglikeobs
    # through the transformation
    mod = _ar2_model()
    params = mod.untransform_params(mod.start_params)
    score_obs = mod.score_obs(
        params, transformed=False, approx_complex_step=False, approx_centered=True
    )
    desired = -score_obs.T @ score_obs / (mod.nobs - mod.loglikelihood_burn)
    actual = mod.hessian(params, transformed=False, method="opg")
    assert_allclose(actual, desired, rtol=1e-7)


@pytest.mark.parametrize("method", ["approx", "oim", "opg"])
def test_hessian_average(method):
    # The Hessian of the loglikelihood is its average times the number of
    # observations that are not burned
    mod = _ar2_model()
    params = mod.start_params
    average = mod.hessian(params, method=method)
    total = mod.hessian(params, method=method, average=False)
    assert_allclose(total, average * (mod.nobs - mod.loglikelihood_burn), rtol=1e-14)


def test_hessian_positional_flags():
    # The four flags can be passed positionally, as before `average` was added.
    # `average` is keyword-only, so that a fifth positional flag is one too many.
    mod = _ar2_model()
    params = mod.start_params
    desired = mod.hessian(
        params,
        transformed=True,
        method="approx",
        approx_complex_step=None,
        approx_centered=False,
    )
    actual = mod.hessian(params, True, "approx", None, False)
    assert_allclose(actual, desired, rtol=1e-14)
    with pytest.raises(TypeError, match="At most 4 flags"):
        mod.hessian(params, True, "approx", None, False, False)
    kind = inspect.signature(MLEModel.hessian).parameters["average"].kind
    assert kind is inspect.Parameter.KEYWORD_ONLY


def test_hessian_fit_flags_average():
    # fit passes the same dictionary of flags, with average False, to
    # loglike, score and hessian. Only hessian uses average.
    mod = _newton_model("sarimax_infl")
    res = mod.fit(method="newton", maxiter=0, disp=0, warn_convergence=False)
    (flags,) = res.mle_settings["fargs"]
    assert flags["average"] is False
    params = mod.untransform_params(mod.start_params)
    assert_allclose(
        mod.loglike(params, flags), mod.loglike(params, transformed=False), rtol=1e-14
    )
    assert_allclose(
        mod.score(params, flags), mod.score(params, transformed=False), rtol=1e-14
    )
    desired = mod.hessian(params, transformed=False, average=False)
    assert_allclose(mod.hessian(params, flags), desired, rtol=1e-14)
    # without an entry in the dictionary, the keyword is used
    actual = mod.hessian(params, {"transformed": False}, average=False)
    assert_allclose(actual, desired, rtol=1e-14)


@pytest.mark.parametrize("name", ["mlefit", "mle_retvals", "mle_settings"])
def test_fit_attrs_in_dir(name):
    # GH#9271: mlefit, mle_retvals and mle_settings were attached to the
    # results wrapper instead of the underlying results instance, so they
    # were reachable via attribute access but did not show up in dir(res)
    # (and therefore not in tab-completion).
    _, res = get_dummy_mod()

    # Reachable as before (no regression in attribute access)
    assert hasattr(res, name)
    # Now discoverable via dir() / tab-completion
    assert name in dir(res)
    # Because they now live on the underlying results instance
    assert name in dir(res._results)


@pytest.mark.parametrize("name", ["sarimax", "llevel"])
def test_fit_cg_optimum(name):
    # cg did not pass the flags of `fit` to the loglikelihood and the score,
    # so that it maximized the loglikelihood as a function of the constrained
    # parameters at the values of the unconstrained ones. It stopped far from
    # the optimum, and for the local level model with converged True. The
    # transformations of the parameters of these models have diagonal
    # Jacobians, so that the test does not depend on the chain rule of
    # MLEModel.score with transformed=False. Nelder-Mead, which does not use
    # the score, is the reference.
    infl = macrodata.load_pandas().data["infl"].to_numpy()
    if name == "sarimax":
        mod = sarimax.SARIMAX(infl, order=(1, 0, 1), trend="c")
    else:
        mod = structural.UnobservedComponents(infl, "llevel")
    res = mod.fit(method="cg", disp=0)
    desired = mod.fit(method="nm", maxiter=5000, xtol=1e-8, ftol=1e-10, disp=0)
    assert desired.mle_retvals["converged"]
    assert res.mle_retvals["converged"]
    # The loglikelihood is flat at the optimum, so that it agrees to second
    # order in the difference of the parameters. The parameters agree to the
    # accuracy of the solvers, about 1e-4: cg stops when the gradient of the
    # loglikelihood divided by nobs is below 1e-5. Without the flags, the
    # loglikelihood was lower by 6 and 38.
    assert_allclose(res.llf, desired.llf, rtol=1e-8)
    assert_allclose(res.params, desired.params, rtol=1e-3)


@pytest.mark.smoke
def test_score_misc():
    mod, res = get_dummy_mod()

    # Test that the score function works
    mod.score(res.params)


def test_score_hessian_invalid_method_raises():
    mod, res = get_dummy_mod()

    with pytest.raises(ValueError, match="method"):
        mod.score(res.params, method="invalid")
    with pytest.raises(ValueError, match="method"):
        mod.score_obs(res.params, method="invalid")
    with pytest.raises(ValueError, match="method"):
        mod.hessian(res.params, method="invalid")


def test_info_criteria_invalid_raises():
    mod, res = get_dummy_mod()

    with pytest.raises(ValueError, match="criteria"):
        res.info_criteria("invalid")
    with pytest.raises(ValueError, match="method"):
        res.info_criteria("aic", method="invalid")


def test_get_prediction_invalid_information_set_raises():
    mod, res = get_dummy_mod()

    with pytest.raises(ValueError, match="information_set"):
        res.get_prediction(information_set="invalid")


def test_get_smoothed_decomposition_invalid_raises():
    mod, res = get_dummy_mod()

    with pytest.raises(ValueError, match="decomposition_of"):
        res.get_smoothed_decomposition(decomposition_of="invalid")


def test_from_formula():
    with pytest.raises(NotImplementedError):
        MLEModel.from_formula(1, 2, 3)


def test_score_analytic_ar1():
    # Test the score against the analytic score for an AR(1) model with 2
    # observations
    # Let endog = [1, 0.5], params=[0, 1]
    mod = sarimax.SARIMAX([1, 0.5], order=(1, 0, 0))

    def partial_phi(phi, sigma2):
        return -0.5 * (phi**2 + 2 * phi * sigma2 - 1) / (sigma2 * (1 - phi**2))

    def partial_sigma2(phi, sigma2):
        return -0.5 * (2 * sigma2 + phi - 1.25) / (sigma2**2)

    params = np.r_[0.0, 2]

    # Compute the analytic score
    analytic_score = np.r_[
        partial_phi(params[0], params[1]), partial_sigma2(params[0], params[1])
    ]

    # Check each of the approximations, transformed parameters
    approx_cs = mod.score(params, transformed=True, approx_complex_step=True)
    assert_allclose(approx_cs, analytic_score)

    approx_fd = mod.score(params, transformed=True, approx_complex_step=False)
    assert_allclose(approx_fd, analytic_score, atol=1e-5)

    approx_fd_centered = mod.score(
        params, transformed=True, approx_complex_step=False, approx_centered=True
    )
    assert_allclose(approx_fd, analytic_score, atol=1e-5)

    harvey_cs = mod.score(
        params, transformed=True, method="harvey", approx_complex_step=True
    )
    assert_allclose(harvey_cs, analytic_score)
    harvey_fd = mod.score(
        params, transformed=True, method="harvey", approx_complex_step=False
    )
    assert_allclose(harvey_fd, analytic_score, atol=1e-5)
    harvey_fd_centered = mod.score(
        params,
        transformed=True,
        method="harvey",
        approx_complex_step=False,
        approx_centered=True,
    )
    assert_allclose(harvey_fd_centered, analytic_score, atol=1e-5)

    # Check the approximations for untransformed parameters. The analytic
    # check now comes from chain rule with the analytic derivative of the
    # transformation
    # if L* is the likelihood evaluated at untransformed parameters and
    # L is the likelihood evaluated at transformed parameters, then we have:
    # L*(u) = L(t(u))
    # and then
    # L'*(u) = L'(t(u)) * t'(u)
    def partial_transform_phi(phi):
        return -1.0 / (1 + phi**2) ** (3.0 / 2)

    def partial_transform_sigma2(sigma2):
        return 2.0 * sigma2

    uparams = mod.untransform_params(params)

    analytic_score = np.dot(
        np.diag(
            np.r_[
                partial_transform_phi(uparams[0]), partial_transform_sigma2(uparams[1])
            ]
        ),
        np.r_[partial_phi(params[0], params[1]), partial_sigma2(params[0], params[1])],
    )

    approx_cs = mod.score(uparams, transformed=False, approx_complex_step=True)
    assert_allclose(approx_cs, analytic_score)

    approx_fd = mod.score(uparams, transformed=False, approx_complex_step=False)
    assert_allclose(approx_fd, analytic_score, atol=1e-5)

    approx_fd_centered = mod.score(
        uparams, transformed=False, approx_complex_step=False, approx_centered=True
    )
    assert_allclose(approx_fd_centered, analytic_score, atol=1e-5)

    harvey_cs = mod.score(
        uparams, transformed=False, method="harvey", approx_complex_step=True
    )
    assert_allclose(harvey_cs, analytic_score)
    harvey_fd = mod.score(
        uparams, transformed=False, method="harvey", approx_complex_step=False
    )
    assert_allclose(harvey_fd, analytic_score, atol=1e-5)
    harvey_fd_centered = mod.score(
        uparams,
        transformed=False,
        method="harvey",
        approx_complex_step=False,
        approx_centered=True,
    )
    assert_allclose(harvey_fd_centered, analytic_score, atol=1e-5)

    # Check the Hessian: these approximations are not very good, particularly
    # when phi is close to 0
    params = np.r_[0.5, 1.0]

    def hessian(phi, sigma2):
        hessian = np.zeros((2, 2))
        hessian[0, 0] = (-(phi**2) - 1) / (phi**2 - 1) ** 2
        hessian[1, 0] = hessian[0, 1] = -1 / (2 * sigma2**2)
        hessian[1, 1] = (sigma2 + phi - 1.25) / sigma2**3
        return hessian

    analytic_hessian = hessian(params[0], params[1])

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        assert_allclose(
            mod._hessian_complex_step(params) * 2, analytic_hessian, atol=1e-1
        )
        assert_allclose(
            mod._hessian_finite_difference(params) * 2, analytic_hessian, atol=1e-1
        )


def _score_model(name):
    data = macrodata.load_pandas().data
    infl = data["infl"].to_numpy()
    levels = data[["realgdp", "realcons", "realinv"]].to_numpy()
    growth = 100 * np.diff(np.log(levels), axis=0)
    if name == "sarimax_arma21":
        return sarimax.SARIMAX(infl, order=(2, 0, 1), trend="c")
    elif name == "sarimax_seasonal":
        return sarimax.SARIMAX(infl, order=(1, 0, 0), seasonal_order=(2, 0, 0, 4))
    elif name == "var1":
        return varmax.VARMAX(growth[:, :2], order=(1, 0), trend="c")
    elif name == "var2":
        return varmax.VARMAX(growth[:, :2], order=(2, 0), trend="c")
    elif name == "dynamic_factor":
        return dynamic_factor.DynamicFactor(growth, k_factors=1, factor_order=2)
    else:  # "sarimax_ar1"
        return sarimax.SARIMAX(infl, order=(1, 0, 0))


def _centered_gradient(func, x):
    # Centered finite differences, with the step that balances the truncation
    # and the rounding errors
    step = np.finfo(float).eps ** (1 / 3) * np.maximum(np.abs(x), 0.1)
    grad = np.zeros_like(x)
    for i in range(len(x)):
        dx = np.zeros_like(x)
        dx[i] = step[i]
        grad[i] = (func(x + dx) - func(x - dx)) / (2 * step[i])
    return grad


_score_methods = [
    pytest.param("approx", True, False, id="approx-cs"),
    pytest.param("approx", False, False, id="approx-fd"),
    pytest.param("approx", False, True, id="approx-fd-centered"),
    pytest.param("harvey", True, False, id="harvey-cs"),
    pytest.param("harvey", False, False, id="harvey-fd"),
]


@pytest.mark.parametrize("method, approx_complex_step, approx_centered", _score_methods)
@pytest.mark.parametrize(
    "name",
    ["sarimax_arma21", "sarimax_seasonal", "var2", "dynamic_factor", "sarimax_ar1"],
)
def test_score_untransformed(name, method, approx_complex_step, approx_centered):
    # The score with respect to the unconstrained parameters u is J' g, where g
    # is the score with respect to the constrained parameters and J is the
    # Jacobian of the transformation. It was J g, which is wrong unless J is
    # symmetric. In the autoregressive parts of the first four models it is
    # not; in the AR(1) it is diagonal. The reference is the gradient of the
    # loglikelihood as a function of u, at a point away from the optimum.
    mod = _score_model(name)
    uparams = mod.untransform_params(mod.start_params) + 0.1
    actual = mod.score(
        uparams,
        transformed=False,
        method=method,
        approx_complex_step=approx_complex_step,
        approx_centered=approx_centered,
    )
    desired = _centered_gradient(
        lambda params: mod.loglike(params, transformed=False), uparams
    )
    # The errors of numerical derivatives scale with the largest element of
    # the gradient, not with each element
    assert_allclose(actual, desired, rtol=1e-5, atol=1e-4 * np.max(np.abs(desired)))


@pytest.mark.parametrize("method, approx_complex_step, approx_centered", _score_methods)
@pytest.mark.parametrize(
    "name, includes_fixed",
    [("sarimax_arma21", False), ("var1", False), ("var1", True)],
)
def test_score_untransformed_fixed_params(
    name, includes_fixed, method, approx_complex_step, approx_centered
):
    # Fixed parameters are set after the transformation, so that they do not
    # depend on the free parameters, unless `includes_fixed` is True, when all
    # of the parameters passed are transformed. In the VAR(1), the transformed
    # autoregressive coefficients depend on the error covariance, so that the
    # rows of J of the fixed coefficients must be left out.
    mod = _score_model(name)
    if name == "sarimax_arma21":
        fixed = ["ma.L1"]
    else:
        fixed = [param for param in mod.param_names if param.startswith("L1.")]
    start_params = dict(zip(mod.param_names, mod.start_params, strict=True))
    uparams = mod.untransform_params(mod.start_params) + 0.1
    if not includes_fixed:
        free = np.array(
            [i for i, param in enumerate(mod.param_names) if param not in fixed],
            dtype=int,
        )
        uparams = uparams[free]

    with mod.fix_params({param: start_params[param] for param in fixed}):
        actual = mod.score(
            uparams,
            transformed=False,
            includes_fixed=includes_fixed,
            method=method,
            approx_complex_step=approx_complex_step,
            approx_centered=approx_centered,
        )
        desired = _centered_gradient(
            lambda params: mod.loglike(
                params, transformed=False, includes_fixed=includes_fixed
            ),
            uparams,
        )
    # The errors of numerical derivatives scale with the largest element of
    # the gradient, not with each element
    assert_allclose(actual, desired, rtol=1e-5, atol=1e-4 * np.max(np.abs(desired)))


@pytest.mark.parametrize("method", ["bfgs", "lbfgs"])
def test_fit_untransformed_score_optimum(method):
    # With the wrong score, BFGS and L-BFGS stopped far from the optimum.
    # Nelder-Mead, which does not use the score, is the reference, with tight
    # tolerances. BFGS and L-BFGS stop when the score is below their default
    # tolerances, which leaves errors of about 1e-4 in the parameters. The
    # loglikelihood is flat at the optimum, so that its error is quadratic in
    # those and much smaller.
    mod = _score_model("sarimax_arma21")
    desired = mod.fit(
        method="nm", maxiter=20000, maxfun=40000, xtol=1e-10, ftol=1e-12, disp=0
    )
    res = mod.fit(method=method, optim_score="approx", disp=0)
    assert desired.mle_retvals["converged"]
    assert res.mle_retvals["converged"]
    assert_allclose(res.llf, desired.llf, rtol=1e-8)
    assert_allclose(res.params, desired.params, rtol=1e-3)


def test_cov_params():
    mod, res = get_dummy_mod()

    # Smoke test for each of the covariance types
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = mod.fit(res.params, disp=-1, cov_type="none")
        assert_equal(res.cov_kwds["description"], "Covariance matrix not calculated.")

        res = mod.fit(res.params, disp=-1, cov_type="approx")
        assert_equal(res.cov_type, "approx")
        assert_equal(
            res.cov_kwds["description"],
            "Covariance matrix calculated using numerical (complex-step) "
            "differentiation.",
        )

        res = mod.fit(res.params, disp=-1, cov_type="oim")
        assert_equal(res.cov_type, "oim")
        assert_equal(
            res.cov_kwds["description"],
            "Covariance matrix calculated using the observed information "
            "matrix (complex-step) described in Harvey (1989).",
        )

        res = mod.fit(res.params, disp=-1, cov_type="opg")
        assert_equal(res.cov_type, "opg")
        assert_equal(
            res.cov_kwds["description"],
            "Covariance matrix calculated using the outer product of "
            "gradients (complex-step).",
        )

        res = mod.fit(res.params, disp=-1, cov_type="robust")
        assert_equal(res.cov_type, "robust")
        assert_equal(
            res.cov_kwds["description"],
            "Quasi-maximum likelihood covariance matrix used for robustness "
            "to some misspecifications; calculated using the observed "
            "information matrix (complex-step) described in Harvey (1989).",
        )

        res = mod.fit(res.params, disp=-1, cov_type="robust_oim")
        assert_equal(res.cov_type, "robust_oim")
        assert_equal(
            res.cov_kwds["description"],
            "Quasi-maximum likelihood covariance matrix used for robustness "
            "to some misspecifications; calculated using the observed "
            "information matrix (complex-step) described in Harvey (1989).",
        )

        res = mod.fit(res.params, disp=-1, cov_type="robust_approx")
        assert_equal(res.cov_type, "robust_approx")
        assert_equal(
            res.cov_kwds["description"],
            "Quasi-maximum likelihood covariance matrix used for robustness "
            "to some misspecifications; calculated using numerical "
            "(complex-step) differentiation.",
        )

        with pytest.raises(NotImplementedError):
            mod.fit(res.params, disp=-1, cov_type="invalid_cov_type")


def test_transform():
    # The transforms in MLEModel are noops
    mod = MLEModel([1, 2], **kwargs)

    # Test direct transform, untransform
    assert_allclose(mod.transform_params([2, 3]), [2, 3])
    assert_allclose(mod.untransform_params([2, 3]), [2, 3])

    # Smoke test for transformation in `filter`, `update`, `loglike`,
    # `loglikeobs`
    mod.filter([], transformed=False)
    mod.update([], transformed=False)
    mod.loglike([], transformed=False)
    mod.loglikeobs([], transformed=False)

    # Note that mod is an SARIMAX instance, and the two parameters are
    # variances
    mod, _ = get_dummy_mod(fit=False)

    # Test direct transform, untransform
    assert_allclose(mod.transform_params([2, 3]), [4, 9])
    assert_allclose(mod.untransform_params([4, 9]), [2, 3])

    # Test transformation in `filter`
    res = mod.filter([2, 3], transformed=True)
    assert_allclose(res.params, [2, 3])

    res = mod.filter([2, 3], transformed=False)
    assert_allclose(res.params, [4, 9])


def test_filter():
    endog = np.array([1.0, 2.0])
    mod = MLEModel(endog, **kwargs)

    # Test return of ssm object
    res = mod.filter([], return_ssm=True)
    assert_equal(isinstance(res, kalman_filter.FilterResults), True)

    # Test return of full results object
    res = mod.filter([])
    assert_equal(isinstance(res, MLEResultsWrapper), True)
    assert_equal(res.cov_type, "opg")

    # Test return of full results object, specific covariance type
    res = mod.filter([], cov_type="oim")
    assert_equal(isinstance(res, MLEResultsWrapper), True)
    assert_equal(res.cov_type, "oim")


def test_params():
    mod = MLEModel([1, 2], **kwargs)

    # By default start_params raises NotImplementedError
    with pytest.raises(NotImplementedError):
        _ = mod.start_params
    # But param names are by default an empty array
    assert_equal(mod.param_names, [])

    # We can set them in the object if we want
    mod._start_params = [1]
    mod._param_names = ["a"]

    assert_equal(mod.start_params, [1])
    assert_equal(mod.param_names, ["a"])


def check_results(pandas):
    mod, res = get_dummy_mod(pandas=pandas)

    # Test fitted values
    assert_almost_equal(res.fittedvalues[2:], mod.endog[2:].squeeze())

    # Test residuals
    assert_almost_equal(res.resid[2:], np.zeros(mod.nobs - 2))

    # Test loglikelihood_burn
    assert_equal(res.loglikelihood_burn, 0)


def test_results():
    check_results(pandas=False)
    check_results(pandas=True)


def test_predict():
    dates = pd.date_range(start="1980-01-01", end="1981-01-01", freq="YS")
    endog = pd.Series([1, 2], index=dates)
    mod = MLEModel(endog, **kwargs)
    res = mod.filter([])

    # Test that predict with start=None, end=None does prediction with full
    # dataset
    predict = res.predict()
    assert_equal(predict.shape, (mod.nobs,))
    assert_allclose(res.get_prediction().predicted_mean, predict)

    # Test a string value to the dynamic option
    assert_allclose(res.predict(dynamic="1981-01-01"), res.predict())

    # Test an invalid date string value to the dynamic option
    # with pytest.raises(ValueError, res.predict, dynamic='1982-01-01')

    # Test for passing a string to predict when dates are not set
    mod = MLEModel([1, 2], **kwargs)
    res = mod.filter([])
    with pytest.raises(KeyError):
        res.predict(dynamic="string")


def test_forecast():
    # Numpy
    mod = MLEModel([1, 2], **kwargs)
    res = mod.filter([])
    forecast = res.forecast(steps=10)
    assert_allclose(forecast, np.ones((10,)) * 2)
    assert_allclose(res.get_forecast(steps=10).predicted_mean, forecast)

    # Pandas
    index = pd.date_range("1960-01-01", periods=2, freq="MS")
    mod = MLEModel(pd.Series([1, 2], index=index), **kwargs)
    res = mod.filter([])
    assert_allclose(res.forecast(steps=10), np.ones((10,)) * 2)
    assert_allclose(res.forecast(steps="1960-12-01"), np.ones((10,)) * 2)
    assert_allclose(res.get_forecast(steps=10).predicted_mean, np.ones((10,)) * 2)


def test_summary():
    dates = pd.date_range(start="1980-01-01", end="1984-01-01", freq="YS")
    endog = pd.Series([1, 2, 3, 4, 5], index=dates)
    mod = MLEModel(endog, **kwargs)
    res = mod.filter([])

    # Get the summary
    txt = str(res.summary())

    # Test res.summary when the model has dates
    assert_equal(re.search(r"Sample:\s+01-01-1980", txt) is not None, True)
    assert_equal(re.search(r"\s+- 01-01-1984", txt) is not None, True)

    # Test res.summary when `model_name` was not provided
    assert_equal(re.search(r"Model:\s+MLEModel", txt) is not None, True)

    # Smoke test that summary still works when diagnostic tests fail
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res.filter_results._standardized_forecasts_error[:] = np.nan
        res.summary()
        res.filter_results._standardized_forecasts_error = 1
        res.summary()
        res.filter_results._standardized_forecasts_error = "a"
        res.summary()


def test_summary_after_remove_data():
    # summary() must still work after remove_data() has been called
    dates = pd.date_range(start="1980-01-01", end="1984-01-01", freq="YS")
    endog = pd.Series([1, 2, 3, 4, 5], index=dates)
    mod = MLEModel(endog, **kwargs)
    res = mod.filter([])

    assert isinstance(res.summary(), Summary)
    res.remove_data()
    assert isinstance(res.summary(), Summary)


def check_endog(endog, nobs=2, k_endog=1, **kwargs):
    # create the model
    mod = MLEModel(endog, **kwargs)
    # the data directly available in the model is the statsmodels version of
    # the data; it should be 2-dim, C-contiguous, long-shaped:
    # (nobs, k_endog) == (2, 1)
    assert_equal(mod.endog.ndim, 2)
    assert_equal(mod.endog.flags["C_CONTIGUOUS"], True)
    assert_equal(mod.endog.shape, (nobs, k_endog))
    # the data in the `ssm` object is the state space version of the data; it
    # should be 2-dim, F-contiguous, wide-shaped (k_endog, nobs) == (1, 2)
    # and it should share data with mod.endog
    assert_equal(mod.ssm.endog.ndim, 2)
    assert_equal(mod.ssm.endog.flags["F_CONTIGUOUS"], True)
    assert_equal(mod.ssm.endog.shape, (k_endog, nobs))
    if mod.ssm.endog.base.ndim > 1:
        assert mod.ssm.endog.base is mod.endog or not mod.endog.flags.writeable
    else:
        # Added to handle changes in numpy where shape cannot be assigned to
        # Even though array is no copy, the reshaped array is a new object
        np.testing.assert_equal(mod.ssm.endog.base, mod.endog.ravel())
    return mod


def test_basic_endog():
    # Test various types of basic python endog inputs (e.g., lists, scalars...)

    # Check cannot call with non-array_like
    # fails due to checks in statsmodels base classes
    with pytest.raises(ValueError):
        MLEModel(endog=1, k_states=1)
    with pytest.raises(ValueError):
        MLEModel(endog="a", k_states=1)
    with pytest.raises(ValueError):
        MLEModel(endog=True, k_states=1)

    # Check behavior with different types
    mod = MLEModel([1], **kwargs)
    res = mod.filter([])
    assert_equal(res.filter_results.endog, [[1]])

    mod = MLEModel([1.0], **kwargs)
    res = mod.filter([])
    assert_equal(res.filter_results.endog, [[1]])

    mod = MLEModel([True], **kwargs)
    res = mod.filter([])
    assert_equal(res.filter_results.endog, [[1]])

    # raises error due to inability coerce string to numeric
    with pytest.raises(ValueError, match="could not convert string to float"):
        MLEModel(["a"], **kwargs)

    # Check that a different iterable tpyes give the expected result
    endog = [1.0, 2.0]
    mod = check_endog(endog, **kwargs)
    mod.filter([])

    endog = [[1.0], [2.0]]
    mod = check_endog(endog, **kwargs)
    mod.filter([])

    endog = (1.0, 2.0)
    mod = check_endog(endog, **kwargs)
    mod.filter([])


def test_numpy_endog():
    # Test various types of numpy endog inputs

    # Check behavior of the link maintained between passed `endog` and
    # `mod.endog` arrays
    endog = np.array([1.0, 2.0])
    mod = MLEModel(endog, **kwargs)
    assert_equal(mod.endog.base is not mod.data.orig_endog, True)
    assert_equal(mod.endog.base is not endog, True)
    assert_equal(mod.data.orig_endog.base is not endog, True)
    endog[0] = 2
    # there is no link to mod.endog
    assert_equal(mod.endog, np.r_[1, 2].reshape(2, 1))
    # there remains a link to mod.data.orig_endog
    assert_equal(mod.data.orig_endog, endog)

    # Check behavior with different memory layouts / shapes

    # Example  (failure): 0-dim array
    endog = np.array(1.0)
    # raises error due to len(endog) failing in statsmodels base classes
    with pytest.raises(TypeError):
        check_endog(endog, **kwargs)

    # Example : 1-dim array, both C- and F-contiguous, length 2
    endog = np.array([1.0, 2.0])
    assert_equal(endog.ndim, 1)
    assert_equal(endog.flags["C_CONTIGUOUS"], True)
    assert_equal(endog.flags["F_CONTIGUOUS"], True)
    assert_equal(endog.shape, (2,))
    mod = check_endog(endog, **kwargs)
    mod.filter([])

    # Example : 2-dim array, C-contiguous, long-shaped: (nobs, k_endog)
    endog = np.array([1.0, 2.0]).reshape(2, 1)
    assert_equal(endog.ndim, 2)
    assert_equal(endog.flags["C_CONTIGUOUS"], True)
    # On newer numpy (>= 0.10), this array is (rightly) both C and F contiguous
    # assert_equal(endog.flags['F_CONTIGUOUS'], False)
    assert_equal(endog.shape, (2, 1))
    mod = check_endog(endog, **kwargs)
    mod.filter([])

    # Example : 2-dim array, C-contiguous, wide-shaped: (k_endog, nobs)
    endog = np.array([1.0, 2.0]).reshape(1, 2)
    assert_equal(endog.ndim, 2)
    assert_equal(endog.flags["C_CONTIGUOUS"], True)
    # On newer numpy (>= 0.10), this array is (rightly) both C and F contiguous
    # assert_equal(endog.flags['F_CONTIGUOUS'], False)
    assert_equal(endog.shape, (1, 2))
    # raises error because arrays are always interpreted as
    # (nobs, k_endog), which means that k_endog=2 is incompatibile with shape
    # of design matrix (1, 1)
    with pytest.raises(ValueError):
        check_endog(endog, **kwargs)

    # Example : 2-dim array, F-contiguous, long-shaped (nobs, k_endog)
    endog = np.array([1.0, 2.0]).reshape(1, 2).transpose()
    assert_equal(endog.ndim, 2)
    # On newer numpy (>= 0.10), this array is (rightly) both C and F contiguous
    # assert_equal(endog.flags['C_CONTIGUOUS'], False)
    assert_equal(endog.flags["F_CONTIGUOUS"], True)
    assert_equal(endog.shape, (2, 1))
    mod = check_endog(endog, **kwargs)
    mod.filter([])

    # Example : 2-dim array, F-contiguous, wide-shaped (k_endog, nobs)
    endog = np.array([1.0, 2.0]).reshape(2, 1).transpose()
    assert_equal(endog.ndim, 2)
    # On newer numpy (>= 0.10), this array is (rightly) both C and F contiguous
    # assert_equal(endog.flags['C_CONTIGUOUS'], False)
    assert_equal(endog.flags["F_CONTIGUOUS"], True)
    assert_equal(endog.shape, (1, 2))
    # raises error because arrays are always interpreted as
    # (nobs, k_endog), which means that k_endog=2 is incompatibile with shape
    # of design matrix (1, 1)
    with pytest.raises(ValueError):
        check_endog(endog, **kwargs)

    # Example  (failure): 3-dim array
    endog = np.array([1.0, 2.0]).reshape(2, 1, 1)
    # raises error due to direct ndim check in statsmodels base classes
    with pytest.raises(ValueError):
        check_endog(endog, **kwargs)

    # Example : np.array with 2 columns
    # Update kwargs for k_endog=2
    kwargs2 = {
        "k_states": 1,
        "design": [[1], [0.0]],
        "obs_cov": [[1, 0], [0, 1]],
        "transition": [[1]],
        "selection": [[1]],
        "state_cov": [[1]],
        "initialization": "approximate_diffuse",
    }
    endog = np.array([[1.0, 2.0], [3.0, 4.0]])
    mod = check_endog(endog, k_endog=2, **kwargs2)
    mod.filter([])


def test_pandas_endog():
    # Test various types of pandas endog inputs (e.g., TimeSeries, etc.)

    # Example (failure): pandas.Series, no dates
    endog = pd.Series([1.0, 2.0])
    # raises error due to no dates
    warnings.simplefilter("always")
    # with pytest.raises(ValueError, check_endog, endog, **kwargs)

    # Example : pandas.Series
    dates = pd.date_range(start="1980-01-01", end="1981-01-01", freq="YS")
    endog = pd.Series([1.0, 2.0], index=dates)
    mod = check_endog(endog, **kwargs)
    mod.filter([])

    # Example : pandas.Series, string datatype
    endog = pd.Series(["a", "b"], index=dates)
    # raises error due to direct type casting check in statsmodels base classes
    with pytest.raises(ValueError):
        check_endog(endog, **kwargs)

    # Example : pandas.Series
    endog = pd.Series([1.0, 2.0], index=dates)
    mod = check_endog(endog, **kwargs)
    mod.filter([])

    # Example : pandas.DataFrame with 1 column
    endog = pd.DataFrame({"a": [1.0, 2.0]}, index=dates)
    mod = check_endog(endog, **kwargs)
    mod.filter([])

    # Example (failure): pandas.DataFrame with 2 columns
    endog = pd.DataFrame({"a": [1.0, 2.0], "b": [3.0, 4.0]}, index=dates)
    # raises error because 2-columns means k_endog=2, but the design matrix
    # set in **kwargs is shaped (1, 1)
    with pytest.raises(ValueError):
        check_endog(endog, **kwargs)

    # Check behavior of the link maintained between passed `endog` and
    # `mod.endog` arrays
    endog = pd.DataFrame({"a": [1.0, 2.0]}, index=dates)
    mod = check_endog(endog, **kwargs)
    assert_equal(mod.endog.base is not mod.data.orig_endog, True)
    assert_equal(mod.endog.base is not endog, True)
    assert_equal(mod.data.orig_endog.values.base is not endog, True)
    endog.iloc[0, 0] = 2
    # there is no link to mod.endog
    assert_equal(mod.endog, np.r_[1, 2].reshape(2, 1))
    # there remains a link to mod.data.orig_endog
    assert_allclose(mod.data.orig_endog, endog)

    # Example : pandas.DataFrame with 2 columns
    # Update kwargs for k_endog=2
    kwargs2 = {
        "k_states": 1,
        "design": [[1], [0.0]],
        "obs_cov": [[1, 0], [0, 1]],
        "transition": [[1]],
        "selection": [[1]],
        "state_cov": [[1]],
        "initialization": "approximate_diffuse",
    }
    endog = pd.DataFrame({"a": [1.0, 2.0], "b": [3.0, 4.0]}, index=dates)
    mod = check_endog(endog, k_endog=2, **kwargs2)
    mod.filter([])


def test_diagnostics():
    mod, res = get_dummy_mod()

    # Override the standardized forecasts errors to get more reasonable values
    # for the tests to run (not necessary, but prevents some annoying warnings)
    rs = np.random.RandomState(9991615)
    shape = res.filter_results._standardized_forecasts_error.shape
    res.filter_results._standardized_forecasts_error = rs.normal(size=shape)

    # Make sure method=None selects the appropriate test
    actual = res.test_normality(method=None)
    desired = res.test_normality(method="jarquebera")
    assert_allclose(actual, desired)

    with pytest.raises(ValueError, match="method"):
        res.test_normality(method="invalid")

    actual = res.test_heteroskedasticity(method=None)
    desired = res.test_heteroskedasticity(method="breakvar")
    assert_allclose(actual, desired)

    with pytest.raises(ValueError):
        res.test_heteroskedasticity(method=None, alternative="invalid")
    with pytest.raises(ValueError, match="method"):
        res.test_heteroskedasticity(method="invalid")

    actual = res.test_serial_correlation(method=None)
    desired = res.test_serial_correlation(method="ljungbox")
    assert_allclose(actual, desired)

    with pytest.raises(ValueError, match="method"):
        res.test_serial_correlation(method="invalid")

    # Smoke tests for other options
    res.test_heteroskedasticity(method=None, alternative="decreasing", use_f=False)
    res.test_serial_correlation(method="boxpierce")


@pytest.mark.parametrize(
    "kwargs, h",
    [
        ({}, 20),
        ({"subset_length": 1 / 3}, 20),
        # The fraction is of the 59 residuals after the burn, not of all 60
        ({"subset_length": 0.41}, 24),
        ({"subset_length": 12}, 12),
        ({"subset_length": 12.0}, 12),
    ],
)
def test_heteroskedasticity_subset_length(kwargs, h):
    endog = np.random.default_rng(1234).standard_normal(60).cumsum()
    res = sarimax.SARIMAX(endog, order=(1, 1, 0)).smooth([0.2, 1.0])
    assert res.loglikelihood_burn == 1

    resid = res.filter_results.standardized_forecasts_error[0, 1:]
    stat = np.sum(resid[-h:] ** 2) / np.sum(resid[:h] ** 2)
    pvalue = 2 * min(stats.f.cdf(stat, h, h), stats.f.sf(stat, h, h))
    actual = res.test_heteroskedasticity(method="breakvar", **kwargs)
    assert_allclose(actual, [[stat, pvalue]])


@pytest.mark.parametrize("subset_length", [0, -1, 2.5])
def test_heteroskedasticity_subset_length_invalid(subset_length):
    _, res = get_dummy_mod()
    with pytest.raises(ValueError, match="subset_length"):
        res.test_heteroskedasticity(method="breakvar", subset_length=subset_length)


def test_small_sample_serial_correlation_test():
    # Test the Ljung Box serial correlation test for small samples with df
    # adjustment using the Nile dataset. Ljung-Box statistic and p-value
    # are compared to R's Arima() and checkresiduals() functions in forecast
    # package:
    # library(forecast)
    # fit <- Arima(y, order=c(1,0,1), include.constant=FALSE)
    # checkresiduals(fit, lag=10)
    from statsmodels.tsa.statespace.sarimax import SARIMAX

    niledata = nile.data.load_pandas().data
    niledata.index = pd.date_range("1871-01-01", "1970-01-01", freq="YS")
    mod = SARIMAX(
        endog=niledata["volume"], order=(1, 0, 1), trend="n", freq=niledata.index.freq
    )
    res = mod.fit()

    actual = res.test_serial_correlation(method="ljungbox", lags=10, df_adjust=True)[
        0, :, -1
    ]
    assert_allclose(actual, [14.116, 0.0788], atol=1e-3)


def test_diagnostics_nile_eviews():
    # Test the diagnostic tests using the Nile dataset. Results are from
    # "Fitting State Space Models with EViews" (Van den Bossche 2011,
    # Journal of Statistical Software).
    # For parameter values, see Figure 2
    # For Ljung-Box and Jarque-Bera statistics and p-values, see Figure 5
    # The Heteroskedasticity statistic is not provided in this paper.
    niledata = nile.data.load_pandas().data
    niledata.index = pd.date_range("1871-01-01", "1970-01-01", freq="YS")

    mod = MLEModel(
        niledata["volume"],
        k_states=1,
        initialization="approximate_diffuse",
        initial_variance=1e15,
        loglikelihood_burn=1,
    )
    mod.ssm["design", 0, 0] = 1
    mod.ssm["obs_cov", 0, 0] = np.exp(9.600350)
    mod.ssm["transition", 0, 0] = 1
    mod.ssm["selection", 0, 0] = 1
    mod.ssm["state_cov", 0, 0] = np.exp(7.348705)
    res = mod.filter([])

    # Test Ljung-Box
    # Note: only 3 digits provided in the reference paper
    actual = res.test_serial_correlation(method="ljungbox", lags=10)[0, :, -1]
    assert_allclose(actual, [13.117, 0.217], atol=1e-3)

    # Test Jarque-Bera
    actual = res.test_normality(method="jarquebera")[0, :2]
    assert_allclose(actual, [0.041686, 0.979373], atol=1e-5)


def test_diagnostics_nile_durbinkoopman():
    # Test the diagnostic tests using the Nile dataset. Results are from
    # Durbin and Koopman (2012); parameter values reported on page 37; test
    # statistics on page 40
    niledata = nile.data.load_pandas().data
    niledata.index = pd.date_range("1871-01-01", "1970-01-01", freq="YS")

    mod = MLEModel(
        niledata["volume"],
        k_states=1,
        initialization="approximate_diffuse",
        initial_variance=1e15,
        loglikelihood_burn=1,
    )
    mod.ssm["design", 0, 0] = 1
    mod.ssm["obs_cov", 0, 0] = 15099.0
    mod.ssm["transition", 0, 0] = 1
    mod.ssm["selection", 0, 0] = 1
    mod.ssm["state_cov", 0, 0] = 1469.1
    res = mod.filter([])

    # Test Ljung-Box
    # Note: only 3 digits provided in the reference paper
    actual = res.test_serial_correlation(method="ljungbox", lags=9)[0, 0, -1]
    assert_allclose(actual, [8.84], atol=1e-2)

    # Test Jarque-Bera
    # Note: The book reports 0.09 for Kurtosis, because it is reporting the
    # statistic less the mean of the Kurtosis distribution (which is 3).
    norm = res.test_normality(method="jarquebera")[0]
    actual = [norm[0], norm[2], norm[3]]
    assert_allclose(actual, [0.05, -0.03, 3.09], atol=1e-2)

    # Test Heteroskedasticity
    # Note: only 2 digits provided in the book
    actual = res.test_heteroskedasticity(method="breakvar")[0, 0]
    assert_allclose(actual, [0.61], atol=1e-2)


# h: (statistic, p-values of the alternatives two-sided, increasing, decreasing)
BREAKVAR_NILE_R = {
    33: (
        0.612958710402211,
        [0.165005248706974, 0.917497375646513, 0.0825026243534871],
    ),
    20: (
        0.684773227926143,
        [0.404412764584459, 0.79779361770777, 0.20220638229223],
    ),
}


@pytest.mark.parametrize("h", list(BREAKVAR_NILE_R))
def test_heteroskedasticity_nile_r(h):
    # KFAS and lmtest::gqtest, see results/test_breakvar_nile.R
    mod = sarimax.SARIMAX(
        nile.data.load_pandas().data["volume"],
        order=(0, 1, 0),
        measurement_error=True,
        use_exact_diffuse=True,
    )
    res = mod.smooth([15099.0, 1469.1])
    statistic, pvalues = BREAKVAR_NILE_R[h]
    # The default is a third of the 99 residuals
    kwargs = {} if h == 33 else {"subset_length": h}
    for alternative, pvalue in zip(
        ["two-sided", "increasing", "decreasing"], pvalues, strict=True
    ):
        actual = res.test_heteroskedasticity("breakvar", alternative, **kwargs)[0]
        # statsmodels inverts the ratio if the alternative is a decrease
        stat = 1 / statistic if alternative == "decreasing" else statistic
        assert_allclose(actual, [stat, pvalue], rtol=1e-8)


@pytest.mark.smoke
def test_prediction_results():
    # Just smoke tests for the PredictionResults class, which is copied from
    # elsewhere in statsmodels

    mod, res = get_dummy_mod()
    predict = res.get_prediction()
    predict.summary_frame()


def test_lutkepohl_information_criteria():
    # Setup dataset, use Lutkepohl data
    dta = pd.DataFrame(
        results_var_misc.lutkepohl_data,
        columns=["inv", "inc", "consump"],
        index=pd.date_range("1960-01-01", "1982-10-01", freq="QS"),
    )

    dta["dln_inv"] = np.log(dta["inv"]).diff()
    dta["dln_inc"] = np.log(dta["inc"]).diff()
    dta["dln_consump"] = np.log(dta["consump"]).diff()

    endog = dta.loc["1960-04-01":"1978-10-01", ["dln_inv", "dln_inc", "dln_consump"]]

    # AR model - SARIMAX
    # (use loglikelihood_burn=1 to mimic conditional MLE used by Stata's var
    # command).
    true = results_var_misc.lutkepohl_ar1_lustats
    mod = sarimax.SARIMAX(
        endog["dln_inv"], order=(1, 0, 0), trend="c", loglikelihood_burn=1
    )
    res = mod.filter(true["params"])
    assert_allclose(res.llf, true["loglike"])
    # Test the Lutkepohl ICs
    # Note: for the Lutkepohl ICs, Stata only counts the AR coefficients as
    # estimated parameters for the purposes of information criteria, whereas we
    # count all parameters including scale and constant, so we need to adjust
    # for that
    aic = res.info_criteria("aic", method="lutkepohl") - 2 * 2 / res.nobs_effective
    bic = (
        res.info_criteria("bic", method="lutkepohl")
        - 2 * np.log(res.nobs_effective) / res.nobs_effective
    )
    hqic = (
        res.info_criteria("hqic", method="lutkepohl")
        - 2 * 2 * np.log(np.log(res.nobs_effective)) / res.nobs_effective
    )
    assert_allclose(aic, true["aic"])
    assert_allclose(bic, true["bic"])
    assert_allclose(hqic, true["hqic"])

    # Test the non-Lutkepohl ICs
    # Note: for the non-Lutkepohl ICs, Stata does not count the scale as an
    # estimated parameter, but does count the constant term, for the
    # purposes of information criteria, whereas we count both, so we need to
    # adjust for that
    true = results_var_misc.lutkepohl_ar1
    aic = res.aic - 2
    bic = res.bic - np.log(res.nobs_effective)
    assert_allclose(aic, true["estat_aic"])
    assert_allclose(bic, true["estat_bic"])
    aic = res.info_criteria("aic") - 2
    bic = res.info_criteria("bic") - np.log(res.nobs_effective)
    assert_allclose(aic, true["estat_aic"])
    assert_allclose(bic, true["estat_bic"])

    # Note: could also test the "dfk" (degree of freedom corrections), but not
    # really necessary since they just rescale things a bit

    # VAR model - VARMAX
    # (use loglikelihood_burn=1 to mimic conditional MLE used by Stata's var
    # command).
    true = results_var_misc.lutkepohl_var1_lustats
    mod = varmax.VARMAX(
        endog,
        order=(1, 0),
        trend="n",
        error_cov_type="unstructured",
        loglikelihood_burn=1,
    )
    res = mod.filter(true["params"])
    assert_allclose(res.llf, true["loglike"])

    # Test the Lutkepohl ICs
    # Note: for the Lutkepohl ICs, Stata only counts the AR coefficients as
    # estimated parameters for the purposes of information criteria, whereas we
    # count all parameters including the elements of the covariance matrix, so
    # we need to adjust for that
    aic = res.info_criteria("aic", method="lutkepohl") - 2 * 6 / res.nobs_effective
    bic = (
        res.info_criteria("bic", method="lutkepohl")
        - 6 * np.log(res.nobs_effective) / res.nobs_effective
    )
    hqic = (
        res.info_criteria("hqic", method="lutkepohl")
        - 2 * 6 * np.log(np.log(res.nobs_effective)) / res.nobs_effective
    )
    assert_allclose(aic, true["aic"])
    assert_allclose(bic, true["bic"])
    assert_allclose(hqic, true["hqic"])

    # Test the non-Lutkepohl ICs
    # Note: for the non-Lutkepohl ICs, Stata does not count the elements of the
    # covariance matrix as estimated parameters for the purposes of information
    # criteria, whereas we count both, so we need to adjust for that
    true = results_var_misc.lutkepohl_var1
    aic = res.aic - 2 * 6
    bic = res.bic - 6 * np.log(res.nobs_effective)
    assert_allclose(aic, true["estat_aic"])
    assert_allclose(bic, true["estat_bic"])
    aic = res.info_criteria("aic") - 2 * 6
    bic = res.info_criteria("bic") - 6 * np.log(res.nobs_effective)
    assert_allclose(aic, true["estat_aic"])
    assert_allclose(bic, true["estat_bic"])


def test_append_extend_apply_invalid():
    # Test for invalid options to append, extend, and apply
    niledata = nile.data.load_pandas().data["volume"]
    niledata.index = pd.date_range("1871-01-01", "1970-01-01", freq="YS")

    endog1 = niledata.iloc[:20]
    endog2 = niledata.iloc[20:40]

    mod = sarimax.SARIMAX(endog1, order=(1, 0, 0), concentrate_scale=True)
    res1 = mod.smooth([0.5])

    with pytest.raises(ValueError):
        res1.append(endog2, fit_kwargs={"cov_type": "approx"})
    with pytest.raises(ValueError):
        res1.extend(endog2, fit_kwargs={"cov_type": "approx"})
    with pytest.raises(ValueError):
        res1.apply(endog2, fit_kwargs={"cov_type": "approx"})

    with pytest.raises(ValueError):
        res1.append(endog2, fit_kwargs={"cov_kwds": {}})
    with pytest.raises(ValueError):
        res1.extend(endog2, fit_kwargs={"cov_kwds": {}})
    with pytest.raises(ValueError):
        res1.apply(endog2, fit_kwargs={"cov_kwds": {}})

    # Test for exception when given a different frequency
    wrong_freq = niledata.iloc[20:40]
    wrong_freq.index = pd.date_range(
        start=niledata.index[0], periods=len(wrong_freq), freq="MS"
    )
    message = (
        "Given `endog` does not have an index that extends the index of"
        " the model. Expected index frequency is"
    )
    with pytest.raises(ValueError, match=message):
        res1.append(wrong_freq)
    with pytest.raises(ValueError, match=message):
        res1.extend(wrong_freq)
    message = (
        "Given `exog` does not have an index that extends the index of"
        " the model. Expected index frequency is"
    )
    with pytest.raises(ValueError, match=message):
        res1.append(endog2, exog=wrong_freq)
    message = "The indices for endog and exog are not aligned"
    with pytest.raises(ValueError, match=message):
        res1.extend(endog2, exog=wrong_freq)

    # Test for exception when given the same frequency but not right after the
    # end of model
    not_cts = niledata.iloc[21:41]
    message = (
        "Given `endog` does not have an index that extends the index of the model.$"
    )
    with pytest.raises(ValueError, match=message):
        res1.append(not_cts)
    with pytest.raises(ValueError, match=message):
        res1.extend(not_cts)
    message = (
        "Given `exog` does not have an index that extends the index of the model.$"
    )
    with pytest.raises(ValueError, match=message):
        res1.append(endog2, exog=not_cts)
    message = "The indices for endog and exog are not aligned"
    with pytest.raises(ValueError, match=message):
        res1.extend(endog2, exog=not_cts)

    # # Test for problems with non-date indexes
    endog3 = pd.Series(niledata.iloc[:20].values)
    endog4 = pd.Series(niledata.iloc[:40].values).iloc[20:]
    mod2 = sarimax.SARIMAX(endog3, order=(1, 0, 0), exog=endog3, concentrate_scale=True)
    res2 = mod2.smooth([0.2, 0.5])

    # Test for exception when given the same frequency but not right after the
    # end of model
    not_cts = pd.Series(niledata[:41].values)[21:]
    message = (
        "Given `endog` does not have an index that extends the index of the model.$"
    )
    with pytest.raises(ValueError, match=message):
        res2.append(not_cts)
    with pytest.raises(ValueError, match=message):
        res2.extend(not_cts)
    message = (
        "Given `exog` does not have an index that extends the index of the model.$"
    )
    with pytest.raises(ValueError, match=message):
        res2.append(endog4, exog=not_cts)
    message = "The indices for endog and exog are not aligned"
    with pytest.raises(ValueError, match=message):
        res2.extend(endog4, exog=not_cts)


def test_integer_params():
    # See GH#6335
    mod = sarimax.SARIMAX(
        [1, 1, 1], order=(1, 0, 0), exog=[2, 2, 2], concentrate_scale=True
    )
    res = mod.filter([1, 0])
    # The out-of-sample periods are all missing, so the scale is 0 / 0
    with warns_or_none(RuntimeWarning, match="invalid value encountered"):
        p = res.predict(end=5, dynamic=True, exog=[3, 3, 4])
    assert_equal(p.dtype, np.float64)


def check_states_index(states, ix, predicted_ix, cols):
    predicted_cov_ix = pd.MultiIndex.from_product([predicted_ix, cols]).swaplevel()
    filtered_cov_ix = pd.MultiIndex.from_product([ix, cols]).swaplevel()
    smoothed_cov_ix = pd.MultiIndex.from_product([ix, cols]).swaplevel()

    # Predicted
    assert states.predicted.index.equals(predicted_ix)
    assert states.predicted.columns.equals(cols)

    assert states.predicted_cov.index.equals(predicted_cov_ix)
    assert states.predicted.columns.equals(cols)

    # Filtered
    assert states.filtered.index.equals(ix)
    assert states.filtered.columns.equals(cols)

    assert states.filtered_cov.index.equals(filtered_cov_ix)
    assert states.filtered.columns.equals(cols)

    # Smoothed
    assert states.smoothed.index.equals(ix)
    assert states.smoothed.columns.equals(cols)

    assert states.smoothed_cov.index.equals(smoothed_cov_ix)
    assert states.smoothed.columns.equals(cols)


def test_states_index_periodindex():
    nobs = 10
    ix = pd.period_range(start="2000", periods=nobs, freq="M")
    endog = pd.Series(np.zeros(nobs), index=ix)

    mod = sarimax.SARIMAX(endog, order=(2, 0, 0))
    res = mod.smooth([0.5, 0.1, 1.0])

    predicted_ix = pd.period_range(start=ix[0], periods=nobs + 1, freq="M")
    cols = pd.Index(["state.0", "state.1"])

    check_states_index(res.states, ix, predicted_ix, cols)


def test_states_index_dateindex():
    nobs = 10
    ix = pd.date_range(start="2000", periods=nobs, freq="ME")
    endog = pd.Series(np.zeros(nobs), index=ix)

    mod = sarimax.SARIMAX(endog, order=(2, 0, 0))
    res = mod.smooth([0.5, 0.1, 1.0])

    predicted_ix = pd.date_range(start=ix[0], periods=nobs + 1, freq="ME")
    cols = pd.Index(["state.0", "state.1"])

    check_states_index(res.states, ix, predicted_ix, cols)


def test_states_index_int64index():
    nobs = 10
    ix = pd.Index(np.arange(10))
    endog = pd.Series(np.zeros(nobs), index=ix)

    mod = sarimax.SARIMAX(endog, order=(2, 0, 0))
    res = mod.smooth([0.5, 0.1, 1.0])

    predicted_ix = pd.Index(np.arange(11))
    cols = pd.Index(["state.0", "state.1"])

    check_states_index(res.states, ix, predicted_ix, cols)


def test_states_index_rangeindex():
    nobs = 10

    # Basic range index
    ix = pd.RangeIndex(10)
    endog = pd.Series(np.zeros(nobs), index=ix)

    mod = sarimax.SARIMAX(endog, order=(2, 0, 0))
    res = mod.smooth([0.5, 0.1, 1.0])

    predicted_ix = pd.RangeIndex(11)
    cols = pd.Index(["state.0", "state.1"])

    check_states_index(res.states, ix, predicted_ix, cols)

    # More complex range index
    ix = pd.RangeIndex(2, 32, 3)
    endog = pd.Series(np.zeros(nobs), index=ix)

    mod = sarimax.SARIMAX(endog, order=(2, 0, 0))
    res = mod.smooth([0.5, 0.1, 1.0])

    predicted_ix = pd.RangeIndex(2, 35, 3)
    cols = pd.Index(["state.0", "state.1"])

    check_states_index(res.states, ix, predicted_ix, cols)


def test_invalid_kwargs():
    endog = [0, 0, 1.0]
    # Make sure we can create basic SARIMAX
    sarimax.SARIMAX(endog)
    # Now check that it raises a warning if we add an invalid keyword argument
    with pytest.raises(TypeError, match="Unknown keyword arguments"):
        sarimax.SARIMAX(endog, invalid_kwarg=True)
    # (Note: once deprectation is completed in v0.15, switch to checking for
    # a TypeError, as below)
    # with pytest.raises(TypeError, sarimax.SARIMAX, endog, invalid_kwarg=True)


def test_set_inversion_method_and_initialization_property():
    rs = np.random.RandomState(2026)
    endog = rs.standard_normal(80).cumsum()
    mod = sarimax.SARIMAX(endog, order=(1, 0, 0))

    mod.set_inversion_method(invert_lu=True)
    assert mod.ssm.invert_lu is True

    mod.set_inversion_method(inversion_method=mod.ssm.inversion_method | 0)
    assert isinstance(mod.ssm.inversion_method, int)

    # initialization is a passthrough property to ssm.initialization
    assert mod.initialization is mod.ssm.initialization

    from statsmodels.tsa.statespace.initialization import Initialization
    new_init = Initialization(mod.k_states, "diffuse")
    mod.initialization = new_init
    assert mod.ssm.initialization is new_init
    assert mod.initialization is new_init


@pytest.mark.parametrize("scale", [1e9, 1e12])
@pytest.mark.parametrize("sign", [1, -1])
def test_loglike_unconstrained_stationary_boundary(scale, sign):
    # A line search of a derivative free optimizer can try unconstrained
    # parameters that the transformation maps to unit roots. The stationary
    # covariance of the initial state does not exist then, and the Lyapunov
    # equation is singular. This made the fit of the dynamic factor model of
    # the example notebook fail with a LinAlgError on some platforms.
    rng = np.random.default_rng(78240)
    endog = rng.standard_normal((100, 4))
    mod = dynamic_factor.DynamicFactor(
        endog, k_factors=1, factor_order=2, error_order=2
    )
    params = np.full(mod.k_params, sign * scale)
    assert mod.loglike(params, transformed=False) == -np.inf
    # the filter itself still raises, and the error is a LinAlgError as before
    with pytest.raises(np.linalg.LinAlgError, match="LU decomposition"):
        mod.ssm.loglike()

    # other initializations do not use the stationary covariance
    mod.ssm.initialize_approximate_diffuse()
    assert np.isfinite(mod.loglike(params, transformed=False))


def test_loglike_stationary_init_unit_root_ar1():
    # GH#5459: at a unit root the Lyapunov solver may not raise but return a
    # negative initial state variance (-4.99e291 here). The filter then gave
    # a loglikelihood of 0.0, above that of any stationary model.
    mod = sarimax.SARIMAX(np.zeros(10))
    assert mod.loglike([1.0, 1.0]) == -np.inf
    with pytest.raises(np.linalg.LinAlgError, match="not stationary to numerical"):
        mod.filter([1.0, 1.0])
    with pytest.raises(np.linalg.LinAlgError, match="not stationary to numerical"):
        mod.ssm.loglike()

    # An explosive root is not changed here: the Lyapunov equation has a
    # solution, 1 / (1 - 1.2**2) = -1 / 0.44, although it is not a covariance
    # matrix
    res = mod.filter([1.2, 1.0])
    desired = 1 / (1 - 1.2**2)
    assert_allclose(res.filter_results.initial_state_cov, [[desired]], rtol=1e-12)


@pytest.mark.parametrize("gap", [1e-4, 1e-8, 1e-12, 1e-15])
def test_stationary_init_near_unit_root_ar1(gap):
    # Close to the unit root the stationary covariance is still computed. The
    # variance of a stationary AR(1) process with unit innovation variance is
    # 1 / (1 - phi**2), which is exact for the double precision phi. The
    # relative error of the solver was at most 2.2e-16 for these gaps (scipy
    # 1.8.1 and 1.18.1), the tolerance leaves room for other LAPACK builds.
    phi = 1 - gap
    mod = sarimax.SARIMAX(np.zeros(10))
    res = mod.filter([phi, 1.0])
    desired = 1 / ((1 - phi) * (1 + phi))
    assert_allclose(res.filter_results.initial_state_cov, [[desired]], rtol=1e-12)


@pytest.mark.parametrize(
    "ar_params",
    [
        [0.5, 0.5],
        [1.0, 0.0],
        [2.0, -1.0],
        # a complex pair of roots on the unit circle
        [2 * np.cos(0.7), -1.0],
        # roots 2 and 0.5, which are not unit roots, but their product is 1
        [2.5, -1.0],
    ],
)
def test_loglike_stationary_init_unit_root_ar2(ar_params):
    # GH#5459: loglike returned 0.0 for these AR(2) parameters, with initial
    # state variances of about -3e14 to -2e15, instead of failing. The
    # Lyapunov equation is singular if the product of two eigenvalues of the
    # transition matrix is 1.
    rng = np.random.default_rng(5459)
    mod = sarimax.SARIMAX(rng.standard_normal(200), order=(2, 0, 0))
    assert mod.loglike(np.r_[ar_params, 1.0]) == -np.inf
    with pytest.raises(np.linalg.LinAlgError, match="not stationary to numerical"):
        mod.filter(np.r_[ar_params, 1.0])

    # the loglikelihood of a stationary model is unchanged, and matches the
    # one with the initial covariance from scipy as a known initialization
    params = [0.5, 0.3, 1.0]
    llf = mod.loglike(params)
    transition = np.array([[0.5, 1.0], [0.3, 0.0]])
    cov = solve_discrete_lyapunov(transition, np.diag([1.0, 0.0]))
    mod_known = sarimax.SARIMAX(mod.endog, order=(2, 0, 0))
    mod_known.ssm.initialize_known(np.zeros(2), cov)
    assert_allclose(llf, mod_known.loglike(params), rtol=1e-12)


@pytest.mark.parametrize("gap", [1e-2, 1e-4, 1e-6])
def test_stationary_init_near_unit_root_ar2(gap):
    # The covariance of the state (y_t, phi_2 y_{t-1}) of a stationary AR(2)
    # process with unit innovation variance, from the autocovariances
    # gamma_0 = (1 - phi_2) / ((1 + phi_2) ((1 - phi_2)**2 - phi_1**2)) and
    # gamma_1 = phi_1 gamma_0 / (1 - phi_2). With phi_2 = 0.5 - gap, gamma_0 is
    # about 0.33 / gap. The relative error of the solver was at most 5.1e-10
    # for these gaps (scipy 1.8.1 and 1.18.1), and it grows as the gap shrinks:
    # it is 5.3e-8 for a gap of 1e-8.
    phi1, phi2 = 0.5, 0.5 - gap
    gamma0 = (1 - phi2) / ((1 + phi2) * ((1 - phi2) ** 2 - phi1**2))
    gamma1 = phi1 * gamma0 / (1 - phi2)
    desired = np.array(
        [[gamma0, phi2 * gamma1], [phi2 * gamma1, phi2**2 * gamma0]]
    )
    mod = sarimax.SARIMAX(np.zeros(10), order=(2, 0, 0))
    res = mod.filter([phi1, phi2, 1.0])
    assert_allclose(res.filter_results.initial_state_cov, desired, rtol=1e-8)
    assert np.isfinite(mod.loglike([phi1, phi2, 1.0]))


def test_loglike_stationary_init_unit_root_block():
    # Only the states with a stationary initialization are checked: here the
    # first state is a diffuse random walk and the second is an AR(1)
    endog = np.random.default_rng(5459).standard_normal(50)
    mod = MLEModel(endog, k_states=2, k_posdef=2)
    mod["design"] = [1.0, 1.0]
    mod["selection"] = np.eye(2)
    mod["state_cov"] = np.eye(2)
    mod["obs_cov"] = [[1.0]]
    init = Initialization(2)
    init.set(0, "diffuse")
    init.set(1, "stationary")
    mod.ssm.initialization = init

    mod["transition"] = np.diag([1.0, 0.5])
    assert np.isfinite(mod.ssm.loglike())

    mod["transition"] = np.diag([1.0, 1.0])
    with pytest.raises(np.linalg.LinAlgError, match="not stationary to numerical"):
        mod.ssm.loglike()


def _wpi1_diff():
    # The first difference of the WPI data of the SARIMAX tests, the data of
    # the reference values from R below
    return np.diff(np.asarray(results_sarimax.wpi1_data))


@pytest.mark.parametrize(
    "method",
    [
        "loglike",
        "loglike_conserve_memory",
        "loglikeobs",
        "filter",
        "smooth",
        "filter_low_memory",
        "complex_step",
    ],
)
def test_loglike_stationary_init_explosive_ar1(method):
    # The Lyapunov equation of an explosive AR(1) process has the solution
    # 1 / (1 - 1.2**2) = -2.27, which is the initial state variance. It is a
    # fixed point of the prediction step, so that every forecast error
    # variance is -2.27. The filter skipped all observations, as for a zero
    # variance, and the loglikelihood was 0.0. It is NaN in every period now
    # (MLEModel.loglike is -inf, see test_mlemodel_loglike_explosive).
    # R 4.6.2 gives NaN as well:
    #
    #   dy <- diff(wpi1)  # results_sarimax.wpi1_data
    #   KalmanLike(dy, makeARIMA(1.2, numeric(), numeric()), nit = 0L)$Lik
    #   arima(dy, c(1, 0, 0), include.mean = FALSE, fixed = 1.2,
    #         transform.pars = FALSE)$loglik
    #
    # (both NaN, also with SSinit = "Rossignol2011" in makeARIMA).
    mod = sarimax.SARIMAX(_wpi1_diff(), order=(1, 0, 0))
    params = [1.2, 1.0]
    if method == "loglike":
        mod.update(params)
        actual = mod.ssm.loglike()
    elif method == "loglike_conserve_memory":
        # The forecast error variances are not stored, and the loglikelihood
        # of each period neither
        mod.update(params)
        actual = mod.ssm.loglike(conserve_memory=kalman_filter.MEMORY_CONSERVE)
    elif method == "loglikeobs":
        actual = mod.loglikeobs(params)
    elif method in ["filter", "smooth"]:
        res = getattr(mod, method)(params)
        actual = np.r_[res.llf, res.llf_obs]
    elif method == "filter_low_memory":
        actual = mod.filter(params, low_memory=True).llf
    else:
        # Both parts of a complex step are NaN, so its derivatives are NaN
        mod.update(np.array([1.2 + 1e-20j, 1.0]), complex_step=True)
        value = mod.ssm.loglike(complex_step=True)
        actual = [value.real, value.imag]
    assert np.all(np.isnan(actual))


@pytest.mark.parametrize("theta", [-1 / 1.1, -0.9])
def test_loglike_stationary_init_explosive_arma(theta):
    # ARMA(1, 1) processes with phi = 1.1, whose Lyapunov solution has a
    # negative eigenvalue (-1 / 12.1 for theta = -1 / 1.1). The loglikelihood
    # of a period is NaN if the forecast error variance is not positive, and
    # otherwise that of the normal distribution. For theta = -1 / 1.1 all
    # variances are positive (they converge to 1 / 1.1**2), and the
    # loglikelihood is finite. For theta = -0.9 the variances are positive in
    # the first periods only, and the loglikelihood was finite. R 4.6.2:
    #
    #   for (theta in c(-1 / 1.1, -0.9)) {
    #     k <- KalmanLike(dy, makeARIMA(1.1, theta, numeric()), nit = 0L)
    #     nu <- length(dy)
    #     print(format(-0.5 * (nu * log(2 * pi) + nu * (2 * k$Lik - log(k$s2))
    #                          + k$s2 * nu), digits = 15))
    #   }
    #
    # gives "-208.143203539001" and "NaN" (the same with SSinit =
    # "Rossignol2011"), the loglikelihood with sigma2 = 1 from the profile
    # likelihood that KalmanLike returns.
    desired = {-1 / 1.1: -208.143203539001, -0.9: np.nan}[theta]
    transition = np.array([[1.1, 1.0], [0.0, 0.0]])
    selection = np.array([[1.0], [theta]])
    lyapunov = solve_discrete_lyapunov(transition, selection @ selection.T)
    assert np.min(np.linalg.eigvalsh(lyapunov)) < -0.08

    mod = sarimax.SARIMAX(_wpi1_diff(), order=(1, 0, 1))
    params = [1.1, theta, 1.0]
    res = mod.smooth(params)
    assert_allclose(res.filter_results.initial_state_cov, lyapunov, rtol=1e-10)
    # The filter stores a negative forecast error variance as zero
    variance = res.filter_results.forecasts_error_cov[0, 0]
    error = res.filter_results.forecasts_error[0]
    positive = variance > 0
    expected = -0.5 * (np.log(2 * np.pi * variance[positive])
                       + error[positive] ** 2 / variance[positive])
    assert_allclose(res.llf_obs[positive], expected, rtol=1e-12)
    assert np.all(np.isnan(res.llf_obs[~positive]))
    assert np.all(positive) == np.isfinite(desired)
    # The explosive dynamics amplify rounding errors (1.1**123 is 1.2e5)
    assert_allclose(res.llf, desired, rtol=1e-9)
    assert_allclose(np.sum(mod.loglikeobs(params)), desired, rtol=1e-9)
    # MLEModel.loglike is -inf, so that a fit does not end here
    assert mod.loglike(params) == -np.inf


def _explosive_model(name):
    # Models whose default initialization of the autoregressive states is
    # stationary, with explosive parameters whose Lyapunov solution has a
    # negative eigenvalue, and whether every forecast error variance is
    # positive, so that the loglikelihood of the filter is finite
    rng = np.random.default_rng(87)
    if name == "sarimax":
        mod = sarimax.SARIMAX(_wpi1_diff(), order=(1, 0, 0))
        return mod, [1.2, 1.0], False
    if name == "sarimax_positive":
        # all forecast error variances are positive, see
        # test_loglike_stationary_init_explosive_arma
        mod = sarimax.SARIMAX(_wpi1_diff(), order=(1, 0, 1))
        return mod, [1.1, -1 / 1.1, 1.0], True
    if name == "varmax":
        # eigenvalues 1.1 and 0.5, strongly negatively correlated shocks, see
        # test_stationary_init_explosive_varmax_positive_variances
        mod = varmax.VARMAX(
            rng.standard_normal((100, 2)),
            order=(1, 0),
            trend="n",
            enforce_stationarity=False,
        )
        chol = np.linalg.cholesky([[1.0, -0.9], [-0.9, 1.0]])
        return mod, np.r_[0.8, 0.3, 0.3, 0.8, chol[np.tril_indices(2)]], False
    if name == "dynamic_factor":
        mod = dynamic_factor.DynamicFactor(
            rng.standard_normal((50, 2)),
            k_factors=1,
            factor_order=1,
            enforce_stationarity=False,
        )
        return mod, [1.0, 1.0, 1.0, 1.0, 1.1], False
    # AR(2) states with roots 1.1 and 0.5 next to an approximate diffuse level
    # (variance 1e6), whose forecast error variances are all positive
    mod = structural.UnobservedComponents(
        rng.standard_normal(50), "llevel", autoregressive=2
    )
    return mod, [1.0, 1.0, 1e-4, 1.6, -0.55], True


@pytest.mark.parametrize(
    "name", ["sarimax", "sarimax_positive", "varmax", "dynamic_factor", "uc"]
)
def test_mlemodel_loglike_explosive(name):
    # MLEModel.loglike is -inf for the stationary initialization of an
    # explosive transition matrix, as at a unit root, so that a fit does not
    # end there, whatever the forecast error variances. The filter computes
    # the loglikelihood from the Lyapunov solution: finite if every forecast
    # error variance is positive, and NaN otherwise. It was 0.0 (SARIMAX,
    # DynamicFactor), NaN (VARMAX) or finite (the others).
    mod, params, positive = _explosive_model(name)
    llf = mod.filter(params).llf
    assert np.isfinite(llf) == positive
    assert np.isnan(llf) != positive
    assert_allclose(np.sum(mod.loglikeobs(params)), llf, rtol=1e-12)
    assert mod.loglike(params) == -np.inf

    # other initializations do not use the stationary covariance
    mod.ssm.initialize_approximate_diffuse()
    assert np.isfinite(mod.loglike(params))


def test_mlemodel_loglike_explosive_complex_step():
    # With complex_step=True, which the score and the Hessian use, loglike
    # returns -inf as a real number for an explosive transition matrix, for
    # real and complex parameters, as at a unit root with real parameters
    mod = sarimax.SARIMAX(_wpi1_diff(), order=(1, 0, 0))
    actual = mod.loglike([1.0, 1.0], complex_step=True)
    assert actual == -np.inf
    assert not np.iscomplexobj(actual)
    for params in ([1.2, 1.0], np.array([1.2 + 1e-20j, 1.0])):
        actual = mod.loglike(params, complex_step=True)
        assert actual == -np.inf
        assert not np.iscomplexobj(actual)


def test_dynamic_factor_fit_explosive_region():
    # A fit with the stationary initialization and enforce_stationarity=False
    # on data close to a random walk. Nelder-Mead ended at an explosive
    # factor, AR coefficient 1.046, with llf 0.0. With loglike -inf there,
    # it ends at the stationary maximum, which the fit with
    # enforce_stationarity=True finds as well. The tolerance is well above
    # the precision of the two optimizers (their llf agreed to 6.5e-10
    # relative here).
    rng = np.random.default_rng(4)
    shocks = rng.standard_normal((200, 2))
    endog = np.zeros((200, 2))
    for t in range(1, 200):
        endog[t] = 0.99 * endog[t - 1] + shocks[t]
    mod = dynamic_factor.DynamicFactor(
        endog, k_factors=1, factor_order=1, enforce_stationarity=False
    )
    res = mod.fit(method="nm", maxiter=20000, disp=False)
    mod_stationary = dynamic_factor.DynamicFactor(endog, k_factors=1, factor_order=1)
    res_stationary = mod_stationary.fit(disp=False)
    assert res_stationary.mle_retvals["converged"]
    assert res.mle_retvals["converged"]
    assert abs(res.params[-1]) < 1
    assert_allclose(res.llf, res_stationary.llf, rtol=1e-6)


def _ar1_llf_obs(endog, obs_cov):
    # The Kalman filter of an AR(1) state with coefficient 1.2 and unit
    # innovation variance observed with error, starting from the Lyapunov
    # solution 1 / (1 - 1.2**2), with a NaN loglikelihood in a period whose
    # forecast error variance is not positive (and no update)
    state, variance = 0.0, 1 / (1 - 1.2**2)
    llf_obs = np.full(len(endog), np.nan)
    for t in range(len(endog)):
        forecast_variance = variance + obs_cov[t]
        if forecast_variance > 0:
            error = endog[t] - state
            llf_obs[t] = -0.5 * (
                np.log(2 * np.pi * forecast_variance)
                + error**2 / forecast_variance
            )
            gain = variance / forecast_variance
            state, variance = state + gain * error, variance - gain * variance
        state, variance = 1.2 * state, 1.2**2 * variance + 1.0
    return llf_obs


@pytest.mark.parametrize(
    "method",
    ["loglike", "loglike_conserve_memory", "loglikeobs", "filter",
     "filter_conserve_memory"],
)
@pytest.mark.parametrize("burn", [0, 1])
def test_loglike_stationary_init_explosive_burn(method, burn):
    # Without measurement error in the first period, its forecast error
    # variance is the initial state variance -2.27; a measurement error
    # variance of 1e6 afterwards keeps the later ones positive. The
    # loglikelihood is NaN unless the first period is burned.
    endog = np.random.default_rng(87).standard_normal(20)
    obs_cov = np.r_[0.0, np.full(19, 1e6)]
    mod = MLEModel(
        endog,
        k_states=1,
        k_posdef=1,
        initialization="stationary",
        loglikelihood_burn=burn,
    )
    mod["design"] = [[1.0]]
    mod["obs_cov"] = obs_cov.reshape(1, 1, 20)
    mod["transition"] = [[1.2]]
    mod["selection"] = [[1.0]]
    mod["state_cov"] = [[1.0]]
    desired_obs = _ar1_llf_obs(endog, obs_cov)
    assert np.isnan(desired_obs[0])
    assert np.all(np.isfinite(desired_obs[1:]))
    desired = np.sum(desired_obs[burn:])

    if method == "loglike":
        actual = mod.ssm.loglike()
    elif method == "loglike_conserve_memory":
        actual = mod.ssm.loglike(conserve_memory=kalman_filter.MEMORY_CONSERVE)
    elif method == "loglikeobs":
        actual = mod.ssm.loglikeobs()
        desired = desired_obs.copy()
        desired[:burn] = 0
    elif method == "filter":
        res = mod.ssm.filter()
        assert_allclose(res.llf_obs, desired_obs, rtol=1e-10)
        actual = res.llf
    else:
        res = mod.ssm.filter(conserve_memory=kalman_filter.MEMORY_CONSERVE)
        assert res.llf_obs is None
        actual = res.llf
    # assert_allclose compares NaN as equal
    assert_allclose(actual, desired, rtol=1e-10)


def _explosive_factor_model(endog, collapsed=False):
    # A factor with AR coefficient 1.2 and innovation variance 0.1, so that
    # its initial variance is 0.1 / (1 - 1.2**2) = -0.227, loaded with 1 by
    # each series, with unit measurement error variances
    k_endog = endog.shape[1]
    mod = MLEModel(endog, k_states=1, k_posdef=1, initialization="stationary")
    mod["design"] = np.ones((k_endog, 1))
    mod["obs_cov"] = np.eye(k_endog)
    mod["transition"] = [[1.2]]
    mod["selection"] = [[1.0]]
    mod["state_cov"] = [[0.1]]
    mod.ssm.filter_collapsed = collapsed
    return mod


def test_loglike_stationary_init_explosive_missing():
    # Only the forecast error variances of the observed series count. In the
    # first period only the first series is observed, with variance
    # 1 - 0.227. In the second period the forecast error covariance matrix
    # P_1 + I (P_1 = 1.2**2 (P_0 - P_0**2 / (P_0 + 1)) + 0.1 = -0.32) is
    # positive definite. From the third period on it is not, and the
    # univariate filter skipped the series.
    endog = np.random.default_rng(87).standard_normal((10, 2))
    endog[0, 1] = np.nan
    variance0 = 0.1 / (1 - 1.2**2)
    gain = variance0 / (variance0 + 1)
    state1 = 1.2 * gain * endog[0, 0]
    variance1 = 1.2**2 * (variance0 - gain * variance0) + 0.1
    desired = [
        stats.norm.logpdf(endog[0, 0], scale=np.sqrt(variance0 + 1)),
        stats.multivariate_normal.logpdf(
            endog[1], mean=[state1, state1], cov=variance1 + np.eye(2)
        ),
    ]
    res = _explosive_factor_model(endog).ssm.filter()
    assert_allclose(res.llf_obs[:2], desired, rtol=1e-12)
    assert np.all(np.isnan(res.llf_obs[2:]))
    assert np.isnan(res.llf)


@pytest.mark.parametrize("collapsed", [False, True])
def test_loglike_stationary_init_explosive_collapsed(collapsed):
    # The collapsed filter has one observation for the single state, also in
    # the third period, in which one of the three series is missing. The
    # forecast error covariance matrix of the first period, -0.227 + I, is
    # positive definite, so its loglikelihood is that of the normal
    # distribution. From the second period on the variance of the collapsed
    # observation, 3 P_1 + 1 (2 P_2 + 1 in the third period), is negative.
    endog = np.random.default_rng(87).standard_normal((10, 3))
    endog[2, 0] = np.nan
    variance0 = 0.1 / (1 - 1.2**2)
    desired = stats.multivariate_normal.logpdf(
        endog[0], cov=variance0 + np.eye(3)
    )
    res = _explosive_factor_model(endog, collapsed).ssm.filter()
    assert res.filter_collapsed == collapsed
    assert_allclose(res.llf_obs[0], desired, rtol=1e-12)
    assert np.all(np.isnan(res.llf_obs[1:]))
    assert np.isnan(res.llf)


def test_loglike_stationary_init_explosive_diffuse():
    # In the exact diffuse periods, the loglikelihood of an observation with
    # a positive diffuse forecast error variance does not use the other
    # variance. SARIMAX(1, 1, 0) with an exact diffuse differencing state:
    # in the first period the diffuse variance is 1 and the loglikelihood is
    # -0.5 log(2 pi); the other variance is that of the AR state, -2.27.
    mod = sarimax.SARIMAX(_wpi1_diff(), order=(1, 1, 0), use_exact_diffuse=True)
    res = mod.filter([1.2, 1.0])
    assert res.nobs_diffuse == 1
    assert_allclose(res.llf_obs[0], -0.5 * np.log(2 * np.pi), rtol=1e-12)
    assert np.all(np.isnan(res.llf_obs[1:]))


@pytest.mark.parametrize("loading", [0.0, 1e-6])
def test_loglike_stationary_init_explosive_diffuse_zero(loading):
    # The first series loads on the diffuse level with a diffuse forecast
    # error variance loading**2 that is not above the tolerance of the
    # filter, 1e-10, and its forecast error variance in the first period is
    # that of the AR state, -2.27, so the first period is NaN as well. The
    # second series observes the level.
    endog = np.random.default_rng(87).standard_normal((20, 2))
    mod = MLEModel(endog, k_states=2, k_posdef=2)
    mod["design"] = [[loading, 1.0], [1.0, 0.0]]
    mod["obs_cov"] = np.diag([0.0, 1.0])
    mod["transition"] = np.diag([1.0, 1.2])
    mod["selection"] = np.eye(2)
    mod["state_cov"] = np.eye(2)
    init = Initialization(2)
    init.set(0, "diffuse")
    init.set(1, "stationary")
    mod.ssm.initialization = init
    res = mod.ssm.filter()
    assert res.nobs_diffuse == 1
    assert np.all(np.isnan(res.llf_obs))


def _simulation_smoother_draw(mod, params, **kwargs):
    mod.update(params)
    sim = mod.simulation_smoother()
    sim.simulate(rng=0, **kwargs)
    return sim.simulated_state


@pytest.mark.parametrize(
    "method",
    [
        "model",
        "model_variates",
        "results",
        "results_anchor_end",
        "ssm",
        "simulation_smoother",
        "simulation_smoother_initial_state",
    ],
)
def test_simulate_stationary_init_explosive(method):
    # The stationary initialization of an explosive transition matrix is not
    # a distribution: a simulation that draws the initial state from it, or
    # from the predicted state distribution computed from it, raises, as does
    # the simulation smoother, whose Kalman filter starts from it also for a
    # given initial state. simulate returned NaN (the square root of the
    # initial variance -2.27), and MLEResults.simulate drew from it with a
    # RuntimeWarning of numpy. (arima.sim and simulate of R 4.6.2 raise
    # "'ar' part of model is not stationary".)
    mod = sarimax.SARIMAX(_wpi1_diff(), order=(1, 0, 0))
    params = [1.2, 1.0]
    calls = {
        "model": lambda: mod.simulate(params, 3, rng=0),
        "model_variates": lambda: mod.simulate(
            params, 3, initial_state=[0.5], pretransformed_initial_state=False
        ),
        "results": lambda: mod.smooth(params).simulate(3, rng=0),
        "results_anchor_end": lambda: mod.smooth(params).simulate(
            3, anchor="end", rng=0
        ),
        "ssm": lambda: (mod.update(params), mod.ssm.simulate(3, rng=0)),
        "simulation_smoother": lambda: _simulation_smoother_draw(mod, params),
        "simulation_smoother_initial_state": lambda: _simulation_smoother_draw(
            mod,
            params,
            initial_state_variates=[2.0],
            pretransformed_initial_state_variates=True,
        ),
    }
    with pytest.raises(
        np.linalg.LinAlgError, match=r"modulus 1\.2, outside the unit circle"
    ) as excinfo:
        calls[method]()
    assert isinstance(excinfo.value, _StationaryInitializationError)
    assert "enforce_stationarity=True" in str(excinfo.value)
    assert "'approximate_diffuse'" in str(excinfo.value)


@pytest.mark.parametrize("method", ["model", "model_anchor_end", "ssm", "results"])
def test_simulate_stationary_init_explosive_initial_state(method):
    # A simulation from a given initial state does not use the initial state
    # covariance. With unit state shocks and no measurement shocks, the AR(1)
    # process from 2 is x_t = 1.2 x_{t-1} + 1 = 7 * 1.2**t - 5.
    mod = sarimax.SARIMAX(_wpi1_diff(), order=(1, 0, 0))
    params = [1.2, 1.0]
    kwargs = {
        "initial_state": [2.0],
        "state_shocks": np.ones(6),
        "measurement_shocks": np.zeros(6),
    }
    if method == "model":
        actual = mod.simulate(params, 6, **kwargs)
    elif method == "model_anchor_end":
        actual = mod.simulate(params, 6, anchor="end", **kwargs)
    elif method == "ssm":
        mod.update(params)
        actual = mod.ssm.simulate(6, **kwargs)[0]
    else:
        actual = mod.smooth(params).simulate(6, **kwargs)
    assert_allclose(np.squeeze(actual), 7 * 1.2 ** np.arange(6) - 5, rtol=1e-12)


def test_simulate_stationary_init_explosive_reused_simulator():
    # A simulator keeps the initialization for which the check of an
    # explosive stationary initialization passed, so that the repetitions of
    # a simulation check it once. A change of the parameters or of the
    # initialization is checked again. With zero initial state variates the
    # initial state is the zero mean, and with unit state shocks and no
    # measurement shocks the AR(1) process is x_t = 0.5 x_{t-1} + 1.
    mod = sarimax.SARIMAX(_wpi1_diff(), order=(1, 0, 0))
    kwargs = {
        "initial_state": [0.0],
        "pretransformed_initial_state": False,
        "state_shocks": np.ones(4),
        "measurement_shocks": np.zeros(4),
    }
    desired = 2 - 2 * 0.5 ** np.arange(4)
    match = r"modulus 1\.2, outside the unit circle"
    mod.update([0.5, 1.0])
    actual, _, simulator = mod.ssm.simulate(4, return_simulator=True, **kwargs)
    assert_allclose(np.squeeze(actual), desired, rtol=1e-12)
    for _cycle in range(2):
        mod.update([1.2, 1.0])
        # a check that raised is not kept
        for _attempt in range(2):
            with pytest.raises(np.linalg.LinAlgError, match=match):
                mod.ssm.simulate(4, simulator=simulator, **kwargs)
        mod.update([0.5, 1.0])
        actual = mod.ssm.simulate(4, simulator=simulator, **kwargs)[0]
        assert_allclose(np.squeeze(actual), desired, rtol=1e-12)

    # The same initial state covariance, -1 / 0.44, as a known initialization
    # is used as it is (its square root is NaN), and the stationary
    # initialization of the same transition matrix is checked again
    mod.update([1.2, 1.0])
    cov = mod.filter([1.2, 1.0]).filter_results.initial_state_cov
    mod.ssm.initialize_known(np.zeros(1), cov)
    actual = mod.ssm.simulate(4, simulator=simulator, **kwargs)[0]
    assert np.all(np.isnan(actual))
    mod.ssm.initialize_stationary()
    with pytest.raises(np.linalg.LinAlgError, match=match):
        mod.ssm.simulate(4, simulator=simulator, **kwargs)

    # The repetitions of MLEModel.simulate
    actual = mod.simulate([0.5, 1.0], 4, repetitions=3, **kwargs)
    assert_allclose(np.squeeze(actual), np.tile(desired[:, None], 3), rtol=1e-12)
    with pytest.raises(np.linalg.LinAlgError, match=match):
        mod.simulate([1.2, 1.0], 4, repetitions=3, **kwargs)


def test_stationary_init_explosive_varmax_positive_variances():
    # A VAR(1) with eigenvalues 1.1 and 0.5 and strongly negatively
    # correlated shocks: the Lyapunov solution has positive variances
    # (1.0286), but a negative eigenvalue, so it is not a covariance matrix.
    # VARMAX inverts the forecast error covariance matrix by LU, and the
    # loglikelihood is NaN through the log of its negative determinant, as
    # before. simulate drew from the solution and raises now.
    transition = np.array([[0.8, 0.3], [0.3, 0.8]])
    cov = np.array([[1.0, -0.9], [-0.9, 1.0]])
    lyapunov = solve_discrete_lyapunov(transition, cov)
    assert np.all(np.diagonal(lyapunov) > 1)
    assert np.min(np.linalg.eigvalsh(lyapunov)) < -0.4

    endog = np.random.default_rng(87).standard_normal((100, 2))
    chol = np.linalg.cholesky(cov)
    params = np.r_[transition.ravel(), chol[np.tril_indices(2)]]
    mod = varmax.VARMAX(endog, order=(1, 0), trend="n", enforce_stationarity=False)
    res = mod.filter(params)
    assert_allclose(res.filter_results.initial_state_cov, lyapunov, rtol=1e-10)
    assert np.isnan(res.llf)
    with pytest.raises(np.linalg.LinAlgError, match=r"modulus 1\.1, outside"):
        mod.simulate(params, 3, rng=0)


@pytest.mark.parametrize(
    "modulus, variance, explosive",
    [(1 + 3e-5, 1e-6, False), (1.01, 1e-4, True)],
    ids=["unit_root_tolerance", "explosive"],
)
def test_stationary_init_explosive_small_negative_eigenvalue(
    modulus, variance, explosive
):
    # Two states with a transition matrix with the eigenvalues `modulus`
    # (eigenvector v) and 0.5 (eigenvector w), and shocks of variance
    # `variance` along v and 1 along w. The Lyapunov solution is
    # -a v v' + b w w' with a = variance / (modulus**2 - 1) and
    # b = 1 / (1 - 0.5**2): its variances are positive, and its negative
    # eigenvalue -a is 1.3% (0.37%) of b. A modulus of 1 + 3e-5 is within the
    # tolerance of the unit root check (its square is below 1 + eps**0.25),
    # so neither check applies, and a simulation from initial state variates
    # runs as before; a modulus of 1.01 is explosive, and it raises. A third
    # state with an approximate diffuse initialization and the transition 1.5
    # is not checked. With zero variates the initial state is the zero mean,
    # and the states follow x_t = T x_{t-1} + eta_t.
    v = np.array([1.0, -1.0, 0.0]) / np.sqrt(2)
    w = np.array([1.0, 1.0, 0.0]) / np.sqrt(2)
    u = np.array([0.0, 0.0, 1.0])
    transition = modulus * np.outer(v, v) + 0.5 * np.outer(w, w) + 1.5 * np.outer(u, u)
    state_cov = variance * np.outer(v, v) + np.outer(w, w) + np.outer(u, u)
    a = variance / (modulus**2 - 1)
    b = 1 / (1 - 0.5**2)
    lyapunov = -a * np.outer(v, v) + b * np.outer(w, w)

    endog = np.random.default_rng(87).standard_normal((10, 3))
    mod = MLEModel(endog, k_states=3, k_posdef=3)
    mod["design"] = np.eye(3)
    mod["obs_cov"] = np.eye(3)
    mod["transition"] = transition
    mod["selection"] = np.eye(3)
    mod["state_cov"] = state_cov
    init = Initialization(3)
    init.set((0, 2), "stationary")
    init.set(2, "approximate_diffuse")
    mod.ssm.initialization = init
    res = mod.ssm.filter()
    # The relative error of the solver was 1.8e-12 for the modulus 1 + 3e-5
    assert_allclose(res.initial_state_cov[:2, :2], lyapunov[:2, :2], rtol=1e-9)

    shocks = np.random.default_rng(88).standard_normal((4, 3))
    kwargs = {
        "initial_state": np.zeros(3),
        "pretransformed_initial_state": False,
        "state_shocks": shocks,
        "measurement_shocks": np.zeros((4, 3)),
    }
    if explosive:
        with pytest.raises(np.linalg.LinAlgError, match=r"modulus 1\.01, outside"):
            mod.ssm.simulate(4, **kwargs)
        return
    _, actual = mod.ssm.simulate(4, **kwargs)
    desired = np.zeros((4, 3))
    for t in range(1, 4):
        desired[t] = transition @ desired[t - 1] + shocks[t - 1]
    assert_allclose(actual, desired, rtol=1e-12)


def test_stationary_init_explosive_impulse_responses():
    # Impulse responses use a zero state covariance, so the stationary
    # initial covariance is zero, which is a covariance matrix. They are
    # computed for explosive parameters and equal the powers of the transition
    # matrix applied to the impulse.
    mod = sarimax.SARIMAX(_wpi1_diff(), order=(1, 0, 0))
    actual = mod.impulse_responses([1.2, 1.0], steps=4)
    assert_allclose(actual, 1.2 ** np.arange(5), rtol=1e-12)

    endog = np.random.default_rng(87).standard_normal((50, 2))
    mod = varmax.VARMAX(endog, order=(1, 0), trend="n", enforce_stationarity=False)
    params = [0.8, 0.3, 0.3, 0.8, 1.0, 0.0, 1.0]
    transition = np.reshape(params[:4], (2, 2))
    actual = mod.impulse_responses(params, steps=4, impulse=1)
    desired = [np.linalg.matrix_power(transition, h)[:, 1] for h in range(5)]
    assert_allclose(actual, desired, rtol=1e-12)


@pytest.mark.parametrize("variance", [0.0, 1e-12])
def test_stationary_init_explosive_no_shocks(variance):
    # If the shocks do not reach the explosive state, the Lyapunov solution is
    # a covariance matrix: here diag(variance / (1 - 1.2**2), 1 / (1 - 0.5**2)).
    # A negative variance that is small compared with the covariance matrix
    # is taken for a rounding error, as in the unit root check. The forecast
    # error variances are positive, and the loglikelihood is finite.
    endog = np.random.default_rng(87).standard_normal(50)
    mod = MLEModel(endog, k_states=2, k_posdef=2, initialization="stationary")
    mod["design"] = [1.0, 1.0]
    mod["selection"] = np.eye(2)
    mod["state_cov"] = np.diag([variance, 1.0])
    mod["obs_cov"] = [[1.0]]
    mod["transition"] = np.diag([1.2, 0.5])
    res = mod.ssm.filter()
    desired = np.diag([variance / (1 - 1.2**2), 1 / (1 - 0.5**2)])
    assert_allclose(res.initial_state_cov, desired, rtol=1e-12)
    assert np.isfinite(res.llf)

    # A simulation from initial state variates runs: with zero variates the
    # initial state is the zero mean, and the states follow
    # x_t = T x_{t-1} + eta_t
    shocks = np.random.default_rng(88).standard_normal((4, 2))
    _, actual = mod.ssm.simulate(
        4,
        initial_state=np.zeros(2),
        pretransformed_initial_state=False,
        state_shocks=shocks,
        measurement_shocks=np.zeros(4),
    )
    desired = np.zeros((4, 2))
    for t in range(1, 4):
        desired[t] = np.diag([1.2, 0.5]) @ desired[t - 1] + shocks[t - 1]
    assert_allclose(actual, desired, rtol=1e-12)


@pytest.mark.parametrize("phi", [0.5, 1.2])
def test_stationary_init_zero_forecast_variance(phi):
    # The first state has no shocks, so its stationary variance is zero, also
    # for an explosive coefficient, and so is the forecast error variance of
    # the first series, which has no measurement error. The filter skips its
    # observations (zeros, the forecast) as before, and the loglikelihood is
    # that of the second series, an AR(1) process with coefficient 0.5 and
    # unit innovation variance observed with unit measurement error variance.
    endog = np.c_[np.zeros(20), np.random.default_rng(87).standard_normal(20)]
    mod = MLEModel(endog, k_states=2, k_posdef=2, initialization="stationary")
    mod["design"] = np.eye(2)
    mod["obs_cov"] = np.diag([0.0, 1.0])
    mod["transition"] = np.diag([phi, 0.5])
    mod["selection"] = np.eye(2)
    mod["state_cov"] = np.diag([0.0, 1.0])
    state, variance = 0.0, 1 / (1 - 0.5**2)
    desired = 0.0
    for y in endog[:, 1]:
        desired += stats.norm.logpdf(y, loc=state, scale=np.sqrt(variance + 1))
        gain = variance / (variance + 1)
        state, variance = state + gain * (y - state), variance - gain * variance
        state, variance = 0.5 * state, 0.5**2 * variance + 1.0
    res = mod.ssm.filter()
    assert_allclose(res.llf, desired, rtol=1e-12)
    assert_allclose(mod.ssm.loglike(), desired, rtol=1e-12)


def test_stationary_init_nan_params():
    # Parameters that are not finite give a NaN loglikelihood and simulation,
    # as before: here the Lyapunov solution is NaN, and its eigenvalues are
    # not computed
    mod = sarimax.SARIMAX(np.zeros(20), order=(3, 0, 0))
    params = [0.5, 0.1, 0.1, np.nan]
    assert np.isnan(mod.loglike(params))
    assert np.all(np.isnan(mod.simulate(params, 3, rng=0)))


@pytest.mark.parametrize(
    "ar_params",
    [
        [-0.999999],
        # a complex pair of roots of modulus 0.999999
        [2 * 0.999999 * np.cos(0.7), -(0.999999**2)],
    ],
)
def test_stationary_init_near_unit_circle(ar_params):
    # Stationary transition matrices close to the unit circle are not taken
    # for explosive ones. The covariance of the state (y_t, phi_2 y_{t-1}) of
    # a stationary AR(2) process with unit innovation variance, from the
    # autocovariances gamma_0 = (1 - phi_2) / ((1 + phi_2) ((1 - phi_2)**2 -
    # phi_1**2)) and gamma_1 = phi_1 gamma_0 / (1 - phi_2), with phi_2 = 0 for
    # the AR(1) process. The relative error of the solver was 7.1e-11 for the
    # complex pair (gamma_0 is 6.0e5).
    phi1, phi2 = np.r_[ar_params, 0.0][:2]
    gamma0 = (1 - phi2) / ((1 + phi2) * ((1 - phi2) ** 2 - phi1**2))
    gamma1 = phi1 * gamma0 / (1 - phi2)
    desired = np.array([[gamma0, phi2 * gamma1], [phi2 * gamma1, phi2**2 * gamma0]])
    k_ar = len(ar_params)
    mod = sarimax.SARIMAX(np.zeros(10), order=(k_ar, 0, 0))
    res = mod.filter(np.r_[ar_params, 1.0])
    assert_allclose(
        res.filter_results.initial_state_cov, desired[:k_ar, :k_ar], rtol=1e-8
    )
    assert np.isfinite(res.llf)


@pytest.mark.parametrize("kind", [list, tuple])
@pytest.mark.parametrize(
    "kwds",
    [{}, {"method": "oim"}, {"method": "opg"}, {"transformed": False}],
    ids=["approx", "oim", "opg", "untransformed"],
)
def test_hessian_array_like_params(kind, kwds):
    # params is array_like. A list or tuple raised an AttributeError with the
    # default, complex-step differentiation.
    infl = macrodata.load_pandas().data["infl"].to_numpy()
    mod = sarimax.SARIMAX(infl, order=(1, 0, 0))
    params = np.array([0.5, 4.0])
    desired = mod.hessian(params, **kwds)
    actual = mod.hessian(kind(params.tolist()), **kwds)
    assert_allclose(actual, desired, rtol=1e-13)
    if not kwds:
        # Centered second differences of the loglikelihood agree to about
        # 1e-7 here
        epsilon = 1e-4 * np.maximum(np.abs(params), 0.1)
        approx = approx_hess3(params, mod.loglike, epsilon=epsilon)
        assert_allclose(actual, approx / mod.nobs, rtol=1e-5)


@pytest.mark.parametrize("kind", [list, tuple, np.array])
@pytest.mark.parametrize("approx_centered", [False, True])
def test_transform_jacobian_array_like(kind, approx_centered):
    # The transformations of SARIMAX are phi = -u / sqrt(1 + u**2) and
    # sigma2 = u**2, with derivatives -(1 + u**2)**-1.5 and 2 u. The
    # transformations of the two parameters are separate, so the
    # off-diagonal elements are exactly zero. A list or tuple raised an
    # AttributeError.
    mod = sarimax.SARIMAX(np.zeros(10), order=(1, 0, 0))
    unconstrained = [0.3, 2.0]
    desired = np.diag([-((1 + 0.3**2) ** -1.5), 4.0])
    actual = mod.transform_jacobian(kind(unconstrained), approx_centered=approx_centered)
    # Forward differences are accurate to about 1e-8, centered ones to 1e-10
    assert_allclose(actual, desired, rtol=1e-7 if approx_centered else 1e-5)


def test_append_unnamed_series():
    # A Series without a name raised "Columns must match to concatenate along
    # rows" for a model of a named Series. It is appended as the same Series
    # with the name of the model's endog
    rng = np.random.default_rng(20261123)
    index = pd.date_range("2000-01-01", periods=14, freq="MS")
    data = rng.standard_normal(14)
    endog = pd.Series(data[:11], index=index[:11], name="y")
    new = pd.Series(data[11:], index=index[11:])
    res = sarimax.SARIMAX(endog, order=(1, 0, 0)).smooth([0.5, 1.0])

    actual = res.append(new)
    desired = res.append(new.rename("y"))
    assert new.name is None
    assert actual.model.endog_names == "y"
    assert_allclose(actual.model.endog[:, 0], data, rtol=1e-15)
    assert_allclose(actual.llf, desired.llf, rtol=1e-12)
    assert_allclose(actual.smoothed_state, desired.smoothed_state, rtol=1e-12)
    forecast = actual.forecast(2)
    assert forecast.index.equals(desired.forecast(2).index)
    assert_allclose(forecast, desired.forecast(2), rtol=1e-12)


@pytest.mark.parametrize("form", ["DataFrame", "Float64", "Series"])
@pytest.mark.parametrize(
    "method, simple_differencing",
    [("append", False), ("append", True), ("extend", True)],
)
def test_append_pandas_exog_ndarray_model(method, simple_differencing, form):
    # A pandas exog for a model of ndarrays raised AttributeError in append,
    # and in extend with simple differencing, which appends to the last
    # observations. It gives the results of the same values as an ndarray
    rng = np.random.default_rng(20261220)
    endog = rng.standard_normal(40)
    exog = rng.standard_normal((40, 1))
    order = (1, int(simple_differencing), 0)
    mod = sarimax.SARIMAX(
        endog[:30],
        exog=exog[:30],
        order=order,
        simple_differencing=simple_differencing,
    )
    res = mod.smooth([0.3, 0.5, 1.0])
    new_exog = pd.DataFrame(exog[30:], columns=["x"])
    if form == "Float64":
        new_exog = new_exog.astype("Float64")
    elif form == "Series":
        new_exog = new_exog["x"]

    actual = getattr(res, method)(endog[30:], exog=new_exog)
    desired = getattr(res, method)(endog[30:], exog=exog[30:])
    assert_allclose(actual.model.exog, desired.model.exog, rtol=1e-15)
    assert_allclose(actual.llf, desired.llf, rtol=1e-12)
    assert_allclose(actual.smoothed_state, desired.smoothed_state, rtol=1e-12)
    exog_future = rng.standard_normal((2, 1))
    assert_allclose(
        actual.forecast(2, exog=exog_future),
        desired.forecast(2, exog=exog_future),
        rtol=1e-12,
    )


def _centered_jacobian(func, x):
    # Centered finite differences of a vector-valued function, with the step
    # that balances the truncation and the rounding errors
    step = np.finfo(float).eps ** (1 / 3) * np.maximum(np.abs(x), 0.1)
    columns = []
    for i in range(len(x)):
        dx = np.zeros_like(x)
        dx[i] = step[i]
        columns.append((func(x + dx) - func(x - dx)) / (2 * step[i]))
    return np.column_stack(columns)


@pytest.mark.parametrize(
    "method, approx_complex_step",
    [
        pytest.param("approx", None, id="approx-default"),
        pytest.param("approx", False, id="approx-fd"),
        pytest.param("harvey", None, id="harvey-default"),
        pytest.param("harvey", False, id="harvey-fd"),
    ],
)
@pytest.mark.parametrize(
    "name", ["sarimax_arma21", "var2", "dynamic_factor", "sarimax_ar1"]
)
def test_score_obs_untransformed(name, method, approx_complex_step):
    # The scores of the observations with respect to the unconstrained
    # parameters u. The "harvey" method returned the scores with respect to
    # the constrained parameters, evaluated at u. By default, complex-step
    # differentiation was applied through transform_params, which is wrong
    # for the VAR(2) and the dynamic factor model, whose transformations are
    # not complex differentiable. The reference is the derivative of the
    # loglikelihood of each observation as a function of u, at a point away
    # from the optimum, and their sum is the score.
    mod = _score_model(name)
    uparams = mod.untransform_params(mod.start_params) + 0.1
    actual = mod.score_obs(
        uparams,
        method=method,
        transformed=False,
        approx_complex_step=approx_complex_step,
    )
    desired = _centered_jacobian(
        lambda params: mod.loglikeobs(params, transformed=False), uparams
    )
    # The errors of numerical derivatives scale with the largest element, not
    # with each element
    atol = 1e-4 * np.max(np.abs(desired))
    assert_allclose(actual, desired, rtol=1e-5, atol=atol)
    score = mod.score(
        uparams,
        method=method,
        transformed=False,
        approx_complex_step=approx_complex_step,
    )
    assert_allclose(actual.sum(0), score, rtol=1e-5, atol=1e-4 * np.max(np.abs(score)))


@pytest.mark.parametrize(
    "method, approx_complex_step",
    [
        pytest.param("approx", None, id="approx-default"),
        pytest.param("harvey", None, id="harvey-default"),
        pytest.param("harvey", False, id="harvey-fd"),
    ],
)
@pytest.mark.parametrize("name", ["sarimax_arma21", "var2"])
def test_score_obs_untransformed_chain_rule(name, method, approx_complex_step):
    # The derivatives with respect to the constrained parameters are those of
    # transformed=True, by default complex-step derivatives, and the chain
    # rule gives the scores with respect to u to the accuracy of the Jacobian
    # of the transformation (centered differences, about 1e-10 here). For the
    # SARIMAX model, whose transformation is complex differentiable, the
    # default "approx" result is that of statsmodels 0.15.0, to about 1e-10.
    mod = _score_model(name)
    uparams = mod.untransform_params(mod.start_params) + 0.1
    params = mod.transform_params(uparams)
    jacobian = _centered_jacobian(mod.transform_params, uparams)
    desired = mod.score_obs(
        params, method=method, approx_complex_step=approx_complex_step is None
    )
    desired = desired @ jacobian
    actual = mod.score_obs(
        uparams,
        method=method,
        transformed=False,
        approx_complex_step=approx_complex_step,
    )
    assert_allclose(actual, desired, rtol=1e-8, atol=1e-8 * np.max(np.abs(desired)))


@pytest.mark.parametrize("approx_centered", [False, True])
def test_score_obs_untransformed_finite_difference(approx_centered):
    # With finite differences and the "approx" method, the loglikelihoods of
    # the observations are differentiated through the transformation, as
    # before, which does not need complex values
    mod = _score_model("var2")
    uparams = mod.untransform_params(mod.start_params) + 0.1
    desired = approx_fprime(
        uparams,
        mod.loglikeobs,
        kwargs={"transformed": False},
        centered=approx_centered,
    )
    actual = mod.score_obs(
        uparams,
        transformed=False,
        approx_complex_step=False,
        approx_centered=approx_centered,
    )
    assert_allclose(actual, desired, rtol=1e-10, atol=1e-10 * np.max(np.abs(desired)))


@pytest.mark.parametrize(
    "method, approx_complex_step",
    [
        pytest.param("approx", None, id="approx-default"),
        pytest.param("harvey", None, id="harvey-default"),
        pytest.param("harvey", False, id="harvey-fd"),
    ],
)
def test_score_obs_untransformed_includes_fixed(method, approx_complex_step):
    # With includes_fixed=True, all of the parameters passed are used and
    # transformed, also those that are fixed, so that the scores are those of
    # the model without fixed parameters
    mod = _score_model("sarimax_arma21")
    uparams = mod.untransform_params(mod.start_params) + 0.1
    kwds = {
        "method": method,
        "transformed": False,
        "approx_complex_step": approx_complex_step,
    }
    desired = mod.score_obs(uparams, **kwds)
    start_params = dict(zip(mod.param_names, mod.start_params, strict=True))
    with mod.fix_params({"ma.L1": start_params["ma.L1"]}):
        actual = mod.score_obs(uparams, includes_fixed=True, **kwds)
    assert_allclose(actual, desired, rtol=1e-10, atol=1e-10 * np.max(np.abs(desired)))


@pytest.mark.parametrize(
    "func, transformed",
    [("score", True), ("score_obs", True), ("score_obs", False)],
)
def test_score_harvey_approx_centered(func, transformed):
    # With finite differences, the "harvey" method ignored approx_centered
    # and used forward differences. The reference is the centered difference
    # of the loglikelihood (of each observation, for score_obs). For this
    # model the errors relative to the largest element are 3e-6 to 3e-5 with
    # forward differences and at most 4e-8 with centered ones.
    mod = _score_model("sarimax_seasonal")
    if transformed:
        params = mod.start_params * 1.05
    else:
        params = mod.untransform_params(mod.start_params) + 0.1
    if func == "score":
        desired = _centered_gradient(
            lambda x: mod.loglike(x, transformed=transformed), params
        )
    else:
        desired = _centered_jacobian(
            lambda x: mod.loglikeobs(x, transformed=transformed), params
        )
    actual = getattr(mod, func)(
        params,
        method="harvey",
        transformed=transformed,
        approx_complex_step=False,
        approx_centered=True,
    )
    tol = 3e-7
    assert_allclose(actual, desired, rtol=tol, atol=tol * np.max(np.abs(desired)))


FIXED_PARAMS_SCORE_METHODS = [
    pytest.param("approx", None, id="approx-default"),
    pytest.param("approx", False, id="approx-fd"),
    pytest.param("harvey", None, id="harvey-default"),
]


def _fixed_params_score_model():
    # ARMA(2, 1) with the MA coefficient fixed, and parameters near its start
    # values, but not at them, where the score of the constant is 0
    mod = _score_model("sarimax_arma21")
    names = mod.param_names
    params = mod.start_params + 0.1
    fixed = {"ma.L1": params[names.index("ma.L1")]}
    free = [i for i, name in enumerate(names) if name not in fixed]
    return mod, params, fixed, free


@pytest.mark.parametrize("method, approx_complex_step", FIXED_PARAMS_SCORE_METHODS)
def test_score_obs_fixed_params(method, approx_complex_step):
    # With fixed parameters, score_obs had a column for every parameter, as
    # with includes_fixed=True, although score has one for each free
    # parameter. The scores are those of the model without fixed parameters,
    # at the same values, for the free parameters, and they sum to the score
    mod, params, fixed, free = _fixed_params_score_model()
    kwds = {"method": method, "approx_complex_step": approx_complex_step}
    desired = mod.score_obs(params, **kwds)[:, free]
    desired_opg = mod.opg_information_matrix(params)[np.ix_(free, free)]
    with mod.fix_params(fixed):
        actual = mod.score_obs(params[free], **kwds)
        score = mod.score(params[free], **kwds)
        opg = mod.opg_information_matrix(params[free])
        hessian = mod.hessian(params[free], method="opg")
    assert_allclose(actual, desired, rtol=1e-12)
    # The score differentiates the sum of the loglikelihoods instead. Two finite
    # differences of different sums differ by up to about 6e-6 (relative), and
    # which side of 1e-6 they are on depends on the platform; complex step
    # derivatives agree to rounding. 1e-4 is the scale used below
    rtol = 1e-4 if approx_complex_step is False else 1e-6
    assert_allclose(actual.sum(0), score, rtol=rtol)
    assert_allclose(opg, desired_opg, rtol=1e-12)
    assert_allclose(hessian, -desired_opg, rtol=1e-12)


@pytest.mark.parametrize("method, approx_complex_step", FIXED_PARAMS_SCORE_METHODS)
def test_score_obs_fixed_params_untransformed(method, approx_complex_step):
    # With transformed=False, the fixed value (a constrained parameter) was
    # also transformed, as if it were unconstrained, so that the scores were
    # those at other parameters. The reference is the derivative of the
    # loglikelihood of each observation with respect to the unconstrained
    # free parameters, and their sum is the score
    mod, _, fixed, free = _fixed_params_score_model()
    uparams = mod.untransform_params(mod.start_params)[free] + 0.1
    kwds = {"method": method, "approx_complex_step": approx_complex_step}
    with mod.fix_params(fixed):
        actual = mod.score_obs(uparams, transformed=False, **kwds)
        score = mod.score(uparams, transformed=False, **kwds)
        desired = _centered_jacobian(
            lambda params: mod.loglikeobs(params, transformed=False), uparams
        )
        opg = mod.opg_information_matrix(
            uparams, transformed=False, approx_complex_step=False
        )
    # The errors of numerical derivatives scale with the largest element, not
    # with each element
    atol = 1e-4 * np.max(np.abs(desired))
    assert_allclose(actual, desired, rtol=1e-5, atol=atol)
    assert_allclose(actual.sum(0), score, rtol=1e-5)
    desired_opg = desired.T @ desired / mod.nobs
    assert_allclose(opg, desired_opg, rtol=1e-4)


# Closed-form references for an AR(1) model, used by the tests below. With
# the stationary initialization, the prediction errors and their variances
# are v_1 = y_1, F_1 = sigma2 / (1 - phi**2), and v_t = y_t - phi y_{t-1},
# F_t = sigma2 for t > 1. A short series keeps the first observation, whose
# terms differ from the others, important in every sum.
_AR1_ENDOG = np.array([0.8, -0.3, 1.1, 0.4, -0.9, 0.2])
_AR1_PARAMS = np.array([0.5, 1.5])


def _ar1_closed_form(endog, phi, sigma2):
    endog = np.asarray(endog, dtype=float)
    nobs = endog.shape[0]
    v = np.r_[endog[0], endog[1:] - phi * endog[:-1]]
    f = np.r_[sigma2 / (1 - phi**2), np.full(nobs - 1, sigma2)]
    # Derivatives of v_t and F_t with respect to (phi, sigma2)
    dv = np.zeros((nobs, 2))
    dv[1:, 0] = -endog[:-1]
    df = np.zeros((nobs, 2))
    df[0, 0] = 2 * phi * sigma2 / (1 - phi**2) ** 2
    df[0, 1] = 1 / (1 - phi**2)
    df[1:, 1] = 1.0
    llf_obs = -0.5 * np.log(2 * np.pi * f) - 0.5 * v**2 / f
    score_obs = (
        -0.5 * df / f[:, None] * (1 - v[:, None] ** 2 / f[:, None])
        - v[:, None] * dv / f[:, None]
    )
    # The information matrix of Harvey (1989), equation 3.4.69, which only
    # depends on the first derivatives of v_t and F_t
    oim = (
        0.5 * np.einsum("ti,tj->ij", df / f[:, None], df / f[:, None])
        + np.einsum("ti,tj->ij", dv / np.sqrt(f)[:, None], dv / np.sqrt(f)[:, None])
    ) / nobs
    # The second derivatives of the loglikelihood
    hessian = np.zeros((2, 2))
    y0 = endog[0]
    hessian[0, 0] = -(1 + phi**2) / (1 - phi**2) ** 2 + y0**2 / sigma2
    hessian[0, 1] = -phi * y0**2 / sigma2**2
    hessian[1, 1] = 0.5 / sigma2**2 - y0**2 * (1 - phi**2) / sigma2**3
    lag = endog[:-1]
    hessian[0, 0] += np.sum(-(lag**2) / sigma2)
    hessian[0, 1] += np.sum(-v[1:] * lag / sigma2**2)
    hessian[1, 1] += np.sum(0.5 / sigma2**2 - v[1:] ** 2 / sigma2**3)
    hessian[1, 0] = hessian[0, 1]
    return SimpleNamespace(
        llf_obs=llf_obs,
        llf=llf_obs.sum(),
        score_obs=score_obs,
        oim=oim,
        opg=score_obs.T @ score_obs / nobs,
        hessian=hessian,
    )


def _ar1_model():
    return sarimax.SARIMAX(_AR1_ENDOG, order=(1, 0, 0))


def test_ar1_closed_form_loglikelihood():
    # The reference itself against the Kalman filter
    cf = _ar1_closed_form(_AR1_ENDOG, *_AR1_PARAMS)
    mod = _ar1_model()
    assert_allclose(mod.loglikeobs(_AR1_PARAMS), cf.llf_obs, rtol=1e-12)


def test_loglike_flag_positional_and_keyword_raises():
    # A flag that is given both positionally and by keyword raises
    mod = _ar1_model()
    cf = _ar1_closed_form(_AR1_ENDOG, *_AR1_PARAMS)
    assert_allclose(mod.loglike(_AR1_PARAMS, True, False, False), cf.llf, rtol=1e-12)
    with pytest.raises(TypeError, match="multiple values for keyword argument"):
        mod.loglike(_AR1_PARAMS, True, False, False, transformed=True)


@pytest.mark.parametrize(
    "func",
    [
        lambda mod: mod.fit(start_params=[], optim_complex_step=True, disp=0),
        lambda mod: mod.score([], approx_complex_step=True),
        lambda mod: mod.score_obs([], approx_complex_step=True),
        lambda mod: mod.hessian([], approx_complex_step=True),
    ],
    ids=["fit", "score", "score_obs", "hessian"],
)
def test_complex_endog_complex_step_raises(func):
    # Complex-step derivatives need real data
    mod = MLEModel(np.array([1.0 + 0.5j, 2.0, 1.5]), **kwargs)
    with pytest.raises(ValueError, match="Cannot use complex step derivatives"):
        func(mod)


@pytest.mark.parametrize("method", ["filter", "smooth"])
def test_filter_smooth_complex_step(method):
    # Filtering at parameters with an imaginary perturbation h e_k gives the
    # derivative of the loglikelihood as its imaginary part divided by h. The
    # model has three variables and solves with the Cholesky factorization
    # by default, which is not complex-analytic, so that the complex step
    # must switch to the LU decomposition. The reference is the centered
    # finite difference gradient, whose error is about 1e-7 relative to the
    # largest element. The initialization is known, so that it does not
    # depend on the parameters.
    mod = _score_model("dynamic_factor")
    mod.ssm.initialize_known(np.zeros(mod.k_states), np.eye(mod.k_states))
    params = mod.start_params
    func = getattr(mod, method)
    step = 1e-20
    actual = np.zeros_like(params)
    for i in range(len(params)):
        params_cs = params.astype(complex)
        params_cs[i] += 1j * step
        res = func(params_cs, complex_step=True, return_ssm=True)
        actual[i] = res.llf.imag / step
        assert_allclose(res.llf.real, mod.loglike(params), rtol=1e-12)
    desired = _centered_gradient(mod.loglike, params)
    assert_allclose(actual, desired, rtol=1e-5, atol=1e-6 * np.max(np.abs(desired)))


@pytest.mark.parametrize(
    "approx_complex_step, approx_centered, rtol",
    [
        # The default uses complex-step derivatives, which are exact here
        (None, False, 1e-8),
        (True, False, 1e-8),
        # Finite differences are accurate to about the square root (forward)
        # and the two-thirds power (centered) of the machine precision
        (False, False, 1e-5),
        (False, True, 1e-7),
    ],
)
def test_observed_information_matrix_ar1(approx_complex_step, approx_centered, rtol):
    cf = _ar1_closed_form(_AR1_ENDOG, *_AR1_PARAMS)
    mod = _ar1_model()
    kwds = {"approx_centered": approx_centered}
    if approx_complex_step is not None:
        kwds["approx_complex_step"] = approx_complex_step
    actual = mod.observed_information_matrix(_AR1_PARAMS, **kwds)
    # The cross term only comes from the first observation and is small; the
    # errors of the numerical derivatives scale with the largest element
    assert_allclose(actual, cf.oim, rtol=rtol, atol=rtol * np.max(np.abs(cf.oim)))
    if approx_complex_step is None:
        # The default for transformed parameters is the complex step
        desired = mod.observed_information_matrix(
            _AR1_PARAMS, approx_complex_step=True
        )
        assert_allclose(actual, desired, rtol=1e-15)


def test_observed_information_matrix_hessian_oim_ar1():
    # hessian(method="oim") is the negative of the information matrix
    cf = _ar1_closed_form(_AR1_ENDOG, *_AR1_PARAMS)
    mod = _ar1_model()
    actual = mod.hessian(_AR1_PARAMS, method="oim", approx_complex_step=False)
    assert_allclose(actual, -cf.oim, rtol=1e-5, atol=1e-5 * np.max(np.abs(cf.oim)))


def _oim_model(order):
    # AR(1) with a fixed AR coefficient, and AR(2), whose transformation of the
    # AR coefficients is not diagonal, with a fixed intercept
    infl = macrodata.load_pandas().data["infl"].to_numpy()
    mod = sarimax.SARIMAX(infl, order=order, trend="c")
    if order == (1, 0, 0):
        params, fixed = np.array([1.0, 0.5, 4.0]), {"ar.L1": 0.5}
    else:
        params, fixed = np.array([1.0, 0.5, 0.2, 4.0]), {"intercept": 1.0}
    free = [i for i, name in enumerate(mod.param_names) if name not in fixed]
    return mod, params, fixed, free


def _assert_matrix_close(actual, desired, rtol):
    # The off-diagonal elements for the intercept and the variance are zero in
    # theory and of the order of the approximation error in the
    # approximations, so atol is relative to the largest element
    assert_allclose(actual, desired, rtol=rtol, atol=rtol * np.abs(desired).max())


@pytest.mark.parametrize("order", [(1, 0, 0), (2, 0, 0)])
@pytest.mark.parametrize("approx_centered", [False, True])
def test_observed_information_matrix_untransformed(order, approx_centered):
    # With respect to the untransformed parameters u, the information matrix
    # is J' I(p) J, where I(p) is the information matrix at p = T(u) and J is
    # the Jacobian of T (both accurate to about 1e-11 here). The finite
    # differences of the Harvey partial derivatives have a relative error of
    # 3e-8 (forward) and 3e-11 (centered).
    mod, params, _, _ = _oim_model(order)
    unconstrained = mod.untransform_params(params)
    jacobian = approx_fprime(unconstrained, mod.transform_params, centered=True)
    desired = jacobian.T @ mod.observed_information_matrix(params) @ jacobian
    actual = mod.observed_information_matrix(
        unconstrained, transformed=False, approx_centered=approx_centered
    )
    _assert_matrix_close(actual, desired, rtol=1e-5 if approx_centered else 1e-4)


@pytest.mark.parametrize("order", [(1, 0, 0), (2, 0, 0)])
@pytest.mark.parametrize("transformed", [True, False])
def test_observed_information_matrix_fixed_params(order, transformed):
    # With fixed parameters, the information matrix of the free parameters is
    # that of the model without fixed parameters, at the same values,
    # restricted to the free parameters
    mod, params, fixed, free = _oim_model(order)
    unconstrained = mod.untransform_params(params)
    desired = mod.observed_information_matrix(params)
    if not transformed:
        jacobian = approx_fprime(unconstrained, mod.transform_params, centered=True)
        desired = jacobian.T @ desired @ jacobian
    desired = desired[np.ix_(free, free)]
    with mod.fix_params(fixed):
        actual = mod.observed_information_matrix(
            (params if transformed else unconstrained)[free],
            transformed=transformed,
            approx_centered=not transformed,
        )
    _assert_matrix_close(actual, desired, rtol=1e-8 if transformed else 1e-5)


@pytest.mark.parametrize("order", [(1, 0, 0), (2, 0, 0)])
def test_hessian_oim_fixed_params(order):
    mod, params, fixed, free = _oim_model(order)
    desired = -mod.observed_information_matrix(params)[np.ix_(free, free)]
    with mod.fix_params(fixed):
        actual = mod.hessian(params[free], method="oim")
    _assert_matrix_close(actual, desired, rtol=1e-8)


@pytest.mark.parametrize("approx_complex_step", [None, True, False])
def test_opg_information_matrix_ar1(approx_complex_step):
    cf = _ar1_closed_form(_AR1_ENDOG, *_AR1_PARAMS)
    mod = _ar1_model()
    kwds = {}
    if approx_complex_step is not None:
        kwds["approx_complex_step"] = approx_complex_step
    actual = mod.opg_information_matrix(_AR1_PARAMS, **kwds)
    # Forward differences are accurate to about 1e-8 relative to the scores
    rtol = 1e-5 if approx_complex_step is False else 1e-10
    assert_allclose(actual, cf.opg, rtol=rtol)


@pytest.mark.parametrize(
    "func",
    [
        "observed_information_matrix",
        "opg_information_matrix",
        "score_obs",
    ],
)
def test_untransformed_complex_step_raises(func):
    # Complex-step derivatives are not available for unconstrained parameters
    # in these methods, since transform_params need not be complex-analytic
    mod = _ar1_model()
    params = mod.untransform_params(_AR1_PARAMS)
    with pytest.raises(ValueError, match="Cannot use complex-step approximations"):
        getattr(mod, func)(params, transformed=False, approx_complex_step=True)


@pytest.mark.parametrize("approx_complex_step, rtol", [(True, 1e-10), (False, 1e-5)])
def test_score_obs_harvey_ar1(approx_complex_step, rtol):
    cf = _ar1_closed_form(_AR1_ENDOG, *_AR1_PARAMS)
    mod = _ar1_model()
    actual = mod.score_obs(
        _AR1_PARAMS, method="harvey", approx_complex_step=approx_complex_step
    )
    # The errors of the numerical derivatives scale with the largest score
    atol = rtol * np.max(np.abs(cf.score_obs))
    assert_allclose(actual, cf.score_obs, rtol=rtol, atol=atol)


def test_hessian_complex_step_ar1():
    # The default, second-order complex-step differentiation, is accurate to
    # the rounding error here
    cf = _ar1_closed_form(_AR1_ENDOG, *_AR1_PARAMS)
    mod = _ar1_model()
    assert_allclose(mod.hessian(_AR1_PARAMS), cf.hessian / mod.nobs, rtol=1e-8)


@pytest.mark.parametrize("scale", [1e-3, 1e-6])
def test_complex_step_derivatives_small_units_ar1(scale):
    # For data in small units, the variance is far below 0.1, the usual floor
    # of the steps of numerical derivatives, and steps of that size are far
    # too large for it
    endog = scale * _AR1_ENDOG
    params = _AR1_PARAMS * [1, scale**2]
    cf = _ar1_closed_form(endog, *params)
    mod = sarimax.SARIMAX(endog, order=(1, 0, 0))
    assert_allclose(mod.score(params), cf.score_obs.sum(0), rtol=1e-8)
    assert_allclose(mod.opg_information_matrix(params), cf.opg, rtol=1e-8)
    assert_allclose(mod.hessian(params), cf.hessian / mod.nobs, rtol=1e-7)
    # The steps of the Hessian need the loglikelihood of each observation,
    # which is not stored with memory conservation
    mod.ssm.memory_no_likelihood = True
    assert_allclose(mod.hessian(params), cf.hessian / mod.nobs, rtol=1e-7)
    assert mod.ssm.memory_no_likelihood


def test_hessian_complex_step_near_zero_coefficient_ar1():
    # Steps relative to a coefficient that is near zero, but whose scale is
    # not small, would be so small that rounding errors dominate
    params = np.array([1e-12, 1.5])
    cf = _ar1_closed_form(_AR1_ENDOG, *params)
    mod = _ar1_model()
    assert_allclose(mod.hessian(params), cf.hessian / mod.nobs, rtol=1e-8)


def test_hessian_complex_step_natural_units():
    # For data in natural units, where the scale of every parameter in one
    # observation is above 0.1, the steps are the usual ones,
    # EPS**(1/3) * max(|x|, 0.1), also for a coefficient below 0.1
    from statsmodels.tools.numdiff import approx_hess_cs

    endog = np.random.default_rng(0).standard_normal(200)
    mod = sarimax.SARIMAX(endog, order=(1, 0, 0))
    params = np.array([0.05, 1.0])
    epsilon = np.finfo(float).eps ** (1 / 3) * np.maximum(np.abs(params), 0.1)
    kwargs = {"transformed": True, "complex_step": True}
    desired = approx_hess_cs(params, mod.loglike, epsilon=epsilon, kwargs=kwargs)
    assert_allclose(mod.hessian(params, average=False), desired, rtol=1e-14)


@pytest.mark.parametrize("scale", [1e-3, 1e-6])
def test_observed_information_matrix_small_units(scale):
    # Rescaling the data by c rescales the variances by c**2 and the
    # loglikelihood by a constant, so the information matrix scales by
    # c**-4. In a local level model the forecast error variances are not
    # linear in the variances, so that complex steps that are large relative
    # to the variances give wrong derivatives. The identity is exact if the
    # filter does not stop at a steady state, which it detects with an
    # absolute tolerance.
    params = np.array([1.2, 0.3])
    info = []
    for c in [1, scale]:
        mod = structural.UnobservedComponents(
            c * _AR1_ENDOG, "llevel", use_exact_diffuse=True
        )
        mod.ssm.tolerance = 0
        info.append(mod.observed_information_matrix(c**2 * params))
    assert_allclose(info[1] * scale**4, info[0], rtol=1e-8)


@pytest.mark.parametrize("scale", [1e-2, 1e-3])
@pytest.mark.parametrize("approx_centered", [False, True])
def test_harvey_finite_difference_small_units(scale, approx_centered):
    # As above, the information matrix of the data rescaled by c, scaled back,
    # is that of the original data, and so are the Harvey scores, which scale
    # by c**-2. The reference are the complex-step derivatives of the original
    # data, exact to rounding error. Finite differences took the steps of a
    # parameter of 0.1 for the variances, far too large for data in small
    # units. They are accurate to about 1e-7 (forward) and 1e-9 (centered).
    params = np.array([1.2, 0.3])
    rtol = 1e-8 if approx_centered else 1e-6
    mods = []
    for c in [1, scale]:
        mod = structural.UnobservedComponents(
            c * _AR1_ENDOG, "llevel", use_exact_diffuse=True
        )
        mod.ssm.tolerance = 0
        mods.append(mod)
    kwds = {"approx_complex_step": False, "approx_centered": approx_centered}
    desired = mods[0].observed_information_matrix(params)
    actual = mods[1].observed_information_matrix(scale**2 * params, **kwds)
    assert_allclose(actual * scale**4, desired, rtol=rtol)
    desired = mods[0].score_obs(params, method="harvey")
    actual = mods[1].score_obs(scale**2 * params, method="harvey", **kwds)
    # The errors scale with the largest score
    atol = rtol * np.max(np.abs(desired))
    assert_allclose(actual * scale**2, desired, rtol=rtol, atol=atol)


@pytest.mark.parametrize("approx_centered", [False, True])
def test_hessian_finite_difference_ar1(approx_centered):
    # Second derivatives by finite differences of finite differences are only
    # accurate to about 2% here, so that they are checked to the precision
    # that catches a wrong element, scale or sign
    cf = _ar1_closed_form(_AR1_ENDOG, *_AR1_PARAMS)
    mod = _ar1_model()
    with pytest.warns(PrecisionWarning, match="finite differences"):
        actual = mod.hessian(
            _AR1_PARAMS, approx_complex_step=False, approx_centered=approx_centered
        )
    assert_allclose(actual, cf.hessian / mod.nobs, rtol=0.1)


@pytest.mark.parametrize("scale", [1e-2, 1e-3])
@pytest.mark.parametrize("approx_centered", [False, True])
def test_finite_difference_derivatives_small_units_ar1(scale, approx_centered):
    # Rescaling the data by c rescales the variance by c**2, and the first
    # and second derivatives with respect to it by c**-2 and c**-4, so that,
    # scaled back, the derivatives are those of the original data (closed
    # form). Finite differences took the steps of a parameter of 0.1 for the
    # variance, far too large for data in small units. The first derivatives
    # are accurate to about 1e-7 (forward) and 1e-9 (centered). As in
    # test_hessian_finite_difference_ar1, the second derivatives are far less
    # accurate, and forward differences of forward differences lose more
    # digits to the size of the loglikelihood, which grows in small units
    # (15% for the AR coefficient at 1e-3, with the same steps as before), so
    # they are checked to the precision that catches a wrong element or scale.
    cf = _ar1_closed_form(_AR1_ENDOG, *_AR1_PARAMS)
    mod = sarimax.SARIMAX(scale * _AR1_ENDOG, order=(1, 0, 0))
    params = _AR1_PARAMS * [1, scale**2]
    d = np.array([1, scale**2])
    kwds = {"approx_complex_step": False, "approx_centered": approx_centered}
    rtol = 1e-8 if approx_centered else 2e-6
    hessian_rtol = 0.1 if approx_centered else 0.5
    assert_allclose(mod.score(params, **kwds) * d, cf.score_obs.sum(0), rtol=rtol)
    # The errors scale with the largest score
    atol = rtol * np.max(np.abs(cf.score_obs))
    actual = mod.score_obs(params, **kwds) * d
    assert_allclose(actual, cf.score_obs, rtol=rtol, atol=atol)
    actual = mod.opg_information_matrix(params, **kwds) * np.outer(d, d)
    assert_allclose(actual, cf.opg, rtol=rtol)
    with pytest.warns(PrecisionWarning, match="finite differences"):
        actual = mod.hessian(params, **kwds) * np.outer(d, d)
    assert_allclose(actual, cf.hessian / mod.nobs, rtol=hessian_rtol)
    # The steps need the loglikelihood of each observation, which is not
    # stored with memory conservation
    mod.ssm.memory_no_likelihood = True
    with pytest.warns(PrecisionWarning, match="finite differences"):
        actual = mod.hessian(params, **kwds) * np.outer(d, d)
    assert_allclose(actual, cf.hessian / mod.nobs, rtol=hessian_rtol)
    assert mod.ssm.memory_no_likelihood


@pytest.mark.parametrize("scale", [1e-2, 1e-3])
def test_finite_difference_zero_variance_small_units(scale):
    # A variance at zero, the boundary, has no step relative to it. Its step
    # is that of its scale in one observation (here about that of the other
    # variance), which follows the units of the data. As above, the scores of
    # the rescaled data, scaled back, are those of the original data, whose
    # complex-step derivatives are exact to rounding error. Forward
    # differences are accurate to about 1e-7 here.
    params = np.array([1.2, 0.0])
    scores = []
    for c, kwds in [(1, {}), (scale, {"approx_complex_step": False})]:
        mod = structural.UnobservedComponents(
            c * _AR1_ENDOG, "llevel", use_exact_diffuse=True
        )
        mod.ssm.tolerance = 0
        scores.append(mod.score(c**2 * params, **kwds) * c**2)
    assert_allclose(scores[1], scores[0], rtol=1e-6)


def test_finite_difference_steps_natural_units():
    # For data in natural units, where the scale of every parameter in one
    # observation is above 0.1, the steps are the usual ones,
    # EPS**(1/2) * max(|x|, 0.1), also for a coefficient below 0.1
    endog = np.random.default_rng(0).standard_normal(200)
    mod = sarimax.SARIMAX(endog, order=(1, 0, 0))
    params = np.array([0.05, 1.0])
    epsilon = np.finfo(float).eps ** (1 / 2) * np.maximum(np.abs(params), 0.1)
    desired = approx_fprime(params, mod.loglike, epsilon=epsilon)
    actual = mod.score(params, approx_complex_step=False)
    assert_allclose(actual, desired, rtol=1e-14)


@pytest.mark.filterwarnings("error::RuntimeWarning")
def test_finite_difference_steps_variance_below_rounding():
    # A variance far below the rounding error of the loglikelihood, as
    # estimates at the boundary often are, does not change the loglikelihood
    # by a step relative to it, so that its scores give no scale. It keeps the
    # usual step, EPS**(1/2) * 0.1, and no warning is raised
    mod = structural.UnobservedComponents(_AR1_ENDOG, "llevel", use_exact_diffuse=True)
    params = np.array([1.2, 1e-20])
    epsilon = np.finfo(float).eps ** (1 / 2) * np.maximum(np.abs(params), 0.1)
    desired = approx_fprime(params, mod.loglike, epsilon=epsilon)
    actual = mod.score(params, approx_complex_step=False)
    assert_allclose(actual, desired, rtol=1e-14)


COV_NOT_PSD ="Covariance matrix is not positive semidefinite"


@pytest.mark.parametrize(
    "approx_centered, approx_type",
    [(False, "finite differences"), (True, "centered finite differences")],
)
def test_cov_params_approx_finite_difference(approx_centered, approx_type):
    cf = _ar1_closed_form(_AR1_ENDOG, *_AR1_PARAMS)
    mod = _ar1_model()
    cov_kwds = {"approx_complex_step": False, "approx_centered": approx_centered}
    # minus the Hessian is indefinite at these parameters (see
    # test_cov_params_approx_not_psd_warns)
    with pytest.warns(PrecisionWarning, match="finite differences"):
        with pytest.warns(HessianInversionWarning, match=COV_NOT_PSD):
            res = mod.filter(_AR1_PARAMS, cov_type="approx", cov_kwds=cov_kwds)
    assert res.cov_kwds["description"] == (
        f"Covariance matrix calculated using numerical ({approx_type})"
        " differentiation."
    )
    # As above, the finite difference Hessian is only accurate to about 2%
    desired = np.linalg.inv(-cf.hessian)
    assert_allclose(res.cov_params_default, desired, rtol=0.1)


@pytest.mark.parametrize("approx_centered", [False, True])
def test_cov_params_robust_approx_finite_difference(approx_centered):
    # The Hessian of "robust_approx" ignored approx_centered and used forward
    # differences
    infl = macrodata.load_pandas().data["infl"].to_numpy()
    mod = sarimax.SARIMAX(infl, order=(1, 0, 1))
    params = [0.98, -0.61, 5.3]
    cov_kwds = {"approx_complex_step": False, "approx_centered": approx_centered}
    with pytest.warns(PrecisionWarning, match="finite differences"):
        res = mod.smooth(params, cov_type="robust_approx", cov_kwds=cov_kwds)
    cov_opg = mod.smooth(params, cov_type="opg", cov_kwds=cov_kwds).cov_params_default
    with pytest.warns(PrecisionWarning, match="finite differences"):
        hessian = res.nobs_effective * mod.hessian(
            params,
            method="approx",
            approx_complex_step=False,
            approx_centered=approx_centered,
        )
    desired = np.linalg.pinv(hessian @ cov_opg @ hessian)
    assert_allclose(res.cov_params_default, desired, rtol=1e-8)

    if approx_centered:
        # Close to the complex-step result, the errors of the standard errors
        # are about 0.1% with centered and 1.5% with forward differences
        desired = mod.smooth(params, cov_type="robust_approx").bse
        assert_allclose(res.bse, desired, rtol=5e-3)


@pytest.mark.parametrize("method", ["fit", "smooth", "filter"])
def test_cov_kwds_not_changed(method):
    # The dict of the caller is not changed, so that a second call with it
    # uses the centered finite differences that it asks for. The keys were
    # removed from it, and the second call used complex-step differentiation,
    # whose variances differ here by 0.1% to 7%.
    endog = np.random.default_rng(20261219).standard_normal(100)
    mod = sarimax.SARIMAX(endog, order=(1, 0, 0))
    func = getattr(mod, method)
    args, kwds = ((), {"disp": False}) if method == "fit" else (([0.1, 1.0],), {})
    cov_kwds = {"approx_complex_step": False, "approx_centered": True}
    for _ in range(2):
        with pytest.warns(PrecisionWarning, match="finite differences"):
            res = func(*args, cov_type="approx", cov_kwds=cov_kwds, **kwds)
        assert cov_kwds == {"approx_complex_step": False, "approx_centered": True}
        assert "(centered finite differences)" in res.cov_kwds["description"]
        with pytest.warns(PrecisionWarning, match="finite differences"):
            hessian = mod.hessian(
                res.params, approx_complex_step=False, approx_centered=True
            )
        desired = np.linalg.inv(-res.nobs_effective * hessian)
        # An element that is exactly zero in desired is rounding error in
        # cov_params() (-2.6e-18 against 0.0 on Pyodide), so atol is small
        # relative to the largest element instead of zero
        assert_allclose(
            res.cov_params(), desired, rtol=1e-10, atol=1e-12 * np.abs(desired).max()
        )


def test_cov_params_approx_not_psd_warns():
    # At these parameters minus the Hessian of the loglikelihood (closed
    # form) is indefinite, so the covariance matrix computed from its inverse
    # has a negative eigenvalue. It is returned unchanged, with a warning and
    # a note in the summary.
    cf = _ar1_closed_form(_AR1_ENDOG, *_AR1_PARAMS)
    assert np.linalg.eigvalsh(-cf.hessian)[0] < 0
    with pytest.warns(HessianInversionWarning, match=COV_NOT_PSD):
        res = _ar1_model().filter(_AR1_PARAMS, cov_type="approx")
    assert_allclose(res.cov_params_default, np.linalg.inv(-cf.hessian), rtol=1e-6)
    assert COV_NOT_PSD in res.summary().as_text()


def test_cov_params_approx_not_psd_fixed_params():
    # Only the free parameters are checked. At these parameters the second
    # derivative of the loglikelihood in sigma2 is positive (closed form): with
    # the AR coefficient fixed, the variance of sigma2 is negative, and with
    # sigma2 fixed, the variance of the AR coefficient is positive
    cf = _ar1_closed_form(_AR1_ENDOG, *_AR1_PARAMS)
    mod = _ar1_model()
    with mod.fix_params({"ar.L1": _AR1_PARAMS[0]}):
        with pytest.warns(HessianInversionWarning, match=COV_NOT_PSD):
            res = mod.filter(_AR1_PARAMS[1:], cov_type="approx")
    assert_allclose(res.cov_params_default[1, 1], -1 / cf.hessian[1, 1], rtol=1e-6)
    with mod.fix_params({"sigma2": _AR1_PARAMS[1]}):
        with warnings.catch_warnings():
            warnings.simplefilter("error", HessianInversionWarning)
            res = mod.filter(_AR1_PARAMS[:1], cov_type="approx")
    assert_allclose(res.cov_params_default[0, 0], -1 / cf.hessian[0, 0], rtol=1e-6)


def test_cov_params_approx_positive_definite_no_warning():
    params = [0.2, 0.5]
    cf = _ar1_closed_form(_AR1_ENDOG, *params)
    assert np.linalg.eigvalsh(-cf.hessian)[0] > 0
    with warnings.catch_warnings():
        warnings.simplefilter("error", HessianInversionWarning)
        res = _ar1_model().filter(params, cov_type="approx")
    assert_allclose(res.cov_params_default, np.linalg.inv(-cf.hessian), rtol=1e-6)
    assert COV_NOT_PSD not in res.summary().as_text()


@pytest.mark.parametrize("cov_type", ["oim", "opg", "robust", "robust_approx"])
def test_cov_params_not_approx_no_psd_warning(cov_type):
    # The other covariance matrices are positive semidefinite by
    # construction (the information matrix of Harvey (1989) and the outer
    # product of the scores are sums of outer products), also where the
    # Hessian is indefinite
    with warnings.catch_warnings():
        warnings.simplefilter("error", HessianInversionWarning)
        res = _ar1_model().filter(_AR1_PARAMS, cov_type=cov_type)
    assert np.all(np.linalg.eigvalsh(res.cov_params_default) > 0)
    assert COV_NOT_PSD not in res.summary().as_text()


def test_summary_cov_not_psd_only_approx():
    # Rounding errors can give the covariance matrices that are positive
    # semidefinite by construction small negative eigenvalues (about -1e-6
    # after scaling to a unit diagonal, for some SARIMAX models with
    # cov_type="opg"). The summary does not report them.
    # the results, not their wrapper, whose attributes summary uses
    res = _ar1_model().filter([0.2, 0.5], cov_type="opg")._results
    eigvals, eigvecs = np.linalg.eigh(res.cov_params_default)
    eigvals[0] = -1e-6 * eigvals[-1]
    res.cov_params_default = (eigvecs * eigvals) @ eigvecs.T
    assert COV_NOT_PSD not in res.summary().as_text()
    # the same matrix from the numerical Hessian is reported
    res.cov_type = "approx"
    assert COV_NOT_PSD in res.summary().as_text()


def test_cov_params_approx_zero_variance_no_warning():
    # The coefficient of an exog column of zeros does not change the
    # loglikelihood, so its variance is zero: the covariance matrix is
    # singular, but positive semidefinite, and the scaling of the check
    # leaves the zero variance alone (no division by zero)
    endog = np.random.default_rng(1).standard_normal(50)
    mod = sarimax.SARIMAX(endog, order=(1, 0, 0), exog=np.zeros(50))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        res = mod.filter([0.5, 0.1, 1.0], cov_type="approx")
    # atol: the exact row is zero; the other variances are about 0.03, 0.07
    assert_allclose(res.cov_params_default[0], 0, atol=1e-12)
    assert np.all(np.diag(res.cov_params_default)[1:] > 0.01)


def test_cov_params_approx_nan_summary():
    # With a NaN variance the covariance matrix cannot be computed and is
    # NaN; the summary does not call it not positive semidefinite
    endog = np.random.default_rng(0).standard_normal(20)
    res = sarimax.SARIMAX(endog, order=(1, 0, 0)).filter(
        [0.5, np.nan], cov_type="approx"
    )
    assert np.all(np.isnan(res.cov_params_default))
    # the heteroskedasticity test of the summary warns for NaN residuals
    with pytest.warns(UserWarning, match="subset of data"):
        text = res.summary().as_text()
    assert COV_NOT_PSD not in text


def test_aicc_ar1():
    # aicc = -2 llf + 2 k n / (n - k - 1), with k = 2 parameters
    cf = _ar1_closed_form(_AR1_ENDOG, *_AR1_PARAMS)
    res = _ar1_model().filter(_AR1_PARAMS)
    nobs, k = len(_AR1_ENDOG), 2
    desired = -2 * cf.llf + 2 * k + 2 * k * (k + 1) / (nobs - k - 1)
    assert_allclose(res.aicc, desired, rtol=1e-12)


# Parameters near the maximum, where the Hessian is negative definite
_AR1_DEFINITE_PARAMS = np.array([0.5, 0.5])


@pytest.mark.parametrize(
    "cov_type", ["approx", "oim", "opg", "robust_oim", "robust_approx"]
)
@pytest.mark.parametrize("fixed", [False, True])
def test_cov_params_large_units_ar1(cov_type, fixed):
    # For data in large units there is far less information about the
    # variance than about the AR coefficient. Cutting off small singular
    # values relative to the largest dropped the direction of the variance,
    # so that every covariance matrix was wrong and singular.
    scale = 1e5
    endog = scale * _AR1_ENDOG
    params = _AR1_DEFINITE_PARAMS * [1, scale**2]
    cf = _ar1_closed_form(endog, *params)
    nobs = len(endog)
    info = {"approx": -cf.hessian, "oim": nobs * cf.oim, "opg": nobs * cf.opg}
    if cov_type.startswith("robust"):
        inv = np.linalg.inv(info[cov_type.split("_")[1]])
        desired = inv @ info["opg"] @ inv
    else:
        desired = np.linalg.inv(info[cov_type])
    if fixed:
        # With the intercept fixed at zero, the model is the same
        mod = sarimax.SARIMAX(endog, order=(1, 0, 0), trend="c")
        with mod.fix_params({"intercept": 0.0}):
            res = mod.smooth(params, cov_type=cov_type)
        actual = res.cov_params()[1:, 1:]
    else:
        mod = sarimax.SARIMAX(endog, order=(1, 0, 0))
        res = mod.smooth(params, cov_type=cov_type)
        actual = res.cov_params()
    assert_allclose(actual, desired, rtol=1e-6)
    assert "singular" not in str(res.summary())


def test_apply_large_units_ar1():
    # apply, append and extend keep the covariance matrix with cov_type
    # "custom", whose rank decides whether summary warns that it is singular
    scale = 1e5
    endog = scale * _AR1_ENDOG
    params = _AR1_DEFINITE_PARAMS * [1, scale**2]
    res = sarimax.SARIMAX(endog, order=(1, 0, 0)).smooth(params)
    res_apply = res.apply(endog)
    assert res_apply.cov_type == "opg"
    assert "singular" not in str(res_apply.summary())


@pytest.mark.parametrize("cov_type", ["approx", "opg"])
def test_cov_params_parameter_without_information_ar1(cov_type):
    # The coefficient of a regressor that is zero has no information: its
    # row of the covariance matrix is zero, the other rows are those of the
    # model without it, and the covariance matrix is singular
    cf = _ar1_closed_form(_AR1_ENDOG, *_AR1_DEFINITE_PARAMS)
    nobs = len(_AR1_ENDOG)
    info = {"approx": -cf.hessian, "opg": nobs * cf.opg}[cov_type]
    mod = sarimax.SARIMAX(_AR1_ENDOG, exog=np.zeros(nobs), order=(1, 0, 0))
    res = mod.smooth(np.r_[1.0, _AR1_DEFINITE_PARAMS], cov_type=cov_type)
    cov = res.cov_params()
    # The zeros are those of the pseudo-inverse, up to its rounding errors
    assert_allclose(cov[0], np.zeros(3), atol=1e-12 * np.abs(cov).max())
    assert_allclose(cov[1:, 1:], np.linalg.inv(info), rtol=1e-6)
    # The z-statistic of the coefficient divides by its standard error of 0
    with np.errstate(divide="ignore"):
        summary = str(res.summary())
    assert "singular" in summary


def test_lutkepohl_information_criteria_time_varying_state_cov_raises():
    endog = np.array([1.0, 2.0, 1.5])
    mod = MLEModel(
        endog,
        k_states=1,
        design=[[1.0]],
        transition=[[1.0]],
        selection=[[1.0]],
        state_cov=np.ones((1, 1, 3)),
        initialization="approximate_diffuse",
    )
    res = mod.filter([])
    # The standard criteria are available
    assert_allclose(res.info_criteria("aic"), -2 * res.llf, rtol=1e-12)
    with pytest.raises(ValueError, match="time-varying state covariance"):
        res.info_criteria("aic", method="lutkepohl")


def test_states_unsupported_index_warns():
    endog = pd.Series([1.0, 2.0, 1.5], index=[0.5, 1.5, 2.5])
    with pytest.warns(ValueWarning, match="unsupported index"):
        mod = MLEModel(endog, **kwargs)
    res = mod.filter([])
    with pytest.warns(ValueWarning, match="No supported index is available"):
        states = res.states
    assert_allclose(states.filtered, res.filtered_state.T, rtol=1e-15)
    assert_equal(states.filtered.index.to_numpy(), np.arange(3))


@pytest.mark.parametrize("extend_model", [None, True])
def test_get_forecast_date_steps_ar1(extend_model):
    # The h-step forecast is phi**h y_n, with variance
    # sigma2 (1 + phi**2 + ... + phi**(2 (h - 1)))
    index = pd.date_range("2000-01-01", periods=len(_AR1_ENDOG), freq="MS")
    endog = pd.Series(_AR1_ENDOG, index=index)
    phi, sigma2 = _AR1_PARAMS
    res = sarimax.SARIMAX(endog, order=(1, 0, 0)).filter(_AR1_PARAMS)
    horizon = np.arange(1, 4)
    desired_mean = phi**horizon * _AR1_ENDOG[-1]
    desired_var = sigma2 * np.cumsum(phi ** (2 * (horizon - 1)))
    for steps in [3, "2000-09-01"]:
        fcast = res.get_forecast(steps, extend_model=extend_model)
        assert_allclose(fcast.predicted_mean, desired_mean, rtol=1e-12)
        assert_allclose(fcast.var_pred_mean, desired_var, rtol=1e-12)
        assert fcast.predicted_mean.index.equals(
            pd.date_range("2000-07-01", periods=3, freq="MS")
        )


def _ar1_simulate_closed_form(initial_state, phi, state_shocks):
    # The AR(1) model of SARIMAX has no measurement error, so that the
    # observation is the state: y_0 = initial_state, y_{t+1} = phi y_t + eta_t
    out = [initial_state]
    for eta in state_shocks[:-1]:
        out.append(phi * out[-1] + eta)
    return np.array(out)


_SIM_SHOCKS = np.array([0.5, -1.0, 0.25, 2.0])


@pytest.fixture
def ar1_dated():
    index = pd.date_range("2000-01-01", periods=24, freq="MS")
    endog = pd.Series(np.random.default_rng(1234).standard_normal(24), index=index)
    mod = sarimax.SARIMAX(endog, order=(1, 0, 0))
    params = np.array([0.6, 2.0])
    return mod, params


@pytest.mark.parametrize("anchor", [12, -12, "2001", "2001-01-01"])
@pytest.mark.parametrize("on_results", [False, True])
def test_simulate_anchor_ar1(ar1_dated, anchor, on_results):
    # The year "2001" covers 12 dates, so that its location is a slice
    mod, params = ar1_dated
    sim_kwds = {
        "anchor": anchor,
        "initial_state": [1.5],
        "state_shocks": _SIM_SHOCKS,
        "measurement_shocks": np.zeros(4),
    }
    if on_results:
        sim = mod.filter(params).simulate(4, **sim_kwds)
    else:
        sim = mod.simulate(params, 4, **sim_kwds)
    desired = _ar1_simulate_closed_form(1.5, params[0], _SIM_SHOCKS)
    assert_allclose(sim, desired, rtol=1e-12)
    assert sim.index[0] == pd.Timestamp("2001-01-01")


@pytest.mark.parametrize("anchor", [12, "2001"])
def test_results_simulate_anchor_initial_state_drawn_ar1(ar1_dated, anchor):
    # Without an initial state, the results draw it from the predicted state
    # at the anchor, which is N(phi y_11, sigma2) for the AR(1)
    mod, params = ar1_dated
    phi, sigma2 = params
    sim = mod.filter(params).simulate(
        4,
        anchor=anchor,
        state_shocks=_SIM_SHOCKS,
        measurement_shocks=np.zeros(4),
        rng=np.random.default_rng(4290),
    )
    mean = phi * mod.endog[11, 0]
    initial_state = np.random.default_rng(4290).multivariate_normal(
        [mean], [[sigma2]], size=1
    )[0, 0]
    desired = _ar1_simulate_closed_form(initial_state, phi, _SIM_SHOCKS)
    assert_allclose(sim, desired, rtol=1e-12)


def test_simulate_out_of_sample_extend_model_ar1(ar1_dated):
    mod, params = ar1_dated
    sim = mod.simulate(
        params,
        4,
        anchor="end",
        initial_state=[1.5],
        state_shocks=_SIM_SHOCKS,
        measurement_shocks=np.zeros(4),
        extend_model=True,
    )
    desired = _ar1_simulate_closed_form(1.5, params[0], _SIM_SHOCKS)
    assert_allclose(sim, desired, rtol=1e-12)
    assert sim.index[0] == pd.Timestamp("2002-01-01")


def test_simulate_initial_state_per_repetition_ar1(ar1_dated):
    # One initial state for each repetition, as columns
    mod, params = ar1_dated
    sim = mod.simulate(
        params,
        4,
        initial_state=[[1.5, -2.0]],
        repetitions=2,
        state_shocks=_SIM_SHOCKS,
        measurement_shocks=np.zeros(4),
    )
    for i, initial_state in enumerate([1.5, -2.0]):
        desired = _ar1_simulate_closed_form(initial_state, params[0], _SIM_SHOCKS)
        assert_allclose(sim.iloc[:, i], desired, rtol=1e-12)


@pytest.mark.parametrize("on_results", [False, True])
def test_simulate_anchor_invalid_raises(ar1_dated, on_results):
    mod, params = ar1_dated
    if on_results:
        func = mod.filter(params).simulate
    else:

        def func(*args, **kwds):
            return mod.simulate(params, *args, **kwds)

    with pytest.raises(ValueError, match="Cannot anchor simulation outside"):
        func(4, anchor=25, initial_state=[1.5])
    if not on_results:
        # The results object draws the initial state from the predicted state
        with pytest.raises(ValueError, match="must provide a value for"):
            func(4, anchor=10)


@pytest.fixture
def time_varying_ar1():
    # An AR(1) state with a time-varying coefficient phi_t, observed without
    # noise. The impulse response to a unit shock at the anchor a is
    # prod(phi_{a+1}, ..., phi_{a+h}) for h = 0, 1, ...
    index = pd.date_range("2000-01-01", periods=24, freq="MS")
    phis = np.linspace(0.1, 0.9, 24)
    mod = MLEModel(
        pd.Series(np.zeros(24), index=index),
        k_states=1,
        design=[[1.0]],
        transition=phis[None, None, :],
        selection=[[1.0]],
        state_cov=[[1.0]],
        obs_cov=[[0.0]],
        initialization="diffuse",
    )
    return mod, phis


@pytest.mark.parametrize("anchor", [12, -12, "2001", "2001-01-01"])
def test_impulse_responses_anchor_time_varying(time_varying_ar1, anchor):
    mod, phis = time_varying_ar1
    irfs = mod.impulse_responses([], steps=4, anchor=anchor)
    desired = np.r_[1.0, np.cumprod(phis[13:16])]
    assert_allclose(irfs, desired, rtol=1e-12)


@pytest.mark.parametrize("anchor", [24, "2002-01-01"])
def test_impulse_responses_anchor_out_of_sample_raises(time_varying_ar1, anchor):
    mod, _ = time_varying_ar1
    with pytest.raises(ValueError, match="Cannot anchor impulse responses outside"):
        mod.impulse_responses([], steps=4, anchor=anchor)


def test_impulse_responses_extend_model_time_varying_regression():
    # A regression with a random walk coefficient beta_t: y_t = x_t beta_t +
    # e_t. The response of y_{a+1+h} to a unit shock to beta at the anchor a
    # is x_{a+1+h}, so that responses beyond the sample need new exog values,
    # which the extended model takes
    rng = np.random.default_rng(5)
    exog = rng.standard_normal(23)
    endog = 0.7 * exog[:20] + rng.standard_normal(20)
    mod = sarimax.SARIMAX(
        endog,
        exog=exog[:20],
        order=(0, 0, 0),
        time_varying_regression=True,
        mle_regression=False,
    )
    res = mod.smooth([0.5, 1.0])
    for extend_model in [None, True]:
        irfs = res.impulse_responses(
            steps=3, anchor="end", exog=exog[20:], extend_model=extend_model
        )
        assert_allclose(irfs, exog[20:], rtol=1e-12)


def test_validate_out_of_sample_exog():
    # A forecast of a model with exog needs exog values, and exog values for
    # an in-sample prediction are ignored with a warning
    rng = np.random.default_rng(2207)
    exog = rng.standard_normal(30)
    endog = rng.standard_normal((30, 2))
    res = sarimax.SARIMAX(endog[:, 0], exog=exog, order=(1, 0, 0)).smooth(
        [0.5, 0.5, 1.0]
    )
    with pytest.raises(ValueError, match="require additional exogenous values"):
        res.forecast(2)
    mod = varmax.VARMAX(endog, exog=exog, order=(1, 0), trend="n")
    res = mod.smooth(mod.start_params)
    desired = res.get_prediction(start=25, end=29).predicted_mean
    with pytest.warns(ValueWarning, match="`exog` argument ignored"):
        pred = res.get_prediction(start=25, end=29, exog=exog[:2])
    assert_allclose(pred.predicted_mean, desired, rtol=1e-15)


def test_fit_untransformed_start_params_and_flags():
    # Newton with no iterations returns the start parameters, so that the
    # parameters, the score and the Hessian are evaluated at known values
    mod = _ar1_model()
    uparams = mod.untransform_params(_AR1_PARAMS)
    res = mod.fit(
        start_params=uparams,
        transformed=False,
        method="newton",
        maxiter=0,
        disp=0,
        warn_convergence=False,
    )
    assert_allclose(res.mle_settings["start_params"], uparams, rtol=1e-15)
    assert_allclose(res.params, _AR1_PARAMS, rtol=1e-14)

    # Additional flags are passed on to the score: here a centered finite
    # difference score, which differs from the forward one by about 1e-7
    flags = {"approx_centered": True}
    with pytest.warns(PrecisionWarning, match="finite differences"):
        res = mod.fit(
            start_params=_AR1_PARAMS,
            method="newton",
            maxiter=0,
            disp=0,
            warn_convergence=False,
            optim_complex_step=False,
            flags=flags,
        )
    (fargs_flags,) = res.mle_settings["fargs"]
    assert fargs_flags["approx_centered"] is True
    score = mod.score(
        uparams, transformed=False, approx_complex_step=False, approx_centered=True
    )
    assert_allclose(res.mle_retvals["score"], -score / mod.nobs, rtol=1e-12)


class _CustomResults(MLEResults):
    pass


class _CustomResultsWrapper(MLEResultsWrapper):
    pass


def test_filter_results_class_or_wrapper_class():
    # Either class can be given alone; the other is the model's default
    cf = _ar1_closed_form(_AR1_ENDOG, *_AR1_PARAMS)
    mod = _ar1_model()
    default = mod.filter(_AR1_PARAMS)
    res = mod.filter(_AR1_PARAMS, results_class=_CustomResults)
    assert type(res) is type(default)
    assert type(res._results) is _CustomResults
    assert_allclose(res.llf, cf.llf, rtol=1e-12)
    res = mod.filter(_AR1_PARAMS, results_wrapper_class=_CustomResultsWrapper)
    assert type(res) is _CustomResultsWrapper
    assert type(res._results) is type(default._results)
    assert_allclose(res.llf, cf.llf, rtol=1e-12)


def test_filter_results_without_smoother():
    # With results_class=FilterResults, the state space model only filters.
    # extend then filters the new data from the predicted state at the end
    # of the sample, so that its loglikelihood is the remainder of that of
    # the whole sample. news needs the smoother.
    index = pd.date_range("2000-01-01", periods=len(_AR1_ENDOG), freq="MS")
    endog = pd.Series(_AR1_ENDOG, index=index)
    mod = sarimax.SARIMAX(
        endog.iloc[:4], order=(1, 0, 0), results_class=kalman_filter.FilterResults
    )
    res = mod.filter(_AR1_PARAMS)
    assert res.smoother_results is None
    res_extend = res.extend(endog.iloc[4:])
    assert res_extend.smoother_results is None
    cf = _ar1_closed_form(_AR1_ENDOG, *_AR1_PARAMS)
    assert_allclose(res_extend.llf, cf.llf_obs[4:].sum(), rtol=1e-12)
    with pytest.raises(ValueError, match="without Kalman smoother results"):
        res.news(res_extend, impact_date=5)


def test_append_refit_fixed_params():
    # With the scale concentrated out and the autoregressive coefficient
    # fixed, refitting estimates nothing, and the scale is the closed form
    # sum(v_t**2 / f_t) / n of the appended sample with f_t = F_t / sigma2
    endog = np.r_[_AR1_ENDOG, 0.6, -0.1]
    phi = 0.5
    mod = sarimax.SARIMAX(endog[:6], order=(1, 0, 0), concentrate_scale=True)
    res = mod.fit_constrained({"ar.L1": phi}, disp=0)
    res_append = res.append(endog[6:], refit=True, fit_kwargs={"disp": 0})
    assert res_append.fixed_params == ["ar.L1"]
    assert_allclose(res_append.params, [phi], rtol=1e-15)
    v = np.r_[endog[0] * np.sqrt(1 - phi**2), endog[1:] - phi * endog[:-1]]
    assert_allclose(res_append.scale, np.sum(v**2) / len(endog), rtol=1e-12)


def test_append_refit():
    # Refitting after append is the same fit as on the whole dataset, from
    # the parameters of the first fit
    endog = np.random.default_rng(4425).standard_normal(40)
    res = sarimax.SARIMAX(endog[:30], order=(1, 0, 0)).fit(disp=0)
    res_append = res.append(endog[30:], refit=True, fit_kwargs={"disp": 0})
    desired = sarimax.SARIMAX(endog, order=(1, 0, 0)).fit(
        start_params=res.params, disp=0
    )
    assert_equal(res_append.nobs, 40)
    assert_allclose(res_append.params, desired.params, rtol=1e-12)
    assert_allclose(res_append.llf, desired.llf, rtol=1e-12)


def test_get_prediction_low_memory_filtered():
    # Without the filtered states (low memory), filtered predictions are NaN,
    # while the one-step-ahead predictions phi y_{t-1} are available
    phi = _AR1_PARAMS[0]
    # the default covariance matrix with low memory is cov_type="approx",
    # which is not positive semidefinite at these parameters
    with pytest.warns(HessianInversionWarning, match=COV_NOT_PSD):
        res = _ar1_model().filter(_AR1_PARAMS, low_memory=True)
    pred = res.get_prediction(start=1, end=5, information_set="filtered")
    assert np.all(np.isnan(pred.predicted_mean))
    assert np.all(np.isnan(pred.var_pred_mean))
    pred = res.get_prediction(start=1, end=5, information_set="predicted")
    assert_allclose(pred.predicted_mean, phi * _AR1_ENDOG[:-1], rtol=1e-12)


@pytest.mark.parametrize("signal_only", [False, True])
@pytest.mark.parametrize("low_memory", [True, False])
def test_get_prediction_smoothed_without_smoother_raises(low_memory, signal_only):
    # Smoothed predictions need the output of the Kalman smoother, which the
    # results of filter (with or without low_memory) do not have. This raised
    # "AttributeError: 'NoneType' object has no attribute 'shape'".
    endog = np.random.default_rng(1357).standard_normal(11)
    mod = sarimax.SARIMAX(endog, order=(1, 0, 0))
    res = mod.filter([0.5, 1.0], low_memory=low_memory)
    with pytest.raises(ValueError, match="output of the Kalman smoother"):
        res.get_prediction(information_set="smoothed", signal_only=signal_only)


@pytest.mark.parametrize("signal_only", [False, True])
def test_get_prediction_smoothed_and_predicted(signal_only):
    # The smoothed predictions of a zero-mean AR(1) are its smoothed state,
    # and the predicted ones of the results of filter are phi y_{t-1}
    endog = np.random.default_rng(1357).standard_normal(11)
    mod = sarimax.SARIMAX(endog, order=(1, 0, 0))
    res = mod.smooth([0.5, 1.0])
    actual = res.get_prediction(information_set="smoothed", signal_only=signal_only)
    assert_allclose(actual.predicted_mean, res.smoothed_state[0], rtol=1e-12)
    res = mod.filter([0.5, 1.0])
    actual = res.get_prediction(signal_only=signal_only)
    assert_allclose(actual.predicted_mean[1:], 0.5 * endog[:-1], rtol=1e-12)


@pytest.fixture
def ar1_vintages():
    # The previous vintage has n observations; the updated vintage revises
    # the last of them by 1.5 and adds one
    nobs = 12
    index = pd.date_range("2000-01-01", periods=nobs + 1, freq="MS")
    endog = np.random.default_rng(42).standard_normal(nobs + 1)
    revised = endog.copy()
    revised[nobs - 1] += 1.5
    previous = pd.Series(endog[:nobs], index=index[:nobs], name="y")
    updated = pd.Series(revised, index=index, name="y")
    params = [0.6, 2.0]
    res_previous = sarimax.SARIMAX(previous, order=(1, 0, 0)).smooth(params)
    res_updated = sarimax.SARIMAX(updated, order=(1, 0, 0)).smooth(params)
    return res_previous, res_updated, previous, updated


@pytest.mark.parametrize("revisions_details_start", [11, "2000-12", "2000-12-01"])
@pytest.mark.parametrize("state_index", [None, [0]])
def test_news_revisions_details_start_ar1(
    ar1_vintages, revisions_details_start, state_index
):
    # The forecast of y_{n+1} is phi y_n given the updated data and
    # phi**2 y_{n-1} given the previous data. The revision of y_{n-1}
    # changes the latter by phi**2 1.5, and the news is
    # phi (y_n - phi y_{n-1}), with the revised y_{n-1}.
    res_previous, res_updated, previous, updated = ar1_vintages
    nobs = len(previous)
    phi = 0.6
    news = res_previous.news(
        res_updated,
        impact_date=nobs + 1,
        revisions_details_start=revisions_details_start,
        state_index=state_index,
    )
    total = phi * updated.iloc[nobs] - phi**2 * previous.iloc[nobs - 1]
    revision = phi**2 * 1.5
    update = phi * (updated.iloc[nobs] - phi * updated.iloc[nobs - 1])
    assert_allclose(news.total_impacts.to_numpy(), [[total]], rtol=1e-12)
    # The revision of observation 11 is shown in detail, so that the grouped
    # impact is zero up to rounding
    assert_allclose(
        news.revision_detailed_impacts.to_numpy(), [[revision]], rtol=1e-12
    )
    assert_allclose(
        news.revision_grouped_impacts.to_numpy(), [[0.0]], atol=1e-12 * revision
    )
    assert_allclose(news.update_impacts.to_numpy(), [[update]], rtol=1e-12)


def test_news_return_raw_ar1(ar1_vintages):
    res_previous, res_updated, previous, updated = ar1_vintages
    nobs = len(previous)
    phi = 0.6
    raw = res_previous.news(res_updated, impact_date=nobs + 1, return_raw=True)
    assert not isinstance(raw, NewsResults)
    assert_allclose(
        raw.post_impacted_forecasts, [[phi * updated.iloc[nobs]]], rtol=1e-12
    )
    assert_allclose(
        raw.prev_impacted_forecasts, [[phi**2 * previous.iloc[nobs - 1]]], rtol=1e-12
    )


@pytest.mark.parametrize("state_index", [[-1], [1], [0, 1]])
def test_news_state_index_invalid_raises(ar1_vintages, state_index):
    res_previous, res_updated, _, _ = ar1_vintages
    match = "negative indexes" if min(state_index) < 0 else "too large"
    with pytest.raises(ValueError, match=match):
        res_previous.news(res_updated, impact_date=13, state_index=state_index)


_VARX_COEF_AR = np.array([[0.5, 0.1], [-0.2, 0.3]])
_VARX_COEF_EXOG = np.array([0.4, -0.7])
_VARX_PARAMS = np.r_[_VARX_COEF_AR.ravel(), _VARX_COEF_EXOG, 1.0, 0.2, 1.0]


def _varx1_forecast(endog_last, exog_future):
    # Forecasts of a VARX(1), y_t = A y_{t-1} + B x_t + e_t, given the last
    # observation and the future exog
    out = []
    for value in exog_future:
        endog_last = _VARX_COEF_AR @ endog_last + _VARX_COEF_EXOG * value
        out.append(endog_last)
    return np.array(out)


@pytest.fixture
def varx1_data():
    nobs = 15
    rng = np.random.default_rng(4486)
    exog = rng.standard_normal(nobs + 3)
    endog = rng.standard_normal((nobs + 1, 2))

    def fitted(n):
        mod = varmax.VARMAX(endog[:n], exog=exog[:n], order=(1, 0), trend="n")
        return mod.smooth(_VARX_PARAMS)

    return fitted, endog, exog, nobs


@pytest.mark.parametrize("as_list", [False, True])
def test_news_comparison_with_longer_exog(varx1_data, as_list):
    # The exog of the comparison dataset has one more period than its endog,
    # so that the dataset is extended by missing values
    fitted, endog, exog, nobs = varx1_data
    res = fitted(nobs)
    comparison = endog.tolist() if as_list else endog
    news = res.news(comparison, exog=exog[: nobs + 2], impact_date=nobs + 1)
    post = _varx1_forecast(endog[nobs], exog[nobs + 1 : nobs + 2])[-1]
    prev = _varx1_forecast(endog[nobs - 1], exog[nobs : nobs + 2])[-1]
    assert_allclose(news.post_impacted_forecasts.to_numpy(), [post], rtol=1e-12)
    assert_allclose(news.prev_impacted_forecasts.to_numpy(), [prev], rtol=1e-12)
    assert_allclose(news.total_impacts.to_numpy(), [post - prev], rtol=1e-12)


@pytest.mark.parametrize("ncols", [1, 3])
def test_news_comparison_with_longer_exog_invalid_shape_raises(varx1_data, ncols):
    fitted, endog, exog, nobs = varx1_data
    res = fitted(nobs)
    comparison = endog[:, 0] if ncols == 1 else np.c_[endog, endog[:, 0]]
    with pytest.raises(ValueError, match="Invalid shape for `comparison`"):
        res.news(comparison, exog=exog[: nobs + 2], impact_date=nobs + 1)


def test_news_comparison_with_longer_exog_dataframe(varx1_data):
    fitted, endog, exog, nobs = varx1_data
    res = fitted(nobs)
    comparison = pd.DataFrame(endog)
    news = res.news(comparison, exog=exog[: nobs + 2], impact_date=nobs + 1)
    post = _varx1_forecast(endog[nobs], exog[nobs + 1 : nobs + 2])[-1]
    prev = _varx1_forecast(endog[nobs - 1], exog[nobs : nobs + 2])[-1]
    assert_allclose(news.post_impacted_forecasts.to_numpy(), [post], rtol=1e-12)
    assert_allclose(news.total_impacts.to_numpy(), [post - prev], rtol=1e-12)


@pytest.mark.parametrize("ncols", [1, 2])
def test_news_comparison_with_longer_exog_3d_raises(varx1_data, ncols):
    # A 3-d comparison is rejected, also when it has a trailing axis of
    # length one after the right number of columns
    fitted, endog, exog, nobs = varx1_data
    res = fitted(nobs)
    comparison = endog[:, :ncols, None]
    with pytest.raises(ValueError, match="comparison must have ndim <= 2"):
        res.news(comparison, exog=exog[: nobs + 2], impact_date=nobs + 1)


@pytest.mark.parametrize("form", ["ndarray", "column", "list", "series"])
def test_news_univariate_comparison_with_longer_exog(form):
    # The extended comparison dataset took its columns from endog_names, which
    # is the str "y" for a univariate model, and pandas rejected it
    nobs = 15
    rng = np.random.default_rng(20261126)
    endog = rng.standard_normal(nobs + 1)
    exog = rng.standard_normal(nobs + 2)
    beta, phi = 0.5, 0.5
    mod = sarimax.SARIMAX(endog[:nobs], exog=exog[:nobs], order=(1, 0, 0))
    res = mod.smooth([beta, phi, 1.0])
    comparison = {
        "ndarray": endog,
        "column": endog[:, None],
        "list": endog.tolist(),
        "series": pd.Series(endog),
    }[form]
    news = res.news(comparison, exog=exog[: nobs + 2], impact_date=nobs + 1)
    # Regression with AR(1) errors u = y - beta * x, forecast for nobs + 1
    # from u[nobs] (updated) and from u[nobs - 1] (previous)
    u = endog - beta * exog[: nobs + 1]
    post = beta * exog[nobs + 1] + phi * u[nobs]
    prev = beta * exog[nobs + 1] + phi**2 * u[nobs - 1]
    assert_allclose(news.post_impacted_forecasts.to_numpy().ravel(), [post], rtol=1e-12)
    assert_allclose(news.prev_impacted_forecasts.to_numpy().ravel(), [prev], rtol=1e-12)
    assert_allclose(news.total_impacts.to_numpy().ravel(), [post - prev], rtol=1e-12)
    # The same news as from the updated results object
    updated = res.apply(np.r_[endog, np.nan], exog=exog[: nobs + 2])
    expected = res.news(updated, impact_date=nobs + 1)
    assert_allclose(news.news, expected.news, rtol=1e-12)


def test_news_time_varying_extends_updated_multivariate(varx1_data):
    # A VARX(1) is time-varying through exog in the state intercept. The
    # impact date is beyond the updated sample, so that the updated results
    # are extended with the given exog.
    fitted, endog, exog, nobs = varx1_data
    res_previous = fitted(nobs)
    res_updated = fitted(nobs + 1)
    assert not res_updated.filter_results.time_invariant
    news = res_previous.news(
        res_updated, impact_date=nobs + 2, exog=exog[nobs + 1 : nobs + 3]
    )
    post = _varx1_forecast(endog[nobs], exog[nobs + 1 : nobs + 3])[-1]
    prev = _varx1_forecast(endog[nobs - 1], exog[nobs : nobs + 3])[-1]
    assert_allclose(news.post_impacted_forecasts.to_numpy(), [post], rtol=1e-10)
    assert_allclose(news.prev_impacted_forecasts.to_numpy(), [prev], rtol=1e-10)


@pytest.fixture
def tvp_vintages():
    # A regression with a random walk coefficient beta_t, which makes the
    # model time-varying. The forecast of y_d beyond the sample is
    # x_d E[beta_{n+1} | y_1, ..., y_n], the last predicted state.
    nobs = 20
    rng = np.random.default_rng(4743)
    exog = rng.standard_normal(nobs + 3)
    endog = 0.7 * exog[: nobs + 1] + rng.standard_normal(nobs + 1)

    def model(n):
        return sarimax.SARIMAX(
            endog[:n],
            exog=exog[:n],
            order=(0, 0, 0),
            time_varying_regression=True,
            mle_regression=False,
        )

    params = [0.5, 1.0]
    res_previous = model(nobs).smooth(params)
    res_updated = model(nobs + 1).smooth(params)
    return res_previous, res_updated, endog, exog


@pytest.mark.parametrize("from_updated", [False, True])
def test_news_time_varying_extends_updated(tvp_vintages, from_updated):
    # The impact date is beyond the updated sample, so that the updated
    # results are extended with the given exog
    res_previous, res_updated, _, exog = tvp_vintages
    nobs = res_previous.nobs
    impact_date = nobs + 2
    if from_updated:
        news = res_updated.news(
            res_previous, impact_date=impact_date, exog=exog[nobs + 1 :]
        )
    else:
        news = res_previous.news(
            res_updated, impact_date=impact_date, exog=exog[nobs + 1 :]
        )
    post = exog[impact_date] * res_updated.predicted_state[0, -1]
    prev = exog[impact_date] * res_previous.predicted_state[0, -1]
    assert_allclose(news.post_impacted_forecasts.to_numpy(), [[post]], rtol=1e-10)
    assert_allclose(news.prev_impacted_forecasts.to_numpy(), [[prev]], rtol=1e-10)
    assert_allclose(news.total_impacts.to_numpy(), [[post - prev]], rtol=1e-10)


def test_news_time_varying_dataset_beyond_end_raises(tvp_vintages):
    # With a dataset as the comparison and its exog, the updated results
    # cannot be extended
    res_previous, res_updated, endog, exog = tvp_vintages
    nobs = res_previous.nobs
    with pytest.raises(ValueError, match="previous dataset as the `comparison`"):
        res_updated.news(endog[:nobs], exog=exog[:nobs], impact_date=nobs + 2)


@pytest.mark.matplotlib
def test_plot_diagnostics_missing(close_figures):
    # The correlogram leaves out the residuals of missing observations, unless
    # the user chooses another treatment
    rng = np.random.default_rng(20261229)
    endog = rng.standard_normal(100)
    endog[4::5] = np.nan
    res = sarimax.SARIMAX(endog, order=(1, 0, 0)).smooth([0.5, 1.0])
    resid = res.filter_results.standardized_forecasts_error[0]
    for acf_kwargs, missing in ((None, "conservative"), ({"missing": "drop"}, "drop")):
        fig = res.plot_diagnostics(lags=5, acf_kwargs=acf_kwargs)
        markers = [line for line in fig.axes[3].lines if line.get_marker() == "o"]
        expected = acf(resid, nlags=5, missing=missing)
        assert np.all(np.isfinite(expected))
        assert_allclose(markers[0].get_ydata(), expected, rtol=1e-12)


@pytest.mark.matplotlib
@pytest.mark.parametrize("use_dates", [False, True])
def test_plot_diagnostics_variable_name(close_figures, use_dates):
    # A variable given by name, a truncated name in the title, the dates or
    # the integer positions of a dataset without dates, and options for
    # plot_acf
    rng = np.random.default_rng(5389)
    endog = rng.standard_normal((40, 2))
    if use_dates:
        index = pd.date_range("2000-01-01", periods=40, freq="MS")
        columns = ["b", "a_very_long_variable_name"]
        endog = pd.DataFrame(endog, index=index, columns=columns)
        variable, i = "a_very_long_variable_name", 1
        title = 'Standardized residual for "a_very_..."'
    else:
        variable, i = "y1", 0
        title = 'Standardized residual for "y1"'
    mod = varmax.VARMAX(endog, order=(1, 0), trend="n")
    res = mod.smooth(mod.start_params)
    fig = res.plot_diagnostics(
        variable=variable, truncate_endog_names=10, acf_kwargs={"zero": False}
    )
    ax = fig.axes[0]
    assert ax.get_title() == title
    line = ax.lines[0]
    if not use_dates:
        assert_equal(np.asarray(line.get_xdata()), np.arange(res.nobs))
    assert_allclose(
        line.get_ydata(), res.filter_results.standardized_forecasts_error[i], rtol=1e-15
    )
    # Without lag zero, the correlogram starts at lag 1
    markers = [line for line in fig.axes[3].lines if line.get_marker() == "o"]
    assert_equal(markers[0].get_xdata(), np.arange(1, 11))


def test_summary_display_max_endog():
    # More variables than display_max_endog: the diagnostic tests are shown in
    # a table with one row per variable. The references are scipy and the
    # statsmodels tests, applied to the standardized residuals.
    from scipy import stats

    from statsmodels.stats.diagnostic import acorr_ljungbox
    from statsmodels.tsa.stattools import breakvar_heteroskedasticity_test

    # Two independent local level models, without parameters
    rng = np.random.default_rng(5651)
    endog = pd.DataFrame(
        rng.standard_normal((50, 2)).cumsum(axis=0),
        columns=["first_series", "second_series"],
    )
    mod = MLEModel(
        endog,
        k_states=2,
        design=np.eye(2),
        obs_cov=np.eye(2),
        transition=np.eye(2),
        selection=np.eye(2),
        state_cov=np.eye(2),
        initialization="diffuse",
    )
    res = mod.filter([])
    summary = res.summary(
        start=3,
        truncate_endog_names=5,
        display_max_endog=1,
        extra_top_left=[("Extra left:", ["one"])],
        extra_top_right=[("Extra right:", ["two"])],
    )
    text = str(summary)
    assert re.search(r'Dep. Variable:\s+"first\.\.\.", and 1 more', text) is not None
    assert re.search(r"Sample:\s+3\s", text) is not None
    assert re.search(r"Extra left:\s+one", text) is not None
    assert re.search(r"Extra right:\s+two", text) is not None
    # No parameters, so that the diagnostics table follows the first one. The
    # column labels have two lines.
    table = summary.tables[1]
    assert table.title == "Residual diagnostics:"
    header = [[cell.data for cell in row] for row in table[:2]]
    assert header == [
        ["Residual of", "LjungBox", "Prob(Q)", "Het.(H)", "Prob(H)", "Jarque"]
        + ["Prob(JB)", "Skew", "Kurtosis"],
        ["Dep. variable", "(L1) (Q)", "", "", "", "Bera(JB)", "", "", ""],
    ]
    d = res.nobs_diffuse
    for i, name in enumerate(["first...", "secon..."]):
        resid = res.filter_results.standardized_forecasts_error[i, d:]
        lb = acorr_ljungbox(resid, lags=[1])
        het = breakvar_heteroskedasticity_test(
            resid, subset_length=int(np.round((res.nobs - d) / 3))
        )
        jb = stats.jarque_bera(resid)
        values = [
            lb["lb_stat"].iloc[0],
            lb["lb_pvalue"].iloc[0],
            het.statistic,
            het.pvalue,
            jb.statistic,
            jb.pvalue,
            stats.skew(resid),
            stats.kurtosis(resid, fisher=False),
        ]
        desired = [name] + [f"{value:.2f}" for value in values]
        assert [cell.data for cell in table[i + 2]] == desired


def test_summary_singular_cov_params_fixed_params():
    # A regressor of zeros does not change the likelihood, so that the outer
    # product of gradients is singular. The condition number in the warning
    # is that of the covariance matrix of the free parameters (inf, or huge
    # after rounding), and not NaN, that of the matrix with NaN for the fixed
    # parameter.
    rng = np.random.default_rng(5695)
    endog = rng.standard_normal(30)
    mod = sarimax.SARIMAX(endog, exog=np.zeros(30), order=(1, 0, 0))
    with mod.fix_params({"ar.L1": 0.5}):
        res = mod.filter([0.3, 1.0])
    # The standard error of the coefficient of zeros is zero
    with warns_or_none(RuntimeWarning, match="divide by zero"):
        text = str(res.summary())
    pattern = (
        r"Covariance matrix is singular or near-singular, with condition number"
        r"\s+(\S+)\.\s+Standard errors"
    )
    match = re.search(pattern, text)
    assert match is not None
    assert float(match.group(1)) > 1e10


@pytest.mark.skipif(PYTHON_IMPL_WASM, reason="needs the LinAlgError of a NaN matrix, which Pyodide does not raise")
@pytest.mark.parametrize("cov_type", ["approx", "oim", "opg", "robust"])
def test_cov_params_not_calculated_summary(cov_type):
    # With a NaN variance the information matrix is not finite and the
    # covariance matrix cannot be calculated. The summary says so, and does
    # not report a singular covariance matrix with condition number NaN.
    endog = np.random.default_rng(0).standard_normal(20)
    res = sarimax.SARIMAX(endog, order=(1, 0, 0)).filter(
        [0.5, np.nan], cov_type=cov_type
    )
    assert np.all(np.isnan(res.cov_params_default))
    assert res.cov_kwds["description"].startswith(
        "Covariance matrix could not be calculated"
    )
    # the heteroskedasticity test of the summary warns for NaN residuals
    with pytest.warns(UserWarning, match="subset of data"):
        text = res.summary().as_text()
    assert "Covariance matrix could not be calculated" in text
    assert "singular or near-singular" not in text


@pytest.mark.parametrize("method", ["forecast", "get_forecast"])
@pytest.mark.parametrize(
    "nobs, steps, dtype",
    [(11, 3, np.int64), (11, 15, np.int64), (11, 15, np.int32), (300, 3, np.uint8)],
)
def test_forecast_numpy_integer_steps(method, nobs, steps, dtype):
    # A NumPy integer `steps` is the number of steps, as an int is. It was
    # used as the index of the last forecast, so that 3 raised and 15 gave 5
    # forecasts for 11 observations. With 300 observations, the number of
    # observations does not fit in a uint8. The forecasts of a zero-mean
    # AR(1) are phi**h y_T.
    endog = np.random.default_rng(2468).standard_normal(nobs)
    phi = 0.5
    res = sarimax.SARIMAX(endog, order=(1, 0, 0)).smooth([phi, 1.0])
    desired = phi ** np.arange(1, steps + 1) * endog[-1]
    actual = getattr(res, method)(dtype(steps))
    if method == "get_forecast":
        actual = actual.predicted_mean
    assert_allclose(actual, desired, rtol=1e-12)


@pytest.mark.parametrize("flags", [{}, {"approx_centered": True}])
def test_fit_flags_not_changed(flags):
    # fit added its own entries to the dictionary of flags of the caller. It
    # passes a copy with those entries to the optimizer.
    infl = macrodata.load_pandas().data["infl"].to_numpy()
    mod = sarimax.SARIMAX(infl, order=(1, 0, 0))
    original = dict(flags)
    res = mod.fit(disp=0, flags=flags)
    assert flags == original
    (used,) = res.mle_settings["fargs"]
    assert used is not flags
    assert used["transformed"] is False
    assert used.get("approx_centered") is original.get("approx_centered")
    # the flags do not change the estimates here (the score is computed by
    # complex-step differentiation, so approx_centered has no effect)
    desired = mod.fit(disp=0)
    assert_allclose(res.params, desired.params, rtol=1e-10)


@pytest.mark.parametrize("method", ["forecast", "get_forecast"])
@pytest.mark.parametrize(
    "steps",
    [3.0, 15.0, np.array(3), np.array(15)],
    ids=["3.0", "15.0", "0d-3", "0d-15"],
)
def test_forecast_int_like_steps(method, steps):
    # An integral float or a 0-d integer array `steps` is the number of
    # steps, as an int is. It was used as the index of the last forecast,
    # which raised for 3 and gave 5 forecasts for 15 (a 0-d array) or raised
    # (a float). The forecasts of a zero-mean AR(1) are phi**h y_T.
    endog = np.random.default_rng(2468).standard_normal(11)
    phi = 0.5
    res = sarimax.SARIMAX(endog, order=(1, 0, 0)).smooth([phi, 1.0])
    desired = phi ** np.arange(1, int(steps) + 1) * endog[-1]
    actual = getattr(res, method)(steps)
    if method == "get_forecast":
        actual = actual.predicted_mean
    assert_allclose(actual, desired, rtol=1e-12)


@pytest.mark.parametrize("method", ["forecast", "get_forecast"])
@pytest.mark.parametrize("steps", [True, np.True_], ids=["True", "np.True_"])
def test_forecast_bool_steps(method, steps):
    # A bool is not a number of steps: True was one step. It is the location
    # of the last forecast, which raises.
    endog = np.random.default_rng(2468).standard_normal(11)
    res = sarimax.SARIMAX(endog, order=(1, 0, 0)).smooth([0.5, 1.0])
    with pytest.raises(KeyError):
        getattr(res, method)(steps)


# The flags of each method in their positional order, each with a value that
# differs from its default where the default matters
_POSITIONAL_FLAGS = {
    "loglike": [
        ("transformed", False),
        ("includes_fixed", True),
        ("complex_step", True),
    ],
    "loglikeobs": [
        ("transformed", False),
        ("includes_fixed", True),
        ("complex_step", True),
    ],
    "score": [
        ("transformed", False),
        ("includes_fixed", True),
        ("score_method", "harvey"),
        ("approx_complex_step", False),
        ("approx_centered", True),
    ],
    "score_obs": [
        ("method", "approx"),
        ("transformed", False),
        ("includes_fixed", True),
        ("approx_complex_step", False),
        ("approx_centered", True),
    ],
    "hessian": [
        ("transformed", False),
        ("hessian_method", "oim"),
        ("approx_complex_step", False),
        ("approx_centered", True),
    ],
}


@pytest.mark.parametrize(
    "func, nflags",
    [
        (func, nflags)
        for func, flags in _POSITIONAL_FLAGS.items()
        for nflags in range(len(flags) + 1)
    ],
)
def test_positional_flags_prefix(func, nflags):
    # Any number of the leading flags can be given positionally, as in
    # statsmodels 0.14. In 0.15.0, loglike, score and hessian raised unless
    # all of their flags were given.
    rng = np.random.default_rng(1180)
    endog = 1.0 + rng.standard_normal(50)
    mod = sarimax.SARIMAX(endog, order=(1, 0, 0), trend="c")
    params = mod.untransform_params([1.0, 0.5, 4.0])
    flags = _POSITIONAL_FLAGS[func][:nflags]
    method = getattr(mod, func)
    desired = method(params, **dict(flags))
    actual = method(params, *[value for _, value in flags])
    assert_allclose(actual, desired, rtol=1e-15)


@pytest.mark.parametrize("func", list(_POSITIONAL_FLAGS))
def test_positional_flags_too_many_raises(func):
    rng = np.random.default_rng(1180)
    mod = sarimax.SARIMAX(1.0 + rng.standard_normal(50), order=(1, 0, 0))
    values = [value for _, value in _POSITIONAL_FLAGS[func]]
    with pytest.raises(TypeError, match="positional"):
        getattr(mod, func)([0.5, 4.0], *values, False)


@pytest.mark.parametrize(
    "func, nflags",
    [
        (func, nflags)
        for func, flags in _POSITIONAL_FLAGS.items()
        for nflags in range(1, len(flags))
    ],
)
def test_positional_flags_rest_by_keyword(func, nflags):
    # The flags that follow the positional ones can be given by keyword
    rng = np.random.default_rng(1180)
    endog = 1.0 + rng.standard_normal(50)
    mod = sarimax.SARIMAX(endog, order=(1, 0, 0), trend="c")
    params = mod.untransform_params([1.0, 0.5, 4.0])
    flags = _POSITIONAL_FLAGS[func]
    method = getattr(mod, func)
    desired = method(params, **dict(flags))
    actual = method(
        params, *[value for _, value in flags[:nflags]], **dict(flags[nflags:])
    )
    assert_allclose(actual, desired, rtol=1e-15)


@pytest.mark.parametrize("func", list(_POSITIONAL_FLAGS))
def test_positional_flag_also_by_keyword_raises(func):
    rng = np.random.default_rng(1180)
    mod = sarimax.SARIMAX(1.0 + rng.standard_normal(50), order=(1, 0, 0))
    name, value = _POSITIONAL_FLAGS[func][0]
    if func in ("loglikeobs", "score_obs"):
        # ordinary signatures: Python's own message
        match = f"multiple values for argument '{name}'"
    else:
        match = f"^got multiple values for keyword argument '{name}'$"
    with pytest.raises(TypeError, match=match):
        getattr(mod, func)([0.5, 4.0], value, **{name: value})


@pytest.mark.parametrize("func", ["model", "results"])
@pytest.mark.parametrize("use_dates", [False, True])
def test_simulate_negative_anchor_is_from_the_end(func, use_dates):
    # A negative integer anchor counts from the end of the sample, as an
    # index does: the location from _get_index_loc is never negative. With
    # exog, the observation intercept differs by period, so the simulations
    # depend on the anchor.
    rng = np.random.default_rng(9753)
    endog = rng.standard_normal(20)
    exog = rng.standard_normal(20)
    if use_dates:
        index = pd.date_range("2000-01-01", periods=20, freq="MS")
        endog = pd.Series(endog, index=index)
        exog = pd.Series(exog, index=index)
    mod = sarimax.SARIMAX(endog, exog=exog, order=(1, 0, 0))
    params = [2.0, 0.5, 1.0]
    shocks = rng.standard_normal((4, 2))

    def simulate(anchor):
        kwds = {
            "anchor": anchor,
            "measurement_shocks": shocks[:, 0],
            "state_shocks": shocks[:, 1],
            "initial_state": [0.3],
        }
        if func == "model":
            out = mod.simulate(params, 4, **kwds)
        else:
            out = mod.smooth(params).simulate(4, **kwds)
        return np.asarray(out)

    desired = simulate(15)
    assert_allclose(simulate(-5), desired, rtol=1e-14)
    assert not np.allclose(simulate(14), desired)


@pytest.mark.parametrize(
    "cov_type, rank_at_mle, rank_singular",
    [
        ("opg", 2, 2),
        ("oim", 2, 2),
        ("approx", 2, None),
        ("robust", 2, 2),
        ("robust_oim", 2, 2),
        ("robust_approx", 2, None),
    ],
)
@pytest.mark.parametrize("at_mle", [True, False])
def test_summary_singular_warning_follows_robust_cov_type(
    cov_type, rank_at_mle, rank_singular, at_mle
):
    # White noise with a regressor, at the OLS coefficient b. With the
    # residuals e and s2 = 2 * mean(e**2), the derivatives of the
    # loglikelihood with respect to b and s2, -sum(x * e) / s2**2, and twice
    # with respect to s2, nobs / (2 * s2**2) - sum(e**2) / s2**3, are zero, so
    # the Hessian is diag(-sum(x**2) / s2, 0), of rank 1. Harvey's OIM matrix
    # is diag(sum(x**2) / s2, nobs / (2 * s2**2)) and the scores
    # x * e / s2 and (e**2 / s2 - 1) / (2 * s2) are not collinear, so the OIM
    # and OPG matrices have rank 2. The robust matrix inv(H inv(OPG) H) has
    # the rank of H: 2 with Harvey's OIM matrix as H ("robust"), 1 with the
    # numerical Hessian ("robust_approx"). At the MLE, s2 = mean(e**2), the
    # Hessian is diag(-sum(x**2) / s2, -nobs / (2 * s2**2)), of rank 2.
    #
    # The zero entry of the numerical Hessian is the difference of two
    # complex-step evaluations that agree to within about one ulp, so it is 0
    # or a multiple of about 3e-11 (1e-12 relative to the other entry),
    # depending on the platform's rounding (the BLAS kernel, for one). The
    # summary takes the rank of a matrix scaled to a unit diagonal, where an
    # entry that is not exactly zero counts however small it is, so the rank
    # of both the "approx" and the "robust_approx" matrix is 1 or 2 (None
    # below). The robust matrix squares the relative size of the entry (to
    # about 1e-24), but scaling to a unit diagonal undoes that.
    rng = np.random.default_rng(1234)
    nobs = 50
    x = rng.standard_normal(nobs)
    y = 0.5 * x + rng.standard_normal(nobs)
    beta = (x @ y) / (x @ x)
    resid = y - beta * x
    sigma2 = (1 if at_mle else 2) * (resid @ resid) / nobs
    mod = sarimax.SARIMAX(y, exog=x, order=(0, 0, 0))
    res = mod.smooth([beta, sigma2], cov_type=cov_type)
    # The other robust matrices (rank 2, and 1 or 2, here) do not change the
    # rank of the results' own matrix
    for name in ["cov_params_robust_oim", "cov_params_robust_approx"]:
        getattr(res, name)

    cov_params = res.cov_params()
    # The rank of the matrix scaled to a unit diagonal, as in the summary; a
    # parameter without information (a zero on the diagonal) is not scaled
    scale = np.sqrt(np.abs(np.diag(cov_params)))
    scale = np.where(scale > 0, scale, 1.0)
    rank = int(np.linalg.matrix_rank(cov_params / np.outer(scale, scale)))
    expected_rank = rank_at_mle if at_mle else rank_singular
    if expected_rank is None:
        # Singular to the accuracy of the finite differences: the ratio of
        # the singular values is below 1e-25 if the entry is zero, and about
        # 1e-12 ("approx") or 1e-24 ("robust_approx") if not; 0.3 at the MLE
        singular_values = np.linalg.svd(cov_params, compute_uv=False)
        assert singular_values.min() < 1e-8 * singular_values.max()
    else:
        assert rank == expected_rank
    # The warning follows the rank of the results' own matrix
    summary = res.summary().as_text()
    singular = "Covariance matrix is singular or near-singular" in summary
    assert singular is (rank < 2)


@pytest.mark.parametrize(
    "cov_type, attribute",
    [
        ("oim", "cov_params_oim"),
        ("approx", "cov_params_approx"),
        ("robust", "cov_params_robust"),
        ("robust_oim", "cov_params_robust_oim"),
        ("robust_approx", "cov_params_robust_approx"),
    ],
)
def test_cov_params_every_param_fixed(cov_type, attribute):
    # With every parameter fixed, these covariance matrices raised "zero-size
    # array to reduction operation maximum" from the pseudo-inverse of the
    # empty matrix of the free parameters. As for "opg", the covariance matrix
    # is NaN, and the summary does not warn that it is singular.
    endog = np.random.default_rng(2077).standard_normal(50)
    mod = sarimax.SARIMAX(endog, order=(1, 0, 0))
    with mod.fix_params({"ar.L1": 0.5, "sigma2": 1.0}):
        res = mod.fit(cov_type=cov_type, disp=False)
        desired = mod.fit(cov_type="opg", disp=False)
    assert_allclose(res.llf, desired.llf, rtol=1e-12)
    assert res.cov_params().shape == (2, 2)
    assert np.isnan(res.cov_params()).all()
    assert np.isnan(desired.cov_params()).all()
    assert np.isnan(res.bse).all()
    summary = res.summary().as_text()
    assert "Covariance matrix is singular or near-singular" not in summary
    assert "(fixed)" in summary
    # The same matrix as an attribute of results with another type
    assert np.isnan(getattr(desired, attribute)).all()


@pytest.mark.parametrize("k_endog", [1, 2])
def test_news_dataset_with_longer_exog(k_endog):
    # A dataset that is shorter than `exog` is extended with missing values.
    # This raised a TypeError for a univariate model, whose `endog_names` is a
    # string. The model with one variable is a regression with AR(1) errors,
    # y_t = b x_t + u_t, u_t = phi u_{t-1} + e_t, and the one with two is a
    # VAR(1) with exog, y_t = A y_{t-1} + B x_t + e_t. Observing y_10 changes
    # the forecast of y_11 by phi (u_10 - phi u_9), and by
    # A (y_10 - A y_9 - B x_10).
    rng = np.random.default_rng(1234)
    exog = rng.standard_normal(12)
    if k_endog == 1:
        endog = rng.standard_normal(11)
        beta, phi = 0.5, 0.6
        res = sarimax.SARIMAX(endog[:10], exog=exog[:10], order=(1, 0, 0)).smooth(
            [beta, phi, 1.0]
        )
        resid = endog - beta * exog[:11]
        desired = phi * (resid[10] - phi * resid[9])
    else:
        endog = rng.standard_normal((11, 2))
        ar = np.array([[0.5, 0.1], [0.2, 0.3]])
        beta = np.array([0.5, -0.5])
        mod = varmax.VARMAX(endog[:10], exog=exog[:10], order=(1, 0), trend="n")
        res = mod.smooth(np.r_[ar.ravel(), beta, 1.0, 0.0, 1.0])
        desired = ar @ (endog[10] - ar @ endog[9] - beta * exog[10])
    news = res.news(endog, exog=exog, impact_date=11)
    assert_allclose(news.total_impacts.to_numpy().ravel(), desired, rtol=1e-10)
    endog_names = res.model.endog_names
    if k_endog == 1:
        endog_names = [endog_names]
    assert list(news.total_impacts.columns) == endog_names
    # The same as the news from results for the dataset extended by hand
    if k_endog == 1:
        extended = np.r_[endog, np.nan]
    else:
        extended = np.r_[endog, np.full((1, 2), np.nan)]
    other = res.news(res.apply(extended, exog=exog), impact_date=11)
    assert_allclose(news.total_impacts, other.total_impacts, rtol=1e-12)


@pytest.mark.parametrize("comparison_type", ["updated", "previous"])
def test_news_time_varying_dataset_beyond_end_message(comparison_type):
    # With a time-varying model, a dataset with its exog as the comparison,
    # and an impact date beyond the end of the updated data, the error named
    # a previous dataset also when the dataset was the updated one
    rng = np.random.default_rng(4321)
    exog = rng.standard_normal(23)
    endog = 0.7 * exog[:21] + rng.standard_normal(21)

    def smooth(nobs):
        mod = sarimax.SARIMAX(
            endog[:nobs],
            exog=exog[:nobs],
            order=(0, 0, 0),
            time_varying_regression=True,
            mle_regression=False,
        )
        return mod.smooth([0.5, 1.0])

    if comparison_type == "updated":
        res, nobs = smooth(20), 21
    else:
        res, nobs = smooth(21), 20
    match = f"providing an {comparison_type} dataset as the `comparison`"
    with pytest.raises(ValueError, match=match):
        res.news(endog[:nobs], exog=exog[:nobs], impact_date=22)


class _NileARMA(sarimax.SARIMAX):
    # SARIMAX moves the intercept of the optimizer to the level of the data and
    # computes better start values, so that the fit reaches the maximum. These
    # tests need a fit that stops short: the intercept in the units of the data
    # and the start values of statsmodels 0.15.
    fit = MLEModel.fit
    start_params = np.array([315.936495, 0.655460979, -0.278730184, 19742.6863])


def _nile_arma():
    endog = nile.load_pandas().data["volume"].to_numpy().astype(float)
    return _NileARMA(endog, order=(1, 0, 1), trend="c")


# The tolerances of L-BFGS-B before 0.16.0, those of SciPy. With them, the
# fit of _nile_arma stops about 1 short of the maximum and reports
# convergence. With the default tolerances it reaches the maximum.
_SCIPY_LBFGS = {"pgtol": 1e-5, "factr": 1e7}


@pytest.mark.parametrize("fixed", [False, True])
def test_fit_converged_short_of_maximum_warns(fixed):
    # With SciPy's tolerances, L-BFGS-B stops with its relative reduction test
    # (factr) about 1 short of the maximum of the loglikelihood of this model
    # in the units of the data, and reports convergence. The fit is not
    # polished.
    mod = _nile_arma()
    if fixed:
        with pytest.warns(ConvergenceWarning, match="reported convergence"):
            res = mod.fit_constrained(
                {"ma.L1": -0.2}, disp=False, polish=False, **_SCIPY_LBFGS
            )
    else:
        with pytest.warns(ConvergenceWarning, match="reported convergence"):
            res = mod.fit(disp=False, polish=False, **_SCIPY_LBFGS)
    retvals = res.mle_retvals
    assert retvals["converged"]
    assert "FACTR" in retvals["message"]
    # The predicted increase is that of the score and of the outer product
    # of gradients covariance of the results, which are computed separately
    free = res._free_params_index if fixed else slice(None)
    with mod.fix_params({"ma.L1": -0.2}) if fixed else contextlib.nullcontext():
        score = mod.score(res.params[free], includes_fixed=False)
    cov = res.cov_params_opg[free][:, free]
    assert_allclose(retvals["predicted_gain"], 0.5 * score @ cov @ score, rtol=1e-6)
    # The increase found is no more than the distance to the maximum, which
    # BFGS finds from the estimate
    kwargs = {"method": "bfgs", "gtol": 1e-7, "maxiter": 1000, "disp": False}
    if fixed:
        desired = mod.fit_constrained(
            {"ma.L1": -0.2}, start_params=res.params[free], **kwargs
        )
    else:
        desired = mod.fit(start_params=res.params, **kwargs)
    assert 0.01 < retvals["found_gain"] <= desired.llf - res.llf
    # At the maximum, nothing is left
    assert desired.mle_retvals["predicted_gain"] < 1e-8
    assert np.isnan(desired.mle_retvals["found_gain"])


def test_fit_converged_at_boundary_does_not_warn():
    # The variance of the level is 0 at the maximum, where the score of this
    # variance is not 0, so that the predicted increase is large. No step
    # increases the loglikelihood, and there is no warning.
    endog = 10 * np.log(macrodata.load_pandas().data["realgdp"].to_numpy())
    # The default initial_variance until 0.16.0; with the variance computed
    # from the data, L-BFGS-B does not stop at this point
    mod = structural.UnobservedComponents(endog, "lltrend", initial_variance=1e6)
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        res = mod.fit(disp=False)
    assert res.mle_retvals["converged"]
    # Where the variance stops near 0 depends on rounding: up to 5e-8 times
    # the trend variance when the data change in the last digit
    assert res.params[0] < 1e-6 * res.params[1]
    assert res.mle_retvals["predicted_gain"] > 1
    assert np.isnan(res.mle_retvals["found_gain"])
    # The estimate is the maximum: BFGS from it gains very little. It stops
    # with a loss of precision, which does not matter here.
    desired = mod.fit(
        start_params=res.params,
        method="bfgs",
        gtol=1e-8,
        maxiter=1000,
        disp=False,
        warn_convergence=False,
    )
    assert desired.llf - res.llf < 1e-4


@pytest.mark.parametrize("method", ["lbfgs", "nm"])
def test_fit_converged_check_skipped(method):
    # Neither warn_convergence=False without the polish nor another method
    # are checked
    mod = _nile_arma()
    if method == "lbfgs":
        kwargs = {"warn_convergence": False, "polish": False}
    else:
        kwargs = {"maxiter": 1000}
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        res = mod.fit(method=method, disp=False, **kwargs)
    assert res.mle_retvals["converged"]
    assert "predicted_gain" not in res.mle_retvals
    assert "found_gain" not in res.mle_retvals


@pytest.mark.parametrize("error", [np.linalg.LinAlgError, ValueError])
def test_fit_converged_check_skips_failed_points(error, monkeypatch):
    # A trial point of the check where the loglikelihood raises is skipped:
    # the first trial point fails, and a shorter step is tried
    mod = _nile_arma()
    res = mod.fit(disp=False, warn_convergence=False, polish=False, **_SCIPY_LBFGS)
    loglike = mod.loglike
    calls = []

    def failing_loglike(params, *args, **kwargs):
        calls.append(params)
        if len(calls) == 1:
            raise error("cannot evaluate")
        return loglike(params, *args, **kwargs)

    monkeypatch.setattr(mod, "loglike", failing_loglike)
    predicted, found = mod._remaining_gain(
        res._results.params, res.mlefit.params, res.llf
    )
    assert len(calls) > 1
    desired = loglike(calls[-1], transformed=False) - res.llf
    assert_allclose(found, desired, rtol=1e-12)
    assert found > 0.01
    assert predicted > 0.01


@pytest.mark.parametrize("where", ["score", "jacobian"])
def test_fit_converged_check_not_finite(where, monkeypatch):
    # A score that is not finite gives no prediction, and a Jacobian of the
    # transformation that is not finite no step, without an error or a
    # warning
    mod = _nile_arma()
    res = mod.fit(disp=False, warn_convergence=False, polish=False, **_SCIPY_LBFGS)
    if where == "score":
        score_obs = mod.score_obs

        def nan_score_obs(*args, **kwargs):
            out = score_obs(*args, **kwargs)
            out[0, 0] = np.nan
            return out

        monkeypatch.setattr(mod, "score_obs", nan_score_obs)
    else:
        handle_params = mod.handle_params

        def nan_untransformed(params, *args, **kwargs):
            out = handle_params(params, *args, **kwargs)
            if not kwargs.get("transformed", True):
                out = np.full_like(out, np.nan)
            return out

        monkeypatch.setattr(mod, "handle_params", nan_untransformed)
    predicted, found = mod._remaining_gain(
        res._results.params, res.mlefit.params, res.llf
    )
    if where == "score":
        assert np.isnan(predicted)
    else:
        assert predicted > 0.01
    assert np.isnan(found)
    # The model is left at the estimate
    assert_allclose(mod.ssm["state_cov"], [[res.params[-1]]], rtol=1e-12)


def test_fit_lbfgs_default_maxiter():
    # L-BFGS-B takes about 70 iterations for this dynamic factor model. With
    # maxiter=50, the default before 0.16.0, it stopped about 7 short of the
    # maximum, and with the default of 500 it reaches it.
    dta = macrodata.load_pandas().data[["realgdp", "realcons", "realinv"]]
    endog = np.diff(np.log(dta.to_numpy()), axis=0)
    mod = dynamic_factor.DynamicFactor(endog, k_factors=1, factor_order=1)
    res = mod.fit(disp=False)
    assert res.mle_settings["maxiter"] == 500
    # It stops well before the limit. Whether it stops because of the relative
    # reduction of the loglikelihood, which counts as convergence, or because
    # the line search fails at the maximum depends on rounding.
    assert res.mle_retvals["iterations"] < 500
    # The maximum, which BFGS with the complex-step score finds from the
    # estimate. Whether BFGS reports convergence at gtol=1e-9 depends on
    # rounding, so only its loglikelihood is used. The tolerance is that of the
    # convergence check, well above the difference of about 7e-4 that is left.
    desired = mod.fit(
        start_params=res.params,
        method="bfgs",
        optim_score="approx",
        gtol=1e-9,
        maxiter=1000,
        disp=False,
        warn_convergence=False,
    )
    assert_allclose(res.llf, desired.llf, rtol=0, atol=0.01)
    # A maxiter that is given is used
    with pytest.warns(ConvergenceWarning, match="failed to converge"):
        short = mod.fit(disp=False, maxiter=50)
    assert short.mle_settings["maxiter"] == 50
    assert not short.mle_retvals["converged"]
    assert desired.llf - short.llf > 1


def test_fit_lbfgs_default_tolerances():
    # With pgtol=1e-6 and factr=1e5, L-BFGS-B reaches the maximum of the
    # loglikelihood of this model in the units of the data, so that the fit is
    # not polished. With SciPy's tolerances, the defaults before 0.16.0, it
    # stopped about 1 short and reported convergence.
    mod = _nile_arma()
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        res = mod.fit(disp=False)
    assert res.mle_settings["pgtol"] == 1e-6
    assert res.mle_settings["factr"] == 1e5
    assert res.mle_retvals["converged"]
    assert res.mle_retvals["polish"] == {"ran": False}
    # The maximum, which BFGS finds from the estimate
    desired = mod.fit(
        start_params=res.params,
        method="bfgs",
        gtol=1e-9,
        maxiter=1000,
        disp=False,
        warn_convergence=False,
    )
    assert_allclose(res.llf, desired.llf, rtol=0, atol=1e-3)
    # Tolerances that are given are used
    previous = mod.fit(
        disp=False, polish=False, warn_convergence=False, **_SCIPY_LBFGS
    )
    assert previous.mle_settings["pgtol"] == 1e-5
    assert previous.mle_settings["factr"] == 1e7
    assert desired.llf - previous.llf > 1


@pytest.mark.parametrize("method", ["bfgs", "nm"])
def test_fit_default_maxiter_other_methods(method):
    # The default maxiter of the other methods is still 50,
    res = _nile_arma().fit(method=method, disp=False, warn_convergence=False)
    assert res.mle_settings["maxiter"] == 50
    # and they have no tolerances of L-BFGS-B
    assert "pgtol" not in res.mle_settings
    assert "factr" not in res.mle_settings


def _lgdp_arima():
    # L-BFGS-B stops about 0.018 short of the maximum of the loglikelihood of
    # this model: the growth rates as fractions are in small units
    endog = np.log(macrodata.load_pandas().data["realgdp"].to_numpy())
    # The default initial_variance until 0.16.0
    return sarimax.SARIMAX(endog, order=(1, 1, 0), initial_variance=1e6)


# With the default maxfun, the fit of _lgdp_arima stops with a failed line
# search or converges, depending on rounding. A maxfun below the evaluations
# of its first iteration stops it there, where it did not converge, with the
# same estimate on every platform.
_LGDP_STOPPED = {**_SCIPY_LBFGS, "maxfun": 1}


@pytest.mark.parametrize("converged", [True, False])
def test_fit_polish(converged):
    # A fit that converged short of the maximum (Nile) and one that did not
    # converge (log GDP) are polished to the maximum, without a warning
    mod = _nile_arma() if converged else _lgdp_arima()
    kwargs = _SCIPY_LBFGS if converged else _LGDP_STOPPED
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        res = mod.fit(disp=False, **kwargs)
    # The results and settings of L-BFGS-B are kept
    retvals = res.mle_retvals
    assert retvals["converged"] is converged
    assert ("FACTR" if converged else "EXCEEDS LIMIT") in retvals["message"]
    assert res.mle_settings["optimizer"] == "lbfgs"
    # The maximum, which BFGS finds from the estimate. The tolerance is well
    # above the difference of at most 6e-5 that is left, and well below the
    # differences of 1.08 and 0.018 without the polish.
    desired = mod.fit(
        start_params=res.params,
        method="bfgs",
        gtol=1e-9,
        maxiter=1000,
        disp=False,
        warn_convergence=False,
    )
    assert_allclose(res.llf, desired.llf, rtol=0, atol=1e-3)
    # The check at the estimate finds nothing
    assert retvals["predicted_gain"] < 0.01
    assert np.isnan(retvals["found_gain"])
    # The estimate is the point of the optimizer
    params = mod.handle_params(res.mlefit.params, transformed=False)
    assert_allclose(params, res.params, rtol=1e-13)
    polish = retvals["polish"]
    assert polish["ran"]
    assert polish["converged"]
    assert polish["steps"] > 0
    assert polish["iterations"] > 0
    assert isinstance(polish["message"], str)
    assert_allclose(polish["llf_after"], res.llf, rtol=1e-13)
    # Without the polish, the fit stops short and warns
    match = "reported convergence" if converged else "failed to converge"
    with pytest.warns(ConvergenceWarning, match=match):
        unpolished = mod.fit(disp=False, polish=False, **kwargs)
    assert "polish" not in unpolished.mle_retvals
    assert_allclose(polish["llf_before"], unpolished.llf, rtol=1e-13)
    assert desired.llf - unpolished.llf > 0.01


def test_fit_polish_fixed_params():
    # The polish of a fit with a fixed parameter keeps it fixed and reaches
    # the maximum of the other parameters
    mod = _nile_arma()
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        res = mod.fit_constrained({"ma.L1": -0.2}, disp=False, **_SCIPY_LBFGS)
    assert res.mle_retvals["polish"]["ran"]
    assert res.params[2] == -0.2
    free = res._free_params_index
    desired = mod.fit_constrained(
        {"ma.L1": -0.2},
        start_params=res.params[free],
        method="bfgs",
        gtol=1e-9,
        maxiter=1000,
        disp=False,
        warn_convergence=False,
    )
    assert_allclose(res.llf, desired.llf, rtol=0, atol=1e-3)
    assert desired.llf - res.mle_retvals["polish"]["llf_before"] > 0.01


def test_fit_polish_maxiter_given():
    # A fit that did not converge with a maxiter that is given is not
    # polished, and it warns as without the polish
    mod = _lgdp_arima()
    with pytest.warns(ConvergenceWarning, match="Maximum Likelihood"):
        res = mod.fit(disp=False, maxiter=500, **_LGDP_STOPPED)
    assert res.mle_retvals["polish"] == {"ran": False}
    assert "predicted_gain" not in res.mle_retvals
    unpolished = mod.fit(
        disp=False, warn_convergence=False, polish=False, **_LGDP_STOPPED
    )
    assert_allclose(res.llf, unpolished.llf, rtol=1e-13)
    # A converged fit is polished, also with warn_convergence=False
    unpolished = _nile_arma().fit(
        disp=False, warn_convergence=False, polish=False, **_SCIPY_LBFGS
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        res = _nile_arma().fit(
            disp=False, maxiter=500, warn_convergence=False, **_SCIPY_LBFGS
        )
    assert res.mle_retvals["polish"]["ran"]
    assert res.mle_retvals["polish"]["converged"]
    assert res.llf - unpolished.llf > 1


def test_fit_polish_not_needed():
    # A fit that is at the maximum is not polished
    endog = 10 * np.log(macrodata.load_pandas().data["realgdp"].to_numpy())
    mod = structural.UnobservedComponents(endog, "lltrend", initial_variance=1e6)
    res = mod.fit(disp=False)
    assert res.mle_retvals["polish"] == {"ran": False}
    unpolished = mod.fit(disp=False, polish=False)
    assert_allclose(res.params, unpolished.params, rtol=1e-13)


def test_fit_polish_still_short_warns(monkeypatch):
    # If the polish does not reach the maximum, the fit warns as without it.
    # Here BFGS cannot evaluate the score and only one step is taken.
    mod = _nile_arma()

    def failing_score(*args, **kwargs):
        raise ValueError("cannot evaluate")

    monkeypatch.setattr(mod, "score", failing_score)
    monkeypatch.setattr("statsmodels.tsa.statespace.mlemodel._POLISH_STEPS", 1)
    with pytest.warns(ConvergenceWarning, match="reported convergence"):
        res = mod.fit(disp=False, **_SCIPY_LBFGS)
    polish = res.mle_retvals["polish"]
    assert polish["steps"] == 1
    assert polish["iterations"] == 0
    assert polish["message"] == "ValueError: cannot evaluate"
    assert not polish["converged"]
    assert polish["llf_after"] > polish["llf_before"]
    assert_allclose(res.llf, polish["llf_after"], rtol=1e-13)
    assert res.mle_retvals["found_gain"] > 0.01


def test_fit_polish_steps_end_at_failed_point(monkeypatch):
    # The steps of the polish end at a point where the scores cannot be
    # evaluated, and BFGS starts from the last point reached
    mod = _nile_arma()
    opg_step = mod._opg_step
    calls = []

    def failing_step(*args, **kwargs):
        calls.append(1)
        # The first call is the check of the estimate of L-BFGS-B
        if len(calls) == 2:
            raise np.linalg.LinAlgError("cannot evaluate")
        return opg_step(*args, **kwargs)

    monkeypatch.setattr(mod, "_opg_step", failing_step)
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        res = mod.fit(disp=False, **_SCIPY_LBFGS)
    polish = res.mle_retvals["polish"]
    assert polish["steps"] == 0
    assert polish["iterations"] > 0
    assert polish["converged"]
    assert polish["llf_after"] - polish["llf_before"] > 1


def _friedman_state_regression():
    # The model of TestFriedmanStateRegression in test_sarimax, with the
    # regression coefficients in the state. Its maximum is near the bound of 1
    # of the autoregressive coefficient.
    data = results_sarimax.friedman2_mle["data"]
    exog = np.column_stack([np.ones(len(data["m2"])), data["m2"]]) / 10.0
    return sarimax.SARIMAX(
        np.asarray(data["consump"]),
        exog=exog,
        order=(1, 0, 1),
        mle_regression=False,
        simple_differencing=True,
        hamilton_representation=True,
        # The default until 0.16.0, at which the estimates below were found
        initial_variance=1e10,
    )


def test_fit_polish_step_follows_transformation():
    # Near the bound of the autoregressive coefficient, the step of the
    # untransformed parameters, mapped from the step of the transformed ones,
    # moves it from 1 to -1. There the loglikelihood of this model, with the
    # regression coefficients in the state, is evaluated inaccurately and is
    # far higher than at the maximum. The polish does not take such a step.
    mod = _friedman_state_regression()
    params = np.array([0.999999, 0.253246, 100.793527])
    unconstrained = mod.untransform_params(params)
    llf = mod.loglike(params)
    _, point, value = mod._opg_step(params, unconstrained, llf, 1e-4)
    # Whether the inaccurate loglikelihood there is higher than at the estimate
    # depends on rounding: it is on Linux, and on macOS no point is found
    if point is not None:
        assert mod.transform_params(point)[0] < -0.99
        assert value - llf > 100
    _, point, value = mod._opg_step(params, unconstrained, llf, 1e-4, linear=True)
    assert point is None or mod.transform_params(point)[0] > 0.99
    # The polished fit stays close to the maximum near 1
    with warns_or_none(ConvergenceWarning, match="The optimizer reported"):
        res = mod.fit(disp=False)
    assert res.params[0] > 0.9
    assert res.llf < -336


@pytest.mark.parametrize("method", ["lbfgs", "bfgs"])
def test_fit_converged_check_follows_transformation(method):
    # At this estimate the autoregressive coefficient is near its bound of 1,
    # and the loglikelihood is less than 0.001 below the maximum, found by
    # Nelder-Mead from near it. The predicted increase is large, and the step
    # of the check, mapped to the untransformed parameters, moves the
    # coefficient to -1, where the loglikelihood is evaluated inaccurately and,
    # on some platforms, far higher than at the maximum (as 0). The check
    # reported this as an increase found, with a ConvergenceWarning, and a fit
    # with "lbfgs" was polished. A point that the transformation moves far from
    # the step is now only used if the increase there is at most 10 times the
    # predicted one, which this one far exceeds.
    mod = _friedman_state_regression()
    params = np.array([0.999999, 0.295949, 96.223665])
    llf = mod.loglike(params)
    maximum = mod.loglike(np.array([0.9999904, 0.29595767, 96.26137251]))
    assert 0 < maximum - llf < 1e-3
    # Near -1, the loglikelihood is far lower
    assert mod.loglike(np.r_[-0.999999, params[1:]]) < llf - 100
    unconstrained = mod.untransform_params(params)
    _, point, value = mod._opg_step(params, unconstrained, llf, 0.01)
    # Whether the step without the guard finds a point depends on rounding
    if point is not None:
        assert mod.transform_params(point)[0] < -0.99
        assert value - llf > 100
    predicted, found = mod._remaining_gain(params, unconstrained, llf)
    assert 1 < predicted < 10
    assert np.isnan(found)
    # The fits stop at the estimate, and the check finds no increase
    tolerance = {"lbfgs": {"pgtol": 1e10}, "bfgs": {"gtol": 1e10}}[method]
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        res = mod.fit(start_params=params, method=method, disp=False, **tolerance)
    retvals = res.mle_retvals
    assert retvals["converged"]
    assert_allclose(res.params, params, rtol=1e-12)
    assert retvals["predicted_gain"] > 1
    assert np.isnan(retvals["found_gain"])
    if method == "lbfgs":
        assert retvals["polish"] == {"ran": False}


@pytest.mark.parametrize("method", ["lbfgs", "bfgs"])
def test_fit_converged_check_gain_beyond_guard(method):
    # At this estimate, where the default fit of these data ends on Linux, the
    # variances are near 0, and the loglikelihood is far below the maximum.
    # The step of the check moves the variance of the level much further than
    # the step intends, so that the guard of the polish does not accept the
    # point, but the loglikelihood there is higher by about 0.7, a tenth of
    # the predicted increase. The check uses such a point if the increase is
    # at most 10 times the predicted one, so that the fit warns, and the
    # polish of a fit with "lbfgs" does not converge.
    endog = np.log(macrodata.load_pandas().data["realgdp"].to_numpy()) * 0.001
    # The default until 0.16.0, far above the variance of these data, at which
    # the estimate below was found
    mod = structural.UnobservedComponents(endog, "lltrend", initial_variance=1e6)
    params = np.array(
        [2.985402380992568e-14, 5.688557892257083e-11, 4.715481865962562e-13]
    )
    llf = mod.loglike(params)
    # Near the maximum, found by Nelder-Mead in the logarithms of the
    # variances, the loglikelihood is far higher
    higher = np.array([1.09854151e-23, 5.64677479e-11, 9.17595581e-12])
    assert mod.loglike(higher) - llf > 10
    unconstrained = mod.untransform_params(params)
    _, point, _ = mod._opg_step(params, unconstrained, llf, 0.01, linear=True)
    assert point is None
    predicted, found = mod._remaining_gain(params, unconstrained, llf)
    assert 0.1 < found < predicted
    # The fits stop at the estimate
    tolerance = {"lbfgs": {"pgtol": 1e10}, "bfgs": {"gtol": 1e10}}[method]
    match = "The optimizer reported convergence, but the estimate is short"
    with pytest.warns(ConvergenceWarning, match=match):
        res = mod.fit(start_params=params, method=method, disp=False, **tolerance)
    retvals = res.mle_retvals
    assert retvals["converged"]
    assert retvals["found_gain"] > 0.1
    if method == "lbfgs":
        assert retvals["polish"]["ran"]
        assert not retvals["polish"]["converged"]
    else:
        assert_allclose(res.params, params, rtol=1e-12)


# Labelled out-of-sample exog. The rows of a Series or DataFrame exog are the
# periods after the sample and its columns the exog of the model. They are
# paired by position, with a LabelMatchingWarning where matching them to the
# index of these periods and to the exog names of the model changes the
# result, and matched with the option future.match_labels on. The expected
# values are those of the exog put in order by hand.
LABEL_NOBS = 40
LABEL_STEPS = 3
LABEL_MODELS = [
    "SARIMAX",
    "UnobservedComponents",
    "VARMAX",
    "DynamicFactor",
    "RecursiveLS",
]
LABEL_CALLS = {
    "forecast": lambda res, exog: res.forecast(LABEL_STEPS, exog=exog),
    "get_forecast": lambda res, exog: res.get_forecast(
        LABEL_STEPS, exog=exog
    ).predicted_mean,
    "predict": lambda res, exog: res.predict(
        start=LABEL_NOBS, end=LABEL_NOBS + LABEL_STEPS - 1, exog=exog
    ),
    "get_prediction": lambda res, exog: res.get_prediction(
        start=LABEL_NOBS - 2, end=LABEL_NOBS + LABEL_STEPS - 1, exog=exog
    ).predicted_mean,
    "simulate": lambda res, exog: res.simulate(
        LABEL_STEPS, anchor="end", exog=exog, rng=np.random.default_rng(0)
    ),
}


def _label_data(default_index=False):
    rng = np.random.default_rng(20261221)
    index = pd.date_range("2000-01-01", periods=LABEL_NOBS, freq="MS")
    future = pd.date_range(index[-1], periods=LABEL_STEPS + 1, freq="MS")[1:]
    if default_index:
        index = pd.RangeIndex(LABEL_NOBS)
        future = pd.RangeIndex(LABEL_NOBS, LABEL_NOBS + LABEL_STEPS)
    exog = pd.DataFrame(
        rng.standard_normal((LABEL_NOBS, 2)), index=index, columns=["a", "b"]
    )
    endog = 0.5 + exog["a"] - 0.5 * exog["b"] + rng.standard_normal(LABEL_NOBS)
    endog2 = pd.DataFrame(
        {"y1": endog, "y2": 0.3 * endog + rng.standard_normal(LABEL_NOBS)}
    )
    exog_new = pd.DataFrame(
        [[1.0, 0.5], [2.0, -1.0], [3.0, 0.2]], index=future, columns=["a", "b"]
    )
    return endog.rename("y"), endog2, exog, exog_new


def _label_results(name, default_index=False):
    endog, endog2, exog, _ = _label_data(default_index)
    if name == "SARIMAX":
        mod = sarimax.SARIMAX(endog, exog=exog, order=(1, 0, 0))
    elif name == "UnobservedComponents":
        mod = structural.UnobservedComponents(endog, "llevel", exog=exog)
    elif name == "VARMAX":
        mod = varmax.VARMAX(endog2, exog=exog, order=(1, 0))
    elif name == "DynamicFactor":
        mod = dynamic_factor.DynamicFactor(
            endog2, exog=exog, k_factors=1, factor_order=1
        )
    else:
        return RecursiveLS(endog, exog).fit()
    return mod.smooth(mod.start_params)


@pytest.fixture(scope="module")
def label_results():
    return {name: _label_results(name) for name in LABEL_MODELS}


def _check_label_warnings(record):
    found = [w for w in record if issubclass(w.category, LabelMatchingWarning)]
    assert len(found) == 1
    assert found[0].filename == __file__


@pytest.mark.parametrize("how", ["rows", "columns"])
@pytest.mark.parametrize(
    "model, call",
    [
        (model, call)
        for model in LABEL_MODELS
        for call in LABEL_CALLS
        # RecursiveLS cannot simulate out of sample with new exog
        if (model, call) != ("RecursiveLS", "simulate")
    ],
)
def test_oos_exog_reordered(label_results, model, call, how):
    res = label_results[model]
    exog = _label_data()[3]
    reordered = exog.iloc[::-1] if how == "rows" else exog[["b", "a"]]
    positional = LABEL_CALLS[call](res, reordered.to_numpy())
    pattern = rf"{type(res._results).__name__}\.{call} pairs"
    with pytest.warns(LabelMatchingWarning, match=pattern) as record:
        actual = LABEL_CALLS[call](res, reordered)
    _check_label_warnings(record)
    assert_allclose(actual, positional, rtol=1e-12)
    expected = LABEL_CALLS[call](res, exog)
    with option_context("future.match_labels", True):
        actual = LABEL_CALLS[call](res, reordered)
    assert_allclose(actual, expected, rtol=1e-12)
    assert not np.allclose(positional, expected)


@pytest.mark.parametrize("how", ["rows", "columns"])
def test_oos_exog_different_labels(label_results, how):
    res = label_results["SARIMAX"]
    exog = _label_data()[3]
    if how == "rows":
        other = exog.set_axis(pd.date_range("1990-01-01", periods=3, freq="MS"))
    else:
        other = exog.set_axis(["c", "d"], axis=1)
    with pytest.warns(LabelMatchingWarning, match="different labels") as record:
        actual = res.forecast(LABEL_STEPS, exog=other)
    _check_label_warnings(record)
    assert_allclose(actual, res.forecast(LABEL_STEPS, exog=exog), rtol=1e-12)
    with option_context("future.match_labels", True):
        with pytest.raises(ValueError, match="different labels"):
            res.forecast(LABEL_STEPS, exog=other)


@pytest.mark.parametrize("option", [False, True])
@pytest.mark.parametrize(
    "case", ["identical", "default index", "array", "list", "longer", "fewer columns"]
)
def test_oos_exog_unchanged(label_results, case, option):
    res = label_results["SARIMAX"]
    exog = _label_data()[3]
    expected = res.forecast(LABEL_STEPS, exog=exog.to_numpy())
    if case == "identical":
        new = exog
    elif case == "default index":
        new = exog.reset_index(drop=True)
    elif case == "array":
        new = exog.to_numpy()
    elif case == "list":
        new = exog.to_numpy().tolist()
    elif case == "longer":
        # The shape error is raised before any label is looked at
        new = pd.concat([exog, exog.iloc[::-1]])
    else:
        new = exog.iloc[::-1, :1]
    with option_context("future.match_labels", option), warnings.catch_warnings():
        warnings.simplefilter("error", LabelMatchingWarning)
        if case in ("longer", "fewer columns"):
            with pytest.raises(ValueError, match="Provided exogenous values"):
                res.forecast(LABEL_STEPS, exog=new)
            return
        actual = res.forecast(LABEL_STEPS, exog=new)
    assert_allclose(actual, expected, rtol=1e-12)


def test_oos_exog_series():
    # A Series exog: its rows are matched, it has no columns
    endog, _, exog, exog_new = _label_data()
    mod = sarimax.SARIMAX(endog, exog=exog["a"], order=(1, 0, 0))
    res = mod.smooth(mod.start_params)
    reordered = exog_new["a"].iloc[::-1]
    with pytest.warns(LabelMatchingWarning, match="forecast pairs") as record:
        actual = res.forecast(LABEL_STEPS, exog=reordered)
    _check_label_warnings(record)
    assert_allclose(actual, res.forecast(LABEL_STEPS, exog=reordered.to_numpy()))
    with option_context("future.match_labels", True):
        actual = res.forecast(LABEL_STEPS, exog=reordered)
    assert_allclose(actual, res.forecast(LABEL_STEPS, exog=exog_new["a"]))


def test_oos_exog_default_index_model():
    # The forecast index of a model with a default index is used only for an
    # exog whose index has the same labels
    mod = sarimax.SARIMAX(*_label_data(True)[::2], order=(1, 0, 0))
    res = mod.smooth(mod.start_params)
    exog = _label_data(True)[3]
    reordered = exog.iloc[::-1]
    with pytest.warns(LabelMatchingWarning, match="forecast pairs") as record:
        actual = res.forecast(LABEL_STEPS, exog=reordered)
    _check_label_warnings(record)
    positional = res.forecast(LABEL_STEPS, exog=reordered.to_numpy())
    assert_allclose(actual, positional, rtol=1e-12)
    expected = res.forecast(LABEL_STEPS, exog=exog)
    dates = exog.set_axis(pd.date_range("2000-01-01", periods=3, freq="MS"))
    with option_context("future.match_labels", True):
        assert_allclose(res.forecast(LABEL_STEPS, exog=reordered), expected)
        with warnings.catch_warnings():
            warnings.simplefilter("error", LabelMatchingWarning)
            actual = res.forecast(LABEL_STEPS, exog=dates.iloc[::-1])
    assert_allclose(actual, positional, rtol=1e-12)


@pytest.mark.parametrize("option", [False, True])
def test_oos_exog_generated_index(option):
    # Without an index, the rows are paired by position
    endog, _, exog, exog_new = _label_data()
    mod = sarimax.SARIMAX(endog.to_numpy(), exog=exog.to_numpy(), order=(1, 0, 0))
    res = mod.smooth(mod.start_params)
    reordered = exog_new.iloc[::-1]
    with option_context("future.match_labels", option), warnings.catch_warnings():
        warnings.simplefilter("error", LabelMatchingWarning)
        actual = res.forecast(LABEL_STEPS, exog=reordered)
    assert_allclose(actual, res.forecast(LABEL_STEPS, exog=reordered.to_numpy()))


# Multivariate models against KFAS, from results/generate_results_multivariate.R
_MULTIVARIATE_PARAMS = {
    "varma": [
        *(0.5, 0.6, 0.5, -0.2, 0.3, 0.1, -0.3, 0.4, 0.1, 0.2),
        *(0.9, 0.4, 0.6, 0.1, 0.2),
    ],
    "vma_exog": [0.9, 0.9, -0.2, 0.6, 0.1, 0.2, 0.2, -0.1, 1, 0.5, 0.6],
    "varma_exog": [
        *(0.5, -0.2, 0.3, 0.1, -0.3, 0.4, 0.1, 0.2, 0.2, -0.1),
        *(0.9, 0.4, 0.6),
    ],
    "dfm": [0.8, 0.5, 3, 0.2, 0.2, 0.7, 0.3, 0.3, 9, 0.3, 0.2, 0.5, -0.1, 0.1],
    "dfm2": [
        *(0.5, 0.2, 0.4, -0.1, 2, 1, 0.8, 0.3, 0.6, 1, 0.5, 3),
        *(0.5, 0.1, -0.2, 0.3),
        *(0.2, 0.1, 0, 0.1, 0, 0.02, 0, 0.3, 0.01, 0.05, 0.1, 0),
        *(0.3, 0, 0.2, 0, 0.1, -0.1),
    ],
}


@pytest.fixture(scope="module")
def kfas_multivariate():
    path = current_path / "results" / "results_multivariate_R.csv"
    return pd.read_csv(path).groupby(["case", "name"])["value"].apply(np.asarray)


def _multivariate_model(case, missing):
    # The model and the regressor in the forecast periods
    macro = macrodata.load_pandas().data
    nobs = 100
    columns = ["realgdp", "realcons", "realinv"]
    endog = 100 * np.diff(np.log(macro[columns].to_numpy()), axis=0)[:nobs]
    if missing:
        endog[4, 0] = endog[[19, 20], 1] = endog[39] = endog[99, 0] = np.nan
    exog = np.diff(macro["tbilrate"].to_numpy())[: nobs + 8, None]
    exog, future = exog[:nobs], {"exog": exog[nobs:]}
    with warnings.catch_warnings():
        # VARMA models are not generically identified
        warnings.simplefilter("ignore", EstimationWarning)
        if case == "varma":
            mod = varmax.VARMAX(
                endog[:, :2], order=(1, 1), trend="c", measurement_error=True
            )
            future = {}
        elif case == "vma_exog":
            mod = varmax.VARMAX(endog[:, :2], order=(0, 1), trend="c", exog=exog)
        elif case == "varma_exog":
            mod = varmax.VARMAX(endog[:, :2], order=(1, 1), trend="n", exog=exog)
        elif case == "dfm":
            mod = dynamic_factor.DynamicFactor(
                endog, k_factors=1, factor_order=2, error_order=1, exog=exog
            )
        else:
            mod = dynamic_factor.DynamicFactor(
                endog,
                k_factors=2,
                factor_order=1,
                error_order=2,
                error_var=True,
                error_cov_type="unstructured",
            )
            future = {}
    return mod, future


@pytest.mark.parametrize("case", list(_MULTIVARIATE_PARAMS))
def test_multivariate_kfas(case, kfas_multivariate):
    # Loglikelihood, forecasts with their covariance matrices, filtered and
    # smoothed signals, dynamic predictions, standardized forecast errors and factors, with missing data
    mod, future = _multivariate_model(case, missing=True)
    res = mod.smooth(_MULTIVARIATE_PARAMS[case])
    desired = kfas_multivariate[case]
    k_endog, nobs = mod.k_endog, mod.nobs
    assert_allclose(res.llf, desired["llf"][0], rtol=1e-10)

    def by_period(name, *shape):
        # R stores arrays by column with time as the last dimension
        return np.moveaxis(desired[name].reshape(*shape, -1, order="F"), -1, 0)

    forecast = res.get_forecast(8, **future)
    mean = desired["forecast"].reshape(8, k_endog, order="F")
    cov = by_period("forecast_cov", k_endog, k_endog)
    se = np.sqrt(np.diagonal(cov, axis1=1, axis2=2))
    assert_allclose(forecast.predicted_mean, mean, rtol=1e-9)
    assert_allclose(forecast.var_pred_mean, cov, atol=1e-10)
    assert_allclose(forecast.se_mean, se, rtol=1e-10)
    half_width = stats.norm.ppf(0.95) * se
    assert_allclose(
        forecast.conf_int(alpha=0.1),
        np.c_[mean - half_width, mean + half_width],
        atol=1e-10,
    )

    for information_set in ["filtered", "smoothed"]:
        signal = res.get_prediction(information_set=information_set, signal_only=True)
        name = f"{information_set}_signal"
        mean = desired[name].reshape(nobs, k_endog, order="F")
        assert_allclose(signal.predicted_mean, mean, atol=1e-10)
        cov = by_period(f"{name}_cov", k_endog, k_endog)
        assert_allclose(signal.var_pred_mean[[0, 4, 19, 39, 99]], cov, atol=1e-10)

    dynamic = res.get_prediction(start=80, dynamic=0)
    mean = desired["dynamic"].reshape(nobs - 80, k_endog, order="F")
    assert_allclose(dynamic.predicted_mean, mean, atol=1e-10)
    cov = by_period("dynamic_cov", k_endog, k_endog)
    assert_allclose(dynamic.var_pred_mean, cov, atol=1e-10)

    # The errors of missing observations are not compared: they are not NaN
    # in every model, as they are in KFAS
    resid = desired["rstandard"].reshape(nobs, k_endog, order="F")
    observed = ~np.isnan(mod.endog)
    assert_equal(observed, ~np.isnan(resid))
    assert_allclose(
        res.standardized_forecasts_error.T[observed], resid[observed], atol=1e-10
    )

    if case.startswith("dfm"):
        k = mod.k_factors
        for name in ["filtered", "smoothed"]:
            factors = by_period(name, k).T
            assert_allclose(res.factors[name], factors, atol=1e-10)
            cov = by_period(f"{name}_cov", k, k)
            actual = np.moveaxis(res.factors[f"{name}_cov"], -1, 0)
            assert_allclose(actual, cov, atol=1e-10)


def test_dynamic_factor_rsquared_r(kfas_multivariate):
    # R^2 of lm on the smoothed factors of KFAS
    mod, _ = _multivariate_model("dfm2", missing=False)
    res = mod.smooth(_MULTIVARIATE_PARAMS["dfm2"])
    desired = kfas_multivariate["dfm2"]["rsquared"].reshape(3, 2, order="F")
    assert_allclose(res.coefficients_of_determination, desired, rtol=1e-9)


@pytest.mark.parametrize("case", ["varma", "vma_exog", "dfm", "sarimax"])
def test_information_matrices_kfas(case, kfas_multivariate):
    # Numerical derivatives in R of the KFAS loglikelihood ("hessian", "opg")
    # and of its forecast errors, for the formula of Harvey (1989) ("oim")
    if case == "sarimax":
        macro = macrodata.load_pandas().data
        endog = 100 * np.diff(np.log(macro["realgdp"].to_numpy()))[:100]
        mod = sarimax.SARIMAX(
            endog - endog.mean(),
            exog=np.diff(macro["tbilrate"].to_numpy())[:100],
            order=(1, 0, 1),
            seasonal_order=(1, 0, 0, 4),
        )
        params = np.array([0.21, 0.61, -0.42, 0.03, 1.02])
    else:
        mod, _ = _multivariate_model(case, missing=False)
        params = np.array(_MULTIVARIATE_PARAMS[case])
    desired = kfas_multivariate[case]
    k = len(params)
    for actual, name in [
        (mod.observed_information_matrix(params), "oim"),
        (mod.opg_information_matrix(params), "opg"),
        (mod.hessian(params, method="approx"), "hessian"),
    ]:
        # Only one of the two derivatives of the Hessian is a complex step. The
        # rounding error of the other is up to 5e-5 in the element of exog
        atol = 1e-4 if name == "hessian" else 1e-6
        assert_allclose(actual, desired[name].reshape(k, k, order="F"), atol=atol)

    if case in ("vma_exog", "sarimax"):
        # The covariance matrices of the parameters that these imply
        oim, opg, hessian = (
            desired[name].reshape(k, k, order="F") * mod.nobs
            for name in ["oim", "opg", "hessian"]
        )
        bread, bread_approx = np.linalg.inv(oim), np.linalg.inv(-hessian)
        for cov_type, cov in {
            "oim": bread,
            "opg": np.linalg.inv(opg),
            "approx": bread_approx,
            "robust": bread @ opg @ bread,
            "robust_approx": bread_approx @ opg @ bread_approx,
        }.items():
            res = mod.filter(params, cov_type=cov_type)
            assert_allclose(res.cov_params(), cov, atol=3e-6, err_msg=cov_type)


def test_vma_exog_estimates_kfas(kfas_multivariate):
    # Maximum likelihood estimates of a VMA(1) with unrestricted coefficients,
    # correlated errors and a regressor. The standard errors include those of
    # the elements of the Cholesky factor of the error covariance.
    mod, _ = _multivariate_model("vma_exog", missing=False)
    desired = kfas_multivariate["vma_exog"]
    res = mod.fit(disp=False, maxiter=1000)
    assert_allclose(res.llf, desired["mle_llf"][0], rtol=1e-8)
    assert_allclose(res.params, desired["mle"], atol=5e-4)
    res = mod.smooth(desired["mle"], cov_type="approx")
    assert_allclose(res.bse, desired["mle_bse"], rtol=1e-6)


class _AR2UnusedParameter(MLEModel):
    # An AR(2) model with a third parameter that does not enter the model

    param_names = ["ar.L1", "ar.L2", "sigma2", "unused"]

    def __init__(self, endog):
        super().__init__(endog, k_states=2, k_posdef=1, initialization="stationary")
        self["design", 0, 0] = 1
        self["transition", 1, 0] = 1
        self["selection", 0, 0] = 1

    def update(self, params, **kwargs):
        params = super().update(params, **kwargs)
        self["transition", 0, :] = params[:2]
        self["state_cov", 0, 0] = params[2]


@pytest.mark.parametrize("cov_type", ["opg", "oim", "approx", "robust"])
def test_bse_parameter_without_information(cov_type):
    # Rounding noise in the derivative with respect to a parameter that does not
    # enter the model gave it a standard error of about 1e6, and changed those of
    # the other parameters
    rng = np.random.default_rng(1234)
    endog = np.zeros(100)
    for t in range(2, 100):
        endog[t] = 0.5 * endog[t - 1] - 0.3 * endog[t - 2] + rng.normal()
    params = [0.5, -0.3, 1.0]

    res = _AR2UnusedParameter(endog).smooth(params + [0.0], cov_type=cov_type)
    mod = sarimax.SARIMAX(endog, order=(2, 0, 0))
    desired = mod.smooth(params, cov_type=cov_type)

    assert_allclose(res.bse[:3], desired.bse, rtol=1e-6)
    # atol: desired value is zero
    assert_allclose(res.bse[3], 0, atol=1e-8)
    assert not np.signbit(res.bse[3])
    # The z-statistic of the parameter is 0 / 0, without a warning
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        summary = str(res.summary())
    assert "singular" in summary


def _factor_data(sigma2):
    # Two series with an AR(2) factor, the second one with error variance sigma2
    rng = np.random.default_rng(1234)
    factor = np.zeros(100)
    for t in range(2, 100):
        factor[t] = 0.5 * factor[t - 1] - 0.3 * factor[t - 2] + rng.normal()
    endog = np.outer(factor, [0.5, 0.9])
    endog += rng.normal(size=endog.shape) * np.sqrt([0.5, sigma2])
    return endog


def _assert_score_obs_matches_differences(mod, params):
    # Second-order forward differences, since a variance is near zero
    params = np.array(params)
    step = 1e-5
    llf = mod.loglikeobs(params)
    desired = np.column_stack(
        [
            (4 * mod.loglikeobs(params + h) - 3 * llf - mod.loglikeobs(params + 2 * h))
            / (2 * step)
            for h in step * np.eye(len(params))
        ]
    )
    # atol: the error of the finite differences, for scores near zero
    assert_allclose(mod.score_obs(params), desired, rtol=1e-6, atol=1e-6)


def test_score_obs_small_measurement_variance():
    # Rounding noise in the stationary initialization gave wrong scores for the
    # first observations when the variance, and so its complex step, was tiny
    mod = dynamic_factor.DynamicFactor(_factor_data(1e-12), k_factors=1, factor_order=2)
    _assert_score_obs_matches_differences(mod, [0.5, 0.9, 0.5, 1e-12, 0.5, -0.3])


@pytest.mark.parametrize(
    "sigma2, kwargs, params",
    [
        # A variance in the state covariance matrix, of errors that follow a VAR
        (
            1e-12,
            {"factor_order": 1, "error_order": 1, "error_var": True},
            [0.5, 0.9, 0.5, 1e-12, 0.5, 0.2, 0.3, -0.3, 0.2],
        ),
        # A coefficient in the transition matrix
        (0.5, {"factor_order": 3}, [0.5, 0.9, 0.5, 0.5, 0.5, -0.3, 1e-15]),
    ],
    ids=["state-variance", "coefficient"],
)
def test_score_obs_small_parameter_of_initial_state(sigma2, kwargs, params):
    # The parameter enters the initial state, so the Lyapunov equation is solved
    # with complex arithmetic, whose rounding noise swamped the tiny step
    mod = dynamic_factor.DynamicFactor(_factor_data(sigma2), k_factors=1, **kwargs)
    _assert_score_obs_matches_differences(mod, params)


@pytest.mark.parametrize("missing", [[], [10], [4, 5, 60]])
def test_summary_ljungbox_missing(missing):
    rng = np.random.default_rng(20270101)
    endog = rng.standard_normal(100)
    endog[missing] = np.nan
    res = sarimax.SARIMAX(endog, order=(1, 0, 0)).smooth([0.5, 1.0])
    resid = res.filter_results.standardized_forecasts_error[0]
    expected = acorr_ljungbox(resid[~np.isnan(resid)], lags=[1]).iloc[0]

    table = res.summary().tables[2].as_text()
    assert f"{expected['lb_stat']:.2f}" == table.split("(Q):")[1].split()[0]
    assert f"{expected['lb_pvalue']:.2f}" == table.split("Prob(Q):")[1].split()[0]
    # the test method keeps nan for a variable with missing values
    lb = res.test_serial_correlation(method="ljungbox", lags=[1])
    assert np.all(np.isnan(lb)) == bool(missing)


def test_summary_ljungbox_missing_one_of_two_variables():
    rng = np.random.default_rng(20270101)
    endog = rng.standard_normal((100, 2))
    endog[10, 1] = np.nan
    mod = varmax.VARMAX(endog, order=(1, 0), trend="n")
    res = mod.smooth(mod.start_params)
    resid = res.filter_results.standardized_forecasts_error
    expected = [
        acorr_ljungbox(row[~np.isnan(row)], lags=[1])["lb_stat"].iloc[0]
        for row in resid
    ]
    text = res.summary().as_text()
    values = text.split("(Q):")[1].split("Jarque")[0]
    assert values.strip() == ", ".join(f"{value:.2f}" for value in expected)
