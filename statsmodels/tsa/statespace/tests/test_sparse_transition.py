"""
Tests of the multiplications by a sparse transition matrix

The conventional Kalman filter multiplies by the nonzero elements of the
transition matrix only, if the matrix is the same in all periods and has at most
two nonzero elements per row on average, and by the full matrix with BLAS
otherwise. A filter that is advanced by hand with ``next`` always multiplies by
the full matrix, which gives the desired results of some of these tests. Others
compare with a Kalman filter that is written in NumPy below.
"""

import numpy as np
from numpy.testing import assert_allclose, assert_equal
import pytest

from statsmodels.tsa.statespace import kalman_filter, sarimax, structural
from statsmodels.tsa.statespace.kalman_smoother import KalmanSmoother

# The third row has two elements, the fourth row and the fourth column have none
TRANSITION = np.array(
    [
        [0.5, 1.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0, 0.0],
        [0.2, 0.0, 0.0, 0.0, -0.3],
        [0.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, 0.1, 0.0, 0.0, 0.6],
    ]
)

FILTER_NAMES = [
    "llf_obs",
    "forecasts",
    "forecasts_error",
    "forecasts_error_cov",
    "filtered_state",
    "filtered_state_cov",
    "predicted_state",
    "predicted_state_cov",
    "kalman_gain",
]
SMOOTHER_NAMES = [
    "smoothed_state",
    "smoothed_state_cov",
    "smoothed_state_autocov",
    "smoothed_state_disturbance",
    "smoothed_state_disturbance_cov",
    "smoothed_measurement_disturbance",
    "smoothed_measurement_disturbance_cov",
]

# Both ways of multiplying are exact up to rounding errors, which are relative
# to the largest element of an output. The largest differences are 3e-15 in
# double precision and 2e-6 in single precision
RTOL = {"f": 1e-4, "F": 1e-4, "d": 1e-12, "D": 1e-12}


def build(k_endog=1, dtype=np.float64, missing=None, transition=TRANSITION, nobs=40):
    """
    A model with a sparse transition matrix, and every matrix in `dtype`
    """
    rng = np.random.default_rng(2026)
    endog = rng.standard_normal((nobs, k_endog))
    if missing is not None:
        endog[10:13] = np.nan
        endog[20, 0] = np.nan
        endog[0, -1] = np.nan
    k_states = len(transition)

    mod = KalmanSmoother(k_endog, k_states, k_posdef=2, dtype=dtype)
    mod.bind(endog.astype(dtype))
    mod["design"] = rng.uniform(0.2, 1, size=(k_endog, k_states)).astype(dtype)
    mod["obs_intercept"] = np.linspace(0.1, 0.3, k_endog).astype(dtype)
    mod["obs_cov"] = (0.4 * np.eye(k_endog) + 0.1).astype(dtype)
    if np.issubdtype(dtype, np.complexfloating):
        transition = transition * (1 + 0.1j)
    mod["transition"] = np.asarray(transition, dtype=dtype)
    mod["state_intercept"] = np.linspace(0.2, -0.1, k_states).astype(dtype)
    mod["selection"] = rng.uniform(-1, 1, size=(k_states, 2)).astype(dtype)
    mod["state_cov"] = np.array([[1.0, 0.3], [0.3, 0.7]], dtype=dtype)
    mod.initialize_known(
        np.linspace(-0.5, 0.5, k_states).astype(dtype),
        np.diag(np.linspace(1, 2, k_states)).astype(dtype),
    )
    return mod


def is_sparse(mod):
    return bool(mod._kalman_filter.sparse_transition)


def results_by_hand(mod, smooth=False, **kwargs):
    """
    Results of filtering with the multiplications by the full matrix
    """
    if smooth:
        mod.smooth(**kwargs)
    else:
        mod.filter(**kwargs)
    kfilter = mod._kalman_filter
    kfilter.seek(0, True)
    for _ in range(mod.nobs):
        next(kfilter)
    assert not kfilter.sparse_transition
    res = mod.results_class(mod)
    res.update_representation(mod)
    res.update_filter(kfilter)
    if smooth:
        smoother = mod._kalman_smoother
        smoother()
        res.update_smoother(smoother)
    return res


def assert_same_results(actual, desired, names, rtol=1e-12):
    for name in names:
        x, y = getattr(actual, name), getattr(desired, name)
        if y is None:
            assert x is None, name
            continue
        finite = np.abs(y[np.isfinite(y)])
        # The rounding errors are relative to the largest element
        atol = rtol * finite.max() if finite.size else 0
        assert_allclose(x, y, rtol=rtol, atol=atol, err_msg=name)


def numpy_filter(mod):
    """
    Kalman filter for a model in which only the intercepts vary over time

    See Durbin and Koopman (2012), equations 4.24 and section 4.10
    """
    Z, H, T = mod["design"], mod["obs_cov"], mod["transition"]
    RQR = mod["selection"] @ mod["state_cov"] @ mod["selection"].T
    d = np.broadcast_to(
        mod["obs_intercept"].reshape(mod.k_endog, -1), (mod.k_endog, mod.nobs)
    )
    c = np.broadcast_to(
        mod["state_intercept"].reshape(mod.k_states, -1), (mod.k_states, mod.nobs)
    )
    a, P = mod.initialization.constant, mod.initialization.stationary_cov
    states, covs, llf = [a], [P], []
    for t, y in enumerate(np.asarray(mod.endog).T):
        use = ~np.isnan(y)
        Zt = Z[use]
        v = y[use] - Zt @ a - d[use, t]
        F = Zt @ P @ Zt.T + H[np.ix_(use, use)]
        gain = np.linalg.solve(F, Zt @ P).T
        llf.append(
            -0.5
            * (
                use.sum() * np.log(2 * np.pi)
                + np.linalg.slogdet(F)[1]
                + v @ np.linalg.solve(F, v)
            )
        )
        a = T @ (a + gain @ v) + c[:, t]
        P = T @ (P - gain @ Zt @ P) @ T.T + RQR
        states.append(a)
        covs.append(P)
    return np.array(llf), np.array(states).T, np.moveaxis(np.array(covs), 0, -1)


@pytest.mark.parametrize("missing", [None, "missing"])
@pytest.mark.parametrize("k_endog", [1, 3])
@pytest.mark.parametrize("intercept", ["fixed", "time-varying"])
def test_numpy_filter(k_endog, missing, intercept):
    mod = build(k_endog, missing=missing)
    if intercept == "time-varying":
        mod["state_intercept"] = np.random.default_rng(0).standard_normal(
            (mod.k_states, mod.nobs)
        )
    res = mod.filter()
    assert is_sparse(mod)
    llf, state, state_cov = numpy_filter(mod)
    assert_allclose(res.llf_obs, llf, rtol=1e-10)
    assert_allclose(res.predicted_state, state, rtol=1e-10)
    # Some covariances are close to zero, relative to variances of about one
    assert_allclose(res.predicted_state_cov, state_cov, rtol=1e-10, atol=1e-13)


@pytest.mark.filterwarnings("ignore:The univariate filtering approach diagonalized")
@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.complex64, np.complex128])
@pytest.mark.parametrize("missing", [None, "missing"])
@pytest.mark.parametrize("k_endog", [1, 3])
def test_dtypes(k_endog, missing, dtype):
    mod = build(k_endog, dtype, missing)
    res = mod.filter()
    assert is_sparse(mod)
    res = mod.smooth()
    assert res.predicted_state_cov.dtype == dtype
    desired = results_by_hand(mod, smooth=True)
    rtol = RTOL[np.dtype(dtype).char]
    assert_same_results(res, desired, FILTER_NAMES + SMOOTHER_NAMES, rtol)


@pytest.mark.parametrize(
    "options",
    [
        {"stability_method": 0},
        {"tolerance": 0},
        {"filter_timing": kalman_filter.TIMING_INIT_FILTERED},
        {"inversion_method": kalman_filter.SOLVE_LU},
        {"conserve_memory": kalman_filter.MEMORY_NO_PREDICTED},
        {"conserve_memory": kalman_filter.MEMORY_NO_FILTERED},
        {"conserve_memory": kalman_filter.MEMORY_NO_GAIN},
        {"conserve_memory": kalman_filter.MEMORY_CONSERVE},
    ],
    ids=lambda options: "-".join(f"{key}={val}" for key, val in options.items()),
)
@pytest.mark.parametrize("k_endog", [1, 3])
def test_filter_options(k_endog, options):
    mod = build(k_endog)
    res = mod.filter(**options)
    assert is_sparse(mod)
    desired = results_by_hand(mod, **options)
    names = FILTER_NAMES
    if options.get("conserve_memory") == kalman_filter.MEMORY_CONSERVE:
        # The results raise an exception for the gain if it was not stored
        names = [name for name in names if name != "kalman_gain"]
    assert_same_results(res, desired, names)


@pytest.mark.parametrize(
    "nnz, sparse", [(1, True), (10, True), (11, False), (25, False)]
)
def test_threshold(nnz, sparse):
    # At most two nonzero elements per row, on average
    transition = np.zeros(25)
    transition[np.random.default_rng(1).permutation(25)[:nnz]] = 0.15
    mod = build(transition=transition.reshape(5, 5))
    res = mod.filter()
    assert is_sparse(mod) == sparse
    llf, state, _ = numpy_filter(mod)
    assert_allclose(res.llf_obs, llf, rtol=1e-10)
    assert_allclose(res.predicted_state, state, rtol=1e-10)


def test_time_varying_transition():
    mod = build()
    fixed = mod.filter()
    mod["transition"] = np.repeat(TRANSITION[..., None], mod.nobs, axis=2)
    res = mod.filter()
    assert not is_sparse(mod)
    assert_same_results(res, fixed, FILTER_NAMES)


def test_transition_changed_in_place():
    mod = build()
    # Without the convergence of the covariances, which do not depend on the
    # transition matrix afterwards
    mod.tolerance = 0
    first = mod.filter()
    mod["transition", 0, 0] = -0.4
    mod["transition", 3, 3] = 0.8
    res = mod.filter()
    assert is_sparse(mod)

    # The change is used by the next call of the filter
    transition = TRANSITION.copy()
    transition[0, 0] = -0.4
    transition[3, 3] = 0.8
    assert_same_results(res, build(transition=transition).filter(), FILTER_NAMES)
    assert np.abs(res.llf_obs - first.llf_obs).max() > 1e-3

    # And at once if the filter is advanced by hand
    kfilter = mod._kalman_filter
    kfilter.seek(0, True)
    for t in range(mod.nobs):
        if t == 20:
            # The filter has a copy of the matrices of `mod`
            kfilter.model.transition[0, 0, 0] = TRANSITION[0, 0]
            kfilter.model.transition[3, 3, 0] = TRANSITION[3, 3]
        next(kfilter)
    actual = np.array(kfilter.predicted_state)
    varying = np.repeat(transition[..., None], mod.nobs, axis=2)
    varying[..., 20:] = TRANSITION[..., None]
    mod["transition"] = varying
    assert_allclose(actual, mod.filter().predicted_state, rtol=1e-12)


@pytest.mark.parametrize(
    "options",
    [
        {},
        {"use_exact_diffuse": True},
        {"simple_differencing": True},
        {"concentrate_scale": True},
        {"measurement_error": True},
        {"hamilton_representation": True, "simple_differencing": True},
    ],
    ids=lambda options: "-".join(options) or "default",
)
@pytest.mark.parametrize("missing", [False, True])
def test_sarimax(options, missing):
    rng = np.random.default_rng(12)
    endog = np.cumsum(rng.standard_normal(80))
    if missing:
        endog[[0, 30, 31, 32]] = np.nan
    mod = sarimax.SARIMAX(
        endog, order=(1, 1, 1), seasonal_order=(1, 1, 1, 4), **options
    )
    params = [0.5, -0.3, 0.2, -0.6]
    params += [0.4] * bool(options.get("measurement_error"))
    params += [1.2] * (not options.get("concentrate_scale"))
    mod.update(np.array(params))
    mod.ssm.filter()
    assert is_sparse(mod.ssm)
    res = mod.ssm.smooth()
    desired = results_by_hand(mod.ssm, smooth=True)
    # The smoothed covariances are not compared, since the initial variance of
    # 1e6 of the states of the differencing cancels in them, which leaves mostly
    # rounding errors
    assert_same_results(res, desired, [*FILTER_NAMES, "smoothed_state"], rtol=1e-10)


@pytest.mark.parametrize("ar", [0.0, 0.999, 1.0, 1.01])
def test_complex_step(ar):
    # With ar=0 the element of the transition matrix is not zero, but only its
    # imaginary part is not
    endog = np.random.default_rng(3).standard_normal(60)
    mod = sarimax.SARIMAX(
        endog,
        order=(1, 0, 1),
        seasonal_order=(1, 0, 0, 4),
        enforce_stationarity=False,
        initialization="approximate_diffuse",
    )
    params = np.array([ar, 0.3, 0.2, 1.1])
    actual = mod.score(params)
    assert is_sparse(mod.ssm)
    step = 1e-5
    desired = [
        (mod.loglike(params + step * e) - mod.loglike(params - step * e)) / (2 * step)
        for e in np.eye(4)
    ]
    # The error of the centered differences is about 1e-7
    assert_allclose(actual, desired, rtol=1e-5)


def test_unobserved_components():
    endog = np.cumsum(np.random.default_rng(4).standard_normal(60))
    endog[7] = np.nan
    mod = structural.UnobservedComponents(
        endog, "lltrend", seasonal=6, autoregressive=1, use_exact_diffuse=True
    )
    mod.update(np.array([0.5, 0.2, 0.1, 0.3, 0.8, 0.4]))
    res = mod.ssm.filter()
    assert is_sparse(mod.ssm)
    assert_equal(res.nobs_diffuse, 7)
    desired = results_by_hand(mod.ssm)
    assert_same_results(res, desired, FILTER_NAMES, rtol=1e-10)
