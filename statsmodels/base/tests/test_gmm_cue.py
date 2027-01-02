"""
Tests of continuously updating GMM (CUE) in the linear IV model
"""

import numpy as np
from numpy.testing import assert_allclose
import pytest
from scipy import optimize

from statsmodels.regression import gmm


def simulated_iv(seed=0, nobs=500):
    # well-scaled linear IV model: one endogenous regressor, two excluded
    # instruments, an intercept and one included exogenous regressor
    rng = np.random.default_rng(seed)
    z = rng.standard_normal((nobs, 3))
    common = rng.standard_normal(nobs)
    x1 = z[:, 0] + z[:, 1] + common + rng.standard_normal(nobs)
    e = common + rng.standard_normal(nobs)
    exog = np.column_stack((np.ones(nobs), x1, z[:, 2]))
    instrument = np.column_stack((np.ones(nobs), z))
    endog = exog @ np.array([1.0, 0.5, -0.5]) + e
    return endog, exog, instrument


ENDOG, EXOG, INSTRUMENT = simulated_iv()
NOBS = ENDOG.shape[0]

OPTIM_ARGS = {
    "bfgs": {"gtol": 1e-10},
    "nm": {"xtol": 1e-10, "ftol": 1e-14, "maxiter": 20000, "maxfun": 20000},
    "ncg": {"avextol": 1e-10},
    "cg": {"gtol": 1e-10},
}
# starting at 2SLS, the optimizers resolve the parameters to about 2e-8 with
# these options; ncg differences the numerical gradient for its Hessian,
# which limits its precision to about 1e-3. The first, 2SLS step of fit then
# starts at its optimum, so that only the CUE step works to these tolerances
# (they are below what the rounding of the 2SLS objective resolves)
RTOL = {"bfgs": 1e-7, "nm": 1e-7, "ncg": 1e-3, "cg": 1e-7}


def moments(params):
    return INSTRUMENT * (ENDOG - EXOG @ params)[:, None]


def cue_objective(params):
    # uncentered CUE objective of Hansen, Heaton and Yaron (1996)
    mom = moments(params)
    gbar = mom.mean(0)
    s = mom.T @ mom / NOBS
    return gbar @ np.linalg.solve(s, gbar)


def params_2sls():
    xhat = INSTRUMENT @ np.linalg.lstsq(INSTRUMENT, EXOG, rcond=None)[0]
    return np.linalg.lstsq(xhat, ENDOG, rcond=None)[0]


def params_liml():
    # LIML in closed form: k-class estimator with the smallest eigenvalue
    w = np.column_stack((ENDOG, EXOG[:, 1]))
    x_incl = EXOG[:, [0, 2]]

    def resid_cross(regressors, v):
        resid = v - regressors @ np.linalg.lstsq(regressors, v, rcond=None)[0]
        return resid.T @ resid

    kappa = np.min(
        np.linalg.eigvals(
            np.linalg.solve(resid_cross(INSTRUMENT, w), resid_cross(x_incl, w))
        ).real
    )
    # X'(I - kappa M_Z) X and X'(I - kappa M_Z) y
    xz_resid = EXOG - INSTRUMENT @ np.linalg.lstsq(INSTRUMENT, EXOG, rcond=None)[0]
    yz_resid = ENDOG - INSTRUMENT @ np.linalg.lstsq(INSTRUMENT, ENDOG, rcond=None)[0]
    lhs = EXOG.T @ EXOG - kappa * xz_resid.T @ xz_resid
    rhs = EXOG.T @ ENDOG - kappa * xz_resid.T @ yz_resid
    return np.linalg.solve(lhs, rhs)


@pytest.fixture(scope="module")
def reference_cue():
    res = optimize.minimize(
        cue_objective, params_2sls(), method="BFGS", options={"gtol": 1e-12}
    )
    return res.x


@pytest.mark.parametrize("optim_method", ["bfgs", "nm", "ncg", "cg"])
def test_cue_uncentered(optim_method, reference_cue):
    mod = gmm.IVGMM(ENDOG, EXOG, INSTRUMENT)
    res = mod.fit(
        params_2sls(),
        maxiter="cue",
        optim_method=optim_method,
        optim_args={"disp": 0, **OPTIM_ARGS[optim_method]},
        wargs={"centered": False},
    )
    assert_allclose(res.params, reference_cue, rtol=RTOL[optim_method])


@pytest.mark.parametrize("optim_method", ["bfgs", "nm", "ncg", "cg"])
def test_cue_iid_is_liml(optim_method):
    # CUE with the homoskedastic weight matrix (Z'Z / n) (u'u / n) minimizes
    # u'P_Z u / u'u, which is LIML
    mod = gmm.IVGMM(ENDOG, EXOG, INSTRUMENT)
    res = mod.fit(
        params_2sls(),
        maxiter="cue",
        optim_method=optim_method,
        optim_args={"disp": 0, **OPTIM_ARGS[optim_method]},
        weights_method="iid",
        wargs={"centered": False},
    )
    assert_allclose(res.params, params_liml(), rtol=RTOL[optim_method])


@pytest.mark.parametrize("weights_method", ["cov", "iid"])
def test_cue_results_at_estimate(weights_method):
    # weight matrix, J statistic and standard errors are those at the estimate;
    # they are compared at the estimate, so the default tolerance suffices.
    # (Started at zero with gtol=1e-10, the first, 2SLS step asks for a
    # gradient below what the rounding of the objective resolves, and BFGS
    # stops with a precision-loss flag on some platforms.)
    mod = gmm.IVGMM(ENDOG, EXOG, INSTRUMENT)
    res = mod.fit(
        params_2sls(),
        maxiter="cue",
        optim_args={"disp": 0},
        weights_method=weights_method,
        wargs={"centered": False},
    )
    mom = moments(res.params)
    if weights_method == "cov":
        s = mom.T @ mom / NOBS
    else:
        resid = ENDOG - EXOG @ res.params
        s = INSTRUMENT.T @ INSTRUMENT * (resid @ resid) / NOBS**2
    assert_allclose(res.weights, np.linalg.inv(s), rtol=1e-10)
    gbar = mom.mean(0)
    assert_allclose(res.jval, NOBS * gbar @ np.linalg.solve(s, gbar), rtol=1e-10)
    grad = -INSTRUMENT.T @ EXOG / NOBS
    cov = np.linalg.inv(grad.T @ np.linalg.solve(s, grad)) / NOBS
    assert_allclose(res.bse, np.sqrt(np.diag(cov)), rtol=1e-8)


@pytest.mark.parametrize("maxiter", [0, 2, "cue"])
@pytest.mark.parametrize(
    "optim_method, optim_args",
    [("bfgs", {"disp": 0}), ("cg", {"disp": 0}), ("bfgs", {"gtol": 1e-6})],
)
def test_fit_keeps_optim_args(maxiter, optim_method, optim_args):
    # without disp in optim_args, fit sets disp=1 and the optimizer prints
    keys = list(optim_args)
    mod = gmm.IVGMM(ENDOG, EXOG, INSTRUMENT)
    mod.fit(
        params_2sls(),
        maxiter=maxiter,
        optim_method=optim_method,
        optim_args=optim_args,
    )
    assert list(optim_args) == keys


@pytest.mark.parametrize("method", ["fitgmm", "fitgmm_cu"])
@pytest.mark.parametrize("optim_method", ["bfgs", "ncg"])
def test_fitgmm_keeps_optim_args(method, optim_method):
    optim_args = {"disp": 0}
    mod = gmm.IVGMM(ENDOG, EXOG, INSTRUMENT)
    getattr(mod, method)(
        params_2sls(), optim_method=optim_method, optim_args=optim_args
    )
    assert list(optim_args) == ["disp"]


def test_fit_cue_optimizer_not_available():
    mod = gmm.IVGMM(ENDOG, EXOG, INSTRUMENT)
    with pytest.raises(ValueError, match="optimizer method not available"):
        mod.fitgmm_cu(params_2sls(), optim_method="powell")


@pytest.mark.parametrize("centered", [True, False])
def test_score_cu_epsilon_and_centered_by_position(centered):
    # epsilon and centered are the second and third arguments of score_cu
    mod = gmm.IVGMM(ENDOG, EXOG, INSTRUMENT)
    params = params_2sls() + 0.1
    # a large step, so that central and forward differences differ; the
    # central differences of approx_fprime use half of it on each side
    step = 1e-3
    upper, lower = (step / 2, -step / 2) if centered else (step, 0.0)
    expected = [
        (
            mod.gmmobjective_cu(params + upper * e)
            - mod.gmmobjective_cu(params + lower * e)
        )
        / step
        for e in np.eye(params.shape[0])
    ]
    assert_allclose(mod.score_cu(params, step, centered), expected, rtol=1e-8)
