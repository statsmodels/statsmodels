"""
Tests of the generic GMM classes, GMM and GMMResults

The first tests subclass GMM with user-defined moment conditions. The other
tests use IVGMM, the linear instrumental variables model, as a vehicle for the
generic estimation, optimizer, weight matrix and results methods.
"""

import warnings

import numpy as np
from numpy.testing import assert_allclose, assert_equal
import pandas as pd
import pytest
from scipy import optimize, special, stats

from statsmodels.base import gmm
from statsmodels.genmod import families
from statsmodels.genmod.generalized_linear_model import GLM
from statsmodels.regression.gmm import IVGMM, NonlinearIVGMM
from statsmodels.regression.linear_model import OLS
from statsmodels.regression.tests.results.griliches76 import get_griliches76_data
from statsmodels.tools.sm_exceptions import ConvergenceWarning

# the Griliches (1976) wage data
_GRILICHES = get_griliches76_data()
endog, exog, instrument = (np.asarray(v, dtype=float) for v in _GRILICHES)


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


def test_model_dimensions(sample):
    # without instrument and k_moms the number of moments is unknown
    mod = GMMMeanVar(sample, None, None)
    assert np.isnan(mod.nmoms)
    assert np.isnan(mod.k_params)
    with pytest.raises(ValueError, match="instrument is not the same length"):
        GMMMeanVar(sample, None, np.ones((sample.shape[0] - 1, 2)))


def test_exog_names_more_than_params(sample):
    # with fewer parameters than columns of exog, the parameters get the
    # names of the last columns
    exog = pd.DataFrame(np.ones((sample.shape[0], 3)), columns=["a", "b", "c"])
    mod = GMMMeanVar(sample, exog, None, k_moms=2, k_params=2)
    res = mod.fit(
        np.array([0.5, 3.0]), maxiter=0, optim_args={"gtol": 1e-10, "disp": 0}
    )
    assert_allclose(res.params, [sample.mean(), sample.var()], rtol=1e-7)
    assert_equal(res.model.exog_names, ["b", "c"])


class GMMMean(gmm.GMM):
    # the mean, a model with one parameter
    def momcond(self, params):
        return (self.endog - params[0])[:, None]


@pytest.mark.parametrize("maxiter", [0, 2, "cue"])
@pytest.mark.parametrize("optim_method", ["bfgs", "cg"])
def test_fit_one_param_mean(sample, maxiter, optim_method):
    # optimizers that use the numerical derivative of the objective failed
    # with one parameter
    mod = GMMMean(sample, None, None, k_moms=1, k_params=1)
    res = mod.fit(
        np.array([0.5]),
        maxiter=maxiter,
        optim_method=optim_method,
        optim_args={"disp": 0},
    )
    assert_equal(res.params.shape, (1,))
    # the objective is quadratic in the mean, the optimizers stop within
    # about 1e-11 of the sample mean
    assert_allclose(res.params, [sample.mean()], rtol=1e-7)
    # the standard error of the mean, sqrt(var / nobs) with ddof=0, does not
    # depend on the estimate because the moment condition is centered
    assert_allclose(res.bse, [np.sqrt(sample.var() / sample.shape[0])], rtol=1e-10)
    assert_equal(res.model.exog_names, ["p 0"])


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


def _simulated_iv(seed=0, nobs=500):
    # well-scaled linear IV model: one endogenous regressor, two excluded
    # instruments
    rng = np.random.default_rng(seed)
    z = rng.standard_normal((nobs, 3))
    common = rng.standard_normal(nobs)
    x1 = z[:, 0] + z[:, 1] + common + rng.standard_normal(nobs)
    e = common + rng.standard_normal(nobs)
    exog_sim = np.column_stack((np.ones(nobs), x1, z[:, 2]))
    instrument_sim = np.column_stack((np.ones(nobs), z))
    endog_sim = exog_sim @ np.array([1.0, 0.5, -0.5]) + e
    return endog_sim, exog_sim, instrument_sim


def _params_2sls(y, x, z):
    xhat = z @ np.linalg.lstsq(z, x, rcond=None)[0]
    return np.linalg.lstsq(xhat, y, rcond=None)[0]


def _params_2sls_griliches():
    # two-stage least squares in closed form, the GMM estimate with weight
    # matrix inv(Z'Z / nobs)
    xhat = instrument @ np.linalg.lstsq(instrument, exog, rcond=None)[0]
    return np.linalg.lstsq(xhat, endog, rcond=None)[0]


@pytest.mark.parametrize("maxiter", [0, 1])
@pytest.mark.parametrize("disp", [None, 0])
def test_fit_fmin_l_bfgs_b(maxiter, disp):
    y, x, z = _simulated_iv()
    w0inv = z.T @ z / z.shape[0]
    optim_args = {"pgtol": 1e-8}
    if disp is not None:
        # without disp, fit adds disp=1, which L-BFGS-B does not accept
        optim_args["disp"] = disp

    mod = IVGMM(y, x, z)
    res = mod.fit(
        np.zeros(3),
        maxiter=maxiter,
        inv_weights=w0inv,
        optim_method="fmin_l_bfgs_b",
        optim_args=optim_args,
    )
    # one step with the 2SLS weight matrix is 2SLS
    assert_allclose(res.params, _params_2sls(y, x, z), rtol=1e-6)
    assert res.params.shape == (3,)


@pytest.mark.parametrize(
    "optim_method", ["bfgs", "nm", "cg", "fmin_l_bfgs_b", "powell", "slsqp"]
)
def test_fit_optimizers_converge(optim_method):
    # well-scaled model: every optimizer converges with its default tolerances
    # and no ConvergenceWarning
    y, x, z = _simulated_iv()
    w0inv = z.T @ z / z.shape[0]
    mod = IVGMM(y, x, z)
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        res = mod.fit(
            np.zeros(3),
            maxiter=0,
            inv_weights=w0inv,
            optim_method=optim_method,
            optim_args={"disp": 0},
        )
    # Nelder-Mead's default tolerances resolve params to about 5e-5
    assert_allclose(res.params, _params_2sls(y, x, z), rtol=1e-3)


@pytest.mark.parametrize(
    "optim_method, optim_args, match",
    [
        ("bfgs", {"maxiter": 1}, "returned the flag 1"),
        ("nm", {"maxiter": 1}, "returned the flag 2"),
        ("ncg", {"maxiter": 1}, "returned the flag 1"),
        ("cg", {"maxiter": 1}, "returned the flag 1"),
        # fmin_ncg stops after its first short step and reports success
        ("ncg", {"avextol": 10.0}, "gradient of the objective"),
    ],
)
def test_fitgmm_cu_not_converged_warns(optim_method, optim_args, match):
    y, x, z = _simulated_iv()
    mod = IVGMM(y, x, z)
    with pytest.warns(ConvergenceWarning, match=match):
        params = mod.fitgmm_cu(
            np.zeros(3),
            optim_method=optim_method,
            optim_args={"disp": 0, **optim_args},
        )
    assert params.shape == (3,)


@pytest.mark.parametrize("optim_method", ["bfgs", "cg"])
def test_fit_cue_not_converged_warns(optim_method):
    # the first, 2SLS step starts at its optimum, only the CUE step fails
    y, x, z = _simulated_iv()
    w0inv = z.T @ z / z.shape[0]
    mod = IVGMM(y, x, z)
    with pytest.warns(ConvergenceWarning, match="returned the flag 1") as record:
        mod.fit(
            _params_2sls(y, x, z),
            maxiter="cue",
            inv_weights=w0inv,
            optim_method=optim_method,
            optim_args={"disp": 0, "maxiter": 1},
        )
    assert len(record) == 1


@pytest.mark.parametrize("optim_method", ["bfgs", "nm", "cg"])
def test_fit_cue_converges(optim_method):
    y, x, z = _simulated_iv()
    mod = IVGMM(y, x, z)
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        mod.fit(maxiter="cue", optim_method=optim_method, optim_args={"disp": 0})


@pytest.mark.parametrize("maxiter", [0, "cue"])
@pytest.mark.parametrize("k_instr", [1, 2], ids=["exact", "overidentified"])
def test_fit_one_regressor_iv(k_instr, maxiter):
    # one regressor and no constant: a model with one parameter
    rng = np.random.default_rng(12)
    nobs = 500
    z = rng.standard_normal((nobs, 2))[:, :k_instr]
    u = rng.standard_normal(nobs)
    x = z.sum(1) + 0.5 * u + rng.standard_normal(nobs)
    y = 2.0 * x + u
    mod = IVGMM(y, x[:, None], z)
    res = mod.fit(np.zeros(1), maxiter=maxiter, optim_args={"disp": 0})
    assert_equal(res.params.shape, (1,))
    if maxiter == 0:
        # one step with the default weights inv(Z'Z / nobs) is 2SLS, z'y / z'x
        # with one instrument; the optimizer stops within about 1e-9 of it
        assert_allclose(res.params, _params_2sls(y, x[:, None], z), rtol=1e-7)
    else:
        # the minimum of the continuously updated objective by Brent's method.
        # The optimizer stops within about 1e-7 of it; with two instruments
        # it is 2e-4 away from 2SLS, the start of the CUE optimization.
        cue = optimize.minimize_scalar(
            lambda b: mod.gmmobjective_cu(np.array([b])), bracket=(1.5, 2.5), tol=1e-12
        )
        assert_allclose(res.params, [cue.x], rtol=1e-5)
    # at the estimate, the covariance with optimal weights,
    # 1 / (nobs g' inv(S) g), with g = z'x / nobs and S the covariance of z u
    moms = z * (y - x * res.params[0])[:, None]
    cov_moms = np.atleast_2d(np.cov(moms, rowvar=False, bias=True))
    g = z.T @ x / nobs
    bse = np.sqrt(1 / (nobs * g @ np.linalg.solve(cov_moms, g)))
    assert_allclose(res.bse, [bse], rtol=1e-9)


def test_fit_ncg_near_optimum():
    # ncg computes Hessian-vector products as differences of the numerical
    # gradient. Near the optimum they are dominated by rounding, so how ncg
    # stops depends on the platform: rounding-level changes of the data give
    # the flag 3 (its inner conjugate gradient loop did not converge), the
    # flag 2, a gradient above 1e-5, or no warning. The estimate is within
    # 2e-4 of the optimum in all these cases.
    y, x, z = _simulated_iv()
    w0inv = z.T @ z / z.shape[0]
    mod = IVGMM(y, x, z)
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        res = mod.fit(
            np.zeros(3),
            maxiter=0,
            inv_weights=w0inv,
            optim_method="ncg",
            optim_args={"disp": 0},
        )
    stops = (
        "returned the flag 2.",
        "returned the flag 3.",
        "gradient of the objective",
    )
    for warn in record:
        message = str(warn.message)
        assert issubclass(warn.category, ConvergenceWarning)
        assert "optim_method='ncg' did not converge" in message
        assert any(stop in message for stop in stops)
    assert_allclose(res.params, _params_2sls(y, x, z), rtol=1e-3)


@pytest.mark.parametrize(
    "optim_method, optim_args, match",
    [
        ("ncg", {}, "gradient of the objective"),
        ("slsqp", {}, "gradient of the objective"),
        ("fmin_l_bfgs_b", {}, "gradient of the objective"),
        # stops at a gradient of about 5e-6, not at the requested pgtol
        ("fmin_l_bfgs_b", {"pgtol": 1e-8, "factr": 10.0}, "larger than 1e-08"),
        ("nm", {}, "returned the flag 1"),
    ],
)
def test_fit_not_converged_warns(optim_method, optim_args, match):
    # On the badly scaled Griliches data, these optimizers stop far from the
    # 2SLS estimate with their default tolerances; ncg, slsqp and L-BFGS-B
    # report success, Nelder-Mead stops at its iteration limit.
    start = OLS(endog, exog).fit().params
    w0inv = instrument.T @ instrument / instrument.shape[0]
    mod = IVGMM(endog, exog, instrument)
    with pytest.warns(ConvergenceWarning, match=match):
        mod.fit(
            start,
            maxiter=0,
            inv_weights=w0inv,
            optim_method=optim_method,
            optim_args={"disp": 0, **optim_args},
        )


@pytest.mark.parametrize(
    "optim_method, optim_args",
    [
        ("bfgs", {"maxiter": 1}),
        ("nm", {"maxiter": 1}),
        ("ncg", {"maxiter": 1}),
        ("cg", {"maxiter": 1}),
        ("fmin_l_bfgs_b", {"maxiter": 1}),
        ("powell", {"maxiter": 1}),
        ("slsqp", {"iter": 1}),
    ],
)
def test_fit_iteration_limit_warns(optim_method, optim_args):
    # one iteration does not reach the optimum from zero start values
    y, x, z = _simulated_iv()
    w0inv = z.T @ z / z.shape[0]
    mod = IVGMM(y, x, z)
    with pytest.warns(ConvergenceWarning, match="returned the flag"):
        mod.fit(
            np.zeros(3),
            maxiter=0,
            inv_weights=w0inv,
            optim_method=optim_method,
            optim_args={"disp": 0, **optim_args},
        )


def test_set_param_names():
    mod = IVGMM(endog, exog, instrument)
    names = [f"b{i}" for i in range(exog.shape[1])]
    with pytest.raises(ValueError, match="param_names has the wrong length"):
        mod.set_param_names(names[:-1])
    with pytest.raises(ValueError, match="param_names has the wrong length"):
        mod.set_param_names(names, k_params=exog.shape[1] + 1)
    assert_equal(mod.k_params, exog.shape[1] + 1)
    mod.set_param_names(names, k_params=exog.shape[1])
    assert_equal(mod.k_params, exog.shape[1])
    res = mod.fit(maxiter=0, optim_args={"gtol": 1e-8, "disp": 0})
    assert_equal(res.model.exog_names, names)


@pytest.mark.parametrize("inv_weights", [None, "zz"])
def test_fit_onestep_start_weights(inv_weights):
    # without inv_weights, the one-step weight matrix of IVGMM is
    # inv(Z'Z / nobs), the estimate is 2SLS
    nobs = instrument.shape[0]
    if inv_weights == "zz":
        inv_weights = instrument.T @ instrument / nobs
    mod = IVGMM(endog, exog, instrument)
    res = mod.fit(
        maxiter=0, inv_weights=inv_weights, optim_args={"gtol": 1e-8, "disp": 0}
    )
    assert_allclose(res.params, _params_2sls_griliches(), rtol=1e-5)
    assert_allclose(
        res.weights, np.linalg.inv(instrument.T @ instrument / nobs), rtol=1e-10
    )


def test_fitgmm_defaults():
    # the weight matrix is start_weights(inv=False), the optimizer bfgs
    mod = IVGMM(endog, exog, instrument)
    start = OLS(endog, exog).fit().params
    params = mod.fitgmm(start, optim_args={"gtol": 1e-8, "disp": 0})
    assert_allclose(params, _params_2sls_griliches(), rtol=1e-5)
    with pytest.raises(ValueError, match="optimizer method not available"):
        mod.fitgmm(start, optim_method="newton")


@pytest.mark.parametrize("centered", [True, False])
@pytest.mark.parametrize("ddof", [None, "k_params", 3])
def test_calc_weightmatrix_iid(centered, ddof):
    # homoskedastic: Z'Z / nobs times the variance of the error term
    mod = IVGMM(endog, exog, instrument)
    params = _params_2sls_griliches()
    moms = mod.momcond(params)
    nobs, k_params = exog.shape
    wargs = {"centered": centered}
    divisor = nobs
    if ddof is not None:
        wargs["ddof"] = ddof
        divisor = nobs - (k_params if ddof == "k_params" else ddof)
    w = mod.calc_weightmatrix(
        moms, weights_method="iid", wargs=wargs, params=params
    )
    u = endog - exog @ params
    if centered:
        u = u - u.mean()
    expected = instrument.T @ instrument / nobs * (u @ u) / divisor
    assert_allclose(w, expected, rtol=1e-10)


def test_calc_weightmatrix_flatkernel_maxlag():
    mod = IVGMM(endog, exog, instrument)
    moms = mod.momcond(_params_2sls_griliches())
    with pytest.raises(ValueError, match="flatkernel requires maxlag"):
        mod.calc_weightmatrix(moms, weights_method="flatkernel")


@pytest.mark.parametrize("centered", [True, False])
def test_gradient_momcond(centered):
    # moment conditions Z * (y - X b), the derivative of their mean is
    # -Z'X / nobs; centered refers to the finite differences
    mod = IVGMM(endog, exog, instrument)
    grad = mod.gradient_momcond(_params_2sls_griliches(), centered=centered)
    expected = -instrument.T @ exog / instrument.shape[0]
    # atol: zero entries are computed with finite differences
    assert_allclose(grad, expected, rtol=1e-6, atol=1e-10)


class GMMLogit(gmm.GMM):
    # score of the logit model
    def momcond(self, params):
        prob = special.expit(self.exog @ params)
        return (self.endog - prob)[:, None] * self.exog


@pytest.mark.parametrize("unit", [1, 100, 1e5])
@pytest.mark.parametrize("kind", ["logit", "poisson"])
def test_bse_nonlinear_units(kind, unit):
    # Moment conditions that are the score of a maximum likelihood model give
    # its HC0 standard errors. The numerical derivative used the step 1e-4 for
    # all parameters, which is too large for the coefficient of a regressor
    # with large values.
    rng = np.random.default_rng(20261230)
    nobs = 400
    x = rng.uniform(0.2, 1.2, nobs)
    linpred = -0.5 + x
    if kind == "logit":
        y = (rng.uniform(size=nobs) < special.expit(linpred)).astype(float)
    else:
        y = rng.poisson(np.exp(linpred)).astype(float)
    x = np.column_stack([np.ones(nobs), x * unit])
    if kind == "logit":
        family = families.Binomial()
        mod = GMMLogit(y, x, x)
    else:
        family = families.Poisson()
        mod = NonlinearIVGMM(y, x, x, lambda params, exog: np.exp(exog @ params))
    res_glm = GLM(y, x, family=family).fit(tol=1e-13, cov_type="HC0")
    # the estimates of GLM solve the moment conditions
    res = mod.fit(
        res_glm.params, maxiter=0, optim_method="nm", optim_args={"disp": 0}
    )
    assert_allclose(res.params, res_glm.params, rtol=1e-6)
    grad = mod.gradient_momcond(res_glm.params)
    weights = res_glm.model.hessian_factor(res_glm.params)
    expected = -(x.T * weights) @ x / nobs
    assert_allclose(grad, expected, rtol=1e-7)
    assert_allclose(res.bse, res_glm.bse, rtol=1e-5)


class GMMEuler(gmm.GMM):
    # Consumption Euler equation, endog is the return. The parameters, the
    # discount factor and the risk aversion, are not coefficients of the two
    # columns of exog.
    def momcond(self, params):
        err = params[0] * self.endog * self.growth ** -params[1] - 1
        return err[:, None] * self.instrument


@pytest.mark.parametrize("columns", ["levels", "level and growth"])
@pytest.mark.parametrize("unit", [1, 1e13])
def test_gradient_momcond_exog_levels(unit, columns):
    # A step that only depends on the size of the column of exog is lost in
    # rounding, and one that only depends on the largest column is too large
    rng = np.random.default_rng(20261230)
    nobs = 200
    growth = np.exp(0.02 + 0.02 * rng.standard_normal(nobs))
    returns = 1.05 + 0.1 * rng.standard_normal(nobs)
    level = np.exp(0.3 * rng.standard_normal(nobs)) * unit
    instr = np.column_stack([np.ones(nobs), returns])
    second = level * growth if columns == "levels" else growth
    mod = GMMEuler(returns, np.column_stack([level, second]), instr, growth=growth)
    discounted = returns * growth**-2.0
    expected = np.column_stack(
        [instr.T @ discounted, -0.98 * instr.T @ (discounted * np.log(growth))]
    )
    grad = mod.gradient_momcond(np.array([0.98, 2.0]))
    assert_allclose(grad, expected / nobs, rtol=1e-6)


class TestGMMResultsGriliches:
    # two-step GMM with uncentered weights

    @classmethod
    def setup_class(cls):
        kwds = dict(
            maxiter=2, optim_args={"gtol": 1e-8, "disp": 0}, wargs={"centered": False}
        )
        cls.res = IVGMM(endog, exog, instrument).fit(**kwds)
        # drop one excluded instrument (mrt), still overidentified
        cls.res_sub = IVGMM(endog, exog, instrument[:, :-1]).fit(**kwds)

    def test_jtest(self):
        res = self.res
        df = instrument.shape[1] - exog.shape[1]
        jval, jpval, jdf = res.jtest()
        nobs = instrument.shape[0]
        mom = instrument * (endog - exog @ res.params)[:, None]
        gbar = mom.mean(0)
        assert_allclose(jval, nobs * gbar @ res.weights @ gbar, rtol=1e-10)
        assert_allclose(jpval, stats.chi2.sf(jval, df), rtol=1e-12)
        assert_equal(jdf, df)

    def test_compare_j(self):
        res, res_sub = self.res, self.res_sub
        jdiff = res.jval - res_sub.jval
        jstat, pval, df = res.compare_j(res_sub)
        assert_allclose(jstat, jdiff, rtol=1e-13)
        assert_allclose(pval, stats.chi2.sf(jdiff, 1), rtol=1e-12)
        assert_equal(df, 1)
        # the order of the models does not matter
        assert_allclose(res_sub.compare_j(res), (jstat, pval, df), rtol=1e-13)

    def test_bse(self):
        res = self.res
        assert_allclose(res.bse_, res.bse, rtol=1e-13)
        assert_allclose(res.get_bse(), res.bse, rtol=1e-13)

    def test_summary(self):
        res = self.res
        xnames = [f"x{i}" for i in range(exog.shape[1])]
        smry = res.summary(yname="lw", xname=xnames, title="My title", alpha=0.1)
        text = smry.as_text()
        assert "My title" in text
        assert "lw" in text
        assert "x12" in text
        assert "[0.05" in text
        jval, jpval, _ = res.jtest()
        assert f"{jval:#8.4g}" in text
        assert "IVGMM Results" in res.summary().as_text()


def _linear_ivgmm_fit():
    rs = np.random.RandomState(0)
    n = 100
    x = np.column_stack((np.ones(n), rs.normal(size=n)))
    beta = np.array([1.0, 2.0])
    y = x.dot(beta) + rs.normal(size=n)
    mod = IVGMM(y, x, x)
    res = mod.fit(maxiter=2, optim_args={"gtol": 1e-10, "disp": 0})
    return mod, res


def test_calc_weightmatrix_cov():
    mod, res = _linear_ivgmm_fit()
    moms = mod.momcond(res.params)
    nobs = moms.shape[0]

    w = mod.calc_weightmatrix(moms, weights_method="cov")
    assert_allclose(w, np.dot(moms.T, moms) / nobs)
    assert_allclose(w, w.T)

    w_kparams = mod.calc_weightmatrix(
        moms, weights_method="cov", wargs={"ddof": "k_params"}
    )
    assert_allclose(w_kparams, np.dot(moms.T, moms) / (nobs - mod.k_params))

    w_ddof = mod.calc_weightmatrix(moms, weights_method="cov", wargs={"ddof": 3})
    assert_allclose(w_ddof, np.dot(moms.T, moms) / (nobs - 3), rtol=1e-13)


def test_calc_cov_params_weights():
    # In an exactly identified model the covariance does not depend on the
    # weights: G^-1 Omega G^-1' / nobs. With use_weights, Omega is the
    # inverse of the weights and the sandwich is inv(G' W G) / nobs.
    mod, res = _linear_ivgmm_fit()
    moms = mod.momcond(res.params)
    gradmoms = mod.gradient_momcond(res.params)
    nobs = moms.shape[0]
    # the moment conditions are centered by default
    omega = np.cov(moms, rowvar=False, bias=True)
    ginv = np.linalg.inv(gradmoms)
    weights = np.diag([1.0, 5.0])
    cov = res.calc_cov_params(
        moms, gradmoms, weights=weights, has_optimal_weights=False, wargs={}
    )
    assert_allclose(cov, ginv @ omega @ ginv.T / nobs, rtol=1e-10)
    # get_bse with every option given
    bse = res.get_bse(
        weights=weights,
        has_optimal_weights=False,
        weights_method="cov",
        wargs={"centered": False, "ddof": 10},
    )
    omega_uncentered = moms.T @ moms / (nobs - 10)
    expected = np.sqrt(np.diag(ginv @ omega_uncentered @ ginv.T / nobs))
    assert_allclose(bse, expected, rtol=1e-10)
    # a weights_method other than the one of the fit
    wargs = {"maxlag": 2}
    bse = res.get_bse(weights_method="hac", wargs=wargs, has_optimal_weights=False)
    omega_hac = mod.calc_weightmatrix(moms, weights_method="hac", wargs=wargs)
    expected = np.sqrt(np.diag(ginv @ omega_hac @ ginv.T / nobs))
    assert_allclose(bse, expected, rtol=1e-10)
    cov_w = np.linalg.inv(gradmoms.T @ weights @ gradmoms) / nobs
    for has_optimal_weights in [True, False]:
        cov = res.calc_cov_params(
            moms,
            gradmoms,
            weights=weights,
            use_weights=True,
            has_optimal_weights=has_optimal_weights,
        )
        assert_allclose(cov, cov_w, rtol=1e-10)


@pytest.mark.parametrize("has_optimal_weights", [True, False])
def test_calc_cov_params_exactly_identified_ols(has_optimal_weights):
    # IV with the regressors as instruments is OLS. At the OLS estimates, with
    # the analytic derivative of the moment conditions, -X'X / nobs, the
    # covariance is the HC0 covariance of OLS for any weights.
    mod, res = _linear_ivgmm_fit()
    res_ols = OLS(mod.endog, mod.exog).fit(cov_type="HC0")
    moms = mod.momcond(res_ols.params)
    gradmoms = -mod.exog.T @ mod.exog / mod.exog.shape[0]
    cov = res.calc_cov_params(
        moms,
        gradmoms,
        weights=np.diag([1.0, 5.0]),
        has_optimal_weights=has_optimal_weights,
    )
    assert_allclose(cov, res_ols.cov_params(), rtol=1e-10)


def _mixed_units_data(scale):
    # instruments of very different magnitude, an income and its square, so
    # that the condition number of z'z is 2e21 with scale=1
    rng = np.random.default_rng(20270102)
    z1, z2, v, e = rng.standard_normal((4, 200))
    income = 50000 + 10000 * rng.standard_normal(200)
    educ = 12 + z1 + 0.5 * z2 + v
    const = np.ones(200)
    y = 2 + 0.1 * educ + 3e-5 * income - 1e-10 * income**2 + 0.5 * v + e
    income = income / scale
    x = np.column_stack([const, educ, income, income**2])
    z = np.column_stack([const, income, income**2, z1, z2])
    return y, x, z


# R 4.6.2 on _mixed_units_data(1): AER::ivreg(y ~ x - 1 | z - 1) and
# sandwich::vcovHC(type="HC0")
IVREG_PARAMS = np.array(
    [3.62804930168015, 0.0321184189854401, -9.33996015757317e-06, 2.9815901981904e-10]
)
IVREG_BSE = np.array(
    [1.33905333964631, 0.0614650347938657, 4.29644690023698e-05, 4.1402843247632e-10]
)


@pytest.mark.parametrize("redundant", [False, True])
def test_ivgmm_mixed_units_2sls(redundant):
    y, x, z = _mixed_units_data(1)
    if redundant:
        # ivreg drops a redundant instrument and gives the same values
        z = np.column_stack([z, z[:, 3] + z[:, 4]])
    res = IVGMM(y, x, z).fit(
        maxiter=1,
        has_optimal_weights=False,
        wargs={"centered": False},
        optim_args={"disp": 0},
    )
    # atol in standard errors, where the optimizer stops
    assert_allclose((res.params - IVREG_PARAMS) / IVREG_BSE, 0, atol=1e-4)
    assert_allclose(res.bse, IVREG_BSE, rtol=1e-4)


@pytest.mark.parametrize(
    "kwds", [{"maxiter": 2}, {"maxiter": 0, "inv_weights": True}]
)
def test_ivgmm_mixed_units_rescaled(kwds):
    # the estimator does not depend on the units of the regressors and the
    # instruments
    results = []
    for scale in [1, 10000]:
        y, x, z = _mixed_units_data(scale)
        options = dict(kwds)
        if options.pop("inv_weights", False):
            options["inv_weights"] = z.T @ z / len(y)
        mod = IVGMM(y, x, z)
        results.append(mod.fit(optim_args={"disp": 0, "gtol": 1e-8}, **options))
    res, res_scaled = results
    factor = np.array([1, 1, 1e-4, 1e-8])
    assert_allclose(res.jval, res_scaled.jval, rtol=1e-4)
    assert_allclose(res.params, res_scaled.params * factor, rtol=1e-2)
    assert_allclose(res.bse, res_scaled.bse * factor, rtol=1e-3)
    assert_allclose(
        res.get_bse(use_weights=True),
        res_scaled.get_bse(use_weights=True) * factor,
        rtol=1e-3,
    )


def test_ivgmm_mixed_units_cue():
    # at fixed parameters, as the optimizer need not converge with these units
    params_scaled = IVREG_PARAMS * np.array([1, 1, 1e4, 1e8])
    values = []
    for scale, params in [(1, IVREG_PARAMS), (10000, params_scaled)]:
        mod = IVGMM(*_mixed_units_data(scale))
        values.append(mod.gmmobjective_cu(params))
    assert_allclose(values[0], values[1], rtol=1e-8)
    res = IVGMM(*_mixed_units_data(1)).fit(maxiter="cue", optim_args={"disp": 0})
    # the weights are the inverse of the covariance of the moment conditions at
    # the estimate, so both options give the same standard errors
    assert_allclose(res.get_bse(use_weights=True), res.bse, rtol=1e-6)


@pytest.mark.parametrize("extra", ["sum", "zero"])
def test_ivgmm_redundant_instrument_bse(extra):
    # the standard errors were wrong, or np.linalg.inv raised, when an
    # instrument is redundant
    y, x, z = _mixed_units_data(10000)
    column = z[:, 3] + z[:, 4] if extra == "sum" else np.zeros(len(y))
    kwds = {"maxiter": 2, "optim_args": {"disp": 0, "gtol": 1e-8}}
    expected = IVGMM(y, x, z).fit(**kwds)
    res = IVGMM(y, x, np.column_stack([z, column])).fit(**kwds)
    assert_allclose(res.params, expected.params, rtol=1e-6)
    assert_allclose(res.bse, expected.bse, rtol=1e-6)


class GMMMeanExp(gmm.GMM):
    # the mean and its exponential, a parameter that is a function of
    # another one: the second moment condition is constant, so the
    # covariance of the moment conditions is singular
    def momcond(self, params):
        mu, theta = params
        err = self.endog - mu
        return np.column_stack((err, np.full_like(err, np.exp(mu) - theta)))


def test_exactly_identified_singular_moment_cov(sample):
    mod = GMMMeanExp(sample, None, None, k_moms=2, k_params=2)
    res = mod.fit(
        np.array([0.5, 1.0]), maxiter=1, optim_args={"gtol": 1e-10, "disp": 0}
    )
    assert_allclose(res.params, [sample.mean(), np.exp(sample.mean())], rtol=1e-7)
    # the delta method at the estimate: the standard error of the mean,
    # sqrt(var / nobs) with ddof=0, and exp(mu) times it
    se_mean = np.sqrt(sample.var() / sample.shape[0])
    expected = [se_mean, np.exp(res.params[0]) * se_mean]
    # numerical derivative of exp(mu) with step 1e-4, error about 2e-9
    assert_allclose(res.bse, expected, rtol=1e-7)
    for has_optimal_weights in [True, False]:
        bse = res.get_bse(has_optimal_weights=has_optimal_weights)
        assert_allclose(bse, expected, rtol=1e-7)


def test_get_bse_overidentified():
    # the sandwich of one-step GMM with identity weights,
    # inv(G'G) G' Omega G inv(G'G) / nobs, at the estimates of the fit
    endog_sim, exog_sim, instrument_sim = _simulated_iv()
    mod = IVGMM(endog_sim, exog_sim, instrument_sim)
    res = mod.fit(maxiter=2, optim_args={"disp": 0})
    moms = mod.momcond(res.params)
    gradmoms = mod.gradient_momcond(res.params)
    nobs = moms.shape[0]
    omega = np.cov(moms, rowvar=False, bias=True)
    bread = np.linalg.inv(gradmoms.T @ gradmoms)
    cov = bread @ gradmoms.T @ omega @ gradmoms @ bread / nobs
    bse = res.get_bse(
        weights=np.eye(instrument_sim.shape[1]), has_optimal_weights=False, wargs={}
    )
    assert_allclose(bse, np.sqrt(np.diag(cov)), rtol=1e-10)


@pytest.mark.parametrize(
    "wargs", [(), {"centered": True}, {"centered": False}], ids=str
)
def test_calc_weightmatrix_centered(wargs):
    # overidentified model: at the OLS estimate the moment conditions do not
    # have mean zero, so centering changes the weight matrix
    mod = IVGMM(endog, exog, instrument)
    moms = mod.momcond(OLS(endog, exog).fit().params)
    nobs = moms.shape[0]

    w = mod.calc_weightmatrix(moms, weights_method="cov", wargs=wargs)
    if wargs and not wargs["centered"]:
        expected = moms.T @ moms / nobs
    else:
        # each moment condition is centered on its own mean
        expected = np.cov(moms, rowvar=False, bias=True)
    assert_allclose(w, expected, rtol=1e-10)


def test_calc_weightmatrix_hac_is_symmetric():
    # hac uses sandwich_covariance.S_hac_simple, which explicitly
    # symmetrizes each lagged term (`s + s.T`), unlike "flatkernel" below.
    mod, res = _linear_ivgmm_fit()
    moms = mod.momcond(res.params)

    w = mod.calc_weightmatrix(moms, weights_method="hac", wargs={"maxlag": 2})
    assert_allclose(w, w.T)


@pytest.mark.parametrize("kernel", [None, "bartlett", "uniform"])
def test_calc_weightmatrix_hac(kernel):
    mod = IVGMM(endog, exog, instrument)
    moms = mod.momcond(OLS(endog, exog).fit().params)
    nobs = moms.shape[0]
    with pytest.raises(ValueError, match="hac requires maxlag"):
        mod.calc_weightmatrix(moms, weights_method="hac")

    wargs = {"maxlag": 2, "centered": False}
    # a kernel is a function of maxlag that returns the weights of lags 0 to
    # maxlag
    if kernel == "bartlett":
        wargs["kernel"] = lambda nlags: 1 - np.arange(nlags + 1) / (nlags + 1)
    elif kernel == "uniform":
        wargs["kernel"] = lambda nlags: np.ones(nlags + 1)
    wargs_orig = wargs.copy()
    w = mod.calc_weightmatrix(moms, weights_method="hac", wargs=wargs)
    assert_equal(wargs, wargs_orig)

    # Newey-West with the Bartlett kernel by default
    expected = moms.T @ moms / nobs
    for lag in (1, 2):
        cov_lag = moms[lag:].T @ moms[:-lag] / nobs
        weight = 1.0 if kernel == "uniform" else 1 - lag / 3
        expected += weight * (cov_lag + cov_lag.T)
    assert_allclose(w, expected, rtol=1e-10)


def test_fit_hac_requires_maxlag():
    mod = IVGMM(endog, exog, instrument)
    with pytest.raises(ValueError, match="hac requires maxlag"):
        mod.fit(maxiter=2, weights_method="hac", optim_args={"disp": 0})


def test_calc_weightmatrix_invalid_method_raises():
    mod, res = _linear_ivgmm_fit()
    moms = mod.momcond(res.params)
    with pytest.raises(ValueError, match="weight method not available"):
        mod.calc_weightmatrix(moms, weights_method="bogus")


@pytest.mark.parametrize("centered", [True, False])
def test_calc_weightmatrix_flatkernel(centered):
    # truncated kernel: the sum of the autocovariances of the moment
    # conditions up to maxlag, each lag with its transpose
    mod = IVGMM(endog, exog, instrument)
    moms = mod.momcond(OLS(endog, exog).fit().params)
    nobs = moms.shape[0]
    wargs = {"maxlag": 2, "centered": centered}
    w = mod.calc_weightmatrix(moms, weights_method="flatkernel", wargs=wargs)

    moms_ = moms - moms.mean(0) if centered else moms
    expected = moms_.T @ moms_ / nobs
    for lag in (1, 2):
        cov_lag = sum(np.outer(moms_[t], moms_[t - lag]) for t in range(lag, nobs))
        expected += (cov_lag + cov_lag.T) / (nobs - lag)
    assert_allclose(w, expected, rtol=1e-10)
    assert_allclose(w, w.T, rtol=1e-13)
