from pathlib import Path
import warnings

import numpy as np
from numpy.testing import assert_allclose
import pandas as pd
import pytest
from scipy.optimize import minimize

from statsmodels.genmod import families
from statsmodels.genmod.generalized_estimating_equations import GEE
from statsmodels.genmod.generalized_linear_model import GLM
from statsmodels.genmod.qif import (
    QIF,
    QIFAutoregressive,
    QIFExchangeable,
    QIFIndependence,
    QIFResults,
)
from statsmodels.iolib.summary import Summary
from statsmodels.tools.numdiff import approx_fprime
from statsmodels.tools.sm_exceptions import ConvergenceWarning


def _start_params_model():
    rng = np.random.default_rng(5501)
    groups = np.repeat(np.arange(60), 4)
    x = rng.standard_normal((240, 2))
    u = np.repeat(rng.standard_normal(60), 4)
    y = x @ [1.0, -0.5] + u + rng.standard_normal(240)
    return QIF(y, x, groups, cov_struct=QIFExchangeable())


@pytest.mark.parametrize("kind", ["array", "series", "int"])
def test_start_params_not_modified(kind):
    # start_params is not updated in place, and integer starting values are
    # accepted.  The estimate does not depend on the start.
    model = _start_params_model()
    expected = model.fit(gtol=1e-10, tol=1e-12)
    start = {
        "array": np.array([0.5, 0.5]),
        "series": pd.Series([0.5, 0.5]),
        "int": np.array([0, 0]),
    }[kind]
    orig = start.copy()
    result = model.fit(start_params=start, gtol=1e-10, tol=1e-12)
    assert_allclose(start, orig, rtol=1e-15)
    # rtol for the stopping rule
    assert_allclose(result.params, expected.params, rtol=1e-6)


def test_fit_arguments():
    # maxiter is a count, the fit stops at the first gradient norm below
    # gtol, and ddof_scale enters the scale.
    model = _start_params_model()
    with pytest.warns(ConvergenceWarning, match="maxiter=1 iterations"):
        result = model.fit(maxiter=1.0)
    assert len(result.fit_history["qif"]) == 1
    result = model.fit(start_params=np.zeros(2), gtol=1e-3, tol=1e-12)
    gnorm = np.asarray(result.fit_history["gradnorm"])
    assert len(gnorm) > 1
    assert gnorm[-1] < 1e-3
    assert np.all(gnorm[:-1] >= 1e-3)
    result = model.fit(ddof_scale=0)
    resid = model.endog - result.fittedvalues
    assert_allclose(result.scale, np.mean(resid**2), rtol=1e-12)


@pytest.mark.parametrize("stop", ["gtol", "tol", "maxiter"])
def test_fit_converged(stop):
    # The fit converges when the gradient norm is below gtol or the norm of
    # the Newton step is below tol.  Otherwise it stops at maxiter with a
    # ConvergenceWarning.  A threshold of 0 is never reached.
    model = _start_params_model()
    kwds = {
        "gtol": {"gtol": 1e-3, "tol": 0},
        "tol": {"gtol": 0, "tol": 1e-3},
        "maxiter": {"gtol": 0, "tol": 0, "maxiter": 3},
    }[stop]
    if stop == "maxiter":
        with pytest.warns(ConvergenceWarning, match="did not converge"):
            result = model.fit(start_params=np.zeros(2), **kwds)
        assert len(result.fit_history["qif"]) == 3
    else:
        result = model.fit(start_params=np.zeros(2), **kwds)
    assert result.converged is (stop != "maxiter")
    gnorm = np.asarray(result.fit_history["gradnorm"])
    snorm = np.asarray(result.fit_history["stepnorm"])
    if stop == "gtol":
        assert gnorm[-1] < 1e-3 < gnorm[0]
    elif stop == "tol":
        assert len(snorm) == len(gnorm)
        assert snorm[-1] < 1e-3 < snorm[0]


@pytest.mark.parametrize(
    "kwargs, equivalent",
    [
        ({"tol": None}, {}),
        ({"tol": "1e-3"}, {"tol": 1e-3}),
        ({"tol": False}, {"tol": 0}),
        ({"gtol": False}, {"gtol": 0}),
        ({"maxiter": True}, {"maxiter": 1}),
        ({"ddof_scale": False}, {"ddof_scale": 0}),
    ],
    ids=["tol-None", "tol-str", "tol-bool", "gtol-bool", "maxiter-bool", "ddof-bool"],
)
def test_fit_arguments_deprecated(kwargs, equivalent):
    model = _start_params_model()
    (name, value), = kwargs.items()
    with warnings.catch_warnings():
        # the fit with maxiter=1 does not converge
        warnings.simplefilter("ignore", ConvergenceWarning)
        expected = model.fit(**equivalent)
        match = f"Passing {name} of type {type(value).__name__}"
        with pytest.warns(FutureWarning, match=match):
            result = model.fit(**kwargs)
    assert_allclose(result.params, expected.params, rtol=1e-12)
    assert_allclose(result.bse, expected.bse, rtol=1e-12)
    assert len(result.fit_history["qif"]) == len(expected.fit_history["qif"])


def test_fit_invalid_arguments():
    model = _start_params_model()
    with pytest.raises(ValueError, match="maxiter must be at least 1"):
        model.fit(maxiter=0)
    with pytest.raises(ValueError, match="start_params"):
        model.fit(start_params=np.zeros(3))
    with pytest.raises(TypeError, match="tol must be float_like"):
        model.fit(tol="small")


@pytest.mark.parametrize(
    "fam", [families.Gaussian(), families.Poisson(), families.Binomial()]
)
@pytest.mark.parametrize(
    "cov_struct", [QIFIndependence(), QIFExchangeable(), QIFAutoregressive()]
)
def test_qif_numdiff(fam, cov_struct):
    # Test the analytic scores against numeric derivatives

    rs = np.random.RandomState(234234)
    n = 200
    q = 4
    x = rs.normal(size=(n, 3))
    if isinstance(fam, families.Gaussian):
        e = np.kron(rs.normal(size=n // q), np.ones(q))
        e = np.sqrt(0.5) * e + np.sqrt(1 - 0.5**2) * rs.normal(size=n)
        y = x.sum(1) + e
    elif isinstance(fam, families.Poisson):
        y = rs.poisson(5, size=n)
    elif isinstance(fam, families.Binomial):
        y = rs.randint(0, 2, size=n)
    g = np.kron(np.arange(n // q), np.ones(q)).astype(int)

    model = QIF(y, x, groups=g, family=fam, cov_struct=cov_struct)

    for _ in range(5):

        pt = rs.normal(size=3)

        # Check the Jacobian of the vector of estimating equations.
        _, grad, _, _, gn_deriv = model.objective(pt)

        def llf_gn(params):
            return model.objective(params)[3]

        gn_numdiff = approx_fprime(pt, llf_gn, 1e-7)
        assert_allclose(gn_deriv, gn_numdiff, 1e-4)

        # Check the gradient of the QIF
        def llf(params):
            return model.objective(params)[0]

        grad_numdiff = approx_fprime(pt, llf, 1e-7)
        assert_allclose(grad, grad_numdiff, 1e-4)


def _exchangeable_basis(dim):
    return [np.eye(dim), np.ones((dim, dim))]


def _autoregressive_basis(dim):
    corners = np.zeros((dim, dim))
    corners[0, 0] = corners[-1, -1] = 1
    return [np.eye(dim), np.eye(dim, k=1) + np.eye(dim, k=-1), corners]


@pytest.mark.parametrize(
    "cov_struct, basis, sizes, drop",
    [
        (QIFExchangeable, _exchangeable_basis, [4] * 40, 2),
        (QIFAutoregressive, _autoregressive_basis, [4] * 40, 4),
        (QIFAutoregressive, _autoregressive_basis, [3, 4, 5, 6] * 10, 4),
    ],
)
def test_qif_redundant_estimating_equations(cov_struct, basis, sizes, drop):
    # In a linear model with an intercept, the intercept components of the
    # estimating equations X_i' M_k (y_i - X_i b) are linearly dependent:
    # with the exchangeable basis and equal group sizes m the second is m
    # times the first, and with the autoregressive basis the second plus the
    # third is twice the first.  QIF is then the QIF of the estimating
    # equations without the redundant component `drop`.
    rng = np.random.default_rng(9137)
    ngrp = len(sizes)
    groups = np.repeat(np.arange(ngrp), sizes)
    n = len(groups)
    exog = np.column_stack((np.ones(n), rng.standard_normal(n)))
    u = np.repeat(rng.standard_normal(ngrp), sizes)
    endog = exog @ [1.0, 0.5] + u + rng.standard_normal(n)

    def moments(params):
        gi = []
        for g in range(ngrp):
            x = exog[groups == g]
            resid = endog[groups == g] - x @ params
            gi.append(np.concatenate([x.T @ m @ resid for m in basis(len(resid))]))
        return np.delete(np.asarray(gi), drop, axis=1)

    def qif(params):
        gi = moments(params)
        gbar = gi.mean(0)
        return ngrp * gbar @ np.linalg.solve(gi.T @ gi / ngrp, gbar)

    model = QIF(endog, exog, groups, cov_struct=cov_struct())
    start = np.array([0.8, 0.3])
    value, grad = model.objective(start)[:2]
    assert_allclose(value, qif(start), rtol=1e-8)
    # rtol for the finite differences
    assert_allclose(grad, approx_fprime(start, qif, centered=True), rtol=1e-6)

    result = model.fit(gtol=1e-10)
    params = np.asarray(result.params)
    assert_allclose(result.qif, qif(params), rtol=1e-8)
    # A second minimizer of the reduced QIF (rtol for its stopping rule)
    expected = minimize(qif, start, method="BFGS", options={"gtol": 1e-10}).x
    assert_allclose(params, expected, rtol=1e-5)

    # The covariance (G' C^-1 G)^-1 of the reduced estimating equations.  G
    # is constant since the estimating equations are linear.
    gi = moments(params)
    jac = approx_fprime(params, lambda p: moments(p).mean(0), centered=True)
    cmat = gi.T @ gi / ngrp**2
    cov = np.linalg.inv(jac.T @ np.linalg.solve(cmat, jac))
    assert_allclose(result.cov_params(), cov, rtol=1e-6)


def test_qif_too_few_groups():
    # With no more groups than estimating equations (2 * 2 here), the QIF
    # statistic equals the number of groups at every parameter.
    rng = np.random.default_rng(271)
    groups = np.repeat(np.arange(4), 5)
    exog = rng.standard_normal((20, 2))
    endog = np.exp(exog @ [0.2, 0.1]) + rng.standard_normal(20)
    fam = families.Gaussian(families.links.Log())
    model = QIF(endog, exog, groups, family=fam, cov_struct=QIFExchangeable())
    with pytest.raises(ValueError, match="needs more groups than estimating"):
        model.fit()


@pytest.mark.parametrize(
    "fam", [families.Gaussian(), families.Poisson(), families.Binomial()]
)
@pytest.mark.parametrize(
    "cov_struct", [QIFIndependence(), QIFExchangeable(), QIFAutoregressive()]
)
def test_qif_fit(fam, cov_struct):

    rs = np.random.RandomState(234234)

    n = 1000
    q = 4
    params = np.r_[1, -0.5, 0.2]
    x = rs.normal(size=(n, len(params)))
    if isinstance(fam, families.Gaussian):
        e = np.kron(rs.normal(size=n // q), np.ones(q))
        e = np.sqrt(0.5) * e + np.sqrt(1 - 0.5**2) * rs.normal(size=n)
        y = np.dot(x, params) + e
    elif isinstance(fam, families.Poisson):
        lpr = np.dot(x, params)
        mean = np.exp(lpr)
        y = rs.poisson(mean)
    elif isinstance(fam, families.Binomial):
        lpr = np.dot(x, params)
        mean = 1 / (1 + np.exp(-lpr))
        y = (rs.uniform(0, 1, size=n) < mean).astype(int)
    g = np.kron(np.arange(n // q), np.ones(q)).astype(int)

    model = QIF(y, x, groups=g, family=fam, cov_struct=cov_struct)
    rslt = model.fit()

    # Slack comparison to population values
    assert_allclose(rslt.params, params, atol=0.05, rtol=0.05)

    # Smoke test
    _ = rslt.summary()


def _basis(name, dim):
    # The basis matrices of Qu, Lindsay and Li (2000), Section 3
    eye = np.eye(dim)
    if name == "independence":
        return [eye]
    if name == "exchangeable":
        return [eye, np.ones((dim, dim))]
    band = np.eye(dim, k=1) + np.eye(dim, k=-1)
    corners = np.zeros((dim, dim))
    corners[0, 0] = corners[-1, -1] = 1
    return [eye, band, corners]


COV_STRUCTS = {
    "independence": QIFIndependence,
    "exchangeable": QIFExchangeable,
    "autoregressive": QIFAutoregressive,
}

# For each family: the mean and its derivative as functions of the linear
# predictor, and the variance function.
MEAN_VAR = {
    "gaussian": (lambda x: (x, np.ones_like(x)), np.ones_like),
    "poisson": (lambda x: (np.exp(x), np.exp(x)), lambda mu: mu),
    "gaussian_log": (lambda x: (np.exp(x), np.exp(x)), np.ones_like),
}

FAMILIES = {
    "gaussian": families.Gaussian,
    "poisson": families.Poisson,
    "gaussian_log": lambda: families.Gaussian(families.links.Log()),
}


def _qif_data(family, seed=8231):
    # Clusters of three to six observations with a cluster effect.  There is
    # no intercept: with an intercept, a Gaussian model has redundant
    # estimating equations for the exchangeable (equal cluster sizes) and the
    # autoregressive bases.
    rng = np.random.default_rng(seed)
    sizes = np.tile([3, 4, 5, 6], 30)
    groups = np.repeat(np.arange(len(sizes)), sizes)
    n = len(groups)
    exog = rng.standard_normal((n, 2)) + [0.5, 0]
    u = np.repeat(rng.standard_normal(len(sizes)), sizes)
    lpr = exog @ [0.5, -0.3]
    if family == "poisson":
        endog = rng.poisson(np.exp(lpr + 0.3 * u)).astype(np.float64)
    elif family == "gaussian_log":
        endog = np.exp(lpr) + 0.5 * u + 0.5 * rng.standard_normal(n)
    else:
        endog = lpr + u + rng.standard_normal(n)
    return endog, exog, groups


def _qif_moments(endog, exog, groups, family, cov_struct, params):
    # The estimating functions of each cluster, (5) of Qu, Lindsay and Li
    # (2000): D_i' A_i^{-1/2} M_k A_i^{-1/2} (y_i - mu_i) for each basis
    # matrix M_k.
    mean_fn, var_fn = MEAN_VAR[family]
    mu, dmu = mean_fn(exog @ params)
    gi = []
    for g in np.unique(groups):
        ii = np.flatnonzero(groups == g)
        resid = endog[ii] - mu[ii]
        a = 1 / np.sqrt(var_fn(mu[ii]))
        deriv = exog[ii] * dmu[ii, None]
        gi.append(
            np.concatenate(
                [deriv.T @ (a * (m @ (a * resid))) for m in _basis(cov_struct, len(ii))]
            )
        )
    return np.asarray(gi)


def _qif_statistic(gi):
    ngrp = gi.shape[0]
    gbar = gi.mean(0)
    cn = gi.T @ gi / ngrp
    return ngrp * gbar @ np.linalg.solve(cn, gbar)


@pytest.mark.parametrize(
    "cov_struct", ["independence", "exchangeable", "autoregressive"]
)
def test_qif_basis(cov_struct):
    cs = COV_STRUCTS[cov_struct]()
    for dim in [3, 5]:
        expected = _basis(cov_struct, dim)
        assert cs.num_terms == len(expected)
        for term, mat in enumerate(expected):
            assert_allclose(cs.mat(dim, term), mat)
        assert cs.mat(dim, cs.num_terms) is None


def test_qif_autoregressive_small_groups():
    cs = QIFAutoregressive()
    with pytest.raises(ValueError, match="at least 3"):
        cs.mat(2, 0)
    endog, exog, groups = _qif_data("gaussian")
    groups = groups.copy()
    groups[:2] = -1  # a cluster of size 2
    model = QIF(endog, exog, groups, cov_struct=cs)
    with pytest.raises(ValueError, match="at least 3"):
        model.fit()


@pytest.mark.parametrize("family", ["gaussian", "poisson"])
@pytest.mark.parametrize("cov_struct", ["exchangeable", "autoregressive"])
def test_qif_results(family, cov_struct):
    # The QIF statistic, its AIC and BIC, the standard errors and the fitted
    # values at the estimate, from the estimating functions of each cluster.
    endog, exog, groups = _qif_data(family)
    model = QIF(
        endog,
        exog,
        groups,
        family=FAMILIES[family](),
        cov_struct=COV_STRUCTS[cov_struct](),
    )
    result = model.fit()
    params = np.asarray(result.params)

    def moments(p):
        return _qif_moments(endog, exog, groups, family, cov_struct, p)

    gi = moments(params)
    qif = _qif_statistic(gi)
    assert_allclose(result.qif, qif, rtol=1e-8)
    nparams = exog.shape[1]
    assert_allclose(result.aic, qif + 2 * nparams, rtol=1e-8)
    # The BIC penalty is the log of the number of subjects (clusters), the
    # sample size of the QIF statistic: Song, Jiang, Park and Qu (2009),
    # Statistics in Medicine 28, Sections 2.1 and 2.4.
    ngroups = len(np.unique(groups))
    assert ngroups < len(endog)
    assert_allclose(result.bic, qif + np.log(ngroups) * nparams, rtol=1e-8)

    # The covariance of the estimate is (G' C^-1 G)^-1, with G the Jacobian
    # of the mean estimating function, here by central differences, and C
    # the covariance of the mean estimating function.
    jac = approx_fprime(params, lambda p: moments(p).mean(0), centered=True)
    cmat = gi.T @ gi / gi.shape[0] ** 2
    cov = np.linalg.inv(jac.T @ np.linalg.solve(cmat, jac))
    # rtol for the finite difference Jacobian
    assert_allclose(result.cov_params(), cov, rtol=1e-6)
    assert_allclose(result.bse, np.sqrt(np.diag(cov)), rtol=1e-6)

    fitted = MEAN_VAR[family][0](exog @ params)[0]
    assert_allclose(result.fittedvalues, fitted, rtol=1e-12)


def _score_hessian(family, endog, exog, params):
    # Score and Hessian (observed information) of the quasi-likelihood with
    # unit scale, for each observation and summed.
    lpr = exog @ params
    if family == "gaussian":
        w, h = endog - lpr, -np.ones_like(lpr)
    elif family == "poisson":
        mu = np.exp(lpr)
        w, h = endog - mu, -mu
    else:
        mu = np.exp(lpr)
        w, h = mu * (endog - mu), mu * (endog - 2 * mu)
    return exog * w[:, None], (exog * h[:, None]).T @ exog


@pytest.mark.parametrize("family", ["gaussian", "poisson", "gaussian_log"])
def test_qif_independence(family):
    # With the independence basis, QIF solves the GLM score equations.  The
    # covariance is the sandwich H^-1 S H^-1, with H the observed Hessian and
    # S the sum of the outer products of the cluster scores.
    endog, exog, groups = _qif_data(family)
    fam = FAMILIES[family]()
    model = QIF(endog, exog, groups, family=fam)
    assert isinstance(model.cov_struct, QIFIndependence)
    result = model.fit(gtol=1e-10)
    glm_result = GLM(endog, exog, family=fam).fit(tol=1e-12)
    # rtol for the stopping rules of both fits
    assert_allclose(result.params, glm_result.params, rtol=1e-7)

    params = np.asarray(result.params)
    score_obs, hess = _score_hessian(family, endog, exog, params)
    scores = np.asarray([score_obs[groups == g].sum(0) for g in np.unique(groups)])
    hinv = np.linalg.inv(hess)
    cov = hinv @ (scores.T @ scores) @ hinv
    assert_allclose(result.cov_params(), cov, rtol=1e-8)
    assert_allclose(result.qif, 0, atol=1e-12)  # just identified

    with pytest.raises(ValueError, match="AIC not available"):
        _ = result.aic
    with pytest.raises(ValueError, match="BIC not available"):
        _ = result.bic


def test_qif_invalid_arguments():
    endog, exog, groups = _qif_data("gaussian")
    with pytest.raises(ValueError, match="family"):
        QIF(endog, exog, groups, family=families.Gaussian)
    with pytest.raises(ValueError, match="QIFCovariance"):
        QIF(endog, exog, groups, cov_struct="exchangeable")
    with pytest.raises(ValueError, match="same length"):
        QIF(endog, exog, groups[1:])


@pytest.mark.parametrize("family", ["gaussian", "poisson"])
def test_qif_ddof_scale(family):
    # The scale is the mean squared residual with ddof_scale degrees of
    # freedom (fixed at 1 for Poisson); the covariance does not depend on it.
    endog, exog, groups = _qif_data(family)
    fam = FAMILIES[family]()
    cs = QIFExchangeable()
    result1 = QIF(endog, exog, groups, family=fam, cov_struct=cs).fit()
    result2 = QIF(endog, exog, groups, family=fam, cov_struct=cs).fit(ddof_scale=0)
    assert_allclose(result2.params, result1.params, rtol=1e-12)
    assert_allclose(result2.bse, result1.bse, rtol=1e-12)
    ssr = np.sum((endog - result1.fittedvalues) ** 2)
    n = len(endog)
    if family == "gaussian":
        assert_allclose(result1.scale, ssr / (n - exog.shape[1]), rtol=1e-12)
        assert_allclose(result2.scale, ssr / n, rtol=1e-12)
    else:
        assert_allclose([result1.scale, result2.scale], [1.0, 1.0], rtol=1e-15)


@pytest.mark.parametrize("family", ["binomial", "poisson", "negative_binomial"])
def test_qif_scale_fixed(family):
    # The dispersion of these families is fixed: the scale is 1, as in GLM
    # and GEE, before and after the fit.  The negative binomial scale was
    # estimated.
    rng = np.random.default_rng(2718)
    sizes = np.tile([3, 4, 5, 6], 30)
    groups = np.repeat(np.arange(len(sizes)), sizes)
    n = len(groups)
    exog = np.column_stack((np.ones(n), rng.standard_normal(n)))
    u = np.repeat(rng.standard_normal(len(sizes)), sizes)
    lpr = exog @ [0.5, 0.4] + 0.3 * u
    if family == "binomial":
        fam = families.Binomial()
        endog = (rng.random(n) < 1 / (1 + np.exp(-lpr))).astype(np.float64)
    elif family == "poisson":
        fam = families.Poisson()
        endog = rng.poisson(np.exp(lpr)).astype(np.float64)
    else:
        # gamma-Poisson mixture, variance mu + 0.5 * mu**2
        fam = families.NegativeBinomial(alpha=0.5)
        endog = rng.poisson(rng.gamma(2.0, np.exp(lpr) / 2.0)).astype(np.float64)
    model = QIF(endog, exog, groups, family=fam, cov_struct=QIFExchangeable())
    scale0 = model.estimate_scale([0.5, 0.4])
    result = model.fit()
    glm_scale = GLM(endog, exog, family=fam).fit().scale
    gee_scale = GEE(endog, exog, groups, family=fam).fit().scale
    assert_allclose([glm_scale, gee_scale], [1.0, 1.0], rtol=1e-15)
    assert_allclose([scale0, result.scale], [glm_scale, gee_scale], rtol=1e-15)


@pytest.mark.parametrize("family", ["gamma", "inverse_gaussian"])
def test_qif_scale_pearson(family):
    # The scale is the mean squared Pearson residual, (y - mu) / mu for the
    # gamma and (y - mu) / mu**1.5 for the inverse Gaussian family, with
    # ddof_scale degrees of freedom, as the scale of a GLM.  estimate_scale
    # uses the number of columns of exog before the model is fit.
    rng = np.random.default_rng(3141)
    sizes = np.tile([3, 4, 5, 6], 30)
    groups = np.repeat(np.arange(len(sizes)), sizes)
    n = len(groups)
    exog = np.column_stack((np.ones(n), rng.standard_normal(n)))
    u = np.repeat(rng.standard_normal(len(sizes)), sizes)
    mean = np.exp(exog @ [1.0, 0.3] + 0.2 * u)
    if family == "gamma":
        fam = families.Gamma(families.links.Log())
        endog = rng.gamma(4.0, mean / 4.0)
        power = 2
    else:
        fam = families.InverseGaussian(families.links.Log())
        endog = rng.wald(mean, 8.0)
        power = 3
    model = QIF(endog, exog, groups, family=fam, cov_struct=QIFExchangeable())
    scale0 = model.estimate_scale([1.0, 0.3])
    result = model.fit()
    result0 = QIF(endog, exog, groups, family=fam).fit(ddof_scale=0)

    for params, ddof, scale in [
        ([1.0, 0.3], 2, scale0),
        (result.params, 2, result.scale),
        (result0.params, 0, result0.scale),
    ]:
        mu = np.exp(exog @ np.asarray(params))
        chi2 = np.sum((endog - mu) ** 2 / mu**power)
        assert_allclose(scale, chi2 / (n - ddof), rtol=1e-12)
        glm = GLM(endog, exog, family=fam)
        assert_allclose(scale * (n - ddof) / (n - 2), glm.estimate_scale(mu), rtol=1e-12)


def test_qif_start_params():
    endog, exog, groups = _qif_data("gaussian")
    cs = QIFExchangeable()
    result = QIF(endog, exog, groups, cov_struct=cs).fit()

    # The default start is the GLM estimate
    start = GLM(endog, exog).fit().params
    result1 = QIF(endog, exog, groups, cov_struct=cs).fit(start_params=start.copy())
    assert_allclose(result1.params, result.params, rtol=1e-12)
    assert_allclose(result1.bse, result.bse, rtol=1e-12)

    # Another start converges to the same minimum (rtol for gtol)
    result2 = QIF(endog, exog, groups, cov_struct=cs).fit(
        start_params=np.zeros(2), gtol=1e-10
    )
    assert_allclose(result2.params, result.params, rtol=1e-5)

    # With one iteration, the estimate is one Newton step with the
    # approximate Hessian 2 G' C^-1 G from the start.
    start = np.array([0.4, -0.2])

    def moments(p):
        return _qif_moments(endog, exog, groups, "gaussian", "exchangeable", p)

    gi = moments(start)
    cmat = gi.T @ gi / gi.shape[0] ** 2
    jac = approx_fprime(start, lambda p: moments(p).mean(0), centered=True)
    grad = approx_fprime(start, lambda p: _qif_statistic(moments(p)), centered=True)
    step = np.linalg.solve(2 * jac.T @ np.linalg.solve(cmat, jac), grad)
    with pytest.warns(ConvergenceWarning, match="did not converge"):
        result3 = QIF(endog, exog, groups, cov_struct=cs).fit(
            start_params=start.copy(), maxiter=1
        )
    assert len(result3.fit_history["qif"]) == 1
    assert result3.converged is False
    # rtol for the finite differences
    assert_allclose(result3.params, start - step, rtol=1e-6)


def test_summary_after_remove_data():
    # summary() must still work after remove_data() has been called
    rs = np.random.RandomState(234234)
    n = 200
    q = 4
    params = np.r_[1, -0.5, 0.2]
    x = rs.normal(size=(n, len(params)))
    e = np.kron(rs.normal(size=n // q), np.ones(q))
    e = np.sqrt(0.5) * e + np.sqrt(1 - 0.5**2) * rs.normal(size=n)
    y = np.dot(x, params) + e
    g = np.kron(np.arange(n // q), np.ones(q)).astype(int)

    model = QIF(y, x, groups=g, family=families.Gaussian(), cov_struct=QIFIndependence())
    res = model.fit()

    assert isinstance(res.summary(), Summary)
    res.remove_data()
    assert isinstance(res.summary(), Summary)


@pytest.mark.parametrize("formula", [False, True])
def test_missing_drop(formula):
    # The rows with a missing value are dropped, also from groups, and the
    # fit equals the fit of the complete rows.
    rng = np.random.default_rng(3131)
    sizes = np.tile([3, 4, 5], 15)
    groups = np.repeat(np.arange(len(sizes)), sizes)
    n = len(groups)
    x = rng.standard_normal((n, 2))
    u = np.repeat(rng.standard_normal(len(sizes)), sizes)
    y = x @ [0.5, -0.3] + u + rng.standard_normal(n)
    y[[2, 10, 30]] = np.nan
    x[17, 1] = np.nan
    complete = np.isfinite(y) & np.isfinite(x).all(1)
    cs = QIFExchangeable()
    expected = QIF(y[complete], x[complete], groups[complete], cov_struct=cs).fit()
    if formula:
        df = pd.DataFrame({"y": y, "x1": x[:, 0], "x2": x[:, 1], "g": groups})
        model = QIF.from_formula("y ~ 0 + x1 + x2", groups="g", data=df, cov_struct=cs)
    else:
        model = QIF(y, x, groups, cov_struct=cs, missing="drop")
    result = model.fit()
    assert model.nobs == complete.sum()
    assert_allclose(result.params, expected.params, rtol=1e-10)
    assert_allclose(result.bse, expected.bse, rtol=1e-10)
    assert_allclose(result.qif, expected.qif, rtol=1e-10)


@pytest.mark.parametrize(
    "cov_struct", [QIFIndependence(), QIFExchangeable(), QIFAutoregressive()]
)
def test_formula(cov_struct):

    rs = np.random.RandomState(3423)

    y = rs.normal(size=100)
    x = rs.normal(size=(100, 2))
    groups = np.kron(np.arange(25), np.ones(4))

    model1 = QIF(y, x, groups=groups, cov_struct=cov_struct)
    result1 = model1.fit()

    df = pd.DataFrame({"y": y, "x1": x[:, 0], "x2": x[:, 1], "groups": groups})

    model2 = QIF.from_formula(
        "y ~ 0 + x1 + x2", groups="groups", cov_struct=cov_struct, data=df
    )
    result2 = model2.fit()

    assert_allclose(result1.params, result2.params)
    assert_allclose(result1.bse, result2.bse)

    if not isinstance(cov_struct, QIFIndependence):
        _ = result2.bic
        _ = result2.aic


def test_formula_groups_array():
    # groups can be given as an array instead of a column name
    endog, exog, groups = _qif_data("gaussian")
    df = pd.DataFrame({"y": endog, "x1": exog[:, 0], "x2": exog[:, 1], "g": groups})
    cs = QIFExchangeable()
    result1 = QIF.from_formula("y ~ 0 + x1 + x2", groups="g", data=df, cov_struct=cs)
    result1 = result1.fit()
    result2 = QIF.from_formula("y ~ 0 + x1 + x2", groups=groups, data=df, cov_struct=cs)
    result2 = result2.fit()
    assert_allclose(result2.params, result1.params, rtol=1e-12)
    assert_allclose(result2.bse, result1.bse, rtol=1e-12)
    assert list(result2.params.index) == ["x1", "x2"]


@pytest.mark.parametrize("names", [False, True])
def test_summary_names(names):
    endog, exog, groups = _qif_data("gaussian")
    result = QIF(endog, exog, groups, cov_struct=QIFExchangeable()).fit()
    if names:
        kwds = {"yname": "outcome", "xname": ["a", "b"], "title": "My QIF"}
    else:
        kwds = {}
    smry = result.summary(**kwds)
    title = kwds.get("title", "QIF Regression Results")
    assert smry.tables[0].title == title
    text = smry.as_text()
    assert kwds.get("yname", "y") in str(smry.tables[0])
    for name in kwds.get("xname", ["x1", "x2"]):
        assert name in str(smry.tables[1])
    assert "QIFExchangeable" in text
    assert f"{result.scale:.3f}" in text


def test_formula_environment():
    """Test that QIF uses the right environment for formulas."""

    rng = np.random.default_rng(3423)

    x1 = rng.normal(size=100)
    y = x1 + rng.normal(size=100)
    groups = np.kron(np.arange(25), np.ones(4))

    def times_two(x):
        return 2 * x

    cov_struct = QIFIndependence()

    result_direct = QIF(
        y, times_two(x1).reshape(-1, 1), groups=groups, cov_struct=cov_struct
    ).fit()

    df = pd.DataFrame({"y": y, "x1": x1, "groups": groups})

    result_formula = QIF.from_formula(
        "y ~ 0 + times_two(x1)", groups="groups", cov_struct=cov_struct, data=df
    ).fit()

    assert_allclose(result_direct.params, result_formula.params)
    assert_allclose(result_direct.bse, result_formula.bse)


def test_scale_is_python_float():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(40, 2))
    res = QIF(rng.normal(size=40), x, groups=np.repeat(np.arange(10), 4)).fit()
    assert type(res.scale) is float


def _load_r_reference():
    path = Path(__file__).parent / "results" / "qif_r_reference.csv"
    ref = pd.read_csv(path)
    cases = {}
    for (case, stat), values in ref.groupby(["case", "stat"], sort=False)["value"]:
        cases.setdefault(case, {})[stat] = values.to_numpy()
    return cases


_R_REF = _load_r_reference()


def _r_model(case):
    # the data of results/generate_results_qif.R
    _, name, fam = case.split("/")
    path = Path(__file__).parent / "results"
    first = pd.read_csv(path / "gee_fg_mbn.csv").query("id <= 12")
    second = pd.read_csv(path / "gee_small_sample.csv")
    second = second[second.groupby("id")["id"].transform("size") > 2]
    second = second.assign(id=second["id"] + 100)
    data = pd.concat((first, second))
    exog = np.column_stack((np.ones(len(data)), data["x1"], data["x2"]))
    family = {
        "gauss": families.Gaussian(),
        "pois": families.Poisson(),
        "bin": families.Binomial(),
    }[fam]
    cov = {
        "independence": QIFIndependence,
        "exchangeable": QIFExchangeable,
        "autoregressive": QIFAutoregressive,
    }[name]
    return QIF(
        data[f"y_{fam}"].to_numpy(float),
        exog,
        data["id"].to_numpy(),
        family=family,
        cov_struct=cov(),
    )


@pytest.mark.parametrize("case", [case for case in _R_REF if case.startswith("gmm")])
def test_r_gmm(case):
    # Continuously updated GMM of the R package gmm, whose objective function
    # is the QIF.
    ref = _R_REF[case]
    res = _r_model(case).fit(maxiter=500, tol=1e-10, gtol=1e-8)
    assert_allclose(res.qif, ref["statistic"][0], rtol=1e-10)
    # the optimizer of gmm uses numerical derivatives
    assert_allclose(res.params, ref["params"], rtol=1e-6)
    assert_allclose(res.bse, ref["bse"], rtol=1e-6)


@pytest.mark.parametrize("case", [case for case in _R_REF if case.startswith("qif")])
def test_r_qif(case):
    # The R package qif. With more than one basis matrix it leaves out the
    # derivative of the covariance of the estimating equations, so that its
    # estimates do not minimize the QIF. The statistic is compared at its
    # estimates.
    ref = _R_REF[case]
    _, name, fam = case.split("/")
    mod = _r_model(case)
    qif, _, cmat, _, gn_deriv = mod.objective(ref["params"])
    stat = ref["statistic"]
    if name == "independence":
        res = mod.fit(tol=1e-12, gtol=1e-10)
        assert_allclose(res.params, ref["params"], rtol=1e-8)
        assert_allclose(res.bse, ref["bse"], rtol=1e-8)
        assert_allclose(qif, 0, atol=1e-12)
        return
    assert_allclose(qif, stat[0], rtol=1e-10)
    assert mod.fit().qif < qif
    res = QIFResults(mod, ref["params"], np.eye(3), 1.0)
    assert_allclose([res.aic, res.bic], stat[3:], rtol=1e-10)
    if fam == "gauss":
        # otherwise qif uses the expected derivative of the equations
        cov = np.linalg.inv(gn_deriv.T @ np.linalg.solve(cmat, gn_deriv))
        assert_allclose(np.sqrt(np.diag(cov)), ref["bse"], rtol=1e-8)
