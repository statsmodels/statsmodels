import numpy as np
from numpy.testing import assert_allclose
import pandas as pd
import pytest
from scipy.optimize import minimize

from statsmodels.genmod import families
from statsmodels.genmod.qif import (
    QIF,
    QIFAutoregressive,
    QIFExchangeable,
    QIFIndependence,
)
from statsmodels.iolib.summary import Summary
from statsmodels.tools.numdiff import approx_fprime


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
