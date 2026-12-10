import numpy as np
from numpy.testing import assert_allclose
import pandas as pd
import pytest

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
