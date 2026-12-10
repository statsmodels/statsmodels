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


def test_fit_invalid_arguments():
    model = _start_params_model()
    with pytest.raises(ValueError, match="maxiter must be at least 1"):
        model.fit(maxiter=0)
    with pytest.raises(ValueError, match="start_params"):
        model.fit(start_params=np.zeros(3))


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
