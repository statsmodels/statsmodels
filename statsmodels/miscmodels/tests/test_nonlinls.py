"""
Tests for the deprecated NonlinearLS

The reference is scipy.optimize.curve_fit, which minimizes the same sum of
squares with scipy.optimize.leastsq and scales its covariance in the same
way.
"""

import numpy as np
from numpy.testing import assert_allclose
import pytest
from scipy import optimize, stats

from statsmodels.miscmodels.nonlinls import Myfunc, NonlinearLS

DEPRECATION = "NonlinearLS is deprecated"


def expfunc(x, a, b, c):
    return a * np.exp(-b * x) + c


def expfunc_jac(x, a, b, c):
    return np.column_stack([np.exp(-b * x), -a * x * np.exp(-b * x), np.ones_like(x)])


@pytest.fixture
def data():
    rng = np.random.default_rng(20261208)
    x = np.linspace(0, 4, 50)
    y = expfunc(x, 2.5, 1.3, 0.5) + 0.05 * rng.standard_normal(x.shape[0])
    return y, x


@pytest.mark.parametrize("weighted", [False, True])
def test_fit_curve_fit(data, weighted):
    y, x = data
    sigma = 0.05 * (1 + x / 4) if weighted else None
    with pytest.warns(FutureWarning, match=DEPRECATION):
        mod = Myfunc(y, x, sigma=sigma)
    res = mod.fit(nparams=3)
    popt, pcov = optimize.curve_fit(expfunc, x, y, p0=[0.1] * 3, sigma=sigma)
    # both optimize with leastsq from the same starting values
    assert_allclose(res.params, popt, rtol=1e-6)
    assert_allclose(res.fitres.pcov, pcov, rtol=1e-5)
    assert res.df_resid == 47
    assert mod.df_model == 3
    if weighted:
        assert_allclose(mod.weights, 1 / sigma, rtol=1e-15)
    else:
        assert mod.weights is None
        # unscaled covariance of the linearized model, inv(J'J)
        jac = expfunc_jac(x, *res.params)
        assert_allclose(
            res.normalized_cov_params, np.linalg.inv(jac.T @ jac), rtol=1e-8
        )


def test_errors(data):
    y, x = data
    params = np.array([2.4, 1.2, 0.6])
    resid = y - expfunc(x, *params)
    sigma = 0.05 * (1 + x / 4)
    with pytest.warns(FutureWarning, match=DEPRECATION):
        mod = Myfunc(y, x)
    with pytest.warns(FutureWarning, match=DEPRECATION):
        mod_w = Myfunc(y, x, sigma=sigma)

    assert_allclose(mod.predict(params), expfunc(x, *params), rtol=1e-15)
    assert_allclose(mod.geterrors(params), resid, rtol=1e-15)
    assert_allclose(mod.geterrors(params, weights=2.0), 2 * resid, rtol=1e-15)
    assert_allclose(mod_w.geterrors(params), resid / sigma, rtol=1e-14)
    assert_allclose(mod.errorsumsquares(params), resid @ resid, rtol=1e-14)
    wresid = resid / sigma
    assert_allclose(mod_w.errorsumsquares(params), wresid @ wresid, rtol=1e-14)
    # complex step derivative
    assert_allclose(mod.jac_predict(params), expfunc_jac(x, *params), rtol=1e-13)


class MyfuncStart(Myfunc):
    def start_value(self):
        return np.array([1.0, 1.0, 1.0])


def test_start_values(data):
    y, x = data
    popt = optimize.curve_fit(expfunc, x, y, p0=[0.1] * 3)[0]
    with pytest.warns(FutureWarning, match=DEPRECATION):
        mod = Myfunc(y, x)
    assert mod.start_value() is None
    # converges to the same minimum from other starting values
    res = mod.fit(start_value=[1.0, 1.0, 1.0])
    assert_allclose(res.params, popt, rtol=1e-6)
    with pytest.warns(FutureWarning, match=DEPRECATION):
        mod_start = MyfuncStart(y, x)
    res = mod_start.fit()
    assert_allclose(res.params, popt, rtol=1e-6)
    assert_allclose(res.fitres.rawres[0], popt, rtol=1e-6)

    with pytest.raises(ValueError, match="need information about start values"):
        mod.fit()


def test_fit_minimal(data):
    y, x = data
    popt = optimize.curve_fit(expfunc, x, y, p0=[1.0] * 3)[0]
    with pytest.warns(FutureWarning, match=DEPRECATION):
        mod = Myfunc(y, x)
    params, ier = mod.fit_minimal([1.0, 1.0, 1.0])
    assert ier in (1, 2, 3, 4)
    assert_allclose(params, popt, rtol=1e-6)


def test_fit_random(data):
    y, x = data
    popt = optimize.curve_fit(expfunc, x, y, p0=[1.0] * 3)[0]
    with pytest.warns(FutureWarning, match=DEPRECATION):
        mod = Myfunc(y, x)
    starts = np.array(
        [[1.0, 1.0, 1.0], [2.0, 0.5, 0.0], [3.0, 2.0, 1.0], [1.5, 1.5, 0.5]]
    )
    sizes = []

    def rvs_generator(size):
        sizes.append(size)
        return starts

    res = mod.fit_random(ntries=4, rvs_generator=rvs_generator, nparams=3)
    assert sizes == [(4, 3)]
    # fitted parameters, the flag of leastsq and the starting values
    assert res.shape == (4, 7)
    for row, start in zip(res, starts, strict=True):
        params, ier = mod.fit_minimal(start)
        assert_allclose(row[:3], params, rtol=1e-12)
        assert int(row[3]) == ier
        assert ier in (1, 2, 3, 4)
        assert_allclose(row[4:], start, rtol=1e-15)
        # every start converges to the least squares estimate
        assert_allclose(row[:3], popt, rtol=1e-6)


class Linear(NonlinearLS):
    nparams = 2

    def _predict(self, params):
        return params[0] + params[1] * self.exog


def test_fit_random_default(data):
    # default starting values: uniform on (-10, 10) from a new Generator,
    # the global NumPy random state is not used
    y, x = data
    with pytest.warns(FutureWarning, match=DEPRECATION):
        mod = Linear(y, x)
    with pytest.raises(TypeError, match="ntries must be integer_like"):
        mod.fit_random(ntries=2.5)
    with pytest.raises(TypeError, match="nparams must be integer_like"):
        mod.fit_random(nparams=1.5)
    # a float with an integral value is accepted as a count
    res = mod.fit_random(ntries=4.0)
    assert res.shape == (4, 5)
    starts = res[:, 3:]
    assert np.all((starts > -10) & (starts < 10))
    # the model is linear in the parameters, so every start gives OLS; leastsq
    # stops at its default xtol of 1.5e-8, so fits from random starts agree
    # with OLS only to about that, which rtol=1e-8 does not allow
    params_ols = np.polyfit(x, y, 1)[::-1]
    assert_allclose(res[:, :2], np.tile(params_ols, (4, 1)), rtol=1e-6)


def test_exact_fit():
    # as many observations as parameters: no covariance estimate
    x = np.array([0.0, 1.0, 2.0])
    y = expfunc(x, 2.5, 1.3, 0.5)
    with pytest.warns(FutureWarning, match=DEPRECATION):
        mod = Myfunc(y, x)
    res = mod.fit(start_value=[2.0, 1.0, 0.4])
    assert_allclose(res.params, [2.5, 1.3, 0.5], rtol=1e-6)
    assert res.fitres.pcov is None
    assert res.df_resid == 0


def test_fit_failure(data):
    y, x = data
    with pytest.warns(FutureWarning, match=DEPRECATION):
        mod = Myfunc(y, x)
    with pytest.raises(RuntimeError, match="Optimal parameters not found"):
        mod.fit(start_value=[1.0, 1.0, 1.0], maxfev=2)


def test_correlated_errors_raises(data):
    y, x = data
    with pytest.warns(FutureWarning, match=DEPRECATION):
        with pytest.raises(ValueError, match="correlated errors"):
            NonlinearLS(y, x, sigma=np.eye(y.shape[0]))


@pytest.mark.parametrize("weighted", [False, True])
def test_results(data, weighted):
    # predict had the arguments in another order than the other models, so that
    # bse, resid and all that depends on them raised
    y, x = data
    sigma = 0.05 * (1 + x / 4) if weighted else None
    with pytest.warns(FutureWarning, match=DEPRECATION):
        mod = Myfunc(y, x, sigma=sigma)
    res = mod.fit(nparams=3)
    popt, pcov = optimize.curve_fit(expfunc, x, y, p0=[0.1] * 3, sigma=sigma)
    bse = np.sqrt(np.diag(pcov))
    assert_allclose(res.cov_params(), pcov, rtol=1e-5)
    assert_allclose(res.bse, bse, rtol=1e-5)
    assert_allclose(res.tvalues, popt / bse, rtol=1e-5)
    pvalues = 2 * stats.t.sf(np.abs(popt / bse), 47)
    assert_allclose(res.pvalues, pvalues, rtol=1e-3)
    q = stats.t.ppf(0.975, 47)
    expected = np.column_stack([popt - q * bse, popt + q * bse])
    assert_allclose(res.conf_int(), expected, rtol=1e-5)

    fitted = expfunc(x, *res.params)
    assert_allclose(res.fittedvalues, fitted, rtol=1e-14)
    assert_allclose(res.resid, y - fitted, rtol=1e-12)
    wresid = (y - fitted) / (1 if sigma is None else sigma)
    assert_allclose(res.wresid, wresid, rtol=1e-12)
    assert_allclose(res.ssr, wresid @ wresid, rtol=1e-12)
    assert_allclose(res.scale, wresid @ wresid / 47, rtol=1e-12)
    sd = np.sqrt(res.ssr / 50) * (1 if sigma is None else sigma)
    assert_allclose(res.llf, stats.norm.logpdf(y, fitted, sd).sum(), rtol=1e-10)
    assert f"{res.params[0]:.4f}" in str(res.summary())
    assert f"{res.bse[0]:.4f}" in str(res.summary2())
