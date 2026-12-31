import numpy as np
from numpy.testing import assert_, assert_allclose, assert_equal
import pandas as pd
import pytest

from statsmodels.stats.regularized_covariance import (
    RegularizedInvCovariance,
    _calc_approx_inv_cov,
    _calc_nodewise_row,
    _calc_nodewise_weight,
)

from .results.results_covariance_tools import data as data_cov, results_r


def test_calc_nodewise_row():

    rs = np.random.RandomState(435265)
    X = rs.normal(size=(50, 3))
    ghat = _calc_nodewise_row(X, 0, 0.01)
    assert_equal(ghat.shape, (2,))


def test_calc_nodewise_weight():

    rs = np.random.RandomState(435265)
    X = rs.normal(size=(50, 3))
    ghat = rs.normal(size=2)
    that = _calc_nodewise_weight(X, ghat, 0, 0.01)
    assert_(isinstance(that, float))


def test_calc_approx_inv_cov():

    rs = np.random.RandomState(435265)
    X = rs.normal(size=(50, 3))
    ghat_l = []
    that_l = []
    for i in range(3):
        ghat = _calc_nodewise_row(X, i, 0.01)
        that = _calc_nodewise_weight(X, ghat, i, 0.01)
        ghat_l.append(ghat)
        that_l.append(that)
    theta_hat = _calc_approx_inv_cov(np.array(ghat_l), np.array(that_l))
    assert_equal(theta_hat.shape, (3, 3))


def test_fit_alpha_array():
    # An array alpha has one penalty weight per column. It raised a
    # ValueError because the nodewise weight became an array.
    rng = np.random.default_rng(435266)
    n, p = 200, 4
    X = rng.standard_normal((n, p))
    X[:, 1] += 0.5 * X[:, 0]
    regcov = RegularizedInvCovariance(exog=X)

    # Without penalty, nodewise regression gives the inverse of X'X / n. The
    # tolerance is that of the coordinate descent in fit_regularized.
    regcov.fit(alpha=np.zeros(p))
    assert_allclose(regcov.approx_inv_cov(), np.linalg.inv(X.T @ X / n), rtol=1e-6)

    # the same weight for all columns is the scalar alpha, also as a list
    regcov.fit(alpha=0.1)
    expected = regcov.approx_inv_cov()
    for alpha in (np.full(p, 0.1), [0.1] * p):
        regcov.fit(alpha=alpha)
        assert_allclose(regcov.approx_inv_cov(), expected, rtol=1e-12)

    # A large weight sets the coefficients of the last column to zero in the
    # regressions of the other columns, which are then unpenalized
    # regressions on the first three columns only. The regression of the
    # last column is unpenalized.
    regcov.fit(alpha=np.array([0.0, 0.0, 0.0, 1e3]))
    theta = regcov.approx_inv_cov()
    X3 = X[:, :3]
    assert_allclose(theta[:3, :3], np.linalg.inv(X3.T @ X3 / n), rtol=1e-6)
    assert_equal(theta[:3, 3], 0)
    assert_allclose(theta[3], np.linalg.inv(X.T @ X / n)[3], rtol=1e-6)

    # Distinct weights. Row j holds -gamma_j / tau_j**2 and 1 / tau_j**2,
    # where gamma_j minimizes ||x_j - X_-j g||**2 / (2 n) + sum_k a_k |g_k|,
    # so that X_-j' r / n = a_k sign(gamma_jk) where gamma_jk is not zero
    # and |X_-j' r / n| <= a_k where it is zero (KKT conditions), and
    # tau_j**2 = ||r||**2 / n + sum_k a_k |gamma_jk|, with r the residual.
    alpha = np.array([0.02, 0.05, 0.1, 0.2])
    regcov.fit(alpha=alpha)
    theta = regcov.approx_inv_cov()
    for j in range(p):
        ind = [k for k in range(p) if k != j]
        gamma = -theta[j, ind] / theta[j, j]
        resid = X[:, j] - X[:, ind] @ gamma
        tau2 = resid @ resid / n + np.sum(alpha[ind] * np.abs(gamma))
        assert_allclose(1 / theta[j, j], tau2, rtol=1e-12)
        grad = X[:, ind].T @ resid / n
        nonzero = gamma != 0
        assert nonzero.any()
        # tolerance of the coordinate descent
        assert_allclose(
            grad[nonzero], (alpha[ind] * np.sign(gamma))[nonzero], rtol=1e-5
        )
        assert np.all(np.abs(grad[~nonzero]) <= alpha[ind][~nonzero])

    with pytest.raises(ValueError, match="alpha"):
        regcov.fit(alpha=np.zeros(p + 1))


def test_fit():

    rs = np.random.RandomState(435265)
    X = rs.normal(size=(50, 3))
    inv = np.linalg.inv(np.cov(X.T))
    regcov = RegularizedInvCovariance(exog=X)
    regcov.fit()
    # check that unregularized is what we expect
    diff = np.linalg.norm(regcov.approx_inv_cov() - inv)
    assert_(diff < 0.1)

    # check that regularizing actually does something
    regcov.fit(alpha=0.5)
    assert_(np.sum(regcov.approx_inv_cov() == 0) > np.sum(inv == 0))


@pytest.mark.parametrize("kind", ["DataFrame", "integer labels", "list"])
def test_fit_array_like(kind):
    # exog is converted to an ndarray. A DataFrame raised an
    # InvalidIndexError or a KeyError in fit.
    rng = np.random.default_rng(12345)
    n, p = 200, 3
    X = rng.standard_normal((n, p))
    exog = {
        "DataFrame": pd.DataFrame(X, columns=["a", "b", "c"]),
        "integer labels": pd.DataFrame(X),
        "list": X.tolist(),
    }[kind]
    regcov = RegularizedInvCovariance(exog)
    assert isinstance(regcov.exog, np.ndarray)
    # Without penalty, nodewise regression gives the inverse of X'X / n. The
    # tolerance is that of the coordinate descent in fit_regularized.
    regcov.fit()
    assert_allclose(regcov.approx_inv_cov(), np.linalg.inv(X.T @ X / n), rtol=1e-6)
    expected = RegularizedInvCovariance(X)
    for alpha in (0.1, np.array([0.05, 0.1, 0.2])):
        regcov.fit(alpha=alpha)
        expected.fit(alpha=alpha)
        assert_allclose(regcov.approx_inv_cov(), expected.approx_inv_cov(), rtol=1e-12)


def test_fit_nullable(nullable_dtype):
    rng = np.random.default_rng(12346)
    exog = pd.DataFrame(rng.integers(0, 5, size=(100, 3)).astype(float))
    expected = RegularizedInvCovariance(exog.to_numpy())
    expected.fit(alpha=0.1)
    regcov = RegularizedInvCovariance(exog.astype(nullable_dtype))
    regcov.fit(alpha=0.1)
    assert_allclose(regcov.approx_inv_cov(), expected.approx_inv_cov(), rtol=1e-12)


@pytest.mark.parametrize("alpha, name", [("alpha", "inv"), ("weights", "inv_weights")])
def test_fit_glmnet(alpha, name):
    # R glmnet for each nodewise regression, one penalty or one for each column
    res = results_r["nodewise"]
    exog = data_cov[["y1", "y2", "y3", "x1", "x2"]].to_numpy()
    regcov = RegularizedInvCovariance(exog - exog.mean(0))
    regcov.fit(alpha=res[alpha])
    # rtol: convergence of the coordinate descent, the largest difference is 2e-9
    assert_allclose(regcov.approx_inv_cov(), res[name], rtol=1e-7)
