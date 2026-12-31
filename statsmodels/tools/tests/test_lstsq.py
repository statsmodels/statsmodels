from statsmodels.compat.numpy import np_matrix_rank

import numpy as np
from numpy.testing import assert_allclose
import pandas as pd
import pytest

from statsmodels.tools._lstsq import (
    QRSVD,
    ScaledLstsq,
    column_scaled_rank,
    default_rcond,
    numerical_rank,
)

EPS = np.finfo(float).eps


@pytest.fixture(scope="module")
def full_rank():
    rng = np.random.default_rng(20261108)
    x = rng.standard_normal((200, 5))
    y = x @ np.arange(1.0, 6.0) + rng.standard_normal(200)
    return x, y


def duplicated_constant(nobs, rng):
    x = np.column_stack([np.ones(nobs), rng.standard_normal((nobs, 3))])
    x = np.column_stack([x, x[:, 0]])
    y = x[:, :4] @ np.array([1.0, 2.0, -1.0, 0.5]) + rng.standard_normal(nobs)
    return x, y


def test_default_rcond():
    assert default_rcond(100, 5) == 100 * EPS
    assert default_rcond(3, 5) == 5 * EPS


@pytest.mark.parametrize("shape", [(50, 4), (1000, 6), (4, 4), (3, 6)])
@pytest.mark.parametrize("deficient", [False, True])
def test_numerical_rank_matches_numpy(shape, deficient):
    rng = np.random.default_rng(1234)
    x = rng.standard_normal(shape)
    if deficient:
        x[:, -1] = x[:, 0] + x[:, 1]
    s = np.linalg.svd(x, compute_uv=False)
    assert numerical_rank(s, shape) == np.linalg.matrix_rank(x)


def test_numerical_rank_explicit_rcond_and_empty():
    s = [10.0, 1.0, 1e-3]
    assert numerical_rank(s, (10, 3)) == 3
    assert numerical_rank(s, (10, 3), rcond=1e-2) == 2
    assert numerical_rank([], (0, 0)) == 0
    assert numerical_rank(np.zeros(3), (10, 3)) == 0


def test_qrsvd_full_rank(full_rank):
    x, y = full_rank
    fact = QRSVD(x)
    assert fact.shape == x.shape
    assert fact.rank() == 5
    assert_allclose(fact.singular_values, np.linalg.svd(x, compute_uv=False))
    params = fact.solve(y)
    assert_allclose(params, np.linalg.lstsq(x, y, rcond=None)[0])
    assert_allclose(fact.pinv(), np.linalg.pinv(x), rtol=1e-10, atol=1e-12)
    assert_allclose(fact.cov_unscaled(), np.linalg.inv(x.T @ x))
    # effects are the coordinates of the fitted values in an orthonormal basis
    effects = fact.effects(y)
    assert effects.shape == (5,)
    assert_allclose(effects @ effects, np.sum((x @ params) ** 2))


def test_qrsvd_two_dimensional_data(full_rank):
    x, y = full_rank
    rng = np.random.default_rng(99)
    ys = np.column_stack([y, rng.standard_normal(y.shape[0])])
    fact = QRSVD(x)
    params = fact.solve(ys)
    assert params.shape == (5, 2)
    for j in range(2):
        assert_allclose(params[:, j], fact.solve(ys[:, j]))
    assert fact.effects(ys).shape == (5, 2)


@pytest.mark.parametrize("nobs", [50, 1000, 10000])
def test_qrsvd_rank_deficient(nobs):
    rng = np.random.default_rng(20261108 + nobs)
    x, y = duplicated_constant(nobs, rng)
    fact = QRSVD(x)
    assert fact.rank() == 4
    params = fact.solve(y)
    # the minimum-norm solution splits the constant between its two copies
    assert_allclose(params[0], params[-1])
    assert_allclose(params, np.linalg.lstsq(x, y, rcond=None)[0], atol=1e-8)
    # Moore-Penrose conditions and the covariance as pinv @ pinv.T
    pinv = fact.pinv()
    assert_allclose(x @ pinv @ x, x, atol=1e-9)
    assert_allclose(pinv @ x @ pinv, pinv, atol=1e-9)
    assert_allclose(pinv @ y, params, atol=1e-9)
    assert_allclose(fact.cov_unscaled(), pinv @ pinv.T, atol=1e-10)


def test_qrsvd_more_columns_than_rows():
    rng = np.random.default_rng(5)
    x = rng.standard_normal((3, 6))
    y = rng.standard_normal(3)
    fact = QRSVD(x)
    assert fact.rank() == 3
    params = fact.solve(y)
    assert params.shape == (6,)
    assert_allclose(x @ params, y, atol=1e-12)
    assert_allclose(params, np.linalg.lstsq(x, y, rcond=None)[0])
    assert fact.pinv().shape == (6, 3)
    assert fact.cov_unscaled().shape == (6, 6)


@pytest.mark.parametrize("shape", [(5, 0), (0, 3)])
def test_qrsvd_empty(shape):
    # A matrix without rows or columns has no singular values and rank 0. The
    # pseudoinverse of a matrix of zeros is zero, so the minimum-norm solution
    # and the covariance are zero.
    x = np.empty(shape)
    nobs, ncols = shape
    fact = QRSVD(x)
    assert fact.singular_values.shape == (0,)
    assert fact.rank() == 0
    y = np.ones(nobs)
    params = fact.solve(y)
    assert params.shape == (ncols,)
    assert_allclose(params, np.zeros(ncols))
    pinv = fact.pinv()
    assert pinv.shape == (ncols, nobs)
    assert_allclose(pinv, np.linalg.pinv(x))
    assert_allclose(fact.cov_unscaled(), np.zeros((ncols, ncols)))


def test_qrsvd_explicit_rcond():
    rng = np.random.default_rng(7)
    x = rng.standard_normal((100, 3))
    x[:, 2] *= 1e-4
    fact = QRSVD(x)
    assert fact.rank() == 3
    assert fact.rank(rcond=1e-2) == 2
    y = rng.standard_normal(100)
    # the cutoff has the meaning of the rcond argument of numpy.linalg.lstsq
    assert_allclose(
        fact.solve(y, rcond=1e-2), np.linalg.lstsq(x, y, rcond=1e-2)[0], atol=1e-10
    )
    assert_allclose(fact.pinv(rcond=1e-2), np.linalg.pinv(x, rcond=1e-2), atol=1e-10)


def test_qrsvd_ill_conditioned_covariance():
    # The covariance is computed from the factors, not from x'x. The latter
    # squares the condition number and loses about twice as many digits.
    rng = np.random.default_rng(2)
    nobs, k = 500, 5
    u, _ = np.linalg.qr(rng.standard_normal((nobs, k)))
    v, _ = np.linalg.qr(rng.standard_normal((k, k)))
    sv = np.geomspace(1.0, 1e-6, k)
    x = (u * sv) @ v.T
    expected = (v / sv**2) @ v.T
    cov = QRSVD(x).cov_unscaled()
    assert np.max(np.abs(cov - expected)) / np.max(np.abs(expected)) < 1e-8


@pytest.mark.parametrize(
    "x", [np.ones(5), np.ones((5, 2, 1)), 1.0], ids=["1d", "3d", "scalar"]
)
def test_qrsvd_invalid_input(x):
    with pytest.raises(ValueError, match="x must have"):
        QRSVD(x)


@pytest.mark.parametrize("convert", [lambda x: x.tolist(), pd.DataFrame])
def test_qrsvd_array_like(full_rank, convert):
    x, _ = full_rank
    fact = QRSVD(convert(x))
    assert fact.shape == x.shape
    expected = np.linalg.svd(x, compute_uv=False)
    assert_allclose(fact.singular_values, expected, rtol=1e-10)


@pytest.mark.parametrize("method", ["svd", "qr"])
@pytest.mark.parametrize(
    "shape, deficient",
    [
        ((200, 5), False),
        ((1000, 5), True),
        ((3, 6), False),
        ((5, 0), False),
        ((0, 3), False),
    ],
)
def test_scaled_lstsq_matches_pinv(method, shape, deficient):
    # With columns of similar norm the results are those of numpy
    rng = np.random.default_rng(20261222)
    x = rng.standard_normal(shape)
    if deficient:
        x[:, -1] = x[:, 0] + x[:, 1]
    y = rng.standard_normal(shape[0])
    fact = ScaledLstsq(x, method=method)
    assert fact.shape == shape
    assert fact.rank() == np_matrix_rank(x)
    # atol: the singular value of the deficient design that is zero in exact
    # arithmetic is a rounding error of the order of eps
    assert_allclose(
        fact.singular_values,
        np.linalg.svd(x, compute_uv=False),
        rtol=1e-10,
        atol=1e-12,
    )
    pinv = np.linalg.pinv(x)
    # atol: entries of pinv that are zero in exact arithmetic
    assert_allclose(fact.pinv(), pinv, rtol=1e-10, atol=1e-12)
    assert_allclose(fact.solve(y), pinv @ y, rtol=1e-10, atol=1e-12)
    assert_allclose(fact.cov_unscaled(), pinv @ pinv.T, rtol=1e-10, atol=1e-12)


@pytest.mark.parametrize("method", ["svd", "qr"])
def test_scaled_lstsq_rank_does_not_depend_on_units(method):
    # The singular values of x span about 16 orders of magnitude only because
    # of the units of its columns. QRSVD decides the rank on x itself.
    rng = np.random.default_rng(20261223)
    nobs = 1000
    z = np.column_stack([np.ones(nobs), rng.standard_normal((nobs, 3))])
    units = np.array([1.0, 1e13, 1e-3, 1.0])
    x = z * units
    y = z @ np.arange(1.0, 5.0) + rng.standard_normal(nobs)
    assert QRSVD(x).rank() < 4
    fact = ScaledLstsq(x, method=method)
    assert fact.rank() == 4
    assert_allclose(fact.scale, np.linalg.norm(x, axis=0))
    params = np.linalg.lstsq(z, y, rcond=None)[0]
    assert_allclose(fact.solve(y), params / units, rtol=1e-10)
    cov = np.linalg.inv(z.T @ z)
    assert_allclose(fact.cov_unscaled(), cov / np.outer(units, units), rtol=1e-10)
    # atol: entries of pinv(z) are of the order of 1 / nobs
    assert_allclose(
        fact.pinv() * units[:, None], np.linalg.pinv(z), rtol=1e-8, atol=1e-12
    )


def test_scaled_lstsq_effects():
    # The Q of the QR factorization, and so the effects, do not change when
    # the columns are scaled
    rng = np.random.default_rng(20261224)
    z = np.column_stack([np.ones(500), rng.standard_normal((500, 3))])
    y = z @ np.arange(1.0, 5.0) + rng.standard_normal(500)
    fact = ScaledLstsq(z * [1.0, 1e13, 1e-3, 1.0], method="qr")
    # atol: effects of the order of 1 next to effects of the order of 100
    assert_allclose(fact.effects(y), QRSVD(z).effects(y), rtol=1e-10, atol=1e-10)


@pytest.mark.parametrize("method", ["svd", "qr"])
def test_scaled_lstsq_rank_deficient_min_norm(method):
    # The constant is the sum of the two dummies. The minimum-norm solution of
    # x is known: the group means and the slope are identified and the
    # constant is a third of the sum of the two group means.
    rng = np.random.default_rng(20261225)
    nobs = 1000
    group = rng.integers(0, 2, nobs).astype(float)
    big = 1e13 * rng.uniform(0.1, 2.0, nobs)
    x = np.column_stack([np.ones(nobs), group, 1 - group, big])
    y = 1.0 + 0.5 * group + 3e-13 * big + rng.standard_normal(nobs)
    fact = ScaledLstsq(x, method=method)
    assert fact.rank() == 3
    identified = x[:, 1:]
    scale = np.linalg.norm(identified, axis=0)
    mean1, mean2, slope = np.linalg.lstsq(identified / scale, y, rcond=None)[0] / scale
    const = (mean1 + mean2) / 3
    expected = np.array([const, mean1 - const, mean2 - const, slope])
    assert_allclose(fact.solve(y), expected, rtol=1e-10)
    pinv = fact.pinv()
    assert_allclose(pinv @ y, expected, rtol=1e-10)
    # the covariance is pinv @ pinv.T, compared in the units of scaled x
    pinv_scaled = pinv * fact.scale[:, None]
    assert_allclose(
        fact.cov_unscaled() * np.outer(fact.scale, fact.scale),
        pinv_scaled @ pinv_scaled.T,
        rtol=1e-8,
        atol=1e-12,
    )


def test_column_scaled_rank():
    rng = np.random.default_rng(20261226)
    x = rng.standard_normal((1000, 4)) * [1.0, 1e13, 1e-3, 1.0]
    assert np.linalg.matrix_rank(x) < 4
    assert column_scaled_rank(x) == 4
    # rcond applies to the singular values of the scaled matrix, here about
    # 1 and 7e-4 for two nearly collinear columns in very different units
    z = rng.standard_normal((1000, 2))
    nearly_collinear = np.column_stack([z[:, 0], 1e13 * (z[:, 0] + 1e-3 * z[:, 1])])
    assert column_scaled_rank(nearly_collinear) == 2
    assert column_scaled_rank(nearly_collinear, rcond=1e-2) == 1
    x[:, 3] = x[:, 0] + 2 * x[:, 2]
    assert column_scaled_rank(x) == 3
    assert column_scaled_rank(np.zeros((5, 2))) == 0
    assert column_scaled_rank(np.empty((5, 0))) == 0


@pytest.mark.parametrize("method", ["svd", "qr"])
@pytest.mark.parametrize("deficient", [False, True])
def test_scaled_lstsq_orthonormal_basis(method, deficient):
    rng = np.random.default_rng(20261231)
    x = rng.standard_normal((30, 3))
    if deficient:
        x = np.column_stack([x, x @ [1.0, -2.0, 0.5]])
    x[:, 1] *= 1e6
    lstsq = ScaledLstsq(x, method=method)
    basis, to_coef = lstsq.orthonormal_basis()

    assert basis.shape == (30, 3)
    assert to_coef.shape == (x.shape[1], 3)
    # atol, the off diagonal elements are zero up to rounding
    assert_allclose(basis.T @ basis, np.eye(3), atol=1e-12)
    assert_allclose(to_coef @ basis.T, lstsq.pinv(), rtol=1e-12)
    # atol, elements of the basis can be close to zero
    assert_allclose(x @ to_coef, basis, rtol=1e-7, atol=1e-9)
