"""
Created on Wed May 16 22:21:26 2018

Author: Josef Perktold
License: BSD-3
"""

import numpy as np
from numpy.testing import assert_allclose, assert_equal
import pytest

import statsmodels.base._penalties as smpen
from statsmodels.tools.numdiff import approx_fprime, approx_hess


class CheckPenalty:

    def test_symmetry(self):
        pen = self.pen
        x = self.params

        p = np.array([pen.func(np.atleast_1d(xi)) for xi in x])
        assert_allclose(p, p[::-1], rtol=1e-10)
        # func(0) should be 0
        assert_allclose(pen.func(0 * np.atleast_1d(x[0])), 0, rtol=1e-10)

    def test_derivatives(self):
        pen = self.pen
        x = self.params

        ps = np.array([pen.deriv(np.atleast_1d(xi)) for xi in x])
        psn = np.array([approx_fprime(np.atleast_1d(xi), pen.func) for xi in x])
        assert_allclose(ps, psn, rtol=1e-7, atol=1e-8)

        ph = np.array([pen.deriv2(np.atleast_1d(xi)) for xi in x])
        phn = np.array([approx_hess(np.atleast_1d(xi), pen.func) for xi in x])
        if ph.ndim == 2:
            # SmoothedSCAD returns only diagonal if hessian if independent
            # TODO should ww allow this also in L@?
            ph = np.array([np.diag(phi) for phi in ph])
        assert_allclose(ph, phn, rtol=1e-7, atol=1e-8)


class TestL2Constraints0(CheckPenalty):

    @classmethod
    def setup_class(cls):
        x0 = np.linspace(-0.2, 0.2, 11)
        cls.params = np.column_stack((x0, x0))
        cls.pen = smpen.L2ConstraintsPenalty()

    def test_equivalence(self):
        # compare plain penalty with included weights or restriction
        pen = self.pen
        x = self.params
        k = x.shape[1]

        pen2 = smpen.L2ConstraintsPenalty(weights=np.ones(k))
        pen3 = smpen.L2ConstraintsPenalty(restriction=np.eye(k))
        f = pen.func(x.T)
        d = pen.deriv(x.T)
        d2 = np.array([pen.deriv2(np.atleast_1d(xi)) for xi in x])
        for pen_ in [pen2, pen3]:
            assert_allclose(pen_.func(x.T), f, rtol=1e-7, atol=1e-8)
            assert_allclose(pen_.deriv(x.T), d, rtol=1e-7, atol=1e-8)
            d2_ = np.array([pen.deriv2(np.atleast_1d(xi)) for xi in x])
            assert_allclose(d2_, d2, rtol=1e-10, atol=1e-8)


class TestL2Constraints1(CheckPenalty):

    @classmethod
    def setup_class(cls):
        x0 = np.linspace(-0.2, 0.2, 11)
        cls.params = np.column_stack((x0, x0))
        cls.pen = smpen.L2ConstraintsPenalty(restriction=[[1, 0], [1, 1]])

    def test_values(self):
        pen = self.pen
        x = self.params
        r = pen.restriction
        f = (r.dot(x.T) ** 2).sum(0)
        assert_allclose(pen.func(x.T), f, rtol=1e-7, atol=1e-8)


class TestL2ConstraintsWeights(CheckPenalty):
    # one weight for each row of a square restriction

    @classmethod
    def setup_class(cls):
        x0 = np.linspace(-0.2, 0.2, 11)
        cls.params = np.column_stack((x0, -0.5 * x0))
        cls.pen = smpen.L2ConstraintsPenalty(
            weights=[1.0, 2.0], restriction=[[1, 0], [1, 1]]
        )


class TestL2ConstraintsWeightsNonSquare(CheckPenalty):

    @classmethod
    def setup_class(cls):
        x0 = np.linspace(-0.2, 0.2, 11)
        cls.params = np.column_stack((x0, -0.5 * x0, 0.3 * x0))
        cls.pen = smpen.L2ConstraintsPenalty(
            weights=[1.0, 2.0], restriction=[[1, -1, 0], [0, 1, -1]]
        )


class TestSmoothedSCAD(CheckPenalty):

    @classmethod
    def setup_class(cls):
        x0 = np.linspace(-0.2, 0.2, 11)
        cls.params = np.column_stack((x0, x0))
        cls.pen = smpen.SCADSmoothed(tau=0.05, c0=0.05)


class TestSmoothedSCADRestriction:
    # the penalty with a restriction matrix R is the penalty of R params

    @classmethod
    def setup_class(cls):
        cls.restriction = np.array([[1.0, -1.0, 0.0], [0.0, 1.0, -1.0]])
        cls.weights = 2.0
        cls.pen = smpen.SCADSmoothed(
            0.1, c0=0.01, weights=cls.weights, restriction=cls.restriction
        )
        cls.pen_r = smpen.SCADSmoothed(0.1, c0=0.01, weights=cls.weights)
        # R params is in the quadratic segment below c0, between tau and
        # c * tau, and above c * tau
        cls.params = [
            np.array([0.405, 0.4, 0.2]),
            np.array([-0.3, 0.1, 0.105]),
            np.array([0.6, 0.1, -0.05]),
        ]

    def test_func(self):
        for x in self.params:
            expected = self.pen_r.func(self.restriction @ x)
            assert_allclose(self.pen.func(x), expected, rtol=1e-12)

    def test_derivatives(self):
        for x in self.params:
            assert_allclose(
                self.pen.deriv(x),
                approx_fprime(x, self.pen.func, centered=True),
                rtol=1e-7,
            )
            deriv2 = self.pen.deriv2(x)
            assert_equal(deriv2.shape, (3, 3))
            assert_allclose(deriv2, approx_hess(x, self.pen.func), rtol=1e-4)

    def test_c0_larger_than_tau(self):
        with pytest.raises(ValueError, match="c0 cannot be larger than tau"):
            smpen.SCADSmoothed(0.1, c0=0.11)


@pytest.mark.parametrize("weights", [2.0, "array"])
@pytest.mark.parametrize(
    "restriction",
    [[[1.0, -1.0, 0.0], [0.0, 1.0, -1.0]], [[1.0, 0.0], [1.0, 1.0]]],
)
def test_smoothed_scad_restriction_weights(weights, restriction):
    # deriv must apply per-row weights before mapping back with R.T
    restriction = np.array(restriction)
    k_r, k = restriction.shape
    if weights == "array":
        weights = np.arange(1.0, k_r + 1)
    pen = smpen.SCADSmoothed(
        0.1, c0=0.01, weights=weights, restriction=restriction
    )
    pen_r = smpen.SCADSmoothed(0.1, c0=0.01, weights=weights)
    rng = np.random.default_rng(1234)
    for _ in range(5):
        x = rng.uniform(-0.5, 0.5, size=k)
        rx = restriction @ x
        assert_allclose(pen.func(x), pen_r.func(rx), rtol=1e-12)
        assert_allclose(
            pen.deriv(x), restriction.T @ pen_r.deriv(rx), rtol=1e-12
        )
        # atol: gradient entries can be zero, FD error is about 1e-10
        assert_allclose(
            pen.deriv(x),
            approx_fprime(x, pen.func, centered=True),
            rtol=1e-6,
            atol=1e-10,
        )
        # atol: hessian is exactly zero outside the middle SCAD segment
        assert_allclose(
            pen.deriv2(x),
            restriction.T @ np.diag(pen_r.deriv2(rx)) @ restriction,
            rtol=1e-12,
            atol=1e-14,
        )


def test_l2_univariate():
    weights = np.array([0.5, 1.0, 2.0])
    params = np.array([-0.3, 0.2, 1.5])
    pen = smpen.L2Univariate(weights=weights)
    assert_allclose(pen.func(params), weights * params**2, rtol=1e-14)
    assert_allclose(pen.deriv(params), 2 * weights * params, rtol=1e-14)
    assert_allclose(pen.deriv2(params), 2 * weights, rtol=1e-14)
    assert_allclose(smpen.L2Univariate().func(params), params**2, rtol=1e-14)


def test_none_penalty():
    with pytest.warns(UserWarning, match="keyword arguments"):
        pen = smpen.NonePenalty(alpha=1.0)
    params = np.ones((3, 4))
    assert_equal(pen.func(params), np.zeros(4))
    assert_equal(pen.func(params[:, 0]), 0)
    assert_equal(pen.deriv(params[:, 0]), np.zeros(3))
    assert_equal(pen.deriv2(params[:, 0]), np.zeros(3))


def test_psd():
    # the penalty is -weight * log(det(mat)), its derivative is with
    # respect to the elements of the lower triangle of the symmetric mat
    weight = 0.7
    pen = smpen.PSD(weight)
    mat = np.array([[2.0, 0.5, 0.1], [0.5, 1.0, -0.3], [0.1, -0.3, 1.5]])
    idx = np.tril_indices(3)
    assert_allclose(
        pen.func(mat, np.linalg.inv(mat)),
        -weight * np.log(np.linalg.det(mat)),
        rtol=1e-12,
    )

    def func_tril(tril):
        mat_ = np.zeros((3, 3))
        mat_[idx] = tril
        mat_ = mat_ + np.tril(mat_, -1).T
        return pen.func(mat_, None)

    deriv = pen.deriv(mat, np.linalg.inv(mat))
    assert_allclose(deriv, approx_fprime(mat[idx], func_tril), rtol=1e-6)
    # not positive definite
    mat_nonpd = np.array([[1.0, 2.0], [2.0, 1.0]])
    assert_equal(pen.func(mat_nonpd, np.linalg.inv(mat_nonpd)), np.inf)


def test_psd_cholesky_returns_nan(monkeypatch):
    # Pyodide has no floating point exception flags, so there np.linalg.cholesky
    # returns NaN for a matrix that is not positive definite instead of raising
    monkeypatch.setattr(np.linalg, "cholesky", lambda a: np.full_like(a, np.nan))
    mat_nonpd = np.array([[1.0, 2.0], [2.0, 1.0]])
    assert_equal(smpen.PSD(0.7).func(mat_nonpd, None), np.inf)


class TestPseudoHuber(CheckPenalty):

    @classmethod
    def setup_class(cls):
        x0 = np.linspace(-0.2, 0.2, 11)
        cls.params = np.column_stack((x0, x0))
        cls.pen = smpen.PseudoHuber(0.1)

    def test_backward_compatibility(self):
        wts = [0.5]
        pen = smpen.PseudoHuber(0.1, weights=wts)
        assert_equal(pen.weights, wts)

    def test_deprecated_priority(self):
        weights = [1.0]
        pen = smpen.PseudoHuber(0.1, weights=weights)

        assert_equal(pen.weights, weights)

    def test_weights_assignment(self):
        weights = [1.0, 2.0]
        pen = smpen.PseudoHuber(0.1, weights=weights)
        assert_equal(pen.weights, weights)


class TestL2(CheckPenalty):

    @classmethod
    def setup_class(cls):
        x0 = np.linspace(-0.2, 0.2, 11)
        cls.params = np.column_stack((x0, x0))
        cls.pen = smpen.L2()

    def test_backward_compatibility(self):
        wts = [0.5]
        pen = smpen.L2(weights=wts)
        assert_equal(pen.weights, wts)

    def test_deprecated_priority(self):
        weights = [1.0]
        pen = smpen.L2(weights=weights)
        assert_equal(pen.weights, weights)

    def test_weights_assignment(self):
        weights = [1.0, 2.0]
        pen = smpen.L2(weights=weights)
        assert_equal(pen.weights, weights)


class TestNonePenalty(CheckPenalty):

    @classmethod
    def setup_class(cls):
        x0 = np.linspace(-0.2, 0.2, 11)
        cls.params = np.column_stack((x0, x0))
        cls.pen = smpen.NonePenalty()
