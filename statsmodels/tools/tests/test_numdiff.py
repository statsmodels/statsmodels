"""
Testing numerical differentiation

Still some problems, with API (args tuple versus *args)
finite difference Hessian has some problems that I did not look at yet

Should Hessian also work per observation, if fun returns 2d

"""

import numpy as np
from numpy.testing import assert_allclose, assert_almost_equal
import pytest

import statsmodels.api as sm
from statsmodels.tools import numdiff
from statsmodels.tools.numdiff import (
    _approx_fprime_cs_scalar,
    _approx_fprime_scalar,
    approx_fprime,
    approx_fprime_cs,
)

DEC3 = 3
DEC4 = 4
DEC5 = 5
DEC6 = 6
DEC8 = 8
DEC13 = 13


def fun(beta, x):
    return np.dot(x, beta).sum(0)


def fun1(beta, y, x):
    xb = np.dot(x, beta)
    return (y - xb) ** 2  # (xb-xb.mean(0))**2


def fun2(beta, y, x):
    return fun1(beta, y, x).sum(0)


# ravel() added because of MNLogit 2d params


class CheckGradLoglikeMixin:
    def test_score(self):
        for test_params in self.params:
            sc = self.mod.score(test_params)
            scfd = numdiff.approx_fprime(test_params.ravel(), self.mod.loglike)
            assert_almost_equal(sc, scfd, decimal=1)

            sccs = numdiff.approx_fprime_cs(test_params.ravel(), self.mod.loglike)
            assert_almost_equal(sc, sccs, decimal=11)

    def test_hess(self):
        for test_params in self.params:
            he = self.mod.hessian(test_params)
            hefd = numdiff.approx_fprime_cs(test_params, self.mod.score)
            assert_almost_equal(he, hefd, decimal=DEC8)

            # NOTE: notice the accuracy below

            assert_almost_equal(he, hefd, decimal=7)
            hefd = numdiff.approx_fprime(test_params, self.mod.score, centered=True)
            assert_allclose(he, hefd, rtol=1e-9)
            hefd = numdiff.approx_fprime(test_params, self.mod.score, centered=False)
            assert_almost_equal(he, hefd, decimal=4)

            hescs = numdiff.approx_fprime_cs(test_params.ravel(), self.mod.score)
            assert_allclose(he, hescs, rtol=1e-13)

            hecs = numdiff.approx_hess_cs(test_params.ravel(), self.mod.loglike)
            assert_allclose(he, hecs, rtol=1e-9)

            # NOTE: Look at the lack of precision - default epsilon not always
            # best

            grad = self.mod.score(test_params)
            hecs, gradcs = numdiff.approx_hess1(
                test_params, self.mod.loglike, 1e-6, return_grad=True
            )
            assert_almost_equal(he, hecs, decimal=1)
            assert_almost_equal(grad, gradcs, decimal=1)
            hecs, gradcs = numdiff.approx_hess2(
                test_params, self.mod.loglike, 1e-4, return_grad=True
            )
            assert_almost_equal(he, hecs, decimal=3)
            assert_almost_equal(grad, gradcs, decimal=1)
            hecs = numdiff.approx_hess3(test_params, self.mod.loglike, 1e-5)
            assert_almost_equal(he, hecs, decimal=4)


class TestGradMNLogit(CheckGradLoglikeMixin):
    @classmethod
    def setup_class(cls):
        # from .results.results_discrete import Anes

        data = sm.datasets.anes96.load()
        data.exog = np.asarray(data.exog)
        data.endog = np.asarray(data.endog)
        exog = data.exog
        exog = sm.add_constant(exog, prepend=False)
        cls.mod = sm.MNLogit(data.endog, exog)

        res = cls.mod.fit(disp=0)
        cls.params = [res.params.ravel("F")]

    def test_hess(self):
        # NOTE: I had to overwrite this to lessen the tolerance

        for test_params in self.params:
            he = self.mod.hessian(test_params)
            hefd = numdiff.approx_fprime_cs(test_params, self.mod.score)
            assert_almost_equal(he, hefd, decimal=DEC8)

            # NOTE: notice the accuracy below and the epsilon changes
            # this does not work well for score -> hessian with non-cs step
            # it's a little better around the optimum

            assert_almost_equal(he, hefd, decimal=7)
            hefd = numdiff.approx_fprime(test_params, self.mod.score, centered=True)
            assert_almost_equal(he, hefd, decimal=4)
            hefd = numdiff.approx_fprime(
                test_params, self.mod.score, 1e-9, centered=False
            )
            assert_almost_equal(he, hefd, decimal=2)

            hescs = numdiff.approx_fprime_cs(test_params, self.mod.score)
            assert_almost_equal(he, hescs, decimal=DEC8)

            hecs = numdiff.approx_hess_cs(test_params, self.mod.loglike)
            assert_almost_equal(he, hecs, decimal=5)
            # NOTE: these just do not work well
            # hecs = numdiff.approx_hess1(test_params, self.mod.loglike, 1e-3)
            # assert_almost_equal(he, hecs, decimal=1)
            # hecs = numdiff.approx_hess2(test_params, self.mod.loglike, 1e-4)
            # assert_almost_equal(he, hecs, decimal=0)

            hecs = numdiff.approx_hess3(test_params, self.mod.loglike, 1e-4)
            assert_almost_equal(he, hecs, decimal=0)


class TestGradLogit(CheckGradLoglikeMixin):
    @classmethod
    def setup_class(cls):
        data = sm.datasets.spector.load()
        data.exog = sm.add_constant(data.exog, prepend=False)
        # mod = sm.Probit(data.endog, data.exog)

        cls.mod = sm.Logit(data.endog, data.exog)
        # res = mod.fit(method="newton")

        cls.params = [np.array([1, 0.25, 1.4, -7])]
        # loglike = mod.loglike
        # score = mod.score
        # hess = mod.hessian


class CheckDerivativeMixin:
    @classmethod
    def setup_class(cls):
        nobs = 200
        # x = np.arange(nobs*3).reshape(nobs,-1)

        rs = np.random.RandomState(187678)
        x = rs.randn(nobs, 3)

        xk = np.array([1, 2, 3])
        xk = np.array([1.0, 1.0, 1.0])
        # xk = np.zeros(3)

        beta = xk
        y = np.dot(x, beta) + 0.1 * rs.randn(nobs)
        xkols = np.dot(np.linalg.pinv(x), y)

        cls.x = x
        cls.y = y
        cls.params = [np.array([1.0, 1.0, 1.0]), xkols]
        cls.init()

    @classmethod
    def init(cls):
        pass

    def test_grad_fun1_fd(self):
        for test_params in self.params:
            # gtrue = self.x.sum(0)

            gtrue = self.gradtrue(test_params)
            fun = self.fun()
            epsilon = 1e-6
            gfd = numdiff.approx_fprime(
                test_params, fun, epsilon=epsilon, args=self.args
            )
            gfd += numdiff.approx_fprime(
                test_params, fun, epsilon=-epsilon, args=self.args
            )
            gfd /= 2.0
            assert_almost_equal(gtrue, gfd, decimal=DEC6)

    def test_grad_fun1_fdc(self):
        for test_params in self.params:
            # gtrue = self.x.sum(0)

            gtrue = self.gradtrue(test_params)
            fun = self.fun()

            # default epsilon of 1e-6 is not precise enough here

            gfd = numdiff.approx_fprime(
                test_params, fun, epsilon=1e-8, args=self.args, centered=True
            )
            assert_almost_equal(gtrue, gfd, decimal=DEC5)

    def test_grad_fun1_cs(self):
        for test_params in self.params:
            # gtrue = self.x.sum(0)

            gtrue = self.gradtrue(test_params)
            fun = self.fun()

            gcs = numdiff.approx_fprime_cs(test_params, fun, args=self.args)
            assert_almost_equal(gtrue, gcs, decimal=DEC13)

    def test_hess_fun1_fd(self):
        for test_params in self.params:
            # hetrue = 0

            hetrue = self.hesstrue(test_params)
            if hetrue is not None:  # Hessian does not work for 2d return of fun
                fun = self.fun()
                # default works, epsilon 1e-6 or 1e-8 is not precise enough

                hefd = numdiff.approx_hess1(
                    test_params,
                    fun,  # epsilon=1e-8,
                    # TODO: should be kwds
                    args=self.args,
                )
                assert_almost_equal(hetrue, hefd, decimal=DEC3)
                # TODO: I reduced precision to DEC3 from DEC4 because of
                #    TestDerivativeFun

                hefd = numdiff.approx_hess2(
                    test_params,
                    fun,  # epsilon=1e-8,
                    # TODO: should be kwds
                    args=self.args,
                )
                assert_almost_equal(hetrue, hefd, decimal=DEC3)
                hefd = numdiff.approx_hess3(
                    test_params,
                    fun,  # epsilon=1e-8,
                    # TODO: should be kwds
                    args=self.args,
                )
                assert_almost_equal(hetrue, hefd, decimal=DEC3)

    def test_hess_fun1_cs(self):
        for test_params in self.params:
            # hetrue = 0

            hetrue = self.hesstrue(test_params)
            if hetrue is not None:  # Hessian does not work for 2d return of fun
                fun = self.fun()
                hecs = numdiff.approx_hess_cs(test_params, fun, args=self.args)
                assert_almost_equal(hetrue, hecs, decimal=DEC6)


class TestDerivativeFun(CheckDerivativeMixin):
    @classmethod
    def setup_class(cls):
        super().setup_class()
        xkols = np.dot(np.linalg.pinv(cls.x), cls.y)
        cls.params = [np.array([1.0, 1.0, 1.0]), xkols]
        cls.args = (cls.x,)

    def fun(self):
        return fun

    def gradtrue(self, params):
        return self.x.sum(0)

    def hesstrue(self, params):
        return np.zeros((3, 3))  # make it (3,3), because test fails with scalar 0
        # why is precision only DEC3


class TestDerivativeFun2(CheckDerivativeMixin):
    @classmethod
    def setup_class(cls):
        super().setup_class()
        xkols = np.dot(np.linalg.pinv(cls.x), cls.y)
        cls.params = [np.array([1.0, 1.0, 1.0]), xkols]
        cls.args = (cls.y, cls.x)

    def fun(self):
        return fun2

    def gradtrue(self, params):
        y, x = self.y, self.x
        return (-x * 2 * (y - np.dot(x, params))[:, None]).sum(0)

    def hesstrue(self, params):
        x = self.x
        return 2 * np.dot(x.T, x)


class TestDerivativeFun1(CheckDerivativeMixin):
    @classmethod
    def setup_class(cls):
        super().setup_class()
        xkols = np.dot(np.linalg.pinv(cls.x), cls.y)
        cls.params = [np.array([1.0, 1.0, 1.0]), xkols]
        cls.args = (cls.y, cls.x)

    def fun(self):
        return fun1

    def gradtrue(self, params):
        y, x = self.y, self.x
        return -x * 2 * (y - np.dot(x, params))[:, None]

    def hesstrue(self, params):
        return None


def test_dtypes():
    def f(x):
        return 2 * x

    desired = np.array([[2, 0], [0, 2]])
    assert_allclose(approx_fprime(np.array([1, 2]), f), desired)
    assert_allclose(approx_fprime(np.array([1.0, 2.0]), f), desired)
    assert_allclose(approx_fprime(np.array([1.0 + 0j, 2.0 + 0j]), f), desired)


@pytest.mark.parametrize("centered", [False, True])
def test_approx_fprime_one_param(centered):
    # With one parameter the Jacobian keeps both dimensions
    x = np.array([0.5])

    def f_vec(x):
        return np.array([np.sin(x[0]), x[0] ** 2])

    jac = approx_fprime(x, f_vec, centered=centered)
    assert jac.shape == (2, 1)
    # finite differences, the tolerance only catches a wrong scale or sign
    assert_allclose(jac, [[np.cos(0.5)], [1.0]], rtol=1e-6)

    grad = approx_fprime(x, lambda x: np.exp(x[0]), centered=centered)
    assert grad.shape == (1, 1)
    assert_allclose(grad, [[np.exp(0.5)]], rtol=1e-6)


@pytest.mark.parametrize(
    "func",
    [
        approx_fprime,
        approx_fprime_cs,
        numdiff.approx_hess1,
        numdiff.approx_hess2,
        numdiff.approx_hess3,
        numdiff.approx_hess_cs,
    ],
)
def test_epsilon_shape_mismatch(func):
    x = np.array([1.0, 2.0])
    with pytest.raises(ValueError, match="same shape as x"):
        func(x, lambda x: (x**2).sum(), epsilon=np.array([1e-6, 1e-6, 1e-6]))


@pytest.mark.parametrize("convert", [list, tuple])
@pytest.mark.parametrize(
    "func",
    [
        numdiff.approx_hess1,
        numdiff.approx_hess2,
        numdiff.approx_hess3,
        numdiff.approx_hess_cs,
    ],
)
def test_approx_hess_array_like(func, convert):
    # x documented as array_like, with one stepsize for each parameter
    def f(x):
        x = np.asarray(x)
        return np.exp(x[0]) * x[1] ** 2

    x = np.array([0.5, 2.0])
    epsilon = np.array([1e-4, 2e-4])
    expected = func(x, f, epsilon=epsilon)
    assert_allclose(func(convert(x), f, epsilon=epsilon), expected, rtol=1e-15)
    # the Hessian of exp(x0) * x1**2, to the precision of finite differences
    e = np.exp(0.5)
    hess = np.array([[4 * e, 4 * e], [4 * e, 2 * e]])
    assert_allclose(expected, hess, rtol=1e-3)


@pytest.mark.parametrize("centered", [False, True])
def test_approx_fprime_scalar(centered):
    # The derivative of a vectorized function has the shape of x
    p = np.array([[1.0, 2.0]]).T
    deriv = _approx_fprime_scalar(p, lambda x: 2 * x, centered=centered)
    assert deriv.shape == (2, 1)
    assert_allclose(deriv, np.full((2, 1), 2.0), rtol=1e-8)
    # finite differences of a nonlinear function, the tolerance only catches a
    # wrong scale or sign
    x = np.array([0.1, 0.5, 2.0])
    assert_allclose(
        _approx_fprime_scalar(x, np.exp, centered=centered), np.exp(x), rtol=1e-6
    )


def test_vectorized():
    def f(x):
        return 2 * x

    desired = np.array([2, 2])
    # vectorized parameter, column vector
    p = np.array([[1, 2]]).T
    assert_allclose(_approx_fprime_scalar(p, f), desired[:, None], rtol=1e-8)
    assert_allclose(_approx_fprime_scalar(p.squeeze(), f), desired, rtol=1e-8)
    assert_allclose(_approx_fprime_cs_scalar(p, f), desired[:, None], rtol=1e-8)
    assert_allclose(_approx_fprime_cs_scalar(p.squeeze(), f), desired, rtol=1e-8)

    # check 2-d row, see #7680
    # not allowed/implemented for approx_fprime, raises broadcast ValueError
    # assert_allclose(approx_fprime(p.T, f), desired, rtol=1e-8)
    # similar as used in MarkovSwitching unit test
    assert_allclose(approx_fprime_cs(p.T, f).squeeze(), desired, rtol=1e-8)


def test_approx_hess_alias_does_not_mutate_approx_hess3_doc():
    # GH: approx_hess = approx_hess3 aliased the *same* function object, so
    # `approx_hess.__doc__ += "..."` mutated approx_hess3's docstring too.
    assert numdiff.approx_hess is not numdiff.approx_hess3
    assert "alias for approx_hess3" in numdiff.approx_hess.__doc__
    assert "alias for approx_hess3" not in numdiff.approx_hess3.__doc__


def test_approx_hess_matches_approx_hess3():
    def fun(x):
        return (x**2).sum()

    x = np.array([1.0, 2.0, 3.0])
    assert_allclose(numdiff.approx_hess(x, fun), numdiff.approx_hess3(x, fun))


def test_loglike_epsilon():
    rng = np.random.default_rng(20261231)
    x = rng.standard_normal((200, 2))
    y = rng.uniform(size=200) < 0.5
    params = np.array([1e-6, 0.3])

    def loglike(exog):
        return lambda p: np.sum(y * (exog @ p) - np.logaddexp(0, exog @ p))

    # the default steps are used if no value of exog is larger than 100
    assert numdiff._loglike_epsilon(params, 4, loglike(x), x) is None
    assert numdiff._loglike_epsilon(params, 4, loglike(x), None) is None

    exog = x * [1e6, 1]
    epsilon = numdiff._loglike_epsilon(params, 4, loglike(exog), exog)
    default = np.finfo(float).eps ** 0.25 * np.array([0.1, 0.3])
    assert 0 < epsilon[0] < 1e-4 * default[0]
    assert_allclose(epsilon[1], default[1])
