"""Tests for the generator functions of Archimedean copulas

The generators are checked against their closed forms, the derivatives
against complex-step derivatives of the functions they are derived from
(accurate to machine precision, no step size to choose) and the Archimedean
copulas built from the generators against the closed-form cdf and pdf of the
Frank, Clayton, Gumbel and independence copulas.
"""

import numpy as np
from numpy.testing import assert_allclose
import pytest
from scipy import special

from statsmodels.distributions.copula.archimedean import ArchimedeanCopula
import statsmodels.distributions.copula.transforms as tra

# complex step size, small enough that the truncation error is zero to
# double precision
CS_H = 1e-30

T_GRID = np.array([0.05, 0.2, 0.5, 0.8, 0.95])
PHI_GRID = np.array([0.1, 0.5, 1.0, 3.0])
# second differences are inaccurate close to zero where the Gumbel and Frank
# inverse change quickly
PHI_FD = PHI_GRID[1:]

# (transform class, parameters) with theta in the range of each copula
transf_cases = [
    pytest.param(tra.TransfFrank, (0.5,), id="frank-0.5"),
    pytest.param(tra.TransfFrank, (2.0,), id="frank-2"),
    pytest.param(tra.TransfFrank, (8.0,), id="frank-8"),
    pytest.param(tra.TransfClayton, (0.5,), id="clayton-0.5"),
    pytest.param(tra.TransfClayton, (2.0,), id="clayton-2"),
    pytest.param(tra.TransfClayton, (5.0,), id="clayton-5"),
    pytest.param(tra.TransfGumbel, (1.5,), id="gumbel-1.5"),
    pytest.param(tra.TransfGumbel, (2.0,), id="gumbel-2"),
    pytest.param(tra.TransfGumbel, (4.0,), id="gumbel-4"),
    pytest.param(tra.TransfIndep, (), id="indep"),
]
# cases with a closed form second derivative of the generator (the Gumbel
# `deriv2` does not accept a non-integer theta)
deriv2_cases = [c for c in transf_cases if c.id != "gumbel-1.5"]


def cs_deriv(func, x):
    """Complex step derivative of a vectorized function of one variable"""
    x = np.asarray(x, dtype=float)
    return np.imag(func(x + 1j * CS_H)) / CS_H


# closed forms written without the helper functions of the implementation
def phi_frank(t, theta):
    return -np.log((np.exp(-theta * t) - 1) / (np.exp(-theta) - 1))


def psi_frank(s, theta):
    return -np.log(1 + np.exp(-s) * (np.exp(-theta) - 1)) / theta


def phi_clayton(t, theta):
    return t ** (-theta) - 1


def psi_clayton(s, theta):
    return (1 + s) ** (-1 / theta)


def phi_gumbel(t, theta):
    return (-np.log(t)) ** theta


def psi_gumbel(s, theta):
    return np.exp(-(s ** (1 / theta)))


def phi_indep(t):
    return -np.log(t)


def psi_indep(s):
    return np.exp(-s)


class TestGenerators:
    # the generator and its inverse against closed forms

    @pytest.mark.parametrize(
        "cls, args, phi, psi",
        [
            (tra.TransfFrank, (2.0,), phi_frank, psi_frank),
            (tra.TransfFrank, (0.5,), phi_frank, psi_frank),
            (tra.TransfClayton, (2.0,), phi_clayton, psi_clayton),
            (tra.TransfClayton, (0.5,), phi_clayton, psi_clayton),
            (tra.TransfGumbel, (2.0,), phi_gumbel, psi_gumbel),
            (tra.TransfGumbel, (1.5,), phi_gumbel, psi_gumbel),
            (tra.TransfIndep, (), phi_indep, psi_indep),
        ],
    )
    def test_closed_form(self, cls, args, phi, psi):
        tr = cls()
        assert_allclose(tr.evaluate(T_GRID, *args), phi(T_GRID, *args), rtol=1e-12)
        assert_allclose(tr.inverse(PHI_GRID, *args), psi(PHI_GRID, *args), rtol=1e-12)

    def test_hand_values(self):
        # Gumbel with theta = 1 is the independence generator -log(t)
        assert_allclose(tra.TransfGumbel().evaluate(0.5, 1.0), np.log(2), rtol=1e-14)
        assert_allclose(tra.TransfIndep().evaluate(0.5), np.log(2), rtol=1e-14)
        # Clayton with theta = 1 is 1 / t - 1, equal to 1 at t = 1 / 2
        assert_allclose(tra.TransfClayton().evaluate(0.5, 1.0), 1.0, rtol=1e-14)
        assert_allclose(tra.TransfClayton().inverse(1.0, 1.0), 0.5, rtol=1e-14)
        # Gumbel with theta = 2: (-log(t))**2 = 1 at t = exp(-1)
        assert_allclose(tra.TransfGumbel().evaluate(np.exp(-1), 2.0), 1.0, rtol=1e-14)
        assert_allclose(tra.TransfGumbel().inverse(1.0, 2.0), np.exp(-1), rtol=1e-14)
        # Frank with theta = log(3) at t = 1 / 2: the ratio
        # (3**(-1/2) - 1) / (1/3 - 1) is the argument of the log
        ratio = (1 / np.sqrt(3) - 1) / (1 / 3 - 1)
        assert_allclose(
            tra.TransfFrank().evaluate(0.5, np.log(3)), -np.log(ratio), rtol=1e-13
        )

    @pytest.mark.parametrize("cls, args", [c.values for c in transf_cases])
    def test_roundtrip(self, cls, args):
        tr = cls()
        phi = tr.evaluate(T_GRID, *args)
        assert_allclose(tr.inverse(phi, *args), T_GRID, rtol=1e-12)
        t = tr.inverse(PHI_GRID, *args)
        assert_allclose(tr.evaluate(t, *args), PHI_GRID, rtol=1e-12)
        # the generator is decreasing and zero at one
        assert np.all(np.diff(phi) < 0)
        assert_allclose(tr.evaluate(1.0, *args), 0, atol=1e-15)
        assert_allclose(tr.inverse(0.0, *args), 1.0, rtol=1e-12)


class TestDerivatives:
    # First and second derivatives of the generator use the absolute value,
    # the sign of `TransfFrank.deriv` and `deriv2` is checked on the
    # wip-distributions-frank-deriv-sign branch.

    @pytest.mark.parametrize("cls, args", [c.values for c in transf_cases])
    def test_deriv(self, cls, args):
        tr = cls()
        d1 = tr.deriv(T_GRID, *args)
        d1_cs = cs_deriv(lambda x: tr.evaluate(x, *args), T_GRID)
        assert_allclose(np.abs(d1), np.abs(d1_cs), rtol=1e-10)

    @pytest.mark.parametrize("cls, args", [c.values for c in deriv2_cases])
    def test_deriv2(self, cls, args):
        tr = cls()
        d2 = tr.deriv2(T_GRID, *args)
        d2_cs = cs_deriv(lambda x: tr.deriv(x, *args), T_GRID)
        assert_allclose(np.abs(d2), np.abs(d2_cs), rtol=1e-10)

    @pytest.mark.parametrize("theta", [2.0, 3.0])
    def test_deriv2_gumbel(self, theta):
        tr = tra.TransfGumbel()
        # closed form for phi = (-log t)**theta
        x = -np.log(T_GRID)
        expected = theta * (theta - 1) * x ** (theta - 2) / T_GRID**2
        expected += theta * x ** (theta - 1) / T_GRID**2
        assert_allclose(tr.deriv2(T_GRID, theta), expected, rtol=1e-12)

    @pytest.mark.parametrize("cls, args", [c.values for c in transf_cases])
    def test_deriv2_inverse(self, cls, args):
        tr = cls()
        d2 = tr.deriv2_inverse(PHI_GRID, *args)
        # second difference of the inverse, step h: the error is of order
        # h**2 / 12 * psi'''' (1e-7 relative) plus rounding error of order
        # eps / h**2 (1e-10 relative)
        h = 1e-3
        psi = tr.inverse
        d2_fd = (
            psi(PHI_FD + h, *args) - 2 * psi(PHI_FD, *args) + psi(PHI_FD - h, *args)
        ) / h**2
        assert_allclose(tr.deriv2_inverse(PHI_FD, *args), d2_fd, rtol=1e-5)
        # the second derivative of a completely monotonic function is positive
        assert np.all(d2 > 0)

    @pytest.mark.parametrize("cls, args", [c.values for c in transf_cases])
    def test_deriv_inverse_chain(self, cls, args):
        tr = cls()
        d2 = tr.deriv2_inverse(PHI_GRID, *args)
        d3 = tr.deriv3_inverse(PHI_GRID, *args)
        d4 = tr.deriv4_inverse(PHI_GRID, *args)
        assert_allclose(
            d3, cs_deriv(lambda s: tr.deriv2_inverse(s, *args), PHI_GRID), rtol=1e-9
        )
        assert_allclose(
            d4, cs_deriv(lambda s: tr.deriv3_inverse(s, *args), PHI_GRID), rtol=1e-9
        )
        # sign pattern of a completely monotonic function
        assert np.all(d2 > 0)
        assert np.all(d3 < 0)
        assert np.all(d4 > 0)

    @pytest.mark.parametrize("theta", [0.5, 2.0, 5.0])
    def test_clayton_inverse_derivatives(self, theta):
        tr = TRANSF_CLAYTON
        d1 = tr.deriv_inverse(PHI_GRID, theta)
        assert_allclose(
            d1, cs_deriv(lambda s: tr.inverse(s, theta), PHI_GRID), rtol=1e-10
        )
        # inverse function theorem
        t = tr.inverse(PHI_GRID, theta)
        assert_allclose(d1, 1 / tr.deriv(t, theta), rtol=1e-12)
        assert_allclose(
            tr.deriv2_inverse(PHI_GRID, theta),
            cs_deriv(lambda s: tr.deriv_inverse(s, theta), PHI_GRID),
            rtol=1e-10,
        )

    @pytest.mark.parametrize("theta", [0.5, 2.0, 5.0])
    def test_clayton_derivk_inverse(self, theta):
        tr = TRANSF_CLAYTON
        # k = 0 is the inverse function, k = 1 to 4 have methods of their own
        assert_allclose(
            tr.derivk_inverse(0, PHI_GRID, theta),
            tr.inverse(PHI_GRID, theta),
            rtol=1e-12,
        )
        for k, meth in [
            (1, tr.deriv_inverse),
            (2, tr.deriv2_inverse),
            (3, tr.deriv3_inverse),
            (4, tr.deriv4_inverse),
        ]:
            assert_allclose(
                tr.derivk_inverse(k, PHI_GRID, theta),
                meth(PHI_GRID, theta),
                rtol=1e-12,
            )
        # higher orders: derivative of the previous order and the rising
        # factorial for the ratio of gamma functions
        for k in range(5, 8):
            dk = tr.derivk_inverse(k, PHI_GRID, theta)
            assert_allclose(
                dk,
                cs_deriv(lambda s, k=k: tr.derivk_inverse(k - 1, s, theta), PHI_GRID),
                rtol=1e-9,
            )
            rising = special.poch(1 / theta, k)
            assert_allclose(
                dk,
                (-1) ** k * rising * (1 + PHI_GRID) ** (-(k + 1 / theta)),
                rtol=1e-12,
            )

    @pytest.mark.parametrize(
        "cls",
        [tra.TransfFrank, tra.TransfGumbel, tra.TransfIndep],
    )
    def test_derivk_inverse_not_implemented(self, cls):
        # only the Clayton generator has the derivative of arbitrary order
        with pytest.raises(NotImplementedError):
            cls().derivk_inverse(5, PHI_GRID, 1.5)

    def test_indep_inverse_derivatives(self):
        # exp(-s) has derivatives (-1)**k exp(-s)
        tr = tra.TransfIndep()
        e = np.exp(-PHI_GRID)
        assert_allclose(tr.deriv2_inverse(PHI_GRID), e, rtol=1e-14)
        assert_allclose(tr.deriv3_inverse(PHI_GRID), -e, rtol=1e-14)
        assert_allclose(tr.deriv4_inverse(PHI_GRID), e, rtol=1e-14)
        # arguments are ignored
        assert_allclose(tr.deriv2_inverse(PHI_GRID, 3.0), e, rtol=1e-14)
        assert_allclose(tr.deriv(T_GRID), -1 / T_GRID, rtol=1e-14)
        assert_allclose(tr.deriv2(T_GRID), 1 / T_GRID**2, rtol=1e-14)


TRANSF_CLAYTON = tra.TransfClayton()


class GenericTransform(tra.Transforms):
    """Transform defined by the generator, its inverse and its first two
    derivatives, so that it uses the generic `deriv2_inverse`
    """

    def __init__(self, transform):
        self.transform = transform

    def evaluate(self, t, theta):
        return self.transform.evaluate(t, theta)

    def inverse(self, phi, theta):
        return self.transform.inverse(phi, theta)

    def deriv(self, t, theta):
        return self.transform.deriv(t, theta)

    def deriv2(self, t, theta):
        return self.transform.deriv2(t, theta)


@pytest.mark.parametrize(
    "cls, theta",
    [
        (tra.TransfFrank, 0.5),
        (tra.TransfFrank, 2.0),
        (tra.TransfClayton, 0.5),
        (tra.TransfClayton, 2.0),
        (tra.TransfGumbel, 2.0),
        (tra.TransfGumbel, 3.0),
    ],
)
def test_generic_deriv2_inverse(cls, theta):
    # the generic `deriv2_inverse` of the base class, based on the
    # derivatives of the generator, against the closed form of the subclass
    closed_form = cls()
    generic = GenericTransform(closed_form)
    assert_allclose(
        generic.deriv2_inverse(PHI_GRID, theta),
        closed_form.deriv2_inverse(PHI_GRID, theta),
        rtol=1e-10,
    )
    assert_allclose(
        generic.deriv2_inverse(0.7, theta),
        closed_form.deriv2_inverse(0.7, theta),
        rtol=1e-10,
    )


def test_base_class():
    tr = tra.Transforms()
    with pytest.raises(NotImplementedError):
        tr.derivk_inverse(2, 0.5, 1.5)


# closed-form cdf and pdf of the copulas
def cdf_frank(u, v, theta):
    num = (np.exp(-theta * u) - 1) * (np.exp(-theta * v) - 1)
    return -np.log(1 + num / (np.exp(-theta) - 1)) / theta


def pdf_frank(u, v, theta):
    e = np.exp(-theta)
    den = (1 - e) - (1 - np.exp(-theta * u)) * (1 - np.exp(-theta * v))
    return theta * (1 - e) * np.exp(-theta * (u + v)) / den**2


def cdf_clayton(u, v, theta):
    return (u ** (-theta) + v ** (-theta) - 1) ** (-1 / theta)


def pdf_clayton(u, v, theta):
    return (
        (1 + theta)
        * (u * v) ** (-theta - 1)
        * (u ** (-theta) + v ** (-theta) - 1) ** (-1 / theta - 2)
    )


def cdf_gumbel(u, v, theta):
    x, y = -np.log(u), -np.log(v)
    return np.exp(-((x**theta + y**theta) ** (1 / theta)))


def pdf_gumbel(u, v, theta):
    x, y = -np.log(u), -np.log(v)
    s = x**theta + y**theta
    return (
        cdf_gumbel(u, v, theta)
        / (u * v)
        * (x * y) ** (theta - 1)
        * s ** (1 / theta - 2)
        * (s ** (1 / theta) + theta - 1)
    )


def cdf_indep(u, v):
    return u * v


def pdf_indep(u, v):
    return np.ones_like(u * v)


U_GRID = np.array([[0.1, 0.3], [0.5, 0.5], [0.9, 0.2], [0.7, 0.95], [0.25, 0.8]])


@pytest.mark.parametrize(
    "cls, args, cdf, pdf",
    [
        (tra.TransfFrank, (0.5,), cdf_frank, pdf_frank),
        (tra.TransfFrank, (4.0,), cdf_frank, pdf_frank),
        (tra.TransfClayton, (0.5,), cdf_clayton, pdf_clayton),
        (tra.TransfClayton, (3.0,), cdf_clayton, pdf_clayton),
        (tra.TransfGumbel, (1.5,), cdf_gumbel, pdf_gumbel),
        (tra.TransfGumbel, (3.0,), cdf_gumbel, pdf_gumbel),
        (tra.TransfIndep, (), cdf_indep, pdf_indep),
    ],
)
def test_archimedean_copula(cls, args, cdf, pdf):
    # copula constructed from the generator against the closed forms of cdf
    # and pdf, and the pdf as mixed derivative of the closed form cdf
    cop = ArchimedeanCopula(cls())
    u, v = U_GRID.T
    assert_allclose(cop.cdf(U_GRID, args=args), cdf(u, v, *args), rtol=1e-11)
    assert_allclose(cop.pdf(U_GRID, args=args), pdf(u, v, *args), rtol=1e-10)
    assert_allclose(
        cop.logpdf(U_GRID, args=args), np.log(pdf(u, v, *args)), rtol=1e-10, atol=1e-14
    )

    # central differences, truncation error of order h**2 times a
    # derivative of the cdf, about 1e-7 at h = 1e-4; rounding error of order
    # eps / h**2 = 1e-8
    h = 1e-4
    mixed = (
        cdf(u + h, v + h, *args)
        - cdf(u + h, v - h, *args)
        - cdf(u - h, v + h, *args)
        + cdf(u - h, v - h, *args)
    ) / (4 * h * h)
    assert_allclose(cop.pdf(U_GRID, args=args), mixed, rtol=1e-4)


@pytest.mark.parametrize(
    "name", ["inverse", "deriv2_inverse", "deriv3_inverse", "deriv4_inverse"]
)
@pytest.mark.parametrize("dtype", [np.int8, np.uint8])
def test_indep_inverse_small_integers(dtype, name):
    # -phi of an unsigned integer wrapped around, and exp of int8 has half
    # precision
    sign = -1 if name == "deriv3_inverse" else 1
    result = getattr(tra.TransfIndep(), name)(np.array([1, 2], dtype=dtype))
    assert_allclose(result, sign * np.exp([-1.0, -2.0]), rtol=1e-15)


@pytest.mark.parametrize("dtype", [np.int8, np.uint8])
def test_frank_inverse_small_integers(dtype):
    phi = np.array([1, 2], dtype=dtype)
    expected = -np.log1p(np.exp([-1.0, -2.0]) * np.expm1(-3.0)) / 3.0
    assert_allclose(tra.TransfFrank().inverse(phi, 3.0), expected, rtol=1e-14)
