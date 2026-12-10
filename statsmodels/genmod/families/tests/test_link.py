"""
Test functions for genmod.families.links
"""

from decimal import Decimal, localcontext

import numpy as np
from numpy.testing import assert_allclose, assert_array_less, assert_equal
import pandas as pd
import pytest
from scipy import stats

from statsmodels.genmod import families
from statsmodels.genmod.families import varfuncs
from statsmodels.tools import numdiff as nd

# Family instances
links = families.links
logit = links.Logit()
inverse_power = links.InversePower()
sqrt = links.Sqrt()
inverse_squared = links.InverseSquared()
identity = links.Identity()
log = links.Log()
logc = links.LogC()
probit = links.Probit()
cauchy = links.Cauchy()
cloglog = links.CLogLog()
loglog = links.LogLog()
negbinom = links.NegativeBinomial()

# TODO: parametrize all these tess
Links = [
    logit,
    inverse_power,
    sqrt,
    inverse_squared,
    identity,
    log,
    logc,
    probit,
    cauchy,
    cloglog,
    loglog,
    negbinom,
]

# links with defined second derivative of inverse link.
LinksISD = [
    inverse_power,
    sqrt,
    inverse_squared,
    identity,
    logc,
    cauchy,
    probit,
    loglog,
]


def get_domainvalue(link, rng):
    """
    Get a value in the domain for a given family.
    """
    z = -np.log(rng.uniform(0, 1))
    if isinstance(link, links.CLogLog):  # prone to overflow
        z = min(z, 3)
    elif isinstance(link, links.LogLog):
        z = max(z, -3)
    elif isinstance(link, (links.NegativeBinomial, links.LogC)):
        # domain is negative numbers
        z = -z
    return z


def test_inverse():
    # Logic check that link.inverse(link) and link(link.inverse)
    # are the identity.
    rs = np.random.RandomState(3285)

    for link in Links:
        for _ in range(10):
            p = rs.uniform(0, 1)  # In domain for all families
            d = link.inverse(link(p))
            assert_allclose(d, p, atol=1e-8, err_msg=str(link))

            z = get_domainvalue(link, rs)
            d = link(link.inverse(z))
            assert_allclose(d, z, atol=1e-8, err_msg=str(link))


def test_deriv():
    # Check link function derivatives using numeric differentiation.

    rs = np.random.RandomState(24235)

    for link in Links:
        for _ in range(10):
            p = rs.uniform(0, 1)
            if isinstance(link, links.Cauchy):
                p = np.clip(p, 0.03, 0.97)
            d = link.deriv(p)
            da = nd.approx_fprime(np.r_[p], link)
            assert_allclose(d, da, rtol=1e-6, atol=1e-6, err_msg=str(link))
            if not isinstance(
                link, (type(inverse_power), type(inverse_squared), type(logc))
            ):
                # check monotonically increasing
                assert_array_less(-d, 0)


def test_deriv2():
    # Check link function second derivatives using numeric differentiation.

    rs = np.random.RandomState(24235)

    for link in Links:
        for _ in range(10):
            p = rs.uniform(0, 1)
            p = np.clip(p, 0.01, 0.99)
            if isinstance(link, links.Cauchy):
                p = np.clip(p, 0.03, 0.97)
            d = link.deriv2(p)
            da = nd.approx_fprime(np.r_[p], link.deriv)
            assert_allclose(d, da, rtol=5e-6, atol=1e-6, err_msg=str(link))


def test_inverse_deriv():
    # Logic check that inverse_deriv equals 1/link.deriv(link.inverse)
    rs = np.random.RandomState(128192810)
    for link in Links:
        for _ in range(10):
            z = get_domainvalue(link, rs)
            d = link.inverse_deriv(z)
            f = 1 / link.deriv(link.inverse(z))
            assert_allclose(d, f, rtol=1e-8, atol=1e-10, err_msg=str(link))


def test_inverse_deriv2():
    # Check second derivative of inverse link using numeric differentiation.

    rs = np.random.RandomState(24235)

    for link in LinksISD:
        for _ in range(10):
            z = get_domainvalue(link, rs)
            d2 = link.inverse_deriv2(z)
            d2a = nd.approx_fprime(np.r_[z], link.inverse_deriv)
            assert_allclose(d2, d2a, rtol=5e-6, atol=1e-6, err_msg=str(link))


def test_invlogit_stability():
    z = [
        1123.4910007309222,
        1483.952316802719,
        1344.86033748641,
        706.339159002542,
        1167.9986375146532,
        663.8345826933115,
        1496.3691686913917,
        1563.0763842182257,
        1587.4309332296314,
        697.1173174974248,
        1333.7256198289665,
        1388.7667560586933,
        819.7605431778434,
        1479.9204150555015,
        1078.5642245164856,
        480.10338454985896,
        1112.691659145772,
        534.1061908007274,
        918.2011296406588,
        1280.8808515887802,
        758.3890788775948,
        673.503699841035,
        1556.7043357878208,
        819.5269028006679,
        1262.5711060356423,
        1098.7271535253608,
        1482.811928490097,
        796.198809756532,
        893.7946963941745,
        470.3304989319786,
        1427.77079226037,
        1365.2050226373822,
        1492.4193201661922,
        871.9922191949931,
        768.4735925445908,
        732.9222777654679,
        812.2382651982667,
        495.06449978924525,
    ]
    zinv = logit.inverse(z)
    assert_equal(zinv, np.ones_like(z))


class MyCLogLog(links.Link):

    def __call__(self, p):
        # p = self._clean(p)
        return np.log(-np.log(1 - p))

    def inverse(self, z):
        return 1 - np.exp(-np.exp(z))

    def deriv(self, p):
        # p = self._clean(p)
        return 1.0 / ((p - 1) * (np.log(1 - p)))


class CasesCDFLink:
    # just as namespace to hold cases for test_cdflink

    link_pairs = [
        (links.CDFLink(dbn=stats.gumbel_l), links.CLogLog()),
        (links.CDFLink(dbn=stats.gumbel_r), links.LogLog()),
        (links.CDFLink(dbn=stats.norm), links.Probit()),
        (links.CDFLink(dbn=stats.logistic), links.Logit()),
        (links.CDFLink(dbn=stats.t(1)), links.Cauchy()),
        # approximation of t by normal is not good enough for rtol, atol
        # (links.CDFLink(dbn=stats.t(1000000)), links.Probit()),
        (MyCLogLog(), links.CLogLog()),  # not a cdflink, but compares
    ]

    methods = [
        "__call__",
        "deriv",
        "inverse",
        "inverse_deriv",
        "deriv2",
        "inverse_deriv2",
    ]

    p = np.linspace(0, 1, 6)
    eps = 1e-3
    p = np.clip(p, eps, 1 - eps)


@pytest.mark.parametrize("m", CasesCDFLink.methods)
@pytest.mark.parametrize("link1, link2", CasesCDFLink.link_pairs)
def test_cdflink(m, link1, link2):
    p = CasesCDFLink.p
    res1 = getattr(link1, m)(p)
    res2 = getattr(link2, m)(p)

    assert_allclose(res1, res2, atol=1e-8, rtol=1e-8)


def test_link_base_class_placeholders():
    # Link is a generic base class documented as laying out the methods
    # "expected of any subclass"; __call__/inverse/deriv are explicitly
    # documented as placeholders. They are not abstract (no exception is
    # raised); the base implementation just returns the NotImplementedError
    # type itself, which is what a concrete subclass is supposed to
    # override. Exercise that placeholder contract directly, since every
    # concrete link in this module overrides inverse/deriv and so never
    # actually runs the base-class bodies.
    link = links.Link()
    assert link(0.5) is NotImplementedError
    assert link.inverse(0.5) is NotImplementedError
    assert link.deriv(0.5) is NotImplementedError


def test_cdflink_deriv2_numdiff():
    # deriv2_numdiff is a numerical-differentiation fallback for the
    # second derivative of the link function (central difference of
    # `deriv`). It should agree with CDFLink's analytic deriv2 (which
    # is computed via inverse_deriv2 rather than by differencing) to
    # numerical-differentiation accuracy.
    link = links.CDFLink(dbn=stats.norm)
    p = np.linspace(0.05, 0.95, 9)

    analytic = link.deriv2(p)
    numeric = link.deriv2_numdiff(p)
    assert_allclose(numeric, analytic, rtol=5e-6, atol=1e-6)


def test_negative_binomial_link_invalid_alpha_raises():
    # negative alpha silently produced inf link values and zero alpha
    # raised ZeroDivisionError at call time; both are rejected up front now
    with pytest.raises(ValueError, match="alpha must be positive"):
        links.NegativeBinomial(alpha=-1)
    with pytest.raises(ValueError, match="alpha must be positive"):
        links.NegativeBinomial(alpha=0)
    assert np.isfinite(negbinom(np.array([0.5, 0.9]))).all()


def test_negative_binomial_link_array_alpha():
    # an array of alphas worked elementwise before alpha was validated
    alpha = np.array([0.5, 1.0, 2.0])
    mu = np.array([0.5, 2.0, 4.0])
    link = links.NegativeBinomial(alpha=alpha)
    assert_allclose(link(mu), np.log(mu / (mu + 1 / alpha)))
    with pytest.raises(ValueError, match="alpha must be positive"):
        links.NegativeBinomial(alpha=np.array([0.5, -1.0, 2.0]))


_ALL_LINKS = [
    links.Logit(),
    links.Power(2.0),
    links.Identity(),
    links.InversePower(),
    links.Sqrt(),
    links.Log(),
    links.LogC(),
    links.CDFLink(),
    links.Probit(),
    links.Cauchy(),
    links.CLogLog(),
    links.LogLog(),
    links.NegativeBinomial(alpha=0.7),
]
_ALL_LINK_METHODS = [
    "__call__", "deriv", "deriv2", "inverse", "inverse_deriv", "inverse_deriv2"
]
# Logit.deriv2 still raises for a list, it is not changed here
_LINK_ARRAY_LIKE_CASES = [
    (link, method)
    for link in _ALL_LINKS
    for method in _ALL_LINK_METHODS
    if not (type(link) is links.Logit and method == "deriv2")
]


@pytest.mark.parametrize("container", [list, tuple, pd.Series])
@pytest.mark.parametrize(
    "link, method",
    _LINK_ARRAY_LIKE_CASES,
    ids=[f"{type(link).__name__}.{m}" for link, m in _LINK_ARRAY_LIKE_CASES],
)
def test_link_array_like_input(link, method, container):
    # the methods are documented as array_like; nine raised a TypeError for
    # a list or a tuple
    p = np.array([0.2, 0.5, 0.9])
    x = link(p) if method.startswith("inverse") else p
    expected = getattr(link, method)(x)
    result = getattr(link, method)(container(x.tolist()))
    assert_allclose(np.asarray(result), expected, rtol=1e-12)


_ALL_VARFUNCS = [
    varfuncs.VarianceFunction(),
    varfuncs.Power(),
    varfuncs.Power(power=1.5),
    varfuncs.Power(power=2),
    varfuncs.Binomial(),
    varfuncs.Binomial(n=3),
    varfuncs.NegativeBinomial(alpha=0.5),
]


@pytest.mark.parametrize("container", [list, tuple, pd.Series])
@pytest.mark.parametrize("method", ["__call__", "deriv"])
@pytest.mark.parametrize(
    "varfunc",
    _ALL_VARFUNCS,
    ids=[
        f"{type(vf).__name__}({getattr(vf, 'power', getattr(vf, 'n', ''))})"
        for vf in _ALL_VARFUNCS
    ],
)
def test_varfunc_array_like_input(varfunc, method, container):
    # Power.deriv and both methods of Binomial raised a TypeError for a list
    # or a tuple
    mu = np.array([0.2, 0.5, 0.9])
    expected = getattr(varfunc, method)(mu)
    result = getattr(varfunc, method)(container(mu.tolist()))
    assert_allclose(np.asarray(result), expected, rtol=1e-12)


@pytest.mark.parametrize("power", [0.5, 1.0, 1.5, 2.0, 3.0])
def test_power_varfunc_deriv(power):
    # v(mu) = |mu|**power, so v'(mu) = power * sign(mu) * |mu|**(power - 1);
    # a scalar raised an IndexError
    mu = np.array([-2.0, -0.5, 0.5, 3.0])
    expected = power * np.sign(mu) * np.abs(mu) ** (power - 1)
    varfunc = varfuncs.Power(power=power)
    assert_allclose(varfunc.deriv(mu), expected, rtol=1e-12)
    for value, exp in zip(mu, expected, strict=True):
        assert_allclose(varfunc.deriv(value), exp, rtol=1e-12)
    if power >= 1:
        # the right derivative at zero: 1 for power 1 and 0 above
        assert_allclose(varfunc.deriv(0.0), power * 0.0 ** (power - 1), rtol=1e-12)


def _cloglog_reference(p, method):
    """Evaluate a CLogLog quantity with an independent 80-digit oracle."""
    with localcontext() as ctx:
        ctx.prec = 80
        one = Decimal(1)
        eps = Decimal(float(np.finfo(float).eps))

        def as_decimal(value):
            # Match the actual binary input, including float32 inputs, rather
            # than the idealized decimal value used to construct that input.
            return Decimal(float(value))

        p = as_decimal(p)
        if method == "inverse":
            z = p
            return float(one - (-z.exp()).exp())
        if method == "inverse_deriv":
            z = p
            return float((z - z.exp()).exp())
        if p.is_nan():
            return float("nan")
        p = min(max(p, eps), one - eps)
        ell = (one - p).ln()
        if method == "__call__":
            return float((-ell).ln())
        if method == "deriv":
            return float(one / ((p - one) * ell))
        if method == "deriv2":
            d2 = -one / ((one - p) ** 2 * ell)
            return float(d2 * (one + one / ell))
        raise ValueError(f"Unknown CLogLog method: {method}")


# All references below are nonzero, so atol=0 is intentional: relative error
# remains meaningful for tiny probabilities and must not hide complete underflow.
@pytest.mark.parametrize("method", ["__call__", "deriv", "deriv2"])
@pytest.mark.parametrize("p", [1e-8, 1e-10, 1e-12])
def test_cloglog_tiny_probability_high_precision(p, method):
    actual = getattr(cloglog, method)(p)
    expected = _cloglog_reference(p, method)
    # A few binary64 ulps cover correctly rounded ufunc results without allowing
    # the cancellation error in log(1-p), which is many orders larger here.
    assert_allclose(actual, expected, rtol=3e-15, atol=0)


@pytest.mark.parametrize("method", ["__call__", "deriv", "deriv2"])
@pytest.mark.parametrize(
    "container", [float, list, np.array], ids=["scalar", "list", "array"]
)
def test_cloglog_ordinary_probability_high_precision(method, container):
    values = [0.01, 0.1, 0.5, 0.9]
    p = values[0] if container is float else container(values)
    actual = getattr(cloglog, method)(p)
    expected = np.array(
        [_cloglog_reference(value, method) for value in np.atleast_1d(p)]
    )
    if np.ndim(p) == 0:
        expected = expected[0]
    assert_allclose(actual, expected, rtol=2e-14, atol=0)


@pytest.mark.parametrize(
    "container", [float, list, np.array], ids=["scalar", "list", "array"]
)
def test_cloglog_inverse_high_precision(container):
    values = [-50.0, -40.0, -20.0, -5.0, 0.0, 1.0]
    z = values[1] if container is float else container(values)
    expected = np.array(
        [_cloglog_reference(value, "inverse") for value in np.atleast_1d(z)]
    )
    if np.ndim(z) == 0:
        expected = expected[0]
    assert_allclose(cloglog.inverse(z), expected, rtol=5e-15, atol=0)


@pytest.mark.parametrize("method", ["__call__", "deriv", "deriv2"])
def test_cloglog_float32_tiny_probability(method):
    p = np.array([1e-10, 0.5], dtype=np.float32)
    expected = np.array(
        [_cloglog_reference(value, method) for value in p]
    )
    actual = getattr(cloglog, method)(p)
    # _clean promotes these inputs to float64. Keep the references at float64
    # precision so the old cancellation error cannot hide behind float32 ulps.
    assert_allclose(actual, expected, rtol=3e-14, atol=0)


@pytest.mark.parametrize("method", ["__call__", "deriv", "deriv2"])
def test_cloglog_clipping_boundaries(method):
    eps = np.finfo(float).eps
    p = np.array(
        [
            -np.inf,
            -1.0,
            0.0,
            np.nextafter(eps, 0),
            eps,
            0.5,
            1.0 - eps,
            np.nextafter(1.0 - eps, 1),
            1.0,
            2.0,
            np.inf,
            np.nan,
        ]
    )
    expected = np.array([_cloglog_reference(value, method) for value in p])
    assert_allclose(
        getattr(cloglog, method)(p), expected, rtol=3e-14, atol=0, equal_nan=True
    )


def test_cloglog_inverse_remains_unclipped():
    tiny = cloglog.inverse(-50.0)
    assert 0 < tiny < np.finfo(float).eps
    assert cloglog.inverse(40.0) == 1.0


@pytest.mark.parametrize("z", [-50.0, -40.0, -5.0, 0.0, 1.0])
def test_cloglog_inverse_deriv_high_precision(z):
    expected = _cloglog_reference(z, "inverse_deriv")
    assert_allclose(cloglog.inverse_deriv(z), expected, rtol=5e-15, atol=0)


@pytest.mark.parametrize("p", [0.01, 0.1, 0.5, 0.9])
def test_cloglog_derivatives_complex_step(p):
    h = 1e-20
    p_complex = p + 1j * h
    # Complex-step differentiation has no subtractive cancellation and provides
    # a control independent of both analytic derivative formulas. Tiny-p
    # accuracy is checked separately against Decimal because NumPy's complex
    # log1p path still loses real precision there.
    d1 = cloglog(p_complex).imag / h
    d2 = cloglog.deriv(p_complex).imag / h
    assert_allclose(d1, _cloglog_reference(p, "deriv"), rtol=5e-14, atol=0)
    assert_allclose(d2, _cloglog_reference(p, "deriv2"), rtol=5e-14, atol=0)


@pytest.mark.parametrize("p", [0.05, 0.25, 0.5, 0.9])
def test_cloglog_derivatives_finite_difference(p):
    eps = np.finfo(float).eps
    h1 = np.cbrt(eps)
    h2 = eps**0.25
    d1_numeric = (cloglog(p + h1) - cloglog(p - h1)) / (2 * h1)
    d2_numeric = (cloglog(p + h2) - 2 * cloglog(p) + cloglog(p - h2)) / h2**2
    # Central differences have O(h^2) truncation error; these tolerances are
    # deliberately looser than the high-precision and complex-step controls.
    assert_allclose(cloglog.deriv(p), d1_numeric, rtol=2e-8, atol=0)
    assert_allclose(cloglog.deriv2(p), d2_numeric, rtol=5e-6, atol=0)
