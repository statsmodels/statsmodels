import itertools
import re

import numpy as np
from numpy.testing import assert_allclose
import pandas as pd
import pytest
from scipy import optimize

from statsmodels.robust import norms
from statsmodels.robust.resistant_linear_model import RLMDetSMM
from statsmodels.robust.tools import _var_normal_jump
from statsmodels.tools.numdiff import (  # _approx_fprime_cs_scalar,  # not yet
    _approx_fprime_scalar,
)

from .results import results_norms as res_r
from .results.results_robust_r import results_r

chem = results_r["chem"]["data"]

cases = [
    (norms.Hampel, (1.5, 3.5, 8.), res_r.res_hampel),
    (norms.TukeyBiweight, (4,), res_r.res_biweight),
    (norms.HuberT, (1.345,), res_r.res_huber),
    ]

norms_other = [
    (norms.LeastSquares, ()),
    (norms.TrimmedMean, (1.9,)),  # avoid arg at integer used in example
    (norms.HuberT, ()),
    (norms.AndrewWave, ()),
    (norms.RamsayE, ()),
    (norms.Hampel, ()),
    (norms.TukeyBiweight, ()),
    (norms.TukeyQuartic, ()),
    (norms.StudentT, (2.3849,)),  # c is given, its default warns
    # norms.MQuantileNorm,  # requires keywords in init
    ]

dtypes = ["int", np.float64, np.complex128]


@pytest.mark.parametrize("dtype", dtypes)
@pytest.mark.parametrize("case", cases)
def test_norm(case, dtype):
    ncls, args, res = case
    if ncls == norms.HuberT and dtype == np.complex128:
        # skip for now
        return

    norm = ncls(*args)
    x = np.array([-9, -6, -2, -1, 0, 1, 2, 6, 9], dtype=dtype)

    weights = norm.weights(x)
    rho = norm.rho(x)
    psi = norm.psi(x)
    psi_deriv = norm.psi_deriv(x)
    assert_allclose(weights, res.weights, rtol=1e-12, atol=1e-20)
    assert_allclose(rho, res.rho, rtol=1e-12, atol=1e-20)
    assert_allclose(psi, res.psi, rtol=1e-12, atol=1e-20)
    assert_allclose(psi_deriv, res.psi_deriv, rtol=1e-12, atol=1e-20)

    dtype2 = np.promote_types(dtype, "float")
    assert weights.dtype == dtype2
    assert rho.dtype == dtype2
    assert psi.dtype == dtype2
    assert psi_deriv.dtype == dtype2

    psid = _approx_fprime_scalar(x, norm.rho)
    assert_allclose(psid, res.psi, rtol=1e-6, atol=1e-8)
    psidd = _approx_fprime_scalar(x, norm.psi)
    assert_allclose(psidd, res.psi_deriv, rtol=1e-6, atol=1e-8)

    # complex step derivatives are not yet supported if method uses np.abs
    # psid = _approx_fprime_cs_scalar(x, norm.rho)
    # assert_allclose(psid, res.psi, rtol=1e-12, atol=1e-20)
    # psidd = _approx_fprime_cs_scalar(x, norm.psi)
    # assert_allclose(psidd, res.psi_deriv, rtol=1e-12, atol=1e-20)

    # check scalar value
    methods = ["weights", "rho", "psi", "psi_deriv"]
    for meth in methods:
        resm = [getattr(norm, meth)(xi) for xi in x]
        assert_allclose(resm, getattr(res, meth))


@pytest.mark.parametrize("method", ["rho", "psi", "weights", "psi_deriv"])
@pytest.mark.parametrize("case", norms_other)
def test_norm_array_like_input(case, method):
    # Every method accepts array_like input and returns an ndarray. rho of
    # TukeyBiweight and TukeyQuartic and psi_deriv of AndrewWave,
    # TukeyBiweight and TukeyQuartic raised for a list, and these and
    # psi_deriv of HuberT and RamsayE returned a Series for a Series.
    ncls, args = case
    norm = ncls(*args)
    x = np.array([-9.0, -2.5, -0.5, 0.0, 0.5, 2.5, 9.0])
    expected = getattr(norm, method)(x)
    for z in [x.tolist(), tuple(x), pd.Series(x, index=list("abcdefg"))]:
        actual = getattr(norm, method)(z)
        assert type(actual) is np.ndarray
        assert_allclose(actual, expected, rtol=1e-15)


@pytest.mark.parametrize("case", norms_other)
def test_norms_consistent(case):
    # test that norm methods are consistent with each other
    ncls, args = case
    norm = ncls(*args)
    x = np.array([-9, -6, -2, -1, 0, 1, 2 - 1e-4, 6, 9], dtype=float)
    # 2 - 1e-4 because Hample psi has discontinuity at 2, numdiff problem

    weights = norm.weights(x)
    rho = norm.rho(x)  # not used
    psi = norm.psi(x)
    psi_deriv = norm.psi_deriv(x)

    # check location and u-shape of rho
    assert_allclose(rho[4], 0, atol=1e-12)
    assert np.all(np.diff(rho[4:]) >= 0)
    assert np.all(np.diff(rho[:4]) <= 0)

    # check weights at and around zero
    assert_allclose(weights[4], 1, atol=1e-12)
    assert np.all(norm.weights([-1e-6, 1e-6]) >= 1 - 1e-5)

    # avoid zero division nan:
    assert_allclose(weights, (psi + 1e-50) / (x + 1e-50), rtol=1e-6, atol=1e-8)
    psid = _approx_fprime_scalar(x, norm.rho)
    assert_allclose(psi, psid, rtol=1e-6, atol=1e-6)
    psidd = _approx_fprime_scalar(x, norm.psi)
    assert_allclose(psi_deriv, psidd, rtol=1e-6, atol=1e-8)

    # attributes
    if norm.redescending == "hard":
        assert_allclose(norm.max_rho(), norm.rho(100), rtol=1e-12)
    else:
        assert np.isposinf(norm.max_rho())

    if norm.redescending == "soft":
        # we don't have info where argmax psi is, use simple values for x
        assert norm.psi(100) < norm.psi(2)


# Norms at default and other constants, including asymmetric M-quantile norms,
# with the points where psi or psi_deriv have a kink or a jump
norms_kinks = [
    ("LeastSquares", norms.LeastSquares(), []),
    ("HuberT", norms.HuberT(), [1.345]),
    ("HuberT-2.5", norms.HuberT(t=2.5), [2.5]),
    ("RamsayE", norms.RamsayE(), []),
    ("RamsayE-0.8", norms.RamsayE(a=0.8), []),
    ("AndrewWave", norms.AndrewWave(), [1.339 * np.pi]),
    ("AndrewWave-0.8", norms.AndrewWave(a=0.8), [0.8 * np.pi]),
    ("TrimmedMean", norms.TrimmedMean(), [2.0]),
    ("Hampel", norms.Hampel(), [2.0, 4.0, 8.0]),
    ("Hampel-1.5-3.5-6", norms.Hampel(1.5, 3.5, 6.0), [1.5, 3.5, 6.0]),
    ("TukeyBiweight", norms.TukeyBiweight(), [4.685]),
    ("TukeyBiweight-2.5", norms.TukeyBiweight(c=2.5), [2.5]),
    ("TukeyQuartic", norms.TukeyQuartic(), [3.61752]),
    ("TukeyQuartic-3-k6", norms.TukeyQuartic(c=3.0, k=6), [3.0]),
    ("StudentT", norms.StudentT(c=2.3849), []),
    ("StudentT-1.5-df1", norms.StudentT(c=1.5, df=1), []),
    ("MQuantile-0.25-HuberT", norms.MQuantileNorm(0.25, norms.HuberT()), [1.345]),
    ("MQuantile-0.8-LS", norms.MQuantileNorm(0.8, norms.LeastSquares()), []),
    (
        "MQuantile-0.3-Biweight",
        norms.MQuantileNorm(0.3, norms.TukeyBiweight()),
        [4.685],
    ),
]
norms_kinks_symmetric = [case for case in norms_kinks if "MQuantile" not in case[0]]
x_identity = np.array([-9.0, -4.2, -1.7, -0.3, 0.0, 0.6, 2.2, 3.9, 9.0])


def _integral_from_zero(func, x, kinks):
    """
    Integrate func from 0 to each element of x

    Gauss-Legendre quadrature on the pieces between the kinks at +-kinks. It is
    exact for the norms that are piecewise polynomials.
    """
    nodes, wts = np.polynomial.legendre.leggauss(50)
    out = []
    for xi in x:
        lo, hi = min(0.0, xi), max(0.0, xi)
        inner = [k for kink in kinks for k in (-kink, kink) if lo < k < hi]
        pts = np.array([lo] + sorted(inner) + [hi])
        total = 0.0
        for a, b in itertools.pairwise(pts):
            t = (b - a) / 2 * nodes + (a + b) / 2
            total += (b - a) / 2 * np.sum(wts * func(t))
        out.append(total if xi >= 0 else -total)
    return np.array(out)


@pytest.mark.parametrize(
    "norm, kinks",
    [case[1:] for case in norms_kinks],
    ids=[case[0] for case in norms_kinks],
)
def test_norm_integral_identities(norm, kinks):
    # rho is the integral of psi from zero, rho(0) = 0, and for a continuous
    # psi, psi is the integral of psi_deriv; the quadrature does not use the
    # closed forms of rho and psi
    x = x_identity
    rho_int = _integral_from_zero(norm.psi, x, kinks)
    assert_allclose(norm.rho(x), rho_int, rtol=1e-10)
    if norm.continuous >= 1:
        psi_int = _integral_from_zero(norm.psi_deriv, x, kinks)
        # psi is zero beyond the rejection point of redescending norms, where
        # the quadrature sums terms of order one to zero
        assert_allclose(norm.psi(x), psi_int, rtol=1e-10, atol=1e-12)


@pytest.mark.parametrize(
    "norm, kinks",
    [case[1:] for case in norms_kinks],
    ids=[case[0] for case in norms_kinks],
)
def test_norm_weights_psi_ratio(norm, kinks):
    # weights(z) = psi(z) / z, and at zero the weights are the limit psi'(0)
    x = x_identity[x_identity != 0]
    assert_allclose(norm.weights(x), norm.psi(x) / x, rtol=1e-13)
    # both are within O(1e-8) of the limit, from the left and from the right
    tiny = np.array([-1e-8, 1e-8])
    assert_allclose(norm.weights(tiny), norm.psi_deriv(tiny), rtol=1e-7)
    assert_allclose(norm.weights(np.zeros(1)), norm.psi_deriv(np.zeros(1)), rtol=0)
    assert_allclose(norm.psi_deriv(np.zeros(1)), getattr(norm, "q", 1.0), rtol=0)


@pytest.mark.parametrize(
    "norm",
    [case[1] for case in norms_kinks_symmetric],
    ids=[case[0] for case in norms_kinks_symmetric],
)
def test_norm_symmetry(norm):
    # rho, the weights and psi_deriv are even, psi is odd
    x = np.abs(x_identity)
    assert_allclose(norm.rho(-x), norm.rho(x), rtol=1e-14)
    assert_allclose(norm.psi(-x), -norm.psi(x), rtol=1e-14)
    assert_allclose(norm.weights(-x), norm.weights(x), rtol=1e-14)
    assert_allclose(norm.psi_deriv(-x), norm.psi_deriv(x), rtol=1e-14)


@pytest.mark.parametrize("q", [0.1, 0.5, 0.75])
@pytest.mark.parametrize(
    "base", [norms.LeastSquares(), norms.HuberT(), norms.TukeyBiweight()], ids=repr
)
def test_mquantile_scales_base_norm(base, q):
    # rho_q(u) = q rho(u) for u >= 0 and (1 - q) rho(u) for u < 0, the same
    # factor applies to psi, psi_deriv and the weights
    norm = norms.MQuantileNorm(q, base)
    x = x_identity
    factor = np.where(x < 0, 1 - q, q)
    for method in ["rho", "psi", "psi_deriv", "weights"]:
        expected = factor * getattr(base, method)(x)
        assert_allclose(getattr(norm, method)(x), expected, rtol=1e-15)
    assert_allclose(norm(x), norm.rho(x), rtol=1e-15)


@pytest.mark.parametrize("method", ["rho", "psi", "psi_deriv", "weights"])
@pytest.mark.parametrize(
    "norm, res",
    [
        (norms.HuberT(t=1.345), res_r.res_huber_robustbase),
        (norms.TukeyBiweight(c=4.685061), res_r.res_bisquare_robustbase),
        (
            norms.Hampel(*(np.array([1.5, 3.5, 8.0]) * 0.9016085)),
            res_r.res_hampel_robustbase,
        ),
    ],
    ids=["huber", "bisquare", "hampel"],
)
def test_norm_robustbase(norm, res, method):
    # the biweight rho near zero is a difference of nearly equal terms
    actual = getattr(norm, method)(np.array(res_r.x_robustbase, dtype=float))
    assert_allclose(actual, getattr(res, method), rtol=1e-11)


@pytest.mark.parametrize("bp", sorted(res_r.biweight_bp))
def test_biweight_get_tuning_bp(bp):
    c, eff, scale_bias = norms.TukeyBiweight.get_tuning(bp=bp)
    # the table has six decimals, the references are accurate to 1e-10
    assert_allclose([c, eff, scale_bias], res_r.biweight_bp[bp], rtol=0, atol=6e-7)
    # scale bias is the breakdown point times the maximum of rho, c**2 / 6
    assert_allclose(scale_bias, bp * c**2 / 6, rtol=5e-6)


@pytest.mark.parametrize("eff", sorted(res_r.biweight_eff))
def test_biweight_get_tuning_eff(eff):
    c, bp = norms.TukeyBiweight.get_tuning(eff=eff)
    # the table has six decimals, the references are accurate to 1e-10
    assert_allclose([c, bp], res_r.biweight_eff[eff], rtol=0, atol=6e-7)


@pytest.mark.parametrize("kwds", [{}, {"bp": None, "eff": None}, {"bp": 0.5, "eff": 0.95}])
def test_biweight_get_tuning_one_of_bp_eff(kwds):
    with pytest.raises(ValueError, match="exactly one of bp and eff needs to be"):
        norms.TukeyBiweight.get_tuning(**kwds)


@pytest.mark.parametrize("kwds", [{"bp": 0.42}, {"eff": 0.96}])
def test_biweight_get_tuning_not_tabulated(kwds):
    with pytest.raises(KeyError):
        norms.TukeyBiweight.get_tuning(**kwds)


# Validation of the tuning constants
# ----------------------------------
# The norms with one tuning constant that accepts an array or a scalar.
# The tuple is (class, name of the attribute with the constant).
norms_one_constant = [
    (norms.HuberT, "t"),
    (norms.RamsayE, "a"),
    (norms.AndrewWave, "a"),
    (norms.TrimmedMean, "c"),
    (norms.TukeyBiweight, "c"),
    (norms.TukeyQuartic, "c"),
    (norms.StudentT, "c"),
]

# the subset where the array valued constant is documented
norms_array_constant = [
    (norms.HuberT, "t"),
    (norms.AndrewWave, "a"),
    (norms.TukeyBiweight, "c"),
]

# ways to set the constant: the constructor, `_set_tuning_param` that returns
# a copy, and `_set_tuning_param` that modifies the instance in place
set_ways = ["init", "copy", "inplace"]


def default_norm(cls):
    """Create a norm with the default constants"""
    if cls is norms.StudentT:
        # the default of c warns, it changes after statsmodels 0.18
        return cls(c=2.3849)
    return cls()


def set_constant(cls, name, value, way):
    """Create a norm with the constant `value` in one of the ways"""
    if way == "init":
        return cls(**{name: value})
    norm = default_norm(cls)
    return norm._set_tuning_param(value, inplace=(way == "inplace"))


@pytest.mark.parametrize("way", set_ways)
@pytest.mark.parametrize("value", [0, 0.0, -1.0, -np.inf, np.nan, np.float32(-1)])
@pytest.mark.parametrize("cls, name", norms_one_constant)
def test_invalid_constant_raises(cls, name, value, way):
    # zero, negative or nan constants previously constructed degenerate norms
    # whose psi is identically zero or nan
    if cls is norms.StudentT and -np.inf < value < 0:
        # see test_studentt_negative_c_deprecated
        with pytest.warns(FutureWarning, match="A negative c is deprecated"):
            set_constant(cls, name, value, way)
        return
    with pytest.raises(ValueError, match=f"{name} must be positive, got "):
        set_constant(cls, name, value, way)


@pytest.mark.parametrize("cls, name", norms_one_constant)
def test_invalid_constant_inplace_keeps_state(cls, name):
    norm = default_norm(cls)
    old = getattr(norm, name)
    with pytest.raises(ValueError, match=f"{name} must be positive"):
        norm._set_tuning_param(0.0, inplace=True)
    assert getattr(norm, name) == old


@pytest.mark.parametrize("way", set_ways)
@pytest.mark.parametrize(
    "value, exc, msg",
    [
        (None, TypeError, "must be float_like"),
        ("2", TypeError, "must be float_like"),
        (1 + 1j, TypeError, "must be float_like"),
        (1 + 0j, TypeError, "must be float_like"),
        (np.complex128(2), TypeError, "must be float_like"),
        ([], ValueError, "must not be empty"),
        (np.empty((0, 2)), ValueError, "must not be empty"),
        ([True, True], TypeError, "must be array_like of real numbers"),
        ([1 + 1j, 2.0], TypeError, "must be array_like of real numbers"),
        (["a", "b"], TypeError, "must be array_like of real numbers"),
        ([None, 1.0], TypeError, "must be array_like of real numbers"),
    ],
)
@pytest.mark.parametrize("cls, name", norms_one_constant)
def test_wrong_type_constant_raises(cls, name, value, exc, msg, way):
    if cls is norms.StudentT and value is None and way == "init":
        # None is the default of c, see test_studentt_default_c_deprecated
        with pytest.warns(FutureWarning, match="without c uses c=2.3849"):
            set_constant(cls, name, value, way)
        return
    with pytest.raises(exc, match=f"{name} {msg}"):
        set_constant(cls, name, value, way)


@pytest.mark.parametrize("way", set_ways)
def test_invalid_array_names_elements(way):
    with pytest.raises(ValueError) as excinfo:
        set_constant(norms.HuberT, "t", [1.5, -2.0, np.nan, 3.0], way)
    msg = str(excinfo.value)
    assert "t must be positive" in msg
    assert "t[1]=-2.0" in msg
    assert "t[2]=nan" in msg
    # the valid elements are not reported
    assert "t[0]" not in msg
    assert "t[3]" not in msg

    with pytest.raises(ValueError, match=re.escape("t[1, 0]=-1")):
        set_constant(norms.HuberT, "t", np.array([[1, 2], [-1, 3]]), way)

    # only the first few offending elements are listed
    with pytest.raises(ValueError, match=re.escape("t[4]=0.0, ...")):
        set_constant(norms.HuberT, "t", np.zeros(8), way)


@pytest.mark.parametrize("way", set_ways)
@pytest.mark.parametrize(
    "value",
    [
        1e-3,
        2,
        2.0,
        np.float32(1.5),
        np.int64(3),
        np.int8(3),
        np.uint8(3),
        np.float64(2.5),
        np.inf,
    ],
)
@pytest.mark.parametrize("cls, name", norms_one_constant)
def test_valid_constant_stored_as_float(cls, name, value, way):
    # small integer types overflow or wrap around in the norms
    norm = set_constant(cls, name, value, way)
    stored = getattr(norm, name)
    assert type(stored) is float
    assert_allclose(stored, float(value), rtol=1e-15)


@pytest.mark.parametrize("way", set_ways)
@pytest.mark.parametrize("cls, name", norms_array_constant)
def test_integer_array_constant_stored_as_double(cls, name, way):
    value = np.array([1, 2, 3], dtype=np.uint8)
    norm = set_constant(cls, name, value, way)
    stored = getattr(norm, name)
    assert stored.dtype == np.float64
    assert_allclose(stored, [1.0, 2.0, 3.0], rtol=1e-15)


@pytest.mark.parametrize("way", set_ways)
@pytest.mark.parametrize("cls, name", norms_array_constant)
def test_array_constant_validated(cls, name, way):
    # an array valued constant is checked element-wise and stored as given
    x = np.array([-2.0, -0.5, 0.5, 2.0])
    value = np.array([1.5, 2.0, 1.5, 2.0])
    norm = set_constant(cls, name, value, way)
    assert getattr(norm, name) is value
    assert np.isfinite(norm.psi(x)).all()
    # one invalid element is rejected, the others do not mask it
    for bad in ([1.5, -2.0], [np.nan, 2.0], [1.5, np.nan], [1.5, 0.0]):
        with pytest.raises(ValueError, match=f"{name} must be positive"):
            set_constant(cls, name, np.array(bad), way)


@pytest.mark.parametrize("cls, name", norms_array_constant)
def test_array_constant_matches_elementwise(cls, name):
    # a vector valued tuning constant gives the element-wise results of the
    # same calls with scalars, for every method of the norm
    values = np.array([1.5, 2.5, 1.5, 2.5])
    norm = cls(**{name: values})
    x = np.array([-2.0, -0.5, 0.5, 2.0])
    for method in ["rho", "psi", "psi_deriv", "weights"]:
        combined = getattr(norm, method)(x)
        scalar = np.array(
            [
                getattr(cls(**{name: value}), method)(z)
                for value, z in zip(values, x, strict=True)
            ]
        )
        assert_allclose(combined, scalar, rtol=1e-13)


@pytest.mark.parametrize("cls, name", norms_one_constant)
def test_valid_constants_defaults(cls, name):
    # defaults and custom values remain constructible and finite
    x = np.array([-2.0, -0.5, 0.5, 2.0])
    for norm in [default_norm(cls), cls(**{name: 1.5}), cls(**{name: 5.0})]:
        assert np.isfinite(norm.psi(x)).all()
        assert np.isfinite(norm.weights(x)).all()


@pytest.mark.parametrize("way", set_ways)
@pytest.mark.parametrize(
    "cls, name",
    [
        (norms.TrimmedMean, "c"),
        (norms.TukeyBiweight, "c"),
        (norms.TukeyQuartic, "c"),
        (norms.StudentT, "c"),
    ],
)
def test_inf_constant_limit(cls, name, way):
    # c = inf is the limit where nothing is down-weighted, psi(z) = z
    x = np.array([-9.0, -2.0, 0.5, 6.0])
    norm = set_constant(cls, name, np.inf, way)
    assert_allclose(norm.psi(x), x, rtol=1e-13)
    assert_allclose(norm.weights(x), np.ones(4), rtol=1e-13)


@pytest.mark.parametrize("k", [2, 4, 6, np.int64(4), 4.0, np.float32(2)])
def test_tukeyquartic_valid_k(k):
    norm = norms.TukeyQuartic(c=4.0, k=k)
    assert norm.k is k
    # psi is an odd function for an even power
    x = np.array([0.5, 1.5, 3.0])
    assert_allclose(norm.psi(-x), -norm.psi(x), rtol=1e-13)
    assert norm._set_tuning_param(3.0).k is k
    assert norm._set_tuning_param(3.0, inplace=True).k is k


def test_tukeyquartic_k2_is_biweight():
    x = np.array([-9.0, -2.0, 0.5, 6.0])
    quartic = norms.TukeyQuartic(c=4.685, k=2)
    biweight = norms.TukeyBiweight(c=4.685)
    assert_allclose(quartic.psi(x), biweight.psi(x), rtol=1e-13)
    assert_allclose(quartic.rho(x), biweight.rho(x), rtol=1e-13)


def test_biweight_get_tuning_eff_097():
    # The table entry for an efficiency of 0.97 held the tuning constant and
    # breakdown point for an efficiency of 0.975, (5.596823, 0.087088).
    # Reference values from R 4.6.2, robustbase 0.99.7:
    #   cc <- uniroot(function(c) robustbase:::lmrob.efficiency("bisquare", c,
    #                 rel.tol=1e-13) - 0.97, c(0.5, 20), tol=1e-13)$root
    #   robustbase:::lmrob.bp("bisquare", cc, rel.tol=1e-13)
    expected = [5.3439241367, 0.0946594467]
    # the table has six decimals
    assert_allclose(norms.TukeyBiweight.get_tuning(eff=0.97), expected, atol=6e-7)
    # the MM-step of RLMDetSMM uses the tuning constant for its efficiency
    rng = np.random.default_rng(4414)
    exog = np.column_stack([np.ones(30), rng.standard_normal(30)])
    endog = exog @ [1.0, 2.0] + rng.standard_normal(30)
    model = RLMDetSMM(endog, exog, efficiency=0.97)
    assert_allclose(model.norm_mean.c, expected[0], rtol=2e-7)


@pytest.mark.parametrize("k", [0, -2, 1, 3, 5, -4.0])
def test_tukeyquartic_invalid_k_raises(k):
    with pytest.raises(ValueError, match="k must be a positive even integer"):
        norms.TukeyQuartic(k=k)


@pytest.mark.parametrize("k", [None, "4", 2.5, np.nan, np.inf, 4 + 0j])
def test_tukeyquartic_wrong_type_k_raises(k):
    with pytest.raises(TypeError, match="k must be integer_like"):
        norms.TukeyQuartic(k=k)


@pytest.mark.parametrize(
    "df",
    [0.5, 1, 4, 30.0, np.int64(3), np.int8(3), np.uint8(3), np.float32(2), np.inf],
)
def test_studentt_valid_df(df):
    norm = norms.StudentT(c=2.3849, df=df)
    assert type(norm.df) is float
    assert_allclose(norm.df, float(df), rtol=1e-15)
    # df is kept by _set_tuning_param
    assert norm._set_tuning_param(3.0).df is norm.df
    assert norm._set_tuning_param(3.0, inplace=True).df is norm.df


@pytest.mark.parametrize("df", [0, 0.0, -1, -np.inf, np.nan])
def test_studentt_invalid_df_raises(df):
    with pytest.raises(ValueError, match="df must be positive, got "):
        norms.StudentT(df=df)


@pytest.mark.parametrize(
    "df, exc, msg",
    [
        (None, TypeError, "df must be float_like"),
        ("4", TypeError, "df must be float_like"),
        (4 + 1j, TypeError, "df must be float_like"),
        # df is a scalar
        ([4.0, 5.0], TypeError, "df must be float_like"),
        (np.array([4.0, 5.0]), TypeError, "df must be float_like"),
    ],
)
def test_studentt_wrong_type_df_raises(df, exc, msg):
    with pytest.raises(exc, match=msg):
        norms.StudentT(df=df)


def test_studentt_default_efficiency():
    # The efficiency and tuning constants in the StudentT docstring
    from statsmodels.robust.tools import eff_mvmean, tuning_m_cov_eff

    # the norm depends on c and df only through c**2 * df
    z = np.linspace(-20, 20, 81)
    # the current default
    default = norms.StudentT(c=2.3849, df=4)
    cauchy = norms.StudentT(c=2 * 2.3849, df=1)
    for meth in ["rho", "psi", "weights", "psi_deriv"]:
        res = getattr(default, meth)(z)
        assert_allclose(res, getattr(cauchy, meth)(z), rtol=1e-12)

    # E[psi']**2 / E[psi**2] at the standard normal, by Gauss-Hermite
    # quadrature of the closed forms psi(z) = z / (1 + u) and
    # psi'(z) = (1 - u) / (1 + u)**2 with u = z**2 / (c**2 * df);
    # scipy.integrate.quad gives 0.9928464764203625
    x, w = np.polynomial.hermite_e.hermegauss(200)
    w = w / w.sum()
    u = x**2 / (2.3849**2 * 4)
    eff = (w @ ((1 - u) / (1 + u) ** 2)) ** 2 / (w @ (x / (1 + u)) ** 2)
    assert_allclose(eff, 0.9928464764203625, rtol=1e-10)
    assert_allclose(eff_mvmean(default, 1)[0], eff, rtol=1e-7)

    # 95% efficiency: 2.3849 with df=1 (Menenez et al.), half of it with df=4
    c_df1 = tuning_m_cov_eff(norms.StudentT(df=1), 1, efficiency=0.95)
    assert_allclose(c_df1, 2.3849, rtol=1e-4)
    # the c of the norm is not used
    c_df4 = tuning_m_cov_eff(norms.StudentT(c=1.0, df=4), 1, efficiency=0.95)
    assert_allclose(c_df4, c_df1 / 2, rtol=1e-7)
    assert_allclose(c_df4, 1.1925, rtol=1e-4)


@pytest.mark.parametrize("df", [None, 0.5, 30.0, np.int64(3)])
def test_studentt_default_c_deprecated(df):
    # Without c, c=2.3849 is used for every df, and a FutureWarning says that
    # the default changes to 2.3849 / sqrt(df), the constant for 95%
    # efficiency for every df
    from statsmodels.robust.tools import eff_mvmean

    kwds = {} if df is None else {"df": df}
    df = 4 if df is None else df
    match = re.escape(f"StudentT(df={df}) without c uses c=2.3849")
    for c_kwds in [{}, {"c": None}]:
        with pytest.warns(FutureWarning, match=match) as rec:
            norm = norms.StudentT(**c_kwds, **kwds)
        assert len(rec) == 1
        assert rec[0].filename == __file__
    c_future = 2.3849 / np.sqrt(df)
    assert f"{c_future:.6g} for df={df}" in str(rec[0].message)
    z = np.linspace(-20, 20, 81)
    current = norms.StudentT(c=2.3849, df=df)
    for meth in ["rho", "psi", "weights", "psi_deriv"]:
        res = getattr(norm, meth)(z)
        assert_allclose(res, getattr(current, meth)(z), rtol=1e-15)
    # the future default has 95% efficiency, 2.3849 is rounded
    eff = eff_mvmean(norms.StudentT(c=c_future, df=df), 1)[0]
    assert_allclose(eff, 0.95, rtol=1e-5)


def test_studentt_default_c_df1_unchanged():
    # with df=1 the future default 2.3849 / sqrt(df) is the current one, so
    # there is no warning
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        norm = norms.StudentT(df=1)
    z = np.linspace(-20, 20, 81)
    current = norms.StudentT(c=2.3849, df=1)
    assert_allclose(norm.psi(z), current.psi(z), rtol=1e-15)


@pytest.mark.parametrize("q", [1e-3, 0.25, 0.5, 0.999, np.float32(0.25)])
def test_mquantile_valid_q(q):
    base = norms.HuberT()
    norm = norms.MQuantileNorm(q, base)
    assert norm.q is q
    assert norm.base_norm is base


@pytest.mark.parametrize("q", [0, 1, 0.0, 1.0, -0.1, 1.5, 2, np.nan, np.inf, -np.inf])
def test_mquantile_invalid_q_raises(q):
    with pytest.raises(ValueError, match="q must be between 0 and 1, got "):
        norms.MQuantileNorm(q, norms.HuberT())


@pytest.mark.parametrize("q", [None, "0.5", 0.5 + 0j, [0.5], np.array([0.5, 0.5])])
def test_mquantile_wrong_type_q_raises(q):
    with pytest.raises(TypeError, match="q must be float_like"):
        norms.MQuantileNorm(q, norms.HuberT())


@pytest.mark.parametrize(
    "a, b, c",
    [
        (0.0, 4.0, 8.0),
        (-2.0, 4.0, 8.0),
        (2.0, 1.0, 8.0),
        (2.0, 4.0, 3.0),
        (2.0, 4.0, -8.0),
        (np.nan, 4.0, 8.0),
        (2.0, np.nan, 8.0),
        (2.0, 4.0, np.nan),
        (np.inf, 4.0, 8.0),
        (2.0, np.inf, 8.0),
    ],
)
def test_hampel_invalid_constants_raise(a, b, c):
    with pytest.raises(ValueError, match="must satisfy 0 < a <= b <= c, got a="):
        norms.Hampel(a=a, b=b, c=c)


@pytest.mark.parametrize(
    "a, b, c",
    [
        (1.5, 3.5, 7.0),
        (1, 2, 3),
        (2.0, 2.0, 8.0),
        (2.0, 8.0, 8.0),
        (2.0, 2.0, 2.0),
        (np.float32(1), np.float32(2), np.float32(3)),
        (np.int8(1), np.uint8(2), np.int16(3)),
    ],
)
def test_hampel_valid_constants(a, b, c):
    # ties and a <= b <= c are valid, the constants are stored as float
    norm = norms.Hampel(a=a, b=b, c=c)
    for name, value in zip("abc", (a, b, c), strict=True):
        stored = getattr(norm, name)
        assert type(stored) is float
        assert_allclose(stored, float(value), rtol=1e-15)
    x = np.array([-9.0, -2.0, 0.5, 6.0])
    assert np.isfinite(norm.psi(x)).all()
    assert np.isfinite(norm.weights(x)).all()


@pytest.mark.parametrize("inplace", [False, True])
def test_hampel_set_tuning_param_stored_as_float(inplace):
    norm = norms.Hampel()._set_tuning_param(np.int8(8), inplace=inplace)
    for name, value in zip("abc", (2.0, 4.0, 8.0), strict=True):
        stored = getattr(norm, name)
        assert type(stored) is float
        assert_allclose(stored, value, rtol=1e-15)


@pytest.mark.parametrize(
    "a, b, c", [(1.0, 2.0, np.inf), (1.0, np.inf, np.inf), (np.inf,) * 3]
)
def test_hampel_inf_constants(a, b, c):
    # inf is the limit with no down-weighting, psi(z) = z for z <= a
    norm = norms.Hampel(a=a, b=b, c=c)
    x = np.array([-0.9, 0.5])
    assert_allclose(norm.psi(x), x, rtol=1e-13)
    assert_allclose(norm.weights(x), np.ones(2), rtol=1e-13)


@pytest.mark.parametrize("pos", ["a", "b", "c"])
@pytest.mark.parametrize(
    "value",
    [
        None,
        "2",
        1 + 1j,
        [],
        # arrays do not work in the methods of the norm, a scalar is required
        [2.0],
        [2.0, 2.0, 2.0, 2.0],
        np.ones(4),
    ],
)
def test_hampel_scalar_required(pos, value):
    constants = dict(a=2.0, b=4.0, c=8.0)
    constants[pos] = value
    with pytest.raises(TypeError, match=f"{pos} must be float_like"):
        norms.Hampel(**constants)


@pytest.mark.parametrize("pos", ["a", "b", "c"])
def test_hampel_zero_dim_constant(pos):
    # a 0-d array is the scalar it holds, as in float_like
    constants = dict(a=2.0, b=4.0, c=8.0)
    ref = norms.Hampel(**constants)
    constants[pos] = np.array(constants[pos])
    norm = norms.Hampel(**constants)
    z = np.linspace(-10, 10, 41)
    for method in ("rho", "psi", "weights", "psi_deriv"):
        assert_allclose(getattr(norm, method)(z), getattr(ref, method)(z), rtol=1e-15)


@pytest.mark.parametrize("inplace", [False, True])
def test_hampel_set_tuning_param(inplace):
    norm = norms.Hampel()
    res = norm._set_tuning_param(6, inplace=inplace)
    assert (res is norm) == inplace
    assert (res.a, res.b, res.c) == (1.5, 3.0, 6)
    # a copy leaves the original unchanged, in place modifies it
    assert (norm.a, norm.b, norm.c) == ((1.5, 3.0, 6) if inplace else (2, 4, 8))
    assert np.isfinite(res.psi(np.array([-9.0, 1.0, 5.0]))).all()


@pytest.mark.parametrize("inplace", [False, True])
@pytest.mark.parametrize("c", [-1.0, 0, np.nan, -np.inf])
def test_hampel_set_tuning_param_invalid(c, inplace):
    # the message refers to the value that was passed, not to the derived a, b
    norm = norms.Hampel()
    with pytest.raises(ValueError, match="c must be positive, got ") as excinfo:
        norm._set_tuning_param(c, inplace=inplace)
    assert "a=" not in str(excinfo.value)
    assert (norm.a, norm.b, norm.c) == (2, 4, 8)


@pytest.mark.parametrize("inplace", [False, True])
@pytest.mark.parametrize("c", [None, "8", 1 + 1j, [], np.ones(3)])
def test_hampel_set_tuning_param_wrong_type(c, inplace):
    norm = norms.Hampel()
    with pytest.raises(TypeError, match="c must be "):
        norm._set_tuning_param(c, inplace=inplace)
    assert (norm.a, norm.b, norm.c) == (2, 4, 8)


def test_hampel_set_tuning_param_inf():
    norm = norms.Hampel()._set_tuning_param(np.inf, inplace=True)
    assert (norm.a, norm.b, norm.c) == (np.inf, np.inf, np.inf)


def assert_same_norm(norm, expected):
    z = np.array([-9.0, -2.5, -0.5, 0.0, 0.5, 2.5])
    # the length of z fits an array valued constant with two elements
    for method in ("rho", "psi", "weights", "psi_deriv"):
        for points in (z[:2], z[2:4], z[4:]):
            actual = getattr(norm, method)(points)
            assert_allclose(actual, getattr(expected, method)(points), rtol=1e-14)


@pytest.mark.parametrize("way", set_ways)
@pytest.mark.parametrize("cls, name", norms_one_constant)
def test_bool_constant_deprecated(cls, name, way):
    with pytest.warns(FutureWarning, match=f"{name} of type bool") as rec:
        norm = set_constant(cls, name, True, way)
    assert rec[0].filename == __file__
    assert type(getattr(norm, name)) is float
    assert_same_norm(norm, set_constant(cls, name, 1.0, way))


@pytest.mark.parametrize("way", set_ways)
@pytest.mark.parametrize(
    "value",
    [np.array([True, True]), np.array([1.5, 2], dtype=object)],
    ids=["bool", "object"],
)
@pytest.mark.parametrize("cls, name", norms_one_constant)
def test_bool_object_array_constant_deprecated(cls, name, value, way):
    with pytest.warns(FutureWarning, match=f"as {name} is deprecated") as rec:
        norm = set_constant(cls, name, value, way)
    assert rec[0].filename == __file__
    assert getattr(norm, name).dtype == np.double
    assert_same_norm(norm, set_constant(cls, name, value.astype(float), way))


def test_bool_array_constant_with_false_raises():
    with pytest.raises(ValueError, match="t must be positive"):
        norms.HuberT(np.array([True, False]))


@pytest.mark.parametrize("pos", ["a", "b", "c"])
def test_hampel_size_one_array_deprecated(pos):
    constants = dict(a=2.0, b=4.0, c=8.0)
    expected = norms.Hampel(**constants)
    constants[pos] = np.array([constants[pos]])
    with pytest.warns(FutureWarning, match=f"one element as {pos}") as rec:
        norm = norms.Hampel(**constants)
    assert rec[0].filename == __file__
    assert type(getattr(norm, pos)) is float
    assert_same_norm(norm, expected)


@pytest.mark.parametrize("inplace", [False, True])
def test_hampel_set_tuning_param_size_one_array_deprecated(inplace):
    with pytest.warns(FutureWarning, match="one element as c") as rec:
        norm = norms.Hampel()._set_tuning_param(np.array([6]), inplace=inplace)
    assert rec[0].filename == __file__
    assert (norm.a, norm.b, norm.c) == (1.5, 3.0, 6.0)


@pytest.mark.parametrize("df", [np.array([4.0]), np.array([[4]])])
def test_studentt_size_one_array_df_deprecated(df):
    with pytest.warns(FutureWarning, match="one element as df") as rec:
        norm = norms.StudentT(c=2.0, df=df)
    assert rec[0].filename == __file__
    assert norm.df == 4.0
    assert_same_norm(norm, norms.StudentT(c=2.0, df=4.0))


@pytest.mark.parametrize("way", set_ways)
@pytest.mark.parametrize("c", [-1.0, -2, np.float32(-1.5), np.array(-3.0)])
def test_studentt_negative_c_deprecated(c, way):
    with pytest.warns(FutureWarning, match="A negative c is deprecated") as rec:
        norm = set_constant(norms.StudentT, "c", c, way)
    assert rec[0].filename == __file__
    assert norm.c == -float(c)
    assert_same_norm(norm, set_constant(norms.StudentT, "c", -float(c), way))


@pytest.mark.parametrize("q", [np.array([0.3]), np.array([[0.3]])])
def test_mquantile_size_one_array_q_deprecated(q):
    with pytest.warns(FutureWarning, match="one element as q") as rec:
        norm = norms.MQuantileNorm(q, norms.HuberT())
    assert rec[0].filename == __file__
    assert norm.q == 0.3
    z = np.array([-9.0, -0.5, 0.5, 9.0])
    expected = norms.MQuantileNorm(0.3, norms.HuberT())
    assert_allclose(norm.psi(z), expected.psi(z), rtol=1e-15)


@pytest.mark.parametrize("initial", [None, 0.5, [0.5]])
def test_estimate_location_zero_weights(initial):
    # Both observations are 5 scale units from the start, beyond the
    # rejection point 4.685 of the biweight, so all weights are zero and the
    # start, here the median, is returned without iterating
    x = np.array([0.0, 1.0])
    mu = norms.estimate_location(
        x, 0.1, norm=norms.TukeyBiweight(), initial=initial
    )
    assert np.ndim(mu) == 0
    assert_allclose(mu, np.median(x), rtol=1e-15)


def test_estimate_location_no_convergence():
    x = np.random.default_rng(4413).standard_t(3, size=50)
    with pytest.raises(ValueError, match="failed to converge in 2 iterations"):
        norms.estimate_location(x, 1.0, maxiter=2, tol=1e-14)
    # with enough iterations the Huber estimate solves sum psi(x - mu) = 0,
    # compare with a root of the estimating equation found by bisection
    norm = norms.HuberT()
    mu = norms.estimate_location(x, 1.0, norm=norm, maxiter=200, tol=1e-12)
    root = optimize.brentq(lambda m: norm.psi(x - m).sum(), x.min(), x.max(), xtol=1e-14)
    assert_allclose(mu, root, rtol=1e-10)


@pytest.mark.parametrize("keepdims", [False, True])
@pytest.mark.parametrize("axis", [0, 1, 2, -1, -2, -3])
def test_estimate_location_axis(axis, keepdims):
    # An axis other than 0 used to raise a broadcast error
    x = np.random.default_rng(4410).standard_normal((9, 11, 13)) * 2 + 5
    center = np.median(x, axis=axis, keepdims=True)
    scale = np.median(np.abs(x - center), axis=axis) / 0.6745
    norm = norms.HuberT()
    mu = norms.estimate_location(
        x,
        np.expand_dims(scale, axis) if keepdims else scale,
        norm=norm,
        axis=axis,
        maxiter=500,
        tol=1e-12,
    )
    assert mu.shape == scale.shape
    # mu solves the estimating equation along axis; the terms are O(1) and
    # sum to zero at the solution, so the check needs an atol
    z = (x - np.expand_dims(mu, axis)) / np.expand_dims(scale, axis)
    assert_allclose(np.sum(norm.psi(z), axis=axis), 0, atol=1e-8)
    # and each slice along axis gives the same location on its own
    xm = np.moveaxis(x, axis, -1).reshape(-1, x.shape[axis])
    expected = [
        norms.estimate_location(v, sv, norm=norm, maxiter=500, tol=1e-12)
        for v, sv in zip(xm, scale.ravel(), strict=True)
    ]
    assert_allclose(mu, np.reshape(expected, scale.shape), rtol=1e-10)


def test_estimate_location_square_axis1():
    # With a square array the location of the reduced shape used to
    # broadcast along the last axis and gave a wrong location
    rng = np.random.default_rng(4411)
    x = rng.standard_normal((6, 6)) * np.arange(1.0, 7.0)[:, None] + 5
    initial = np.median(x, axis=1)
    mu = norms.estimate_location(
        x, 1.0, axis=1, initial=initial, maxiter=500, tol=1e-12
    )
    expected = [
        norms.estimate_location(row, 1.0, maxiter=500, tol=1e-12) for row in x
    ]
    assert_allclose(mu, expected, rtol=1e-10)


def test_estimate_location_axis_none():
    x = np.random.default_rng(4412).standard_normal((5, 4)) + 2
    mu = norms.estimate_location(x, 1.5, axis=None, maxiter=500, tol=1e-12)
    assert np.ndim(mu) == 0
    expected = norms.estimate_location(x.ravel(), 1.5, maxiter=500, tol=1e-12)
    assert_allclose(mu, expected, rtol=1e-12)


@pytest.mark.parametrize("dtype", [np.int8, np.uint8, np.int16, np.int32])
def test_least_squares_rho_small_integers(dtype):
    # the squares of small integers wrapped around
    z = np.array([1, 20, np.iinfo(dtype).max], dtype=dtype)
    rho = norms.LeastSquares().rho(z)
    assert_allclose(rho, 0.5 * z.astype(float) ** 2, rtol=1e-15)
    assert_allclose(norms.LeastSquares().rho(z[1]), 200.0, rtol=1e-15)


@pytest.mark.parametrize(
    "norm, case",
    [
        (norms.HuberT(), "huber"),
        (norms.HuberT(), "huberM"),
        (norms.Hampel(), "hampel"),
        (norms.TukeyBiweight(), "biweight"),
        (norms.AndrewWave(), "andrew"),
        (norms.RamsayE(), "ramsay"),
        (norms.TukeyQuartic(), "quartic"),
        (norms.StudentT(df=1), "t1"),
        (norms.TrimmedMean(), "trimmed"),
        (norms.MQuantileNorm(0.2, norms.HuberT()), "mq20"),
    ],
)
def test_estimate_location_r(norm, case):
    # robustbase::huberM and MASS::rlm on a constant, at the scale of R.
    # MASS::chem has an outlier, 28.95
    expected = results_r[f"location_{case}"]
    mu = norms.estimate_location(chem, expected["scale"], norm, maxiter=500, tol=1e-13)
    assert_allclose(mu, expected["mu"], rtol=1e-11)
    # default convergence tolerance
    mu = norms.estimate_location(chem, expected["scale"], norm, maxiter=500)
    assert_allclose(mu, expected["mu"], rtol=1e-6)


@pytest.mark.parametrize(
    "norm, case",
    [
        (norms.HuberT(), "huber"),
        (norms.TukeyBiweight(), "biweight"),
        (norms.RamsayE(), "ramsay"),
        (norms.TukeyQuartic(), "quartic"),
        (norms.StudentT(df=1), "t1"),
        (norms.StudentT(c=1.5, df=4), "t4"),
        (norms.TrimmedMean(), "trimmed"),
    ],
)
def test_efficiency_r(norm, case):
    # numerical integration in R of the weights used in rlm
    eff = 1 / _var_normal_jump(norm)
    assert_allclose(eff, results_r[f"efficiency_{case}"]["eff"], rtol=1e-6)
