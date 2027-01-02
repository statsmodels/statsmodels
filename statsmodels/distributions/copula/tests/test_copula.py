"""
Created on Thu Jan 14 23:32:57 2021

Author: Josef Perktold
License: BSD-3

"""

from statsmodels.compat.pytest import pytest_warns

import json
from pathlib import Path
from unittest import mock
import warnings

import numpy as np
from numpy.testing import assert_allclose, assert_array_almost_equal
import pytest
from scipy import stats

from statsmodels.datasets import macrodata
from statsmodels.distributions.copula.archimedean import (
    ArchimedeanCopula,
    ClaytonCopula,
    FrankCopula,
    GumbelCopula,
    _debyem1_expansion,
)
from statsmodels.distributions.copula.copulas import Copula, CopulaDistribution
import statsmodels.distributions.copula.depfunc_ev as trev
from statsmodels.distributions.copula.elliptical import (
    GaussianCopula,
    StudentTCopula,
)
from statsmodels.distributions.copula.extreme_value import (
    ExtremeValueCopula,
    copula_bv_ev,
)
from statsmodels.distributions.copula.other_copulas import (
    IndependenceCopula,
    rvs_kernel,
)
import statsmodels.distributions.copula.transforms as tra
from statsmodels.distributions.tools import (
    approx_copula_pdf,
    frequencies_fromdata,
)
from statsmodels.tools.numdiff import approx_fprime_cs, approx_hess

uniform = stats.uniform

# see results/generate_results_copula.R
RESULTS_R = json.loads(
    (Path(__file__).parent / "results" / "results_copula_r.json").read_text()
)


ev_list = [
    # bilogistic: reference value from an independent computation of the
    # dependence function by root finding, see test_bilogistic_quad
    [trev.transform_bilogistic, 0.5, 0.9, (0.25, 0.05), 0.4999772416110633],
    [trev.transform_tawn, 0.5, 0.9, (0.5, 0.5, 0.5), 0.4724570876035117],
    # note evd has asymmetry reversed, interchange variables
    [trev.transform_tawn2, 0.5, 0.9, (0.25, 0.05), 0.464357480263932],
    [trev.transform_tawn2, 0.5, 0.9, (0.5, 0.25), 0.4916117128670654],
    [trev.transform_tawn2, 0.9, 0.5, (0.5, 0.25), 0.48340673415789],
    # note evd has parameter for hr 1/lmbda (inverse of our parameter)
    [trev.transform_hr, 0.5, 0.9, (2,), 0.4551235014298542],
    [trev.transform_joe, 0.5, 0.9, (0.5, 0.75, 1 / 0.25), 0.4543698299835434],
    [trev.transform_joe, 0.9, 0.5, (0.5, 0.75, 1 / 0.25), 0.4539773435983587],
    # tev is against R `copula` package
    # > cop = tevCopula(0.8, df = 4)
    # > pCopula(c(0.5, 0.75), cop)
    # [1] 0.456807960674953
    # > pCopula(c(0.5, 0.9), cop)
    # [1] 0.4911039761533587
    [trev.transform_tev, 0.5, 0.75, (0.8, 4), 0.456807960674953],
    [trev.transform_tev, 0.5, 0.9, (0.8, 4), 0.4911039761533587],
]

ev_dep_list = [
    # [trev.transform_bilogistic, 0.5, 0.9, (0.25, 0.05), 0.5],
    [
        trev.transform_tawn,
        0.5,
        0.9,
        (0.5, 0.5, 0.5),
        0.4724570876035117,
        [0.8952847075210475, 0.8535533905932737, 0.8952847075210475],
    ],
    # abvevd(c(0.25, 0.5, 0.75), dep=0.25, asy = c(0.5, 0.75), model = "alog")
    [
        trev.transform_tawn,
        0.5,
        0.9,
        (0.5, 0.75, 0.25),
        0.4724570876035117,
        [0.8753426223607659, 0.7672861240893745, 0.8182268471629245],
    ],
    [
        trev.transform_tawn2,
        0.4,
        0.9,
        (0.3, 0.2),
        0,
        [0.8968750000000001, 0.8500000000000000, 0.8781249999999999],
    ],
    # # note evd has asymmetry reversed, interchange variables - NOT anymore
    # [trev.transform_tawn2, 0.9, 0.5, (0.25, 0.05), 0.464357480263932],
    # [trev.transform_tawn2, 0.9, 0.5, (0.5, 0.25), 0.4916117128670654],
    # [trev.transform_tawn2, 0.5, 0.9, (0.5, 0.25), 0.48340673415789],
    # # note evd has parameter for hr 1/lmbda (inverse of our parameter)
    [
        trev.transform_hr,
        0.5,
        0.9,
        (1 / 2,),
        0.4551235014298542,
        [0.7774638908611127, 0.6914624612740130, 0.7774638908611127],
    ],
    # [trev.transform_joe, 0.5, 0.9, (0.5, 0.75, 1/0.25), 0.4543698299835434],
    # [trev.transform_joe, 0.9, 0.5, (0.5, 0.75, 1/0.25), 0.4539773435983587],
    # > abvevd(c(0.25, 0.5, 0.75), dep=0.75, asy=c(0.5, 0.75), model="aneglog")
    # [1] 0.9139915932031195 0.8803412942173715 0.8993537417026507
    [
        trev.transform_joe,
        0.5,
        0.9,
        (0.5, 0.75, 1 / 0.75),
        0.0,
        [0.9139915932031195, 0.8803412942173715, 0.8993537417026507],
    ],
]


cop_list = [
    [
        tra.TransfFrank,
        [0.5, 0.9],
        (2,),
        0.4710805107852225,
        0.9257812360337806,
        FrankCopula,
    ],
    [
        tra.TransfGumbel,
        [0.5, 0.9],
        (2,),
        0.4960348880595387,
        0.3973548776136501,
        GumbelCopula,
    ],
    [
        tra.TransfClayton,
        [0.5, 0.9],
        (2,),
        0.485954322440435,
        0.8921974147432954,
        ClaytonCopula,
    ],
    [tra.TransfIndep, [0.5, 0.5], (), 0.25, 1, IndependenceCopula],
]


# separate mv list because test_copulas_distr not yet adjusted
copk_list = [
    # k_dim = 3
    [
        tra.TransfGumbel,
        [0.6, 0.5, 0.9],
        (2,),
        0.4200146617837097,
        0.7507987484870147,
        GumbelCopula,
    ],
    [
        tra.TransfClayton,
        [0.6, 0.5, 0.9],
        (2,),
        0.4078289289864994,
        1.430033358494079,
        ClaytonCopula,
    ],
    [
        tra.TransfFrank,
        [0.6, 0.5, 0.9],
        (2,),
        0.3397845258821868,
        1.123811705698149,
        FrankCopula,
    ],
    # k_dim = 4
    [
        tra.TransfGumbel,
        [0.6, 0.5, 0.9, 0.1],
        (2,),
        0.08538643946528957,
        0.05130542596740889,
        GumbelCopula,
    ],
    [
        tra.TransfClayton,
        [0.6, 0.5, 0.9, 0.1],
        (2,),
        0.09758427058689817,
        0.00428071573295176,
        ClaytonCopula,
    ],
    [
        tra.TransfFrank,
        [0.6, 0.5, 0.9, 0.1],
        (2,),
        0.05456579067435671,
        0.4089534511841545,
        FrankCopula,
    ],
    [tra.TransfIndep, [0.5, 0.5, 0.5, 0.5], (), 0.0625, 1, IndependenceCopula],
]

# archimedean with pdf only for k_dim <= 4
cop_2d = [
    [tra.TransfFrank, (2,), FrankCopula],
    [tra.TransfGumbel, (2,), GumbelCopula],
    # [tra.TransfClayton, (2,), ClaytonCopula],
    # [tra.TransfIndep, (), IndependenceCopula],
]

gev_list = [
    # [cop.transform_tawn, 0.5, 0.9, (0.5, 0.5, 0.5), 0.4724570876035117],
    # > pbvevd(c(0.5,0.9), dep = 0.25, asy = c(0.5, 0.5), model = "alog")
    # [trev.transform_tawn, 0.5, 0.9, (0.5, 0.5, 0.25),
    #  0.4386367545837274, 0.12227570158361],
    [
        trev.transform_tawn,
        0.5,
        0.9,
        (0.5, 0.75, 0.25),
        0.4868879662205026,
        0.4646154226541540,
        0.1897142141905908,
    ],
    [
        trev.transform_tawn2,
        0.4,
        0.9,
        (0.3, 0.2),
        0.3838690483829361,
        0.3989785485000293,
        0.1084278364284748,
    ],
    # [trev.transform_tawn2, 0.5, 0.5, (0.5, 0.25), 0.387629940606913,
    # 0.1383277275273335],
    # [trev.transform_tawn2, 0.9, 0.5, (0.5, 0.25), 0.4519820720233402,
    # 0.1162545305128522],  # fails in pdf
    # note evd has parameter for hr 1/lmbda (inverse of our parameter)
    [
        trev.transform_hr,
        0.4,
        0.9,
        (2,),
        0.36459381872178737,
        0.34879372499897571,
        0.09305880295825367,
    ],
    # [trev.transform_joe, 0.5, 0.9, (0.5, 0.75, 1/0.25), 0.3700584213780548,
    # 0.08992436735088952],
    [
        trev.transform_joe,
        0.4,
        0.9,
        (0.5, 0.75, 1 / 0.25),
        0.36391125216656162,
        0.34752631779552950,
        0.09316705199822513,
    ],
]


def check_cop_rvs(cop, rvs=None, nobs=2000, k=10, use_pdf=True, rng=None):
    if rvs is None:
        rvs = cop.rvs(nobs, rng=rng)
    else:
        nobs = rvs.shape[0]
    with pytest.warns(FutureWarning, match="frequencies_fromdata is deprecated"):
        freq = frequencies_fromdata(rvs, k, use_ranks=True)
    with pytest.warns(FutureWarning, match="approx_copula_pdf is deprecated"):
        pdfg = approx_copula_pdf(
            cop, k_bins=k, force_uniform=True, use_pdf=use_pdf, rng=rng
        )
    count_pdf = pdfg * nobs

    freq = freq.ravel()
    count_pdf = count_pdf.ravel()

    chi2_test = stats.chisquare(freq, count_pdf)
    return chi2_test, rvs


extrali = [
    [trev.transform_tawn, 0.5, 0.9, (0.8, 0.5, 0.75), 0.4724570876035117],
    [trev.transform_tawn, 0.5, 0.9, (0.5, 0.75, 0.5), 0.4724570876035117],
    [trev.transform_tawn, 0.6, 0.4, (0.2, 0.7, 0.6), 0.4724570876035117],
]


@pytest.mark.parametrize("case", ev_list + extrali)
def test_ev_copula(case):
    # check ev copulas, cdf and transform against R `evd` package
    ev_tr, v1, v2, args, res1 = case
    # Smoke test
    copula_bv_ev([v1, v2], ev_tr, args=args)
    # assert_allclose(res, res1, rtol=1e-13)

    # check derivatives of dependence function
    if ev_tr in (trev.transform_bilogistic, trev.transform_tev):
        return
    d1_res = approx_fprime_cs(np.array([v1, v2]), ev_tr.evaluate, args=args)
    d1_res = np.diag(d1_res)
    d1 = ev_tr.deriv(np.array([v1, v2]), *args)
    assert_allclose(d1, d1_res, rtol=1e-8)

    d1_res = approx_hess(np.array([0.5]), ev_tr.evaluate, args=args)
    d1_res = np.diag(d1_res)
    d1 = ev_tr.deriv2(0.5, *args)
    assert_allclose(d1, d1_res, rtol=1e-7)


@pytest.mark.parametrize("args", [(0.8, 4), (0.3, 1.5)])
def test_ev_tev_deriv(args):
    # The t-EV dependence function has no closed form derivatives, the
    # numerical derivatives of the base class need the shape parameters.
    # Reference values of the R package copula (1.1.7)
    # library(copula)
    # cop <- tevCopula(0.8, df=4, df.fixed=TRUE)  # and tevCopula(0.3, 1.5, ...)
    # w <- c(0.1, 0.25, 0.5, 0.75, 0.9)
    # copula:::dAdu(cop, w)   # der1 and der2
    # u <- cbind(c(0.3, 0.5, 0.8, 0.6), c(0.6, 0.9, 0.2, 0.7))
    # dCopula(u, cop)
    ref = {
        (0.8, 4): (
            [-0.7688753269692774, -0.5003412696737944, 0.0,
             0.5003412696737946, 0.7688753269692774],
            [1.711889885767111, 1.885556480134268, 2.062648062470964,
             1.885556480134267, 1.71188988576711],
            [0.9994083203537778, 0.5628248621853025, 0.4254951735448057,
             1.373721746751059],
        ),
        (0.3, 1.5): (
            [-0.5352545726154284, -0.356253494987739, 0.0,
             0.356253494987739, 0.5352545726154285],
            [1.130415887517002, 1.284950168849331, 1.504961689841639,
             1.284950168849332, 1.130415887517004],
            [0.9965300466648049, 0.6907876699514158, 0.6182625357827732,
             1.24959806411467],
        ),
    }
    d1_ref, d2_ref, pdf_ref = ref[args]
    w = np.array([0.1, 0.25, 0.5, 0.75, 0.9])
    tr = trev.transform_tev
    # central difference: error of order 1e-10, zero at the symmetric point
    # 0.5 only up to this error (atol)
    assert_allclose(tr.deriv(w, *args), d1_ref, rtol=1e-8, atol=1e-9)
    # numerical Hessian, relative error of order 1e-7
    assert_allclose(tr.deriv2(w, *args), d2_ref, rtol=1e-6)
    # scalar and (n, 1) input
    assert np.shape(tr.deriv(0.25, *args)) == ()
    assert np.shape(tr.deriv2(0.25, *args)) == ()
    assert_allclose(tr.deriv(0.25, *args), d1_ref[1], rtol=1e-8)
    assert_allclose(tr.deriv2(0.25, *args), d2_ref[1], rtol=1e-6)
    assert_allclose(tr.deriv2(w[:2, None], *args), np.array(d2_ref[:2])[:, None], rtol=1e-6)
    assert_allclose(tr.deriv2(w[1:2], *args), d2_ref[1:2], rtol=1e-6)

    # the pdf of the copula uses both derivatives
    u = np.array([[0.3, 0.6], [0.5, 0.9], [0.8, 0.2], [0.6, 0.7]])
    cop = ExtremeValueCopula(tr)
    assert_allclose(cop.pdf(u, args), pdf_ref, rtol=1e-6)
    # atol: the pdf is 0.9994 at the first point, so that its log is of the
    # order of the absolute error 1e-8 of the pdf
    assert_allclose(cop.logpdf(u, args), np.log(pdf_ref), rtol=1e-6, atol=1e-7)
    # a single point and a single row
    assert_allclose(cop.pdf(u[0], args), pdf_ref[0], rtol=1e-6)
    assert_allclose(cop.pdf(u[:1], args), pdf_ref[:1], rtol=1e-6)


def test_pickand_deriv_args():
    # derivatives of a dependence function with parameters that does not
    # define them: A(t) = 1 - a t (1 - t), A' = a (2 t - 1) and A'' = 2 a
    class Quadratic(trev.PickandDependence):
        k_args = 1

        def evaluate(self, t, a):
            return 1 - a * t * (1 - t)

    tr = Quadratic()
    t = np.array([0.1, 0.4, 0.7])
    # central difference error of order 1e-11
    assert_allclose(tr.deriv(t, 0.5), 0.5 * (2 * t - 1), rtol=1e-8, atol=1e-10)
    assert_allclose(tr.deriv2(t, 0.5), 1.0, rtol=1e-5)

    # without parameters the complex step derivative is used, exact up to
    # rounding
    class QuadraticNoArgs(trev.PickandDependence):
        k_args = 0

        def evaluate(self, t):
            return 1 - t * (1 - t) / 2

    assert_allclose(QuadraticNoArgs().deriv(t), t - 0.5, rtol=1e-14)


@pytest.mark.parametrize(
    "ev_tr, args",
    [
        (trev.transform_tawn, (0.5, 0.75, 0.25)),
        (trev.transform_joe, (0.5, 0.75, 4.0)),
        (trev.transform_tawn2, (0.5, 0.25)),
        (trev.transform_hr, (0.5,)),
        (trev.transform_tev, (0.8, 4)),
    ],
)
@pytest.mark.parametrize("method", ["evaluate", "deriv", "deriv2"])
def test_ev_depfunc_array_like(ev_tr, args, method):
    # t is documented as array_like: lists and tuples give the same result as
    # arrays, and the shape of an (n, 1) array is kept
    func = getattr(ev_tr, method)
    t = np.array([0.1, 0.35, 0.8])
    expected = func(t, *args)
    assert_allclose(func(list(t), *args), expected, rtol=1e-13)
    assert_allclose(func(tuple(t), *args), expected, rtol=1e-13)
    res = func(t[:, None].tolist(), *args)
    assert res.shape == (3, 1)
    assert_allclose(res[:, 0], expected, rtol=1e-13)
    # python float, the result is a scalar
    assert np.shape(func(0.35, *args)) == ()
    assert_allclose(func(0.35, *args), expected[1], rtol=1e-13)


def test_clayton_inverse_array_like():
    # phi is documented as array_like
    tr = tra.TransfClayton()
    phi = np.array([0.1, 1.0, 3.0])
    expected = (1 + phi) ** (-1 / 2.0)
    assert_allclose(tr.inverse(phi, 2.0), expected, rtol=1e-14)
    assert_allclose(tr.inverse(list(phi), 2.0), expected, rtol=1e-14)
    assert_allclose(tr.inverse(tuple(phi), 2.0), expected, rtol=1e-14)
    assert np.shape(tr.inverse(1.0, 2.0)) == ()
    assert_allclose(tr.inverse(1.0, 2.0), expected[1], rtol=1e-14)


@pytest.mark.parametrize("case", ev_dep_list)
def test_ev_dep(case):
    ev_tr, v1, v2, args, res1, res2 = case
    t = np.array([0.25, 0.5, 0.75])
    df = ev_tr(t, *args)
    assert_allclose(df, res2, rtol=1e-13)


@pytest.mark.parametrize(
    "args", [(0.25, 0.05), (0.5, 0.25), (0.25, 0.5), (0.3, 0.7), (0.9, 0.9), (-0.5, -2.0)]
)
@pytest.mark.parametrize("t", [0.01, 0.1, 0.15, 0.5, 0.9, 0.99])
def test_bilogistic_quad(args, t):
    # The integrand of the bilogistic dependence function is the maximum of
    # two terms that cross once. Compare with the integral computed from
    # the root w* of the crossing, where each side has a closed form.
    # The result must not warn: the test fails on IntegrationWarning
    from scipy.optimize import brentq

    beta, delta = args

    def diff(w):
        return (1 - beta) * (1 - t) * w**-beta - (1 - delta) * t * (1 - w) ** -delta

    # no crossing if a term is larger everywhere
    lo, hi = 1e-300, 1 - 1e-16
    if diff(lo) * diff(hi) > 0:
        expected = (1 - t) if diff(lo) > 0 else t
    else:
        ws = brentq(diff, lo, hi, xtol=1e-300, rtol=1e-15, maxiter=1000)
        if beta > 0:
            expected = (1 - t) * ws ** (1 - beta) + t * (1 - ws) ** (1 - delta)
        else:
            expected = t * (1 - (1 - ws) ** (1 - delta)) + (1 - t) * (
                1 - ws ** (1 - beta)
            )
    # tolerance of the quadrature for an integrand that is singular at the
    # boundary
    assert_allclose(trev.transform_bilogistic(t, *args), expected, rtol=1e-8)


@pytest.mark.parametrize("case", cop_list + copk_list)
def test_copulas(case):
    # check ev copulas, cdf and transform against R `copula` package
    cop_tr, u, args, cdf2, pdf2, cop = case
    k_dim = np.asarray(u).shape[-1]
    ca = ArchimedeanCopula(cop_tr(), k_dim=k_dim)
    cdf1 = ca.cdf(u, args=args)
    pdf1 = ca.pdf(u, args=args)
    assert_allclose(cdf1, cdf2, rtol=1e-13)
    assert_allclose(pdf1, pdf2, rtol=1e-13)
    assert cdf1.shape == ()

    logpdf1 = ca.logpdf(u, args=args)
    assert_allclose(logpdf1, np.log(pdf2), rtol=1e-13)

    # compare with specific copula class
    ca2 = cop(k_dim=k_dim)
    cdf3 = ca2.cdf(u, args=args)
    pdf3 = ca2.pdf(u, args=args)
    logpdf3 = ca2.logpdf(u, args=args)
    assert_allclose(cdf3, cdf2, rtol=1e-13)
    assert_allclose(pdf3, pdf2, rtol=1e-13)
    assert_allclose(logpdf3, np.log(pdf2), rtol=1e-13)
    assert cdf3.shape == ()
    assert pdf3.shape == ()  # currently fails


@pytest.mark.parametrize("case", ev_list)
def test_ev_copula_distr(case):
    # check ev copulas, cdf and transform against R `evd` package
    ev_tr, v1, v2, args, res1 = case
    u = [v1, v2]
    res = copula_bv_ev(u, ev_tr, args=args)
    assert_allclose(res, res1, rtol=1e-13)

    ev = ExtremeValueCopula(ev_tr)
    cdf1 = ev.cdf(u, args)
    assert_allclose(cdf1, res1, rtol=1e-13)

    cev = CopulaDistribution(ev, [uniform, uniform], cop_args=args)
    cdfd = cev.cdf(np.array(u), cop_args=args)
    assert_allclose(cdfd, res1, rtol=1e-13)
    assert cdfd.shape == ()

    # using list u
    cdfd = cev.cdf(u, cop_args=args)
    assert_allclose(cdfd, res1, rtol=1e-13)
    assert cdfd.shape == ()

    # check vector values for u
    # bilogistic is not vectorized, uses integrate.quad
    if ev_tr != trev.transform_bilogistic:
        cdfd = cev.cdf(np.array(u) * np.ones((3, 1)), cop_args=args)
        assert_allclose(cdfd, res1, rtol=1e-13)
        assert cdfd.shape == (3,)


@pytest.mark.parametrize("theta", [-2.0, -0.5, 0.5, 2.0, 8.0])
def test_frank_generator_deriv(theta):
    # derivatives of the generator of the Frank copula against complex step
    # derivatives of the closed form of the generator
    # phi(t) = -log((exp(-theta t) - 1) / (exp(-theta) - 1))
    tr = tra.TransfFrank()
    t = np.array([0.05, 0.2, 0.5, 0.8, 0.95])
    h = 1e-30

    def phi(x):
        return -np.log((np.exp(-theta * x) - 1) / (np.exp(-theta) - 1))

    def d1(x):
        return tr.deriv(x, theta)

    d1_cs = np.imag(phi(t + 1j * h)) / h
    d2_cs = np.imag(d1(t + 1j * h)) / h
    assert_allclose(tr.deriv(t, theta), d1_cs, rtol=1e-10)
    assert_allclose(tr.deriv2(t, theta), d2_cs, rtol=1e-10)
    # the generator is decreasing and convex
    assert np.all(tr.deriv(t, theta) < 0)
    assert np.all(tr.deriv2(t, theta) > 0)


@pytest.mark.parametrize("theta", [-8.0, -2.0, -0.5, 0.5, 2.0])
def test_frank_generator_theta(theta):
    # generator and inverse for positive and negative theta, and the
    # ArchimedeanCopula that uses them against the closed form of the Frank
    # copula, pdf of the Frank copula
    # (theta (1 - e) exp(-theta (u + v))) / ((1 - e) - (1 - exp(-theta u))
    #                                         (1 - exp(-theta v)))**2
    # with e = exp(-theta)
    tr = tra.TransfFrank()
    t = np.array([0.05, 0.3, 0.7, 0.95])
    phi = -np.log((np.exp(-theta * t) - 1) / (np.exp(-theta) - 1))
    assert_allclose(tr.evaluate(t, theta), phi, rtol=1e-12)
    assert_allclose(tr.inverse(phi, theta), t, rtol=1e-12)

    u = np.array([[0.3, 0.6], [0.8, 0.2], [0.5, 0.5]])
    e = np.exp(-theta)
    cdf = -np.log(
        1 + (np.exp(-theta * u[:, 0]) - 1) * (np.exp(-theta * u[:, 1]) - 1) / (e - 1)
    ) / theta
    den = (1 - e) - (1 - np.exp(-theta * u[:, 0])) * (1 - np.exp(-theta * u[:, 1]))
    pdf = theta * (1 - e) * np.exp(-theta * u.sum(1)) / den**2
    cop = ArchimedeanCopula(tr)
    assert_allclose(cop.cdf(u, args=(theta,)), cdf, rtol=1e-12)
    assert_allclose(cop.pdf(u, args=(theta,)), pdf, rtol=1e-10)


@pytest.mark.parametrize("theta", [-2.0, -0.5, 3.0])
def test_frank_trivariate_pdf(theta):
    # the pdf of the trivariate Frank copula uses the generic Archimedean
    # formula with the generator and its inverse derivatives, it was nan for
    # negative theta. Compare with the third mixed difference of the cdf,
    # central differences with step h have an error of order h**2.
    cop = FrankCopula(theta=theta, k_dim=3)
    u = np.array([0.3, 0.6, 0.5])
    h = 1e-3
    mixed = 0.0
    for s0 in (1, -1):
        for s1 in (1, -1):
            for s2 in (1, -1):
                point = u + h * np.array([s0, s1, s2])
                mixed += s0 * s1 * s2 * cop.cdf(point[None, :])[0]
    mixed /= (2 * h) ** 3
    pdf = cop.pdf(u[None, :])
    assert_allclose(pdf, mixed, rtol=1e-5)
    assert_allclose(cop.logpdf(u[None, :]), np.log(mixed), rtol=1e-4)


@pytest.mark.parametrize("case", cop_list + copk_list)
def test_copulas_distr(case):
    # check ev copulas, cdf and transform against R `copula` package
    cop_tr, u, args, cdf2, pdf2, cop = case
    k_dim = np.asarray(u).shape[-1]

    ca = ArchimedeanCopula(cop_tr(), k_dim=k_dim)
    cdf1 = ca.cdf(u, args=args)
    pdf1 = ca.pdf(u, args=args)

    marginals = [uniform] * k_dim
    cad = CopulaDistribution(ca, marginals, cop_args=args)
    # TODO: check also for specific archimedean classes
    # cad = CopulaDistribution(cop(k_dim=k_dim), marginals, cop_args=args)
    cdfd = cad.cdf(np.array(u), cop_args=args)
    assert_allclose(cdfd, cdf1, rtol=1e-13)
    assert cdfd.shape == ()

    # check pdf
    pdfd = cad.pdf(np.array(u), cop_args=args)
    assert_allclose(pdfd, pdf1, rtol=1e-13)
    assert cdfd.shape == ()

    # using list u
    cdfd = cad.cdf(u, cop_args=args)
    assert_allclose(cdfd, cdf1, rtol=1e-13)
    assert cdfd.shape == ()

    assert_allclose(cdf1, cdf2, rtol=1e-13)
    assert_allclose(pdf1, pdf2, rtol=1e-13)

    # check vector values for u
    cdfd = cad.cdf(np.array(u) * np.ones((3, 1)), cop_args=args)
    assert_allclose(cdfd, cdf2, rtol=1e-13)
    assert cdfd.shape == (3,)

    # check mv, check at marginal cdf
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)

        cdfmv = ca.cdf(list(u) + [1], args=args)
    assert_allclose(cdfmv, cdf1, rtol=1e-13)
    assert cdfd.shape == (3,)


class TestCopulaDistribution:
    # the parameters of the copula and of the marginals in the method calls

    y = np.array([[0.2, 0.3], [1.0, -0.5], [-0.4, 0.9]])

    def test_gaussian_normal_is_multivariate_normal(self):
        # a Gaussian copula with normal marginals is a multivariate normal
        # distribution
        corr = np.array([[1.0, 0.5], [0.5, 1.0]])
        loc = np.array([1.0, -1.0])
        scale = np.array([2.0, 0.5])
        cov = corr * np.outer(scale, scale)
        mvn = stats.multivariate_normal(loc, cov)

        cd = CopulaDistribution(GaussianCopula(corr=0.5), [stats.norm, stats.norm])
        marg_args = [(loc[0], scale[0]), (loc[1], scale[1])]
        y = loc + scale * self.y

        assert_allclose(cd.pdf(y, marg_args=marg_args), mvn.pdf(y), rtol=1e-10)
        assert_allclose(cd.logpdf(y, marg_args=marg_args), mvn.logpdf(y), rtol=1e-10)
        # numerical integration, absolute accuracy about 1e-5
        z = (y - loc) / scale
        cdf = [_bvn_cdf(zi[0], zi[1], 0.5) for zi in z]
        assert_allclose(cd.cdf(y, marg_args=marg_args), cdf, atol=1e-4)

        # a single observation and a list give the same result
        assert np.shape(cd.pdf(y[0], marg_args=marg_args)) == ()
        assert_allclose(
            cd.pdf(y[0].tolist(), marg_args=marg_args), mvn.pdf(y[0]), rtol=1e-10
        )
        assert_allclose(
            cd.logpdf(y[0], marg_args=marg_args), mvn.logpdf(y[0]), rtol=1e-10
        )

        # frozen marginals instead of marg_args
        cdf = CopulaDistribution(
            GaussianCopula(corr=0.5),
            [stats.norm(loc[0], scale[0]), stats.norm(loc[1], scale[1])],
        )
        assert_allclose(cdf.pdf(y), mvn.pdf(y), rtol=1e-10)

    def test_gaussian_normal_3d(self):
        corr = np.array(corr3_ref)
        mvn = stats.multivariate_normal(np.zeros(3), corr)
        y = stats.norm.ppf(u3_ref)
        cd = CopulaDistribution(
            GaussianCopula(corr=corr, k_dim=3), [stats.norm] * 3
        )
        assert cd.k_vars == 3
        assert_allclose(cd.pdf(y), mvn.pdf(y), rtol=1e-10)
        # R: pCopula(u3, cp3), see above, numerical integration
        assert_allclose(
            cd.cdf(y), [0.2311845397860755, 0.1136474260790316], atol=1e-4
        )

    def test_pdf_cdf_of_product(self):
        # pdf: copula density times the marginal densities, cdf: the copula
        # evaluated at the marginal cdf
        t5, expon = stats.t(5), stats.expon
        y = np.array([[0.3, 0.5], [0.2, 1.0], [-1.0, 2.0]])
        # copula parameter in the instance, overridden in the call
        cd = CopulaDistribution(FrankCopula(), [stats.t, stats.expon], cop_args=(1.0,))
        marg_args = [(5,), ()]
        u = np.column_stack([t5.cdf(y[:, 0]), expon.cdf(y[:, 1])])
        for theta, kwargs in [(1.0, {}), (3.0, {"cop_args": (3.0,)})]:
            cop = FrankCopula(theta=theta)
            expected_pdf = cop.pdf(u) * t5.pdf(y[:, 0]) * expon.pdf(y[:, 1])
            assert_allclose(
                cd.pdf(y, marg_args=marg_args, **kwargs), expected_pdf, rtol=1e-12
            )
            assert_allclose(
                cd.logpdf(y, marg_args=marg_args, **kwargs),
                np.log(expected_pdf),
                rtol=1e-12,
            )
            assert_allclose(
                cd.cdf(y, marg_args=marg_args, **kwargs), cop.cdf(u), rtol=1e-12
            )

    def test_independence_is_product(self):
        cd = CopulaDistribution(IndependenceCopula(), [stats.norm, stats.expon])
        y = np.array([[0.3, 0.5], [0.2, 1.0], [-1.0, 2.0]])
        assert_allclose(
            cd.cdf(y), stats.norm.cdf(y[:, 0]) * stats.expon.cdf(y[:, 1]), rtol=1e-12
        )
        assert_allclose(
            cd.pdf(y), stats.norm.pdf(y[:, 0]) * stats.expon.pdf(y[:, 1]), rtol=1e-12
        )

    @pytest.mark.parametrize(
        "copula",
        [FrankCopula(theta=5), ClaytonCopula(theta=2), GumbelCopula(theta=2)],
        ids=["frank", "clayton", "gumbel"],
    )
    def test_cdf_bounds(self, copula):
        # Frechet-Hoeffding bounds for the joint cdf in terms of the
        # marginal cdf
        cd = CopulaDistribution(copula, [stats.norm, stats.expon])
        y = np.array([[0.3, 0.5], [0.2, 1.0], [-1.0, 2.0], [1.0, 0.1]])
        f1, f2 = stats.norm.cdf(y[:, 0]), stats.expon.cdf(y[:, 1])
        cdf = cd.cdf(y)
        assert np.all(cdf >= np.maximum(f1 + f2 - 1, 0) - 1e-12)
        assert np.all(cdf <= np.minimum(f1, f2) + 1e-12)

    def test_rvs_args(self):
        # marginals are the ppf of the uniform sample of the copula
        marginals = [stats.t, stats.expon]
        cd = CopulaDistribution(FrankCopula(), marginals, cop_args=(1.0,))
        nobs = 50
        # copula args in the call take precedence over the instance
        rvs = cd.rvs(
            nobs, cop_args=(3.0,), marg_args=[(5,), ()], rng=np.random.default_rng(7)
        )
        u = FrankCopula(theta=3.0).rvs(nobs, rng=np.random.default_rng(7))
        expected = np.column_stack([stats.t.ppf(u[:, 0], 5), stats.expon.ppf(u[:, 1])])
        assert rvs.shape == (nobs, 2)
        # the sample is shrunk towards 0.5 by 1e-10 to avoid infinite values
        assert_allclose(rvs, expected, rtol=1e-7)

        # instance parameters, no marginal parameters
        cd = CopulaDistribution(FrankCopula(), [stats.norm, stats.expon], cop_args=(2.0,))
        rvs = cd.rvs(nobs, rng=np.random.default_rng(7))
        u = FrankCopula(theta=2.0).rvs(nobs, rng=np.random.default_rng(7))
        expected = np.column_stack([stats.norm.ppf(u[:, 0]), stats.expon.ppf(u[:, 1])])
        assert_allclose(rvs, expected, rtol=1e-7)

    def test_rvs_normal_marg_args(self):
        # independent normal variables with location and scale from marg_args
        cd = CopulaDistribution(IndependenceCopula(), [stats.norm, stats.norm])
        nobs = 2000
        rvs = cd.rvs(nobs, marg_args=[(1.0, 2.0), (-1.0, 0.5)], rng=11)
        # Kolmogorov-Smirnov test against the marginal distributions, the
        # threshold is small to make false failures unlikely
        assert stats.kstest(rvs[:, 0], stats.norm(1.0, 2.0).cdf).pvalue > 1e-4
        assert stats.kstest(rvs[:, 1], stats.norm(-1.0, 0.5).cdf).pvalue > 1e-4
        corr = np.corrcoef(rvs.T)[0, 1]
        # standard error of the correlation is 1 / sqrt(nobs) = 0.022
        assert abs(corr) < 0.1


@pytest.mark.parametrize("case", cop_2d)
@pytest.mark.parametrize("k_dim", [5, 6])
def test_copulas_raise(case, k_dim):
    cop_tr, args, cop = case
    u = [0.5] * k_dim

    ca = ArchimedeanCopula(cop_tr(), k_dim=k_dim)

    with pytest.raises(NotImplementedError):
        ca.rvs(u, args=args)

    with pytest.raises(NotImplementedError):
        ca.pdf(u, args=args)


@pytest.mark.parametrize("case", gev_list)
def test_gev_genextreme(case):
    gev = stats.genextreme(0)
    # check ev copulas, cdf and transform against R `evt` package
    ev_tr, v1, v2, args, res0, res1, res2 = case
    y = [v1, v2]
    u = gev.cdf(y)
    res = copula_bv_ev(u, ev_tr, args=args)
    assert_allclose(res, res1, rtol=1e-13)

    ev = ExtremeValueCopula(ev_tr)
    # evaluated at using u = y
    cdf1 = ev.cdf(y, args)
    assert_allclose(cdf1, res0, rtol=1e-13)

    # evaluated at transformed u = F(y)
    cdf1 = ev.cdf(u, args)
    assert_allclose(cdf1, res1, rtol=1e-13)

    cev = CopulaDistribution(ev, [gev, gev], cop_args=args)
    cdfd = cev.cdf(np.array(y), cop_args=args)
    assert_allclose(cdfd, res1, rtol=1e-13)
    pdfd = cev.pdf(np.array(y), cop_args=args)
    assert_allclose(pdfd, res2, rtol=1e-13)


@pytest.mark.parametrize("theta", [1.2, 1.5, 2.0, 2.5, 4.0])
def test_gumbel_generator_deriv2(theta):
    # second derivative of the generator (-log t)**theta of the Gumbel copula
    # against the complex step derivative of the first derivative
    # -theta * (-log t)**(theta - 1) / t
    tr = tra.TransfGumbel()
    t = np.array([0.05, 0.2, 0.5, 0.8, 0.95])
    h = 1e-30
    d1 = -theta * (-np.log(t + 1j * h)) ** (theta - 1) / (t + 1j * h)
    d2_cs = np.imag(d1) / h
    assert_allclose(tr.deriv(t, theta), np.real(d1), rtol=1e-12)
    d2 = tr.deriv2(t, theta)
    assert_allclose(d2, d2_cs, rtol=1e-10)
    assert np.all(d2 > 0)


@pytest.mark.parametrize(
    "transf, theta, expected",
    [
        # Clayton: theta > 0
        (tra.TransfClayton(), 0.5, True),
        (tra.TransfClayton(), 2, True),
        (tra.TransfClayton(), 0.0, False),
        (tra.TransfClayton(), -0.5, False),
        # Gumbel: theta > 1 (the closed interval would include theta = 1)
        (tra.TransfGumbel(), 2.5, True),
        (tra.TransfGumbel(), 1.0, False),
        (tra.TransfGumbel(), 0.5, False),
        # Frank: only integer theta work, a float raises a TypeError
        (tra.TransfFrank(), 2, True),
        (tra.TransfFrank(), -2, False),
    ],
)
def test_is_completly_monotonic_deprecated(transf, theta, expected):
    with pytest.warns(FutureWarning, match="is_completly_monotonic"):
        res = transf.is_completly_monotonic(theta)
    assert res == expected


class TestFrank:
    def test_basic(self):
        case = [tra.TransfFrank, 0.5, 0.9, (2,), 0.4710805107852225, 0.9257812360337806]
        cop_tr, v1, v2, args, cdf2, pdf2 = case
        cop = FrankCopula()

        pdf1 = cop.pdf([v1, v2], args=args)
        assert_allclose(pdf1, pdf2, rtol=1e-13)
        logpdf1 = cop.logpdf([v1, v2], args=args)
        assert_allclose(logpdf1, np.log(pdf2), rtol=1e-13)

        cdf1 = cop.cdf([v1, v2], args=args)
        assert_allclose(cdf1, cdf2, rtol=1e-13)

        assert isinstance(cop.transform, cop_tr)

        # round trip conditional, no verification
        u = [0.6, 0.5]
        cdfc = cop.cdfcond_2g1(u, args=args)
        ppfc = cop.ppfcond_2g1(cdfc, [0.6], args=args)
        assert_allclose(ppfc, u[1], rtol=1e-13)

    def test_tau(self):
        copula = FrankCopula(k_dim=2)

        theta = [2, 1, 1e-2, 1e-4, 1e-5, 1e-6]
        # > tau(frankCopula(param = 2, dim = 2))
        tau_r = [
            0.2138945692196201,
            0.110018536448993,
            0.001111110000028503,
            1.111110992013664e-05,
            1.111104651951855e-06,
            1.108825244955369e-07,
        ]

        tau_cop = [copula.tau(th) for th in theta]
        assert_allclose(tau_cop[:-1], tau_r[:-1], rtol=1e-5)
        # relative precision at very small tau is not very high

        # check debye function
        taud = 1 + 4 * _debyem1_expansion(theta) / theta
        assert_allclose(taud, tau_cop, rtol=1e-5)

    @pytest.mark.parametrize(
        "theta, expected",
        [
            (1e-12, 1.1111111111111111e-13),
            (0.01, 0.0011111100000018898),
            (1.0, 0.1100185364489931),
            (1.00000001, 0.11001853752769064),
            (2.0, 0.21389456921962013),
            (8.0, 0.6026196515511075),
            (10.0, 0.6657773862719784),
            (50.0, 0.9226318945069572),
            (700.0, 0.994299142318913),
            (1000.0, 0.9960065797362674),
            (20000.0, 0.9998000164493407),
            (1e8, 0.9999999600000007),
        ],
    )
    def test_tau_signed(self, theta, expected):
        # References use mpmath at 100 decimal digits. For x > 0, the
        # Debye integral equals pi**2/6 + x*log1p(-exp(-x)) - Li_2(exp(-x)).
        copula = FrankCopula()
        with np.errstate(over="raise", invalid="raise"):
            positive = copula.tau(theta)
            negative = copula.tau(-theta)
        # The existing Taylor expansion at theta=1 errs by about 3.2e-11
        # relative to the reference. Use no absolute tolerance near zero.
        assert_allclose(positive, expected, rtol=5e-11, atol=0)
        assert_allclose(negative, -expected, rtol=5e-11, atol=0)
        assert negative == -positive
        assert -1 < negative < 0 < positive < 1

    def test_negative_tau_frozen_and_inverse(self):
        copula = FrankCopula(theta=-10)
        expected = -0.6657773862719784
        assert_allclose(copula.tau(), expected, rtol=5e-11, atol=0)
        assert_allclose(copula.theta_from_tau(expected), -10, rtol=1e-7, atol=0)
        # theta=0 denotes the independence limit when passed to tau().
        assert copula.tau(theta=0) == 0

    def test_theta_from_negative_tau_reference(self):
        # R: copula::iTau(copula::frankCopula(), -0.5)
        expected = -5.73628270702324
        assert_allclose(
            FrankCopula().theta_from_tau(-0.5), expected, rtol=1e-7, atol=0
        )


# ---------------------------------------------------------------------
# Archimedean copulas: reference values, bounds, derivatives, parameters
# ---------------------------------------------------------------------

# Reference values are from the R package ``copula`` 1.1.7 (R 4.6.2):
#   > library(copula); options(digits = 16)
#   > u <- cbind(c(0.1, 0.3, 0.6, 0.8, 0.05, 0.9),
#   +             c(0.1, 0.2, 0.7, 0.5, 0.95, 0.15))
#   > pCopula(u, claytonCopula(2.5)); dCopula(u, claytonCopula(2.5))
# and the same two calls with frankCopula(5), frankCopula(-4) and
# gumbelCopula(2.5).
u_ref = np.array(
    [
        [0.1, 0.1],
        [0.3, 0.2],
        [0.6, 0.7],
        [0.8, 0.5],
        [0.05, 0.95],
        [0.9, 0.15],
    ]
)

clayton_ref = (
    ClaytonCopula(theta=2.5),
    [
        0.07583381260916790,
        0.17764019188719296,
        0.52424451788865412,
        0.47580102653342049,
        0.04999847040882215,
        0.14984272795790288,
    ],
    [
        6.656491636871463946,
        2.078672496276522175,
        1.513208994220395232,
        1.003252666774799184,
        0.002340888457966526,
        0.043824188251693083,
    ],
)
frank_ref = (
    FrankCopula(theta=5),
    [
        0.03388936368367891,
        0.13640453097059643,
        0.52558066525592373,
        0.47549529126195944,
        0.04989058185469514,
        0.14901929173712286,
    ],
    [
        2.59891044795845660,
        1.61646872653364482,
        1.45064069061968581,
        0.87910720568537082,
        0.05586062557381366,
        0.11723105989918298,
    ],
)
gumbel_ref = (
    GumbelCopula(theta=2.5),
    [
        0.04791727245884245,
        0.15187002687087919,
        0.55674454406163099,
        0.49205153148607711,
        0.04999770167203361,
        0.14991730307702419,
    ],
    [
        3.115441655910335506,
        1.831405298424326533,
        1.827750105070258257,
        0.653565160542749379,
        0.003538898045387846,
        0.026000057486627530,
    ],
)
# negative dependence, Frank copula only (Clayton with negative theta is
# checked in its own test)
frank_neg_ref = (
    FrankCopula(theta=-4),
    [
        0.001125726049217729,
        0.012922751441683179,
        0.339489270679064370,
        0.334088614073764778,
        0.041488852584260223,
        0.108921924789362609,
    ],
    [
        0.1646018090118727,
        0.4972799142963956,
        0.8948185152852669,
        0.9343267106536899,
        2.9237556965097764,
        2.0821570708472645,
    ],
)
arch_ref_pos = [
    pytest.param(*clayton_ref, id="clayton"),
    pytest.param(*frank_ref, id="frank"),
    pytest.param(*gumbel_ref, id="gumbel"),
]
arch_ref_all = arch_ref_pos + [pytest.param(*frank_neg_ref, id="frank-neg")]


@pytest.mark.parametrize("copula, cdf, pdf", arch_ref_all)
def test_archimedean_cdf_pdf_r(copula, cdf, pdf):
    assert_allclose(copula.cdf(u_ref), cdf, rtol=1e-11)
    assert_allclose(copula.pdf(u_ref), pdf, rtol=1e-11)


@pytest.mark.parametrize("copula, cdf, pdf", arch_ref_all)
def test_archimedean_logpdf_r(copula, cdf, pdf):
    assert_allclose(copula.logpdf(u_ref), np.log(pdf), rtol=1e-11)


@pytest.mark.parametrize("copula, cdf, pdf", arch_ref_all)
def test_archimedean_input_shapes(copula, cdf, pdf):
    # a single point gives a scalar, lists are accepted and the last axis
    # is the dimension of the random vector
    for method, expected in [(copula.cdf, cdf), (copula.pdf, pdf)]:
        res = method(u_ref[2].tolist())
        assert np.shape(res) == ()
        assert_allclose(res, expected[2], rtol=1e-11)

        res = method(u_ref.tolist())
        assert res.shape == (6,)
        assert_allclose(res, expected, rtol=1e-11)

        res = method(u_ref.reshape(3, 2, 2))
        assert res.shape == (3, 2)
        assert_allclose(res.ravel(), expected, rtol=1e-11)


_grid = np.linspace(0.05, 0.95, 10)
u_grid = np.column_stack([g.ravel() for g in np.meshgrid(_grid, _grid)])


@pytest.mark.parametrize(
    "copula, atol",
    [
        (ClaytonCopula(theta=2.5), 1e-12),
        (FrankCopula(theta=5), 1e-12),
        (FrankCopula(theta=-4), 1e-12),
        (GumbelCopula(theta=2.5), 1e-12),
        (IndependenceCopula(), 1e-12),
        # the cdf of the Gaussian copula is computed by numerical
        # integration with an absolute accuracy of about 1e-5
        (GaussianCopula(corr=0.6), 1e-4),
        (GaussianCopula(corr=-0.6), 1e-4),
    ],
)
def test_frechet_hoeffding_bounds(copula, atol):
    # W(u, v) = max(u + v - 1, 0) <= C(u, v) <= min(u, v) = M(u, v)
    cdf = copula.cdf(u_grid)
    lower = np.maximum(u_grid.sum(axis=1) - 1, 0)
    upper = u_grid.min(axis=1)
    assert np.all(cdf >= lower - atol)
    assert np.all(cdf <= upper + atol)


@pytest.mark.parametrize(
    "copula, bound, atol",
    [
        (GumbelCopula(theta=100), "upper", 5e-2),
        (ClaytonCopula(theta=100), "upper", 5e-2),
        (FrankCopula(theta=30), "upper", 5e-2),
        (FrankCopula(theta=-30), "lower", 5e-2),
    ],
)
def test_frechet_hoeffding_limits(copula, bound, atol):
    # strong dependence approaches the Frechet-Hoeffding bounds, M for
    # comonotonic and W for countermonotonic variables
    if bound == "upper":
        expected = u_grid.min(axis=1)
    else:
        expected = np.maximum(u_grid.sum(axis=1) - 1, 0)
    assert_allclose(copula.cdf(u_grid), expected, atol=atol)


@pytest.mark.parametrize(
    "copula",
    [ClaytonCopula(theta=1e-3), FrankCopula(theta=1e-3), GumbelCopula(theta=1.001)],
    ids=["clayton", "frank", "gumbel"],
)
def test_archimedean_near_independence(copula):
    # theta -> 0 (Gumbel: theta -> 1) is the independence copula, the cdf is
    # the product and the pdf is one. The distance is of the order of
    # theta - theta_0 = 1e-3, plus rounding error
    assert_allclose(copula.cdf(u_grid), u_grid.prod(axis=1), atol=1e-3)
    assert_allclose(copula.pdf(u_grid), 1, atol=2e-2)
    indep = IndependenceCopula()
    assert_allclose(indep.cdf(u_grid), u_grid.prod(axis=1), rtol=1e-14)


def _mixed_partial(cdf, u, h):
    # central finite difference of the d-th order mixed partial derivative
    import itertools

    k = u.shape[-1]
    total = 0.0
    for signs in itertools.product([-1.0, 1.0], repeat=k):
        total = total + np.prod(signs) * cdf(u + h * np.array(signs))
    return total / (2 * h) ** k


@pytest.mark.parametrize(
    "copula, u, h, rtol",
    [
        # With h = 1e-4 the truncation error is about 1e-8 relative and the
        # rounding error about 1e-8 absolute, rtol allows for 1000 times that.
        (ClaytonCopula(theta=2.5), u_ref[1:4], 1e-4, 1e-5),
        (FrankCopula(theta=5), u_ref[1:4], 1e-4, 1e-5),
        (FrankCopula(theta=-4), u_ref[1:4], 1e-4, 1e-5),
        (GumbelCopula(theta=2.5), u_ref[1:4], 1e-4, 1e-5),
        # third order differences with h = 1e-3: error about 1e-6 relative
        (
            ClaytonCopula(theta=2, k_dim=3),
            np.array([[0.4, 0.5, 0.6], [0.3, 0.7, 0.5]]),
            1e-3,
            1e-4,
        ),
        (
            FrankCopula(theta=3, k_dim=3),
            np.array([[0.4, 0.5, 0.6], [0.3, 0.7, 0.5]]),
            1e-3,
            1e-4,
        ),
        (
            GumbelCopula(theta=2, k_dim=3),
            np.array([[0.4, 0.5, 0.6], [0.3, 0.7, 0.5]]),
            1e-3,
            1e-4,
        ),
    ],
)
def test_archimedean_pdf_is_mixed_partial_of_cdf(copula, u, h, rtol):
    pdf = copula.pdf(u)
    fd = np.array([_mixed_partial(copula.cdf, ui, h) for ui in u])
    assert_allclose(pdf, fd, rtol=rtol)
    if copula.theta > 0:
        assert_allclose(copula.logpdf(u), np.log(fd), rtol=rtol, atol=1e-6)


def _clayton_pdf(u, theta):
    # closed form of the density of the d-dimensional Clayton copula,
    # Joe (2014) p. 168
    d = u.shape[-1]
    coef = np.prod(1 + theta * np.arange(d))
    s = np.sum(u ** (-theta), axis=-1) - d + 1
    return coef * np.prod(u, axis=-1) ** (-(theta + 1)) * s ** (-(d + 1 / theta))


@pytest.mark.parametrize("k_dim", [3, 5, 6])
def test_clayton_pdf_higher_dim(k_dim):
    # more than 4 dimensions uses the generic k-th derivative of the
    # generator inverse
    theta = 2.0
    u = np.array(
        [
            [0.3, 0.5, 0.8, 0.6, 0.7, 0.4],
            [0.9, 0.2, 0.4, 0.5, 0.8, 0.6],
        ]
    )[:, :k_dim]
    cop = ClaytonCopula(theta=theta, k_dim=k_dim)
    expected = _clayton_pdf(u, theta)
    assert_allclose(cop.pdf(u), expected, rtol=1e-12)
    assert_allclose(cop.logpdf(u), np.log(expected), rtol=1e-12)
    # generic Archimedean class with the generator of the Clayton copula
    generic = ArchimedeanCopula(tra.TransfClayton(), k_dim=k_dim)
    assert_allclose(generic.logpdf(u, args=(theta,)), np.log(expected), rtol=1e-12)


def test_archimedean_higher_dim_r():
    # R: pCopula(u5, claytonCopula(2, dim = 5)), dCopula(u5, ...),
    # pCopula(u5, frankCopula(2, dim = 5)), pCopula(u5, gumbelCopula(2, dim = 5))
    u5 = np.array(
        [[0.3, 0.5, 0.8, 0.6, 0.7], [0.9, 0.2, 0.4, 0.5, 0.8]],
    )
    clayton = ClaytonCopula(theta=2, k_dim=5)
    assert_allclose(
        clayton.cdf(u5), [0.2390989770840038, 0.1713800012132805], rtol=1e-12
    )
    assert_allclose(
        clayton.pdf(u5), [1.077693090526568, 0.148188977865360], rtol=1e-12
    )
    assert_allclose(
        FrankCopula(theta=2, k_dim=5).cdf(u5),
        [0.12064909188260105, 0.07353579524137276],
        rtol=1e-12,
    )
    assert_allclose(
        GumbelCopula(theta=2, k_dim=5).cdf(u5),
        [0.2146349587688386, 0.1363140975076300],
        rtol=1e-12,
    )
    # R: pCopula(u3, claytonCopula(2, dim = 3)), dCopula(u3, ...)
    u3 = np.array([[0.3, 0.5, 0.8], [0.9, 0.2, 0.4]])
    clayton3 = ClaytonCopula(theta=2, k_dim=3)
    assert_allclose(
        clayton3.cdf(u3), [0.2610546885276563, 0.1811173178879334], rtol=1e-12
    )
    assert_allclose(
        clayton3.pdf(u3), [0.7172457830722421, 0.2569292903149322], rtol=1e-12
    )


@pytest.mark.parametrize(
    "cls, theta, tau, check_integral",
    [
        # R: tau(claytonCopula(2.5)), tau(claytonCopula(-0.5)),
        # tau(frankCopula(5)), tau(frankCopula(-4)), tau(gumbelCopula(2.5))
        (ClaytonCopula, 2.5, 0.5555555555555556, True),
        (ClaytonCopula, -0.5, -0.3333333333333333, True),
        # the derivative of the generator of Frank is not used for the check
        (FrankCopula, 5, 0.4567009581601169, False),
        (FrankCopula, -4, -0.3881480212979378, False),
        (GumbelCopula, 2.5, 0.6, True),
    ],
)
def test_archimedean_tau(cls, theta, tau, check_integral):
    assert_allclose(cls(theta=theta).tau(), tau, rtol=1e-9)
    # theta given as argument takes precedence, no stored theta needed
    assert_allclose(cls().tau(theta), tau, rtol=1e-9)
    assert_allclose(cls(theta=1.7 if theta > 0 else -0.1).tau(theta), tau, rtol=1e-9)
    if check_integral:
        # Genest and MacKay (1986): tau = 1 + 4 * int_0^1 phi(t) / phi'(t) dt
        from scipy import integrate

        tr = cls(theta=theta).transform
        value = integrate.quad(
            lambda t: tr.evaluate(t, theta) / tr.deriv(t, theta), 0, 1
        )[0]
        assert_allclose(1 + 4 * value, tau, rtol=1e-8)


@pytest.mark.parametrize(
    "cls, tau, theta, rtol",
    [
        # R: iTau(gumbelCopula(), 0.3), iTau(claytonCopula(), 0.3),
        # iTau(claytonCopula(), -0.3), iTau(frankCopula(), 0.3),
        # iTau(frankCopula(), -0.4)
        (GumbelCopula, 0.3, 1.428571428571429, 1e-12),
        (ClaytonCopula, 0.3, 0.8571428571428572, 1e-12),
        (ClaytonCopula, -0.3, -0.4615384615384615, 1e-12),
        # Frank is solved numerically, to about 1e-8 relative
        (FrankCopula, 0.3, 2.917434445852802, 1e-7),
        (FrankCopula, -0.4, -4.161064244869908, 1e-7),
    ],
)
def test_archimedean_theta_from_tau(cls, tau, theta, rtol):
    copula = cls()
    assert_allclose(copula.theta_from_tau(tau), theta, rtol=rtol)
    # round trip
    assert_allclose(cls().tau(copula.theta_from_tau(tau)), tau, rtol=1e-7)


@pytest.mark.parametrize(
    "cls, theta",
    [
        (ClaytonCopula, -1),
        (ClaytonCopula, -2.5),
        (ClaytonCopula, 0),
        (FrankCopula, 0),
        (GumbelCopula, 1),
        (GumbelCopula, 0.5),
        (GumbelCopula, -2),
    ],
)
def test_archimedean_invalid_theta(cls, theta):
    with pytest.raises(ValueError, match="Theta must be"):
        cls(theta=theta)


@pytest.mark.parametrize(
    "cls, theta",
    [
        (ClaytonCopula, -0.999),
        (ClaytonCopula, 1e-4),
        (FrankCopula, -30),
        (FrankCopula, 1e-4),
        (GumbelCopula, 1.0001),
    ],
)
def test_archimedean_valid_theta(cls, theta):
    copula = cls(theta=theta, k_dim=2)
    assert copula.theta == theta
    assert copula.args == (theta,)
    assert copula.k_dim == 2
    # without theta the parameter must be given in the method call
    copula = cls()
    assert copula.theta is None
    assert copula.args == ()


@pytest.mark.parametrize(
    "copula, cdf, pdf",
    [clayton_ref, frank_ref, gumbel_ref],
    ids=["clayton", "frank", "gumbel"],
)
@pytest.mark.parametrize(
    "form",
    ["scalar", "tuple", "array", "list_empty", "none", "none_tuple", "empty_array"],
)
def test_archimedean_args_forms(copula, cdf, pdf, form):
    # parameters in the method call, or, if empty, from the instance
    theta = copula.theta
    cls = type(copula)
    if form in ("scalar", "tuple", "array"):
        args = {"scalar": theta, "tuple": (theta,), "array": np.array([theta])}[form]
        inst = cls()
    else:
        args = {
            "list_empty": (),
            "none": None,
            "none_tuple": (None,),
            "empty_array": np.array([]),
        }[form]
        inst = cls(theta=theta)
    assert_allclose(inst.cdf(u_ref, args=args), cdf, rtol=1e-11)
    assert_allclose(inst.pdf(u_ref, args=args), pdf, rtol=1e-11)
    assert_allclose(inst.logpdf(u_ref, args=args), np.log(pdf), rtol=1e-11)


@pytest.mark.parametrize(
    "copula, cdf, pdf",
    [clayton_ref, frank_ref, gumbel_ref],
    ids=["clayton", "frank", "gumbel"],
)
def test_archimedean_args_override_instance(copula, cdf, pdf):
    # args in the method call take precedence over theta of the instance
    other = type(copula)(theta=copula.theta + 1.5)
    assert_allclose(other.cdf(u_ref, args=(copula.theta,)), cdf, rtol=1e-11)
    assert_allclose(other.pdf(u_ref, args=(copula.theta,)), pdf, rtol=1e-11)


@pytest.mark.parametrize("method", ["cdf", "pdf", "logpdf"])
@pytest.mark.parametrize("cls", [ClaytonCopula, FrankCopula, GumbelCopula])
def test_archimedean_dimension_mismatch(cls, method):
    # u with more columns than k_dim: works as in the matching dimension, but
    # will raise in the future
    u3 = np.array([[0.3, 0.5, 0.8], [0.9, 0.2, 0.4]])
    expected = getattr(cls(theta=2, k_dim=3), method)(u3)
    with pytest.warns(FutureWarning, match="different dimension than k_dim"):
        res = getattr(cls(theta=2, k_dim=2), method)(u3)
    assert_allclose(res, expected, rtol=1e-13)


# theta: cdf, pdf and conditional cdf of the second component
FRANK_PRECISION = {
    -40: (
        [
            0.017328679462469792,
            0.80000000000000031,
            0.70000000000001696,
            5.1511238009698572e-11,
            0.052766602665899529,
        ],
        [
            10.000000041223073,
            5.0656662196375467e-13,
            2.7657600427723278e-11,
            8.2446144557790075e-8,
            4.3385979409666578,
        ],
        [
            0.5,
            0.99999999999998757,
            0.99999999999930879,
            2.0611409540261318e-9,
            0.87884252177532468,
        ],
    ),
    -5: (
        [
            0.12285148925347914,
            0.80057015224212972,
            0.70150663980576442,
            0.0079562980855426444,
            0.081659046830833145,
        ],
        [
            1.47356372458463,
            0.091675247934184574,
            0.14973806627095606,
            0.38160687666040176,
            2.8565316913090516,
        ],
        [
            0.5,
            0.99276512460320559,
            0.98092635223899498,
            0.061698034773209277,
            0.33814292620908403,
        ],
    ),
    25: (
        [
            0.47227426184345131,
            0.87395045363497926,
            0.79709426207777084,
            0.19686486106665648,
            0.099999999984529805,
        ],
        [
            6.2500465833382509,
            6.7964370160245335,
            1.7746246375666514,
            1.7543858948445129,
            1.4763259986145605e-8,
        ],
        [
            0.5,
            0.52139954023068131,
            0.07633349470163718,
            0.92410302864172202,
            5.420567126295864e-10,
        ],
    ),
    100: (
        [
            0.49306852819440055,
            0.89306875519662584,
            0.79999954603161843,
            0.19999954601100877,
            0.1,
        ],
        [
            25.0,
            25.001135036891862,
            0.0045395807923078643,
            0.0045395807735960167,
            1.2160992992528256e-35,
        ],
        [
            0.5,
            0.50001135024009067,
            4.5397868796002128e-5,
            0.99995460213129756,
            1.2160440884300553e-37,
        ],
    ),
}


class TestFrankConditional:
    # R: cCopula(cbind(c(0.3, 0.6, 0.9), c(0.2, 0.7, 0.4)),
    #            copula = frankCopula(2), indices = 2)
    u = np.array([[0.3, 0.2], [0.6, 0.7], [0.9, 0.4]])
    ref = {
        2: [0.2527279078545598, 0.6710008892645624, 0.2247433134128149],
        -3: [0.09968132667590658, 0.78435137789287035, 0.67311310457871099],
    }

    @pytest.mark.parametrize("theta", [2, -3])
    def test_cdfcond_ppfcond(self, theta):
        cop = FrankCopula(theta=theta)
        cdfc = cop.cdfcond_2g1(self.u)
        assert_allclose(cdfc, self.ref[theta], rtol=1e-11)
        # parameters as argument
        assert_allclose(
            FrankCopula().cdfcond_2g1(self.u, args=(theta,)), cdfc, rtol=1e-14
        )

        # the conditional cdf is the derivative of the cdf in the first
        # argument
        h = 1e-6
        up = self.u + [h, 0]
        um = self.u - [h, 0]
        fd = (cop.cdf(up) - cop.cdf(um)) / (2 * h)
        assert_allclose(cdfc, fd, rtol=1e-7)

        # the ppf inverts the conditional cdf, first component as column
        ppfc = cop.ppfcond_2g1(cdfc[:, None], self.u[:, :1])
        assert ppfc.shape == (3, 1)
        assert_allclose(ppfc[:, 0], self.u[:, 1], rtol=1e-11)
        ppfc = FrankCopula().ppfcond_2g1(cdfc[:, None], self.u[:, :1], args=(theta,))
        assert_allclose(ppfc[:, 0], self.u[:, 1], rtol=1e-11)

    @pytest.mark.parametrize("theta", [-40, -5, 25, 100])
    def test_precision(self, theta):
        # closed forms evaluated with 80 digits (mpmath 1.3), the terms of the
        # textbook formulas cancel for large theta
        u = np.array([[0.5, 0.5], [0.9, 0.9], [0.9, 0.8], [0.2, 0.3], [0.95, 0.1]])
        cdf, pdf, cdfc = FRANK_PRECISION[theta]
        cop = FrankCopula(theta=theta)
        assert_allclose(cop.cdf(u), cdf, rtol=1e-11)
        assert_allclose(cop.pdf(u), pdf, rtol=1e-11)
        assert_allclose(cop.logpdf(u), np.log(pdf), rtol=1e-11)
        assert_allclose(cop.cdfcond_2g1(u), cdfc, rtol=1e-11)
        # without the points where the conditional cdf is close to 1, rounding
        # it changes the quantile
        mask = np.array(cdfc) < 0.999
        ppfc = cop.ppfcond_2g1(np.array(cdfc)[mask, None], u[mask, :1])
        assert_allclose(ppfc[:, 0], u[mask, 1], rtol=1e-11)

    @pytest.mark.parametrize(
        "theta, expected", [(25, 0.78784457958530161), (60, 0.79915109857677406)]
    )
    def test_precision_trivariate_cdf(self, theta, expected):
        # closed form evaluated with 80 digits (mpmath 1.3)
        cop = FrankCopula(theta=theta, k_dim=3)
        assert_allclose(cop.cdf([0.9, 0.8, 0.85]), expected, rtol=1e-12)

    @pytest.mark.parametrize("theta", [-40, 2, 40])
    def test_boundary(self, theta):
        # C(0, v) = 0, C(1, v) = v, and the quantiles for q = 0 and q = 1
        cop = FrankCopula(theta=theta)
        v = np.array([0.0, 0.2, 0.7, 1.0])
        # C(0, v) is zero up to rounding, scale of the cdf is 1
        assert_allclose(
            cop.cdf(np.column_stack([np.zeros(4), v])), np.zeros(4), atol=1e-14
        )
        # v = 0, expected value zero as above
        assert_allclose(
            cop.cdf(np.column_stack([np.ones(4), v])), v, rtol=1e-12, atol=1e-14
        )
        assert_allclose(
            cop.ppfcond_2g1([[0.0], [1.0]], [[0.3], [0.3]]), [[0], [1]], atol=1e-14
        )

    def test_not_bivariate(self):
        cop = FrankCopula(theta=2, k_dim=3)
        with pytest.raises(NotImplementedError, match="bivariate"):
            cop.cdfcond_2g1([0.3, 0.4, 0.5])
        with pytest.raises(NotImplementedError, match="bivariate"):
            cop.ppfcond_2g1(0.5, [0.3, 0.4])


# The reference results are coming from the R package Copula.
# See ``copula_r_tests.rst`` for more details.


class CheckCopula:
    """Generic tests for copula."""

    copula = None
    dim = None
    u = np.array(
        [
            [0.33706249, 0.6075078],
            [0.62232507, 0.06241089],
            [0.2001457, 0.54027684],
            [0.77166391, 0.40610225],
            [0.98534253, 0.99212789],
            [0.72755898, 0.25913165],
            [0.05943888, 0.61044613],
            [0.0962475, 0.67585563],
            [0.35496733, 0.79584436],
            [0.44513594, 0.23050014],
        ]
    )
    pdf_u = None
    cdf_u = None
        # h = sns.jointplot(sample[:, 0], sample[:, 1], kind='hex')
        # h.set_axis_labels('X1', 'X2', fontsize=16)

    def test_pdf(self):
        pdf_u_test = self.copula.pdf(self.u)
        assert_array_almost_equal(self.pdf_u, pdf_u_test)

    def test_cdf(self):
        cdf_u_test = self.copula.cdf(self.u)
        assert_allclose(self.cdf_u, cdf_u_test, rtol=6e-5)

    def test_validate_params(self):
        pass

    def test_rvs(self):
        nobs = 2000
        rng = np.random.RandomState(27658622)
        self.rvs = rvs = self.copula.rvs(nobs, rng=rng)
        assert rvs.shape == (nobs, 2)
        assert_array_almost_equal(
            np.mean(rvs, axis=0), np.repeat(0.5, self.dim), decimal=2
        )

        # check empirical quantiles, uniform
        q0 = np.percentile(rvs, [25, 50, 75], axis=0)
        q1 = np.repeat(np.array([[0.25, 0.5, 0.75]]).T, 2, axis=1)
        assert_allclose(q0, q1, atol=0.025)

        tau = stats.kendalltau(*rvs.T)[0]
        tau_cop = self.copula.tau()
        assert_allclose(tau, tau_cop, rtol=0.08, atol=0.005)

        if isinstance(self.copula, IndependenceCopula):
            # skip rest, no `_arg_from_tau` in IndependenceCopula
            return
        theta = self.copula.fit_corr_param(rvs)
        theta_cop = getattr(self.copula, "theta", None)
        if theta_cop is None:
            # elliptical
            theta_cop = self.copula.corr[0, 1]
        assert_allclose(theta, theta_cop, rtol=0.1, atol=0.005)


class CheckModernCopula(CheckCopula):

    def test_seed_default_rng(self):
        seed1 = np.random.default_rng()
        seed2 = np.random.default_rng()
        seed2.bit_generator.state = seed1.bit_generator.state
        nobs = 2000
        rvs1 = self.copula.rvs(nobs, rng=seed1)
        rvs2 = self.copula.rvs(nobs, rng=seed2)
        assert_allclose(rvs1, rvs2)

    @pytest.mark.parametrize(
        "rng", [None, 0, np.random.RandomState(0), np.random.default_rng(0)]
    )
    def test_rng_types(self, rng):
        nobs = 2000
        rvs = self.copula.rvs(nobs, rng=rng)
        assert isinstance(rvs, np.ndarray)
        assert np.issubdtype(rvs.dtype, np.float64)

    @pytest.mark.parametrize("seed", ["random_state", "generator", 0])
    def test_seed(self, seed):
        if seed == "random_state":
            seed1 = np.random.RandomState(0)
            seed2 = np.random.RandomState(0)
        elif seed == "generator":
            seed1 = np.random.default_rng(0)
            seed2 = 0
        else:
            seed1 = 0
            seed2 = np.random.default_rng(0)

        nobs = 2000
        expected_warn = None if seed1 is not None else FutureWarning
        with pytest_warns(expected_warn):
            rvs1 = self.copula.rvs(nobs, rng=seed1)
        with pytest_warns(FutureWarning):
            rvs2 = self.copula.rvs(nobs, random_state=seed2)
        assert_allclose(rvs1, rvs2)


class TestIndependenceCopula(CheckCopula):
    copula = IndependenceCopula()
    dim = 2
    pdf_u = np.ones(10)
    cdf_u = np.prod(CheckCopula.u, axis=1)


@pytest.mark.parametrize("k_dim", [2, 3, 5])
def test_independence_copula_dims(k_dim):
    copula = IndependenceCopula(k_dim=k_dim)
    assert copula.k_dim == k_dim
    u = np.random.default_rng(0).uniform(size=(7, k_dim))
    assert_allclose(copula.cdf(u), u.prod(axis=1), rtol=1e-14)
    assert_allclose(copula.pdf(u), np.ones(7), rtol=1e-14)
    assert_allclose(copula.logpdf(u), np.zeros(7), atol=1e-14)
    # single point
    assert np.shape(copula.pdf(u[0])) == ()
    assert_allclose(copula.cdf(u[0].tolist()), u[0].prod(), rtol=1e-14)
    assert copula.tau() == 0

    rvs = copula.rvs(2000, rng=np.random.default_rng(3))
    assert rvs.shape == (2000, k_dim)
    # uniform margins, the threshold is small to make false failures unlikely
    for i in range(k_dim):
        assert stats.kstest(rvs[:, i], "uniform").pvalue > 1e-4
    # independent: standard error of a correlation is 1 / sqrt(nobs) = 0.022
    corr = np.corrcoef(rvs.T)
    assert_allclose(corr - np.eye(k_dim), 0, atol=0.1)


def test_independence_copula_args():
    copula = IndependenceCopula()
    # no parameters, only rvs checks the arguments
    for args in [(), None]:
        assert copula.rvs(3, args=args, rng=0).shape == (3, 2)
    with pytest.raises(ValueError, match="does not use copula parameters"):
        copula.rvs(3, args=(0.5,))


def test_independence_copula_unavailable():
    copula = IndependenceCopula()
    with pytest.raises(NotImplementedError, match="constant"):
        copula.plot_pdf()
    # no parameter to estimate from tau
    data = copula.rvs(100, rng=0)
    with pytest.raises(NotImplementedError):
        copula.fit_corr_param(data)


def test_independence_copula_tau_simulated():
    # the standard error of Kendall's tau is about 0.015 for 2000 observations
    tau = IndependenceCopula().tau_simulated(nobs=2000, rng=np.random.default_rng(5))
    assert_allclose(tau, 0, atol=0.06)


class _ProductCopula(Copula):
    # minimal subclass with only the abstract methods, independence
    def pdf(self, u, args=()):
        return np.ones(np.asarray(u).shape[:-1])

    def cdf(self, u, args=()):
        return np.prod(u, axis=-1)


class _TauCopula(_ProductCopula):
    # parameter is Kendall's tau
    def _arg_from_tau(self, tau):
        return tau


def test_copula_base_class():
    # abstract class
    with pytest.raises(TypeError):
        Copula()

    copula = _ProductCopula()
    assert copula.k_dim == 2
    assert _ProductCopula(k_dim=4).k_dim == 4
    u = np.array([[0.2, 0.3], [0.5, 0.9]])
    # the default logpdf is the log of the pdf
    assert_allclose(copula.logpdf(u), np.log(copula.pdf(u)), atol=1e-14)
    # subclasses need to define rvs and the parameter from tau
    with pytest.raises(NotImplementedError):
        copula.rvs(3)
    with pytest.raises(NotImplementedError):
        copula.tau_simulated()
    with pytest.raises(NotImplementedError):
        copula.fit_corr_param(u)
    with pytest.raises(ValueError, match="2-dimensional"):
        _ProductCopula(k_dim=3).plot_scatter(sample=np.ones((3, 3)))


@pytest.mark.parametrize("k_dim", [2, 3, 4])
def test_copula_fit_corr_param_average_tau(k_dim):
    # the parameter is estimated from the average of the pairwise Kendall's
    # tau
    corr = 0.5 * np.eye(k_dim) + 0.5
    data = GaussianCopula(corr=corr, k_dim=k_dim).rvs(100, rng=np.random.default_rng(8))
    taus = [
        stats.kendalltau(data[:, i], data[:, j])[0]
        for i in range(k_dim)
        for j in range(i + 1, k_dim)
    ]
    res = _TauCopula(k_dim=k_dim).fit_corr_param(data)
    assert_allclose(res, np.mean(taus), rtol=1e-12)


def _macro_growth():
    data = macrodata.load_pandas().data[["realcons", "realinv", "realgdp"]]
    return 100 * np.diff(np.log(data.to_numpy()), axis=0)


COPULAS = {
    "clayton": ClaytonCopula,
    "frank": FrankCopula,
    "gumbel": GumbelCopula,
    "gaussian": GaussianCopula,
}


@pytest.mark.parametrize("name", RESULTS_R["fit_2d"])
def test_fit_corr_param_r(name):
    # R copula: fitCopula, method="itau"
    res = COPULAS[name]().fit_corr_param(_macro_growth()[:, :2])
    # tau is inverted numerically for Frank
    assert_allclose(res, RESULTS_R["fit_2d"][name], rtol=1e-8)


@pytest.mark.parametrize("name", RESULTS_R["fit_2d_negative"])
def test_fit_corr_param_negative_r(name):
    # real gdp growth and change of the unemployment rate, which has ties
    unemp = macrodata.load_pandas().data["unemp"].to_numpy()
    data = np.column_stack([_macro_growth()[:, 2], np.diff(unemp)])
    res = COPULAS[name]().fit_corr_param(data)
    assert_allclose(res, RESULTS_R["fit_2d_negative"][name], rtol=1e-8)


@pytest.mark.parametrize("name", RESULTS_R["fit_3d"])
def test_fit_corr_param_3d_r(name):
    # R copula: etau, method="tau.mean"
    res = COPULAS[name](k_dim=3).fit_corr_param(_macro_growth())
    # etau inverts tau numerically for Frank with a tolerance of 1.2e-4
    rtol = 1e-4 if name == "frank" else 1e-10
    assert_allclose(res, RESULTS_R["fit_3d"][name], rtol=rtol)


@pytest.mark.parametrize("name", RESULTS_R["fit_3d_mean_theta"])
def test_fit_corr_param_3d_mean_theta_r(name):
    # fitCopula in R averages the parameters of the pairs, fit_corr_param uses
    # the parameter at the average tau for Archimedean copulas
    data = _macro_growth()
    pairs = [(0, 1), (0, 2), (1, 2)]
    theta = [COPULAS[name]().fit_corr_param(data[:, pair]) for pair in pairs]
    assert_allclose(np.mean(theta), RESULTS_R["fit_3d_mean_theta"][name], rtol=1e-7)


class CheckRvsDim:
    # class to check rvs for larger k_dim
    def test_rvs(self):
        nobs = 2000
        use_pdf = getattr(self, "use_pdf", False)
        # seed adjusted to avoid test failures with rvs numbers
        rng = np.random.RandomState(97651629)  # 27658622)
        rvs = self.copula.rvs(nobs, rng=rng)
        chi2t, rvs = check_cop_rvs(
            self.copula, rvs=rvs, nobs=nobs, k=10, use_pdf=use_pdf, rng=rng
        )
        assert chi2t.pvalue > 0.1

        k = self.dim
        assert k == rvs.shape[1]

        tau_cop = self.copula.tau()

        if np.ndim(tau_cop) == 2:
            # elliptical copula with tau matrix
            tau = np.eye(k)
            for i in range(k):
                for j in range(i + 1, k):
                    tau_ij = stats.kendalltau(rvs[..., i], rvs[..., j])[0]
                    tau[i, j] = tau[j, i] = tau_ij
            atol = 0.05
        else:
            taus = [
                stats.kendalltau(rvs[..., i], rvs[..., j])[0]
                for i in range(k)
                for j in range(i + 1, k)
            ]
            tau = np.mean(taus)
            atol = 0

        assert_allclose(tau, tau_cop, rtol=0.05, atol=atol)
        theta_est = self.copula.fit_corr_param(rvs)
        # specific to archimedean
        assert_allclose(theta_est, self.copula.args[0], rtol=0.1, atol=atol)

    @pytest.mark.parametrize(
        "rng", [0, np.random.RandomState(0), np.random.default_rng(0)]
    )
    def test_rng_types(self, rng):
        nobs = 2000
        rvs = self.copula.rvs(nobs, rng=rng)
        assert isinstance(rvs, np.ndarray)
        assert np.issubdtype(rvs.dtype, np.float64)

        with pytest_warns(FutureWarning):
            self.copula.rvs(nobs, random_state=rng)


class TestGaussianCopula(CheckModernCopula):
    copula = GaussianCopula(corr=[[1.0, 0.8], [0.8, 1.0]])
    dim = 2
    pdf_u = [
        1.03308741,
        0.06507279,
        0.72896012,
        0.65389439,
        16.45012399,
        0.34813218,
        0.06768115,
        0.08168840,
        0.40521741,
        1.26723470,
    ]
    cdf_u = [
        0.31906854,
        0.06230196,
        0.19284669,
        0.39952707,
        0.98144792,
        0.25677003,
        0.05932818,
        0.09605404,
        0.35211017,
        0.20885480,
    ]

    def test_rvs(self):
        # copied from student t test,
        # currently inconsistent with non-elliptical copulas
        super().test_rvs()
        rs = np.random.RandomState(97651627)
        chi2t, rvs = check_cop_rvs(
            self.copula, rvs=self.rvs, nobs=2000, k=10, use_pdf=True, rng=rs
        )
        assert chi2t.pvalue > 0.1
        tau = stats.kendalltau(*rvs.T)[0]
        tau_cop = self.copula.tau()
        assert_allclose(tau, tau_cop, rtol=0.05)

        corr_est = self.copula.fit_corr_param(rvs)
        assert_allclose(corr_est, 0.8, rtol=0.1)


class TestGaussianCopula3d(CheckRvsDim):
    copula = GaussianCopula(
        corr=[[1.0, 0.8, 0.1], [0.8, 1.0, 0.3], [0.1, 0.3, 1.0]], k_dim=3
    )
    dim = 3
    use_pdf = False


class TestStudentTCopula(CheckModernCopula):
    copula = StudentTCopula(corr=[[1.0, 0.8], [0.8, 1.0]], df=2)
    dim = 2
    pdf_u = [
        0.8303065,
        0.1359839,
        0.5157746,
        0.4776421,
        26.2173959,
        0.3070661,
        0.1349173,
        0.1597064,
        0.3303230,
        1.0482301,
    ]
    cdf_u = [
        0.31140349,
        0.05942746,
        0.18548601,
        0.39143974,
        0.98347259,
        0.24894028,
        0.05653947,
        0.09210693,
        0.34447385,
        0.20429882,
    ]

    def test_cdf(self):
        with pytest.raises(NotImplementedError):
            self.copula.cdf(self.u)

    def test_rvs(self):
        super().test_rvs()
        rs = np.random.RandomState(97651625)
        chi2t, rvs = check_cop_rvs(
            self.copula, rvs=self.rvs, nobs=2000, k=10, use_pdf=True, rng=rs
        )
        assert chi2t.pvalue > 0.1
        tau = stats.kendalltau(*rvs.T)[0]
        tau_cop = self.copula.tau()
        assert_allclose(tau, tau_cop, rtol=0.05)


class TestStudentTCopula3d(CheckRvsDim):
    copula = StudentTCopula(
        corr=[[1.0, 0.8, 0.1], [0.8, 1.0, 0.3], [0.1, 0.3, 1.0]], k_dim=3, df=10
    )
    dim = 3
    use_pdf = True


# ---------------------------------------------------------------------
# Elliptical copulas: reference values, arguments, tau and tail dependence
# ---------------------------------------------------------------------

# Reference values from the R package ``copula`` 1.1.7 (R 4.6.2), at the
# points u_ref (see above) and, for three dimensions, at
# u3 = [[0.3, 0.5, 0.8], [0.9, 0.2, 0.4]]:
#   > dCopula(u_ref, normalCopula(-0.6)); pCopula(u_ref, normalCopula(-0.6))
#   > dCopula(u_ref, tCopula(-0.6, df = 5))
#   > dCopula(u_ref, tCopula(0.5, df = 4)); dCopula(u_ref, tCopula(0, df = 4))
#   > dCopula(u3, tCopula(c(0.8, 0.1, 0.3), dim = 3, dispstr = "un", df = 10))
#   > cp3 <- normalCopula(c(0.8, 0.1, 0.3), dim = 3, dispstr = "un")
#   > dCopula(u3, cp3); pCopula(u3, cp3)
u3_ref = np.array([[0.3, 0.5, 0.8], [0.9, 0.2, 0.4]])
corr3_ref = [[1.0, 0.8, 0.1], [0.8, 1.0, 0.3], [0.1, 0.3, 1.0]]

student_pdf_ref = [
    pytest.param(
        None,
        4,
        [
            1.109121472642680,
            1.026214139448135,
            1.083150143686889,
            1.024087088390868,
            1.436700972843466,
            1.047486101579777,
        ],
        id="corr-none",
    ),
    pytest.param(
        0.5,
        4,
        [
            2.3236412022290844,
            1.4249120300849680,
            1.3151804033452881,
            0.9917044038902756,
            0.3410187826992220,
            0.3770798043996171,
        ],
        id="corr-pos",
    ),
    pytest.param(
        -0.6,
        5,
        [
            0.2112017743083807,
            0.5645827750164465,
            0.9794917502440487,
            0.9710248151937938,
            4.2081430709032386,
            2.2185030445897205,
        ],
        id="corr-neg",
    ),
]


@pytest.mark.parametrize("corr, df, pdf", student_pdf_ref)
def test_student_t_copula_pdf_r(corr, df, pdf):
    copula = StudentTCopula(corr=corr, df=df)
    if corr is None:
        assert_allclose(copula.corr, np.eye(2))
    assert_allclose(copula.pdf(u_ref), pdf, rtol=1e-10)
    assert_allclose(copula.logpdf(u_ref), np.log(pdf), rtol=1e-9, atol=1e-12)


def test_student_t_copula_pdf_3d_r():
    copula = StudentTCopula(corr=corr3_ref, df=10, k_dim=3)
    expected = [1.6271343880468447, 0.0325186579610488]
    assert_allclose(copula.pdf(u3_ref), expected, rtol=1e-10)
    # a single point gives a scalar
    assert np.shape(copula.pdf(u3_ref[0])) == ()


def test_gaussian_copula_negative_corr_r():
    # negative correlation, see also gh-7647
    copula = GaussianCopula(corr=-0.6)
    pdf = [
        0.1064140064244750,
        0.6267683524046043,
        1.0032022176537669,
        1.0242153212941281,
        3.4477517315559165,
        2.0225038880214385,
    ]
    cdf = [
        0.0002389755050728071,
        0.0104793003507521396,
        0.3400309967069680139,
        0.3321124814903326783,
        0.0344772995104953572,
        0.0994393241006471251,
    ]
    assert_allclose(copula.pdf(u_ref), pdf, rtol=1e-10)
    assert_allclose(copula.logpdf(u_ref), np.log(pdf), rtol=1e-10)
    # the cdf is computed by numerical integration, absolute accuracy about
    # 1e-5 in both packages
    assert_allclose(copula.cdf(u_ref, rng=0), cdf, atol=1e-4)
    assert_allclose(copula.tau(), 2 * np.arcsin(-0.6) / np.pi, rtol=1e-14)


def test_gaussian_copula_3d_r():
    copula = GaussianCopula(corr=corr3_ref, k_dim=3)
    assert_allclose(copula.pdf(u3_ref), [1.58550040782467216, 0.01495922925761303])
    # numerical integration, see above for atol
    assert_allclose(
        copula.cdf(u3_ref, rng=0), [0.2311845397860755, 0.1136474260790316], atol=1e-4
    )


def test_gaussian_copula_default_corr_is_independence():
    # the default is the identity matrix
    copula = GaussianCopula()
    assert_allclose(copula.corr, np.eye(2))
    assert_allclose(copula.pdf(u_ref), 1, rtol=1e-12)
    # cdf: numerical integration, see above for atol
    assert_allclose(copula.cdf(u_ref, rng=0), u_ref.prod(axis=1), atol=1e-4)

    copula = GaussianCopula(k_dim=3)
    assert_allclose(copula.corr, np.eye(3))
    assert_allclose(copula.pdf(u3_ref), 1, rtol=1e-12)


@pytest.mark.parametrize("corr", [0.3, [[1, 0.3], [0.3, 1]], np.array([[1, 0.3], [0.3, 1]])])
@pytest.mark.parametrize("cls", [GaussianCopula, StudentTCopula])
def test_elliptical_corr_forms(cls, corr):
    kwargs = {"df": 4} if cls is StudentTCopula else {}
    copula = cls(corr=corr, **kwargs)
    assert isinstance(copula.corr, np.ndarray)
    assert_allclose(copula.corr, [[1, 0.3], [0.3, 1]])
    assert copula.k_dim == 2
    # kendall's tau uses the off-diagonal element
    assert_allclose(copula.tau(), 2 * np.arcsin(0.3) / np.pi, rtol=1e-14)


def test_student_t_copula_attributes():
    copula = StudentTCopula(corr=0.3, df=4)
    assert copula.df == 4
    assert copula.args[1] == 4
    assert_allclose(copula.args[0], [[1, 0.3], [0.3, 1]])
    copula = StudentTCopula(df=4, k_dim=3)
    assert_allclose(copula.corr, np.eye(3))


def test_gaussian_copula_allow_singular():
    # perfectly correlated, the sample is on the diagonal
    copula = GaussianCopula(corr=[[1.0, 1.0], [1.0, 1.0]], allow_singular=True)
    rvs = copula.rvs(20, rng=np.random.default_rng(0))
    assert rvs.shape == (20, 2)
    # numpy's multivariate_normal factors corr with an SVD. Depending on the
    # LAPACK build the zero singular value is exact or a rounding error of
    # order 1e-16, which enters through its square root, so the two columns
    # agree to about 1e-8 (4.4e-9 seen in CI); independent columns would
    # differ by about 0.3.
    assert_allclose(rvs[:, 0], rvs[:, 1], rtol=0, atol=1e-7)


@pytest.mark.parametrize(
    "copula",
    [GaussianCopula(corr=0.5), StudentTCopula(corr=0.5, df=4)],
    ids=["gaussian", "student_t"],
)
@pytest.mark.parametrize("method", ["pdf", "logpdf", "rvs"])
def test_elliptical_args_not_allowed(copula, method):
    # copula parameters are attributes, args are only accepted if empty
    func = getattr(copula, method)
    data = 5 if method == "rvs" else u_ref
    expected = func(data, rng=0) if method == "rvs" else func(data)
    # logpdf of the base class unpacks args
    for args in [()] if method == "logpdf" else [(), None]:
        if method == "rvs":
            res = func(data, args=args, rng=0)
        else:
            res = func(data, args=args)
        assert_allclose(res, expected, rtol=1e-14)
    with pytest.raises(ValueError, match="copula parameters in attributes"):
        func(data, args=(0.5,))


def test_gaussian_copula_cdf_args_not_allowed():
    copula = GaussianCopula(corr=0.5)
    with pytest.raises(ValueError, match="copula parameters in attributes"):
        copula.cdf(u_ref, args=(0.5,))


def test_student_t_copula_cdf_not_implemented():
    copula = StudentTCopula(corr=0.5, df=4)
    with pytest.raises(NotImplementedError, match="closed form"):
        copula.cdf(u_ref)


def _bvn_cdf(x, y, rho):
    # bivariate standard normal cdf by numerical integration of
    # int_{-inf}^x phi(s) Phi((y - rho s) / sqrt(1 - rho^2)) ds
    from scipy import integrate

    sd = np.sqrt(1 - rho**2)
    return integrate.quad(
        lambda s: stats.norm.pdf(s) * stats.norm.cdf((y - rho * s) / sd),
        -np.inf,
        x,
        epsabs=1e-12,
        epsrel=1e-12,
    )[0]


def _gaussian_copula_cdf(u, rho):
    x = stats.norm.ppf(u)
    return np.array([_bvn_cdf(a, b, rho) for a, b in x])


def test_elliptical_cdf_rng():
    # the cdf is computed by numerical integration with an absolute
    # accuracy of about 1e-5
    copula = GaussianCopula(corr=0.5)
    expected = _gaussian_copula_cdf(u_ref, 0.5)
    res = copula.cdf(u_ref, rng=np.random.default_rng(0))
    assert_allclose(res, expected, atol=1e-4)
    # the deprecated keyword
    with pytest.warns(FutureWarning, match="random_state"):
        res2 = copula.cdf(u_ref, random_state=0)
    assert_allclose(res2, expected, atol=1e-4)

class _FrozenWithoutRng:
    # frozen multivariate distribution, cdf without ``rng`` keyword
    def __init__(self, frozen):
        self._frozen = frozen

    def cdf(self, x):
        return self._frozen.cdf(x)


class _GaussianNoRngCopula(GaussianCopula):
    # user defined elliptical copula, the distribution of the multivariate
    # normal does not accept ``rng`` (as in old versions of scipy)
    def __init__(self, corr):
        super().__init__(corr=corr)
        self.distr_mv = _FrozenWithoutRng(self.distr_mv)


def test_elliptical_cdf_distribution_without_rng():
    corr = [[1.0, 0.5], [0.5, 1.0]]
    expected = _gaussian_copula_cdf(u_ref, 0.5)
    copula = _GaussianNoRngCopula(corr)
    assert_allclose(copula.cdf(u_ref, rng=0), expected, atol=1e-4)
    assert_allclose(copula.cdf(u_ref), expected, atol=1e-4)


def test_elliptical_tau_explicit_corr():
    # corr as argument instead of the attribute of the copula
    copula = GaussianCopula(corr=0.1)
    corr = np.array([[1.0, 0.3], [0.3, 1.0]])
    expected = 2 * np.arcsin(0.3) / np.pi
    assert_allclose(copula.tau(corr), expected, rtol=1e-14)
    assert_allclose(copula.tau(corr=np.array(0.3)), expected, rtol=1e-14)
    # R: tau(normalCopula(0.5)), tau(tCopula(0.5, df = 4))
    assert_allclose(copula.tau(np.array(0.5)), 1 / 3, rtol=1e-14)
    assert_allclose(StudentTCopula(corr=0.1, df=4).tau(np.array(0.5)), 1 / 3)
    # elementwise for matrices that are not 2 by 2
    corr3 = np.array(corr3_ref)
    assert_allclose(copula.tau(corr3), 2 * np.arcsin(corr3) / np.pi, rtol=1e-14)
    # and the inverse
    assert_allclose(copula.corr_from_tau(expected), 0.3, rtol=1e-14)
    assert_allclose(
        copula.corr_from_tau(np.array([-0.5, 0.0, 1 / 3])),
        np.sin(np.array([-0.5, 0.0, 1 / 3]) * np.pi / 2),
        rtol=1e-14,
    )


@pytest.mark.parametrize(
    "corr, df, expected",
    [
        # R: lambda(tCopula(0.5, df = 4)), lambda(tCopula(-0.3, df = 3)),
        # lambda(tCopula(0.8, df = 10)); lower and upper are equal
        (0.5, 4, 0.2531699951003227),
        (-0.3, 3, 0.05268471457492039),
        (0.8, 10, 0.2925184553957731),
    ],
)
def test_student_t_dependence_tail_r(corr, df, expected):
    # explicit corr, as 2 by 2 matrix and as scalar array, the copula has
    # other values of corr
    copula = StudentTCopula(corr=0.1, df=df)
    for c in [np.array([[1.0, corr], [corr, 1.0]]), np.array(corr)]:
        lower, upper = copula.dependence_tail(c)
        assert_allclose(lower, expected, rtol=1e-12)
        assert_allclose(upper, expected, rtol=1e-12)
    # attribute
    lower, upper = StudentTCopula(corr=corr, df=df).dependence_tail()
    assert_allclose([lower, upper], expected, rtol=1e-12)
    # array of correlations, one df
    lower, upper = copula.dependence_tail(np.array([corr, corr]))
    assert_allclose(lower, [expected, expected], rtol=1e-12)


def test_gaussian_dependence_tail_r():
    # R: lambda(normalCopula(0.5)) is c(lower = 0, upper = 0)
    assert GaussianCopula(corr=0.5).dependence_tail() == (0, 0)


def _kendall_tau_matrix(x):
    k = x.shape[1]
    tau = np.eye(k)
    for i in range(k):
        for j in range(i + 1, k):
            tau[i, j] = tau[j, i] = stats.kendalltau(x[:, i], x[:, j])[0]
    return tau


@pytest.mark.parametrize(
    "copula",
    [GaussianCopula(corr=0.6), StudentTCopula(corr=0.6, df=4)],
    ids=["gaussian", "student_t"],
)
def test_elliptical_fit_corr_param(copula):
    # R: iTau(normalCopula(), tau) = sin(tau * pi / 2)
    data = copula.rvs(200, rng=np.random.default_rng(12345))
    tau = stats.kendalltau(data[:, 0], data[:, 1])[0]
    assert_allclose(copula.fit_corr_param(data), np.sin(tau * np.pi / 2), rtol=1e-12)
    # a pandas DataFrame
    import pandas as pd

    res = copula.fit_corr_param(pd.DataFrame(data))
    assert_allclose(res, np.sin(tau * np.pi / 2), rtol=1e-12)


@pytest.mark.parametrize("cls", [GaussianCopula, StudentTCopula])
def test_elliptical_fit_corr_param_3d(cls):
    kwargs = {"df": 5} if cls is StudentTCopula else {}
    copula = cls(corr=corr3_ref, k_dim=3, **kwargs)
    data = copula.rvs(300, rng=np.random.default_rng(54321))
    tau = _kendall_tau_matrix(data)
    res = copula.fit_corr_param(data)
    assert res.shape == (3, 3)
    assert_allclose(res, np.sin(tau * np.pi / 2), rtol=1e-12)
    # unit diagonal, symmetric
    assert_allclose(np.diag(res), 1, rtol=1e-12)
    assert_allclose(res, res.T, rtol=1e-12)


class TestClaytonCopula(CheckModernCopula):
    copula = ClaytonCopula(theta=1.2)
    dim = 2
    pdf_u = [
        1.0119836,
        0.2072728,
        0.8148839,
        0.9481976,
        2.1419659,
        0.6828507,
        0.2040454,
        0.2838497,
        0.8197787,
        1.1096360,
    ]
    cdf_u = [
        0.28520375,
        0.06101690,
        0.17703377,
        0.36848218,
        0.97772088,
        0.24082057,
        0.05811908,
        0.09343934,
        0.33012582,
        0.18738753,
    ]


class TestClaytonCopula_3d(CheckRvsDim):
    # currently only checks rvs
    copula = ClaytonCopula(theta=1.2, k_dim=3)
    dim = 3


class TestClaytonCopulaNegativeTheta:
    # Clayton copula with theta in (-1, 0), negative dependence, gh-7647.
    # The cdf and pdf are zero where u**(-theta) + v**(-theta) < 1.
    # Reference values from the R package ``copula`` 1.1.7 (R 4.6.2):
    #   > library(copula); options(digits = 16)
    #   > u <- cbind(c(0.1, 0.3, 0.6, 0.8, 0.05, 0.9),
    #   +             c(0.1, 0.2, 0.7, 0.5, 0.95, 0.15))
    #   > pCopula(u, claytonCopula(-0.5)); dCopula(u, claytonCopula(-0.5))
    #   > pCopula(u, claytonCopula(-0.8)); dCopula(u, claytonCopula(-0.8))
    u = np.array(
        [
            [0.1, 0.1],
            [0.3, 0.2],
            [0.6, 0.7],
            [0.8, 0.5],
            [0.05, 0.95],
            [0.9, 0.15],
        ]
    )
    ref = {
        -0.5: (
            [
                0.0,
                0.0,
                0.3736347481304543,
                0.3618431196944250,
                0.0393174298923166,
                0.1128836574924424,
            ],
            [
                0.0,
                0.0,
                0.7715167498104596,
                0.7905694150420948,
                2.2941573387056176,
                1.3608276348795434,
            ],
        ),
        -0.8: (
            [
                0.0,
                0.0,
                0.33439209002700404,
                0.32894130432627239,
                0.02413165366238150,
                0.08440175389942092,
            ],
            [
                0.0,
                0.0,
                0.4590146429736535,
                0.4681089571223476,
                3.4366794303911181,
                1.3156863199006139,
            ],
        ),
    }

    @pytest.mark.parametrize("theta", [-0.5, -0.8])
    def test_r_reference(self, theta):
        cdf, pdf = self.ref[theta]
        copula = ClaytonCopula(theta=theta)
        # no invalid value or overflow warnings in the region outside of
        # the support, where the values are exactly zero. atol is not needed
        # for the values inside of the support
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            assert_allclose(copula.cdf(self.u), cdf, rtol=1e-11, atol=1e-15)
            assert_allclose(copula.pdf(self.u), pdf, rtol=1e-11, atol=1e-15)
            logpdf = copula.logpdf(self.u)
        # the log of zero is -inf
        with np.errstate(divide="ignore"):
            expected = np.log(pdf)
        assert_allclose(logpdf, expected, rtol=1e-11)
        assert np.isneginf(logpdf[:2]).all()

        # single observation, outside and inside of the support
        for i in (0, 2):
            assert np.shape(copula.cdf(self.u[i])) == ()
            assert_allclose(copula.cdf(self.u[i]), cdf[i], rtol=1e-11, atol=1e-15)
            assert_allclose(copula.pdf(self.u[i]), pdf[i], rtol=1e-11, atol=1e-15)

    def test_logpdf_close_to_boundary_of_support(self):
        # points just inside of the support have a positive and finite pdf,
        # u**(-theta) + v**(-theta) - 1 is 1e-4 and 0 at the boundary
        theta = -0.8
        copula = ClaytonCopula(theta=theta)
        u1 = np.array([0.3, 0.6])
        u2 = (1 - u1 ** (-theta) + 1e-4) ** (-1 / theta)
        u = np.column_stack([u1, u2])
        pdf = copula.pdf(u)
        assert np.all(pdf > 1)
        assert_allclose(copula.logpdf(u), np.log(pdf), rtol=1e-12)
        # outside, the pdf is exactly zero
        u_out = np.column_stack([u1, 0.999 * u2])
        assert_allclose(copula.pdf(u_out), 0.0)
        assert np.isneginf(copula.logpdf(u_out)).all()

    @pytest.mark.parametrize("theta", [-0.5, -0.8])
    def test_frechet_hoeffding_bounds(self, theta):
        # W(u, v) = max(u + v - 1, 0) <= C(u, v) <= min(u, v) = M(u, v)
        grid = np.linspace(0.05, 0.95, 10)
        u = np.column_stack([g.ravel() for g in np.meshgrid(grid, grid)])
        cdf = ClaytonCopula(theta=theta).cdf(u)
        assert np.all(cdf >= np.maximum(u.sum(axis=1) - 1, 0) - 1e-12)
        assert np.all(cdf <= u.min(axis=1) + 1e-12)

    @pytest.mark.parametrize("theta", [-0.5, -0.8])
    def test_pdf_is_mixed_partial_of_cdf(self, theta):
        # inside of the support, the pdf is the mixed second derivative of
        # the cdf. The central finite differences have an error of about 1e-7
        copula = ClaytonCopula(theta=theta)
        u = self.u[2:]
        h = 1e-5
        fd = (
            copula.cdf(u + [h, h])
            - copula.cdf(u + [h, -h])
            - copula.cdf(u + [-h, h])
            + copula.cdf(u + [-h, -h])
        ) / (4 * h**2)
        assert_allclose(copula.pdf(u), fd, rtol=1e-5)

    def test_tau_and_zero_mass(self):
        # R: tau(claytonCopula(-0.5)) is -1/3, and theta / (theta + 2)
        copula = ClaytonCopula(theta=-0.5)
        assert_allclose(copula.tau(), -1 / 3, rtol=1e-14)
        # the cdf is zero on the region u**0.5 + v**0.5 < 1, which has
        # probability mass zero, the pdf integrates to one over the rest.
        # With u = s**2 and v = t**2 the integrand is 4 * s * t * pdf, the
        # midpoint rule has an error of the order of 1 / n for the cells
        # on the boundary of the support, 0.003 for n = 300
        n = 300
        grid = (np.arange(n) + 0.5) / n
        ss, tt = np.meshgrid(grid, grid)
        points = np.column_stack([ss.ravel() ** 2, tt.ravel() ** 2])
        integrand = copula.pdf(points) * 4 * ss.ravel() * tt.ravel()
        assert_allclose(integrand.mean(), 1.0, atol=5e-3)
        # the cdf is zero where the pdf is zero
        assert np.all(copula.cdf(points)[copula.pdf(points) == 0] == 0)

    def test_positive_theta_unchanged(self):
        # the values for positive theta, R: pCopula and dCopula with
        # claytonCopula(2.5), first two points
        copula = ClaytonCopula(theta=2.5)
        assert_allclose(
            copula.cdf(self.u[:2]),
            [0.07583381260916790, 0.17764019188719296],
            rtol=1e-12,
        )
        assert_allclose(
            copula.pdf(self.u[:2]),
            [6.656491636871463946, 2.078672496276522175],
            rtol=1e-12,
        )
        assert_allclose(
            copula.logpdf(self.u[:2]),
            np.log([6.656491636871463946, 2.078672496276522175]),
            rtol=1e-12,
        )


class TestFrankCopula(CheckModernCopula):
    copula = FrankCopula(theta=3)
    dim = 2
    pdf_u = [
        0.9646599,
        0.5627195,
        0.8941964,
        0.8364614,
        2.9570945,
        0.6665601,
        0.5779906,
        0.5241333,
        0.7156741,
        1.1074024,
    ]
    cdf_u = [
        0.27467496,
        0.05492539,
        0.15995939,
        0.36750702,
        0.97782283,
        0.23412757,
        0.05196265,
        0.08676979,
        0.32803721,
        0.16320730,
    ]


class TestFrankCopula_3d(CheckRvsDim):
    copula = FrankCopula(theta=3, k_dim=3)
    dim = 3


class TestGumbelCopula(CheckModernCopula):
    copula = GumbelCopula(theta=1.5)
    dim = 2
    pdf_u = [
        1.0391696,
        0.6539579,
        0.9878446,
        0.8679504,
        16.6030932,
        0.7542073,
        0.6668307,
        0.6275887,
        0.7477991,
        1.1564864,
    ]
    cdf_u = [
        0.27194634,
        0.05484380,
        0.15668190,
        0.37098420,
        0.98176346,
        0.23422865,
        0.05188260,
        0.08659615,
        0.33086960,
        0.15803914,
    ]


class TestGumbelCopula_3d(CheckRvsDim):
    copula = GumbelCopula(theta=1.5, k_dim=3)
    dim = 3


# ---------------------------------------------------------------------
# Copula.plot_scatter, Copula.plot_pdf, Copula.tau_simulated,
# GaussianCopula/StudentTCopula.dependence_tail, StudentTCopula.spearmans_rho
# and other_copulas.rvs_kernel.
# ---------------------------------------------------------------------


@pytest.mark.thread_unsafe(reason="Uses matplotlib")
@pytest.mark.matplotlib
def test_plot_scatter_generated_sample(close_figures):
    copula = GaussianCopula(corr=0.5)
    fig, sample = copula.plot_scatter(nobs=200, rng=np.random.default_rng(0))
    assert sample.shape == (200, 2)
    ax = fig.axes[0]
    assert ax.get_xlabel() == "u"
    assert ax.get_ylabel() == "v"
    # the plotted scatter points should be exactly the returned sample
    offsets = np.asarray(ax.collections[0].get_offsets())
    assert_allclose(offsets, sample)


@pytest.mark.thread_unsafe(reason="Uses matplotlib")
@pytest.mark.matplotlib
def test_plot_scatter_given_sample(close_figures):
    copula = GaussianCopula(corr=0.5)
    sample = copula.rvs(nobs=100, rng=np.random.default_rng(1))
    fig, returned = copula.plot_scatter(sample=sample)
    # a provided sample is used as-is, not regenerated
    assert returned is sample
    ax = fig.axes[0]
    offsets = np.asarray(ax.collections[0].get_offsets())
    assert_allclose(offsets, sample)


def test_plot_scatter_raises_for_higher_dim():
    cop3 = GaussianCopula(
        corr=[[1.0, 0.3, 0.2], [0.3, 1.0, 0.4], [0.2, 0.4, 1.0]], k_dim=3
    )
    with pytest.raises(ValueError):
        cop3.plot_scatter()


@pytest.mark.thread_unsafe(reason="Uses matplotlib")
@pytest.mark.matplotlib
def test_plot_pdf_grid_matches_pdf(close_figures):
    copula = GaussianCopula(corr=0.6)
    # grid parameters hardcoded in Copula.plot_pdf
    eps = 1e-4
    n_samples = 100
    uu, vv = np.meshgrid(
        np.linspace(eps, 1 - eps, n_samples),
        np.linspace(eps, 1 - eps, n_samples),
    )
    expected_points = np.vstack([uu.ravel(), vv.ravel()]).T

    with mock.patch.object(copula, "pdf", wraps=copula.pdf) as mock_pdf:
        fig = copula.plot_pdf()

    # plot_pdf should evaluate copula.pdf exactly once, on the expected grid
    assert mock_pdf.call_count == 1
    used_points = mock_pdf.call_args[0][0]
    assert_allclose(used_points, expected_points)

    ax = fig.axes[0]
    assert ax.get_xlabel() == "u"
    assert ax.get_ylabel() == "v"
    assert_allclose(ax.get_xlim(), (0, 1))
    assert_allclose(ax.get_ylim(), (0, 1))

    # the contour color range should be the 5th/95th percentile of the
    # pdf evaluated on that same grid
    expected_pdf = copula.pdf(expected_points).T.reshape(uu.shape)
    expected_min = np.nanpercentile(expected_pdf, 5)
    expected_max = np.nanpercentile(expected_pdf, 95)

    clim = None
    for artist in fig.findobj():
        if hasattr(artist, "get_clim"):
            clim = artist.get_clim()
            break
    assert clim is not None
    assert_allclose(clim, (expected_min, expected_max))


@pytest.mark.thread_unsafe(reason="Uses matplotlib")
@pytest.mark.matplotlib
def test_plot_pdf_axes_and_ticks(close_figures):
    import matplotlib.pyplot as plt

    copula = FrankCopula(theta=2)
    fig0, axes = plt.subplots(1, 2)
    fig = copula.plot_pdf(ticks_nbr=5, ax=axes[1])
    # the figure of the given axes is returned and used
    assert fig is fig0
    assert len(fig.axes) == 3
    assert len(axes[0].collections) == 0
    assert len(axes[1].collections) > 0
    assert axes[1].get_xlabel() == "u"
    assert axes[1].get_ylabel() == "v"
    assert_allclose(axes[1].get_aspect(), 1.0)

    # color bar ticks are equally spaced between the 5th and 95th percentile
    # of the pdf on the grid used by plot_pdf
    eps = 1e-4
    grid = np.linspace(eps, 1 - eps, 100)
    uu, vv = np.meshgrid(grid, grid)
    points = np.column_stack([uu.ravel(), vv.ravel()])
    pdf = FrankCopula(theta=2).pdf(points)
    expected = np.linspace(np.percentile(pdf, 5), np.percentile(pdf, 95), 5)
    cbar_ax = fig.axes[-1]
    assert_allclose(cbar_ax.get_yticks(), expected, rtol=1e-10)
    assert cbar_ax.get_ylabel() == "p"


@pytest.mark.thread_unsafe(reason="Uses matplotlib")
@pytest.mark.matplotlib
def test_plot_pdf_higher_dim_plots_bivariate(close_figures):
    # a copula with more than 2 dimensions plots the bivariate density with a
    # warning, the Clayton copula of dimension 3 evaluates its bivariate
    # density but warns that the dimension does not match k_dim
    copula = ClaytonCopula(theta=2.0, k_dim=3)
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        fig = copula.plot_pdf(ticks_nbr=4)
    categories = {w.category: str(w.message) for w in record}
    assert set(categories) == {RuntimeWarning, FutureWarning}
    assert "Plotting 2-dimensional Copula" in categories[RuntimeWarning]
    assert "different dimension than k_dim" in categories[FutureWarning]

    eps = 1e-4
    grid = np.linspace(eps, 1 - eps, 100)
    uu, vv = np.meshgrid(grid, grid)
    points = np.column_stack([uu.ravel(), vv.ravel()])
    # R: dCopula(u, claytonCopula(2)) is the same bivariate density
    pdf = ClaytonCopula(theta=2.0).pdf(points)
    expected = np.linspace(np.percentile(pdf, 5), np.percentile(pdf, 95), 4)
    assert_allclose(fig.axes[-1].get_yticks(), expected, rtol=1e-10)


@pytest.mark.thread_unsafe(reason="Uses matplotlib")
@pytest.mark.matplotlib
def test_plot_scatter_axes_and_rng(close_figures):
    import matplotlib.pyplot as plt

    copula = FrankCopula(theta=3)
    fig0, axes = plt.subplots(1, 2)
    fig, sample = copula.plot_scatter(nobs=60, rng=17, ax=axes[0])
    assert fig is fig0
    # the sample is the sample of rvs with the same seed
    assert_allclose(sample, copula.rvs(60, rng=17))
    assert_allclose(axes[0].collections[0].get_offsets(), sample)
    assert len(axes[1].collections) == 0
    assert axes[0].get_xlabel() == "u"
    assert axes[0].get_ylabel() == "v"


tau_simulated_cases = [
    GaussianCopula(corr=0.6),
    StudentTCopula(corr=0.6, df=4),
    ClaytonCopula(theta=1.5),
    FrankCopula(theta=3),
    GumbelCopula(theta=1.5),
]
tau_simulated_ids = ["gaussian", "student_t", "clayton", "frank", "gumbel"]


@pytest.mark.parametrize("copula", tau_simulated_cases, ids=tau_simulated_ids)
def test_tau_simulated(copula):
    # tau_simulated should recover each copula's own exact/closed-form
    # Kendall's tau (``.tau()``) up to Monte Carlo error.
    rng = np.random.default_rng(987654321)
    tau_sim = copula.tau_simulated(nobs=4000, rng=rng)
    tau_exact = copula.tau()
    assert_allclose(tau_sim, tau_exact, atol=0.05)


@pytest.mark.parametrize("copula", [GaussianCopula(), StudentTCopula(df=4)])
def test_elliptical_tau_array_like_corr(copula):
    # corr is documented as float, list and pandas Series are also accepted
    import pandas as pd

    corr = [0.3, -0.6, 0.0]
    # Kendall's tau of an elliptical copula, 2 / pi * arcsin(corr)
    expected = 2 * np.arcsin(corr) / np.pi
    assert_allclose(copula.tau(0.3), expected[0], rtol=1e-14)
    assert_allclose(copula.tau(corr), expected, rtol=1e-14)
    assert_allclose(copula.tau(np.array(corr)), expected, rtol=1e-14)
    assert_allclose(copula.tau(pd.Series(corr)), expected, rtol=1e-14)
    # 2 by 2 correlation matrix as list
    assert_allclose(copula.tau([[1, 0.3], [0.3, 1]]), expected[0], rtol=1e-14)
    # corr of the instance
    assert_allclose(StudentTCopula(corr=-0.6, df=4).tau(), expected[1], rtol=1e-14)


@pytest.mark.parametrize("copula", [GaussianCopula(), StudentTCopula(df=4)])
def test_elliptical_corr_from_tau_array_like(copula):
    tau = [0.2, -0.5, 0.0]
    # sin(tau * pi / 2), the inverse of Kendall's tau of an elliptical copula
    expected = np.sin(np.array(tau) * np.pi / 2)
    assert_allclose(copula.corr_from_tau(0.2), expected[0], rtol=1e-14)
    assert_allclose(copula.corr_from_tau(tau), expected, rtol=1e-14)
    assert_allclose(copula.corr_from_tau(np.array(tau)), expected, rtol=1e-14)
    # round trip
    assert_allclose(copula.tau(copula.corr_from_tau(tau)), tau, rtol=1e-12, atol=1e-15)


# corr, df, lambda; R: lambda(tCopula(corr, df = df))
dependence_tail_t_ref = [
    (0.5, 4, 0.2531699951003227),
    (-0.3, 3, 0.05268471457492039),
    (0.8, 10, 0.2925184553957731),
]


@pytest.mark.parametrize("corr, df, expected", dependence_tail_t_ref)
def test_student_t_dependence_tail_array_like_corr(corr, df, expected):
    # the corr argument is documented as float, a list is also accepted
    copula = StudentTCopula(corr=0.1, df=df)
    lower, upper = copula.dependence_tail(corr)
    assert_allclose(lower, expected, rtol=1e-12)
    assert_allclose(upper, expected, rtol=1e-12)
    lower, upper = copula.dependence_tail([corr, corr])
    assert_allclose(lower, [expected, expected], rtol=1e-12)
    assert_allclose(upper, [expected, expected], rtol=1e-12)
    lower, upper = copula.dependence_tail([[1, corr], [corr, 1]])
    assert_allclose(lower, expected, rtol=1e-12)


def test_independence_copula_cdf_array_like():
    import pandas as pd

    copula = IndependenceCopula()
    u = [[0.2, 0.5], [0.9, 0.1], [0.3, 0.3]]
    expected = [0.1, 0.09, 0.09]
    assert_allclose(copula.cdf(u), expected, rtol=1e-14)
    assert_allclose(copula.cdf(np.array(u)), expected, rtol=1e-14)
    assert_allclose(copula.cdf(pd.DataFrame(u)), expected, rtol=1e-14)
    assert_allclose(copula.cdf([0.2, 0.5]), 0.1, rtol=1e-14)

    copula = IndependenceCopula(k_dim=3)
    assert_allclose(copula.cdf([[0.2, 0.5, 0.5]]), [0.05], rtol=1e-14)
    assert_allclose(copula.cdf(pd.DataFrame([[0.2, 0.5, 0.5]])), [0.05], rtol=1e-14)


@pytest.mark.thread_unsafe(reason="Uses matplotlib")
@pytest.mark.matplotlib
@pytest.mark.parametrize("kind", ["list", "dataframe"])
def test_plot_scatter_array_like_sample(kind, close_figures):
    import pandas as pd

    sample = [[0.1, 0.2], [0.4, 0.9], [0.8, 0.5]]
    given = pd.DataFrame(sample) if kind == "dataframe" else sample
    fig, out = ClaytonCopula(2).plot_scatter(sample=given)
    assert isinstance(out, np.ndarray)
    assert_allclose(out, sample, rtol=1e-14)
    offsets = fig.axes[0].collections[0].get_offsets()
    assert_allclose(np.asarray(offsets), sample, rtol=1e-14)


@pytest.mark.thread_unsafe(reason="Uses matplotlib")
@pytest.mark.matplotlib
def test_plot_scatter_sample_columns(close_figures):
    # a sample with more than two columns plots the first two columns
    sample = [[0.1, 0.2, 0.3], [0.4, 0.9, 0.5]]
    fig, out = ClaytonCopula(2).plot_scatter(sample=sample)
    assert_allclose(out, sample, rtol=1e-14)
    offsets = fig.axes[0].collections[0].get_offsets()
    assert_allclose(np.asarray(offsets), [[0.1, 0.2], [0.4, 0.9]], rtol=1e-14)
    # fewer than two columns
    with pytest.raises(ValueError, match="at least two columns"):
        ClaytonCopula(2).plot_scatter(sample=[[0.1], [0.2]])
    with pytest.raises(ValueError, match="at least two columns"):
        ClaytonCopula(2).plot_scatter(sample=[0.1, 0.2, 0.3])


def test_frank_ppfcond_2g1_array_like_q():
    # R: cCopula(cbind(c(0.3, 0.6, 0.9), c(0.2, 0.7, 0.4)),
    #            copula = frankCopula(2), indices = 2)
    cdfc = [0.2527279078545598, 0.6710008892645624, 0.2247433134128149]
    u1 = np.array([[0.3], [0.6], [0.9]])
    copula = FrankCopula(theta=2)
    expected = [0.2, 0.7, 0.4]
    # q as list, as array, and the shape of u1 with the last dimension 1
    ppf_list = copula.ppfcond_2g1([[c] for c in cdfc], u1)
    ppf_arr = copula.ppfcond_2g1(np.array(cdfc)[:, None], u1)
    assert ppf_arr.shape == (3, 1)
    assert_allclose(ppf_arr[:, 0], expected, rtol=1e-11)
    assert_allclose(ppf_list[:, 0], expected, rtol=1e-11)
    # scalar q, one observation
    assert_allclose(
        copula.ppfcond_2g1(cdfc[0], [0.3]), 0.2, rtol=1e-11
    )


def test_gaussian_copula_dependence_tail():
    # Gaussian copula has zero tail dependence by construction,
    # Joe (2014) p. 182.
    copula = GaussianCopula(corr=0.9)
    assert copula.dependence_tail() == (0, 0)
    # the corr argument is documented as ignored
    assert copula.dependence_tail(corr=0.1) == (0, 0)


@pytest.mark.parametrize("corr,df", [(0.5, 4), (0.8, 2), (-0.3, 8), (0.0, 6)])
def test_student_t_copula_dependence_tail_formula(corr, df):
    # hand-computed closed form, Joe (2014) p. 182:
    # lambda = 2 * t_{df+1}(-sqrt((df+1)(1-rho)/(1+rho)))
    copula = StudentTCopula(corr=corr, df=df)
    lower, upper = copula.dependence_tail()

    t_stat = -np.sqrt((df + 1) * (1 - corr) / (1 + corr))
    expected = 2 * stats.t.cdf(t_stat, df + 1)
    assert_allclose(lower, expected, rtol=1e-12)
    # the bivariate t copula is exchangeable, so lower == upper
    assert_allclose(upper, expected, rtol=1e-12)


def test_student_t_copula_dependence_tail_limits():
    # as df -> infinity the t copula converges to the Gaussian copula,
    # whose tail dependence is exactly zero.
    copula = StudentTCopula(corr=0.5, df=10000)
    lower, upper = copula.dependence_tail()
    assert lower < 1e-3
    assert upper < 1e-3

    # tail dependence increases toward 1 as corr -> 1
    copula_high = StudentTCopula(corr=0.999, df=4)
    lower_high, upper_high = copula_high.dependence_tail()
    assert lower_high > 0.9


# Spearman's rho of the t copula, 12 E[F(X) F(Y)] - 3, by two dimensional
# numerical integration of the bivariate t density, scipy.integrate.dblquad
# with the substitution x = tan(a), y = tan(b), epsabs=epsrel=1e-10.
# corr, df, rho_s
spearman_t_ref = [
    (0.5, 4, 0.46902017002423646),
    (-0.3, 3, -0.2754816709875909),
    (0.8, 2, 0.7565275365769772),
    (0.99, 5, 0.9879896892299387),
    (0.9, 1, 0.8450153307170778),
    (-0.95, 30, -0.9447436138346554),
    (0.5, 300, 0.482419019666243),
    (0.2, 1.5, 0.17541950432390951),
]


@pytest.mark.parametrize("corr, df, expected", spearman_t_ref)
def test_student_t_copula_spearmans_rho_reference(corr, df, expected):
    # the numerical integration has an absolute error smaller than 1e-5, the
    # largest for df = 1 and corr close to one
    copula = StudentTCopula(corr=corr, df=df)
    rho_s = copula.spearmans_rho()
    assert_allclose(rho_s, expected, rtol=0, atol=1e-5)
    # explicit corr argument and 2 by 2 matrix
    assert_allclose(copula.spearmans_rho(corr), expected, rtol=0, atol=1e-5)
    mat = np.array([[1.0, corr], [corr, 1.0]])
    assert_allclose(copula.spearmans_rho(mat), expected, rtol=0, atol=1e-5)


@pytest.mark.parametrize("res", RESULTS_R["spearman_t"])
def test_student_t_copula_spearmans_rho_r(res):
    # cubature of the conditional t copula, cCopula of R copula
    copula = StudentTCopula(corr=res["corr"], df=res["df"])
    # documented accuracy, the error is largest for df = 1
    atol = 1e-5 if res["df"] < 2 else 1e-6
    assert_allclose(copula.spearmans_rho(), res["rho"], rtol=0, atol=atol)


def test_student_t_copula_spearmans_rho_not_gaussian():
    # the Gaussian formula 6 / pi * arcsin(corr / 2) = 0.48258 is not correct
    # for a small number of degrees of freedom
    copula = StudentTCopula(corr=0.5, df=4)
    gaussian = 6 * np.arcsin(0.5 / 2) / np.pi
    assert abs(copula.spearmans_rho() - gaussian) > 0.01


@pytest.mark.parametrize("corr", [-0.7, -0.2, 0.0, 0.4, 0.9])
def test_student_t_copula_spearmans_rho_gaussian_limit(corr):
    # Joe (2014) p. 182: rho_s = (6 / pi) * arcsin(rho / 2) for the Gaussian
    # copula, the limit of the t copula for large df. The difference to the
    # limit is of order 1 / df, 1e-8 for df = 1e8, the error of the numerical
    # integration is smaller than 1e-5.
    copula = StudentTCopula(corr=corr, df=1e8)
    expected = 6 * np.arcsin(corr / 2) / np.pi
    assert_allclose(copula.spearmans_rho(), expected, rtol=0, atol=1e-5)


def test_student_t_copula_spearmans_rho_symmetry_and_limits():
    # independence, perfect dependence and the sign
    copula = StudentTCopula(corr=0.0, df=3)
    assert_allclose(copula.spearmans_rho(), 0.0, rtol=0, atol=1e-12)
    # atol: exact zero up to rounding in the quadrature
    pos = StudentTCopula(corr=0.6, df=3).spearmans_rho()
    neg = StudentTCopula(corr=-0.6, df=3).spearmans_rho()
    assert_allclose(neg, -pos, rtol=0, atol=1e-12)
    # the copula cannot be created with a singular scatter matrix
    one = copula.spearmans_rho(1.0)
    assert_allclose(one, 1.0, rtol=1e-14)
    minus_one = copula.spearmans_rho(-1.0)
    assert_allclose(minus_one, -1.0, rtol=1e-14)


def test_student_t_copula_spearmans_rho_array_corr():
    copula = StudentTCopula(corr=0.5, df=4)
    corr = np.array([-0.3, 0.5, 0.8])
    rho_s = copula.spearmans_rho(corr)
    assert rho_s.shape == (3,)
    expected = [
        StudentTCopula(corr=c, df=4).spearmans_rho() for c in corr
    ]
    assert_allclose(rho_s, expected, rtol=1e-12)


def test_student_t_copula_spearmans_rho_simulated():
    # cross check the closed form against an independent, simulation-based
    # Spearman's rho.
    corr = 0.6
    copula = StudentTCopula(corr=corr, df=6)
    rng = np.random.default_rng(2024)
    sample = copula.rvs(nobs=4000, rng=rng)
    rho_hat = stats.spearmanr(sample[:, 0], sample[:, 1])[0]
    rho_exact = copula.spearmans_rho()
    assert_allclose(rho_hat, rho_exact, atol=0.05)


@pytest.mark.parametrize(
    "rng, expected_idx",
    [
        (np.random.RandomState(42), np.random.RandomState(42).randint(0, 30, size=12)),
        (np.random.default_rng(42), np.random.default_rng(42).integers(0, 30, size=12)),
        (42, np.random.default_rng(42).integers(0, 30, size=12)),
    ],
    ids=["random_state", "generator", "int"],
)
def test_rvs_kernel_rng_types(rng, expected_idx):
    # the bootstrap indices are the first draws of the random number generator
    sample = np.random.default_rng(0).uniform(0.05, 0.95, size=(30, 3))
    krvs, idx, xi = rvs_kernel(sample, size=12, bw=0.1, rng=rng, return_extras=True)
    assert_allclose(idx, expected_idx)
    assert_allclose(xi, sample[expected_idx])
    assert krvs.shape == (12, 3)
    assert np.all((krvs > 0) & (krvs < 1))
    # without extras
    res = rvs_kernel(sample, size=12, bw=0.1, rng=42)
    assert isinstance(res, np.ndarray)
    assert res.shape == (12, 3)


def test_rvs_kernel_custom_kernel():
    sample = np.random.default_rng(1).uniform(0.05, 0.95, size=(20, 3))
    calls = []

    def kernel(x, bw):
        calls.append((x.shape, bw))
        return x * bw

    krvs, idx, xi = rvs_kernel(
        sample, size=15, bw=0.5, k_func=kernel, rng=0, return_extras=True
    )
    # called once for each column with the observations drawn for that column
    assert calls == [((15,), 0.5)] * 3
    assert_allclose(krvs, 0.5 * sample[idx], rtol=1e-14)

    # the identity kernel returns the resampled observations
    krvs, idx, xi = rvs_kernel(
        sample, size=15, k_func=lambda x, bw: x, rng=np.random.RandomState(3),
        return_extras=True,
    )
    assert_allclose(krvs, xi, rtol=1e-14)


def test_rvs_kernel_default_kernel_distribution():
    # default kernel: Beta(x / bw, (1 - x) / bw + 1), here for x = 0.3 and
    # bw = 0.5 a Beta(0.6, 2.4) distribution
    x, bw = 0.3, 0.5
    sample = np.full((10, 2), x)
    krvs = rvs_kernel(sample, size=3000, bw=bw, rng=np.random.default_rng(2024))
    ref = stats.beta(x / bw, (1 - x) / bw + 1)
    # the threshold is small to make false failures unlikely
    assert stats.kstest(krvs[:, 0], ref.cdf).pvalue > 1e-4
    assert stats.kstest(krvs[:, 1], ref.cdf).pvalue > 1e-4
    # mean of the beta distribution is x / (1 + bw), the standard error is
    # 0.2 / sqrt(3000) = 0.004
    assert_allclose(krvs.mean(axis=0), x / (1 + bw), atol=0.02)


def test_rvs_kernel_empirical_beta_copula_r():
    # R copula: C.n with smoothing="beta". The draws are from the empirical beta
    # copula if the sample is ranks / n and the bandwidth is 1 / n
    n, size = 30, 100_000
    sample = stats.rankdata(_macro_growth()[:n, :2], axis=0) / n
    krvs = rvs_kernel(sample, size, bw=1 / n, rng=np.random.default_rng(1))
    x = np.array(RESULTS_R["empirical_beta"]["x"])
    cdf = np.array(RESULTS_R["empirical_beta"]["cdf"])
    freq = np.all(krvs[:, None] <= x, axis=-1).mean(0)
    # four standard errors of the simulated frequencies, at most 0.0063
    assert np.all(np.abs(freq - cdf) < 4 * np.sqrt(cdf * (1 - cdf) / size))


def test_rvs_kernel_small_bandwidth_stays_near_source():
    # for a very small bandwidth the Beta-kernel perturbation concentrates
    # tightly around the resampled source point: the mean of
    # Beta(x/bw, (1-x)/bw + 1) is x / (1 + bw) -> x as bw -> 0.
    rng = np.random.default_rng(0)
    sample = rng.uniform(0.05, 0.95, size=(50, 2))
    krvs, idx, xi = rvs_kernel(sample, size=500, bw=1e-4, rng=rng, return_extras=True)
    assert krvs.shape == (500, 2)
    assert_allclose(xi, sample[idx])
    assert_allclose(krvs, xi, atol=0.05)


def test_rvs_kernel_reproducible_with_rng():
    # rvs_kernel's docstring promises that passing `rng` fully determines
    # the output, matching every other ``rvs``-like function in this module.
    sample = np.random.default_rng(0).uniform(0.05, 0.95, size=(50, 2))
    r1 = rvs_kernel(sample, size=20, bw=0.5, rng=np.random.default_rng(123))
    r2 = rvs_kernel(sample, size=20, bw=0.5, rng=np.random.default_rng(123))
    assert_allclose(r1, r2)


def test_rvs_kernel_preserves_dependence():
    # a beta-kernel bootstrap (small bandwidth) of a sample drawn from a
    # copula with known Kendall's tau should approximately reproduce that
    # same tau, and its margins should stay close to Uniform(0, 1).
    rng = np.random.default_rng(20240815)
    corr = 0.6
    copula = GaussianCopula(corr=corr)
    sample = copula.rvs(nobs=3000, rng=rng)

    krvs = rvs_kernel(sample, size=5000, bw=0.001, rng=rng)
    assert krvs.shape == (5000, 2)
    assert np.all((krvs >= 0) & (krvs <= 1))

    tau_hat = stats.kendalltau(krvs[:, 0], krvs[:, 1])[0]
    tau_exact = copula.tau()
    assert_allclose(tau_hat, tau_exact, atol=0.05)
    assert_allclose(krvs.mean(axis=0), 0.5, atol=0.05)


def test_tau_simulated_deprecated_random_state():
    # random_state was renamed to rng in 0.15 without keeping the old keyword
    copula = ClaytonCopula(theta=2.0)
    with pytest.warns(FutureWarning, match="random_state"):
        tau = copula.tau_simulated(nobs=200, random_state=np.random.default_rng(3))
    desired = copula.tau_simulated(nobs=200, rng=np.random.default_rng(3))
    assert_allclose(tau, desired)


@pytest.mark.thread_unsafe(reason="Uses matplotlib")
@pytest.mark.matplotlib
def test_plot_scatter_deprecated_random_state(close_figures):
    copula = GaussianCopula(corr=0.5)
    with pytest.warns(FutureWarning, match="random_state"):
        _, sample = copula.plot_scatter(nobs=100, random_state=np.random.default_rng(3))
    _, desired = copula.plot_scatter(nobs=100, rng=np.random.default_rng(3))
    assert_allclose(sample, desired)


@pytest.mark.parametrize(
    "cop, args",
    [
        (ClaytonCopula(-0.5), ()),
        (ClaytonCopula(), (-0.8,)),
        (FrankCopula(-4.0), ()),
        (FrankCopula(), (-20.0,)),
    ],
    ids=["clayton", "clayton-args", "frank", "frank-args"],
)
def test_rvs_negative_theta(cop, args):
    nobs = 20000
    u = cop.rvs(nobs, args=args, rng=4859)
    assert u.shape == (nobs, 2)
    for i in range(2):
        assert stats.kstest(u[:, i], "uniform").pvalue > 1e-3
    theta = args[0] if args else cop.theta
    # atol: about four standard errors
    tau = stats.kendalltau(u[:, 0], u[:, 1])[0]
    assert_allclose(tau, cop.tau(theta), rtol=0, atol=0.02)
    points = np.array([[0.3, 0.3], [0.6, 0.6], [0.3, 0.8], [0.8, 0.3]])
    freq = [(u <= point).all(1).mean() for point in points]
    assert_allclose(freq, cop.cdf(points, args=args), rtol=0, atol=0.015)


# Reference values were computed independently of this implementation by
# numerically inverting tau(theta) = 1 + 4 * (D_1(theta) - 1) / theta,
# where D_1 is the first Debye function, evaluated by direct quadrature
# of its defining integral (scipy.integrate.quad) and solved with
# brentq. They agree with the values below to the digits shown.
@pytest.mark.parametrize(
    "tau, theta",
    [
        (0.0, 0.0),
        (0.1, 0.907367545785612),
        (0.5, 5.73628270702002),
        (0.9, 38.2812099524641),
        (0.99, 398.348245198337),
        # Regression: previous least_squares bounds capped |theta|
        # near log(float max) ~= 709, returning 709.78 here.
        (0.999, 3998.35438892416),
        (0.9999, 39998.3549982753),
        (-0.5, -5.73628270702002),
        (-0.9999, -39998.3549982753),
    ],
)
def test_frank_theta_from_tau(tau, theta):
    copula = FrankCopula()
    result = copula.theta_from_tau(tau)
    # atol only matters for the tau == 0 case, where rtol * theta is 0;
    # for every nonzero case rtol=1e-10 is the binding tolerance.
    assert_allclose(result, theta, rtol=1e-10, atol=1e-12)
    if tau != 0:
        assert_allclose(copula.tau(theta=result), tau, rtol=0, atol=1e-12)


def test_frank_theta_from_tau_roundtrip():
    copula = FrankCopula()
    for theta in [1e-6, 0.01, 0.5, 1.0, 2.0, 10.0, 100.0, 1e4, -3.0]:
        tau = copula.tau(theta=theta)
        assert_allclose(copula.theta_from_tau(tau), theta, rtol=1e-10)


@pytest.mark.parametrize("tau", [1.5, -2.0])
def test_frank_theta_from_tau_invalid(tau):
    with pytest.raises(ValueError, match="tau must be in"):
        FrankCopula().theta_from_tau(tau)


@pytest.mark.parametrize("tau, theta", [(1.0, np.inf), (-1.0, -np.inf)])
def test_frank_theta_from_tau_perfect_dependence(tau, theta):
    # Perfectly dependent data gives tau == +-1 in fit_corr_param; the
    # theta -> +-inf limit keeps that path working.
    assert FrankCopula().theta_from_tau(tau) == theta


def test_frank_theta_from_tau_zero_is_nonzero():
    # theta == 0 is rejected by FrankCopula, so tau == 0 must map to a
    # nonzero theta at the independence limit; otherwise
    # fit_corr_param on data with sample tau exactly 0 gives a copula
    # with a NaN cdf.
    theta = FrankCopula().theta_from_tau(0.0)
    assert theta != 0.0
    assert abs(theta) < 1e-12
    copula = FrankCopula(theta=theta)
    assert np.isfinite(copula.cdf([0.3, 0.7]))


@pytest.mark.parametrize("tau", [np.nan, np.inf, -np.inf])
def test_frank_theta_from_tau_not_finite(tau):
    with pytest.raises(ValueError, match="not finite"):
        FrankCopula().theta_from_tau(tau)
