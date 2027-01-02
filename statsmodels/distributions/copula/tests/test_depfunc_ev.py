"""Tests for Pickands dependence functions and extreme value copulas

The dependence functions are checked against

- the defining properties A(0) = A(1) = 1, max(t, 1 - t) <= A(t) <= 1 and
  convexity,
- reference values of the R package copula (``A`` and ``dAdu``, ``pCopula``
  and ``dCopula`` of the Gumbel, Galambos, Husler-Reiss, t-EV and Tawn
  copulas), see the comments at ``R_CASES``,
- reference values of the R package evd for the bilogistic function,
- closed forms for special cases,
- finite difference derivatives of the dependence function.

The extreme value copula ``C(u, v) = exp(log(uv) A(log(u) / log(uv)))`` is
checked against the reference values, the Frechet bounds, the margins, and
the pdf against the mixed derivative of the cdf.
"""

import numpy as np
from numpy.testing import assert_allclose
import pandas as pd
import pytest

import statsmodels.distributions.copula.depfunc_ev as dep
from statsmodels.distributions.copula.extreme_value import (
    ExtremeValueCopula,
    copula_bv_ev,
)

# t values of the reference values
W = np.array([0.1, 0.25, 0.5, 0.75, 0.9])
# points for the copula cdf and pdf of the reference values
U = np.array([[0.3, 0.6], [0.5, 0.9], [0.8, 0.2], [0.6, 0.7]])

# Reference values from R 4.6.2, package copula 1.1.7
# library(copula)
# w <- c(0.1, 0.25, 0.5, 0.75, 0.9)
# u <- cbind(c(0.3, 0.5, 0.8, 0.6), c(0.6, 0.9, 0.2, 0.7))
# for each cop: A(cop, w), copula:::dAdu(cop, w)  (columns der1, der2),
# pCopula(u, cop), dCopula(u, cop)
# The parameters of R's galambosCopula and huslerReissCopula are the inverse
# of the parameters theta and lamda used here, gumbelCopula(theta) has
# theta = 1 / theta here and tawnCopula(alpha) is AsymMixed(alpha, k=0).
# The R columns of dA and d2A are derivatives with respect to w, the
# argument t of the dependence function.
# (name, dependence function, args, A, dA, d2A, cdf, pdf)
R_CASES = [
    # gumbelCopula(2)
    (
        "gumbel-2",
        dep.transform_tawn,
        (1, 1, 0.5),
        [
            0.9055385138137417,
            0.7905694150420949,
            0.7071067811865476,
            0.7905694150420949,
            0.9055385138137417,
        ],
        [
            -0.8834522085987724,
            -0.6324555320336759,
            0,
            0.6324555320336759,
            0.8834522085987724,
        ],
        [
            1.346725927742031,
            2.023857702507763,
            2.82842712474619,
            2.023857702507763,
            1.346725927742031,
        ],
        [
            0.2703985494048813,
            0.4960348880595387,
            0.1969444918632628,
            0.5363197509378738,
        ],
        [0.9531214979609351, 0.3973548776136501, 0.2704940284252214, 1.56145340168231],
    ),
    # gumbelCopula(1.25)
    (
        "gumbel-1.25",
        dep.transform_tawn,
        (1, 1, 0.8),
        [
            0.9458990704948398,
            0.8984612521515843,
            0.8705505632961241,
            0.8984612521515843,
            0.9458990704948398,
        ],
        [
            -0.4174265076265759,
            -0.2295614475016099,
            0,
            0.2295614475016099,
            0.4174265076265759,
        ],
        [
            1.653830239529084,
            1.030243840065769,
            0.8705505632961241,
            1.030243840065769,
            1.653830239529085,
        ],
        [
            0.2178810915778104,
            0.4745940800973666,
            0.1795184624808845,
            0.4685123650638214,
        ],
        [1.010836718605198, 0.8480959163960362, 0.7592363867173977, 1.112966776030526],
    ),
    # galambosCopula(2)
    (
        "galambos-2",
        dep.transform_joe,
        (1, 1, 0.5),
        [
            0.900611626532638,
            0.7628291754873715,
            0.6464466094067263,
            0.7628291754873715,
            0.9006116265326382,
        ],
        [
            -0.9804164753961988,
            -0.8221921916437785,
            0,
            0.8221921916437785,
            0.9804164753961987,
        ],
        [
            0.4434341469394454,
            1.821471932256983,
            4.242640687119286,
            1.821471932256983,
            0.4434341469394525,
        ],
        [
            0.2880709180231859,
            0.4994021176331624,
            0.1995775856013547,
            0.5626720020273802,
        ],
        [
            0.8055046225820199,
            0.1420722073516194,
            0.07764799481865955,
            1.909769846883101,
        ],
    ),
    # galambosCopula(0.8)
    (
        "galambos-0.8",
        dep.transform_joe,
        (1, 1, 1.25),
        [
            0.9180323274788733,
            0.8380425272203775,
            0.7897758961865713,
            0.8380425272203775,
            0.9180323274788733,
        ],
        [
            -0.6857336797716868,
            -0.3943920259776096,
            0,
            0.3943920259776096,
            0.6857336797716868,
        ],
        [
            2.28488447923506,
            1.71914109016016,
            1.513613547456686,
            1.71914109016016,
            2.28488447923506,
        ],
        [0.2446299478441697, 0.4884756557161245, 0.1909031921742683, 0.501412451012423],
        [1.018393481510054, 0.7110066102401273, 0.551905157770436, 1.239671067290534],
    ),
    # huslerReissCopula(2)
    (
        "hr-2",
        dep.transform_hr,
        (0.5,),
        [
            0.9013363060994689,
            0.7774638908611127,
            0.691462461274013,
            0.7774638908611127,
            0.9013363060994689,
        ],
        [
            -0.9516768899755919,
            -0.6703308815162023,
            0,
            0.6703308815162022,
            0.9516768899755917,
        ],
        [
            1.166586494128992,
            2.371568704324983,
            2.816522614114396,
            2.371568704324982,
            1.166586494128993,
        ],
        [
            0.2772230145792617,
            0.4985877357741983,
            0.1990180176414976,
            0.5436432047750832,
        ],
        [0.985367492596664, 0.3361692960658584, 0.1902505109581548, 1.58015981258906],
    ),
    # huslerReissCopula(0.7)
    (
        "hr-0.7",
        dep.transform_hr,
        (1 / 0.7,),
        [
            0.9619327078051081,
            0.9367606551064805,
            0.9234362744901653,
            0.9367606551064805,
            0.9619327078051081,
        ],
        [
            -0.2407848167014785,
            -0.1133201799429645,
            0,
            0.1133201799429645,
            0.2407848167014784,
        ],
        [
            1.386866792366766,
            0.5757223334708599,
            0.4026340156968311,
            0.57572233347086,
            1.386866792366766,
        ],
        [0.2022747635091721, 0.466508073327877, 0.1731187318505049, 0.4482207886233623],
        [1.006084355255986, 0.9481877969264326, 0.8899291225141645, 1.03132948035504],
    ),
    # tawnCopula(0.5)
    (
        "mixed-0.5",
        dep.transform_tawn2,
        (0.5, 0.0),
        [0.955, 0.90625, 0.875, 0.90625, 0.955],
        [-0.4, -0.25, 0, 0.25, 0.4],
        [1, 1, 1, 1, 1],
        [
            0.2153541961981241,
            0.4710559375992081,
            0.1764716249175954,
            0.4665047968689774,
        ],
        [1.007448405336952, 0.7968749582053618, 0.7369352005360461, 1.150539237113944],
    ),
    # tawnCopula(0.3)
    (
        "mixed-0.3",
        dep.transform_tawn2,
        (0.3, 0.0),
        [0.973, 0.94375, 0.925, 0.94375, 0.973],
        [-0.24, -0.15, 0, 0.15, 0.24],
        [0.6, 0.6, 0.6, 0.6, 0.6],
        [0.2004476666436354, 0.4625178465636512, 0.1696887005146602, 0.447314920306804],
        [1.005144915926557, 0.8797767125443675, 0.8486601209247961, 1.08419534781831],
    ),
    # tevCopula(0.8, df=4, df.fixed=TRUE)
    (
        "tev-0.8-4",
        dep.transform_tev,
        (0.8, 4),
        [
            0.9142217382395926,
            0.8186883252134104,
            0.7552051277177864,
            0.8186883252134104,
            0.9142217382395926,
        ],
        [
            -0.7688753269692774,
            -0.5003412696737944,
            0,
            0.5003412696737946,
            0.7688753269692774,
        ],
        [
            1.711889885767111,
            1.885556480134268,
            2.062648062470964,
            1.885556480134267,
            1.71188988576711,
        ],
        [
            0.2549873179982443,
            0.4911039761533587,
            0.1929230956679137,
            0.5157209476159769,
        ],
        [0.9994083203537778, 0.5628248621853025, 0.4254951735448057, 1.373721746751059],
    ),
    # tevCopula(0.3, df=1.5, df.fixed=TRUE)
    (
        "tev-0.3-1.5",
        dep.transform_tev,
        (0.3, 1.5),
        [
            0.9405476637125207,
            0.8733794751260003,
            0.8276519488584442,
            0.8733794751260003,
            0.9405476637125207,
        ],
        [
            -0.5352545726154284,
            -0.356253494987739,
            0,
            0.356253494987739,
            0.5352545726154285,
        ],
        [
            1.130415887517002,
            1.284950168849331,
            1.504961689841639,
            1.284950168849332,
            1.130415887517004,
        ],
        [0.2296997462883972, 0.478144542527847, 0.182177690882153, 0.4852349290256705],
        [0.9965300466648049, 0.6907876699514158, 0.6182625357827732, 1.24959806411467],
    ),
]
R_IDS = [c[0] for c in R_CASES]

# The dependence function of the t-EV copula has no closed form derivative,
# the base class derivative does not work with parameters, see
# wip-distributions-ev-deriv-args
NO_DERIV = (dep.TEV,)

# (dependence function, args), parameters inside the restrictions
ev_cases = [
    pytest.param(dep.transform_tawn, (0.5, 0.75, 0.25), id="alog-asym"),
    pytest.param(dep.transform_tawn, (0.3, 0.9, 0.7), id="alog-asym2"),
    pytest.param(dep.transform_tawn, (1.0, 1.0, 0.5), id="alog-gumbel"),
    pytest.param(dep.transform_joe, (0.5, 0.75, 4.0), id="aneglog-asym"),
    pytest.param(dep.transform_joe, (0.8, 0.4, 0.6), id="aneglog-asym2"),
    pytest.param(dep.transform_joe, (1.0, 1.0, 2.0), id="aneglog-galambos"),
    pytest.param(dep.transform_tawn2, (0.5, 0.25), id="mixed"),
    pytest.param(dep.transform_tawn2, (0.6, -0.1), id="mixed-negative-k"),
    pytest.param(dep.transform_tawn2, (0.5, 0.0), id="mixed-symmetric"),
    pytest.param(dep.transform_hr, (0.5,), id="hr-0.5"),
    pytest.param(dep.transform_hr, (2.0,), id="hr-2"),
    pytest.param(dep.transform_tev, (0.8, 4), id="tev-0.8-4"),
    pytest.param(dep.transform_tev, (0.3, 1.5), id="tev-0.3-1.5"),
    pytest.param(dep.transform_bilogistic, (0.5, 0.5), id="bilogistic-0.5"),
    pytest.param(dep.transform_bilogistic, (0.3, 0.7), id="bilogistic-0.3-0.7"),
    pytest.param(dep.transform_bilogistic, (-1.0, -1.0), id="bilogistic-neg"),
    pytest.param(dep.transform_bilogistic, (-0.5, -2.0), id="bilogistic-neg2"),
]

T_GRID = np.array([0.001, 0.05, 0.2, 0.35, 0.5, 0.65, 0.8, 0.95, 0.999])


class TestDependenceFunctions:
    @pytest.mark.parametrize("case", R_CASES, ids=R_IDS)
    def test_reference(self, case):
        _, tr, args, a_ref, da_ref, d2a_ref, _, _ = case
        assert_allclose(tr(W, *args), a_ref, rtol=1e-12)
        assert_allclose(tr.evaluate(W, *args), a_ref, rtol=1e-12)
        if isinstance(tr, NO_DERIV):
            # the derivative of the t-EV function is not available
            d2 = tr.deriv2(W, *args)
            # numerical second derivative (statsmodels.tools.numdiff.approx_hess)
            assert_allclose(d2, d2a_ref, rtol=1e-6)
            return
        # atol: the reference derivative is zero at the symmetric point t = 0.5
        # up to rounding errors of 1e-16
        assert_allclose(tr.deriv(W, *args), da_ref, rtol=1e-10, atol=1e-12)
        assert_allclose(tr.deriv2(W, *args), d2a_ref, rtol=1e-10)

    @pytest.mark.parametrize("tr, args", [c.values for c in ev_cases])
    def test_pickands_properties(self, tr, args):
        a = tr(T_GRID, *args)
        # bounds of the dependence function, tolerance is rounding error
        assert np.all(a >= np.maximum(T_GRID, 1 - T_GRID) - 1e-12)
        assert np.all(a <= 1 + 1e-12)
        # A(t) is 1 up to t at the boundary since 1 - t <= A(t) <= 1
        assert_allclose(a[[0, -1]], 1, atol=1.1e-3)
        # convexity: second differences on an equally spaced grid, tolerance
        # for rounding error
        assert np.all(np.diff(tr(np.linspace(0.05, 0.95, 19), *args), 2) >= -1e-12)

    @pytest.mark.parametrize(
        "tr, args",
        [
            (dep.transform_tawn, (1.0, 1.0, 0.5)),
            (dep.transform_tawn, (0.7, 0.7, 0.3)),
            (dep.transform_joe, (1.0, 1.0, 2.0)),
            (dep.transform_joe, (0.6, 0.6, 0.5)),
            (dep.transform_tawn2, (0.5, 0.0)),
            (dep.transform_hr, (0.5,)),
            (dep.transform_tev, (0.8, 4)),
            (dep.transform_bilogistic, (0.4, 0.4)),
        ],
    )
    def test_symmetric(self, tr, args):
        # A(t) = A(1 - t) for the symmetric special cases
        t = np.linspace(0.05, 0.95, 19)
        a = tr(t, *args)
        assert_allclose(a, a[::-1], rtol=1e-8)

    @pytest.mark.parametrize("tr, args", [c.values for c in ev_cases])
    def test_endpoints(self, tr, args):
        # A(0) = A(1) = 1 with t slightly inside (0, 1), A(t) >= 1 - t
        # and A <= 1 gives a tolerance of the step; the exact boundary of
        # some functions is not defined (log(0), division by zero).
        eps = 1e-9
        t = np.array([eps, 1 - eps])
        assert_allclose(tr(t, *args), 1, atol=2 * eps)

    @pytest.mark.parametrize("tr, args", [c.values for c in ev_cases])
    def test_deriv_finite_difference(self, tr, args):
        # central difference of A with step h: error h**2 / 6 * A''' of
        # order 1e-12 and rounding error eps / h of order 1e-10
        h = 1e-6
        t = T_GRID[1:-1]
        d1_fd = (tr(t + h, *args) - tr(t - h, *args)) / (2 * h)
        # central difference of the first derivative for the second derivative:
        # same orders (error h**2 A'''' / 6, rounding eps / h * A')
        h2 = 1e-5
        if not isinstance(tr, NO_DERIV):
            assert_allclose(tr.deriv(t, *args), d1_fd, rtol=1e-6, atol=1e-8)
            d2_fd = (tr.deriv(t + h2, *args) - tr.deriv(t - h2, *args)) / (2 * h2)
        else:
            # second difference of the function, step 1e-3: error of order
            # 1e-7 * A''''
            h2 = 1e-3
            d2_fd = (tr(t + h2, *args) - 2 * tr(t, *args) + tr(t - h2, *args)) / h2**2
        # second derivative: convex, so positive
        d2 = tr.deriv2(t, *args)
        assert np.all(d2 > 0)
        rtol = 1e-4 if isinstance(tr, NO_DERIV) else 1e-6
        assert_allclose(d2, d2_fd, rtol=rtol)

    @pytest.mark.parametrize("tr, args", [c.values for c in ev_cases])
    def test_deriv_scalar(self, tr, args):
        # scalar input
        if isinstance(tr, NO_DERIV):
            pytest.skip("no first derivative")
        t = 0.3
        assert_allclose(
            tr.deriv(t, *args), tr.deriv(np.array([t]), *args)[0], rtol=1e-13
        )
        assert_allclose(
            tr.deriv2(t, *args), tr.deriv2(np.array([t]), *args)[0], rtol=1e-13
        )

    def test_base_class(self):
        # numerical derivatives of a dependence function without parameters,
        # A(t) = 1 - t (1 - t) / 2
        class Quadratic(dep.PickandDependence):
            k_args = 0

            def evaluate(self, t):
                return 1 - t * (1 - t) / 2

        tr = Quadratic()
        t = T_GRID
        assert_allclose(tr(t), 1 - t * (1 - t) / 2, rtol=1e-14)
        # complex step derivative, exact up to rounding
        assert_allclose(tr.deriv(t), t - 0.5, rtol=1e-12, atol=1e-15)
        # second derivative with numerical Hessian: the finite difference
        # error is of order 1e-7 of the second derivative
        assert_allclose(tr.deriv2(t), 1, rtol=1e-5)
        assert_allclose(tr.deriv2(0.3), 1, rtol=1e-5)
        # the base class has no dependence function
        with pytest.raises(NotImplementedError):
            dep.PickandDependence().evaluate(t)
        with pytest.raises(NotImplementedError):
            dep.PickandDependence()(t)

    def test_symmetric_mixed(self):
        # symmetric mixed model, k=0: 1 - theta t (1 - t)
        theta = 0.4
        t = T_GRID
        assert_allclose(
            dep.transform_tawn2(t, theta, 0.0), 1 - theta * t * (1 - t), rtol=1e-14
        )
        assert_allclose(
            dep.transform_tawn2.deriv(t, theta, 0.0), -theta * (1 - 2 * t), rtol=1e-13
        )
        assert_allclose(
            dep.transform_tawn2.deriv2(t, theta, 0.0), 2 * theta, rtol=1e-14
        )
        # the cubic with k, hand calculation at t = 0.5, theta = 0.5, k = 0.25
        # 1 - 0.75 / 2 + 0.5 / 4 + 0.25 / 8 = 0.78125
        assert_allclose(dep.transform_tawn2(0.5, 0.5, 0.25), 0.78125, rtol=1e-14)

    def test_independence(self):
        # theta = 1 of the logistic models and a=1 gives independence A = 1
        t = T_GRID
        assert_allclose(dep.transform_tawn(t, 1, 1, 1), 1, rtol=1e-14)
        assert_allclose(dep.transform_tawn2(t, 0.0, 0.0), 1, rtol=1e-14)
        # hr with lamda -> infinity is independence, lamda -> 0 is complete dependence
        assert_allclose(dep.transform_hr(t, 20.0), 1, atol=1e-2)

    def test_bilogistic_hand(self):
        # beta = delta = 0.5 and t = 0.5: the integrand is
        # max(w**-0.5, (1 - w)**-0.5) / 4, equal to w**-0.5 / 4 for w < 0.5
        # and symmetric around 0.5, so that
        # A = 2 * int_0^0.5 w**-0.5 / 4 dw = sqrt(0.5)
        assert_allclose(
            dep.transform_bilogistic(0.5, 0.5, 0.5), np.sqrt(0.5), rtol=1e-10
        )


# Reference values from R 4.3.3, package evd 2.3-6.1
# library(evd)
# w <- c(0.1, 0.25, 0.5, 0.75, 0.9)
# u <- cbind(c(0.3, 0.5, 0.8, 0.6), c(0.6, 0.9, 0.2, 0.7))
# q <- -log(-log(u))   # standard Gumbel margins
# g <- function(x) exp(-x - exp(-x))
# abvevd(w, alpha=alpha, beta=beta, model=model)
# pbvevd(q, alpha=alpha, beta=beta, model=model)
# dbvevd(q, alpha=alpha, beta=beta, model=model) / (g(q[, 1]) * g(q[, 2]))
# alpha and beta of evd are abs(delta) and abs(beta) here, the model is
# "bilog" for positive and "negbilog" for negative parameters.
# (args, A, cdf, pdf)
EVD_BILOGISTIC = [
    (
        (0.5, 0.9),
        [
            0.9589354651124840,
            0.9163074450332633,
            0.8745817006325953,
            0.8780741709743700,
            0.9248648319443951,
        ],
        [
            0.2240580125834816,
            0.4835652144397581,
            0.1747832401343981,
            0.4704523143955329,
        ],
        [
            1.094999871619034,
            1.048784148487764,
            0.775976303227057,
            1.110147804025407,
        ],
    ),
    (
        (0.3, 0.7),
        [
            0.9189701981340510,
            0.8257036922917169,
            0.7387617879366681,
            0.7828033496349875,
            0.9012743388769133,
        ],
        [
            0.2717187351448259,
            0.4986290452649928,
            0.1909072436269122,
            0.5286124225293541,
        ],
        [
            1.2591440723620522,
            0.3885167498793256,
            0.4444569729689501,
            1.5621946014353600,
        ],
    ),
    (
        (-0.5, -2.0),
        [
            0.9043317452984204,
            0.8050260162812976,
            0.7664229216767794,
            0.8370269533376967,
            0.9215303302954370,
        ],
        [
            0.2465057914473825,
            0.4871103871307590,
            0.1971898729107978,
            0.5078598334101584,
        ],
        [
            0.9189218739428389,
            0.6195105651324582,
            0.3999065431763796,
            1.1844753149666940,
        ],
    ),
]


@pytest.mark.parametrize("args, a_ref, cdf_ref, pdf_ref", EVD_BILOGISTIC)
def test_bilogistic_evd(args, a_ref, cdf_ref, pdf_ref):
    assert_allclose(dep.transform_bilogistic(W, *args), a_ref, rtol=1e-13)
    cop = ExtremeValueCopula(dep.transform_bilogistic)
    assert_allclose(cop.cdf(U, args), cdf_ref, rtol=1e-13)
    assert_allclose(copula_bv_ev(U.T, dep.transform_bilogistic, args), cdf_ref)
    # the density of evd is less accurate, about 8 digits
    assert_allclose(cop.pdf(U, args), pdf_ref, rtol=1e-7)
    assert_allclose(cop.logpdf(U, args), np.log(pdf_ref), rtol=1e-7, atol=1e-7)


@pytest.mark.parametrize(
    "args", [(0.3, 0.7), (0.01, 0.99), (0.999, 0.999), (-0.01, -50.0), (-20.0, -0.01)]
)
def test_bilogistic_limits(args):
    # A is 1 and its slope is -1 and 1 at t = 0 and t = 1
    t = np.array([0.0, 1.0])
    tr = dep.transform_bilogistic
    assert_allclose(tr(t, *args), 1, rtol=1e-14)
    assert_allclose(tr.deriv(t, *args), [-1, 1], rtol=1e-14)
    # bounds and symmetry A(t; beta, delta) = A(1 - t; delta, beta)
    t = np.array([1e-10, 1e-3, 0.2, 0.5, 0.875, 1 - 1e-3])
    a = tr(t, *args)
    assert np.all(a >= np.maximum(t, 1 - t) - 1e-15)
    assert np.all(a <= 1)
    assert_allclose(tr(1 - t, *args[::-1]), a, rtol=1e-13)


class TestExtremeValueCopula:
    @pytest.mark.parametrize("case", R_CASES, ids=R_IDS)
    def test_reference(self, case):
        _, tr, args, _, _, _, cdf_ref, pdf_ref = case
        cop = ExtremeValueCopula(tr)
        assert_allclose(cop.cdf(U, args), cdf_ref, rtol=1e-12)
        assert_allclose(copula_bv_ev(U.T, tr, args), cdf_ref, rtol=1e-12)
        if isinstance(tr, NO_DERIV):
            return
        assert_allclose(cop.pdf(U, args), pdf_ref, rtol=1e-9)
        assert_allclose(cop.logpdf(U, args), np.log(pdf_ref), rtol=1e-9)

    @pytest.mark.parametrize("tr, args", [c.values for c in ev_cases])
    def test_cdf_properties(self, tr, args):
        cop = ExtremeValueCopula(tr)
        u = np.array([[0.1, 0.3], [0.5, 0.5], [0.9, 0.2], [0.7, 0.95], [0.25, 0.8]])
        c = cop.cdf(u, args)
        uu, vv = u.T
        # Frechet bounds and positive quadrant dependence of EV copulas,
        # rounding errors
        assert np.all(c <= np.minimum(uu, vv) + 1e-12)
        assert np.all(c >= np.maximum(uu + vv - 1, 0) - 1e-12)
        assert np.all(c >= uu * vv - 1e-12)
        # same as the formula written out
        t = np.log(uu) / np.log(uu * vv)
        assert_allclose(c, np.exp(np.log(uu * vv) * tr(t, *args)), rtol=1e-14)
        # symmetric in the arguments if the dependence function is
        # symmetric in t and 1 - t
        # margins: C(u, 1 - eps) is between u - eps and u
        eps = 1e-10
        ones = np.full(5, 1 - eps)
        assert_allclose(cop.cdf(np.column_stack([uu, ones]), args), uu, atol=2 * eps)
        assert_allclose(cop.cdf(np.column_stack([ones, vv]), args), vv, atol=2 * eps)

    @pytest.mark.parametrize("tr, args", [c.values for c in ev_cases])
    def test_pdf_mixed_derivative(self, tr, args):
        if isinstance(tr, NO_DERIV):
            pytest.skip("no first derivative")
        cop = ExtremeValueCopula(tr)
        u = np.array([[0.1, 0.3], [0.5, 0.5], [0.9, 0.2], [0.7, 0.85], [0.25, 0.8]])
        uu, vv = u.T
        # mixed second central difference of the cdf, error of order h**2
        # (1e-8 times a derivative of the cdf) and rounding error eps / h**2
        # of order 1e-8 for h = 1e-4
        h = 1e-4

        def cdf(x, y):
            return cop.cdf(np.column_stack([x, y]), args)

        mixed = (
            cdf(uu + h, vv + h)
            - cdf(uu + h, vv - h)
            - cdf(uu - h, vv + h)
            + cdf(uu - h, vv - h)
        ) / (4 * h * h)
        pdf = cop.pdf(u, args)
        assert_allclose(pdf, mixed, rtol=1e-4)
        assert_allclose(cop.logpdf(u, args), np.log(mixed), rtol=1e-4)

    @pytest.mark.parametrize(
        "tr, args",
        [
            (dep.transform_hr, (1.0,)),
            (dep.transform_tawn, (0.5, 0.75, 0.25)),
            (dep.transform_joe, (0.5, 0.75, 4.0)),
            (dep.transform_tawn2, (0.5, 0.25)),
        ],
    )
    def test_pdf_integral(self, tr, args):
        # the integral of the pdf over a rectangle is the probability of the
        # rectangle from the cdf. Tensor Gauss-Legendre rule with 20 points
        # per dimension, the pdf is smooth away from the boundary.
        cop = ExtremeValueCopula(tr)
        (u0, u1), (v0, v1) = (0.3, 0.6), (0.4, 0.8)
        x, wgt = np.polynomial.legendre.leggauss(20)
        xu = (u1 - u0) / 2 * x + (u1 + u0) / 2
        xv = (v1 - v0) / 2 * x + (v1 + v0) / 2
        uu, vv = np.meshgrid(xu, xv, indexing="ij")
        pts = np.column_stack([uu.ravel(), vv.ravel()])
        w2 = np.outer(wgt, wgt).ravel() * (u1 - u0) * (v1 - v0) / 4
        val = np.sum(w2 * cop.pdf(pts, args))
        prob = (
            cop.cdf([u1, v1], args)
            - cop.cdf([u0, v1], args)
            - cop.cdf([u1, v0], args)
            + cop.cdf([u0, v0], args)
        )
        assert_allclose(val, prob, rtol=1e-10)

    def test_args_handling(self):
        tr = dep.transform_hr
        u = U
        c1 = ExtremeValueCopula(tr)
        c2 = ExtremeValueCopula(tr, args=(0.5,))
        ref = c1.cdf(u, args=(0.5,))
        pdf_ref = c1.pdf(u, args=(0.5,))
        assert c1.k_args == 1
        # stored args used if args are not given
        assert_allclose(c2.cdf(u), ref, rtol=1e-14)
        assert_allclose(c2.pdf(u), pdf_ref, rtol=1e-14)
        assert_allclose(c2.logpdf(u), np.log(pdf_ref), rtol=1e-14)
        # args given override stored args
        other = c1.cdf(u, args=(2.0,))
        assert_allclose(c2.cdf(u, args=(2.0,)), other, rtol=1e-14)
        assert np.max(np.abs(other - ref)) > 1e-3
        # empty args, None and empty array use the stored args
        for empty in [(), None, np.array([])]:
            assert_allclose(c2.cdf(u, args=empty), ref, rtol=1e-14)
        # numpy array and scalar args
        assert_allclose(c1.cdf(u, args=np.array([0.5])), ref, rtol=1e-14)
        assert_allclose(c1.cdf(u, args=0.5), ref, rtol=1e-14)
        assert_allclose(c1.pdf(u, args=0.5), pdf_ref, rtol=1e-14)

    @pytest.mark.parametrize("k_dim", [1, 3])
    def test_k_dim(self, k_dim):
        with pytest.raises(ValueError, match="bivariate"):
            ExtremeValueCopula(dep.transform_hr, k_dim=k_dim)

    def test_input_forms(self):
        tr, args = dep.transform_hr, (0.5,)
        cop = ExtremeValueCopula(tr)
        ref = cop.cdf(U, args)
        pdf_ref = cop.pdf(U, args)
        assert ref.shape == (4,)
        for u in [U.tolist(), tuple(map(tuple, U)), pd.DataFrame(U)]:
            assert_allclose(cop.cdf(u, args), ref, rtol=1e-14)
            assert_allclose(cop.pdf(u, args), pdf_ref, rtol=1e-14)
        # single point
        assert np.shape(cop.cdf([0.3, 0.6], args)) == ()
        assert_allclose(cop.cdf([0.3, 0.6], args), ref[0], rtol=1e-14)
        assert_allclose(cop.pdf([0.3, 0.6], args), pdf_ref[0], rtol=1e-14)

    def test_not_implemented(self):
        cop = ExtremeValueCopula(dep.transform_hr, args=(0.5,))
        with pytest.raises(NotImplementedError):
            cop.conditional_2g1([0.3, 0.6])
        with pytest.raises(NotImplementedError):
            cop.fit_corr_param(U)
        with pytest.raises(NotImplementedError):
            cop.rvs(10)


@pytest.mark.parametrize("box", [np.array, pd.Series, list])
def test_tawn_integer_t(box):
    # integer t and integer a1, a2 give the float result
    res = dep.transform_tawn(box([0, 1]), 1, 1, 0.5)
    expected = dep.transform_tawn(np.array([0.0, 1.0]), 1.0, 1.0, 0.5)
    assert_allclose(res, expected, rtol=1e-14)
    assert_allclose(res, [1.0, 1.0], rtol=1e-14)


@pytest.mark.parametrize(
    "t",
    [
        None,
        np.array(["2020-01-01"], dtype="datetime64[D]"),
        np.array([1], dtype="timedelta64[ns]"),
    ],
    ids=["None", "datetime64", "timedelta64"],
)
def test_tawn_t_not_numbers(t):
    with pytest.raises(TypeError):
        dep.transform_tawn(t, 1, 1, 0.5)
