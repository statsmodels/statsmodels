import itertools
import warnings

import numpy as np
from numpy.testing import assert_allclose, assert_almost_equal
import pytest
from scipy import optimize, stats

from statsmodels.datasets import stackloss
from statsmodels.emplike.elregress import _pair_start, _subset_starts
from statsmodels.regression.linear_model import OLS
from statsmodels.tools import add_constant
from statsmodels.tools.sm_exceptions import ConvergenceWarning

from .results.el_results import RegressionResults


def el_llr(z):
    """
    -2 log empirical likelihood ratio that the columns of z have mean 0

    Written independently of statsmodels.emplike: maximizes the concave dual
    sum(log(1 + lam @ z_i)) by Newton steps that are halved until every
    1 + lam @ z_i stays positive (Owen, 2001, section 3.14).  Returns the
    statistic and the empirical likelihood weights.
    """
    nobs, k = z.shape
    lam = np.zeros(k)
    for _ in range(100):
        arg = 1 + z @ lam
        grad = z.T @ (1 / arg)
        step = np.linalg.solve((z.T / arg**2) @ z, grad)
        t = 1.0
        while np.any(1 + z @ (lam + t * step) <= 0):
            t /= 2
        lam = lam + t * step
        if np.max(np.abs(t * step)) <= 1e-15 * (1 + np.max(np.abs(lam))):
            break
    arg = 1 + z @ lam
    return 2 * np.sum(np.log(arg)), 1 / (nobs * arg)


class GenRes:
    """
    Loads data and creates class instance ot be tested
    """
    @classmethod
    def setup_class(cls):
        data = stackloss.load()
        data.exog = add_constant(data.exog)
        cls.res1 = OLS(data.endog, data.exog).fit()
        cls.res2 = RegressionResults()


@pytest.mark.parametrize("stochastic_exog", [True, False])
def test_el_test_all_params(stochastic_exog):
    # Testing every parameter leaves no nuisance parameter, so the statistic
    # is the empirical likelihood ratio of the estimating equations at b0.
    # Nonstochastic regressors add the constraints that the weighted first
    # and second moments of the regressors equal the sample moments.
    data = stackloss.load()
    endog = np.asarray(data.endog)
    exog = add_constant(np.asarray(data.exog))
    res = OLS(endog, exog).fit()
    # a point about one standard deviation from the estimate
    b0 = res.params + np.linalg.cholesky(res.cov_params()) @ [0.5, -0.4, 0.3, 0.6]
    out = res.el_test(
        b0,
        [0, 1, 2, 3],
        return_weights=True,
        stochastic_exog=stochastic_exog,
        result_object=True,
    )
    z = exog * (endog - exog @ b0)[:, None]
    if not stochastic_exog:
        x = exog[:, 1:]
        z = np.column_stack([z, x - x.mean(0), x**2 - (x**2).mean(0)])
    llr, weights = el_llr(z)
    assert_allclose(out.statistic, llr, rtol=1e-9)
    assert_allclose(out.pvalue, stats.chi2.sf(llr, 4), rtol=1e-9)
    assert_allclose(out.weights, weights, rtol=1e-9)


@pytest.mark.parametrize("scale", [1e-6, 1e-3, 1e3])
@pytest.mark.parametrize("stochastic_exog", [True, False])
def test_el_test_all_params_scale(stochastic_exog, scale):
    # Changing the units of the response and the regressors scales each
    # estimating equation, which leaves the empirical likelihood ratio and
    # the weights unchanged. The Newton iteration for the Lagrange multiplier
    # had an absolute tolerance, so that the statistic was wrong for data in
    # small units.
    data = stackloss.load()
    endog = np.asarray(data.endog)
    exog = add_constant(np.asarray(data.exog))
    res = OLS(endog, exog).fit()
    b0 = res.params + np.linalg.cholesky(res.cov_params()) @ [0.5, -0.4, 0.3, 0.6]
    # the units of the regressors, the first of which is the constant
    units = np.array([1.0, scale, 1 / scale, scale])
    kwargs = {
        "return_weights": True,
        "stochastic_exog": stochastic_exog,
        "result_object": True,
    }
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        ref = res.el_test(b0, [0, 1, 2, 3], **kwargs)
        scaled = OLS(scale * endog, exog * units).fit()
        out = scaled.el_test(scale * b0 / units, [0, 1, 2, 3], **kwargs)
    assert_allclose(out.statistic, ref.statistic, rtol=1e-8)
    assert_allclose(out.weights, ref.weights, rtol=1e-8)
    assert_allclose(out.weights.sum(), 1, rtol=1e-10)


def el_profile(endog, exog, param_nums, b0_vals):
    """
    Smallest el_llr over the parameters that are not tested

    Written independently of OLSResults.el_test: Nelder-Mead with tight
    tolerances over the untested parameters in units of their OLS standard
    errors, from the OLS estimates.  Returns the statistic and the full
    parameter vector at the minimum.
    """
    res = OLS(endog, exog).fit()
    free = np.setdiff1d(np.arange(exog.shape[1]), param_nums)

    def full(t):
        params = np.empty(exog.shape[1])
        params[param_nums] = b0_vals
        params[free] = res.params[free] + res.bse[free] * t
        return params

    def llr(t):
        return el_llr(exog * (endog - exog @ full(t))[:, None])[0]

    opt = optimize.minimize(
        llr,
        np.zeros(free.size),
        method="Nelder-Mead",
        options={"xatol": 1e-9, "fatol": 1e-13, "maxiter": 20000},
    )
    return opt.fun, full(opt.x)


@pytest.mark.parametrize("scale", [1e-6, 1e-3, 1e3])
@pytest.mark.parametrize("units", ["endog", "all"])
@pytest.mark.parametrize("method", ["nm", "powell"])
def test_el_test_nuisance_scale(method, units, scale):
    # The search over the parameters that are not tested had absolute
    # tolerances. With the response in units of 1e-6 Nelder-Mead stopped at
    # 1.932574 instead of 1.932529, and with the regressors in different
    # units as well Powell stopped at 5.09.
    data = stackloss.load()
    endog = np.asarray(data.endog)
    exog = add_constant(np.asarray(data.exog))
    ref, ref_params = el_profile(endog, exog, [1], [0.5])
    col = np.array([1.0, scale, 1 / scale, scale]) if units == "all" else np.ones(4)
    # the parameters are in units of the response over those of the regressor
    param_units = scale / col
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        out = OLS(scale * endog, exog * col).fit().el_test(
            [0.5 * param_units[1]], [1], method=method, ret_params=True
        )
    params = np.ravel(out.nuisance_params) / param_units
    assert_allclose(out.statistic, ref, rtol=1e-7)
    assert_allclose(out.pvalue, stats.chi2.sf(out.statistic, 1), rtol=1e-12)
    # within the tolerance of the search, 1e-4 standard errors; atol since
    # the differences are measured in standard errors
    bse = OLS(endog, exog).fit().bse
    assert_allclose((params - ref_params) / bse, 0, atol=1e-3)
    # the weights are the empirical likelihood weights of the estimating
    # equations at the parameters found
    z = (exog * col) * (scale * endog - (exog * col) @ (params * param_units))[:, None]
    llr, weights = el_llr(z)
    assert_allclose(out.statistic, llr, rtol=1e-9)
    assert_allclose(out.weights, weights, rtol=1e-8)


@pytest.mark.parametrize("scale", [1e-6, 1e3])
def test_conf_int_el_scale(scale):
    # The limits are scaled with the response. The searches over the
    # intercept and for the limits had absolute tolerances.
    exog = add_constant(SLOPE_X)
    ref = OLS(SLOPE_Y, exog).fit().conf_int_el(1)
    scaled = OLS(scale * SLOPE_Y, exog).fit()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        ci = scaled.conf_int_el(1)
    assert_allclose(np.array(ci) / scale, ref, rtol=1e-8)
    # the statistic at a limit is the critical value
    for limit in ci:
        out = scaled.el_test([limit], [1], result_object=True)
        assert_allclose(out.statistic, stats.chi2.ppf(0.95, 1), rtol=1e-6)


@pytest.mark.thread_unsafe(reason="Patches a scipy.optimize function")
@pytest.mark.parametrize(
    ("method", "optimizer", "name"),
    [("nm", "fmin", "Nelder-Mead"), ("powell", "fmin_powell", "Powell")],
)
def test_el_test_warns_without_convergence(monkeypatch, method, optimizer, name):
    # The iteration limit of the optimization over the nuisance parameters
    # cannot be set, so the optimizer is patched to stop after one iteration
    data = stackloss.load()
    endog = np.asarray(data.endog)
    exog = add_constant(np.asarray(data.exog))
    res = OLS(endog, exog).fit()
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        converged = res.el_test([0.5], [1], method=method, result_object=True)
    assert_almost_equal(converged.statistic, RegressionResults().test_beta1[0], 4)

    real_optimizer = getattr(optimize, optimizer)
    outputs = []

    def one_iteration(*args, **kwargs):
        out = real_optimizer(*args, **{**kwargs, "maxiter": 1})
        outputs.append(out)
        return out

    monkeypatch.setattr(optimize, optimizer, one_iteration)
    # where Nelder-Mead stops, no weights meet the hypothesis either, which
    # is the second warning
    with pytest.warns(ConvergenceWarning) as rec:
        stopped = res.el_test([0.5], [1], method=method, result_object=True)
    assert str(rec[0].message).startswith(f"The {name} optimization")
    assert all("Newton iteration" in str(w.message) for w in rec[1:])
    assert all(w.filename == __file__ for w in rec)
    # the optimizer reported that it reached the iteration limit
    assert len(outputs) == 1
    assert outputs[0][-1] == 2
    # the statistic is the smallest value found, which is too large
    llr = outputs[0][1]
    assert_allclose(stopped.statistic, llr, rtol=1e-15)
    assert_allclose(stopped.pvalue, stats.chi2.sf(llr, 1), rtol=1e-15)
    assert stopped.statistic > converged.statistic


@pytest.mark.slow
class TestRegressionPowell(GenRes):
    """
    All confidence intervals are tested by conducting a hypothesis
    tests at the confidence interval values.

    See Also
    --------

    test_descriptive.py, test_ci_skew
    """

    @pytest.mark.slow
    def test_hypothesis_beta0(self):
        beta0res = self.res1.el_test([-30], [0], return_weights=1,
                                     method="powell", result_object=False)
        assert_almost_equal(beta0res[:2], self.res2.test_beta0[:2], 4)
        assert_almost_equal(beta0res[2], self.res2.test_beta0[2], 4)

    @pytest.mark.slow
    def test_hypothesis_beta1(self):
        beta1res = self.res1.el_test([.5], [1], return_weights=1,
                                     method="powell", result_object=False)
        assert_almost_equal(beta1res[:2], self.res2.test_beta1[:2], 4)
        assert_almost_equal(beta1res[2], self.res2.test_beta1[2], 4)

    def test_hypothesis_beta2(self):
        beta2res = self.res1.el_test([1], [2], return_weights=1,
                                     method="powell", result_object=False)
        assert_almost_equal(beta2res[:2], self.res2.test_beta2[:2], 4)
        assert_almost_equal(beta2res[2], self.res2.test_beta2[2], 4)

    def test_hypothesis_beta3(self):
        beta3res = self.res1.el_test([0], [3], return_weights=1,
                                     method="powell", result_object=False)
        assert_almost_equal(beta3res[:2], self.res2.test_beta3[:2], 4)
        assert_almost_equal(beta3res[2], self.res2.test_beta3[2], 4)

    # Confidence interval results obtained through hypothesis testing in Matlab
    @pytest.mark.slow
    def test_ci_beta0(self):
        beta0ci = self.res1.conf_int_el(0, lower_bound=-52.9,
                                        upper_bound=-24.1, method="powell")
        assert_almost_equal(beta0ci, self.res2.test_ci_beta0, 3)
        #  Slightly lower precision.  CI was obtained from nm method.

    @pytest.mark.slow
    def test_ci_beta1(self):
        beta1ci = self.res1.conf_int_el(1, lower_bound=.418, upper_bound=.986,
                                        method="powell")
        assert_almost_equal(beta1ci, self.res2.test_ci_beta1, 4)

    @pytest.mark.slow
    def test_ci_beta2(self):
        beta2ci = self.res1.conf_int_el(2, lower_bound=.59,
                                        upper_bound=2.2, method="powell")
        assert_almost_equal(beta2ci, self.res2.test_ci_beta2, 5)

    @pytest.mark.slow
    def test_ci_beta3(self):
        beta3ci = self.res1.conf_int_el(3, lower_bound=-.39, upper_bound=.01,
                                        method="powell")
        assert_almost_equal(beta3ci, self.res2.test_ci_beta3, 6)


class TestRegressionNM(GenRes):
    """
    All confidence intervals are tested by conducting a hypothesis
    tests at the confidence interval values.

    See Also
    --------

    test_descriptive.py, test_ci_skew
    """

    def test_hypothesis_beta0(self):
        beta0res = self.res1.el_test([-30], [0], return_weights=1,
                                     method="nm", result_object=False)
        assert_almost_equal(beta0res[:2], self.res2.test_beta0[:2], 4)
        assert_almost_equal(beta0res[2], self.res2.test_beta0[2], 4)

    def test_hypothesis_beta1(self):
        beta1res = self.res1.el_test([.5], [1], return_weights=1,
                                     method="nm", result_object=False)
        assert_almost_equal(beta1res[:2], self.res2.test_beta1[:2], 4)
        assert_almost_equal(beta1res[2], self.res2.test_beta1[2], 4)

    @pytest.mark.slow
    def test_hypothesis_beta2(self):
        beta2res = self.res1.el_test([1], [2], return_weights=1,
                                     method="nm", result_object=False)
        assert_almost_equal(beta2res[:2], self.res2.test_beta2[:2], 4)
        assert_almost_equal(beta2res[2], self.res2.test_beta2[2], 4)

    @pytest.mark.slow
    def test_hypothesis_beta3(self):
        beta3res = self.res1.el_test([0], [3], return_weights=1,
                                     method="nm", result_object=False)
        assert_almost_equal(beta3res[:2], self.res2.test_beta3[:2], 4)
        assert_almost_equal(beta3res[2], self.res2.test_beta3[2], 4)

    #  Confidence interval results obtained through hyp testing in Matlab

    @pytest.mark.slow
    def test_ci_beta0(self):
        # All confidence intervals are tested by conducting a hypothesis
        # tests at the confidence interval values since el_test
        # is already tested against Matlab
        #
        # See Also
        # --------
        #
        # test_descriptive.py, test_ci_skew

        beta0ci = self.res1.conf_int_el(0, method="nm")
        assert_almost_equal(beta0ci, self.res2.test_ci_beta0, 6)

    @pytest.mark.slow
    def test_ci_beta1(self):
        beta1ci = self.res1.conf_int_el(1, method="nm")
        assert_almost_equal(beta1ci, self.res2.test_ci_beta1, 6)

    @pytest.mark.slow
    def test_ci_beta2(self):
        beta2ci = self.res1.conf_int_el(2, lower_bound=.59, upper_bound=2.2,
                                        method="nm")
        assert_almost_equal(beta2ci, self.res2.test_ci_beta2, 6)

    @pytest.mark.slow
    def test_ci_beta3(self):
        beta3ci = self.res1.conf_int_el(3, method="nm")
        assert_almost_equal(beta3ci, self.res2.test_ci_beta3, 6)


@pytest.mark.parametrize(
    "steps, stochastic_exog, inside",
    [(3, True, True), (100, True, False), (2, False, True), (3, False, False)],
)
def test_el_test_all_params_hull(steps, stochastic_exog, inside):
    # The empirical likelihood ratio is 0 unless 0 is strictly inside the
    # convex hull of the estimating equations at b0, so -2 log of it is inf.
    # The moment conditions on nonstochastic regressors leave a smaller hull.
    # Outside it the statistic was 450 to 1600, set by the iteration limit.
    data = stackloss.load()
    endog = np.asarray(data.endog)
    exog = add_constant(np.asarray(data.exog))
    res = OLS(endog, exog).fit()
    step = np.linalg.cholesky(res.cov_params()) @ [0.5, -0.4, 0.3, 0.6]
    b0 = res.params + steps * step
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        out = res.el_test(
            b0,
            [0, 1, 2, 3],
            return_weights=True,
            stochastic_exog=stochastic_exog,
            result_object=True,
        )
    if inside:
        z = exog * (endog - exog @ b0)[:, None]
        if not stochastic_exog:
            x = exog[:, 1:]
            z = np.column_stack([z, x - x.mean(0), x**2 - (x**2).mean(0)])
        llr, weights = el_llr(z)
        assert_allclose(out.statistic, llr, rtol=1e-9)
        assert_allclose(out.weights, weights, rtol=1e-9)
    else:
        assert out.statistic == np.inf
        assert out.pvalue == 0
        assert out.weights.shape == endog.shape
        assert np.all(np.isnan(out.weights))


SLOPE_RNG = np.random.default_rng(0)
SLOPE_X = SLOPE_RNG.standard_normal(20)
SLOPE_Y = 1 + 0.5 * SLOPE_X + 0.3 * SLOPE_RNG.standard_normal(20)
_DX = np.subtract.outer(SLOPE_X, SLOPE_X)
# the slopes between pairs of observations
PAIR_SLOPES = np.subtract.outer(SLOPE_Y, SLOPE_Y)[_DX != 0] / _DX[_DX != 0]


@pytest.mark.parametrize("stochastic_exog", [True, False])
@pytest.mark.parametrize("slope", [1.05 * PAIR_SLOPES.max(), 1.05 * PAIR_SLOPES.min()])
def test_el_test_slope_impossible(stochastic_exog, slope):
    # With the intercept as the nuisance parameter, positive weights meet a
    # slope only between the smallest and the largest slope of a pair, -8.0
    # and 54.9. The statistic was 550 to 650, set by the iteration limit.
    res = OLS(SLOPE_Y, add_constant(SLOPE_X)).fit()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        out = res.el_test(
            [slope], [1], stochastic_exog=stochastic_exog, ret_params=True
        )
    assert out.statistic == np.inf
    assert out.pvalue == 0
    assert np.all(np.isnan(out.weights))
    # the intercept is nan, and the slope is the hypothesized one
    nuisance = np.ravel(out.nuisance_params)
    assert np.isnan(nuisance[0])
    assert nuisance[1] == slope


def hull_margin(z):
    """
    The largest smallest weight times nobs of weights that average z to 0

    Positive if 0 is inside the convex hull of the rows of z, from a linear
    program written here.
    """
    nobs, k = z.shape
    z = z / np.abs(z).max(0)
    a_eq = np.vstack(
        [np.r_[np.ones(nobs), nobs], np.column_stack([z.T, z.sum(0)])]
    )
    b_eq = np.r_[nobs, np.zeros(k)]
    cost = np.r_[np.zeros(nobs), -1.0]
    bounds = [(0, None)] * nobs + [(None, 1)]
    res = optimize.linprog(
        cost, A_eq=a_eq, b_eq=b_eq, bounds=bounds, method="highs"
    )
    return -res.fun if res.status == 0 else -np.inf


def intercept_profile(endog, exog, param_nums, b0_vals):
    """
    The statistic minimized over the intercept, with stochastic regressors

    The estimating equations of an observation are its regressors times
    r - a, with r = endog - exog[:, param_nums] @ b0_vals and the intercept
    a, the coefficient of the column of ones exog[:, 0].  Whether positive
    weights solve them depends on their directions only, which do not
    change between consecutive values of r.  Each interval between them is
    checked at its midpoint, and the statistic is minimized over a grid and
    then a bounded search inside each interval where weights exist.
    """
    resid = endog - exog[:, param_nums] @ np.asarray(b0_vals, dtype=float)
    ordered = np.unique(resid)
    best = np.inf
    for low, high in itertools.pairwise(ordered):
        if not hull_margin(exog * (resid - (low + high) / 2)[:, None]) > 0:
            continue

        def llr(a):
            return el_llr(exog * (resid - a)[:, None])[0]

        grid = np.linspace(low, high, 27)[1:-1]
        values = np.array([llr(a) for a in grid])
        k = np.argmin(values)
        bounds = (grid[k - 1] if k > 0 else low, grid[k + 1] if k < 24 else high)
        res = optimize.minimize_scalar(
            llr,
            bounds=bounds,
            method="bounded",
            options={"xatol": 1e-12 * max(abs(low), abs(high))},
        )
        best = min(best, res.fun, values[k])
    return best


def assert_el_solution(endog, exog, out):
    # the weights are positive, sum to 1, solve the estimating equations at
    # the parameters and give the statistic
    weights = out.weights
    assert np.all(weights > 0)
    assert_allclose(weights.sum(), 1, rtol=1e-10)
    params = np.ravel(out.nuisance_params)
    z = exog * (endog - exog @ params)[:, None]
    assert_allclose(weights @ z / np.abs(z).max(0), 0, atol=1e-10)
    assert_allclose(
        -2 * np.sum(np.log(len(endog) * weights)), out.statistic, rtol=1e-10
    )


@pytest.mark.parametrize("fraction", [0.5, 0.95, 0.99])
@pytest.mark.parametrize("end", ["min", "max"])
def test_el_test_slope_start(end, fraction):
    # Weights meet a slope between the smallest and the largest slope of a
    # pair, -8.0 and 54.9, but not with the least squares intercept.  The
    # search did not find them: the statistic was 1256 to 1259 for half the
    # extreme slopes, set by the iteration limit, with a warning.
    slope = fraction * getattr(PAIR_SLOPES, end)()
    exog = add_constant(SLOPE_X)
    res = OLS(SLOPE_Y, exog).fit()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        out = res.el_test([slope], [1], ret_params=True)
    expected = intercept_profile(SLOPE_Y, exog, [1], [slope])
    assert_allclose(out.statistic, expected, rtol=1e-7)
    assert_allclose(out.pvalue, stats.chi2.sf(out.statistic, 1), rtol=1e-12)
    assert_el_solution(SLOPE_Y, exog, out)


TWO_RNG = np.random.default_rng(2)
TWO_X = add_constant(TWO_RNG.standard_normal((20, 2)))
TWO_Y = TWO_X @ [1.0, 0.6, -0.3] + 0.3 * TWO_RNG.standard_normal(20)


@pytest.mark.parametrize(
    "b0_vals", [[2.0, -0.3], [0.5, 2.0], [-1.5, -2.0], [3.0, 1.0], [5.0, 5.0]]
)
def test_el_test_two_slopes_start(b0_vals):
    # As for one slope, with two tested slopes.  The statistic was 1256 to
    # 1263 with a warning, or 211 instead of 106 without one for [2, -0.3],
    # where the search from the least squares intercept stopped at a local
    # minimum.  No weights meet [5, 5], which gave 1247 with a warning.
    res = OLS(TWO_Y, TWO_X).fit()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        out = res.el_test(b0_vals, [1, 2], ret_params=True)
    expected = intercept_profile(TWO_Y, TWO_X, [1, 2], b0_vals)
    if np.isfinite(expected):
        assert_allclose(out.statistic, expected, rtol=1e-7)
        assert_el_solution(TWO_Y, TWO_X, out)
    else:
        assert out.statistic == np.inf
        assert out.pvalue == 0
        assert np.all(np.isnan(out.weights))


@pytest.mark.parametrize("slope", [0.6, 0.8, 1.0, 2.0])
def test_el_test_slope_nonstochastic(slope):
    # With regressors that are not stochastic, the weighted means of x and
    # x**2 are their sample means, so that the intercept is the weighted
    # mean of r = y - slope * x, and the hypothesis is that the weighted
    # means of (x - mean(x)) * r, x - mean(x) and x**2 - mean(x**2) are 0,
    # which do not depend on the intercept.  No weights meet slopes of 1 and
    # 2, which gave 1375 and 1385 with a warning.
    x = SLOPE_X
    exog = add_constant(x)
    resid = SLOPE_Y - slope * x
    z = np.column_stack(
        [(x - x.mean()) * resid, x - x.mean(), x**2 - np.mean(x**2)]
    )
    res = OLS(SLOPE_Y, exog).fit()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        out = res.el_test([slope], [1], stochastic_exog=False, ret_params=True)
    if hull_margin(z) > 0:
        llr, weights = el_llr(z)
        assert_allclose(out.statistic, llr, rtol=1e-7)
        # Nelder-Mead stops within about 1e-4 standard errors of the
        # intercept, which moves the weights at first order and the statistic
        # at second order
        assert_allclose(out.weights, weights, rtol=1e-4)
        assert_allclose(
            np.ravel(out.nuisance_params)[0], weights @ resid, rtol=1e-4
        )
    else:
        assert slope >= 1.0
        assert out.statistic == np.inf
        assert out.pvalue == 0
        assert np.all(np.isnan(out.weights))


# More pairs of neighbouring residuals than the 64 that are all checked
MANY_RNG = np.random.default_rng(1)
MANY_X = MANY_RNG.standard_normal(80)
MANY_Y = 1 + 0.5 * MANY_X + 0.3 * MANY_RNG.standard_normal(80)
_MANY_DX = np.subtract.outer(MANY_X, MANY_X)
MANY_SLOPES = (
    np.subtract.outer(MANY_Y, MANY_Y)[_MANY_DX != 0] / _MANY_DX[_MANY_DX != 0]
)


@pytest.mark.parametrize(
    "end, fraction",
    [("min", 0.5), ("max", 0.5), ("min", 0.95), ("min", 1.05), ("max", 1.05)],
)
def test_el_test_slope_many_obs(end, fraction):
    # Weights meet a slope between the smallest and the largest slope of a
    # pair only, as for the 20 observations of the tests above.  Weights exist
    # between none of the 64 pairs that are checked for 0.95, so that only the
    # value from the steepest pair of observations finds the minimum.
    slope = fraction * getattr(MANY_SLOPES, end)()
    exog = add_constant(MANY_X)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        out = OLS(MANY_Y, exog).fit().el_test([slope], [1], ret_params=True)
    if fraction < 1:
        expected = intercept_profile(MANY_Y, exog, [1], [slope])
        assert_allclose(out.statistic, expected, rtol=1e-7)
        assert_el_solution(MANY_Y, exog, out)
    else:
        assert out.statistic == np.inf
        assert out.pvalue == 0
        assert np.all(np.isnan(out.weights))


def test_el_test_slope_at_extreme_pair():
    # Weights meet a slope this close to the largest slope of a pair only
    # with nearly all of the weight on the pair, which counts as the boundary
    slope = (1 - 1e-12) * PAIR_SLOPES.max()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        out = OLS(SLOPE_Y, add_constant(SLOPE_X)).fit().el_test(
            [slope], [1], result_object=True
        )
    assert out.statistic == np.inf
    assert out.pvalue == 0


def test_el_test_nonstochastic_three_obs():
    # The weighted means of x and x**2 are the sample means only for equal
    # weights with three observations, and these give the least squares slope
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        out = OLS(SLOPE_Y[:3], add_constant(SLOPE_X[:3])).fit().el_test(
            [3.0], [1], stochastic_exog=False, result_object=True
        )
    assert out.statistic == np.inf
    assert out.pvalue == 0


@pytest.mark.parametrize("b0_vals", [[0.9, -0.3], [5.0, 5.0]])
def test_subset_starts_nonstochastic_constant_not_first(b0_vals):
    # The values are checked with the restrictions on the moments of every
    # column but the first, and finding none is not conclusive
    exog = TWO_X[:, [1, 0, 2]]
    values, exact = _subset_starts(TWO_Y, exog, [0, 2], b0_vals, False)
    assert not exact
    x = exog[:, 2]
    resid = TWO_Y - exog[:, [0, 2]] @ b0_vals
    ordered = np.unique(resid)

    def margin(value):
        z = exog * (resid - value)[:, None]
        return hull_margin(np.column_stack([z, x - x.mean(), x**2 - np.mean(x**2)]))

    expected = [v for v in (ordered[1:] + ordered[:-1]) / 2 if margin(v) > 1e-7]
    assert_allclose(values, expected, rtol=1e-12)
    assert (len(expected) > 0) == (b0_vals[0] < 1)


def test_subset_starts_unknown():
    # a nuisance column that is not a constant, or a constant of 0
    x = SLOPE_X
    for nuisance in (x**2, np.zeros_like(x)):
        exog = np.column_stack([nuisance, x])
        values, exact = _subset_starts(SLOPE_Y, exog, [1], [3.0], True)
        assert values.size == 0
        assert not exact


@pytest.mark.parametrize(
    "resid, x, expected",
    [
        # equal weights have a covariance of 0
        ([1.0, 5.0, 1.0, 5.0], [-1.0, -1.0, 1.0, 1.0], [1.5]),
        # the covariance has the sign of the only pair of values
        ([0.0, 0.0, 1.0, 1.0], [0.0, 0.0, 1.0, 1.0], []),
    ],
)
def test_pair_start(resid, x, expected):
    actual = _pair_start(np.array(resid), np.array(x), 2.0)
    assert_allclose(actual, expected, rtol=1e-12)


def test_pair_start_constant_regressor():
    # no pair of observations differs in x, whose standard deviation is 0
    with np.errstate(invalid="ignore"):
        assert _pair_start(np.array([1.0, 2.0, 4.0]), np.ones(3), 1.0) == []


# R emplik, see results/generate_results_el_regression.R: stackloss on a
# constant, AIRFLOW and WATERTEMP. -2 log likelihood ratio and all parameters
# at the smallest value over the parameters that are not tested
EL_TEST_R = {
    (True, (0, 1, 2)): (0.813961683011, [-51.5, 0.7, 1.25]),
    (True, (1, 2)): (0.19382593448, [-50.4527661, 0.6, 1.5]),
    (True, (1,)): (0.656096244385, [-51.275423552, 0.8, 0.978924355]),
    (True, (2,)): (0.459409165646, [-50.019637922, 0.769827835, 1.0]),
    (False, (0, 1, 2)): (1.5475889771, [-51.5, 0.7, 1.25]),
    (False, (1, 2)): (0.347803183776, [-50.3381166, 0.6, 1.5]),
    (False, (1,)): (0.956568746222, [-51.76172567, 0.8, 1.00357933]),
    (False, (2,)): (0.807106880972, [-50.484214486, 0.777673269, 1.0]),
}


@pytest.mark.parametrize("stochastic_exog, param_nums", list(EL_TEST_R))
def test_el_test_matches_r_emplik(stochastic_exog, param_nums):
    data = stackloss.load_pandas()
    exog = add_constant(data.exog[["AIRFLOW", "WATERTEMP"]])
    statistic, params = EL_TEST_R[stochastic_exog, param_nums]
    res = OLS(data.endog, exog).fit().el_test(
        [params[i] for i in param_nums],
        list(param_nums),
        ret_params=True,
        stochastic_exog=stochastic_exog,
        result_object=True,
    )
    # Nelder-Mead over the untested parameters stops close to the minimum
    assert_allclose(res.statistic, statistic, rtol=1e-6)
    df = len(param_nums)
    assert_allclose(res.pvalue, stats.chi2.sf(statistic, df), rtol=1e-6)
    if df < 3:
        assert_allclose(np.ravel(res.nuisance_params), params, rtol=1e-4)


@pytest.mark.slow
@pytest.mark.parametrize(
    "stochastic_exog, sig, limits",
    [
        (True, 0.01, [0.626482889, 1.200045329]),
        (True, 0.1, [0.7951240867, 1.1461976575]),
        (False, 0.05, [0.789680552, 1.150950522]),
        (False, 0.1, [0.8319277786, 1.1364444932]),
    ],
)
def test_conf_int_el_matches_r_emplik(stochastic_exog, sig, limits):
    # The slope of the regression of stackloss on AIRFLOW and a constant, from
    # el.test profiled over the constant and uniroot
    data = stackloss.load_pandas()
    res = OLS(data.endog, add_constant(data.exog["AIRFLOW"])).fit()
    ci = res.conf_int_el(
        1, sig=sig, lower_bound=0.5, upper_bound=1.22, stochastic_exog=stochastic_exog
    )
    assert_allclose(ci, limits, rtol=1e-6)
