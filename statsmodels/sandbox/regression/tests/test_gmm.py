"""

Created on Fri Oct 04 13:19:01 2013

Author: Josef Perktold
"""
from statsmodels.compat.python import lmap, lrange

import copy
import os
from pathlib import Path
import warnings

import numpy as np
from numpy.testing import assert_allclose, assert_equal
import pandas as pd
import pytest
from scipy import stats

from statsmodels.iolib.summary import Summary
from statsmodels.regression.linear_model import OLS
from statsmodels.sandbox.regression import gmm
from statsmodels.tools.sm_exceptions import ConvergenceWarning
from statsmodels.tools.tools import add_constant

# the deprecated linear IV classes are still tested
pytestmark = pytest.mark.filterwarnings(
    r"ignore:statsmodels\.sandbox\.regression\.gmm\.\w+ is (deprecated|not used)"
    ":FutureWarning"
)


def get_griliches76_data():
    curdir = os.path.split(__file__)[0]
    path = Path(curdir).joinpath("griliches76.dta")
    griliches76_data = pd.read_stata(path)

    # create year dummies
    years = griliches76_data["year"].unique().astype(int)
    N = griliches76_data.shape[0]

    for yr in years:
        griliches76_data[f"D_{yr:d}"] = np.zeros(N)
        for i in range(N):
            if griliches76_data.loc[griliches76_data.index[i], "year"] == yr:
                griliches76_data.loc[griliches76_data.index[i], f"D_{yr:d}"] = 1
            else:
                pass

    griliches76_data["const"] = 1

    X = add_constant(
        griliches76_data[
            [
                "s",
                "iq",
                "expr",
                "tenure",
                "rns",
                "smsa",
                "D_67",
                "D_68",
                "D_69",
                "D_70",
                "D_71",
                "D_73",
            ]
        ],
        # prepend=False)  # for Stata comparison
        prepend=True,
    )  # for R comparison

    Z = add_constant(
        griliches76_data[
            [
                "expr",
                "tenure",
                "rns",
                "smsa",
                "D_67",
                "D_68",
                "D_69",
                "D_70",
                "D_71",
                "D_73",
                "med",
                "kww",
                "age",
                "mrt",
            ]
        ]
    )
    Y = griliches76_data["lw"]

    return Y, X, Z


# use module global to load only once
yg_df, xg_df, zg_df = get_griliches76_data()

endog = np.asarray(yg_df, dtype=float)  # TODO: why is yg_df float32
exog, instrument = lmap(np.asarray, [xg_df, zg_df])

assert exog.dtype == np.float64
assert instrument.dtype == np.float64


# from R
# -----------------
varnames = np.array(
    [
        "(Intercept)",
        "s",
        "iq",
        "expr",
        "tenure",
        "rns",
        "smsa",
        "D_67",
        "D_68",
        "D_69",
        "D_70",
        "D_71",
        "D_73",
    ]
)
params = np.array(
    [
        4.03350989,
        0.17242531,
        -0.00909883,
        0.04928949,
        0.04221709,
        -0.10179345,
        0.12611095,
        -0.05961711,
        0.04867956,
        0.15281763,
        0.17443605,
        0.09166597,
        0.09323977,
    ]
)
bse = np.array(
    [
        0.31816162,
        0.02091823,
        0.00474527,
        0.00822543,
        0.00891969,
        0.03447337,
        0.03119615,
        0.05577582,
        0.05246796,
        0.05201092,
        0.06027671,
        0.05461436,
        0.05767865,
    ]
)
tvalues = np.array(
    [
        12.6775501,
        8.2428242,
        -1.9174531,
        5.9923305,
        4.7330205,
        -2.9528144,
        4.0425165,
        -1.0688701,
        0.9277959,
        2.9381834,
        2.8939212,
        1.6784225,
        1.6165385,
    ]
)
pvalues = np.array(
    [
        1.72360000e-33,
        7.57025400e-16,
        5.55625000e-02,
        3.21996700e-09,
        2.64739100e-06,
        3.24794100e-03,
        5.83809900e-05,
        2.85474400e-01,
        3.53813900e-01,
        3.40336100e-03,
        3.91575100e-03,
        9.36840200e-02,
        1.06401300e-01,
    ]
)
# -----------------


def test_iv2sls_r():

    mod = gmm.IV2SLS(endog, exog, instrument)
    res = mod.fit()

    # print(res.params)
    # print(res.params - params)

    n, k = exog.shape

    assert_allclose(res.params, params, rtol=1e-7, atol=1e-9)
    # TODO: check df correction
    # assert_allclose(res.bse * np.sqrt((n - k) / (n - k - 1.)), bse,
    assert_allclose(res.bse, bse, rtol=0, atol=3e-7)

    # GH 3849
    assert not hasattr(mod, "_results")


def _simulated_iv(seed=0, nobs=500):
    # well-scaled linear IV model: one endogenous regressor, two excluded
    # instruments
    rng = np.random.default_rng(seed)
    z = rng.standard_normal((nobs, 3))
    common = rng.standard_normal(nobs)
    x1 = z[:, 0] + z[:, 1] + common + rng.standard_normal(nobs)
    e = common + rng.standard_normal(nobs)
    exog_sim = np.column_stack((np.ones(nobs), x1, z[:, 2]))
    instrument_sim = np.column_stack((np.ones(nobs), z))
    endog_sim = exog_sim @ np.array([1.0, 0.5, -0.5]) + e
    return endog_sim, exog_sim, instrument_sim


def _params_2sls(y, x, z):
    xhat = z @ np.linalg.lstsq(z, x, rcond=None)[0]
    return np.linalg.lstsq(xhat, y, rcond=None)[0]


@pytest.mark.parametrize("maxiter", [0, 1])
@pytest.mark.parametrize("disp", [None, 0])
def test_fit_fmin_l_bfgs_b(maxiter, disp):
    y, x, z = _simulated_iv()
    w0inv = z.T @ z / z.shape[0]
    optim_args = {"pgtol": 1e-8}
    if disp is not None:
        # without disp, fit adds disp=1, which L-BFGS-B does not accept
        optim_args["disp"] = disp

    mod = gmm.IVGMM(y, x, z)
    res = mod.fit(
        np.zeros(3),
        maxiter=maxiter,
        inv_weights=w0inv,
        optim_method="fmin_l_bfgs_b",
        optim_args=optim_args,
    )
    # one step with the 2SLS weight matrix is 2SLS
    assert_allclose(res.params, _params_2sls(y, x, z), rtol=1e-6)
    assert res.params.shape == (3,)


@pytest.mark.parametrize(
    "optim_method", ["bfgs", "nm", "cg", "fmin_l_bfgs_b", "powell", "slsqp"]
)
def test_fit_optimizers_converge(optim_method):
    # well-scaled model: every optimizer converges with its default tolerances
    # and no ConvergenceWarning
    y, x, z = _simulated_iv()
    w0inv = z.T @ z / z.shape[0]
    mod = gmm.IVGMM(y, x, z)
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        res = mod.fit(
            np.zeros(3),
            maxiter=0,
            inv_weights=w0inv,
            optim_method=optim_method,
            optim_args={"disp": 0},
        )
    # Nelder-Mead's default tolerances resolve params to about 5e-5
    assert_allclose(res.params, _params_2sls(y, x, z), rtol=1e-3)


def test_fit_ncg_near_optimum():
    # ncg computes Hessian-vector products as differences of the numerical
    # gradient. Near the optimum they are dominated by rounding, so how ncg
    # stops depends on the platform: rounding-level changes of the data give
    # the flag 3 (its inner conjugate gradient loop did not converge), the
    # flag 2, a gradient above 1e-5, or no warning. The estimate is within
    # 2e-4 of the optimum in all these cases.
    y, x, z = _simulated_iv()
    w0inv = z.T @ z / z.shape[0]
    mod = gmm.IVGMM(y, x, z)
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        res = mod.fit(
            np.zeros(3),
            maxiter=0,
            inv_weights=w0inv,
            optim_method="ncg",
            optim_args={"disp": 0},
        )
    stops = (
        "returned the flag 2.",
        "returned the flag 3.",
        "gradient of the objective",
    )
    for warn in record:
        message = str(warn.message)
        assert issubclass(warn.category, ConvergenceWarning)
        assert "optim_method='ncg' did not converge" in message
        assert any(stop in message for stop in stops)
    assert_allclose(res.params, _params_2sls(y, x, z), rtol=1e-3)


@pytest.mark.parametrize(
    "optim_method, optim_args, match",
    [
        ("ncg", {}, "gradient of the objective"),
        ("slsqp", {}, "gradient of the objective"),
        ("fmin_l_bfgs_b", {}, "gradient of the objective"),
        # stops at a gradient of about 5e-6, not at the requested pgtol
        ("fmin_l_bfgs_b", {"pgtol": 1e-8, "factr": 10.0}, "larger than 1e-08"),
        ("nm", {}, "returned the flag 1"),
    ],
)
def test_fit_not_converged_warns(optim_method, optim_args, match):
    # On the badly scaled Griliches data, these optimizers stop far from the
    # 2SLS estimate with their default tolerances; ncg, slsqp and L-BFGS-B
    # report success, Nelder-Mead stops at its iteration limit.
    start = OLS(endog, exog).fit().params
    w0inv = instrument.T @ instrument / instrument.shape[0]
    mod = gmm.IVGMM(endog, exog, instrument)
    with pytest.warns(ConvergenceWarning, match=match):
        mod.fit(
            start,
            maxiter=0,
            inv_weights=w0inv,
            optim_method=optim_method,
            optim_args={"disp": 0, **optim_args},
        )


@pytest.mark.parametrize(
    "optim_method, optim_args",
    [
        ("bfgs", {"maxiter": 1}),
        ("nm", {"maxiter": 1}),
        ("ncg", {"maxiter": 1}),
        ("cg", {"maxiter": 1}),
        ("fmin_l_bfgs_b", {"maxiter": 1}),
        ("powell", {"maxiter": 1}),
        ("slsqp", {"iter": 1}),
    ],
)
def test_fit_iteration_limit_warns(optim_method, optim_args):
    # one iteration does not reach the optimum from zero start values
    y, x, z = _simulated_iv()
    w0inv = z.T @ z / z.shape[0]
    mod = gmm.IVGMM(y, x, z)
    with pytest.warns(ConvergenceWarning, match="returned the flag"):
        mod.fit(
            np.zeros(3),
            maxiter=0,
            inv_weights=w0inv,
            optim_method=optim_method,
            optim_args={"disp": 0, **optim_args},
        )


def test_ivgmm0_r():
    n, k = exog.shape
    nobs, k_instr = instrument.shape

    w0inv = np.dot(instrument.T, instrument) / nobs
    w0 = np.linalg.inv(w0inv)

    mod = gmm.IVGMM(endog, exog, instrument)
    res = mod.fit(
        np.ones(exog.shape[1], float),
        maxiter=0,
        inv_weights=w0inv,
        optim_method="bfgs",
        optim_args={"gtol": 1e-8, "disp": 0},
    )

    assert_allclose(res.params, params, rtol=1e-4, atol=1e-4)
    # the reference bse assume homoskedastic errors and use nobs - k_params
    moms = res.model.momcond(res.params)
    gradmoms = res.model.gradient_momcond(res.params)
    cov = res.calc_cov_params(
        moms,
        gradmoms,
        weights_method="iid",
        wargs={"centered": False, "ddof": "k_params"},
    )
    assert_allclose(np.sqrt(np.diag(cov)), bse, rtol=1e-4)

    score = res.model.score(res.params, w0)
    assert_allclose(score, np.zeros(score.shape), rtol=0, atol=5e-6)  # atol=1e-8) ??


def test_iv2sls_summary_after_remove_data():
    # summary() must still work after remove_data() has been called
    mod = gmm.IV2SLS(endog, exog, instrument)
    res = mod.fit()

    assert isinstance(res.summary(), Summary)
    res.remove_data()
    assert isinstance(res.summary(), Summary)


@pytest.mark.parametrize("missing", ["drop", "none"])
def test_ivgmm_missing(missing):
    # with missing="drop", the results are those on the complete rows
    endog_nan = endog.copy()
    endog_nan[3] = np.nan
    keep = np.arange(endog.shape[0]) != 3
    kwds = dict(maxiter=2, optim_args={"gtol": 1e-8, "disp": 0})
    if missing == "drop":
        res = gmm.IVGMM(endog_nan, exog, instrument, missing="drop").fit(**kwds)
    else:
        # list input
        res = gmm.IVGMM(
            endog[keep].tolist(), exog[keep], instrument[keep], missing="none"
        ).fit(**kwds)
    res_complete = gmm.IVGMM(endog[keep], exog[keep], instrument[keep]).fit(**kwds)
    assert_equal(res.nobs, keep.sum())
    assert_equal(res.model.nobs, keep.sum())
    assert_allclose(res.params, res_complete.params, rtol=1e-10)
    assert_allclose(res.bse, res_complete.bse, rtol=1e-10)
    text = res.summary().as_text()
    assert_equal(text.split("No. Observations:")[1].split()[0], str(keep.sum()))


def test_ivgmm_summary_after_remove_data():
    # summary() must still work after remove_data() has been called
    nobs, k_instr = instrument.shape
    w0inv = np.dot(instrument.T, instrument) / nobs

    mod = gmm.IVGMM(endog, exog, instrument)
    res = mod.fit(
        np.ones(exog.shape[1], float),
        maxiter=0,
        inv_weights=w0inv,
        optim_method="bfgs",
        optim_args={"gtol": 1e-8, "disp": 0},
    )

    assert isinstance(res.summary(), Summary)
    res.remove_data()
    assert isinstance(res.summary(), Summary)


def test_ivgmm1_stata():

    # copied constant to the beginning
    params_stata = np.array(
        [
            4.0335099,
            0.17242531,
            -0.00909883,
            0.04928949,
            0.04221709,
            -0.10179345,
            0.12611095,
            -0.05961711,
            0.04867956,
            0.15281763,
            0.17443605,
            0.09166597,
            0.09323976,
        ]
    )

    # robust bse with gmm onestep
    bse_stata = np.array(
        [
            0.33503289,
            0.02073947,
            0.00488624,
            0.0080498,
            0.00946363,
            0.03371053,
            0.03081138,
            0.05171372,
            0.04981322,
            0.0479285,
            0.06112515,
            0.0554618,
            0.06084901,
        ]
    )

    n, k = exog.shape
    nobs, k_instr = instrument.shape

    w0inv = np.dot(instrument.T, instrument) / nobs
    start = OLS(endog, exog).fit().params

    # Stata's robust bse after one step are the sandwich with the weight
    # matrix of the first step and uncentered moment conditions
    mod = gmm.IVGMM(endog, exog, instrument)
    res = mod.fit(
        start,
        maxiter=1,
        inv_weights=w0inv,
        optim_method="bfgs",
        optim_args={"gtol": 1e-8, "disp": 0},
        wargs={"centered": False},
        has_optimal_weights=False,
    )
    assert_allclose(res.params, params_stata, rtol=1e-6)
    assert_allclose(res.bse, bse_stata, rtol=5e-6)


# move constant to end for Stata
idx = lrange(len(params))
idx = idx[1:] + idx[:1]
exog_st = exog[:, idx]


class TestGMMOLS:

    @classmethod
    def setup_class(cls):
        exog = exog_st  # with const at end
        res_ols = OLS(endog, exog).fit()

        #  use exog as instrument
        nobs, k_instr = exog.shape
        w0inv = np.dot(exog.T, exog) / nobs
        # w0 = np.linalg.inv(w0inv)

        mod = gmm.IVGMM(endog, exog, exog)
        res = mod.fit(
            np.ones(exog.shape[1], float),
            maxiter=0,
            inv_weights=w0inv,
            optim_method="bfgs",
            optim_args={"gtol": 1e-6, "disp": 0},
        )

        cls.res1 = res
        cls.res2 = res_ols

    def test_basic(self):
        res1, res2 = self.res1, self.res2
        # test both absolute and relative difference
        assert_allclose(res1.params, res2.params, rtol=5e-4, atol=0)
        assert_allclose(res1.params, res2.params, rtol=0, atol=1e-5)

        res1.model.exog.shape[0]
        dffac = 1  # np.sqrt((n - 1.) / n)   # currently different df in cov calculation
        assert_allclose(res1.bse * dffac, res2.HC0_se, rtol=5e-6, atol=0)
        assert_allclose(res1.bse * dffac, res2.HC0_se, rtol=0, atol=1e-7)

    def test_other(self):
        res1, res2 = self.res1, self.res2
        # exactly identified: the moment conditions are zero at the estimate
        # (atol: q is of the order of the squared optimizer precision)
        assert_allclose(res1.q, 0, atol=1e-12)
        jval, jpval, jdf = res1.jtest()
        assert_allclose(jval, res1.jval, rtol=1e-13)
        assert_equal(jdf, 0)
        assert_allclose(res1.fittedvalues, res2.fittedvalues, rtol=1e-5)
        assert_allclose(res1.resid, endog - res1.fittedvalues, rtol=1e-13)
        assert_allclose(res1.ssr, res2.ssr, rtol=1e-9)


class CheckGMM:

    params_tol = [5e-6, 5e-6]
    bse_tol = [5e-7, 5e-7]

    def test_basic(self):
        res1, res2 = self.res1, self.res2
        # test both absolute and relative difference
        rtol, atol = self.params_tol
        assert_allclose(res1.params, res2.params, rtol=rtol, atol=0)
        assert_allclose(res1.params, res2.params, rtol=0, atol=atol)

        rtol, atol = self.bse_tol
        assert_allclose(res1.bse, res2.bse, rtol=rtol, atol=0)
        assert_allclose(res1.bse, res2.bse, rtol=0, atol=atol)

    def test_other(self):
        # TODO: separate Q and J tests
        res1, res2 = self.res1, self.res2
        assert_allclose(res1.q, res2.Q, rtol=5e-6, atol=0)
        assert_allclose(res1.jval, res2.J, rtol=5e-5, atol=0)

    def test_hypothesis(self):
        res1, res2 = self.res1, self.res2
        restriction = np.eye(len(res1.params))
        res_t = res1.t_test(restriction)
        assert_allclose(res_t.tvalue, res1.tvalues, rtol=1e-12, atol=0)
        assert_allclose(res_t.pvalue, res1.pvalues, rtol=1e-12, atol=0)
        rtol, atol = self.bse_tol
        assert_allclose(res_t.tvalue, res2.tvalues, rtol=rtol * 10, atol=atol)
        assert_allclose(res_t.pvalue, res2.pvalues, rtol=rtol * 10, atol=atol)

        # Wald test that all slopes are zero, without constant
        r_slopes = restriction[:-1]
        rb = r_slopes @ res1.params
        wald = rb @ np.linalg.solve(r_slopes @ res1.cov_params() @ r_slopes.T, rb)
        res_f = res1.f_test(r_slopes)
        assert_allclose(res_f.fvalue, wald / r_slopes.shape[0], rtol=1e-10)
        res_w = res1.wald_test(r_slopes, use_f=False, scalar=True)
        assert_allclose(res_w.statistic, wald, rtol=1e-10)

    @pytest.mark.smoke
    def test_summary(self):
        res1 = self.res1
        summ = res1.summary()
        # len + 1 is for header line
        assert_equal(len(summ.tables[1]), len(res1.params) + 1)

    def test_use_t(self):
        # Copy to avoid cache
        res1 = copy.deepcopy(self.res1)
        res1.use_t = True
        summ = res1.summary()
        assert "P>|t|" in str(summ)
        assert "P>|z|" not in str(summ)


class CheckGMMOnestep(CheckGMM):
    # Stata's one-step weight matrix is the inverse of s2 * Z'Z / nobs, where
    # s2 is the mean squared residual at the estimate. The estimate does not
    # depend on s2, the objective function and the J statistic do.

    def test_other(self):
        res1, res2 = self.res1, self.res2
        s2 = np.mean(res1.resid**2)
        assert_allclose(res1.q / s2, res2.Q, rtol=1e-5)
        assert_allclose(res1.jval / s2, res2.J, rtol=1e-5)
        df = instrument.shape[1] - exog.shape[1]
        jval, jpval, jdf = res1.jtest()
        assert_allclose(jval, res1.jval, rtol=1e-13)
        assert_allclose(jpval, stats.chi2.sf(res1.jval, df), rtol=1e-13)
        assert_equal(jdf, df)

    def test_bse_other(self):
        res1, res2 = self.res1, self.res2
        # Stata's robust bse after one step are the sandwich with the weight
        # matrix of the first step and uncentered moment conditions
        moms = res1.model.momcond(res1.params)
        gradmoms = res1.model.gradient_momcond(res1.params)
        cov = res1.calc_cov_params(
            moms, gradmoms, has_optimal_weights=False, wargs={"centered": False}
        )
        assert_allclose(np.sqrt(np.diag(cov)), res2.bse, rtol=1e-5)


class TestGMMSt1(CheckGMM):

    @classmethod
    def setup_class(cls):
        # cls.bse_tol = [5e-7, 5e-7]
        # compare to Stata default options, iterative GMM
        exog = exog_st  # with const at end
        start = OLS(endog, exog).fit().params
        nobs, k_instr = instrument.shape
        w0inv = np.dot(instrument.T, instrument) / nobs
        # w0 = np.linalg.inv(w0inv)

        mod = gmm.IVGMM(endog, exog, instrument)
        res10 = mod.fit(
            start,
            maxiter=10,
            inv_weights=w0inv,
            optim_method="bfgs",
            optim_args={"gtol": 1e-6, "disp": 0},
            wargs={"centered": False},
        )
        cls.res1 = res10

        from .results_gmm_griliches_iter import results

        cls.res2 = results


class TestGMMStTwostep(CheckGMM):
    # compares has_optimal_weights=True with Stata's has_optimal_weights=False

    @classmethod
    def setup_class(cls):
        # compare to Stata default options, twostep GMM
        cls.params_tol = [5e-5, 5e-6]
        cls.bse_tol = [5e-6, 5e-7]
        exog = exog_st  # with const at end
        start = OLS(endog, exog).fit().params
        nobs, k_instr = instrument.shape
        w0inv = np.dot(instrument.T, instrument) / nobs
        # w0 = np.linalg.inv(w0inv)

        mod = gmm.IVGMM(endog, exog, instrument)
        res10 = mod.fit(
            start,
            maxiter=2,
            inv_weights=w0inv,
            optim_method="bfgs",
            optim_args={"gtol": 1e-6, "disp": 0},
            wargs={"centered": False},
        )
        cls.res1 = res10

        from .results_gmm_griliches import results_twostep as results

        cls.res2 = results

    def test_get_bse(self):
        res1, res2 = self.res1, self.res2
        # Stata's robust standard errors after twostep are the sandwich with
        # the weight matrix of the second step
        bse = res1.get_bse(has_optimal_weights=False)
        assert_allclose(bse, res2.bse, rtol=1e-6)
        assert_allclose(res1.get_bse(), res1.bse, rtol=1e-13)

        # with use_weights=True, the inverse of the weight matrix of the
        # second step is the covariance of the moment conditions
        nobs = instrument.shape[0]
        grad = -instrument.T @ exog_st / nobs
        cov = np.linalg.inv(grad.T @ res1.weights @ grad) / nobs
        bse_weights = np.sqrt(np.diag(cov))
        assert_allclose(res1.get_bse(use_weights=True), bse_weights, rtol=1e-6)
        bse = res1.get_bse(use_weights=True, has_optimal_weights=False)
        assert_allclose(bse, bse_weights, rtol=1e-6)
        # the weight matrix of the first step, the inverse of Z'Z / nobs
        w0 = np.linalg.inv(instrument.T @ instrument / nobs)
        mom = instrument * (endog - exog_st @ res1.params)[:, None]
        s = mom.T @ mom / nobs
        gwg_inv = np.linalg.inv(grad.T @ w0 @ grad)
        cov = gwg_inv @ grad.T @ w0 @ s @ w0 @ grad @ gwg_inv / nobs
        bse = res1.get_bse(weights=w0, has_optimal_weights=False)
        assert_allclose(bse, np.sqrt(np.diag(cov)), rtol=1e-6)
        # another weights method: homoskedastic covariance of the moments
        resid = endog - exog_st @ res1.params
        s_iid = instrument.T @ instrument / nobs * (resid @ resid) / nobs
        cov = np.linalg.inv(grad.T @ np.linalg.solve(s_iid, grad)) / nobs
        bse = res1.get_bse(weights_method="iid", wargs={"centered": False})
        assert_allclose(bse, np.sqrt(np.diag(cov)), rtol=1e-6)


class TestGMMStTwostepNO(CheckGMM):
    # with Stata default `has_optimal_weights=False`

    @classmethod
    def setup_class(cls):
        # compare to Stata default options, twostep GMM
        cls.params_tol = [5e-5, 5e-6]
        cls.bse_tol = [1e-6, 5e-5]
        exog = exog_st  # with const at end
        start = OLS(endog, exog).fit().params
        nobs, k_instr = instrument.shape
        w0inv = np.dot(instrument.T, instrument) / nobs
        # w0 = np.linalg.inv(w0inv)

        mod = gmm.IVGMM(endog, exog, instrument)
        res10 = mod.fit(
            start,
            maxiter=2,
            inv_weights=w0inv,
            optim_method="bfgs",
            optim_args={"gtol": 1e-6, "disp": 0},
            wargs={"centered": False},
            has_optimal_weights=False,
        )
        cls.res1 = res10

        from .results_gmm_griliches import results_twostep as results

        cls.res2 = results


class TestGMMStOnestep(CheckGMMOnestep):

    @classmethod
    def setup_class(cls):
        # compare to Stata default options, onestep GMM
        cls.params_tol = [5e-4, 5e-5]
        cls.bse_tol = [7e-3, 5e-4]
        exog = exog_st  # with const at end
        start = OLS(endog, exog).fit().params
        nobs, k_instr = instrument.shape
        w0inv = np.dot(instrument.T, instrument) / nobs
        # w0 = np.linalg.inv(w0inv)

        mod = gmm.IVGMM(endog, exog, instrument)
        res = mod.fit(
            start,
            maxiter=0,
            inv_weights=w0inv,
            optim_method="bfgs",
            optim_args={"gtol": 1e-6, "disp": 0},
        )
        cls.res1 = res

        from .results_gmm_griliches import results_onestep as results

        cls.res2 = results


class TestGMMStOnestepNO(CheckGMMOnestep):
    # matches Stats's defaults wargs={'centered':False}, has_optimal_weights=False

    @classmethod
    def setup_class(cls):
        # compare to Stata default options, onestep GMM
        cls.params_tol = [1e-5, 1e-6]
        cls.bse_tol = [5e-6, 5e-7]
        exog = exog_st  # with const at end
        start = OLS(endog, exog).fit().params
        nobs, k_instr = instrument.shape
        w0inv = np.dot(instrument.T, instrument) / nobs
        # w0 = np.linalg.inv(w0inv)

        mod = gmm.IVGMM(endog, exog, instrument)
        res = mod.fit(
            start,
            maxiter=0,
            inv_weights=w0inv,
            optim_method="bfgs",
            optim_args={"gtol": 1e-6, "disp": 0},
            wargs={"centered": False},
            has_optimal_weights=False,
        )
        cls.res1 = res

        from .results_gmm_griliches import results_onestep as results

        cls.res2 = results


class TestGMMStOneiter(CheckGMMOnestep):

    @classmethod
    def setup_class(cls):
        # compare to Stata default options, onestep GMM
        # this uses maxiter=1, one iteration in loop
        cls.params_tol = [5e-4, 5e-5]
        cls.bse_tol = [7e-3, 5e-4]
        exog = exog_st  # with const at end
        start = OLS(endog, exog).fit().params
        nobs, k_instr = instrument.shape
        w0inv = np.dot(instrument.T, instrument) / nobs
        # w0 = np.linalg.inv(w0inv)

        mod = gmm.IVGMM(endog, exog, instrument)
        res = mod.fit(
            start,
            maxiter=1,
            inv_weights=w0inv,
            optim_method="bfgs",
            optim_args={"gtol": 1e-6, "disp": 0},
        )
        cls.res1 = res

        from .results_gmm_griliches import results_onestep as results

        cls.res2 = results


class TestGMMStOneiterNO(CheckGMMOnestep):

    @classmethod
    def setup_class(cls):
        # compare to Stata default options, onestep GMM
        # this uses maxiter=1, one iteration in loop
        cls.params_tol = [1e-5, 1e-6]
        cls.bse_tol = [5e-6, 5e-7]
        exog = exog_st  # with const at end
        start = OLS(endog, exog).fit().params
        nobs, k_instr = instrument.shape
        w0inv = np.dot(instrument.T, instrument) / nobs
        # w0 = np.linalg.inv(w0inv)

        mod = gmm.IVGMM(endog, exog, instrument)
        res = mod.fit(
            start,
            maxiter=1,
            inv_weights=w0inv,
            optim_method="bfgs",
            optim_args={"gtol": 1e-6, "disp": 0},
            wargs={"centered": False},
            has_optimal_weights=False,
        )
        cls.res1 = res

        from .results_gmm_griliches import results_onestep as results

        cls.res2 = results



# ------------ Crosscheck subclasses


class TestGMMStOneiterNO_Linear(CheckGMMOnestep):

    @classmethod
    def setup_class(cls):
        # compare to Stata default options, onestep GMM
        # this uses maxiter=1, one iteration in loop
        cls.params_tol = [5e-9, 1e-9]
        cls.bse_tol = [5e-10, 1e-10]
        exog = exog_st  # with const at end
        start = OLS(endog, exog).fit().params
        nobs, k_instr = instrument.shape
        w0inv = np.dot(instrument.T, instrument) / nobs
        # w0 = np.linalg.inv(w0inv)

        mod = gmm.LinearIVGMM(endog, exog, instrument)
        res = mod.fit(
            start,
            maxiter=1,
            inv_weights=w0inv,
            optim_method="bfgs",
            optim_args={"gtol": 1e-8, "disp": 0},
            wargs={"centered": False},
            has_optimal_weights=False,
        )
        cls.res1 = res

        mod = gmm.IVGMM(endog, exog, instrument)
        res = mod.fit(
            start,
            maxiter=1,
            inv_weights=w0inv,
            optim_method="bfgs",
            optim_args={"gtol": 1e-6, "disp": 0},
            wargs={"centered": False},
            has_optimal_weights=False,
        )
        cls.res3 = res

        from .results_gmm_griliches import results_onestep as results

        cls.res2 = results

    def test_ivgmm(self):
        # the same estimate by IVGMM
        assert_allclose(self.res1.params, self.res3.params, rtol=1e-5)
        assert_allclose(self.res1.bse, self.res3.bse, rtol=1e-5)


class TestGMMStOneiterNO_Nonlinear(CheckGMMOnestep):

    @classmethod
    def setup_class(cls):
        # compare to Stata default options, onestep GMM
        # this uses maxiter=1, one iteration in loop
        cls.params_tol = [5e-5, 5e-6]
        cls.bse_tol = [5e-6, 5e-6]
        exog = exog_st  # with const at end
        start = OLS(endog, exog).fit().params
        nobs, k_instr = instrument.shape
        w0inv = np.dot(instrument.T, instrument) / nobs
        # w0 = np.linalg.inv(w0inv)

        def func(params, exog):
            return np.dot(exog, params)

        mod = gmm.NonlinearIVGMM(endog, exog, instrument, func)
        res = mod.fit(
            start,
            maxiter=1,
            inv_weights=w0inv,
            optim_method="bfgs",
            optim_args={"gtol": 1e-8, "disp": 0},
            wargs={"centered": False},
            has_optimal_weights=False,
        )
        cls.res1 = res

        mod = gmm.IVGMM(endog, exog, instrument)
        res = mod.fit(
            start,
            maxiter=1,
            inv_weights=w0inv,
            optim_method="bfgs",
            optim_args={"gtol": 1e-6, "disp": 0},
            wargs={"centered": False},
            has_optimal_weights=False,
        )
        cls.res3 = res

        from .results_gmm_griliches import results_onestep as results

        cls.res2 = results

    def test_ivgmm(self):
        # the same estimate by IVGMM
        assert_allclose(self.res1.params, self.res3.params, rtol=1e-5)
        assert_allclose(self.res1.bse, self.res3.bse, rtol=1e-5)

    def test_score(self):
        params = self.res1.params * 1.1
        weights = self.res1.weights
        sc1 = self.res1.model.score(params, weights)
        sc2 = super(self.res1.model.__class__, self.res1.model).score(params, weights)
        assert_allclose(sc1, sc2, rtol=1e-6, atol=0)
        assert_allclose(sc1, sc2, rtol=0, atol=1e-7)

        # score at optimum
        sc1 = self.res1.model.score(self.res1.params, weights)
        assert_allclose(sc1, np.zeros(len(params)), rtol=0, atol=1e-8)


class TestGMMStOneiterOLS_Linear(CheckGMM):

    @classmethod
    def setup_class(cls):
        # replicating OLS by GMM - high agreement
        cls.params_tol = [1e-11, 1e-12]
        cls.bse_tol = [1e-12, 1e-12]
        exog = exog_st  # with const at end
        res_ols = OLS(endog, exog).fit()
        # Note: start is irrelevant but required
        start = np.ones(len(res_ols.params))
        nobs, k_instr = instrument.shape
        w0inv = np.dot(exog.T, exog) / nobs
        # w0 = np.linalg.inv(w0inv)

        mod = gmm.LinearIVGMM(endog, exog, exog)
        res = mod.fit(
            start,
            maxiter=0,
            inv_weights=w0inv,
            # optim_method='bfgs', optim_args={'gtol':1e-6, 'disp': 0},
            optim_args={"disp": 0},
            weights_method="iid",
            wargs={"centered": False, "ddof": "k_params"},
            has_optimal_weights=True,
        )

        # fix use of t distribution see #2495 comment
        res.use_t = True
        res.df_resid = res.nobs - len(res.params)
        cls.res1 = res

        # from .results_gmm_griliches import results_onestep as results
        # cls.res2 = results
        cls.res2 = res_ols

    def test_other(self):
        # exactly identified, the moment conditions are zero at the estimate
        # (atol: q is of the order of the squared machine precision)
        assert_allclose(self.res1.q, 0, atol=1e-20)
        assert_equal(self.res1.jtest()[2], 0)


# ------------------


class TestGMMSt2:
    # this looks like an old version, trying out different comparisons
    # of options with Stats

    @classmethod
    def setup_class(cls):
        # compare to Stata default options, iterative GMM
        exog = exog_st  # with const at end
        start = OLS(endog, exog).fit().params
        nobs, k_instr = instrument.shape
        w0inv = np.dot(instrument.T, instrument) / nobs
        # w0 = np.linalg.inv(w0inv)

        mod = gmm.IVGMM(endog, exog, instrument)
        res = mod.fit(
            start,
            maxiter=2,
            inv_weights=w0inv,
            wargs={"ddof": 0, "centered": False},
            optim_method="bfgs",
            optim_args={"gtol": 1e-6, "disp": 0},
        )
        cls.res1 = res

        from .results_ivreg2_griliches import results_gmm2s_robust as results

        cls.res2 = results

        # TODO: remove after testing, compare bse from 1 iteration
        # see test_basic
        mod = gmm.IVGMM(endog, exog, instrument)
        res = mod.fit(
            start,
            maxiter=1,
            inv_weights=w0inv,
            wargs={"ddof": 0, "centered": False},
            optim_method="bfgs",
            optim_args={"gtol": 1e-6, "disp": 0},
        )
        cls.res3 = res

    def test_basic(self):
        res1, res2 = self.res1, self.res2
        # test both absolute and relative difference
        assert_allclose(res1.params, res2.params, rtol=5e-05, atol=0)
        assert_allclose(res1.params, res2.params, rtol=0, atol=5e-06)

        # ivreg2's two-step robust bse use the weight matrix of the second
        # step, i.e. the covariance of the moment conditions at the first
        # step estimate, as the bse after one iteration do. The default bse
        # use the covariance at the final estimate and differ by 1%.
        assert_allclose(self.res3.bse, res2.bse, rtol=5e-05, atol=0)
        assert_allclose(self.res3.bse, res2.bse, rtol=0, atol=5e-06)

        assert_allclose(res1.params / self.res3.bse, res2.tvalues, rtol=1e-4)


class CheckIV2SLS:

    def test_basic(self):
        res1, res2 = self.res1, self.res2
        # test both absolute and relative difference
        assert_allclose(res1.params, res2.params, rtol=1e-9, atol=0)
        assert_allclose(res1.params, res2.params, rtol=0, atol=1e-10)

        assert_allclose(res1.bse, res2.bse, rtol=1e-10, atol=0)
        assert_allclose(res1.bse, res2.bse, rtol=0, atol=1e-11)

        assert_allclose(res1.tvalues, res2.tvalues, rtol=5e-10, atol=0)

    def test_other(self):
        res1, res2 = self.res1, self.res2
        assert_allclose(res1.rsquared, res2.r2, rtol=1e-7, atol=0)
        assert_allclose(res1.rsquared_adj, res2.r2_a, rtol=1e-7, atol=0)

        # TODO: why is fvalue different, IV2SLS uses inherited linear
        assert_allclose(res1.fvalue, res2.F, rtol=1e-10, atol=0)
        assert_allclose(res1.f_pvalue, res2.Fp, rtol=1e-8, atol=0)
        assert_allclose(np.sqrt(res1.mse_resid), res2.rmse, rtol=1e-10, atol=0)
        assert_allclose(res1.ssr, res2.rss, rtol=1e-10, atol=0)
        assert_allclose(res1.uncentered_tss, res2.yy, rtol=1e-10, atol=0)
        assert_allclose(res1.centered_tss, res2.yyc, rtol=1e-10, atol=0)
        assert_allclose(res1.ess, res2.mss, rtol=1e-9, atol=0)

        assert_equal(res1.df_model, res2.df_m)
        assert_equal(res1.df_resid, res2.df_r)

        # TODO: llf raise NotImplementedError
        # assert_allclose(res1.llf, res2.ll, rtol=1e-10, atol=0)

    def test_hypothesis(self):
        res1, res2 = self.res1, self.res2
        restriction = np.eye(len(res1.params))
        res_t = res1.t_test(restriction)
        assert_allclose(res_t.tvalue, res1.tvalues, rtol=1e-12, atol=0)
        assert_allclose(res_t.pvalue, res1.pvalues, rtol=1e-12, atol=0)
        res_f = res1.f_test(restriction[:-1])  # without constant
        # TODO res1.fvalue problem, see issue #1104
        assert_allclose(res_f.fvalue, res1.fvalue, rtol=1e-12, atol=0)
        assert_allclose(res_f.pvalue, res1.f_pvalue, rtol=1e-10, atol=0)
        assert_allclose(res_f.fvalue, res2.F, rtol=1e-10, atol=0)
        assert_allclose(res_f.pvalue, res2.Fp, rtol=1e-08, atol=0)

    def test_hausman(self):
        res1, res2 = self.res1, self.res2
        hausm = res1.spec_hausman()
        # hausman uses se2 = ssr / nobs, no df correction
        assert_allclose(hausm[0], res2.hausman["DWH"], rtol=1e-11, atol=0)
        assert_allclose(hausm[1], res2.hausman["DWHp"], rtol=1e-10, atol=1e-25)

    @pytest.mark.smoke
    def test_summary(self):
        res1 = self.res1
        summ = res1.summary()
        assert_equal(len(summ.tables[1]), len(res1.params) + 1)


class TestIV2SLSSt1(CheckIV2SLS):

    @classmethod
    def setup_class(cls):
        exog = exog_st  # with const at end
        mod = gmm.IV2SLS(endog, exog, instrument)
        res = mod.fit()
        cls.res1 = res

        from .results_ivreg2_griliches import results_small as results

        cls.res2 = results

    # See GH #2720
    def test_input_dimensions(self):
        rs = np.random.RandomState(1234)
        x = rs.randn(200, 2)
        z = rs.randn(200)
        x[:, 0] = np.sqrt(0.5) * x[:, 0] + np.sqrt(0.5) * z
        z = np.column_stack((x[:, [1]], z[:, None]))
        e = np.sqrt(0.5) * rs.randn(200) + np.sqrt(0.5) * x[:, 0]

        y_1d = y = x[:, 0] + x[:, 1] + e
        y_2d = y[:, None]
        y_series = pd.Series(y)
        y_df = pd.DataFrame(y_series)
        x_1d = x[:, 0]
        x_2d = x
        x_df = pd.DataFrame(x)
        x_df_single = x_df.iloc[:, [0]]
        x_series = x_df.iloc[:, 0]
        z_2d = z
        z_series = pd.Series(z[:, 1])
        z_1d = z_series.values
        z_df = pd.DataFrame(z)

        ys = (y_df, y_series, y_2d, y_1d)
        xs = (x_2d, x_1d, x_df_single, x_df, x_series)
        zs = (z_1d, z_2d, z_series, z_df)
        res2 = gmm.IV2SLS(y_1d, x_2d, z_2d).fit()
        res1 = gmm.IV2SLS(y_1d, x_1d, z_1d).fit()
        res1_2sintr = gmm.IV2SLS(y_1d, x_1d, z_2d).fit()

        for _y in ys:
            for _x in xs:
                for _z in zs:
                    x_1d = np.size(_x) == _x.shape[0]
                    z_1d = np.size(_z) == _z.shape[0]
                    if z_1d and not x_1d:
                        continue
                    res = gmm.IV2SLS(_y, _x, _z).fit()
                    if z_1d:
                        assert_allclose(res.params, res1.params)
                    elif x_1d and not z_1d:
                        assert_allclose(res.params, res1_2sintr.params)
                    else:
                        assert_allclose(res.params, res2.params)


@pytest.mark.parametrize("missing", ["none", "drop"])
def test_ivgmm_pandas(missing):
    # pandas input gives the same results as ndarray input, without warnings
    xnames = [f"x{i}" for i in range(exog.shape[1])]
    znames = [f"z{i}" for i in range(instrument.shape[1])]
    kwds = dict(maxiter=2, optim_args={"gtol": 1e-8, "disp": 0})
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        mod = gmm.IVGMM(
            pd.Series(endog, name="y"),
            pd.DataFrame(exog, columns=xnames),
            pd.DataFrame(instrument, columns=znames),
            missing=missing,
        )
        res_pd = mod.fit(**kwds)
    res = gmm.IVGMM(endog, exog, instrument).fit(**kwds)
    assert isinstance(res_pd.model.instrument, np.ndarray)
    assert_allclose(res_pd.params, res.params, rtol=1e-10)
    assert_allclose(res_pd.bse, res.bse, rtol=1e-10)
    assert_allclose(res_pd.jval, res.jval, rtol=1e-10)
    assert_equal(res_pd.model.exog_names, xnames)
    assert "x11" in res_pd.summary().as_text()


def test_noconstant():
    exog = exog_st[:, :-1]  # with const removed at end

    mod = gmm.IV2SLS(endog, exog, instrument)
    res = mod.fit()

    assert_equal(res.fvalue, np.nan)
    # smoke test
    summ = res.summary()
    assert_equal(len(summ.tables[1]), len(res.params) + 1)


def test_gmm_basic():
    # this currently tests mainly the param names, exog_names
    # see #4340
    cd = np.array(
        [
            1.5,
            1.5,
            1.7,
            2.2,
            2.0,
            1.8,
            1.8,
            2.2,
            1.9,
            1.6,
            1.8,
            2.2,
            2.0,
            1.5,
            1.1,
            1.5,
            1.4,
            1.7,
            1.42,
            1.9,
        ]
    )
    dcd = np.array(
        [
            0,
            0.2,
            0.5,
            -0.2,
            -0.2,
            0,
            0.4,
            -0.3,
            -0.3,
            0.2,
            0.4,
            -0.2,
            -0.5,
            -0.4,
            0.4,
            -0.1,
            0.3,
            -0.28,
            0.48,
            0.2,
        ]
    )
    inst = np.column_stack((np.ones(len(cd)), cd))

    class GMMbase(gmm.GMM):
        def momcond(self, params):
            p0, p1, p2, p3 = params
            endog = self.endog[:, None]
            exog = self.exog
            inst = self.instrument

            mom0 = (endog - p0 - p1 * exog) * inst
            mom1 = ((endog - p0 - p1 * exog) ** 2 - p2 * (exog ** (2 * p3)) / 12) * inst
            g = np.column_stack((mom0, mom1))
            return g

    beta0 = np.array([0.1, 0.1, 0.01, 1])
    res = GMMbase(endog=dcd, exog=cd, instrument=inst, k_moms=4, k_params=4).fit(
        beta0, optim_args={"disp": 0}
    )
    summ = res.summary()
    assert_equal(len(summ.tables[1]), len(res.params) + 1)
    pnames = [f"p{i:2d}" for i in range(len(res.params))]
    assert_equal(res.model.exog_names, pnames)

    # check set_param_names method
    mod = GMMbase(endog=dcd, exog=cd, instrument=inst, k_moms=4, k_params=4)
    # use arbitrary names
    pnames = ["beta", "gamma", "psi", "phi"]
    mod.set_param_names(pnames)
    res = mod.fit(beta0, optim_args={"disp": 0})
    assert_equal(res.model.exog_names, pnames)
    assert "gamma" in res.summary().as_text()


def _params_2sls_griliches():
    # two-stage least squares in closed form, the GMM estimate with weight
    # matrix inv(Z'Z / nobs)
    xhat = instrument @ np.linalg.lstsq(instrument, exog, rcond=None)[0]
    return np.linalg.lstsq(xhat, endog, rcond=None)[0]


def test_ivgmm_instrument_length():
    with pytest.raises(ValueError, match="instrument is not the same length"):
        gmm.IVGMM(endog, exog, instrument[:-1])


def test_set_param_names():
    mod = gmm.IVGMM(endog, exog, instrument)
    names = [f"b{i}" for i in range(exog.shape[1])]
    with pytest.raises(ValueError, match="param_names has the wrong length"):
        mod.set_param_names(names[:-1])
    with pytest.raises(ValueError, match="param_names has the wrong length"):
        mod.set_param_names(names, k_params=exog.shape[1] + 1)
    assert_equal(mod.k_params, exog.shape[1] + 1)
    mod.set_param_names(names, k_params=exog.shape[1])
    assert_equal(mod.k_params, exog.shape[1])
    res = mod.fit(maxiter=0, optim_args={"gtol": 1e-8, "disp": 0})
    assert_equal(res.model.exog_names, names)


@pytest.mark.parametrize("inv_weights", [None, "zz"])
def test_fit_onestep_start_weights(inv_weights):
    # without inv_weights, the one-step weight matrix of IVGMM is
    # inv(Z'Z / nobs), the estimate is 2SLS
    nobs = instrument.shape[0]
    if inv_weights == "zz":
        inv_weights = instrument.T @ instrument / nobs
    mod = gmm.IVGMM(endog, exog, instrument)
    res = mod.fit(
        maxiter=0, inv_weights=inv_weights, optim_args={"gtol": 1e-8, "disp": 0}
    )
    assert_allclose(res.params, _params_2sls_griliches(), rtol=1e-5)
    assert_allclose(
        res.weights, np.linalg.inv(instrument.T @ instrument / nobs), rtol=1e-10
    )


def test_fitgmm_defaults():
    # the weight matrix is start_weights(inv=False), the optimizer bfgs
    mod = gmm.IVGMM(endog, exog, instrument)
    start = OLS(endog, exog).fit().params
    params = mod.fitgmm(start, optim_args={"gtol": 1e-8, "disp": 0})
    assert_allclose(params, _params_2sls_griliches(), rtol=1e-5)
    with pytest.raises(ValueError, match="optimizer method not available"):
        mod.fitgmm(start, optim_method="newton")


def test_fit_nonlinear_fitstart():
    # NonlinearIVGMM starts at zeros by default
    def func(params, exog):
        return exog @ params

    mod = gmm.NonlinearIVGMM(endog, exog, instrument, func)
    assert_equal(mod.fitstart(), np.zeros(exog.shape[1]))
    res = mod.fit(maxiter=0, optim_args={"gtol": 1e-8, "disp": 0})
    assert_allclose(res.params, _params_2sls_griliches(), rtol=1e-5)
    x_new = exog[:5] * 2
    assert_allclose(mod.predict(res.params, exog=x_new), x_new @ res.params)


def test_ivgmm_results_resid():
    mod = gmm.IVGMM(endog, exog, instrument)
    res = mod.fit(maxiter=0, optim_args={"gtol": 1e-8, "disp": 0})
    resid = endog - exog @ res.params
    assert_allclose(res.fittedvalues, exog @ res.params, rtol=1e-13)
    assert_allclose(mod.predict(res.params, exog=exog[:5]), exog[:5] @ res.params)
    assert_allclose(res.resid, resid, rtol=1e-12)
    assert_allclose(res.ssr, resid @ resid, rtol=1e-12)


@pytest.mark.parametrize("centered", [True, False])
@pytest.mark.parametrize("ddof", [None, "k_params", 3])
def test_calc_weightmatrix_iid(centered, ddof):
    # homoskedastic: Z'Z / nobs times the variance of the error term
    mod = gmm.IVGMM(endog, exog, instrument)
    params = _params_2sls_griliches()
    moms = mod.momcond(params)
    nobs, k_params = exog.shape
    wargs = {"centered": centered}
    divisor = nobs
    if ddof is not None:
        wargs["ddof"] = ddof
        divisor = nobs - (k_params if ddof == "k_params" else ddof)
    w = mod.calc_weightmatrix(
        moms, weights_method="iid", wargs=wargs, params=params
    )
    u = endog - exog @ params
    if centered:
        u = u - u.mean()
    expected = instrument.T @ instrument / nobs * (u @ u) / divisor
    assert_allclose(w, expected, rtol=1e-10)


def test_calc_weightmatrix_flatkernel_maxlag():
    mod = gmm.IVGMM(endog, exog, instrument)
    moms = mod.momcond(_params_2sls_griliches())
    with pytest.raises(ValueError, match="flatkernel requires maxlag"):
        mod.calc_weightmatrix(moms, weights_method="flatkernel")


@pytest.mark.parametrize("centered", [True, False])
def test_gradient_momcond(centered):
    # moment conditions Z * (y - X b), the derivative of their mean is
    # -Z'X / nobs; centered refers to the finite differences
    mod = gmm.IVGMM(endog, exog, instrument)
    grad = mod.gradient_momcond(_params_2sls_griliches(), centered=centered)
    expected = -instrument.T @ exog / instrument.shape[0]
    # atol: zero entries are computed with finite differences
    assert_allclose(grad, expected, rtol=1e-6, atol=1e-10)


class TestGMMResultsGriliches:
    # two-step GMM with uncentered weights

    @classmethod
    def setup_class(cls):
        kwds = dict(
            maxiter=2, optim_args={"gtol": 1e-8, "disp": 0}, wargs={"centered": False}
        )
        cls.res = gmm.IVGMM(endog, exog, instrument).fit(**kwds)
        # drop one excluded instrument (mrt), still overidentified
        cls.res_sub = gmm.IVGMM(endog, exog, instrument[:, :-1]).fit(**kwds)

    def test_jtest(self):
        res = self.res
        df = instrument.shape[1] - exog.shape[1]
        jval, jpval, jdf = res.jtest()
        nobs = instrument.shape[0]
        mom = instrument * (endog - exog @ res.params)[:, None]
        gbar = mom.mean(0)
        assert_allclose(jval, nobs * gbar @ res.weights @ gbar, rtol=1e-10)
        assert_allclose(jpval, stats.chi2.sf(jval, df), rtol=1e-12)
        assert_equal(jdf, df)

    def test_compare_j(self):
        res, res_sub = self.res, self.res_sub
        jdiff = res.jval - res_sub.jval
        jstat, pval, df = res.compare_j(res_sub)
        assert_allclose(jstat, jdiff, rtol=1e-13)
        assert_allclose(pval, stats.chi2.sf(jdiff, 1), rtol=1e-12)
        assert_equal(df, 1)
        # the order of the models does not matter
        assert_allclose(res_sub.compare_j(res), (jstat, pval, df), rtol=1e-13)

    def test_bse(self):
        res = self.res
        assert_allclose(res.bse_, res.bse, rtol=1e-13)
        assert_allclose(res.get_bse(), res.bse, rtol=1e-13)

    def test_summary(self):
        res = self.res
        xnames = [f"x{i}" for i in range(exog.shape[1])]
        smry = res.summary(yname="lw", xname=xnames, title="My title", alpha=0.1)
        text = smry.as_text()
        assert "My title" in text
        assert "lw" in text
        assert "x12" in text
        assert "[0.05" in text
        jval, jpval, _ = res.jtest()
        assert f"{jval:#8.4g}" in text
        assert "IVGMM Results" in res.summary().as_text()


def _linear_ivgmm_fit():
    rs = np.random.RandomState(0)
    n = 100
    x = np.column_stack((np.ones(n), rs.normal(size=n)))
    beta = np.array([1.0, 2.0])
    y = x.dot(beta) + rs.normal(size=n)
    mod = gmm.IVGMM(y, x, x)
    res = mod.fit(maxiter=2, optim_args={"gtol": 1e-10, "disp": 0})
    return mod, res


def test_calc_weightmatrix_cov():
    mod, res = _linear_ivgmm_fit()
    moms = mod.momcond(res.params)
    nobs = moms.shape[0]

    w = mod.calc_weightmatrix(moms, weights_method="cov")
    assert_allclose(w, np.dot(moms.T, moms) / nobs)
    assert_allclose(w, w.T)

    w_kparams = mod.calc_weightmatrix(
        moms, weights_method="cov", wargs={"ddof": "k_params"}
    )
    assert_allclose(w_kparams, np.dot(moms.T, moms) / (nobs - mod.k_params))


@pytest.mark.parametrize(
    "wargs", [(), {"centered": True}, {"centered": False}], ids=str
)
def test_calc_weightmatrix_centered(wargs):
    # overidentified model: at the OLS estimate the moment conditions do not
    # have mean zero, so centering changes the weight matrix
    mod = gmm.IVGMM(endog, exog, instrument)
    moms = mod.momcond(OLS(endog, exog).fit().params)
    nobs = moms.shape[0]

    w = mod.calc_weightmatrix(moms, weights_method="cov", wargs=wargs)
    if wargs and not wargs["centered"]:
        expected = moms.T @ moms / nobs
    else:
        # each moment condition is centered on its own mean
        expected = np.cov(moms, rowvar=False, bias=True)
    assert_allclose(w, expected, rtol=1e-10)


def test_calc_weightmatrix_hac_is_symmetric():
    # hac uses sandwich_covariance.S_hac_simple, which explicitly
    # symmetrizes each lagged term (`s + s.T`), unlike "flatkernel" below.
    mod, res = _linear_ivgmm_fit()
    moms = mod.momcond(res.params)

    w = mod.calc_weightmatrix(moms, weights_method="hac", wargs={"maxlag": 2})
    assert_allclose(w, w.T)


@pytest.mark.parametrize("kernel", [None, "bartlett", "uniform"])
def test_calc_weightmatrix_hac(kernel):
    mod = gmm.IVGMM(endog, exog, instrument)
    moms = mod.momcond(OLS(endog, exog).fit().params)
    nobs = moms.shape[0]
    with pytest.raises(ValueError, match="hac requires maxlag"):
        mod.calc_weightmatrix(moms, weights_method="hac")

    wargs = {"maxlag": 2, "centered": False}
    # a kernel is a function of maxlag that returns the weights of lags 0 to
    # maxlag
    if kernel == "bartlett":
        wargs["kernel"] = lambda nlags: 1 - np.arange(nlags + 1) / (nlags + 1)
    elif kernel == "uniform":
        wargs["kernel"] = lambda nlags: np.ones(nlags + 1)
    wargs_orig = wargs.copy()
    w = mod.calc_weightmatrix(moms, weights_method="hac", wargs=wargs)
    assert_equal(wargs, wargs_orig)

    # Newey-West with the Bartlett kernel by default
    expected = moms.T @ moms / nobs
    for lag in (1, 2):
        cov_lag = moms[lag:].T @ moms[:-lag] / nobs
        weight = 1.0 if kernel == "uniform" else 1 - lag / 3
        expected += weight * (cov_lag + cov_lag.T)
    assert_allclose(w, expected, rtol=1e-10)


def test_fit_hac_requires_maxlag():
    mod = gmm.IVGMM(endog, exog, instrument)
    with pytest.raises(ValueError, match="hac requires maxlag"):
        mod.fit(maxiter=2, weights_method="hac", optim_args={"disp": 0})


def test_calc_weightmatrix_invalid_method_raises():
    mod, res = _linear_ivgmm_fit()
    moms = mod.momcond(res.params)
    with pytest.raises(ValueError, match="weight method not available"):
        mod.calc_weightmatrix(moms, weights_method="bogus")


@pytest.mark.parametrize("centered", [True, False])
def test_calc_weightmatrix_flatkernel(centered):
    # truncated kernel: the sum of the autocovariances of the moment
    # conditions up to maxlag, each lag with its transpose
    mod = gmm.IVGMM(endog, exog, instrument)
    moms = mod.momcond(OLS(endog, exog).fit().params)
    nobs = moms.shape[0]
    wargs = {"maxlag": 2, "centered": centered}
    w = mod.calc_weightmatrix(moms, weights_method="flatkernel", wargs=wargs)

    moms_ = moms - moms.mean(0) if centered else moms
    expected = moms_.T @ moms_ / nobs
    for lag in (1, 2):
        cov_lag = sum(np.outer(moms_[t], moms_[t - lag]) for t in range(lag, nobs))
        expected += (cov_lag + cov_lag.T) / (nobs - lag)
    assert_allclose(w, expected, rtol=1e-10)
    assert_allclose(w, w.T, rtol=1e-13)


def test_fittedvalues():
    mod, res = _linear_ivgmm_fit()
    assert_allclose(res.fittedvalues, mod.exog.dot(res.params))


@pytest.mark.xfail(
    reason=(
        "BUG: DistQuantilesGMM can never be constructed. __init__ calls "
        "`self.results = GMMResults(model=self)` before `self.wargs` is "
        "set (wargs is normally only set later, inside fitonce()). "
        "GMMResults.__init__ immediately calls self._cov_params(), which "
        "does `kwds['wargs'] = self.wargs` and raises AttributeError. "
        "This is unconditional -- it happens for any distfn -- and the "
        "class's own source already has a '# TODO: something wrong with "
        "super' comment at the call site that triggers it."
    ),
    raises=AttributeError,
    strict=True,
)
def test_distquantilesgmm_construction():
    rs = np.random.RandomState(0)
    endog = rs.normal(5.0, 2.0, size=200)
    exog = np.ones((len(endog), 1))
    instrument = np.ones((len(endog), 1))
    gmm.DistQuantilesGMM(endog, exog, instrument, distfn=stats.norm)


@pytest.mark.parametrize(
    "name, args",
    [
        ("IV2SLS", (endog, exog, instrument)),
        ("LinearIVGMM", (endog, exog, instrument)),
        ("spec_hausman", (params, params, np.eye(13), 2 * np.eye(13))),
    ],
)
def test_deprecated(name, args):
    match = f"statsmodels.sandbox.regression.gmm.{name} is deprecated"
    with pytest.warns(FutureWarning, match=match) as record:
        getattr(gmm, name)(*args)
    # the warning points to the caller
    assert record[0].filename == __file__


def test_deprecated_distquantilesgmm():
    # known to fail after the warning, see the strict xfail test above
    match = "statsmodels.sandbox.regression.gmm.DistQuantilesGMM is not used"
    with pytest.warns(FutureWarning, match=match), pytest.raises(AttributeError):
        gmm.DistQuantilesGMM(endog, exog, instrument, distfn=stats.norm)
