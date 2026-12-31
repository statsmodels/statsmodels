"""Tests for quantile regression models."""

import itertools
from pathlib import Path
import warnings

import numpy as np
from numpy.testing import assert_allclose, assert_almost_equal, assert_equal
import pandas as pd
import pytest
import scipy.optimize
import scipy.stats

import statsmodels.api as sm
from statsmodels.base.model import GenericLikelihoodModel
from statsmodels.formula._manager import FormulaManager
from statsmodels.iolib.summary import Summary
from statsmodels.regression.quantile_regression import (
    QuantReg,
    QuantRegSmoothed,
    _max_step,
    _normal_solver,
    chamberlain,
    hall_sheather,
)
from statsmodels.tools.numdiff import approx_fprime
from statsmodels.tools.sm_exceptions import ConvergenceWarning, IterationLimitWarning

from .results.results_quantile_regression import (
    Rquantreg,
    biweight_bofinger,
    biweight_chamberlain,
    biweight_hsheather,
    cosine_bofinger,
    cosine_chamberlain,
    cosine_hsheather,
    epan2_bofinger,
    epan2_chamberlain,
    epan2_hsheather,
    epanechnikov_hsheather_q75,
    gaussian_bofinger,
    gaussian_chamberlain,
    gaussian_hsheather,
    parzen_bofinger,
    parzen_chamberlain,
    parzen_hsheather,
)

# Fits with the default bandwidth_scale warn that the bandwidth changed in
# 0.16.0; test_bandwidth_scale_default_warns checks the warning
pytestmark = pytest.mark.filterwarnings(
    "ignore:The kernel bandwidth of QuantReg:FutureWarning"
)

idx = ["income", "Intercept"]


class CheckModelResultsMixin:
    def test_params(self):
        assert_allclose(
            np.ravel(self.res1.params.loc[idx]), self.res2.table[:, 0], rtol=1e-3
        )

    def test_bse(self):
        assert_equal(self.res1.scale, 1)
        assert_allclose(
            np.ravel(self.res1.bse.loc[idx]), self.res2.table[:, 1], rtol=1e-3
        )

    def test_tvalues(self):
        assert_allclose(
            np.ravel(self.res1.tvalues.loc[idx]), self.res2.table[:, 2], rtol=1e-2
        )

    def test_pvalues(self):
        pvals_stata = scipy.stats.t.sf(self.res2.table[:, 2], self.res2.df_r)
        assert_allclose(np.ravel(self.res1.pvalues.loc[idx]), pvals_stata, rtol=1.1)

        # test that we use the t distribution for the p-values
        pvals_t = scipy.stats.t.sf(self.res1.tvalues, self.res2.df_r) * 2
        assert_allclose(np.ravel(self.res1.pvalues), pvals_t, rtol=1e-9, atol=1e-10)

    def test_conf_int(self):
        assert_allclose(
            self.res1.conf_int().loc[idx], self.res2.table[:, -2:], rtol=1e-3
        )

    def test_nobs(self):
        assert_allclose(self.res1.nobs, self.res2.N, rtol=1e-3)

    def test_df_model(self):
        assert_allclose(self.res1.df_model, self.res2.df_m, rtol=1e-3)

    def test_df_resid(self):
        assert_allclose(self.res1.df_resid, self.res2.df_r, rtol=1e-3)

    def test_prsquared(self):
        assert_allclose(self.res1.prsquared, self.res2.psrsquared, rtol=1e-3)

    def test_sparsity(self):
        assert_allclose(np.array(self.res1.sparsity), self.res2.sparsity, rtol=1e-3)

    def test_bandwidth(self):
        assert_allclose(np.array(self.res1.bandwidth), self.res2.kbwidth, rtol=1e-3)


d = {
    ("biw", "bofinger"): biweight_bofinger,
    ("biw", "chamberlain"): biweight_chamberlain,
    ("biw", "hsheather"): biweight_hsheather,
    ("cos", "bofinger"): cosine_bofinger,
    ("cos", "chamberlain"): cosine_chamberlain,
    ("cos", "hsheather"): cosine_hsheather,
    ("gau", "bofinger"): gaussian_bofinger,
    ("gau", "chamberlain"): gaussian_chamberlain,
    ("gau", "hsheather"): gaussian_hsheather,
    ("par", "bofinger"): parzen_bofinger,
    ("par", "chamberlain"): parzen_chamberlain,
    ("par", "hsheather"): parzen_hsheather,
    # ('rec','bofinger'): rectangle_bofinger,
    # ('rec','chamberlain'): rectangle_chamberlain,
    # ('rec','hsheather'): rectangle_hsheather,
    # ('tri','bofinger'): triangle_bofinger,
    # ('tri','chamberlain'): triangle_chamberlain,
    # ('tri','hsheather'): triangle_hsheather,
    ("epa", "bofinger"): epan2_bofinger,
    ("epa", "chamberlain"): epan2_chamberlain,
    ("epa", "hsheather"): epan2_hsheather,
    # ('epa2', 'bofinger'): epan2_bofinger,
    # ('epa2', 'chamberlain'): epan2_chamberlain,
    # ('epa2', 'hsheather'): epan2_hsheather
}


def setup_fun(kernel="gau", bandwidth="bofinger"):
    data = sm.datasets.engel.load_pandas().data

    mgr = FormulaManager()
    y, X = mgr.get_matrices("foodexp ~ income", data)
    statsm = QuantReg(y, X).fit(vcov="iid", kernel=kernel, bandwidth=bandwidth)
    stata = d[(kernel, bandwidth)]
    return statsm, stata


def test_fitted_residuals():
    data = sm.datasets.engel.load_pandas().data

    mgr = FormulaManager()
    y, X = mgr.get_matrices("foodexp ~ income", data)

    res = QuantReg(y, X).fit(q=0.1)
    # Note: maxabs relative error with fitted is 1.789e-09
    assert_almost_equal(np.array(res.fittedvalues), Rquantreg.fittedvalues, 5)
    assert_almost_equal(np.array(res.predict()), Rquantreg.fittedvalues, 5)
    assert_almost_equal(np.array(res.resid), Rquantreg.residuals, 5)


@pytest.mark.parametrize(
    "q, bse_r",
    [
        (0.25, [24.16391949, 0.02954882232]),
        (0.5, [30.21531585, 0.03731703545]),
        (0.75, [29.11875602, 0.03621606536]),
    ],
)
def test_robust_vcov_rquantreg(q, bse_r):
    # R quantreg 6.1:
    # data(engel)
    # summary(rq(foodexp ~ income, tau=q, data=engel), se="ker")
    data = sm.datasets.engel.load_pandas().data
    res = QuantReg.from_formula("foodexp ~ income", data).fit(q=q, kernel="gau")
    assert_allclose(res.bse.values, bse_r, rtol=1e-7)


# Written by results/generate_results_quantreg_kernels.R with the summary.rq
# code of R quantreg
KERNELS_R = pd.read_csv(
    Path(__file__).parent / "results" / "quantreg_kernels_r.csv",
    index_col=["q", "kernel", "bandwidth"],
)


@pytest.mark.parametrize("vcov", ["robust", "iid"])
@pytest.mark.parametrize("bandwidth", ["hsheather", "bofinger", "chamberlain"])
@pytest.mark.parametrize("kernel", ["gau", "epa", "biw", "cos", "par"])
@pytest.mark.parametrize("q", [0.1, 0.5, 0.75])
def test_kernel_bse_matches_r(q, kernel, bandwidth, vcov):
    data = sm.datasets.engel.load_pandas().data
    res = QuantReg.from_formula("foodexp ~ income", data).fit(
        q=q, vcov=vcov, kernel=kernel, bandwidth=bandwidth, bandwidth_scale="resid"
    )
    expected = KERNELS_R.loc[(q, kernel, bandwidth)]
    # IRLS stops at p_tol=1e-6; R solves the linear program exactly
    assert_allclose(res.params, expected[["const", "income"]], rtol=1e-6)
    assert_allclose(
        res.bse, expected[[f"{vcov}_const", f"{vcov}_income"]], rtol=2e-6
    )


def test_bandwidth_stata_quartiles():
    # Stata uses the 59th of the 235 ordered residuals as the lower quartile;
    # statsmodels interpolates, as R does. Stata 12: qreg foodexp income,
    # q(.75) vce(iid, kernel(epan2)), e(kbwidth) and e(sparsity)
    data = sm.datasets.engel.load_pandas().data
    res = QuantReg.from_formula("foodexp ~ income", data).fit(
        q=0.75, vcov="iid", bandwidth_scale="resid"
    )
    iqr = np.subtract(*np.percentile(res.resid, [75, 25]))
    iqr_stata = np.subtract(
        *np.percentile(res.resid, [75, 25], method="averaged_inverted_cdf")
    )
    kbwidth = res.bandwidth * iqr_stata / iqr
    assert_allclose(kbwidth, 59.62067927472172, rtol=1e-6)
    u = res.resid / kbwidth
    density = np.mean(np.where(np.abs(u) < 1, 0.75 * (1 - u**2), 0)) / kbwidth
    assert_allclose(1 / density, 223.784434936344, rtol=1e-6)


def test_robust_vcov_heteroskedastic():
    # the density of the errors at each observation depends on exog, so the
    # robust standard errors must differ from the iid ones also at q=0.5
    rng = np.random.default_rng(0)
    nobs = 2000
    x = rng.uniform(0, 2, size=nobs)
    exog = sm.add_constant(x)
    endog = 1 + x + (0.2 + x) * rng.standard_normal(nobs)
    res_robust = QuantReg(endog, exog).fit(q=0.5)
    res_iid = QuantReg(endog, exog).fit(q=0.5, vcov="iid")
    assert res_robust.bse[1] > 1.2 * res_iid.bse[1]


# R 4.6.2, quantreg 6.1:
# for (q in c(0.1, 0.25, 0.5)) for (n in c(50, 235))
#   print(c(bandwidth.rq(q, n, hs=TRUE), bandwidth.rq(q, n, hs=TRUE, alpha=0.1)))
R_HALL_SHEATHER = {
    (0.1, 50): (0.0939173906633611, 0.0835600699973112),
    (0.1, 235): (0.0560677849109995, 0.0498845634303277),
    (0.25, 50): (0.182649678466796, 0.162506856396575),
    (0.25, 235): (0.109040112954657, 0.0970150406293215),
    (0.5, 50): (0.263721693629313, 0.234638154060979),
    (0.5, 235): (0.157439331420237, 0.140076736170835),
}


@pytest.mark.parametrize("q, n", list(R_HALL_SHEATHER))
def test_hall_sheather_matches_r(q, n):
    h05, h10 = R_HALL_SHEATHER[(q, n)]
    assert_allclose(hall_sheather(n, q), h05, rtol=1e-12)
    assert_allclose(hall_sheather(n, q, alpha=0.1), h10, rtol=1e-12)
    # The bandwidth is symmetric in q around the median
    assert_allclose(hall_sheather(n, 1 - q), h05, rtol=1e-12)


def test_hall_sheather_array_q():
    q = np.array([0.1, 0.25, 0.5])
    expected = [R_HALL_SHEATHER[(qi, 50)][0] for qi in q]
    assert_allclose(hall_sheather(50, q), expected, rtol=1e-12)


@pytest.mark.parametrize("alpha, z", [(0.05, 1.959963984540054), (0.1, 1.6448536269514722)])
def test_chamberlain_closed_form(alpha, z):
    # Chamberlain (1994): z_{1 - alpha / 2} * sqrt(q (1 - q) / n), with the
    # normal quantiles typed in
    q = np.array([0.1, 0.25, 0.5, 0.9])
    n = 100
    expected = z * np.sqrt(q * (1 - q) / n)
    assert_allclose(chamberlain(n, q, alpha=alpha), expected, rtol=1e-12)
    if alpha == 0.05:
        assert_allclose(chamberlain(n, q), expected, rtol=1e-12)


class TestEpanechnikovHsheatherQ75(CheckModelResultsMixin):
    # Vincent Arel-Bundock also spot-checked q=.1
    @classmethod
    def setup_class(cls):
        data = sm.datasets.engel.load_pandas().data
        mgr = FormulaManager()
        y, X = mgr.get_matrices("foodexp ~ income", data)
        cls.res1 = QuantReg(y, X).fit(
            q=0.75, vcov="iid", kernel="epa", bandwidth="hsheather"
        )
        cls.res2 = epanechnikov_hsheather_q75


class TestEpanechnikovBofinger(CheckModelResultsMixin):
    @classmethod
    def setup_class(cls):
        cls.res1, cls.res2 = setup_fun("epa", "bofinger")


class TestEpanechnikovChamberlain(CheckModelResultsMixin):
    @classmethod
    def setup_class(cls):
        cls.res1, cls.res2 = setup_fun("epa", "chamberlain")


class TestEpanechnikovHsheather(CheckModelResultsMixin):
    @classmethod
    def setup_class(cls):
        cls.res1, cls.res2 = setup_fun("epa", "hsheather")


class TestGaussianBofinger(CheckModelResultsMixin):
    @classmethod
    def setup_class(cls):
        cls.res1, cls.res2 = setup_fun("gau", "bofinger")


class TestGaussianChamberlain(CheckModelResultsMixin):
    @classmethod
    def setup_class(cls):
        cls.res1, cls.res2 = setup_fun("gau", "chamberlain")


class TestGaussianHsheather(CheckModelResultsMixin):
    @classmethod
    def setup_class(cls):
        cls.res1, cls.res2 = setup_fun("gau", "hsheather")


class TestBiweightBofinger(CheckModelResultsMixin):
    @classmethod
    def setup_class(cls):
        cls.res1, cls.res2 = setup_fun("biw", "bofinger")


class TestBiweightChamberlain(CheckModelResultsMixin):
    @classmethod
    def setup_class(cls):
        cls.res1, cls.res2 = setup_fun("biw", "chamberlain")


class TestBiweightHsheather(CheckModelResultsMixin):
    @classmethod
    def setup_class(cls):
        cls.res1, cls.res2 = setup_fun("biw", "hsheather")


class TestCosineBofinger(CheckModelResultsMixin):
    @classmethod
    def setup_class(cls):
        cls.res1, cls.res2 = setup_fun("cos", "bofinger")


class TestCosineChamberlain(CheckModelResultsMixin):
    @classmethod
    def setup_class(cls):
        cls.res1, cls.res2 = setup_fun("cos", "chamberlain")


class TestCosineHsheather(CheckModelResultsMixin):
    @classmethod
    def setup_class(cls):
        cls.res1, cls.res2 = setup_fun("cos", "hsheather")


class TestParzeneBofinger(CheckModelResultsMixin):
    @classmethod
    def setup_class(cls):
        cls.res1, cls.res2 = setup_fun("par", "bofinger")


class TestParzeneChamberlain(CheckModelResultsMixin):
    @classmethod
    def setup_class(cls):
        cls.res1, cls.res2 = setup_fun("par", "chamberlain")


class TestParzeneHsheather(CheckModelResultsMixin):
    @classmethod
    def setup_class(cls):
        cls.res1, cls.res2 = setup_fun("par", "hsheather")




# R 4.6.2, quantreg 6.1:
# for (q in c(0.1, 0.25, 0.5)) for (n in c(50, 235)) print(bandwidth.rq(q, n, hs=FALSE))
R_BOFINGER = {
    (0.1, 50): 0.0858018691231299,
    (0.1, 235): 0.0629618060370381,
    (0.25, 50): 0.190609359326955,
    (0.25, 235): 0.13987002420152,
    (0.5, 50): 0.296194203083378,
    (0.5, 235): 0.217348667976785,
}


@pytest.mark.parametrize("q, n", list(R_BOFINGER))
def test_bofinger_matches_r(q, n):
    # The Stata results above are all at the median, where the density was
    # evaluated at the right point by chance (2 * z_0.5 = z_0.5 = 0)
    from statsmodels.regression.quantile_regression import bofinger

    assert_allclose(bofinger(n, q), R_BOFINGER[(q, n)], rtol=1e-12)
    # The bandwidth is symmetric in q around the median
    assert_allclose(bofinger(n, 1 - q), R_BOFINGER[(q, n)], rtol=1e-12)
    assert_allclose(
        bofinger(n, np.array([q, 0.5])),
        [R_BOFINGER[(q, n)], R_BOFINGER[(0.5, n)]],
        rtol=1e-12,
    )


def test_bofinger_bandwidth_in_fit():
    # Both fits share the parameters and the scale factor of the bandwidth,
    # min(std(resid), iqr(resid) / 1.34), so the ratio of their bandwidths
    # depends only on the bandwidths on the probability scale, taken from R
    # (bandwidth.rq(0.25, 235, hs=FALSE) and hs=TRUE)
    data = sm.datasets.engel.load_pandas().data
    y, X = FormulaManager().get_matrices("foodexp ~ income", data)
    q = 0.25
    res_bof = QuantReg(y, X).fit(q, bandwidth="bofinger")
    res_hs = QuantReg(y, X).fit(q, bandwidth="hsheather")
    h_bof, h_hs = 0.13987002420152, 0.109040112954657
    norm = scipy.stats.norm
    expected = (norm.ppf(q + h_bof) - norm.ppf(q - h_bof)) / (
        norm.ppf(q + h_hs) - norm.ppf(q - h_hs)
    )
    assert_allclose(res_bof.params, res_hs.params, rtol=1e-12)
    assert_allclose(res_bof.bandwidth / res_hs.bandwidth, expected, rtol=1e-10)


# n = 20, where q +- h is outside (0, 1) for q = 0.05 and 0.95
SMALL_X = np.array(
    [8.675, 0.785, 9.254, 5.949, 2.483, 3.838, 5.421, 6.106, 8.513, 6.91]
    + [3.734, 5.867, 3.471, 1.706, 7.162, 5.683, 4.633, 8.186, 3.794, 8.823]
)
SMALL_Y = np.array(
    [18.068, 2.341, 20.436, 13.495, 7.276, 8.014, 11.589, 13.646, 19.565]
    + [15.388, 10.658, 13.76, 6.829, 6.399, 15.875, 13.457, 8.708, 16.972]
    + [9.301, 19.409]
)
# R 4.6.2, quantreg 6.1, with d holding y = SMALL_Y and x = SMALL_X:
# f <- rq(y ~ x, tau = q, data = d)
# summary(f, se = "ker", hs = hs)$coefficients[, 2]
# summary.rq halves the bandwidth until q +- h is inside (0, 1). The scale
# of the bandwidth is iqr(resid) / 1.34 in both, since it is smaller than
# std(endog) and std(resid).
R_SMALL_KER_BSE = {
    (0.05, "hsheather"): [1.4840684555e00, 1.9971221637e-01],
    (0.05, "bofinger"): [1.6064859062e00, 2.1008991307e-01],
    (0.95, "hsheather"): [7.1009643586e-01, 1.0180797653e-01],
    (0.95, "bofinger"): [6.5357607057e-01, 9.0342707939e-02],
}


@pytest.mark.parametrize("q, bandwidth", list(R_SMALL_KER_BSE))
def test_bandwidth_halved_matches_r(q, bandwidth):
    # The standard errors were nan (GH 2483)
    res = QuantReg(SMALL_Y, sm.add_constant(SMALL_X)).fit(
        q, kernel="gau", bandwidth=bandwidth
    )
    # IRLS approximates the exact solution of the linear program
    assert_allclose(res.bse, R_SMALL_KER_BSE[(q, bandwidth)], rtol=1e-5)


@pytest.mark.parametrize("q", [0.05, 0.95])
@pytest.mark.parametrize("bandwidth", ["hsheather", "bofinger", "chamberlain"])
def test_bandwidth_halved(q, bandwidth):
    # h on the probability scale is halved until q +- h is inside (0, 1):
    # hsheather 0.0782, bofinger 0.0573 and chamberlain 0.0955 once, as in
    # R's summary.rq for the first two
    from statsmodels.regression import quantile_regression as qr

    funcs = {
        "hsheather": qr.hall_sheather,
        "bofinger": qr.bofinger,
        "chamberlain": qr.chamberlain,
    }
    n = SMALL_Y.shape[0]
    h = funcs[bandwidth](n, q) / 2
    assert min(q, 1 - q) / 2 < h < min(q, 1 - q)
    res = QuantReg(SMALL_Y, sm.add_constant(SMALL_X)).fit(q, bandwidth=bandwidth)
    resid = res.resid
    iqr = np.subtract(*np.percentile(resid, [75, 25]))
    scale = min(np.std(SMALL_Y), iqr / 1.34)
    norm = scipy.stats.norm
    expected = scale * (norm.ppf(q + h) - norm.ppf(q - h))
    assert_allclose(res.bandwidth, expected, rtol=1e-12)
    assert np.all(np.isfinite(res.bse))
    assert np.isfinite(res.sparsity)


def test_zero_resid():
    # smoke and regression tests

    X = np.array([[1, 0], [0, 1], [0, 2.1], [0, 3.1]], dtype=np.float64)
    y = np.array([0, 1, 2, 3], dtype=np.float64)

    res = QuantReg(y, X).fit(0.5, bandwidth="chamberlain")  # 'bofinger')
    res.summary()

    assert_allclose(res.params, np.array([0.0, 0.96774163]), rtol=1e-4, atol=1e-20)
    assert_allclose(res.bse, np.array([0.03733108, 0.01094006]), rtol=1e-4, atol=1e-20)
    # The last residual is zero, up to the smallest residual of IRLS
    assert_allclose(
        res.resid[:3],
        np.array([0.0, 3.22583680e-02, -3.22574272e-02]),
        rtol=1e-4,
        atol=1e-20,
    )
    assert abs(res.resid[3]) < 1e-6

    X = np.array([[1, 0], [0.1, 1], [0, 2.1], [0, 3.1]], dtype=np.float64)
    y = np.array([0, 1, 2, 3], dtype=np.float64)

    res = QuantReg(y, X).fit(0.5, bandwidth="chamberlain")
    res.summary()

    # The intercept and the first residual are zero, as above
    assert abs(res.params[0]) < 1e-6
    assert_allclose(res.params[1], 9.67741630e-01, rtol=1e-4)
    assert_allclose(res.bse, np.array([0.03726937, 0.01094055]), rtol=1e-4, atol=1e-20)
    assert abs(res.resid[0]) < 1e-6
    assert_allclose(
        res.resid[1:3],
        np.array([3.22583598e-02, -3.22574234e-02]),
        rtol=1e-4,
        atol=1e-20,
    )
    assert abs(res.resid[3]) < 1e-6


def test_use_t_summary():
    X = np.array([[1, 0], [0, 1], [0, 2.1], [0, 3.1]], dtype=np.float64)
    y = np.array([0, 1, 2, 3], dtype=np.float64)

    # use_t is not a parameter of fit, the t distribution is the default
    res = QuantReg(y, X).fit(0.5, bandwidth="chamberlain")
    assert res.use_t
    summ = res.summary()
    assert "P>|t|" in str(summ)
    assert "P>|z|" not in str(summ)


def test_alpha_summary():
    X = np.array([[1, 0], [0, 1], [0, 2.1], [0, 3.1]], dtype=np.float64)
    y = np.array([0, 1, 2, 3], dtype=np.float64)

    res = QuantReg(y, X).fit(0.5, bandwidth="chamberlain")
    summ_20 = res.summary(alpha=0.2)
    assert "[0.025      0.975]" not in str(summ_20)
    assert "[0.1        0.9]" in str(summ_20)


def test_summary_title():
    X = np.array([[1, 0], [0, 1], [0, 2.1], [0, 3.1]], dtype=np.float64)
    y = np.array([0, 1, 2, 3], dtype=np.float64)
    res = QuantReg(y, X).fit(0.5, bandwidth="chamberlain")
    assert res.summary().tables[0].title == "QuantReg Regression Results"
    assert res.summary(title="Median fit").tables[0].title == "Median fit"


def test_summary_singular_design_note():
    # A column of zeros makes exog'exog singular: its smallest eigenvalue is
    # zero, and the summary notes it instead of the condition number
    rng = np.random.default_rng(20261129)
    n = 30
    x = rng.standard_normal(n)
    X = np.column_stack([np.ones(n), x, np.zeros(n)])
    y = 1 + x + rng.standard_normal(n)
    assert np.linalg.eigvalsh(X.T @ X)[0] < 1e-10
    res = QuantReg(y, X).fit(0.5)
    text = str(res.summary())
    assert "The smallest eigenvalue is" in text
    assert "design matrix is singular" in text
    assert "The condition number is large" not in text
    # The zero column does not change the fit
    res2 = QuantReg(y, X[:, :2]).fit(0.5)
    assert_allclose(res.params[:2], res2.params, rtol=1e-6)


@pytest.mark.parametrize(
    "form", ["list", "tuple", "pandas", "int", "column_endog", "missing_drop"]
)
def test_input_forms(form):
    # The documented array_like inputs give the same fit as float ndarrays;
    # pandas input gives pandas output
    rng = np.random.default_rng(20261130)
    n = 40
    x = rng.integers(0, 10, n)
    y = x + rng.integers(-3, 4, n)
    X = np.column_stack([np.ones(n, dtype=int), x])
    expected = QuantReg(y.astype(float), X.astype(float)).fit(0.3)
    index = pd.date_range("2000-01-01", periods=n, freq="D")
    if form == "list":
        endog, exog = y.astype(float).tolist(), X.astype(float).tolist()
    elif form == "tuple":
        endog, exog = tuple(y.astype(float)), tuple(map(tuple, X.astype(float)))
    elif form == "pandas":
        endog = pd.Series(y.astype(float), index=index, name="y")
        exog = pd.DataFrame(X.astype(float), index=index, columns=["const", "x"])
    elif form == "int":
        endog, exog = y, X
    elif form == "column_endog":
        endog, exog = y.astype(float)[:, None], X.astype(float)
    else:
        endog = np.r_[y.astype(float), np.nan]
        exog = np.vstack([X.astype(float), [1.0, 2.0]])
    kwargs = {"missing": "drop"} if form == "missing_drop" else {}
    res = QuantReg(endog, exog, **kwargs).fit(0.3)
    assert_allclose(np.asarray(res.params), expected.params, rtol=1e-10)
    assert_allclose(np.asarray(res.bse), expected.bse, rtol=1e-10)
    assert_equal(res.nobs, n)
    if form == "pandas":
        assert isinstance(res.params, pd.Series)
        assert list(res.params.index) == ["const", "x"]
        assert isinstance(res.fittedvalues, pd.Series)
        assert res.fittedvalues.index.equals(index)
    else:
        assert isinstance(res.params, np.ndarray)


def test_remove_data():
    X = np.array([[1, 0], [0, 1], [0, 2.1], [0, 3.1]], dtype=np.float64)
    y = np.array([0, 1, 2, 3], dtype=np.float64)

    res = QuantReg(y, X).fit(0.5)
    res.remove_data()


def test_collinear_matrix():
    X = np.array(
        [[1, 0, 0.5], [1, 0, 0.8], [1, 0, 1.5], [1, 0, 0.25]], dtype=np.float64
    )
    y = np.array([0, 1, 2, 3], dtype=np.float64)

    res_collinear = QuantReg(y, X).fit(0.5)
    assert len(res_collinear.params) == X.shape[1]


def test_nontrivial_singular_matrix():
    rs = np.random.RandomState(2382109)
    x_one = rs.random(1000)
    x_two = rs.random(1000) * 10
    x_three = rs.random(1000)
    intercept = np.ones(1000)

    y = rs.random(1000) * 5
    X = np.column_stack((intercept, x_one, x_two, x_three, x_one))

    assert np.linalg.matrix_rank(X) < X.shape[1]
    res_singular = QuantReg(y, X).fit(0.5)
    assert len(res_singular.params) == X.shape[1]
    assert np.linalg.matrix_rank(res_singular.cov_params()) == X.shape[1] - 1

    # prediction is correct even with singular exog
    res_ns = QuantReg(y, X[:, :-1]).fit(0.5)
    assert_allclose(res_singular.predict(X), res_ns.predict(X[:, :-1]), rtol=0.01)


def test_fit_cycle_detected():
    # With y = [0, 1] and only an intercept, every iteration returns 0.5
    # exactly (all values are dyadic). A negative p_tol disables the
    # tolerance stop, so the cycle check after 300 iterations ends the loop.
    y = np.array([0.0, 1.0])
    X = np.ones((2, 1))
    with pytest.warns(ConvergenceWarning, match="Convergence cycle detected"):
        res = QuantReg(y, X).fit(0.5, p_tol=-1.0)
    assert res.iterations == 300
    assert len(res.history["params"]) == 300
    # The midpoint of the median interval [0, 1]
    assert_allclose(res.params, [0.5], rtol=1e-12)


def test_fit_iteration_limit():
    # Heavy-tailed data at q = 0.02: the estimates still change by about
    # 1e-4 per iteration after 300 iterations, so the cycle check finds no
    # repeat and the iteration limit ends the loop
    rng = np.random.default_rng(15)
    n = 50
    x = rng.standard_normal(n)
    y = x + rng.standard_cauchy(n)
    X = np.column_stack([np.ones(n), x])
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        with pytest.warns(IterationLimitWarning, match=r"iterations \(300\)"):
            res = QuantReg(y, X).fit(0.02, p_tol=0.0, max_iter=300)
    assert res.iterations == 300
    history = np.asarray(res.history["params"])
    assert history.shape == (300, 2)
    assert_allclose(res.params, history[-1], rtol=1e-12)
    # Not a cycle: the last ten iterates all differ
    assert np.abs(np.diff(history[-10:], axis=0)).max(1).min() > 1e-6

    with pytest.warns(IterationLimitWarning, match=r"iterations \(1\)"):
        res1 = QuantReg(y, X).fit(0.5, max_iter=1)
    # A single iteration is the OLS fit
    assert_allclose(res1.params, np.linalg.lstsq(X, y, rcond=None)[0], rtol=1e-8)


def test_summary_after_remove_data():
    # summary() must still work after remove_data() has been called
    data = sm.datasets.engel.load_pandas().data
    mgr = FormulaManager()
    y, X = mgr.get_matrices("foodexp ~ income", data)
    res = QuantReg(y, X).fit(q=0.75, vcov="iid", kernel="epa", bandwidth="hsheather")

    assert isinstance(res.summary(), Summary)
    res.remove_data()
    assert isinstance(res.summary(), Summary)


def test_scale_is_a_property():
    # GH: QuantRegResults.scale had its @cache_readonly commented out, so
    # it was a plain method: `res.scale` returned a bound method instead
    # of a float.
    X = np.array([[1, 0], [0, 1], [0, 2.1], [0, 3.1]], dtype=np.float64)
    y = np.array([0, 1, 2, 3], dtype=np.float64)
    res = QuantReg(y, X).fit(0.5, bandwidth="chamberlain")
    assert res.scale == 1.0


def test_ols_criteria_are_nan_not_ols_values():
    # QuantRegResults deliberately overrides the OLS-specific information
    # criteria/goodness-of-fit measures with nan, since they don't apply
    # to a pinball-loss fit -- guard against one of the overrides being
    # dropped and silently falling through to RegressionResults' formulas.
    rs = np.random.RandomState(918273)
    n = 60
    X = sm.add_constant(rs.standard_normal((n, 2)))
    y = X @ [1.0, 0.5, -0.5] + rs.standard_normal(n)
    res = QuantReg(y, X).fit(0.5)

    for name in (
            "bic",
            "aic",
            "llf",
            "rsquared",
            "rsquared_adj",
            "mse",
            "mse_model",
            "mse_total",
            "centered_tss",
            "uncentered_tss"
    ):
        assert np.isnan(getattr(res, name)), name


def test_prsquared_improves_with_informative_regressors():
    rs = np.random.RandomState(19)
    n = 200
    x = rs.standard_normal(n)
    y = 2.0 * x + rs.standard_normal(n) * 0.5

    exog_null = sm.add_constant(np.zeros(n))[:, :1]
    res_null = QuantReg(y, exog_null).fit(0.5)
    # an intercept-only fit reproduces the unconditional quantile, so
    # weighted absolute deviations match the "null" comparator exactly
    assert_allclose(res_null.prsquared, 0.0, atol=1e-10)

    exog_full = sm.add_constant(x)
    res_full = QuantReg(y, exog_full).fit(0.5)
    assert 0 < res_full.prsquared <= 1
    assert res_full.prsquared > res_null.prsquared


@pytest.mark.parametrize("q", [0, 1, -0.1, 1.5])
def test_fit_q_out_of_range_raises(q):
    X = np.array([[1, 0], [0, 1], [0, 2.1], [0, 3.1]], dtype=np.float64)
    y = np.array([0, 1, 2, 3], dtype=np.float64)
    with pytest.raises(ValueError, match="strictly between 0 and 1"):
        QuantReg(y, X).fit(q)


def test_fit_invalid_options_raise():
    X = np.array([[1, 0], [0, 1], [0, 2.1], [0, 3.1]], dtype=np.float64)
    y = np.array([0, 1, 2, 3], dtype=np.float64)
    mod = QuantReg(y, X)

    with pytest.raises(ValueError, match="kernel"):
        mod.fit(0.5, kernel="not-a-kernel")
    with pytest.raises(ValueError, match="bandwidth"):
        mod.fit(0.5, bandwidth="not-a-bandwidth")
    with pytest.raises(ValueError, match="vcov"):
        mod.fit(0.5, vcov="not-a-vcov")

    # case is not folded: this file's existing validation never was, and
    # string_like(..., lower=False) preserves that
    with pytest.raises(ValueError, match="vcov"):
        mod.fit(0.5, vcov="ROBUST")


# Tests of the Frisch-Newton interior point solver, method="interior-point"

RESULTS_DIR = Path(__file__).resolve().parent / "results"


def _load_fn_data(name):
    if name == "engel":
        data = sm.datasets.engel.load_pandas().data
        return data["foodexp"].to_numpy(), sm.add_constant(data["income"].to_numpy())
    data = pd.read_csv(RESULTS_DIR / "quantreg_sim.csv")
    exog = sm.add_constant(data[["x1", "x2", "x3", "x4", "x5"]].to_numpy())
    return data["y"].to_numpy(), exog


def _r_fn_results(name, method, q):
    # Computed by results/results_quantreg_fn.R with rq of R quantreg 6.1
    res = pd.read_csv(RESULTS_DIR / "results_quantreg_fn.csv")
    res = res[(res["dataset"] == name) & (res["method"] == method)]
    res = res[np.isclose(res["q"], q)].sort_values("index")
    return res["value"].to_numpy(), res["objective"].iloc[0]


def _check_loss(resid, q):
    return np.sum(resid * (q - (resid < 0)))


FN_QUANTILES = [0.02, 0.1, 0.25, 0.5, 0.75, 0.9, 0.98]


@pytest.mark.parametrize("name", ["engel", "sim"])
@pytest.mark.parametrize("q", FN_QUANTILES)
def test_fn_matches_r(name, q):
    endog, exog = _load_fn_data(name)
    res = QuantReg(endog, exog).fit(q, method="interior-point")
    params_fn, objective_fn = _r_fn_results(name, "fn", q)
    params_br, objective_br = _r_fn_results(name, "br", q)
    # R uses the same algorithm and the same tolerance on the duality gap,
    # the iterates agree to rounding error.
    assert_allclose(res.params, params_fn, rtol=1e-8)
    # The exact simplex solution differs from both interior point solutions
    # by the remaining duality gap.
    assert_allclose(res.params, params_br, rtol=1e-6)
    # the duality gap, below p_tol=1e-6, bounds the excess objective
    assert_allclose(_check_loss(res.resid, q), objective_br, rtol=0, atol=1e-6)
    assert res.history["gap"][-1] < 1e-6
    assert res.iterations < 50


@pytest.mark.parametrize("q", [0.1, 0.25, 0.5, 0.75, 0.9])
def test_fn_matches_irls(q):
    endog, exog = _load_fn_data("sim")
    mod = QuantReg(endog, exog)
    res_irls = mod.fit(q)
    res_fn = mod.fit(q, method="interior-point")
    # IRLS stops when the parameters change by less than p_tol=1e-6, which
    # can leave it a few 1e-3 away from the exact solution, depending on the
    # platform. The comparison with R above checks the interior point solution.
    assert_allclose(res_fn.params, res_irls.params, rtol=1e-2, atol=1e-2)
    # IRLS can stop at max_iter or where its parameters stall, so compare
    # the objective, not the covariance: the interior point solution is not
    # worse than the IRLS one beyond the duality gap tolerance.
    loss_fn = _check_loss(res_fn.resid, q)
    assert loss_fn <= _check_loss(res_irls.resid, q) + 1e-6


class TestEpanechnikovHsheatherFn(CheckModelResultsMixin):
    # Stata results, the interior point solution is the same vertex
    @classmethod
    def setup_class(cls):
        data = sm.datasets.engel.load_pandas().data
        mgr = FormulaManager()
        y, X = mgr.get_matrices("foodexp ~ income", data)
        cls.res1 = QuantReg(y, X).fit(
            vcov="iid", kernel="epa", bandwidth="hsheather", method="interior-point"
        )
        cls.res2 = epan2_hsheather


def _linprog_objective(endog, exog, q):
    # Primal linear program min q 1'u + (1 - q) 1'v, exog b + u - v = endog,
    # solved by HiGHS as an independent check of the optimal value. scipy
    # before 1.9 defaults to the legacy interior point method, so the method
    # is given explicitly.
    nobs, k = exog.shape
    c = np.concatenate([np.zeros(k), q * np.ones(nobs), (1 - q) * np.ones(nobs)])
    a_eq = np.hstack([exog, np.eye(nobs), -np.eye(nobs)])
    bounds = [(None, None)] * k + [(0, None)] * (2 * nobs)
    res = scipy.optimize.linprog(
        c, A_eq=a_eq, b_eq=endog, bounds=bounds, method="highs"
    )
    assert res.status == 0
    return res.fun


@pytest.mark.parametrize("q", [0.001, 0.01, 0.99, 0.999])
def test_fn_extreme_quantiles(q):
    endog, exog = _load_fn_data("engel")
    res = QuantReg(endog, exog).fit(q, method="interior-point")
    assert_allclose(
        _check_loss(res.resid, q), _linprog_objective(endog, exog, q), rtol=1e-8
    )


@pytest.mark.parametrize("q", [0.25, 0.5])
def test_fn_ties(q):
    # integer response and binary regressors give many tied residuals
    rng = np.random.default_rng(0)
    exog = np.column_stack([np.ones(300), rng.integers(0, 2, size=(300, 2))])
    endog = np.round(exog @ [1.0, 2.0, -1.0] + rng.standard_t(3, size=300))
    res = QuantReg(endog, exog).fit(q, method="interior-point")
    assert_allclose(
        _check_loss(res.resid, q), _linprog_objective(endog, exog, q), rtol=1e-8
    )


@pytest.mark.parametrize("q", [0.1, 0.5])
@pytest.mark.parametrize("scale", [1e-10, 1e-3, 1e6])
def test_fn_scale_equivariance(scale, q):
    # The quantile regression estimator is equivariant to scaling endog. For
    # endog far below one the absolute default p_tol would already hold at
    # the least squares start.
    endog, exog = _load_fn_data("engel")
    res = QuantReg(endog, exog).fit(q, method="interior-point")
    res_scaled = QuantReg(scale * endog, exog).fit(q, method="interior-point")
    assert res_scaled.iterations > 0
    assert_allclose(res_scaled.params, scale * res.params, rtol=1e-6)


@pytest.mark.parametrize(
    "kwargs, names",
    [
        ({"use_t": False}, "use_t"),
        ({"cov_type": "HC0"}, "cov_type"),
        ({"start_params": [0.0, 1.0], "maxiter": 5}, "maxiter, start_params"),
    ],
)
def test_fit_unknown_kwargs_warn(kwargs, names):
    # Unknown keywords were silently ignored; they will raise after 0.18
    rs = np.random.default_rng(30)
    X = sm.add_constant(rs.standard_normal(50))
    y = X @ np.array([1.0, 2.0]) + rs.standard_normal(50)
    expected = QuantReg(y, X).fit(0.25, bandwidth_scale="resid")
    with pytest.warns(FutureWarning, match=f"keyword arguments {names}, ") as rec:
        res = QuantReg(y, X).fit(0.25, bandwidth_scale="resid", **kwargs)
    assert len(rec) == 1
    assert rec[0].filename == __file__
    assert "TypeError after statsmodels 0.18 is released" in str(rec[0].message)
    # Still ignored
    assert_allclose(res.params, expected.params, rtol=1e-12)
    assert_allclose(res.bse, expected.bse, rtol=1e-12)
    assert res.use_t
    assert res.cov_type == "robust"


@pytest.mark.parametrize("vcov", ["robust", "iid"])
def test_cov_type_is_vcov(vcov):
    # cov_type was "nonrobust" for both. The covariance is the one of vcov:
    # with iid errors the sandwich of the robust covariance reduces to
    # sparsity**2 q (1 - q) (X'X)^-1
    rs = np.random.default_rng(31)
    X = sm.add_constant(rs.standard_normal(80))
    y = X @ np.array([1.0, 2.0]) + rs.standard_normal(80)
    q = 0.3
    res = QuantReg(y, X).fit(q, vcov=vcov)
    assert res.cov_type == vcov
    words = {"robust": "heteroskedasticity", "iid": "identically distributed"}
    assert words[vcov] in res.cov_kwds["description"]
    if vcov == "iid":
        expected = res.sparsity**2 * q * (1 - q) * np.linalg.inv(X.T @ X)
        assert_allclose(res.cov_params(), expected, rtol=1e-10)
    assert_allclose(res.bse, np.sqrt(np.diag(res.cov_params())), rtol=1e-12)
    # The OLS F statistic does not apply, also not in its Wald form
    assert np.isnan(res.fvalue)
    assert np.isnan(res.f_pvalue)


def test_summary_method_irls():
    # The estimates are computed by iterated reweighted least squares; the
    # summary said "Least Squares"
    rs = np.random.default_rng(32)
    X = sm.add_constant(rs.standard_normal(40))
    y = X @ np.array([1.0, 2.0]) + rs.standard_normal(40)
    table = QuantReg(y, X).fit(0.5).summary().tables[0]
    method = [row for row in table.data if row[0].strip() == "Method:"]
    assert len(method) == 1
    assert method[0][1].strip() == "IRLS"


@pytest.fixture(scope="module")
def q_data():
    rng = np.random.default_rng(11281)
    x = rng.uniform(0, 2, size=100)
    exog = sm.add_constant(x)
    endog = 1 + x + (0.2 + x) * rng.standard_normal(100)
    return endog, exog


@pytest.mark.parametrize("q", [0.25, np.float32(0.25), np.array(0.25), 0.5])
@pytest.mark.parametrize("vcov", ["robust", "iid"])
def test_fit_q_float_like(q_data, q, vcov):
    # a scalar q gives the same fit as the float, with no warning
    mod = QuantReg(*q_data)
    res = mod.fit(q=q, vcov=vcov)
    expected = mod.fit(q=float(q), vcov=vcov)
    assert isinstance(res.q, float)
    assert_allclose(res.params, expected.params, rtol=1e-12)
    assert_allclose(res.bse, expected.bse, rtol=1e-12)


@pytest.mark.parametrize("q", [np.array([0.25]), pd.Series([0.25])])
def test_fit_q_single_value_container_warns(q_data, q):
    # these worked and keep working, with a FutureWarning from float_like
    mod = QuantReg(*q_data)
    with pytest.warns(FutureWarning, match="q"):
        res = mod.fit(q=q)
    expected = mod.fit(q=0.25)
    assert_allclose(res.params, expected.params, rtol=1e-12)
    assert_allclose(res.bse, expected.bse, rtol=1e-12)


@pytest.mark.parametrize(
    "q, error, message",
    [
        (0.0, ValueError, "strictly between 0 and 1, got 0.0"),
        (1.0, ValueError, "strictly between 0 and 1, got 1.0"),
        (1, ValueError, "strictly between 0 and 1, got 1.0"),
        (-0.5, ValueError, "strictly between 0 and 1, got -0.5"),
        (2, ValueError, "strictly between 0 and 1, got 2.0"),
        (np.float32(1.5), ValueError, "strictly between 0 and 1, got 1.5"),
        (np.nan, ValueError, "strictly between 0 and 1, got nan"),
        (np.inf, ValueError, "strictly between 0 and 1, got inf"),
        ("0.5", TypeError, "q must be float_like"),
        (None, TypeError, "q must be float_like"),
        ([0.5], TypeError, "q must be float_like"),
        (np.array([0.3, 0.6]), TypeError, "q must be float_like"),
        (True, TypeError, "q must be float_like"),
    ],
    ids=[
        "zero",
        "one",
        "int-one",
        "negative",
        "int-two",
        "float32",
        "nan",
        "inf",
        "string",
        "none",
        "list",
        "array",
        "bool",
    ],
)
def test_fit_invalid_q(q_data, q, error, message):
    with pytest.raises(error, match=message):
        QuantReg(*q_data).fit(q=q)


# Errors close to uniform, so std(resid) < iqr(resid) / 1.34 < std(endog) and
# the scale of the bandwidth depends on bandwidth_scale. R 4.6.2, quantreg 6.1:
# i <- 0:39; x <- i / 4; u <- ((7 * i) %% 40) / 19.5 - 1; y <- 1 + 10 * x + u
# f <- rq(y ~ x, tau = q); coef(f); summary(f, se = "ker", hs = TRUE)
R_UNIFORM_KER = {
    0.25: (
        [0.351648351648, 10.0293040293],
        [0.390657321952, 0.0688905734727],
    ),
    0.5: (
        [0.683760683761, 10.0683760684],
        [0.421681651095, 0.0738012449489],
    ),
}


def _uniform_data():
    i = np.arange(40)
    x = i / 4
    u = ((7 * i) % 40) / 19.5 - 1
    return 1 + 10 * x + u, sm.add_constant(x)


@pytest.mark.parametrize("q", list(R_UNIFORM_KER))
def test_bandwidth_scale_resid_matches_r(q):
    y, X = _uniform_data()
    res = QuantReg(y, X).fit(q, kernel="gau", bandwidth_scale="resid")
    params, bse = R_UNIFORM_KER[q]
    # IRLS stops at p_tol=1e-6; R solves the linear program exactly
    assert_allclose(res.params, params, rtol=1e-5)
    assert_allclose(res.bse, bse, rtol=1e-5)


def test_bandwidth_scale_default_warns():
    y, X = _uniform_data()
    expected = QuantReg(y, X).fit(0.25, bandwidth_scale="resid")
    with pytest.warns(FutureWarning, match="The kernel bandwidth of QuantReg"):
        res = QuantReg(y, X).fit(0.25)
    assert_allclose(res.bandwidth, expected.bandwidth, rtol=1e-12)
    assert_allclose(res.bse, expected.bse, rtol=1e-12)


def test_bandwidth_scale_endog_deprecated():
    y, X = _uniform_data()
    q = 0.25
    res_resid = QuantReg(y, X).fit(q, bandwidth_scale="resid")
    with pytest.warns(FutureWarning, match='bandwidth_scale="endog" is deprecated'):
        res = QuantReg(y, X).fit(q, bandwidth_scale="endog")
    assert_allclose(res.params, res_resid.params, rtol=1e-12)
    # The bandwidth before 0.16.0
    e = y - X @ res.params
    iqr = np.subtract(*np.percentile(e, [75, 25]))
    h = hall_sheather(len(y), q)
    norm = scipy.stats.norm
    expected = min(np.std(y), iqr / 1.34) * (norm.ppf(q + h) - norm.ppf(q - h))
    assert_allclose(res.bandwidth, expected, rtol=1e-12)
    assert res.bandwidth > res_resid.bandwidth


def test_bandwidth_scale_invalid():
    y, X = _uniform_data()
    with pytest.raises(ValueError, match="bandwidth_scale"):
        QuantReg(y, X).fit(0.5, bandwidth_scale="exog")


def _engel():
    data = sm.datasets.engel.load_pandas().data
    exog = sm.add_constant(data["income"].to_numpy())
    return data["foodexp"].to_numpy(), exog


@pytest.mark.parametrize("kernel, bandwidth", sorted(d))
def test_smoothed_iid_stata(kernel, bandwidth):
    # Stata reference values in results_quantile_regression, q=0.5,
    # rows are (income, constant), same tolerances as the QuantReg tests
    endog, exog = _engel()
    res = QuantRegSmoothed(endog, exog).fit(
        vcov="iid", kernel=kernel, bandwidth=bandwidth
    )
    stata = d[(kernel, bandwidth)]
    assert_allclose(res.params[::-1], stata.table[:, 0], rtol=1e-5)
    assert_allclose(res.bse[::-1], stata.table[:, 1], rtol=1e-3)
    assert_allclose(res.sparsity, stata.sparsity, rtol=1e-3)
    assert_allclose(res.bandwidth, stata.kbwidth, rtol=1e-3)


@pytest.mark.parametrize(
    "q, bse_r",
    [
        (0.25, [24.16391949, 0.02954882232]),
        (0.5, [30.21531585, 0.03731703545]),
        (0.75, [29.11875602, 0.03621606536]),
    ],
)
def test_smoothed_robust_rquantreg(q, bse_r):
    # R quantreg 6.1:
    # data(engel)
    # summary(rq(foodexp ~ income, tau=q, data=engel), se="ker")
    endog, exog = _engel()
    res = QuantRegSmoothed(endog, exog, q=q).fit(kernel="gau")
    assert_allclose(res.bse, bse_r, rtol=1e-5)
    assert res.cov_type == "robust"


def test_smoothed_fitted_rquantreg():
    # R quantreg, same reference values as test_fitted_residuals, q=0.1
    endog, exog = _engel()
    res = QuantRegSmoothed(endog, exog, q=0.1).fit()
    assert_allclose(exog @ res.params, Rquantreg.fittedvalues, rtol=1e-6)


@pytest.mark.parametrize("q", [0.1, 0.5, 0.9])
def test_smoothed_score_hessian(q):
    rng = np.random.default_rng(0)
    exog = sm.add_constant(rng.standard_normal((200, 2)))
    endog = exog.sum(1) + rng.standard_t(3, size=200)
    mod = QuantRegSmoothed(endog, exog, q=q)
    mod.gamma = 0.5
    params = np.linalg.lstsq(exog, endog, rcond=None)[0]
    assert_allclose(
        mod.score(params),
        approx_fprime(params, mod.loglike, centered=True),
        rtol=1e-5,
    )
    assert_allclose(
        mod.hessian(params),
        approx_fprime(params, mod.score, centered=True),
        rtol=1e-5,
    )


@pytest.mark.filterwarnings(
    "ignore::statsmodels.tools.sm_exceptions.ConvergenceWarning"
)
def test_fn_nearly_collinear():
    # Ill conditioned but full rank design, the normal equations lose
    # positive definiteness near the solution. The duality gap may stop short
    # of p_tol, which warns.
    rng = np.random.default_rng(1)
    nobs, k, q = 1000, 10, 0.001
    exog = np.column_stack([np.ones(nobs), rng.standard_normal((nobs, k - 1))])
    exog[:, 2] = exog[:, 1] + 1e-7 * rng.standard_normal(nobs)
    endog = exog @ rng.standard_normal(k) + rng.standard_t(3, nobs)
    assert np.linalg.matrix_rank(exog) == k
    res = QuantReg(endog, exog).fit(q, method="interior-point")
    assert_allclose(
        _check_loss(res.resid, q), _linprog_objective(endog, exog, q), rtol=1e-7
    )


def test_fn_unattainable_tolerance():
    endog, exog = _load_fn_data("engel")
    with pytest.warns(ConvergenceWarning, match="duality gap"):
        res = QuantReg(endog, exog).fit(0.5, method="interior-point", p_tol=0)
    assert np.all(np.isfinite(res.params))
    assert_allclose(
        _check_loss(res.resid, 0.5),
        _linprog_objective(endog, exog, 0.5),
        rtol=1e-10,
    )


def test_fn_nonunique_solution():
    # every value in [5, 6] is a median of 1, ..., 10
    endog = np.arange(1.0, 11.0)
    exog = np.ones((10, 1))
    res = QuantReg(endog, exog).fit(0.5, method="interior-point")
    assert 5 <= res.params[0] <= 6
    # sum of |y - 5.5| / 2 = 12.5 for every median
    assert_allclose(_check_loss(res.resid, 0.5), 12.5, rtol=1e-10)


def test_fn_exact_fit():
    # All least squares residuals are zero, the starting point has to move
    # the dual slacks away from zero.
    exog = sm.add_constant(np.arange(10.0))
    endog = exog @ np.array([1.0, 2.0])
    res = QuantReg(endog, exog).fit(0.3, method="interior-point")
    assert np.all(np.isfinite(res.params))
    assert_allclose(res.params, [1.0, 2.0], rtol=1e-6)


def test_fn_collinear():
    rs = np.random.RandomState(2382109)
    x_one = rs.random(1000)
    x_two = rs.random(1000) * 10
    x_three = rs.random(1000)
    intercept = np.ones(1000)
    y = rs.random(1000) * 5
    X = np.column_stack((intercept, x_one, x_two, x_three, x_one))

    res = QuantReg(y, X).fit(0.5, method="interior-point")
    res_ns = QuantReg(y, X[:, :-1]).fit(0.5, method="interior-point")
    res_irls = QuantReg(y, X).fit(0.5)
    assert_allclose(res.fittedvalues, res_ns.fittedvalues, rtol=1e-10)
    # minimum norm solution: the duplicated column splits the coefficient
    assert_allclose(res.params[1], res.params[4], rtol=1e-10)
    assert_allclose(res.params[1] + res.params[4], res_ns.params[1], rtol=1e-8)
    # the same convention as the pseudoinverse in irls
    assert_allclose(res.params, res_irls.params, rtol=1e-3)
    assert np.linalg.matrix_rank(res.cov_params()) == X.shape[1] - 1
    assert len(res.history["params"][-1]) == X.shape[1]


def test_fn_pandas_formula():
    data = sm.datasets.engel.load_pandas().data
    res_formula = sm.formula.quantreg("foodexp ~ income", data).fit(0.25, method="interior-point")
    res_pandas = QuantReg(data["foodexp"], sm.add_constant(data["income"])).fit(
        0.25, method="interior-point"
    )
    assert list(res_formula.params.index) == ["Intercept", "income"]
    assert list(res_pandas.params.index) == ["const", "income"]
    assert_allclose(res_formula.params.to_numpy(), res_pandas.params.to_numpy())
    params_r, _ = _r_fn_results("engel", "fn", 0.25)
    assert_allclose(res_formula.params.to_numpy(), params_r, rtol=1e-8)
    smry = res_formula.summary()
    assert "income" in str(smry)
    assert isinstance(res_formula.conf_int(), pd.DataFrame)


def test_fn_iteration_limit():
    endog, exog = _load_fn_data("sim")
    with pytest.warns(IterationLimitWarning):
        res = QuantReg(endog, exog).fit(0.5, method="interior-point", max_iter=2)
    assert res.iterations == 2
    assert len(res.history["gap"]) == 2


def test_fit_invalid_method_raises():
    endog, exog = _load_fn_data("engel")
    with pytest.raises(ValueError, match="method"):
        QuantReg(endog, exog).fit(0.5, method="br")


@pytest.mark.parametrize("weight_range", [0, 30])
def test_normal_solver(weight_range):
    # Weights spanning 30 orders of magnitude make exog' W exog too ill
    # conditioned for the Cholesky solve, the weighted least squares solve
    # gives the same solution.
    rng = np.random.default_rng(0)
    exog = rng.standard_normal((20, 3))
    weights = 10.0 ** rng.uniform(-weight_range / 2, weight_range / 2, 20)
    rhs = rng.standard_normal(20)
    sol = _normal_solver(exog * weights[:, None], exog, weights)(rhs)
    sqrt_w = np.sqrt(weights)
    expected = np.linalg.lstsq(exog * sqrt_w[:, None], sqrt_w * rhs, rcond=None)[0]
    assert_allclose(sol, expected, rtol=1e-8)


def test_normal_solver_not_finite():
    exog = np.ones((3, 1))
    weights = np.array([1.0, np.inf, 1.0])
    assert _normal_solver(exog * weights[:, None], exog, weights) is None


def test_max_step():
    v = np.array([1.0, 2.0, 3.0])
    assert _max_step(v, np.array([1.0, 0.0, 2.0])) == np.inf
    assert_allclose(_max_step(v, np.array([-2.0, -1.0, 1.0])), 0.5)
    # a variable at the boundary blocks a step in a decreasing direction
    assert _max_step(np.array([0.0, 1.0]), np.array([-1.0, -1.0])) == 0
    assert _max_step(np.array([0.0, 1.0]), np.array([0.0, -2.0])) == 0.5


@pytest.mark.parametrize("method", ["ip", "IP", "Interior-Point"])
def test_method_names(method):
    endog, exog = _load_fn_data("sim")
    mod = QuantReg(endog, exog)
    res = mod.fit(0.5, method=method)
    assert_allclose(res.params, mod.fit(0.5, method="interior-point").params)
    assert_allclose(res.params, mod.fit(0.5, method="IRLS").params, atol=1e-2)


def test_method_unknown():
    endog, exog = _load_fn_data("engel")
    with pytest.raises(ValueError, match="method"):
        QuantReg(endog, exog).fit(0.5, method="fn")


def test_interior_point_integer_exog():
    rng = np.random.default_rng(3770)
    exog = np.column_stack([np.ones(200, dtype=int), rng.integers(0, 10, 200)])
    endog = exog[:, 1] + rng.standard_normal(200)
    res = QuantReg(endog, exog).fit(0.5, method="interior-point")
    res_float = QuantReg(endog, exog.astype(float)).fit(0.5, method="ip")
    assert_allclose(res.params, res_float.params)


def test_smoothed_stages():
    endog, exog = _engel()
    res = QuantRegSmoothed(endog, exog).fit(gamma_start=10, gamma_end=0.1, shrink=10)
    assert res.n_stages == 3
    ols_resid = endog - exog @ np.linalg.lstsq(exog, endog, rcond=None)[0]
    assert_allclose(res.gamma, 0.1 * scipy.stats.iqr(ols_resid) / 1.349)
    assert res.q == 0.5


def test_smoothed_converged():
    endog, exog = _engel()
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        res = QuantRegSmoothed(endog, exog, q=0.75).fit()
    assert res.mle_retvals["converged"]


def test_smoothed_not_converged():
    endog, exog = _engel()
    # a single stage with large gamma moves far from the OLS start
    with pytest.warns(ConvergenceWarning, match="mean check loss changed"):
        res = QuantRegSmoothed(endog, exog).fit(gamma_start=10, gamma_end=10)
    assert not res.mle_retvals["converged"]


@pytest.mark.parametrize(
    "method",
    [
        "bfgs",
        "lbfgs",
        "cg",
        "ncg",
        "newton",
        "nm",
        "powell",
        "minimize",
        "basinhopping",
    ],
)
@pytest.mark.parametrize("q", [0.25, 0.5])
def test_smoothed_converged_only_at_optimum(method, q):
    # The Hessian of the smoothed objective is singular for small gamma, so
    # that newton stops far from the optimum
    data = sm.datasets.stackloss.load_pandas()
    endog, exog = data.endog, sm.add_constant(data.exog)

    def loss(params):
        u = endog - exog @ params
        return np.mean(u * (q - (u < 0)))

    optimum = loss(QuantReg(endog, exog).fit(q, bandwidth_scale="resid").params)
    kwargs = {}
    if method == "basinhopping":
        kwargs = {"niter": 2, "rng": np.random.default_rng(1)}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = QuantRegSmoothed(endog, exog, q=q).fit(method=method, **kwargs)
    assert not res.mle_retvals["converged"] or loss(res.params) <= 1.01 * optimum
    # The optimizers that reach the optimum here are still converged. powell
    # ends too close to the tolerance of the flag to be sure of it everywhere.
    if method not in ("ncg", "newton", "powell"):
        assert res.mle_retvals["converged"]
        assert loss(res.params) <= 1.001 * optimum


def test_smoothed_newton_warns():
    data = sm.datasets.stackloss.load_pandas()
    endog, exog = data.endog, sm.add_constant(data.exog)
    with pytest.warns(ConvergenceWarning, match="did not converge"):
        res = QuantRegSmoothed(endog, exog, q=0.25).fit(method="newton")
    assert not res.mle_retvals["converged"]


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
def test_smoothed_exact_fit():
    # the starting residuals are all zero, so their scale is zero
    exog = sm.add_constant(np.arange(10.0))
    endog = exog @ np.array([1.0, 2.0])
    res = QuantRegSmoothed(endog, exog).fit(start_params=[1.0, 2.0])
    assert_allclose(res.params, [1.0, 2.0])
    assert res.gamma == 1e-6


@pytest.mark.parametrize(
    "kwargs, message",
    [
        ({"shrink": 1}, "shrink must be larger than 1"),
        ({"gamma_end": 2.0}, "gamma_end must be positive"),
        ({"gamma_end": 0.0}, "gamma_end must be positive"),
        ({"vcov": "hc0"}, "vcov"),
        ({"gamma_start": np.inf}, "gamma_start must be finite"),
        ({"gamma_start": np.nan}, "gamma_start must be finite"),
        ({"gamma_end": np.nan}, "gamma_end must be finite"),
        ({"shrink": np.inf}, "shrink must be finite"),
        ({"shrink": np.nan}, "shrink must be finite"),
        ({"maxiter": 0}, "maxiter must be positive"),
        ({"start_params": [1.0, 2.0, 3.0]}, "start_params"),
        ({"start_params": [[1.0, 2.0]]}, "start_params"),
        ({"start_params": [np.nan, 1.0]}, "start_params must be finite"),
    ],
)
def test_smoothed_invalid_fit_options(kwargs, message):
    endog, exog = _engel()
    with pytest.raises(ValueError, match=message):
        QuantRegSmoothed(endog, exog).fit(**kwargs)


@pytest.mark.parametrize("disp", [0, False])
def test_smoothed_fit_disp(disp, capsys):
    # disp=0 is the idiom of the fit methods of other models; it raised
    # "got multiple values for keyword argument"
    endog, exog = _engel()
    mod = QuantRegSmoothed(endog, exog)
    res = mod.fit(disp=disp)
    assert capsys.readouterr().out == ""
    res_disp = mod.fit(disp=True)
    # the optimizer prints a message in each stage
    assert capsys.readouterr().out != ""
    assert_allclose(res_disp.params, res.params, rtol=1e-12)


@pytest.mark.parametrize(
    "name, value",
    [
        ("skip_hessian", False),
        ("cov_type", "HC0"),
        ("cov_kwds", {}),
        ("use_t", True),
    ],
)
def test_smoothed_fit_covariance_options(name, value):
    # The covariance is the kernel estimate. cov_type and use_t were
    # accepted and ignored, skip_hessian raised "got multiple values"
    endog, exog = _engel()
    with pytest.raises(TypeError, match=f"{name} is not an option of fit"):
        QuantRegSmoothed(endog, exog).fit(**{name: value})


@pytest.mark.parametrize("q", [0, 1, 1.5])
def test_smoothed_invalid_q(q):
    endog, exog = _engel()
    with pytest.raises(ValueError, match="q must be strictly between 0 and 1"):
        QuantRegSmoothed(endog, exog, q=q)


def test_smoothed_maxiter_not_int():
    endog, exog = _engel()
    with pytest.raises(TypeError, match="maxiter"):
        QuantRegSmoothed(endog, exog).fit(maxiter=10.5)


def test_smoothed_list_inputs():
    endog, exog = _engel()
    expected = QuantRegSmoothed(endog, exog).fit()
    res = QuantRegSmoothed(endog.tolist(), exog.tolist()).fit()
    assert_allclose(res.params, expected.params, rtol=1e-12)
    assert_allclose(res.bse, expected.bse, rtol=1e-12)


def test_smoothed_predict():
    endog, exog = _engel()
    res = QuantRegSmoothed(endog, exog, q=0.25).fit()
    assert_allclose(res.predict(), exog @ res.params, rtol=1e-12)
    assert_allclose(res.predict(exog[:5]), exog[:5] @ res.params, rtol=1e-12)
    assert_allclose(
        res.model.predict(res.params, exog[:5]), exog[:5] @ res.params, rtol=1e-12
    )


def test_smoothed_no_likelihood():
    endog, exog = _engel()
    res = QuantRegSmoothed(endog, exog).fit()
    assert np.isnan(res.llf)
    assert np.isnan(res.aic)
    assert np.isnan(res.bic)


@pytest.mark.parametrize("constant", [True, False])
def test_smoothed_no_df_warnings(constant):
    endog, exog = _engel()
    if not constant:
        exog = exog[:, 1:]
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        res = QuantRegSmoothed(endog, exog).fit()
        res.summary()
    k_params = exog.shape[1]
    assert res.df_model == k_params - int(constant)
    assert res.df_resid == endog.shape[0] - k_params


# Zero IQR at the estimate gives NaN bse, as in QuantReg
@pytest.mark.filterwarnings("ignore::RuntimeWarning")
def test_smoothed_scale_tied_endog():
    # IQR and MAD of the OLS residuals are 0, so gamma uses the std
    endog = np.r_[np.zeros(32), np.arange(1.0, 9.0)]
    exog = np.ones((40, 1))
    resid = endog - endog.mean()
    assert scipy.stats.iqr(resid) == 0
    assert scipy.stats.median_abs_deviation(resid) == 0
    res = QuantRegSmoothed(endog, exog).fit()
    assert_allclose(res.gamma, 1e-6 * np.std(resid, ddof=1), rtol=1e-12)
    # rtol cannot apply to the exact value 0; 1e-5 is the size of the
    # optimizer's stopping error
    assert_allclose(res.params, [0.0], atol=1e-5)
    assert res.mle_retvals["converged"]


@pytest.mark.filterwarnings(
    "ignore::statsmodels.tools.sm_exceptions.ConvergenceWarning"
)
def test_smoothed_warm_start(monkeypatch):
    # Each stage starts from the previous estimate; gamma_end is large, so fit warns
    calls = []
    fit = GenericLikelihoodModel.fit

    def recording_fit(self, *args, **kwargs):
        res = fit(self, *args, **kwargs)
        start = np.array(kwargs["start_params"])
        calls.append((start, res.params, self.gamma, self.exog, self.endog))
        return res

    monkeypatch.setattr(GenericLikelihoodModel, "fit", recording_fit)
    endog, exog = _engel()
    ols = np.linalg.lstsq(exog, endog, rcond=None)[0]
    res = QuantRegSmoothed(endog, exog).fit(gamma_start=1, gamma_end=1e-3, shrink=10)
    assert len(calls) == res.n_stages == 4
    # The optimizer works on standardized residuals, in which OLS is zero
    assert_equal(calls[0][0], 0)
    for previous, current in itertools.pairwise(calls):
        _, prev_params, prev_gamma = previous[:3]
        start, _, gamma = current[:3]
        assert_allclose(start, prev_params, rtol=1e-12)
        assert_allclose(gamma, prev_gamma / 10, rtol=1e-12)
    std_exog, std_endog = calls[-1][3], calls[-1][4]
    ols_resid = endog - exog @ ols
    scale = scipy.stats.iqr(ols_resid) / 1.349
    # atol, one of the standardized residuals can be close to zero
    assert_allclose(std_endog, ols_resid / scale, rtol=1e-10, atol=1e-10)
    assert_allclose(
        exog @ res.params, exog @ ols + scale * std_exog @ calls[-1][1], rtol=1e-12
    )


@pytest.mark.parametrize("q", list(R_UNIFORM_KER))
def test_smoothed_bandwidth_scale_matches_r(q):
    # std(resid) < iqr(resid) / 1.34 here, so the bse depend on the scale
    y, X = _uniform_data()
    res = QuantRegSmoothed(y, X, q=q).fit(kernel="gau")
    params, bse = R_UNIFORM_KER[q]
    assert_allclose(res.params, params, rtol=1e-5)
    assert_allclose(res.bse, bse, rtol=1e-5)


@pytest.mark.filterwarnings(
    "ignore::statsmodels.tools.sm_exceptions.ConvergenceWarning"
)
def test_smoothed_n_stages_rounding(monkeypatch):
    # With this scale, dividing it by 10 three times rounds above scale * 1e-3,
    # which must not add a stage
    monkeypatch.setattr(
        "statsmodels.regression.quantile_regression._robust_scale",
        lambda resid: 1.00018,
    )
    endog, exog = _engel()
    res = QuantRegSmoothed(endog, exog).fit(gamma_start=1, gamma_end=1e-3, shrink=10)
    assert res.n_stages == 4
    assert_allclose(res.gamma, 1.00018e-3, rtol=1e-12)


def test_smoothed_pandas_names():
    data = sm.datasets.engel.load_pandas().data
    exog = sm.add_constant(data["income"])
    res = QuantRegSmoothed(data["foodexp"], exog).fit()
    assert isinstance(res.params, pd.Series)
    assert list(res.params.index) == ["const", "income"]
    assert list(res.bse.index) == ["const", "income"]
    assert list(res.conf_int().index) == ["const", "income"]
    expected = QuantRegSmoothed(data["foodexp"].to_numpy(), exog.to_numpy()).fit()
    assert_allclose(res.params.to_numpy(), expected.params, rtol=1e-12)


def test_smoothed_formula():
    data = sm.datasets.engel.load_pandas().data
    res = QuantRegSmoothed.from_formula("foodexp ~ income", data, q=0.25).fit()
    assert list(res.params.index) == ["Intercept", "income"]
    pred = res.predict(data.iloc[:3])
    assert isinstance(pred, pd.Series)
    assert_allclose(
        pred.to_numpy(),
        res.params["Intercept"] + res.params["income"] * data["income"][:3],
        rtol=1e-12,
    )


def test_smoothed_summary():
    endog, exog = _engel()
    res = QuantRegSmoothed(endog, exog, q=0.25).fit()
    text = res.summary().as_text()
    assert "Smoothed BFGS" in text
    assert "Maximum Likelihood" not in text
    assert "Log-Likelihood" not in text
    assert f"{res.n_stages}" in text
    assert "0.2500" in text


@pytest.mark.parametrize("model", [QuantReg, QuantRegSmoothed])
def test_scalar_results_are_python_floats(model):
    rng = np.random.default_rng(0)
    x = sm.add_constant(rng.normal(size=50))
    res = model(x.sum(1) + rng.normal(size=50), x).fit()
    assert type(res.bandwidth) is float
    assert type(res.sparsity) is float
    if model is QuantRegSmoothed:
        assert type(res.gamma) is float


# R 4.6.2, quantreg 6.1: rq(TOTEMP ~ GNP + ARMED + YEAR, q, data = longley)
# with the Longley data of statsmodels, and the standard errors of
# summary(fit, se = "ker"), which are those of kernel="gau"
R_LONGLEY = {
    0.1: (
        [694654.913653, 0.0493604003253, 0.0373956436546, -332.109796695],
        [519851.928765, 0.0129665946614, 0.238867334985, 268.388996637],
    ),
    0.25: (
        [939190.066739, 0.0562008336806, -0.0127697637878, -458.440882881],
        [635129.298573, 0.0160465022446, 0.28675983735, 327.942587949],
    ),
    0.5: (
        [1667255.19317, 0.0752564095294, -0.0830265971169, -834.463950587],
        [1261217.6109, 0.032189346634, 0.476041997824, 651.42021551],
    ),
    0.75: (
        [2240038.62304, 0.0885085743446, 0.202951193237, -1130.34150016],
        [1067306.23483, 0.0256360916591, 0.534281008282, 551.330967809],
    ),
    0.9: (
        [2499005.31506, 0.10040744871, -0.367374595615, -1264.31563955],
        [904441.987036, 0.024222193575, 0.415606803946, 467.234116156],
    ),
}


def _longley():
    data = sm.datasets.longley.load_pandas().data
    exog = sm.add_constant(data[["GNP", "ARMED", "YEAR"]])
    return data["TOTEMP"], exog


@pytest.mark.parametrize("q", list(R_LONGLEY))
def test_longley_large_units_matches_r(q):
    # The cross products of this design are numerically
    # singular, and pinv dropped directions of the parameters
    endog, exog = _longley()
    res = QuantReg(endog, exog).fit(q, kernel="gau", bandwidth_scale="resid")
    params, bse = R_LONGLEY[q]
    assert_allclose(res.params, params, rtol=1e-6)
    assert_allclose(res.bse, bse, rtol=1e-6)
    assert res.df_resid == 12


@pytest.mark.parametrize("q", [0.25, 0.5])
@pytest.mark.parametrize("units", [1, 1000])
def test_smoothed_longley_large_units(q, units):
    # TOTEMP is in thousands, units=1000 is the number of people
    endog, exog = _longley()
    res = QuantRegSmoothed(units * endog, exog, q=q).fit(kernel="gau")
    params, bse = R_LONGLEY[q]
    # The smoothed estimate only approaches the quantile regression estimate
    assert_allclose(res.params, units * np.array(params), rtol=1e-4)
    assert_allclose(res.bse, units * np.array(bse), rtol=1e-4)


def _income_data(nobs=500):
    rng = np.random.default_rng(12345)
    exog = np.column_stack(
        [
            np.ones(nobs),
            rng.integers(20, 66, size=nobs),
            np.round(rng.lognormal(11.5, 1.0, size=nobs)),
        ]
    )
    endog = exog @ [5000, 300, 0.02] + 8000 * rng.standard_t(5, size=nobs)
    return np.round(endog), exog


@pytest.mark.parametrize("factor", [1e-6, 1e6, 1e9])
@pytest.mark.parametrize("vcov", ["robust", "iid"])
@pytest.mark.parametrize("model", [QuantReg, QuantRegSmoothed])
def test_units_of_exog(model, vcov, factor):
    endog, exog = _income_data()
    units = np.array([1, 1, factor])

    def fit(x):
        mod = model(endog, x)
        if model is QuantReg:
            return mod.fit(0.25, vcov=vcov, bandwidth_scale="resid")
        mod.q = 0.25
        return mod.fit(vcov=vcov)

    res = fit(exog)
    res_units = fit(exog * units)
    assert_allclose(res_units.params * units, res.params, rtol=1e-7)
    assert_allclose(res_units.bse * units, res.bse, rtol=1e-7)
    assert_allclose(res_units.sparsity, res.sparsity, rtol=1e-7)
    assert res_units.df_resid == res.df_resid == exog.shape[0] - 3
    if model is QuantReg:
        assert_allclose(res_units.prsquared, res.prsquared, rtol=1e-7)


# R 4.6.2, quantreg 6.1, rq and summary(se="ker"). engel is foodexp on income,
# longley is TOTEMP on all of the other variables
R_ENDOG_UNITS = {
    ("engel", 0.25): (
        [95.4835396346, 0.474103208193],
        [24.1639194919, 0.0295488223199],
    ),
    ("engel", 0.5): (
        [81.4822474169, 0.560180551209],
        [30.2153158528, 0.0373170354527],
    ),
    ("engel", 0.75): (
        [62.396585529, 0.644014139369],
        [29.1187560219, 0.0362160653556],
    ),
    ("longley", 0.25): (
        [
            -3875412.19487,
            98.4056909218,
            -0.0606472126632,
            -2.34714383978,
            -1.17852639634,
            0.0834077719986,
            2023.44509538,
        ],
        [
            1931468.18293,
            118.452590904,
            0.0587363949977,
            0.860478023791,
            0.328496424864,
            0.340749801864,
            991.835661505,
        ],
    ),
    ("longley", 0.5): (
        [
            -4356709.39553,
            -7.39706120745,
            -0.0523760173997,
            -2.24220095175,
            -1.1676320642,
            -0.0684938991123,
            2282.56034645,
        ],
        [
            1749992.49155,
            91.6938578121,
            0.0532023088059,
            0.795007901817,
            0.300566349708,
            0.279348025091,
            897.128599632,
        ],
    ),
    ("longley", 0.75): (
        [
            -2203537.80505,
            -13.0342042267,
            -0.00858736528624,
            -1.69760249926,
            -0.891471256322,
            0.0291205795284,
            1165.504855,
        ],
        [
            1043938.81287,
            107.040326067,
            0.0378249741371,
            0.573898723517,
            0.270136309794,
            0.352406167798,
            540.453354358,
        ],
    ),
}


@pytest.mark.parametrize("factor", [1e-6, 1, 1e6])
@pytest.mark.parametrize("name, q", list(R_ENDOG_UNITS))
def test_units_of_endog_matches_r(name, q, factor):
    # The smallest residual and p_tol were absolute, so the estimates were
    # wrong for small values of endog and did not converge for large ones
    data = getattr(sm.datasets, name).load_pandas().data
    if name == "engel":
        endog, exog = data["foodexp"], sm.add_constant(data[["income"]])
    else:
        endog, exog = data["TOTEMP"], sm.add_constant(data.drop(columns="TOTEMP"))
    res = QuantReg(factor * endog, exog).fit(q, kernel="gau", bandwidth_scale="resid")
    params, bse = R_ENDOG_UNITS[name, q]
    # IRLS stops at p_tol, R solves the linear program exactly
    assert_allclose(res.params / factor, params, rtol=1e-3)
    assert_allclose(res.bse / factor, bse, rtol=1e-3)
    assert res.iterations < 1000


# R 4.6.2, quantreg 6.1, rq and summary(se="ker") of foodexp ~ income - 1 and
# foodexp ~ income on engel
R_ENGEL_EXOG_UNITS = {
    (False, 0.25): ([0.554482518106], [0.0125263932354]),
    (False, 0.5): ([0.646430233983], [0.0118813808733]),
    (False, 0.9): ([0.751563181102], [0.010011741291]),
    (True, 0.25): (
        [95.4835396346, 0.474103208193],
        [24.1639194919, 0.0295488223199],
    ),
    (True, 0.5): (
        [81.4822474169, 0.560180551209],
        [30.2153158528, 0.0373170354527],
    ),
    (True, 0.9): (
        [67.3508720801, 0.686299480372],
        [22.5691951036, 0.0279602328287],
    ),
}


@pytest.mark.parametrize("factor", [1e-6, 1, 1e3, 1e6, 1e9])
@pytest.mark.parametrize("constant, q", list(R_ENGEL_EXOG_UNITS))
def test_units_of_exog_matches_r(constant, q, factor):
    # Without a constant the parameter of a regressor in large units changes by
    # less than p_tol while the fit is far from the optimum
    data = sm.datasets.engel.load_pandas().data
    exog = factor * data[["income"]]
    if constant:
        exog = sm.add_constant(exog)
    res = QuantReg(data["foodexp"], exog).fit(q, kernel="gau", bandwidth_scale="resid")
    params, bse = R_ENGEL_EXOG_UNITS[constant, q]
    units = np.ones(len(params))
    units[-1] = factor
    # IRLS stops at p_tol, R solves the linear program exactly
    assert_allclose(res.params * units, params, rtol=2e-5)
    assert_allclose(res.bse * units, bse, rtol=2e-5)


@pytest.mark.parametrize("p_tol", [1e-1, 1e-3])
def test_p_tol_meaning(p_tol):
    # Longley is ill-conditioned, the parameters still change a lot when the
    # fitted values hardly do. s is 160, so that the unit of p_tol is 1
    data = sm.datasets.longley.load_pandas().data
    exog = np.asarray(sm.add_constant(data.drop(columns="TOTEMP")))
    res = QuantReg(data["TOTEMP"], exog).fit(p_tol=p_tol, bandwidth_scale="resid")
    step = res.history["params"][-1] - res.history["params"][-2]
    assert np.max(np.abs(step)) <= p_tol
    assert np.sqrt(np.mean((exog @ step) ** 2)) <= p_tol


@pytest.mark.parametrize("base, factor", [(0.1, 1e-6), (100, 1e6)])
@pytest.mark.parametrize("p_tol", [1e-2, 1e-6])
def test_p_tol_units_of_endog(p_tol, base, factor):
    # The tolerance follows the units of endog below and above the scales
    # where it is p_tol
    data = sm.datasets.engel.load_pandas().data
    exog = sm.add_constant(data[["income"]])

    def fit(units):
        mod = QuantReg(units * data["foodexp"], exog)
        return mod.fit(p_tol=p_tol, bandwidth_scale="resid")

    res = fit(base)
    res_units = fit(factor)
    assert_allclose(res_units.params / factor, res.params / base, rtol=1e-7)
    assert_allclose(res_units.bse / factor, res.bse / base, rtol=1e-7)
    assert res_units.iterations == res.iterations


@pytest.mark.parametrize("factor", [1e-6, 1, 1e6])
def test_p_tol_large(factor):
    # The first iteration is OLS. It was compared with a vector of ones, and
    # was not run at all if p_tol was 10 or larger
    data = sm.datasets.engel.load_pandas().data
    exog = sm.add_constant(data[["income"]])
    res = QuantReg(factor * data["foodexp"], exog).fit(
        p_tol=1e6, bandwidth_scale="resid"
    )
    assert res.iterations == 2


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
@pytest.mark.parametrize("factor", [1e-6, 1, 1e6])
@pytest.mark.parametrize("q", [0.1, 0.5])
@pytest.mark.parametrize("slope", [0, 2])
def test_exact_fit_units_of_endog(slope, q, factor):
    # All residuals are zero up to rounding, slope=0 is a constant endog
    x = np.random.default_rng(2).standard_normal(200)
    params = factor * np.array([5.0, slope])
    exog = sm.add_constant(x)
    res = QuantReg(exog @ params, exog).fit(q, bandwidth_scale="resid")
    # atol, the slope of a constant endog is zero up to rounding
    assert_allclose(res.params, params, rtol=1e-10, atol=factor * 1e-10)
    assert res.iterations <= 5


@pytest.mark.parametrize("factor", [1, 1e9])
@pytest.mark.parametrize("model", [QuantReg, QuantRegSmoothed])
def test_collinear_large_units(model, factor):
    # A constant next to both dummies of a binary variable, the estimate is the
    # minimum norm one
    endog, exog = _income_data()
    exog = exog * [1, 1, factor]
    dummy = np.arange(exog.shape[0]) % 2
    exog = np.column_stack([exog, dummy])
    collinear = np.column_stack([exog, 1 - dummy])
    res_full = model(endog, exog).fit()
    res = model(endog, collinear).fit()

    assert res.df_resid == res_full.df_resid
    assert res.df_model == res_full.df_model
    assert_allclose(collinear @ res.params, exog @ res_full.params, rtol=1e-6)
    null = np.array([1, 0, 0, -1, -1]) / np.sqrt(3)
    # atol, the component in the null space is zero up to rounding
    atol = 1e-10 * np.linalg.norm(res.params)
    assert_allclose(null @ res.params, 0, atol=atol)
