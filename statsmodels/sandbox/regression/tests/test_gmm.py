"""
Tests of the deprecated linear IV classes in statsmodels.sandbox.regression.gmm

IV2SLS (with IVRegressionResults), LinearIVGMM and DistQuantilesGMM are
deprecated and will be removed in statsmodels 0.18.0, together
with these tests. The tests use the deprecated names.
"""

import numpy as np
from numpy.testing import assert_allclose, assert_equal
import pandas as pd
import pytest
from scipy import stats

from statsmodels.base.tests.test_gmm import (
    IVREG_BSE,
    IVREG_PARAMS,
    _mixed_units_data,
)
from statsmodels.iolib.summary import Summary
from statsmodels.regression.gmm import IVGMM
from statsmodels.regression.linear_model import OLS
from statsmodels.regression.tests.test_gmm import (
    CheckGMM,
    CheckGMMOnestep,
    bse,
    endog,
    exog,
    exog_st,
    instrument,
    params,
)
from statsmodels.sandbox.regression import gmm

pytestmark = pytest.mark.filterwarnings(
    r"ignore:statsmodels\.sandbox\.regression\.gmm\.\w+ is (deprecated|not used)"
    ":FutureWarning"
)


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


def test_iv2sls_summary_after_remove_data():
    # summary() must still work after remove_data() has been called
    mod = gmm.IV2SLS(endog, exog, instrument)
    res = mod.fit()

    assert isinstance(res.summary(), Summary)
    res.remove_data()
    assert isinstance(res.summary(), Summary)


def test_linear_ivgmm_mixed_units():
    # the pseudo-inverses of the normal equations and of the weights dropped
    # directions for instruments of different magnitude
    y, x, z = _mixed_units_data(1)
    res = gmm.LinearIVGMM(y, x, z).fit(
        maxiter=1,
        has_optimal_weights=False,
        wargs={"centered": False},
        optim_args={"disp": 0},
    )
    assert_allclose(res.params, IVREG_PARAMS, rtol=1e-8)
    assert_allclose(res.bse, IVREG_BSE, rtol=1e-6)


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

        mod = IVGMM(endog, exog, instrument)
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

        from statsmodels.regression.tests.results.results_gmm_griliches import (
            results_onestep as results,
        )

        cls.res2 = results

    def test_ivgmm(self):
        # the same estimate by IVGMM
        assert_allclose(self.res1.params, self.res3.params, rtol=1e-5)
        assert_allclose(self.res1.bse, self.res3.bse, rtol=1e-5)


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

        from statsmodels.regression.tests.results.results_ivreg2_griliches import (
            results_small as results,
        )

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


def test_noconstant():
    exog = exog_st[:, :-1]  # with const removed at end

    mod = gmm.IV2SLS(endog, exog, instrument)
    res = mod.fit()

    assert_equal(res.fvalue, np.nan)
    # smoke test
    summ = res.summary()
    assert_equal(len(summ.tables[1]), len(res.params) + 1)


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
