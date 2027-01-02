"""Tests that use cross-checks for generic methods

Should be easy to check consistency across models
Does not cover tsa

Initial cases copied from test_shrink_pickle

Created on Wed Oct 30 14:01:27 2013

Author: Josef Perktold
"""

from __future__ import annotations

from statsmodels.compat.pandas import assert_index_equal, assert_series_equal
from statsmodels.compat.platform import (
    PLATFORM_OSX,
    PLATFORM_WIN32,
)
from statsmodels.compat.pytest import pytest_warns

import contextlib

import numpy as np
from numpy.testing import (
    assert_,
    assert_allclose,
    assert_array_equal,
    assert_equal,
)
import pandas as pd
import pytest

import statsmodels.api as sm
from statsmodels.base.model import GenericLikelihoodModel
from statsmodels.formula._manager import FormulaManager
from statsmodels.formula.api import glm, ols
import statsmodels.tools._testing as smt
from statsmodels.tools.sm_exceptions import (
    HessianInversionWarning,
    SingularMatrixWarning,
    ValueWarning,
)
from statsmodels.tools.testing import warns_or_none


class CheckGenericMixinBase:

    def setup_method(self):
        nobs = 500
        rs = np.random.RandomState(987689)
        x = rs.randn(nobs, 3)
        x = sm.add_constant(x)
        self.exog = x
        self.xf = 0.25 * np.ones((2, 4))
        self.predict_kwds = {}
        self.transform_index = None

    def test_ttest_tvalues(self):
        # test that t_test has same results a params, bse, tvalues, ...
        smt.check_ttest_tvalues(self.results)

        res = self.results
        mat = np.eye(len(res.params))

        tt = res.t_test(mat[0], future_shape=True)

        def string_confint(alpha):
            return f"[{(alpha / 2):4.3F}      {(1 - alpha / 2):4.3F}]"

        summ = tt.summary()  # smoke test for #1323
        assert_allclose(tt.pvalue, res.pvalues[0], rtol=5e-10)
        assert_(string_confint(0.05) in str(summ))

        # issue #3116 alpha not used in column headers
        summ = tt.summary(alpha=0.1)
        ss = "[0.05       0.95]"  # different formatting
        assert_(ss in str(summ))

        summf = tt.summary_frame(alpha=0.1)
        pvstring_use_t = "P>|z|" if res.use_t is False else "P>|t|"
        tstring_use_t = "z" if res.use_t is False else "t"
        cols = [
            "coef",
            "std err",
            tstring_use_t,
            pvstring_use_t,
            "Conf. Int. Low",
            "Conf. Int. Upp.",
        ]
        assert_array_equal(summf.columns.values, cols)

    def test_ftest_pvalues(self):
        smt.check_ftest_pvalues(self.results)

    def test_fitted(self):
        smt.check_fitted(self.results)

    def test_predict_types(self):
        smt.check_predict_types(self.results)

    def _get_constrained(self, keep_index, keep_index_p):
        # override in some test classes, no fit_kwds yet, e.g., cov_type
        mod2 = self.results.model
        mod_cls = mod2.__class__
        init_kwds = mod2._get_init_kwds()
        mod = mod_cls(mod2.endog, mod2.exog[:, keep_index], **init_kwds)
        if self.use_start_params:
            res = mod.fit(start_params=self.results.params[keep_index_p], maxiter=500)
        else:
            res = mod.fit(maxiter=500)
        return res

    @pytest.mark.thread_unsafe(reason="Model is mutable including using del")
    def test_zero_collinear(self):
        if isinstance(self.results.model, (sm.GEE)):
            pytest.skip("GEE does not subclass LikelihoodModel")

        use_start_params = not isinstance(
            self.results.model, (sm.RLM, sm.OLS, sm.WLS, sm.GLM)
        )
        self.use_start_params = use_start_params  # attach for _get_constrained

        # create collinear model
        mod2 = self.results.model
        mod_cls = mod2.__class__
        init_kwds = mod2._get_init_kwds()
        ex = np.column_stack((mod2.exog, mod2.exog))
        mod = mod_cls(mod2.endog, ex, **init_kwds)

        keep_index = list(range(self.results.model.exog.shape[1]))
        keep_index_p = list(range(self.results.model.exog.shape[1]))
        k_vars = ex.shape[1]
        k_extra = 0
        if hasattr(mod, "k_extra") and mod.k_extra > 0:
            keep_index_p += list(range(k_vars, k_vars + mod.k_extra))
            k_extra = mod.k_extra
        # the second copy of the columns
        drop_index = list(range(k_vars // 2, k_vars))

        # TODO: Can we choose a test case without this issue?
        # If not, should we be getting this warning for all
        # model subclasses?
        warns = pytest_warns
        if isinstance(mod, sm.GLM):
            warn_cls = HessianInversionWarning
            # The warning comes from the fit of the full model with collinear
            # exog at the end of _fit_zeros, which is only used to create the
            # results instance. It is raised if np.linalg.inv raises a
            # LinAlgError for the singular Hessian. This depends on the
            # LAPACK library, for example it is not raised on Windows ARM64,
            # and on the build of NumPy for Pyodide: the wheels of NumPy 2.6
            # raise it, the older builds of Pyodide return NaN.
            warns = warns_or_none
        elif isinstance(mod, (sm.WLS, sm.GLS, sm.RLM)):
            warn_cls = SingularMatrixWarning
        else:
            warn_cls = None

        cov_types = ["nonrobust", "HC0"]

        for cov_type in cov_types:
            # Note: for RLM we only check default when cov_type is 'nonrobust'
            # cov_type is otherwise ignored
            if cov_type != "nonrobust" and (isinstance(self.results.model, sm.RLM)):
                return

            if use_start_params:
                start_params = np.zeros(k_vars + k_extra)
                method = self.results.mle_settings["optimizer"]
                # string in `method` is not mutable, so no need for copy
                sp = self.results.mle_settings["start_params"].copy()
                if self.transform_index is not None:
                    # work around internal transform_params, currently in NB
                    sp[self.transform_index] = np.exp(sp[self.transform_index])

                start_params[keep_index_p] = sp
                with warns(warn_cls):
                    res1 = mod._fit_collinear(
                        cov_type=cov_type,
                        start_params=start_params,
                        method=method,
                        disp=0,
                    )
                if cov_type != "nonrobust":
                    # reestimate original model to get robust cov
                    with warns(warn_cls):
                        res2 = self.results.model.fit(
                            cov_type=cov_type, start_params=sp, method=method, disp=0
                        )
            else:
                # TODO: _fit_collinear is clearly broken with OLS/WLS/GLS/RLM
                #  Should be fixed in one of these classes.
                #  For now just skip the test for these classes
                with warns(warn_cls):
                    # more special casing RLM
                    if isinstance(self.results.model, (sm.RLM)):
                        res1 = mod._fit_collinear()
                    else:
                        res1 = mod._fit_collinear(cov_type=cov_type)
                if cov_type != "nonrobust":
                    # reestimate original model to get robust cov
                    res2 = self.results.model.fit(cov_type=cov_type)

            if cov_type == "nonrobust":
                res2 = self.results

            # check fit optimizer arguments, if mle_settings is available
            if hasattr(res2, "mle_settings"):
                assert_equal(
                    res1.results_constrained.mle_settings["optimizer"],
                    res2.mle_settings["optimizer"],
                )
                if "start_params" in res2.mle_settings:
                    spc = res1.results_constrained.mle_settings["start_params"]
                    assert_allclose(
                        spc, res2.mle_settings["start_params"], rtol=1e-10, atol=1e-20
                    )
                    assert_equal(
                        res1.mle_settings["optimizer"], res2.mle_settings["optimizer"]
                    )
                    assert_allclose(
                        res1.mle_settings["start_params"],
                        res2.mle_settings["start_params"],
                        rtol=1e-10,
                        atol=1e-20,
                    )

            # Poisson has reduced precision in params, difficult optimization?
            assert_allclose(res1.params[keep_index_p], res2.params, rtol=1e-6)
            assert_allclose(res1.params[drop_index], 0, rtol=1e-10)
            assert_allclose(res1.bse[keep_index_p], res2.bse, rtol=1e-8)
            assert_allclose(res1.bse[drop_index], 0, rtol=1e-10)
            tvals1 = res1.tvalues[keep_index_p]
            assert_allclose(tvals1, res2.tvalues, rtol=5e-8)

            # See gh5993
            pvals1 = res1.pvalues[keep_index_p]
            assert_allclose(pvals1, res2.pvalues, rtol=1e-6, atol=1e-30)

            if hasattr(res1, "resid"):
                # discrete models, Logit do not have `resid` yet
                assert_allclose(res1.resid, res2.resid, rtol=1e-5, atol=1e-10)

            ex = res1.model.exog.mean(0)
            predicted1 = res1.predict(ex, **self.predict_kwds)
            predicted2 = res2.predict(ex[keep_index], **self.predict_kwds)
            assert_allclose(predicted1, predicted2, rtol=1e-8, atol=1e-11)

            ex = res1.model.exog[:5]
            kwds = getattr(self, "predict_kwds_5", {})

            predicted1 = res1.predict(ex, **kwds)
            predicted2 = res2.predict(ex[:, keep_index], **kwds)
            assert_allclose(predicted1, predicted2, rtol=1e-8, atol=1e-11)


# subclasses for individual models, unchanged from test_shrink_pickle
# TODO: check if setup_class is faster than setup


class CheckGenericMixin(CheckGenericMixinBase):
    def test_zero_constrained(self):
        # not completely generic yet
        if isinstance(self.results.model, (sm.GEE)):
            # GEE does not subclass LikelihoodModel
            pytest.skip("GEE does not subclass LikelihoodModel")

        use_start_params = not isinstance(self.results.model, (sm.RLM, sm.OLS, sm.WLS))
        self.use_start_params = use_start_params  # attach for _get_constrained

        keep_index = list(range(self.results.model.exog.shape[1]))
        # index for params might include extra params
        keep_index_p = list(range(self.results.params.shape[0]))
        drop_index = [1]
        for i in drop_index:
            del keep_index[i]
            del keep_index_p[i]

        if use_start_params:
            res1 = self.results.model._fit_zeros(
                keep_index, maxiter=500, start_params=self.results.params
            )
        else:
            res1 = self.results.model._fit_zeros(keep_index, maxiter=500)

        res2 = self._get_constrained(keep_index, keep_index_p)

        assert_allclose(res1.params[keep_index_p], res2.params, rtol=1e-10, atol=1e-10)
        assert_equal(res1.params[drop_index], 0)
        assert_allclose(res1.bse[keep_index_p], res2.bse, rtol=1e-10, atol=1e-10)
        assert_equal(res1.bse[drop_index], 0)
        # OSX has many slight failures on this test
        tol = 1e-8 if PLATFORM_OSX else 1e-10
        tvals1 = res1.tvalues[keep_index_p]
        assert_allclose(tvals1, res2.tvalues, rtol=tol, atol=tol)

        # See gh5993
        pvals1 = res1.pvalues[keep_index_p]
        assert_allclose(pvals1, res2.pvalues, rtol=tol, atol=tol)

        if hasattr(res1, "resid"):
            # discrete models, Logit do not have `resid` yet
            # atol discussion at gh-5158
            rtol = 1e-10
            atol = 1e-12
            if PLATFORM_OSX or PLATFORM_WIN32:
                # GH 5628
                rtol = 1e-8
                atol = 1e-10
            assert_allclose(res1.resid, res2.resid, rtol=rtol, atol=atol)

        ex = self.results.model.exog.mean(0)
        predicted1 = res1.predict(ex, **self.predict_kwds)
        predicted2 = res2.predict(ex[keep_index], **self.predict_kwds)
        assert_allclose(predicted1, predicted2, rtol=1e-10)

        ex = self.results.model.exog[:5]
        predicted1 = res1.predict(ex, **self.predict_kwds)
        predicted2 = res2.predict(ex[:, keep_index], **self.predict_kwds)
        assert_allclose(predicted1, predicted2, rtol=1e-10)


@pytest.fixture
def data():
    nobs = 500
    rs = np.random.RandomState(987689)
    x = rs.randn(nobs, 3)
    x = sm.add_constant(x)
    xf = 0.25 * np.ones((2, 4))
    predict_kwds = {}
    transform_index = None
    return x, xf, predict_kwds, transform_index


@pytest.fixture
def fit_model(data):
    x, _, _, _ = data
    rs = np.random.RandomState(987689)
    y = x.sum(axis=1) + rs.randn(x.shape[0])
    res = sm.OLS(y, x).fit()
    return res


def test_ttest_tvalues(fit_model):
    # test that t_test has same results a params, bse, tvalues, ...
    smt.check_ttest_tvalues(fit_model)

    res = fit_model
    mat = np.eye(len(res.params))

    tt = res.t_test(mat[0], future_shape=True)

    def string_confint(alpha):
        return f"[{(alpha / 2):4.3F}      {(1 - alpha / 2):4.3F}]"

    summ = tt.summary()  # smoke test for #1323
    assert_allclose(tt.pvalue, res.pvalues[0], rtol=5e-10)
    assert_(string_confint(0.05) in str(summ))

    # issue #3116 alpha not used in column headers
    summ = tt.summary(alpha=0.1)
    ss = "[0.05       0.95]"  # different formatting
    assert_(ss in str(summ))

    summf = tt.summary_frame(alpha=0.1)
    pvstring_use_t = "P>|z|" if res.use_t is False else "P>|t|"
    tstring_use_t = "z" if res.use_t is False else "t"
    cols = [
        "coef",
        "std err",
        tstring_use_t,
        pvstring_use_t,
        "Conf. Int. Low",
        "Conf. Int. Upp.",
    ]
    assert_array_equal(summf.columns.values, cols)


class _KnownScaleLeastSquares(GenericLikelihoodModel):
    # The Gaussian loglikelihood of endog - offset with known standard
    # deviation sigma, up to a constant, so that the maximizer is weighted
    # least squares. offset and sigma are keyword arguments of the model, so
    # they are among the keywords that recreate the model, as the offset of
    # OrderedModel. sigma is a scalar or an array of the observations.
    def __init__(self, endog, exog, offset=None, sigma=None, **kwds):
        super().__init__(endog, exog, offset=offset, sigma=sigma, **kwds)

    def _wresid(self, params):
        resid = self.endog - np.asarray(self.offset) - self.exog @ params
        return resid / np.asarray(self.sigma)

    def loglike(self, params):
        wresid = self._wresid(params)
        return -0.5 * (wresid @ wresid)

    def score(self, params):
        wexog = self.exog / np.asarray(self.sigma)[..., None]
        return wexog.T @ self._wresid(params)

    def hessian(self, params):
        wexog = self.exog / np.asarray(self.sigma)[..., None]
        return -wexog.T @ wexog


@pytest.mark.parametrize("pandas", [False, True])
@pytest.mark.parametrize("sigma_shape", ["scalar", "single", "nobs"])
def test_bootstrap_resamples_init_arrays(pandas, sigma_shape):
    # bootstrap resampled endog and exog, but passed the offset and the other
    # arrays of the observations in the model keywords unchanged
    nobs = 40
    rng = np.random.default_rng(20261208)
    exog = np.column_stack((np.ones(nobs), rng.standard_normal(nobs)))
    offset = rng.uniform(-3, 3, size=nobs)
    sigma = {
        "scalar": np.asarray(2.0),
        "single": np.array([2.0]),
        "nobs": rng.uniform(0.5, 2, size=nobs),
    }[sigma_shape]
    endog = offset + exog @ [1.0, 0.5] + sigma * rng.standard_normal(nobs)
    if pandas:
        index = pd.date_range("2000-01-01", periods=nobs, freq="D")
        endog = pd.Series(endog, index=index, name="y")
        exog = pd.DataFrame(exog, index=index, columns=["const", "x"])
        offset = pd.Series(offset, index=index, name="offset")
    res = _KnownScaleLeastSquares(endog, exog, offset=offset, sigma=sigma).fit(
        method="newton", disp=0
    )

    nrep = 3
    _, _, boot_params = res.bootstrap(nrep=nrep, method="newton", rng=123)

    # weighted least squares on the rows that bootstrap draws
    endog, exog, offset = map(np.asarray, (endog, exog, offset))
    sigma = np.broadcast_to(sigma, (nobs,))
    rng_boot = np.random.default_rng(123)
    expected = []
    for _ in range(nrep):
        idx = rng_boot.integers(nobs, size=nobs)
        wexog = exog[idx] / sigma[idx, None]
        wendog = (endog[idx] - offset[idx]) / sigma[idx]
        expected.append(np.linalg.lstsq(wexog, wendog, rcond=None)[0])
    # Newton reaches the maximizer of the quadratic loglikelihood in one step
    assert_allclose(boot_params, expected, rtol=1e-10)


class TestGenericOLS(CheckGenericMixin):

    def setup_method(self):
        # fit for each test, because results will be changed by test
        super().setup_method()
        x = self.exog
        rs = np.random.RandomState(987689)
        y = x.sum(axis=1) + rs.randn(x.shape[0])
        self.results = sm.OLS(y, self.exog).fit()


class TestGenericOLSOneExog(CheckGenericMixin):
    # check with single regressor (no constant)

    def setup_method(self):
        # fit for each test, because results will be changed by test
        super().setup_method()
        x = self.exog[:, 1]
        rs = np.random.RandomState(987689)
        y = x + rs.randn(x.shape[0])
        self.results = sm.OLS(y, x).fit()

    def test_zero_constrained(self):
        # override, we cannot remove the only regressor
        pytest.skip("Override since cannot remove the only regressor")


class TestGenericWLS(CheckGenericMixin):

    def setup_method(self):
        # fit for each test, because results will be changed by test
        super().setup_method()
        x = self.exog
        rs = np.random.RandomState(987689)
        y = x.sum(axis=1) + rs.randn(x.shape[0])
        self.results = sm.WLS(y, self.exog, weights=np.ones(len(y))).fit()


class TestGenericPoisson(CheckGenericMixin):

    def setup_method(self):
        # fit for each test, because results will be changed by test
        super().setup_method()
        x = self.exog
        rs = np.random.RandomState(987689)
        y_count = rs.poisson(np.exp(x.sum(1) - x.mean()))
        model = sm.Poisson(y_count, x)
        # use start_params to converge faster
        start_params = np.array([0.75334818, 0.99425553, 1.00494724, 1.00247112])
        self.results = model.fit(start_params=start_params, method="bfgs", disp=0)


class TestGenericPoissonOffset(CheckGenericMixin):

    def setup_method(self):
        # fit for each test, because results will be changed by test
        super().setup_method()
        x = self.exog
        nobs = x.shape[0]
        rs = np.random.RandomState(987689)
        y_count = rs.poisson(np.exp(x.sum(1) - x.mean()))
        model = sm.Poisson(
            y_count, x, offset=0.01 * np.ones(nobs), exposure=np.ones(nobs)
        )  # bug with default
        # use start_params to converge faster
        start_params = np.array([0.75334818, 0.99425553, 1.00494724, 1.00247112])
        self.results = model.fit(start_params=start_params, method="bfgs", disp=0)

        self.predict_kwds_5 = dict(exposure=0.01 * np.ones(5), offset=np.ones(5))
        self.predict_kwds = dict(exposure=1, offset=0)


class TestGenericNegativeBinomial(CheckGenericMixin):

    def setup_method(self):
        # fit for each test, because results will be changed by test
        super().setup_method()
        data = sm.datasets.randhie.load()
        data.exog = np.asarray(data.exog)
        data.endog = np.asarray(data.endog)
        exog = sm.add_constant(data.exog, prepend=False)
        mod = sm.NegativeBinomial(data.endog, exog)
        start_params = np.array(
            [
                -0.05783623,
                -0.26655806,
                0.04109148,
                -0.03815837,
                0.2685168,
                0.03811594,
                -0.04426238,
                0.01614795,
                0.17490962,
                0.66461151,
                1.29259570,
            ]
        )
        self.results = mod.fit(start_params=start_params, disp=0, maxiter=500)
        self.transform_index = -1


class TestGenericLogit(CheckGenericMixin):

    def setup_method(self):
        # fit for each test, because results will be changed by test
        super().setup_method()
        x = self.exog
        nobs = x.shape[0]
        rs = np.random.RandomState(987689)
        y_bin = (rs.rand(nobs) < 1.0 / (1 + np.exp(x.sum(1) - x.mean()))).astype(int)
        model = sm.Logit(y_bin, x)  # ,exposure=np.ones(nobs), offset=np.zeros(nobs))
        # # bug with default
        # use start_params to converge faster
        start_params = np.array([-0.73403806, -1.00901514, -0.97754543, -0.95648212])
        self.results = model.fit(start_params=start_params, method="bfgs", disp=0)


class TestGenericRLM(CheckGenericMixin):

    def setup_method(self):
        # fit for each test, because results will be changed by test
        super().setup_method()
        x = self.exog
        rs = np.random.RandomState(987689)
        y = x.sum(axis=1) + rs.randn(x.shape[0])
        self.results = sm.RLM(y, self.exog).fit()


class TestGenericGLM(CheckGenericMixin):

    def setup_method(self):
        # fit for each test, because results will be changed by test
        super().setup_method()
        x = self.exog
        rs = np.random.RandomState(987689)
        y = x.sum(axis=1) + rs.randn(x.shape[0])
        self.results = sm.GLM(y, self.exog).fit()

    @pytest.mark.thread_unsafe(reason="Modifies the model object in test")
    def test_zero_constrained(self):
        super().test_zero_constrained()


class TestGenericGLMPoissonOffset(CheckGenericMixin):

    def setup_method(self):
        # fit for each test, because results will be changed by test
        super().setup_method()
        x = self.exog
        nobs = x.shape[0]
        rs = np.random.RandomState(987689)
        y_count = rs.poisson(np.exp(x.sum(1) - x.mean()))
        model = sm.GLM(
            y_count,
            x,
            family=sm.families.Poisson(),
            offset=0.01 * np.ones(nobs),
            exposure=np.ones(nobs),
        )
        # use start_params to converge faster
        start_params = np.array([0.75334818, 0.99425553, 1.00494724, 1.00247112])
        self.results = model.fit(start_params=start_params, method="bfgs", disp=0)

        self.predict_kwds_5 = dict(exposure=0.01 * np.ones(5), offset=np.ones(5))
        self.predict_kwds = dict(exposure=1, offset=0)

    @pytest.mark.thread_unsafe(reason="Modifies the model object in test")
    def test_zero_constrained(self):
        super().test_zero_constrained()


class TestGenericGEEPoisson(CheckGenericMixin):

    def setup_method(self):
        # fit for each test, because results will be changed by test
        super().setup_method()
        x = self.exog
        rs = np.random.RandomState(987689)
        y_count = rs.poisson(np.exp(x.sum(1) - x.mean()))
        groups = rs.randint(0, 4, size=x.shape[0])
        # use start_params to speed up test, difficult convergence not tested

        start_params = np.array([0.0, 1.0, 1.0, 1.0])

        vi = sm.cov_struct.Independence()
        family = sm.families.Poisson()
        self.results = sm.GEE(
            y_count, self.exog, groups, family=family, cov_struct=vi
        ).fit(start_params=start_params)


class TestGenericGEEPoissonNaive(CheckGenericMixin):

    def setup_method(self):
        # fit for each test, because results will be changed by test
        super().setup_method()
        x = self.exog
        rs = np.random.RandomState(987689)
        # y_count = rs.poisson(np.exp(x.sum(1) - x.mean()))

        y_count = rs.poisson(np.exp(x.sum(1) - x.sum(1).mean(0)))
        groups = rs.randint(0, 4, size=x.shape[0])
        # use start_params to speed up test, difficult convergence not tested

        start_params = np.array([0.0, 1.0, 1.0, 1.0])

        vi = sm.cov_struct.Independence()
        family = sm.families.Poisson()
        self.results = sm.GEE(
            y_count, self.exog, groups, family=family, cov_struct=vi
        ).fit(start_params=start_params, cov_type="naive")


class TestGenericGEEPoissonBC(CheckGenericMixin):

    def setup_method(self):
        # fit for each test, because results will be changed by test
        super().setup_method()
        x = self.exog
        rs = np.random.RandomState(987689)
        # y_count = rs.poisson(np.exp(x.sum(1) - x.mean()))
        y_count = rs.poisson(np.exp(x.sum(1) - x.sum(1).mean(0)))
        groups = rs.randint(0, 4, size=x.shape[0])
        # use start_params to speed up test, difficult convergence not tested
        start_params = np.array([0.0, 1.0, 1.0, 1.0])
        # params_est = np.array([-0.0063238 ,  0.99463752,  1.02790201,  0.98080081])

        vi = sm.cov_struct.Independence()
        family = sm.families.Poisson()
        mod = sm.GEE(y_count, self.exog, groups, family=family, cov_struct=vi)
        self.results = mod.fit(start_params=start_params, cov_type="bias_reduced")


# Other test classes


class CheckAnovaMixin:

    def setup_method(self):
        import statsmodels.stats.tests.test_anova as ttmod

        self.data = ttmod.kidney_table.drop([0, 1, 2])
        self.initialize()

    def test_combined(self):
        res = self.res
        wa = res.wald_test_terms(
            skip_single=False, combine_terms=["Duration", "Weight"], scalar=True
        )
        eye = np.eye(len(res.params))
        c_const = eye[0]
        c_w = eye[[2, 3]]
        c_d = eye[1]
        c_dw = eye[[4, 5]]
        c_weight = eye[2:6]
        c_duration = eye[[1, 4, 5]]

        compare_waldres(res, wa, [c_const, c_d, c_w, c_dw, c_duration, c_weight])

    def test_categories(self):
        # test only multicolumn terms
        res = self.res
        wa = res.wald_test_terms(skip_single=True, scalar=True)
        eye = np.eye(len(res.params))
        c_w = eye[[2, 3]]
        c_dw = eye[[4, 5]]

        compare_waldres(res, wa, [c_w, c_dw])


def compare_waldres(res, wa, constrasts):
    for i, c in enumerate(constrasts):
        wt = res.wald_test(c, scalar=True)
        assert_allclose(wa.table.values[i, 0], wt.statistic)
        assert_allclose(wa.table.values[i, 1], wt.pvalue)
        # df should match the rank-adjusted value from wald_test
        if res.use_t:
            df = int(wt.df_num)
        else:
            df = int(wt.df_denom)
        assert_equal(wa.table.values[i, 2], df)
        # attributes
        assert_allclose(wa.statistic[i], wt.statistic)
        assert_allclose(wa.pvalues[i], wt.pvalue)
        assert_equal(wa.df_constraints[i], df)
        if res.use_t:
            assert_equal(wa.df_denom[i], res.df_resid)

    col_names = wa.col_names
    if res.use_t:
        assert_equal(wa.distribution, "F")
        assert_equal(col_names[0], "F")
        assert_equal(col_names[1], "P>F")
    else:
        assert_equal(wa.distribution, "chi2")
        assert_equal(col_names[0], "chi2")
        assert_equal(col_names[1], "P>chi2")

    # SMOKETEST
    wa.summary_frame()


class TestWaldAnovaOLS(CheckAnovaMixin):

    def initialize(self):
        mod = ols("np.log(Days+1) ~ C(Duration, Sum)*C(Weight, Sum)", self.data)
        self.res = mod.fit(use_t=False)

    def test_noformula(self):
        # this verifies single and composite constraints against explicit
        #     wald test
        endog = self.res.model.endog
        exog = self.res.model.data.orig_exog
        exog = pd.DataFrame(exog)

        res = sm.OLS(endog, exog).fit()
        wa = res.wald_test_terms(
            skip_single=False, combine_terms=["Duration", "Weight"], scalar=True
        )
        eye = np.eye(len(res.params))

        c_single = list(eye)
        c_weight = eye[2:6]
        c_duration = eye[[1, 4, 5]]

        compare_waldres(res, wa, c_single + [c_duration, c_weight])

        # assert correct df_constraints, see #5475 for bug in single constraint
        df_constraints = [1] * len(c_single) + [3, 4]
        assert_equal(wa.df_constraints, df_constraints)


class TestWaldAnovaOLSF(CheckAnovaMixin):

    def initialize(self):
        mod = ols("np.log(Days+1) ~ C(Duration, Sum)*C(Weight, Sum)", self.data)
        self.res = mod.fit()  # default use_t=True

    def test_predict_missing(self):
        ex = self.data[:5].copy()
        ex.iloc[0, 1] = np.nan
        predicted1 = self.res.predict(ex)
        predicted2 = self.res.predict(ex[1:])

        assert_index_equal(predicted1.index, ex.index)
        assert_series_equal(predicted1.iloc[1:], predicted2)
        assert_equal(predicted1.values[0], np.nan)


class TestWaldAnovaGLM(CheckAnovaMixin):

    def initialize(self):
        mod = glm("np.log(Days+1) ~ C(Duration, Sum)*C(Weight, Sum)", self.data)
        self.res = mod.fit(use_t=False)


class TestWaldAnovaPoisson(CheckAnovaMixin):

    def initialize(self):
        from statsmodels.discrete.discrete_model import Poisson

        mod = Poisson.from_formula("Days ~ C(Duration, Sum)*C(Weight, Sum)", self.data)
        self.res = mod.fit(cov_type="HC0")


class TestWaldAnovaNegBin(CheckAnovaMixin):

    def initialize(self):
        from statsmodels.discrete.discrete_model import NegativeBinomial

        formula = "Days ~ C(Duration, Sum)*C(Weight, Sum)"
        mod = NegativeBinomial.from_formula(formula, self.data, loglike_method="nb2")
        self.res = mod.fit()


class TestWaldAnovaNegBin1(CheckAnovaMixin):

    def initialize(self):
        from statsmodels.discrete.discrete_model import NegativeBinomial

        formula = "Days ~ C(Duration, Sum)*C(Weight, Sum)"
        mod = NegativeBinomial.from_formula(formula, self.data, loglike_method="nb1")
        self.res = mod.fit(cov_type="HC0")


class CheckPairwise:

    def test_default(self):
        res = self.res

        tt = res.t_test(self.constraints)

        pw = res.t_test_pairwise(self.term_name)
        pw_frame = pw.result_frame
        assert_allclose(pw_frame.iloc[:, :6].values, tt.summary_frame().values)


class TestTTestPairwiseOLS(CheckPairwise):

    def setup_method(self):
        from statsmodels.formula.api import ols
        import statsmodels.stats.tests.test_anova as ttmod

        test = ttmod.TestAnova3()
        test.setup_class()
        self.data = test.data.drop([0, 1, 2])

        mod = ols("np.log(Days+1) ~ C(Duration) + C(Weight)", self.data)
        self.res = mod.fit()
        self.term_name = "C(Weight)"
        self.constraints = [
            "C(Weight)[T.2]",
            "C(Weight)[T.3]",
            "C(Weight)[T.3] - C(Weight)[T.2]",
        ]

    def test_alpha(self):
        pw1 = self.res.t_test_pairwise(
            self.term_name, method="hommel", factor_labels="A B C".split()
        )
        pw2 = self.res.t_test_pairwise(self.term_name, method="hommel", alpha=0.01)
        assert_allclose(
            pw1.result_frame.iloc[:, :7].values,
            pw2.result_frame.iloc[:, :7].values,
            rtol=1e-10,
        )
        assert_equal(pw1.result_frame.iloc[:, -1].values, [True] * 3)
        assert_equal(pw2.result_frame.iloc[:, -1].values, [False, True, False])

        assert_equal(
            pw1.result_frame.index.values, np.array(["B-A", "C-A", "C-B"], dtype=object)
        )


class TestTTestPairwiseOLS2(CheckPairwise):

    def setup_method(self):
        from statsmodels.formula.api import ols
        import statsmodels.stats.tests.test_anova as ttmod

        test = ttmod.TestAnova3()
        test.setup_class()
        self.data = test.data.drop([0, 1, 2])

        mod = ols("np.log(Days+1) ~ C(Weight) + C(Duration)", self.data)
        self.res = mod.fit()
        self.term_name = "C(Weight)"
        self.constraints = [
            "C(Weight)[T.2]",
            "C(Weight)[T.3]",
            "C(Weight)[T.3] - C(Weight)[T.2]",
        ]


class TestTTestPairwiseOLS3(CheckPairwise):

    def setup_method(self):
        from statsmodels.formula.api import ols
        import statsmodels.stats.tests.test_anova as ttmod

        test = ttmod.TestAnova3()
        test.setup_class()
        self.data = test.data.drop([0, 1, 2])

        mod = ols("np.log(Days+1) ~ C(Weight) + C(Duration) - 1", self.data)
        self.res = mod.fit()
        self.term_name = "C(Weight)"
        self.constraints = [
            "C(Weight)[2] - C(Weight)[1]",
            "C(Weight)[3] - C(Weight)[1]",
            "C(Weight)[3] - C(Weight)[2]",
        ]


class TestTTestPairwiseOLS4(CheckPairwise):

    def setup_method(self):
        from statsmodels.formula.api import ols
        import statsmodels.stats.tests.test_anova as ttmod

        test = ttmod.TestAnova3()
        test.setup_class()
        self.data = test.data.drop([0, 1, 2])

        mod = ols("np.log(Days+1) ~ C(Weight, Treatment(2)) + C(Duration)", self.data)
        self.res = mod.fit()
        self.term_name = "C(Weight, Treatment(2))"
        self.constraints = [
            "-C(Weight, Treatment(2))[T.1]",
            "C(Weight, Treatment(2))[T.3] - C(Weight, Treatment(2))[T.1]",
            "C(Weight, Treatment(2))[T.3]",
        ]


class TestTTestPairwisePoisson(CheckPairwise):

    def setup_method(self):
        from statsmodels.discrete.discrete_model import Poisson
        import statsmodels.stats.tests.test_anova as ttmod

        test = ttmod.TestAnova3()
        test.setup_class()
        self.data = test.data.drop([0, 1, 2])

        mod = Poisson.from_formula("Days ~ C(Duration) + C(Weight)", self.data)
        self.res = mod.fit(cov_type="HC0")
        self.term_name = "C(Weight)"
        self.constraints = [
            "C(Weight)[T.2]",
            "C(Weight)[T.3]",
            "C(Weight)[T.3] - C(Weight)[T.2]",
        ]


class TestWaldAnovaRankDeficient:
    """Test wald_test_terms reports rank-adjusted df for rank-deficient models.

    Regression test for GH#9686.
    """

    def setup_method(self):
        rs = np.random.RandomState(4567)
        n = 60
        fertilizer = np.repeat(["A", "B", "C"], n // 3)
        # tech0 is nested: not all fertilizer x tech0 combos exist
        tech0 = []
        for f in fertilizer:
            if f == "A":
                tech0.append(rs.choice(["t1", "t2"]))
            elif f == "B":
                tech0.append(rs.choice(["t1", "t3"]))
            else:
                tech0.append(rs.choice(["t2", "t3"]))

        data = pd.DataFrame({
            "y": rs.randn(n),
            "fertilizer": fertilizer,
            "tech0": tech0,
        })
        mod = ols("y ~ C(fertilizer) * C(tech0)", data)
        with pytest.warns(SingularMatrixWarning, match="rank-deficient"):
            # Intentionally singular, _fit_collinear doesn't even work
            self.res = mod._fit_collinear()

    def test_df_rank_adjusted(self):
        # The interaction term has 4 columns but only 1 is non-redundant
        res = self.res
        # The rank deficient interaction term warns
        with pytest.warns(ValueWarning, match="covariance of constraints"):
            wa = res.wald_test_terms(scalar=True)

        # Check each term's df matches what wald_test returns
        mgr = FormulaManager()
        model_spec = getattr(res.model.data, "model_spec", None)
        identity = np.eye(len(res.params))

        for i, term in enumerate(model_spec.terms):
            cols = mgr.get_slice(model_spec, term)
            constraint = identity[cols]
            # Only the last term, the rank deficient interaction, warns
            if i == len(model_spec.terms) - 1:
                ctx = pytest.warns(ValueWarning, match="covariance of constraints")
            else:
                ctx = contextlib.nullcontext()
            with ctx:
                wt = res.wald_test(constraint, scalar=True)
            expected_df = int(wt.df_num)
            reported_df = int(wa.table.iloc[i]["df_constraint"])
            assert_equal(
                reported_df, expected_df,
                err_msg=f"df_constraint mismatch for term {i}"
            )

    def test_interaction_df_less_than_nominal(self):
        # The interaction has 4 constraint rows but rank < 4
        res = self.res
        # The rank deficient interaction term warns
        with pytest.warns(ValueWarning, match="covariance of constraints"):
            wa = res.wald_test_terms(scalar=True)
        interaction_df = int(wa.table.iloc[-1]["df_constraint"])
        # With missing cells, the interaction rank is less than 4
        assert interaction_df < 4


class _NormalUnnamedParams(GenericLikelihoodModel):
    # Gaussian loglikelihood with the mean exog @ params[:-1], or params[0]
    # without exog, and the log of the standard deviation params[-1]. Without
    # exog no parameter has a name, with exog the last one has none.
    def loglikeobs(self, params):
        mean = params[0] if self.exog is None else self.exog @ params[:-1]
        resid = (self.endog - mean) / np.exp(params[-1])
        return -0.5 * (np.log(2 * np.pi) + resid**2) - params[-1]


class _NormalDeclaredExtraParams(_NormalUnnamedParams):
    # declares the parameters without names as extra parameters, with their
    # degrees of freedom, as a subclass that sets k_extra does
    def __init__(self, endog):
        super().__init__(endog)
        self.k_extra = 2
        self.df_model = 0
        self.df_resid = len(endog) - 2


@pytest.mark.parametrize("case", ["no-exog", "exog", "declared-extra"])
def test_generic_refit_unnamed_params(case):
    # The first fit named the parameters without names after the results were
    # created, which made them extra parameters and subtracted them from
    # df_resid again. Without exog, the first fit counted them in df_model,
    # too, which doubled their number in aic and bic, and the next fit warned
    # that df_model and df_resid differ. With exog, the first fit warned and
    # did not subtract them from df_resid. If the model declared them in
    # k_extra and df_resid, the next fit warned.
    rng = np.random.default_rng(20261208)
    nobs = 50
    x = rng.standard_normal(nobs)
    endog = 1.0 + 0.5 * x + rng.standard_normal(nobs)
    if case == "exog":
        model = _NormalUnnamedParams(endog, np.column_stack([np.ones(nobs), x]))
        names, df_model = ["const", "x1", "par0"], 1
    elif case == "no-exog":
        model = _NormalUnnamedParams(endog)
        names, df_model = ["par0", "par1"], 0
    else:
        model = _NormalDeclaredExtraParams(endog)
        names, df_model = ["par0", "par1"], 0
    k_params = len(names)
    start_params = np.zeros(k_params)
    with pytest_warns(None):
        res1 = model.fit(start_params=start_params, method="bfgs", disp=0)
        res2 = model.fit(start_params=start_params, method="bfgs", disp=0)
    assert model.exog_names == names
    assert_allclose(res2.params, res1.params, rtol=1e-12)
    for res in [res1, res2]:
        assert_allclose(res.df_model, df_model, rtol=1e-12)
        assert_allclose(res.df_resid, nobs - k_params, rtol=1e-12)
        assert_allclose(res.aic, -2 * res.llf + 2 * k_params, rtol=1e-12)
        bic = -2 * res.llf + np.log(nobs) * k_params
        assert_allclose(res.bic, bic, rtol=1e-12)


def test_conf_int_alpha_validation():
    # alpha outside (0, 1) previously returned inf/-inf or reversed bounds
    # silently from conf_int, t_test intervals, and prediction intervals
    rng = np.random.RandomState(0)
    x = rng.normal(size=60)
    y = 0.5 * x + rng.normal(size=60)
    X = sm.add_constant(x)
    res = sm.OLS(y, X).fit()

    with pytest.raises(ValueError, match="alpha must be in the range"):
        res.conf_int(alpha=2)
    with pytest.raises(ValueError, match="alpha must be in the range"):
        res.conf_int(alpha=-1)
    with pytest.raises(ValueError, match="alpha must be in the range"):
        res.t_test([0, 1], future_shape=True).conf_int(alpha=2)
    with pytest.raises(ValueError, match="alpha must be in the range"):
        res.get_prediction(X).conf_int(alpha=2)
    with pytest.raises(ValueError, match="alpha must be in the range"):
        res.get_prediction(X).summary_frame(alpha=2)
    assert np.isfinite(res.conf_int()).all()


def _ols_alpha_results():
    rng = np.random.default_rng(5821)
    exog = sm.add_constant(rng.standard_normal(60))
    return sm.OLS(exog.sum(1) + rng.standard_normal(60), exog).fit()


@pytest.mark.parametrize("alpha", [0, 1])
def test_conf_int_alpha_limits_deprecated(alpha):
    res = _ols_alpha_results()
    limits = np.array([res.params, res.params]).T
    if alpha == 0:
        limits = np.array([[-np.inf, np.inf]] * 2)
    with pytest.warns(FutureWarning, match="alpha equal to 0 or 1"):
        ci = res.conf_int(alpha=alpha)
    assert_allclose(ci, limits, rtol=1e-12)


def test_conf_int_alpha_array_deprecated():
    res = _ols_alpha_results()
    expected = np.vstack((res.conf_int(alpha=0.05)[0], res.conf_int(alpha=0.2)[1]))
    with pytest.warns(FutureWarning, match="An array alpha"):
        ci = res.conf_int(alpha=np.array([0.05, 0.2]))
    assert_allclose(ci, expected, rtol=1e-12)


@pytest.mark.parametrize(
    "alpha",
    [np.array([0.0, 0.1]), np.array([0.05, 95.0]), np.array([[0.05], [0.1]])],
    ids=["zero", "above_one", "column"],
)
def test_conf_int_alpha_array_invalid(alpha):
    res = _ols_alpha_results()
    with pytest.raises(TypeError, match="alpha must be"):
        res.conf_int(alpha=alpha)


@pytest.mark.parametrize("alpha", [0, 1])
def test_conf_int_alpha_limits_zero_se(alpha):
    # a constrained parameter has no standard error, 0 * inf is nan
    rng = np.random.default_rng(5821)
    exog = sm.add_constant(rng.standard_normal((60, 2)))
    endog = rng.poisson(np.exp(exog @ [0.5, 0.4, 0.0]))
    model = sm.GLM(endog, exog, family=sm.families.Poisson())
    res = model.fit_constrained("x2 = 0")
    assert res.bse[-1] == 0
    with pytest.raises(ValueError, match="alpha must be in the range"):
        res.conf_int(alpha=alpha)


@pytest.mark.parametrize("use_t", [False, True])
def test_wald_test_chi2_dist_args(use_t):
    # The chi2 Wald test holds its degrees of freedom in dist_args, as the F
    # and t tests do, so that dist and dist_args give its p-value. They were
    # passed as distargs, which ContrastResults ignored, so dist_args was ().
    from scipy import stats

    rng = np.random.default_rng(20261128)
    exog = sm.add_constant(rng.standard_normal((50, 3)))
    endog = exog @ [1.0, 0.5, 0.0, -0.25] + rng.standard_normal(50)
    res = sm.OLS(endog, exog).fit(use_t=use_t)
    r_matrix = np.eye(4)[1:]

    wt = res.wald_test(r_matrix, use_f=False, scalar=True)
    assert wt.distribution == "chi2"
    assert wt.dist_args == (3,)
    assert wt.df_denom == 3
    assert_allclose(wt.pvalue, stats.chi2.sf(wt.statistic, 3), rtol=1e-12)
    assert_allclose(wt.dist.sf(wt.statistic, *wt.dist_args), wt.pvalue, rtol=1e-12)
    ft = res.wald_test(r_matrix, use_f=True, scalar=True)
    assert ft.dist_args == (3, 46)

    # the degrees of freedom given or reduced to the rank of the constraints
    wt = res.wald_test(r_matrix, use_f=False, scalar=True, df_constraints=2)
    assert wt.dist_args == (2,)
    assert_allclose(wt.dist.sf(wt.statistic, *wt.dist_args), wt.pvalue, rtol=1e-12)
    with pytest.warns(ValueWarning, match="covariance of constraints"):
        wt = res.wald_test(r_matrix[[0, 0, 1]], use_f=False, scalar=True)
    assert wt.dist_args == (2,)
    assert_allclose(wt.pvalue, stats.chi2.sf(wt.statistic, 2), rtol=1e-12)


def test_invalid_missing_option_raises():
    # an unknown missing option was previously silently treated as 'none'
    rng = np.random.RandomState(0)
    x = rng.normal(size=30)
    y = 0.5 * x + rng.normal(size=30)
    X = sm.add_constant(x)
    # with missing values, the option matters and it is an error
    y_nan = y.copy()
    y_nan[3] = np.nan
    with pytest.raises(ValueError, match="missing must be one of"):
        sm.OLS(y_nan, X, missing="bogus")
    with pytest.raises(ValueError, match="missing must be one of"):
        sm.GLM(y_nan, X, missing="bogus")
    res = sm.OLS(y, X, missing="none").fit()
    assert np.isfinite(res.params).all()
    # without missing values it has no effect, which is deprecated
    for model in [sm.OLS, sm.GLM]:
        with pytest.warns(FutureWarning, match="missing='bogus' is deprecated"):
            res_bogus = model(y, X, missing="bogus").fit()
        assert_allclose(res_bogus.params, res.params, rtol=1e-12)


class _LeastSquaresOwnLoglike(GenericLikelihoodModel):
    # Least squares with its own methods given to GenericLikelihoodModel as
    # the loglike, score and hessian functions, so that a model recreated from
    # endog, exog and the init keywords has them, too
    def __init__(self, endog, exog, **kwds):
        super().__init__(
            endog,
            exog,
            loglike=self._loglike,
            score=self._score,
            hessian=self._hessian,
            **kwds,
        )

    def _loglike(self, params):
        resid = self.endog - self.exog @ params
        return -0.5 * resid @ resid

    def _score(self, params):
        return self.exog.T @ (self.endog - self.exog @ params)

    def _hessian(self, params):
        return -self.exog.T @ self.exog


def test_bootstrap_loglike_given_to_model():
    rng = np.random.default_rng(20261208)
    nobs = 30
    exog = sm.add_constant(rng.standard_normal(nobs))
    endog = exog @ [1.0, 0.5] + rng.standard_normal(nobs)

    # The loglike of another model depends only on params, so that every
    # replication would give the estimate of the original data. The model
    # recreated without it raised an AttributeError.
    mod = GenericLikelihoodModel(endog, exog, loglike=sm.OLS(endog, exog).loglike)
    res = mod.fit(method="bfgs", disp=0)
    with pytest.raises(NotImplementedError, match="loglike function is given"):
        res.bootstrap(nrep=2, rng=0)

    # a model that gives its own methods is recreated with them
    res = _LeastSquaresOwnLoglike(endog, exog).fit(method="newton", disp=0)
    _, _, params = res.bootstrap(nrep=3, method="newton", rng=123)
    draws = np.random.default_rng(123)
    for value in params:
        idx = draws.integers(nobs, size=nobs)
        desired = np.linalg.lstsq(exog[idx], endog[idx], rcond=None)[0]
        assert_allclose(value, desired, rtol=1e-10)


@pytest.mark.parametrize(
    "trend, has_exog, params",
    [
        ("c", True, [0.2, 0.5, 0.3, 1.2]),
        ("n", True, [0.5, 0.3, 1.2]),
        ("c", False, [0.2, 0.3, 1.2]),
    ],
    ids=["exog-not-first", "exog-first", "no-exog"],
)
def test_wald_test_terms_model_param_names(trend, has_exog, params):
    # Without a formula, the terms of a model with param_names are its
    # parameters. Before, the exog names labelled the first parameters (with
    # trend="c", the test of the intercept was labelled "x1"), and a model
    # without exog raised TypeError.
    rng = np.random.default_rng(37192)
    nobs = 100
    x = rng.standard_normal(nobs)
    y = 0.5 * x + rng.standard_normal(nobs)
    mod = sm.tsa.SARIMAX(
        y, exog=x if has_exog else None, order=(1, 0, 0), trend=trend
    )
    # At fixed parameters, so that nothing depends on where an optimizer stops
    res = mod.smooth(params)
    wa = res.wald_test_terms(scalar=True)

    assert list(wa.table.index) == mod.param_names
    eye = np.eye(len(params))
    for i in range(len(params)):
        wt = res.wald_test(eye[i], scalar=True)
        assert_allclose(wa.table["statistic"].iloc[i], wt.statistic, rtol=1e-12)
    # A single restriction: the Wald statistic is the squared z statistic
    assert_allclose(wa.table["statistic"], res.tvalues**2, rtol=1e-10)
    assert_allclose(wa.table["pvalue"], res.pvalues, rtol=1e-8)
    assert_equal(wa.table["df_constraint"].to_numpy(), np.ones(len(params)))


def test_wald_test_terms_model_param_names_combined():
    # The coefficient of exog is the last parameter of UnobservedComponents,
    # and combine_terms matches the names of the parameters
    rng = np.random.default_rng(83021)
    nobs = 100
    x = rng.standard_normal(nobs)
    y = np.cumsum(0.3 * rng.standard_normal(nobs)) + 0.5 * x
    y += rng.standard_normal(nobs)
    mod = sm.tsa.UnobservedComponents(y, "llevel", exog=x)
    res = mod.smooth([1.1, 0.2, 0.6])
    wa = res.wald_test_terms(combine_terms=["sigma2"], scalar=True)

    assert list(wa.table.index) == mod.param_names + ["sigma2"]
    eye = np.eye(3)
    constraints = [eye[0], eye[1], eye[2], eye[:2]]
    for i, constraint in enumerate(constraints):
        wt = res.wald_test(constraint, scalar=True)
        assert_allclose(wa.table["statistic"].iloc[i], wt.statistic, rtol=1e-12)
        assert_allclose(wa.table["pvalue"].iloc[i], wt.pvalue, rtol=1e-12)
    assert_equal(wa.table["df_constraint"].to_numpy(), [1, 1, 1, 2])
    assert_allclose(wa.table["statistic"].iloc[:3], res.tvalues**2, rtol=1e-10)


def test_wald_test_terms_combine_terms_string():
    # a string was read as the list of its characters, which gave one test for
    # each character
    rng = np.random.default_rng(45013)
    exog = pd.DataFrame(
        rng.standard_normal((50, 3)), columns=["age", "weight", "age_weight"]
    )
    endog = rng.standard_normal(50)
    res = sm.OLS(endog, exog).fit()
    wa = res.wald_test_terms(combine_terms="age", scalar=True)

    assert list(wa.table.index) == ["age", "weight", "age_weight", "age"]
    # the joint test of the columns whose name contains age
    wt = res.wald_test(np.eye(3)[[0, 2]], scalar=True)
    assert_allclose(wa.table["statistic"].iloc[-1], wt.statistic, rtol=1e-12)
    assert_allclose(wa.table["pvalue"].iloc[-1], wt.pvalue, rtol=1e-12)


def test_wald_test_terms_mixedlm_fixed_effects():
    # MixedLM has no param_names: without a formula, the terms are still the
    # fixed effects (the columns of exog), not the variance parameters
    rng = np.random.default_rng(56103)
    nobs = 120
    exog = sm.add_constant(rng.standard_normal((nobs, 2)))
    groups = np.repeat(np.arange(12), 10)
    endog = exog @ [1.0, 0.5, -0.5] + rng.standard_normal(12)[groups]
    endog += rng.standard_normal(nobs)
    res = sm.MixedLM(endog, exog, groups).fit()
    wa = res.wald_test_terms(scalar=True)

    assert list(wa.table.index) == ["const", "x1", "x2"]
    eye = np.eye(len(res.params))
    for i in range(3):
        wt = res.wald_test(eye[i], scalar=True)
        assert_allclose(wa.table["statistic"].iloc[i], wt.statistic, rtol=1e-12)
