"""
Created on Mon May 05 17:29:56 2014

Author: Josef Perktold
"""
from pathlib import Path
import warnings

import numpy as np
from numpy.testing import assert_allclose, assert_equal
import pandas as pd
import pytest

from statsmodels.gam.tests.results import results_pls
from statsmodels.gam.tests.test_penalized import CheckGAMMixin, data_mcycle
from statsmodels.regression import penalized as new_penalized
from statsmodels.regression.linear_model import GLS, OLS
from statsmodels.sandbox.regression import penalized
from statsmodels.sandbox.regression.penalized import (
    TheilGLS,
    TheilRegressionResults,
)

# TheilGLS is deprecated; these tests check TheilGLS itself
pytestmark = pytest.mark.filterwarnings(
    "ignore:statsmodels.sandbox.regression.penalized.TheilGLS is deprecated"
    ":FutureWarning"
)


class TestTheilTextile:

    @classmethod
    def setup_class(cls):

        cur_dir = Path(__file__).resolve().parents[3]
        filepath = cur_dir.joinpath(
            "regression", "tests", "results", "theil_textile_predict.csv"
        )
        cls.res_predict = pd.read_csv(filepath, sep=",")

        # Data col names:
        # year, lconsump, lincome, lprice
        data = np.array(
            """\
        1923	1.99651	1.98543	2.00432
        1924	1.99564	1.99167	2.00043
        1925	2	2	2
        1926	2.04766	2.02078	1.95713
        1927	2.08707	2.02078	1.93702
        1928	2.07041	2.03941	1.95279
        1929	2.08314	2.04454	1.95713
        1930	2.13354	2.05038	1.91803
        1931	2.18808	2.03862	1.84572
        1932	2.18639	2.02243	1.81558
        1933	2.20003	2.00732	1.78746
        1934	2.14799	1.97955	1.79588
        1935	2.13418	1.98408	1.80346
        1936	2.22531	1.98945	1.72099
        1937	2.18837	2.0103	1.77597
        1938	2.17319	2.00689	1.77452
        1939	2.2188	2.0162	1.78746""".split(),
            float,
        ).reshape(-1, 4)

        endog = data[:, 1]
        # constant at the end to match Stata
        exog = np.column_stack((data[:, 2:], np.ones(endog.shape[0])))

        # prior(lprice -0.7 0.15 lincome 1 0.15) cov(lprice lincome -0.01)
        r_matrix = np.array([[1, 0, 0], [0, 1, 0]])
        r_mean = [1, -0.7]

        cov_r = np.array([[0.15**2, -0.01], [-0.01, 0.15**2]])
        mod = TheilGLS(endog, exog, r_matrix, q_matrix=r_mean, sigma_prior=cov_r)
        cls.res1 = mod.fit(cov_type="data-prior", use_t=True)
        from statsmodels.regression.tests.results import (
            results_theil_textile as resmodule,
        )

        cls.res2 = resmodule.results_theil_textile

    def test_basic(self):
        pt = self.res2.params_table[:, :6].T
        params2, bse2, tvalues2, pvalues2, ci_low, ci_upp = pt
        assert_allclose(self.res1.params, params2, rtol=2e-6)

        # tgmixed uses the scale of OLS without the restrictions
        res_ols = OLS(self.res1.model.endog, self.res1.model.exog).fit()
        assert_allclose(self.res1.scale, res_ols.scale, rtol=1e-12)
        assert_allclose(self.res1.bse, bse2, rtol=2e-6)
        assert_allclose(self.res1.tvalues, tvalues2, rtol=2e-6)
        assert_allclose(self.res1.pvalues, pvalues2, rtol=1e-4)
        ci = self.res1.conf_int()
        assert_allclose(ci[:, 0], ci_low, rtol=5e-6)
        assert_allclose(ci[:, 1], ci_upp, rtol=5e-6)
        assert_allclose(self.res1.rsquared, self.res2.r2, rtol=2e-6)

        # Note: tgmixed is using k_exog for df_resid
        corr_fact = self.res1.df_resid / self.res2.df_r
        assert_allclose(
            np.sqrt(self.res1.mse_resid * corr_fact), self.res2.rmse, rtol=2e-6
        )

        assert_allclose(
            self.res1.fittedvalues, self.res_predict["fittedvalues"], rtol=2e-7
        )

    def test_other(self):
        tc = self.res1.test_compatibility()
        assert_allclose(np.squeeze(tc[0]), self.res2.compat, rtol=2e-6)
        assert_allclose(np.squeeze(tc[1]), self.res2.pvalue, rtol=2e-6)

        # the hat matrix used the sandwich covariance, which gave 0.6946
        frac = self.res1.share_data()
        assert_allclose(frac, self.res2.frac_sample, rtol=2e-6)
        assert_allclose(self.res1.hatmatrix_trace(), 3 * frac, rtol=1e-12)
        assert_allclose(self.res1.hatmatrix_diag.sum(), 3 * frac, rtol=1e-12)

    def test_no_penalization(self):
        res_ols = OLS(self.res1.model.endog, self.res1.model.exog).fit()
        res_theil = self.res1.model.fit(pen_weight=0, cov_type="data-prior")
        assert_allclose(res_theil.params, res_ols.params, rtol=1e-10)
        assert_allclose(res_theil.bse, res_ols.bse, rtol=1e-10)

    def test_summary(self):
        text = self.res1.summary().as_text()
        assert "Mixed estimation" in text
        assert f"{self.res1.share_data():#8.3f}".strip() in text


class CheckEquivalenceMixin:

    # the effective df of a parameter that is restricted with a large
    # weight is small but positive, about 2.5e-4 here
    tol = {"default": (1e-4, 1e-20), "df_model": (1e-3, 0)}

    @classmethod
    def get_sample(cls):
        rs = np.random.RandomState(987456)
        nobs, k_vars = 200, 5
        beta = 0.5 * np.array([0.1, 1, 1, 0, 0])
        x = rs.randn(nobs, k_vars)
        x[:, 0] = 1
        y = np.dot(x, beta) + 2 * rs.randn(nobs)
        return y, x

    def test_attributes(self):

        attributes_fit = [
            "params",
            "rsquared",
            "df_resid",
            "df_model",
            "llf",
            "aic",
            "bic",
            # 'fittedvalues', 'resid'
        ]
        # the scale of TheilGLS is that of the fit without the restrictions,
        # so bse and tvalues are compared after correcting for the scale;
        # the pvalues also differ by the residual df
        attributes_inference = ["bse", "tvalues"]
        import copy

        attributes = copy.copy(attributes_fit)

        if not getattr(self, "skip_inference", False):
            attributes.extend(attributes_inference)

        scale_ratio = np.sqrt(self.res2.scale / self.res1.scale)
        for att in attributes:
            r1 = getattr(self.res1, att)
            r2 = getattr(self.res2, att)
            if att == "bse":
                r1 = r1 * scale_ratio
            elif att == "tvalues":
                r1 = r1 / scale_ratio
            if not np.size(r1) == 1:
                r1 = r1[: len(r2)]

            # check if we have overwritten tolerance
            rtol, atol = self.tol.get(att, self.tol["default"])
            message = "attribute: " + att  # + '\n%r\n\%r' % (r1, r2)
            assert_allclose(r1, r2, rtol=rtol, atol=atol, err_msg=message)

        # models are not close enough for some attributes at high precision
        assert_allclose(
            self.res1.fittedvalues, self.res1.fittedvalues, rtol=1e-3, atol=1e-4
        )
        assert_allclose(self.res1.resid, self.res1.resid, rtol=1e-3, atol=1e-4)


class TestTheil1(CheckEquivalenceMixin):
    # penalize last two parameters to zero

    @classmethod
    def setup_class(cls):
        y, x = cls.get_sample()
        mod1 = TheilGLS(y, x, sigma_prior=[0, 0, 1.0, 1.0])
        cls.res1 = mod1.fit(200000)
        cls.res2 = OLS(y, x[:, :3]).fit()


class TestTheil2(CheckEquivalenceMixin):
    # no penalization = same as OLS

    @classmethod
    def setup_class(cls):
        y, x = cls.get_sample()
        mod1 = TheilGLS(y, x, sigma_prior=[0, 0, 1.0, 1.0])
        cls.res1 = mod1.fit(0)
        cls.res2 = OLS(y, x).fit()


class TestTheil3(CheckEquivalenceMixin):
    # perfect multicollinearity = same as OLS in terms of fit
    # inference: bse, ... is different

    @classmethod
    def setup_class(cls):
        cls.skip_inference = True
        y, x = cls.get_sample()
        xd = np.column_stack((x, x))
        # sp = np.zeros(5), np.ones(5)
        r_matrix = np.eye(5, 10, 5)
        mod1 = TheilGLS(y, xd, r_matrix=r_matrix)  # sigma_prior=[0, 0, 1., 1.])
        # x is repeated, but the restrictions identify the parameters
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            cls.res1 = mod1.fit(0.001, cov_type="data-prior")
        cls.res2 = OLS(y, x).fit()


class TestTheilGLS(CheckEquivalenceMixin):
    # penalize last two parameters to zero

    @classmethod
    def setup_class(cls):
        y, x = cls.get_sample()
        nobs = len(y)
        weights = (np.arange(nobs) < (nobs // 2)) + 0.5
        mod1 = TheilGLS(y, x, sigma=weights, sigma_prior=[0, 0, 1.0, 1.0])
        cls.res1 = mod1.fit(200000)
        cls.res2 = GLS(y, x[:, :3], sigma=weights).fit()


class TestTheilLinRestriction(CheckEquivalenceMixin):
    # impose linear restriction with small uncertainty - close to OLS

    @classmethod
    def setup_class(cls):
        y, x = cls.get_sample()
        # merge var1 and var2
        x2 = x[:, :2].copy()
        x2[:, 1] += x[:, 2]
        # mod1 = TheilGLS(y, x, r_matrix =[[0, 1, -1, 0, 0]])
        mod1 = TheilGLS(y, x[:, :3], r_matrix=[[0, 1, -1]])
        cls.res1 = mod1.fit(200000)
        cls.res2 = OLS(y, x2).fit()

        # adjust precision, careful: cls.tol is mutable
        tol = {"pvalues": (1e-4, 2e-7), "tvalues": (5e-4, 0)}
        tol.update(cls.tol)
        cls.tol = tol


class TestTheilLinRestrictionApprox(CheckEquivalenceMixin):
    # impose linear restriction with some uncertainty

    @classmethod
    def setup_class(cls):
        y, x = cls.get_sample()
        # merge var1 and var2
        x2 = x[:, :2].copy()
        x2[:, 1] += x[:, 2]
        # mod1 = TheilGLS(y, x, r_matrix =[[0, 1, -1, 0, 0]])
        mod1 = TheilGLS(y, x[:, :3], r_matrix=[[0, 1, -1]])
        cls.res1 = mod1.fit(100)
        cls.res2 = OLS(y, x2).fit()

        # adjust precision, careful: cls.tol is mutable
        import copy

        tol = copy.copy(cls.tol)
        # the effective df of the restriction is 0.185
        tol2 = {
            "default": (0.15, 0),
            "params": (0.05, 0),
            "pvalues": (0.02, 0.001),
            "df_model": (0.2, 0),
        }
        tol.update(tol2)
        cls.tol = tol


class TestTheilPanel:

    @classmethod
    def setup_class(cls):
        # example 3
        nobs = 300
        nobs_i = 5
        n_groups = nobs // nobs_i
        k_vars = 3

        # Balanced panel with a quadratic time trend and a random intercept.
        # This is the data of the deprecated
        # statsmodels.sandbox.panel.random_panel.PanelSample with rng=303305
        rs = np.random.RandomState(303305)
        group_means = 2 + rs.randn(n_groups)
        groups = np.repeat(np.arange(n_groups), nobs_i)
        t = np.tile(np.linspace(0, 2, nobs_i), n_groups)
        exog = t[:, None] ** np.arange(k_vars)
        noise = rs.multivariate_normal(
            np.zeros(nobs_i), np.eye(nobs_i), size=n_groups
        ).ravel()
        noise += np.repeat(group_means, nobs_i)
        y = exog.sum(1) + noise
        x = np.column_stack((exog[:, 1:], groups[:, None] == np.arange(n_groups)))
        cls.n_groups = n_groups
        cls.k_vars = k_vars
        cls.endog = y
        cls.exog = x
        cls.res_ols = OLS(y, x).fit()

    def test_regression(self):
        y = self.endog
        x = self.exog
        n_groups, k_vars = self.n_groups, self.k_vars

        Rg = np.eye(n_groups - 1) - 1.0 / n_groups * np.ones(
            (n_groups - 1, n_groups - 1)
        )
        R = np.c_[np.zeros((n_groups - 1, k_vars)), Rg]
        r = np.zeros(n_groups - 1)
        R[:, k_vars - 1] = -1

        lambd = 1  # 1e-4
        mod = TheilGLS(y, x, r_matrix=R, q_matrix=r, sigma_prior=lambd)
        res = mod.fit()

        # regression test
        params1 = np.array(
            [
                0.9751655,
                1.05215277,
                0.37135028,
                2.0492626,
                2.82062503,
                2.82139775,
                1.92940468,
                2.96942081,
                2.86349583,
                3.20695368,
                4.04516422,
                3.04918839,
                4.54748808,
                3.49026961,
                3.15529618,
                4.25552932,
                2.65471759,
                3.62328747,
                3.07283053,
                3.49485898,
                3.42301424,
                2.94677593,
                2.81549427,
                2.24895113,
                2.29222784,
                2.89194946,
                3.17052308,
                2.37754241,
                3.54358533,
                3.79838425,
                1.91189071,
                1.15976407,
                4.05629691,
                1.58556827,
                4.49941666,
                4.08608599,
                3.1889269,
                2.86203652,
                3.06785013,
                1.9376162,
                2.90657681,
                3.71910592,
                3.15607617,
                3.58464547,
                2.15466323,
                4.87026717,
                2.92909833,
                2.64998337,
                2.891171,
                4.04422964,
                3.54616122,
                4.12135273,
                3.70232028,
                3.8314497,
                2.2591451,
                2.39321422,
                3.13064532,
                2.1569678,
                2.04667506,
                3.92064689,
                3.66243644,
                3.11742725,
            ]
        )
        assert_allclose(res.params, params1)

        # the prior is far from the data, so that the criteria prefer a
        # small weight; fmin, with an absolute tolerance of 1e-4, finds the
        # minimum of the new class
        mod_new = new_penalized.TheilGLS(y, x, r_matrix=R, q_matrix=r, sigma_prior=1)
        for method in ["aic", "gcv", "cv"]:
            pen_weight = mod.select_pen_weight(method, optim_args={"disp": False})
            # a 1-element array, as returned by fmin
            assert_equal(pen_weight.shape, (1,))
            expected = mod_new.select_pen_weight(method)
            assert_allclose(pen_weight, expected, rtol=0.05)
        # from the start at 1, fmin finds a local minimum of aicc
        pen_weight = mod.select_pen_weight(method="aicc").item()
        value = mod.fit(pen_weight).aicc
        assert mod.fit(pen_weight * 0.95).aicc > value
        assert mod.fit(pen_weight * 1.05).aicc > value
        assert mod_new.fit(mod_new.select_pen_weight("aicc")).aicc < value

    def test_combine_subset_regression(self):
        # split sample into two, use first sample as prior for second
        endog = self.endog
        exog = self.exog
        nobs = len(endog)

        n05 = nobs // 2
        rs = np.random.RandomState(987125)
        # shuffle to get random subsamples
        shuffle_idx = rs.permutation(np.arange(nobs))
        ys = endog[shuffle_idx]
        xs = exog[shuffle_idx]
        k = 10
        res_ols0 = OLS(ys[:n05], xs[:n05, :k]).fit()
        res_ols1 = OLS(ys[n05:], xs[n05:, :k]).fit()

        w = res_ols1.scale / res_ols0.scale  # 1.01
        mod_1 = TheilGLS(
            ys[n05:],
            xs[n05:, :k],
            r_matrix=np.eye(k),
            q_matrix=res_ols0.params,
            sigma_prior=w * res_ols0.cov_params(),
        )
        res_1p = mod_1.fit(cov_type="data-prior")
        res_1s = mod_1.fit(cov_type="sandwich")
        res_olsf = OLS(ys, xs[:, :k]).fit()

        assert_allclose(res_1p.params, res_olsf.params, rtol=1e-9)
        # the scale is that of OLS on the second sample
        assert_allclose(res_1p.scale, res_ols1.scale, rtol=1e-12)
        corr_fact = np.sqrt(res_1p.scale / res_olsf.scale)
        assert_allclose(res_1p.bse, res_olsf.bse * corr_fact, rtol=1e-9)

        # the sandwich covariance treats the first sample as fixed
        x1 = xs[n05:, :k]
        xtx_inv = np.linalg.inv(x1.T @ x1 + xs[:n05, :k].T @ xs[:n05, :k])
        cov = res_ols1.scale * xtx_inv @ x1.T @ x1 @ xtx_inv
        assert_allclose(res_1s.bse, np.sqrt(np.diag(cov)), rtol=1e-9)


class TestTheilPLS5(CheckGAMMixin):

    cov_type = "data-prior"

    @classmethod
    def setup_class(cls):
        exog, penalty_matrix, restriction = cls._init()
        endog = data_mcycle["accel"]
        # TheilGLS is deprecated; this class tests TheilGLS itself
        with pytest.warns(FutureWarning, match="TheilGLS is deprecated"):
            modp = TheilGLS(endog, exog, r_matrix=restriction)
        # scaling of penweith in R mgcv
        s_scale_r = 0.02630734
        # Theil penweight uses preliminary sigma2_e to scale penweight
        sigma_e = 1405.7950179165323
        cls.pw = pw = 1 / sigma_e / s_scale_r
        cls.res1 = modp.fit(pen_weight=pw, cov_type=cls.cov_type)
        cls.res2 = results_pls.pls5

        cls.rtol_fitted = 1e-7
        # the scale is that of OLS, mgcv uses ssr / (nobs - edf)
        cls.covp_corrfact = sigma_e / cls.res2.scale

    def test_edf(self):
        # the hat matrix used the sandwich covariance, which gave an edf of
        # 4.6629 and a scale that differed from mgcv by 0.2%
        res1, res2 = self.res1, self.res2
        assert_allclose(res1.hatmatrix_trace(), res2.edf, rtol=1e-6)
        assert_allclose(res1.hatmatrix_diag, res2.hat, rtol=1e-6)
        assert_allclose(res1.mse_resid, res2.scale, rtol=1e-6)
        assert_allclose(res1.gcv, res2.gcv_ubre, rtol=1e-6)

    def test_cov_robust(self):
        res1 = self.res1
        res2 = self.res2
        pw = res1.penalization_factor
        res1 = res1.model.fit(pen_weight=pw, cov_type="sandwich")
        assert_allclose(
            np.asarray(res1.cov_params()), res2.Ve * self.covp_corrfact, rtol=1e-4
        )

    @pytest.mark.skip(reason="TheilRegressionResults does not have llnull")
    def test_null_smoke(self):
        pass


def test_theil_deprecated():
    y, x = CheckEquivalenceMixin.get_sample()
    match = (
        r"penalized\.TheilGLS is deprecated and will be removed in statsmodels "
        r"0\.18\.0\. Use statsmodels\.regression\.penalized\.TheilGLS instead"
    )
    with pytest.warns(FutureWarning, match=match) as record:
        mod = TheilGLS(y, x, sigma_prior=[0, 0, 1.0, 1.0])
    assert len(record) == 1
    # the warning points at the caller
    assert record[0].filename == __file__
    # fit does not warn again
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        res = mod.fit(1.0)
    assert isinstance(res, TheilRegressionResults)
    assert isinstance(res, new_penalized.TheilGLSResults)
    assert_allclose(mod.sigma_prior_inv, np.diag([0, 0, 1.0, 1.0]), rtol=1e-12)

    # a zero variance in sigma_prior leaves the restriction out; the default
    # covariance is the sandwich
    mod_new = new_penalized.TheilGLS(y, x, r_matrix=np.eye(5)[3:], sigma_prior=1)
    res_new = mod_new.fit(1.0, cov_type="sandwich")
    assert_allclose(res.params, res_new.params, rtol=1e-12)
    assert_allclose(res.bse, res_new.bse, rtol=1e-12)
    assert_allclose(res.edf, res_new.edf, rtol=1e-12)
    assert res.cov_type == "sandwich"
    assert res.use_t

    # the old names
    assert_equal(res.penalization_factor, 1.0)
    assert_equal(res.hatmatrix_diag, res.hat_matrix_diag)
    assert_equal(res.hatmatrix_trace(), res.hat_matrix_trace)
    assert_equal(res.share_data(), res.share_sample)
    assert_allclose(res.share_data(), res_new.share_sample, rtol=1e-12)


@pytest.mark.parametrize(
    "name, args, expected, match",
    [
        ("coef_restriction_meandiff", (3,), np.eye(3) - 1.0 / 3, "Use np.eye"),
        (
            "coef_restriction_diffbase",
            (3,),
            np.delete(np.eye(3)[0] - np.eye(3), 0, axis=0),
            "Use np.delete",
        ),
        ("coef_restriction_diffseq", (3,), np.diff(np.eye(3), axis=0), "Use np.diff"),
        ("next_odd", (2,), 3, "is not used"),
    ],
)
def test_penalized_functions_deprecated(name, args, expected, match):
    # the replacements named in the messages give the same values
    func = getattr(penalized, name)
    with pytest.warns(FutureWarning, match=rf"penalized\.{name} is") as record:
        result = func(*args)
    assert len(record) == 1
    assert match in str(record[0].message)
    assert record[0].filename == __file__
    assert_equal(result, expected)
