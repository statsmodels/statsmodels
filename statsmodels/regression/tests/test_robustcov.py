"""
Testing OLS robust covariance matrices against STATA

Created on Mon Oct 28 15:25:14 2013

Author: Josef Perktold
"""

from functools import partial
from pathlib import Path
import warnings

import numpy as np
from numpy.testing import (
    assert_allclose,
    assert_equal,
)
import pandas as pd
import pytest
from scipy import stats
from scipy.stats import t

from statsmodels.datasets import grunfeld, macrodata
from statsmodels.regression.linear_model import GLS, GLSAR, OLS, WLS
import statsmodels.stats.sandwich_covariance as sw
from statsmodels.tools.sm_exceptions import (
    InvalidTestWarning,
    SingularMatrixWarning,
    ValueWarning,
)
from statsmodels.tools.tools import add_constant
from statsmodels.tsa.tsatools import lagmat

from .results import (
    results_grunfeld_ols_robust_cluster as res2,
    results_macro_ols_robust as res,
)

# TODO: implement test_hac_simple


# Small sample correction of the cluster robust covariance for the 10 groups,
# 200 observations and 3 parameters of the Grunfeld data
CLUSTER_CORRECTION = 10 / 9 * 199 / 197


class CheckOLSRobust:
    def test_basic(self):
        res1 = self.res1
        res2 = self.res2
        rtol = getattr(self, "rtol", 1e-10)
        assert_allclose(res1.params, res2.params, rtol=rtol)
        assert_allclose(self.bse_robust, res2.bse, rtol=rtol)
        assert_allclose(self.cov_robust, res2.cov, rtol=rtol)

    @pytest.mark.smoke
    def test_t_test_summary(self):
        res1 = self.res1
        mat = np.eye(len(res1.params))
        # TODO: if the t_test call is expensive, possibly make it a fixture?
        tt = res1.t_test(mat, cov_p=self.cov_robust)

        tt.summary()

    @pytest.mark.smoke
    def test_t_test_summary_frame(self):
        res1 = self.res1
        mat = np.eye(len(res1.params))
        tt = res1.t_test(mat, cov_p=self.cov_robust)

        tt.summary_frame()

    @pytest.mark.smoke
    def test_f_test_summary(self):
        res1 = self.res1
        mat = np.eye(len(res1.params))
        ft = res1.f_test(mat[:-1], cov_p=self.cov_robust)

        ft.summary()

    def test_tests(self):  # TODO: break into well-scoped tests
        # Note: differences between small (t-distribution, ddof) and large (normal)
        # F statistic has no ddof correction in large, but uses F distribution (?)
        res1 = self.res1
        res2 = self.res2
        rtol = getattr(self, "rtol", 1e-10)
        getattr(self, "rtolh", 1e-12)
        mat = np.eye(len(res1.params))
        tt = res1.t_test(mat, cov_p=self.cov_robust)
        # has 'effect', 'pvalue', 'sd', 'tvalue'
        # TODO confint missing
        assert_allclose(tt.effect, res2.params, rtol=rtol)
        assert_allclose(tt.sd, res2.bse, rtol=rtol)
        assert_allclose(tt.tvalue, res2.tvalues, rtol=rtol)
        if self.small:
            assert_allclose(tt.pvalue, res2.pvalues, rtol=5 * rtol)
        else:
            pval = stats.norm.sf(np.abs(tt.tvalue)) * 2
            assert_allclose(pval, res2.pvalues, rtol=5 * rtol, atol=1e-25)

        ft = res1.f_test(mat[:-1], cov_p=self.cov_robust)
        if self.small:
            # 'df_denom', 'df_num', 'fvalue', 'pvalue'
            assert_allclose(ft.fvalue, res2.F, rtol=rtol)
            # f-pvalue is not directly available in Stata results, but is in ivreg2
            if hasattr(res2, "Fp"):
                assert_allclose(ft.pvalue, res2.Fp, rtol=rtol)
        else:
            # The reference F statistic has the small sample correction
            correction = getattr(self, "f_correction", res1.nobs / res1.df_resid)
            assert_allclose(ft.fvalue / correction, res2.F, rtol=rtol)

        if hasattr(res2, "df_r"):
            assert_equal(ft.df_num, res2.df_m)
            assert_equal(ft.df_denom, res2.df_r)
        else:
            # ivreg2
            assert_equal(ft.df_num, res2.Fdf1)
            assert_equal(ft.df_denom, res2.Fdf2)


class TestOLSRobust1(CheckOLSRobust):
    # compare with regress robust

    def setup_method(self):
        res_ols = self.res1
        self.bse_robust = res_ols.HC1_se
        self.cov_robust = res_ols.cov_HC1
        self.small = True
        self.res2 = res.results_hc0

    @classmethod
    def setup_class(cls):
        d2 = macrodata.load_pandas().data
        g_gdp = 400 * np.diff(np.log(d2["realgdp"].values))
        g_inv = 400 * np.diff(np.log(d2["realinv"].values))
        exogg = add_constant(np.c_[g_gdp, d2["realint"][:-1].values], prepend=False)

        cls.res1 = OLS(g_inv, exogg).fit()

    def test_qr_equiv(self):
        # GH8157
        res2 = self.res1.model.fit(method="qr")
        assert_allclose(self.res1.HC0_se, res2.HC0_se)


class TestOLSRobust2(TestOLSRobust1):
    # compare with ivreg robust small

    def setup_method(self):
        res_ols = self.res1
        self.bse_robust = res_ols.HC1_se
        self.cov_robust = res_ols.cov_HC1
        self.small = True

        self.res2 = res.results_ivhc0_small


class TestOLSRobust3(TestOLSRobust1):
    # compare with ivreg robust   (not small)

    def setup_method(self):
        res_ols = self.res1
        self.bse_robust = res_ols.HC0_se
        self.cov_robust = res_ols.cov_HC0
        self.small = False

        self.res2 = res.results_ivhc0_large


class TestOLSRobustHacSmall(TestOLSRobust1):
    # compare with ivreg robust small

    def setup_method(self):
        res_ols = self.res1
        cov1 = sw.cov_hac_simple(res_ols, nlags=4, use_correction=True)
        se1 = sw.se_cov(cov1)
        self.bse_robust = se1
        self.cov_robust = cov1
        self.small = True

        self.res2 = res.results_ivhac4_small


class TestOLSRobustHacLarge(TestOLSRobust1):
    # compare with ivreg robust (not small)

    def setup_method(self):
        res_ols = self.res1
        cov1 = sw.cov_hac_simple(res_ols, nlags=4, use_correction=False)
        se1 = sw.se_cov(cov1)
        self.bse_robust = se1
        self.cov_robust = cov1
        self.small = False

        self.res2 = res.results_ivhac4_large


class CheckOLSRobustNewMixin:
    # This uses the robust covariance as default covariance

    def test_compare(self):
        rtol = getattr(self, "rtol", 1e-10)
        assert_allclose(self.cov_robust, self.cov_robust2, rtol=rtol)
        assert_allclose(self.bse_robust, self.bse_robust2, rtol=rtol)

    def test_fvalue(self):
        rtol = getattr(self, "rtol", 1e-10)
        # The reference F statistic always has the small sample correction
        correction = getattr(self, "f_correction", 1)
        assert_allclose(self.res1.fvalue / correction, self.res2.F, rtol=rtol)
        if correction == 1 and hasattr(self.res2, "Fp"):
            # only available with ivreg2
            assert_allclose(self.res1.f_pvalue, self.res2.Fp, rtol=rtol)

    def test_confint(self):
        rtol = getattr(self, "rtol", 1e-10)
        ci1 = self.res1.conf_int()
        ci2 = self.res2.params_table[:, 4:6]
        assert_allclose(ci1, ci2, rtol=rtol)

        # check critical value
        crit1 = np.diff(ci1, 1).ravel() / 2 / self.res1.bse
        crit2 = np.diff(ci1, 1).ravel() / 2 / self.res1.bse
        assert_allclose(crit1, crit2, rtol=12)

    def test_ttest(self):
        res1 = self.res1
        res2 = self.res2
        rtol = getattr(self, "rtol", 1e-10)
        rtolh = getattr(self, "rtol", 1e-12)

        mat = np.eye(len(res1.params))
        tt = res1.t_test(mat, cov_p=self.cov_robust)
        # has 'effect', 'pvalue', 'sd', 'tvalue'
        # TODO confint missing
        assert_allclose(tt.effect, res2.params, rtol=rtolh)
        assert_allclose(tt.sd, res2.bse, rtol=rtol)
        assert_allclose(tt.tvalue, res2.tvalues, rtol=rtolh)
        assert_allclose(tt.pvalue, res2.pvalues, rtol=5 * rtol)
        ci1 = tt.conf_int()
        ci2 = self.res2.params_table[:, 4:6]
        assert_allclose(ci1, ci2, rtol=rtol)

    def test_scale(self):
        res1 = self.res1
        res2 = self.res2
        rtol = 1e-5
        # Note we always use df_resid for scale
        # Stata uses nobs or df_resid for rmse, not always available in Stata
        # assert_allclose(res1.scale, res2.rmse**2 * res2.N / (res2.N - res2.df_m - 1), rtol=rtol)
        skip = False
        if hasattr(res2, "rss"):
            scale = res2.rss / (res2.N - res2.df_m - 1)
        elif hasattr(res2, "rmse"):
            scale = res2.rmse**2
        else:
            skip = True

        if isinstance(res1.model, WLS):
            skip = True
            # Stata uses different scaling and using unweighted resid for rmse

        if not skip:
            assert_allclose(res1.scale, scale, rtol=rtol)

        if not res2.vcetype == "Newey-West":
            # no rsquared in Stata
            r2 = res2.r2 if hasattr(res2, "r2") else res2.r2c
            assert_allclose(res1.rsquared, r2, rtol=rtol, err_msg=str(skip))

        # consistency checks, not against Stata
        df_resid = res1.nobs - res1.df_model - 1
        assert_equal(res1.df_resid, df_resid)
        # variance of resid_pearson is 1, with ddof, and loc=0
        psum = (res1.resid_pearson**2).sum()
        assert_allclose(psum, df_resid, rtol=1e-13)

    @pytest.mark.smoke
    def test_summary(self):
        self.res1.summary()


class TestOLSRobust2SmallNew(TestOLSRobust1, CheckOLSRobustNewMixin):
    # compare with ivreg robust small

    def setup_method(self):
        res_ols = self.res1.get_robustcov_results("HC1", use_t=True)
        self.res3 = self.res1
        self.res1 = res_ols
        self.bse_robust = res_ols.bse
        self.cov_robust = res_ols.cov_params()
        self.bse_robust2 = res_ols.HC1_se
        self.cov_robust2 = res_ols.cov_HC1
        self.small = True
        self.res2 = res.results_ivhc0_small

    def test_compare(self):
        # check that we get a warning using the nested compare methods
        res1 = self.res1
        endog = res1.model.endog
        exog = res1.model.exog[:, [0, 2]]  # drop one variable
        res_ols2 = OLS(endog, exog).fit()
        # results from Stata
        r_pval = 0.0307306938402991
        r_chi2 = 4.667944083588736
        r_df = 1
        with pytest.warns(InvalidTestWarning):
            res1.compare_lr_test(res_ols2)

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            chi2, pval, df = res1.compare_lr_test(res_ols2)
        assert_allclose(chi2, r_chi2, rtol=1e-11)
        assert_allclose(pval, r_pval, rtol=1e-11)
        assert_equal(df, r_df)

        with pytest.warns(InvalidTestWarning):
            res1.compare_f_test(res_ols2)
        # fva, pval, df = res1.compare_f_test(res_ols2)


class TestOLSRobustHACSmallNew(TestOLSRobust1, CheckOLSRobustNewMixin):
    # compare with ivreg robust small

    def setup_method(self):
        res_ols = self.res1.get_robustcov_results(
            "HAC", maxlags=4, use_correction=True, use_t=True
        )
        self.res3 = self.res1
        self.res1 = res_ols
        self.bse_robust = res_ols.bse
        self.cov_robust = res_ols.cov_params()
        cov1 = sw.cov_hac_simple(res_ols, nlags=4, use_correction=True)
        se1 = sw.se_cov(cov1)
        self.bse_robust2 = se1
        self.cov_robust2 = cov1
        self.small = True
        self.res2 = res.results_ivhac4_small


class TestOLSRobust2LargeNew(TestOLSRobust1, CheckOLSRobustNewMixin):
    # compare with ivreg robust small

    def setup_method(self):
        res_ols = self.res1.get_robustcov_results("HC0")
        res_ols.use_t = False
        self.res3 = self.res1
        self.res1 = res_ols
        self.bse_robust = res_ols.bse
        self.cov_robust = res_ols.cov_params()
        self.bse_robust2 = res_ols.HC0_se
        self.cov_robust2 = res_ols.cov_HC0
        self.small = False
        self.f_correction = self.res1.nobs / self.res1.df_resid
        self.res2 = res.results_ivhc0_large


#
#    cluster robust standard errors
#


class CheckOLSRobustCluster(CheckOLSRobust):
    # compare with regress robust

    @classmethod
    def setup_class(cls):
        # import pandas as pa
        from statsmodels.datasets import grunfeld

        dtapa = grunfeld.data.load_pandas()
        # Stata example/data seems to miss last firm
        dtapa_endog = dtapa.endog[:200]
        dtapa_exog = dtapa.exog[:200]
        exog = add_constant(dtapa_exog[["value", "capital"]], prepend=False)
        # asserts do not work for pandas
        cls.res1 = OLS(dtapa_endog, exog).fit()

        firm_names, firm_id = np.unique(
            np.asarray(dtapa_exog[["firm"]], "S20"), return_inverse=True
        )
        cls.groups = firm_id
        # time indicator in range(max Ti)
        time = np.require(dtapa_exog[["year"]], requirements="W")
        time -= time.min()
        cls.time = np.squeeze(time).astype(int)
        # nw_panel function requires interval bounds
        cls.tidx = [(i * 20, 20 * (i + 1)) for i in range(10)]


class TestOLSRobustCluster2(CheckOLSRobustCluster, CheckOLSRobustNewMixin):
    # compare with `reg cluster`

    def setup_method(self):
        res_ols = self.res1.get_robustcov_results(
            "cluster", groups=self.groups, use_correction=True, use_t=True
        )
        self.res3 = self.res1
        self.res1 = res_ols
        self.bse_robust = res_ols.bse
        self.cov_robust = res_ols.cov_params()
        cov1 = sw.cov_cluster(self.res1, self.groups, use_correction=True)
        se1 = sw.se_cov(cov1)
        self.bse_robust2 = se1
        self.cov_robust2 = cov1
        self.small = True
        self.res2 = res2.results_cluster

        self.rtol = 1e-6
        self.rtolh = 1e-10


class TestOLSRobustCluster2Input(CheckOLSRobustCluster, CheckOLSRobustNewMixin):
    # compare with `reg cluster`

    def setup_method(self):
        import pandas as pd

        fat_array = self.groups.reshape(-1, 1)
        fat_groups = pd.DataFrame(fat_array)

        res_ols = self.res1.get_robustcov_results(
            "cluster", groups=fat_groups, use_correction=True, use_t=True
        )
        self.res3 = self.res1
        self.res1 = res_ols
        self.bse_robust = res_ols.bse
        self.cov_robust = res_ols.cov_params()
        cov1 = sw.cov_cluster(self.res1, self.groups, use_correction=True)
        se1 = sw.se_cov(cov1)
        self.bse_robust2 = se1
        self.cov_robust2 = cov1
        self.small = True
        self.res2 = res2.results_cluster

        self.rtol = 1e-6
        self.rtolh = 1e-10

    def test_too_many_groups(self):
        long_groups = self.groups.reshape(-1, 1)
        groups3 = np.hstack((long_groups, long_groups, long_groups))
        with pytest.raises(ValueError):
            self.res1.get_robustcov_results(
                "cluster",
                groups=groups3,
                use_correction=True,
                use_t=True,
            )

    def test_2way_dataframe(self):
        import pandas as pd

        long_groups = self.groups.reshape(-1, 1)
        groups2 = pd.DataFrame(np.hstack((long_groups, long_groups)))
        self.res1.get_robustcov_results(
            "cluster", groups=groups2, use_correction=True, use_t=True
        )


class TestOLSRobustCluster2Fit(CheckOLSRobustCluster, CheckOLSRobustNewMixin):
    # copy, past uses fit method
    # compare with `reg cluster`

    def setup_method(self):
        res_ols = self.res1.model.fit(
            cov_type="cluster",
            cov_kwds=dict(groups=self.groups, use_correction=True, use_t=True),
        )
        self.res3 = self.res1
        self.res1 = res_ols
        self.bse_robust = res_ols.bse
        self.cov_robust = res_ols.cov_params()
        cov1 = sw.cov_cluster(self.res1, self.groups, use_correction=True)
        se1 = sw.se_cov(cov1)
        self.bse_robust2 = se1
        self.cov_robust2 = cov1
        self.small = True
        self.res2 = res2.results_cluster

        self.rtol = 1e-6
        self.rtolh = 1e-10

    def test_basic_inference(self):
        res1 = self.res1
        res2 = self.res2
        rtol = 1e-7
        assert_allclose(res1.params, res2.params, rtol=1e-8)
        assert_allclose(res1.bse, res2.bse, rtol=rtol)
        assert_allclose(res1.pvalues, res2.pvalues, rtol=rtol, atol=1e-20)
        ci = res2.params_table[:, 4:6]
        assert_allclose(res1.conf_int(), ci, rtol=5e-7, atol=1e-20)


class TestOLSRobustCluster2Large(CheckOLSRobustCluster, CheckOLSRobustNewMixin):
    # compare with `reg cluster`

    def setup_method(self):
        res_ols = self.res1.get_robustcov_results(
            "cluster",
            groups=self.groups,
            use_correction=False,
            use_t=False,
            df_correction=True,
        )
        self.res3 = self.res1
        self.res1 = res_ols
        self.bse_robust = res_ols.bse
        self.cov_robust = res_ols.cov_params()
        cov1 = sw.cov_cluster(self.res1, self.groups, use_correction=False)
        se1 = sw.se_cov(cov1)
        self.bse_robust2 = se1
        self.cov_robust2 = cov1
        self.small = False
        self.f_correction = CLUSTER_CORRECTION
        self.res2 = res2.results_cluster_large

        self.rtol = 1e-6
        self.rtolh = 1e-10


class TestOLSRobustCluster2LargeFit(CheckOLSRobustCluster, CheckOLSRobustNewMixin):
    # compare with `reg cluster`

    def setup_method(self):
        model = OLS(self.res1.model.endog, self.res1.model.exog)
        # res_ols = self.res1.model.fit(cov_type='cluster',
        res_ols = model.fit(
            cov_type="cluster",
            cov_kwds=dict(
                groups=self.groups,
                use_correction=False,
                use_t=False,
                df_correction=True,
            ),
        )
        self.res3 = self.res1
        self.res1 = res_ols
        self.bse_robust = res_ols.bse
        self.cov_robust = res_ols.cov_params()
        cov1 = sw.cov_cluster(self.res1, self.groups, use_correction=False)
        se1 = sw.se_cov(cov1)
        self.bse_robust2 = se1
        self.cov_robust2 = cov1
        self.small = False
        self.f_correction = CLUSTER_CORRECTION
        self.res2 = res2.results_cluster_large

        self.rtol = 1e-6
        self.rtolh = 1e-10


class TestOLSRobustClusterGS(CheckOLSRobustCluster, CheckOLSRobustNewMixin):
    # compare with `reg cluster`

    def setup_method(self):
        res_ols = self.res1.get_robustcov_results(
            "nw-groupsum",
            time=self.time,
            maxlags=4,
            use_correction=False,
            use_t=True,
        )
        self.res3 = self.res1
        self.res1 = res_ols
        self.bse_robust = res_ols.bse
        self.cov_robust = res_ols.cov_params()
        cov1 = sw.cov_nw_groupsum(self.res1, 4, self.time, use_correction=False)
        se1 = sw.se_cov(cov1)
        self.bse_robust2 = se1
        self.cov_robust2 = cov1
        self.small = True
        self.res2 = res2.results_nw_groupsum4

        self.rtol = 1e-6
        self.rtolh = 1e-10


class TestOLSRobustClusterGSFit(CheckOLSRobustCluster, CheckOLSRobustNewMixin):
    # compare with `reg cluster`

    def setup_method(self):
        res_ols = self.res1.model.fit(
            cov_type="nw-groupsum",
            cov_kwds=dict(time=self.time, maxlags=4, use_correction=False, use_t=True),
        )
        self.res3 = self.res1
        self.res1 = res_ols
        self.bse_robust = res_ols.bse
        self.cov_robust = res_ols.cov_params()
        cov1 = sw.cov_nw_groupsum(self.res1, 4, self.time, use_correction=False)
        se1 = sw.se_cov(cov1)
        self.bse_robust2 = se1
        self.cov_robust2 = cov1
        self.small = True
        self.res2 = res2.results_nw_groupsum4

        self.rtol = 1e-6
        self.rtolh = 1e-10


class TestOLSRobustClusterNWP(CheckOLSRobustCluster, CheckOLSRobustNewMixin):
    # compare with `reg cluster`

    def setup_method(self):
        res_ols = self.res1.get_robustcov_results(
            "nw-panel",
            time=self.time,
            maxlags=4,
            use_correction="hac",
            use_t=True,
            df_correction=False,
        )
        self.res3 = self.res1
        self.res1 = res_ols
        self.bse_robust = res_ols.bse
        self.cov_robust = res_ols.cov_params()
        cov1 = sw.cov_nw_panel(self.res1, 4, self.tidx)
        se1 = sw.se_cov(cov1)
        self.bse_robust2 = se1
        self.cov_robust2 = cov1
        self.small = True
        self.res2 = res2.results_nw_panel4

        self.rtol = 1e-6
        self.rtolh = 1e-10

    def test_keyword(self):
        # check corrected keyword
        res_ols = self.res1.get_robustcov_results(
            "hac-panel",
            time=self.time,
            maxlags=4,
            use_correction="hac",
            use_t=True,
            df_correction=False,
        )
        assert_allclose(res_ols.bse, self.res1.bse, rtol=1e-12)


class TestOLSRobustClusterNWPGroupsFit(CheckOLSRobustCluster, CheckOLSRobustNewMixin):
    # compare with `reg cluster`

    def setup_method(self):
        res_ols = self.res1.model.fit(
            cov_type="nw-panel",
            cov_kwds=dict(
                groups=self.groups,
                maxlags=4,
                use_correction="hac",
                use_t=True,
                df_correction=False,
            ),
        )
        self.res3 = self.res1
        self.res1 = res_ols
        self.bse_robust = res_ols.bse
        self.cov_robust = res_ols.cov_params()
        cov1 = sw.cov_nw_panel(self.res1, 4, self.tidx)
        se1 = sw.se_cov(cov1)
        self.bse_robust2 = se1
        self.cov_robust2 = cov1
        self.small = True
        self.res2 = res2.results_nw_panel4

        self.rtol = 1e-6
        self.rtolh = 1e-10


# TODO: low precision/agreement
class TestOLSRobustCluster2G(CheckOLSRobustCluster, CheckOLSRobustNewMixin):
    # compare with `reg cluster`

    def setup_method(self):
        res_ols = self.res1.get_robustcov_results(
            "cluster",
            groups=(self.groups, self.time),
            use_correction=True,
            use_t=True,
        )
        self.res3 = self.res1
        self.res1 = res_ols
        self.bse_robust = res_ols.bse
        self.cov_robust = res_ols.cov_params()
        cov1 = sw.cov_cluster_2groups(
            self.res1, self.groups, group2=self.time, use_correction=True
        )[0]
        se1 = sw.se_cov(cov1)
        self.bse_robust2 = se1
        self.cov_robust2 = cov1
        self.small = True
        self.res2 = res2.results_cluster_2groups_small

        self.rtol = 0.35  # only f_pvalue and confint for constant differ >rtol=0.05
        self.rtolh = 1e-10


class TestOLSRobustCluster2GLarge(CheckOLSRobustCluster, CheckOLSRobustNewMixin):
    # compare with `reg cluster`

    def setup_method(self):
        res_ols = self.res1.get_robustcov_results(
            "cluster",
            groups=(self.groups, self.time),
            use_correction=False,  # True,
            use_t=False,
        )
        self.res3 = self.res1
        self.res1 = res_ols
        self.bse_robust = res_ols.bse
        self.cov_robust = res_ols.cov_params()
        cov1 = sw.cov_cluster_2groups(
            self.res1, self.groups, group2=self.time, use_correction=False
        )[0]
        se1 = sw.se_cov(cov1)
        self.bse_robust2 = se1
        self.cov_robust2 = cov1
        self.small = False
        self.f_correction = CLUSTER_CORRECTION
        self.res2 = res2.results_cluster_2groups_large

        self.rtol = 1e-7
        self.rtolh = 1e-10


#
#                 WLS
#


class CheckWLSRobustCluster(CheckOLSRobust):
    # compare with regress robust

    @classmethod
    def setup_class(cls):
        # import pandas as pa
        from statsmodels.datasets import grunfeld

        dtapa = grunfeld.data.load_pandas()
        # Stata example/data seems to miss last firm
        dtapa_endog = dtapa.endog[:200]
        dtapa_exog = dtapa.exog[:200]
        exog = add_constant(dtapa_exog[["value", "capital"]], prepend=False)
        # asserts do not work for pandas
        cls.res1 = WLS(dtapa_endog, exog, weights=1 / dtapa_exog["value"]).fit()

        firm_names, firm_id = np.unique(
            np.asarray(dtapa_exog[["firm"]], "S20"), return_inverse=True
        )
        cls.groups = firm_id
        # time indicator in range(max Ti)
        time = np.require(dtapa_exog[["year"]], requirements="W")
        time -= time.min()
        cls.time = np.squeeze(time).astype(int)
        # nw_panel function requires interval bounds
        cls.tidx = [(i * 20, 20 * (i + 1)) for i in range(10)]


# not available yet for WLS
class TestWLSRobustCluster2(CheckWLSRobustCluster, CheckOLSRobustNewMixin):
    # compare with `reg cluster`

    def setup_method(self):
        res_ols = self.res1.get_robustcov_results(
            "cluster", groups=self.groups, use_correction=True, use_t=True
        )
        self.res3 = self.res1
        self.res1 = res_ols
        self.bse_robust = res_ols.bse
        self.cov_robust = res_ols.cov_params()
        cov1 = sw.cov_cluster(self.res1, self.groups, use_correction=True)
        se1 = sw.se_cov(cov1)
        self.bse_robust2 = se1
        self.cov_robust2 = cov1
        self.small = True
        self.res2 = res2.results_cluster_wls_small

        self.rtol = 1e-6
        self.rtolh = 1e-10


# not available yet for WLS
class TestWLSRobustCluster2Large(CheckWLSRobustCluster, CheckOLSRobustNewMixin):
    # compare with `reg cluster`

    def setup_method(self):
        res_ols = self.res1.get_robustcov_results(
            "cluster",
            groups=self.groups,
            use_correction=False,
            use_t=False,
            df_correction=True,
        )
        self.res3 = self.res1
        self.res1 = res_ols
        self.bse_robust = res_ols.bse
        self.cov_robust = res_ols.cov_params()
        cov1 = sw.cov_cluster(self.res1, self.groups, use_correction=False)
        se1 = sw.se_cov(cov1)
        self.bse_robust2 = se1
        self.cov_robust2 = cov1
        self.small = False
        self.f_correction = CLUSTER_CORRECTION
        self.res2 = res2.results_cluster_wls_large

        self.rtol = 1e-6
        self.rtolh = 1e-10


class TestWLSRobustSmall(CheckWLSRobustCluster, CheckOLSRobustNewMixin):
    # compare with `reg cluster`

    def setup_method(self):
        res_ols = self.res1.get_robustcov_results("HC1", use_t=True)
        self.res3 = self.res1
        self.res1 = res_ols
        self.bse_robust = res_ols.bse
        self.cov_robust = res_ols.cov_params()
        # TODO: check standalone function
        # cov1 = sw.cov_cluster(self.res1, self.groups, use_correction=False)
        cov1 = res_ols.cov_HC1
        se1 = sw.se_cov(cov1)
        self.bse_robust2 = se1
        self.cov_robust2 = cov1
        self.small = True
        self.res2 = res2.results_hc1_wls_small

        self.rtol = 1e-6
        self.rtolh = 1e-10


class TestWLSOLSRobustSmall:
    @classmethod
    def setup_class(cls):
        # import pandas as pa
        from statsmodels.datasets import grunfeld

        dtapa = grunfeld.data.load_pandas()
        # Stata example/data seems to miss last firm
        dtapa_endog = dtapa.endog[:200]
        dtapa_exog = dtapa.exog[:200]
        exog = add_constant(dtapa_exog[["value", "capital"]], prepend=False)
        # asserts do not work for pandas
        cls.res_wls = WLS(dtapa_endog, exog, weights=1 / dtapa_exog["value"]).fit()
        w_sqrt = 1 / np.sqrt(np.asarray(dtapa_exog["value"]))
        cls.res_ols = OLS(
            dtapa_endog * w_sqrt, np.asarray(exog) * w_sqrt[:, None]
        ).fit()
        ids = np.asarray(dtapa_exog[["firm"]], "S20")
        firm_names, firm_id = np.unique(ids, return_inverse=True)
        cls.groups = firm_id
        # time indicator in range(max Ti)
        time = np.require(dtapa_exog[["year"]], requirements="W")
        time -= time.min()
        cls.time = np.squeeze(time).astype(int)
        # nw_panel function requires interval bounds
        cls.tidx = [(i * 20, 20 * (i + 1)) for i in range(10)]

    def test_all(self):
        all_cov = [
            ("HC0", dict(use_t=True)),
            ("HC1", dict(use_t=True)),
            ("HC2", dict(use_t=True)),
            ("HC3", dict(use_t=True)),
        ]

        for cov_type, kwds in all_cov:
            res1 = self.res_ols.get_robustcov_results(cov_type, **kwds)
            res2 = self.res_wls.get_robustcov_results(cov_type, **kwds)
            assert_allclose(res1.params, res2.params, rtol=1e-13)
            assert_allclose(res1.cov_params(), res2.cov_params(), rtol=1e-13)
            assert_allclose(res1.bse, res2.bse, rtol=1e-13)
            # The smallest p-value is about 1e-34, so far in the tail that it
            # magnifies the relative rounding error of its t-value
            assert_allclose(res1.pvalues, res2.pvalues, rtol=1e-11)
            mat = np.eye(len(res1.params))
            ft1 = res1.f_test(mat)
            ft2 = res2.f_test(mat)
            assert_allclose(ft1.fvalue, ft2.fvalue, rtol=1e-12)
            assert_allclose(ft1.pvalue, ft2.pvalue, rtol=5e-11)

    def test_fixed_scale(self):
        cov_type = "fixed_scale"
        kwds = {}
        res1 = self.res_ols.get_robustcov_results(cov_type, **kwds)
        res2 = self.res_wls.get_robustcov_results(cov_type, **kwds)
        assert_allclose(res1.params, res2.params, rtol=1e-13)
        assert_allclose(res1.cov_params(), res2.cov_params(), rtol=1e-13)
        assert_allclose(res1.bse, res2.bse, rtol=1e-13)
        assert_allclose(res1.pvalues, res2.pvalues, rtol=1e-12)

        tt = res2.t_test(np.eye(len(res2.params)), cov_p=res2.normalized_cov_params)
        assert_allclose(res2.cov_params(), res2.normalized_cov_params, rtol=1e-13)
        assert_allclose(res2.bse, tt.sd, rtol=1e-13)
        assert_allclose(res2.pvalues, tt.pvalue, rtol=1e-13)
        assert_allclose(res2.tvalues, tt.tvalue, rtol=1e-13)

        # using cov_type in fit
        mod = self.res_wls.model
        mod3 = WLS(mod.endog, mod.exog, weights=mod.weights)
        res3 = mod3.fit(cov_type=cov_type, cov_kwds=kwds)
        tt = res3.t_test(np.eye(len(res3.params)), cov_p=res3.normalized_cov_params)
        assert_allclose(res3.cov_params(), res3.normalized_cov_params, rtol=1e-13)
        assert_allclose(res3.bse, tt.sd, rtol=1e-13)
        assert_allclose(res3.pvalues, tt.pvalue, rtol=1e-13)
        assert_allclose(res3.tvalues, tt.tvalue, rtol=1e-13)


@pytest.mark.parametrize("form", ["list", "tuple", "series"])
def test_hac_groupsum_time_array_like(form):
    # time is documented as array_like; a list or tuple raised in
    # np.nonzero and a Series in the comparison of misaligned slices
    rng = np.random.default_rng(41)
    nobs = 60
    x = add_constant(rng.standard_normal((nobs, 2)))
    y = x @ [1.0, 0.5, 0.2] + rng.standard_normal(nobs)
    time = np.tile(np.arange(10), 6)
    alt = {"list": time.tolist(), "tuple": tuple(time), "series": pd.Series(time)}
    res = OLS(y, x).fit()
    expected = res.get_robustcov_results("hac-groupsum", time=time, maxlags=1)
    robust = res.get_robustcov_results("hac-groupsum", time=alt[form], maxlags=1)
    # Driscoll-Kraay by hand: sum the scores by period, Bartlett-weighted
    # autocovariances of the period sums, cluster small sample correction
    scores = x * res.resid[:, None]
    sums = np.array([scores[time == t].sum(0) for t in range(10)])
    s_mat = sums.T @ sums
    gamma = sums[1:].T @ sums[:-1]
    s_mat += 0.5 * (gamma + gamma.T)
    xpxi = np.linalg.inv(x.T @ x)
    corr = 10 / 9 * (nobs - 1) / (nobs - 3)
    cov = corr * xpxi @ s_mat @ xpxi
    assert_allclose(robust.cov_params(), cov, rtol=1e-10)
    assert_allclose(expected.cov_params(), cov, rtol=1e-10)
    assert robust.df_resid_inference == expected.df_resid_inference


def test_cov_type_fixed_scale():
    # this is a unit test from scipy curvefit for `absolute_sigma` keyword
    xdata = np.array([0, 1, 2, 3, 4, 5])
    ydata = np.array([1, 1, 5, 7, 8, 12])
    sigma = np.array([1, 2, 1, 2, 1, 2])

    xdata = np.column_stack((xdata, np.ones(len(xdata))))
    weights = 1.0 / sigma**2

    res = WLS(ydata, xdata, weights=weights).fit()
    assert_allclose(res.bse, [0.20659803, 0.57204404], rtol=1e-3)

    res = WLS(ydata, xdata, weights=weights).fit()
    assert_allclose(res.bse, [0.20659803, 0.57204404], rtol=1e-3)

    res = WLS(ydata, xdata, weights=weights).fit(cov_type="fixed scale")
    assert_allclose(res.bse, [0.30714756, 0.85045308], rtol=1e-3)

    res = WLS(ydata, xdata, weights=weights / 9.0).fit(cov_type="fixed scale")
    assert_allclose(res.bse, [3 * 0.30714756, 3 * 0.85045308], rtol=1e-3)

    res = WLS(ydata, xdata, weights=weights).fit(
        cov_type="fixed scale", cov_kwds={"scale": 9}
    )
    assert_allclose(res.bse, [3 * 0.30714756, 3 * 0.85045308], rtol=1e-3)


@pytest.fixture(scope="module")
def ols_panel():
    # 6 panels of 10 periods, stacked by panel
    rng = np.random.default_rng(40)
    nobs = 60
    x = add_constant(rng.standard_normal((nobs, 2)))
    y = x @ [1.0, 0.5, 0.2] + rng.standard_normal(nobs)
    groups = np.repeat(np.arange(6), 10)
    time = np.tile(np.arange(10), 6)
    return OLS(y, x).fit(), groups, time


def _hac_sandwich(res, nlags, weights):
    x = res.model.exog
    scores = x * res.resid[:, None]
    s_mat = scores.T @ scores
    for j in range(1, nlags + 1):
        gamma = scores[j:].T @ scores[:-j]
        s_mat += weights[j] * (gamma + gamma.T)
    xpxi = np.linalg.inv(x.T @ x)
    return xpxi @ s_mat @ xpxi


def _crv1(res, groups):
    # CRV1 with the small sample correction G / (G - 1) * (n - 1) / (n - k)
    x = res.model.exog
    nobs, k = x.shape
    scores = x * res.resid[:, None]
    labels = np.unique(groups)
    sums = np.array([scores[groups == g].sum(0) for g in labels])
    xpxi = np.linalg.inv(x.T @ x)
    n_groups = len(labels)
    corr = n_groups / (n_groups - 1) * (nobs - 1) / (nobs - k)
    return corr * xpxi @ (sums.T @ sums) @ xpxi


@pytest.mark.parametrize("kernel", ["bartlett", "uniform", sw.weights_uniform])
@pytest.mark.parametrize("keyword", ["kernel", "weights_func"])
def test_hac_kernel_by_name_or_callable(ols_panel, kernel, keyword):
    res = ols_panel[0]
    nlags = 2
    if isinstance(kernel, str) and kernel == "bartlett":
        weights = 1 - np.arange(nlags + 1) / (nlags + 1)
    else:
        weights = np.ones(nlags + 1)
    robust = res.get_robustcov_results("HAC", maxlags=nlags, **{keyword: kernel})
    expected = _hac_sandwich(res, nlags, weights)
    assert_allclose(robust.cov_params(), expected, rtol=1e-10)


@pytest.mark.parametrize("cov_type", ["HC0", "HC3"])
def test_hc_rejects_keywords(ols_panel, cov_type):
    with pytest.raises(ValueError, match="does not use keywords"):
        ols_panel[0].get_robustcov_results(cov_type, maxlags=2)


def test_unknown_cov_type_raises(ols_panel):
    with pytest.raises(ValueError, match="cov_type not recognized"):
        ols_panel[0].get_robustcov_results("not-a-cov-type")


@pytest.mark.parametrize("form", ["array", "list", "column", "series"])
def test_cluster_groups_input_forms(ols_panel, form):
    res, groups, _ = ols_panel
    alt = {
        "array": groups,
        "list": groups.tolist(),
        "column": groups[:, None],
        "series": pd.Series(groups),
    }[form]
    robust = res.get_robustcov_results("cluster", groups=alt)
    assert_allclose(robust.cov_params(), _crv1(res, groups), rtol=1e-10)
    assert robust.df_resid_inference == 5


@pytest.mark.parametrize("form", ["array", "list", "frame"])
def test_cluster_two_way_input_forms(ols_panel, form):
    res, groups, time = ols_panel
    alt = {
        "array": np.column_stack([groups, time]),
        "list": [groups, time],
        "frame": pd.DataFrame({"g": groups, "t": time}),
    }[form]
    robust = res.get_robustcov_results("cluster", groups=alt)
    # two-way: V(groups) + V(time) - V(intersection), each with its own CRV1
    # correction
    expected = _crv1(res, groups) + _crv1(res, time) - _crv1(res, 10 * groups + time)
    assert_allclose(robust.cov_params(), expected, rtol=1e-10)
    # inference uses the smaller number of clusters, min(6, 10) - 1
    assert robust.df_resid_inference == 5


def test_cluster_two_way_no_df_correction(ols_panel):
    res, groups, time = ols_panel
    groups2 = np.column_stack([groups, time])
    adjusted = res.get_robustcov_results("cluster", groups=groups2, use_t=True)
    robust = res.get_robustcov_results(
        "cluster", groups=groups2, df_correction=False, use_t=True
    )
    assert not hasattr(robust, "df_resid_inference")
    assert_allclose(robust.cov_params(), adjusted.cov_params(), rtol=1e-12)
    ci_half = stats.t.ppf(0.975, res.df_resid) * robust.bse
    assert_allclose(robust.conf_int()[:, 1] - robust.params, ci_half, rtol=1e-10)


def test_cluster_more_than_two_dimensions_raises(ols_panel):
    res, groups, time = ols_panel
    groups3 = np.stack([np.column_stack([groups, time])] * 2, axis=-1)
    with pytest.raises(ValueError, match="only two groups are supported"):
        res.get_robustcov_results("cluster", groups=groups3)


@pytest.mark.parametrize(
    "cov_type, keyword, df_denom",
    [("cluster", "groups", 9), ("hac-groupsum", "time", 9), ("HC1", None, 197)],
)
def test_f_pvalue_before_fvalue(cov_type, keyword, df_denom):
    # f_pvalue used df_resid if it was accessed before fvalue, not the number
    # of firms minus 1
    data = grunfeld.load_pandas().data
    data = data[data["firm"] != "American Steel"].sort_values(["firm", "year"])
    exog = add_constant(data[["value", "capital"]])
    firm = np.unique(data["firm"], return_inverse=True)[1]
    year = np.unique(data["year"], return_inverse=True)[1]
    cov_kwds = {
        None: {},
        "groups": {"groups": firm},
        "time": {"time": year, "maxlags": 2},
    }[keyword]
    mod = OLS(data["invest"], exog)

    first = mod.fit(cov_type=cov_type, cov_kwds=cov_kwds).f_pvalue
    res = mod.fit(cov_type=cov_type, cov_kwds=cov_kwds)
    ft = res.f_test(np.eye(3)[1:])
    assert ft.df_denom == df_denom
    assert_allclose(res.fvalue, ft.fvalue, rtol=1e-12)
    assert_allclose(first, stats.f.sf(ft.fvalue, 2, df_denom), rtol=1e-10)
    assert_allclose(res.f_pvalue, first, rtol=1e-12)


def test_f_pvalue_few_clusters():
    # 3 groups identify 2 restrictions, fewer than the 4 slopes
    rng = np.random.default_rng(4321)
    groups = np.repeat(np.arange(3), 20)
    exog = add_constant(rng.standard_normal((60, 4)))
    mod = OLS(exog.sum(1) + rng.standard_normal(60), exog)
    fit_kwds = {"cov_type": "cluster", "cov_kwds": {"groups": groups}}
    with pytest.warns(ValueWarning, match="does not have full rank"):
        first = mod.fit(**fit_kwds).f_pvalue
    with pytest.warns(ValueWarning, match="does not have full rank"):
        ft = mod.fit(**fit_kwds).f_test(np.eye(5)[1:])
    assert ft.df_num == 2
    assert_allclose(first, ft.pvalue, rtol=1e-10)


def test_hac_panel_requires_groups_or_time(ols_panel):
    with pytest.raises(ValueError, match="either time or groups"):
        ols_panel[0].get_robustcov_results("hac-panel", maxlags=1)


def test_hac_groupsum_no_df_correction(ols_panel):
    res, _, time = ols_panel
    adjusted = res.get_robustcov_results(
        "hac-groupsum", time=time, maxlags=1, use_t=True
    )
    robust = res.get_robustcov_results(
        "hac-groupsum", time=time, maxlags=1, df_correction=False, use_t=True
    )
    # the number of panels minus one, as in Stata's xtscc
    assert adjusted.df_resid_inference == 5
    assert not hasattr(robust, "df_resid_inference")
    assert_allclose(robust.cov_params(), adjusted.cov_params(), rtol=1e-12)
    tstat = robust.params / robust.bse
    assert_allclose(
        robust.pvalues, 2 * stats.t.sf(np.abs(tstat), res.df_resid), rtol=1e-10
    )
    assert_allclose(
        adjusted.pvalues, 2 * stats.t.sf(np.abs(tstat), 5), rtol=1e-10
    )


def _grunfeld_by(order, years=1):
    from statsmodels.datasets import grunfeld

    # the 200 rows of the Stata example: 10 firms with 20 years each
    data = grunfeld.load_pandas().data.iloc[:200]
    if order == "year":
        data = data.sort_values(["year", "firm"])
    elif order == "shuffled":
        data = data.iloc[np.random.default_rng(12345).permutation(200)]
    exog = add_constant(data[["value", "capital"]], prepend=False)
    # integer periods of `years` years each, from 0
    time = (data["year"] - data["year"].min()).to_numpy().astype(np.intp)
    return data, exog, time // years


def _fit_grunfeld(model, data, exog, cov_kwds):
    from statsmodels.genmod.generalized_linear_model import GLM

    mod = (OLS if model == "OLS" else GLM)(data["invest"], exog)
    return mod.fit(cov_type="hac-groupsum", cov_kwds=cov_kwds, use_t=True)


@pytest.mark.parametrize("model", ["OLS", "GLM"])
@pytest.mark.parametrize("order", ["firm", "year", "shuffled"])
def test_hac_groupsum_groups_any_order(model, order):
    # Driscoll-Kraay with 4 lags, compared with Stata's xtscc, whose degrees
    # of freedom are the number of firms minus one, 9, in any order of the
    # rows. The firm names are the units.
    data, exog, time = _grunfeld_by(order)
    cov_kwds = {
        "time": time,
        "groups": data["firm"],
        "maxlags": 4,
        "use_correction": False,
    }
    res = _fit_grunfeld(model, data, exog, cov_kwds)
    ref = res2.results_nw_groupsum4
    table = ref.params_table
    assert res.df_resid_inference == ref.df_r == ref.N_g - 1
    # the Stata estimates agree with these to about 8 significant digits
    assert_allclose(res.params, table[:, 0], rtol=1e-7)
    assert_allclose(res.bse, table[:, 1], rtol=1e-6)
    assert_allclose(res.pvalues, table[:, 3], rtol=1e-5)
    assert_allclose(res.conf_int(), table[:, 4:6], rtol=1e-6)
    f_test = res.f_test(np.eye(3)[:2])
    assert f_test.df_denom == ref.df_r
    assert_allclose(f_test.fvalue, ref.F, rtol=1e-6)


@pytest.mark.parametrize("model", ["OLS", "GLM"])
def test_hac_groupsum_repeated_time_raises(model):
    # Stacked by year, consecutive rows have the same time and time never
    # decreases, so the number of firms cannot be found from time. It was 1,
    # with 0 degrees of freedom.
    data, exog, time = _grunfeld_by("year")
    cov_kwds = {"time": time, "maxlags": 4, "use_correction": False}
    with pytest.raises(ValueError, match="never decreases, so the data are"):
        _fit_grunfeld(model, data, exog, cov_kwds)
    # without the degrees of freedom correction the order does not matter
    cov_kwds["df_correction"] = False
    res = _fit_grunfeld(model, data, exog, cov_kwds)
    assert not hasattr(res, "df_resid_inference")
    assert_allclose(res.bse, res2.results_nw_groupsum4.params_table[:, 1], rtol=1e-6)


@pytest.mark.parametrize("model", ["OLS", "GLM"])
@pytest.mark.parametrize(
    "order, years, df, warns",
    [
        # stacked by firm: the 10 firms
        ("firm", 1, 9, False),
        # stacked by firm, with two years in each period: the 10 firms
        ("firm", 2, 9, True),
        # shuffled, with the same year in 12 pairs of consecutive rows: one
        # plus the 94 times the year decreases, not the 10 firms
        ("shuffled", 1, 94, True),
    ],
)
def test_hac_groupsum_units_from_time(model, order, years, df, warns):
    # Without groups, the firms are counted as one plus the number of times
    # time decreases from one row to the next, as before. If consecutive rows
    # also have the same time, this count is right only when the rows are
    # stacked by firm, and a FutureWarning asks for groups.
    data, exog, time = _grunfeld_by(order, years)
    cov_kwds = {"time": time, "maxlags": 4, "use_correction": False}
    with warnings.catch_warnings():
        # any other FutureWarning fails the test
        warnings.simplefilter("error", FutureWarning)
        if warns:
            match = "Pass the unit of each observation in groups"
            with pytest.warns(FutureWarning, match=match) as record:
                res = _fit_grunfeld(model, data, exog, cov_kwds)
            assert record.pop(FutureWarning).filename == __file__
        else:
            res = _fit_grunfeld(model, data, exog, cov_kwds)
        # neither groups nor df_correction=False warns
        kwds_groups = {**cov_kwds, "groups": data["firm"]}
        expected = _fit_grunfeld(model, data, exog, kwds_groups)
        kwds_no_df = {**cov_kwds, "df_correction": False}
        res_no_df = _fit_grunfeld(model, data, exog, kwds_no_df)
    assert res.df_resid_inference == df
    assert expected.df_resid_inference == 9
    assert not hasattr(res_no_df, "df_resid_inference")
    # the units only set the degrees of freedom
    assert_allclose(res.bse, expected.bse, rtol=1e-13)
    assert_allclose(res_no_df.bse, expected.bse, rtol=1e-13)


@pytest.mark.parametrize("shape", ["1-d", "column"])
def test_hac_groupsum_groups_forms(ols_panel, shape):
    res, groups, time = ols_panel
    alt = groups if shape == "1-d" else groups[:, None]
    robust = res.get_robustcov_results(
        "hac-groupsum", time=time, groups=alt, maxlags=1
    )
    expected = res.get_robustcov_results("hac-groupsum", time=time, maxlags=1)
    assert_allclose(robust.cov_params(), expected.cov_params(), rtol=1e-13)
    assert robust.n_groups == expected.n_groups == 6
    assert robust.cov_kwds["groups"].shape == (60,)


def test_hac_groupsum_groups_wrong_length(ols_panel):
    res, groups, time = ols_panel
    with pytest.raises(ValueError, match="one value for each of the 60"):
        res.get_robustcov_results(
            "hac-groupsum", time=time, groups=groups[:-1], maxlags=1
        )


@pytest.mark.parametrize(
    "cov_type, kind, n_groups",
    [
        ("cluster", "groups", 6),
        ("cluster", "two-way", (6, 10)),
        ("hac-panel", "groups", 6),
        ("hac-panel", "time", 6),
        ("hac-groupsum", "time", 6),
    ],
)
def test_robustcov_n_groups_on_new_results(cov_type, kind, n_groups):
    # n_groups was set on the results get_robustcov_results was called on
    rng = np.random.default_rng(42)
    nobs = 60
    x = add_constant(rng.standard_normal((nobs, 2)))
    y = x @ [1.0, 0.5, 0.2] + rng.standard_normal(nobs)
    # 6 panels of 10 periods, stacked by panel
    groups = np.repeat(np.arange(6), 10)
    time = np.tile(np.arange(10), 6)
    kwds = {
        "groups": {"groups": groups},
        "two-way": {"groups": np.column_stack([groups, time])},
        "time": {"time": time},
    }[kind]
    if cov_type != "cluster":
        kwds["maxlags"] = 1
    res = OLS(y, x).fit()
    robust = res.get_robustcov_results(cov_type, **kwds)
    assert robust.n_groups == n_groups
    assert not hasattr(res, "n_groups")
    # the inference df use the (smaller) number of groups
    assert robust.df_resid_inference == np.min(n_groups) - 1
    # through fit, the results are created with that covariance
    res_fit = OLS(y, x).fit(cov_type=cov_type, cov_kwds=kwds)
    assert res_fit.n_groups == n_groups


@pytest.mark.parametrize(
    "cov_info",
    [
        ("nonrobust", {}),
        ("HC0", {}),
        ("HC1", {}),
        ("HC2", {}),
        ("HC3", {}),
        ("HAC", {"maxlags": 7}),
        ("cluster", {"groups": (np.arange(500) % 27)}),
        ("cluster-jk", {"groups": (np.arange(500) % 27)}),
        ("cluster-crv3", {"groups": (np.arange(500) % 27)}),
    ],
)
def test_qr_equiv(cov_info):
    cov_type, cov_kwds = cov_info
    rs = np.random.RandomState(123498)
    x = rs.standard_normal((500, 3))
    b = np.ones(3)
    y = x @ b + rs.standard_normal(500)
    mod = OLS(y, x)
    pinv_fit = mod.fit(cov_type=cov_type, cov_kwds=cov_kwds)
    qr_fit = mod.fit(cov_type=cov_type, cov_kwds=cov_kwds, method="qr")
    assert_allclose(pinv_fit.bse, qr_fit.bse)


class TestOLSRobustClusterJK:

    @classmethod
    def setup_class(cls):

        from statsmodels.datasets import grunfeld

        dtapa = grunfeld.data.load_pandas()

        cls.dtapa_endog = dtapa.endog[:200]
        dtapa_exog = dtapa.exog[:200]
        cls.exog = add_constant(dtapa_exog[["value", "capital"]], prepend=False)
        cls.N = cls.exog.shape[0]
        cls.id = pd.Series(range(cls.N))
        cls.firm = dtapa.data.firm[:200]
        cls.G = len(np.unique(cls.firm))

    def test_hc3_vs_crv3(self):

        # test hc3 vs crv3 inference

        res_hc3 = OLS(self.dtapa_endog, self.exog).fit(cov_type="HC3")

        res_crv3 = OLS(self.dtapa_endog, self.exog).fit(
            cov_type="cluster-crv3",
            cov_kwds={"groups": self.id, "use_correction": False},
        )

        assert_allclose(res_hc3.tvalues, res_crv3.tvalues, rtol=1e-06)
        assert_allclose(res_hc3.pvalues, res_crv3.pvalues, rtol=1e-06)

    def test_cr3_vs_r(self):

        res_crv3 = OLS(self.dtapa_endog, self.exog).fit(
            cov_type="cluster-crv3",
            cov_kwds={"groups": self.firm, "use_correction": True, "use_t": True},
        )

        res_crv3_jk = OLS(self.dtapa_endog, self.exog).fit(
            cov_type="cluster-jk",
            cov_kwds={"groups": self.firm, "use_correction": True, "use_t": True},
        )

        # check the actual .fit()-produced covariance against the R reference

        assert_allclose(res2.results_cluster_crv3.cov, res_crv3.cov_params(), rtol=1e-6)
        assert_allclose(
            res2.results_cluster_crv_jk.cov, res_crv3_jk.cov_params(), rtol=1e-6
        )

        # and cross-check the standalone helper agrees with the .fit() path

        assert_allclose(
            res_crv3.cov_params(),
            sw.cov_cluster(res_crv3, self.firm, True, "cluster-crv3"),
            rtol=1e-6,
        )
        assert_allclose(
            res_crv3_jk.cov_params(),
            sw.cov_cluster(res_crv3_jk, self.firm, True, "cluster-jk"),
            rtol=1e-6,
        )

        assert_allclose(res_crv3.tvalues, res2.results_cluster_crv3.tvalues, rtol=1e-6)
        assert_allclose(
            res_crv3_jk.tvalues, res2.results_cluster_crv_jk.tvalues, rtol=1e-6
        )

        def pvalue(x, G):
            return 2 * np.minimum(t.cdf(x, G - 1), 1 - t.cdf(x, G - 1))

        assert_allclose(
            pvalue(res_crv3.tvalues, self.G),
            res2.results_cluster_crv3.pvalues,
            rtol=1e-6,
        )
        assert_allclose(
            pvalue(res_crv3_jk.tvalues, self.G),
            res2.results_cluster_crv_jk.pvalues,
            rtol=1e-6,
        )


class TestWLSRobustClusterJK:

    @classmethod
    def setup_class(cls):

        from statsmodels.datasets import grunfeld

        dtapa = grunfeld.data.load_pandas()

        cls.dtapa_endog = dtapa.endog[:200]
        dtapa_exog = dtapa.exog[:200]
        cls.exog = add_constant(dtapa_exog[["value", "capital"]], prepend=False)
        cls.N = cls.exog.shape[0]
        cls.id = pd.Series(range(cls.N))
        cls.firm = dtapa.data.firm[:200]
        cls.G = len(np.unique(cls.firm))
        cls.weights = np.arange(1, cls.N + 1, 1)

    def test_hc3_vs_crv3(self):

        # test hc3 vs crv3 inference

        res_hc3 = WLS(self.dtapa_endog, self.exog, self.weights).fit(
            cov_type="HC3"
        )

        res_crv3 = WLS(self.dtapa_endog, self.exog, self.weights).fit(
            cov_type="cluster-crv3",
            cov_kwds={"groups": self.id, "use_correction": False},
        )

        assert_allclose(res_hc3.tvalues, res_crv3.tvalues, rtol=1e-06)
        assert_allclose(res_hc3.pvalues, res_crv3.pvalues, rtol=1e-06)

    def test_cr3_vs_r(self):

        res_crv3_wls = WLS(self.dtapa_endog, self.exog, self.weights).fit(
            cov_type="cluster-crv3",
            cov_kwds={"groups": self.firm, "use_correction": True, "use_t": True},
        )

        res_crv3_jk_wls = WLS(self.dtapa_endog, self.exog, self.weights).fit(
            cov_type="cluster-jk",
            cov_kwds={"groups": self.firm, "use_correction": True, "use_t": True},
        )

        assert_allclose(
            res2.results_cluster_crv3_wls.cov, res_crv3_wls.cov_params(), rtol=1e-6
        )
        assert_allclose(
            res2.results_cluster_crv_jk_wls.cov, res_crv3_jk_wls.cov_params(), rtol=1e-6
        )

        assert_allclose(
            res_crv3_wls.tvalues, res2.results_cluster_crv3_wls.tvalues, rtol=1e-6
        )
        assert_allclose(
            res_crv3_jk_wls.tvalues, res2.results_cluster_crv_jk_wls.tvalues, rtol=1e-6
        )

        def pvalue(x, G):
            return 2 * np.minimum(t.cdf(x, G - 1), 1 - t.cdf(x, G - 1))

        assert_allclose(
            pvalue(res_crv3_wls.tvalues, self.G),
            res2.results_cluster_crv3_wls.pvalues,
            rtol=1e-6,
        )
        assert_allclose(
            pvalue(res_crv3_jk_wls.tvalues, self.G),
            res2.results_cluster_crv_jk_wls.pvalues,
            rtol=1e-6,
        )


class TestClusterJackknifeRegressions:
    """
    Regression tests for bugs in the original 'cluster-crv3'/'cluster-jk'
    implementation that were not covered by any existing test:

    - the leave-one-cluster-out mask used the position of a cluster's label
      in ``np.unique(group)`` instead of the label itself, silently
      corrupting results for ordinary (non 0-indexed) integer group labels
    - a regressor collinear within a cluster (e.g. a cluster fixed effect)
      made the leave-one-cluster-out design singular, and this was not
      detected
    - two-way clustering silently returned an invalid (non positive
      semi-definite) covariance matrix
    - a single cluster silently produced an all-zero covariance instead of
      raising
    - the shared ``covtype.get_robustcov_results`` dispatcher (used by GLM
      and the discrete models) advertised the new cov_types in its
      docstring without actually supporting them
    - ``res.cov_kwds["description"]`` always reported "(CRV1)" regardless
      of which estimator was actually used
    - ``cov_cluster``'s ``crv_type`` argument silently accepted unrecognized
      values
    - the documented ``df_correction`` behavior never took effect for the
      new cov_types
    """

    @classmethod
    def setup_class(cls):
        from statsmodels.datasets import grunfeld

        dtapa = grunfeld.data.load_pandas()

        cls.dtapa_endog = dtapa.endog[:200]
        dtapa_exog = dtapa.exog[:200]
        cls.exog = add_constant(dtapa_exog[["value", "capital"]], prepend=False)
        cls.N = cls.exog.shape[0]
        cls.firm = dtapa.data.firm[:200]
        cls.G = len(np.unique(cls.firm))
        # integer-coded, already-contiguous cluster labels equivalent to
        # `firm`, plus a shifted (non 0-indexed, non-contiguous) version

        _, firm_codes = np.unique(cls.firm, return_inverse=True)
        cls.firm_codes = firm_codes.astype(int)
        cls.firm_codes_shifted = cls.firm_codes + 1001

    @pytest.mark.parametrize("cov_type", ["cluster-crv3", "cluster-jk"])
    def test_noncontiguous_integer_labels_match_contiguous(self, cov_type):
        res_contig = OLS(self.dtapa_endog, self.exog).fit(
            cov_type=cov_type,
            cov_kwds={"groups": self.firm_codes, "use_correction": True},
        )
        res_shifted = OLS(self.dtapa_endog, self.exog).fit(
            cov_type=cov_type,
            cov_kwds={"groups": self.firm_codes_shifted, "use_correction": True},
        )
        assert_allclose(res_contig.cov_params(), res_shifted.cov_params(), rtol=1e-10)
        # sanity: string labels always went through the reindexing branch,
        # so they were never affected by this bug -- results should match

        res_str = OLS(self.dtapa_endog, self.exog).fit(
            cov_type=cov_type,
            cov_kwds={"groups": self.firm, "use_correction": True},
        )
        assert_allclose(res_contig.cov_params(), res_str.cov_params(), rtol=1e-10)
        # and the result should be far from all-zero (the failure mode when
        # the leave-one-cluster-out mask silently selected zero rows)

        cov_params = np.asarray(res_shifted.cov_params())
        assert np.max(np.abs(cov_params)) > 1e-6

    @pytest.mark.parametrize("cov_type", ["cluster-crv3", "cluster-jk"])
    def test_two_way_clustering_not_supported(self, cov_type):
        time = np.tile(np.arange(20), 10)
        with pytest.raises(NotImplementedError):
            OLS(self.dtapa_endog, self.exog).fit(
                cov_type=cov_type,
                cov_kwds={"groups": (self.firm_codes, time)},
            )

    @pytest.mark.parametrize("cov_type", ["cluster-crv3", "cluster-jk"])
    def test_fixed_effect_collinear_with_cluster_raises(self, cov_type):
        dummies = pd.get_dummies(self.firm, drop_first=True).astype(float)
        dummies.index = self.exog.index
        exog_fe = pd.concat([self.exog, dummies], axis=1)
        with pytest.raises(ValueError, match="rank-deficient"):
            OLS(self.dtapa_endog, exog_fe).fit(
                cov_type=cov_type,
                cov_kwds={"groups": self.firm},
            )

    @pytest.mark.parametrize("cov_type", ["cluster-crv3", "cluster-jk"])
    def test_single_cluster_raises(self, cov_type):
        single = np.zeros(self.N, dtype=int)
        with pytest.raises(ValueError, match="at least 2 clusters"):
            OLS(self.dtapa_endog, self.exog).fit(
                cov_type=cov_type,
                cov_kwds={"groups": single},
            )

    @pytest.mark.parametrize("cov_type", ["cluster-crv3", "cluster-jk"])
    def test_glm_raises_clear_error(self, cov_type):
        from statsmodels.genmod import families
        from statsmodels.genmod.generalized_linear_model import GLM

        with pytest.raises(TypeError, match="wexog"):
            GLM(self.dtapa_endog, self.exog, family=families.Gaussian()).fit(
                cov_type=cov_type,
                cov_kwds={"groups": self.firm},
            )

    @pytest.mark.parametrize(
        "cov_type,expected",
        [
            ("cluster", "(CRV1)"),
            ("cluster-crv3", "(CRV3)"),
            ("cluster-jk", "cluster correlation"),
        ],
    )
    def test_description_matches_cov_type(self, cov_type, expected):
        res = OLS(self.dtapa_endog, self.exog).fit(
            cov_type=cov_type, cov_kwds={"groups": self.firm}
        )
        assert expected in res.cov_kwds["description"]
        if cov_type != "cluster":
            assert "CRV1" not in res.cov_kwds["description"]

    @pytest.mark.parametrize("crv_type", ["bogus", "CRV3", "cluster_jk"])
    def test_cov_cluster_rejects_unknown_crv_type(self, crv_type):
        res = OLS(self.dtapa_endog, self.exog).fit()
        with pytest.raises(ValueError, match="crv_type"):
            sw.cov_cluster(res, self.firm, crv_type=crv_type)

    @pytest.mark.parametrize("cov_type", ["cluster-crv3", "cluster-jk"])
    def test_df_correction_adjusts_df_resid_inference(self, cov_type):
        res = OLS(self.dtapa_endog, self.exog).fit(
            cov_type=cov_type,
            cov_kwds={"groups": self.firm, "use_t": True},
        )
        assert res.df_resid_inference == self.G - 1

        res_nocorr = OLS(self.dtapa_endog, self.exog).fit(
            cov_type=cov_type,
            cov_kwds={"groups": self.firm, "use_t": True, "df_correction": False},
        )
        assert not hasattr(res_nocorr, "df_resid_inference")


class TestClusterJKvsRSandwich:
    """
    Cross-check `cov_type='cluster-crv3'/'cluster-jk'` against the CRAN
    `sandwich` package's `vcovJK()` -- a second, independent, actively
    maintained R implementation of the same leave-one-cluster-out
    jackknife/CRV3 estimator used to validate the original
    `results_cluster_crv3`/`results_cluster_crv_jk`-style reference values
    (computed there via the `summclust` package). See
    results/generate_crv3_jackknife.py and
    results/crv3_jackknife_r_results.R for how the reference values in
    results/results_grunfeld_ols_robust_cluster.py were produced; both
    scripts are self-contained and re-runnable.
    """

    @classmethod
    def setup_class(cls):
        from statsmodels.datasets import grunfeld

        dtapa = grunfeld.data.load_pandas()

        cls.dtapa_endog = dtapa.endog[:200]
        dtapa_exog = dtapa.exog[:200]
        cls.exog = add_constant(dtapa_exog[["value", "capital"]], prepend=False)
        cls.firm = dtapa.data.firm[:200]
        cls.weights = np.arange(1, len(cls.dtapa_endog) + 1)

    @pytest.mark.parametrize(
        "cov_type,ref_name",
        [
            ("cluster-crv3", "results_cluster_crv3_sandwich_r"),
            ("cluster-jk", "results_cluster_jk_sandwich_r"),
        ],
    )
    def test_ols_vs_r_sandwich(self, cov_type, ref_name):
        ref = getattr(res2, ref_name)
        result = OLS(self.dtapa_endog, self.exog).fit(
            cov_type=cov_type,
            cov_kwds={"groups": self.firm, "use_correction": True, "use_t": True},
        )
        assert_allclose(result.params, ref.params_table[:, 0], rtol=1e-6)
        assert_allclose(result.bse, ref.params_table[:, 1], rtol=1e-6)
        assert_allclose(result.tvalues, ref.params_table[:, 2], rtol=1e-6)
        assert_allclose(result.pvalues, ref.params_table[:, 3], rtol=1e-6)
        assert_allclose(result.cov_params(), ref.cov, rtol=1e-6)

    @pytest.mark.parametrize(
        "cov_type,ref_name",
        [
            ("cluster-crv3", "results_cluster_crv3_wls_sandwich_r"),
            ("cluster-jk", "results_cluster_jk_wls_sandwich_r"),
        ],
    )
    def test_wls_vs_r_sandwich(self, cov_type, ref_name):
        ref = getattr(res2, ref_name)
        result = WLS(self.dtapa_endog, self.exog, self.weights).fit(
            cov_type=cov_type,
            cov_kwds={"groups": self.firm, "use_correction": True, "use_t": True},
        )
        assert_allclose(result.params, ref.params_table[:, 0], rtol=1e-6)
        assert_allclose(result.bse, ref.params_table[:, 1], rtol=1e-6)
        assert_allclose(result.tvalues, ref.params_table[:, 2], rtol=1e-6)
        assert_allclose(result.pvalues, ref.params_table[:, 3], rtol=1e-6)
        assert_allclose(result.cov_params(), ref.cov, rtol=1e-6)

    def test_r_sandwich_agrees_with_r_summclust(self):
        # The two independent R packages should themselves agree, since
        # they implement the same estimator -- this pins that down so a
        # future edit can't silently let the two reference sources drift
        # apart without a visible test failure.

        assert_allclose(
            res2.results_cluster_crv3_sandwich_r.cov,
            res2.results_cluster_crv3.cov,
            rtol=1e-5,
        )
        assert_allclose(
            res2.results_cluster_jk_sandwich_r.cov,
            res2.results_cluster_crv_jk.cov,
            rtol=1e-5,
        )
        assert_allclose(
            res2.results_cluster_crv3_wls_sandwich_r.cov,
            res2.results_cluster_crv3_wls.cov,
            rtol=1e-5,
        )
        assert_allclose(
            res2.results_cluster_jk_wls_sandwich_r.cov,
            res2.results_cluster_crv_jk_wls.cov,
            rtol=1e-5,
        )


@pytest.mark.parametrize("cov_type", ["HC0", "HC1", "HC2", "HC3"])
def test_het_scale_labels(cov_type):
    # a Series with pandas data, as the residuals
    rng = np.random.default_rng(0)
    exog = pd.DataFrame({"const": 1.0, "x": rng.normal(size=20)})
    exog.index = [f"r{i}" for i in range(20)]
    endog = exog["x"] + rng.normal(size=20)
    res = OLS(endog, exog).fit(cov_type=cov_type)
    assert isinstance(res.het_scale, pd.Series)
    pd.testing.assert_index_equal(res.het_scale.index, exog.index)
    res_np = OLS(endog.to_numpy(), exog.to_numpy()).fit(cov_type=cov_type)
    assert type(res_np.het_scale) is np.ndarray
    assert_allclose(res.het_scale, res_np.het_scale, rtol=1e-12)


# Written by results/generate_results_robustcov_sandwich.R: lm, sandwich and
# lmtest in R. The lower triangle of the covariance by columns
SANDWICH_R = pd.read_csv(
    Path(__file__).parent / "results" / "robustcov_sandwich_r.csv",
    index_col=["model", "cov"],
)
# The coefficients of lm, printed by the script
PARAMS_R = {
    "ols": [-42.714369436559359, 0.115562156360552, 0.230678488731970],
    "wls": [-41.546575132137932, 0.116955018855612, 0.221341909214190],
    "gls": [-46.454421858911978, 0.109192105185250, 0.272555480261622],
    "glsar": [-65.562329503876683, 0.129502878987300, 0.251417700438134],
}


@pytest.fixture(scope="module")
def grunfeld_models():
    data = grunfeld.load_pandas().data
    data = data[data["firm"] != "American Steel"].sort_values(["firm", "year"])
    firm = np.unique(data["firm"], return_inverse=True)[1]
    year = data["year"].to_numpy(dtype=int)
    endog = data["invest"].to_numpy()
    exog = add_constant(data[["value", "capital"]]).to_numpy()
    weights = 1 + np.arange(len(endog)) % 3
    # AR(1) within a firm
    sigma = 0.6 ** np.abs(year[:, None] - year) * (firm[:, None] == firm)
    models = {
        "ols": OLS(endog, exog),
        "wls": WLS(endog, exog, weights=weights),
        "gls": GLS(endog, exog, sigma=sigma),
        "glsar": GLSAR(endog, exog, rho=[0.5, 0.2]),
    }
    return models, firm, year


def _check_cov_r(model, name, res):
    expected = np.zeros((3, 3))
    expected[np.triu_indices(3)] = SANDWICH_R.loc[(model, name)]
    expected = expected + expected.T - np.diag(np.diag(expected))
    # relative to the standard errors, the scales of the columns differ
    bse = np.sqrt(np.diag(expected))
    assert_allclose(res.cov_params() / np.outer(bse, bse),
                    expected / np.outer(bse, bse), rtol=0, atol=1e-10)
    assert_allclose(res.bse, bse, rtol=1e-10)


@pytest.mark.parametrize("model", ["ols", "wls", "gls", "glsar"])
@pytest.mark.parametrize("method", ["pinv", "qr", "chol"])
def test_fit_method_matches_r(grunfeld_models, model, method):
    res = grunfeld_models[0][model].fit(method=method)
    assert_allclose(res.params, PARAMS_R[model], rtol=1e-10)
    _check_cov_r(model, "nonrobust", res)


@pytest.mark.parametrize("model", ["ols", "wls", "gls", "glsar"])
@pytest.mark.parametrize(
    "cov", ["HC0", "HC1", "HC2", "HC3", "cluster", "cluster2"]
)
def test_hc_cluster_matches_r_sandwich(grunfeld_models, model, cov):
    models, firm, year = grunfeld_models
    if model == "glsar":
        # the first two observations are dropped
        firm, year = firm[2:], year[2:]
    cov_kwds = {
        "cluster": {"groups": firm},
        "cluster2": {"groups": np.column_stack([firm, year])},
    }.get(cov, {})
    res = models[model].fit(cov_type=cov.removesuffix("2") if cov_kwds else cov,
                            cov_kwds=cov_kwds)
    _check_cov_r(model, cov, res)


@pytest.mark.parametrize("kernel", ["bartlett", "uniform", "qs"])
@pytest.mark.parametrize(
    "model, cov_type",
    [
        (model, cov_type)
        for model in ("ols", "wls", "gls")
        for cov_type in ("HAC", "hac-panel", "hac-groupsum")
    ]
    + [("glsar", "HAC")],
)
def test_hac_kernels_match_r_sandwich(grunfeld_models, model, kernel, cov_type):
    models, firm, year = grunfeld_models
    maxlags = 2
    kernel_func = kernel
    if kernel == "qs":
        # The quadratic spectral kernel gives weight to all lags, and R uses
        # them. statsmodels stops at maxlags, so give it all lags and set the
        # bandwidth that kernel="quadratic_spectral" has with maxlags=2
        maxlags = models[model].wendog.shape[0] - 1 if cov_type == "HAC" else 19
        kernel_func = partial(sw.weights_quadratic_spectral, bandwidth=3)
    cov_kwds = {"maxlags": maxlags, "kernel": kernel_func}
    cov_kwds["use_correction"] = True if cov_type == "HAC" else "hac"
    if cov_type != "HAC":
        cov_kwds["groups"] = firm
    if cov_type == "hac-groupsum":
        cov_kwds["time"] = year
    res = models[model].fit(cov_type=cov_type, cov_kwds=cov_kwds)
    _check_cov_r(model, f"{cov_type}-{kernel}", res)


def test_hac_panel_cluster_correction_matches_r(grunfeld_models):
    models, firm, year = grunfeld_models
    # All autocovariances of a firm with weight 1 are clustering by firm
    cov_kwds = {"groups": firm, "maxlags": 19, "kernel": "uniform"}
    res = models["ols"].fit(
        cov_type="hac-panel", cov_kwds={**cov_kwds, "use_correction": "cluster"}
    )
    _check_cov_r("ols", "cluster", res)
    # Driscoll and Kraay without lags is clustering by year
    cov_kwds = {"time": year, "maxlags": 0, "use_correction": "cluster"}
    res = models["ols"].fit(cov_type="hac-groupsum", cov_kwds=cov_kwds)
    _check_cov_r("ols", "cluster-year", res)


# n s' S^-1 s with S from meatCL and meatHAC of sandwich, printed by the script
LM_R = {
    ("demean", "HC0"): 131.785621757346,
    ("demean", "HAC"): 62.3117820791453,
    ("demean", "cluster"): 17.4834661478162,
    ("demean", "cluster2"): 14.5768688492806,
    ("nodemean", "HC0"): 79.4402247206045,
    ("nodemean", "HAC"): 32.2709696928599,
    ("nodemean", "cluster"): 6.36144875387399,
    ("nodemean", "cluster2"): 4.68160764845649,
    ("use_lr", "HC0"): 715.731838325515,
    ("use_lr", "HAC"): 363.509143580758,
    ("use_lr", "cluster"): 454.364733180478,
    ("use_lr", "cluster2"): 411.875673642122,
}


@pytest.mark.parametrize("version, cov", list(LM_R))
def test_compare_lm_test_matches_r(grunfeld_models, version, cov):
    models, firm, year = grunfeld_models
    cov_type, cov_kwds = {
        "HC0": ("HC0", {}),
        "HAC": ("HAC", {"maxlags": 2}),
        "cluster": ("cluster", {"groups": firm}),
        "cluster2": ("cluster", {"groups": np.column_stack([firm, year])}),
    }[cov]
    full = models["ols"].fit(cov_type=cov_type, cov_kwds=cov_kwds)
    restricted = OLS(full.model.endog, full.model.exog[:, :1]).fit()
    kwds = {
        "demean": {"demean": True},
        "nodemean": {"demean": False},
        "use_lr": {"use_lr": True},
    }[version]
    lm, pvalue, df_diff = full.compare_lm_test(restricted, **kwds)
    assert_allclose(lm, LM_R[version, cov], rtol=1e-10)
    assert df_diff == 2
    assert_allclose(pvalue, stats.chi2.sf(lm, 2), rtol=1e-10)


def test_compare_lm_test_nonrobust_matches_r_bgtest(grunfeld_models):
    # The Breusch-Godfrey test for two lags is the LM test of the regression
    # that adds two lagged residuals. lmtest: bgtest(y ~ x - 1, order=2, fill=0)
    model = grunfeld_models[0]["ols"]
    restricted = model.fit()
    lags = lagmat(restricted.resid, 2)
    full = OLS(model.endog, np.column_stack([model.exog, lags])).fit()
    lm, pvalue, df_diff = full.compare_lm_test(restricted)
    assert_allclose(lm, 133.880819119556, rtol=1e-10)
    assert_allclose(pvalue, 8.47519134034253e-30, rtol=1e-8)
    assert df_diff == 2


@pytest.mark.parametrize("cov_type", ["nonrobust", "HC1", "HAC", "cluster"])
def test_compare_lm_test_ill_conditioned(cov_type):
    # A quadratic trend in the weeks of 2020 to 2022, in decimal years. The
    # statistic was wrong by 1% to 10%
    nobs = 156
    time = 2020 + np.arange(nobs) / 52
    centered = time - time.mean()
    rng = np.random.default_rng(54321)
    endog = 0.5 * centered + 0.4 * centered**2 + rng.standard_normal(nobs)
    exog = np.column_stack([np.ones(nobs), time, time**2])
    groups = np.arange(nobs) // 4
    cov_kwds = {"HAC": {"maxlags": 2}, "cluster": {"groups": groups}}
    kwds = {}
    if cov_type in cov_kwds:
        kwds["cov_kwds"] = cov_kwds[cov_type]
    res = OLS(endog, exog).fit(cov_type=cov_type, **kwds)
    restricted = OLS(endog, exog[:, :2]).fit()
    lm, _, df_diff = res.compare_lm_test(restricted)

    # n s' S^-1 s with the centered time, which spans the same spaces and is
    # well conditioned
    exog_c = np.column_stack([np.ones(nobs), centered, centered**2])
    params = np.linalg.lstsq(exog_c[:, :2], endog, rcond=None)[0]
    resid = endog - exog_c[:, :2] @ params
    scores = exog_c * resid[:, None]
    score = scores.mean(0)
    dev = scores - score
    if cov_type == "nonrobust":
        cov = np.mean(resid**2) * exog_c.T @ exog_c / nobs
    elif cov_type == "HC1":
        cov = dev.T @ dev / nobs
    elif cov_type == "HAC":
        cov = dev.T @ dev
        for lag, weight in ((1, 2 / 3), (2, 1 / 3)):
            cross = dev[lag:].T @ dev[:-lag]
            cov += weight * (cross + cross.T)
        cov /= nobs
    else:
        sums = np.array([dev[groups == g].sum(0) for g in np.unique(groups)])
        cov = sums.T @ sums / nobs
    expected = nobs * score @ np.linalg.solve(cov, score)
    assert df_diff == 1
    assert_allclose(lm, expected, rtol=1e-7)


@pytest.mark.parametrize("cov_type", ["nonrobust", "HC1"])
def test_compare_lm_test_rank_deficient(cov_type):
    # A redundant column in the full model does not change the test
    rng = np.random.default_rng(54322)
    exog = add_constant(rng.standard_normal((50, 2)))
    endog = 0.3 * exog[:, 2] + rng.standard_normal(50)
    redundant = np.column_stack([exog, exog[:, 1] + exog[:, 2]])
    with pytest.warns(SingularMatrixWarning):
        res = OLS(endog, redundant).fit(cov_type=cov_type)
    restricted = OLS(endog, exog[:, :2]).fit()
    lm, _, df_diff = res.compare_lm_test(restricted)
    expected = OLS(endog, exog).fit(cov_type=cov_type)
    assert df_diff == 1
    assert_allclose(lm, expected.compare_lm_test(restricted)[0], rtol=1e-10)
