"""Tests for linear mixed effects models."""
from statsmodels.compat.platform import PLATFORM_OSX
from statsmodels.compat.python import PYTHON_IMPL_WASM

import csv
from pathlib import Path
import warnings

import numpy as np
from numpy.testing import (
    assert_,
    assert_allclose,
    assert_almost_equal,
    assert_equal,
)
import pandas as pd
import pytest
from scipy import sparse, stats

from statsmodels import option_context
from statsmodels.base import _penalties as penalties
from statsmodels.formula._manager import FormulaManager
from statsmodels.iolib.summary2 import Summary
from statsmodels.regression.linear_model import OLS
from statsmodels.regression.mixed_linear_model import (
    MixedLM,
    MixedLMParams,
    VCSpec,
    _smw_logdet,
    _smw_solver,
)
import statsmodels.tools.numdiff as nd
from statsmodels.tools.sm_exceptions import (
    ConvergenceWarning,
    LabelMatchingWarning,
    MissingDataError,
    SingularMatrixWarning,
)

from .results import lme_r_results, mixedlm_optimum_r_results

# TODO: add tests with unequal group sizes


class R_Results:
    """
    A class for holding various results obtained from fitting one data
    set using lmer in R.

    Parameters
    ----------
    meth : str
        Either "ml" or "reml".
    irfs : str
        Either "irf", for independent random effects, or "drf" for
        dependent random effects.
    ds_ix : int
        The number of the data set

    """

    def __init__(self, meth, irfs, ds_ix):

        bname = f"_{meth}_{irfs}_{ds_ix:d}"

        self.coef = getattr(lme_r_results, "coef" + bname)
        self.vcov_r = getattr(lme_r_results, "vcov" + bname)
        self.cov_re_r = getattr(lme_r_results, "cov_re" + bname)
        self.scale_r = getattr(lme_r_results, "scale" + bname)
        self.loglike = getattr(lme_r_results, "loglike" + bname)

        if hasattr(lme_r_results, "ranef_mean" + bname):
            self.ranef_postmean = getattr(lme_r_results, "ranef_mean" + bname)
            self.ranef_condvar = getattr(lme_r_results, "ranef_condvar" + bname)
            self.ranef_condvar = np.atleast_2d(self.ranef_condvar)

        # Load the data file
        cur_dir = Path(__file__).resolve().parent
        rdir = Path(cur_dir).joinpath("results")
        fname = Path(rdir).joinpath(f"lme{ds_ix:02d}.csv")
        with Path(fname).open(encoding="utf-8") as fid:
            rdr = csv.reader(fid)
            header = next(rdr)
            data = [[float(x) for x in line] for line in rdr]
        data = np.asarray(data)

        # Split into exog, endog, etc.
        self.endog = data[:, header.index("endog")]
        self.groups = data[:, header.index("groups")]
        ii = [i for i, x in enumerate(header) if x.startswith("exog_fe")]
        self.exog_fe = data[:, ii]
        ii = [i for i, x in enumerate(header) if x.startswith("exog_re")]
        self.exog_re = data[:, ii]


def loglike_function(model, profile_fe, has_fe):
    # Returns a function that evaluates the negative log-likelihood for
    # the given model.

    def f(x):
        params = MixedLMParams.from_packed(
            x, model.k_fe, model.k_re, model.use_sqrt, has_fe=has_fe
        )
        return -model.loglike(params, profile_fe=profile_fe)

    return f


class TestMixedLM:

    # Test analytic scores and Hessian using numeric differentiation
    @pytest.mark.slow
    @pytest.mark.high_memory
    @pytest.mark.parametrize("use_sqrt", [False, True])
    @pytest.mark.parametrize("reml", [False, True])
    @pytest.mark.parametrize("profile_fe", [False, True])
    def test_compare_numdiff(self, use_sqrt, reml, profile_fe):

        n_grp = 200
        grpsize = 5
        k_fe = 3
        k_re = 2

        rs = np.random.RandomState(3558)
        exog_fe = rs.normal(size=(n_grp * grpsize, k_fe))
        exog_re = rs.normal(size=(n_grp * grpsize, k_re))
        exog_re[:, 0] = 1
        exog_vc = rs.normal(size=(n_grp * grpsize, 3))
        slopes = rs.normal(size=(n_grp, k_re))
        slopes[:, -1] *= 2
        slopes = np.kron(slopes, np.ones((grpsize, 1)))
        slopes_vc = rs.normal(size=(n_grp, 3))
        slopes_vc = np.kron(slopes_vc, np.ones((grpsize, 1)))
        slopes_vc[:, -1] *= 2
        re_values = (slopes * exog_re).sum(1)
        vc_values = (slopes_vc * exog_vc).sum(1)
        err = rs.normal(size=n_grp * grpsize)
        endog = exog_fe.sum(1) + re_values + vc_values + err
        groups = np.kron(range(n_grp), np.ones(grpsize))

        vc = {"a": {}, "b": {}}
        for i in range(n_grp):
            ix = np.flatnonzero(groups == i)
            vc["a"][i] = exog_vc[ix, 0:2]
            vc["b"][i] = exog_vc[ix, 2:3]

        msg = "Using deprecated variance.*will raise in statsmodels 0.17.0"
        with pytest.warns(FutureWarning, match=msg):
            model = MixedLM(
                endog, exog_fe, groups, exog_re, exog_vc=vc, use_sqrt=use_sqrt
            )
        rslt = model.fit(reml=reml)

        loglike = loglike_function(model, profile_fe=profile_fe, has_fe=not profile_fe)

        try:
            # Test the score at several points.
            for _ in range(5):
                fe_params = rs.normal(size=k_fe)
                cov_re = rs.normal(size=(k_re, k_re))
                cov_re = np.dot(cov_re.T, cov_re)
                vcomp = rs.normal(size=2) ** 2
                params = MixedLMParams.from_components(
                    fe_params, cov_re=cov_re, vcomp=vcomp
                )
                params_vec = params.get_packed(has_fe=not profile_fe, use_sqrt=use_sqrt)

                # Check scores
                gr = -model.score(params, profile_fe=profile_fe)
                ngr = nd.approx_fprime(params_vec, loglike)
                assert_allclose(gr, ngr, rtol=1e-3)

            # Check Hessian matrices at the MLE (we do not have
            # the profile Hessian matrix and we do not care
            # about the Hessian for the square root
            # transformed parameter).
            if (profile_fe is False) and (use_sqrt is False):
                hess, sing = model.hessian(rslt.params_object)
                if sing:
                    pytest.fail("hessian should not be singular")
                hess *= -1
                params_vec = rslt.params_object.get_packed(use_sqrt=False, has_fe=True)
                loglike_h = loglike_function(model, profile_fe=False, has_fe=True)
                nhess = nd.approx_hess(params_vec, loglike_h)
                assert_allclose(hess, nhess, rtol=1e-3)
        except AssertionError:
            # See GH#5628; because this test fails unpredictably but only on
            #  OSX, we only xfail it there.
            if PLATFORM_OSX:
                pytest.xfail("fails on OSX due to unresolved numerical differences")
            else:
                raise

    def test_default_re(self):

        rs = np.random.RandomState(3235)
        exog = rs.normal(size=(300, 4))
        groups = np.kron(np.arange(100), [1, 1, 1])
        g_errors = np.kron(rs.normal(size=100), [1, 1, 1])
        endog = exog.sum(1) + g_errors + rs.normal(size=300)
        mdf1 = MixedLM(endog, exog, groups).fit()
        mdf2 = MixedLM(endog, exog, groups, np.ones(300)).fit()
        assert_almost_equal(mdf1.params, mdf2.params, decimal=8)

    def test_history(self):

        rs = np.random.RandomState(3235)
        exog = rs.normal(size=(300, 4))
        groups = np.kron(np.arange(100), [1, 1, 1])
        g_errors = np.kron(rs.normal(size=100), [1, 1, 1])
        endog = exog.sum(1) + g_errors + rs.normal(size=300)
        mod = MixedLM(endog, exog, groups)
        rslt = mod.fit(full_output=True)
        assert_equal(hasattr(rslt, "hist"), True)

    @pytest.mark.slow
    @pytest.mark.smoke
    def test_profile_inference(self):
        rs = np.random.RandomState(9814)
        k_fe = 2
        gsize = 3
        n_grp = 100
        exog = rs.normal(size=(n_grp * gsize, k_fe))
        exog_re = np.ones((n_grp * gsize, 1))
        groups = np.kron(np.arange(n_grp), np.ones(gsize))
        vca = rs.normal(size=n_grp * gsize)
        vcb = rs.normal(size=n_grp * gsize)
        errors = 0
        g_errors = np.kron(rs.normal(size=100), np.ones(gsize))
        errors += g_errors + exog_re[:, 0]
        rc = rs.normal(size=n_grp)
        errors += np.kron(rc, np.ones(gsize)) * vca
        rc = rs.normal(size=n_grp)
        errors += np.kron(rc, np.ones(gsize)) * vcb
        errors += rs.normal(size=n_grp * gsize)

        endog = exog.sum(1) + errors
        vc = {"a": {}, "b": {}}
        for k in range(n_grp):
            ii = np.flatnonzero(groups == k)
            vc["a"][k] = vca[ii][:, None]
            vc["b"][k] = vcb[ii][:, None]
        with pytest.warns(FutureWarning, match="Using deprecated variance"):
            rslt = MixedLM(
                endog, exog, groups=groups, exog_re=exog_re, exog_vc=vc
            ).fit()
        rslt.profile_re(0, vtype="re", dist_low=1, num_low=3, dist_high=1, num_high=3)
        rslt.profile_re(
            "b", vtype="vc", dist_low=0.5, num_low=3, dist_high=0.5, num_high=3
        )
        with pytest.raises(ValueError, match="vtype"):
            rslt.profile_re(0, vtype="not-a-vtype")

    def test_vcomp_1(self):
        # Fit the same model using constrained random effects and
        # variance components.

        rs = np.random.RandomState(4279)
        exog = rs.normal(size=(400, 1))
        exog_re = rs.normal(size=(400, 2))
        groups = np.kron(np.arange(100), np.ones(4))
        slopes = rs.normal(size=(100, 2))
        slopes[:, 1] *= 2
        slopes = np.kron(slopes, np.ones((4, 1))) * exog_re
        errors = slopes.sum(1) + rs.normal(size=400)
        endog = exog.sum(1) + errors

        free = MixedLMParams(1, 2, 0)
        free.fe_params = np.ones(1)
        free.cov_re = np.eye(2)
        free.vcomp = np.zeros(0)

        model1 = MixedLM(endog, exog, groups, exog_re=exog_re)
        result1 = model1.fit(free=free)

        exog_vc = {"a": {}, "b": {}}
        for _, group in enumerate(model1.group_labels):
            ix = model1.row_indices[group]
            exog_vc["a"][group] = exog_re[ix, 0:1]
            exog_vc["b"][group] = exog_re[ix, 1:2]
        with pytest.warns(FutureWarning, match="Using deprecated variance"):
            model2 = MixedLM(endog, exog, groups, exog_vc=exog_vc)
        result2 = model2.fit()
        result2.summary()

        assert_allclose(result1.fe_params, result2.fe_params, atol=1e-4)
        assert_allclose(np.diag(result1.cov_re), result2.vcomp, atol=1e-2, rtol=1e-4)
        assert_allclose(result1.bse[[0, 1, 3]], result2.bse, atol=1e-2, rtol=1e-2)

    def test_vcomp_2(self):
        # Simulated data comparison to R

        rs = np.random.RandomState(6241)
        n = 1600
        exog = rs.normal(size=(n, 2))
        groups = np.kron(np.arange(n / 16), np.ones(16))

        # Build up the random error vector
        errors = 0

        # The random effects
        exog_re = rs.normal(size=(n, 2))
        slopes = rs.normal(size=(n // 16, 2))
        slopes = np.kron(slopes, np.ones((16, 1))) * exog_re
        errors += slopes.sum(1)

        # First variance component
        subgroups1 = np.kron(np.arange(n / 4), np.ones(4))
        errors += np.kron(2 * rs.normal(size=n // 4), np.ones(4))

        # Second variance component
        subgroups2 = np.kron(np.arange(n / 2), np.ones(2))
        errors += np.kron(2 * rs.normal(size=n // 2), np.ones(2))

        # iid errors
        errors += rs.normal(size=n)

        endog = exog.sum(1) + errors

        df = pd.DataFrame(index=range(n))
        df["y"] = endog
        df["groups"] = groups
        df["x1"] = exog[:, 0]
        df["x2"] = exog[:, 1]
        df["z1"] = exog_re[:, 0]
        df["z2"] = exog_re[:, 1]
        df["v1"] = subgroups1
        df["v2"] = subgroups2

        # Equivalent model in R:
        # df.to_csv("tst.csv")
        # model = lmer(y ~ x1 + x2 + (0 + z1 + z2 | groups) + (1 | v1) + (1 |
        # v2), df)

        vcf = {"a": "0 + C(v1)", "b": "0 + C(v2)"}
        model1 = MixedLM.from_formula(
            "y ~ x1 + x2", groups=groups, re_formula="0+z1+z2", vc_formula=vcf, data=df
        )
        result1 = model1.fit()

        def times_two(x):
            return 2 * x

        model1_env = MixedLM.from_formula(
            "y ~ times_two(x1) + x2",
            groups=groups,
            re_formula="0+z1+z2",
            vc_formula=vcf,
            data=df,
        )
        result1_env = model1_env.fit()
        # Loose check that the evan env has worked
        assert "times_two(x1)" in result1_env.model.exog_names
        assert_allclose(
            result1.params["x1"], 2 * result1_env.params["times_two(x1)"], rtol=1e-3
        )

        # Compare to R
        assert_allclose(result1.fe_params, [0.16527, 0.99911, 0.96217], rtol=1e-4)
        assert_allclose(result1.cov_re, [[1.244, 0.146], [0.146, 1.371]], rtol=1e-3)
        assert_allclose(result1.vcomp, [4.024, 3.997], rtol=1e-3)
        assert_allclose(result1.bse.iloc[0:3], [0.12610, 0.03938, 0.03848], rtol=1e-3)

    def test_vcomp_3(self):
        # Test a model with vcomp but no other random effects, using formulas.

        rs = np.random.RandomState(4279)
        x1 = rs.normal(size=400)
        groups = np.kron(np.arange(100), np.ones(4))
        slopes = rs.normal(size=100)
        slopes = np.kron(slopes, np.ones(4)) * x1
        y = slopes + rs.normal(size=400)
        vc_fml = {"a": "0 + x1"}
        df = pd.DataFrame({"y": y, "x1": x1, "groups": groups})

        model = MixedLM.from_formula(
            "y ~ 1", groups="groups", vc_formula=vc_fml, data=df
        )
        result = model.fit()
        result.summary()

        assert_allclose(
            result.resid.iloc[0:4],
            np.r_[-1.180753, 0.279966, 0.578576, -0.667916],
            rtol=1e-3,
        )
        assert_allclose(
            result.fittedvalues.iloc[0:4],
            np.r_[-0.101549, 0.028613, -0.224621, -0.126295],
            rtol=1e-3,
        )

    def test_sparse(self):

        cur_dir = Path(__file__).resolve().parent
        rdir = Path(cur_dir).joinpath("results")
        fname = Path(rdir).joinpath("pastes.csv")

        # Dense
        data = pd.read_csv(fname)
        vcf = {"cask": "0 + cask"}
        model = MixedLM.from_formula(
            "strength ~ 1", groups="batch", re_formula="1", vc_formula=vcf, data=data
        )
        result = model.fit()

        # Sparse
        model2 = MixedLM.from_formula(
            "strength ~ 1",
            groups="batch",
            re_formula="1",
            vc_formula=vcf,
            use_sparse=True,
            data=data,
        )
        result2 = model2.fit()

        assert_allclose(result.params, result2.params)
        assert_allclose(result.bse, result2.bse)

    def test_dietox(self):
        # dietox data from geepack using random intercepts
        #
        # Fit in R using
        #
        # library(geepack)
        # rm = lmer(Weight ~ Time + (1 | Pig), data=dietox)
        # rm = lmer(Weight ~ Time + (1 | Pig), REML=FALSE, data=dietox)
        #
        # Comments below are R code used to extract the numbers used
        # for comparison.

        cur_dir = Path(__file__).resolve().parent
        rdir = Path(cur_dir).joinpath("results")
        fname = Path(rdir).joinpath("dietox.csv")

        # REML
        data = pd.read_csv(fname)
        model = MixedLM.from_formula("Weight ~ Time", groups="Pig", data=data)
        result = model.fit()

        # fixef(rm)
        assert_allclose(result.fe_params, np.r_[15.723523, 6.942505], rtol=1e-5)

        # sqrt(diag(vcov(rm)))
        assert_allclose(result.bse[0:2], np.r_[0.78805374, 0.03338727], rtol=1e-5)

        # attr(VarCorr(rm), "sc")^2
        assert_allclose(result.scale, 11.36692, rtol=1e-5)

        # VarCorr(rm)[[1]][[1]]
        assert_allclose(result.cov_re, 40.39395, rtol=1e-5)

        # logLik(rm)
        assert_allclose(model.loglike(result.params_object), -2404.775, rtol=1e-5)

        # ML
        data = pd.read_csv(fname)
        model = MixedLM.from_formula("Weight ~ Time", groups="Pig", data=data)
        result = model.fit(reml=False)

        # fixef(rm)
        assert_allclose(result.fe_params, np.r_[15.723517, 6.942506], rtol=1e-5)

        # sqrt(diag(vcov(rm)))
        assert_allclose(result.bse[0:2], np.r_[0.7829397, 0.0333661], rtol=1e-5)

        # attr(VarCorr(rm), "sc")^2
        assert_allclose(result.scale, 11.35251, rtol=1e-5)

        # VarCorr(rm)[[1]][[1]]
        assert_allclose(result.cov_re, 39.82097, rtol=1e-5)

        # logLik(rm)
        assert_allclose(result.llf, -2402.932, rtol=1e-5)

    def test_dietox_slopes(self):
        # dietox data from geepack using random intercepts
        #
        # Fit in R using
        #
        # library(geepack)
        # r = lmer(Weight ~ Time + (1 + Time | Pig), data=dietox)
        # r = lmer(Weight ~ Time + (1 + Time | Pig), REML=FALSE, data=dietox)
        #
        # Comments below are the R code used to extract the constants
        # for comparison.

        cur_dir = Path(__file__).resolve().parent
        rdir = Path(cur_dir).joinpath("results")
        fname = Path(rdir).joinpath("dietox.csv")

        # REML
        data = pd.read_csv(fname)
        model = MixedLM.from_formula(
            "Weight ~ Time", groups="Pig", re_formula="1 + Time", data=data
        )
        result = model.fit(method="cg")

        # fixef(r)
        assert_allclose(result.fe_params, np.r_[15.738650, 6.939014], rtol=1e-5)

        # sqrt(diag(vcov(r)))
        assert_allclose(result.bse[0:2], np.r_[0.5501253, 0.0798254], rtol=1e-3)

        # attr(VarCorr(r), "sc")^2
        assert_allclose(result.scale, 6.03745, rtol=1e-3)

        # as.numeric(VarCorr(r)[[1]])
        assert_allclose(
            result.cov_re.values.ravel(),
            np.r_[19.4934552, 0.2938323, 0.2938323, 0.4160620],
            rtol=1e-1,
        )

        # logLik(r)
        assert_allclose(model.loglike(result.params_object), -2217.047, rtol=1e-5)

        # ML
        data = pd.read_csv(fname)
        model = MixedLM.from_formula(
            "Weight ~ Time", groups="Pig", re_formula="1 + Time", data=data
        )
        result = model.fit(method="cg", reml=False)

        # fixef(r)
        assert_allclose(result.fe_params, np.r_[15.73863, 6.93902], rtol=1e-5)

        # sqrt(diag(vcov(r)))
        assert_allclose(result.bse[0:2], np.r_[0.54629282, 0.07926954], rtol=1e-3)

        # attr(VarCorr(r), "sc")^2
        assert_allclose(result.scale, 6.037441, rtol=1e-3)

        #  as.numeric(VarCorr(r)[[1]])
        assert_allclose(
            result.cov_re.values.ravel(),
            np.r_[19.190922, 0.293568, 0.293568, 0.409695],
            rtol=1e-2,
        )

        # logLik(r)
        assert_allclose(result.llf, -2215.753, rtol=1e-5)

    def test_pastes_vcomp(self):
        # pastes data from lme4
        #
        # Fit in R using:
        #
        # r = lmer(strength ~ (1|batch) + (1|batch:cask), data=data)
        # r = lmer(strength ~ (1|batch) + (1|batch:cask), data=data,
        #          reml=FALSE)

        cur_dir = Path(__file__).resolve().parent
        rdir = Path(cur_dir).joinpath("results")
        fname = Path(rdir).joinpath("pastes.csv")
        data = pd.read_csv(fname)
        vcf = {"cask": "0 + cask"}

        # REML
        model = MixedLM.from_formula(
            "strength ~ 1", groups="batch", re_formula="1", vc_formula=vcf, data=data
        )
        result = model.fit()

        # fixef(r)
        assert_allclose(result.fe_params.iloc[0], 60.0533, rtol=1e-3)

        # sqrt(diag(vcov(r)))
        assert_allclose(result.bse.iloc[0], 0.6769, rtol=1e-3)

        # VarCorr(r)$batch[[1]]
        assert_allclose(result.cov_re.iloc[0, 0], 1.657, rtol=1e-3)

        # attr(VarCorr(r), "sc")^2
        assert_allclose(result.scale, 0.678, rtol=1e-3)

        # logLik(r)
        assert_allclose(result.llf, -123.49, rtol=1e-1)

        # do not provide aic/bic with REML
        assert_equal(result.aic, np.nan)
        assert_equal(result.bic, np.nan)

        # resid(r)[1:5]
        resid = np.r_[0.17133538, -0.02866462, -1.08662875, 1.11337125, -0.12093607]
        assert_allclose(result.resid[0:5], resid, rtol=1e-3)

        # predict(r)[1:5]
        fit = np.r_[62.62866, 62.62866, 61.18663, 61.18663, 62.82094]
        assert_allclose(result.fittedvalues[0:5], fit, rtol=1e-4)

        # ML
        model = MixedLM.from_formula(
            "strength ~ 1", groups="batch", re_formula="1", vc_formula=vcf, data=data
        )
        result = model.fit(reml=False)

        # fixef(r)
        assert_allclose(result.fe_params.iloc[0], 60.0533, rtol=1e-3)

        # sqrt(diag(vcov(r)))
        assert_allclose(result.bse.iloc[0], 0.642, rtol=1e-3)

        # VarCorr(r)$batch[[1]]
        assert_allclose(result.cov_re.iloc[0, 0], 1.199, rtol=1e-3)

        # attr(VarCorr(r), "sc")^2
        assert_allclose(result.scale, 0.67799, rtol=1e-3)

        # logLik(r)
        assert_allclose(result.llf, -123.997, rtol=1e-1)

        # AIC(r)
        assert_allclose(result.aic, 255.9944, rtol=1e-3)

        # BIC(r)
        assert_allclose(result.bic, 264.3718, rtol=1e-3)

    @pytest.mark.slow
    def test_vcomp_formula(self):

        rs = np.random.RandomState(6241)
        n = 800
        exog = rs.normal(size=(n, 2))
        exog[:, 0] = 1
        ex_vc = []
        groups = np.kron(np.arange(n / 4), np.ones(4))
        errors = 0
        exog_re = rs.normal(size=(n, 2))
        slopes = rs.normal(size=(n // 4, 2))
        slopes = np.kron(slopes, np.ones((4, 1))) * exog_re
        errors += slopes.sum(1)
        ex_vc = rs.normal(size=(n, 4))
        slopes = rs.normal(size=(n // 4, 4))
        slopes[:, 2:] *= 2
        slopes = np.kron(slopes, np.ones((4, 1))) * ex_vc
        errors += slopes.sum(1)
        errors += rs.normal(size=n)
        endog = exog.sum(1) + errors

        exog_vc = {"a": {}, "b": {}}
        for _, group in enumerate(range(int(n / 4))):
            ix = np.flatnonzero(groups == group)
            exog_vc["a"][group] = ex_vc[ix, 0:2]
            exog_vc["b"][group] = ex_vc[ix, 2:]
        with pytest.warns(FutureWarning, match="Using deprecated variance"):
            model1 = MixedLM(endog, exog, groups, exog_re=exog_re, exog_vc=exog_vc)
        result1 = model1.fit()

        df = pd.DataFrame(exog[:, 1:], columns=["x1"])
        df["y"] = endog
        df["re1"] = exog_re[:, 0]
        df["re2"] = exog_re[:, 1]
        df["vc1"] = ex_vc[:, 0]
        df["vc2"] = ex_vc[:, 1]
        df["vc3"] = ex_vc[:, 2]
        df["vc4"] = ex_vc[:, 3]
        vc_formula = {"a": "0 + vc1 + vc2", "b": "0 + vc3 + vc4"}
        model2 = MixedLM.from_formula(
            "y ~ x1",
            groups=groups,
            re_formula="0 + re1 + re2",
            vc_formula=vc_formula,
            data=df,
        )
        result2 = model2.fit()

        assert_allclose(result1.fe_params, result2.fe_params, rtol=1e-8)
        assert_allclose(result1.cov_re, result2.cov_re, rtol=1e-8)
        assert_allclose(result1.vcomp, result2.vcomp, rtol=1e-8)
        assert_allclose(result1.params, result2.params, rtol=1e-8)
        assert_allclose(result1.bse, result2.bse, rtol=1e-8)

    def test_formulas(self):
        rs = np.random.RandomState(2410)
        exog = rs.normal(size=(300, 4))
        exog_re = rs.normal(size=300)
        groups = np.kron(np.arange(100), [1, 1, 1])
        g_errors = exog_re * np.kron(rs.normal(size=100), [1, 1, 1])
        endog = exog.sum(1) + g_errors + rs.normal(size=300)

        mod1 = MixedLM(endog, exog, groups, exog_re)
        # test the names
        assert_(mod1.data.xnames == ["x1", "x2", "x3", "x4"])
        assert_(mod1.data.exog_re_names == ["x_re1"])
        assert_(mod1.data.exog_re_names_full == ["x_re1 Var"])
        rslt1 = mod1.fit()

        # Fit with a formula, passing groups as the actual values.
        df = pd.DataFrame({"endog": endog})
        for k in range(exog.shape[1]):
            df[f"exog{k:d}"] = exog[:, k]
        df["exog_re"] = exog_re
        fml = "endog ~ 0 + exog0 + exog1 + exog2 + exog3"
        re_fml = "0 + exog_re"
        mod2 = MixedLM.from_formula(fml, df, re_formula=re_fml, groups=groups)

        assert_(mod2.data.xnames == ["exog0", "exog1", "exog2", "exog3"])
        assert_(mod2.data.exog_re_names == ["exog_re"])
        assert_(mod2.data.exog_re_names_full == ["exog_re Var"])

        rslt2 = mod2.fit()
        assert_almost_equal(rslt1.params, rslt2.params)

        # Fit with a formula, passing groups as the variable name.
        df["groups"] = groups
        mod3 = MixedLM.from_formula(fml, df, re_formula=re_fml, groups="groups")
        assert_(mod3.data.xnames == ["exog0", "exog1", "exog2", "exog3"])
        assert_(mod3.data.exog_re_names == ["exog_re"])
        assert_(mod3.data.exog_re_names_full == ["exog_re Var"])

        rslt3 = mod3.fit(start_params=rslt2.params)
        assert_allclose(rslt1.params, rslt3.params, rtol=1e-4)

        # Check default variance structure with non-formula model
        # creation, also use different exog_re that produces a zero
        # estimated variance parameter.
        exog_re = np.ones(len(endog), dtype=np.float64)
        mod4 = MixedLM(endog, exog, groups, exog_re)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            rslt4 = mod4.fit()
        from statsmodels.formula.api import mixedlm

        mod5 = mixedlm(fml, df, groups="groups")
        assert_(mod5.data.exog_re_names == ["groups"])
        assert_(mod5.data.exog_re_names_full == ["groups Var"])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            rslt5 = mod5.fit()
        assert_almost_equal(rslt4.params, rslt5.params)

    @pytest.mark.slow
    def test_regularized(self):

        rs = np.random.RandomState(3453)
        exog = rs.normal(size=(400, 5))
        groups = np.kron(np.arange(100), np.ones(4))
        expected_endog = exog[:, 0] - exog[:, 2]
        endog = (
            expected_endog
            + np.kron(rs.normal(size=100), np.ones(4))
            + rs.normal(size=400)
        )

        # L1 regularization
        md = MixedLM(endog, exog, groups)
        mdf1 = md.fit_regularized(alpha=1.0)
        mdf1.summary()

        # L1 regularization
        md = MixedLM(endog, exog, groups)
        mdf2 = md.fit_regularized(alpha=10 * np.ones(5))
        mdf2.summary()

        # L2 regularization
        pen = penalties.L2()
        mdf3 = md.fit_regularized(method=pen, alpha=0.0)
        mdf3.summary()

        # L2 regularization
        pen = penalties.L2()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            mdf4 = md.fit_regularized(method=pen, alpha=10.0)
        mdf4.summary()

        # Pseudo-Huber regularization
        pen = penalties.PseudoHuber(0.3)
        mdf5 = md.fit_regularized(method=pen, alpha=1.0)
        mdf5.summary()


@pytest.mark.parametrize("use_sqrt", [True, False])
@pytest.mark.parametrize("with_vc", [False, True])
def test_fit_regularized_variance_units(with_vc, use_sqrt):
    # fit_regularized used the variances in the units of the data where the
    # ones divided by scale are needed: the Hessian, so the standard errors,
    # was evaluated at the squared variances if use_sqrt, the log-likelihood
    # was wrong, and with variance components the scale was wrong and the
    # log-likelihood and summary failed.
    rng = np.random.default_rng(1418)
    groups = np.repeat(np.arange(30), 6)
    exog = rng.standard_normal((180, 2))
    sub = np.tile([0, 0, 0, 1, 1, 1], 30)
    endog = 2 + exog @ [1.0, 0.1] + 3 * np.repeat(rng.standard_normal(30), 6)
    endog += 2 * rng.standard_normal((30, 2))[groups, sub] + 3 * rng.standard_normal(180)
    data = pd.DataFrame({"y": endog, "x0": exog[:, 0], "x1": exog[:, 1]})
    data["g"], data["sub"] = groups, sub
    kwds = {"re_formula": "1", "use_sqrt": use_sqrt}
    if with_vc:
        kwds["vc_formula"] = {"sub": "0 + C(sub)"}
    model = MixedLM.from_formula("y ~ x0 + x1", data, groups="g", **kwds)
    res = model.fit()
    res0 = model.fit_regularized(alpha=0.0)
    assert_allclose(res0.params, res.params, rtol=1e-10)
    assert_allclose(res0.bse, res.bse, rtol=1e-8)
    assert_allclose(res0.bse_re, res.bse_re, rtol=1e-8)
    assert_allclose(res0.scale, res.scale, rtol=1e-12)
    assert_allclose(res0.llf, res.llf, rtol=1e-12)
    std_err = res0.summary().tables[1]["Std.Err."]
    assert std_err.tolist() == res.summary().tables[1]["Std.Err."].tolist()

    # the log-likelihood and the scale at the penalized fixed effects and the
    # variances of the unpenalized fit
    res1 = model.fit_regularized(alpha=5.0)
    fe_params = res1.fe_params.to_numpy()
    assert np.sum(fe_params == 0) == 1
    cov_re = res.cov_re_unscaled.to_numpy()
    vcomp = res.params_object.vcomp
    ll, scale = _dense_profile(model, fe_params, cov_re, vcomp, True)
    assert_allclose(res1.llf, ll, rtol=1e-12)
    assert_allclose(res1.scale, scale, rtol=1e-12)


@pytest.mark.parametrize("reml", [True, False])
def test_fit_regularized_results_attributes(reml):
    # The results of fit_regularized had no reml, freepat, use_sqrt or hist,
    # so aic and bic raised AttributeError 'reml' and profile_re raised
    # AttributeError 'freepat'.
    rng = np.random.default_rng(1418)
    groups = np.repeat(np.arange(30), 6)
    exog = rng.standard_normal((180, 3))
    endog = 2 + exog @ [1.0, 0.0, 0.05] + 3 * np.repeat(rng.standard_normal(30), 6)
    endog += 3 * rng.standard_normal(180)
    exog = np.column_stack([np.ones(180), exog])
    model = MixedLM(endog, exog, groups, use_sqrt=False)
    res = model.fit(reml=reml, full_output=True)
    res1 = model.fit_regularized(alpha=20.0, reml=reml, full_output=True)
    assert res1.reml is reml
    assert res1.use_sqrt is False
    assert res1.freepat is None
    assert len(res1.hist) == 1
    assert_allclose(res1.hist[0]["fopt"], res.hist[0]["fopt"], rtol=1e-12)

    fe_params = res1.fe_params
    n_zero = np.sum(fe_params == 0)
    assert n_zero == 3
    ll, _ = _dense_profile(model, fe_params, res.cov_re_unscaled, np.empty(0), reml)
    assert_allclose(res1.llf, ll, rtol=1e-12)
    if reml:
        assert np.isnan(res1.aic)
        assert np.isnan(res1.bic)
    else:
        # the nonzero fixed effect, the variance of the random intercept and
        # the scale
        assert_allclose(res1.aic, -2 * ll + 2 * 3, rtol=1e-12)
        assert_allclose(res1.bic, -2 * ll + np.log(180) * 3, rtol=1e-12)

    # profile_re profiles the unpenalized likelihood: its maximum, at the
    # variance of the unpenalized fit, is the log-likelihood of fit, not the
    # one at the penalized fixed effects
    likev = res1.profile_re(0, "re", num_low=1, dist_low=1, num_high=1, dist_high=1)
    assert_allclose(likev[1, 1], res.llf, rtol=1e-10)
    assert res.llf - res1.llf > 10
    assert np.all(likev[[0, 2], 1] < likev[1, 1])


def _dense_gls_moments(model, cov_re, scale):
    # X' V^{-1} X and X' V^{-1} y with V = scale * (I + Z cov_re Z') built
    # densely for each group
    xvx = np.zeros((model.k_fe, model.k_fe))
    xvy = np.zeros(model.k_fe)
    for group_ix, _ in enumerate(model.group_labels):
        zg = model.exog_re_li[group_ix]
        v = scale * (np.eye(zg.shape[0]) + zg @ cov_re @ zg.T)
        xg, yg = model.exog_li[group_ix], model.endog_li[group_ix]
        xvx += xg.T @ np.linalg.solve(v, xg)
        xvy += xg.T @ np.linalg.solve(v, yg)
    return xvx, xvy


@pytest.mark.parametrize("reml", [True, False])
@pytest.mark.parametrize("alpha", [0.0, 10.0, 1000.0])
def test_fe_pen_l2_closed_form(reml, alpha):
    # fit(fe_pen=...) and fit_regularized(method=<Penalty>) only added the
    # penalty to the profile log-likelihood, in which the fixed effects are
    # the unpenalized GLS estimates, so the fixed effects hardly changed. Now
    # they are the penalized GLS estimates with the variances of the
    # unpenalized fit, which for L2 is (X'V^{-1}X + 2 alpha W)^{-1} X'V^{-1}y.
    rng = np.random.default_rng(1418)
    groups = np.repeat(np.arange(30), 6)
    exog = np.column_stack([np.ones(180), rng.standard_normal((180, 2))])
    endog = exog @ [2, 1.0, 0.1] + 3 * np.repeat(rng.standard_normal(30), 6)
    endog += 3 * rng.standard_normal(180)
    model = MixedLM(endog, exog, groups)
    res = model.fit(reml=reml)
    weights = np.array([0.0, 1.0, 2.0])
    res1 = model.fit_regularized(
        method=penalties.L2(weights=weights), alpha=alpha, reml=reml
    )
    pen = penalties.L2(weights=weights)
    pen.alpha = alpha
    res2 = model.fit(fe_pen=pen, reml=reml)

    # the variances and the scale of the unpenalized fit
    cov_re = res1.cov_re_unscaled
    xvx, xvy = _dense_gls_moments(model, cov_re, res1.cov_re[0, 0] / cov_re[0, 0])
    expected = np.linalg.solve(xvx + 2 * alpha * np.diag(weights), xvy)
    assert_allclose(res1.fe_params, expected, rtol=1e-8)
    assert_allclose(res2.fe_params, expected, rtol=1e-8)
    if alpha == 1000.0:
        assert np.all(np.abs(expected[1:]) < 0.02 * np.abs(res.fe_params[1:]))
    # the variances are those of the unpenalized fit
    # rtol: two optimizer runs on the same data
    assert_allclose(res1.cov_re_unscaled, res.cov_re_unscaled, rtol=1e-5)
    assert res1.reml is reml
    assert res1.converged

    # llf is the log-likelihood without the penalty at the penalized fixed
    # effects, aic counts all parameters
    ll, scale = _dense_profile(model, expected, cov_re, np.empty(0), reml)
    assert_allclose(res1.llf, ll, rtol=1e-10)
    assert_allclose(res1.scale, scale, rtol=1e-10)
    if not reml:
        assert_allclose(res1.aic, -2 * ll + 2 * 5, rtol=1e-10)


def test_fe_pen_no_fixed_effects():
    # without fixed effects there is nothing to penalize, the results are
    # those of the unpenalized fit
    rng = np.random.default_rng(1418)
    groups = np.repeat(np.arange(30), 6)
    endog = 3 * np.repeat(rng.standard_normal(30), 6) + 3 * rng.standard_normal(180)
    model = MixedLM(endog, np.empty((180, 0)), groups)
    res = model.fit()
    res1 = model.fit(fe_pen=penalties.L2())
    assert res1.fe_params.shape == (0,)
    assert_allclose(res1.params, res.params, rtol=1e-12)
    assert_allclose(res1.llf, res.llf, rtol=1e-12)
    assert_allclose(res1.bse, res.bse, rtol=1e-8)


def test_fe_pen_not_converged():
    # without the optimization of the variances the fit has not converged
    rng = np.random.default_rng(1418)
    groups = np.repeat(np.arange(30), 6)
    exog = np.column_stack([np.ones(180), rng.standard_normal(180)])
    endog = exog @ [2, 1.0] + 3 * np.repeat(rng.standard_normal(30), 6)
    endog += 3 * rng.standard_normal(180)
    model = MixedLM(endog, exog, groups)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        res = model.fit(do_cg=False)
        res1 = model.fit(do_cg=False, fe_pen=penalties.L2())
    assert res.converged is False
    assert res1.converged is False
    assert_allclose(res1.cov_re_unscaled, res.cov_re_unscaled, rtol=1e-15)
    assert np.all(np.abs(res1.fe_params[1:]) < np.abs(res.fe_params[1:]))


def test_fe_pen_pseudo_huber_first_order_condition():
    # A penalty without a closed form: at the penalized fixed effects, the
    # gradient of the GLS criterion equals the one of the penalty.
    rng = np.random.default_rng(1418)
    groups = np.repeat(np.arange(30), 6)
    exog = np.column_stack([np.ones(180), rng.standard_normal((180, 2))])
    endog = exog @ [2, 1.0, 0.1] + 3 * np.repeat(rng.standard_normal(30), 6)
    endog += 3 * rng.standard_normal(180)
    model = MixedLM(endog, exog, groups)
    res = model.fit()
    pen = penalties.PseudoHuber(0.3)
    res1 = model.fit_regularized(method=pen, alpha=10.0)
    fe_params = res1.fe_params
    # the variances and the scale of the unpenalized fit
    cov_re = res1.cov_re_unscaled
    xvx, xvy = _dense_gls_moments(model, cov_re, res1.cov_re[0, 0] / cov_re[0, 0])
    gls_grad = xvy - xvx @ fe_params
    pen_grad = pen.deriv(fe_params)
    # atol: the optimizer stops when the gradient is below 1e-8 in absolute
    # value, not relative to its parts
    assert_allclose(gls_grad, pen_grad, rtol=1e-6, atol=1e-7)
    # the penalty is active
    assert np.all(np.abs(pen_grad) > 0.5)
    # rtol: two optimizer runs on the same data
    assert_allclose(res1.cov_re_unscaled, res.cov_re_unscaled, rtol=1e-5)


# ------------------------------------------------------------------


class TestMixedLMSummary:
    # Test various aspects of the MixedLM summary
    @classmethod
    def setup_class(cls):
        # Setup the model and estimate it.
        pid = np.repeat([0, 1], 5)
        x0 = np.repeat([1], 10)
        x1 = [1, 5, 7, 3, 5, 1, 2, 6, 9, 8]
        x2 = [6, 2, 1, 0, 1, 4, 3, 8, 2, 1]
        y = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]
        df = pd.DataFrame({"y": y, "pid": pid, "x0": x0, "x1": x1, "x2": x2})
        endog = df["y"].values
        exog = df[["x0", "x1", "x2"]].values
        groups = df["pid"].values
        cls.res = MixedLM(endog, exog, groups=groups).fit()

    def test_summary(self):
        # Test that the summary correctly includes all variables.
        summ = self.res.summary()
        desired = ["const", "x1", "x2", "Group Var"]
        # Second table is summary of params
        actual = summ.tables[1].index.values
        assert_equal(np.asarray(actual), desired)

    def test_summary_xname_fe(self):
        # Test that the `xname_fe` argument is reflected in the summary table.
        summ = self.res.summary(xname_fe=["Constant", "Age", "Weight"])
        desired = ["Constant", "Age", "Weight", "Group Var"]
        actual = summ.tables[1].index.values  # Second table is summary of params
        assert_equal(np.asarray(actual), desired)

    def test_summary_xname_re(self):
        # Test that the `xname_re` argument is reflected in the summary table.
        summ = self.res.summary(xname_re=["Random Effects"])
        desired = ["const", "x1", "x2", "Random Effects"]
        actual = summ.tables[1].index.values  # Second table is summary of params
        assert_equal(np.asarray(actual), desired)

    def test_summary_title(self):
        # Test that the `title` argument is reflected in the summary.
        title = "Custom MixedLM Summary"
        summ = self.res.summary(title=title)
        assert_equal(summ.title, title)

    def test_summary_yname(self):
        info = self.res.summary(yname="Weight").tables[0]
        assert "Weight" in info.to_numpy().ravel().tolist()
        info = self.res.summary().tables[0]
        assert "y" in info.to_numpy().ravel().tolist()

    @pytest.mark.parametrize("kwarg", ["xname_fe", "xname_re"])
    def test_summary_names_wrong_length(self, kwarg):
        length = 3 if kwarg == "xname_fe" else 1
        with pytest.raises(ValueError, match=f"{kwarg} should be a list of length"):
            self.res.summary(**{kwarg: ["a"] * (length + 1)})

    def test_summary_alpha(self):
        # the confidence intervals of the fixed effects are normal intervals
        summ = self.res.summary(alpha=0.1).tables[1]
        assert summ.columns[-2:].tolist() == ["[0.05", "0.95]"]
        q = 1.6448536269514722  # scipy.stats.norm.ppf(0.95)
        fe = np.asarray(self.res.fe_params)
        bse = np.asarray(self.res.bse_fe)
        lower = summ["[0.05"].iloc[:3].astype(float)
        upper = summ["0.95]"].iloc[:3].astype(float)
        # the table has 3 decimals
        assert_allclose(lower, fe - q * bse, rtol=0, atol=5e-4)
        assert_allclose(upper, fe + q * bse, rtol=0, atol=5e-4)


# ------------------------------------------------------------------


class TestMixedLMSummaryRegularized(TestMixedLMSummary):
    # Test various aspects of the MixedLM summary
    # after fitting model with fit_regularized function
    @classmethod
    def setup_class(cls):
        # Setup the model and estimate it.
        pid = np.repeat([0, 1], 5)
        x0 = np.repeat([1], 10)
        x1 = [1, 5, 7, 3, 5, 1, 2, 6, 9, 8]
        x2 = [6, 2, 1, 0, 1, 4, 3, 8, 2, 1]
        y = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]
        df = pd.DataFrame({"y": y, "pid": pid, "x0": x0, "x1": x1, "x2": x2})
        endog = df["y"].values
        exog = df[["x0", "x1", "x2"]].values
        groups = df["pid"].values
        cls.res = MixedLM(endog, exog, groups=groups).fit_regularized()
        cls.res_fit = MixedLM(endog, exog, groups=groups).fit()

    def test_bse_equal_fit(self):
        # Without a penalty (alpha=0) the standard errors are those of fit.
        # The Hessian was evaluated at the squared variance, and the variance
        # of the variance estimate was negative.
        assert_allclose(self.res.bse, self.res_fit.bse, rtol=1e-6)
        assert_allclose(self.res.bse_re, self.res_fit.bse_re, rtol=1e-6)
        assert_allclose(self.res.llf, self.res_fit.llf, rtol=1e-10)


# ------------------------------------------------------------------


# TODO: better name
def do1(reml, irf, ds_ix):

    # No need to check independent random effects when there is
    # only one of them.
    if irf and ds_ix < 6:
        return

    irfs = "irf" if irf else "drf"
    meth = "reml" if reml else "ml"

    rslt = R_Results(meth, irfs, ds_ix)

    # Fit the model
    md = MixedLM(rslt.endog, rslt.exog_fe, rslt.groups, rslt.exog_re)
    if not irf:  # Free random effects covariance
        if np.any(np.diag(rslt.cov_re_r) < 1e-5):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                mdf = md.fit(gtol=1e-7, reml=reml)
        else:
            mdf = md.fit(gtol=1e-7, reml=reml)

    else:  # Independent random effects
        k_fe = rslt.exog_fe.shape[1]
        k_re = rslt.exog_re.shape[1]
        free = MixedLMParams(k_fe, k_re, 0)
        free.fe_params = np.ones(k_fe)
        free.cov_re = np.eye(k_re)
        free.vcomp = np.array([])
        if np.any(np.diag(rslt.cov_re_r) < 1e-5):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                mdf = md.fit(reml=reml, gtol=1e-7, free=free)
        else:
            mdf = md.fit(reml=reml, gtol=1e-7, free=free)

    assert_almost_equal(mdf.fe_params, rslt.coef, decimal=4)
    assert_almost_equal(mdf.cov_re, rslt.cov_re_r, decimal=4)
    assert_almost_equal(mdf.scale, rslt.scale_r, decimal=4)

    k_fe = md.k_fe
    assert_almost_equal(rslt.vcov_r, mdf.cov_params()[0:k_fe, 0:k_fe], decimal=3)

    assert_almost_equal(mdf.llf, rslt.loglike[0], decimal=2)

    # Not supported in R except for independent random effects
    if not irf:
        assert_almost_equal(mdf.random_effects[0], rslt.ranef_postmean, decimal=3)
        assert_almost_equal(mdf.random_effects_cov[0], rslt.ranef_condvar, decimal=3)


# ------------------------------------------------------------------

# Run all the tests against R
cur_dir = Path(__file__).resolve().parent
rdir = Path(cur_dir).joinpath("results")
fnames = [p.name for p in rdir.iterdir()]
fnames = [x for x in fnames if x.startswith("lme") and x.endswith(".csv")]


# Copied from #3847
@pytest.mark.parametrize("fname", fnames)
@pytest.mark.parametrize("reml", [False, True])
@pytest.mark.parametrize("irf", [False, True])
def test_r(fname, reml, irf):
    ds_ix = int(fname[3:5])
    do1(reml, irf, ds_ix)


def _independent_re_ml_fit():
    rslt = R_Results("ml", "irf", 6)
    model = MixedLM(rslt.endog, rslt.exog_fe, rslt.groups, rslt.exog_re)
    free = MixedLMParams.from_components(fe_params=np.ones(1), cov_re=np.eye(2))
    return model, model.fit(reml=False, free=free)


def test_aic_bic_free_lme4():
    # Independent random effects, the covariance is fixed at 0 by `free`, so
    # it is not counted in the degrees of freedom. lme4 2.1.0:
    # d <- read.csv("lme06.csv")
    # m <- lmer(endog ~ 0 + exog_fe_0 + (0 + exog_re_0 | groups)
    #           + (0 + exog_re_1 | groups), d, REML = FALSE)
    # c(logLik(m), AIC(m), BIC(m)), attr(logLik(m), "df") is 4
    _, res = _independent_re_ml_fit()
    assert_allclose(res.llf, -382.658128917158, rtol=0, atol=1e-6)
    assert_allclose(res.aic, 773.316257834316, rtol=1e-8)
    assert_allclose(res.bic, 787.558984358378, rtol=1e-8)


def _free_fe_model():
    rng = np.random.default_rng(2900)
    n_groups, m = 20, 5
    groups = np.repeat(np.arange(n_groups), m)
    x = rng.standard_normal((100, 2))
    exog = np.column_stack([np.ones(100), x])
    endog = exog @ [1.0, 0.5, -0.3] + 0.8 * np.repeat(rng.standard_normal(n_groups), m)
    endog += rng.standard_normal(100)
    model = MixedLM(endog, exog, groups)
    free = MixedLMParams.from_components(
        fe_params=np.array([0.0, 1.0, 1.0]), cov_re=np.ones((1, 1))
    )
    start = MixedLMParams.from_components(
        fe_params=np.array([1.5, 0.0, 0.0]), cov_re=np.ones((1, 1))
    )
    return model, free, start


@pytest.mark.parametrize("reml", [False, True])
def test_free_fe_params_held_fixed(reml):
    # free.fe_params with zeros is documented to hold these fixed effects at
    # their starting values, but they were estimated by GLS like the others
    # (with a standard error of 0). They are held fixed, which is the model
    # with an offset. lme4 2.1.0, with the data of _free_fe_model:
    # m <- lmer(y ~ 0 + x1 + x2 + offset(rep(1.5, nrow(d))) + (1 | g), d,
    #           REML = reml, control = lmerControl(optimizer = "bobyqa",
    #           optCtrl = list(rhoend = 1e-10)))
    # fixef(m), VarCorr(m)$g[1], sigma(m)^2, logLik(m), sqrt(diag(vcov(m)))
    ref = {
        False: (
            [0.500924503584, -0.132999824956],
            [1.14043414449, 0.874481713883, -155.364156192],
            [0.0979933660911, 0.0922192330352],
        ),
        True: (
            [0.501123039284, -0.132766852065],
            [1.13911024387, 0.89637178023, -158.22636761],
            [0.0991911512173, 0.0933360070154],
        ),
    }[reml]
    model, free, start = _free_fe_model()
    res = model.fit(start_params=start, free=free, reml=reml)
    assert res.fe_params[0] == 1.5
    # the optimizers differ, the log-likelihood is flat near the optimum
    assert_allclose(res.fe_params[1:], ref[0], rtol=1e-5)
    assert_allclose([res.cov_re[0, 0], res.scale], ref[1][:2], rtol=1e-5)
    assert_allclose(res.llf, ref[1][2], rtol=1e-9)
    # the standard errors use the observed information, lme4 the expected
    assert_allclose(res.bse_fe[1:], ref[2], rtol=2e-3)
    assert res.bse_fe[0] == 0
    assert np.all(res.cov_params()[0] == 0)

    # constrained GLS at the estimated variances
    xvx, xvy = _dense_gls_moments(model, res.cov_re_unscaled, res.scale)
    xvy_offset = xvy - xvx[:, 0] * 1.5
    expected = np.linalg.solve(xvx[1:, 1:], xvy_offset[1:])
    assert_allclose(res.fe_params[1:], expected, rtol=1e-8)

    # two fixed effects, the variance of the random intercept and the scale
    if reml:
        assert np.isnan(res.aic)
    else:
        assert_allclose(res.aic, -2 * ref[1][2] + 2 * 4, rtol=1e-9)
        assert_allclose(res.bic, -2 * ref[1][2] + np.log(100) * 4, rtol=1e-9)
    # no z-statistic, p-value or confidence interval for the held effect,
    # and no warning for the division by its standard error
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        table = res.summary().tables[1]
    assert table.loc["const"].tolist() == ["1.500", "0.000", "", "", "", ""]


def test_free_fe_params_held_fixed_slope_vc():
    # a random slope and a variance component, the constrained GLS estimates
    # at the estimated variances with V built densely
    rng = np.random.default_rng(3121)
    n_groups, m = 25, 6
    groups = np.repeat(np.arange(n_groups), m)
    x = rng.standard_normal((150, 2))
    exog = np.column_stack([np.ones(150), x])
    exog_re = np.column_stack([np.ones(150), x[:, 0]])
    sub = np.tile([0, 0, 0, 1, 1, 1], n_groups)
    mats = [[np.eye(2)[sub[groups == g]] for g in range(n_groups)]]
    exog_vc = VCSpec(["sub"], [[["s0", "s1"]] * n_groups], mats)
    re = rng.standard_normal((n_groups, 2))[groups]
    endog = exog @ [1.0, 0.5, -0.3] + (exog_re * re).sum(1)
    endog += rng.standard_normal((n_groups, 2))[groups, sub] + rng.standard_normal(150)
    model = MixedLM(endog, exog, groups, exog_re=exog_re, exog_vc=exog_vc)
    free = MixedLMParams.from_components(
        fe_params=np.array([1.0, 0.0, 1.0]), cov_re=np.ones((2, 2)), vcomp=np.ones(1)
    )
    start = MixedLMParams.from_components(
        fe_params=np.array([0.0, 0.4, 0.0]), cov_re=np.eye(2), vcomp=np.ones(1)
    )
    res = model.fit(start_params=start, free=free, reml=False)
    fe_params = res.fe_params
    assert fe_params[1] == 0.4
    cov_re, vcomp = res.cov_re_unscaled, res.params_object.vcomp
    ll, scale = _dense_profile(model, fe_params, cov_re, vcomp, False)
    assert_allclose(res.llf, ll, rtol=1e-12)
    assert_allclose(res.scale, scale, rtol=1e-12)
    xvx, xvy = np.zeros((3, 3)), np.zeros(3)
    for group_ix in range(n_groups):
        zg = model.exog_re_li[group_ix]
        mat = model.exog_vc.mats[0][group_ix]
        v = np.eye(m) + zg @ cov_re @ zg.T + vcomp[0] * mat @ mat.T
        xg, yg = model.exog_li[group_ix], model.endog_li[group_ix]
        xvx += xg.T @ np.linalg.solve(v, xg)
        xvy += xg.T @ np.linalg.solve(v, yg - 0.4 * xg[:, 1])
    ix = [0, 2]
    expected = np.linalg.solve(xvx[np.ix_(ix, ix)], xvy[ix])
    assert_allclose(fe_params[ix], expected, rtol=1e-8)
    assert res.bse_fe[1] == 0
    assert np.all(res.bse_fe[ix] > 0)
    assert_allclose(res.aic, -2 * ll + 2 * 7, rtol=1e-12)


def test_free_fe_params_all_held_fixed():
    # all fixed effects held fixed, only the variances are estimated
    model, free, start = _free_fe_model()
    free.fe_params = np.zeros(3)
    start.fe_params = np.array([1.0, 0.5, -0.3])
    res = model.fit(start_params=start, free=free, reml=False)
    assert_allclose(res.fe_params, start.fe_params, rtol=1e-15)
    assert np.all(res.bse_fe == 0)
    ll, scale = _dense_profile(
        model, start.fe_params, res.cov_re_unscaled, np.empty(0), False
    )
    assert_allclose(res.llf, ll, rtol=1e-12)
    assert_allclose(res.scale, scale, rtol=1e-12)
    assert_allclose(res.aic, -2 * ll + 2 * 2, rtol=1e-12)


def test_free_fe_params_penalized():
    # fit_regularized does not change the fixed effects held fixed
    model, free, start = _free_fe_model()
    start.fe_params = np.array([1.5, 0.0, 0.0])
    res = model.fit(start_params=start, free=free, reml=False)
    res1 = model.fit_regularized(
        start_params=start, free=free, reml=False, alpha=np.array([0.0, 0.0, 60.0])
    )
    assert res1.fe_params[0] == 1.5
    assert res1.fe_params[2] == 0
    assert_allclose(res1.cov_re_unscaled, res.cov_re_unscaled, rtol=1e-12)
    xvx, xvy = _dense_gls_moments(model, res.cov_re_unscaled, res.scale)
    xvy_offset = xvy - xvx[:, 0] * 1.5
    assert_allclose(res1.fe_params[1], xvy_offset[1] / xvx[1, 1], rtol=1e-6)
    # held fixed: standard error 0, not counted; set to zero: no standard
    # error, not counted
    assert res1.bse_fe[0] == 0
    assert np.isnan(res1.bse_fe[2])
    assert_allclose(res1.aic, -2 * res1.llf + 2 * 3, rtol=1e-12)

    weights = np.array([1.0, 1.0, 0.0])
    pen = penalties.L2(weights=weights)
    pen.alpha = 50.0
    res2 = model.fit(start_params=start, free=free, reml=False, fe_pen=pen)
    assert res2.fe_params[0] == 1.5
    xvy_offset = xvy - xvx[:, 0] * 1.5
    expected = np.linalg.solve(
        xvx[1:, 1:] + 2 * 50.0 * np.diag(weights[1:]), xvy_offset[1:]
    )
    assert_allclose(res2.fe_params[1:], expected, rtol=1e-8)
    assert res2.bse_fe[0] == 0
    assert np.all(res2.cov_params()[0] == 0)
    assert_allclose(res2.aic, -2 * res2.llf + 2 * 4, rtol=1e-12)


# ------------------------------------------------------------------


def test_mixed_lm_wrapper():
    # a bit more complicated model to test
    rs = np.random.RandomState(2410)
    exog = rs.normal(size=(300, 4))
    exog_re = rs.normal(size=300)
    groups = np.kron(np.arange(100), [1, 1, 1])
    g_errors = exog_re * np.kron(rs.normal(size=100), [1, 1, 1])
    endog = exog.sum(1) + g_errors + rs.normal(size=300)

    # Fit with a formula, passing groups as the actual values.
    df = pd.DataFrame({"endog": endog})
    for k in range(exog.shape[1]):
        df[f"exog{k:d}"] = exog[:, k]
    df["exog_re"] = exog_re
    fml = "endog ~ 0 + exog0 + exog1 + exog2 + exog3"
    re_fml = "~ exog_re"
    mod2 = MixedLM.from_formula(fml, df, re_formula=re_fml, groups=groups)
    result = mod2.fit()
    result.summary()

    xnames = ["exog0", "exog1", "exog2", "exog3"]
    re_names = ["Group", "exog_re"]
    re_names_full = ["Group Var", "Group x exog_re Cov", "exog_re Var"]

    assert_(mod2.data.xnames == xnames)
    assert_(mod2.data.exog_re_names == re_names)
    assert_(mod2.data.exog_re_names_full == re_names_full)

    params = result.params
    assert_(params.index.tolist() == xnames + re_names_full)
    bse = result.bse
    assert_(bse.index.tolist() == xnames + re_names_full)
    tvalues = result.tvalues
    assert_(tvalues.index.tolist() == xnames + re_names_full)
    cov_params = result.cov_params()
    assert_(cov_params.index.tolist() == xnames + re_names_full)
    assert_(cov_params.columns.tolist() == xnames + re_names_full)
    fe = result.fe_params
    assert_(fe.index.tolist() == xnames)
    bse_fe = result.bse_fe
    assert_(bse_fe.index.tolist() == xnames)
    cov_re = result.cov_re
    assert_(cov_re.index.tolist() == re_names)
    assert_(cov_re.columns.tolist() == re_names)
    cov_re_u = result.cov_re_unscaled
    assert_(cov_re_u.index.tolist() == re_names)
    assert_(cov_re_u.columns.tolist() == re_names)
    bse_re = result.bse_re
    assert_(bse_re.index.tolist() == re_names_full)


def _array_like_data():
    rng = np.random.default_rng(825)
    n_groups, m = 12, 6
    groups = np.repeat(np.arange(n_groups), m)
    x = rng.standard_normal(n_groups * m)
    z = rng.standard_normal(n_groups * m)
    h = np.tile([0, 0, 0, 1, 1, 1], n_groups)
    y = x + rng.standard_normal(n_groups)[groups] * (1 + z)
    y += rng.standard_normal((n_groups, 2))[groups, h] + rng.standard_normal(len(x))
    return y, x, z, h, groups


@pytest.mark.parametrize(
    "form", ["list", "tuple", "1d_list", "series", "1d_series", "exog_re_list"]
)
def test_array_like_exog(form):
    # exog as a list or tuple or as a 1-d Series, and exog_re as a list, are
    # documented, but raised errors (a list exog_re was taken as names)
    y, x, z, _, groups = _array_like_data()
    exog = np.column_stack([np.ones_like(x), x])
    exog_re = np.column_stack([np.ones_like(z), z])
    one_column = form.startswith("1d")
    if one_column:
        exog, exog_re = x, z
    ref = MixedLM(y, exog, groups, exog_re=exog_re).fit()
    if form in ("list", "1d_list"):
        args = (y.tolist(), exog.tolist(), groups.tolist())
    elif form == "tuple":
        args = (tuple(y), tuple(map(tuple, exog)), tuple(groups))
    elif form in ("series", "1d_series"):
        exog = pd.DataFrame(exog) if form == "series" else pd.Series(exog, name="x")
        args = (pd.Series(y), exog, pd.Series(groups))
    else:
        args = (y, exog, groups)
    res = MixedLM(*args, exog_re=exog_re.tolist()).fit()
    assert_allclose(np.asarray(res.params), ref.params, rtol=1e-10)
    assert_allclose(np.asarray(res.bse), ref.bse, rtol=1e-8)
    assert res.model.k_fe == (1 if one_column else 2)
    assert len(res.model.data.param_names) == len(ref.params)


@pytest.mark.parametrize("form", ["list", "frame", "int", "dict_frame"])
def test_array_like_exog_vc(form):
    # The design matrices of the variance components are documented as
    # array_like, lists and DataFrames raised errors
    y, x, _, h, groups = _array_like_data()
    exog = np.column_stack([np.ones_like(x), x])
    mats = [np.column_stack([h[groups == g] == 0, h[groups == g] == 1]) for g in range(12)]
    mats = [mat.astype(float) for mat in mats]
    colnames = [["h0", "h1"]] * 12
    ref = MixedLM(y, exog, groups, exog_vc=VCSpec(["h"], [colnames], [mats])).fit()
    if form == "list":
        mats = [mat.tolist() for mat in mats]
    elif form == "frame":
        mats = [pd.DataFrame(mat, columns=["h0", "h1"]) for mat in mats]
    elif form == "int":
        mats = [mat.astype(int) for mat in mats]
    if form == "dict_frame":
        exog_vc = {"h": {g: pd.DataFrame(mats[g], columns=["h0", "h1"]) for g in range(12)}}
        with pytest.warns(FutureWarning, match="Using deprecated variance"):
            model = MixedLM(y, exog, groups, exog_vc=exog_vc)
    else:
        model = MixedLM(y, exog, groups, exog_vc=VCSpec(["h"], [colnames], [mats]))
    res = model.fit()
    assert_allclose(res.params, ref.params, rtol=1e-10)
    assert_allclose(res.bse, ref.bse, rtol=1e-8)
    assert_allclose(res.fittedvalues, ref.fittedvalues, rtol=1e-10)
    assert list(res.random_effects[0].index) == ["h[h0]", "h[h1]"]


def test_array_like_group_list_from_packed_t_test():
    y, x, _, _, groups = _array_like_data()
    model = MixedLM(y, np.column_stack([np.ones_like(x), x]), groups)
    expected = [y[groups == g] for g in range(12)]
    # positions, not labels, of a Series with another index were used
    index = np.arange(len(y))[::-1]
    for array in (y.tolist(), pd.Series(y, index=index)):
        out = model.group_list(array)
        for a, b in zip(out, expected, strict=True):
            assert_equal(a, b)
    exog = pd.DataFrame(model.exog, index=index)
    out = model.group_list(exog)
    for g in range(12):
        assert_equal(out[g], model.exog[groups == g])

    # a list of packed parameters, with variance components
    params = MixedLMParams.from_packed([1.0, 2.0, 0.5, 0.3], 1, 1, True, True)
    assert_allclose(params.fe_params, [1.0])
    assert_allclose(params.cov_re, [[4.0]])
    assert_allclose(params.vcomp, [0.25, 0.09])

    # a 1-d r_matrix and a list are a single restriction
    res = model.fit()
    expected = res.t_test(np.array([[0.0, 1.0]]), future_shape=True)
    for r_matrix in (np.array([0.0, 1.0]), [[0.0, 1.0]], [0, 1]):
        tt = res.t_test(r_matrix, future_shape=True)
        assert_allclose(tt.effect, expected.effect, rtol=1e-12)
        assert_allclose(tt.sd, expected.sd, rtol=1e-12)
        assert_allclose(tt.effect, [res.fe_params[1]], rtol=1e-12)


def _vc_noise_data():
    rng = np.random.default_rng(0)
    return pd.DataFrame(
        {
            "y": rng.normal(size=40),
            "g": np.repeat(np.arange(10), 4),
            "h": np.tile([0, 0, 1, 1], 10),
        }
    )


@pytest.mark.parametrize(
    "re_formula, names", [(None, ["h Var"]), ("1", ["g Var", "h Var"])]
)
def test_bse_re_names_formula(re_formula, names):
    model = MixedLM.from_formula(
        "y ~ 1",
        _vc_noise_data(),
        groups="g",
        re_formula=re_formula,
        vc_formula={"h": "0 + C(h)"},
    )
    assert model.fit().bse_re.index.tolist() == names


def test_bse_re_names_direct():
    df = _vc_noise_data()
    vc_mats = [np.kron(np.eye(2), np.ones((2, 1)))] * 10
    exog_vc = VCSpec(["h"], [[["h0", "h1"]] * 10], [vc_mats])
    model = MixedLM(
        df["y"],
        pd.DataFrame({"const": 1.0}, index=df.index),
        df["g"],
        exog_re=pd.Series(1.0, index=df.index, name="re"),
        exog_vc=exog_vc,
    )
    assert model.fit().bse_re.index.tolist() == ["re Var", "h Var"]


@pytest.mark.parametrize("kind", ["dict", "recarray"])
@pytest.mark.parametrize("case", ["re_formula", "vc_formula", "drop"])
def test_from_formula_data_not_frame(case, kind):
    # A dict or a structured array is documented, but re_formula="1",
    # vc_formula and missing="drop" used DataFrame methods
    rng = np.random.default_rng(1104)
    groups = np.repeat(np.arange(12), 6)
    h = np.tile([0, 0, 0, 1, 1, 1], 12)
    x = rng.standard_normal(72)
    y = x + rng.standard_normal(12)[groups] + rng.standard_normal((12, 2))[groups, h]
    y += rng.standard_normal(72)
    df = pd.DataFrame({"y": y, "x": x, "g": groups, "h": h})
    kwds = {"re_formula": "1"}
    if case == "vc_formula":
        kwds["vc_formula"] = {"h": "0 + C(h)"}
    elif case == "drop":
        df.loc[[3, 40], "x"] = np.nan
        kwds["missing"] = "drop"
    if kind == "dict":
        data = {col: df[col].to_numpy() for col in df.columns}
    else:
        data = df.to_records(index=False)
    model = MixedLM.from_formula("y ~ x", data, groups="g", **kwds)
    ref = MixedLM.from_formula("y ~ x", df, groups="g", **kwds)
    assert_equal(model.endog, ref.endog)
    assert_equal(model.exog, ref.exog)
    assert model.row_indices == ref.row_indices
    assert_allclose(model.fit().params, ref.fit().params, rtol=1e-10)


def _bse_re_labels_data():
    # 20 groups of 10 observations with a random intercept, a random slope
    # on x and two crossed variance components, h (5 levels) and k (2 levels)
    rng = np.random.default_rng(20261110)
    n_g, m = 20, 10
    g = np.repeat(np.arange(n_g), m)
    x = rng.normal(size=n_g * m)
    h = np.tile(np.arange(5), n_g * m // 5)
    k = np.tile(np.arange(2), n_g * m // 2)
    u0 = rng.normal(size=n_g)[g]
    u1 = 0.5 * rng.normal(size=n_g)[g]
    vh = 0.7 * rng.normal(size=(n_g, 5))[g, h]
    vk = 0.5 * rng.normal(size=(n_g, 2))[g, k]
    y = 1 + 0.5 * x + u0 + u1 * x + vh + vk + rng.normal(size=n_g * m)
    return pd.DataFrame({"y": y, "x": x, "g": g, "h": h, "k": k})


_VC_H = {"h": "0 + C(h)"}
_VC_HK = {"h": "0 + C(h)", "k": "0 + C(k)"}


@pytest.mark.parametrize(
    "re_formula, vc_formula, labels",
    [
        (None, None, ["g Var"]),
        ("1", None, ["g Var"]),
        ("~x", None, ["g Var", "g x x Cov", "x Var"]),
        (None, _VC_H, ["h Var"]),
        ("1", _VC_H, ["g Var", "h Var"]),
        ("~x", _VC_H, ["g Var", "g x x Cov", "x Var", "h Var"]),
        (None, _VC_HK, ["h Var", "k Var"]),
        ("1", _VC_HK, ["g Var", "h Var", "k Var"]),
        ("~x", _VC_HK, ["g Var", "g x x Cov", "x Var", "h Var", "k Var"]),
    ],
)
def test_bse_re_names_formula_orderings(re_formula, vc_formula, labels):
    # bse_re is labelled with the random effects covariance parameters
    # followed by the variance components, as params and summary are
    model = MixedLM.from_formula(
        "y ~ x",
        _bse_re_labels_data(),
        groups="g",
        re_formula=re_formula,
        vc_formula=vc_formula,
    )
    result = model.fit(method="bfgs")
    k_fe = model.k_fe
    bse_re = result.bse_re

    assert bse_re.index.tolist() == labels
    assert result.params.index[k_fe:].tolist() == labels
    assert result.summary().tables[1].index[k_fe:].tolist() == labels
    assert_allclose(bse_re.to_numpy(), result._results.bse_re)


def test_bse_re_default_random_intercept():
    df = _bse_re_labels_data()
    model = MixedLM(df["y"], df[["x"]], df["g"])
    result = model.fit(method="bfgs")
    bse_re = result.bse_re
    assert bse_re.index.tolist() == ["Group Var"]
    assert result.params.index[model.k_fe :].tolist() == ["Group Var"]
    assert result.summary().tables[1].index[-1] == "Group Var"
    assert_allclose(bse_re.to_numpy(), result._results.bse_re)


@pytest.mark.parametrize("with_exog_re", [True, False])
def test_bse_re_numpy_data(with_exog_re):
    # without names bse_re stays a plain ndarray
    df = _bse_re_labels_data()
    exog_re = df[["x"]].assign(c=1.0).to_numpy() if with_exog_re else None
    model = MixedLM(
        df["y"].to_numpy(),
        df[["x"]].to_numpy(),
        df["g"].to_numpy(),
        exog_re=exog_re,
    )
    result = model.fit(method="bfgs")
    bse_re = result.bse_re
    assert type(bse_re) is np.ndarray
    assert bse_re.shape == ((3,) if with_exog_re else (1,))
    assert_equal(bse_re, result._results.bse_re)


@pytest.mark.parametrize("reml", [True, False])
@pytest.mark.parametrize("unit", [1, 1000])
def test_bse_re_balanced_closed_form(reml, unit):
    # In a balanced one-way model the likelihood depends on the variances
    # through lam1 = scale + m * var and scale, whose estimates are
    # independent scaled chi-squares, which gives a closed form.  The
    # standard error of the variance is in the units of y squared.
    n_groups, m = 30, 6
    rng = np.random.default_rng(1234)
    groups = np.repeat(np.arange(n_groups), m)
    y = 2 + np.repeat(rng.normal(size=n_groups), m) + rng.normal(size=n_groups * m)
    y *= unit
    gmean = np.bincount(groups, y) / m
    msw = ((y - gmean[groups]) ** 2).sum() / (n_groups * (m - 1))
    df1 = n_groups - 1 if reml else n_groups
    lam1 = m * ((gmean - y.mean()) ** 2).sum() / df1
    se = np.sqrt(2 * lam1**2 / df1 + 2 * msw**2 / (n_groups * (m - 1))) / m

    result = MixedLM(y, np.ones((len(y), 1)), groups).fit(reml=reml)
    assert_allclose(result.cov_re[0, 0], (lam1 - msw) / m, rtol=1e-4)
    assert_allclose(result.bse_re, [se], rtol=1e-4)
    std_err = result.summary().tables[1]["Std.Err."].iloc[-1]
    assert std_err == f"{result.bse_re[0]:.3f}"


# nlme 3.1.164, results/mixedlm_bse_re.R: the delta method applied to the
# inverse numerical Hessian.  The last element is the standard error of scale.
_bse_re_nlme = {
    ("dietox", True): [6.93892, 0.572654],
    ("dietox", False): [6.79487, 0.571566],
    ("dietox_slope", True): [3.65815, 0.375361, 0.0769966, 0.318847],
    ("dietox_slope", False): [3.58228, 0.367594, 0.0754, 0.318846],
    ("pastes", True): [2.34932, 2.77545, 0.175059],
    ("pastes", False): [2.06273, 2.77539, 0.175059],
}


@pytest.mark.parametrize("case, reml", sorted(_bse_re_nlme))
def test_bse_re_nlme(case, reml):
    rdir = Path(__file__).resolve().parent.joinpath("results")
    if case == "pastes":
        data = pd.read_csv(rdir.joinpath("pastes.csv"))
        model = MixedLM.from_formula(
            "strength ~ 1",
            data,
            groups="batch",
            re_formula="1",
            vc_formula={"cask": "0 + cask"},
        )
    else:
        data = pd.read_csv(rdir.joinpath("dietox.csv"))
        re_formula = "1 + Time" if case == "dietox_slope" else "1"
        model = MixedLM.from_formula(
            "Weight ~ Time", data, groups="Pig", re_formula=re_formula
        )
    result = model.fit(reml=reml)
    assert_allclose(result.bse_re, _bse_re_nlme[case, reml][:-1], rtol=1e-3)
    std_err = result.summary().tables[1]["Std.Err."].iloc[model.k_fe :]
    assert std_err.tolist() == [f"{x:.3f}" for x in result.bse_re]


def _bse_re_units_data():
    rng = np.random.default_rng(8)
    n_groups, m = 40, 8
    group = np.repeat(np.arange(n_groups), m)
    sub = np.tile(np.arange(m) % 4, n_groups)
    sub2 = rng.integers(0, 3, size=n_groups * m)
    x = rng.normal(size=n_groups * m)
    y = (
        1
        + 0.5 * x
        + np.repeat(rng.normal(size=n_groups), m)
        + 0.7 * rng.normal(size=4)[sub]
        + 0.5 * rng.normal(size=3)[sub2]
        + rng.normal(size=n_groups * m)
    )
    return pd.DataFrame({"y": y, "x": x, "g": group, "sub": sub, "sub2": sub2})


@pytest.mark.parametrize("case", ["intercept_vc", "vc_only", "two_vc"])
def test_bse_re_units(case):
    # the standard errors of the variances are in the units of y squared and
    # the ones of the fixed effects in the units of y, also for variance
    # components without a random intercept and for two of them
    data = _bse_re_units_data()
    kwds = {"re_formula": "1", "vc_formula": {"sub": "0 + C(sub)"}}
    if case == "vc_only":
        kwds["re_formula"] = "0"
    elif case == "two_vc":
        kwds["vc_formula"] = {"sub": "0 + C(sub)", "sub2": "0 + C(sub2)"}

    out = []
    for unit in (1, 10):
        df = data.assign(y=unit * data["y"])
        model = MixedLM.from_formula("y ~ x", df, groups="g", **kwds)
        result = model.fit(reml=True)
        assert np.all(np.isfinite(result.bse_re))
        out.append((result.bse_re.to_numpy(), result.bse_fe.to_numpy()))
    assert_allclose(out[1][0], 100 * out[0][0], rtol=1e-3)
    assert_allclose(out[1][1], 10 * out[0][1], rtol=1e-3)


@pytest.mark.skipif(
    PYTHON_IMPL_WASM, reason="np.sqrt does not warn for a negative value on WASM"
)
def test_bse_re_negative_variance_warns():
    # a variance that is not positive gives a nan, with the warning of sqrt
    data = _bse_re_units_data()
    result = MixedLM.from_formula("y ~ x", data, groups="g").fit()
    result._results._cov_vparams = -np.eye(1)
    with pytest.warns(RuntimeWarning, match="invalid value"):
        bse_re = result.bse_re
    assert np.all(np.isnan(bse_re))


def test_random_effects():

    rs = np.random.RandomState(23429)

    # Default model (random effects only)
    ngrp = 100
    gsize = 10
    rsd = 2
    gsd = 3
    mn = gsd * rs.normal(size=ngrp)
    gmn = np.kron(mn, np.ones(gsize))
    y = gmn + rsd * rs.normal(size=ngrp * gsize)
    gr = np.kron(np.arange(ngrp), np.ones(gsize))
    x = np.ones(ngrp * gsize)
    model = MixedLM(y, x, groups=gr)
    result = model.fit()
    re = result.random_effects
    assert_(isinstance(re, dict))
    assert_(len(re) == ngrp)
    assert_(isinstance(re[0], pd.Series))
    assert_(len(re[0]) == 1)

    # Random intercept only, set explicitly
    model = MixedLM(y, x, exog_re=x, groups=gr)
    result = model.fit()
    re = result.random_effects
    assert_(isinstance(re, dict))
    assert_(len(re) == ngrp)
    assert_(isinstance(re[0], pd.Series))
    assert_(len(re[0]) == 1)

    # Random intercept and slope
    xr = rs.normal(size=(ngrp * gsize, 2))
    xr[:, 0] = 1
    qp = np.linspace(-1, 1, gsize)
    xr[:, 1] = np.kron(np.ones(ngrp), qp)
    model = MixedLM(y, x, exog_re=xr, groups=gr)
    result = model.fit()
    re = result.random_effects
    assert_(isinstance(re, dict))
    assert_(len(re) == ngrp)
    assert_(isinstance(re[0], pd.Series))
    assert_(len(re[0]) == 2)


def test_random_effects_boundary_fit():
    # GH 10239, code sample 2: lbfgs ends at a random intercept variance of
    # exactly 0, the random effects are 0 and the fitted values are those of
    # OLS. random_effects, fittedvalues and resid raised a ValueError.
    rng = np.random.default_rng(12345)
    n_subj, sd, c = 74, 28.0, 0.25
    z = rng.standard_normal((n_subj, 3))
    e = sd * (z - c * z.mean(axis=1, keepdims=True))
    rows = []
    for s in range(n_subj):
        g = s % 2
        for k, cond in enumerate(["c1", "c2", "c3"]):
            mu = 10 + 5 * g + (20 + 25 * g) * (k == 1) + 8 * g * (k == 2)
            rows.append(
                {"subj": s, "grp": "B" if g else "A", "cond": cond, "y": mu + e[s, k]}
            )
    df = pd.DataFrame(rows)
    ols = OLS.from_formula("y ~ grp * cond", df).fit()
    model = MixedLM.from_formula("y ~ grp * cond", df, groups="subj")
    with warnings.catch_warnings():
        # the MLE is on the boundary of the parameter space
        warnings.simplefilter("ignore")
        res = model.fit(reml=False, method="lbfgs")
    cov_re = res.cov_re.iloc[0, 0]
    assert cov_re < 1e-8
    assert_allclose(res.fittedvalues, ols.fittedvalues, rtol=1e-8)
    # the residuals are differences of numbers of about 50
    assert_allclose(res.resid, ols.resid, rtol=1e-6, atol=1e-6)
    # the conditional means and variances of the random intercepts are at
    # most about the variance of the random intercept
    ranef = np.array([res.random_effects[s].iloc[0] for s in range(n_subj)])
    assert_allclose(ranef, 0, atol=1e-6)
    ranef_cov = np.array([res.random_effects_cov[s].iloc[0, 0] for s in range(n_subj)])
    assert_allclose(ranef_cov, cov_re, rtol=1e-6, atol=1e-8)


def test_random_effects_sparse():
    # fittedvalues, resid, random_effects_cov and the simulation of
    # get_distribution failed for sparse variance components, they equal
    # those of the dense model
    cur_dir = Path(__file__).resolve().parent
    data = pd.read_csv(Path(cur_dir).joinpath("results", "pastes.csv"))
    kwds = {"groups": "batch", "re_formula": "1", "vc_formula": {"cask": "0 + cask"}}
    dense = MixedLM.from_formula("strength ~ 1", data, **kwds).fit()
    model = MixedLM.from_formula("strength ~ 1", data, use_sparse=True, **kwds)
    # at the same estimates, so that the comparison does not depend on where
    # the optimizer stops
    sp = model.fit(start_params=dense.params_object, do_cg=False)
    assert_allclose(sp.fittedvalues, dense.fittedvalues, rtol=1e-12)
    assert_allclose(sp.resid, dense.resid, rtol=1e-10, atol=1e-12)
    for group in dense.model.group_labels:
        assert_allclose(sp.random_effects[group], dense.random_effects[group], rtol=1e-10)
        assert_allclose(
            sp.random_effects_cov[group], dense.random_effects_cov[group], rtol=1e-10
        )
    # lme4: predict(r)[1:5] of test_pastes_vcomp
    fit = np.r_[62.62866, 62.62866, 61.18663, 61.18663, 62.82094]
    assert_allclose(sp.fittedvalues[:5], fit, rtol=1e-4)
    # the same draws give the same simulated values
    params = dense.params.to_numpy()
    y = dense.model.get_distribution(params, dense.scale, None).rvs(0, rng=1)
    y_sp = model.get_distribution(params, dense.scale, None).rvs(0, rng=1)
    assert_allclose(y_sp, y, rtol=1e-12)


@pytest.mark.slow
def test_handle_missing():

    rs = np.random.RandomState(23423)
    df = rs.normal(size=(100, 6))
    df = pd.DataFrame(df)
    df.columns = ["y", "g", "x1", "z1", "c1", "c2"]
    df["g"] = np.kron(np.arange(50), np.ones(2))
    re = rs.normal(size=(50, 4))
    re = np.kron(re, np.ones((2, 1)))
    df["y"] = re[:, 0] + re[:, 1] * df.z1 + re[:, 2] * df.c1
    df["y"] += re[:, 3] * df.c2 + rs.normal(size=100)
    df.loc[1, "y"] = np.nan
    df.loc[2, "g"] = np.nan
    df.loc[3, "x1"] = np.nan
    df.loc[4, "z1"] = np.nan
    df.loc[5, "c1"] = np.nan
    df.loc[6, "c2"] = np.nan

    fml = "y ~ x1"
    re_formula = "1 + z1"
    vc_formula = {"a": "0 + c1", "b": "0 + c2"}
    for include_re in False, True:
        for include_vc in False, True:
            kwargs = {}
            dx = df.copy()
            va = ["y", "g", "x1"]
            if include_re:
                kwargs["re_formula"] = re_formula
                va.append("z1")
            if include_vc:
                kwargs["vc_formula"] = vc_formula
                va.extend(["c1", "c2"])

            dx = dx[va].dropna()

            # Some of these models are severely misspecified with
            # small n, so produce convergence warnings.  Not relevant
            # to what we are checking here.
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")

                # Drop missing externally
                model1 = MixedLM.from_formula(fml, groups="g", data=dx, **kwargs)
                result1 = model1.fit()

                # MixeLM handles missing
                model2 = MixedLM.from_formula(
                    fml, groups="g", data=df, missing="drop", **kwargs
                )
                result2 = model2.fit()

                assert_allclose(result1.params, result2.params)
                assert_allclose(result1.bse, result2.bse)
                assert_equal(len(result1.fittedvalues), result1.nobs)


@pytest.mark.parametrize("groups_kind", ["name", "array"])
@pytest.mark.parametrize("subset_kind", ["bool_series", "bool_array", "labels"])
def test_from_formula_subset(subset_kind, groups_kind):
    # subset was ignored, the model used all rows of data
    rng = np.random.default_rng(1181)
    n = 120
    data = pd.DataFrame(
        {
            "y": rng.standard_normal(n),
            "x": rng.standard_normal(n),
            "z": rng.standard_normal(n),
            "g": np.repeat(np.arange(12), 10),
            "h": np.tile([0, 1], 60),
        },
        index=np.arange(n)[::-1] + 1000,
    )
    g, h = data["g"].to_numpy(), data["h"].to_numpy()
    data["y"] += rng.standard_normal(12)[g] + rng.standard_normal((12, 2))[g, h]
    data["y"] += 0.5 * data["x"]
    data.loc[data.index[5], "x"] = np.nan
    keep = (data["z"] > -0.5).to_numpy()
    subset = {
        "bool_series": pd.Series(keep, index=data.index),
        "bool_array": keep,
        "labels": data.index[keep].tolist(),
    }[subset_kind]
    groups = "g" if groups_kind == "name" else data["g"].to_numpy()
    kwds = {"re_formula": "1", "vc_formula": {"h": "0 + C(h)"}, "missing": "drop"}
    model = MixedLM.from_formula(
        "y ~ x", data, groups=groups, subset=subset, **kwds
    )
    ref = MixedLM.from_formula("y ~ x", data.loc[keep], groups="g", **kwds)
    assert model.nobs == ref.nobs
    # the row with the missing x is dropped if it is in the subset
    assert model.nobs == keep.sum() - int(keep[5])
    assert_equal(model.endog, ref.endog)
    assert_equal(model.exog, ref.exog)
    assert model.group_labels == ref.group_labels
    assert model.row_indices == ref.row_indices
    res, res_ref = model.fit(), ref.fit()
    assert_allclose(res.params, res_ref.params, rtol=1e-10)


def test_from_formula_missing_kwarg_forwarded():
    # GH: MixedLM.from_formula captured its own `missing` argument but
    # never forwarded it to Model.from_formula's **kwargs. That meant the
    # parent class's own default ("drop") was silently used regardless of
    # what the caller passed, which desynced the already-computed `groups`
    # array (built from the un-dropped data) from the row-dropped
    # exog/endog and crashed with a confusing, unrelated IndexError during
    # fit() instead of raising a clear error about the missing data.
    rs = np.random.RandomState(23423)
    n = 50
    df = pd.DataFrame(
        {
            "y": rs.normal(size=n),
            "x": rs.normal(size=n),
            "g": np.repeat(np.arange(10), 5),
        }
    )
    df.loc[0, "y"] = np.nan

    for kwargs in ({}, {"missing": "none"}, {"missing": "raise"}):
        with pytest.raises(Exception) as excinfo:
            MixedLM.from_formula("y ~ x", groups="g", data=df, **kwargs)
        # Before the fix this raised IndexError from misaligned groups vs.
        # exog/endog instead of a clear missing-data error.
        assert not isinstance(excinfo.value, IndexError)

    model = MixedLM.from_formula("y ~ x", groups="g", data=df, missing="drop")
    assert model.exog.shape[0] == n - 1
    assert model.endog.shape[0] == n - 1
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model.fit()


def test_init_from_formula_invalid_arguments():
    rng = np.random.default_rng(1104)
    df = pd.DataFrame(
        {"y": rng.normal(size=20), "x": rng.normal(size=20), "g": np.repeat([0, 1], 10)}
    )
    with pytest.raises(ValueError, match="argument cov_type not permitted"):
        MixedLM(df["y"], df[["x"]], df["g"], cov_type="HC0")
    with pytest.raises(TypeError, match="'groups' is a required keyword"):
        MixedLM.from_formula("y ~ x", df)


def _input_forms_data():
    rng = np.random.default_rng(7171)
    n_groups, m = 12, 5
    groups = np.repeat(np.arange(n_groups), m)
    x = rng.integers(0, 5, size=n_groups * m)
    z = rng.normal(size=n_groups * m)
    y = 1 + 0.5 * x + rng.normal(size=n_groups)[groups] * (1 + z)
    y += rng.normal(size=n_groups * m)
    return y, x, z, groups


_RE2_NAMES = ["const", "x1", "x_re1 Var", "x_re1 x x_re2 Cov", "x_re2 Var"]


@pytest.mark.parametrize(
    "form, names",
    [
        ("pandas", ["const", "x", "re0 Var", "re0 x z Cov", "z Var"]),
        ("int_exog", _RE2_NAMES),
        ("column_endog", _RE2_NAMES),
        ("str_groups", _RE2_NAMES),
        ("1d_exog_re", ["const", "x1", "x_re1 Var"]),
        ("series_exog_re", ["const", "x1", "z Var"]),
        ("frame_exog_re", ["const", "x1", "z Var"]),
    ],
)
def test_input_forms(form, names):
    # documented input forms that hold the same data give the same fit as
    # float ndarrays
    y, x, z, groups = _input_forms_data()
    exog = np.column_stack([np.ones_like(y), x])
    exog_re = z if form.endswith("exog_re") else np.column_stack([np.ones_like(y), z])
    ref = MixedLM(y, exog, groups, exog_re=exog_re).fit()
    index = pd.RangeIndex(len(y))
    args, kwds = (y, exog, groups), {"exog_re": exog_re}
    if form == "pandas":
        args = (
            pd.Series(y, index=index, name="y"),
            pd.DataFrame({"const": 1.0, "x": x}, index=index),
            pd.Series(groups, index=index, name="g"),
        )
        kwds["exog_re"] = pd.DataFrame({"re0": 1.0, "z": z}, index=index)
    elif form == "int_exog":
        args = (y, np.column_stack([np.ones_like(x), x]), groups)
    elif form == "column_endog":
        args = (y[:, None], exog, groups)
    elif form == "str_groups":
        args = (y, exog, np.array([f"g{k:02d}" for k in groups]))
    elif form == "series_exog_re":
        kwds["exog_re"] = pd.Series(z, index=index, name="z")
    elif form == "frame_exog_re":
        kwds["exog_re"] = pd.DataFrame({"z": z}, index=index)
    res = MixedLM(*args, **kwds).fit()
    assert_allclose(np.asarray(res.params), ref.params, rtol=1e-10)
    assert_allclose(np.asarray(res.bse), ref.bse, rtol=1e-8)
    assert res.model.data.param_names == names
    assert isinstance(res.params, pd.Series) is (form == "pandas")


@pytest.mark.parametrize("form", ["column", "frame", "frame_str", "series"])
def test_groups_column(form):
    # groups given as a column vector raised TypeError "unhashable", and the
    # groups of a DataFrame were its column names (LinAlgError for one
    # column). They are raveled as endog is.
    y, x, z, groups = _input_forms_data()
    exog = np.column_stack([np.ones_like(y), x])
    ref = MixedLM(y, exog, groups, exog_re=z).fit()
    if form == "column":
        groups2 = groups[:, None]
    elif form == "frame":
        groups2 = pd.DataFrame({"g": groups})
    elif form == "frame_str":
        groups2 = pd.DataFrame({"g": [f"g{k:02d}" for k in groups]})
    else:
        groups2 = pd.Series(groups, name="g")
    model = MixedLM(y, exog, groups2, exog_re=z)
    assert model.n_groups == len(np.unique(groups))
    res = model.fit()
    assert_allclose(res.params, ref.params, rtol=1e-10)
    assert_allclose(res.bse, ref.bse, rtol=1e-8)


@pytest.mark.parametrize("form", ["array", "frame", "3d"])
def test_groups_2d_raises(form):
    y, x, z, groups = _input_forms_data()
    exog = np.column_stack([np.ones_like(y), x])
    if form == "array":
        groups2 = np.column_stack([groups, groups])
    elif form == "frame":
        groups2 = pd.DataFrame({"g": groups, "h": groups})
    else:
        groups2 = groups[:, None, None]
    with pytest.raises(ValueError, match="groups must be 1-dimensional or a single"):
        MixedLM(y, exog, groups2)


@pytest.mark.parametrize("missing", ["none", "drop"])
def test_groups_tuples_deprecated(missing):
    y, x, z, groups = _input_forms_data()
    exog = np.column_stack([np.ones_like(y), x])
    if missing == "drop":
        y = y.copy()
        y[3] = np.nan
    ref = MixedLM(y, exog, groups, exog_re=z, missing=missing).fit()
    # one group per distinct pair
    tuples = [(int(g) % 3, f"s{g // 3}") for g in groups]
    with pytest.warns(FutureWarning, match="A list of tuples as groups") as rec:
        model = MixedLM(y, exog, tuples, exog_re=z, missing=missing)
    assert rec[0].filename == __file__
    assert model.n_groups == len(np.unique(groups))
    res = model.fit()
    assert_allclose(res.params, ref.params, rtol=1e-6)
    assert_allclose(res.bse, ref.bse, rtol=1e-4)
    assert set(res.random_effects) == set(tuples)


@pytest.mark.parametrize("missing_value", [None, np.nan])
def test_groups_tuples_with_missing_raise(missing_value):
    y, x, z, groups = _input_forms_data()
    exog = np.column_stack([np.ones_like(y), x])
    tuples = [(g, missing_value) for g in groups]
    with pytest.raises(ValueError, match="groups must be 1-dimensional or a single"):
        MixedLM(y, exog, tuples)


@pytest.mark.parametrize("n_groups", [40, 1, 100])
@pytest.mark.parametrize("missing", ["none", "drop"])
def test_groups_length_raises(n_groups, missing):
    # groups with fewer entries than observations were accepted and the
    # observations without a group were dropped silently, longer groups
    # raised an IndexError
    y, x, z, groups = _input_forms_data()
    nobs = len(y)
    exog = np.column_stack([np.ones_like(y), x])
    groups2 = np.resize(groups, n_groups)
    message = f"groups is required to have shape \\({nobs},\\)"
    with pytest.raises(ValueError, match=message):
        MixedLM(y, exog, groups2, missing=missing)
    df = pd.DataFrame({"y": y, "x": x, "g": groups})
    with pytest.raises(ValueError, match=message):
        MixedLM.from_formula("y ~ x", df, groups=groups2, missing=missing)
    if n_groups < nobs:
        # missing rows in endog do not make a shorter groups valid
        y2 = y.copy()
        y2[3] = np.nan
        with pytest.raises(ValueError, match=message):
            MixedLM(y2, exog, groups2, missing="drop")


@pytest.mark.parametrize("vc_formula", [None, {"vc": "0 + C(h)"}])
def test_groups_formula_name_in_list(vc_formula):
    # groups=["g"] is one entry, not the column g
    y, x, z, groups = _input_forms_data()
    df = pd.DataFrame({"y": y, "x": x, "g": groups, "h": groups % 2})
    with pytest.raises(ValueError, match="groups is required to have shape"):
        MixedLM.from_formula("y ~ x", df, groups=["g"], vc_formula=vc_formula)


@pytest.mark.parametrize("form", ["name", "array", "series"])
def test_groups_formula_forms(form):
    # a groups of the right length with missing="drop" still works
    y, x, z, groups = _input_forms_data()
    y[3] = np.nan
    df = pd.DataFrame({"y": y, "x": x, "g": groups})
    exog = np.column_stack([np.ones_like(y), x])
    ref = MixedLM(y, exog, groups, missing="drop").fit()
    kwargs = {"name": "g", "array": groups, "series": df["g"]}
    res = MixedLM.from_formula("y ~ x", df, groups=kwargs[form], missing="drop").fit()
    assert res.model.nobs == len(y) - 1
    assert_allclose(np.asarray(res.fe_params), ref.fe_params, rtol=1e-8)


def test_missing_raise():
    from statsmodels.tools.sm_exceptions import MissingDataError

    y, x, z, groups = _input_forms_data()
    y[3] = np.nan
    exog = np.column_stack([np.ones_like(y), x])
    with pytest.raises(MissingDataError):
        MixedLM(y, exog, groups, missing="raise")
    df = pd.DataFrame({"y": y, "x": x, "g": groups})
    # with formulas "none" also raises, the error comes from patsy or formulaic
    for missing in ("none", "raise"):
        with pytest.raises(Exception, match=r"missing values|null values"):
            MixedLM.from_formula("y ~ x", df, groups="g", missing=missing)


def test_summary_col():
    from statsmodels.iolib.summary2 import summary_col

    ids = [1, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3]
    x = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15]
    # hard coded simulated y
    # ids = np.asarray(ids)
    # rs = np.random.RandomState(123987)
    # y = x + np.array([-1, 0, 1])[ids - 1] + 2 * rs.randn(len(y))
    y = np.array(
        [
            1.727,
            -1.037,
            2.904,
            3.569,
            4.629,
            5.736,
            6.747,
            7.020,
            5.624,
            10.155,
            10.400,
            17.164,
            17.276,
            14.988,
            14.453,
        ]
    )
    d = {"Y": y, "X": x, "IDS": ids}
    d = pd.DataFrame(d)

    # provide start_params to speed up convergence
    sp1 = np.array([-1.26722599, 1.1617587, 0.19547518])
    mod1 = MixedLM.from_formula("Y ~ X", d, groups=d["IDS"])
    results1 = mod1.fit(start_params=sp1)
    sp2 = np.array([3.48416861, 0.55287862, 1.38537901])
    mod2 = MixedLM.from_formula("X ~ Y", d, groups=d["IDS"])
    results2 = mod2.fit(start_params=sp2)

    out = summary_col(
        [results1, results2],
        stars=True,
        regressor_order=["Group Var", "Intercept", "X", "Y"],
    )
    s = (
        "\n=============================\n              Y         X    \n"
        "-----------------------------\nGroup Var 0.1955    1.3854   \n"
        "          (0.6032)  (2.7377) \nIntercept -1.2672   3.4842*  \n"
        "          (1.6546)  (1.8882) \nX         1.1618***          \n"
        "          (0.1959)           \nY                   0.5529***\n"
        "                    (0.2080) \n=============================\n"
        "Standard errors in\nparentheses.\n* p<.1, ** p<.05, ***p<.01"
    )
    assert_equal(str(out), s)


@pytest.mark.slow
@pytest.mark.high_memory
def test_random_effects_getters():
    # Simulation-based test to make sure that the BLUPs and actual
    # random effects line up.

    rs = np.random.RandomState(34234)
    ng = 500  # number of groups
    m = 10  # group size

    y, x, z, v0, v1, g, b, c0, c1 = [], [], [], [], [], [], [], [], []

    for i in range(ng):

        # Fixed effects
        xx = rs.normal(size=(m, 2))
        yy = xx[:, 0] + 0.5 * rs.normal(size=m)

        # Random effects (re_formula)
        zz = rs.normal(size=(m, 2))
        bb = rs.normal(size=2)
        bb[0] *= 3
        bb[1] *= 1
        yy += np.dot(zz, bb).flat
        b.append(bb)

        # First variance component
        vv0 = np.kron(np.r_[0, 1], np.ones(m // 2)).astype(int)
        cc0 = rs.normal(size=2)
        yy += cc0[vv0]
        v0.append(vv0)
        c0.append(cc0)

        # Second variance component
        vv1 = np.kron(np.ones(m // 2), np.r_[0, 1]).astype(int)
        cc1 = rs.normal(size=2)
        yy += cc1[vv1]
        v1.append(vv1)
        c1.append(cc1)

        y.append(yy)
        x.append(xx)
        z.append(zz)
        g.append([f"g{i:d}"] * m)

    y = np.concatenate(y)
    x = np.concatenate(x)
    z = np.concatenate(z)
    v0 = np.concatenate(v0)
    v1 = np.concatenate(v1)
    g = np.concatenate(g)
    df = pd.DataFrame(
        {
            "y": y,
            "x0": x[:, 0],
            "x1": x[:, 1],
            "z0": z[:, 0],
            "z1": z[:, 1],
            "v0": v0,
            "v1": v1,
            "g": g,
        }
    )

    b = np.asarray(b)
    c0 = np.asarray(c0)
    c1 = np.asarray(c1)
    cc = np.concatenate((c0, c1), axis=1)

    model = MixedLM.from_formula(
        "y ~ x0 + x1",
        re_formula="~0 + z0 + z1",
        vc_formula={"v0": "~0+C(v0)", "v1": "0+C(v1)"},
        groups="g",
        data=df,
    )
    result = model.fit()

    ref = result.random_effects
    b0 = [ref[f"g{k:d}"][0:2] for k in range(ng)]
    b0 = np.asarray(b0)
    assert np.corrcoef(b0[:, 0], b[:, 0])[0, 1] > 0.8
    assert np.corrcoef(b0[:, 1], b[:, 1])[0, 1] > 0.8

    cf0 = [ref[f"g{k:d}"][2:6] for k in range(ng)]
    cf0 = np.asarray(cf0)
    for k in range(4):
        assert np.corrcoef(cf0[:, k], cc[:, k])[0, 1] > 0.8

    # Smoke test for predictive covariances
    refc = result.random_effects_cov
    for g in refc.keys():
        p = ref[g].size
        assert refc[g].shape == (p, p)


@pytest.mark.parametrize("use_sqrt", [True, False])
def test_mixedlm_params_from_components_vcomp_only(use_sqrt):
    # without cov_re or cov_re_sqrt there are no random effects besides the
    # variance components, which are packed as their square roots if use_sqrt
    fe_params = np.array([1.0, -2.0])
    vcomp = np.array([4.0, 0.25])
    params = MixedLMParams.from_components(fe_params=fe_params, vcomp=vcomp)
    assert (params.k_fe, params.k_re, params.k_vc) == (2, 0, 2)
    assert params.cov_re.shape == (0, 0)
    expected = np.sqrt(vcomp) if use_sqrt else vcomp
    packed = params.get_packed(use_sqrt=use_sqrt, has_fe=True)
    assert_allclose(packed, np.r_[fe_params, expected], rtol=1e-15)
    assert_allclose(params.get_packed(use_sqrt=use_sqrt), expected, rtol=1e-15)


def test_mixedlm_params_from_components_cov_re_sqrt():
    # cov_re_sqrt is the lower triangular Cholesky factor of cov_re
    cov_re_sqrt = np.array([[2.0, 0.0], [1.0, 3.0]])
    params = MixedLMParams.from_components(cov_re_sqrt=cov_re_sqrt)
    assert_allclose(params.cov_re, [[4.0, 2.0], [2.0, 10.0]], rtol=1e-15)
    # packing with use_sqrt gives the factor back (its diagonal is positive),
    # without use_sqrt the lower triangle of cov_re
    assert_allclose(params.get_packed(use_sqrt=True), [2.0, 1.0, 3.0], rtol=1e-14)
    assert_allclose(params.get_packed(use_sqrt=False), [4.0, 2.0, 10.0], rtol=1e-15)


@pytest.fixture(params=["raises", "nan"])
def cholesky_not_pd(request, monkeypatch):
    # np.linalg.cholesky raises a LinAlgError for a matrix that is not positive
    # definite. Pyodide has no floating point exception flags, so there it
    # returns an array of NaN, which "nan" imitates.
    if request.param == "nan":
        cholesky = np.linalg.cholesky

        def cholesky_nan(a):
            try:
                return cholesky(a)
            except np.linalg.LinAlgError:
                return np.full(np.shape(a), np.nan)

        monkeypatch.setattr(np.linalg, "cholesky", cholesky_nan)


def test_mixedlm_params_get_packed_not_positive_definite(cholesky_not_pd):
    # the Cholesky factor of [[1, 2], [2, 4.5]] is [[1, 0], [2, sqrt(0.5)]]
    params = MixedLMParams.from_components(cov_re=np.array([[1.0, 2.0], [2.0, 4.5]]))
    expected = [1.0, 2.0, np.sqrt(0.5)]
    assert_allclose(params.get_packed(use_sqrt=True), expected, rtol=1e-14)
    # [[1, 2], [2, 1]] has no Cholesky factor (an eigenvalue is -1), so the
    # square roots of its diagonal are packed, as documented in MixedLM.score
    params.cov_re = np.array([[1.0, 2.0], [2.0, 1.0]])
    assert_allclose(params.get_packed(use_sqrt=True), [1.0, 0.0, 1.0], rtol=1e-15)


def check_smw_solver(p, q, r, s):
    # Helper to check that _smw_solver results do in fact solve the desired
    # SMW equation
    rs = np.random.RandomState(38213821)
    d = q - r

    A = rs.normal(size=(p, q))
    AtA = np.dot(A.T, A)

    B = np.zeros((q, q))
    B[0:r, 0:r] = rs.normal(size=(r, r))
    di = rs.uniform(size=d)
    B[r:q, r:q] = np.diag(1 / di)
    Qi = np.linalg.inv(B[0:r, 0:r])
    s = 0.5

    x = rs.normal(size=p)
    y2 = np.linalg.solve(s * np.eye(p, p) + np.dot(A, np.dot(B, A.T)), x)

    f = _smw_solver(s, A, AtA, Qi, di)
    y1 = f(x)
    assert_allclose(y1, y2)

    A_sp = sparse.csr_array(A)
    AtA_sp = sparse.csr_array(AtA)

    f = _smw_solver(s, A_sp, AtA_sp, Qi, di)
    y1 = f(x)
    assert_allclose(y1, y2)


class TestSMWSolver:

    @pytest.mark.parametrize("p", [5, 10])
    @pytest.mark.parametrize("q", [4, 8])
    @pytest.mark.parametrize("r", [2, 3])
    @pytest.mark.parametrize("s", [0, 0.5])
    def test_smw_solver(self, p, q, r, s):
        check_smw_solver(p, q, r, s)


def check_smw_logdet(p, q, r, s):
    # Helper to check that _smw_logdet results match non-optimized equivalent
    d = q - r
    rs = np.random.RandomState(98631)
    A = rs.normal(size=(p, q))
    AtA = np.dot(A.T, A)

    B = np.zeros((q, q))
    c = rs.normal(size=(r, r))
    B[0:r, 0:r] = np.dot(c.T, c)
    di = rs.uniform(size=d)
    B[r:q, r:q] = np.diag(1 / di)
    Qi = np.linalg.inv(B[0:r, 0:r])
    s = 0.5

    _, d2 = np.linalg.slogdet(s * np.eye(p, p) + np.dot(A, np.dot(B, A.T)))

    _, bd = np.linalg.slogdet(B)
    d1 = _smw_logdet(s, A, AtA, Qi, di, bd)
    # GH 5642, OSX OpenBlas tolerance increase
    rtol = 1e-6 if PLATFORM_OSX else 1e-7
    assert_allclose(d1, d2, rtol=rtol)


class TestSMWLogdet:
    @pytest.mark.parametrize("p", [5, 10])
    @pytest.mark.parametrize("q", [4, 8])
    @pytest.mark.parametrize("r", [2, 3])
    @pytest.mark.parametrize("s", [0, 0.5])
    def test_smw_logdet(self, p, q, r, s):
        check_smw_logdet(p, q, r, s)


def test_singular():
    # Issue #7051

    rs = np.random.RandomState(3423)
    n = 100

    data = rs.randn(n, 2)
    df = pd.DataFrame(data, columns=["Y", "X"])
    df["class"] = pd.Series([i % 3 for i in df.index], index=df.index)

    md = MixedLM.from_formula("Y ~ X", df, groups=df["class"])
    # The optimum is in the interior, next to the boundary
    with pytest.warns(ConvergenceWarning, match="The MLE may be on the boundary"):
        mdf = md.fit()
    assert mdf.converged
    assert mdf.cov_re.iloc[0, 0] > 0
    # lme4 2.0.6 and 2.1.0, d is the data of this test with class as factor:
    # m <- lmer(Y ~ X + (1 | class), d); as.numeric(logLik(m))
    # gives -150.739393981162 and a variance of 5.69143e-4 (not singular). The
    # likelihood is flat near the boundary, so the variance is not compared.
    assert_allclose(mdf.llf, -150.739393981162, rtol=0, atol=1e-5)
    mdf.summary()


def _dense_gls(model, cov_re):
    # Reference GLS fit: build V = I + Z cov_re Z' densely and solve
    # directly, without any eigendecomposition tricks.
    n = int(model.nobs)
    vdense = np.eye(n)
    row = 0
    for zg in model.exog_re_li:
        ng = zg.shape[0]
        vdense[row:row + ng, row:row + ng] += zg @ cov_re @ zg.T
        row += ng
    vinv = np.linalg.inv(vdense)
    exog, endog = model.exog, model.endog
    return np.linalg.solve(exog.T @ vinv @ exog, exog.T @ vinv @ endog)


def test_get_fe_params_singular_cov_re_matches_ols():
    # GH 10239: as cov_re -> 0, the fixed effects should approach OLS.
    # They used to jump to a within-group fit that zeroed the
    # between-group coefficient.
    rng = np.random.default_rng(0)
    n_groups, n_per_group = 30, 3
    n = n_groups * n_per_group
    groups = np.repeat(np.arange(n_groups), n_per_group)
    between = np.where(groups % 2 == 0, 0.0, 1.0)  # constant within each group
    within = np.tile(np.arange(n_per_group, dtype=float), n_groups)
    exog = np.column_stack([np.ones(n), between, within])
    endog = (10.0 + 5.0 * between + 2.0 * within
             + rng.standard_normal(n))

    model = MixedLM(endog, exog, groups)
    ols_params = OLS(endog, exog).fit().params

    for v in [1e-9, 1e-10, 9.9e-11, 1e-12, 0.0]:
        fe_params, singular = model.get_fe_params(np.array([[v]]), np.array([]))
        assert_allclose(fe_params, ols_params, atol=1e-8)
        assert singular == (v < 1e-10)


def test_get_fe_params_partial_singular_cov_re():
    # GH 10239: the bug also occurs when only one of two eigendirections
    # of cov_re collapses.
    rng = np.random.default_rng(1)
    n_groups, n_per_group = 40, 4
    n = n_groups * n_per_group
    groups = np.repeat(np.arange(n_groups), n_per_group)
    x = rng.standard_normal(n)
    between = np.where(groups % 2 == 0, 0.0, 1.0)
    endog = 10.0 + 3.0 * between + 2.0 * x + rng.standard_normal(n) * 0.5
    exog = np.column_stack([np.ones(n), between, x])
    exog_re = np.column_stack([np.ones(n), x])

    model = MixedLM(endog, exog, groups, exog_re=exog_re)

    # Only the intercept variance goes below tol; the slope variance
    # stays at 2.0.
    for v0 in [1e-9, 9.9e-11, 1e-15, 0.0]:
        cov_re = np.diag([v0, 2.0])
        fe_params, singular = model.get_fe_params(cov_re, np.array([]))
        gold = _dense_gls(model, cov_re)
        assert_allclose(fe_params, gold, atol=1e-8)
        assert singular == (v0 < 1e-10)


def test_get_fe_params_correlated_singular_cov_re():
    # GH 10239: a correlated, nearly singular cov_re used to feed huge
    # values into the Woodbury solver and raise LinAlgError.
    rng = np.random.default_rng(1)
    n_groups, n_per_group = 40, 4
    n = n_groups * n_per_group
    groups = np.repeat(np.arange(n_groups), n_per_group)
    x = rng.standard_normal(n)
    between = np.where(groups % 2 == 0, 0.0, 1.0)
    endog = 10.0 + 3.0 * between + 2.0 * x + rng.standard_normal(n) * 0.5
    exog = np.column_stack([np.ones(n), between, x])
    exog_re = np.column_stack([np.ones(n), x])

    model = MixedLM(endog, exog, groups, exog_re=exog_re)

    a = np.random.default_rng(1).standard_normal((2, 1)) * np.sqrt(2.0)
    cov_re_good = a @ a.T
    for noise_scale in [1e-6, 1e-8, 1e-11, 1e-15]:
        noise = np.random.default_rng(2).standard_normal((2, 2)) * noise_scale
        cov_re = cov_re_good + noise @ noise.T

        fe_params, singular = model.get_fe_params(cov_re, np.array([]))
        gold = _dense_gls(model, cov_re)
        assert_allclose(fe_params, gold, atol=1e-8)


def _dense_gls_vc(model, cov_re, vcomp):
    # Same as _dense_gls, but V also includes the variance components.
    n = int(model.nobs)
    vdense = np.eye(n)
    row = 0
    for group_ix, _ in enumerate(model.group_labels):
        ng = model.exog_li[group_ix].shape[0]
        block = np.zeros((ng, ng))
        if model.k_re > 0:
            zg = model.exog_re_li[group_ix]
            block += zg @ cov_re @ zg.T
        for j in range(len(model.exog_vc.names)):
            mat = np.asarray(model.exog_vc.mats[j][group_ix])
            block += vcomp[j] * (mat @ mat.T)
        vdense[row:row + ng, row:row + ng] += block
        row += ng
    vinv = np.linalg.inv(vdense)
    exog, endog = model.exog, model.endog
    return np.linalg.solve(exog.T @ vinv @ exog, exog.T @ vinv @ endog)


def test_get_fe_params_singular_vcomp_matches_ols():
    # GH 10239: same as the cov_re test above, but with a single variance
    # component collapsing to zero.
    rng = np.random.default_rng(0)
    n_groups, n_per_group = 30, 3
    n = n_groups * n_per_group
    groups = np.repeat(np.arange(n_groups), n_per_group)
    between = np.where(groups % 2 == 0, 0.0, 1.0)  # constant within each group
    within = np.tile(np.arange(n_per_group, dtype=float), n_groups)
    exog = np.column_stack([np.ones(n), between, within])
    endog = (10.0 + 5.0 * between + 2.0 * within
             + rng.standard_normal(n))

    vc_mats = [np.ones((n_per_group, 1)) for _ in range(n_groups)]
    vc_colnames = [["vc0"] for _ in range(n_groups)]
    exog_vc = VCSpec(["vc0"], [vc_colnames], [vc_mats])

    model = MixedLM(endog, exog, groups, exog_vc=exog_vc)
    ols_params = OLS(endog, exog).fit().params

    for v in [1e-9, 1e-10, 9.9e-11, 1e-12, 0.0]:
        fe_params, singular = model.get_fe_params(np.empty((0, 0)), np.array([v]))
        assert_allclose(fe_params, ols_params, atol=1e-8)
        assert singular == (v < 1e-10)


def test_get_fe_params_partial_singular_vcomp():
    # GH 10239: the bug also occurs when only one of two variance
    # components collapses.
    rng = np.random.default_rng(1)
    n_groups, n_per_group = 40, 4
    n = n_groups * n_per_group
    groups = np.repeat(np.arange(n_groups), n_per_group)
    x = rng.standard_normal(n)
    between = np.where(groups % 2 == 0, 0.0, 1.0)
    endog = 10.0 + 3.0 * between + 2.0 * x + rng.standard_normal(n) * 0.5
    exog = np.column_stack([np.ones(n), between, x])

    vc0_mats = [np.ones((n_per_group, 1)) for _ in range(n_groups)]
    vc1_mats = [x[groups == g][:, None] for g in range(n_groups)]
    exog_vc = VCSpec(
        ["vc0", "vc1"],
        [[["vc0"] for _ in range(n_groups)], [["vc1"] for _ in range(n_groups)]],
        [vc0_mats, vc1_mats],
    )

    model = MixedLM(endog, exog, groups, exog_vc=exog_vc)

    # Only vc0 goes below tol; vc1 stays at 2.0.
    for v0 in [1e-9, 9.9e-11, 1e-15, 0.0]:
        vcomp = np.array([v0, 2.0])
        fe_params, singular = model.get_fe_params(np.empty((0, 0)), vcomp)
        gold = _dense_gls_vc(model, np.empty((0, 0)), vcomp)
        assert_allclose(fe_params, gold, atol=1e-8)
        assert singular == (v0 < 1e-10)


def test_get_fe_params_mixed_singular_cov_re_and_vcomp():
    # GH 10239: cov_re and a variance component collapse together, so
    # both the re_project and vc_project paths run in the same call.
    rng = np.random.default_rng(2)
    n_groups, n_per_group = 40, 4
    n = n_groups * n_per_group
    groups = np.repeat(np.arange(n_groups), n_per_group)
    x = rng.standard_normal(n)
    between = np.where(groups % 2 == 0, 0.0, 1.0)
    endog = 10.0 + 3.0 * between + 2.0 * x + rng.standard_normal(n) * 0.5
    exog = np.column_stack([np.ones(n), between, x])
    exog_re = np.column_stack([np.ones(n), x])

    vc_mats = [np.ones((n_per_group, 1)) for _ in range(n_groups)]
    exog_vc = VCSpec(["vc0"], [[["vc0"] for _ in range(n_groups)]], [vc_mats])

    model = MixedLM(endog, exog, groups, exog_re=exog_re, exog_vc=exog_vc)

    for v0 in [1e-9, 9.9e-11, 1e-15, 0.0]:
        cov_re = np.diag([v0, 2.0])
        vcomp = np.array([v0])
        fe_params, singular = model.get_fe_params(cov_re, vcomp)
        gold = _dense_gls_vc(model, cov_re, vcomp)
        assert_allclose(fe_params, gold, atol=1e-8)
        assert singular == (v0 < 1e-10)


@pytest.mark.parametrize("method", ["lbfgs", "powell", "nm"])
def test_fit_boundary_fixed_effects_equal_ols(method):
    # GH 10239, code sample 2: the within-subject errors are negatively
    # correlated, so that the ML estimate of the random intercept variance is
    # at the boundary (0) and the fixed effects are the OLS estimates.
    # method="lbfgs" ends at a random intercept variance that is exactly 0. The
    # log-likelihood was inf, the scale was wrong and the fit raised
    # LinAlgError('Singular matrix') for the Hessian.
    rng = np.random.default_rng(12345)
    n_subj, sd, c = 74, 28.0, 0.25
    z = rng.standard_normal((n_subj, 3))
    e = sd * (z - c * z.mean(axis=1, keepdims=True))
    rows = []
    for s in range(n_subj):
        g = s % 2
        for k, cond in enumerate(["c1", "c2", "c3"]):
            mu = 10 + 5 * g + (20 + 25 * g) * (k == 1) + 8 * g * (k == 2)
            rows.append(
                {"subj": s, "grp": "B" if g else "A", "cond": cond, "y": mu + e[s, k]}
            )
    df = pd.DataFrame(rows)

    ols = OLS.from_formula("y ~ grp * cond", df).fit()
    model = MixedLM.from_formula("y ~ grp * cond", df, groups="subj")
    with warnings.catch_warnings():
        # the MLE is on the boundary of the parameter space
        warnings.simplefilter("ignore")
        res = model.fit(reml=False, method=method)
    assert_allclose(res.params[ols.params.index], ols.params, rtol=1e-8)
    assert_allclose(res.scale, ols.ssr / ols.nobs, rtol=1e-8)
    assert res.cov_re.iloc[0, 0] < 1e-8
    # the likelihood of the boundary is the likelihood of OLS, and the
    # covariance of the fixed effects is the OLS covariance for the ML scale
    assert_allclose(res.llf, ols.llf, rtol=1e-10)
    bse_ml = ols.bse * np.sqrt(ols.df_resid / ols.nobs)
    assert_allclose(res.bse[ols.params.index], bse_ml, rtol=1e-6)


def test_get_distribution():

    rs = np.random.RandomState(234)

    n = 100
    n_groups = 10
    fe_params = np.r_[1, -2]
    cov_re = np.asarray([[1, 0.5], [0.5, 2]])
    vcomp = np.r_[0.5**2, 1.5**2]
    scale = 1.5

    exog_fe = rs.normal(size=(n, 2))
    exog_re = rs.normal(size=(n, 2))
    exog_vca = rs.normal(size=(n, 2))
    exog_vcb = rs.normal(size=(n, 2))

    groups = np.repeat(np.arange(n_groups, dtype=int), n / n_groups)

    ey = np.dot(exog_fe, fe_params)

    u = rs.normal(size=(n_groups, 2))
    u = np.dot(u, np.linalg.cholesky(cov_re).T)

    u1 = np.sqrt(vcomp[0]) * rs.normal(size=(n_groups, 2))
    u2 = np.sqrt(vcomp[1]) * rs.normal(size=(n_groups, 2))

    y = ey + (u[groups, :] * exog_re).sum(1)
    y += (u1[groups, :] * exog_vca).sum(1)
    y += (u2[groups, :] * exog_vcb).sum(1)
    y += np.sqrt(scale) * rs.normal(size=n)

    df = pd.DataFrame(
        {
            "y": y,
            "x1": exog_fe[:, 0],
            "x2": exog_fe[:, 1],
            "z0": exog_re[:, 0],
            "z1": exog_re[:, 1],
            "grp": groups,
        }
    )
    df["z2"] = exog_vca[:, 0]
    df["z3"] = exog_vca[:, 1]
    df["z4"] = exog_vcb[:, 0]
    df["z5"] = exog_vcb[:, 1]

    vcf = {"a": "0 + z2 + z3", "b": "0 + z4 + z5"}
    m = MixedLM.from_formula(
        "y ~ 0 + x1 + x2",
        groups="grp",
        re_formula="0 + z0 + z1",
        vc_formula=vcf,
        data=df,
    )

    # Build a params vector that is comparable to
    # MixedLMResults.params
    mp = MixedLMParams
    po = mp.from_components(fe_params=fe_params, cov_re=cov_re, vcomp=vcomp)
    pa = po.get_packed(has_fe=True, use_sqrt=False)
    pa[len(fe_params) :] /= scale

    # Get a realization
    dist = m.get_distribution(pa, scale, None)
    yr = dist.rvs(0, rng=rs)

    # Check the overall variance
    v = (np.dot(exog_re, cov_re) * exog_re).sum(1).mean()
    v += vcomp[0] * (exog_vca**2).sum(1).mean()
    v += vcomp[1] * (exog_vcb**2).sum(1).mean()
    v += scale
    assert_allclose(np.var(yr - ey), v, rtol=1e-2, atol=1e-4)


@pytest.mark.parametrize("case", ["vc_only", "zero_intercept", "rank_one"])
def test_get_distribution_degenerate_random_effects(case, cholesky_not_pd):
    # rvs failed for a model with only variance components (exog_re is None)
    # and for a singular cov_re, which has no Cholesky factor. With a tiny
    # scale, the simulated values minus the fixed effects are in the column
    # space of the random effects of each group that have a variance.
    rng = np.random.default_rng(2833)
    n_groups, m = 400, 6
    groups = np.repeat(np.arange(n_groups), m)
    x = rng.standard_normal(n_groups * m)
    h = np.tile([0, 0, 0, 1, 1, 1], n_groups)
    data = pd.DataFrame({"y": rng.standard_normal(n_groups * m), "x": x})
    data["g"], data["h"] = groups, h
    scale = 1e-12
    if case == "vc_only":
        model = MixedLM.from_formula(
            "y ~ x", data, groups="g", vc_formula={"h": "0 + C(h)"}
        )
        params = np.r_[1.0, 2.0, 0.5 / scale]
        basis = np.column_stack([h == 0, h == 1]).astype(float)
        var = [0.5, 0.5]
    else:
        model = MixedLM.from_formula("y ~ x", data, groups="g", re_formula="1 + x")
        if case == "zero_intercept":
            # the random intercept has no variance
            cov_re = np.diag([0.0, 2.0])
            basis = x[:, None]
            var = [2.0]
        else:
            # the random intercept and slope are the same
            cov_re = 0.8 * np.ones((2, 2))
            basis = 1 + x[:, None]
            var = [0.8]
        params = np.r_[1.0, 2.0, cov_re[np.tril_indices(2)] / scale]
    y = model.get_distribution(params, scale, None).rvs(0, rng=rng)
    resid = y - model.exog @ [1.0, 2.0]
    coefs = []
    for g in range(n_groups):
        ix = groups == g
        coef, ssr = np.linalg.lstsq(basis[ix], resid[ix], rcond=None)[:2]
        # the residual standard deviation is 1e-6
        assert_allclose(np.sqrt(ssr), 0, atol=1e-4)
        coefs.append(coef)
    # the variances of the random coefficients, from 400 draws
    assert_allclose(np.var(coefs, axis=0), var, rtol=0.25)


def test_fit_unsupported_kwargs_ignored():
    # GH#9677 - passing cov_type to MixedLM.fit should warn but not crash
    rs = np.random.RandomState(123)
    n = 100
    groups = np.repeat(np.arange(10), 10)
    x = rs.normal(size=n)
    # a group effect keeps the random effects variance off the boundary
    y = x + rs.normal(size=n) + rs.normal(size=10)[groups]
    df = pd.DataFrame({"y": y, "x": x, "g": groups})

    model = MixedLM.from_formula("y ~ x", groups="g", data=df)

    with pytest.warns(FutureWarning, match="Argument cov_type"):
        result = model.fit(cov_type="hc1")

    # Should complete without AttributeError and return valid results
    assert result.fe_params is not None
    assert len(result.fe_params) == 2


def test_fit_unsupported_kwargs_warns():
    # GH#9677 - unsupported kwargs should emit RuntimeWarning
    rs = np.random.RandomState(456)
    n = 50
    groups = np.repeat(np.arange(5), 10)
    x = rs.normal(size=n)
    # a group effect keeps the random effects variance off the boundary
    y = x + rs.normal(size=n) + rs.normal(size=5)[groups]
    df = pd.DataFrame({"y": y, "x": x, "g": groups})

    model = MixedLM.from_formula("y ~ x", groups="g", data=df)

    with pytest.warns(FutureWarning, match="Argument cov_type"):
        model.fit(cov_type="hc1")


def _fit_options_model():
    rng = np.random.default_rng(2567)
    groups = np.repeat(np.arange(20), 6)
    x = rng.standard_normal(120)
    z = rng.standard_normal(120)
    y = 1 + x + rng.standard_normal(20)[groups] * (1 + 0.5 * z)
    y += rng.standard_normal(120)
    exog = np.column_stack([np.ones(120), x])
    exog_re = np.column_stack([np.ones(120), z])
    return MixedLM(y, exog, groups, exog_re=exog_re)


def test_fit_method_and_start_params_forms():
    from statsmodels.tools.sm_exceptions import ValueWarning

    model = _fit_options_model()
    ref = model.fit(method="lbfgs")
    # a list with one method is the same as the method
    res = model.fit(method=["lbfgs"])
    assert_allclose(res.params, ref.params, rtol=1e-12)
    for method in ("newton", "NCG"):
        with pytest.raises(ValueError, match=f"method {method} not available"):
            model.fit(method=["bfgs", method])

    # the fixed effects in start_params are not used, they are profiled out
    start = MixedLMParams.from_components(
        fe_params=np.array([5.0, -5.0]), cov_re=np.array([[2.0, 0.5], [0.5, 1.0]])
    )
    res_obj = model.fit(start_params=start)
    for has_fe in (True, False):
        packed = start.get_packed(use_sqrt=True, has_fe=has_fe)
        res = model.fit(start_params=packed)
        assert_allclose(res.params, res_obj.params, rtol=1e-12)
    # the same optimum from another start, the likelihood is flat near it
    assert_allclose(res_obj.llf, ref.llf, rtol=0, atol=1e-6)
    with pytest.raises(ValueError, match="invalid start_params"):
        model.fit(start_params=np.ones(4))

    # disp=False is the default, niter_sa is ignored with a warning
    res = model.fit(method="lbfgs", disp=False)
    assert_allclose(res.params, ref.params, rtol=1e-12)
    with pytest.warns(ValueWarning, match="niter_sa is currently ignored"):
        res = model.fit(method="lbfgs", niter_sa=5)
    assert_allclose(res.params, ref.params, rtol=1e-12)

    # full_output keeps the return values of the optimizer
    assert ref.hist is None
    res = model.fit(method="bfgs", full_output=True)
    assert len(res.hist) == 1
    allvecs = res.hist[0]["allvecs"]
    packed = res.params_object.get_packed(use_sqrt=True, has_fe=False)
    assert_allclose(np.abs(allvecs[-1]), np.abs(packed), rtol=1e-10)


@pytest.mark.parametrize("method", ["bfgs", "lbfgs"])
def test_fit_mle_retvals_settings(method):
    # GH 4508: the results had no mle_retvals or mle_settings
    model = _fit_options_model()
    res = model.fit(method=method, maxiter=500, full_output=True)
    assert res.mle_settings["optimizer"] == method
    assert res.mle_settings["maxiter"] == 500
    assert res.mle_retvals["converged"] is True
    assert res.mle_retvals is res.hist[0]
    # the optimizer minimizes the negative log-likelihood divided by nobs
    assert_allclose(res.mle_retvals["fopt"], -res.llf / model.nobs, rtol=1e-10)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        res = model.fit(do_cg=False)
    assert res.mle_retvals is None
    assert res.mle_settings is None


@pytest.mark.parametrize("use_sqrt", [True, False])
def test_hessian_packed_params(use_sqrt):
    # a packed vector has the fixed effects in front and the covariance
    # parameters packed as in the optimization
    model = _singular_model(True, use_sqrt=use_sqrt)
    _prepare(model, True)
    params = MixedLMParams.from_components(
        np.array([1.0, 2.0, -0.5]),
        cov_re=np.array([[1.2, 0.3], [0.3, 0.8]]),
        vcomp=np.array([0.5, 1.5]),
    )
    hess, sing = model.hessian(params)
    hess_packed, sing_packed = model.hessian(
        params.get_packed(use_sqrt=use_sqrt, has_fe=True)
    )
    assert not sing
    assert not sing_packed
    assert_allclose(hess_packed, hess, rtol=1e-12)


def test_fit_not_converged_warns():
    model = _fit_options_model()
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        res = model.fit(method=["bfgs", "cg"], maxiter=1)
    messages = [str(w.message) for w in record if w.category is ConvergenceWarning]
    assert "Retrying MixedLM optimization with cg" in messages
    assert any(m.startswith("MixedLM optimization failed") for m in messages)
    assert not res.converged
    # the warning reports the norm of the score at the last iterate, which
    # does not depend on the signs of the columns of the Cholesky factor; the
    # message has 6 decimals
    msg = [m for m in messages if m.startswith("Gradient optimization failed")]
    assert len(msg) == 1
    packed = res.params_object.get_packed(use_sqrt=True, has_fe=False)
    grad_norm = np.sqrt(np.sum(model.score(packed) ** 2))
    assert grad_norm > 1e-3
    assert_allclose(float(msg[0].split("= ")[1]), grad_norm, rtol=0, atol=1e-6)


def test_summary_after_remove_data():
    # summary() must still work after remove_data() has been called
    pid = np.repeat([0, 1], 5)
    x0 = np.repeat([1], 10)
    x1 = [1, 5, 7, 3, 5, 1, 2, 6, 9, 8]
    x2 = [6, 2, 1, 0, 1, 4, 3, 8, 2, 1]
    y = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]
    df = pd.DataFrame({"y": y, "pid": pid, "x0": x0, "x1": x1, "x2": x2})
    endog = df["y"].values
    exog = df[["x0", "x1", "x2"]].values
    groups = df["pid"].values
    res = MixedLM(endog, exog, groups=groups).fit()

    assert isinstance(res.summary(), Summary)
    res.remove_data()
    assert isinstance(res.summary(), Summary)


def test_mixedlm_t_test():
    # MixedLMResults.t_test overrides the base implementation to restrict
    # t-tests to fixed-effects parameters (padding the random-effects
    # covariance parameters with zero restrictions internally), but this
    # override had no test coverage.
    rs = np.random.RandomState(12345)
    n_groups, group_size = 30, 10
    n = n_groups * group_size
    groups = np.repeat(np.arange(n_groups), group_size)
    exog = np.column_stack(
        [np.ones(n), rs.standard_normal((n, 2))]
    )
    random_intercepts = rs.standard_normal(n_groups) * 0.5
    endog = (exog @ [1.0, 0.5, -0.5] + random_intercepts[groups]
             + rs.standard_normal(n) * 0.5)

    res = MixedLM(endog, exog, groups).fit()

    # An identity r_matrix over the fixed effects reproduces fe_params and
    # bse_fe exactly.
    tt = res.t_test(np.eye(res.k_fe))
    assert_allclose(tt.effect, res.fe_params)
    assert_allclose(tt.sd, res.bse_fe)
    assert_allclose(tt.tvalue, res.fe_params / res.bse_fe)

    # A contrast that is a linear combination of fixed effects should match
    # a manual computation.
    contrast = np.array([[1.0, -1.0, 0.0]])
    tt_contrast = res.t_test(contrast, future_shape=True)
    expected_effect = res.fe_params[0] - res.fe_params[1]
    assert_allclose(tt_contrast.effect, [expected_effect])

    # r_matrix must have exactly k_fe columns.
    with pytest.raises(ValueError, match=f"should have {res.k_fe:d} columns"):
        res.t_test(np.eye(res.k_fe + 1))


def test_predict_reflects_only_fixed_effects():
    rs = np.random.RandomState(2024)
    n_groups, n_per_group = 8, 12
    n = n_groups * n_per_group
    groups = np.repeat(np.arange(n_groups), n_per_group)
    exog = np.column_stack(
        [np.ones(n), rs.standard_normal((n, 2))]
    )
    random_intercepts = rs.standard_normal(n_groups) * 0.5
    endog = (exog @ [1.0, 0.5, -0.5] + random_intercepts[groups]
             + rs.standard_normal(n) * 0.5)

    mod = MixedLM(endog, exog, groups)
    res = mod.fit()

    # predict() is documented to reflect only the fixed-effects mean
    # structure: exog @ fe_params, closed form.
    assert_allclose(mod.predict(res.params), exog @ res.fe_params)
    assert_allclose(mod.predict(res.params), mod.predict(res.params_object))

    # a MixedLMParams instance and custom exog are both accepted
    new_exog = rs.standard_normal((5, 3))
    assert_allclose(mod.predict(res.params_object, exog=new_exog),
                    new_exog @ res.fe_params)

    packed = np.concatenate([res.fe_params, [999.0]])
    assert_allclose(mod.predict(packed), exog @ res.fe_params)


@pytest.mark.parametrize("vtype", ["vc", "re"])
def test_profile_re_keeps_free(vtype):
    # profile_re with vtype="vc" set the variance component to fixed in the
    # `free` pattern of the results, which is the `free` passed to fit, so
    # that AIC and BIC computed later counted one parameter less
    rng = np.random.default_rng(3399)
    groups = np.repeat(np.arange(15), 8)
    sub = np.tile([0, 0, 1, 1], 30)
    y = rng.standard_normal(15)[groups] + rng.standard_normal((15, 2))[groups, sub]
    y += rng.standard_normal(120)
    data = pd.DataFrame({"y": y, "g": groups, "sub": sub})
    model = MixedLM.from_formula(
        "y ~ 1", data, groups="g", re_formula="1", vc_formula={"sub": "0 + C(sub)"}
    )
    free = MixedLMParams.from_components(
        fe_params=np.ones(1), cov_re=np.ones((1, 1)), vcomp=np.ones(1)
    )
    res = model.fit(free=free, reml=False)
    re_ix = "sub" if vtype == "vc" else 0
    res.profile_re(re_ix, vtype, num_low=1, dist_low=0.1, num_high=1, dist_high=0.1)
    for pattern in (free, res.freepat):
        assert_equal(pattern.fe_params, [1.0])
        assert_equal(pattern.cov_re, [[1.0]])
        assert_equal(pattern.vcomp, [1.0])
    # the intercept, the two variances and the scale
    assert_allclose(res.aic, -2 * res.llf + 2 * 4, rtol=1e-12)
    assert_allclose(res.bic, -2 * res.llf + np.log(120) * 4, rtol=1e-12)


def test_profile_re_likelihood_peaks_at_mle():
    # MixedLMResults.profile_re had no test coverage in the standard suite:
    # the only existing call, test_profile_inference above, is marked both
    # slow and smoke (it only checks the call does not raise).
    #
    # profile_re refits the model with the profiled variance component
    # fixed at each grid point, optimizing over everything else. The grid
    # point equal to the MLE's own estimate (row `num_low`, since
    # `left = linspace(low, ru0, num_low + 1)` ends exactly at ru0 and
    # `right` starts there) is therefore just the original fit again, so
    # its likelihood should equal the full model's llf; every other grid
    # point is a genuinely restricted fit and so cannot exceed it.
    rng = np.random.default_rng(4021)
    n_groups, n_per_group = 15, 8
    n = n_groups * n_per_group
    groups = np.repeat(np.arange(n_groups), n_per_group)
    exog = np.column_stack([np.ones(n), rng.standard_normal((n, 1))])
    random_intercepts = rng.standard_normal(n_groups) * 0.6
    endog = exog @ [1.0, 0.5] + random_intercepts[groups] + rng.standard_normal(n) * 0.5

    res = MixedLM(endog, exog, groups).fit(reml=False)

    num_low, num_high = 2, 2
    likev = res.profile_re(
        0,
        vtype="re",
        num_low=num_low,
        dist_low=0.2,
        num_high=num_high,
        dist_high=0.2,
    )
    assert likev.shape == (num_low + num_high + 1, 2)

    mle_row = likev[num_low]
    assert_allclose(mle_row[0], res.cov_re[0, 0], rtol=1e-6)
    assert_allclose(mle_row[1], res.llf, rtol=1e-6)
    assert np.all(likev[:, 1] <= mle_row[1] + 1e-6)

    with pytest.raises(ValueError, match="dist_low is too large"):
        res.profile_re(0, vtype="re", dist_low=res.cov_re[0, 0] + 0.1)


def test_profile_re_free_re():
    # the profile keeps the parameters that `free` fixed: with independent
    # random effects the likelihood at the estimate is the one of the fit with
    # the covariance fixed at 0, which is lower than the one of the fit with a
    # free covariance
    model, res = _independent_re_ml_fit()
    res_cov = model.fit(reml=False)
    assert res_cov.llf - res.llf > 0.05
    # profile the second random effect, so that the columns are permuted
    likev = res.profile_re(1, "re", num_low=1, dist_low=0.1, num_high=1, dist_high=0.1)
    assert_allclose(likev[1, 0], np.asarray(res.cov_re)[1, 1], rtol=1e-6)
    assert_allclose(likev[1, 1], res.llf, rtol=0, atol=1e-6)
    assert np.all(likev[[0, 2], 1] < res.llf)


def test_profile_re_free_vc():
    # profile a variance component of a model whose random intercept variance
    # (relative to the scale) is fixed by `free`
    rng = np.random.default_rng(3391)
    groups = np.repeat(np.arange(15), 8)
    sub = np.tile([0, 0, 1, 1], 30)
    y = rng.standard_normal(15)[groups] + rng.standard_normal((15, 2))[groups, sub]
    y += rng.standard_normal(120)
    data = pd.DataFrame({"y": y, "g": groups, "sub": sub})
    model = MixedLM.from_formula(
        "y ~ 1", data, groups="g", re_formula="1", vc_formula={"sub": "0 + C(sub)"}
    )
    start = MixedLMParams.from_components(cov_re=np.eye(1), vcomp=np.ones(1))
    free = MixedLMParams.from_components(
        fe_params=np.ones(1), cov_re=np.zeros((1, 1)), vcomp=np.ones(1)
    )
    res = model.fit(start_params=start, free=free)
    assert_allclose(res.cov_re_unscaled, np.eye(1), rtol=1e-15)
    assert model.fit().llf - res.llf > 0.5
    likev = res.profile_re(
        "sub", "vc", num_low=1, dist_low=0.2, num_high=1, dist_high=0.2
    )
    assert_allclose(likev[1, 0], res.vcomp[0], rtol=1e-6)
    assert_allclose(likev[1, 1], res.llf, rtol=0, atol=1e-6)
    assert np.all(likev[[0, 2], 1] < res.llf)


def test_fit_do_cg_false():
    # GH#7980 - do_cg=False skips optimization and returns results at the
    # starting values instead of raising
    rs = np.random.RandomState(789)
    groups = np.repeat(np.arange(20), 10)
    x = rs.normal(size=200)
    y = 1 + x + rs.normal(size=20)[groups] + rs.normal(size=200)
    model = MixedLM(y, np.column_stack((np.ones(200), x)), groups=groups)
    result = model.fit()

    result0 = model.fit(start_params=result.params_object, do_cg=False)
    assert_allclose(result0.params, result.params, rtol=1e-5)
    assert_allclose(result0.llf, result.llf, rtol=1e-8)
    assert not result0.converged

    result0 = model.fit(do_cg=False)
    assert_allclose(result0.cov_re_unscaled, np.eye(1))


@pytest.mark.parametrize("reml", [True, False])
def test_fit_free_nothing_estimated(reml):
    # with every parameter fixed by `free` the covariance parameters and the
    # fixed effects stay at their starting values. The fixed effects were
    # GLS estimates. Without estimated fixed effects REML is ML.
    rs = np.random.RandomState(789)
    groups = np.repeat(np.arange(20), 10)
    x = rs.normal(size=200)
    y = 1 + x + rs.normal(size=20)[groups] + rs.normal(size=200)
    model = MixedLM(y, np.column_stack((np.ones(200), x)), groups=groups)
    cov_re = np.array([[0.5]])
    fe_params = np.array([0.8, 1.1])
    start = MixedLMParams.from_components(fe_params=fe_params, cov_re=cov_re)
    free = MixedLMParams.from_components(fe_params=np.zeros(2), cov_re=np.zeros((1, 1)))
    result = model.fit(start_params=start, free=free, reml=reml)
    assert result.converged
    assert_allclose(result.cov_re_unscaled, cov_re, rtol=1e-15)
    assert_allclose(result.fe_params, fe_params, rtol=1e-15)
    assert np.all(result.bse == 0)
    ll, scale = _dense_profile(model, fe_params, cov_re, np.empty(0), False)
    assert_allclose(result.scale, scale, rtol=1e-10)
    assert_allclose(result.cov_re, scale * cov_re, rtol=1e-10)
    assert_allclose(result.llf, ll, rtol=1e-10)


def _dense_profile(model, fe_params, cov_re, vcomp, reml):
    # Profile log-likelihood (scale profiled out), and the scale. V is built
    # densely for each group as V = I + Z cov_re Z' + sum_j vcomp_j M_j M_j'.
    # The inverse of cov_re is not needed, so that this is also defined for a
    # singular cov_re. fe_params=None uses the GLS estimates.
    xvx = np.zeros((model.k_fe, model.k_fe))
    xvy = np.zeros(model.k_fe)
    vinv, logdet = [], 0.0
    for group_ix, _ in enumerate(model.group_labels):
        ng = model.exog_li[group_ix].shape[0]
        v = np.eye(ng)
        if model.k_re > 0:
            zg = model.exog_re_li[group_ix]
            v += zg @ cov_re @ zg.T
        for j in range(len(model.exog_vc.names)):
            mat = np.asarray(model.exog_vc.mats[j][group_ix])
            v += vcomp[j] * (mat @ mat.T)
        vinv.append(np.linalg.inv(v))
        logdet += np.linalg.slogdet(v)[1]
        xg, yg = model.exog_li[group_ix], model.endog_li[group_ix]
        xvx += xg.T @ vinv[-1] @ xg
        xvy += xg.T @ vinv[-1] @ yg
    if fe_params is None:
        fe_params = np.linalg.solve(xvx, xvy)
    qf = 0.0
    for group_ix, _ in enumerate(model.group_labels):
        resid = model.endog_li[group_ix] - model.exog_li[group_ix] @ fe_params
        qf += resid @ vinv[group_ix] @ resid
    n = model.n_totobs
    nu = n - model.k_fe if reml else n
    scale = qf / nu
    ll = -logdet / 2 - nu * np.log(qf) / 2 - nu * np.log(2 * np.pi) / 2
    ll += nu * np.log(nu) / 2 - nu / 2
    if reml:
        ll -= np.linalg.slogdet(xvx)[1] / 2
    return ll, scale


def _prepare(model, reml):
    # fit without optimization, the starting values are not a maximum, and
    # set the likelihood that loglike uses, which fit does not keep
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        model.fit(do_cg=False, reml=reml)
    model.reml = reml


def _singular_model(with_vc, use_sqrt=True):
    rng = np.random.default_rng(3)
    n_groups, n_per_group = 25, 5
    n = n_groups * n_per_group
    groups = np.repeat(np.arange(n_groups), n_per_group)
    x = rng.standard_normal(n)
    between = np.where(groups % 2 == 0, 0.0, 1.0)
    endog = 2.0 + 1.5 * between + 0.5 * x + rng.standard_normal(n)
    exog = np.column_stack([np.ones(n), between, x])
    exog_re = np.column_stack([np.ones(n), x])
    exog_vc = None
    if with_vc:
        vc0 = [np.ones((n_per_group, 1)) for _ in range(n_groups)]
        vc1 = [x[groups == g][:, None] for g in range(n_groups)]
        exog_vc = VCSpec(
            ["vc0", "vc1"],
            [[["vc0"] for _ in range(n_groups)], [["vc1"] for _ in range(n_groups)]],
            [vc0, vc1],
        )
    model = MixedLM(
        endog, exog, groups, exog_re=exog_re, exog_vc=exog_vc, use_sqrt=use_sqrt
    )
    return model


# cov_re and vcomp of the cases, the vcomp is only used with variance components
_singular_cases = [
    (np.diag([1.0, 2.0]), np.array([0.5, 1.5])),
    (np.diag([0.0, 2.0]), np.array([0.5, 1.5])),
    (np.diag([1e-12, 2.0]), np.array([0.0, 1.5])),
    (np.zeros((2, 2)), np.array([0.0, 0.0])),
    (0.8 * np.ones((2, 2)), np.array([0.5, 0.0])),
]


@pytest.mark.parametrize("reml", [True, False])
@pytest.mark.parametrize("with_vc", [True, False])
@pytest.mark.parametrize("cov_re, vcomp", _singular_cases)
def test_loglike_scale_singular_cov_dense(cov_re, vcomp, with_vc, reml):
    # A singular cov_re or a variance component of zero is on the boundary of
    # the parameter space. The log-likelihood and the scale are continuous
    # there, and the limit is the model without the degenerate directions. The
    # log-likelihood was inf and the scale used the limit of an infinite
    # variance, because the inverse of cov_re was replaced by the
    # pseudo-inverse.
    model = _singular_model(with_vc)
    _prepare(model, reml)
    vc = vcomp if with_vc else np.empty(0)
    params = MixedLMParams.from_components(cov_re=cov_re, vcomp=vc)
    ll, scale = _dense_profile(model, None, cov_re, vc, reml)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", SingularMatrixWarning)
        assert_allclose(model.loglike(params), ll, rtol=1e-12)
        fe_params, _ = model.get_fe_params(cov_re, vc)
        assert_allclose(model.get_scale(fe_params, cov_re, vc), scale, rtol=1e-12)


def _dense_random_effects(result):
    # The conditional mean G A' V^{-1} r and covariance G - G A' V^{-1} A G of
    # the random effects of each group, where A holds the columns of exog_re
    # and of the variance components, G is their covariance and
    # V = scale * I + A G A'. The inverse of G is not needed.
    model = result.model
    out = {}
    for group_ix, group in enumerate(model.group_labels):
        a = [model.exog_re_li[group_ix]]
        g_diag = []
        for j in range(model.k_vc):
            mat = np.asarray(model.exog_vc.mats[j][group_ix])
            a.append(mat)
            g_diag.extend([result.vcomp[j]] * mat.shape[1])
        a = np.concatenate(a, axis=1)
        k_re = model.k_re
        g = np.zeros((a.shape[1], a.shape[1]))
        g[:k_re, :k_re] = result.cov_re
        g[k_re:, k_re:] = np.diag(g_diag)
        v = result.scale * np.eye(a.shape[0]) + a @ g @ a.T
        resid = model.endog_li[group_ix] - model.exog_li[group_ix] @ result.fe_params
        gav = g @ a.T @ np.linalg.inv(v)
        out[group] = (a, gav @ resid, g - gav @ a @ g)
    return out


@pytest.mark.parametrize("with_vc", [True, False])
@pytest.mark.parametrize("cov_re, vcomp", _singular_cases)
def test_random_effects_singular_cov_dense(cov_re, vcomp, with_vc):
    # A singular random effects covariance matrix raised a ValueError in
    # random_effects and fittedvalues and an AttributeError in
    # random_effects_cov, and a variance component of zero gave a
    # RuntimeWarning. The random effects with a variance of zero have a
    # conditional mean and variance of zero.
    model = _singular_model(with_vc)
    vc = vcomp if with_vc else np.empty(0)
    start = MixedLMParams.from_components(cov_re=cov_re, vcomp=vc)
    # the variance component vc0 and the random intercept have the same
    # design, so that the Hessian is singular, its block of the fixed effects
    # is not
    free = MixedLMParams.from_components(
        np.ones(3), cov_re=np.zeros((2, 2)), vcomp=np.zeros_like(vc)
    )
    with warnings.catch_warnings():
        # results at the starting values, which are not the estimates
        warnings.simplefilter("ignore")
        result = model.fit(start_params=start, free=free, do_cg=False)
    expected = _dense_random_effects(result)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        ranef = result.random_effects
        ranef_cov = result.random_effects_cov
        fittedvalues = result.fittedvalues
    zero = np.flatnonzero(np.r_[np.diag(cov_re), vc] == 0)
    fitted = model.exog @ result.fe_params
    for group in model.group_labels:
        a, mean, cov = expected[group]
        # a variance of 1e-12 (relative to scale) is dropped, which changes
        # the results by about that much
        assert_allclose(ranef[group].to_numpy(), mean, rtol=1e-8, atol=1e-9)
        assert_allclose(ranef_cov[group].to_numpy(), cov, rtol=1e-8, atol=1e-9)
        assert_equal(ranef[group].to_numpy()[zero], 0)
        assert_equal(ranef_cov[group].to_numpy()[zero], 0)
        fitted[model.row_indices[group]] += a @ mean
    assert_allclose(fittedvalues, fitted, rtol=1e-8)


@pytest.mark.parametrize("reml", [True, False])
@pytest.mark.parametrize("with_vc", [True, False])
@pytest.mark.parametrize("cov_re, vcomp", _singular_cases)
def test_score_hessian_singular_cov_numdiff(cov_re, vcomp, with_vc, reml):
    # The score and the Hessian at the boundary of the parameter space are the
    # derivatives of the log-likelihood. The score was computed with the
    # limit of an infinite variance and the Hessian of the fixed effects was
    # singular if the variance of the random intercept is 0.
    model = _singular_model(with_vc, use_sqrt=False)
    _prepare(model, reml)
    vc = vcomp if with_vc else np.empty(0)
    k_re2, k_fe = model.k_re2, model.k_fe
    rows, cols = np.tril_indices(model.k_re)

    def unpack(theta):
        c = np.zeros((model.k_re, model.k_re))
        c[rows, cols] = theta[:k_re2]
        c = c + np.tril(c, -1).T
        return c, theta[k_re2:]

    def ll_cov(theta):
        c, v = unpack(theta)
        return _dense_profile(model, None, c, v, reml)[0]

    theta0 = np.concatenate((cov_re[rows, cols], vc))
    h = 1e-5
    fd = np.zeros(len(theta0))
    for j in range(len(theta0)):
        e = np.zeros(len(theta0))
        e[j] = h
        fd[j] = (ll_cov(theta0 + e) - ll_cov(theta0 - e)) / (2 * h)
    params = MixedLMParams.from_components(cov_re=cov_re, vcomp=vc)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", SingularMatrixWarning)
        score = model.score(params)
    assert_allclose(score, fd, rtol=1e-5, atol=1e-6)

    # Hessian of the log-likelihood with the scale profiled out, with respect
    # to the fixed effects and the covariance parameters
    fe_params, _ = model.get_fe_params(cov_re, vc)

    def ll_all(theta):
        c, v = unpack(theta[k_fe:])
        return _dense_profile(model, theta[:k_fe], c, v, reml)[0]

    theta = np.concatenate((fe_params, theta0))
    m = len(theta)
    num_hess = np.zeros((m, m))
    h = 1e-3
    for i in range(m):
        for j in range(i + 1):
            ei, ej = np.zeros(m), np.zeros(m)
            ei[i], ej[j] = h, h
            f = [ll_all(theta + a * ei + b * ej) for a in (1, -1) for b in (1, -1)]
            num_hess[i, j] = num_hess[j, i] = (f[0] - f[1] - f[2] + f[3]) / (4 * h * h)
    params = MixedLMParams.from_components(
        fe_params=fe_params, cov_re=cov_re, vcomp=vc
    )
    hess, _ = model.hessian(params)
    assert_allclose(hess, num_hess, rtol=1e-4, atol=1e-3 * np.abs(hess).max())


@pytest.mark.parametrize("reml", [True, False])
@pytest.mark.parametrize("cov_re, vcomp", [(0.0, 0.5), (1.0, 0.0), (0.0, 0.0)])
def test_singular_variance_sparse(cov_re, vcomp, reml):
    # the degenerate directions are also dropped for sparse variance components
    cur_dir = Path(__file__).resolve().parent
    data = pd.read_csv(Path(cur_dir).joinpath("results", "pastes.csv"))
    kwds = {
        "groups": "batch",
        "re_formula": "1",
        "vc_formula": {"cask": "0 + cask"},
        "data": data,
    }
    cov_re, vcomp = np.array([[cov_re]]), np.array([vcomp])
    params = MixedLMParams.from_components(cov_re=cov_re, vcomp=vcomp)
    out = []
    for use_sparse in (False, True):
        model = MixedLM.from_formula("strength ~ 1", use_sparse=use_sparse, **kwds)
        if not use_sparse:
            dense_model = model
        _prepare(model, reml)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", SingularMatrixWarning)
            fe_params, _ = model.get_fe_params(cov_re, vcomp)
            scale = model.get_scale(fe_params, cov_re, vcomp)
            out.append((model.loglike(params), fe_params, scale))
    assert_allclose(out[1][0], out[0][0], rtol=1e-10)
    assert_allclose(out[1][1], out[0][1], rtol=1e-10)
    assert_allclose(out[1][2], out[0][2], rtol=1e-10)

    ll, scale = _dense_profile(dense_model, None, cov_re, vcomp, reml)
    assert_allclose(out[0][0], ll, rtol=1e-10)
    assert_allclose(out[0][2], scale, rtol=1e-10)


@pytest.mark.parametrize("use_sqrt", [True, False])
def test_loglike_score_before_fit(use_sqrt):
    # loglike and score are defined before fit is called. They raised
    # AttributeError, because only fit set the covariance penalty and the
    # pattern of the free parameters.
    vcomp = np.array([0.5, 1.5])
    for cov_re in (np.diag([0.0, 2.0]), np.array([[1.2, 0.3], [0.3, 0.8]])):
        model = _singular_model(True, use_sqrt=use_sqrt)
        params = MixedLMParams.from_components(cov_re=cov_re, vcomp=vcomp)
        ll, _ = _dense_profile(model, None, cov_re, vcomp, True)
        with warnings.catch_warnings():
            # the first covariance matrix is singular
            warnings.simplefilter("ignore", SingularMatrixWarning)
            assert_allclose(model.loglike(params), ll, rtol=1e-12)
    packed = params.get_packed(use_sqrt=use_sqrt)
    numeric_score = nd.approx_fprime(packed, model.loglike, centered=True)
    model = _singular_model(True, use_sqrt=use_sqrt)
    assert_allclose(model.score(packed), numeric_score, rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize("alpha", [0.0, 1.0, 40.0])
def test_fit_regularized_pandas(alpha):
    # GH 8902: fit_regularized used the pandas output of the unpenalized fit
    # and failed for models created from pandas data or formulas
    rng = np.random.default_rng(8902)
    exog = rng.standard_normal((200, 3))
    groups = np.repeat(np.arange(50), 4)
    endog = (
        exog[:, 0]
        - exog[:, 2]
        + np.repeat(rng.standard_normal(50), 4)
        + rng.standard_normal(200)
    )
    data = pd.DataFrame(exog, columns=["x0", "x1", "x2"])
    data["y"] = endog
    data["g"] = groups

    res = MixedLM(endog, exog, groups).fit_regularized(alpha=alpha)
    model = MixedLM.from_formula("y ~ 0 + x0 + x1 + x2", data, groups="g")
    res_pd = model.fit_regularized(alpha=alpha)

    assert isinstance(res_pd.fe_params, pd.Series)
    assert list(res_pd.fe_params.index) == ["x0", "x1", "x2"]
    assert isinstance(res_pd.cov_re, pd.DataFrame)
    assert_allclose(np.asarray(res_pd.fe_params), res.fe_params)
    assert_allclose(np.asarray(res_pd.params), res.params)
    assert_allclose(np.asarray(res_pd.bse), res.bse)
    assert_allclose(np.asarray(res_pd.cov_re), res.cov_re)
    assert_allclose(res_pd.scale, res.scale)
    if alpha == 40.0:
        # x1 is set to zero by the penalty and has no standard error
        assert res_pd.fe_params["x1"] == 0.0
        assert np.isnan(res_pd.bse["x1"])
    summ = res_pd.summary()
    assert "x1" in summ.as_text()


@pytest.mark.parametrize("dtype", ["Float64", "Int64"])
@pytest.mark.parametrize("container", ["frame", "series"])
def test_exog_re_nullable(container, dtype):
    # exog_re of a pandas nullable dtype became an object array and
    # fit raised a casting error in numpy.linalg.solve (xref GH 7978)
    rng = np.random.default_rng(7978)
    n_groups, n_per_group = 20, 5
    n = n_groups * n_per_group
    groups = np.repeat(np.arange(n_groups), n_per_group)
    exog = pd.DataFrame({"const": np.ones(n), "x": rng.standard_normal(n)})
    z = rng.integers(-3, 4, size=n)
    re_slope = rng.standard_normal(n_groups)[groups]
    endog = exog["x"] + re_slope * z + rng.standard_normal(n)
    exog_re = pd.DataFrame({"const": np.ones(n, dtype=int), "z": z})
    if container == "series":
        exog_re = exog_re["z"]
    ref = MixedLM(endog, exog, groups, exog_re=exog_re.astype(float))
    model = MixedLM(endog, exog, groups, exog_re=exog_re.astype(dtype))
    assert model.exog_re.dtype == np.float64
    assert_allclose(model.exog_re, ref.exog_re, rtol=1e-12)
    res = model.fit()
    res_ref = ref.fit()
    assert_allclose(res.params, res_ref.params, rtol=1e-8)
    assert_allclose(res.llf, res_ref.llf, rtol=1e-10)


def test_fit_regularized_invalid_method_and_no_iterations():
    rng = np.random.default_rng(1331)
    groups = np.repeat(np.arange(30), 4)
    exog = rng.standard_normal((120, 3))
    endog = exog[:, 0] + np.repeat(rng.standard_normal(30), 4)
    endog += rng.standard_normal(120)
    model = MixedLM(endog, exog, groups)
    with pytest.raises(ValueError, match="Invalid regularization method"):
        model.fit_regularized(method="l2")
    # without coordinate descent iterations the fixed effects are those of the
    # unpenalized fit, whatever the penalty
    res = model.fit()
    res_reg = model.fit_regularized(alpha=100.0, maxit=0)
    assert_allclose(res_reg.fe_params, res.fe_params, rtol=1e-12)
    assert_allclose(res_reg.cov_re, res.cov_re, rtol=1e-12)
    # "L1" is the same method as "l1"
    res_l1 = model.fit_regularized(method="L1", alpha=10.0)
    res_l1_lower = model.fit_regularized(method="l1", alpha=10.0)
    assert_allclose(res_l1.fe_params, res_l1_lower.fe_params, rtol=1e-12)
    assert np.any(np.abs(res_l1.fe_params - res.fe_params) > 1e-3)


def _missing_data(pandas):
    rng = np.random.default_rng(7978)
    n_groups, n_per_group = 20, 6
    n = n_groups * n_per_group
    groups = np.repeat(np.arange(n_groups), n_per_group)
    exog = np.column_stack([np.ones(n), rng.standard_normal(n)])
    exog_re = np.column_stack([np.ones(n), rng.standard_normal(n)])
    re = rng.standard_normal((n_groups, 2))[groups]
    endog = exog[:, 1] + np.sum(exog_re * re, axis=1) + rng.standard_normal(n)
    endog[[3, 50]] = np.nan
    exog[17, 1] = np.nan
    exog_re[90, 1] = np.nan
    if pandas:
        endog = pd.Series(endog, name="y")
        exog = pd.DataFrame(exog, columns=["const", "x"])
        exog_re = pd.DataFrame(exog_re, columns=["re0", "re1"])
        groups = pd.Series(groups, name="g")
    keep = ~(
        np.isnan(np.asarray(endog))
        | np.isnan(np.asarray(exog)).any(1)
        | np.isnan(np.asarray(exog_re)).any(1)
    )
    return endog, exog, exog_re, groups, keep


@pytest.mark.parametrize("pandas", [False, True])
@pytest.mark.parametrize("use_exog_re", [False, True])
def test_missing_drop(pandas, use_exog_re):
    # GH 7978: missing="drop" did not drop the rows of groups and exog_re
    endog, exog, exog_re, groups, keep = _missing_data(pandas)
    if not use_exog_re:
        exog_re = None
        keep = ~(np.isnan(np.asarray(endog)) | np.isnan(np.asarray(exog)).any(1))

    def subset(x):
        if x is None:
            return None
        return x[keep] if isinstance(x, np.ndarray) else x.loc[keep]

    model = MixedLM(endog, exog, groups, exog_re=exog_re, missing="drop")
    model_cc = MixedLM(subset(endog), subset(exog), subset(groups), subset(exog_re))
    assert_equal(model.nobs, keep.sum())
    assert_equal(model.n_groups, model_cc.n_groups)
    assert_equal(model.exog_re.shape, model_cc.exog_re.shape)

    res = model.fit()
    res_cc = model_cc.fit()
    assert_allclose(res.params, res_cc.params, rtol=1e-8)
    assert_allclose(res.bse, res_cc.bse, rtol=1e-6)
    assert_allclose(res.llf, res_cc.llf, rtol=1e-10)
    if pandas:
        assert_equal(list(res.params.index), list(res_cc.params.index))


def test_missing_drop_exog_vc():
    # exog_vc is split by groups and cannot be used with dropped rows
    endog, exog, _, groups, _ = _missing_data(False)
    vc_mats = [np.ones((6, 1)) for _ in range(20)]
    vc_colnames = [["vc0"] for _ in range(20)]
    exog_vc = VCSpec(["vc0"], [vc_colnames], [vc_mats])
    with pytest.raises(ValueError, match="exog_vc"):
        MixedLM(endog, exog, groups, exog_vc=exog_vc, missing="drop")
    # without missing values, missing="drop" does not drop anything
    endog = np.nan_to_num(endog)
    exog = np.nan_to_num(exog)
    model = MixedLM(endog, exog, groups, exog_vc=exog_vc, missing="drop")
    assert_equal(model.nobs, 120)


def _grouped_data():
    # 25 groups of 10 with a random intercept, a random slope for z and a
    # random coefficient for c, so that all random effects are identified
    rng = np.random.default_rng(11295)
    n_groups, n_per_group = 25, 10
    n = n_groups * n_per_group
    group = np.repeat(np.arange(n_groups), n_per_group)
    x, z, c = rng.standard_normal((3, n))
    b = rng.standard_normal((n_groups, 3)) * np.array([1.0, 0.7, 0.7])
    y = 1.0 + 0.5 * x + b[group, 0] + b[group, 1] * z + b[group, 2] * c
    y += rng.standard_normal(n)
    return pd.DataFrame(
        {"y": y, "const": 1.0, "x": x, "z": z, "c": c, "g": group.astype(float)},
        index=[f"r{i}" for i in range(n)],
    )


def _set_missing(df, where, cols):
    # where is a column (three rows in different groups), "all" (one row in
    # each of the four cols) or "empty_group" (all rows of group 4, with the
    # missing values spread over cols)
    df = df.copy()
    if where == "empty_group":
        rows = np.flatnonzero(df["g"] == 4)
        pairs = [(row, cols[i % len(cols)]) for i, row in enumerate(rows)]
    elif where == "all":
        pairs = list(zip([7, 52, 133, 201], cols, strict=True))
    else:
        pairs = [(row, where) for row in (7, 52, 133)]
    for row, col in pairs:
        df.iloc[row, df.columns.get_loc(col)] = np.nan
    return df


def _init_args(df, kind):
    # endog, exog, groups and exog_re (intercept and slope) of MixedLM
    endog, exog, groups, exog_re = (
        df["y"],
        df[["x", "const"]],
        df["g"],
        df[["const", "z"]],
    )
    if kind == "numpy":
        return tuple(np.asarray(a) for a in (endog, exog, groups, exog_re))
    if kind == "nullable":
        return (
            endog.astype("Float64"),
            exog.astype("Float64"),
            groups.astype("Int64"),
            exog_re.astype("Float64"),
        )
    return endog, exog, groups, exog_re


def _assert_same_fit(res, ref, pandas=True):
    # The model fitted with missing="drop" and the model fitted to the
    # complete cases have the same data in the same order, so everything
    # is equal up to the rounding of the linear algebra.
    assert res.nobs == ref.nobs
    assert res.model.n_groups == ref.model.n_groups
    assert list(res.random_effects) == list(ref.random_effects)
    for name in ("params", "bse", "cov_re", "fittedvalues", "resid"):
        assert_allclose(
            np.asarray(getattr(res, name)), np.asarray(getattr(ref, name)), rtol=1e-8
        )
    assert_allclose(res.llf, ref.llf, rtol=1e-10)
    assert_allclose(res.scale, ref.scale, rtol=1e-8)
    for key, value in ref.random_effects.items():
        assert_allclose(
            np.asarray(res.random_effects[key]), np.asarray(value), rtol=1e-8
        )
    if pandas:
        # the rows that were dropped are also dropped from the index
        assert list(res.params.index) == list(ref.params.index)
        assert list(res.fittedvalues.index) == list(ref.fittedvalues.index)
        assert list(res.resid.index) == list(ref.resid.index)


@pytest.mark.parametrize("where", ["y", "x", "g", "z", "all", "empty_group"])
@pytest.mark.parametrize("kind", ["numpy", "pandas", "nullable"])
def test_missing_drop_complete_cases(kind, where):
    # Every input that is dropped by row must give the model of the
    # complete cases, also if the missing value is in groups or exog_re.
    # With "empty_group" no row of the group is left.
    df = _set_missing(_grouped_data(), where, ["y", "x", "g", "z"])
    clean = df.dropna()
    assert len(clean) < len(df)
    endog, exog, groups, exog_re = _init_args(df, kind)
    model = MixedLM(endog, exog, groups, exog_re=exog_re, missing="drop")
    assert model.nobs == len(clean)
    assert model.n_groups == clean["g"].nunique()
    endog, exog, groups, exog_re = _init_args(clean, "pandas")
    ref = MixedLM(endog, exog, groups, exog_re=exog_re)
    res = model.fit()
    res_ref = ref.fit()
    _assert_same_fit(res, res_ref, pandas=kind != "numpy")


@pytest.mark.parametrize("where", [None, "y", "x", "g", "z"])
@pytest.mark.parametrize("kind", ["numpy", "pandas", "nullable"])
def test_missing_raise_every_input(kind, where):
    df = _grouped_data()
    if where is not None:
        df = _set_missing(df, where, [where])
    endog, exog, groups, exog_re = _init_args(df, kind)
    if where is None:
        model = MixedLM(endog, exog, groups, exog_re=exog_re, missing="raise")
        assert model.nobs == len(df)
    else:
        with pytest.raises(MissingDataError, match="NaN"):
            MixedLM(endog, exog, groups, exog_re=exog_re, missing="raise")


@pytest.mark.parametrize("where", ["y", "x", "g", "z"])
def test_missing_drop_exog_vc_every_input(where):
    # whichever input has the missing value, the rows of exog_vc cannot be
    # dropped, from_formula is used to drop them
    df = _set_missing(_grouped_data(), where, [where])
    endog, exog, groups, exog_re = _init_args(df, "pandas")
    mats = [np.ones((10, 1)) for _ in range(25)]
    exog_vc = VCSpec(["vc0"], [[["vc0"] for _ in mats]], [mats])
    with pytest.raises(ValueError, match="exog_vc"):
        MixedLM(
            endog, exog, groups, exog_re=exog_re, exog_vc=exog_vc, missing="drop"
        )


_VC = {"a": "0 + c"}
_FORMULA_SPECS = [
    # re_formula, vc_formula, the variables that are in the formulas
    (None, None, ["y", "x", "g"]),
    ("1", None, ["y", "x", "g"]),
    (None, _VC, ["y", "x", "g", "c"]),
    ("1 + z", _VC, ["y", "x", "g", "z", "c"]),
]
_FORMULA_CASES = [
    pytest.param(re, vc, where, "float", id=f"{re}-{bool(vc)}-{where}-float")
    for re, vc, cols in _FORMULA_SPECS
    for where in [*cols, "empty_group"]
]
_FORMULA_CASES += [
    pytest.param(re, vc, where, "nullable", id=f"{re}-{bool(vc)}-{where}-nullable")
    for re, vc, cols in _FORMULA_SPECS[-1:]
    for where in [*cols, "empty_group"]
]


@pytest.mark.parametrize("re_formula, vc_formula, where, dtype", _FORMULA_CASES)
def test_from_formula_missing_drop_complete_cases(
    re_formula, vc_formula, where, dtype
):
    # The variance components are split by group, so their rows must be
    # dropped before they are split. The variables of the formulas are
    # y, x, g, z (random slope) and c (variance component).
    cols = ["y", "x", "g"]
    cols += ["z"] if re_formula and "z" in re_formula else []
    cols += ["c"] if vc_formula else []
    df = _set_missing(_grouped_data(), where, cols)
    clean = df.dropna()
    assert len(clean) < len(df)
    if dtype == "nullable":
        df = df.astype("Float64").astype({"g": "Int64"})
    kwargs = {"groups": "g", "re_formula": re_formula, "vc_formula": vc_formula}
    model = MixedLM.from_formula("y ~ x", df, missing="drop", **kwargs)
    ref = MixedLM.from_formula("y ~ x", clean, **kwargs)
    assert model.nobs == len(clean)
    assert model.n_groups == clean["g"].nunique()
    if vc_formula:
        sizes = [len(mat) for mat in model.exog_vc.mats[0]]
        assert sizes == [len(mat) for mat in ref.exog_vc.mats[0]]
    res = model.fit()
    res_ref = ref.fit()
    _assert_same_fit(res, res_ref)


def test_from_formula_missing_drop_formula_variables_only():
    # only the variables of the formulas decide which rows are dropped: the
    # missing values in the unused columns "unused" and "c" are kept
    df = _grouped_data()
    df["w"] = 1.0 + df["z"].abs()
    df["unused"] = np.nan
    df.loc["r7", "w"] = np.nan
    df.loc["r52", "x"] = np.nan
    df.loc["r133", "c"] = np.nan
    formula = "y ~ np.log(w) + I(x ** 2)"
    model = MixedLM.from_formula(formula, df, groups="g", missing="drop")
    assert model.nobs == len(df) - 2
    ref = MixedLM.from_formula(formula, df.drop(index=["r7", "r52"]), groups="g")
    _assert_same_fit(model.fit(), ref.fit())


@pytest.mark.parametrize("groups_as", ["ndarray", "series", "list"])
def test_from_formula_missing_drop_groups_not_in_data(groups_as):
    # groups that are not a column of data are dropped like the rows of data
    df = _set_missing(_grouped_data(), "g", ["g"])
    df.loc["r88", "y"] = np.nan
    clean = df.dropna()
    convert = {"ndarray": np.asarray, "series": lambda s: s, "list": list}[groups_as]
    kwargs = {"vc_formula": _VC, "re_formula": "1 + z"}
    model = MixedLM.from_formula(
        "y ~ x",
        df.drop(columns="g"),
        groups=convert(df["g"]),
        missing="drop",
        **kwargs,
    )
    ref = MixedLM.from_formula(
        "y ~ x", clean.drop(columns="g"), groups=clean["g"].to_numpy(), **kwargs
    )
    assert model.nobs == len(clean)
    _assert_same_fit(model.fit(), ref.fit())


@pytest.mark.parametrize("method", ["l1", "l2"])
def test_fit_regularized_start_params(method):
    # start_params was ignored. Without optimization (do_cg=False) the
    # covariance parameters are the starting values.
    rng = np.random.default_rng(1347)
    groups = np.repeat(np.arange(30), 4)
    exog = rng.standard_normal((120, 2))
    endog = exog[:, 0] + np.repeat(rng.standard_normal(30), 4)
    endog += rng.standard_normal(120)
    model = MixedLM(endog, exog, groups)
    penalty = "l1" if method == "l1" else penalties.L2()
    start = MixedLMParams.from_components(np.zeros(2), cov_re=np.array([[0.3]]))
    for start_params in (start, np.array([np.sqrt(0.3)])):
        with warnings.catch_warnings():
            # the starting values are not the estimates
            warnings.simplefilter("ignore", ConvergenceWarning)
            res = model.fit_regularized(
                start_params=start_params, method=penalty, alpha=0.0, do_cg=False
            )
        assert_allclose(res.cov_re_unscaled, [[0.3]], rtol=1e-12)
        ll, scale = _dense_profile(model, None, np.array([[0.3]]), np.empty(0), True)
        assert_allclose(res.scale, scale, rtol=1e-10)


@pytest.mark.parametrize(
    "cov_re, vcomp", [(0.0, None), (0.0, 0.0), (0.5, 0.0), (0.5, 0.3), (0.0, 0.3)]
)
def test_fit_regularized_variances_dense(cov_re, vcomp):
    # The L1 penalized fixed effects minimize
    # (y - X b)' V^{-1} (y - X b) + alpha * |b|_1, where V is the covariance
    # of the observations at the variances of the unpenalized fit, which are
    # fixed here by `free`. With the whitened data this is the elastic net of
    # OLS with L1_wt=1 and alpha / (2 * nobs). A singular cov_re raised an
    # AttributeError and a variance component of zero gave a RuntimeWarning.
    rng = np.random.default_rng(1385)
    groups = np.repeat(np.arange(30), 4)
    exog = rng.standard_normal((120, 3))
    endog = exog @ [1.0, 0.2, -0.5] + np.repeat(rng.standard_normal(30), 4)
    endog += rng.standard_normal(120)
    data = pd.DataFrame(exog, columns=["x0", "x1", "x2"])
    data["y"], data["g"], data["h"] = endog, groups, np.tile([0, 0, 1, 1], 30)
    kwds = {"re_formula": "1"}
    if vcomp is not None:
        kwds["vc_formula"] = {"h": "0 + C(h)"}
    model = MixedLM.from_formula("y ~ 0 + x0 + x1 + x2", data, groups="g", **kwds)
    cov_re = np.array([[cov_re]])
    vcomp = np.empty(0) if vcomp is None else np.array([vcomp])
    start = MixedLMParams.from_components(np.zeros(3), cov_re=cov_re, vcomp=vcomp)
    free = MixedLMParams.from_components(
        np.ones(3), cov_re=np.zeros((1, 1)), vcomp=np.zeros_like(vcomp)
    )
    alpha = 80.0
    kwds = {"start_params": start, "free": free, "alpha": alpha, "ptol": 1e-12}
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        if np.any(np.r_[cov_re.ravel(), vcomp] == 0):
            # the variances are on the boundary of the parameter space
            warnings.filterwarnings("ignore", "The MLE may be on the boundary")
            with pytest.warns(SingularMatrixWarning):
                res = model.fit_regularized(**kwds)
        else:
            res = model.fit_regularized(**kwds)
    assert_allclose(res.cov_re_unscaled, cov_re, rtol=1e-15)

    # whitened data, V = scale * V0 at the scale of the unpenalized fit
    scale = _dense_profile(model, None, cov_re, vcomp, True)[1]
    wendog, wexog = [], []
    for group_ix, _ in enumerate(model.group_labels):
        z = model.exog_re_li[group_ix]
        v0 = np.eye(len(z)) + z @ cov_re @ z.T
        if len(vcomp) > 0:
            mat = model.exog_vc.mats[0][group_ix]
            v0 += vcomp[0] * mat @ mat.T
        w = np.linalg.cholesky(np.linalg.inv(scale * v0)).T
        wendog.append(w @ model.endog_li[group_ix])
        wexog.append(w @ model.exog_li[group_ix])
    lasso = OLS(np.concatenate(wendog), np.concatenate(wexog)).fit_regularized(
        alpha=alpha / (2 * 120), L1_wt=1.0, cnvrg_tol=1e-12
    )
    assert np.sum(lasso.params == 0) >= 1
    assert_allclose(res.fe_params, lasso.params, rtol=1e-6, atol=1e-10)


@pytest.mark.parametrize("reml", [True, False])
@pytest.mark.parametrize("with_vc", [True, False])
@pytest.mark.parametrize("flip", [1.0, -1.0])
def test_score_negative_sqrt_numdiff(flip, with_vc, reml):
    # The optimizer can step to negative entries of the Cholesky factor.
    model = _singular_model(with_vc)
    _prepare(model, reml)
    signed_params = flip * np.array([-0.8, 0.3, 1.2])
    if with_vc:
        signed_params = np.concatenate((signed_params, flip * np.array([0.7, -1.1])))
    numeric_score = nd.approx_fprime(signed_params, model.loglike, centered=True)
    assert_allclose(model.score(signed_params), numeric_score, rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize("use_sqrt", [True, False])
def test_score_keeps_params(use_sqrt):
    # score with profile_fe=True replaced the fixed effects of the
    # MixedLMParams that was passed by their GLS estimates, so that a later
    # loglike(params, profile_fe=False) gave another value
    model = _singular_model(True, use_sqrt=use_sqrt)
    _prepare(model, True)
    fe_params = np.array([1.0, -1.0, 0.5])
    params = MixedLMParams.from_components(
        fe_params.copy(), cov_re=np.array([[1.2, 0.3], [0.3, 0.8]]), vcomp=np.ones(2)
    )
    ll = model.loglike(params, profile_fe=False)
    score = model.score(params)
    assert_equal(params.fe_params, fe_params)
    assert_allclose(model.loglike(params, profile_fe=False), ll, rtol=1e-15)
    packed = params.get_packed(use_sqrt=use_sqrt)
    assert_allclose(score, model.score(packed), rtol=1e-12)


@pytest.mark.parametrize("with_vc", [True, False])
def test_score_singular_cov_warns(with_vc):
    # Profiling the fixed effects at a singular covariance matrix warns
    model = _singular_model(with_vc)
    _prepare(model, True)
    params = np.zeros(5 if with_vc else 3)
    with pytest.warns(SingularMatrixWarning, match="covariance is singular"):
        model.score(params)
    params[[0, 2]] = 1.0
    if with_vc:
        params[3:] = 1.0
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        model.score(params)


@pytest.mark.parametrize("use_sqrt", [True, False])
@pytest.mark.parametrize("profile_fe", [True, False])
def test_loglike_score_penalized(profile_fe, use_sqrt):
    # The penalties are subtracted from the log-likelihood: the PSD penalty
    # -w * log det(cov_re) and, if the fixed effects are not profiled out, the
    # L2 penalty on them. The score is their derivative.
    model = _singular_model(True, use_sqrt=use_sqrt)
    cov_pen = penalties.PSD(0.7)
    fe_pen = None if profile_fe else penalties.L2(weights=np.array([0.0, 0.5, 2.0]))
    cov_re = np.array([[1.2, 0.3], [0.3, 0.8]])
    vcomp = np.array([0.5, 1.5])
    fe_params = np.array([1.0, 2.0, -0.5])
    params = MixedLMParams.from_components(fe_params, cov_re=cov_re, vcomp=vcomp)
    _prepare(model, True)
    ll0 = model.loglike(params, profile_fe=profile_fe)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        model.fit(do_cg=False, cov_pen=cov_pen)
    # fit does not keep the penalties on the model, loglike uses the ones
    # that are set on the model
    model.cov_pen = cov_pen
    model.fe_pen = fe_pen
    ll = model.loglike(params, profile_fe=profile_fe)
    pen = -0.7 * np.linalg.slogdet(cov_re)[1]
    if not profile_fe:
        pen += 0.5 * 2.0**2 + 2.0 * 0.5**2
    assert_allclose(ll, ll0 - pen, rtol=1e-12)

    loglike = loglike_function(model, profile_fe=profile_fe, has_fe=not profile_fe)
    params_vec = params.get_packed(use_sqrt=use_sqrt, has_fe=not profile_fe)
    numeric_score = nd.approx_fprime(params_vec, loglike, centered=True)
    score = model.score(params, profile_fe=profile_fe)
    assert_allclose(-score, numeric_score, rtol=1e-6, atol=1e-6)


def test_fit_settings_not_kept():
    # fit left reml, cov_pen and free on the model, so that later loglike,
    # score and hessian calls, and llf of the results of an earlier fit,
    # used the settings of the last fit
    model = _fit_options_model()
    fresh = _fit_options_model()
    cov_re = np.array([[1.2, 0.3], [0.3, 0.8]])
    params = MixedLMParams.from_components(np.zeros(2), cov_re=cov_re)
    # a penalty on the fixed effects set on the model is not used by fit and
    # is kept
    fe_pen = penalties.L2()
    model.fe_pen = fe_pen
    res_reml = model.fit()
    free = MixedLMParams.from_components(np.ones(2), cov_re=np.eye(2))
    cov_pen = penalties.PSD(0.7)
    res_ml = model.fit(reml=False, cov_pen=cov_pen, free=free)
    assert model.reml is True
    assert model.cov_pen is None
    assert model._freepat is None
    assert model.fe_pen is fe_pen
    model.fe_pen = None
    res_fresh = fresh.fit()
    assert_allclose(res_reml.params, res_fresh.params, rtol=1e-10)
    assert_allclose(model.loglike(params), fresh.loglike(params), rtol=1e-13)
    assert_allclose(model.score(params), fresh.score(params), rtol=1e-13)
    assert_allclose(model.hessian(params)[0], fresh.hessian(params)[0], rtol=1e-13)

    # llf of each fit with its own settings
    empty = np.empty(0)
    ll, _ = _dense_profile(model, None, res_reml.cov_re_unscaled, empty, True)
    assert_allclose(res_reml.llf, ll, rtol=1e-10)
    cov_re_ml = res_ml.cov_re_unscaled
    assert cov_re_ml[0, 1] == 0
    ll, _ = _dense_profile(model, None, cov_re_ml, empty, False)
    ll -= -0.7 * np.linalg.slogdet(cov_re_ml)[1]
    assert_allclose(res_ml.llf, ll, rtol=1e-10)

    # the standard errors of the variances of results without the stored
    # covariance (pickled by statsmodels 0.15) use the settings of the fit
    res_ml2 = model.fit(reml=False)
    bse_re = res_ml2.bse_re
    del res_ml2._results._cov_vparams
    del res_ml2._results._cache["bse_re"]
    assert_allclose(res_ml2.bse_re, bse_re, rtol=1e-10)
    res_reg = model.fit_regularized(alpha=1.0, reml=False, cov_pen=cov_pen)
    assert res_reg.cov_pen is cov_pen
    fe_params = np.asarray(res_reg.fe_params)
    cov_re_reg = res_reg.cov_re_unscaled
    _, scale = _dense_profile(model, fe_params, cov_re_reg, empty, False)
    assert_allclose(res_reg.scale, scale, rtol=1e-10)


@pytest.mark.parametrize("case", sorted(mixedlm_optimum_r_results.mixedlm_optimum))
def test_fit_reaches_lme4_optimum_random_slope_vc(case):
    # The Cholesky factor of a random slope and the square roots of variance
    # components are the parameters whose signs the optimizer can flip.
    # Data, lme4 code and reference values: results/generate_mixedlm_optimum.py,
    # mixedlm_optimum.R and mixedlm_optimum_r_results.py (lme4 2.1.0, and
    # 2.0.6 prints the same values). The log-likelihood is flat near the
    # optimum, so the covariance parameters are compared with atol=1e-4 and
    # rtol=1e-3. For 66 of 160 simulated fits with an interior optimum (not
    # singular in lme4) the largest difference from lme4 was 5.8e-5 for the
    # covariance parameters (3e-5 for these four cases), 1.5e-5 relative for
    # the fixed effects, 2.3e-5 relative for the scale and 5.6e-8 for llf.
    ref = mixedlm_optimum_r_results.mixedlm_optimum[case]
    data = pd.read_csv(cur_dir.joinpath("results", "mixedlm_optimum.csv"))
    data = data[data["case"] == case]
    if case.startswith("slope"):
        kwargs = {"re_formula": "~x"}
    else:
        kwargs = {"re_formula": "0", "vc_formula": {"a": "0 + x", "b": "0 + z"}}
    model = MixedLM.from_formula("y ~ x + z", data, groups="g", **kwargs)
    res = model.fit(reml=case.endswith("_reml"))
    assert res.converged
    assert_allclose(res.llf, ref["llf"], rtol=0, atol=1e-5)
    assert_allclose(res.fe_params, ref["fe_params"], rtol=1e-4)
    assert_allclose(res.scale, ref["scale"], rtol=1e-4)
    if case.startswith("slope"):
        assert_allclose(res.cov_re, ref["cov_re"], rtol=1e-3, atol=1e-4)
    else:
        assert_allclose(res.vcomp, ref["vcomp"], rtol=1e-3, atol=1e-4)


@pytest.mark.parametrize("reml", [True, False])
def test_fit_no_fixed_effects_lme4(reml):
    # A model without fixed effects, REML is the same as ML. lme4 2.1.0 on the
    # data below written to a csv file:
    # m <- lmer(y ~ 0 + (1 | g), d, REML = reml)
    # VarCorr(m)$g[1], sigma(m)^2, logLik(m), ranef(m)$g[[1]], fitted(m)
    rng = np.random.default_rng(5150)
    groups = np.repeat(np.arange(10), 5)
    y = rng.normal(size=10)[groups] + 0.5 * rng.normal(size=50)
    data = pd.DataFrame({"g": groups, "y": y})
    ranef = [
        1.252415534427908, -0.121557497948224, 2.019396688300826,
        1.064118062430006, -1.817086055056063, 0.682623856848374,
        -0.406448340150555, 0.308914024521568, -1.065658156715350,
        -0.895339097919804,
    ]
    model = MixedLM.from_formula("y ~ 0", data, groups="g")
    assert model.k_fe == 0
    res = model.fit(reml=reml)
    assert res.converged
    assert res.fe_params.shape == (0,)
    # the likelihood is flat near the optimum
    assert_allclose(res.llf, -58.573326839368534, rtol=0, atol=1e-6)
    assert_allclose(res.cov_re.iloc[0, 0], 1.338984402573707, rtol=1e-4)
    assert_allclose(res.scale, 0.330854549068922, rtol=1e-4)
    re = np.array([res.random_effects[k].iloc[0] for k in range(10)])
    assert_allclose(re, ranef, rtol=1e-4)
    assert_allclose(res.fittedvalues, np.repeat(ranef, 5), rtol=1e-4)

    # the log-likelihood, the scale and the Hessian at the estimates
    cov_re = res.cov_re_unscaled.to_numpy()
    ll, scale = _dense_profile(model, np.empty(0), cov_re, np.empty(0), reml)
    assert_allclose(res.llf, ll, rtol=1e-12)
    assert_allclose(model.get_scale(np.empty(0), cov_re, np.empty(0)), scale, rtol=1e-12)
    hess, sing = model.hessian(res.params_object)
    assert not sing

    def ll_cov(theta):
        return _dense_profile(model, np.empty(0), theta[:, None], np.empty(0), reml)[0]

    # central second difference, accurate to about 1e-6 relative here
    h = 1e-3
    num_hess = (ll_cov(cov_re[0] + h) - 2 * ll + ll_cov(cov_re[0] - h)) / h**2
    assert_allclose(hess, [[num_hess]], rtol=1e-4)


# lme4 2.1.0 on _intercept_data(seed), m <- lmer(y ~ x + (1 | g), d)
# fixef(m), VarCorr(m)$g[1], sigma(m)^2, logLik(m)
_lme4_intercept = {
    184: (
        [-0.0769799899850217, 0.962765244576289],
        2.42502545262947e-13,
        1.04509787461214,
        -70.0721021492391,
    ),
    188: (
        [0.0575399088590791, 1.11906890485877],
        0.0717892831028352,
        0.675942983975866,
        -61.9424579388422,
    ),
}


def _intercept_data(seed):
    rng = np.random.default_rng(seed)
    groups = np.repeat(np.arange(8), 6)
    data = pd.DataFrame({"g": groups, "x": rng.normal(size=48)})
    data["y"] = data["x"] + rng.normal(size=48) + 0.3 * rng.normal(size=8)[groups]
    return data


@pytest.mark.parametrize("seed", sorted(_lme4_intercept))
def test_fit_reaches_lme4_reml_optimum(seed):
    ref_fe_params, ref_cov_re, ref_scale, ref_llf = _lme4_intercept[seed]
    data = _intercept_data(seed)
    model = MixedLM.from_formula("y ~ x", data, groups=data["g"])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        res = model.fit()
    assert res.converged
    assert_allclose(res.llf, ref_llf, rtol=0, atol=1e-5)
    assert_allclose(res.cov_re.iloc[0, 0], ref_cov_re, rtol=1e-3, atol=1e-4)
    assert_allclose(res.scale, ref_scale, rtol=1e-4)
    assert_allclose(res.fe_params, ref_fe_params, rtol=1e-4)


def test_mixedlm_t_test_string():
    rng = np.random.default_rng(2900)
    groups = np.repeat(np.arange(20), 8)
    x = rng.normal(size=len(groups))
    y = 1 + 2 * x + rng.normal(size=20)[groups] + rng.normal(size=len(groups))
    exog = pd.DataFrame({"intercept": np.ones(len(groups)), "x": x})
    res = MixedLM(y, exog, groups).fit()

    contrast = res.t_test("x - intercept = 0.5", use_t=False, future_shape=True)
    weights = np.array([-1.0, 1.0])
    effect = weights @ np.asarray(res.fe_params)
    variance = weights @ np.asarray(res.cov_params())[:2, :2] @ weights
    assert_allclose(contrast.effect, [effect], rtol=1e-12)
    assert_allclose(contrast.sd, np.sqrt(variance), rtol=1e-12)
    assert_allclose(contrast.tvalue, (effect - 0.5) / np.sqrt(variance), rtol=1e-12)


def test_mixedlm_t_test_multiple_named_restrictions():
    rng = np.random.default_rng(2901)
    group = np.repeat(np.arange(24), 12)
    batch = np.repeat(np.arange(72), 4)
    x = rng.normal(size=group.size)
    y = (
        1 + 2 * x + rng.normal(size=24)[group]
        + rng.normal(size=72)[batch] + rng.normal(size=group.size)
    )
    data = pd.DataFrame({"y": y, "x": x, "group": group, "batch": batch})
    res = MixedLM.from_formula(
        "y ~ x", data, groups="group", re_formula="1",
        vc_formula={"batch": "0 + C(batch)"},
    ).fit()
    assert res.k_vc == 1
    assert res.converged

    weights = np.array([[0.0, 1.0], [-1.0, 1.0]])
    null = np.array([0.0, 0.5])
    effect = weights @ np.asarray(res.fe_params)
    covariance = np.asarray(res.cov_params())[:res.k_fe, :res.k_fe]
    sd = np.sqrt(np.diag(weights @ covariance @ weights.T))

    for restrictions in ("x = 0, x - Intercept = 0.5", ["x = 0", "x - Intercept = 0.5"]):
        contrast = res.t_test(restrictions, use_t=True)
        assert_allclose(contrast.effect, effect, rtol=1e-12)
        assert_allclose(contrast.sd, sd, rtol=1e-12)
        assert_allclose(contrast.tvalue, (effect - null) / sd, rtol=1e-12)

    numeric = res.t_test(weights, use_t=True)
    assert_allclose(numeric.effect, effect, rtol=1e-12)
    assert_allclose(numeric.sd, sd, rtol=1e-12)
    assert_allclose(numeric.tvalue, effect / sd, rtol=1e-12)

    if FormulaManager().engine == "patsy":
        from patsy import PatsyError

        error = PatsyError
    else:
        error = KeyError
    with pytest.raises(error, match="missing_coef"):
        res.t_test("x = 0, missing_coef = 0")


@pytest.fixture(scope="module")
def t_test_res():
    rng = np.random.default_rng(11331)
    groups = np.repeat(np.arange(20), 8)
    x = rng.normal(size=len(groups))
    y = 1 + 2 * x + rng.normal(size=20)[groups] + rng.normal(size=len(groups))
    exog = pd.DataFrame({"Intercept": np.ones(len(groups)), "x": x})
    return MixedLM(y, exog, groups).fit()


_ONE = ([[0.0, 1.0]], [0.0])
_TWO = ([[0.0, 1.0], [-1.0, 1.0]], [0.0, 0.5])
_TWO_ZERO = ([[0.0, 1.0], [-1.0, 1.0]], [0.0, 0.0])
_DIFF = ([[-1.0, 1.0]], [0.0])


@pytest.mark.parametrize(
    "r_matrix, restrictions",
    [
        ("x = 0", _ONE),
        ("x = 0, x - Intercept = 0.5", _TWO),
        (["x = 0", "x - Intercept = 0.5"], _TWO),
        (("x = 0", "x - Intercept = 0.5"), _TWO),
        (["x = 0"], _ONE),
        (np.array([[0.0, 1.0], [-1.0, 1.0]]), _TWO_ZERO),
        ([[0.0, 1.0], [-1.0, 1.0]], _TWO_ZERO),
        (np.array([-1.0, 1.0]), _DIFF),
        ([-1, 1], _DIFF),
        ((-1, 1), _DIFF),
        (pd.Series([-1.0, 1.0]), _DIFF),
        (pd.DataFrame([[0.0, 1.0], [-1.0, 1.0]]), _TWO_ZERO),
        (((0, 1), (-1, 1)), _TWO_ZERO),
        ((np.array([[0.0, 1.0]]), 0.0), _ONE),
        ((np.array([[0.0, 1.0], [-1.0, 1.0]]), np.array([0.0, 0.5])), _TWO),
        (([[0.0, 1.0], [-1.0, 1.0]], [0.0, 0.5]), _TWO),
        ((np.array([0.0, 1.0]), 0.0), _ONE),
        (([0.0, 1.0], [0.0]), _ONE),
    ],
    ids=[
        "string",
        "comma-string",
        "list",
        "tuple",
        "list-one",
        "array-2d",
        "list-2d",
        "array-1d",
        "list-1d",
        "tuple-1d",
        "series-1d",
        "frame-2d",
        "tuple-of-rows",
        "r-q-scalar",
        "r-q-array",
        "r-q-lists",
        "r-q-1d",
        "r-q-1d-list",
    ],
)
def test_mixedlm_t_test_input_forms(t_test_res, r_matrix, restrictions):
    # The forms of r_matrix all test R b = q and give the same results as the
    # restriction computed from the fixed effects and their covariance.
    weights, null = (np.array(v) for v in restrictions)
    res = t_test_res
    effect = weights @ np.asarray(res.fe_params)
    cov = np.asarray(res.cov_params())[: res.k_fe, : res.k_fe]
    sd = np.sqrt(np.diag(weights @ cov @ weights.T))

    contrast = res.t_test(r_matrix, use_t=True, future_shape=True)
    assert_allclose(np.ravel(contrast.effect), effect, rtol=1e-12)
    assert_allclose(contrast.sd, sd, rtol=1e-12)
    assert_allclose(contrast.tvalue, (effect - null) / sd, rtol=1e-12)


@pytest.mark.parametrize(
    "r_matrix, error, message",
    [
        ("", ValueError, "empty restriction"),
        ("   ", ValueError, "empty restriction"),
        (["x = 0", ""], ValueError, "empty restriction"),
        (("x = 0", " "), ValueError, "empty restriction"),
        ([], ValueError, "must not be empty"),
        (np.zeros((0, 2)), ValueError, "must not be empty"),
        (["x = 0", 5], TypeError, r"r_matrix\[1\] must be a string"),
        ([5, "x = 0"], TypeError, r"r_matrix\[0\] must be a string"),
        (("x = 0", 0), TypeError, r"r_matrix\[1\] must be a string"),
        ([["x = 0"]], ValueError, "could not convert string to float"),
        (None, TypeError, "r_matrix must be array_like, not None"),
        (np.zeros((1, 2, 1)), ValueError, "r_matrix must have ndim <= 2"),
        (np.zeros((1, 3)), ValueError, "should have 2 columns"),
        (np.ones(3), ValueError, "should have 2 columns"),
    ],
    ids=[
        "empty-string",
        "blank-string",
        "empty-in-list",
        "blank-in-tuple",
        "empty-list",
        "empty-array",
        "number-after-string",
        "number-before-string",
        "number-in-tuple",
        "nested-string",
        "none",
        "three-dim",
        "wrong-columns-2d",
        "wrong-columns-1d",
    ],
)
def test_mixedlm_t_test_invalid_r_matrix(t_test_res, r_matrix, error, message):
    with pytest.raises(error, match=message):
        t_test_res.t_test(r_matrix)


@pytest.mark.parametrize("re_formula", [None, "~x"])
def test_mixedlm_t_test_pairwise(re_formula):
    rng = np.random.default_rng(2902)
    n_group = 20
    group = np.repeat(np.arange(n_group), 6)
    x = rng.normal(size=group.size)
    level = rng.choice(list("abc"), group.size)
    y = (
        1 + x + (level == "b") + 2 * (level == "c")
        + rng.normal(size=n_group)[group] + rng.normal(size=group.size)
    )
    df = pd.DataFrame({"y": y, "x": x, "g": level, "grp": group})
    res = MixedLM.from_formula(
        "y ~ x + C(g)", df, groups="grp", re_formula=re_formula
    ).fit()

    pw = res.t_test_pairwise("C(g)", method="hs").result_frame

    # Reference from the named fixed effects and their covariance
    params = res.fe_params
    cov = res.cov_params().loc[params.index, params.index]
    b, c = "C(g)[T.b]", "C(g)[T.c]"
    var_cb = cov.loc[b, b] + cov.loc[c, c] - 2 * cov.loc[b, c]
    assert_allclose(
        pw["coef"], [params[b], params[c], params[c] - params[b]], rtol=1e-8
    )
    assert_allclose(
        pw["std err"],
        np.sqrt([cov.loc[b, b], cov.loc[c, c], var_cb]),
        rtol=1e-8,
    )
    by_name = res.t_test(f"{c} - {b} = 0", future_shape=True)
    assert_allclose(pw["coef"].iloc[2], by_name.effect[0], rtol=1e-8)


@pytest.mark.parametrize("missing", ["none", "drop"])
@pytest.mark.parametrize("name, label", [(None, "x_re1"), (0, "0"), ("z", "z")])
def test_exog_re_series_names(name, label, missing):
    # a Series without a name raised an IndexError, and one whose name is not
    # a string a TypeError
    rng = np.random.default_rng(8237)
    groups = np.repeat(np.arange(20), 5)
    exog = np.column_stack((np.ones(100), rng.standard_normal(100)))
    z = rng.standard_normal(100)
    endog = exog.sum(1) + rng.standard_normal(20)[groups] * z
    endog = pd.Series(endog + rng.standard_normal(100))
    exog_re = pd.Series(z, name=name)
    res = MixedLM(endog, exog, groups, exog_re=exog_re, missing=missing).fit()
    expected = MixedLM(endog, exog, groups, exog_re=z, missing=missing).fit()
    assert_allclose(res.params, expected.params, rtol=1e-10)
    assert_equal(list(res.params.index), ["const", "x1", f"{label} Var"])
    assert f"{label} Var" in str(res.summary())


def test_exog_re_integer_columns():
    # column names that are not strings raised a TypeError
    rng = np.random.default_rng(8238)
    groups = np.repeat(np.arange(40), 5)
    exog = np.column_stack((np.ones(200), rng.standard_normal(200)))
    effects = rng.standard_normal((40, 2))[groups]
    endog = exog.sum(1) + (effects * exog).sum(1) + rng.standard_normal(200)
    endog = pd.Series(endog)
    res = MixedLM(endog, exog, groups, exog_re=pd.DataFrame(exog)).fit()
    expected = MixedLM(endog, exog, groups, exog_re=exog).fit()
    assert_allclose(res.params, expected.params, rtol=1e-10)
    assert_equal(list(res.params.index[2:]), ["0 Var", "0 x 1 Cov", "1 Var"])
    assert "0 x 1 Cov" in str(res.summary())


@pytest.mark.parametrize("reml", [True, False])
def test_scale_is_python_float(reml):
    rng = np.random.default_rng(0)
    groups = np.repeat(np.arange(20), 4)
    y = rng.normal(size=20)[groups] + rng.normal(size=80)
    res = MixedLM(y, np.ones((80, 1)), groups).fit(reml=reml)
    assert type(res.scale) is float


@pytest.mark.parametrize("vc", [False, True])
def test_mixedlm_wald_test_fixed_effects(vc):
    # wald_test and f_test raised for restrictions on the fixed effects only
    rng = np.random.default_rng(4817)
    n = 200
    data = pd.DataFrame({"g": np.repeat(np.arange(20), 10)})
    data["c"] = np.tile(np.repeat(["a", "b"], 5), 20)
    data["x1"], data["x2"] = rng.normal(size=(2, n))
    data["y"] = data["x1"] * 0.3 + rng.normal(size=20)[data["g"]] + rng.normal(size=n)
    kwargs = {"vc_formula": {"c": "0 + C(c)"}} if vc else {}
    res = MixedLM.from_formula(
        "y ~ x1 + x2", data, groups="g", re_formula="~x1", **kwargs
    ).fit()
    k_params = len(res.params)
    r_fe = np.array([[0.0, 1.0, 0.0], [0.0, 1.0, -1.0]])
    r_all = np.column_stack([r_fe, np.zeros((2, k_params - 3))])
    null = np.array([0.1, 0.2])
    params = np.asarray(res.params)
    middle = np.linalg.inv(r_all @ np.asarray(res.cov_params()) @ r_all.T)

    names = list(res.fe_params.index)
    labelled = pd.DataFrame(r_fe, columns=names)
    for r_matrix, q in [
        (r_all, 0),
        (r_fe, 0),
        (r_fe.tolist(), 0),
        (labelled, 0),
        ("x1 = 0, x1 - x2 = 0", 0),
        ((r_all, null), null),
        ((r_fe, null), null),
        ((labelled, null), null),
        ("x1 = 0.1, x1 - x2 = 0.2", null),
    ]:
        diff = r_all @ params - q
        statistic = diff @ middle @ diff
        wald = res.wald_test(r_matrix, use_f=False)
        assert_allclose(wald.statistic, statistic, rtol=1e-10)
        assert_allclose(wald.pvalue, stats.chi2.sf(statistic, 2), rtol=1e-10)
        f_test = res.f_test(r_matrix)
        assert_allclose(f_test.statistic, statistic / 2, rtol=1e-10)
        f_pvalue = stats.f.sf(statistic / 2, 2, res.df_resid)
        assert_allclose(f_test.pvalue, f_pvalue, rtol=1e-10)

    # one restriction is the square of the t_test
    single = pd.Series(r_fe[1], index=names)
    for r_matrix in (r_fe[1], single, (r_fe[1], 0.0)):
        tvalue = res.t_test(r_matrix, future_shape=True).tvalue
        assert_allclose(res.wald_test(r_matrix).statistic, tvalue**2, rtol=1e-10)

    # the variance parameters can still be used
    r_var = np.eye(1, k_params, k_params - 1)
    expected = params[-1] ** 2 / np.asarray(res.cov_params())[-1, -1]
    assert_allclose(res.wald_test(r_var).statistic, expected, rtol=1e-10)


@pytest.mark.parametrize("name", ["wald_test", "f_test", "t_test"])
def test_mixedlm_test_labels_are_matched(t_test_res, name):
    # a DataFrame with the fixed effects in a different order
    res = t_test_res
    r_matrix = pd.DataFrame([[2.0, 1.0]], columns=["x", "Intercept"])
    kwargs = {"future_shape": True} if name == "t_test" else {}
    expected = getattr(res, name)(np.array([[1.0, 2.0]]), **kwargs)
    with option_context("future.match_labels", True):
        actual = getattr(res, name)(r_matrix, **kwargs)
    assert_allclose(actual.statistic, expected.statistic, rtol=1e-12)
    # without the option, it is used by position with a warning
    by_position = getattr(res, name)(np.array([[2.0, 1.0]]), **kwargs)
    with option_context("future.match_labels", False):
        with pytest.warns(LabelMatchingWarning, match=f"MixedLMResults.{name}"):
            actual = getattr(res, name)(r_matrix, **kwargs)
    assert_allclose(actual.statistic, by_position.statistic, rtol=1e-12)


@pytest.mark.parametrize("name", ["wald_test", "f_test"])
def test_mixedlm_wald_test_wrong_columns(t_test_res, name):
    # neither the 2 fixed effects nor the 3 parameters
    with pytest.raises(ValueError):
        getattr(t_test_res, name)(np.eye(1, 4))


@pytest.mark.parametrize(
    "reml, expected",
    [
        # R glmnet 5.0 on the data whitened with the variances of lme4, with
        # lambda = alpha / (2 nobs)
        (True, [0.564065544262, 0.156438532260, 0, 0.178306502762, 0]),
        (False, [0.565980591640, 0.157237243659, 0, 0.179990851756, 0]),
    ],
)
def test_fit_regularized_zero_coefficient_reenters(reml, expected):
    # The fourth coefficient is set to zero in an early iteration and is not
    # zero at the minimum, the regressors have correlation 0.9
    rng = np.random.default_rng(2)
    groups = np.repeat(np.arange(40), 5)
    exog = 0.9**0.5 * rng.standard_normal((200, 1))
    exog = exog + 0.1**0.5 * rng.standard_normal((200, 5))
    endog = exog @ [1, 0.5, -0.5, 0.3, -0.3]
    endog += np.repeat(rng.standard_normal(40), 5) + rng.standard_normal(200)
    model = MixedLM(endog, exog, groups)

    res = model.fit_regularized(alpha=40.0, reml=reml, ptol=1e-10, gtol=1e-8)
    # rtol: precision of the variances of the two packages
    assert_allclose(res.fe_params, expected, rtol=1e-5, atol=1e-10)


def _use_t_data():
    i = np.arange(24)
    groups = np.repeat(np.arange(6), 4)
    x = np.sin(i)
    z = np.cos(groups)
    endog = 1 + 0.5 * x + 0.3 * z + np.sin(2 * groups) + 0.5 * np.cos(3 * i)
    exog = np.column_stack([np.ones(24), x, z])
    return endog, exog, groups


def test_fit_use_t_nlme():
    # nlme 3.1:
    # lme(y ~ x + z, random = ~ 1 | g, method = "REML")
    # nlme gives the intercept the degrees of freedom of x, 17
    endog, exog, groups = _use_t_data()
    res = MixedLM(endog, exog, groups).fit(use_t=True)
    assert_equal(res.df_resid_inference, [4, 17, 4, np.inf])
    # the standard error of z agrees with nlme
    assert_allclose(res.pvalues[2], 0.44445548131739, rtol=1e-4)
    assert_allclose(
        res.conf_int()[2], [-0.902357946630, 1.695258918193], rtol=1e-4
    )


@pytest.mark.parametrize("use_t", [None, False, True])
@pytest.mark.parametrize("random_slope", [False, True])
def test_fit_use_t(use_t, random_slope):
    endog, exog, groups = _use_t_data()
    exog_re = exog[:, :2] if random_slope else None
    model = MixedLM(endog, exog, groups, exog_re=exog_re)
    with warnings.catch_warnings():
        # the random slope variance is on the boundary
        warnings.simplefilter("ignore", ConvergenceWarning)
        default = model.fit()
        res = model.fit(use_t=use_t)

    assert res.use_t is bool(use_t)
    assert_allclose(res.params, default.params, rtol=1e-12)
    assert_allclose(res.bse_fe, default.bse_fe, rtol=1e-12)
    # 6 groups, the intercept and z are constant within groups, x is not
    df = np.array([6 - 2, 24 - 6 - 1, 6 - 2])
    dist = stats.t(df) if use_t else stats.norm
    tvalues = res.fe_params / res.bse_fe
    pvalues = 2 * dist.sf(np.abs(tvalues))
    half_width = dist.ppf(0.975) * res.bse_fe
    conf_int = np.column_stack(
        [res.fe_params - half_width, res.fe_params + half_width]
    )
    assert_allclose(res.pvalues[:3], pvalues, rtol=1e-12)
    assert_allclose(res.conf_int()[:3], conf_int, rtol=1e-12)
    # the variance parameters keep the normal distribution
    assert_allclose(res.pvalues[3:], default.pvalues[3:], rtol=1e-12)
    assert_allclose(res.conf_int()[3:], default.conf_int()[3:], rtol=1e-12)

    table = res.summary().tables[1]
    stat = "t" if use_t else "z"
    assert list(table.columns[2:4]) == [stat, f"P>|{stat}|"]
    assert_equal(
        table[f"P>|{stat}|"].iloc[:3].tolist(), [f"{p:.3f}" for p in pvalues]
    )
    assert_equal(
        table.iloc[:3, 4:].astype(float).to_numpy(), np.round(conf_int, 3)
    )

    tt = res.t_test(np.eye(3))
    assert_allclose(tt.pvalue, pvalues, rtol=1e-12)
    assert_allclose(tt.conf_int(), conf_int, rtol=1e-12)
    one = res.t_test(np.eye(3)[2], future_shape=True)
    assert_allclose(one.pvalue, pvalues[2:], rtol=1e-12)
    terms = res.wald_test_terms(scalar=True)
    assert_allclose(
        terms.summary_frame().iloc[:, 1].to_numpy(dtype=float),
        pvalues,
        rtol=1e-12,
    )


def test_fit_use_t_several_restrictions():
    endog, exog, groups = _use_t_data()
    res = MixedLM(endog, exog, groups).fit(use_t=True)
    default = MixedLM(endog, exog, groups).fit()
    r_matrix = np.eye(3)[1:]
    statistic = default.wald_test(r_matrix, scalar=True).statistic

    # the smallest degrees of freedom of the fixed effects that are tested
    wald = res.wald_test(r_matrix, scalar=True)
    assert (wald.df_num, wald.df_denom) == (2, 4)
    assert_allclose(wald.statistic, statistic / 2, rtol=1e-12)
    assert_allclose(wald.pvalue, stats.f.sf(statistic / 2, 2, 4), rtol=1e-12)
    assert_allclose(res.f_test(r_matrix).pvalue, wald.pvalue, rtol=1e-12)
    wald = res.wald_test("x1 = 0", scalar=False, future_shape=True)
    assert wald.df_denom == 17
    assert wald.pvalue.shape == (1,)

    tt = res.t_test("x1 = x2", future_shape=True)
    assert tt.df_denom == 4
    assert_allclose(tt.pvalue, 2 * stats.t.sf(np.abs(tt.tvalue), 4), rtol=1e-12)
    with pytest.warns(FutureWarning, match="shapes of the results of t_test"):
        tt_old = res.t_test("x2 = 0")
    assert tt_old.tvalue.shape == (1, 1)
    assert_allclose(tt_old.pvalue, res.pvalues[2], rtol=1e-12)
    # use_t and use_f of the call are used
    tt = res.t_test("x2 = 0", use_t=False, future_shape=True)
    assert_allclose(tt.pvalue, default.pvalues[2:3], rtol=1e-12)
    wald = res.wald_test(r_matrix, use_f=False, scalar=True)
    assert_allclose(wald.statistic, statistic, rtol=1e-12)


def test_fit_use_t_free():
    # a fixed effect that is held fixed is not counted
    endog, exog, groups = _use_t_data()
    free = MixedLMParams.from_components(
        fe_params=np.array([1, 1, 0]), cov_re=np.eye(1)
    )
    res = MixedLM(endog, exog, groups).fit(use_t=True, free=free)
    assert_equal(res.df_resid_inference, [6 - 1, 24 - 6 - 1, 6 - 1, np.inf])


def test_fit_use_t_fit_regularized():
    endog, exog, groups = _use_t_data()
    model = MixedLM(endog, exog, groups)
    res = model.fit_regularized(alpha=0.1, use_t=True)
    assert res.use_t
    assert_equal(res.df_resid_inference, [4, 17, 4, np.inf])
    default = model.fit_regularized(alpha=0.1)
    assert not default.use_t
    assert_allclose(res.fe_params, default.fe_params, rtol=1e-12)


def test_fit_use_t_not_a_bool():
    endog, exog, groups = _use_t_data()
    with pytest.warns(FutureWarning, match="use_t must be a bool or None") as rec:
        res = MixedLM(endog, exog, groups).fit(use_t=1)
    assert len(rec) == 1
    assert rec[0].filename == __file__
    assert res.use_t
