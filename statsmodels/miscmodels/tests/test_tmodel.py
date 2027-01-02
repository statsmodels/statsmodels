"""

Created on Sun Jun 30 20:25:22 2013

Author: Josef Perktold
"""

import warnings

import numpy as np
from numpy.testing import assert_allclose
import pandas as pd
import pytest
from scipy import optimize, special, stats

from statsmodels.miscmodels.tmodel import TLinearModel
from statsmodels.tools.testing import Holder
from statsmodels.tools.tools import add_constant

mm = Holder()
mm.date_label = ["Apr.1982",  "Apr.1983", "Apr.1984", "Apr.1985", "Apr.1986",
                 "Aug.1982", "Aug.1983",  "Aug.1984", "Aug.1985", "Aug.1986",
                 "Dec.1982", "Dec.1983", "Dec.1984",  "Dec.1985", "Dec.1986",
                 "Feb.1284", "Feb.1982", "Feb.1983", "Feb.1985",  "Feb.1986",
                 "Jan.1982", "Jan.1983", "Jan.1984", "Jan.1985", "Jan.1986",
                 "Jul.1982", "July1983", "July1984", "July1985", "July1986",
                 "June1982",  "June1983", "June1984", "June1985", "June1986",
                 "Mar.1982", "Mar.1983",  "Mar.1984", "Mar.1985", "Mar.1986",
                 "May1982", "May1983", "May1984",  "May1985", "May1986",
                 "Nov.1982", "Nov.1983", "Nov.1984", "Nov.1985",  "Nov.1986",
                 "Oct.1982", "Oct.1983", "Oct.1984", "Oct.1985", "Oct.1986",
                 "Sept.1982", "Sept.1983", "Sept.1984", "Sept.1985",
                 "Sept.1986"]

mm.m_marietta = np.array([
     -0.1365, -0.0769, -0.0575, 0.0526, -0.0449, -0.0859, -0.0742, 0.6879,
     -0.077, 0.085, 0.003, 0.0754, -0.0412, -0.089, 0.2319, 0.1087, 0.0375,
     0.0958, 0.0174, -0.0724, 0.075, -0.0588, -0.062, -0.0378, 0.0169,
     -0.0799, -0.0147, 0.0106, -0.0421, -0.0036, 0.0876, 0.1025, -0.0499,
     0.1953, -0.0714, 0.0469, 0.1311, 0.0461, -0.0328, -0.0096, 0.1272,
     -0.0077, 0.0165, -0.015, -0.1479, -0.0065, 0.039, 0.0223, -0.069,
     0.1338, 0.1458, 0.0063, 0.0692, -0.0239, -0.0568, 0.0814, -0.0889,
     -0.0887, 0.1037, -0.1163
    ])
mm.CRSP = np.array([
     -0.03, -0.0584, -0.0181, 0.0306, -0.0397, -0.0295, -0.0316, 0.1176,
     0.0075, 0.1098, 0.0408, 0.0095, 0.0301, 0.0221, 0.0269, 0.0655,
     -0.003, 0.0325, -0.0374, 0.0049, 0.0105, -0.0257, 0.0186, -0.0155,
     -0.0165, -0.044, 0.0094, -0.0028, -0.0591, 0.0158, -0.0238, 0.1031,
     -0.0065, -0.0067, -0.0167, 0.0188, 0.0733, 0.0105, -0.007, -0.0099,
     0.0521, 0.0117, -0.0099, -0.0102, -0.0428, 0.0376, 0.0628, 0.0391,
     2e-04, 0.0688, 0.0486, -0.0174, 0.046, 0.01, -0.0594, 0.068, -0.0839,
     0.0481, 0.0136, -0.0322
    ])
mm.am_can = np.array([
     -0.0596, -0.17, 0.0276, 0.0058, -0.0106, 0.045, -0.0243, 0.1135,
     -0.0331, 0.0468, -0.0223, -0.0026, 0.0166, 0.0343, 0.0443, 0.1477,
     0.1728, -0.0372, -0.0451, -0.0257, 0.0509, 0.0035, 0.1334, -0.0458,
     0.1199, -0.0766, -0.0511, -0.0194, -0.0687, 0.0928, -0.0704, 0.0905,
     0.0232, -0.0054, 0.0082, 0.0242, 0.0153, 0.0016, 0.028, 0.0088,
     0.0734, 0.0315, -0.0276, 0.0162, -0.0975, 0.0563, 0.1368, -0.069,
     0.1044, 0.1636, -0.019, -0.0746, 0.0433, 0.0306, 0.0636, 0.0917,
     -0.0796, 0.0778, -0.0353, -0.0137
    ])
mm.date = np.array([
     21, 17, 36, 1, 41, 31, 26, 6, 56, 51, 46, 11, 22, 18, 37, 2, 42, 32,
     27, 7, 57, 52, 47, 12, 23, 16, 38, 3, 43, 33, 28, 8, 58, 53, 48, 13,
     24, 19, 39, 4, 44, 34, 29, 9, 59, 54, 49, 14, 25, 20, 40, 5, 45, 35,
     30, 10, 60, 55, 50, 15
    ])


class CheckTLinearModelMixin:

    def test_basic(self):
        res1 = self.res1
        res2 = self.res2
        # location
        assert_allclose(res1.params[:-2], res2.loc_fit.coefficients, atol=3e-5)
        assert_allclose(res1.bse[:-2], res2.loc_fit.table[:, 1], rtol=0.003, atol=1e-5)
        assert_allclose(res1.tvalues[:-2], res2.loc_fit.table[:, 2], rtol=0.003, atol=1e-5)
        assert_allclose(res1.pvalues[:-2], res2.loc_fit.table[:, 3], rtol=0.009, atol=1e-5)

        # df
        assert_allclose(res1.params[-2], res2.dof, rtol=5e-5)
        assert_allclose(res1.bse[-2], res2.dofse, rtol=0.16, atol=1e-5)
        # scale
        scale_est = np.sqrt(res2.scale_fit.fitted_values.mean())
        assert_allclose(res1.params[-1], scale_est, atol=1e-5)

        assert_allclose(res1.llf, res2.logLik, atol=1e-5)

    def test_bse(self):
        # check that they are roughly the same
        res1 = self.res1
        assert_allclose(res1.bsejac, res1.bse, rtol=0.15, atol=0.002)
        assert_allclose(res1.bsejac, res1.bse, rtol=0.1, atol=0.004)

    def test_fitted(self):
        res1 = self.res1
        res2 = self.res2

        fittedvalues = res1.predict()
        resid = res1.model.endog - fittedvalues
        assert_allclose(fittedvalues, res2.loc_fit.fitted_values, rtol=0.00025)
        assert_allclose(resid, res2.loc_fit.residuals, atol=2e-6)  # rtol=0.00036)
        # TODO: no resid available as attribute
        # assert_allclose(res1.resid, res2.loc_fit.residuals)
        # assert_allclose(res1.fittedvalues, res2.loc_fit.fitted_values)

    def test_predict_exog(self):
        res1 = self.res1
        exog = add_constant(np.array([-0.05, 0.0, 0.1]))
        k_vars = exog.shape[1]
        assert_allclose(res1.predict(exog), exog @ res1.params[:k_vars], rtol=1e-12)
        assert_allclose(
            res1.model.predict(res1.params, exog=exog),
            res1.params[0] + res1.params[1] * exog[:, 1],
            rtol=1e-12,
        )

    def test_formula(self):
        res1 = self.res1
        resf = self.resf
        # converges slightly differently why?
        assert_allclose(res1.params, resf.params,  atol=1e-4)  # rtol=2e-5,
        assert_allclose(res1.bse, resf.bse, rtol=5e-5)

        assert_allclose(res1.model.endog, resf.model.endog, rtol=1e-10)
        assert_allclose(res1.model.exog, resf.model.exog, rtol=1e-10)

    def test_df(self):
        res = self.res1
        k_extra = getattr(self, "k_extra", 0)
        nobs, k_vars = res.model.exog.shape
        assert res.df_resid == nobs - k_vars - k_extra
        assert res.df_model == k_vars - 1  # -1 for constant
        assert len(res.params) == k_vars + k_extra

    @pytest.mark.smoke
    def test_smoke(self):  # TODO: break into well-scoped tests
        res1 = self.res1
        resf = self.resf
        contr = np.eye(len(res1.params))

        # smoke test for summary and t_test, f_test
        res1.summary()
        res1.t_test(contr)
        res1.f_test(contr)

        resf.summary()
        resf.t_test(contr)
        resf.f_test(contr)


# Predicted means of TLinearModel of m_marietta on CRSP at CRSP -0.05, 0 and 0.1,
# and their standard errors, from R 4.6.2: maximum likelihood with stats::optim
# and the covariance of the two coefficients from stats::optimHess
PRED_R = {
    False: (
        [-0.070435566385, -0.007248593021, 0.119125353707],
        [0.012948046946, 0.008173143239, 0.020106856100],
    ),
    3: (
        [-0.07053321933, -0.00717828916, 0.11953157118],
        [0.013005271490, 0.008176511384, 0.019969931111],
    ),
}


def _check_prediction(pred, mean, se):
    frame = pred.summary_frame()
    q = stats.norm.ppf(0.975)
    # agreement is limited by the numerical Hessian and the convergence of bfgs
    assert_allclose(frame["predicted"], mean, rtol=1e-4)
    assert_allclose(frame["se"], se, rtol=1e-4)
    assert_allclose(frame["ci_lower"], mean - q * np.asarray(se), rtol=1e-4)
    assert_allclose(frame["ci_upper"], mean + q * np.asarray(se), rtol=1e-4)


@pytest.mark.parametrize("which", ["mean", "linear"])
@pytest.mark.parametrize("fix_df", [False, 3])
def test_get_prediction(fix_df, which):
    # get_prediction raised a TypeError
    mean, se = (np.asarray(v) for v in PRED_R[fix_df])
    exog = add_constant(mm.CRSP)
    res = TLinearModel(mm.m_marietta, exog, fix_df=fix_df).fit(
        method="bfgs", disp=False
    )
    new = np.column_stack((np.ones(3), [-0.05, 0.0, 0.1]))
    with warnings.catch_warnings():
        # no default log link
        warnings.simplefilter("error", UserWarning)
        _check_prediction(res.get_prediction(new, which=which), mean, se)
        pred = res.get_prediction(which=which)

    # for the data of the model, from the covariance of the coefficients
    cov = res.cov_params()[:2, :2]
    assert_allclose(pred.predicted, exog @ res.params[:2], rtol=1e-12)
    assert_allclose(pred.se, np.sqrt(np.sum(exog @ cov * exog, axis=1)), rtol=1e-12)
    assert_allclose(res.predict(new, which=which), res.predict(new), rtol=1e-15)

    # remove_data deletes the exog of the model
    res.remove_data()
    _check_prediction(res.get_prediction(new, which=which), mean, se)


@pytest.mark.parametrize("fix_df", [False, 3])
def test_get_prediction_average(fix_df):
    exog = add_constant(mm.CRSP)
    res = TLinearModel(mm.m_marietta, exog, fix_df=fix_df).fit(
        method="bfgs", disp=False
    )
    weights = np.linspace(0.5, 2, len(mm.CRSP))
    pred = res.get_prediction(average=True, agg_weights=weights)
    # the average of w * x'b is xbar'b with xbar the average of w * x
    xbar = np.mean(weights[:, None] * exog, axis=0)
    cov = res.cov_params()[:2, :2]
    assert_allclose(pred.predicted, [xbar @ res.params[:2]], rtol=1e-12)
    # the delta method uses numerical derivatives
    assert_allclose(pred.se, [np.sqrt(xbar @ cov @ xbar)], rtol=1e-6)


@pytest.mark.parametrize("fix_df", [False, 3])
def test_get_prediction_formula(fix_df):
    data = pd.DataFrame({"price": mm.m_marietta, "CRSP": mm.CRSP})
    mod = TLinearModel.from_formula("price ~ CRSP", data, fix_df=fix_df)
    res = mod.fit(method="bfgs", disp=False)
    new = pd.DataFrame({"CRSP": [-0.05, 0.0, 0.1]}, index=["a", "b", "c"])
    mean, se = (np.asarray(v) for v in PRED_R[fix_df])
    pred = res.get_prediction(new)
    assert list(pred.summary_frame().index) == ["a", "b", "c"]
    _check_prediction(pred, mean, se)


def test_predict_which_invalid():
    mod = TLinearModel(mm.m_marietta, add_constant(mm.CRSP))
    with pytest.raises(ValueError, match="which"):
        mod.predict(mod.start_params, which="median")


@pytest.mark.parametrize("fix_df", [False, 3])
def test_no_print(capsys, fix_df):
    # creating and fitting the model does not write to stdout
    exog = add_constant(mm.CRSP)
    mod = TLinearModel(mm.m_marietta, exog, fix_df=fix_df)
    mod.fit(method="bfgs", disp=False)
    captured = capsys.readouterr()
    assert captured.out == ""


class TestTModel(CheckTLinearModelMixin):

    @classmethod
    def setup_class(cls):
        endog = mm.m_marietta
        exog = add_constant(mm.CRSP)
        mod = TLinearModel(endog, exog)
        res = mod.fit(method="bfgs", disp=False)
        with pytest.warns(DeprecationWarning, match="Using"):
            modf = TLinearModel.from_formula(
                "price ~ CRSP", data={"price": mm.m_marietta, "CRSP": mm.CRSP}
            )
        resf = modf.fit(method="bfgs", disp=False)
        from .results_tmodel import res_t_dfest as res2
        cls.res2 = res2
        cls.res1 = res  # take from module scope temporarily
        cls.resf = resf
        cls.k_extra = 2

    def test_loglike(self):
        # log-likelihood of the t distribution with location exog @ beta
        mod = self.res1.model
        params = np.array([-0.005, 1.2, 4.0, 0.05])
        loc = params[0] + params[1] * mm.CRSP
        llobs = stats.t.logpdf(mm.m_marietta, params[2], loc=loc, scale=params[3])
        assert_allclose(mod.nloglikeobs(params), -llobs, rtol=1e-12)
        assert_allclose(mod.loglike(params), llobs.sum(), rtol=1e-12)
        # the sign of the scale is ignored
        params[3] *= -1
        assert_allclose(mod.loglike(params), llobs.sum(), rtol=1e-12)


def _tlinear_hessian(params, endog, exog):
    # analytic Hessian of the log-likelihood of TLinearModel
    beta, df, scale = params[:-2], params[-2], params[-1]
    resid = endog - exog @ beta
    res2 = resid**2
    den = df * scale**2 + res2
    k = exog.shape[1]
    hess = np.zeros((k + 2, k + 2))
    weights = (df + 1) * (res2 - df * scale**2) / den**2
    hess[:k, :k] = (exog.T * weights) @ exog
    hess[:k, k] = exog.T @ (resid * (res2 - scale**2) / den**2)
    hess[:k, k + 1] = exog.T @ (-2 * (df + 1) * df * scale * resid / den**2)
    hess[k, k] = np.sum(
        0.25 * special.polygamma(1, (df + 1) / 2)
        - 0.25 * special.polygamma(1, df / 2)
        + 0.5 / df**2
        + res2 / (2 * df * den)
        + res2 / 2 * (df * den - (df + 1) * (den + df * scale**2)) / (df * den) ** 2
    )
    hess[k, k + 1] = np.sum(res2 * (res2 - scale**2) / (scale * den**2))
    hess[k + 1, k + 1] = np.sum(
        1 / scale**2 - (df + 1) * res2 * (3 * df * scale**2 + res2) / (scale * den) ** 2
    )
    return np.triu(hess) + np.triu(hess, 1).T


@pytest.mark.filterwarnings("ignore:Maximum Likelihood optimization failed")
@pytest.mark.parametrize("method", ["newton", "bfgs"])
def test_bse_regressor_large_values(method):
    # The standard errors were wrong for a regressor in dollars
    rng = np.random.default_rng(20261231)
    nobs = 800
    wealth = rng.lognormal(12, 1, nobs)
    age = rng.uniform(20, 70, nobs)
    endog = 1 + 1e-5 * wealth + 0.02 * age + rng.standard_t(5, nobs)
    exog = np.column_stack((np.ones(nobs), wealth, age))
    res = TLinearModel(endog, exog).fit(method=method, disp=False)
    hess = _tlinear_hessian(res.params, endog, exog)
    # scale to a unit diagonal, the units of the parameters differ
    d = np.sqrt(np.abs(np.diag(hess)))
    cov = np.linalg.inv(-hess / np.outer(d, d)) / np.outer(d, d)
    assert_allclose(res.bse, np.sqrt(np.diag(cov)), rtol=1e-4)


class TestTModelFixed:

    @classmethod
    def setup_class(cls):
        endog = mm.m_marietta
        exog = add_constant(mm.CRSP)
        mod = TLinearModel(endog, exog, fix_df=3)
        res = mod.fit(method="bfgs", disp=False)
        with pytest.warns(DeprecationWarning, match="Using"):
            modf = TLinearModel.from_formula(
                "price ~ CRSP", data={"price": mm.m_marietta, "CRSP": mm.CRSP}, fix_df=3
            )
        resf = modf.fit(method="bfgs", disp=False)
        # TODO: no reference results yet
        # from results_tmodel import res_t_dfest as res2
        # cls.res2 = res2
        cls.res1 = res  # take from module scope temporarily
        cls.resf = resf
        cls.k_extra = 1

    def test_loglike(self):
        # df is fixed at 3, the parameters are (const, slope, scale)
        mod = self.res1.model
        assert mod.exog_names == ["const", "x1", "scale"]
        params = np.array([-0.005, 1.2, 0.05])
        loc = params[0] + params[1] * mm.CRSP
        llobs = stats.t.logpdf(mm.m_marietta, 3, loc=loc, scale=params[2])
        assert_allclose(mod.loglike(params), llobs.sum(), rtol=1e-12)

    def test_fit(self):
        # direct maximization of the t log-likelihood with df = 3
        def nloglike(params):
            loc = params[0] + params[1] * mm.CRSP
            return -stats.t.logpdf(mm.m_marietta, 3, loc=loc, scale=params[2]).sum()

        res1 = self.res1
        res_direct = optimize.minimize(
            nloglike, [0.0, 1.0, 0.05], method="BFGS", options={"gtol": 1e-8}
        )
        # agreement limited by the convergence tolerance of both optimizers
        assert_allclose(res1.params, res_direct.x, rtol=1e-4)
        assert_allclose(res1.llf, -res_direct.fun, rtol=1e-9)
        nobs = len(mm.m_marietta)
        assert res1.df_resid == nobs - 3
        assert_allclose(self.resf.params, res1.params, rtol=1e-4)

    @pytest.mark.smoke
    def test_smoke(self):  # TODO: break into well-scoped tests
        res1 = self.res1
        resf = self.resf
        contr = np.eye(len(res1.params))

        # smoke test for summary and t_test, f_test
        res1.summary()
        res1.t_test(contr)
        res1.f_test(contr)

        resf.summary()
        resf.t_test(contr)
        resf.f_test(contr)


# From R glmmTMB and hett::tlm, see results/generate_results_tmodel.R. The
# parameters are const, slope, df (if estimated) and scale.
RES_TMODEL_R = {
    False: Holder(
        params=[-0.00724859620892, 1.26373919153, 2.83721423432, 0.0502071744586],
        bse=[0.00817314007687, 0.18959400952, 1.02068740552, 0.00750064186006],
        llf=71.812923317,
        tlm_bse=[0.00816679010293, 0.190152619499],
        tlm_bse_log_scale2=0.261876267429,
        tlm_dofse=1.17531698862,
    ),
    3: Holder(
        params=[-0.00717827190236, 1.26709852746, 0.0508169679411],
        bse=[0.00817650786186, 0.189121821489, 0.00640560377879],
        llf=71.8010800941,
        tlm_bse=[0.00820814867259, 0.191115597641],
        tlm_bse_log_scale2=0.258198889747,
        tlm_dofse=None,
    ),
}


@pytest.mark.parametrize("fix_df", [False, 3])
def test_compare_r(fix_df):
    res2 = RES_TMODEL_R[fix_df]
    exog = add_constant(mm.CRSP)
    mod = TLinearModel(mm.m_marietta, exog, fix_df=fix_df)
    res = mod.fit(method="bfgs", gtol=1e-6, disp=False)
    assert_allclose(res.params, res2.params, rtol=1e-6)
    assert_allclose(res.llf, res2.llf, rtol=1e-10)
    # both from the observed information, here with a numerical Hessian
    assert_allclose(res.bse, res2.bse, rtol=1e-6)

    # tlm uses the expected information, which explains the difference of up
    # to 15% to bse. Compute it at the estimates of the model.
    df = 3 if fix_df else res.params[-2]
    scale = res.params[-1]
    nobs = len(mm.m_marietta)
    cov_loc = scale**2 * (df + 3) / (df + 1) * np.linalg.inv(exog.T @ exog)
    assert_allclose(np.sqrt(np.diag(cov_loc)), res2.tlm_bse, rtol=1e-6)
    # tlm reports log(scale**2) for a given df
    bse_log_scale2 = np.sqrt(2 * (df + 3) / (nobs * df))
    assert_allclose(bse_log_scale2, res2.tlm_bse_log_scale2, rtol=1e-6)
    if not fix_df:
        info_df = (
            special.polygamma(1, df / 2) / 4
            - special.polygamma(1, (df + 1) / 2) / 4
            - (df + 5) / (2 * df * (df + 1) * (df + 3))
        )
        # minus the part from the estimation of the scale
        info_df -= 2 / (df * (df + 3) * (df + 1) ** 2)
        assert_allclose(1 / np.sqrt(nobs * info_df), res2.tlm_dofse, rtol=1e-6)
