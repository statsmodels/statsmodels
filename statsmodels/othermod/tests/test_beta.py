import io
from pathlib import Path
import warnings

import numpy as np
from numpy.testing import assert_allclose, assert_equal
import pandas as pd
import pytest
from scipy import optimize, special, stats

from statsmodels._options import option_context
from statsmodels.api import families
import statsmodels.formula
from statsmodels.formula._manager import HAVE_FORMULAIC, HAVE_PATSY, FormulaManager
from statsmodels.iolib.summary import Summary
from statsmodels.othermod.betareg import BetaModel
from statsmodels.tools.numdiff import approx_fprime, approx_hess3
from statsmodels.tools.sm_exceptions import ConvergenceWarning, ValueWarning

from .results import results_betareg as resultsb

links = families.links

ENGINES = (["patsy"] if HAVE_PATSY else []) + (["formulaic"] if HAVE_FORMULAIC else [])

cur_dir = Path(__file__).resolve().parent
res_dir = Path(cur_dir).joinpath("results")


# betareg(I(food/income) ~ income + persons, data = FoodExpenditure)
_income_estimates_mean = """\
varname        Estimate  StdError   zvalue     Pr(>|z|)
(Intercept) -0.62254806 0.223853539 -2.781051 5.418326e-03
income      -0.01229884 0.003035585 -4.051556 5.087819e-05
persons      0.11846210 0.035340667  3.352005 8.022853e-04"""

_income_estimates_precision = """\
varname  Estimate StdError  zvalue     Pr(>|z|)
(phi) 35.60975   8.079598 4.407366 1.046351e-05
"""

_methylation_estimates_mean = """\
varname      Estimate StdError zvalue Pr(>|z|)
(Intercept)  1.44224    0.03401  42.404   2e-16
genderM      0.06986    0.04359   1.603    0.109
CpGCpG_1     0.60735    0.04834  12.563   2e-16
CpGCpG_2     0.97355    0.05311  18.331   2e-16"""

_methylation_estimates_precision = """\
varname Estimate StdError zvalue Pr(>|z|)
(Intercept)  8.22829    1.79098   4.594 4.34e-06
age         -0.03471    0.03276  -1.059    0.289"""


expected_income_mean = pd.read_table(
    io.StringIO(_income_estimates_mean), sep=r"\s+")
expected_income_precision = pd.read_table(
    io.StringIO(_income_estimates_precision), sep=r"\s+")

expected_methylation_mean = pd.read_table(
    io.StringIO(_methylation_estimates_mean), sep=r"\s+")
expected_methylation_precision = pd.read_table(
    io.StringIO(_methylation_estimates_precision), sep=r"\s+")

income = pd.read_csv(Path(res_dir).joinpath("foodexpenditure.csv"))
methylation = pd.read_csv(Path(res_dir).joinpath("methylation-test.csv"))

# Independent references: the mean links with their inverse, the derivative
# of the inverse and the link function itself, written out in closed form.
MEAN_LINKS = {
    "logit": (
        links.Logit,
        special.expit,
        lambda z: special.expit(z) * special.expit(-z),
        special.logit,
    ),
    "probit": (links.Probit, stats.norm.cdf, stats.norm.pdf, stats.norm.ppf),
    "cloglog": (
        links.CLogLog,
        lambda z: -np.expm1(-np.exp(z)),
        lambda z: np.exp(z - np.exp(z)),
        lambda p: np.log(-np.log1p(-p)),
    ),
    "loglog": (
        links.LogLog,
        lambda z: np.exp(-np.exp(-z)),
        lambda z: np.exp(-z - np.exp(-z)),
        lambda p: -np.log(-np.log(p)),
    ),
    "cauchy": (links.Cauchy, stats.cauchy.cdf, stats.cauchy.pdf, stats.cauchy.ppf),
}
# The precision links with their inverse, the derivative of the inverse and
# fixed precision parameters (constant, persons) for the food expenditure data.
PRECISION_LINKS = {
    "log": (links.Log, np.exp, np.exp, [3.5, 0.05]),
    "identity": (links.Identity, lambda z: z, np.ones_like, [30.0, 1.5]),
    "sqrt": (links.Sqrt, np.square, lambda z: 2 * z, [5.5, 0.1]),
}


def _income_arrays():
    endog = (income["food"] / income["income"]).to_numpy()
    ones = np.ones(len(endog))
    exog = np.column_stack([ones, income["income"], income["persons"]])
    exog_precision = np.column_stack([ones, income["persons"]])
    return endog, exog, exog_precision


def _link_case(mean_link, precision_link):
    """
    Model of the food share with fixed parameters and the beta log-density

    The mean parameters are the least squares estimates for the transformed
    response; the log-density is the one of scipy with a = mu * phi and
    b = (1 - mu) * phi.
    """
    link, inv_mean, _, link_fun = MEAN_LINKS[mean_link]
    link_prec, inv_prec, _, params_prec = PRECISION_LINKS[precision_link]
    endog, exog, exog_prec = _income_arrays()
    params_mean = np.linalg.lstsq(exog, link_fun(endog), rcond=None)[0]
    params = np.concatenate([params_mean, params_prec])
    k_mean = exog.shape[1]

    def loglike_obs(p):
        mu = inv_mean(exog @ p[:k_mean])
        phi = inv_prec(exog_prec @ p[k_mean:])
        return stats.beta.logpdf(endog, mu * phi, (1 - mu) * phi)

    mod = BetaModel(
        endog, exog, exog_precision=exog_prec, link=link(), link_precision=link_prec()
    )
    return mod, params, loglike_obs


def _beta_expected_hessian_factors(mu, phi, dmu, dphi):
    """
    Expected Hessian factors from the Fisher information of the beta law

    The information of (a, b) is transformed to (mu, phi) with
    (a, b) = (mu * phi, (1 - mu) * phi) and then to the linear predictors
    with the derivatives ``dmu`` and ``dphi`` of the inverse links.
    """
    a, b = mu * phi, (1 - mu) * phi
    trigamma_ab = special.polygamma(1, a + b)
    i_aa = special.polygamma(1, a) - trigamma_ab
    i_bb = special.polygamma(1, b) - trigamma_ab
    i_ab = -trigamma_ab
    i_mm = phi**2 * (i_aa - 2 * i_ab + i_bb)
    i_mp = phi * (mu * i_aa + (1 - 2 * mu) * i_ab - (1 - mu) * i_bb)
    i_pp = mu**2 * i_aa + 2 * mu * (1 - mu) * i_ab + (1 - mu) ** 2 * i_bb
    return -i_mm * dmu**2, -i_mp * dmu * dphi, -i_pp * dphi**2


@pytest.fixture(params=ENGINES)
def engine(request, monkeypatch):
    monkeypatch.setattr(statsmodels.formula.options, "formula_engine", request.param)
    return request.param


def assert_close(a, b, eps):
    assert np.allclose(a, b, rtol=0.01, atol=eps), (list(a), list(b))


def test_api():
    from statsmodels.othermod import api

    assert api.BetaModel is BetaModel
    assert api.__all__ == ["BetaModel"]


class TestBetaModel:

    @classmethod
    def setup_class(cls):
        model = "I(food/income) ~ income + persons"
        cls.income_fit = BetaModel.from_formula(model, income).fit()

        def times_two(x):
            return 2 * x

        model = "I(food/income) ~ times_two(income) + persons"
        cls.income_fit_eval_env = BetaModel.from_formula(model, income).fit()

        model = cls.model = "methylation ~ gender + CpG"
        mgr = FormulaManager()
        Z = cls.Z = mgr.get_matrices("~ age", methylation, pandas=False)
        mod = BetaModel.from_formula(model, methylation, exog_precision=Z,
                                     link_precision=links.Identity())
        cls.meth_fit = mod.fit()
        mod = BetaModel.from_formula(model, methylation, exog_precision=Z,
                                     link_precision=links.Log())
        cls.meth_log_fit = mod.fit()

    def test_income_coefficients(self):
        rslt = self.income_fit
        assert_close(rslt.params[:-1], expected_income_mean["Estimate"], 1e-3)
        assert_close(rslt.tvalues[:-1], expected_income_mean["zvalue"], 0.1)
        assert_close(rslt.pvalues[:-1], expected_income_mean["Pr(>|z|)"], 1e-3)

    def test_income_precision(self):

        rslt = self.income_fit
        # note that we have to exp the phi results for now.
        assert_close(np.exp(rslt.params[-1:]),
                     expected_income_precision["Estimate"], 1e-3)
        assert_close(rslt.pvalues[-1:],
                     expected_income_precision["Pr(>|z|)"], 1e-3)

    def test_methylation_coefficients(self):
        rslt = self.meth_fit
        assert_close(rslt.params[:-2],
                     expected_methylation_mean["Estimate"], 1e-2)
        assert_close(rslt.tvalues[:-2],
                     expected_methylation_mean["zvalue"], 0.1)
        assert_close(rslt.pvalues[:-2],
                     expected_methylation_mean["Pr(>|z|)"], 1e-2)

    def test_methylation_precision(self):
        # R results are from log link_precision
        rslt = self.meth_log_fit
        assert_allclose(rslt.params[-2:],
                        expected_methylation_precision["Estimate"],
                        atol=1e-5, rtol=1e-10)
        #     expected_methylation_precision['Estimate']

    def test_precision_formula(self):
        m = BetaModel.from_formula(self.model, methylation,
                                   exog_precision_formula="~ age",
                                   link_precision=links.Identity())
        rslt = m.fit()
        assert_close(rslt.params, self.meth_fit.params, 1e-10)
        assert isinstance(rslt.params, pd.Series)

        with pytest.warns(ValueWarning, match="unknown kwargs"):
            BetaModel.from_formula(self.model, methylation,
                                   exog_precision_formula="~ age",
                                   link_precision=links.Identity(),
                                   junk=False)

    @pytest.mark.parametrize(
        "precision_formula, nan_columns",
        [
            ("~ age", ["age"]),
            ("~ age", ["age", "methylation"]),
            ("~ age", ["age", "CpG"]),
            ("~ age + batch", ["batch"]),
        ],
    )
    def test_precision_formula_missing(self, precision_formula, nan_columns):
        # Rows with missing values in the variables of the precision formula
        # are dropped as those of the mean formula: the same results as for
        # the complete rows. With missing="raise" they raise.
        from statsmodels.tools.sm_exceptions import MissingDataError

        data = methylation[["methylation", "gender", "CpG", "age"]].copy()
        batch = np.where(np.arange(len(data)) % 3 == 0, "a", "b")
        data["batch"] = pd.Series(batch, index=data.index, dtype=object)
        data.loc[[3, 20], nan_columns[0]] = np.nan
        if len(nan_columns) > 1:
            data.loc[[11], nan_columns[1]] = np.nan
        complete = data.dropna()
        res = BetaModel.from_formula(
            self.model, data, exog_precision_formula=precision_formula
        ).fit()
        res_complete = BetaModel.from_formula(
            self.model, complete, exog_precision_formula=precision_formula
        ).fit()
        mod, mod_complete = res.model, res_complete.model
        assert_equal(res.nobs, len(complete))
        assert_equal(np.asarray(mod.data.row_labels), complete.index.to_numpy())
        assert_allclose(mod.endog, mod_complete.endog, rtol=1e-15)
        assert_allclose(mod.exog, mod_complete.exog, rtol=1e-15)
        assert_allclose(mod.exog_precision, mod_complete.exog_precision, rtol=1e-15)
        params = res_complete.params
        assert_allclose(mod.loglike(params), mod_complete.loglike(params), rtol=1e-13)
        assert_allclose(res.params, params, rtol=1e-8)
        if len(nan_columns) == 1:
            # missing values only in variables of the precision formula
            with pytest.raises(MissingDataError, match="NaNs were encountered"):
                BetaModel.from_formula(
                    self.model,
                    data,
                    exog_precision_formula=precision_formula,
                    missing="raise",
                )

    def test_scores(self):
        model, Z = self.model, self.Z
        for link in (links.Identity(), links.Log()):
            mod2 = BetaModel.from_formula(model, methylation, exog_precision=Z,
                                          link_precision=link)
            rslt_m = mod2.fit()

            # evaluate away from optimum to get larger score
            analytical = rslt_m.model.score(rslt_m.params * 1.01)
            numerical = rslt_m.model._score_check(rslt_m.params * 1.01)
            assert_allclose(analytical, numerical, rtol=1e-6, atol=1e-6)
            assert_allclose(link.inverse(analytical[3:]),
                            link.inverse(numerical[3:]), rtol=5e-7, atol=5e-6)

    def test_results_other(self):

        rslt = self.meth_fit
        distr = rslt.get_distribution()
        mean, var = distr.stats()
        assert_allclose(rslt.fittedvalues, mean, rtol=1e-13)
        assert_allclose(rslt.model._predict_var(rslt.params), var, rtol=1e-13)
        resid = rslt.model.endog - mean
        assert_allclose(rslt.resid, resid, rtol=1e-12)
        assert_allclose(rslt.resid_pearson, resid / np.sqrt(var), rtol=1e-12)
        # identity and log link for the precision
        assert_allclose(
            rslt.fitted_precision, self.Z @ np.asarray(rslt.params[-2:]), rtol=1e-13
        )
        rslt_log = self.meth_log_fit
        assert_allclose(
            rslt_log.fitted_precision,
            np.exp(self.Z @ np.asarray(rslt_log.params[-2:])),
            rtol=1e-13,
        )
        with pytest.raises(NotImplementedError):
            rslt.bootstrap()

    def test_eval_env(self):
        assert "times_two(income)" in self.income_fit_eval_env.params.index
        # Loose check that the eval env scaler worked
        assert_allclose(
            self.income_fit.params["income"],
            2 * self.income_fit_eval_env.params["times_two(income)"],
            rtol=1e-02
        )


class TestBetaMeth:

    @classmethod
    def setup_class(cls):
        formula = "methylation ~ gender + CpG"
        mod = BetaModel.from_formula(formula, methylation,
                                     exog_precision_formula="~ age",
                                     link_precision=links.Log())
        cls.res1 = mod.fit(cov_type="eim")
        cls.res2 = resultsb.results_meth

    @option_context("future.pandas_predict", True)
    def test_basic(self):
        res1 = self.res1
        res2 = self.res2

        k_mean = 4
        p, se, zv, pv = res2.table_mean.T
        assert_allclose(res1.params[:k_mean], p, rtol=1e-6)
        assert_allclose(res1.bse[:k_mean], se, rtol=1e-6)
        assert_allclose(res1.tvalues[:k_mean], zv, rtol=1e-6)
        assert_allclose(res1.pvalues[:k_mean], pv, rtol=1e-5)

        p, se, zv, pv = res2.table_precision.T
        assert_allclose(res1.params[k_mean:], p, rtol=1e-6)
        assert_allclose(res1.bse[k_mean:], se, rtol=1e-6)
        assert_allclose(res1.tvalues[k_mean:], zv, rtol=1e-6)
        assert_allclose(res1.pvalues[k_mean:], pv, rtol=1e-5)

        assert_allclose(res1.llf, res2.loglik, rtol=1e-10)
        assert_allclose(res1.aic, res2.aic, rtol=1e-10)
        assert_allclose(res1.bic, res2.bic, rtol=1e-10)
        # prsquared is Cox-Snell, from the LR statistic of lmtest below
        assert_allclose(res1.prsquared, 1 - np.exp(-86.51986502084107 / 36),
                        rtol=1e-10)
        # pseudo_r_squared of betareg is the squared correlation of the linear
        # predictor and the transformed response
        corr = np.corrcoef(res1.predict(which="linear"),
                           res1.model.link(res1.model.endog))[0, 1]
        assert_allclose(corr**2, res2.pseudo_r_squared, rtol=1e-6)
        assert_equal(res1.df_resid, res2.df_residual)
        assert_equal(res1.nobs, res2.nobs)

        # null model compared to R betareg and lmtest
        df_c = res1.df_resid_null - res1.df_resid
        assert_equal(res1.k_null, 2)

        # > lrt = lrtest(res_meth_null, res_meth)  # results from R
        pv = 7.21872953868659e-18
        lln = 60.88809589492269
        llf = 104.14802840534323
        chisq = 86.51986502084107
        dfc = 4
        # stats.chi2.sf(86.51986502093865, 4)
        assert_equal(df_c, dfc)
        assert_allclose(res1.llf, llf, rtol=1e-10)
        assert_allclose(res1.llnull, lln, rtol=1e-10)
        assert_allclose(res1.llr, chisq, rtol=1e-10)
        assert_allclose(res1.llr_pvalue, pv, rtol=1e-6)

    def test_resid(self):
        res1 = self.res1
        res2 = self.res2
        assert_allclose(res1.fittedvalues, res2.resid["fittedvalues"],
                        rtol=1e-8)
        assert_allclose(res1.resid, res2.resid["response"],
                        atol=1e-8, rtol=1e-8)
        assert_allclose(res1.resid_pearson, res2.resid["pearson"], rtol=1e-5)

    def test_oim(self):
        # estimate with default oim, cov_type nonrobust
        res1 = self.res1.model.fit()
        res2 = self.res2

        k_mean = 4
        # R betareg uses numerical derivatives from bfgs, has lower precision
        p, se, zv, pv = res2.table_mean_oim.T
        assert_allclose(res1.params[:k_mean], p, rtol=1e-6)
        assert_allclose(res1.bse[:k_mean], se, rtol=1e-5)
        assert_allclose(res1.tvalues[:k_mean], zv, rtol=1e-5)
        assert_allclose(res1.pvalues[:k_mean], pv, atol=1e-6, rtol=1e-5)

        p, se, zv, pv = res2.table_precision_oim.T
        assert_allclose(res1.params[k_mean:], p, rtol=1e-6)
        assert_allclose(res1.bse[k_mean:], se, rtol=1e-3)
        assert_allclose(res1.tvalues[k_mean:], zv, rtol=1e-3)
        assert_allclose(res1.pvalues[k_mean:], pv, rtol=1e-2)

    @option_context("future.pandas_predict", True)
    def test_predict_distribution(self):
        res1 = self.res1
        mean = res1.predict()
        var_ = res1.model._predict_var(res1.params)
        distr = res1.get_distribution()
        m2, v2 = distr.stats()
        assert_allclose(mean, m2, rtol=1e-13)
        assert_allclose(var_, v2, rtol=1e-13)

        # from R: > predict(res_meth, type="variance")
        var_r6 = [
            3.1090848852102e-04, 2.4509604000073e-04, 3.7199753140565e-04,
            2.8088261358738e-04, 2.7561111800350e-04, 3.3929220526847e-04]
        n = 6
        assert_allclose(v2[:n], var_r6, rtol=1e-7)

        ex = res1.model.exog[:n]
        ex_prec = res1.model.exog_precision[:n]
        mean6 = res1.predict(ex, transform=False)
        prec = res1.predict(which="precision")
        # todo: prec6 wrong exog if not used as keyword, no exception raised
        prec6 = res1.predict(exog_precision=ex_prec, which="precision",
                             transform=False)
        var6 = res1.model._predict_var(res1.params, exog=ex,
                                       exog_precision=ex_prec)

        assert_allclose(mean6, mean[:n], rtol=1e-13)
        assert_allclose(prec6, prec[:n], rtol=1e-13)
        assert_allclose(var6, var_[:n], rtol=1e-13)
        assert_allclose(var6, var_r6, rtol=1e-7)

        distr6 = res1.model.get_distribution(res1.params,
                                             exog=ex, exog_precision=ex_prec)
        m26, v26 = distr6.stats()
        assert_allclose(m26, m2[:n], rtol=1e-13)
        assert_allclose(v26, v2[:n], rtol=1e-13)

        distr6f = res1.get_distribution(exog=ex, exog_precision=ex_prec,
                                        transform=False)
        m26, v26 = distr6f.stats()
        assert_allclose(m26, m2[:n], rtol=1e-13)
        assert_allclose(v26, v2[:n], rtol=1e-13)

        # check formula transform works for predict, currently mean only
        df6 = methylation.iloc[:6]
        mean6f = res1.predict(df6)
        prec6f = res1.predict(exog_precision=ex_prec, which="precision")
        assert_allclose(mean6f, mean[:n], rtol=1e-13)
        assert_allclose(prec6f, prec[:n], rtol=1e-13)

        distr6f = res1.get_distribution(exog=df6, exog_precision=ex_prec)
        m26, v26 = distr6f.stats()
        assert_allclose(m26, m2[:n], rtol=1e-13)
        assert_allclose(v26, v2[:n], rtol=1e-13)
        # check that we don't have pandas in distr
        assert isinstance(distr6f.args[0], np.ndarray)

        # minimal checks for get_prediction
        pma = res1.get_prediction(which="mean", average=True)
        dfma = pma.summary_frame()
        assert_allclose(pma.predicted, mean.mean(), rtol=1e-13)
        assert_equal(dfma.shape, (1, 4))
        pm = res1.get_prediction(exog=df6, which="mean", average=False)
        dfm = pm.summary_frame()
        assert_allclose(pm.predicted, mean6, rtol=1e-13)
        assert_equal(dfm.shape, (6, 4))
        pv = res1.get_prediction(exog=df6, exog_precision=ex_prec,
                                 which="var", average=False)
        dfv = pv.summary_frame()
        assert_allclose(pv.predicted, var6, rtol=1e-13)
        assert_equal(dfv.shape, (6, 4))
        # smoke tests
        res1.get_prediction(which="linear", average=False)
        res1.get_prediction(which="precision", average=True)
        res1.get_prediction(exog_precision=ex_prec, which="precision",
                            average=False)
        res1.get_prediction(which="linear-precision", average=True)

        # test agg_weights
        pm = res1.get_prediction(exog=df6, which="mean", average=True)
        dfm = pm.summary_frame()
        aw = np.zeros(len(res1.model.endog))
        aw[:6] = 1
        aw /= aw.mean()
        pm6 = res1.get_prediction(exog=df6, which="mean", average=True)
        dfm6 = pm6.summary_frame()
        pmw = res1.get_prediction(which="mean", average=True, agg_weights=aw)
        dfmw = pmw.summary_frame()
        assert_allclose(pmw.predicted, pm6.predicted, rtol=1e-13)
        assert_allclose(dfmw, dfm6, rtol=1e-13)

    def test_get_prediction_se(self):
        # standard errors of the linear predictors and, by the delta method,
        # of the mean (logit link) and the precision (log link)
        res1 = self.res1
        params = np.asarray(res1.params)
        cov = np.asarray(res1.cov_params())
        exog = res1.model.exog
        exog_prec = res1.model.exog_precision
        k_mean = exog.shape[1]
        lin = exog @ params[:k_mean]
        lin_prec = exog_prec @ params[k_mean:]
        se_lin = np.sqrt(np.sum(exog @ cov[:k_mean, :k_mean] * exog, axis=1))
        se_prec = np.sqrt(np.sum(exog_prec @ cov[k_mean:, k_mean:] * exog_prec, axis=1))
        mu = special.expit(lin)
        expected = {
            "linear": (lin, se_lin),
            "linear-precision": (lin_prec, se_prec),
            "mean": (mu, mu * (1 - mu) * se_lin),
            "precision": (np.exp(lin_prec), np.exp(lin_prec) * se_prec),
        }
        for which, (predicted, se) in expected.items():
            pred = res1.get_prediction(which=which)
            assert_allclose(pred.predicted, predicted, rtol=1e-12)
            # the delta method uses numerical derivatives
            assert_allclose(pred.se, se, rtol=1e-6)


def _predict_new_data(new_data):
    endog, exog, exog_prec = _income_arrays()
    if not new_data:
        return None, None, exog, exog_prec
    exog_new = np.column_stack([np.ones(4), [30.0, 50, 70, 90], [1.0, 2, 4, 6]])
    exog_prec_new = exog_new[:, [0, 2]]
    return exog_new, exog_prec_new, exog_new, exog_prec_new


@pytest.mark.parametrize("new_data", [False, True])
@pytest.mark.parametrize(
    "which",
    [
        "mean",
        "linear",
        "linpred",
        "precision",
        "linear-precision",
        "linear_precision",
        "linpred_precision",
        "var",
    ],
)
def test_predict_which(which, new_data):
    mod, params, _ = _link_case("probit", "sqrt")
    exog_arg, exog_prec_arg, exog, exog_prec = _predict_new_data(new_data)
    lin = exog @ params[:3]
    lin_prec = exog_prec @ params[3:]
    mu = stats.norm.cdf(lin)
    phi = lin_prec**2
    if which == "mean":
        expected = mu
    elif which in ("linear", "linpred"):
        expected = lin
    elif which == "precision":
        expected = phi
    elif which in ("linear-precision", "linear_precision", "linpred_precision"):
        expected = lin_prec
    else:
        expected = stats.beta(mu * phi, (1 - mu) * phi).var()
    if which in ("linpred", "linear_precision", "linpred_precision"):
        with pytest.warns(FutureWarning, match=f'which="{which}" is deprecated'):
            pred = mod.predict(
                params, exog=exog_arg, exog_precision=exog_prec_arg, which=which
            )
    else:
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            pred = mod.predict(
                params, exog=exog_arg, exog_precision=exog_prec_arg, which=which
            )
    assert_allclose(pred, expected, rtol=1e-12)


@pytest.mark.parametrize(
    "alias, which",
    [
        ("linpred", "linear"),
        ("linpred_precision", "linear-precision"),
        ("linear_precision", "linear-precision"),
    ],
)
def test_predict_which_aliases_results(alias, which):
    # The deprecated aliases give the predictions of the names they stand
    # for, with a FutureWarning, also in predict and get_prediction of the
    # results
    endog, exog, exog_prec = _income_arrays()
    res = BetaModel(endog, exog, exog_precision=exog_prec).fit()
    params = np.asarray(res.params)
    if which == "linear":
        expected = exog @ params[:3]
    else:
        expected = exog_prec @ params[3:]
    match = f'Use which="{which}" instead'
    with pytest.warns(FutureWarning, match=match):
        pred = res.predict(which=alias)
    assert_allclose(pred, expected, rtol=1e-12)
    with pytest.warns(FutureWarning, match=match):
        pred = res.get_prediction(which=alias)
    assert_allclose(pred.predicted, expected, rtol=1e-12)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        pred = res.get_prediction(which=which)
    assert_allclose(pred.predicted, expected, rtol=1e-12)


def test_predict_which_invalid():
    mod, params, _ = _link_case("logit", "log")
    with pytest.raises(ValueError, match="which = junk is not available"):
        mod.predict(params, which="junk")


@pytest.mark.parametrize("new_data", [False, True])
def test_get_distribution_links(new_data):
    mod, params, _ = _link_case("cloglog", "identity")
    exog_arg, exog_prec_arg, exog, exog_prec = _predict_new_data(new_data)
    mu = -np.expm1(-np.exp(exog @ params[:3]))
    phi = exog_prec @ params[3:]

    alpha, beta = mod.get_distribution_params(
        params, exog=exog_arg, exog_precision=exog_prec_arg
    )
    assert_allclose(alpha, mu * phi, rtol=1e-12)
    assert_allclose(beta, (1 - mu) * phi, rtol=1e-12)

    mean, var = mod.get_distribution(
        params, exog=exog_arg, exog_precision=exog_prec_arg
    ).stats()
    assert_allclose(mean, mu, rtol=1e-12)
    assert_allclose(var, mu * (1 - mu) / (1 + phi), rtol=1e-12)

    # from the default start, BFGS reaches the same optimum but stops short
    # of its gradient tolerance with older numpy and scipy (ConvergenceWarning)
    res = mod.fit(start_params=params)
    p = np.asarray(res.params)
    mu = -np.expm1(-np.exp(exog @ p[:3]))
    phi = exog_prec @ p[3:]
    alpha, beta = res.get_distribution_params(
        exog=exog_arg, exog_precision=exog_prec_arg
    )
    assert_allclose(alpha, mu * phi, rtol=1e-12)
    assert_allclose(beta, (1 - mu) * phi, rtol=1e-12)


class TestBetaIncome:

    @classmethod
    def setup_class(cls):

        formula = "I(food/income) ~ income + persons"
        mgr = FormulaManager()
        exog_prec = mgr.get_matrices("~ persons", income)
        mod_income = BetaModel.from_formula(
            formula,
            income,
            exog_precision=exog_prec,
            link_precision=links.Log()
            )
        res_income = mod_income.fit(method="newton")

        mod_restricted = BetaModel.from_formula(
            formula,
            income,
            link_precision=links.Log()
            )
        res_restricted = mod_restricted.fit(method="newton")

        cls.res1 = res_income
        cls.resr = res_restricted

    def test_score_test(self):
        res1 = self.res1
        resr = self.resr
        params_restr = np.concatenate([resr.params, [0]])
        r_matrix = np.zeros((1, len(params_restr)))
        r_matrix[0, -1] = 1
        exog_prec_extra = res1.model.exog_precision[:, 1:]

        from statsmodels.base._parameter_inference import score_test
        sc1 = score_test(res1, params_constrained=params_restr,
                         k_constraints=1)
        sc2 = score_test(resr, exog_extra=(None, exog_prec_extra))
        assert_allclose(sc2[:2], sc1[:2])

        sc1_hc = score_test(res1, params_constrained=params_restr,
                            k_constraints=1, r_matrix=r_matrix, cov_type="HC0",
                            demean=True)
        sc2_hc = score_test(resr, exog_extra=(None, exog_prec_extra),
                            cov_type="HC0", demean=True)
        assert_allclose(sc2_hc[:2], sc1_hc[:2])

    @pytest.mark.parametrize(
        "which", ["mean", "linear", "precision", "linear-precision", "var"]
    )
    def test_predict_after_remove_data(self, which):
        # Predictions for new data with exog_precision do not need the data
        # of the model, so they are the same after remove_data. A new model
        # is needed because remove_data changes the model.
        formula = "I(food/income) ~ income + persons"
        exog_prec = FormulaManager().get_matrices("~ persons", income)
        # Newton, as in setup_class: whether BFGS reports convergence on these
        # data depends on the BLAS kernel
        mod = BetaModel.from_formula(formula, income, exog_precision=exog_prec)
        res = mod.fit(method="newton")
        params = np.asarray(res.params)
        new = pd.DataFrame({"income": [30.0, 50, 70, 90], "persons": [1, 2, 4, 6]})
        exog_new = np.column_stack([np.ones(4), new["income"], new["persons"]])
        prec_new = exog_new[:, [0, 2]]
        lin = exog_new @ params[:3]
        lin_prec = prec_new @ params[3:]
        mu = 1 / (1 + np.exp(-lin))
        phi = np.exp(lin_prec)
        expected = {
            "mean": mu,
            "linear": lin,
            "precision": phi,
            "linear-precision": lin_prec,
            "var": mu * (1 - mu) / (1 + phi),
        }[which]

        def predictions():
            out = [res.predict(new, exog_precision=prec_new, which=which)]
            out.extend(res.get_distribution_params(new, exog_precision=prec_new))
            out.extend(res.get_distribution(new, exog_precision=prec_new).stats())
            distr = res.model.get_distribution(params, exog_new, exog_precision=prec_new)
            out.extend(distr.stats())
            if which != "mean":
                # get_prediction of the mean reads model.exog in the base class
                pred = res.get_prediction(new, exog_precision=prec_new, which=which)
                out.extend([pred.predicted, pred.se])
            return [np.asarray(val) for val in out]

        before = predictions()
        assert_allclose(before[0], expected, rtol=1e-12)
        assert_allclose(before[5], mu, rtol=1e-12)
        assert_allclose(before[6], mu * (1 - mu) / (1 + phi), rtol=1e-12)
        res.remove_data()
        assert res.model.exog is None
        after = predictions()
        assert len(after) == len(before)
        for val, val0 in zip(after, before, strict=True):
            assert_allclose(val, val0, rtol=1e-13)

    def test_influence(self):
        # currently only smoke test
        res1 = self.res1
        from statsmodels.stats.outliers_influence import MLEInfluence

        influ0 = MLEInfluence(res1)
        influ = res1.get_influence()
        attrs = ["cooks_distance", "d_fittedvalues", "d_fittedvalues_scaled",
                 "d_params", "dfbetas", "hat_matrix_diag", "resid_studentized"
                 ]
        for attr in attrs:
            getattr(influ, attr)

        frame = influ.summary_frame()
        frame0 = influ0.summary_frame()
        assert_allclose(frame, frame0, rtol=1e-13, atol=1e-13)

    def test_influence_generalized_leverage(self):
        # diagonal of the generalized leverage D (-H)^{-1} L, with
        # D = d mean / d params, L = d score_obs / d endog and H the Hessian,
        # all from numerical derivatives of the scipy beta log-density
        res1 = self.res1
        params = np.asarray(res1.params)
        endog = res1.model.endog
        exog = res1.model.exog
        exog_prec = np.asarray(res1.model.exog_precision)
        k_mean = exog.shape[1]

        def llobs_lin(y, lin, lin_prec):
            mu, phi = special.expit(lin), np.exp(lin_prec)
            return stats.beta.logpdf(y, mu * phi, (1 - mu) * phi)

        def loglike(p):
            return llobs_lin(endog, exog @ p[:k_mean], exog_prec @ p[k_mean:]).sum()

        lin, lin_prec = exog @ params[:k_mean], exog_prec @ params[k_mean:]
        # cross derivatives of the log-density of each observation with
        # respect to its endog and its two linear predictors
        h = 1e-4

        def cross(dlin, dlin_prec):
            return (
                llobs_lin(endog + h, lin + dlin, lin_prec + dlin_prec)
                - llobs_lin(endog + h, lin - dlin, lin_prec - dlin_prec)
                - llobs_lin(endog - h, lin + dlin, lin_prec + dlin_prec)
                + llobs_lin(endog - h, lin - dlin, lin_prec - dlin_prec)
            ) / (4 * h * h)

        dsdy = np.column_stack(
            [exog * cross(h, 0)[:, None], exog_prec * cross(0, h)[:, None]]
        )
        dmu = approx_fprime(
            params, lambda p: special.expit(exog @ p[:k_mean]), centered=True
        )
        hess = approx_hess3(params, loglike)
        leverage = np.sum(dmu * np.linalg.solve(-hess, dsdy.T).T, axis=1)

        infl = res1.get_influence()
        assert_allclose(infl.hat_matrix_diag, leverage, rtol=1e-4)


def test_hessian_observed_argument():
    # `observed` must be honored when supplied, and only fall back to
    # hess_type when it is None
    formula = "methylation ~ gender + CpG"
    mod = BetaModel.from_formula(formula, methylation,
                                 exog_precision_formula="~ age",
                                 link_precision=links.Log())
    res = mod.fit()
    params = res.params

    hess_obs = mod.hessian(params, observed=True)
    hess_eim = mod.hessian(params, observed=False)
    assert not np.allclose(hess_obs, hess_eim)

    # the default follows hess_type, which fit sets to "oim"
    assert mod.hess_type == "oim"
    assert_allclose(mod.hessian(params), hess_obs, rtol=1e-13)

    mod.hess_type = "eim"
    assert_allclose(mod.hessian(params), hess_eim, rtol=1e-13)

    # an explicit argument still wins over hess_type
    assert_allclose(mod.hessian(params, observed=True), hess_obs, rtol=1e-13)


def test_sqrt_precision_link():
    # observations with large residuals gave a negative approximation of the
    # precision, and the start values of the square root link were nan
    rng = np.random.default_rng(90215)
    exog = np.column_stack([np.ones(200), rng.standard_normal(200)])
    mean = special.expit(exog @ [0.2, 0.8])
    endog = rng.beta(1.5 * mean, 1.5 * (1 - mean))
    endog = np.clip(endog, 1e-6, 1 - 1e-6)
    res = BetaModel(endog, exog, link_precision=links.Sqrt()).fit(disp=False)
    # with a constant precision the links parametrize the same model
    ref = BetaModel(endog, exog).fit(disp=False)
    assert_allclose(res.llf, ref.llf, rtol=1e-8)
    assert_allclose(res.params[:2], ref.params[:2], rtol=1e-4)
    assert_allclose(res.params[2] ** 2, np.exp(ref.params[2]), rtol=1e-4)


@pytest.mark.parametrize("cov_type", [None, "nonrobust", "HC0"])
def test_fit_after_eim_fit(cov_type):
    # A fit with cov_type="eim" must not change the covariance of later fits
    # of the same model: they use the observed information like a new model
    formula = "methylation ~ gender + CpG"
    kwargs = {"exog_precision_formula": "~ age", "link_precision": links.Log()}
    kwds = {} if cov_type is None else {"cov_type": cov_type}
    res_new = BetaModel.from_formula(formula, methylation, **kwargs).fit(**kwds)

    mod = BetaModel.from_formula(formula, methylation, **kwargs)
    res_eim = mod.fit(cov_type="eim")
    res = mod.fit(**kwds)
    # the same computation as for the new model
    assert_allclose(res.params, res_new.params, rtol=1e-12)
    assert_allclose(res.bse, res_new.bse, rtol=1e-12)
    assert mod.hess_type == "oim"
    # the expected information gives other standard errors
    assert not np.allclose(res.bse, res_eim.bse, rtol=1e-3, atol=0)


def test_summary_after_remove_data():
    # summary() must still work after remove_data() has been called
    model = "I(food/income) ~ income + persons"
    res = BetaModel.from_formula(model, income).fit()

    assert isinstance(res.summary(), Summary)
    res.remove_data()
    assert isinstance(res.summary(), Summary)


@pytest.mark.parametrize("which", ["precision", "linear-precision", "var"])
def test_predict_new_exog_constant_precision(which):
    # The precision of the default model is a constant: predictions for new
    # rows of exog do not need an exog_precision
    res = BetaModel.from_formula("I(food/income) ~ income + persons", income).fit()
    params = np.asarray(res.params)
    new = pd.DataFrame({"income": [30.0, 50, 70, 90, 110], "persons": [1, 2, 3, 4, 6]})
    exog_new = np.column_stack([np.ones(5), new["income"], new["persons"]])
    mu = 1 / (1 + np.exp(-exog_new @ params[:3]))
    phi = np.exp(params[3])
    if which == "precision":
        expected = np.full(5, phi)
    elif which == "linear-precision":
        expected = np.full(5, params[3])
    else:
        expected = mu * (1 - mu) / (1 + phi)

    assert_allclose(res.predict(new, which=which), expected, rtol=1e-12)
    assert_allclose(res.model.predict(params, exog_new, which=which), expected, rtol=1e-12)
    # a single row as a 1-dim exog gives a scalar, as the mean does
    pred0 = res.model.predict(params, exog_new[0], which=which)
    assert np.ndim(pred0) == 0
    assert_allclose(pred0, expected[0], rtol=1e-12)
    pred = res.get_prediction(new, which=which)
    assert_allclose(pred.predicted, expected, rtol=1e-12)
    # without exog, one prediction for each row of the model
    assert_equal(np.shape(res.model.predict(params, which=which)), (38,))

    alpha, beta = res.get_distribution_params(exog=new)
    assert_allclose(alpha, mu * phi, rtol=1e-12)
    assert_allclose(beta, (1 - mu) * phi, rtol=1e-12)
    mean, var = res.get_distribution(exog=new).stats()
    assert_allclose(mean, mu, rtol=1e-12)
    assert_allclose(var, mu * (1 - mu) / (1 + phi), rtol=1e-12)
    mean, var = res.model.get_distribution(params, exog=exog_new).stats()
    assert_allclose(mean, mu, rtol=1e-12)
    assert_allclose(var, mu * (1 - mu) / (1 + phi), rtol=1e-12)


@pytest.mark.parametrize("columns", [[2], [0, 2], "ones", "twos"])
def test_predict_new_exog_precision_columns(columns):
    # Only a model created without exog_precision has a constant precision
    # for new rows of exog. An exog_precision given when the model is
    # created, even a constant column, is not treated as constant: new rows
    # of exog need an exog_precision. A column of ones with another number of
    # rows is deprecated
    endog = (income["food"] / income["income"]).to_numpy()
    exog = np.column_stack([np.ones(len(endog)), income["income"], income["persons"]])
    if columns == "ones":
        exog_prec = np.ones((len(endog), 1))
    elif columns == "twos":
        exog_prec = np.full((len(endog), 1), 2.0)
    else:
        exog_prec = exog[:, columns]
    mod = BetaModel(endog, exog, exog_precision=exog_prec)
    k_prec = exog_prec.shape[1]
    params = np.array([-0.6, -0.01, 0.1, 0.5, 0.05])[: 3 + k_prec]
    expected = np.exp(exog_prec @ params[3:])
    assert_allclose(mod.predict(params, which="precision"), expected, rtol=1e-12)
    if columns == "ones":
        with pytest.warns(FutureWarning, match="a column of ones"):
            pred = mod.predict(params, exog[:5], which="precision")
        assert_allclose(pred, expected[:5], rtol=1e-12)
    else:
        with pytest.raises(ValueError, match="exog_precision is required"):
            mod.predict(params, exog[:5], which="precision")
    # with as many rows, the model's exog_precision is used with a warning
    with pytest.warns(FutureWarning, match="Pass exog_precision for new data"):
        pred = mod.predict(params, exog, which="precision")
    assert_allclose(pred, expected, rtol=1e-12)


@pytest.mark.parametrize(
    "k_mean, exog_new",
    [
        (1, np.ones(5)),
        (1, 1.0),
        (1, np.ones((4, 2))),
        (2, "abc"),
        (2, 1.0),
        (2, np.ones(5)),
        (2, np.ones((4, 7))),
        (2, np.ones((4, 1))),
        (2, np.ones((2, 3, 2))),
        (2, np.array([["a", "b"]] * 3)),
    ],
)
@pytest.mark.parametrize("which", ["precision", "linear-precision", "var"])
def test_predict_unusable_exog_constant_precision(k_mean, exog_new, which):
    # the precision of a column of ones does not use exog, so that an exog
    # that the mean cannot use must not give values
    endog = (income["food"] / income["income"]).to_numpy()
    nobs = len(endog)
    exog = np.column_stack([np.ones(nobs), income["income"] / 100])[:, :k_mean]
    mod = BetaModel(endog, exog, exog_precision=np.ones((nobs, 1)))
    params = np.array([-0.6, 0.1, 3.0])[-(k_mean + 1) :]
    # the mean of "var" raises first for some of these
    with pytest.raises((ValueError, TypeError)):
        mod.predict(params, exog_new, which=which)


@pytest.mark.parametrize("how", ["arrays", "pickle", "precision-formula"])
def test_predict_new_exog_default_precision(how):
    # Whether the model was created without exog_precision is stored with
    # the model, so a pickled model keeps it. A precision formula with only
    # a constant gives an exog_precision, so new rows of exog need an
    # exog_precision, which is deprecated for a column of ones
    endog = (income["food"] / income["income"]).to_numpy()
    exog = np.column_stack([np.ones(len(endog)), income["income"], income["persons"]])
    exog_new = np.column_stack([np.ones(5), [30.0, 50, 70, 90, 110], [1, 2, 3, 4, 6]])
    if how == "precision-formula":
        formula = "I(food/income) ~ income + persons"
        res = BetaModel.from_formula(formula, income, exog_precision_formula="~ 1").fit()
    else:
        res = BetaModel(endog, exog).fit()
    if how == "pickle":
        fh = io.BytesIO()
        res.save(fh)
        fh.seek(0)
        res = type(res).load(fh)
    params = np.asarray(res.params)
    phi = np.exp(params[3])
    if how == "precision-formula":
        with pytest.warns(FutureWarning, match="a column of ones"):
            pred = res.model.predict(params, exog_new, which="precision")
        assert_allclose(pred, np.full(5, phi), rtol=1e-12)
    else:
        pred = res.model.predict(params, exog_new, which="precision")
        assert_allclose(pred, np.full(5, phi), rtol=1e-12)
        mu = 1 / (1 + np.exp(-exog_new @ params[:3]))
        pred = res.predict(exog_new, which="var")
        assert_allclose(pred, mu * (1 - mu) / (1 + phi), rtol=1e-12)


def _varying_precision_new_exog():
    # model with a varying precision, and new data with other values of
    # income and persons, but as many rows as the model
    endog = (income["food"] / income["income"]).to_numpy()
    nobs = len(endog)
    exog = np.column_stack([np.ones(nobs), income["income"], income["persons"]])
    res = BetaModel(endog, exog, exog_precision=exog[:, [0, 2]]).fit(disp=0)
    params = np.asarray(res.params)
    exog_new = exog.copy()
    exog_new[:, 1] *= 1.5
    exog_new[:, 2] += 1
    exog_prec_new = exog_new[:, [0, 2]]
    mu_new = 1 / (1 + np.exp(-exog_new @ params[:3]))
    # the precision of the model's rows, used without exog_precision
    linpred_prec = exog[:, [0, 2]] @ params[3:]
    linpred_prec_new = exog_prec_new @ params[3:]
    return res, exog_new, exog_prec_new, mu_new, linpred_prec, linpred_prec_new


@pytest.mark.parametrize("which", ["precision", "linear-precision", "var"])
def test_predict_new_exog_varying_precision(which):
    # If the precision varies, predictions that involve the precision for a
    # new exog need exog_precision. Without it, an exog with as many rows as
    # the model uses the model's exog_precision with a FutureWarning, as
    # before; an exog with another number of rows raises.
    res, exog_new, exog_prec_new, mu_new, lin_model, lin_new = (
        _varying_precision_new_exog()
    )
    params = np.asarray(res.params)
    expected = {}
    for key, lin in [("model", lin_model), ("new", lin_new)]:
        if which == "precision":
            expected[key] = np.exp(lin)
        elif which == "linear-precision":
            expected[key] = lin
        else:
            expected[key] = mu_new * (1 - mu_new) / (1 + np.exp(lin))

    with pytest.warns(FutureWarning, match="Pass exog_precision for new data"):
        pred = res.predict(exog_new, which=which)
    assert_allclose(pred, expected["model"], rtol=1e-12)
    with pytest.warns(FutureWarning, match="Pass exog_precision for new data"):
        pred = res.get_prediction(exog_new, which=which)
    assert_allclose(pred.predicted, expected["model"], rtol=1e-12)

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        pred = res.predict(exog_new, exog_precision=exog_prec_new, which=which)
        pred_mean = res.predict(exog_new[:5])
    assert_allclose(pred, expected["new"], rtol=1e-12)
    assert_allclose(pred_mean, mu_new[:5], rtol=1e-12)

    for exog_rows in (exog_new[:5], exog_new[:1]):
        with pytest.raises(ValueError, match="exog_precision is required"):
            res.predict(exog_rows, which=which)
    with pytest.raises(ValueError, match="exog_precision is required"):
        res.get_prediction(exog_new[:5], which=which)
    # a single 1-dim row is one row
    with pytest.raises(ValueError, match="exog_precision is required"):
        res.model.predict(params, exog_new[0], which=which)


@pytest.mark.parametrize(
    "method", ["results-params", "model-params", "results-distr", "model-distr"]
)
def test_distribution_new_exog_varying_precision(method):
    res, exog_new, exog_prec_new, mu_new, lin_model, lin_new = (
        _varying_precision_new_exog()
    )
    params = np.asarray(res.params)

    def distribution_params(exog, **kwds):
        if method == "results-params":
            return res.get_distribution_params(exog=exog, **kwds)
        elif method == "model-params":
            return res.model.get_distribution_params(params, exog=exog, **kwds)
        elif method == "results-distr":
            return res.get_distribution(exog=exog, **kwds).args
        return res.model.get_distribution(params, exog=exog, **kwds).args

    with pytest.warns(FutureWarning, match="Pass exog_precision for new data"):
        alpha, beta = distribution_params(exog_new)
    assert_allclose(alpha, mu_new * np.exp(lin_model), rtol=1e-12)
    assert_allclose(beta, (1 - mu_new) * np.exp(lin_model), rtol=1e-12)

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        alpha, beta = distribution_params(exog_new, exog_precision=exog_prec_new)
    assert_allclose(alpha, mu_new * np.exp(lin_new), rtol=1e-12)
    assert_allclose(beta, (1 - mu_new) * np.exp(lin_new), rtol=1e-12)

    for exog_rows in (exog_new[:5], exog_new[:1]):
        with pytest.raises(ValueError, match="exog_precision is required"):
            distribution_params(exog_rows)


def test_hessian_factor_reassembles_hessian():
    # hessian() calls score_hessian_factor() directly rather than going
    # through hessian_factor(), so the latter is only exercised by
    # explicitly reassembling the Hessian from its output and checking it
    # against hessian()'s own result.
    model = "I(food/income) ~ income + persons"
    mod = BetaModel.from_formula(model, income)
    res = mod.fit()
    params = np.asarray(res.params)

    for observed in (True, False):
        hf11, hf12, hf22 = mod.hessian_factor(params, observed=observed)
        d11 = (mod.exog.T * hf11).dot(mod.exog)
        d12 = (mod.exog.T * hf12).dot(mod.exog_precision)
        d22 = (mod.exog_precision.T * hf22).dot(mod.exog_precision)
        reassembled = np.block([[d11, d12], [d12.T, d22]])
        assert_allclose(reassembled, mod.hessian(params, observed=observed),
                        rtol=1e-12)


@pytest.fixture(scope="module")
def income_r():
    # results and values of R, results/generate_results_betareg_inference.R
    endog, exog, exog_prec = _income_arrays()
    mod = BetaModel(endog, exog, exog_precision=exog_prec)
    res = mod.fit(disp=0, method="newton", tol=1e-12)
    ref = pd.read_csv(res_dir / "results_betareg_inference.csv")
    return res, {case: d["value"].to_numpy() for case, d in ref.groupby("case")}


def test_opg_sandwich_r(income_r):
    # sandwich::vcovOPG and the sandwich with the observed information, both
    # without a small-sample factor
    res, ref = income_r
    assert_allclose(res.params, ref["params"], rtol=1e-7)
    assert_allclose(res.bse, ref["bse"], rtol=1e-6)
    assert_allclose(res.bsejac, ref["opg"], rtol=1e-6)
    assert_allclose(res.bsejhj, ref["sandwich"], rtol=1e-6)


@pytest.mark.parametrize(
    "which, kind",
    [
        (which, kind)
        for which in ("mean", "linear", "precision", "var")
        for kind in ("new", "average", "weighted")
        # which="linear" does not use average
        if which != "linear" or kind == "new"
    ],
)
def test_get_prediction_r(income_r, which, kind):
    # delta method predictions of marginaleffects with the same covariance
    res, ref = income_r
    expected = ref[f"{which}_{kind}"].reshape(4, -1).copy()
    kwds = {}
    if kind == "new":
        ix = [0, 9, 29]
        kwds["exog"] = res.model.exog[ix]
        kwds["exog_precision"] = res.model.exog_precision[ix]
    else:
        kwds["average"] = True
    if kind == "weighted":
        # agg_weights are not normalized, those of marginaleffects are
        weights = res.model.exog[:, 2]
        kwds["agg_weights"] = weights / weights.mean()
    if which == "mean" and kind == "new":
        # the interval of the linear predictor is transformed to the mean
        expected[2:] = ref["mean_new_endpoint"].reshape(2, -1)
    pred = res.get_prediction(which=which, **kwds)
    assert_allclose(np.ravel(pred.predicted), expected[0], rtol=1e-7)
    # rtol: numerical derivatives of marginaleffects
    assert_allclose(np.ravel(pred.se), expected[1], rtol=1e-5)
    ci = pred.conf_int().reshape(-1, 2)
    assert_allclose(ci.T, expected[2:], rtol=1e-5)


@pytest.mark.parametrize("precision_link", list(PRECISION_LINKS))
@pytest.mark.parametrize("mean_link", list(MEAN_LINKS))
def test_loglike_derivatives_links(mean_link, precision_link):
    mod, params, loglike_obs = _link_case(mean_link, precision_link)

    def loglike(p):
        return loglike_obs(p).sum()

    # the model and scipy use different, equivalent formulas: the gammaln
    # terms cancel to about 3e-14 absolute, up to 2e-12 relative for the
    # smallest log-densities with older numpy and scipy
    assert_allclose(mod.loglikeobs(params), loglike_obs(params), rtol=1e-10)
    assert_allclose(mod.loglike(params), loglike(params), rtol=1e-12)

    # central differences of the scipy log-likelihood are accurate to about
    # 1e-7 relative here
    score = mod.score(params)
    assert_allclose(score, approx_fprime(params, loglike, centered=True), rtol=1e-5)
    score_obs = mod.score_obs(params)
    score_obs_num = approx_fprime(params, loglike_obs, centered=True)
    # some elements are close to zero: the error of the numerical derivative
    # scales with the largest element
    atol = 1e-6 * np.abs(score_obs_num).max()
    assert_allclose(score_obs, score_obs_num, rtol=1e-5, atol=atol)
    assert_allclose(score_obs.sum(0), score, rtol=1e-12)

    # the observed Hessian is the derivative of the score checked above
    hess = mod.hessian(params, observed=True)
    assert_allclose(hess, approx_fprime(params, mod.score, centered=True), rtol=1e-5)

    # the expected Hessian from the Fisher information of the beta law
    _, inv_mean, dinv_mean, _ = MEAN_LINKS[mean_link]
    _, inv_prec, dinv_prec, _ = PRECISION_LINKS[precision_link]
    exog, exog_prec = mod.exog, mod.exog_precision
    lin, lin_prec = exog @ params[:3], exog_prec @ params[3:]
    hf11, hf12, hf22 = _beta_expected_hessian_factors(
        inv_mean(lin), inv_prec(lin_prec), dinv_mean(lin), dinv_prec(lin_prec)
    )
    hess_eim = np.block(
        [
            [(exog.T * hf11) @ exog, (exog.T * hf12) @ exog_prec],
            [(exog_prec.T * hf12) @ exog, (exog_prec.T * hf22) @ exog_prec],
        ]
    )
    assert_allclose(mod.hessian(params, observed=False), hess_eim, rtol=1e-10)


@pytest.mark.parametrize("precision_link", list(PRECISION_LINKS))
@pytest.mark.parametrize("mean_link", list(MEAN_LINKS))
def test_score_hessian_factor_links(mean_link, precision_link):
    # derivatives of the log-density of each observation with respect to
    # its two linear predictors
    mod, params, _ = _link_case(mean_link, precision_link)
    _, inv_mean, dinv_mean, _ = MEAN_LINKS[mean_link]
    _, inv_prec, dinv_prec, _ = PRECISION_LINKS[precision_link]
    endog = mod.endog
    lin, lin_prec = mod.exog @ params[:3], mod.exog_precision @ params[3:]

    def llobs(dlin, dlin_prec):
        mu, phi = inv_mean(lin + dlin), inv_prec(lin_prec + dlin_prec)
        return stats.beta.logpdf(endog, mu * phi, (1 - mu) * phi)

    # first and second central differences; the log-density of scipy is
    # accurate to about 1e-14, so the second differences need a larger step
    h = 1e-5
    d1 = (llobs(h, 0) - llobs(-h, 0)) / (2 * h)
    d2 = (llobs(0, h) - llobs(0, -h)) / (2 * h)
    h = 3e-3
    ll0 = llobs(0, 0)
    d11 = (llobs(h, 0) - 2 * ll0 + llobs(-h, 0)) / h**2
    d22 = (llobs(0, h) - 2 * ll0 + llobs(0, -h)) / h**2
    d12 = (llobs(h, h) - llobs(h, -h) - llobs(-h, h) + llobs(-h, -h)) / (4 * h**2)

    sf1, sf2 = mod.score_hessian_factor(params)
    # some elements are close to zero: the error of the first differences
    # scales with the largest element
    assert_allclose(sf1, d1, rtol=1e-6, atol=1e-7 * np.abs(d1).max())
    assert_allclose(sf2, d2, rtol=1e-6, atol=1e-7 * np.abs(d2).max())
    assert_allclose(mod.score_factor(params), (sf1, sf2), rtol=1e-13)

    (sf1_h, sf2_h), hf = mod.score_hessian_factor(params, return_hessian=True)
    assert_allclose(sf1_h, sf1, rtol=1e-13)
    assert_allclose(sf2_h, sf2, rtol=1e-13)
    for factor, expected in zip(hf, (d11, d12, d22), strict=True):
        # the error of the second differences is up to about 1e-5 of the
        # largest element, and some elements are close to zero
        atol = 1e-4 * np.abs(expected).max()
        assert_allclose(factor, expected, rtol=1e-4, atol=atol)

    _, hf_eim = mod.score_hessian_factor(params, return_hessian=True, observed=False)
    expected = _beta_expected_hessian_factors(
        inv_mean(lin), inv_prec(lin_prec), dinv_mean(lin), dinv_prec(lin_prec)
    )
    assert_allclose(hf_eim, expected, rtol=1e-10)


@pytest.mark.parametrize(
    "mean_link, precision_link",
    [(link, "log") for link in MEAN_LINKS] + [("logit", "identity"), ("logit", "sqrt")],
)
def test_fit_matches_direct_mle(mean_link, precision_link):
    mod, params, loglike_obs = _link_case(mean_link, precision_link)
    # BFGS can stop where rounding of the log-likelihood prevents progress.
    # Whether its gradient is then below the tolerance depends on the last
    # bits of the start values, and so on the BLAS kernel. The estimate is
    # checked against a second optimizer below.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        res = mod.fit()

    def nll(p):
        return -loglike_obs(p).sum()

    # a second algorithm: trust-region Newton on the scipy log-likelihood
    # with numerical derivatives, started away from the estimate
    opt = optimize.minimize(
        nll,
        np.asarray(res.params) * 1.05,
        method="trust-exact",
        jac=lambda p: approx_fprime(p, nll, centered=True),
        hess=lambda p: approx_hess3(p, nll),
        options={"gtol": 1e-5},
    )
    # the two optimizers agree to about 3e-6 (relative)
    assert_allclose(res.params, opt.x, rtol=1e-4)
    assert_allclose(res.llf, -opt.fun, rtol=1e-10)
    # standard errors from the numerical Hessian at the estimate, accurate to
    # about 2e-6
    bse = np.sqrt(np.diag(np.linalg.inv(approx_hess3(np.asarray(res.params), nll))))
    assert_allclose(res.bse, bse, rtol=1e-4)


@pytest.fixture(scope="module")
def betareg_links():
    # reference values from R, see results/generate_results_betareg.R
    table = pd.read_csv(res_dir / "results_betareg_links.csv")
    return table.groupby(["link", "link_phi", "stat"])["value"].apply(np.asarray)


def _fit_quiet(mod, **kwds):
    # BFGS can report precision loss at this tolerance, see
    # test_fit_matches_direct_mle
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        return mod.fit(gtol=1e-8, **kwds)


@pytest.mark.parametrize(
    "mean_link, precision_link",
    [(link, "log") for link in MEAN_LINKS] + [("logit", "identity"), ("logit", "sqrt")],
)
def test_links_betareg(betareg_links, mean_link, precision_link):
    res2 = betareg_links["cauchit" if mean_link == "cauchy" else mean_link]
    res2 = res2[precision_link]
    mod = _link_case(mean_link, precision_link)[0]
    res = _fit_quiet(mod)
    # limited by the optimizer
    assert_allclose(res.params, res2["params"], rtol=2e-6)
    assert_allclose(res.llf, res2["llf"], rtol=1e-10)
    assert_allclose(res.aic, res2["aic"], rtol=1e-10)
    assert_allclose(res.bic, res2["bic"], rtol=1e-10)
    # Cox-Snell, betareg reports the squared correlation of the linear
    # predictor and the transformed response instead
    assert_allclose(res.prsquared, res2["prsquared"], rtol=1e-7)

    nobs = len(mod.endog)
    cov_types = {
        "eim": {},
        "nonrobust": {},
        "HC0": {},
        # correction G / (G - 1) * (n - 1) / (n - k), as type HC1 of vcovCL
        "cluster": {"cov_kwds": {"groups": np.arange(nobs) // 4}},
        "HAC": {"cov_kwds": {"maxlags": 2}},
    }
    for cov_type, kwds in cov_types.items():
        bse = _fit_quiet(mod, cov_type=cov_type, **kwds).bse
        assert_allclose(bse, res2[cov_type], rtol=5e-6, err_msg=cov_type)

    assert_allclose(res.fittedvalues[:5], res2["fitted"], rtol=1e-6)
    assert_allclose(res.fitted_precision[:5], res2["precision"], rtol=2e-6)
    assert_allclose(res.resid_pearson[:5], res2["pearson"], rtol=5e-6)
    for which, name in [
        ("mean", "response"), ("linear", "link"), ("precision", "precision")
    ]:
        se = res.get_prediction(which=which).se[:5]
        assert_allclose(se, res2[f"se_{name}"], rtol=5e-6)


@pytest.mark.parametrize("precision_link", list(PRECISION_LINKS))
def test_influence_betareg(betareg_links, precision_link):
    res2 = betareg_links["logit"][precision_link]
    res = _fit_quiet(_link_case("logit", precision_link)[0])
    infl = res.get_influence()
    leverage = res2["gleverage"]
    assert_allclose(infl.hat_matrix_diag[:5], leverage, rtol=5e-6)
    resid = res2["pearson"] / np.sqrt(1 - leverage)
    assert_allclose(infl.resid_studentized[:5], resid, rtol=5e-6)
    # one-step changes from the scores and the observed information in R
    # values close to zero have the absolute error of the others
    dfbetas = res2["dfbetas"].reshape(5, -1, order="F")
    assert_allclose(infl.dfbetas[:5], dfbetas, rtol=5e-6, atol=1e-6)
    assert_allclose(infl.cooks_distance[0][:5], res2["cooks"], rtol=1e-5)
    # change of the fitted mean for the change of the mean parameters
    mu = res2["fitted"]
    dparams = dfbetas[:, :3] * res2["nonrobust"][:3]
    dfitted = mu * (1 - mu) * np.sum(res.model.exog[:5] * dparams, axis=1)
    assert_allclose(infl.d_fittedvalues[:5], dfitted, rtol=1e-5)


@pytest.mark.parametrize("cov_type", [None, "nonrobust", "eim", "EIM", "HC0"])
def test_fit_cov_type(cov_type):
    mod, _, loglike_obs = _link_case("probit", "sqrt")
    kwds = {} if cov_type is None else {"cov_type": cov_type}
    res = mod.fit(**kwds)
    params = np.asarray(res.params)
    exog, exog_prec = mod.exog, mod.exog_precision
    hess = approx_hess3(params, lambda p: loglike_obs(p).sum())
    if cov_type in ("eim", "EIM"):
        lin, lin_prec = exog @ params[:3], exog_prec @ params[3:]
        hf11, hf12, hf22 = _beta_expected_hessian_factors(
            stats.norm.cdf(lin), lin_prec**2, stats.norm.pdf(lin), 2 * lin_prec
        )
        hess_eim = np.block(
            [
                [(exog.T * hf11) @ exog, (exog.T * hf12) @ exog_prec],
                [(exog_prec.T * hf12) @ exog, (exog_prec.T * hf22) @ exog_prec],
            ]
        )
        cov = np.linalg.inv(-hess_eim)
        rtol = 1e-10
    elif cov_type == "HC0":
        score_obs = approx_fprime(params, loglike_obs, centered=True)
        hess_inv = np.linalg.inv(hess)
        cov = hess_inv @ (score_obs.T @ score_obs) @ hess_inv
        rtol = 1e-4
    else:
        cov = np.linalg.inv(-hess)
        rtol = 1e-4
    assert_allclose(res.bse, np.sqrt(np.diag(cov)), rtol=rtol)
    expected_hess_type = "eim" if cov_type in ("eim", "EIM") else "oim"
    assert mod.hess_type == expected_hess_type


def test_llnull_prsquared():
    # the null model has a constant mean and precision, i.e. it is a beta
    # distribution fitted to the response
    mod, _, _ = _link_case("logit", "log")
    res = mod.fit()
    endog = mod.endog
    a, b, _, _ = stats.beta.fit(endog, floc=0, fscale=1)
    llnull = stats.beta.logpdf(endog, a, b).sum()
    assert_allclose(res.llnull, llnull, rtol=1e-8)
    nobs = len(endog)
    assert_allclose(res.prsquared, 1 - np.exp((llnull - res.llf) * 2 / nobs), rtol=1e-6)
    assert_allclose(res.llr, 2 * (res.llf - llnull), rtol=1e-6)
    assert_allclose(res.llr_pvalue, stats.chi2.sf(res.llr, 3), rtol=1e-6)


@pytest.mark.thread_unsafe(reason="changes the global formula engine")
def test_from_formula_engines(engine):
    endog, exog, exog_prec = _income_arrays()
    mod = BetaModel.from_formula(
        "I(food / income) ~ income + persons",
        income,
        exog_precision_formula="~ persons",
        link_precision=links.Identity(),
    )
    assert_allclose(mod.endog, endog, rtol=1e-15)
    assert_allclose(mod.exog, exog, rtol=1e-15)
    assert_allclose(mod.exog_precision, exog_prec, rtol=1e-15)
    assert mod.exog_names[:3] == ["Intercept", "income", "persons"]
    assert len(mod.exog_names) == 5
    assert isinstance(mod.link, links.Logit)
    assert isinstance(mod.link_precision, links.Identity)


def test_llrmixin_set_null_options():
    # BetaResults is the only class in the codebase that mixes in
    # _LLRMixin without overriding set_null_options (discrete_model.py's
    # DiscreteResults defines its own, shadowing the mixin's version for
    # every discrete model) -- so this is the only place its actual body
    # can be exercised at all.
    model = "I(food/income) ~ income + persons"
    res = BetaModel.from_formula(model, income).fit()

    llnull0 = res.llnull
    assert not hasattr(res, "res_null")

    res.set_null_options(attach_results=True)
    lln = res.llnull
    assert_allclose(lln, llnull0)
    assert hasattr(res, "res_null")
    assert_allclose(res.res_null.llf, lln)

    # llr/llr_pvalue/pseudo_rsquared derive from llnull and must move
    # together with it when the cache is reset via a direct override
    res.set_null_options(llnull=res.llf - 5)
    assert "prsquared" not in res._cache
    assert_allclose(res._cache["llnull"], res.llf - 5)
    assert_allclose(res.llr, -2 * (res.llnull - res.llf))
    assert_allclose(res.pseudo_rsquared(), 1 - res.llf / res.llnull)


def _data_missing(nan_column):
    rng = np.random.default_rng(20261208)
    nobs = 40
    x = rng.standard_normal(nobs)
    z = rng.uniform(1, 3, nobs)
    mu = 1 / (1 + np.exp(-0.3 - 0.5 * x))
    data = pd.DataFrame({"y": rng.beta(20 * mu, 20 * (1 - mu)), "x": x, "z": z})
    data.loc[[3, 17], nan_column] = np.nan
    return data


def _assert_same_fit(res, res_complete):
    assert_equal(res.nobs, res_complete.nobs)
    assert_allclose(res.params, res_complete.params, rtol=1e-10)
    assert_allclose(res.bse, res_complete.bse, rtol=1e-10)
    assert_allclose(res.llf, res_complete.llf, rtol=1e-12)
    assert_allclose(res.llnull, res_complete.llnull, rtol=1e-10)


@pytest.mark.parametrize("precision_formula", [None, "~ z"])
@pytest.mark.parametrize("nan_column", ["y", "x"])
def test_from_formula_missing_values(nan_column, precision_formula):
    # from_formula drops the rows with missing values (missing="drop"):
    # the same results as for the complete rows, also with a precision
    # formula with two columns
    data = _data_missing(nan_column)
    complete = data.dropna()
    res = BetaModel.from_formula(
        "y ~ x", data, exog_precision_formula=precision_formula
    ).fit()
    res_complete = BetaModel.from_formula(
        "y ~ x", complete, exog_precision_formula=precision_formula
    ).fit()
    assert_equal(res.nobs, 38)
    _assert_same_fit(res, res_complete)
    if precision_formula is None:
        exog_prec = np.ones((38, 1))
    else:
        exog_prec = np.column_stack([np.ones(38), complete["z"]])
    assert_allclose(res.model.exog_precision, exog_prec, rtol=1e-15)


@pytest.mark.parametrize("use_pandas", [False, True])
@pytest.mark.parametrize("exog_precision", [None, ["z"], ["const", "z"]])
@pytest.mark.parametrize("nan_column", ["y", "x"])
def test_missing_drop_arrays(nan_column, exog_precision, use_pandas):
    # missing="drop" drops the rows with missing values in endog or exog,
    # with the default exog_precision, one column or two columns, for arrays
    # and pandas
    data = _data_missing(nan_column)
    data.insert(0, "const", 1.0)
    complete = data.notna().all(axis=1).to_numpy()
    endog = data["y"]
    exog = data[["const", "x"]]
    exog_prec = None if exog_precision is None else data[exog_precision]
    if not use_pandas:
        endog = endog.to_numpy()
        exog = exog.to_numpy()
        exog_prec = None if exog_prec is None else exog_prec.to_numpy()
    res = BetaModel(endog, exog, exog_precision=exog_prec, missing="drop").fit()
    exog_prec_complete = None if exog_prec is None else exog_prec[complete]
    res_complete = BetaModel(
        endog[complete], exog[complete], exog_precision=exog_prec_complete
    ).fit()
    assert_equal(res.nobs, 38)
    _assert_same_fit(res, res_complete)
    assert_equal(res.model.exog_names, res_complete.model.exog_names)


@pytest.mark.parametrize("exception", [ValueError, AssertionError])
@pytest.mark.parametrize("value", [0.0, 1.0, -0.5, 1.5])
def test_endog_outside_unit_interval(value, exception):
    # The ValueError is also the AssertionError raised before, with a
    # FutureWarning, until statsmodels 0.18 is released
    endog = (income["food"] / income["income"]).to_numpy(copy=True)
    endog[5] = value
    exog = np.column_stack([np.ones(len(endog)), income["income"]])
    with pytest.warns(FutureWarning, match="Catch ValueError instead"):
        with pytest.raises(exception, match="open interval"):
            BetaModel(endog, exog)


@pytest.mark.parametrize(
    "kind", ["list", "1d", "series", "list-of-rows", "int-column", "dataframe"]
)
def test_exog_precision_array_like(kind):
    # exog_precision accepts any array_like, the same model as the 2-dim
    # float array
    endog = (income["food"] / income["income"]).to_numpy()
    exog = np.column_stack([np.ones(len(endog)), income["income"]])
    persons = income["persons"]
    one_column = kind in ("list", "1d", "series", "int-column")
    if one_column:
        exog_prec2d = persons.to_numpy(dtype=float)[:, None]
        params = np.array([-0.6, -0.01, 3.5])
    else:
        exog_prec2d = np.column_stack([np.ones(len(endog)), persons])
        params = np.array([-0.6, -0.01, 3.5, 0.05])
    if kind == "list":
        exog_prec = persons.tolist()
    elif kind == "1d":
        exog_prec = persons.to_numpy()
    elif kind == "series":
        exog_prec = persons
    elif kind == "int-column":
        exog_prec = persons.to_numpy(dtype=int)[:, None]
    elif kind == "list-of-rows":
        exog_prec = exog_prec2d.tolist()
    else:
        exog_prec = pd.DataFrame(exog_prec2d, columns=["const", "persons"])
    mod = BetaModel(endog, exog, exog_precision=exog_prec)
    mod2d = BetaModel(endog, exog, exog_precision=exog_prec2d)
    assert_allclose(mod.exog_precision, exog_prec2d, rtol=1e-15)
    assert_allclose(mod.loglike(params), mod2d.loglike(params), rtol=1e-13)
    assert_allclose(mod.score(params), mod2d.score(params), rtol=1e-13)
    if kind == "dataframe":
        names = ["precision-const", "precision-persons"]
    elif one_column:
        names = ["precision-1"]
    else:
        names = ["precision-1", "precision-2"]
    assert_equal(mod.exog_names[2:], names)


@pytest.mark.parametrize("use_subset", [True, False])
def test_from_formula_subset_precision_formula(use_subset):
    # The precision formula is evaluated on the same rows as the formula
    rng = np.random.default_rng(20261126)
    data = pd.DataFrame(
        {
            "y": rng.uniform(0.1, 0.9, 30),
            "x": rng.standard_normal(30),
            "z": rng.standard_normal(30),
        },
        index=np.arange(100, 130),
    )
    rows = data.index[:20] if use_subset else data.index
    subset = rows if use_subset else None
    mod = BetaModel.from_formula(
        "y ~ x", data, exog_precision_formula="1 + z", subset=subset
    )
    ones = np.ones(len(rows))
    assert_allclose(mod.exog, np.column_stack([ones, data.loc[rows, "x"]]))
    assert_allclose(
        mod.exog_precision, np.column_stack([ones, data.loc[rows, "z"]])
    )


@pytest.mark.parametrize(
    "weighted, expected",
    [
        (False, [-0.9320639816, 0.0609726070, -1.0515680955, -0.8125598678]),
        (True, [-0.8571252618, 0.0820916307, -1.0180219014, -0.6962286222]),
    ],
)
def test_get_prediction_linear_average_r(weighted, expected):
    # R 4.6.2, betareg 3.2-6 and marginaleffects 1.0.0:
    # avg_predictions(fit, type="link", vcov=V), with wts=persons if weighted,
    # where V is the inverse of the observed information. The values are the
    # estimate, standard error and confidence interval.
    endog, exog, exog_prec = _income_arrays()
    mod = BetaModel(endog, exog, exog_precision=exog_prec)
    res = mod.fit(disp=0, method="newton", tol=1e-12)
    kwds = {}
    if weighted:
        # agg_weights are not normalized, those of marginaleffects are
        persons = exog[:, 2]
        kwds["agg_weights"] = persons / persons.mean()
    pred = res.get_prediction(which="linear", average=True, **kwds)
    assert_allclose(pred.predicted, [expected[0]], rtol=1e-7)
    # rtol: numerical derivatives of marginaleffects
    assert_allclose(pred.se, [expected[1]], rtol=1e-5)
    assert_allclose(pred.conf_int().ravel(), expected[2:], rtol=1e-5)
