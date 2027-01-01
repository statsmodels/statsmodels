"""
Created on Sat Nov 13 12:48:37 2021

Author: Josef Perktod
License: BSD-3
"""

import contextlib
import copy
import warnings

import numpy as np
from numpy.testing import assert_allclose, assert_equal
import pandas as pd
import pytest
from scipy import stats

from statsmodels.base._prediction_inference import PredictionResultsMonotonic
from statsmodels.discrete.count_model import (
    ZeroInflatedGeneralizedPoisson,
    ZeroInflatedNegativeBinomialP,
    ZeroInflatedPoisson,
)
from statsmodels.discrete.discrete_model import (
    BinaryModel,
    GeneralizedPoisson,
    Logit,
    NegativeBinomial,
    NegativeBinomialP,
    Poisson,
    Probit,
)
from statsmodels.discrete.truncated_model import (
    HurdleCountModel,
    TruncatedLFGeneralizedPoisson,
    TruncatedLFNegativeBinomialP,
    TruncatedLFPoisson,
)
from statsmodels.regression.tests.test_gmm_poisson import DATA
from statsmodels.tools.numdiff import approx_fprime
from statsmodels.tools.testing import warns_or_none
from statsmodels.tools.tools import add_constant

from .results import results_predict as resp

# copied from `test_gmm_poisson.TestGMMAddOnestep`
XLISTEXOG2 = "aget aget2 educyr actlim totchr".split()
endog_name = "docvis"
exog_names = "private medicaid".split() + XLISTEXOG2 + ["const"]
endog = DATA[endog_name]
exog = DATA[exog_names]


class CheckPredict:

    def test_basic(self):
        res1 = self.res1
        res2 = self.res2
        # Note we have alpha, stata has lnalpha
        sl1 = slice(self.k_infl, -1, None)
        sl2 = slice(0, -(self.k_infl + 1), None)
        assert_allclose(res1.params[sl1], res2.params[sl2], rtol=self.rtol)
        assert_allclose(res1.bse[sl1], res2.bse[sl2], rtol=30 * self.rtol)
        params1 = np.asarray(res1.params)
        params2 = np.asarray(res2.params)
        assert_allclose(params1[-1], np.exp(params2[-1]), rtol=self.rtol)

    def test_predict(self):
        res1 = copy.deepcopy(self.res1)
        res2 = self.res2
        ex = np.asarray(exog).mean(0)

        # test for which="mean"
        rdf = res2.results_margins_atmeans
        pred = res1.get_prediction(ex, **self.pred_kwds_mean)
        assert_allclose(pred.predicted, rdf["b"].iloc[0], rtol=1e-4)
        assert_allclose(pred.se, rdf["se"].iloc[0], rtol=1e-4, atol=1e-4)
        if isinstance(pred, PredictionResultsMonotonic):
            # default method is endpoint transformation for non-ZI models
            ci = pred.conf_int()[0]
            assert_allclose(ci[0], rdf["ll"].iloc[0], rtol=1e-3, atol=1e-4)
            assert_allclose(ci[1], rdf["ul"].iloc[0], rtol=1e-3, atol=1e-4)

            ci = pred.conf_int(method="delta")[0]
            assert_allclose(ci[0], rdf["ll"].iloc[0], rtol=1e-4, atol=1e-4)
            assert_allclose(ci[1], rdf["ul"].iloc[0], rtol=1e-4, atol=1e-4)
        else:
            ci = pred.conf_int()[0]
            assert_allclose(ci[0], rdf["ll"].iloc[0], rtol=1e-4, atol=1e-4)
            assert_allclose(ci[1], rdf["ul"].iloc[0], rtol=1e-4, atol=1e-4)

        stat, _ = pred.t_test()
        assert_allclose(stat, pred.tvalues, rtol=1e-4, atol=1e-4)

        rdf = res2.results_margins_mean
        pred = res1.get_prediction(average=True, **self.pred_kwds_mean)
        assert_allclose(pred.predicted, rdf["b"].iloc[0], rtol=3e-4)  # self.rtol)
        assert_allclose(pred.se, rdf["se"].iloc[0], rtol=3e-3, atol=1e-4)
        ci = pred.conf_int()[0]
        assert_allclose(ci[0], rdf["ll"].iloc[0], rtol=5e-4, atol=1e-4)
        assert_allclose(ci[1], rdf["ul"].iloc[0], rtol=5e-4, atol=1e-4)

        stat, _ = pred.t_test()
        assert_allclose(stat, pred.tvalues, rtol=1e-4, atol=1e-4)

        # test for which="prob"
        rdf = res2.results_margins_atmeans
        pred = res1.get_prediction(
            ex, which="prob", y_values=np.arange(2), **self.pred_kwds_mean
        )
        assert_allclose(pred.predicted, rdf["b"].iloc[1:3], rtol=3e-4)  # self.rtol)
        assert_allclose(pred.se, rdf["se"].iloc[1:3], rtol=3e-3, atol=1e-4)

        ci = pred.conf_int()
        assert_allclose(ci[:, 0], rdf["ll"].iloc[1:3], rtol=5e-4, atol=1e-4)
        assert_allclose(ci[:, 1], rdf["ul"].iloc[1:3], rtol=5e-4, atol=1e-4)

        stat, _ = pred.t_test()
        assert_allclose(stat, pred.tvalues, rtol=1e-4, atol=1e-4)

        rdf = res2.results_margins_mean
        pred = res1.get_prediction(
            which="prob", y_values=np.arange(2), average=True, **self.pred_kwds_mean
        )
        assert_allclose(pred.predicted, rdf["b"].iloc[1:3], rtol=5e-3)  # self.rtol)
        assert_allclose(pred.se, rdf["se"].iloc[1:3], rtol=3e-3, atol=5e-4)

        ci = pred.conf_int()
        assert_allclose(ci[:, 0], rdf["ll"].iloc[1:3], rtol=5e-4, atol=1e-3)
        assert_allclose(ci[:, 1], rdf["ul"].iloc[1:3], rtol=5e-4, atol=5e-3)

        stat, _ = pred.t_test()
        assert_allclose(stat, pred.tvalues, rtol=1e-4, atol=1e-4)
        stat, _ = pred.t_test(value=pred.predicted)
        assert_equal(stat, 0)

        # test agg_weights
        df6 = exog[:6]
        aw = np.zeros(len(res1.model.endog))
        aw[:6] = 1
        aw /= aw.mean()
        pm6 = res1.get_prediction(
            exog=df6, which="mean", average=True, **self.pred_kwds_6
        )
        dfm6 = pm6.summary_frame()
        pmw = res1.get_prediction(which="mean", average=True, agg_weights=aw)
        dfmw = pmw.summary_frame()
        assert_allclose(pmw.predicted, pm6.predicted, rtol=1e-13)
        assert_allclose(dfmw, dfm6, rtol=1e-6)

    @pytest.mark.thread_unsafe(reason="Uses matplotlib")
    @pytest.mark.matplotlib
    def test_diagnostic(self, close_figures):
        # smoke test for now
        res1 = self.res1

        dia = res1.get_diagnostic(y_max=21)
        res_chi2 = dia.test_chisquare_prob(bin_edges=np.arange(4))
        assert_equal(res_chi2.diff1.shape[1], 3)
        assert_equal(dia.probs_predicted.shape[1], 22)
        # smoke test
        dia.plot_probs(upp_xlim=20)


class CheckExtras:

    def test_predict_linear(self):
        res1 = self.res1
        ex = np.asarray(exog[:5])
        pred = res1.get_prediction(ex, which="linear", **self.pred_kwds_mean)
        k_extra = len(res1.params) - ex.shape[1]
        if k_extra > 0:
            # not zero-inflated models have params_infl first
            ex = np.column_stack((ex, np.zeros((ex.shape[0], k_extra))))
        tt = res1.t_test(ex)
        cip = pred.conf_int()  # assumes no offset
        cit = tt.conf_int()
        assert_allclose(cip, cit, rtol=1e-12)

    def test_score_test(self):
        res1 = self.res1
        modr = self.klass(endog, exog.values[:, :-1])
        resr = modr.fit(method="newton", maxiter=300)
        params_restr = np.concatenate([resr.params[:-1], [0], resr.params[-1:]])
        r_matrix = np.zeros((1, len(params_restr)))
        r_matrix[0, -2] = 1
        exog_extra = res1.model.exog[:, -1:]

        from statsmodels.base._parameter_inference import score_test

        sc1 = score_test(res1, params_constrained=params_restr, k_constraints=1)
        sc2 = score_test(resr, exog_extra=(exog_extra, None))
        assert_allclose(sc2[:2], sc1[:2])

        sc1_hc = score_test(
            res1,
            params_constrained=params_restr,
            k_constraints=1,
            r_matrix=r_matrix,
            cov_type="HC0",
            demean=True,
        )
        sc2_hc = score_test(
            resr, exog_extra=(exog_extra, None), cov_type="HC0", demean=True
        )
        assert_allclose(sc2_hc[:2], sc1_hc[:2])

    def test_score_test_alpha(self):
        # this is mostly sanity check
        # we need heteroscedastic model, i.e., exog_dispersion as comparison
        # res1 = self.res1
        modr = self.klass(endog, exog.values[:, :-1])
        resr = modr.fit(method="newton", maxiter=300)
        params_restr = np.concatenate([resr.params[:], [0]])
        r_matrix = np.zeros((1, len(params_restr)))
        r_matrix[0, -1] = 1
        # use random expg_extra, then we don't reject null
        # exog_extra = res1.model.exog[:, 1:2]
        rs = np.random.RandomState(987125643)
        exog_extra = 0.01 * rs.randn(endog.shape[0])

        from statsmodels.base._parameter_inference import _scorehess_extra, score_test

        # note: we need params for the restricted model here
        # if params is not given, then it will be taked from results instance
        sh = _scorehess_extra(
            resr, exog_extra=None, exog2_extra=exog_extra, hess_kwds=None
        )
        assert not np.isnan(sh[0]).any()

        # sc1 = score_test(res1, params_constrained=params_restr,
        #                  k_constraints=1)
        sc2 = score_test(resr, exog_extra=(None, exog_extra))
        assert sc2[1] > 0.01

        # sc1_hc = score_test(res1, params_constrained=params_restr,
        #                   k_constraints=1, r_matrix=r_matrix, cov_type="HC0")
        sc2_hc = score_test(
            resr, exog_extra=(None, exog_extra), cov_type="HC0", demean=True
        )
        assert sc2_hc[1] > 0.01

    def test_influence(self):
        # currently only smoke test
        res1 = self.res1
        from statsmodels.stats.outliers_influence import MLEInfluence

        influ = MLEInfluence(res1)
        attrs = [
            "cooks_distance",
            "d_fittedvalues",
            "d_fittedvalues_scaled",
            "d_params",
            "dfbetas",
            "hat_matrix_diag",
            "resid_studentized",
        ]
        for attr in attrs:
            getattr(influ, attr)

        influ.summary_frame()


class TestNegativeBinomialPPredict(CheckPredict, CheckExtras):

    @classmethod
    def setup_class(cls):
        cls.klass = NegativeBinomialP
        # using newton has results much closer to Stata than bfgs
        res1 = NegativeBinomialP(endog, exog).fit(method="newton", maxiter=300)
        cls.res1 = res1
        cls.res2 = resp.results_nb_docvis
        cls.pred_kwds_mean = {}
        cls.pred_kwds_6 = {}
        cls.k_infl = 0
        cls.rtol = 1e-8


class TestZINegativeBinomialPPredict(CheckPredict):

    @classmethod
    def setup_class(cls):
        exog_infl = add_constant(DATA["aget"], prepend=False)
        mod_zinb = ZeroInflatedNegativeBinomialP(endog, exog, exog_infl=exog_infl, p=2)

        sp = np.array(
            [-6.58, -1.28, 0.19, 0.08, 0.22, -0.05, 0.03, 0.17, 0.27, 0.68, 0.62]
        )
        # using newton. bfgs has non-invertivle hessian at convergence
        # start_params not needed, but speed up
        res1 = mod_zinb.fit(start_params=sp, method="newton", maxiter=300)
        cls.res1 = res1
        cls.res2 = resp.results_zinb_docvis
        cls.pred_kwds_mean = {"exog_infl": exog_infl.mean(axis=0)}
        cls.pred_kwds_6 = {"exog_infl": exog_infl[:6]}
        cls.k_infl = 2
        cls.rtol = 1e-4


class TestGeneralizedPoissonPredict(CheckExtras):

    @classmethod
    def setup_class(cls):
        cls.klass = GeneralizedPoisson
        mod1 = GeneralizedPoisson(endog, exog)
        res1 = mod1.fit(method="newton")
        cls.res1 = res1
        cls.res2 = resp.results_nb_docvis
        cls.pred_kwds_mean = {}
        cls.pred_kwds_6 = {}
        cls.k_infl = 0
        cls.rtol = 1e-8


mu = np.log(1.5)
alpha = 1.5
w = -1.5
models = [
    (Logit, {}, np.array([0.1])),
    (Probit, {}, np.array([0.1])),
    (ZeroInflatedPoisson, {}, np.array([w, mu])),
    (ZeroInflatedGeneralizedPoisson, {}, np.array([w, mu, alpha])),
    (ZeroInflatedGeneralizedPoisson, {"p": 1}, np.array([w, mu, alpha])),
    (ZeroInflatedNegativeBinomialP, {}, np.array([w, mu, alpha])),
    (ZeroInflatedNegativeBinomialP, {"p": 1}, np.array([w, mu, alpha])),
    (Poisson, {}, np.array([mu])),
    (NegativeBinomialP, {}, np.array([mu, alpha])),
    (NegativeBinomialP, {"p": 1}, np.array([mu, alpha])),
    (GeneralizedPoisson, {}, np.array([mu, alpha])),
    (GeneralizedPoisson, {"p": 2}, np.array([mu, alpha])),
    (NegativeBinomial, {}, np.array([mu, alpha])),
    (NegativeBinomial, {"loglike_method": "nb1"}, np.array([mu, alpha])),
    (NegativeBinomial, {"loglike_method": "geometric"}, np.array([mu])),
]

models_influ = [
    Logit,
    Probit,
    Poisson,
    NegativeBinomialP,
    GeneralizedPoisson,
    ZeroInflatedPoisson,
    ZeroInflatedGeneralizedPoisson,
    ZeroInflatedNegativeBinomialP,
]


def get_data_simulated():
    rs = np.random.RandomState(987456348)
    nobs = 500
    x = np.ones((nobs, 1))
    yn = rs.randn(nobs)
    y = 1 * (1.5 + yn) ** 2
    y = np.trunc(y + 0.5)
    return y, x


y_count, x_const = get_data_simulated()


@pytest.mark.thread_unsafe(reason="Uses matplotlib")
@pytest.mark.matplotlib
@pytest.mark.parametrize("case", models)
def test_distr(case, close_figures):
    y, x = y_count, x_const
    nobs = len(y)
    rs = np.random.RandomState(987456348)

    cls_model, kwds, params = case
    if issubclass(cls_model, BinaryModel):
        y = (y > 0.5).astype(float)

    mod = cls_model(y, x, **kwds)
    # res = mod.fit()
    params_dgp = params
    distr = mod.get_distribution(params_dgp)
    assert distr.pmf(1).ndim == 1
    try:
        y2 = distr.rvs(size=(nobs, 1), random_state=rs).squeeze()
    except ValueError:
        y2 = distr.rvs(size=nobs, random_state=rs).squeeze()

    mod = cls_model(y2, x, **kwds)
    res = mod.fit(start_params=params_dgp, method="bfgs", maxiter=500)
    # params are not close enough to dgp, zero-inflation estimate is noisy
    # assert_allclose(res.params, params_dgp, rtol=0.25)
    distr2 = mod.get_distribution(res.params)
    assert_allclose(distr2.mean().squeeze()[0], y2.mean(), rtol=0.2)
    assert_allclose(distr2.var().squeeze()[0], y2.var(), rtol=0.2)
    var_ = res.predict(which="var")
    assert_allclose(var_, distr2.var().squeeze(), rtol=1e-12)
    mean = res.predict()

    assert_allclose(res.resid_pearson, (y2 - mean) / np.sqrt(var_), rtol=1e-13)

    # options of which that return one value per observation, see #8817
    for which in ["mean", "linear", "var"]:
        pred = res.predict(which=which)
        assert pred.shape == (nobs,)
        pred_avg = res.get_prediction(which=which, average=True)
        assert_allclose(pred_avg.predicted, pred.mean(0), rtol=1e-10)

    if not issubclass(cls_model, BinaryModel):
        # smoke, shape, consistency test
        probs = res.predict(which="prob", y_values=np.arange(5))
        assert probs.shape == (len(mod.endog), 5)
        probs2 = res.get_prediction(which="prob", y_values=np.arange(5), average=True)
        assert_allclose(probs2.predicted, probs.mean(0), rtol=1e-10)
        dia = res.get_diagnostic()
        assert isinstance(dia.probs_predicted, np.ndarray)
        # fig = dia.plot_probs();
        # fig.suptitle(cls_model.__name__ + repr(kwds), fontsize=16)

    if cls_model in models_influ:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=UserWarning)
            # ZI models warn about missing hat_matrix_diag
            influ = res.get_influence()
            influ.summary_frame()

        assert influ.resid.shape == (len(y2),)

        # the hessian factor is negative for some observations in these models
        neg_hf = cls_model is GeneralizedPoisson or (
            cls_model is NegativeBinomialP and kwds.get("p") == 1
        )
        if neg_hf:
            ctx = warns_or_none(
                RuntimeWarning, match="invalid value encountered in sqrt"
            )
        else:
            ctx = contextlib.nullcontext()
        try:
            with ctx:
                resid = influ.resid_score_factor()
            assert resid.shape == (len(y2),)
        except AttributeError:
            # no score_factor in ZI models
            pass
        resid = influ.resid_score()
        assert resid.shape == (len(y2),)

        f_sc = influ.d_fittedvalues_scaled  # requires se from get_prediction()
        assert f_sc.shape == (len(y2),)
        with warnings.catch_warnings():
            # ZI models warn about missing hat_matrix_diag
            warnings.simplefilter("ignore", category=UserWarning)
            influ.plot_influence()


def test_prediction_results_monotonic_conf_int_invalid_method():
    rs = np.random.RandomState(918273)
    n = 100
    exog = np.column_stack([np.ones(n), rs.standard_normal((n, 2))])
    endog = (rs.standard_normal(n) + exog[:, 1] > 0).astype(float)
    res = Logit(endog, exog).fit(disp=False)
    pred = res.get_prediction()
    assert isinstance(pred, PredictionResultsMonotonic)

    assert pred.conf_int(method="endpoint") is not None
    assert pred.conf_int(method="delta") is not None
    with pytest.raises(ValueError, match="method"):
        pred.conf_int(method="not-a-method")


def _simulate_counts():
    rng = np.random.default_rng(9876)
    nobs = 600
    x = np.column_stack([np.ones(nobs), rng.normal(size=(nobs, 2))])
    y = rng.negative_binomial(2, 2 / (2 + np.exp(x @ [0.4, 0.6, 0.5])))
    return y, x


def _se_delta(grad, cov):
    return np.sqrt((grad @ np.asarray(cov) * grad).sum(1))


@pytest.mark.parametrize("use_t", [False, True])
@pytest.mark.parametrize("use_exog", [True, False])
@pytest.mark.parametrize("model", ["truncated", "hurdle"])
def test_get_prediction_truncated_hurdle_mean(model, use_exog, use_t):
    # The se and confidence interval were those of exp(x'b), not of the mean
    y, x = _simulate_counts()
    if model == "truncated":
        y, x = y[y > 0], x[y > 0]
        res = TruncatedLFPoisson(y, x).fit(disp=0, use_t=use_t)
    else:
        res = HurdleCountModel(y, x).fit(disp=0, use_t=use_t)
    exog = x[:5] if use_exog else x

    # closed form of the mean and of its derivative with respect to params
    params = np.asarray(res.params)
    mu = np.exp(exog @ params[-3:])
    prob = -np.expm1(-mu)
    mean = mu / prob
    grad = ((prob - mu * np.exp(-mu)) / prob**2 * mu)[:, None] * exog
    if model == "hurdle":
        mu_zero = np.exp(exog @ params[:3])
        prob_zero = -np.expm1(-mu_zero)
        grad_zero = (np.exp(-mu_zero) * mu_zero * mean)[:, None] * exog
        grad = np.column_stack([grad_zero, prob_zero[:, None] * grad])
        mean = prob_zero * mean
    se = _se_delta(grad, res.cov_params())
    q = stats.t.isf(0.025, res.df_resid) if use_t else stats.norm.isf(0.025)

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        frame = res.get_prediction(exog if use_exog else None).summary_frame()
    assert_allclose(frame["predicted"], mean, rtol=1e-10)
    # rtol for the numerical derivative in get_prediction
    assert_allclose(frame["se"], se, rtol=1e-6)
    ci = np.column_stack([mean - q * se, mean + q * se])
    assert_allclose(frame[["ci_lower", "ci_upper"]], ci, rtol=1e-6)


@pytest.mark.parametrize(
    "case", ["negbin", "genpoisson", "truncation", "offset", "hurdle_negbin"]
)
def test_get_prediction_truncated_hurdle_mean_numdiff(case):
    y, x = _simulate_counts()
    kwds = {}
    keep = y > 0
    if case == "negbin":
        mod = TruncatedLFNegativeBinomialP(y[keep], x[keep])
    elif case == "genpoisson":
        mod = TruncatedLFGeneralizedPoisson(y[keep], x[keep])
    elif case == "truncation":
        mod = TruncatedLFPoisson(y[y > 1], x[y > 1], truncation=1)
    elif case == "offset":
        offset = np.linspace(0, 0.3, keep.sum())
        exposure = np.linspace(1, 3, keep.sum())
        mod = TruncatedLFPoisson(y[keep], x[keep], offset=offset, exposure=exposure)
        kwds = {"offset": offset[:4], "exposure": exposure[:4]}
    else:
        mod = HurdleCountModel(y, x, dist="negbin", zerodist="negbin")
    res = mod.fit(disp=0, maxiter=500)

    def mean(params):
        return mod.predict(params, x[:4], **kwds)

    grad = approx_fprime(np.asarray(res.params), mean, centered=True)
    pred = res.get_prediction(x[:4], **kwds)
    assert_allclose(pred.predicted, mean(res.params), rtol=1e-10)
    # rtol for the two numerical derivatives
    assert_allclose(pred.se, _se_delta(grad, res.cov_params()), rtol=1e-5)


@pytest.mark.parametrize("zerodist", ["poisson", "negbin"])
def test_get_prediction_hurdle_linear(zerodist):
    # The linear predictor is the one of the count model, the covariance was
    # the one of the zero model
    y, x = _simulate_counts()
    res = HurdleCountModel(y, x, zerodist=zerodist).fit(disp=0, maxiter=500)
    # the zero model with negbin has the extra parameter alpha
    start = 3 + (zerodist == "negbin")
    cov = np.asarray(res.cov_params())[start : start + 3, start : start + 3]
    pred = res.get_prediction(x[:4], which="linear")
    params = np.asarray(res.params)[start : start + 3]
    assert_allclose(pred.predicted, x[:4] @ params, rtol=1e-12)
    assert_allclose(pred.se, _se_delta(x[:4], cov), rtol=1e-12)


def test_get_prediction_hurdle_formula_labels():
    y, x = _simulate_counts()
    data = pd.DataFrame(
        {"y": y, "x1": x[:, 1], "x2": x[:, 2]},
        index=[f"obs{i}" for i in range(len(y))],
    )
    res = HurdleCountModel.from_formula("y ~ x1 + x2", data).fit(disp=0)
    se = HurdleCountModel(y, x).fit(disp=0).get_prediction(x).se

    frame = res.get_prediction().summary_frame()
    assert list(frame.index) == list(data.index)
    # rtol for the two fits
    assert_allclose(frame["se"], se, rtol=1e-6)
    frame = res.get_prediction(data.iloc[3:6]).summary_frame()
    assert list(frame.index) == list(data.index[3:6])
    assert_allclose(frame["se"], se[3:6], rtol=1e-6)
    pred = res.get_prediction(x[3:6], transform=False, row_labels=["a", "b", "c"])
    frame = pred.summary_frame()
    assert list(frame.index) == ["a", "b", "c"]
    assert_allclose(frame["se"], se[3:6], rtol=1e-6)


@pytest.mark.parametrize(
    "model", [NegativeBinomial, NegativeBinomialP, GeneralizedPoisson]
)
def test_get_prediction_count_log_link(model):
    # warned that the default log link is used
    y, x = _simulate_counts()
    res = model(y, x).fit(disp=0, maxiter=500)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        frame = res.get_prediction(x[:3]).summary_frame()
    linpred = x[:3] @ np.asarray(res.params)[:3]
    width = stats.norm.isf(0.025) * _se_delta(x[:3], np.asarray(res.cov_params())[:3, :3])
    ci = np.exp(np.column_stack([linpred - width, linpred + width]))
    assert_allclose(frame[["ci_lower", "ci_upper"]], ci, rtol=1e-10)


@pytest.mark.parametrize("row_labels", [None, ["a", "b", "c"]])
def test_prediction_prob_several_values(row_labels):
    # conf_int had shape (n, 2 * m), and summary_frame raised
    rng = np.random.default_rng(0)
    exog = np.column_stack([np.ones(200), rng.standard_normal(200)])
    endog = rng.poisson(np.exp(0.5 + 0.3 * exog[:, 1]))
    res = Poisson(endog, exog).fit(disp=0)
    values = [0, 2, 5]
    kwds = {"which": "prob", "row_labels": row_labels}
    pred = res.get_prediction(exog[:3], y_values=values, **kwds)
    ci = pred.conf_int()
    assert ci.shape == (3, 3, 2)
    frame = pred.summary_frame()
    labels = range(3) if row_labels is None else row_labels
    assert list(frame.index) == [(row, value) for row in labels for value in values]
    for j, value in enumerate(values):
        single = res.get_prediction(exog[:3], y_values=[value], **kwds)
        assert_allclose(ci[:, j], single.conf_int().reshape(3, 2), rtol=1e-6)
        part = frame.xs(value, level=1)
        assert_allclose(part, single.summary_frame(), rtol=1e-6)
        assert_allclose(part[["ci_lower", "ci_upper"]], ci[:, j], rtol=1e-14)

    # without y_values the columns are 0, 1, ..., max(endog)
    frame = res.get_prediction(exog[:3], **kwds).summary_frame()
    assert len(frame) == 3 * (endog.max() + 1)
    assert_allclose(frame["predicted"].groupby(level=0).sum(), 1, atol=0.01)


def test_prediction_prob_transform_row_labels():
    # transform and row_labels were ignored if which is not mean or linear
    rng = np.random.default_rng(0)
    data = pd.DataFrame({"x": rng.uniform(1, 5, 100)}, index=np.arange(100) + 1000)
    data["y"] = rng.poisson(data["x"])
    res = Poisson.from_formula("y ~ np.log(x)", data).fit(disp=0)
    kwds = {"which": "prob", "y_values": [1]}
    pred = res.get_prediction(data[:3], **kwds)
    design = np.column_stack([np.ones(3), np.log(data["x"][:3])])
    pred2 = res.get_prediction(design, transform=False, **kwds)
    assert_allclose(pred2.predicted, pred.predicted, rtol=1e-12)
    index = pred.summary_frame().index
    assert list(index.get_level_values(0) if index.nlevels > 1 else index) == [
        1000,
        1001,
        1002,
    ]


@pytest.mark.parametrize("y_values", [[1, 3, 5], (4,), np.array([0, 2])])
@pytest.mark.parametrize("name", ["poisson", "nb", "zip", "truncated", "hurdle"])
def test_prob_average_index(name, y_values):
    # GH 8016, the index was the position of the value
    rng = np.random.default_rng(8016)
    exog = add_constant(rng.standard_normal(300))
    endog = rng.poisson(2, size=300)
    if name == "truncated":
        endog, exog = endog[endog > 0], exog[endog > 0]
    model_class = {
        "poisson": Poisson,
        "nb": NegativeBinomial,
        "zip": ZeroInflatedPoisson,
        "truncated": TruncatedLFPoisson,
        "hurdle": HurdleCountModel,
    }[name]
    res = model_class(endog, exog).fit(disp=0)
    values = list(y_values)

    for which in ["prob", "prob-base"] if name == "truncated" else ["prob"]:
        kwds = {"which": which, "y_values": y_values}
        frame = res.get_prediction(average=True, **kwds).summary_frame()
        assert frame.index.tolist() == values
        assert_allclose(frame["predicted"], res.predict(**kwds).mean(0), rtol=1e-10)

    # without y_values, the probabilities are those of 0, 1, 2, ...
    frame = res.get_prediction(which="prob", average=True).summary_frame()
    assert frame.index.tolist() == list(range(endog.max() + 1))

    # the mean does not use y_values
    frame = res.get_prediction(which="mean", average=True, y_values=[4]).summary_frame()
    assert frame.index.tolist() == [0]


@pytest.mark.parametrize("use_pandas", [False, True])
def test_prob_index_not_average(use_pandas):
    # GH 8016
    rng = np.random.default_rng(8016)
    exog = add_constant(rng.standard_normal(300))
    endog = rng.poisson(2, size=300)
    if use_pandas:
        exog = pd.DataFrame(exog, index=np.arange(1000, 1300))
    res = Poisson(endog, exog).fit(disp=0)
    rows = [1000, 1001] if use_pandas else [0, 1]

    def get_index(nobs, y_values, **kwds):
        kwds = {"which": "prob", "y_values": y_values, **kwds}
        return res.get_prediction(exog[:nobs], **kwds).summary_frame().index.tolist()

    # several rows and values, the index has both
    expected = [(row, value) for row in rows for value in [1, 3, 5]]
    assert get_index(2, [1, 3, 5]) == expected
    # one value, the index are the rows
    assert get_index(2, [4]) == rows
    assert get_index(1, [4]) == rows[:1]
    # one row, the index are the values, it raised with pandas
    assert get_index(1, [1, 3, 5]) == [1, 3, 5]
    assert get_index(1, [1, 3, 5], average=True) == [1, 3, 5]
    # the mean does not use y_values
    assert get_index(2, [3, 5], which="mean") == rows
