"""
Created on Fri Sep 15 13:38:13 2017

Author: Josef Perktold
"""

from itertools import pairwise
from pathlib import Path
import warnings

import numpy as np
from numpy.testing import assert_allclose, assert_equal
import pandas as pd
import pytest
from scipy import stats

from statsmodels.datasets import cpunish
import statsmodels.discrete._diagnostics_count as dia
from statsmodels.discrete.count_model import ZeroInflatedPoisson
from statsmodels.discrete.diagnostic import CountDiagnostic, PoissonDiagnostic
from statsmodels.discrete.discrete_model import NegativeBinomial, Poisson
from statsmodels.genmod import families
from statsmodels.genmod.generalized_linear_model import GLM
import statsmodels.genmod.tests.results as genmod_results
from statsmodels.tools.numdiff import approx_fprime
from statsmodels.tools.sm_exceptions import (
    InvalidTestWarning,
    ModelWarning,
    SingularMatrixWarning,
)
from statsmodels.tools.tools import add_constant

from .results.results_r import load_results_r

try:
    import matplotlib.pyplot as plt
except ImportError:
    pass


@pytest.fixture(scope="module")
def zi_poisson():
    # Poisson data with constant and one regressor, 15% of the observations
    # are set to zero, so that the zero tests have something to detect
    rng = np.random.default_rng(20261212)
    nobs = 400
    x1 = rng.standard_normal(nobs)
    exog = np.column_stack([np.ones(nobs), x1])
    endog = rng.poisson(np.exp(0.2 + 0.5 * x1))
    endog = np.where(rng.uniform(size=nobs) < 0.15, 0, endog)
    return endog, exog, Poisson(endog, exog).fit(disp=0)


def _expectation_score_test(res, moment, k_max=100):
    """Score test of a Poisson model with the information matrices computed
    as exact expectations, by summing over the support of the Poisson
    distribution of each observation.

    ``moment(k, mu)`` is the score with respect to the added parameters,
    evaluated at the null model and at counts ``k``, with shape
    (nobs, n_k, n_added). Returns the score and its variance after
    partialling out the estimated Poisson coefficients.
    """
    endog, exog = res.model.endog, res.model.exog
    mu = np.exp(exog @ res.params)
    k = np.arange(k_max + 1)[None, :]
    pmf = stats.poisson.pmf(k, mu[:, None])
    # the truncated support covers the whole distribution
    assert_allclose(pmf.sum(1), 1, rtol=1e-12)
    m = moment(k, mu[:, None])
    s = exog[:, None, :] * (k[:, :, None] - mu[:, None, None])
    a = np.einsum("ik,ikq,ikr->qr", pmf, m, m)
    b = np.einsum("ik,ikq,ikp->qp", pmf, m, s)
    c = np.einsum("ik,ikp,ikr->pr", pmf, s, s)
    m_obs = moment(endog[:, None], mu[:, None])[:, 0, :]
    partial = a - b @ np.linalg.solve(c, b.T)
    return m_obs.sum(0), partial


def _jh_moment(exog_infl):
    # score of a linear zero-modification probability at zero modification
    def moment(k, mu):
        prob0 = np.exp(-mu)
        return exog_infl[:, None, :] * (((k == 0) - prob0) / prob0)[:, :, None]

    return moment


def _zeros_moment(k, mu):
    # moment condition of the test for the probability of zeros
    return ((k == 0) - np.exp(-mu))[:, :, None]


def _chisquare_prob_reference(endog, score, probs, bin_edges):
    """OPG chi-square test of Andrews, with the binned frequencies computed
    explicitly and the auxiliary regression of ones solved by least squares.
    """
    nobs = len(endog)
    counts = (endog[:, None] == np.arange(probs.shape[1])).astype(float)
    if bin_edges is None:
        diff = counts - probs
    else:
        edges = list(bin_edges)
        diff = np.column_stack(
            [
                counts[:, lo:hi].sum(1) - probs[:, lo:hi].sum(1)
                for lo, hi in pairwise(edges)
            ]
        )
    x_aux = np.column_stack([score, diff[:, :-1]])
    ones = np.ones(nobs)
    coef = np.linalg.lstsq(x_aux, ones, rcond=None)[0]
    ssr = ((ones - x_aux @ coef) ** 2).sum()
    # the total sum of squares of a regression of ones is nobs
    statistic = nobs - ssr
    df = np.linalg.matrix_rank(x_aux) - score.shape[1]
    return statistic, df, diff, coef


def _dispersion_reference(endog, mu):
    """The seven Poisson dispersion statistics from their closed forms.

    Dean's tests A, B and C use the sums of the residual based variance
    estimates. The Cameron and Trivedi tests are the t-tests of the single
    regressor auxiliary regressions, with the nonrobust and the HC3
    covariance written out for one regressor.
    """
    nobs = len(endog)
    resid2 = (endog - mu) ** 2
    scale = np.sqrt(2 * (mu**2).sum())
    stat = [
        (resid2 - mu).sum() / scale,
        (resid2 - endog).sum() / scale,
        ((resid2 - endog) / mu).sum() / np.sqrt(2 * nobs),
    ]
    aux = (resid2 - endog) / mu
    t_nonrobust, t_hc3 = [], []
    # regressor mu for the alternative mu (1 + a mu), a constant for mu (1 + a)
    for x in (mu, np.ones(nobs)):
        sxx = (x**2).sum()
        beta = (x * aux).sum() / sxx
        resid = aux - beta * x
        bse = np.sqrt((resid**2).sum() / (nobs - 1) / sxx)
        hat = x**2 / sxx
        bse_hc3 = np.sqrt((x**2 * (resid / (1 - hat)) ** 2).sum()) / sxx
        t_nonrobust.append(beta / bse)
        t_hc3.append(beta / bse_hc3)
    stat = np.array(stat + t_nonrobust + t_hc3)
    return stat, 2 * stats.norm.sf(np.abs(stat))


class TestCountDiagnostic:

    @classmethod
    def setup_class(cls):

        expected_params = [1, 1, 0.5]
        rs = np.random.RandomState(987123)
        nobs = 500
        exog = np.ones((nobs, 2))
        exog[: nobs // 2, 1] = 0
        # offset is used to create misspecification of the model
        # for predicted probabilities conditional moment test
        # offset = 0.5 * np.random.randn(nobs)
        # range_mix = 0.5
        # offset = -range_mix / 2 + range_mix * np.random.rand(nobs)
        offset = 0
        mu_true = np.exp(exog.dot(expected_params[:-1]) + offset)

        endog_poi = rs.poisson(mu_true / 5)
        # endog3 = distr.zigenpoisson.rvs(mu_true, 0,
        #                                2, 0.01, size=mu_true.shape)

        model_poi = Poisson(endog_poi, exog)
        res_poi = model_poi.fit(method="bfgs", maxiter=5000, disp=False)
        cls.exog = exog
        cls.endog = endog_poi
        cls.res = res_poi
        cls.nobs = nobs

    @pytest.mark.thread_unsafe(reason="Uses matplotlib")
    @pytest.mark.matplotlib
    @pytest.mark.parametrize(
        "label",
        [
            pytest.param(("observed", "model"), id="tuple"),
            pytest.param(["observed", "model"], id="list"),
        ],
    )
    @pytest.mark.parametrize("use_method", [False, True], ids=["function", "method"])
    def test_plot_probs_label_pair(self, close_figures, label, use_method):
        # a pair of labels, for freq and probs_predicted, as documented
        if use_method:
            fig = self.res.get_diagnostic().plot_probs(label=label)
        else:
            probs = self.res.predict_prob()
            freq = np.bincount(self.endog) / self.nobs
            fig = dia.plot_probs(freq, probs.mean(0), label=label)
        fig.canvas.draw()

        for ax in fig.axes[:2]:
            texts = [t.get_text() for t in ax.get_legend().get_texts()]
            assert texts == ["observed", "model"]
        assert fig.axes[2].get_xlabel() == "model"
        assert fig.axes[2].get_ylabel() == "observed"

    def test_count(self):
        # partially smoke
        tzi1 = dia.test_poisson_zeroinflation_jh(self.res)

        tzi2 = dia.test_poisson_zeroinflation_broek(self.res)
        # compare two implementation in special case
        assert_allclose(tzi1[:2], (tzi2[0] ** 2, tzi2[1]), rtol=1e-5)

        tzi3 = dia.test_poisson_zeroinflation_jh(self.res, self.exog)

        # regression test
        tzi3_1 = (0.79863597832443878, 0.67077736750318928)
        assert_allclose(tzi3, tzi3_1, rtol=5e-4)
        assert_equal(tzi3.df, 2)

    @pytest.mark.thread_unsafe(reason="Uses matplotlib")
    @pytest.mark.matplotlib
    @pytest.mark.parametrize("y_max", [None, 2])
    def test_plot_probs_scale(self, close_figures, y_max):
        # the plots show probabilities: the observed shares of the sample
        # and the average predicted probabilities, as the titles say
        from scipy import stats

        mean = np.exp(self.exog @ self.res.params)
        n_counts = self.endog.max() + 1 if y_max is None else y_max + 1
        counts = np.arange(n_counts)
        probs = stats.poisson.pmf(counts[None, :], mean[:, None]).mean(0)
        freq = np.bincount(self.endog)[:n_counts] / self.nobs

        fig = self.res.get_diagnostic(y_max=y_max).plot_probs()
        fig.canvas.draw()
        ax1, ax2, ax3 = fig.axes

        assert_allclose(ax1.lines[0].get_ydata(), freq, rtol=1e-12)
        assert_allclose(ax1.lines[1].get_ydata(), probs, rtol=1e-8)
        assert_allclose(ax2.lines[0].get_ydata(), np.cumsum(freq), rtol=1e-12)
        assert_allclose(ax2.lines[1].get_ydata(), np.cumsum(probs), rtol=1e-8)
        # the PP-plot has the same scale as its reference line
        pp_xy = ax3.lines[0].get_xydata()
        assert_allclose(pp_xy, np.column_stack([np.cumsum(probs), np.cumsum(freq)]))
        assert pp_xy.max() <= 1 + 1e-12
        assert ax3.lines[1].get_xydata().max() < 1

    @pytest.mark.thread_unsafe(reason="Uses matplotlib")
    @pytest.mark.matplotlib
    def test_probs(self, close_figures):
        nobs = self.nobs
        probs = self.res.predict_prob()
        freq = np.bincount(self.endog) / nobs

        tzi = dia.test_chisquare_prob(self.res, probs[:, :2])
        # regression numbers
        tzi1 = (0.387770845, 0.5334734738)
        assert_allclose(tzi[:2], tzi1, rtol=5e-5)
        # smoke test for plot
        dia.plot_probs(freq, probs.mean(0))


@pytest.fixture(scope="module")
def chisquare_models():
    # overdispersed counts, so that the Poisson and the NB2 model differ
    rng = np.random.default_rng(9871234)
    nobs = 300
    x1 = rng.standard_normal(nobs)
    exog = np.column_stack([np.ones(nobs), x1])
    mu = np.exp(0.3 + 0.4 * x1)
    endog = rng.poisson(mu * rng.gamma(2.0, 0.5, size=nobs))

    res_poi = Poisson(endog, exog).fit(disp=0)
    res_nb = NegativeBinomial(endog, exog).fit(disp=0, maxiter=500)

    def probs_poi(counts):
        mean = np.exp(exog @ res_poi.params)
        return stats.poisson.pmf(counts[None, :], mean[:, None])

    def probs_nb(counts):
        mean = np.exp(exog @ res_nb.params[:-1])
        size = 1 / res_nb.params[-1]
        return stats.nbinom.pmf(counts[None, :], size, size / (size + mean[:, None]))

    # the scores of the Poisson model in closed form, the scores of the NB2
    # model by numerical differentiation of the log-likelihood contributions
    score_poi = exog * (endog - np.exp(exog @ res_poi.params))[:, None]
    score_nb = approx_fprime(res_nb.params, res_nb.model.loglikeobs, centered=True)
    return {
        "poisson": (res_poi, probs_poi, score_poi),
        "nb2": (res_nb, probs_nb, score_nb),
    }


_bin_edges = [
    pytest.param(None, id="none"),
    pytest.param(np.arange(3), id="arange"),
    pytest.param([0, 1, 3, 5], id="list"),
    pytest.param((0, 2, 4, 7), id="tuple"),
]


@pytest.mark.parametrize("name", ["poisson", "nb2"])
@pytest.mark.parametrize("bin_edges", _bin_edges)
def test_chisquare_prob_closed_form(chisquare_models, name, bin_edges):
    res, probs_fn, score = chisquare_models[name]
    endog = res.model.endog
    if bin_edges is None:
        n_counts = endog.max() + 1
    else:
        n_counts = bin_edges[-1]
    probs = probs_fn(np.arange(n_counts))

    with warnings.catch_warnings():
        # a rank deficient auxiliary regression would warn
        warnings.simplefilter("error")
        out = dia.test_chisquare_prob(res, probs, bin_edges=bin_edges)

    statistic, df, diff, coef = _chisquare_prob_reference(
        endog, score, probs, bin_edges
    )
    # rtol: the NB2 score is a numerical derivative
    assert_allclose(out.statistic, statistic, rtol=1e-5)
    assert_equal(out.df, df)
    assert_allclose(out.pvalue, stats.chi2.sf(statistic, df), rtol=1e-4)
    # atol: differences are zero up to rounding where a count is not observed
    assert_allclose(out.diff1, diff, atol=1e-14)
    assert_allclose(out.res_aux.params, coef, rtol=1e-4, atol=1e-8)
    assert out.distribution == "chi2"
    assert_equal(out.res_aux.nobs, len(endog))
    # tuple protocol
    statistic_, pvalue_ = out
    assert statistic_ == out.statistic
    assert pvalue_ == out.pvalue


def test_chisquare_prob_rank_deficient(chisquare_models):
    res, probs_fn, score = chisquare_models["poisson"]
    endog = res.model.endog
    # two counts with zero probability that never occur, one of the columns
    # is not dropped and is identically zero
    probs = np.column_stack(
        [probs_fn(np.arange(endog.max() + 1)), np.zeros((len(endog), 2))]
    )
    # the auxiliary OLS regression warns, too
    with pytest.warns(SingularMatrixWarning, match="auxiliary model") as record:
        with pytest.warns(SingularMatrixWarning, match="design matrix is rank"):
            out = dia.test_chisquare_prob(res, probs)

    assert len(record) == 1
    assert record[0].filename == __file__
    statistic, df, _, _ = _chisquare_prob_reference(endog, score, probs, None)
    assert df == probs.shape[1] - 2
    assert_equal(out.df, df)
    assert_allclose(out.statistic, statistic, rtol=1e-7)
    assert_allclose(out.pvalue, stats.chi2.sf(statistic, df), rtol=1e-6)


@pytest.mark.parametrize("name", ["poisson", "nb2"])
@pytest.mark.parametrize("bin_edges", _bin_edges)
@pytest.mark.parametrize("method", [None, "opg"])
def test_count_diagnostic_chisquare_prob(chisquare_models, name, bin_edges, method):
    res, probs_fn, score = chisquare_models[name]
    endog = res.model.endog
    with warnings.catch_warnings():
        # a rank deficient auxiliary regression would warn
        warnings.simplefilter("error")
        out = res.get_diagnostic().test_chisquare_prob(bin_edges=bin_edges, method=method)

    if bin_edges is None:
        n_counts = endog.max() + 1
    else:
        # predicted probabilities for the counts up to the start of the
        # last bin, which is not used in the test
        n_counts = bin_edges[-2] + 1
    probs = probs_fn(np.arange(n_counts))
    statistic, df, diff, _ = _chisquare_prob_reference(
        endog, score, probs, bin_edges
    )
    assert_allclose(out.statistic, statistic, rtol=1e-5)
    assert_equal(out.df, df)
    assert_allclose(out.pvalue, stats.chi2.sf(statistic, df), rtol=1e-4)
    assert_allclose(out.diff1, diff, atol=1e-14)


@pytest.mark.parametrize("y_max", [None, 4])
@pytest.mark.parametrize("diagnostic", [CountDiagnostic, PoissonDiagnostic])
def test_count_diagnostic_probs_predicted(zi_poisson, diagnostic, y_max):
    endog, exog, res = zi_poisson
    mu = np.exp(exog @ res.params)
    n_counts = endog.max() + 1 if y_max is None else y_max + 1
    expected = stats.poisson.pmf(np.arange(n_counts)[None, :], mu[:, None])

    assert_allclose(diagnostic(res, y_max=y_max).probs_predicted, expected, rtol=1e-8)
    if diagnostic is PoissonDiagnostic:
        assert_allclose(res.get_diagnostic(y_max=y_max).probs_predicted, expected)


@pytest.mark.parametrize("exog_infl_case", ["constant", "regressor", "squares"])
def test_zeroinflation_jh_expectation(zi_poisson, exog_infl_case):
    # Jansakul and Hinde, score test with the information matrices as
    # exact expectations over the support of the Poisson distribution
    endog, exog, res = zi_poisson
    nobs = len(endog)
    exog_infl = {
        "constant": None,
        "regressor": exog,
        "squares": np.column_stack([exog, exog[:, 1] ** 2]),
    }[exog_infl_case]
    infl = np.ones((nobs, 1)) if exog_infl is None else exog_infl

    out = dia.test_poisson_zeroinflation_jh(res, exog_infl=exog_infl)

    score, partial = _expectation_score_test(res, _jh_moment(infl))
    statistic = score @ np.linalg.solve(partial, score)
    assert_allclose(out.statistic, statistic, rtol=1e-8)
    assert_equal(out.df, infl.shape[1])
    assert_equal(out.rank_score, infl.shape[1])
    assert_allclose(out.pvalue, stats.chi2.sf(statistic, infl.shape[1]), rtol=1e-8)
    assert out.distribution == "chi2"
    # chi-square test of a one-dimensional score is the squared z-test
    if exog_infl is None:
        broek = dia.test_poisson_zeroinflation_broek(res)
        assert_allclose(out.statistic, broek.statistic**2, rtol=1e-8)


@pytest.mark.parametrize("constraint", [None, "x1 = 0.25"])
@pytest.mark.parametrize(
    "fit_kwds",
    [
        {"cov_type": "HC0"},
        {"cov_type": "cluster", "cov_kwds": {"groups": np.arange(400) % 20}},
        {"cov_type": "HAC", "cov_kwds": {"maxlags": 2}},
    ],
    ids=["hc0", "cluster", "hac"],
)
def test_zeroinflation_jh_robust_cov_type(zi_poisson, fit_kwds, constraint):
    # The score test uses the inverse of the information matrix, not the
    # covariance of the estimates that fit returns for cov_type
    endog, exog, res = zi_poisson
    assert len(endog) == 400
    model = Poisson(endog, exog)
    names = model.exog_names
    if constraint is None:
        res = model.fit(disp=0, tol=1e-12)
        res_robust = model.fit(disp=0, tol=1e-12, **fit_kwds)
    else:
        constraint = f"{names[1]} = 0.25"
        res = model.fit_constrained(constraint, disp=0, tol=1e-12)
        res_robust = model.fit_constrained(constraint, disp=0, tol=1e-12, **fit_kwds)

    assert res_robust.cov_type == fit_kwds["cov_type"]
    expected = dia.test_poisson_zeroinflation_jh(res, exog_infl=exog)
    out = dia.test_poisson_zeroinflation_jh(res_robust, exog_infl=exog)
    assert_allclose(out.statistic, expected.statistic, rtol=1e-8)
    assert_allclose(out.pvalue, expected.pvalue, rtol=1e-8)


def test_zeroinflation_jh_glm_scale(zi_poisson):
    # the scale of a GLM does not change the test
    endog, exog, res = zi_poisson
    res_glm = GLM(endog, exog, family=families.Poisson()).fit(scale="X2")
    assert abs(res_glm.scale - 1) > 1e-3
    expected = dia.test_poisson_zeroinflation_jh(res, exog_infl=exog)
    with pytest.warns(InvalidTestWarning, match="only valid if model is Poisson"):
        out = dia.test_poisson_zeroinflation_jh(res_glm, exog_infl=exog)

    # rtol: the two estimators agree to the convergence tolerance
    assert_allclose(out.statistic, expected.statistic, rtol=1e-5)


def test_zeroinflation_jh_rank_deficient(zi_poisson):
    # a column of zeros adds nothing to the test but halves the rank of the
    # covariance of the score
    endog, exog, res = zi_poisson
    nobs = len(endog)
    exog_infl = np.column_stack([np.ones(nobs), np.zeros(nobs)])
    out = dia.test_poisson_zeroinflation_jh(res, exog_infl=exog_infl)

    score, partial = _expectation_score_test(res, _jh_moment(exog_infl[:, :1]))
    statistic = score @ np.linalg.solve(partial, score)
    assert_allclose(out.statistic, statistic, rtol=1e-8)
    assert_equal(out.df, 2)
    assert_equal(out.rank_score, 1)
    assert_allclose(out.pvalue, stats.chi2.sf(statistic, 2), rtol=1e-8)


def test_zeroinflation_jh_glm(zi_poisson):
    # a GLM Poisson gives the same test, with a warning
    endog, exog, res = zi_poisson
    res_glm = GLM(endog, exog, family=families.Poisson()).fit()
    expected = dia.test_poisson_zeroinflation_jh(res)
    with pytest.warns(InvalidTestWarning, match="only valid if model is Poisson"):
        out = dia.test_poisson_zeroinflation_jh(res_glm)

    # rtol: the two estimators agree to the convergence tolerance
    assert_allclose(out.statistic, expected.statistic, rtol=1e-5)
    assert_allclose(out.pvalue, expected.pvalue, rtol=1e-5)


def _check_zero_modification(out, statistic, rtol):
    assert_allclose(out.statistic, statistic, rtol=rtol)
    assert_allclose(out.pvalue, 2 * stats.norm.sf(abs(statistic)), rtol=10 * rtol)
    # one-sided p-values: smaller is the p-value of the alternative that the
    # zeros are inflated, i.e., that the statistic is larger
    assert_allclose(out.pvalue_smaller, stats.norm.sf(statistic), rtol=10 * rtol)
    assert_allclose(out.pvalue_larger, stats.norm.cdf(statistic), rtol=10 * rtol)
    assert_allclose(out.chi2, statistic**2, rtol=rtol)
    assert_allclose(out.pvalue_chi2, stats.chi2.sf(statistic**2, 1), rtol=10 * rtol)
    assert_allclose(out.pvalue_chi2, out.pvalue, rtol=rtol)
    assert_equal(out.df_chi2, 1)
    assert out.distribution == "normal"


@pytest.mark.parametrize("model", ["poisson", "glm"])
@pytest.mark.parametrize("test", ["broek", "zeros"])
def test_zero_modification_expectation(zi_poisson, test, model):
    # van den Broek and the moment test of the probability of zeros, with the
    # variance as exact expectations over the support of the Poisson
    endog, exog, res = zi_poisson
    if model == "glm":
        res = GLM(endog, exog, family=families.Poisson()).fit()
    if test == "broek":
        out = dia.test_poisson_zeroinflation_broek(res)
        moment = _jh_moment(np.ones((len(endog), 1)))
    else:
        out = dia.test_poisson_zeros(res)
        moment = _zeros_moment
    res_poi = Poisson(endog, exog).fit(disp=0)
    score, partial = _expectation_score_test(res_poi, moment)
    statistic = (score / np.sqrt(partial[0]))[0]

    # rtol: the GLM and the discrete Poisson coefficients agree to the
    # convergence tolerance of the two optimizers
    _check_zero_modification(out, statistic, rtol=1e-8 if model == "poisson" else 1e-5)


def test_zero_modification_detects_excess_zeros(zi_poisson):
    # the data have 15% of zeros added: both tests detect the inflation
    _, _, res = zi_poisson
    for out in (
        dia.test_poisson_zeroinflation_broek(res),
        dia.test_poisson_zeros(res),
    ):
        assert out.statistic > 2
        assert out.pvalue_smaller < 0.02
        assert out.pvalue_larger > 0.98


@pytest.mark.parametrize("method", ["prob", "broek"])
def test_poisson_diagnostic_zeroinflation(zi_poisson, method):
    endog, exog, res = zi_poisson
    diag = PoissonDiagnostic(res)
    if method == "prob":
        expected = dia.test_poisson_zeros(res)
    else:
        expected = dia.test_poisson_zeroinflation_broek(res)
    out = diag.test_poisson_zeroinflation(method=method)
    assert_allclose(out.statistic, expected.statistic, rtol=1e-12)
    assert_allclose(out.pvalue, expected.pvalue, rtol=1e-12)
    if method == "prob":
        # default method
        out = diag.test_poisson_zeroinflation()
        assert_allclose(out.statistic, expected.statistic, rtol=1e-12)


def test_poisson_diagnostic_zeroinflation_prob_exog_infl(zi_poisson):
    endog, exog, res = zi_poisson
    expected = dia.test_poisson_zeros(res)
    with pytest.warns(ModelWarning, match='only used if method = "broek"') as record:
        out = PoissonDiagnostic(res).test_poisson_zeroinflation(
            method="prob", exog_infl=exog
        )
    assert record[0].filename == __file__
    assert_allclose(out.statistic, expected.statistic, rtol=1e-12)
    assert_allclose(out.pvalue, expected.pvalue, rtol=1e-12)


@pytest.mark.parametrize("container", ["list", "frame", "ndarray", "1d_list"])
def test_poisson_diagnostic_zeroinflation_exog_infl(zi_poisson, container):
    endog, exog, res = zi_poisson
    if container == "1d_list":
        # a one-dimensional exog_infl is one column
        exog_infl = exog[:, 1].tolist()
        infl = exog[:, 1:2]
    else:
        infl = exog
        exog_infl = {
            "list": exog.tolist(),
            "frame": pd.DataFrame(exog, columns=["const", "x1"]),
            "ndarray": exog,
        }[container]

    out = PoissonDiagnostic(res).test_poisson_zeroinflation(
        method="broek", exog_infl=exog_infl
    )
    score, partial = _expectation_score_test(res, _jh_moment(infl))
    statistic = score @ np.linalg.solve(partial, score)
    assert_allclose(out.statistic, statistic, rtol=1e-8)
    assert_equal(out.df, infl.shape[1])
    assert_allclose(out.pvalue, stats.chi2.sf(statistic, infl.shape[1]), rtol=1e-8)


@pytest.mark.thread_unsafe(reason="Uses matplotlib")
@pytest.mark.matplotlib
@pytest.mark.parametrize(
    "label, label0, label1",
    [
        pytest.param("predicted", "freq", "predicted", id="default"),
        pytest.param("model", "freq", "model", id="str"),
        pytest.param(["observed", "model"], "observed", "model", id="list"),
    ],
)
@pytest.mark.parametrize("upp_xlim", [None, 3])
@pytest.mark.parametrize("use_fig", [False, True])
def test_plot_probs_data(close_figures, label, label0, label1, upp_xlim, use_fig):
    freq = [0.30, 0.35, 0.20, 0.10, 0.05]
    probs_predicted = np.array([0.25, 0.40, 0.20, 0.10, 0.05])
    fig_in = plt.figure(figsize=(4, 6)) if use_fig else None
    fig = dia.plot_probs(
        freq, probs_predicted, label=label, upp_xlim=upp_xlim, fig=fig_in
    )
    fig.canvas.draw()

    if use_fig:
        assert fig is fig_in
    else:
        assert_allclose(fig.get_size_inches(), [8, 12])
    assert len(fig.axes) == 3
    ax1, ax2, ax3 = fig.axes
    assert [ax1.get_title(), ax2.get_title(), ax3.get_title()] == [
        "probabilities",
        "cumulative probabilities",
        "PP-plot",
    ]

    cum_freq = np.cumsum(freq)
    cum_pred = np.cumsum(probs_predicted)
    k = np.arange(5)
    for ax, (data0, data1) in zip(
        (ax1, ax2), ((freq, probs_predicted), (cum_freq, cum_pred)), strict=True
    ):
        assert len(ax.lines) == 2
        assert_allclose(ax.lines[0].get_xydata(), np.column_stack([k, data0]))
        assert_allclose(ax.lines[1].get_xydata(), np.column_stack([k, data1]))
        assert [t.get_text() for t in ax.get_legend().get_texts()] == [label0, label1]
        if upp_xlim is not None:
            assert_allclose(ax.get_xlim(), [0, upp_xlim])
    if upp_xlim is None:
        # matplotlib default limits, with margins around the data
        assert ax1.get_xlim()[1] > 4

    # PP-plot: cumulative predicted probabilities against cumulative
    # observed ones, and the reference line
    assert len(ax3.lines) == 2
    assert_allclose(ax3.lines[0].get_xydata(), np.column_stack([cum_pred, cum_freq]))
    assert_allclose(ax3.lines[1].get_xydata(), np.column_stack([k / 5, k / 5]))
    assert ax3.get_xlabel() == label1
    assert ax3.get_ylabel() == label0


@pytest.mark.thread_unsafe(reason="Uses matplotlib")
@pytest.mark.matplotlib
@pytest.mark.parametrize("y_max", [None, 5])
def test_count_diagnostic_plot_probs(close_figures, zi_poisson, y_max):
    endog, exog, res = zi_poisson
    fig = res.get_diagnostic(y_max=y_max).plot_probs(label="poisson", upp_xlim=4)
    fig.canvas.draw()

    n_counts = endog.max() + 1 if y_max is None else y_max + 1
    mu = np.exp(exog @ res.params)
    counts = np.arange(n_counts)
    expected = stats.poisson.pmf(counts[None, :], mu[:, None]).mean(0)
    observed = np.bincount(endog, minlength=n_counts)[:n_counts]

    ax1, ax2, ax3 = fig.axes
    freq_plotted = ax1.lines[0].get_ydata()
    pred_plotted = ax1.lines[1].get_ydata()
    assert len(freq_plotted) == len(pred_plotted) == n_counts
    # the scale of the two lines is not checked here: compare the shares
    assert_allclose(freq_plotted / freq_plotted.sum(), observed / observed.sum())
    assert_allclose(pred_plotted / pred_plotted.sum(), expected / expected.sum())
    # the cumulative plot shows the cumulative sums of the same data
    assert_allclose(ax2.lines[0].get_ydata(), np.cumsum(freq_plotted))
    assert_allclose(ax2.lines[1].get_ydata(), np.cumsum(pred_plotted))
    assert [t.get_text() for t in ax1.get_legend().get_texts()] == ["freq", "poisson"]
    assert_allclose(ax1.get_xlim(), [0, 4])
    assert ax3.get_xlabel() == "poisson"


class TestPoissonDiagnosticClass:

    @classmethod
    def setup_class(cls):
        rs = np.random.RandomState(987125643)
        nr = 1
        n_groups = 2
        labels = np.arange(n_groups)
        x = np.repeat(labels, np.array([40, 60]) * nr)
        exog = (x[:, None] == labels).astype(np.float64)
        # reparameterize to explicit constant
        # exog[:, 1] = 1
        beta = np.array([0.1, 0.3], np.float64)

        linpred = exog @ beta
        mean = np.exp(linpred)
        y = rs.poisson(mean)

        cls.endog = y
        cls.exog = exog

    @pytest.mark.parametrize("method", [None, "opg", "OPG"])
    def test_chisquare_prob_method(self, method):
        diag = PoissonDiagnostic(Poisson(self.endog, self.exog).fit(disp=0))
        expected = diag.test_chisquare_prob(bin_edges=np.arange(3))
        # the only available method does not warn
        out = diag.test_chisquare_prob(bin_edges=np.arange(3), method=method)
        assert_allclose(out.statistic, expected.statistic, rtol=1e-12)
        assert_allclose(out.pvalue, expected.pvalue, rtol=1e-12)

    @pytest.mark.parametrize("method", ["wald", 1])
    def test_chisquare_prob_method_ignored(self, method):
        diag = PoissonDiagnostic(Poisson(self.endog, self.exog).fit(disp=0))
        expected = diag.test_chisquare_prob(bin_edges=np.arange(3))
        # any other method is ignored, but warns
        with pytest.warns(FutureWarning, match="method is ignored"):
            out = diag.test_chisquare_prob(bin_edges=np.arange(3), method=method)
        assert_allclose(out.statistic, expected.statistic, rtol=1e-12)
        assert_allclose(out.pvalue, expected.pvalue, rtol=1e-12)

    @pytest.mark.parametrize("method", ["wald", "zeros", 1, None])
    def test_zeroinflation_method_error(self, method):
        diag = PoissonDiagnostic(Poisson(self.endog, self.exog).fit(disp=0))
        with pytest.raises((ValueError, TypeError), match="method must"):
            diag.test_poisson_zeroinflation(method=method)

    def test_zeroinflation_method_case(self):
        diag = PoissonDiagnostic(Poisson(self.endog, self.exog).fit(disp=0))
        for method in ["prob", "broek"]:
            expected = diag.test_poisson_zeroinflation(method=method)
            out = diag.test_poisson_zeroinflation(method=method.upper())
            assert_allclose(out.statistic, expected.statistic, rtol=1e-12)

    def test_spec_tests(self):
        # regression test, numbers similar to Monte Carlo simulation
        res_dispersion = np.array(
            [
                [0.1396096387543, 0.8889684245877],
                [0.1396096387543, 0.8889684245877],
                [0.2977840351238, 0.7658680002106],
                [0.1307899995877, 0.8959414342111],
                [0.2790575446168, 0.7802006638236],
                [0.1357101381056, 0.8920504328246],
                [0.2776587511235, 0.7812743277372],
            ]
        )

        res_zi = np.array(
            [
                [00.1389582826821, 0.7093188241734],
                [-0.3727710861669, 0.7093188241734],
                [-0.2496729648642, 0.8028402670888],
                [00.0601651553909, 0.8062350958880],
            ]
        )

        respoi = Poisson(self.endog, self.exog).fit(disp=0)
        dia = PoissonDiagnostic(respoi)
        t_disp = dia.test_dispersion()
        res_disp = np.column_stack((t_disp.statistic, t_disp.pvalue))
        assert_allclose(res_disp, res_dispersion, rtol=1e-8)

        nobs = self.endog.shape[0]
        t_zi_jh = dia.test_poisson_zeroinflation(
            method="broek", exog_infl=np.ones(nobs)
        )
        t_zib = dia.test_poisson_zeroinflation(method="broek")
        t_zim = dia.test_poisson_zeroinflation(method="prob")
        t_zichi2 = dia.test_chisquare_prob(bin_edges=np.arange(3))

        t_zi = np.vstack([t_zi_jh[:2], t_zib[:2], t_zim[:2], t_zichi2[:2]])
        assert_allclose(t_zi, res_zi, rtol=1e-8)

        # test jansakul and hinde with exog_infl
        t_zi_ex = dia.test_poisson_zeroinflation(method="broek", exog_infl=self.exog)
        res_zi_ex = np.array([3.7813218150779, 0.1509719973257])
        assert_allclose(t_zi_ex[:2], res_zi_ex, rtol=1e-8)


@pytest.fixture(scope="module")
def dispersion_no_const():
    # Poisson model without a constant: the sum of the residuals is not zero
    rng = np.random.default_rng(7654321)
    nobs = 250
    exog = rng.uniform(0.2, 1.5, size=(nobs, 2))
    endog = rng.poisson(np.exp(exog @ [0.4, 0.7]) * rng.gamma(4.0, 0.25, size=nobs))
    return endog, exog, Poisson(endog, exog).fit(disp=0)


@pytest.mark.parametrize("model", ["poisson", "glm", "no_const"])
def test_dispersion_closed_form(zi_poisson, dispersion_no_const, model):
    if model == "no_const":
        endog, exog, res = dispersion_no_const
    else:
        endog, exog, res = zi_poisson
    if model == "glm":
        res = GLM(endog, exog, family=families.Poisson()).fit()
    mu = np.exp(exog @ res.params)
    stat, pvalue = _dispersion_reference(endog, mu)

    out = dia.test_poisson_dispersion(res)

    assert_allclose(out.statistic, stat, rtol=1e-8)
    assert_allclose(out.pvalue, pvalue, rtol=1e-7)
    assert out.method == [
        "Dean A",
        "Dean B",
        "Dean C",
        "CT nb2",
        "CT nb1",
        "CT nb2 HC3",
        "CT nb1 HC3",
    ]
    nb2, nb1 = "mu (1 + a mu)", "mu (1 + a)"
    assert out.alternative == [nb2, nb2, nb1, nb2, nb1, nb2, nb1]
    assert out.name == "Poisson Dispersion Test"
    # tuple protocol
    statistic_, pvalue_ = out
    assert_allclose(statistic_, out.statistic)
    assert_allclose(pvalue_, out.pvalue)

    if model == "no_const":
        # the sum of the residuals is only zero with a constant
        assert abs(stat[0] - stat[1]) > 0.1
    else:
        # with a constant, Dean A and B are identical
        assert_allclose(stat[0], stat[1], rtol=1e-6)


def test_dispersion_summary_frame(zi_poisson):
    endog, exog, res = zi_poisson
    out = dia.test_poisson_dispersion(res)
    frame = out.summary_frame()

    assert isinstance(frame, pd.DataFrame)
    assert list(frame.columns) == ["statistic", "pvalue", "method", "alternative"]
    assert len(frame) == 7
    assert_allclose(frame["statistic"].to_numpy(), out.statistic)
    assert_allclose(frame["pvalue"].to_numpy(), out.pvalue)
    assert list(frame["method"]) == out.method
    assert list(frame["alternative"]) == out.alternative


def test_dispersion_method_error(zi_poisson):
    endog, exog, res = zi_poisson
    with pytest.raises(ValueError, match='unknown method "ct"'):
        dia.test_poisson_dispersion(res, method="ct")
    # "all" is the only available method
    out = dia.test_poisson_dispersion(res, method="all")
    assert len(out.statistic) == 7


def test_poisson_diagnostic_dispersion(zi_poisson):
    endog, exog, res = zi_poisson
    out = PoissonDiagnostic(res, y_max=3).test_dispersion()
    expected = dia.test_poisson_dispersion(res)
    assert_allclose(out.statistic, expected.statistic, rtol=1e-12)
    assert_allclose(out.pvalue, expected.pvalue, rtol=1e-12)


@pytest.fixture(scope="module")
def lbw_visits():
    # physician visits in the birth weight data of Hosmer and Lemeshow. The
    # reference values are from results/generate_results_count_diagnostics.R,
    # R 4.6.2
    path = Path(genmod_results.__file__).parent / "stata_lbw_glm.csv"
    data = pd.read_csv(path)
    exog = add_constant(data[["age", "lwt", "smoke"]]).to_numpy()
    endog = data["ftv"].to_numpy()
    return endog, exog, Poisson(endog, exog).fit(disp=0)


@pytest.mark.parametrize(
    "test",
    [
        dia.test_poisson_zeroinflation_broek,
        dia.test_poisson_zeroinflation_jh,
        dia.test_poisson_zeros,
    ],
    ids=["broek", "jh", "zeros"],
)
def test_zero_modification_constant_r(lbw_visits, test):
    # vcdExtra::zero.test, without regressors all three tests are the same
    endog, _, _ = lbw_visits
    out = test(Poisson(endog, np.ones(len(endog))).fit(disp=0))
    if test is dia.test_poisson_zeroinflation_jh:
        statistic = out.statistic
    else:
        # more zeros than expected, zero.test reports the squared statistic
        assert out.statistic > 0
        assert_allclose(out.pvalue_smaller, out.pvalue / 2, rtol=1e-12)
        statistic = out.chi2
    assert_allclose(statistic, 13.0859788252023, rtol=1e-10)
    assert_allclose(out.pvalue, 0.000297514329775054, rtol=1e-10)


def test_zeroinflation_regressors_r(lbw_visits):
    # score and expected information of VGAM::zipoisson at the Poisson model,
    # identity link for the zero-inflation probability
    endog, exog, res = lbw_visits
    out = dia.test_poisson_zeroinflation_broek(res)
    expected = (7.04279760871908, 0.00795846237908481)
    assert_allclose((out.chi2, out.pvalue_chi2), expected, rtol=1e-9)
    out = dia.test_poisson_zeroinflation_jh(res)
    assert_allclose((out.statistic, out.pvalue), expected, rtol=1e-9)

    for columns, expected in [
        ([0, 3], (10.9877115044994, 0.00411195887436483)),
        ([0, 3, 1], (16.7552256651296, 0.000793566902802067)),
    ]:
        out = dia.test_poisson_zeroinflation_jh(res, exog_infl=exog[:, columns])
        assert_allclose((out.statistic, out.pvalue), expected, rtol=1e-9)
        assert out.df == len(columns)


def test_poisson_zeros_bootstrap_r(lbw_visits):
    # Parametric bootstrap as in glmtoolbox::zero.excess, the standard deviation of
    # the number of zeros minus its estimated expectation, 20000 replications
    endog, _, res = lbw_visits
    n_zeros, expected, sd_boot = 100, 88.0069388591973, 3.83131525384154
    assert_equal((endog == 0).sum(), n_zeros)
    assert_allclose(np.exp(-res.predict()).sum(), expected, rtol=1e-10)
    out = dia.test_poisson_zeros(res)
    # rtol: the simulation error is 0.5%, and the variance in the test is
    # asymptotic. The naive variance without the effect of the estimated
    # parameters gives a standard deviation of 6.7.
    assert_allclose(out.statistic, (n_zeros - expected) / sd_boot, rtol=0.02)


def test_dispersion_dean_r(lbw_visits):
    # Dean B: DCluster::DeanB(alternative="two.sided"). In a model with constant
    # the sum of the residuals is zero, and Dean A is the same as Dean B.
    # Dean C is the sum of the dependent variable of the auxiliary regression for
    # CT nb1 divided by sqrt(2 nobs), and AER::dispersiontest(trafo=1) has the mean
    # of that variable as its estimate, alpha.
    endog, _, res = lbw_visits
    out = dia.test_poisson_dispersion(res)
    dean_b = (3.05291636080515, 0.00226629094728788)
    for i in [0, 1]:
        assert_allclose((out.statistic[i], out.pvalue[i]), dean_b, rtol=1e-9)
    alpha = 0.329881088514965
    assert_allclose(out.statistic[2], np.sqrt(len(endog) / 2) * alpha, rtol=1e-9)
    # dispersiontest(alternative="two.sided"), trafo=2 and trafo=1
    assert_allclose(
        out.statistic[3:5], [2.41556847042803, 2.54141441395152], rtol=1e-9
    )
    assert_allclose(
        out.pvalue[3:5], [0.0157106683494407, 0.0110404972594985], rtol=1e-9
    )


@pytest.mark.parametrize("case", ["poisson", "zip"])
def test_chisquare_prob_r(lbw_visits, case):
    # Outer product of gradients regression in R with the scores of
    # sandwich::estfun and the probabilities of stats::dpois and
    # pscl::zeroinfl, cells 0, 1, 2 and 3 or more
    endog, exog, res = lbw_visits
    if case == "poisson":
        expected, rtol = (11.1915891674051, 0.0107337336441133), 1e-7
    else:
        res = ZeroInflatedPoisson(endog, exog, exog[:, [0, 3]]).fit(
            start_params=np.r_[-1.4, 1.2, res.params], disp=0, maxiter=500
        )
        # rtol: the two optimizers agree to about 1e-7 in the parameters
        expected, rtol = (1.65463268051775, 0.647066630348752), 1e-5
    probs = res.predict(which="prob", y_values=np.arange(4))
    probs[:, 3] = 1 - probs[:, :3].sum(1)
    out = dia.test_chisquare_prob(res, probs)
    assert_allclose((out.statistic, out.pvalue), expected, rtol=rtol)
    assert out.df == 3


@pytest.mark.parametrize("unwrapped", [False, True], ids=["wrapper", "results"])
@pytest.mark.parametrize("use_endog", [True, False])
@pytest.mark.parametrize("include_score", [False, True])
@pytest.mark.parametrize("test_vars", ["constant", "regressor"])
def test_dispersion_generic_closed_form(
    zi_poisson, test_vars, include_score, use_endog, unwrapped
):
    # Variable addition test of the variance function, used in the GLM tests
    # of the dispersion. The auxiliary regression is solved with lstsq, and
    # the HC3 Wald test is written out.
    endog, exog, res = zi_poisson
    nobs = len(endog)
    mu = np.exp(exog @ res.params)
    ex = np.ones((nobs, 1)) if test_vars == "constant" else exog
    k_test = ex.shape[1]
    y_aux = ((endog - mu) ** 2 - (endog if use_endog else mu)) / mu

    if include_score:
        x = np.column_stack([ex, exog * (endog - mu)[:, None]])
    else:
        x = ex
    beta = np.linalg.lstsq(x, y_aux, rcond=None)[0]
    resid = y_aux - x @ beta
    if include_score:
        xtx_inv = np.linalg.inv(x.T @ x)
        hat = np.einsum("ij,jk,ik->i", x, xtx_inv, x)
        xe = x * (resid / (1 - hat))[:, None]
        cov = xtx_inv @ (xe.T @ xe) @ xtx_inv
        b = beta[:k_test]
        statistic = b @ np.linalg.solve(cov[:k_test, :k_test], b)
    else:
        # nobs times the uncentered R-squared
        statistic = nobs * (1 - resid @ resid / (y_aux @ y_aux))

    res_in = res._results if unwrapped else res
    stat, pvalue = dia._test_poisson_dispersion_generic(
        res_in, ex, include_score=include_score, use_endog=use_endog
    )
    assert_allclose(stat, statistic, rtol=1e-7)
    assert_allclose(pvalue, stats.chi2.sf(statistic, k_test), rtol=1e-6)


@pytest.mark.parametrize("cov_type", ["nonrobust", "HC3"])
@pytest.mark.parametrize("include_score", [False, True])
@pytest.mark.parametrize("controls", [False, True])
def test_dispersion_generic_controls(zi_poisson, controls, include_score, cov_type):
    # Test of the NB2 variance function mu (1 + a mu), the tested variable is
    # mu, optionally with the NB1 term (a constant) as a control variable.
    # With only the tested variable, the statistic is nobs times the
    # uncentered R-squared of the auxiliary regression. Otherwise it is the
    # Wald test of the tested coefficient: with the nonrobust covariance
    # (nobs - k) (R2 - R2_r) / (1 - R2), from the uncentered R-squared of the
    # auxiliary regression with (R2) and without (R2_r) the tested variable,
    # and with HC3 written out.
    endog, exog, res = zi_poisson
    nobs = len(endog)
    mu = np.exp(exog @ res.params)
    y_aux = ((endog - mu) ** 2 - endog) / mu
    ex = mu[:, None]
    added = []
    if include_score:
        added.append(exog * (endog - mu)[:, None])
    if controls:
        added.append(np.ones((nobs, 1)))
    x = np.column_stack([ex] + added)

    def rsquared(x_aux):
        resid = y_aux - x_aux @ np.linalg.lstsq(x_aux, y_aux, rcond=None)[0]
        return 1 - resid @ resid / (y_aux @ y_aux)

    if not added:
        statistic = nobs * rsquared(x)
    elif cov_type == "nonrobust":
        k = x.shape[1]
        r2, r2_r = rsquared(x), rsquared(np.column_stack(added))
        statistic = (nobs - k) * (r2 - r2_r) / (1 - r2)
    else:
        beta = np.linalg.lstsq(x, y_aux, rcond=None)[0]
        resid = y_aux - x @ beta
        xtx_inv = np.linalg.inv(x.T @ x)
        hat = np.einsum("ij,jk,ik->i", x, xtx_inv, x)
        xe = x * (resid / (1 - hat))[:, None]
        cov = xtx_inv @ (xe.T @ xe) @ xtx_inv
        statistic = beta[0] ** 2 / cov[0, 0]

    stat, pvalue = dia._test_poisson_dispersion_generic(
        res,
        ex,
        exog_new_control=np.ones((nobs, 1)) if controls else None,
        include_score=include_score,
        cov_type=cov_type,
    )
    assert_allclose(stat, statistic, rtol=1e-7)
    assert_allclose(pvalue, stats.chi2.sf(statistic, 1), rtol=1e-6)


def test_dispersion_negative_binomial_score(zi_poisson):
    # Dean B is the score test of a = 0 in the NB2 alternative, mu (1 + a mu),
    # and Dean C the one in the NB1 alternative, mu (1 + a). The score with
    # respect to a at a = 0 is computed from the NB log-pmf by one step
    # of Richardson extrapolation of a one-sided difference quotient.
    # Information: 1/2 sum(mu**2) and n / 2, the parameters are orthogonal
    endog, exog, res = zi_poisson
    nobs = len(endog)
    mu = np.exp(exog @ res.params)
    ll0 = stats.poisson.logpmf(endog, mu).sum()

    def derivative(size_fn, a=1e-3):
        def quotient(h):
            size = size_fn(h)
            ll = stats.nbinom.logpmf(endog, size, size / (size + mu)).sum()
            return (ll - ll0) / h

        return 2 * quotient(a / 2) - quotient(a)

    z_nb2 = derivative(lambda h: np.full(nobs, 1 / h)) / np.sqrt(0.5 * (mu**2).sum())
    z_nb1 = derivative(lambda h: mu / h) / np.sqrt(0.5 * nobs)

    out = dia.test_poisson_dispersion(res)
    # rtol: truncation error of the extrapolated difference quotient
    assert_allclose(out.statistic[1], z_nb2, rtol=1e-4)
    assert_allclose(out.statistic[2], z_nb1, rtol=1e-4)


def test_dispersion_cameron_trivedi_hc3():
    # Reference values from R 4.6.2, the t values of the auxiliary regressions
    # of Cameron and Trivedi with the HC3 covariance, same data and model as
    # in test_dispersion_cameron_trivedi below, with
    # library(sandwich); library(lmtest)
    # coeftest(lm(aux ~ 0 + fitted(m)), vcov = vcovHC(type = "HC3"))[1, 3]
    # coeftest(lm(aux ~ 1), vcov = vcovHC(type = "HC3"))[1, 3]
    # p-values are 2 * pnorm(-abs(t))
    data = cpunish.load_pandas().data
    exog = add_constant(data.iloc[:, 1:])
    exog["INCOME"] /= 10000
    exog["VC100k96"] /= 100
    res = Poisson(data["EXECUTIONS"], exog).fit(disp=0)
    t_disp = res.get_diagnostic().test_dispersion()

    assert_equal(t_disp.method[5:], ["CT nb2 HC3", "CT nb1 HC3"])
    stat = [-0.3242386433835, 0.4041766129487]
    assert_allclose(t_disp.statistic[5:], stat, rtol=1e-7)
    assert_allclose(t_disp.pvalue[5:], 2 * stats.norm.sf(np.abs(stat)), rtol=1e-7)


def test_dispersion_cameron_trivedi():
    # Reference values from R 4.6.2, the t values of the auxiliary
    # regressions of Cameron and Trivedi, as in AER::dispersiontest with
    # trafo=2 and trafo=1. The data are statsmodels.datasets.cpunish, read
    # from statsmodels/datasets/cpunish/cpunish.csv:
    # d <- read.csv("cpunish.csv")
    # m <- glm(EXECUTIONS ~ INCOME + PERPOVERTY + PERBLACK + VC100k96 +
    #          SOUTH + DEGREE, family = poisson, data = d)
    # y <- d$EXECUTIONS
    # aux <- ((y - fitted(m))^2 - y) / fitted(m)
    # summary(lm(aux ~ 0 + fitted(m)))$coef[1, 3]  # CT nb2
    # summary(lm(aux ~ 1))$coef[1, 3]  # CT nb1
    # p-values are 2 * pnorm(-abs(t))
    data = cpunish.load_pandas().data
    exog = add_constant(data.iloc[:, 1:])
    # rescaled for the optimizer, this does not change the fitted means
    exog["INCOME"] /= 10000
    exog["VC100k96"] /= 100
    res = Poisson(data["EXECUTIONS"], exog).fit(disp=0)
    t_disp = res.get_diagnostic().test_dispersion()

    assert_equal(t_disp.method[3:5], ["CT nb2", "CT nb1"])
    assert_equal(t_disp.alternative[3:5], ["mu (1 + a mu)", "mu (1 + a)"])
    assert_allclose(
        t_disp.statistic[3:5], [-0.2146602686046, 0.4166157166480], rtol=1e-7
    )
    assert_allclose(t_disp.pvalue[3:5], [0.8300322014860, 0.6769595116348], rtol=1e-7)


def test_poisson_diagnostic_r():
    # results/generate_results_count.R
    data, results = load_results_r("count")
    ref = results["diagnostic"]
    exog = add_constant(data[["x1", "x2"]])
    res = Poisson(data["y_zip"], exog).fit(method="newton", tol=1e-12, disp=0)
    dia = res.get_diagnostic()
    # DCluster::DeanB. Dean A is the same in a model with a constant and the
    # log link, where the sum of the residuals is zero.
    disp = dia.test_dispersion()
    assert_equal(disp.method[:3], ["Dean A", "Dean B", "Dean C"])
    assert_allclose(disp.statistic[:2], ref["dean_b"], rtol=1e-10)
    assert_allclose(disp.pvalue[:2], ref["dean_b_pvalue"], rtol=1e-8)
    # Dean C is the score test of the generalized Poisson model of glmmTMB
    assert_allclose(disp.statistic[2], ref["dean_c"], rtol=1e-10)
    # the test of He et al. with the delta method of marginaleffects
    zeros = dia.test_poisson_zeroinflation(method="prob")
    assert_allclose(zeros.statistic, ref["zeros"], rtol=1e-8)

    # vcdExtra::zero.test, the score test of van den Broek without regressors.
    # The other tests are the same in this case.
    exog = np.ones((len(data), 1))
    dia = Poisson(data["y_zip"], exog).fit(disp=0).get_diagnostic()
    for kwds in ({"method": "prob"}, {"method": "broek"}):
        res_zi = dia.test_poisson_zeroinflation(**kwds)
        assert_allclose(res_zi.chi2, ref["zero_test"], rtol=1e-8)
        assert_allclose(res_zi.pvalue, ref["zero_test_pvalue"], rtol=1e-7)
    res_zi = dia.test_poisson_zeroinflation(method="broek", exog_infl=exog)
    assert_allclose(res_zi.statistic, ref["zero_test"], rtol=1e-8)
    assert_allclose(res_zi.pvalue, ref["zero_test_pvalue"], rtol=1e-7)
