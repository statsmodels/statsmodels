"""
Test SVAR estimation
"""

from statsmodels.compat.platform import PLATFORM_WIN

from contextlib import nullcontext
import pickle
import warnings

import numpy as np
from numpy.testing import assert_allclose, assert_almost_equal, assert_equal
import pandas as pd
from pandas.testing import assert_frame_equal, assert_index_equal
import pytest
from scipy import stats

import statsmodels.datasets.macrodata
from statsmodels.tools.sm_exceptions import (
    ConvergenceWarning,
    HessianInversionWarning,
    MissingDataError,
)
from statsmodels.tools.testing import warns_or_none
from statsmodels.tsa.vector_ar.hypothesis_test_results import ErrorBand
from statsmodels.tsa.vector_ar.svar_model import SVAR, SVARProcess, SVARResults
from statsmodels.tsa.vector_ar.var_model import VAR

from .results import results_svar_vars

DECIMAL_6 = 6
DECIMAL_5 = 5
DECIMAL_4 = 4


class TestSVAR:
    @classmethod
    def setup_class(cls):
        mdata = statsmodels.datasets.macrodata.load_pandas().data
        mdata = mdata[["realgdp", "realcons", "realinv"]]
        data = mdata.values
        data = np.diff(np.log(data), axis=0)
        A = np.asarray([[1, 0, 0], ["E", 1, 0], ["E", "E", 1]], dtype="U")
        B = np.asarray([["E", 0, 0], [0, "E", 0], [0, 0, "E"]], dtype="U")
        results = SVAR(data, svar_type="AB", A=A, B=B).fit(maxlags=3)
        cls.res1 = results
        from .results import results_svar_st

        cls.res2 = results_svar_st.results_svar1_small

    def _reformat(self, x):
        return x[[1, 4, 7, 2, 5, 8, 3, 6, 9, 0], :].ravel("F")

    def test_A(self):
        assert_almost_equal(self.res1.A, self.res2.A, DECIMAL_4)

    def test_B(self):
        # see issue #3148, adding np.abs to make solution positive
        # general case will need positive sqrt of covariance matrix
        assert_almost_equal(np.abs(self.res1.B), self.res2.B, DECIMAL_4)

    def test_basic(self):
        res1 = self.res1
        res2 = self.res2
        assert_allclose(self._reformat(res1.params), res2.b_var, atol=1e-12)
        bse_st = np.sqrt(np.diag(res2.V_var))
        assert_allclose(self._reformat(res1.bse), bse_st, atol=1e-12)

    def test_llf_ic(self):
        res1 = self.res1
        res2 = self.res2
        assert_allclose(res1.llf, res2.ll_var, atol=1e-12)
        # different definition, missing constant term ?
        corr_const = -8.51363119922803
        assert_allclose(res1.fpe, res2.fpe_var, atol=1e-12)
        assert_allclose(res1.aic - corr_const, res2.aic_var, atol=1e-12)
        assert_allclose(res1.bic - corr_const, res2.sbic_var, atol=1e-12)
        assert_allclose(res1.hqic - corr_const, res2.hqic_var, atol=1e-12)

    @pytest.mark.smoke
    def test_irf(self):
        # mostly SMOKE, API test
        # this only checks that the methods work and produce the same result
        res1 = self.res1
        # the ML fits of the replications may not converge, depending on the platform
        with (
            pytest.warns(FutureWarning),
            warns_or_none(ConvergenceWarning, match="Maximum Likelihood optim"),
        ):
            errband1 = res1.sirf_errband_mc(
                orth=False,
                repl=50,
                steps=10,
                signif=0.05,
                rng=987123,
                burn=100,
                cum=False,
            )
        assert isinstance(errband1, ErrorBand)

        irf = res1.irf()
        # the ML fits of the replications may not converge, depending on the platform
        with (
            pytest.warns(FutureWarning),
            warns_or_none(ConvergenceWarning, match="Maximum Likelihood optim"),
        ):
            errband2 = irf.errband_mc(
                orth=False, svar=True, repl=50, signif=0.05, rng=987123, burn=100
            )
        assert isinstance(errband2, ErrorBand)
        # Windows precision limits require non-zero atol
        atol = 1e-6 if PLATFORM_WIN else 1e-8
        assert_allclose(errband1.lower, errband2.lower, rtol=1e-8, atol=atol)
        assert_allclose(errband1.upper, errband2.upper, rtol=1e-8, atol=atol)

    def test_irf_var_order_not_implemented(self):
        # var_order is not supported and must not be silently ignored,
        # matching VARResults.irf
        with pytest.raises(NotImplementedError, match="variable order"):
            self.res1.irf(var_order=[2, 0, 1])

    @pytest.mark.parametrize(
        "rng",
        [0, np.random.RandomState(0), np.random.default_rng(0)],
        ids=["int", "randomstate", "generator"],
    )
    def test_sirf_errband_mc_replications_differ(self, rng):
        # GH: sirf_errband_mc's internal irf_resim-equivalent loop
        # re-derived a fresh generator from the raw seed on every Monte
        # Carlo iteration, so every replication was identical for an int
        # seed (or a freshly-instantiated RandomState/Generator). With
        # degenerate (identical) replications the resulting error band
        # collapses to lower == upper.
        warn_cm = pytest.warns(FutureWarning) if isinstance(rng, int) else nullcontext()
        # the ML fits of the replications may not converge, depending on the platform
        with (
            warn_cm,
            warns_or_none(ConvergenceWarning, match="Maximum Likelihood optim"),
        ):
            errband = self.res1.sirf_errband_mc(
                orth=False, repl=5, steps=3, signif=0.5, rng=rng, burn=10, cum=False
            )
        assert not np.allclose(errband.lower, errband.upper)

    def test_sirf_errband_mc_one_convergence_warning(self, monkeypatch):
        # The fit of each replication warned if it did not converge, which
        # gave one warning per replication.
        fit = SVAR.fit

        def fit_one_iteration(self, **kwds):
            return fit(self, maxiter=1, **kwds)

        monkeypatch.setattr(SVAR, "fit", fit_one_iteration)
        rng = np.random.default_rng(0)
        with pytest.warns(ConvergenceWarning, match="5 of 5 Monte Carlo") as record:
            self.res1.sirf_errband_mc(repl=5, steps=3, rng=rng, burn=10)
        assert len(record) == 1

    def test_sirf_errband_mc_reproducible_with_int_seed(self):
        # the ML fits of the replications may not converge, depending on the platform
        with (
            pytest.warns(FutureWarning),
            warns_or_none(ConvergenceWarning, match="Maximum Likelihood optim"),
        ):
            errband1 = self.res1.sirf_errband_mc(
                orth=False, repl=5, steps=3, signif=0.5, rng=0, burn=10, cum=False
            )
        # the ML fits of the replications may not converge, depending on the platform
        with (
            pytest.warns(FutureWarning),
            warns_or_none(ConvergenceWarning, match="Maximum Likelihood optim"),
        ):
            errband2 = self.res1.sirf_errband_mc(
                orth=False, repl=5, steps=3, signif=0.5, rng=0, burn=10, cum=False
            )
        assert_allclose(errband1.lower, errband2.lower)
        assert_allclose(errband1.upper, errband2.upper)


def test_oneparam():
    # regression test, one parameter in A, B, issue #9302
    rs = np.random.RandomState(873562)
    lags = 2
    nobs = 200
    y = rs.randn(nobs, 3)
    y[1:] += 0.5 * y[:-1]
    A = np.asarray([[1, "E"], [0, 1.0]])
    # A_guess = np.asarray([[1, 0.2], [0, 1.]])
    B = np.eye(2, dtype=object)

    k = 2
    model = SVAR(y[:, :k], svar_type="AB", A=A, B=B)
    model.k_exog_user = 0
    results = model.fit(maxlags=lags, solver="bfgs")  # "newton")
    results.k_exog_user = 0
    results.summary()

    # regression number
    assert_allclose(results.A[0, 1], -0.075818, atol=1e-5)

    results = model.fit(maxlags=lags, solver="newton")
    results.k_exog_user = 0
    results.summary()

    # regression number
    assert_allclose(results.A[0, 1], -0.075818, atol=1e-5)


def test_invalid_svar_type_raises():
    rs = np.random.RandomState(0)
    y = rs.randn(50, 2)
    with pytest.raises(ValueError, match="svar_type"):
        SVAR(y, svar_type="invalid")


def test_summary_no_user_exog():
    rs = np.random.RandomState(0)
    data = rs.randn(200, 3)
    B = np.asarray([[1, "E", "E"], [0, 1, "E"], [0, 0, 1]], dtype="U")
    results = SVAR(data, svar_type="B", B=B).fit(maxlags=2, solver="newton")
    assert results.k_exog_user == 0
    results.summary()


def _macro_data():
    mdata = statsmodels.datasets.macrodata.load_pandas().data
    mdata = mdata[["realgdp", "realcons", "realinv"]]
    return np.diff(np.log(mdata.values), axis=0)


_LOWER = np.array([["E", 0, 0], ["E", "E", 0], ["E", "E", "E"]], dtype="U")
_UNIT_LOWER = np.array([[1, 0, 0], ["E", 1, 0], ["E", "E", 1]], dtype="U")
_DIAG = np.array([["E", 0, 0], [0, "E", 0], [0, 0, "E"]], dtype="U")
_OVER = np.array([[1, 0, 0], ["E", 1, 0], [0, "E", 1]], dtype="U")

# The models of results/results_svar_vars.R: svar_type, A, B
VARS_MODELS = {
    "a": ("A", _LOWER, None),
    "b": ("B", None, _LOWER),
    "ab": ("AB", _UNIT_LOWER, _DIAG),
    "ab_over": ("AB", _OVER, _DIAG),
}


def _theta(model, A, B):
    # the free parameters in the order of SVAR.loglike: the "E" entries of A
    # and then those of B, each in row-major order
    return np.r_[A[model.A_mask], B[model.B_mask]]


def _vec_index(model):
    # positions of the free parameters in (vec(A), vec(B)), column-major
    k = model.neqs
    ia, ja = np.nonzero(model.A_mask)
    ib, jb = np.nonzero(model.B_mask)
    return np.r_[ja * k + ia, k**2 + jb * k + ib]


def _ma_coefs(coefs, maxn):
    # Phi_0, ..., Phi_maxn as the upper left blocks of the powers of the
    # companion matrix (Lutkepohl 2005, Section 2.1.2)
    p, k, _ = coefs.shape
    companion = np.zeros((k * p, k * p))
    companion[:k] = np.hstack(list(coefs))
    companion[k:, :-k] = np.eye(k * (p - 1))
    power = np.eye(k * p)
    phi = []
    for _ in range(maxn + 1):
        phi.append(power[:k, :k])
        power = power @ companion
    return np.array(phi)


def _fit_vars_model(name):
    svar_type, A, B = VARS_MODELS[name]
    ref = getattr(results_svar_vars, name)
    model = SVAR(_macro_data(), svar_type, A=A, B=B)
    # statsmodels does not normalize the signs as vars does, so start near the
    # estimate of vars
    res = model.fit(
        maxlags=3,
        solver="newton",
        A_guess=1.01 * ref["A"][model.A_mask],
        B_guess=1.01 * ref["B"][model.B_mask],
    )
    return model, res, ref


def _fit_b_model(endog, maxlags=None, trend="c", **kwargs):
    # B-model with a lower triangular B, whose estimate is the Cholesky factor
    # of sigma_u; newton started 1% away from it converges without warnings
    lags = 1 if maxlags is None else maxlags
    var_res = VAR(endog).fit(lags, trend=trend)
    chol = np.linalg.cholesky(np.asarray(var_res.sigma_u))
    k = chol.shape[0]
    B = np.where(np.tril(np.ones((k, k))) > 0, "E", "0")
    model = SVAR(endog, "B", B=B, **kwargs)
    res = model.fit(
        maxlags=maxlags,
        trend=trend,
        solver="newton",
        B_guess=1.01 * chol[model.B_mask],
    )
    return res, var_res


def test_vars_var_coefficients():
    _, res, _ = _fit_vars_model("ab")
    coef = results_svar_vars.var_coef
    # vars orders the coefficients of each equation as [lags, const]
    assert_allclose(res.params[1:], coef[:, :-1].T, rtol=1e-10)
    assert_allclose(res.params[0], coef[:, -1], rtol=1e-10)
    assert_allclose(res.sigma_u, results_svar_vars.sigma_u, rtol=1e-10)
    assert res.k_ar == 3
    assert res.nobs == len(_macro_data()) - 3


@pytest.mark.parametrize("name", list(VARS_MODELS))
def test_vars_estimates(name):
    model, res, ref = _fit_vars_model(name)
    _, A, B = VARS_MODELS[name]
    # newton with the analytic score converges to the optimum (1e-11 here)
    assert_allclose(res.A, ref["A"], rtol=1e-6)
    assert_allclose(res.B, ref["B"], rtol=1e-6)
    a_mask = np.zeros((3, 3), dtype=bool) if A is None else A == "E"
    b_mask = np.zeros((3, 3), dtype=bool) if B is None else B == "E"
    assert_equal(res.A_mask, a_mask)
    assert_equal(res.B_mask, b_mask)
    assert_equal(model.A_mask, a_mask)
    assert_equal(model.B_mask, b_mask)


@pytest.mark.parametrize("name", list(VARS_MODELS))
def test_vars_loglike(name):
    model, _, ref = _fit_vars_model(name)
    theta_hat = _theta(model, ref["A"], ref["B"])
    theta_fixed = _theta(model, ref["A_fixed"], ref["B_fixed"])
    assert_allclose(model.loglike(theta_hat), ref["loglike_hat"], rtol=1e-12)
    assert_allclose(model.loglike(theta_fixed), ref["loglike_fixed"], rtol=1e-12)


@pytest.mark.parametrize("name", list(VARS_MODELS))
def test_vars_score(name):
    model, _, ref = _fit_vars_model(name)
    theta_fixed = _theta(model, ref["A_fixed"], ref["B_fixed"])
    expected = _theta(model, ref["score_A_fixed"], ref["score_B_fixed"])
    # The score is analytic (agrees with vars to 4e-14 here)
    score = model.score(theta_fixed)
    assert_allclose(score, expected, rtol=1e-10)
    # a column vector is accepted
    assert_allclose(model.score(theta_fixed[:, None]), score, rtol=1e-15)


@pytest.mark.parametrize("name", ["a", "b", "ab"])
def test_vars_hessian_inverse_information(name):
    # For a just-identified model the estimate reproduces sigma_u, so that the
    # observed information equals the information matrix of vars' scoring
    # method, whose inverse gives vars' Ase and Bse.
    model, _, ref = _fit_vars_model(name)
    theta_hat = _theta(model, ref["A"], ref["B"])
    idx = _vec_index(model)
    expected = ref["cov_hat"][np.ix_(idx, idx)]
    hess = model.hessian(theta_hat)
    cov = np.linalg.inv(-hess)
    # numerical second derivatives
    assert_allclose(np.sqrt(np.diag(cov)), np.sqrt(np.diag(expected)), rtol=5e-3)
    # entries that are zero in the information inverse come out at the size
    # of the error of the numerical Hessian
    atol = 1e-3 * np.max(np.diag(expected))
    assert_allclose(cov, expected, rtol=1e-2, atol=atol)
    # a column vector is accepted
    assert_allclose(model.hessian(theta_hat[:, None]), hess, rtol=1e-15)


@pytest.mark.parametrize("name", list(VARS_MODELS))
def test_vars_cov_ab(name):
    # vars' cov_hat is the inverse of the information matrix of its scoring
    # method at its estimates, in the coordinates (vec(A), vec(B)) with zero
    # rows and columns for the fixed entries. cov_ab is compared at the
    # estimates of vars (results with its A and B) and at those of statsmodels.
    model, res, ref = _fit_vars_model(name)
    idx = _vec_index(model)
    expected = ref["cov_hat"][np.ix_(idx, idx)]
    at_vars = SVARResults(
        res.endog,
        res.endog_lagged,
        res.params,
        res.sigma_u,
        res.k_ar,
        A=ref["A"],
        B=ref["B"],
        A_mask=res.A_mask,
        B_mask=res.B_mask,
        model=model,
        names=res.names,
    )
    # identified models: no warning
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        cov_at_vars, cov = at_vars.cov_ab, res.cov_ab
    # atol: entries that are zero in exact arithmetic are at rounding level
    atol = 1e-12 * np.max(np.abs(expected))
    assert_allclose(cov_at_vars, expected, rtol=1e-10, atol=atol)
    # the estimates of newton agree with those of vars to about 1e-11
    assert_allclose(cov, expected, rtol=1e-7, atol=atol)


def _fit_ab_correlated():
    # A just-identified AB model whose estimates of A and B are correlated (by
    # up to 0.39). inv(A) B is lower triangular, so the estimate follows from
    # the Cholesky factor of sigma_u; newton is started 1% away from it.
    a = np.array([[1, 0, 0], ["E", 1, 0], [0, "E", 1]], dtype="U")
    b = np.array([["E", 0, 0], [0, "E", 0], ["E", 0, "E"]], dtype="U")
    model = SVAR(_macro_data(), "AB", A=a, B=b)
    chol = np.linalg.cholesky(VAR(_macro_data()).fit(3).sigma_u)
    a_hat = np.eye(3)
    a_hat[1, 0] = -chol[1, 0] / chol[0, 0]
    a_hat[2, 1] = -chol[2, 1] / chol[1, 1]
    b_hat = a_hat @ chol
    res = model.fit(
        maxlags=3,
        solver="newton",
        A_guess=1.01 * a_hat[model.A_mask],
        B_guess=1.01 * b_hat[model.B_mask],
    )
    return model, res


@pytest.mark.parametrize("name", ["a", "b", "ab", "ab_correlated"])
def test_cov_ab_inverse_hessian(name):
    # For a just-identified model the information matrix at the estimates is
    # the negative Hessian of the log-likelihood
    if name == "ab_correlated":
        model, res = _fit_ab_correlated()
    else:
        model, res, _ = _fit_vars_model(name)
    cov = np.linalg.inv(-model.hessian(_theta(model, res.A, res.B)))
    # numerical second derivatives (6e-5 relative here), compared as standard
    # errors and correlations, since the entries of A and B differ in scale;
    # atol: correlations are between -1 and 1, and some are zero
    se = np.sqrt(np.diag(res.cov_ab))
    se_hess = np.sqrt(np.diag(cov))
    assert_allclose(se, se_hess, rtol=1e-3)
    corr = res.cov_ab / np.outer(se, se)
    assert_allclose(corr, cov / np.outer(se_hess, se_hess), rtol=1e-3, atol=1e-3)


# Models that are not identified, fitted with override=True. The rank of the
# derivative of the covariance of the model with respect to the free entries
# is below their number at the estimates (3 of 6, 6 of 9 and 6 of 7), far
# from the tolerance of the rank (2e-15 relative to the largest singular
# value): the other singular values are below 3e-17 or above 8e-6 of it.
_NOT_IDENTIFIED = {
    # free entries at the same positions in A and B: inverting the information
    # matrix raised a LinAlgError
    "diag_diag": (_DIAG, _DIAG),
    # more free entries than distinct entries of sigma_u: the inverse was
    # garbage, with negative variances
    "too_many": (_UNIT_LOWER, _LOWER),
    # one free entry too many: the rank is one short
    "one_too_many": (
        _UNIT_LOWER,
        np.array([["E", 0, 0], ["E", "E", 0], [0, 0, "E"]], dtype="U"),
    ),
}
_NOT_IDENTIFIED_MSG = "The SVAR is not identified at the estimates"


def _fit_not_identified(name):
    a, b = _NOT_IDENTIFIED[name]
    model = SVAR(_macro_data(), "AB", A=a, B=b)
    # the Hessian of the fit may not be invertible, depending on the platform
    with warns_or_none(HessianInversionWarning, match="Inverting hessian failed"):
        return model.fit(maxlags=3, override=True)


@pytest.mark.parametrize("name", list(_NOT_IDENTIFIED))
def test_cov_ab_not_identified(name):
    # The covariance does not exist: NaN with a warning, issued once
    res = _fit_not_identified(name)
    n_free = res.A_mask.sum() + res.B_mask.sum()
    with pytest.warns(HessianInversionWarning, match=_NOT_IDENTIFIED_MSG):
        cov = res.cov_ab
    assert cov.shape == (n_free, n_free)
    assert np.all(np.isnan(cov))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert np.all(np.isnan(res.cov_ab))


@pytest.mark.parametrize("name", list(_NOT_IDENTIFIED))
def test_svar_irf_cov_not_identified(name):
    # Everything computed from cov_ab is NaN, at every horizon, including the
    # impact period; the structural responses and the reduced-form
    # covariances are not affected
    res = _fit_not_identified(name)
    irf = res.irf(4)
    methods = [
        "cov",
        "cum_effect_cov",
        "lr_effect_cov",
        "stderr",
        "cum_effect_stderr",
        "lr_effect_stderr",
    ]
    with pytest.warns(HessianInversionWarning, match=_NOT_IDENTIFIED_MSG) as record:
        values = [getattr(irf, method)(svar=True) for method in methods]
    assert len(record) == 1
    for value in values:
        assert np.all(np.isnan(value))
    assert np.all(np.isfinite(irf.svar_irfs))
    for method in methods:
        assert np.all(np.isfinite(getattr(irf, method)()))


@pytest.mark.thread_unsafe(reason="uses matplotlib")
@pytest.mark.matplotlib
@pytest.mark.parametrize("method", ["plot", "plot_cum_effects"])
@pytest.mark.parametrize("name", list(_NOT_IDENTIFIED))
def test_plot_not_identified(close_figures, name, method):
    # The default plots run: the structural responses with NaN bands
    res = _fit_not_identified(name)
    irf = res.irf(4)
    with pytest.warns(HessianInversionWarning, match=_NOT_IDENTIFIED_MSG):
        fig = getattr(irf, method)()
    values = irf.svar_irfs if method == "plot" else irf.svar_cum_effects
    for i in range(3):
        for j in range(3):
            lines = [line.get_ydata() for line in fig.axes[3 * i + j].lines]
            assert_allclose(lines[0], values[:, i, j], rtol=1e-12)
            assert np.all(np.isnan(lines[1]))
            assert np.all(np.isnan(lines[2]))


@pytest.mark.parametrize("name", list(VARS_MODELS))
def test_vars_structural_irf(name):
    _, res, ref = _fit_vars_model(name)
    # entries that are zero in exact arithmetic (Theta_0 = inv(A) B is
    # triangular) are at rounding level
    atol = 1e-12 * np.max(np.abs(ref["irf"]))
    process = SVARProcess(res.coefs, res.intercept, res.sigma_u, ref["A"], ref["B"])
    assert_allclose(process.svar_ma_rep(10), ref["irf"], rtol=1e-10, atol=atol)

    # Theta_h = Phi_h inv(A) B at the estimates of statsmodels
    expected = _ma_coefs(res.coefs, 10) @ np.linalg.solve(res.A, res.B)
    irf = res.irf(10)
    assert_allclose(irf.svar_irfs, expected, rtol=1e-10, atol=atol)
    assert_allclose(res.svar_ma_rep(10), expected, rtol=1e-10, atol=atol)


def test_vars_lr_overidentification():
    # With a diagonal B, the trace term of the log-likelihood is neqs at the
    # estimate, so twice the difference of the log-likelihoods of the
    # just-identified and the over-identified model is vars' LR statistic
    # nobs * (log det(Sigma(theta)) - log det(sigma_u)).
    model_ab, _, ref_ab = _fit_vars_model("ab")
    model_over, _, ref_over = _fit_vars_model("ab_over")
    llf_ab = model_ab.loglike(_theta(model_ab, ref_ab["A"], ref_ab["B"]))
    llf_over = model_over.loglike(_theta(model_over, ref_over["A"], ref_over["B"]))
    assert_allclose(2 * (llf_ab - llf_over), ref_over["lr"], rtol=1e-10)
    # K (K + 1) / 2 identified parameters less the free ones
    n_free = model_over.A_mask.sum() + model_over.B_mask.sum()
    assert 3 * 4 // 2 - n_free == ref_over["lr_df"]


def test_svar_loglike_closed_form():
    # The log-likelihood is the Gaussian log-likelihood of the residuals with
    # covariance inv(A) B B' inv(A)', after scaling the residuals so that
    # their cross product divided by nobs is sigma_u (which divides by
    # df_resid). B has a fixed nonzero entry.
    rng = np.random.default_rng(37411)
    y = rng.standard_normal((150, 2))
    y[1:] += 0.4 * y[:-1]
    A = np.array([[1, 0], ["E", 1]], dtype="U")
    B = np.array([["E", 0], ["0.3", "E"]], dtype="U")
    model = SVAR(y, svar_type="AB", A=A, B=B)
    res = model.fit(maxlags=2, solver="newton", A_guess=[0.25], B_guess=[1.0, 1.0])
    assert_allclose(res.B[1, 0], 0.3, rtol=1e-15)
    a21, b11, b22 = 0.4, 1.3, 0.8
    a_mat = np.array([[1, 0], [a21, 1]])
    b_mat = np.array([[b11, 0], [0.3, b22]])
    a_inv = np.linalg.inv(a_mat)
    cov = a_inv @ b_mat @ b_mat.T @ a_inv.T
    scaled = res.resid * np.sqrt(res.nobs / res.df_resid)
    expected = stats.multivariate_normal(np.zeros(2), cov).logpdf(scaled).sum()
    assert_allclose(model.loglike(np.array([a21, b11, b22])), expected, rtol=1e-12)


def test_svar_lag_order_default_is_one():
    res, var_res = _fit_b_model(_macro_data(), maxlags=None)
    assert res.k_ar == 1
    assert_allclose(res.params, var_res.params, rtol=1e-10)
    assert_allclose(res.sigma_u, var_res.sigma_u, rtol=1e-10)
    # newton with the analytic score converges to the Cholesky factor
    assert_allclose(res.B, np.linalg.cholesky(var_res.sigma_u), rtol=1e-6)


@pytest.mark.parametrize("trend", ["n", "c"])
def test_intercept_as_var(trend):
    # With trend "n", the intercept was params[0], the coefficients of the
    # first lag, which mean, intercept_longrun and simulate_var used
    from statsmodels.tsa.vector_ar.var_model import VAR

    mdata = statsmodels.datasets.macrodata.load_pandas().data
    data = np.diff(np.log(mdata[["realgdp", "realcons", "realinv"]].values), axis=0)
    A = np.asarray([[1, 0, 0], ["E", 1, 0], ["E", "E", 1]], dtype="U")
    B = np.asarray([["E", 0, 0], [0, "E", 0], [0, 0, "E"]], dtype="U")
    start = {"A_guess": [-0.5, -5.5, 3.0], "B_guess": [0.0075, 0.005, 0.02]}
    # the ML fit may not converge, depending on the platform
    with warns_or_none(ConvergenceWarning, match="Maximum Likelihood optim"):
        res = SVAR(data, "AB", A=A, B=B).fit(maxlags=2, trend=trend, **start)
    var_res = VAR(data).fit(2, trend=trend)
    assert_allclose(res.intercept, var_res.intercept, rtol=1e-8)
    assert_allclose(res.mean(), var_res.mean(), rtol=1e-8)
    assert_allclose(res.intercept_longrun(), var_res.intercept_longrun(), rtol=1e-8)
    sim = res.simulate_var(steps=50, rng=np.random.default_rng(0))
    var_sim = var_res.simulate_var(steps=50, rng=np.random.default_rng(0))
    assert_allclose(sim, var_sim, rtol=1e-8)


@pytest.mark.parametrize("trend", ["n", "c", "ct", "ctt"])
def test_svar_trend(trend):
    res, var_res = _fit_b_model(_macro_data(), maxlags=2, trend=trend)
    k_trend = {"n": 0, "c": 1, "ct": 2, "ctt": 3}[trend]
    # SVAR counts the time trend from the first observation, as VAR does, so
    # that the trend coefficients are comparable too
    assert_allclose(res.params, var_res.params, rtol=1e-10)
    # residuals near zero may differ at the rounding level of the fitted values
    resid_scale = np.max(np.abs(var_res.resid))
    assert_allclose(res.resid, var_res.resid, rtol=1e-10, atol=1e-10 * resid_scale)
    assert_allclose(res.sigma_u, var_res.sigma_u, rtol=1e-10)
    assert res.k_trend == k_trend
    assert res.trendorder == {"n": None, "c": 0, "ct": 1, "ctt": 2}[trend]
    # newton with the analytic score converges to the Cholesky factor
    assert_allclose(res.B, np.linalg.cholesky(var_res.sigma_u), rtol=1e-6)
    expected = _ma_coefs(res.coefs, 4) @ res.B
    # zero entries of the triangular Theta_0 are at rounding level
    assert_allclose(res.svar_ma_rep(4), expected, rtol=1e-10, atol=1e-15)


def _svar_ab_trend(trend):
    mdata = statsmodels.datasets.macrodata.load_pandas().data
    data = np.diff(np.log(mdata[["realgdp", "realcons", "realinv"]].values), axis=0)
    A = np.asarray([[1, 0, 0], ["E", 1, 0], ["E", "E", 1]], dtype="U")
    B = np.asarray([["E", 0, 0], [0, "E", 0], [0, 0, "E"]], dtype="U")
    start = {"A_guess": [-0.5, -5.5, 3.0], "B_guess": [0.0075, 0.005, 0.02]}
    # the ML fit may not converge, depending on the platform
    with warns_or_none(ConvergenceWarning, match="Maximum Likelihood optim"):
        res = SVAR(data, "AB", A=A, B=B).fit(maxlags=3, trend=trend, **start)
    return data, res


@pytest.mark.parametrize("trend", ["n", "c", "ct", "ctt"])
def test_trend_params_as_var(trend):
    # With "ct" and "ctt", SVAR counted the time trend from the first
    # observation after the lags, so its constant (and linear term) differed
    # from VAR's for the same data
    from statsmodels.tsa.vector_ar.var_model import VAR

    data, res = _svar_ab_trend(trend)
    var_res = VAR(data).fit(3, trend=trend)
    assert_allclose(res.params, var_res.params, rtol=1e-8)
    assert_allclose(res.endog_lagged, var_res.endog_lagged, rtol=1e-12)
    assert_allclose(res.sigma_u, var_res.sigma_u, rtol=1e-8)


@pytest.mark.parametrize("trend", ["n", "ct"])
def test_sirf_errband_mc_refits_with_trend(trend, monkeypatch):
    # The replications were fitted with trend "c" whatever the trend of the
    # results
    _, res = _svar_ab_trend(trend)
    fit = SVAR.fit
    trends = []

    def fit_recording_trend(self, **kwds):
        trends.append(kwds.get("trend", "c"))
        return fit(self, **kwds)

    monkeypatch.setattr(SVAR, "fit", fit_recording_trend)
    # the ML fits of the replications may not converge, depending on the platform
    with warns_or_none(ConvergenceWarning, match="Maximum Likelihood optim"):
        res.sirf_errband_mc(repl=3, steps=2, burn=10, rng=np.random.default_rng(0))
    assert trends == [trend] * 3


@pytest.mark.parametrize(
    "svar_type, kwargs, match",
    [
        ("A", {}, "A array not given"),
        ("AB", {"B": _DIAG}, "A array not given"),
        ("B", {}, "B array not given"),
        ("AB", {"A": _UNIT_LOWER}, "B array not given"),
    ],
)
def test_svar_type_requires_matrices(svar_type, kwargs, match):
    with pytest.raises(ValueError, match=match):
        SVAR(_macro_data(), svar_type=svar_type, **kwargs)


@pytest.mark.parametrize(
    "kwargs, match",
    [
        ({"A_guess": [0.1, 0.1]}, r"len\(A_guess\) = 2, there are 3 parameters in A"),
        ({"B_guess": np.ones(4)}, r"len\(B_guess\) = 4, there are 3 parameters in B"),
    ],
)
def test_svar_start_values_length(kwargs, match):
    model = SVAR(_macro_data(), svar_type="AB", A=_UNIT_LOWER, B=_DIAG)
    with pytest.raises(ValueError, match=match):
        model.fit(maxlags=1, **kwargs)


def test_svar_order_condition():
    # 4 free parameters, more than K (K + 1) / 2 = 3
    rng = np.random.default_rng(5517)
    y = rng.standard_normal((100, 2))
    A = np.array([[1, "E"], ["E", 1]], dtype="U")
    B = np.array([["E", 0], [0, "E"]], dtype="U")
    with pytest.raises(ValueError, match="Order condition not met"):
        SVAR(y, svar_type="AB", A=A, B=B).fit(maxlags=1)


def test_svar_rank_condition():
    # 3 free parameters, but the implied sigma_u[1, 1] is 1 for all of them,
    # so that the row of the Jacobian for it is zero
    rng = np.random.default_rng(5518)
    y = rng.standard_normal((100, 2))
    A = np.array([[1, "E"], [0, 1]], dtype="U")
    B = np.array([["E", "E"], [0, 1]], dtype="U")
    with pytest.raises(ValueError, match="Rank condition not met"):
        SVAR(y, svar_type="AB", A=A, B=B).fit(maxlags=1)


# The B models that SVAR_ident of gretl's SVAR addon does not identify, among
# the 42 with a free diagonal and up to three more free entries in B, see
# results/results_svar_identified.inp. free has a 1 for the entries that are
# estimated, in the order of _OFF_DIAGONAL
_NOT_IDENTIFIED_B = (
    "101000 010010 101010 011010 010110 101001 000101 100101 010101".split()
)
_OFF_DIAGONAL = [(1, 0), (2, 0), (0, 1), (2, 1), (0, 2), (1, 2)]


@pytest.mark.parametrize(
    "free", [f"{i:06b}" for i in range(64) if f"{i:06b}".count("1") <= 3]
)
def test_svar_identified_gretl(free):
    # With 0.1 for every start value, B was singular or the Jacobian lost
    # rank, so that identified models raised
    data = 100 * _macro_data()
    B = np.diag(["E", "E", "E"]).astype("U1")
    B[B == ""] = "0"
    for value, position in zip(free, _OFF_DIAGONAL, strict=True):
        if value == "1":
            B[position] = "E"
    model = SVAR(data, svar_type="B", B=B)
    if free in _NOT_IDENTIFIED_B:
        with pytest.raises(ValueError, match="Rank condition not met"):
            model.fit(maxlags=2)
        return
    res = model.fit(maxlags=2)
    assert model.mle_retvals["converged"]
    # the same maximum as from start values that are all different
    guess = np.linspace(1, 0.3, int(model.B_mask.sum()))
    other = model.fit(maxlags=2, B_guess=guess)
    assert_allclose(
        model.loglike(res.B[model.B_mask]),
        model.loglike(other.B[model.B_mask]),
        rtol=1e-8,
    )


def test_svar_default_start_values():
    # Start values are only changed where 0.1 for every parameter cannot be
    # used
    model = SVAR(100 * _macro_data(), svar_type="AB", A=_UNIT_LOWER, B=_DIAG)
    assert_equal(model._get_init_params(None, None), np.full(6, 0.1))
    B = np.array([["E", "E", "0"], ["E", "E", "0"], ["E", "0", "E"]])
    model = SVAR(100 * _macro_data(), svar_type="B", B=B)
    assert_equal(model._get_init_params(None, None), [1, 0.1, 0.1, 1, 0.1, 1])
    res = model.fit(maxlags=2)
    # this model reproduces sigma_u, to the tolerance of the optimizer
    assert_allclose(res.B @ res.B.T, res.sigma_u, rtol=1e-4, atol=1e-4)


def test_svar_override(capsys):
    data = _macro_data()
    res = SVAR(data, svar_type="AB", A=_UNIT_LOWER, B=_DIAG).fit(maxlags=3)
    assert capsys.readouterr().out == ""
    res_override = SVAR(data, svar_type="AB", A=_UNIT_LOWER, B=_DIAG).fit(
        maxlags=3, override=True
    )
    assert "Order/rank conditions have not been checked" in capsys.readouterr().out
    assert_allclose(res_override.A, res.A, rtol=1e-12)
    assert_allclose(res_override.B, res.B, rtol=1e-12)


def test_svar_solver_kwargs():
    # solver_kwargs reaches the optimizer: with gtol=inf, bfgs stops at the
    # starting values, while the default fit moves away from them
    start = {"A_guess": [-0.5, -5.5, 3.0], "B_guess": [0.0075, 0.005, 0.02]}
    data = _macro_data()
    model = SVAR(data, svar_type="AB", A=_UNIT_LOWER, B=_DIAG)
    res = model.fit(maxlags=3, solver_kwargs={"gtol": np.inf}, **start)
    assert_allclose(res.A[model.A_mask], start["A_guess"], rtol=1e-12)
    assert_allclose(res.B[model.B_mask], start["B_guess"], rtol=1e-12)
    model = SVAR(data, svar_type="AB", A=_UNIT_LOWER, B=_DIAG)
    # the ML fit may not converge, depending on the platform
    with warns_or_none(ConvergenceWarning, match="Maximum Likelihood optim"):
        res = model.fit(maxlags=3, **start)
    assert np.all(np.abs(res.B[model.B_mask] / start["B_guess"] - 1) > 0.01)


@pytest.mark.parametrize("key", ["start_params", "method", "maxiter", "disp"])
def test_svar_solver_kwargs_set_by_fit(key):
    model = SVAR(_macro_data(), svar_type="AB", A=_UNIT_LOWER, B=_DIAG)
    with pytest.raises(ValueError, match=f"solver_kwargs cannot contain '{key}':"):
        model.fit(maxlags=1, solver_kwargs={key: None})


@pytest.mark.parametrize(
    "solver_kwargs, match",
    [
        ([("gtol", 1e-8)], "solver_kwargs must be a dict"),
        # not an option of bfgs, rejected by the optimizer
        ({"xtol": 1e-8}, "passed to the optimizer that have no effect"),
    ],
)
def test_svar_solver_kwargs_invalid(solver_kwargs, match):
    model = SVAR(_macro_data(), svar_type="AB", A=_UNIT_LOWER, B=_DIAG)
    with pytest.raises(TypeError, match=match):
        model.fit(maxlags=1, solver_kwargs=solver_kwargs)


def test_sirf_errband_mc_cumulative():
    _, res, _ = _fit_vars_model("ab")
    # with a single replication both bands are that replication
    bands = []
    for cum in (False, True):
        # the ML fit of the replication may not converge, depending on the
        # platform
        with warns_or_none(ConvergenceWarning, match="Maximum Likelihood optim"):
            bands.append(
                res.sirf_errband_mc(
                    repl=1, steps=4, rng=np.random.default_rng(1234), cum=cum
                )
            )
    band, band_cum = bands
    assert band.lower.shape == (5, 3, 3)
    assert_allclose(band.lower, band.upper, rtol=1e-15)
    assert_allclose(band_cum.lower, np.cumsum(band.lower, axis=0), rtol=1e-12)
    assert_allclose(band_cum.upper, np.cumsum(band.upper, axis=0), rtol=1e-12)


def test_svar_process_svar_ma_rep():
    rng = np.random.default_rng(90210)
    coefs = 0.2 * rng.standard_normal((2, 3, 3))
    A = np.array([[1.0, 0, 0], [0.5, 1, 0], [-0.3, 0.2, 1]])
    B = np.diag([0.5, 1.5, 2.0])
    process = SVARProcess(coefs, np.zeros(3), np.eye(3), A, B)
    phi = _ma_coefs(coefs, 6)
    expected = phi @ np.linalg.inv(A) @ B
    # zero entries of the triangular Theta_0 are at rounding level
    assert_allclose(process.svar_ma_rep(6), expected, rtol=1e-12, atol=1e-15)
    P = [[1.0, 0.0, 0.0], [0.4, 2.0, 0.0], [0.0, -1.0, 0.5]]
    expected = phi @ np.array(P)
    assert_allclose(process.svar_ma_rep(6, P=P), expected, rtol=1e-12, atol=1e-15)
    with pytest.raises(NotImplementedError):
        process.orth_ma_rep()


def _quarterly_frame(data, index_type):
    columns = ["gdp", "cons", "inv"]
    if index_type == "datetime":
        index = pd.date_range("1959-04-01", periods=len(data), freq="QS-OCT")
    elif index_type == "period":
        index = pd.period_range("1959Q2", periods=len(data), freq="Q")
    else:
        index = pd.RangeIndex(len(data))
    return pd.DataFrame(data, index=index, columns=columns)


@pytest.mark.parametrize("form", ["list", "tuple", "datetime", "period", "range"])
def test_svar_endog_forms(form):
    data = _macro_data()
    expected, _ = _fit_b_model(data, maxlags=2)
    if form == "list":
        endog = data.tolist()
    elif form == "tuple":
        endog = tuple(tuple(row) for row in data.tolist())
    else:
        endog = _quarterly_frame(data, form)
    res, _ = _fit_b_model(endog, maxlags=2)
    # the memory layout of endog can change the rounding
    assert_allclose(res.params, expected.params, rtol=1e-10)
    assert_allclose(res.sigma_u, expected.sigma_u, rtol=1e-10)
    # newton with the analytic score converges to the optimum
    assert_allclose(res.B, expected.B, rtol=1e-6)
    if form in ("list", "tuple"):
        assert res.names == ["y1", "y2", "y3"]
        assert res.dates is None
    elif form == "range":
        assert res.names == ["gdp", "cons", "inv"]
        assert res.dates is None
    else:
        assert res.names == ["gdp", "cons", "inv"]
        assert res.dates.equals(endog.index)


def test_svar_dates_freq():
    data = _macro_data()
    dates = pd.date_range("1959-04-01", periods=len(data), freq="QS-OCT")
    expected, _ = _fit_b_model(data, maxlags=2)
    res, _ = _fit_b_model(data, maxlags=2, dates=dates, freq="QS-OCT")
    assert res.dates.equals(dates)
    assert res.model.data.freq == "QS-OCT"
    assert_allclose(res.params, expected.params, rtol=1e-10)


def test_svar_int_endog():
    rng = np.random.default_rng(80211)
    y = rng.integers(-20, 21, size=(150, 2))
    y[1:] += y[:-1] // 2
    res, _ = _fit_b_model(y, maxlags=1)
    expected, _ = _fit_b_model(y.astype(float), maxlags=1)
    assert res.params.dtype == np.float64
    assert_allclose(res.params, expected.params, rtol=1e-10)
    assert_allclose(res.sigma_u, expected.sigma_u, rtol=1e-10)
    # newton with the analytic score converges to the optimum
    assert_allclose(res.B, expected.B, rtol=1e-6)


def test_svar_missing():
    data = _macro_data()
    with_nan = data.copy()
    with_nan[5, 1] = np.nan
    res, var_res = _fit_b_model(np.delete(data, 5, axis=0), maxlags=2)
    dropped = SVAR(with_nan, svar_type="B", B=_LOWER, missing="drop")
    assert dropped.endog.shape == (len(data) - 1, 3)
    # the start of _fit_b_model
    start = 1.01 * np.linalg.cholesky(var_res.sigma_u)[dropped.B_mask]
    res_drop = dropped.fit(maxlags=2, solver="newton", B_guess=start)
    assert_allclose(res_drop.params, res.params, rtol=1e-10)
    # newton with the analytic score converges to the optimum
    assert_allclose(res_drop.B, res.B, rtol=1e-6)
    with pytest.raises(MissingDataError):
        SVAR(with_nan, svar_type="B", B=_LOWER, missing="raise")


@pytest.mark.parametrize("variant", ["lowercase", "object"])
def test_svar_mask_forms(variant):
    data = _macro_data()
    if variant == "lowercase":
        A, B = np.char.lower(_UNIT_LOWER), np.char.lower(_DIAG)
    else:
        A, B = _UNIT_LOWER.astype(object), _DIAG.astype(object)
    model = SVAR(data, svar_type="AB", A=A, B=B)
    assert_equal(model.A_mask, _UNIT_LOWER == "E")
    assert_equal(model.B_mask, _DIAG == "E")
    res = model.fit(maxlags=3)
    expected = SVAR(data, svar_type="AB", A=_UNIT_LOWER, B=_DIAG).fit(maxlags=3)
    assert_allclose(res.A, expected.A, rtol=1e-12)
    assert_allclose(res.B, expected.B, rtol=1e-12)


@pytest.mark.parametrize(
    "solver",
    [
        "newton",
        "nm",
        "bfgs",
        "lbfgs",
        "powell",
        "cg",
        "ncg",
        "minimize",
        # basinhopping draws from the global random state
        pytest.param("basinhopping", marks=pytest.mark.singleton_randomstate),
    ],
)
def test_svar_solver(solver):
    # every solver started 5% off the estimate of vars closes most of the gap
    # to the maximum of the log-likelihood
    ref = results_svar_vars.a
    model = SVAR(_macro_data(), svar_type="A", A=_LOWER)
    start = 1.05 * ref["A"][model.A_mask]
    # whether a solver reports convergence depends on the platform
    with warns_or_none(ConvergenceWarning, match="Maximum Likelihood optim"):
        res = model.fit(maxlags=3, solver=solver, A_guess=start)
    theta = res.A[model.A_mask].copy()
    gap_start = ref["loglike_hat"] - model.loglike(start)
    gap_end = ref["loglike_hat"] - model.loglike(theta)
    assert gap_start > 1.0
    assert gap_end < 0.05 * gap_start


@pytest.mark.parametrize("solver", ["nm", "ncg", "powell", "cg", "newton"])
def test_svar_solver_reaches_maximum(solver):
    # From the default start values, all these solvers stopped short of the
    # maximum of this model with small entries in B. nm and ncg reported
    # convergence there, with log-likelihoods more than 100 too low.
    ref = results_svar_vars.ab
    model = SVAR(_macro_data(), svar_type="AB", A=_UNIT_LOWER, B=_DIAG)
    # whether bfgs reports convergence depends on the platform
    with warns_or_none(ConvergenceWarning, match="Maximum Likelihood optim"):
        res = model.fit(maxlags=3, solver=solver)
    assert_allclose(res.A, ref["A"], rtol=1e-3)
    assert_allclose(np.abs(res.B), np.abs(ref["B"]), rtol=1e-3)


def test_svar_solver_invalid():
    model = SVAR(_macro_data(), svar_type="A", A=_LOWER)
    with pytest.raises(ValueError, match="method must be one of"):
        model.fit(maxlags=3, solver="gradient-descent")


def _macro_dlog():
    mdata = statsmodels.datasets.macrodata.load_pandas().data
    return np.diff(np.log(mdata[["realgdp", "realcons", "realinv"]].values), axis=0)


def _ic_order(y, maxlags, trend, ic):
    # The lag order that minimizes the criterion of Lütkepohl (2005), Section
    # 4.3, computed on the sample of the largest model
    nobs, k = y.shape
    k_trend = int(trend == "c")
    t = nobs - maxlags
    values = {}
    for p in range(1 - k_trend, maxlags + 1):
        x = [np.ones((t, 1))] if k_trend else []
        x += [y[maxlags - i : nobs - i] for i in range(1, p + 1)]
        x = np.column_stack(x)
        resid = y[maxlags:] - x @ np.linalg.lstsq(x, y[maxlags:], rcond=None)[0]
        logdet = np.linalg.slogdet(resid.T @ resid / t)[1]
        n_params = k * (k * p + k_trend)
        penalty = 2 if ic == "aic" else np.log(t)
        values[p] = logdet + penalty * n_params / t
    return min(values, key=values.get)


@pytest.mark.parametrize(
    "trend, maxlags, ic",
    [("n", 6, "aic"), ("n", 6, "bic"), ("c", 6, "aic"), ("c", None, "aic")],
)
def test_fit_ic_selects_order(trend, maxlags, ic):
    # fit(ic=...) raised an AttributeError (SVAR has no select_order)
    data = _macro_dlog()
    A = np.asarray([[1, 0, 0], ["E", 1, 0], ["E", "E", 1]], dtype="U")
    B = np.asarray([["E", 0, 0], [0, "E", 0], [0, 0, "E"]], dtype="U")
    start = {"A_guess": [-0.5, -5.5, 3.0], "B_guess": [0.0075, 0.005, 0.02]}
    model = SVAR(data, "AB", A=A, B=B)
    res = model.fit(maxlags=maxlags, ic=ic, trend=trend, **start)
    # None is 12 * (nobs / 100) ** (1 / 4) lags, 14 for these data
    expected = _ic_order(data, 14 if maxlags is None else maxlags, trend, ic)
    assert res.k_ar == expected
    direct = SVAR(data, "AB", A=A, B=B).fit(maxlags=expected, trend=trend, **start)
    assert_allclose(res.params, direct.params, rtol=1e-12)
    assert_allclose(res.A, direct.A, rtol=1e-12)
    assert_allclose(res.B, direct.B, rtol=1e-12)


def test_fit_ic_verbose_and_unknown(capsys):
    data = _macro_dlog()[:, :2]
    B = np.asarray([["E", 0], ["E", "E"]], dtype="U")
    # As for the other SVAR fits here, whether the optimizer reports
    # convergence depends on the environment
    with warns_or_none(ConvergenceWarning, match="Maximum Likelihood optim"):
        res = SVAR(data, "B", B=B).fit(maxlags=6, ic="bic", trend="n", verbose=True)
    assert res.k_ar == _ic_order(data, 6, "n", "bic")
    out = capsys.readouterr().out
    assert "Selected orders are" in out
    assert f"Using {res.k_ar} based on bic criterion" in out
    with pytest.raises(ValueError, match="sic not recognized"):
        SVAR(data, "B", B=B).fit(maxlags=6, ic="sic")


def _gdp_cons_dlog():
    mdata = statsmodels.datasets.macrodata.load_pandas().data
    return np.diff(np.log(mdata[["realgdp", "realcons"]].values), axis=0)


def _svar_gaussian_loglike(res, A, B):
    # The Gaussian log-likelihood of the residuals, scaled so that their cross
    # product is nobs * sigma_u, with the covariance A^-1 B B' A^-1' of the SVAR
    from scipy import stats

    invA_B = np.linalg.solve(A, B)
    resid = res.resid * np.sqrt(res.nobs / res.df_resid)
    return stats.multivariate_normal(cov=invA_B @ invA_B.T).logpdf(resid).sum()


def _fit_may_not_converge(model, **kwargs):
    # the ML fit may not converge, depending on the platform
    with warns_or_none(ConvergenceWarning, match="Maximum Likelihood optim"):
        return model.fit(maxlags=1, **kwargs)


# R vars 1.6.1, realgdp and realcons of macrodata, VAR(1) with a constant:
#   v <- VAR(y, p = 1, type = "const")
#   s <- SVAR(v, Bmat = matrix(c(NA, NA, NA, 0), 2, 2), estmethod = "scoring",
#             start = c(0.005, 0.004, 0.003), max.iter = 500,
#             conv.crit = 1e-12, lrtest = FALSE)
# and the log-likelihood of vars' "direct" method at B and at
# B = [[0.006, 0.003], [0.004, 0]],
#   -K obs / 2 log(2 pi) + obs / 2 log(det(A)^2) - obs / 2 log(det(B)^2)
#   - obs / 2 tr(A' B'^-1 B^-1 A sigma), sigma = crossprod(resid(v)) / df
R_NONTRI_B = np.array(
    [[0.0048113950519561872, 0.0061513028826717508], [0.0066167894394091285, 0.0]]
)
R_NONTRI_LLF = 1461.5432209010482
R_NONTRI_BFIX = np.array([[0.006, 0.003], [0.004, 0.0]])
R_NONTRI_LLF_BFIX = 918.48509778844698


@pytest.mark.parametrize(
    "B, llf_r",
    [(R_NONTRI_B, R_NONTRI_LLF), (R_NONTRI_BFIX, R_NONTRI_LLF_BFIX)],
    ids=["estimate", "fixed"],
)
def test_loglike_nontriangular_b(B, llf_r):
    # loglike used log det(B ** 2) of the elementwise square of B
    mask = np.array([["E", "E"], ["E", 0]], dtype="U")
    model = SVAR(_gdp_cons_dlog(), "B", B=mask)
    res = _fit_may_not_converge(model, B_guess=[0.005, 0.006, 0.006])
    llf = model.loglike(B[mask == "E"])
    assert_allclose(llf, llf_r, rtol=1e-12)
    assert_allclose(llf, _svar_gaussian_loglike(res, np.eye(2), B), rtol=1e-12)


def test_loglike_a_with_determinant():
    # an A-model whose A does not have a unit determinant
    mask = np.array([["E", "E"], [0, "E"]], dtype="U")
    model = SVAR(_gdp_cons_dlog(), "A", A=mask)
    res = _fit_may_not_converge(model, A_guess=[160.0, -120.0, 150.0])
    A = np.array([[150.0, -100.0], [0.0, 140.0]])
    llf = model.loglike(A[mask == "E"])
    assert_allclose(llf, _svar_gaussian_loglike(res, A, np.eye(2)), rtol=1e-12)


def test_fit_nontriangular_b():
    # The rank check rejected this identified model, and the wrong
    # log-likelihood had no maximum near the estimate
    mask = np.array([["E", "E"], ["E", 0]], dtype="U")
    model = SVAR(_gdp_cons_dlog(), "B", B=mask)
    res = _fit_may_not_converge(model, B_guess=[0.005, 0.006, 0.006])
    # Unique up to the signs of the columns, to a tolerance for where the
    # optimizer stops
    assert_allclose(np.abs(res.B), R_NONTRI_B, rtol=1e-3)
    # The model is just identified, so B B' is sigma_u at the estimate
    assert_allclose(res.B @ res.B.T, res.sigma_u, rtol=1e-3)


def test_fit_nontriangular_b_three_variables():
    # A just-identified B-model that the rank check rejected, since B[0, 1]
    # and B[1, 0] are both free
    mdata = statsmodels.datasets.macrodata.load_pandas().data
    data = np.diff(np.log(mdata[["realgdp", "realcons", "realinv"]].values), axis=0)
    mask = np.array([["E", "E", "E"], ["E", "E", 0], [0, "E", 0]], dtype="U")
    res = _fit_may_not_converge(SVAR(data, "B", B=mask))
    # to a tolerance for where the optimizer stops
    assert_allclose(res.B @ res.B.T, res.sigma_u, rtol=1e-3)


@pytest.mark.parametrize(
    "A, B, params, scale",
    [
        (
            np.array([["E", 0], [0, 1]], dtype="U"),
            np.array([["E", 0], [0, "E"]], dtype="U"),
            [1.5, 0.006, 0.004],
            [3.0, 3.0, 1.0],
        ),
        (
            np.array([["E", 0], [0, 1]], dtype="U"),
            np.array([["E", 0], ["E", 1]], dtype="U"),
            [1.5, 0.006, 0.004],
            [3.0, 3.0, 1.0],
        ),
    ],
    ids=["diagonal-b", "lower-b"],
)
def test_fit_not_identified_free_a_and_b_entry(A, B, params, scale):
    # Scaling A[0, 0] and B[0, 0] by the same factor leaves A^-1 B, and so the
    # covariance, unchanged: the model is not identified (vars rejects it:
    # "Free parameters at the same positions in Amat and Bmat"). The rank
    # check accepted it.
    model = SVAR(_gdp_cons_dlog(), "AB", A=A, B=B)
    with pytest.raises(ValueError, match="Rank condition not met"):
        model.fit(maxlags=1)
    # the log-likelihood is flat along that direction
    params = np.array(params)
    scaled = params * np.array(scale)
    assert_allclose(model.loglike(scaled), model.loglike(params), rtol=1e-12)


def _svar_ab_model():
    mdata = statsmodels.datasets.macrodata.load_pandas().data
    data = np.diff(np.log(mdata[["realgdp", "realcons", "realinv"]].values), axis=0)
    A = np.asarray([[1, 0, 0], ["E", 1, 0], ["E", "E", 1]], dtype="U")
    B = np.asarray([["E", 0, 0], [0, "E", 0], [0, 0, "E"]], dtype="U")
    return SVAR(data, svar_type="AB", A=A, B=B)


def test_results_keep_a_b_after_refit():
    # The results held the A and B arrays of the model, so a second fit
    # overwrote the estimates of the first results
    from .results import results_svar_st

    stata = results_svar_st.results_svar1_small
    model = _svar_ab_model()
    res = model.fit(maxlags=3)
    model.fit(maxlags=1)
    fresh = _svar_ab_model().fit(maxlags=3)
    assert_allclose(res.A, fresh.A, rtol=1e-12)
    assert_allclose(res.B, fresh.B, rtol=1e-12)
    assert_allclose(res.svar_ma_rep(4), fresh.svar_ma_rep(4), rtol=1e-12)
    # Stata's estimates, to a tolerance for where the optimizer stops
    assert_allclose(res.A, stata.A, rtol=1e-3)
    assert_allclose(np.abs(res.B), stata.B, rtol=1e-3)


def test_results_keep_a_b_after_loglike():
    # loglike, and so score and hessian, wrote the parameters into the A and
    # B of the model, which the results shared
    model = _svar_ab_model()
    res = model.fit(maxlags=3)
    fresh = _svar_ab_model().fit(maxlags=3)
    params = np.r_[res.A[res.A_mask], res.B[res.B_mask]]
    other = params + 0.5
    model.loglike(other)
    model.score(other)
    model.hessian(other)
    assert_allclose(res.A, fresh.A, rtol=1e-12)
    assert_allclose(res.B, fresh.B, rtol=1e-12)
    assert_allclose(res.svar_ma_rep(4), fresh.svar_ma_rep(4), rtol=1e-12)
    # The model keeps its restrictions, NaN for the estimated entries
    nan = np.nan
    assert_allclose(model.A, [[1, 0, 0], [nan, 1, 0], [nan, nan, 1]])
    assert_allclose(model.B, [[nan, 0, 0], [0, nan, 0], [0, 0, nan]])


def _svar_lower_b():
    mdata = statsmodels.datasets.macrodata.load_pandas().data
    data = np.diff(np.log(mdata[["realgdp", "realcons"]].values), axis=0)
    B = np.asarray([["E", 0], ["E", "E"]], dtype="U")
    return SVAR(data, "B", B=B)


@pytest.mark.parametrize(
    "kwargs, match",
    [
        ({"method": "gls"}, "method='gls' is ignored"),
        ({"s_method": "scoring"}, "s_method='scoring' is ignored"),
        ({"maxfun": 100}, "maxfun is ignored"),
    ],
)
def test_fit_ignored_arguments_deprecated(kwargs, match):
    # these arguments were ignored silently
    expected = _svar_lower_b().fit(maxlags=1)
    with pytest.warns(FutureWarning, match=match):
        res = _svar_lower_b().fit(maxlags=1, **kwargs)
    assert_allclose(res.params, expected.params, rtol=1e-12)
    assert_allclose(res.B, expected.B, rtol=1e-12)


@pytest.mark.parametrize(
    "kwargs",
    [{"method": "OLS"}, {"method": None}, {"s_method": "MLE"}, {"s_method": None}],
)
def test_fit_default_arguments_no_warning(kwargs):
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        _svar_lower_b().fit(maxlags=1, **kwargs)


def test_sirf_errband_mc_orth_deprecated():
    # orth was ignored silently: the bands are those of the structural
    # responses
    import warnings

    res = _svar_lower_b().fit(maxlags=1)
    kwargs = {"repl": 5, "steps": 3, "burn": 10, "signif": 0.5}
    # the ML fits of the replications may not converge, depending on the platform
    with (
        warnings.catch_warnings(),
        warns_or_none(ConvergenceWarning, match="Maximum Likelihood optim"),
    ):
        warnings.simplefilter("error", FutureWarning)
        expected = res.sirf_errband_mc(rng=np.random.default_rng(0), **kwargs)
    with (
        pytest.warns(FutureWarning, match="orth=True is ignored"),
        warns_or_none(ConvergenceWarning, match="Maximum Likelihood optim"),
    ):
        band = res.sirf_errband_mc(orth=True, rng=np.random.default_rng(0), **kwargs)
    assert_allclose(band.lower, expected.lower, rtol=1e-12)
    assert_allclose(band.upper, expected.upper, rtol=1e-12)


@pytest.mark.parametrize(
    "svar_type, A, B",
    [
        ("B", [[1, 0], ["E", 1]], [["E", 0], [0, "E"]]),
        ("B", [[1, 0], ["e", 1]], [["E", 0], ["E", "E"]]),
        ("A", [[1, 0], ["E", 1]], [["E", 0], [0, "E"]]),
    ],
)
def test_e_entries_not_estimated_raise(svar_type, A, B):
    # svar_type="B" estimated the "E" entries of A too, with the free entries
    # of B tied to one value, or raised in fit; svar_type="A" raised in fit
    mdata = statsmodels.datasets.macrodata.load_pandas().data
    data = np.diff(np.log(mdata[["realgdp", "realcons"]].values), axis=0)
    other = "A" if svar_type == "B" else "B"
    match = f'svar_type="{svar_type}" does not estimate {other}'
    with pytest.raises(ValueError, match=match):
        SVAR(data, svar_type, A=np.array(A, dtype="U"), B=np.array(B, dtype="U"))


def _svar_and_var(trend, lags=2):
    # An SVAR and the VAR of the same data, trend and lags. The structural
    # parameters do not matter for the reduced-form methods.
    from statsmodels.tsa.vector_ar.var_model import VAR

    mdata = statsmodels.datasets.macrodata.load_pandas().data
    data = np.diff(np.log(mdata[["realgdp", "realcons", "realinv"]].values), axis=0)
    A = np.asarray([[1, 0, 0], ["E", 1, 0], ["E", "E", 1]], dtype="U")
    B = np.asarray([["E", 0, 0], [0, "E", 0], [0, 0, "E"]], dtype="U")
    start = {"A_guess": [-0.5, -5.5, 3.0], "B_guess": [0.0075, 0.005, 0.02]}
    # the ML fit may not converge, depending on the platform
    with warns_or_none(ConvergenceWarning, match="Maximum Likelihood optim"):
        res = SVAR(data, "AB", A=A, B=B).fit(maxlags=lags, trend=trend, **start)
    return data, res, VAR(data).fit(lags, trend=trend)


@pytest.mark.parametrize("trend", ["n", "c", "ct", "ctt"])
def test_forecast_as_var(trend):
    # forecast and forecast_interval raised AttributeError: 'exog'. The
    # deterministic terms of SVAR and VAR give the same fitted values, so the
    # forecasts are the same, also when the SVAR counts its time trend from
    # its first estimation observation.
    data, res, var_res = _svar_and_var(trend)
    y = data[-2:]
    assert_allclose(res.forecast(y, 6), var_res.forecast(y, 6), rtol=1e-8)
    fi = res.forecast_interval(y, 6, alpha=0.1)
    var_fi = var_res.forecast_interval(y, 6, alpha=0.1)
    for actual, expected in zip(fi, var_fi, strict=True):
        assert_allclose(actual, expected, rtol=1e-8)
    with pytest.raises(ValueError, match="no exog"):
        res.forecast(y, 6, exog_future=np.ones((6, 1)))


@pytest.mark.parametrize("trend", ["c", "ct"])
def test_simulate_var_as_var(trend):
    # SVARResults had no coefs_exog, which simulate_var uses with a trend
    _, res, var_res = _svar_and_var(trend)
    sim = res.simulate_var(rng=np.random.default_rng(0))
    var_sim = var_res.simulate_var(rng=np.random.default_rng(0))
    assert_allclose(sim, var_sim, rtol=1e-8)


@pytest.mark.parametrize("orth", [False, True])
def test_irf_resim_as_var(orth):
    # irf_resim and irf_errband_mc raised AttributeError: 'exog'. They
    # simulate the reduced-form VAR and refit it, as for VAR results.
    _, res, var_res = _svar_and_var("c")
    kwargs = {"orth": orth, "repl": 4, "steps": 3, "burn": 10}
    resim = res.irf_resim(rng=np.random.default_rng(1), **kwargs)
    var_resim = var_res.irf_resim(rng=np.random.default_rng(1), **kwargs)
    assert_allclose(resim, var_resim, rtol=1e-8)
    band = res.irf_errband_mc(signif=0.5, rng=np.random.default_rng(2), **kwargs)
    var_band = var_res.irf_errband_mc(
        signif=0.5, rng=np.random.default_rng(2), **kwargs
    )
    assert_allclose(band.lower, var_band.lower, rtol=1e-8)
    assert_allclose(band.upper, var_band.upper, rtol=1e-8)


def test_svar_process_forecast_simulate():
    # SVARProcess.forecast raised AttributeError: 'exog' and simulate_var
    # AttributeError: 'k_exog_user'
    from statsmodels.tsa.vector_ar.svar_model import SVARProcess
    from statsmodels.tsa.vector_ar.var_model import VARProcess

    data, res, var_res = _svar_and_var("c")
    coefs, intercept, sigma_u = var_res.coefs, var_res.intercept, var_res.sigma_u
    proc = SVARProcess(coefs, intercept, sigma_u, res.A, res.B)
    y = data[-2:]
    assert_allclose(proc.forecast(y, 6), var_res.forecast(y, 6), rtol=1e-12)
    var_proc = VARProcess(coefs, intercept, sigma_u)
    sim = proc.simulate_var(steps=20, rng=np.random.default_rng(3))
    var_sim = var_proc.simulate_var(steps=20, rng=np.random.default_rng(3))
    assert_allclose(sim, var_sim, rtol=1e-12)
    with pytest.raises(ValueError, match="no exog"):
        proc.forecast(y, 6, exog_future=np.ones((6, 1)))


@pytest.mark.matplotlib
def test_plot_forecast_and_fevd(close_figures):
    data, res, var_res = _svar_and_var("c")
    fig = res.plot_forecast(5)
    # the forecasts, drawn from the last observation
    drawn = fig.axes[0].get_lines()[1].get_ydata()[1:]
    assert_allclose(drawn, var_res.forecast(data[-2:], 5)[:, 0], rtol=1e-8)
    fevd = res.fevd(4)
    fevd.plot()
    fevd.summary()


# R vars 1.6.1: fevd(SVAR(v, Amat, Bmat, estmethod = "scoring", max.iter = 500,
# conv.crit = 1e-12), n.ahead = 5) of v <- VAR(y, p = 3, type = "const") on the
# log differences of realgdp, realcons and realinv of macrodata, for A lower
# triangular with a unit diagonal and B diagonal (JUST) and with A[3, 1] = 0
# (OVER), the A and B estimates rounded to 12 digits, and
# fevd[[response]][horizon, shock]
R_FEVD_JUST_A = np.array(
    [
        [1.0, 0.0, 0.0],
        [-0.506802245191, 1.0, 0.0],
        [-5.53605652, 3.04117686451, 1.0],
    ]
)
R_FEVD_JUST_B = np.array(
    [
        [0.00757566759698, 0.0, 0.0],
        [0.0, 0.00512051886485, 0.0],
        [0.0, 0.0, 0.0207089479263],
    ]
)
R_FEVD_JUST = np.array(
    [
        [
            [1.0, 1.17594097322e-32, 0.0],
            [0.864889160888, 0.129252541123, 0.00585829798874],
            [0.816724712017, 0.177897582208, 0.00537770577512],
            [0.7936474816, 0.197589778021, 0.00876274037871],
            [0.777278553447, 0.208127175236, 0.0145942713165],
        ],
        [
            [0.359877149046, 0.640122850954, 0.0],
            [0.358767338668, 0.635420033705, 0.00581262762663],
            [0.348044407894, 0.645138214585, 0.00681737752096],
            [0.319913057616, 0.653608996566, 0.0264779458181],
            [0.317406580746, 0.652179640008, 0.0304137792456],
        ],
        [
            [0.577020648816, 0.152782926121, 0.270196425063],
            [0.488158202899, 0.29362185505, 0.218219942052],
            [0.478727162423, 0.314398433481, 0.206874404096],
            [0.477182154003, 0.315563991331, 0.207253854666],
            [0.466741151754, 0.324135243152, 0.209123605095],
        ],
    ]
)
R_FEVD_OVER_A = np.array(
    [
        [1.0, 0.0, 0.0],
        [-0.506802245191, 1.0, 0.0],
        [0.0, -0.889942731504, 1.0],
    ]
)
R_FEVD_OVER_B = np.array(
    [
        [0.00757566759698, 0.0, 0.0],
        [0.0, 0.00512051886485, 0.0],
        [0.0, 0.0, 0.0394306609342],
    ]
)
R_FEVD_OVER = np.array(
    [
        [
            [1.0, 0.0, 0.0],
            [0.800835596552, 0.178975667802, 0.0201887356455],
            [0.760037642555, 0.221353846074, 0.0186085113709],
            [0.719974592439, 0.250701466396, 0.0293239411651],
            [0.682243413247, 0.270730459786, 0.0470261269662],
        ],
        [
            [0.359877149046, 0.640122850954, 0.0],
            [0.336074796576, 0.643449307396, 0.020475896028],
            [0.317857471821, 0.65840481051, 0.0237377176694],
            [0.268028626645, 0.651765449917, 0.0802059234374],
            [0.261010581714, 0.648651295127, 0.0903381231584],
        ],
        [
            [0.00735540395156, 0.0130832484359, 0.979561347612],
            [0.0109051587191, 0.25801211763, 0.731082723651],
            [0.0248537417335, 0.279360121774, 0.695786136492],
            [0.0324522439126, 0.281735409786, 0.685812346301],
            [0.0367307675839, 0.300285832294, 0.662983400122],
        ],
    ]
)


@pytest.mark.parametrize("case", ["just", "over"])
def test_fevd_vars(case):
    # fevd raised a TypeError. Compared at vars' estimates of A and B; vars
    # uses the variances implied by the structural responses, which differ
    # from those of sigma_u for the over-identified model.
    from statsmodels.tsa.vector_ar.svar_model import SVARResults

    A_r, B_r, fevd_r = {
        "just": (R_FEVD_JUST_A, R_FEVD_JUST_B, R_FEVD_JUST),
        "over": (R_FEVD_OVER_A, R_FEVD_OVER_B, R_FEVD_OVER),
    }[case]
    _, res, _ = _svar_and_var("c", lags=3)
    fixed = SVARResults(
        res.endog,
        res.endog_lagged,
        res.params,
        res.sigma_u,
        res.k_ar,
        A=A_r,
        B=B_r,
        model=res.model,
        names=res.names,
    )
    fevd = fixed.fevd(5)
    # atol: the shares are in [0, 1], and vars has 1e-32 for some exact zeros
    assert_allclose(fevd.decomp, fevd_r, rtol=1e-7, atol=1e-12)


def _structural_resim(res, repl, steps, seed, burn):
    # The structural responses of SVARs with the restrictions, lags and trend
    # of res, fitted from its estimate to samples simulated from the
    # estimated VAR
    from statsmodels.tsa.vector_ar import util

    rng = np.random.default_rng(seed)
    out = []
    for _ in range(repl):
        sim = util.varsim(
            res.coefs, res.intercept, res.sigma_u, rng=rng, steps=res.nobs + burn
        )
        mod = SVAR(sim[burn:], "AB", A=res.model.A_original, B=res.model.B_original)
        with warns_or_none(ConvergenceWarning, match="Maximum Likelihood optim"):
            sres = mod.fit(
                maxlags=res.k_ar,
                trend=res.trend,
                A_guess=res.A[res.A_mask],
                B_guess=res.B[res.B_mask],
            )
        irfs = sres.svar_ma_rep(steps)
        # The impact responses are A^-1 B of the fit to the simulated sample;
        # atol for its zeros, which solve gives with rounding errors
        atol = 1e-13 * np.max(np.abs(irfs[0]))
        expected = np.linalg.solve(sres.A, sres.B)
        assert_allclose(irfs[0], expected, rtol=1e-10, atol=atol)
        out.append(irfs)
    return np.array(out)


def _eig_cov(values):
    # The eigenvalues and eigenvectors (columns) of the covariance of the
    # simulated values, and the index of the largest eigenvalue
    from scipy import linalg

    eigvals, eigvecs = linalg.eig(np.cov(values, rowvar=False), left=True, right=False)
    return eigvals.real, eigvecs.real, int(np.argmax(eigvals.real))


@pytest.mark.parametrize("trend", ["n", "c"])
@pytest.mark.parametrize("method", ["err_band_sz1", "err_band_sz2", "err_band_sz3"])
def test_err_band_sz_svar_structural(method, trend):
    # The Sims-Zha bands of the structural responses of SVAR results raised
    # AttributeError: 'exog' (or used the simulated responses of reduced-form
    # VARs). They are computed, as described in the err_band_sz* methods, from
    # simulated structural responses.
    _, res, _ = _svar_and_var(trend)
    periods, repl, signif = 3, 20, 0.2
    irf = res.irf(periods)
    sims = _structural_resim(res, repl, periods, 1, 10)
    with warns_or_none(ConvergenceWarning, match="Maximum Likelihood optim"):
        band = getattr(irf, method)(
            svar=True, repl=repl, signif=signif, rng=np.random.default_rng(1), burn=10
        )
    # The round(signif / 2 * repl)-th and round((1 - signif / 2) * repl)-th
    # smallest values: the 2nd and the 18th
    lo, hi = 1, 17
    lower = irf.svar_irfs.copy()
    upper = irf.svar_irfs.copy()
    for j in range(3):
        if method == "err_band_sz3":
            stacked = np.concatenate([sims[:, 1:, i, j] for i in range(3)], 1)
            _, w_stack, k_stack = _eig_cov(stacked)
        for i in range(3):
            c = sims[:, 1:, i, j]
            lam, w, k = _eig_cov(c)
            if method == "err_band_sz1":
                dev = stats.norm.ppf(1 - signif / 2) * np.sqrt(lam[k]) * w[:, k]
                lower[1:, i, j] += dev
                upper[1:, i, j] -= dev
                continue
            if method == "err_band_sz2":
                row = w[k]
            else:
                row = w_stack[k_stack, i * periods : (i + 1) * periods]
            g = np.sort(row * c, axis=0)
            lower[1:, i, j] += g[lo]
            upper[1:, i, j] += g[hi]
    assert_allclose(band.lower, lower, rtol=1e-10)
    assert_allclose(band.upper, upper, rtol=1e-10)


def test_err_band_sz_svar_one_convergence_warning(monkeypatch):
    # The fits of the replications that do not converge are reported in one
    # warning, which points at the caller
    _, res, _ = _svar_and_var("c")
    irf = res.irf(2)
    fit = SVAR.fit

    def fit_one_iteration(self, **kwds):
        return fit(self, maxiter=1, **kwds)

    monkeypatch.setattr(SVAR, "fit", fit_one_iteration)
    with pytest.warns(ConvergenceWarning, match="3 of 3 Monte Carlo") as record:
        irf.err_band_sz1(svar=True, repl=3, rng=np.random.default_rng(0), burn=10)
    assert len(record) == 1
    assert record[0].filename == __file__


def test_err_band_sz_svar_int_seed():
    # An int seed creates one generator for all the replications (deprecated)
    _, res, _ = _svar_and_var("c")
    irf = res.irf(2)
    with (
        pytest.warns(FutureWarning),
        warns_or_none(ConvergenceWarning, match="Maximum Likelihood optim"),
    ):
        band = irf.err_band_sz2(svar=True, repl=10, signif=0.2, rng=0, burn=10)
    # identical replications would give lower == upper
    assert not np.allclose(band.lower[1:], band.upper[1:])


@pytest.mark.parametrize("int_type", [np.int8, np.uint8, np.int64])
def test_maxlags_numpy_int_scalar(int_type):
    # A NumPy integer maxlags kept its dtype in the lag arithmetic. With 202
    # observations int8 overflowed and uint8 wrapped around (wrong A)
    mdata = statsmodels.datasets.macrodata.load_pandas().data
    levels = mdata[["realgdp", "realcons", "realinv"]].to_numpy()
    data = np.diff(np.log(levels), axis=0)
    a = np.asarray([[1, 0, 0], ["E", 1, 0], ["E", "E", 1]], dtype="U")
    expected = SVAR(data, svar_type="A", A=a).fit(maxlags=3)
    res = SVAR(data, svar_type="A", A=a).fit(maxlags=int_type(3))
    assert_equal(res.k_ar, 3)
    assert_allclose(res.A, expected.A, rtol=1e-12)
    assert_allclose(res.params, expected.params, rtol=1e-12)
    assert_allclose(res.llf, expected.llf, rtol=1e-12)


def test_results_labels():
    rng = np.random.default_rng(56312)
    index = pd.period_range("2000-01", periods=80, freq="M")
    names = ["a", "b", "c"]
    endog = pd.DataFrame(rng.normal(size=(80, 3)), index, names)
    endog = endog + 0.5 * endog.shift(1, fill_value=0)
    A = np.array([[1, 0, 0], ["E", 1, 0], ["E", "E", 1]])
    B = np.array([["E", 0, 0], [0, "E", 0], [0, 0, "E"]])
    model = SVAR(endog, svar_type="AB", A=A, B=B)
    res = model.fit(maxlags=2)
    # a later fit with other regressors does not change the earlier results
    res1 = model.fit(maxlags=1, trend="ct")
    res_np = SVAR(endog.to_numpy(), svar_type="AB", A=A, B=B).fit(maxlags=2)
    assert type(res_np) is SVARResults

    lags = ["L1.a", "L1.b", "L1.c", "L2.a", "L2.b", "L2.c"]
    regressors = ["const", *lags]
    assert list(res1.params.index) == ["const", "trend", "L1.a", "L1.b", "L1.c"]
    for attr in ("params", "bse", "stderr", "tvalues", "pvalues"):
        value_np = getattr(res_np, attr)
        assert type(value_np) is np.ndarray
        expected = pd.DataFrame(value_np, regressors, names)
        assert_frame_equal(getattr(res, attr), expected)
    for attr in ("sigma_u", "sigma_u_mle", "resid_corr", "A", "B", "A_solve",
                 "B_solve"):
        value_np = getattr(res_np, attr)
        assert type(value_np) is np.ndarray
        expected = pd.DataFrame(value_np, names, names)
        assert_frame_equal(getattr(res, attr), expected)
    for attr in ("fittedvalues", "resid"):
        value_np = getattr(res_np, attr)
        assert type(value_np) is np.ndarray
        expected = pd.DataFrame(value_np, index[2:], names)
        assert_frame_equal(getattr(res, attr), expected)
    cov = res.cov_params()
    assert_allclose(cov, res_np.cov_params(), rtol=1e-12)
    assert_index_equal(cov.index, pd.MultiIndex.from_product((regressors, names)))
    assert type(res.A_mask) is np.ndarray

    assert_allclose(res.irf(3).svar_irfs, res_np.irf(3).svar_irfs, rtol=1e-12)
    assert_allclose(res.fevd(3).decomp, res_np.fevd(3).decomp, rtol=1e-12)
    loaded = pickle.loads(pickle.dumps(res))
    assert_frame_equal(loaded.A, res.A)
    assert_frame_equal(loaded.params, res.params)
