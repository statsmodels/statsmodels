"""
Negative binomial models close to the Poisson limit, alpha -> 0

The cpunish cases are from the discussion of the precision of NB-P in
gh-3863. The original reporter and the EXECUTIONS - 1 correction of the
zero-inflated case are Josef Perktold's.

The reference values in results/results_nbp_boundary.json are direct
log-gamma likelihoods differentiated at 70 digits, independently of the
power series that the models use close to the Poisson limit. They were
checked with a separate computation with 400-bit MPFR numbers (R package
Rmpfr): the log-gamma likelihood, and its score and Hessian by central
differences, agree with the stored values to a relative difference below
1e-13 for alpha > 0, and for alpha = 0 with the values at alpha = 1e-25.
"""

import json
from pathlib import Path
import warnings

import numpy as np
from numpy.testing import assert_allclose
import pytest
from scipy import stats

from statsmodels.datasets import cpunish
from statsmodels.discrete.count_model import (
    ZeroInflatedGeneralizedPoisson,
    ZeroInflatedNegativeBinomialP,
    ZeroInflatedPoisson,
)
from statsmodels.discrete.discrete_model import (
    NegativeBinomial,
    NegativeBinomialP,
    Poisson,
)
from statsmodels.discrete.truncated_model import (
    HurdleCountModel,
    TruncatedLFNegativeBinomialP,
    TruncatedLFPoisson,
)
from statsmodels.stats.sandwich_covariance import cov_cluster
from statsmodels.tools.sm_exceptions import ConvergenceWarning, HessianInversionWarning
from statsmodels.tools.tools import add_constant

_REFERENCE = json.loads(
    (Path(__file__).parent / "results/results_nbp_boundary.json").read_text()
)


def _hessian_inv_limit(model, params):
    # inverse of the negative Hessian for alpha fixed at 0, with nan for alpha
    hessian = model.hessian(params)[:-1, :-1]
    return np.pad(np.linalg.inv(-hessian), (0, 1), constant_values=np.nan)


def _case_id(case):
    return f"{case['model']}-p{case['p']:g}-alpha{case['alpha']:g}"


def _input():
    data = cpunish.load_pandas()
    x = np.asarray(add_constant(data.exog / data.exog.max()))
    return np.asarray(data.endog, dtype=float), x, np.asarray(_REFERENCE["beta"])


@pytest.mark.parametrize("case", _REFERENCE["references"], ids=_case_id)
def test_cpunish_nbp_high_precision(case):
    y, x, beta = _input()
    params = np.r_[beta, case["alpha"]]
    if case["model"] == "NB-P":
        model = NegativeBinomialP(y, x, p=case["p"])
    else:
        model = ZeroInflatedNegativeBinomialP(
            y - 1, x, exog_infl=x[:, :2], p=case["p"]
        )
        params = np.r_[case["gamma"], params]
    # the largest relative differences are 6e-13, 7e-11 and 3e-9, at
    # alpha = 1e-3 where the usual formulas cancel. Score elements of the
    # observations with a zero regressor are exactly zero.
    assert_allclose(model.loglikeobs(params), case["ll"], rtol=5e-12)
    assert_allclose(model.score_obs(params), case["score_obs"], rtol=5e-10)
    assert_allclose(model.hessian(params), case["hessian"], rtol=2e-8)


NB_CASES = [
    case
    for case in _REFERENCE["references"]
    if case["model"] == "NB-P" and case["p"] in (1, 2)
]


@pytest.mark.parametrize("case", NB_CASES, ids=_case_id)
def test_cpunish_negbin_high_precision(case):
    # NegativeBinomial nb1 and nb2 have the likelihood of NB-P with p=1, 2
    y, x, beta = _input()
    loglike_method = "nb1" if case["p"] == 1 else "nb2"
    model = NegativeBinomial(y, x, loglike_method=loglike_method)
    params = np.r_[beta, case["alpha"]]
    score_obs = np.asarray(case["score_obs"])
    # tolerances as in test_cpunish_nbp_high_precision
    assert_allclose(model.loglikeobs(params), case["ll"], rtol=5e-12)
    assert_allclose(model.score_obs(params), score_obs, rtol=5e-10)
    # atol: beta is the Poisson estimate, its score sums to about zero at
    # alpha close to 0, up to rounding errors of about 1e-14
    assert_allclose(model.score(params), score_obs.sum(0), rtol=5e-10, atol=1e-12)
    assert_allclose(model.hessian(params), case["hessian"], rtol=2e-8)


@pytest.mark.parametrize("p", [1.5, 2.5])
@pytest.mark.parametrize("alpha", [0.0, 1e-3, 0.5])
def test_cpunish_nbp_hat_matrix_diag(p, alpha):
    # The generalized leverage uses the derivative of the score with respect
    # to endog, here against central differences of score_obs of models with
    # endog shifted by +-h. The power series covers all observations at
    # alpha = 0, some at 1e-3 and none at 0.5.
    y, x, beta = _input()
    params = np.r_[beta, alpha]
    model = NegativeBinomialP(y, x, p=p)
    with pytest.warns(ConvergenceWarning):
        # maxiter=0 gives results at start_params, newton steps in alpha
        res = model.fit(start_params=params, method="newton", maxiter=0, disp=0)
    hat = res.get_influence().hat_matrix_diag

    h = 1e-4
    score_up = NegativeBinomialP(y + h, x, p=p).score_obs(params)
    score_down = NegativeBinomialP(y - h, x, p=p).score_obs(params)
    dsdy = (score_up - score_down) / (2 * h)
    mu = np.exp(x @ beta)
    dmu_dparams = np.column_stack((mu[:, None] * x, np.zeros(len(y))))
    (hessian,) = (
        np.asarray(case["hessian"])
        for case in _REFERENCE["references"]
        if case["model"] == "NB-P" and case["p"] == p and case["alpha"] == alpha
    )
    hat_ref = (dmu_dparams * np.linalg.solve(-hessian, dsdy.T).T).sum(1)
    # the central differences are accurate to about 1e-9, and to 4e-7 in the
    # column of alpha, which has cancellation in the usual formulas
    assert_allclose(hat, hat_ref, rtol=1e-6)
    if alpha == 0:
        # closed form of the derivative of the score at the Poisson limit
        dsdy_limit = np.column_stack((x, (y - 0.5 - mu) / mu ** (2 - p)))
        assert_allclose(dsdy, dsdy_limit, rtol=1e-6)


def _poisson_limit_data(seed, zero_inflated):
    # Poisson counts, so that the maximum likelihood estimate of the
    # negative binomial models is at the Poisson limit, alpha -> 0
    rng = np.random.default_rng(seed)
    nobs = 500
    exog = add_constant(rng.standard_normal(nobs))
    endog = rng.poisson(np.exp(0.5 + 0.3 * exog[:, 1])).astype(float)
    if zero_inflated:
        endog[rng.uniform(size=nobs) < 0.3] = 0
    return endog, exog


def _fit_limit(endog, exog, zero_inflated, **kwds):
    # The Poisson (zero-inflated Poisson) model, the limit at alpha = 0,
    # fit with Newton's method to a tighter tolerance than the default
    if zero_inflated:
        model = ZeroInflatedPoisson(endog, exog, **kwds)
    else:
        model = Poisson(endog, exog, **kwds)
    res = model.fit(method="newton", maxiter=100, tol=1e-12, disp=0)
    assert res.mle_retvals["converged"]
    return res


# Log-likelihood of the Poisson and zero-inflated Poisson fits and of the
# negative binomial fits computed with R: glm(family=poisson),
# pscl::zeroinfl(dist="poisson"), glmmTMB with family nbinom1 and nbinom2
# (with ziformula=~1 for the zero-inflated nbinom1), pscl::zeroinfl with
# dist="negbin" (zero-inflated NB2). Their dispersion estimates are at the
# Poisson limit too (nbinom1 sigma 1.1e-8 and 4.6e-9, nbinom2 sigma 4.7e6,
# zeroinfl theta 5.7e5); there is no estimate for p=1.5.
POISSON_LIMIT_CASES = [
    pytest.param(
        NegativeBinomial,
        {"loglike_method": "nb1"},
        1,
        -800.0132857129,
        -800.0132857529,
        id="nb1",
    ),
    pytest.param(
        NegativeBinomial,
        {"loglike_method": "nb2"},
        1,
        -800.0132857129,
        -800.0132883721,
        id="nb2",
    ),
    pytest.param(
        NegativeBinomialP, {"p": 1}, 1, -800.0132857129, -800.0132857529, id="nbp1"
    ),
    pytest.param(NegativeBinomialP, {"p": 1.5}, 1, -800.0132857129, None, id="nbp1.5"),
    pytest.param(
        NegativeBinomialP, {"p": 2}, 1, -800.0132857129, -800.0132883721, id="nbp2"
    ),
    pytest.param(
        ZeroInflatedNegativeBinomialP,
        {"p": 1},
        3,
        -692.1069751502,
        -692.1069751730,
        id="zinbp1",
    ),
    pytest.param(
        ZeroInflatedNegativeBinomialP,
        {"p": 2},
        3,
        -692.1069751502,
        -692.1069921131,
        id="zinbp2",
    ),
]


# ncg is left out for zinbp1: its first step goes to a large negative alpha,
# where the evaluation of the Hessian (trigamma) takes minutes, and the fit
# does not return to the comparison with the limit
POISSON_LIMIT_METHOD_CASES = [
    pytest.param(*case.values, method, id=f"{case.id}-{method}")
    for case in POISSON_LIMIT_CASES
    for method in ["bfgs", "newton", "ncg", "nm"]
    if (case.id, method) != ("zinbp1", "ncg")
]


@pytest.mark.parametrize(
    "model_class, kwds, seed, llf_limit, llf_ref, method", POISSON_LIMIT_METHOD_CASES
)
def test_fit_poisson_limit(model_class, kwds, seed, llf_limit, llf_ref, method):
    # The score with respect to alpha is negative at the Poisson
    # (zero-inflated Poisson) estimate with alpha = 0, the maximum of the
    # log-likelihood over alpha >= 0, and every method returns that limit.
    # The fits over log(alpha) stopped at a small alpha up to 2e-3 below the
    # maximum, newton up to 2e-4 below it with a ConvergenceWarning, and ncg
    # at a negative alpha with a log-likelihood of nan.
    zero_inflated = model_class is ZeroInflatedNegativeBinomialP
    endog, exog = _poisson_limit_data(seed, zero_inflated)
    res_limit = _fit_limit(endog, exog, zero_inflated)
    assert_allclose(res_limit.llf, llf_limit, rtol=1e-10)
    model = model_class(endog, exog, **kwds)
    assert model.score(np.r_[res_limit.params, 0.0])[-1] < 0
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        res = model.fit(method=method, disp=0)
        if not zero_inflated:
            # log(alpha) is -inf, and its delta method standard error inf
            assert np.isneginf(res.lnalpha)
            assert np.isposinf(res.lnalpha_std_err)

    # the entries of the optimizer that describe its estimate are dropped
    assert res.mle_retvals == {"converged": True, "warnflag": 0}
    # alpha is exactly 0 by construction: the fit returns the estimate of the
    # limit with alpha = 0 appended
    assert res.params[-1] == 0
    # both are converged Newton fits, accurate to about 1e-15
    assert_allclose(res.params[:-1], res_limit.params, rtol=1e-10)
    assert_allclose(res.llf, llf_limit, rtol=1e-10)
    if llf_ref is not None:
        # the estimates computed with R are close to the limit
        assert_allclose(res.llf, llf_ref, rtol=1e-7)
    # the covariance is that of the other parameters, alpha is on the bound
    assert_allclose(res.cov_params(), _hessian_inv_limit(model, res.params), rtol=1e-8)
    assert np.all(np.isfinite(res.bse[:-1]))


@pytest.mark.parametrize("method", ["bfgs", "newton"])
@pytest.mark.parametrize(
    "model_class, kwds",
    [
        pytest.param(NegativeBinomial, {"loglike_method": "nb2"}, id="nb2"),
        pytest.param(NegativeBinomialP, {"p": 1.5}, id="nbp1.5"),
        pytest.param(ZeroInflatedNegativeBinomialP, {"p": 1}, id="zinbp1"),
        pytest.param(ZeroInflatedNegativeBinomialP, {"p": 2}, id="zinbp2"),
    ],
)
def test_fit_poisson_limit_exposure_start_params(model_class, kwds, method):
    # The limit is the fit of the Poisson (zero-inflated Poisson) model with
    # the same offset, exposure and exog_infl. It is computed also if
    # start_params are given.
    rng = np.random.default_rng(2)
    nobs = 500
    exog = add_constant(rng.standard_normal(nobs))
    exposure = rng.uniform(0.5, 2.0, size=nobs)
    offset = 0.2 * rng.standard_normal(nobs)
    mu = exposure * np.exp(offset + 0.5 + 0.3 * exog[:, 1])
    endog = rng.poisson(mu).astype(float)
    kwds_offset = {"exposure": exposure, "offset": offset}
    if model_class is ZeroInflatedNegativeBinomialP:
        exog_infl = add_constant(rng.standard_normal(nobs))
        inflated = rng.uniform(size=nobs) < 1 / (1 + np.exp(1 - exog_infl[:, 1]))
        endog[inflated] = 0
        kwds_offset["exog_infl"] = exog_infl
    zero_inflated = model_class is ZeroInflatedNegativeBinomialP
    res_limit = _fit_limit(endog, exog, zero_inflated, **kwds_offset)
    model = model_class(endog, exog, **kwds, **kwds_offset)
    assert model.score(np.r_[res_limit.params, 0.0])[-1] < 0

    start = np.r_[res_limit.params, 0.5]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        res_default = model.fit(method=method, disp=0)
        res_start = model.fit(start_params=start, method=method, disp=0)
    for res in [res_default, res_start]:
        assert res.mle_retvals["converged"]
        # alpha is exactly 0 by construction, the estimate of the limit with
        # alpha = 0 appended
        assert res.params[-1] == 0
        # tolerances as in test_fit_poisson_limit
        assert_allclose(res.params[:-1], res_limit.params, rtol=1e-10)
        assert_allclose(res.llf, res_limit.llf, rtol=1e-10)


LIMIT_MODEL_CASES = [
    pytest.param(NegativeBinomial, {"loglike_method": "nb1"}, id="nb1"),
    pytest.param(NegativeBinomial, {"loglike_method": "nb2"}, id="nb2"),
    pytest.param(NegativeBinomialP, {"p": 1.5}, id="nbp1.5"),
    pytest.param(ZeroInflatedNegativeBinomialP, {"p": 1}, id="zinbp1"),
    pytest.param(ZeroInflatedNegativeBinomialP, {"p": 2}, id="zinbp2"),
]


@pytest.mark.parametrize("model_class, kwds", LIMIT_MODEL_CASES)
def test_fit_poisson_limit_tie(model_class, kwds):
    # The fit returns the limit, without the warnings of the optimizer, also
    # if the log-likelihood at the estimate of the optimizer is not lower.
    # Here the fit starts at the limit with alpha = 1e-300, where the
    # log-likelihood is that of the limit to the last digit, and one
    # iteration of Nelder-Mead, which stops with a ConvergenceWarning, does
    # not change it.
    zero_inflated = model_class is ZeroInflatedNegativeBinomialP
    endog, exog = _poisson_limit_data(3 if zero_inflated else 1, zero_inflated)
    model = model_class(endog, exog, **kwds)
    res_limit = _fit_limit(endog, exog, zero_inflated)
    start = np.r_[res_limit.params, 1e-300]
    assert_allclose(model.loglike(start), res_limit.llf, rtol=1e-15)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        res = model.fit(start_params=start, method="nm", maxiter=1, disp=0)
    assert res.mle_retvals == {"converged": True, "warnflag": 0}
    # alpha is exactly 0 by construction, as in test_fit_poisson_limit
    assert res.params[-1] == 0
    # tolerance as in test_fit_poisson_limit
    assert_allclose(res.params[:-1], res_limit.params, rtol=1e-10)


@pytest.mark.parametrize("method", ["bfgs", "newton"])
@pytest.mark.parametrize("model_class, kwds", LIMIT_MODEL_CASES)
def test_fit_poisson_limit_skip_hessian(model_class, kwds, method):
    # newton has the Hessian at its own estimate, which is not used for the
    # limit
    zero_inflated = model_class is ZeroInflatedNegativeBinomialP
    endog, exog = _poisson_limit_data(3 if zero_inflated else 1, zero_inflated)
    model = model_class(endog, exog, **kwds)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        res = model.fit(method=method, skip_hessian=True, disp=0)
    # alpha is exactly 0 by construction, as in test_fit_poisson_limit
    assert res.params[-1] == 0
    assert res.normalized_cov_params is None


@pytest.mark.parametrize("method", ["bfgs", "newton"])
@pytest.mark.parametrize("model_class, kwds", LIMIT_MODEL_CASES)
def test_fit_maxiter_zero_start_params(model_class, kwds, method):
    # With maxiter=0 no optimization runs, and the fit gives the results at
    # start_params, also if the limit is the maximum, with a larger
    # log-likelihood
    zero_inflated = model_class is ZeroInflatedNegativeBinomialP
    endog, exog = _poisson_limit_data(3 if zero_inflated else 1, zero_inflated)
    model = model_class(endog, exog, **kwds)
    res_limit = _fit_limit(endog, exog, zero_inflated)
    assert model.score(np.r_[res_limit.params, 0.0])[-1] < 0
    start = np.r_[res_limit.params, 0.1]
    assert model.loglike(start) < res_limit.llf
    with pytest.warns(ConvergenceWarning):
        res = model.fit(start_params=start, method=method, maxiter=0, disp=0)
    assert not res.mle_retvals["converged"]
    # bfgs steps in log(alpha), exp(log(0.1)) is 0.1 up to rounding
    assert_allclose(res.params, start, rtol=1e-14)
    assert_allclose(res.llf, model.loglike(start), rtol=1e-14)
    hessian = model.hessian(start)
    assert_allclose(res.cov_params(), np.linalg.inv(-hessian), rtol=1e-8)


@pytest.mark.parametrize(
    "fit_kwds",
    [
        pytest.param({}, id="bfgs"),
        pytest.param({"cov_type": "HC0"}, id="bfgs-hc0"),
        pytest.param({"method": "newton"}, id="newton"),
    ],
)
@pytest.mark.parametrize("model_class, kwds", LIMIT_MODEL_CASES)
def test_fit_start_params_at_poisson_limit(model_class, kwds, fit_kwds):
    # A fit that starts at the limit, alpha = 0, as from the params of a fit
    # that returned the limit, returns the limit. The fits over log(alpha)
    # start at alpha = 0.05, they raised a ValueError (NegativeBinomialP,
    # ZeroInflatedNegativeBinomialP) or warned of log(0)
    # (NegativeBinomial). newton kept its estimate with a ConvergenceWarning.
    zero_inflated = model_class is ZeroInflatedNegativeBinomialP
    endog, exog = _poisson_limit_data(3 if zero_inflated else 1, zero_inflated)
    model = model_class(endog, exog, **kwds)
    res_limit = _fit_limit(endog, exog, zero_inflated)
    start = np.r_[res_limit.params, 0.0]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        res = model.fit(start_params=start, disp=0, **fit_kwds)
    assert res.mle_retvals == {"converged": True, "warnflag": 0}
    # alpha is exactly 0 by construction, as in test_fit_poisson_limit
    assert res.params[-1] == 0
    # tolerance as in test_fit_poisson_limit
    assert_allclose(res.params[:-1], res_limit.params, rtol=1e-10)
    hessian_inv = _hessian_inv_limit(model, res.params)
    if fit_kwds.get("cov_type") == "HC0":
        # the sandwich at the limit
        score_obs = model.score_obs(res.params)
        cov = hessian_inv.copy()
        cov[:-1, :-1] = (
            hessian_inv[:-1, :-1]
            @ score_obs[:, :-1].T
            @ score_obs[:, :-1]
            @ hessian_inv[:-1, :-1]
        )
    else:
        cov = hessian_inv
    assert_allclose(res.cov_params(), cov, rtol=1e-8)


@pytest.mark.parametrize("model_class, kwds", LIMIT_MODEL_CASES)
def test_fit_maxiter_zero_start_params_at_poisson_limit(model_class, kwds):
    # With maxiter=0 the fit over log(alpha) gives the results at
    # start_params also at alpha = 0, where log(alpha) is not finite, and
    # warns only that it did not converge
    zero_inflated = model_class is ZeroInflatedNegativeBinomialP
    endog, exog = _poisson_limit_data(3 if zero_inflated else 1, zero_inflated)
    model = model_class(endog, exog, **kwds)
    res_limit = _fit_limit(endog, exog, zero_inflated)
    start = np.r_[res_limit.params, 0.0]
    with warnings.catch_warnings():
        # pytest.warns issues the other warnings again, which then raise
        warnings.simplefilter("error")
        with pytest.warns(ConvergenceWarning):
            res = model.fit(start_params=start, maxiter=0, disp=0)
    assert not res.mle_retvals["converged"]
    # no optimization runs, the params are those of start_params
    assert_allclose(res.params, start, rtol=1e-15)
    hessian = model.hessian(start)
    assert_allclose(res.cov_params(), np.linalg.inv(-hessian), rtol=1e-8)


@pytest.mark.parametrize("model_class, kwds", LIMIT_MODEL_CASES)
def test_fit_poisson_limit_not_converged(model_class, kwds):
    # The counts of a group are all zero, so that the Poisson (zero-inflated
    # Poisson) estimate does not exist: the coefficient of the group goes to
    # -inf, and Newton's method does not converge. The score with respect to
    # alpha is negative there, but the limit is not a maximum, and the fit
    # keeps the estimate of the optimizer.
    rng = np.random.default_rng(1)
    nobs = 500
    x = rng.standard_normal(nobs)
    group = (np.arange(nobs) < 40).astype(float)
    exog = np.column_stack([np.ones(nobs), x, group])
    endog = rng.poisson(np.exp(0.5 + 0.3 * x)).astype(float)
    endog[group == 1] = 0
    zero_inflated = model_class is ZeroInflatedNegativeBinomialP
    if zero_inflated:
        model_limit = ZeroInflatedPoisson(endog, exog)
    else:
        model_limit = Poisson(endog, exog)
    res_limit = model_limit.fit(
        method="newton", maxiter=100, disp=0, warn_convergence=False
    )
    assert not res_limit.mle_retvals["converged"]
    model = model_class(endog, exog, **kwds)
    assert model.score(np.r_[res_limit.params, 0.0])[-1] < 0
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        res = model.fit(disp=0)
    # bfgs steps in log(alpha), and the limit has alpha = 0
    assert res.params[-1] > 0
    assert "fopt" in res.mle_retvals


def test_fit_singular_exog_start_params():
    # The exog has a duplicate column. With some BLAS libraries the Newton
    # fit of the Poisson model for the limit raises LinAlgError, and the fit
    # keeps the estimate of the optimizer, here the maximum, with alpha > 0,
    # of the model without the duplicate.
    endog, exog = _poisson_limit_data(2, False)
    exog = np.column_stack([exog, exog[:, 1]])
    model = NegativeBinomial(endog, exog, check_rank=False)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        # The Hessian of the model is singular too. Whether its inversion
        # fails is a borderline numerical decision that depends on the BLAS
        # library, so its warning is allowed.
        warnings.simplefilter("ignore", HessianInversionWarning)
        res = model.fit(start_params=[0, 0, 0, 0.1], disp=0)
    # the reference of nb2 in OVERDISPERSED_CASES, bfgs stops within 1e-7
    assert_allclose(res.llf, -799.2043953866, rtol=1e-7)


@pytest.mark.parametrize("model_class, kwds", LIMIT_MODEL_CASES)
def test_poisson_limit_distribution(model_class, kwds):
    # At alpha = 0 the distribution is the Poisson (zero-inflated Poisson)
    # distribution. predict(which="prob") and get_distribution gave nan.
    zero_inflated = model_class is ZeroInflatedNegativeBinomialP
    endog, exog = _poisson_limit_data(3 if zero_inflated else 1, zero_inflated)
    model = model_class(endog, exog, **kwds)
    mu = np.exp(exog @ [0.5, 0.3])
    y = np.arange(endog.max() + 1)
    if zero_inflated:
        # logit link of the inflation probability, with a constant
        params_limit = np.array([-0.8, 0.5, 0.3])
        model_limit = ZeroInflatedPoisson(endog, exog)
        prob_infl = 1 / (1 + np.exp(0.8))
        pmf = (1 - prob_infl) * stats.poisson.pmf(y, mu[:, None])
        pmf[:, 0] += prob_infl
        whiches = ["mean", "mean-main", "linear", "mean-nonzero", "prob-zero"]
        whiches += ["prob-main", "var"]
    else:
        params_limit = np.array([0.5, 0.3])
        model_limit = Poisson(endog, exog)
        pmf = stats.poisson.pmf(y, mu[:, None])
        whiches = ["mean", "linear", "var"]
    params = np.r_[params_limit, 0.0]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        prob = model.predict(params, which="prob")
        distr = model.get_distribution(params)
        pmf_distr = distr.pmf(y[:, None]).T
        predicted = {which: model.predict(params, which=which) for which in whiches}

    assert_allclose(prob, pmf, rtol=1e-13)
    assert_allclose(pmf_distr, pmf, rtol=1e-13)
    assert_allclose(prob, model_limit.predict(params_limit, which="prob"), rtol=1e-13)
    for which, value in predicted.items():
        expected = model_limit.predict(params_limit, which=which)
        assert_allclose(value, expected, rtol=1e-13)


NB_PROB_CASES = [
    pytest.param(NegativeBinomial, {"loglike_method": "nb1"}, 1, id="nb1"),
    pytest.param(NegativeBinomial, {"loglike_method": "nb2"}, 0, id="nb2"),
    pytest.param(NegativeBinomialP, {"p": 1.5}, 0.5, id="nbp1.5"),
]


@pytest.mark.parametrize("model_class, kwds, Q", NB_PROB_CASES)
@pytest.mark.parametrize("alpha", [1e-30, 1e-16, 1e-6, 0.3])
def test_predict_prob_small_alpha(model_class, kwds, Q, alpha):
    # gh-12531: for a small alpha the success probability of scipy's nbinom
    # rounds to one, and predict(which="prob") put all mass at zero.
    endog, exog = _poisson_limit_data(1, False)
    model = model_class(endog, exog, **kwds)
    params = np.array([0.5, 0.3, alpha])
    mu = np.exp(exog @ params[:2])
    y = np.arange(endog.max() + 1)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        prob = model.predict(params, which="prob")

    if alpha < 1e-12:
        # the distance to the Poisson pmf is of the order alpha
        expected = stats.poisson.pmf(y, mu[:, None])
        assert_allclose(prob, expected, rtol=1e-11)
    else:
        # scipy's nbinom is accurate here
        size = mu**Q / alpha
        expected = stats.nbinom.pmf(y, size[:, None], (size / (size + mu))[:, None])
        assert_allclose(prob, expected, rtol=1e-9)
        assert not np.allclose(prob, stats.poisson.pmf(y, mu[:, None]), rtol=1e-12)


def test_predict_prob_powell_gh12531():
    # Powell stops at alpha of about 1e-45, where the probabilities are
    # those of the Poisson distribution.
    endog = np.repeat([0, 1, 2, 3, 4], [109, 65, 22, 3, 1])
    model = NegativeBinomial(endog, np.ones(200))
    res = model.fit(method="powell", disp=0)
    expected = stats.poisson.pmf(np.arange(5), np.exp(res.params[0]))
    assert_allclose(res.predict(which="prob")[0], expected, rtol=1e-6)


@pytest.mark.parametrize("model_class, kwds", LIMIT_MODEL_CASES)
def test_llnull_poisson_limit(model_class, kwds):
    # The maximum of the null model is at the Poisson (zero-inflated Poisson)
    # limit. Its fit, Nelder-Mead and then bfgs from that estimate, gave a
    # log-likelihood of nan (NegativeBinomial) or raised a ValueError
    # (NegativeBinomialP), since the moment estimate of alpha that starts it
    # is negative. Both fits return the limit, and bfgs starts at the limit
    # that Nelder-Mead returns.
    zero_inflated = model_class is ZeroInflatedNegativeBinomialP
    if zero_inflated:
        # the null model takes the excess zeros of the mixture of Poisson
        # distributions as zero inflation
        endog, exog = _poisson_limit_data(1, False)
    else:
        # Poisson counts with a constant mean
        rng = np.random.default_rng(0)
        nobs = 500
        exog = add_constant(rng.standard_normal(nobs))
        endog = rng.poisson(np.exp(0.5), size=nobs).astype(float)
    ones = np.ones((len(endog), 1))
    res_null_limit = _fit_limit(endog, ones, zero_inflated)
    model_null = model_class(endog, ones, **kwds)
    assert model_null.score(np.r_[res_null_limit.params, 0.0])[-1] < 0
    res = model_class(endog, exog, **kwds).fit(disp=0)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        llnull = res.llnull
        res.summary()
    # both are converged Newton fits, accurate to about 1e-15
    assert_allclose(llnull, res_null_limit.llf, rtol=1e-10)


@pytest.mark.parametrize(
    "model_class, kwds, seed",
    [
        pytest.param(
            NegativeBinomial, {"loglike_method": "geometric"}, 0, id="geometric"
        ),
        pytest.param(ZeroInflatedGeneralizedPoisson, {}, 3, id="zigp"),
    ],
)
def test_fit_no_limit_warnings_kept(model_class, kwds, seed):
    # The geometric model has no alpha, and alpha = 0 is not a bound of the
    # generalized Poisson model, which allows underdispersion with alpha < 0.
    # Their fits keep the estimate and the warnings of the optimizer, here
    # after one iteration of Nelder-Mead from start_params, which have a
    # lower log-likelihood than the Poisson (zero-inflated Poisson) estimate.
    zero_inflated = model_class is ZeroInflatedGeneralizedPoisson
    endog, exog = _poisson_limit_data(seed, zero_inflated)
    res_limit = _fit_limit(endog, exog, zero_inflated)
    if zero_inflated:
        start = np.r_[res_limit.params, 0.1]
    else:
        start = res_limit.params + 0.1
    model = model_class(endog, exog, **kwds)
    assert model.loglike(start) < res_limit.llf
    with pytest.warns(ConvergenceWarning):
        res = model.fit(start_params=start, method="nm", maxiter=1, disp=0)
    assert not res.mle_retvals["converged"]
    assert "fopt" in res.mle_retvals


# Log-likelihood of the negative binomial fits of _poisson_limit_data(2, False)
# and _poisson_limit_data(0, True), which are slightly overdispersed, computed
# with R: MASS::glm.nb and glmmTMB(family=nbinom2) for NB2 (both
# -799.2043953866, alpha 0.0134), glmmTMB(family=nbinom1) for NB1 (sigma, here
# alpha, 0.0352), pscl::zeroinfl(dist="negbin") and glmmTMB(family=nbinom2,
# ziformula=~1) for the zero-inflated NB2 (both -679.8033022114, alpha 0.0052).
OVERDISPERSED_CASES = [
    pytest.param(
        NegativeBinomial, {"loglike_method": "nb1"}, -799.1253516525, id="nb1"
    ),
    pytest.param(
        NegativeBinomial, {"loglike_method": "nb2"}, -799.2043953866, id="nb2"
    ),
    pytest.param(NegativeBinomialP, {"p": 1}, -799.1253516525, id="nbp1"),
    pytest.param(NegativeBinomialP, {"p": 2}, -799.2043953866, id="nbp2"),
    pytest.param(
        ZeroInflatedNegativeBinomialP, {"p": 2}, -679.8033022114, id="zinbp2"
    ),
]


@pytest.mark.parametrize("method", ["bfgs", "newton", "ncg"])
@pytest.mark.parametrize("model_class, kwds, llf_ref", OVERDISPERSED_CASES)
def test_fit_overdispersed_not_at_limit(model_class, kwds, llf_ref, method):
    # The score with respect to alpha is positive at the limit, so that the
    # maximum is at alpha > 0, and the fit is that of the optimizer
    zero_inflated = model_class is ZeroInflatedNegativeBinomialP
    endog, exog = _poisson_limit_data(0 if zero_inflated else 2, zero_inflated)
    res_limit = _fit_limit(endog, exog, zero_inflated)
    model = model_class(endog, exog, **kwds)
    assert model.score(np.r_[res_limit.params, 0.0])[-1] > 0
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        res = model.fit(method=method, disp=0)

    assert res.mle_retvals["converged"]
    assert res.params[-1] > 0
    assert res.llf > res_limit.llf
    # bfgs stops when the score of the mean log-likelihood is below
    # gtol=1e-5, here up to 6e-9 relative to the log-likelihood below the
    # maximum. newton and ncg agree with the references to 1e-14.
    assert_allclose(res.llf, llf_ref, rtol=1e-7 if method == "bfgs" else 1e-11)


@pytest.mark.parametrize("model_class, kwds, llf_ref", OVERDISPERSED_CASES)
def test_fit_overdispersed_start_params_at_poisson_limit(model_class, kwds, llf_ref):
    # The fit over log(alpha) from start_params with alpha = 0 starts at
    # alpha = 0.05 and reaches the maximum at alpha > 0
    zero_inflated = model_class is ZeroInflatedNegativeBinomialP
    endog, exog = _poisson_limit_data(0 if zero_inflated else 2, zero_inflated)
    res_limit = _fit_limit(endog, exog, zero_inflated)
    model = model_class(endog, exog, **kwds)
    start = np.r_[res_limit.params, 0.0]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        res_default = model.fit(disp=0)
        res = model.fit(start_params=start, disp=0)

    assert res.mle_retvals["converged"]
    assert res.params[-1] > 0
    # bfgs stops up to 6e-9 relative to the log-likelihood below the
    # maximum, as in test_fit_overdispersed_not_at_limit
    assert_allclose(res.llf, res_default.llf, rtol=1e-7)
    assert_allclose(res.llf, llf_ref, rtol=1e-7)


@pytest.mark.parametrize(
    "model_class, kwds",
    [pytest.param(*case.values[:2], id=case.id) for case in OVERDISPERSED_CASES],
)
def test_fit_overdispersed_warnings_kept(model_class, kwds):
    # The limit is not the maximum, and the estimate of the optimizer is kept
    # with its warning, also if its log-likelihood is lower than at the
    # limit, here after one iteration of Nelder-Mead
    zero_inflated = model_class is ZeroInflatedNegativeBinomialP
    endog, exog = _poisson_limit_data(0 if zero_inflated else 2, zero_inflated)
    res_limit = _fit_limit(endog, exog, zero_inflated)
    model = model_class(endog, exog, **kwds)
    assert model.score(np.r_[res_limit.params, 0.0])[-1] > 0
    start = np.r_[res_limit.params, 0.5]
    with pytest.warns(ConvergenceWarning):
        # the Hessian is not negative definite at the estimate
        res = model.fit(
            start_params=start, method="nm", maxiter=1, skip_hessian=True, disp=0
        )
    assert not res.mle_retvals["converged"]
    # one iteration does not reach the log-likelihood of the limit, which
    # would be returned without the check of the score
    assert res.llf < res_limit.llf
    assert res.params[-1] > 0


@pytest.mark.parametrize(
    "model_class, fit_kwds",
    [
        pytest.param(NegativeBinomialP, {}, id="nbp"),
        pytest.param(NegativeBinomialP, {"use_transparams": True}, id="nbp-trans"),
        pytest.param(ZeroInflatedNegativeBinomialP, {}, id="zinbp"),
    ],
)
def test_fit_log_alpha_start_alpha_negative(model_class, fit_kwds):
    # log(alpha) of the start_params is not defined. The fit over alpha
    # started at a log-likelihood of nan and did not converge. Alpha = 0 is
    # tested in test_fit_start_params_at_poisson_limit.
    endog, exog = _poisson_limit_data(1, False)
    model = model_class(endog, exog)
    start = np.r_[np.zeros(len(model.exog_names) - 1), -0.01]
    with pytest.raises(ValueError, match="alpha, the last element of start"):
        model.fit(start_params=start, disp=0, **fit_kwds)
    # the model is not left with the log(alpha) parameterization
    params = np.r_[np.zeros(len(model.exog_names) - 1), 0.5]
    model_new = model_class(endog, exog)
    assert_allclose(model.loglike(params), model_new.loglike(params), rtol=1e-14)


@pytest.mark.parametrize(
    "model_class, p, fit_kwds",
    [
        pytest.param(NegativeBinomialP, 1.5, {"method": "newton"}, id="nbp-newton"),
        pytest.param(NegativeBinomialP, 1.5, {"method": "ncg"}, id="nbp-ncg"),
        pytest.param(
            NegativeBinomialP,
            1.5,
            {"method": "newton", "use_transparams": True},
            id="nbp-newton-trans",
        ),
        pytest.param(
            ZeroInflatedNegativeBinomialP, 2, {"method": "newton"}, id="zinbp-newton"
        ),
    ],
)
def test_fit_alpha_start_at_poisson_limit(model_class, p, fit_kwds):
    # newton and ncg optimize over alpha, so that they can start at alpha 0,
    # at the Poisson estimate
    zero_inflated = model_class is ZeroInflatedNegativeBinomialP
    endog, exog = _poisson_limit_data(2, zero_inflated)
    if zero_inflated:
        res_limit = ZeroInflatedPoisson(endog, exog).fit(disp=0, maxiter=100)
    else:
        res_limit = Poisson(endog, exog).fit(disp=0)
    model = model_class(endog, exog, p=p)
    start = np.r_[res_limit.params, 0.0]
    assert_allclose(model.loglike(start), res_limit.llf, rtol=1e-12)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        if fit_kwds.get("use_transparams"):
            with pytest.warns(RuntimeWarning, match="use_transparams"):
                res = model.fit(start_params=start, disp=0, **fit_kwds)
        else:
            res = model.fit(start_params=start, disp=0, **fit_kwds)
    assert_allclose(res.mle_settings["start_params"], start, rtol=1e-14)
    assert res.mle_retvals["converged"]
    # the counts are slightly overdispersed, the estimate of alpha is about
    # 2e-2 (2e-4 with zero inflation)
    assert res.params[-1] > 0
    assert res.llf > res_limit.llf


@pytest.mark.parametrize("penalty", [0.5, 10])
@pytest.mark.parametrize("seed", [0, 2])
@pytest.mark.parametrize(
    "model_class, kwds",
    [
        (NegativeBinomial, {"loglike_method": "nb1"}),
        (NegativeBinomial, {"loglike_method": "nb2"}),
        (NegativeBinomialP, {"p": 1}),
        (NegativeBinomialP, {"p": 2}),
        (ZeroInflatedNegativeBinomialP, {"p": 1}),
        (ZeroInflatedNegativeBinomialP, {"p": 2}),
    ],
)
def test_fit_regularized_poisson_limit(model_class, kwds, seed, penalty):
    # The optimizer stepped to alpha < 0, where the log-likelihood is nan. The
    # zero-inflated model then took minutes to evaluate the Hessian there.
    rng = np.random.default_rng(seed)
    exog = np.column_stack([np.ones(400), rng.normal(size=400)])
    endog = rng.poisson(np.exp(0.6 + 0.3 * exog[:, 1]))
    zero_inflated = model_class is ZeroInflatedNegativeBinomialP
    limit_class = ZeroInflatedPoisson if zero_inflated else Poisson
    limit = limit_class(endog, exog).fit_regularized(alpha=penalty, disp=0)
    model = model_class(endog, exog, **kwds)
    assert model.score(np.r_[limit.params, 0.0])[-1] < 0
    with warnings.catch_warnings():
        # the score at the bound is not a failure of the optimizer
        warnings.simplefilter("error")
        res = model.fit_regularized(alpha=penalty, disp=0)
    assert res.mle_retvals["converged"]
    assert res.params[-1] == 0
    assert_allclose(res.params[:-1], limit.params, rtol=1e-3)
    assert_allclose(res.llf, limit.llf, rtol=1e-6)
    # alpha is not part of the covariance if it is on the bound
    assert np.isnan(res.bse[-1])
    assert_allclose(res.bse[:-1], limit.bse, rtol=1e-3)


@pytest.mark.parametrize("p", [1, 2])
@pytest.mark.parametrize("seed", [0, 6, 9])
def test_truncated_fit_regularized_start(seed, p):
    # The estimate of alpha is 0 in the model without truncation, which gives
    # the start values, and positive in the truncated model
    rng = np.random.default_rng(seed)
    exog = np.column_stack([np.ones(600), rng.normal(size=600)])
    mean = np.exp(0.6 + 0.3 * exog[:, 1]) * rng.gamma(8, 1 / 8, size=600)
    endog = rng.poisson(mean)
    endog, exog = endog[endog > 0], exog[endog > 0]
    main = NegativeBinomialP(endog, exog, p=p).fit_regularized(alpha=0.5, disp=0)
    assert main.params[-1] == 0
    model = TruncatedLFNegativeBinomialP(endog, exog, p=p)
    res = model.fit_regularized(alpha=0.5, disp=0)
    start_params = np.r_[main.params[:-1], 0.5]
    expected = model.fit_regularized(start_params=start_params, alpha=0.5, disp=0)
    assert expected.params[-1] > 0.01
    assert_allclose(res.params, expected.params, rtol=1e-2)
    assert_allclose(res.llf, expected.llf, rtol=1e-6)


def _hurdle_data(seed, shape):
    rng = np.random.default_rng(seed)
    exog = np.column_stack([np.ones(600), rng.normal(size=600)])
    mean = np.exp(0.6 + 0.3 * exog[:, 1])
    if shape is not None:
        mean *= rng.gamma(shape, 1 / shape, size=600)
    return rng.poisson(mean), exog


@pytest.mark.parametrize("seed", [0, 1, 5])
def test_truncated_fit_regularized_poisson_limit(seed):
    # The numerical Hessian used alpha < 0 and the fit raised a LinAlgError
    endog, exog = _hurdle_data(seed, None)
    endog, exog = endog[endog > 0], exog[endog > 0]
    limit = TruncatedLFPoisson(endog, exog).fit_regularized(alpha=0.5, disp=0)
    model = TruncatedLFNegativeBinomialP(endog, exog)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        res = model.fit_regularized(alpha=0.5, disp=0)
    assert res.params[-1] == 0
    assert_allclose(res.params[:-1], limit.params, rtol=1e-3)
    assert_allclose(res.bse[:-1], limit.bse, rtol=1e-3)


@pytest.mark.parametrize("dist", ["poisson", "negbin"])
@pytest.mark.parametrize("seed, shape", [(0, 3), (1, 8), (1, None)])
def test_hurdle_fit_regularized_poisson_limit(seed, shape, dist):
    # The estimate of alpha is 0 in the zero model. The fit raised a
    # LinAlgError.
    endog, exog = _hurdle_data(seed, shape)
    kwds = {"alpha": 0.5, "disp": 0}
    limit = HurdleCountModel(endog, exog, dist=dist).fit_regularized(**kwds)
    model = HurdleCountModel(endog, exog, dist=dist, zerodist="negbin")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        res = model.fit_regularized(**kwds)
    assert all(res.mle_retvals["converged"])
    assert res.params[2] == 0
    assert np.isnan(res.bse[2])
    keep = np.arange(len(res.params)) != 2
    assert_allclose(res.params[keep], limit.params, rtol=1e-3, atol=1e-6)
    assert_allclose(res.bse[keep], limit.bse, rtol=1e-3)
    assert_allclose(res.llf, limit.llf, rtol=1e-6)


@pytest.mark.parametrize("p", [1, 2])
@pytest.mark.parametrize("alpha", [1e-17, 1e-14, 1e-11])
def test_truncated_loglike_poisson_limit(alpha, p):
    # The probability of a truncated count was 1 or inaccurate, so that the
    # log-likelihood was inf and the optimizer stopped before the maximum
    endog, exog = _hurdle_data(1, None)
    endog, exog = endog[endog > 0], exog[endog > 0]
    params = np.array([0.6, 0.3])
    expected = TruncatedLFPoisson(endog, exog).loglike(params)
    model = TruncatedLFNegativeBinomialP(endog, exog, p=p)
    assert_allclose(model.loglike(np.r_[params, alpha]), expected, rtol=1e-11)


@pytest.mark.parametrize("method", ["bfgs", "newton", "nm"])
@pytest.mark.parametrize("p", [1, 2])
@pytest.mark.parametrize("seed", [0, 1, 5])
def test_truncated_fit_poisson_limit(seed, p, method):
    # The estimate of alpha is 0. The fit stepped to a negative alpha, where
    # the log-likelihood is nan.
    endog, exog = _hurdle_data(seed, None)
    limit = TruncatedLFPoisson(endog, exog).fit(method="newton", disp=0)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        res = TruncatedLFNegativeBinomialP(endog, exog, p=p).fit(method=method, disp=0)
    assert res.mle_retvals["converged"]
    assert res.params[-1] == 0
    assert np.isnan(res.bse[-1])
    assert_allclose(res.params[:-1], limit.params, rtol=1e-6)
    assert_allclose(res.bse[:-1], limit.bse, rtol=1e-4)
    assert_allclose(res.llf, limit.llf, rtol=1e-10)
    # inference on the other parameters does not depend on the nan
    assert_allclose(res.t_test("x1 = 0").tvalue, limit.t_test("x1 = 0").tvalue, rtol=1e-4)


@pytest.mark.parametrize("dist", ["poisson", "negbin"])
@pytest.mark.parametrize("seed, shape", [(0, 8), (1, 8), (1, None)])
def test_hurdle_fit_poisson_limit(seed, shape, dist):
    # The estimate of alpha is 0 in the zero model
    endog, exog = _hurdle_data(seed, shape)
    kwds = {"maxiter": 200, "disp": 0}
    limit = HurdleCountModel(endog, exog, dist=dist).fit(**kwds)
    model = HurdleCountModel(endog, exog, dist=dist, zerodist="negbin")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        res = model.fit(**kwds)
    assert all(res.mle_retvals["converged"])
    assert res.params[2] == 0
    assert np.isnan(res.bse[2])
    keep = np.arange(len(res.params)) != 2
    assert_allclose(res.params[keep], limit.params, rtol=1e-4)
    assert_allclose(res.bse[keep], limit.bse, rtol=1e-3)
    assert_allclose(res.llf, limit.llf, rtol=1e-9)


@pytest.mark.parametrize("p", [1, 2])
@pytest.mark.parametrize("seed", range(4))
def test_truncated_fit_overdispersed(seed, p):
    # an interior maximum, the covariance includes alpha
    endog, exog = _hurdle_data(seed, 1)
    model = TruncatedLFNegativeBinomialP(endog, exog, p=p)
    res = model.fit(maxiter=300, disp=0)
    assert res.mle_retvals["converged"]
    assert res.params[-1] > 0.1
    assert_allclose(model.score(res.params), 0, atol=1e-2)
    assert np.isfinite(res.bse).all()
    newton = model.fit(start_params=res.params, method="newton", disp=0)
    assert_allclose(res.params, newton.params, rtol=1e-3, atol=1e-5)
    assert_allclose(res.bse, newton.bse, rtol=1e-3)


def test_truncated_fit_start_params_alpha():
    endog, exog = _hurdle_data(1, None)
    model = TruncatedLFNegativeBinomialP(endog, exog)
    limit = TruncatedLFPoisson(endog, exog).fit(method="newton", disp=0)
    # maxiter=0 gives the results at start_params, also at the bound
    start_params = np.r_[limit.params, 0]
    res = model.fit(start_params=start_params, maxiter=0, disp=0, warn_convergence=False)
    assert_allclose(res.params, start_params, rtol=1e-14)
    assert_allclose(res.bse[:-1], limit.bse, rtol=1e-4)
    assert np.isfinite(model.hessian(start_params)).all()
    with pytest.raises(ValueError, match="must not be negative"):
        model.fit(start_params=np.r_[limit.params, -0.1], disp=0)


PREDICT_LIMIT_CASES = [
    pytest.param(
        TruncatedLFNegativeBinomialP,
        TruncatedLFPoisson,
        {},
        ["mean", "mean-main", "linear", "var", "prob"],
        id="truncated",
    )
] + [
    pytest.param(
        HurdleCountModel,
        HurdleCountModel,
        {"dist": dist, "zerodist": zerodist},
        ["mean", "mean-main", "linear", "var", "prob", "prob-zero", "prob-main",
         "prob-trunc", "mean-nonzero"],
        id=f"hurdle-{dist}-{zerodist}",
    )
    for dist, zerodist in [
        ("negbin", "negbin"), ("negbin", "poisson"), ("poisson", "negbin")
    ]
]


@pytest.mark.parametrize("regularized", [False, True])
@pytest.mark.parametrize("model_class, poisson_class, kwds, which", PREDICT_LIMIT_CASES)
def test_truncated_get_prediction_poisson_limit(
    model_class, poisson_class, kwds, which, regularized
):
    # At alpha = 0 the predictions and their standard errors were nan
    rng = np.random.default_rng(1)
    exog = np.column_stack([np.ones(600), rng.normal(size=600)])
    endog = rng.poisson(np.exp(0.6 + 0.3 * exog[:, 1]))
    if model_class is TruncatedLFNegativeBinomialP:
        endog, exog = endog[endog > 0], exog[endog > 0]
    model, model_poisson = model_class(endog, exog, **kwds), poisson_class(endog, exog)
    if regularized:
        res = model.fit_regularized(alpha=0.5, disp=0)
        res_poisson = model_poisson.fit_regularized(alpha=0.5, disp=0)
    else:
        res = model.fit(disp=0, maxiter=300)
        res_poisson = model_poisson.fit(disp=0, maxiter=300)
    assert_allclose(res.params[res.model._alpha_index()], 0, atol=0)

    for stat in which:
        for average in (False, True):
            kwds_pred = {"which": stat, "average": average}
            pred = res.get_prediction(exog[:3], **kwds_pred)
            expected = res_poisson.get_prediction(exog[:3], **kwds_pred)
            assert_allclose(pred.predicted, expected.predicted, rtol=1e-4, atol=1e-10)
            assert_allclose(pred.se, expected.se, rtol=1e-3, atol=1e-10)


def test_truncated_get_prediction_poisson_limit_robust():
    # The numerical derivative with respect to alpha at 0 is not accurate. It
    # made the standard errors up to 1000 times too large
    rng = np.random.default_rng(1)
    exog = np.column_stack([np.ones(600), rng.normal(size=600)])
    endog = rng.poisson(np.exp(0.6 + 0.3 * exog[:, 1]))
    endog, exog = endog[endog > 0], exog[endog > 0]
    res = TruncatedLFNegativeBinomialP(endog, exog).fit(disp=0, cov_type="HC0")
    res_poisson = TruncatedLFPoisson(endog, exog).fit(disp=0, cov_type="HC0")
    assert res.params[-1] == 0
    for which in ("mean", "var", "prob"):
        kwds = {"y_values": [1, 2, 3]} if which == "prob" else {}
        se = res.get_prediction(exog[:3], which=which, **kwds).se
        expected = res_poisson.get_prediction(exog[:3], which=which, **kwds).se
        assert_allclose(se, expected, rtol=1e-3)


def _truncated_limit_data():
    # underdispersed counts, the estimate of alpha is 0
    rng = np.random.default_rng(1)
    exog = np.column_stack([np.ones(600), rng.normal(size=600)])
    endog = rng.binomial(6, np.minimum(np.exp(0.6 + 0.3 * exog[:, 1]) / 6, 0.95))
    return endog[endog > 0], exog[endog > 0]


@pytest.mark.parametrize(
    "cov_type, cov_kwds",
    [
        ("HC0", {}),
        ("HAC", {"maxlags": 3}),
        ("cluster", {"groups": "unit"}),
        ("cluster", {"groups": "both"}),
        ("hac-panel", {"groups": "unit", "maxlags": 2}),
        ("hac-groupsum", {"time": "time", "maxlags": 2}),
    ],
    ids=["HC0", "HAC", "cluster", "cluster-2way", "hac-panel", "hac-groupsum"],
)
def test_truncated_robust_cov_poisson_limit(cov_type, cov_kwds):
    # The sandwich counted alpha as free, although its score is not 0 on the
    # bound, and the standard errors could be several times too large
    endog, exog = _truncated_limit_data()
    index = np.arange(len(endog))
    labels = {"unit": index // 20, "time": index % 20}
    labels["both"] = np.column_stack([labels["unit"], labels["time"]])
    cov_kwds = {
        key: labels[value] if isinstance(value, str) else value
        for key, value in cov_kwds.items()
    }
    cov_kwds["use_correction"] = False
    if cov_type == "HC0":
        cov_kwds = {}
    res, res_poisson = (
        model_class(endog, exog).fit(
            disp=0, maxiter=300, cov_type=cov_type, cov_kwds=dict(cov_kwds)
        )
        for model_class in (TruncatedLFNegativeBinomialP, TruncatedLFPoisson)
    )
    assert res.params[-1] == 0
    assert_allclose(res.cov_params()[:-1, :-1], res_poisson.cov_params(), rtol=1e-4)
    assert np.isnan(res.cov_params()[-1]).all()
    assert np.isnan(res.cov_params()[:, -1]).all()

    # alpha does not affect the tests of the other parameters
    tt = res.t_test(np.eye(3)[:2])
    assert_allclose(tt.sd, res_poisson.bse, rtol=1e-4)
    wald = res.wald_test(np.eye(3)[:2])
    expected = res_poisson.wald_test(np.eye(2))
    assert_allclose(wald.statistic, expected.statistic, rtol=1e-4)


def test_truncated_cov_cluster_function_poisson_limit():
    # the functions keep the shape of the covariance
    endog, exog = _truncated_limit_data()
    groups = np.arange(len(endog)) % 40
    res = TruncatedLFNegativeBinomialP(endog, exog).fit(disp=0, maxiter=300)
    res_poisson = TruncatedLFPoisson(endog, exog).fit(disp=0, maxiter=300)
    cov = cov_cluster(res, groups, use_correction=False)
    assert cov.shape == (3, 3)
    expected = cov_cluster(res_poisson, groups, use_correction=False)
    assert_allclose(cov[:-1, :-1], expected, rtol=1e-4)
    assert np.isnan(cov[-1]).all()


def test_truncated_robust_cov_overdispersed():
    # alpha > 0 is a free parameter
    rng = np.random.default_rng(0)
    exog = np.column_stack([np.ones(600), rng.normal(size=600)])
    mean = np.exp(0.6 + 0.3 * exog[:, 1])
    endog = rng.poisson(mean * rng.gamma(1, 1, size=600))
    endog, exog = endog[endog > 0], exog[endog > 0]
    res = TruncatedLFNegativeBinomialP(endog, exog).fit(
        disp=0, maxiter=300, cov_type="HC0"
    )
    assert res.params[-1] > 0.1
    score_obs = res.model.score_obs(res.params)
    hessian_inv = np.linalg.inv(res.model.hessian(res.params))
    expected = hessian_inv @ score_obs.T @ score_obs @ hessian_inv
    assert_allclose(res.cov_params(), expected, rtol=1e-8)


UNDERDISPERSED_CASES = [
    pytest.param(NegativeBinomial, {"loglike_method": "nb1"}, id="nb1"),
    pytest.param(NegativeBinomial, {"loglike_method": "nb2"}, id="nb2"),
    pytest.param(NegativeBinomialP, {"p": 1.5}, id="nbp1.5"),
    pytest.param(ZeroInflatedNegativeBinomialP, {"p": 1}, id="zinbp1"),
    pytest.param(ZeroInflatedNegativeBinomialP, {"p": 2}, id="zinbp2"),
]


def _fit_underdispersed(model_class, kwds, **fit_kwds):
    # the Hessian at alpha = 0 is not negative definite for these counts
    rng = np.random.default_rng(0)
    exog = add_constant(rng.standard_normal(600))
    endog = rng.binomial(4, np.minimum(np.exp(0.8 + 0.4 * exog[:, 1]) / 4, 0.95))
    limit_class = Poisson
    if model_class is ZeroInflatedNegativeBinomialP:
        endog[rng.uniform(size=600) < 0.3] = 0
        limit_class = ZeroInflatedPoisson
    fit_kwds = {"disp": 0, "method": "bfgs", "maxiter": 1000, **fit_kwds}
    res = model_class(endog, exog, **kwds).fit(**fit_kwds)
    limit = limit_class(endog, exog).fit(**fit_kwds)
    assert res.params[-1] == 0
    return res, limit


@pytest.mark.parametrize(
    "cov_type, cov_kwds",
    [
        ("nonrobust", None),
        ("HC0", None),
        ("cluster", {"groups": np.arange(600) // 10, "use_correction": False}),
        ("HAC", {"maxlags": 3}),
    ],
    ids=["nonrobust", "HC0", "cluster", "HAC"],
)
@pytest.mark.parametrize("model_class, kwds", UNDERDISPERSED_CASES)
def test_cov_params_poisson_limit(model_class, kwds, cov_type, cov_kwds):
    # The default covariance was nan and the robust ones counted alpha as free
    with warnings.catch_warnings():
        warnings.simplefilter("error", HessianInversionWarning)
        res, limit = _fit_underdispersed(
            model_class, kwds, cov_type=cov_type, cov_kwds=cov_kwds
        )
    k_params = len(res.params)
    assert_allclose(res.cov_params()[:-1, :-1], limit.cov_params(), rtol=5e-3)
    assert_allclose(res.bse[:-1], limit.bse, rtol=2e-3)
    assert np.isnan(res.cov_params()[-1]).all()
    assert np.isnan(res.cov_params()[:, -1]).all()
    wald = res.wald_test(np.eye(k_params)[:-1], scalar=True)
    expected = limit.wald_test(np.eye(k_params - 1), scalar=True)
    assert_allclose(wald.statistic, expected.statistic, rtol=5e-3)


@pytest.mark.parametrize("model_class, kwds", UNDERDISPERSED_CASES)
def test_get_prediction_untruncated_poisson_limit(model_class, kwds):
    res, limit = _fit_underdispersed(model_class, kwds)
    exog = res.model.exog[:3]
    if model_class is ZeroInflatedNegativeBinomialP:
        exog = exog[:, : res.model.k_exog]
    for which, average in [("mean", False), ("mean", True), ("prob", False)]:
        kwds_pred = {"which": which, "average": average}
        if model_class is ZeroInflatedNegativeBinomialP:
            kwds_pred["exog_infl"] = np.ones((3, 1))
        pred = res.get_prediction(exog, **kwds_pred)
        expected = limit.get_prediction(exog, **kwds_pred)
        assert_allclose(pred.predicted, expected.predicted, rtol=1e-4, atol=1e-8)
        assert_allclose(pred.se, expected.se, rtol=5e-3, atol=1e-8)


@pytest.mark.parametrize("at", ["overall", "mean"])
@pytest.mark.parametrize("model_class, kwds", UNDERDISPERSED_CASES[:3])
def test_get_margeff_poisson_limit(model_class, kwds, at):
    # the marginal effects on the mean do not depend on alpha
    res, limit = _fit_underdispersed(model_class, kwds)
    marg, expected = res.get_margeff(at=at), limit.get_margeff(at=at)
    assert_allclose(marg.margeff, expected.margeff, rtol=1e-4)
    assert_allclose(marg.margeff_se, expected.margeff_se, rtol=1e-3)


def _overdispersed_data():
    # negative binomial (NB-2) counts with alpha = 1.5
    rng = np.random.default_rng(20270101)
    nobs = 1000
    exog = add_constant(rng.uniform(size=nobs))
    mean = np.exp(0.5 + exog[:, 1])
    alpha = 1.5
    endog = rng.negative_binomial(1 / alpha, 1 / (1 + alpha * mean)).astype(float)
    return endog, exog


@pytest.mark.parametrize(
    "model_class",
    [NegativeBinomialP, ZeroInflatedNegativeBinomialP, TruncatedLFNegativeBinomialP],
)
def test_mle_settings_start_params_alpha(model_class):
    # The fit optimizes over log(alpha). The stored start_params hold alpha,
    # as the start_params of fit, so that they can be used again.
    endog, exog = _overdispersed_data()
    model = model_class(endog, exog)
    res = model.fit(maxiter=200, disp=0)
    start = np.full(len(res.params), 0.1)
    start[-1] = 1.2
    res_start = model.fit(start_params=start, maxiter=200, disp=0)
    assert_allclose(res_start.mle_settings["start_params"], start, rtol=1e-12)

    stored = res.mle_settings["start_params"]
    assert stored[-1] > 0
    res_again = model.fit(start_params=stored, maxiter=200, disp=0)
    assert_allclose(res_again.mle_settings["start_params"], stored, rtol=1e-12)
    assert_allclose(res_again.params, res.params, rtol=1e-4)


@pytest.mark.parametrize("part", ["results_zero", "results_count"])
def test_mle_settings_start_params_alpha_hurdle(part):
    endog, exog = _overdispersed_data()
    model = HurdleCountModel(endog, exog, dist="negbin", zerodist="negbin")
    res = getattr(model.fit(maxiter=200, disp=0), part)
    stored = res.mle_settings["start_params"]
    assert stored[-1] > 0
    res_again = res.model.fit(start_params=stored, maxiter=200, disp=0)
    assert_allclose(res_again.mle_settings["start_params"], stored, rtol=1e-12)
