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

from statsmodels.datasets import cpunish
from statsmodels.discrete.count_model import (
    ZeroInflatedNegativeBinomialP,
    ZeroInflatedPoisson,
)
from statsmodels.discrete.discrete_model import (
    NegativeBinomial,
    NegativeBinomialP,
    Poisson,
)
from statsmodels.tools.sm_exceptions import ConvergenceWarning
from statsmodels.tools.tools import add_constant

_REFERENCE = json.loads(
    (Path(__file__).parent / "results/results_nbp_boundary.json").read_text()
)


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


@pytest.mark.parametrize(
    "model_class, kwds, seed, llf_limit, llf_ref", POISSON_LIMIT_CASES
)
def test_fit_poisson_limit(model_class, kwds, seed, llf_limit, llf_ref):
    # The default fit optimizes over log(alpha) and stops at a small positive
    # alpha. The fits of NegativeBinomialP and ZeroInflatedNegativeBinomialP
    # stepped to a negative alpha, with a log-likelihood of nan, when they
    # optimized over alpha.
    zero_inflated = model_class is ZeroInflatedNegativeBinomialP
    endog, exog = _poisson_limit_data(seed, zero_inflated)
    if zero_inflated:
        res_limit = ZeroInflatedPoisson(endog, exog).fit(disp=0, maxiter=100)
    else:
        res_limit = Poisson(endog, exog).fit(disp=0)
    assert_allclose(res_limit.llf, llf_limit, rtol=1e-10)
    model = model_class(endog, exog, **kwds)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        res = model.fit(disp=0)

    assert res.mle_retvals["converged"]
    assert res.params[-1] > 0
    assert np.all(np.isfinite(res.bse))
    # bfgs stops when the score of the mean log-likelihood with respect to
    # log(alpha) is below gtol=1e-5, about alpha * dllf/dalpha / nobs: the
    # log-likelihood is then up to about nobs * 1e-5 = 5e-3 below the limit
    assert_allclose(res.llf, llf_limit, rtol=1e-5)
    # the limit is the supremum, up to the rounding of the reference
    assert res.llf < llf_limit + 1e-9
    if llf_ref is not None:
        assert_allclose(res.llf, llf_ref, rtol=1e-5)
    # the mean parameters differ from those of the limit by a multiple of
    # alpha, which is below 1e-3 here
    assert_allclose(res.params[:-1], res_limit.params, rtol=1e-3)


@pytest.mark.parametrize("alpha", [0.0, -0.01])
@pytest.mark.parametrize(
    "model_class, fit_kwds",
    [
        pytest.param(NegativeBinomialP, {}, id="nbp"),
        pytest.param(NegativeBinomialP, {"use_transparams": True}, id="nbp-trans"),
        pytest.param(ZeroInflatedNegativeBinomialP, {}, id="zinbp"),
    ],
)
def test_fit_log_alpha_start_alpha_not_positive(model_class, fit_kwds, alpha):
    # log(alpha) of the start_params is not defined. The fit over alpha
    # started at a log-likelihood of nan and did not converge.
    endog, exog = _poisson_limit_data(1, False)
    model = model_class(endog, exog)
    start = np.r_[np.zeros(len(model.exog_names) - 1), alpha]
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
