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

import numpy as np
from numpy.testing import assert_allclose
import pytest

from statsmodels.datasets import cpunish
from statsmodels.discrete.count_model import ZeroInflatedNegativeBinomialP
from statsmodels.discrete.discrete_model import NegativeBinomial, NegativeBinomialP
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
