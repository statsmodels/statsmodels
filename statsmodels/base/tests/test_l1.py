"""
Tests of the L1-penalized fit of the discrete models with slsqp

The solutions are checked against the optimality conditions of the
penalized problem: the score of a nonzero parameter equals its penalty
weight times its sign, and the score of a zero parameter is not larger than
its penalty weight.
"""

import numpy as np
from numpy.testing import assert_allclose
import pytest

from statsmodels.discrete.discrete_model import Logit
from statsmodels.tools.sm_exceptions import ConvergenceWarning

ALPHA = np.array([0.0, 5.0, 5.0, 30.0])


@pytest.fixture(scope="module")
def logit_model():
    rng = np.random.default_rng(97531)
    nobs = 300
    exog = np.column_stack([np.ones(nobs), rng.standard_normal((nobs, 3))])
    # the last variable has no effect
    linpred = exog @ [0.3, 1.0, -0.5, 0.0]
    endog = (linpred + rng.logistic(size=nobs) > 0).astype(float)
    return Logit(endog, exog)


def _check_optimality(model, params, alpha):
    score = model.score(params)
    nonzero = params != 0
    # slsqp stops at an accuracy of acc=1e-10 of the objective divided by
    # nobs, the score differs from its optimal value by up to 2e-4
    assert_allclose(
        score[nonzero], alpha[nonzero] * np.sign(params[nonzero]), rtol=0, atol=2e-3
    )
    assert np.all(np.abs(score[~nonzero]) <= alpha[~nonzero])


def test_l1_slsqp_optimality(logit_model):
    res = logit_model.fit_regularized(alpha=ALPHA, disp=0)
    params = res.params
    assert params[3] == 0
    assert np.all(params[:3] != 0)
    _check_optimality(logit_model, params, ALPHA)
    assert res.mle_retvals["converged"]
    assert_allclose(res.mle_retvals["trimmed"], [False, False, False, True])


@pytest.mark.parametrize("disp, retall", [(1, False), (1, True), (0, True)])
def test_l1_slsqp_disp(logit_model, capsys, disp, retall):
    res = logit_model.fit_regularized(alpha=ALPHA, disp=disp, retall=retall)
    out = capsys.readouterr().out
    assert "Optimization terminated successfully" in out
    # with retall, slsqp prints the iterations, also without disp
    assert ("NIT" in out) is retall
    _check_optimality(logit_model, res.params, ALPHA)


def test_l1_qc_verbose(logit_model):
    # too few iterations fail the check of the optimality conditions
    with pytest.warns(ConvergenceWarning) as record:
        logit_model.fit_regularized(
            alpha=ALPHA, disp=0, maxiter=2, qc_verbose=True, trim_mode="off"
        )
    messages = [str(r.message) for r in record]
    qc = [m for m in messages if "QC check did not pass" in m]
    assert len(qc) == 1
    assert "|passed    |alpha     |fprime    |param     |" in qc[0]
    # one row for each parameter
    rows = [r for r in qc[0].splitlines() if r.startswith(("|True", "|False"))]
    assert len(rows) == len(ALPHA)
