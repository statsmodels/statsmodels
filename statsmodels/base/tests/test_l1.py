"""
Tests of the L1-penalized fit of the discrete models with slsqp

The solutions are checked against the optimality conditions of the
penalized problem: the score of a nonzero parameter equals its penalty
weight times its sign, and the score of a zero parameter is not larger than
its penalty weight.
"""

from contextlib import nullcontext

import numpy as np
from numpy.testing import assert_allclose
import pytest

from statsmodels.base.l1_solvers_common import do_trim_params
from statsmodels.discrete.count_model import ZeroInflatedPoisson
from statsmodels.discrete.discrete_model import (
    GeneralizedPoisson,
    Logit,
    NegativeBinomial,
    NegativeBinomialP,
    Probit,
)
from statsmodels.discrete.truncated_model import HurdleCountModel, TruncatedLFPoisson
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


@pytest.mark.parametrize("model_class", [Logit, Probit])
def test_l1_slsqp_callback(logit_model, model_class):
    # GH-12153: the callback should see the coefficients, not the auxiliary
    # variables used to represent their absolute values in SLSQP.
    model = model_class(logit_model.endog, logit_model.exog)
    history = []
    kwds = {"alpha": ALPHA, "disp": False, "trim_mode": "off"}
    expected = model.fit_regularized(**kwds)
    res = model.fit_regularized(callback=history.append, **kwds)

    assert len(history) == res.mle_retvals["iterations"] > 0
    assert all(params.shape == res.params.shape for params in history)
    assert_allclose(history[-1], res.params, rtol=1e-12)
    assert_allclose(res.params, expected.params, rtol=1e-12)


@pytest.mark.parametrize(
    "model_class",
    [
        GeneralizedPoisson,
        NegativeBinomial,
        NegativeBinomialP,
        ZeroInflatedPoisson,
        TruncatedLFPoisson,
        HurdleCountModel,
    ],
)
def test_l1_callback_skips_preliminary_fits(model_class):
    # Fits used only to obtain starting values may have fewer coefficients.
    rng = np.random.default_rng(12153)
    x = np.column_stack([np.ones(300), rng.standard_normal(300)])
    y = rng.negative_binomial(2, 2 / (2 + np.exp(x @ [0.5, 0.3])))
    history = []
    res = model_class(y, x).fit_regularized(
        alpha=0.1, disp=False, callback=history.append
    )
    assert len(history) == res.mle_retvals["iterations"] > 0
    assert all(params.shape == res.params.shape for params in history)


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
    # the first line of the header was overwritten by the second
    lines = qc[0].splitlines()
    header = lines.index("------ verbose QC printout -----------------")
    assert lines[header + 1] == "------ Recall the problem was rescaled by 1 / nobs ---"
    assert "|passed    |alpha     |fprime    |param     |" in qc[0]
    # one row for each parameter
    rows = [r for r in qc[0].splitlines() if r.startswith(("|True", "|False"))]
    assert len(rows) == len(ALPHA)


@pytest.mark.parametrize(
    "params, expected",
    [
        # close to the minimum, [0.9, 0.0]
        ([0.9, 1e-6], [0.9, 0.0]),
        # the unpenalized optimum, where the score of both params is 0
        ([1.0, 0.05], None),
    ],
    ids=["minimum", "stopped-early"],
)
def test_do_trim_params_auto(params, expected):
    # The objective is ((params - [1, 0.05]) ** 2).sum() / 2
    params = np.array(params)
    if expected is None:
        ctx = pytest.warns(ConvergenceWarning, match="are not a minimum")
    else:
        ctx = nullcontext()
    with ctx:
        res, trimmed = do_trim_params(
            params.copy(),
            k_params=2,
            alpha=np.full(2, 0.1),
            score=lambda x: x - np.array([1.0, 0.05]),
            passed=True,
            trim_mode="auto",
            size_trim_tol=1e-4,
            auto_trim_tol=0.01,
        )
    assert_allclose(res, params if expected is None else expected, rtol=0)
    assert_allclose(trimmed, [False, expected is not None])


def test_l1_slsqp_no_trim_if_stopped_early(logit_model):
    # With a small alpha slsqp stops at the unpenalized optimum, where all
    # scores are 0. All params were set to 0 without a warning.
    params = logit_model.fit(disp=0, tol=1e-12).params
    with pytest.warns(ConvergenceWarning, match="are not a minimum"):
        res = logit_model.fit_regularized(start_params=params, alpha=1e-4, disp=0)
    assert_allclose(res.params, params, rtol=1e-4)
    assert not res.mle_retvals["trimmed"].any()
