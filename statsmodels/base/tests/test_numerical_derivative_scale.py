"""
Numerical derivatives of log-likelihoods with regressors with large values

The default step sizes did not depend on the units of the data, so that the
standard errors of the models that use numerical derivatives were wrong.
"""

import numpy as np
from numpy.testing import assert_allclose
import pytest
from scipy import special

from statsmodels.base.model import GenericLikelihoodModel
from statsmodels.discrete.conditional_models import (
    ConditionalLogit,
    ConditionalMNLogit,
    ConditionalPoisson,
)
from statsmodels.discrete.count_model import (
    ZeroInflatedGeneralizedPoisson,
    ZeroInflatedPoisson,
)
from statsmodels.discrete.discrete_model import Logit, Poisson
from statsmodels.discrete.truncated_model import (
    HurdleCountModel,
    TruncatedLFNegativeBinomialP,
    TruncatedLFPoisson,
)
from statsmodels.genmod.bayes_mixed_glm import BinomialBayesMixedGLM
from statsmodels.miscmodels.count import PoissonGMLE
from statsmodels.tools.numdiff import approx_fprime
from statsmodels.tools.sm_exceptions import HessianInversionWarning

# fit with maxiter=0 gives the results at start_params
pytestmark = pytest.mark.filterwarnings("ignore:Maximum Likelihood optimization failed")

NOBS = 500
rng = np.random.default_rng(20261231)
X1 = rng.uniform(0.5, 4.0, NOBS)
X2 = rng.standard_normal(NOBS)
LINPRED = -0.3 + 0.5 * X1 - 0.3 * X2
Y_BINARY = (rng.uniform(size=NOBS) < special.expit(LINPRED - 0.8)).astype(float)
Y_COUNT = rng.negative_binomial(2, 2 / (2 + np.exp(LINPRED))).astype(float)
Y_ORDERED = np.digitize(LINPRED + rng.logistic(size=NOBS), [0, 1.5])
GROUPS = np.repeat(np.arange(NOBS // 5), 5)


def _exog(unit, constant=True):
    x = [X1 * unit, X2]
    if constant:
        x = [np.ones(NOBS), *x]
    return np.column_stack(x)


def _bse(hess):
    # scale to a unit diagonal, the units of the parameters differ
    d = np.sqrt(np.abs(np.diag(hess)))
    return np.sqrt(np.diag(np.linalg.inv(-hess / np.outer(d, d)))) / d


class ReversedLogit(GenericLikelihoodModel):
    # the parameters are not in the order of the columns of exog
    def loglikeobs(self, params):
        q = 2 * self.endog - 1
        return -np.logaddexp(0, -q * (self.exog @ params[::-1]))


def test_generic_model_without_column_of_each_parameter():
    exog = _exog(1e7)
    res_logit = Logit(Y_BINARY, exog).fit(disp=False)
    params = res_logit.params[::-1]
    model = ReversedLogit(Y_BINARY, exog)
    bse = res_logit.bse[::-1]
    assert_allclose(_bse(model.hessian(params)), bse, rtol=1e-4)
    cov = np.linalg.inv(-model.hessian(params))
    score_obs = model.score_obs(params)
    cov_hc0 = cov @ (score_obs.T @ score_obs) @ cov
    res_hc0 = Logit(Y_BINARY, exog).fit(cov_type="HC0", disp=False)
    assert_allclose(np.sqrt(np.diag(cov_hc0)), res_hc0.bse[::-1], rtol=1e-3)
    # the score is 0 at the maximum
    assert_allclose(model.score(params) * bse, 0, atol=1e-5)
    score = model.score(params + bse)
    assert_allclose(score, res_logit.model.score((params + bse)[::-1])[::-1], rtol=1e-5)


def test_generic_model_exp_link_large_values():
    # the default steps overflow in the exp of the log-likelihood
    exog = _exog(1e9)
    params = Poisson(Y_COUNT, _exog(1)).fit(disp=False).params / [1, 1e9, 1]
    res = Poisson(Y_COUNT, exog).fit(start_params=params, maxiter=0, disp=False)
    hess = PoissonGMLE(Y_COUNT, exog).hessian(params)
    assert_allclose(_bse(hess), res.bse, rtol=1e-4)


@pytest.mark.parametrize(
    "model_class, endog, kwargs, idx",
    [
        (ConditionalLogit, Y_BINARY, {}, [0]),
        (ConditionalPoisson, Y_COUNT, {}, [0]),
        (ConditionalMNLogit, Y_ORDERED, {"start_params": np.zeros(4)}, [0, 1]),
    ],
    ids=["logit", "poisson", "mnlogit"],
)
def test_conditional_model(model_class, endog, kwargs, idx):
    unit = 1e9
    model = model_class(endog, _exog(1, False), groups=GROUPS)
    params = np.ravel(model.fit(disp=False, **kwargs).params, order="F")
    d = np.ones(len(params))
    d[idx] = unit
    large = model_class(endog, _exog(unit, False), groups=GROUPS)
    assert_allclose(
        _bse(large.hessian(params / d)) * d, _bse(model.hessian(params)), rtol=1e-4
    )


def _count_model(name, unit):
    exog = _exog(unit)
    if name == "zero inflation, probit":
        return ZeroInflatedPoisson(Y_COUNT, _exog(1), exog, inflation="probit")
    if name == "zero inflated generalized poisson":
        return ZeroInflatedGeneralizedPoisson(Y_COUNT, exog)
    if name == "truncated poisson":
        return TruncatedLFPoisson(Y_COUNT + 1, exog)
    if name == "truncated negative binomial":
        return TruncatedLFNegativeBinomialP(Y_COUNT + 1, exog)
    return HurdleCountModel(Y_COUNT, exog)


@pytest.mark.parametrize(
    "name, params, idx",
    [
        ("zero inflation, probit", [-1, 0.1, 0.1, -0.3, 0.5, -0.3], [1]),
        ("zero inflated generalized poisson", [-2, -0.3, 0.5, -0.3, 0.4], [2]),
        ("truncated poisson", [0.2, 0.4, -0.25], [1]),
        ("truncated negative binomial", [0.1, 0.4, -0.25, 0.3], [1]),
        ("hurdle", [-0.3, 0.5, -0.4, -0.3, 0.5, -0.3], [1, 4]),
    ],
)
def test_count_model(name, params, idx):
    # derivatives at the same parameters, the coefficients of the large
    # column are divided by its unit
    unit = 1e7
    params = np.array(params, dtype=float)
    d = np.ones(len(params))
    d[idx] = unit
    model, large = _count_model(name, 1), _count_model(name, unit)
    assert_allclose(large.loglike(params / d), model.loglike(params))
    assert_allclose(
        large.hessian(params / d) / np.outer(d, d), model.hessian(params), rtol=1e-3
    )
    assert_allclose(large.score(params / d) / d, model.score(params), rtol=1e-4)


@pytest.mark.filterwarnings("ignore:Laplace fitting did not converge")
@pytest.mark.filterwarnings("ignore:invalid value encountered in sqrt")
def test_bayes_mixed_glm():
    # fit_map uses the numerical derivative of the gradient at the mode
    unit = 1e9
    exog_vc = (GROUPS[:, None] == np.arange(NOBS // 5)).astype(float)
    ident = np.zeros(NOBS // 5, dtype=int)
    model = BinomialBayesMixedGLM(Y_BINARY, _exog(unit), exog_vc, ident)
    res = model.fit_map(rng=12345)
    step = 1e-5 / np.r_[1, unit, np.ones(len(res.params) - 2)]
    hess = approx_fprime(
        res.params, model.logposterior_grad, epsilon=step, centered=True
    )
    # only the fixed effects, the variance component is at its boundary
    assert_allclose(res.fe_sd, _bse(hess)[:3], rtol=1e-4)


def test_bfgs_analytic_hessian_large_values():
    # the eigenvalues of the Hessian were not accurate if the units of the
    # regressors differ by orders of magnitude
    model = Logit(Y_BINARY, _exog(1e8))
    res_newton = model.fit(disp=False)
    res = model.fit(
        start_params=res_newton.params, method="bfgs", maxiter=0, disp=False
    )
    assert_allclose(res.bse, res_newton.bse, rtol=1e-6)


def test_bfgs_column_of_zeros():
    exog = np.column_stack((_exog(1e6), np.zeros(NOBS)))
    with pytest.warns(HessianInversionWarning):
        Logit(Y_BINARY, exog).fit(method="bfgs", maxiter=100, disp=False)
