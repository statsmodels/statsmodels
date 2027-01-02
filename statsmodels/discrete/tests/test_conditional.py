from itertools import combinations, permutations

import numpy as np
from numpy.testing import assert_allclose
import pandas as pd
import pytest
from scipy import stats
from scipy.special import gammaln, logsumexp, softmax

from statsmodels.discrete.conditional_models import (
    ConditionalLogit,
    ConditionalMNLogit,
    ConditionalPoisson,
)
from statsmodels.discrete.discrete_model import Logit
from statsmodels.genmod import families
from statsmodels.genmod.generalized_linear_model import GLM
from statsmodels.iolib.summary import Summary
from statsmodels.tools.numdiff import approx_fprime
from statsmodels.tools.sm_exceptions import ModelWarning

from .results.results_r import load_results_r


@pytest.fixture(params=[ConditionalLogit, ConditionalPoisson, ConditionalMNLogit])
def conditional_model(request):
    rng = np.random.default_rng(8849)
    groups = np.repeat(np.arange(20), 3)
    endog = np.tile([0, 1, 2], 20)
    if request.param is ConditionalLogit:
        endog = (endog == 1).astype(int)
    exog = rng.normal(size=(len(endog), 2))
    return request.param(endog, exog, groups=groups)


def _conditional_start_params(model):
    k_params = model.exog.shape[1]
    if isinstance(model, ConditionalMNLogit):
        k_params *= model.k_cat - 1
    return np.zeros(k_params)


@pytest.mark.parametrize("method", ["bfgs", "nm"])
def test_conditional_fit_callback_retall(conditional_model, method):
    start_params = _conditional_start_params(conditional_model)
    iterates = []

    def callback(params):
        iterates.append(params.copy())

    result = conditional_model.fit(
        start_params=start_params,
        method=method,
        maxiter=1000,
        callback=callback,
        retall=True,
    )

    assert iterates
    assert_allclose(iterates[-1], np.asarray(result.params).ravel())
    assert result.mle_retvals["converged"]
    assert_allclose(result.mle_retvals["allvecs"][0], start_params)
    assert_allclose(result.mle_retvals["allvecs"][-1], iterates[-1])
    assert result.mle_settings["callback"] is callback
    assert result.mle_settings["retall"] is True


@pytest.mark.parametrize("method", ["bfgs", "lbfgs"])
def test_conditional_fit_optimizer_kwargs(conditional_model, method):
    start_params = _conditional_start_params(conditional_model) + 0.2
    if method == "bfgs":
        # A loose tolerance accepts the starting values without an iteration.
        fit_kwargs = {"gtol": 1e3}
        expected = start_params
    else:
        # Fix every coefficient at zero using the optimizer's box constraints.
        fit_kwargs = {"bounds": [(0, 0)] * len(start_params)}
        expected = np.zeros_like(start_params)

    result = conditional_model.fit(
        start_params=start_params, method=method, **fit_kwargs
    )

    assert_allclose(np.asarray(result.params).ravel(), expected, atol=1e-12)
    for key, value in fit_kwargs.items():
        assert result.mle_settings[key] == value


def test_conditional_fit_fargs(conditional_model, monkeypatch):
    start_params = _conditional_start_params(conditional_model)
    reference = conditional_model.fit(start_params=start_params, skip_hessian=True)
    loglike = conditional_model.loglike
    score = conditional_model.score

    # Translating the objective translates its maximizer by the same amount.
    # The required argument ensures fargs reaches both likelihood and score.
    def shifted_loglike(params, shift):
        return loglike(params - shift)

    def shifted_score(params, shift):
        return score(params - shift)

    monkeypatch.setattr(conditional_model, "loglike", shifted_loglike)
    monkeypatch.setattr(conditional_model, "score", shifted_score)
    shift = 0.25
    result = conditional_model.fit(
        start_params=start_params + shift, fargs=(shift,), skip_hessian=True
    )

    assert_allclose(result.params, reference.params + shift, atol=1e-10)
    assert result.mle_settings["fargs"] == (shift,)
    assert result.normalized_cov_params is None


def test_conditional_fit_warn_convergence(conditional_model, recwarn):
    result = conditional_model.fit(
        start_params=_conditional_start_params(conditional_model),
        maxiter=0,
        warn_convergence=False,
    )

    assert not recwarn.list
    assert not result.mle_retvals["converged"]


def test_conditional_fit_settings(conditional_model, capsys):
    start_params = _conditional_start_params(conditional_model)
    result = conditional_model.fit(
        start_params=start_params, method="bfgs", maxiter=50, disp=True
    )

    assert result.mle_settings["optimizer"] == "bfgs"
    assert result.mle_settings["maxiter"] == 50
    assert_allclose(result.mle_settings["start_params"], start_params)
    assert result.mle_retvals["converged"]
    assert "Optimization terminated successfully" in capsys.readouterr().out


@pytest.mark.parametrize(
    "fit_kwargs",
    [
        {"cov_type": "HC0"},
        {"cov_type": "cluster", "cov_kwds": {"groups": np.repeat(np.arange(20), 3)}},
    ],
)
def test_conditional_fit_robust_cov_type(conditional_model, fit_kwargs):
    start_params = _conditional_start_params(conditional_model)
    msg = "is not available for conditional models"
    with pytest.raises(NotImplementedError, match=msg):
        conditional_model.fit(start_params=start_params, **fit_kwargs)

    # nonrobust is the only covariance type, passing it is allowed
    result = conditional_model.fit(start_params=start_params, cov_type="nonrobust")
    assert result.bse.shape == result.params.shape


@pytest.mark.parametrize("use_t", [None, False, True])
@pytest.mark.parametrize("model_class", [ConditionalLogit, ConditionalPoisson])
def test_conditional_fit_use_t(model_class, use_t):
    # The results use the normal distribution. use_t=True does not change
    # this, and is deprecated because it was ignored.
    import warnings

    from scipy.stats import norm

    rng = np.random.default_rng(8849)
    groups = np.repeat(np.arange(20), 3)
    endog = np.tile([0, 1, 2], 20)
    if model_class is ConditionalLogit:
        endog = (endog == 1).astype(int)
    exog = rng.normal(size=(len(endog), 2))
    model = model_class(endog, exog, groups=groups)

    if use_t:
        with pytest.warns(FutureWarning, match="use_t=True"):
            result = model.fit(use_t=use_t)
    else:
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            result = model.fit(use_t=use_t)

    assert not result.use_t
    z_values = result.params / result.bse
    assert_allclose(result.tvalues, z_values)
    assert_allclose(result.pvalues, 2 * norm.sf(np.abs(z_values)), rtol=1e-10)


@pytest.mark.parametrize("method", ["loglike", "score"])
@pytest.mark.parametrize("n_events", [1, 2, -1])
@pytest.mark.parametrize("use_offset", [False, True])
def test_logit_large_group(method, n_events, use_offset):
    nobs = 1500
    n_success = n_events if n_events > 0 else nobs - 1
    exog = np.linspace(-1, 1, nobs)[:, None]
    endog = np.zeros(nobs)
    endog[:n_success] = 1
    params = np.array([0.2])
    offset = np.linspace(-0.3, 0.3, nobs) if use_offset else np.zeros(nobs)
    model = ConditionalLogit(endog, exog, groups=np.zeros(nobs), offset=offset)

    # The one-success, two-success and one-failure cases have closed forms.
    # For two successes, sum_{i<j} w_i*w_j = ((sum w)**2 - sum w**2) / 2.
    linear = exog @ params + offset
    weights = np.exp(linear)
    if n_success == 1:
        denom = weights.sum()
        mean_sum = weights @ exog / denom
    elif n_success == 2:
        denom = (weights.sum() ** 2 - (weights**2).sum()) / 2
        mean_sum = (weights.sum() * (weights @ exog) - weights**2 @ exog) / denom
    else:
        inv_weights = 1 / weights
        denom = np.exp(linear.sum()) * inv_weights.sum()
        mean_sum = exog.sum(axis=0) - inv_weights @ exog / inv_weights.sum()
    if method == "loglike":
        expected = endog @ linear - np.log(denom)
    else:
        expected = endog @ exog - mean_sum
    assert_allclose(getattr(model, method)(params), expected, rtol=1e-12)


@pytest.mark.parametrize("shift", [0.0, 300.0, -300.0])
@pytest.mark.parametrize("beta", [0.0, 0.27])
def test_logit_balanced_group_log_space(beta, shift):
    # Compress the reference sum by the number of successes in the +1 block.
    # Each count j represents C(1000, j)**2 equally weighted subsets.
    block_size = 1000
    exog = np.repeat([-1.0, 1.0], block_size)[:, None]
    endog = np.zeros(2 * block_size)
    endog[:400] = 1
    endog[block_size : block_size + 600] = 1
    offset = 0.125 * exog[:, 0] + shift
    model = ConditionalLogit(endog, exog, groups=np.zeros(len(endog)), offset=offset)

    counts = np.arange(block_size + 1)
    log_comb = (
        gammaln(block_size + 1)
        - gammaln(counts + 1)
        - gammaln(block_size - counts + 1)
    )
    subset_sum = 2 * counts - block_size
    log_weights = 2 * log_comb + (beta + 0.125) * subset_sum
    log_total = logsumexp(log_weights)
    observed_sum = float((endog @ exog)[0])
    expected = observed_sum * (beta + 0.125) - log_total
    expected_score = observed_sum - np.exp(log_weights - log_total) @ subset_sum

    assert_allclose(model.loglike(np.array([beta])), expected, rtol=1e-12)
    assert_allclose(model.score(np.array([beta])), [expected_score], atol=1e-9)


@pytest.mark.parametrize("offset", [0.0, 300.0, -1000.0])
def test_logit_large_balanced_group(offset):
    # PR10530 requests the balanced group whose raw normalizer overflows.
    nobs = 2000
    n1 = nobs // 2
    exog = np.linspace(-1, 1, nobs)[:, None]
    endog = np.r_[np.zeros(n1), np.ones(n1)]
    model = ConditionalLogit(
        endog, exog, groups=np.zeros(nobs), offset=np.full(nobs, offset)
    )
    expected_ll = -(gammaln(nobs + 1) - 2 * gammaln(n1 + 1))
    expected_score = endog @ exog - n1 * exog.mean(axis=0)
    assert_allclose(model.loglike([0.0]), expected_ll, rtol=1e-13)
    assert_allclose(model.score([0.0]), expected_score, rtol=1e-12)


def _logit_groups_data(seed, n_groups, size):
    # groups with a random intercept and about half events
    rng = np.random.default_rng(seed)
    nobs = n_groups * size
    groups = np.repeat(np.arange(n_groups), size)
    exog = rng.standard_normal((nobs, 2))
    linear = exog @ np.array([0.5, -0.3]) + rng.standard_normal(n_groups)[groups]
    endog = (rng.uniform(size=nobs) < 1 / (1 + np.exp(-linear))).astype(float)
    return endog, exog, groups


def test_logit_exact_reference_groups_of_100():
    # 20 groups of 100 observations with 13 to 95 events. Reference values
    # from R 4.6.2, survival::clogit(y ~ x1 + x2 + strata(g), method="exact",
    # control=coxph.control(iter.max=20, eps=1e-12)), which converges in 4
    # iterations. It does not converge for groups of 1000.
    endog, exog, groups = _logit_groups_data(1, 20, 100)
    model = ConditionalLogit(endog, exog, groups=groups)
    params = np.array([0.497559654548, -0.246766262858])
    bse = np.array([0.053172854555, 0.050904212287])
    llf = -1100.759262062838
    assert_allclose(model.loglike(params), llf, rtol=1e-12)
    # atol: the score is zero at the estimate, the reference params are
    # rounded to 1e-12 and the Hessian is about 350
    assert_allclose(model.score(params), [0, 0], atol=1e-8)
    # the Hessian of the model is numerical
    cov = np.linalg.inv(-model.hessian(params))
    assert_allclose(np.sqrt(np.diag(cov)), bse, rtol=1e-6)

    res = model.fit(disp=0)
    # bfgs stops with a relative error of about 2e-5 in params
    assert_allclose(res.params, params, rtol=2e-4)
    assert_allclose(res.llf, llf, rtol=1e-10)


@pytest.mark.parametrize(
    "params, llf, score",
    [
        (
            [0.5, -0.3],
            -1060.440536373219,
            [19.258979263277723, -12.57559733855023],
        ),
        (
            [3.0, -2.0],
            -1761.0210057009213,
            [-283.66374273603105, 200.89033361409355],
        ),
    ],
)
def test_logit_groups_of_1000(params, llf, score):
    # Two groups of 1000 observations with 422 and 173 events. The groups
    # raised a RecursionError. The references are the normalizing sums over
    # the subsets of each group, by the recursion over its observations, and
    # their derivatives, computed with 60-digit decimal numbers.
    endog, exog, groups = _logit_groups_data(2, 2, 1000)
    model = ConditionalLogit(endog, exog, groups=groups)
    assert_allclose(model.loglike(np.array(params)), llf, rtol=1e-12)
    assert_allclose(model.score(np.array(params)), score, rtol=1e-10)


@pytest.mark.parametrize("shift", [0.0, 300.0, -300.0])
@pytest.mark.parametrize("endog", [[1, 0], [0, 1]])
def test_logit_matched_pair(endog, shift):
    exog = np.array([[2.0], [0.0]])
    offset = np.array([0.25, -0.125]) + shift
    model = ConditionalLogit(np.asarray(endog), exog, groups=np.zeros(2), offset=offset)
    params = np.array([0.2])
    # The likelihood of the observed outcome follows a two-choice softmax.
    observed = int(np.argmax(endog))
    linear = exog @ params + np.array([0.25, -0.125])
    log_total = logsumexp(linear)
    prob = np.exp(linear - log_total)
    expected_score = exog[observed] - prob @ exog
    assert_allclose(model.loglike(params), linear[observed] - log_total, atol=1e-14)
    assert_allclose(model.score(params), expected_score, atol=1e-14)


@pytest.mark.parametrize("offset", [[-1e16, 0, 1, 2], [-1e16, 1e16, 1e16, 1e16]])
@pytest.mark.parametrize("sign", [-1, 1])
def test_logit_offset_outlier(offset, sign):
    # The first row has negligible weight, so evaluate the other three rows.
    exog = np.arange(4.0)[:, None]
    endog = np.array([0, 0, 1, 0])
    if sign == -1:
        endog = 1 - endog
    offset = np.array(offset)
    params = np.array([0.2])
    model = ConditionalLogit(
        endog, exog, groups=np.zeros(4), offset=sign * offset
    )
    eta = (offset[1:] - offset[1:].max()) + exog[1:] @ params
    log_total = logsumexp(eta)
    expected_score = exog[2] - np.exp(eta - log_total) @ exog[1:]
    assert_allclose(model.loglike(sign * params), eta[1] - log_total)
    assert_allclose(model.score(sign * params), sign * expected_score)


@pytest.mark.parametrize("n_success", [1, 2, 4, 5])
@pytest.mark.parametrize("use_offset", [False, True])
def test_logit_enumerated_likelihood(n_success, use_offset):
    exog = np.column_stack((np.linspace(-1, 1, 6), [0, 1, -1, 0.5, 2, -0.5]))
    endog = np.zeros(6)
    endog[:n_success] = 1
    params = np.array([0.2, -0.3])
    offset = np.linspace(-0.4, 0.2, 6) if use_offset else np.zeros(6)
    model = ConditionalLogit(endog, exog, groups=np.zeros(6), offset=offset)

    # Enumerating every possible success subset is independent of the dynamic
    # program. Its weighted covariate mean gives the score.
    subsets = np.array(list(combinations(range(6), n_success)))
    subset_exog = exog[subsets].sum(axis=1)
    linear = exog @ params + offset
    weights = np.exp(linear[subsets].sum(axis=1))
    mean_exog = weights @ subset_exog / weights.sum()
    expected_score = endog @ exog - mean_exog
    expected_ll = endog @ linear - np.log(weights.sum())
    assert_allclose(model.loglike(params), expected_ll, rtol=1e-13)
    assert_allclose(model.score(params), expected_score, rtol=1e-13, atol=1e-14)


def test_logit_1d():

    y = np.r_[0, 1, 0, 1, 0, 1, 0, 1, 1, 1]
    g = np.r_[0, 0, 0, 1, 1, 1, 2, 2, 2, 2]

    x = np.r_[0, 1, 0, 0, 1, 1, 0, 0, 1, 0]
    x = x[:, None]

    model = ConditionalLogit(y, x, groups=g)

    # Check the gradient for the loglikelihood
    for x in -1, 0, 1, 2:
        grad = approx_fprime(np.r_[x,], model.loglike).squeeze()
        score = model.score(np.r_[x,])
        assert_allclose(grad, score, rtol=1e-4)

    result = model.fit()

    # From Stata
    assert_allclose(result.params, np.r_[0.9272407], rtol=1e-5)
    assert_allclose(result.bse, np.r_[1.295155], rtol=1e-5)


def test_logit_formula():
    """Test that ConditionalLogit uses the right environment for formulas"""

    def times_two(x):
        return 2 * x

    groups = np.repeat([0, 1], 50)
    exog = np.linspace(-2, 2, len(groups))

    # Random endog with within-group variance, a deterministic threshold on exog
    # is perfectly separated and one group has no variation
    rng = np.random.default_rng(123)
    prob = 1 / (1 + np.exp(-(0.5 * exog + groups - 0.5)))
    endog = rng.binomial(1, prob)

    data = pd.DataFrame({"exog": exog, "groups": groups, "endog": endog})

    result_direct = ConditionalLogit(endog, times_two(exog), groups=groups).fit()

    result_formula = ConditionalLogit.from_formula(
        "endog ~ 0 + times_two(exog)", groups="groups", data=data
    ).fit()

    assert_allclose(result_direct.params, result_formula.params)
    assert_allclose(result_direct.bse, result_formula.bse)


def _formula_data(count):
    """24 groups of 5 rows with within-group variation, three covariates"""
    rng = np.random.default_rng(881)
    n_groups, size = 24, 5
    groups = np.repeat(np.arange(n_groups), size)
    exog = rng.normal(size=(len(groups), 3))
    eta = exog @ [0.6, -0.4, 0.0] + rng.normal(size=n_groups)[groups]
    if count:
        endog = rng.poisson(np.exp(eta))
        endog[1::size] = np.maximum(endog[1::size], 1)
    else:
        endog = rng.binomial(1, 1 / (1 + np.exp(-eta)))
        endog[::size] = 0
        endog[1::size] = 1
    return pd.DataFrame(
        {"y": endog, "x1": exog[:, 0], "x2": exog[:, 1], "x3": exog[:, 2], "g": groups}
    )


@pytest.mark.parametrize("model_class", [ConditionalLogit, ConditionalPoisson])
@pytest.mark.parametrize("groups_as_name", [True, False], ids=["name", "array"])
@pytest.mark.parametrize("subset_kind", ["bool", "mask", "labels"])
def test_formula_subset(model_class, groups_as_name, subset_kind):
    # The model uses the rows of subset, and takes the groups from them
    data = _formula_data(model_class is ConditionalPoisson)
    selected = data["g"] < 16
    subset = {
        "bool": selected,
        "mask": selected.to_numpy(),
        "labels": data.index[selected],
    }[subset_kind]
    data_subset = data[selected]
    formula = "y ~ 0 + x1 + x2"

    expected = model_class.from_formula(formula, data_subset, groups="g")
    groups = "g" if groups_as_name else data_subset["g"].to_numpy()
    model = model_class.from_formula(formula, data, subset=subset, groups=groups)

    assert model.nobs == 16 * 5
    assert model.nobs == expected.nobs
    params = np.array([0.3, -0.2])
    assert_allclose(model.loglike(params), expected.loglike(params), rtol=1e-12)
    result = model.fit(method="newton")
    result_expected = expected.fit(method="newton")
    assert_allclose(result.params, result_expected.params, rtol=1e-10)
    assert_allclose(result.bse, result_expected.bse, rtol=1e-10)


@pytest.mark.parametrize("model_class", [ConditionalLogit, ConditionalPoisson])
def test_formula_drop_cols(model_class):
    data = _formula_data(model_class is ConditionalPoisson)

    model = model_class.from_formula(
        "y ~ 0 + x1 + x2 + x3", data, groups="g", drop_cols=["x3"]
    )
    expected = model_class.from_formula("y ~ 0 + x1 + x2", data, groups="g")

    assert model.exog.shape[1] == 2
    assert model.exog_names == ["x1", "x2"]
    result = model.fit(method="newton")
    result_expected = expected.fit(method="newton")
    assert_allclose(result.params, result_expected.params, rtol=1e-10)
    assert_allclose(result.bse, result_expected.bse, rtol=1e-10)


def test_logit_2d():

    y = np.r_[0, 1, 0, 1, 0, 1, 0, 1, 1, 1]
    g = np.r_[0, 0, 0, 1, 1, 1, 2, 2, 2, 2]

    x1 = np.r_[0, 1, 0, 0, 1, 1, 0, 0, 1, 0]
    x2 = np.r_[0, 0, 1, 0, 0, 1, 0, 1, 1, 1]
    x = np.empty((10, 2))
    x[:, 0] = x1
    x[:, 1] = x2

    model = ConditionalLogit(y, x, groups=g)

    # Check the gradient for the loglikelihood
    for x in -1, 0, 1, 2:
        params = np.r_[-0.5 * x, 0.5 * x]
        grad = approx_fprime(params, model.loglike)
        score = model.score(params)
        assert_allclose(grad, score, rtol=1e-4)

    result = model.fit()

    # From Stata
    assert_allclose(result.params, np.r_[1.011074, 1.236758], rtol=1e-3)
    assert_allclose(result.bse, np.r_[1.420784, 1.361738], rtol=1e-5)

    result.summary()


def _clogit_reference_data():
    # 37 observations in 10 groups of 2 to 6 members; the same data was fit
    # with survival::clogit(y ~ x1 + x2 + offset(off) + strata(g)), exact
    # method, to get the reference values of test_logit_reference_values
    return {
        "y": np.array(
            [1, 0, 0, 1, 1, 0, 0, 1, 1, 0, 1, 0, 0, 1, 0, 0, 0, 1, 1, 0, 1, 0, 1,
             0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 1, 0, 0, 1]
        ),
        "g": np.array(
            [0, 0, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4, 4, 5, 5, 5, 5, 6, 6, 6, 6, 7, 7,
             7, 7, 7, 8, 8, 8, 8, 8, 9, 9, 9, 9, 9, 9]
        ),
        "x1": np.array(
            [0.3, 0.1, -0.5, 0.1, -0.2, 0.6, 0.2, 0.9, 1.0, -0.5, -0.4, -0.6, -0.1,
             1.0, -1.5, -0.7, -0.4, 1.2, 1.1, -0.1, 0.0, -0.7, 1.0, 1.6, -0.5, 0.3,
             -0.4, -0.3, -0.6, -1.2, 0.0, -0.5, -1.1, 0.3, -1.0, -0.9, -0.8]
        ),
        "x2": np.array(
            [2.0, 0.0, 1.0, 0.0, 2.0, 1.0, 1.0, 2.0, 2.0, 2.0, 1.0, 1.0, 2.0, 1.0,
             2.0, 2.0, 0.0, 2.0, 1.0, 1.0, 0.0, 1.0, 0.0, 2.0, 1.0, 0.0, 2.0, 2.0,
             1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 2.0, 2.0, 2.0]
        ),
        "off": np.array(
            [-0.5, -0.3, -0.5, 0.9, 0.2, -0.3, -0.7, 0.2, -0.6, -0.6, 0.4, -0.6,
             0.5, 0.5, 0.1, -0.8, -0.3, -0.6, -0.4, -0.3, -0.1, 0.2, -0.5, -0.7,
             0.1, 0.0, 0.2, 1.2, -0.2, 0.3, 0.3, 0.2, 0.5, -0.2, -0.6, 0.2, -0.1]
        ),
    }


@pytest.mark.parametrize(
    "k_exog, use_offset, params, bse, llf, llnull",
    [
        (
            2,
            False,
            [1.7077778902220, 0.0232698943219],
            [0.802108186791, 0.499641930573],
            -9.92740944838,
            -13.38164597533,
        ),
        (
            2,
            True,
            [1.6492554509445, 0.0926639241647],
            [0.798626605467, 0.497264681508],
            -9.57233620749,
            -12.82301380185,
        ),
        (1, False, [1.709250229843], [0.802100499392], -9.92849476235, -13.38164597533),
    ],
    ids=["two-covariates", "offset", "one-covariate"],
)
def test_logit_reference_values(k_exog, use_offset, params, bse, llf, llnull):
    # Reference values from survival::clogit (coef, se(coef), loglik) in R 4.6.2
    d = _clogit_reference_data()
    exog = np.column_stack([d["x1"], d["x2"]])[:, :k_exog]
    kwds = {"offset": d["off"]} if use_offset else {}
    model = ConditionalLogit(d["y"], exog, groups=d["g"], **kwds)

    params = np.asarray(params)
    assert_allclose(model.loglike(np.zeros(k_exog)), llnull, rtol=1e-10)
    assert_allclose(model.loglike(params), llf, rtol=1e-9)
    # The reference coefficients are printed with 13 digits and the optimizer
    # of the reference stops at a relative change of 1e-9 of the likelihood,
    # so the score is zero up to 1e-6
    assert_allclose(model.score(params), 0, atol=1e-6)
    # standard errors from the numerical Hessian at the reference estimates
    cov = np.linalg.inv(-model.hessian(params))
    assert_allclose(np.sqrt(np.diag(cov)), bse, rtol=1e-4)

    result = model.fit(method="newton", tol=1e-12)
    assert_allclose(result.params, params, rtol=1e-6)
    assert_allclose(result.bse, bse, rtol=1e-4)
    assert_allclose(result.llf, llf, rtol=1e-9)
    assert_allclose(result.tvalues, result.params / result.bse)


def _simulate_grouped(count, seed, n_groups=25):
    """Grouped data with 2 to 6 members per group, covariates and an offset

    Every group has within-group variation of endog (a positive total for
    counts), so that no group is dropped.
    """
    rng = np.random.default_rng(seed)
    sizes = rng.integers(2, 7, size=n_groups)
    # the repeat counts must be intp (int64 raises on 32-bit Pyodide)
    groups = np.repeat(np.arange(n_groups), sizes.astype(np.intp))
    exog = rng.normal(size=(len(groups), 2))
    offset = rng.normal(scale=0.5, size=len(groups))
    eta = exog @ [0.5, -0.3] + offset + rng.normal(size=n_groups)[groups]
    if count:
        endog = rng.poisson(np.exp(eta))
    else:
        endog = rng.binomial(1, 1 / (1 + np.exp(-eta)))
    for k in range(n_groups):
        ix = np.flatnonzero(groups == k)
        if count and endog[ix].sum() == 0:
            endog[ix[0]] = 1
        elif not count and endog[ix].min() == endog[ix].max():
            endog[ix[0]] = 1 - endog[ix[0]]
    return endog, exog, groups, offset


def _numerical_hessian(func, params, step=1e-4):
    """Central second differences of a scalar function"""
    k = len(params)
    eye = step * np.eye(k)
    hess = np.empty((k, k))
    for i in range(k):
        for j in range(k):
            hess[i, j] = (
                func(params + eye[i] + eye[j])
                - func(params + eye[i] - eye[j])
                - func(params - eye[i] + eye[j])
                + func(params - eye[i] - eye[j])
            ) / (4 * step**2)
    return hess


@pytest.mark.parametrize("use_offset", [False, True], ids=["no-offset", "offset"])
@pytest.mark.parametrize("model_class", [ConditionalLogit, ConditionalPoisson])
def test_score_hessian_numerical(model_class, use_offset):
    count = model_class is ConditionalPoisson
    endog, exog, groups, offset = _simulate_grouped(count, 8490)
    kwds = {"offset": offset} if use_offset else {}
    model = model_class(endog, exog, groups=groups, **kwds)
    assert model.nobs == len(endog)

    for params in [np.zeros(2), np.array([0.4, -0.6]), np.array([-1.0, 0.7])]:
        ngrad = approx_fprime(params, model.loglike, centered=True)
        assert_allclose(model.score(params), ngrad, rtol=1e-6)
        hess = model.hessian(params)
        assert hess.shape == (2, 2)
        nhess = _numerical_hessian(model.loglike, params)
        # The model differentiates the score numerically, the reference
        # differentiates the log-likelihood twice. atol is relative to the
        # scale of the Hessian, for the entries that are close to zero.
        assert_allclose(hess, nhess, rtol=1e-4, atol=1e-4 * np.abs(nhess).max())
        assert np.all(np.linalg.eigvalsh(-0.5 * (hess + hess.T)) > 0)


@pytest.mark.parametrize("use_offset", [False, True], ids=["no-offset", "offset"])
def test_poisson_hessian_closed_form(use_offset):
    endog, exog, groups, offset = _simulate_grouped(True, 3312)
    kwds = {"offset": offset} if use_offset else {}
    model = ConditionalPoisson(endog, exog, groups=groups, **kwds)
    params = np.array([0.3, -0.2])

    # The conditional distribution of the counts of a group is multinomial
    # with probabilities proportional to exp(x'b + offset); its Hessian is
    # minus the total count times the covariance of x under these
    # probabilities
    hess = np.zeros((2, 2))
    for k in np.unique(groups):
        ix = groups == k
        eta = exog[ix] @ params + (offset[ix] if use_offset else 0)
        prob = np.exp(eta) / np.exp(eta).sum()
        mean = prob @ exog[ix]
        second = (exog[ix] * prob[:, None]).T @ exog[ix]
        hess -= endog[ix].sum() * (second - np.outer(mean, mean))

    assert_allclose(model.hessian(params), hess, rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("use_offset", [False, True], ids=["no-offset", "offset"])
def test_logit_matched_pairs(use_offset):
    # With two members per group, the conditional logit is the logit of
    # which member is the case on the difference of the covariates, without
    # an intercept
    rng = np.random.default_rng(12121)
    n_pairs = 80
    exog = rng.normal(size=(n_pairs, 2, 2))
    offset = rng.normal(scale=0.5, size=(n_pairs, 2))
    diff = exog[:, 0] - exog[:, 1]
    offset_diff = offset[:, 0] - offset[:, 1]
    prob = 1 / (1 + np.exp(-(diff @ [0.8, -0.5] + offset_diff)))
    first_is_case = (rng.uniform(size=n_pairs) < prob).astype(int)
    endog = np.column_stack([first_is_case, 1 - first_is_case]).ravel()
    groups = np.repeat(np.arange(n_pairs), 2)

    kwds = {"offset": offset.ravel()} if use_offset else {}
    model = ConditionalLogit(endog, exog.reshape(-1, 2), groups=groups, **kwds)
    kwds = {"offset": offset_diff} if use_offset else {}
    model_diff = Logit(first_is_case, diff, **kwds)

    # the likelihoods and scores agree at any parameters
    for params in [np.zeros(2), np.array([0.8, -0.5]), np.array([-1.0, 2.0])]:
        assert_allclose(model.loglike(params), model_diff.loglike(params), rtol=1e-12)
        assert_allclose(model.score(params), model_diff.score(params), rtol=1e-10)

    result = model.fit(method="newton", tol=1e-12)
    result_diff = model_diff.fit(method="newton", tol=1e-12, disp=False)
    assert_allclose(result.params, result_diff.params, rtol=1e-6)
    # the covariance of the conditional logit comes from a numerical Hessian
    assert_allclose(result.bse, result_diff.bse, rtol=1e-4)
    assert_allclose(result.llf, result_diff.llf, rtol=1e-10)


def _clogit_enumerated(endog, exog, groups, offset, params):
    # The log-likelihood of a group is the linear predictor summed over its
    # events minus the log of the sum over every subset of the group with as
    # many members as events, here by enumeration. With one event, it is the
    # case term minus the logsumexp over the group. A group without
    # variation has a single subset and contributes zero.
    ll, score = 0.0, np.zeros(exog.shape[1])
    for label in np.unique(groups):
        ix = np.flatnonzero(groups == label)
        y, x = endog[ix], exog[ix]
        linear = x @ params + offset[ix]
        n_events = int(y.sum())
        subsets = list(combinations(range(len(ix)), n_events))
        subsets = np.array(subsets, dtype=np.intp).reshape(len(subsets), n_events)
        log_weights = linear[subsets].sum(axis=1)
        log_total = logsumexp(log_weights)
        prob = np.exp(log_weights - log_total)
        ll += y @ linear - log_total
        score += y @ x - prob @ x[subsets].sum(axis=1)
    return ll, score


def _mixed_events_data(seed):
    # (group size, number of events): groups with one event of sizes 2, 3
    # and 5, several of each size, one of size 4, the only one of its size,
    # groups with two or three events and with one non-event, and two groups
    # without variation that are dropped. The rows of the groups are mixed.
    sizes_events = (
        [(2, 1)] * 6
        + [(3, 1)] * 5
        + [(5, 1)] * 4
        + [(4, 1)]
        + [(4, 2)] * 3
        + [(6, 3)] * 2
        + [(5, 4)] * 2
        + [(3, 0), (4, 4)]
    )
    rng = np.random.default_rng(seed)
    sizes = np.array([size for size, _ in sizes_events], dtype=np.intp)
    groups = np.repeat(np.arange(len(sizes)), sizes)
    endog = np.concatenate(
        [rng.permutation(np.arange(size) < n1) for size, n1 in sizes_events]
    ).astype(float)
    exog = rng.standard_normal((len(groups), 2))
    offset = rng.normal(scale=0.5, size=len(groups))
    perm = rng.permutation(len(groups))
    return endog[perm], exog[perm], groups[perm], offset[perm]


@pytest.mark.parametrize("use_offset", [False, True], ids=["no-offset", "offset"])
def test_logit_single_event_groups_mixed(use_offset):
    # Groups with one event are evaluated together by group size, the others
    # one at a time. The sum over all groups matches the enumeration.
    endog, exog, groups, offset = _mixed_events_data(10740)
    if not use_offset:
        offset = np.zeros(len(endog))
    kwds = {"offset": offset} if use_offset else {}
    msg = "Dropped 2 groups and 7 observations"
    with pytest.warns(ModelWarning, match=msg):
        model = ConditionalLogit(endog, exog, groups=groups, **kwds)
    assert model.nobs == len(endog) - 7

    # With the last params, the linear predictor of a control exceeds that of
    # its case by up to 820, so that the weights overflow unless scaled
    all_params = [[0.0, 0.0], [0.4, -0.7], [3.0, -2.5], [300.0, -200.0]]
    for params in map(np.array, all_params):
        expected_ll, expected_score = _clogit_enumerated(
            endog, exog, groups, offset, params
        )
        assert_allclose(model.loglike(params), expected_ll, rtol=1e-12)
        assert_allclose(model.score(params), expected_score, rtol=1e-10)


def test_logit_single_event_groups_large():
    # 17 groups of 1000 with one event are evaluated in two stacks of 16 and
    # 1 groups, and two groups of 9000, too large to be stacked, one at a
    # time
    rng = np.random.default_rng(1740)
    sizes = np.array([1000] * 17 + [9000] * 2, dtype=np.intp)
    groups = np.repeat(np.arange(len(sizes)), sizes)
    exog = rng.standard_normal((len(groups), 3))
    offset = rng.normal(scale=0.5, size=len(groups))
    starts = np.r_[0, np.cumsum(sizes)[:-1]]
    endog = np.zeros(len(groups))
    endog[starts + rng.integers(0, 1000, size=len(sizes))] = 1
    model = ConditionalLogit(endog, exog, groups=groups, offset=offset)

    params = np.array([0.3, -0.2, 0.1])
    expected_ll, expected_score = _clogit_enumerated(
        endog, exog, groups, offset, params
    )
    assert_allclose(model.loglike(params), expected_ll, rtol=1e-12)
    assert_allclose(model.score(params), expected_score, rtol=1e-10)


@pytest.mark.parametrize("use_offset", [False, True], ids=["no-offset", "offset"])
def test_logit_matched_sets_fit(use_offset):
    # 400 matched sets of one case and four controls. The conditional
    # likelihood is the partial likelihood of a Cox model stratified by set,
    # with the cases failing first and the controls censored later.
    from statsmodels.duration.hazard_regression import PHReg

    rng = np.random.default_rng(14)
    n_sets, size = 400, 5
    groups = np.repeat(np.arange(n_sets), size)
    exog = rng.standard_normal((n_sets * size, 2))
    offset = rng.normal(scale=0.5, size=n_sets * size)
    linear = exog @ [0.6, -0.4] + offset
    gumbel = rng.gumbel(size=n_sets * size)
    case = np.argmax((linear + gumbel).reshape(n_sets, size), axis=1)
    endog = np.zeros(n_sets * size)
    endog[np.arange(n_sets) * size + case] = 1
    kwds = {"offset": offset} if use_offset else {}

    result = ConditionalLogit(endog, exog, groups=groups, **kwds).fit(
        method="newton", tol=1e-12
    )
    model_cox = PHReg(2 - endog, exog, status=endog, strata=groups, **kwds)
    result_cox = model_cox.fit(method="newton", tol=1e-12)
    assert_allclose(result.params, result_cox.params, rtol=1e-10)
    assert_allclose(result.llf, result_cox.llf, rtol=1e-12)
    # the covariance of the conditional logit comes from a numerical Hessian
    assert_allclose(result.bse, result_cox.bse, rtol=1e-5)


def test_formula():

    for j in 0, 1:

        rs = np.random.RandomState(34234)
        n = 200
        y = rs.randint(0, 2, size=n)
        x1 = rs.normal(size=n)
        x2 = rs.normal(size=n)
        g = rs.randint(0, 25, size=n)

        x = np.hstack((x1[:, None], x2[:, None]))
        if j == 0:
            model1 = ConditionalLogit(y, x, groups=g)
        else:
            model1 = ConditionalPoisson(y, x, groups=g)
        result1 = model1.fit()

        df = pd.DataFrame({"y": y, "x1": x1, "x2": x2, "g": g})
        if j == 0:
            model2 = ConditionalLogit.from_formula(
                "y ~ 0 + x1 + x2", groups="g", data=df
            )
        else:
            model2 = ConditionalPoisson.from_formula(
                "y ~ 0 + x1 + x2", groups="g", data=df
            )
        result2 = model2.fit()

        assert_allclose(result1.params, result2.params, rtol=1e-5)
        assert_allclose(result1.bse, result2.bse, rtol=1e-5)
        assert_allclose(result1.cov_params(), result2.cov_params(), rtol=1e-5)
        assert_allclose(result1.tvalues, result2.tvalues, rtol=1e-5)


@pytest.mark.parametrize("model_class", [ConditionalLogit, ConditionalPoisson])
@pytest.mark.parametrize("array_groups", [False, True], ids=["name", "array"])
def test_formula_groups_offset(model_class, array_groups):
    # groups is the name of a column or an array, offset an array
    count = model_class is ConditionalPoisson
    endog, exog, groups, offset = _simulate_grouped(count, 9011)
    data = pd.DataFrame(
        {"y": endog, "x1": exog[:, 0], "x2": exog[:, 1], "g": groups, "off": offset}
    )
    result = model_class(endog, exog, groups=groups, offset=offset).fit(method="newton")

    model = model_class.from_formula(
        "y ~ 0 + x1 + x2",
        data,
        groups=data["g"].to_numpy() if array_groups else "g",
        offset=data["off"],
    )
    result_formula = model.fit(method="newton")

    assert list(result_formula.params.index) == ["x1", "x2"]
    assert_allclose(result_formula.params, result.params, rtol=1e-8)
    assert_allclose(result_formula.bse, result.bse, rtol=1e-6)
    assert_allclose(result_formula.llf, result.llf, rtol=1e-10)


@pytest.mark.parametrize("model_class", [ConditionalLogit, ConditionalPoisson])
def test_groups_labels_and_row_order(model_class):
    # Neither the labels of the groups, which can be strings, nor the order of
    # the rows matter
    count = model_class is ConditionalPoisson
    endog, exog, groups, offset = _simulate_grouped(count, 1357)
    model = model_class(endog, exog, groups=groups, offset=offset)
    result = model.fit(method="newton", tol=1e-12)

    rng = np.random.default_rng(8)
    perm = rng.permutation(len(endog))
    labels = np.array([f"id{k:03d}" for k in rng.permutation(25)])
    exog_perm = exog[perm]
    for groups_perm in [
        labels[groups][perm],
        pd.Series(1000.5 + groups[perm], index=perm),
    ]:
        model_perm = model_class(
            endog[perm], exog_perm, groups=groups_perm, offset=offset[perm]
        )
        params = np.array([0.3, -0.4])
        assert_allclose(model_perm.loglike(params), model.loglike(params), rtol=1e-12)
        assert_allclose(model_perm.score(params), model.score(params), rtol=1e-10)
        result_perm = model_perm.fit(method="newton", tol=1e-12)
        assert_allclose(result_perm.params, result.params, rtol=1e-8)
        assert_allclose(result_perm.bse, result.bse, rtol=1e-5)


@pytest.mark.parametrize("model_class", [ConditionalLogit, ConditionalPoisson])
def test_pandas_results(model_class):
    count = model_class is ConditionalPoisson
    endog, exog, groups, offset = _simulate_grouped(count, 2468)
    index = pd.Index([f"row{i}" for i in range(len(endog))])
    names = ["slope", "curve"]
    exog_df = pd.DataFrame(exog, columns=names, index=index)
    endog_s = pd.Series(endog, index=index, name="outcome")

    result_np = model_class(endog, exog, groups=groups).fit(method="newton")
    model = model_class(endog_s, exog_df, groups=pd.Series(groups, index=index))
    result = model.fit(method="newton")

    assert_allclose(result.params, result_np.params, rtol=1e-10)
    assert_allclose(result.bse, result_np.bse, rtol=1e-8)
    # A Series of params, as the results hold, is a valid argument of the model
    params = result.params + 0.25
    assert isinstance(params, pd.Series)
    expected_ll = model.loglike(params.to_numpy())
    assert_allclose(model.loglike(params), expected_ll, rtol=1e-12)
    assert_allclose(model.score(params), model.score(params.to_numpy()), rtol=1e-12)
    for name in ["params", "bse", "tvalues", "pvalues"]:
        values = getattr(result, name)
        assert isinstance(values, pd.Series)
        assert list(values.index) == names
    for values in [result.cov_params(), result.conf_int(alpha=0.1)]:
        assert isinstance(values, pd.DataFrame)
        assert list(values.index) == names
    assert_allclose(result.cov_params(), result_np.cov_params(), rtol=1e-8)
    assert_allclose(result.conf_int(alpha=0.1), result_np.conf_int(alpha=0.1), rtol=1e-8)
    summary = result.summary()
    assert summary.tables[0].data[0][1].strip() == "outcome"
    assert [row[0].strip() for row in summary.tables[1].data[1:]] == names


def test_poisson_1d():

    y = np.r_[3, 1, 1, 4, 5, 2, 0, 1, 6, 2]
    g = np.r_[0, 0, 0, 0, 1, 1, 1, 1, 1, 1]

    x = np.r_[0, 1, 0, 0, 1, 1, 0, 0, 1, 0]
    x = x[:, None]

    model = ConditionalPoisson(y, x, groups=g)

    # Check the gradient for the loglikelihood
    for x in -1, 0, 1, 2:
        grad = approx_fprime(np.r_[x,], model.loglike).squeeze()
        score = model.score(np.r_[x,])
        assert_allclose(grad, score, rtol=1e-4)

    result = model.fit()

    # From Stata
    assert_allclose(result.params, np.r_[0.6466272], rtol=1e-4)
    assert_allclose(result.bse, np.r_[0.4170918], rtol=1e-5)


def test_poisson_2d():

    y = np.r_[3, 1, 4, 8, 2, 5, 4, 7, 2, 6]
    g = np.r_[0, 0, 0, 1, 1, 1, 2, 2, 2, 2]

    x1 = np.r_[0, 1, 0, 0, 1, 1, 0, 0, 1, 0]
    x2 = np.r_[2, 1, 0, 0, 1, 2, 3, 2, 0, 1]
    x = np.empty((10, 2))
    x[:, 0] = x1
    x[:, 1] = x2

    model = ConditionalPoisson(y, x, groups=g)

    # Check the gradient for the loglikelihood
    for x in -1, 0, 1, 2:
        params = np.r_[-0.5 * x, 0.5 * x]
        grad = approx_fprime(params, model.loglike)
        score = model.score(params)
        assert_allclose(grad, score, rtol=1e-4)

    result = model.fit()

    # From Stata
    assert_allclose(result.params, np.r_[-0.9478957, -0.0134279], rtol=1e-3)
    assert_allclose(result.bse, np.r_[0.3874942, 0.1686712], rtol=1e-5)

    result.summary()


@pytest.mark.parametrize("use_offset", [False, True], ids=["no-offset", "offset"])
def test_poisson_vs_group_dummies(use_offset):
    # The conditional Poisson estimates of the slopes are those of a Poisson
    # regression with a dummy variable for each group, and so are their
    # standard errors (Hausman, Hall and Griliches, 1984)
    endog, exog, groups, offset = _simulate_grouped(True, 20261212, n_groups=30)
    dummies = (groups[:, None] == np.arange(30)).astype(float)
    kwds = {"offset": offset} if use_offset else {}

    model = ConditionalPoisson(endog, exog, groups=groups, **kwds)
    result = model.fit(method="newton", tol=1e-12)
    result_fe = GLM(
        endog, np.column_stack([exog, dummies]), family=families.Poisson(), **kwds
    ).fit(tol=1e-12)

    assert_allclose(result.params, result_fe.params[:2], rtol=1e-6)
    # numerical Hessian
    assert_allclose(result.bse, result_fe.bse[:2], rtol=1e-4)
    # the conditional score vanishes at the fixed effects estimates, the
    # terms of the score are of the order of the counts
    assert_allclose(model.score(result_fe.params[:2]), 0, atol=1e-6)


@pytest.mark.parametrize("use_offset", [False, True])
def test_poisson_multinomial(use_offset):
    # Given its total, the counts of a group are multinomial. The group sizes
    # differ, and one group has only zeros and is dropped.
    groups = np.repeat([0, 1, 2, 3], [3, 4, 2, 5])
    endog = np.array([2, 0, 5, 1, 1, 3, 4, 0, 0, 7, 0, 2, 2, 1])
    rng = np.random.default_rng(20261230)
    exog = rng.standard_normal((endog.size, 2))
    offset = rng.uniform(-0.5, 0.5, endog.size)
    kwds = {"offset": offset} if use_offset else {}
    with pytest.warns(ModelWarning, match="Dropped 1 groups"):
        model = ConditionalPoisson(endog, exog, groups=groups, **kwds)

    def expected(params):
        linpred = exog @ params + (offset if use_offset else 0)
        llf = 0.0
        for group in (0, 1, 3):
            rows = groups == group
            counts = endog[rows]
            probs = softmax(linpred[rows])
            llf += stats.multinomial.logpmf(counts, counts.sum(), probs)
        return llf

    for params in [np.zeros(2), np.array([0.7, -0.3])]:
        assert_allclose(model.loglike(params), expected(params), rtol=1e-12)
    result = model.fit()
    assert_allclose(result.llf, expected(result.params), rtol=1e-12)


def test_lasso_logistic():

    rs = np.random.RandomState(3423948)

    n = 200
    groups = np.arange(10)
    groups = np.kron(groups, np.ones(n // 10))
    group_effects = rs.normal(size=10)
    group_effects = np.kron(group_effects, np.ones(n // 10))

    x = rs.normal(size=(n, 4))
    params = np.r_[0, 0, 1, 0]
    lin_pred = np.dot(x, params) + group_effects

    mean = 1 / (1 + np.exp(-lin_pred))
    y = (rs.uniform(size=n) < mean).astype(int)

    model0 = ConditionalLogit(y, x, groups=groups)
    result0 = model0.fit()

    # Should be the same as model0
    model1 = ConditionalLogit(y, x, groups=groups)
    result1 = model1.fit_regularized(L1_wt=0, alpha=0)

    assert_allclose(result0.params, result1.params, rtol=1e-3)

    model2 = ConditionalLogit(y, x, groups=groups)
    result2 = model2.fit_regularized(L1_wt=1, alpha=0.05)

    # Rxegression test
    assert_allclose(result2.params, np.r_[0, 0, 0.55235152, 0], rtol=1e-4)

    # Test with formula
    df = pd.DataFrame(
        {
            "y": y,
            "x1": x[:, 0],
            "x2": x[:, 1],
            "x3": x[:, 2],
            "x4": x[:, 3],
            "groups": groups,
        }
    )
    fml = "y ~ 0 + x1 + x2 + x3 + x4"
    model3 = ConditionalLogit.from_formula(fml, groups="groups", data=df)
    result3 = model3.fit_regularized(L1_wt=1, alpha=0.05)
    assert_allclose(result2.params, result3.params)


def test_lasso_poisson():

    rs = np.random.RandomState(342394)

    n = 200
    groups = np.arange(10)
    groups = np.kron(groups, np.ones(n // 10))
    group_effects = rs.normal(size=10)
    group_effects = np.kron(group_effects, np.ones(n // 10))

    x = rs.normal(size=(n, 4))
    params = np.r_[0, 0, 1, 0]
    lin_pred = np.dot(x, params) + group_effects

    mean = np.exp(lin_pred)
    y = rs.poisson(mean)

    model0 = ConditionalPoisson(y, x, groups=groups)
    result0 = model0.fit()

    # Should be the same as model0
    model1 = ConditionalPoisson(y, x, groups=groups)
    result1 = model1.fit_regularized(L1_wt=0, alpha=0)

    assert_allclose(result0.params, result1.params, rtol=1e-3)

    model2 = ConditionalPoisson(y, x, groups=groups)
    result2 = model2.fit_regularized(L1_wt=1, alpha=0.2)

    # Regression test
    assert_allclose(result2.params, np.r_[0, 0, 0.91697508, 0], rtol=1e-4)

    # Test with formula
    df = pd.DataFrame(
        {
            "y": y,
            "x1": x[:, 0],
            "x2": x[:, 1],
            "x3": x[:, 2],
            "x4": x[:, 3],
            "groups": groups,
        }
    )
    fml = "y ~ 0 + x1 + x2 + x3 + x4"
    model3 = ConditionalPoisson.from_formula(fml, groups="groups", data=df)
    result3 = model3.fit_regularized(L1_wt=1, alpha=0.2)
    assert_allclose(result2.params, result3.params)


def _refit_data(count):
    """32 groups of 3 to 8 rows, the first covariate has an effect, the second not"""
    rng = np.random.default_rng(2024)
    sizes = np.tile([3, 4, 5, 8], 8)
    groups = np.repeat(np.arange(len(sizes)), sizes)
    exog = rng.normal(size=(len(groups), 2))
    eta = 1.2 * exog[:, 0] + rng.normal(size=len(sizes))[groups]
    if count:
        endog = rng.poisson(np.exp(eta))
    else:
        endog = rng.binomial(1, 1 / (1 + np.exp(-eta)))
    # every group has within-group variation, or a positive total
    for first, size in zip(np.cumsum(sizes) - sizes, sizes, strict=True):
        rows = slice(first, first + size)
        if endog[rows].min() == endog[rows].max():
            endog[first] = 1 + endog[first] if count else 1 - endog[first]
    return endog, exog, groups


@pytest.mark.parametrize("use_pandas", [False, True], ids=["numpy", "pandas"])
@pytest.mark.parametrize("model_class", [ConditionalLogit, ConditionalPoisson])
def test_fit_regularized_refit(model_class, use_pandas):
    # The refit is the unpenalized fit of the variables that were selected
    endog, exog, groups = _refit_data(model_class is ConditionalPoisson)
    reduced = model_class(endog, exog[:, :1], groups=groups).fit()
    if use_pandas:
        exog = pd.DataFrame(exog, columns=["x1", "x2"])
    model = model_class(endog, exog, groups=groups)

    result = model.fit_regularized(alpha=0.1, refit=True)

    assert isinstance(result, type(reduced))
    assert result.nobs == model.nobs
    assert result.n_groups == 32
    # the second coefficient was set to zero by the penalty
    assert_allclose(result.params, [reduced.params[0], 0], rtol=1e-8)
    assert_allclose(result.bse, [reduced.bse[0], 0], rtol=1e-8)
    assert_allclose(result.cov_params(), np.diag([reduced.bse[0] ** 2, 0]), rtol=1e-8)
    if use_pandas:
        assert list(result.params.index) == ["x1", "x2"]
    # the degrees of freedom of the model are restored
    assert model.df_model == 2
    assert model.df_resid == model.nobs - 2


@pytest.mark.parametrize("model_class", [ConditionalLogit, ConditionalPoisson])
def test_fit_regularized_refit_all_selected(model_class):
    # with a small penalty, the refit is the fit of the model
    endog, exog, groups = _refit_data(model_class is ConditionalPoisson)
    model = model_class(endog, exog, groups=groups)
    expected = model.fit()

    result = model.fit_regularized(alpha=1e-4, refit=True)

    assert_allclose(result.params, expected.params, rtol=1e-8)
    assert_allclose(result.bse, expected.bse, rtol=1e-8)
    assert_allclose(result.llf, expected.llf, rtol=1e-10)
    # the summary of the refit has the sizes of the groups
    top = {row[2].strip(): row[3] for row in result.summary().tables[0].data}
    assert top["Min group size:"] == "3"
    assert top["Max group size:"] == "8"
    assert top["Mean group size:"] == "5.0"
    assert int(top["No. groups:"]) == 32


@pytest.mark.parametrize("model_class", [ConditionalLogit, ConditionalPoisson])
def test_fit_regularized_refit_none_selected(model_class):
    from statsmodels.tools.sm_exceptions import ConvergenceWarning

    endog, exog, groups = _refit_data(model_class is ConditionalPoisson)
    model = model_class(endog, exog, groups=groups)

    # the refit of a model without variables does not iterate
    with pytest.warns(ConvergenceWarning):
        result = model.fit_regularized(alpha=10, refit=True)

    assert_allclose(result.params, [0, 0])
    assert_allclose(result.bse, [0, 0])
    assert result.nobs == model.nobs


def test_fit_regularized_invalid_method():
    rs = np.random.RandomState(3423948)
    n = 200
    groups = np.kron(np.arange(10), np.ones(n // 10))
    x = rs.normal(size=(n, 2))
    y = (rs.uniform(size=n) < 0.5).astype(int)

    model = ConditionalLogit(y, x, groups=groups)
    with pytest.raises(ValueError, match="method"):
        model.fit_regularized(method="not-a-method")


def _check_elastic_net_optimality(model, params, alpha, L1_wt):
    # The elastic net estimates minimize
    # -loglike / nobs + alpha * ((1 - L1_wt) * |params|^2 / 2 + L1_wt * |params|_1)
    # with nobs the number of observations of the groups that are used. The
    # smooth part of the gradient is minus the sub-gradient of the L1 penalty
    # at the minimum.
    alpha = np.broadcast_to(np.asarray(alpha, dtype=float), params.shape)
    grad = model.score(params) / model.nobs - alpha * (1 - L1_wt) * params
    nonzero = params != 0
    # The terms of the gradient are of the order of the penalty weight, atol
    # is a tolerance of the one-dimensional optimizer relative to that scale.
    assert_allclose(
        grad[nonzero],
        alpha[nonzero] * L1_wt * np.sign(params[nonzero]),
        rtol=1e-6,
        atol=1e-8,
    )
    assert np.all(np.abs(grad[~nonzero]) <= alpha[~nonzero] * L1_wt + 1e-8)


@pytest.mark.parametrize(
    "model_class, L1_wt, alpha, n_zero",
    [
        (ConditionalLogit, 0.0, 0.1, 0),
        (ConditionalLogit, 0.5, 0.1, 1),
        (ConditionalLogit, 1.0, 0.1, 1),
        (ConditionalLogit, 1.0, [0.02, 0.1], 1),
        (ConditionalLogit, 1.0, 0.2, 2),
        (ConditionalPoisson, 0.0, [0.02, 0.1], 0),
        (ConditionalPoisson, 0.5, 0.1, 0),
        (ConditionalPoisson, 1.0, 0.1, 0),
        (ConditionalPoisson, 1.0, 0.2, 0),
    ],
)
def test_fit_regularized_optimality(model_class, L1_wt, alpha, n_zero):
    count = model_class is ConditionalPoisson
    endog, exog, groups, offset = _simulate_grouped(count, 77)
    model = model_class(endog, exog, groups=groups, offset=offset)

    result = model.fit_regularized(alpha=alpha, L1_wt=L1_wt)

    params = np.asarray(result.params)
    assert np.sum(params == 0) == n_zero
    _check_elastic_net_optimality(model, params, alpha, L1_wt)


def test_fit_regularized_dropped_groups():
    # Groups without counts are dropped and do not count in the number of
    # observations that scales the log-likelihood
    endog, exog, groups, _ = _simulate_grouped(True, 77)
    endog = np.r_[endog, [0, 0, 0]]
    exog = np.vstack([exog, [[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]])
    groups = np.r_[groups, [99, 99, 99]]

    with pytest.warns(ModelWarning, match="Dropped 1 groups and 3 observations"):
        model = ConditionalPoisson(endog, exog, groups=groups)
    assert model.nobs == len(endog) - 3
    with pytest.warns(ModelWarning, match="Dropped 1 groups and 3 observations"):
        result = model.fit_regularized(alpha=0.1, L1_wt=0.5)

    _check_elastic_net_optimality(model, np.asarray(result.params), 0.1, 0.5)


@pytest.mark.parametrize("model_class", [ConditionalLogit, ConditionalPoisson])
def test_fit_regularized_no_penalty(model_class):
    count = model_class is ConditionalPoisson
    endog, exog, groups, _ = _simulate_grouped(count, 4091)
    model = model_class(endog, exog, groups=groups)

    result = model.fit(method="newton", tol=1e-12)
    result_reg = model.fit_regularized(alpha=0, start_params=[0.1, -0.1])

    assert_allclose(result_reg.params, result.params, rtol=1e-5)
    assert result_reg.converged


def gen_mnlogit(n):

    rs = np.random.RandomState(235)

    g = np.kron(np.ones(5), np.arange(n // 5))
    x1 = rs.normal(size=n)
    x2 = rs.normal(size=n)
    xm = np.concatenate((x1[:, None], x2[:, None]), axis=1)
    pa = np.array([[0, 1, -1], [0, 2, -1]])
    lpr = np.dot(xm, pa)
    pr = np.exp(lpr)
    pr /= pr.sum(1)[:, None]
    cpr = pr.cumsum(1)
    y = 2 * np.ones(n)
    u = rs.uniform(size=n)
    y[u < cpr[:, 2]] = 2
    y[u < cpr[:, 1]] = 1
    y[u < cpr[:, 0]] = 0

    df = pd.DataFrame({"y": y, "x1": x1, "x2": x2, "g": g})
    return df, rs


def test_conditional_mnlogit_grad():
    df, rs = gen_mnlogit(90)
    model = ConditionalMNLogit.from_formula("y ~ 0 + x1 + x2", groups="g", data=df)

    # Compare the gradients to numeric gradients
    for _ in range(5):
        za = rs.normal(size=4)
        grad = model.score(za)
        ngrad = approx_fprime(za, model.loglike)
        assert_allclose(grad, ngrad, rtol=1e-5, atol=1e-3)


def test_conditional_mnlogit_2d():

    df, rs = gen_mnlogit(90)
    model = ConditionalMNLogit.from_formula("y ~ 0 + x1 + x2", groups="g", data=df)
    result = model.fit(rng=rs)

    # Regression tests
    assert_allclose(
        result.params,
        np.asarray([[0.75592035, -1.58565494], [1.82919869, -1.32594231]]),
        rtol=1e-5,
        atol=1e-5,
    )
    assert_allclose(
        result.bse,
        np.asarray([[0.68099698, 0.65190315], [0.70142727, 0.59653771]]),
        rtol=1e-5,
        atol=1e-5,
    )


def test_conditional_mnlogit_3d():
    df, rs = gen_mnlogit(90)
    df["x3"] = rs.normal(size=df.shape[0])
    model = ConditionalMNLogit.from_formula("y ~ 0 + x1 + x2 + x3", groups="g", data=df)
    result = model.fit(rng=rs)

    # Regression tests
    assert_allclose(
        result.params,
        np.asarray(
            [[0.729629, -1.633673], [1.879019, -1.327163], [-0.114124, -0.109378]]
        ),
        atol=1e-5,
        rtol=1e-5,
    )

    assert_allclose(
        result.bse,
        np.asarray([[0.682965, 0.672947], [0.722631, 0.60472], [0.42401, 0.33663]]),
        atol=1e-5,
        rtol=1e-5,
    )

    # Smoke test
    result.summary()


def test_conditional_df_and_k_params(conditional_model):
    # The groups are conditioned out, so k_params and df_model count only the
    # coefficients of exog, (k_cat - 1) times for ConditionalMNLogit
    model = conditional_model
    k_params = _conditional_start_params(model).size
    assert model.k_params == k_params
    assert model.df_model == k_params
    assert model.df_resid == model.nobs - k_params


@pytest.mark.parametrize("formula", ["y ~ 0 + x1 + x2", "y ~ 0 + x1 + x2 + x3"])
def test_conditional_mnlogit_information_criteria(formula):
    # The model has no intercepts, so the information criteria count the
    # exog.shape[1] * (k_cat - 1) estimated parameters
    df, rs = gen_mnlogit(90)
    df["x3"] = rs.normal(size=df.shape[0])
    model = ConditionalMNLogit.from_formula(formula, groups="g", data=df)
    result = model.fit(rng=rs)

    k_params = result.params.size
    assert k_params == model.exog.shape[1] * (model.k_cat - 1)
    assert result.df_model == k_params
    assert result.df_resid == result.nobs - k_params
    aic = -2 * result.llf + 2 * k_params
    bic = -2 * result.llf + k_params * np.log(result.nobs)
    assert_allclose(result.aic, aic, rtol=1e-13)
    assert_allclose(result.bic, bic, rtol=1e-13)
    assert_allclose(result.info_criteria("aic"), aic, rtol=1e-13)
    assert_allclose(result.info_criteria("bic"), bic, rtol=1e-13)
    assert_allclose(result.info_criteria("aic", dk_params=1), aic + 2, rtol=1e-13)


def test_conditional_mnlogit_pairs():
    # In a pair of members with different categories a and b, the conditional
    # probability of the observed assignment is
    # exp(x1 b_a + x2 b_b) / (exp(x1 b_a + x2 b_b) + exp(x1 b_b + x2 b_a))
    rng = np.random.default_rng(6112)
    n_pairs = 40
    first = rng.integers(0, 3, size=n_pairs)
    second = (first + rng.integers(1, 3, size=n_pairs)) % 3
    endog = np.column_stack([first, second]).ravel()
    exog = rng.normal(size=(2 * n_pairs, 2))
    groups = np.repeat(np.arange(n_pairs), 2)
    model = ConditionalMNLogit(endog, exog, groups=groups)

    for params in [np.zeros((2, 2)), np.array([[0.5, -0.4], [1.0, 0.3]])]:
        # the coefficients of category 0 are zero
        coefs = np.column_stack([np.zeros(2), params])
        lin = exog @ coefs
        x1_a = lin[0::2][np.arange(n_pairs), first]
        x2_b = lin[1::2][np.arange(n_pairs), second]
        x1_b = lin[0::2][np.arange(n_pairs), second]
        x2_a = lin[1::2][np.arange(n_pairs), first]
        llf = np.sum((x1_a + x2_b) - np.logaddexp(x1_a + x2_b, x1_b + x2_a))
        assert_allclose(model.loglike(params.ravel()), llf, rtol=1e-12)
        ngrad = approx_fprime(params.ravel(), model.loglike, centered=True)
        assert_allclose(model.score(params.ravel()), ngrad, rtol=1e-6, atol=1e-8)


def test_conditional_mnlogit_two_categories():
    # With two categories, the model is the conditional logit
    endog, exog, groups, _ = _simulate_grouped(False, 5150, n_groups=15)
    model_logit = ConditionalLogit(endog, exog, groups=groups)
    model = ConditionalMNLogit(endog, exog, groups=groups)

    for params in [np.zeros(2), np.array([0.7, -0.3]), np.array([-0.2, 1.1])]:
        assert_allclose(model.loglike(params), model_logit.loglike(params), rtol=1e-10)
        assert_allclose(model.score(params), model_logit.score(params), rtol=1e-8)

    result_logit = model_logit.fit(method="newton", tol=1e-12)
    result = model.fit(start_params=np.zeros(2), method="newton", tol=1e-12)
    assert result.params.shape == (2, 1)
    assert_allclose(result.params.ravel(), result_logit.params, rtol=1e-6)
    assert_allclose(result.bse.ravel(), result_logit.bse, rtol=1e-4)
    assert_allclose(result.llf, result_logit.llf, rtol=1e-10)


def test_conditional_mnlogit_repeated_categories():
    # Given the number of members in each category, a group has one outcome for
    # each distinct arrangement of the categories. The group sizes differ, and
    # the categories occur between zero and three times in a group.
    groups = np.repeat([0, 1, 2, 3], [3, 4, 5, 4])
    endog = np.array([0, 1, 2, 2, 0, 2, 1, 1, 0, 1, 1, 2, 0, 0, 2, 0])
    exog = np.random.default_rng(20261229).standard_normal((endog.size, 2))
    model = ConditionalMNLogit(endog, exog, groups=groups)

    # Without effects all arrangements are equally likely. Their numbers are
    # 3! / (1! 1! 1!), 4! / (1! 1! 2!), 5! / (1! 3! 1!) and 4! / (3! 0! 1!).
    assert_allclose(
        model.loglike(np.zeros(4)), -np.log([6, 12, 20, 4]).sum(), rtol=1e-12
    )

    params = np.array([[0.4, -0.7], [1.1, 0.2]])
    linpred = exog @ np.column_stack([np.zeros(2), params])
    expected = 0.0
    for group in range(4):
        rows = np.flatnonzero(groups == group)
        outcomes = np.array(sorted(set(permutations(endog[rows].tolist()))))
        totals = linpred[rows, outcomes].sum(1)
        expected += linpred[rows, endog[rows]].sum() - logsumexp(totals)
    assert_allclose(model.loglike(params.ravel()), expected, rtol=1e-12)


@pytest.mark.parametrize(
    "rng",
    [0, np.random.RandomState(0), np.random.default_rng(0)],
    ids=["int", "randomstate", "generator"],
)
def test_conditional_mnlogit_fit_rng_types(recwarn, rng):
    # GH: fit() used to special-case rng=None with an unconditional
    # FutureWarning and global np.random state instead of routing
    # through check_random_state like every other rng-accepting
    # function, so the default call emitted a warning that no other
    # canonical rng parameter does.
    df, _ = gen_mnlogit(60)
    model = ConditionalMNLogit.from_formula("y ~ 0 + x1 + x2", groups="g", data=df)
    model.fit(rng=rng, disp=False)
    future_warnings = [w for w in recwarn.list if issubclass(w.category, FutureWarning)]
    assert not future_warnings, [str(w.message) for w in future_warnings]


@pytest.mark.singleton_randomstate
def test_conditional_mnlogit_fit_warn():
    # GH: fit() used to special-case rng=None with an unconditional
    # FutureWarning and global np.random state instead of routing
    # through check_random_state like every other rng-accepting
    # function, so the default call emitted a warning that no other
    # canonical rng parameter does.
    df, _ = gen_mnlogit(60)
    model = ConditionalMNLogit.from_formula("y ~ 0 + x1 + x2", groups="g", data=df)
    # The warning names the rng keyword, not a nonexistent generator keyword
    match = "When start_params is not specified,.* using the ``rng`` keyword"
    with pytest.warns(FutureWarning, match=match):
        model.fit(rng=None, disp=False)


def test_conditional_mnlogit_fit_rng_reproducible():
    df, _ = gen_mnlogit(60)
    model = ConditionalMNLogit.from_formula("y ~ 0 + x1 + x2", groups="g", data=df)
    res1 = model.fit(rng=0, disp=False)
    res2 = model.fit(rng=0, disp=False)
    assert_allclose(res1.params, res2.params)


@pytest.mark.parametrize(
    "model_class, kind", [(ConditionalLogit, "Logit"), (ConditionalPoisson, "Poisson")]
)
@pytest.mark.parametrize("remove_data", [False, True], ids=["data", "no-data"])
def test_summary_title(model_class, kind, remove_data):
    # The title of the summary names the model
    count = model_class is ConditionalPoisson
    rng = np.random.default_rng(31)
    groups = np.repeat(np.arange(8), 4)
    exog = rng.normal(size=(len(groups), 2))
    eta = 0.5 * exog[:, 0] + rng.normal(size=8)[groups]
    if count:
        endog = rng.poisson(np.exp(eta))
        endog[::4] += 1
    else:
        endog = rng.binomial(1, 1 / (1 + np.exp(-eta)))
        endog[::4] = 0
        endog[1::4] = 1
    result = model_class(endog, exog, groups=groups).fit()
    if remove_data:
        result.remove_data()

    summary = result.summary()

    assert summary.tables[0].title == f"Conditional {kind} Model Regression Results"
    assert summary.as_text().lstrip().startswith(f"Conditional {kind} Model")
    assert summary.tables[0].data[1][1].strip() == model_class.__name__
    assert result.summary(title="Title").tables[0].title == "Title"


def test_skip_hessian():
    y = np.r_[0, 1, 0, 1, 0, 1, 0, 1, 1, 1]
    g = np.r_[0, 0, 0, 1, 1, 1, 2, 2, 2, 2]

    x = np.r_[0, 1, 0, 0, 1, 1, 0, 0, 1, 0]
    x = x[:, None]

    model = ConditionalLogit(y, x, groups=g)
    result_no_hess = model.fit(skip_hessian=True)
    result_hess = model.fit(skip_hessian=False)
    assert result_no_hess.normalized_cov_params is None
    assert isinstance(result_hess.normalized_cov_params, np.ndarray)


def _data_with_missing(count):
    """12 groups of 6 rows, with missing values in rows 3, 17 and 40"""
    rng = np.random.default_rng(5)
    n_groups, size = 12, 6
    groups = np.repeat(np.arange(n_groups), size)
    exog = rng.normal(size=(len(groups), 2))
    offset = rng.normal(scale=0.5, size=len(groups))
    eta = exog @ [0.6, -0.4] + offset + rng.normal(size=n_groups)[groups]
    if count:
        endog = rng.poisson(np.exp(eta)).astype(float)
        endog[1::size] = np.maximum(endog[1::size], 1)
    else:
        endog = rng.binomial(1, 1 / (1 + np.exp(-eta))).astype(float)
        endog[::size] = 0
        endog[1::size] = 1
    endog[40] = np.nan
    exog[3, 0] = np.nan
    exog[17, 1] = np.nan
    return endog, exog, groups, offset


@pytest.mark.parametrize("use_pandas", [False, True], ids=["numpy", "pandas"])
@pytest.mark.parametrize("model_class", [ConditionalLogit, ConditionalPoisson])
def test_missing_drop(model_class, use_pandas):
    # The rows with missing values in endog, exog or offset are dropped
    endog, exog, groups, offset = _data_with_missing(model_class is ConditionalPoisson)
    offset[8] = np.nan
    keep = ~(np.isnan(endog) | np.isnan(exog).any(1) | np.isnan(offset))
    assert keep.sum() == len(endog) - 4
    expected = model_class(
        endog[keep], exog[keep], groups=groups[keep], offset=offset[keep]
    )

    if use_pandas:
        endog = pd.Series(endog, name="y")
        exog = pd.DataFrame(exog, columns=["x1", "x2"])
        groups = pd.Series(groups)
        offset = pd.Series(offset)
    model = model_class(endog, exog, groups=groups, offset=offset, missing="drop")

    assert model.nobs == expected.nobs
    assert model.nobs == keep.sum()
    for params in [np.zeros(2), np.array([0.3, -0.2])]:
        assert_allclose(model.loglike(params), expected.loglike(params), rtol=1e-12)
        assert_allclose(model.score(params), expected.score(params), rtol=1e-12)
    result = model.fit(method="newton")
    result_expected = expected.fit(method="newton")
    assert_allclose(result.params, result_expected.params, rtol=1e-10)
    assert_allclose(result.bse, result_expected.bse, rtol=1e-10)


@pytest.mark.parametrize("model_class", [ConditionalLogit, ConditionalPoisson])
def test_formula_missing(model_class):
    # from_formula drops the rows with missing values by default; the groups
    # of these rows are dropped as well
    endog, exog, groups, offset = _data_with_missing(model_class is ConditionalPoisson)
    data = pd.DataFrame(
        {"y": endog, "x1": exog[:, 0], "x2": exog[:, 1], "g": groups, "off": offset}
    )
    complete = data.dropna()
    assert len(complete) == len(data) - 3
    formula = "y ~ 0 + x1 + x2"
    expected = model_class.from_formula(
        formula, complete, groups="g", offset=complete["off"]
    )

    for groups_arg in ["g", data["g"].to_numpy()]:
        model = model_class.from_formula(
            formula, data, groups=groups_arg, offset=data["off"]
        )
        assert model.nobs == expected.nobs
        params = np.array([0.3, -0.2])
        assert_allclose(model.loglike(params), expected.loglike(params), rtol=1e-12)
        result = model.fit(method="newton")
        result_expected = expected.fit(method="newton")
        assert_allclose(result.params, result_expected.params, rtol=1e-10)
        assert_allclose(result.bse, result_expected.bse, rtol=1e-10)


def test_missing_groups_length():
    # groups must have one value per row, also when the missing values are
    # dropped. With a formula, the length is that of the data.
    endog, exog, groups, _ = _data_with_missing(False)
    with pytest.raises(ValueError, match="same dimensions"):
        ConditionalLogit(endog, exog, groups=groups[:-1], missing="drop")

    data = pd.DataFrame({"y": endog, "x1": exog[:, 0], "x2": exog[:, 1]})
    with pytest.raises(ValueError, match="mismatch"):
        ConditionalLogit.from_formula("y ~ 0 + x1 + x2", data, groups=groups[:-1])


@pytest.mark.parametrize("convert", [list, tuple], ids=["list", "tuple"])
@pytest.mark.parametrize("model_class", [ConditionalLogit, ConditionalPoisson])
def test_array_like_inputs(model_class, convert):
    # endog, exog, groups, offset and params are array_like
    endog, exog, groups, offset = _data_with_missing(model_class is ConditionalPoisson)
    exog[3, 0] = exog[17, 1] = 0.1
    endog[40] = endog[41]
    expected = model_class(endog, exog, groups=groups, offset=offset)

    model = model_class(
        convert(endog),
        [convert(row) for row in exog],
        groups=convert(groups),
        offset=convert(offset),
    )

    params = [0.3, -0.2]
    assert_allclose(model.loglike(params), expected.loglike(params), rtol=1e-12)
    assert_allclose(model.score(params), expected.score(params), rtol=1e-12)
    assert_allclose(model.hessian(params), expected.hessian(params), rtol=1e-12)
    result = model.fit(method="newton")
    result_expected = expected.fit(method="newton")
    assert_allclose(result.params, result_expected.params, rtol=1e-10)
    assert_allclose(result.bse, result_expected.bse, rtol=1e-10)


@pytest.mark.parametrize("model_class", [ConditionalLogit, ConditionalPoisson])
def test_array_like_missing_drop(model_class):
    endog, exog, groups, offset = _data_with_missing(model_class is ConditionalPoisson)
    keep = ~(np.isnan(endog) | np.isnan(exog).any(1))
    expected = model_class(
        endog[keep], exog[keep], groups=groups[keep], offset=offset[keep]
    )

    model = model_class(
        endog.tolist(),
        exog.tolist(),
        groups=groups.tolist(),
        offset=offset.tolist(),
        missing="drop",
    )

    params = np.array([0.3, -0.2])
    assert model.nobs == expected.nobs
    assert_allclose(model.loglike(params), expected.loglike(params), rtol=1e-12)


@pytest.mark.parametrize("model_class", [ConditionalLogit, ConditionalPoisson])
def test_string_groups(model_class):
    # the codes of the groups are not converted to float
    endog, exog, groups, _ = _data_with_missing(model_class is ConditionalPoisson)
    exog[3, 0] = exog[17, 1] = 0.1
    endog[40] = endog[41]
    expected = model_class(endog, exog, groups=groups)

    labels = [f"group {g}" for g in groups]
    model = model_class(endog, exog, groups=labels)

    params = np.array([0.3, -0.2])
    assert model.nobs == expected.nobs
    assert_allclose(model.loglike(params), expected.loglike(params), rtol=1e-12)


@pytest.mark.parametrize("model_class", [ConditionalLogit, ConditionalPoisson])
def test_offset_none(model_class):
    # offset=None is the same as no offset, also in the elastic net
    endog, exog, groups, _ = _data_with_missing(model_class is ConditionalPoisson)
    endog, exog = endog[:36], exog[:36]
    exog[3, 0] = exog[17, 1] = 0.1
    expected = model_class(endog, exog, groups=groups[:36])
    model = model_class(endog, exog, groups=groups[:36], offset=None)

    params = np.array([0.3, -0.2])
    assert_allclose(model.loglike(params), expected.loglike(params), rtol=1e-12)
    assert_allclose(model.score(params), expected.score(params), rtol=1e-12)
    result = model.fit_regularized(alpha=0.05)
    result_expected = expected.fit_regularized(alpha=0.05)
    assert_allclose(result.params, result_expected.params, rtol=1e-10)


@pytest.mark.parametrize("model_class", [ConditionalLogit, ConditionalPoisson])
def test_offset_dimension(model_class):
    # a column is accepted, an array with more than one column is not
    endog, exog, groups, offset = _data_with_missing(model_class is ConditionalPoisson)
    exog[3, 0] = exog[17, 1] = 0.1
    endog[40] = endog[41]
    expected = model_class(endog, exog, groups=groups, offset=offset)

    model = model_class(endog, exog, groups=groups, offset=offset[:, None])

    params = np.array([0.3, -0.2])
    assert_allclose(model.loglike(params), expected.loglike(params), rtol=1e-12)
    with pytest.raises(ValueError, match="offset"):
        model_class(
            endog, exog, groups=groups, offset=np.column_stack([offset, offset])
        )


def test_conditional_mnlogit_missing_drop():
    endog, exog, groups, _ = _data_with_missing(False)
    # endog must be integer, it has no missing values
    endog = np.nan_to_num(endog).astype(int)
    keep = ~np.isnan(exog).any(1)
    expected = ConditionalMNLogit(endog[keep], exog[keep], groups=groups[keep])
    model = ConditionalMNLogit(endog, exog, groups=groups, missing="drop")

    params = np.array([0.4, -0.3])
    assert_allclose(model.loglike(params), expected.loglike(params), rtol=1e-12)
    assert_allclose(model.score(params), expected.score(params), rtol=1e-12)


def _fit_conditional_logit_for_summary():
    y = np.r_[0, 1, 0, 1, 0, 1, 0, 1, 1, 1]
    g = np.r_[0, 0, 0, 1, 1, 1, 2, 2, 2, 2]
    x1 = np.r_[0, 1, 0, 0, 1, 1, 0, 0, 1, 0]
    x2 = np.r_[0, 0, 1, 0, 0, 1, 0, 1, 1, 1]
    x = np.column_stack((x1, x2))
    return ConditionalLogit(y, x, groups=g).fit()


def _fit_conditional_poisson_for_summary():
    y = np.r_[3, 1, 4, 8, 2, 5, 4, 7, 2, 6]
    g = np.r_[0, 0, 0, 1, 1, 1, 2, 2, 2, 2]
    x1 = np.r_[0, 1, 0, 0, 1, 1, 0, 0, 1, 0]
    x2 = np.r_[2, 1, 0, 0, 1, 2, 3, 2, 0, 1]
    x = np.column_stack((x1, x2))
    return ConditionalPoisson(y, x, groups=g).fit()


def _fit_conditional_mnlogit_for_summary():
    df, rs = gen_mnlogit(90)
    model = ConditionalMNLogit.from_formula("y ~ 0 + x1 + x2", groups="g", data=df)
    return model.fit(rng=rs)


@pytest.mark.parametrize(
    "fit_func",
    [
        _fit_conditional_logit_for_summary,
        _fit_conditional_poisson_for_summary,
        _fit_conditional_mnlogit_for_summary,
    ],
    ids=["ConditionalLogit", "ConditionalPoisson", "ConditionalMNLogit"],
)
def test_summary_after_remove_data(fit_func):
    # summary() must still work after remove_data() has been called
    res = fit_func()
    assert isinstance(res.summary(), Summary)
    res.remove_data()
    assert isinstance(res.summary(), Summary)


@pytest.mark.parametrize("model_class", [ConditionalLogit, ConditionalPoisson])
def test_summary_options(model_class):
    count = model_class is ConditionalPoisson
    endog, exog, groups, _ = _simulate_grouped(count, 77)
    result = model_class(endog, exog, groups=groups).fit(method="newton")

    summary = result.summary(
        yname="case", xname=["alpha", "beta"], title="My title", alpha=0.1
    )

    top, coefs = summary.tables
    assert "My title" in summary.as_text()
    left = {row[0].strip(): row[1].strip() for row in top.data}
    right = {row[2].strip(): row[3] for row in top.data}
    assert left["Dep. Variable:"] == "case"
    assert left["Model:"] == model_class.__name__
    assert left["Method:"] == "newton"
    assert_allclose(float(left["Log-Likelihood:"]), result.llf, rtol=1e-4)
    sizes = np.bincount(groups)
    assert int(right["No. Observations:"]) == len(endog)
    assert int(right["No. groups:"]) == len(sizes)
    assert int(right["Min group size:"]) == sizes.min()
    assert int(right["Max group size:"]) == sizes.max()
    assert_allclose(float(right["Mean group size:"]), sizes.mean(), atol=0.05)
    # the confidence interval is the 90 percent interval
    assert [cell.strip() for cell in coefs.data[0][-2:]] == ["[0.05", "0.95]"]
    assert [row[0].strip() for row in coefs.data[1:]] == ["alpha", "beta"]
    printed = np.array([[float(cell) for cell in row[1:]] for row in coefs.data[1:]])
    expected = np.column_stack(
        [
            result.params,
            result.bse,
            result.tvalues,
            result.pvalues,
            result.conf_int(alpha=0.1),
        ]
    )
    assert_allclose(printed, expected, rtol=2e-3, atol=2e-3)


def test_summary_default_title():
    endog, exog, groups, _ = _simulate_grouped(False, 77)
    result = ConditionalLogit(endog, exog, groups=groups).fit()

    summary = result.summary()

    assert summary.as_text().lstrip().startswith("Conditional Logit")
    assert [cell.strip() for cell in summary.tables[1].data[0][-2:]] == [
        "[0.025",
        "0.975]",
    ]


def test_poisson_constant_positive_groups():
    # A group with the same positive count in every period contributes to
    # the conditional likelihood. Such groups were dropped, which changed
    # the estimates. The conditional Poisson MLE equals the slopes of a
    # Poisson regression with a dummy for each group (Hausman, Hall and
    # Griliches, 1984), which uses every group.
    rng = np.random.default_rng(20261207)
    n_groups = 50
    g = np.repeat(np.arange(n_groups), 2)
    post = np.tile([0.0, 1.0], n_groups)
    treat = np.repeat(rng.integers(0, 2, n_groups), 2).astype(float)
    alpha = np.repeat(rng.normal(0.5, 0.5, n_groups), 2)
    y = rng.poisson(np.exp(alpha + 0.2 * post + 0.3 * post * treat))
    x = np.column_stack([post, post * treat])
    # 13 groups have the same positive count twice, 5 groups only zeros
    y_grp = y.reshape(n_groups, 2)
    assert np.sum((y_grp[:, 0] == y_grp[:, 1]) & (y_grp[:, 0] > 0)) == 13
    assert np.sum(y_grp.sum(1) == 0) == 5

    with pytest.warns(ModelWarning, match="5 groups and 10 observations"):
        result = ConditionalPoisson(y, x, groups=g).fit()
    assert result.model.nobs == 90

    dummies = (g[:, None] == np.arange(n_groups)).astype(float)
    result_fe = GLM(
        y, np.column_stack([x, dummies]), family=families.Poisson()
    ).fit(tol=1e-12)
    params_fe = result_fe.params[:2]
    # the conditional score vanishes at the fixed-effects estimates; atol
    # because the score is zero there, its terms are of the order of the
    # counts
    assert_allclose(result.model.score(params_fe), 0, atol=1e-8)
    assert_allclose(result.params, params_fe, rtol=1e-4)
    assert_allclose(result.bse, result_fe.bse[:2], rtol=1e-4)


ALL_CONDITIONAL_MODELS = [ConditionalLogit, ConditionalPoisson, ConditionalMNLogit]


@pytest.mark.parametrize("model_class", ALL_CONDITIONAL_MODELS)
def test_groups_required(model_class):
    endog = np.array([0, 1, 1, 0, 1, 0])
    exog = np.linspace(-1, 1, 6)[:, None]
    with pytest.raises(ValueError, match="groups"):
        model_class(endog, exog)

    data = pd.DataFrame({"y": endog, "x": exog[:, 0]})
    with pytest.raises(ValueError, match="groups"):
        model_class.from_formula("y ~ 0 + x", data=data)


@pytest.mark.parametrize("model_class", ALL_CONDITIONAL_MODELS)
@pytest.mark.parametrize(
    "n_groups, n_exog, match",
    [(5, 6, "same dimensions"), (6, 5, "leading dimension"), (7, 6, "same dimensions")],
)
def test_dimension_mismatch(model_class, n_groups, n_exog, match):
    endog = np.array([0, 1, 1, 0, 1, 0])
    groups = np.arange(n_groups) // 2
    exog = np.linspace(-1, 1, n_exog)[:, None]
    with pytest.raises(ValueError, match=match):
        model_class(endog, exog, groups=groups)


@pytest.mark.parametrize("model_class", ALL_CONDITIONAL_MODELS)
def test_intercept_not_allowed(model_class):
    endog = np.array([0, 1, 1, 0, 1, 0])
    groups = np.repeat([0, 1], 3)
    exog = np.column_stack([np.ones(6), [0.3, -0.2, 1.0, 0.5, 0.1, -0.7]])
    with pytest.raises(ValueError, match="intercept"):
        model_class(endog, exog, groups=groups)

    # a formula with an intercept warns, and then fails like the array
    data = pd.DataFrame({"y": endog, "x": exog[:, 1], "g": groups})
    with pytest.warns(ModelWarning, match="intercept"):
        with pytest.raises(ValueError, match="intercept"):
            model_class.from_formula("y ~ x", groups="g", data=data)


@pytest.mark.parametrize(
    "codes, missing",
    [([1, 2, 3], r"\[0\]"), ([0, 2, 3], r"\[1\]"), ([1, 3], r"\[0, 2\]")],
    ids=["from-1", "gap", "two"],
)
def test_conditional_mnlogit_unobserved_code(codes, missing):
    # the coefficients of an unobserved category are not identified
    rng = np.random.default_rng(2231)
    groups = np.repeat(np.arange(30), 4)
    endog = rng.choice(codes, size=120)
    exog = rng.standard_normal((120, 2))
    msg = f"no such observation of {missing}"
    with pytest.raises(ValueError, match=msg):
        ConditionalMNLogit(endog, exog, groups=groups)


def test_conditional_mnlogit_code_only_in_dropped_groups():
    # category 2 is only in a group without variation, which is not used
    rng = np.random.default_rng(2232)
    groups = np.repeat(np.arange(4), 3)
    endog = np.array([0, 1, 0, 1, 1, 0, 2, 2, 2, 0, 0, 1])
    exog = rng.standard_normal((12, 2))
    with pytest.raises(ValueError, match=r"no such observation of \[2\]"):
        with pytest.warns(ModelWarning, match="Dropped 1 groups"):
            ConditionalMNLogit(endog, exog, groups=groups)


@pytest.mark.parametrize("shift", [0.5, -1e-9])
def test_conditional_mnlogit_non_integer_code(shift):
    # the codes were truncated, 1.5 was read as category 1
    rng = np.random.default_rng(2233)
    groups = np.repeat(np.arange(30), 4)
    endog = rng.integers(0, 3, size=120).astype(float)
    exog = rng.standard_normal((120, 2))
    endog[endog == 1] += shift
    with pytest.raises(ValueError, match="endog must be coded as 0, 1"):
        ConditionalMNLogit(endog, exog, groups=groups)


def test_conditional_poisson_negative_endog():
    exog = np.array([0.3, -0.2, 1.0, 0.5, 0.1, -0.7])[:, None]
    groups = np.repeat([0, 1], 3)
    with pytest.raises(ValueError, match="endog must be counts"):
        ConditionalPoisson(np.array([-1, 0, 2, 0, 1, 0]), exog, groups=groups)


def test_logit_endog_coding():
    exog = np.array([0.3, -0.2, 1.0, 0.5, 0.1, -0.7])[:, None]
    groups = np.repeat([0, 1], 3)
    # 1 and 2 instead of 0 and 1
    with pytest.raises(ValueError, match="coded as 0, 1"):
        ConditionalLogit(np.array([1, 2, 1, 2, 2, 1]), exog, groups=groups)


def test_conditional_mnlogit_negative_endog():
    exog = np.array([0.3, -0.2, 1.0, 0.5, 0.1, -0.7])[:, None]
    groups = np.repeat([0, 1], 3)
    with pytest.raises(ValueError, match="negative"):
        ConditionalMNLogit(np.array([-1, 0, 1, 0, 1, 0]), exog, groups=groups)


@pytest.mark.parametrize("model_class", [ConditionalLogit, ConditionalPoisson])
def test_missing_raise(model_class):
    from statsmodels.tools.sm_exceptions import MissingDataError

    endog = np.array([0, 1, 1, 0, 1, 0])
    groups = np.repeat([0, 1], 3)
    exog = np.array([0.3, -0.2, np.nan, 0.5, 0.1, -0.7])[:, None]
    with pytest.raises(MissingDataError, match="NaN"):
        model_class(endog, exog, groups=groups, missing="raise")


@pytest.mark.parametrize(
    "model_class, nobs, msg",
    [
        (ConditionalLogit, 6, "2 groups and 6 observations for having no within"),
        (ConditionalMNLogit, 6, "2 groups and 6 observations for having no within"),
        (ConditionalPoisson, 9, "1 groups and 3 observations for having only zero"),
    ],
)
def test_drop_groups(model_class, nobs, msg):
    # A group with a constant positive endog contributes only to the
    # conditional Poisson likelihood, a group of zeros to none of them
    endog = np.array([1, 1, 1, 0, 0, 0, 0, 1, 0, 1, 0, 1], dtype=float)
    groups = np.repeat(np.arange(4), 3)
    exog = np.random.default_rng(11553).normal(size=(12, 1))
    with pytest.warns(ModelWarning, match=f"^Dropped {msg}"):
        model = model_class(endog, exog, groups=groups)
    assert model.nobs == nobs


@pytest.mark.parametrize("model_class", [ConditionalLogit, ConditionalPoisson])
def test_t_test(model_class):
    # raised because the results do not have df_resid
    rng = np.random.default_rng(12620)
    exog = pd.DataFrame(rng.normal(size=(60, 2)), columns=["x1", "x2"])
    endog = pd.Series(np.tile([0, 1, 1], 20))
    res = model_class(endog, exog, groups=np.repeat(np.arange(20), 3)).fit(disp=False)
    for restriction in (np.eye(2), "x1 = 0, x2 = 0"):
        test = res.t_test(restriction)
        assert test.distribution == "norm"
        assert_allclose(test.effect, res.params)
        assert_allclose(test.sd, res.bse)
        assert_allclose(test.statistic, res.tvalues)
        assert_allclose(test.pvalue, res.pvalues)
        assert_allclose(test.conf_int(), res.conf_int())
    test = res.t_test("x1 = x2", future_shape=True)
    wald = res.wald_test("x1 = x2", scalar=True)
    assert_allclose(test.statistic**2, wald.statistic)
    assert_allclose(test.pvalue, wald.pvalue)


def _conditional_mnlogit_pairs(k_exog, convert=np.asarray):
    # With two members in each group, the conditional multinomial logit is a
    # Logit for the order of the pair. The regressors of the coefficients of
    # category j are the differences of exog, for pairs with a member in j.
    rng = np.random.default_rng(20261228)
    n_pairs, k_cat = 400, 3
    # different scales, so that the standard errors differ
    exog = rng.normal(size=(2 * n_pairs, k_exog)) * np.arange(1, k_exog + 1)
    first = rng.integers(0, k_cat, size=n_pairs)
    second = (first + rng.integers(1, k_cat, size=n_pairs)) % k_cat
    endog = np.column_stack([first, second]).ravel()
    groups = np.repeat(np.arange(n_pairs), 2)
    sign = (first[:, None] == np.arange(1, k_cat)).astype(float)
    sign -= second[:, None] == np.arange(1, k_cat)
    diff = exog[0::2] - exog[1::2]
    # by category and then by column of exog
    exog_logit = np.column_stack([diff * s[:, None] for s in sign.T])
    # Logit needs both outcomes, reverse the order of every other pair
    y = np.arange(n_pairs) % 2
    res_logit = Logit(y, exog_logit * (2 * y - 1)[:, None]).fit(disp=0, tol=1e-12)

    model = ConditionalMNLogit(convert(endog), convert(exog), groups=groups)
    params = np.zeros(k_exog * (k_cat - 1))
    res = model.fit(start_params=params, method="newton", tol=1e-12, disp=0)
    return res, res_logit


@pytest.mark.parametrize("k_exog", [1, 2, 3])
def test_conditional_mnlogit_inference_logit(k_exog):
    # the standard errors were assigned to the wrong parameters
    res, res_logit = _conditional_mnlogit_pairs(k_exog)
    # the Hessian of the conditional model is numerical
    tol = {"rtol": 1e-5, "atol": 1e-8}
    for name in ("params", "bse", "tvalues", "pvalues"):
        value = getattr(res, name)
        assert value.shape == (k_exog, 2)
        assert_allclose(value.ravel("F"), getattr(res_logit, name), **tol)
    assert_allclose(res.cov_params(), res_logit.cov_params(), **tol)
    assert_allclose(res.conf_int().reshape(-1, 2), res_logit.conf_int(), **tol)

    # these raised for all hypotheses
    r_matrix = np.eye(2 * k_exog)[:2]
    for hypothesis in (r_matrix, r_matrix[:1] - r_matrix[1:]):
        tt = res.t_test(hypothesis, future_shape=True)
        tt_logit = res_logit.t_test(hypothesis, future_shape=True)
        for name in ("effect", "sd", "tvalue", "pvalue"):
            assert_allclose(getattr(tt, name), getattr(tt_logit, name), **tol)
        for use_f in (False, True):
            wt = res.wald_test(hypothesis, use_f=use_f)
            wt_logit = res_logit.wald_test(hypothesis, use_f=use_f)
            assert_allclose(wt.statistic, wt_logit.statistic, **tol)
    by_name = res.t_test("y2_x1 = y1_x1", future_shape=True)
    contrast = np.zeros(2 * k_exog)
    contrast[[0, k_exog]] = -1, 1
    by_array = res.t_test(contrast, future_shape=True)
    assert_allclose(by_name.tvalue, by_array.tvalue, rtol=1e-12)


def test_conditional_mnlogit_labels():
    def convert(x):
        if x.ndim == 1:
            return pd.Series(x, name="choice")
        return pd.DataFrame(x, columns=["a", "b"])

    res, res_logit = _conditional_mnlogit_pairs(2, convert)
    names = [("1", "a"), ("1", "b"), ("2", "a"), ("2", "b")]
    cov = res.cov_params()
    assert list(cov.index) == list(cov.columns) == names
    assert cov.index.names == ["choice", None]
    # conf_int raised a ValueError
    conf_int = res.conf_int()
    assert list(conf_int.index) == names
    assert list(conf_int.columns) == ["lower", "upper"]
    assert_allclose(conf_int, res_logit.conf_int(), rtol=1e-5, atol=1e-8)
    assert list(res.fittedvalues.columns) == [1, 2]
    effect = res.t_test("y2_a = 0", future_shape=True).effect
    assert_allclose(effect, res.params.loc["a"].iloc[1], rtol=1e-12)


def test_conditional_mnlogit_skip_hessian_and_im_ratio():
    df, _ = gen_mnlogit(60)
    model = ConditionalMNLogit.from_formula("y ~ 0 + x1 + x2", groups="g", data=df)
    res = model.fit(start_params=np.zeros(4), skip_hessian=True, disp=0)
    assert res.normalized_cov_params is None
    with pytest.raises(NotImplementedError, match="im_ratio is not available"):
        _ = res.im_ratio


@pytest.mark.parametrize("use_formula", [False, True])
@pytest.mark.parametrize("conditional", [False, True])
def test_wald_test_terms_multinomial(conditional, use_formula):
    # params has a column for each equation, and wald_test_terms raised
    from statsmodels.discrete.discrete_model import MNLogit

    rng = np.random.default_rng(0)
    nobs = 400
    data = pd.DataFrame(rng.standard_normal((nobs, 2)), columns=["x1", "x2"])
    data["g"] = rng.integers(0, 3, nobs)
    data["group"] = np.arange(nobs) // 5
    utility = np.column_stack([np.zeros(nobs), data["x1"], 0.5 * data["x2"]])
    data["y"] = np.argmax(utility + rng.gumbel(size=(nobs, 3)), axis=1)
    kwds = {"groups": "group"} if use_formula else {"groups": data["group"]}
    if not conditional:
        kwds = {}
    model_class = ConditionalMNLogit if conditional else MNLogit
    if use_formula:
        rhs = "0 + x1 + x2" if conditional else "x1 + x2 + C(g)"
        model = model_class.from_formula(f"y ~ {rhs}", data, **kwds)
    else:
        model = model_class(data["y"], data[["x1", "x2"]], **kwds)
    fit_kwds = {"rng": 0} if conditional else {"disp": 0}
    res = model.fit(**fit_kwds)
    table = res.wald_test_terms(scalar=True).table.drop(index="1", errors="ignore")
    params, k_eq = np.asarray(res.params), res.params.shape[1]
    cov = np.asarray(res.cov_params())
    names = list(res.params.index)
    for term in table.index:
        rows = [i for i, name in enumerate(names) if name.startswith(term)]
        # the coefficients are stacked by equation
        index = np.ravel([[i + k * len(names) for i in rows] for k in range(k_eq)])
        beta = params.ravel("F")[index]
        statistic = beta @ np.linalg.solve(cov[np.ix_(index, index)], beta)
        assert table.loc[term, "df_constraint"] == len(index)
        assert_allclose(table.loc[term, "statistic"], statistic, rtol=1e-8)
    assert set(table.index) >= {"x1", "x2"}
    if use_formula and not conditional:
        assert table.loc["C(g)", "df_constraint"] == 4


@pytest.mark.parametrize("crit", ["tic", "gbic"])
def test_mnlogit_info_criteria_not_available(crit):
    # It raised a ValueError about the shape of params
    rng = np.random.default_rng(0)
    exog = rng.standard_normal((200, 2))
    endog = rng.integers(0, 3, 200)
    res = ConditionalMNLogit(endog, exog, groups=np.arange(200) // 5).fit(rng=0)
    with pytest.raises(NotImplementedError):
        res.info_criteria(crit)
@pytest.fixture(scope="module")
def r_conditional():
    # Reference values from R survival, gnm and glmnet, see
    # results/generate_results_conditional.R
    return load_results_r("conditional")


def test_conditional_mnlogit_r(r_conditional):
    # survival::clogit with the distinct arrangements of the categories in a
    # group as alternatives; three categories in groups of three to five
    data, results = r_conditional
    ref = results["mnlogit"]
    with pytest.warns(ModelWarning, match="Dropped 6 groups"):
        model = ConditionalMNLogit(data["y_cat"], data[["x1", "x2"]], groups=data["g"])
    res = model.fit(start_params=np.zeros(4), method="newton", tol=1e-12)

    params = np.asarray(res.params)
    assert_allclose(params.ravel("F"), ref["params"], rtol=1e-8)
    # the Hessian is numerical
    assert_allclose(np.asarray(res.bse).ravel("F"), ref["bse"], rtol=1e-5)
    assert_allclose(res.cov_params(), ref["cov"], rtol=1e-4)
    assert_allclose(np.asarray(res.pvalues).ravel("F"), ref["pvalues"], rtol=1e-5)
    conf_int = np.asarray(res.conf_int()).reshape(-1, 2)
    assert_allclose(conf_int, ref["conf_int"], rtol=1e-5)
    # A difference, because the level of loglike counts an arrangement more
    # than once if a category repeats in a group
    llr = 2 * (model.loglike(params.ravel()) - model.loglike(np.zeros(4)))
    assert_allclose(llr, ref["llr"], rtol=1e-8)


def test_conditional_logit_r(r_conditional):
    data, results = r_conditional
    ref = results["logit"]
    exog = data[["x1", "x2", "x3"]]
    with pytest.warns(ModelWarning, match="Dropped 13 groups"):
        model = ConditionalLogit(data["y_bin"], exog, groups=data["g"])
    res = model.fit(method="newton", tol=1e-12)
    assert_allclose(res.params, ref["params"], rtol=1e-8)
    assert_allclose(res.llf, ref["llf"], rtol=1e-10)
    # clogit reports the log-likelihood without regressors and the LR test
    llnull = model.loglike(np.zeros(3))
    assert_allclose(llnull, ref["llnull"], rtol=1e-10)
    assert_allclose(2 * (res.llf - llnull), ref["llr"], rtol=1e-8)
    # the Hessian is numerical
    assert_allclose(res.bse, ref["bse"], rtol=1e-6)
    assert_allclose(res.pvalues, ref["pvalues"], rtol=1e-6)
    assert_allclose(res.conf_int(), ref["conf_int"], rtol=1e-6)


@pytest.mark.parametrize("use_offset", [False, True], ids=["no-offset", "offset"])
def test_conditional_poisson_r(r_conditional, use_offset):
    # params and bse are from gnm::gnm(eliminate=g), llf is the sum of
    # stats::dmultinom over the groups
    data, results = r_conditional
    ref = results["poisson_offset" if use_offset else "poisson"]
    kwds = {"offset": data["offset"]} if use_offset else {}
    model = ConditionalPoisson(
        data["y_count"], data[["x1", "x2"]], groups=data["g"], **kwds
    )
    res = model.fit(method="newton", tol=1e-12)
    assert_allclose(res.params, ref["params"], rtol=1e-8)
    assert_allclose(res.bse, ref["bse"], rtol=1e-6)
    assert_allclose(res.llf, ref["llf"], rtol=1e-10)
    assert_allclose(model.loglike(np.zeros(2)), ref["llnull"], rtol=1e-10)


# fit_regularized creates models of one regressor, which warn again
@pytest.mark.filterwarnings("ignore:Dropped 13 groups")
@pytest.mark.parametrize("l1_wt", [1, 0.5])
@pytest.mark.parametrize("name", ["logit", "poisson"])
def test_conditional_elastic_net_r(r_conditional, name, l1_wt):
    # glmnet: a stratified Cox model for the logit, a Poisson model with
    # unpenalized group effects for the Poisson model
    data, results = r_conditional
    expected = np.asarray(results[f"{name}_net_{l1_wt}"])
    exog = data[["x1", "x2", "x3"]]
    if name == "logit":
        model = ConditionalLogit(data["y_bin"], exog, groups=data["g"])
        alpha = 0.03
    else:
        model = ConditionalPoisson(data["y_count"], exog, groups=data["g"])
        alpha = 0.1
    res = model.fit_regularized(alpha=alpha, L1_wt=l1_wt)
    params = np.asarray(res.params)
    # the lasso sets the last coefficient to zero, the elastic net does not
    assert_allclose(params == 0, [False, False, l1_wt == 1])
    assert_allclose(params, expected, rtol=1e-6)


@pytest.mark.parametrize("cov_type", [None, "NonRobust", "NONROBUST"])
@pytest.mark.parametrize(
    "model_class", [ConditionalLogit, ConditionalPoisson, ConditionalMNLogit]
)
def test_conditional_cov_type_nonrobust_spellings_deprecated(model_class, cov_type):
    rng = np.random.default_rng(6843)
    groups = np.repeat(np.arange(40), 3)
    exog = rng.standard_normal((120, 2))
    kwds = {}
    if model_class is ConditionalMNLogit:
        endog = rng.integers(0, 3, 120)
        # the default starting values are random
        kwds["start_params"] = np.zeros(4)
    else:
        endog = rng.integers(0, 2, 120)
    model = model_class(endog, exog, groups=groups)
    expected = model.fit(**kwds)
    with pytest.warns(FutureWarning, match="cov_type=.* is deprecated"):
        res = model.fit(cov_type=cov_type, **kwds)
    assert_allclose(res.params, expected.params, rtol=1e-10)
    assert_allclose(res.bse, expected.bse, rtol=1e-10)


def _logit_model(**kwds):
    rng = np.random.default_rng(6843)
    groups = np.repeat(np.arange(30), 4)
    exog = rng.standard_normal((120, 2))
    endog = rng.integers(0, 2, 120)
    return ConditionalLogit(endog, exog, groups=groups, **kwds)


def test_conditional_logit_loglike_columns_deprecated():
    model = _logit_model()
    params = np.array([[0.1, 0.5, -1.0], [0.2, 0.5, 0.3]])
    expected = [model.loglike(col) for col in params.T]
    with pytest.warns(FutureWarning, match="one vector in each column"):
        llf = model.loglike(params)
    assert_allclose(llf, expected, rtol=1e-12)


def test_conditional_logit_loglike_columns_offset_raises():
    # 0.15.0 added the offset to the columns of the linear predictor
    model = _logit_model(offset=np.linspace(-1, 1, 120))
    with pytest.raises(ValueError, match="params is required to have ndim 1"):
        model.loglike(np.array([[0.1, 0.5], [0.2, 0.5]]))
