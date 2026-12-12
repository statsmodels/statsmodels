import numpy as np
from numpy.testing import assert_allclose
import pandas as pd
import pytest

from statsmodels.discrete.conditional_models import (
    ConditionalLogit,
    ConditionalMNLogit,
    ConditionalPoisson,
)
from statsmodels.genmod import families
from statsmodels.genmod.generalized_linear_model import GLM
from statsmodels.iolib.summary import Summary
from statsmodels.tools.numdiff import approx_fprime
from statsmodels.tools.sm_exceptions import ModelWarning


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


def test_logit_1d():

    y = np.r_[0, 1, 0, 1, 0, 1, 0, 1, 1, 1]
    g = np.r_[0, 0, 0, 1, 1, 1, 2, 2, 2, 2]

    x = np.r_[0, 1, 0, 0, 1, 1, 0, 0, 1, 0]
    x = x[:, None]

    model = ConditionalLogit(y, x, groups=g)

    # Check the gradient for the denominator of the partial likelihood
    for x in -1, 0, 1, 2:
        params = np.r_[x,]
        _, grad = model._denom_grad(0, params)
        ngrad = approx_fprime(params, lambda x: model._denom(0, x)).squeeze()
        assert_allclose(grad, ngrad)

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


def test_logit_2d():

    y = np.r_[0, 1, 0, 1, 0, 1, 0, 1, 1, 1]
    g = np.r_[0, 0, 0, 1, 1, 1, 2, 2, 2, 2]

    x1 = np.r_[0, 1, 0, 0, 1, 1, 0, 0, 1, 0]
    x2 = np.r_[0, 0, 1, 0, 0, 1, 0, 1, 1, 1]
    x = np.empty((10, 2))
    x[:, 0] = x1
    x[:, 1] = x2

    model = ConditionalLogit(y, x, groups=g)

    # Check the gradient for the denominator of the partial likelihood
    for x in -1, 0, 1, 2:
        params = np.r_[x, -1.5 * x]
        _, grad = model._denom_grad(0, params)
        ngrad = approx_fprime(params, lambda x: model._denom(0, x))
        assert_allclose(grad, ngrad, rtol=1e-5)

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


def test_fit_regularized_invalid_method():
    rs = np.random.RandomState(3423948)
    n = 200
    groups = np.kron(np.arange(10), np.ones(n // 10))
    x = rs.normal(size=(n, 2))
    y = (rs.uniform(size=n) < 0.5).astype(int)

    model = ConditionalLogit(y, x, groups=groups)
    with pytest.raises(ValueError, match="method"):
        model.fit_regularized(method="not-a-method")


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
        np.asarray([[0.68099698, 0.70142727], [0.65190315, 0.59653771]]),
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
        np.asarray([[0.682965, 0.60472], [0.672947, 0.42401], [0.722631, 0.33663]]),
        atol=1e-5,
        rtol=1e-5,
    )

    # Smoke test
    result.summary()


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
    with pytest.warns(FutureWarning, match="When start_params is not specified,"):
        model.fit(rng=None, disp=False)


def test_conditional_mnlogit_fit_rng_reproducible():
    df, _ = gen_mnlogit(60)
    model = ConditionalMNLogit.from_formula("y ~ 0 + x1 + x2", groups="g", data=df)
    res1 = model.fit(rng=0, disp=False)
    res2 = model.fit(rng=0, disp=False)
    assert_allclose(res1.params, res2.params)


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
