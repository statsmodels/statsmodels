from pathlib import Path
import re

import numpy as np
from numpy.testing import assert_allclose, assert_equal
import pandas as pd
from pandas.testing import assert_frame_equal
import pytest
from scipy import integrate, sparse, stats
from scipy.optimize import approx_fprime
from scipy.special import expit

from statsmodels.genmod.bayes_mixed_glm import (
    BayesMixedGLMResults,
    BinomialBayesMixedGLM,
    PoissonBayesMixedGLM,
)
from statsmodels.tools import numdiff
from statsmodels.tools.sm_exceptions import ConvergenceWarning


def gen_simple_logit(nc, cs, s):

    rs = np.random.RandomState(3799)

    exog_vc = np.kron(np.eye(nc), np.ones((cs, 1)))
    exog_fe = rs.normal(size=(nc * cs, 2))
    vc = s * rs.normal(size=nc)
    lp = np.dot(exog_fe, np.r_[1, -1]) + np.dot(exog_vc, vc)
    pr = 1 / (1 + np.exp(-lp))
    y = 1 * (rs.uniform(size=nc * cs) < pr)
    ident = np.zeros(nc, dtype=int)

    return y, exog_fe, exog_vc, ident


def gen_simple_poisson(nc, cs, s):

    rs = np.random.RandomState(3799)

    exog_vc = np.kron(np.eye(nc), np.ones((cs, 1)))
    exog_fe = rs.normal(size=(nc * cs, 2))
    vc = s * rs.normal(size=nc)
    lp = np.dot(exog_fe, np.r_[0.1, -0.1]) + np.dot(exog_vc, vc)
    r = np.exp(lp)
    y = rs.poisson(r)
    ident = np.zeros(nc, dtype=int)

    return y, exog_fe, exog_vc, ident


def gen_crossed_logit(nc, cs, s1, s2):

    rs = np.random.RandomState(3799)

    a = np.kron(np.eye(nc), np.ones((cs, 1)))
    b = np.kron(np.ones((cs, 1)), np.eye(nc))
    exog_vc = np.concatenate((a, b), axis=1)

    exog_fe = rs.normal(size=(nc * cs, 1))
    vc = s1 * rs.normal(size=2 * nc)
    vc[nc:] *= s2 / s1
    lp = np.dot(exog_fe, np.r_[-0.5]) + np.dot(exog_vc, vc)
    pr = 1 / (1 + np.exp(-lp))
    y = 1 * (rs.uniform(size=nc * cs) < pr)
    ident = np.zeros(2 * nc, dtype=int)
    ident[nc:] = 1

    return y, exog_fe, exog_vc, ident


def gen_crossed_poisson(nc, cs, s1, s2):

    rs = np.random.RandomState(3799)

    a = np.kron(np.eye(nc), np.ones((cs, 1)))
    b = np.kron(np.ones((cs, 1)), np.eye(nc))
    exog_vc = np.concatenate((a, b), axis=1)

    exog_fe = rs.normal(size=(nc * cs, 1))
    vc = s1 * rs.normal(size=2 * nc)
    vc[nc:] *= s2 / s1
    lp = np.dot(exog_fe, np.r_[-0.5]) + np.dot(exog_vc, vc)
    r = np.exp(lp)
    y = rs.poisson(r)
    ident = np.zeros(2 * nc, dtype=int)
    ident[nc:] = 1

    return y, exog_fe, exog_vc, ident


def gen_crossed_logit_pandas(nc, cs, s1, s2):

    rs = np.random.RandomState(3799)

    a = np.kron(np.arange(nc), np.ones(cs))
    b = np.kron(np.ones(cs), np.arange(nc))
    fe = np.ones(nc * cs)

    vc = np.zeros(nc * cs)
    for i in np.unique(a):
        ii = np.flatnonzero(a == i)
        vc[ii] += s1 * rs.normal()
    for i in np.unique(b):
        ii = np.flatnonzero(b == i)
        vc[ii] += s2 * rs.normal()

    lp = -0.5 * fe + vc
    pr = 1 / (1 + np.exp(-lp))
    y = 1 * (rs.uniform(size=nc * cs) < pr)

    ident = np.zeros(2 * nc, dtype=int)
    ident[nc:] = 1

    df = pd.DataFrame({"fe": fe, "a": a, "b": b, "y": y})

    return df


def test_simple_logit_map():
    rs = np.random.RandomState(327342)
    y, exog_fe, exog_vc, ident = gen_simple_logit(10, 10, 2)
    exog_vc = sparse.csr_array(exog_vc)

    glmm = BinomialBayesMixedGLM(y, exog_fe, exog_vc, ident, vcp_p=0.5)
    rslt = glmm.fit_map(rng=rs)

    assert_allclose(
        glmm.logposterior_grad(rslt.params), np.zeros_like(rslt.params), atol=1e-3
    )

    # Test the predict method
    for which in "mean", "linear":
        for exog in None, exog_fe:
            pr1 = rslt.predict(which=which, exog=exog)
            pr2 = glmm.predict(rslt.params, which=which, exog=exog)
            assert_allclose(pr1, pr2)
            if which == "mean":
                assert_equal(pr1.min() >= 0, True)
                assert_equal(pr1.max() <= 1, True)


def test_simple_poisson_map():
    rs = np.random.RandomState(327341)
    y, exog_fe, exog_vc, ident = gen_simple_poisson(10, 10, 0.2)
    exog_vc = sparse.csr_array(exog_vc)

    glmm1 = PoissonBayesMixedGLM(y, exog_fe, exog_vc, ident, vcp_p=0.5)
    rslt1 = glmm1.fit_map(rng=rs)
    assert_allclose(
        glmm1.logposterior_grad(rslt1.params), np.zeros_like(rslt1.params), atol=1e-3
    )

    # This should give the same answer as above
    glmm2 = PoissonBayesMixedGLM(y, exog_fe, exog_vc, ident, vcp_p=0.5)
    rslt2 = glmm2.fit_map(rng=rs)
    assert_allclose(rslt1.params, rslt2.params, atol=1e-4)

    # Test the predict method
    for which in "mean", "linear":
        for exog in None, exog_fe:
            pr1 = rslt1.predict(which=which, exog=exog)
            pr2 = rslt2.predict(which=which, exog=exog)
            pr3 = glmm1.predict(rslt1.params, which=which, exog=exog)
            pr4 = glmm2.predict(rslt2.params, which=which, exog=exog)
            assert_allclose(pr1, pr2, rtol=7e-5)
            assert_allclose(pr2, pr3, rtol=7e-5)
            assert_allclose(pr3, pr4, rtol=7e-5)
            if which == "mean":
                assert_equal(pr1.min() >= 0, True)
                assert_equal(pr2.min() >= 0, True)
                assert_equal(pr3.min() >= 0, True)

    # Check dimensions and PSD status of cov_params
    for rslt in rslt1, rslt2:
        cp = rslt.cov_params()
        p = len(rslt.params)
        assert_equal(cp.shape, np.r_[p, p])
        np.linalg.cholesky(cp)


@pytest.fixture(scope="module", params=["binomial", "poisson"])
def family_data(request):
    if request.param == "binomial":
        cls = BinomialBayesMixedGLM
        y, exog_fe, exog_vc, ident = gen_simple_logit(10, 10, 2)
        inv_link = expit
    else:
        cls = PoissonBayesMixedGLM
        y, exog_fe, exog_vc, ident = gen_simple_poisson(10, 10, 0.2)
        inv_link = np.exp
    return cls(y, exog_fe, exog_vc, ident, vcp_p=0.5), exog_fe, inv_link


@pytest.fixture(scope="module", params=["fit_map", "fit_vb"])
def fitted(request, family_data):
    glmm, exog_fe, inv_link = family_data
    rslt = getattr(glmm, request.param)(rng=np.random.default_rng(327342))
    return glmm, rslt, exog_fe, inv_link


@pytest.mark.parametrize("which", ["mean", "linear"])
def test_predict_which(fitted, which):
    glmm, rslt, exog_fe, inv_link = fitted
    expected = exog_fe @ rslt.fe_mean
    if which == "mean":
        expected = inv_link(expected)

    assert_allclose(rslt.predict(which=which), expected)
    assert_allclose(glmm.predict(rslt.params, which=which), expected)
    assert_allclose(rslt.predict(exog_fe[:5], which=which), expected[:5])
    # exog can be anything that is array_like
    assert_allclose(rslt.predict(exog_fe[:5].tolist(), which=which), expected[:5])
    assert_allclose(
        rslt.predict(pd.DataFrame(exog_fe[:5]), which=which), expected[:5]
    )


_predict_forms = {
    "model_kwarg": lambda glmm, rslt, linear: glmm.predict(rslt.params, linear=linear),
    "model_positional": lambda glmm, rslt, linear: glmm.predict(
        rslt.params, None, linear
    ),
    "results_kwarg": lambda glmm, rslt, linear: rslt.predict(linear=linear),
    "results_positional": lambda glmm, rslt, linear: rslt.predict(None, linear),
}


@pytest.mark.parametrize("form", list(_predict_forms))
@pytest.mark.parametrize("linear, which", [(False, "mean"), (True, "linear")])
def test_predict_linear_deprecated(fitted, linear, which, form):
    glmm, rslt, exog_fe, inv_link = fitted
    expected = exog_fe @ rslt.fe_mean
    if which == "mean":
        expected = inv_link(expected)

    with pytest.warns(FutureWarning, match="linear keyword is deprecated"):
        pr = _predict_forms[form](glmm, rslt, linear)
    assert_allclose(pr, expected)


def test_predict_which_invalid(fitted):
    glmm, rslt, exog_fe, inv_link = fitted

    with pytest.raises(ValueError, match="which"):
        rslt.predict(which="var_unscaled")
    # which is case sensitive, as in GLM.predict
    with pytest.raises(ValueError, match="which must be one of"):
        rslt.predict(which="Mean")
    with pytest.raises(ValueError, match="which must be one of"):
        glmm.predict(rslt.params, which="LINEAR")
    with pytest.raises(ValueError, match="cannot both be set"):
        with pytest.warns(FutureWarning):
            rslt.predict(linear=True, which="linear")


def test_predict_exog_ndim(fitted):
    glmm, rslt, exog_fe, inv_link = fitted

    with pytest.raises(ValueError, match="exog must be a two-dimensional"):
        rslt.predict(exog_fe[0])


def test_crossed_logit_map():
    rs = np.random.RandomState(327345)
    y, exog_fe, exog_vc, ident = gen_crossed_logit(10, 10, 1, 2)
    exog_vc = sparse.csr_array(exog_vc)

    glmm = BinomialBayesMixedGLM(y, exog_fe, exog_vc, ident, vcp_p=0.5)
    rslt = glmm.fit_map(rng=rs)

    assert_allclose(
        glmm.logposterior_grad(rslt.params), np.zeros_like(rslt.params), atol=1e-4
    )

    # Check dimensions and PSD status of cov_params
    cp = rslt.cov_params()
    p = len(rslt.params)
    assert_equal(cp.shape, np.r_[p, p])
    np.linalg.cholesky(cp)


def test_crossed_poisson_map():
    rs = np.random.RandomState(327347)
    y, exog_fe, exog_vc, ident = gen_crossed_poisson(10, 10, 1, 1)
    exog_vc = sparse.csr_array(exog_vc)

    glmm = PoissonBayesMixedGLM(y, exog_fe, exog_vc, ident, vcp_p=0.5)
    rslt = glmm.fit_map(rng=rs)

    assert_allclose(
        glmm.logposterior_grad(rslt.params), np.zeros_like(rslt.params), atol=1e-4
    )

    # Check dimensions and PSD status of cov_params
    cp = rslt.cov_params()
    p = len(rslt.params)
    assert_equal(cp.shape, np.r_[p, p])
    np.linalg.cholesky(cp)


def _crossed_model(family, k_fe=1, vcp_p=0.7, fe_p=1.5):
    # A model with two crossed variance components (5 and 5 random effects,
    # labels 0 and 1 in ident) and k_fe fixed effects
    if family == "binomial":
        cls = BinomialBayesMixedGLM
        y, exog_fe, exog_vc, ident = gen_crossed_logit(5, 6, 1, 2)
    else:
        cls = PoissonBayesMixedGLM
        y, exog_fe, exog_vc, ident = gen_crossed_poisson(5, 6, 1, 0.5)
    exog_fe = exog_fe[:, :k_fe]
    model = cls(y, exog_fe, exog_vc, ident, vcp_p=vcp_p, fe_p=fe_p)
    return model, y, exog_fe, exog_vc, ident


def _scipy_logposterior(family, y, exog_fe, exog_vc, ident, params, vcp_p, fe_p):
    # log p(y | fe, vc) + log p(vc | vcp) + log p(vcp) + log p(fe), from the
    # densities in scipy.stats
    k_fe = exog_fe.shape[1]
    k_vcp = ident.max() + 1
    fe = params[:k_fe]
    vcp = params[k_fe : k_fe + k_vcp]
    vc = params[k_fe + k_vcp :]
    lp = exog_fe @ fe + exog_vc @ vc
    if family == "binomial":
        ll = stats.bernoulli.logpmf(y, expit(lp)).sum()
    else:
        ll = stats.poisson.logpmf(y, np.exp(lp)).sum()
    ll += stats.norm.logpdf(vc, scale=np.exp(vcp[ident])).sum()
    ll += stats.norm.logpdf(vcp, scale=vcp_p).sum()
    ll += stats.norm.logpdf(fe, scale=fe_p).sum()
    return ll


# A model without fixed effects has an exog without columns, whose rank
# base.data checks with matrix_rank, which raises for an array without
# columns before numpy 2.3
try:
    np.linalg.matrix_rank(np.empty((3, 0)))
    _ZERO_COLUMN_EXOG = True
except ValueError:
    _ZERO_COLUMN_EXOG = False


@pytest.mark.parametrize(
    "k_fe",
    [
        pytest.param(1, id="fixed-effects"),
        pytest.param(
            0,
            id="no-fixed-effects",
            marks=pytest.mark.skipif(
                not _ZERO_COLUMN_EXOG,
                reason="a zero-column exog needs numpy >= 2.3 "
                "(matrix_rank in base.data)",
            ),
        ),
    ],
)
@pytest.mark.parametrize("family", ["binomial", "poisson"])
def test_logposterior_and_grad(family, k_fe):
    vcp_p, fe_p = 0.7, 1.5
    model, y, exog_fe, exog_vc, ident = _crossed_model(family, k_fe, vcp_p, fe_p)
    rng = np.random.default_rng(9137)
    params = rng.normal(scale=0.5, size=k_fe + 2 + 10)

    # logposterior drops the constants of the normal densities of the
    # parameters, 0.5 * log(2 * pi) for each parameter and the log of the
    # prior standard deviations
    const = (
        0.5 * np.log(2 * np.pi) * len(params) + 2 * np.log(vcp_p) + k_fe * np.log(fe_p)
    )
    expected = _scipy_logposterior(
        family, y, exog_fe, exog_vc, ident, params, vcp_p, fe_p
    )
    assert_allclose(model.logposterior(params), expected + const, rtol=1e-10)

    # The gradient against central differences, whose error here is far
    # below the tolerance
    grad = numdiff.approx_fprime(params, model.logposterior, centered=True)
    assert_allclose(model.logposterior_grad(params), grad, rtol=1e-6, atol=1e-7)


def _neg_logposterior_hessian(model, params, family):
    # The Hessian of -logposterior in closed form.  With a canonical link,
    # the second derivative of the log-likelihood with respect to the linear
    # predictor is minus the variance function.
    k_fe, k_vcp = model.k_fep, model.k_vcp
    fe = params[:k_fe]
    vcp = params[k_fe : k_fe + k_vcp]
    vc = params[k_fe + k_vcp :]
    exog_vc = model.exog_vc.toarray()
    lp = model.exog @ fe + exog_vc @ vc
    mu = expit(lp) if family == "binomial" else np.exp(lp)
    w = mu * (1 - mu) if family == "binomial" else mu
    design = np.column_stack([model.exog, np.zeros((len(lp), k_vcp)), exog_vc])
    hess = design.T @ (w[:, None] * design)
    ife = np.arange(k_fe)
    ivc = k_fe + k_vcp + np.arange(len(vc))
    hess[ife, ife] += 1 / model.fe_p**2
    # 0.5 * vc**2 * exp(-2 * vcp) + vcp for each random effect
    e2 = np.exp(-2 * vcp[model.ident])
    hess[ivc, ivc] += e2
    for k in range(k_vcp):
        jj = np.flatnonzero(model.ident == k)
        hess[k_fe + k, k_fe + k] += 2 * np.sum(vc[jj] ** 2 * e2[jj])
        hess[k_fe + k, k_fe + k] += 1 / model.vcp_p**2
        hess[k_fe + k, ivc[jj]] = -2 * vc[jj] * e2[jj]
        hess[ivc[jj], k_fe + k] = -2 * vc[jj] * e2[jj]
    return hess


@pytest.mark.parametrize("family", ["binomial", "poisson"])
def test_fit_map_laplace(family):
    model = _crossed_model(family, vcp_p=0.8, fe_p=1.5)[0]
    rslt = model.fit_map(rng=np.random.default_rng(3108))

    # The posterior mode
    assert_allclose(model.logposterior_grad(rslt.params), 0, atol=1e-4)
    assert_allclose(
        np.concatenate([rslt.fe_mean, rslt.vcp_mean, rslt.vc_mean]), rslt.params
    )

    # The Laplace approximation: the posterior covariance is the inverse of
    # the Hessian of -logposterior at the mode.  fit_map differentiates the
    # gradient numerically, which is accurate to about 1e-7 here; atol for
    # the small off-diagonal elements.
    cov = np.linalg.inv(_neg_logposterior_hessian(model, rslt.params, family))
    cp = rslt.cov_params()
    assert isinstance(cp, np.ndarray)
    assert_allclose(cp, cov, rtol=1e-5, atol=1e-6 * np.abs(cov).max())
    sd = np.sqrt(np.diag(cov))
    assert_allclose(
        np.concatenate([rslt.fe_sd, rslt.vcp_sd, rslt.vc_sd]), sd, rtol=1e-5
    )


@pytest.mark.parametrize("family", ["binomial", "poisson"])
def test_fit_map_not_converged(family):
    model = _crossed_model(family)[0]
    match = r"Laplace fitting did not converge, \|gradient\|=([0-9.]+)"
    with pytest.warns(ConvergenceWarning, match=match) as record:
        rslt = model.fit_map(minim_opts={"maxiter": 2}, rng=np.random.default_rng(5))
    msg = [str(w.message) for w in record if w.category is ConvergenceWarning]
    gnorm = float(re.search(match, msg[0]).group(1))
    # The norm of the gradient at the returned parameters, with 6 decimals
    expected = np.linalg.norm(model.logposterior_grad(rslt.params))
    assert expected > 1e-3
    assert_allclose(gnorm, expected, rtol=1e-6, atol=5e-7)


def test_logit_map_crossed_formula():
    rs = np.random.RandomState(327349)
    data = gen_crossed_logit_pandas(10, 10, 1, 0.5)

    fml = "y ~ fe"
    fml_vc = {"a": "0 + C(a)", "b": "0 + C(b)"}
    glmm = BinomialBayesMixedGLM.from_formula(fml, fml_vc, data, vcp_p=0.5)
    rslt = glmm.fit_map(rng=rs)

    assert_allclose(
        glmm.logposterior_grad(rslt.params), np.zeros_like(rslt.params), atol=1e-4
    )
    rslt.summary()

    r = rslt.random_effects("a")
    assert_allclose(r.iloc[0, :].values, np.r_[-0.02004904, 0.094014], atol=1e-4)

    # Check dimensions and PSD status of cov_params
    cm = rslt.cov_params()
    p = rslt.params.shape[0]
    assert_equal(list(cm.shape), [p, p])
    np.linalg.cholesky(cm)


@pytest.fixture(scope="module", params=["fit_map", "fit_vb"])
def crossed_formula_fit(request):
    data = gen_crossed_logit_pandas(5, 8, 1, 0.5)
    data["x"] = np.random.default_rng(1932).normal(size=data.shape[0])
    data["a"] = data["a"].astype(int)
    data["b"] = data["b"].astype(int)
    vc_fml = {"a": "0 + C(a)", "b": "0 + C(b)"}
    model = BinomialBayesMixedGLM.from_formula("y ~ x", vc_fml, data, vcp_p=0.5)
    rslt = getattr(model, request.param)(rng=np.random.default_rng(1932))
    return model, rslt


def test_summary_table(crossed_formula_fit):
    model, rslt = crossed_formula_fit
    summ = rslt.summary()
    assert summ.title == "Binomial Mixed GLM Results"
    tab = summ.tables[0]
    assert list(tab.index) == ["Intercept", "x", "a", "b"]
    assert list(tab["Type"]) == ["M", "M", "V", "V"]
    mean = np.concatenate([rslt.fe_mean, rslt.vcp_mean])
    sd = np.concatenate([rslt.fe_sd, rslt.vcp_sd])
    assert_allclose(tab["Post. Mean"], mean)
    assert_allclose(tab["Post. SD"], sd)
    # The variance parameters are log standard deviations: the standard
    # deviation and mean -/+ 2 posterior sd on the natural scale
    vcp_mean, vcp_sd = rslt.vcp_mean, rslt.vcp_sd
    for col, val in [
        ("SD", np.exp(vcp_mean)),
        ("SD (LB)", np.exp(vcp_mean - 2 * vcp_sd)),
        ("SD (UB)", np.exp(vcp_mean + 2 * vcp_sd)),
    ]:
        assert list(tab[col].iloc[:2]) == ["", ""]
        # printed with 3 decimals
        assert_allclose(tab[col].iloc[2:].astype(float), val, rtol=0, atol=5e-4)
    assert "Variance parameters are modeled as log standard" in str(summ)


def test_random_effects_formula(crossed_formula_fit):
    model, rslt = crossed_formula_fit
    names = [f"C(a)[{k}]" for k in range(5)] + [f"C(b)[{k}]" for k in range(5)]
    assert model.vc_names == names
    re_all = rslt.random_effects()
    assert list(re_all.index) == names
    assert_allclose(re_all["Mean"], rslt.vc_mean)
    assert_allclose(re_all["SD"], rslt.vc_sd)
    # the random effects of one variance component, by name
    assert_frame_equal(rslt.random_effects("a"), re_all.iloc[:5])
    assert_frame_equal(rslt.random_effects("b"), re_all.iloc[5:])


def test_random_effects_arrays():
    y, exog_fe, exog_vc, ident = gen_crossed_logit(5, 6, 1, 2)
    model = BinomialBayesMixedGLM(y, exog_fe, exog_vc, ident)
    rslt = model.fit_vb(rng=np.random.default_rng(1932))
    # no names
    re_all = rslt.random_effects()
    assert_equal(re_all.index.to_numpy(), np.arange(10))
    assert_allclose(re_all["Mean"], rslt.vc_mean)
    assert_allclose(re_all["SD"], rslt.vc_sd)

    names = [f"r{k}" for k in range(10)]
    model = BinomialBayesMixedGLM(y, exog_fe, exog_vc, ident, vc_names=names)
    rslt = model.fit_vb(rng=np.random.default_rng(1932))
    assert list(rslt.random_effects().index) == names


def test_cov_params_formula(crossed_formula_fit):
    model, rslt = crossed_formula_fit
    names = ["Intercept", "x", "a", "b"] + model.vc_names
    cp = rslt.cov_params()
    sd = np.concatenate([rslt.fe_sd, rslt.vcp_sd, rslt.vc_sd])
    if cp.ndim == 2:
        # Laplace approximation: the covariance matrix
        assert isinstance(cp, pd.DataFrame)
        assert list(cp.columns) == names
        assert_allclose(np.diag(cp), sd**2)
    else:
        # variational Bayes: the variances
        assert isinstance(cp, pd.Series)
        assert_allclose(cp, sd**2)
    assert list(cp.index) == names


def test_elbo_grad():

    for f in range(2):
        for j in range(2):

            if f == 0:
                if j == 0:
                    y, exog_fe, exog_vc, ident = gen_simple_logit(10, 10, 2)
                else:
                    y, exog_fe, exog_vc, ident = gen_crossed_logit(10, 10, 1, 2)
            elif f == 1:
                if j == 0:
                    y, exog_fe, exog_vc, ident = gen_simple_poisson(10, 10, 0.5)
                else:
                    y, exog_fe, exog_vc, ident = gen_crossed_poisson(10, 10, 1, 0.5)

            exog_vc = sparse.csr_array(exog_vc)

            if f == 0:
                glmm1 = BinomialBayesMixedGLM(y, exog_fe, exog_vc, ident, vcp_p=0.5)
            else:
                glmm1 = PoissonBayesMixedGLM(y, exog_fe, exog_vc, ident, vcp_p=0.5)
            rs = np.random.RandomState(0)
            rslt1 = glmm1.fit_map(rng=rs)

            for k in range(3):

                if k == 0:
                    vb_mean = rslt1.params
                    vb_sd = np.ones_like(vb_mean)
                elif k == 1:
                    vb_mean = np.zeros(len(vb_mean))
                    vb_sd = np.ones_like(vb_mean)
                else:
                    vb_mean = rs.normal(size=len(vb_mean))
                    vb_sd = rs.uniform(1, 2, size=len(vb_mean))

                mean_grad, sd_grad = glmm1.vb_elbo_grad(vb_mean, vb_sd)

                def elbo(vec, glmm1):
                    n = len(vec) // 2
                    return glmm1.vb_elbo(vec[:n], vec[n:])

                x = np.concatenate((vb_mean, vb_sd))
                g1 = approx_fprime(x, elbo, 1e-5, glmm1)
                n = len(x) // 2

                mean_grad_n = g1[:n]
                sd_grad_n = g1[n:]

                assert_allclose(mean_grad, mean_grad_n, atol=1e-2, rtol=1e-2)
                assert_allclose(sd_grad, sd_grad_n, atol=1e-2, rtol=1e-2)


def _elbo_prior_entropy(model, vb_mean, vb_sd):
    # The expectations of log p(vc | vcp) + log p(vcp) + log p(fe) under the
    # factored normal distribution, plus its entropy, without the constants.
    # With vcp ~ N(m, s**2), E exp(-2 * vcp) = exp(2 * s**2 - 2 * m).
    k_fe, k_vcp = model.k_fep, model.k_vcp
    fe_m, vcp_m, vc_m = np.split(vb_mean, [k_fe, k_fe + k_vcp])
    fe_s, vcp_s, vc_s = np.split(vb_sd, [k_fe, k_fe + k_vcp])
    m = vcp_m[model.ident]
    s = vcp_s[model.ident]
    val = -0.5 * np.sum((vc_m**2 + vc_s**2) * np.exp(2 * s**2 - 2 * m)) - m.sum()
    val -= 0.5 * np.sum(vcp_m**2 + vcp_s**2) / model.vcp_p**2
    val -= 0.5 * np.sum(fe_m**2 + fe_s**2) / model.fe_p**2
    return val + np.log(vb_sd).sum()


@pytest.mark.parametrize("family", ["binomial", "poisson"])
def test_vb_elbo(family):
    model, y, exog_fe, exog_vc, ident = _crossed_model(family, vcp_p=0.8, fe_p=1.5)
    rng = np.random.default_rng(8211)
    vb_mean = rng.normal(scale=0.5, size=13)
    vb_sd = rng.uniform(0.2, 0.6, size=13)
    elbo = model.vb_elbo(vb_mean, vb_sd)

    # E log p(y | lp), up to a constant, where lp ~ N(tm, tv) is the linear
    # predictor
    fe_m, _, vc_m = np.split(vb_mean, [1, 3])
    fe_s, _, vc_s = np.split(vb_sd, [1, 3])
    tm = exog_fe @ fe_m + exog_vc @ vc_m
    tv = exog_fe**2 @ fe_s**2 + exog_vc**2 @ vc_s**2
    # y * lp - b(lp), with b(lp) = exp(lp) (Poisson) or log(1 + exp(lp))
    # (binomial).  E b(lp) by adaptive quadrature, accurate to about 1e-12.
    if family == "poisson":
        b = np.exp
    else:

        def b(lp):
            return np.logaddexp(0, lp)

    def f(z, m, v):
        return b(m + np.sqrt(v) * z) * stats.norm.pdf(z)

    e_b = [
        integrate.quad(f, -12, 12, args=(m, v), epsabs=0, epsrel=1e-12)[0]
        for m, v in zip(tm, tv, strict=True)
    ]
    expected = np.sum(y * tm) - np.sum(e_b)
    # The Poisson ELBO is in closed form.  The binomial one computes the
    # expectation with a 10 point Gauss-Legendre rule on [-5, 5], whose error
    # is about 1e-3 relative.
    data_part = elbo - _elbo_prior_entropy(model, vb_mean, vb_sd)
    rtol = 1e-10 if family == "poisson" else 2e-3
    assert_allclose(data_part, expected, rtol=rtol)

    # The other terms in closed form, without quadrature: change only the
    # distribution of the variance parameters, which leaves tm and tv as
    # they are
    vb_mean2 = vb_mean.copy()
    vb_mean2[1:3] += [0.3, -0.2]
    vb_sd2 = vb_sd.copy()
    vb_sd2[1:3] *= [1.5, 0.7]
    diff = _elbo_prior_entropy(model, vb_mean2, vb_sd2) - _elbo_prior_entropy(
        model, vb_mean, vb_sd
    )
    assert_allclose(model.vb_elbo(vb_mean2, vb_sd2) - elbo, diff, rtol=1e-10)


def test_vb_elbo_grad_poisson():
    # The gradient of the closed-form Poisson ELBO against central
    # differences, whose relative error here is below 1e-7
    model = _crossed_model("poisson", vcp_p=0.8, fe_p=1.5)[0]
    rng = np.random.default_rng(5520)
    vb_mean = rng.normal(scale=0.5, size=13)
    vb_sd = rng.uniform(0.2, 0.6, size=13)
    mean_grad, sd_grad = model.vb_elbo_grad(vb_mean, vb_sd)
    expected_mean = numdiff.approx_fprime(
        vb_mean, lambda m: model.vb_elbo(m, vb_sd), centered=True
    )
    expected_sd = numdiff.approx_fprime(
        vb_sd, lambda s: model.vb_elbo(vb_mean, s), centered=True
    )
    assert_allclose(mean_grad, expected_mean, rtol=1e-6)
    assert_allclose(sd_grad, expected_sd, rtol=1e-6)


@pytest.mark.parametrize("family", ["binomial", "poisson"])
def test_fit_vb_optimum(family):
    model = _crossed_model(family, vcp_p=0.8, fe_p=1.5)[0]
    rslt = model.fit_vb(rng=np.random.default_rng(3108))

    # fit_vb returns the means and the variances
    va = rslt.cov_params()
    assert va.shape == rslt.params.shape
    sd = np.sqrt(va)
    assert_allclose(
        np.concatenate([rslt.fe_mean, rslt.vcp_mean, rslt.vc_mean]), rslt.params
    )
    assert_allclose(np.concatenate([rslt.fe_sd, rslt.vcp_sd, rslt.vc_sd]), sd)

    # The ELBO is maximized over the means and the log standard deviations.
    # BFGS stops when the largest gradient element is below 1e-5.
    mean_grad, sd_grad = model.vb_elbo_grad(rslt.params, sd)
    assert_allclose(mean_grad, 0, atol=1e-4)
    assert_allclose(sd_grad * sd, 0, atol=1e-4)


def test_fit_vb_verbose_not_converged(capsys):
    y, exog_fe, exog_vc, ident = gen_simple_poisson(10, 10, 1)
    model = PoissonBayesMixedGLM(y, exog_fe, exog_vc, ident, vcp_p=0.5)
    mean = np.full(13, 0.1)
    sd = np.full(13, 0.8)
    with pytest.warns(ConvergenceWarning, match="VB fitting did not converge"):
        model.fit_vb(mean=mean, sd=sd, verbose=True, minim_opts={"maxiter": 0})
    out = capsys.readouterr().out.splitlines()
    assert_equal(mean, np.full(13, 0.1))

    # The norm of the ELBO gradient at the starting values, with 6 decimals
    mean_grad, sd_grad = model.vb_elbo_grad(mean, sd)
    expected = np.sqrt(np.sum(mean_grad**2) + np.sum(sd_grad**2))
    assert out[0].startswith("|G|=")
    assert_allclose(float(out[0][4:]), expected, rtol=1e-6, atol=5e-7)
    # verbose applies to that fit only: the gradient above printed nothing
    assert not model.verbose
    assert capsys.readouterr().out == ""


@pytest.mark.parametrize("arg", ["mean", "sd"])
def test_fit_vb_start_length(arg):
    y, exog_fe, exog_vc, ident = gen_simple_poisson(10, 10, 1)
    model = PoissonBayesMixedGLM(y, exog_fe, exog_vc, ident)
    with pytest.raises(ValueError, match=f"{arg} has incorrect length, 12 != 13"):
        model.fit_vb(**{arg: np.ones(12)})


def test_simple_logit_vb():
    rs = np.random.RandomState(32831312)
    y, exog_fe, exog_vc, ident = gen_simple_logit(10, 10, 0)
    exog_vc = sparse.csr_array(exog_vc)

    glmm1 = BinomialBayesMixedGLM(y, exog_fe, exog_vc, ident, vcp_p=0.5, fe_p=0.5)
    rslt1 = glmm1.fit_map(rng=rs)

    glmm2 = BinomialBayesMixedGLM(y, exog_fe, exog_vc, ident, vcp_p=0.5, fe_p=0.5)
    rslt2 = glmm2.fit_vb(rslt1.params, rng=rs)

    rslt1.summary()
    rslt2.summary()

    assert_allclose(
        rslt1.params[0:5],
        np.r_[0.75330405, -0.71643228, -2.49091288, -0.00959806, 0.00450254],
        rtol=1e-4,
        atol=1e-4,
    )

    assert_allclose(
        rslt2.params[0:5],
        np.r_[0.79338836, -0.7599833, -0.64149356, -0.24772884, 0.10775366],
        rtol=1e-4,
        atol=1e-4,
    )

    for rslt in rslt1, rslt2:
        cp = rslt.cov_params()
        p = len(rslt.params)
        if rslt is rslt1:
            assert_equal(cp.shape, np.r_[p, p])
            np.linalg.cholesky(cp)
        else:
            assert_equal(cp.shape, np.r_[p,])
            assert_equal(cp > 0, True * np.ones(p))


def test_simple_poisson_vb():
    rs = np.random.RandomState(3237821)
    y, exog_fe, exog_vc, ident = gen_simple_poisson(10, 10, 1)
    exog_vc = sparse.csr_array(exog_vc)

    glmm1 = PoissonBayesMixedGLM(y, exog_fe, exog_vc, ident, vcp_p=0.5)
    rslt1 = glmm1.fit_map(rng=rs)

    glmm2 = PoissonBayesMixedGLM(y, exog_fe, exog_vc, ident, vcp_p=0.5)
    rslt2 = glmm2.fit_vb(rslt1.params, rng=rs)

    rslt1.summary()
    rslt2.summary()

    assert_allclose(
        rslt1.params[0:5],
        np.r_[-0.07233493, -0.06706505, -0.47159649, 1.12575122, -1.02442201],
        rtol=1e-4,
        atol=1e-4,
    )

    assert_allclose(
        rslt1.cov_params().flat[0:5],
        np.r_[0.00790914, 0.00080666, -0.00050719, 0.00022648, 0.00046235],
        rtol=1e-4,
        atol=1e-4,
    )

    # The VB values changed in 0.16.0, when the Poisson ELBO became closed
    # form (it used a 10 point quadrature rule)
    assert_allclose(
        rslt2.params[0:5],
        np.r_[-0.07089053, -0.06371687, -0.22670944, 1.12856558, -1.26287514],
        rtol=1e-4,
        atol=1e-4,
    )

    assert_allclose(
        rslt2.cov_params()[0:5],
        np.r_[0.00754041, 0.00932921, 0.04507286, 0.02960456, 0.20420758],
        rtol=1e-4,
        atol=1e-4,
    )

    for rslt in rslt1, rslt2:
        cp = rslt.cov_params()
        p = len(rslt.params)
        if rslt is rslt1:
            assert_equal(cp.shape, np.r_[p, p])
            np.linalg.cholesky(cp)
        else:
            assert_equal(cp.shape, np.r_[p,])
            assert_equal(cp > 0, True * np.ones(p))


def test_crossed_logit_vb():
    rs = np.random.RandomState(2378219)
    y, exog_fe, exog_vc, ident = gen_crossed_logit(10, 10, 1, 2)

    glmm1 = BinomialBayesMixedGLM(y, exog_fe, exog_vc, ident, vcp_p=0.5, fe_p=0.5)
    rslt1 = glmm1.fit_map(rng=rs)

    glmm2 = BinomialBayesMixedGLM(y, exog_fe, exog_vc, ident, vcp_p=0.5, fe_p=0.5)
    rslt2 = glmm2.fit_vb(mean=rslt1.params, rng=rs)

    rslt1.summary()
    rslt2.summary()

    assert_allclose(
        rslt1.params[0:5],
        np.r_[
            -5.43073978e-01,
            -2.46197518e00,
            -2.36582801e00,
            -9.64030461e-03,
            2.32701078e-03,
        ],
        rtol=1e-4,
        atol=1e-4,
    )

    assert_allclose(
        rslt1.cov_params().flat[0:5],
        np.r_[
            4.12927123e-02,
            -2.04448923e-04,
            4.64829219e-05,
            1.20377543e-04,
            -1.45003234e-04,
        ],
        rtol=1e-4,
        atol=1e-4,
    )

    assert_allclose(
        rslt2.params[0:5],
        np.r_[-0.70834417, -0.3571011, 0.19126823, -0.36074489, 0.058976],
        rtol=1e-4,
        atol=1e-4,
    )

    assert_allclose(
        rslt2.cov_params()[0:5],
        np.r_[0.05212492, 0.04729656, 0.03916944, 0.25921842, 0.25782576],
        rtol=1e-4,
        atol=1e-4,
    )

    for rslt in rslt1, rslt2:
        cp = rslt.cov_params()
        p = len(rslt.params)
        if rslt is rslt1:
            assert_equal(cp.shape, np.r_[p, p])
            np.linalg.cholesky(cp)
        else:
            assert_equal(cp.shape, np.r_[p,])
            assert_equal(cp > 0, True * np.ones(p))


def test_crossed_logit_vb_formula():
    rs = np.random.RandomState(38292781)
    data = gen_crossed_logit_pandas(10, 10, 1, 2)

    fml = "y ~ fe"
    fml_vc = {"a": "0 + C(a)", "b": "0 + C(b)"}
    glmm1 = BinomialBayesMixedGLM.from_formula(fml, fml_vc, data, vcp_p=0.5)
    rslt1 = glmm1.fit_vb(rng=rs)

    glmm2 = BinomialBayesMixedGLM(
        glmm1.endog, glmm1.exog, glmm1.exog_vc, glmm1.ident, vcp_p=0.5
    )
    rslt2 = glmm2.fit_vb(rng=rs)

    assert_allclose(rslt1.params, rslt2.params, atol=1e-4)

    rslt1.summary()
    rslt2.summary()

    for rslt in rslt1, rslt2:
        cp = rslt.cov_params()
        p = len(rslt.params)
        if rslt is rslt1:
            assert_equal(cp.shape, np.r_[p,])
            assert_equal(cp > 0, True * np.ones(p))
        else:
            assert_equal(cp.shape, np.r_[p,])
            assert_equal(cp > 0, True * np.ones(p))


@pytest.mark.parametrize("formula", [True, False], ids=["formula", "arrays"])
def test_random_effects_term(formula):
    data = gen_crossed_logit_pandas(5, 8, 1, 0.5)
    data["a"] = data["a"].astype(int)
    data["b"] = data["b"].astype(int)
    vc_fml = {"a": "0 + C(a)", "b": "0 + C(b)"}
    model = BinomialBayesMixedGLM.from_formula("y ~ 1", vc_fml, data, vcp_p=0.5)
    if not formula:
        # the same model without names
        model = BinomialBayesMixedGLM(
            model.endog, model.exog, model.exog_vc, model.ident, vcp_p=0.5
        )
    rslt = model.fit_vb(rng=np.random.default_rng(482))
    names = ["a", "b"] if formula else ["VC_1", "VC_2"]

    for label, name in enumerate(names):
        # the random effects of variance component `label`: columns
        # 5 * label, ..., 5 * label + 4 of exog_vc
        cols = np.arange(5 * label, 5 * label + 5)
        expected = pd.DataFrame(
            {"Mean": rslt.vc_mean[cols], "SD": rslt.vc_sd[cols]},
            index=[model.vc_names[i] for i in cols] if formula else cols,
        )
        for term in [name, label, np.int64(label)]:
            re = rslt.random_effects(term)
            assert_allclose(re["Mean"], expected["Mean"])
            assert_allclose(re["SD"], expected["SD"])
            assert_equal(re.index.to_numpy(), expected.index.to_numpy())


@pytest.mark.parametrize(
    "term, exc, match",
    [
        ("c", ValueError, "term must be one of"),
        ("A", ValueError, "term must be one of"),
        (2, ValueError, "term must be between 0 and 1"),
        (-1, ValueError, "term must be between 0 and 1"),
        (1.0, TypeError, "term must be"),
    ],
)
def test_random_effects_term_invalid(term, exc, match):
    data = gen_crossed_logit_pandas(5, 8, 1, 0.5)
    vc_fml = {"a": "0 + C(a)", "b": "0 + C(b)"}
    model = BinomialBayesMixedGLM.from_formula("y ~ 1", vc_fml, data, vcp_p=0.5)
    rslt = model.fit_vb(rng=np.random.default_rng(482))
    with pytest.raises(exc, match=match):
        rslt.random_effects(term)


def test_crossed_poisson_vb():
    rs = np.random.RandomState(32383291)
    y, exog_fe, exog_vc, ident = gen_crossed_poisson(10, 10, 1, 0.5)

    glmm1 = PoissonBayesMixedGLM(y, exog_fe, exog_vc, ident, vcp_p=0.5, fe_p=0.5)
    rslt1 = glmm1.fit_map(rng=rs)

    glmm2 = PoissonBayesMixedGLM(y, exog_fe, exog_vc, ident, vcp_p=0.5, fe_p=0.5)
    rslt2 = glmm2.fit_vb(mean=rslt1.params, rng=rs)

    rslt1.summary()
    rslt2.summary()

    assert_allclose(
        rslt1.params[0:5],
        np.r_[-0.54855281, 0.10458834, -0.68777741, -0.01699925, 0.77200546],
        rtol=1e-4,
        atol=1e-4,
    )

    # The VB values changed in 0.16.0, when the Poisson ELBO became closed
    # form (it used a 10 point quadrature rule)
    assert_allclose(
        rslt2.params[0:5],
        np.r_[-0.54690069, 0.22307719, -0.52610186, -0.06279196, 0.74320363],
        rtol=1e-4,
        atol=1e-4,
    )

    for rslt in rslt1, rslt2:
        cp = rslt.cov_params()
        p = len(rslt.params)
        if rslt is rslt1:
            assert_equal(cp.shape, np.r_[p, p])
            np.linalg.cholesky(cp)
        else:
            assert_equal(cp.shape, np.r_[p,])
            assert_equal(cp > 0, True * np.ones(p))


def test_poisson_formula():

    y, exog_fe, exog_vc, ident = gen_crossed_poisson(10, 10, 1, 0.5)

    for vb in False, True:
        rs = np.random.RandomState(32829182)
        glmm1 = PoissonBayesMixedGLM(y, exog_fe, exog_vc, ident)
        if vb:
            rslt1 = glmm1.fit_vb(rng=rs)
        else:
            rslt1 = glmm1.fit_map(rng=rs)

        # Build categorical variables that match exog_vc
        df = pd.DataFrame({"y": y, "x1": exog_fe[:, 0]})
        z1 = np.zeros(len(y))
        for j, k in enumerate(np.flatnonzero(ident == 0)):
            z1[exog_vc[:, k] == 1] = j
        df["z1"] = z1
        z2 = np.zeros(len(y))
        for j, k in enumerate(np.flatnonzero(ident == 1)):
            z2[exog_vc[:, k] == 1] = j
        df["z2"] = z2

        fml = "y ~ 0 + x1"
        vc_fml = {}
        vc_fml["z1"] = "0 + C(z1)"
        vc_fml["z2"] = "0 + C(z2)"
        glmm2 = PoissonBayesMixedGLM.from_formula(fml, vc_fml, df)
        if vb:
            rslt2 = glmm2.fit_vb(rng=rs)
        else:
            rslt2 = glmm2.fit_map(rng=rs)

        assert_allclose(rslt1.params, rslt2.params, rtol=5e-5, atol=1e-6)

        for rslt in rslt1, rslt2:
            cp = rslt.cov_params()
            p = len(rslt.params)
            if vb:
                assert_equal(cp.shape, np.r_[p,])
                assert_equal(cp > 0, True * np.ones(p))
            else:
                assert_equal(cp.shape, np.r_[p, p])
                np.linalg.cholesky(cp)


def _formula_missing_data(cls):
    rng = np.random.default_rng(3019)
    n = 60
    y = rng.poisson(2, n).astype(float)
    data = pd.DataFrame(
        {
            "y": y % 2 if cls is BinomialBayesMixedGLM else y,
            "x": rng.standard_normal(n),
            "a": np.repeat(list("pqrstu"), 10).astype(object),
            "b": np.tile(list("uvw"), 20).astype(object),
        },
        # duplicated labels, so that rows can only be matched by position
        index=np.repeat(np.arange(n // 2), 2),
    )
    return data


@pytest.mark.parametrize("cls", [BinomialBayesMixedGLM, PoissonBayesMixedGLM])
@pytest.mark.parametrize(
    "missing, vc_vars",
    [
        ({"y": [3]}, "ab"),
        ({"x": [10, 41]}, "ab"),
        ({"a": [20]}, "ab"),
        ({"y": [3], "x": [10], "a": [20], "b": [33]}, "ab"),
        # the same number of rows dropped from the formula of endog and exog
        # and from that of the random effects, but different rows
        ({"y": [3], "a": [20]}, "a"),
    ],
    ids=["endog", "exog", "vc", "all", "endog-and-vc"],
)
def test_from_formula_missing(cls, missing, vc_vars):
    data = _formula_missing_data(cls)
    for col, rows in missing.items():
        data.iloc[rows, data.columns.get_loc(col)] = np.nan
    vc_fml = {v: f"0 + C({v})" for v in vc_vars}
    model = cls.from_formula("y ~ x", vc_fml, data, vcp_p=0.5)
    # the same model created from the rows without missing values
    keep = data[["y", "x", *vc_vars]].notna().all(axis=1).to_numpy()
    ref = cls.from_formula("y ~ x", vc_fml, data.iloc[keep], vcp_p=0.5)

    assert_equal(model.endog.shape[0], keep.sum())
    assert_allclose(model.endog, ref.endog)
    assert_allclose(model.exog, ref.exog)
    assert_allclose(model.exog_vc.toarray(), ref.exog_vc.toarray())
    assert model.vc_names == ref.vc_names
    assert_equal(model.data.frame.index.to_numpy(), np.flatnonzero(keep) // 2)
    params = np.linspace(-0.5, 0.5, len(model.names))
    assert_allclose(model.logposterior(params), ref.logposterior(params), rtol=1e-13)


def test_from_formula_data_dict():
    # data that is not a DataFrame is deprecated, but still works
    data = _formula_missing_data(PoissonBayesMixedGLM)
    vc_fml = {"a": "0 + C(a)", "b": "0 + C(b)"}
    ref = PoissonBayesMixedGLM.from_formula("y ~ x", vc_fml, data)
    data_dict = {col: data[col].to_numpy() for col in data}
    with pytest.warns(DeprecationWarning, match="DataFrames are the only"):
        model = PoissonBayesMixedGLM.from_formula("y ~ x", vc_fml, data_dict)
    assert_allclose(model.exog, ref.exog)
    assert_allclose(model.exog_vc.toarray(), ref.exog_vc.toarray())


def test_from_formula_vc_formulas_mapping():
    from types import MappingProxyType

    data = _formula_missing_data(PoissonBayesMixedGLM)
    vc_fml = {"a": "0 + C(a)", "b": "0 + C(b)"}
    ref = PoissonBayesMixedGLM.from_formula("y ~ x", vc_fml, data)
    model = PoissonBayesMixedGLM.from_formula("y ~ x", MappingProxyType(vc_fml), data)
    assert_allclose(model.exog_vc.toarray(), ref.exog_vc.toarray())
    assert model.vcp_names == ["a", "b"]
    with pytest.raises(TypeError, match="vc_formulas must be a dict"):
        PoissonBayesMixedGLM.from_formula("y ~ x", [("a", "0 + C(a)")], data)


def test_poisson_formula_vcp_vc_names():
    # GH: PoissonBayesMixedGLM.from_formula accepted vcp_names/vc_names but
    # then built `mod` from `x.vcp_names`/`x.vc_names` (the names
    # auto-derived by _BayesMixedGLM.from_formula from vc_formulas), so the
    # caller-supplied override names were always silently discarded.
    y, exog_fe, exog_vc, ident = gen_crossed_poisson(10, 10, 1, 0.5)

    df = pd.DataFrame({"y": y, "x1": exog_fe[:, 0]})
    z1 = np.zeros(len(y))
    for j, k in enumerate(np.flatnonzero(ident == 0)):
        z1[exog_vc[:, k] == 1] = j
    df["z1"] = z1
    z2 = np.zeros(len(y))
    for j, k in enumerate(np.flatnonzero(ident == 1)):
        z2[exog_vc[:, k] == 1] = j
    df["z2"] = z2

    fml = "y ~ 0 + x1"
    vc_fml = {"z1": "0 + C(z1)", "z2": "0 + C(z2)"}

    custom_vcp_names = ["custom_z1", "custom_z2"]
    mod = PoissonBayesMixedGLM.from_formula(
        fml, vc_fml, df, vcp_names=custom_vcp_names
    )
    assert mod.vcp_names == custom_vcp_names

    # default (no override) still falls back to the auto-derived names
    mod_default = PoissonBayesMixedGLM.from_formula(fml, vc_fml, df)
    assert mod_default.vcp_names == ["z1", "z2"]


@pytest.mark.parametrize("cls", [BinomialBayesMixedGLM, PoissonBayesMixedGLM])
def test_from_formula_vcp_vc_names(cls):
    data = gen_crossed_logit_pandas(5, 8, 1, 0.5)
    vc_fml = {"a": "0 + C(a)", "b": "0 + C(b)"}
    vcp_names = ["subject", "block"]
    vc_names = [f"s{k}" for k in range(5)] + [f"b{k}" for k in range(5)]
    model = cls.from_formula(
        "y ~ 1", vc_fml, data, vcp_p=0.5, vcp_names=vcp_names, vc_names=vc_names
    )
    ref = cls.from_formula("y ~ 1", vc_fml, data, vcp_p=0.5)
    assert type(model) is cls
    assert model.vcp_names == vcp_names
    assert model.vc_names == vc_names
    assert model.names == ["Intercept", *vcp_names, *vc_names]
    assert ref.vcp_names == ["a", "b"]
    # Only the names differ: 1 fixed effect, 2 variance parameters and 10
    # random effects
    params = np.linspace(-0.5, 0.5, 13)
    assert_allclose(model.logposterior(params), ref.logposterior(params), rtol=1e-13)

    # The results use the names
    rslt = model.fit_vb(rng=np.random.default_rng(482))
    assert list(rslt.summary().tables[0].index) == ["Intercept", *vcp_names]
    assert list(rslt.cov_params().index) == model.names
    re = rslt.random_effects("block")
    assert list(re.index) == vc_names[5:]
    assert_allclose(re["Mean"], rslt.vc_mean[5:])


@pytest.mark.parametrize("family", ["binomial", "poisson"])
def test_from_formula_matches_arrays(family):
    vcp_p, fe_p = 0.7, 1.5
    model, y, exog_fe, exog_vc, ident = _crossed_model(family, 1, vcp_p, fe_p)
    data = pd.DataFrame(
        {
            "y": y,
            "x": exog_fe[:, 0],
            "a": exog_vc[:, :5] @ np.arange(5),
            "b": exog_vc[:, 5:] @ np.arange(5),
        }
    )
    data["a"] = data["a"].astype(int)
    data["b"] = data["b"].astype(int)
    vc_fml = {"a": "0 + C(a)", "b": "0 + C(b)"}
    cls = type(model)
    model_f = cls.from_formula("y ~ 0 + x", vc_fml, data, vcp_p=vcp_p, fe_p=fe_p)

    assert type(model_f) is cls
    assert_allclose(model_f.endog, y)
    assert_allclose(model_f.exog, exog_fe)
    assert sparse.issparse(model_f.exog_vc)
    assert_allclose(model_f.exog_vc.toarray(), exog_vc)
    assert_equal(model_f.ident, ident)
    assert model_f.fep_names == ["x"]
    assert model_f.vcp_names == ["a", "b"]
    vc_names = [f"C(a)[{k}]" for k in range(5)] + [f"C(b)[{k}]" for k in range(5)]
    assert model_f.vc_names == vc_names
    assert model_f.names == ["x", "a", "b"] + vc_names
    # same priors
    params = np.random.default_rng(2290).normal(scale=0.5, size=13)
    assert_allclose(
        model_f.logposterior(params), model.logposterior(params), rtol=1e-13
    )


def test_scale_vb():
    rs = np.random.RandomState(3228171)
    y, exog_fe, exog_vc, ident = gen_simple_logit(10, 10, 0)
    exog_fe -= exog_fe.mean(0)
    exog_fe /= exog_fe.std(0)
    exog_vc = sparse.csr_array(exog_vc)

    rslts = []
    for scale_fe in False, True:
        glmm = BinomialBayesMixedGLM(y, exog_fe, exog_vc, ident, vcp_p=0.5, fe_p=0.5)
        rslt = glmm.fit_vb(scale_fe=scale_fe, rng=rs)
        rslts.append(rslt)

    assert_allclose(rslts[0].params, rslts[1].params, rtol=1e-4)


def test_scale_map():

    y, exog_fe, exog_vc, ident = gen_simple_logit(10, 10, 0)
    exog_fe -= exog_fe.mean(0)
    exog_fe /= exog_fe.std(0)
    exog_vc = sparse.csr_array(exog_vc)

    rslts = []
    for scale_fe in False, True:
        rs = np.random.RandomState(322817)
        glmm = BinomialBayesMixedGLM(y, exog_fe, exog_vc, ident, vcp_p=0.5, fe_p=0.5)
        rslt = glmm.fit_map(scale_fe=scale_fe, rng=rs)
        rslts.append(rslt)

    assert_allclose(rslts[0].params, rslts[1].params, rtol=1e-4)


def _unscaled_poisson(constant):
    # Poisson data with two covariates whose means and standard deviations
    # are far from 0 and 1, with or without a constant column
    rng = np.random.default_rng(2611)
    exog_vc = np.kron(np.eye(10), np.ones((10, 1)))
    x = rng.normal([5.0, -3.0], [3.0, 2.0], size=(100, 2))
    lp = 0.1 * x[:, 0] - 0.05 * x[:, 1] + exog_vc @ (0.5 * rng.normal(size=10))
    exog = x
    if constant:
        exog = np.column_stack([np.ones(100), x])
        lp -= 1
    y = rng.poisson(np.exp(lp))
    ident = np.zeros(10, dtype=int)

    # The design matrix that scale_fe fits, and the matrix that maps its
    # coefficients to those of exog: x @ b = xs @ bs with b = tmat @ bs
    mn = x.mean(0)
    sc = x.std(0)
    if constant:
        # the intercept absorbs the centering
        xs = np.column_stack([np.ones(100), (x - mn) / sc])
        tmat = np.eye(3)
        tmat[0, 1:] = -mn / sc
        tmat[1:, 1:] = np.diag(1 / sc)
    else:
        xs = x / sc
        tmat = np.diag(1 / sc)
    return y, exog, exog_vc, ident, xs, tmat


@pytest.mark.parametrize("constant", [True, False], ids=["constant", "no-constant"])
@pytest.mark.parametrize("method", ["fit_map", "fit_vb"])
def test_scale_fe_back_transform(method, constant):
    y, exog, exog_vc, ident, xs, tmat = _unscaled_poisson(constant)
    k = exog.shape[1]
    model = PoissonBayesMixedGLM(y, exog, exog_vc, ident, vcp_p=0.5)
    rslt = getattr(model, method)(scale_fe=True, rng=np.random.default_rng(10))
    # model.exog is restored
    assert_equal(model.exog, exog)

    # The same fit with the scaled design matrix, transformed by hand
    ref_model = PoissonBayesMixedGLM(y, xs, exog_vc, ident, vcp_p=0.5)
    ref = getattr(ref_model, method)(rng=np.random.default_rng(10))
    # Both fits find the same interior optimum
    assert_allclose(rslt.params[:k], tmat @ ref.params[:k], rtol=1e-6, atol=1e-8)
    assert_allclose(rslt.params[k:], ref.params[k:], rtol=1e-6, atol=1e-8)
    # The same linear predictor
    assert_allclose(
        rslt.predict(which="linear"), ref.predict(which="linear"), rtol=1e-6
    )

    if method == "fit_map":
        # cov of (tmat @ b_fe, b_other). The two fits stop at slightly
        # different points (the optimizer path depends on the last bits of
        # the scaled design matrix), and the inverse Hessian amplifies that,
        # so compare at fixed params: the covariance of the reference model
        # at the params of rslt mapped back to the scaled design.
        params_scaled = np.array(rslt.params, dtype=float)
        params_scaled[:k] = np.linalg.solve(tmat, params_scaled[:k])
        hess = numdiff.approx_fprime(
            params_scaled, lambda p: -ref_model.logposterior_grad(p)
        )
        trans = np.eye(len(rslt.params))
        trans[:k, :k] = tmat
        expected = trans @ np.linalg.inv(hess) @ trans.T
        # Both Hessians are forward differences of the gradient, with errors
        # of order sqrt(eps) relative to their largest entries, amplified by
        # the condition number in the inverse; a wrong back-transform gives
        # errors of order 1.
        atol = 1e-6 * np.abs(expected).max()
        assert_allclose(rslt.cov_params(), expected, rtol=1e-5, atol=atol)
    else:
        # independent normal parameters under the variational approximation
        va = ref.cov_params()
        assert_allclose(rslt.cov_params()[:k], tmat**2 @ va[:k], rtol=1e-5)
        assert_allclose(rslt.cov_params()[k:], va[k:], rtol=1e-5)


@pytest.mark.parametrize("method", ["fit_map", "fit_vb"])
def test_scale_fe_integer_exog(method):
    # Integer covariates, e.g. counts or ages in years
    y, exog, exog_vc, ident, _, _ = _unscaled_poisson(True)
    exog_int = np.round(exog).astype(np.int64)
    model_int = PoissonBayesMixedGLM(y, exog_int, exog_vc, ident, vcp_p=0.5)
    rslt_int = getattr(model_int, method)(scale_fe=True, rng=np.random.default_rng(3))
    exog_float = exog_int.astype(float)
    model = PoissonBayesMixedGLM(y, exog_float, exog_vc, ident, vcp_p=0.5)
    rslt = getattr(model, method)(scale_fe=True, rng=np.random.default_rng(3))
    assert_allclose(rslt_int.params, rslt.params, rtol=1e-8)
    # The column means and standard deviations are computed from the integer
    # array, and on some platforms (macOS arm64) they round differently. The
    # covariance of fit_map is the inverse of a finite-difference Hessian,
    # which changes by up to about 1e-7 of its largest entry with rounding
    # differences, more in relative terms for the small entries.
    cov = rslt.cov_params()
    atol = 1e-6 * np.abs(cov).max()
    assert_allclose(rslt_int.cov_params(), cov, rtol=1e-6, atol=atol)


@pytest.mark.parametrize(
    "method, kwargs, match",
    [
        ("fit_map", {"method": "no-such-method"}, "no-such-method"),
        ("fit_vb", {"fit_method": "no-such-method"}, "no-such-method"),
        ("fit_vb", {"mean": np.zeros(3)}, "mean has incorrect length"),
    ],
    ids=["fit_map-method", "fit_vb-method", "fit_vb-mean"],
)
def test_scale_fe_exog_restored_after_error(method, kwargs, match):
    # A fit with scale_fe=True that raises, for example for a misspelled
    # optimizer, leaves model.exog as it was, so that the next fit of the
    # model is right
    y, exog, exog_vc, ident, _, _ = _unscaled_poisson(True)
    model = PoissonBayesMixedGLM(y, exog, exog_vc, ident, vcp_p=0.5)
    with pytest.raises(ValueError, match=match):
        getattr(model, method)(scale_fe=True, **kwargs)
    assert_equal(model.exog, exog)

    rslt = getattr(model, method)(scale_fe=True, rng=np.random.default_rng(10))
    ref_model = PoissonBayesMixedGLM(y, exog, exog_vc, ident, vcp_p=0.5)
    ref = getattr(ref_model, method)(scale_fe=True, rng=np.random.default_rng(10))
    assert_allclose(rslt.params, ref.params, rtol=1e-10)


@pytest.mark.parametrize("convert", [list, pd.Series, lambda x: x[:, None]])
def test_fit_vb_start_array_like(convert):
    y, exog_fe, exog_vc, ident = gen_simple_poisson(10, 10, 1)
    model = PoissonBayesMixedGLM(y, exog_fe, exog_vc, ident, vcp_p=0.5)
    mean = np.linspace(-0.2, 0.2, 13)
    sd = np.linspace(0.5, 0.9, 13)
    ref = model.fit_vb(mean=mean, sd=sd)
    rslt = model.fit_vb(mean=convert(mean), sd=convert(sd))
    assert_allclose(rslt.params, ref.params, rtol=1e-10)
    assert_allclose(rslt.cov_params(), ref.cov_params(), rtol=1e-10)


@pytest.mark.parametrize("method", ["fit_map", "fit_vb"])
def test_fit_minim_opts(method):
    y, exog_fe, exog_vc, ident = gen_simple_poisson(10, 10, 1)
    model = PoissonBayesMixedGLM(y, exog_fe, exog_vc, ident, vcp_p=0.5)
    with pytest.raises(TypeError, match="minim_opts must be a dict"):
        getattr(model, method)(minim_opts=[("maxiter", 2)])


@pytest.mark.parametrize(
    "method, arg",
    [("fit_map", "scale_fe"), ("fit_vb", "scale_fe"), ("fit_vb", "verbose")],
)
def test_fit_bool_args(method, arg):
    y, exog_fe, exog_vc, ident = gen_simple_poisson(10, 10, 1)
    model = PoissonBayesMixedGLM(y, exog_fe, exog_vc, ident, vcp_p=0.5)
    with pytest.raises(TypeError, match=f"{arg} must be a bool"):
        getattr(model, method)(**{arg: np.array([True, False])})


def test_doc_examples():

    rs = np.random.RandomState(8767)
    n = 200
    m = 20
    data = pd.DataFrame({"Year": rs.uniform(0, 1, n), "Village": rs.randint(0, m, n)})
    data["year_cen"] = data["Year"] - data.Year.mean()

    # Binomial outcome
    lpr = rs.normal(size=m)[data.Village]
    lpr += rs.normal(size=m)[data.Village] * data.year_cen
    y = rs.uniform(size=n) < 1 / (1 + np.exp(-lpr))
    data["y"] = y.astype(int)

    # These lines should agree with the example in the class docstring.
    random = {"a": "0 + C(Village)", "b": "0 + C(Village)*year_cen"}
    model = BinomialBayesMixedGLM.from_formula("y ~ year_cen", random, data)
    result = model.fit_vb(rng=rs)
    _ = result

    # Poisson outcome
    lpr = rs.normal(size=m)[data.Village]
    lpr += rs.normal(size=m)[data.Village] * data.year_cen
    data["y"] = rs.poisson(np.exp(lpr))

    # These lines should agree with the example in the class docstring.
    random = {"a": "0 + C(Village)", "b": "0 + C(Village)*year_cen"}
    model = PoissonBayesMixedGLM.from_formula("y ~ year_cen", random, data)
    result = model.fit_vb(rng=rs)
    _ = result


def test_fit_is_fit_map():
    # _BayesMixedGLM.fit (inherited unchanged by BinomialBayesMixedGLM and
    # PoissonBayesMixedGLM -- neither subclass defines its own `fit`) is
    # documented as being "equivalent to fit_map". Every other test in
    # this file calls fit_map/fit_vb directly, so the base fit() method
    # itself is otherwise never exercised. Check that it actually returns
    # the BayesMixedGLMResults produced by fit_map (it previously fell
    # off the end of the function without a `return`, so it always
    # returned None), and that the returned params are, like a directly
    # computed fit_map() result, an (approximate) stationary point of the
    # log-posterior.
    y, exog_fe, exog_vc, ident = gen_simple_logit(10, 10, 2)
    exog_vc = sparse.csr_array(exog_vc)

    glmm = BinomialBayesMixedGLM(y, exog_fe, exog_vc, ident, vcp_p=0.5)
    rslt = glmm.fit()

    assert isinstance(rslt, BayesMixedGLMResults)
    assert_allclose(
        glmm.logposterior_grad(rslt.params), np.zeros_like(rslt.params), atol=1e-3
    )


@pytest.mark.parametrize("arg", ["exog", "exog_vc", "both"])
@pytest.mark.parametrize("cls", [BinomialBayesMixedGLM, PoissonBayesMixedGLM])
def test_init_exog_lists(cls, arg):
    y, exog_fe, exog_vc, ident = gen_simple_logit(5, 10, 2)
    ref = cls(y, exog_fe, exog_vc, ident)
    exog_fe_list = exog_fe if arg == "exog_vc" else exog_fe.tolist()
    exog_vc_list = exog_vc if arg == "exog" else exog_vc.tolist()
    model = cls(y, exog_fe_list, exog_vc_list, ident)
    assert_allclose(model.exog, exog_fe)
    assert_allclose(model.exog_vc.toarray(), exog_vc)
    assert model.fep_names == ["FE_1", "FE_2"]
    # 2 fixed effects, 1 variance parameter and 5 random effects
    params = np.linspace(-0.5, 0.5, 8)
    assert_allclose(model.logposterior(params), ref.logposterior(params), rtol=1e-13)


@pytest.mark.parametrize("cls", [BinomialBayesMixedGLM, PoissonBayesMixedGLM])
def test_init_one_column_array_like(cls):
    y, exog_fe, exog_vc, ident = gen_simple_logit(5, 10, 2)
    # one fixed effect and one random effect
    ref = cls(y, exog_fe[:, :1], exog_vc[:, :1], ident[:1])
    params = np.array([0.3, -0.2, 0.4])
    for exog, names in [
        (exog_fe[:, 0].tolist(), ["FE_1"]),
        (pd.Series(exog_fe[:, 0], name="x"), ["x"]),
        (pd.DataFrame({"x": exog_fe[:, 0]}), ["x"]),
    ]:
        model = cls(y, exog, exog_vc[:, 0].tolist(), ident[:1])
        assert_allclose(model.exog, exog_fe[:, :1])
        assert_allclose(model.exog_vc.toarray(), exog_vc[:, :1])
        assert model.fep_names == names
        assert_allclose(
            model.logposterior(params), ref.logposterior(params), rtol=1e-13
        )


@pytest.mark.parametrize("arg", ["exog", "exog_vc"])
def test_init_exog_3d(arg):
    y, exog_fe, exog_vc, ident = gen_simple_logit(5, 10, 2)
    args = {"exog": exog_fe, "exog_vc": exog_vc}
    args[arg] = np.stack([args[arg], args[arg]], axis=2)
    with pytest.raises(ValueError, match=f"{arg} is required to have ndim 2"):
        BinomialBayesMixedGLM(y, args["exog"], args["exog_vc"], ident)


@pytest.mark.parametrize("convert", [list, pd.Series, np.asarray])
def test_ident_array_like(convert):
    y, exog_fe, exog_vc, _ = gen_simple_logit(5, 10, 2)
    ident = np.array([0, 0, 1, 1, 1])
    ref = BinomialBayesMixedGLM(y, exog_fe, exog_vc, ident)
    model = BinomialBayesMixedGLM(y, exog_fe, exog_vc, convert(ident.tolist()))
    assert_equal(model.ident, ident)
    # one variance parameter per distinct value of ident
    assert model.k_vcp == 2
    assert model.vcp_names == ["VC_1", "VC_2"]
    # 2 fixed effects, 2 variance parameters and 5 random effects
    params = np.linspace(-0.5, 0.5, 9)
    assert_allclose(model.logposterior(params), ref.logposterior(params), rtol=1e-13)


@pytest.mark.parametrize(
    "labels, expected",
    [
        ([1, 1, 2, 2, 2], [0, 0, 1, 1, 1]),
        ([3, 3, 7, 7, 7], [0, 0, 1, 1, 1]),
        ([7, 7, 3, 3, 3], [1, 1, 0, 0, 0]),
    ],
    ids=["one-based", "gap", "unsorted"],
)
@pytest.mark.parametrize("cls", [BinomialBayesMixedGLM, PoissonBayesMixedGLM])
def test_ident_relabelled(cls, labels, expected):
    # Labels other than 0, 1, ..., k - 1 give the model of the labels
    # 0, 1, ..., k - 1 in sorted order: one variance parameter per distinct
    # label, no unused ones
    y, exog_fe, exog_vc, _ = gen_simple_logit(5, 10, 2)
    ref = cls(y, exog_fe, exog_vc, expected)
    model = cls(y, exog_fe, exog_vc, np.array(labels))
    assert_equal(model.ident, expected)
    assert model.k_vcp == 2
    assert model.names == ["FE_1", "FE_2", "VC_1", "VC_2"]

    # The same log posterior, ELBO and gradients at the same parameters:
    # 2 fixed effects, 2 variance parameters and 5 random effects
    params = np.linspace(-0.5, 0.5, 9)
    sd = np.linspace(0.3, 0.7, 9)
    assert_allclose(model.logposterior(params), ref.logposterior(params), rtol=1e-13)
    assert_allclose(
        model.logposterior_grad(params), ref.logposterior_grad(params), rtol=1e-13
    )
    assert_allclose(model.vb_elbo(params, sd), ref.vb_elbo(params, sd), rtol=1e-13)
    grads = model.vb_elbo_grad(params, sd)
    ref_grads = ref.vb_elbo_grad(params, sd)
    for grad, ref_grad in zip(grads, ref_grads, strict=True):
        assert_allclose(grad, ref_grad, rtol=1e-13)

    # Custom names of the variance components, in the sorted order of the
    # labels
    model = cls(y, exog_fe, exog_vc, np.array(labels), vcp_names=["a", "b"])
    ref = cls(y, exog_fe, exog_vc, expected, vcp_names=["a", "b"])
    rslt = model.fit_vb(rng=np.random.default_rng(1708))
    ref_rslt = ref.fit_vb(rng=np.random.default_rng(1708))
    assert_allclose(rslt.params, ref_rslt.params, rtol=1e-10)
    summ = rslt.summary().tables[0]
    assert list(summ.index) == ["FE_1", "FE_2", "a", "b"]
    assert_allclose(summ["Post. Mean"], rslt.params[:4])
    assert_allclose(summ["Post. SD"], np.sqrt(rslt.cov_params()[:4]))
    for term in ["b", 1]:
        re = rslt.random_effects(term)
        ref_re = ref_rslt.random_effects(term)
        assert_equal(re.index.to_numpy(), np.flatnonzero(np.array(expected) == 1))
        assert_allclose(re["Mean"], ref_re["Mean"], rtol=1e-10)


@pytest.mark.parametrize("cls", [BinomialBayesMixedGLM, PoissonBayesMixedGLM])
@pytest.mark.parametrize(
    "form, names",
    [
        (lambda x: x[:, 0], ["FE_1"]),
        (lambda x: pd.Series(x[:, 0], name="x1"), ["x1"]),
        (lambda x: pd.DataFrame({"x1": x[:, 0]}), ["x1"]),
    ],
    ids=["ndarray-1d", "series", "dataframe"],
)
def test_init_one_fixed_effect(cls, form, names):
    y, exog_fe, exog_vc, ident = gen_simple_logit(5, 10, 2)
    ref = cls(y, exog_fe[:, :1], exog_vc, ident)
    model = cls(y, form(exog_fe), exog_vc, ident)
    assert model.exog.shape == (50, 1)
    assert model.fep_names == names
    assert model.k_fep == 1
    params = np.linspace(-0.5, 0.5, 7)
    assert_allclose(model.logposterior(params), ref.logposterior(params), rtol=1e-13)


@pytest.mark.parametrize(
    "form",
    [lambda z: z[:, 0], lambda z: pd.Series(z[:, 0], name="g")],
    ids=["ndarray-1d", "series"],
)
def test_init_one_random_effect(form):
    y, exog_fe, exog_vc, _ = gen_simple_logit(5, 10, 2)
    ident = np.zeros(1, dtype=int)
    ref = BinomialBayesMixedGLM(y, exog_fe, exog_vc[:, :1], ident)
    model = BinomialBayesMixedGLM(y, exog_fe, form(exog_vc), ident)
    assert model.exog_vc.shape == (50, 1)
    assert model.k_vc == 1
    params = np.linspace(-0.5, 0.5, 4)
    assert_allclose(model.logposterior(params), ref.logposterior(params), rtol=1e-13)


def test_init_names():
    y, exog_fe, exog_vc, _ = gen_simple_logit(5, 10, 2)
    ident = np.array([0, 0, 1, 1, 1])
    model = BinomialBayesMixedGLM(
        y,
        exog_fe,
        exog_vc,
        ident,
        fep_names=["f1", "f2"],
        vcp_names=["v1", "v2"],
        vc_names=["a", "b", "c", "d", "e"],
    )
    assert model.names == ["f1", "f2", "v1", "v2", "a", "b", "c", "d", "e"]
    # default names
    model = BinomialBayesMixedGLM(y, exog_fe, exog_vc, ident)
    assert model.names == ["FE_1", "FE_2", "VC_1", "VC_2"]
    assert model.vc_names is None


@pytest.mark.parametrize(
    "value, exc, match",
    [
        (0, ValueError, "must be positive"),
        (0.0, ValueError, "must be positive"),
        (np.nan, ValueError, "must be positive"),
        (None, TypeError, "must be float_like"),
    ],
    ids=["int-zero", "zero", "nan", "none"],
)
@pytest.mark.parametrize("arg", ["vcp_p", "fe_p"])
def test_prior_sd_raises(arg, value, exc, match):
    # A zero or NaN prior standard deviation gave a NaN log posterior
    y, exog_fe, exog_vc, ident = gen_simple_logit(5, 10, 2)
    with pytest.raises(exc, match=f"{arg} {match}"):
        BinomialBayesMixedGLM(y, exog_fe, exog_vc, ident, **{arg: value})


@pytest.mark.parametrize(
    "value, expected, match",
    [
        (-0.5, 0.5, "is used as its absolute value"),
        ("0.5", 0.5, "A str or a bool is deprecated"),
        (True, 1.0, "A str or a bool is deprecated"),
        (np.True_, 1.0, "A str or a bool is deprecated"),
    ],
    ids=["negative", "str", "bool", "numpy-bool"],
)
@pytest.mark.parametrize("arg", ["vcp_p", "fe_p"])
@pytest.mark.parametrize("cls", [BinomialBayesMixedGLM, PoissonBayesMixedGLM])
def test_prior_sd_deprecated(cls, arg, value, expected, match):
    # These values ran, with the prior standard deviation `expected`: only
    # its square is used
    y, exog_fe, exog_vc, ident = gen_simple_logit(5, 10, 2)
    ref = cls(y, exog_fe, exog_vc, ident, **{arg: expected})
    with pytest.warns(FutureWarning, match=match):
        model = cls(y, exog_fe, exog_vc, ident, **{arg: value})
    assert_allclose(getattr(model, arg), expected, rtol=1e-15)
    # 2 fixed effects, 1 variance parameter and 5 random effects
    params = np.linspace(-0.5, 0.5, 8)
    sd = np.linspace(0.3, 0.7, 8)
    assert_allclose(model.logposterior(params), ref.logposterior(params), rtol=1e-13)
    assert_allclose(model.vb_elbo(params, sd), ref.vb_elbo(params, sd), rtol=1e-13)

    # from_formula: one warning, the same model
    data = gen_crossed_logit_pandas(5, 8, 1, 0.5)
    vc_fml = {"a": "0 + C(a)"}
    ref = cls.from_formula("y ~ 1", vc_fml, data, **{arg: expected})
    with pytest.warns(FutureWarning, match=match) as record:
        model = cls.from_formula("y ~ 1", vc_fml, data, **{arg: value})
    assert len([w for w in record if w.category is FutureWarning]) == 1
    params = np.linspace(-0.5, 0.5, len(ref.names))
    assert_allclose(model.logposterior(params), ref.logposterior(params), rtol=1e-13)


@pytest.mark.parametrize(
    "arg, value, match",
    [
        ("exog", np.ones((50, 2, 2)), "exog"),
        ("exog_vc", np.ones((50, 5, 2)), "exog_vc"),
        ("exog_vc", None, "exog_vc is required"),
        (
            "exog_vc",
            sparse.coo_array(np.ones(50)),
            r"sparse exog_vc must be two-dimensional, .* has shape \(50,\)",
        ),
        ("ident", np.zeros(4, dtype=int), "len.ident. should match"),
        ("ident", np.zeros(5), "ident must have an integer dtype"),
        ("vcp_names", ["v1", "v2"], "lengths of vcp_names and ident"),
    ],
    ids=[
        "exog-3d",
        "exog_vc-3d",
        "exog_vc-none",
        "exog_vc-sparse-1d",
        "ident-length",
        "ident-float",
        "vcp_names",
    ],
)
def test_init_raises(arg, value, match):
    y, exog_fe, exog_vc, ident = gen_simple_logit(5, 10, 2)
    kwargs = {"exog": exog_fe, "exog_vc": exog_vc, "ident": ident, arg: value}
    with pytest.raises(ValueError, match=match):
        PoissonBayesMixedGLM(y, **kwargs)


@pytest.mark.parametrize(
    "endog",
    [np.zeros(50), 1.0 + (np.arange(50) % 2), np.arange(50) % 3],
    ids=["all-zero", "one-two", "three-values"],
)
def test_binomial_endog_values(endog):
    y, exog_fe, exog_vc, ident = gen_simple_logit(5, 10, 2)
    with pytest.raises(ValueError, match="endog values must be 0 and 1"):
        BinomialBayesMixedGLM(endog, exog_fe, exog_vc, ident)


@pytest.mark.parametrize(
    "ident, match",
    [
        (np.zeros((5, 1), dtype=int), "ident must have"),
        (np.zeros((1, 5), dtype=int), "ident must have"),
        (0, "ident must have"),
        (None, "ident is required"),
    ],
    ids=["column", "row", "scalar", "none"],
)
def test_ident_rejects_non_1d(ident, match):
    y, exog_fe, exog_vc, _ = gen_simple_logit(5, 10, 2)
    with pytest.raises(ValueError, match=match):
        BinomialBayesMixedGLM(y, exog_fe, exog_vc, ident)


@pytest.mark.parametrize(
    "yname, model_class",
    [("y_bin", BinomialBayesMixedGLM), ("y_pois", PoissonBayesMixedGLM)],
)
def test_r_rstan(yname, model_class):
    # see results/generate_results_bayes_mixed_glm.R
    path = Path(__file__).parent / "results"
    data = pd.read_csv(path / "gee_small_sample.csv")
    ref = pd.read_csv(path / "bayes_mixed_glm_rstan.csv")
    ref = ref[ref["endog"] == yname]
    exog = np.column_stack((np.ones(len(data)), data["x1"], data["x2"]))
    # a random intercept and a random slope of x1 for each group
    dummies = pd.get_dummies(data["id"]).to_numpy(float)
    exog_vc = np.column_stack((dummies, dummies * exog[:, 1:2]))
    ident = np.repeat([0, 1], dummies.shape[1])
    endog = data[yname].to_numpy(float)
    model = model_class(endog, exog, exog_vc, ident, vcp_p=0.2, fe_p=2)

    # joint posterior mode and Laplace approximation: rstan::optimizing
    res = model.fit_map(rng=1, minim_opts={"gtol": 1e-6})
    assert_allclose(res.params, ref["map"], rtol=1e-6, atol=1e-7)
    assert_allclose(np.sqrt(np.diag(res.cov_params())), ref["map_se"], rtol=1e-6)

    # rstan::vb is stochastic. The simulation standard errors in the reference
    # file are below 0.01 (average 0.004).
    res = model.fit_vb(rng=1)
    assert_allclose(res.params, ref["vb_mean"], atol=0.03)
    assert_allclose(np.sqrt(res.cov_params()), ref["vb_sd"], rtol=0.03)


def _one_effect_data():
    rng = np.random.default_rng(6512)
    exog = np.column_stack((np.ones(100), rng.standard_normal(100)))
    exog_vc = rng.standard_normal(100)
    endog = rng.poisson(np.exp(0.2 * exog[:, 1] + 0.3 * exog_vc))
    return endog, exog, exog_vc, np.zeros(1, dtype=int)


def test_sparse_exog_vc_1d_deprecated():
    endog, exog, exog_vc, ident = _one_effect_data()
    ref = PoissonBayesMixedGLM(endog, exog, exog_vc[:, None], ident)
    with pytest.warns(FutureWarning, match="1-dim sparse exog_vc"):
        model = PoissonBayesMixedGLM(endog, exog, sparse.coo_array(exog_vc), ident)
    assert_allclose(model.exog_vc.toarray(), ref.exog_vc.toarray())
    params = np.linspace(-0.5, 0.5, ref.k_fep + ref.k_vcp + ref.k_vc)
    assert_allclose(model.logposterior(params), ref.logposterior(params), rtol=1e-13)


def test_from_formula_vc_formulas_series_deprecated():
    data = _formula_missing_data(PoissonBayesMixedGLM)
    vc_fml = {"a": "0 + C(a)", "b": "0 + C(b)"}
    ref = PoissonBayesMixedGLM.from_formula("y ~ x", vc_fml, data)
    with pytest.warns(FutureWarning, match="vc_formulas that are not a dict"):
        model = PoissonBayesMixedGLM.from_formula("y ~ x", pd.Series(vc_fml), data)
    assert_allclose(model.exog_vc.toarray(), ref.exog_vc.toarray())
    assert model.vcp_names == ["a", "b"]
    repeated = pd.Series(["0 + C(a)", "0 + C(b)"], index=["a", "a"])
    with pytest.raises(TypeError, match="vc_formulas must be a dict"):
        PoissonBayesMixedGLM.from_formula("y ~ x", repeated, data)


class _Options:
    def __init__(self, options):
        self._options = options

    def keys(self):
        return self._options.keys()

    def __getitem__(self, key):
        return self._options[key]


@pytest.mark.parametrize("kind", [pd.Series, _Options])
@pytest.mark.parametrize("method", ["fit_map", "fit_vb"])
def test_fit_minim_opts_keys_deprecated(method, kind):
    endog, exog, exog_vc, ident = _one_effect_data()
    model = PoissonBayesMixedGLM(endog, exog, exog_vc[:, None], ident)
    kwds = {"rng": 3} if method == "fit_map" else {"mean": np.zeros(4)}
    if method == "fit_vb":
        kwds["sd"] = np.ones(4)
    options = {"maxiter": 100}
    expected = getattr(model, method)(minim_opts=options, **kwds)
    with pytest.warns(FutureWarning, match="minim_opts that are not a dict"):
        res = getattr(model, method)(minim_opts=kind(options), **kwds)
    assert_allclose(res.params, expected.params, rtol=1e-10)
