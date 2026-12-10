
import numpy as np
from numpy.testing import assert_allclose, assert_equal
import pandas as pd
import pytest
from scipy import sparse
from scipy.optimize import approx_fprime
from scipy.special import expit

from statsmodels.genmod.bayes_mixed_glm import (
    BayesMixedGLMResults,
    BinomialBayesMixedGLM,
    PoissonBayesMixedGLM,
)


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

    assert_allclose(
        rslt2.params[0:5],
        np.r_[-0.07088814, -0.06373107, -0.22770786, 1.12923746, -1.26161339],
        rtol=1e-4,
        atol=1e-4,
    )

    assert_allclose(
        rslt2.cov_params()[0:5],
        np.r_[0.00747782, 0.0092554, 0.04508904, 0.02934488, 0.20312746],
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

    assert_allclose(
        rslt2.params[0:5],
        np.r_[-0.54691502, 0.22297158, -0.52673802, -0.06218684, 0.74385237],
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
        # cov of (tmat @ b_fe, b_other)
        trans = np.eye(len(rslt.params))
        trans[:k, :k] = tmat
        expected = trans @ ref.cov_params() @ trans.T
        atol = 1e-8 * np.abs(expected).max()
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
    assert_allclose(rslt_int.cov_params(), rslt.cov_params(), rtol=1e-8)


@pytest.mark.parametrize("convert", [list, pd.Series, lambda x: x[:, None]])
def test_fit_vb_start_array_like(convert):
    y, exog_fe, exog_vc, ident = gen_simple_poisson(10, 10, 1)
    model = PoissonBayesMixedGLM(y, exog_fe, exog_vc, ident, vcp_p=0.5)
    mean = np.linspace(-0.2, 0.2, 13)
    sd = np.linspace(0.5, 0.9, 13)
    ref = model.fit_vb(mean=mean, sd=sd)
    rslt = model.fit_vb(mean=convert(mean), sd=convert(sd))
    assert_allclose(rslt.params, ref.params, rtol=1e-12)
    assert_allclose(rslt.cov_params(), ref.cov_params(), rtol=1e-12)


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
    "ident, match",
    [
        (np.zeros((5, 1), dtype=int), "ident must have"),
        (np.zeros((1, 5), dtype=int), "ident must have"),
        (0, "ident must have"),
        (None, "ident must be a one-dimensional array"),
    ],
    ids=["column", "row", "scalar", "none"],
)
def test_ident_rejects_non_1d(ident, match):
    y, exog_fe, exog_vc, _ = gen_simple_logit(5, 10, 2)
    with pytest.raises(ValueError, match=match):
        BinomialBayesMixedGLM(y, exog_fe, exog_vc, ident)
