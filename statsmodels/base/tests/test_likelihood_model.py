"""
Tests of LikelihoodModel, GenericLikelihoodModel and their results classes

A Poisson regression written as a GenericLikelihoodModel with closed-form
derivatives is compared with the Poisson model of statsmodels.discrete and
with hand-computed statistics. A normal model without exog, which has
closed-form maximum likelihood estimates, checks the models without exog.
"""

from statsmodels.compat.python import PYTHON_IMPL_WASM

import numpy as np
from numpy.testing import assert_allclose
import pandas as pd
import pytest
from scipy import stats
from scipy.special import gammaln

from statsmodels.base.model import (
    GenericLikelihoodModel,
    LikelihoodModel,
)
from statsmodels.discrete.discrete_model import (
    Logit,
    MNLogit,
    NegativeBinomial,
    Poisson,
)
from statsmodels.genmod import families
from statsmodels.genmod.families import links
from statsmodels.genmod.generalized_linear_model import GLM
from statsmodels.tools.sm_exceptions import (
    HessianInversionWarning,
    ValueWarning,
)


class _PoissonGeneric(GenericLikelihoodModel):
    # the link of the mean, used by get_prediction
    link = links.Log()

    def loglikeobs(self, params):
        xb = self.exog @ params
        return self.endog * xb - np.exp(xb) - gammaln(self.endog + 1)

    def score_obs(self, params, **kwds):
        mu = np.exp(self.exog @ params)
        return (self.endog - mu)[:, None] * self.exog

    def score(self, params):
        return self.score_obs(params).sum(0)

    def hessian(self, params):
        mu = np.exp(self.exog @ params)
        return -(self.exog * mu[:, None]).T @ self.exog

    def predict(self, params, exog=None, which="mean", **kwargs):
        if exog is None:
            exog = self.exog
        linpred = np.asarray(exog) @ params
        return linpred if which == "linear" else np.exp(linpred)


class _NormalNoExog(GenericLikelihoodModel):
    # location and scale of a normal sample, defined by nloglikeobs
    start_params = np.array([1.0, 1.0])

    def nloglikeobs(self, params):
        loc, scale = params
        return -stats.norm.logpdf(self.endog, loc=loc, scale=scale)


@pytest.fixture(scope="module")
def data():
    rng = np.random.default_rng(20241214)
    nobs = 200
    x = rng.standard_normal((nobs, 2))
    exog = np.column_stack([np.ones(nobs), x])
    endog = rng.poisson(np.exp(0.3 + 0.4 * x[:, 0] - 0.3 * x[:, 1]))
    return endog.astype(float), exog


@pytest.fixture(scope="module")
def res_generic(data):
    return _PoissonGeneric(*data).fit(method="newton", disp=0)


@pytest.fixture(scope="module")
def res_poisson(data):
    return Poisson(*data).fit(method="newton", disp=0)


def test_generic_matches_poisson(res_generic, res_poisson):
    # both are Newton fits that converge to machine precision
    assert_allclose(res_generic.params, res_poisson.params, rtol=1e-10)
    assert_allclose(res_generic.bse, res_poisson.bse, rtol=1e-10)
    assert_allclose(res_generic.llf, res_poisson.llf, rtol=1e-12)
    assert_allclose(res_generic.aic, res_poisson.aic, rtol=1e-12)
    assert_allclose(res_generic.bic, res_poisson.bic, rtol=1e-12)
    assert res_generic.df_model == 2
    assert res_generic.df_resid == 197


def test_sandwich_attributes(data, res_generic, res_poisson):
    params = res_generic.params
    exog = data[1]
    scores = _PoissonGeneric(*data).score_obs(params)
    hess = -(exog * np.exp(exog @ params)[:, None]).T @ exog
    assert_allclose(res_generic.score_obsv, scores, rtol=1e-14)
    assert_allclose(res_generic.hessv, hess, rtol=1e-14)
    # outer product of the gradients
    covjac = np.linalg.inv(scores.T @ scores)
    assert_allclose(res_generic.covjac, covjac, rtol=1e-10)
    assert_allclose(res_generic.bsejac, np.sqrt(np.diag(covjac)), rtol=1e-10)
    # the sandwich is the HC0 covariance of the Poisson model
    res_hc0 = res_poisson.model.fit(method="newton", disp=0, cov_type="HC0")
    assert_allclose(res_generic.covjhj, res_hc0.cov_params(), rtol=1e-9)
    assert_allclose(res_generic.bsejhj, res_hc0.bse, rtol=1e-9)


def test_use_t(data, res_generic):
    res = _PoissonGeneric(*data).fit(method="newton", disp=0, use_t=True)
    assert res.use_t
    assert not res_generic.use_t
    tvalues = res.params / res.bse
    assert_allclose(res.tvalues, tvalues, rtol=1e-12)
    assert_allclose(
        res.pvalues, 2 * stats.t.sf(np.abs(tvalues), res.df_resid), rtol=1e-10
    )
    assert_allclose(
        res_generic.pvalues, 2 * stats.norm.sf(np.abs(tvalues)), rtol=1e-10
    )
    q = stats.t.ppf(0.975, res.df_resid)
    ci = np.column_stack([res.params - q * res.bse, res.params + q * res.bse])
    assert_allclose(res.conf_int(), ci, rtol=1e-10)


def test_use_t_nonrobust_negative_binomial(data):
    # NegativeBinomial sets the default covariance with use_t after the fit
    res = NegativeBinomial(*data).fit(method="bfgs", disp=0, maxiter=500)
    res_t = NegativeBinomial(*data).fit(
        method="bfgs", disp=0, maxiter=500, use_t=True
    )
    assert res_t.use_t
    assert not res.use_t
    assert res_t.cov_type == "nonrobust"
    assert_allclose(res_t.bse, res.bse, rtol=1e-12)
    tvalues = res_t.params / res_t.bse
    assert_allclose(
        res_t.pvalues, 2 * stats.t.sf(np.abs(tvalues), res_t.df_resid), rtol=1e-10
    )


def test_full_output_false_warns(data, res_generic):
    mod = _PoissonGeneric(*data)
    with pytest.warns(FutureWarning, match="full_output=False is deprecated"):
        res = mod.fit(method="newton", disp=0, full_output=False)
    assert_allclose(res.params, res_generic.params, rtol=1e-12)
    # the full optimizer output is computed
    assert res.mle_retvals["converged"]


def test_f_test(res_generic):
    r_matrix = np.array([[0, 1, 0], [0, 0, 1.0]])
    res_f = res_generic.f_test(r_matrix)
    params = res_generic.params
    cov = res_generic.cov_params()
    rb = r_matrix @ params
    fvalue = rb @ np.linalg.solve(r_matrix @ cov @ r_matrix.T, rb) / 2
    assert_allclose(res_f.fvalue, fvalue, rtol=1e-10)
    assert res_f.df_num == 2
    assert res_f.df_denom == res_generic.df_resid
    assert_allclose(
        res_f.pvalue, stats.f.sf(fvalue, 2, res_generic.df_resid), rtol=1e-10
    )
    # the same hypothesis as a string
    res_fs = res_generic.f_test("x1 = 0, x2 = 0")
    assert_allclose(res_fs.fvalue, fvalue, rtol=1e-10)


def test_wald_test_df_resid_inference(data):
    # with cluster robust standard errors the F test uses the degrees of
    # freedom of the clusters
    groups = np.repeat(np.arange(10), 20)
    res = Poisson(*data).fit(
        method="newton",
        disp=0,
        cov_type="cluster",
        cov_kwds={"groups": groups},
        use_t=True,
    )
    assert res.df_resid_inference == 9
    res_w = res.wald_test("x1 = 0, x2 = 0", scalar=True)
    rb = np.asarray(res.params)[1:]
    fvalue = rb @ np.linalg.solve(np.asarray(res.cov_params())[1:, 1:], rb) / 2
    assert_allclose(res_w.statistic, fvalue, rtol=1e-10)
    assert res_w.df_denom == 9
    assert_allclose(res_w.pvalue, stats.f.sf(fvalue, 2, 9), rtol=1e-10)


def test_multivariate_params_tests():
    # MNLogit has 2-dim params, the constraints refer to them in the order
    # of params.ravel(order="F")
    rng = np.random.default_rng(1234)
    nobs = 300
    exog = np.column_stack([np.ones(nobs), rng.standard_normal(nobs)])
    endog = rng.integers(0, 3, size=nobs)
    res = MNLogit(endog, exog).fit(method="newton", disp=0)
    params = res.params.ravel(order="F")
    cov = res.cov_params()
    r_matrix = np.zeros((2, 4))
    r_matrix[0, 1] = r_matrix[1, 3] = 1
    res_w = res.wald_test(r_matrix, scalar=True)
    rb = r_matrix @ params
    chi2 = rb @ np.linalg.solve(r_matrix @ cov @ r_matrix.T, rb)
    assert_allclose(res_w.statistic, chi2, rtol=1e-10)
    res_t = res.t_test(r_matrix)
    assert_allclose(res_t.effect, rb, rtol=1e-12)
    assert_allclose(res_t.sd, np.sqrt(np.diag(r_matrix @ cov @ r_matrix.T)),
                    rtol=1e-12)
    # the constraint names are y{k}_{name}
    res_tn = res.t_test("y1_x1 = 0", future_shape=True)
    assert_allclose(res_tn.effect, params[1], rtol=1e-12)


def test_no_cov_params_raises(data):
    res = _PoissonGeneric(*data).fit(method="bfgs", disp=0, skip_hessian=True)
    assert res.normalized_cov_params is None
    assert np.all(np.isnan(res.bse))
    with pytest.raises(ValueError, match="need covariance of parameters"):
        res.cov_params()
    with pytest.raises(ValueError, match="Need covariance of parameters"):
        res.t_test(np.eye(3))
    with pytest.raises(ValueError, match="need covariance of parameters"):
        res.wald_test(np.eye(3), scalar=True)


class _FlatDirection(LikelihoodModel):
    # the log-likelihood does not depend on the second parameter
    def loglike(self, params):
        return -0.5 * (params[0] - 1) ** 2

    def score(self, params):
        return np.array([1 - params[0], 0.0])

    def hessian(self, params):
        return np.array([[-1.0, 0.0], [0.0, 0.0]])


@pytest.mark.skipif(PYTHON_IMPL_WASM, reason="LinAlgError not raised on WASM")
def test_newton_singular_hessian_skip_hessian(data):
    # GH 12481: the inverse of the Hessian is not needed with skip_hessian
    model = _FlatDirection(*data)
    fit_kwds = dict(start_params=[0.0, 2.0], method="newton", disp=0)
    res = model.fit(skip_hessian=True, **fit_kwds)
    assert res.mle_retvals["converged"]
    assert_allclose(res.params, [1.0, 2.0], rtol=1e-6)
    assert res.normalized_cov_params is None
    with pytest.raises(np.linalg.LinAlgError, match="Singular matrix"):
        model.fit(**fit_kwds)


def test_cov_params_arguments(res_generic):
    cov = res_generic.cov_params()
    r_matrix = np.array([[1.0, 1, 0], [0, 1, -1]])
    other = np.array([[0.0, 0, 1]])
    assert_allclose(
        res_generic.cov_params(r_matrix=r_matrix), r_matrix @ cov @ r_matrix.T,
        rtol=1e-12
    )
    assert_allclose(
        res_generic.cov_params(r_matrix=r_matrix, other=other),
        r_matrix @ cov @ other.T,
        rtol=1e-12,
    )
    assert_allclose(
        res_generic.cov_params(column=[0, 2]), cov[np.ix_([0, 2], [0, 2])],
        rtol=1e-15
    )
    with pytest.raises(ValueError, match="Column should be specified without"):
        res_generic.cov_params(column=1, r_matrix=r_matrix)
    with pytest.raises(ValueError, match="other can only be specified"):
        res_generic.cov_params(other=other)
    with pytest.raises(ValueError, match="r_matrix should be 1d or 2d"):
        res_generic.cov_params(r_matrix=1.0)


@pytest.fixture(scope="module")
def res_l1():
    # x2 has no effect, the L1 penalty sets it to exactly zero
    rng = np.random.default_rng(9876)
    nobs = 400
    x = rng.standard_normal((nobs, 2))
    exog = pd.DataFrame(np.column_stack([np.ones(nobs), x]),
                        columns=["const", "x1", "x2"])
    endog = (0.2 + x[:, 0] + rng.logistic(size=nobs) > 0).astype(float)
    alpha = np.array([0, 0, 15.0])
    return Logit(endog, exog).fit_regularized(alpha=alpha, disp=0)


def test_l1_cov_params_nan(res_l1):
    # the covariance of the parameters set to zero is nan, nan propagates
    # only to restrictions that use them
    assert np.asarray(res_l1.params)[2] == 0
    cov = np.asarray(res_l1.cov_params())
    assert np.isnan(cov[2]).all()
    sub = cov[:2, :2]
    assert np.isfinite(sub).all()
    r_matrix = np.array([[1.0, 1, 0], [0, 1, 0], [0, 1, 1]])
    cov_r = np.asarray(res_l1.cov_params(r_matrix=r_matrix))
    expected = r_matrix[:2, :2] @ sub @ r_matrix[:2, :2].T
    assert_allclose(cov_r[:2, :2], expected, rtol=1e-12)
    assert np.isnan(cov_r[2]).all()
    assert np.isnan(cov_r[:, 2]).all()
    # 1-dim restrictions give a 1-dim or a scalar covariance
    cov_1 = res_l1.cov_params(r_matrix=r_matrix[0])
    assert np.ndim(cov_1) == 0
    assert_allclose(cov_1, expected[0, 0], rtol=1e-12)
    cov_2 = np.asarray(res_l1.cov_params(r_matrix=r_matrix[:2], other=r_matrix[0]))
    assert cov_2.shape == (2,)
    assert_allclose(cov_2, expected[:, 0], rtol=1e-12)
    # tests of the nonzero parameters use the finite part of the covariance
    res_w = res_l1.wald_test("x1 = 0", scalar=True)
    b1 = np.asarray(res_l1.params)[1]
    assert_allclose(res_w.statistic, b1**2 / sub[1, 1], rtol=1e-10)
    res_t = res_l1.t_test("x1 = 0", future_shape=True)
    assert_allclose(res_t.sd, np.sqrt(sub[1, 1]), rtol=1e-12)
    with pytest.raises(ValueError, match="nan covariance"):
        res_l1.wald_test("x2 = 0", scalar=True)


def test_hessian_not_invertible_warns(data):
    # the third parameter does not enter the likelihood, the Hessian is
    # singular at the optimum

    class _Unidentified(_PoissonGeneric):
        def loglikeobs(self, params):
            return super().loglikeobs(np.r_[params[:2], 0.0])

        def score_obs(self, params, **kwds):
            sc = super().score_obs(np.r_[params[:2], 0.0], **kwds)
            sc[:, 2] = 0
            return sc

        def hessian(self, params):
            h = super().hessian(np.r_[params[:2], 0.0])
            h[2] = h[:, 2] = 0
            return h

    mod = _Unidentified(*data)
    with pytest.warns(HessianInversionWarning, match="Inverting hessian failed"):
        res = mod.fit(method="bfgs", disp=0)
    assert res.normalized_cov_params is None
    assert np.all(np.isnan(res.bse))


class _PoissonLikelihood(LikelihoodModel):
    # LikelihoodModel subclass that is not a GenericLikelihoodModel
    def loglike(self, params):
        xb = self.exog @ params
        return np.sum(self.endog * xb - np.exp(xb))

    def score(self, params):
        return (self.endog - np.exp(self.exog @ params)) @ self.exog

    def hessian(self, params):
        mu = np.exp(self.exog @ params)
        return -(self.exog * mu[:, None]).T @ self.exog


def test_likelihood_model_start_params(data, res_poisson):
    mod = _PoissonLikelihood(*data)
    mod.start_params = np.array([0.1, 0.2, -0.2])
    # without iterations the estimate is the start_params of the model
    res0 = mod.fit(method="newton", maxiter=0, disp=0, warn_convergence=False)
    assert_allclose(res0.params, mod.start_params, rtol=1e-15)
    res = mod.fit(method="newton", disp=0)
    assert_allclose(res.params, res_poisson.params, rtol=1e-10)
    # without start_params, zeros are used
    res_zero = _PoissonLikelihood(*data).fit(
        method="newton", maxiter=0, disp=0, warn_convergence=False
    )
    assert_allclose(res_zero.params, np.zeros(3), atol=0)


def test_likelihood_model_no_exog_requires_start_params(data):
    mod = _PoissonLikelihood(data[0], None)
    with pytest.raises(ValueError, match="start_params should be specified"):
        mod.fit(disp=0)


def test_normal_without_exog():
    rng = np.random.default_rng(55)
    endog = rng.normal(2.0, 1.5, size=100)
    mod = _NormalNoExog(endog, extra_params_names=["loc", "scale"])
    res = mod.fit(start_params=[1.0, 1.0], method="bfgs", disp=0, gtol=1e-10)
    # closed-form maximum likelihood estimates
    assert_allclose(res.params, [endog.mean(), endog.std()], rtol=1e-7)
    assert res.model.exog_names == ["loc", "scale"]
    assert_allclose(mod.loglike(res.params), res.llf, rtol=1e-15)
    assert_allclose(
        mod.nloglike(res.params),
        -np.sum(stats.norm.logpdf(endog, *res.params)),
        rtol=1e-13,
    )
    assert_allclose(
        mod.loglikeobs(res.params), stats.norm.logpdf(endog, *res.params),
        rtol=1e-13
    )


def test_expand_reduce_params():
    # a normal sample with a fixed location: only the scale is estimated
    rng = np.random.default_rng(66)
    endog = rng.normal(1.0, 2.0, size=80)

    class _NormalFixedLoc(_NormalNoExog):
        def __init__(self, endog, loc, **kwds):
            self.fixed_params = np.array([loc, np.nan])
            self.fixed_paramsmask = np.isnan(self.fixed_params)
            super().__init__(endog, extra_params_names=["scale"], **kwds)

        def nloglikeobs(self, params):
            return super().nloglikeobs(self.expandparams(params))

    mod = _NormalFixedLoc(endog, 1.0)
    assert_allclose(mod.expandparams(np.array([3.0])), [1.0, 3.0], rtol=1e-15)
    assert_allclose(mod.reduceparams(np.array([1.0, 3.0])), [3.0], rtol=1e-15)
    res = mod.fit(start_params=[1.0], method="bfgs", disp=0, gtol=1e-10)
    scale = np.sqrt(np.mean((endog - 1.0) ** 2))
    assert_allclose(res.params, [scale], rtol=1e-7)


def test_bootstrap_without_exog_random_state():
    rng = np.random.default_rng(77)
    endog = rng.normal(2.0, 1.5, size=40)
    mod = _NormalNoExog(endog)
    res = mod.fit(method="bfgs", disp=0)
    assert res.model.exog_names == ["par0", "par1"]
    mean, std, boot = res.bootstrap(
        nrep=3, method="bfgs", rng=np.random.RandomState(5)
    )
    # each replication is the closed-form estimate of a resample
    rs = np.random.RandomState(5)
    expected = []
    for _ in range(3):
        sample = endog[rs.randint(40, size=40)]
        expected.append([sample.mean(), sample.std()])
    expected = np.array(expected)
    # bfgs stops at a gradient norm of 1e-5
    assert_allclose(boot, expected, rtol=1e-4)
    assert_allclose(mean, boot.mean(0), rtol=1e-15)
    assert_allclose(std, boot.std(0), rtol=1e-15)
    assert res.bootstrap_results is not None
    assert_allclose(res.bootstrap_results, boot, rtol=1e-15)


def test_bootstrap_cloneattr():
    # attributes in cloneattr are copied to the models of the replications
    rng = np.random.default_rng(78)
    endog = rng.normal(1.0, 2.0, size=30)

    class _NormalScale(GenericLikelihoodModel):
        cloneattr = ["loc"]
        start_params = np.array([1.0])

        def nloglikeobs(self, params):
            return -stats.norm.logpdf(self.endog, loc=self.loc, scale=params[0])

    mod = _NormalScale(endog)
    mod.loc = 1.0
    res = mod.fit(method="bfgs", disp=0)
    rs = np.random.RandomState(6)
    boot = res.bootstrap(nrep=2, method="bfgs", rng=np.random.RandomState(6))[2]
    for row in boot:
        sample = endog[rs.randint(30, size=30)]
        # closed-form estimate of the scale for the given location, bfgs
        # stops at a gradient norm of 1e-5
        assert_allclose(row, [np.sqrt(np.mean((sample - 1.0) ** 2))], rtol=1e-4)


@pytest.mark.parametrize("case", ["extra_params_names", "named_by_fit", "no_exog"])
def test_bootstrap_extra_params_names(case):
    # the names of the parameters that are not columns of exog are not
    # arguments of the constructor; the models of the replications get them
    # from the fitted model, so that they have the same number of parameters
    rng = np.random.default_rng(79)
    nobs = 100
    exog = np.column_stack([np.ones(nobs), rng.standard_normal(nobs)])
    endog = exog @ [1.0, 2.0] + 1.5 * rng.standard_normal(nobs)

    class _NormalLogScale(GenericLikelihoodModel):
        # a normal regression, or a normal sample without exog; the last
        # parameter is the log of the scale
        def loglikeobs(self, params):
            mean = params[0] if self.exog is None else self.exog @ params[:-1]
            return stats.norm.logpdf(self.endog, mean, np.exp(params[-1]))

    if case == "extra_params_names":
        mod = _NormalLogScale(endog, exog, extra_params_names=["log_scale"])
        names = ["const", "x1", "log_scale"]
    elif case == "named_by_fit":
        mod = _NormalLogScale(endog, exog)
        names = ["const", "x1", "par0"]
    else:
        mod = _NormalLogScale(endog, extra_params_names=["loc", "log_scale"])
        names = ["loc", "log_scale"]
    res = mod.fit(start_params=0.1 * np.ones(len(names)), method="bfgs", disp=0)
    assert res.model.exog_names == names
    boot = res.bootstrap(nrep=3, method="bfgs", rng=12)[2]
    assert boot.shape == (3, len(names))
    # each replication is the closed-form estimate of its resample: least
    # squares, and the log of the root mean squared residual
    x = exog if case != "no_exog" else np.ones((nobs, 1))
    rng_idx = np.random.default_rng(12)
    for row in boot:
        idx = rng_idx.integers(nobs, size=nobs)
        beta = np.linalg.lstsq(x[idx], endog[idx], rcond=None)[0]
        resid = endog[idx] - x[idx] @ beta
        expected = np.r_[beta, 0.5 * np.log(np.mean(resid**2))]
        # bfgs stops at a gradient norm of 1e-5, relative errors up to 3e-5
        assert_allclose(row, expected, rtol=3e-4)


def test_more_exog_names_than_params_warns(data):
    # the loglikelihood uses only the first two columns of exog

    class _TwoParams(GenericLikelihoodModel):
        def loglikeobs(self, params):
            xb = self.exog[:, :2] @ params
            return self.endog * xb - np.exp(xb) - gammaln(self.endog + 1)

    mod = _TwoParams(*data)
    with pytest.warns(ValueWarning, match="more exog_names than parameters"):
        with pytest.warns(UserWarning, match="differs") as record:
            res = mod.fit(start_params=[0.0, 0.0], method="bfgs", disp=0)
    messages = [str(r.message) for r in record]
    # the degrees of freedom of the model count three parameters
    assert any("df_model + k_constant + k_extra differs" in m for m in messages)
    assert any("df_resid differs from nobs - k_params" in m for m in messages)
    res_2 = Poisson(data[0], data[1][:, :2]).fit(method="newton", disp=0)
    assert_allclose(res.params, res_2.params, rtol=1e-5)


def test_formula_predict_error_message():
    rng = np.random.default_rng(8)
    df = pd.DataFrame(
        {"y": rng.poisson(2.0, size=50), "x1": rng.standard_normal(50),
         "x2": rng.standard_normal(50)}
    )
    res = Poisson.from_formula("y ~ x1 + x2", df).fit(disp=0)
    with pytest.raises(Exception, match="predict requires that you use a DataFrame"):
        res.predict(pd.DataFrame({"x1": [0.0, 1.0]}))


@pytest.fixture(scope="module")
def formula_data():
    rng = np.random.default_rng(8)
    nobs = 60
    return pd.DataFrame(
        {
            "y": rng.poisson(2.0, size=nobs).astype(float),
            "x1": rng.standard_normal(nobs),
            "x2": rng.standard_normal(nobs),
        }
    )


def test_unknown_kwargs_warn(formula_data):
    with pytest.warns(ValueWarning, match=r"unknown kwargs \['foo'\]"):
        Poisson(formula_data["y"], formula_data[["x1"]], foo=1)


def test_from_formula_options(formula_data):
    res = Poisson.from_formula("y ~ x1", formula_data).fit(method="newton", disp=0)
    # an empty evaluation environment is enough for column names
    res_env = Poisson.from_formula("y ~ x1", formula_data, eval_env=-1).fit(
        method="newton", disp=0
    )
    assert_allclose(res_env.params, res.params, rtol=1e-12)
    # subset selects the rows of the data
    subset = formula_data["x2"] > 0
    res_sub = Poisson.from_formula("y ~ x1", formula_data, subset=subset).fit(
        method="newton", disp=0
    )
    exog = np.column_stack([np.ones(subset.sum()), formula_data["x1"][subset]])
    res_arr = Poisson(formula_data["y"][subset].values, exog).fit(
        method="newton", disp=0
    )
    assert_allclose(res_sub.params, res_arr.params, rtol=1e-10)
    assert res_sub.nobs == subset.sum()


def test_from_formula_missing_none(formula_data):
    # missing="none" is the same as missing="raise" in from_formula
    mod = Poisson.from_formula("y ~ x1", formula_data, missing="none")
    assert mod.endog.shape[0] == len(formula_data)
    data_nan = formula_data.copy()
    data_nan.loc[3, "x1"] = np.nan

    def _error(missing):
        try:
            Poisson.from_formula("y ~ x1", data_nan, missing=missing)
        except Exception as exc:
            return type(exc), str(exc)
        return None

    error = _error("none")
    assert error is not None
    assert error == _error("raise")
    mod_drop = Poisson.from_formula("y ~ x1", data_nan)
    assert mod_drop.endog.shape[0] == len(formula_data) - 1


def test_from_formula_multicolumn_endog_raises(formula_data):
    with pytest.raises(ValueError, match="multiple columns"):
        Poisson.from_formula("y + x2 ~ x1", formula_data)


def test_from_formula_categorical_endog(formula_data):
    # GLM reads a two-level categorical response as failure and success
    from statsmodels.genmod.families import Binomial
    from statsmodels.genmod.generalized_linear_model import GLM

    data = formula_data.assign(g=np.where(formula_data["y"] > 2, "hi", "lo"))
    res = GLM.from_formula("g ~ x1", data, family=Binomial()).fit()
    data["success"] = (data["g"] == "lo").astype(float)
    res_num = GLM.from_formula("success ~ x1", data, family=Binomial()).fit()
    assert_allclose(res.params, res_num.params, rtol=1e-10)


def test_wald_test_terms_skip_single():
    rng = np.random.default_rng(99)
    nobs = 120
    df = pd.DataFrame(
        {
            "y": rng.poisson(2.0, size=nobs).astype(float),
            "x": rng.standard_normal(nobs),
            "g": np.repeat(["a", "b", "c"], nobs // 3),
        }
    )
    res = Poisson.from_formula("y ~ C(g) + x", df).fit(disp=0)
    res_all = res.wald_test_terms(scalar=True)
    res_skip = res.wald_test_terms(skip_single=True, scalar=True)
    # only the term with more than one column is tested
    table_all = res_all.table
    table_skip = res_skip.table
    assert len(table_skip) == 1
    assert len(table_all) == 3
    names = list(res.model.exog_names)
    idx = [i for i, name in enumerate(names) if name.startswith("C(g)")]
    r_matrix = np.eye(len(names))[idx]
    chi2 = res.wald_test(r_matrix, scalar=True).statistic
    assert_allclose(table_skip["statistic"].iloc[0], chi2, rtol=1e-12)
    assert table_skip["df_constraint"].iloc[0] == 2


def test_save_remove_data(tmp_path, data, res_generic):
    from statsmodels.iolib.smpickle import load_pickle

    endog, exog = data
    res = _PoissonGeneric(endog.copy(), exog.copy()).fit(method="newton", disp=0)
    fname = tmp_path / "res.pickle"
    res.save(fname, remove_data=True)
    loaded = load_pickle(fname)
    assert loaded.model.endog is None
    assert loaded.model.exog is None
    assert_allclose(loaded.params, res_generic.params, rtol=1e-12)
    assert_allclose(loaded.bse, res_generic.bse, rtol=1e-12)


def test_get_prediction(res_generic):
    exog_new = np.array([[1.0, 0.5, -0.5], [1.0, -1.0, 2.0], [1.0, 0.0, 0.3]])
    params = res_generic.params
    cov = res_generic.cov_params()
    linpred = exog_new @ params
    se_linpred = np.sqrt(np.einsum("ij,jk,ik->i", exog_new, cov, exog_new))
    q = stats.norm.ppf(0.975)
    ci_linpred = np.column_stack([linpred - q * se_linpred, linpred + q * se_linpred])

    pred_lin = res_generic.get_prediction(exog_new, which="linear")
    assert_allclose(pred_lin.predicted, linpred, rtol=1e-12)
    assert_allclose(pred_lin.se, se_linpred, rtol=1e-12)
    assert_allclose(pred_lin.conf_int(), ci_linpred, rtol=1e-12)
    # the mean transforms the confidence interval of the linear prediction
    # by the inverse of the link of the model
    pred = res_generic.get_prediction(exog_new)
    assert_allclose(pred.predicted, np.exp(linpred), rtol=1e-12)
    assert_allclose(pred.conf_int(), np.exp(ci_linpred), rtol=1e-12)
    # the average uses the delta method with a numerical derivative
    pred_avg = res_generic.get_prediction(exog_new, average=True)
    mean = np.exp(linpred)
    grad = (mean[:, None] * exog_new).mean(0)
    assert_allclose(pred_avg.predicted, mean.mean(), rtol=1e-12)
    assert_allclose(pred_avg.se, np.sqrt(grad @ cov @ grad), rtol=1e-6)


def test_summary(res_generic):
    smry = res_generic.summary()
    text = smry.as_text()
    assert "_PoissonGeneric Results" in text
    params_table = smry.tables[1].data
    # rows after the header: name, coef, std err, z, P>|z|, ci low, ci high
    coefs = np.array([float(row[1]) for row in params_table[1:]])
    bse = np.array([float(row[2]) for row in params_table[1:]])
    # the summary prints three decimals
    assert_allclose(coefs, res_generic.params, rtol=0, atol=5e-4)
    assert_allclose(bse, res_generic.bse, rtol=0, atol=5e-4)
    smry_t = res_generic.summary(title="My title", alpha=0.1)
    assert "My title" in smry_t.as_text()
    assert smry_t.tables[1].data[0][5].strip() == "[0.05"
    assert smry_t.tables[1].data[0][6].strip() == "0.95]"


def test_llr_mixin_beta_model():
    # BetaResults use the likelihood ratio statistics of _LLRMixin
    from statsmodels.othermod.betareg import BetaModel

    rng = np.random.default_rng(321)
    nobs = 150
    x = rng.standard_normal(nobs)
    mu = 1 / (1 + np.exp(-(0.3 + 0.5 * x)))
    endog = rng.beta(mu * 10, (1 - mu) * 10)
    exog = np.column_stack([np.ones(nobs), x])
    res = BetaModel(endog, exog).fit(disp=0)
    res_null = BetaModel(endog, np.ones(nobs)).fit(disp=0)
    # the null model is fit by the results, the optimizers agree to 1e-8
    assert_allclose(res.llnull, res_null.llf, rtol=1e-8)
    assert_allclose(res.llr, 2 * (res.llf - res_null.llf), rtol=1e-6)
    assert res.df_resid_null - res.df_resid == 1
    assert_allclose(res.llr_pvalue, stats.chi2.sf(res.llr, 1), rtol=1e-12)
    assert_allclose(
        res.pseudo_rsquared("mcf"), 1 - res.llf / res.llnull, rtol=1e-12
    )
    assert_allclose(
        res.pseudo_rsquared("cs"),
        1 - np.exp((res.llnull - res.llf) * 2 / nobs),
        rtol=1e-12,
    )
    with pytest.raises(ValueError, match="only McFadden and Cox-Snell"):
        res.pseudo_rsquared("nagelkerke")
    # the null model is attached only on request
    assert not hasattr(res, "res_null")

    # a given llnull is used, the cached statistics are recomputed
    res.set_null_options(llnull=res_null.llf - 1, attach_results=False)
    assert not hasattr(res, "res_null")
    assert_allclose(res.llnull, res_null.llf - 1, rtol=1e-15)
    assert_allclose(res.llr, 2 * (res.llf - res_null.llf + 1), rtol=1e-6)

    # options of the fit of the null model
    res.set_null_options(attach_results=False, start_params=res_null.params,
                         method="newton")
    assert_allclose(res.llnull, res_null.llf, rtol=1e-8)
    assert not hasattr(res, "res_null")
    res.set_null_options(maxiter=0, attach_results=True, warn_convergence=False,
                         method="bfgs")
    llnull_start = res.llnull
    assert hasattr(res, "res_null")
    assert llnull_start <= res_null.llf + 1e-8 * abs(res_null.llf)
    # new options remove the attached null results
    res.set_null_options()
    assert not hasattr(res, "res_null")
    assert_allclose(res.llnull, res_null.llf, rtol=1e-8)


def _fit_use_t(data, kind, use_t):
    endog, exog = data
    if kind == "generic":
        model = _PoissonGeneric(endog, exog)
        return model.fit(method="newton", disp=0, use_t=use_t)
    if kind == "poisson":
        return Poisson(endog, exog).fit(disp=0, use_t=use_t)
    return GLM(endog, exog, family=families.Poisson()).fit(use_t=use_t, cov_type=kind)


@pytest.mark.parametrize("kind", ["generic", "poisson", "nonrobust", "HC0"])
@pytest.mark.parametrize("use_t", [2, "False", "", 0.0])
def test_use_t_not_bool_warns(data, kind, use_t):
    with pytest.warns(FutureWarning, match="Passing use_t of type") as record:
        res = _fit_use_t(data, kind, use_t)
    assert len(record) == 1
    assert record[0].filename == __file__
    # converted as before
    assert res.use_t is bool(use_t)


@pytest.mark.parametrize("kind", ["generic", "poisson", "nonrobust", "HC0"])
@pytest.mark.parametrize("use_t", [None, 0, 1, np.True_])
def test_use_t_bool_like(data, kind, use_t):
    # a FutureWarning is an error in the tests
    res = _fit_use_t(data, kind, use_t)
    assert res.use_t is bool(use_t)
