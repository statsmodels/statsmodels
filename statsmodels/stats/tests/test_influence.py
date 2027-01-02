"""
Created on Tue Jun 12 13:18:12 2018

Author: Josef Perktold
"""
from statsmodels.compat.pandas import testing as pdt

import json
from pathlib import Path
import warnings

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
import pandas as pd
import pytest

from statsmodels.datasets import cpunish, scotland
from statsmodels.discrete.count_model import ZeroInflatedPoisson
from statsmodels.discrete.discrete_model import NegativeBinomialP
from statsmodels.genmod import families
from statsmodels.genmod.cov_struct import Exchangeable, Independence
from statsmodels.genmod.generalized_estimating_equations import GEE
from statsmodels.genmod.generalized_linear_model import GLM
from statsmodels.othermod.betareg import BetaModel
from statsmodels.regression.linear_model import GLS, OLS, WLS
from statsmodels.stats.outliers_influence import (
    GLMInfluence,
    MLEInfluence,
    OLSInfluence,
    summary_table,
    variance_inflation_factor,
)
from statsmodels.tools.sm_exceptions import DomainWarning, SingularMatrixWarning
from statsmodels.tools.testing import warns_or_none
from statsmodels.tools.tools import add_constant

# numpy warnings for sqrt(1 - hii) if the hat diagonal is one up to rounding
HII_ONE_WARNING = (
    r"(divide by zero encountered in divide|invalid value encountered in sqrt)"
)

cur_dir = Path(__file__).parent.resolve()

file_name = "binary_constrict.csv"
file_path = Path(cur_dir).joinpath("results", file_name)
data_bin = pd.read_csv(file_path, index_col=0)

file_name = "results_influence_logit.csv"
file_path = Path(cur_dir).joinpath("results", file_name)
results_sas_df = pd.read_csv(file_path, index_col=0)


def test_influence_glm_bernoulli():
    # example uses Finney's data and is used in Pregibon 1981

    df = data_bin
    results_sas = np.asarray(results_sas_df)

    res = GLM(
        df["constrict"],
        df[["const", "log_rate", "log_volumne"]],
        family=families.Binomial(),
    ).fit(attach_wls=True, atol=1e-10)

    infl = res.get_influence(observed=False)

    k_vars = 3
    assert_allclose(infl.dfbetas, results_sas[:, 5:8], atol=1e-4)
    assert_allclose(infl.d_params, results_sas[:, 5:8] * res.bse.values, atol=1e-4)
    assert_allclose(infl.cooks_distance[0] * k_vars, results_sas[:, 8], atol=6e-5)
    assert_allclose(infl.hat_matrix_diag, results_sas[:, 4], atol=6e-5)

    c_bar = infl.cooks_distance[0] * 3 * (1 - infl.hat_matrix_diag)
    assert_allclose(c_bar, results_sas[:, 9], atol=6e-5)


@pytest.mark.parametrize(
    "container",
    [list, tuple, pd.Series, np.asarray, lambda x: np.asarray(x)[:, None]],
    ids=["list", "tuple", "Series", "ndarray", "column"],
)
@pytest.mark.parametrize("influence_class", [MLEInfluence, GLMInfluence])
def test_mle_influence_hat_matrix_diag_array_like(container, influence_class):
    # A leverage given as a list raised TypeError in 1 - hat_matrix_diag, a
    # Series or a column failed in d_params
    df = data_bin
    res = GLM(
        df["constrict"],
        df[["const", "log_rate", "log_volumne"]],
        family=families.Binomial(),
    ).fit(tol=1e-12)
    infl = influence_class(res)
    hat = infl.hat_matrix_diag
    infl_hat = influence_class(res, hat_matrix_diag=container(hat.tolist()))
    assert isinstance(infl_hat.hat_matrix_diag, np.ndarray)
    assert_allclose(infl_hat.hat_matrix_diag, hat, rtol=1e-15)
    assert_allclose(infl_hat.resid_studentized, infl.resid_studentized, rtol=1e-12)
    assert_allclose(infl_hat.d_params, infl.d_params, rtol=1e-12)
    assert_allclose(infl_hat.cooks_distance[0], infl.cooks_distance[0], rtol=1e-12)


@pytest.mark.parametrize(
    "container", [list, tuple, pd.Series, np.asarray], ids=lambda c: c.__name__
)
def test_mle_influence_resid_score_index_array_like(container):
    # index given as a list raised TypeError in index[:, None]
    endog = data_bin["constrict"].to_numpy()
    exog = data_bin[["const", "log_rate", "log_volumne"]].to_numpy()
    res = GLM(endog, exog, family=families.Binomial()).fit(tol=1e-12)
    infl = MLEInfluence(res)
    # score_obs and hessian of the logit model for the selected parameters
    prob = res.fittedvalues
    idx = [0, 2]
    score_obs = (endog - prob)[:, None] * exog[:, idx]
    hessian = -(exog[:, idx] * (prob * (1 - prob))[:, None]).T @ exog[:, idx]
    joint = np.einsum("ij,jk,ik->i", score_obs, np.linalg.inv(-hessian), score_obs)
    assert_allclose(infl.resid_score(index=container(idx)), joint, rtol=1e-8)
    standardized = score_obs / np.sqrt(np.diag(-hessian))
    resid = infl.resid_score(joint=False, index=container(idx))
    assert_allclose(resid, standardized, rtol=1e-8, atol=1e-12)


def test_glminfluence_direct_constructor():
    # GH#9415: GLMInfluence constructed directly raised AttributeError
    # on cooks_distance
    df = data_bin
    res = GLM(
        df["constrict"],
        df[["const", "log_rate", "log_volumne"]],
        family=families.Binomial(),
    ).fit(attach_wls=True, atol=1e-10)

    infl_direct = GLMInfluence(res)
    infl_method = res.get_influence()

    assert_allclose(infl_direct.cooks_distance[0],
                    infl_method.cooks_distance[0], rtol=1e-12)


def _scotland_data():
    from statsmodels.datasets import scotland

    data = scotland.load_pandas().data
    exog = np.column_stack([np.ones(32), data[["COUTAX", "UNEMPF", "AGE"]]])
    return data["YES"].to_numpy(dtype=float), exog


@pytest.mark.parametrize("observed", [True, False])
def test_glm_influence_decreasing_link_r(observed):
    # The mean decreases in the linear predictor with the default link of the
    # Gamma family, d_params had the wrong sign. The link is canonical, the
    # observed and expected information are the same. From R 4.6.2
    # > f <- glm(YES ~ COUTAX + UNEMPF + AGE, family = Gamma(), data = d,
    # +          control = glm.control(epsilon = 1e-14, maxit = 100))
    # > i <- c(31, 13, 14, 27)
    # > dfbeta(f)[i, ]; cooks.distance(f)[i]; hatvalues(f)[i]
    dfbeta_r = [
        [-0.003036848339129, 1.41600820584e-06, 4.26443752034e-06, 1.35326973828e-04],
        [-0.002238806412732, 1.52594521059e-06, 6.26943889250e-05, -2.65186504259e-05],
        [-0.003219756988065, 1.23105955572e-06, 3.97180099938e-05, 9.25656128840e-05],
        [0.000547620841112, -1.16684853513e-06, -2.32330748138e-05, 6.35313172882e-05],
    ]
    cooks_r = [0.164183462199, 0.150015362583, 0.111204344723, 0.105618044305]
    hat_r = [0.4060204623056, 0.2538010336986, 0.0929847539033, 0.2535075819053]
    endog, exog = _scotland_data()
    with pytest.warns(DomainWarning, match="InversePower link"):
        mod = GLM(endog, exog, family=families.Gamma())
    res = mod.fit(tol=1e-13, tol_criterion="params")
    infl = res.get_influence(observed=observed)
    idx = np.array([31, 13, 14, 27]) - 1
    assert_allclose(infl.hat_matrix_diag[idx], hat_r, rtol=1e-8)
    assert_allclose(infl.d_params[idx], dfbeta_r, rtol=1e-6)
    assert_allclose(infl.cooks_distance[0][idx], cooks_r, rtol=1e-8)
    # the residuals have the sign of endog - mean
    assert_array_equal(np.sign(infl.resid_studentized), np.sign(res.resid_response))


def test_glm_influence_leverage_one():
    # An observation with its own dummy has a leverage of 1, and its score and
    # 1 - hii are rounding error. The other observations have the values of
    # the model without that observation and without the dummy.
    endog, exog = _scotland_data()
    family = families.Gamma(families.links.Log())
    dummy = np.arange(32) == 4
    mod = GLM(endog, np.column_stack([exog, dummy]), family=family)
    infl = mod.fit(tol=1e-13, tol_criterion="params").get_influence()
    assert_allclose(infl.hat_matrix_diag[4], 1, rtol=1e-10)
    assert np.all(np.isnan(infl.d_params[4]))
    assert np.isnan(infl.cooks_distance[0][4])

    res = GLM(endog[~dummy], exog[~dummy], family=family).fit(
        tol=1e-13, tol_criterion="params"
    )
    d_params = res.get_influence().d_params
    # atol: d_params of COUTAX is about 1e-6, the smallest coefficient
    assert_allclose(infl.d_params[~dummy, :4], d_params, rtol=1e-6, atol=1e-13)


@pytest.mark.parametrize("freq_weights", [False, True])
@pytest.mark.parametrize("family", ["gamma", "poisson", "probit", "cloglog"])
def test_glm_influence_weight_derivative(family, freq_weights):
    # d_params without the division by 1 - hii is the derivative of the
    # estimates with respect to the log of the weight of an observation. The
    # derivative is computed from fits with changed weights.
    if family in ("gamma", "poisson"):
        endog, exog = _scotland_data()
    else:
        endog = data_bin["constrict"].to_numpy(dtype=float)
        exog = data_bin[["const", "log_rate", "log_volumne"]].to_numpy()
    if family == "poisson":
        endog = np.round(endog)
    links = families.links
    fam = {
        "gamma": families.Gamma(links.Log()),
        "poisson": families.Poisson(),
        "probit": families.Binomial(links.Probit()),
        "cloglog": families.Binomial(links.CLogLog()),
    }[family]
    weights = np.arange(len(endog)) % 4 + 1.0 if freq_weights else np.ones(len(endog))

    def fit(weights, start_params=None):
        mod = GLM(endog, exog, family=fam, freq_weights=weights)
        return mod.fit(
            start_params=start_params,
            tol=1e-13,
            tol_criterion="params",
            maxiter=300,
        )

    res = fit(weights)
    infl = res.get_influence()
    # the observations with the largest influence and some others
    for i in [*np.argsort(-infl.cooks_distance[0])[:3], 0, 5, 10]:
        change = np.zeros(len(endog))
        change[i] = 1e-4 * weights[i]
        deriv = (
            fit(weights + change, res.params).params
            - fit(weights - change, res.params).params
        ) / 2e-4
        d_params = infl.d_params[i] * (1 - infl.hat_matrix_diag[i])
        # atol: numerical error of the derivative, relative to the size of the
        # standard errors
        assert_allclose(d_params / res.bse, deriv / res.bse, rtol=1e-6, atol=1e-7)

    # Created directly, it used the exog without the weights of the information
    assert_allclose(GLMInfluence(res).d_params, infl.d_params, rtol=1e-10)

    # Cook's distance is the quadratic form of the changes in the parameters
    hessian = res.model.hessian(res.params, observed=True)
    cooks = -np.einsum("ij,jk,ik->i", infl.d_params, hessian, infl.d_params)
    assert_allclose(infl.cooks_distance[0], cooks / exog.shape[1], rtol=1e-7)
    linpred = np.einsum("ij,ij->i", exog, infl.d_params)
    assert_allclose(infl.d_linpred, linpred, rtol=1e-12)


def _logit_closed_form(endog, exog, params):
    # score_obs, hessian and hat matrix diagonal of the logit model
    prob = 1 / (1 + np.exp(-exog @ params))
    score_obs = (endog - prob)[:, None] * exog
    weights = prob * (1 - prob)
    hessian = -(exog * weights[:, None]).T @ exog
    wexog = exog * np.sqrt(weights)[:, None]
    hat = np.einsum("ij,jk,ik->i", wexog, np.linalg.inv(wexog.T @ wexog), wexog)
    return prob, score_obs, hessian, hat


@pytest.fixture(params=["GLM", "Logit"])
def logit_influence(request):
    from statsmodels.discrete.discrete_model import Logit

    endog = data_bin["constrict"].to_numpy()
    exog = data_bin[["const", "log_rate", "log_volumne"]].to_numpy()
    if request.param == "GLM":
        res = GLM(endog, exog, family=families.Binomial()).fit(tol=1e-12)
    else:
        res = Logit(endog, exog).fit(method="newton", tol=1e-12, disp=0)
    return MLEInfluence(res), endog, exog


@pytest.mark.parametrize("studentize", [False, True])
def test_mle_influence_resid_score(logit_influence, studentize):
    infl, endog, exog = logit_influence
    prob, score_obs, hessian, hat = _logit_closed_form(
        endog, exog, np.asarray(infl.results.params)
    )
    factor = 1 / np.sqrt(1 - hat) if studentize else np.ones_like(hat)

    # quadratic form of the score of each observation, as in a score test
    joint = np.einsum("ij,jk,ik->i", score_obs, np.linalg.inv(-hessian), score_obs)
    resid = infl.resid_score(studentize=studentize)
    assert_allclose(resid, joint * factor, rtol=1e-8)

    standardized = score_obs / np.sqrt(np.diag(-hessian))
    resid = infl.resid_score(joint=False, studentize=studentize)
    assert_allclose(resid, standardized * factor[:, None], rtol=1e-8, atol=1e-12)

    # a subset of the parameters uses the corresponding block of the hessian
    idx = np.array([0, 2])
    sub = score_obs[:, idx]
    joint_sub = np.einsum(
        "ij,jk,ik->i", sub, np.linalg.inv(-hessian[np.ix_(idx, idx)]), sub
    )
    resid = infl.resid_score(index=idx, studentize=studentize)
    assert_allclose(resid, joint_sub * factor, rtol=1e-8)

    if not studentize:
        # Notes: identical to Cook's distance up to the number of parameters
        # and the leverage factor, because the parameter change is a one
        # step approximation and cov_params is the inverse of -hessian here
        cooks = infl.cooks_distance[0] * infl.k_params * (1 - hat) ** 2
        assert_allclose(infl.resid_score(), cooks, rtol=1e-6)


def test_mle_influence_resid_score_factor(logit_influence):
    # GLM has a positive hessian_factor, Logit a negative one; both give the
    # internally studentized pearson residual for the canonical link
    infl, endog, exog = logit_influence
    prob, _, _, hat = _logit_closed_form(endog, exog, np.asarray(infl.results.params))
    expected = (endog - prob) / np.sqrt(prob * (1 - prob) * (1 - hat))
    assert_allclose(infl.resid_score_factor(), expected, rtol=1e-8)
    assert_allclose(infl.hat_matrix_diag, hat, rtol=1e-8)
    # the hat matrix of exog as in OLS, without the weights
    q, _ = np.linalg.qr(exog)
    assert_allclose(infl.hat_matrix_exog_diag, (q**2).sum(1), rtol=1e-10)


def test_mle_influence_resid_score_factor_gaussian():
    # GLM Gaussian: score_factor and hessian_factor include the scale, the
    # result is the internally studentized residual of OLS
    rng = np.random.default_rng(64871)
    n = 40
    exog = np.column_stack([np.ones(n), rng.standard_normal((n, 2))])
    endog = exog @ [1.0, 0.5, -0.5] + rng.standard_normal(n)
    infl = MLEInfluence(GLM(endog, exog).fit())

    q, _ = np.linalg.qr(exog)
    hat = (q**2).sum(1)
    resid = endog - exog @ np.linalg.lstsq(exog, endog, rcond=None)[0]
    scale = resid @ resid / (n - 3)
    expected = resid / np.sqrt(scale * (1 - hat))
    assert_allclose(infl.resid_score_factor(), expected, rtol=1e-10)


def test_mle_influence_resid_score_factor_extra_params():
    # NegativeBinomialP has a dispersion parameter, score_factor and
    # hessian_factor return tuples; the first elements belong to the linear
    # predictor of the mean
    from statsmodels.discrete.discrete_model import NegativeBinomialP

    rng = np.random.default_rng(40863)
    n = 60
    exog = np.column_stack([np.ones(n), rng.uniform(-1, 1, n)])
    endog = rng.negative_binomial(2, 2 / (2 + np.exp(0.5 + 0.5 * exog[:, 1])))
    res = NegativeBinomialP(endog, exog).fit(method="newton", disp=0)
    infl = MLEInfluence(res)

    # derivatives of loglikeobs with respect to the linear predictor of the
    # mean, by finite differences in the intercept (the first column of exog
    # is a constant)
    def llf(shift):
        params = np.asarray(res.params, dtype=float).copy()
        params[0] += shift
        return res.model.loglikeobs(params)

    h = 1e-4
    d1 = (llf(h) - llf(-h)) / (2 * h)
    d2 = (llf(h) - 2 * llf(0) + llf(-h)) / h**2
    expected = d1 / np.sqrt(-d2) / np.sqrt(1 - infl.hat_matrix_diag)
    # finite differences: the tolerance only catches a wrong element or sign
    assert_allclose(infl.resid_score_factor(), expected, rtol=1e-4)


def test_mle_influence_hat_matrix_diag_option():
    # a leverage provided by the user replaces the generalized leverage
    df = data_bin
    res = GLM(
        df["constrict"],
        df[["const", "log_rate", "log_volumne"]],
        family=families.Binomial(),
    ).fit(tol=1e-12)
    infl = MLEInfluence(res)
    infl_hat = MLEInfluence(res, hat_matrix_diag=infl.hat_matrix_diag)
    assert_allclose(infl_hat.d_params, infl.d_params, rtol=1e-12)
    assert_allclose(infl_hat.cooks_distance[0], infl.cooks_distance[0], rtol=1e-12)

    # a zero leverage drops the division by 1 - hii, d_params is the one
    # step Newton update for leaving out the observation
    nobs = len(df)
    infl_zero = MLEInfluence(res, hat_matrix_diag=np.zeros(nobs))
    params = np.asarray(res.params)
    _, score_obs, hessian, _ = _logit_closed_form(
        df["constrict"].to_numpy(),
        df[["const", "log_rate", "log_volumne"]].to_numpy(),
        params,
    )
    newton = np.linalg.solve(hessian, (score_obs.sum(0) - score_obs).T).T
    assert_allclose(infl_zero.d_params, newton, rtol=1e-8, atol=1e-12)
    assert_allclose(infl_zero.params_one, params - newton, rtol=1e-8)
    assert_allclose(infl_zero.resid_studentized, infl_zero.resid, rtol=1e-12)


def test_mle_influence_generic_mle_without_resid_pearson():
    # A generic MLE model has no resid_pearson, so resid is None. The other
    # measures agree with GLM Poisson, which is the same model.
    from statsmodels.miscmodels.count import PoissonGMLE

    endog = data_bin["constrict"].to_numpy()
    exog = data_bin[["const", "log_rate", "log_volumne"]].to_numpy()
    res_glm = GLM(endog, exog, family=families.Poisson()).fit(tol=1e-12)
    res_gmle = PoissonGMLE(endog, exog).fit(
        start_params=res_glm.params, method="newton", disp=0
    )
    assert not hasattr(res_gmle, "resid_pearson")
    infl_glm = MLEInfluence(res_glm)
    infl = MLEInfluence(res_gmle, hat_matrix_diag=infl_glm.hat_matrix_diag)
    assert infl.resid is None
    # numerical score_obs and hessian of the generic model
    assert_allclose(infl.d_params, infl_glm.d_params, rtol=1e-5, atol=1e-8)
    assert_allclose(infl.cooks_distance[0], infl_glm.cooks_distance[0], rtol=1e-4)


@pytest.fixture(scope="module")
def zip_results():
    # ZeroInflated models have no generalized leverage
    from statsmodels.discrete.count_model import ZeroInflatedPoisson

    rng = np.random.default_rng(31907)
    n = 80
    exog = np.column_stack([np.ones(n), rng.uniform(-1, 1, n)])
    exog_infl = np.column_stack([np.ones(n), rng.uniform(-1, 1, n)])
    endog = rng.poisson(np.exp(0.8 + 0.5 * exog[:, 1]))
    endog[rng.random(n) < 0.25] = 0
    mod = ZeroInflatedPoisson(endog, exog, exog_infl=exog_infl)
    return mod.fit(method="newton", maxiter=100, disp=0)


def test_mle_influence_without_hat_matrix(zip_results):
    res = zip_results
    infl = MLEInfluence(res)
    with pytest.warns(UserWarning, match="hat matrix is not available"):
        assert infl.hat_matrix_diag is None

    # d_params is the one step Newton update for leaving out an observation,
    # without the division by 1 - hii
    params = np.asarray(res.params)
    score_obs = res.model.score_obs(params)
    hessian = res.model.hessian(params)
    newton = np.linalg.solve(hessian, (score_obs.sum(0) - score_obs).T).T
    # hat_matrix_diag warned when it was computed above. Later uses warn again
    # only where its None result is not cached (it is from statsmodels 0.16)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", "hat matrix is not available", UserWarning)
        d_params = infl.d_params
    assert_allclose(d_params, newton, rtol=1e-10, atol=1e-14)
    cooks = np.einsum("ij,jk,ik->i", newton, np.linalg.inv(res.cov_params()), newton)
    assert_allclose(infl.cooks_distance[0], cooks / len(params), rtol=1e-8)

    # the one step update approximates the leave-one-observation-out estimate
    for i in [0, 1, 2]:
        mask = np.arange(len(res.model.endog)) != i
        mod_i = res.model.__class__(
            res.model.endog[mask],
            res.model.exog[mask],
            exog_infl=res.model.exog_infl[mask],
        )
        res_i = mod_i.fit(start_params=params, method="newton", disp=0)
        # approximation, the tolerance only catches a wrong sign or scale
        assert_allclose(d_params[i], params - res_i.params, rtol=0.2, atol=1e-3)

    # the exog hat matrix projects on the space spanned by the exog of all
    # parts of the model, both have a constant
    exog_all = np.column_stack([res.model.exog, res.model.exog_infl[:, 1]])
    q, _ = np.linalg.qr(exog_all)
    assert_allclose(infl.hat_matrix_exog_diag, (q**2).sum(1), rtol=1e-10)

    # without leverage, there are no hat_diag and standard_resid columns
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", "hat matrix is not available", UserWarning)
        frame = infl.summary_frame()
    xnames = res.model.data.xnames
    assert list(frame.columns) == [f"dfb_{name}" for name in xnames] + [
        "cooks_d",
        "dffits_internal",
    ]
    assert_allclose(frame["cooks_d"], cooks / len(params), rtol=1e-8)
    assert_allclose(frame.iloc[:, : len(params)], d_params / res.bse, rtol=1e-12)
    assert_allclose(
        frame["dffits_internal"], infl.d_fittedvalues_scaled, rtol=1e-12
    )


@pytest.mark.matplotlib
def test_mle_influence_plot_without_hat_matrix(zip_results, close_figures):
    from statsmodels.tools.sm_exceptions import SpecificationWarning

    infl = MLEInfluence(zip_results)
    # the leverage warning is issued for every access to hat_matrix_diag
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        fig = infl.plot_influence(external=False)
    assert any(
        issubclass(w.category, SpecificationWarning)
        and "Plot uses pearson residuals and exog hat matrix" in str(w.message)
        for w in record
    )
    assert all(
        "Plot uses pearson residuals" in str(w.message)
        or "hat matrix is not available" in str(w.message)
        for w in record
    )
    offsets = fig.axes[0].collections[0].get_offsets()
    assert_allclose(offsets[:, 0], infl.hat_matrix_exog_diag, rtol=1e-12)
    assert_allclose(offsets[:, 1], infl.resid, rtol=1e-12)
    assert fig.axes[0].get_ylabel() == "Residuals"


class InfluenceCompareExact:
    # Mixin to compare and test two Influence instances

    def test_basics(self):
        infl1 = self.infl1
        infl0 = self.infl0

        assert_allclose(infl0.hat_matrix_diag, infl1.hat_matrix_diag, rtol=1e-12)

        assert_allclose(
            infl0.resid_studentized, infl1.resid_studentized, rtol=1e-12, atol=1e-7
        )

        cd_rtol = getattr(self, "cd_rtol", 1e-7)
        assert_allclose(
            infl0.cooks_distance[0], infl1.cooks_distance[0], rtol=cd_rtol, atol=1e-14
        )  # very small values possible
        assert_allclose(infl0.dfbetas, infl1.dfbetas, rtol=1e-9, atol=5e-9)
        assert_allclose(infl0.d_params, infl1.d_params, rtol=1e-9, atol=5e-9)
        assert_allclose(
            infl0.d_fittedvalues, infl1.d_fittedvalues, rtol=5e-9, atol=1e-14
        )
        assert_allclose(
            infl0.d_fittedvalues_scaled,
            infl1.d_fittedvalues_scaled,
            rtol=5e-9,
            atol=1e-14,
        )

    @pytest.mark.smoke
    @pytest.mark.thread_unsafe(reason="Uses matplotlib")
    @pytest.mark.matplotlib
    def test_plots(self, close_figures):
        import matplotlib.pyplot as plt

        infl1 = self.infl1
        infl0 = self.infl0

        infl0.plot_influence(external=False)
        infl1.plot_influence(external=False)

        infl0.plot_index("resid", threshold=0.2, title="")
        infl1.plot_index("resid", threshold=0.2, title="")
        plt.close("all")

        infl0.plot_index("dfbeta", idx=1, threshold=0.2, title="")
        infl1.plot_index("dfbeta", idx=1, threshold=0.2, title="")

        infl0.plot_index("cook", idx=1, threshold=0.2, title="")
        infl1.plot_index("cook", idx=1, threshold=0.2, title="")
        plt.close("all")

        infl0.plot_index("hat", idx=1, threshold=0.2, title="")
        infl1.plot_index("hat", idx=1, threshold=0.2, title="")

    def test_summary(self):
        infl1 = self.infl1
        infl0 = self.infl0

        df0 = infl0.summary_frame()
        df1 = infl1.summary_frame()
        assert_allclose(df0.values, df1.values, rtol=5e-5, atol=1e-14)
        pdt.assert_index_equal(df0.index, df1.index)


def _check_looo(self):
    # The one step approximation of the parameter change against the GLM
    # estimates without each observation
    infl = self.infl1
    # unwrap if needed
    results = getattr(infl.results, "_results", infl.results)
    model = results.model
    endog, exog = model.endog, model.exog
    if isinstance(model.family, families.Binomial):
        # successes and failures, endog of the model is the proportion
        endog = np.column_stack([endog, 1 - endog]) * model.n_trials[:, None]
    nobs = exog.shape[0]
    params_looo = np.empty(exog.shape)
    for i in range(nobs):
        keep = np.arange(nobs) != i
        family = model.family.__class__(link=model.family.link)
        mod_i = GLM(endog[keep], exog[keep], family=family)
        res_i = mod_i.fit(start_params=results.params, method="newton")
        params_looo[i] = res_i.params

    mask_infl = infl.cooks_distance[0] > 2 * infl.cooks_distance[0].std()
    mask_low = ~mask_infl
    diff_params = results.params - params_looo
    assert_allclose(infl.d_params[mask_low], diff_params[mask_low], atol=0.05)
    assert_allclose(infl.params_one[mask_low], params_looo[mask_low], rtol=0.01)


class TestInfluenceLogitGLMMLE(InfluenceCompareExact):

    @classmethod
    def setup_class(cls):
        df = data_bin
        res = GLM(
            df["constrict"],
            df[["const", "log_rate", "log_volumne"]],
            family=families.Binomial(),
        ).fit(attach_wls=True, atol=1e-10)

        cls.infl1 = res.get_influence()
        cls.infl0 = MLEInfluence(res)

    def test_looo(self):
        _check_looo(self)


class TestInfluenceBinomialGLMMLE(InfluenceCompareExact):
    # example based on Williams and R docs

    @classmethod
    def setup_class(cls):
        yi = np.array([0, 2, 14, 19, 30])
        ni = 40 * np.ones(len(yi))
        xi = np.arange(1, len(yi) + 1)
        exog = np.column_stack((np.ones(len(yi)), xi))
        endog = np.column_stack((yi, ni - yi))

        res = GLM(endog, exog, family=families.Binomial()).fit()

        cls.infl1 = res.get_influence()
        cls.infl0 = MLEInfluence(res)
        cls.cd_rtol = 5e-5

    def test_looo(self):
        _check_looo(self)

    def test_r(self):
        # values from R,
        # > xi <- 1:5
        # > yi <- c(0,2,14,19,30)    # number of mice responding to dose xi
        # > mi <- rep(40, 5)         # number of mice exposed
        # > glmI <- glm(cbind(yi, mi -yi) ~ xi, family = binomial)
        # > imI <- influence.measures(glmI)
        # > t(imI$infmat)

        # dfbeta/dfbetas and dffits do not make sense to me and are furthe away from
        # looo than mine
        # resid seem to be resid_deviance based and not resid_pearson
        # I did not compare cov.r
        infl1 = self.infl1
        cooks_d = [
            0.25220202795934726,
            0.26107981497746285,
            1.28985614424132389,
            0.08449722285516942,
            0.36362110845918005,
        ]
        hat = [
            0.2594393406119333,
            0.3696442663244837,
            0.3535768402250521,
            0.389209198535791057,
            0.6281303543027403,
        ]

        assert_allclose(infl1.hat_matrix_diag, hat, rtol=5e-6)
        assert_allclose(infl1.cooks_distance[0], cooks_d, rtol=1e-5)


class TestInfluenceGaussianGLMMLE(InfluenceCompareExact):

    @classmethod
    def setup_class(cls):
        from .test_diagnostic import get_duncan_data

        endog, exog, labels = get_duncan_data()
        data = pd.DataFrame(
            np.column_stack((endog, exog)),
            columns="y const var1 var2".split(),
            index=labels,
        )

        res = GLM.from_formula("y ~ const + var1 + var2 - 1", data).fit()
        # res = GLM(endog, exog).fit()

        cls.infl1 = res.get_influence()
        cls.infl0 = MLEInfluence(res)

    def test_looo(self):
        _check_looo(self)


class TestInfluenceGaussianGLMOLS(InfluenceCompareExact):

    @classmethod
    def setup_class(cls):
        from .test_diagnostic import get_duncan_data

        endog, exog, labels = get_duncan_data()
        data = pd.DataFrame(
            np.column_stack((endog, exog)),
            columns="y const var1 var2".split(),
            index=labels,
        )

        res0 = GLM.from_formula("y ~ const + var1 + var2 - 1", data).fit()
        res1 = OLS.from_formula("y ~ const + var1 + var2 - 1", data).fit()
        cls.infl1 = res1.get_influence()
        cls.infl0 = res0.get_influence()

    def test_basics(self):
        # needs to override attributes that are not equivalent,
        # i.e., not available or different definition like external vs internal
        infl1 = self.infl1
        infl0 = self.infl0

        assert_allclose(infl0.hat_matrix_diag, infl1.hat_matrix_diag, rtol=1e-12)
        assert_allclose(
            infl0.resid_studentized, infl1.resid_studentized, rtol=1e-12, atol=1e-7
        )
        assert_allclose(
            infl0.cooks_distance, infl1.cooks_distance, rtol=1e-7, atol=1e-14
        )  # very small values possible
        assert_allclose(infl0.dfbetas, infl1.dfbetas, rtol=0.1)  # changed
        # OLSInfluence only has looo dfbeta/d_params
        assert_allclose(infl0.d_params, infl1.dfbeta, rtol=1e-9, atol=1e-14)
        # d_fittedvalues is not available in OLSInfluence, i.e., only scaled dffits
        # assert_allclose(infl0.d_fittedvalues, infl1.d_fittedvalues, rtol=1e-9)
        assert_allclose(
            infl0.d_fittedvalues_scaled, infl1.dffits_internal[0], rtol=1e-9
        )

        # specific to linear link
        assert_allclose(infl0.d_linpred, infl0.d_fittedvalues, rtol=1e-12)
        assert_allclose(infl0.d_linpred_scaled, infl0.d_fittedvalues_scaled, rtol=1e-12)

    def test_summary(self):
        infl1 = self.infl1
        infl0 = self.infl0

        df0 = infl0.summary_frame()
        df1 = infl1.summary_frame()
        # just some basic check on overlap except for dfbetas
        cols = ["cooks_d", "standard_resid", "hat_diag", "dffits_internal"]
        assert_allclose(df0[cols].values, df1[cols].values, rtol=1e-5)
        pdt.assert_index_equal(df0.index, df1.index)


class TestInfluenceLogitCompare(InfluenceCompareExact):

    @classmethod
    def setup_class(cls):
        df = data_bin
        mod = GLM(
            df["constrict"],
            df[["const", "log_rate", "log_volumne"]],
            family=families.Binomial(),
        )
        res = mod.fit(method="newton", tol=1e-10)
        from statsmodels.discrete.discrete_model import Logit

        mod2 = Logit(df["constrict"], df[["const", "log_rate", "log_volumne"]])
        res2 = mod2.fit(method="newton", tol=1e-10)

        cls.infl1 = res.get_influence()
        cls.infl0 = res2.get_influence()


class TestInfluenceProbitCompare(InfluenceCompareExact):

    @classmethod
    def setup_class(cls):
        df = data_bin
        mod = GLM(
            df["constrict"],
            df[["const", "log_rate", "log_volumne"]],
            family=families.Binomial(link=families.links.Probit()),
        )
        res = mod.fit(method="newton", tol=1e-10)
        from statsmodels.discrete.discrete_model import Probit

        mod2 = Probit(df["constrict"], df[["const", "log_rate", "log_volumne"]])
        res2 = mod2.fit(method="newton", tol=1e-10)

        cls.infl1 = MLEInfluence(res)  # res.get_influence()
        cls.infl0 = res2.get_influence()

    def test_basics_specific(self):
        infl1 = self.infl1
        infl0 = self.infl0
        res1 = self.infl1.results
        res0 = self.infl0.results

        assert_allclose(res1.params, res1.params, rtol=1e-10)

        d1 = res1.model._deriv_mean_dparams(res1.params)
        d0 = res1.model._deriv_mean_dparams(res0.params)
        assert_allclose(d0, d1, rtol=1e-10)

        d1 = res1.model._deriv_score_obs_dendog(res1.params)
        d0 = res1.model._deriv_score_obs_dendog(res0.params)
        assert_allclose(d0, d1, rtol=1e-10)

        s1 = res1.model.score_obs(res1.params)
        s0 = res1.model.score_obs(res0.params)
        assert_allclose(s0, s1, rtol=1e-10)

        assert_allclose(infl0.hessian, infl1.hessian, rtol=1e-10)


class TestInfluencePoissonCompare(InfluenceCompareExact):

    @classmethod
    def setup_class(cls):
        df = data_bin
        mod = GLM(
            df["constrict"],
            df[["const", "log_rate", "log_volumne"]],
            family=families.Poisson(),
        )
        res = mod.fit(attach_wls=True, atol=1e-10)
        from statsmodels.discrete.discrete_model import Poisson

        mod2 = Poisson(df["constrict"], df[["const", "log_rate", "log_volumne"]])
        res2 = mod2.fit(tol=1e-10)

        cls.infl0 = res.get_influence()
        cls.infl1 = res2.get_influence()


def test_mle_influence_without_score_derivative():
    # NegativeBinomial does not implement the derivative of the score with
    # respect to endog, so there is no leverage and the measures are computed
    # without it. This raised AttributeError.
    from statsmodels.discrete.discrete_model import (
        NegativeBinomial,
        NegativeBinomialP,
    )

    rng = np.random.default_rng(40863)
    n = 60
    exog = np.column_stack([np.ones(n), rng.uniform(-1, 1, n)])
    endog = rng.negative_binomial(2, 2 / (2 + np.exp(0.5 + 0.5 * exog[:, 1])))
    res = NegativeBinomial(endog, exog).fit(method="newton", tol=1e-12, disp=0)
    infl = res.get_influence()
    with pytest.warns(UserWarning, match="hat matrix is not available"):
        assert infl.hat_matrix_diag is None

    # NegativeBinomialP with p=2 is the same model and has the leverage, its
    # d_params includes the division by 1 - hii. The tolerance allows for
    # the difference between the two estimates.
    mod_p = NegativeBinomialP(endog, exog, p=2)
    res_p = mod_p.fit(method="newton", tol=1e-12, disp=0)
    assert_allclose(res.params, res_p.params, rtol=1e-8)
    infl_p = res_p.get_influence()
    hat = infl_p.hat_matrix_diag
    # hat_matrix_diag warned when it was computed above. Later uses warn again
    # only where its None result is not cached (it is from statsmodels 0.16)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", "hat matrix is not available", UserWarning)
        d_params = infl.d_params
    assert_allclose(d_params, infl_p.d_params * (1 - hat)[:, None], rtol=1e-6)

    cov_inv = np.linalg.inv(res.cov_params())
    cooks = np.einsum("ij,jk,ik->i", d_params, cov_inv, d_params) / 3
    assert_allclose(infl.cooks_distance[0], cooks, rtol=1e-10)
    with warnings.catch_warnings():
        # the leverage warning and the default link warning of get_prediction
        warnings.simplefilter("ignore", UserWarning)
        frame = infl.summary_frame()
    columns = ["dfb_const", "dfb_x1", "dfb_alpha", "cooks_d", "dffits_internal"]
    assert list(frame.columns) == columns
    assert_allclose(frame["cooks_d"], cooks, rtol=1e-10)


def test_vif_instability():
    rs = np.random.RandomState(42)
    n = 500
    x1 = rs.uniform(1000, 100000, n)
    x2 = rs.uniform(5, 50, n)

    exog = np.column_stack([np.ones(n), np.log(x1), 1.0 / x2, x1, x2])

    # 1. Test happy path (standardize=True)
    vif_const = variance_inflation_factor(exog, 0, standardize=True)
    assert_allclose(vif_const, 1.0, atol=1e-2)

    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        variance_inflation_factor(exog, 1, standardize=True)

    # 2. Test legacy path warning and explosion (standardize=False)
    with pytest.warns(UserWarning, match="The design matrix is poorly conditioned"):
        vif_legacy = variance_inflation_factor(exog, 0, standardize=False)
    assert vif_legacy > 100

    # 3. Test that standardize=False computes perfectly on clean, well-conditioned data
    clean_exog = np.column_stack([np.ones(100), rs.normal(0, 1, (100, 2))])
    vif_true = variance_inflation_factor(clean_exog, 1, standardize=True)
    vif_false = variance_inflation_factor(clean_exog, 1, standardize=False)
    assert_allclose(vif_true, vif_false, rtol=1e-7)


@pytest.mark.parametrize(
    "alpha, level", [(0.05, "95%"), (0.1, "90%"), (0.01, "99%"), (0.025, "97.5%")]
)
def test_summary_table_confidence_level(alpha, level):
    # The column labels of the intervals show the confidence level, they
    # showed 95% for every alpha.
    rng = np.random.default_rng(3344)
    n = 20
    exog = np.column_stack([np.ones(n), rng.standard_normal(n)])
    endog = exog @ [1.0, 0.5] + rng.standard_normal(n)
    res = OLS(endog, exog).fit()
    st, data, colnames = summary_table(res, alpha=alpha)
    assert colnames[4:8] == [
        f"Mean ci\n{level} low",
        f"Mean ci\n{level} upp",
        f"Predict ci\n{level} low",
        f"Predict ci\n{level} upp",
    ]
    assert str(st).count(f"{level} low") == 2
    # the intervals have this level
    frame = res.get_prediction().summary_frame(alpha=alpha)
    columns = ["mean_ci_lower", "mean_ci_upper", "obs_ci_lower", "obs_ci_upper"]
    assert_allclose(data[:, 4:8], frame[columns], rtol=1e-10)


def test_olsinfluence_closed_form_measures():
    rs = np.random.RandomState(20260821)
    n = 60
    exog = np.column_stack([np.ones(n), rs.standard_normal((n, 2))])
    endog = exog @ [1.0, 0.5, -0.5] + rs.standard_normal(n)
    res = OLS(endog, exog).fit()
    infl = OLSInfluence(res)

    hii = infl.hat_matrix_diag
    assert_allclose(infl.resid_press, infl.resid / (1 - hii))
    assert_allclose(infl.hat_diag_factor, hii / (1 - hii))
    assert_allclose(infl.ess_press, np.dot(infl.resid_press, infl.resid_press))
    assert_allclose(infl.resid_var, infl.scale * (1 - hii))
    assert_allclose(infl.resid_std, np.sqrt(infl.resid_var))


def _ols_closed_form(endog, exog):
    # hat matrix diagonal, internally and externally studentized residuals
    nobs, k_vars = exog.shape
    q, _ = np.linalg.qr(exog)
    hat = (q**2).sum(1)
    resid = endog - q @ (q.T @ endog)
    ssr = resid @ resid
    resid_int = resid / np.sqrt(ssr / (nobs - k_vars) * (1 - hat))
    sigma2_looo = (ssr - resid**2 / (1 - hat)) / (nobs - k_vars - 1)
    resid_ext = resid / np.sqrt(sigma2_looo * (1 - hat))
    return hat, resid_int, resid_ext


@pytest.fixture
def ols_results():
    rng = np.random.default_rng(95301)
    n = 30
    exog = np.column_stack([np.ones(n), rng.standard_normal((n, 2))])
    endog = exog @ [1.0, 0.5, -0.5] + rng.standard_normal(n)
    endog[3] += 4  # an outlier
    return OLS(endog, exog).fit()


def test_olsinfluence_influence_looo(ols_results):
    # gretl's influence measure u h / (1 - h) is the change in the fitted
    # value of an observation when it is left out of the regression
    res = ols_results
    exog, endog = res.model.exog, res.model.endog
    n = len(endog)
    expected = np.empty(n)
    for i in range(n):
        mask = np.arange(n) != i
        params_i = np.linalg.lstsq(exog[mask], endog[mask], rcond=None)[0]
        expected[i] = exog[i] @ (res.params - params_i)
    assert_allclose(OLSInfluence(res).influence, expected, rtol=1e-10)


def test_olsinfluence_get_resid_studentized_external(ols_results):
    res = ols_results
    infl = OLSInfluence(res)
    nobs, k_vars = res.model.exog.shape
    hat, resid_int, resid_ext = _ols_closed_form(res.model.endog, res.model.exog)
    assert_allclose(infl.get_resid_studentized_external(), resid_int, rtol=1e-10)
    # one standard deviation for all observations
    expected = res.resid / (2.0 * np.sqrt(1 - hat))
    assert_allclose(infl.get_resid_studentized_external(2.0), expected, rtol=1e-10)
    # one for each observation, the leave-one-out estimates
    resid = res.resid
    ssr = resid @ resid
    sigma = np.sqrt((ssr - resid**2 / (1 - hat)) / (nobs - k_vars - 1))
    assert_allclose(infl.get_resid_studentized_external(sigma), resid_ext, rtol=1e-10)


@pytest.mark.matplotlib
def test_olsinfluence_plot_index(ols_results, close_figures):
    res = ols_results
    infl = OLSInfluence(res)
    nobs, k_vars = res.model.exog.shape
    hat, resid_int, resid_ext = _ols_closed_form(res.model.endog, res.model.exog)

    # by default all observations are labeled and the title is "Index Plot"
    fig = infl.plot_index("resid_studentized")
    ax = fig.axes[0]
    assert_allclose(ax.collections[0].get_offsets()[:, 1], resid_int, rtol=1e-10)
    assert_allclose(ax.collections[0].get_offsets()[:, 0], np.arange(nobs))
    assert ax.get_title() == "Index Plot"
    assert ax.get_ylabel() == "Internally Studentized Residuals"
    assert len(ax.texts) == nobs

    # other attributes by name, idx selects an element of a tuple attribute
    dffits = resid_ext * np.sqrt(hat / (1 - hat))
    threshold = 2 * np.sqrt(k_vars / nobs)
    fig = infl.plot_index("dffits", idx=0, threshold=threshold, title="DFFITS")
    ax = fig.axes[0]
    assert_allclose(ax.collections[0].get_offsets()[:, 1], dffits, rtol=1e-10)
    assert ax.get_title() == "DFFITS"
    assert ax.get_ylabel() == "dffits"
    n_large = (np.abs(dffits) > threshold).sum()
    assert 0 < n_large < nobs
    assert len(ax.texts) == n_large


@pytest.mark.matplotlib
def test_olsinfluence_plot_influence_default_external(ols_results, close_figures):
    # without leave-one-observation-out results, the plot uses the
    # internally studentized residuals
    res = ols_results
    hat, resid_int, _ = _ols_closed_form(res.model.endog, res.model.exog)
    fig = OLSInfluence(res).plot_influence()
    offsets = fig.axes[0].collections[0].get_offsets()
    assert_allclose(offsets[:, 0], hat, rtol=1e-10)
    assert_allclose(offsets[:, 1], resid_int, rtol=1e-10)
    assert fig.axes[0].get_ylabel() == "Studentized Residuals"


# OLSInfluence should not warn about the rank deficient auxiliary regression
@pytest.mark.filterwarnings(
    "error::statsmodels.tools.sm_exceptions.SingularMatrixWarning"
)
@pytest.mark.parametrize("leverage_one", [False, True])
def test_olsinfluence_looo_closed_form(leverage_one):
    # GH#9009: for OLS, the LOOO results use closed form updates.
    # Compare with explicit leave-one-observation-out regressions.
    rng = np.random.default_rng(9009)
    n = 40
    exog = np.column_stack([np.ones(n), rng.standard_normal((n, 2))])
    exog[:2, 2] *= 20  # a few high leverage observations
    if leverage_one:
        # dummy for a single observation, hat diagonal is one, dropping it
        # makes exog rank deficient
        exog = np.column_stack([exog, np.eye(n)[:, 5]])
    endog = exog @ np.linspace(1, -1, exog.shape[1]) + rng.standard_normal(n)
    res = OLS(endog, exog).fit()
    infl = OLSInfluence(res)

    params = np.empty(exog.shape)
    mse_resid = np.empty(n)
    det_cov_params = np.empty(n)
    for i in range(n):
        mask = np.arange(n) != i
        with warnings.catch_warnings():
            # dropping the observation with hat diagonal one gives a rank
            # deficient exog
            warnings.simplefilter("ignore", SingularMatrixWarning)
            res_i = OLS(endog[mask], exog[mask]).fit()
            params[i] = res_i.params
            mse_resid[i] = res_i.mse_resid
            det_cov_params[i] = np.linalg.det(res_i.cov_params())

    assert_allclose(infl.params_not_obsi, params, rtol=1e-10, atol=1e-12)
    assert_allclose(infl.sigma2_not_obsi, mse_resid, rtol=1e-10)
    assert_allclose(infl.det_cov_params_not_obsi, det_cov_params, rtol=1e-10)
    assert_allclose(infl.dfbeta, res.params - params, rtol=1e-10, atol=1e-12)
    dfbetas = (res.params - params) / np.sqrt(
        mse_resid[:, None] * np.diag(res.normalized_cov_params)
    )
    assert_allclose(infl.dfbetas, dfbetas, rtol=1e-10, atol=1e-12)
    # 1 - hii is zero or rounding noise for observation 5, the warning depends
    # on the rounding
    with warns_or_none(RuntimeWarning, match=HII_ONE_WARNING):
        resid_ext = res.resid / np.sqrt(mse_resid * (1 - infl.hat_matrix_diag))
        if leverage_one:
            # resid and 1 - hii are both zero up to rounding for observation 5
            resid_ext[5] = infl.resid_studentized_external[5]
        assert_allclose(infl.resid_studentized_external, resid_ext, rtol=1e-10)
    cov_ratio = det_cov_params / np.linalg.det(res.cov_params())
    assert_allclose(infl.cov_ratio, cov_ratio, rtol=1e-10)


def test_olsinfluence_looo_loop_matches_closed_form():
    # A model class other than OLS takes the leave-one-observation-out
    # regression loop; it must agree with the closed form used for OLS.
    class LoopOLS(OLS):
        pass

    rng = np.random.default_rng(10367)
    n = 30
    exog = np.column_stack([np.ones(n), rng.standard_normal((n, 2))])
    endog = exog @ [1.0, 0.5, -0.5] + rng.standard_normal(n)
    infl_closed = OLSInfluence(OLS(endog, exog).fit())
    infl_loop = OLSInfluence(LoopOLS(endog, exog).fit())
    assert infl_loop.model_class is LoopOLS

    assert_allclose(
        infl_loop.params_not_obsi, infl_closed.params_not_obsi, rtol=1e-10
    )
    assert_allclose(
        infl_loop.sigma2_not_obsi, infl_closed.sigma2_not_obsi, rtol=1e-10
    )
    assert_allclose(
        infl_loop.det_cov_params_not_obsi,
        infl_closed.det_cov_params_not_obsi,
        rtol=1e-10,
    )
    assert_allclose(infl_loop.dfbetas, infl_closed.dfbetas, rtol=1e-10)
    assert_allclose(infl_loop.cov_ratio, infl_closed.cov_ratio, rtol=1e-10)


@pytest.mark.thread_unsafe(reason="Uses matplotlib")
@pytest.mark.matplotlib
@pytest.mark.parametrize(
    "attribute", ["resid_studentized_external", "dfbetas", "cov_ratio"]
)
def test_olsinfluence_plot_influence_external_after_looo(attribute, close_figures):
    # By default, plot_influence uses the externally studentized residuals
    # once the leave-one-observation-out results are computed, by any of the
    # measures that need them. It checked a wrong cache key and always used
    # the internally studentized residuals.
    rng = np.random.default_rng(27503)
    n = 25
    exog = np.column_stack([np.ones(n), rng.standard_normal((n, 2))])
    endog = exog @ [1.0, 0.5, -0.5] + rng.standard_normal(n)
    endog[4] += 4  # an outlier, where the two residuals differ most
    res = OLS(endog, exog).fit()
    # closed forms, e.g. Belsley, Kuh and Welsch (1980)
    q, _ = np.linalg.qr(exog)
    hat = (q**2).sum(1)
    resid = res.resid
    ssr = resid @ resid
    resid_int = resid / np.sqrt(ssr / (n - 3) * (1 - hat))
    sigma2_looo = (ssr - resid**2 / (1 - hat)) / (n - 3 - 1)
    resid_ext = resid / np.sqrt(sigma2_looo * (1 - hat))

    infl = OLSInfluence(res)
    fig = infl.plot_influence()
    offsets = fig.axes[0].collections[0].get_offsets()
    assert_allclose(offsets[:, 1], resid_int, rtol=1e-10)

    getattr(infl, attribute)
    fig = infl.plot_influence()
    offsets = fig.axes[0].collections[0].get_offsets()
    assert_allclose(offsets[:, 0], hat, rtol=1e-10)
    assert_allclose(offsets[:, 1], resid_ext, rtol=1e-10)
    fig = infl.plot_influence(external=False)
    offsets = fig.axes[0].collections[0].get_offsets()
    assert_allclose(offsets[:, 1], resid_int, rtol=1e-10)


@pytest.mark.thread_unsafe(reason="Uses matplotlib")
@pytest.mark.matplotlib
@pytest.mark.parametrize("influence_class", [MLEInfluence, GLMInfluence])
def test_mle_influence_plot_influence_default_internal(
    influence_class, close_figures
):
    # MLEInfluence and GLMInfluence have no externally studentized residuals.
    # The default must not use them, also if leave-one-observation-out
    # results are cached under the name that OLSInfluence uses.
    endog = data_bin["constrict"].to_numpy()
    exog = data_bin[["const", "log_rate", "log_volumne"]].to_numpy()
    res = GLM(endog, exog, family=families.Binomial()).fit(tol=1e-12)
    # internally studentized pearson residuals of the logit model
    prob = res.fittedvalues
    weights = prob * (1 - prob)
    q, _ = np.linalg.qr(exog * np.sqrt(weights)[:, None])
    hat = (q**2).sum(1)
    resid_int = (endog - prob) / np.sqrt(weights * (1 - hat))

    infl = influence_class(res)
    assert_allclose(infl.resid_studentized, resid_int, rtol=1e-8)
    infl._cache["_res_looo"] = {}
    fig = infl.plot_influence()
    offsets = fig.axes[0].collections[0].get_offsets()
    assert_allclose(offsets[:, 0], hat, rtol=1e-8)
    assert_allclose(offsets[:, 1], resid_int, rtol=1e-8)
    assert fig.axes[0].get_ylabel() == "Studentized Residuals"


@pytest.mark.parametrize("model_type", ["WLS", "WLS subclass"])
def test_olsinfluence_wls_matches_weighted_looo(model_type):
    # GH#9067: OLSInfluence on WLS results refit the leave-one-observation-out
    # regressions without weights and used an unweighted hat matrix, so
    # dfbeta, cooks_distance and the studentized residuals were wrong.
    # Compare with explicit weighted leave-one-observation-out regressions.
    # The WLS subclass takes the regression loop instead of the closed form.
    class LoopWLS(WLS):
        pass

    model_class = WLS if model_type == "WLS" else LoopWLS
    rng = np.random.default_rng(9067)
    n, k_vars = 50, 3
    exog = np.column_stack([np.ones(n), rng.standard_normal((n, 2))])
    exog[:2, 2] *= 10  # a few high leverage observations
    weights = rng.uniform(0.2, 5, n)
    endog = exog @ [1.0, 2.0, -1.0] + rng.standard_normal(n) / np.sqrt(weights)
    res = model_class(endog, exog, weights=weights).fit()
    infl = OLSInfluence(res)

    params = np.empty(exog.shape)
    mse_resid = np.empty(n)
    det_cov_params = np.empty(n)
    for i in range(n):
        mask = np.arange(n) != i
        res_i = WLS(endog[mask], exog[mask], weights=weights[mask]).fit()
        params[i] = res_i.params
        mse_resid[i] = res_i.mse_resid
        det_cov_params[i] = np.linalg.det(res_i.cov_params())

    sqrt_w = np.sqrt(weights)
    wexog = exog * sqrt_w[:, None]
    xtwx_inv = np.linalg.inv(wexog.T @ wexog)
    hat = np.einsum("ij,jk,ik->i", wexog, xtwx_inv, wexog)
    assert_allclose(infl.hat_matrix_diag, hat, rtol=1e-10)

    assert_allclose(infl.params_not_obsi, params, rtol=1e-10, atol=1e-12)
    assert_allclose(infl.sigma2_not_obsi, mse_resid, rtol=1e-10)
    assert_allclose(infl.det_cov_params_not_obsi, det_cov_params, rtol=1e-10)
    dfbeta = res.params - params
    assert_allclose(infl.dfbeta, dfbeta, rtol=1e-10, atol=1e-12)
    cov_ratio = det_cov_params / np.linalg.det(res.cov_params())
    assert_allclose(infl.cov_ratio, cov_ratio, rtol=1e-10)

    # Cook's distance from its definition with the weighted cross product
    cooks = np.einsum("ij,jk,ik->i", dfbeta, np.linalg.inv(xtwx_inv), dfbeta)
    cooks /= k_vars * res.mse_resid
    assert_allclose(infl.cooks_distance[0], cooks, rtol=1e-10)

    wresid = res.resid * sqrt_w
    resid_int = wresid / np.sqrt(res.mse_resid * (1 - hat))
    assert_allclose(infl.resid_studentized_internal, resid_int, rtol=1e-10)
    resid_ext = wresid / np.sqrt(mse_resid * (1 - hat))
    assert_allclose(infl.resid_studentized_external, resid_ext, rtol=1e-10)

    # PRESS residuals stay on the scale of endog: the prediction error of
    # the leave-one-observation-out fit.
    resid_press = endog - np.einsum("ij,ij->i", exog, params)
    assert_allclose(infl.resid_press, resid_press, rtol=1e-10)


def test_olsinfluence_gls_without_sigma_matches_ols():
    # Models other than OLS and WLS keep endog and exog unwhitened and take the
    # regression loop. GLS without sigma is OLS, so all measures must agree.
    rng = np.random.default_rng(90670)
    n = 30
    exog = np.column_stack([np.ones(n), rng.standard_normal((n, 2))])
    endog = exog @ [1.0, 0.5, -0.5] + rng.standard_normal(n)
    infl_gls = OLSInfluence(GLS(endog, exog).fit())
    infl_ols = OLSInfluence(OLS(endog, exog).fit())

    assert_allclose(infl_gls.hat_matrix_diag, infl_ols.hat_matrix_diag, rtol=1e-10)
    assert_allclose(infl_gls.dfbeta, infl_ols.dfbeta, rtol=1e-10, atol=1e-12)
    assert_allclose(
        infl_gls.resid_studentized_external,
        infl_ols.resid_studentized_external,
        rtol=1e-10,
    )
    assert_allclose(infl_gls.cooks_distance[0], infl_ols.cooks_distance[0], rtol=1e-10)


def test_olsinfluence_wls_r_influence_measures():
    # GH#9067: Reference values from R 4.6.1 (stats, base R).
    #   y <- c(2.1, 3.9, 6.2, 7.8, 10.1, 12.2, 13.8, 16.5)
    #   x1 <- 1:8
    #   x2 <- c(1, 0, 1, 0, 1, 0, 0, 1)
    #   w <- c(1, 2, 0.5, 1, 3, 1, 0.25, 2)
    #   fit <- lm(y ~ x1 + x2, weights = w)
    #   hatvalues(fit); rstandard(fit); rstudent(fit); cooks.distance(fit)
    #   dffits(fit); covratio(fit); dfbeta(fit); dfbetas(fit)
    # cooks.distance, dffits and covratio are identical to the columns of
    # influence.measures(fit)$infmat. The values are printed with 15 digits.
    y = np.array([2.1, 3.9, 6.2, 7.8, 10.1, 12.2, 13.8, 16.5])
    x1 = np.arange(1.0, 9.0)
    x2 = np.array([1.0, 0, 1, 0, 1, 0, 0, 1])
    weights = np.array([1.0, 2, 0.5, 1, 3, 1, 0.25, 2])
    exog = np.column_stack([np.ones(8), x1, x2])

    # fmt: off
    hat = [
        0.500818926296633, 0.587625113739763, 0.123566878980892,
        0.237033666969973, 0.462966333030027, 0.341128298453139,
        0.113375796178344, 0.633484986351228,
    ]
    rstandard = [
        0.786053746421487, 0.657706054624384, 0.375104442479753,
        -1.01528011893883, -1.62812210912733, 0.9172300591081,
        -0.966429023119503, 1.47503314381012,
    ]
    rstudent = [
        0.751000331903412, 0.615497410810194, 0.34032628788785,
        -1.01921086041045, -2.12449284531458, 0.89955982581948,
        -0.958551551257641, 1.75540815948704,
    ]
    cooks = [
        0.206635935679727, 0.205471014136662, 0.00661251174830449,
        0.106746874989939, 0.761729176106538, 0.145195178797201,
        0.039810665732168, 1.25350727920438,
    ]
    dffits = [
        0.752231368698551, 0.734734275237678, 0.127787138346727,
        -0.568088990886466, -1.97255545541674, 0.647274500367194,
        -0.34277240991915, 2.30781180875216,
    ]
    covratio = [
        2.63399270087544, 3.61028467846914, 2.04560362400882,
        1.28063586685915, 0.377214773394677, 1.70564445917374,
        1.18464262309972, 0.960395746774834,
    ]
    # columns are const, x1, x2
    dfbeta = [
        [0.0611321464480507, -0.0164959760256645, 0.0542678078404213],
        [0.0931801035523767, -0.00881970852102587, -0.0477246827132434],
        [0.00807213746111685, -0.00217819582284106, 0.0108909791142053],
        [-0.0440238673093067, -0.00122027777189976, 0.0503129912106363],
        [-0.00783122206226107, 0.0021131869056895, -0.108145447526462],
        [0.0129035560946731, 0.00925332806223374, -0.0605937853384931],
        [0.000928325646094153, -0.00603411669961197, 0.0301705834980598],
        [-0.129725488459762, 0.0350052905367612, 0.0434087863571919],
    ]
    dfbetas = [
        [0.460086768752802, -0.626121722962813, 0.444764380975708],
        [0.686909924840982, -0.327900056075996, -0.383122161429812],
        [0.0576917947881697, -0.0785114643733512, 0.0847637277882975],
        [-0.348135702275125, -0.0486664568917755, 0.433269514459581],
        [-0.0804970657845683, 0.10954664412348, -1.21053228073044],
        [0.0996881184615388, 0.360530989434074, -0.509776358670679],
        [0.00725317358218219, -0.237767276679144, 0.256701882690098],
        [-1.21614080482432, 1.65501863517206, 0.443153120178539],
    ]
    # fmt: on

    infl = OLSInfluence(WLS(y, exog, weights=weights).fit())
    rtol = 1e-8
    assert_allclose(infl.hat_matrix_diag, hat, rtol=rtol)
    assert_allclose(infl.resid_studentized_internal, rstandard, rtol=rtol)
    assert_allclose(infl.resid_studentized_external, rstudent, rtol=rtol)
    assert_allclose(infl.cooks_distance[0], cooks, rtol=rtol)
    assert_allclose(infl.dffits[0], dffits, rtol=rtol)
    assert_allclose(infl.cov_ratio, covratio, rtol=rtol)
    assert_allclose(infl.dfbeta, dfbeta, rtol=rtol)
    assert_allclose(infl.dfbetas, dfbetas, rtol=rtol)


# Reference values from generate_results_influence_models.R
results_models_r = json.loads(
    cur_dir.joinpath("results", "influence_models_R.json").read_text(encoding="utf-8")
)


def _glm_model(case):
    if case == "logit":
        # the same data as in TestInfluenceBinomialGLMMLE.test_r
        endog = np.array([0, 2, 14, 19, 30])
        exog = np.column_stack([np.ones(5), np.arange(1, 6)])
        return GLM(np.column_stack([endog, 40 - endog]), exog, families.Binomial())
    if case == "probit":
        exog = data_bin[["const", "log_rate", "log_volumne"]]
        family = families.Binomial(families.links.Probit())
        return GLM(data_bin["constrict"], exog, family)
    if case == "poisson_exposure":
        data = cpunish.load_pandas().data
        exog = add_constant(data[["PERPOVERTY", "SOUTH"]])
        family = families.Poisson()
        return GLM(data["EXECUTIONS"], exog, family, exposure=data["VC100k96"])
    data = scotland.load_pandas().data
    exog = add_constant(data[["COUTAX", "UNEMPF", "AGE"]])
    weights = np.tile([1, 2, 0.5, 3], 8) if case == "gamma_weights" else None
    family = families.Gamma(families.links.Log())
    return GLM(data["YES"], exog, family, var_weights=weights)


@pytest.mark.parametrize(
    "case, influence_class",
    [
        ("logit", "GLMInfluence"),
        ("probit", "GLMInfluence"),
        ("gamma", "GLMInfluence"),
        ("gamma_weights", "GLMInfluence"),
        ("poisson_exposure", "GLMInfluence"),
        # canonical links only, MLEInfluence uses the observed information
        ("logit", "MLEInfluence"),
        ("poisson_exposure", "MLEInfluence"),
    ],
)
def test_influence_glm_r(case, influence_class):
    # R 4.6 boot::glm.diag, dfbeta, dfbetas, dffits and cooks.distance, which use
    # the expected information
    expected = {k: np.array(v) for k, v in results_models_r["glm"][case].items()}
    model = _glm_model(case)
    res = model.fit(tol=1e-13, tol_criterion="params", maxiter=200)
    if influence_class == "GLMInfluence":
        infl = res.get_influence(observed=False)
    else:
        infl = MLEInfluence(res)

    assert_allclose(res.params, expected["params"], rtol=1e-8)
    assert_allclose(infl.hat_matrix_diag, expected["hat"], rtol=1e-8)
    assert_allclose(infl.resid_studentized, expected["resid_studentized"], rtol=1e-8)
    cooks, pvalues = infl.cooks_distance
    assert_allclose(cooks, expected["cooks"], rtol=1e-8)
    assert_allclose(pvalues, expected["cooks_pvalue"], rtol=1e-8)
    assert_allclose(infl.d_params, expected["dfbeta"], rtol=1e-8)
    # If the dispersion is estimated, R scales dfbetas and dffits with a
    # leave-one-out estimate, statsmodels with that of the full sample
    factor = np.ones(len(cooks))
    if case.startswith("gamma"):
        factor = expected["sigma"] / np.sqrt(expected["dispersion"])
        assert np.abs(factor - 1).max() > 0.05
    assert_allclose(infl.dfbetas, expected["dfbetas"] * factor[:, None], rtol=1e-8)
    dffits = expected["dffits"] * factor
    assert_allclose(infl.d_fittedvalues_scaled, dffits, rtol=1e-8)
    d_linpred = (expected["dfbeta"] * model.exog).sum(1)
    # d_params on the scale of the mean, with the derivative at the full fit
    d_mean = d_linpred / model.family.link.deriv(res.mu)
    assert_allclose(infl.d_fittedvalues, d_mean, rtol=1e-8)
    if influence_class == "GLMInfluence":
        assert_allclose(infl.d_linpred, d_linpred, rtol=1e-8)
        assert_allclose(infl.d_linpred_scaled, dffits, rtol=1e-8)


@pytest.mark.parametrize(
    "case, family, cov_struct",
    [
        ("gaussian", families.Gaussian(), Exchangeable),
        ("poisson", families.Poisson(), Exchangeable),
        ("binomial", families.Binomial(), Independence),
    ],
)
def test_influence_gee_r(case, family, cov_struct):
    # R glmtoolbox: dfbeta, leverage and cooks.distance of glmgee, with method
    # "Preisser-Qaqish" and varest="model"
    expected = {k: np.array(v) for k, v in results_models_r["gee"][case].items()}
    path = cur_dir.parents[1] / "genmod" / "tests" / "results" / "gee_small_sample.csv"
    data = pd.read_csv(path)
    endog = data[{"gaussian": "y_gauss", "poisson": "y_pois"}.get(case, "y_bin")]
    exog = add_constant(data[["x1", "x2"]])
    model = GEE(endog, exog, data["id"], family=family, cov_struct=cov_struct())
    res = model.fit(ctol=1e-12, maxiter=500)
    infl = res.get_influence()
    assert_allclose(res.params, expected["params"], rtol=1e-9)
    assert_allclose(infl.d_params, expected["d_params"], rtol=1e-9)
    assert_allclose(infl.leverage, expected["leverage"], rtol=1e-9)
    # glmtoolbox estimates the scale for all families, GEE fixes it at 1 for
    # Poisson and Binomial. The scale of Gaussian is estimated in both.
    factor = expected["phi"] / res.scale
    if case == "gaussian":
        assert_allclose(factor, 1, rtol=1e-10)
    else:
        assert res.scale == 1
    assert_allclose(infl.cooks_distance, expected["cooks"] * factor, rtol=1e-9)
    dfbetas = expected["d_params"] / expected["bse_naive"] * np.sqrt(factor)
    assert_allclose(infl.dfbetas, dfbetas, rtol=1e-9)


@pytest.mark.parametrize("case", ["beta", "nbp1", "nbp2", "zip"])
def test_influence_mle_r(case):
    # The Newton step of R is from the scores of the observations and the
    # observed information: sandwich::estfun for betareg, and the analytical
    # score and Hessian in glmtoolbox (overglm, zeroinf) for the count models.
    # The leverage is betareg::gleverage for beta regression, and for negative
    # binomial from the derivative of the score with respect to the response.
    expected = dict(results_models_r[case])
    cooks = expected.pop("cooks")
    expected = {k: np.array(v) for k, v in expected.items()}
    order = np.arange(len(expected["params"]))
    if case == "beta":
        path = cur_dir.parents[1] / "othermod" / "tests" / "results"
        data = pd.read_csv(path / "foodexpenditure.csv")
        exog = add_constant(data[["income", "persons"]])
        model = BetaModel(
            data["food"] / data["income"], exog, exog_precision=exog[["const", "persons"]]
        )
        res = model.fit(gtol=1e-8, disp=False)
        # rtol: numerical derivative in R and convergence of both estimates;
        # atol: some elements are close to zero
        tols = {"rtol": 1e-5, "atol": 1e-6}
    else:
        data = pd.read_csv(cur_dir / "results" / "influence_counts.csv")
        exog = add_constant(data[["x1", "x2"]])
        kwds = {"method": "newton", "tol": 1e-14, "maxiter": 100, "disp": False}
        if case == "zip":
            # the parameters of the zero-inflation are first in statsmodels
            order = np.array([3, 4, 0, 1, 2])
            exog_infl = exog[["const", "x1"]]
            model = ZeroInflatedPoisson(data["yz"], exog, exog_infl=exog_infl)
            kwds["start_params"] = np.round(expected["params"][order], 2)
        else:
            model = NegativeBinomialP(data["y"], exog, p=int(case[-1]))
        res = model.fit(**kwds)
        tols = {"rtol": 1e-7}

    assert_allclose(res.params, expected["params"][order], rtol=1e-7)
    assert_allclose(res.bse, expected["bse"][order], rtol=1e-7)
    infl = res.get_influence()
    d_params = expected["step"][:, order]
    if case == "zip":
        with pytest.warns(UserWarning, match="hat matrix is not available"):
            assert infl.hat_matrix_diag is None
    else:
        # statsmodels divides the Newton step by 1 - hat
        assert_allclose(infl.hat_matrix_diag, expected["hat"], **tols)
        d_params = d_params / (1 - expected["hat"])[:, None]
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", "hat matrix is not available")
        assert_allclose(infl.d_params, d_params, **tols)
        assert_allclose(infl.dfbetas, d_params / expected["bse"][order], **tols)
        assert_allclose(infl.cooks_distance[0], cooks["value"], **tols)
        assert_allclose(infl.cooks_distance[1], cooks["pvalue"], **tols)


def test_summary_table_wls():
    # The standard error of the predicted mean and the mean confidence
    # interval did not include the weights, and the standard error of the
    # residual was that of the whitened residual.
    # Reference values from R 4.6.2 (stats, base R)
    #   y <- c(2.1, 3.9, 6.2, 7.8, 10.1, 12.2, 13.8, 16.5, 17.2, 21.9, 22.1,
    #          24.6)
    #   x1 <- 1:12
    #   x2 <- c(1, 0, 1, 0, 1, 0, 0, 1, 1, 0, 1, 0)
    #   w <- c(1, 2, 1, 3, 1, 2, 1, 2, 3, 1, 2, 0.5)
    #   fit <- lm(y ~ x1 + x2, weights = w)
    #   predict(fit, se.fit = TRUE, interval = "confidence", level = 0.9)
    #   predict(fit, interval = "prediction", level = 0.9, weights = w)
    #   rstandard(fit); cooks.distance(fit)
    from statsmodels.stats.outliers_influence import summary_table

    endog = np.array(
        [2.1, 3.9, 6.2, 7.8, 10.1, 12.2, 13.8, 16.5, 17.2, 21.9, 22.1, 24.6]
    )
    x2 = [1.0, 0, 1, 0, 1, 0, 0, 1, 1, 0, 1, 0]
    exog = np.column_stack([np.ones(12), np.arange(1.0, 13.0), x2])
    weights = np.array([1, 2, 1, 3, 1, 2, 1, 2, 3, 1, 2, 0.5])

    # fmt: off
    se_fit = [
        0.465745343166072, 0.332529804414471, 0.369938468063901,
        0.274700145095358, 0.294012998401085, 0.264570777316093,
        0.279975882546671, 0.257735483775406, 0.273097550680518,
        0.384750610144212, 0.336350602900112, 0.481176517827725,
    ]
    mean_ci = [
        [0.777213830028789, 3.406739337092569, 5.043158138718793,
         7.603067120384374, 9.272657585978534, 11.711954882363010,
         13.728875328187325, 15.474637597557743, 17.491636937493070,
         19.672290650366989, 21.466006436342187, 23.585850558852059],
        [2.48474145379308, 4.62586870702420, 6.39943611890874,
         8.61017989753806, 10.35057564545467, 12.68193110936510,
         14.75533015044362, 16.41955409458396, 18.49287424155147,
         21.08287328897246, 22.69914371650802, 25.34995235429305],
    ]
    predict_ci = [
        [-0.0767227376233464, 2.8058358997815236, 4.0942751776191848,
         7.1153221674221188, 8.2375121796901372, 11.0441735305639437,
         12.6766218817783081, 14.7995415918069977, 17.0024433103398991,
         18.7390570889108794, 20.8685648384844633, 22.1979521915594553],
        [3.33867802144521, 5.22677214433525, 7.34831908000835,
         9.09792485050032, 11.38572105174306, 13.34971246116416,
         15.80758359685263, 17.09465010033470, 18.98206786870464,
         22.01610685042857, 23.29658531436575, 26.73785072158566],
    ]
    rstandard = [
        0.71193798050955392, -0.25089200780440052, 0.66765456951100188,
        -0.81508146546701121, 0.38383346333181961, 0.00604822054116422,
        -0.58427633250339939, 1.08634523685600204, -2.09951012784152402,
        2.14681021440867470, 0.03781472612222078, 0.12768463488079443,
    ]
    cooks = [
        8.44417733611302e-02, 1.07968666975379e-02, 3.95560549085459e-02,
        1.18083629832069e-01, 7.52043008210690e-03, 3.34103414819509e-06,
        1.55792575290027e-02, 1.00878572080214e-01, 7.69583287031265e-01,
        4.52214156847949e-01, 2.53959953887663e-04, 1.17556349947585e-03,
    ]
    # fmt: on

    res = WLS(endog, exog, weights=weights).fit()
    _, data, colnames = summary_table(res, alpha=0.1)
    assert data.shape == (12, len(colnames))
    rtol = 1e-8
    assert_allclose(data[:, 3], se_fit, rtol=rtol)
    assert_allclose(data[:, 4:6], np.transpose(mean_ci), rtol=rtol)
    assert_allclose(data[:, 6:8], np.transpose(predict_ci), rtol=rtol)
    resid = endog - exog @ res.params
    assert_allclose(data[:, 8], resid, rtol=1e-10)
    # the residual divided by its standard error is the studentized residual
    assert_allclose(data[:, 9], resid / rstandard, rtol=rtol)
    assert_allclose(data[:, 10], rstandard, rtol=rtol)
    assert_allclose(data[:, 11], cooks, rtol=rtol)


@pytest.mark.parametrize("cov_type", ["HC1", "HC3"])
def test_summary_table_robust_cov(cov_type):
    # The standard error of the predicted mean uses cov_params, as the
    # prediction interval does. It used the nonrobust covariance.
    from scipy import stats

    from statsmodels.stats.outliers_influence import summary_table

    rng = np.random.default_rng(47012)
    n = 30
    exog = np.column_stack([np.ones(n), rng.standard_normal((n, 2))])
    endog = exog @ [1.0, 0.5, -0.5] + rng.standard_normal(n) * (1 + exog[:, 1] ** 2)
    res = OLS(endog, exog).fit(cov_type=cov_type)
    _, data, _ = summary_table(res)

    # sandwich covariance from the closed forms
    xtx_inv = np.linalg.inv(exog.T @ exog)
    hat = np.einsum("ij,jk,ik->i", exog, xtx_inv, exog)
    resid = res.resid
    if cov_type == "HC1":
        omega = resid**2 * n / (n - 3)
    else:
        omega = resid**2 / (1 - hat) ** 2
    cov = xtx_inv @ (exog.T * omega) @ exog @ xtx_inv
    se_mean = np.sqrt(np.einsum("ij,jk,ik->i", exog, cov, exog))
    assert_allclose(data[:, 3], se_mean, rtol=1e-10)
    # use_t is False by default for a robust cov_type
    q = stats.norm.isf(0.025)
    fitted = exog @ res.params
    mean_ci = np.column_stack([fitted - q * se_mean, fitted + q * se_mean])
    assert_allclose(data[:, 4:6], mean_ci, rtol=1e-10)
    # prediction interval: the variance of a new observation is added
    predict_se = np.sqrt(se_mean**2 + res.mse_resid)
    predict_ci = np.column_stack([fitted - q * predict_se, fitted + q * predict_se])
    assert_allclose(data[:, 6:8], predict_ci, rtol=1e-10)
    # the residual columns do not depend on cov_type
    assert_allclose(data[:, 9], np.sqrt(res.mse_resid * (1 - hat)), rtol=1e-10)


@pytest.mark.parametrize(
    "cov_type, use_t, df",
    [
        ("nonrobust", None, 27),
        ("nonrobust", False, None),
        ("HC1", None, None),
        ("HC1", True, 27),
        ("cluster", True, 9),
    ],
)
def test_summary_table_use_t(cov_type, use_t, df):
    # The intervals use the t distribution if use_t is True, with
    # n_groups - 1 degrees of freedom for a cluster covariance, and the
    # normal distribution otherwise, as get_prediction does. They always
    # used the t distribution with df_resid degrees of freedom.
    from scipy import stats

    from statsmodels.stats.outliers_influence import summary_table

    rng = np.random.default_rng(29)
    n = 30
    exog = np.column_stack([np.ones(n), rng.standard_normal((n, 2))])
    endog = exog @ [1.0, 0.5, -0.5] + rng.standard_normal(n) * (1 + exog[:, 1] ** 2)
    cov_kwds = None
    if cov_type == "cluster":
        cov_kwds = {"groups": np.repeat(np.arange(10), 3)}
    res = OLS(endog, exog).fit(cov_type=cov_type, cov_kwds=cov_kwds, use_t=use_t)
    _, data, _ = summary_table(res, alpha=0.1)

    q = stats.norm.isf(0.05) if df is None else stats.t.isf(0.05, df)
    fitted = exog @ res.params
    se_mean = np.sqrt(np.einsum("ij,jk,ik->i", exog, res.cov_params(), exog))
    se_obs = np.sqrt(se_mean**2 + res.mse_resid)
    assert_allclose(data[:, 3], se_mean, rtol=1e-10)
    mean_ci = np.column_stack([fitted - q * se_mean, fitted + q * se_mean])
    assert_allclose(data[:, 4:6], mean_ci, rtol=1e-10)
    predict_ci = np.column_stack([fitted - q * se_obs, fitted + q * se_obs])
    assert_allclose(data[:, 6:8], predict_ci, rtol=1e-10)
    # the table has the values of get_prediction
    frame = res.get_prediction().summary_frame(alpha=0.1)
    columns = ["mean_se", "mean_ci_lower", "mean_ci_upper"]
    columns += ["obs_ci_lower", "obs_ci_upper"]
    assert_allclose(data[:, 3:8], frame[columns], rtol=1e-12)


def _wls_leave_one_out(endog, exog, weights):
    # explicit leave-one-observation-out WLS regressions
    n = len(endog)
    params = np.empty(exog.shape)
    mse_resid = np.empty(n)
    det_cov_params = np.empty(n)
    for i in range(n):
        mask = np.arange(n) != i
        with warnings.catch_warnings():
            # dropping an observation can make exog rank deficient
            warnings.simplefilter("ignore", SingularMatrixWarning)
            res_i = WLS(endog[mask], exog[mask], weights=weights[mask]).fit()
            params[i] = res_i.params
            mse_resid[i] = res_i.mse_resid
            det_cov_params[i] = np.linalg.det(res_i.cov_params())
    return params, mse_resid, det_cov_params


@pytest.mark.parametrize(
    "case",
    [
        # exog is rank deficient, so the model fit and each auxiliary
        # regression warn, as for OLS
        pytest.param(
            "rank_deficient",
            marks=pytest.mark.filterwarnings(
                "ignore::statsmodels.tools.sm_exceptions.SingularMatrixWarning"
            ),
        ),
        # OLSInfluence should not warn about the rank deficient auxiliary
        # regression
        pytest.param(
            "leverage_one",
            marks=pytest.mark.filterwarnings(
                "error::statsmodels.tools.sm_exceptions.SingularMatrixWarning"
            ),
        ),
    ],
)
def test_olsinfluence_wls_looo_rank_deficient(case):
    # GH#9067: Weighted regressions without the closed form. If exog is rank
    # deficient, then all observations take the regression loop. If a
    # hat diagonal is one, then only that observation takes the loop.
    rng = np.random.default_rng(90671)
    n = 40
    exog = np.column_stack([np.ones(n), rng.standard_normal((n, 2))])
    exog[:2, 2] *= 10  # a few high leverage observations
    weights = rng.uniform(0.2, 5, n)
    if case == "rank_deficient":
        exog = np.column_stack([exog, exog[:, 1] + exog[:, 2]])
    else:
        # dummy for a single observation, hat diagonal is one, dropping it
        # makes exog rank deficient
        exog = np.column_stack([exog, np.eye(n)[:, 5]])
    k_vars = exog.shape[1]
    endog = exog @ np.linspace(1, -1, k_vars) + rng.standard_normal(n) / np.sqrt(
        weights
    )
    res = WLS(endog, exog, weights=weights).fit()
    infl = OLSInfluence(res)

    sqrt_w = np.sqrt(weights)
    wexog = exog * sqrt_w[:, None]
    hat = np.einsum("ij,ji->i", wexog, np.linalg.pinv(wexog))
    assert_allclose(infl.hat_matrix_diag, hat, rtol=1e-10, atol=1e-12)
    if case == "rank_deficient":
        assert res.model.rank == k_vars - 1
    else:
        assert_allclose(infl.hat_matrix_diag[5], 1, atol=1e-10)

    params, mse_resid, det_cov_params = _wls_leave_one_out(endog, exog, weights)
    assert_allclose(infl.params_not_obsi, params, rtol=1e-10, atol=1e-12)
    assert_allclose(infl.sigma2_not_obsi, mse_resid, rtol=1e-10)
    assert_allclose(infl.dfbeta, res.params - params, rtol=1e-10, atol=1e-12)

    # observation 5 has a hat diagonal of one in the leverage_one case and its
    # residual and 1 - hii are both zero up to rounding
    keep = np.ones(n, dtype=bool)
    if case == "leverage_one":
        keep[5] = False
    wresid = (res.resid * sqrt_w)[keep]
    resid_int = wresid / np.sqrt(res.mse_resid * (1 - hat[keep]))
    # 1 - hii is zero or rounding noise for observation 5, the warning depends
    # on the rounding
    with warns_or_none(RuntimeWarning, match=HII_ONE_WARNING):
        assert_allclose(infl.resid_studentized_internal[keep], resid_int, rtol=1e-10)
    resid_ext = wresid / np.sqrt(mse_resid[keep] * (1 - hat[keep]))
    with warns_or_none(RuntimeWarning, match=HII_ONE_WARNING):
        assert_allclose(infl.resid_studentized_external[keep], resid_ext, rtol=1e-10)
    # PRESS residuals stay on the scale of endog
    resid_press = endog - np.einsum("ij,ij->i", exog, params)
    assert_allclose(infl.resid_press[keep], resid_press[keep], rtol=1e-8)

    if case == "leverage_one":
        # full rank exog, the covariance ratio and Cook's distance are defined
        assert res.model.rank == k_vars
        assert_allclose(
            infl.det_cov_params_not_obsi,
            det_cov_params,
            rtol=1e-10,
            atol=1e-12 * np.abs(det_cov_params).max(),
        )
        cov_ratio = det_cov_params / np.linalg.det(res.cov_params())
        assert_allclose(
            infl.cov_ratio, cov_ratio, rtol=1e-10, atol=1e-12 * cov_ratio.max()
        )
        xtwx = wexog.T @ wexog
        dfbeta = res.params - params
        cooks = np.einsum("ij,jk,ik->i", dfbeta, xtwx, dfbeta)
        cooks /= k_vars * res.mse_resid
        assert_allclose(infl.cooks_distance[0][keep], cooks[keep], rtol=1e-8)


def test_olsinfluence_wls_zero_weights():
    # GH#9067: WLS.df_resid counts observations with weight zero, R drops them
    rng = np.random.default_rng(90672)
    n, k_vars = 30, 3
    exog = np.column_stack([np.ones(n), rng.standard_normal((n, 2))])
    weights = rng.uniform(0.3, 3, n)
    zero = [3, 16]
    weights[zero] = 0
    endog = exog @ [1.0, 0.5, -0.5] + rng.standard_normal(n)
    pos = weights > 0

    res = WLS(endog, exog, weights=weights).fit()
    infl = OLSInfluence(res)
    res_pos = WLS(endog[pos], exog[pos], weights=weights[pos]).fit()
    infl_pos = OLSInfluence(res_pos)

    # df_resid counts the observations with weight zero, not as in R
    assert res.df_resid == n - k_vars
    assert res_pos.df_resid == n - len(zero) - k_vars
    factor = res.df_resid / res_pos.df_resid
    assert factor > 1

    # observations with weight zero have no influence on the fit
    for name in ["hat_matrix_diag", "resid_studentized_internal", "dfbeta"]:
        assert_allclose(getattr(infl, name)[zero], 0, atol=1e-12)
    assert_allclose(infl.resid_studentized_external[zero], 0, atol=1e-12)
    assert_allclose(infl.cooks_distance[0][zero], 0, atol=1e-12)
    assert_allclose(infl.dffits[0][zero], 0, atol=1e-12)
    assert_allclose(infl.dfbetas[zero], 0, atol=1e-12)

    # hat and dfbeta are the same as WLS without the observations
    assert_allclose(infl.hat_matrix_diag[pos], infl_pos.hat_matrix_diag, rtol=1e-10)
    assert_allclose(infl.dfbeta[pos], infl_pos.dfbeta, rtol=1e-10)
    # measures that depend on the residual degrees of freedom differ as in the
    # class docstring, R corresponds to the fit without the observations
    assert_allclose(
        infl.cooks_distance[0][pos], infl_pos.cooks_distance[0] * factor, rtol=1e-10
    )
    assert_allclose(
        infl.resid_studentized_internal[pos],
        infl_pos.resid_studentized_internal * np.sqrt(factor),
        rtol=1e-10,
    )


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_olsinfluence_leverage_one(seed):
    # observation 5 has its own dummy variable, the residual and 1 - hii are
    # rounding error, which depends on the data. R gives NaN.
    rng = np.random.default_rng(seed)
    nobs = 20
    exog = add_constant(rng.standard_normal((nobs, 2)))
    exog = np.column_stack([exog, np.eye(nobs)[:, 5]])
    endog = exog @ [1.0, 0.5, -0.5, 2.0] + rng.standard_normal(nobs)
    keep = np.arange(nobs) != 5

    with warnings.catch_warnings():
        # the regression without observation 5 is rank deficient
        warnings.simplefilter("ignore", SingularMatrixWarning)
        infl = OLSInfluence(OLS(endog, exog).fit())
        measures = {
            "resid_press": infl.resid_press,
            "influence": infl.influence,
            "hat_diag_factor": infl.hat_diag_factor,
            "resid_studentized": infl.resid_studentized,
            "resid_studentized_external": infl.resid_studentized_external,
            "cooks_distance": infl.cooks_distance[0],
            "dffits": infl.dffits[0],
            "dffits_internal": infl.dffits_internal[0],
        }
    for name, value in measures.items():
        assert np.isnan(value[5]), name
        assert np.isfinite(value[keep]).all(), name


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_glminfluence_leverage_one_resid(seed):
    rng = np.random.default_rng(seed)
    nobs = 20
    exog = add_constant(rng.standard_normal((nobs, 2)))
    exog = np.column_stack([exog, np.eye(nobs)[:, 5]])
    endog = rng.poisson(np.exp(exog @ [1.0, 0.3, -0.2, 0.5]))
    res = GLM(endog, exog, family=families.Poisson()).fit()
    resid = res.get_influence().resid_studentized
    assert np.isnan(resid[5])
    assert np.isfinite(resid[np.arange(nobs) != 5]).all()


@pytest.mark.thread_unsafe(reason="Uses matplotlib")
@pytest.mark.matplotlib
@pytest.mark.filterwarnings("ignore::RuntimeWarning")
@pytest.mark.parametrize(
    "model, criterion", [("ols", "cooks"), ("ols", "dffits"), ("glm", "cooks")]
)
def test_influence_plot_leverage_one(model, criterion, close_figures):
    # the size of all points was nan, which left the plot empty
    rng = np.random.default_rng(20270102)
    nobs = 20
    exog = add_constant(rng.standard_normal((nobs, 2)))
    exog = np.column_stack([exog, np.eye(nobs)[:, 5]])
    endog = rng.poisson(np.exp(exog @ [1.0, 0.3, -0.2, 0.5]))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", SingularMatrixWarning)
        if model == "ols":
            infl = OLSInfluence(OLS(endog, exog).fit())
        else:
            res = GLM(endog, exog, family=families.Poisson()).fit()
            infl = res.get_influence()
        fig = infl.plot_influence(criterion=criterion, external=False)
    sizes = fig.axes[0].collections[0].get_sizes()
    assert np.isfinite(sizes[np.arange(nobs) != 5]).all()
    fig.canvas.draw()


def test_hat_matrix_exog_diag_shared_column():
    # The exog of a zero-inflated model with a constant in both parts has a
    # repeated column. The leverage is that of the column space, which has
    # rank 3; pinv's default cutoff kept the zero singular value at this nobs.
    from statsmodels.discrete.count_model import ZeroInflatedPoisson

    rng = np.random.default_rng(0)
    nobs = 1000
    exog = np.column_stack([np.ones(nobs), rng.standard_normal((nobs, 2))])
    mean = np.exp(0.3 + 0.4 * exog[:, 1] - 0.3 * exog[:, 2])
    endog = rng.poisson(mean) * (rng.uniform(size=nobs) > 0.25)
    res = ZeroInflatedPoisson(endog, exog).fit(method="bfgs", maxiter=500, disp=0)
    hat = res.get_influence().hat_matrix_exog_diag
    q = np.linalg.qr(exog)[0]
    assert_allclose(hat, (q**2).sum(1), rtol=1e-10, atol=1e-14)
    assert_allclose(hat.sum(), 3, rtol=1e-12)


@pytest.mark.parametrize(
    "model_class", ["NegativeBinomial", "NegativeBinomialP", "GeneralizedPoisson"]
)
def test_hat_matrix_exog_diag_scalar_extra_param(model_class):
    # The extra parameter of these models has no exog. NegativeBinomial uses
    # the leverage of exog in plot_influence, which has no hat_matrix_diag.
    from statsmodels.discrete import discrete_model

    rng = np.random.default_rng(12267)
    nobs = 100
    exog = np.column_stack([np.ones(nobs), rng.standard_normal(nobs)])
    endog = rng.negative_binomial(2, 2 / (2 + np.exp(0.5 + 0.3 * exog[:, 1])))
    res = getattr(discrete_model, model_class)(endog, exog).fit(disp=0)
    hat = res.get_influence().hat_matrix_exog_diag
    q = np.linalg.qr(exog)[0]
    assert_allclose(hat, (q**2).sum(1), rtol=1e-10)
