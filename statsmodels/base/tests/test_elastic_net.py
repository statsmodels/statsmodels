"""
Tests of the elastic net and lasso fits of statsmodels.base.elastic_net,
through fit_regularized of GLM and OLS.
"""

import re

import numpy as np
from numpy.testing import assert_allclose, assert_equal
import pandas as pd
import pytest

from statsmodels.base.distributed_estimation import DistributedModel
from statsmodels.datasets import randhie
from statsmodels.discrete.conditional_models import ConditionalLogit
from statsmodels.duration.hazard_regression import PHReg
from statsmodels.genmod import families
from statsmodels.genmod.generalized_linear_model import GLM, GLMResultsWrapper
from statsmodels.iolib.summary import Summary
from statsmodels.regression.linear_model import GLS, OLS, WLS
from statsmodels.tools.tools import add_constant

COLUMNS = ["lncoins", "idp", "lpi", "fmde", "physlm", "disea"]


@pytest.fixture(scope="module")
def randhie_data():
    data = randhie.load_pandas()
    exog = add_constant(data.exog[COLUMNS].iloc[:400])
    endog = data.endog.iloc[:400]
    offset = np.log(data.exog["hlthg"].iloc[:400] + 1)
    return endog, exog, offset


def _alpha(penalty):
    # glmnet does not penalize the intercept
    return penalty * np.r_[0.0, np.ones(len(COLUMNS))]


# Coefficients (intercept first) of
#   x <- as.matrix(randhie[1:400, c("lncoins", "idp", "lpi", "fmde",
#                                    "physlm", "disea")])
#   ctl <- list(thresh=1e-20, maxit=1e7)
#   glmnet(x, mdvis, family="poisson", alpha=1, lambda=0.3,
#          standardize=FALSE, control=ctl)
#   glmnet(x, mdvis, family="poisson", alpha=0.5, lambda=0.3,
#          standardize=FALSE, control=ctl)
#   glmnet(x, mdvis, family="poisson", alpha=1, lambda=0.3,
#          standardize=FALSE, control=ctl, offset=log(hlthg + 1))
#   glmnet(x, log(mdvis + 1), family="gaussian", alpha=1, lambda=0.05,
#          standardize=FALSE, control=ctl)
# in R 4.6.2 with glmnet. glmnet minimizes -llf / nobs plus the penalty, as
# fit_regularized does, so that its lambda is the penalty weight alpha.
GLMNET_POISSON_LASSO = [
    1.2981967392372669,
    -0.072527146831753056,
    0.0,
    0.0044918863433839641,
    -0.055793340115686818,
    0.55293716277677341,
    0.011853293291038403,
]
GLMNET_POISSON_ENET = [
    1.2797577484235687,
    -0.044714077020312985,
    -0.33119786556187153,
    0.033646132404921918,
    -0.094161015026400632,
    0.61936851917355729,
    0.011573310835230961,
]
GLMNET_POISSON_OFFSET = [
    1.0350673910955051,
    -0.071747849238468969,
    -0.08860760565010127,
    0.0,
    -0.066871694095381781,
    0.48808466335226214,
    0.0082332269959426909,
]
GLMNET_GAUSSIAN_LASSO = [
    1.0118309452727547,
    0.0,
    0.0,
    -0.021296965493933465,
    -0.010686119633243004,
    0.18880905316099167,
    0.012554617829434839,
]


def _check_glmnet(params, expected):
    expected = np.asarray(expected)
    zero = expected == 0
    # the zeros of the lasso are exact
    assert_equal(np.asarray(params)[zero], 0.0)
    # the two algorithms agree up to their convergence tolerances
    assert_allclose(np.asarray(params)[~zero], expected[~zero], rtol=1e-6)


@pytest.mark.parametrize(
    "method, L1_wt, expected",
    [
        ("elastic_net", 1.0, GLMNET_POISSON_LASSO),
        ("elastic_net", 0.5, GLMNET_POISSON_ENET),
        ("l1_slsqp", 1.0, GLMNET_POISSON_LASSO),
    ],
)
def test_poisson_glmnet(randhie_data, method, L1_wt, expected):
    endog, exog, _ = randhie_data
    mod = GLM(endog, exog, family=families.Poisson())
    if method == "elastic_net":
        res = mod.fit_regularized(alpha=_alpha(0.3), L1_wt=L1_wt, maxiter=1000)
    else:
        # the line search of slsqp evaluates the log-likelihood at large
        # parameters, where exp overflows
        with np.errstate(over="ignore", invalid="ignore"):
            res = mod.fit_regularized(method=method, alpha=_alpha(0.3), acc=1e-14)
    _check_glmnet(res.params, expected)
    assert res.converged
    # parameters keep the names of exog
    assert_equal(list(res.params.index), list(exog.columns))
    # the fitted values are the predicted means at the penalized estimates
    fitted = np.exp(exog.to_numpy() @ np.asarray(res.params))
    assert_allclose(res.fittedvalues, fitted, rtol=1e-12)


@pytest.mark.parametrize("form", ["offset", "exposure"])
def test_poisson_glmnet_offset(randhie_data, form):
    # the exposure is added to the offset as log(exposure)
    endog, exog, offset = randhie_data
    if form == "offset":
        kwds = {"offset": offset}
    else:
        kwds = {"exposure": np.exp(offset)}
    mod = GLM(endog, exog, family=families.Poisson(), **kwds)
    res = mod.fit_regularized(alpha=_alpha(0.3), L1_wt=1.0, maxiter=1000)
    _check_glmnet(res.params, GLMNET_POISSON_OFFSET)


@pytest.mark.parametrize("as_numpy", [True, False])
def test_poisson_offset_and_exposure(randhie_data, as_numpy):
    # The fit does not change the offset of the model, so that repeated fits
    # give the same estimates. The exposure is added to the offset as
    # log(exposure).
    endog, exog, offset = randhie_data
    offset_half = offset / 2
    exposure = np.exp(offset / 2)
    if as_numpy:
        offset_half = offset_half.to_numpy().copy()
        exposure = exposure.to_numpy()
    mod = GLM(
        endog, exog, family=families.Poisson(), offset=offset_half, exposure=exposure
    )
    offset_model = mod.offset.copy()
    for _ in range(2):
        res = mod.fit_regularized(alpha=_alpha(0.3), L1_wt=1.0, maxiter=1000)
        _check_glmnet(res.params, GLMNET_POISSON_OFFSET)
    assert_allclose(mod.offset, offset_model, rtol=1e-15)


def test_ols_glmnet(randhie_data):
    endog, exog, _ = randhie_data
    mod = OLS(np.log(endog + 1), exog)
    res = mod.fit_regularized(alpha=_alpha(0.05), L1_wt=1.0)
    _check_glmnet(res.params, GLMNET_GAUSSIAN_LASSO)


@pytest.mark.parametrize("method", ["elastic_net", "l1_slsqp"])
def test_start_params(randhie_data, method):
    # starting at the solution, as a list
    endog, exog, _ = randhie_data
    mod = GLM(endog, exog, family=families.Poisson())
    if method == "elastic_net":
        expected = GLMNET_POISSON_ENET
        kwds = {"L1_wt": 0.5}
    else:
        expected = GLMNET_POISSON_LASSO
        kwds = {"acc": 1e-14}
    res = mod.fit_regularized(
        method=method, alpha=_alpha(0.3), start_params=list(expected), **kwds
    )
    assert res.converged
    _check_glmnet(res.params, expected)


def test_refit(randhie_data):
    # the refit is the unpenalized fit with the selected columns, the
    # parameters and the covariance of the other columns are zero
    endog, exog, _ = randhie_data
    mod = GLM(endog, exog, family=families.Poisson())
    res = mod.fit_regularized(
        alpha=_alpha(0.3), L1_wt=1.0, refit=True, maxiter=1000
    )
    assert isinstance(res, GLMResultsWrapper)
    selected = np.asarray(GLMNET_POISSON_LASSO) != 0
    res_sub = GLM(endog, exog.loc[:, selected], family=families.Poisson()).fit()
    params = pd.Series(0.0, index=exog.columns)
    params[selected] = res_sub.params
    assert_allclose(res.params, params, rtol=1e-6)
    assert_equal(list(res.params.index), list(exog.columns))
    bse = pd.Series(0.0, index=exog.columns)
    bse[selected] = res_sub.bse
    assert_allclose(res.bse, bse, rtol=1e-5)
    assert_equal(res.df_model, selected.sum())
    assert res.regularized
    assert res.method == "elastic_net"
    # the degrees of freedom of the model are restored after the refit
    assert_equal(mod.df_model, exog.shape[1] - 1)


def test_refit_unwrapped_results():
    # PHReg.fit returns results that are not wrapped
    from statsmodels.duration.hazard_regression import PHReg

    rng = np.random.default_rng(97531)
    exog = rng.standard_normal((200, 3))
    time = rng.exponential(np.exp(-0.5 * exog[:, 0] + 0.3 * exog[:, 2]))
    mod = PHReg(time, exog)
    res = mod.fit_regularized(alpha=0.15, refit=True)
    selected = np.asarray(res.params) != 0
    # some but not all coefficients are selected
    assert 0 < selected.sum() < 3
    res_sub = PHReg(time, exog[:, selected]).fit()
    assert_allclose(res.params[selected], res_sub.params, rtol=1e-6)
    assert_allclose(res.bse[selected], res_sub.bse, rtol=1e-5)


def test_refit_none_selected(randhie_data):
    # a penalty large enough to set every coefficient to zero
    endog, exog, _ = randhie_data
    mod = GLM(np.log(endog + 1), exog)
    res = mod.fit_regularized(alpha=100.0, L1_wt=1.0, refit=True)
    assert_equal(np.asarray(res.params), 0.0)
    assert_equal(np.asarray(res.bse), 0.0)
    assert_equal(res.df_model, 0)


def test_l1_slsqp_invalid(randhie_data):
    endog, exog, _ = randhie_data
    mod = GLM(endog, exog, family=families.Poisson())
    with pytest.raises(ValueError, match="L1_wt must be 1"):
        mod.fit_regularized(method="l1_slsqp", alpha=0.1, L1_wt=0.5)
    with pytest.raises(ValueError, match="alpha must be non-negative"):
        mod.fit_regularized(method="l1_slsqp", alpha=-0.1)


def test_l1_slsqp_start_params_row_deprecated(randhie_data):
    endog, exog, _ = randhie_data
    mod = GLM(endog, exog, family=families.Poisson())
    kwds = {"method": "l1_slsqp", "alpha": _alpha(0.3)}
    start = np.zeros(exog.shape[1])
    expected = mod.fit_regularized(start_params=start, **kwds)
    with pytest.warns(FutureWarning, match=r"shape \(1, k_exog\)"):
        res = mod.fit_regularized(start_params=start[None, :], **kwds)
    assert_allclose(res.params, expected.params, rtol=1e-12)


def test_coord_descent_start_params_row_raises(randhie_data):
    endog, exog, _ = randhie_data
    mod = GLM(endog, exog, family=families.Poisson())
    with pytest.raises(ValueError, match="start_params is required to have ndim 1"):
        mod.fit_regularized(
            alpha=0.1, start_params=np.zeros((1, exog.shape[1]))
        )


def _summary_data():
    rng = np.random.default_rng(3670)
    exog = pd.DataFrame(rng.standard_normal((100, 3)), columns=["x1", "x2", "x3"])
    linpred = exog["x1"] - 0.5 * exog["x2"]
    endog = pd.Series(linpred + rng.standard_normal(100), name="y")
    return endog, exog, linpred


def _fit_ols(endog, exog, linpred):
    return OLS(endog, exog).fit_regularized(alpha=0.2, L1_wt=1)


def _fit_ols_ridge(endog, exog, linpred):
    return OLS(endog, exog).fit_regularized(alpha=0.2, L1_wt=0)


def _fit_wls(endog, exog, linpred):
    return WLS(endog, exog).fit_regularized(alpha=0.2)


def _fit_gls(endog, exog, linpred):
    return GLS(endog, exog).fit_regularized(alpha=0.2)


def _fit_glm(endog, exog, linpred):
    binary = (endog > 0).astype(float)
    model = GLM(binary, exog, family=families.Binomial())
    return model.fit_regularized(alpha=0.1)


def _fit_glm_ridge(endog, exog, linpred):
    binary = (endog > 0).astype(float)
    model = GLM(binary, exog, family=families.Binomial())
    return model.fit_regularized(alpha=0.1, L1_wt=0)


def _fit_phreg(endog, exog, linpred):
    rng = np.random.default_rng(7937)
    time = pd.Series(rng.exponential(np.exp(-linpred)), name="time")
    return PHReg(time, exog).fit_regularized(alpha=0.1)


def _fit_conditional_logit(endog, exog, linpred):
    binary = (endog > 0).astype(int)
    model = ConditionalLogit(binary, exog, groups=np.repeat(np.arange(20), 5))
    return model.fit_regularized(alpha=0.05)


@pytest.mark.parametrize(
    "fit, has_converged",
    [
        (_fit_ols, True),
        (_fit_ols_ridge, False),
        (_fit_wls, True),
        (_fit_gls, True),
        (_fit_glm, True),
        (_fit_glm_ridge, False),
        (_fit_phreg, True),
        (_fit_conditional_logit, True),
    ],
)
def test_regularized_summary(fit, has_converged):
    endog, exog, linpred = _summary_data()
    res = fit(endog, exog, linpred)
    smry = res.summary()

    assert isinstance(smry, Summary)
    top, params = smry.tables
    text = top.as_text()
    model = type(res.model).__name__
    assert f"{model} Regularized Results" in text
    assert re.search(rf"No\. Observations:\s+{res.model.nobs:g}\b", text)
    assert ("Converged:" in text) is has_converged
    nonzero = np.count_nonzero(res.params)
    assert re.search(rf"No\. Nonzero Coef\.:\s+{nonzero}\b", text)

    # only the names and the coefficients
    assert [cell.data for cell in params[0]] == ["", "coef"]
    assert [row[0].data for row in params[1:]] == ["x1", "x2", "x3"]
    values = [float(row[1].data) for row in params[1:]]
    # atol: the table has 4 decimals
    assert_allclose(values, res.params, atol=5e-5)
    assert "Standard errors, tests and" in smry.as_text()
    assert "std err" not in smry.as_text()


def test_regularized_summary_zeros_and_names():
    endog, exog, _ = _summary_data()
    res = OLS(endog, exog).fit_regularized(alpha=0.2)
    assert res.params["x3"] == 0
    smry = res.summary(yname="response", xname=["a", "b", "c"], title="My fit")

    top, params = smry.tables
    assert "My fit" in top.as_text()
    assert re.search(r"Dep\. Variable:\s+response\b", top.as_text())
    assert re.search(r"No\. Nonzero Coef\.:\s+2\b", top.as_text())
    assert re.search(r"Converged:\s+True\b", top.as_text())
    assert [row[0].data for row in params[1:]] == ["a", "b", "c"]

    with pytest.raises(ValueError, match="one name for each parameter"):
        res.summary(xname=["a", "b"])


def test_regularized_summary_distributed():
    # distributed estimation has a placeholder model without data
    endog, exog, _ = _summary_data()
    partitions = zip(
        np.split(endog.to_numpy(), 2), np.split(exog.to_numpy(), 2), strict=True
    )
    res = DistributedModel(2).fit(partitions, fit_kwds={"alpha": 0.1})
    top, params = res.summary().tables

    assert "No. Observations" not in top.as_text()
    assert [row[0].data for row in params[1:]] == ["var_0", "var_1", "var_2"]


def test_regularized_summary_sqrt_lasso():
    pytest.importorskip("cvxopt")
    endog, exog, _ = _summary_data()
    res = OLS(endog, exog).fit_regularized(method="sqrt_lasso", alpha=5.0)
    top = res.summary().tables[0].as_text()

    assert "Converged:" not in top
    assert "No. Nonzero Coef.:" in top
