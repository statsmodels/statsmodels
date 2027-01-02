"""
Created on Thu Aug  3 21:08:49 2017

Author: Josef Perktold
"""

from pathlib import Path

import numpy as np
from numpy.testing import assert_allclose
import pandas as pd
import pytest
from scipy import stats

# load data into module namespace
from statsmodels.datasets.cpunish import load
from statsmodels.discrete import discrete_margins
from statsmodels.discrete.count_model import ZeroInflatedPoisson
from statsmodels.discrete.discrete_model import (
    Logit,
    MNLogit,
    NegativeBinomial,
    NegativeBinomialP,
    Poisson,
    Probit,
)
import statsmodels.discrete.tests.results.results_count_margins as res_stata
import statsmodels.formula.api as smf
from statsmodels.genmod import families
from statsmodels.genmod.generalized_estimating_equations import GEE
from statsmodels.genmod.generalized_linear_model import GLM
import statsmodels.genmod.tests.results as genmod_results
from statsmodels.tools import numdiff
from statsmodels.tools.tools import add_constant

from .results.results_r import load_results_r
from .test_discrete import _fit_r

cpunish_data = load()
cpunish_data.exog = np.asarray(cpunish_data.exog)
cpunish_data.endog = np.asarray(cpunish_data.endog)
cpunish_data.exog[:, 3] = np.log(cpunish_data.exog[:, 3])
exog = add_constant(cpunish_data.exog, prepend=False)
endog = cpunish_data.endog - 1  # avoid zero-truncation
exog /= np.round(exog.max(0), 3)


class CheckMarginMixin:
    rtol_fac = 1

    def test_margins_table(self):
        res1 = self.res1
        sl = self.res1_slice
        rf = self.rtol_fac
        assert_allclose(self.margeff.margeff, self.res1.params[sl], rtol=1e-5 * rf)
        assert_allclose(self.margeff.margeff_se, self.res1.bse[sl], rtol=1e-6 * rf)
        assert_allclose(self.margeff.pvalues, self.res1.pvalues[sl], rtol=5e-6 * rf)
        assert_allclose(self.margeff.conf_int(), res1.margins_table[sl, 4:6],
                        rtol=1e-6 * rf)


class TestPoissonMargin(CheckMarginMixin):

    @classmethod
    def setup_class(cls):
        # here we do not need to check convergence from default start_params
        start_params = [14.1709, 0.7085, -3.4548, -0.539, 3.2368,  -7.9299,
                        -5.0529]
        mod_poi = Poisson(endog, exog)
        res_poi = mod_poi.fit(start_params=start_params)
        # res_poi = mod_poi.fit(maxiter=100)
        marge_poi = res_poi.get_margeff()
        cls.res = res_poi
        cls.margeff = marge_poi

        cls.rtol_fac = 1
        cls.res1_slice = slice(None, None, None)
        cls.res1 = res_stata.results_poisson_margins_cont


class TestPoissonMarginDummy(CheckMarginMixin):

    @classmethod
    def setup_class(cls):
        # here we do not need to check convergence from default start_params
        start_params = [14.1709, 0.7085, -3.4548, -0.539, 3.2368,  -7.9299,
                        -5.0529]
        mod_poi = Poisson(endog, exog)
        res_poi = mod_poi.fit(start_params=start_params)
        marge_poi = res_poi.get_margeff(dummy=True)
        cls.res = res_poi
        cls.margeff = marge_poi

        cls.res1_slice = [0, 1, 2, 3, 5, 6]
        cls.res1 = res_stata.results_poisson_margins_dummy


class TestNegBinMargin(CheckMarginMixin):

    @classmethod
    def setup_class(cls):
        # here we do not need to check convergence from default start_params
        start_params = [13.1996, 0.8582, -2.8005, -1.5031, 2.3849, -8.5552,
                        -2.88, 1.14]
        mod = NegativeBinomial(endog, exog)
        res = mod.fit(start_params=start_params, method="nm", maxiter=2000)
        marge = res.get_margeff()
        cls.res = res
        cls.margeff = marge

        cls.res1_slice = slice(None, None, None)
        cls.res1 = res_stata.results_negbin_margins_cont
        cls.rtol_fac = 5e1
        # negbin has lower agreement with Stata in this case


class TestNegBinMarginDummy(CheckMarginMixin):

    @classmethod
    def setup_class(cls):
        # here we do not need to check convergence from default start_params
        start_params = [13.1996, 0.8582, -2.8005, -1.5031, 2.3849, -8.5552,
                        -2.88, 1.14]
        mod = NegativeBinomial(endog, exog)
        res = mod.fit(start_params=start_params, method="nm", maxiter=2000)
        marge = res.get_margeff(dummy=True)
        cls.res = res
        cls.margeff = marge

        cls.res1_slice = cls.res1_slice = [0, 1, 2, 3, 5, 6]
        cls.res1 = res_stata.results_negbin_margins_dummy
        cls.rtol_fac = 5e1


class TestNegBinPMargin(CheckMarginMixin):
    # this is the same as the nb2 version above for NB-P, p=2

    @classmethod
    def setup_class(cls):
        # here we do not need to check convergence from default start_params
        start_params = [13.1996, 0.8582, -2.8005, -1.5031, 2.3849, -8.5552,
                        -2.88, 1.14]
        mod = NegativeBinomialP(endog, exog)   # checks also that default p=2
        res = mod.fit(start_params=start_params, method="nm", maxiter=2000)
        marge = res.get_margeff()
        cls.res = res
        cls.margeff = marge

        cls.res1_slice = slice(None, None, None)
        cls.res1 = res_stata.results_negbin_margins_cont
        cls.rtol_fac = 5e1
        # negbin has lower agreement with Stata in this case


def _logit_for_atexog():
    rng = np.random.default_rng(20261213)
    nobs = 400
    exog = add_constant(rng.standard_normal((nobs, 2)))
    prob = 1 / (1 + np.exp(-(exog @ [0.2, 0.9, -0.6])))
    return Logit(rng.binomial(1, prob), exog).fit(disp=0)


def _logit_margeff_at_point(res, point):
    # closed form marginal effects and delta method standard errors of a
    # logit model at a single point: p (1 - p) b_k and its derivative
    params = np.asarray(res.params)
    point = np.asarray(point, dtype=float)
    prob = 1 / (1 + np.exp(-point @ params))
    dens = prob * (1 - prob)
    effects = dens * params
    jac = dens * (1 - 2 * prob) * np.outer(params, point) + dens * np.eye(3)
    cov = jac @ np.asarray(res.cov_params()) @ jac.T
    return effects[1:], np.sqrt(np.diag(cov))[1:]


@pytest.mark.parametrize("at", ["overall", "mean", "median"])
@pytest.mark.parametrize(
    "make_atexog",
    [
        list,
        tuple,
        lambda point: [list(point)],
        np.array,
        lambda point: np.array([point]),
        pd.Series,
        lambda point: pd.DataFrame([point]),
    ],
    ids=["list", "tuple", "list2d", "array1d", "array2d", "series", "dataframe"],
)
def test_get_margeff_atexog_array_like(make_atexog, at):
    # one observation in atexog: the marginal effects at this point
    res = _logit_for_atexog()
    point = [1.0, 0.5, -1.0]
    marge = res.get_margeff(at=at, atexog=make_atexog(point))
    effects, se = _logit_margeff_at_point(res, point)
    assert_allclose(marge.margeff, effects, rtol=1e-10)
    assert_allclose(marge.margeff_se, se, rtol=1e-6)


def test_get_margeff_atexog_array_like_observations():
    # several observations in atexog, lists and frames are like arrays
    res = _logit_for_atexog()
    points = np.array([[1.0, 0.5, -1.0], [1.0, -0.3, 0.8], [1.0, 1.2, 0.1]])
    expected = res.get_margeff(atexog=points)
    individual = [_logit_margeff_at_point(res, point)[0] for point in points]
    assert_allclose(expected.margeff, np.mean(individual, axis=0), rtol=1e-10)
    for atexog in [points.tolist(), pd.DataFrame(points)]:
        marge = res.get_margeff(atexog=atexog)
        assert_allclose(marge.margeff, expected.margeff, rtol=1e-12)
        assert_allclose(marge.margeff_se, expected.margeff_se, rtol=1e-12)


@pytest.mark.parametrize("atexog", [[1.0, 0.5], np.ones((4, 2)), pd.DataFrame([[1, 2]])])
def test_get_margeff_atexog_wrong_number_of_variables(atexog):
    res = _logit_for_atexog()
    with pytest.raises(ValueError, match="atexog"):
        res.get_margeff(atexog=atexog)


def test_get_margeff_zero_atexog_dict():
    # the variables in atexog are not zero with at="zero"
    res = _logit_for_atexog()
    marge = res.get_margeff(at="zero", atexog={1: 0.5})
    effects, se = _logit_margeff_at_point(res, [1.0, 0.5, 0.0])
    assert_allclose(marge.margeff, effects, rtol=1e-10)
    assert_allclose(marge.margeff_se, se, rtol=1e-6)
    marge = res.get_margeff(at="zero", atexog={1: 0.5, 2: -2.0})
    effects, se = _logit_margeff_at_point(res, [1.0, 0.5, -2.0])
    assert_allclose(marge.margeff, effects, rtol=1e-10)
    assert_allclose(marge.margeff_se, se, rtol=1e-6)


def test_discrete_margins_summary_single_equation():
    rs = np.random.RandomState(20260822)
    n = 200
    x = rs.standard_normal(n)
    exog = add_constant(np.column_stack([x, rs.standard_normal(n)]))
    endog = rs.poisson(np.exp(exog @ [0.2, 0.3, -0.1]))

    res = Poisson(endog, exog).fit(disp=0)
    marge = res.get_margeff()
    text = str(marge.summary())

    assert "Poisson Marginal Effects" in text
    assert res.model.endog_names in text
    for val, se in zip(marge.margeff, marge.margeff_se, strict=True):
        assert f"{val:.4f}" in text
        assert f"{se:.3f}" in text


def test_margins_placeholders_deprecated():
    # Margins and margeff are sketches that are not used by any model
    with pytest.warns(FutureWarning, match="Margins is a sketch"):
        # the sketch calls its own get_margeff and cannot be created
        with pytest.raises(RecursionError):
            discrete_margins.Margins(None, None, None)

    class SubMargins(discrete_margins.Margins):
        def get_margeff(self, *args, **kwargs):
            self._reset()
            self.margeff = args

    with pytest.warns(FutureWarning, match="Margins is a sketch"):
        marg = SubMargins(None, None, None, margeff_args=(1, 2))
    assert marg.margeff == ((1, 2),)
    with pytest.raises(NotImplementedError):
        _ = marg.tvalues
    with pytest.raises(NotImplementedError):
        marg.summary_frame()

    with pytest.warns(FutureWarning, match="margeff is a placeholder"):
        with pytest.raises(NotImplementedError):
            discrete_margins.margeff()


def test_discrete_margins_summary_multi_equation():
    rs = np.random.RandomState(20260823)
    n = 300
    x = rs.standard_normal((n, 2))
    exog = add_constant(x)
    lin0 = exog @ [0.0, 0.0, 0.0]
    lin1 = exog @ [0.5, 0.8, -0.4]
    lin2 = exog @ [-0.3, -0.2, 0.6]
    p = np.exp(np.column_stack([lin0, lin1, lin2]))
    p /= p.sum(1, keepdims=True)
    endog = np.array([rs.choice(3, p=row) for row in p])

    res = MNLogit(endog, exog).fit(disp=0)
    marge = res.get_margeff()
    text = str(marge.summary())

    assert "MNLogit Marginal Effects" in text
    # one sub-table per outcome category
    assert marge.margeff.shape[1] == 3
    for eq in range(marge.margeff.shape[1]):
        for val in marge.margeff[:, eq]:
            assert f"{val:.4f}" in text


def _predict_2d(model, params, x):
    # predicted mean as (nobs, J), J is 1 except for MNLogit
    return np.asarray(model.predict(params, x)).reshape(len(x), -1)


def _numdiff_margeff(model, params, rows, method, dummy_cols, count_cols):
    # Marginal effects at each row from differences of ``predict``: central
    # differences with respect to exog for continuous variables, the
    # difference between 1 and 0 for dummies and the average of the changes
    # by +1 and by -1 for counts. The elasticities follow the definitions in
    # the ``get_margeff`` docstring. Returns an array (nrows, k_exog, J).
    base = _predict_2d(model, params, rows)
    out = np.empty((rows.shape[0], rows.shape[1], base.shape[1]))
    for col in range(rows.shape[1]):
        up = rows.copy()
        down = rows.copy()
        discrete = col in dummy_cols or col in count_cols
        if col in dummy_cols:
            up[:, col], down[:, col] = 1, 0
            denom = 1.0
        elif col in count_cols:
            up[:, col] += 1
            down[:, col] -= 1
            denom = 2.0
        else:
            step = 1e-5 * np.maximum(1, np.abs(rows[:, col]))
            up[:, col] += step
            down[:, col] -= step
            denom = 2 * step[:, None]
        p_up = _predict_2d(model, params, up)
        p_down = _predict_2d(model, params, down)
        if discrete and "ey" in method:
            eff = (np.log(p_up) - np.log(p_down)) / denom
        else:
            eff = (p_up - p_down) / denom
            if "ey" in method:
                eff = eff / base
            if "ex" in method:
                eff = eff * rows[:, [col]]
        out[:, col, :] = eff
    return out


def _numdiff_margeff_func(res, at, method, dummy, count, atexog=None):
    # Function of the flattened parameters that returns the marginal effects
    # of the non-constant exog columns, (k_effects, J), or (nobs, k_effects, J)
    # for at="all". Columns of the exog of the fixture: const, 2 continuous,
    # dummy, count. A dict in atexog sets columns of the evaluation points to
    # a value, an array in atexog replaces exog.
    model = res.model
    exog = model.exog
    nonconst = exog.var(0) != 0
    dummy_cols = [3] if dummy else []
    count_cols = [4] if count else []
    points = exog if not isinstance(atexog, np.ndarray) else atexog
    if at in ("overall", "all"):
        rows = points
    elif at == "mean":
        rows = points.mean(0)[None, :]
    elif at == "median":
        rows = np.median(points, axis=0)[None, :]
    else:
        rows = np.zeros((1, exog.shape[1]))
        rows[0, ~nonconst] = 1
    if isinstance(atexog, dict):
        rows = rows.copy()
        for col, value in atexog.items():
            rows[:, col] = value
    shape = np.shape(res.params)

    def func(flat_params):
        params = flat_params.reshape(shape, order="F")
        eff = _numdiff_margeff(model, params, rows, method, dummy_cols, count_cols)
        eff = eff[:, nonconst, :]
        return eff if at == "all" else eff.mean(0)

    return func


def _numdiff_margeff_cov(res, func):
    # delta method with the Jacobian from central differences of the
    # marginal effects with respect to the parameters
    flat = np.asarray(res.params).ravel(order="F")

    def func_flat(params):
        return func(params).ravel(order="F")

    jac = np.empty((func_flat(flat).size, flat.size))
    for j in range(flat.size):
        step = np.zeros(flat.size)
        step[j] = 1e-4 * max(1, abs(flat[j]))
        jac[:, j] = (func_flat(flat + step) - func_flat(flat - step)) / (
            2 * step[j]
        )
    return jac @ np.asarray(res.cov_params()) @ jac.T


def _assert_margeff_numdiff(res, marge, func, single_equation, at):
    flat = np.asarray(res.params).ravel(order="F")
    expected = func(flat)
    if single_equation:
        # a single equation, (k_effects, 1) and (nobs, k_effects, 1)
        expected = expected[..., 0]
    assert marge.margeff.shape == expected.shape
    assert_allclose(marge.margeff, expected, rtol=1e-7)
    if at == "all":
        return
    cov = _numdiff_margeff_cov(res, func)
    se = np.sqrt(np.diag(cov))
    # the Jacobian is a numerical derivative of a numerical derivative
    assert_allclose(
        marge.margeff_se, se.reshape(marge.margeff_se.shape, order="F"), rtol=1e-5
    )
    # atol: off-diagonal elements can be close to zero, the numerical error
    # is relative to the largest element
    assert_allclose(
        marge.margeff_cov, cov, rtol=1e-4, atol=1e-5 * np.max(np.abs(cov))
    )


def _margeff_options_grid(ats):
    # dummy and count effects are not defined for the elasticities that
    # multiply with exog, nor at the median or at zero
    options = []
    for at in ats:
        for method in ["dydx", "eyex", "dyex", "eydx"]:
            for dummy in [False, True]:
                for count in [False, True]:
                    if (dummy or count) and (
                        method in ("eyex", "dyex") or at in ("median", "zero")
                    ):
                        continue
                    options.append((at, method, dummy, count))
    return options


_margeff_models = ["logit", "probit", "poisson", "negbin", "mnlogit"]


@pytest.mark.parametrize("model", _margeff_models)
@pytest.mark.parametrize(
    "at, method, dummy, count",
    _margeff_options_grid(["overall", "mean", "median", "zero", "all"]),
)
def test_margeff_numerical_derivative(
    overall_margins_results, model, at, method, dummy, count
):
    # Marginal effects and their standard errors against finite differences
    # of predict, for all options of get_margeff. The effects of a single
    # row are exact up to the finite differences with respect to exog.
    res = overall_margins_results[model]
    marge = res.get_margeff(at=at, method=method, dummy=dummy, count=count)
    func = _numdiff_margeff_func(res, at, method, dummy, count)
    _assert_margeff_numdiff(res, marge, func, model != "mnlogit", at)


def _closed_form_margeff(kind, params, rows, method):
    # Marginal effect of x_k, g(z) * b_k with z = x'b, where g is the density
    # (the derivative of the mean function) and g / F for the elasticities
    # in y, and its Jacobian with respect to the parameters, both at each
    # row. Mean functions: logistic, normal cdf and exp. Returns effects
    # (nrows, k_exog) and the Jacobian (nrows, k_exog, k_exog).
    k_exog = rows.shape[1]
    beta = params[:k_exog]
    z = rows @ beta
    if kind == "logit":
        cdf = 1 / (1 + np.exp(-z))
        pdf = cdf * (1 - cdf)
        dpdf = pdf * (1 - 2 * cdf)
    elif kind == "probit":
        cdf = stats.norm.cdf(z)
        pdf = stats.norm.pdf(z)
        dpdf = -z * pdf
    else:
        cdf = pdf = dpdf = np.exp(z)
    if "ey" in method:
        g = pdf / cdf
        dg = (dpdf * cdf - pdf**2) / cdf**2
    else:
        g, dg = pdf, dpdf
    effects = g[:, None] * beta[None, :]
    jac = dg[:, None, None] * beta[None, :, None] * rows[:, None, :]
    jac = jac + g[:, None, None] * np.eye(k_exog)[None, :, :]
    if "ex" in method:
        effects = effects * rows
        jac = jac * rows[:, :, None]
    return effects, jac


@pytest.mark.parametrize("model", ["logit", "probit", "poisson", "negbin"])
@pytest.mark.parametrize("at", ["overall", "mean", "median", "zero"])
@pytest.mark.parametrize("method", ["dydx", "eyex", "dyex", "eydx"])
def test_margeff_closed_form(overall_margins_results, model, at, method):
    # marginal effects and the delta method standard errors of the single
    # index models against the closed form expressions
    res = overall_margins_results[model]
    exog = res.model.exog
    nonconst = exog.var(0) != 0
    if at == "overall":
        rows = exog
    elif at == "mean":
        rows = exog.mean(0)[None, :]
    elif at == "median":
        rows = np.median(exog, axis=0)[None, :]
    else:
        rows = np.zeros((1, exog.shape[1]))
        rows[0, ~nonconst] = 1
    params = np.asarray(res.params)
    kind = {"negbin": "poisson"}.get(model, model)
    effects, jac = _closed_form_margeff(kind, params, rows, method)
    effects = effects.mean(0)[nonconst]
    jac = jac.mean(0)[nonconst]
    # the dispersion parameter of the negative binomial does not enter
    jac = np.column_stack([jac, np.zeros((jac.shape[0], params.size - jac.shape[1]))])
    cov = jac @ np.asarray(res.cov_params()) @ jac.T

    marge = res.get_margeff(at=at, method=method)
    assert_allclose(marge.margeff, effects, rtol=1e-10)
    assert_allclose(marge.margeff_se, np.sqrt(np.diag(cov)), rtol=1e-8)
    # atol: elements can cancel to zero, scale by the largest element
    assert_allclose(marge.margeff_cov, cov, rtol=1e-8, atol=1e-14 * np.max(np.abs(cov)))


@pytest.mark.parametrize("at", ["overall", "mean"])
def test_margeff_poisson_semi_elasticity_is_params(overall_margins_results, at):
    # the log of the Poisson mean is linear, so that d(ln y)/dx is the
    # coefficient everywhere and its standard error is the one of the
    # coefficient
    res = overall_margins_results["poisson"]
    marge = res.get_margeff(at=at, method="eydx")
    assert_allclose(marge.margeff, res.params[1:], rtol=1e-10)
    assert_allclose(marge.margeff_se, res.bse[1:], rtol=1e-10)


@pytest.mark.parametrize("model", _margeff_models)
@pytest.mark.parametrize(
    "method, dummy, count",
    [
        ("dydx", False, False),
        ("eyex", False, False),
        ("dyex", False, False),
        ("eydx", True, False),
        ("dydx", True, True),
    ],
)
def test_margeff_overall_is_mean_of_all(
    overall_margins_results, model, method, dummy, count
):
    # at="overall" is the average of the effects at each observation, which
    # are returned by at="all" with the observations in the first dimension
    res = overall_margins_results[model]
    overall = res.get_margeff(at="overall", method=method, dummy=dummy, count=count)
    all_obs = res.get_margeff(at="all", method=method, dummy=dummy, count=count)
    assert all_obs.margeff.shape == (res.model.exog.shape[0],) + overall.margeff.shape
    assert_allclose(all_obs.margeff.mean(0), overall.margeff, rtol=1e-12)


@pytest.mark.parametrize("model", _margeff_models)
@pytest.mark.parametrize("at", ["overall", "mean"])
def test_margeff_dummy_count_from_predict(overall_margins_results, model, at):
    # the effect of a dummy is the difference of the predictions at 1 and 0
    # and the effect of a count is the average of the changes in the
    # prediction for +1 and -1
    res = overall_margins_results[model]
    exog = res.model.exog
    rows = exog if at == "overall" else exog.mean(0)[None, :]

    def predict(col, value):
        x = rows.copy()
        x[:, col] = value if col == 3 else x[:, col] + value
        return np.asarray(res.predict(x)).reshape(len(x), -1).mean(0)

    dummy_effect = predict(3, 1) - predict(3, 0)
    count_effect = (predict(4, 1) - predict(4, -1)) / 2

    marge = res.get_margeff(at=at, dummy=True, count=True)
    # effects of x1, x2, the dummy and the count, without the constant
    assert_allclose(marge.margeff[2], dummy_effect, rtol=1e-10)
    assert_allclose(marge.margeff[3], count_effect, rtol=1e-10)
    marge = res.get_margeff(at=at, dummy=True)
    assert_allclose(marge.margeff[2], dummy_effect, rtol=1e-10)
    marge = res.get_margeff(at=at, count=True)
    assert_allclose(marge.margeff[3], count_effect, rtol=1e-10)


@pytest.mark.parametrize("model", ["logit", "poisson", "mnlogit"])
@pytest.mark.parametrize("at", ["overall", "mean", "median"])
def test_margeff_atexog_dict(overall_margins_results, model, at):
    # the variables in atexog are set to the given value and the other
    # variables are at ``at``
    res = overall_margins_results[model]
    atexog = {1: 4.0, 2: -1.0}
    marge = res.get_margeff(at=at, atexog=atexog)
    func = _numdiff_margeff_func(res, at, "dydx", False, False, atexog=atexog)
    _assert_margeff_numdiff(res, marge, func, model != "mnlogit", at)
    # without the replacement the effects are different
    other = res.get_margeff(at=at)
    assert not np.allclose(marge.margeff, other.margeff, rtol=1e-3)


@pytest.mark.parametrize("model", ["logit", "poisson", "mnlogit"])
def test_margeff_atexog_dict_vector(overall_margins_results, model):
    # a vector in atexog gives the value of the variable for each observation
    res = overall_margins_results[model]
    exog = res.model.exog
    values = np.linspace(0.6, 1.9, exog.shape[0])
    marge = res.get_margeff(atexog={2: values})
    expected = exog.copy()
    expected[:, 2] = values
    # the effects at observations with exog changed is the same as the effects
    # at the array of exog with the changed variable
    marge_array = res.get_margeff(atexog=expected)
    assert_allclose(marge.margeff, marge_array.margeff, rtol=1e-12)
    assert_allclose(marge.margeff_se, marge_array.margeff_se, rtol=1e-12)


@pytest.mark.parametrize("model", ["logit", "poisson", "mnlogit"])
@pytest.mark.parametrize("at", ["overall", "mean", "median"])
def test_margeff_atexog_array(overall_margins_results, model, at):
    # a 2-dim array in atexog replaces exog, the effects are computed at its
    # rows and ``at`` is applied to the rows
    res = overall_margins_results[model]
    exog = res.model.exog
    atexog = exog[:7].copy()
    atexog[:, 1] = np.linspace(0.5, 2, 7)
    marge = res.get_margeff(at=at, atexog=atexog)
    func = _numdiff_margeff_func(res, at, "dydx", False, False, atexog=atexog)
    _assert_margeff_numdiff(res, marge, func, model != "mnlogit", at)


def test_margeff_atexog_array_wrong_shape(overall_margins_results):
    res = overall_margins_results["logit"]
    atexog = res.model.exog[:5, :3]
    with pytest.raises(ValueError, match="atexog"):
        res.get_margeff(atexog=atexog)


@pytest.mark.parametrize(
    "kwds, match",
    [
        ({"at": "average"}, "at must be one of: 'overall', 'mean'"),
        ({"method": "elasticity"}, "method must be one of: 'dydx', 'eyex'"),
        ({"at": "median", "dummy": True}, "median not allowed"),
        ({"at": "zero", "count": True}, "zero not allowed"),
        ({"method": "eyex", "dummy": True}, "eyex not allowed"),
        ({"method": "dyex", "count": True}, "dyex not allowed"),
    ],
)
@pytest.mark.parametrize("model", ["logit", "gee_poisson"])
def test_margeff_invalid_options(overall_margins_results, model, kwds, match):
    res = overall_margins_results[model]
    with pytest.raises(ValueError, match=match):
        res.get_margeff(**kwds)


@pytest.mark.parametrize("kwds", [{"at": None}, {"at": 1}, {"method": b"dydx"}])
@pytest.mark.parametrize("model", ["logit", "gee_poisson"])
def test_margeff_options_not_str_raise(overall_margins_results, model, kwds):
    # an option that is not a string raised an AttributeError
    res = overall_margins_results[model]
    name = next(iter(kwds))
    with pytest.raises(TypeError, match=f"{name} must be a string"):
        res.get_margeff(**kwds)


@pytest.mark.parametrize("model", ["poisson", "gee_poisson"])
def test_margeff_options_case_insensitive(overall_margins_results, model):
    res = overall_margins_results[model]
    marge = res.get_margeff(at="Median", method="EYDX")
    expected = res.get_margeff(at="median", method="eydx")
    assert_allclose(marge.margeff, expected.margeff, rtol=1e-12)
    assert_allclose(marge.margeff_se, expected.margeff_se, rtol=1e-12)
    text = str(marge.summary())
    assert "median" in text
    assert "eydx" in text


@pytest.mark.parametrize("model", ["logit", "mnlogit"])
@pytest.mark.parametrize("at", ["overall", "mean"])
def test_margeff_dummy_count_absent(overall_margins_results, model, at):
    # without dummy or count variables in exog, dummy=True and count=True
    # are the same as the default
    res = overall_margins_results[model]
    endog = res.model.endog
    exog = res.model.exog[:, :3]
    res = type(res.model)(endog, exog).fit(disp=0)
    expected = res.get_margeff(at=at)
    for kwds in [{"dummy": True}, {"count": True}, {"dummy": True, "count": True}]:
        marge = res.get_margeff(at=at, **kwds)
        assert_allclose(marge.margeff, expected.margeff, rtol=1e-12)
        assert_allclose(marge.margeff_se, expected.margeff_se, rtol=1e-12)


@pytest.mark.parametrize("model", ["logit", "poisson", "mnlogit"])
@pytest.mark.parametrize("at", ["overall", "mean", "zero"])
def test_margeff_no_constant(overall_margins_results, model, at):
    # all variables have an effect if exog has no constant
    res = overall_margins_results[model]
    endog = res.model.endog
    exog = res.model.exog[:, 1:]
    res = type(res.model)(endog, exog).fit(disp=0)
    marge = res.get_margeff(at=at)
    func = _numdiff_margeff_func(res, at, "dydx", False, False)
    _assert_margeff_numdiff(res, marge, func, model != "mnlogit", at)
    assert marge.margeff.shape[0] == 4
    frame = marge.summary_frame()
    assert list(frame.index.get_level_values(-1)[:4]) == ["x1", "x2", "x3", "x4"]
    text = str(marge.summary())
    for name in ["x1", "x2", "x3", "x4"]:
        assert name in text


@pytest.mark.parametrize("model", ["logit", "poisson", "negbin", "mnlogit"])
@pytest.mark.parametrize("alpha", [0.05, 0.2])
def test_margeff_inference(overall_margins_results, model, alpha):
    # z-statistics, p-values and confidence intervals use the normal
    # distribution, and summary_frame holds the same numbers
    res = overall_margins_results[model]
    marge = res.get_margeff(at="mean", dummy=True)
    margeff, se = marge.margeff, marge.margeff_se
    z = margeff / se
    assert_allclose(marge.tvalues, z, rtol=1e-12)
    assert_allclose(marge.pvalues, 2 * stats.norm.sf(np.abs(z)), rtol=1e-12)
    crit = stats.norm.ppf(1 - alpha / 2)
    ci = marge.conf_int(alpha=alpha)
    # conf_int has the lower and upper bounds in the second dimension
    assert_allclose(ci[:, 0], margeff - crit * se, rtol=1e-12)
    assert_allclose(ci[:, 1], margeff + crit * se, rtol=1e-12)

    frame = marge.summary_frame(alpha=alpha)
    names = ["x1", "x2", "x3", "x4"]
    assert list(frame.columns) == [
        "dy/dx",
        "Std. Err.",
        "z",
        "Pr(>|z|)",
        "Conf. Int. Low",
        "Conf. Int. Hi.",
    ]
    if model == "mnlogit":
        assert frame.index.names == ["endog", "exog"]
        assert frame.shape == (4 * 3, 6)
        assert list(frame.index.get_level_values("exog")) == names * 3
        expected = np.column_stack(
            [
                a.ravel(order="F")
                for a in [margeff, se, z, marge.pvalues, ci[:, 0], ci[:, 1]]
            ]
        )
    else:
        assert list(frame.index) == names
        expected = np.column_stack(
            [margeff, se, z, marge.pvalues, ci[:, 0], ci[:, 1]]
        )
    assert_allclose(frame.to_numpy(), expected, rtol=1e-12)

    text = str(marge.summary(alpha=alpha))
    assert f"[{alpha / 2}" in text
    assert f"{1 - alpha / 2}]" in text
    assert "const" not in text
    for name in names:
        assert name in text
    for value in np.ravel(margeff):
        assert f"{value:.4f}" in text
    for value in np.ravel(ci):
        assert f"{value:.3f}" in text


@pytest.mark.parametrize("model", ["logit", "mnlogit"])
def test_margeff_at_all_no_inference(overall_margins_results, model):
    # only the effects are available at each observation
    res = overall_margins_results[model]
    nobs = res.model.exog.shape[0]
    marge = res.get_margeff(at="all")
    shape = (nobs, 4, 3) if model == "mnlogit" else (nobs, 4)
    assert marge.margeff.shape == shape
    for attr in ["tvalues", "pvalues"]:
        with pytest.raises(ValueError, match="Only margeff are available"):
            getattr(marge, attr)
    for method in [marge.conf_int, marge.summary, marge.summary_frame]:
        with pytest.raises(ValueError, match="Only margeff are available"):
            method()


def test_margeff_negbin_extra_param_names(overall_margins_results):
    # the dispersion parameter is not a variable of the marginal effects
    res = overall_margins_results["negbin"]
    marge = res.get_margeff(method="eyex")
    assert res.params.size == 6
    assert marge.margeff.shape == (4,)
    assert marge.margeff_cov.shape == (4, 4)
    frame = marge.summary_frame()
    assert list(frame.index) == ["x1", "x2", "x3", "x4"]
    assert "alpha" not in str(marge.summary())


def test_margeff_formula_pandas():
    # variable names from a formula, the dummy is detected in the data frame
    rng = np.random.default_rng(5732)
    n = 250
    data = pd.DataFrame(
        {
            "x1": rng.normal(size=n),
            "dum": rng.integers(0, 2, size=n),
            "cnt": rng.integers(0, 4, size=n),
        }
    )
    lin = 0.2 + 0.5 * data["x1"] - 0.6 * data["dum"] + 0.2 * data["cnt"]
    data["y"] = rng.poisson(np.exp(lin))
    res = smf.poisson("y ~ x1 + dum + cnt", data).fit(disp=0)
    exog = np.asarray(res.model.exog)
    res_arr = Poisson(np.asarray(data["y"]), exog).fit(disp=0)

    marge = res.get_margeff(dummy=True, count=True)
    marge_arr = res_arr.get_margeff(dummy=True, count=True)
    assert_allclose(marge.margeff, marge_arr.margeff, rtol=1e-10)
    assert_allclose(marge.margeff_se, marge_arr.margeff_se, rtol=1e-10)
    frame = marge.summary_frame()
    assert list(frame.index) == ["x1", "dum", "cnt"]
    assert_allclose(frame["dy/dx"], marge.margeff, rtol=1e-12)
    assert "dum" in str(marge.summary())

    # the effect of the dummy is the difference in the predicted mean
    new = pd.DataFrame({"x1": data["x1"], "dum": 1, "cnt": data["cnt"]})
    old = new.assign(dum=0)
    diff = np.asarray(res.predict(new)) - np.asarray(res.predict(old))
    assert_allclose(marge.margeff[1], diff.mean(), rtol=1e-10)


def test_margeff_not_available():
    rng = np.random.default_rng(88)
    n = 120
    exog = add_constant(rng.normal(size=(n, 2)))
    endog = rng.poisson(np.exp(exog @ [0.5, 0.2, -0.1]))
    endog[: n // 4] = 0  # excess zeros for the zero-inflated model
    res = Poisson(endog, exog, offset=0.1 * np.ones(n)).fit(disp=0)
    with pytest.raises(NotImplementedError, match="offset"):
        res.get_margeff()
    res = ZeroInflatedPoisson(endog, exog).fit(disp=0, maxiter=200)
    with pytest.raises(NotImplementedError):
        res.get_margeff()


def test_margeff_get_margeff_resets_cache(overall_margins_results):
    # the arguments in DiscreteMargins are passed on to get_margeff, and a
    # new call of get_margeff replaces the results and the cached p-values
    res = overall_margins_results["logit"]
    marge = discrete_margins.DiscreteMargins(
        res, ("mean", "eydx"), {"dummy": True}
    )
    expected = res.get_margeff(at="mean", method="eydx", dummy=True)
    assert_allclose(marge.margeff, expected.margeff, rtol=1e-12)
    pvalues = marge.pvalues
    marge.get_margeff(at="median")
    expected = res.get_margeff(at="median")
    assert_allclose(marge.margeff, expected.margeff, rtol=1e-12)
    assert_allclose(marge.pvalues, expected.pvalues, rtol=1e-12)
    assert not np.allclose(marge.pvalues, pvalues, rtol=1e-3)


@pytest.mark.parametrize("at", ["mean", "overall"])
def test_margeff_cov_params_function(overall_margins_results, at):
    # the delta method for a user supplied derivative function, and for a
    # given Jacobian
    res = overall_margins_results["poisson"]
    params = np.asarray(res.params)
    cov_params = np.asarray(res.cov_params())
    exog = res.model.exog
    if at == "mean":
        exog = exog.mean(0)[None, :]

    def derivative(params, exog, method):
        return np.exp(exog @ params)[:, None] * params[None, :]

    # d/db [exp(x'b) b_k] = exp(x'b) (b_k x + e_k), averaged over rows
    mu = np.exp(exog @ params)
    jac = (
        mu[:, None, None] * (params[None, :, None] * exog[:, None, :] + np.eye(5))
    ).mean(0)
    expected = jac @ cov_params @ jac.T

    args = (res.model, params, exog, cov_params, at)
    cov = discrete_margins.margeff_cov_params(
        *args, derivative, None, None, "dydx", 1
    )
    assert_allclose(cov, expected, rtol=1e-8, atol=1e-14 * np.max(np.abs(expected)))
    cov, se = discrete_margins.margeff_cov_with_se(
        *args, jac, None, None, "dydx", 1
    )
    assert_allclose(cov, expected, rtol=1e-12)
    assert_allclose(se, np.sqrt(np.diag(expected)), rtol=1e-12)


@pytest.mark.parametrize("option", ["dydx", "eyex", "mean"])
@pytest.mark.parametrize("case", ["poisson", "gamma", "invgauss"])
def test_glm_freq_weights_marginaleffects(case, option):
    # R marginaleffects for the data with repeated observations, see
    # results/generate_results_margins_weights.R
    results_dir = Path(__file__).parent / "results"
    results = pd.read_csv(results_dir / "results_margins_weights.csv")
    results = results[(results["case"] == case) & (results["option"] == option)]
    path = Path(genmod_results.__file__).parent / "stata_lbw_glm.csv"
    data = pd.read_csv(path)
    family = {
        "poisson": families.Poisson(),
        "gamma": families.Gamma(families.links.Log()),
        "invgauss": families.InverseGaussian(families.links.Log()),
    }[case]
    endog = data["ftv"] if case == "poisson" else data["bwt"] / 1000
    exog = add_constant(data[["age", "lwt", "smoke"]])
    weights = 1 + data["ptl"].to_numpy()
    # tol can be below the rounding error of the deviance
    res = GLM(endog, exog, family=family, freq_weights=weights).fit(
        tol=1e-14, warn_convergence=False
    )
    kwds = {
        "dydx": {"dummy": True},
        "eyex": {"method": "eyex"},
        "mean": {"at": "mean"},
    }[option]
    margins = res.get_margeff(**kwds)
    k = len(results)
    # rtol: marginaleffects uses numerical derivatives
    assert_allclose(margins.margeff[:k], results["effect"], rtol=1e-7)
    assert_allclose(margins.margeff_se[:k], results["se"], rtol=1e-5)


@pytest.mark.thread_unsafe(reason="Monkeypatches statsmodels.tools.numdiff")
@pytest.mark.parametrize("model", ["logit", "mnlogit"])
@pytest.mark.parametrize("at", ["overall", "mean"])
def test_margeff_forward_difference_fallback(
    overall_margins_results, model, at, monkeypatch
):
    # a model with a derivative that is not defined for complex numbers
    # falls back to forward differences, the standard errors agree up to the
    # error of the numerical derivative
    res = overall_margins_results[model]
    expected = res.get_margeff(at=at, method="eyex")

    def approx_fprime_cs(*args, **kwargs):
        raise TypeError("not defined for complex numbers")

    monkeypatch.setattr(numdiff, "approx_fprime_cs", approx_fprime_cs)
    marge = res.get_margeff(at=at, method="eyex")
    assert_allclose(marge.margeff, expected.margeff, rtol=1e-12)
    assert_allclose(marge.margeff_se, expected.margeff_se, rtol=1e-5)


@pytest.fixture(scope="module")
def overall_margins_results():
    # regressors: constant, two continuous, a dummy and a count variable
    rng = np.random.default_rng(4158)
    n = 300
    exog = np.column_stack(
        [
            rng.uniform(0.5, 2, size=(n, 2)),
            rng.integers(0, 2, size=n),
            rng.integers(0, 5, size=n),
        ]
    )
    exog = add_constant(exog.astype(float))
    linpred = exog @ [-0.3, 0.4, -0.3, 0.5, 0.1]
    y_bin = (rng.uniform(size=n) < 1 / (1 + np.exp(-linpred))).astype(float)
    y_count = rng.poisson(np.exp(linpred))
    y_overdisp = rng.poisson(np.exp(linpred) * rng.gamma(2, 0.5, size=n))
    y_multi = rng.integers(0, 3, size=n)
    groups = np.repeat(np.arange(n // 5), 5)
    return {
        "logit": Logit(y_bin, exog).fit(disp=0),
        "probit": Probit(y_bin, exog).fit(disp=0),
        "poisson": Poisson(y_count, exog).fit(disp=0),
        "negbin": NegativeBinomial(y_overdisp, exog).fit(disp=0),
        "mnlogit": MNLogit(y_multi, exog).fit(disp=0),
        "glm_poisson": GLM(y_count, exog, family=families.Poisson()).fit(),
        "glm_binomial": GLM(y_bin, exog, family=families.Binomial()).fit(),
        "gee_poisson": GEE(
            y_count, exog, groups=groups, family=families.Poisson()
        ).fit(),
    }


def test_margeff_cov_params_fixed_at_zero():
    # finite differences for a parameter that is 0 with a standard error of 0
    def derivative(params, exog, method):
        if np.iscomplexobj(params):
            raise TypeError("complex params are not supported")
        return exog * params

    cov_params = np.diag([0.0, 0.25])
    cov = discrete_margins.margeff_cov_params(
        None,
        np.array([0.0, 2.0]),
        np.ones((3, 2)),
        cov_params,
        "overall",
        derivative,
        None,
        None,
        "dydx",
        1,
    )
    assert_allclose(cov, cov_params, rtol=1e-7)


def _margeff_cov_overall_per_obs(results, method, dummy, count):
    # delta method covariance of the average marginal effects with the
    # Jacobian at each observation averaged afterwards, as before GH#4158
    model = results.model
    params = np.asarray(results.params).ravel("F")
    exog = model.exog
    J = getattr(model, "J", 1)
    jac = numdiff.approx_fprime_cs(params, model._derivative_exog, args=(exog, method))
    jac = jac.mean(1)
    const_idx = discrete_margins._get_const_index(exog)[1]
    if dummy:
        dummy_idx = discrete_margins._get_dummy_index(exog, const_idx)[0]
        jac = discrete_margins._margeff_cov_params_dummy(
            model, jac, params, exog, dummy_idx, method, J
        )
    if count:
        count_idx = discrete_margins._get_count_index(exog, const_idx)[0]
        jac = discrete_margins._margeff_cov_params_count(
            model, jac, params, exog, count_idx, method, J
        )
    return jac @ np.asarray(results.cov_params()) @ jac.T


_overall_margins_options = [
    ("dydx", False, False),
    ("eyex", False, False),
    ("dyex", False, False),
    ("eydx", False, False),
    ("dydx", True, False),
    ("dydx", False, True),
    ("eydx", True, True),
]


@pytest.mark.parametrize(
    "model, method, dummy, count",
    [
        (model, *options)
        for model in [
            "logit",
            "probit",
            "poisson",
            "negbin",
            "mnlogit",
            "glm_poisson",
            "glm_binomial",
            "gee_poisson",
        ]
        for options in _overall_margins_options
    ],
)
def test_margeff_overall_cov_per_obs(
    overall_margins_results, model, method, dummy, count
):
    # GH#4158: the Jacobian of the average marginal effect is computed
    # directly, the result has to agree with averaging the Jacobian of the
    # marginal effect at each observation
    res = overall_margins_results[model]
    marge = res.get_margeff(method=method, dummy=dummy, count=count)
    cov = _margeff_cov_overall_per_obs(res, method, dummy, count)
    # drop the constant as in get_margeff
    effects_idx = discrete_margins._get_const_index(res.model.exog)[0]
    effects_idx = np.tile(effects_idx, getattr(res.model, "J", 1))
    cov = cov[effects_idx][:, effects_idx]
    assert_allclose(marge.margeff_cov, cov, rtol=1e-10, atol=1e-16)
    se = np.sqrt(np.diag(cov))
    assert_allclose(np.ravel(marge.margeff_se, order="F"), se, rtol=1e-10)


@pytest.mark.thread_unsafe(reason="Monkeypatches statsmodels.tools.numdiff")
@pytest.mark.parametrize("model", ["logit", "mnlogit"])
def test_margeff_overall_jacobian_shape(overall_margins_results, model, monkeypatch):
    # GH#4158: the Jacobian for at="overall" must not have a nobs dimension
    res = overall_margins_results[model]
    shapes = []
    orig_approx_fprime_cs = numdiff.approx_fprime_cs

    def approx_fprime_cs(*args, **kwargs):
        jac = orig_approx_fprime_cs(*args, **kwargs)
        shapes.append(jac.shape)
        return jac

    monkeypatch.setattr(numdiff, "approx_fprime_cs", approx_fprime_cs)
    res.get_margeff(at="overall")
    k_effects = res.model.exog.shape[1] * getattr(res.model, "J", 1)
    assert shapes == [(k_effects, res.params.size)]


@pytest.mark.parametrize(
    "name", ["logit", "probit", "poisson", "nb2", "nb1", "gp1", "mnlogit"]
)
def test_margeff_r(name):
    # marginaleffects 1.0.0 with glm, glmmTMB and nnet::multinom, see
    # results/generate_results_discrete.R
    results = load_results_r("discrete")[1]["margins"][name]
    res = _fit_r(name)
    shape = (3, -1)
    for key, ref in results.items():
        at, method = key.split("_")
        # continuous changes for x1 and x3, x2 is binary
        rows = {"dummy": [1], "count": [2]}.get(at, [0, 2])
        if at in ("dummy", "count"):
            margeff = res.get_margeff(method=method, **{at: True})
        elif at == "hc0":
            margeff = _fit_r(name, cov_type="HC0").get_margeff(method=method)
        else:
            margeff = res.get_margeff(at=at, method=method)
        # by category and then by variable, as in R
        effect = np.reshape(margeff.margeff, shape)[rows].ravel("F")
        se = np.reshape(margeff.margeff_se, shape)[rows].ravel("F")
        # numerical derivatives and the optimizers of glmmTMB and multinom
        # limit the precision
        assert_allclose(effect, ref["margeff"], rtol=1e-5, err_msg=key)
        assert_allclose(se, ref["se"], rtol=1e-5, err_msg=key)
