"""Test for short_panel and panel sandwich

Created on Fri May 18 13:05:47 2012

Author: Josef Perktold

moved example from main of random_panel
"""

import warnings

import numpy as np
import numpy.testing as npt
from numpy.testing import assert_allclose, assert_almost_equal
import pytest

from statsmodels.regression.linear_model import GLS, OLS
import statsmodels.sandbox.panel.correlation_structures as cs
from statsmodels.sandbox.panel.panel_short import (
    ShortPanelGLS,
    ShortPanelGLS2,
    sum_outer_product_balanced,
    sum_outer_product_loop,
    whiten_individuals_loop,
)
from statsmodels.sandbox.panel.random_panel import PanelSample
from statsmodels.stats.moment_helpers import cov2corr, se_cov
import statsmodels.stats.sandwich_covariance as sw
import statsmodels.tools.eval_measures as em
from statsmodels.tools.grouputils import GroupSorted

# every name in sandbox.panel is deprecated
pytestmark = pytest.mark.filterwarnings(
    "ignore:statsmodels.sandbox.panel.:FutureWarning"
)


def assert_maxabs(actual, expected, value):
    npt.assert_array_less(em.maxabs(actual, expected, None), value)


def test_panel_sample_rng_default_is_generator():
    # GH: rng=None used to be pre-converted to a random int before being
    # handed to check_random_state(deprecated=True), so the default case
    # always produced a legacy RandomState instead of a fresh Generator
    # like every other canonical rng-accepting constructor in the
    # library.
    dgp = PanelSample(20, 2, 4, rng=None)
    assert isinstance(dgp.random_state, np.random.Generator)


def test_panel_sample_rng_types():
    for rng in (0, np.random.RandomState(0), np.random.default_rng(0)):
        dgp = PanelSample(20, 2, 4, rng=rng)
        dgp.generate_panel()


def test_panel_sample_rng_reproducible():
    dgp1 = PanelSample(20, 2, 4, rng=0)
    dgp2 = PanelSample(20, 2, 4, rng=0)
    y1 = dgp1.generate_panel()
    y2 = dgp2.generate_panel()
    assert_almost_equal(y1, y2, decimal=13)


def test_short_panel():
    # this checks that some basic statistical properties are satisfied by the
    # results, not verified results against other packages
    # Note: the ranking of robust bse is different if within=True
    # I added within keyword to PanelSample to be able to use old example
    # if within is False, then there is no within group variation in exog.
    nobs = 100
    nobs_i = 5
    n_groups = nobs // nobs_i
    k_vars = 3

    dgp = PanelSample(
        nobs,
        k_vars,
        n_groups,
        corr_structure=cs.corr_arma,
        corr_args=(
            [1],
            [1.0, -0.9],
        ),
        rng=377769,
        within=False,
    )
    # print 'rng', dgp.rng
    y = dgp.generate_panel()
    noise = y - dgp.y_true

    # test dgp

    # known behaviour of the deprecated corr_arma: the Toeplitz matrix of the
    # AR representation, here 0.9**|i - j|, not the MA(1) correlation of
    # corr_args
    dgp_cov_e = np.array(
        [
            [1.0, 0.9, 0.81, 0.729, 0.6561],
            [0.9, 1.0, 0.9, 0.81, 0.729],
            [0.81, 0.9, 1.0, 0.9, 0.81],
            [0.729, 0.81, 0.9, 1.0, 0.9],
            [0.6561, 0.729, 0.81, 0.9, 1.0],
        ]
    )

    npt.assert_almost_equal(dgp.cov, dgp_cov_e, 13)

    cov_noise = np.cov(noise.reshape(-1, n_groups, order="F"))
    corr_noise = cov2corr(cov_noise)
    npt.assert_almost_equal(corr_noise, dgp.cov, 1)

    # estimate panel model
    mod2 = ShortPanelGLS(y, dgp.exog, dgp.groups)
    res2 = mod2.fit_iterative(2)

    # whitened residual should be uncorrelated
    corr_wresid = np.corrcoef(res2.wresid.reshape(-1, n_groups, order="F"))
    assert_maxabs(corr_wresid, np.eye(5), 0.1)

    # residual should have same correlation as dgp
    corr_resid = np.corrcoef(res2.resid.reshape(-1, n_groups, order="F"))
    assert_maxabs(corr_resid, dgp.cov, 0.1)

    assert_almost_equal(res2.resid.std(), 1, decimal=0)

    y_pred = np.dot(mod2.exog, res2.params)
    assert_almost_equal(res2.fittedvalues, y_pred, 13)

    # compare with OLS

    res2_ols = mod2._fit_ols()
    assert mod2.res_pooled is res2_ols

    res2_ols = mod2.res_pooled  # TODO: BUG: requires call to _fit_ols

    # fitting once is the same as OLS
    # note: I need to create new instance, otherwise it continuous fitting
    mod1 = ShortPanelGLS(y, dgp.exog, dgp.groups)
    res1 = mod1.fit_iterative(1)

    assert_almost_equal(res1.params, res2_ols.params, decimal=13)
    assert_almost_equal(res1.bse, res2_ols.bse, decimal=13)

    res_ols = OLS(y, dgp.exog).fit()
    assert_almost_equal(res1.params, res_ols.params, decimal=13)
    assert_almost_equal(res1.bse, res_ols.bse, decimal=13)

    # compare with old version
    mod_old = ShortPanelGLS2(y, dgp.exog, dgp.groups)
    res_old = mod_old.fit()

    assert_almost_equal(res2.params, res_old.params, decimal=13)
    assert_almost_equal(res2.bse, res_old.bse, decimal=13)

    mod5 = ShortPanelGLS(y, dgp.exog, dgp.groups)
    res5 = mod5.fit_iterative(5)

    # make sure it's different
    # npt.assert_array_less(0.009, em.maxabs(res5.bse, res2.bse))

    cov_clu = sw.cov_cluster(mod2.res_pooled, dgp.groups.astype(int))
    clubse = se_cov(cov_clu)
    pnwbse = se_cov(sw.cov_nw_panel(mod2.res_pooled, 4, mod2.group.groupidx))
    bser = np.vstack((res2.bse, res5.bse, clubse, pnwbse))
    bser_mean = np.mean(bser, axis=0)

    # cov_cluster close to robust and PanelGLS
    # is up to 24% larger than mean of bser
    # npt.assert_array_less(0, clubse / bser_mean - 1)
    npt.assert_array_less(clubse / bser_mean - 1, 0.25)
    # cov_nw_panel close to robust and PanelGLS
    npt.assert_array_less(pnwbse / bser_mean - 1, 0.1)
    # OLS underestimates bse, robust at least 60% larger
    npt.assert_array_less(0.6, bser_mean / res_ols.bse - 1)

    # cov_hac_panel with uniform_kernel is the same as cov_cluster for balanced
    # panel with full length kernel
    # I fixe default correction to be equal
    cov_uni = sw.cov_nw_panel(
        mod2.res_pooled,
        4,
        mod2.group.groupidx,
        weights_func=sw.weights_uniform,
        use_correction="c",
    )
    assert_almost_equal(cov_uni, cov_clu, decimal=13)

    # without correction
    cov_clu2 = sw.cov_cluster(
        mod2.res_pooled, dgp.groups.astype(int), use_correction=False
    )
    cov_uni2 = sw.cov_nw_panel(
        mod2.res_pooled,
        4,
        mod2.group.groupidx,
        weights_func=sw.weights_uniform,
        use_correction=False,
    )
    assert_almost_equal(cov_uni2, cov_clu2, decimal=13)

    cov_white = sw.cov_white_simple(mod2.res_pooled)
    cov_pnw0 = sw.cov_nw_panel(
        mod2.res_pooled, 0, mod2.group.groupidx, use_correction="hac"
    )
    assert_almost_equal(cov_pnw0, cov_white, decimal=13)


def test_fit_iterative_repeated_call():
    # GH#9880 repeated calls start from the current covariance, so 2 + 2
    # iterations are the same as 3 iterations on a fresh model.
    nobs = 100
    n_groups = nobs // 5
    dgp = PanelSample(
        nobs,
        3,
        n_groups,
        corr_structure=cs.corr_arma,
        corr_args=([1], [1.0, -0.9]),
        rng=377769,
        within=False,
    )
    y = dgp.generate_panel()

    mod = ShortPanelGLS(y, dgp.exog, dgp.groups)
    res_a = mod.fit_iterative(2)
    res_b = mod.fit_iterative(2)
    expected = ShortPanelGLS(y, dgp.exog, dgp.groups).fit_iterative(3)
    assert not np.allclose(res_a.params, res_b.params, rtol=1e-10, atol=0)
    npt.assert_allclose(res_b.params, expected.params, rtol=1e-10)
    npt.assert_allclose(res_b.bse, expected.bse, rtol=1e-10)
    expected_pinv = np.linalg.pinv(mod.wexog)
    # atol: entries that are zero in exact arithmetic are rounding errors
    npt.assert_allclose(
        mod.pinv_wexog, expected_pinv, atol=1e-13 * np.abs(expected_pinv).max()
    )


@pytest.fixture(scope="module")
def balanced_panel():
    rng = np.random.default_rng(1234)
    n_groups, nobs_i = 30, 4
    groups = np.repeat(np.arange(n_groups), nobs_i)
    exog = np.column_stack(
        [np.ones(n_groups * nobs_i), rng.standard_normal((n_groups * nobs_i, 2))]
    )
    corr = 0.5 * np.eye(nobs_i) + 0.5
    noise = rng.multivariate_normal(np.zeros(nobs_i), corr, size=n_groups).ravel()
    endog = exog.sum(1) + noise
    return endog, exog, groups, n_groups, nobs_i


def test_panel_short_functions_deprecated(balanced_panel):
    # the replacements named in the messages give the same values
    endog, exog, groups, n_groups, nobs_i = balanced_panel
    group_iter = GroupSorted(groups).group_iter
    u = endog.reshape(n_groups, -1)
    transform = np.linalg.cholesky(np.linalg.inv(0.5 * np.eye(nobs_i) + 0.5)).T
    cases = [
        ("sum_outer_product_loop", sum_outer_product_loop, (endog, group_iter)),
        ("sum_outer_product_balanced", sum_outer_product_balanced, (endog, n_groups)),
        ("whiten_individuals_loop", whiten_individuals_loop, (exog, transform, group_iter)),
    ]
    expected = [u.T @ u, u.T @ u, np.kron(np.eye(n_groups), transform) @ exog]
    for (name, func, args), value in zip(cases, expected, strict=True):
        match = rf"panel_short\.{name} is deprecated"
        with pytest.warns(FutureWarning, match=match) as record:
            result = func(*args)
        assert len(record) == 1
        # the warning points at the caller
        assert record[0].filename == __file__
        assert_allclose(result, value, rtol=1e-12)


@pytest.mark.parametrize("cls", [ShortPanelGLS, ShortPanelGLS2])
def test_short_panel_gls_deprecated(balanced_panel, cls):
    endog, exog, groups, n_groups, nobs_i = balanced_panel
    match = rf"panel_short\.{cls.__name__} is deprecated.* Use statsmodels"
    with pytest.warns(FutureWarning, match=match) as record:
        mod = cls(endog, exog, groups)
    assert len(record) == 1
    assert record[0].filename == __file__
    # fitting uses private copies of the deprecated functions
    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        if cls is ShortPanelGLS:
            res = mod.fit_iterative(2)
            mod.whiten_groups(exog, mod.cholsigmainv_i)
        else:
            res = mod.fit()
    # the replacement named in the message: two-step FGLS with GLS
    resid = OLS(endog, exog).fit().resid.reshape(n_groups, -1)
    sigma_i = resid.T @ resid / n_groups
    res_gls = GLS(endog, exog, sigma=np.kron(np.eye(n_groups), sigma_i)).fit()
    assert_allclose(res.params, res_gls.params, rtol=1e-10)
    assert_allclose(res.bse, res_gls.bse, rtol=1e-10)


def test_panel_sample_deprecated():
    match = r"random_panel\.PanelSample is not used by statsmodels"
    with pytest.warns(FutureWarning, match=match) as record:
        # the default corr_structure uses a private copy of corr2cov
        PanelSample(20, 2, 4, rng=np.random.default_rng(0))
    assert len(record) == 1
    assert record[0].filename == __file__
