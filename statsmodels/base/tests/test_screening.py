"""
Created on Wed May 23 12:53:27 2018

Author: Josef Perktold

"""

from statsmodels.compat.platform import PLATFORM_WIN_ARM64

import numpy as np
from numpy.testing import assert_allclose, assert_equal
import pandas as pd
import pytest

from statsmodels.base._penalized import PenalizedMixin
from statsmodels.base._screening import VariableScreening
from statsmodels.discrete.discrete_model import Logit, Poisson
from statsmodels.genmod.families import family
from statsmodels.genmod.generalized_linear_model import GLM


class PoissonPenalized(PenalizedMixin, Poisson):
    pass


class LogitPenalized(PenalizedMixin, Logit):
    pass


class GLMPenalized(PenalizedMixin, GLM):
    pass


def _get_poisson_data():
    rs = np.random.RandomState(987865)

    nobs, k_vars = 100, 500
    k_nonzero = 5
    x = (rs.rand(nobs, k_vars) + 1.0 * (rs.rand(nobs, 1) - 0.5)) * 2 - 1
    x *= 1.2

    x = (x - x.mean(0)) / x.std(0)
    x[:, 0] = 1
    beta = np.zeros(k_vars)
    idx_nonzero_true = [0, 100, 300, 400, 411]
    beta[idx_nonzero_true] = 1.0 / np.arange(1, k_nonzero + 1)
    beta = np.sqrt(beta)  # make small coefficients larger
    linpred = x.dot(beta)
    mu = np.exp(linpred)
    y = rs.poisson(mu)
    return y, x, idx_nonzero_true, beta


def test_poisson_screening():

    y, x, idx_nonzero_true, beta = _get_poisson_data()
    nobs = len(y)

    xnames_true = [f"var{ii:4d}" for ii in idx_nonzero_true]
    xnames_true[0] = "const"
    parameters = pd.DataFrame(
        beta[idx_nonzero_true], index=xnames_true, columns=["true"]
    )

    xframe_true = pd.DataFrame(x[:, idx_nonzero_true], columns=xnames_true)
    res_oracle = Poisson(y, xframe_true).fit()
    parameters["oracle"] = res_oracle.params

    mod_initial = PoissonPenalized(y, np.ones(nobs), pen_weight=nobs * 5)

    screener = VariableScreening(mod_initial)
    exog_candidates = x[:, 1:]
    res_screen = screener.screen_exog(exog_candidates, maxiter=10)

    assert_equal(np.sort(res_screen.idx_nonzero), idx_nonzero_true)

    xnames = [f"var{ii:4d}" for ii in res_screen.idx_nonzero]
    xnames[0] = "const"

    # smoke test
    res_screen.results_final.summary(xname=xnames)
    res_screen.results_pen.summary()
    assert_equal(res_screen.results_final.mle_retvals["converged"], True)

    ps = pd.Series(res_screen.results_final.params, index=xnames, name="final")
    parameters = parameters.join(ps, how="outer")

    assert_allclose(parameters["oracle"], parameters["final"], atol=5e-6)


def test_poisson_screening_disp(capsys):
    # disp prints the selection of each iteration, as in the history
    y, x, idx_nonzero_true, _ = _get_poisson_data()
    nobs = len(y)
    mod_initial = PoissonPenalized(y, np.ones(nobs), pen_weight=nobs * 5)
    screener = VariableScreening(mod_initial)
    res_screen = screener.screen_exog(x[:, 1:], maxiter=10, disp=True)
    assert_equal(np.sort(res_screen.idx_nonzero), idx_nonzero_true)
    history = res_screen.history
    expected = "".join(
        f"{keep}\n{idx}\n"
        for keep, idx in zip(history["keep"], history["idx_nonzero"], strict=True)
    )
    assert capsys.readouterr().out == expected


@pytest.mark.parametrize(
    "options", [{"ranking_attr": "predicted_poisson"}, {"use_weights": False}]
)
def test_poisson_screening_options(options):
    # The ranking by the Pearson residuals of the Poisson model and the
    # penalization of exog_keep select the true variables. Their parameters
    # are larger than c * tau of the SCAD penalty, where the penalty is flat,
    # so the final estimates are the MLE of the true model.
    y, x, idx_nonzero_true, _ = _get_poisson_data()
    nobs = len(y)
    mod_initial = PoissonPenalized(y, np.ones(nobs), pen_weight=nobs * 5)
    screener = VariableScreening(mod_initial, **options)
    res_screen = screener.screen_exog(x[:, 1:], maxiter=10)
    order = np.argsort(res_screen.idx_nonzero)
    assert_equal(res_screen.idx_nonzero[order], idx_nonzero_true)
    assert res_screen.converged
    res_oracle = Poisson(y, x[:, idx_nonzero_true]).fit(
        method="newton", tol=1e-12, disp=0
    )
    # bfgs stops at the tolerance of its gradient, a relative difference of
    # about 2e-6 here
    params = np.asarray(res_screen.results_final.params)[order]
    assert_allclose(params, res_oracle.params, rtol=1e-5)


def test_ranking_measure_predicted_poisson():
    # squared moments of the candidates with the Pearson residuals of the
    # Poisson model, at the parameters with the trimmed ones set to zero
    y, x, _, _ = _get_poisson_data()
    exog = x[:, :3]
    candidates = x[:, 3:6]
    res_pen = PoissonPenalized(y, exog).fit(method="newton", disp=0)
    mod_initial = PoissonPenalized(y, np.ones(len(y)))
    screener = VariableScreening(
        mod_initial, ranking_attr="predicted_poisson", ranking_project=False
    )
    keep = np.array([True, True, False])
    params = res_pen.params * keep
    mu = np.exp(exog @ params)
    expected = (((y - mu) / np.sqrt(mu)) @ candidates) ** 2
    measure = screener.ranking_measure(res_pen, candidates, keep=keep)
    assert_allclose(measure, expected, rtol=1e-10)

    # with all parameters kept, these are the residuals of the default
    # ranking_attr "resid_pearson"
    keep = np.ones(3, dtype=bool)
    screener_pearson = VariableScreening(mod_initial, ranking_project=False)
    assert_allclose(
        screener.ranking_measure(res_pen, candidates, keep=keep),
        screener_pearson.ranking_measure(res_pen, candidates, keep=keep),
        rtol=1e-10,
    )


def test_screen_iterated():
    rs = np.random.RandomState(987865)

    nobs, k_nonzero = 100, 5

    x = (rs.rand(nobs, k_nonzero - 1) + 1.0 * (rs.rand(nobs, 1) - 0.5)) * 2 - 1
    x *= 1.2
    x = (x - x.mean(0)) / x.std(0)
    x = np.column_stack((np.ones(nobs), x))

    beta = 1.0 / np.arange(1, k_nonzero + 1)
    beta = np.sqrt(beta)  # make small coefficients larger
    linpred = x.dot(beta)
    mu = np.exp(linpred)
    y = rs.poisson(mu)

    common = x[:, 1:].sum(1)[:, None]

    x_nonzero = x

    def exog_iterator():
        k_vars = 100

        n_batches = 6
        for i in range(n_batches):
            x = (
                0.05 * common + rs.rand(nobs, k_vars) + 1.0 * (rs.rand(nobs, 1) - 0.5)
            ) * 2 - 1
            x *= 1.2
            if i < k_nonzero - 1:
                # hide a nonezero
                x[:, 10] = x_nonzero[:, i + 1]
            x = (x - x.mean(0)) / x.std(0)
            yield x

    dummy = np.ones(nobs)
    dummy[: nobs // 2] = 0
    exog_keep = np.column_stack((np.ones(nobs), dummy))
    for k in [1, 2]:
        mod_initial = PoissonPenalized(y, exog_keep[:, :k], pen_weight=nobs * 500)
        screener = VariableScreening(mod_initial)
        screener.k_max_add = 30

        final = screener.screen_exog_iterator(exog_iterator())
        names = ["var0_10", "var1_10", "var2_10", "var3_10"]
        assert_equal(final.exog_final_names, names)
        idx_full = np.array([[0, 10], [1, 10], [2, 10], [3, 10]], dtype=np.int64)
        assert_equal(final.idx_nonzero_batches, idx_full)


@pytest.mark.skipif(PLATFORM_WIN_ARM64, reason="Segfaults on Win ARM64")
def test_glmpoisson_screening():

    y, x, idx_nonzero_true, beta = _get_poisson_data()
    nobs = len(y)

    xnames_true = [f"var{ii:4d}" for ii in idx_nonzero_true]
    xnames_true[0] = "const"
    parameters = pd.DataFrame(
        beta[idx_nonzero_true], index=xnames_true, columns=["true"]
    )

    xframe_true = pd.DataFrame(x[:, idx_nonzero_true], columns=xnames_true)
    res_oracle = GLMPenalized(y, xframe_true, family=family.Poisson()).fit()
    parameters["oracle"] = res_oracle.params

    mod_initial = GLMPenalized(y, np.ones(nobs), family=family.Poisson())

    screener = VariableScreening(mod_initial)
    exog_candidates = x[:, 1:]
    res_screen = screener.screen_exog(exog_candidates, maxiter=10)

    assert_equal(np.sort(res_screen.idx_nonzero), idx_nonzero_true)

    xnames = [f"var{ii:4d}" for ii in res_screen.idx_nonzero]
    xnames[0] = "const"

    # smoke test
    res_screen.results_final.summary(xname=xnames)
    res_screen.results_pen.summary()
    assert_equal(res_screen.results_final.mle_retvals["converged"], True)

    ps = pd.Series(res_screen.results_final.params, index=xnames, name="final")
    parameters = parameters.join(ps, how="outer")

    assert_allclose(parameters["oracle"], parameters["final"], atol=5e-6)


def _get_logit_data():
    rs = np.random.RandomState(987865)

    nobs, k_vars = 300, 500
    k_nonzero = 5
    x = (rs.rand(nobs, k_vars) + 0.01 * (rs.rand(nobs, 1) - 0.5)) * 2 - 1
    x *= 1.2

    x = (x - x.mean(0)) / x.std(0)
    x[:, 0] = 1
    beta = np.zeros(k_vars)
    idx_nonzero_true = [0, 100, 300, 400, 411]
    beta[idx_nonzero_true] = 1.0 / np.arange(1, k_nonzero + 1) ** 0.5
    beta = np.sqrt(beta)  # make small coefficients larger
    linpred = x.dot(beta)
    mu = 1 / (1 + np.exp(-linpred))
    y = (rs.rand(len(mu)) < mu).astype(int)
    return y, x, idx_nonzero_true, beta


def test_logit_screening():

    y, x, idx_nonzero_true, beta = _get_logit_data()
    nobs = len(y)
    # test uses
    screener_kwds = dict(pen_weight=nobs * 0.7, threshold_trim=1e-3)

    xnames_true = [f"var{ii:4d}" for ii in idx_nonzero_true]
    xnames_true[0] = "const"
    parameters = pd.DataFrame(
        beta[idx_nonzero_true], index=xnames_true, columns=["true"]
    )

    xframe_true = pd.DataFrame(x[:, idx_nonzero_true], columns=xnames_true)
    res_oracle = Logit(y, xframe_true).fit()
    parameters["oracle"] = res_oracle.params

    mod_initial = LogitPenalized(y, np.ones(nobs), pen_weight=nobs * 0.5)
    screener = VariableScreening(mod_initial, **screener_kwds)
    screener.k_max_add = 30
    exog_candidates = x[:, 1:]
    res_screen = screener.screen_exog(exog_candidates, maxiter=30)

    # we have extra variables, check index for larger params
    mask = np.abs(res_screen.results_final.params) > 0.1
    assert_equal(np.sort(res_screen.idx_nonzero[mask]), idx_nonzero_true)
    # regression test
    idx_r = np.array([0, 74, 100, 163, 300, 400, 411])
    assert_equal(np.sort(res_screen.idx_nonzero), idx_r)

    xnames = [f"var{ii:4d}" for ii in res_screen.idx_nonzero]
    xnames[0] = "const"

    # smoke test
    res_screen.results_final.summary(xname=xnames)
    res_screen.results_pen.summary()
    assert_equal(res_screen.results_final.mle_retvals["converged"], True)

    ps = pd.Series(res_screen.results_final.params, index=xnames, name="final")
    # changed the following to allow for some extra params
    # parameters = parameters.join(ps, how='outer')
    parameters["final"] = ps

    assert_allclose(parameters["oracle"], parameters["final"], atol=0.005)


def test_glmlogit_screening():

    y, x, idx_nonzero_true, beta = _get_logit_data()
    nobs = len(y)

    # test uses
    screener_kwds = dict(
        pen_weight=nobs * 0.75, threshold_trim=1e-3, ranking_attr="model.score_factor"
    )

    xnames_true = [f"var{ii:4d}" for ii in idx_nonzero_true]
    xnames_true[0] = "const"
    parameters = pd.DataFrame(
        beta[idx_nonzero_true], index=xnames_true, columns=["true"]
    )

    xframe_true = pd.DataFrame(x[:, idx_nonzero_true], columns=xnames_true)
    res_oracle = GLMPenalized(y, xframe_true, family=family.Binomial()).fit()
    parameters["oracle"] = res_oracle.params

    # mod_initial = LogitPenalized(y, np.ones(nobs), pen_weight=nobs * 0.5)
    mod_initial = GLMPenalized(y, np.ones(nobs), family=family.Binomial())

    screener = VariableScreening(mod_initial, **screener_kwds)
    screener.k_max_add = 10
    exog_candidates = x[:, 1:]
    res_screen = screener.screen_exog(exog_candidates, maxiter=30)

    assert isinstance(res_screen.idx_nonzero, np.ndarray)

    assert isinstance(res_screen.results_final.params, np.ndarray)

    xnames = [f"var{ii:4d}" for ii in res_screen.idx_nonzero]
    xnames[0] = "const"

    # smoke test
    res_screen.results_final.summary(xname=xnames)
    res_screen.results_pen.summary()
    assert_equal(res_screen.results_final.mle_retvals["converged"], True)

    ps = pd.Series(res_screen.results_final.params, index=xnames, name="final")
    # changed the following to allow for some extra params
    # parameters = parameters.join(ps, how='outer')
    parameters["final"] = ps

    assert_allclose(parameters["oracle"], parameters["final"], atol=0.005)


def _get_gaussian_data():
    rs = np.random.RandomState(987865)

    nobs, k_vars = 100, 500
    k_nonzero = 5
    x = (rs.rand(nobs, k_vars) + 0.01 * (rs.rand(nobs, 1) - 0.5)) * 2 - 1
    x *= 1.2

    x = (x - x.mean(0)) / x.std(0)
    x[:, 0] = 1  # make first column into constant
    beta = np.zeros(k_vars)
    idx_nonzero_true = [0, 1, 300, 400, 411]
    beta[idx_nonzero_true] = 1.0 / np.arange(1, k_nonzero + 1)
    beta = np.sqrt(beta)  # make small coefficients larger
    linpred = x.dot(beta)
    y = linpred + 0.1 * rs.randn(len(linpred))

    return y, x, idx_nonzero_true, beta


@pytest.mark.skipif(PLATFORM_WIN_ARM64, reason="Segfaults on Win ARM64")
def test_glmgaussian_screening():

    y, x, idx_nonzero_true, beta = _get_gaussian_data()
    nobs = len(y)
    # demeaning makes constant zero, checks that exog_keep are not trimmed
    y = y - y.mean(0)

    # test uses
    screener_kwds = dict(
        pen_weight=nobs * 0.75, threshold_trim=1e-3, ranking_attr="model.score_factor"
    )

    xnames_true = [f"var{ii:4d}" for ii in idx_nonzero_true]
    xnames_true[0] = "const"
    parameters = pd.DataFrame(
        beta[idx_nonzero_true], index=xnames_true, columns=["true"]
    )

    xframe_true = pd.DataFrame(x[:, idx_nonzero_true], columns=xnames_true)
    res_oracle = GLMPenalized(y, xframe_true, family=family.Gaussian()).fit()
    parameters["oracle"] = res_oracle.params

    for k_keep in [1, 2]:
        mod_initial = GLMPenalized(y, x[:, :k_keep], family=family.Gaussian())
        screener = VariableScreening(mod_initial, **screener_kwds)
        exog_candidates = x[:, k_keep:]
        res_screen = screener.screen_exog(exog_candidates, maxiter=30)

        assert_equal(np.sort(res_screen.idx_nonzero), idx_nonzero_true)

        xnames = [f"var{ii:4d}" for ii in res_screen.idx_nonzero]
        xnames[0] = "const"

        # smoke test
        res_screen.results_final.summary(xname=xnames)
        res_screen.results_pen.summary()
        assert_equal(res_screen.results_final.mle_retvals["converged"], True)

        ps = pd.Series(res_screen.results_final.params, index=xnames, name="final")
        parameters = parameters.join(ps, how="outer")

        assert_allclose(parameters["oracle"], parameters["final"], atol=1e-5)
        # we need to remove 'final' again for next iteration
        del parameters["final"]


@pytest.mark.parametrize(
    "case, expected",
    [
        (
            "poisson",
            {0: 1.0995468, 100: 0.7259568, 300: 0.5011975, 400: 0.4992033,
             411: 0.4016557},
        ),
        (
            "gaussian",
            {0: 0.999967998, 1: 0.700131394, 300: 0.573316519, 400: 0.501023990,
             411: 0.441521411},
        ),
    ],
)
def test_screening_sis(case, expected):
    # Selected variables and their coefficients in R 4.6.2, package SIS 1.5, with
    # x and y of the two data functions written to a csv file with 17 digits
    # set.seed(1)
    # SIS(x[, -1], y, family = case, penalty = "SCAD", tune = "bic", iter = TRUE,
    #     standardize = FALSE)
    # SIS has another ranking and selects the penalty by BIC, so it is the
    # selected set that is compared. The SCAD penalty is flat at these estimates.
    if case == "poisson":
        y, x, _, _ = _get_poisson_data()
        fam, kwds = family.Poisson(), {}
    else:
        y, x, _, _ = _get_gaussian_data()
        # pen_weight has no automatic choice, the default removes all variables
        fam, kwds = family.Gaussian(), {"pen_weight": 0.75 * len(y)}
    nobs = len(y)
    mod_initial = GLMPenalized(y, np.ones(nobs), family=fam)
    screener = VariableScreening(mod_initial, **kwds)
    res = screener.screen_exog(x[:, 1:], maxiter=30)
    assert res.converged
    order = np.argsort(res.idx_nonzero)
    assert_equal(res.idx_nonzero[order], list(expected))
    # atol: convergence tolerances of the coordinate descent in SIS and of bfgs
    params = np.asarray(res.results_final.params)[order]
    assert_allclose(params, list(expected.values()), atol=2e-5)
