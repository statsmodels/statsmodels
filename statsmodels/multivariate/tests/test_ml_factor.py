from contextlib import nullcontext
import itertools
import json
from pathlib import Path
import warnings

import numpy as np
from numpy.testing import assert_allclose, assert_equal
import pytest
from scipy.optimize import approx_fprime

from statsmodels.datasets import anes96, longley
from statsmodels.multivariate import factor as factor_module
from statsmodels.multivariate.factor import Factor
from statsmodels.tools.numdiff import (
    approx_fprime as approx_fprime_num,
    approx_fprime_cs,
)
from statsmodels.tools.sm_exceptions import ConvergenceWarning, EstimationWarning
from statsmodels.tools.testing import warns_or_none


# A small model for basic testing
def _toy():
    uniq = np.r_[4, 9, 16]
    load = np.asarray([[3, 1, 2], [2, 5, 8]]).T
    par = np.r_[2, 3, 4, 3, 1, 2, 2, 5, 8]
    corr = np.asarray([[1, 0.5, 0.25], [0.5, 1, 0.5], [0.25, 0.5, 1]])
    return uniq, load, corr, par


def test_loglike():

    uniq, load, corr, par = _toy()
    fa = Factor(n_factor=2, corr=corr)

    # Two ways of passing the parameters to loglike
    ll1 = fa.loglike((load, uniq))
    ll2 = fa.loglike(par)

    assert_allclose(ll1, ll2)


def test_score():

    uniq, load, corr, par = _toy()
    fa = Factor(n_factor=2, corr=corr)

    def f(par):
        return fa.loglike(par)

    par2 = np.r_[0.1, 0.2, 0.3, 0.4, 0.3, 0.1, 0.2, -0.2, 0, 0.8, 0.5, 0]

    for pt in (par, par2):
        g1 = approx_fprime(pt, f, 1e-8)
        g2 = fa.score(pt)
        assert_allclose(g1, g2, atol=1e-3)


def test_score_tuple_params():
    # With the (loadings, uniquenesses) tuple, score is still the derivative
    # with respect to the packed parameters (the square roots of the
    # uniquenesses, then the loadings one factor at a time)
    uniq, load, corr, par = _toy()
    fa = Factor(n_factor=2, corr=corr)
    score = fa.score((load, uniq))
    assert_allclose(score, fa.score(par), rtol=1e-13)
    assert_allclose(score, approx_fprime_num(par, fa.loglike, centered=True), rtol=1e-6)


def _small_uniqueness(uniq0):
    # An exact two-factor structure (see _exact_two_factor) evaluated at
    # parameters whose first uniqueness is uniq0.  Its loadings are not zero,
    # so that L L' + diag(U) stays well conditioned as uniq0 goes to zero.
    load, uniq, corr = _exact_two_factor()
    uniq = uniq.copy()
    uniq[0] = uniq0
    # The packed parameters: the square roots of the uniquenesses, then the
    # loadings one factor at a time
    par = np.r_[np.sqrt(uniq), load.T.ravel()]
    return load, uniq, corr, par


SMALL_UNIQUENESSES = [1e-2, 1e-5, 1e-8, 1e-11, 1e-14, 1e-17]


@pytest.mark.parametrize("uniq0", SMALL_UNIQUENESSES)
def test_loglike_small_uniqueness(uniq0):
    # loglike used the matrix determinant lemma and the Woodbury identity,
    # which divide by the uniquenesses: the error was 4e-10 at uniq0 = 1e-8,
    # 2e-3 at 1e-14, and at 1e-17 the value was +0.35 instead of -0.29
    load, uniq, corr, par = _small_uniqueness(uniq0)
    mod = Factor(corr=corr, n_factor=2, method="ml")
    # The dense formula, computed from the eigenvalues of S = L L' + diag(U)
    eigvals, eigvecs = np.linalg.eigh(load @ load.T + np.diag(uniq))
    trace = np.sum(np.diag(eigvecs.T @ corr @ eigvecs) / eigvals)
    expected = -(np.log(eigvals).sum() + trace) / (2 * corr.shape[0])
    assert_allclose(mod.loglike((load, uniq)), expected, rtol=1e-12)
    assert_allclose(mod.loglike(par), expected, rtol=1e-12)


@pytest.mark.parametrize("uniq0", SMALL_UNIQUENESSES)
def test_score_small_uniqueness(uniq0):
    # score used the Woodbury identity, which divides by the squares of the
    # uniquenesses: the error was 1e-5 at uniq0 = 1e-6 and larger than the
    # score itself from 1e-8
    load, uniq, corr, par = _small_uniqueness(uniq0)
    mod = Factor(corr=corr, n_factor=2, method="ml")
    p = corr.shape[0]

    def loglike(par):
        # The dense formula for complex step derivatives: slogdet returns the
        # phase of the determinant of a complex matrix in its sign
        sigma = par[p:].reshape(2, p).T
        sigma = sigma @ sigma.T + np.diag(par[:p] ** 2)
        sign, logabsdet = np.linalg.slogdet(sigma)
        logdet = np.log(sign) + logabsdet
        return -(logdet + np.trace(np.linalg.solve(sigma, corr))) / (2 * p)

    # The derivative with respect to the square root of uniq0 is proportional
    # to it (8e-9 at 1e-17), and rtol holds for it too
    expected = approx_fprime_cs(par, loglike)
    assert_allclose(mod.score(par), expected, rtol=1e-10)
    assert_allclose(mod.score((load, uniq)), expected, rtol=1e-10)


def _ic3_structure(heywood):
    # Loadings that satisfy IC3 by construction, with the uniquenesses of the
    # first variables given by heywood (a Heywood case as they go to zero):
    # L = diag(U)^(1/2) W diag(lam)^(1/2) with orthonormal columns W, so that
    # L' diag(U)^-1 L = diag(lam).  The first columns of W are close to the
    # unit vectors of the first variables, and lam and the other uniquenesses
    # make the variances one.  The structure changes by O(heywood).
    heywood = np.atleast_1d(heywood)
    p, k, m = 7, 3, heywood.shape[0]
    a = np.array([[0.9, 0.4, -0.5, 1.2, 0.7, 0.6], [0.3, 1.1, 0.8, -0.6, 0.5, 0.9]])
    v = np.array(
        [[0.5, 0.4, 0.3, -0.4, 0.6, 0.2, 0.1], [0.1, -0.4, 0.5, 0.3, 0.2, -0.6, 0.3]]
    )
    cols = np.zeros((p, k))
    cols[:m, :m] = np.eye(m)
    cols[m:, :m] = np.sqrt(heywood) * a[:m, : p - m].T
    cols[m:, m:] = v[: k - m, m:].T
    w = np.linalg.qr(cols)[0]
    lam = np.r_[np.zeros(m), [2.0, 0.8][: k - m]]
    # The variances of the first m variables are one
    rhs = (1 - heywood) / heywood - w[:m, m:] ** 2 @ lam[m:]
    lam[:m] = np.linalg.solve(w[:m, :m] ** 2, rhs)
    uniq = np.r_[heywood, 1 / (1 + w[m:] ** 2 @ lam)]
    load = np.sqrt(uniq)[:, None] * w * np.sqrt(lam)
    corr = load @ load.T + np.diag(uniq)
    return load, uniq, corr


def _sort_sign(load):
    # Columns ordered and signed as in the results of ML estimation
    load = load[:, np.argsort(-(load**2).sum(0))]
    return load * np.where(load.sum(0) < 0, -1.0, 1.0)


def _fit_at(load, uniq, corr, nobs=None):
    # A fit without iterations returns the start, with the loadings rotated
    mod = Factor(corr=corr, n_factor=load.shape[1], method="ml", nobs=nobs)
    near_zero = nullcontext()
    if uniq.min() < 1e-10:
        near_zero = pytest.warns(EstimationWarning, match="Some uniquenesses")
    with near_zero, pytest.warns(ConvergenceWarning, match="Fitting did not"):
        res = mod.fit(start=(load, uniq), opt={"maxiter": 0}, max_restarts=0)
    return mod, res


HEYWOOD = [*SMALL_UNIQUENESSES, (1e-12, 1e-14)]


@pytest.mark.parametrize("heywood", HEYWOOD)
def test_ml_rotation_small_uniqueness(heywood):
    # The IC3 rotation used the eigenvectors of L' diag(U)^-1 L, whose
    # elements differ by many orders of magnitude when a uniqueness is near
    # zero, and which were not orthogonal.  At a uniqueness of 1e-14, the
    # rotated loadings were off by 1e-2 and L L' by 1e-3.
    load, uniq, corr = _ic3_structure(heywood)
    rot = np.linalg.qr(np.random.default_rng(0).standard_normal((3, 3)))[0]
    start = load @ rot
    mod, res = _fit_at(start, uniq, corr)
    assert_allclose(res.uniqueness, uniq, rtol=1e-15)
    # The rotation returns the loadings that satisfy IC3 by construction.
    # atol: the loadings of a Heywood variable on the other factors are of
    # the size of its uniqueness, and are zero up to rounding in its loading
    # near one
    assert_allclose(res.loadings, _sort_sign(load), rtol=1e-10, atol=1e-15)
    # L L' is kept, and so is the log-likelihood.  atol: the correlation of
    # two Heywood variables is 6e-14.
    assert_allclose(res.fitted_cov, corr, rtol=1e-14, atol=1e-15)
    llf = mod.loglike((start, uniq))
    assert_allclose(mod.loglike((res.loadings, uniq)), llf, rtol=1e-14)
    if np.min(heywood) >= 1e-5:
        # The dense formula: the loadings diag(U)^(1/2) V diag(lam)^(1/2) from
        # the eigenvalues lam and eigenvectors V of
        # diag(U)^(-1/2) L L' diag(U)^(-1/2).  It loses precision for smaller
        # uniquenesses.
        scale = np.sqrt(uniq)[:, None]
        lam, vecs = np.linalg.eigh((start / scale) @ (start / scale).T)
        ic3 = scale * vecs[:, -3:] * np.sqrt(lam[-3:])
        assert_allclose(res.loadings, _sort_sign(ic3), rtol=1e-10)


def _dense_em_step(load, uniq, corr):
    # The EM algorithm for the factor model with the inverse of
    # S = L L' + diag(U): beta = L' S^-1, E[f f'] = I - beta L + beta C beta',
    # E[x f'] = C beta', L = E[x f'] E[f f']^-1 and U = diag(C - L beta C)
    beta = load.T @ np.linalg.inv(load @ load.T + np.diag(uniq))
    eff = np.eye(load.shape[1]) - beta @ load + beta @ corr @ beta.T
    load = corr @ beta.T @ np.linalg.inv(eff)
    return load, np.diag(corr - load @ beta @ corr)


@pytest.mark.parametrize("seed", [0, 1])
def test_ml_em_iterations(seed):
    # The EM iterations after the random start, which no longer use the
    # Woodbury identity, against the dense formula
    load, uniq, corr = _exact_two_factor()
    mod = Factor(corr=corr, n_factor=2, method="ml")
    with pytest.warns(ConvergenceWarning, match="Fitting did not converge"):
        res = mod.fit(rng=seed, em_iter=20, opt={"maxiter": 0}, max_restarts=0)
    load = 0.1 * np.random.default_rng(seed).standard_normal((6, 2))
    uniq = np.full(6, 0.5)
    for _ in range(20):
        load, uniq = _dense_em_step(load, uniq, corr)
    assert_allclose(res.uniqueness, uniq, rtol=1e-10)
    # The loadings are rotated, which keeps L L'
    assert_allclose(res.fitted_cov, load @ load.T + np.diag(uniq), rtol=1e-10)


@pytest.mark.parametrize("uniq0", SMALL_UNIQUENESSES)
def test_em_step_small_uniqueness(uniq0):
    # The EM step used the Woodbury identity, which divides by the
    # uniquenesses: from the maximum of the likelihood, it moved a uniqueness
    # of 1e-11 to -1e-5, and one of 1e-14 to 1e-2.  No public path starts
    # the EM iterations at given values, so the step is called directly.
    load, uniq, corr = _ic3_structure(uniq0)
    mod = Factor(corr=corr, n_factor=3, method="ml")
    # The maximum of the likelihood of an exact structure is a fixed point.
    # atol: the small uniqueness is 1 minus a communality near one, and some
    # loadings are of the size of the uniqueness.
    new_load, new_uniq = mod._em_step(load, uniq)
    assert_allclose(new_uniq, uniq, rtol=1e-10, atol=1e-15)
    assert_allclose(new_load, load, rtol=1e-10, atol=1e-15)
    if uniq0 >= 1e-5:
        # Away from the maximum, the dense formula
        start = (load * 0.9, uniq + 0.1 * (1 - uniq))
        new_load, new_uniq = mod._em_step(*start)
        exp_load, exp_uniq = _dense_em_step(*start, corr)
        assert_allclose(new_load, exp_load, rtol=1e-10)
        assert_allclose(new_uniq, exp_uniq, rtol=1e-10)


def _dense_stderr(load, uniq, nobs, kurt):
    # The standard errors from the information matrix of S = L L' + diag(U),
    # I_ab = tr(S^-1 dS_a S^-1 dS_b) / 2, bordered with the derivatives of the
    # IC3 constraints, the off-diagonal elements of L' diag(U)^-1 L.  The
    # fourth cumulants of the unique errors add kurt * U**2 to the variances
    # of the diagonal of the sample covariance, and the derivatives of the
    # score with respect to those are the columns of the information of U.
    # The estimates are mapped to the correlation scale, L_i / s_i and
    # U_i / s_i**2 with s_i**2 = L_i L_i' + U_i, by the delta method.
    p, k = load.shape
    nl, npar = p * k, p * (k + 1)
    w = np.linalg.inv(load @ load.T + np.diag(uniq))
    dsig = []
    for j, r in itertools.product(range(k), range(p)):
        d = np.zeros((p, p))
        d[r] += load[:, j]
        d[:, r] += load[:, j]
        dsig.append(d)
    dsig += [np.diag(np.eye(p)[r]) for r in range(p)]
    info = np.array([[np.trace(w @ a @ w @ b) / 2 for b in dsig] for a in dsig])
    cons = []
    for i, j in zip(*np.triu_indices(k, 1), strict=True):
        dl = np.zeros((p, k))
        dl[:, i] = load[:, j] / uniq
        dl[:, j] = load[:, i] / uniq
        cons.append(np.r_[dl.T.ravel(), -load[:, i] * load[:, j] / uniq**2])
    cons = np.array(cons)
    bordered = np.block([[info, cons.T], [cons, np.zeros((len(cons), len(cons)))]])
    cov = np.linalg.inv(bordered)[:npar, :npar]
    score_u = cov @ info[:, nl:]
    cov += score_u @ np.diag(kurt * uniq**2) @ score_u.T

    def to_corr(par):
        lo = par[:nl].reshape(k, p).T
        s2 = (lo**2).sum(1) + par[nl:]
        return np.r_[(lo / np.sqrt(s2)[:, None]).T.ravel(), par[nl:] / s2]

    jac = approx_fprime_cs(np.r_[load.T.ravel(), uniq], to_corr)
    se = np.sqrt(np.diag(jac @ cov @ jac.T) / nobs)
    return se[:nl].reshape(k, p).T, se[nl:]


@pytest.mark.parametrize(
    "heywood", [1e-2, 1e-3, 1e-8, 1e-11, 1e-14, 1e-17, 1e-30, (1e-12, 1e-14)]
)
def test_ml_stderr_small_uniqueness(heywood):
    # The standard errors imposed IC3 with the derivatives of the
    # off-diagonal elements of L' diag(U)^-1 L, which divide by the squares
    # of the uniquenesses, and lost precision: by 1e-4 at a uniqueness of
    # 1e-11 and by 0.3 at 1e-14.
    nobs = 200
    kurt = np.linspace(-1, 2, 7)
    _, res = _fit_at(*_ic3_structure(heywood), nobs=nobs)
    load, uniq = res.loadings, res.uniqueness
    rtol = 1e-10
    if np.min(heywood) < 1e-3:
        # The dense formula loses precision for smaller uniquenesses (1e-9 at
        # 1e-5).  The standard errors change by O(heywood) with the
        # structure: compare with the dense formula at the structure whose
        # smallest uniqueness is 1e-8 (the ratio of two small uniquenesses
        # changes the limit), which is within 5e-6 of the limit.
        heywood = np.asarray(heywood) * (1e-8 / np.min(heywood))
        load, uniq, _ = _ic3_structure(heywood)
        load = _sort_sign(load)
        rtol = 1e-5
    # The loadings' standard errors are those of normal unique errors
    assert_allclose(res.load_stderr, _dense_stderr(load, uniq, nobs, 0)[0], rtol=rtol)
    expected = _dense_stderr(load, uniq, nobs, kurt)[1]
    assert_allclose(res.uniq_stderr(kurt), expected, rtol=rtol)


def test_exact():
    # Test if we can recover exact factor-structured matrices with
    # default starting values.

    rs = np.random.RandomState(3427)

    # Works for larger k_var but slow for routine testing.
    for k_var in 5, 10, 25:
        for n_factor in 1, 2, 3:
            load = rs.normal(size=(k_var, n_factor))
            uniq = np.linspace(1, 2, k_var)
            c = np.dot(load, load.T)
            c.flat[:: c.shape[0] + 1] += uniq
            s = np.sqrt(np.diag(c))
            c /= np.outer(s, s)
            fa = Factor(corr=c, n_factor=n_factor, method="ml")
            rslt = fa.fit(rng=np.random.RandomState(3427))
            assert_allclose(rslt.fitted_cov, c, rtol=1e-4, atol=1e-4)
            rslt.summary()  # smoke test


def test_exact_em():
    # Test if we can recover exact factor-structured matrices with
    # default starting values using the EM algorithm.

    rs = np.random.RandomState(23324)

    # Works for larger k_var but slow for routine testing.
    for k_var in 5, 10, 25:
        for n_factor in 1, 2, 3:
            load = rs.normal(size=(k_var, n_factor))
            uniq = np.linspace(1, 2, k_var)
            c = np.dot(load, load.T)
            c.flat[:: c.shape[0] + 1] += uniq
            s = np.sqrt(np.diag(c))
            c /= np.outer(s, s)
            fa = Factor(corr=c, n_factor=n_factor, method="ml")
            load_e, uniq_e = fa._fit_ml_em(2000, rng=np.random.RandomState(3427))
            c_e = np.dot(load_e, load_e.T)
            c_e.flat[:: c_e.shape[0] + 1] += uniq_e
            assert_allclose(c_e, c, rtol=1e-4, atol=1e-4)


def test_fit_ml_em_random_state():
    # Ensure Factor._fit_ml_em doesn't change numpy's singleton random state
    # see #7357

    T = 10
    rs = np.random.RandomState(3427)
    epsilon = rs.multivariate_normal(np.zeros(3), np.eye(3), size=T).T
    initial = np.random.get_state()
    rs = np.random.RandomState(3427)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Fitting did not converge")
        Factor(endog=epsilon, n_factor=2, method="ml").fit(rng=rs)
    final = np.random.get_state()

    assert initial[0] == final[0]
    assert_equal(initial[1], final[1])
    assert initial[2:] == final[2:]


def _stderr_structure(n_factor):
    # Exact factor structures with communalities from 0.2 to 0.8
    load = np.array(
        [
            [0.8, 0.2, 0.1],
            [0.7, 0.3, -0.2],
            [0.6, -0.1, 0.4],
            [0.5, -0.4, 0.2],
            [0.6, 0.5, 0.0],
            [0.4, 0.3, 0.5],
            [0.5, -0.3, -0.4],
            [0.3, 0.6, -0.1],
            [0.7, 0.0, 0.3],
        ]
    )[: 3 * n_factor + 2, :n_factor]
    uniq = 1 - (load**2).sum(1)
    return load, uniq


def _delta_method_jacobian(load, uniq):
    # Derivative of the estimates with respect to the elements of the upper
    # triangle of the covariance matrix, by central differences of Factor.fit
    p, k = load.shape
    sigma = load @ load.T + np.diag(uniq)
    rows, cols = np.triu_indices(p)

    def estimate(cov):
        sd = np.sqrt(np.diag(cov))
        mod = Factor(corr=cov / np.outer(sd, sd), n_factor=k, method="ml")
        res = mod.fit(start=(load, uniq), opt={"gtol": 1e-8})
        # Match the order and the signs of the factors to load
        dots = res.loadings.T @ load
        order = np.abs(dots).argmax(0)
        est = res.loadings[:, order] * np.sign(dots[order, np.arange(k)])
        return np.r_[est.T.ravel(), res.uniqueness]

    step = 1e-3
    jac = []
    for r, c in zip(rows, cols, strict=True):
        delta = np.zeros((p, p))
        delta[r, c] = delta[c, r] = step
        jac.append((estimate(sigma + delta) - estimate(sigma - delta)) / (2 * step))
    return np.array(jac).T


def _delta_method_stderr(jac, load, uniq, nobs, kurt):
    # Delta method standard errors with the asymptotic covariance of the
    # sample covariance matrix for normal factors and independent unique
    # errors with excess kurtosis kurt:
    # Cov(s_rc, s_tu) = sigma_rt sigma_cu + sigma_ru sigma_ct, and the fourth
    # cumulants of the unique errors add kurt * uniq**2 to Var(s_ii)
    p, k = load.shape
    sigma = load @ load.T + np.diag(uniq)
    rows, cols = np.triu_indices(p)
    gamma = sigma[np.ix_(rows, rows)] * sigma[np.ix_(cols, cols)]
    gamma += sigma[np.ix_(rows, cols)] * sigma[np.ix_(cols, rows)]
    diag = np.flatnonzero(rows == cols)
    gamma[diag, diag] += kurt * uniq**2
    se = np.sqrt(np.diag(jac @ gamma @ jac.T) / nobs)
    return se[: p * k].reshape(k, p).T, se[p * k :]


@pytest.mark.parametrize("n_factor", [1, 2, 3])
def test_stderr_delta_method(n_factor):
    # The standard errors are the delta method standard errors of the
    # estimates as functions of the sample covariance matrix
    load, uniq = _stderr_structure(n_factor)
    nobs = 250
    corr = load @ load.T + np.diag(uniq)
    res = Factor(corr=corr, n_factor=n_factor, method="ml", nobs=nobs).fit(
        start=(load, uniq)
    )
    assert_allclose(res.fitted_cov, corr, rtol=1e-10)
    jac = _delta_method_jacobian(res.loadings, uniq)
    p = load.shape[0]
    kurts = [0.0, 1.5, np.linspace(-1, 4, p)]
    # The precision of the optimizer's solutions in the central differences
    # limits rtol
    for kurt in kurts:
        load_se, uniq_se = _delta_method_stderr(jac, res.loadings, uniq, nobs, kurt)
        assert_allclose(res.uniq_stderr(kurt), uniq_se, rtol=2e-3)
    load_se, _ = _delta_method_stderr(jac, res.loadings, uniq, nobs, 0.0)
    assert_allclose(res.load_stderr, load_se, rtol=2e-3)
    # Excess kurtosis as a list
    assert_allclose(res.uniq_stderr(list(kurts[2])), res.uniq_stderr(kurts[2]))


def test_stderr_kurt_invalid():
    load, uniq = _stderr_structure(1)
    corr = load @ load.T + np.diag(uniq)
    res = Factor(corr=corr, n_factor=1, method="ml", nobs=100).fit(start=(load, uniq))
    with pytest.raises(ValueError, match="one value per variable"):
        res.uniq_stderr(np.ones(3))


def test_stderr_kurt_row_deprecated():
    load, uniq = _stderr_structure(1)
    corr = load @ load.T + np.diag(uniq)
    res = Factor(corr=corr, n_factor=1, method="ml", nobs=100).fit(start=(load, uniq))
    kurt = np.linspace(-1, 4, load.shape[0])
    with pytest.warns(FutureWarning, match="A row of kurt") as record:
        se = res.uniq_stderr(kurt[None, :])
    assert record[0].filename == __file__
    assert_allclose(se, res.uniq_stderr(kurt), rtol=1e-12)
    with pytest.raises(ValueError, match="kurt"):
        res.uniq_stderr(kurt[:, None])


def test_em():
    rs = np.random.RandomState(3427)
    n_factor = 1
    cor = np.asarray([[1, 0.5, 0.3], [0.5, 1, 0], [0.3, 0, 1]])

    fa = Factor(corr=cor, n_factor=n_factor, method="ml")
    rslt = fa.fit(opt={"gtol": 1e-3}, rng=rs)
    # Should add tests for these
    # load_opt = rslt.loadings
    # uniq_opt = rslt.uniqueness

    load_em, uniq_em = fa._fit_ml_em(1000, rng=np.random.RandomState(3427))
    cc = np.dot(load_em, load_em.T)
    cc.flat[:: cc.shape[0] + 1] += uniq_em

    assert_allclose(cc, rslt.fitted_cov, rtol=1e-2, atol=1e-2)


def _exact_two_factor():
    # An exact two-factor structure (communalities 0.25 to 0.73)
    load = np.array(
        [[0.8, 0.3], [0.7, 0.4], [0.75, -0.2], [0.6, -0.4], [0.5, 0.5], [0.65, 0.0]]
    )
    uniq = 1 - (load**2).sum(1)
    corr = load @ load.T + np.diag(uniq)
    return load, uniq, corr


def test_fit_start_values():
    load, uniq, corr = _exact_two_factor()
    res = Factor(corr=corr, n_factor=2, method="ml").fit(start=(load, uniq))
    # The start is the maximum of the likelihood.  It is returned, rotated so
    # that loadings.T @ diag(1 / uniq) @ loadings is diagonal (IC3 of Bai
    # and Li).
    assert_allclose(res.uniqueness, uniq, rtol=1e-10)
    assert_allclose(res.loadings @ res.loadings.T, load @ load.T, rtol=1e-10)
    assert_allclose(res.fitted_cov, corr, rtol=1e-10)
    lul = res.loadings.T @ (res.loadings / uniq[:, None])
    # The off-diagonal element is zero
    assert_allclose(lul[0, 1], 0, atol=1e-12)
    # and the diagonal holds the (rotation invariant) eigenvalues
    eigenvals = np.linalg.eigvalsh(load.T @ (load / uniq[:, None]))
    assert_allclose(np.sort(np.diag(lul)), eigenvals, rtol=1e-10)

    # The default start reaches the same covariance up to the optimizer's
    # tolerance
    res = Factor(corr=corr, n_factor=2, method="ml").fit(rng=0)
    assert_allclose(res.fitted_cov, corr, rtol=1e-5)


@pytest.mark.parametrize(
    "case, match",
    [("short", "incompatible dimensions"), ("three", "Invalid starting values")],
)
def test_fit_start_values_invalid(case, match):
    load, uniq, corr = _exact_two_factor()
    start = (load, uniq[:-1]) if case == "short" else (load, uniq, uniq)
    mod = Factor(corr=corr, n_factor=2, method="ml")
    with pytest.raises(ValueError, match=match):
        mod.fit(start=start)


def _dense_llf(res):
    # The log-likelihood of the fitted covariance, as in Factor.loglike
    sigma, corr = res.fitted_cov, res.model.corr
    logdet = np.linalg.slogdet(sigma)[1]
    return -(logdet + np.trace(np.linalg.solve(sigma, corr))) / (2 * corr.shape[0])


def test_ml_default_start_longley():
    # The default start was random also with rng=None: 30 fits of these
    # data gave 30 different log-likelihoods between 0.4 and 0.95.  The start
    # is now the principal axis solution, so that two fits agree.
    data = longley.load_pandas().data
    mod = Factor(data, n_factor=2, method="ml")
    # The maximum is on the boundary, where two uniquenesses are zero, and
    # the optimizer stops near it without reporting convergence
    with warns_or_none((ConvergenceWarning, EstimationWarning)):
        res = mod.fit()
        res2 = mod.fit()
    # Not random: the two fits agree up to rounding.  Near the boundary,
    # rounding moves where the optimizer stops: the loadings change by up to
    # 1e-5 relative (between two fits in one process on macOS, or with the
    # data changed in the last digit), while fits from random starts differ
    # by more than 0.8.
    assert_allclose(res.loadings, res2.loadings, rtol=1e-4)
    assert_allclose(res.uniqueness, res2.uniqueness, rtol=1e-4)
    # The supremum of the log-likelihood was found by maximizing the
    # likelihood concentrated on the uniquenesses (the ML loadings given U
    # from the eigenvectors of U^(-1/2) R U^(-1/2)) over log U with L-BFGS-B
    # from 200 random starts, then Nelder-Mead.  The fit stops 5e-7 below
    # it.  The best of 30 random starts was 0.9611 with restarts, and 0.946
    # without them.
    assert_allclose(_dense_llf(res), 0.96217526, rtol=1e-5)


def _anes96():
    data = anes96.load_pandas().data
    return data.select_dtypes("number").iloc[:, :10]


@pytest.mark.parametrize("rng", [None, 0])
def test_ml_columns_sorted(rng):
    # The columns of the ML loadings were in the order of an eigen
    # decomposition: here their sums of squares were 2.36, 0.83 and 1.04
    # for every random start.  They are ordered by decreasing sums of
    # squares, as under the principal axis method.
    mod = Factor(_anes96(), n_factor=3, method="ml")
    res = mod.fit(rng=rng)
    assert np.all(np.diff((res.loadings**2).sum(0)) < 0)
    # The loadings that satisfy IC3 of Bai and Li, from the fitted covariance
    # (which does not depend on the order): diag(U)^(1/2) W diag(lambda)^(1/2)
    # with the largest eigenvalues lambda and their eigenvectors W of
    # diag(U)^(-1/2) L L' diag(U)^(-1/2), sorted and signed
    scale = np.sqrt(res.uniqueness)[:, None]
    lam, vecs = np.linalg.eigh(
        (res.fitted_cov - np.diag(res.uniqueness)) / scale / scale.T
    )
    ic3 = scale * vecs[:, -3:] * np.sqrt(lam[-3:])
    ic3 = ic3[:, np.argsort(-(ic3**2).sum(0))]
    ic3 *= np.where(ic3.sum(0) < 0, -1, 1)
    assert_allclose(res.loadings, ic3, rtol=1e-7)


@pytest.mark.parametrize("smc", [True, False])
def test_ml_start_principal_axis(smc):
    # The default start is the principal axis solution with the same smc,
    # with the uniquenesses clipped to [0.005, 1]
    mod = Factor(_anes96(), n_factor=3, method="ml", smc=smc)
    res = mod.fit()
    pa = Factor(_anes96(), n_factor=3, smc=smc).fit()
    start = (pa.loadings, np.clip(pa.uniqueness, 0.005, 1))
    res_pa = mod.fit(start=start)
    # With smc=True the starts differ by rounding (the squared multiple
    # correlations are computed differently), which the optimizer does not
    # amplify here
    assert_equal(res.mle_retvals.nit, res_pa.mle_retvals.nit)
    assert_allclose(res.loadings, res_pa.loadings, rtol=1e-8)
    assert_allclose(res.uniqueness, res_pa.uniqueness, rtol=1e-8)


@pytest.mark.parametrize("smc", [True, False])
def test_ml_start_smc(smc):
    # The start of ML estimation used the squared multiple correlations also
    # with smc=False.  It uses the initial communalities of method 'pa' with
    # the same smc, ones for smc=False.  Without iterations, the fit returns
    # the start (with the loadings rotated, which keeps L L').
    mod = Factor(_anes96(), n_factor=3, method="ml", smc=smc)
    with pytest.warns(ConvergenceWarning, match="Fitting did not converge"):
        res = mod.fit(opt={"maxiter": 0})
    assert_equal(res.mle_retvals.nit, 0)
    pa = Factor(_anes96(), n_factor=3, smc=smc).fit()
    # rtol: with smc=True, the squared multiple correlations are computed
    # differently (from the eigenvalues, not the inverse)
    assert_allclose(res.uniqueness, np.clip(pa.uniqueness, 0.005, 1), rtol=1e-10)
    lsig = res.fitted_cov - np.diag(res.uniqueness)
    assert_allclose(lsig, pa.loadings @ pa.loadings.T, rtol=1e-10)
    # The starts of smc=True and smc=False differ, by up to 2.3e-4 here
    # (the principal axis method stops after 50 iterations)
    other = Factor(_anes96(), n_factor=3, smc=not smc).fit()
    assert np.abs(res.uniqueness - np.clip(other.uniqueness, 0.005, 1)).max() > 1e-4


def test_ml_start_singular_corr():
    # A variable that appears twice makes the correlation matrix singular, so
    # that it cannot be inverted for the squared multiple correlations of the
    # principal axis start (method 'pa' raises).  The default start computes
    # them from its eigenvalues instead.
    data = longley.load_pandas().data
    data = data.assign(GNPDEFL2=data["GNPDEFL"])
    mod = Factor(data, n_factor=1, method="ml")
    with warns_or_none(ConvergenceWarning):
        res = mod.fit()
        res_rng = mod.fit(rng=0)
    # The likelihood is symmetric in the two copies, and so is its maximum
    assert_allclose(res.loadings[-1], res.loadings[1], rtol=1e-6)
    assert_allclose(res.uniqueness[-1], res.uniqueness[1], rtol=1e-6)
    # A random start reaches the same maximum
    assert_allclose(res.fitted_cov, res_rng.fitted_cov, rtol=1e-5)


@pytest.mark.parametrize("seed", [0, 1])
def test_ml_rng_random_start(seed):
    # A given rng still draws the start: loadings 0.1 times standard normal
    # draws and uniquenesses 0.5, followed by em_iter EM iterations
    load, uniq, corr = _exact_two_factor()
    mod = Factor(corr=corr, n_factor=2, method="ml")
    res = mod.fit(rng=seed, em_iter=0)
    draws = 0.1 * np.random.default_rng(seed).standard_normal((6, 2))
    expected = mod.fit(start=(draws, np.full(6, 0.5)))
    # The same computation from the same start
    assert_allclose(res.loadings, expected.loadings, rtol=1e-12)
    assert_allclose(res.uniqueness, expected.uniqueness, rtol=1e-12)
    # A Generator is used as it is
    res = mod.fit(rng=np.random.default_rng(seed), em_iter=0)
    assert_allclose(res.loadings, expected.loadings, rtol=1e-12)
    # Both reach the exact structure (up to the optimizer's tolerance)
    assert_allclose(res.fitted_cov, corr, rtol=1e-5)


@pytest.mark.parametrize("max_restarts", [None, 0, 1, 5])
def test_ml_restarts(monkeypatch, max_restarts):
    # If the optimizer stops without convergence, it is restarted from where
    # it stopped, at most max_restarts times (3 by default)
    calls = []
    minimize = factor_module.minimize

    def counting_minimize(fun, x0, **kwargs):
        res = minimize(fun, x0, **kwargs)
        calls.append((x0, fun(x0), res.fun))
        return res

    monkeypatch.setattr(factor_module, "minimize", counting_minimize)
    load, uniq, corr = _exact_two_factor()
    mod = Factor(corr=corr, n_factor=2, method="ml")
    kwargs = {} if max_restarts is None else {"max_restarts": max_restarts}
    # One iteration per run never converges, so that maxiter applies to
    # each run
    with pytest.warns(ConvergenceWarning, match="Fitting did not converge"):
        res = mod.fit(opt={"maxiter": 1, "gtol": 1e-10}, **kwargs)
    assert len(calls) == (3 if max_restarts is None else max_restarts) + 1
    assert not res.mle_retvals.success
    assert_equal(res.mle_retvals.nit, 1)
    # Each run starts with the value at which the previous one stopped
    for (_, _, end), (_, begin, _) in itertools.pairwise(calls):
        assert_allclose(begin, end, rtol=1e-12)
    assert_allclose(-calls[-1][2], _dense_llf(res), rtol=1e-12)
    # with the loadings rotated as in the results, so that
    # L' diag(U)^(-1) L is diagonal (IC3 of Bai and Li).  atol: the
    # off-diagonal element is zero up to rounding in the largest elements
    for x0, _, _ in calls[1:]:
        lul = x0[6:].reshape(2, 6) @ (x0[6:].reshape(2, 6) / x0[:6] ** 2).T
        assert_allclose(lul[0, 1], 0, atol=1e-12 * np.abs(lul).max())
    # A fit that converges runs once
    calls.clear()
    res = mod.fit(**kwargs)
    assert res.mle_retvals.success
    assert len(calls) == 1


@pytest.mark.parametrize(
    "max_restarts, error, match",
    [
        (-1, ValueError, "max_restarts must be nonnegative"),
        (1.5, TypeError, "max_restarts must be integer_like"),
        ("3", TypeError, "max_restarts must be integer_like"),
    ],
)
def test_ml_max_restarts_invalid(max_restarts, error, match):
    load, uniq, corr = _exact_two_factor()
    mod = Factor(corr=corr, n_factor=2, method="ml")
    with pytest.raises(error, match=match):
        mod.fit(max_restarts=max_restarts)


def test_signs_do_not_depend_on_start():
    # The sign of each factor is not identified, and fits from different
    # random starting values returned loadings with different signs.  The
    # columns are signed so that their sums are nonnegative, so that all fits
    # give the same loadings.
    load, uniq = _stderr_structure(3)
    corr = load @ load.T + np.diag(uniq)
    # The loadings that satisfy IC3 of Bai and Li are
    # diag(U)^(1/2) W diag(lambda)^(1/2), with the largest eigenvalues lambda
    # and their eigenvectors W of diag(U)^(-1/2) load load' diag(U)^(-1/2)
    scale = np.sqrt(uniq)[:, None]
    lam, vecs = np.linalg.eigh((load / scale) @ (load / scale).T)
    ic3 = scale * vecs[:, -3:] * np.sqrt(lam[-3:])
    ic3 *= np.where(ic3.sum(0) < 0, -1, 1)
    mod = Factor(corr=corr, n_factor=3, method="ml")
    for seed in range(6):
        res = mod.fit(rng=seed)
        # L L' + U is not affected by the signs.  atol from the optimizer's
        # tolerance, which leaves the correlations within about 2e-6
        assert_allclose(res.fitted_cov, corr, rtol=1e-5, atol=1e-5)
        # The diagonal of L' diag(U)^(-1) L holds the eigenvalues: match the
        # order of the columns with them
        order = np.argsort(np.diag(res.loadings.T @ (res.loadings / uniq[:, None])))
        # atol from the optimizer's tolerance, which leaves the loadings within
        # about 2e-6 of the maximum; a column of the opposite sign differs by
        # twice its loadings
        assert_allclose(res.loadings[:, order], ic3, rtol=1e-5, atol=1e-4)


def test_near_zero_uniqueness_warns():
    # The factor explains the first variable almost perfectly: the maximum of
    # the likelihood has a uniqueness of 1e-12 (a Heywood case)
    load = np.array([np.sqrt(1 - 1e-12), 0.8, 0.7, 0.6, 0.5])
    uniq = 1 - load**2
    corr = np.outer(load, load)
    np.fill_diagonal(corr, 1)
    mod = Factor(corr=corr, n_factor=1, method="ml")
    # The optimizer can stop at the maximum on the boundary without reporting
    # convergence, as it does on Pyodide
    with (
        pytest.warns(EstimationWarning, match="nearly zero"),
        warns_or_none(ConvergenceWarning, match="Fitting did not converge"),
    ):
        res = mod.fit(start=(load[:, None], uniq))
    assert res.uniqueness[0] < 1e-10
    assert_allclose(res.uniqueness[1:], uniq[1:], rtol=1e-6)
    # The fit starts at the maximum and stays there.  The log-likelihood and
    # score lost precision for small uniquenesses, so that the optimizer
    # moved to a uniqueness of 2e-16, where loglike was 0.05 too high.  The
    # maximum is within 1e-16 of uniq[0] = 1e-12 (rounding in uniq).
    assert_allclose(res.uniqueness[0], uniq[0], rtol=1e-3)
    sigma = res.fitted_cov
    llf = -(np.linalg.slogdet(sigma)[1] + np.trace(np.linalg.solve(sigma, corr))) / 10
    assert_allclose(-res.mle_retvals.fun, llf, rtol=1e-12)


def _results_r():
    # tests/results/generate_results_factor.R
    path = Path(__file__).resolve().parent / "results" / "results_factor_r.json"
    return json.loads(path.read_text(encoding="utf-8"))


@pytest.mark.parametrize("case", ["ability", "harman", "ar1_2factor"])
def test_ml_against_factanal(case):
    # R factanal(covmat=corr, factors=k, rotation="none"): the ability.cov and
    # Harman74.cor data (6 and 24 variables), and the matrix of test_2factor
    ref = _results_r()["ml"][case]
    corr = np.array(ref["corr"])
    res = Factor(corr=corr, n_factor=ref["n_factor"], method="ml").fit(
        opt={"gtol": 1e-8}
    )
    loadings = np.array(ref["loadings"])
    # factanal has the same order of the factors and the same sign rule, which
    # leaves the sign of a column open if its sum is 0 (ar1_2factor)
    signs = np.sign((res.loadings * loadings).sum(0))
    # The optimizer leaves the estimates within about 5e-7 of the maximum
    assert_allclose(res.uniqueness, ref["uniqueness"], rtol=2e-6)
    assert_allclose(res.loadings * signs, loadings, atol=2e-6)
    # factanal's objective is log|S| + tr(S^-1 C) - log|C| - p
    p = corr.shape[0]
    discrepancy = -2 * p * res.model.loglike((res.loadings, res.uniqueness))
    discrepancy -= np.linalg.slogdet(corr)[1] + p
    assert_allclose(discrepancy, ref["discrepancy"], rtol=1e-10)


def test_stderr_against_lavaan():
    # R lavaan, standardized solution of the model with diagonal L' diag(U)^-1 L,
    # and robust standard errors for the unique errors with excess kurtosis
    results = _results_r()
    ref = results["stderr"]
    corr = np.array(results["ml"]["ability"]["corr"])
    mod = Factor(corr=corr, n_factor=2, method="ml", nobs=ref["nobs"])
    res = mod.fit(opt={"gtol": 1e-8})
    # The estimates of both packages are within about 1e-7 of the maximum
    assert_allclose(res.fitted_cov, ref["implied"], rtol=1e-6)
    assert_allclose(res.load_stderr, ref["load"], rtol=1e-6)
    assert_allclose(res.uniq_stderr(), ref["uniq"], rtol=1e-6)
    assert_allclose(res.uniq_stderr(kurt=ref["kurt"]), ref["uniq_kurt"], rtol=1e-6)


def test_1factor():
    # The correlation matrix 0.4^|i - j| does not change if the order of the
    # variables is reversed.  The likelihood has two maxima, each the reverse of
    # the other, and between them a saddle point at a symmetric solution.  From
    # symmetric starting values, the default of R factanal and of fit, the
    # optimizer stops at the saddle point.
    results = _results_r()["ml"]
    ref, saddle = results["ar1_1factor"], results["ar1_1factor_default"]
    fa = Factor(corr=np.array(ref["corr"]), n_factor=1, method="ml")
    rslt = fa.fit(rng=np.random.RandomState(3427), opt={"gtol": 1e-8})

    def solution(ref):
        return np.array(ref["loadings"])[:, None], np.array(ref["uniqueness"])

    load, uniq = solution(ref)
    if rslt.uniqueness[0] < rslt.uniqueness[-1]:
        load, uniq = load[::-1], uniq[::-1]
    # The likelihood is flat between the two maxima
    assert_allclose(rslt.loadings, load, rtol=1e-5)
    assert_allclose(rslt.uniqueness, uniq, rtol=1e-5)
    assert_equal(rslt.df, 2)

    max_eigenvals = {}
    for name, sol in (("maximum", solution(ref)), ("saddle", solution(saddle))):
        # both are stationary points: atol from the convergence of factanal
        assert_allclose(fa.score(sol), 0, atol=1e-7)
        hess = approx_fprime_num(fa._pack(*sol), fa.score, centered=True)
        max_eigenvals[name] = np.linalg.eigvalsh((hess + hess.T) / 2)[-1]
    assert max_eigenvals["maximum"] < -1e-4
    assert max_eigenvals["saddle"] > 1e-4
    assert fa.loglike(solution(ref)) > fa.loglike(solution(saddle)) + 1e-7


@pytest.mark.parametrize("stderr", ["uniq_stderr", "load_stderr"])
def test_stderr_requires_ml_and_nobs(stderr):
    def get_stderr(res):
        if stderr == "uniq_stderr":
            return res.uniq_stderr()
        return res.load_stderr

    ii = np.arange(4)
    cm = 0.4 ** np.abs(np.subtract.outer(ii, ii))
    res = Factor(corr=cm, n_factor=1, nobs=100).fit()
    with pytest.raises(ValueError, match="only available under ML"):
        get_stderr(res)
    res = Factor(corr=cm, n_factor=1, method="ml").fit(rng=0)
    with pytest.raises(ValueError, match="nobs is required"):
        get_stderr(res)


def test_2factor():
    """
    # R code:
    r = 0.4
    p = 6
    ii = seq(0, p-1)
    ii = outer(ii, ii, "-")
    ii = abs(ii)
    cm = r^ii
    factanal(covmat=cm, factors=2, rotation="none")
    """
    rs = np.random.RandomState(328921)
    r = 0.4
    p = 6
    ii = np.arange(p)
    cm = r ** np.abs(np.subtract.outer(ii, ii))

    fa = Factor(corr=cm, n_factor=2, nobs=100, method="ml")
    rslt = fa.fit(rng=rs)

    uniq = np.r_[0.782, 0.367, 0.696, 0.696, 0.367, 0.782]
    assert_allclose(uniq, rslt.uniqueness, rtol=1e-3, atol=1e-3)

    loads = np.array(
        [
            [0.323, 0.586, 0.519, 0.519, 0.586, 0.323],
            [0.337, 0.538, 0.187, -0.187, -0.538, -0.337],
        ]
    ).T
    # The loadings of the second factor are antisymmetric and sum to zero, so
    # that the sign rule (nonnegative sums) leaves its sign to the starting
    # values: compare with its first loading positive
    sign = np.sign(rslt.loadings[0, 1])
    assert_allclose(rslt.loadings * [1, sign], loads, rtol=1e-3, atol=1e-3)

    assert_equal(rslt.df, 4)

    # Standard errors, the method is checked in test_stderr_delta_method.
    # The two factors are weakly separated (the diagonal of
    # L' diag(1/U) L is 2.91 and 1.97), so the standard errors of the
    # loadings are large.  A simulation with 400 samples of 4000
    # observations from the fitted model gave standard deviations of the
    # estimates within 8% of these values (after scaling to nobs=100).
    e = np.asarray(
        [0.10719077, 0.22229029, 0.11356493, 0.11356492, 0.22229013, 0.10719081]
    )
    assert_allclose(rslt.uniq_stderr(), e, rtol=1e-4)
    e = np.asarray(
        [
            [0.38576508, 0.40962322],
            [0.68392277, 0.59850048],
            [0.22147930, 0.63356080],
            [0.22148029, 0.63356052],
            [0.68392340, 0.59849938],
            [0.38576614, 0.40962237],
        ]
    )
    assert_allclose(rslt.load_stderr, e, rtol=1e-4)
