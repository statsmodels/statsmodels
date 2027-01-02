"""Tests for process regression models."""

from statsmodels.compat.platform import PLATFORM_OSX
from statsmodels.compat.python import PYTHON_IMPL_WASM

import collections
import inspect
from pathlib import Path
import warnings

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal, assert_equal
import pandas as pd
import pytest
import scipy.stats

import statsmodels.formula
from statsmodels.formula._manager import HAVE_FORMULAIC, HAVE_PATSY
from statsmodels.iolib.summary2 import Summary
from statsmodels.regression.process_regression import GaussianCovariance, ProcessMLE
from statsmodels.tools.docstring import Docstring
import statsmodels.tools.numdiff as nd
from statsmodels.tools.sm_exceptions import (
    ConvergenceWarning,
    MissingDataError,
    SingularMatrixWarning,
    ValueWarning,
)
from statsmodels.tools.testing import warns_or_none


# Parameters for a test model, with or without additive
# noise.
def model1(noise):

    mn_par = np.r_[1, 0, -1, 0]
    sc_par = np.r_[1, 1]
    sm_par = np.r_[0.5, 0.1]

    if noise:
        no_par = np.r_[0.25, 0.25]
    else:
        no_par = np.array([])

    return mn_par, sc_par, sm_par, no_par


def setup1(n, get_model, noise, rng):
    mn_par, sc_par, sm_par, no_par = get_model(noise)

    groups = np.kron(np.arange(n // 5), np.ones(5))
    time = np.kron(np.ones(n // 5), np.arange(5))
    time_z = (time - time.mean()) / time.std()

    x_mean = rng.normal(size=(n, len(mn_par)))
    x_sc = rng.normal(size=(n, len(sc_par)))
    x_sc[:, 0] = 1
    x_sc[:, 1] = time_z
    x_sm = rng.normal(size=(n, len(sm_par)))
    x_sm[:, 0] = 1
    x_sm[:, 1] = time_z

    mn = np.dot(x_mean, mn_par)
    sc = np.exp(np.dot(x_sc, sc_par))
    sm = np.exp(np.dot(x_sm, sm_par))

    if noise:
        x_no = rng.normal(size=(n, len(no_par)))
        x_no[:, 0] = 1
        x_no[:, 1] = time_z
        no = np.exp(np.dot(x_no, no_par))
    else:
        x_no = None

    y = mn.copy()

    gc = GaussianCovariance()

    ix = collections.defaultdict(list)
    for i, g in enumerate(groups):
        ix[g].append(i)

    for ii in ix.values():
        c = gc.get_cov(time[ii], sc[ii], sm[ii])
        r = np.linalg.cholesky(c)
        y[ii] += np.dot(r, rng.normal(size=len(ii)))

    # Additive white noise
    if noise:
        y += no * rng.normal(size=y.shape)

    return y, x_mean, x_sc, x_sm, x_no, time, groups


def run_arrays(n, get_model, noise, rng):

    y, x_mean, x_sc, x_sm, x_no, time, groups = setup1(n, get_model, noise, rng)

    preg = ProcessMLE(y, x_mean, x_sc, x_sm, x_no, time, groups)

    return preg.fit()


@pytest.mark.parametrize("form", ["ndarray", "list", "series"])
def test_gaussian_covariance_jac(form):
    # jac is the derivative of get_cov. With lists jac raised TypeError, and
    # with Series both raised (pandas does not support ufunc.outer)
    time = np.array([0.0, 0.7, 1.5, 3.0])
    sc = np.array([1.0, 2.0, 1.5, 0.5])
    sm = np.array([0.8, 0.5, 2.0, 1.2])
    gc = GaussianCovariance()
    if form == "list":
        args = (time.tolist(), sc.tolist(), sm.tolist())
    elif form == "series":
        index = np.arange(10, 14)
        args = tuple(pd.Series(v, index=index) for v in (time, sc, sm))
    else:
        args = (time, sc, sm)
    jsc, jsm = gc.jac(*args)
    assert_allclose(gc.get_cov(*args), gc.get_cov(time, sc, sm), rtol=1e-14)
    eps = 1e-6
    for i in range(4):
        step = np.zeros(4)
        step[i] = eps
        dsc = (gc.get_cov(time, sc + step, sm) - gc.get_cov(time, sc - step, sm)) / (
            2 * eps
        )
        dsm = (gc.get_cov(time, sc, sm + step) - gc.get_cov(time, sc, sm - step)) / (
            2 * eps
        )
        # atol: the entries outside row and column i are exactly zero, and
        # the central difference leaves rounding noise of about 1e-10 there
        assert_allclose(jsc[i], dsc, rtol=1e-6, atol=1e-8)
        assert_allclose(jsm[i], dsm, rtol=1e-6, atol=1e-8)


@pytest.mark.slow
@pytest.mark.high_memory
@pytest.mark.parametrize("noise", [False, True])
def test_arrays(noise):

    rs = np.random.RandomState(8234)

    f = run_arrays(1000, model1, noise, rng=rs)
    mod = f.model

    f.summary()  # Smoke test

    # Compare the parameter estimates to population values.
    epar = np.concatenate(model1(noise))
    assert_allclose(f.params, epar, atol=0.3, rtol=0.3)

    # Test the fitted covariance matrix
    cv = f.covariance(mod.time[0:5], mod.exog_scale[0:5, :], mod.exog_smooth[0:5, :])
    assert_allclose(cv, cv.T)  # Check symmetry
    a, _ = np.linalg.eig(cv)
    assert_equal(a > 0, True)  # Check PSD

    # Test predict
    yhat = f.predict()
    assert_equal(np.corrcoef(yhat, mod.endog)[0, 1] > 0.2, True)
    yhatm = f.predict(exog=mod.exog)
    assert_allclose(yhat, yhatm, rtol=1e-10)
    yhat0 = mod.predict(params=f.params, exog=mod.exog)
    assert_allclose(yhat, yhat0, rtol=1e-10)

    # Smoke test t-test
    f.t_test(np.eye(len(f.params)))


def run_formula(n, get_model, noise, rng):

    y, x_mean, x_sc, x_sm, x_no, time, groups = setup1(n, get_model, noise, rng)

    df = pd.DataFrame(
        {
            "y": y,
            "x1": x_mean[:, 0],
            "x2": x_mean[:, 1],
            "x3": x_mean[:, 2],
            "x4": x_mean[:, 3],
            "xsc1": x_sc[:, 0],
            "xsc2": x_sc[:, 1],
            "xsm1": x_sm[:, 0],
            "xsm2": x_sm[:, 1],
            "time": time,
            "groups": groups,
        }
    )

    if noise:
        df["xno1"] = x_no[:, 0]
        df["xno2"] = x_no[:, 1]

    mean_formula = "y ~ 0 + x1 + x2 + x3 + x4"
    scale_formula = "0 + xsc1 + xsc2"
    smooth_formula = "0 + xsm1 + xsm2"

    if noise:
        noise_formula = "0 + xno1 + xno2"
    else:
        noise_formula = None

    preg = ProcessMLE.from_formula(
        mean_formula,
        data=df,
        scale_formula=scale_formula,
        smooth_formula=smooth_formula,
        noise_formula=noise_formula,
        time="time",
        groups="groups",
    )
    # With noise, BFGS stops close to the maximum without reporting success
    # with SciPy 1.8 (|gradient| about 5e-5); the estimates are checked
    # against the population values with a loose tolerance
    with warns_or_none(ConvergenceWarning, match="Fitting did not converge"):
        f = preg.fit()

    return f, df


@pytest.mark.slow
@pytest.mark.high_memory
@pytest.mark.parametrize("noise", [False, True])
def test_formulas(noise):

    rs = np.random.RandomState(8789)

    f, df = run_formula(1000, model1, noise, rng=rs)
    mod = f.model

    f.summary()  # Smoke test

    # Compare the parameter estimates to population values.
    epar = np.concatenate(model1(noise))
    assert_allclose(f.params, epar, atol=0.1, rtol=1)

    # Test the fitted covariance matrix
    exog_scale = pd.DataFrame(mod.exog_scale[0:5, :], columns=["xsc1", "xsc2"])
    exog_smooth = pd.DataFrame(mod.exog_smooth[0:5, :], columns=["xsm1", "xsm2"])
    cv = f.covariance(mod.time[0:5], exog_scale, exog_smooth)
    assert_allclose(cv, cv.T)
    a, _ = np.linalg.eig(cv)
    assert_equal(a > 0, True)

    # Test predict
    yhat = f.predict()
    assert_equal(np.corrcoef(yhat, mod.endog)[0, 1] > 0.2, True)
    yhatm = f.predict(exog=df)
    assert_allclose(yhat, yhatm, rtol=1e-10)
    yhat0 = mod.predict(params=f.params, exog=df)
    assert_allclose(yhat, yhat0, rtol=1e-10)

    # Smoke test t-test
    f.t_test(np.eye(len(f.params)))


# Test the score functions using numerical derivatives.
@pytest.mark.parametrize("noise", [False, True])
def test_score_numdiff(noise):
    rs = np.random.RandomState(3422121)
    y, x_mean, x_sc, x_sm, x_no, time, groups = setup1(1000, model1, noise, rng=rs)

    preg = ProcessMLE(y, x_mean, x_sc, x_sm, x_no, time, groups)

    def loglike(x):
        return preg.loglike(x)

    q = x_mean.shape[1] + x_sc.shape[1] + x_sm.shape[1]
    if noise:
        q += x_no.shape[1]

    rs = np.random.RandomState(342)

    atol = 2e-3 if PLATFORM_OSX else 1e-2
    for _ in range(5):
        par0 = preg._get_start()
        par = par0 + 0.1 * rs.normal(size=q)
        score = preg.score(par)
        score_nd = nd.approx_fprime(par, loglike, epsilon=1e-7)
        assert_allclose(score, score_nd, atol=atol, rtol=1e-4)


@pytest.mark.parametrize(
    "method, maxiter",
    [("Powell", 1), ("nelder-mead", 12), ("Nelder-Mead", 12), ("cobyla", 12)],
)
def test_fit_gradient_free_methods(method, maxiter):
    # Gradient-free methods get no jac (SciPy warned that it is unused), and
    # when they stop early the warning has no gradient norm (it raised an
    # AttributeError, since their results have no jac)
    rng = np.random.default_rng(20261129)
    mod = ProcessMLE(*setup1(50, model1, False, rng=rng))
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        res = mod.fit(method=method, maxiter=maxiter)
    assert [str(wi.message) for wi in w] == ["Fitting did not converge"]
    assert issubclass(w[0].category, ConvergenceWarning)
    assert not res.optim_retvals.success
    # The estimates improve on the start values
    start = mod._get_start()
    assert mod.loglike(res.params) > mod.loglike(start)
    assert_allclose(res.optim_retvals.fun, -mod.loglike(res.params), rtol=1e-12)


@pytest.mark.parametrize("noise", [False, True])
def test_hessian(noise):
    # The Hessian is the symmetrized central difference of the score. It
    # was a forward difference, which is not symmetric.
    rng = np.random.default_rng(20261203)
    y, x_mean, x_sc, x_sm, x_no, time, groups = setup1(100, model1, noise, rng=rng)
    mod = ProcessMLE(y, x_mean, x_sc, x_sm, x_no, time, groups)
    par = mod._get_start() + 0.1 * rng.standard_normal(mod._get_start().shape[0])
    hess = mod.hessian(par)
    assert_equal(hess, hess.T)

    # The log-likelihood is quadratic in the mean parameters: their block is
    # -sum_i X_i' C_i^-1 X_i
    _, scpar, smpar, nopar = mod.unpack(par)
    sc = np.exp(x_sc @ scpar)
    sm = np.exp(x_sm @ smpar)
    expected = np.zeros((x_mean.shape[1], x_mean.shape[1]))
    for ix in mod._groups_ix.values():
        cm = GaussianCovariance().get_cov(time[ix], sc[ix], sm[ix])
        if noise:
            cm += np.diag(np.exp(x_no[ix] @ nopar) ** 2)
        expected -= x_mean[ix].T @ np.linalg.solve(cm, x_mean[ix])
    k = x_mean.shape[1]
    assert_allclose(hess[:k, :k], expected, rtol=1e-6)

    # Second differences of the log-likelihood. Both are numerical, so the
    # tolerance only catches a wrong element, sign or scale.
    hess_nd = nd.approx_hess3(par, mod.loglike)
    atol = 1e-4 * np.max(np.abs(hess))
    assert_allclose(hess, hess_nd, rtol=1e-3, atol=atol)


@pytest.mark.parametrize("noise", [False, True])
def test_pandas_inputs(noise):
    # pandas inputs, with an index that is not 0, 1, ..., give the same model
    # as arrays
    rng = np.random.default_rng(20261126)
    y, x_mean, x_sc, x_sm, x_no, time, groups = setup1(50, model1, noise, rng=rng)
    arrays = ProcessMLE(y, x_mean, x_sc, x_sm, x_no, time, groups)

    index = np.arange(100, 150)

    def frame(x, prefix):
        columns = [f"{prefix}{j}" for j in range(x.shape[1])]
        return pd.DataFrame(x, index=index, columns=columns)

    x_no_pd = None if x_no is None else frame(x_no, "no")
    mod = ProcessMLE(
        pd.Series(y, index=index),
        frame(x_mean, "mn"),
        frame(x_sc, "sc"),
        frame(x_sm, "sm"),
        x_no_pd,
        pd.Series(time, index=index),
        pd.Series(groups, index=index),
    )
    params = arrays._get_start() + 0.1
    assert_allclose(mod.loglike(params), arrays.loglike(params), rtol=1e-12)
    assert_allclose(mod.score(params), arrays.score(params), rtol=1e-10)
    # The parameter names come from the columns
    names = mod.data.param_names
    assert names[: x_mean.shape[1] + 1] == ["mn0", "mn1", "mn2", "mn3", "sc0"]
    assert names[-1] == ("no1" if noise else "sm1")


@pytest.mark.parametrize("missing", ["none", "drop"])
@pytest.mark.parametrize("noise", [False, True])
def test_list_inputs(noise, missing):
    # Nested lists give the same model as arrays; the names used to call
    # .shape on the raw arguments
    rng = np.random.default_rng(20261211)
    y, x_mean, x_sc, x_sm, x_no, time, groups = setup1(50, model1, noise, rng=rng)
    arrays = ProcessMLE(y, x_mean, x_sc, x_sm, x_no, time, groups)

    def tolist(x):
        return None if x is None else x.tolist()

    mod = ProcessMLE(
        tolist(y),
        tolist(x_mean),
        tolist(x_sc),
        tolist(x_sm),
        tolist(x_no),
        tolist(time),
        tolist(groups),
        missing=missing,
    )
    assert mod.data.param_names == arrays.data.param_names
    assert mod.k_scale == x_sc.shape[1]
    assert mod.k_smooth == x_sm.shape[1]
    params = arrays._get_start() + 0.1
    assert_allclose(mod.loglike(params), arrays.loglike(params), rtol=1e-12)
    assert_allclose(mod.score(params), arrays.score(params), rtol=1e-10)


@pytest.mark.parametrize("noise", [False, True])
@pytest.mark.parametrize("const", [False, True])
def test_degrees_of_freedom(const, noise):
    # With a constant in exog, fit warned "df_resid differs from nobs -
    # k_params" and left the model with df_resid = nobs - k_params + 1
    rng = np.random.default_rng(20261129)
    y, x_mean, x_sc, x_sm, x_no, time, groups = setup1(50, model1, noise, rng=rng)
    nobs = y.shape[0]
    if const:
        x_mean = np.column_stack([np.ones(nobs), x_mean])
    mod = ProcessMLE(y, x_mean, x_sc, x_sm, x_no, time, groups)
    k_params = x_mean.shape[1] + x_sc.shape[1] + x_sm.shape[1]
    if noise:
        k_params += x_no.shape[1]
    assert mod.k_constant == int(const)
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message="df_", category=UserWarning)
        # Only the optimizer's convergence is not checked here
        warnings.simplefilter("ignore", ConvergenceWarning)
        res = mod.fit(method="bfgs", maxiter=50)
    assert_equal(res.params.shape[0], k_params)
    assert_allclose(mod.df_resid, nobs - k_params, rtol=1e-12)
    assert_allclose(res.df_resid, nobs - k_params, rtol=1e-12)
    assert_allclose(res.df_model, k_params - int(const), rtol=1e-12)


def test_summary_after_remove_data():
    # summary() must still work after remove_data() has been called
    rs = np.random.RandomState(8234)
    res = run_arrays(50, model1, False, rng=rs)

    assert isinstance(res.summary(), Summary)
    res.remove_data()
    assert isinstance(res.summary(), Summary)


@pytest.mark.parametrize("k_noise", [1, 2, 3])
def test_split_param_names_partitions_xnames(k_noise):
    # The noise names started k_noise instead of k_smooth names after the
    # scale names, which only gave the right names when k_noise == k_smooth
    rs = np.random.RandomState(8234)
    y, x_mean, x_sc, x_sm, x_no, time, groups = setup1(50, model1, True, rs)
    x_no = np.column_stack([x_no, x_no[:, 1] ** 2])[:, :k_noise]
    mod = ProcessMLE(y, x_mean, x_sc, x_sm, x_no, time, groups)
    assert mod.k_smooth == 2

    mean_names, scale_names, smooth_names, noise_names = mod._split_param_names()
    assert list(mean_names) + list(scale_names) + list(smooth_names) + \
        list(noise_names) == list(mod.data.param_names)
    assert len(mean_names) == mod.k_exog
    assert len(scale_names) == mod.k_scale
    assert len(smooth_names) == mod.k_smooth
    assert len(noise_names) == mod.k_noise


def test_covariance_group_matches_direct_call():
    rs = np.random.RandomState(8234)
    res = run_arrays(50, model1, False, rng=rs)
    mod = res.model

    group = next(iter(mod._groups_ix))
    ix = mod._groups_ix[group]
    cov = res.covariance_group(group)

    assert cov.shape == (len(ix), len(ix))
    assert_allclose(cov, cov.T)
    assert np.all(np.linalg.eigvalsh(cov) > -1e-8 * np.abs(cov).max())

    # rebuild it "by hand" from the model's own covariance() kernel to
    # check covariance_group's indexing/column-selection, independent of
    # its own internal computation of scale_data/smooth_data
    _, scale_names, smooth_names, _ = mod._split_param_names()
    scale_data = pd.DataFrame(mod.exog_scale[ix, :], columns=scale_names)
    smooth_data = pd.DataFrame(mod.exog_smooth[ix, :], columns=smooth_names)
    expected = mod.covariance(
        mod.time[ix], res.scale_params, res.smooth_params, scale_data, smooth_data)
    assert_allclose(cov, expected)

    with pytest.raises(ValueError, match="does not exist"):
        res.covariance_group("not-a-real-group")


def test_covariance_matches_gaussian_kernel_formula():
    # ProcessMLE.covariance and ProcessMLEResults.covariance had no direct
    # test coverage of their own: they were previously only exercised
    # (with real assertions) inside the @pytest.mark.slow test_arrays/
    # test_formulas, and only incidentally, as the "expected" ground truth,
    # by test_covariance_group_matches_direct_call above.
    #
    # Reproduce GaussianCovariance's documented squared-exponential kernel
    # formula by hand -- independent of GaussianCovariance.get_cov's own
    # code -- and check both covariance() methods against it.
    rng = np.random.default_rng(20230)
    res = run_arrays(50, model1, False, rng=rng)
    mod = res.model

    idx = np.arange(5)
    t0 = mod.time[idx]
    scale_data0 = mod.exog_scale[idx, :]
    smooth_data0 = mod.exog_smooth[idx, :]

    # scale/smooth use a log link to preserve positivity (GaussianCovariance
    # docstring; also matches ProcessMLE.loglike/score's sc/sm computation).
    sca = np.exp(scale_data0 @ np.asarray(res.scale_params))
    smo = np.exp(smooth_data0 @ np.asarray(res.smooth_params))
    da = np.subtract.outer(t0, t0)
    ds = np.add.outer(smo, smo) / 2
    qmat = da * da / ds
    expected = np.exp(-qmat / 2) / np.sqrt(ds)
    expected *= np.outer(smo, smo) ** 0.25
    expected *= np.outer(sca, sca)

    # ProcessMLE.covariance is the model-level method.
    cv = mod.covariance(
        t0, res.scale_params, res.smooth_params, scale_data0, smooth_data0
    )
    assert_allclose(cv, cv.T)
    assert_allclose(cv, expected, rtol=1e-10)

    # ProcessMLEResults.covariance forwards to model.covariance using the
    # fitted scale/smooth params.
    cv_res = res.covariance(t0, scale_data0, smooth_data0)
    assert_allclose(cv_res, cv, rtol=1e-12)


def test_fit_does_not_change_minim_opts():
    # fit stored maxiter in the minim_opts dict it was given, so that a
    # later fit with the same dict and no maxiter stopped after maxiter
    # iterations
    rng = np.random.default_rng(20261129)
    mod = ProcessMLE(*setup1(50, model1, False, rng=rng))
    opts = {"gtol": 1e-5}
    with pytest.warns(ConvergenceWarning, match="did not converge"):
        res = mod.fit(method="bfgs", maxiter=2, minim_opts=opts)
    assert res.optim_retvals.nit == 2
    assert opts == {"gtol": 1e-5}
    res = mod.fit(method="bfgs", minim_opts=opts)
    assert res.optim_retvals.success
    assert res.optim_retvals.nit > 2


def test_predict_matches_mean_structure_formula():
    # ProcessMLE.predict and ProcessMLEResults.predict had no direct test
    # coverage of their own: they were previously only exercised inside the
    # @pytest.mark.slow test_arrays/test_formulas. Both are documented to
    # return the linear mean structure exog @ mean_params (no conditioning
    # on the fitted Gaussian process); verify against that formula by hand.
    rng = np.random.default_rng(20231)
    res = run_arrays(50, model1, False, rng=rng)
    mod = res.model

    exog0 = mod.exog[:6, :]
    expected = exog0 @ np.asarray(res.mean_params)

    # ProcessMLE.predict is the model-level method.
    yhat_model = mod.predict(res.params, exog=exog0)
    assert_allclose(yhat_model, expected, rtol=1e-10)

    # ProcessMLEResults.predict forwards to model.predict using the fitted
    # params.
    yhat_res = res.predict(exog=exog0)
    assert_allclose(yhat_res, yhat_model, rtol=1e-12)

    # default exog (None) falls back to the model's own exog.
    assert_allclose(res.predict(), mod.exog @ np.asarray(res.mean_params), rtol=1e-10)

    # The mean parameters alone are enough
    yhat_mean = mod.predict(res.mean_params, exog=exog0)
    assert_allclose(yhat_mean, expected, rtol=1e-10)


def test_results_predict_ignored_arguments():
    rng = np.random.default_rng(20231)
    res = run_arrays(50, model1, False, rng=rng)
    expected = res.model.exog @ np.asarray(res.mean_params)
    with pytest.warns(ValueWarning, match="'transform=False' is ignored"):
        yhat = res.predict(transform=False)
    assert_allclose(yhat, expected, rtol=1e-10)
    with pytest.warns(ValueWarning, match="extra arguments ignored"):
        yhat = res.predict(None, True, "extra")
    assert_allclose(yhat, expected, rtol=1e-10)
    with pytest.warns(ValueWarning, match="extra arguments ignored"):
        yhat = res.predict(extra=1)
    assert_allclose(yhat, expected, rtol=1e-10)


@pytest.mark.parametrize(
    "short", ["exog_scale", "exog_smooth", "exog_noise", "time", "groups"]
)
def test_mismatched_lengths_raise(short):
    rng = np.random.default_rng(20261129)
    y, x_mean, x_sc, x_sm, x_no, time, groups = setup1(50, model1, True, rng=rng)
    args = dict(
        exog=x_mean,
        exog_scale=x_sc,
        exog_smooth=x_sm,
        exog_noise=x_no,
        time=time,
        groups=groups,
    )
    args[short] = args[short][:-1]
    with pytest.raises(ValueError, match="leading dimensions"):
        ProcessMLE(y, **args)


def test_verbose_prints(capsys):
    rng = np.random.default_rng(20261129)
    y, x_mean, x_sc, x_sm, x_no, time, groups = setup1(50, model1, False, rng=rng)
    mod = ProcessMLE(y, x_mean, x_sc, x_sm, x_no, time, groups)
    params = mod._get_start() + 0.1
    llf = mod.loglike(params)
    score = mod.score(params)
    assert capsys.readouterr().out == ""

    mod.verbose = True
    assert_allclose(mod.loglike(params), llf, rtol=1e-12)
    out = capsys.readouterr().out.split()
    assert out[0] == "L="
    assert_allclose(float(out[1]), llf, rtol=1e-12)

    assert_allclose(mod.score(params), score, rtol=1e-12)
    out = capsys.readouterr().out.split()
    assert out[0] == "|G|="
    assert_allclose(float(out[1]), np.linalg.norm(score), rtol=1e-12)

    # fit(verbose=...) sets the attribute
    mod.fit(method="bfgs", verbose=False)
    assert mod.verbose is False
    assert capsys.readouterr().out == ""


def _fit_data():
    rng = np.random.default_rng(20261129)
    return setup1(50, model1, False, rng=rng)


def test_fit_method_string():
    mod = ProcessMLE(*_fit_data())
    res_str = mod.fit(method="bfgs")
    res_list = mod.fit(method=["bfgs"])
    assert res_str.optim_retvals.success
    # The same optimizer from the same start
    assert_allclose(res_str.params, res_list.params, rtol=1e-10)
    # The default runs Powell first, then BFGS, to the same maximum (the two
    # optimizer runs agree to their tolerance only)
    res_default = mod.fit()
    assert_allclose(
        mod.loglike(res_default.params), mod.loglike(res_str.params), rtol=1e-6
    )


def test_fit_start_params():
    mod = ProcessMLE(*_fit_data())
    res = mod.fit(method="bfgs")
    # Starting at the maximum, BFGS stays there
    res2 = mod.fit(start_params=res.params, method="bfgs")
    assert res2.optim_retvals.success
    assert res2.optim_retvals.nit <= 2
    assert_allclose(res2.params, res.params, rtol=1e-4)
    assert_allclose(mod.loglike(res2.params), mod.loglike(res.params), rtol=1e-10)


@pytest.mark.parametrize("maxiter, nit", [(1, 1), ([2, 1], 1), ([1, 3], 3)])
def test_fit_maxiter(maxiter, nit):
    # A scalar maxiter applies to every method, a list one value per method
    mod = ProcessMLE(*_fit_data())
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        res = mod.fit(maxiter=maxiter)
    messages = [str(wi.message) for wi in w]
    assert all(issubclass(wi.category, ConvergenceWarning) for wi in w)
    assert len(messages) == 2
    # Powell has no gradient to report
    assert messages[0] == "Fitting did not converge, trying bfgs next..."
    assert messages[1].startswith("Fitting did not converge, |gradient|=")
    gnorm = float(messages[1].split("=")[1])
    jac = res.optim_retvals.jac
    assert_allclose(gnorm, np.sqrt(np.sum(jac**2)), rtol=1e-5)
    # The last method is BFGS
    assert res.optim_retvals.nit == nit


def test_fit_minim_opts():
    mod = ProcessMLE(*_fit_data())
    with pytest.warns(ConvergenceWarning, match=r"\|gradient\|"):
        res = mod.fit(method="bfgs", minim_opts={"maxiter": 2})
    assert res.optim_retvals.nit == 2


@pytest.mark.parametrize(
    "kwargs, names",
    [
        ({"disp": True}, "disp"),
        ({"maxfun": 5, "callback": None, "verbose": False}, "callback, maxfun"),
    ],
)
def test_fit_unknown_kwargs_warn(kwargs, names):
    # Unknown keywords were silently ignored; they will raise after 0.18.
    # verbose and minim_opts are used and do not warn.
    mod = ProcessMLE(*_fit_data())
    # BFGS stops close to its gradient tolerance, so whether the fits warn
    # that they did not converge depends on rounding (on Windows and Pyodide)
    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        warnings.simplefilter("ignore", ConvergenceWarning)
        expected = mod.fit(method="bfgs", minim_opts={"gtol": 1e-6}, verbose=False)
    match = f"keyword arguments {names}, which"
    # pytest.warns records the ConvergenceWarning and emits it again on exit,
    # where this filter ignores it
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        with pytest.warns(FutureWarning, match=match) as rec:
            res = mod.fit(method="bfgs", minim_opts={"gtol": 1e-6}, **kwargs)
    future = [w for w in rec if issubclass(w.category, FutureWarning)]
    assert len(future) == 1
    assert future[0].filename == __file__
    assert "TypeError after statsmodels 0.18 is released" in str(future[0].message)
    # Still ignored: the same optimizer run
    assert_allclose(res.params, expected.params, rtol=1e-12)


@pytest.mark.skipif(
    PYTHON_IMPL_WASM,
    reason="np.linalg.inv does not raise for a singular matrix on WASM",
)
def test_fit_singular_hessian():
    # A column of zeros in exog has a zero score, so the Hessian has a zero
    # row and column and cannot be inverted: there is no covariance matrix
    y, x_mean, x_sc, x_sm, x_no, time, groups = _fit_data()
    nobs = y.shape[0]
    exog = np.column_stack([x_mean, np.zeros(nobs)])
    mod = ProcessMLE(y, exog, x_sc, x_sm, x_no, time, groups)
    # from the OLS starting values
    with pytest.warns(SingularMatrixWarning, match="rank-deficient"):
        res = mod.fit(method="bfgs")
    assert res.normalized_cov_params is None
    assert np.isnan(res.bse).all()
    summ = res.summary()
    assert np.isnan(summ.tables[0]["std err"].to_numpy(dtype=float)).all()
    assert_allclose(summ.tables[0]["coef"], res.params, rtol=1e-12)
    # The zero column does not change the maximum
    res_full = ProcessMLE(y, x_mean, x_sc, x_sm, x_no, time, groups).fit(method="bfgs")
    assert_allclose(
        mod.loglike(res.params), res_full.model.loglike(res_full.params), rtol=1e-6
    )


class _DoubledCovariance(GaussianCovariance):
    # Twice the Gaussian covariance, so that the log-likelihood depends on
    # which covariance the model uses
    def get_cov(self, time, sc, sm):
        return 2 * super().get_cov(time, sc, sm)


# Whether BFGS reports convergence in a replication depends on the platform.
# The bootstrap and the hand-written replications fit the same models, which
# is compared exactly. Where BFGS stops depends on rounding in the linear
# algebra of the platform (on macOS one estimate differs by 1e-7 relative), so
# the estimates are compared to the accuracy of BFGS and not to rounding
@pytest.mark.filterwarnings("ignore::statsmodels.tools.sm_exceptions.ConvergenceWarning")
@pytest.mark.parametrize(
    "method, rng_type, noise, cov, nrep",
    [
        ("bfgs", np.random.default_rng, False, None, 3),
        ("bfgs", np.random.RandomState, True, _DoubledCovariance, 2),
        (None, np.random.default_rng, False, None, 2),
    ],
)
def test_bootstrap_resamples_groups(method, rng_type, noise, cov, nrep, monkeypatch):
    # The bootstrap of the base class resampled single observations, which
    # repeats time points within a group, and its default method "nm" is not
    # a method of ProcessMLE.fit
    rng = np.random.default_rng(20261219)
    y, x_mean, x_sc, x_sm, x_no, time, groups = setup1(50, model1, noise, rng=rng)
    cov = None if cov is None else cov()
    res = ProcessMLE(y, x_mean, x_sc, x_sm, x_no, time, groups, cov=cov).fit(
        method="bfgs"
    )

    # Hand-written group bootstrap: draw the groups with replacement and
    # number them, so that a group drawn twice enters as two groups
    rng = rng_type(912)
    labels = np.unique(groups)
    expected = []
    hand_models = []
    for _ in range(nrep):
        pick = rng.choice(labels, size=len(labels))
        idx = np.concatenate([np.flatnonzero(groups == g) for g in pick])
        new_groups = np.repeat(np.arange(len(pick)), 5)
        mod = ProcessMLE(
            y[idx],
            x_mean[idx],
            x_sc[idx],
            x_sm[idx],
            x_no[idx] if noise else None,
            time[idx],
            new_groups,
            cov=cov,
        )
        expected.append(mod.fit(method=method).params)
        hand_models.append(mod)
    expected = np.array(expected)

    models = []
    fit = ProcessMLE.fit

    def fit_spy(self, *args, **kwargs):
        models.append(self)
        return fit(self, *args, **kwargs)

    monkeypatch.setattr(ProcessMLE, "fit", fit_spy)
    mean, std, params = res.bootstrap(nrep=nrep, method=method, rng=rng_type(912))
    # atol is the accuracy of BFGS for an estimate that is close to zero
    tol = {"rtol": 1e-5, "atol": 1e-5}
    assert_allclose(params, expected, **tol)
    assert_allclose(mean, expected.mean(0), **tol)
    assert_allclose(std, expected.std(0), **tol)
    assert res.bootstrap_results is params

    assert len(models) == nrep
    for mod, hand in zip(models, hand_models, strict=True):
        for name in ("endog", "exog", "exog_scale", "exog_smooth", "time", "groups"):
            assert_array_equal(getattr(mod, name), getattr(hand, name))
        if noise:
            assert_array_equal(mod.exog_noise, hand.exog_noise)
    n_repeated = 0
    for mod in models:
        assert mod.cov is res.model.cov
        assert mod.endog.shape == (50,)
        assert len(np.unique(mod.groups)) == 10
        for g in np.unique(mod.groups):
            # five observations at distinct time points
            assert len(np.unique(mod.time[mod.groups == g])) == 5
        # groups drawn more than once
        n_repeated += 10 - len(np.unique(mod.endog[::5]))
    assert n_repeated > 0


def test_bootstrap_options(capsys):
    res = ProcessMLE(*_fit_data()).fit(method="bfgs")
    assert capsys.readouterr().out == ""
    _, _, params = res.bootstrap(nrep=1, method="bfgs", disp=True, store=False, rng=0)
    # disp prints the log-likelihood and the norm of the score
    out = capsys.readouterr().out.split()
    assert out[0] == "L="
    assert "|G|=" in out
    assert params.shape == (1, res.params.shape[0])
    assert not hasattr(res, "bootstrap_results")
    with pytest.raises(ValueError, match="nrep must be a positive"):
        res.bootstrap(nrep=0)


def _formula_data(nobs=40):
    rng = np.random.default_rng(20261126)
    return pd.DataFrame(
        {
            "y": rng.standard_normal(nobs),
            "x": rng.standard_normal(nobs),
            "g": np.repeat(np.arange(nobs // 5), 5),
            "time": np.tile(np.arange(5.0), nobs // 5),
        }
    )


def test_from_formula_documented_parameters_in_signature():
    # Every documented parameter is a parameter of the signature, and every
    # parameter of the signature is documented
    doc = Docstring(ProcessMLE.from_formula.__doc__)
    documented = [param.name for param in doc._ds["Parameters"]]
    signature = []
    for param in inspect.signature(ProcessMLE.from_formula).parameters.values():
        prefix = "**" if param.kind is param.VAR_KEYWORD else ""
        signature.append(prefix + param.name)
    assert documented == signature


def test_from_formula_required_and_positional_arguments():
    data = _formula_data()
    with pytest.raises(TypeError, match="scale_formula"):
        ProcessMLE.from_formula(
            "y ~ x", data, smooth_formula="0 + x", time="time", groups="g"
        )
    # Arguments after drop_cols are keyword-only (positional ones were ignored)
    with pytest.raises(TypeError, match="positional"):
        ProcessMLE.from_formula(
            "y ~ x",
            data,
            None,
            None,
            "0 + x",
            scale_formula="0 + x",
            smooth_formula="0 + x",
            time="time",
            groups="g",
        )


def test_from_formula_passes_other_keywords():
    # Keywords of the base model, such as hasconst, are used
    data = _formula_data()
    kwargs = dict(
        scale_formula="0 + x", smooth_formula="0 + x", time="time", groups="g"
    )
    # The intercept is found as the constant by default
    assert ProcessMLE.from_formula("y ~ x", data, **kwargs).k_constant == 1
    mod = ProcessMLE.from_formula("y ~ x", data, hasconst=False, **kwargs)
    assert mod.k_constant == 0


def test_from_formula_arrays_and_ignored_arguments():
    # time and groups can be arrays instead of column names; subset and
    # drop_cols are ignored with a warning
    data = _formula_data()
    kwargs = dict(scale_formula="0 + x", smooth_formula="0 + x")
    by_name = ProcessMLE.from_formula("y ~ x", data, time="time", groups="g", **kwargs)
    by_array = ProcessMLE.from_formula(
        "y ~ x",
        data,
        time=data["time"].to_numpy(),
        groups=data["g"].to_numpy(),
        **kwargs,
    )
    params = np.array([0.1, -0.2, 0.3, 0.2])
    assert_allclose(by_array.loglike(params), by_name.loglike(params), rtol=1e-12)
    assert_equal(by_array.time, data["time"].to_numpy())
    with pytest.warns(ValueWarning, match="'subset' is ignored"):
        mod = ProcessMLE.from_formula(
            "y ~ x", data, data.index[:10], time="time", groups="g", **kwargs
        )
    assert mod.endog.shape[0] == data.shape[0]
    with pytest.warns(ValueWarning, match="'drop_cols' is ignored"):
        mod = ProcessMLE.from_formula(
            "y ~ x", data, None, ["x"], time="time", groups="g", **kwargs
        )
    assert mod.exog_names == ["Intercept", "x"]
    assert_allclose(mod.loglike(params), by_name.loglike(params), rtol=1e-12)


def test_summary_title():
    rng = np.random.default_rng(20231)
    res = run_arrays(50, model1, False, rng=rng)
    assert res.summary().title == "Gaussian process regression results"
    assert res.summary(title="Process fit").title == "Process fit"


def test_summary_normal_labels():
    # The statistics use the normal distribution and are labelled z and
    # P>|z|; they were labelled tvalues and P>|t|
    rng = np.random.default_rng(20231)
    res = run_arrays(50, model1, False, rng=rng)
    table = res.summary(alpha=0.1).tables[0]
    assert list(table.columns) == [
        "Type",
        "coef",
        "std err",
        "z",
        "P>|z|",
        "[0.050",
        "0.950]",
    ]
    bse = np.sqrt(np.diag(res.cov_params()))
    z = res.params / bse
    assert_allclose(table["z"], z, rtol=1e-12)
    assert_allclose(table["P>|z|"], 2 * scipy.stats.norm.sf(np.abs(z)), rtol=1e-10)
    crit = scipy.stats.norm.ppf(0.95)
    assert_allclose(table["0.950]"], res.params + crit * bse, rtol=1e-12)


def test_from_formula_passes_model_keywords():
    # cov, and keywords that from_formula does not use itself, are passed to
    # the model
    data = _formula_data()
    nobs = data.shape[0]
    cov = _DoubledCovariance()
    mod = ProcessMLE.from_formula(
        "y ~ x",
        data,
        scale_formula="0 + x",
        smooth_formula="0 + x",
        time="time",
        groups="g",
        cov=cov,
    )
    assert mod.cov is cov

    exog = np.column_stack([np.ones(nobs), data["x"]])
    x = data[["x"]].to_numpy()
    time = data["time"].to_numpy()
    groups = data["g"].to_numpy()
    args = (data["y"].to_numpy(), exog, x, x, None, time, groups)
    direct = ProcessMLE(*args, cov=_DoubledCovariance())
    default = ProcessMLE(*args)
    params = np.array([0.1, -0.2, 0.3, 0.2])
    expected = direct.loglike(params)
    assert_allclose(mod.loglike(params), expected, rtol=1e-12)
    # The covariance changes the log-likelihood
    assert abs(expected - default.loglike(params)) > 1.0


def _missing_data():
    data = _formula_data()
    data["z"] = np.random.default_rng(11231).standard_normal(data.shape[0])
    return data


@pytest.fixture(
    params=(["patsy"] if HAVE_PATSY else []) + (["formulaic"] if HAVE_FORMULAIC else [])
)
def engine(request, monkeypatch):
    monkeypatch.setattr(statsmodels.formula.options, "formula_engine", request.param)
    return request.param


@pytest.mark.parametrize(
    "nan_cells, scale, smooth, noise",
    [
        # A missing value in the mean formula, with one- and two-column
        # scale and smoothness formulas
        ([(3, "y")], "0 + x", "0 + x", None),
        ([(3, "y")], "x", "x", None),
        # Missing values only in the scale, smoothness or noise formula
        ([(7, "z")], "z", "x", None),
        ([(7, "z")], "x", "z", None),
        ([(7, "z")], "x", "x", "z"),
        # Missing values in several formulas, in the same and other rows
        ([(3, "y"), (7, "z"), (7, "x"), (12, "z")], "z", "x", "x"),
    ],
)
def test_from_formula_drops_missing(nan_cells, scale, smooth, noise, engine):
    # The rows with a missing value in any of the formulas are dropped from
    # all of the arrays, as if they were dropped from the data
    data = _missing_data()
    for row, col in nan_cells:
        data.loc[row, col] = np.nan
    dropped = sorted({row for row, _ in nan_cells})
    kwargs = dict(
        scale_formula=scale,
        smooth_formula=smooth,
        noise_formula=noise,
        time="time",
        groups="g",
    )
    mod = ProcessMLE.from_formula("y ~ x", data, **kwargs)
    expected = ProcessMLE.from_formula("y ~ x", data.drop(index=dropped), **kwargs)

    nobs = data.shape[0] - len(dropped)
    assert mod.endog.shape[0] == nobs
    for name in ("exog", "exog_scale", "exog_smooth", "time", "groups"):
        assert_allclose(getattr(mod, name), getattr(expected, name))
    if noise is not None:
        assert_allclose(mod.exog_noise, expected.exog_noise)
    assert_equal(dict(mod._groups_ix), dict(expected._groups_ix))
    params = np.linspace(-0.3, 0.3, len(mod.data.param_names))
    assert_allclose(mod.loglike(params), expected.loglike(params), rtol=1e-12)


def test_from_formula_missing_raise(engine):
    data = _missing_data()
    data.loc[7, "z"] = np.nan
    with pytest.raises(MissingDataError):
        ProcessMLE.from_formula(
            "y ~ x",
            data,
            scale_formula="z",
            smooth_formula="x",
            time="time",
            groups="g",
            missing="raise",
        )


def _missing_arrays(k, noise):
    data = _missing_data()
    nobs = data.shape[0]
    return {
        "endog": data["y"].to_numpy(),
        "exog": np.column_stack([np.ones(nobs), data["x"]]),
        "exog_scale": np.column_stack([np.ones(nobs), data["z"]])[:, :k],
        "exog_smooth": np.column_stack([np.ones(nobs), data["x"]])[:, :k],
        "exog_noise": np.column_stack([np.ones(nobs), data["z"]])[:, :k]
        if noise
        else None,
        "time": data["time"].to_numpy(),
        "groups": data["g"].to_numpy(dtype=float),
    }


@pytest.mark.parametrize("pandas", [False, True])
@pytest.mark.parametrize("k", [1, 2])
@pytest.mark.parametrize(
    "nan_in",
    ["endog", "exog", "exog_scale", "exog_smooth", "exog_noise", "time", "groups"],
)
def test_arrays_drop_missing(k, nan_in, pandas):
    noise = nan_in == "exog_noise"
    arrays = _missing_arrays(k, noise)
    nobs = arrays["endog"].shape[0]
    keep = np.ones(nobs, dtype=bool)
    keep[5] = False
    expected = ProcessMLE(
        **{key: None if v is None else v[keep] for key, v in arrays.items()}
    )
    arr = arrays[nan_in].copy()
    if arr.ndim == 2:
        arr[5, -1] = np.nan
    else:
        arr[5] = np.nan
    arrays[nan_in] = arr
    if pandas:
        # An index that is not 0, 1, ..., as in test_pandas_inputs
        index = np.arange(100, 100 + nobs)
        arrays = {
            key: None
            if v is None
            else pd.DataFrame(v, index=index)
            if v.ndim == 2
            else pd.Series(v, index=index)
            for key, v in arrays.items()
        }
    mod = ProcessMLE(**arrays, missing="drop")

    assert mod.endog.shape[0] == nobs - 1
    if pandas:
        expected_names = [0, 1] + list(range(k)) * (3 if noise else 2)
        assert mod.data.param_names == expected_names
        assert_equal(mod.data.row_labels, index[keep])
    assert_equal(dict(mod._groups_ix), dict(expected._groups_ix))
    params = np.linspace(-0.3, 0.3, 2 + (3 if noise else 2) * k)
    assert_allclose(mod.loglike(params), expected.loglike(params), rtol=1e-12)
    with pytest.raises(MissingDataError):
        ProcessMLE(**arrays, missing="raise")


def test_pvalues_conf_int():
    # the normal distribution, as in summary and t_test
    rng = np.random.default_rng(2873)
    exog = np.ones((60, 1))
    time = np.tile(np.arange(3.0), 20)
    groups = np.repeat(np.arange(20), 3)
    endog = 1 + rng.standard_normal(60)
    res = ProcessMLE(endog, exog, exog, exog, None, time, groups).fit()

    assert res.use_t is False
    zvalues = res.params / res.bse
    assert_allclose(res.pvalues, 2 * scipy.stats.norm.sf(np.abs(zvalues)), rtol=1e-12)
    assert_allclose(res.pvalues, res.t_test(np.eye(3)).pvalue, rtol=1e-12)
    half_width = scipy.stats.norm.ppf(0.975) * res.bse
    expected = np.column_stack((res.params - half_width, res.params + half_width))
    assert_allclose(res.conf_int(), expected, rtol=1e-12)


def test_list_groups_str_and_time_drop_missing():
    arrays = _missing_arrays(1, False)
    nobs = arrays["endog"].shape[0]
    keep = np.ones(nobs, dtype=bool)
    keep[5] = False
    str_groups = [f"g{int(g)}" for g in arrays["groups"]]
    expected_arrays = {
        key: None if v is None else v[keep] for key, v in arrays.items()
    }
    expected_arrays["groups"] = [g for g, flag in zip(str_groups, keep, strict=True) if flag]
    expected = ProcessMLE(**expected_arrays)

    str_groups[5] = np.nan
    time_list = arrays["time"].tolist()
    time_list[5] = np.nan
    arrays["groups"] = str_groups
    arrays["time"] = time_list
    mod = ProcessMLE(**arrays, missing="drop")

    assert mod.endog.shape[0] == nobs - 1
    assert_equal(dict(mod._groups_ix), dict(expected._groups_ix))


def test_all_rows_dropped_raises():
    arrays = _missing_arrays(1, False)
    arrays["endog"] = np.full_like(arrays["endog"], np.nan)
    with pytest.raises(MissingDataError):
        ProcessMLE(**arrays, missing="drop")


def test_missing_none_keeps_rows():
    arrays = _missing_arrays(1, False)
    nobs = arrays["endog"].shape[0]
    arrays["endog"] = arrays["endog"].copy()
    arrays["endog"][5] = np.nan
    mod = ProcessMLE(**arrays, missing="none")
    assert mod.endog.shape[0] == nobs


@pytest.mark.parametrize("nan", [False, True])
def test_invalid_missing_raises(nan):
    arrays = _missing_arrays(1, False)
    if nan:
        arrays["endog"] = arrays["endog"].copy()
        arrays["endog"][5] = np.nan
    with pytest.raises(ValueError, match="missing must be one of"):
        ProcessMLE(**arrays, missing="Drop")


@pytest.mark.parametrize("missing", ["none", "drop", "raise"])
def test_exog_length_mismatch(missing):
    # The base class reports endog and exog of different lengths
    arrays = _missing_arrays(1, False)
    arrays["exog"] = arrays["exog"][:-1]
    with pytest.raises(ValueError, match="different sizes"):
        ProcessMLE(**arrays, missing=missing)


def test_missing_none_is_deprecated():
    arrays = _missing_arrays(1, False)
    expected = ProcessMLE(**arrays, missing="none")
    with pytest.warns(FutureWarning, match="missing=None is deprecated") as record:
        model = ProcessMLE(**arrays, missing=None)
    assert len(record) == 1
    assert record[0].filename == __file__
    assert_allclose(model.endog, expected.endog, rtol=1e-15)


@pytest.mark.parametrize("missing", [1, b"drop"])
def test_missing_not_a_string_raises(missing):
    arrays = _missing_arrays(1, False)
    with pytest.raises(TypeError, match="missing must be a string"):
        ProcessMLE(**arrays, missing=missing)


# Reference values from R (mvtnorm and nlme::gls), see
# results/generate_results_processreg.R
RESULTS_DIR = Path(__file__).parent / "results"


def _r_case(case):
    # the model of a case of the R script, with its params and llf from R
    data = pd.read_csv(RESULTS_DIR / "processreg_data.csv")
    const = np.ones((len(data), 1))
    x = np.column_stack((const, data["x"]))
    z = np.column_stack((const, data["z"]))
    endog, scale, smooth, noise = {
        "varying_noise": ("y", z, z, z),
        "varying": ("y0", z, z, None),
        "gls": ("y0", z, const, None),
        "gls_nugget": ("y1", const, const, const),
        "gls_no_nugget": ("y1", const, const, None),
    }[case]
    mod = ProcessMLE(
        data[endog].to_numpy(),
        x,
        scale,
        smooth,
        noise,
        data["t"].to_numpy(),
        data["g"].to_numpy(),
    )
    res = pd.read_csv(RESULTS_DIR / "results_processreg.csv")
    res = res[res["case"] == case]
    return mod, res["params"].to_numpy(), res["llf"].iloc[0]


@pytest.mark.parametrize(
    "case", ["varying_noise", "varying", "gls", "gls_nugget", "gls_no_nugget"]
)
def test_loglike_r(case):
    mod, params, llf = _r_case(case)
    assert_allclose(mod.loglike(params), llf, rtol=1e-10)


def test_fit_llf_aic_bic_r():
    mod, params, llf = _r_case("gls")
    start = np.r_[1, 0.5, np.zeros(len(params) - 2)]
    res = mod.fit(start, method="bfgs", minim_opts={"gtol": 1e-5})
    # rtol: precision of the optimizer of gls
    rtol = 1e-6
    assert_allclose(res.llf, llf, rtol=rtol)
    assert_allclose(res.aic, -2 * llf + 2 * len(params), rtol=rtol)
    assert_allclose(res.bic, -2 * llf + np.log(360) * len(params), rtol=rtol)
